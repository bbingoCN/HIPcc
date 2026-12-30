#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#define DAEMON_MAGIC 0x47505543u /* "GPUC" */
#define DCMD_COMPILE 1u
#define DCMD_STOP    2u
#define RC_WITHOUT_DAEMON 0x44495245u /* the answer to a .S file with a message: this process compiles it again and shows it */

static const char *const ENV_KEYS[] = {
    "HIP_CC_TRACE",
    "HIP_CC_NO_PCH",
    "HIP_CC_MAX_PCHS",
    "HIP_CC_OPT_LIMIT", "HIP_CC_KEEP_ASM",
    "HIP_CC_NO_INPROC_ASM",
    "HIP_CC_NO_TAIL_SCHED",
    "HIP_CC_DISK_THREADS",
};

typedef struct {
    uint8_t *data;
    size_t   len;
    size_t   cap;
    int      heap;
} Buf;

static int buf_reserve(Buf *b, size_t extra) {
    if (b->len + extra <= b->cap) return 1;
    size_t ncap = b->cap ? b->cap * 2 : 4096;
    while (ncap < b->len + extra) ncap *= 2;
    uint8_t *p = b->heap ? (uint8_t *)realloc(b->data, ncap) : (uint8_t *)malloc(ncap);
    if (!p) return 0;
    if (!b->heap && b->len > 0) memcpy(p, b->data, b->len);
    b->data = p;
    b->cap = ncap;
    b->heap = 1;
    return 1;
}

static int buf_u32(Buf *b, uint32_t v) {
    if (!buf_reserve(b, 4)) return 0;
    uint8_t *p = b->data + b->len;
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
    b->len += 4;
    return 1;
}

static int buf_str(Buf *b, const char *s, size_t n) {
    if (!buf_u32(b, (uint32_t)n)) return 0;
    if (n > 0) {
        if (!buf_reserve(b, n)) return 0;
        memcpy(b->data + b->len, s, n);
        b->len += n;
    }
    return 1;
}

static int write_all_fd(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t w = write(fd, p + done, n - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (w == 0) return 0;
        done += (size_t)w;
    }
    return 1;
}

static int read_all_fd(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t r = read(fd, p + done, n - done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (r == 0) return 0;
        done += (size_t)r;
    }
    return 1;
}

static int read_u32_fd(int fd, uint32_t *out) {
    uint8_t t[4];
    if (!read_all_fd(fd, t, 4)) return 0;
    *out = (uint32_t)t[0] | ((uint32_t)t[1] << 8) |
           ((uint32_t)t[2] << 16) | ((uint32_t)t[3] << 24);
    return 1;
}

static int relay_str_fd(int sock_fd, int dst_fd) {
    uint32_t len = 0;
    if (!read_u32_fd(sock_fd, &len) || len > (64u << 20)) return 0;
    if (len == 0) return 1;
    uint8_t stack_buf[8192];
    uint32_t rem = len;
    while (rem > 0) {
        uint32_t chunk = rem > sizeof(stack_buf) ? (uint32_t)sizeof(stack_buf) : rem;
        if (!read_all_fd(sock_fd, stack_buf, chunk)) return 0;
        if (!write_all_fd(dst_fd, stack_buf, chunk)) return 0;
        rem -= chunk;
    }
    return 1;
}

static int connect_daemon_sock(const char *sock_path) {
    size_t slen = strlen(sock_path);
    struct sockaddr_un addr;
    if (slen >= sizeof(addr.sun_path)) return -1;
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, sock_path, slen + 1);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static int resolve_daemon_exe(char *out, size_t out_sz) {
    const char *env_bin = getenv("HIP_CC_DAEMON_BIN");
    if (env_bin && env_bin[0]) {
        size_t n = strlen(env_bin);
        if (n >= out_sz) return 0;
        memcpy(out, env_bin, n + 1);
        return 1;
    }
    char self_path[4096];
    ssize_t el = readlink("/proc/self/exe", self_path, sizeof(self_path) - 1);
    if (el <= 0) return 0;
    self_path[el] = '\0';
    char *slash = strrchr(self_path, '/');
    if (slash) {
        size_t dir_len = (size_t)(slash - self_path + 1);
        if (dir_len + 6 > out_sz) return 0;
        memcpy(out, self_path, dir_len);
        memcpy(out + dir_len, "hip-cc", 6);
    } else {
        if (6 > out_sz) return 0;
        memcpy(out, "hip-cc", 6);
    }
    return 1;
}

// Runs hip-cc in place of this process. Returns if there is none.
static void run_directly(char **argv) {
    static char exe[4096];
    if (!resolve_daemon_exe(exe, sizeof(exe))) return;
    argv[0] = exe;
    execv(exe, argv);
    fprintf(stderr, "hip-cc-client: cannot start %s\n", exe);
    _exit(1);
}

int main(int argc, char **argv) {
    int stop_cmd = 0;
    const char *sock_path = NULL;
    char default_sock[128];

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--daemon-stop") == 0) {
            stop_cmd = 1;
        } else if (strcmp(argv[i], "--daemon-sock") == 0 && i + 1 < argc) {
            sock_path = argv[++i];
        }
    }
    // Standard input stays here, and assembly, too, except for the usual `-c file.S`: the daemon preprocesses all of those that
    // wait as one batch. Its cached headers don't fit assembly.
    int direct = 0, assembly = 0, compile_only = 0;
    for (int i = 1; i < argc; i++) {
        size_t n = strlen(argv[i]);
        if (strcmp(argv[i], "-c") == 0) compile_only = 1;
        if (n > 2 && argv[i][0] != '-' && strcmp(argv[i] + n - 2, ".S") == 0) assembly = 1;
        if (strcmp(argv[i], "-") == 0 || (n > 2 && argv[i][0] != '-' && strcmp(argv[i] + n - 2, ".s") == 0) ||
            strncmp(argv[i], "assembler", 9) == 0 || strncmp(argv[i], "-xassembler", 11) == 0) direct = 1;
    }
    if (assembly && !compile_only) direct = 1;
    if (direct && !stop_cmd) run_directly(argv);
    if (!sock_path) {
        const char *env_s = getenv("HIP_CC_DAEMON_SOCK");
        if (env_s && env_s[0]) {
            sock_path = env_s;
        } else {
            snprintf(default_sock, sizeof(default_sock), "/tmp/hip_cc_daemon_%u.sock", (unsigned)getuid());
            sock_path = default_sock;
        }
    }

    int fd = connect_daemon_sock(sock_path);
    char exe_path[4096], lock_path[4200];
    if (fd < 0 && !stop_cmd && resolve_daemon_exe(exe_path, sizeof(exe_path)) &&
        (size_t)snprintf(lock_path, sizeof(lock_path), "%s.lock", sock_path) < sizeof(lock_path)) {
        int started = 0;
        for (int tries = 0; tries < 2000 && fd < 0; tries++) {
            // The daemon holds this lock as long as it lives. `make -j` can start hundreds of commands before it
            // listens, and only the one that gets the lock may start a daemon.
            int lock = started ? -1 : open(lock_path, O_RDWR | O_CREAT | O_CLOEXEC, 0600);
            if (lock >= 0 && flock(lock, LOCK_EX | LOCK_NB) == 0) {
                fd = connect_daemon_sock(sock_path); // one could have started since
                if (fd < 0 && fork() == 0) {
                    setsid();
                    int devnull = open("/dev/null", O_RDWR);
                    if (devnull >= 0) {
                        dup2(devnull, STDIN_FILENO);
                        dup2(devnull, STDOUT_FILENO);
                        dup2(devnull, STDERR_FILENO);
                        if (devnull > 2) close(devnull);
                    }
                    unsetenv("HIP_CC_DAEMON");
                    char num[16];
                    snprintf(num, sizeof(num), "%d", lock);
                    setenv("HIP_CC_DAEMON_LOCK_FD", num, 1); // the lock goes over to the daemon
                    fcntl(lock, F_SETFD, 0);
                    char *dargv[] = { exe_path, (char *)"--daemon", (char *)"--daemon-sock", (char *)sock_path, NULL };
                    execv(exe_path, dargv);
                    _exit(127);
                }
                started = 1;
            }
            if (lock >= 0) close(lock);
            if (fd >= 0) break;
            usleep(5000);
            fd = connect_daemon_sock(sock_path);
        }
    }
    if (fd < 0) {
        if (stop_cmd) _exit(0);
        fprintf(stderr, "hip-cc-client: cannot connect to daemon at %s\n", sock_path);
        _exit(1);
    }

    uint8_t stack_req[16384];
    Buf req = { stack_req, 0, sizeof(stack_req), 0 };
    if (!buf_u32(&req, DAEMON_MAGIC) || !buf_u32(&req, stop_cmd ? DCMD_STOP : DCMD_COMPILE)) {
        close(fd);
        _exit(1);
    }

    if (!stop_cmd) {
        char cwdbuf[4096];
        const char *cwd = getcwd(cwdbuf, sizeof(cwdbuf)) ? cwdbuf : ".";
        if (!buf_str(&req, cwd, strlen(cwd))) { close(fd); _exit(1); }

        const size_t nkeys = sizeof(ENV_KEYS) / sizeof(ENV_KEYS[0]);
        const char *vals[sizeof(ENV_KEYS) / sizeof(ENV_KEYS[0])];
        uint32_t nenv = 0;
        for (size_t i = 0; i < nkeys; i++) {
            vals[i] = getenv(ENV_KEYS[i]);
            if (vals[i]) nenv++;
        }
        if (!buf_u32(&req, nenv)) { close(fd); _exit(1); }
        for (size_t i = 0; i < nkeys; i++) {
            if (vals[i]) {
                if (!buf_str(&req, ENV_KEYS[i], strlen(ENV_KEYS[i])) ||
                    !buf_str(&req, vals[i], strlen(vals[i]))) {
                    close(fd);
                    _exit(1);
                }
            }
        }

        if (!buf_u32(&req, (uint32_t)argc)) { close(fd); _exit(1); }
        for (int i = 0; i < argc; i++) {
            if (!buf_str(&req, argv[i], strlen(argv[i]))) { close(fd); _exit(1); }
        }
    }

    int ok = write_all_fd(fd, req.data, req.len);
    if (req.heap) free(req.data);
    if (!ok) {
        close(fd);
        _exit(1);
    }

    uint32_t rc_u = 1;
    if (!read_u32_fd(fd, &rc_u) ||
        !relay_str_fd(fd, STDOUT_FILENO) ||
        !relay_str_fd(fd, STDERR_FILENO)) {
        close(fd);
        _exit(1);
    }
    close(fd);
    if (rc_u == RC_WITHOUT_DAEMON) run_directly(argv);
    _exit((int)(int32_t)rc_u);
}
