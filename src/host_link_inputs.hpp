#pragma once
// Host half of the linker's input side: the cc-style command line, library search,
// linker scripts, archive member lists and shared library headers. All of it is
// file system calls and walks along linked structures, so there is nothing in it
// to spread over GPU cores. Object files are only located here; the GPU parses them.
#include <algorithm>
#include <elf.h>
#include <errno.h>
#include <fcntl.h>
#include <glob.h>
#include <memory>
#include <set>
#include <stdexcept>
#include <stdint.h>
#include <string.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "gpu_linker.hpp"

struct LinkError : std::runtime_error { using std::runtime_error::runtime_error; };

struct LinkConfig {
    std::string out = "a.out";
    std::string interp = "/lib64/ld-linux-x86-64.so.2";
    std::string entry = "_start";
    std::string rpath;
    std::vector<std::string> lib_dirs;
    std::vector<std::string> undefined;                          // -u
    std::vector<std::string> wrap;                               // --wrap
    std::vector<std::pair<std::string, uint64_t>> defsym;
    bool is_static = false, pie = true, nostartfiles = false, nodefaultlibs = false;
    bool export_dynamic = false, strip_all = false, strip_debug = false;
    bool allow_multiple = false, build_id = true, relax = true, exec_stack = false;
    bool rpath_old_tag = false, eh_frame_hdr = true, allow_undefined = false, allow_shlib_undefined = false;
    bool profile = false;
};

// Read-only mapping of an input file.
struct MappedFile {
    std::string path;
    const uint8_t* data = nullptr;
    size_t size = 0;
    struct stat st{};
    explicit MappedFile(const std::string& p) : path(p) {
        int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw LinkError("cannot open " + p + ": " + strerror(errno));
        if (::fstat(fd, &st) || !S_ISREG(st.st_mode)) { ::close(fd); throw LinkError("cannot read " + p + ": not a regular file"); }
        size = (size_t)st.st_size;
        if (size) {
            void* m = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
            if (m == MAP_FAILED) { ::close(fd); throw LinkError("cannot map " + p + ": " + strerror(errno)); }
            data = (const uint8_t*)m;
        }
        ::close(fd);
    }
    ~MappedFile() { if (data) ::munmap((void*)data, size); }
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
};

// One object or shared library, in command line order.
struct LinkInput {
    std::string path, member;       // member is empty unless it comes from an archive
    const uint8_t* data = nullptr;  // object bytes
    uint32_t size = 0;
    const MappedFile* map = nullptr; // file the bytes belong to, or null for memory objects
    bool lazy = false;              // archive member that is only linked when something needs it
    // Shared libraries
    bool is_dso = false, as_needed = false;
    std::string soname;
    std::vector<std::string> needs; // DT_NEEDED
    bool closed = false;            // everything in `needs` is part of the link
    const uint8_t *dynsym = nullptr, *dynstr = nullptr, *versym = nullptr;
    uint32_t n_dynsym = 0, dynsym_locals = 0, dynstr_size = 0;
    std::vector<uint32_t> ver_names; // dynstr offset of each defined version, 0 when unused
    std::string display() const { return member.empty() ? path : path + "(" + member + ")"; }
};

class LinkInputs {
public:
    LinkConfig cfg;
    std::vector<LinkInput> inputs;
    std::vector<std::shared_ptr<MappedFile>> maps; // keep the bytes behind LinkInput::data alive

    LinkInputs(const std::vector<std::string>& args, const std::vector<GpuLinkMemObject>& mem) {
        parse_args(expand_response_files(args));
        find_gcc_dir();
        std::vector<Item> user = std::move(items_);
        items_.clear();
        if (user.empty() && mem.empty()) throw LinkError("no input files");
        add_search_dirs();

        State dyn; dyn.is_static = cfg.is_static;
        if (!cfg.nostartfiles) {
            const char* crt1 = !cfg.pie ? "crt1.o" : cfg.is_static ? "rcrt1.o" : "Scrt1.o";
            const char* begin = cfg.pie ? "crtbeginS.o" : cfg.is_static ? "crtbeginT.o" : "crtbegin.o";
            load(find_file(crt1), dyn);
            load(find_file("crti.o"), dyn);
            load(find_file(begin), dyn);
        }
        for (const auto& m : mem) add_object(m.name, "", m.data, m.size, false);
        for (const auto& it : user) {
            if (it.is_lib) load(find_lib(it.name, it.st), it.st); else load(it.name, it.st);
        }
        if (!cfg.nodefaultlibs) {
            State need = dyn; need.as_needed = true;
            load(find_lib("gcc", dyn), dyn);
            if (cfg.is_static) load(find_lib("gcc_eh", dyn), dyn);
            else load(find_lib("gcc_s", need), need);
            // Newer versions of gcc also offer libatomic to every link.
            if (exists(gcc_dir_ + "/libatomic_asneeded.a")) load(find_lib("atomic", need), need);
            load(find_lib("c", dyn), dyn);
        }
        if (!cfg.nostartfiles) {
            load(find_file(cfg.pie ? "crtendS.o" : "crtend.o"), dyn);
            load(find_file("crtn.o"), dyn);
        }
        for (auto& x : inputs) if (x.is_dso) {
            x.closed = true;
            for (const auto& n : x.needs) x.closed &= sonames_.count(n) != 0;
        }
    }

private:
    struct State { bool as_needed = false, whole = false, is_static = false; };
    struct Item { std::string name; bool is_lib; State st; };
    std::vector<Item> items_;
    std::string gcc_dir_;
    std::set<std::string> user_libs_;
    std::unordered_set<std::string> loaded_archives_, sonames_;
    int script_depth_ = 0;

    static bool exists(const std::string& p) { return ::access(p.c_str(), R_OK) == 0; }
    static bool starts(const std::string& s, const char* p) { return s.compare(0, strlen(p), p) == 0; }

    static std::vector<std::string> expand_response_files(const std::vector<std::string>& in) {
        std::vector<std::string> out;
        for (const auto& a : in) {
            if (a.size() < 2 || a[0] != '@' || !exists(a.substr(1))) { out.push_back(a); continue; }
            MappedFile f(a.substr(1));
            std::string cur; char quote = 0; bool any = false;
            for (size_t i = 0; i < f.size; i++) {
                char c = (char)f.data[i];
                if (c == '\\' && i + 1 < f.size) { cur += (char)f.data[++i]; any = true; }
                else if (quote) { if (c == quote) quote = 0; else cur += c; }
                else if (c == '"' || c == '\'') { quote = c; any = true; }
                else if (isspace((unsigned char)c)) { if (any) out.push_back(cur); cur.clear(); any = false; }
                else { cur += c; any = true; }
            }
            if (any) out.push_back(cur);
        }
        return out;
    }

    void parse_args(const std::vector<std::string>& args) {
        State st;
        std::vector<State> saved;
        std::vector<std::string> ld; // options for the linker proper; state changes must stay in order
        auto flush = [&]() { parse_ld_args(ld, st, saved); ld.clear(); };
        for (size_t i = 0; i < args.size(); i++) {
            const std::string& a = args[i];
            auto next = [&]() -> const std::string& {
                if (i + 1 >= args.size()) throw LinkError("option " + a + " needs an argument");
                return args[++i];
            };
            if (starts(a, "-Wl,")) {
                size_t p = 4;
                while (p <= a.size()) {
                    size_t c = a.find(',', p);
                    if (c == std::string::npos) c = a.size();
                    ld.push_back(a.substr(p, c - p));
                    p = c + 1;
                }
                continue;
            }
            if (a == "-Xlinker") { ld.push_back(next()); continue; }
            if (a == "-z") { ld.push_back("-z"); ld.push_back(next()); continue; }
            // `-Wl,-rpath -Wl,dir` splits an option from its argument, so the
            // collected options are only read when something else follows them.
            flush();
            if (a == "-o") cfg.out = next();
            else if (a == "-L") cfg.lib_dirs.push_back(next());
            else if (starts(a, "-L")) cfg.lib_dirs.push_back(a.substr(2));
            else if (a == "-l") items_.push_back({next(), true, st});
            else if (starts(a, "-l")) items_.push_back({a.substr(2), true, st});
            else if (a == "-static") { cfg.is_static = true; cfg.pie = false; st.is_static = true; }
            else if (a == "-static-pie") { cfg.is_static = true; cfg.pie = true; st.is_static = true; }
            else if (a == "-pie") cfg.pie = true;
            else if (a == "-no-pie" || a == "-nopie") cfg.pie = false;
            else if (a == "-shared") throw LinkError("-shared is not supported: only programs can be linked");
            else if (a == "-r") throw LinkError("-r (relocatable output) is not supported");
            else if (a == "-T" || starts(a, "-T")) throw LinkError("custom linker scripts (-T) are not supported");
            else if (a == "-nostdlib") cfg.nostartfiles = cfg.nodefaultlibs = true;
            else if (a == "-nostartfiles") cfg.nostartfiles = true;
            else if (a == "-nodefaultlibs" || a == "-nolibc") cfg.nodefaultlibs = true;
            else if (a == "-rdynamic") cfg.export_dynamic = true;
            else if (a == "-pthread") items_.push_back({"pthread", true, st});
            else if (a == "-fopenmp") items_.push_back({"gomp", true, st});
            else if (a == "-s") cfg.strip_all = true;
            else if (a == "-u") cfg.undefined.push_back(next());
            else if (a == "-e") cfg.entry = next();
            else if (a == "-x" || a == "-I" || a == "-D" || a == "-isystem" || a == "-include" || a == "-MF" || a == "-MT" || a == "-MQ") next();
            else if (a == "-m32" || a == "-mx32") throw LinkError(a + " is not supported: only x86-64 programs can be linked");
            else if (starts(a, "-flto")) throw LinkError("-flto is not supported: link-time optimisation needs gcc's own compiler");
            else if (starts(a, "-fsanitize") || a == "-pg" || a == "-p" || a == "--coverage" || a == "-fprofile-arcs")
                throw LinkError(a + " is not supported: it needs runtime libraries that are only added by gcc");
            else if (a.size() > 1 && a[0] == '-') {
                // Flags for the compiler proper have no effect on linking.
                static const char* const compile_only[] = {"-O", "-g", "-f", "-m", "-W", "-std", "-D", "-I", "-U", "-M", "-w", "-pipe", "-c99", "-ansi", "-pedantic", "-v"};
                bool ok = false;
                for (const char* c : compile_only) ok |= starts(a, c);
                if (!ok) throw LinkError("unknown option " + a);
            }
            else items_.push_back({a, false, st});
        }
        flush();
        // Unlike -Bstatic, -static also holds for the libraries in front of it.
        if (cfg.is_static) for (auto& it : items_) it.st.is_static = true;
    }

    void parse_ld_args(const std::vector<std::string>& ld, State& st, std::vector<State>& saved) {
        for (size_t i = 0; i < ld.size(); i++) {
            std::string a = ld[i];
            if (a.empty()) continue;
            // ld takes long options with one or two dashes, except -o...
            std::string n = starts(a, "--") ? a.substr(2) : a[0] == '-' ? a.substr(1) : "";
            std::string val; bool has_val = false;
            size_t eq = n.find('=');
            if (eq != std::string::npos) { val = n.substr(eq + 1); n = n.substr(0, eq); has_val = true; }
            auto arg = [&]() -> std::string {
                if (has_val) return val;
                if (i + 1 >= ld.size()) throw LinkError("linker option " + a + " needs an argument");
                return ld[++i];
            };
            auto is = [&](std::initializer_list<const char*> l) { for (const char* s : l) if (n == s) return true; return false; };
            if (a[0] != '-') items_.push_back({a, false, st});
            else if (is({"as-needed"})) st.as_needed = true;
            else if (is({"no-as-needed"})) st.as_needed = false;
            else if (is({"whole-archive"})) st.whole = true;
            else if (is({"no-whole-archive"})) st.whole = false;
            else if (is({"push-state"})) saved.push_back(st);
            else if (is({"pop-state"})) { if (saved.empty()) throw LinkError("--pop-state without --push-state"); st = saved.back(); saved.pop_back(); }
            else if (is({"Bstatic", "dn", "non_shared", "static"})) st.is_static = true;
            else if (is({"Bdynamic", "dy", "call_shared"})) st.is_static = cfg.is_static;
            // Archives are searched for every undefined symbol whatever their
            // position, so groups need no special treatment.
            else if (is({"start-group", "end-group", "(", ")"})) {}
            else if (is({"rpath", "R"})) { std::string p = arg(); if (!cfg.rpath.empty()) cfg.rpath += ":"; cfg.rpath += p; }
            else if (is({"rpath-link", "soname", "h", "plugin", "Map", "version-script", "dynamic-list", "exclude-libs"}) ) {
                std::string v = arg();
                if (n == "Map") throw LinkError("link maps (-Map) are not supported");
                if (n == "version-script") throw LinkError("version scripts are not supported");
                // Exporting everything is a superset of what the list asks for.
                if (n == "dynamic-list") cfg.export_dynamic = true;
            }
            else if (is({"plugin-opt"})) {}
            else if (is({"dynamic-linker", "I"})) cfg.interp = arg();
            else if (is({"E", "export-dynamic"})) cfg.export_dynamic = true;
            else if (is({"export-dynamic-symbol"})) { arg(); cfg.export_dynamic = true; }
            else if (is({"build-id"})) cfg.build_id = val != "none";
            else if (is({"wrap"})) cfg.wrap.push_back(arg());
            else if (is({"defsym"})) {
                std::string v = has_val ? val : arg();
                size_t e2 = v.find('=');
                char* end = nullptr;
                uint64_t num = e2 == std::string::npos ? 0 : strtoull(v.c_str() + e2 + 1, &end, 0);
                if (!end || *end || end == v.c_str() + e2 + 1) throw LinkError("--defsym " + v + ": only name=number is supported");
                cfg.defsym.push_back({v.substr(0, e2), num});
            }
            else if (is({"u", "undefined"})) cfg.undefined.push_back(arg());
            else if (is({"require-defined"})) cfg.undefined.push_back(arg());
            else if (is({"e", "entry"})) cfg.entry = arg();
            else if (is({"s", "strip-all"})) cfg.strip_all = true;
            else if (is({"S", "strip-debug"})) cfg.strip_debug = true;
            else if (is({"allow-multiple-definition"})) cfg.allow_multiple = true;
            else if (is({"unresolved-symbols"})) { std::string v = arg(); if (v == "ignore-all" || v == "ignore-in-object-files") cfg.allow_undefined = true; }
            else if (is({"enable-new-dtags"})) cfg.rpath_old_tag = false;
            else if (is({"disable-new-dtags"})) cfg.rpath_old_tag = true;
            else if (is({"allow-shlib-undefined"})) cfg.allow_shlib_undefined = true;
            else if (is({"no-allow-shlib-undefined"})) cfg.allow_shlib_undefined = false;
            else if (is({"no-relax"})) cfg.relax = false;
            else if (is({"no-eh-frame-hdr"})) cfg.eh_frame_hdr = false;
            else if (is({"pie", "pic-executable"})) cfg.pie = true;
            else if (is({"no-pie", "no-pic-executable"})) cfg.pie = false;
            else if (is({"shared"})) throw LinkError("-shared is not supported: only programs can be linked");
            else if (is({"r", "relocatable"})) throw LinkError("-r (relocatable output) is not supported");
            else if (is({"T", "script"})) throw LinkError("custom linker scripts (-T) are not supported");
            else if (is({"m"})) { std::string v = arg(); if (v != "elf_x86_64") throw LinkError("target " + v + " is not supported"); }
            else if (is({"z"})) {
                std::string v = arg();
                if (v == "execstack") cfg.exec_stack = true;
                else if (v == "muldefs") cfg.allow_multiple = true;
                // Every program is linked with -z now -z relro -z noexecstack; the
                // others tune section placement or checks that do not apply here.
                else if (v != "now" && v != "lazy" && v != "relro" && v != "norelro" && v != "noexecstack" && v != "defs" &&
                         v != "nocopyreloc" && v != "text" && v != "notext" && v != "separate-code" && v != "noseparate-code" &&
                         v != "combreloc" && v != "nocombreloc" && v != "origin" && v != "nodlopen" && v != "undefs" &&
                         v != "pack-relative-relocs" && v != "nopack-relative-relocs" &&
                         !starts(v, "max-page-size=") && !starts(v, "common-page-size=") && !starts(v, "stack-size=") && !starts(v, "start-stop"))
                    throw LinkError("unknown linker option -z " + v);
                if (v == "nocopyreloc" || v == "nodlopen" || v == "origin" || starts(v, "stack-size=") || starts(v, "max-page-size="))
                    throw LinkError("linker option -z " + v + " is not supported");
            }
            else if (starts(a, "-L")) cfg.lib_dirs.push_back(a.size() > 2 ? a.substr(2) : arg());
            else if (starts(a, "-l")) items_.push_back({a.size() > 2 ? a.substr(2) : arg(), true, st});
            // Options that only change size, order, diagnostics or speed. Keeping
            // unreferenced sections (--gc-sections) gives a larger program that works the same.
            else if (is({"gc-sections", "no-gc-sections", "print-gc-sections", "no-undefined",
                         "hash-style", "sort-common", "sort-section", "warn-common", "warn-once", "no-warn-mismatch", "fatal-warnings", "no-fatal-warnings",
                         "warn-execstack", "no-warn-execstack", "no-warn-rwx-segments", "warn-shared-textrel", "warn-unresolved-symbols", "error-unresolved-symbols",
                         "demangle", "no-demangle", "stats", "eh-frame-hdr", "relax", "x", "X", "discard-all", "discard-locals", "discard-none", "threads",
                         "no-threads", "no-ld-generated-unwind-info", "ld-generated-unwind-info", "Bsymbolic", "Bsymbolic-functions", "compress-debug-sections",
                         "no-copy-dt-needed-entries", "copy-dt-needed-entries", "no-keep-memory", "reduce-memory-overheads", "O0", "O1", "O2", "O3", "O", "icf",
                         "trace", "t", "v", "verbose", "nostdlib", "no-export-dynamic", "package-metadata", "cref", "no-omagic", "g"})) {}
            else throw LinkError("unknown linker option " + a);
        }
    }

    void find_gcc_dir() {
        if (cfg.nostartfiles && cfg.nodefaultlibs) return;
        glob_t g{};
        int best = -1;
        for (const char* pat : {"/usr/lib/gcc/x86_64*/*/libgcc.a", "/usr/lib64/gcc/x86_64*/*/libgcc.a", "/usr/local/lib/gcc/x86_64*/*/libgcc.a"}) {
            if (::glob(pat, 0, nullptr, &g) == 0) {
                for (size_t i = 0; i < g.gl_pathc; i++) {
                    std::string dir = g.gl_pathv[i];
                    dir.resize(dir.rfind('/'));
                    int a = 0, b = 0, c = 0;
                    sscanf(dir.c_str() + dir.rfind('/') + 1, "%d.%d.%d", &a, &b, &c);
                    int v = a * 10000 + b * 100 + c;
                    if (v > best && exists(dir + "/crtbegin.o")) { best = v; gcc_dir_ = dir; }
                }
            }
            ::globfree(&g);
        }
        if (gcc_dir_.empty()) throw LinkError("cannot find libgcc.a and crtbegin.o below /usr/lib/gcc: gcc's runtime files must be installed");
    }

    // Same order as gcc: -L, LIBRARY_PATH, gcc's own directory, then the system's.
    void add_search_dirs() {
        if (const char* lp = getenv("LIBRARY_PATH")) {
            std::string s = lp;
            for (size_t p = 0; p <= s.size();) {
                size_t c = s.find(':', p);
                if (c == std::string::npos) c = s.size();
                if (c > p) cfg.lib_dirs.push_back(s.substr(p, c - p));
                p = c + 1;
            }
        }
        if (!gcc_dir_.empty()) cfg.lib_dirs.push_back(gcc_dir_);
        for (const char* d : {"/usr/lib/x86_64-linux-gnu", "/lib/x86_64-linux-gnu", "/usr/lib64", "/lib64", "/usr/local/lib", "/usr/lib", "/lib"}) {
            struct stat st;
            if (!::stat(d, &st) && S_ISDIR(st.st_mode)) cfg.lib_dirs.push_back(d);
        }
    }

    std::string find_file(const std::string& name) const {
        for (const auto& d : cfg.lib_dirs) if (exists(d + "/" + name)) return d + "/" + name;
        throw LinkError("cannot find " + name);
    }

    // A library for another architecture (/usr/lib32, say) is skipped, like ld does.
    static bool compatible(const std::string& p) {
        int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return false;
        uint8_t h[20] = {0};
        ssize_t n = ::read(fd, h, sizeof h);
        ::close(fd);
        return n < 20 || memcmp(h, ELFMAG, 4) || (h[EI_CLASS] == ELFCLASS64 && (h[18] | h[19] << 8) == EM_X86_64);
    }

    std::string find_lib(const std::string& name, const State& st) const {
        std::vector<std::string> names;
        if (name[0] == ':') names.push_back(name.substr(1));
        else {
            if (!st.is_static) names.push_back("lib" + name + ".so");
            names.push_back("lib" + name + ".a");
            // libgcc_s is a runtime library; not every system has its .so link.
            if (name == "gcc_s") names.push_back("libgcc_s.so.1");
        }
        for (const auto& d : cfg.lib_dirs)
            for (const auto& n : names)
                if (exists(d + "/" + n) && compatible(d + "/" + n)) return d + "/" + n;
        throw LinkError("cannot find -l" + name);
    }

    void add_object(const std::string& path, const std::string& member, const uint8_t* d, size_t size, bool lazy, const MappedFile* map = nullptr) {
        std::string who = member.empty() ? path : path + "(" + member + ")";
        if (size >= 4 && !memcmp(d, "BC\xc0\xde", 4)) throw LinkError(who + ": LLVM bitcode is not supported");
        if (size < sizeof(Elf64_Ehdr) || memcmp(d, ELFMAG, SELFMAG)) throw LinkError(who + ": not an ELF object file");
        if (size >> 32) throw LinkError(who + ": file too large");
        LinkInput in;
        in.path = path; in.member = member; in.data = d; in.size = (uint32_t)size; in.lazy = lazy; in.map = map;
        inputs.push_back(std::move(in));
    }

    void load(const std::string& path, const State& st) {
        auto f = std::make_shared<MappedFile>(path);
        if (f->size >= 8 && !memcmp(f->data, "!<arch>\n", 8)) load_archive(f, false, st);
        else if (f->size >= 8 && !memcmp(f->data, "!<thin>\n", 8)) load_archive(f, true, st);
        else if (f->size >= sizeof(Elf64_Ehdr) && !memcmp(f->data, ELFMAG, SELFMAG)) {
            const Elf64_Ehdr* eh = (const Elf64_Ehdr*)f->data;
            if (eh->e_ident[EI_CLASS] != ELFCLASS64 || eh->e_ident[EI_DATA] != ELFDATA2LSB || eh->e_machine != EM_X86_64)
                throw LinkError(path + ": not an x86-64 file");
            if (eh->e_type == ET_REL) { maps.push_back(f); add_object(path, "", f->data, f->size, false, f.get()); }
            else if (eh->e_type == ET_DYN) load_dso(f, st);
            else throw LinkError(path + ": is a program, not an object or library");
        }
        else if (f->size >= 4 && !memcmp(f->data, "BC\xc0\xde", 4)) throw LinkError(path + ": LLVM bitcode is not supported");
        else load_script(f, st);
    }

    void load_archive(const std::shared_ptr<MappedFile>& f, bool thin, const State& st) {
        // Members are found whatever their position, so a repeated archive adds nothing.
        std::string id = std::to_string(f->st.st_dev) + ":" + std::to_string(f->st.st_ino);
        if (!loaded_archives_.insert(id).second) return;
        maps.push_back(f);
        const char* d = (const char*)f->data;
        const char* long_names = nullptr; size_t long_size = 0;
        std::string dir = f->path.find('/') == std::string::npos ? "" : f->path.substr(0, f->path.rfind('/') + 1);
        for (size_t p = 8; p + 60 <= f->size;) {
            const char* h = d + p;
            if (h[58] != '`' || h[59] != '\n') throw LinkError(f->path + ": damaged archive");
            size_t sz = strtoull(std::string(h + 48, 10).c_str(), nullptr, 10);
            std::string name(h, 16);
            bool special = name[0] == '/' && !isdigit((unsigned char)name[1]);
            size_t body = p + 60, stored = thin && !special ? 0 : sz;
            if (body + stored > f->size) throw LinkError(f->path + ": damaged archive");
            p = body + stored + (stored & 1);
            if (special) {
                if (name[1] == '/') { long_names = d + body; long_size = sz; }
                continue; // symbol index: the GPU reads the members' own symbol tables
            }
            if (starts(name, "__.SYMDEF")) continue;
            if (name[0] == '/') {
                size_t o = strtoull(name.c_str() + 1, nullptr, 10), e = o;
                if (o >= long_size) throw LinkError(f->path + ": damaged archive");
                while (e < long_size && long_names[e] != '\n') e++;
                name.assign(long_names + o, e - o);
                if (!name.empty() && name.back() == '/') name.pop_back();
            } else if (starts(name, "#1/")) {
                size_t l = strtoull(name.c_str() + 3, nullptr, 10);
                if (l > sz) throw LinkError(f->path + ": damaged archive");
                name.assign(d + body, strnlen(d + body, l));
                body += l; sz -= l;
            } else {
                size_t e = name.find('/');
                name.resize(e == std::string::npos ? name.find_last_not_of(' ') + 1 : e);
            }
            if (thin) {
                auto m = std::make_shared<MappedFile>(name[0] == '/' ? name : dir + name);
                maps.push_back(m);
                add_object(f->path, name, m->data, m->size, !st.whole, m.get());
            } else if (sz >= 4 && !memcmp(d + body, ELFMAG, 4)) {
                add_object(f->path, name, f->data + body, sz, !st.whole, f.get());
            } else if (sz >= 4 && !memcmp(d + body, "BC\xc0\xde", 4)) {
                throw LinkError(f->path + "(" + name + "): LLVM bitcode is not supported");
            } // anything else, a README say, is not for the linker
        }
    }

    void load_dso(const std::shared_ptr<MappedFile>& f, const State& st) {
        if (cfg.is_static) throw LinkError(f->path + ": a shared library cannot be linked into a static program");
        const uint8_t* d = f->data;
        const Elf64_Ehdr* eh = (const Elf64_Ehdr*)d;
        auto bad = [&]() { return LinkError(f->path + ": damaged shared library"); };
        auto in = [&](uint64_t off, uint64_t n) { return off <= f->size && n <= f->size - off; };
        if (!eh->e_shnum || !in(eh->e_shoff, (uint64_t)eh->e_shnum * sizeof(Elf64_Shdr))) throw LinkError(f->path + ": shared library has no section headers");
        const Elf64_Shdr* sh = (const Elf64_Shdr*)(d + eh->e_shoff);
        LinkInput r;
        r.path = f->path; r.is_dso = true; r.map = f.get(); r.as_needed = st.as_needed;
        r.soname = f->path.substr(f->path.rfind('/') + 1); // ld records the path given when there is no DT_SONAME
        const Elf64_Shdr *dyn = nullptr, *verdef = nullptr;
        uint64_t versym_size = 0;
        for (uint32_t i = 0; i < eh->e_shnum; i++) {
            if (sh[i].sh_type != SHT_NOBITS && !in(sh[i].sh_offset, sh[i].sh_size)) throw bad();
            if (sh[i].sh_type == SHT_DYNSYM) {
                if (sh[i].sh_link >= eh->e_shnum || !in(sh[sh[i].sh_link].sh_offset, sh[sh[i].sh_link].sh_size)) throw bad();
                r.dynsym = d + sh[i].sh_offset; r.n_dynsym = (uint32_t)(sh[i].sh_size / sizeof(Elf64_Sym));
                r.dynsym_locals = std::min(std::max(sh[i].sh_info, 1u), r.n_dynsym);
                r.dynstr = d + sh[sh[i].sh_link].sh_offset; r.dynstr_size = (uint32_t)sh[sh[i].sh_link].sh_size;
            }
            else if (sh[i].sh_type == SHT_GNU_versym) { r.versym = d + sh[i].sh_offset; versym_size = sh[i].sh_size; }
            else if (sh[i].sh_type == SHT_GNU_verdef) verdef = &sh[i];
            else if (sh[i].sh_type == SHT_DYNAMIC) dyn = &sh[i];
        }
        if (!r.dynsym || !r.dynstr_size || r.dynstr[r.dynstr_size - 1]) throw LinkError(f->path + ": shared library has no dynamic symbol table");
        if (r.versym && versym_size / 2 < r.n_dynsym) throw bad();
        if (dyn) for (const Elf64_Dyn *e = (const Elf64_Dyn*)(d + dyn->sh_offset), *end = e + dyn->sh_size / sizeof *e; e < end && e->d_tag; e++)
            if (e->d_un.d_val < r.dynstr_size) {
                if (e->d_tag == DT_SONAME) r.soname = (const char*)r.dynstr + e->d_un.d_val;
                else if (e->d_tag == DT_NEEDED) r.needs.push_back((const char*)r.dynstr + e->d_un.d_val);
            }
        if (verdef) {
            uint64_t off = verdef->sh_offset;
            for (uint32_t k = 0; k < verdef->sh_info; k++) {
                if (!in(off, sizeof(Elf64_Verdef))) throw bad();
                const Elf64_Verdef* vd = (const Elf64_Verdef*)(d + off);
                if (!in(off + vd->vd_aux, sizeof(Elf64_Verdaux))) throw bad();
                const Elf64_Verdaux* va = (const Elf64_Verdaux*)(d + off + vd->vd_aux);
                uint32_t ndx = vd->vd_ndx & 0x7fff;
                if (va->vda_name >= r.dynstr_size) throw bad();
                if (r.ver_names.size() <= ndx) r.ver_names.resize(ndx + 1, 0);
                if (!(vd->vd_flags & VER_FLG_BASE)) r.ver_names[ndx] = va->vda_name;
                if (!vd->vd_next) break;
                off += vd->vd_next;
            }
        }
        if (!sonames_.insert(r.soname).second) {
            // A later mention without --as-needed still makes the library required.
            if (!r.as_needed) for (auto& o : inputs) if (o.is_dso && o.soname == r.soname) o.as_needed = false;
            return;
        }
        maps.push_back(f);
        inputs.push_back(std::move(r));
    }

    // Libraries such as /usr/lib/libc.so are scripts that name the real files.
    void load_script(const std::shared_ptr<MappedFile>& f, const State& st) {
        std::vector<std::string> tok;
        const char *p = (const char*)f->data, *e = p + f->size;
        for (const char* c = p; c < e; c++) if (!*c) throw LinkError(f->path + ": unknown file format");
        while (p < e) {
            if (isspace((unsigned char)*p) || *p == ',' || *p == ';') p++;
            else if (p + 1 < e && p[0] == '/' && p[1] == '*') {
                static const char close[] = "*/";
                const char* q = std::search(p + 2, e, close, close + 2);
                p = q == e ? e : q + 2;
            }
            else if (*p == '(' || *p == ')') tok.push_back(std::string(1, *p++));
            else if (*p == '"') { const char* q = std::find(p + 1, e, '"'); tok.push_back(std::string(p + 1, q)); p = q == e ? e : q + 1; }
            else { const char* q = p; while (q < e && !isspace((unsigned char)*q) && !strchr("(),;\"", *q)) q++; tok.push_back(std::string(p, q)); p = q; }
        }
        if (tok.empty()) throw LinkError(f->path + ": unknown file format");
        if (++script_depth_ > 16) throw LinkError(f->path + ": linker scripts include each other");
        std::string dir = f->path.find('/') == std::string::npos ? "" : f->path.substr(0, f->path.rfind('/') + 1);
        size_t i = 0;
        auto expect = [&](const char* s) { if (i >= tok.size() || tok[i] != s) throw LinkError(f->path + ": linker script: expected " + s); i++; };
        while (i < tok.size()) {
            std::string cmd = tok[i++];
            if (cmd == "OUTPUT_FORMAT" || cmd == "OUTPUT_ARCH" || cmd == "TARGET") {
                expect("(");
                if (cmd == "OUTPUT_FORMAT" && i < tok.size() && tok[i] != "elf64-x86-64") throw LinkError(f->path + ": linker script is for " + tok[i]);
                while (i < tok.size() && tok[i] != ")") i++;
                expect(")");
            } else if (cmd == "SEARCH_DIR") {
                expect("("); if (i < tok.size()) cfg.lib_dirs.push_back(tok[i++]); expect(")");
            } else if (cmd == "INPUT" || cmd == "GROUP") {
                expect("(");
                State cur = st; int depth = 1;
                while (depth) {
                    if (i >= tok.size()) throw LinkError(f->path + ": linker script: missing )");
                    std::string t = tok[i++];
                    if (t == ")") { depth--; cur = st; }
                    else if (t == "AS_NEEDED") { expect("("); depth++; cur.as_needed = true; }
                    else if (starts(t, "-l")) load(find_lib(t.substr(2), cur), cur);
                    else if (t[0] == '/' ) load(t, cur);
                    else if (exists(dir + t)) load(dir + t, cur);
                    else load(find_file(t), cur);
                }
            } else throw LinkError(f->path + ": unknown file format, or a linker script command that is not supported: " + cmd.substr(0, 40));
        }
        script_depth_--;
    }
};
