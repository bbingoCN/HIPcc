// The calling convention of UEFI and Windows, in both directions. The asm functions are callers and callees that
// don't come from this compiler: they use the registers directly.
typedef unsigned long u64;
#define MS __attribute__((ms_abi))
struct big { long a, b, c; }; struct small { int x, y; };
MS long digits(int a, long b, short c, char d, int e, long f);
__asm__("digits: imulq $10, %rdx, %rdx\n addl %ecx, %edx\n movswq %r8w, %rax\n imulq $100, %rax, %rax\n addq %rax, %rdx\n movsbq %r9b, %rax\n imulq $1000, %rax, %rax\n addq %rdx, %rax\n"
        "movslq 40(%rsp), %rdx\n imulq $10000, %rdx, %rdx\n addq %rdx, %rax\n movq 48(%rsp), %rdx\n imulq $100000, %rdx, %rdx\n addq %rdx, %rax\n"
        "movq $-1, 8(%rsp)\n movq $-1, 16(%rsp)\n movq $-1, 24(%rsp)\n movq $-1, 32(%rsp)\n ret"); // the 32 bytes are the callee's
// calls f(1, 2, 3, 4, 5, 6) with values in the registers that f has to keep, and returns its result, or -1
long call_ms(void *f);
__asm__("call_ms: pushq %rbx\n subq $64, %rsp\n movq %rdi, %rbx\n movl $11, %esi\n movl $22, %edi\n movl $33, %eax\n movq %rax, %xmm6\n movq %rax, %xmm15\n"
        "movl $1, %ecx\n movl $2, %edx\n movl $3, %r8d\n movl $4, %r9d\n movq $5, 32(%rsp)\n movq $6, 40(%rsp)\n call *%rbx\n"
        "cmpq $11, %rsi\n jne 1f\n cmpq $22, %rdi\n jne 1f\n movq %xmm6, %rcx\n cmpq $33, %rcx\n jne 1f\n movq %xmm15, %rcx\n cmpq $33, %rcx\n je 2f\n 1: movq $-1, %rax\n 2: addq $64, %rsp\n popq %rbx\n ret");
static long sysv(long a, long b, double x) { __asm__("xorps %%xmm6, %%xmm6\n xorps %%xmm15, %%xmm15" : : : "xmm6", "xmm15"); return a * 10 + b + (long)x; }
static MS long six(int a, long b, short c, char d, int e, long f) { return sysv(a, b, 0.0) * 10000 + c * 1000 + d * 100 + e * 10 + f; }
static MS double mixed(int a, double b, float c, long d, double e) { return a + b * 10 + c * 100 + d * 1000 + e * 10000; }
static MS long structs(struct big b, struct small s, struct big *p, struct big c, struct big d) { b.a++; return b.a + b.b + b.c + s.x * 10 + s.y * 100 + p->a * 1000 + c.c * 10000 + d.a * 100000; }
struct table { int pad; long (MS *six)(int, long, short, char, int, long); MS double (*mixed)(int, double, float, long, double); };
int main(void) {
    if (digits(1, 2, 3, 4, 5, 6) != 654321) return 1;
    long (MS *p)(int, long, short, char, int, long) = digits;
    if (p(-1, 2, -3, 4, 5, 6) != 653719) return 2;
    if (call_ms(six) != 123456) return 3;
    struct table t = { 0, six, mixed };
    if (t.six(6, 5, 4, 3, 2, 1) != 654321) return 4;
    if (t.mixed(1, 2.0, 3.0f, 4, 5.0) != 54321.0) return 5;
    struct big b = { 1, 2, 3 }; struct small s = { 4, 5 };
    if (structs(b, s, &b, b, b) != 7 + 40 + 500 + 1000 + 30000 + 100000 || b.a != 1) return 6;
    if (digits(1, digits(0, 0, 0, 0, 0, 0), (short)six(0, 0, 0, 0, 0, 3), 0, 0, 0) != 301) return 7;
    return 0;
}
