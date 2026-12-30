// When an asm goto jumps, its outputs are there and the registers that a function has to preserve are as before, just
// like when it doesn't jump.
#define NOINLINE __attribute__((noinline))
#define USES_ALL "rbx", "r12", "r13", "r14", "r15"
NOINLINE static int clobbers(int x) {
    asm goto("xorl %%ebx, %%ebx\n\tmovq %%rbx, %%r12\n\tmovq %%rbx, %%r13\n\tmovq %%rbx, %%r14\n\tmovq %%rbx, %%r15\n\ttestl %0, %0\n\tjnz %l[far]"
             : : "r"(x) : USES_ALL, "cc" : far);
    return 1;
far:
    return 2;
}
NOINLINE static long output(long x) {
    long r;
    asm goto("leaq 5(%1), %0\n\ttestq %1, %1\n\tjnz %l[far]" : "=&r"(r) : "r"(x) : "cc" : far);
    return r;
far:
    return -r;
}
NOINLINE static long in_out(long x, int *flag, short *mem) { // several labels, and all kinds of outputs
    long r = x;
    int neg;
    asm goto("addq $10, %0\n\tmovw $7, %2\n\tcmpq $20, %0\n\tje %l[same]\n\tjg %l[big]\n\tcmpq $0, %0"
             : "+b"(r), "=@ccs"(neg), "=m"(*mem) : : "cc" : same, big);
    *flag = neg;
    return r;
same:
    return 1000 + r;
big:
    return 2000 + r;
}
static inline __attribute__((always_inline)) long inlined(long x) {
    long r;
    asm goto("movq %1, %0\n\tnegq %0\n\ttestq $1, %1\n\tjnz %l[odd]" : "=&r"(r) : "r"(x) : "r12", "cc" : odd);
    return r;
odd:
    return r * 3;
}
NOINLINE static long loop(long n) {
    long i = 0, sum = 0;
again:
    asm goto("addq %1, %0\n\taddq $1, %1\n\tcmpq %2, %1\n\tjl %l[again]" : "+r"(sum), "+r"(i) : "r"(n) : "cc" : again);
    return sum;
}
NOINLINE static double real(double x) {
    asm goto("addsd %0, %0\n\tjmp %l[out]" : "+x"(x) : : : out);
    return -1;
out:
    return x;
}
int main(void) {
    for (int x = 0; x < 2; x++) {
        long kept[5], f = (long)clobbers, arg = x;
        asm volatile("push %%rbp\n\tmov %%rsp, %%rbp\n\tand $-16, %%rsp\n\tmov $1, %%ebx\n\tmov $2, %%r12d\n\tmov $3, %%r13d\n\tmov $4, %%r14d\n\tmov $5, %%r15d\n\tpush %%rdx\n\tpush %%rdx\n\t"
            "call *%%rax\n\tpop %%rdx\n\tpop %%rdx\n\tmov %%rbx, (%%rdx)\n\tmov %%r12, 8(%%rdx)\n\tmov %%r13, 16(%%rdx)\n\tmov %%r14, 24(%%rdx)\n\tmov %%r15, 32(%%rdx)\n\tmov %%rbp, %%rsp\n\tpop %%rbp"
            : "+a"(f), "+D"(arg) : "d"(kept) : USES_ALL, "rcx", "rsi", "r8", "r9", "r10", "r11", "memory", "cc");
        for (int i = 0; i < 5; i++) if (kept[i] != i + 1) return 1 + x;
    }
    if (clobbers(0) != 1 || clobbers(3) != 2) return 3;
    if (output(0) != 5 || output(7) != -12) return 4;
    int flag = 9;
    short mem = 0;
    if (in_out(1, &flag, &mem) != 11 || flag != 0 || mem != 7) return 5;
    if (in_out(-50, &flag, &mem) != -40 || flag != 1) return 6;
    if (in_out(10, &flag, &mem) != 1020 || in_out(11, &flag, &mem) != 2021) return 7;
    if (inlined(4) != -4 || inlined(5) != -15 || inlined(7) + inlined(8) != -29) return 8;
    if (loop(100) != 4950) return 9;
    return real(1.5) == 3.0 ? 0 : 10;
}
