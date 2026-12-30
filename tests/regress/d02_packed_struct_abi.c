/* A packed struct with a misaligned member goes on the stack (class MEMORY); here it goes in registers, so calls to and from gcc's code break.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
struct __attribute__((packed)) p { char c; long l; };
long callee(struct p p, long k) __asm__("callee_impl");
__asm__(".text\ncallee_impl: movq 9(%rsp), %rax\n addq %rdi, %rax\n ret\n");
void test(void) {
struct p p = { 1, 0x123456 }; T(1, callee(p, 5) == 0x123456 + 5);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
