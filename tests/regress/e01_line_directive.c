/* #line and `# 100 "file"` are ignored: __LINE__ and __FILE__ stay those of the file.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }

void test(void) {
#line 100 "foo.y"
T(1, __LINE__ == 100); T(2, __FILE__[0] == 'f');
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
