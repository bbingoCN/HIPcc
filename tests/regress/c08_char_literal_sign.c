/* '\\377' and '\\x80' are 255 and 128; char is signed, so they are -1 and -128.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }

void test(void) {
T(1, '\377' == -1); T(2, '\x80' == -128); char c = '\xff'; T(3, c == '\xff'); switch (c) { case '\xff': break; default: T(4, 0); }
#if '\377' > 0
T(5, 0);
#endif
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
