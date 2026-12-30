/* A packed bit-field is accessed with one load of its declared type, but an int field can span 5 bytes and a long one 9.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
#pragma pack(1)
struct a { unsigned a:3; unsigned long w:62; unsigned b:7; }; struct i { int x:11; int y:31; int z:6; };
#pragma pack()
struct i g = { 1, -1073741823, 3 };
void test(void) {
struct i l = { 1, 0, 3 }; T(1, g.y == -1073741823); l.y = 1 << 29; T(2, l.y == 1 << 29); T(3, l.z == 3); struct a s; __builtin_memset(&s, 0, sizeof s); s.w = 0x3123456789abcdefUL; T(4, s.w == 0x3123456789abcdefUL); s.b = 100; T(5, s.w == 0x3123456789abcdefUL); T(6, s.b == 100); T(7, s.a == 0);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
