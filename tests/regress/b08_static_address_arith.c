/* Address constants: the scale ignores casts and a leading `&`, and `N + p` or a cast struct pointer gives garbage.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
static int arr[64]; struct s { int a, b[5]; } st; struct pt { short x, y; } pts[9];
int *p1 = &arr[9] - 2, *p2 = &arr[1] + 1, *p3 = 3 + arr, *p4 = &2[arr]; char *c1 = (char *)arr + 5, *c2 = (char *)(arr + 1) + 1; short *h = (short *)arr + 3;
int *q1 = &(&st)->b[3], *q2 = &((struct s *)&st)->a; long l = (long)arr + 4; struct pt *pp = &pts[1] + 1; int *t[] = { (int *)((char *)arr + 8), &arr[5] - 1, arr };
void test(void) {
T(1, p1 == arr + 7); T(2, p2 == arr + 2); T(3, p3 == arr + 3); T(4, p4 == arr + 2); T(5, c1 == (char *)arr + 5); T(6, c2 == (char *)arr + 5); T(7, h == (short *)arr + 3);
T(8, q1 == &st.b[3]); T(9, q2 == &st.a); T(10, l == (long)arr + 4); T(11, pp == pts + 2); T(12, t[0] == arr + 2); T(13, t[1] == arr + 4); T(14, t[2] == arr);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
