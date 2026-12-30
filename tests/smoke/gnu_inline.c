// The real definition replaces the inline one, which is only for use in this file.
extern int low(int, int);
extern inline __attribute__((__gnu_inline__)) int low(int t, int p) { return t + p; }
int use1(int a) { return low(a, 1); }
int low(int t, int p) { if (p) return t * 2; return t; }
int use2(int a) { return low(a, 2); }
int main(void) { return use2(5) != 10 || use1(3) != 6; }
