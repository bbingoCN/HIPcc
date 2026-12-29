/* C99 6.7.8p14: a char array's string initializer may be enclosed in braces. */
static const unsigned char table[3][9] = { { "" }, { "a" }, { "abc" } };
static const char nested[2][2][5] = { { { "x" }, "yy" }, { { "zzz" }, { "w", } } };
static const char single[9] = { "ab" "cd" };
static const char inferred[] = { "hello" };
struct S { int n; char s[6]; } structs[2] = { { 1, { "one" } }, { 2, "two" } };

static int eq(const void *p, const char *q) {
    const char *a = p;
    while (*a && *a == *q) { a++; q++; }
    return *a == *q;
}
int main(void) {
    static const char lstatic[2][4] = { { "q" }, { "rs" } };
    const char local[2][4] = { { "t" }, { "uv" } };
    char lone[8] = { "xyz" };
    char linferred[] = { "four" };
    char chars[4] = { "abc"[1], 'd' }; /* braces around expressions, not a string */
    const char *ptrs[] = { "one" };      /* one pointer, not four bytes */
    int bad = 0;
    if (!eq(table[0], "") || !eq(table[1], "a") || !eq(table[2], "abc")) bad |= 1;
    if (!eq(nested[0][0], "x") || !eq(nested[0][1], "yy") || !eq(nested[1][0], "zzz") || !eq(nested[1][1], "w")) bad |= 2;
    if (!eq(single, "abcd")) bad |= 4;
    if (sizeof inferred != 6 || !eq(inferred, "hello")) bad |= 8;
    if (!eq(structs[0].s, "one") || !eq(structs[1].s, "two") || structs[1].n != 2) bad |= 16;
    if (!eq(chars, "bd") || sizeof ptrs != sizeof(char *) || !eq(ptrs[0], "one")) bad |= 32;
    if (!eq(lstatic[0], "q") || !eq(lstatic[1], "rs")) bad |= 64;
    if (!eq(local[0], "t") || !eq(local[1], "uv") || !eq(lone, "xyz") || sizeof linferred != 5 || !eq(linferred, "four")) bad |= 128;
    return bad;
}
