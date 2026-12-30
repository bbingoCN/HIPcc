// gcc's builtins for single SSE instructions, and vectors as arguments and results.
typedef char v16qi __attribute__((vector_size(16)));
typedef short v8hi __attribute__((vector_size(16)));
typedef int v4si __attribute__((vector_size(16)));
typedef long long v2di __attribute__((vector_size(16)));
typedef float v4sf __attribute__((vector_size(16)));
typedef double v2df __attribute__((vector_size(16)));
typedef char v8qi __attribute__((vector_size(8)));

static int same(const void *a, const void *b, int n) { const char *p = a, *q = b; for (int i = 0; i < n; i++) if (p[i] != q[i]) return 0; return 1; }
static int is(v16qi a, v16qi b) { return same(&a, &b, 16); }
#define IS(v, ...) is((v16qi)(v), (v16qi)__VA_ARGS__)

// The search for one of four characters from gcc's own lexer
static const char *find(const char *s, char c) {
    const v16qi want = { c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c };
    for (;; s += 16) {
        unsigned hits = __builtin_ia32_pmovmskb128(__builtin_ia32_pcmpeqb128(__builtin_ia32_loaddqu(s), want));
        if (hits) return s + __builtin_ctz(hits);
    }
}

int main(void) {
    const v4si a = { 1, -2, 300, 0x7fffffff }, b = { 5, 6, -7, 1 };
    const v8hi h = { 1, -2, 30000, -30000, 5, 6, 7, 8 }, k = { 2, 2, 30000, 30000, 1, 1, 1, 1 };
    const v4sf f = { 1.5f, -2, 4, 16 }, g = { 2, 2, 2, 2 };
    const v2df d = { 2.25, -8 }, e = { 1, 1 };
    char buf[40] = "the quick brown fox jumps over it";
    float out[5];
    if (find(buf, 'j') != buf + 20 || find(buf, 't') != buf) return 1;
    if (!IS(__builtin_ia32_paddsw128(h, k), (v8hi){ 3, 0, 32767, 0, 6, 7, 8, 9 }) || !IS(__builtin_ia32_pmulhw128(h, k), (v8hi){ 0, -1, 13732, -13733 })) return 2;
    if (!IS(__builtin_ia32_pcmpgtd128(a, b), (v4si){ 0, 0, -1, -1 }) || !IS(__builtin_ia32_pmaddwd128(h, k), (v4si){ -2, 0, 11, 15 })) return 3;
    if (!IS(__builtin_ia32_packssdw128(a, b), (v8hi){ 1, -2, 300, 32767, 5, 6, -7, 1 }) || !IS(__builtin_ia32_punpckhdq128(a, b), (v4si){ 300, -7, 0x7fffffff, 1 })) return 4;
    if (!IS(__builtin_ia32_pslldi128(a, 4), (v4si){ 16, -32, 4800, -16 }) || !IS(__builtin_ia32_psradi128(a, 1), (v4si){ 0, -1, 150, 0x3fffffff })) return 5;
    if (!IS(__builtin_ia32_pslldqi128((v2di)a, 32), (v2di)(v4si){ 0, 1, -2, 300 }) || !IS(__builtin_ia32_pshufd(a, 0x1B), (v4si){ 0x7fffffff, 300, -2, 1 })) return 6;
    if (!IS(__builtin_ia32_sqrtps((v4sf){ 1, 4, 9, 16 }), (v4sf){ 1, 2, 3, 4 }) || !IS(__builtin_ia32_minps(f, g), (v4sf){ 1.5f, -2, 2, 2 }) || !IS(__builtin_ia32_addss(f, g), (v4sf){ 3.5f, -2, 4, 16 })) return 7;
    if (!IS(__builtin_ia32_cvttps2dq(f), (v4si){ 1, -2, 4, 16 }) || !IS(__builtin_ia32_cvtdq2pd(b), (v2df){ 5, 6 }) || !IS(__builtin_ia32_shufps(f, g, 0x44), (v4sf){ 1.5f, -2, 2, 2 })) return 8;
    if (__builtin_ia32_movmskps(f) != 2 || __builtin_ia32_movmskpd(d) != 2 || !IS(__builtin_ia32_maxpd(d, e), (v2df){ 2.25, 1 }) || !IS((v4si)__builtin_ia32_cmpltps(f, g), (v4si){ -1, -1, 0, 0 })) return 9;
    __builtin_ia32_storeups(out + 1, f);
    if (out[1] != 1.5f || out[4] != 16 || !IS(__builtin_ia32_loadups(out + 1), f)) return 10;
    return 0;
}
