#pragma once
#include "common.cuh"

// ============================================================
// Correctly Rounded Floating Constants
// ============================================================
// Converts the text of a floating constant exactly, with integers of a few thousand bits, and
// rounds once to the precision of its type. Arithmetic in double is wrong in the last place
// for about a third of all constants.

// value = mant * 2^exp, and mant has its top bit at `prec - 1` unless the value is subnormal.
struct BinFloat {
    uint64_t mant;
    int32_t  exp;
    bool     inf;
};

// Digits past these can't change the result of a double or an x87 long double except by making
// the value larger than a tie, which one extra non-zero digit does as well.
static constexpr uint32_t FP_MAX_DIGITS = 800;
static constexpr uint32_t FP_LIMBS      = 480; // 32-bit limbs: 5^5760 needs 418, and 66 bits are added

struct FpBig {
    uint32_t w[FP_LIMBS];
    uint32_t n; // limbs in use; the top one is not 0

    __host__ __device__ void mul_add(uint32_t m, uint32_t a) {
        uint64_t c = a;
        for (uint32_t i = 0; i < n; i++) { c += (uint64_t)w[i] * m; w[i] = (uint32_t)c; c >>= 32; }
        if (c && n < FP_LIMBS) w[n++] = (uint32_t)c;
    }
    __host__ __device__ void mul_pow5(uint32_t e) {
        for (; e >= 13; e -= 13) mul_add(1220703125u, 0); // 5^13 is the largest that fits 32 bits
        uint32_t p = 1;
        while (e--) p *= 5;
        if (p > 1) mul_add(p, 0);
    }
    __host__ __device__ uint32_t bits() const {
        if (n == 0) return 0;
        uint32_t b = 0;
        for (uint32_t t = w[n - 1]; t; t >>= 1) b++;
        return (n - 1) * 32 + b;
    }
    __host__ __device__ bool bit(uint32_t i) const { return i / 32 < n && ((w[i / 32] >> (i % 32)) & 1u); }
    __host__ __device__ void shl(uint32_t s) {
        const uint32_t ws = s / 32, bs = s % 32;
        if (n == 0 || s == 0) return;
        uint32_t nn = n + ws + 1;
        if (nn > FP_LIMBS) nn = FP_LIMBS;
        for (uint32_t i = nn; i-- > 0;) {
            const uint32_t hi = (i >= ws && i - ws < n) ? w[i - ws] : 0u;
            const uint32_t lo = (bs && i >= ws + 1 && i - ws - 1 < n) ? w[i - ws - 1] : 0u;
            w[i] = bs ? ((hi << bs) | (lo >> (32 - bs))) : hi;
        }
        n = nn;
        while (n > 0 && w[n - 1] == 0) n--;
    }
    __host__ __device__ int cmp(const FpBig& o) const {
        if (n != o.n) return n < o.n ? -1 : 1;
        for (uint32_t i = n; i-- > 0;) if (w[i] != o.w[i]) return w[i] < o.w[i] ? -1 : 1;
        return 0;
    }
    __host__ __device__ void sub(const FpBig& o) {
        int64_t b = 0;
        for (uint32_t i = 0; i < n; i++) {
            b += (int64_t)w[i] - (i < o.n ? o.w[i] : 0u);
            w[i] = (uint32_t)b;
            b >>= 32;
        }
        while (n > 0 && w[n - 1] == 0) n--;
    }
};

// Rounds {top, next} * 2^(exp - 64) to `prec` bits, half to even. `sticky` stands for any non-zero
// bits below, and `emin` is the exponent of the lowest bit of a subnormal.
__host__ __device__ __forceinline__ BinFloat fp_round(uint64_t top, uint64_t next, int32_t exp, bool sticky, int prec, int32_t emin, int32_t emax) {
    BinFloat r{0, 0, false};
    if (top == 0) { top = next; next = 0; exp -= 64; }
    if (top == 0) return r;
    while (!(top >> 63)) { top = (top << 1) | (next >> 63); next <<= 1; exp--; }
    int drop = 64 - prec;
    if (exp + drop < emin) drop = emin - exp;
    if (drop > 64) return r;
    const uint64_t m0 = drop == 64 ? 0 : top >> drop;
    const uint64_t below = drop == 0 ? next : top << (64 - drop); // the first dropped bit is on top
    const bool half = below >> 63;
    sticky |= (below << 1) != 0 || (drop != 0 && next != 0);
    uint64_t m = m0;
    exp += drop;
    if (half && (sticky || (m & 1u))) {
        m++;
        if (prec == 64 ? m == 0 : (m >> prec) != 0) { m = 1ULL << (prec - 1); exp++; }
    }
    r.mant = m;
    r.exp  = exp;
    r.inf  = m != 0 && exp + prec > emax;
    return r;
}

// Precision, lowest bit of a subnormal and exponent limit of the types.
struct FpFormat { int prec; int32_t emin, emax; };
static constexpr FpFormat FP_FMT_FLOAT   = {24, -149, 128};
static constexpr FpFormat FP_FMT_DOUBLE  = {53, -1074, 1024};
static constexpr FpFormat FP_FMT_LDOUBLE = {64, -16445, 16384};

// s[0, len) is digits with an optional point and exponent, and no suffix.
__host__ __device__ __noinline__ BinFloat fp_parse(const char* s, uint32_t len, bool is_hex, FpFormat fmt) {
    uint32_t i = is_hex ? 2u : 0u;
    uint64_t lead = 0, next = 0;   // the value of the first 19 decimal (16 hex) digits, and of 16 more hex ones
    uint32_t nd = 0, first = len;  // significant digits so far, and where they start
    int32_t  scale = 0;            // the value is digits * base^scale
    const uint32_t lead_max = is_hex ? 16u : 19u;
    bool point = false, sticky = false;
    uint32_t end = i;
    for (; i < len; i++) {
        const char c = s[i];
        if (c == '.') { point = true; continue; }
        int d = (c >= '0' && c <= '9') ? c - '0' : -1;
        if (is_hex && c >= 'a' && c <= 'f') d = c - 'a' + 10;
        if (is_hex && c >= 'A' && c <= 'F') d = c - 'A' + 10;
        if (d < 0) break;
        if (point) scale--;
        if (nd == 0 && d == 0) continue;
        if (nd == 0) first = i;
        if (nd < lead_max) lead = lead * (is_hex ? 16u : 10u) + (uint32_t)d;
        else if (is_hex && nd < 32) next |= (uint64_t)d << (4 * (31 - nd));
        else if (d) sticky = true;
        nd++;
    }
    end = i;
    int32_t e = 0;
    if (i < len) { // p or e
        i++;
        bool neg = false;
        if (i < len && (s[i] == '+' || s[i] == '-')) neg = s[i++] == '-';
        for (; i < len && s[i] >= '0' && s[i] <= '9'; i++) if (e < 100000000) e = e * 10 + (s[i] - '0');
        if (neg) e = -e;
    }
    if (nd == 0) return {0, 0, false};
    const uint32_t kept = nd < lead_max ? nd : lead_max;
    if (is_hex) return fp_round(lead, next, 4 * (scale + (int32_t)(nd - kept)) + e, sticky, fmt.prec, fmt.emin, fmt.emax);

    const int64_t mag = (int64_t)scale + nd + e; // the value is below 10^mag
    if (mag > (fmt.emax > 1024 ? 4940 : 310)) return {1, 0, true};
    if (mag < (fmt.emax > 1024 ? -4960 : -330)) return {0, 0, false};

    // Doubles hold both operands exactly, so one operation rounds once.
    if (nd <= 19 && lead < (1ULL << 53) && fmt.prec == 53 && scale + e >= -22 && scale + e <= 22) {
        const int32_t x = scale + e;
        double p = 1.0, dv = (double)lead;
        for (int32_t k = 0; k < (x < 0 ? -x : x); k++) p *= 10.0;
        dv = x < 0 ? dv / p : dv * p;
        uint64_t b;
        memcpy(&b, &dv, 8);
        return {(b & 0xFFFFFFFFFFFFFULL) | (1ULL << 52), (int32_t)(b >> 52) - 1075, false};
    }

    // num / den = value / 2^shift, both integers.
    FpBig num, den;
    num.n = den.n = 0;
    uint32_t used = 0;
    bool more = false;
    for (uint32_t p = first; p < end; p++) {
        if (s[p] == '.') continue;
        if (used < FP_MAX_DIGITS) { num.mul_add(10u, (uint32_t)(s[p] - '0')); used++; }
        else if (s[p] != '0') more = true;
    }
    if (more) { num.mul_add(10u, 1u); used++; }
    const int32_t x10 = scale + e + (int32_t)(nd - used); // value = num * 10^x10
    int32_t shift = x10;
    den.w[0] = 1; den.n = 1;
    if (x10 >= 0) num.mul_pow5((uint32_t)x10);
    else          den.mul_pow5((uint32_t)-x10);

    // Scale so that the quotient has 65 or 66 bits; they decide the rounding with the remainder.
    const int32_t want = 66 - ((int32_t)num.bits() - (int32_t)den.bits());
    if (want > 0) num.shl((uint32_t)want); else den.shl((uint32_t)-want);
    shift -= want;
    uint64_t hi = 0, lo = 0;
    FpBig& r = num;
    den.shl(66);
    for (int k = 66; k >= 0; k--) {
        hi = (hi << 1) | (lo >> 63);
        lo <<= 1;
        if (r.cmp(den) >= 0) { r.sub(den); lo |= 1u; }
        if (k) r.shl(1);
    }
    return fp_round(hi, lo, shift + 64, r.n != 0, fmt.prec, fmt.emin, fmt.emax);
}

// The bits of a double that holds the value, rounded to `fmt` first. Not for long double.
__host__ __device__ __forceinline__ uint64_t fp_to_double_bits(BinFloat v) {
    if (v.inf) return 0x7FF0000000000000ULL;
    if (v.mant == 0) return 0;
    uint64_t m = v.mant;
    int32_t  e = v.exp;
    while (!(m >> 52) && e > -1074) { m <<= 1; e--; }
    while (m >> 53) { m >>= 1; e++; }
    if (!(m >> 52)) return m; // subnormal
    return ((uint64_t)(e + 1075) << 52) | (m & 0xFFFFFFFFFFFFFULL);
}
