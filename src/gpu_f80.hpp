#pragma once
#include "common.hpp"

// ============================================================
// x87 80-bit extended precision in integer arithmetic. The GPU has no such type, but constants
// of type long double have to be computed exactly as the x87 would.
// ============================================================
struct F80 {
    uint64_t man; // explicit leading bit
    uint16_t se;  // sign and biased exponent
};

namespace f80 {

using u128 = unsigned __int128;

static constexpr int32_t BIAS = 16383;

// A finite nonzero number is (-1)^neg * man * 2^(exp - 63), and the top bit of man is set.
struct Parts { bool neg, zero, inf, nan; int32_t exp; uint64_t man; };

__host__ __device__ __forceinline__ int top_bit(uint64_t v) { // of a nonzero value
    int n = 0;
    for (int s = 32; s > 0; s >>= 1) if (v >> s) { v >>= s; n += s; }
    return n;
}

__host__ __device__ inline Parts unpack(F80 v) {
    Parts p{};
    p.neg = (v.se >> 15) != 0;
    const int32_t e = v.se & 0x7FFF;
    if (e == 0x7FFF) { p.inf = (v.man << 1) == 0; p.nan = !p.inf; return p; }
    if (v.man == 0) { p.zero = true; return p; }
    const int sh = 63 - top_bit(v.man);
    p.man = v.man << sh;
    p.exp = (e ? e : 1) - BIAS - sh;
    return p;
}

__host__ __device__ __forceinline__ F80 zero(bool neg) { return {0, (uint16_t)(neg ? 0x8000 : 0)}; }
__host__ __device__ __forceinline__ F80 inf(bool neg)  { return {1ULL << 63, (uint16_t)(neg ? 0xFFFF : 0x7FFF)}; }
__host__ __device__ __forceinline__ F80 nan()          { return {3ULL << 62, 0xFFFF}; } // what the x87 makes of 0/0

// Rounds m * 2^(exp - 127) to nearest even. `sticky`: the exact value is a bit larger.
__host__ __device__ inline F80 round(bool neg, int32_t exp, u128 m, bool sticky) {
    if (m == 0) return zero(neg);
    while (!(m >> 127)) { m <<= 1; exp--; } // callers pass nearly normalized values
    int32_t e = exp + BIAS;
    if (e <= 0) { // subnormal
        const int32_t sh = 1 - e;
        if (sh >= 128) { sticky = true; m = 0; }
        else if (sh > 0) { sticky |= (m << (128 - sh)) != 0; m >>= sh; }
        e = 0;
    }
    uint64_t man = (uint64_t)(m >> 64);
    const uint64_t low = (uint64_t)m;
    const uint64_t half = 1ULL << 63;
    if (low > half || (low == half && (sticky || (man & 1)))) {
        man++;
        if (man == 0) { man = half; e++; }
    }
    if (e == 0 && (man >> 63)) e = 1; // rounded up to the smallest normal number
    if (e >= 0x7FFF) return inf(neg);
    return {man, (uint16_t)((neg ? 0x8000 : 0) | e)};
}

__host__ __device__ inline F80 from_u128(bool neg, u128 v) { return v ? round(neg, 127, v, false) : zero(neg); }

__host__ __device__ inline F80 from_double(double d) {
    uint64_t b; memcpy(&b, &d, 8);
    const bool neg = (b >> 63) != 0;
    const int32_t e = (int32_t)((b >> 52) & 0x7FF);
    const uint64_t f = b & 0xFFFFFFFFFFFFFULL;
    if (e == 0x7FF) return f ? F80{(3ULL << 62) | (f << 11), (uint16_t)(neg ? 0xFFFF : 0x7FFF)} : inf(neg);
    if (e == 0 && f == 0) return zero(neg);
    return round(neg, (e ? e : 1) - 1023 + 11 + 64, (u128)(e ? f | (1ULL << 52) : f), false);
}

// To an IEEE format with `mbits` stored mantissa bits and the exponent bias `bias`.
__host__ __device__ inline uint64_t narrow(F80 v, int mbits, int32_t bias) {
    const Parts p = unpack(v);
    const int32_t emax = 2 * bias + 1;
    const int sign_bit = (mbits == 23) ? 31 : 63;
    const uint64_t sign = (uint64_t)p.neg << sign_bit;
    if (p.nan) return sign | ((uint64_t)emax << mbits) | (1ULL << (mbits - 1)) | ((v.man << 1) >> (64 - mbits));
    if (p.inf) return sign | ((uint64_t)emax << mbits);
    if (p.zero) return sign;
    int32_t e = p.exp + bias;
    if (e >= emax) return sign | ((uint64_t)emax << mbits);
    int drop = 63 - mbits;
    if (e <= 0) { drop += 1 - e; e = 0; }
    if (drop > 64) return sign;
    uint64_t m = (drop == 64) ? 0 : p.man >> drop;
    const uint64_t rest = (drop == 64) ? p.man : p.man << (64 - drop);
    if (rest > (1ULL << 63) || (rest == (1ULL << 63) && (m & 1))) m++;
    // The leading bit adds itself to the exponent field, and so does a carry out of the mantissa.
    const uint64_t r = ((uint64_t)(e ? e - 1 : 0) << mbits) + m;
    return sign | ((r >> mbits) >= (uint64_t)emax ? (uint64_t)emax << mbits : r);
}
__host__ __device__ inline double to_double(F80 v) { const uint64_t b = narrow(v, 52, 1023); double d; memcpy(&d, &b, 8); return d; }
__host__ __device__ inline float  to_float(F80 v)  { const uint32_t b = (uint32_t)narrow(v, 23, 127); float f; memcpy(&f, &b, 4); return f; }

// Truncates to the magnitude of an integer; values of 2^128 and up have no result.
__host__ __device__ inline u128 magnitude(F80 v) {
    const Parts p = unpack(v);
    if (p.zero || p.inf || p.nan || p.exp < 0 || p.exp > 127) return 0;
    return p.exp >= 63 ? (u128)p.man << (p.exp - 63) : (u128)(p.man >> (63 - p.exp));
}

__host__ __device__ __forceinline__ bool is_nan(F80 v)  { return (v.se & 0x7FFF) == 0x7FFF && (v.man << 1) != 0; }
__host__ __device__ __forceinline__ bool is_zero(F80 v) { return (v.se & 0x7FFF) == 0 && v.man == 0; }
__host__ __device__ __forceinline__ F80  neg(F80 v)     { v.se ^= 0x8000; return v; }

__host__ __device__ inline F80 add(F80 x, F80 y) {
    if (is_nan(x)) return x;
    if (is_nan(y)) return y;
    Parts a = unpack(x), b = unpack(y);
    if (a.inf) return (b.inf && a.neg != b.neg) ? nan() : x;
    if (b.inf) return y;
    if (a.zero) return (b.zero && a.neg != b.neg) ? zero(false) : b.zero ? x : y;
    if (b.zero) return x;
    if (a.exp < b.exp || (a.exp == b.exp && a.man < b.man)) { const Parts t = a; a = b; b = t; }
    const int32_t d = a.exp - b.exp;
    // One bit of headroom for the carry.
    const u128 am = (u128)a.man << 63;
    u128 bm = (u128)b.man << 63;
    bool sticky = false;
    if (d >= 127) { bm = 0; sticky = true; }
    else if (d > 0) { sticky = (bm << (128 - d)) != 0; bm >>= d; }
    if (a.neg == b.neg) return round(a.neg, a.exp + 1, am + bm, sticky);
    if (am == bm && !sticky) return zero(false);
    // With bits lost, the difference is a bit less than am - bm: that is 1 less, and then a bit more.
    return round(a.neg, a.exp + 1, am - bm - (sticky ? 1 : 0), sticky);
}
__host__ __device__ inline F80 sub(F80 x, F80 y) { return is_nan(y) ? y : add(x, neg(y)); }

__host__ __device__ inline F80 mul(F80 x, F80 y) {
    if (is_nan(x)) return x;
    if (is_nan(y)) return y;
    const Parts a = unpack(x), b = unpack(y);
    const bool n = a.neg != b.neg;
    if (a.inf || b.inf) return (a.zero || b.zero) ? nan() : inf(n);
    if (a.zero || b.zero) return zero(n);
    return round(n, a.exp + b.exp + 1, (u128)a.man * b.man, false);
}

__host__ __device__ inline F80 div(F80 x, F80 y) {
    if (is_nan(x)) return x;
    if (is_nan(y)) return y;
    const Parts a = unpack(x), b = unpack(y);
    const bool n = a.neg != b.neg;
    if (a.inf) return b.inf ? nan() : inf(n);
    if (b.inf) return zero(n);
    if (b.zero) return a.zero ? nan() : inf(n);
    if (a.zero) return zero(n);
    u128 rem = a.man, q = 0;
    for (int i = 0; i < 128; i++) { // one quotient bit at a time; the first is the integer part
        q <<= 1;
        if (rem >= b.man) { rem -= b.man; q |= 1; }
        rem <<= 1;
    }
    return round(n, a.exp - b.exp, q, rem != 0);
}

// -1, 0, 1, or 2 if a NaN is involved
__host__ __device__ inline int cmp(F80 x, F80 y) {
    if (is_nan(x) || is_nan(y)) return 2;
    if (is_zero(x) && is_zero(y)) return 0;
    const bool xn = (x.se >> 15) != 0, yn = (y.se >> 15) != 0;
    if (xn != yn) return xn ? -1 : 1;
    const u128 a = ((u128)(x.se & 0x7FFF) << 64) | x.man, b = ((u128)(y.se & 0x7FFF) << 64) | y.man;
    return a == b ? 0 : ((a < b) != xn ? -1 : 1);
}

// The value of a decimal or hexadecimal floating constant, correctly rounded. Digits after the
// 100th only count as "a bit more".
__host__ __device__ __noinline__ inline F80 parse(const char* s, uint32_t len) {
    static constexpr uint32_t WORDS = 544; // 10^4932 and 2^16500 fit
    uint32_t i = 0;
    const bool hex = len > 2 && s[0] == '0' && (s[1] | 32) == 'x';
    if (hex) i = 2;
    bool sticky = false, dot = false;
    int32_t scale = 0; // decimal digits after the point, or binary ones if hex
    uint32_t ndig = 0;
    u128 hm = 0;
    uint32_t w[WORDS];
    uint32_t n = 0;
    auto mul_add = [&](uint32_t m, uint32_t c) {
        uint64_t carry = c;
        for (uint32_t k = 0; k < n; k++) { carry += (uint64_t)w[k] * m; w[k] = (uint32_t)carry; carry >>= 32; }
        if (carry && n < WORDS) w[n++] = (uint32_t)carry;
    };
    for (; i < len; i++) {
        const char c = s[i];
        if (c == '.') { dot = true; continue; }
        int d;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (hex && (c | 32) >= 'a' && (c | 32) <= 'f') d = (c | 32) - 'a' + 10;
        else break;
        if (ndig == 0 && d == 0) { if (dot) scale += hex ? 4 : 1; continue; } // leading zeros
        if (ndig < (hex ? 31u : 100u)) {
            ndig++;
            if (hex) hm = (hm << 4) | (u128)d; else mul_add(10u, (uint32_t)d);
            if (dot) scale += hex ? 4 : 1;
        } else {
            sticky |= d != 0;
            if (!dot) scale -= hex ? 4 : 1;
        }
    }
    int32_t ex = 0;
    if (i < len && (s[i] | 32) == (hex ? 'p' : 'e')) {
        i++;
        bool en = false;
        if (i < len && (s[i] == '-' || s[i] == '+')) en = s[i++] == '-';
        for (; i < len && s[i] >= '0' && s[i] <= '9'; i++) if (ex < 1000000) ex = ex * 10 + (s[i] - '0');
        if (en) ex = -ex;
    }
    ex -= scale;
    if (ndig == 0) return zero(false);
    if (hex) return ex > 40000 ? inf(false) : ex < -40000 ? zero(false) : round(false, ex + 127, hm, sticky);
    if (ex + (int32_t)ndig > 4940) return inf(false);
    if (ex + (int32_t)ndig < -4960) return zero(false);
    int32_t bin = 0; // the value is w * 2^bin
    if (ex >= 0) {
        for (; ex >= 9; ex -= 9) mul_add(1000000000u, 0u);
        for (; ex > 0; ex--) mul_add(10u, 0u);
    } else {
        // Divides by 5^k after shifting far enough left to be left with more than 64 bits.
        const uint32_t k = (uint32_t)-ex;
        const uint32_t up = (k * 2322u / 1000u + 96u) / 32u + 1u;
        for (uint32_t j = n; j > 0; j--) w[j - 1u + up] = w[j - 1u];
        for (uint32_t j = 0; j < up; j++) w[j] = 0;
        n += up;
        bin = -(int32_t)k - (int32_t)(up * 32u);
        auto div_small = [&](uint32_t by) {
            uint64_t r = 0;
            for (uint32_t j = n; j > 0; j--) { r = (r << 32) | w[j - 1u]; w[j - 1u] = (uint32_t)(r / by); r %= by; }
            while (n > 1 && w[n - 1u] == 0) n--;
            sticky |= r != 0;
        };
        uint32_t left = k;
        for (; left >= 13u; left -= 13u) div_small(1220703125u); // 5^13
        for (; left > 0u; left--) div_small(5u);
    }
    u128 m = 0;
    uint32_t taken = 0;
    for (; taken < 4u; taken++) m = (m << 32) | (taken < n ? w[n - 1u - taken] : 0u);
    // The top word can have leading zeros: 97 bits or more are left, and round() needs 65.
    for (uint32_t j = 0; j + 4u < n; j++) sticky |= w[j] != 0;
    return round(false, bin + (int32_t)(n * 32u) - 1, m, sticky);
}

} // namespace f80
