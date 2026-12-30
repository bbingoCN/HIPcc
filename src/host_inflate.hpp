#pragma once
// Decoder for zlib streams (RFC 1950/1951), for debug sections that the assembler
// compressed. It runs on the CPU: where one symbol starts depends on all symbols
// before it, so a stream cannot be split over GPU cores.
#include <stddef.h>
#include <stdint.h>

namespace lk_inflate {
struct Huffman {
    uint16_t count[16], symbol[288];
    // Canonical codes from code lengths; false if they do not form a prefix code.
    bool build(const uint8_t* len, int n) {
        for (auto& c : count) c = 0;
        for (int i = 0; i < n; i++) count[len[i]]++;
        int left = 1;
        for (int l = 1; l < 16; l++) { left = left * 2 - count[l]; if (left < 0) return false; }
        uint16_t at[16]; at[1] = 0;
        for (int l = 1; l < 15; l++) at[l + 1] = at[l] + count[l];
        for (int i = 0; i < n; i++) if (len[i]) symbol[at[len[i]]++] = (uint16_t)i;
        return true;
    }
};
struct Bits {
    const uint8_t *p, *e; uint64_t v = 0; int n = 0; bool bad = false;
    void fill() { while (n <= 56 && p < e) { v |= (uint64_t)*p++ << n; n += 8; } }
    uint32_t get(int k) {
        if (n < k) fill();
        if (n < k) { bad = true; return 0; }
        uint32_t r = (uint32_t)(v & ((1ull << k) - 1)); v >>= k; n -= k;
        return r;
    }
    int decode(const Huffman& h) {
        if (n < 15) fill();
        int code = 0, first = 0, index = 0;
        for (int l = 1; l < 16; l++) {
            if (n < l) break;
            code |= (int)(v >> (l - 1) & 1);
            int c = h.count[l];
            if (code - c < first) { v >>= l; n -= l; return h.symbol[index + code - first]; }
            index += c; first = (first + c) << 1; code <<= 1;
        }
        bad = true;
        return 0;
    }
};
} // namespace lk_inflate

// Decodes exactly `size` bytes; false if the stream is damaged or has another length.
inline bool zlib_decode(const uint8_t* in, size_t in_size, uint8_t* out, size_t size) {
    using namespace lk_inflate;
    static const uint16_t len_base[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
    static const uint8_t  len_more[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
    static const uint16_t dist_base[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
    static const uint8_t  order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
    if (in_size < 6 || (in[0] & 15) != 8 || (in[0] * 256 + in[1]) % 31 || in[1] & 32) return false;
    Bits b{in + 2, in + in_size};
    size_t o = 0;
    for (bool last = false; !last && !b.bad;) {
        last = b.get(1);
        uint32_t type = b.get(2);
        if (type == 0) {
            b.get(b.n & 7);
            uint32_t len = b.get(16), inv = b.get(16);
            if (b.bad || (len ^ inv) != 0xffff || len > size - o) return false;
            while (len--) out[o++] = (uint8_t)b.get(8);
            continue;
        }
        if (type == 3) return false;
        uint8_t len[320]; Huffman lit, dist;
        if (type == 1) {
            for (int i = 0; i < 288; i++) len[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
            lit.build(len, 288);
            for (int i = 0; i < 30; i++) len[i] = 5;
            dist.build(len, 30);
        } else {
            int nl = b.get(5) + 257, nd = b.get(5) + 1, nc = b.get(4) + 4;
            if (nl > 286 || nd > 30) return false;
            for (int i = 0; i < 19; i++) len[order[i]] = i < nc ? (uint8_t)b.get(3) : 0;
            Huffman cl;
            if (!cl.build(len, 19)) return false;
            for (int i = 0; i < nl + nd;) {
                int s = b.decode(cl);
                if (b.bad) return false;
                if (s < 16) { len[i++] = (uint8_t)s; continue; }
                if (s == 16 && !i) return false;
                uint8_t v = s == 16 ? len[i - 1] : 0;
                int rep = s == 16 ? 3 + b.get(2) : s == 17 ? 3 + b.get(3) : 11 + b.get(7);
                if (i + rep > nl + nd) return false;
                while (rep--) len[i++] = v;
            }
            if (!lit.build(len, nl) || !dist.build(len + nl, nd)) return false;
        }
        while (!b.bad) {
            int s = b.decode(lit);
            if (b.bad || s == 256) break;
            if (s < 256) { if (o >= size) return false; out[o++] = (uint8_t)s; continue; }
            if (s > 285) return false;
            size_t n = len_base[s - 257] + b.get(len_more[s - 257]);
            int d = b.decode(dist);
            if (b.bad || d > 29) return false;
            size_t back = dist_base[d] + b.get(d < 4 ? 0 : d / 2 - 1);
            if (back > o || n > size - o) return false;
            for (; n--; o++) out[o] = out[o - back];
        }
    }
    if (b.bad || o != size) return false;
    b.get(b.n & 7);
    uint32_t want = 0, s1 = 1, s2 = 0;
    for (int i = 0; i < 4; i++) want = want << 8 | b.get(8);
    for (size_t i = 0; i < size;) {
        for (size_t e = i + 5552 < size ? i + 5552 : size; i < e; i++) { s1 += out[i]; s2 += s1; }
        s1 %= 65521; s2 %= 65521;
    }
    return !b.bad && want == (s2 << 16 | s1);
}
