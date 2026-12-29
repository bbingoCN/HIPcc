#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "zstd.h"
int main(int c, char** v) {
    FILE* f = fopen(v[1], "rb"); fseek(f, 0, SEEK_END); size_t n = ftell(f); rewind(f);
    char *s = malloc(n), *d = malloc(n); size_t cap = ZSTD_compressBound(n); unsigned char* z = malloc(cap);
    if (fread(s, 1, n, f) != n) return 2;
    int levels[] = {1, 3, 9, 19};
    for (int i = 0; i < 4; i++) {
        size_t k = ZSTD_compress(z, cap, s, n, levels[i]);
        if (ZSTD_isError(k)) { printf("L%d error %s\n", levels[i], ZSTD_getErrorName(k)); return 1; }
        unsigned h = 2166136261u; for (size_t j = 0; j < k; j++) h = (h ^ z[j]) * 16777619u;
        size_t r = ZSTD_decompress(d, n, z, k);
        printf("L%d %zu -> %zu hash %08x roundtrip %s\n", levels[i], n, k, h, r == n && !memcmp(s, d, n) ? "ok" : "BAD");
    }
}
