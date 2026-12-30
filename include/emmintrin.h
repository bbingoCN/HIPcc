#ifndef _HIP_CC_EMMINTRIN_H
#define _HIP_CC_EMMINTRIN_H

/* SSE2 in plain C; see xmmintrin.h. */

#include <xmmintrin.h>

typedef double __m128d __attribute__((__vector_size__(16), __may_alias__));
typedef long long __m128i __attribute__((__vector_size__(16), __may_alias__));
typedef double __v2df __attribute__((__vector_size__(16)));
typedef long long __v2di __attribute__((__vector_size__(16)));
typedef unsigned long long __v2du __attribute__((__vector_size__(16)));
typedef short __v8hi __attribute__((__vector_size__(16)));
typedef unsigned short __v8hu __attribute__((__vector_size__(16)));
typedef char __v16qi __attribute__((__vector_size__(16)));
typedef signed char __v16qs __attribute__((__vector_size__(16)));
typedef unsigned char __v16qu __attribute__((__vector_size__(16)));

#define _MM_SHUFFLE2(x, y) (((x) << 1) | (y))

extern double sqrt(double);

static __inline __m128d _mm_add_pd(__m128d __a, __m128d __b) { return __a + __b; }
static __inline __m128d _mm_add_sd(__m128d __a, __m128d __b) { __a[0] = __a[0] + __b[0]; return __a; }
static __inline __m128d _mm_sub_pd(__m128d __a, __m128d __b) { return __a - __b; }
static __inline __m128d _mm_sub_sd(__m128d __a, __m128d __b) { __a[0] = __a[0] - __b[0]; return __a; }
static __inline __m128d _mm_mul_pd(__m128d __a, __m128d __b) { return __a * __b; }
static __inline __m128d _mm_mul_sd(__m128d __a, __m128d __b) { __a[0] = __a[0] * __b[0]; return __a; }
static __inline __m128d _mm_div_pd(__m128d __a, __m128d __b) { return __a / __b; }
static __inline __m128d _mm_div_sd(__m128d __a, __m128d __b) { __a[0] = __a[0] / __b[0]; return __a; }
static __inline __m128d _mm_min_pd(__m128d __a, __m128d __b) { __m128d __r = __a; for (int __k = 0; __k < 2; __k++) __r[__k] = __a[__k] < __b[__k] ? __a[__k] : __b[__k]; return __r; }
static __inline __m128d _mm_min_sd(__m128d __a, __m128d __b) { __a[0] = __a[0] < __b[0] ? __a[0] : __b[0]; return __a; }
static __inline __m128d _mm_max_pd(__m128d __a, __m128d __b) { __m128d __r = __a; for (int __k = 0; __k < 2; __k++) __r[__k] = __a[__k] > __b[__k] ? __a[__k] : __b[__k]; return __r; }
static __inline __m128d _mm_max_sd(__m128d __a, __m128d __b) { __a[0] = __a[0] > __b[0] ? __a[0] : __b[0]; return __a; }
static __inline __m128d _mm_sqrt_pd(__m128d __a) { for (int __k = 0; __k < 2; __k++) __a[__k] = sqrt(__a[__k]); return __a; }
static __inline __m128d _mm_sqrt_sd(__m128d __a, __m128d __b) { __a[0] = sqrt(__b[0]); return __a; }
static __inline __m128d _mm_and_pd(__m128d __a, __m128d __b) { return (__m128d)((__v2di)__a & (__v2di)__b); }
static __inline __m128i _mm_and_si128(__m128i __a, __m128i __b) { return __a & __b; }
static __inline __m128d _mm_andnot_pd(__m128d __a, __m128d __b) { return (__m128d)(~(__v2di)__a & (__v2di)__b); }
static __inline __m128i _mm_andnot_si128(__m128i __a, __m128i __b) { return ~__a & __b; }
static __inline __m128d _mm_or_pd(__m128d __a, __m128d __b) { return (__m128d)((__v2di)__a | (__v2di)__b); }
static __inline __m128i _mm_or_si128(__m128i __a, __m128i __b) { return __a | __b; }
static __inline __m128d _mm_xor_pd(__m128d __a, __m128d __b) { return (__m128d)((__v2di)__a ^ (__v2di)__b); }
static __inline __m128i _mm_xor_si128(__m128i __a, __m128i __b) { return __a ^ __b; }
static __inline __m128d _mm_cmpeq_pd(__m128d __a, __m128d __b) { return (__m128d)(__a == __b); }
static __inline __m128d _mm_cmpeq_sd(__m128d __a, __m128d __b) { __m128d __r = __a; ((long long *)&__r)[0] = -(long long)(__a[0] == __b[0]); return __r; }
static __inline __m128d _mm_cmplt_pd(__m128d __a, __m128d __b) { return (__m128d)(__a < __b); }
static __inline __m128d _mm_cmplt_sd(__m128d __a, __m128d __b) { __m128d __r = __a; ((long long *)&__r)[0] = -(long long)(__a[0] < __b[0]); return __r; }
static __inline __m128d _mm_cmple_pd(__m128d __a, __m128d __b) { return (__m128d)(__a <= __b); }
static __inline __m128d _mm_cmple_sd(__m128d __a, __m128d __b) { __m128d __r = __a; ((long long *)&__r)[0] = -(long long)(__a[0] <= __b[0]); return __r; }
static __inline __m128d _mm_cmpgt_pd(__m128d __a, __m128d __b) { return (__m128d)(__a > __b); }
static __inline __m128d _mm_cmpgt_sd(__m128d __a, __m128d __b) { __m128d __r = __a; ((long long *)&__r)[0] = -(long long)(__a[0] > __b[0]); return __r; }
static __inline __m128d _mm_cmpge_pd(__m128d __a, __m128d __b) { return (__m128d)(__a >= __b); }
static __inline __m128d _mm_cmpge_sd(__m128d __a, __m128d __b) { __m128d __r = __a; ((long long *)&__r)[0] = -(long long)(__a[0] >= __b[0]); return __r; }
static __inline __m128d _mm_cmpneq_pd(__m128d __a, __m128d __b) { return (__m128d)(__a != __b); }
static __inline __m128d _mm_cmpneq_sd(__m128d __a, __m128d __b) { __m128d __r = __a; ((long long *)&__r)[0] = -(long long)(__a[0] != __b[0]); return __r; }
static __inline __m128d _mm_cmpnlt_pd(__m128d __a, __m128d __b) { __m128d __r = __a; for (int __k = 0; __k < 2; __k++) ((long long *)&__r)[__k] = -(long long)(!(__a[__k] < __b[__k])); return __r; }
static __inline __m128d _mm_cmpnlt_sd(__m128d __a, __m128d __b) { __m128d __r = __a; ((long long *)&__r)[0] = -(long long)(!(__a[0] < __b[0])); return __r; }
static __inline __m128d _mm_cmpnle_pd(__m128d __a, __m128d __b) { __m128d __r = __a; for (int __k = 0; __k < 2; __k++) ((long long *)&__r)[__k] = -(long long)(!(__a[__k] <= __b[__k])); return __r; }
static __inline __m128d _mm_cmpnle_sd(__m128d __a, __m128d __b) { __m128d __r = __a; ((long long *)&__r)[0] = -(long long)(!(__a[0] <= __b[0])); return __r; }
static __inline __m128d _mm_cmpngt_pd(__m128d __a, __m128d __b) { __m128d __r = __a; for (int __k = 0; __k < 2; __k++) ((long long *)&__r)[__k] = -(long long)(!(__a[__k] > __b[__k])); return __r; }
static __inline __m128d _mm_cmpngt_sd(__m128d __a, __m128d __b) { __m128d __r = __a; ((long long *)&__r)[0] = -(long long)(!(__a[0] > __b[0])); return __r; }
static __inline __m128d _mm_cmpnge_pd(__m128d __a, __m128d __b) { __m128d __r = __a; for (int __k = 0; __k < 2; __k++) ((long long *)&__r)[__k] = -(long long)(!(__a[__k] >= __b[__k])); return __r; }
static __inline __m128d _mm_cmpnge_sd(__m128d __a, __m128d __b) { __m128d __r = __a; ((long long *)&__r)[0] = -(long long)(!(__a[0] >= __b[0])); return __r; }
static __inline __m128d _mm_cmpord_pd(__m128d __a, __m128d __b) { __m128d __r = __a; for (int __k = 0; __k < 2; __k++) ((long long *)&__r)[__k] = -(long long)(__a[__k] == __a[__k] && __b[__k] == __b[__k]); return __r; }
static __inline __m128d _mm_cmpord_sd(__m128d __a, __m128d __b) { __m128d __r = __a; ((long long *)&__r)[0] = -(long long)(__a[0] == __a[0] && __b[0] == __b[0]); return __r; }
static __inline __m128d _mm_cmpunord_pd(__m128d __a, __m128d __b) { __m128d __r = __a; for (int __k = 0; __k < 2; __k++) ((long long *)&__r)[__k] = -(long long)(__a[__k] != __a[__k] || __b[__k] != __b[__k]); return __r; }
static __inline __m128d _mm_cmpunord_sd(__m128d __a, __m128d __b) { __m128d __r = __a; ((long long *)&__r)[0] = -(long long)(__a[0] != __a[0] || __b[0] != __b[0]); return __r; }
static __inline int _mm_comieq_sd(__m128d __a, __m128d __b) { return __a[0] == __b[0]; }
static __inline int _mm_ucomieq_sd(__m128d __a, __m128d __b) { return __a[0] == __b[0]; }
static __inline int _mm_comilt_sd(__m128d __a, __m128d __b) { return __a[0] < __b[0]; }
static __inline int _mm_ucomilt_sd(__m128d __a, __m128d __b) { return __a[0] < __b[0]; }
static __inline int _mm_comile_sd(__m128d __a, __m128d __b) { return __a[0] <= __b[0]; }
static __inline int _mm_ucomile_sd(__m128d __a, __m128d __b) { return __a[0] <= __b[0]; }
static __inline int _mm_comigt_sd(__m128d __a, __m128d __b) { return __a[0] > __b[0]; }
static __inline int _mm_ucomigt_sd(__m128d __a, __m128d __b) { return __a[0] > __b[0]; }
static __inline int _mm_comige_sd(__m128d __a, __m128d __b) { return __a[0] >= __b[0]; }
static __inline int _mm_ucomige_sd(__m128d __a, __m128d __b) { return __a[0] >= __b[0]; }
static __inline int _mm_comineq_sd(__m128d __a, __m128d __b) { return __a[0] != __b[0]; }
static __inline int _mm_ucomineq_sd(__m128d __a, __m128d __b) { return __a[0] != __b[0]; }
static __inline __m128d _mm_set_pd(double __b, double __a) { __m128d __r; __r[0] = __a; __r[1] = __b; return __r; }
static __inline __m128d _mm_setr_pd(double __a, double __b) { return _mm_set_pd(__b, __a); }
static __inline __m128d _mm_set1_pd(double __a) { return _mm_set_pd(__a, __a); }
static __inline __m128d _mm_set_sd(double __a) { return _mm_set_pd(0, __a); }
static __inline __m128d _mm_setzero_pd(void) { return _mm_set_pd(0, 0); }
#define _mm_set_pd1 _mm_set1_pd
#define _mm_undefined_pd _mm_setzero_pd
static __inline __m128d _mm_loadu_pd(const double *__p) { __m128d __r; __builtin_memcpy(&__r, __p, 16); return __r; }
#define _mm_load_pd _mm_loadu_pd
static __inline __m128d _mm_load_sd(const double *__p) { return _mm_set_sd(*__p); }
static __inline __m128d _mm_load1_pd(const double *__p) { return _mm_set1_pd(*__p); }
#define _mm_load_pd1 _mm_load1_pd
#define _mm_loaddup_pd _mm_load1_pd
static __inline __m128d _mm_loadr_pd(const double *__p) { return _mm_set_pd(__p[0], __p[1]); }
static __inline __m128d _mm_loadl_pd(__m128d __a, const double *__p) { __a[0] = *__p; return __a; }
static __inline __m128d _mm_loadh_pd(__m128d __a, const double *__p) { __a[1] = *__p; return __a; }
static __inline void _mm_storeu_pd(double *__p, __m128d __a) { __builtin_memcpy(__p, &__a, 16); }
#define _mm_store_pd _mm_storeu_pd
#define _mm_stream_pd _mm_storeu_pd
static __inline void _mm_store_sd(double *__p, __m128d __a) { *__p = __a[0]; }
#define _mm_storel_pd _mm_store_sd
static __inline void _mm_storeh_pd(double *__p, __m128d __a) { *__p = __a[1]; }
static __inline void _mm_store1_pd(double *__p, __m128d __a) { __p[0] = __p[1] = __a[0]; }
static __inline void _mm_storer_pd(double *__p, __m128d __a) { __p[0] = __a[1]; __p[1] = __a[0]; }
static __inline __m128d _mm_move_sd(__m128d __a, __m128d __b) { __a[0] = __b[0]; return __a; }
static __inline __m128d _mm_unpacklo_pd(__m128d __a, __m128d __b) { return _mm_set_pd(__b[0], __a[0]); }
static __inline __m128d _mm_unpackhi_pd(__m128d __a, __m128d __b) { return _mm_set_pd(__b[1], __a[1]); }
static __inline __m128d _mm_shuffle_pd(__m128d __a, __m128d __b, int __m) { return _mm_set_pd(__b[(__m >> 1) & 1], __a[__m & 1]); }
static __inline int _mm_movemask_pd(__m128d __a) { return (int)(((unsigned long long *)&__a)[0] >> 63 | (((unsigned long long *)&__a)[1] >> 63) << 1); }
static __inline double _mm_cvtsd_f64(__m128d __a) { return __a[0]; }
static __inline __m128i _mm_set_epi64x(long long __b, long long __a) { __m128i __r; __r[0] = __a; __r[1] = __b; return __r; }
static __inline __m128i _mm_set1_epi64x(long long __a) { return _mm_set_epi64x(__a, __a); }
static __inline __m128i _mm_setzero_si128(void) { return _mm_set_epi64x(0, 0); }
#define _mm_undefined_si128 _mm_setzero_si128
static __inline __m128i _mm_set_epi32(int __d, int __c, int __b, int __a) { __m128i __r; ((int *)&__r)[0] = __a; ((int *)&__r)[1] = __b; ((int *)&__r)[2] = __c; ((int *)&__r)[3] = __d; return __r; }
static __inline __m128i _mm_setr_epi32(int __a, int __b, int __c, int __d) { __m128i __r; ((int *)&__r)[0] = __a; ((int *)&__r)[1] = __b; ((int *)&__r)[2] = __c; ((int *)&__r)[3] = __d; return __r; }
static __inline __m128i _mm_set1_epi32(int __a) { __m128i __r; for (int __k = 0; __k < 4; __k++) ((int *)&__r)[__k] = __a; return __r; }
static __inline __m128i _mm_set_epi16(short __h, short __g, short __f, short __e, short __d, short __c, short __b, short __a) { __m128i __r; ((short *)&__r)[0] = __a; ((short *)&__r)[1] = __b; ((short *)&__r)[2] = __c; ((short *)&__r)[3] = __d; ((short *)&__r)[4] = __e; ((short *)&__r)[5] = __f; ((short *)&__r)[6] = __g; ((short *)&__r)[7] = __h; return __r; }
static __inline __m128i _mm_setr_epi16(short __a, short __b, short __c, short __d, short __e, short __f, short __g, short __h) { __m128i __r; ((short *)&__r)[0] = __a; ((short *)&__r)[1] = __b; ((short *)&__r)[2] = __c; ((short *)&__r)[3] = __d; ((short *)&__r)[4] = __e; ((short *)&__r)[5] = __f; ((short *)&__r)[6] = __g; ((short *)&__r)[7] = __h; return __r; }
static __inline __m128i _mm_set1_epi16(short __a) { __m128i __r; for (int __k = 0; __k < 8; __k++) ((short *)&__r)[__k] = __a; return __r; }
static __inline __m128i _mm_set_epi8(char __p, char __o, char __n, char __m, char __l, char __k, char __j, char __i, char __h, char __g, char __f, char __e, char __d, char __c, char __b, char __a) { __m128i __r; ((signed char *)&__r)[0] = __a; ((signed char *)&__r)[1] = __b; ((signed char *)&__r)[2] = __c; ((signed char *)&__r)[3] = __d; ((signed char *)&__r)[4] = __e; ((signed char *)&__r)[5] = __f; ((signed char *)&__r)[6] = __g; ((signed char *)&__r)[7] = __h; ((signed char *)&__r)[8] = __i; ((signed char *)&__r)[9] = __j; ((signed char *)&__r)[10] = __k; ((signed char *)&__r)[11] = __l; ((signed char *)&__r)[12] = __m; ((signed char *)&__r)[13] = __n; ((signed char *)&__r)[14] = __o; ((signed char *)&__r)[15] = __p; return __r; }
static __inline __m128i _mm_setr_epi8(char __a, char __b, char __c, char __d, char __e, char __f, char __g, char __h, char __i, char __j, char __k, char __l, char __m, char __n, char __o, char __p) { __m128i __r; ((signed char *)&__r)[0] = __a; ((signed char *)&__r)[1] = __b; ((signed char *)&__r)[2] = __c; ((signed char *)&__r)[3] = __d; ((signed char *)&__r)[4] = __e; ((signed char *)&__r)[5] = __f; ((signed char *)&__r)[6] = __g; ((signed char *)&__r)[7] = __h; ((signed char *)&__r)[8] = __i; ((signed char *)&__r)[9] = __j; ((signed char *)&__r)[10] = __k; ((signed char *)&__r)[11] = __l; ((signed char *)&__r)[12] = __m; ((signed char *)&__r)[13] = __n; ((signed char *)&__r)[14] = __o; ((signed char *)&__r)[15] = __p; return __r; }
static __inline __m128i _mm_set1_epi8(char __a) { __m128i __r; for (int __k = 0; __k < 16; __k++) ((signed char *)&__r)[__k] = __a; return __r; }
static __inline __m128i _mm_loadu_si128(const __m128i *__p) { __m128i __r; __builtin_memcpy(&__r, __p, 16); return __r; }
#define _mm_load_si128 _mm_loadu_si128
static __inline __m128i _mm_loadl_epi64(const __m128i *__p) { __m128i __r = _mm_setzero_si128(); __builtin_memcpy(&__r, __p, 8); return __r; }
static __inline void _mm_storeu_si128(__m128i *__p, __m128i __a) { __builtin_memcpy(__p, &__a, 16); }
#define _mm_store_si128 _mm_storeu_si128
#define _mm_stream_si128 _mm_storeu_si128
static __inline void _mm_storel_epi64(__m128i *__p, __m128i __a) { __builtin_memcpy(__p, &__a, 8); }
static __inline void _mm_stream_si32(int *__p, int __a) { *__p = __a; }
static __inline void _mm_stream_si64(long long *__p, long long __a) { *__p = __a; }
static __inline void _mm_maskmoveu_si128(__m128i __a, __m128i __m, char *__p) { for (int __k = 0; __k < 16; __k++) if (((signed char *)&__m)[__k] < 0) __p[__k] = ((signed char *)&__a)[__k]; }
static __inline __m128i _mm_add_epi8(__m128i __a, __m128i __b) { return (__m128i)((__v16qu)__a + (__v16qu)__b); }
static __inline __m128i _mm_add_epi16(__m128i __a, __m128i __b) { return (__m128i)((__v8hu)__a + (__v8hu)__b); }
static __inline __m128i _mm_add_epi32(__m128i __a, __m128i __b) { return (__m128i)((__v4su)__a + (__v4su)__b); }
static __inline __m128i _mm_add_epi64(__m128i __a, __m128i __b) { return (__m128i)((__v2du)__a + (__v2du)__b); }
static __inline __m128i _mm_sub_epi8(__m128i __a, __m128i __b) { return (__m128i)((__v16qu)__a - (__v16qu)__b); }
static __inline __m128i _mm_sub_epi16(__m128i __a, __m128i __b) { return (__m128i)((__v8hu)__a - (__v8hu)__b); }
static __inline __m128i _mm_sub_epi32(__m128i __a, __m128i __b) { return (__m128i)((__v4su)__a - (__v4su)__b); }
static __inline __m128i _mm_sub_epi64(__m128i __a, __m128i __b) { return (__m128i)((__v2du)__a - (__v2du)__b); }
#define _mm_add_si64 _mm_add_epi64
static __inline int __mm_sat(int __v, int __lo, int __hi) { return __v < __lo ? __lo : __v > __hi ? __hi : __v; }
static __inline __m128i _mm_adds_epi8(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 16; __k++) ((signed char *)&__r)[__k] = __mm_sat(((signed char *)&__a)[__k] + ((signed char *)&__b)[__k], -128, 127); return __r; }
static __inline __m128i _mm_adds_epi16(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 8; __k++) ((short *)&__r)[__k] = __mm_sat(((short *)&__a)[__k] + ((short *)&__b)[__k], -32768, 32767); return __r; }
static __inline __m128i _mm_adds_epu8(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 16; __k++) ((unsigned char *)&__r)[__k] = __mm_sat(((unsigned char *)&__a)[__k] + ((unsigned char *)&__b)[__k], 0, 255); return __r; }
static __inline __m128i _mm_adds_epu16(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 8; __k++) ((unsigned short *)&__r)[__k] = __mm_sat(((unsigned short *)&__a)[__k] + ((unsigned short *)&__b)[__k], 0, 65535); return __r; }
static __inline __m128i _mm_subs_epi8(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 16; __k++) ((signed char *)&__r)[__k] = __mm_sat(((signed char *)&__a)[__k] - ((signed char *)&__b)[__k], -128, 127); return __r; }
static __inline __m128i _mm_subs_epi16(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 8; __k++) ((short *)&__r)[__k] = __mm_sat(((short *)&__a)[__k] - ((short *)&__b)[__k], -32768, 32767); return __r; }
static __inline __m128i _mm_subs_epu8(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 16; __k++) ((unsigned char *)&__r)[__k] = __mm_sat(((unsigned char *)&__a)[__k] - ((unsigned char *)&__b)[__k], 0, 255); return __r; }
static __inline __m128i _mm_subs_epu16(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 8; __k++) ((unsigned short *)&__r)[__k] = __mm_sat(((unsigned short *)&__a)[__k] - ((unsigned short *)&__b)[__k], 0, 65535); return __r; }
static __inline __m128i _mm_mullo_epi16(__m128i __a, __m128i __b) { return (__m128i)((__v8hu)__a * (__v8hu)__b); }
static __inline __m128i _mm_mulhi_epi16(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 8; __k++) ((short *)&__r)[__k] = (short)((((short *)&__a)[__k] * ((short *)&__b)[__k]) >> 16); return __r; }
static __inline __m128i _mm_mulhi_epu16(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 8; __k++) ((unsigned short *)&__r)[__k] = (unsigned short)(((unsigned int)((unsigned short *)&__a)[__k] * ((unsigned short *)&__b)[__k]) >> 16); return __r; }
static __inline __m128i _mm_mul_epu32(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 2; __k++) ((unsigned long long *)&__r)[__k] = (unsigned long long)((unsigned int *)&__a)[2 * __k] * ((unsigned int *)&__b)[2 * __k]; return __r; }
static __inline __m128i _mm_madd_epi16(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 4; __k++) ((unsigned int *)&__r)[__k] = (unsigned int)(((short *)&__a)[2 * __k] * ((short *)&__b)[2 * __k]) + (unsigned int)(((short *)&__a)[2 * __k + 1] * ((short *)&__b)[2 * __k + 1]); return __r; }
static __inline __m128i _mm_sad_epu8(__m128i __a, __m128i __b) { __m128i __r = _mm_setzero_si128(); for (int __k = 0; __k < 16; __k++) __r[__k >> 3] += ((unsigned char *)&__a)[__k] > ((unsigned char *)&__b)[__k] ? ((unsigned char *)&__a)[__k] - ((unsigned char *)&__b)[__k] : ((unsigned char *)&__b)[__k] - ((unsigned char *)&__a)[__k]; return __r; }
static __inline __m128i _mm_avg_epu8(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 16; __k++) ((unsigned char *)&__r)[__k] = (unsigned char)((((unsigned char *)&__a)[__k] + ((unsigned char *)&__b)[__k] + 1) >> 1); return __r; }
static __inline __m128i _mm_avg_epu16(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 8; __k++) ((unsigned short *)&__r)[__k] = (unsigned short)((((unsigned short *)&__a)[__k] + ((unsigned short *)&__b)[__k] + 1) >> 1); return __r; }
static __inline __m128i _mm_min_epi16(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 8; __k++) ((short *)&__r)[__k] = ((short *)&__a)[__k] < ((short *)&__b)[__k] ? ((short *)&__a)[__k] : ((short *)&__b)[__k]; return __r; }
static __inline __m128i _mm_min_epu8(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 16; __k++) ((unsigned char *)&__r)[__k] = ((unsigned char *)&__a)[__k] < ((unsigned char *)&__b)[__k] ? ((unsigned char *)&__a)[__k] : ((unsigned char *)&__b)[__k]; return __r; }
static __inline __m128i _mm_max_epi16(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 8; __k++) ((short *)&__r)[__k] = ((short *)&__a)[__k] > ((short *)&__b)[__k] ? ((short *)&__a)[__k] : ((short *)&__b)[__k]; return __r; }
static __inline __m128i _mm_max_epu8(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 16; __k++) ((unsigned char *)&__r)[__k] = ((unsigned char *)&__a)[__k] > ((unsigned char *)&__b)[__k] ? ((unsigned char *)&__a)[__k] : ((unsigned char *)&__b)[__k]; return __r; }
static __inline __m128i _mm_cmpeq_epi8(__m128i __a, __m128i __b) { return (__m128i)((__v16qs)__a == (__v16qs)__b); }
static __inline __m128i _mm_cmpeq_epi16(__m128i __a, __m128i __b) { return (__m128i)((__v8hi)__a == (__v8hi)__b); }
static __inline __m128i _mm_cmpeq_epi32(__m128i __a, __m128i __b) { return (__m128i)((__v4si)__a == (__v4si)__b); }
static __inline __m128i _mm_cmpgt_epi8(__m128i __a, __m128i __b) { return (__m128i)((__v16qs)__a > (__v16qs)__b); }
static __inline __m128i _mm_cmpgt_epi16(__m128i __a, __m128i __b) { return (__m128i)((__v8hi)__a > (__v8hi)__b); }
static __inline __m128i _mm_cmpgt_epi32(__m128i __a, __m128i __b) { return (__m128i)((__v4si)__a > (__v4si)__b); }
static __inline __m128i _mm_cmplt_epi8(__m128i __a, __m128i __b) { return (__m128i)((__v16qs)__a < (__v16qs)__b); }
static __inline __m128i _mm_cmplt_epi16(__m128i __a, __m128i __b) { return (__m128i)((__v8hi)__a < (__v8hi)__b); }
static __inline __m128i _mm_cmplt_epi32(__m128i __a, __m128i __b) { return (__m128i)((__v4si)__a < (__v4si)__b); }
static __inline __m128i _mm_slli_epi16(__m128i __a, int __n) { unsigned long long __c = (unsigned int)__n; __m128i __r; for (int __k = 0; __k < 8; __k++) ((unsigned short *)&__r)[__k] = __c > 15 ? 0 : ((unsigned short *)&__a)[__k] << __c; return __r; }
static __inline __m128i _mm_srli_epi16(__m128i __a, int __n) { unsigned long long __c = (unsigned int)__n; __m128i __r; for (int __k = 0; __k < 8; __k++) ((unsigned short *)&__r)[__k] = __c > 15 ? 0 : ((unsigned short *)&__a)[__k] >> __c; return __r; }
static __inline __m128i _mm_srai_epi16(__m128i __a, int __n) { unsigned long long __c = (unsigned int)__n; if (__c > 15) __c = 15; __m128i __r; for (int __k = 0; __k < 8; __k++) ((short *)&__r)[__k] = ((short *)&__a)[__k] >> __c; return __r; }
static __inline __m128i _mm_sll_epi16(__m128i __a, __m128i __n) { unsigned long long __c = ((unsigned long long *)&__n)[0]; __m128i __r; for (int __k = 0; __k < 8; __k++) ((unsigned short *)&__r)[__k] = __c > 15 ? 0 : ((unsigned short *)&__a)[__k] << __c; return __r; }
static __inline __m128i _mm_srl_epi16(__m128i __a, __m128i __n) { unsigned long long __c = ((unsigned long long *)&__n)[0]; __m128i __r; for (int __k = 0; __k < 8; __k++) ((unsigned short *)&__r)[__k] = __c > 15 ? 0 : ((unsigned short *)&__a)[__k] >> __c; return __r; }
static __inline __m128i _mm_sra_epi16(__m128i __a, __m128i __n) { unsigned long long __c = ((unsigned long long *)&__n)[0]; if (__c > 15) __c = 15; __m128i __r; for (int __k = 0; __k < 8; __k++) ((short *)&__r)[__k] = ((short *)&__a)[__k] >> __c; return __r; }
static __inline __m128i _mm_slli_epi32(__m128i __a, int __n) { unsigned long long __c = (unsigned int)__n; __m128i __r; for (int __k = 0; __k < 4; __k++) ((unsigned int *)&__r)[__k] = __c > 31 ? 0 : ((unsigned int *)&__a)[__k] << __c; return __r; }
static __inline __m128i _mm_srli_epi32(__m128i __a, int __n) { unsigned long long __c = (unsigned int)__n; __m128i __r; for (int __k = 0; __k < 4; __k++) ((unsigned int *)&__r)[__k] = __c > 31 ? 0 : ((unsigned int *)&__a)[__k] >> __c; return __r; }
static __inline __m128i _mm_srai_epi32(__m128i __a, int __n) { unsigned long long __c = (unsigned int)__n; if (__c > 31) __c = 31; __m128i __r; for (int __k = 0; __k < 4; __k++) ((int *)&__r)[__k] = ((int *)&__a)[__k] >> __c; return __r; }
static __inline __m128i _mm_sll_epi32(__m128i __a, __m128i __n) { unsigned long long __c = ((unsigned long long *)&__n)[0]; __m128i __r; for (int __k = 0; __k < 4; __k++) ((unsigned int *)&__r)[__k] = __c > 31 ? 0 : ((unsigned int *)&__a)[__k] << __c; return __r; }
static __inline __m128i _mm_srl_epi32(__m128i __a, __m128i __n) { unsigned long long __c = ((unsigned long long *)&__n)[0]; __m128i __r; for (int __k = 0; __k < 4; __k++) ((unsigned int *)&__r)[__k] = __c > 31 ? 0 : ((unsigned int *)&__a)[__k] >> __c; return __r; }
static __inline __m128i _mm_sra_epi32(__m128i __a, __m128i __n) { unsigned long long __c = ((unsigned long long *)&__n)[0]; if (__c > 31) __c = 31; __m128i __r; for (int __k = 0; __k < 4; __k++) ((int *)&__r)[__k] = ((int *)&__a)[__k] >> __c; return __r; }
static __inline __m128i _mm_slli_epi64(__m128i __a, int __n) { unsigned long long __c = (unsigned int)__n; __m128i __r; for (int __k = 0; __k < 2; __k++) ((unsigned long long *)&__r)[__k] = __c > 63 ? 0 : ((unsigned long long *)&__a)[__k] << __c; return __r; }
static __inline __m128i _mm_srli_epi64(__m128i __a, int __n) { unsigned long long __c = (unsigned int)__n; __m128i __r; for (int __k = 0; __k < 2; __k++) ((unsigned long long *)&__r)[__k] = __c > 63 ? 0 : ((unsigned long long *)&__a)[__k] >> __c; return __r; }
static __inline __m128i _mm_sll_epi64(__m128i __a, __m128i __n) { unsigned long long __c = ((unsigned long long *)&__n)[0]; __m128i __r; for (int __k = 0; __k < 2; __k++) ((unsigned long long *)&__r)[__k] = __c > 63 ? 0 : ((unsigned long long *)&__a)[__k] << __c; return __r; }
static __inline __m128i _mm_srl_epi64(__m128i __a, __m128i __n) { unsigned long long __c = ((unsigned long long *)&__n)[0]; __m128i __r; for (int __k = 0; __k < 2; __k++) ((unsigned long long *)&__r)[__k] = __c > 63 ? 0 : ((unsigned long long *)&__a)[__k] >> __c; return __r; }
static __inline __m128i _mm_slli_si128(__m128i __a, int __n) { unsigned int __c = (unsigned int)__n & 255u; __m128i __r; for (int __k = 0; __k < 16; __k++) ((signed char *)&__r)[__k] = (unsigned int)__k < __c ? 0 : ((signed char *)&__a)[__k - __c]; return __r; }
static __inline __m128i _mm_srli_si128(__m128i __a, int __n) { unsigned int __c = (unsigned int)__n & 255u; __m128i __r; for (int __k = 0; __k < 16; __k++) ((signed char *)&__r)[__k] = __k + __c > 15u ? 0 : ((signed char *)&__a)[__k + __c]; return __r; }
#define _mm_bslli_si128 _mm_slli_si128
#define _mm_bsrli_si128 _mm_srli_si128
static __inline __m128i _mm_unpacklo_epi8(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 8; __k++) { ((signed char *)&__r)[2 * __k] = ((signed char *)&__a)[__k + 0]; ((signed char *)&__r)[2 * __k + 1] = ((signed char *)&__b)[__k + 0]; } return __r; }
static __inline __m128i _mm_unpackhi_epi8(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 8; __k++) { ((signed char *)&__r)[2 * __k] = ((signed char *)&__a)[__k + 8]; ((signed char *)&__r)[2 * __k + 1] = ((signed char *)&__b)[__k + 8]; } return __r; }
static __inline __m128i _mm_unpacklo_epi16(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 4; __k++) { ((short *)&__r)[2 * __k] = ((short *)&__a)[__k + 0]; ((short *)&__r)[2 * __k + 1] = ((short *)&__b)[__k + 0]; } return __r; }
static __inline __m128i _mm_unpackhi_epi16(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 4; __k++) { ((short *)&__r)[2 * __k] = ((short *)&__a)[__k + 4]; ((short *)&__r)[2 * __k + 1] = ((short *)&__b)[__k + 4]; } return __r; }
static __inline __m128i _mm_unpacklo_epi32(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 2; __k++) { ((int *)&__r)[2 * __k] = ((int *)&__a)[__k + 0]; ((int *)&__r)[2 * __k + 1] = ((int *)&__b)[__k + 0]; } return __r; }
static __inline __m128i _mm_unpackhi_epi32(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 2; __k++) { ((int *)&__r)[2 * __k] = ((int *)&__a)[__k + 2]; ((int *)&__r)[2 * __k + 1] = ((int *)&__b)[__k + 2]; } return __r; }
static __inline __m128i _mm_unpacklo_epi64(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 1; __k++) { __r[2 * __k] = __a[__k + 0]; __r[2 * __k + 1] = __b[__k + 0]; } return __r; }
static __inline __m128i _mm_unpackhi_epi64(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 1; __k++) { __r[2 * __k] = __a[__k + 1]; __r[2 * __k + 1] = __b[__k + 1]; } return __r; }
static __inline __m128i _mm_packs_epi16(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 8; __k++) { ((signed char *)&__r)[__k] = __mm_sat(((short *)&__a)[__k], -128, 127); ((signed char *)&__r)[__k + 8] = __mm_sat(((short *)&__b)[__k], -128, 127); } return __r; }
static __inline __m128i _mm_packs_epi32(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 4; __k++) { ((short *)&__r)[__k] = __mm_sat(((int *)&__a)[__k], -32768, 32767); ((short *)&__r)[__k + 4] = __mm_sat(((int *)&__b)[__k], -32768, 32767); } return __r; }
static __inline __m128i _mm_packus_epi16(__m128i __a, __m128i __b) { __m128i __r; for (int __k = 0; __k < 8; __k++) { ((unsigned char *)&__r)[__k] = __mm_sat(((short *)&__a)[__k], 0, 255); ((unsigned char *)&__r)[__k + 8] = __mm_sat(((short *)&__b)[__k], 0, 255); } return __r; }
static __inline __m128i _mm_shuffle_epi32(__m128i __a, int __m) { __m128i __r; for (int __k = 0; __k < 4; __k++) ((int *)&__r)[__k] = ((int *)&__a)[(__m >> (2 * __k)) & 3]; return __r; }
static __inline __m128i _mm_shufflelo_epi16(__m128i __a, int __m) { __m128i __r = __a; for (int __k = 0; __k < 4; __k++) ((short *)&__r)[__k] = ((short *)&__a)[(__m >> (2 * __k)) & 3]; return __r; }
static __inline __m128i _mm_shufflehi_epi16(__m128i __a, int __m) { __m128i __r = __a; for (int __k = 0; __k < 4; __k++) ((short *)&__r)[__k + 4] = ((short *)&__a)[((__m >> (2 * __k)) & 3) + 4]; return __r; }
static __inline __m128i _mm_move_epi64(__m128i __a) { __a[1] = 0; return __a; }
static __inline int _mm_movemask_epi8(__m128i __a) { int __r = 0; for (int __k = 0; __k < 16; __k++) __r |= (((unsigned char *)&__a)[__k] >> 7) << __k; return __r; }
static __inline int _mm_extract_epi16(__m128i __a, int __n) { return ((unsigned short *)&__a)[__n & 7]; }
static __inline __m128i _mm_insert_epi16(__m128i __a, int __v, int __n) { ((short *)&__a)[__n & 7] = (short)__v; return __a; }
static __inline int _mm_cvtsi128_si32(__m128i __a) { return ((int *)&__a)[0]; }
static __inline long long _mm_cvtsi128_si64(__m128i __a) { return __a[0]; }
#define _mm_cvtsi128_si64x _mm_cvtsi128_si64
static __inline __m128i _mm_cvtsi32_si128(int __a) { return _mm_set_epi32(0, 0, 0, __a); }
static __inline __m128i _mm_cvtsi64_si128(long long __a) { return _mm_set_epi64x(0, __a); }
#define _mm_cvtsi64x_si128 _mm_cvtsi64_si128
static __inline int __mm_d2i(double __v) { return __v >= -2147483648.0 && __v <= 2147483647.0 ? (int)__mm_rint(__v) : __v > 2147483647.0 && __v < 2147483647.5 ? 2147483647 : (int)0x80000000; }
static __inline int __mm_d2it(double __v) { return __v > -2147483649.0 && __v < 2147483648.0 ? (int)__v : (int)0x80000000; }
static __inline __m128d _mm_cvtepi32_pd(__m128i __a) { return _mm_set_pd(((int *)&__a)[1], ((int *)&__a)[0]); }
static __inline __m128 _mm_cvtepi32_ps(__m128i __a) { return _mm_set_ps((float)((int *)&__a)[3], (float)((int *)&__a)[2], (float)((int *)&__a)[1], (float)((int *)&__a)[0]); }
static __inline __m128i _mm_cvtpd_epi32(__m128d __a) { return _mm_set_epi32(0, 0, __mm_d2i(__a[1]), __mm_d2i(__a[0])); }
static __inline __m128i _mm_cvttpd_epi32(__m128d __a) { return _mm_set_epi32(0, 0, __mm_d2it(__a[1]), __mm_d2it(__a[0])); }
static __inline __m128i _mm_cvtps_epi32(__m128 __a) { __m128i __r; for (int __k = 0; __k < 4; __k++) ((int *)&__r)[__k] = __mm_d2i(__a[__k]); return __r; }
static __inline __m128i _mm_cvttps_epi32(__m128 __a) { __m128i __r; for (int __k = 0; __k < 4; __k++) ((int *)&__r)[__k] = __mm_f2i(__a[__k]); return __r; }
static __inline __m128 _mm_cvtpd_ps(__m128d __a) { return _mm_set_ps(0, 0, (float)__a[1], (float)__a[0]); }
static __inline __m128d _mm_cvtps_pd(__m128 __a) { return _mm_set_pd(__a[1], __a[0]); }
static __inline int _mm_cvtsd_si32(__m128d __a) { return __mm_d2i(__a[0]); }
static __inline int _mm_cvttsd_si32(__m128d __a) { return __mm_d2it(__a[0]); }
static __inline long long _mm_cvtsd_si64(__m128d __a) { double __v = __a[0]; return __v >= -9223372036854775808.0 && __v < 9223372036854775808.0 ? __mm_rint(__v) : (long long)0x8000000000000000ULL; }
static __inline long long _mm_cvttsd_si64(__m128d __a) { double __v = __a[0]; return __v >= -9223372036854775808.0 && __v < 9223372036854775808.0 ? (long long)__v : (long long)0x8000000000000000ULL; }
static __inline __m128 _mm_cvtsd_ss(__m128 __a, __m128d __b) { __a[0] = (float)__b[0]; return __a; }
static __inline __m128d _mm_cvtss_sd(__m128d __a, __m128 __b) { __a[0] = __b[0]; return __a; }
static __inline __m128d _mm_cvtsi32_sd(__m128d __a, int __b) { __a[0] = __b; return __a; }
static __inline __m128d _mm_cvtsi64_sd(__m128d __a, long long __b) { __a[0] = (double)__b; return __a; }
static __inline __m128d _mm_castps_pd(__m128 __a) { return (__m128d)__a; }
static __inline __m128i _mm_castps_si128(__m128 __a) { return (__m128i)__a; }
static __inline __m128 _mm_castpd_ps(__m128d __a) { return (__m128)__a; }
static __inline __m128i _mm_castpd_si128(__m128d __a) { return (__m128i)__a; }
static __inline __m128 _mm_castsi128_ps(__m128i __a) { return (__m128)__a; }
static __inline __m128d _mm_castsi128_pd(__m128i __a) { return (__m128d)__a; }
static __inline void _mm_lfence(void) { __asm__ __volatile__("lfence" ::: "memory"); }
static __inline void _mm_mfence(void) { __asm__ __volatile__("mfence" ::: "memory"); }
static __inline void _mm_clflush(const void *__p) { __asm__ __volatile__("clflush %0" :: "m"(*(const char *)__p) : "memory"); }

#endif
