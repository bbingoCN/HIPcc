#ifndef _HIP_CC_XMMINTRIN_H
#define _HIP_CC_XMMINTRIN_H

/* SSE in plain C: an intrinsic is a function that works on the elements of its vectors, unless
   an operator on vectors does the same. */

#include <mm_malloc.h>

typedef float __m128 __attribute__((__vector_size__(16), __may_alias__));
typedef float __v4sf __attribute__((__vector_size__(16)));
typedef int __v4si __attribute__((__vector_size__(16)));
typedef unsigned int __v4su __attribute__((__vector_size__(16)));
typedef union { long long __q; } __m64; /* only for casts of the pointers of _mm_loadl_pi and the like */

#define _MM_SHUFFLE(z, y, x, w) (((z) << 6) | ((y) << 4) | ((x) << 2) | (w))
#define _MM_HINT_NTA 0
#define _MM_HINT_T0 3
#define _MM_HINT_T1 2
#define _MM_HINT_T2 1
#define _mm_prefetch(p, hint) ((void)(p), (void)(hint))

extern float sqrtf(float);

/* Rounds to the nearest integer, ties to even; __v has to be in range. */
static __inline long long __mm_rint(double __v)
{
    long long __t = (long long)__v;
    double __d = __v - (double)__t;
    if (__d > 0.5 || (__d == 0.5 && (__t & 1))) __t++;
    else if (__d < -0.5 || (__d == -0.5 && (__t & 1))) __t--;
    return __t;
}

static __inline __m128 _mm_add_ps(__m128 __a, __m128 __b) { return __a + __b; }
static __inline __m128 _mm_add_ss(__m128 __a, __m128 __b) { __a[0] = __a[0] + __b[0]; return __a; }
static __inline __m128 _mm_sub_ps(__m128 __a, __m128 __b) { return __a - __b; }
static __inline __m128 _mm_sub_ss(__m128 __a, __m128 __b) { __a[0] = __a[0] - __b[0]; return __a; }
static __inline __m128 _mm_mul_ps(__m128 __a, __m128 __b) { return __a * __b; }
static __inline __m128 _mm_mul_ss(__m128 __a, __m128 __b) { __a[0] = __a[0] * __b[0]; return __a; }
static __inline __m128 _mm_div_ps(__m128 __a, __m128 __b) { return __a / __b; }
static __inline __m128 _mm_div_ss(__m128 __a, __m128 __b) { __a[0] = __a[0] / __b[0]; return __a; }
static __inline __m128 _mm_min_ps(__m128 __a, __m128 __b) { __m128 __r = __a; for (int __k = 0; __k < 4; __k++) __r[__k] = __a[__k] < __b[__k] ? __a[__k] : __b[__k]; return __r; }
static __inline __m128 _mm_min_ss(__m128 __a, __m128 __b) { __a[0] = __a[0] < __b[0] ? __a[0] : __b[0]; return __a; }
static __inline __m128 _mm_max_ps(__m128 __a, __m128 __b) { __m128 __r = __a; for (int __k = 0; __k < 4; __k++) __r[__k] = __a[__k] > __b[__k] ? __a[__k] : __b[__k]; return __r; }
static __inline __m128 _mm_max_ss(__m128 __a, __m128 __b) { __a[0] = __a[0] > __b[0] ? __a[0] : __b[0]; return __a; }
static __inline __m128 _mm_sqrt_ps(__m128 __a) { for (int __k = 0; __k < 4; __k++) __a[__k] = sqrtf(__a[__k]); return __a; }
static __inline __m128 _mm_sqrt_ss(__m128 __a) { __a[0] = sqrtf(__a[0]); return __a; }
static __inline __m128 _mm_and_ps(__m128 __a, __m128 __b) { return (__m128)((__v4su)__a & (__v4su)__b); }
static __inline __m128 _mm_andnot_ps(__m128 __a, __m128 __b) { return (__m128)(~(__v4su)__a & (__v4su)__b); }
static __inline __m128 _mm_or_ps(__m128 __a, __m128 __b) { return (__m128)((__v4su)__a | (__v4su)__b); }
static __inline __m128 _mm_xor_ps(__m128 __a, __m128 __b) { return (__m128)((__v4su)__a ^ (__v4su)__b); }
static __inline __m128 _mm_cmpeq_ps(__m128 __a, __m128 __b) { return (__m128)(__a == __b); }
static __inline __m128 _mm_cmpeq_ss(__m128 __a, __m128 __b) { __m128 __r = __a; ((int *)&__r)[0] = -(__a[0] == __b[0]); return __r; }
static __inline __m128 _mm_cmplt_ps(__m128 __a, __m128 __b) { return (__m128)(__a < __b); }
static __inline __m128 _mm_cmplt_ss(__m128 __a, __m128 __b) { __m128 __r = __a; ((int *)&__r)[0] = -(__a[0] < __b[0]); return __r; }
static __inline __m128 _mm_cmple_ps(__m128 __a, __m128 __b) { return (__m128)(__a <= __b); }
static __inline __m128 _mm_cmple_ss(__m128 __a, __m128 __b) { __m128 __r = __a; ((int *)&__r)[0] = -(__a[0] <= __b[0]); return __r; }
static __inline __m128 _mm_cmpgt_ps(__m128 __a, __m128 __b) { return (__m128)(__a > __b); }
static __inline __m128 _mm_cmpgt_ss(__m128 __a, __m128 __b) { __m128 __r = __a; ((int *)&__r)[0] = -(__a[0] > __b[0]); return __r; }
static __inline __m128 _mm_cmpge_ps(__m128 __a, __m128 __b) { return (__m128)(__a >= __b); }
static __inline __m128 _mm_cmpge_ss(__m128 __a, __m128 __b) { __m128 __r = __a; ((int *)&__r)[0] = -(__a[0] >= __b[0]); return __r; }
static __inline __m128 _mm_cmpneq_ps(__m128 __a, __m128 __b) { return (__m128)(__a != __b); }
static __inline __m128 _mm_cmpneq_ss(__m128 __a, __m128 __b) { __m128 __r = __a; ((int *)&__r)[0] = -(__a[0] != __b[0]); return __r; }
static __inline __m128 _mm_cmpnlt_ps(__m128 __a, __m128 __b) { __m128 __r = __a; for (int __k = 0; __k < 4; __k++) ((int *)&__r)[__k] = -(!(__a[__k] < __b[__k])); return __r; }
static __inline __m128 _mm_cmpnlt_ss(__m128 __a, __m128 __b) { __m128 __r = __a; ((int *)&__r)[0] = -(!(__a[0] < __b[0])); return __r; }
static __inline __m128 _mm_cmpnle_ps(__m128 __a, __m128 __b) { __m128 __r = __a; for (int __k = 0; __k < 4; __k++) ((int *)&__r)[__k] = -(!(__a[__k] <= __b[__k])); return __r; }
static __inline __m128 _mm_cmpnle_ss(__m128 __a, __m128 __b) { __m128 __r = __a; ((int *)&__r)[0] = -(!(__a[0] <= __b[0])); return __r; }
static __inline __m128 _mm_cmpngt_ps(__m128 __a, __m128 __b) { __m128 __r = __a; for (int __k = 0; __k < 4; __k++) ((int *)&__r)[__k] = -(!(__a[__k] > __b[__k])); return __r; }
static __inline __m128 _mm_cmpngt_ss(__m128 __a, __m128 __b) { __m128 __r = __a; ((int *)&__r)[0] = -(!(__a[0] > __b[0])); return __r; }
static __inline __m128 _mm_cmpnge_ps(__m128 __a, __m128 __b) { __m128 __r = __a; for (int __k = 0; __k < 4; __k++) ((int *)&__r)[__k] = -(!(__a[__k] >= __b[__k])); return __r; }
static __inline __m128 _mm_cmpnge_ss(__m128 __a, __m128 __b) { __m128 __r = __a; ((int *)&__r)[0] = -(!(__a[0] >= __b[0])); return __r; }
static __inline __m128 _mm_cmpord_ps(__m128 __a, __m128 __b) { __m128 __r = __a; for (int __k = 0; __k < 4; __k++) ((int *)&__r)[__k] = -(__a[__k] == __a[__k] && __b[__k] == __b[__k]); return __r; }
static __inline __m128 _mm_cmpord_ss(__m128 __a, __m128 __b) { __m128 __r = __a; ((int *)&__r)[0] = -(__a[0] == __a[0] && __b[0] == __b[0]); return __r; }
static __inline __m128 _mm_cmpunord_ps(__m128 __a, __m128 __b) { __m128 __r = __a; for (int __k = 0; __k < 4; __k++) ((int *)&__r)[__k] = -(__a[__k] != __a[__k] || __b[__k] != __b[__k]); return __r; }
static __inline __m128 _mm_cmpunord_ss(__m128 __a, __m128 __b) { __m128 __r = __a; ((int *)&__r)[0] = -(__a[0] != __a[0] || __b[0] != __b[0]); return __r; }
static __inline int _mm_comieq_ss(__m128 __a, __m128 __b) { return __a[0] == __b[0]; }
static __inline int _mm_ucomieq_ss(__m128 __a, __m128 __b) { return __a[0] == __b[0]; }
static __inline int _mm_comilt_ss(__m128 __a, __m128 __b) { return __a[0] < __b[0]; }
static __inline int _mm_ucomilt_ss(__m128 __a, __m128 __b) { return __a[0] < __b[0]; }
static __inline int _mm_comile_ss(__m128 __a, __m128 __b) { return __a[0] <= __b[0]; }
static __inline int _mm_ucomile_ss(__m128 __a, __m128 __b) { return __a[0] <= __b[0]; }
static __inline int _mm_comigt_ss(__m128 __a, __m128 __b) { return __a[0] > __b[0]; }
static __inline int _mm_ucomigt_ss(__m128 __a, __m128 __b) { return __a[0] > __b[0]; }
static __inline int _mm_comige_ss(__m128 __a, __m128 __b) { return __a[0] >= __b[0]; }
static __inline int _mm_ucomige_ss(__m128 __a, __m128 __b) { return __a[0] >= __b[0]; }
static __inline int _mm_comineq_ss(__m128 __a, __m128 __b) { return __a[0] != __b[0]; }
static __inline int _mm_ucomineq_ss(__m128 __a, __m128 __b) { return __a[0] != __b[0]; }
/* Out of range gives the lowest int, as cvtss2si does. */
static __inline int __mm_f2i(double __v) { return __v >= -2147483648.0 && __v < 2147483648.0 ? (int)__v : (int)0x80000000; }
static __inline int _mm_cvtss_si32(__m128 __a) { float __v = __a[0]; return __v >= -2147483648.0f && __v < 2147483648.0f ? (int)__mm_rint(__v) : (int)0x80000000; }
static __inline int _mm_cvttss_si32(__m128 __a) { return __mm_f2i(__a[0]); }
static __inline long long _mm_cvtss_si64(__m128 __a) { float __v = __a[0]; return __v >= -9223372036854775808.0f && __v < 9223372036854775808.0f ? __mm_rint(__v) : (long long)0x8000000000000000ULL; }
static __inline long long _mm_cvttss_si64(__m128 __a) { float __v = __a[0]; return __v >= -9223372036854775808.0f && __v < 9223372036854775808.0f ? (long long)__v : (long long)0x8000000000000000ULL; }
static __inline __m128 _mm_cvtsi32_ss(__m128 __a, int __b) { __a[0] = (float)__b; return __a; }
static __inline __m128 _mm_cvtsi64_ss(__m128 __a, long long __b) { __a[0] = (float)__b; return __a; }
#define _mm_cvt_ss2si _mm_cvtss_si32
#define _mm_cvtt_ss2si _mm_cvttss_si32
#define _mm_cvt_si2ss _mm_cvtsi32_ss
static __inline float _mm_cvtss_f32(__m128 __a) { return __a[0]; }
static __inline __m128 _mm_set_ps(float __d, float __c, float __b, float __a) { __m128 __r; __r[0] = __a; __r[1] = __b; __r[2] = __c; __r[3] = __d; return __r; }
static __inline __m128 _mm_setr_ps(float __a, float __b, float __c, float __d) { return _mm_set_ps(__d, __c, __b, __a); }
static __inline __m128 _mm_set1_ps(float __a) { return _mm_set_ps(__a, __a, __a, __a); }
#define _mm_set_ps1 _mm_set1_ps
static __inline __m128 _mm_set_ss(float __a) { return _mm_set_ps(0, 0, 0, __a); }
static __inline __m128 _mm_setzero_ps(void) { return _mm_set_ps(0, 0, 0, 0); }
#define _mm_undefined_ps _mm_setzero_ps
static __inline __m128 _mm_loadu_ps(const float *__p) { __m128 __r; __builtin_memcpy(&__r, __p, 16); return __r; }
#define _mm_load_ps _mm_loadu_ps
static __inline __m128 _mm_load_ss(const float *__p) { return _mm_set_ss(*__p); }
static __inline __m128 _mm_load1_ps(const float *__p) { return _mm_set1_ps(*__p); }
#define _mm_load_ps1 _mm_load1_ps
static __inline __m128 _mm_loadr_ps(const float *__p) { return _mm_set_ps(__p[0], __p[1], __p[2], __p[3]); }
static __inline void _mm_storeu_ps(float *__p, __m128 __a) { __builtin_memcpy(__p, &__a, 16); }
#define _mm_store_ps _mm_storeu_ps
#define _mm_stream_ps _mm_storeu_ps
static __inline void _mm_store_ss(float *__p, __m128 __a) { *__p = __a[0]; }
static __inline void _mm_store1_ps(float *__p, __m128 __a) { __p[0] = __p[1] = __p[2] = __p[3] = __a[0]; }
#define _mm_store_ps1 _mm_store1_ps
static __inline void _mm_storer_ps(float *__p, __m128 __a) { for (int __k = 0; __k < 4; __k++) __p[__k] = __a[3 - __k]; }
static __inline void _mm_storel_pi(void *__p, __m128 __a) { __builtin_memcpy(__p, &__a, 8); }
static __inline void _mm_storeh_pi(void *__p, __m128 __a) { __builtin_memcpy(__p, &((float *)&__a)[2], 8); }
static __inline __m128 _mm_loadl_pi(__m128 __a, const void *__p) { __builtin_memcpy(&__a, __p, 8); return __a; }
static __inline __m128 _mm_loadh_pi(__m128 __a, const void *__p) { __builtin_memcpy(&((float *)&__a)[2], __p, 8); return __a; }
static __inline __m128 _mm_move_ss(__m128 __a, __m128 __b) { __a[0] = __b[0]; return __a; }
static __inline __m128 _mm_movehl_ps(__m128 __a, __m128 __b) { return _mm_setr_ps(__b[2], __b[3], __a[2], __a[3]); }
static __inline __m128 _mm_movelh_ps(__m128 __a, __m128 __b) { return _mm_setr_ps(__a[0], __a[1], __b[0], __b[1]); }
static __inline __m128 _mm_unpacklo_ps(__m128 __a, __m128 __b) { return _mm_setr_ps(__a[0], __b[0], __a[1], __b[1]); }
static __inline __m128 _mm_unpackhi_ps(__m128 __a, __m128 __b) { return _mm_setr_ps(__a[2], __b[2], __a[3], __b[3]); }
static __inline __m128 _mm_shuffle_ps(__m128 __a, __m128 __b, int __m) { return _mm_setr_ps(__a[__m & 3], __a[(__m >> 2) & 3], __b[(__m >> 4) & 3], __b[(__m >> 6) & 3]); }
#define _MM_TRANSPOSE4_PS(r0, r1, r2, r3) do { \
    __m128 __t0 = _mm_unpacklo_ps(r0, r1), __t1 = _mm_unpacklo_ps(r2, r3), __t2 = _mm_unpackhi_ps(r0, r1), __t3 = _mm_unpackhi_ps(r2, r3); \
    (r0) = _mm_movelh_ps(__t0, __t1); (r1) = _mm_movehl_ps(__t1, __t0); (r2) = _mm_movelh_ps(__t2, __t3); (r3) = _mm_movehl_ps(__t3, __t2); } while (0)
static __inline int _mm_movemask_ps(__m128 __a) { return (int)(((unsigned int *)&__a)[0] >> 31 | (((unsigned int *)&__a)[1] >> 31) << 1 | (((unsigned int *)&__a)[2] >> 31) << 2 | (((unsigned int *)&__a)[3] >> 31) << 3); }
static __inline void _mm_sfence(void) { __asm__ __volatile__("sfence" ::: "memory"); }
static __inline void _mm_pause(void) { __asm__ __volatile__("pause"); }
static __inline unsigned int _mm_getcsr(void) { unsigned int __v; __asm__ __volatile__("stmxcsr %0" : "=m"(__v)); return __v; }
static __inline void _mm_setcsr(unsigned int __v) { __asm__ __volatile__("ldmxcsr %0" :: "m"(__v)); }

#endif
