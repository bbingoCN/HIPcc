#ifndef _HIP_CC_STDDEF_H
#define _HIP_CC_STDDEF_H

typedef unsigned long size_t;
typedef long ptrdiff_t;
#ifndef __wchar_t_defined
#define __wchar_t_defined 1
typedef __WCHAR_TYPE__ wchar_t;
#endif
typedef struct {
    long long __ll;
    long double __ld;
} max_align_t;

#ifndef NULL
#define NULL ((void *)0)
#endif

#define offsetof(type, member) __builtin_offsetof(type, member)

#endif

/* glibc's headers define these to ask for one of the names above; they get them all. */
#undef __need_size_t
#undef __need_ptrdiff_t
#undef __need_wchar_t
#undef __need_NULL
#undef __need_max_align_t
#undef __need_offsetof
#ifdef __need_wint_t
#undef __need_wint_t
#ifndef _WINT_T
#define _WINT_T
typedef __WINT_TYPE__ wint_t;
#endif
#endif
