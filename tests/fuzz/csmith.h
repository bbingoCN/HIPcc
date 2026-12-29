/* Stand-in for csmith's runtime header without any system headers, so that reduced
   programs stay small. The safe_ arithmetic comes from csmith's own safe_math.h. */
typedef signed char int8_t; typedef short int16_t; typedef int int32_t; typedef long int64_t;
typedef unsigned char uint8_t; typedef unsigned short uint16_t; typedef unsigned uint32_t; typedef unsigned long uint64_t;
int printf(const char *, ...);
int strcmp(const char *, const char *);
#define INT8_MIN (-128)
#define INT8_MAX 127
#define INT16_MIN (-32767 - 1)
#define INT16_MAX 32767
#define INT32_MIN (-2147483647 - 1)
#define INT32_MAX 2147483647
#define INT64_MIN (-9223372036854775807L - 1)
#define INT64_MAX 9223372036854775807L
#define UINT8_MAX 255
#define UINT16_MAX 65535
#define UINT32_MAX 4294967295U
#define UINT64_MAX 18446744073709551615UL
#define CHAR_BIT 8
#define STATIC static
#define FUNC_NAME(x) safe_##x
#define UNDEFINED(v) (v)
#define LOG_INDEX
#define LOG_EXEC
#include <float.h>
float fabsf(float);
double fabs(double);
#include "safe_math.h"
static unsigned long crc;
static void transparent_crc(unsigned long v, char *name, int flag) { crc = crc * 31 + v; if (flag) printf("%s %lu\n", name, v); }
static void transparent_crc_bytes(char *p, int n, char *name, int flag) { while (n--) transparent_crc(p[n], name, flag); }
#define crc32_gentab() ((void)0)
#define platform_main_begin() ((void)0)
#define platform_main_end(x, flag) printf("%lx\n", crc)
#define crc32_context crc
