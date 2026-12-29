/* C99 6.4.4.1: a hex or octal literal that does not fit a signed type is unsigned. */
#define IS_UNSIGNED(x) ((x) * 0 - 1 > 0)
int zero = 0;
int main(void) {
    if (0xFAFD11D962EE6D05LL < zero || 0xFAFD11D962EE6D05L < zero || 0xFAFD11D962EE6D05 < zero) return 1;
    if (!IS_UNSIGNED(0xFFFFFFFF) || !IS_UNSIGNED(037777777777) || sizeof 0xFFFFFFFF != 4 || sizeof 037777777777 != 4) return 2;
    if (IS_UNSIGNED(4294967295) || sizeof 4294967295 != 8 || sizeof 2147483648 != 8 || sizeof 2147483647 != 4) return 3;
    if (IS_UNSIGNED(0x7FFFFFFF) || IS_UNSIGNED(0x7FFFFFFFFFFFFFFF) || !IS_UNSIGNED(0x8000000000000000)) return 4;
    if (sizeof 1U != 4 || sizeof 4294967296U != 8 || !IS_UNSIGNED(1UL) || IS_UNSIGNED(1L)) return 5;
#if 0
    unused
#endif
    return 0;
}
