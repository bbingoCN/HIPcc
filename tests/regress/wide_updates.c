// Compound assignments to built-in types. With leftovers of other programs in the GPU's memory, these types counted as _Atomic, and a
// 128-bit one then was an error. regress.sh fills the memory with garbage in one of its runs.
typedef unsigned __int128 u128;
int main(void) {
    u128 a = (u128)1 << 70, b = 3;
    a >>= 6; a |= 5; a += b; a *= 2;
    if ((unsigned long long)(a >> 64) != 2 || (unsigned long long)a != 16) return 1;
    a++; --b;
    if ((unsigned long long)a != 17 || (unsigned long long)b != 2) return 2;
    long double l = 1.5L; l *= 2; l++;
    if (l != 4.0L) return 3;
    return 0;
}
