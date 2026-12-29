/* More enumerators and functions in one file than the compiler's initial per-file
   tables hold. Kept under 120,000 tokens, above which larger tables are used. */
#define X10(m, p) m(p##0) m(p##1) m(p##2) m(p##3) m(p##4) m(p##5) m(p##6) m(p##7) m(p##8) m(p##9)
#define X100(m, p) X10(m, p##0) X10(m, p##1) X10(m, p##2) X10(m, p##3) X10(m, p##4) X10(m, p##5) X10(m, p##6) X10(m, p##7) X10(m, p##8) X10(m, p##9)
#define X1000(m, p) X100(m, p##0) X100(m, p##1) X100(m, p##2) X100(m, p##3) X100(m, p##4) X100(m, p##5) X100(m, p##6) X100(m, p##7) X100(m, p##8) X100(m, p##9)
#define X5000(m, p) X1000(m, p##0) X1000(m, p##1) X1000(m, p##2) X1000(m, p##3) X1000(m, p##4)
#define ENUMERATOR(n) n,
#define FUNCTION(n) static int n(void) { return 1; }
enum many { X5000(ENUMERATOR, a) X5000(ENUMERATOR, b) LAST };
X5000(FUNCTION, f)
static int (*const table[])(void) = { X5000(ENUMERATOR, f) };

int main(void) {
    int n = 0;
    for (unsigned i = 0; i < sizeof table / sizeof *table; i++) n += table[i]();
    return !(LAST == 10000 && n == 5000);
}
