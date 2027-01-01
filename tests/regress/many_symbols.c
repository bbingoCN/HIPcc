// More symbols than the first table of a small file has room for. It is read again then, and until that nothing may use what
// didn't fit. In a batch the file is only set aside, so regress.sh also compiles it alone.

#define F(n)    extern int d##n(int); extern int e##n; typedef int g##n; static inline int f##n(int a) { return a + 0x##n; }
#define F4(n)   F(n##0) F(n##1) F(n##2) F(n##3) F(n##4) F(n##5) F(n##6) F(n##7) F(n##8) F(n##9) F(n##a) F(n##b) F(n##c) F(n##d) F(n##e) F(n##f)
#define F8(n)   F4(n##0) F4(n##1) F4(n##2) F4(n##3) F4(n##4) F4(n##5) F4(n##6) F4(n##7) F4(n##8) F4(n##9) F4(n##a) F4(n##b) F4(n##c) F4(n##d) F4(n##e) F4(n##f)
F8(10) F8(11) F8(12) F8(13) F8(14) F8(15) F8(16) F8(17) F8(18) F8(19)

int main(void) { return f1000(1) != 0x1001 || f19ff(2) != 0x1a01; }
