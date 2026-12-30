/* (__extension__ ({ ... })), the form of GLib's macros. */
typedef unsigned long U;
int printf(const char *, ...);
static void set(U *p, U v) { *p = v; }
U b1(void) { U id = 0; (__extension__ ({ set(&id, 1); })); return id; }
U b2(void) { U id = 0; (({ set(&id, 2); })); return id; }
U b3(void) { U id = 0; __extension__ ({ set(&id, 3); }); return id; }
U b4(void) { U id = 0; U r = (__extension__ ({ set(&id, 4); id; })); return id + 10 * r; }
U b5(void) { U id = 0; if ((__extension__ ({ set(&id, 5); id; }))) return id; return 0; }
U b6(void) { U id = 0; U r = 1 + (__extension__ ({ set(&id, 6); id; })); return id + 10 * r; }
U b7(void) { U id = 0; (__extension__ ({ id = 7; })); return id; }
U b8(void) { U id = 0; (void)(__extension__ ({ id = 8; })); return id; }
U b9(void) { U id = 0; (__extension__ (id = 9)); return id; }
U b10(void) { U id = 0; U r = (__extension__ (id = 10)); return id + r; }
U b11(void) { U id = 0; U r = __extension__ (id = 11) + 1; return id + r; }
U b12(void) { U id = 0; return (__extension__ ({ U z = 12; id = z; z; })) + id; }
U b13(void) { U id = 0; return !(__extension__ ({ U z = 12; id = z; z; })) + id; }
U b14(void) { U id = 0; set(&id, (__extension__ ({ U z = 14; z; }))); return id; }
int main(void) {
#define P(n) printf(#n " %lu\n", b##n());
P(1) P(2) P(3) P(4) P(5) P(6) P(7) P(8) P(9) P(10) P(11) P(12) P(13) P(14) return 0; }
