// A function that is nested so deeply that it is compiled again with more stack still has each static only once. In a
// section that the program goes through as a list, a second one would be seen.
struct entry { long id; const char *name; };
extern const struct entry __start_entries[], __stop_entries[];
#define ENTRY(n) static const struct entry e##n __attribute__((section("entries"), used)) = { n, #n }
#define P4(x) (((((x) + 1) ^ 1) + 1) ^ 1)
#define P16(x) P4(P4(P4(P4(x))))
#define P64(x) P16(P16(P16(P16(x))))
static long flat(long v) { ENTRY(1); static long calls; return v + e1.id + ++calls; }
static long deep(long v) { ENTRY(2); ENTRY(3); static long calls; return P64(P64(v)) * 0 + v + e2.id + e3.id + ++calls; }
static long after(long v) { ENTRY(4); return v + e4.id; }

int main(void) {
    if (flat(1) != 3 || deep(1) != 7 || deep(1) != 8 || after(1) != 5) return 1;
    int seen[5] = { 0 };
    for (const struct entry *e = __start_entries; e < __stop_entries; e++) seen[e->id]++;
    for (int i = 1; i < 5; i++) if (seen[i] != 1) return 1 + i;
    return 0;
}
