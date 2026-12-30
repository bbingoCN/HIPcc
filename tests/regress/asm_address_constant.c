// The address of an object is a constant for "i", however it is written, also as an argument of an inlined function.
struct key { int on; void *p; };
struct wrap { int pad; struct key key; struct key more[4]; };
struct wrap my_key;
typedef unsigned long ul;
extern ul __start_addresses[], __stop_addresses[];
#define ALWAYS static inline __attribute__((always_inline))
ALWAYS void put(struct key *const k) { __asm__ volatile(".pushsection addresses,\"aw\"\n .quad %c0\n .popsection" : : "i"(k)); }
ALWAYS void deeper(struct wrap *w) { put(&w->key); put(&w->more[1]); put(w->more + 2); }
#define BRANCH(x) ({ _Bool r; if (__builtin_types_compatible_p(typeof(*x), struct key)) r = 0; else { put(&(x)->key); r = 1; } r; })
int main(void) {
    put(&my_key.key);
    put(&(&my_key)->key);
    put(&(*&my_key).key);
    put(&((struct wrap *)&my_key)->key);
    put(&(&my_key)->more[2]);
    put(1 ? &my_key.key : (struct key *)0);
    if (!BRANCH(&my_key)) return 1;
    deeper(&my_key);
    ul want[] = {(ul)&my_key.key, (ul)&my_key.more[2], (ul)&my_key.more[1]};
    int found[3] = {0, 0, 0}, n = 0;
    for (ul *a = __start_addresses; a < __stop_addresses; a++, n++) for (int i = 0; i < 3; i++) found[i] += *a == want[i];
    if (n != 10) return 2;
    if (found[0] != 7 || found[1] != 2 || found[2] != 1) return 3;
    return 0;
}
