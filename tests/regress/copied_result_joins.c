// The result of a function that is copied to where it is called, on one of two ways that join behind it. With -O1, where the call was is
// nothing left in front of the join, and what the code behind it needs was not looked for on that way.
struct ns { int id; }; struct cred { long pad; struct ns *ns; };
struct ns first = {1};
static inline struct ns *current_ns(void) { return &first; }
static inline int one(void) { return 1; }
__attribute__((noinline)) int id_of(struct ns *n) { return n->id; }
__attribute__((noinline)) int pick(struct cred *c, int *out) {
    struct ns *n = c ? c->ns : current_ns();
    int k = out ? *out : one();
    return id_of(n) * 10 + k;
}
int main(void) {
    struct ns other = {2}; struct cred c = {0, &other}; int five = 5;
    if (pick(&c, &five) != 25) return 1;
    if (pick(0, &five) != 15) return 2;
    if (pick(&c, 0) != 21) return 3;
    if (pick(0, 0) != 11) return 4;
    return 0;
}
