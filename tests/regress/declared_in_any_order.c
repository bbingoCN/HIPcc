// Declarations that others finish later in a large file: values whose place depends on a struct that is laid out late,
// structs whose members depend on the size of other structs, and names declared with typeof.
typedef unsigned long size_t;
int strcmp(const char *, const char *);
#define USED __attribute__((__used__))

struct deep;
struct first { char pad[64 - sizeof(struct last *)]; struct deep *d; };
struct inner { long a; char b; };
typedef struct inner inner_t;
struct padded { char pad[40 - sizeof(struct inner)]; int x[sizeof(inner_t) / 8]; };           // 24 + 8
struct outer { char c; struct padded p[2]; char fill[100 - sizeof(struct padded) * 2]; };     // waits for the one above
struct chain { char n[sizeof(struct outer)]; const char k[sizeof(struct first) - 60]; };
struct counted { char n[sizeof(3 * (64 - sizeof(struct chain) / 4)) + sizeof((2)) + sizeof(struct inner)]; }; // 8 + 4 + 16
enum mode { OFF, ON };
struct calls { enum mode (*get)(enum mode, enum mode), kind; int (*put)(int); };
typedef struct { unsigned char raw[sizeof(struct chain)]; } raw_t;

static struct outer tentative;
static struct calls USED calls;
struct last { struct chain c; int n; };
static const char text[] = "one " "two\x41\0" "three";
static char writable[] __attribute__((__section__(".data.words"), __aligned__(32))) = "abc";
static struct last USED value = { .n = 5, .c = { .n = "xy" } };
static struct inner in = (struct inner){ 7, 'q' };
struct inner *pointer = &in, pair[2] = { { 1, 2 }, { 3, 4 } };
static struct inner *const constant = &pair[1];
static const int number = 3 * (4 + 1), negative = -7;
static const _Bool yes = 5;
static int zero;
int early = 1;
extern int early;
static struct calls calls = { .kind = ON };
struct flexible { int n; short more[]; };
static struct flexible flexible = { 2, { 8, 9 } };
int after_flexible = 11;

static enum mode flip(enum mode a, enum mode b) { return a == b ? OFF : ON; }
int twice(int x) { return 2 * x; }
extern typeof(twice) twice_too __attribute__((alias("twice")));
typedef int one_int(int);
extern typeof(one_int) twice;
extern typeof(twice) twice;
extern typeof(one_int) twice_too;
extern typeof(early) early;
extern __typeof__(struct inner) pair[];
extern __typeof__(unsigned long) somewhere;
unsigned long somewhere = 77;

__attribute__((unused)) __attribute__((noinline)) __attribute__((unused)) __attribute__((unused)) __attribute__((unused)) __attribute__((unused)) static size_t far_name(size_t a) { return a + 1; }

int main(void) {
    if (sizeof(struct padded) != 32 || sizeof(struct outer) != 104 || sizeof(struct first) != 64 || sizeof(struct counted) != 28) return 1;
    if (sizeof(struct chain) != 108 || sizeof(raw_t) != 108 || sizeof value != 112 || sizeof tentative != 104) return 2;
    if (sizeof text != 15 || text[7] != 'A' || text[8] || strcmp(text + 9, "three")) return 3;
    if (sizeof writable != 4 || ((size_t)writable & 31) || strcmp(writable, "abc")) return 4;
    if (value.n != 5 || value.c.n[1] != 'y' || value.c.n[2] || value.c.k[3]) return 5;
    if (in.a != 7 || in.b != 'q' || pointer->a != 7 || constant->a != 3 || pair[0].b != 2) return 6;
    if (number != 15 || negative != -7 || yes != 1 || zero || early != 1 || somewhere != 77) return 7;
    if (calls.kind != ON || calls.get || tentative.p[1].x[1]) return 8;
    if (flexible.n != 2 || flexible.more[1] != 9 || after_flexible != 11) return 9;
    calls.get = flip; calls.put = twice;
    if (calls.get(OFF, ON) != ON || calls.put(4) != 8 || twice_too(5) != 10 || far_name(1) != 2) return 10;
    return 0;
}
