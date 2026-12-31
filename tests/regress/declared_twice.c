// Names that are declared several times, or in ways whose meaning only shows later. In a large file, many workers do this
// at the same time.
int count;                       // declarations that say the same again, in front of and behind the value
extern int count;
int count = 4;
extern int count;
static long later;
static long later = 6;
long *pointer_to_later = &later;

static int hidden(int x);        // static, although the definition doesn't say so
int hidden(int x) { return x + 1; }
int plain(int), plain(int x);
int plain(int x) { return hidden(x) * 2; }
extern int plain(int);
int maybe(void) __attribute__((weak));
int maybe(void);
int kept(void) __attribute__((used));
int kept(void) { return 3; }

enum small { S0, S1 = 200 } __attribute__((packed));
enum __attribute__((packed)) medium { M0 = -1, M1 = 300 };
enum wide { W0, W1 = 0x1ffffffffL };
enum chained { C0 = S1 + 1, C1, C2 = C1 << 1 | 1, C3 = -(C0), C4 = sizeof(long) * 2 };
typedef enum small enum_t;
struct holds { enum small s; enum medium m; enum wide w; __typeof__(struct tag) *t; __typeof__(enum_t *) e; };
struct tag { int in_tag; };

extern char bytes[], *text, more[C4];
extern int table[(((100) + ((sizeof(long) * 8)) - 1) / ((sizeof(long) * 8)))][C1 - 200], number;
char bytes[] = "xyz", *text = bytes + 1, more[C4] = { 7 };
int table[2][2] = { { 1, 2 }, { 3, 4 } }, number = 9;

struct ops { int (*get)(int); int value; } ops = { hidden, 5 };
extern typeof(*(((struct ops *)0)->get)) hidden_too;
extern typeof(*((int (*)(int))((void *)0))) plain_too;
extern typeof(*&ops.value) a_variable;
extern typeof(*(((struct ops *)0)->get)) hidden_too;
int hidden_too(int x) { return hidden(x); }
int a_variable = 11;
typedef int count_t;
void uses_a_later_name(void) { int later_type = 3; count += later_type - 3; }
typedef int later_type;
int with_parameter(int later_type_2);
typedef char later_type_2;
later_type_2 character = 300 - 256 + 'a' - 44;

int main(void) {
    if (count != 4 || later != 6 || *pointer_to_later != 6) return 1;
    if (plain(1) != 4 || kept() != 3 || maybe) return 2;
    if (sizeof(enum small) != 1 || sizeof(enum medium) != 2 || sizeof(enum wide) != 8) return 3;
    if (C0 != 201 || C1 != 202 || C2 != 405 || C3 != -201 || C4 != 16) return 4;
    if (sizeof(struct holds) != 32 || sizeof bytes != 4 || sizeof more != 16 || sizeof table != 16) return 5;
    if (text[1] != 'z' || more[0] != 7 || table[1][0] != 3 || number != 9) return 6;
    if (hidden_too(1) != 2 || a_variable != 11 || ops.get(4) != 5) return 7;
    uses_a_later_name();
    return count == 4 && character == 'a' ? 0 : 8;
}
