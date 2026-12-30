/* cleanup when goto leaves a block, and with several pointers in one declaration (GLib: g_autofree char *a = .., *b = ..). */
int printf(const char *, ...);
static void bye(int *p) { printf("bye %d\n", *p); }
static void drop(char **p) { printf("drop %s\n", *p ? *p : "(null)"); }
#define A __attribute__((cleanup(bye)))
#define D __attribute__((cleanup(drop)))
static int leave(int k) { A int o = 1; { A int in = 2; if (k) goto out; printf("in\n"); } printf("after\n"); out: printf("out\n"); return o; }
static void loop(void) { for (int i = 0; i < 3; i++) { A int x = 10 + i; if (i == 1) goto done; } done: printf("done\n"); }
static void back(void) { int n = 0; again: { A int x = 20 + n; if (n++ < 2) goto again; } printf("end\n"); }
static void two(void) { D char *a = "a", *b = "b"; }
static void two_null(void) { D char *a = 0, *b = 0; }
static void three(void) { D char *a = "a", *b, *c = "c"; b = "b"; }
int main(void) { leave(1); leave(0); loop(); back(); two(); two_null(); three(); return 0; }
