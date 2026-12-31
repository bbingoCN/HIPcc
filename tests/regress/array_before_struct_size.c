// A type that is an array of a struct, whose size is only found out because a variable needs it, inside of other structs.
#include <stdio.h>
typedef struct mask { unsigned long bits[(64 + sizeof(long) * 8 - 1) / (sizeof(long) * 8)]; } mask_t;
typedef struct mask mask_var[1];
typedef mask_t mask_grid[2][3];
struct data { unsigned a, b; void *c; mask_var x; mask_var y; };
struct grid { char a; mask_grid g; char b; };
union either { char c; mask_grid g; };
static __typeof__(struct mask) tmp;
int main(void)
{
    printf("%zu %zu %zu %zu %zu\n", sizeof tmp, sizeof(struct data), __builtin_offsetof(struct data, y), sizeof(mask_var), sizeof(mask_grid));
    printf("%zu %zu %zu %zu\n", sizeof(struct grid), __builtin_offsetof(struct grid, b), sizeof(union either), _Alignof(struct grid));
    return 0;
}
