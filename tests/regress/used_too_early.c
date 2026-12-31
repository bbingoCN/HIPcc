// Has to be an error: the type is declared behind its use. Many workers declare the names of a large file in any order, so
// they have to look at the place, too.
typedef later one;
typedef int later;
one x;
int main(void) { return x; }
