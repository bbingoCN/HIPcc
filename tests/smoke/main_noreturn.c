/* C99 5.1.2.2.3: reaching the end of main returns 0. */
static int noisy(void) { return 77; }
int main(void) { noisy(); }
