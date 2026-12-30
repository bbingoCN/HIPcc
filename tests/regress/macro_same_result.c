// C is expanded twice on one line, the second time through A. Then the A in it is the one that must stay as it is.
int strcmp(const char *, const char *);
#define TEXT_(...) #__VA_ARGS__
#define TEXT(...) TEXT_(__VA_ARGS__)
#define A C
#define C this_text_is_long_enough_to_be_kept A
int main(void) {
    if (strcmp(TEXT(C A), "this_text_is_long_enough_to_be_kept C this_text_is_long_enough_to_be_kept A")) return 1;
    if (strcmp(TEXT(A C), "this_text_is_long_enough_to_be_kept A this_text_is_long_enough_to_be_kept C")) return 2;
    return 0;
}
