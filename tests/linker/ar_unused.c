int never_defined(void);
int unused(void) { return never_defined(); } // only an error if the linker takes this member
