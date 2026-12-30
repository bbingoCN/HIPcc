/* LINK: -lssl
   Declared but unused functions must not become undefined symbols: OPENSSL_init_crypto is in libcrypto, which
   -lssl loads but doesn't offer, so ld stops with "DSO missing from command line". */
#include <stdio.h>
extern int OPENSSL_init_crypto(unsigned long long opts, const void *settings);
extern int not_anywhere(void);
int main(void) { puts("ok"); return 0; }
