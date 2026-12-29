__attribute__((section(".init.text"))) int f(int x){return x*3+1;}
__attribute__((section(".init.data"))) int v=42;
int main(void){return f(1)+v;}
