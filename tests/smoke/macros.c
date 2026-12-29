#define SQ(x) ((x)*(x))
#if SQ(3) == 9
int v = SQ(5);
#else
int v = 1;
#endif
int main(void){int s=0;for(int i=0;i<4;i++)s+=v;return s;}
