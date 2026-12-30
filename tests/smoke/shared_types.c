// f, g and main are compiled at the same time. f and main both need the type "pointer to slot
// element", which nothing declares: whoever comes first creates it for the other. smoke.sh
// compiles this many times, since a core that reads the new type too early only sometimes loses.
struct base { unsigned code:16; unsigned f:1; };
typedef struct tn { struct base base; int pad[4]; } *tree;
typedef struct rt { unsigned code:16; unsigned m:8; unsigned j:1; unsigned call:1; union { struct { union {long i; tree t; struct rt*r;} fld[3]; } s; } u; } *rtx;
int cls[]={9,8,3,4};
int f(rtx x){
  unsigned a=8;
  if ((x->call ? ((tree)((void *)0)) : (x->u.s.fld[1].t)) && 1) a+=16;
  return a;
}
int g(int c, tree a, tree b){ return c; }
int main(void){ struct tn t={{2,1},{1,2,3,4}}, u={{3,1},{5,6,7,8}}; struct rt r={5,1,0,0}; r.u.s.fld[1].t=&t; return f(&r) != 24 || r.u.s.fld[1].t != &t; }
