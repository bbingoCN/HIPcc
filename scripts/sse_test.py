#!/usr/bin/env python3
"""Calls every intrinsic of include/xmmintrin.h and emmintrin.h on random operands, built by HIPcc with
these headers and by gcc with its own. The output has to be the same. HIP_CC=... picks the compiler."""
import os, re, subprocess, sys, tempfile

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
compiler = os.path.abspath(os.environ.get("HIP_CC", root + "/build/hip-cc"))


def program(header):
    src=open(header).read(); base=re.findall(r'static __inline (\w+(?: \w+)*?) (_mm_\w+)\(([^)]*)\) \{',src)
    o=['#include <stdio.h>','#include <string.h>','#include <stdlib.h>','#include <emmintrin.h>','static unsigned char bufs[64] __attribute__((aligned(16)));',
    'static unsigned long long s=88172645463325252ULL; static unsigned long long rnd(void){s^=s<<13;s^=s>>7;s^=s<<17;return s;}',
    'static float rf(void){switch(rnd()%8){case 0:return 0.0f;case 1:return -0.0f;case 2:return (float)(int)rnd()*4.0f;case 3:return (float)((int)(rnd()%9)-4)/2.0f;case 4:return 0.0f/(float)(s&0);default:return (float)(int)(rnd()%200000-100000)/16.0f;}}',
    'static double rd(void){switch(rnd()%8){case 0:return 0.0;case 1:return (double)(long long)rnd()*4.0;case 2:return (double)((int)(rnd()%9)-4)/2.0;case 3:return (double)(int)rnd()+0.5;default:return (double)(int)(rnd()%200000-100000)/16.0;}}',
    'static __m128 rps(void){float f[4]={rf(),rf(),rf(),rf()};return _mm_loadu_ps(f);} static __m128d rpd(void){double d[2]={rd(),rd()};return _mm_loadu_pd(d);} static __m128i rsi(void){long long q[2]={(long long)rnd(),(long long)rnd()}; if(rnd()%3==0){memset(q,(int)rnd(),8);} return _mm_loadu_si128((__m128i*)q);}',
    'static void P(const char*n,const void*p,int k){const unsigned char*c=p;printf("%s",n);while(k--)printf(" %02x",*c++);puts("");}',
    '/* the sign and payload of a NaN are free */ static void Pf(const char*n,const void*p){float f[4];memcpy(f,p,16);printf("%s",n);for(int k=0;k<4;k++){unsigned u;memcpy(&u,f+k,4);if((u&0x7fffffffu)>0x7f800000u)printf(" nan");else printf(" %08x",u);}puts("");} static void Pd(const char*n,const void*p){double f[2];memcpy(f,p,16);printf("%s",n);for(int k=0;k<2;k++){if(f[k]!=f[k])printf(" nan");else P("",f+k,8);}puts("");}']
    imm={'_mm_shuffle_ps','_mm_shuffle_pd','_mm_shuffle_epi32','_mm_shufflelo_epi16','_mm_shufflehi_epi16','_mm_slli_si128','_mm_srli_si128','_mm_extract_epi16','_mm_insert_epi16'}
    skip={'_mm_pause','_mm_getcsr','_mm_setcsr','_mm_sfence','_mm_lfence','_mm_mfence','_mm_clflush','_mm_malloc','_mm_free'}
    body=[]; names=set()
    for ret,name,args in base:
        if name in skip or name in names: continue
        names.add(name); ps=[a.strip() for a in args.split(',')] if args.strip()!='void' else []
        def val(t,last,i):
            t=t.rsplit('__',1)[0].strip() if not t.startswith('__m') else re.match(r'(__m128[di]?)( \*)?',t).group(0).strip()
            if t=='__m128': return 'rps()'
            if t=='__m128d': return 'rpd()'
            if t=='__m128i': return 'rsi()' if not ((name.startswith('_mm_sr') or name.startswith('_mm_sl')) and i==1) else '_mm_cvtsi64_si128((long long)(rnd()%70))'
            if t.endswith('*') or '*' in t: return ('(const __m128i*)' if 'const' in t and 'm128i' in t else '(__m128i*)' if 'm128i' in t else '(const __m64*)' if 'pi' in name and 'const' in t else '(__m64*)' if name.endswith('_pi') else '(void*)')+'bufs'
            if t=='float': return 'rf()'
            if t=='double': return 'rd()'
            if name in imm and i==len(ps)-1: return str((hash_(name)+val.n)%(8 if name.endswith('ct_epi16') or name.endswith('rt_epi16') else 256))
            if (name.startswith('_mm_sr') or name.startswith('_mm_sl')): return '(int)(rnd()%70)'
            return '(int)rnd()' if t!='long long' else '(long long)rnd()'
        def hash_(s): return sum(map(ord,s))
        for rep in range(6):
            val.n=rep*37
            # one argument after the other: compilers evaluate those of a call in different orders
            vs=[val(a,False,i) for i,a in enumerate(ps)]
            decl=' '.join(f'__typeof__({v}) a{i}={v};' for i,v in enumerate(vs) if '()' in v and not v.isdigit())
            call=f'{name}({", ".join(f"a{i}" if "()" in v else v for i,v in enumerate(vs))})'
            pre=decl+' '+('for(int k=0;k<64;k+=8){double d=rd();memcpy(bufs+k,&d,8);} ' if '*' in args else '')
            if name=='_mm_undefined_ps': continue
            if ret=='void': body.append(f'{{ {pre}{call}; P("{name}",bufs,16); }}')
            else:
                pr={'__m128':'Pf','__m128d':'Pd'}.get(ret)
                body.append(f'{{ {pre}{ret} r={call}; '+(f'{pr}("{name}",&r)' if pr else f'P("{name}",&r,sizeof r)')+'; }')
    chunks=[body[i:i+60] for i in range(0,len(body),60)]
    for i,c in enumerate(chunks): o.append(f'static void t{i}(void){{\n'+'\n'.join(c)+'\n}')
    o.append('int main(void){for(int i=0;i<40;i++){'+''.join(f't{i}();' for i in range(len(chunks)))+'}return 0;}')
    return '\n'.join(o)


bad = 0
for h in ("xmmintrin", "emmintrin"):
    with tempfile.TemporaryDirectory() as d:
        open(d + "/t.c", "w").write(program(f"{root}/include/{h}.h"))
        subprocess.run(["gcc", "-w", "-O0", "t.c", "-lm", "-o", "ref"], cwd=d, check=True)
        r = subprocess.run(["timeout", "40", compiler, "-w", "t.c", "-lm", "-o", "out"], cwd=d, capture_output=True, text=True)
        if r.returncode:
            print(f"FAIL {h}: doesn't compile: {r.stderr[-300:]}")
            bad = 1
            continue
        a, b = [subprocess.run(["./" + x], cwd=d, capture_output=True, text=True, timeout=20).stdout.splitlines() for x in ("ref", "out")]
        diff = sorted({x.split()[0] for x, y in zip(a, b) if x != y})
        ok = a == b and len(a) > 0
        bad |= not ok
        print(f"{'PASS' if ok else 'FAIL'} {h}: {len(a)} results", *diff[:20])
sys.exit(bad)
