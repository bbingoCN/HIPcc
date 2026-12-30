#!/usr/bin/env python3
"""Compares the layout of random structs and unions with gcc: bit-fields, packing and alignment.

usage: fuzz_layout.py [seed] [count] [features]   (HIP_CC picks the compiler, default build/hip-cc)
features: letters of what to use besides plain members and bit-fields, default all: p #pragma pack,
          s packed structs, f packed members, a aligned

Each program prints the bytes after storing to every member, after static and local
initializers, and the values read back.
"""
import os, random, subprocess, sys, tempfile
G = os.path.abspath(os.environ.get('HIP_CC', os.path.join(os.path.dirname(__file__), '..', 'build', 'hip-cc')))
F = sys.argv[3] if len(sys.argv) > 3 else 'psfa'
def only(l): # attributes whose feature is on
    return [x for x in l if ('packed' not in x or 's' in F) and ('aligned' not in x or 'a' in F)]
INT = [('char', 8, 0), ('signed char', 8, 1), ('unsigned char', 8, 0), ('short', 16, 1), ('unsigned short', 16, 0), ('int', 32, 1), ('unsigned', 32, 0),
       ('long', 64, 1), ('unsigned long', 64, 0), ('_Bool', 1, 0)]

def record(r, name, depth=0):
    """Returns the definition and the paths of its scalar members as (path, width, signed)."""
    kind = 'union' if r.random() < .15 else 'struct'
    body, paths = [], []
    for i in range(r.randint(1, 6)):
        m, x = f'm{i}', r.random()
        if x < .6:
            t, bits, sg = r.choice(INT)
            w = r.randint(1, bits)
            if r.random() < .08: body.append(f'{t if t != "_Bool" else "int"} : 0;'); continue
            if r.random() < .05: body.append(f'{t} : {w};'); continue
            attr = ' __attribute__((packed))' if r.random() < .1 and 'f' in F else ''
            body.append(f'{t} {m} : {w}{attr};'); paths.append((m, w, sg))
        elif x < .85 or depth:
            t, bits, sg = r.choice(INT)
            attr = r.choice([''] * 8 + ([' __attribute__((packed))'] if 'f' in F else []) + ([' __attribute__((aligned(8)))', ' __attribute__((aligned(2)))'] if 'a' in F else []))
            body.append(f'{t} {m}{attr};'); paths.append((m, bits, sg))
        elif x < .93:
            d, p = record(r, '', depth + 1)
            anon = r.random() < .4 and kind == 'struct'
            if anon: d = d.replace(' m', f' a{i}m'); p = [('a%dm' % i + q[1:], w, s) for q, w, s in p]
            body.append(d + (';' if anon else f' {m};')); paths += [(q if anon else f'{m}.{q}', w, s) for q, w, s in p]
        else:
            t, bits, sg = r.choice(INT[:9]); n = r.randint(1, 3)
            body.append(f'{t} {m}[{n}];'); paths += [(f'{m}[{k}]', bits, sg) for k in range(n)]
    attr = r.choice([''] * 5 + only(['__attribute__((packed)) ', '__attribute__((packed)) ', '__attribute__((aligned(16))) ', '__attribute__((packed, aligned(4))) ']))
    return f'{kind} {attr}{name} {{ {" ".join(body)} }}', paths

def program(seed):
    r = random.Random(seed); out, main = ['int printf(const char *, ...); void *memset(void *, int, unsigned long); extern int volatile zero; int volatile zero;',
        'static void dump(const char *n, void *p, int s) { printf("%s", n); for (int i = 0; i < s; i++) printf(" %02x", ((unsigned char *)p)[i]); printf("\\n"); }'], []
    for i in range(8):
        pack = r.choice([0, 0, 0, 1, 2, 4, 8]) if 'p' in F else 0
        d, paths = record(r, f's{i}')
        if pack: out.append(f'#pragma pack(push, {pack})')
        out.append(d + ';')
        if pack: out.append('#pragma pack(pop)')
        tag = d.split()[0] + f' s{i}'
        vals = lambda: ', '.join(f'.{q} = {r.getrandbits(w)}ul' for q, w, s in r.sample(paths, min(len(paths), 4)))
        if paths: out.append(f'{tag} g{i} = {{ {vals()} }};')
        f = [f'static void t{i}(void) {{ {tag} x; printf("{i}: %d %d\\n", (int)sizeof x, (int)__alignof__(x));']
        if paths: f.append(f'dump("static", &g{i}, sizeof g{i});')
        for q, w, s in paths:
            v = r.getrandbits(w)
            f.append(f'memset(&x, {r.choice(["0", "255"])}, sizeof x); x.{q} = {v}ul + zero; dump("{q}", &x, sizeof x); printf("%lld", (long long)x.{q}); x.{q} += 3; printf(" %lld", (long long)x.{q}); x.{q}--; printf(" %lld", (long long)(x.{q} ^= 5)); dump("", &x, sizeof x);')
        # The bytes of a local union that its initializer does not set are undefined.
        if paths and 'union' not in d: f.append(f'{{ {tag} y = {{ {vals()} }}; {" ".join(f'printf("%lld ", (long long)y.{q});' for q, w, s in paths)} printf("\\n"); }}')
        out.append(' '.join(f) + ' }'); main.append(f't{i}();')
    return '\n'.join(out) + '\nint main(void) { ' + ' '.join(main) + ' return 0; }\n'

if __name__ == '__main__':
    seed, count = (int(sys.argv[k]) if len(sys.argv) > k else d for k, d in ((1, 1), (2, 40)))
    with tempfile.TemporaryDirectory() as d:
        names = [f'{d}/l{seed + i}' for i in range(count)]
        for i, n in enumerate(names): open(n + '.c', 'w').write(program(seed + i))
        ref = [subprocess.Popen(f'gcc -w -O0 {n}.c -o {n}.r 2> {n}.e && {n}.r > {n}.ro', shell=True) for n in names]
        ok = [p.wait() == 0 for p in ref]
        os.mkdir(d + '/o'); r = subprocess.run([G, '--outdir', d + '/o', *(n + '.c' for n, k in zip(names, ok) if k)], capture_output=True, text=True)
        bad = 0
        for i, (n, k) in enumerate(zip(names, ok)):
            if not k: print('skip', seed + i, open(n + '.e').readline()[:150]); continue
            o = d + '/o/' + os.path.basename(n) + '.o'
            if not os.path.exists(o): bad += 1; print('BAD', seed + i, 'does not compile', next((l for l in r.stderr.split('\n') if os.path.basename(n) in l), '')[:200]); continue
            subprocess.run(['gcc', o, '-o', n + '.h'], check=True); subprocess.run(f'{n}.h > {n}.ho', shell=True)
            a, b = open(n + '.ro').read().split('\n'), open(n + '.ho').read().split('\n')
            if a != b:
                j = next(j for j in range(len(a)) if j >= len(b) or a[j] != b[j]); bad += 1
                s = [l for l in a[:j + 1] if ': ' in l][-1].split(':')[0]
                print('BAD', seed + i, f's{s}', (lambda t: (t[t.rfind('\n#pragma', 0, t.find(f' s{s} {{')):].split('\n')[1] + ' ' if t.rfind('push', 0, t.find(f' s{s} {{')) > t.rfind('(pop', 0, t.find(f' s{s} {{')) else '') + next(l for l in t.split('\n') if f' s{s} {{' in l))(open(n + '.c').read())[:260]); print('   gcc  ', a[j][:150]); print('   hipcc', b[j][:150] if j < len(b) else '-')
        print(f'{bad} bad of {sum(ok)}'); sys.exit(bad != 0)
