# HIPcc

Compile C programs using your AMD GPU. Port of [gpucc](https://github.com/kklemon/gpucc).

The whole compiler runs on the GPU, from preprocessing to the linked x86-64 program. It needs no other compiler or linker, only the C library with its headers. Inline assembly that HIPcc doesn't know goes to your system's `as`.

## Benchmarks

GCC `-O2` vs HIPcc daemon, compile time without linking:

| Project | Files | GCC `-O2` | HIPcc daemon | Speedup |
|---|---:|---:|---:|---:|
| zlib 1.3.1 | 15 | 445 ms | **34 ms** | 13× |
| Lua 5.4.7 | 33 | 1,218 ms | **95 ms** | 12× |
| zstd 1.5.6 | 32 | 7,268 ms | **73 ms** | 99× |
| mbedTLS 2.28.9 | 96 | 1,758 ms | **121 ms** | 14× |
| SQLite 3.47.2 | 2 | 23,459 ms | **131 ms** | 179× |

Measured on a Radeon RX 6700 XT with ROCm 10.2, against GCC 16.2.1 on a Ryzen 5 5600G using all 12 threads. The daemon was already warm.

HIPcc optimizes far less than `-O2`, so the programs it produces run slower than GCC's. All five give the same test output as their GCC builds.

## Install

You need Linux on x86-64, an RDNA or newer AMD GPU, and ROCm with HIP. Only the RX 6700 XT (`gfx1031`) has been tested. On Arch:

```bash
sudo pacman -S hip-runtime-amd rocm-device-libs rocminfo hipcub
make -j4
```

## Usage

```bash
./build/gpucc-client hello.c -o hello                  # starts the daemon on first use
./build/gpucc-client --outdir objs -Iinclude src/*.c   # many files at once
./build/gpucc-client --daemon-stop
```

`./build/gpucc` takes the same options and runs without the daemon.

Only one HIPcc uses the GPU at a time, so `make -j` works but doesn't help. Give it many files at once instead.

## What it compiles

These build with HIPcc alone and pass the same tests as their GCC builds:

- GCC 4.7.4: its `cc1` generates the same assembly as one built by GCC, at `-O0`, `-O2`, `-O3` and `-Os`
- SQLite, Lua, tmux, curl, zlib, zstd and mbedTLS
- [waytator](https://github.com/faetalize/waytator), a GTK 4 app

HIPcc is experimental. Missing so far:

- `_Complex` arithmetic and nested functions, which are errors
- Shared libraries and linker scripts
- `const` on a pointed-to type, which `_Generic` ignores
- Warnings, and some errors: about one in four invalid programs compiles without a message

Object files can differ between two runs in where strings and static data are placed. The code is the same.

## Tests

```bash
make test
./scripts/fetch_benchmarks.sh && make test-real   # compares five real projects with GCC
./scripts/bench_projects.sh                      # the table above
```

The documents in [`docs/`](docs) come from gpucc, and their figures were measured on an RTX 3090.

## License

[GPLv3](LICENSE). The code from gpucc is under the [MIT license](LICENSE.gpucc).
