# HIPcc

Compile C programs using your AMD GPU. Port of [gpucc](https://github.com/kklemon/gpucc).

The whole compiler runs on the GPU, from preprocessing to x86-64 object files. Linking uses your system's `cc`.

## Benchmarks

GCC `-O2` vs HIPcc daemon, compile time without linking:

| Project | Files | GCC `-O2` | HIPcc daemon | Speedup |
|---|---:|---:|---:|---:|
| zlib 1.3.1 | 15 | 445 ms | **28 ms** | 16× |
| Lua 5.4.7 | 33 | 1,218 ms | **47 ms** | 26× |
| zstd 1.5.6 | 32 | 7,268 ms | **55 ms** | 132× |
| mbedTLS 2.28.9 | 96 | 1,758 ms | **81 ms** | 22× |
| SQLite 3.47.2 | 2 | 23,459 ms | **107 ms** | 219× |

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

HIPcc is experimental: C99 and GNU C coverage is incomplete, and error messages are minimal.

## Tests

```bash
make test
./scripts/fetch_benchmarks.sh && make test-real   # compares five real projects with GCC
```

The documents in [`docs/`](docs) come from gpucc, and their figures were measured on an RTX 3090.

## License

[GPLv3](LICENSE). The code from gpucc is under the [MIT license](LICENSE.gpucc).
