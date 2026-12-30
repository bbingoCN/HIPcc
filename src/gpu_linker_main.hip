// Stand-alone front end of the linker: takes the arguments `cc` would get for linking.
//   hip-ld [--repeat N] *.o lib.a -lfoo -o prog
#include "gpu_linker.hpp"
#include "host_gpu_lock.hpp"
#include <chrono>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char** argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
    int repeat = 1;
    // Links after the first show what a resident daemon would need.
    if (args.size() >= 2 && args[0] == "--repeat") { repeat = atoi(args[1].c_str()); args.erase(args.begin(), args.begin() + 2); }
    if (args.empty()) { fprintf(stderr, "Usage: hip-ld [--repeat N] <arguments for cc>\n"); return 1; }
    new GpuLock; // never deleted: the GPU is in use until the process is gone
    int rc = 0;
    for (int i = 0; i < repeat && !rc; i++) {
        auto t = std::chrono::steady_clock::now();
        rc = gpu_link(args);
        if (repeat > 1) fprintf(stderr, "link %d: %.2f ms\n", i, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
    }
    return rc;
}
