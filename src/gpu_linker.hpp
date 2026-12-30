#pragma once
#include <stddef.h>
#include <stdint.h>
#include <string>
#include <vector>

// Links x86-64 Linux programs on the GPU, without running cc, ld or collect2.

// An object file that is already in memory. The bytes must stay valid during the call.
struct GpuLinkMemObject {
    std::string    name; // shown in error messages
    const uint8_t* data;
    size_t         size;
};

// `args` is what would follow `cc` on the command line, in the same order:
// objects, archives, -l, -L, -Wl,..., -static, -no-pie, -o. `mem_objects` are
// linked before the first input file in `args`.
// Returns 0 when the program was written. Otherwise it prints the reason to
// stderr, returns 1, and leaves no output file.
int gpu_link(const std::vector<std::string>& args,
             const std::vector<GpuLinkMemObject>& mem_objects = {});

// The linker keeps its GPU buffers, and the system libraries it has read, for the
// next link in the same process. This frees them.
void gpu_link_release_pool();
