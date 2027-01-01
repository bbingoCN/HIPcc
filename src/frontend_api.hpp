#pragma once
#include "compiler_api.hpp"

// What the preprocessor and lexer found out about the files of a batch, for the driver.

struct FrontendDiag {
    uint32_t    tu;     // index in the batch
    bool        error;  // else a warning
    std::string file;
    uint32_t    line;   // 0 if unknown
    std::string text;
};

// A header that is not in the GPU's file system. The host only loads the ones it sees in plain
// #include lines, so the driver looks for it on disk and starts over if it is there.
struct FrontendMissingHeader {
    uint32_t    tu;
    std::string includer; // path of the file with the #include
    int32_t     includer_dir;
    std::string name;
    bool        quoted, next;
    bool        required; // false: only __has_include asks
};

struct FrontendReport {
    std::vector<FrontendDiag>          diags;
    std::vector<FrontendMissingHeader> missing;
};

// Of the last gpu_run_frontend().
FrontendReport gpu_frontend_report(const GpuVfs& vfs);
// "file:line" of an offset in the text that the last gpu_run_frontend() made, for file `tu` of the batch.
std::string gpu_frontend_location(const GpuVfs& vfs, uint32_t tu, uint32_t src_off);
// Three batches can keep their text and tokens at the same time: the next runs use the buffers of number 0, 1 or 2.
// Two can keep what gpu_start_frontend() leaves to gpu_run_frontend(): pass1_slot, 0 or 1.
void gpu_frontend_use_slot(int slot, int pass1_slot);

struct FrontendOptions {
    bool unsigned_char = false;
    bool mixed_chars = false; // a plain `char` isn't signed or unsigned in all files alike, see gpu_frontend_batch_chars()
    bool assembler = false; // the files are assembly, where a line that starts with # may be a comment
    bool short_wchar = false;
};
void gpu_frontend_set_options(const FrontendOptions& o);
// Is a plain `char` unsigned in the next batch? All files of a batch are alike in that, because they share tokens.
void gpu_frontend_batch_chars(bool is_unsigned);

// For -E: preprocesses a batch and returns the text of each file, with `# line "file"` markers unless
// `no_markers`. With `macros` it returns the definitions at the end of each file instead (-dM).
void gpu_run_preprocess_only(const GpuVfs& vfs, TuDesc* d_tus, uint32_t num_tus, TokenStreamSoA& ts,
                             bool no_markers, bool macros, std::vector<std::string>& out);

// The files each file of the last batch includes, as ids, itself first (for -MD).
std::vector<std::vector<int32_t>> gpu_frontend_included_files(uint32_t num_tus);
