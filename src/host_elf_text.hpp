#pragma once
// Writes a relocatable object as assembly that gives the same object again: the output of -S.
//
// Code is given as bytes, because the GPU encodes it directly and there is no instruction text. What
// inline asm put there with .ascii stays readable. Build systems look for it: the kernel compiles such
// a file with -S and takes the offsets of struct fields from the text.
#include "host_x86_as.hpp"
#include <algorithm>
#include <cstring>
#include <elf.h>
#include <string>
#include <vector>

namespace elf_text {

inline std::string quoted(const uint8_t* p, size_t n) {
    std::string r = "\"";
    char b[8];
    for (size_t i = 0; i < n; i++) {
        if (p[i] == '"' || p[i] == '\\') { r += '\\'; r += (char)p[i]; }
        else if (p[i] >= 32 && p[i] < 127) r += (char)p[i];
        else { snprintf(b, sizeof b, "\\%03o", p[i]); r += b; }
    }
    return r + "\"";
}

// Names with other characters than these have to be quoted.
inline std::string symbol_name(const std::string& n) {
    for (char c : n) if (!isalnum((unsigned char)c) && !strchr("._$@", c)) return quoted((const uint8_t*)n.data(), n.size());
    return n;
}

// Returns false, with `err` set, if the object has something that can't be written.
inline bool write(const std::string& obj, const std::string& source, std::string& out, std::string& err) {
    const uint8_t* d = (const uint8_t*)obj.data();
    if (obj.size() < sizeof(Elf64_Ehdr) || memcmp(d, ELFMAG, SELFMAG)) { err = "not an object file"; return false; }
    const auto* eh = (const Elf64_Ehdr*)d;
    const auto* sh = (const Elf64_Shdr*)(d + eh->e_shoff);
    const uint32_t n = eh->e_shnum;
    const char* names = (const char*)d + sh[eh->e_shstrndx].sh_offset;
    const Elf64_Sym* syms = nullptr;
    const char* str = nullptr;
    size_t nsyms = 0;
    std::vector<std::vector<const Elf64_Rela*>> relas(n);
    for (uint32_t i = 0; i < n; i++) {
        if (sh[i].sh_type == SHT_SYMTAB) { syms = (const Elf64_Sym*)(d + sh[i].sh_offset); nsyms = sh[i].sh_size / sizeof(Elf64_Sym); str = (const char*)d + sh[sh[i].sh_link].sh_offset; }
        if (sh[i].sh_type == SHT_RELA) for (size_t k = 0; k < sh[i].sh_size / sizeof(Elf64_Rela); k++) relas[sh[i].sh_info].push_back((const Elf64_Rela*)(d + sh[i].sh_offset) + k);
        if (sh[i].sh_type == SHT_GROUP) { err = "section groups can't be written with -S"; return false; }
    }
    auto name_of = [&](size_t i) -> std::string {
        if (ELF64_ST_TYPE(syms[i].st_info) == STT_SECTION) return ".Lsection" + std::to_string(syms[i].st_shndx);
        return symbol_name(str + syms[i].st_name);
    };
    char b[128];
    out = "\t.file\t" + quoted((const uint8_t*)source.data(), source.size()) + "\n";
    std::vector<std::vector<size_t>> at(n);
    for (size_t i = 1; i < nsyms; i++) {
        const Elf64_Sym& s = syms[i];
        const int type = ELF64_ST_TYPE(s.st_info), bind = ELF64_ST_BIND(s.st_info), vis = ELF64_ST_VISIBILITY(s.st_other);
        if (type == STT_SECTION || type == STT_FILE || str[s.st_name] == x86as::STRING_MARK) {
            if (str[s.st_name] == x86as::STRING_MARK && s.st_shndx < n) at[s.st_shndx].push_back(i);
            continue;
        }
        const std::string nm = name_of(i);
        if (bind == STB_GLOBAL && s.st_shndx != SHN_UNDEF) out += "\t.globl\t" + nm + "\n";
        if (bind == STB_WEAK) out += "\t.weak\t" + nm + "\n";
        if (vis) out += std::string("\t.") + (vis == STV_HIDDEN ? "hidden" : vis == STV_PROTECTED ? "protected" : "internal") + "\t" + nm + "\n";
        if (s.st_shndx == SHN_ABS) { snprintf(b, sizeof b, ", 0x%lx\n", (unsigned long)s.st_value); out += "\t.set\t" + nm + b; }
        else if (s.st_shndx == SHN_COMMON) { snprintf(b, sizeof b, ", %lu, %lu\n", (unsigned long)s.st_size, (unsigned long)s.st_value); out += "\t.comm\t" + nm + b; }
        else if (s.st_shndx < n && s.st_shndx) at[s.st_shndx].push_back(i);
        if (type == STT_FUNC || type == STT_OBJECT || type == STT_TLS || type == STT_GNU_IFUNC)
            out += "\t.type\t" + nm + (type == STT_FUNC ? ", @function\n" : type == STT_TLS ? ", @tls_object\n" : type == STT_OBJECT ? ", @object\n" : ", @gnu_indirect_function\n");
    }
    for (uint32_t i = 1; i < n; i++) {
        const Elf64_Shdr& s = sh[i];
        if (s.sh_type == SHT_SYMTAB || s.sh_type == SHT_STRTAB || s.sh_type == SHT_RELA || s.sh_type == SHT_NULL) continue;
        const std::string nm = names + s.sh_name;
        std::string flags;
        for (auto f : {std::pair<uint64_t, char>{SHF_ALLOC, 'a'}, {SHF_WRITE, 'w'}, {SHF_EXECINSTR, 'x'}, {SHF_MERGE, 'M'}, {SHF_STRINGS, 'S'}, {SHF_TLS, 'T'}, {SHF_GNU_RETAIN, 'R'}}) if (s.sh_flags & f.first) flags += f.second;
        const char* type = s.sh_type == SHT_NOBITS ? "nobits" : s.sh_type == SHT_NOTE ? "note" : s.sh_type == SHT_INIT_ARRAY ? "init_array" : s.sh_type == SHT_FINI_ARRAY ? "fini_array" : s.sh_type == SHT_PREINIT_ARRAY ? "preinit_array" : s.sh_type == SHT_X86_64_UNWIND ? "unwind" : "progbits";
        out += "\t.section\t" + symbol_name(nm) + ",\"" + flags + "\",@" + type;
        if (s.sh_flags & SHF_MERGE) out += "," + std::to_string(s.sh_entsize);
        out += "\n";
        if (s.sh_addralign > 1) out += "\t.balign\t" + std::to_string(s.sh_addralign) + "\n";
        out += ".Lsection" + std::to_string(i) + ":\n";
        std::stable_sort(at[i].begin(), at[i].end(), [&](size_t x, size_t y) { return syms[x].st_value < syms[y].st_value; });
        std::stable_sort(relas[i].begin(), relas[i].end(), [](const Elf64_Rela* x, const Elf64_Rela* y) { return x->r_offset < y->r_offset; });
        size_t ns = 0, nr = 0;
        uint64_t p = 0;
        const uint8_t* data = d + s.sh_offset;
        for (;;) {
            uint64_t text = 0;
            for (; ns < at[i].size() && syms[at[i][ns]].st_value <= p; ns++) {
                const Elf64_Sym& y = syms[at[i][ns]];
                if (str[y.st_name] == x86as::STRING_MARK) { text = y.st_size; continue; }
                out += name_of(at[i][ns]) + ":\n";
                if (y.st_size) { snprintf(b, sizeof b, ", %lu\n", (unsigned long)y.st_size); out += "\t.size\t" + name_of(at[i][ns]) + b; }
            }
            for (; nr < relas[i].size() && relas[i][nr]->r_offset <= p; nr++) {
                const Elf64_Rela& r = *relas[i][nr];
                const char* t = x86as::reloc_name(ELF64_R_TYPE(r.r_info));
                if (!t) { err = "relocation type " + std::to_string(ELF64_R_TYPE(r.r_info)) + " can't be written with -S"; return false; }
                snprintf(b, sizeof b, "%+ld\n", (long)r.r_addend);
                out += std::string("\t.reloc\t., ") + t + ", " + name_of(ELF64_R_SYM(r.r_info)) + b;
            }
            if (p >= s.sh_size) break;
            uint64_t end = s.sh_size;
            if (ns < at[i].size()) end = std::min<uint64_t>(end, syms[at[i][ns]].st_value);
            if (nr < relas[i].size()) end = std::min<uint64_t>(end, relas[i][nr]->r_offset);
            if (text && p + text <= end) { out += "\t.ascii\t" + quoted(data + p, text) + "\n"; p += text; continue; }
            if (s.sh_type == SHT_NOBITS) { out += "\t.zero\t" + std::to_string(end - p) + "\n"; p = end; continue; }
            while (p < end) {
                const uint64_t m = std::min<uint64_t>(end - p, 16);
                out += "\t.byte\t";
                for (uint64_t k = 0; k < m; k++) { snprintf(b, sizeof b, k ? ",0x%02x" : "0x%02x", data[p + k]); out += b; }
                out += "\n";
                p += m;
            }
        }
    }
    return true;
}

} // namespace elf_text
