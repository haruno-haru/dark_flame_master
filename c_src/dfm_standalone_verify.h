#ifndef DFM_STANDALONE_VERIFY_H
#define DFM_STANDALONE_VERIFY_H

/*
 * Ensure POSIX.1-2008 declarations (pread, O_CLOEXEC, fstat) are visible when
 * standalone consumers compile under strict -std=c11 on Linux glibc.
 * Standalone Linux consumers that include system headers prior to this header
 * must define _POSIX_C_SOURCE >= 200809L (or _GNU_SOURCE).
 */
#if defined(__linux__) && !defined(_GNU_SOURCE) && \
    (!defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L) && \
    (!defined(_XOPEN_SOURCE) || _XOPEN_SOURCE < 500)
#ifdef _POSIX_C_SOURCE
#error "dfm_standalone_verify.h requires _POSIX_C_SOURCE >= 200809L (or _GNU_SOURCE)"
#elif defined(__GLIBC__)
#error "dfm_standalone_verify.h must be included before glibc headers or compiled with -D_POSIX_C_SOURCE=200809L"
#else
#define _POSIX_C_SOURCE 200809L
#endif
#endif

#include <errno.h>
#include <fcntl.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach-o/loader.h>
#elif defined(__linux__)
#include <elf.h>
#endif

/*
 * Strict dynamic dependency-allowlist verification for zero-Modular-runtime standalone
 * CPU libraries. Self-contained pure-C leaf (zero ERTS or global-state dependencies) so
 * standalone fuzzers and sanitizer harnesses can verify untrusted native binaries directly.
 * Returns 1 ONLY when `path` is a valid regular native shared library whose dynamic
 * dependencies are exclusively allowlisted OS C/math runtime libraries.
 */
static inline int pread_exact(int fd, void *buf, size_t len, off_t off) {
    unsigned char *dst = (unsigned char *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd, dst + done, len - done, off + (off_t)done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (r == 0) return 0;
        done += (size_t)r;
    }
    return 1;
}

static inline int has_prefix(const char *s, const char *prefix) {
    size_t plen = strlen(prefix);
    return strncmp(s, prefix, plen) == 0;
}

static inline int is_modular_runtime_basename(const char *bn) {
    if (!bn || bn[0] == '\0') return 0;
    static const char *const k_mod_prefixes[] = {
        "libKGENCompilerRTShared",
        "libKGENPassCLOptions",
        "libAsyncRTMojoBindings",
        "libAsyncRTRuntimeGlobals",
        "libMSupportGlobals",
        "libLLVMSupport",
        "libMDriverCompilation",
        "libMDriver",
        "libMGPRT",
        "libmax_profiler_shim",
        "libmax"
    };
    for (size_t i = 0; i < sizeof(k_mod_prefixes) / sizeof(k_mod_prefixes[0]); i++) {
        size_t plen = strlen(k_mod_prefixes[i]);
        if (strncmp(bn, k_mod_prefixes[i], plen) == 0 &&
            (bn[plen] == '.' || bn[plen] == '\0')) {
            return 1;
        }
    }
    return 0;
}

#if defined(__linux__)
#if defined(__GLIBC__)
static inline int is_strictly_versioned_so_dep(const char *dep, const char *stem) {
    if (!has_prefix(dep, stem)) return 0;
    size_t plen = strlen(stem);
    const char *p = dep + plen;
    if (*p != '.') return 0;
    p++;
    if (*p < '0' || *p > '9') return 0;
    while (*p != '\0') {
        if (*p < '0' || *p > '9') return 0;
        p++;
    }
    return 1;
}
#endif

static inline int is_versioned_so_dep(const char *dep, const char *stem) {
    if (!has_prefix(dep, stem)) return 0;
    size_t plen = strlen(stem);
    const char *p = dep + plen;
    if (*p == '\0') return 1;
    if (*p != '.') return 0;
    p++;
    if (*p < '0' || *p > '9') return 0;
    int prev_dot = 0;
    while (*p != '\0') {
        if (*p >= '0' && *p <= '9') {
            prev_dot = 0;
        } else if (*p == '.' && !prev_dot) {
            prev_dot = 1;
        } else {
            return 0;
        }
        p++;
    }
    return !prev_dot;
}

static inline int is_safe_prefixed_so_dep(const char *dep, const char *prefix) {
    if (!has_prefix(dep, prefix)) return 0;
    size_t plen = strlen(prefix);
    size_t len = strlen(dep);
    size_t suffix_len = 0;
    if (len > plen + 5 && strcmp(dep + len - 5, ".so.1") == 0) {
        suffix_len = 5;
    } else if (len > plen + 5 && strcmp(dep + len - 5, ".so.2") == 0) {
        suffix_len = 5;
    } else if (len > plen + 3 && strcmp(dep + len - 3, ".so") == 0) {
        suffix_len = 3;
    } else {
        return 0;
    }
    size_t mid_end = len - suffix_len;
    if (mid_end <= plen) return 0;
    char first = dep[plen];
    if (!((first >= 'a' && first <= 'z') || (first >= '0' && first <= '9'))) {
        return 0;
    }
    for (size_t i = plen + 1; i < mid_end; i++) {
        char c = dep[i];
        int ok_ch = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                    c == '_' || c == '-';
        if (!ok_ch) return 0;
    }
    return 1;
}
#endif

static inline int is_allowed_standalone_dep(const char *dep) {
    if (!dep || dep[0] == '\0') return 0;
#if defined(__APPLE__)
    if (strstr(dep, "..") != NULL) return 0;
    if (!has_prefix(dep, "/usr/lib/libSystem.")) return 0;
    if (strchr(dep + 9, '/') != NULL) return 0;
    return 1;
#elif defined(__linux__)
    if (strchr(dep, '/') != NULL || strstr(dep, "..") != NULL) return 0;
#if defined(__GLIBC__)
    return is_strictly_versioned_so_dep(dep, "libc.so") ||
           is_strictly_versioned_so_dep(dep, "libm.so") ||
           is_strictly_versioned_so_dep(dep, "libpthread.so") ||
           is_strictly_versioned_so_dep(dep, "libdl.so") ||
           is_strictly_versioned_so_dep(dep, "librt.so") ||
           is_strictly_versioned_so_dep(dep, "ld-linux.so") ||
           is_safe_prefixed_so_dep(dep, "ld-linux-") ||
           is_versioned_so_dep(dep, "libgcc_s.so") ||
           is_versioned_so_dep(dep, "libatomic.so");
#else
    return strcmp(dep, "libc.so") == 0 ||
           is_safe_prefixed_so_dep(dep, "libc.musl-") ||
           is_safe_prefixed_so_dep(dep, "ld-musl-") ||
           is_versioned_so_dep(dep, "libgcc_s.so") ||
           is_versioned_so_dep(dep, "libatomic.so");
#endif
#else
    (void)dep;
    return 0;
#endif
}

#if defined(__APPLE__)
static inline int verify_macho_cmds(const struct mach_header_64 *hdr, const unsigned char *cmds) {
    if (!hdr || !cmds) return 0;
    if (hdr->magic != MH_MAGIC_64 ||
        hdr->filetype != MH_DYLIB ||
        hdr->ncmds == 0 ||
        hdr->sizeofcmds == 0 ||
        hdr->sizeofcmds > 16u * 1024u * 1024u) {
        return 0;
    }
    size_t off = 0;
    for (uint32_t i = 0; i < hdr->ncmds; i++) {
        if (off + sizeof(struct load_command) > hdr->sizeofcmds) {
            return 0;
        }
        struct load_command lc;
        memcpy(&lc, cmds + off, sizeof(lc));
        if (lc.cmdsize < sizeof(struct load_command) ||
            (lc.cmdsize % 8u) != 0 ||
            lc.cmdsize > hdr->sizeofcmds - off) {
            return 0;
        }
        int is_dep_cmd =
            (lc.cmd == LC_LOAD_DYLIB ||
             lc.cmd == LC_LOAD_WEAK_DYLIB ||
             lc.cmd == LC_REEXPORT_DYLIB ||
             lc.cmd == LC_LAZY_LOAD_DYLIB
#ifdef LC_LOAD_UPWARD_DYLIB
             || lc.cmd == LC_LOAD_UPWARD_DYLIB
#endif
            );
        if (is_dep_cmd) {
            if (lc.cmdsize < sizeof(struct dylib_command)) {
                return 0;
            }
            struct dylib_command dc;
            memcpy(&dc, cmds + off, sizeof(dc));
            uint32_t noff = dc.dylib.name.offset;
            if (noff < sizeof(struct dylib_command) || noff >= lc.cmdsize) {
                return 0;
            }
            const char *name = (const char *)(cmds + off + noff);
            size_t max_len = lc.cmdsize - noff;
            if (memchr(name, '\0', max_len) == NULL || !is_allowed_standalone_dep(name)) {
                return 0;
            }
        } else if (lc.cmd == LC_LOAD_DYLINKER ||
                   lc.cmd == LC_SUB_FRAMEWORK ||
                   lc.cmd == LC_SUB_UMBRELLA ||
                   lc.cmd == LC_SUB_CLIENT ||
                   lc.cmd == LC_SUB_LIBRARY ||
                   lc.cmd == LC_RPATH ||
                   lc.cmd == LC_DYLD_ENVIRONMENT ||
                   lc.cmd == LC_LOADFVMLIB ||
                   lc.cmd == LC_PREBOUND_DYLIB) {
            return 0;
        }
        off += lc.cmdsize;
    }
    return off == hdr->sizeofcmds;
}
#elif defined(__linux__)
#ifndef DT_DEPAUDIT
#define DT_DEPAUDIT 0x6ffffefb
#endif
#ifndef DT_AUDIT
#define DT_AUDIT 0x6ffffefc
#endif
#ifndef EM_RISCV
#define EM_RISCV 243
#endif

static inline int elf64_validate_loads(const Elf64_Phdr *phdrs, uint16_t phnum, uint64_t fsize) {
    uint16_t load_count = 0;
    for (uint16_t i = 0; i < phnum; i++) {
        if (phdrs[i].p_type != PT_LOAD) continue;
        load_count++;
        uint64_t align = phdrs[i].p_align;
        if (align > 1u &&
            ((align & (align - 1u)) != 0u ||
             (phdrs[i].p_offset % align) != (phdrs[i].p_vaddr % align))) {
            return 0;
        }
        if (phdrs[i].p_filesz > phdrs[i].p_memsz ||
            phdrs[i].p_offset > fsize ||
            phdrs[i].p_filesz > fsize - phdrs[i].p_offset ||
            phdrs[i].p_vaddr > UINT64_MAX - phdrs[i].p_memsz) {
            return 0;
        }
        if (phdrs[i].p_memsz == 0) continue;
        uint64_t v0 = phdrs[i].p_vaddr;
        uint64_t e0 = v0 + phdrs[i].p_memsz;
        for (uint16_t j = (uint16_t)(i + 1); j < phnum; j++) {
            if (phdrs[j].p_type != PT_LOAD || phdrs[j].p_memsz == 0) continue;
            if (phdrs[j].p_vaddr > UINT64_MAX - phdrs[j].p_memsz) return 0;
            uint64_t v1 = phdrs[j].p_vaddr;
            uint64_t e1 = v1 + phdrs[j].p_memsz;
            if (v0 < e1 && v1 < e0) {
                return 0;
            }
        }
    }
    return load_count > 0;
}

static inline int elf64_vaddr_to_offset(
    const Elf64_Phdr *phdrs,
    uint16_t phnum,
    uint64_t fsize,
    uint64_t vaddr,
    uint64_t len,
    uint64_t *off_out
) {
    if (len == 0 || vaddr > UINT64_MAX - len) return 0;
    for (uint16_t i = 0; i < phnum; i++) {
        if (phdrs[i].p_type != PT_LOAD) continue;
        if (vaddr >= phdrs[i].p_vaddr &&
            vaddr - phdrs[i].p_vaddr <= phdrs[i].p_filesz &&
            len <= phdrs[i].p_filesz - (vaddr - phdrs[i].p_vaddr)) {
            uint64_t off_in_seg = vaddr - phdrs[i].p_vaddr;
            if (phdrs[i].p_offset <= fsize &&
                off_in_seg <= fsize - phdrs[i].p_offset &&
                len <= fsize - phdrs[i].p_offset - off_in_seg) {
                *off_out = phdrs[i].p_offset + off_in_seg;
                return 1;
            }
            return 0;
        }
    }
    return 0;
}
#endif

static inline int verify_binary_fd_is_standalone(int fd, uint64_t fsize) {
    int ok = 0;
#if defined(__APPLE__)
    if (fsize < sizeof(struct mach_header_64)) {
        return 0;
    }
    struct mach_header_64 hdr;
    if (!pread_exact(fd, &hdr, sizeof(hdr), 0) ||
        hdr.magic != MH_MAGIC_64 ||
        hdr.filetype != MH_DYLIB ||
        hdr.ncmds == 0 ||
        hdr.sizeofcmds == 0 ||
        hdr.sizeofcmds > 16u * 1024u * 1024u ||
        (uint64_t)hdr.sizeofcmds > fsize - sizeof(hdr)) {
        return 0;
    }
    unsigned char *cmds = (unsigned char *)malloc(hdr.sizeofcmds);
    if (!cmds || !pread_exact(fd, cmds, hdr.sizeofcmds, (off_t)sizeof(hdr))) {
        free(cmds);
        return 0;
    }
    ok = verify_macho_cmds(&hdr, cmds);
    free(cmds);
#elif defined(__linux__)
    if (fsize < sizeof(Elf64_Ehdr)) {
        return 0;
    }
    Elf64_Ehdr ehdr;
    if (!pread_exact(fd, &ehdr, sizeof(ehdr), 0) ||
        memcmp(ehdr.e_ident, ELFMAG, SELFMAG) != 0 ||
        ehdr.e_ident[EI_CLASS] != ELFCLASS64 ||
        ehdr.e_ident[EI_DATA] != ELFDATA2LSB ||
        ehdr.e_ident[EI_VERSION] != EV_CURRENT ||
        ehdr.e_version != EV_CURRENT ||
        ehdr.e_type != ET_DYN ||
        ehdr.e_ehsize != sizeof(Elf64_Ehdr) ||
        ehdr.e_phentsize != sizeof(Elf64_Phdr) ||
        ehdr.e_phnum == 0 || ehdr.e_phnum > 256) {
        return 0;
    }
#if defined(__x86_64__)
    if (ehdr.e_machine != EM_X86_64) {
        return 0;
    }
#elif defined(__aarch64__)
    if (ehdr.e_machine != EM_AARCH64) {
        return 0;
    }
#elif defined(__riscv) && defined(__riscv_xlen) && (__riscv_xlen == 64)
    if (ehdr.e_machine != EM_RISCV) {
        return 0;
    }
    if ((ehdr.e_flags & ~0x7u) != 0u) {
        return 0;
    }
#if defined(__riscv_float_abi_double)
    if ((ehdr.e_flags & 0x6u) != 0x4u) {
        return 0;
    }
#elif defined(__riscv_float_abi_single)
    if ((ehdr.e_flags & 0x6u) != 0x2u) {
        return 0;
    }
#elif defined(__riscv_float_abi_soft)
    if ((ehdr.e_flags & 0x6u) != 0x0u) {
        return 0;
    }
#else
#error "unsupported RISC-V float ABI (expected lp64, lp64f, or lp64d)"
#endif
#else
    return 0;
#endif
    uint64_t ph_bytes = (uint64_t)ehdr.e_phnum * sizeof(Elf64_Phdr);
    if (ehdr.e_phoff > fsize || ph_bytes > fsize - ehdr.e_phoff) {
        return 0;
    }
    Elf64_Phdr *phdrs = (Elf64_Phdr *)malloc((size_t)ph_bytes);
    if (!phdrs || !pread_exact(fd, phdrs, (size_t)ph_bytes, (off_t)ehdr.e_phoff)) {
        free(phdrs);
        return 0;
    }
    if (!elf64_validate_loads(phdrs, ehdr.e_phnum, fsize)) {
        free(phdrs);
        return 0;
    }
    int dyn_idx = -1;
    int dyn_count_ph = 0;
    for (uint16_t i = 0; i < ehdr.e_phnum; i++) {
        if (phdrs[i].p_type == PT_DYNAMIC) {
            dyn_idx = (int)i;
            dyn_count_ph++;
        }
    }
    if (dyn_count_ph != 1) {
        free(phdrs);
        return 0;
    }
    Elf64_Phdr dyn_ph = phdrs[dyn_idx];
    uint64_t dyn_resolved_off = 0;
    if (dyn_ph.p_filesz == 0 ||
        dyn_ph.p_filesz > 4u * 1024u * 1024u ||
        (dyn_ph.p_filesz % sizeof(Elf64_Dyn)) != 0 ||
        dyn_ph.p_memsz != dyn_ph.p_filesz ||
        !elf64_vaddr_to_offset(phdrs, ehdr.e_phnum, fsize, dyn_ph.p_vaddr, dyn_ph.p_filesz, &dyn_resolved_off) ||
        dyn_resolved_off != dyn_ph.p_offset) {
        free(phdrs);
        return 0;
    }
    Elf64_Dyn *dyns = (Elf64_Dyn *)malloc((size_t)dyn_ph.p_filesz);
    if (!dyns || !pread_exact(fd, dyns, (size_t)dyn_ph.p_filesz, (off_t)dyn_ph.p_offset)) {
        free(dyns);
        free(phdrs);
        return 0;
    }
    size_t ndyns = (size_t)(dyn_ph.p_filesz / sizeof(Elf64_Dyn));
    int saw_dt_null = 0, strtab_count = 0, strsz_count = 0, has_needed = 0, disallowed_tag = 0;
    uint64_t strtab_vaddr = 0, strsz = 0;
    for (size_t i = 0; i < ndyns; i++) {
        Elf64_Sxword tag = dyns[i].d_tag;
        if (tag == DT_NULL) {
            saw_dt_null = 1;
            break;
        }
        if (tag == DT_STRTAB) {
            strtab_count++;
            if (strtab_count > 1) {
                disallowed_tag = 1;
                break;
            }
            strtab_vaddr = (uint64_t)dyns[i].d_un.d_ptr;
        } else if (tag == DT_STRSZ) {
            strsz_count++;
            if (strsz_count > 1) {
                disallowed_tag = 1;
                break;
            }
            strsz = (uint64_t)dyns[i].d_un.d_val;
        } else if (tag == DT_NEEDED) {
            has_needed = 1;
        } else if (tag == DT_RPATH ||
                   tag == DT_RUNPATH ||
                   tag == (Elf64_Sxword)DT_AUDIT ||
                   tag == (Elf64_Sxword)DT_DEPAUDIT ||
                   tag == DT_AUXILIARY ||
                   tag == DT_FILTER) {
            disallowed_tag = 1;
            break;
        }
    }
    if (disallowed_tag || !saw_dt_null) {
        ok = 0;
    } else if (!has_needed) {
        ok = 1;
    } else if (strtab_count == 1 && strsz_count == 1 && strsz > 0 && strsz <= 16u * 1024u * 1024u) {
        uint64_t strtab_off = 0;
        if (elf64_vaddr_to_offset(phdrs, ehdr.e_phnum, fsize, strtab_vaddr, strsz, &strtab_off)) {
            char *strtab = (char *)malloc((size_t)strsz);
            if (strtab && pread_exact(fd, strtab, (size_t)strsz, (off_t)strtab_off)) {
                ok = 1;
                for (size_t i = 0; i < ndyns; i++) {
                    if (dyns[i].d_tag == DT_NULL) break;
                    if (dyns[i].d_tag == DT_NEEDED) {
                        uint64_t idx = (uint64_t)dyns[i].d_un.d_val;
                        if (idx >= strsz ||
                            memchr(strtab + idx, '\0', (size_t)(strsz - idx)) == NULL ||
                            !is_allowed_standalone_dep(strtab + idx)) {
                            ok = 0;
                            break;
                        }
                    }
                }
            }
            free(strtab);
        }
    }
    free(dyns);
    free(phdrs);
#else
    (void)fd;
    (void)fsize;
#endif
    return ok;
}

static inline int open_and_verify_standalone(const char *path, struct stat *st_out) {
    if (!path || path[0] == '\0') return -1;
#ifdef O_CLOEXEC
    int fd = open(path, O_RDONLY | O_CLOEXEC);
#else
    int fd = open(path, O_RDONLY);
#endif
    if (fd < 0) return -1;

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
        close(fd);
        return -1;
    }
    if (!verify_binary_fd_is_standalone(fd, (uint64_t)st.st_size)) {
        close(fd);
        return -1;
    }
    if (st_out) {
        *st_out = st;
    }
    return fd;
}

static inline int verify_binary_is_standalone(const char *path) {
    int fd = open_and_verify_standalone(path, NULL);
    if (fd < 0) return 0;
    close(fd);
    return 1;
}

#endif /* DFM_STANDALONE_VERIFY_H */
