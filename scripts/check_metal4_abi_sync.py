#!/usr/bin/env python3
"""Build-time zero-GPU Metal 4 ABI sync linter.

Verifies 100% 1-to-1 synchronization across:
  1. c_src/dfm_metal4_bridge.h (DFM_M4_* constants, DfmM4KernelId enum)
  2. c_src/metal4_validate/kernel_names.inc (kKernelNames[], M4*Params structs)
  3. c_src/metal4_validate/kernel_meta.inc (M4KernelFamily, dfm_m4_kernel_meta)
  4. lib/dark_flame_master/metal4_plan/abi.ex (@bridge_abi, @kernel_count,
     @base_kernel_count, @m41_kernel_base, @m41_kernel_end, @k_* + defmacros)
  5. Exact Metal 4.0 vs 4.1 ID range invariants (and shader TU partition when
     Makefile + c_src/metal4/*.metal are present)

Zero external dependencies (Python 3 stdlib only), zero GPU required, <0.2s.
"""

import argparse
import json
import os
import re
import sys
import time


WIRE_CONSTANT_MAP = (
    ("DFM_M4_BRIDGE_ABI", "bridge_abi"),
    ("DFM_M4_BASE_KERNEL_COUNT", "base_kernel_count"),
    ("DFM_M4_M41_KERNEL_BASE", "m41_kernel_base"),
    ("DFM_M4_M41_KERNEL_END", "m41_kernel_end"),
    ("DFM_M4_PLAN_MAGIC", "plan_magic"),
    ("DFM_M4_PLAN_ABI", "plan_abi"),
    ("DFM_M4_PLAN_FLAG_FLUSH", "plan_flag_flush"),
    ("DFM_M4_PLAN_FLAG_CONCURRENT", "plan_flag_concurrent"),
    ("DFM_M4_MAX_ARGS", "max_args"),
    ("DFM_M4_MAX_PARAMS", "max_params"),
    ("DFM_M4_MAX_CMDS", "max_cmds"),
    ("DFM_M4_SPACE_NULL", "space_null"),
    ("DFM_M4_SPACE_IN", "space_in"),
    ("DFM_M4_SPACE_OUT", "space_out"),
    ("DFM_M4_SPACE_SCRATCH", "space_scratch"),
    ("DFM_M4_ARG_READ", "arg_read"),
    ("DFM_M4_ARG_WRITE", "arg_write"),
    ("DFM_M4_CMD_FLAG_SKIP_IF_SAME_BUF", "flag_skip_if_same_buf"),
    ("DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL", "flag_null_alias_a_on_inpl"),
    ("DFM_M4_JIT_BASE", "jit_base"),
)

_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.S)
_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_DEFINE_INT_RE = re.compile(
    r"^\s*#define\s+(DFM_M4_[A-Z0-9_]+)\s+(0[xX][0-9A-Fa-f]+|\d+)[uUlL]*\b",
    re.M,
)
_DEFINE_M41_COUNT_RE = re.compile(
    r"^\s*#define\s+DFM_M4_M41_KERNEL_COUNT\s+\(\s*DFM_M4_M41_KERNEL_END\s*-\s*DFM_M4_M41_KERNEL_BASE\s*\)",
    re.M,
)
_ENUM_KERNEL_RE = re.compile(r"typedef\s+enum\s*\{(.*?)\}\s*DfmM4KernelId\s*;", re.S)
_ENUM_FAMILY_RE = re.compile(r"typedef\s+enum\s*\{(.*?)\}\s*M4KernelFamily\s*;", re.S)
_KNAMES_RE = re.compile(r"kKernelNames\s*\[\s*\]\s*=\s*\{(.*?)\}\s*;", re.S)
_PARAM_STRUCT_RE = re.compile(r"typedef\s+struct\s*\{.*?\}\s*(M4[A-Za-z0-9_]+Params)\s*;", re.S)
_META_FN_RE = re.compile(r"static\s+M4KernelMeta\s+dfm_m4_kernel_meta\s*\([^)]*\)\s*\{(.*)", re.S)
_EX_ATTR_RE = re.compile(r"^\s*@([a-z][a-z0-9_]*)\s+(0[xX][0-9A-Fa-f_]+|\d[\d_]*)\s*$", re.M)
_EX_DEFMACRO_RE = re.compile(r"\bdefmacro\s+([a-z][a-z0-9_]*)\s*,\s*do:\s*@([a-z][a-z0-9_]*)")


def strip_c_comments(text):
    text = _BLOCK_COMMENT_RE.sub(" ", text)
    return _LINE_COMMENT_RE.sub("", text)


def parse_int_literal(raw):
    clean = raw.replace("_", "")
    return int(clean, 16) if clean.lower().startswith("0x") else int(clean, 10)


def read_text(path, errors):
    if not os.path.isfile(path):
        errors.append(f"missing required file: {path}")
        return None
    with open(path, "r", encoding="utf-8") as fp:
        return fp.read()


def parse_bridge_header(src, errors):
    clean = strip_c_comments(src)
    defines = {}
    for m in _DEFINE_INT_RE.finditer(clean):
        name, raw = m.group(1), m.group(2)
        if name in defines:
            errors.append(f"dfm_metal4_bridge.h: duplicate #define {name}")
        defines[name] = parse_int_literal(raw)

    if not _DEFINE_M41_COUNT_RE.search(clean):
        errors.append(
            "dfm_metal4_bridge.h: DFM_M4_M41_KERNEL_COUNT must be defined as "
            "(DFM_M4_M41_KERNEL_END - DFM_M4_M41_KERNEL_BASE)"
        )

    em = _ENUM_KERNEL_RE.search(clean)
    if not em:
        errors.append("dfm_metal4_bridge.h: could not find DfmM4KernelId enum")
        return defines, [], None

    body = em.group(1)
    kernels = []
    seen_names = set()
    kernel_count = None
    for raw_item in body.split(","):
        item = raw_item.strip()
        if not item:
            continue
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(\d+)[uUlL]*$", item)
        if not m:
            errors.append(f"dfm_metal4_bridge.h: non-explicit or malformed DfmM4KernelId entry '{item}'")
            continue
        name, val = m.group(1), int(m.group(2))
        if name in seen_names:
            errors.append(f"dfm_metal4_bridge.h: duplicate DfmM4KernelId enumerator {name}")
            continue
        seen_names.add(name)
        if name == "DFM_M4_KERNEL_COUNT":
            kernel_count = val
        else:
            if not name.startswith("DFM_M4_K_"):
                errors.append(f"dfm_metal4_bridge.h: unexpected enumerator name {name} (expected DFM_M4_K_*)")
            kernels.append((name, val))

    if kernel_count is None:
        errors.append("dfm_metal4_bridge.h: missing DFM_M4_KERNEL_COUNT sentinel in DfmM4KernelId")

    return defines, kernels, kernel_count


def parse_kernel_names_inc(src, errors):
    clean = strip_c_comments(src)
    km = _KNAMES_RE.search(clean)
    if not km:
        errors.append("kernel_names.inc: could not find kKernelNames[] table")
        return [], set()

    names = re.findall(r'"([^"]+)"', km.group(1))
    param_structs = set(_PARAM_STRUCT_RE.findall(clean))
    if "DFM_M4_KERNEL_COUNT" not in clean or "_Static_assert" not in clean:
        errors.append("kernel_names.inc: missing _Static_assert on kKernelNames length")
    return names, param_structs


def extract_brace_block(text, start_pos):
    depth = 1
    pos = start_pos
    n = len(text)
    while pos < n and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    return text[start_pos : pos - 1] if depth == 0 else text[start_pos:]


def parse_kernel_meta_inc(src, c_name_to_id, c_count, param_structs, errors):
    clean = strip_c_comments(src)

    # 1. Parse M4KernelFamily enum.
    fm = _ENUM_FAMILY_RE.search(clean)
    families = []
    if not fm:
        errors.append("kernel_meta.inc: could not find M4KernelFamily enum")
    else:
        seen_fam = set()
        for raw_item in fm.group(1).split(","):
            item = raw_item.strip()
            if not item:
                continue
            m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\s*=\s*(\d+))?$", item)
            if not m:
                errors.append(f"kernel_meta.inc: malformed M4KernelFamily entry '{item}'")
                continue
            fname = m.group(1)
            if fname in seen_fam:
                errors.append(f"kernel_meta.inc: duplicate M4KernelFamily enumerator {fname}")
                continue
            seen_fam.add(fname)
            families.append((fname, m.group(2)))
        if not families or families[0][0] != "M4_FAM_UNKNOWN" or families[0][1] != "0":
            errors.append("kernel_meta.inc: M4KernelFamily must start with M4_FAM_UNKNOWN = 0")
        if not families or families[-1][0] != "M4_FAM_COUNT":
            errors.append("kernel_meta.inc: M4KernelFamily must end with M4_FAM_COUNT sentinel")

    valid_families = {f for f, _ in families if f not in ("M4_FAM_UNKNOWN", "M4_FAM_COUNT")}

    # 2. Parse dfm_m4_kernel_meta(uint16_t kid) body.
    fn_m = _META_FN_RE.search(clean)
    if not fn_m:
        errors.append("kernel_meta.inc: could not find dfm_m4_kernel_meta()")
        return {"families": len(valid_families), "covered_ids": 0}

    fn_body = extract_brace_block(clean, fn_m.start(1))
    sw_m = re.search(r"\bswitch\s*\(\s*kid\s*\)\s*\{", fn_body)
    if not sw_m:
        errors.append("kernel_meta.inc: dfm_m4_kernel_meta() missing switch (kid)")
        return {"families": len(valid_families), "covered_ids": 0}

    prefix_body = fn_body[: sw_m.start()]
    switch_body = extract_brace_block(fn_body, sw_m.end())

    covered = {}
    prev_hi = -1
    depth = 0
    pos = 0
    plen = len(prefix_body)
    while pos < plen:
        ch = prefix_body[pos]
        if ch == "{":
            depth += 1
            pos += 1
            continue
        if ch == "}":
            depth = max(0, depth - 1)
            pos += 1
            continue
        if depth == 0:
            gm = re.match(r"if\s*\(\s*kid\s*<=\s*(\d+)[uUlL]*\s*\)", prefix_body[pos:])
            if gm:
                hi = int(gm.group(1))
                if hi <= prev_hi:
                    errors.append(
                        f"kernel_meta.inc: non-monotonic prefix range guard kid <= {hi}u after {prev_hi}u"
                    )
                else:
                    for kid in range(prev_hi + 1, hi + 1):
                        covered[kid] = f"prefix(kid <= {hi}u)"
                    prev_hi = hi
                pos += gm.end()
                continue
        pos += 1

    case_seen = set()
    for m in re.finditer(r"\bcase\s+([A-Za-z_][A-Za-z0-9_]*)\s*:", switch_body):
        label = m.group(1)
        if label in case_seen:
            errors.append(f"kernel_meta.inc: duplicate switch case {label}")
            continue
        case_seen.add(label)
        if label not in c_name_to_id:
            errors.append(f"kernel_meta.inc: switch case {label} is not in DfmM4KernelId")
            continue
        kid = c_name_to_id[label]
        if kid in covered:
            errors.append(
                f"kernel_meta.inc: switch case {label} (id={kid}) overlaps {covered[kid]}"
            )
            continue
        covered[kid] = label

    if c_count is not None:
        expected_ids = set(range(c_count))
        missing = sorted(expected_ids - set(covered.keys()))
        extra = sorted(set(covered.keys()) - expected_ids)
        if missing:
            sample = ", ".join(str(x) for x in missing[:10])
            suffix = f" (+{len(missing) - 10} more)" if len(missing) > 10 else ""
            errors.append(f"kernel_meta.inc: uncovered kernel IDs in dfm_m4_kernel_meta: {sample}{suffix}")
        if extra:
            errors.append(f"kernel_meta.inc: out-of-range kernel IDs in dfm_m4_kernel_meta: {extra[:10]}")

    # 3. Validate family assignments and sizeof(M4*Params) references.
    used_families = set()
    for m in re.finditer(r"\bm\.family\s*=\s*([^;]+);", fn_body):
        expr = m.group(1)
        fams_in_expr = re.findall(r"\b(M4_FAM_[A-Z0-9_]+)\b", expr)
        if not fams_in_expr:
            errors.append(f"kernel_meta.inc: m.family assignment without M4_FAM_* constant: '{expr.strip()}'")
        for fam in fams_in_expr:
            if fam not in valid_families:
                errors.append(f"kernel_meta.inc: invalid m.family assignment '{fam}'")
            else:
                used_families.add(fam)

    unused_fams = sorted(valid_families - used_families)
    if unused_fams:
        errors.append(f"kernel_meta.inc: unused M4KernelFamily enumerator(s): {', '.join(unused_fams)}")

    for m in re.finditer(r"\bm\.params_len\s*=\s*sizeof\(\s*([A-Za-z0-9_]+)\s*\)", fn_body):
        sname = m.group(1)
        if param_structs and sname not in param_structs:
            errors.append(f"kernel_meta.inc: sizeof({sname}) not defined in kernel_names.inc")

    return {"families": len(valid_families), "covered_ids": len(covered)}


def parse_elixir_abi(src, errors):
    attrs = {}
    for m in _EX_ATTR_RE.finditer(src):
        name = m.group(1)
        val = parse_int_literal(m.group(2))
        if name in attrs:
            errors.append(f"abi.ex: duplicate module attribute @{name}")
        attrs[name] = val

    macros = {}
    for m in _EX_DEFMACRO_RE.finditer(src):
        mname, target = m.group(1), m.group(2)
        if mname in macros:
            errors.append(f"abi.ex: duplicate defmacro {mname}")
        macros[mname] = target
        if mname != target:
            errors.append(f"abi.ex: defmacro {mname} returns mismatched attribute @{target}")

    return attrs, macros


def expand_metal_kernel_names(src):
    clean = strip_c_comments(src)
    without_macros = re.sub(r"^\s*#define\s+[^\n]*(?:\\\n[^\n]*)*", "", clean, flags=re.M)
    direct = re.findall(r"\b(?:kernel|vertex|fragment)\s+\S+\s+([A-Za-z_]\w*)\s*\(", without_macros)

    macro_defs = {}
    for m in re.finditer(r"#define\s+(DEFINE_[A-Z0-9_]+)\(([^)]*)\)((?:[^\n]*\\\n)*[^\n]*)", clean):
        mname = m.group(1)
        params = [p.strip() for p in m.group(2).split(",")]
        templates = re.findall(r"\b(?:kernel|vertex|fragment)\s+\S+\s+([A-Za-z0-9_#]+)\s*\(", m.group(3))
        macro_defs[mname] = (params, templates)

    expanded = []
    for m in re.finditer(r"^\s*(DEFINE_[A-Z0-9_]+)\(([^)]*)\)", clean, re.M):
        mname = m.group(1)
        if mname not in macro_defs:
            continue
        params, templates = macro_defs[mname]
        args = [a.strip() for a in m.group(2).split(",")]
        env = dict(zip(params, args))
        for tmpl in templates:
            expanded.append("".join(env.get(tok, tok) for tok in tmpl.split("##")))

    return direct + expanded


def check_shader_partition(repo_root, k_names, m41_base, m41_end, base_count, errors):
    mk_path = os.path.join(repo_root, "Makefile")
    m4_dir = os.path.join(repo_root, "c_src/metal4")
    if not (os.path.isfile(mk_path) and os.path.isdir(m4_dir)):
        return None

    with open(mk_path, "r", encoding="utf-8") as fp:
        mk = fp.read()

    m4_m = re.search(r"^M4_METAL_SRCS\s*=\s*\$\(addprefix\s+\$\(M4_METAL_DIR\)/,([^)]+)\)", mk, re.M)
    m41_m = re.search(r"^M41_METAL_SRCS\s*=\s*\$\(addprefix\s+\$\(M4_METAL_DIR\)/,([^)]+)\)", mk, re.M)
    if not (m4_m and m41_m):
        errors.append("Makefile: could not parse M4_METAL_SRCS / M41_METAL_SRCS")
        return None

    m4_srcs = m4_m.group(1).split()
    m41_srcs = m41_m.group(1).split()
    name_to_id = {name: idx for idx, name in enumerate(k_names)}

    def collect(files, label):
        found = []
        for f in files:
            p = os.path.join(m4_dir, f)
            if not os.path.isfile(p):
                errors.append(f"Makefile {label}: missing shader file c_src/metal4/{f}")
                continue
            with open(p, "r", encoding="utf-8") as fp:
                found.extend((f, kn) for kn in expand_metal_kernel_names(fp.read()))
        return found

    m4_found = collect(m4_srcs, "M4_METAL_SRCS")
    m41_found = collect(m41_srcs, "M41_METAL_SRCS")

    m4_set = set()
    for fname, kn in m4_found:
        if kn in m4_set:
            errors.append(f"c_src/metal4/{fname}: duplicate Metal 4.0 kernel entry '{kn}'")
        m4_set.add(kn)
        kid = name_to_id.get(kn)
        if kid is None:
            errors.append(f"c_src/metal4/{fname}: kernel '{kn}' not found in kKernelNames[]")
        elif m41_base is not None and m41_end is not None and m41_base <= kid < m41_end:
            errors.append(
                f"c_src/metal4/{fname}: Metal 4.0 kernel '{kn}' has ID {kid} inside Metal 4.1 range [{m41_base}, {m41_end})"
            )

    m41_set = set()
    for fname, kn in m41_found:
        if kn in m41_set:
            errors.append(f"c_src/metal4/{fname}: duplicate Metal 4.1 kernel entry '{kn}'")
        if kn in m4_set:
            errors.append(f"c_src/metal4/{fname}: kernel '{kn}' defined in both Metal 4.0 and Metal 4.1 shaders")
        m41_set.add(kn)
        kid = name_to_id.get(kn)
        if kid is None:
            errors.append(f"c_src/metal4/{fname}: Metal 4.1 kernel '{kn}' not found in kKernelNames[]")
        elif m41_base is not None and m41_end is not None and not (m41_base <= kid < m41_end):
            errors.append(
                f"c_src/metal4/{fname}: Metal 4.1 kernel '{kn}' has ID {kid} outside [{m41_base}, {m41_end})"
            )

    if base_count is not None and len(m4_set) != base_count:
        errors.append(
            f"Metal 4.0 shader kernel count ({len(m4_set)}) != DFM_M4_BASE_KERNEL_COUNT ({base_count})"
        )
    if m41_base is not None and m41_end is not None and len(m41_set) != (m41_end - m41_base):
        errors.append(
            f"Metal 4.1 shader kernel count ({len(m41_set)}) != DFM_M4_M41_KERNEL_COUNT ({m41_end - m41_base})"
        )

    missing_in_shaders = sorted(set(k_names) - (m4_set | m41_set))
    if missing_in_shaders:
        errors.append(
            f"kKernelNames[] entries missing from c_src/metal4/*.metal: {', '.join(missing_in_shaders[:10])}"
        )

    return {"m40_kernels": len(m4_set), "m41_kernels": len(m41_set)}


def check_repo(repo_root, skip_shaders=False):
    t0 = time.monotonic()
    errors = []

    h_src = read_text(os.path.join(repo_root, "c_src/dfm_metal4_bridge.h"), errors)
    names_src = read_text(os.path.join(repo_root, "c_src/metal4_validate/kernel_names.inc"), errors)
    meta_src = read_text(os.path.join(repo_root, "c_src/metal4_validate/kernel_meta.inc"), errors)
    abi_src = read_text(os.path.join(repo_root, "lib/dark_flame_master/metal4_plan/abi.ex"), errors)

    if any(x is None for x in (h_src, names_src, meta_src, abi_src)):
        return {
            "status": "failed",
            "elapsed_sec": round(time.monotonic() - t0, 4),
            "errors": errors,
        }

    c_defs, c_kernels, c_count = parse_bridge_header(h_src, errors)
    k_names, param_structs = parse_kernel_names_inc(names_src, errors)
    ex_attrs, ex_macros = parse_elixir_abi(abi_src, errors)

    # 1. Verify DfmM4KernelId contiguous IDs [0 .. DFM_M4_KERNEL_COUNT - 1], no gaps or duplicates.
    c_name_to_id = {}
    c_id_to_name = {}
    for idx, (cname, cid) in enumerate(c_kernels):
        if cid in c_id_to_name:
            errors.append(
                f"dfm_metal4_bridge.h: duplicate kernel ID {cid} for {cname} and {c_id_to_name[cid]}"
            )
        else:
            c_id_to_name[cid] = cname
        c_name_to_id[cname] = cid
        if cid != idx:
            errors.append(
                f"dfm_metal4_bridge.h: non-contiguous kernel ID at index {idx}: {cname} = {cid}"
            )

    if c_count is not None:
        if c_count <= 0:
            errors.append(f"dfm_metal4_bridge.h: DFM_M4_KERNEL_COUNT must be > 0, got {c_count}")
        if len(c_kernels) != c_count:
            errors.append(
                f"dfm_metal4_bridge.h: DfmM4KernelId entry count ({len(c_kernels)}) != DFM_M4_KERNEL_COUNT ({c_count})"
            )
        expected_set = set(range(c_count))
        gaps = sorted(expected_set - set(c_id_to_name.keys()))
        if gaps:
            errors.append(f"dfm_metal4_bridge.h: gap(s) in kernel IDs: {gaps[:10]}")

    # 2. Verify Metal 4.0 vs 4.1 range invariants.
    base_count = c_defs.get("DFM_M4_BASE_KERNEL_COUNT")
    m41_base = c_defs.get("DFM_M4_M41_KERNEL_BASE")
    m41_end = c_defs.get("DFM_M4_M41_KERNEL_END")
    for req in ("DFM_M4_BRIDGE_ABI", "DFM_M4_BASE_KERNEL_COUNT", "DFM_M4_M41_KERNEL_BASE", "DFM_M4_M41_KERNEL_END"):
        if req not in c_defs:
            errors.append(f"dfm_metal4_bridge.h: missing #define {req}")

    if None not in (base_count, m41_base, m41_end, c_count):
        if not (0 <= m41_base < m41_end <= c_count):
            errors.append(
                f"dfm_metal4_bridge.h: invalid Metal 4.1 range [{m41_base}, {m41_end}) for kernel_count={c_count}"
            )
        m41_count = m41_end - m41_base
        if base_count + m41_count != c_count:
            errors.append(
                f"dfm_metal4_bridge.h: DFM_M4_BASE_KERNEL_COUNT ({base_count}) + "
                f"DFM_M4_M41_KERNEL_COUNT ({m41_count}) != DFM_M4_KERNEL_COUNT ({c_count})"
            )

    # 3. Verify kKernelNames[] 1-to-1 sync with DfmM4KernelId.
    if c_count is not None and len(k_names) != c_count:
        errors.append(
            f"kernel_names.inc: kKernelNames[] length ({len(k_names)}) != DFM_M4_KERNEL_COUNT ({c_count})"
        )
    seen_knames = {}
    for idx, kn in enumerate(k_names):
        if kn in seen_knames:
            errors.append(f"kernel_names.inc: duplicate kernel name '{kn}' at indices {seen_knames[kn]} and {idx}")
        else:
            seen_knames[kn] = idx
    for cname, cid in c_kernels:
        expected_msl = "dfm_m4_" + cname[len("DFM_M4_K_") :].lower()
        if 0 <= cid < len(k_names):
            actual_msl = k_names[cid]
            if actual_msl != expected_msl:
                errors.append(
                    f"kernel_names.inc: kKernelNames[{cid}] mismatch for {cname}: "
                    f"expected '{expected_msl}', got '{actual_msl}'"
                )

    # 4. Verify abi.ex constants, @k_* attributes, and defmacros.
    for c_macro, ex_attr in WIRE_CONSTANT_MAP:
        if c_macro not in c_defs:
            errors.append(f"dfm_metal4_bridge.h: missing #define {c_macro}")
            continue
        if ex_attr not in ex_attrs:
            errors.append(f"abi.ex: missing @{ex_attr} matching {c_macro}")
            continue
        if ex_attrs[ex_attr] != c_defs[c_macro]:
            errors.append(
                f"ABI constant drift: {c_macro}={c_defs[c_macro]} vs abi.ex @{ex_attr}={ex_attrs[ex_attr]}"
            )
        if ex_macros.get(ex_attr) != ex_attr:
            errors.append(f"abi.ex: missing or mismatched defmacro {ex_attr}, do: @{ex_attr}")

    if "kernel_count" not in ex_attrs:
        errors.append("abi.ex: missing @kernel_count")
    elif c_count is not None and ex_attrs["kernel_count"] != c_count:
        errors.append(
            f"ABI constant drift: DFM_M4_KERNEL_COUNT={c_count} vs abi.ex @kernel_count={ex_attrs['kernel_count']}"
        )
    if ex_macros.get("kernel_count") != "kernel_count":
        errors.append("abi.ex: missing or mismatched defmacro kernel_count, do: @kernel_count")

    if "DFM_M4_ARG_READ" in c_defs and "DFM_M4_ARG_WRITE" in c_defs:
        expected_rw = c_defs["DFM_M4_ARG_READ"] | c_defs["DFM_M4_ARG_WRITE"]
        if ex_attrs.get("arg_rw") != expected_rw:
            errors.append(f"abi.ex: @arg_rw={ex_attrs.get('arg_rw')} != DFM_M4_ARG_READ | DFM_M4_ARG_WRITE ({expected_rw})")

    ex_k_attrs = {k: v for k, v in ex_attrs.items() if k.startswith("k_")}
    ex_k_macros = {k: v for k, v in ex_macros.items() if k.startswith("k_")}

    if c_count is not None and len(ex_k_attrs) != c_count:
        errors.append(f"abi.ex: @k_* count ({len(ex_k_attrs)}) != DFM_M4_KERNEL_COUNT ({c_count})")

    ex_id_to_attr = {}
    for attr, val in sorted(ex_k_attrs.items(), key=lambda kv: (kv[1], kv[0])):
        if val in ex_id_to_attr:
            errors.append(f"abi.ex: duplicate kernel ID {val} for @{attr} and @{ex_id_to_attr[val]}")
        else:
            ex_id_to_attr[val] = attr
        if ex_k_macros.get(attr) != attr:
            errors.append(f"abi.ex: missing defmacro {attr}, do: @{attr}")

    orphan_macros = sorted(set(ex_k_macros.keys()) - set(ex_k_attrs.keys()))
    if orphan_macros:
        errors.append(f"abi.ex: defmacro k_* without @k_* attribute: {', '.join(orphan_macros[:10])}")

    expected_ex_attrs = {}
    for cname, cid in c_kernels:
        ex_name = "k_" + cname[len("DFM_M4_K_") :].lower()
        expected_ex_attrs[ex_name] = cid
        if ex_name not in ex_k_attrs:
            errors.append(f"abi.ex: missing @{ex_name} (id={cid}) for {cname}")
        elif ex_k_attrs[ex_name] != cid:
            errors.append(
                f"abi.ex: @{ex_name}={ex_k_attrs[ex_name]} disagrees with {cname}={cid}"
            )

    extra_ex = sorted(set(ex_k_attrs.keys()) - set(expected_ex_attrs.keys()))
    if extra_ex:
        errors.append(f"abi.ex: unexpected @k_* attribute(s) not in DfmM4KernelId: {', '.join(extra_ex[:10])}")

    # 5. Verify kernel_meta.inc coverage and family/params invariants.
    meta_stats = parse_kernel_meta_inc(meta_src, c_name_to_id, c_count, param_structs, errors)

    # 6. Verify Metal 4.0 vs 4.1 shader TU partition when shaders are present.
    shader_stats = None
    if not skip_shaders:
        shader_stats = check_shader_partition(repo_root, k_names, m41_base, m41_end, base_count, errors)

    elapsed = round(time.monotonic() - t0, 4)
    return {
        "status": "failed" if errors else "passed",
        "elapsed_sec": elapsed,
        "bridge_abi": c_defs.get("DFM_M4_BRIDGE_ABI"),
        "kernel_count": c_count,
        "base_kernel_count": base_count,
        "m41_kernel_base": m41_base,
        "m41_kernel_end": m41_end,
        "kkernel_names": len(k_names),
        "elixir_k_attrs": len(ex_k_attrs),
        "meta_covered_ids": meta_stats["covered_ids"],
        "meta_families": meta_stats["families"],
        "shader_partition": shader_stats,
        "errors": errors,
    }


def main():
    parser = argparse.ArgumentParser(description="Build-time zero-GPU Metal 4 ABI sync linter.")
    parser.add_argument(
        "--repo-root",
        default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        help="Repository root path.",
    )
    parser.add_argument("--skip-shaders", action="store_true", help="Skip c_src/metal4/*.metal partition check.")
    parser.add_argument("--json", action="store_true", help="Emit JSON report to stdout.")
    parser.add_argument("--verbose", action="store_true", help="Print detailed sync summary.")
    args = parser.parse_args()

    report = check_repo(args.repo_root, skip_shaders=args.skip_shaders)

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        if args.verbose and report.get("kernel_count") is not None:
            sp = report.get("shader_partition")
            sp_str = f" | shaders=({sp['m40_kernels']} M4.0 + {sp['m41_kernels']} M4.1)" if sp else ""
            print(
                f"  bridge_abi={report['bridge_abi']} | kernels={report['kernel_count']} "
                f"(base={report['base_kernel_count']}, m41=[{report['m41_kernel_base']}..{report['m41_kernel_end']})) | "
                f"names={report['kkernel_names']} | abi.ex={report['elixir_k_attrs']} | "
                f"meta={report['meta_covered_ids']} ({report['meta_families']} families){sp_str}"
            )
        if report["errors"]:
            for err in report["errors"]:
                print(f"ERROR: {err}", file=sys.stderr)
            print(
                f"FAIL: Metal 4 ABI sync lint found {len(report['errors'])} violation(s) "
                f"in {report['elapsed_sec']:.3f}s",
                file=sys.stderr,
            )
        else:
            print(
                f"PASS: Metal 4 ABI sync lint verified {report['kernel_count']} kernels "
                f"(ABI {report['bridge_abi']}, {report['meta_families']} families) "
                f"in {report['elapsed_sec']:.3f}s"
            )

    return 1 if report["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
