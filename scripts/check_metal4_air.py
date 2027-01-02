#!/usr/bin/env python3
"""Build-time zero-GPU Metal 4.0/4.1 LLVM AIR static linter.

Compiles all c_src/metal4/*.metal shaders to LLVM AIR text (-S -emit-llvm) in
parallel on CPU using the exact flags from Makefile and enforces:
  1. Zero accidental Clang -O2 outlined non-kernel helper functions (and zero
     outlined functions taking cooperative_tensor / matmul2d parameters).
  2. Bounded, allowlisted dynamic-indexed / escaping private-stack array
     allocas (rejecting new stack-spill regressions).
  3. Bounded, allowlisted integer sdiv/udiv/srem/urem operations inside loops.

Zero external dependencies (Python 3 stdlib only). Skips gracefully on
non-macOS hosts or Xcode installations without a Metal 4.0 toolchain.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import platform
import re
import shlex
import subprocess
import sys
import tempfile
import time


# Explicit __attribute__((noinline)) cold-path / mutually-exclusive dispatch
# helpers allowed to stay out-of-line in LLVM AIR.
ALLOWED_NOINLINE_PATTERNS = {
    "qmm_nax.metal": (
        "dfm_qmm_w4_k64_f32_fallback_sg",
    ),
    "moe.metal": (
        "dfm_moe_w4_full_f32_fallback_16",
        "dfm_moe_expert_unaligned_x",
        "dfm_moe_expert_glu_unaligned_x",
    ),
    "gemm.metal": (
        "dfm_bf16_gemm_f32_half_a",
        "dfm_bf16_gemm_f32_float_a",
    ),
}

# Bounded dynamic-indexed / call-escaping private-stack array allocas per file.
# Any new array type or count increase fails the lint.
ALLOWED_DYNAMIC_ARRAY_ALLOCAS = {
    "elementwise.metal": {},
    "flash_decode.metal": {
        "[4 x <4 x float>]": 4,
        "[4 x float]": 5,
        "[8 x float]": 10,
    },
    "flash_prefill.metal": {
        "[8 x float]": 36,
        "[8 x bfloat]": 8,
        "[8 x half]": 8,
        "[16 x float]": 12,
    },
    "gemm.metal": {},
    "indexing_reduce.metal": {
        "[8 x float]": 6,
        "[8 x i32]": 1,
    },
    "lm_head_shortlist.metal": {},
    "matmul2d_v2.metal": {},
    "moe.metal": {
        "[2 x <4 x float>]": 8,
        "[2 x bfloat addrspace(1)*]": 2,
        "[2 x half addrspace(1)*]": 2,
        "[2 x i32]": 5,
        "[2 x i8]": 4,
        "[3 x <4 x float>]": 8,
        "[3 x bfloat addrspace(1)*]": 2,
        "[3 x half addrspace(1)*]": 2,
        "[3 x i32]": 4,
        "[3 x i8]": 4,
        "[5 x i32]": 2,
    },
    "mxfp4.metal": {
        "[8 x float]": 6,
    },
    "norm_rope.metal": {
        "[4 x <4 x float>]": 12,
        "[4 x float]": 18,
        "[8 x float]": 18,
    },
    "qmm_gemv.metal": {
        "[8 x float]": 24,
    },
    "qmm_nax.metal": {
        "[2 x float]": 8,
        "[2 x i32]": 4,
        "[4 x float]": 36,
        "[4 x i32]": 10,
        "[8 x float]": 36,
    },
    "recurrent.metal": {
        "[4 x float]": 3,
        "[8 x <4 x float>]": 6,
        "[8 x float]": 24,
        "[16 x bfloat]": 1,
        "[16 x float]": 16,
        "[16 x half]": 1,
    },
}

# Known unavoidable runtime-divisor integer div/rem ops inside loops per file.
# Keyed by function name (or substring for mangled noinline helpers) -> max ops.
ALLOWED_LOOP_DIVS = {
    "elementwise.metal": {},
    "flash_decode.metal": {},
    "flash_prefill.metal": {},
    "gemm.metal": {},
    "indexing_reduce.metal": {
        "dfm_m4_slice_nd": 2,
        "dfm_m4_put_slice_nd": 2,
        "dfm_m4_topk_select_large_f32": 1,
    },
    "lm_head_shortlist.metal": {},
    "matmul2d_v2.metal": {
        "dfm_m4_gemm_fp8_e4m3_nt_persist": 7,
    },
    "moe.metal": {
        "dfm_m4_moe_route_plan": 2,
        "dfm_m4_gather_qmm_w4g64_expert_glu_bf16": 2,
        "dfm_m4_gather_qmm_w4g64_expert_glu_f16": 2,
        "dfm_moe_expert_glu_unaligned_x": 2,
    },
    "mxfp4.metal": {},
    "norm_rope.metal": {},
    "qmm_gemv.metal": {},
    "qmm_nax.metal": {},
    "recurrent.metal": {},
}


_APPLE_STDLIB_PREFIXES = (
    "_ZN5metal",
    "_ZNK5metal",
    "_ZN3mpp",
    "_ZNK3mpp",
    "_ZZN5metal",
    "_ZZNK5metal",
    "_ZZN3mpp",
    "_ZZNK3mpp",
)

_DEFINE_RE = re.compile(
    r'^define\s+([^\n{]+?)\s+@([A-Za-z0-9_.$"]+)\s*\(([^)]*)\)([^{]*)\{',
    re.M,
)
_ATTR_GROUP_RE = re.compile(r'^attributes\s+#(\d+)\s*=\s*\{([^}]*)\}', re.M)
_CALL_RE = re.compile(r'\bcall\b[^@\n]*@([A-Za-z0-9_.$"]+)\s*\(')
_ARRAY_ALLOCA_RE = re.compile(r'^\s*(%[^\s=]+)\s*=\s*alloca\s+(\[[^\n]+)$', re.M)
_LABEL_RE = re.compile(r'^([A-Za-z0-9_.$"-]+):\s*(?:;.*)?$')
_BRANCH_RE = re.compile(r'^\s*(?:br|switch)\b')
_LABEL_REF_RE = re.compile(r'label\s+(%[A-Za-z0-9_.$"-]+)')
_DIV_REM_RE = re.compile(r'^\s*%[^\s=]+\s*=\s*(sdiv|udiv|srem|urem)\s+', re.M)


def is_apple_stdlib_symbol(name):
    return ".MTL_SIZEAS" in name or name.startswith(_APPLE_STDLIB_PREFIXES)


def find_loop_blocks(body):
    blocks = []
    cur_label = "%entry"
    cur_lines = []
    for ln in body.splitlines():
        m = _LABEL_RE.match(ln)
        if m:
            blocks.append((cur_label, cur_lines))
            cur_label = "%" + m.group(1).strip('"')
            cur_lines = []
        else:
            cur_lines.append(ln)
    blocks.append((cur_label, cur_lines))

    succs = {lbl: set() for lbl, _ in blocks}
    for lbl, blines in blocks:
        for ln in blines:
            if _BRANCH_RE.match(ln):
                for tm in _LABEL_REF_RE.finditer(ln):
                    tgt = "%" + tm.group(1)[1:].strip('"')
                    if tgt in succs:
                        succs[lbl].add(tgt)

    # Iterative Tarjan SCC to avoid Python recursion limits on huge kernels.
    index = 0
    indices = {}
    lowlink = {}
    stack = []
    on_stack = set()
    loop_blocks = set()

    for start_lbl, _ in blocks:
        if start_lbl in indices:
            continue
        call_stack = [(start_lbl, iter(succs[start_lbl]))]
        indices[start_lbl] = lowlink[start_lbl] = index
        index += 1
        stack.append(start_lbl)
        on_stack.add(start_lbl)

        while call_stack:
            v, it = call_stack[-1]
            try:
                w = next(it)
                if w not in indices:
                    indices[w] = lowlink[w] = index
                    index += 1
                    stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, iter(succs[w])))
                elif w in on_stack:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            except StopIteration:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == indices[v]:
                    comp = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    if len(comp) > 1 or (len(comp) == 1 and v in succs[v]):
                        loop_blocks.update(comp)

    return blocks, loop_blocks


def parse_kernel_names(ir_text):
    kernel_names = set()
    ak = re.search(r'!air\.kernel\s*=\s*!\{([^}]*)\}', ir_text)
    if not ak:
        return kernel_names
    for md_id in re.findall(r'!(\d+)', ak.group(1)):
        mm = re.search(rf'!{md_id}\s*=\s*!\{{[^@]*@([A-Za-z0-9_.$"]+)', ir_text)
        if mm:
            kernel_names.add(mm.group(1))
    return kernel_names


def match_allowed_loop_div(fn_name, allowed_map):
    if fn_name in allowed_map:
        return allowed_map[fn_name]
    for pat, limit in allowed_map.items():
        if pat in fn_name:
            return limit
    return 0


def analyze_air_text(
    ir_text,
    filename,
    allowed_noinline=None,
    allowed_dyn_allocas=None,
    allowed_loop_divs=None,
):
    if allowed_noinline is None:
        allowed_noinline = ALLOWED_NOINLINE_PATTERNS.get(filename, ())
    if allowed_dyn_allocas is None:
        allowed_dyn_allocas = ALLOWED_DYNAMIC_ARRAY_ALLOCAS.get(filename, {})
    if allowed_loop_divs is None:
        allowed_loop_divs = ALLOWED_LOOP_DIVS.get(filename, {})

    attr_groups = {m.group(1): m.group(2) for m in _ATTR_GROUP_RE.finditer(ir_text)}
    kernel_names = parse_kernel_names(ir_text)

    defs = list(_DEFINE_RE.finditer(ir_text))
    func_bodies = {}
    func_meta = {}
    user_non_kernels = []

    for idx, m in enumerate(defs):
        ret_hdr = m.group(1).strip()
        name = m.group(2)
        params = m.group(3)
        tail = m.group(4)
        body = ir_text[m.end():defs[idx + 1].start() if idx + 1 < len(defs) else len(ir_text)]
        ag = re.search(r'#(\d+)', tail)
        attrs = attr_groups.get(ag.group(1), "") if ag else ""
        func_bodies[name] = body
        func_meta[name] = (ret_hdr, params, attrs)
        if name not in kernel_names and not is_apple_stdlib_symbol(name):
            user_non_kernels.append(name)

    # Build call graph to identify functions reachable from kernels.
    callees_by_fn = {}
    callers_by_fn = {}
    for fn, body in func_bodies.items():
        callees = set()
        for cm in _CALL_RE.finditer(body):
            callee = cm.group(1)
            if callee in func_bodies:
                callees.add(callee)
                callers_by_fn.setdefault(callee, set()).add(fn)
        callees_by_fn[fn] = callees

    reachable_from_kernel = set()
    worklist = list(kernel_names & set(func_bodies.keys()))
    while worklist:
        cur = worklist.pop()
        for callee in callees_by_fn.get(cur, ()):
            if callee not in reachable_from_kernel:
                reachable_from_kernel.add(callee)
                worklist.append(callee)

    errors = []
    noinline_count = 0
    accidental_count = 0

    for fn in user_non_kernels:
        _, params, attrs = func_meta[fn]
        has_noinline = "noinline" in attrs
        callers = sorted(callers_by_fn.get(fn, ()))
        # Hard ban: never outline any helper taking cooperative_tensor / matmul2d.
        if "cooperative_tensor" in fn or "matmul2d" in fn or "cooperative_tensor" in params or "matmul2d" in params:
            accidental_count += 1
            errors.append(
                f"{filename}: forbidden outlined cooperative_tensor/matmul2d helper @{fn} "
                f"(callers={callers})"
            )
            continue

        if has_noinline and any(pat in fn for pat in allowed_noinline):
            noinline_count += 1
            continue

        # Flag accidental outlined functions called by kernels (or any defined
        # internal helper that slipped past inlining).
        if fn in reachable_from_kernel or not has_noinline:
            accidental_count += 1
            reason = "unallowlisted noinline" if has_noinline else "accidental Clang -O2 outline"
            errors.append(
                f"{filename}: {reason} helper @{fn} (callers={callers})"
            )

    # Check dynamic-indexed / escaping private-stack array allocas.
    dyn_array_counts = {}
    const_array_counts = {}
    for fn, body in func_bodies.items():
        if is_apple_stdlib_symbol(fn):
            continue
        allocas = list(_ARRAY_ALLOCA_RE.finditer(body))
        if not allocas:
            continue
        cand_lines = [
            ln.strip() for ln in body.splitlines()
            if "getelementptr" in ln or ("call " in ln and "llvm.lifetime" not in ln and "llvm.dbg" not in ln)
        ]
        for am in allocas:
            var = am.group(1)
            spec = am.group(2).strip()
            ty = re.sub(r',\s*align\s+\d+$', '', spec)
            var_pat = re.compile(re.escape(var) + r'(?![A-Za-z0-9_.$])')
            is_dyn = False
            is_esc = False
            for u in cand_lines:
                if not var_pat.search(u):
                    continue
                if "getelementptr" in u and re.search(r',\s*i(?:32|64)\s+%', u):
                    is_dyn = True
                if "call " in u:
                    is_esc = True
                if is_dyn and is_esc:
                    break
            if is_dyn or is_esc:
                dyn_array_counts[ty] = dyn_array_counts.get(ty, 0) + 1
            else:
                const_array_counts[ty] = const_array_counts.get(ty, 0) + 1

    for ty, count in sorted(dyn_array_counts.items()):
        limit = allowed_dyn_allocas.get(ty, 0)
        if count > limit:
            errors.append(
                f"{filename}: private array alloca {ty} count={count} exceeds allowlist limit={limit}"
            )

    # Check integer sdiv/udiv/srem/urem inside loop blocks.
    loop_div_counts = {}
    for fn, body in func_bodies.items():
        if is_apple_stdlib_symbol(fn):
            continue
        if not _DIV_REM_RE.search(body):
            continue
        blocks, loop_blocks = find_loop_blocks(body)
        cnt = 0
        for lbl, blines in blocks:
            if lbl in loop_blocks:
                for ln in blines:
                    if _DIV_REM_RE.match(ln):
                        cnt += 1
        if cnt > 0:
            loop_div_counts[fn] = cnt
            limit = match_allowed_loop_div(fn, allowed_loop_divs)
            if cnt > limit:
                errors.append(
                    f"{filename}: loop integer div/rem in @{fn} count={cnt} exceeds allowlist limit={limit}"
                )

    return {
        "file": filename,
        "kernels": len(kernel_names),
        "noinline_helpers": noinline_count,
        "accidental_outlined": accidental_count,
        "dyn_array_allocas": dyn_array_counts,
        "const_array_allocas": const_array_counts,
        "loop_divs": loop_div_counts,
        "errors": errors,
    }


def parse_makefile_metal_config(repo_root):
    mk_path = os.path.join(repo_root, "Makefile")
    with open(mk_path, "r", encoding="utf-8") as fp:
        mk = fp.read()

    def extract_srcs(var_name):
        m = re.search(rf'^{var_name}\s*=\s*\$\(addprefix\s+\$\(M4_METAL_DIR\)/,([^)]+)\)', mk, re.M)
        if not m:
            raise RuntimeError(f"Could not parse {var_name} from Makefile")
        return m.group(1).split()

    def extract_flags(var_name):
        m = re.search(rf'^{var_name}\s*=\s*(.+)$', mk, re.M)
        if not m:
            raise RuntimeError(f"Could not parse {var_name} from Makefile")
        raw = m.group(1).replace("$(M4_METAL_DIR)", os.path.join(repo_root, "c_src/metal4"))
        return shlex.split(raw)

    return (
        extract_srcs("M4_METAL_SRCS"),
        extract_flags("M4_METAL_FLAGS"),
        extract_srcs("M41_METAL_SRCS"),
        extract_flags("M41_METAL_FLAGS"),
    )


def probe_toolchain(repo_root, metal41=False):
    probe_sh = os.path.join(repo_root, "c_src/metal4/probe_toolchain.sh")
    cmd = ["sh", probe_sh] + (["--metal41"] if metal41 else [])
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return ""
    return res.stdout.strip()


def resolve_metal_compiler(dev_dir):
    env = dict(os.environ)
    env.pop("MACOSX_DEPLOYMENT_TARGET", None)
    if dev_dir and dev_dir != "DEFAULT":
        env["DEVELOPER_DIR"] = dev_dir
    metal_bin = subprocess.check_output(
        ["xcrun", "-sdk", "macosx", "--find", "metal"], env=env, text=True
    ).strip()
    sdk_path = subprocess.check_output(
        ["xcrun", "-sdk", "macosx", "--show-sdk-path"], env=env, text=True
    ).strip()
    return metal_bin, sdk_path, env


def compile_and_analyze_one(fname, src_path, metal_bin, sdk_path, flags, env, tmpdir):
    out_ll = os.path.join(tmpdir, fname + ".ll")
    cmd = [metal_bin, "-isysroot", sdk_path, *flags, "-S", "-emit-llvm", src_path, "-o", out_ll]
    t0 = time.monotonic()
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.monotonic() - t0
    if res.returncode != 0:
        return {
            "file": fname,
            "compile_sec": round(dt, 3),
            "kernels": 0,
            "noinline_helpers": 0,
            "accidental_outlined": 0,
            "dyn_array_allocas": {},
            "const_array_allocas": {},
            "loop_divs": {},
            "errors": [f"{fname}: metal compile failed (rc={res.returncode}): {res.stderr.strip()}"],
        }
    with open(out_ll, "r", encoding="utf-8") as fp:
        ir_text = fp.read()
    report = analyze_air_text(ir_text, fname)
    report["compile_sec"] = round(dt, 3)
    if res.stderr.strip():
        report["stderr"] = res.stderr.strip()
    return report


def main():
    parser = argparse.ArgumentParser(description="Build-time zero-GPU Metal 4 LLVM AIR static linter.")
    parser.add_argument("--repo-root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    parser.add_argument("--check-ir", help="Analyze a single LLVM IR (.ll) file directly (no Metal toolchain needed).")
    parser.add_argument("--ir-name", default="<synthetic.metal>", help="Logical filename for --check-ir allowlist lookup.")
    parser.add_argument("--require-toolchain", action="store_true", help="Fail instead of skipping if Metal 4 toolchain is absent.")
    parser.add_argument("--json", action="store_true", help="Emit JSON report to stdout.")
    parser.add_argument("--verbose", action="store_true", help="Print per-file audit summary.")
    args = parser.parse_args()

    if args.check_ir:
        with open(args.check_ir, "r", encoding="utf-8") as fp:
            ir_text = fp.read()
        report = analyze_air_text(ir_text, args.ir_name)
        if args.json:
            print(json.dumps(report, indent=2, sort_keys=True))
        elif report["errors"]:
            for err in report["errors"]:
                print(f"ERROR: {err}", file=sys.stderr)
        else:
            print(f"OK: {args.ir_name} (kernels={report['kernels']}, accidental_outlined=0)")
        return 1 if report["errors"] else 0

    if platform.system() != "Darwin":
        msg = f"SKIP: Metal 4 AIR lint requires macOS (host={platform.system()})"
        if args.json:
            print(json.dumps({"status": "skipped", "reason": msg}))
        else:
            print(msg)
        return 1 if args.require_toolchain else 0

    m4_dev = probe_toolchain(args.repo_root, metal41=False)
    if not m4_dev:
        msg = "SKIP: Metal 4.0 toolchain not available on this host"
        if args.json:
            print(json.dumps({"status": "skipped", "reason": msg}))
        else:
            print(msg)
        return 1 if args.require_toolchain else 0

    m41_dev = probe_toolchain(args.repo_root, metal41=True)
    m4_srcs, m4_flags, m41_srcs, m41_flags = parse_makefile_metal_config(args.repo_root)

    # Verify every .metal file in c_src/metal4/ is registered in Makefile.
    m4_dir = os.path.join(args.repo_root, "c_src/metal4")
    disk_metals = sorted(f for f in os.listdir(m4_dir) if f.endswith(".metal"))
    registered = set(m4_srcs) | set(m41_srcs)
    unregistered = [f for f in disk_metals if f not in registered]
    all_errors = []
    for f in unregistered:
        all_errors.append(f"{f}: present in c_src/metal4/ but missing from Makefile M4_METAL_SRCS/M41_METAL_SRCS")

    m4_metal_bin, m4_sdk, m4_env = resolve_metal_compiler(m4_dev)
    jobs = []
    for f in m4_srcs:
        src_path = os.path.join(m4_dir, f)
        jobs.append((os.path.getsize(src_path), f, src_path, m4_metal_bin, m4_sdk, m4_flags, m4_env))

    skipped_m41 = []
    if m41_dev and m41_srcs:
        m41_metal_bin, m41_sdk, m41_env = resolve_metal_compiler(m41_dev)
        for f in m41_srcs:
            src_path = os.path.join(m4_dir, f)
            jobs.append((os.path.getsize(src_path), f, src_path, m41_metal_bin, m41_sdk, m41_flags, m41_env))
    else:
        skipped_m41 = list(m41_srcs)

    # Schedule largest files first so slowest compiles start immediately.
    jobs.sort(key=lambda item: -item[0])

    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="dfm_m4_air_lint_") as tmpdir:
        max_workers = min(len(jobs), os.cpu_count() or 8)
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as ex:
            futs = [
                ex.submit(compile_and_analyze_one, f, src, mbin, sdk, flags, env, tmpdir)
                for _, f, src, mbin, sdk, flags, env in jobs
            ]
            reports = [fu.result() for fu in futs]
    elapsed = round(time.monotonic() - t0, 3)

    reports.sort(key=lambda r: r["file"])
    for r in reports:
        all_errors.extend(r["errors"])

    summary = {
        "status": "failed" if all_errors else "passed",
        "elapsed_sec": elapsed,
        "files_checked": len(reports),
        "skipped_m41": skipped_m41,
        "total_kernels": sum(r["kernels"] for r in reports),
        "total_noinline_helpers": sum(r["noinline_helpers"] for r in reports),
        "total_accidental_outlined": sum(r["accidental_outlined"] for r in reports),
        "reports": reports,
        "errors": all_errors,
    }

    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        if args.verbose:
            for r in reports:
                dyn_n = sum(r["dyn_array_allocas"].values())
                ldiv_n = sum(r["loop_divs"].values())
                print(
                    f"  {r['file']:22s} {r['compile_sec']:5.2f}s | "
                    f"kernels={r['kernels']:2d} | noinline={r['noinline_helpers']:2d} | "
                    f"accidental={r['accidental_outlined']:2d} | dyn_arr={dyn_n:3d} | loop_div={ldiv_n:2d}"
                )
        if skipped_m41:
            print(f"NOTE: skipped Metal 4.1 shaders (no Metal 4.1 toolchain): {', '.join(skipped_m41)}")
        if all_errors:
            for err in all_errors:
                print(f"ERROR: {err}", file=sys.stderr)
            print(
                f"FAIL: Metal 4 AIR lint found {len(all_errors)} violation(s) "
                f"across {len(reports)} files in {elapsed:.2f}s",
                file=sys.stderr,
            )
        else:
            print(
                f"PASS: Metal 4 AIR lint checked {len(reports)} files "
                f"({summary['total_kernels']} kernels, 0 accidental outlined, "
                f"{summary['total_noinline_helpers']} allowlisted noinline) in {elapsed:.2f}s"
            )

    return 1 if all_errors else 0


if __name__ == "__main__":
    sys.exit(main())
