#!/usr/bin/env python3
"""Official mlx-lm Qwen3 4-bit benchmark & greedy parity reference."""

import argparse
import glob
import json
import os
import statistics
import struct
import time

import mlx.core as mx
import mlx_lm
from mlx_lm.generate import wired_limit
from mlx_lm.models import cache as mlx_cache

DEFAULT_REPOS = {
    "8b": "mlx-community/Qwen3-8B-4bit",
    "14b": "mlx-community/Qwen3-14B-4bit",
    "32b": "mlx-community/Qwen3-32B-4bit",
}

# Identical Qwen3 tokenizer.json token IDs shared with DFM and EMLX harnesses.
PROMPT_PREFIX_IDS = [151644, 872, 198]
PROMPT_SUFFIX_IDS = [151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271]

PARITY_QUESTION_IDS = [
    840, 20772, 3170, 42690, 4938, 33394, 26569, 444, 10994, 3950, 9471, 4628,
    304, 220, 18, 17432, 3501, 13,
]

BENCH_QUESTION_IDS = [
    840, 20772, 3170, 42690, 4938, 33394, 26569, 444, 10994, 3950, 9471, 4628,
    11, 1246, 220, 19, 15257, 1874, 10272, 2022, 25271, 14309, 1402, 9442, 11,
    323, 3170, 855, 7559, 374, 12564, 49862, 1393, 3078, 460, 46719, 16895, 374,
    4938, 67675, 3098, 49862, 13, 39565, 264, 63594, 5942, 14667, 16148, 18202,
    6500, 28922, 11, 6172, 65192, 6165, 6172, 1448, 2555, 34784, 20612, 11,
    323, 84648, 36680, 26943, 13,
]

BENCH_CONTEXT_IDS = [
    48452, 42578, 44378, 40467, 1119, 1378, 12460, 60811, 25, 855, 7559, 323,
    16895, 13, 11954, 855, 7559, 11, 678, 9934, 11211, 525, 15233, 24303, 438,
    6172, 1448, 2555, 12557, 10709, 6693, 34784, 20612, 28405, 448, 8500, 3084,
    11, 10282, 6172, 8153, 49485, 13, 11954, 3078, 460, 46719, 16895, 11, 23163,
    825, 3950, 817, 3019, 10577, 1449, 13482, 21615, 1119, 264, 6172, 65192,
    1985, 429, 23045, 678, 1614, 14324, 504, 14309, 1402, 3055, 817, 2550, 3950,
    13, 5737, 44439, 68809, 220, 19, 15257, 10272, 2022, 30306, 8063, 30285,
    38763, 817, 220, 18, 17, 15257, 3409, 448, 817, 4351, 5452, 323, 15470, 5029,
    11, 14376, 4680, 42872, 553, 17267, 220, 18, 13, 20, 87, 7707, 311, 220, 16, 21,
    15257, 19057, 1459, 1393, 46895, 13403, 13, 5737, 291, 65489, 6529, 14035,
    15504, 1376, 19083, 6500, 15804, 3941, 3239, 14629, 11, 323, 74654, 77178,
    24993, 11, 11830, 1740, 11, 4492, 72, 3825, 52, 11, 323, 32147, 4155, 50773,
    1137, 7949, 28439, 4938, 4778, 10188, 3077, 323, 10001, 7050, 31015, 13, 220,
]


def resolve_hf_model_dir(repo_id: str, model_dir: str | None) -> str:
    if model_dir:
        expanded = os.path.expanduser(model_dir)
        if not os.path.isdir(expanded):
            raise FileNotFoundError(f"model directory not found: {expanded}")
        return expanded

    hub_dir = (
        os.path.expanduser(os.environ["HF_HUB_CACHE"])
        if os.environ.get("HF_HUB_CACHE")
        else (
            os.path.join(os.path.expanduser(os.environ["HF_HOME"]), "hub")
            if os.environ.get("HF_HOME")
            else os.path.expanduser("~/.cache/huggingface/hub")
        )
    )
    repo_dir = os.path.join(hub_dir, "models--" + repo_id.replace("/", "--"))
    ref_file = os.path.join(repo_dir, "refs", "main")
    snaps_dir = os.path.join(repo_dir, "snapshots")

    if os.path.isfile(ref_file):
        with open(ref_file, "r", encoding="utf-8") as f:
            rev = f.read().strip()
        snap = os.path.join(snaps_dir, rev)
        if os.path.isdir(snap):
            return snap

    snaps = sorted(p for p in glob.glob(os.path.join(snaps_dir, "*")) if os.path.isdir(p))
    if not snaps:
        raise FileNotFoundError(f"HF checkpoint {repo_id} not found under {hub_dir}")
    return snaps[-1]


def prompt_token_ids(mode_or_len) -> list[int]:
    parity = PROMPT_PREFIX_IDS + PARITY_QUESTION_IDS + PROMPT_SUFFIX_IDS
    if mode_or_len == "parity":
        return list(parity)
    target_len = int(mode_or_len)
    if target_len <= 0:
        raise ValueError(f"prompt length must be > 0, got {target_len}")
    if target_len == len(parity):
        return list(parity)
    fixed_len = len(PROMPT_PREFIX_IDS) + len(BENCH_QUESTION_IDS) + len(PROMPT_SUFFIX_IDS)
    if target_len >= fixed_len:
        need = target_len - fixed_len
        reps = (need // len(BENCH_CONTEXT_IDS)) + 2
        body = (BENCH_CONTEXT_IDS * reps)[:need]
        return PROMPT_PREFIX_IDS + body + BENCH_QUESTION_IDS + PROMPT_SUFFIX_IDS
    if target_len <= len(parity):
        return parity[:target_len]
    need = target_len - len(PROMPT_PREFIX_IDS) - len(PARITY_QUESTION_IDS) - len(PROMPT_SUFFIX_IDS)
    body = BENCH_CONTEXT_IDS[:need]
    return PROMPT_PREFIX_IDS + body + PARITY_QUESTION_IDS + PROMPT_SUFFIX_IDS


def checkpoint_weight_bytes(model_dir: str) -> tuple[int, int]:
    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    vocab_size = cfg["vocab_size"]
    tie_word_embeddings = bool(cfg.get("tie_word_embeddings", False))
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(idx_path):
        with open(idx_path, "r", encoding="utf-8") as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
        shard_paths = [os.path.join(model_dir, s) for s in shards]
    else:
        shard_paths = [os.path.join(model_dir, "model.safetensors")]

    total = 0
    embed = 0
    for sp in shard_paths:
        with open(sp, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                s0, s1 = v["data_offsets"]
                blen = s1 - s0
                total += blen
                if k.startswith("model.embed_tokens."):
                    embed += blen
    embed_row = embed // vocab_size
    if tie_word_embeddings:
        decode_bytes = total + embed_row
    else:
        decode_bytes = total - embed + embed_row
    return total, decode_bytes


def project_last_logits(model, h_last: mx.array) -> mx.array:
    if model.args.tie_word_embeddings:
        return model.model.embed_tokens.as_linear(h_last)[:, -1, :]
    return model.lm_head(h_last)[:, -1, :]


def run_greedy(model, prompt_ids: list[int], gen_tokens: int) -> dict:
    if not prompt_ids:
        raise ValueError("prompt_ids must be non-empty")
    if gen_tokens < 1:
        raise ValueError(f"gen_tokens must be >= 1, got {gen_tokens}")

    prompt_cache = mlx_cache.make_prompt_cache(model)

    t_pre_0 = time.perf_counter()
    x = mx.array([prompt_ids], dtype=mx.int32)
    # Slice last hidden state BEFORE lm_head (M = 1) to match DFM, EMLX, and mlx_lm.generate_step.
    h_last = model.model(x, cache=prompt_cache)[:, -1:, :]
    logits = project_last_logits(model, h_last)
    first_tok = mx.argmax(logits, axis=-1)
    mx.eval(first_tok, [c.state for c in prompt_cache])
    first_id = int(first_tok.item())
    t_pre_1 = time.perf_counter()
    prefill_ms = (t_pre_1 - t_pre_0) * 1000.0

    decode_steps = gen_tokens - 1
    out_ids = [first_id]

    t_dec_0 = time.perf_counter()
    if decode_steps > 0:
        # 1-step async_eval pipelining matching official mlx_lm.generate.generate_step
        def step(y_tok):
            lgt = model(y_tok[:, None], cache=prompt_cache)[:, -1, :]
            return mx.argmax(lgt, axis=-1)

        y = step(first_tok)
        mx.async_eval(y)
        for _ in range(1, decode_steps):
            next_y = step(y)
            mx.async_eval(next_y)
            out_ids.append(int(y.item()))
            y = next_y
        out_ids.append(int(y.item()))
    t_dec_1 = time.perf_counter()
    decode_ms = (t_dec_1 - t_dec_0) * 1000.0

    return {
        "prompt_len": len(prompt_ids),
        "gen_tokens": gen_tokens,
        "decode_steps": decode_steps,
        "prefill_ms": prefill_ms,
        "prefill_tok_s": len(prompt_ids) / (prefill_ms / 1000.0),
        "decode_ms": decode_ms,
        "decode_tok_s": (decode_steps / (decode_ms / 1000.0)) if (decode_steps > 0 and decode_ms > 0.0) else 0.0,
        "token_ids": out_ids,
    }


def main():
    parser = argparse.ArgumentParser(description="Official mlx-lm Qwen3 4-bit benchmark")
    parser.add_argument("--model", default="8b", choices=["8b", "14b", "32b"])
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--prompt-lens", default="128,512")
    parser.add_argument("--gen-tokens", type=int, default=128)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--parity", action="store_true")
    args = parser.parse_args()

    if args.gen_tokens < 1:
        raise ValueError(f"--gen-tokens must be >= 1, got {args.gen_tokens}")
    if args.runs < 1:
        raise ValueError(f"--runs must be >= 1, got {args.runs}")

    prompt_lens = ["parity"] if args.parity else [int(x) for x in args.prompt_lens.split(",") if x.strip()]
    if not prompt_lens:
        raise ValueError("--prompt-lens must be non-empty")

    repo_id = DEFAULT_REPOS[args.model]
    model_dir = resolve_hf_model_dir(repo_id, args.model_dir)
    total_bytes, decode_bytes = checkpoint_weight_bytes(model_dir)

    print("======================================================================")
    print(f"mlx-lm {mlx_lm.__version__} (mlx {mx.__version__}) Qwen3-{args.model.upper()} (4-bit)")
    print("======================================================================")
    print(f"Model dir     : {os.path.basename(model_dir)} ({repo_id})")

    mx.reset_peak_memory()
    t0 = time.perf_counter()
    model, tokenizer = mlx_lm.load(model_dir)
    mx.eval(model.parameters())
    load_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"Load time     : {load_ms:.1f} ms | "
        f"weights={total_bytes / 1e9:.2f} GB (decode_read={decode_bytes / 1e9:.2f} GB)"
    )

    with wired_limit(model):
        # Warm up every prompt length + short decode before timing
        for plen in prompt_lens:
            _ = run_greedy(model, prompt_token_ids(plen), 1)
        _ = run_greedy(model, prompt_token_ids(prompt_lens[0]), 4)
        mx.synchronize()
        mx.reset_peak_memory()

        if args.parity:
            p_ids = prompt_token_ids("parity")
            res = run_greedy(model, p_ids, args.gen_tokens)
            print(f"\n--- mlx-lm Parity Run (prompt_len={res['prompt_len']}, gen_tokens={res['gen_tokens']}) ---")
            print(f"Prefill       : {res['prefill_ms']:.2f} ms ({res['prefill_tok_s']:.1f} tok/s)")
            if res["decode_steps"] > 0:
                print(f"Decode        : {res['decode_ms']:.2f} ms ({res['decode_tok_s']:.2f} tok/s)")
            print(f"Token IDs     : {res['token_ids']}")
            print(f"Decoded text  :\n{tokenizer.decode(res['token_ids'])}")
        else:
            for plen in prompt_lens:
                p_ids = prompt_token_ids(plen)
                assert len(p_ids) == plen, f"prompt_token_ids mismatch: expected {plen}, got {len(p_ids)}"
                pre_runs = [run_greedy(model, p_ids, 1) for _ in range(args.runs)]
                med_ms = statistics.median(r["prefill_ms"] for r in pre_runs)
                mean_ms = statistics.mean(r["prefill_ms"] for r in pre_runs)
                med_tps = len(p_ids) / (med_ms / 1000.0)
                print(
                    f"Prefill pp{len(p_ids)} : median={med_ms:.2f} ms (mean={mean_ms:.2f} ms) | "
                    f"{med_tps:.1f} tok/s | first_tok={pre_runs[0]['token_ids'][0]}"
                )

            if args.gen_tokens > 1:
                dec_p = prompt_token_ids(prompt_lens[0])
                dec_runs = [run_greedy(model, dec_p, args.gen_tokens) for _ in range(args.runs)]
                med_ms = statistics.median(r["decode_ms"] for r in dec_runs)
                mean_ms = statistics.mean(r["decode_ms"] for r in dec_runs)
                steps = dec_runs[0]["decode_steps"]
                med_tps = steps / (med_ms / 1000.0)
                mean_tps = steps / (mean_ms / 1000.0)
                bw = decode_bytes * med_tps / 1e9
                print(
                    f"Decode tg{args.gen_tokens} : median={med_tps:.2f} tok/s (mean={mean_tps:.2f} tok/s, "
                    f"{med_ms / steps:.2f} ms/tok) | eff_bw={bw:.1f} GB/s"
                )
                print(f"Tokens[0..31] : {dec_runs[0]['token_ids'][:32]}")

    print(
        f"MLX memory    : active={mx.get_active_memory() / 1e9:.2f} GB, "
        f"peak={mx.get_peak_memory() / 1e9:.2f} GB, cache={mx.get_cache_memory() / 1e9:.2f} GB"
    )


if __name__ == "__main__":
    main()
