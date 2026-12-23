defmodule DarkFlameMaster.TestSupport.CodegenGolden.Fixtures do
  @moduledoc false

  import Nx.Defn
  use DarkFlameMaster

  alias DarkFlameMaster.Quantization

  ## Building blocks mirroring Qwen3 prefill / decode / lm_head

  defnp rms_norm(x, weight, opts \\ []) do
    eps = opts[:eps]
    sq_mean = Nx.sum(x * x, axes: [-1], keep_axes: true) / Nx.axis_size(x, -1)
    x * Nx.rsqrt(sq_mean + eps) * weight
  end

  defnp layer_norm(x, gamma, beta) do
    mean = Nx.mean(x, axes: [-1], keep_axes: true)
    centered = Nx.subtract(x, mean)
    var = Nx.mean(Nx.multiply(centered, centered), axes: [-1], keep_axes: true)
    Nx.add(Nx.multiply(Nx.multiply(centered, Nx.rsqrt(Nx.add(var, 1.0e-5))), gamma), beta)
  end

  defnp softmax_last(x) do
    m = Nx.reduce_max(x, axes: [-1], keep_axes: true)
    e = Nx.exp(Nx.subtract(x, m))
    Nx.divide(e, Nx.sum(e, axes: [-1], keep_axes: true))
  end

  defnp rope_half_split(x, cos, sin) do
    half = div(Nx.axis_size(x, -1), 2)
    x1 = Nx.slice_along_axis(x, 0, half, axis: -1)
    x2 = Nx.slice_along_axis(x, half, half, axis: -1)
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    Nx.concatenate([o1, o2], axis: -1)
  end

  defnp split_swiglu(gate_up) do
    half = div(Nx.axis_size(gate_up, -1), 2)
    g = Nx.slice_along_axis(gate_up, 0, half, axis: -1)
    u = Nx.slice_along_axis(gate_up, half, half, axis: -1)
    g * Nx.sigmoid(g) * u
  end

  ## Core elementwise, view, reduce, window, scatter, sort, scan, indexing

  defn elem_multi_out(x, y) do
    a = Nx.sin(x) + Nx.cos(y)
    b = Nx.exp(Nx.subtract(x, y))
    {a, b, Nx.slice_along_axis(a, 0, 8, axis: -1)}
  end

  defn reduce_and_window(x, s64_in) do
    s = Nx.sum(x, axes: [1])
    am = Nx.argmax(x, axis: 1)

    cr =
      Nx.reduce(x, Nx.tensor(0.0, type: :f32), [axes: [1]], fn elem, acc ->
        Nx.add(acc, Nx.multiply(elem, elem))
      end)

    wm = Nx.window_max(x, {1, 2})

    cw =
      Nx.window_reduce(x, Nx.tensor(0.0, type: :f32), {1, 2}, [], fn elem, acc ->
        Nx.add(acc, elem)
      end)

    s64_wm = Nx.window_max(s64_in, {2})
    {s, am, cr, wm, cw, s64_wm}
  end

  defn window_scatter_op(x, src) do
    Nx.window_scatter_max(x, src, Nx.tensor(0.0, type: :f32), {1, 2}, strides: [1, 2])
  end

  defn sort_and_scans(x, x16) do
    sorted = Nx.sort(x, axis: -1)
    cs = Nx.cumulative_sum(x, axis: -1)
    cm = Nx.cumulative_max(x, axis: -1, reverse: true)
    cs16 = Nx.cumulative_sum(x16, axis: -1)
    {sorted, cs, cm, cs16}
  end

  defn indexing_ops(x, idx, upd, slice_src, start_idx) do
    tr = Nx.transpose(x, axes: [1, 0])
    sl = Nx.slice(x, [start_idx, 0], [4, 16])
    ps = Nx.put_slice(x, [start_idx, 0], slice_src)
    rev = Nx.reverse(x, axes: [1])
    padded = Nx.pad(x, 0.0, [{1, 1, 0}, {0, 0, 0}])
    gathered = Nx.take(x, idx, axis: 0)
    scattered = Nx.indexed_add(x, Nx.reshape(idx, {:auto, 1}), upd)
    cat = Nx.concatenate([x, x], axis: 1)
    {tr, sl, ps, rev, padded, gathered, scattered, cat}
  end

  defn conv_forward_and_bwd(x, k, x_dw, k_dw, x_grp, k_grp) do
    y1 = Nx.conv(x, k, padding: [{1, 1}, {1, 1}])
    y2 = Nx.conv(x_dw, k_dw, feature_group_size: 4, padding: [{1, 1}, {1, 1}])
    y3 = Nx.conv(x_grp, k_grp, feature_group_size: 2, padding: [{1, 1}, {1, 1}])

    {gx, gk} =
      grad({x, k}, fn {xin, kin} ->
        Nx.sum(Nx.conv(xin, kin, padding: [{1, 1}, {1, 1}], strides: [2, 2]))
      end)

    {y1, y2, y3, gx, gk}
  end

  defn linalg_and_fft_ops(a, spd, b, f_pow2, f_bluestein) do
    ts = Nx.LinAlg.triangular_solve(a, b, lower: true)
    c = Nx.LinAlg.cholesky(spd)
    {p, l, u} = Nx.LinAlg.lu(a)
    sol = Nx.LinAlg.solve(a, b)
    det = Nx.LinAlg.determinant(a)
    {q, r} = Nx.LinAlg.qr(a)
    {evals, evecs} = Nx.LinAlg.eigh(spd)
    {su, ss, svt} = Nx.LinAlg.svd(a, full_matrices?: true)
    fp = Nx.fft(f_pow2)
    fb = Nx.fft(f_bluestein)
    {ts, c, p, l, u, sol, det, q, r, evals, evecs, su, ss, svt, fp, fb}
  end

  defn conv_gpu_helpers_fixture(x_nhwc, k_nhwc, x_dw, k_dw, x_grp, k_grp, x_nchw, k_nchw) do
    y_nhwc =
      Nx.conv(x_nhwc, k_nhwc,
        input_permutation: [0, 3, 1, 2],
        kernel_permutation: [3, 2, 0, 1],
        output_permutation: [0, 3, 1, 2],
        padding: [{1, 1}, {1, 1}]
      )

    y_dw = Nx.conv(x_dw, k_dw, feature_group_size: 16, padding: [{1, 1}, {1, 1}])
    y_grp = Nx.conv(x_grp, k_grp, feature_group_size: 4, padding: [{1, 1}, {1, 1}])

    {gx_nchw, gk_nchw} =
      grad({x_nchw, k_nchw}, fn {xin, kin} ->
        Nx.sum(Nx.conv(xin, kin, padding: [{1, 1}, {1, 1}], strides: [2, 2]))
      end)

    {gx_nhwc, gk_nhwc} =
      grad({x_nhwc, k_nhwc}, fn {xin, kin} ->
        Nx.sum(
          Nx.conv(xin, kin,
            input_permutation: [0, 3, 1, 2],
            kernel_permutation: [3, 2, 0, 1],
            output_permutation: [0, 3, 1, 2],
            padding: [{1, 1}, {1, 1}],
            strides: [2, 2]
          )
        )
      end)

    {y_nhwc, y_dw, y_grp, gx_nchw, gk_nchw, gx_nhwc, gk_nhwc}
  end

  defn extra_gpu_helpers_fixture(
         q_bhds,
         k_bhds,
         v_bhsd,
         q_dec,
         k_dec,
         v_dec,
         vm_dec,
         x_f16_dw,
         k_f16_dw,
         x_nt,
         w_nt,
         x_moe_bm32,
         router_bm32,
         gate_bm32,
         x_big_n,
         w_big_n
       ) do
    # BHDS FlashAttention (hits bhsd<->bshd and bhds->bshd)
    s_pre = Nx.multiply(Nx.dot(q_bhds, [3], [0, 1], k_bhds, [2], [0, 1]), 0.125)
    p_pre = softmax_last(s_pre)
    out_pre = Nx.dot(p_pre, [3], [0, 1], v_bhsd, [2], [0, 1])

    # 8192-KV Split-K FlashDecode (hits flash_decode_combine)
    s_dec = Nx.multiply(Nx.dot(q_dec, [3], [0, 1], k_dec, [3], [0, 1]), 0.125)
    fill = Nx.Constants.neg_infinity(Nx.type(s_dec))
    m_dec = Nx.select(Nx.broadcast(vm_dec, Nx.shape(s_dec)), s_dec, fill)
    p_dec = softmax_last(m_dec)
    out_dec = Nx.dot(p_dec, [3], [0, 1], v_dec, [2], [0, 1])

    # Batch=4 f16 conv backward (hits dw_accum_f32 + cast_f32_to)
    {gx_f16, gk_f16} =
      grad({x_f16_dw, k_f16_dw}, fn {xin, kin} ->
        Nx.sum(Nx.conv(xin, kin, padding: [{1, 1}, {1, 1}], strides: [2, 2]))
      end)

    # Small-N NT mixed f32 GEMV (hits small_n_gemv_nt)
    nt_out = Nx.dot(Nx.as_type(x_nt, :f32), [1], Nx.as_type(w_nt, :f32), [1])

    # Sparse BM=32 MoE (pairs/E <= 12, pairs > crossover)
    logits = Nx.dot(Nx.as_type(x_moe_bm32, :f32), Nx.as_type(router_bm32, :f32))
    {_v, top_idx} = Nx.top_k(logits, k: 4)
    moe_bm32 = Quantization.gather_matmul(x_moe_bm32, gate_bm32, top_idx)

    # Large-N chunked W4A16 prefill (hits copy_cols_2d)
    qmm_big_n = Quantization.matmul(x_big_n, w_big_n)

    {out_pre, out_dec, gx_f16, gk_f16, nt_out, moe_bm32, qmm_big_n}
  end

  defn fp8_all_conversions_gemm(a_e5, b_e5, a_e4, b_e4) do
    y1 = Nx.dot(a_e5, b_e5)
    y2 = Nx.dot(a_e4, [1], b_e4, [1])
    y3 = Nx.dot(a_e5, [1], b_e5, [1])
    y4 = Nx.dot(a_e4, [1], b_e4, [1]) |> Nx.as_type(:f32)
    {y1, y2, y3, y4}
  end

  defn dyn_batch_f16_conv_bwd(x, k) do
    grad({x, k}, fn {xin, kin} ->
      Nx.sum(Nx.conv(xin, kin, padding: [{1, 1}, {1, 1}], strides: [2, 2]))
    end)
  end

  defn flash_bhsd_and_splitk_decode(q_pre, k_pre, v_pre, q_dec, k_dec, v_dec, vm_dec) do
    # 4D BHSD FlashAttention prefill (triggers BHSD<->BSHD transpose helpers)
    s_pre = Nx.multiply(Nx.dot(q_pre, [3], [0, 1], k_pre, [3], [0, 1]), 0.125)
    p_pre = softmax_last(s_pre)
    out_pre = Nx.dot(p_pre, [3], [0, 1], v_pre, [2], [0, 1])

    # Long-KV Split-K FlashDecode (kv_len=2048 triggers split + combine helpers)
    s_dec = Nx.multiply(Nx.dot(q_dec, [3], [0, 1], k_dec, [3], [0, 1]), 0.125)
    fill = Nx.Constants.neg_infinity(Nx.type(s_dec))
    m_dec = Nx.select(Nx.broadcast(vm_dec, Nx.shape(s_dec)), s_dec, fill)
    p_dec = softmax_last(m_dec)
    out_dec = Nx.dot(p_dec, [3], [0, 1], v_dec, [2], [0, 1])

    {out_pre, out_dec}
  end

  defn moe_sparse_bm32_and_small_n_router(x, router_w, gate_w4, w_chunked, x_chunked) do
    # f16 -> f32 mixed router GEMV / MMA + sparse BM=32 MoE + N-chunked W4 prefill
    logits = Nx.dot(Nx.as_type(x, :f32), Nx.as_type(router_w, :f32))
    {_vals, top_idx} = Nx.top_k(logits, k: 2)
    moe_out = Quantization.gather_matmul(x, gate_w4, top_idx)
    qmm_chunked = Quantization.matmul(x_chunked, w_chunked)
    {moe_out, qmm_chunked}
  end

  defn norms_and_dot_fused(x, gamma, beta, logits, a, b, bias) do
    rn = rms_norm(x, gamma, eps: 1.0e-6)
    ln = layer_norm(x, gamma, beta)
    sm = softmax_last(logits)
    df = Nx.add(Nx.dot(a, b), bias)
    {rn, ln, sm, df}
  end

  defn ce_soft_op(logits, targets) do
    m = Nx.reduce_max(logits, axes: [-1], keep_axes: true)
    sh = logits - m
    lp = sh - Nx.log(Nx.sum(Nx.exp(sh), axes: [-1], keep_axes: true))
    -Nx.sum(targets * lp, axes: [-1])
  end

  defn ce_idx_op(logits, idx) do
    m = Nx.reduce_max(logits, axes: [-1], keep_axes: true)
    sh = logits - m
    lse = m + Nx.log(Nx.sum(Nx.exp(sh), axes: [-1], keep_axes: true))
    {rows, _cols} = logits.shape
    picked = Nx.take_along_axis(logits, Nx.reshape(idx, {rows, 1}), axis: -1)
    Nx.squeeze(lse - picked, axes: [-1])
  end

  defn rope_standalone_op(x, cos, sin) do
    rope_half_split(x, cos, sin)
  end

  defn dense_fp8_bf16_gemm(a_f8, b_f8, a_bf, b_bf, a_f32, b_f32) do
    y_f8 = Nx.dot(a_f8, b_f8)
    y_bf = Nx.dot(a_bf, b_bf)
    y_f32 = Nx.dot(a_f32, [1], b_f32, [1])
    {y_f8, y_bf, y_f32}
  end

  defn quant_dense_ops(x, w_f16, qw4, qw8, residual) do
    q_out = Quantization.quantize(w_f16, bits: 4, group_size: 64)
    dq = Quantization.dequantize(qw4)
    mm4 = Quantization.matmul(x, qw4) + residual
    mm8 = Quantization.matmul(x, qw8)
    {q_out.packed, q_out.scales, q_out.biases, dq, mm4, mm8}
  end

  defn moe_router_and_gather_qmm(x, router_w, gate_w4, up_w4, down_w8, residual) do
    logits = Nx.dot(x, router_w)
    {top_vals, top_idx} = Nx.top_k(logits, k: 2)
    weights = softmax_last(top_vals)
    g = Quantization.gather_matmul(x, gate_w4, top_idx)
    u = Quantization.gather_matmul(x, up_w4, top_idx)
    mid = Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u)
    out_experts = Quantization.gather_matmul(mid, down_w8, top_idx)

    combined =
      Nx.sum(Nx.multiply(out_experts, Nx.reshape(weights, {Nx.axis_size(x, 0), 2, 1})), axes: [1])

    Nx.add(combined, residual)
  end

  ## Qwen3 prefill, decode, and lm_head graphs

  defnp qwen3_prefill_body(
          h,
          k_cache,
          v_cache,
          cos,
          sin,
          {input_norm, w_qkv, q_norm, k_norm, w_o, post_norm, w_gate_up, w_down},
          opts
        ) do
    n_heads = opts[:num_attention_heads]
    n_kv_heads = opts[:num_key_value_heads]
    head_dim = opts[:head_dim]
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    eps = opts[:rms_norm_eps]
    scale = opts[:attn_scale]
    g = div(n_heads, n_kv_heads)
    {_b, seq, _d} = Nx.shape(h)

    x_norm = rms_norm(h, input_norm, eps: eps)
    qkv = Quantization.matmul(x_norm, w_qkv)

    q =
      Nx.slice_along_axis(qkv, 0, q_dim, axis: -1)
      |> Nx.reshape({1, seq, n_heads, head_dim})
      |> rms_norm(q_norm, eps: eps)
      |> rope_half_split(cos, sin)

    k =
      Nx.slice_along_axis(qkv, q_dim, kv_dim, axis: -1)
      |> Nx.reshape({1, seq, n_kv_heads, head_dim})
      |> rms_norm(k_norm, eps: eps)
      |> rope_half_split(cos, sin)

    v =
      Nx.slice_along_axis(qkv, q_dim + kv_dim, kv_dim, axis: -1)
      |> Nx.reshape({1, seq, n_kv_heads, head_dim})

    k_cache_new = Nx.put_slice(k_cache, [0, 0, 0, 0], k)
    v_cache_new = Nx.put_slice(v_cache, [0, 0, 0, 0], v)

    q_bhsd = Nx.transpose(q, axes: [0, 2, 1, 3])
    k_bhsd = Nx.transpose(k, axes: [0, 2, 1, 3])
    v_bhsd = Nx.transpose(v, axes: [0, 2, 1, 3])

    q5 = Nx.reshape(q_bhsd, {1, n_kv_heads, g, seq, head_dim})
    scores = Nx.multiply(Nx.dot(q5, [4], [0, 1], k_bhsd, [3], [0, 1]), scale)

    rows = Nx.iota({seq, seq}, axis: 0)
    cols = Nx.iota({seq, seq}, axis: 1)
    causal = Nx.less_equal(cols, rows)
    fill = Nx.Constants.neg_infinity(Nx.type(scores))
    masked = Nx.select(Nx.broadcast(causal, Nx.shape(scores), axes: [3, 4]), scores, fill)
    probs = softmax_last(masked)

    attn_bhsd =
      Nx.dot(probs, [4], [0, 1], v_bhsd, [2], [0, 1])
      |> Nx.reshape({1, n_heads, seq, head_dim})

    attn_out =
      attn_bhsd
      |> Nx.transpose(axes: [0, 2, 1, 3])
      |> Nx.reshape({1, seq, n_heads * head_dim})

    x1 = Quantization.matmul(attn_out, w_o) + h
    h2 = rms_norm(x1, post_norm, eps: eps)
    mlp_mid = Quantization.matmul(h2, w_gate_up) |> split_swiglu()
    h_out = Quantization.matmul(mlp_mid, w_down) + x1
    {h_out, k_cache_new, v_cache_new}
  end

  defn qwen3_prefill(h, k_cache, v_cache, cos, sin, weights, opts \\ []) do
    qwen3_prefill_body(h, k_cache, v_cache, cos, sin, weights, opts)
  end

  defnp qwen3_decode_body(
          h,
          k_cache,
          v_cache,
          pos,
          cos,
          sin,
          valid_mask,
          {input_norm, w_qkv, q_norm, k_norm, w_o, post_norm, w_gate_up, w_down},
          opts
        ) do
    n_heads = opts[:num_attention_heads]
    n_kv_heads = opts[:num_key_value_heads]
    head_dim = opts[:head_dim]
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    eps = opts[:rms_norm_eps]
    scale = opts[:attn_scale]
    g = div(n_heads, n_kv_heads)

    x_norm = rms_norm(h, input_norm, eps: eps)
    qkv = Quantization.matmul(x_norm, w_qkv)

    q =
      Nx.slice_along_axis(qkv, 0, q_dim, axis: -1)
      |> Nx.reshape({1, 1, n_heads, head_dim})
      |> rms_norm(q_norm, eps: eps)
      |> rope_half_split(cos, sin)

    k =
      Nx.slice_along_axis(qkv, q_dim, kv_dim, axis: -1)
      |> Nx.reshape({1, 1, n_kv_heads, head_dim})
      |> rms_norm(k_norm, eps: eps)
      |> rope_half_split(cos, sin)

    v =
      Nx.slice_along_axis(qkv, q_dim + kv_dim, kv_dim, axis: -1)
      |> Nx.reshape({1, 1, n_kv_heads, head_dim})

    k_cache_new = Nx.put_slice(k_cache, [0, pos, 0, 0], k)
    v_cache_new = Nx.put_slice(v_cache, [0, pos, 0, 0], v)

    q_bhsd = Nx.transpose(q, axes: [0, 2, 1, 3])
    k_bhsd = Nx.transpose(k_cache_new, axes: [0, 2, 1, 3])
    v_bhsd = Nx.transpose(v_cache_new, axes: [0, 2, 1, 3])

    q5 = Nx.reshape(q_bhsd, {1, n_kv_heads, g, 1, head_dim})
    scores = Nx.multiply(Nx.dot(q5, [4], [0, 1], k_bhsd, [3], [0, 1]), scale)

    fill = Nx.Constants.neg_infinity(Nx.type(scores))
    masked = Nx.select(Nx.broadcast(valid_mask, Nx.shape(scores)), scores, fill)
    probs = softmax_last(masked)

    attn_bhsd =
      Nx.dot(probs, [4], [0, 1], v_bhsd, [2], [0, 1])
      |> Nx.reshape({1, n_heads, 1, head_dim})

    attn_out =
      attn_bhsd
      |> Nx.transpose(axes: [0, 2, 1, 3])
      |> Nx.reshape({1, 1, n_heads * head_dim})

    x1 = Quantization.matmul(attn_out, w_o) + h
    h2 = rms_norm(x1, post_norm, eps: eps)
    mlp_mid = Quantization.matmul(h2, w_gate_up) |> split_swiglu()
    h_out = Quantization.matmul(mlp_mid, w_down) + x1
    {h_out, k_cache_new, v_cache_new}
  end

  defn qwen3_decode(h, k_cache, v_cache, pos, cos, sin, valid_mask, weights, opts \\ []) do
    qwen3_decode_body(h, k_cache, v_cache, pos, cos, sin, valid_mask, weights, opts)
  end

  defn qwen3_lm_head(h, final_norm, lm_head, opts \\ []) do
    {_b, seq, hidden} = Nx.shape(h)
    last_h = Nx.slice(h, [0, seq - 1, 0], [1, 1, hidden]) |> Nx.reshape({1, hidden})
    normed = rms_norm(last_h, final_norm, eps: opts[:rms_norm_eps])
    logits = Quantization.matmul(normed, lm_head) |> Nx.reshape({:auto})
    Nx.argmax(logits)
  end

  ## Multi-layer dedup graph (exercises GPU kernel-body, GPU host-dispatch, & CPU stage-tree dedup)

  defn repeated_4layer_mlp(x, {g0, w0a, w0b}, {g1, w1a, w1b}, {g2, w2a, w2b}, {g3, w3a, w3b}) do
    h0 = x + Nx.dot(Nx.sigmoid(Nx.dot(rms_norm(x, g0, eps: 1.0e-6), w0a)), w0b)
    h1 = h0 + Nx.dot(Nx.sigmoid(Nx.dot(rms_norm(h0, g1, eps: 1.0e-6), w1a)), w1b)
    h2 = h1 + Nx.dot(Nx.sigmoid(Nx.dot(rms_norm(h1, g2, eps: 1.0e-6), w2a)), w2b)
    h2 + Nx.dot(Nx.sigmoid(Nx.dot(rms_norm(h2, g3, eps: 1.0e-6), w3a)), w3b)
  end

  ## Symbolic dynamic dimensions

  defn dynamic_transformer_step(x, w, gamma) do
    n = rms_norm(x, gamma, eps: 1.0e-6)
    y = Nx.dot(n, w)
    softmax_last(y)
  end

  ## Control flow (:cond and :while with tuple-swap WAR hazard)

  defn control_flow_cond_and_while(a, b, flag) do
    init_a =
      cond do
        Nx.greater(flag, 0) -> Nx.add(a, b)
        Nx.equal(flag, 0) -> Nx.subtract(a, b)
        true -> Nx.multiply(a, b)
      end

    {final_a, final_b, _i} =
      while {x = init_a, y = b, i = Nx.tensor(0, type: :s64)}, Nx.less(i, 4) do
        {y, Nx.add(x, y), Nx.add(i, 1)}
      end

    Nx.add(final_a, final_b)
  end

  ## Custom ~MOJO kernel (scalars, in_place, zero_outputs, gpu_launch)

  defn custom_mojo_affine(x, alpha, beta) do
    n = Nx.size(x)

    mojo_kernel([x],
      scalars: [alpha, beta],
      output: Nx.template(Nx.shape(x), :f32),
      grid_dim: {:ceil_div, n, 256},
      block_dim: 256,
      dynamic_args: [n],
      zero_outputs: [0],
      gpu: ~MOJO"""
      def golden_affine_gpu(
          x: Pointer[Float32, MutAnyOrigin],
          dst: Pointer[Float32, MutAnyOrigin],
          alpha: Float32,
          beta: Float32,
          n: Int64,
      ):
          var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
          if idx < Int(n):
              dst[unsafe_offset=idx] = x[unsafe_offset=idx] * alpha + beta
      """,
      cpu: ~MOJO"""
      def golden_affine_cpu(
          x: Pointer[Float32, MutAnyOrigin],
          dst: Pointer[Float32, MutAnyOrigin],
          alpha: Float32,
          beta: Float32,
          n: Int64,
      ):
          for i in range(Int(n)):
              dst[unsafe_offset=i] = x[unsafe_offset=i] * alpha + beta
      """,
      fallback: fn x_in, a_in, b_in -> Nx.add(Nx.multiply(x_in, a_in), b_in) end
    )
  end

  defn standalone_gemm(a, b_nn, b_nt, bias, ba, bb) do
    y_nn = Nx.dot(a, b_nn)
    y_nt = Nx.dot(a, [1], b_nt, [1])
    y_fused = Nx.add(Nx.dot(a, b_nn), bias)
    y_bmm = Nx.dot(ba, [2], [0], bb, [1], [0])
    {y_nn, y_nt, y_fused, y_bmm}
  end
end

defmodule DarkFlameMaster.TestSupport.CodegenGolden do
  @moduledoc false

  alias DarkFlameMaster.{Backend, Codegen, Dynamic, Graph, Quantization}
  alias DarkFlameMaster.TestSupport.CodegenGolden.Fixtures

  @snapshot_wire_version "dfm_golden_snapshot_v2"
  @wire_entry_keys MapSet.new([
                     "id",
                     "kind",
                     "target",
                     "opts",
                     "l1_sha256",
                     "l2_sha256",
                     "l3_sha256",
                     "byte_size",
                     "stage_tags",
                     "mojo"
                   ])

  @all_stage_tags [
    :fused_elem,
    :view_alias,
    :rms_norm,
    :layer_norm,
    :cross_entropy_soft,
    :cross_entropy_idx,
    :rope,
    :qkv_post,
    :split_elem,
    :softmax,
    :flash_attention,
    :reduce,
    :arg_reduce,
    :custom_reduce,
    :window_reduce,
    :custom_window_reduce,
    :window_scatter,
    :sort,
    :cumulative_scan,
    :conv,
    :triangular_solve,
    :fft,
    :eigh,
    :svd,
    :cholesky,
    :lu,
    :solve,
    :determinant,
    :qr,
    :top_k,
    :weighted_combine,
    :quant_quantize,
    :quant_dequantize,
    :quant_matmul,
    :gather_quant_matmul,
    :dot,
    :dot_fused,
    :transpose,
    :slice,
    :put_slice,
    :reverse,
    :pad,
    :gather,
    :indexed_scatter,
    :concatenate,
    :cond,
    :while,
    :custom_kernel,
    :io_call,
    :runtime_call
  ]

  def all_stage_tags, do: @all_stage_tags

  def qw_template(out_features, in_features, bits, group_size, type \\ :f16) do
    packed_cols = div(in_features * bits, 32)
    groups = div(in_features, group_size)

    Quantization.new(
      Nx.template({out_features, packed_cols}, :u32),
      Nx.template({out_features, groups}, type),
      Nx.template({out_features, groups}, type),
      bits: bits,
      group_size: group_size,
      mode: :affine
    )
  end

  def moe_qw_template(num_experts, out_features, in_features, bits, group_size, type \\ :f16) do
    packed_cols = div(in_features * bits, 32)
    groups = div(in_features, group_size)

    Quantization.new(
      Nx.template({num_experts, out_features, packed_cols}, :u32),
      Nx.template({num_experts, out_features, groups}, type),
      Nx.template({num_experts, out_features, groups}, type),
      bits: bits,
      group_size: group_size,
      mode: :affine
    )
  end

  def qwen3_layer_weights_template(hidden, q_dim, kv_dim, head_dim, inter) do
    {
      Nx.template({hidden}, :f16),
      qw_template(q_dim + 2 * kv_dim, hidden, 4, 64, :f16),
      Nx.template({head_dim}, :f16),
      Nx.template({head_dim}, :f16),
      qw_template(hidden, q_dim, 4, 64, :f16),
      Nx.template({hidden}, :f16),
      qw_template(2 * inter, hidden, 4, 64, :f16),
      qw_template(hidden, inter, 4, 64, :f16)
    }
  end

  def eager_specs do
    [
      {:eager_fill_1d, {:fill_1d, {:f, 32}}},
      {:eager_unary, {:unary, :exp, {:f, 32}, {:f, 32}}},
      {:eager_unary_donate, {:unary_donate, :sin, {:f, 32}, {:f, 32}}},
      {:eager_binary_same, {:binary, :add, :same, {:f, 32}, {:f, 32}, {:f, 32}}},
      {:eager_binary_same_donate,
       {:binary, :multiply, :same_donate_lhs, {:f, 32}, {:f, 32}, {:f, 32}}},
      {:eager_binary_scalar_rhs, {:binary, :add, :scalar_rhs, {:f, 32}, {:f, 32}, {:f, 32}}},
      {:eager_binary_scalar_lhs, {:binary, :subtract, :scalar_lhs, {:f, 32}, {:f, 32}, {:f, 32}}},
      {:eager_binary_bcast3d_rhs, {:binary, :add, :bcast3d_rhs, {:f, 32}, {:f, 32}, {:f, 32}}},
      {:eager_binary_bcast3d_lhs,
       {:binary, :multiply, :bcast3d_lhs, {:f, 32}, {:f, 32}, {:f, 32}}},
      {:eager_binary_outer_bcast, {:binary, :add, :outer_bcast, {:f, 32}, {:f, 32}, {:f, 32}}},
      {:eager_binary_outer_bcast_rev,
       {:binary, :subtract, :outer_bcast_rev, {:f, 32}, {:f, 32}, {:f, 32}}},
      {:eager_clip, {:clip, {:f, 32}, {:f, 32}, {:f, 32}, {:f, 32}}},
      {:eager_clip_donate, {:clip_donate, {:f, 32}, {:f, 32}, {:f, 32}, {:f, 32}}},
      {:eager_select, {:select, {:vec, :vec, :scalar}, {:u, 8}, {:f, 32}, {:f, 32}, {:f, 32}}},
      {:eager_slice_3d, {:slice_3d, {:f, 32}}},
      {:eager_concat_3d, {:concat_3d, {:f, 32}}},
      {:eager_reverse_3d, {:reverse_3d, {:f, 32}}},
      {:eager_cumscan_3d_sum, {:cumulative_scan_3d, :sum, {:f, 32}, false}},
      {:eager_cumscan_3d_max_rev, {:cumulative_scan_3d, :max, {:s, 64}, true}},
      {:eager_transpose_2d, {:transpose, [1, 0], {:f, 32}}},
      {:eager_transpose_3d, {:transpose, [0, 2, 1], {:f, 16}}},
      {:eager_reduce_1d_sum, {:reduce_1d, :sum, {:f, 32}, {:f, 32}}},
      {:eager_reduce_1d_s64_max, {:reduce_1d, :reduce_max, {:s, 64}, {:s, 64}}},
      {:eager_reduce_3d_min, {:reduce_3d, :reduce_min, {:f, 32}, {:f, 32}}},
      {:eager_arg_reduce_1d, {:arg_reduce_1d, :argmax, {:f, 32}, {:s, 64}, :low}},
      {:eager_arg_reduce_3d, {:arg_reduce_3d, :argmin, {:f, 32}, {:s, 64}, :high}},
      {:eager_sort_3d, {:sort_3d, :sort, {:f, 32}, {:f, 32}, :asc, true}},
      {:eager_dot_1d, {:dot, :dot_1d, {:f, 32}}},
      {:eager_dot_2d_nn, {:dot, :dot_2d_nn, {:f, 32}}},
      {:eager_dot_2d_nt, {:dot, :dot_2d_nt, {:f, 16}}},
      {:eager_dot_2d_tn, {:dot, :dot_2d_tn, {:bf, 16}}},
      {:eager_dot_3d_nn, {:dot, :dot_3d_nn, {:f, 32}}},
      {:eager_dot_3d_nt, {:dot, :dot_3d_nt, {:f, 32}}},
      {:eager_dot_3d_tn, {:dot, :dot_3d_tn, {:f, 32}}},
      {:eager_fft, {:fft, :fft, {:f, 32}, {:c, 64}, 1.0e-7}},
      {:eager_eigh, {:eigh, {:f, 32}, {:f, 32}, {:f, 32}, 100, 1.0e-6}}
    ]
  end

  def defn_cases do
    qwen_opts = [
      num_attention_heads: 4,
      num_key_value_heads: 2,
      head_dim: 64,
      rms_norm_eps: 1.0e-6,
      attn_scale: 1.0 / :math.sqrt(64)
    ]

    qwen_w = qwen3_layer_weights_template(256, 256, 128, 64, 512)

    mlp_layer = fn ->
      {
        Nx.template({64}, :f32),
        Nx.template({64, 128}, :f32),
        Nx.template({128, 64}, :f32)
      }
    end

    [
      %{
        id: :elem_multi_out,
        fun: &Fixtures.elem_multi_out/2,
        args: [Nx.template({4, 16}, :f32), Nx.template({4, 16}, :f32)],
        targets: [:cpu, :gpu]
      },
      %{
        id: :reduce_and_window,
        fun: &Fixtures.reduce_and_window/2,
        args: [Nx.template({4, 16}, :f32), Nx.template({8}, :s64)],
        targets: [:cpu, :gpu]
      },
      %{
        id: :window_scatter_op,
        fun: &Fixtures.window_scatter_op/2,
        args: [Nx.template({4, 8}, :f32), Nx.template({4, 4}, :f32)],
        targets: [:cpu, :gpu]
      },
      %{
        id: :sort_and_scans,
        fun: &Fixtures.sort_and_scans/2,
        args: [Nx.template({2, 64}, :f32), Nx.template({2, 32}, :f16)],
        targets: [:cpu, :gpu]
      },
      %{
        id: :indexing_ops,
        fun: &Fixtures.indexing_ops/5,
        args: [
          Nx.template({8, 16}, :f32),
          Nx.template({4}, :s64),
          Nx.template({4, 16}, :f32),
          Nx.template({4, 16}, :f32),
          Nx.template({}, :s64)
        ],
        targets: [:cpu, :gpu]
      },
      %{
        id: :conv_forward_and_bwd,
        fun: &Fixtures.conv_forward_and_bwd/6,
        args: [
          Nx.template({2, 4, 8, 8}, :f32),
          Nx.template({8, 4, 3, 3}, :f32),
          Nx.template({2, 4, 8, 8}, :f32),
          Nx.template({4, 1, 3, 3}, :f32),
          Nx.template({2, 4, 8, 8}, :f32),
          Nx.template({6, 2, 3, 3}, :f32)
        ],
        targets: [:cpu, :gpu]
      },
      %{
        id: :linalg_and_fft_ops,
        fun: &Fixtures.linalg_and_fft_ops/5,
        args: [
          Nx.template({8, 8}, :f32),
          Nx.template({8, 8}, :f32),
          Nx.template({8, 4}, :f32),
          Nx.template({2, 16}, :f32),
          Nx.template({2, 13}, :f32)
        ],
        targets: [:cpu, :gpu]
      },
      %{
        id: :norms_and_dot_fused,
        fun: &Fixtures.norms_and_dot_fused/7,
        args: [
          Nx.template({4, 64}, :f32),
          Nx.template({64}, :f32),
          Nx.template({64}, :f32),
          Nx.template({4, 64}, :f32),
          Nx.template({32, 64}, :f32),
          Nx.template({64, 32}, :f32),
          Nx.template({32}, :f32)
        ],
        targets: [:cpu, :gpu],
        cpu_opts_matrix: [[], [fuse_matmul_epilogue: true]]
      },
      %{
        id: :ce_soft_op,
        fun: &Fixtures.ce_soft_op/2,
        args: [Nx.template({4, 64}, :f32), Nx.template({4, 64}, :f32)],
        targets: [:cpu, :gpu]
      },
      %{
        id: :ce_idx_op,
        fun: &Fixtures.ce_idx_op/2,
        args: [Nx.template({16, 128}, :f32), Nx.template({16}, :s32)],
        targets: [:cpu, :gpu]
      },
      %{
        id: :conv_gpu_helpers_fixture,
        fun: &Fixtures.conv_gpu_helpers_fixture/8,
        args: [
          Nx.template({2, 16, 16, 16}, :f16),
          Nx.template({3, 3, 16, 32}, :f16),
          Nx.template({2, 16, 16, 16}, :f16),
          Nx.template({16, 1, 3, 3}, :f16),
          Nx.template({2, 16, 16, 16}, :f16),
          Nx.template({16, 4, 3, 3}, :f16),
          Nx.template({2, 16, 16, 16}, :f16),
          Nx.template({32, 16, 3, 3}, :f16)
        ],
        targets: [:gpu]
      },
      %{
        id: :fp8_all_conversions_gemm,
        fun: &Fixtures.fp8_all_conversions_gemm/4,
        args: [
          Nx.template({64, 64}, :f8),
          Nx.template({64, 64}, :f8),
          Nx.template({64, 64}, :f8_e4m3fn),
          Nx.template({64, 64}, :f8_e4m3fn)
        ],
        targets: [:gpu],
        gpu_opts_matrix: [[allow_tf32: true], [allow_tf32: false]]
      },
      %{
        id: :extra_gpu_helpers_fixture,
        fun: &Fixtures.extra_gpu_helpers_fixture/16,
        args: [
          Nx.template({1, 4, 64, 64}, :f16),
          Nx.template({1, 4, 64, 64}, :f16),
          Nx.template({1, 4, 64, 64}, :f16),
          Nx.template({1, 4, 1, 64}, :f16),
          Nx.template({1, 4, 8192, 64}, :f16),
          Nx.template({1, 4, 8192, 64}, :f16),
          Nx.template({1, 1, 1, 8192}, :u8),
          Nx.template({4, 16, 16, 16}, :f16),
          Nx.template({32, 16, 3, 3}, :f16),
          Nx.template({1, 256}, :f16),
          Nx.template({32, 256}, :f16),
          Nx.template({48, 256}, :f16),
          Nx.template({256, 32}, :f16),
          moe_qw_template(32, 256, 256, 4, 64, :f16),
          Nx.template({64, 2048}, :f16),
          qw_template(16384, 2048, 4, 64, :f16)
        ],
        targets: [:gpu],
        gpu_opts_matrix: [[apple_metal4_mma: true], [apple_metal4_mma: false]]
      },
      %{
        id: :dyn_batch_f16_conv_bwd,
        fun: &Fixtures.dyn_batch_f16_conv_bwd/2,
        args: [
          DarkFlameMaster.dyn({:n, 16, 16, 16}, :f16),
          Nx.template({32, 16, 3, 3}, :f16)
        ],
        targets: [:gpu]
      },
      %{
        id: :flash_bhsd_and_splitk_decode,
        fun: &Fixtures.flash_bhsd_and_splitk_decode/7,
        args: [
          Nx.template({1, 4, 64, 64}, :f16),
          Nx.template({1, 4, 64, 64}, :f16),
          Nx.template({1, 4, 64, 64}, :f16),
          Nx.template({1, 4, 1, 64}, :f16),
          Nx.template({1, 4, 2048, 64}, :f16),
          Nx.template({1, 4, 2048, 64}, :f16),
          Nx.template({1, 1, 1, 2048}, :u8)
        ],
        targets: [:gpu]
      },
      %{
        id: :moe_sparse_bm32_and_small_n_router,
        fun: &Fixtures.moe_sparse_bm32_and_small_n_router/5,
        args: [
          Nx.template({16, 256}, :f16),
          Nx.template({256, 32}, :f16),
          moe_qw_template(32, 256, 256, 4, 64, :f16),
          qw_template(4096, 256, 4, 64, :f16),
          Nx.template({64, 256}, :f16)
        ],
        targets: [:gpu],
        gpu_opts_matrix: [[apple_metal4_mma: true], [apple_metal4_mma: false]]
      },
      %{
        id: :rope_standalone_op,
        fun: &Fixtures.rope_standalone_op/3,
        args: [
          Nx.template({1, 16, 4, 64}, :f32),
          Nx.template({1, 16, 1, 32}, :f32),
          Nx.template({1, 16, 1, 32}, :f32)
        ],
        targets: [:cpu, :gpu]
      },
      %{
        id: :dense_fp8_bf16_gemm,
        fun: &Fixtures.dense_fp8_bf16_gemm/6,
        args: [
          Nx.template({16, 64}, :f8_e4m3fn),
          Nx.template({64, 32}, :f8_e4m3fn),
          Nx.template({16, 64}, :bf16),
          Nx.template({64, 32}, :bf16),
          Nx.template({16, 64}, :f32),
          Nx.template({32, 64}, :f32)
        ],
        targets: [:cpu, :gpu],
        gpu_opts_matrix: [[allow_tf32: true], [allow_tf32: false]]
      },
      %{
        id: :quant_dense_ops,
        fun: &Fixtures.quant_dense_ops/5,
        args: [
          Nx.template({1, 256}, :f16),
          Nx.template({128, 256}, :f16),
          qw_template(128, 256, 4, 64, :f16),
          qw_template(128, 256, 8, 64, :f16),
          Nx.template({1, 128}, :f16)
        ],
        targets: [:cpu, :gpu],
        gpu_opts_matrix: [[apple_metal4_mma: true], [apple_metal4_mma: false]]
      },
      %{
        id: :moe_router_and_gather_qmm_decode,
        fun: &Fixtures.moe_router_and_gather_qmm/6,
        args: [
          Nx.template({1, 256}, :f16),
          Nx.template({256, 8}, :f16),
          moe_qw_template(8, 256, 256, 4, 64, :f16),
          moe_qw_template(8, 256, 256, 4, 64, :f16),
          moe_qw_template(8, 256, 256, 8, 64, :f16),
          Nx.template({1, 256}, :f16)
        ],
        targets: [:cpu, :gpu],
        gpu_opts_matrix: [[apple_metal4_mma: true], [apple_metal4_mma: false]]
      },
      %{
        id: :moe_router_and_gather_qmm_prefill,
        fun: &Fixtures.moe_router_and_gather_qmm/6,
        args: [
          Nx.template({64, 256}, :f16),
          Nx.template({256, 8}, :f16),
          moe_qw_template(8, 256, 256, 4, 64, :f16),
          moe_qw_template(8, 256, 256, 4, 64, :f16),
          moe_qw_template(8, 256, 256, 8, 64, :f16),
          Nx.template({64, 256}, :f16)
        ],
        targets: [:gpu],
        gpu_opts_matrix: [[apple_metal4_mma: true], [apple_metal4_mma: false]]
      },
      %{
        id: :qwen3_prefill,
        fun: fn h, kc, vc, c, s, w -> Fixtures.qwen3_prefill(h, kc, vc, c, s, w, qwen_opts) end,
        args: [
          Nx.template({1, 64, 256}, :f16),
          Nx.template({1, 256, 2, 64}, :f16),
          Nx.template({1, 256, 2, 64}, :f16),
          Nx.template({1, 64, 1, 32}, :f16),
          Nx.template({1, 64, 1, 32}, :f16),
          qwen_w
        ],
        targets: [:cpu, :gpu],
        gpu_opts_matrix: [[apple_metal4_mma: true], [apple_metal4_mma: false]]
      },
      %{
        id: :qwen3_decode,
        fun: fn h, kc, vc, pos, c, s, vm, w ->
          Fixtures.qwen3_decode(h, kc, vc, pos, c, s, vm, w, qwen_opts)
        end,
        args: [
          Nx.template({1, 1, 256}, :f16),
          Nx.template({1, 256, 2, 64}, :f16),
          Nx.template({1, 256, 2, 64}, :f16),
          Nx.template({}, :s64),
          Nx.template({1, 1, 1, 32}, :f16),
          Nx.template({1, 1, 1, 32}, :f16),
          Nx.template({1, 1, 1, 1, 256}, :u8),
          qwen_w
        ],
        targets: [:cpu, :gpu],
        gpu_opts_matrix: [[apple_metal4_mma: true], [apple_metal4_mma: false]]
      },
      %{
        id: :qwen3_lm_head,
        fun: fn h, fn_w, lm_w -> Fixtures.qwen3_lm_head(h, fn_w, lm_w, qwen_opts) end,
        args: [
          Nx.template({1, 1, 256}, :f16),
          Nx.template({256}, :f16),
          qw_template(1024, 256, 4, 64, :f16)
        ],
        targets: [:cpu, :gpu]
      },
      %{
        id: :repeated_4layer_mlp_dedup,
        fun: &Fixtures.repeated_4layer_mlp/5,
        args: [
          Nx.template({8, 64}, :f32),
          mlp_layer.(),
          mlp_layer.(),
          mlp_layer.(),
          mlp_layer.()
        ],
        targets: [:cpu, :gpu]
      },
      %{
        id: :dynamic_transformer_step,
        fun: &Fixtures.dynamic_transformer_step/3,
        args: [
          DarkFlameMaster.dyn({:b, :s, 64}, :f32),
          Nx.template({64, 64}, :f32),
          Nx.template({64}, :f32)
        ],
        targets: [:cpu, :gpu]
      },
      %{
        id: :control_flow_cond_and_while,
        fun: &Fixtures.control_flow_cond_and_while/3,
        args: [
          Nx.template({4, 8}, :f32),
          Nx.template({4, 8}, :f32),
          Nx.template({}, :s64)
        ],
        targets: [:cpu, :gpu]
      },
      %{
        id: :custom_mojo_affine,
        fun: &Fixtures.custom_mojo_affine/3,
        args: [
          DarkFlameMaster.dyn({:n}, :f32),
          Nx.template({}, :f32),
          Nx.template({}, :f32)
        ],
        targets: [:cpu, :gpu]
      },
      %{
        id: :standalone_gemm,
        fun: &Fixtures.standalone_gemm/6,
        args: [
          Nx.template({16, 32}, :f32),
          Nx.template({32, 24}, :f32),
          Nx.template({24, 32}, :f32),
          Nx.template({24}, :f32),
          Nx.template({2, 8, 16}, :f32),
          Nx.template({2, 16, 12}, :f32)
        ],
        targets: [:cpu],
        extra_opts: [standalone_gemm: true, fuse_matmul_epilogue: true]
      }
    ]
  end

  def all_case_descriptors do
    eager =
      for {id, spec} <- eager_specs(), target <- [:cpu, :gpu] do
        %{
          id: :"#{id}_#{target}",
          kind: :eager,
          spec: spec,
          target: target,
          opts: [device: target]
        }
      end

    defns =
      Enum.flat_map(defn_cases(), fn c ->
        Enum.flat_map(c.targets, fn target ->
          matrix_key = if target == :gpu, do: :gpu_opts_matrix, else: :cpu_opts_matrix

          case Map.get(c, matrix_key) do
            matrix when is_list(matrix) ->
              Enum.with_index(matrix)
              |> Enum.map(fn {extra_opts, idx} ->
                %{
                  id: :"#{c.id}_#{target}_m#{idx}",
                  kind: :defn,
                  fun: c.fun,
                  args: c.args,
                  target: target,
                  opts: Keyword.merge([device: target], extra_opts)
                }
              end)

            _ ->
              [
                %{
                  id: :"#{c.id}_#{target}",
                  kind: :defn,
                  fun: c.fun,
                  args: c.args,
                  target: target,
                  opts: Keyword.merge([device: target], Map.get(c, :extra_opts, []))
                }
              ]
          end
        end)
      end)

    eager ++ defns
  end

  def evaluate_case(%{kind: :eager, id: id, spec: spec, target: target, opts: opts}) do
    mojo = Backend.eager_spec_to_mojo(spec, target)

    %{
      id: id,
      kind: :eager,
      target: target,
      opts: opts,
      l1_sha256: nil,
      l2_sha256: nil,
      l3_sha256: sha256_hex(mojo),
      byte_size: byte_size(mojo),
      stage_tags: [],
      mojo: mojo
    }
  end

  def evaluate_case(%{kind: :defn, id: id, fun: fun, args: args, target: target, opts: opts}) do
    norm_opts = Dynamic.normalize_opts!(opts)
    {graph, _schema} = Dynamic.build_graph(fun, args, norm_opts)
    {canonical_graph, _ref_map} = canonicalize_refs(graph, %{})
    l1_sha = sha256_hex(:erlang.term_to_binary(canonical_graph, [:deterministic]))

    l2_sha =
      if target == :gpu do
        layout = Codegen.GPU.scratch_layout(graph, norm_opts)
        sha256_hex(:erlang.term_to_binary(layout, [:deterministic]))
      else
        nil
      end

    mojo = Codegen.generate(graph, norm_opts)
    tags = graph |> Graph.all_stages() |> Enum.map(&elem(&1, 0)) |> Enum.uniq()

    %{
      id: id,
      kind: :defn,
      target: target,
      opts: opts,
      l1_sha256: l1_sha,
      l2_sha256: l2_sha,
      l3_sha256: sha256_hex(mojo),
      byte_size: byte_size(mojo),
      stage_tags: tags,
      mojo: mojo
    }
  end

  def snapshot_all do
    Enum.map(all_case_descriptors(), &evaluate_case/1)
  end

  def write_snapshot!(path) do
    snap = snapshot_all()
    write_snapshot_entries!(path, snap)
    snap
  end

  def write_snapshot_entries!(path, entries) when is_list(entries) do
    {encoded_rev, _seen} =
      reduce_proper_list!(entries, {[], MapSet.new()}, "snapshot entries", fn entry,
                                                                              {acc, seen} ->
        {norm_id, encoded} = encode_snapshot_entry!(entry)

        if MapSet.member?(seen, norm_id) do
          raise ArgumentError,
                "duplicate or colliding case ID in golden snapshot: #{inspect(entry.id)} (normalized #{inspect(norm_id)})"
        end

        {[encoded | acc], MapSet.put(seen, norm_id)}
      end)

    wire = {@snapshot_wire_version, Enum.reverse(encoded_rev)}
    File.mkdir_p!(Path.dirname(path))
    File.write!(path, :erlang.term_to_binary(wire, [:deterministic]))
    :ok
  end

  def write_snapshot_entries!(_path, entries) do
    raise ArgumentError,
          "expected a list of golden snapshot entries, got: #{inspect(entries)}"
  end

  def read_snapshot!(path) do
    bin = File.read!(path)

    {decoded, used} =
      try do
        :erlang.binary_to_term(bin, [:safe, :used])
      rescue
        e in ArgumentError ->
          reraise ArgumentError,
                  "failed to safely decode golden snapshot #{inspect(path)}: #{Exception.message(e)}",
                  __STACKTRACE__
      end

    if used != byte_size(bin) do
      raise ArgumentError,
            "trailing bytes in golden snapshot #{inspect(path)}: decoded #{used} of #{byte_size(bin)} bytes"
    end

    decode_snapshot_payload(decoded)
  end

  defp encode_snapshot_entry!(entry) when is_map(entry) do
    id = fetch_entry_field!(entry, :id)
    norm_id = normalize_case_id!(id)
    kind = encode_atom_tag!(fetch_entry_field!(entry, :kind), "kind")
    target = encode_atom_tag!(fetch_entry_field!(entry, :target), "target")

    opts =
      encode_proper_list!(fetch_entry_field!(entry, :opts), "opts", fn
        {k, v} ->
          {encode_atom_tag!(k, "option key"), encode_opt_value!(v)}

        other ->
          raise ArgumentError,
                "invalid option pair in golden snapshot (expected {key, value}): #{inspect(other)}"
      end)

    l1_sha = encode_optional_sha256!(fetch_entry_field!(entry, :l1_sha256), "l1_sha256")
    l2_sha = encode_optional_sha256!(fetch_entry_field!(entry, :l2_sha256), "l2_sha256")
    l3_sha = encode_required_sha256!(fetch_entry_field!(entry, :l3_sha256), "l3_sha256")
    bs = encode_non_neg_int!(fetch_entry_field!(entry, :byte_size), "byte_size")

    stage_tags =
      encode_proper_list!(fetch_entry_field!(entry, :stage_tags), "stage_tags", fn tag ->
        encode_atom_tag!(tag, "stage_tag")
      end)

    mojo = encode_binary!(fetch_entry_field!(entry, :mojo), "mojo")

    if bs != byte_size(mojo) do
      raise ArgumentError,
            "mismatched byte_size for golden snapshot entry #{inspect(id)}: expected #{byte_size(mojo)}, got #{bs}"
    end

    computed_l3_sha = sha256_hex(mojo)

    if l3_sha != computed_l3_sha do
      raise ArgumentError,
            "mismatched l3_sha256 digest for golden snapshot entry #{inspect(id)}: expected #{computed_l3_sha}, got #{l3_sha}"
    end

    encoded = %{
      "id" => norm_id,
      "kind" => kind,
      "target" => target,
      "opts" => opts,
      "l1_sha256" => l1_sha,
      "l2_sha256" => l2_sha,
      "l3_sha256" => l3_sha,
      "byte_size" => bs,
      "stage_tags" => stage_tags,
      "mojo" => mojo
    }

    {norm_id, encoded}
  end

  defp encode_snapshot_entry!(other) do
    raise ArgumentError, "invalid golden snapshot entry (expected map): #{inspect(other)}"
  end

  defp normalize_case_id!(id) when is_atom(id) and not is_nil(id) and not is_boolean(id) do
    s = Atom.to_string(id)

    if valid_tag_string?(s) do
      s
    else
      raise ArgumentError, "invalid empty case ID in golden snapshot"
    end
  end

  defp normalize_case_id!(id) when is_binary(id) do
    if valid_tag_string?(id) do
      id
    else
      raise ArgumentError,
            "invalid case ID in golden snapshot (expected non-empty UTF-8 <= 255 codepoints, not nil/true/false): #{inspect(id)}"
    end
  end

  defp normalize_case_id!(id) do
    raise ArgumentError,
          "invalid case ID in golden snapshot (expected non-empty atom or binary): #{inspect(id)}"
  end

  defp encode_atom_tag!(v, _field) when is_atom(v) and not is_nil(v) and not is_boolean(v) do
    s = Atom.to_string(v)

    if valid_tag_string?(s) do
      s
    else
      raise ArgumentError, "invalid empty atom tag in golden snapshot"
    end
  end

  defp encode_atom_tag!({:__dfm_uninterned_atom__, s} = wrapped, field) when is_binary(s) do
    if valid_tag_string?(s) do
      s
    else
      raise ArgumentError,
            "invalid #{field} in golden snapshot (expected non-empty UTF-8 <= 255 codepoints, not nil/true/false): #{inspect(wrapped)}"
    end
  end

  defp encode_atom_tag!(v, field) do
    raise ArgumentError,
          "invalid #{field} in golden snapshot (expected non-nil, non-boolean atom): #{inspect(v)}"
  end

  defp valid_atom_name?(s) when is_binary(s) do
    byte_size(s) <= 1020 and s not in ["nil", "true", "false"] and
      valid_utf8_max_codepoints?(s, 255)
  end

  defp valid_atom_name?(_), do: false

  defp valid_utf8_max_codepoints?(<<>>, _rem), do: true
  defp valid_utf8_max_codepoints?(_, 0), do: false

  defp valid_utf8_max_codepoints?(<<_cp::utf8, rest::binary>>, rem),
    do: valid_utf8_max_codepoints?(rest, rem - 1)

  defp valid_utf8_max_codepoints?(_invalid, _rem), do: false

  defp valid_tag_string?(s) when is_binary(s) do
    byte_size(s) > 0 and valid_atom_name?(s)
  end

  defp valid_tag_string?(_), do: false

  defp encode_optional_sha256!(nil, _field), do: ""
  defp encode_optional_sha256!(v, field), do: encode_required_sha256!(v, field)

  defp encode_required_sha256!(v, field) do
    if valid_sha256_hex?(v) do
      v
    else
      raise ArgumentError,
            "invalid #{field} digest in golden snapshot (expected 64-char lowercase hex): #{inspect(v)}"
    end
  end

  defp encode_non_neg_int!(v, _field) when is_integer(v) and v >= 0, do: v

  defp encode_non_neg_int!(v, field) do
    raise ArgumentError,
          "invalid #{field} in golden snapshot (expected non-negative integer): #{inspect(v)}"
  end

  defp encode_binary!(v, _field) when is_binary(v), do: v

  defp encode_binary!(v, field) do
    raise ArgumentError, "invalid #{field} in golden snapshot (expected binary): #{inspect(v)}"
  end

  defp encode_opt_value!(nil), do: {"nil", 0}
  defp encode_opt_value!(true), do: {"bool", 1}
  defp encode_opt_value!(false), do: {"bool", 0}
  defp encode_opt_value!(v) when is_atom(v), do: {"atom", Atom.to_string(v)}

  defp encode_opt_value!({:__dfm_uninterned_atom__, s} = wrapped) do
    if is_binary(s) and valid_atom_name?(s) do
      {"atom", s}
    else
      raise ArgumentError,
            "invalid uninterned atom wrapper in golden snapshot: #{inspect(wrapped)}"
    end
  end

  defp encode_opt_value!(v) when is_integer(v), do: {"int", v}
  defp encode_opt_value!(v) when is_float(v), do: {"float", <<v::float-64>>}
  defp encode_opt_value!(v) when is_binary(v), do: {"bin", v}

  defp encode_opt_value!(v) when is_list(v) do
    {"list", encode_proper_list!(v, "option list", &encode_opt_value!/1)}
  end

  defp encode_opt_value!(v) when is_tuple(v) do
    encoded_elems = v |> Tuple.to_list() |> Enum.map(&encode_opt_value!/1)

    case encoded_elems do
      [{"atom", "__dfm_uninterned_atom__"}, _] ->
        raise ArgumentError,
              "unsupported reserved uninterned atom tuple in golden snapshot: #{inspect(v)}"

      _ ->
        {"tuple", encoded_elems}
    end
  end

  defp encode_opt_value!(%{__struct__: _} = v) do
    raise ArgumentError, "unsupported struct option value in golden snapshot: #{inspect(v)}"
  end

  defp encode_opt_value!(v) when is_map(v) do
    {pairs_rev, _seen_keys} =
      v
      |> Map.to_list()
      |> Enum.reduce({[], MapSet.new()}, fn {k, val}, {acc, seen_keys} ->
        ek = encode_opt_value!(k)

        if ek === {"atom", "__struct__"} do
          raise ArgumentError,
                "unsupported :__struct__ key in option map in golden snapshot: #{inspect(k)}"
        end

        if MapSet.member?(seen_keys, ek) do
          raise ArgumentError,
                "colliding encoded option map key in golden snapshot: #{inspect(k)}"
        end

        ev = encode_opt_value!(val)
        {[{ek, ev} | acc], MapSet.put(seen_keys, ek)}
      end)

    {"map", Enum.sort(pairs_rev)}
  end

  defp encode_opt_value!(v) do
    raise ArgumentError, "unsupported option value in golden snapshot: #{inspect(v)}"
  end

  defp decode_snapshot_payload({@snapshot_wire_version, entries}) when is_list(entries) do
    known_ids =
      Map.new(all_case_descriptors(), fn desc -> {Atom.to_string(desc.id), desc.id} end)

    known_tags = Map.new(@all_stage_tags, fn tag -> {Atom.to_string(tag), tag} end)

    {decoded_rev, _seen} =
      reduce_proper_list!(entries, {[], MapSet.new()}, "snapshot entries", fn entry,
                                                                              {acc, seen} ->
        {raw_id, decoded_entry} = decode_snapshot_entry!(entry, known_ids, known_tags)

        if MapSet.member?(seen, raw_id) do
          raise ArgumentError,
                "duplicate case ID in decoded golden snapshot: #{inspect(raw_id)}"
        end

        {[decoded_entry | acc], MapSet.put(seen, raw_id)}
      end)

    Enum.reverse(decoded_rev)
  end

  defp decode_snapshot_payload(other) do
    raise ArgumentError,
          "invalid or unsupported golden snapshot payload (expected #{@snapshot_wire_version}): #{inspect(other)}"
  end

  defp decode_snapshot_entry!(entry, known_ids, known_tags) when is_map(entry) do
    extra_keys =
      entry
      |> Map.keys()
      |> Enum.reject(&MapSet.member?(@wire_entry_keys, &1))

    if extra_keys != [] do
      raise ArgumentError,
            "unexpected keys in decoded golden snapshot entry: #{inspect(extra_keys)}"
    end

    raw_id = decode_tag_string!(fetch_wire_field!(entry, "id"), "id")
    raw_kind = decode_tag_string!(fetch_wire_field!(entry, "kind"), "kind")
    raw_target = decode_tag_string!(fetch_wire_field!(entry, "target"), "target")

    raw_opts = fetch_wire_field!(entry, "opts")

    opts =
      encode_proper_list!(raw_opts, "opts", fn
        {k, v} ->
          key_str = decode_tag_string!(k, "option key")
          {decode_existing_atom_or_uninterned(key_str), decode_opt_value!(v)}

        other ->
          raise ArgumentError,
                "invalid option entry in decoded golden snapshot (expected {key, value}): #{inspect(other)}"
      end)

    l1_sha = decode_optional_sha256!(fetch_wire_field!(entry, "l1_sha256"), "l1_sha256")
    l2_sha = decode_optional_sha256!(fetch_wire_field!(entry, "l2_sha256"), "l2_sha256")
    l3_sha = decode_required_sha256!(fetch_wire_field!(entry, "l3_sha256"), "l3_sha256")
    bs = encode_non_neg_int!(fetch_wire_field!(entry, "byte_size"), "byte_size")

    stage_tags =
      encode_proper_list!(fetch_wire_field!(entry, "stage_tags"), "stage_tags", fn tag ->
        tag_str = decode_tag_string!(tag, "stage_tag")

        case Map.fetch(known_tags, tag_str) do
          {:ok, known_tag} -> known_tag
          :error -> decode_existing_atom_or_uninterned(tag_str)
        end
      end)

    mojo = encode_binary!(fetch_wire_field!(entry, "mojo"), "mojo")

    if bs != byte_size(mojo) do
      raise ArgumentError,
            "mismatched byte_size in decoded golden snapshot entry #{inspect(raw_id)}: expected #{byte_size(mojo)}, got #{bs}"
    end

    computed_l3_sha = sha256_hex(mojo)

    if l3_sha != computed_l3_sha do
      raise ArgumentError,
            "mismatched l3_sha256 digest in decoded golden snapshot entry #{inspect(raw_id)}: expected #{computed_l3_sha}, got #{l3_sha}"
    end

    decoded = %{
      id: Map.get(known_ids, raw_id, raw_id),
      kind: decode_existing_atom_or_uninterned(raw_kind),
      target: decode_existing_atom_or_uninterned(raw_target),
      opts: opts,
      l1_sha256: l1_sha,
      l2_sha256: l2_sha,
      l3_sha256: l3_sha,
      byte_size: bs,
      stage_tags: stage_tags,
      mojo: mojo
    }

    {raw_id, decoded}
  end

  defp decode_snapshot_entry!(other, _known_ids, _known_tags) do
    raise ArgumentError,
          "invalid entry in decoded golden snapshot (expected map): #{inspect(other)}"
  end

  defp decode_tag_string!(s, field) do
    if valid_tag_string?(s) do
      s
    else
      raise ArgumentError,
            "invalid #{field} in decoded golden snapshot (expected non-empty UTF-8 <= 255 codepoints, not nil/true/false): #{inspect(s)}"
    end
  end

  defp decode_optional_sha256!("", _field), do: nil
  defp decode_optional_sha256!(v, field), do: decode_required_sha256!(v, field)

  defp decode_required_sha256!(v, field) do
    if valid_sha256_hex?(v) do
      v
    else
      raise ArgumentError,
            "invalid #{field} digest in decoded golden snapshot (expected 64-char lowercase hex): #{inspect(v)}"
    end
  end

  defp decode_existing_atom_or_uninterned(val) when is_binary(val) do
    String.to_existing_atom(val)
  rescue
    ArgumentError -> {:__dfm_uninterned_atom__, val}
  end

  defp decode_opt_value!({"nil", 0}), do: nil
  defp decode_opt_value!({"bool", 1}), do: true
  defp decode_opt_value!({"bool", 0}), do: false

  defp decode_opt_value!({"atom", s}) when is_binary(s) do
    if valid_atom_name?(s) do
      decode_existing_atom_or_uninterned(s)
    else
      raise ArgumentError,
            "invalid encoded atom option value in decoded golden snapshot: #{inspect(s)}"
    end
  end

  defp decode_opt_value!({"int", n}) when is_integer(n), do: n
  defp decode_opt_value!({"float", <<f::float-64>>}), do: f
  defp decode_opt_value!({"bin", b}) when is_binary(b), do: b

  defp decode_opt_value!({"list", items}) when is_list(items) do
    encode_proper_list!(items, "option list", &decode_opt_value!/1)
  end

  defp decode_opt_value!({"tuple", items}) when is_list(items) do
    tuple =
      items
      |> encode_proper_list!("option tuple", &decode_opt_value!/1)
      |> List.to_tuple()

    case tuple do
      {:__dfm_uninterned_atom__, _} ->
        raise ArgumentError,
              "unsupported reserved uninterned atom tuple in decoded golden snapshot: #{inspect(tuple)}"

      _ ->
        tuple
    end
  end

  defp decode_opt_value!({"map", pairs}) when is_list(pairs) do
    reduce_proper_list!(pairs, %{}, "option map", fn
      {ek, ev}, acc ->
        k = decode_opt_value!(ek)
        v = decode_opt_value!(ev)

        if k === :__struct__ or k === {:__dfm_uninterned_atom__, "__struct__"} do
          raise ArgumentError,
                "unsupported :__struct__ key in decoded option map in golden snapshot"
        end

        if Map.has_key?(acc, k) do
          raise ArgumentError,
                "duplicate decoded option map key in golden snapshot: #{inspect(k)}"
        end

        Map.put(acc, k, v)

      other, _acc ->
        raise ArgumentError,
              "invalid option map pair in decoded golden snapshot: #{inspect(other)}"
    end)
  end

  defp decode_opt_value!(other) do
    raise ArgumentError,
          "invalid encoded option value in decoded golden snapshot: #{inspect(other)}"
  end

  defp fetch_entry_field!(map, key) do
    case Map.fetch(map, key) do
      {:ok, val} ->
        val

      :error ->
        raise ArgumentError, "missing #{inspect(key)} field in golden snapshot entry"
    end
  end

  defp fetch_wire_field!(map, key) do
    case Map.fetch(map, key) do
      {:ok, val} ->
        val

      :error ->
        raise ArgumentError, "missing #{inspect(key)} field in decoded golden snapshot entry"
    end
  end

  defp valid_sha256_hex?(s) when is_binary(s) and byte_size(s) == 64 do
    Regex.match?(~r/\A[0-9a-f]{64}\z/, s)
  end

  defp valid_sha256_hex?(_), do: false

  defp encode_proper_list!(list, label, fun) do
    list
    |> reduce_proper_list!([], label, fn item, acc -> [fun.(item) | acc] end)
    |> Enum.reverse()
  end

  defp reduce_proper_list!([], acc, _label, _fun), do: acc

  defp reduce_proper_list!([head | tail], acc, label, fun) when is_list(tail) do
    reduce_proper_list!(tail, fun.(head, acc), label, fun)
  end

  defp reduce_proper_list!(improper, _acc, label, _fun) do
    raise ArgumentError,
          "invalid improper list for #{label} in golden snapshot: #{inspect(improper)}"
  end

  def canonicalize_for_l1(term) do
    {canonical, _ref_map} = canonicalize_refs(term, %{})
    canonical
  end

  def diff_snapshots(baseline, candidate) when is_list(baseline) and is_list(candidate) do
    {base_norm_ids, base_map} = index_snapshot_entries!(baseline, "baseline")
    {cand_norm_ids, cand_map} = index_snapshot_entries!(candidate, "candidate")

    base_set = MapSet.new(base_norm_ids)
    cand_set = MapSet.new(cand_norm_ids)

    if not MapSet.equal?(base_set, cand_set) do
      only_base =
        base_norm_ids
        |> Enum.reject(&MapSet.member?(cand_set, &1))
        |> Enum.map(&Map.fetch!(base_map, &1).id)

      only_cand =
        cand_norm_ids
        |> Enum.reject(&MapSet.member?(base_set, &1))
        |> Enum.map(&Map.fetch!(cand_map, &1).id)

      [{:case_set_mismatch, only_base, only_cand}]
    else
      Enum.flat_map(base_norm_ids, fn norm_id ->
        b = Map.fetch!(base_map, norm_id)
        c = Map.fetch!(cand_map, norm_id)
        display_id = b.id

        diffs = []

        diffs =
          if b.l1_sha256 != c.l1_sha256 do
            [{display_id, :l1_graph, b.l1_sha256, c.l1_sha256} | diffs]
          else
            diffs
          end

        diffs =
          if b.l2_sha256 != c.l2_sha256 do
            [{display_id, :l2_scratch, b.l2_sha256, c.l2_sha256} | diffs]
          else
            diffs
          end

        diffs =
          if b.mojo !== c.mojo do
            off = first_diff_byte(b.mojo, c.mojo)

            [
              {display_id, :l3_mojo, off, b.l3_sha256, c.l3_sha256, excerpt(b.mojo, off),
               excerpt(c.mojo, off)}
              | diffs
            ]
          else
            diffs
          end

        Enum.reverse(diffs)
      end)
    end
  end

  def diff_snapshots(baseline, candidate) do
    raise ArgumentError,
          "expected snapshot entry lists for diff_snapshots/2, got: #{inspect({baseline, candidate})}"
  end

  defp index_snapshot_entries!(entries, label) do
    {norm_ids_rev, map} =
      reduce_proper_list!(entries, {[], %{}}, "#{label} snapshot", fn entry, {norm_ids, map} ->
        unless is_map(entry) do
          raise ArgumentError,
                "invalid entry in #{label} snapshot (expected map): #{inspect(entry)}"
        end

        id = fetch_entry_field!(entry, :id)
        norm_id = normalize_case_id!(id)

        if Map.has_key?(map, norm_id) do
          raise ArgumentError,
                "duplicate or colliding case ID in #{label} snapshot: #{inspect(id)} (normalized #{inspect(norm_id)})"
        end

        {[norm_id | norm_ids], Map.put(map, norm_id, entry)}
      end)

    {Enum.reverse(norm_ids_rev), map}
  end

  defp first_diff_byte(a, b), do: first_diff_byte(a, b, 0)

  defp first_diff_byte(<<x, ra::binary>>, <<x, rb::binary>>, idx),
    do: first_diff_byte(ra, rb, idx + 1)

  defp first_diff_byte(_, _, idx), do: idx

  defp excerpt(bin, off) do
    start = max(0, off - 60)
    len = min(byte_size(bin) - start, 140)
    if len > 0, do: binary_part(bin, start, len), else: ""
  end

  defp sha256_hex(bin) do
    :crypto.hash(:sha256, bin) |> Base.encode16(case: :lower)
  end

  # Alpha-normalize ephemeral BEAM references (e.g. `node.group_id` from `make_ref/0`)
  # in encounter order and strip absolute checkout paths / line numbers from `%DarkFlameMaster.Mojo{}`
  # diagnostic origins for L1 `%Graph{}` hashing while keeping L2/L3 completely raw.
  # Escapes any literal tuple starting with our sentinel tags so encoding is strictly injective,
  # sorts map entries via a type-tagged ref-independent projection, and fails fast if an
  # unseen-reference tie makes map entry ordering ambiguous.
  defp canonicalize_refs(ref, map) when is_reference(ref) do
    case Map.fetch(map, ref) do
      {:ok, idx} ->
        {{:__dfm_golden_ref__, idx}, map}

      :error ->
        idx = map_size(map)
        {{:__dfm_golden_ref__, idx}, Map.put(map, ref, idx)}
    end
  end

  defp canonicalize_refs(%DarkFlameMaster.Mojo{} = mojo, map) do
    {%{mojo | file: nil, line: nil}, map}
  end

  defp canonicalize_refs(%{__struct__: mod} = struct, map) do
    fields = struct |> Map.from_struct() |> Enum.sort_by(&elem(&1, 0))

    {pairs, map} =
      Enum.map_reduce(fields, map, fn {k, v}, acc ->
        {v2, acc2} = canonicalize_refs(v, acc)
        {{k, v2}, acc2}
      end)

    {struct!(mod, pairs), map}
  end

  defp canonicalize_refs(m, map) when is_map(m) do
    keyed =
      m
      |> Map.to_list()
      |> Enum.map(fn {k, v} ->
        {{strip_refs_for_sort(k, map), strip_refs_for_sort(v, map)}, k, v}
      end)
      |> Enum.sort_by(&elem(&1, 0))

    assert_no_ambiguous_ref_map_ties!(keyed, map)

    {pairs, map} =
      Enum.map_reduce(keyed, map, fn {_sk, k, v}, acc ->
        {k2, acc1} = canonicalize_refs(k, acc)
        {v2, acc2} = canonicalize_refs(v, acc1)
        {{k2, v2}, acc2}
      end)

    canonical_map = Map.new(pairs)

    if map_size(canonical_map) != map_size(m) do
      raise ArgumentError,
            "canonical L1 map key collision in golden canonicalization (expected #{map_size(m)} entries, got #{map_size(canonical_map)})"
    end

    {canonical_map, map}
  end

  defp canonicalize_refs(list, map) when is_list(list) do
    Enum.map_reduce(list, map, &canonicalize_refs/2)
  end

  defp canonicalize_refs(tuple, map) when is_tuple(tuple) do
    {elems, map} = Enum.map_reduce(Tuple.to_list(tuple), map, &canonicalize_refs/2)

    case elems do
      [tag | _] when tag in [:__dfm_golden_ref__, :__dfm_golden_escaped__] ->
        {{:__dfm_golden_escaped__, List.to_tuple(elems)}, map}

      _ ->
        {List.to_tuple(elems), map}
    end
  end

  defp canonicalize_refs(other, map), do: {other, map}

  defp assert_no_ambiguous_ref_map_ties!([], _seen), do: :ok
  defp assert_no_ambiguous_ref_map_ties!([_], _seen), do: :ok

  defp assert_no_ambiguous_ref_map_ties!([{sk1, k1, v1}, {sk2, k2, v2} = second | rest], seen) do
    if sk1 === sk2 do
      if contains_unseen_ref?(k1, seen) or contains_unseen_ref?(v1, seen) or
           contains_unseen_ref?(k2, seen) or contains_unseen_ref?(v2, seen) do
        raise ArgumentError,
              "ambiguous unseen-reference map key sort tie in L1 golden canonicalization: #{inspect(sk1)}"
      else
        raise ArgumentError,
              "canonical L1 map key collision in golden canonicalization: #{inspect(sk1)}"
      end
    end

    assert_no_ambiguous_ref_map_ties!([second | rest], seen)
  end

  defp contains_unseen_ref?(term, seen) when is_reference(term),
    do: not Map.has_key?(seen, term)

  defp contains_unseen_ref?(%DarkFlameMaster.Mojo{code: code}, seen),
    do: contains_unseen_ref?(code, seen)

  defp contains_unseen_ref?(term, seen) when is_list(term),
    do: Enum.any?(term, &contains_unseen_ref?(&1, seen))

  defp contains_unseen_ref?(term, seen) when is_tuple(term),
    do: term |> Tuple.to_list() |> Enum.any?(&contains_unseen_ref?(&1, seen))

  defp contains_unseen_ref?(%{__struct__: _} = term, seen),
    do: term |> Map.from_struct() |> Map.values() |> Enum.any?(&contains_unseen_ref?(&1, seen))

  defp contains_unseen_ref?(term, seen) when is_map(term) do
    Enum.any?(term, fn {k, v} ->
      contains_unseen_ref?(k, seen) or contains_unseen_ref?(v, seen)
    end)
  end

  defp contains_unseen_ref?(_term, _seen), do: false

  defp strip_refs_for_sort(ref, seen) when is_reference(ref) do
    case Map.fetch(seen, ref) do
      {:ok, idx} -> {:__dfm_sort_ref__, {:seen, idx}}
      :error -> {:__dfm_sort_ref__, :unseen}
    end
  end

  defp strip_refs_for_sort(%DarkFlameMaster.Mojo{} = mojo, _seen) do
    {:__dfm_sort_struct__, DarkFlameMaster.Mojo,
     [
       code: {:__dfm_sort_other__, mojo.code},
       file: {:__dfm_sort_other__, nil},
       line: {:__dfm_sort_other__, nil}
     ]}
  end

  defp strip_refs_for_sort(%{__struct__: mod} = struct, seen) do
    {:__dfm_sort_struct__, mod,
     struct
     |> Map.from_struct()
     |> Enum.sort_by(&elem(&1, 0))
     |> Enum.map(fn {k, v} -> {k, strip_refs_for_sort(v, seen)} end)}
  end

  defp strip_refs_for_sort(m, seen) when is_map(m) do
    {:__dfm_sort_map__,
     m
     |> Map.to_list()
     |> Enum.map(fn {k, v} -> {strip_refs_for_sort(k, seen), strip_refs_for_sort(v, seen)} end)
     |> Enum.sort()}
  end

  defp strip_refs_for_sort(list, seen) when is_list(list) do
    {:__dfm_sort_list__, Enum.map(list, &strip_refs_for_sort(&1, seen))}
  end

  defp strip_refs_for_sort(tuple, seen) when is_tuple(tuple) do
    {:__dfm_sort_tuple__,
     tuple |> Tuple.to_list() |> Enum.map(&strip_refs_for_sort(&1, seen)) |> List.to_tuple()}
  end

  defp strip_refs_for_sort(n, _seen) when is_integer(n), do: {:__dfm_sort_int__, n}

  defp strip_refs_for_sort(f, _seen) when is_float(f),
    do: {:__dfm_sort_float__, <<f::float-64>>}

  defp strip_refs_for_sort(other, _seen), do: {:__dfm_sort_other__, other}

  ## AST Stage-Table Census Helpers

  def extract_stage_clauses(file_path, fun_name, arity) do
    ast = file_path |> File.read!() |> Code.string_to_quoted!(file: file_path)

    {_ast, clauses} =
      Macro.prewalk(ast, [], fn
        {def_kind, _meta, [head, [do: body]]} = node, acc
        when def_kind in [:def, :defp] ->
          {call, guards} =
            case head do
              {:when, _, [inner, guard]} -> {inner, guard}
              other -> {other, nil}
            end

          case call do
            {^fun_name, _, args} when is_list(args) and length(args) == arity ->
              case hd(args) do
                {tag, _st_var} when is_atom(tag) ->
                  clause_ast = %{
                    args: strip_ast_meta(args),
                    guards: strip_ast_meta(guards),
                    body: strip_ast_meta(body)
                  }

                  {node, [{tag, clause_ast} | acc]}

                _ ->
                  {node, acc}
              end

            _ ->
              {node, acc}
          end

        node, acc ->
          {node, acc}
      end)

    Enum.reverse(clauses)
  end

  defp strip_ast_meta(ast) do
    Macro.prewalk(ast, fn
      {form, _meta, args} -> {form, [], args}
      other -> other
    end)
  end
end
