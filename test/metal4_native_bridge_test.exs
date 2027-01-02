defmodule DarkFlameMaster.Metal4NativeBridgeTest do
  use ExUnit.Case, async: false

  import ExUnit.CaptureIO
  import Nx.Defn

  alias DarkFlameMaster.{
    Backend,
    Coordinator,
    DLPack,
    Dynamic,
    GPU,
    Metal4Plan,
    NIF,
    NN,
    Quantization
  }

  require DarkFlameMaster.Metal4Plan.ABI, as: ABI

  @gpu_backend {Backend, device: :gpu}
  @cpu_backend {Backend, device: :cpu}

  defmodule Ops do
    defnp rms_norm(x, weight, opts \\ []) do
      eps = opts[:eps]
      sq_mean = Nx.sum(x * x, axes: [-1], keep_axes: true) / Nx.axis_size(x, -1)
      x * Nx.rsqrt(sq_mean + eps) * weight
    end

    defnp rms_norm_no_weight(x, opts \\ []) do
      eps = opts[:eps]
      sq_mean = Nx.sum(x * x, axes: [-1], keep_axes: true) / Nx.axis_size(x, -1)
      x * Nx.rsqrt(sq_mean + eps)
    end

    defnp rope_half_split(x, cos, sin) do
      half = div(Nx.axis_size(x, -1), 2)
      x1 = Nx.slice_along_axis(x, 0, half, axis: -1)
      x2 = Nx.slice_along_axis(x, half, half, axis: -1)
      o1 = Nx.subtract(Nx.multiply(x1, cos), Nx.multiply(x2, sin))
      o2 = Nx.add(Nx.multiply(x2, cos), Nx.multiply(x1, sin))
      Nx.concatenate([o1, o2], axis: -1)
    end

    defnp softmax_last(x) do
      m = Nx.reduce_max(x, axes: [-1], keep_axes: true)
      e = Nx.exp(Nx.subtract(x, m))
      Nx.divide(e, Nx.sum(e, axes: [-1], keep_axes: true))
    end

    defn qmm_plain(x, qw) do
      Quantization.matmul(x, qw)
    end

    defn qmm_residual(x, qw, res) do
      Nx.add(Quantization.matmul(x, qw), res)
    end

    defn dense_gemm_nt(a, b) do
      Nx.dot(a, [1], b, [1])
    end

    defn dense_gemm_nn(a, b) do
      Nx.dot(a, [1], b, [0])
    end

    defn dense_gemm_nt_res(a, b, res) do
      Nx.add(Nx.dot(a, [1], b, [1]), res)
    end

    defn dense_gemm_nt_self_add(a, b) do
      d = Nx.dot(a, [1], b, [1])
      Nx.add(d, d)
    end

    defn dense_gemm_batched_nt(a, b) do
      Nx.dot(a, [2], [0], b, [2], [0])
    end

    defn rms_norm_fn(x, w) do
      rms_norm(x, w, eps: 1.0e-6)
    end

    defn rms_norm_unweighted_fn(x) do
      rms_norm_no_weight(x, eps: 1.0e-6)
    end

    defn qkv_post_decode(qkv, q_gamma, k_gamma, cos, sin, k_cache, v_cache, pos) do
      q_raw = Nx.slice(qkv, [0, 0, 0], [1, 1, 512]) |> Nx.reshape({1, 1, 4, 128})
      k_raw = Nx.slice(qkv, [0, 0, 512], [1, 1, 256]) |> Nx.reshape({1, 1, 2, 128})
      v_raw = Nx.slice(qkv, [0, 0, 768], [1, 1, 256]) |> Nx.reshape({1, 1, 2, 128})

      q = rms_norm(q_raw, q_gamma, eps: 1.0e-6) |> rope_half_split(cos, sin)
      k_rot = rms_norm(k_raw, k_gamma, eps: 1.0e-6) |> rope_half_split(cos, sin)
      k_new = Nx.put_slice(k_cache, [0, pos, 0, 0], k_rot)
      v_new = Nx.put_slice(v_cache, [0, pos, 0, 0], v_raw)
      {q, k_new, v_new}
    end

    defn qkv_post_prefill(qkv, q_gamma, k_gamma, cos, sin, k_cache, v_cache) do
      {_b, seq, _c} = Nx.shape(qkv)
      q_raw = Nx.slice(qkv, [0, 0, 0], [1, seq, 512]) |> Nx.reshape({1, seq, 4, 128})
      k_raw = Nx.slice(qkv, [0, 0, 512], [1, seq, 256]) |> Nx.reshape({1, seq, 2, 128})
      v_raw = Nx.slice(qkv, [0, 0, 768], [1, seq, 256]) |> Nx.reshape({1, seq, 2, 128})

      q = rms_norm(q_raw, q_gamma, eps: 1.0e-6) |> rope_half_split(cos, sin)
      k_rot = rms_norm(k_raw, k_gamma, eps: 1.0e-6) |> rope_half_split(cos, sin)
      k_new = Nx.put_slice(k_cache, [0, 0, 0, 0], k_rot)
      v_new = Nx.put_slice(v_cache, [0, 0, 0, 0], v_raw)
      {q, k_new, v_new}
    end

    defn qkv_post_batched_heads_first(
           q_raw,
           k_raw,
           v_raw,
           q_gamma,
           k_gamma,
           cos,
           sin,
           k_cache,
           v_cache
         ) do
      q = rms_norm(q_raw, q_gamma, eps: 1.0e-6) |> rope_half_split(cos, sin)
      k_rot = rms_norm(k_raw, k_gamma, eps: 1.0e-6) |> rope_half_split(cos, sin)
      k_new = Nx.put_slice(k_cache, [0, 0, 0, 0], k_rot)
      v_new = Nx.put_slice(v_cache, [0, 0, 0, 0], v_raw)
      {q, k_new, v_new}
    end

    defn gqa_flash_decode_masked(q, k_cache, v_cache, valid_mask, opts \\ []) do
      scale = opts[:scale]
      {b, s_q, h_q, d} = Nx.shape(q)
      {_b2, _s_kv, h_kv, _d2} = Nx.shape(k_cache)
      group = div(h_q, h_kv)

      q_g = q |> Nx.transpose(axes: [0, 2, 1, 3]) |> Nx.reshape({b, h_kv, group, s_q, d})
      k_t = Nx.transpose(k_cache, axes: [0, 2, 1, 3])
      v_t = Nx.transpose(v_cache, axes: [0, 2, 1, 3])

      scores = Nx.dot(q_g, [4], [0, 1], k_t, [3], [0, 1]) |> Nx.multiply(scale)
      neg_inf = Nx.Constants.neg_infinity(Nx.type(scores)) |> Nx.broadcast(Nx.shape(scores))
      masked = Nx.select(Nx.broadcast(valid_mask, Nx.shape(scores)), scores, neg_inf)
      probs = softmax_last(masked)

      Nx.dot(probs, [4], [0, 1], v_t, [2], [0, 1])
      |> Nx.reshape({b, h_q, s_q, d})
      |> Nx.transpose(axes: [0, 2, 1, 3])
    end

    defn gqa_flash_decode_unmasked(q, k_cache, v_cache, opts \\ []) do
      scale = opts[:scale]
      {b, s_q, h_q, d} = Nx.shape(q)
      {_b2, _s_kv, h_kv, _d2} = Nx.shape(k_cache)
      group = div(h_q, h_kv)

      q_g = q |> Nx.transpose(axes: [0, 2, 1, 3]) |> Nx.reshape({b, h_kv, group, s_q, d})
      k_t = Nx.transpose(k_cache, axes: [0, 2, 1, 3])
      v_t = Nx.transpose(v_cache, axes: [0, 2, 1, 3])

      scores = Nx.dot(q_g, [4], [0, 1], k_t, [3], [0, 1]) |> Nx.multiply(scale)
      probs = softmax_last(scores)

      Nx.dot(probs, [4], [0, 1], v_t, [2], [0, 1])
      |> Nx.reshape({b, h_q, s_q, d})
      |> Nx.transpose(axes: [0, 2, 1, 3])
    end

    defn flash_prefill_causal(q, k, v, opts \\ []) do
      scale = opts[:scale]
      {b, s_q, h_q, d} = Nx.shape(q)
      {_b2, s_kv, h_kv, _d2} = Nx.shape(k)
      group = div(h_q, h_kv)

      q_g = q |> Nx.transpose(axes: [0, 2, 1, 3]) |> Nx.reshape({b, h_kv, group, s_q, d})
      k_t = Nx.transpose(k, axes: [0, 2, 1, 3])
      v_t = Nx.transpose(v, axes: [0, 2, 1, 3])

      scores = Nx.dot(q_g, [4], [0, 1], k_t, [3], [0, 1]) |> Nx.multiply(scale)

      row_idx = Nx.iota({1, 1, 1, s_q, 1}, axis: 3, type: :s64)
      col_idx = Nx.iota({1, 1, 1, 1, s_kv}, axis: 4, type: :s64)
      causal = Nx.less_equal(col_idx, row_idx)
      neg_inf = Nx.Constants.neg_infinity(Nx.type(scores)) |> Nx.broadcast(Nx.shape(scores))
      masked = Nx.select(Nx.broadcast(causal, Nx.shape(scores)), scores, neg_inf)
      probs = softmax_last(masked)

      Nx.dot(probs, [4], [0, 1], v_t, [2], [0, 1])
      |> Nx.reshape({b, h_q, s_q, d})
      |> Nx.transpose(axes: [0, 2, 1, 3])
    end

    defn flash_prefill_noncausal(q, k, v, opts \\ []) do
      scale = opts[:scale]
      {b, s_q, h_q, d} = Nx.shape(q)
      {_b2, _s_kv, h_kv, _d2} = Nx.shape(k)
      group = div(h_q, h_kv)

      q_g = q |> Nx.transpose(axes: [0, 2, 1, 3]) |> Nx.reshape({b, h_kv, group, s_q, d})
      k_t = Nx.transpose(k, axes: [0, 2, 1, 3])
      v_t = Nx.transpose(v, axes: [0, 2, 1, 3])

      scores = Nx.dot(q_g, [4], [0, 1], k_t, [3], [0, 1]) |> Nx.multiply(scale)
      probs = softmax_last(scores)

      Nx.dot(probs, [4], [0, 1], v_t, [2], [0, 1])
      |> Nx.reshape({b, h_q, s_q, d})
      |> Nx.transpose(axes: [0, 2, 1, 3])
    end

    defn flash_mixed_qo_bshd_kv_bhsd(q_bshd, k_bhsd, v_bhsd) do
      {_b, _s_q, _h_q, d} = Nx.shape(q_bshd)
      q = Nx.transpose(q_bshd, axes: [0, 2, 1, 3])
      scale = Nx.rsqrt(Nx.as_type(d, :f32)) |> Nx.as_type(Nx.type(q))
      scores = Nx.dot(q, [3], [0, 1], k_bhsd, [3], [0, 1]) |> Nx.multiply(scale)
      probs = softmax_last(scores)
      Nx.dot(probs, [3], [0, 1], v_bhsd, [2], [0, 1]) |> Nx.transpose(axes: [0, 2, 1, 3])
    end

    defn flash_mixed_3d_shd_hsd(q_shd, k_hsd, v_shd) do
      {_s, _h, d} = Nx.shape(q_shd)
      q = Nx.transpose(q_shd, axes: [1, 0, 2])
      v = Nx.transpose(v_shd, axes: [1, 0, 2])
      scale = Nx.rsqrt(Nx.as_type(d, :f32)) |> Nx.as_type(Nx.type(q))
      scores = Nx.dot(q, [2], [0], k_hsd, [2], [0]) |> Nx.multiply(scale)
      probs = softmax_last(scores)
      Nx.dot(probs, [2], [0], v, [1], [0])
    end

    defn flash_uniform_bhsd(q_bhsd, k_bhsd, v_bhsd) do
      {_b, _h_q, _s_q, d} = Nx.shape(q_bhsd)
      scale = Nx.rsqrt(Nx.as_type(d, :f32)) |> Nx.as_type(Nx.type(q_bhsd))
      scores = Nx.dot(q_bhsd, [3], [0, 1], k_bhsd, [3], [0, 1]) |> Nx.multiply(scale)
      probs = softmax_last(scores)
      Nx.dot(probs, [3], [0, 1], v_bhsd, [2], [0, 1])
    end

    defn reduce_prologue_sum_sq(x) do
      Nx.sum(Nx.multiply(x, x), axes: [-1])
    end

    defn reduce_epilogue_sqrt_sum(x) do
      Nx.sqrt(Nx.add(Nx.sum(Nx.abs(x), axes: [-1]), 1.0e-5))
    end

    defn split_swiglu(gate_up) do
      half = div(Nx.axis_size(gate_up, -1), 2)
      g = Nx.slice_along_axis(gate_up, 0, half, axis: -1)
      u = Nx.slice_along_axis(gate_up, half, half, axis: -1)
      g * Nx.sigmoid(g) * u
    end

    defn rms_qmm(x, gamma, qw) do
      x |> rms_norm(gamma, eps: 1.0e-6) |> Quantization.matmul(qw)
    end

    defn rms_unweighted_qmm(x, qw) do
      x |> rms_norm_no_weight(eps: 1.0e-6) |> Quantization.matmul(qw)
    end

    defn rms_cbg_shift_qmm(x, gamma, qw) do
      t = Nx.type(x)
      xf = Nx.as_type(x, :f32)
      sq_mean = Nx.sum(xf * xf, axes: [-1], keep_axes: true) / Nx.axis_size(x, -1)
      normed = Nx.as_type(xf * Nx.rsqrt(sq_mean + 1.0e-6), t)
      scaled = normed * (gamma + Nx.tensor(1.0, type: t))
      Quantization.matmul(scaled, qw)
    end

    defn qmm_swiglu(x, qw) do
      Quantization.matmul(x, qw) |> split_swiglu()
    end

    defn qmm_swiglu_silu_on_up(x, qw) do
      gu = Quantization.matmul(x, qw)
      half = div(Nx.axis_size(gu, -1), 2)
      g = Nx.slice_along_axis(gu, 0, half, axis: -1)
      u = Nx.slice_along_axis(gu, half, half, axis: -1)
      g * (u * Nx.sigmoid(u))
    end

    defn rms_qmm_swiglu(x, gamma, qw) do
      x |> rms_norm(gamma, eps: 1.0e-6) |> Quantization.matmul(qw) |> split_swiglu()
    end

    defn rms_qmm_swiglu_swapped(x, gamma, qw) do
      gu = x |> rms_norm(gamma, eps: 1.0e-6) |> Quantization.matmul(qw)
      half = div(Nx.axis_size(gu, -1), 2)
      u = Nx.slice_along_axis(gu, 0, half, axis: -1)
      g = Nx.slice_along_axis(gu, half, half, axis: -1)
      g * (u * Nx.sigmoid(u))
    end

    defn rms_qmm_multi_use(x, gamma, qw) do
      n = rms_norm(x, gamma, eps: 1.0e-6)
      {n, Quantization.matmul(n, qw)}
    end

    defn dequant_table(qw) do
      Quantization.dequantize(qw)
    end

    deftransformp dequantize_rows(packed, scales, biases, opts) do
      qw =
        Quantization.new(packed, scales, biases,
          bits: opts[:bits],
          group_size: opts[:group_size],
          mode: :affine
        )

      Quantization.dequantize(qw)
    end

    defn embed_gather_dequant(token_ids, packed, scales, biases, opts \\ []) do
      p = Nx.take(packed, token_ids, axis: 0)
      s = Nx.take(scales, token_ids, axis: 0)
      b = Nx.take(biases, token_ids, axis: 0)
      dequantize_rows(p, s, b, opts)
    end

    defn gather_1d_rows(table, indices) do
      Nx.take(table, indices, axis: 0)
    end

    defn slice_last_row(x) do
      {_b, seq, h} = Nx.shape(x)
      Nx.slice(x, [0, seq - 1, 0], [1, 1, h]) |> Nx.reshape({1, h})
    end

    defn put_slice_dyn(target, slice, pos) do
      Nx.put_slice(target, [0, pos, 0], slice)
    end

    defn iota_valid_mask(pos, opts \\ []) do
      max_seq = opts[:max_seq]
      Nx.less_equal(Nx.iota({1, 1, 1, 1, max_seq}, axis: 4, type: :s64), pos)
    end

    defn(elem_unary_negate(x), do: Nx.negate(x))
    defn(elem_unary_sigmoid(x), do: Nx.sigmoid(x))
    defn(elem_unary_exp(x), do: Nx.exp(x))
    defn(elem_unary_rsqrt(x), do: Nx.rsqrt(x))
    defn(elem_unary_abs(x), do: Nx.abs(x))
    defn(elem_unary_sqrt(x), do: Nx.sqrt(x))
    defn(elem_unary_silu(x), do: Nx.multiply(x, Nx.sigmoid(x)))

    defn(elem_binary_add(a, b), do: Nx.add(a, b))
    defn(elem_binary_sub(a, b), do: Nx.subtract(a, b))
    defn(elem_binary_mul(a, b), do: Nx.multiply(a, b))
    defn(elem_binary_div(a, b), do: Nx.divide(a, b))
    defn(elem_binary_max(a, b), do: Nx.max(a, b))
    defn(elem_binary_min(a, b), do: Nx.min(a, b))

    defn multi_output_fused_elem(x) do
      {Nx.add(x, 1.0), Nx.multiply(x, 2.0)}
    end

    defn multi_output_unary_pair(x) do
      {Nx.negate(x), Nx.exp(x)}
    end

    defn(elem_cast_bf16_to_f32(x), do: Nx.as_type(x, :f32))
    defn(elem_cast_f32_to_u8(x), do: Nx.as_type(x, :u8))
    defn(elem_cast_f32_to_s32(x), do: Nx.as_type(x, :s32))
    defn(elem_cast_s32_to_bf16(x), do: Nx.as_type(x, :bf16))
    defn(elem_cast_s64_to_bf16(x), do: Nx.as_type(x, :bf16))

    defn elem_add_const(x, opts \\ []) do
      Nx.add(x, opts[:c])
    end

    defn multi_cmd_pipeline(x, w1, w2, qw1, qw2) do
      h1 = rms_norm(x, w1, eps: 1.0e-6)
      y1 = Nx.add(Quantization.matmul(h1, qw1), x)
      h2 = rms_norm(y1, w2, eps: 1.0e-6)
      Nx.add(Quantization.matmul(h2, qw2), y1)
    end

    defn argmax_low(x) do
      Nx.argmax(x, axis: -1, type: :s64, tie_break: :low)
    end

    defn argmax_high(x) do
      Nx.argmax(x, axis: -1, type: :s64, tie_break: :high)
    end

    defn argmin_low(x) do
      Nx.argmin(x, axis: -1, type: :s32, tie_break: :low)
    end

    defn scale_add_inplace(x, y) do
      Nx.add(x, y)
    end
  end

  defp rand_tensor(shape, type, seed, scale) do
    key = Nx.Random.key(seed)
    {t, _} = Nx.Random.normal(key, 0.0, scale, shape: shape, type: :f32)
    Nx.as_type(t, type)
  end

  defp quantize_weight(n, k, type, opts) do
    seed = Keyword.get(opts, :seed, 42)
    bits = Keyword.get(opts, :bits, 4)
    group_size = Keyword.get(opts, :group_size, 64)
    mode = Keyword.get(opts, :mode, :affine)

    w = rand_tensor({n, k}, type, seed, 0.2)
    Quantization.quantize(w, bits: bits, group_size: group_size, mode: mode)
  end

  defp to_gpu(t), do: Nx.backend_transfer(t, @gpu_backend)

  defp max_abs_diff(a, b) do
    a_f32 = a |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    b_f32 = b |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    Nx.subtract(a_f32, b_f32) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
  end

  defp tol_for({:f, 32}), do: 1.0e-4
  defp tol_for({:f, 16}), do: 1.0e-3
  defp tol_for({:bf, 16}), do: 1.6e-2

  defp assert_allclose_dtype(got, ref, dtype) do
    a = got |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    b = ref |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)

    {atol, rtol} =
      case dtype do
        {:bf, 16} -> {1.6e-2, 1.0e-2}
        {:f, 16} -> {3.0e-3, 3.0e-3}
        {:f, 32} -> {1.0e-4, 1.0e-4}
      end

    diff = Nx.abs(Nx.subtract(a, b))
    limit = Nx.add(atol, Nx.multiply(rtol, Nx.abs(b)))
    excess = Nx.subtract(diff, limit) |> Nx.reduce_max() |> Nx.to_number()

    assert excess <= 0.0,
           "max(abs(got - ref) - (atol + rtol * abs(ref))) = #{excess} > 0 (dtype=#{inspect(dtype)})"
  end

  defp compile_m4(fun, args, opts \\ []) do
    DarkFlameMaster.compile(
      fun,
      args,
      Keyword.merge([device: :gpu, metal4_native: true], opts)
    )
  end

  defp compile_mojo(fun, args, opts \\ []) do
    DarkFlameMaster.compile(
      fun,
      args,
      Keyword.merge([device: :gpu, metal4_native: false], opts)
    )
  end

  defp compile_cpu(fun, args) do
    DarkFlameMaster.compile(fun, args, device: :cpu)
  end

  # Verifies that native Metal 4 actually executed (exec_count > 0, zero silent fallback).
  defp run_m4_native!(fun, args, opts \\ []) do
    compiled = compile_m4(fun, args, opts)
    before = GPU.metal4_bridge_info()
    res = apply(compiled, args)
    after_info = GPU.metal4_bridge_info()

    assert after_info.exec_count > before.exec_count,
           "expected native Metal 4 execution (exec_count stayed #{before.exec_count})"

    assert after_info.fallback_count == before.fallback_count,
           "unexpected Metal 4 fallback (fallback_count #{before.fallback_count} -> #{after_info.fallback_count})"

    res
  end

  defp metal4_test_enabled? do
    _ = GPU.context()
    info = GPU.metal4_bridge_info()

    if Map.get(info, :enabled, false) == true and Map.get(info, :context_ready, false) == true do
      true
    else
      if System.get_env("DFM_REQUIRE_METAL4") == "1" do
        flunk(
          "DFM_REQUIRE_METAL4=1 set, but Metal 4 bridge context is not active: #{inspect(info)}"
        )
      end

      false
    end
  end

  defp require_metal4! do
    {:ok, _ctx} = GPU.context()
    info = GPU.metal4_bridge_info()
    assert info.compiled == true
    assert info.available == true
    assert info.enabled == true
    assert info.context_ready == true
    assert info.fast_nax_ok == true
    assert info.staged_w4_ok == true
    assert info.prefill_nax_ok == true
    assert info.apple10_nax == true
    assert is_boolean(info.apple11)
    assert is_boolean(info.metal41_ok)
    assert is_integer(info.persistent_tg_128) and info.persistent_tg_128 >= 0
    assert is_integer(info.gpu_core_count) and info.gpu_core_count > 0

    if info.apple11 do
      assert info.metal41_ok == true
      assert info.persistent_tg_128 > 0
    end

    if info.device_name == "Apple M6" do
      assert info.apple11 == true
      assert info.gpu_core_count == 12

      assert info.persistent_tg_128 >= 96 and
               rem(info.persistent_tg_128, info.gpu_core_count) == 0

      assert info.metal41_ok == true
    end

    assert info.kernel_count == ABI.kernel_count()
    assert info.metallib_bytes > 0
    info
  end

  defp wait_until(timeout_ms, pred) do
    deadline = System.monotonic_time(:millisecond) + timeout_ms
    do_wait_until(deadline, pred)
  end

  defp do_wait_until(deadline, pred) do
    if pred.() do
      true
    else
      if System.monotonic_time(:millisecond) >= deadline do
        false
      else
        Process.sleep(1)
        do_wait_until(deadline, pred)
      end
    end
  end

  defp raw_arg(space, flags, slot, offset, length) do
    <<space::unsigned-8, flags::unsigned-8, slot::unsigned-little-16, 0::unsigned-little-32,
      offset::unsigned-little-64, length::unsigned-little-64>>
  end

  defp raw_cmd(kid, kinpl, alias_a, alias_b, cflags, {gx, gy, gz}, {tx, ty, tz}, args, params) do
    zero_arg = <<0::size(192)>>
    args_pad = :binary.copy(zero_arg, 14 - length(args))
    params_pad = :binary.copy(<<0>>, 128 - byte_size(params))

    IO.iodata_to_binary([
      <<kid::unsigned-little-16, kinpl::unsigned-little-16, length(args)::unsigned-8,
        byte_size(params)::unsigned-8, alias_a::unsigned-8, alias_b::unsigned-8,
        cflags::unsigned-little-32, 0::unsigned-little-32, gx::unsigned-little-32,
        gy::unsigned-little-32, gz::unsigned-little-32, tx::unsigned-little-32,
        ty::unsigned-little-32, tz::unsigned-little-32>>,
      args,
      args_pad,
      params,
      params_pad
    ])
  end

  defp raw_plan(cmds, scratch_bytes \\ 0, flags \\ 0) do
    hdr =
      <<0x344D4644::unsigned-little-32, 2::unsigned-little-32, length(cmds)::unsigned-little-32,
        flags::unsigned-little-32, scratch_bytes::unsigned-little-64>>

    IO.iodata_to_binary([hdr | cmds])
  end

  describe "bridge metadata, doctor reporting, and strict metal4_native validation" do
    @tag :gpu
    test "reports active Metal 4 bridge info and doctor status" do
      if metal4_test_enabled?() do
        info = require_metal4!()
        assert info.reason == "ready"
        assert is_binary(info.device_name) and byte_size(info.device_name) > 0

        out =
          capture_io(fn ->
            assert :ok == Mix.Tasks.Dfm.Doctor.run([])
          end)

        assert out =~ "Metal 4 native bridge: enabled"
        assert out =~ "#{ABI.kernel_count()} kernels"
      end
    end

    test "mix dfm.doctor reports uncompiled bridge on Metal and omits Metal 4 lines on CUDA" do
      metal_out =
        capture_io(fn ->
          assert :ok ==
                   Mix.Tasks.Dfm.Doctor.run(["--strict"],
                     gpu_device_count: fn -> {:ok, 1} end,
                     gpu_device_info: fn 0 ->
                       {:ok,
                        %{
                          id: 0,
                          name: "Mock Metal GPU",
                          api: "metal",
                          unified_memory: true,
                          total_vram: 16 * 1024 * 1024 * 1024
                        }}
                     end,
                     gpu_max_streams: fn 0 -> {:ok, 1} end,
                     metal4_bridge_info: fn -> %{compiled: false, reason: "not compiled"} end
                   )
        end)

      assert metal_out =~ "Metal 4 native bridge: not compiled"
      refute metal_out =~ "not compiled (not compiled)"
      assert metal_out =~ "0 fail"

      cuda_out =
        capture_io(fn ->
          assert :ok ==
                   Mix.Tasks.Dfm.Doctor.run(["--strict"],
                     gpu_device_count: fn -> {:ok, 1} end,
                     gpu_device_info: fn 0 ->
                       {:ok,
                        %{
                          id: 0,
                          name: "Mock CUDA GPU",
                          api: "cuda",
                          unified_memory: false,
                          total_vram: 24 * 1024 * 1024 * 1024
                        }}
                     end,
                     gpu_max_streams: fn 0 -> {:ok, 8} end,
                     metal4_bridge_info: fn -> %{compiled: false, reason: "not compiled"} end
                   )
        end)

      refute cuda_out =~ "Metal 4 native bridge"
      assert cuda_out =~ "0 fail"

      uninit_out =
        capture_io(fn ->
          assert :ok ==
                   Mix.Tasks.Dfm.Doctor.run(["--strict"],
                     gpu_device_count: fn -> {:ok, 1} end,
                     gpu_device_info: fn 0 ->
                       {:ok,
                        %{
                          id: 0,
                          name: "Mock Metal GPU",
                          api: "metal",
                          unified_memory: true,
                          total_vram: 16 * 1024 * 1024 * 1024
                        }}
                     end,
                     gpu_max_streams: fn 0 -> {:ok, 1} end,
                     metal4_bridge_info: fn ->
                       %{
                         compiled: true,
                         available: true,
                         enabled: true,
                         context_ready: false,
                         apple10_nax: true,
                         kernel_count: ABI.kernel_count(),
                         metallib_bytes: 65_536
                       }
                     end
                   )
        end)

      assert uninit_out =~ "Metal 4 native bridge: available (context not initialized"
      assert uninit_out =~ "[warn]"
      refute uninit_out =~ "Metal 4 native bridge: enabled"

      broken_out =
        capture_io(fn ->
          assert :ok ==
                   Mix.Tasks.Dfm.Doctor.run(["--strict"],
                     gpu_device_count: fn -> {:ok, 1} end,
                     gpu_device_info: fn 0 ->
                       {:ok,
                        %{
                          id: 0,
                          name: "Mock Metal GPU",
                          api: "metal",
                          unified_memory: true,
                          total_vram: 16 * 1024 * 1024 * 1024
                        }}
                     end,
                     gpu_max_streams: fn 0 -> {:ok, 1} end,
                     metal4_bridge_info: fn ->
                       %{
                         compiled: true,
                         enabled: false,
                         context_ready: false,
                         reason: "newLibraryWithData failed"
                       }
                     end
                   )
        end)

      assert broken_out =~ "[warn]"
      assert broken_out =~ "newLibraryWithData failed"

      probe_err_out =
        capture_io(fn ->
          assert :ok ==
                   Mix.Tasks.Dfm.Doctor.run(["--strict"],
                     gpu_device_count: fn -> {:ok, 1} end,
                     gpu_device_info: fn 0 ->
                       {:ok,
                        %{
                          id: 0,
                          name: "Mock Metal GPU",
                          api: "metal",
                          unified_memory: true,
                          total_vram: 16 * 1024 * 1024 * 1024
                        }}
                     end,
                     gpu_max_streams: fn 0 -> {:ok, 1} end,
                     metal4_bridge_info: fn -> raise "probe failed" end
                   )
        end)

      assert probe_err_out =~ "[warn]"
      assert probe_err_out =~ "probe failed"

      degraded_out =
        capture_io(fn ->
          assert :ok ==
                   Mix.Tasks.Dfm.Doctor.run(["--strict"],
                     gpu_device_count: fn -> {:ok, 1} end,
                     gpu_device_info: fn 0 ->
                       {:ok,
                        %{
                          id: 0,
                          name: "Mock Metal GPU",
                          api: "metal",
                          unified_memory: true,
                          total_vram: 16 * 1024 * 1024 * 1024
                        }}
                     end,
                     gpu_max_streams: fn 0 -> {:ok, 1} end,
                     metal4_bridge_info: fn ->
                       %{
                         compiled: true,
                         available: true,
                         enabled: true,
                         context_ready: true,
                         apple10_nax: true,
                         staged_w4_ok: false,
                         prefill_nax_ok: true,
                         kernel_count: ABI.kernel_count(),
                         metallib_bytes: 65_536
                       }
                     end
                   )
        end)

      assert degraded_out =~ "Metal 4 native bridge: enabled"
      assert degraded_out =~ "staged64 disabled"
    end

    test "metal4_native: true rejects explicit and implicit CPU device selection" do
      x = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32)

      assert_raise ArgumentError, ~r/metal4_native: true requires device: :gpu/, fn ->
        DarkFlameMaster.compile(&Nx.negate/1, [x], metal4_native: true)
      end

      assert_raise ArgumentError, ~r/metal4_native: true requires device: :gpu/, fn ->
        DarkFlameMaster.compile(&Nx.negate/1, [x], device: :cpu, metal4_native: true)
      end

      assert_raise ArgumentError, ~r/metal4_native: true requires device: :gpu/, fn ->
        Nx.Defn.jit_apply(&Nx.negate/1, [x],
          compiler: DarkFlameMaster,
          device: :cpu,
          metal4_native: true
        )
      end
    end

    @tag :gpu
    test "metal4_native: true raises ArgumentError on unsupported graphs instead of silently falling back" do
      if metal4_test_enabled?() do
        require_metal4!()
        a = rand_tensor({16, 64}, :bf16, 10, 0.3) |> to_gpu()
        b = rand_tensor({16, 64}, :bf16, 11, 0.3) |> to_gpu()

        unsupported_aot_fused = fn x, y ->
          c = Nx.add(x, y)
          Nx.multiply(Nx.multiply(c, Nx.sigmoid(c)), x)
        end

        assert_raise ArgumentError, ~r/unsupported by Metal4Plan/, fn ->
          compile_m4(unsupported_aot_fused, [a, b], gpu_jit: false)
        end

        unsupported_stage = fn x -> Nx.reverse(x, axes: [0]) end

        assert_raise ArgumentError, ~r/unsupported by Metal4Plan/, fn ->
          compile_m4(unsupported_stage, [a])
        end
      end
    end
  end

  describe "quantized matmul (W4 and W8, decode and prefill, affine and symmetric, epilogues)" do
    @tag :gpu
    test "W4 affine and symmetric across group_size 32, 64, 128 and bf16/f16/f32" do
      if metal4_test_enabled?() do
        require_metal4!()

        cases = [
          {1, 128, 256, 4, 32, :affine, {:bf, 16}},
          {1, 128, 256, 4, 64, :affine, {:f, 16}},
          {1, 128, 256, 4, 128, :symmetric, {:f, 32}},
          {4, 192, 256, 4, 64, :affine, {:bf, 16}},
          {4, 128, 256, 4, 64, :symmetric, {:f, 16}},
          {16, 128, 256, 4, 64, :affine, {:bf, 16}},
          {64, 192, 256, 4, 32, :affine, {:f, 16}},
          {128, 192, 256, 4, 64, :symmetric, {:bf, 16}},
          {300, 128, 256, 4, 128, :affine, {:bf, 16}},
          {300, 128, 256, 4, 64, :affine, {:f, 16}},
          {32, 128, 256, 4, 64, :affine, {:f, 32}},
          {17, 71, 96, 4, 32, :affine, {:bf, 16}},
          {7, 33, 64, 4, 32, :affine, {:f, 16}},
          {135, 73, 128, 4, 64, :symmetric, {:f, 16}}
        ]

        for {{m, n, k, bits, gs, mode, dtype}, idx} <- Enum.with_index(cases) do
          x_cpu = rand_tensor({m, k}, dtype, 100 + idx, 0.2)

          qw_cpu =
            quantize_weight(n, k, dtype, seed: 200 + idx, bits: bits, group_size: gs, mode: mode)

          x_gpu = to_gpu(x_cpu)
          qw_gpu = to_gpu(qw_cpu)

          y_m4 = run_m4_native!(&Ops.qmm_plain/2, [x_gpu, qw_gpu])

          y_ref =
            if dtype == {:f, 32} do
              compile_cpu(&Ops.qmm_plain/2, [x_cpu, qw_cpu]).(x_cpu, qw_cpu)
            else
              compile_mojo(&Ops.qmm_plain/2, [x_gpu, qw_gpu]).(x_gpu, qw_gpu)
            end

          diff = max_abs_diff(y_m4, y_ref)

          assert diff <= tol_for(dtype),
                 "W#{bits} #{mode} g=#{gs} #{inspect(dtype)} #{m}x#{n}x#{k}: diff=#{diff} > #{tol_for(dtype)}"
        end
      end
    end

    @tag :gpu
    test "W8 affine and symmetric decode and prefill across bf16/f16/f32" do
      if metal4_test_enabled?() do
        require_metal4!()

        cases = [
          {1, 128, 256, 8, 64, :affine, {:bf, 16}},
          {4, 128, 256, 8, 32, :symmetric, {:f, 16}},
          {1, 96, 128, 8, 64, :affine, {:f, 32}},
          {64, 128, 256, 8, 64, :affine, {:bf, 16}},
          {130, 70, 128, 8, 64, :affine, {:f, 16}},
          {32, 96, 128, 8, 32, :symmetric, {:f, 32}}
        ]

        for {{m, n, k, bits, gs, mode, dtype}, idx} <- Enum.with_index(cases) do
          x_cpu = rand_tensor({m, k}, dtype, 300 + idx, 0.2)

          qw_cpu =
            quantize_weight(n, k, dtype, seed: 400 + idx, bits: bits, group_size: gs, mode: mode)

          x_gpu = to_gpu(x_cpu)
          qw_gpu = to_gpu(qw_cpu)

          y_m4 = run_m4_native!(&Ops.qmm_plain/2, [x_gpu, qw_gpu])

          y_ref =
            if dtype == {:f, 32} do
              compile_cpu(&Ops.qmm_plain/2, [x_cpu, qw_cpu]).(x_cpu, qw_cpu)
            else
              compile_mojo(&Ops.qmm_plain/2, [x_gpu, qw_gpu]).(x_gpu, qw_gpu)
            end

          diff = max_abs_diff(y_m4, y_ref)

          assert diff <= tol_for(dtype),
                 "W8 #{mode} g=#{gs} #{inspect(dtype)} #{m}x#{n}x#{k}: diff=#{diff}"
        end
      end
    end

    @tag :gpu
    test "exact-F32 W4 dequant prevents extreme scale/bias cancellation in both staged64 and generic NAX" do
      if metal4_test_enabled?() do
        require_metal4!()

        # scale = 65536.0, bias = 0.015625: 128*scale = 8_388_608 would completely erase bias in f32
        # if folded as (-128*scale + bias) before adding 128*scale back.
        for {m, n, k, fast_nax_opt} <- [
              {64, 64, 64, true},
              {64, 64, 64, false},
              {32, 64, 64, true}
            ] do
          x_gpu = Nx.broadcast(Nx.tensor(1.0, type: :bf16), {m, k}) |> to_gpu()
          packed = Nx.broadcast(Nx.tensor(0, type: :u32), {n, div(k, 8)}) |> to_gpu()
          scales = Nx.broadcast(Nx.tensor(65_536.0, type: :bf16), {n, 1}) |> to_gpu()
          biases = Nx.broadcast(Nx.tensor(0.015625, type: :bf16), {n, 1}) |> to_gpu()
          qw = Quantization.new(packed, scales, biases, bits: 4, group_size: 64, mode: :affine)

          {g, _} = Dynamic.build_graph(&Ops.qmm_plain/2, [x_gpu, qw], device: :gpu)
          {:ok, m4_plan} = Metal4Plan.compile(g, fast_nax_ok: fast_nax_opt)
          {:ok, plan_bin, scr} = Metal4Plan.encode(m4_plan, {})
          {:ok, ctx} = GPU.context()

          {:ok, [out_ref]} =
            GPU.exec_metal4(
              ctx,
              plan_bin,
              [x_gpu.data.ref, packed.data.ref, scales.data.ref, biases.data.ref],
              [m * n * 2],
              scr,
              :device,
              []
            )

          {:ok, raw} = NIF.gpu_to_binary(out_ref, m * n * 2)
          y = Nx.from_binary(raw, :bf16) |> Nx.reshape({m, n}) |> Nx.as_type(:f32)
          expected = Nx.broadcast(Nx.tensor(1.0, type: :f32), {m, n})
          assert max_abs_diff(y, expected) <= 1.0e-3
        end
      end
    end

    @tag :gpu
    test "F32 symmetric W4 and W8 GEMV avoid pre-scale overflow on near-FLT_MAX activations" do
      if metal4_test_enabled?() do
        require_metal4!()

        huge = :math.pow(2.0, 127)
        x_list = [huge | List.duplicate(0.0, 63)]
        x_gpu = Nx.tensor([x_list], type: :f32) |> to_gpu()

        # W4 symmetric: packed nibble 0 -> q_sym = -8, scale = 1/8 -> dequant weight = -1.0 -> exact -2^127
        packed_w4 = Nx.broadcast(Nx.tensor(0, type: :u32), {8, 8}) |> to_gpu()
        scales_w4 = Nx.broadcast(Nx.tensor(0.125, type: :f32), {8, 1}) |> to_gpu()

        qw4 =
          Quantization.new(packed_w4, scales_w4, nil, bits: 4, group_size: 64, mode: :symmetric)

        y4 =
          run_m4_native!(&Ops.qmm_plain/2, [x_gpu, qw4]) |> Nx.backend_transfer(Nx.BinaryBackend)

        assert Nx.to_flat_list(y4) == List.duplicate(-huge, 8)

        # W8 symmetric: packed byte 0 -> q_sym = -128, scale = 1/128 -> dequant weight = -1.0 -> exact -2^127
        packed_w8 = Nx.broadcast(Nx.tensor(0, type: :u32), {8, 16}) |> to_gpu()
        scales_w8 = Nx.broadcast(Nx.tensor(1.0 / 128.0, type: :f32), {8, 1}) |> to_gpu()

        qw8 =
          Quantization.new(packed_w8, scales_w8, nil, bits: 8, group_size: 64, mode: :symmetric)

        y8 =
          run_m4_native!(&Ops.qmm_plain/2, [x_gpu, qw8]) |> Nx.backend_transfer(Nx.BinaryBackend)

        assert Nx.to_flat_list(y8) == List.duplicate(-huge, 8)

        # BF16 and F16 W4 affine GEMV (g64 fast path) avoid pre-scale overflow on huge activations
        bf16_huge = :math.pow(2.0, 126)
        x_bf_all = Nx.broadcast(Nx.tensor(bf16_huge, type: :bf16), {1, 64}) |> to_gpu()
        w_eights = Nx.broadcast(Nx.tensor(0x88888888, type: :u32), {8, 8}) |> to_gpu()
        s_bf = Nx.broadcast(Nx.tensor(0.125, type: :bf16), {8, 1}) |> to_gpu()
        b_bf = Nx.broadcast(Nx.tensor(-1.0, type: :bf16), {8, 1}) |> to_gpu()

        qw_bf_cancel =
          Quantization.new(w_eights, s_bf, b_bf, bits: 4, group_size: 64, mode: :affine)

        y_bf_cancel =
          run_m4_native!(&Ops.qmm_plain/2, [x_bf_all, qw_bf_cancel])
          |> Nx.backend_transfer(Nx.BinaryBackend)
          |> Nx.as_type(:f32)

        assert Nx.all(Nx.logical_not(Nx.is_nan(y_bf_cancel))) |> Nx.to_number() == 1
        assert Nx.all(Nx.logical_not(Nx.is_infinity(y_bf_cancel))) |> Nx.to_number() == 1
        assert Nx.to_flat_list(y_bf_cancel) == List.duplicate(0.0, 8)

        x_bf_one = Nx.tensor([[bf16_huge | List.duplicate(0.0, 63)]], type: :bf16) |> to_gpu()
        b_bf_zero = Nx.broadcast(Nx.tensor(0.0, type: :bf16), {8, 1}) |> to_gpu()

        qw_bf_one =
          Quantization.new(w_eights, s_bf, b_bf_zero, bits: 4, group_size: 64, mode: :affine)

        y_bf_one =
          run_m4_native!(&Ops.qmm_plain/2, [x_bf_one, qw_bf_one])
          |> Nx.backend_transfer(Nx.BinaryBackend)
          |> Nx.as_type(:f32)

        assert Nx.to_flat_list(y_bf_one) == List.duplicate(bf16_huge, 8)

        # Exact per-nibble dequantize-first checks on specialized g64 W4 decode GEMV (opcodes 97..100):
        # 1) Normal BF16 underflow safety: x[3]=2^-126, q[3]=1, s=2^126, bi=0 -> exact 1.0
        x_u =
          Nx.tensor(
            [[0.0, 0.0, 0.0, :math.pow(2.0, -126) | List.duplicate(0.0, 60)]],
            type: :bf16
          )
          |> to_gpu()

        w_u = Nx.tensor([[0x00001000 | List.duplicate(0, 7)]], type: :u32) |> to_gpu()
        s_u = Nx.tensor([[:math.pow(2.0, 126)]], type: :bf16) |> to_gpu()
        b_u = Nx.tensor([[0.0]], type: :bf16) |> to_gpu()
        qw_u = Quantization.new(w_u, s_u, b_u, bits: 4, group_size: 64, mode: :affine)

        {g_u, _} = Dynamic.build_graph(&Ops.qmm_plain/2, [x_u, qw_u], device: :gpu)
        {:ok, p_u} = Metal4Plan.compile(g_u)
        {:ok, bin_u, _} = Metal4Plan.encode(p_u, {})
        assert Enum.any?(Metal4Plan.Inspect.kernel_ids!(bin_u), &(&1 in 97..100))

        y_u =
          run_m4_native!(&Ops.qmm_plain/2, [x_u, qw_u])
          |> Nx.backend_transfer(Nx.BinaryBackend)
          |> Nx.as_type(:f32)
          |> Nx.to_flat_list()

        assert y_u == [1.0]

        # 2) Exact zero affine weight overflow safety: x[0]=2^100, q[0]=1, s=2^60, bi=-2^60 -> exact 0.0
        x_z =
          Nx.tensor([[:math.pow(2.0, 100) | List.duplicate(0.0, 63)]], type: :bf16) |> to_gpu()

        w_z = Nx.tensor([[0x00000001 | List.duplicate(0, 7)]], type: :u32) |> to_gpu()
        s_z = Nx.tensor([[:math.pow(2.0, 60)]], type: :bf16) |> to_gpu()
        b_z = Nx.tensor([[-:math.pow(2.0, 60)]], type: :bf16) |> to_gpu()
        qw_z = Quantization.new(w_z, s_z, b_z, bits: 4, group_size: 64, mode: :affine)

        y_z =
          run_m4_native!(&Ops.qmm_plain/2, [x_z, qw_z])
          |> Nx.backend_transfer(Nx.BinaryBackend)
          |> Nx.as_type(:f32)
          |> Nx.to_flat_list()

        assert y_z == [0.0]

        # 3) Symmetric F16 cancellation safety: x[0]=32768 q[0]=8, x[1]=2^-10 q[1]=9, s=1 -> exact 2^-10
        x_c =
          Nx.tensor(
            [[32_768.0, :math.pow(2.0, -10) | List.duplicate(0.0, 62)]],
            type: :f16
          )
          |> to_gpu()

        w_c = Nx.tensor([[0x88888898 | List.duplicate(0x88888888, 7)]], type: :u32) |> to_gpu()
        s_c = Nx.tensor([[1.0]], type: :f16) |> to_gpu()
        qw_c = Quantization.new(w_c, s_c, nil, bits: 4, group_size: 64, mode: :symmetric)

        y_c =
          run_m4_native!(&Ops.qmm_plain/2, [x_c, qw_c])
          |> Nx.backend_transfer(Nx.BinaryBackend)
          |> Nx.as_type(:f32)
          |> Nx.to_flat_list()

        assert y_c == [:math.pow(2.0, -10)]

        # Cooperative 4-simdgroup 2-row W4 g64x2 GEMV (K >= 4096, opcodes 101..104):
        # verify exact selection, odd N tails, residual/in-place donation, bf16/f16, affine/symmetric
        for dtype <- [:bf16, :f16], mode <- [:affine, :symmetric], n <- [1, 3, 17, 129] do
          x_big = rand_tensor({1, 4096}, dtype, 901 + n, 0.15) |> to_gpu()

          qw_big =
            quantize_weight(n, 4096, dtype, seed: 951 + n, bits: 4, group_size: 64, mode: mode)
            |> to_gpu()

          res_big = rand_tensor({1, n}, dtype, 991 + n, 0.25) |> to_gpu()

          {g_big, _} = Dynamic.build_graph(&Ops.qmm_plain/2, [x_big, qw_big], device: :gpu)
          {:ok, p_big} = Metal4Plan.compile(g_big)
          {:ok, bin_big, _} = Metal4Plan.encode(p_big, {})
          expected_plain = if n <= 32, do: 202..203, else: 101..104
          assert Enum.any?(Metal4Plan.Inspect.kernel_ids!(bin_big), &(&1 in expected_plain))

          {g_res, _} =
            Dynamic.build_graph(&Ops.qmm_residual/3, [x_big, qw_big, res_big], device: :gpu)

          {:ok, p_res} = Metal4Plan.compile(g_res)
          {:ok, bin_res, _} = Metal4Plan.encode(p_res, {})
          assert Enum.any?(Metal4Plan.Inspect.kernel_ids!(bin_res), &(&1 in 101..104))

          y_m4 = run_m4_native!(&Ops.qmm_plain/2, [x_big, qw_big])
          y_mojo = compile_mojo(&Ops.qmm_plain/2, [x_big, qw_big]).(x_big, qw_big)
          assert max_abs_diff(y_m4, y_mojo) <= tol_for(Nx.type(y_m4))

          # Out-of-place residual
          yr_m4 = run_m4_native!(&Ops.qmm_residual/3, [x_big, qw_big, res_big])

          yr_mojo =
            compile_mojo(&Ops.qmm_residual/3, [x_big, qw_big, res_big]).(x_big, qw_big, res_big)

          assert max_abs_diff(yr_m4, yr_mojo) <= tol_for(Nx.type(yr_m4))

          # In-place donated residual (_inplace partner)
          f_ip =
            DarkFlameMaster.compile(&Ops.qmm_residual/3, [x_big, qw_big, Nx.donatable(res_big)],
              device: :gpu,
              metal4_native: true
            )

          res_copy = rand_tensor({1, n}, dtype, 991 + n, 0.25) |> to_gpu()
          yip_m4 = f_ip.(x_big, qw_big, Nx.donatable(res_copy))
          assert max_abs_diff(yip_m4, yr_mojo) <= tol_for(Nx.type(yip_m4))
        end

        # Extreme-scale per-nibble dequantize-first checks on g64x2 (K = 4096, odd N = 3)
        x_g2_cancel = Nx.broadcast(Nx.tensor(bf16_huge, type: :bf16), {1, 4096}) |> to_gpu()
        w_g2_eights = Nx.broadcast(Nx.tensor(0x88888888, type: :u32), {3, 512}) |> to_gpu()
        s_g2_bf = Nx.broadcast(Nx.tensor(0.125, type: :bf16), {3, 64}) |> to_gpu()
        b_g2_bf = Nx.broadcast(Nx.tensor(-1.0, type: :bf16), {3, 64}) |> to_gpu()

        qw_g2_cancel =
          Quantization.new(w_g2_eights, s_g2_bf, b_g2_bf, bits: 4, group_size: 64, mode: :affine)

        y_g2_cancel =
          run_m4_native!(&Ops.qmm_plain/2, [x_g2_cancel, qw_g2_cancel])
          |> Nx.backend_transfer(Nx.BinaryBackend)
          |> Nx.as_type(:f32)
          |> Nx.to_flat_list()

        assert y_g2_cancel == [0.0, 0.0, 0.0]

        x_g2_z =
          Nx.tensor([[:math.pow(2.0, 100) | List.duplicate(0.0, 4095)]], type: :bf16) |> to_gpu()

        w_g2_z =
          Nx.tensor(List.duplicate([0x00000001 | List.duplicate(0, 511)], 3), type: :u32)
          |> to_gpu()

        s_g2_z = Nx.broadcast(Nx.tensor(:math.pow(2.0, 60), type: :bf16), {3, 64}) |> to_gpu()
        b_g2_z = Nx.broadcast(Nx.tensor(-:math.pow(2.0, 60), type: :bf16), {3, 64}) |> to_gpu()
        qw_g2_z = Quantization.new(w_g2_z, s_g2_z, b_g2_z, bits: 4, group_size: 64, mode: :affine)

        y_g2_z =
          run_m4_native!(&Ops.qmm_plain/2, [x_g2_z, qw_g2_z])
          |> Nx.backend_transfer(Nx.BinaryBackend)
          |> Nx.as_type(:f32)
          |> Nx.to_flat_list()

        assert y_g2_z == [0.0, 0.0, 0.0]

        x_g2_u =
          Nx.tensor([[0.0, 0.0, 0.0, :math.pow(2.0, -126) | List.duplicate(0.0, 4092)]],
            type: :bf16
          )
          |> to_gpu()

        w_g2_u =
          Nx.tensor(List.duplicate([0x00001000 | List.duplicate(0, 511)], 3), type: :u32)
          |> to_gpu()

        s_g2_u = Nx.broadcast(Nx.tensor(:math.pow(2.0, 126), type: :bf16), {3, 64}) |> to_gpu()
        b_g2_u = Nx.broadcast(Nx.tensor(0.0, type: :bf16), {3, 64}) |> to_gpu()
        qw_g2_u = Quantization.new(w_g2_u, s_g2_u, b_g2_u, bits: 4, group_size: 64, mode: :affine)

        y_g2_u =
          run_m4_native!(&Ops.qmm_plain/2, [x_g2_u, qw_g2_u])
          |> Nx.backend_transfer(Nx.BinaryBackend)
          |> Nx.as_type(:f32)
          |> Nx.to_flat_list()

        assert y_g2_u == [1.0, 1.0, 1.0]

        x_g2_f16 =
          Nx.tensor([[32_768.0, :math.pow(2.0, -10) | List.duplicate(0.0, 4094)]], type: :f16)
          |> to_gpu()

        w_g2_f16 =
          Nx.tensor(List.duplicate([0x88888898 | List.duplicate(0x88888888, 511)], 3), type: :u32)
          |> to_gpu()

        s_g2_f16 = Nx.broadcast(Nx.tensor(1.0, type: :f16), {3, 64}) |> to_gpu()

        qw_g2_f16 =
          Quantization.new(w_g2_f16, s_g2_f16, nil, bits: 4, group_size: 64, mode: :symmetric)

        y_g2_f16 =
          run_m4_native!(&Ops.qmm_plain/2, [x_g2_f16, qw_g2_f16])
          |> Nx.backend_transfer(Nx.BinaryBackend)
          |> Nx.as_type(:f32)
          |> Nx.to_flat_list()

        assert y_g2_f16 == List.duplicate(:math.pow(2.0, -10), 3)

        # K == 0 quantized matmul with M > 8 routes to NAX zero-fill natively without fallback
        x_k0 = Nx.broadcast(Nx.tensor(0.0, type: :bf16), {16, 0}) |> to_gpu()
        w_k0 = Nx.broadcast(Nx.tensor(0, type: :u32), {64, 0}) |> to_gpu()
        s_k0 = Nx.broadcast(Nx.tensor(1.0, type: :bf16), {64, 0}) |> to_gpu()
        b_k0 = Nx.broadcast(Nx.tensor(0.0, type: :bf16), {64, 0}) |> to_gpu()
        qw_k0 = Quantization.new(w_k0, s_k0, b_k0, bits: 4, group_size: 64, mode: :affine)
        y_k0 = run_m4_native!(&Ops.qmm_plain/2, [x_k0, qw_k0])
        assert max_abs_diff(y_k0, Nx.broadcast(0.0, {16, 64})) == 0.0
      end
    end

    @tag :gpu
    test "fused RMSNorm prologue and SwiGLU epilogue W4 g64 GEMV kernels match unfused Metal 4 and Mojo" do
      if metal4_test_enabled?() do
        require_metal4!()
        run_mojo? = System.get_env("MTL_SHADER_VALIDATION") != "1"

        for dtype <- [:bf16, :f16], mode <- [:affine, :symmetric] do
          # 1) RMSNorm + W4 g64 GEMV (odd N = 67, K = 256)
          # Affine standard weighted RMSNorm fuses into opcodes 105/106; symmetric/unweighted/cbg cleanly stay unfused
          x_f = rand_tensor({1, 256}, dtype, 1201, 0.4) |> to_gpu()

          g_f =
            rand_tensor({256}, dtype, 1202, 0.5)
            |> Nx.add(Nx.tensor(1.0, type: dtype))
            |> to_gpu()

          qw_f =
            quantize_weight(67, 256, dtype, seed: 1203, bits: 4, group_size: 64, mode: mode)
            |> to_gpu()

          {g_rms, _} = Dynamic.build_graph(&Ops.rms_qmm/3, [x_f, g_f, qw_f], device: :gpu)
          {:ok, p_rms} = Metal4Plan.compile(g_rms)
          {:ok, bin_rms, scr_rms} = Metal4Plan.encode(p_rms, {})

          if mode == :affine do
            assert Metal4Plan.Inspect.kernel_ids!(bin_rms) == [
                     if(dtype == :bf16, do: 105, else: 106)
                   ]

            assert scr_rms == 0
          else
            refute Enum.any?(Metal4Plan.Inspect.kernel_ids!(bin_rms), &(&1 in 105..110))
          end

          y_rms_m4 = run_m4_native!(&Ops.rms_qmm/3, [x_f, g_f, qw_f])
          n_rms_unfused = run_m4_native!(&Ops.rms_norm_fn/2, [x_f, g_f])
          y_rms_unfused = run_m4_native!(&Ops.qmm_plain/2, [n_rms_unfused, qw_f])
          assert max_abs_diff(y_rms_m4, y_rms_unfused) <= tol_for(Nx.type(y_rms_m4))

          if run_mojo? do
            y_rms_mojo = compile_mojo(&Ops.rms_qmm/3, [x_f, g_f, qw_f]).(x_f, g_f, qw_f)
            assert max_abs_diff(y_rms_m4, y_rms_mojo) <= tol_for(Nx.type(y_rms_m4))
          end

          # Unweighted RMSNorm + GEMV (has_gamma = false) cleanly stays unfused and exact
          {g_unw, _} = Dynamic.build_graph(&Ops.rms_unweighted_qmm/2, [x_f, qw_f], device: :gpu)
          {:ok, p_unw} = Metal4Plan.compile(g_unw)
          {:ok, bin_unw, _scr_unw} = Metal4Plan.encode(p_unw, {})
          refute Enum.any?(Metal4Plan.Inspect.kernel_ids!(bin_unw), &(&1 in 105..110))

          y_unw_m4 = run_m4_native!(&Ops.rms_unweighted_qmm/2, [x_f, qw_f])
          n_unw_unfused = run_m4_native!(&Ops.rms_norm_unweighted_fn/1, [x_f])
          y_unw_unfused = run_m4_native!(&Ops.qmm_plain/2, [n_unw_unfused, qw_f])
          assert max_abs_diff(y_unw_m4, y_unw_unfused) <= tol_for(Nx.type(y_unw_m4))

          if run_mojo? do
            y_unw_mojo = compile_mojo(&Ops.rms_unweighted_qmm/2, [x_f, qw_f]).(x_f, qw_f)
            assert max_abs_diff(y_unw_m4, y_unw_mojo) <= tol_for(Nx.type(y_unw_m4))
          end

          # cast_before_gamma + gamma_shift RMSNorm + GEMV cleanly stays unfused and exact
          {g_cbg, _} =
            Dynamic.build_graph(&Ops.rms_cbg_shift_qmm/3, [x_f, g_f, qw_f], device: :gpu)

          {:ok, p_cbg} = Metal4Plan.compile(g_cbg)
          {:ok, bin_cbg, _scr_cbg} = Metal4Plan.encode(p_cbg, {})
          refute Enum.any?(Metal4Plan.Inspect.kernel_ids!(bin_cbg), &(&1 in 105..110))

          y_cbg_m4 = run_m4_native!(&Ops.rms_cbg_shift_qmm/3, [x_f, g_f, qw_f])

          if run_mojo? do
            y_cbg_mojo = compile_mojo(&Ops.rms_cbg_shift_qmm/3, [x_f, g_f, qw_f]).(x_f, g_f, qw_f)
            assert max_abs_diff(y_cbg_m4, y_cbg_mojo) <= tol_for(Nx.type(y_cbg_m4))
          end

          # Negative-zero (-0.0), subnormal gamma_shift (1.0e-50 -> round_shift?), and subnormal/underflowing denom
          # must NOT fuse into RMS+GEMV (stay unfused and valid)
          if mode == :affine and dtype == :bf16 do
            <<neg_zero::float-little-32>> = <<0x80000000::unsigned-little-32>>
            {g_rms_base, _} = Dynamic.build_graph(&Ops.rms_qmm/3, [x_f, g_f, qw_f], device: :gpu)

            for patch <- [
                  %{gamma_shift: neg_zero},
                  %{gamma_shift: 1.0e-50},
                  %{denom: 1.0e-50},
                  %{denom: 1.0e-40}
                ] do
              stages_patched =
                Enum.map(g_rms_base.stages, fn
                  {:rms_norm, st} -> {:rms_norm, Map.merge(st, patch)}
                  other -> other
                end)

              g_patched = %{g_rms_base | stages: stages_patched}
              {:ok, p_patched} = Metal4Plan.compile(g_patched)
              {:ok, bin_patched, _scr_patched} = Metal4Plan.encode(p_patched, {})
              refute Enum.any?(Metal4Plan.Inspect.kernel_ids!(bin_patched), &(&1 in 105..110))
            end
          end

          # 2) GEMV + Split-SwiGLU (odd half_N = 65 -> N = 130, K = 4096) fuses for BOTH affine & symmetric
          x_sw = rand_tensor({1, 4096}, dtype, 1211, 0.05) |> to_gpu()

          gamma_sw =
            rand_tensor({4096}, dtype, 1212, 0.03)
            |> Nx.add(Nx.tensor(0.05, type: dtype))
            |> to_gpu()

          qw_sw =
            quantize_weight(130, 4096, dtype, seed: 1213, bits: 4, group_size: 64, mode: mode)
            |> to_gpu()

          {graph_sw, _} = Dynamic.build_graph(&Ops.qmm_swiglu/2, [x_sw, qw_sw], device: :gpu)
          {:ok, p_sw} = Metal4Plan.compile(graph_sw)
          {:ok, bin_sw, scr_sw} = Metal4Plan.encode(p_sw, {})

          assert Metal4Plan.Inspect.kernel_ids!(bin_sw) == [
                   if(dtype == :bf16, do: 107, else: 108)
                 ]

          assert scr_sw == 0

          y_sw_m4 = run_m4_native!(&Ops.qmm_swiglu/2, [x_sw, qw_sw])
          h_sw_unfused = run_m4_native!(&Ops.qmm_plain/2, [x_sw, qw_sw])
          y_sw_unfused = run_m4_native!(&Ops.split_swiglu/1, [h_sw_unfused])
          assert max_abs_diff(y_sw_m4, y_sw_unfused) == 0.0

          y_swu_m4 = run_m4_native!(&Ops.qmm_swiglu_silu_on_up/2, [x_sw, qw_sw])

          if run_mojo? do
            y_sw_mojo = compile_mojo(&Ops.qmm_swiglu/2, [x_sw, qw_sw]).(x_sw, qw_sw)
            assert max_abs_diff(y_sw_m4, y_sw_mojo) <= tol_for(Nx.type(y_sw_m4))

            y_swu_mojo = compile_mojo(&Ops.qmm_swiglu_silu_on_up/2, [x_sw, qw_sw]).(x_sw, qw_sw)
            assert max_abs_diff(y_swu_m4, y_swu_mojo) <= tol_for(Nx.type(y_swu_m4))
          end

          # 3) 3-way RMSNorm + GEMV + Split-SwiGLU (odd half_N = 65, K = 4096)
          # Affine fuses all 3 into 109/110 (0 scratch); symmetric fuses GEMV+SwiGLU into 107/108
          {g_rsw, _} =
            Dynamic.build_graph(&Ops.rms_qmm_swiglu/3, [x_sw, gamma_sw, qw_sw], device: :gpu)

          {:ok, p_rsw} = Metal4Plan.compile(g_rsw)
          {:ok, bin_rsw, scr_rsw} = Metal4Plan.encode(p_rsw, {})

          if mode == :affine do
            assert Metal4Plan.Inspect.kernel_ids!(bin_rsw) == [
                     if(dtype == :bf16, do: 109, else: 110)
                   ]

            assert scr_rsw == 0
          else
            assert List.last(Metal4Plan.Inspect.kernel_ids!(bin_rsw)) ==
                     if(dtype == :bf16, do: 107, else: 108)
          end

          y_rsw_m4 = run_m4_native!(&Ops.rms_qmm_swiglu/3, [x_sw, gamma_sw, qw_sw])
          n_rsw_unfused = run_m4_native!(&Ops.rms_norm_fn/2, [x_sw, gamma_sw])
          h_rsw_unfused = run_m4_native!(&Ops.qmm_plain/2, [n_rsw_unfused, qw_sw])
          y_rsw_unfused = run_m4_native!(&Ops.split_swiglu/1, [h_rsw_unfused])
          assert max_abs_diff(y_rsw_m4, y_rsw_unfused) <= tol_for(Nx.type(y_rsw_m4))

          {g_rsw2, _} =
            Dynamic.build_graph(&Ops.rms_qmm_swiglu_swapped/3, [x_sw, gamma_sw, qw_sw],
              device: :gpu
            )

          {:ok, p_rsw2} = Metal4Plan.compile(g_rsw2)
          {:ok, bin_rsw2, scr_rsw2} = Metal4Plan.encode(p_rsw2, {})

          if mode == :affine do
            assert Metal4Plan.Inspect.kernel_ids!(bin_rsw2) == [
                     if(dtype == :bf16, do: 109, else: 110)
                   ]

            assert scr_rsw2 == 0
          else
            assert List.last(Metal4Plan.Inspect.kernel_ids!(bin_rsw2)) ==
                     if(dtype == :bf16, do: 107, else: 108)
          end

          y_rsw2_m4 = run_m4_native!(&Ops.rms_qmm_swiglu_swapped/3, [x_sw, gamma_sw, qw_sw])

          if run_mojo? do
            y_rsw_mojo =
              compile_mojo(&Ops.rms_qmm_swiglu/3, [x_sw, gamma_sw, qw_sw]).(
                x_sw,
                gamma_sw,
                qw_sw
              )

            assert max_abs_diff(y_rsw_m4, y_rsw_mojo) <= tol_for(Nx.type(y_rsw_m4))

            y_rsw2_mojo =
              compile_mojo(&Ops.rms_qmm_swiglu_swapped/3, [x_sw, gamma_sw, qw_sw]).(
                x_sw,
                gamma_sw,
                qw_sw
              )

            assert max_abs_diff(y_rsw2_m4, y_rsw2_mojo) <= tol_for(Nx.type(y_rsw2_m4))
          end
        end

        # 4) Safety guards: multi-consumer RMSNorm and donated x == out must refuse fusion cleanly on Metal 4
        x_guard = rand_tensor({1, 128}, :bf16, 1251, 0.3) |> to_gpu()

        g_guard =
          rand_tensor({128}, :bf16, 1252, 0.3) |> Nx.add(Nx.tensor(1.0, type: :bf16)) |> to_gpu()

        qw_sq = quantize_weight(128, 128, :bf16, seed: 1253, bits: 4, group_size: 64) |> to_gpu()

        {g_multi, _} =
          Dynamic.build_graph(&Ops.rms_qmm_multi_use/3, [x_guard, g_guard, qw_sq], device: :gpu)

        {:ok, p_multi} = Metal4Plan.compile(g_multi)
        {:ok, bin_multi, _} = Metal4Plan.encode(p_multi, {})
        refute Enum.any?(Metal4Plan.Inspect.kernel_ids!(bin_multi), &(&1 in 105..110))
        {n_m4, y_m4} = run_m4_native!(&Ops.rms_qmm_multi_use/3, [x_guard, g_guard, qw_sq])

        if run_mojo? do
          {n_mj, y_mj} =
            compile_mojo(&Ops.rms_qmm_multi_use/3, [x_guard, g_guard, qw_sq]).(
              x_guard,
              g_guard,
              qw_sq
            )

          assert max_abs_diff(n_m4, n_mj) <= tol_for({:bf, 16})
          assert max_abs_diff(y_m4, y_mj) <= tol_for({:bf, 16})
        end

        # Donated x ({1, 128}) -> out ({1, 128}) must refuse RMS+QMM fusion so MSL 5.2 aliasing stays valid natively
        {g_don, _} =
          Dynamic.build_graph(&Ops.rms_qmm/3, [Nx.donatable(x_guard), g_guard, qw_sq],
            device: :gpu
          )

        {:ok, p_don} = Metal4Plan.compile(g_don)
        {:ok, bin_don, _} = Metal4Plan.encode(p_don, {})
        refute Enum.any?(Metal4Plan.Inspect.kernel_ids!(bin_don), &(&1 in 105..110))

        f_don =
          DarkFlameMaster.compile(&Ops.rms_qmm/3, [Nx.donatable(x_guard), g_guard, qw_sq],
            device: :gpu,
            metal4_native: true
          )

        x_don_copy = rand_tensor({1, 128}, :bf16, 1251, 0.3) |> to_gpu()
        y_don_m4 = f_don.(Nx.donatable(x_don_copy), g_guard, qw_sq)
        assert max_abs_diff(y_don_m4, y_m4) <= tol_for({:bf, 16})

        # Dynamic M graph must NOT fuse RMS+QMM when M is symbolic, and must run cleanly for both M=1 and M=4
        x_dyn_spec = DarkFlameMaster.dyn({:m, 128}, :bf16)

        {g_dyn, _} =
          Dynamic.build_graph(&Ops.rms_qmm/3, [x_dyn_spec, g_guard, qw_sq], device: :gpu)

        {:ok, p_dyn} = Metal4Plan.compile(g_dyn)
        {:ok, bin_dyn4, _} = Metal4Plan.encode(p_dyn, {4})
        refute Enum.any?(Metal4Plan.Inspect.kernel_ids!(bin_dyn4), &(&1 in 105..110))

        f_dyn =
          DarkFlameMaster.compile(&Ops.rms_qmm/3, [x_dyn_spec, g_guard, qw_sq],
            device: :gpu,
            metal4_native: true
          )

        x_m4_dyn = rand_tensor({4, 128}, :bf16, 1261, 0.3) |> to_gpu()
        y_d1 = f_dyn.(x_guard, g_guard, qw_sq)
        y_d4 = f_dyn.(x_m4_dyn, g_guard, qw_sq)
        assert max_abs_diff(y_d1, y_m4) <= tol_for({:bf, 16})

        if run_mojo? do
          y_d4_mj =
            compile_mojo(&Ops.rms_qmm/3, [x_m4_dyn, g_guard, qw_sq]).(x_m4_dyn, g_guard, qw_sq)

          assert_allclose_dtype(y_d4, y_d4_mj, {:bf, 16})
        end

        # Extreme-scale overflow safety through fused GEMV+SwiGLU and RMSNorm+GEMV+SwiGLU
        w_f_z =
          Nx.tensor(List.duplicate([0x00000001 | List.duplicate(0, 7)], 4), type: :u32)
          |> to_gpu()

        s_f_z = Nx.broadcast(Nx.tensor(:math.pow(2.0, 60), type: :bf16), {4, 1}) |> to_gpu()
        b_f_z = Nx.broadcast(Nx.tensor(-:math.pow(2.0, 60), type: :bf16), {4, 1}) |> to_gpu()
        qw_f_z = Quantization.new(w_f_z, s_f_z, b_f_z, bits: 4, group_size: 64, mode: :affine)

        x_f_big =
          Nx.tensor([[:math.pow(2.0, 100) | List.duplicate(0.0, 63)]], type: :bf16) |> to_gpu()

        y_fsw_z =
          run_m4_native!(&Ops.qmm_swiglu/2, [x_f_big, qw_f_z])
          |> Nx.backend_transfer(Nx.BinaryBackend)
          |> Nx.as_type(:f32)
          |> Nx.to_flat_list()

        assert y_fsw_z == [0.0, 0.0]

        # Unit-scale x + extreme gamma so RMSNorm stays finite (sq = 4.0, inv_rms ~= 4.0)
        # and feeds [2^100, -2^-60, 0, ...] directly into fused W4 GEMV + SwiGLU (kernel 109)
        x_rms_unit =
          Nx.tensor([[1.0, 1.0, 1.0, 1.0 | List.duplicate(0.0, 60)]], type: :bf16) |> to_gpu()

        g_rms_big =
          Nx.tensor([:math.pow(2.0, 98), -:math.pow(2.0, -62) | List.duplicate(0.0, 62)],
            type: :bf16
          )
          |> to_gpu()

        {g_frsw_big, _} =
          Dynamic.build_graph(&Ops.rms_qmm_swiglu/3, [x_rms_unit, g_rms_big, qw_f_z],
            device: :gpu
          )

        {:ok, p_frsw_big} = Metal4Plan.compile(g_frsw_big)
        {:ok, bin_frsw_big, scr_frsw_big} = Metal4Plan.encode(p_frsw_big, {})
        assert Metal4Plan.Inspect.kernel_ids!(bin_frsw_big) == [109]
        assert scr_frsw_big == 0

        n_rms_big = run_m4_native!(&Ops.rms_norm_fn/2, [x_rms_unit, g_rms_big])

        [n0_big, n1_big | _] =
          n_rms_big
          |> Nx.backend_copy(Nx.BinaryBackend)
          |> Nx.as_type(:f32)
          |> Nx.to_flat_list()

        assert_in_delta n0_big, :math.pow(2.0, 100), :math.pow(2.0, 94)
        assert_in_delta n1_big, -:math.pow(2.0, -60), :math.pow(2.0, -66)

        y_frsw_big = run_m4_native!(&Ops.rms_qmm_swiglu/3, [x_rms_unit, g_rms_big, qw_f_z])
        h_frsw_unfused = run_m4_native!(&Ops.qmm_plain/2, [n_rms_big, qw_f_z])
        y_frsw_unfused = run_m4_native!(&Ops.split_swiglu/1, [h_frsw_unfused])
        assert max_abs_diff(y_frsw_big, y_frsw_unfused) <= tol_for({:bf, 16})

        y_frsw_vals =
          y_frsw_big
          |> Nx.backend_transfer(Nx.BinaryBackend)
          |> Nx.as_type(:f32)
          |> Nx.to_flat_list()

        expected_swiglu = 1.0 / (1.0 + :math.exp(-1.0))
        assert length(y_frsw_vals) == 2

        Enum.each(y_frsw_vals, fn v ->
          assert is_float(v) and v > 0.7 and abs(v - expected_swiglu) <= tol_for({:bf, 16})
        end)
      end
    end

    @tag :gpu
    test "split capability flags staged_w4_ok and prefill_nax_ok select degraded native kernels cleanly" do
      if metal4_test_enabled?() do
        require_metal4!()

        # staged_w4_ok: false must NOT select staged64 kernels (91..94) and must match parity
        x_w4 = rand_tensor({64, 128}, :bf16, 511, 0.2) |> to_gpu()
        qw_w4 = quantize_weight(64, 128, :bf16, seed: 512, bits: 4, group_size: 64) |> to_gpu()
        {g_w4, _} = Dynamic.build_graph(&Ops.qmm_plain/2, [x_w4, qw_w4], device: :gpu)
        {:ok, p_deg_w4} = Metal4Plan.compile(g_w4, staged_w4_ok: false, prefill_nax_ok: true)
        {:ok, bin_w4, scr_w4} = Metal4Plan.encode(p_deg_w4, {})
        <<_hdr::binary-size(24), kid_w4::unsigned-little-16, _::binary>> = bin_w4
        refute kid_w4 in 91..94

        {:ok, ctx} = GPU.context()

        {:ok, [out_w4]} =
          GPU.exec_metal4(
            ctx,
            bin_w4,
            [x_w4.data.ref, qw_w4.packed.data.ref, qw_w4.scales.data.ref, qw_w4.biases.data.ref],
            [64 * 64 * 2],
            scr_w4,
            :device,
            []
          )

        {:ok, raw_w4} = NIF.gpu_to_binary(out_w4, 64 * 64 * 2)
        y_deg_w4 = Nx.from_binary(raw_w4, :bf16) |> Nx.reshape({64, 64})
        y_ref_w4 = compile_mojo(&Ops.qmm_plain/2, [x_w4, qw_w4]).(x_w4, qw_w4)
        assert max_abs_diff(y_deg_w4, y_ref_w4) <= tol_for({:bf, 16})

        # prefill_nax_ok: false must route BF16 FlashAttention to FlashDecode (50..55), never prefill NAX (56..59)
        q_fa = rand_tensor({1, 32, 4, 64}, :bf16, 521, 0.2) |> to_gpu()
        k_fa = rand_tensor({1, 32, 2, 64}, :bf16, 522, 0.2) |> to_gpu()
        v_fa = rand_tensor({1, 32, 2, 64}, :bf16, 523, 0.3) |> to_gpu()
        fa_fun = fn a, b, c -> Ops.flash_prefill_causal(a, b, c, scale: 0.125) end
        {g_fa, _} = Dynamic.build_graph(fa_fun, [q_fa, k_fa, v_fa], device: :gpu)
        {:ok, p_deg_fa} = Metal4Plan.compile(g_fa, staged_w4_ok: true, prefill_nax_ok: false)
        {:ok, bin_fa, scr_fa} = Metal4Plan.encode(p_deg_fa, {})
        kids_fa = Metal4Plan.Inspect.kernel_ids!(bin_fa)
        assert 50 in kids_fa
        refute Enum.any?(kids_fa, &(&1 in 56..59))

        {:ok, [out_fa]} =
          GPU.exec_metal4(
            ctx,
            bin_fa,
            [q_fa.data.ref, k_fa.data.ref, v_fa.data.ref],
            [1 * 32 * 4 * 64 * 2],
            scr_fa,
            :device,
            []
          )

        {:ok, raw_fa} = NIF.gpu_to_binary(out_fa, 1 * 32 * 4 * 64 * 2)
        y_deg_fa = Nx.from_binary(raw_fa, :bf16) |> Nx.reshape({1, 32, 4, 64})
        y_ref_fa = run_m4_native!(fa_fun, [q_fa, k_fa, v_fa])
        assert max_abs_diff(y_deg_fa, y_ref_fa) <= tol_for({:bf, 16})
      end
    end

    @tag :gpu
    test "all 3 residual epilogue modes (none, separate, donated in-place) for decode and prefill" do
      if metal4_test_enabled?() do
        require_metal4!()

        for {m, n, k, dtype} <- [
              {1, 128, 256, {:bf, 16}},
              {64, 128, 256, {:f, 16}},
              {77, 192, 256, {:bf, 16}},
              {128, 128, 256, {:bf, 16}}
            ] do
          x_gpu = rand_tensor({m, k}, dtype, 501, 0.2) |> to_gpu()
          qw_gpu = quantize_weight(n, k, dtype, seed: 502, bits: 4, group_size: 64) |> to_gpu()
          res_gpu = rand_tensor({m, n}, dtype, 503, 0.5) |> to_gpu()
          res_don = Nx.backend_copy(res_gpu, @gpu_backend)

          ref_fn = compile_mojo(&Ops.qmm_residual/3, [x_gpu, qw_gpu, res_gpu])
          y_ref = ref_fn.(x_gpu, qw_gpu, res_gpu)

          y_sep = run_m4_native!(&Ops.qmm_residual/3, [x_gpu, qw_gpu, res_gpu])
          assert max_abs_diff(y_sep, y_ref) <= tol_for(dtype)

          y_inpl = run_m4_native!(&Ops.qmm_residual/3, [x_gpu, qw_gpu, Nx.donatable(res_don)])
          assert max_abs_diff(y_inpl, y_ref) <= tol_for(dtype)
        end
      end
    end
  end

  describe "dense GEMM, RMSNorm, QKV-Post, FlashDecode, FlashAttention Prefill" do
    @tag :gpu
    test "dense GEMM NT, NN, batched, residual (separate + donated), self-add dot, ragged, and K == 0" do
      if metal4_test_enabled?() do
        require_metal4!()

        for dtype <- [{:bf, 16}, {:f, 16}, {:f, 32}] do
          a = rand_tensor({37, 73}, dtype, 601, 0.2) |> to_gpu()
          b_nt = rand_tensor({53, 73}, dtype, 602, 0.2) |> to_gpu()
          b_nn = rand_tensor({73, 53}, dtype, 603, 0.2) |> to_gpu()
          res = rand_tensor({37, 53}, dtype, 604, 0.2) |> to_gpu()
          res_don = Nx.backend_copy(res, @gpu_backend)

          y_nt = run_m4_native!(&Ops.dense_gemm_nt/2, [a, b_nt])
          r_nt = compile_mojo(&Ops.dense_gemm_nt/2, [a, b_nt]).(a, b_nt)
          assert max_abs_diff(y_nt, r_nt) <= tol_for(dtype)

          y_nn = run_m4_native!(&Ops.dense_gemm_nn/2, [a, b_nn])
          r_nn = compile_mojo(&Ops.dense_gemm_nn/2, [a, b_nn]).(a, b_nn)
          assert max_abs_diff(y_nn, r_nn) <= tol_for(dtype)

          y_res = run_m4_native!(&Ops.dense_gemm_nt_res/3, [a, b_nt, res])
          y_inpl = run_m4_native!(&Ops.dense_gemm_nt_res/3, [a, b_nt, Nx.donatable(res_don)])
          r_res = compile_mojo(&Ops.dense_gemm_nt_res/3, [a, b_nt, res]).(a, b_nt, res)
          assert max_abs_diff(y_res, r_res) <= tol_for(dtype)
          assert max_abs_diff(y_inpl, r_res) <= tol_for(dtype)
        end

        # Self-add dot: d = dot(a, b); Nx.add(d, d) is deliberately unsupported by Metal4Plan and falls back cleanly
        eye = Nx.eye({16, 16}, type: :f32) |> to_gpu()
        {g_self, _} = Dynamic.build_graph(&Ops.dense_gemm_nt_self_add/2, [eye, eye], device: :gpu)
        assert :unsupported == Metal4Plan.compile(g_self)

        assert_raise ArgumentError, ~r/metal4_native: true/, fn ->
          run_m4_native!(&Ops.dense_gemm_nt_self_add/2, [eye, eye])
        end

        y_self =
          DarkFlameMaster.compile(&Ops.dense_gemm_nt_self_add/2, [eye, eye],
            device: :gpu,
            metal4_native: :auto
          ).(eye, eye)

        expected_self = Nx.multiply(Nx.eye({16, 16}, type: :f32), 2.0)
        assert max_abs_diff(y_self, expected_self) <= 1.0e-4

        # Batched 3D GEMM
        ab = rand_tensor({3, 32, 64}, :bf16, 610, 0.2) |> to_gpu()
        bb = rand_tensor({3, 48, 64}, :bf16, 611, 0.2) |> to_gpu()
        yb = run_m4_native!(&Ops.dense_gemm_batched_nt/2, [ab, bb])
        rb = compile_mojo(&Ops.dense_gemm_batched_nt/2, [ab, bb]).(ab, bb)
        assert max_abs_diff(yb, rb) <= tol_for({:bf, 16})

        # K == 0 dense GEMM zeroing edge case
        a0 = Nx.broadcast(Nx.tensor(0.0, type: :f32), {8, 0}) |> to_gpu()
        b0 = Nx.broadcast(Nx.tensor(0.0, type: :f32), {16, 0}) |> to_gpu()
        y0 = run_m4_native!(&Ops.dense_gemm_nt/2, [a0, b0])
        assert max_abs_diff(y0, Nx.broadcast(0.0, {8, 16})) == 0.0
      end
    end

    @tag :gpu
    test "RMSNorm across bf16/f16/f32 and arbitrary cols" do
      if metal4_test_enabled?() do
        require_metal4!()

        for {rows, cols, dtype} <- [
              {4, 128, {:bf, 16}},
              {7, 300, {:f, 16}},
              {2, 4096, {:bf, 16}},
              {5, 1024, {:f, 32}}
            ] do
          x = rand_tensor({rows, cols}, dtype, 700 + cols, 0.5) |> to_gpu()
          w = rand_tensor({cols}, dtype, 701 + cols, 0.5) |> to_gpu()

          ym = run_m4_native!(&Ops.rms_norm_fn/2, [x, w])
          yr = compile_mojo(&Ops.rms_norm_fn/2, [x, w]).(x, w)
          assert max_abs_diff(ym, yr) <= tol_for(dtype)

          ymu = run_m4_native!(&Ops.rms_norm_unweighted_fn/1, [x])
          yru = compile_mojo(&Ops.rms_norm_unweighted_fn/1, [x]).(x)
          assert max_abs_diff(ymu, yru) <= tol_for(dtype)
        end
      end
    end

    @tag :gpu
    test "fused QKV-Post decode, prefill, and batch > 1 heads-first GQA" do
      if metal4_test_enabled?() do
        require_metal4!()

        for dtype <- [{:bf, 16}, {:f, 16}, {:f, 32}] do
          qkv = rand_tensor({1, 1, 1024}, dtype, 801, 0.3) |> to_gpu()
          qg = rand_tensor({128}, dtype, 802, 0.5) |> to_gpu()
          kg = rand_tensor({128}, dtype, 803, 0.5) |> to_gpu()
          cos = rand_tensor({1, 1, 1, 64}, dtype, 804, 0.5) |> to_gpu()
          sin = rand_tensor({1, 1, 1, 64}, dtype, 805, 0.5) |> to_gpu()
          kc = rand_tensor({1, 32, 2, 128}, dtype, 806, 0.1) |> to_gpu()
          vc = rand_tensor({1, 32, 2, 128}, dtype, 807, 0.1) |> to_gpu()
          pos = Nx.tensor(7, type: :s64) |> to_gpu()

          {qr, kr, vr} =
            compile_mojo(&Ops.qkv_post_decode/8, [qkv, qg, kg, cos, sin, kc, vc, pos]).(
              qkv,
              qg,
              kg,
              cos,
              sin,
              kc,
              vc,
              pos
            )

          {qm, km, vm} =
            run_m4_native!(&Ops.qkv_post_decode/8, [qkv, qg, kg, cos, sin, kc, vc, pos])

          assert max_abs_diff(qm, qr) <= tol_for(dtype)
          assert max_abs_diff(km, kr) <= tol_for(dtype)
          assert max_abs_diff(vm, vr) <= tol_for(dtype)

          kc_d = Nx.backend_copy(kc, @gpu_backend)
          vc_d = Nx.backend_copy(vc, @gpu_backend)

          {qd, kd, vd} =
            run_m4_native!(&Ops.qkv_post_decode/8, [
              qkv,
              qg,
              kg,
              cos,
              sin,
              Nx.donatable(kc_d),
              Nx.donatable(vc_d),
              pos
            ])

          assert max_abs_diff(qd, qr) <= tol_for(dtype)
          assert max_abs_diff(kd, kr) <= tol_for(dtype)
          assert max_abs_diff(vd, vr) <= tol_for(dtype)
        end

        # Prefill (S=16)
        qkv_p = rand_tensor({1, 16, 1024}, :bf16, 811, 0.3) |> to_gpu()
        qg_p = rand_tensor({128}, :bf16, 812, 0.5) |> to_gpu()
        kg_p = rand_tensor({128}, :bf16, 813, 0.5) |> to_gpu()
        cos_p = rand_tensor({1, 16, 1, 64}, :bf16, 814, 0.5) |> to_gpu()
        sin_p = rand_tensor({1, 16, 1, 64}, :bf16, 815, 0.5) |> to_gpu()
        kc_p = rand_tensor({1, 32, 2, 128}, :bf16, 816, 0.1) |> to_gpu()
        vc_p = rand_tensor({1, 32, 2, 128}, :bf16, 817, 0.1) |> to_gpu()

        {qr, kr, vr} =
          compile_mojo(&Ops.qkv_post_prefill/7, [qkv_p, qg_p, kg_p, cos_p, sin_p, kc_p, vc_p]).(
            qkv_p,
            qg_p,
            kg_p,
            cos_p,
            sin_p,
            kc_p,
            vc_p
          )

        {qm, km, vm} =
          run_m4_native!(&Ops.qkv_post_prefill/7, [qkv_p, qg_p, kg_p, cos_p, sin_p, kc_p, vc_p])

        assert max_abs_diff(qm, qr) <= tol_for({:bf, 16})
        assert max_abs_diff(km, kr) <= tol_for({:bf, 16})
        assert max_abs_diff(vm, vr) <= tol_for({:bf, 16})

        # Batch > 1 heads-first GQA: q_outer=[2, 4, 8], k_outer=[2, 2, 8], contiguous cache {4, 2, 8, 128}
        q_hf = rand_tensor({2, 4, 8, 128}, :f32, 821, 0.3) |> to_gpu()
        k_hf = rand_tensor({2, 2, 8, 128}, :f32, 822, 0.3) |> to_gpu()
        v_hf = rand_tensor({2, 2, 8, 128}, :f32, 823, 0.3) |> to_gpu()
        qg_hf = rand_tensor({128}, :f32, 824, 0.5) |> to_gpu()
        kg_hf = rand_tensor({128}, :f32, 825, 0.5) |> to_gpu()
        cos_hf = rand_tensor({2, 1, 8, 64}, :f32, 826, 0.5) |> to_gpu()
        sin_hf = rand_tensor({2, 1, 8, 64}, :f32, 827, 0.5) |> to_gpu()
        kc_hf = rand_tensor({4, 2, 8, 128}, :f32, 828, 0.1) |> to_gpu()
        vc_hf = rand_tensor({4, 2, 8, 128}, :f32, 829, 0.1) |> to_gpu()

        hf_args = [q_hf, k_hf, v_hf, qg_hf, kg_hf, cos_hf, sin_hf, kc_hf, vc_hf]

        {qhr, khr, vhr} =
          apply(compile_mojo(&Ops.qkv_post_batched_heads_first/9, hf_args), hf_args)

        {qhm, khm, vhm} = run_m4_native!(&Ops.qkv_post_batched_heads_first/9, hf_args)

        assert max_abs_diff(qhm, qhr) <= tol_for({:f, 32})
        assert max_abs_diff(khm, khr) <= tol_for({:f, 32})
        assert max_abs_diff(vhm, vhr) <= tol_for({:f, 32})
      end
    end

    @tag :gpu
    test "GQA FlashDecode parity, peaked logits, f32 small-weight accuracy, and V=2^127 overflow safety" do
      if metal4_test_enabled?() do
        require_metal4!()

        # Standard random + peaked-logit (|logit| reaching 10..30) parity against f32 CPU reference
        for {s_kv, d, dtype, qk_std} <- [
              {32, 64, {:bf, 16}, 0.2},
              {512, 128, {:bf, 16}, 0.2},
              {512, 128, {:f, 16}, 0.2},
              {512, 64, {:f, 32}, 0.2},
              {64, 128, {:bf, 16}, 3.0},
              {256, 128, {:f, 16}, 3.0},
              {256, 64, {:f, 32}, 3.0}
            ] do
          scale = 1.0 / :math.sqrt(d)
          q_cpu = rand_tensor({1, 1, 8, d}, dtype, 900 + d + s_kv, qk_std)
          k_cpu = rand_tensor({1, s_kv, 2, d}, dtype, 901 + d + s_kv, qk_std)
          v_cpu = rand_tensor({1, s_kv, 2, d}, dtype, 902 + d + s_kv, 0.3)
          q = to_gpu(q_cpu)
          k = to_gpu(k_cpu)
          v = to_gpu(v_cpu)

          mask_cpu = Nx.less_equal(Nx.iota({1, 1, 1, 1, s_kv}, axis: 4, type: :s64), div(s_kv, 2))
          mask = to_gpu(mask_cpu)

          f_masked = fn a, b, c, m -> Ops.gqa_flash_decode_masked(a, b, c, m, scale: scale) end
          ym = run_m4_native!(f_masked, [q, k, v, mask])

          yr =
            compile_cpu(f_masked, [
              Nx.as_type(q_cpu, :f32),
              Nx.as_type(k_cpu, :f32),
              Nx.as_type(v_cpu, :f32),
              mask_cpu
            ]).(
              Nx.as_type(q_cpu, :f32),
              Nx.as_type(k_cpu, :f32),
              Nx.as_type(v_cpu, :f32),
              mask_cpu
            )

          assert max_abs_diff(ym, yr) <= tol_for(dtype)

          f_unmasked = fn a, b, c -> Ops.gqa_flash_decode_unmasked(a, b, c, scale: scale) end
          yu = run_m4_native!(f_unmasked, [q, k, v])

          yru =
            compile_cpu(f_unmasked, [
              Nx.as_type(q_cpu, :f32),
              Nx.as_type(k_cpu, :f32),
              Nx.as_type(v_cpu, :f32)
            ]).(
              Nx.as_type(q_cpu, :f32),
              Nx.as_type(k_cpu, :f32),
              Nx.as_type(v_cpu, :f32)
            )

          assert max_abs_diff(yu, yru) <= tol_for(dtype)
        end

        # F32 FlashDecode in-lane smaller-mass accuracy: live keys at k=0 and k=4 (same simdgroup 0)
        # scores = [0, -125, -125, -125, 20, -125, ...] (scale=0.125) with V[0]=1e10, V[4]=0
        # Must preserve 1e10 * exp(-20) = ~20.611536 within one simdgroup's online softmax loop
        q_sm =
          Nx.tensor([1.0 | List.duplicate(0.0, 63)], type: :f32)
          |> Nx.broadcast({1, 1, 4, 64})

        k_sm_0 =
          Nx.tensor([0.0 | List.duplicate(0.0, 63)], type: :f32) |> Nx.broadcast({1, 1, 2, 64})

        k_sm_pad =
          Nx.tensor([-1000.0 | List.duplicate(0.0, 63)], type: :f32)
          |> Nx.broadcast({1, 3, 2, 64})

        k_sm_4 =
          Nx.tensor([160.0 | List.duplicate(0.0, 63)], type: :f32) |> Nx.broadcast({1, 1, 2, 64})

        k_sm_rest =
          Nx.tensor([-1000.0 | List.duplicate(0.0, 63)], type: :f32)
          |> Nx.broadcast({1, 27, 2, 64})

        k_sm = Nx.concatenate([k_sm_0, k_sm_pad, k_sm_4, k_sm_rest], axis: 1)

        v_sm_0 =
          Nx.tensor([1.0e10 | List.duplicate(0.0, 63)], type: :f32) |> Nx.broadcast({1, 1, 2, 64})

        v_sm_rest = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 31, 2, 64})
        v_sm = Nx.concatenate([v_sm_0, v_sm_rest], axis: 1)

        f_s1 = fn a, b, c -> Ops.gqa_flash_decode_unmasked(a, b, c, scale: 0.125) end
        y_sm = run_m4_native!(f_s1, [to_gpu(q_sm), to_gpu(k_sm), to_gpu(v_sm)])
        y_sm_val = y_sm |> Nx.backend_transfer(Nx.BinaryBackend) |> Nx.to_flat_list() |> hd()
        expected_sm = 1.0e10 * :math.exp(-20.0) / (1.0 + :math.exp(-20.0))
        assert abs(y_sm_val - expected_sm) <= 1.0e-3

        # Extreme score gap [0, -110] and [-110, 0] with V = [0, 2^127] must avoid exp2(-110*log2(e)) flush to 0
        huge_v = :math.pow(2.0, 127)

        q_gap =
          Nx.tensor([1.0 | List.duplicate(0.0, 63)], type: :f32) |> Nx.broadcast({1, 1, 4, 64})

        for {s0, s4} <- [{0.0, -880.0}, {-880.0, 0.0}] do
          k_g0 =
            Nx.tensor([s0 | List.duplicate(0.0, 63)], type: :f32) |> Nx.broadcast({1, 1, 2, 64})

          k_gp =
            Nx.tensor([-10000.0 | List.duplicate(0.0, 63)], type: :f32)
            |> Nx.broadcast({1, 3, 2, 64})

          k_g4 =
            Nx.tensor([s4 | List.duplicate(0.0, 63)], type: :f32) |> Nx.broadcast({1, 1, 2, 64})

          k_gr =
            Nx.tensor([-10000.0 | List.duplicate(0.0, 63)], type: :f32)
            |> Nx.broadcast({1, 27, 2, 64})

          k_gap = Nx.concatenate([k_g0, k_gp, k_g4, k_gr], axis: 1)

          v_big =
            Nx.tensor([huge_v | List.duplicate(0.0, 63)], type: :f32)
            |> Nx.broadcast({1, 1, 2, 64})

          v_z1 = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 1, 2, 64})
          v_z3 = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 3, 2, 64})
          v_z27 = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 27, 2, 64})

          v_gap =
            if s0 == 0.0 do
              Nx.concatenate([v_z1, v_z3, v_big, v_z27], axis: 1)
            else
              Nx.concatenate([v_big, v_z3, v_z1, v_z27], axis: 1)
            end

          y_gap =
            run_m4_native!(f_s1, [to_gpu(q_gap), to_gpu(k_gap), to_gpu(v_gap)])
            |> Nx.backend_transfer(Nx.BinaryBackend)
            |> Nx.to_flat_list()
            |> hd()

          expected_gap = huge_v * :math.exp(-110.0)
          assert y_gap > 0.0
          assert abs(y_gap - expected_gap) / expected_gap <= 1.0e-3
        end

        # BF16 fast FlashDecode tiny normal V = 2^-110 (~7.7e-34, well above v_scale denormal floor)
        tiny_bf16 = :math.pow(2.0, -110)
        q_t = Nx.broadcast(Nx.tensor(0.0, type: :bf16), {1, 1, 4, 128}) |> to_gpu()
        k_t = Nx.broadcast(Nx.tensor(0.0, type: :bf16), {1, 512, 2, 128}) |> to_gpu()
        v_t = Nx.broadcast(Nx.tensor(tiny_bf16, type: :bf16), {1, 512, 2, 128}) |> to_gpu()

        y_tiny =
          run_m4_native!(f_s1, [q_t, k_t, v_t])
          |> Nx.backend_transfer(Nx.BinaryBackend)
          |> Nx.as_type(:f32)
          |> Nx.to_flat_list()
          |> hd()

        assert y_tiny > 0.0
        assert abs(y_tiny - tiny_bf16) / tiny_bf16 <= 2.0e-2

        # Near-FLT_MAX V = 2^127 overflow safety across single-split (32) and multi-split (512)
        huge = :math.pow(2.0, 127)

        for {s_kv, d, dtype} <- [
              {32, 64, {:bf, 16}},
              {512, 128, {:bf, 16}},
              {32, 64, {:f, 32}},
              {512, 64, {:f, 32}}
            ] do
          qh = Nx.broadcast(Nx.tensor(0.0, type: dtype), {1, 1, 4, d}) |> to_gpu()
          kh = Nx.broadcast(Nx.tensor(0.0, type: dtype), {1, s_kv, 2, d}) |> to_gpu()
          vh = Nx.broadcast(Nx.tensor(huge, type: dtype), {1, s_kv, 2, d}) |> to_gpu()
          fh = fn a, b, c -> Ops.gqa_flash_decode_unmasked(a, b, c, scale: 0.125) end

          yh =
            run_m4_native!(fh, [qh, kh, vh])
            |> Nx.backend_transfer(Nx.BinaryBackend)
            |> Nx.as_type(:f32)

          assert Nx.all(Nx.logical_not(Nx.is_nan(yh))) |> Nx.to_number() == 1
          assert Nx.all(Nx.logical_not(Nx.is_infinity(yh))) |> Nx.to_number() == 1

          max_rel =
            Nx.divide(Nx.abs(Nx.subtract(yh, huge)), huge) |> Nx.reduce_max() |> Nx.to_number()

          assert max_rel <= 2.0e-2
        end

        # All-masked row produces NaN
        q = rand_tensor({1, 1, 4, 64}, :f32, 950, 0.2) |> to_gpu()
        k = rand_tensor({1, 64, 2, 64}, :f32, 951, 0.2) |> to_gpu()
        v = rand_tensor({1, 64, 2, 64}, :f32, 952, 0.2) |> to_gpu()
        all_false = Nx.broadcast(Nx.tensor(0, type: :u8), {1, 1, 1, 1, 64}) |> to_gpu()
        f_masked = fn a, b, c, m -> Ops.gqa_flash_decode_masked(a, b, c, m, scale: 0.125) end

        y_nan =
          run_m4_native!(f_masked, [q, k, v, all_false])
          |> Nx.backend_transfer(Nx.BinaryBackend)

        assert Nx.all(Nx.is_nan(y_nan)) |> Nx.to_number() == 1
      end
    end

    @tag :gpu
    test "FlashAttention Prefill parity, peaked logits, V=2^127, extreme negative logits, and s_kv==0" do
      if metal4_test_enabled?() do
        require_metal4!()

        for {s_q, s_kv, d, dtype, causal?, qk_std} <- [
              {64, 64, 64, {:bf, 16}, true, 0.2},
              {64, 64, 128, {:bf, 16}, true, 0.2},
              {37, 53, 128, {:f, 16}, false, 0.2},
              {37, 37, 64, {:f, 32}, true, 0.2},
              {128, 128, 128, {:f, 16}, true, 0.2},
              # Peaked logits (|logit| reaching 10..30) checked against f32 CPU reference
              {64, 64, 128, {:bf, 16}, true, 3.0},
              {64, 64, 128, {:bf, 16}, false, 3.0},
              {64, 64, 64, {:f, 16}, true, 3.0},
              {32, 32, 64, {:f, 32}, true, 3.0}
            ] do
          scale = 1.0 / :math.sqrt(d)
          q_cpu = rand_tensor({1, s_q, 8, d}, dtype, 1000 + s_q + d, qk_std)
          k_cpu = rand_tensor({1, s_kv, 2, d}, dtype, 1001 + s_kv + d, qk_std)
          v_cpu = rand_tensor({1, s_kv, 2, d}, dtype, 1002 + d, 0.3)
          q = to_gpu(q_cpu)
          k = to_gpu(k_cpu)
          v = to_gpu(v_cpu)

          fun =
            if causal? do
              fn a, b, c -> Ops.flash_prefill_causal(a, b, c, scale: scale) end
            else
              fn a, b, c -> Ops.flash_prefill_noncausal(a, b, c, scale: scale) end
            end

          ym = run_m4_native!(fun, [q, k, v])

          yr =
            compile_cpu(fun, [
              Nx.as_type(q_cpu, :f32),
              Nx.as_type(k_cpu, :f32),
              Nx.as_type(v_cpu, :f32)
            ]).(
              Nx.as_type(q_cpu, :f32),
              Nx.as_type(k_cpu, :f32),
              Nx.as_type(v_cpu, :f32)
            )

          diff = max_abs_diff(ym, yr)

          assert diff <= tol_for(dtype),
                 "FA prefill #{s_q}x#{s_kv} D=#{d} #{inspect(dtype)} causal=#{causal?} std=#{qk_std}: diff=#{diff}"
        end

        # BF16 and F16 causal prefill exact rounded-weight renormalization:
        # Must produce ZERO +Inf at V = BF16_MAX / F16_MAX across rows 0..31 (including 13, 15, 26, 30 visible keys)
        # AND 0-ULP exact uniform V = 3.0 on every causal row!
        bf16_max = 3.3895313892515355e38
        f16_max = 65_504.0

        for {dtype, vmax} <- [{{:bf, 16}, bf16_max}, {{:f, 16}, f16_max}], d <- [64, 128] do
          qc = Nx.broadcast(Nx.tensor(0.0, type: dtype), {1, 32, 4, d}) |> to_gpu()
          kc = Nx.broadcast(Nx.tensor(0.0, type: dtype), {1, 32, 2, d}) |> to_gpu()
          vc_max = Nx.broadcast(Nx.tensor(vmax, type: dtype), {1, 32, 2, d}) |> to_gpu()
          vc_three = Nx.broadcast(Nx.tensor(3.0, type: dtype), {1, 32, 2, d}) |> to_gpu()
          fc = fn a, b, c -> Ops.flash_prefill_causal(a, b, c, scale: 0.125) end

          y_max =
            run_m4_native!(fc, [qc, kc, vc_max])
            |> Nx.backend_transfer(Nx.BinaryBackend)
            |> Nx.as_type(:f32)

          assert Nx.all(Nx.logical_not(Nx.is_nan(y_max))) |> Nx.to_number() == 1
          assert Nx.all(Nx.logical_not(Nx.is_infinity(y_max))) |> Nx.to_number() == 1

          max_rel_c =
            Nx.divide(Nx.abs(Nx.subtract(y_max, vmax)), vmax)
            |> Nx.reduce_max()
            |> Nx.to_number()

          assert max_rel_c <= 1.0e-2

          y_three =
            run_m4_native!(fc, [qc, kc, vc_three])
            |> Nx.backend_transfer(Nx.BinaryBackend)
            |> Nx.as_type(:f32)

          assert max_abs_diff(y_three, Nx.broadcast(3.0, {1, 32, 4, d})) == 0.0
        end

        # F32 FlashPrefill extreme score gap [0, -110] with V = [0, 2^127] avoids underflow flush to 0
        q_pf_gap =
          Nx.tensor([1.0 | List.duplicate(0.0, 63)], type: :f32) |> Nx.broadcast({1, 32, 4, 64})

        k_pf_0 =
          Nx.tensor([0.0 | List.duplicate(0.0, 63)], type: :f32) |> Nx.broadcast({1, 1, 2, 64})

        k_pf_1 =
          Nx.tensor([-880.0 | List.duplicate(0.0, 63)], type: :f32) |> Nx.broadcast({1, 1, 2, 64})

        k_pf_r =
          Nx.tensor([-10000.0 | List.duplicate(0.0, 63)], type: :f32)
          |> Nx.broadcast({1, 30, 2, 64})

        k_pf_gap = Nx.concatenate([k_pf_0, k_pf_1, k_pf_r], axis: 1)

        v_pf_0 = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 1, 2, 64})

        v_pf_1 =
          Nx.tensor([:math.pow(2.0, 127) | List.duplicate(0.0, 63)], type: :f32)
          |> Nx.broadcast({1, 1, 2, 64})

        v_pf_r = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 30, 2, 64})
        v_pf_gap = Nx.concatenate([v_pf_0, v_pf_1, v_pf_r], axis: 1)

        f_pf_nc = fn a, b, c -> Ops.flash_prefill_noncausal(a, b, c, scale: 0.125) end

        y_pf_gap =
          run_m4_native!(f_pf_nc, [to_gpu(q_pf_gap), to_gpu(k_pf_gap), to_gpu(v_pf_gap)])
          |> Nx.backend_transfer(Nx.BinaryBackend)
          |> Nx.to_flat_list()
          |> hd()

        exp_pf_gap = :math.pow(2.0, 127) * :math.exp(-110.0)
        assert y_pf_gap > 0.0
        assert abs(y_pf_gap - exp_pf_gap) / exp_pf_gap <= 1.0e-3

        # F32 2-tile FlashPrefill (S_kv=33) cross-tile log2 scaling when d_a <= -120 but alog2_o > -120
        q_pf2 =
          Nx.tensor([1.0 | List.duplicate(0.0, 63)], type: :f32) |> Nx.broadcast({1, 16, 1, 64})

        k_pf2_0 = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 32, 1, 64})

        k_pf2_1 =
          Nx.tensor([84.0 | List.duplicate(0.0, 63)], type: :f32) |> Nx.broadcast({1, 1, 1, 64})

        k_pf2 = Nx.concatenate([k_pf2_0, k_pf2_1], axis: 1)

        v_pf2_0 =
          Nx.tensor([:math.pow(2.0, 120) | List.duplicate(0.0, 63)], type: :f32)
          |> Nx.broadcast({1, 32, 1, 64})

        v_pf2_1 = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 1, 1, 64})
        v_pf2 = Nx.concatenate([v_pf2_0, v_pf2_1], axis: 1)

        f_pf2_nc = fn a, b, c -> Ops.flash_prefill_noncausal(a, b, c, scale: 1.0) end

        y_pf2 =
          run_m4_native!(f_pf2_nc, [to_gpu(q_pf2), to_gpu(k_pf2), to_gpu(v_pf2)])
          |> Nx.backend_transfer(Nx.BinaryBackend)
          |> Nx.to_flat_list()
          |> hd()

        exp_pf2 = 32.0 * :math.pow(2.0, 120) * :math.exp(-84.0) / (1.0 + 32.0 * :math.exp(-84.0))
        assert y_pf2 > 0.0
        assert abs(y_pf2 - exp_pf2) / exp_pf2 <= 1.0e-3

        # BF16 FlashPrefill V = 2^127 overflow safety (tile-normalized convex merge)
        huge = :math.pow(2.0, 127)

        for d <- [64, 128] do
          qh = Nx.broadcast(Nx.tensor(0.0, type: :bf16), {1, 32, 4, d}) |> to_gpu()
          kh = Nx.broadcast(Nx.tensor(0.0, type: :bf16), {1, 32, 2, d}) |> to_gpu()
          vh = Nx.broadcast(Nx.tensor(huge, type: :bf16), {1, 32, 2, d}) |> to_gpu()
          fh = fn a, b, c -> Ops.flash_prefill_noncausal(a, b, c, scale: 0.125) end

          yh =
            run_m4_native!(fh, [qh, kh, vh])
            |> Nx.backend_transfer(Nx.BinaryBackend)
            |> Nx.as_type(:f32)

          assert Nx.all(Nx.logical_not(Nx.is_nan(yh))) |> Nx.to_number() == 1
          assert Nx.all(Nx.logical_not(Nx.is_infinity(yh))) |> Nx.to_number() == 1

          max_rel =
            Nx.divide(Nx.abs(Nx.subtract(yh, huge)), huge) |> Nx.reduce_max() |> Nx.to_number()

          assert max_rel <= 2.0e-2
        end

        # BF16 FlashPrefill pre-max log2(e) overflow safety:
        # Q = 2^64 * e0, K = -1.75 * 2^63 * e0 -> Q*K = -1.75 * 2^127 (finite),
        # * scale(0.99) = -1.7325 * 2^127 (finite), * log2(e) = -2.50 * 2^127 (< -FLT_MAX)!
        # Would overflow to -inf -> NaN if log2(e) were multiplied before row_max.
        q_row = [:math.pow(2.0, 64) | List.duplicate(0.0, 63)]
        k_row = [-1.75 * :math.pow(2.0, 63) | List.duplicate(0.0, 63)]
        q_ext = Nx.tensor(q_row, type: :bf16) |> Nx.broadcast({1, 32, 4, 64}) |> to_gpu()
        k_ext = Nx.tensor(k_row, type: :bf16) |> Nx.broadcast({1, 32, 2, 64}) |> to_gpu()
        v_ext = Nx.broadcast(Nx.tensor(1.0, type: :bf16), {1, 32, 2, 64}) |> to_gpu()
        f_ext = fn a, b, c -> Ops.flash_prefill_noncausal(a, b, c, scale: 0.99) end

        y_ext =
          run_m4_native!(f_ext, [q_ext, k_ext, v_ext])
          |> Nx.backend_transfer(Nx.BinaryBackend)
          |> Nx.as_type(:f32)

        assert Nx.all(Nx.logical_not(Nx.is_nan(y_ext))) |> Nx.to_number() == 1
        assert max_abs_diff(y_ext, Nx.broadcast(1.0, {1, 32, 4, 64})) <= 1.0e-2

        # Dynamic FlashAttention with s_kv == 0 while s_q > 0 must reject at encode time (never leave output unwritten)
        f_dyn = fn a, b, c -> Ops.flash_prefill_noncausal(a, b, c, scale: 0.125) end

        {g_dyn, _} =
          Dynamic.build_graph(
            f_dyn,
            [
              DarkFlameMaster.dyn({1, 4, 2, 64}, :f32),
              DarkFlameMaster.dyn({1, :skv, 2, 64}, :f32),
              DarkFlameMaster.dyn({1, :skv, 2, 64}, :f32)
            ],
            device: :gpu
          )

        {:ok, m4_dyn} = Metal4Plan.compile(g_dyn)
        assert :unsupported == Metal4Plan.encode(m4_dyn, {0})
      end
    end
  end

  describe "SplitSwiGLU, QuantDequant, Gather, Slice, PutSlice, Iota, Elem, Cast, ArgReduce" do
    @tag :gpu
    test "SplitSwiGLU, QuantDequant, Gather (including empty table), Slice, PutSlice, Iota" do
      if metal4_test_enabled?() do
        require_metal4!()

        for {rows, width, dtype} <- [
              {19, 310, {:bf, 16}},
              {19, 310, {:f, 16}},
              {19, 310, {:f, 32}},
              {16, 1024, {:bf, 16}},
              {16, 1024, {:f, 16}}
            ] do
          gu = rand_tensor({rows, width}, dtype, 1101 + width, 0.5) |> to_gpu()
          ym = run_m4_native!(&Ops.split_swiglu/1, [gu])
          yr = compile_mojo(&Ops.split_swiglu/1, [gu]).(gu)
          assert max_abs_diff(ym, yr) <= tol_for(dtype)
        end

        for {bits, gs, mode, dtype} <- [
              {4, 32, :affine, {:bf, 16}},
              {4, 64, :symmetric, {:f, 16}},
              {8, 128, :affine, {:f, 32}}
            ] do
          qw_dq =
            quantize_weight(32, 256, dtype,
              seed: 1105 + bits,
              bits: bits,
              group_size: gs,
              mode: mode
            )
            |> to_gpu()

          ydq = run_m4_native!(&Ops.dequant_table/1, [qw_dq])
          rdq = compile_mojo(&Ops.dequant_table/1, [qw_dq]).(qw_dq)
          assert max_abs_diff(ydq, rdq) <= tol_for(dtype)
        end

        qw_emb =
          quantize_weight(64, 256, {:bf, 16}, seed: 1110, bits: 4, group_size: 64) |> to_gpu()

        for idx_type <- [:s64, :s32] do
          ids = Nx.tensor([3, 17, 0, 63, 12], type: idx_type) |> to_gpu()
          fun = fn t, p, s, b -> Ops.embed_gather_dequant(t, p, s, b, bits: 4, group_size: 64) end

          ym =
            run_m4_native!(fun, [ids, qw_emb.packed, qw_emb.scales, qw_emb.biases])

          yr =
            compile_mojo(fun, [ids, qw_emb.packed, qw_emb.scales, qw_emb.biases]).(
              ids,
              qw_emb.packed,
              qw_emb.scales,
              qw_emb.biases
            )

          assert max_abs_diff(ym, yr) <= tol_for({:bf, 16})
        end

        # Gather from empty table {0, 4} (direct input and 0-row end-of-buffer slice) zero-fills natively
        empty_tbl = Nx.broadcast(Nx.tensor(0.0, type: :f32), {0, 4}) |> to_gpu()
        g_idx = Nx.tensor([0, 1], type: :s64) |> to_gpu()

        y_empty =
          run_m4_native!(&Ops.gather_1d_rows/2, [empty_tbl, g_idx])
          |> Nx.backend_transfer(Nx.BinaryBackend)

        assert Nx.to_flat_list(y_empty) == List.duplicate(0.0, 8)

        nonempty_tbl = Nx.iota({4, 4}, type: :f32) |> to_gpu()

        y_empty_slice =
          run_m4_native!(
            fn t, idx -> Nx.take(Nx.slice(t, [4, 0], [0, 4]), idx, axis: 0) end,
            [nonempty_tbl, g_idx]
          )
          |> Nx.backend_transfer(Nx.BinaryBackend)

        assert Nx.to_flat_list(y_empty_slice) == List.duplicate(0.0, 8)

        # Dynamic clamped_static slice
        dyn_fn =
          Dynamic.compile(
            &Ops.slice_last_row/1,
            [DarkFlameMaster.dyn({1, :seq, 128}, :bf16)],
            device: :gpu,
            metal4_native: true
          )

        h = rand_tensor({1, 29, 128}, :bf16, 1120, 0.3) |> to_gpu()
        before = GPU.metal4_bridge_info().exec_count
        ym = dyn_fn.(h)
        assert GPU.metal4_bridge_info().exec_count > before
        yr = compile_mojo(&Ops.slice_last_row/1, [h]).(h)
        assert max_abs_diff(ym, yr) == 0.0

        # PutSlice dynamic
        tgt = rand_tensor({1, 16, 64}, :bf16, 1121, 0.1) |> to_gpu()
        sl = rand_tensor({1, 1, 64}, :bf16, 1122, 0.5) |> to_gpu()
        pos = Nx.tensor(9, type: :s64) |> to_gpu()
        yp = run_m4_native!(&Ops.put_slice_dyn/3, [tgt, sl, pos])
        yrp = compile_mojo(&Ops.put_slice_dyn/3, [tgt, sl, pos]).(tgt, sl, pos)
        assert max_abs_diff(yp, yrp) == 0.0

        # Iota valid mask
        mf = fn p -> Ops.iota_valid_mask(p, max_seq: 64) end
        assert max_abs_diff(run_m4_native!(mf, [pos]), compile_mojo(mf, [pos]).(pos)) == 0.0
      end
    end

    @tag :gpu
    test "native single-op elem_unary, elem_binary (including commutative donated-b), cast clamping, and donated multi-output safety" do
      if metal4_test_enabled?() do
        require_metal4!()

        # Single-op unary kernels executed genuinely on Metal 4 (separate + donated in-place)
        for dtype <- [{:bf, 16}, {:f, 16}, {:f, 32}] do
          x_pos =
            rand_tensor({16, 64}, dtype, 1130, 0.4)
            |> Nx.abs()
            |> Nx.add(Nx.tensor(0.25, type: dtype))
            |> to_gpu()

          x_any = rand_tensor({16, 64}, dtype, 1131, 0.5) |> to_gpu()

          for {fun, inp} <- [
                {&Ops.elem_unary_negate/1, x_any},
                {&Ops.elem_unary_sigmoid/1, x_any},
                {&Ops.elem_unary_exp/1, x_any},
                {&Ops.elem_unary_rsqrt/1, x_pos},
                {&Ops.elem_unary_abs/1, x_any},
                {&Ops.elem_unary_sqrt/1, x_pos},
                {&Ops.elem_unary_silu/1, x_any}
              ] do
            ym = run_m4_native!(fun, [inp])
            yr = compile_mojo(fun, [inp]).(inp)
            # f16 exp/rsqrt near magnitude 2.0 has 1 ULP == 2^-9 == 0.001953125
            elem_tol = if dtype == {:f, 16}, do: 2.5e-3, else: tol_for(dtype)
            assert max_abs_diff(ym, yr) <= elem_tol

            inp_don = Nx.backend_copy(inp, @gpu_backend)
            yd = run_m4_native!(fun, [Nx.donatable(inp_don)])
            assert max_abs_diff(yd, yr) <= elem_tol
          end
        end

        # Single-op binary kernels including donated-a and commutative donated-b
        a = rand_tensor({16, 64}, :bf16, 1140, 0.4) |> to_gpu()

        b =
          rand_tensor({16, 64}, :bf16, 1141, 0.4)
          |> Nx.abs()
          |> Nx.add(Nx.tensor(0.5, type: :bf16))
          |> to_gpu()

        for fun <- [
              &Ops.elem_binary_add/2,
              &Ops.elem_binary_sub/2,
              &Ops.elem_binary_mul/2,
              &Ops.elem_binary_div/2,
              &Ops.elem_binary_max/2,
              &Ops.elem_binary_min/2
            ] do
          ym = run_m4_native!(fun, [a, b])
          yr = compile_mojo(fun, [a, b]).(a, b)
          assert max_abs_diff(ym, yr) <= tol_for({:bf, 16})

          a_don = Nx.backend_copy(a, @gpu_backend)
          yd_a = run_m4_native!(fun, [Nx.donatable(a_don), b])
          assert max_abs_diff(yd_a, yr) <= tol_for({:bf, 16})
        end

        # Commutative binary ops with donated second operand (b == out) execute natively!
        for fun <- [
              &Ops.elem_binary_add/2,
              &Ops.elem_binary_mul/2,
              &Ops.elem_binary_max/2,
              &Ops.elem_binary_min/2
            ] do
          b_don = Nx.backend_copy(b, @gpu_backend)
          yd_b = run_m4_native!(fun, [a, Nx.donatable(b_don)])
          yr = compile_mojo(fun, [a, b]).(a, b)
          assert max_abs_diff(yd_b, yr) <= tol_for({:bf, 16})
        end

        # Cast including float->int NaN->0 and range clamping
        assert max_abs_diff(
                 run_m4_native!(&Ops.elem_cast_bf16_to_f32/1, [a]),
                 compile_mojo(&Ops.elem_cast_bf16_to_f32/1, [a]).(a)
               ) == 0.0

        edge_f32 = Nx.tensor([-1.0e20, -5.0, 42.9, 1.0e20, :nan], type: :f32) |> to_gpu()

        u8_res =
          run_m4_native!(&Ops.elem_cast_f32_to_u8/1, [edge_f32])
          |> Nx.backend_transfer(Nx.BinaryBackend)

        assert Nx.to_flat_list(u8_res) == [0, 0, 42, 255, 0]

        edge_s32 = Nx.tensor([-1.0e30, 1.0e30, :nan, -3.7, 7.2], type: :f32) |> to_gpu()

        s32_m4 =
          run_m4_native!(&Ops.elem_cast_f32_to_s32/1, [edge_s32])
          |> Nx.backend_transfer(Nx.BinaryBackend)

        s32_cpu =
          compile_cpu(&Ops.elem_cast_f32_to_s32/1, [Nx.backend_copy(edge_s32, Nx.BinaryBackend)]).(
            Nx.backend_copy(edge_s32, Nx.BinaryBackend)
          )

        assert Nx.to_flat_list(s32_m4) == Nx.to_flat_list(s32_cpu)

        # Single-rounded integer -> bf16 cast (0x01010001 must round once to 0x01020000 = 16908288.0)
        s32_tie = Nx.tensor([0x01010001, -0x01010001], type: :s32) |> to_gpu()

        bf_s32 =
          run_m4_native!(&Ops.elem_cast_s32_to_bf16/1, [s32_tie])
          |> Nx.backend_transfer(Nx.BinaryBackend)
          |> Nx.as_type(:f32)

        assert Nx.to_flat_list(bf_s32) == [16_908_288.0, -16_908_288.0]

        s64_tie = Nx.tensor([0x01010001, -0x01010001], type: :s64) |> to_gpu()

        bf_s64 =
          run_m4_native!(&Ops.elem_cast_s64_to_bf16/1, [s64_tie])
          |> Nx.backend_transfer(Nx.BinaryBackend)
          |> Nx.as_type(:f32)

        assert Nx.to_flat_list(bf_s64) == [16_908_288.0, -16_908_288.0]

        # Scalar constant dtype rounding matches Mojo to 0 ULP in bf16 and f16,
        # including single-rounded bf16 constants that double-rounding via f32 corrupts.
        for dtype <- [{:bf, 16}, {:f, 16}] do
          xc = Nx.tensor([1.0, 2.0, -3.5, 0.25], type: dtype) |> to_gpu()
          fc = fn t -> Ops.elem_add_const(t, c: 1.002) end
          ym_c = run_m4_native!(fc, [xc])
          yr_c = compile_mojo(fc, [xc]).(xc)
          assert max_abs_diff(ym_c, yr_c) == 0.0
        end

        bf_zeros = Nx.tensor([0.0, 0.0], type: :bf16) |> to_gpu()

        for {c_val, expected} <- [
              {16_842_753, 16_908_288.0},
              {16_842_753.0, 16_908_288.0},
              {-16_842_753, -16_908_288.0},
              {16_842_752, 16_777_216.0}
            ] do
          fc_sr = fn t -> Ops.elem_add_const(t, c: c_val) end
          ym_sr = run_m4_native!(fc_sr, [bf_zeros])
          ym_cpu = Nx.backend_transfer(ym_sr, Nx.BinaryBackend)

          ym_vals =
            ym_cpu
            |> Nx.as_type(:f32)
            |> Nx.to_flat_list()

          assert ym_vals == [expected, expected]
          yr_sr = compile_mojo(fc_sr, [bf_zeros]).(bf_zeros)
          assert max_abs_diff(ym_cpu, yr_sr) == 0.0
        end

        # Callback-only graph must still validate strict metal4_native: true constraints
        assert_raise ArgumentError, ~r/metal4_native: true requires device_id: 0/, fn ->
          Dynamic.compile(
            fn x -> Nx.runtime_call(x, x, fn t, _opts -> t end) end,
            [Nx.tensor([1.0, 2.0], type: :f32)],
            device: :gpu,
            device_id: 1,
            metal4_native: true
          )
        end

        # Non-representable > FLT_MAX constant under :auto falls back cleanly without crashing
        x_f32 = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32) |> to_gpu()
        big_c_fun = fn t -> Ops.elem_add_const(t, c: 1.0e50) end
        {g_bigc, _} = Dynamic.build_graph(big_c_fun, [x_f32], device: :gpu)
        assert :unsupported == Metal4Plan.compile(g_bigc)

        # Donated multi-output fused_elem is rejected by precompiled-only Metal4Plan (gpu_jit: false)
        x_multi = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32) |> to_gpu()

        {g_multi, _} =
          Dynamic.build_graph(&Ops.multi_output_fused_elem/1, [x_multi], device: :gpu)

        assert :unsupported == Metal4Plan.compile(g_multi, gpu_jit: false)

        multi_fn =
          DarkFlameMaster.compile(&Ops.multi_output_fused_elem/1, [Nx.donatable(x_multi)],
            device: :gpu
          )

        {o1, o2} = multi_fn.(Nx.donatable(x_multi))
        assert Nx.to_flat_list(Nx.backend_transfer(o1, Nx.BinaryBackend)) == [2.0, 3.0, 4.0, 5.0]
        assert Nx.to_flat_list(Nx.backend_transfer(o2, Nx.BinaryBackend)) == [2.0, 4.0, 6.0, 8.0]

        x_pair = Nx.tensor([0.0, 1.0, -1.0, 2.0], type: :f32) |> to_gpu()

        pair_fn =
          DarkFlameMaster.compile(&Ops.multi_output_unary_pair/1, [Nx.donatable(x_pair)],
            device: :gpu
          )

        {p1, p2} = pair_fn.(Nx.donatable(x_pair))
        assert max_abs_diff(p1, Nx.tensor([0.0, -1.0, 1.0, -2.0], type: :f32)) <= 1.0e-5
        assert max_abs_diff(p2, Nx.exp(Nx.tensor([0.0, 1.0, -1.0, 2.0], type: :f32))) <= 1.0e-5
      end
    end

    @tag :gpu
    test "ArgReduce argmax/argmin with low/high tie-breaks and NaN propagation" do
      if metal4_test_enabled?() do
        require_metal4!()

        ties = Nx.tensor([1.0, 5.0, 2.0, 5.0, -3.0, -3.0], type: :f32) |> to_gpu()
        assert run_m4_native!(&Ops.argmax_low/1, [ties]) |> Nx.to_number() == 1
        assert run_m4_native!(&Ops.argmax_high/1, [ties]) |> Nx.to_number() == 3
        assert run_m4_native!(&Ops.argmin_low/1, [ties]) |> Nx.to_number() == 4

        logits = rand_tensor({151_936}, :bf16, 1200, 1.0) |> to_gpu()
        m4_idx = run_m4_native!(&Ops.argmax_low/1, [logits]) |> Nx.to_number()
        mojo_idx = compile_mojo(&Ops.argmax_low/1, [logits]).(logits) |> Nx.to_number()
        assert m4_idx == mojo_idx

        big_ties =
          Nx.broadcast(Nx.tensor(0.0, type: :f32), {20_000})
          |> Nx.indexed_put(Nx.tensor([[1234], [17_890]]), Nx.tensor([9.5, 9.5], type: :f32))
          |> to_gpu()

        assert run_m4_native!(&Ops.argmax_low/1, [big_ties]) |> Nx.to_number() == 1234
        assert run_m4_native!(&Ops.argmax_high/1, [big_ties]) |> Nx.to_number() == 17_890

        big_nan =
          Nx.broadcast(Nx.tensor(1.0, type: :f32), {20_000})
          |> Nx.indexed_put(Nx.tensor([[500], [18_500]]), Nx.tensor([:nan, :nan], type: :f32))
          |> to_gpu()

        m4_big_nan = run_m4_native!(&Ops.argmax_low/1, [big_nan]) |> Nx.to_number()

        cpu_big_nan =
          compile_cpu(&Ops.argmax_low/1, [big_nan]).(Nx.backend_transfer(big_nan, @cpu_backend))
          |> Nx.to_number()

        assert m4_big_nan == cpu_big_nan

        nan_t = Nx.tensor([1.0, :nan, 100.0, :nan, 5.0], type: :f32) |> to_gpu()
        m4_nan = run_m4_native!(&Ops.argmax_low/1, [nan_t]) |> Nx.to_number()

        cpu_nan =
          compile_cpu(&Ops.argmax_low/1, [nan_t]).(Nx.backend_transfer(nan_t, @cpu_backend))
          |> Nx.to_number()

        assert m4_nan == cpu_nan
      end
    end
  end

  describe "persistent serial encoder batching, mixed-queue sync, fallback, and bounds checks" do
    @tag :gpu
    test "multi-command plan commits in 1 CB deterministically and 36 async calls idle-drain cleanly" do
      if metal4_test_enabled?() do
        require_metal4!()

        # Deterministic single-plan multi-command batching: 4 dispatches in 1 sync call -> exactly 1 CB commit
        x_p = rand_tensor({1, 256}, :bf16, 1290, 0.2) |> to_gpu()
        w1 = rand_tensor({256}, :bf16, 1291, 0.5) |> to_gpu()
        w2 = rand_tensor({256}, :bf16, 1292, 0.5) |> to_gpu()
        qw1 = quantize_weight(256, 256, :bf16, seed: 1293, bits: 4, group_size: 64) |> to_gpu()
        qw2 = quantize_weight(256, 256, :bf16, seed: 1294, bits: 4, group_size: 64) |> to_gpu()

        pipe_fn = compile_m4(&Ops.multi_cmd_pipeline/5, [x_p, w1, w2, qw1, qw2])
        :ok = GPU.sync()
        p0 = GPU.metal4_bridge_info()
        y_pipe = pipe_fn.(x_p, w1, w2, qw1, qw2)
        p1 = GPU.metal4_bridge_info()
        assert p1.exec_count - p0.exec_count == 1
        assert p1.dispatch_count - p0.dispatch_count == 4
        assert p1.cb_commit_count - p0.cb_commit_count == 1

        r_pipe =
          compile_mojo(&Ops.multi_cmd_pipeline/5, [x_p, w1, w2, qw1, qw2]).(x_p, w1, w2, qw1, qw2)

        assert max_abs_diff(y_pipe, r_pipe) <= tol_for({:bf, 16})

        # 36 consecutive async Metal 4 calls + idle-drain verification
        x = rand_tensor({1, 256}, :f32, 1300, 0.2) |> to_gpu()
        y = rand_tensor({1, 256}, :f32, 1301, 0.2) |> to_gpu()
        async_fn = compile_m4(&Ops.scale_add_inplace/2, [Nx.donatable(x), y], sync: false)

        w = async_fn.(Nx.donatable(Nx.backend_copy(x, @gpu_backend)), y)
        :ok = GPU.sync()
        _ = Nx.backend_transfer(w, Nx.BinaryBackend)

        cur = Nx.backend_copy(x, @gpu_backend)
        :ok = GPU.sync()
        info0 = GPU.metal4_bridge_info()

        final_t =
          Enum.reduce(1..36, cur, fn _, acc ->
            async_fn.(Nx.donatable(acc), y)
          end)

        :ok = GPU.sync()
        info1 = GPU.metal4_bridge_info()

        assert info1.exec_count - info0.exec_count == 36
        assert info1.dispatch_count - info0.dispatch_count == 36
        assert info1.cb_commit_count - info0.cb_commit_count >= 1
        assert info1.cb_commit_count - info0.cb_commit_count <= 36

        expected =
          Nx.add(
            Nx.backend_copy(x, Nx.BinaryBackend),
            Nx.multiply(Nx.backend_copy(y, Nx.BinaryBackend), 36.0)
          )

        assert max_abs_diff(final_t, expected) <= 1.0e-4

        # Idle-drain test: enqueue 1 async call, poll cb_commit_count BEFORE reading back
        cur2 = Nx.backend_copy(x, @gpu_backend)
        :ok = GPU.sync()
        commits_before_idle = GPU.metal4_bridge_info().cb_commit_count
        t_idle = async_fn.(Nx.donatable(cur2), y)

        assert wait_until(500, fn ->
                 GPU.metal4_bridge_info().cb_commit_count > commits_before_idle
               end),
               "expected idle-drain worker flush to commit open Metal 4 command buffer before readback"

        expected_1 =
          Nx.add(
            Nx.backend_copy(x, Nx.BinaryBackend),
            Nx.backend_copy(y, Nx.BinaryBackend)
          )

        assert max_abs_diff(t_idle, expected_1) <= 1.0e-4
      end
    end

    @tag :gpu
    test "mixed-queue Mojo <-> Metal4 alternation sharing donated buffers has zero races" do
      if metal4_test_enabled?() do
        require_metal4!()

        x = rand_tensor({4, 128}, :f32, 1400, 0.2) |> to_gpu()
        y = rand_tensor({4, 128}, :f32, 1401, 0.1) |> to_gpu()

        m4_fn = compile_m4(&Ops.scale_add_inplace/2, [Nx.donatable(x), y], sync: false)
        mojo_fn = compile_mojo(&Ops.scale_add_inplace/2, [Nx.donatable(x), y], sync: false)

        :ok = GPU.sync()
        sw0 = GPU.metal4_bridge_info().queue_switch_count

        acc = Nx.backend_copy(x, @gpu_backend)

        final_t =
          Enum.reduce(1..8, acc, fn step, cur ->
            if rem(step, 2) == 1 do
              mojo_fn.(Nx.donatable(cur), y)
            else
              m4_fn.(Nx.donatable(cur), y)
            end
          end)

        :ok = GPU.sync()
        sw1 = GPU.metal4_bridge_info().queue_switch_count

        assert sw1 > sw0

        x_cpu = Nx.backend_copy(x, Nx.BinaryBackend)
        y_cpu = Nx.backend_copy(y, Nx.BinaryBackend)

        expected =
          Nx.add(
            x_cpu,
            Nx.multiply(y_cpu, 8.0)
          )

        assert max_abs_diff(final_t, expected) <= 1.0e-4

        # GPU.reset_metal4_stream/1 synchronizes both Metal 4 and Mojo async queues cleanly
        _ = m4_fn.(Nx.donatable(Nx.backend_copy(x, @gpu_backend)), y)
        assert :ok == GPU.reset_metal4_stream()
        _ = mojo_fn.(Nx.donatable(Nx.backend_copy(x, @gpu_backend)), y)
        assert :ok == GPU.reset_metal4_stream()
        post_rst = m4_fn.(Nx.donatable(Nx.backend_copy(x, @gpu_backend)), y)

        exp_one = Nx.add(x_cpu, y_cpu)
        assert max_abs_diff(post_rst, exp_one) <= 1.0e-4
      end
    end

    @tag :gpu
    test "strict metal4_native: true raises at runtime, while :auto falls back cleanly across clear_cache and uncached shapes" do
      if metal4_test_enabled?() do
        require_metal4!()

        src_a = rand_tensor({4096}, :f32, 1500, 0.3) |> to_gpu()
        src_b = rand_tensor({4096}, :f32, 1501, 0.3) |> to_gpu()

        ptr_a = Nx.to_pointer(src_a)
        borrowed_a = Nx.from_pointer(@gpu_backend, ptr_a, :f32, {4096})

        ref =
          Nx.add(
            Nx.backend_copy(src_a, Nx.BinaryBackend),
            Nx.backend_copy(src_b, Nx.BinaryBackend)
          )

        # Strict metal4_native: true MUST raise at runtime on foreign BORROWED buffer
        strict_fn = compile_m4(&Ops.scale_add_inplace/2, [src_a, src_b])

        assert_raise ArgumentError, ~r/metal4_native: true/, fn ->
          strict_fn.(borrowed_a, src_b)
        end

        # Strict metal4_native: true MUST raise at runtime on foreign DLPACK buffer too
        {:ok, strict_dl_cap} = DLPack.to_dlpack(Nx.backend_copy(src_a, @gpu_backend))
        {:ok, strict_dl_t} = DLPack.from_dlpack(strict_dl_cap, device: :gpu)

        assert_raise ArgumentError, ~r/metal4_native: true/, fn ->
          strict_fn.(strict_dl_t, src_b)
        end

        # Dynamic FlashAttention rejects s_kv == 0 cleanly in Metal4Plan.encode and under concrete strict metal4_native: true
        {g_dyn_fa, _} =
          Dynamic.build_graph(
            fn a, b, c -> Ops.flash_prefill_noncausal(a, b, c, scale: 0.125) end,
            [
              DarkFlameMaster.dyn({1, 4, 2, 64}, :f32),
              DarkFlameMaster.dyn({1, :skv, 2, 64}, :f32),
              DarkFlameMaster.dyn({1, :skv, 2, 64}, :f32)
            ],
            device: :gpu
          )

        {:ok, p_dyn_fa} = Metal4Plan.compile(g_dyn_fa)
        assert :unsupported == Metal4Plan.encode(p_dyn_fa, {0})

        q_z = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 4, 2, 64}) |> to_gpu()
        kv_z = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 0, 2, 64}) |> to_gpu()

        assert_raise ArgumentError, ~r/metal4_native: true/, fn ->
          DarkFlameMaster.compile(
            fn a, b, c -> Ops.flash_prefill_noncausal(a, b, c, scale: 0.125) end,
            [q_z, kv_z, kv_z],
            device: :gpu,
            metal4_native: true
          )
        end

        # Under :auto, foreign BORROWED and DLPACK inputs fall back cleanly to Mojo
        fb0 = GPU.metal4_bridge_info().fallback_count

        auto_fn =
          DarkFlameMaster.compile(&Ops.scale_add_inplace/2, [borrowed_a, src_b],
            device: :gpu,
            metal4_native: :auto
          )

        out_borrowed = auto_fn.(borrowed_a, src_b)
        assert GPU.metal4_bridge_info().fallback_count > fb0
        assert max_abs_diff(out_borrowed, ref) <= 1.0e-4

        # Uncached DarkFlameMaster.compile fallback on distinct shapes MUST NOT grow global ETS cache
        # and memoizes fallback per plan across repeated calls
        ets_size_before = :ets.info(:dark_flame_master_kernel_cache, :size)

        for {n, seed_off} <- [{4096, 10}, {4100, 11}, {4104, 12}] do
          sa = rand_tensor({n}, :f32, 1500 + seed_off, 0.3) |> to_gpu()
          sb = rand_tensor({n}, :f32, 1520 + seed_off, 0.3) |> to_gpu()
          ba = Nx.from_pointer(@gpu_backend, Nx.to_pointer(sa), :f32, {n})

          f_uncached =
            DarkFlameMaster.compile(&Ops.scale_add_inplace/2, [ba, sb],
              device: :gpu,
              metal4_native: :auto
            )

          exp_n =
            Nx.add(Nx.backend_copy(sa, Nx.BinaryBackend), Nx.backend_copy(sb, Nx.BinaryBackend))

          assert max_abs_diff(f_uncached.(ba, sb), exp_n) <= 1.0e-4
          assert max_abs_diff(f_uncached.(ba, sb), exp_n) <= 1.0e-4
          # Keep owner tensor `sa` observably live across all `ba` executions and readbacks
          assert Nx.shape(Nx.backend_copy(sa, Nx.BinaryBackend)) == {n}
        end

        ets_size_after = :ets.info(:dark_flame_master_kernel_cache, :size)
        assert ets_size_after == ets_size_before

        # Strict native plans retain nil fallback_ref; cached :auto plans store binary blob surviving clear_cache/0
        vars = [
          Nx.Defn.Expr.parameter(nil, {:f, 32}, {4096}, 0),
          Nx.Defn.Expr.parameter(nil, {:f, 32}, {4096}, 1)
        ]

        strict_plan =
          Dynamic.fetch_or_compile_defn_plan(
            &Nx.add/2,
            vars,
            fn [a, b] -> Nx.add(a, b) end,
            device: :gpu,
            metal4_native: true
          )

        assert strict_plan.fallback_ref == nil

        held_plan =
          Dynamic.fetch_or_compile_defn_plan(
            &Nx.add/2,
            vars,
            fn [a, b] -> Nx.add(a, b) end,
            device: :gpu,
            metal4_native: :auto
          )

        assert {:cached_compile, slim_blob, _fb_opts, _ckey} = held_plan.fallback_ref
        assert is_binary(slim_blob)

        assert max_abs_diff(Dynamic.execute_plan_with_dims(held_plan, {src_a, src_b}, {}), ref) <=
                 1.0e-4

        :ok = Coordinator.clear_cache()

        assert max_abs_diff(
                 Dynamic.execute_plan_with_dims(held_plan, {borrowed_a, src_b}, {}),
                 ref
               ) <= 1.0e-4

        # Truly uncacheable defn closure (capturing a live unique ref) executes natively on Metal 4 without ETS insertion
        uncacheable_tag = make_ref()

        uncacheable_fn = fn x ->
          if uncacheable_tag == make_ref(), do: x, else: Nx.add(x, 0.25)
        end

        assert Enum.any?(Function.info(uncacheable_fn)[:env], &is_reference/1)

        ets_before_unc = :ets.info(:dark_flame_master_kernel_cache, :size)
        e0 = GPU.metal4_bridge_info().exec_count

        y_unc =
          Nx.Defn.jit_apply(uncacheable_fn, [src_a],
            compiler: DarkFlameMaster,
            device: :gpu,
            metal4_native: :auto
          )

        assert GPU.metal4_bridge_info().exec_count > e0
        assert :ets.info(:dark_flame_master_kernel_cache, :size) == ets_before_unc

        assert max_abs_diff(y_unc, Nx.add(Nx.backend_copy(src_a, Nx.BinaryBackend), 0.25)) <=
                 1.0e-4

        # DLPACK imported GPU buffer (including donated output fallback under :auto)
        {:ok, dl_cap} = DLPack.to_dlpack(Nx.backend_copy(src_a, @gpu_backend))
        {:ok, dl_t} = DLPack.from_dlpack(dl_cap, device: :gpu)

        fb2 = GPU.metal4_bridge_info().fallback_count

        auto_don_fn =
          DarkFlameMaster.compile(&Ops.scale_add_inplace/2, [Nx.donatable(dl_t), src_b],
            device: :gpu,
            metal4_native: :auto
          )

        out_dl = auto_don_fn.(Nx.donatable(dl_t), src_b)
        assert GPU.metal4_bridge_info().fallback_count > fb2
        assert max_abs_diff(out_dl, ref) <= 1.0e-4
      end
    end

    @tag :gpu
    test "direct NIF rejects malformed POD plans (grids, read-before-write, scratch, alignment, races, donation liveness, arg_reduce s32)" do
      if metal4_test_enabled?() do
        require_metal4!()

        {g, _} = Dynamic.build_graph(fn -> Nx.iota({16}, type: :s64) end, [], device: :gpu)
        {:ok, plan} = Metal4Plan.compile(g)
        {:ok, good_bin, scr} = Metal4Plan.encode(plan, {})
        {:ok, gpu_ctx} = GPU.context()

        # 1. Corrupt arg[0].length past output capacity (hdr=24, cmd args +40, arg[0].length +56 => offset 80)
        <<p1::binary-size(80), _::unsigned-little-64, s1::binary>> = good_bin
        bad_arg_len = <<p1::binary, 1_048_576::unsigned-little-64, s1::binary>>

        assert {:error, :metal4_bounds_error} ==
                 NIF.gpu_exec_metal4(gpu_ctx, bad_arg_len, [], [128], scr, :device, [-1], 0)

        # 2. Corrupt iota.total_elems = 17 on a 16-elem (128-byte) output (params start at 24 + 376 = 400)
        <<p2::binary-size(400), _::unsigned-little-32, s2::binary>> = good_bin
        bad_param_oob = <<p2::binary, 17::unsigned-little-32, s2::binary>>

        assert {:error, :metal4_bounds_error} ==
                 NIF.gpu_exec_metal4(gpu_ctx, bad_param_oob, [], [128], scr, :device, [-1], 0)

        # 3. Threadgroup uint64 multiplication overflow: {0x80000000, 0x80000000, 4} (tg starts at 24 + 28 = 52)
        <<p3::binary-size(52), _::binary-size(12), s3::binary>> = good_bin

        bad_tg_overflow =
          <<p3::binary, 0x80000000::unsigned-little-32, 0x80000000::unsigned-little-32,
            4::unsigned-little-32, s3::binary>>

        assert {:error, :metal4_bounds_error} ==
                 NIF.gpu_exec_metal4(gpu_ctx, bad_tg_overflow, [], [128], scr, :device, [-1], 0)

        # 4. Forged ARG_READ flag on shader-written arg[0] (arg[0].flags is at 24 + 40 + 1 = 65)
        <<p4::binary-size(65), _::unsigned-8, s4::binary>> = good_bin
        bad_forged_read = <<p4::binary, 1::unsigned-8, s4::binary>>

        assert {:error, :metal4_bounds_error} ==
                 NIF.gpu_exec_metal4(gpu_ctx, bad_forged_read, [], [128], scr, :device, [-1], 0)

        # 5. Empty 0-command plan with non-empty output [128] MUST fail; with empty output [0] succeeds
        empty_hdr = raw_plan([], 0, 0)

        assert {:error, :metal4_bounds_error} ==
                 NIF.gpu_exec_metal4(gpu_ctx, empty_hdr, [], [128], 0, :device, [-1], 0)

        assert {:ok, [_empty_out]} =
                 NIF.gpu_exec_metal4(gpu_ctx, empty_hdr, [], [0], 0, :device, [-1], 0)

        # 6. Partial output coverage: good_bin only writes output 0, leaving output 1 ([128]) unwritten
        assert {:error, :metal4_bounds_error} ==
                 NIF.gpu_exec_metal4(gpu_ctx, good_bin, [], [128, 128], scr, :device, [-1, -1], 0)

        # 7. Oversized grid on 1D kernel (grid[1] = 2 instead of 1 on iota_s64)
        <<p7::binary-size(44), _::unsigned-little-32, s7::binary>> = good_bin
        bad_grid_y = <<p7::binary, 2::unsigned-little-32, s7::binary>>

        assert {:error, :metal4_bounds_error} ==
                 NIF.gpu_exec_metal4(gpu_ctx, bad_grid_y, [], [128], scr, :device, [-1], 0)

        # 8. Oversized grid on FlashDecode split (grid[0]=2 on B=1,H_kv=1,S_q=1)
        q_fd = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 1, 1, 64}) |> to_gpu()
        k_fd = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 32, 1, 64}) |> to_gpu()
        v_fd = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 32, 1, 64}) |> to_gpu()
        fd_fn = fn a, b, c -> Ops.gqa_flash_decode_unmasked(a, b, c, scale: 0.125) end
        {g_fd, _} = Dynamic.build_graph(fd_fn, [q_fd, k_fd, v_fd], device: :gpu)
        {:ok, p_fd} = Metal4Plan.compile(g_fd)
        {:ok, fd_bin, fd_scr} = Metal4Plan.encode(p_fd, {})
        <<pfd::binary-size(40), _::unsigned-little-32, sfd::binary>> = fd_bin
        bad_fd_grid = <<pfd::binary, 2::unsigned-little-32, sfd::binary>>

        assert {:error, :metal4_bounds_error} ==
                 NIF.gpu_exec_metal4(
                   gpu_ctx,
                   bad_fd_grid,
                   [q_fd.data.ref, k_fd.data.ref, v_fd.data.ref],
                   [256],
                   fd_scr,
                   :device,
                   [-1],
                   0
                 )

        # 9. Sequential read-before-write on unwritten output slot:
        # 9a) copy out0->out1 before iota defines out0 (no MSL aliasing, both outputs defined at end)
        copy_uninit_out =
          raw_cmd(
            69,
            0xFFFF,
            0xFF,
            0xFF,
            0,
            {1, 1, 1},
            {256, 1, 1},
            [raw_arg(2, 1, 0, 0, 128), raw_arg(2, 2, 1, 0, 128)],
            <<128::unsigned-little-64>>
          )

        <<_gh::binary-size(24), iota_cmd::binary-size(504)>> = good_bin

        assert {:error, :metal4_bounds_error} ==
                 NIF.gpu_exec_metal4(
                   gpu_ctx,
                   raw_plan([copy_uninit_out, iota_cmd]),
                   [],
                   [128, 128],
                   0,
                   :device,
                   [-1, -1],
                   0
                 )

        # 9b) in-place unary on an undonated unwritten output slot
        uninit_unary_inpl =
          raw_cmd(
            90,
            0xFFFF,
            0xFF,
            0xFF,
            0,
            {1, 1, 1},
            {256, 1, 1},
            [raw_arg(0, 1, 0, 0, 0), raw_arg(2, 3, 0, 0, 128)],
            <<32::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              0::unsigned-little-32>>
          )

        assert {:error, :metal4_bounds_error} ==
                 NIF.gpu_exec_metal4(
                   gpu_ctx,
                   raw_plan([uninit_unary_inpl]),
                   [],
                   [128],
                   0,
                   :device,
                   [-1],
                   0
                 )

        # 10. Sequential read-before-write on unwritten scratch (copy scratch->out0 without writing scratch)
        copy_uninit_scr =
          raw_cmd(
            69,
            0xFFFF,
            0xFF,
            0xFF,
            0,
            {1, 1, 1},
            {256, 1, 1},
            [raw_arg(3, 1, 0, 0, 128), raw_arg(2, 2, 0, 0, 128)],
            <<128::unsigned-little-64>>
          )

        assert {:error, :metal4_bounds_error} ==
                 NIF.gpu_exec_metal4(
                   gpu_ctx,
                   raw_plan([copy_uninit_scr], 256),
                   [],
                   [128],
                   256,
                   :device,
                   [-1],
                   0
                 )

        # 11. QKV slice_stride < slice_heads * dim must be rejected
        qkv_in = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 9, 1024}) |> to_gpu()
        cos_qkv = Nx.broadcast(Nx.tensor(1.0, type: :f32), {1, 9, 1, 64}) |> to_gpu()
        sin_qkv = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 9, 1, 64}) |> to_gpu()

        bad_qkv_params =
          <<64::unsigned-little-32, 9::unsigned-little-32, 0::unsigned-little-32,
            0::unsigned-little-32, 1::unsigned-little-32, 0::unsigned-little-32,
            8::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
            0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
            0::unsigned-little-32, 0::unsigned-little-32, 0x3F800000::unsigned-little-32,
            0::unsigned-little-32, 0x3F800000::unsigned-little-32, 2::unsigned-little-32,
            8::unsigned-little-32, 1::unsigned-little-32, 0::unsigned-little-32,
            64::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
            64::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-64,
            0::unsigned-little-64, 0::unsigned-little-32, 2::unsigned-little-32>>

        bad_qkv_cmd =
          raw_cmd(
            49,
            0xFFFF,
            0xFF,
            0xFF,
            0,
            {3, 1, 1},
            {128, 1, 1},
            [
              raw_arg(1, 1, 0, 0, 9 * 1024 * 4),
              raw_arg(0, 1, 0, 0, 0),
              raw_arg(0, 1, 0, 0, 0),
              raw_arg(1, 1, 1, 0, 9 * 64 * 4),
              raw_arg(1, 1, 2, 0, 9 * 64 * 4),
              raw_arg(2, 2, 0, 0, 9 * 128 * 4),
              raw_arg(0, 2, 0, 0, 0),
              raw_arg(0, 2, 0, 0, 0),
              raw_arg(0, 1, 0, 0, 0),
              raw_arg(0, 1, 0, 0, 0),
              raw_arg(0, 2, 0, 0, 0),
              raw_arg(0, 2, 0, 0, 0),
              raw_arg(0, 1, 0, 0, 0)
            ],
            bad_qkv_params
          )

        assert {:error, :metal4_bounds_error} ==
                 NIF.gpu_exec_metal4(
                   gpu_ctx,
                   raw_plan([bad_qkv_cmd]),
                   [qkv_in.data.ref, cos_qkv.data.ref, sin_qkv.data.ref],
                   [9 * 128 * 4],
                   0,
                   :device,
                   [-1],
                   0
                 )

        # 12. Misaligned uint4 packed weights (offset = 4, not 16B aligned) must be rejected
        x_al = Nx.broadcast(Nx.tensor(0.0, type: :bf16), {1, 64}) |> to_gpu()
        w_al = Nx.broadcast(Nx.tensor(0, type: :u32), {8, 16}) |> to_gpu()
        s_al = Nx.broadcast(Nx.tensor(1.0, type: :bf16), {8, 1}) |> to_gpu()

        bad_w4_align_cmd =
          raw_cmd(
            0,
            0xFFFF,
            0xFF,
            0xFF,
            0,
            {2, 1, 1},
            {128, 1, 1},
            [
              raw_arg(1, 1, 0, 0, 128),
              raw_arg(1, 1, 1, 4, 256),
              raw_arg(1, 1, 2, 0, 16),
              raw_arg(0, 1, 0, 0, 0),
              raw_arg(0, 1, 0, 0, 0),
              raw_arg(2, 2, 0, 0, 16)
            ],
            <<1::unsigned-little-32, 8::unsigned-little-32, 64::unsigned-little-32,
              64::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              0::unsigned-little-32, 0::unsigned-little-32>>
          )

        assert {:error, :metal4_bounds_error} ==
                 NIF.gpu_exec_metal4(
                   gpu_ctx,
                   raw_plan([bad_w4_align_cmd]),
                   [x_al.data.ref, w_al.data.ref, s_al.data.ref],
                   [16],
                   0,
                   :device,
                   [-1],
                   0
                 )

        # 13. Intra-arg write race: batched GEMM with batch=2 and out_batch_stride=0
        # Initialize out0 via COPY_BYTES first so out_defined[0] == 1 and ONLY the
        # out_batch_stride < mn guard rejects stride 0 (while stride 16 succeeds).
        ga = Nx.broadcast(Nx.tensor(0.0, type: :f32), {2, 4, 4}) |> to_gpu()
        gb = Nx.broadcast(Nx.tensor(0.0, type: :f32), {2, 4, 4}) |> to_gpu()

        copy_init_64 =
          raw_cmd(
            69,
            0xFFFF,
            0xFF,
            0xFF,
            0,
            {1, 1, 1},
            {64, 1, 1},
            [raw_arg(1, 1, 0, 0, 64), raw_arg(2, 2, 0, 0, 64)],
            <<64::unsigned-little-64>>
          )

        copy_init_128 =
          raw_cmd(
            69,
            0xFFFF,
            0xFF,
            0xFF,
            0,
            {1, 1, 1},
            {64, 1, 1},
            [raw_arg(1, 1, 0, 0, 128), raw_arg(2, 2, 0, 0, 128)],
            <<128::unsigned-little-64>>
          )

        mk_bgemm_cmd = fn out_len_b, out_stride ->
          raw_cmd(
            40,
            0xFFFF,
            0xFF,
            0xFF,
            0,
            {1, 1, 2},
            {128, 1, 1},
            [
              raw_arg(1, 1, 0, 0, 128),
              raw_arg(1, 1, 1, 0, 128),
              raw_arg(0, 1, 0, 0, 0),
              raw_arg(2, 2, 0, 0, out_len_b)
            ],
            <<4::unsigned-little-32, 4::unsigned-little-32, 4::unsigned-little-32,
              0::unsigned-little-32, 2::unsigned-little-32, 16::unsigned-little-32,
              16::unsigned-little-32, out_stride::unsigned-little-32>>
          )
        end

        assert {:ok, [_]} =
                 NIF.gpu_exec_metal4(
                   gpu_ctx,
                   raw_plan([copy_init_128, mk_bgemm_cmd.(128, 16)]),
                   [ga.data.ref, gb.data.ref],
                   [128],
                   0,
                   :device,
                   [-1],
                   0
                 )

        assert {:error, :metal4_bounds_error} ==
                 NIF.gpu_exec_metal4(
                   gpu_ctx,
                   raw_plan([copy_init_64, mk_bgemm_cmd.(64, 0)]),
                   [ga.data.ref, gb.data.ref],
                   [64],
                   0,
                   :device,
                   [-1],
                   0
                 )

        # 14. Intra-arg write race: PUT_SLICE_ND with active dim stride == 0 (dyn_axis=0xFF)
        # Precede with COPY_BYTES initializing out0 so ONLY dst_strides[d] == 0 rejects stride 0.
        ps_src = Nx.broadcast(Nx.tensor(1.0, type: :f32), {4}) |> to_gpu()
        ps_dst = Nx.broadcast(Nx.tensor(0.0, type: :f32), {4}) |> to_gpu()

        copy_init_ps =
          raw_cmd(
            69,
            0xFFFF,
            0,
            1,
            1,
            {1, 1, 1},
            {64, 1, 1},
            [raw_arg(1, 1, 1, 0, 16), raw_arg(2, 2, 0, 0, 16)],
            <<16::unsigned-little-64>>
          )

        mk_ps_cmd = fn stride0 ->
          params =
            <<1::unsigned-little-32, 4::unsigned-little-32, 4::unsigned-little-32,
              0xFF::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              4::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              stride0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32>>

          raw_cmd(
            71,
            0xFFFF,
            0xFF,
            0xFF,
            0,
            {1, 1, 1},
            {256, 1, 1},
            [raw_arg(2, 2, 0, 0, 16), raw_arg(1, 1, 0, 0, 16), raw_arg(0, 1, 0, 0, 0)],
            params
          )
        end

        assert {:ok, [ps_ok_buf]} =
                 NIF.gpu_exec_metal4(
                   gpu_ctx,
                   raw_plan([copy_init_ps, mk_ps_cmd.(1)]),
                   [ps_src.data.ref, ps_dst.data.ref],
                   [16],
                   0,
                   :device,
                   [-1],
                   0
                 )

        {:ok, ps_ok_bin} = NIF.gpu_to_binary(ps_ok_buf, 16)
        assert Nx.from_binary(ps_ok_bin, :f32) |> Nx.to_flat_list() == [1.0, 1.0, 1.0, 1.0]

        assert {:error, :metal4_bounds_error} ==
                 NIF.gpu_exec_metal4(
                   gpu_ctx,
                   raw_plan([copy_init_ps, mk_ps_cmd.(0)]),
                   [ps_src.data.ref, ps_dst.data.ref],
                   [16],
                   0,
                   :device,
                   [-1],
                   0
                 )

        # 14b. Non-zero SPACE_NULL offset and active binding offset == cap (length == 0) rejected
        bad_null_off_cmd =
          raw_cmd(
            71,
            0xFFFF,
            0xFF,
            0xFF,
            0,
            {1, 1, 1},
            {256, 1, 1},
            [raw_arg(2, 2, 0, 0, 16), raw_arg(1, 1, 0, 0, 16), raw_arg(0, 1, 0, 16384, 0)],
            <<1::unsigned-little-32, 4::unsigned-little-32, 4::unsigned-little-32,
              0xFF::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              4::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              1::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32>>
          )

        assert {:error, :metal4_bounds_error} ==
                 NIF.gpu_exec_metal4(
                   gpu_ctx,
                   raw_plan([copy_init_ps, bad_null_off_cmd]),
                   [ps_src.data.ref, ps_dst.data.ref],
                   [16],
                   0,
                   :device,
                   [-1],
                   0
                 )

        # Active binding with offset == logical_len == cap (16384-byte page buffer) and length == 0
        page_buf = Nx.broadcast(Nx.tensor(0.0, type: :f32), {4096}) |> to_gpu()

        bad_end_off_cmd =
          raw_cmd(
            71,
            0xFFFF,
            0xFF,
            0xFF,
            0,
            {1, 1, 1},
            {256, 1, 1},
            [raw_arg(2, 2, 0, 0, 16), raw_arg(1, 1, 0, 0, 16), raw_arg(1, 1, 2, 16384, 0)],
            <<1::unsigned-little-32, 4::unsigned-little-32, 4::unsigned-little-32,
              0xFF::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              4::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              1::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32>>
          )

        assert {:error, :metal4_bounds_error} ==
                 NIF.gpu_exec_metal4(
                   gpu_ctx,
                   raw_plan([copy_init_ps, bad_end_off_cmd]),
                   [ps_src.data.ref, ps_dst.data.ref, page_buf.data.ref],
                   [16],
                   0,
                   :device,
                   [-1],
                   0
                 )

        # 15. Plan-wide donation liveness: cmd 0 overwrites out0 (donated from in0), cmd 1 reads in0
        don_live_in = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32) |> to_gpu()

        cmd_overwrite_out0 =
          raw_cmd(
            79,
            90,
            0,
            1,
            2,
            {1, 1, 1},
            {256, 1, 1},
            [raw_arg(1, 1, 0, 0, 16), raw_arg(2, 3, 0, 0, 16)],
            <<4::unsigned-little-32, 1::unsigned-little-32, 0::unsigned-little-32,
              0::unsigned-little-32>>
          )

        cmd_read_clobbered_in0 =
          raw_cmd(
            69,
            0xFFFF,
            0xFF,
            0xFF,
            0,
            {1, 1, 1},
            {256, 1, 1},
            [raw_arg(1, 1, 0, 0, 16), raw_arg(2, 2, 1, 0, 16)],
            <<16::unsigned-little-64>>
          )

        assert {:error, :metal4_unsupported} ==
                 NIF.gpu_exec_metal4(
                   gpu_ctx,
                   raw_plan([cmd_overwrite_out0, cmd_read_clobbered_in0]),
                   [don_live_in.data.ref],
                   [16, 16],
                   0,
                   :device,
                   [0, -1],
                   0
                 )

        # 15b. Plan-wide donation liveness across in-place unary rewrite: two identical unary cmds on IN0->OUT0
        assert {:error, :metal4_unsupported} ==
                 NIF.gpu_exec_metal4(
                   gpu_ctx,
                   raw_plan([cmd_overwrite_out0, cmd_overwrite_out0]),
                   [don_live_in.data.ref],
                   [16],
                   0,
                   :device,
                   [0],
                   0
                 )

        # 15c. Plan-wide donation liveness across commutative donated-B binary rewrite (args=[IN1, IN0, OUT0])
        don_live_rhs = Nx.tensor([10.0, 20.0, 30.0, 40.0], type: :f32) |> to_gpu()

        cmd_comm_bin =
          raw_cmd(
            76,
            87,
            0,
            2,
            2,
            {1, 1, 1},
            {256, 1, 1},
            [raw_arg(1, 1, 1, 0, 16), raw_arg(1, 1, 0, 0, 16), raw_arg(2, 3, 0, 0, 16)],
            <<4::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              0::unsigned-little-32, 0::unsigned-little-32>>
          )

        assert {:error, :metal4_unsupported} ==
                 NIF.gpu_exec_metal4(
                   gpu_ctx,
                   raw_plan([cmd_overwrite_out0, cmd_comm_bin]),
                   [don_live_in.data.ref, don_live_rhs.data.ref],
                   [16],
                   0,
                   :device,
                   [0],
                   0
                 )

        # Donated input must be rolled back losslessly and stay intact!
        assert Nx.to_flat_list(Nx.backend_transfer(don_live_in, Nx.BinaryBackend)) == [
                 1.0,
                 2.0,
                 3.0,
                 4.0
               ]

        # 15d. Non-in-place QMM with epilogue == 2 (IN_PLACE residual) and K == 0 must be rejected
        qmm_res_in = Nx.tensor([5.0], type: :f32) |> to_gpu()

        bad_ep2_cmd =
          raw_cmd(
            4,
            0xFFFF,
            0xFF,
            0xFF,
            0,
            {1, 1, 1},
            {128, 1, 1},
            [
              raw_arg(0, 1, 0, 0, 0),
              raw_arg(0, 1, 0, 0, 0),
              raw_arg(0, 1, 0, 0, 0),
              raw_arg(0, 1, 0, 0, 0),
              raw_arg(0, 1, 0, 0, 0),
              raw_arg(2, 3, 0, 0, 4)
            ],
            <<1::unsigned-little-32, 1::unsigned-little-32, 0::unsigned-little-32,
              64::unsigned-little-32, 0::unsigned-little-32, 2::unsigned-little-32,
              0::unsigned-little-32, 0::unsigned-little-32>>
          )

        assert {:error, :metal4_bounds_error} ==
                 NIF.gpu_exec_metal4(
                   gpu_ctx,
                   raw_plan([bad_ep2_cmd]),
                   [qmm_res_in.data.ref],
                   [4],
                   0,
                   :device,
                   [0],
                   0
                 )

        # 16. ArgReduce S32 output with red_size > INT32_MAX must be rejected exclusively by
        # the S32 red_size guard (ARG_REDUCE_FINAL uses 16-byte split buffers, so 0x7FFFFFFF
        # succeeds for S32, 0x80000000 succeeds for S64, and 0x80000000 fails for S32).
        ar_pvals = Nx.tensor([0, 0], type: :s64) |> to_gpu()
        ar_pidxs = Nx.tensor([0, 1], type: :s64) |> to_gpu()

        mk_ar_final_cmd = fn red_size, out_dtype, out_bytes ->
          raw_cmd(
            96,
            0xFFFF,
            0xFF,
            0xFF,
            0,
            {1, 1, 1},
            {64, 1, 1},
            [
              raw_arg(1, 1, 0, 0, 16),
              raw_arg(1, 1, 1, 0, 16),
              raw_arg(2, 2, 0, 0, out_bytes)
            ],
            <<1::unsigned-little-32, red_size::unsigned-little-32, 2::unsigned-little-32,
              out_dtype::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              2::unsigned-little-32, 0::unsigned-little-32>>
          )
        end

        assert {:ok, [_]} =
                 NIF.gpu_exec_metal4(
                   gpu_ctx,
                   raw_plan([mk_ar_final_cmd.(0x7FFFFFFF, 1, 4)]),
                   [ar_pvals.data.ref, ar_pidxs.data.ref],
                   [4],
                   0,
                   :device,
                   [-1],
                   0
                 )

        assert {:ok, [_]} =
                 NIF.gpu_exec_metal4(
                   gpu_ctx,
                   raw_plan([mk_ar_final_cmd.(0x80000000, 0, 8)]),
                   [ar_pvals.data.ref, ar_pidxs.data.ref],
                   [8],
                   0,
                   :device,
                   [-1],
                   0
                 )

        assert {:error, :metal4_bounds_error} ==
                 NIF.gpu_exec_metal4(
                   gpu_ctx,
                   raw_plan([mk_ar_final_cmd.(0x80000000, 1, 4)]),
                   [ar_pvals.data.ref, ar_pidxs.data.ref],
                   [4],
                   0,
                   :device,
                   [-1],
                   0
                 )

        # 17. Verify stream remains completely healthy immediately after all rejections
        {:ok, [out_buf]} =
          NIF.gpu_exec_metal4(gpu_ctx, good_bin, [], [128], scr, :device, [-1], 0)

        {:ok, raw} = NIF.gpu_to_binary(out_buf, 128)
        assert Nx.from_binary(raw, :s64) |> Nx.to_flat_list() == Enum.to_list(0..15)
      end
    end

    test "Metal4Plan.encode rejects >32-bit dynamic dimensions and >4096 commands cleanly" do
      # Dynamic 2D slice where inner stride equals :n exceeding u32 returns :unsupported (never truncates mod 2^32)
      {g, _} =
        Dynamic.build_graph(
          fn x -> Nx.slice(x, [0, 0], [1, 1]) end,
          [DarkFlameMaster.dyn({2, :n}, :f32)],
          device: :gpu
        )

      {:ok, dyn_plan} = Metal4Plan.compile(g)
      assert {:ok, _, _} = Metal4Plan.encode(dyn_plan, {16})
      assert :unsupported == Metal4Plan.encode(dyn_plan, {0x1_0000_0000})

      # Plan exceeding DFM_M4_MAX_CMDS (4096) returns :unsupported at encode time
      one_op = {:iota_s64, %{out_id: 1, total_elems: 4, axis_len: 4, inner_stride: 1}}

      huge_plan = %Metal4Plan{
        ops: List.duplicate(one_op, 4097),
        node_bytes: %{1 => 32},
        input_slots: %{},
        output_primary: %{1 => 0},
        output_bytes: [32],
        output_copies: [],
        aliases: %{},
        scratch_intervals: [],
        fast_nax_ok?: true,
        static_encoded: nil
      }

      assert :unsupported == Metal4Plan.encode(huge_plan, {})
    end

    test "Metal4Plan lowers uniform FlashAttention layouts and rejects mixed layouts and fused unary reduces" do
      q_bshd = Nx.template({1, 32, 4, 64}, :f16)
      k_bhsd = Nx.template({1, 4, 32, 64}, :f16)
      v_bhsd = Nx.template({1, 4, 32, 64}, :f16)

      {g_mixed_4d, _} =
        Dynamic.build_graph(&Ops.flash_mixed_qo_bshd_kv_bhsd/3, [q_bshd, k_bhsd, v_bhsd],
          device: :gpu
        )

      assert [
               {:flash_attention,
                %{q_layout: :bshd, k_layout: :bhsd, v_layout: :bhsd, o_layout: :bshd}}
             ] =
               g_mixed_4d.stages

      assert :unsupported == Metal4Plan.compile(g_mixed_4d)

      {g_mixed_3d, _} =
        Dynamic.build_graph(
          &Ops.flash_mixed_3d_shd_hsd/3,
          [
            Nx.template({32, 4, 64}, :f32),
            Nx.template({4, 32, 64}, :f32),
            Nx.template({32, 4, 64}, :f32)
          ],
          device: :gpu
        )

      assert [
               {:flash_attention,
                %{q_layout: :shd, k_layout: :hsd, v_layout: :shd, o_layout: :hsd}}
             ] =
               g_mixed_3d.stages

      assert :unsupported == Metal4Plan.compile(g_mixed_3d)

      {g_bhsd, _} =
        Dynamic.build_graph(&Ops.flash_uniform_bhsd/3, [k_bhsd, k_bhsd, v_bhsd], device: :gpu)

      assert [
               {:flash_attention,
                %{q_layout: :bhsd, k_layout: :bhsd, v_layout: :bhsd, o_layout: :bhsd}}
             ] =
               g_bhsd.stages

      assert {:ok, %Metal4Plan{}} = Metal4Plan.compile(g_bhsd)

      {g_red_pro, _} =
        Dynamic.build_graph(&Ops.reduce_prologue_sum_sq/1, [Nx.template({8, 64}, :f32)],
          device: :gpu
        )

      assert [{:reduce, %{prologue: %{}}}] = g_red_pro.stages
      assert :unsupported == Metal4Plan.compile(g_red_pro, gpu_jit: false)

      assert {:ok, %Metal4Plan{jit_kernels: [_ | _]}} =
               Metal4Plan.compile(g_red_pro, gpu_jit: :auto, compile_jit: false)

      {g_red_epi, _} =
        Dynamic.build_graph(&Ops.reduce_epilogue_sqrt_sum/1, [Nx.template({8, 64}, :f32)],
          device: :gpu
        )

      assert [{:reduce, %{prologue: %{}, epilogue: %{}}}] = g_red_epi.stages
      assert :unsupported == Metal4Plan.compile(g_red_epi, gpu_jit: false)

      assert {:ok, %Metal4Plan{jit_kernels: [_ | _]}} =
               Metal4Plan.compile(g_red_epi, gpu_jit: :auto, compile_jit: false)
    end

    @tag :gpu
    test "mixed FlashAttention layouts and fused unary reduces reject strict metal4_native and fall back cleanly under :auto" do
      if metal4_test_enabled?() do
        require_metal4!()

        q_bshd = rand_tensor({1, 32, 4, 64}, :f16, 1700, 0.25) |> to_gpu()
        k_bhsd = rand_tensor({1, 4, 32, 64}, :f16, 1701, 0.25) |> to_gpu()
        v_bhsd = rand_tensor({1, 4, 32, 64}, :f16, 1702, 0.25) |> to_gpu()

        assert_raise ArgumentError, ~r/metal4_native: true/, fn ->
          DarkFlameMaster.compile(&Ops.flash_mixed_qo_bshd_kv_bhsd/3, [q_bshd, k_bhsd, v_bhsd],
            device: :gpu,
            metal4_native: true
          )
        end

        auto_mixed =
          DarkFlameMaster.compile(&Ops.flash_mixed_qo_bshd_kv_bhsd/3, [q_bshd, k_bhsd, v_bhsd],
            device: :gpu,
            metal4_native: :auto
          )

        ref_mixed =
          Nx.Defn.jit_apply(
            &Ops.flash_mixed_qo_bshd_kv_bhsd/3,
            [
              Nx.backend_copy(q_bshd, Nx.BinaryBackend),
              Nx.backend_copy(k_bhsd, Nx.BinaryBackend),
              Nx.backend_copy(v_bhsd, Nx.BinaryBackend)
            ],
            compiler: Nx.Defn.Evaluator
          )

        assert max_abs_diff(auto_mixed.(q_bshd, k_bhsd, v_bhsd), ref_mixed) <= 5.0e-3

        # Uniform BHSD FlashAttention runs natively on Metal 4 and matches Mojo reference
        q_bhsd = rand_tensor({1, 4, 32, 64}, :f16, 1703, 0.25) |> to_gpu()
        out_bhsd_m4 = run_m4_native!(&Ops.flash_uniform_bhsd/3, [q_bhsd, k_bhsd, v_bhsd])

        out_bhsd_mojo =
          compile_mojo(&Ops.flash_uniform_bhsd/3, [q_bhsd, k_bhsd, v_bhsd]).(
            q_bhsd,
            k_bhsd,
            v_bhsd
          )

        assert max_abs_diff(out_bhsd_m4, out_bhsd_mojo) <= 5.0e-3

        # Fused unary reduce prologue/epilogue rejects strict AOT (gpu_jit: false) and runs natively under :auto
        x = rand_tensor({8, 64}, :f32, 1704, 0.5) |> to_gpu()

        assert_raise ArgumentError, ~r/metal4_native: true/, fn ->
          DarkFlameMaster.compile(&Ops.reduce_epilogue_sqrt_sum/1, [x],
            device: :gpu,
            metal4_native: true,
            gpu_jit: false
          )
        end

        auto_red =
          DarkFlameMaster.compile(&Ops.reduce_epilogue_sqrt_sum/1, [x],
            device: :gpu,
            metal4_native: :auto
          )

        ref_red =
          Nx.Defn.jit_apply(
            &Ops.reduce_epilogue_sqrt_sum/1,
            [Nx.backend_copy(x, Nx.BinaryBackend)],
            compiler: Nx.Defn.Evaluator
          )

        assert max_abs_diff(auto_red.(x), ref_red) <= 1.0e-4

        # Dynamic FlashAttention runtime fallback (foreign DLPack input) evaluates BufferPlan scratch cleanly under :auto
        dyn_auto_fa =
          DarkFlameMaster.compile(
            fn a, b, c -> Ops.flash_prefill_noncausal(a, b, c, scale: 0.125) end,
            [
              DarkFlameMaster.dyn({1, 4, 16, 64}, :f32),
              DarkFlameMaster.dyn({1, :skv, 2, 64}, :f32),
              DarkFlameMaster.dyn({1, :skv, 2, 64}, :f32)
            ],
            device: :gpu,
            metal4_native: :auto
          )

        q_d = rand_tensor({1, 4, 16, 64}, :f32, 1705, 0.25) |> to_gpu()
        {:ok, q_dl_cap} = DLPack.to_dlpack(Nx.backend_copy(q_d, @gpu_backend))
        {:ok, q_d_foreign} = DLPack.from_dlpack(q_dl_cap, device: :gpu)

        for skv <- [128, 256] do
          k_d = rand_tensor({1, skv, 2, 64}, :f32, 1706 + skv, 0.25) |> to_gpu()
          v_d = rand_tensor({1, skv, 2, 64}, :f32, 1707 + skv, 0.25) |> to_gpu()
          fb_before = GPU.metal4_bridge_info().fallback_count
          out_fb = dyn_auto_fa.(q_d_foreign, k_d, v_d)
          assert GPU.metal4_bridge_info().fallback_count > fb_before

          ref_fb =
            compile_mojo(
              fn a, b, c -> Ops.flash_prefill_noncausal(a, b, c, scale: 0.125) end,
              [q_d, k_d, v_d]
            ).(q_d, k_d, v_d)

          assert max_abs_diff(out_fb, ref_fb) <= 1.0e-3
        end
      end
    end
  end

  describe "hazard-tracked concurrent Metal 4 compute dispatch" do
    defp elem_bin_f32_cmd(op, n, a_arg, b_arg, out_arg, inplace? \\ false) do
      gx = div(n + 255, 256)

      params =
        <<n::unsigned-little-32, op::unsigned-little-32, 0::unsigned-little-32,
          0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
          0::unsigned-little-32, 0::unsigned-little-32>>

      if inplace? do
        raw_cmd(76, 87, 0, 2, 2, {gx, 1, 1}, {256, 1, 1}, [a_arg, b_arg, out_arg], params)
      else
        raw_cmd(
          76,
          0xFFFF,
          0xFF,
          0xFF,
          0,
          {gx, 1, 1},
          {256, 1, 1},
          [a_arg, b_arg, out_arg],
          params
        )
      end
    end

    defp copy_bytes_cmd(nbytes, src_arg, dst_arg, skip_same?) do
      gx = max(1, div(div(nbytes + 3, 4) + 255, 256))
      params = <<nbytes::unsigned-little-64>>

      if skip_same? do
        raw_cmd(69, 0xFFFF, 0, 1, 1, {gx, 1, 1}, {256, 1, 1}, [src_arg, dst_arg], params)
      else
        raw_cmd(69, 0xFFFF, 0xFF, 0xFF, 0, {gx, 1, 1}, {256, 1, 1}, [src_arg, dst_arg], params)
      end
    end

    @tag :gpu
    test "concurrent dispatch enforces exact RAW, WAR, WAW, scratch reuse, skipped copy, and in-place donation hazards" do
      if metal4_test_enabled?() do
        require_metal4!()
        {:ok, gpu_ctx} = GPU.context()

        n = 4096
        nb = n * 4
        a_t = rand_tensor({n}, :f32, 2101, 1.0) |> to_gpu()
        b_t = rand_tensor({n}, :f32, 2102, 1.0) |> to_gpu()
        c_t = rand_tensor({n}, :f32, 2103, 1.0) |> to_gpu()

        # 2 scratch slots: s0 = [0, nb), s1 = [nb, 2*nb)
        # 1) Parallel independent writes to s0 = a + b and s1 = b * c
        # 2) RAW on s0, s1 -> out0 = s0 + s1
        # 3) Direct WAR reuse of s0 = a * c (no RAW on out0, must wait for cmd 2 to read s0)
        # 4) Direct WAW overwrite of s0 = a - b (no RAW on out0/s0, must wait for cmd 3 write to s0)
        # 5) Skipped COPY_BYTES (out1 <- in2 when donated slot 2) + donated in-place RW: out1 = out1 + s0
        cmds = [
          elem_bin_f32_cmd(
            0,
            n,
            raw_arg(1, 1, 0, 0, nb),
            raw_arg(1, 1, 1, 0, nb),
            raw_arg(3, 2, 0, 0, nb)
          ),
          elem_bin_f32_cmd(
            2,
            n,
            raw_arg(1, 1, 1, 0, nb),
            raw_arg(1, 1, 2, 0, nb),
            raw_arg(3, 2, 0, nb, nb)
          ),
          elem_bin_f32_cmd(
            0,
            n,
            raw_arg(3, 1, 0, 0, nb),
            raw_arg(3, 1, 0, nb, nb),
            raw_arg(2, 2, 0, 0, nb)
          ),
          elem_bin_f32_cmd(
            2,
            n,
            raw_arg(1, 1, 0, 0, nb),
            raw_arg(1, 1, 2, 0, nb),
            raw_arg(3, 2, 0, 0, nb)
          ),
          elem_bin_f32_cmd(
            1,
            n,
            raw_arg(1, 1, 0, 0, nb),
            raw_arg(1, 1, 1, 0, nb),
            raw_arg(3, 2, 0, 0, nb)
          ),
          copy_bytes_cmd(nb, raw_arg(1, 1, 2, 0, nb), raw_arg(2, 2, 1, 0, nb), true),
          elem_bin_f32_cmd(
            0,
            n,
            raw_arg(2, 1, 1, 0, nb),
            raw_arg(3, 1, 0, 0, nb),
            raw_arg(2, 3, 1, 0, nb),
            true
          )
        ]

        plan_serial = raw_plan(cmds, 2 * nb, 0)
        plan_conc = raw_plan(cmds, 2 * nb, 2)

        c_ser = rand_tensor({n}, :f32, 2103, 1.0) |> to_gpu()
        c_con = rand_tensor({n}, :f32, 2103, 1.0) |> to_gpu()

        m4_before = GPU.metal4_bridge_info()

        assert {:ok, [s_o0, s_o1]} =
                 NIF.gpu_exec_metal4(
                   gpu_ctx,
                   plan_serial,
                   [a_t.data.ref, b_t.data.ref, c_ser.data.ref],
                   [nb, nb],
                   2 * nb,
                   :device,
                   [-1, 2],
                   0
                 )

        m4_after_serial = GPU.metal4_bridge_info()

        assert {:ok, [c_o0, c_o1]} =
                 NIF.gpu_exec_metal4(
                   gpu_ctx,
                   plan_conc,
                   [a_t.data.ref, b_t.data.ref, c_con.data.ref],
                   [nb, nb],
                   2 * nb,
                   :device,
                   [-1, 2],
                   0
                 )

        m4_after_conc = GPU.metal4_bridge_info()

        if System.get_env("DFM_M4_CONCURRENT") == nil do
          assert m4_after_serial.concurrent_exec_count == m4_before.concurrent_exec_count
        end

        if System.get_env("DFM_M4_CONCURRENT") != "0" do
          assert m4_after_conc.concurrent_exec_count >= m4_after_serial.concurrent_exec_count + 1

          assert m4_after_conc.concurrent_barrier_count >
                   m4_after_serial.concurrent_barrier_count
        end

        {:ok, sb0} = NIF.gpu_to_binary(s_o0, nb)
        {:ok, sb1} = NIF.gpu_to_binary(s_o1, nb)
        {:ok, cb0} = NIF.gpu_to_binary(c_o0, nb)
        {:ok, cb1} = NIF.gpu_to_binary(c_o1, nb)
        assert cb0 == sb0
        assert cb1 == sb1

        # Verify against CPU reference
        a_cpu = Nx.backend_copy(a_t, Nx.BinaryBackend)
        b_cpu = Nx.backend_copy(b_t, Nx.BinaryBackend)
        c_cpu = Nx.backend_copy(c_t, Nx.BinaryBackend)
        ref0 = Nx.add(Nx.add(a_cpu, b_cpu), Nx.multiply(b_cpu, c_cpu))
        ref1 = Nx.add(c_cpu, Nx.subtract(a_cpu, b_cpu))
        assert max_abs_diff(Nx.from_binary(cb0, :f32), ref0) <= 1.0e-5
        assert max_abs_diff(Nx.from_binary(cb1, :f32), ref1) <= 1.0e-4
      end
    end

    @tag :gpu
    test "cross-plan scratch reuse and seamless serial-to-concurrent encoder mode switching inside one CB" do
      if metal4_test_enabled?() do
        require_metal4!()
        {:ok, gpu_ctx} = GPU.context()

        n = 2048
        nb = n * 4
        x_t = rand_tensor({n}, :f32, 2201, 0.5) |> to_gpu()
        y_odd_t = rand_tensor({n}, :f32, 2202, 0.5) |> to_gpu()
        y_even_t = rand_tensor({n}, :f32, 2203, 0.5) |> to_gpu()

        # Plan A (serial): o1 = x + y
        plan_a =
          raw_plan(
            [
              elem_bin_f32_cmd(
                0,
                n,
                raw_arg(1, 1, 0, 0, nb),
                raw_arg(1, 1, 1, 0, nb),
                raw_arg(2, 2, 0, 0, nb)
              )
            ],
            0,
            0
          )

        # Plan B (concurrent, uses scratch): s0 = o1 * y; o2 = s0 + x
        plan_b =
          raw_plan(
            [
              elem_bin_f32_cmd(
                2,
                n,
                raw_arg(1, 1, 0, 0, nb),
                raw_arg(1, 1, 1, 0, nb),
                raw_arg(3, 2, 0, 0, nb)
              ),
              elem_bin_f32_cmd(
                0,
                n,
                raw_arg(3, 1, 0, 0, nb),
                raw_arg(1, 1, 2, 0, nb),
                raw_arg(2, 2, 0, 0, nb)
              )
            ],
            nb,
            2
          )

        # Plan C (concurrent, reuses same stream scratch buffer!): s0 = o2 + o2; o3 = s0 - y
        plan_c =
          raw_plan(
            [
              elem_bin_f32_cmd(
                0,
                n,
                raw_arg(1, 1, 0, 0, nb),
                raw_arg(1, 1, 0, 0, nb),
                raw_arg(3, 2, 0, 0, nb)
              ),
              elem_bin_f32_cmd(
                1,
                n,
                raw_arg(3, 1, 0, 0, nb),
                raw_arg(1, 1, 1, 0, nb),
                raw_arg(2, 2, 0, 0, nb)
              )
            ],
            nb,
            2
          )

        # Plan D (serial): o4 = o3 * x
        plan_d =
          raw_plan(
            [
              elem_bin_f32_cmd(
                2,
                n,
                raw_arg(1, 1, 0, 0, nb),
                raw_arg(1, 1, 1, 0, nb),
                raw_arg(2, 2, 0, 0, nb)
              )
            ],
            0,
            0
          )

        # Warm scratch allocation once so the 4-plan chain batches strictly into ONE open CB
        assert {:ok, [_warm]} =
                 NIF.gpu_exec_metal4(
                   gpu_ctx,
                   plan_b,
                   [x_t.data.ref, y_odd_t.data.ref, x_t.data.ref],
                   [nb],
                   nb,
                   :device,
                   [-1],
                   0
                 )

        # Burst 16 chained A(serial) -> B(conc, scratch) -> C(conc, scratch reuse) -> D(serial)
        # iterations (64 plans, 96 dispatches <= 512, 32 serial<->concurrent mode transitions):
        # alternating y_odd/y_even across iterations ensures stale scratch reuse is caught, and
        # pigeonhole principle guarantees cb_delta < iters only if mode switches & scratch reuse
        # coalesce into shared open CBs without racing BEAM scheduling against the 75 us idle flush.
        :ok = GPU.sync()
        iters = 16
        m4_0 = GPU.metal4_bridge_info()
        cb0 = m4_0.cb_commit_count
        conc0 = m4_0.concurrent_exec_count

        o4_results =
          Enum.map(1..iters, fn i ->
            y_cur = if rem(i, 2) == 0, do: y_even_t, else: y_odd_t

            assert {:ok, [o1]} =
                     NIF.gpu_exec_metal4(
                       gpu_ctx,
                       plan_a,
                       [x_t.data.ref, y_cur.data.ref],
                       [nb],
                       0,
                       :device_async,
                       [-1],
                       0
                     )

            assert {:ok, [o2]} =
                     NIF.gpu_exec_metal4(
                       gpu_ctx,
                       plan_b,
                       [o1, y_cur.data.ref, x_t.data.ref],
                       [nb],
                       nb,
                       :device_async,
                       [-1],
                       0
                     )

            assert {:ok, [o3]} =
                     NIF.gpu_exec_metal4(
                       gpu_ctx,
                       plan_c,
                       [o2, y_cur.data.ref],
                       [nb],
                       nb,
                       :device_async,
                       [-1],
                       0
                     )

            d_mode = if i == iters, do: :device, else: :device_async

            assert {:ok, [o4]} =
                     NIF.gpu_exec_metal4(
                       gpu_ctx,
                       plan_d,
                       [o3, x_t.data.ref],
                       [nb],
                       0,
                       d_mode,
                       [-1],
                       0
                     )

            {i, o4}
          end)

        m4_1 = GPU.metal4_bridge_info()
        cb_delta = m4_1.cb_commit_count - cb0
        assert cb_delta >= 1 and cb_delta < iters

        if System.get_env("DFM_M4_CONCURRENT") != "0" do
          assert m4_1.concurrent_exec_count >= conc0 + 2 * iters
        end

        x_cpu = Nx.backend_copy(x_t, Nx.BinaryBackend)

        ref_for_y = fn y_gpu ->
          y_cpu = Nx.backend_copy(y_gpu, Nx.BinaryBackend)
          r1 = Nx.add(x_cpu, y_cpu)
          r2 = Nx.add(Nx.multiply(r1, y_cpu), x_cpu)
          r3 = Nx.subtract(Nx.add(r2, r2), y_cpu)
          Nx.multiply(r3, x_cpu)
        end

        r4_odd = ref_for_y.(y_odd_t)
        r4_even = ref_for_y.(y_even_t)
        assert max_abs_diff(r4_odd, r4_even) > 1.0e-2

        for {i, o4} <- o4_results do
          {:ok, o4_bin} = NIF.gpu_to_binary(o4, nb)
          expected_r4 = if rem(i, 2) == 0, do: r4_even, else: r4_odd
          assert max_abs_diff(Nx.from_binary(o4_bin, :f32), expected_r4) <= 1.0e-4
        end
      end
    end

    @tag :gpu
    test "automatic concurrent plan flag enables on multi-token compute graphs, skips single-token decode, and matches serial bit-for-bit" do
      if metal4_test_enabled?() do
        require_metal4!()

        multi_fn = fn x, w1, w2 ->
          a = Nx.dot(x, [1], w1, [1])
          b = Nx.dot(x, [1], w2, [1])
          c = Nx.dot(a, [1], w2, [1])
          d = Nx.dot(b, [1], w1, [1])
          Nx.add(c, d)
        end

        {g_pf, _} =
          Dynamic.build_graph(
            multi_fn,
            [
              Nx.template({16, 64}, :bf16),
              Nx.template({64, 64}, :bf16),
              Nx.template({64, 64}, :bf16)
            ],
            device: :gpu
          )

        {:ok, plan_pf} = Metal4Plan.compile(g_pf)
        {:ok, bin_pf, _} = Metal4Plan.encode(plan_pf, {})
        <<_::binary-size(12), pf_flags::unsigned-little-32, _::binary>> = bin_pf
        assert Bitwise.band(pf_flags, 2) == 2

        {g_dec, _} =
          Dynamic.build_graph(
            multi_fn,
            [
              Nx.template({1, 64}, :bf16),
              Nx.template({64, 64}, :bf16),
              Nx.template({64, 64}, :bf16)
            ],
            device: :gpu
          )

        {:ok, plan_dec} = Metal4Plan.compile(g_dec)
        {:ok, bin_dec, _} = Metal4Plan.encode(plan_dec, {})
        <<_::binary-size(12), dec_flags::unsigned-little-32, _::binary>> = bin_dec

        expected_dec_flag =
          if Map.get(Metal4Plan.bridge_info(), :api_version, 3) >= 4, do: 2, else: 0

        assert Bitwise.band(dec_flags, 2) == expected_dec_flag

        # Spawn real child OS processes so libc getenv("DFM_M4_CONCURRENT") genuinely sees each mode
        # (OTP System.put_env mutates BEAM env storage rather than POSIX environ).
        elixir_bin = System.find_executable("elixir")
        assert is_binary(elixir_bin)

        ebin_args =
          Enum.flat_map(
            Path.wildcard(Path.join(File.cwd!(), "_build/test/lib/*/ebin")),
            &["-pa", &1]
          )

        child_script = """
        {:ok, _} = Application.ensure_all_started(:nx)
        {:ok, _} = Application.ensure_all_started(:dark_flame_master)
        alias DarkFlameMaster.{Backend, GPU}
        gpu = {Backend, device: :gpu}
        det = fn shape, dtype, seed, scale ->
          n = Tuple.product(shape)
          vals = for i <- 0..(n - 1), do: (rem((i * 1103 + seed * 7919) * 37, 2003) - 1001) / 1001.0 * scale
          Nx.tensor(vals, type: :f32, backend: Nx.BinaryBackend) |> Nx.reshape(shape) |> Nx.as_type(dtype) |> Nx.backend_transfer(gpu)
        end
        multi_fn = fn x, w1, w2 ->
          a = Nx.dot(x, [1], w1, [1])
          b = Nx.dot(x, [1], w2, [1])
          c = Nx.dot(a, [1], w2, [1])
          d = Nx.dot(b, [1], w1, [1])
          Nx.add(c, d)
        end
        jit_fn_def = fn x ->
          Nx.sqrt(Nx.sum(Nx.multiply(x, x), axes: [-1], keep_axes: true))
        end
        x_pf = det.({16, 64}, :bf16, 2301, 0.25)
        x_dec = det.({1, 64}, :bf16, 2305, 0.25)
        w1 = det.({64, 64}, :bf16, 2302, 0.25)
        w2 = det.({64, 64}, :bf16, 2303, 0.25)
        jit_x = det.({8, 64}, :f32, 2304, 0.5)

        c_pf = DarkFlameMaster.compile(multi_fn, [x_pf, w1, w2], device: :gpu, metal4_native: true)
        c_dec = DarkFlameMaster.compile(multi_fn, [x_dec, w1, w2], device: :gpu, metal4_native: true)
        c_jit = DarkFlameMaster.compile(jit_fn_def, [jit_x], device: :gpu, metal4_native: true, gpu_jit: :auto)

        i0 = GPU.metal4_bridge_info()
        out_pf = c_pf.(x_pf, w1, w2) |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()
        i1 = GPU.metal4_bridge_info()
        out_dec = c_dec.(x_dec, w1, w2) |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()
        i2 = GPU.metal4_bridge_info()
        out_jit = c_jit.(jit_x) |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()
        i3 = GPU.metal4_bridge_info()

        res = %{
          out_pf: out_pf,
          out_dec: out_dec,
          out_jit: out_jit,
          pf_ce: i1.concurrent_exec_count - i0.concurrent_exec_count,
          pf_cb: i1.concurrent_barrier_count - i0.concurrent_barrier_count,
          dec_ce: i2.concurrent_exec_count - i1.concurrent_exec_count,
          dec_cb: i2.concurrent_barrier_count - i1.concurrent_barrier_count,
          jit_ce: i3.concurrent_exec_count - i2.concurrent_exec_count,
          jit_disp: i3.jit_dispatch_count - i2.jit_dispatch_count
        }
        IO.write("DFM_CONC_RES:" <> Base.encode64(:erlang.term_to_binary(res)))
        """

        run_mode = fn mode ->
          env =
            [{"DFM_REQUIRE_METAL4", "1"}, {"DFM_M4_CONCURRENT", mode}]

          {out, status} =
            System.cmd(elixir_bin, ebin_args ++ ["-e", child_script],
              env: env,
              stderr_to_stdout: true
            )

          assert status == 0, "child mode #{inspect(mode)} failed: #{out}"
          [_, b64] = String.split(out, "DFM_CONC_RES:", parts: 2)
          b64 |> String.trim() |> Base.decode64!() |> :erlang.binary_to_term()
        end

        r_ser = run_mode.("0")
        r_auto = run_mode.(nil)
        r_con1 = run_mode.("1")
        r_con2 = run_mode.("2")

        # Verify each OS env mode genuinely toggled the concurrent Metal 4 encoder
        # AND that c_jit genuinely executed a runtime Metal 4 JIT kernel in every mode
        for r <- [r_ser, r_auto, r_con1, r_con2] do
          assert r.jit_disp >= 1
        end

        assert r_ser.pf_ce == 0 and r_ser.pf_cb == 0 and r_ser.dec_ce == 0 and r_ser.jit_ce == 0

        if Map.get(Metal4Plan.bridge_info(), :api_version, 3) >= 4 do
          assert r_auto.pf_ce >= 1 and r_auto.pf_cb >= 1 and r_auto.dec_ce >= 1 and
                   r_auto.dec_cb >= 1
        else
          assert r_auto.pf_ce >= 1 and r_auto.pf_cb >= 1 and r_auto.dec_ce == 0 and
                   r_auto.dec_cb == 0
        end

        assert r_con1.pf_ce >= 1 and r_con1.pf_cb >= 1 and r_con1.dec_ce >= 1 and
                 r_con1.jit_ce >= 1

        assert r_con2.pf_ce >= 1 and r_con2.pf_cb >= 1 and r_con2.dec_ce >= 1 and
                 r_con2.jit_ce >= 1

        # Verify bitwise output parity across serial, auto, resource-barrier, and scope-barrier modes
        for r <- [r_auto, r_con1, r_con2] do
          assert r.out_pf == r_ser.out_pf
          assert r.out_dec == r_ser.out_dec
          assert r.out_jit == r_ser.out_jit
        end
      end
    end
  end

  describe "fused broadcast gated add and grouped RMSNorm" do
    @tag :gpu
    test "fuses NN.broadcast_gated_add + NN.grouped_rms_norm across dtypes, gamma modes, donation, large D, and dynamic M with bit-exact parity" do
      if metal4_test_enabled?() do
        require_metal4!()

        cases = [
          {:bf16, 1, 4, 64, :full, true, true, 0.0, 193},
          {:bf16, 2, 4, 2048, :per_group, true, true, 0.0, 193},
          {:f16, 2, 4, 64, :full, true, false, 1.0, 195},
          {:f32, 2, 4, 64, :none, false, false, 0.0, 197},
          {:bf16, 1, 2, 3072, :per_group, true, true, 0.0, 193}
        ]

        for {dtype, m, g, d, gmode, round_act?, cbg?, gshift, expected_kid} <- cases do
          base_cpu = rand_tensor({1, m, g * d}, dtype, 2400 + d, 0.5)
          src_cpu = rand_tensor({1, m, d}, dtype, 2410 + d, 0.5)
          sc_cpu = rand_tensor({1, m, g + 8}, dtype, 2420 + d, 0.5)

          gamma_cpu =
            case gmode do
              :none -> nil
              :per_group -> rand_tensor({d}, dtype, 2430 + d, 0.5)
              :full -> rand_tensor({g * d}, dtype, 2440 + d, 0.5)
            end

          fused_fn = fn b, s, sc, gam ->
            h_new =
              NN.broadcast_gated_add(b, s, sc, g,
                offset: 4,
                activation: :sigmoid_scale,
                scale_div: g * 1.0,
                scale_mul: 2.0,
                round_act: round_act?
              )

            normed =
              NN.grouped_rms_norm(h_new, gam, d,
                eps: 1.0e-6,
                gamma_shift: gshift,
                cast_before_gamma: cbg?
              )

            {h_new, normed}
          end

          fused_no_gam_fn = fn b, s, sc ->
            h_new =
              NN.broadcast_gated_add(b, s, sc, g,
                offset: 4,
                activation: :sigmoid_scale,
                scale_div: g * 1.0,
                scale_mul: 2.0,
                round_act: round_act?
              )

            normed = NN.grouped_rms_norm(h_new, nil, d, eps: 1.0e-6)
            {h_new, normed}
          end

          unfused_bga_fn = fn b, s, sc ->
            NN.broadcast_gated_add(b, s, sc, g,
              offset: 4,
              activation: :sigmoid_scale,
              scale_div: g * 1.0,
              scale_mul: 2.0,
              round_act: round_act?
            )
          end

          unfused_rms_fn =
            if gmode == :none do
              fn h -> NN.grouped_rms_norm(h, nil, d, eps: 1.0e-6) end
            else
              fn h, gam ->
                NN.grouped_rms_norm(h, gam, d,
                  eps: 1.0e-6,
                  gamma_shift: gshift,
                  cast_before_gamma: cbg?
                )
              end
            end

          # Verify lowering emits single fused opcode (no separate 181/114)
          {graph, _} =
            if gmode == :none do
              Dynamic.build_graph(
                fused_no_gam_fn,
                [Nx.to_template(base_cpu), Nx.to_template(src_cpu), Nx.to_template(sc_cpu)],
                device: :gpu
              )
            else
              Dynamic.build_graph(
                fused_fn,
                [
                  Nx.to_template(base_cpu),
                  Nx.to_template(src_cpu),
                  Nx.to_template(sc_cpu),
                  Nx.to_template(gamma_cpu)
                ],
                device: :gpu
              )
            end

          {:ok, plan} = Metal4Plan.compile(graph)
          {:ok, bin, _} = Metal4Plan.encode(plan, {})
          assert Metal4Plan.Inspect.kernel_ids!(bin) == [expected_kid]

          # Execute fused (out-of-place and donated in-place) vs unfused 2-step execution
          base_g = to_gpu(base_cpu)
          base_don_g = to_gpu(base_cpu)
          src_g = to_gpu(src_cpu)
          sc_g = to_gpu(sc_cpu)
          gam_g = if gamma_cpu, do: to_gpu(gamma_cpu), else: nil

          {h_ref, n_ref} =
            if gmode == :none do
              hr = run_m4_native!(unfused_bga_fn, [to_gpu(base_cpu), src_g, sc_g])
              nr = run_m4_native!(unfused_rms_fn, [hr])
              {hr, nr}
            else
              hr = run_m4_native!(unfused_bga_fn, [to_gpu(base_cpu), src_g, sc_g])
              nr = run_m4_native!(unfused_rms_fn, [hr, gam_g])
              {hr, nr}
            end

          {h_oop, n_oop} =
            if gmode == :none do
              run_m4_native!(fused_no_gam_fn, [base_g, src_g, sc_g])
            else
              run_m4_native!(fused_fn, [base_g, src_g, sc_g, gam_g])
            end

          don_compiled =
            if gmode == :none do
              DarkFlameMaster.compile(
                fused_no_gam_fn,
                [Nx.donatable(base_don_g), src_g, sc_g],
                device: :gpu,
                metal4_native: true
              )
            else
              DarkFlameMaster.compile(
                fused_fn,
                [Nx.donatable(base_don_g), src_g, sc_g, gam_g],
                device: :gpu,
                metal4_native: true
              )
            end

          {h_inpl, n_inpl} =
            if gmode == :none do
              don_compiled.(Nx.donatable(base_don_g), src_g, sc_g)
            else
              don_compiled.(Nx.donatable(base_don_g), src_g, sc_g, gam_g)
            end

          assert Nx.to_binary(Nx.backend_copy(h_oop, Nx.BinaryBackend)) ==
                   Nx.to_binary(Nx.backend_copy(h_ref, Nx.BinaryBackend))

          assert Nx.to_binary(Nx.backend_copy(n_oop, Nx.BinaryBackend)) ==
                   Nx.to_binary(Nx.backend_copy(n_ref, Nx.BinaryBackend))

          assert Nx.to_binary(Nx.backend_copy(h_inpl, Nx.BinaryBackend)) ==
                   Nx.to_binary(Nx.backend_copy(h_ref, Nx.BinaryBackend))

          assert Nx.to_binary(Nx.backend_copy(n_inpl, Nx.BinaryBackend)) ==
                   Nx.to_binary(Nx.backend_copy(n_ref, Nx.BinaryBackend))
        end

        # Dynamic M symbolic prefill shape fuses cleanly too and matches CPU reference numerically
        dyn_fn = fn b, s, sc, gam ->
          h_new =
            NN.broadcast_gated_add(b, s, sc, 4,
              offset: 2,
              activation: :sigmoid_scale,
              scale_div: 4.0,
              scale_mul: 2.0,
              round_act: true
            )

          {h_new, NN.grouped_rms_norm(h_new, gam, 64, eps: 1.0e-6, cast_before_gamma: true)}
        end

        dyn_tmpls = [
          DarkFlameMaster.dyn({1, :seq, 256}, :bf16, donatable?: true),
          DarkFlameMaster.dyn({1, :seq, 64}, :bf16),
          DarkFlameMaster.dyn({1, :seq, 8}, :bf16),
          Nx.template({64}, :bf16)
        ]

        {dyn_graph, _} = Dynamic.build_graph(dyn_fn, dyn_tmpls, device: :gpu)
        {:ok, dyn_m4_plan} = Metal4Plan.compile(dyn_graph)
        {:ok, dyn_m4_bin, _} = Metal4Plan.encode(dyn_m4_plan, {17})
        assert Metal4Plan.Inspect.kernel_ids!(dyn_m4_bin) == [193]

        dyn_fused =
          DarkFlameMaster.compile(
            dyn_fn,
            dyn_tmpls,
            device: :gpu,
            metal4_native: true
          )

        unfused_dyn_bga = fn b, s, sc ->
          NN.broadcast_gated_add(b, s, sc, 4,
            offset: 2,
            activation: :sigmoid_scale,
            scale_div: 4.0,
            scale_mul: 2.0,
            round_act: true
          )
        end

        unfused_dyn_rms = fn h, gam ->
          NN.grouped_rms_norm(h, gam, 64, eps: 1.0e-6, cast_before_gamma: true)
        end

        gam_d_cpu = rand_tensor({64}, :bf16, 2501, 0.5)
        gam_d = to_gpu(gam_d_cpu)

        for seq <- [1, 17] do
          b_d_cpu = rand_tensor({1, seq, 256}, :bf16, 2510 + seq, 0.5)
          s_d_cpu = rand_tensor({1, seq, 64}, :bf16, 2520 + seq, 0.5)
          sc_d_cpu = rand_tensor({1, seq, 8}, :bf16, 2530 + seq, 0.5)

          {h_cpu_ref, n_cpu_ref} = dyn_fn.(b_d_cpu, s_d_cpu, sc_d_cpu, gam_d_cpu)

          b_d = to_gpu(b_d_cpu)
          s_d = to_gpu(s_d_cpu)
          sc_d = to_gpu(sc_d_cpu)
          h_m4_ref = run_m4_native!(unfused_dyn_bga, [to_gpu(b_d_cpu), s_d, sc_d])
          n_m4_ref = run_m4_native!(unfused_dyn_rms, [h_m4_ref, gam_d])

          {hd_out, nd_out} = dyn_fused.(Nx.donatable(b_d), s_d, sc_d, gam_d)

          assert Nx.shape(hd_out) == {1, seq, 256}
          assert Nx.shape(nd_out) == {1, seq, 256}

          assert Nx.to_binary(Nx.backend_copy(hd_out, Nx.BinaryBackend)) ==
                   Nx.to_binary(Nx.backend_copy(h_m4_ref, Nx.BinaryBackend))

          assert Nx.to_binary(Nx.backend_copy(nd_out, Nx.BinaryBackend)) ==
                   Nx.to_binary(Nx.backend_copy(n_m4_ref, Nx.BinaryBackend))

          # Independent CPU reference parity (within 1 BF16 ULP ~0.03125 at scale ~2..4)
          assert max_abs_diff(hd_out, h_cpu_ref) <= 5.0e-2
          assert max_abs_diff(nd_out, n_cpu_ref) <= 5.0e-2
        end
      end
    end

    @tag :gpu
    test "skips BCAST_GATED_ADD_RMS_NORM fusion safely when rms_norm_ex uses gating or preadd" do
      if metal4_test_enabled?() do
        require_metal4!()

        gated_fn = fn b, s, sc, gam, gate ->
          h_new =
            NN.broadcast_gated_add(b, s, sc, 4,
              offset: 0,
              activation: :sigmoid_scale,
              scale_div: 4.0,
              scale_mul: 2.0,
              round_act: true
            )

          normed =
            NN.grouped_rms_norm(h_new, gam, 64,
              eps: 1.0e-6,
              gate: gate,
              gate_activation: :silu
            )

          {h_new, normed}
        end

        {g, _} =
          Dynamic.build_graph(
            gated_fn,
            [
              Nx.template({1, 2, 256}, :bf16),
              Nx.template({1, 2, 64}, :bf16),
              Nx.template({1, 2, 4}, :bf16),
              Nx.template({64}, :bf16),
              Nx.template({1, 2, 256}, :bf16)
            ],
            device: :gpu
          )

        {:ok, plan} = Metal4Plan.compile(g)
        {:ok, bin, _} = Metal4Plan.encode(plan, {})
        kids = Metal4Plan.Inspect.kernel_ids!(bin)
        refute 193 in kids
        assert 181 in kids
        assert 114 in kids

        # Also exercise preadd (residual:) so r.has_preadd? fusion guard is directly verified
        preadd_fn = fn b, s, sc, gam, res ->
          h_new =
            NN.broadcast_gated_add(b, s, sc, 4,
              offset: 0,
              activation: :sigmoid_scale,
              scale_div: 4.0,
              scale_mul: 2.0,
              round_act: true
            )

          normed =
            NN.grouped_rms_norm(h_new, gam, 64,
              eps: 1.0e-6,
              residual: res
            )

          {h_new, normed}
        end

        {g_preadd, _} =
          Dynamic.build_graph(
            preadd_fn,
            [
              Nx.template({1, 2, 256}, :bf16),
              Nx.template({1, 2, 64}, :bf16),
              Nx.template({1, 2, 4}, :bf16),
              Nx.template({64}, :bf16),
              Nx.template({1, 2, 256}, :bf16)
            ],
            device: :gpu
          )

        {:ok, plan_preadd} = Metal4Plan.compile(g_preadd)
        {:ok, bin_preadd, _} = Metal4Plan.encode(plan_preadd, {})
        preadd_kids = Metal4Plan.Inspect.kernel_ids!(bin_preadd)
        refute 193 in preadd_kids
        assert 181 in preadd_kids
        assert 114 in preadd_kids
      end
    end
  end

  describe "MTLResidencySet persistent-weight lifecycle and heartbeat telemetry" do
    @tag :gpu
    test "attaches persistent weights, ticks heartbeat after 100ms, and removes on deallocate" do
      if metal4_test_enabled?() do
        require_metal4!()
        :ok = GPU.sync()
        info0 = GPU.metal4_bridge_info()
        assert is_integer(info0.residency_count) and is_integer(info0.residency_renewals)

        dir =
          Path.join(
            System.tmp_dir!(),
            "dfm_residency_test_#{System.unique_integer([:positive, :monotonic])}"
          )

        File.mkdir_p!(dir)
        on_exit(fn -> File.rm_rf!(dir) end)

        n = 4096
        w_path = Path.join(dir, "pw.bin")
        w_bin = for i <- 0..(n - 1), into: <<>>, do: <<rem(i, 19) * 0.25::float-32-native>>
        File.write!(w_path, w_bin)

        t_w =
          GPU.from_file_ranges!(:f32, {n}, [{w_path, 0, 0, byte_size(w_bin)}],
            alloc_mode: :persistent_weight
          )

        # Persistent weight attaches immediately; :default buffer must not enter residency set.
        info_pw = GPU.metal4_bridge_info()
        assert info_pw.residency_count == info0.residency_count + 1

        {:ok, def_ref} = GPU.from_binary(w_bin, alloc_mode: :default)
        assert GPU.metal4_bridge_info().residency_count == info_pw.residency_count
        :ok = GPU.deallocate(def_ref)

        x_gpu = Nx.broadcast(Nx.tensor(1.0, type: :f32), {n}) |> to_gpu()
        f = compile_m4(fn a, b -> Nx.add(a, b) end, [t_w, x_gpu])

        # First Metal 4 dispatch commits dirty residency set and renews residency.
        out1 = f.(t_w, x_gpu)
        info_d1 = GPU.metal4_bridge_info()
        assert info_d1.residency_renewals > info_pw.residency_renewals

        # Immediate second dispatch (< 100 ms) takes lock-free fast path without renewal.
        out2 = f.(t_w, x_gpu)
        info_d2 = GPU.metal4_bridge_info()
        assert info_d2.residency_renewals == info_d1.residency_renewals

        # Dispatch after > 100 ms idle window triggers periodic residency heartbeat renewal.
        Process.sleep(115)
        out3 = f.(t_w, x_gpu)
        info_d3 = GPU.metal4_bridge_info()
        assert info_d3.residency_renewals > info_d2.residency_renewals

        Enum.each([out1, out2, out3, x_gpu, t_w], &Nx.backend_deallocate/1)
        :ok = GPU.sync()
        assert GPU.metal4_bridge_info().residency_count == info0.residency_count
      end
    end
  end

  describe "native MTL4CommandQueue bridge execution (DFM_M4_API=4 default on macOS 27+)" do
    @tag :gpu
    test "matches Metal 3 bitwise across serial, concurrent, JIT, donation, residency, and stream reset" do
      if metal4_test_enabled?() do
        require_metal4!()

        elixir_bin = System.find_executable("elixir")
        assert is_binary(elixir_bin)

        ebin_args =
          Enum.flat_map(
            Path.wildcard(Path.join(File.cwd!(), "_build/test/lib/*/ebin")),
            &["-pa", &1]
          )

        child_script = """
        {:ok, _} = Application.ensure_all_started(:nx)
        {:ok, _} = Application.ensure_all_started(:dark_flame_master)
        alias DarkFlameMaster.{Backend, GPU, Quantization}
        gpu = {Backend, device: :gpu}
        {:ok, _} = GPU.context()
        info0 = GPU.metal4_bridge_info()

        det = fn shape, dtype, seed, scale ->
          n = Tuple.product(shape)
          vals = for i <- 0..(n - 1), do: (rem((i * 1103 + seed * 7919) * 37, 2003) - 1001) / 1001.0 * scale
          Nx.tensor(vals, type: :f32, backend: Nx.BinaryBackend) |> Nx.reshape(shape) |> Nx.as_type(dtype)
        end

        w_raw = det.({128, 256}, :bf16, 4101, 0.25)
        qw_cpu = Quantization.quantize(w_raw, bits: 4, group_size: 64, mode: :affine)
        qw = Nx.backend_transfer(qw_cpu, gpu)

        w_dense = det.({128, 128}, :bf16, 4102, 0.2) |> Nx.backend_transfer(gpu)
        x_dec = det.({1, 256}, :bf16, 4103, 0.3) |> Nx.backend_transfer(gpu)
        res_dec = det.({1, 128}, :bf16, 4104, 0.2) |> Nx.backend_transfer(gpu)
        x_pf = det.({16, 256}, :bf16, 4105, 0.3) |> Nx.backend_transfer(gpu)
        x_jit = det.({8, 64}, :f32, 4106, 0.5) |> Nx.backend_transfer(gpu)

        # Persistent weight exercised alongside transient/pooled/scratch buffers
        dir = Path.join(System.tmp_dir!(), "dfm_mtl4_api_pw_\#{System.unique_integer([:positive, :monotonic])}")
        File.mkdir_p!(dir)
        pw_path = Path.join(dir, "pw.bin")
        pw_bin = det.({1, 128}, :bf16, 4107, 0.25) |> Nx.to_binary()
        File.write!(pw_path, pw_bin)
        pw_t = GPU.from_file_ranges!(:bf16, {1, 128}, [{pw_path, 0, 0, byte_size(pw_bin)}], alloc_mode: :persistent_weight)

        dec_fn = fn x, qwt, wd, res, pw ->
          y0 = Nx.add(Quantization.matmul(x, qwt), res)
          y1 = Nx.dot(y0, [1], wd, [1])
          Nx.add(y1, pw)
        end

        pf_fn = fn x, qwt, wd ->
          y0 = Quantization.matmul(x, qwt)
          a = Nx.dot(y0, [1], wd, [1])
          b = Nx.dot(y0, [1], wd, [1])
          Nx.add(a, b)
        end

        jit_fn = fn x ->
          Nx.sqrt(Nx.sum(Nx.multiply(x, x), axes: [-1], keep_axes: true))
        end

        c_dec = DarkFlameMaster.compile(dec_fn, [x_dec, qw, w_dense, Nx.donatable(res_dec), pw_t], device: :gpu, metal4_native: true)
        c_pf = DarkFlameMaster.compile(pf_fn, [x_pf, qw, w_dense], device: :gpu, metal4_native: true)
        c_jit = DarkFlameMaster.compile(jit_fn, [x_jit], device: :gpu, metal4_native: true, gpu_jit: :auto)

        # Wrap the 4-slot command buffer ring via repeated pipelined iterations
        acc_res =
          Enum.reduce(1..12, res_dec, fn _step, cur ->
            c_dec.(x_dec, qw, w_dense, Nx.donatable(cur), pw_t)
          end)

        out_dec = acc_res |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()
        out_pf = c_pf.(x_pf, qw, w_dense) |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()
        out_jit = c_jit.(x_jit) |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()

        # Reset command queue and confirm clean post-reset execution parity
        :ok = GPU.reset_metal4_stream()
        out_post_reset = c_pf.(x_pf, qw, w_dense) |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()

        info1 = GPU.metal4_bridge_info()

        Enum.each([acc_res, pw_t, w_dense, x_dec, x_pf, x_jit], &Nx.backend_deallocate/1)
        :ok = GPU.sync()
        info2 = GPU.metal4_bridge_info()
        File.rm_rf!(dir)

        res = %{
          api_version: info1.api_version,
          bridge_abi: info1.bridge_abi,
          exec_delta: info1.exec_count - info0.exec_count,
          fallback_delta: info1.fallback_count - info0.fallback_count,
          commit_delta: info1.cb_commit_count - info0.cb_commit_count,
          gpu_time_delta: info1.gpu_time_ns - info0.gpu_time_ns,
          host_encode_delta: info1.host_encode_ns - info0.host_encode_ns,
          jit_disp_delta: info1.jit_dispatch_count - info0.jit_dispatch_count,
          res_before: info0.residency_count,
          res_mid: info1.residency_count,
          res_after: info2.residency_count,
          out_dec: out_dec,
          out_pf: out_pf,
          out_jit: out_jit,
          out_post_reset: out_post_reset
        }
        IO.write("DFM_API_RES:" <> Base.encode64(:erlang.term_to_binary(res)))
        """

        run_cfg = fn api, conc ->
          env = [
            {"DFM_REQUIRE_METAL4", "1"},
            {"DFM_M4_API", api},
            {"DFM_M4_CONCURRENT", conc}
          ]

          {out, status} =
            System.cmd(elixir_bin, ebin_args ++ ["-e", child_script],
              env: env,
              stderr_to_stdout: true
            )

          assert status == 0, "child api=#{inspect(api)} conc=#{inspect(conc)} failed: #{out}"
          [_, b64] = String.split(out, "DFM_API_RES:", parts: 2)
          b64 |> String.trim() |> Base.decode64!() |> :erlang.binary_to_term()
        end

        r_def = run_cfg.(nil, "0")
        r3_ser = run_cfg.("3", "0")
        r4_ser = run_cfg.("4", "0")
        r4_con = run_cfg.("4", "1")

        expected_default_api =
          case System.cmd("sw_vers", ["-productVersion"]) do
            {ver, 0} ->
              case Integer.parse(String.trim(ver)) do
                {major, _} when major >= 27 -> 4
                _ -> 3
              end

            _ ->
              3
          end

        assert r_def.api_version == expected_default_api
        assert r3_ser.api_version == 3
        assert r4_ser.api_version == 4
        assert r4_con.api_version == 4

        for r <- [r_def, r3_ser, r4_ser, r4_con] do
          assert r.bridge_abi == ABI.bridge_abi()
          assert r.exec_delta >= 15
          assert r.fallback_delta == 0
          assert r.commit_delta >= 1
          assert r.gpu_time_delta > 0
          assert r.host_encode_delta > 0
          assert r.jit_disp_delta >= 1
          assert r.res_mid == r.res_before + 1
          assert r.res_after == r.res_before
          assert r.out_post_reset == r.out_pf
        end

        assert r_def.out_dec == r3_ser.out_dec
        assert r_def.out_pf == r3_ser.out_pf
        assert r_def.out_jit == r3_ser.out_jit

        assert r4_ser.out_dec == r3_ser.out_dec
        assert r4_ser.out_pf == r3_ser.out_pf
        assert r4_ser.out_jit == r3_ser.out_jit

        assert r4_con.out_dec == r3_ser.out_dec
        assert r4_con.out_pf == r3_ser.out_pf
        assert r4_con.out_jit == r3_ser.out_jit
      end
    end

    @tag :gpu
    test "MTL4 command slot allocation survives wait_seq drain while a newer CB stays open" do
      if metal4_test_enabled?() do
        _ = require_metal4!()
        backend = {DarkFlameMaster.Backend, device: :gpu}

        f =
          DarkFlameMaster.compile(fn x -> Nx.add(x, x) end, [Nx.template({64}, :f32)],
            device: :gpu,
            metal4_native: true
          )

        x = Nx.iota({64}, type: :f32) |> Nx.backend_transfer(backend)
        # Exercise repeated flush -> open -> partial wait (read earlier output) -> open sequence
        # so inflight_count drains to 0 while a subsequent CB is open (regression guard for slot reuse).
        for _ <- 1..6 do
          y0 = f.(x)
          GPU.sync()
          y1 = f.(y0)
          _y2 = f.(x)
          assert Nx.to_flat_list(y1) == Enum.map(0..63, &(&1 * 4.0))
          y3 = f.(x)
          y4 = f.(y3)
          assert Nx.to_flat_list(y4) == Enum.map(0..63, &(&1 * 4.0))
        end
      end
    end

    @tag :gpu
    test "small-M register-decode W4 NAX matches f32 reference across affine, symmetric, odd N, residual, inplace, and overflow" do
      if metal4_test_enabled?() do
        require_metal4!()

        for {dtype, exp_kid} <- [{{:bf, 16}, 16}, {{:f, 16}, 22}],
            mode <- [:affine, :symmetric],
            {m, n, k} <- [
              {3, 131, 64},
              {4, 260, 192},
              {8, 17, 256},
              {16, 131, 128},
              {19, 259, 192},
              {32, 65, 128}
            ] do
          x_h = rand_tensor({m, k}, dtype, 700 + m + n, 0.25)
          res_h = rand_tensor({m, n}, dtype, 750 + m + n, 0.2)

          qw_h =
            quantize_weight(n, k, dtype, seed: 800 + m + n, bits: 4, group_size: 64, mode: mode)

          x_g = to_gpu(x_h)
          res_g = to_gpu(res_h)
          qw_g = to_gpu(qw_h)

          {g, _} = Dynamic.build_graph(&Ops.qmm_plain/2, [x_g, qw_g], device: :gpu)
          {:ok, plan} = Metal4Plan.compile(g, staged_w4_ok: true)
          {:ok, bin, _} = Metal4Plan.encode(plan, {})
          assert Metal4Plan.Inspect.kernel_ids!(bin) == [exp_kid]

          ref_plain = Quantization.matmul(x_h, qw_h) |> Nx.as_type(:f32)
          y_plain = run_m4_native!(&Ops.qmm_plain/2, [x_g, qw_g])
          assert_allclose_dtype(y_plain, ref_plain, dtype)

          y_res = run_m4_native!(&Ops.qmm_residual/3, [x_g, qw_g, res_g])
          ref_res = Nx.add(ref_plain, Nx.as_type(res_h, :f32))
          assert_allclose_dtype(y_res, ref_res, dtype)

          res_don = to_gpu(res_h)

          y_inpl =
            DarkFlameMaster.compile(&Ops.qmm_residual/3, [x_g, qw_g, Nx.donatable(res_don)],
              device: :gpu,
              metal4_native: true
            ).(x_g, qw_g, Nx.donatable(res_don))

          assert_allclose_dtype(y_inpl, ref_res, dtype)
        end

        # Overflow guard: f16 scale*15 > 65504 and bf16 extreme scale/bias cancellation in M=4 and M=19
        for {m, dtype, sc_val, bi_val, mode} <- [
              {4, {:bf, 16}, 65_536.0, 0.015625, :affine},
              {19, {:bf, 16}, 65_536.0, 0.015625, :affine},
              {4, {:f, 16}, 8192.0, -32_768.0, :affine},
              {19, {:f, 16}, 8192.0, 0.0, :symmetric}
            ] do
          x_h = Nx.broadcast(Nx.tensor(0.0009765625, type: dtype), {m, 64})
          packed_h = Nx.broadcast(Nx.tensor(0, type: :u32), {33, 8})
          scales_h = Nx.broadcast(Nx.tensor(sc_val, type: dtype), {33, 1})

          biases_h =
            if(mode == :affine,
              do: Nx.broadcast(Nx.tensor(bi_val, type: dtype), {33, 1}),
              else: nil
            )

          qw_h =
            Quantization.new(packed_h, scales_h, biases_h, bits: 4, group_size: 64, mode: mode)

          y_got = run_m4_native!(&Ops.qmm_plain/2, [to_gpu(x_h), to_gpu(qw_h)])
          y_ref = Quantization.matmul(x_h, qw_h) |> Nx.as_type(:f32)
          assert max_abs_diff(y_got, y_ref) <= max(1.0e-2, tol_for(dtype) * 4.0)
        end
      end
    end

    @tag :gpu
    test "prefill 0-SMEM register-decode W4 NAX staged64 and Split-K match f32 reference across M, odd N, epilogues, and overflow" do
      if metal4_test_enabled?() do
        require_metal4!()

        for {dtype, st_kid, part_kid, red_kid} <- [
              {{:bf, 16}, 91, 187, 189},
              {{:f, 16}, 93, 188, 191}
            ],
            {m, n, k, expect_kids} <- [
              {64, 131, 128, [st_kid]},
              {77, 259, 192, [st_kid]},
              {128, 131, 256, [st_kid]},
              {512, 67, 128, [st_kid]},
              {16, 131, 2048, [part_kid, red_kid]},
              {64, 131, 2048, [part_kid, red_kid]}
            ] do
          x_h = rand_tensor({m, k}, dtype, 900 + m + n, 0.2)
          res_h = rand_tensor({m, n}, dtype, 950 + m + n, 0.2)

          qw_h =
            quantize_weight(n, k, dtype,
              seed: 1000 + m + n,
              bits: 4,
              group_size: 64,
              mode: :affine
            )

          x_g = to_gpu(x_h)
          res_g = to_gpu(res_h)
          qw_g = to_gpu(qw_h)

          {g, _} = Dynamic.build_graph(&Ops.qmm_plain/2, [x_g, qw_g], device: :gpu)
          {:ok, plan} = Metal4Plan.compile(g, staged_w4_ok: true)
          {:ok, bin, _} = Metal4Plan.encode(plan, {})
          assert Metal4Plan.Inspect.kernel_ids!(bin) == expect_kids

          ref_plain = Quantization.matmul(x_h, qw_h) |> Nx.as_type(:f32)
          y_plain = run_m4_native!(&Ops.qmm_plain/2, [x_g, qw_g])
          assert_allclose_dtype(y_plain, ref_plain, dtype)

          y_res = run_m4_native!(&Ops.qmm_residual/3, [x_g, qw_g, res_g])
          ref_res = Nx.add(ref_plain, Nx.as_type(res_h, :f32))
          assert_allclose_dtype(y_res, ref_res, dtype)

          res_don = to_gpu(res_h)

          y_inpl =
            DarkFlameMaster.compile(&Ops.qmm_residual/3, [x_g, qw_g, Nx.donatable(res_don)],
              device: :gpu,
              metal4_native: true
            ).(x_g, qw_g, Nx.donatable(res_don))

          assert_allclose_dtype(y_inpl, ref_res, dtype)
        end

        # Overflow guard on staged64 (M=77) and Split-K staged64_part (M=16, K=2048)
        for {m, k, dtype, sc_val, bi_val} <- [
              {77, 64, {:bf, 16}, 65_536.0, 0.015625},
              {77, 64, {:f, 16}, 8192.0, -32_768.0},
              {16, 2048, {:f, 16}, 8192.0, -32_768.0}
            ] do
          x_h = Nx.broadcast(Nx.tensor(0.000244140625, type: dtype), {m, k})
          packed_h = Nx.broadcast(Nx.tensor(0, type: :u32), {33, div(k, 8)})
          scales_h = Nx.broadcast(Nx.tensor(sc_val, type: dtype), {33, div(k, 64)})
          biases_h = Nx.broadcast(Nx.tensor(bi_val, type: dtype), {33, div(k, 64)})

          qw_h =
            Quantization.new(packed_h, scales_h, biases_h, bits: 4, group_size: 64, mode: :affine)

          y_got = run_m4_native!(&Ops.qmm_plain/2, [to_gpu(x_h), to_gpu(qw_h)])
          y_ref = Quantization.matmul(x_h, qw_h) |> Nx.as_type(:f32)
          assert max_abs_diff(y_got, y_ref) <= max(1.0e-1, tol_for(dtype) * 4.0)
        end
      end
    end
  end
end
