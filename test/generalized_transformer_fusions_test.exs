defmodule DarkFlameMaster.GeneralizedTransformerFusionsTest do
  use ExUnit.Case, async: false

  import Nx.Defn

  defmodule FusionOps do
    defn rms_norm_pow2(x, w) do
      mean_sq = Nx.mean(Nx.pow(x, 2), axes: [-1], keep_axes: true)
      Nx.multiply(Nx.multiply(x, Nx.rsqrt(Nx.add(mean_sq, 1.0e-5))), Nx.add(0.0, w))
    end

    defn rms_norm_shift1_f32(x, w) do
      mean_sq = Nx.mean(Nx.pow(x, 2), axes: [-1], keep_axes: true)
      Nx.multiply(Nx.multiply(x, Nx.rsqrt(Nx.add(mean_sq, 1.0e-6))), Nx.add(1.0, w))
    end

    defn rms_norm_bf16_upcast_shift1(x, w) do
      x32 = Nx.as_type(x, :f32)
      mean_sq = Nx.mean(Nx.pow(x32, 2), axes: [-1], keep_axes: true)
      norm = Nx.as_type(Nx.divide(x32, Nx.sqrt(Nx.add(mean_sq, 1.0e-5))), :bf16)
      Nx.multiply(norm, Nx.add(Nx.tensor(1.0, type: :bf16), w))
    end

    defn rms_norm_f16_upcast(x, w) do
      x32 = Nx.as_type(x, :f32)
      mean_sq = Nx.mean(Nx.pow(x32, 2), axes: [-1], keep_axes: true)
      norm = Nx.as_type(Nx.multiply(x32, Nx.rsqrt(Nx.add(mean_sq, 1.0e-5))), :f16)
      Nx.multiply(norm, w)
    end

    defn softmax_reciprocal_new_axis(x) do
      mx = Nx.reduce_max(x, axes: [-1], keep_axes: true)
      ex = Nx.exp(Nx.subtract(x, mx))
      inv = Nx.divide(1.0, Nx.sum(ex, axes: [-1], keep_axes: true))
      Nx.new_axis(Nx.multiply(ex, inv), -1)
    end

    defn softmax_small_k(x) do
      mx = Nx.reduce_max(x, axes: [-1], keep_axes: true)
      ex = Nx.exp(Nx.subtract(x, mx))
      inv = Nx.divide(1.0, Nx.sum(ex, axes: [-1], keep_axes: true))
      Nx.multiply(ex, inv)
    end

    defn softmax_additive_bias(x, bias) do
      s = Nx.add(Nx.divide(x, Nx.sqrt(32.0)), bias)
      mx = Nx.reduce_max(s, axes: [-1], keep_axes: true)
      ex = Nx.exp(Nx.subtract(s, mx))
      inv = Nx.divide(1.0, Nx.sum(ex, axes: [-1], keep_axes: true))
      Nx.multiply(ex, inv)
    end

    defn gqa_tile_additive_causal_padding_fa(q, k, v, key_mask) do
      k_rep = k |> Nx.new_axis(3) |> Nx.tile([1, 1, 1, 2, 1]) |> Nx.reshape({2, 32, 4, 32})
      v_rep = v |> Nx.new_axis(3) |> Nx.tile([1, 1, 1, 2, 1]) |> Nx.reshape({2, 32, 4, 32})
      qt = Nx.transpose(q, axes: [0, 2, 1, 3])
      kt = Nx.transpose(k_rep, axes: [0, 2, 1, 3])
      vt = Nx.transpose(v_rep, axes: [0, 2, 1, 3])
      scores = Nx.dot(qt, [3], [0, 1], kt, [3], [0, 1]) |> Nx.divide(Nx.sqrt(32.0))
      causal = Nx.greater_equal(Nx.iota({32, 1}, axis: 0), Nx.iota({1, 32}, axis: 1))
      km = Nx.reshape(key_mask, {2, 1, 1, 32})
      bias = Nx.select(Nx.logical_and(km, causal), 0.0, Nx.Constants.min_finite(:f32))
      masked = Nx.add(scores, bias)
      mx = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
      ex = Nx.exp(Nx.subtract(masked, mx))
      probs = Nx.multiply(ex, Nx.divide(1.0, Nx.sum(ex, axes: [-1], keep_axes: true)))
      Nx.dot(probs, [3], [0, 1], vt, [2], [0, 1]) |> Nx.transpose(axes: [0, 2, 1, 3])
    end

    defn pure_causal_additive_fa(q, k, v) do
      qt = Nx.transpose(q, axes: [0, 2, 1, 3])
      kt = Nx.transpose(k, axes: [0, 2, 1, 3])
      vt = Nx.transpose(v, axes: [0, 2, 1, 3])
      scores = Nx.dot(qt, [3], [0, 1], kt, [3], [0, 1]) |> Nx.divide(Nx.sqrt(32.0))
      causal = Nx.greater_equal(Nx.iota({32, 1}), Nx.iota({1, 32}))
      bias = Nx.select(causal, 0.0, Nx.Constants.min_finite(:f32))
      masked = Nx.add(scores, bias)
      mx = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
      ex = Nx.exp(Nx.subtract(masked, mx))
      probs = Nx.multiply(ex, Nx.divide(1.0, Nx.sum(ex, axes: [-1], keep_axes: true)))
      Nx.dot(probs, [3], [0, 1], vt, [2], [0, 1]) |> Nx.transpose(axes: [0, 2, 1, 3])
    end

    defn padding_only_additive_fa(q, k, v, key_mask) do
      qt = Nx.transpose(q, axes: [0, 2, 1, 3])
      kt = Nx.transpose(k, axes: [0, 2, 1, 3])
      vt = Nx.transpose(v, axes: [0, 2, 1, 3])
      scores = Nx.dot(qt, [3], [0, 1], kt, [3], [0, 1]) |> Nx.divide(Nx.sqrt(32.0))
      km = Nx.reshape(key_mask, {2, 1, 1, 32})
      bias = Nx.select(km, 0.0, Nx.Constants.min_finite(:f32))
      masked = Nx.add(scores, bias)
      mx = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
      ex = Nx.exp(Nx.subtract(masked, mx))
      probs = Nx.multiply(ex, Nx.divide(1.0, Nx.sum(ex, axes: [-1], keep_axes: true)))
      Nx.dot(probs, [3], [0, 1], vt, [2], [0, 1]) |> Nx.transpose(axes: [0, 2, 1, 3])
    end

    defn decode_additive_bias_fa(q, k, v, key_mask) do
      k_rep = k |> Nx.new_axis(3) |> Nx.tile([1, 1, 1, 2, 1]) |> Nx.reshape({2, 32, 4, 32})
      v_rep = v |> Nx.new_axis(3) |> Nx.tile([1, 1, 1, 2, 1]) |> Nx.reshape({2, 32, 4, 32})
      qt = Nx.transpose(q, axes: [0, 2, 1, 3])
      kt = Nx.transpose(k_rep, axes: [0, 2, 1, 3])
      vt = Nx.transpose(v_rep, axes: [0, 2, 1, 3])
      scores = Nx.dot(qt, [3], [0, 1], kt, [3], [0, 1]) |> Nx.divide(Nx.sqrt(32.0))
      km = Nx.reshape(key_mask, {2, 1, 1, 32})
      bias = Nx.select(km, 0.0, Nx.Constants.min_finite(:f32))
      masked = Nx.add(scores, bias)
      mx = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
      ex = Nx.exp(Nx.subtract(masked, mx))
      probs = Nx.multiply(ex, Nx.divide(1.0, Nx.sum(ex, axes: [-1], keep_axes: true)))
      Nx.dot(probs, [3], [0, 1], vt, [2], [0, 1]) |> Nx.transpose(axes: [0, 2, 1, 3])
    end

    defn rope_trailing_reshape_into_gqa_fa(q, k, v, cos, sin, key_mask) do
      half = 16
      q1 = Nx.slice_along_axis(q, 0, half, axis: -1)
      q2 = Nx.slice_along_axis(q, half, half, axis: -1)

      q_rot =
        Nx.add(
          Nx.multiply(q, cos),
          Nx.multiply(Nx.concatenate([Nx.negate(q2), q1], axis: -1), sin)
        )

      k1 = Nx.slice_along_axis(k, 0, half, axis: -1)
      k2 = Nx.slice_along_axis(k, half, half, axis: -1)

      k_rot =
        Nx.add(
          Nx.multiply(k, cos),
          Nx.multiply(Nx.concatenate([Nx.negate(k2), k1], axis: -1), sin)
        )

      gqa_tile_additive_causal_padding_fa(q_rot, k_rot, v, key_mask)
    end

    defn layer_norm_2d_reshape_params(x, g, b) do
      mean = Nx.mean(x, axes: [-1], keep_axes: true)
      var = Nx.mean(Nx.pow(Nx.subtract(x, mean), 2), axes: [-1], keep_axes: true)
      norm = Nx.divide(Nx.subtract(x, mean), Nx.sqrt(Nx.add(var, 1.0e-5)))
      Nx.add(Nx.multiply(norm, Nx.reshape(g, {1, 32})), Nx.reshape(b, {1, 32}))
    end
  end

  defp ref_eval(fun, args), do: apply(Nx.Defn.jit(fun, compiler: Nx.Defn.Evaluator), args)

  defp assert_all_close(actual, expected, tol) do
    a = Nx.as_type(actual, :f32)
    e = Nx.as_type(expected, :f32)
    err = Nx.reduce_max(Nx.abs(Nx.subtract(a, e))) |> Nx.to_number()
    assert err <= tol, "max_abs_err=#{err} exceeded tol=#{tol}"
  end

  defp check_both_or_cpu(fun, args, tol_cpu, device) do
    ref = ref_eval(fun, args)
    out = apply(Nx.Defn.jit(fun, compiler: DarkFlameMaster, device: device), args)
    assert_all_close(out, ref, tol_cpu)
  end

  describe "generalized RMSNorm fusion" do
    test "fuses pow(x, 2), shift=0/1, and bf16/f16 upcast patterns with exact CPU parity" do
      key = Nx.Random.key(11)
      {x, key} = Nx.Random.normal(key, 0.0, 1.0, shape: {2, 8, 64}, type: :f32)
      {w, key} = Nx.Random.normal(key, 0.0, 0.2, shape: {64}, type: :f32)
      {x_bf16, key} = Nx.Random.normal(key, 0.0, 1.0, shape: {2, 8, 64}, type: :bf16)
      {w_bf16, key} = Nx.Random.normal(key, 0.0, 0.2, shape: {64}, type: :bf16)
      {x_f16, key} = Nx.Random.normal(key, 0.0, 1.0, shape: {2, 8, 64}, type: :f16)
      {w_f16, _} = Nx.Random.normal(key, 1.0, 0.2, shape: {64}, type: :f16)

      assert [{:rms_norm, %{gamma_shift: s}}] =
               DarkFlameMaster.to_graph(&FusionOps.rms_norm_pow2/2, [x, w]).stages

      assert s == 0.0

      assert [{:rms_norm, %{gamma_shift: 1.0}}] =
               DarkFlameMaster.to_graph(&FusionOps.rms_norm_shift1_f32/2, [x, w]).stages

      assert [{:rms_norm, %{input_type: {:bf, 16}, type: {:bf, 16}, gamma_shift: 1.0}}] =
               DarkFlameMaster.to_graph(&FusionOps.rms_norm_bf16_upcast_shift1/2, [x_bf16, w_bf16]).stages

      assert [{:rms_norm, %{input_type: {:f, 16}, type: {:f, 16}}}] =
               DarkFlameMaster.to_graph(&FusionOps.rms_norm_f16_upcast/2, [x_f16, w_f16]).stages

      check_both_or_cpu(&FusionOps.rms_norm_pow2/2, [x, w], 1.0e-5, :cpu)
      check_both_or_cpu(&FusionOps.rms_norm_shift1_f32/2, [x, w], 1.0e-5, :cpu)
      check_both_or_cpu(&FusionOps.rms_norm_bf16_upcast_shift1/2, [x_bf16, w_bf16], 0.05, :cpu)
      check_both_or_cpu(&FusionOps.rms_norm_f16_upcast/2, [x_f16, w_f16], 1.0e-2, :cpu)
    end
  end

  describe "generalized Softmax fusion" do
    test "fuses 2-op reciprocal softmax, small-K cols >= 2, trailing reshape, and additive bias on CPU" do
      key = Nx.Random.key(22)

      for cols <- [2, 3, 5, 8, 16] do
        {x, _} = Nx.Random.normal(key, 0.0, 1.5, shape: {4, cols}, type: :f32)
        g = DarkFlameMaster.to_graph(&FusionOps.softmax_small_k/1, [x])
        assert [{:softmax, %{cols: ^cols}}] = g.stages
        check_both_or_cpu(&FusionOps.softmax_small_k/1, [x], 1.0e-5, :cpu)
      end

      {x8, key} = Nx.Random.normal(key, 0.0, 1.0, shape: {4, 8}, type: :f32)
      g_na = DarkFlameMaster.to_graph(&FusionOps.softmax_reciprocal_new_axis/1, [x8])
      assert [{:softmax, %{cols: 8, out_shape: {4, 8, 1}}}] = g_na.stages
      check_both_or_cpu(&FusionOps.softmax_reciprocal_new_axis/1, [x8], 1.0e-5, :cpu)

      {x_b, key} = Nx.Random.normal(key, 0.0, 1.0, shape: {2, 4, 8, 16}, type: :f32)
      {bias, _} = Nx.Random.normal(key, 0.0, 0.5, shape: {1, 4, 8, 16}, type: :f32)
      g_bias = DarkFlameMaster.to_graph(&FusionOps.softmax_additive_bias/2, [x_b, bias])
      assert [{:softmax, %{mask_mode: :head_seq_col, mask_fill: :bias_general}}] = g_bias.stages
      check_both_or_cpu(&FusionOps.softmax_additive_bias/2, [x_b, bias], 1.0e-5, :cpu)
    end
  end

  describe "generalized FlashAttention, RoPE, and 2D LayerNorm fusions on CPU" do
    test "fuses Nx.tile GQA, additive causal/padding masks, trailing-reshape RoPE, and 2D LayerNorm" do
      key = Nx.Random.key(33)
      {q, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {2, 32, 4, 32}, type: :f32)
      {k, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {2, 32, 2, 32}, type: :f32)
      {v, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {2, 32, 2, 32}, type: :f32)
      {k4, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {2, 32, 4, 32}, type: :f32)
      {v4, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {2, 32, 4, 32}, type: :f32)
      {q1, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {2, 1, 4, 32}, type: :f32)
      {cos_t, key} = Nx.Random.normal(key, 0.0, 1.0, shape: {1, 32, 1, 32}, type: :f32)
      {sin_t, key} = Nx.Random.normal(key, 0.0, 1.0, shape: {1, 32, 1, 32}, type: :f32)

      km =
        Nx.tensor(
          [
            List.duplicate(1, 24) ++ List.duplicate(0, 8),
            List.duplicate(1, 16) ++ List.duplicate(0, 16)
          ],
          type: :u8
        )

      # 1. GQA Nx.tile + additive (key_mask & causal)
      g_gqa =
        DarkFlameMaster.to_graph(&FusionOps.gqa_tile_additive_causal_padding_fa/4, [q, k, v, km])

      assert Enum.any?(
               g_gqa.stages,
               &match?(
                 {:flash_attention,
                  %{layout: :bshd, heads: 4, kv_heads: 2, mask_kind: :bias_mask}},
                 &1
               )
             )

      check_both_or_cpu(
        &FusionOps.gqa_tile_additive_causal_padding_fa/4,
        [q, k, v, km],
        1.0e-4,
        :cpu
      )

      # 2. Pure causal additive bias promoted to :causal
      g_causal = DarkFlameMaster.to_graph(&FusionOps.pure_causal_additive_fa/3, [q, k4, v4])

      assert Enum.any?(
               g_causal.stages,
               &match?({:flash_attention, %{layout: :bshd, mask_kind: :causal}}, &1)
             )

      check_both_or_cpu(&FusionOps.pure_causal_additive_fa/3, [q, k4, v4], 1.0e-4, :cpu)

      # 3. Padding-only {B, 1, 1, S} additive bias
      g_pad = DarkFlameMaster.to_graph(&FusionOps.padding_only_additive_fa/4, [q, k4, v4, km])

      assert Enum.any?(
               g_pad.stages,
               &match?({:flash_attention, %{mask_kind: :bias_mask, mask_mode: :batch_col}}, &1)
             )

      check_both_or_cpu(&FusionOps.padding_only_additive_fa/4, [q, k4, v4, km], 1.0e-4, :cpu)

      # 4. Decode Sq=1 with additive bias
      g_dec = DarkFlameMaster.to_graph(&FusionOps.decode_additive_bias_fa/4, [q1, k, v, km])

      assert Enum.any?(
               g_dec.stages,
               &match?({:flash_attention, %{seq: 1, kv_heads: 2, mask_kind: :bias_mask}}, &1)
             )

      check_both_or_cpu(&FusionOps.decode_additive_bias_fa/4, [q1, k, v, km], 1.0e-4, :cpu)

      # 5. RoPE with trailing reshape chained into GQA FlashAttention (both Q and K hit :rope)
      g_rope =
        DarkFlameMaster.to_graph(&FusionOps.rope_trailing_reshape_into_gqa_fa/6, [
          q,
          k,
          v,
          cos_t,
          sin_t,
          km
        ])

      assert Enum.count(g_rope.stages, &match?({:rope, _}, &1)) == 2
      assert Enum.count(g_rope.stages, &match?({:flash_attention, %{kv_heads: 2}}, &1)) == 1

      check_both_or_cpu(
        &FusionOps.rope_trailing_reshape_into_gqa_fa/6,
        [q, k, v, cos_t, sin_t, km],
        1.0e-4,
        :cpu
      )

      # 6. 2D LayerNorm with reshape({1, C}) params
      {x_ln, key} = Nx.Random.normal(key, 0.0, 1.0, shape: {1, 32}, type: :f32)
      {g_ln, key} = Nx.Random.normal(key, 1.0, 0.1, shape: {32}, type: :f32)
      {b_ln, _} = Nx.Random.normal(key, 0.0, 0.1, shape: {32}, type: :f32)

      g_2d =
        DarkFlameMaster.to_graph(&FusionOps.layer_norm_2d_reshape_params/3, [x_ln, g_ln, b_ln])

      assert Enum.any?(g_2d.stages, &match?({:layer_norm, %{cols: 32}}, &1))

      check_both_or_cpu(
        &FusionOps.layer_norm_2d_reshape_params/3,
        [x_ln, g_ln, b_ln],
        1.0e-5,
        :cpu
      )
    end
  end

  describe "generalized Transformer fusions on GPU" do
    @describetag :gpu
    test "matches reference across RMSNorm, Softmax, FlashAttention, RoPE, and 2D LayerNorm on GPU" do
      key = Nx.Random.key(44)
      {x, key} = Nx.Random.normal(key, 0.0, 1.0, shape: {2, 8, 64}, type: :f32)
      {w, key} = Nx.Random.normal(key, 0.0, 0.2, shape: {64}, type: :f32)
      {x_bf16, key} = Nx.Random.normal(key, 0.0, 1.0, shape: {2, 8, 64}, type: :bf16)
      {w_bf16, key} = Nx.Random.normal(key, 0.0, 0.2, shape: {64}, type: :bf16)
      {x_f16, key} = Nx.Random.normal(key, 0.0, 1.0, shape: {2, 8, 64}, type: :f16)
      {w_f16, key} = Nx.Random.normal(key, 1.0, 0.2, shape: {64}, type: :f16)

      check_both_or_cpu(&FusionOps.rms_norm_pow2/2, [x, w], 1.0e-5, :gpu)
      check_both_or_cpu(&FusionOps.rms_norm_shift1_f32/2, [x, w], 1.0e-5, :gpu)
      check_both_or_cpu(&FusionOps.rms_norm_bf16_upcast_shift1/2, [x_bf16, w_bf16], 0.05, :gpu)
      check_both_or_cpu(&FusionOps.rms_norm_f16_upcast/2, [x_f16, w_f16], 1.0e-2, :gpu)

      {x_sm2, key} = Nx.Random.normal(key, 0.0, 1.5, shape: {4, 2}, type: :f32)
      {x_sm8, key} = Nx.Random.normal(key, 0.0, 1.5, shape: {4, 8}, type: :f32)
      {x_b, key} = Nx.Random.normal(key, 0.0, 1.0, shape: {2, 4, 8, 16}, type: :f32)
      {bias, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {1, 4, 8, 16}, type: :f32)

      check_both_or_cpu(&FusionOps.softmax_small_k/1, [x_sm2], 1.0e-5, :gpu)
      check_both_or_cpu(&FusionOps.softmax_reciprocal_new_axis/1, [x_sm8], 1.0e-5, :gpu)
      check_both_or_cpu(&FusionOps.softmax_additive_bias/2, [x_b, bias], 1.0e-5, :gpu)

      {q, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {2, 32, 4, 32}, type: :f32)
      {k, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {2, 32, 2, 32}, type: :f32)
      {v, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {2, 32, 2, 32}, type: :f32)
      {k4, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {2, 32, 4, 32}, type: :f32)
      {v4, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {2, 32, 4, 32}, type: :f32)
      {q1, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {2, 1, 4, 32}, type: :f32)
      {cos_t, key} = Nx.Random.normal(key, 0.0, 1.0, shape: {1, 32, 1, 32}, type: :f32)
      {sin_t, key} = Nx.Random.normal(key, 0.0, 1.0, shape: {1, 32, 1, 32}, type: :f32)

      km =
        Nx.tensor(
          [
            List.duplicate(1, 24) ++ List.duplicate(0, 8),
            List.duplicate(1, 16) ++ List.duplicate(0, 16)
          ],
          type: :u8
        )

      check_both_or_cpu(
        &FusionOps.gqa_tile_additive_causal_padding_fa/4,
        [q, k, v, km],
        1.5e-3,
        :gpu
      )

      check_both_or_cpu(&FusionOps.pure_causal_additive_fa/3, [q, k4, v4], 1.5e-3, :gpu)
      check_both_or_cpu(&FusionOps.padding_only_additive_fa/4, [q, k4, v4, km], 1.5e-3, :gpu)
      check_both_or_cpu(&FusionOps.decode_additive_bias_fa/4, [q1, k, v, km], 1.5e-3, :gpu)

      check_both_or_cpu(
        &FusionOps.rope_trailing_reshape_into_gqa_fa/6,
        [q, k, v, cos_t, sin_t, km],
        1.5e-3,
        :gpu
      )

      {x_ln, key} = Nx.Random.normal(key, 0.0, 1.0, shape: {1, 32}, type: :f32)
      {g_ln, key} = Nx.Random.normal(key, 1.0, 0.1, shape: {32}, type: :f32)
      {b_ln, _} = Nx.Random.normal(key, 0.0, 0.1, shape: {32}, type: :f32)

      check_both_or_cpu(
        &FusionOps.layer_norm_2d_reshape_params/3,
        [x_ln, g_ln, b_ln],
        1.0e-5,
        :gpu
      )
    end
  end
end
