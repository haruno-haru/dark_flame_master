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

    defn pure_causal_neginf_additive_fa(q, k, v) do
      qt = Nx.transpose(q, axes: [0, 2, 1, 3])
      kt = Nx.transpose(k, axes: [0, 2, 1, 3])
      vt = Nx.transpose(v, axes: [0, 2, 1, 3])
      scores = Nx.dot(qt, [3], [0, 1], kt, [3], [0, 1]) |> Nx.divide(Nx.sqrt(32.0))
      causal = Nx.greater_equal(Nx.iota({32, 1}), Nx.iota({1, 32}))
      bias = Nx.select(causal, 0.0, Nx.Constants.neg_infinity(:f32))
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
                  %{
                    q_layout: :bshd,
                    k_layout: :bshd,
                    v_layout: :bshd,
                    o_layout: :bshd,
                    heads: 4,
                    kv_heads: 2,
                    mask_kind: :bias_mask
                  }},
                 &1
               )
             )

      check_both_or_cpu(
        &FusionOps.gqa_tile_additive_causal_padding_fa/4,
        [q, k, v, km],
        1.0e-4,
        :cpu
      )

      # 2. Finite min_finite causal additive bias stays fused as :bias_mask; true -Inf promotes to :causal
      g_causal_fin = DarkFlameMaster.to_graph(&FusionOps.pure_causal_additive_fa/3, [q, k4, v4])

      assert Enum.any?(
               g_causal_fin.stages,
               &match?(
                 {:flash_attention,
                  %{
                    q_layout: :bshd,
                    k_layout: :bshd,
                    v_layout: :bshd,
                    o_layout: :bshd,
                    mask_kind: :bias_mask
                  }},
                 &1
               )
             )

      check_both_or_cpu(&FusionOps.pure_causal_additive_fa/3, [q, k4, v4], 1.0e-4, :cpu)

      g_causal =
        DarkFlameMaster.to_graph(&FusionOps.pure_causal_neginf_additive_fa/3, [q, k4, v4])

      assert Enum.any?(
               g_causal.stages,
               &match?(
                 {:flash_attention,
                  %{
                    q_layout: :bshd,
                    k_layout: :bshd,
                    v_layout: :bshd,
                    o_layout: :bshd,
                    mask_kind: :causal
                  }},
                 &1
               )
             )

      check_both_or_cpu(&FusionOps.pure_causal_neginf_additive_fa/3, [q, k4, v4], 1.0e-4, :cpu)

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

  describe "mask soundness, rank-3 attention bias, RMSNorm casts, and retained view aliases" do
    test "rejects non-causal broadcast and reshaped masks, handles rank-3 head_col bias, additive masks, RMSNorm casts, and retained view_aliases on CPU" do
      run_mask_and_norm_checks(:cpu)
    end

    @tag :gpu
    test "rejects non-causal broadcast and reshaped masks, handles rank-3 head_col bias, additive masks, RMSNorm casts, and retained view_aliases on GPU" do
      run_mask_and_norm_checks(:gpu)
    end
  end

  defp run_mask_and_norm_checks(device) do
    key = Nx.Random.key(777)
    {q, key} = Nx.Random.normal(key, 0.0, 0.4, shape: {1, 4, 32, 32}, type: :f32)
    {k, key} = Nx.Random.normal(key, 0.0, 0.4, shape: {1, 4, 32, 32}, type: :f32)
    {v, key} = Nx.Random.normal(key, 0.0, 0.4, shape: {1, 4, 32, 32}, type: :f32)

    # 1. Column-0 broadcast mask MUST NOT be classified as :causal
    col0_mask_fa = fn q_, k_, v_ ->
      scores = Nx.dot(q_, [3], [0, 1], k_, [3], [0, 1]) |> Nx.divide(Nx.sqrt(32.0))

      m =
        Nx.less_equal(Nx.iota({1, 32}, axis: 1), Nx.iota({1, 32}, axis: 0))
        |> Nx.broadcast({32, 32})

      masked = Nx.select(Nx.reshape(m, {1, 1, 32, 32}), scores, Nx.Constants.neg_infinity(:f32))
      mx = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
      ex = Nx.exp(Nx.subtract(masked, mx))
      probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
      Nx.dot(probs, [3], [0, 1], v_, [2], [0, 1])
    end

    g_col0 = DarkFlameMaster.to_graph(col0_mask_fa, [q, k, v], device: device)
    refute Enum.any?(g_col0.stages, &match?({:flash_attention, %{mask_kind: :causal}}, &1))
    check_both_or_cpu(col0_mask_fa, [q, k, v], 1.0e-3, device)

    # 2. Reshaped non-causal mask MUST NOT be classified as :causal
    reshaped_mask_fa = fn q_, k_, v_ ->
      scores = Nx.dot(q_, [3], [0, 1], k_, [3], [0, 1]) |> Nx.divide(Nx.sqrt(32.0))

      m =
        Nx.greater_equal(Nx.iota({16, 64}, axis: 0), Nx.iota({16, 64}, axis: 1))
        |> Nx.reshape({32, 32})

      masked = Nx.select(Nx.reshape(m, {1, 1, 32, 32}), scores, Nx.Constants.neg_infinity(:f32))
      mx = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
      ex = Nx.exp(Nx.subtract(masked, mx))
      probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
      Nx.dot(probs, [3], [0, 1], v_, [2], [0, 1])
    end

    g_resh = DarkFlameMaster.to_graph(reshaped_mask_fa, [q, k, v], device: device)
    refute Enum.any?(g_resh.stages, &match?({:flash_attention, %{mask_kind: :causal}}, &1))

    # Odd rows are 100% masked with -Inf -> NaN matching Nx; even rows are finite and match Nx
    got_resh = DarkFlameMaster.jit(reshaped_mask_fa, device: device).(q, k, v)
    ref_resh = ref_eval(reshaped_mask_fa, [q, k, v])
    assert Nx.to_flat_list(Nx.is_nan(got_resh)) == Nx.to_flat_list(Nx.is_nan(ref_resh))

    finite_mask = Nx.logical_not(Nx.is_nan(ref_resh))
    got_fin = Nx.select(finite_mask, got_resh, 0.0)
    ref_fin = Nx.select(finite_mask, ref_resh, 0.0)
    assert_all_close(got_fin, ref_fin, 1.0e-3)

    # 3. Rank-3 FlashAttention {H, Sq, Skv} with distinct per-head {H, Skv} biases
    {q3, key} = Nx.Random.normal(key, 0.0, 0.4, shape: {4, 32, 32}, type: :f32)
    {k3, key} = Nx.Random.normal(key, 0.0, 0.4, shape: {4, 32, 32}, type: :f32)
    {v3, key} = Nx.Random.normal(key, 0.0, 0.4, shape: {4, 32, 32}, type: :f32)
    {q3d, key} = Nx.Random.normal(key, 0.0, 0.4, shape: {4, 2, 32}, type: :f32)
    {b3, _} = Nx.Random.normal(key, 0.0, 2.0, shape: {4, 32}, type: :f32)

    rank3_head_bias_fa = fn q_, k_, v_, b_ ->
      scores = Nx.dot(q_, [2], [0], k_, [2], [0]) |> Nx.divide(Nx.sqrt(32.0))
      masked = Nx.add(scores, Nx.broadcast(b_, Nx.shape(scores), axes: [0, 2]))
      mx = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
      ex = Nx.exp(Nx.subtract(masked, mx))
      probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
      Nx.dot(probs, [2], [0], v_, [1], [0])
    end

    g_r3_dec = DarkFlameMaster.to_graph(rank3_head_bias_fa, [q3d, k3, v3, b3], device: device)

    assert Enum.any?(
             g_r3_dec.stages,
             &match?(
               {:flash_attention,
                %{q_layout: :hsd, o_layout: :hsd, mask_kind: :bias_mask, mask_mode: :head_col}},
               &1
             )
           )

    check_both_or_cpu(rank3_head_bias_fa, [q3d, k3, v3, b3], 1.0e-3, device)
    check_both_or_cpu(rank3_head_bias_fa, [q3, k3, v3, b3], 1.0e-3, device)

    # 4. Additive inline select bias in Softmax: all-masked row, large logit > |fill|, and NaN lane
    additive_sm = fn x_, m_ ->
      s = Nx.add(x_, Nx.select(m_, 0.0, -10_000.0))
      mx = Nx.reduce_max(s, axes: [-1], keep_axes: true)
      ex = Nx.exp(Nx.subtract(s, mx))
      Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
    end

    x_sm =
      Nx.tensor(
        [
          [0.0, 2.0, -1.0, 1.0],
          [0.0, 20_000.0, -5.0, -5.0]
        ],
        type: :f32
      )

    m_sm = Nx.tensor([[0, 0, 0, 0], [1, 0, 1, 1]], type: :u8)
    g_asm = DarkFlameMaster.to_graph(additive_sm, [x_sm, m_sm], device: device)
    assert [{:softmax, %{mask_additive?: true}}] = g_asm.stages
    check_both_or_cpu(additive_sm, [x_sm, m_sm], 1.0e-5, device)

    x_nan = Nx.tensor([[1.0, :nan, 2.0, 3.0]], type: :f32)
    m_nan = Nx.tensor([[1, 0, 1, 1]], type: :u8)

    got_nan =
      Nx.Defn.jit_apply(additive_sm, [x_nan, m_nan], compiler: DarkFlameMaster, device: device)

    assert Nx.to_number(Nx.all(Nx.is_nan(got_nan))) == 1

    # 5. Finite additive causal penalty (-10000) MUST NOT promote to hard :causal
    finite_causal_fa = fn q_, k_, v_ ->
      scores = Nx.dot(q_, [3], [0, 1], k_, [3], [0, 1])
      causal = Nx.greater_equal(Nx.iota({32, 1}, axis: 0), Nx.iota({1, 32}, axis: 1))
      bias = Nx.select(causal, 0.0, -10_000.0)
      masked = Nx.add(scores, bias)
      mx = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
      ex = Nx.exp(Nx.subtract(masked, mx))
      probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
      Nx.dot(probs, [3], [0, 1], v_, [2], [0, 1])
    end

    g_fc = DarkFlameMaster.to_graph(finite_causal_fa, [q, k, v], device: device)
    refute Enum.any?(g_fc.stages, &match?({:flash_attention, %{mask_kind: :causal}}, &1))
    q_big = Nx.broadcast(Nx.tensor(50.0, type: :f32), {1, 4, 32, 32})
    k_big = Nx.broadcast(Nx.tensor(50.0, type: :f32), {1, 4, 32, 32})
    check_both_or_cpu(finite_causal_fa, [q_big, k_big, v], 1.0e-3, device)

    # 6. FlashDecode distinct finite biases (< -1e30) must NOT clamp to -1e30
    q_fd = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 2, 1, 32})
    k_fd = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 2, 32, 32})
    v_fd = Nx.iota({1, 2, 32, 32}, axis: 2, type: :f32)

    b_fd =
      Nx.tensor([-2.0e30 | List.duplicate(-3.0e30, 31)], type: :f32) |> Nx.reshape({1, 1, 1, 32})

    decode_bias_fa = fn q_, k_, v_, b_ ->
      scores = Nx.dot(q_, [3], [0, 1], k_, [3], [0, 1])
      masked = Nx.add(scores, b_)
      mx = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
      ex = Nx.exp(Nx.subtract(masked, mx))
      probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
      Nx.dot(probs, [3], [0, 1], v_, [2], [0, 1])
    end

    check_both_or_cpu(decode_bias_fa, [q_fd, k_fd, v_fd, b_fd], 1.0e-4, device)

    # 7. RMSNorm: lossy gamma cast (f32 -> s32 -> f32) NOT stripped; pre-gamma f16 cast preserved
    lossy_rms = fn x_, w_ ->
      mean_sq = Nx.mean(Nx.multiply(x_, x_), axes: [-1], keep_axes: true)
      g = w_ |> Nx.as_type(:s32) |> Nx.as_type(:f32)
      Nx.multiply(Nx.multiply(x_, Nx.rsqrt(Nx.add(mean_sq, 1.0e-5))), g)
    end

    x_r = Nx.iota({2, 16}, type: :f32)
    w_r = Nx.broadcast(Nx.tensor(0.75, type: :f32), {16})
    check_both_or_cpu(lossy_rms, [x_r, w_r], 1.0e-6, device)

    x_f16_alt =
      Nx.tensor(List.duplicate([1.0, 2.0], 8) |> List.flatten(), type: :f16)
      |> Nx.reshape({1, 16})

    w_f16_big = Nx.broadcast(Nx.tensor(51_808.0, type: :f16), {16})

    got_up =
      Nx.Defn.jit_apply(&FusionOps.rms_norm_f16_upcast/2, [x_f16_alt, w_f16_big],
        compiler: DarkFlameMaster,
        device: device
      )

    ref_up = ref_eval(&FusionOps.rms_norm_f16_upcast/2, [x_f16_alt, w_f16_big])
    assert Nx.to_number(Nx.any(Nx.is_infinity(got_up))) == 0
    assert_all_close(got_up, ref_up, 1.0e-2)

    # 8. Retained multi-consumer view_alias feeding attention (repeat-KV and causal bias)
    retained_view_fa = fn q_, k_in_, v_in_ ->
      # k_in_ is {1, 32, 2, 32}; reshape to view_alias also returned as an output
      k_view = Nx.reshape(k_in_, {1, 32, 2, 1, 32})
      v_view = Nx.reshape(v_in_, {1, 32, 2, 1, 32})
      k_rep = k_view |> Nx.broadcast({1, 32, 2, 2, 32}) |> Nx.reshape({1, 32, 4, 32})
      v_rep = v_view |> Nx.broadcast({1, 32, 2, 2, 32}) |> Nx.reshape({1, 32, 4, 32})
      qt = Nx.transpose(q_, axes: [0, 2, 1, 3])
      kt = Nx.transpose(k_rep, axes: [0, 2, 1, 3])
      vt = Nx.transpose(v_rep, axes: [0, 2, 1, 3])
      scores = Nx.dot(qt, [3], [0, 1], kt, [3], [0, 1]) |> Nx.divide(Nx.sqrt(32.0))
      causal = Nx.greater_equal(Nx.iota({32, 1}, axis: 0), Nx.iota({1, 32}, axis: 1))
      bias = Nx.select(causal, 0.0, Nx.Constants.min_finite(:f32))
      bias_view = Nx.reshape(bias, {1, 1, 32, 32})
      masked = Nx.add(scores, bias_view)
      mx = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
      ex = Nx.exp(Nx.subtract(masked, mx))
      probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
      out = Nx.dot(probs, [3], [0, 1], vt, [2], [0, 1]) |> Nx.transpose(axes: [0, 2, 1, 3])
      {out, Nx.sum(k_view), Nx.sum(Nx.equal(bias_view, 0.0))}
    end

    q_rv = Nx.transpose(q, axes: [0, 2, 1, 3])
    k_rv = Nx.slice_along_axis(q_rv, 0, 2, axis: 2)
    v_rv = Nx.slice_along_axis(Nx.transpose(v, axes: [0, 2, 1, 3]), 0, 2, axis: 2)

    {go, gk, gb} =
      Nx.Defn.jit_apply(retained_view_fa, [q_rv, k_rv, v_rv],
        compiler: DarkFlameMaster,
        device: device
      )

    {ro, rk, rb} = ref_eval(retained_view_fa, [q_rv, k_rv, v_rv])
    assert_all_close(go, ro, 1.5e-3)
    assert_all_close(gk, rk, 1.0e-3)
    assert_all_close(gb, rb, 1.0e-5)

    # 9. Cross-stage view_alias reshaped iota (idx = iota({32}) -> reshape({1, 32}) -> broadcast({32, 32}))
    # MUST NOT be misclassified as :causal (mask compares col <= col, i.e. all-true!)
    view_alias_iota_fa = fn q_, k_, v_ ->
      scores = Nx.dot(q_, [3], [0, 1], k_, [3], [0, 1]) |> Nx.divide(Nx.sqrt(32.0))
      idx = Nx.iota({32}, axis: 0)
      cols = idx |> Nx.reshape({1, 32}) |> Nx.broadcast({32, 32})
      m = Nx.less_equal(cols, cols)
      masked = Nx.select(Nx.reshape(m, {1, 1, 32, 32}), scores, Nx.Constants.neg_infinity(:f32))
      mx = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
      ex = Nx.exp(Nx.subtract(masked, mx))
      probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
      {Nx.dot(probs, [3], [0, 1], v_, [2], [0, 1]), Nx.sum(idx)}
    end

    g_va = DarkFlameMaster.to_graph(view_alias_iota_fa, [q, k, v], device: device)
    refute Enum.any?(g_va.stages, &match?({:flash_attention, %{mask_kind: :causal}}, &1))

    {gva_o, gva_s} =
      Nx.Defn.jit_apply(view_alias_iota_fa, [q, k, v], compiler: DarkFlameMaster, device: device)

    {rva_o, rva_s} = ref_eval(view_alias_iota_fa, [q, k, v])
    assert_all_close(gva_o, rva_o, 1.0e-3)
    assert_all_close(gva_s, rva_s, 1.0e-5)

    # 10. Rank-3 {H, Sq, Skv} with H == Sq == Skv and :head_col mask broadcast over [0, 2]
    # MUST NOT be misclassified as query-causal (Sq, Skv)
    {q32, key} = Nx.Random.normal(key, 0.0, 0.35, shape: {32, 32, 32}, type: :f32)
    {k32, key} = Nx.Random.normal(key, 0.0, 0.35, shape: {32, 32, 32}, type: :f32)
    {v32, _} = Nx.Random.normal(key, 0.0, 0.35, shape: {32, 32, 32}, type: :f32)

    head_col_tri_fa = fn q_, k_, v_ ->
      scores = Nx.dot(q_, [2], [0], k_, [2], [0]) |> Nx.divide(Nx.sqrt(32.0))
      tri = Nx.less_equal(Nx.iota({32, 32}, axis: 1), Nx.iota({32, 32}, axis: 0))
      m = Nx.broadcast(tri, {32, 32, 32}, axes: [0, 2])
      masked = Nx.select(m, scores, Nx.Constants.neg_infinity(:f32))
      mx = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
      ex = Nx.exp(Nx.subtract(masked, mx))
      probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
      Nx.dot(probs, [2], [0], v_, [1], [0])
    end

    g_hc = DarkFlameMaster.to_graph(head_col_tri_fa, [q32, k32, v32], device: device)
    refute Enum.any?(g_hc.stages, &match?({:flash_attention, %{mask_kind: :causal}}, &1))
    check_both_or_cpu(head_col_tri_fa, [q32, k32, v32], 1.5e-3, device)

    # 11. s8 wraparound (extent 160 >= 128) and u32 col - off underflow MUST NOT classify as :causal
    s8_wrap_fa = fn q_, k_, v_ ->
      scores = Nx.dot(q_, [3], [0, 1], k_, [3], [0, 1]) |> Nx.divide(Nx.sqrt(32.0))

      m =
        Nx.less_equal(
          Nx.iota({160, 160}, axis: 1, type: :s8),
          Nx.iota({160, 160}, axis: 0, type: :s8)
        )

      masked = Nx.select(Nx.reshape(m, {1, 1, 160, 160}), scores, Nx.Constants.neg_infinity(:f32))
      mx = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
      ex = Nx.exp(Nx.subtract(masked, mx))
      probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
      Nx.dot(probs, [3], [0, 1], v_, [2], [0, 1])
    end

    q160 = Nx.template({1, 2, 160, 32}, :f32)
    g_s8 = DarkFlameMaster.to_graph(s8_wrap_fa, [q160, q160, q160], device: device)
    refute Enum.any?(g_s8.stages, &match?({:flash_attention, %{mask_kind: :causal}}, &1))

    u32_underflow_fa = fn q_, k_, v_ ->
      scores = Nx.dot(q_, [3], [0, 1], k_, [3], [0, 1]) |> Nx.divide(Nx.sqrt(32.0))
      rows = Nx.iota({16, 32}, axis: 0, type: :u32)
      cols = Nx.iota({16, 32}, axis: 1, type: :u32)
      m = Nx.less_equal(Nx.subtract(cols, Nx.tensor(16, type: :u32)), rows)
      masked = Nx.select(Nx.reshape(m, {1, 1, 16, 32}), scores, Nx.Constants.neg_infinity(:f32))
      mx = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
      ex = Nx.exp(Nx.subtract(masked, mx))
      probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
      Nx.dot(probs, [3], [0, 1], v_, [2], [0, 1])
    end

    q_u32 = Nx.slice_along_axis(q, 0, 16, axis: 2)
    g_u32 = DarkFlameMaster.to_graph(u32_underflow_fa, [q_u32, k, v], device: device)
    refute Enum.any?(g_u32.stages, &match?({:flash_attention, %{mask_kind: :causal}}, &1))
    check_both_or_cpu(u32_underflow_fa, [q_u32, k, v], 1.5e-3, device)

    # 12. Finite replacement causal fill (-10000) MUST NOT promote to hard :causal
    finite_repl_fa = fn q_, k_, v_ ->
      scores = Nx.dot(q_, [3], [0, 1], k_, [3], [0, 1])
      causal = Nx.greater_equal(Nx.iota({32, 1}, axis: 0), Nx.iota({1, 32}, axis: 1))
      masked = Nx.select(Nx.broadcast(causal, Nx.shape(scores), axes: [2, 3]), scores, -10_000.0)
      mx = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
      ex = Nx.exp(Nx.subtract(masked, mx))
      probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
      Nx.dot(probs, [3], [0, 1], v_, [2], [0, 1])
    end

    g_fr = DarkFlameMaster.to_graph(finite_repl_fa, [q, k, v], device: device)
    refute Enum.any?(g_fr.stages, &match?({:flash_attention, %{mask_kind: :causal}}, &1))
    q_neg_big = Nx.broadcast(Nx.tensor(25.0, type: :f32), {1, 4, 32, 32})
    k_neg_big = Nx.broadcast(Nx.tensor(-25.0, type: :f32), {1, 4, 32, 32})
    check_both_or_cpu(finite_repl_fa, [q_neg_big, k_neg_big, v], 1.5e-3, device)

    # 13. RMSNorm cast_before_gamma? with f32 gamma (no rounding to f16), non-hoisted f16 shift,
    # and preserved cast_before_gamma? when fused into :rope
    rms_f32_gamma = fn x_, w_ ->
      xf = Nx.as_type(x_, :f32)
      ms = Nx.mean(Nx.multiply(xf, xf), axes: [-1], keep_axes: true)
      norm_f16 = Nx.as_type(Nx.multiply(xf, Nx.rsqrt(Nx.add(ms, 1.0e-5))), :f16)
      Nx.multiply(norm_f16, w_)
    end

    w_f32_huge = Nx.broadcast(Nx.tensor(70_000.0, type: :f32), {16})
    got_f32g = DarkFlameMaster.jit(rms_f32_gamma, device: device).(x_f16_alt, w_f32_huge)
    ref_f32g = ref_eval(rms_f32_gamma, [x_f16_alt, w_f32_huge])
    assert Nx.to_number(Nx.any(Nx.is_infinity(got_f32g))) == 0
    assert_all_close(got_f32g, ref_f32g, 1.0)

    rms_f16_shift_upcast = fn x_, w_ ->
      xf = Nx.as_type(x_, :f32)
      ms = Nx.mean(Nx.multiply(xf, xf), axes: [-1], keep_axes: true)
      w_shifted = Nx.add(w_, Nx.tensor(1.0, type: :f16)) |> Nx.as_type(:f32)
      Nx.multiply(Nx.multiply(xf, Nx.rsqrt(Nx.add(ms, 1.0e-5))), w_shifted)
    end

    w_2048 = Nx.broadcast(Nx.tensor(2048.0, type: :f16), {16})
    got_s2048 = DarkFlameMaster.jit(rms_f16_shift_upcast, device: device).(x_f16_alt, w_2048)
    ref_s2048 = ref_eval(rms_f16_shift_upcast, [x_f16_alt, w_2048])
    assert_all_close(got_s2048, ref_s2048, 1.0e-2)

    if device == :gpu do
      rms_rope_f16 = fn x_, w_, cos_, sin_ ->
        xf = Nx.as_type(x_, :f32)
        ms = Nx.mean(Nx.multiply(xf, xf), axes: [-1], keep_axes: true)
        norm_f16 = Nx.as_type(Nx.multiply(xf, Nx.rsqrt(Nx.add(ms, 1.0e-5))), :f16)
        h = Nx.multiply(norm_f16, w_)
        h1 = Nx.slice_along_axis(h, 0, 8, axis: -1)
        h2 = Nx.slice_along_axis(h, 8, 8, axis: -1)
        o1 = Nx.subtract(Nx.multiply(h1, cos_), Nx.multiply(h2, sin_))
        o2 = Nx.add(Nx.multiply(h2, cos_), Nx.multiply(h1, sin_))
        Nx.concatenate([o1, o2], axis: -1)
      end

      x_rr = Nx.reshape(x_f16_alt, {1, 1, 1, 16})
      cos_rr = Nx.broadcast(Nx.tensor(1.0, type: :f16), {1, 1, 1, 8})
      sin_rr = Nx.broadcast(Nx.tensor(0.0, type: :f16), {1, 1, 1, 8})

      g_rr =
        DarkFlameMaster.to_graph(rms_rope_f16, [x_rr, w_f16_big, cos_rr, sin_rr], device: :gpu)

      assert Enum.any?(g_rr.stages, &match?({:rope, %{norm_cast_before_gamma?: true}}, &1))

      got_rr =
        DarkFlameMaster.jit(rms_rope_f16, device: :gpu).(x_rr, w_f16_big, cos_rr, sin_rr)

      ref_rr = ref_eval(rms_rope_f16, [x_rr, w_f16_big, cos_rr, sin_rr])
      assert Nx.to_number(Nx.any(Nx.is_infinity(got_rr))) == 0
      assert_all_close(got_rr, ref_rr, 1.0e-1)
    end
  end
end
