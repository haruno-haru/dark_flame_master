defmodule DarkFlameMaster.FusedLlmOpsTest do
  use ExUnit.Case, async: false

  import Nx.Defn

  alias DarkFlameMaster.{Donation, Dynamic, GPU}

  @gpu_backend {DarkFlameMaster.Backend, device: :gpu}

  defmodule Ops do
    defn layer_norm_var(x, gamma, beta) do
      mean = Nx.mean(x, axes: [-1], keep_axes: true)
      var = Nx.variance(x, axes: [-1], keep_axes: true)
      (x - mean) * Nx.rsqrt(var + 1.0e-5) * gamma + beta
    end

    defn layer_norm_manual(x, gamma, beta) do
      mean = Nx.mean(x, axes: [-1], keep_axes: true)
      diff = x - mean
      var = Nx.mean(diff * diff, axes: [-1], keep_axes: true)
      diff / Nx.sqrt(var + 1.0e-5) * gamma + beta
    end

    defn layer_norm_no_affine(x) do
      mean = Nx.mean(x, axes: [-1], keep_axes: true)
      var = Nx.variance(x, axes: [-1], keep_axes: true)
      (x - mean) * Nx.rsqrt(var + 1.0e-5)
    end

    defn layer_norm_ddof1(x, gamma) do
      mean = Nx.mean(x, axes: [-1], keep_axes: true)
      var = Nx.variance(x, axes: [-1], keep_axes: true, ddof: 1)
      (x - mean) * Nx.rsqrt(var + 1.0e-5) * gamma
    end

    defn layer_norm_mixed_f16(x, gamma, beta) do
      xf = Nx.as_type(x, :f32)
      mean = Nx.mean(xf, axes: [-1], keep_axes: true)
      var = Nx.variance(xf, axes: [-1], keep_axes: true)
      Nx.as_type((xf - mean) * Nx.rsqrt(var + 1.0e-5) * gamma + beta, :f16)
    end

    defn layer_norm_residual(x, gamma, beta) do
      x + layer_norm_var(x, gamma, beta)
    end

    defn layer_norm_axis0_gamma(x, gamma) do
      mean = Nx.mean(x, axes: [-1], keep_axes: true)
      var = Nx.variance(x, axes: [-1], keep_axes: true)
      g0 = Nx.broadcast(gamma, x.shape, axes: [0])
      (x - mean) * Nx.rsqrt(var + 1.0e-5) * g0
    end

    defn layer_norm_transposed_mean(x) do
      mean = Nx.mean(x, axes: [-1], keep_axes: true)
      mean_t = Nx.broadcast(Nx.transpose(mean), x.shape)
      diff = x - mean_t
      var = Nx.mean(diff * diff, axes: [-1], keep_axes: true)
      diff * Nx.rsqrt(var + 1.0e-5)
    end

    defn ce_idx_masked_sum(logits, idx, mask) do
      Nx.sum(ce_idx_lse(logits, idx) * mask)
    end

    defn ce_idx_plus_aux(logits, idx, aux) do
      ce_idx_lse(logits, idx) + aux
    end

    defn ce_soft_log_softmax(logits, targets) do
      m = Nx.reduce_max(logits, axes: [-1], keep_axes: true)
      sh = logits - m
      lp = sh - Nx.log(Nx.sum(Nx.exp(sh), axes: [-1], keep_axes: true))
      -Nx.sum(targets * lp, axes: [-1])
    end

    defn ce_soft_log_prob(logits, targets) do
      m = Nx.reduce_max(logits, axes: [-1], keep_axes: true)
      e = Nx.exp(logits - m)
      p = e / Nx.sum(e, axes: [-1], keep_axes: true)
      -Nx.sum(targets * Nx.log(p), axes: [-1])
    end

    defn ce_soft_mean(logits, targets) do
      Nx.mean(ce_soft_log_softmax(logits, targets))
    end

    defn ce_idx_lse(logits, idx) do
      m = Nx.reduce_max(logits, axes: [-1], keep_axes: true)
      sh = logits - m
      lse = m + Nx.log(Nx.sum(Nx.exp(sh), axes: [-1], keep_axes: true))
      {rows, _cols} = logits.shape
      picked = Nx.take_along_axis(logits, Nx.reshape(idx, {rows, 1}), axis: -1)
      Nx.squeeze(lse - picked, axes: [-1])
    end

    defn ce_idx_log_softmax(logits, idx) do
      m = Nx.reduce_max(logits, axes: [-1], keep_axes: true)
      sh = logits - m
      lp = sh - Nx.log(Nx.sum(Nx.exp(sh), axes: [-1], keep_axes: true))
      {rows, _cols} = logits.shape
      -Nx.squeeze(Nx.take_along_axis(lp, Nx.reshape(idx, {rows, 1}), axis: -1), axes: [-1])
    end

    defn ce_idx_3d(logits, idx) do
      m = Nx.reduce_max(logits, axes: [-1], keep_axes: true)
      sh = logits - m
      lse = m + Nx.log(Nx.sum(Nx.exp(sh), axes: [-1], keep_axes: true))
      {b, t, _v} = logits.shape
      picked = Nx.take_along_axis(logits, Nx.reshape(idx, {b, t, 1}), axis: -1)
      Nx.squeeze(lse - picked, axes: [-1])
    end

    defn rope_half_split_a(x, cos, sin) do
      half = div(Nx.axis_size(x, -1), 2)
      x1 = Nx.slice_along_axis(x, 0, half, axis: -1)
      x2 = Nx.slice_along_axis(x, half, half, axis: -1)
      o1 = x1 * cos - x2 * sin
      o2 = x2 * cos + x1 * sin
      Nx.concatenate([o1, o2], axis: -1)
    end

    defn rope_half_split_b(x, cos, sin) do
      half = div(Nx.axis_size(x, -1), 2)
      x1 = Nx.slice_along_axis(x, 0, half, axis: -1)
      x2 = Nx.slice_along_axis(x, half, half, axis: -1)
      rot = Nx.concatenate([-x2, x1], axis: -1)
      x * cos + rot * sin
    end

    defn rope_interleaved(x, cos, sin) do
      {b, h, s, d} = x.shape
      half = div(d, 2)
      xr = Nx.reshape(x, {b, h, s, half, 2})
      xe = Nx.squeeze(Nx.slice_along_axis(xr, 0, 1, axis: -1), axes: [-1])
      xo = Nx.squeeze(Nx.slice_along_axis(xr, 1, 1, axis: -1), axes: [-1])
      oe = xe * cos - xo * sin
      oo = xo * cos + xe * sin
      Nx.reshape(Nx.stack([oe, oo], axis: -1), {b, h, s, d})
    end

    defn split_swiglu(gate_up) do
      half = div(Nx.axis_size(gate_up, -1), 2)
      g = Nx.slice_along_axis(gate_up, 0, half, axis: -1)
      u = Nx.slice_along_axis(gate_up, half, half, axis: -1)
      g * Nx.sigmoid(g) * u
    end

    defn split_swiglu_biased(gate_up, b_gate, b_up) do
      half = div(Nx.axis_size(gate_up, -1), 2)
      g = Nx.slice_along_axis(gate_up, 0, half, axis: -1) + b_gate
      u = Nx.slice_along_axis(gate_up, half, half, axis: -1) + b_up
      g * Nx.sigmoid(g) * u
    end

    defn split_geglu_erf(gate_up) do
      half = div(Nx.axis_size(gate_up, -1), 2)
      g = Nx.slice_along_axis(gate_up, 0, half, axis: -1)
      u = Nx.slice_along_axis(gate_up, half, half, axis: -1)
      gelu = 0.5 * g * (1.0 + Nx.erf(g / 1.4142135623730951))
      gelu * u
    end

    defn layer_norm_self_cast_gamma(x) do
      xf = Nx.as_type(x, :f32)
      mean = Nx.mean(xf, axes: [-1], keep_axes: true)
      var = Nx.variance(xf, axes: [-1], keep_axes: true)
      g = Nx.broadcast(xf, x.shape)
      (xf - mean) * Nx.rsqrt(var + 1.0e-5) * g
    end

    defn ce_idx_self_iota(logits) do
      m = Nx.reduce_max(logits, axes: [-1], keep_axes: true)
      sh = logits - m
      lse = m + Nx.log(Nx.sum(Nx.exp(sh), axes: [-1], keep_axes: true))
      {rows, _cols} = logits.shape
      i = Nx.iota({rows, 1, 1}, axis: 0, type: :s64)
      picked = Nx.gather(logits, Nx.concatenate([i, i], axis: 2), axes: [0, 1])
      Nx.squeeze(lse - picked, axes: [-1])
    end

    defn rope_constant_angle(x) do
      half = div(Nx.axis_size(x, -1), 2)
      x1 = Nx.slice_along_axis(x, 0, half, axis: -1)
      x2 = Nx.slice_along_axis(x, half, half, axis: -1)
      o1 = x1 * 1.0 - x2 * 0.0
      o2 = x2 * 1.0 + x1 * 0.0
      Nx.concatenate([o1, o2], axis: -1)
    end

    defn rope_unit_last_cs(x, cos_r, sin_r) do
      half = div(Nx.axis_size(x, -1), 2)
      x1 = Nx.slice_along_axis(x, 0, half, axis: -1)
      x2 = Nx.slice_along_axis(x, half, half, axis: -1)
      o1 = x1 * cos_r - x2 * sin_r
      o2 = x2 * cos_r + x1 * sin_r
      Nx.concatenate([o1, o2], axis: -1)
    end

    defn rope_interleaved_reshaped_outer(x, cos, sin) do
      {b, h, s, d} = x.shape
      half = div(d, 2)
      xr = Nx.reshape(x, {b * 2, div(h, 2), s, half, 2})
      xe = Nx.squeeze(Nx.slice_along_axis(xr, 0, 1, axis: -1), axes: [-1])
      xo = Nx.squeeze(Nx.slice_along_axis(xr, 1, 1, axis: -1), axes: [-1])
      oe = xe * cos - xo * sin
      oo = xo * cos + xe * sin
      Nx.reshape(Nx.stack([oe, oo], axis: -1), {b, h, s, d})
    end

    defn split_reglu(gate_up) do
      half = div(Nx.axis_size(gate_up, -1), 2)
      g = Nx.slice_along_axis(gate_up, 0, half, axis: -1)
      u = Nx.slice_along_axis(gate_up, half, half, axis: -1)
      Nx.max(g, 0.0) * u
    end

    defn split_complex_mul(ab) do
      half = div(Nx.axis_size(ab, -1), 2)
      a = Nx.slice_along_axis(ab, 0, half, axis: -1)
      b = Nx.slice_along_axis(ab, half, half, axis: -1)
      a * b
    end

    defn split_geglu_tanh(gate_up) do
      half = div(Nx.axis_size(gate_up, -1), 2)
      g = Nx.slice_along_axis(gate_up, 0, half, axis: -1)
      u = Nx.slice_along_axis(gate_up, half, half, axis: -1)
      inner = 0.7978845608028654 * (g + 0.044715 * Nx.pow(g, 3.0))
      gelu = 0.5 * g * (1.0 + Nx.tanh(inner))
      gelu * u
    end

    defn grad_layer_norm(x, gamma, beta) do
      Nx.Defn.grad({x, gamma, beta}, fn {tx, tg, tb} ->
        Nx.sum(layer_norm_var(tx, tg, tb))
      end)
    end

    defn grad_ce_soft(logits, targets) do
      Nx.Defn.grad(logits, fn tl ->
        Nx.mean(ce_soft_log_softmax(tl, targets))
      end)
    end

    defn grad_ce_idx(logits, idx) do
      Nx.Defn.grad(logits, fn tl ->
        Nx.mean(ce_idx_lse(tl, idx))
      end)
    end

    defn grad_rope_a(x, cos, sin) do
      Nx.Defn.grad(x, fn tx ->
        Nx.sum(rope_half_split_a(tx, cos, sin) * rope_half_split_a(tx, cos, sin))
      end)
    end

    defn grad_split_swiglu(gate_up) do
      Nx.Defn.grad(gate_up, fn t ->
        Nx.sum(split_swiglu(t))
      end)
    end
  end

  defp to_host(t), do: Nx.backend_copy(t, Nx.BinaryBackend)

  defp assert_all_close(actual, expected, atol) do
    a = to_host(actual) |> Nx.as_type(:f32)
    e = to_host(expected) |> Nx.as_type(:f32)
    assert actual.shape == expected.shape
    assert Nx.to_number(Nx.any(Nx.is_nan(a))) == 0, "actual contains NaN"
    max_diff = Nx.subtract(a, e) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
    assert max_diff <= atol, "max_diff=#{max_diff} > atol=#{atol}"
  end

  defp ref_tensor(shape, type, offset \\ 0.0) do
    n = Tuple.product(shape)

    Nx.iota({n}, type: :f32)
    |> Nx.multiply(0.13)
    |> Nx.sin()
    |> Nx.add(offset)
    |> Nx.reshape(shape)
    |> Nx.as_type(type)
  end

  describe "graph fusion invariants" do
    test "fuses LayerNorm, Cross-Entropy, RoPE, and Split-GLU into single stages with zero temps" do
      cases = [
        {:layer_norm, &Ops.layer_norm_var/3,
         [Nx.template({2, 8, 64}, :f32), Nx.template({64}, :f32), Nx.template({64}, :f32)]},
        {:layer_norm, &Ops.layer_norm_manual/3,
         [Nx.template({2, 8, 64}, :f32), Nx.template({64}, :f32), Nx.template({64}, :f32)]},
        {:layer_norm, &Ops.layer_norm_no_affine/1, [Nx.template({4, 64}, :f32)]},
        {:layer_norm, &Ops.layer_norm_ddof1/2,
         [Nx.template({4, 64}, :f32), Nx.template({64}, :f32)]},
        {:layer_norm, &Ops.layer_norm_mixed_f16/3,
         [Nx.template({2, 8, 64}, :f16), Nx.template({64}, :f32), Nx.template({64}, :f32)]},
        {:cross_entropy_soft, &Ops.ce_soft_log_softmax/2,
         [Nx.template({16, 128}, :f32), Nx.template({16, 128}, :f32)]},
        {:cross_entropy_soft, &Ops.ce_soft_log_prob/2,
         [Nx.template({16, 128}, :f32), Nx.template({16, 128}, :f32)]},
        {:cross_entropy_idx, &Ops.ce_idx_lse/2,
         [Nx.template({16, 128}, :f32), Nx.template({16}, :s32)]},
        {:cross_entropy_idx, &Ops.ce_idx_log_softmax/2,
         [Nx.template({16, 128}, :f32), Nx.template({16}, :s32)]},
        {:cross_entropy_idx, &Ops.ce_idx_3d/2,
         [Nx.template({2, 8, 128}, :f32), Nx.template({2, 8}, :s32)]},
        {:rope, &Ops.rope_half_split_a/3,
         [
           Nx.template({1, 4, 16, 32}, :f16),
           Nx.template({1, 1, 16, 16}, :f16),
           Nx.template({1, 1, 16, 16}, :f16)
         ]},
        {:rope, &Ops.rope_half_split_b/3,
         [
           Nx.template({1, 4, 16, 32}, :f16),
           Nx.template({1, 1, 16, 32}, :f16),
           Nx.template({1, 1, 16, 32}, :f16)
         ]},
        {:rope, &Ops.rope_interleaved/3,
         [
           Nx.template({1, 4, 16, 32}, :f16),
           Nx.template({1, 1, 16, 16}, :f16),
           Nx.template({1, 1, 16, 16}, :f16)
         ]},
        {:split_elem, &Ops.split_swiglu/1, [Nx.template({2, 8, 128}, :f16)]},
        {:split_elem, &Ops.split_swiglu_biased/3,
         [Nx.template({2, 8, 128}, :f32), Nx.template({64}, :f32), Nx.template({64}, :f32)]},
        {:split_elem, &Ops.split_geglu_erf/1, [Nx.template({2, 8, 128}, :f32)]},
        {:split_elem, &Ops.split_geglu_tanh/1, [Nx.template({2, 8, 128}, :f32)]}
      ]

      for device <- [:cpu, :gpu], {expected_kind, fun, tmpls} <- cases do
        {g, _} = Dynamic.build_graph(fun, tmpls, device: device)
        assert Enum.map(g.stages, &elem(&1, 0)) == [expected_kind]
        assert g.temp_buffers == []
      end

      # LayerNorm and RoPE both support safe in-place GPU buffer donation
      {g_ln, _} =
        Dynamic.build_graph(
          &Ops.layer_norm_var/3,
          [
            Nx.donatable(Nx.template({2, 8, 64}, :f32)),
            Nx.template({64}, :f32),
            Nx.template({64}, :f32)
          ],
          device: :gpu
        )

      assert Donation.plan(g_ln) == [0]

      {g_rope, _} =
        Dynamic.build_graph(
          &Ops.rope_half_split_a/3,
          [
            Nx.donatable(Nx.template({1, 4, 16, 32}, :f16)),
            Nx.template({1, 1, 16, 16}, :f16),
            Nx.template({1, 1, 16, 16}, :f16)
          ],
          device: :gpu
        )

      assert Donation.plan(g_rope) == [0]

      # Composed LayerNorm residual and masked Index Cross-Entropy split trailing fused_elem cleanly
      for device <- [:cpu, :gpu] do
        {g_res, _} =
          Dynamic.build_graph(
            &Ops.layer_norm_residual/3,
            [Nx.template({2, 8, 64}, :f32), Nx.template({64}, :f32), Nx.template({64}, :f32)],
            device: device
          )

        assert Enum.map(g_res.stages, &elem(&1, 0)) == [:layer_norm, :fused_elem]

        {g_ce_mask, _} =
          Dynamic.build_graph(
            &Ops.ce_idx_masked_sum/3,
            [Nx.template({16, 128}, :f32), Nx.template({16}, :s32), Nx.template({16}, :f32)],
            device: device
          )

        assert Enum.map(g_ce_mask.stages, &elem(&1, 0)) == [
                 :cross_entropy_idx,
                 :fused_elem,
                 :reduce
               ]

        assert Enum.all?(g_ce_mask.temp_buffers, fn tmp -> tmp.size == 16 end)

        {g_ce_aux, _} =
          Dynamic.build_graph(
            &Ops.ce_idx_plus_aux/3,
            [Nx.template({16, 128}, :f32), Nx.template({16}, :s32), Nx.template({16}, :f32)],
            device: device
          )

        assert Enum.map(g_ce_aux.stages, &elem(&1, 0)) == [:cross_entropy_idx, :fused_elem]
        assert Enum.all?(g_ce_aux.temp_buffers, fn tmp -> tmp.size == 16 end)

        # Negative broadcast-axis checks: axis-0 gamma must never be mis-fused as column gamma,
        # and transposed keep_axes mean broadcast must never fuse as LayerNorm.
        {g_ax0, _} =
          Dynamic.build_graph(
            &Ops.layer_norm_axis0_gamma/2,
            [Nx.template({32, 32}, :f32), Nx.template({32}, :f32)],
            device: device
          )

        refute Enum.any?(g_ax0.stages, fn
                 {:layer_norm, st} -> st.gamma != nil
                 _ -> false
               end)

        {g_tmean, _} =
          Dynamic.build_graph(
            &Ops.layer_norm_transposed_mean/1,
            [Nx.template({32, 32}, :f32)],
            device: device
          )

        refute Enum.any?(g_tmean.stages, &match?({:layer_norm, _}, &1))

        # Dynamic-shape single-stage fusion invariants
        dyn_cases = [
          {:layer_norm, &Ops.layer_norm_var/3,
           [
             DarkFlameMaster.dyn({:b, :d}, :f32),
             DarkFlameMaster.dyn({:d}, :f32),
             DarkFlameMaster.dyn({:d}, :f32)
           ]},
          {:cross_entropy_idx, &Ops.ce_idx_lse/2,
           [DarkFlameMaster.dyn({:rows, 256}, :f32), DarkFlameMaster.dyn({:rows}, :s32)]},
          {:rope, &Ops.rope_half_split_a/3,
           [
             DarkFlameMaster.dyn({2, :seq, 4, 16}, :f32),
             DarkFlameMaster.dyn({1, :seq, 1, 8}, :f32),
             DarkFlameMaster.dyn({1, :seq, 1, 8}, :f32)
           ]},
          {:split_elem, &Ops.split_swiglu_biased/3,
           [
             DarkFlameMaster.dyn({2, :seq, 64}, :f32),
             Nx.template({32}, :f32),
             Nx.template({32}, :f32)
           ]}
        ]

        for {expected_kind, fun, tmpls} <- dyn_cases do
          {gd, _} = Dynamic.build_graph(fun, tmpls, device: device)
          assert Enum.map(gd.stages, &elem(&1, 0)) == [expected_kind]
          assert gd.temp_buffers == []
        end

        # RoPE negative-fusion checks: constant angles, reshaped outer dims in interleaved mode,
        # and zero-row batch must not mis-fuse.
        {g_rc, _} =
          Dynamic.build_graph(&Ops.rope_constant_angle/1, [Nx.template({2, 8, 32}, :f32)],
            device: device
          )

        refute Enum.any?(g_rc.stages, &match?({:rope, _}, &1))

        # Broadcast cos/sin with last axis absent (last_unit? == true) fuses cleanly
        {g_ru, _} =
          Dynamic.build_graph(
            &Ops.rope_unit_last_cs/3,
            [Nx.template({8, 32}, :f32), Nx.template({8, 1}, :f32), Nx.template({8, 1}, :f32)],
            device: device
          )

        assert Enum.map(g_ru.stages, &elem(&1, 0)) == [:rope]
        assert g_ru.temp_buffers == []

        {g_ri, _} =
          Dynamic.build_graph(
            &Ops.rope_interleaved_reshaped_outer/3,
            [
              Nx.template({2, 4, 8, 32}, :f32),
              Nx.template({1, 2, 8, 16}, :f32),
              Nx.template({1, 2, 8, 16}, :f32)
            ],
            device: device
          )

        refute Enum.any?(g_ri.stages, &match?({:rope, _}, &1))

        {g_rz, _} =
          Dynamic.build_graph(
            &Ops.rope_half_split_a/3,
            [
              Nx.template({2, 0, 16, 32}, :f32),
              Nx.template({2, 1, 16, 16}, :f32),
              Nx.template({2, 1, 16, 16}, :f32)
            ],
            device: device
          )

        refute Enum.any?(g_rz.stages, &match?({:rope, _}, &1))

        # Split-ReGLU and complex split-mul fuse cleanly into :split_elem
        {g_reglu, _} =
          Dynamic.build_graph(&Ops.split_reglu/1, [Nx.template({2, 8, 64}, :f32)], device: device)

        assert Enum.map(g_reglu.stages, &elem(&1, 0)) == [:split_elem]

        {g_cmul, _} =
          Dynamic.build_graph(&Ops.split_complex_mul/1, [Nx.template({2, 8, 64}, :c64)],
            device: device
          )

        assert Enum.map(g_cmul.stages, &elem(&1, 0)) == [:split_elem]
      end
    end
  end

  describe "fused LayerNorm on CPU and GPU" do
    test "matches BinaryBackend across hidden dimensions, dtypes, ddof=1, large mean offset, residual fusion, negative broadcast axes, and dynamic dims" do
      for device <- [:cpu, :gpu], cols <- [64, 1536, 4096, 6144, 8192, 10000, 777] do
        x = ref_tensor({3, cols}, :f32, 1000.0)
        g = ref_tensor({cols}, :f32, 1.0)
        b = ref_tensor({cols}, :f32, -0.25)

        f_var =
          DarkFlameMaster.compile(
            &Ops.layer_norm_var/3,
            [Nx.template({3, cols}, :f32), Nx.template({cols}, :f32), Nx.template({cols}, :f32)],
            device: device
          )

        f_man =
          DarkFlameMaster.compile(
            &Ops.layer_norm_manual/3,
            [Nx.template({3, cols}, :f32), Nx.template({cols}, :f32), Nx.template({cols}, :f32)],
            device: device
          )

        expected =
          Ops.layer_norm_var(Nx.as_type(x, :f64), Nx.as_type(g, :f64), Nx.as_type(b, :f64))

        # At offset=1000.0, f32 inputs carry ~1e-4 quantization and ~1e-3 sum/std error
        assert_all_close(f_var.(x, g, b), expected, 2.5e-3)
        assert_all_close(f_man.(x, g, b), expected, 2.5e-3)
      end

      # Residual fusion and negative broadcast-axis parity
      for device <- [:cpu, :gpu] do
        xr = ref_tensor({2, 8, 64}, :f32)
        gr = ref_tensor({64}, :f32, 1.0)
        br = ref_tensor({64}, :f32, -0.1)

        f_res =
          DarkFlameMaster.compile(
            &Ops.layer_norm_residual/3,
            [Nx.template({2, 8, 64}, :f32), Nx.template({64}, :f32), Nx.template({64}, :f32)],
            device: device
          )

        assert_all_close(f_res.(xr, gr, br), Ops.layer_norm_residual(xr, gr, br), 1.0e-4)

        xsq = ref_tensor({32, 32}, :f32)
        gsq = ref_tensor({32}, :f32, 1.0)

        f_ax0 =
          DarkFlameMaster.compile(
            &Ops.layer_norm_axis0_gamma/2,
            [Nx.template({32, 32}, :f32), Nx.template({32}, :f32)],
            device: device
          )

        assert_all_close(f_ax0.(xsq, gsq), Ops.layer_norm_axis0_gamma(xsq, gsq), 1.0e-4)

        f_tmean =
          DarkFlameMaster.compile(
            &Ops.layer_norm_transposed_mean/1,
            [Nx.template({32, 32}, :f32)],
            device: device
          )

        assert_all_close(f_tmean.(xsq), Ops.layer_norm_transposed_mean(xsq), 1.0e-4)

        # Self-aliasing cast gamma (xf used as both input and gamma must not drop xf buffer)
        x16_row = ref_tensor({1, 64}, :f16)

        f_self_g =
          DarkFlameMaster.compile(&Ops.layer_norm_self_cast_gamma/1, [Nx.template({1, 64}, :f16)],
            device: device
          )

        assert_all_close(
          f_self_g.(x16_row),
          Ops.layer_norm_self_cast_gamma(x16_row),
          1.0e-3
        )
      end

      # f16, bf16, no-affine, ddof=1, mixed-precision f16->f32->f16
      for device <- [:cpu, :gpu] do
        for {dtype, tol} <- [f16: 1.5e-2, bf16: 5.0e-2] do
          x = ref_tensor({2, 4, 128}, dtype)
          g = ref_tensor({128}, dtype, 1.0)
          b = ref_tensor({128}, dtype, 0.1)

          f =
            DarkFlameMaster.compile(
              &Ops.layer_norm_var/3,
              [
                Nx.template({2, 4, 128}, dtype),
                Nx.template({128}, dtype),
                Nx.template({128}, dtype)
              ],
              device: device
            )

          assert_all_close(f.(x, g, b), Ops.layer_norm_var(x, g, b), tol)
        end

        x32 = ref_tensor({4, 64}, :f32)
        g32 = ref_tensor({64}, :f32, 1.0)
        b32 = ref_tensor({64}, :f32, 0.2)

        f_no =
          DarkFlameMaster.compile(&Ops.layer_norm_no_affine/1, [Nx.template({4, 64}, :f32)],
            device: device
          )

        assert_all_close(f_no.(x32), Ops.layer_norm_no_affine(x32), 1.0e-4)

        f_ddof =
          DarkFlameMaster.compile(
            &Ops.layer_norm_ddof1/2,
            [Nx.template({4, 64}, :f32), Nx.template({64}, :f32)],
            device: device
          )

        assert_all_close(f_ddof.(x32, g32), Ops.layer_norm_ddof1(x32, g32), 1.0e-4)

        x16 = ref_tensor({2, 4, 64}, :f16)

        f_mix =
          DarkFlameMaster.compile(
            &Ops.layer_norm_mixed_f16/3,
            [Nx.template({2, 4, 64}, :f16), Nx.template({64}, :f32), Nx.template({64}, :f32)],
            device: device
          )

        assert_all_close(f_mix.(x16, g32, b32), Ops.layer_norm_mixed_f16(x16, g32, b32), 5.0e-3)

        # Dynamic batch and dynamic hidden dim
        f_dyn =
          DarkFlameMaster.compile(
            &Ops.layer_norm_var/3,
            [
              DarkFlameMaster.dyn({:b, :d}, :f32),
              DarkFlameMaster.dyn({:d}, :f32),
              DarkFlameMaster.dyn({:d}, :f32)
            ],
            device: device
          )

        for {b_sz, d_sz} <- [{3, 32}, {5, 130}] do
          xd = ref_tensor({b_sz, d_sz}, :f32)
          gd = ref_tensor({d_sz}, :f32, 1.0)
          bd = ref_tensor({d_sz}, :f32)
          assert_all_close(f_dyn.(xd, gd, bd), Ops.layer_norm_var(xd, gd, bd), 1.0e-4)
        end
      end
    end

    @tag :gpu
    test "LayerNorm donates input buffer in-place on GPU with zero VRAM growth" do
      f_don =
        DarkFlameMaster.compile(
          &Ops.layer_norm_var/3,
          [
            Nx.donatable(Nx.template({16, 4096}, :f32)),
            Nx.template({4096}, :f32),
            Nx.template({4096}, :f32)
          ],
          device: :gpu
        )

      x_h = ref_tensor({16, 4096}, :f32)
      g_h = ref_tensor({4096}, :f32, 1.0)
      b_h = ref_tensor({4096}, :f32, 0.1)

      g_g = Nx.backend_copy(g_h, @gpu_backend)
      b_g = Nx.backend_copy(b_h, @gpu_backend)
      x_g = Nx.backend_copy(x_h, @gpu_backend)

      {:ok, m0} = GPU.memory_info()
      out = f_don.(Nx.donatable(x_g), g_g, b_g)
      {:ok, m1} = GPU.memory_info()

      assert m1.live_bytes == m0.live_bytes
      assert m1.alloc_seq == m0.alloc_seq
      assert_raise ArgumentError, ~r/deallocated/, fn -> Nx.to_binary(x_g) end
      assert_all_close(out, Ops.layer_norm_var(x_h, g_h, b_h), 1.0e-4)
      Enum.each([g_g, b_g, out], &Nx.backend_deallocate/1)
    end
  end

  describe "fused Cross-Entropy Loss on CPU and GPU" do
    test "soft and index Cross-Entropy match BinaryBackend across dtypes, 3D shapes, masked -inf, zero rows, and dynamic dims" do
      for device <- [:cpu, :gpu] do
        for {cols, dtype, tol} <- [
              {64, :f32, 1.0e-4},
              {3200, :f32, 1.0e-4},
              {333, :f32, 1.0e-4},
              {256, :f16, 2.0e-2},
              {256, :bf16, 6.0e-2}
            ] do
          logits = ref_tensor({8, cols}, dtype)
          raw_t = ref_tensor({8, cols}, :f32, 1.2) |> Nx.max(0.0)

          targets =
            Nx.divide(raw_t, Nx.sum(raw_t, axes: [-1], keep_axes: true)) |> Nx.as_type(dtype)

          f_ls =
            DarkFlameMaster.compile(
              &Ops.ce_soft_log_softmax/2,
              [Nx.template({8, cols}, dtype), Nx.template({8, cols}, dtype)],
              device: device
            )

          f_lp =
            DarkFlameMaster.compile(
              &Ops.ce_soft_log_prob/2,
              [Nx.template({8, cols}, dtype), Nx.template({8, cols}, dtype)],
              device: device
            )

          ref = Ops.ce_soft_log_softmax(Nx.as_type(logits, :f32), Nx.as_type(targets, :f32))
          assert_all_close(f_ls.(logits, targets), ref, tol)
          assert_all_close(f_lp.(logits, targets), ref, tol)
        end

        # Edge cases: masked -inf logits with target=0.0 AND all-zero padded target row
        logits_edge =
          Nx.tensor(
            [
              [1.0, 2.0, -1.0e9, 0.5] ++ List.duplicate(-1.0e9, 12),
              [0.3, -0.7, 1.2, 0.1] ++ List.duplicate(0.0, 12)
            ],
            type: :f32
          )
          |> Nx.put_slice([0, 2], Nx.reshape(Nx.Constants.neg_infinity(:f32), {1, 1}))

        targets_edge =
          Nx.tensor(
            [
              [0.2, 0.8, 0.0, 0.0] ++ List.duplicate(0.0, 12),
              List.duplicate(0.0, 16)
            ],
            type: :f32
          )

        f_edge =
          DarkFlameMaster.compile(
            &Ops.ce_soft_log_softmax/2,
            [Nx.template({2, 16}, :f32), Nx.template({2, 16}, :f32)],
            device: device
          )

        edge_out = f_edge.(logits_edge, targets_edge)
        assert Nx.to_number(Nx.any(Nx.is_nan(to_host(edge_out)))) == 0
        assert_in_delta Nx.to_number(to_host(edge_out)[1]), 0.0, 1.0e-6

        # Full 4-element -inf SIMD chunks + finite values, nonzero target on -inf chunk,
        # all -inf row -> NaN, and [NaN, -inf, -inf, -inf] chunk -> NaN.
        neg_inf = Nx.Constants.neg_infinity(:f32)
        nan_f32 = Nx.Constants.nan(:f32)
        inf_chunk = Nx.broadcast(neg_inf, {1, 4})
        fin_chunk = Nx.tensor([[1.0, 2.0, 0.5, -0.5]], type: :f32)

        nan_inf_chunk =
          Nx.concatenate([Nx.reshape(nan_f32, {1, 1}), Nx.broadcast(neg_inf, {1, 3})], axis: 1)

        row_chunk_inf_fin = Nx.concatenate([inf_chunk, inf_chunk, fin_chunk, fin_chunk], axis: 1)
        row_all_inf = Nx.broadcast(neg_inf, {1, 16})
        row_nan_inf = Nx.concatenate([nan_inf_chunk, inf_chunk, fin_chunk, fin_chunk], axis: 1)

        logits_inf =
          Nx.concatenate([row_chunk_inf_fin, row_chunk_inf_fin, row_all_inf, row_nan_inf],
            axis: 0
          )

        targets_inf =
          Nx.tensor(
            [
              # Row 0: t=0 on -inf chunks, valid distribution on finite tail
              [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.5, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0],
              # Row 1: t>0 on an all -inf chunk -> +inf cross-entropy
              [0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
              # Row 2: all -inf logits -> NaN
              [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
              # Row 3: [NaN, -inf, -inf, -inf] chunk -> NaN
              [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            ],
            type: :f32
          )

        f_soft_inf =
          DarkFlameMaster.compile(
            &Ops.ce_soft_log_softmax/2,
            [Nx.template({4, 16}, :f32), Nx.template({4, 16}, :f32)],
            device: device
          )

        soft_inf_out = to_host(f_soft_inf.(logits_inf, targets_inf))
        # Row 0 must match exact CE over the 8 finite elements
        fin8 = Nx.concatenate([fin_chunk, fin_chunk], axis: 1)
        t8 = Nx.tensor([[0.2, 0.5, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0]], type: :f32)
        ref_row0 = Ops.ce_soft_log_softmax(fin8, t8) |> Nx.squeeze() |> Nx.to_number()
        assert Nx.to_number(Nx.is_nan(soft_inf_out[0])) == 0
        assert_in_delta Nx.to_number(soft_inf_out[0]), ref_row0, 1.0e-4
        # Row 1 has t=0.5 on -inf -> +inf
        assert Nx.to_number(Nx.is_infinity(soft_inf_out[1])) == 1
        assert Nx.to_number(soft_inf_out[1]) == :infinity
        # Row 2 (all -inf) and Row 3 ([NaN, -inf, -inf, -inf]) -> NaN
        assert Nx.to_number(Nx.is_nan(soft_inf_out[2])) == 1
        assert Nx.to_number(Nx.is_nan(soft_inf_out[3])) == 1

        # Same -inf chunk / all -inf / [NaN, -inf, -inf, -inf] edge cases for Index CE
        idx_inf = Nx.tensor([9, 1, 8, 9], type: :s32)

        f_idx_inf =
          DarkFlameMaster.compile(
            &Ops.ce_idx_lse/2,
            [Nx.template({4, 16}, :f32), Nx.template({4}, :s32)],
            device: device
          )

        idx_inf_out = to_host(f_idx_inf.(logits_inf, idx_inf))

        ref_idx0 =
          Ops.ce_idx_lse(fin8, Nx.tensor([1], type: :s32)) |> Nx.squeeze() |> Nx.to_number()

        assert Nx.to_number(Nx.is_nan(idx_inf_out[0])) == 0
        assert_in_delta Nx.to_number(idx_inf_out[0]), ref_idx0, 1.0e-4
        # Row 1 picks index 1 which is -inf while other logits are finite -> +inf
        assert Nx.to_number(Nx.is_infinity(idx_inf_out[1])) == 1
        assert Nx.to_number(idx_inf_out[1]) == :infinity
        # Row 2 (all -inf) and Row 3 ([NaN, -inf, -inf, -inf]) -> NaN
        assert Nx.to_number(Nx.is_nan(idx_inf_out[2])) == 1
        assert Nx.to_number(Nx.is_nan(idx_inf_out[3])) == 1

        # +Inf logits must propagate NaN in both Soft CE (with non-zero and all-zero targets)
        # and Index CE on both CPU and GPU.
        pos_inf = Nx.Constants.infinity(:f32)

        logits_pinf =
          Nx.concatenate(
            [
              Nx.concatenate(
                [
                  Nx.reshape(pos_inf, {1, 1}),
                  Nx.tensor([[1.0, 2.0, 0.5]], type: :f32),
                  Nx.broadcast(0.0, {1, 12})
                ],
                axis: 1
              ),
              Nx.concatenate(
                [
                  Nx.reshape(pos_inf, {1, 1}),
                  Nx.tensor([[1.0, 2.0, 0.5]], type: :f32),
                  Nx.broadcast(0.0, {1, 12})
                ],
                axis: 1
              )
            ],
            axis: 0
          )

        targets_pinf =
          Nx.tensor(
            [
              [0.0, 1.0, 0.0, 0.0] ++ List.duplicate(0.0, 12),
              List.duplicate(0.0, 16)
            ],
            type: :f32
          )

        f_soft_pinf =
          DarkFlameMaster.compile(
            &Ops.ce_soft_log_softmax/2,
            [Nx.template({2, 16}, :f32), Nx.template({2, 16}, :f32)],
            device: device
          )

        pinf_soft_out = to_host(f_soft_pinf.(logits_pinf, targets_pinf))
        assert Nx.to_number(Nx.is_nan(pinf_soft_out[0])) == 1
        assert Nx.to_number(Nx.is_nan(pinf_soft_out[1])) == 1

        f_idx_pinf =
          DarkFlameMaster.compile(
            &Ops.ce_idx_lse/2,
            [Nx.template({2, 16}, :f32), Nx.template({2}, :s32)],
            device: device
          )

        pinf_idx_out = to_host(f_idx_pinf.(logits_pinf, Nx.tensor([1, 0], type: :s32)))
        assert Nx.to_number(Nx.is_nan(pinf_idx_out[0])) == 1
        assert Nx.to_number(Nx.is_nan(pinf_idx_out[1])) == 1

        # Self-aliasing iota in gather indices must not drop the live iota buffer
        logits_si = ref_tensor({16, 32}, :f32)

        f_si =
          DarkFlameMaster.compile(&Ops.ce_idx_self_iota/1, [Nx.template({16, 32}, :f32)],
            device: device
          )

        assert_all_close(f_si.(logits_si), Ops.ce_idx_self_iota(logits_si), 1.0e-4)

        # Composed masked sum & aux add on Index CE
        logits_m = ref_tensor({16, 128}, :f32)
        idx_m = Nx.iota({16}, type: :s32)

        mask_m =
          Nx.tensor(
            [1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0],
            type: :f32
          )

        aux_m = ref_tensor({16}, :f32, 0.5)

        f_masked_sum =
          DarkFlameMaster.compile(
            &Ops.ce_idx_masked_sum/3,
            [Nx.template({16, 128}, :f32), Nx.template({16}, :s32), Nx.template({16}, :f32)],
            device: device
          )

        assert_all_close(
          f_masked_sum.(logits_m, idx_m, mask_m),
          Ops.ce_idx_masked_sum(logits_m, idx_m, mask_m),
          1.0e-3
        )

        f_aux =
          DarkFlameMaster.compile(
            &Ops.ce_idx_plus_aux/3,
            [Nx.template({16, 128}, :f32), Nx.template({16}, :s32), Nx.template({16}, :f32)],
            device: device
          )

        assert_all_close(
          f_aux.(logits_m, idx_m, aux_m),
          Ops.ce_idx_plus_aux(logits_m, idx_m, aux_m),
          1.0e-4
        )

        # Index Cross-Entropy (2D, 3D, s32/s64/u32, negative & OOB index clamping, dynamic rows)
        for {idx_type, idx_vals} <- [
              {:s32, [0, 3, -5, 9999, 17, 63, 1, 42]},
              {:s64, [5, 12, 0, 63, 31, 7, 19, 2]},
              {:u32, [0, 1, 2, 1000, 33, 63, 15, 8]}
            ] do
          logits = ref_tensor({8, 64}, :f32)
          idx = Nx.tensor(idx_vals, type: idx_type)

          f_lse =
            DarkFlameMaster.compile(
              &Ops.ce_idx_lse/2,
              [Nx.template({8, 64}, :f32), Nx.template({8}, idx_type)],
              device: device
            )

          f_ilp =
            DarkFlameMaster.compile(
              &Ops.ce_idx_log_softmax/2,
              [Nx.template({8, 64}, :f32), Nx.template({8}, idx_type)],
              device: device
            )

          ref = Ops.ce_idx_lse(logits, Nx.clip(idx, 0, 63))
          assert_all_close(f_lse.(logits, idx), ref, 1.0e-4)
          assert_all_close(f_ilp.(logits, idx), ref, 1.0e-4)
        end

        # 3D [B, T, V] index cross-entropy + dynamic rows
        logits3 = ref_tensor({2, 6, 128}, :f32)
        idx3 = Nx.tensor([[0, 5, 12, 63, 100, 127], [7, 1, 33, 44, 55, 66]], type: :s32)

        f3 =
          DarkFlameMaster.compile(
            &Ops.ce_idx_3d/2,
            [Nx.template({2, 6, 128}, :f32), Nx.template({2, 6}, :s32)],
            device: device
          )

        assert_all_close(f3.(logits3, idx3), Ops.ce_idx_3d(logits3, idx3), 1.0e-4)

        # Large-vocabulary index CE (exercises tpb=512 GPU path)
        logits_lv = ref_tensor({2, 16_384}, :f16)
        idx_lv = Nx.tensor([17, 16_380], type: :s32)

        f_lv =
          DarkFlameMaster.compile(
            &Ops.ce_idx_lse/2,
            [Nx.template({2, 16_384}, :f16), Nx.template({2}, :s32)],
            device: device
          )

        assert_all_close(
          f_lv.(logits_lv, idx_lv),
          Ops.ce_idx_lse(Nx.as_type(logits_lv, :f32), idx_lv),
          2.0e-2
        )

        f_dyn_ce =
          DarkFlameMaster.compile(
            &Ops.ce_idx_lse/2,
            [DarkFlameMaster.dyn({:rows, 256}, :f32), DarkFlameMaster.dyn({:rows}, :s32)],
            device: device
          )

        for r <- [4, 19] do
          ld = ref_tensor({r, 256}, :f32)
          id = Nx.iota({r}, type: :s32)
          assert_all_close(f_dyn_ce.(ld, id), Ops.ce_idx_lse(ld, id), 1.0e-4)
        end
      end
    end
  end

  describe "fused RoPE on CPU and GPU" do
    test "matches BinaryBackend for Half-Split A, Half-Split B (including distinct halves), Interleaved C, layouts, dtypes, and dynamic seq" do
      for device <- [:cpu, :gpu] do
        for {dtype, tol} <- [f32: 1.0e-5, f16: 5.0e-3, bf16: 2.0e-2] do
          x = ref_tensor({2, 4, 16, 32}, dtype)
          cos_h = ref_tensor({1, 1, 16, 16}, dtype)
          sin_h = ref_tensor({1, 1, 16, 16}, dtype, 0.2)
          # Distinct halves for Form B to prove cs_full? handles non-repeated cos/sin faithfully
          cos_f = ref_tensor({1, 1, 16, 32}, dtype)
          sin_f = ref_tensor({1, 1, 16, 32}, dtype, 0.3)

          fa =
            DarkFlameMaster.compile(
              &Ops.rope_half_split_a/3,
              [
                Nx.template({2, 4, 16, 32}, dtype),
                Nx.template({1, 1, 16, 16}, dtype),
                Nx.template({1, 1, 16, 16}, dtype)
              ],
              device: device
            )

          fb =
            DarkFlameMaster.compile(
              &Ops.rope_half_split_b/3,
              [
                Nx.template({2, 4, 16, 32}, dtype),
                Nx.template({1, 1, 16, 32}, dtype),
                Nx.template({1, 1, 16, 32}, dtype)
              ],
              device: device
            )

          fc =
            DarkFlameMaster.compile(
              &Ops.rope_interleaved/3,
              [
                Nx.template({2, 4, 16, 32}, dtype),
                Nx.template({1, 1, 16, 16}, dtype),
                Nx.template({1, 1, 16, 16}, dtype)
              ],
              device: device
            )

          assert_all_close(fa.(x, cos_h, sin_h), Ops.rope_half_split_a(x, cos_h, sin_h), tol)
          assert_all_close(fb.(x, cos_f, sin_f), Ops.rope_half_split_b(x, cos_f, sin_f), tol)
          assert_all_close(fc.(x, cos_h, sin_h), Ops.rope_interleaved(x, cos_h, sin_h), tol)
        end

        # [B, T, H, D] layout + non-multiple-of-4 half (dim=10, half=5) + dynamic seq
        x_bthd = ref_tensor({2, 12, 4, 10}, :f32)
        c_bthd = ref_tensor({1, 12, 1, 5}, :f32)
        s_bthd = ref_tensor({1, 12, 1, 5}, :f32, 0.1)

        f_bthd =
          DarkFlameMaster.compile(
            &Ops.rope_half_split_a/3,
            [
              DarkFlameMaster.dyn({2, :seq, 4, 10}, :f32),
              DarkFlameMaster.dyn({1, :seq, 1, 5}, :f32),
              DarkFlameMaster.dyn({1, :seq, 1, 5}, :f32)
            ],
            device: device
          )

        assert_all_close(
          f_bthd.(x_bthd, c_bthd, s_bthd),
          Ops.rope_half_split_a(x_bthd, c_bthd, s_bthd),
          1.0e-5
        )

        # Constant-angle RoPE, unit-last cos/sin broadcast, reshaped-outer interleaved RoPE,
        # and empty-batch RoPE must compile cleanly and match BinaryBackend.
        xc = ref_tensor({2, 8, 32}, :f32)

        f_rc =
          DarkFlameMaster.compile(&Ops.rope_constant_angle/1, [Nx.template({2, 8, 32}, :f32)],
            device: device
          )

        assert_all_close(f_rc.(xc), Ops.rope_constant_angle(xc), 1.0e-5)

        xt = ref_tensor({8, 32}, :f32)
        cr_u = ref_tensor({8, 1}, :f32)
        sr_u = ref_tensor({8, 1}, :f32, 0.2)

        f_ru =
          DarkFlameMaster.compile(
            &Ops.rope_unit_last_cs/3,
            [Nx.template({8, 32}, :f32), Nx.template({8, 1}, :f32), Nx.template({8, 1}, :f32)],
            device: device
          )

        assert_all_close(f_ru.(xt, cr_u, sr_u), Ops.rope_unit_last_cs(xt, cr_u, sr_u), 1.0e-5)

        xi = ref_tensor({2, 4, 8, 32}, :f32)
        ci = ref_tensor({1, 2, 8, 16}, :f32)
        si = ref_tensor({1, 2, 8, 16}, :f32, 0.2)

        f_ri =
          DarkFlameMaster.compile(
            &Ops.rope_interleaved_reshaped_outer/3,
            [
              Nx.template({2, 4, 8, 32}, :f32),
              Nx.template({1, 2, 8, 16}, :f32),
              Nx.template({1, 2, 8, 16}, :f32)
            ],
            device: device
          )

        assert_all_close(
          f_ri.(xi, ci, si),
          Ops.rope_interleaved_reshaped_outer(xi, ci, si),
          1.0e-5
        )

        f_rz =
          DarkFlameMaster.compile(
            &Ops.rope_half_split_a/3,
            [
              Nx.template({2, 0, 16, 32}, :f32),
              Nx.template({2, 1, 16, 16}, :f32),
              Nx.template({2, 1, 16, 16}, :f32)
            ],
            device: device
          )

        out_rz =
          f_rz.(
            Nx.broadcast(0.0, {2, 0, 16, 32}),
            Nx.broadcast(1.0, {2, 1, 16, 16}),
            Nx.broadcast(0.0, {2, 1, 16, 16})
          )

        assert out_rz.shape == {2, 0, 16, 32}
      end
    end

    @tag :gpu
    test "RoPE donates x in-place on GPU with zero VRAM growth" do
      f_don =
        DarkFlameMaster.compile(
          &Ops.rope_half_split_a/3,
          [
            Nx.donatable(Nx.template({1, 16, 128, 64}, :f16)),
            Nx.template({1, 1, 128, 32}, :f16),
            Nx.template({1, 1, 128, 32}, :f16)
          ],
          device: :gpu
        )

      x_h = ref_tensor({1, 16, 128, 64}, :f16)
      c_h = ref_tensor({1, 1, 128, 32}, :f16)
      s_h = ref_tensor({1, 1, 128, 32}, :f16, 0.1)

      x_g = Nx.backend_copy(x_h, @gpu_backend)
      c_g = Nx.backend_copy(c_h, @gpu_backend)
      s_g = Nx.backend_copy(s_h, @gpu_backend)

      {:ok, m0} = GPU.memory_info()
      out = f_don.(Nx.donatable(x_g), c_g, s_g)
      {:ok, m1} = GPU.memory_info()

      assert m1.live_bytes == m0.live_bytes
      assert m1.alloc_seq == m0.alloc_seq
      assert_raise ArgumentError, ~r/deallocated/, fn -> Nx.to_binary(x_g) end
      assert_all_close(out, Ops.rope_half_split_a(x_h, c_h, s_h), 5.0e-3)
      Enum.each([c_g, s_g, out], &Nx.backend_deallocate/1)
    end
  end

  describe "fused Split-SwiGLU and Split-GeGLU on CPU and GPU" do
    test "matches BinaryBackend for SwiGLU, biased SwiGLU, GeGLU (erf & tanh), odd widths, dtypes, and dynamic seq" do
      for device <- [:cpu, :gpu] do
        for {dtype, tol} <- [f32: 1.0e-5, f16: 5.0e-3, bf16: 2.0e-2] do
          gu = ref_tensor({2, 16, 256}, dtype)

          f_swi =
            DarkFlameMaster.compile(&Ops.split_swiglu/1, [Nx.template({2, 16, 256}, dtype)],
              device: device
            )

          f_gerf =
            DarkFlameMaster.compile(&Ops.split_geglu_erf/1, [Nx.template({2, 16, 256}, dtype)],
              device: device
            )

          f_gtanh =
            DarkFlameMaster.compile(&Ops.split_geglu_tanh/1, [Nx.template({2, 16, 256}, dtype)],
              device: device
            )

          assert_all_close(f_swi.(gu), Ops.split_swiglu(gu), tol)
          assert_all_close(f_gerf.(gu), Ops.split_geglu_erf(gu), tol)
          assert_all_close(f_gtanh.(gu), Ops.split_geglu_tanh(gu), tol)
        end

        # Biased split-SwiGLU + non-multiple-of-4 half (14 -> half=7) + dynamic seq
        gu_b = ref_tensor({2, 10, 64}, :f32)
        bg = ref_tensor({32}, :f32, 0.1)
        bu = ref_tensor({32}, :f32, -0.2)

        f_bias =
          DarkFlameMaster.compile(
            &Ops.split_swiglu_biased/3,
            [
              DarkFlameMaster.dyn({2, :seq, 64}, :f32),
              Nx.template({32}, :f32),
              Nx.template({32}, :f32)
            ],
            device: device
          )

        assert_all_close(
          f_bias.(gu_b, bg, bu),
          Ops.split_swiglu_biased(gu_b, bg, bu),
          1.0e-5
        )

        gu_odd = ref_tensor({3, 14}, :f32)

        f_odd =
          DarkFlameMaster.compile(&Ops.split_swiglu/1, [Nx.template({3, 14}, :f32)],
            device: device
          )

        assert_all_close(f_odd.(gu_odd), Ops.split_swiglu(gu_odd), 1.0e-5)

        # Split-ReGLU (exercises _dfm_fmax helper emission inside :split_elem)
        gu_re = ref_tensor({2, 8, 64}, :f32)

        f_reglu =
          DarkFlameMaster.compile(&Ops.split_reglu/1, [Nx.template({2, 8, 64}, :f32)],
            device: device
          )

        assert_all_close(f_reglu.(gu_re), Ops.split_reglu(gu_re), 1.0e-5)

        # Complex :split_elem (exercises dev_arg/2 pointer lowering on GPU and complex ops)
        re = ref_tensor({2, 8, 64}, :f32)
        im = ref_tensor({2, 8, 64}, :f32, 0.3)
        ab_c = Nx.complex(re, im)

        f_cmul =
          DarkFlameMaster.compile(&Ops.split_complex_mul/1, [Nx.template({2, 8, 64}, :c64)],
            device: device
          )

        out_c = to_host(f_cmul.(ab_c))
        ref_c = Ops.split_complex_mul(ab_c)
        assert_all_close(Nx.real(out_c), Nx.real(ref_c), 1.0e-4)
        assert_all_close(Nx.imag(out_c), Nx.imag(ref_c), 1.0e-4)
      end
    end
  end

  describe "Nx.Defn.grad backward parity for all fused ops" do
    test "gradients match BinaryBackend on both CPU and GPU" do
      for device <- [:cpu, :gpu] do
        # LayerNorm grad
        x = ref_tensor({2, 4, 32}, :f32)
        g = ref_tensor({32}, :f32, 1.0)
        b = ref_tensor({32}, :f32)

        f_gln =
          DarkFlameMaster.compile(
            &Ops.grad_layer_norm/3,
            [Nx.template({2, 4, 32}, :f32), Nx.template({32}, :f32), Nx.template({32}, :f32)],
            device: device
          )

        {gx, gg, gb} = f_gln.(x, g, b)
        {rx, rg, rb} = Ops.grad_layer_norm(x, g, b)
        assert_all_close(gx, rx, 1.0e-3)
        assert_all_close(gg, rg, 1.0e-3)
        assert_all_close(gb, rb, 1.0e-3)

        # Soft CE grad
        logits = ref_tensor({4, 64}, :f32)
        raw_t = ref_tensor({4, 64}, :f32, 1.2) |> Nx.max(0.0)
        targets = Nx.divide(raw_t, Nx.sum(raw_t, axes: [-1], keep_axes: true))

        f_gces =
          DarkFlameMaster.compile(
            &Ops.grad_ce_soft/2,
            [Nx.template({4, 64}, :f32), Nx.template({4, 64}, :f32)],
            device: device
          )

        assert_all_close(f_gces.(logits, targets), Ops.grad_ce_soft(logits, targets), 1.0e-4)

        # Index CE grad
        idx = Nx.tensor([0, 17, 33, 63], type: :s32)

        f_gcei =
          DarkFlameMaster.compile(
            &Ops.grad_ce_idx/2,
            [Nx.template({4, 64}, :f32), Nx.template({4}, :s32)],
            device: device
          )

        assert_all_close(f_gcei.(logits, idx), Ops.grad_ce_idx(logits, idx), 1.0e-4)

        # RoPE grad
        xr = ref_tensor({1, 2, 8, 16}, :f32)
        cr = ref_tensor({1, 1, 8, 8}, :f32)
        sr = ref_tensor({1, 1, 8, 8}, :f32, 0.1)

        f_grope =
          DarkFlameMaster.compile(
            &Ops.grad_rope_a/3,
            [
              Nx.template({1, 2, 8, 16}, :f32),
              Nx.template({1, 1, 8, 8}, :f32),
              Nx.template({1, 1, 8, 8}, :f32)
            ],
            device: device
          )

        assert_all_close(f_grope.(xr, cr, sr), Ops.grad_rope_a(xr, cr, sr), 1.0e-4)

        # Split-SwiGLU grad
        gu = ref_tensor({2, 8, 64}, :f32)

        f_gswi =
          DarkFlameMaster.compile(&Ops.grad_split_swiglu/1, [Nx.template({2, 8, 64}, :f32)],
            device: device
          )

        assert_all_close(f_gswi.(gu), Ops.grad_split_swiglu(gu), 1.0e-4)
      end
    end
  end
end
