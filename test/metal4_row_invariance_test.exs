defmodule DarkFlameMaster.Metal4RowInvarianceTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.{Backend, GPU, Metal4Plan, Quantization}

  defp metal4_enabled? do
    _ = GPU.context()
    info = GPU.metal4_bridge_info()

    if System.get_env("DFM_REQUIRE_METAL4") == "1" do
      assert info.compiled == true and info.available == true and info.enabled == true
      assert info.context_ready == true
      true
    else
      Metal4Plan.bridge_enabled?() and Map.get(info, :context_ready, false) == true
    end
  end

  defp to_gpu(t), do: Nx.backend_transfer(t, {Backend, device: :gpu})

  defp to_bin(t), do: t |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()

  defp transfer_qw(qw) do
    %{
      qw
      | packed: to_gpu(qw.packed),
        scales: to_gpu(qw.scales),
        biases: if(qw.biases, do: to_gpu(qw.biases), else: nil)
    }
  end

  defp det_tensor(shape, type, seed, scale) do
    n = Tuple.product(shape)

    vals =
      for i <- 0..(n - 1) do
        v = :erlang.phash2({seed, i}, 2003) - 1001
        v / 1001.0 * scale
      end

    Nx.tensor(vals, type: :f32, backend: Nx.BinaryBackend)
    |> Nx.reshape(shape)
    |> Nx.as_type(type)
  end

  defp compile_m4(fun, templates) do
    DarkFlameMaster.compile(fun, templates, device: :gpu, metal4_native: true)
  end

  defp assert_rows_bit_exact!(batched_y, ref_rows, m, n, label) do
    for i <- 0..(m - 1) do
      got = Nx.slice(batched_y, [i, 0], [1, n]) |> to_bin()
      ref = Enum.at(ref_rows, i)

      assert got == ref,
             "#{inspect(label)} row #{i} drifted at M=#{m} (expected 0-ULP bitwise invariance)"
    end
  end

  describe "Quantized matmul 0-ULP row invariance across M=1 and M=2..8" do
    @tag :gpu
    test "maintains exact 0-ULP bitwise row invariance across M=1..8 for GEMV regimes and M=3..8 for W4g64 NAX" do
      if metal4_enabled?() do
        fb0 = Map.get(Metal4Plan.bridge_info(), :fallback_count, 0)

        # Full M=1 == M=2..8 bitwise invariance across quantized GEMV paths
        gemv_cases = [
          {:w4_g32_affine_bf16, 4, 32, :affine, :bf16, 128, 64, 2..8},
          {:w4_g128_affine_bf16, 4, 128, :affine, :bf16, 256, 64, 2..8},
          {:w4_g64_affine_f32, 4, 64, :affine, :f32, 128, 64, 2..8},
          {:w8_g64_affine_bf16, 8, 64, :affine, :bf16, 256, 128, 2..8},
          {:w8_g64_sym_f16, 8, 64, :symmetric, :f16, 256, 128, 2..8},
          {:w3_g64_affine_f32, 3, 64, :affine, :f32, 128, 64, 2..8},
          {:w6_g64_affine_f32, 6, 64, :affine, :f32, 128, 64, 2..8},
          {:w3_g64_affine_bf16_m1_4, 3, 64, :affine, :bf16, 128, 64, 2..4},
          {:w6_g64_affine_bf16_m1_4, 6, 64, :affine, :bf16, 128, 64, 2..4},
          {:w4_g64_affine_bf16_m1_2, 4, 64, :affine, :bf16, 256, 128, 2..2},
          {:w4_g64_sym_bf16_m1_2, 4, 64, :symmetric, :bf16, 256, 64, 2..2}
        ]

        for {label, bits, gs, mode, ty, k, n, ms} <- gemv_cases do
          w = det_tensor({n, k}, ty, 100 + bits * 17 + gs, 0.25)
          qw = Quantization.quantize(w, bits: bits, group_size: gs, mode: mode) |> transfer_qw()
          x8 = det_tensor({8, k}, ty, 200 + bits * 17 + gs, 0.5)

          f1 = compile_m4(&Quantization.matmul/2, [Nx.template({1, k}, ty), Nx.to_template(qw)])
          ref_rows = for i <- 0..7, do: f1.(to_gpu(Nx.slice(x8, [i, 0], [1, k])), qw) |> to_bin()

          for m <- ms do
            fm = compile_m4(&Quantization.matmul/2, [Nx.template({m, k}, ty), Nx.to_template(qw)])
            ym = fm.(to_gpu(Nx.slice(x8, [0, 0], [m, k])), qw)
            assert_rows_bit_exact!(ym, ref_rows, m, n, label)
          end
        end

        # W4g64 bf16/f16 NAX batched verify regime: exact 0-ULP invariance across M=3..8
        for {ty, mode} <- [{:bf16, :affine}, {:bf16, :symmetric}, {:f16, :affine}] do
          {k, n} = {256, 128}
          w = det_tensor({n, k}, ty, 333, 0.25)
          qw = Quantization.quantize(w, bits: 4, group_size: 64, mode: mode) |> transfer_qw()
          x8 = det_tensor({8, k}, ty, 444, 0.5)

          f3 = compile_m4(&Quantization.matmul/2, [Nx.template({3, k}, ty), Nx.to_template(qw)])
          y3 = f3.(to_gpu(Nx.slice(x8, [0, 0], [3, k])), qw)
          ref3 = for i <- 0..2, do: Nx.slice(y3, [i, 0], [1, n]) |> to_bin()

          for m <- [4, 5, 6, 7, 8] do
            fm = compile_m4(&Quantization.matmul/2, [Nx.template({m, k}, ty), Nx.to_template(qw)])
            ym = fm.(to_gpu(Nx.slice(x8, [0, 0], [m, k])), qw)
            assert_rows_bit_exact!(ym, ref3, 3, n, {:w4g64_nax, ty, mode})
          end
        end

        assert Map.get(Metal4Plan.bridge_info(), :fallback_count, 0) == fb0
      end
    end
  end

  describe "MoE gather_matmul and combine 0-ULP row invariance across M=1 and M=2..8" do
    @tag :gpu
    test "routed MoE pipeline and fused combine_shared are 0-ULP bit-exact across M=1..8" do
      if metal4_enabled?() do
        fb0 = Map.get(Metal4Plan.bridge_info(), :fallback_count, 0)
        {e, k_top, k, n} = {16, 4, 256, 128}

        rw = det_tensor({e, k}, :bf16, 501, 0.2) |> to_gpu()

        gq =
          Quantization.quantize(det_tensor({e, n, k}, :bf16, 502, 0.2),
            bits: 4,
            group_size: 64,
            mode: :affine
          )
          |> transfer_qw()

        uq =
          Quantization.quantize(det_tensor({e, n, k}, :bf16, 503, 0.2),
            bits: 4,
            group_size: 64,
            mode: :affine
          )
          |> transfer_qw()

        dq =
          Quantization.quantize(det_tensor({e, k, n}, :bf16, 504, 0.2),
            bits: 4,
            group_size: 64,
            mode: :affine
          )
          |> transfer_qw()

        moe_routed_fn = fn x, r_w, g_q, u_q, d_q, res ->
          logits = Nx.dot(Nx.as_type(x, :f32), [1], Nx.as_type(r_w, :f32), [1])
          {vals, idx} = Nx.top_k(logits, k: k_top)
          vm = Nx.reduce_max(vals, axes: [-1], keep_axes: true)
          ve = Nx.exp(Nx.subtract(vals, vm))
          wts = Nx.divide(ve, Nx.sum(ve, axes: [-1], keep_axes: true))
          g = Quantization.gather_matmul(x, g_q, idx)
          u = Quantization.gather_matmul(x, u_q, idx)
          d = Quantization.gather_matmul(Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u), d_q, idx)
          comb = Nx.sum(Nx.multiply(Nx.as_type(d, :f32), Nx.new_axis(wts, -1)), axes: [1])
          Nx.as_type(Nx.add(comb, Nx.as_type(res, :f32)), :bf16)
        end

        x8 = det_tensor({8, k}, :bf16, 505, 0.5)
        res8 = det_tensor({8, k}, :bf16, 506, 0.25)

        base_tmpls = [
          Nx.to_template(rw),
          Nx.to_template(gq),
          Nx.to_template(uq),
          Nx.to_template(dq)
        ]

        f1 =
          compile_m4(
            moe_routed_fn,
            [Nx.template({1, k}, :bf16)] ++ base_tmpls ++ [Nx.template({1, k}, :bf16)]
          )

        ref_rows =
          for i <- 0..7 do
            f1.(
              to_gpu(Nx.slice(x8, [i, 0], [1, k])),
              rw,
              gq,
              uq,
              dq,
              to_gpu(Nx.slice(res8, [i, 0], [1, k]))
            )
            |> to_bin()
          end

        for m <- 2..8 do
          fm =
            compile_m4(
              moe_routed_fn,
              [Nx.template({m, k}, :bf16)] ++ base_tmpls ++ [Nx.template({m, k}, :bf16)]
            )

          ym =
            fm.(
              to_gpu(Nx.slice(x8, [0, 0], [m, k])),
              rw,
              gq,
              uq,
              dq,
              to_gpu(Nx.slice(res8, [0, 0], [m, k]))
            )

          assert_rows_bit_exact!(ym, ref_rows, m, k, :moe_routed_combine)
        end

        # Fused gather_qmm_combine_shared across W4g64 and W3g64 (M=1 == M=2..8)
        for bits <- [4, 3] do
          {e_s, kt_s, k_s, n_s} = {8, 2, 128, 64}

          dq_s =
            Quantization.quantize(det_tensor({e_s, k_s, n_s}, :bf16, 600 + bits, 0.2),
              bits: bits,
              group_size: 64,
              mode: :affine
            )
            |> transfer_qw()

          sd_s =
            Quantization.quantize(det_tensor({k_s, n_s}, :bf16, 610 + bits, 0.2),
              bits: bits,
              group_size: 64,
              mode: :affine
            )
            |> transfer_qw()

          idx8 =
            Nx.tensor([[0, 3], [1, 4], [2, 5], [3, 6], [4, 7], [5, 0], [6, 1], [7, 2]],
              type: :s32
            )

          wts8 =
            Nx.tensor(
              [
                [0.6, 0.4],
                [0.5, 0.5],
                [0.75, 0.25],
                [0.3, 0.7],
                [0.55, 0.45],
                [0.8, 0.2],
                [0.1, 0.9],
                [0.65, 0.35]
              ],
              type: :f32
            )

          mid8 = det_tensor({8, kt_s, n_s}, :bf16, 620 + bits, 0.5)
          shx8 = det_tensor({8, n_s}, :bf16, 630 + bits, 0.5)

          comb_shared_fn = fn mid, sh_x, idx, wts, d_q, s_d ->
            d = Quantization.gather_matmul(mid, d_q, idx)
            comb = Nx.sum(Nx.multiply(Nx.as_type(d, :f32), Nx.new_axis(wts, -1)), axes: [1])
            sh = Quantization.matmul(sh_x, s_d)
            Nx.as_type(Nx.add(comb, Nx.as_type(sh, :f32)), :bf16)
          end

          f1_s =
            compile_m4(comb_shared_fn, [
              Nx.template({1, kt_s, n_s}, :bf16),
              Nx.template({1, n_s}, :bf16),
              Nx.template({1, kt_s}, :s32),
              Nx.template({1, kt_s}, :f32),
              Nx.to_template(dq_s),
              Nx.to_template(sd_s)
            ])

          ref_s =
            for i <- 0..7 do
              f1_s.(
                to_gpu(Nx.slice(mid8, [i, 0, 0], [1, kt_s, n_s])),
                to_gpu(Nx.slice(shx8, [i, 0], [1, n_s])),
                to_gpu(Nx.slice(idx8, [i, 0], [1, kt_s])),
                to_gpu(Nx.slice(wts8, [i, 0], [1, kt_s])),
                dq_s,
                sd_s
              )
              |> to_bin()
            end

          for m <- 2..8 do
            fm_s =
              compile_m4(comb_shared_fn, [
                Nx.template({m, kt_s, n_s}, :bf16),
                Nx.template({m, n_s}, :bf16),
                Nx.template({m, kt_s}, :s32),
                Nx.template({m, kt_s}, :f32),
                Nx.to_template(dq_s),
                Nx.to_template(sd_s)
              ])

            ym_s =
              fm_s.(
                to_gpu(Nx.slice(mid8, [0, 0, 0], [m, kt_s, n_s])),
                to_gpu(Nx.slice(shx8, [0, 0], [m, n_s])),
                to_gpu(Nx.slice(idx8, [0, 0], [m, kt_s])),
                to_gpu(Nx.slice(wts8, [0, 0], [m, kt_s])),
                dq_s,
                sd_s
              )

            assert_rows_bit_exact!(ym_s, ref_s, m, k_s, {:combine_shared, bits})
          end
        end

        assert Map.get(Metal4Plan.bridge_info(), :fallback_count, 0) == fb0
      end
    end
  end

  describe "Adversarial bf16 midpoint and tie-breaking invariance across M=1 and M=2..8" do
    @tag :gpu
    test "exact bf16 RNE midpoints in weighted combine and quantized matmul are 0-ULP invariant across M=1..8" do
      if metal4_enabled?() do
        fb0 = Map.get(Metal4Plan.bridge_info(), :fallback_count, 0)

        # 1. Weighted combine with exact bf16 RNE midpoints:
        #    1.0 + 2^-8 = 1.00390625 -> rounds to even 1.0 (0x3F80)
        #    1.0078125 + 2^-8 = 1.01171875 -> rounds to even 1.015625 (0x3F82)
        {m_max, k_c, d_c} = {8, 4, 64}

        col_patterns =
          for j <- 0..(d_c - 1) do
            case rem(j, 4) do
              0 -> {[0.5, 0.25, 0.25, 0.00390625], 1.0}
              1 -> {[0.5, 0.25, 0.2578125, 0.00390625], 1.015625}
              2 -> {[1.0, -0.5, 0.5, 0.00390625], 1.0}
              3 -> {[-0.5, -0.25, -0.25, -0.00390625], -1.0}
            end
          end

        d_adv =
          for r <- 0..(m_max - 1) do
            for e_i <- 0..(k_c - 1) do
              for j <- 0..(d_c - 1) do
                {vals, _exp} = Enum.at(col_patterns, j)
                v = Enum.at(vals, e_i)
                if rem(r, 2) == 0, do: v, else: -v
              end
            end
          end
          |> Nx.tensor(type: :bf16, backend: Nx.BinaryBackend)

        expected_even =
          col_patterns
          |> Enum.map(&elem(&1, 1))
          |> Nx.tensor(type: :bf16, backend: Nx.BinaryBackend)
          |> Nx.reshape({1, d_c})
          |> to_bin()

        w_adv = Nx.broadcast(Nx.tensor(1.0, type: :f32, backend: Nx.BinaryBackend), {m_max, k_c})

        wc_fn = fn x, w ->
          Nx.sum(Nx.multiply(Nx.as_type(x, :f32), Nx.new_axis(w, -1)), axes: [1])
          |> Nx.as_type(:bf16)
        end

        fwc1 = compile_m4(wc_fn, [Nx.template({1, k_c, d_c}, :bf16), Nx.template({1, k_c}, :f32)])

        wc_ref =
          for i <- 0..(m_max - 1) do
            out =
              fwc1.(
                to_gpu(Nx.slice(d_adv, [i, 0, 0], [1, k_c, d_c])),
                to_gpu(Nx.slice(w_adv, [i, 0], [1, k_c]))
              )

            bin = to_bin(out)
            if rem(i, 2) == 0, do: assert(bin == expected_even)
            bin
          end

        for m <- 2..m_max do
          fwcm =
            compile_m4(wc_fn, [Nx.template({m, k_c, d_c}, :bf16), Nx.template({m, k_c}, :f32)])

          ym =
            fwcm.(
              to_gpu(Nx.slice(d_adv, [0, 0, 0], [m, k_c, d_c])),
              to_gpu(Nx.slice(w_adv, [0, 0], [m, k_c]))
            )

          assert_rows_bit_exact!(ym, wc_ref, m, d_c, :wc_bf16_midpoint)
        end

        # 2. Quantized matmul (W4g32 & W8g64) hitting exact bf16 RNE midpoints (sum = 1.0 + 2^-8, 1.0078125 + 2^-8)
        {k_q, n_q} = {128, 32}

        x_mid_rows =
          for r <- 0..(m_max - 1) do
            for j <- 0..(k_q - 1) do
              base =
                cond do
                  j < 64 -> 0.015625
                  j == 64 -> if(rem(r, 2) == 0, do: 0.00390625, else: 0.01171875)
                  true -> 0.0
                end

              if rem(r, 3) == 0, do: -base, else: base
            end
          end
          |> Nx.tensor(type: :bf16, backend: Nx.BinaryBackend)

        # Exact integer-scaled weights (1.0 in every active lane) so dequantized W is exact
        w_ones =
          Nx.broadcast(Nx.tensor(1.0, type: :bf16, backend: Nx.BinaryBackend), {n_q, k_q})

        for {bits, gs} <- [{4, 32}, {8, 64}] do
          qw =
            Quantization.quantize(w_ones, bits: bits, group_size: gs, mode: :affine)
            |> transfer_qw()

          f1 =
            compile_m4(&Quantization.matmul/2, [Nx.template({1, k_q}, :bf16), Nx.to_template(qw)])

          ref =
            for i <- 0..(m_max - 1),
                do: f1.(to_gpu(Nx.slice(x_mid_rows, [i, 0], [1, k_q])), qw) |> to_bin()

          for m <- 2..m_max do
            fm =
              compile_m4(&Quantization.matmul/2, [
                Nx.template({m, k_q}, :bf16),
                Nx.to_template(qw)
              ])

            ym = fm.(to_gpu(Nx.slice(x_mid_rows, [0, 0], [m, k_q])), qw)
            assert_rows_bit_exact!(ym, ref, m, n_q, {:qmm_bf16_midpoint, bits, gs})
          end
        end

        assert Map.get(Metal4Plan.bridge_info(), :fallback_count, 0) == fb0
      end
    end

    @tag :gpu
    test "adversarial bf16 tie logits produce identical argmax and top_k indices across M=1..8" do
      if metal4_enabled?() do
        fb0 = Map.get(Metal4Plan.bridge_info(), :fallback_count, 0)
        {m_max, v} = {8, 256}

        # Every row has exact multi-way bf16 ties at distinct indices, including 1.0 and -0.0/+0.0
        tied_rows =
          for r <- 0..(m_max - 1) do
            a = rem(r * 17 + 3, v)
            b = rem(r * 17 + 91, v)
            c = rem(r * 17 + 199, v)

            for j <- 0..(v - 1) do
              cond do
                j in [a, b, c] -> 1.0078125
                j == rem(a + 1, v) -> 1.0
                true -> -0.5
              end
            end
          end
          |> Nx.tensor(type: :bf16, backend: Nx.BinaryBackend)

        for tie_break <- [:low, :high] do
          arg_fn = fn x -> Nx.argmax(x, axis: -1, tie_break: tie_break, type: :s64) end
          f1 = compile_m4(arg_fn, [Nx.template({1, v}, :bf16)])

          ref =
            for i <- 0..(m_max - 1) do
              f1.(to_gpu(Nx.slice(tied_rows, [i, 0], [1, v])))
              |> Nx.backend_copy(Nx.BinaryBackend)
              |> Nx.to_flat_list()
              |> hd()
            end

          for m <- 2..m_max do
            fm = compile_m4(arg_fn, [Nx.template({m, v}, :bf16)])

            got =
              fm.(to_gpu(Nx.slice(tied_rows, [0, 0], [m, v])))
              |> Nx.backend_copy(Nx.BinaryBackend)
              |> Nx.to_flat_list()

            assert got == Enum.take(ref, m)
          end
        end

        # Top-k tie-breaking across M=1..8
        tk_fn = fn x -> Nx.top_k(x, k: 4) end
        ftk1 = compile_m4(tk_fn, [Nx.template({1, v}, :bf16)])

        ref_tk =
          for i <- 0..(m_max - 1) do
            {vals, idx} = ftk1.(to_gpu(Nx.slice(tied_rows, [i, 0], [1, v])))
            {to_bin(vals), to_bin(idx)}
          end

        for m <- 2..m_max do
          ftkm = compile_m4(tk_fn, [Nx.template({m, v}, :bf16)])
          {vals_m, idx_m} = ftkm.(to_gpu(Nx.slice(tied_rows, [0, 0], [m, v])))

          for i <- 0..(m - 1) do
            {rv, ri} = Enum.at(ref_tk, i)
            assert to_bin(Nx.slice(vals_m, [i, 0], [1, 4])) == rv
            assert to_bin(Nx.slice(idx_m, [i, 0], [1, 4])) == ri
          end
        end

        assert Map.get(Metal4Plan.bridge_info(), :fallback_count, 0) == fb0
      end
    end
  end
end
