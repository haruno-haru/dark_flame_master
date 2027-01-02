defmodule DarkFlameMaster.Metal4NarrowGemmSplitKTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.{Backend, Dynamic, Metal4Plan, QuantizedWeight}
  alias DarkFlameMaster.Metal4Plan.Inspect, as: PlanInspect

  import DarkFlameMaster.Metal4Plan.ABI

  defp metal4_available? do
    Map.get(Metal4Plan.bridge_info(), :enabled, false) == true
  end

  defp encode_plan(fun, args, core_count) do
    {graph, _} = Dynamic.build_graph(fun, args, device: :gpu)

    {:ok, plan} =
      Metal4Plan.compile(graph,
        staged_w4_ok: true,
        prefill_nax_ok: true,
        gpu_core_count: core_count
      )

    {:ok, bin, scr} = Metal4Plan.encode(plan, {})
    {:ok, parsed} = PlanInspect.inspect_plan(bin)
    {parsed, scr}
  end

  defp make_tensor(shape, type, seed, scale \\ 0.1) do
    norm_type = Nx.Type.normalize!(type)
    n = Tuple.product(shape)
    tile_n = min(n, 2048)

    # Deterministic small-magnitude values so K=2048..8192 reductions stay finite in f16/bf16
    vals =
      for i <- 0..(tile_n - 1) do
        h = rem(i * 1103 + seed * 97 + 13, 199) - 99
        h / 100.0 * scale
      end

    tile = Nx.tensor(vals, type: norm_type, backend: Nx.BinaryBackend)
    reps = div(n + tile_n - 1, tile_n)
    bin = tile |> Nx.to_binary() |> :binary.copy(reps)
    eb = div(elem(norm_type, 1), 8)

    bin
    |> :binary.part(0, n * eb)
    |> Nx.from_binary(norm_type)
    |> Nx.reshape(shape)
  end

  defp to_gpu(t), do: Nx.backend_transfer(t, {Backend, device: :gpu})
  defp to_cpu(t), do: Nx.backend_transfer(t, Nx.BinaryBackend)

  defp cpu_ref_dot(a, b, trans_b?, out_type, res \\ nil) do
    b_axis = if trans_b?, do: [1], else: [0]

    acc =
      DarkFlameMaster.jit(
        fn x, y -> Nx.dot(Nx.as_type(x, :f32), [1], Nx.as_type(y, :f32), b_axis) end,
        device: :cpu
      ).(a, b)
      |> Nx.backend_transfer(Nx.BinaryBackend)

    acc = if res, do: Nx.add(acc, Nx.as_type(res, :f32)), else: acc
    Nx.as_type(acc, out_type)
  end

  defp max_abs_diff(actual, expected) do
    a = actual |> to_cpu() |> Nx.as_type(:f32)
    e = expected |> to_cpu() |> Nx.as_type(:f32)
    Nx.reduce_max(Nx.abs(Nx.subtract(a, e))) |> Nx.to_number()
  end

  describe "Split-K narrow-N plan encoding and gpu_core_count policy" do
    test "triggers Split-K for narrow-N large-K dense/mixed GEMM and scales with gpu_core_count" do
      # Dense bf16 NT/NN [64, 8192] x [68, 8192] -> 330/331 + 189
      {p_nt, scr_nt} =
        encode_plan(
          fn a, b -> Nx.dot(a, [1], b, [1]) end,
          [Nx.template({64, 8192}, :bf16), Nx.template({68, 8192}, :bf16)],
          12
        )

      assert Enum.map(p_nt.commands, & &1.kernel_id) == [
               k_gemm_nt_bf16_part(),
               k_splitk_reduce_bf16()
             ]

      assert hd(p_nt.commands).grid == {2, 1, 16}
      assert scr_nt >= 16 * 64 * 68 * 4

      {p_nn, _} =
        encode_plan(
          fn a, b -> Nx.dot(a, [1], b, [0]) end,
          [Nx.template({128, 8192}, :f16), Nx.template({8192, 68}, :f16)],
          12
        )

      assert Enum.map(p_nn.commands, & &1.kernel_id) == [
               k_gemm_nn_f16_part(),
               k_splitk_reduce_f16()
             ]

      assert hd(p_nn.commands).grid == {2, 2, 12}

      # Mixed bf16 x bf16 -> f32 and f32 x bf16 -> f32 emit 330/336 + 334
      {p_mix_h, _} =
        encode_plan(
          fn a, b -> Nx.dot(Nx.as_type(a, :f32), [1], Nx.as_type(b, :f32), [1]) end,
          [Nx.template({512, 8192}, :bf16), Nx.template({68, 8192}, :bf16)],
          12
        )

      assert Enum.map(p_mix_h.commands, & &1.kernel_id) == [
               k_gemm_nt_bf16_part(),
               k_splitk_reduce_f32()
             ]

      assert hd(p_mix_h.commands).grid == {2, 8, 3}

      {p_mix_f, _} =
        encode_plan(
          fn a, b -> Nx.dot(a, [1], Nx.as_type(b, :f32), [1]) end,
          [Nx.template({64, 8192}, :f32), Nx.template({68, 8192}, :bf16)],
          12
        )

      assert Enum.map(p_mix_f.commands, & &1.kernel_id) == [
               k_gemm_f32a_nt_bf16_part(),
               k_splitk_reduce_f32()
             ]

      # gpu_core_count=40 scales M=512 to sk=10 and enables Split-K at M=2048 (sk=3),
      # whereas gpu_core_count=12 keeps M=2048 at sk=1 (single dispatch).
      {p_40_512, _} =
        encode_plan(
          fn a, b -> Nx.dot(a, [1], b, [1]) end,
          [Nx.template({512, 8192}, :bf16), Nx.template({68, 8192}, :bf16)],
          40
        )

      assert hd(p_40_512.commands).grid == {2, 8, 10}

      {p_40_2048, _} =
        encode_plan(
          fn a, b -> Nx.dot(a, [1], b, [1]) end,
          [Nx.template({2048, 8192}, :bf16), Nx.template({68, 8192}, :bf16)],
          40
        )

      assert Enum.map(p_40_2048.commands, & &1.kernel_id) == [
               k_gemm_nt_bf16_part(),
               k_splitk_reduce_bf16()
             ]

      assert hd(p_40_2048.commands).grid == {2, 32, 3}

      {p_12_2048, _} =
        encode_plan(
          fn a, b -> Nx.dot(a, [1], b, [1]) end,
          [Nx.template({2048, 8192}, :bf16), Nx.template({68, 8192}, :bf16)],
          12
        )

      assert Enum.map(p_12_2048.commands, & &1.kernel_id) == [k_gemm_nt_bf16()]
    end

    test "does not trigger Split-K on wide-N or short-K up_proj, and scales W4 QMM Split-K by gpu_core_count" do
      # Short-K up_proj [512, 64] x [8192, 64] -> single dense GEMM (wide 64x128)
      {p_up, _} =
        encode_plan(
          fn a, b -> Nx.dot(a, [1], b, [1]) end,
          [Nx.template({512, 64}, :bf16), Nx.template({8192, 64}, :bf16)],
          12
        )

      assert Enum.map(p_up.commands, & &1.kernel_id) == [k_gemm_nt_bf16_64x128()]

      # Wide-N [64, 4096] x [512, 4096] -> single dense GEMM (n > 256)
      {p_wide, _} =
        encode_plan(
          fn a, b -> Nx.dot(a, [1], b, [1]) end,
          [Nx.template({64, 4096}, :bf16), Nx.template({512, 4096}, :bf16)],
          12
        )

      assert Enum.map(p_wide.commands, & &1.kernel_id) == [k_gemm_nt_bf16()]

      # W4 QMM down_proj [512, 8192] x W4([68, 8192]) scales sk with gpu_core_count
      qw = %QuantizedWeight{
        packed: Nx.template({68, 1024}, :u32),
        scales: Nx.template({68, 128}, :bf16),
        biases: Nx.template({68, 128}, :bf16),
        shape: {68, 8192},
        bits: 4,
        group_size: 64,
        mode: :affine,
        type: {:bf, 16}
      }

      {q12, _} =
        encode_plan(
          fn x, w -> DarkFlameMaster.Quantization.matmul(x, w) end,
          [Nx.template({512, 8192}, :bf16), qw],
          12
        )

      {q40, _} =
        encode_plan(
          fn x, w -> DarkFlameMaster.Quantization.matmul(x, w) end,
          [Nx.template({512, 8192}, :bf16), qw],
          40
        )

      assert Enum.map(q12.commands, & &1.kernel_id) == [
               k_qmm_w4_nax_staged64_part_bf16(),
               k_splitk_reduce_bf16()
             ]

      assert hd(q12.commands).grid == {2, 8, 3}
      assert hd(q40.commands).grid == {2, 8, 10}
    end
  end

  describe "real-silicon Metal 4 Split-K & narrow-N numerical parity" do
    @tag :gpu
    test "dense bf16/f16 NT & NN Split-K matches CPU reference across unaligned M, N, K and residuals" do
      if metal4_available?() do
        cases = [
          {:bf16, true, 64, 68, 8192, 0.08},
          {:bf16, false, 65, 68, 2050, 0.08},
          {:bf16, true, 17, 1, 2111, 0.08},
          {:f16, true, 64, 68, 4097, 0.04},
          {:f16, false, 129, 33, 2049, 0.04}
        ]

        for {type, trans_b?, m, n, k, tol} <- cases do
          a = make_tensor({m, k}, type, m + 1)
          b = make_tensor(if(trans_b?, do: {n, k}, else: {k, n}), type, n + 7)
          res = make_tensor({m, n}, type, k + 3, 0.25)

          dot_fn =
            DarkFlameMaster.jit(
              fn x, y -> Nx.dot(x, [1], y, if(trans_b?, do: [1], else: [0])) end,
              device: :gpu
            )

          res_fn =
            DarkFlameMaster.jit(
              fn x, y, r -> Nx.add(Nx.dot(x, [1], y, if(trans_b?, do: [1], else: [0])), r) end,
              device: :gpu
            )

          ag = to_gpu(a)
          bg = to_gpu(b)
          rg = to_gpu(res)

          out = dot_fn.(ag, bg)
          ref = cpu_ref_dot(a, b, trans_b?, type)
          diff = max_abs_diff(out, ref)

          assert diff <= tol,
                 "dense #{type} trans_b=#{trans_b?} {#{m},#{n},#{k}} diff=#{diff} > #{tol}"

          out_r = res_fn.(ag, bg, rg)
          ref_r = cpu_ref_dot(a, b, trans_b?, type, res)
          diff_r = max_abs_diff(out_r, ref_r)

          assert diff_r <= tol,
                 "dense+res #{type} trans_b=#{trans_b?} {#{m},#{n},#{k}} diff=#{diff_r} > #{tol}"

          # Donated in-place residual path
          out_don = res_fn.(ag, bg, Nx.donatable(to_gpu(res)))
          diff_don = max_abs_diff(out_don, ref_r)

          assert diff_don <= tol,
                 "dense+donated_res #{type} trans_b=#{trans_b?} {#{m},#{n},#{k}} diff=#{diff_don} > #{tol}"
        end
      end
    end

    @tag :gpu
    test "mixed bf16/f16/f32 NT & NN Split-K + non-Split-K narrow-N matches CPU reference" do
      if metal4_available?() do
        # Both half-A (bf16/f16 x bf16/f16 -> f32) and float-A (f32 x bf16/f16 -> f32),
        # including unaligned K (2050, 4097), narrow-N M=2048 non-Split-K, and donated residual.
        cases = [
          {:bf16, :bf16, true, 64, 68, 8192, 0.08},
          {:bf16, :bf16, false, 65, 68, 2050, 0.08},
          {:f16, :f16, true, 128, 68, 4097, 0.04},
          {:f16, :f16, false, 33, 65, 2049, 0.04},
          {:f32, :bf16, true, 64, 68, 4097, 0.04},
          {:f32, :bf16, false, 65, 68, 2050, 0.04},
          {:f32, :f16, true, 33, 68, 2049, 0.04},
          {:f32, :f16, false, 64, 33, 2050, 0.04}
        ]

        for {a_type, b_type, trans_b?, m, n, k, tol} <- cases do
          a = make_tensor({m, k}, a_type, m + 11)
          b = make_tensor(if(trans_b?, do: {n, k}, else: {k, n}), b_type, n + 19)
          res = make_tensor({m, n}, :f32, k + 5, 0.25)

          dot_fn =
            DarkFlameMaster.jit(
              fn x, y ->
                Nx.dot(
                  Nx.as_type(x, :f32),
                  [1],
                  Nx.as_type(y, :f32),
                  if(trans_b?, do: [1], else: [0])
                )
              end,
              device: :gpu
            )

          res_fn =
            DarkFlameMaster.jit(
              fn x, y, r ->
                Nx.add(
                  Nx.dot(
                    Nx.as_type(x, :f32),
                    [1],
                    Nx.as_type(y, :f32),
                    if(trans_b?, do: [1], else: [0])
                  ),
                  r
                )
              end,
              device: :gpu
            )

          ag = to_gpu(a)
          bg = to_gpu(b)
          rg = to_gpu(res)

          out = dot_fn.(ag, bg)
          ref = cpu_ref_dot(a, b, trans_b?, :f32)
          diff = max_abs_diff(out, ref)

          assert diff <= tol,
                 "mixed #{a_type}x#{b_type} trans_b=#{trans_b?} {#{m},#{n},#{k}} diff=#{diff} > #{tol}"

          out_r = res_fn.(ag, bg, rg)
          ref_r = cpu_ref_dot(a, b, trans_b?, :f32, res)
          assert max_abs_diff(out_r, ref_r) <= tol

          out_don = res_fn.(ag, bg, Nx.donatable(to_gpu(res)))
          assert max_abs_diff(out_don, ref_r) <= tol
        end

        # Verify large-M narrow-N non-Split-K path (M=512, K=512 -> exercises dfm_gemm_tile_coord + vectorized store)
        a_big = make_tensor({512, 512}, :bf16, 101)
        b_big = make_tensor({68, 512}, :bf16, 107)
        a_f32 = make_tensor({512, 512}, :f32, 113)

        dense_fn = DarkFlameMaster.jit(fn x, y -> Nx.dot(x, [1], y, [1]) end, device: :gpu)

        mix_fn =
          DarkFlameMaster.jit(
            fn x, y -> Nx.dot(Nx.as_type(x, :f32), [1], Nx.as_type(y, :f32), [1]) end,
            device: :gpu
          )

        assert max_abs_diff(
                 dense_fn.(to_gpu(a_big), to_gpu(b_big)),
                 cpu_ref_dot(a_big, b_big, true, :bf16)
               ) <=
                 0.05

        assert max_abs_diff(
                 mix_fn.(to_gpu(a_big), to_gpu(b_big)),
                 cpu_ref_dot(a_big, b_big, true, :f32)
               ) <=
                 0.05

        assert max_abs_diff(
                 mix_fn.(to_gpu(a_f32), to_gpu(b_big)),
                 cpu_ref_dot(a_f32, b_big, true, :f32)
               ) <=
                 0.05
      end
    end
  end
end
