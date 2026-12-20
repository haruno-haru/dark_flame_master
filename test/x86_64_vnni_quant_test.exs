defmodule DarkFlameMaster.X86VnniQuantTest do
  use ExUnit.Case, async: false

  import Nx.Defn

  alias DarkFlameMaster.{Codegen, Quantization, Toolchain}

  defmodule Ops do
    import Nx.Defn

    defn qmm(x, qw) do
      Quantization.matmul(x, qw)
    end

    defn qmm_residual(x, qw, res) do
      Quantization.matmul(x, qw) + res
    end

    defn moe_gather(x, qw, rhs_idx) do
      Quantization.gather_matmul(x, qw, rhs_idx)
    end

    defn moe_gather_lhs(x, qw, rhs_idx, lhs_idx) do
      Quantization.gather_matmul(x, qw, rhs_idx, lhs_indices: lhs_idx)
    end
  end

  defp rand_tensor(seed, shape, type, scale \\ 0.5) do
    key = Nx.Random.key(seed)
    {t, _} = Nx.Random.normal(key, 0.0, scale, shape: shape, type: :f32)
    Nx.as_type(t, type)
  end

  defp assert_all_close_rel(actual, expected, atol, rtol) do
    a = actual |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    e = expected |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    assert Nx.shape(a) == Nx.shape(e)
    diff = Nx.subtract(a, e) |> Nx.abs()
    bound = Nx.max(Nx.tensor(atol, type: :f32), Nx.multiply(Nx.abs(e), rtol))
    worst_excess = Nx.subtract(diff, bound) |> Nx.reduce_max() |> Nx.to_number()

    assert worst_excess <= 0.0,
           "diff exceeded max(#{atol}, #{rtol} * |ref|) by #{worst_excess} " <>
             "(max_abs=#{Nx.reduce_max(diff) |> Nx.to_number()})"
  end

  defp assert_dtype_close(actual, expected, :f32),
    do: assert_all_close_rel(actual, expected, 1.5e-4, 1.0e-4)

  defp assert_dtype_close(actual, expected, :f16),
    do: assert_all_close_rel(actual, expected, 5.0e-3, 1.5e-3)

  defp assert_dtype_close(actual, expected, :bf16),
    do: assert_all_close_rel(actual, expected, 4.0e-2, 1.6e-2)

  defp x86_64_linux? do
    arch = :erlang.system_info(:system_architecture) |> List.to_string()
    :os.type() == {:unix, :linux} and String.starts_with?(arch, "x86_64")
  end

  defp fresh_temp_dir(prefix) do
    dir = Path.join(System.tmp_dir!(), "#{prefix}_#{:erlang.unique_integer([:positive])}")
    File.mkdir_p!(dir)
    on_exit(fn -> File.rm_rf(dir) end)
    dir
  end

  describe "CPU codegen structure and standalone AOT" do
    test "emits x86_64 VNNI/AVX2 Q16 intrinsics, widened FP32 prefill, MoE Q16, and preserves ARM64" do
      w = rand_tensor(10, {16, 64}, :bf16)
      qw = Quantization.quantize(w, bits: 4, group_size: 64, mode: :affine)
      x = Nx.template({8, 64}, :bf16)

      graph = DarkFlameMaster.to_graph(&Ops.qmm/2, [x, qw], device: :cpu)
      src = Codegen.generate(graph, device: :cpu)

      assert src =~ "_dfm_x86_vpdpbusd_512"
      assert src =~ "_dfm_x86_vpdpbusd_256"
      assert src =~ "_dfm_x86_pmaddubsw_256"
      assert src =~ "_dfm_x86_pmaddwd_256"
      assert src =~ "_dfm_x86_phaddd_128"
      assert src =~ "_dfm_x86_hsum4_i32_to_f32"
      assert src =~ "_dfm_x86_hsum4_i32_512_to_f32"
      assert src =~ "llvm.x86.avx512.vpdpbusd.512"
      assert src =~ "llvm.x86.avx512.vpdpbusd.256"
      assert src =~ "llvm.x86.avx2.pmadd.ub.sw"
      assert src =~ "llvm.x86.avx2.pmadd.wd"
      assert src =~ "llvm.x86.ssse3.phadd.d.128"
      assert src =~ "comptime F32_W = 16 if"

      # Preserve ARM64 dotprod/i8mm helpers intact
      assert src =~ "llvm.aarch64.neon.sdot.v4i32.v16i8"
      assert src =~ "llvm.aarch64.neon.smmla.v4i32.v16i8"

      # MoE gather_matmul wires x86_64 Q16 into _dfm_cpu_moe_q16_decode
      w3 = rand_tensor(11, {4, 16, 64}, :bf16)
      qw3 = Quantization.quantize(w3, bits: 4, group_size: 64, mode: :affine)
      rhs = Nx.template({2, 2}, :s32)

      moe_graph =
        DarkFlameMaster.to_graph(&Ops.moe_gather/3, [Nx.template({2, 64}, :bf16), qw3, rhs],
          device: :cpu
        )

      moe_src = Codegen.generate(moe_graph, device: :cpu)
      assert moe_src =~ "_moe_q16_x86_dec_cb"
    end

    test "quantized matmul and MoE CPU shared libraries stay standalone with zero Modular runtime deps" do
      dir = fresh_temp_dir("dfm_x86_q16_standalone")

      cases = [
        fn ->
          w = rand_tensor(20, {32, 128}, :bf16)
          qw = Quantization.quantize(w, bits: 4, group_size: 64, mode: :affine)

          g =
            DarkFlameMaster.to_graph(&Ops.qmm/2, [Nx.template({1, 128}, :bf16), qw], device: :cpu)

          Codegen.generate(g, device: :cpu)
        end,
        fn ->
          w = rand_tensor(21, {32, 128}, :f16)
          qw = Quantization.quantize(w, bits: 8, group_size: 64, mode: :symmetric)

          g =
            DarkFlameMaster.to_graph(&Ops.qmm/2, [Nx.template({8, 128}, :f16), qw], device: :cpu)

          Codegen.generate(g, device: :cpu)
        end,
        fn ->
          w3 = rand_tensor(22, {4, 32, 128}, :bf16)
          qw3 = Quantization.quantize(w3, bits: 4, group_size: 64, mode: :affine)

          g =
            DarkFlameMaster.to_graph(
              &Ops.moe_gather/3,
              [Nx.template({2, 128}, :bf16), qw3, Nx.template({2, 2}, :s32)],
              device: :cpu
            )

          Codegen.generate(g, device: :cpu)
        end
      ]

      for src_fn <- cases do
        {:ok, build} = Toolchain.compile_shared_lib(src_fn.(), device: :cpu, cache_dir: dir)
        assert build.standalone == true
        assert Toolchain.standalone_shared_lib?(build.path)
      end
    end
  end

  describe "native CPU quantized matmul and MoE parity across W4/W8 and group sizes" do
    test "matches Evaluator across all group sizes, modes, dtypes, M/N tails, heap decode, and M>64 blocking" do
      configs = [
        {4, 32, :affine, :f16, 1, 7, 64},
        {4, 32, :symmetric, :bf16, 5, 19, 96},
        {4, 64, :affine, :bf16, 1, 35, 128},
        {4, 64, :symmetric, :f16, 17, 23, 128},
        {4, 128, :affine, :f16, 2, 17, 256},
        {4, 128, :symmetric, :bf16, 69, 13, 256},
        {8, 32, :affine, :f16, 3, 11, 64},
        {8, 32, :symmetric, :bf16, 9, 19, 64},
        {8, 64, :affine, :bf16, 1, 37, 128},
        {8, 64, :symmetric, :f16, 13, 21, 128},
        {8, 128, :affine, :f16, 1, 19, 256},
        {8, 128, :symmetric, :bf16, 6, 15, 256},
        # Heap-backed decode (m * k = 3 * 2048 = 6144 > 4096 stack cap)
        {4, 64, :affine, :bf16, 3, 17, 2048},
        {8, 64, :symmetric, :f16, 3, 17, 2048},
        # Exact IEEE FP32 prefill (exercises widened _prefill_cb) and decode
        {4, 64, :affine, :f32, 9, 19, 128},
        {8, 128, :symmetric, :f32, 7, 15, 256}
      ]

      for {{bits, gs, mode, dt, m, n, k}, idx} <- Enum.with_index(configs) do
        w = rand_tensor(100 + idx, {n, k}, dt)
        qw = Quantization.quantize(w, bits: bits, group_size: gs, mode: mode)
        x = rand_tensor(200 + idx, {m, k}, dt)
        res = rand_tensor(300 + idx, {m, n}, dt)

        got = Nx.Defn.jit_apply(&Ops.qmm/2, [x, qw], compiler: DarkFlameMaster, device: :cpu)
        ref = Nx.Defn.jit_apply(&Ops.qmm/2, [x, qw], compiler: Nx.Defn.Evaluator)
        assert_dtype_close(got, ref, dt)

        got_res =
          Nx.Defn.jit_apply(&Ops.qmm_residual/3, [x, qw, res],
            compiler: DarkFlameMaster,
            device: :cpu
          )

        ref_res =
          Nx.Defn.jit_apply(&Ops.qmm_residual/3, [x, qw, res], compiler: Nx.Defn.Evaluator)

        assert_dtype_close(got_res, ref_res, dt)
      end
    end

    test "W8 full-range weights avoid int16 saturation and exact symmetric zero-points cancel cleanly" do
      # Stress W8 max unsigned weight q=255 paired with max positive/negative activations:
      # 255 * 128 * 2 = 65280 would saturate vpmaddubsw, while VNNI and int16 vpmaddwd stay exact.
      for {dt, gs, mode} <- [
            {:f16, 32, :affine},
            {:f16, 64, :symmetric},
            {:bf16, 64, :affine},
            {:bf16, 128, :symmetric}
          ] do
        n = 17
        k = gs * 2
        packed = Nx.broadcast(Nx.u32(0xFFFFFFFF), {n, div(k, 4)})
        scales = Nx.broadcast(Nx.tensor(0.01, type: dt), {n, div(k, gs)})

        biases =
          if mode == :affine,
            do: Nx.broadcast(Nx.tensor(-1.25, type: dt), {n, div(k, gs)}),
            else: nil

        qw = Quantization.new(packed, scales, biases, bits: 8, group_size: gs, mode: mode)

        for m <- [1, 5] do
          x_pos = Nx.broadcast(Nx.tensor(1.0, type: dt), {m, k})

          got_p =
            Nx.Defn.jit_apply(&Ops.qmm/2, [x_pos, qw], compiler: DarkFlameMaster, device: :cpu)

          ref_p = Nx.Defn.jit_apply(&Ops.qmm/2, [x_pos, qw], compiler: Nx.Defn.Evaluator)
          assert_dtype_close(got_p, ref_p, dt)

          x_neg = Nx.broadcast(Nx.tensor(-1.0, type: dt), {m, k})

          got_n =
            Nx.Defn.jit_apply(&Ops.qmm/2, [x_neg, qw], compiler: DarkFlameMaster, device: :cpu)

          ref_n = Nx.Defn.jit_apply(&Ops.qmm/2, [x_neg, qw], compiler: Nx.Defn.Evaluator)
          assert_dtype_close(got_n, ref_n, dt)
        end
      end

      # Symmetric zero-point exact cancellation: W4 q=8 (0x88888888) and W8 q=128 (0x80808080) -> exact 0.0
      for {bits, word, dt} <- [
            {4, 0x88888888, :f16},
            {4, 0x88888888, :bf16},
            {8, 0x80808080, :f16},
            {8, 0x80808080, :bf16}
          ] do
        n = 13
        k = 128
        pack_factor = div(32, bits)
        packed = Nx.broadcast(Nx.u32(word), {n, div(k, pack_factor)})
        scales = Nx.broadcast(Nx.tensor(1.5, type: dt), {n, 2})
        qw = Quantization.new(packed, scales, nil, bits: bits, group_size: 64, mode: :symmetric)

        for m <- [1, 5] do
          x = rand_tensor(400 + bits + m, {m, k}, dt)
          got = Nx.Defn.jit_apply(&Ops.qmm/2, [x, qw], compiler: DarkFlameMaster, device: :cpu)

          assert_all_close_rel(
            got,
            Nx.broadcast(Nx.tensor(0.0, type: dt), {m, n}),
            1.0e-5,
            1.0e-5
          )
        end
      end
    end

    test "MoE gather_matmul CPU decode and prefill match BinaryBackend with OOB sentinels and non-finite fallback" do
      cases = [
        {4, 32, :affine, :f16, 4, 2, 3, 19, 64},
        {4, 64, :symmetric, :bf16, 8, 2, 4, 35, 128},
        {4, 128, :affine, :f16, 4, 1, 4, 17, 256},
        {8, 32, :symmetric, :f16, 5, 2, 3, 21, 64},
        {8, 64, :affine, :bf16, 8, 2, 4, 37, 128},
        {8, 128, :symmetric, :f16, 4, 1, 4, 13, 256},
        # Grouped prefill (pairs > 32)
        {4, 64, :affine, :bf16, 12, 12, 4, 35, 128},
        {8, 64, :symmetric, :f16, 8, 10, 4, 29, 128}
      ]

      for {{bits, gs, mode, dt, e, m, t, n, k}, idx} <- Enum.with_index(cases) do
        w = rand_tensor(500 + idx, {e, n, k}, dt, 0.35)
        qw = Quantization.quantize(w, bits: bits, group_size: gs, mode: mode)
        x = rand_tensor(600 + idx, {m, k}, dt, 0.35)

        rhs_vals =
          for i <- 0..(m * t - 1) do
            cond do
              i == 1 -> -1
              i == m * t - 1 and m * t > 3 -> e
              true -> rem(i * 3 + idx, e)
            end
          end

        rhs = Nx.tensor(rhs_vals, type: :s32) |> Nx.reshape({m, t})

        got =
          Nx.Defn.jit_apply(&Ops.moe_gather/3, [x, qw, rhs],
            compiler: DarkFlameMaster,
            device: :cpu
          )

        ref = Quantization.gather_matmul(x, qw, rhs)
        assert_dtype_close(got, ref, dt)
      end

      # Non-finite activation in MoE decode falls back cleanly to exact FP32
      w_nf = rand_tensor(650, {4, 16, 64}, :bf16, 0.35)
      qw_nf = Quantization.quantize(w_nf, bits: 4, group_size: 64, mode: :affine)
      nan_v = Nx.Constants.nan(:bf16)

      x_nf =
        rand_tensor(651, {2, 64}, :bf16, 0.35)
        |> Nx.put_slice([0, 0], Nx.reshape(nan_v, {1, 1}))

      rhs_nf = Nx.tensor([[0, 1], [2, -1]], type: :s32)

      got_nf =
        Nx.Defn.jit_apply(&Ops.moe_gather/3, [x_nf, qw_nf, rhs_nf],
          compiler: DarkFlameMaster,
          device: :cpu
        )
        |> Nx.backend_copy(Nx.BinaryBackend)

      assert got_nf
             |> Nx.slice([0, 0, 0], [1, 2, 16])
             |> Nx.is_nan()
             |> Nx.all()
             |> Nx.to_number() == 1

      assert_all_close_rel(
        Nx.slice(got_nf, [1, 1, 0], [1, 1, 16]),
        Nx.broadcast(0.0, {1, 1, 16}),
        0.0,
        0.0
      )
    end
  end

  describe "x86_64 multi-target ISA audit and live target-CPU execution" do
    test "static objdump ISA verification across x86-64-v2, haswell, alderlake, skylake-avx512, and znver4" do
      if x86_64_linux?() and System.find_executable("objdump") do
        dir = fresh_temp_dir("dfm_x86_isa_audit")
        objdump = System.find_executable("objdump")
        readelf = System.find_executable("readelf")

        w4_64 =
          Quantization.quantize(rand_tensor(700, {32, 128}, :bf16),
            bits: 4,
            group_size: 64,
            mode: :affine
          )

        w4_128 =
          Quantization.quantize(rand_tensor(701, {32, 256}, :bf16),
            bits: 4,
            group_size: 128,
            mode: :affine
          )

        w8_64 =
          Quantization.quantize(rand_tensor(702, {32, 128}, :bf16),
            bits: 8,
            group_size: 64,
            mode: :affine
          )

        w4_f32 =
          Quantization.quantize(rand_tensor(703, {32, 128}, :f32),
            bits: 4,
            group_size: 64,
            mode: :affine
          )

        compile_and_disasm = fn x_tmpl, qw, target_cpu ->
          g = DarkFlameMaster.to_graph(&Ops.qmm/2, [x_tmpl, qw], device: :cpu)
          src = Codegen.generate(g, device: :cpu)

          {:ok, build} =
            Toolchain.compile_shared_lib(src,
              device: :cpu,
              cache_dir: Path.join(dir, target_cpu),
              target_cpu: target_cpu
            )

          assert build.standalone == true

          if readelf do
            {dyn_out, 0} = System.cmd(readelf, ["-d", build.path], stderr_to_stdout: true)
            refute dyn_out =~ "KGEN"
            refute dyn_out =~ "AsyncRT"
            refute dyn_out =~ "MSupport"
            refute dyn_out =~ "MDriver"
          end

          {disasm, 0} = System.cmd(objdump, ["-d", build.path], stderr_to_stdout: true)
          disasm
        end

        # 1. x86-64-v2: zero AVX, AVX2, VNNI, YMM, or ZMM leakage
        d_v2 = compile_and_disasm.(Nx.template({8, 128}, :bf16), w4_64, "x86-64-v2")
        refute d_v2 =~ "vpdpbusd"
        refute d_v2 =~ "vpmaddubsw"
        refute d_v2 =~ "vpmaddwd"
        refute d_v2 =~ "%ymm"
        refute d_v2 =~ "%zmm"

        # 2. haswell: AVX2 pmaddubsw (W4) + pmaddwd (W4/W8), zero vpdpbusd, zero ZMM
        d_hsw_w4 = compile_and_disasm.(Nx.template({8, 128}, :bf16), w4_64, "haswell")
        assert d_hsw_w4 =~ "vpmaddubsw"
        assert d_hsw_w4 =~ "vpmaddwd"
        refute d_hsw_w4 =~ "vpdpbusd"
        refute d_hsw_w4 =~ "%zmm"

        d_hsw_w8 = compile_and_disasm.(Nx.template({1, 128}, :bf16), w8_64, "haswell")
        assert d_hsw_w8 =~ "vpmaddwd"
        refute d_hsw_w8 =~ "vpmaddubsw"
        refute d_hsw_w8 =~ "vpdpbusd"
        refute d_hsw_w8 =~ "%zmm"

        # 3. alderlake: VEX vpdpbusd, zero EVEX vpdpbusd, zero ZMM
        d_adl_w4 = compile_and_disasm.(Nx.template({8, 128}, :bf16), w4_64, "alderlake")
        assert d_adl_w4 =~ "vpdpbusd"
        assert d_adl_w4 =~ ~r/\bc4 e2\b|\{vex\}\s+vpdpbusd/
        refute d_adl_w4 =~ ~r/\b62 f2\b.*vpdpbusd/
        refute d_adl_w4 =~ "%zmm"

        # 4. skylake-avx512: zero vpdpbusd, uses AVX2 pmadd for Q16 and ZMM for FP32 prefill
        d_skx_q16 = compile_and_disasm.(Nx.template({8, 128}, :bf16), w4_64, "skylake-avx512")
        assert d_skx_q16 =~ "vpmaddubsw"
        refute d_skx_q16 =~ "vpdpbusd"

        d_skx_f32 = compile_and_disasm.(Nx.template({8, 128}, :f32), w4_f32, "skylake-avx512")
        assert d_skx_f32 =~ "%zmm"
        refute d_skx_f32 =~ "vpdpbusd"

        # 5. znver4: EVEX 512-bit vpdpbusd on W4 g128 / W8 g64 / W4 g64 prefill, zero VEX vpdpbusd
        d_zn4_w4 = compile_and_disasm.(Nx.template({8, 128}, :bf16), w4_64, "znver4")
        assert d_zn4_w4 =~ "vpdpbusd"
        assert d_zn4_w4 =~ "%zmm"
        refute d_zn4_w4 =~ ~r/\{vex\}\s+vpdpbusd|\bc4 e2\b.*vpdpbusd/

        d_zn4_w4_128 = compile_and_disasm.(Nx.template({1, 256}, :bf16), w4_128, "znver4")
        assert d_zn4_w4_128 =~ "vpdpbusd"
        assert d_zn4_w4_128 =~ "%zmm"
        refute d_zn4_w4_128 =~ ~r/\{vex\}\s+vpdpbusd|\bc4 e2\b.*vpdpbusd/

        d_zn4_w8 = compile_and_disasm.(Nx.template({1, 128}, :bf16), w8_64, "znver4")
        assert d_zn4_w8 =~ "vpdpbusd"
        assert d_zn4_w8 =~ "%zmm"
        refute d_zn4_w8 =~ ~r/\{vex\}\s+vpdpbusd|\bc4 e2\b.*vpdpbusd/
      end
    end

    test "executes x86-64-v2 and haswell AVX2 target_cpu paths live on x86_64 silicon" do
      if x86_64_linux?() do
        dir = fresh_temp_dir("dfm_x86_live_targets")

        has_verified_haswell? =
          case DarkFlameMaster.Hardware.cpu_topology() do
            {:ok, %{probe: %{method: method}, isa: %{features: feats}}}
            when method != :beam and is_list(feats) ->
              Enum.all?([:avx2, :fma, :f16c, :bmi1, :bmi2, :lzcnt, :movbe], &(&1 in feats))

            _ ->
              false
          end

        targets = if has_verified_haswell?, do: ["x86-64-v2", "haswell"], else: ["x86-64-v2"]

        for target_cpu <- targets do
          for {bits, gs, mode, dt, m} <- [
                {4, 32, :affine, :f16, 1},
                {4, 64, :symmetric, :bf16, 5},
                {4, 128, :affine, :bf16, 1},
                {8, 32, :symmetric, :f16, 1},
                {8, 64, :affine, :bf16, 5},
                {8, 128, :symmetric, :f16, 5}
              ] do
            k = gs * 2
            w = rand_tensor(800 + bits * 10 + gs + m, {19, k}, dt)
            qw = Quantization.quantize(w, bits: bits, group_size: gs, mode: mode)
            x = rand_tensor(900 + bits * 10 + gs + m, {m, k}, dt)

            got =
              Nx.Defn.jit_apply(&Ops.qmm/2, [x, qw],
                compiler: DarkFlameMaster,
                device: :cpu,
                target_cpu: target_cpu,
                cache_dir: Path.join(dir, target_cpu)
              )

            ref = Nx.Defn.jit_apply(&Ops.qmm/2, [x, qw], compiler: Nx.Defn.Evaluator)
            assert_dtype_close(got, ref, dt)
          end

          # Live MoE decode on target_cpu
          w3 = rand_tensor(950, {4, 19, 128}, :bf16, 0.35)
          qw3 = Quantization.quantize(w3, bits: 8, group_size: 64, mode: :affine)
          x_m = rand_tensor(951, {2, 128}, :bf16, 0.35)
          rhs = Nx.tensor([[0, 2], [3, -1]], type: :s32)

          got_m =
            Nx.Defn.jit_apply(&Ops.moe_gather/3, [x_m, qw3, rhs],
              compiler: DarkFlameMaster,
              device: :cpu,
              target_cpu: target_cpu,
              cache_dir: Path.join(dir, target_cpu)
            )

          ref_m = Quantization.gather_matmul(x_m, qw3, rhs)
          assert_dtype_close(got_m, ref_m, :bf16)
        end
      end
    end

    test "Q16 dynamic-range fallback catches equal and asymmetric dual activation outliers on CPU" do
      for dt <- [:f16, :bf16],
          bits <- [4, 8],
          second_outlier <- [32_768.0, 12_288.0] do
        # Symmetric weights [0, 0, 1, 0, ...] with huge dual outliers and tiny signal in lane 2
        w_row = [0.0, 0.0, 1.0] ++ List.duplicate(0.0, 61)
        w = Nx.tensor(List.duplicate(w_row, 8), type: dt)
        qw = Quantization.quantize(w, bits: bits, group_size: 64, mode: :symmetric)
        x = Nx.tensor([[32_768.0, second_outlier, 0.25] ++ List.duplicate(0.0, 61)], type: dt)

        got =
          Nx.Defn.jit_apply(&Ops.qmm/2, [x, qw],
            compiler: DarkFlameMaster,
            device: :cpu
          )

        ref = Quantization.matmul(x, qw)
        assert_dtype_close(got, ref, dt)
        assert Nx.to_number(Nx.as_type(got[0][0], :f32)) > 0.1
      end
    end
  end
end
