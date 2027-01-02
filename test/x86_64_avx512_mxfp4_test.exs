defmodule DarkFlameMaster.X86Avx512Mxfp4Test do
  use ExUnit.Case, async: false

  import Nx.Defn

  alias DarkFlameMaster.{Backend, Codegen, Quantization, Toolchain}

  defmodule Ops do
    import Nx.Defn

    defn(dequant(qw), do: Quantization.dequantize(qw))
    defn(qmm(x, qw), do: Quantization.matmul(x, qw))
    defn(qmm_residual(x, qw, res), do: Quantization.matmul(x, qw) + res)
    defn(gather_qmm(x, qw, rhs_idx), do: Quantization.gather_matmul(x, qw, rhs_idx))
  end

  defp to_cpu(t), do: Nx.backend_transfer(t, {Backend, device: :cpu})

  defp transfer_qw(qw) do
    %{qw | packed: to_cpu(qw.packed), scales: to_cpu(qw.scales)}
  end

  defp rand_tensor(seed, shape, type, scale) do
    key = Nx.Random.key(seed)
    {t, _} = Nx.Random.normal(key, 0.0, scale, shape: shape, type: :f32)
    Nx.as_type(t, type)
  end

  defp assert_all_close_rel(actual, expected, atol, rtol) do
    a = actual |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    e = expected |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    assert Nx.shape(a) == Nx.shape(e)

    for {{av, ev}, idx} <- Enum.zip(Nx.to_flat_list(a), Nx.to_flat_list(e)) |> Enum.with_index() do
      cond do
        ev == :nan ->
          assert av == :nan, "idx #{idx}: expected NaN, got #{inspect(av)}"

        ev in [:infinity, :neg_infinity] ->
          assert av == ev, "idx #{idx}: expected #{ev}, got #{inspect(av)}"

        true ->
          assert is_number(av), "idx #{idx}: expected finite #{ev}, got #{inspect(av)}"
          diff = abs(av - ev)
          bound = max(atol, rtol * abs(ev))

          assert diff <= bound,
                 "idx #{idx}: got #{av}, expected #{ev} (diff=#{diff} > bound=#{bound})"
      end
    end
  end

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

  describe "AVX-512 MXFP4 CPU codegen and standalone AOT" do
    test "emits AVX-512 permps, permw, dpbf16ps, hsum4 helpers and preserves portable fallback" do
      qw =
        Quantization.new(
          Nx.template({32, 16}, {:u, 32}),
          Nx.template({32, 4}, {:u, 8}),
          nil,
          mode: :mxfp4,
          type: :bf16
        )

      qmm_src =
        DarkFlameMaster.to_graph(&Ops.qmm/2, [Nx.template({4, 128}, :bf16), qw], device: :cpu)
        |> Codegen.generate(device: :cpu)

      assert qmm_src =~ "_dfm_x86_mxfp4_permps_512"
      assert qmm_src =~ "_dfm_x86_mxfp4_permw_512"
      assert qmm_src =~ "_dfm_x86_mxfp4_dpbf16ps_512"
      assert qmm_src =~ "_dfm_x86_mxfp4_hsum4_512"
      assert qmm_src =~ "llvm.x86.avx512.permvar.sf.512"
      assert qmm_src =~ "llvm.x86.avx512.permvar.hi.512"
      assert qmm_src =~ "llvm.x86.avx512bf16.dpbf16ps.512"
      assert qmm_src =~ "llvm.x86.sse3.hadd.ps"
      assert qmm_src =~ "_mxfp4_avx512_bf16_cb"
      assert qmm_src =~ "_mxfp4_avx512_f32_cb"
      assert qmm_src =~ "_dfm_cpu_mxfp4_nibble_to_f32"

      dq_src =
        DarkFlameMaster.to_graph(&Ops.dequant/1, [qw], device: :cpu)
        |> Codegen.generate(device: :cpu)

      assert dq_src =~ "_dfm_x86_mxfp4_permps_512"
      assert dq_src =~ "_dfm_cpu_mxfp4_nibble_to_f32"
    end

    test "compiles standalone CPU shared libraries for MXFP4 dequant, matmul, and gather_matmul" do
      dir = fresh_temp_dir("dfm_avx512_mxfp4_standalone")

      qw_bf16 =
        Quantization.new(
          Nx.template({32, 16}, {:u, 32}),
          Nx.template({32, 4}, {:u, 8}),
          nil,
          mode: :mxfp4,
          type: :bf16
        )

      qw_f32 = %{qw_bf16 | type: {:f, 32}}

      qw_moe =
        Quantization.new(
          Nx.template({4, 32, 16}, {:u, 32}),
          Nx.template({4, 32, 4}, {:u, 8}),
          nil,
          mode: :mxfp4,
          type: :bf16
        )

      graphs = [
        DarkFlameMaster.to_graph(&Ops.dequant/1, [qw_bf16], device: :cpu),
        DarkFlameMaster.to_graph(&Ops.qmm/2, [Nx.template({4, 128}, :bf16), qw_bf16],
          device: :cpu
        ),
        DarkFlameMaster.to_graph(&Ops.qmm/2, [Nx.template({4, 128}, :f32), qw_f32], device: :cpu),
        DarkFlameMaster.to_graph(
          &Ops.gather_qmm/3,
          [Nx.template({2, 128}, :bf16), qw_moe, Nx.template({2, 2}, :s32)],
          device: :cpu
        )
      ]

      for g <- graphs do
        src = Codegen.generate(g, device: :cpu)
        {:ok, build} = Toolchain.compile_shared_lib(src, device: :cpu, cache_dir: dir)
        assert build.standalone == true
        assert Toolchain.standalone_shared_lib?(build.path)
      end
    end
  end

  describe "CPU MXFP4 edge cases and numerical parity" do
    test "preserves BF16 subnormal activations and handles large |X|, NaN, Inf, and unaligned tiles" do
      # BF16 subnormal 0x0001 (2^-133) * w=2.0 * sc=140 (2^13) -> finite non-zero BF16 output
      sub_x =
        Nx.from_binary(:binary.copy(<<0x0001::unsigned-little-16>>, 32), :bf16)
        |> Nx.reshape({1, 32})

      qw_sub =
        Quantization.new(
          Nx.broadcast(Nx.u32(0x44444444), {9, 4}),
          Nx.broadcast(Nx.u8(140), {9, 1}),
          nil,
          mode: :mxfp4,
          type: :bf16
        )

      ref_sub = Quantization.matmul(sub_x, qw_sub)

      got_sub =
        Nx.Defn.jit_apply(&Ops.qmm/2, [to_cpu(sub_x), transfer_qw(qw_sub)],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert_all_close_rel(got_sub, ref_sub, 0.0, 1.0e-2)

      assert got_sub
             |> Nx.backend_copy(Nx.BinaryBackend)
             |> Nx.as_type(:f32)
             |> Nx.to_flat_list()
             |> Enum.all?(&(&1 > 0.0))

      # Large |X| > 65504 and NaN route cleanly through the reduced-first safe split-scale path
      w_large = rand_tensor(901, {11, 64}, :bf16, 0.25)
      qw_large = Quantization.quantize(w_large, mode: :mxfp4)
      x_large = Nx.broadcast(Nx.tensor(131_072.0, type: :bf16), {5, 64})
      res_large = rand_tensor(902, {5, 11}, :bf16, 0.5)

      got_large =
        Nx.Defn.jit_apply(
          &Ops.qmm_residual/3,
          [to_cpu(x_large), transfer_qw(qw_large), to_cpu(res_large)],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      ref_large = Nx.add(Quantization.matmul(x_large, qw_large), res_large)
      assert_all_close_rel(got_large, ref_large, 2.0e-2, 2.0e-2)

      x_nan =
        rand_tensor(903, {5, 64}, :bf16, 0.5)
        |> Nx.put_slice([0, 0], Nx.reshape(Nx.Constants.nan(:bf16), {1, 1}))

      got_nan =
        Nx.Defn.jit_apply(&Ops.qmm/2, [to_cpu(x_nan), transfer_qw(qw_large)],
          compiler: DarkFlameMaster,
          device: :cpu
        )
        |> Nx.backend_copy(Nx.BinaryBackend)

      assert got_nan
             |> Nx.slice([0, 0], [1, 11])
             |> Nx.is_nan()
             |> Nx.all()
             |> Nx.to_number() == 1
    end

    test "x86_64 multi-target objdump ISA verification across x86-64-v2, haswell, skylake-avx512, and znver4" do
      if x86_64_linux?() and System.find_executable("objdump") do
        dir = fresh_temp_dir("dfm_x86_mxfp4_isa")
        objdump = System.find_executable("objdump")

        qw_bf16 =
          Quantization.new(
            Nx.template({32, 16}, {:u, 32}),
            Nx.template({32, 4}, {:u, 8}),
            nil,
            mode: :mxfp4,
            type: :bf16
          )

        src =
          DarkFlameMaster.to_graph(&Ops.qmm/2, [Nx.template({4, 128}, :bf16), qw_bf16],
            device: :cpu
          )
          |> Codegen.generate(device: :cpu)

        disasm_for = fn cpu ->
          {:ok, build} =
            Toolchain.compile_shared_lib(src,
              device: :cpu,
              cache_dir: Path.join(dir, cpu),
              target_cpu: cpu
            )

          assert build.standalone == true
          {out, 0} = System.cmd(objdump, ["-d", build.path], stderr_to_stdout: true)
          out
        end

        d_v2 = disasm_for.("x86-64-v2")
        refute d_v2 =~ "%zmm"
        refute d_v2 =~ "vdpbf16ps"
        refute d_v2 =~ "vpermw"

        d_hsw = disasm_for.("haswell")
        refute d_hsw =~ "%zmm"
        refute d_hsw =~ "vdpbf16ps"
        refute d_hsw =~ "vpermw"

        d_skx = disasm_for.("skylake-avx512")
        assert d_skx =~ "%zmm"
        assert d_skx =~ ~r/vperm(ps|d)/
        refute d_skx =~ "vdpbf16ps"
        refute d_skx =~ "vpermw"

        d_zn4 = disasm_for.("znver4")
        assert d_zn4 =~ "%zmm"
        assert d_zn4 =~ "vpermw"
        assert d_zn4 =~ "vdpbf16ps"
      end
    end
  end
end
