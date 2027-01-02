defmodule DarkFlameMaster.Metal4ReadonlyVerifyTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.GPU

  defp metal4_test_enabled? do
    info = GPU.metal4_bridge_info()

    if System.get_env("DFM_REQUIRE_METAL4") == "1" do
      true
    else
      info.compiled == true and info.available == true and info.enabled == true
    end
  end

  defp run_child!(script, env) do
    elixir_bin = System.find_executable("elixir")
    assert is_binary(elixir_bin)

    ebin_args =
      Enum.flat_map(
        Path.wildcard(Path.join(File.cwd!(), "_build/test/lib/*/ebin")),
        &["-pa", &1]
      )

    System.cmd(elixir_bin, ebin_args ++ ["-e", script],
      env: env,
      stderr_to_stdout: true
    )
  end

  describe "DFM_M4_VERIFY_READONLY=1 zero false positives and bitwise parity" do
    @tag :gpu
    test "passes GEMM, QMM, donated in-place KV update, and synthetic Qwen4 smoke on Metal 4 and Metal 3" do
      if metal4_test_enabled?() do
        child_script = ~S"""
        {:ok, _} = Application.ensure_all_started(:nx)
        {:ok, _} = Application.ensure_all_started(:dark_flame_master)

        Code.require_file("benchmarks/llm/safetensors.ex")
        Code.require_file("benchmarks/llm/qwen4.ex")
        Code.require_file("test/support/qwen4_fixture.ex")

        alias DarkFlameMaster.{Backend, GPU, Quantization}
        alias DarkFlameMaster.Benchmarks.LLM.Qwen4
        alias DarkFlameMaster.TestSupport.Qwen4Fixture

        gpu = {Backend, device: :gpu}
        {:ok, _} = GPU.context()
        info0 = GPU.metal4_bridge_info()

        det = fn shape, dtype, seed, scale ->
          n = Tuple.product(shape)
          vals = for i <- 0..(n - 1), do: (rem((i * 1103 + seed * 7919) * 37, 2003) - 1001) / 1001.0 * scale
          Nx.tensor(vals, type: :f32, backend: Nx.BinaryBackend) |> Nx.reshape(shape) |> Nx.as_type(dtype)
        end

        # 1. Dense GEMM (prefill + decode)
        a_gemm = det.({16, 128}, :bf16, 5101, 0.25) |> Nx.backend_transfer(gpu)
        b_gemm = det.({128, 128}, :bf16, 5102, 0.2) |> Nx.backend_transfer(gpu)
        c_gemm = DarkFlameMaster.compile(fn a, b -> Nx.dot(a, [1], b, [1]) end, [a_gemm, b_gemm], device: :gpu, metal4_native: true)
        out_gemm = c_gemm.(a_gemm, b_gemm) |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()

        # 2. W4 QMM with donated residual add
        w_raw = det.({128, 256}, :bf16, 5103, 0.25)
        qw = Quantization.quantize(w_raw, bits: 4, group_size: 64, mode: :affine) |> Nx.backend_transfer(gpu)
        x_qmm = det.({1, 256}, :bf16, 5104, 0.3) |> Nx.backend_transfer(gpu)
        res_qmm = det.({1, 128}, :bf16, 5105, 0.15) |> Nx.backend_transfer(gpu)

        c_qmm =
          DarkFlameMaster.compile(
            fn x, qwt, res -> Nx.add(Quantization.matmul(x, qwt), res) end,
            [x_qmm, qw, Nx.donatable(res_qmm)],
            device: :gpu,
            metal4_native: true
          )

        out_qmm_t = c_qmm.(x_qmm, qw, Nx.donatable(res_qmm))
        out_qmm = out_qmm_t |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()

        # 3. Donated in-place KV cache update (put_slice + RMSNorm + RoPE)
        rms = fn x, w ->
          sq_mean = Nx.divide(Nx.sum(Nx.multiply(x, x), axes: [-1], keep_axes: true), Nx.axis_size(x, -1))
          Nx.multiply(Nx.multiply(x, Nx.rsqrt(Nx.add(sq_mean, 1.0e-6))), w)
        end

        rope = fn x, cos, sin ->
          half = div(Nx.axis_size(x, -1), 2)
          x1 = Nx.slice_along_axis(x, 0, half, axis: -1)
          x2 = Nx.slice_along_axis(x, half, half, axis: -1)
          o1 = Nx.subtract(Nx.multiply(x1, cos), Nx.multiply(x2, sin))
          o2 = Nx.add(Nx.multiply(x2, cos), Nx.multiply(x1, sin))
          Nx.concatenate([o1, o2], axis: -1)
        end

        kv_fn = fn qkv, qg, kg, cos, sin, kc, vc, pos ->
          q_raw = Nx.slice(qkv, [0, 0, 0], [1, 1, 512]) |> Nx.reshape({1, 1, 4, 128})
          k_raw = Nx.slice(qkv, [0, 0, 512], [1, 1, 256]) |> Nx.reshape({1, 1, 2, 128})
          v_raw = Nx.slice(qkv, [0, 0, 768], [1, 1, 256]) |> Nx.reshape({1, 1, 2, 128})
          q = rms.(q_raw, qg) |> rope.(cos, sin)
          k_rot = rms.(k_raw, kg) |> rope.(cos, sin)
          k_new = Nx.put_slice(kc, [0, pos, 0, 0], k_rot)
          v_new = Nx.put_slice(vc, [0, pos, 0, 0], v_raw)
          {q, k_new, v_new}
        end

        qkv = det.({1, 1, 1024}, :bf16, 5106, 0.2) |> Nx.backend_transfer(gpu)
        qg = det.({128}, :bf16, 5107, 0.5) |> Nx.backend_transfer(gpu)
        kg = det.({128}, :bf16, 5108, 0.5) |> Nx.backend_transfer(gpu)
        cos = det.({1, 1, 1, 64}, :bf16, 5109, 0.5) |> Nx.backend_transfer(gpu)
        sin = det.({1, 1, 1, 64}, :bf16, 5110, 0.5) |> Nx.backend_transfer(gpu)
        kc = det.({1, 16, 2, 128}, :bf16, 5111, 0.1) |> Nx.backend_transfer(gpu)
        vc = det.({1, 16, 2, 128}, :bf16, 5112, 0.1) |> Nx.backend_transfer(gpu)
        pos0 = Nx.tensor(0, type: :s64, backend: Nx.BinaryBackend)

        c_kv =
          DarkFlameMaster.compile(
            kv_fn,
            [qkv, qg, kg, cos, sin, Nx.donatable(kc), Nx.donatable(vc), pos0],
            device: :gpu,
            metal4_native: true
          )

        {q_out, kc1, vc1} =
          Enum.reduce(0..3, {nil, kc, vc}, fn step, {_, cur_k, cur_v} ->
            pos_t = Nx.tensor(step, type: :s64, backend: Nx.BinaryBackend)
            c_kv.(qkv, qg, kg, cos, sin, Nx.donatable(cur_k), Nx.donatable(cur_v), pos_t)
          end)

        out_kv =
          (q_out |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()) <>
            (kc1 |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()) <>
            (vc1 |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary())

        # 4. Synthetic 4-layer Qwen4 model smoke (prefill + decode with GDN, MoE, PLE, donated caches)
        tmp_dir = Path.join(System.tmp_dir!(), "dfm_ro_qwen4_\#{System.unique_integer([:positive, :monotonic])}")
        File.mkdir_p!(tmp_dir)
        model = Qwen4.load_model!(Qwen4Fixture.build_mini_checkpoint!(tmp_dir, Qwen4), io_concurrency: 2)
        eng = Qwen4.compile_engine(model, 64, block_layers: 4, compile_sparse: true)
        {gen_res, _eng} = Qwen4.generate(eng, [1, 7, 3, 19, 5, 11], 6, sync_mode: :streaming, prefill_mode: :oneshot)
        File.rm_rf!(tmp_dir)

        info1 = GPU.metal4_bridge_info()

        res = %{
          api_version: info1.api_version,
          exec_delta: info1.exec_count - info0.exec_count,
          fallback_delta: info1.fallback_count - info0.fallback_count,
          out_gemm: out_gemm,
          out_qmm: out_qmm,
          out_kv: out_kv,
          qwen4_tokens: gen_res.token_ids
        }
        IO.write("DFM_RO_POS:" <> Base.encode64(:erlang.term_to_binary(res)))
        """

        run_pos = fn api, verify_flag ->
          env = [
            {"DFM_REQUIRE_METAL4", "1"},
            {"DFM_M4_API", api},
            {"DFM_M4_VERIFY_READONLY", verify_flag}
          ]

          {out, status} = run_child!(child_script, env)
          assert status == 0, "child api=#{api} verify=#{verify_flag} failed:\n#{out}"
          [_, b64] = String.split(out, "DFM_RO_POS:", parts: 2)
          b64 |> String.trim() |> Base.decode64!() |> :erlang.binary_to_term()
        end

        ref_api4 = run_pos.("4", "0")
        ver_api4 = run_pos.("4", "1")
        ver_api3 = run_pos.("3", "1")

        assert ref_api4.api_version == 4
        assert ver_api4.api_version == 4
        assert ver_api3.api_version == 3

        for r <- [ref_api4, ver_api4, ver_api3] do
          assert r.exec_delta >= 10
          assert r.fallback_delta == 0
          assert length(r.qwen4_tokens) == 6
        end

        assert ver_api4.out_gemm == ref_api4.out_gemm
        assert ver_api4.out_qmm == ref_api4.out_qmm
        assert ver_api4.out_kv == ref_api4.out_kv
        assert ver_api4.qwen4_tokens == ref_api4.qwen4_tokens

        assert ver_api3.out_gemm == ref_api4.out_gemm
        assert ver_api3.out_qmm == ref_api4.out_qmm
        assert ver_api3.out_kv == ref_api4.out_kv
        assert ver_api3.qwen4_tokens == ref_api4.qwen4_tokens
      end
    end
  end

  describe "DFM_M4_VERIFY_READONLY=1 live GPU mutation detection" do
    @tag :gpu
    test "detects silent GPU write into read-only input on Metal 4 and Metal 3 without poisoning stream" do
      if metal4_test_enabled?() do
        child_script = ~S'''
        {:ok, _} = Application.ensure_all_started(:nx)
        {:ok, _} = Application.ensure_all_started(:dark_flame_master)

        alias DarkFlameMaster.{GPU, NIF}
        {:ok, ctx} = GPU.context()
        info = GPU.metal4_bridge_info()

        plan_magic = 0x344D4644
        plan_abi = 2
        jit_base = 0x8000
        jit_desc_abi = 1
        jit_flags = Bitwise.bor(1, 2)
        space_in = 1
        space_out = 2
        arg_read = 1
        arg_write = 2

        encode_arg_desc = fn access, full_write ->
          <<1::unsigned-little-64, access::unsigned-8, full_write::unsigned-8,
            4::unsigned-8, 4::unsigned-8, 1::unsigned-8, 0::unsigned-8,
            0xFF::unsigned-8, 0xFF::unsigned-8, 0xFF::unsigned-8, 0::size(56)>>
        end

        encode_desc = fn key_tag ->
          a0 = encode_arg_desc.(arg_read, 0)
          a1 = encode_arg_desc.(arg_write, 1)
          pad = :binary.copy(<<0::size(192)>>, 12)

          <<jit_desc_abi::unsigned-little-32, 2::unsigned-8, 4::unsigned-8,
            0xFF::unsigned-8, 0xFF::unsigned-8, 1::unsigned-little-16,
            2::unsigned-little-16, 2::unsigned-little-16, 32::unsigned-little-16,
            256::unsigned-little-16, jit_flags::unsigned-little-16,
            key_tag::unsigned-little-32, a0::binary, a1::binary, pad::binary>>
        end

        encode_arg = fn space, flags, slot, off, len ->
          <<space::unsigned-8, flags::unsigned-8, slot::unsigned-little-16,
            0::unsigned-little-32, off::unsigned-little-64, len::unsigned-little-64>>
        end

        encode_plan = fn key_tag, n ->
          nbytes = n * 4
          a0 = encode_arg.(space_in, arg_read, 0, 0, nbytes)
          a1 = encode_arg.(space_out, arg_write, 0, 0, nbytes)
          pad_args = :binary.copy(<<0::size(192)>>, 12)
          params = <<n::unsigned-little-32, 0::size(992)>>

          hdr = <<plan_magic::unsigned-little-32, plan_abi::unsigned-little-32,
                  1::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-64>>

          cmd = <<jit_base::unsigned-little-16, 0xFFFF::unsigned-little-16,
                  2::unsigned-8, 4::unsigned-8, 0xFF::unsigned-8, 0xFF::unsigned-8,
                  0::unsigned-little-32, key_tag::unsigned-little-32,
                  1::unsigned-little-32, 1::unsigned-little-32, 1::unsigned-little-32,
                  32::unsigned-little-32, 1::unsigned-little-32, 1::unsigned-little-32,
                  a0::binary, a1::binary, pad_args::binary, params::binary>>

          hdr <> cmd
        end

        rogue_msl = """
        #include <metal_stdlib>
        using namespace metal;
        struct P { uint n; };
        kernel void dfm_jit_rogue_mutate_f32(
            device float *a [[buffer(0)]],
            device float *out [[buffer(1)]],
            constant P &p [[buffer(2)]],
            uint gid [[thread_position_in_grid]],
            uint gsize [[threads_per_grid]]
        ) {
            for (uint i = gid; i < p.n; i += gsize) {
                out[i] = a[i] * 2.0f;
            }
            if (gid == 0) {
                a[p.n - 1] = a[p.n - 1] + 1.0f;
            }
        }
        """

        clean_msl = """
        #include <metal_stdlib>
        using namespace metal;
        struct P { uint n; };
        kernel void dfm_jit_clean_scale_f32(
            device const float *a [[buffer(0)]],
            device float *out [[buffer(1)]],
            constant P &p [[buffer(2)]],
            uint gid [[thread_position_in_grid]],
            uint gsize [[threads_per_grid]]
        ) {
            for (uint i = gid; i < p.n; i += gsize) {
                out[i] = a[i] * 2.0f;
            }
        }
        """

        n = 64
        nbytes = n * 4
        key_rogue = 0x51A00001
        key_clean = 0x51A00002

        {:ok, rogue_ref, _} =
          GPU.jit_compile(ctx, rogue_msl, {"dfm_jit_rogue_mutate_f32", nil}, encode_desc.(key_rogue))

        {:ok, clean_ref, _} =
          GPU.jit_compile(ctx, clean_msl, {"dfm_jit_clean_scale_f32", nil}, encode_desc.(key_clean))

        in_bin = for i <- 1..n, into: <<>>, do: <<i * 1.0::float-little-32>>
        {:ok, in_sync_ref} = NIF.gpu_from_binary(ctx, in_bin)
        {:ok, in_async_ref} = NIF.gpu_from_binary(ctx, in_bin)
        {:ok, in_clean_ref} = NIF.gpu_from_binary(ctx, in_bin)

        plan_rogue = encode_plan.(key_rogue, n)
        plan_clean = encode_plan.(key_clean, n)

        sync_res =
          GPU.exec_metal4(ctx, plan_rogue, [in_sync_ref], [nbytes], 0, :device, [], 0, [rogue_ref])

        async_res =
          GPU.exec_metal4(ctx, plan_rogue, [in_async_ref], [nbytes], 0, :device_async, [], 0, [rogue_ref])

        # Verify stream remains healthy after catching mutation
        clean_res =
          GPU.exec_metal4(ctx, plan_clean, [in_clean_ref], [nbytes], 0, :host, [], 0, [clean_ref])

        expected_clean_bin = for i <- 1..n, into: <<>>, do: <<i * 2.0::float-little-32>>

        res = %{
          api_version: info.api_version,
          sync_res: sync_res,
          async_res: async_res,
          clean_ok: match?({:ok, [^expected_clean_bin]}, clean_res)
        }
        IO.write("DFM_RO_MUT:" <> Base.encode64(:erlang.term_to_binary(res)))
        '''

        for api <- ["4", "3"] do
          {out_on, status_on} =
            run_child!(child_script, [
              {"DFM_REQUIRE_METAL4", "1"},
              {"DFM_M4_API", api},
              {"DFM_M4_VERIFY_READONLY", "1"}
            ])

          assert status_on == 0, "child api=#{api} verify=1 failed:\n#{out_on}"
          assert out_on =~ "[dfm_m4_verify_readonly] read-only input span mutated: slot=0,"
          assert out_on =~ "before=0x"
          assert out_on =~ "after=0x"

          [_, b64_on] = String.split(out_on, "DFM_RO_MUT:", parts: 2)
          r_on = b64_on |> String.trim() |> Base.decode64!() |> :erlang.binary_to_term()

          assert r_on.api_version == String.to_integer(api)
          assert r_on.sync_res == {:error, :readonly_input_mutated}
          assert r_on.async_res == {:error, :readonly_input_mutated}
          assert r_on.clean_ok == true
        end

        # Control: with DFM_M4_VERIFY_READONLY unset (default release path), zero check overhead/error
        {out_off, status_off} =
          run_child!(child_script, [
            {"DFM_REQUIRE_METAL4", "1"},
            {"DFM_M4_API", "4"},
            {"DFM_M4_VERIFY_READONLY", nil}
          ])

        assert status_off == 0, "child verify=off failed:\n#{out_off}"
        refute out_off =~ "[dfm_m4_verify_readonly]"
        [_, b64_off] = String.split(out_off, "DFM_RO_MUT:", parts: 2)
        r_off = b64_off |> String.trim() |> Base.decode64!() |> :erlang.binary_to_term()
        assert match?({:ok, [_]}, r_off.sync_res)
        assert match?({:ok, [_]}, r_off.async_res)
        assert r_off.clean_ok == true
      end
    end
  end
end
