unless Code.ensure_loaded?(Benchmarks.LLM.Safetensors) do
  Code.require_file("../benchmarks/llm/safetensors.ex", __DIR__)
end

unless Code.ensure_loaded?(DarkFlameMaster.Benchmarks.LLM.Qwen4) do
  Code.require_file("../benchmarks/llm/qwen4.ex", __DIR__)
end

defmodule DarkFlameMaster.Metal4LmHeadShortlistTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.{Backend, Dynamic, GPU, Metal4Plan, Quantization}
  alias DarkFlameMaster.Benchmarks.LLM.Qwen4
  alias DarkFlameMaster.Metal4Plan.Inspect, as: PlanInspect
  alias DarkFlameMaster.Quantization.Q2Shortlist
  alias DarkFlameMaster.TestSupport.Qwen4Fixture

  @gpu_backend {Backend, device: :gpu}
  @compile_opts [device: :gpu, sync: true, metal4_native: true, gpu_jit: false]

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

  defp make_quantized_lm_head(vocab, k, bits, type, seed) do
    key = Nx.Random.key(seed)
    {w_f32, key} = Nx.Random.normal(key, 0.0, 0.35, shape: {vocab, k}, type: :f32)
    w_t = Nx.as_type(w_f32, type)
    qw_cpu = Quantization.quantize(w_t, bits: bits, group_size: 64, mode: :affine)

    qw_gpu = %{
      qw_cpu
      | packed: Nx.backend_transfer(qw_cpu.packed, @gpu_backend),
        scales: Nx.backend_transfer(qw_cpu.scales, @gpu_backend),
        biases: Nx.backend_transfer(qw_cpu.biases, @gpu_backend)
    }

    {x_f32, _} = Nx.Random.normal(key, 0.0, 0.5, shape: {1, k}, type: :f32)
    x_gpu = x_f32 |> Nx.as_type(type) |> Nx.backend_transfer(@gpu_backend)
    {qw_gpu, x_gpu}
  end

  defp dense_argmax(x_gpu, qw_gpu) do
    fun =
      DarkFlameMaster.compile(
        fn x, lmh ->
          Quantization.matmul(x, lmh)
          |> Nx.reshape({:auto})
          |> Nx.argmax(axis: -1, type: :s64)
        end,
        [Nx.to_template(x_gpu), Nx.to_template(qw_gpu)],
        @compile_opts
      )

    fun.(x_gpu, qw_gpu) |> Nx.to_number()
  end

  defp shortlist_plan_kids(x_gpu, qw_gpu, q2, opts) do
    {graph, _schema} =
      Dynamic.build_graph(
        fn x, lmh, sl -> Quantization.lm_head_shortlist_argmax(x, lmh, sl, opts) end,
        [Nx.to_template(x_gpu), Nx.to_template(qw_gpu), Nx.to_template(q2)],
        device: :gpu
      )

    {:ok, ctx} = GPU.context()
    info = Metal4Plan.bridge_info()

    {:ok, plan} =
      Metal4Plan.compile(graph,
        compile_jit: false,
        gpu_ctx: ctx,
        device_info: info,
        gpu_jit: false
      )

    {:ok, bin, _scr} = Metal4Plan.encode(plan, {})
    PlanInspect.kernel_ids!(bin)
  end

  describe "Q2_g64_mse lm_head shortlist parity and fail-closed safety" do
    test "matches dense w6g64 and w4g64 argmax exactly across bf16/f16, K sizes, and top_k" do
      if metal4_enabled?() do
        cases = [
          {300, 64, 6, :bf16, 64, :s64, 101},
          {300, 64, 4, :bf16, 32, :u32, 102},
          {512, 256, 6, :f16, 64, :s64, 103},
          {512, 256, 4, :f16, 32, :s64, 104},
          {1024, 2112, 6, :bf16, 64, :s64, 105},
          {1024, 2048, 4, :f16, 64, :u32, 106}
        ]

        fb0 = Metal4Plan.bridge_info().fallback_count

        for {vocab, k, bits, type, top_k, out_type, seed} <- cases do
          {qw, x} = make_quantized_lm_head(vocab, k, bits, type, seed)
          q2 = Quantization.quantize_lm_head_q2_mse!(qw)

          assert %Q2Shortlist{
                   vocab_size: ^vocab,
                   hidden_size: ^k,
                   source_bits: ^bits,
                   group_size: 64
                 } = q2

          expected = dense_argmax(x, qw)
          sl_opts = [top_k: top_k, type: out_type, force: true]

          fun =
            DarkFlameMaster.compile(
              fn xi, lmh, sl -> Quantization.lm_head_shortlist_argmax(xi, lmh, sl, sl_opts) end,
              [Nx.to_template(x), Nx.to_template(qw), Nx.to_template(q2)],
              @compile_opts
            )

          got = fun.(x, qw, q2) |> Nx.to_number()
          assert got == expected, "mismatch for #{inspect({vocab, k, bits, type, top_k})}"
        end

        assert Metal4Plan.bridge_info().fallback_count == fb0
      end
    end

    test "fails closed to VOCAB sentinel on qNaN, +Inf, and -Inf inputs (never token 0)" do
      if metal4_enabled?() do
        vocab = 384
        k = 128

        non_finite_bins = [
          {"bf16_qnan", :bf16, <<0xC0, 0x7F>>},
          {"bf16_pos_inf", :bf16, <<0x80, 0x7F>>},
          {"bf16_neg_inf", :bf16, <<0x80, 0xFF>>},
          {"f16_qnan", :f16, <<0x00, 0x7E>>},
          {"f16_pos_inf", :f16, <<0x00, 0x7C>>},
          {"f16_neg_inf", :f16, <<0x00, 0xFC>>}
        ]

        for bits <- [6, 4], {label, type, bad_elem} <- non_finite_bins do
          {qw, _x} = make_quantized_lm_head(vocab, k, bits, type, 200 + bits)
          q2 = Quantization.quantize_lm_head_q2_mse!(qw)

          # Place the non-finite value in the middle of the hidden vector
          zero_half = :binary.copy(<<0, 0>>, div(k, 2))
          rest = :binary.copy(<<0, 0>>, div(k, 2) - 1)

          x_bad =
            IO.iodata_to_binary([zero_half, bad_elem, rest])
            |> Nx.from_binary(type)
            |> Nx.reshape({1, k})
            |> Nx.backend_transfer(@gpu_backend)

          fun =
            DarkFlameMaster.compile(
              fn xi, lmh, sl ->
                Quantization.lm_head_shortlist_argmax(xi, lmh, sl,
                  top_k: 64,
                  type: :s64,
                  force: true
                )
              end,
              [Nx.to_template(x_bad), Nx.to_template(qw), Nx.to_template(q2)],
              @compile_opts
            )

          got = fun.(x_bad, qw, q2) |> Nx.to_number()

          assert got == vocab,
                 "expected VOCAB sentinel #{vocab} for bits=#{bits} #{label}, got #{got}"
        end
      end
    end

    test "enforces M==1 and V>=65536 policy gating and supports zero-alloc donated out_buf" do
      if metal4_enabled?() do
        {qw, x} = make_quantized_lm_head(256, 128, 6, :bf16, 303)
        q2 = Quantization.quantize_lm_head_q2_mse!(qw)

        # Reject M >= 2 strictly
        x_m2 =
          Nx.broadcast(0.1, {2, 128})
          |> Nx.as_type(:bf16)
          |> Nx.backend_transfer(@gpu_backend)

        assert_raise ArgumentError, ~r/M == 1/, fn ->
          Quantization.lm_head_shortlist_argmax(x_m2, qw, q2, force: true)
        end

        # V < 65_536 without force: true bypasses shortlist kernels (324..329)
        bypass_kids = shortlist_plan_kids(x, qw, q2, top_k: 64, type: :s64, force: false)
        refute Enum.any?(bypass_kids, &(&1 in 324..329))

        # force: true emits Pass 1 (324) and Pass 2 (326) kernels
        forced_kids = shortlist_plan_kids(x, qw, q2, top_k: 64, type: :s64, force: true)
        assert 324 in forced_kids
        assert 326 in forced_kids

        # Donated out_buf executes with 0 runtime GPU allocations
        out_buf = Nx.tensor(0, type: :s64) |> Nx.backend_transfer(@gpu_backend)

        fun_donated =
          DarkFlameMaster.compile(
            fn xi, lmh, sl, ob ->
              Quantization.lm_head_shortlist_argmax(xi, lmh, sl,
                top_k: 64,
                type: :s64,
                force: true,
                out_buf: ob
              )
            end,
            [
              Nx.to_template(x),
              Nx.to_template(qw),
              Nx.to_template(q2),
              Nx.to_template(out_buf) |> Nx.donatable()
            ],
            @compile_opts
          )

        expected = dense_argmax(x, qw)
        # Warmup once so scratch pool is initialized, then verify 0 allocs on donated reuse
        out1 = fun_donated.(x, qw, q2, Nx.donatable(out_buf))

        {:ok, m0} = GPU.memory_info()
        out2 = fun_donated.(x, qw, q2, Nx.donatable(out1))
        {:ok, m1} = GPU.memory_info()

        assert m1.alloc_seq - m0.alloc_seq == 0
        assert Nx.to_number(out2) == expected
      end
    end
  end

  describe "GPU.prefault_buffers/2" do
    test "prefaults shared and persistent GPU buffers, deduplicates refs, and handles edge cases" do
      if metal4_enabled?() do
        assert {:ok, %{buffers: 0, pages: 0, bytes: 0, skipped: 0}} = GPU.prefault_buffers([])

        cpu_t = Nx.iota({16}, type: :f32, backend: Nx.BinaryBackend)

        assert {:ok, %{buffers: 0, pages: 0, bytes: 0, skipped: 2}} =
                 GPU.prefault_buffers([nil, cpu_t])

        t_small = Nx.iota({64}, type: :f32) |> Nx.backend_transfer(@gpu_backend)

        t_large =
          Nx.broadcast(1.0, {32_768}) |> Nx.as_type(:f32) |> Nx.backend_transfer(@gpu_backend)

        {qw, _x} = make_quantized_lm_head(256, 128, 6, :bf16, 404)
        q2 = Quantization.quantize_lm_head_q2_mse!(qw)

        # Nested collections + duplicate refs deduplicate cleanly
        assert {:ok, stats} =
                 GPU.prefault_buffers(
                   [t_small, t_small, {t_large, qw}, %{q2: q2, skip: cpu_t}],
                   device_id: 0
                 )

        # 1 (t_small) + 1 (t_large) + 3 (qw) + 2 (q2) = 7 unique GPU buffers
        assert stats.buffers == 7
        assert stats.pages >= 1 + 8 + 3 + 2
        assert stats.bytes >= 256 + 131_072
        assert stats.skipped == 1

        # Data integrity is preserved after prefault
        assert Nx.to_flat_list(t_small) == Enum.map(0..63, &(&1 * 1.0))

        # Deallocated buffer reports error cleanly
        dead = Nx.iota({16}, type: :f32) |> Nx.backend_transfer(@gpu_backend)
        :ok = Nx.backend_deallocate(dead)
        assert {:error, :buffer_deallocated} = GPU.prefault_buffers([dead])
      end
    end
  end

  describe "Qwen4 end-to-end decode parity with Q2 shortlist and prefault" do
    test "tiny Qwen4 matches dense decode tokens identically with 0 fallbacks and 0 layer allocs" do
      if metal4_enabled?() do
        tmp_dir =
          Path.join(
            System.tmp_dir!(),
            "dfm_qwen4_shortlist_#{System.unique_integer([:positive])}"
          )

        try do
          Qwen4Fixture.build_mini_checkpoint!(tmp_dir, Qwen4)

          model_dense =
            Qwen4.load_model!(tmp_dir,
              ple_mode: :gpu,
              lm_head_shortlist: false,
              prefault: true
            )

          model_sl =
            Qwen4.load_model!(tmp_dir,
              ple_mode: :gpu,
              lm_head_shortlist: :q2_top64,
              shortlist_force: true,
              prefault: true
            )

          assert model_dense.prefault == true
          assert model_dense.prefault_stats.buffers > 0
          assert model_dense.prefault_stats.pages > 0
          assert model_sl.lm_head_shortlist_mode == :q2_top64
          assert %Q2Shortlist{} = model_sl.lm_head_shortlist

          audit_sl = Qwen4.audit_plans!(model_sl, 32)
          assert audit_sl.lm_head.jit_count == 0
          assert 324 in audit_sl.lm_head.kids
          assert 328 in audit_sl.lm_head.kids

          eng_dense = Qwen4.compile_engine(model_dense, 32, block_layers: 4)
          eng_sl = Qwen4.compile_engine(model_sl, 32, block_layers: 4)

          prompt = [1, 5, 17, 42, 7]
          fb0 = Metal4Plan.bridge_info().fallback_count

          {res_dense, _eng_d} =
            Qwen4.generate(eng_dense, prompt, 12, sync_mode: :streaming)

          {res_sl, _eng_sl} =
            Qwen4.generate(eng_sl, prompt, 12, sync_mode: :streaming)

          assert res_sl.token_ids == res_dense.token_ids

          # Verify 0 runtime GPU allocations across all 4 layers during shortlist decode step
          caches = Qwen4.init_caches(model_sl.config, 32)
          {tok0, caches, eng_sl} = Qwen4.run_prefill(eng_sl, prompt, caches)
          pos_gpu = Nx.tensor(length(prompt), type: :s64) |> Nx.backend_transfer(@gpu_backend)
          {tok1, caches1} = Qwen4.run_decode_step(eng_sl, tok0, pos_gpu, length(prompt), caches)

          pos_gpu2 =
            Nx.tensor(length(prompt) + 1, type: :s64) |> Nx.backend_transfer(@gpu_backend)

          {:ok, m0} = GPU.memory_info()

          {_tok2, _caches2} =
            Qwen4.run_decode_step(eng_sl, tok1, pos_gpu2, length(prompt) + 1, caches1)

          {:ok, m1} = GPU.memory_info()

          # Only embed_dec_fn (h0) + lm_dec_fn (next_tok) allocate; 0 allocs across all 4 layers
          assert m1.alloc_seq - m0.alloc_seq == 2
          assert Metal4Plan.bridge_info().fallback_count == fb0
        after
          File.rm_rf!(tmp_dir)
        end
      end
    end
  end
end
