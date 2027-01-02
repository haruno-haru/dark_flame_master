unless Code.ensure_loaded?(Benchmarks.LLM.Safetensors) do
  Code.require_file("../benchmarks/llm/safetensors.ex", __DIR__)
end

unless Code.ensure_loaded?(DarkFlameMaster.Benchmarks.LLM.Qwen4) do
  Code.require_file("../benchmarks/llm/qwen4.ex", __DIR__)
end

unless Code.ensure_loaded?(DarkFlameMaster.Benchmarks.LLM.Qwen4Bench) do
  Code.require_file("../benchmarks/llm/qwen4_bench.exs", __DIR__)
end

defmodule DarkFlameMaster.MemoryPolicyTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.{GPU, MemoryPolicy}

  alias DarkFlameMaster.MemoryPolicy.{
    ExecutionPlan,
    FitError,
    FitPlanner,
    HostCaps,
    ModelFootprint
  }

  alias DarkFlameMaster.Benchmarks.LLM.{Qwen4, Qwen4Bench}
  alias DarkFlameMaster.Benchmarks.LLM.Qwen4.{MemoryPlanner, PLE}

  @mib 1_048_576
  @gib 1_073_741_824

  defp nil_fn(_), do: nil
  defp pure_ctx(extra \\ []), do: Keyword.merge([env_fn: &nil_fn/1, app_env_fn: &nil_fn/1], extra)
  defp resolve_p!(opts, caps, extra \\ []), do: MemoryPolicy.resolve!(opts, caps, pure_ctx(extra))

  defp caps_metal(name, gib, rws, cores) do
    HostCaps.new(
      api: :metal,
      device_name: name,
      unified_memory?: true,
      host_wrap?: true,
      device_total_bytes: gib * @gib,
      host_ram_total_bytes: gib * @gib,
      recommended_working_set_bytes: rws,
      gpu_core_count: cores,
      page_size_bytes: 16_384
    )
  end

  defp caps_m6_24g, do: caps_metal("Apple M6", 24, 19_069_665_280, 12)
  defp caps_m5_max_48g, do: caps_metal("Apple M5 Max", 48, 36 * @gib, 40)
  defp caps_ultra_512g, do: caps_metal("Apple Ultra 512G", 512, 384 * @gib, 80)

  defp caps_sbc(gib) do
    HostCaps.new(
      api: :cpu,
      device_name: "ARM64 SBC #{gib}G",
      unified_memory?: true,
      host_wrap?: false,
      device_total_bytes: gib * @gib,
      host_ram_total_bytes: gib * @gib,
      page_size_bytes: 4_096
    )
  end

  defp caps_cuda_24g do
    HostCaps.new(
      api: :cuda,
      device_name: "Discrete CUDA 24G",
      unified_memory?: false,
      host_wrap?: false,
      device_total_bytes: 24 * @gib,
      host_ram_total_bytes: 64 * @gib,
      page_size_bytes: 4_096
    )
  end

  defp qwen4_4bit_fp(opts \\ []) do
    per_layer = 452_500_000
    per_exp = div(per_layer, 256)

    ModelFootprint.new(
      Keyword.merge(
        [
          model_name: "Qwen4-35B-A3B-4bit",
          num_layers: 40,
          non_expert_weight_bytes: 1_800_000_000,
          ple_weight_bytes: 11_520_258_048,
          ple_requires_offload?: false,
          moe_layer_bytes: Map.new(0..39, &{&1, per_layer}),
          superblock_groups: Enum.chunk_every(0..39, 4),
          moe_slot_overhead_fn: fn c ->
            pre = min(c * 8, 256)
            16 * per_exp + if(pre > 8, do: 2 * pre * per_exp, else: 0)
          end,
          shortlist_bytes: 158_924_800,
          shortlist_supported?: true,
          fixed_state_bytes: 64_500_000,
          kv_bytes_per_token_fn: fn _ -> 25_600 end,
          prefill_scratch_fn: fn c -> c * 116 * 1024 + @mib end,
          default_max_seq: 2048,
          min_max_seq: 128
        ],
        opts
      )
    )
  end

  defp write_st!(path, entries) do
    {hdr, sz} =
      Enum.reduce(entries, {%{}, 0}, fn {k, sh, bytes}, {acc, off} ->
        {Map.put(acc, k, %{"dtype" => "U32", "shape" => sh, "data_offsets" => [off, off + bytes]}),
         off + bytes}
      end)

    hdr_bin = IO.iodata_to_binary(:json.encode(hdr))

    File.write!(
      path,
      <<byte_size(hdr_bin)::little-unsigned-64, hdr_bin::binary, 0::size(sz * 8)>>
    )

    8 + byte_size(hdr_bin)
  end

  defp write_synth_qwen4!(dir, ple_store?) do
    File.mkdir_p!(dir)

    text_cfg =
      Map.merge(
        %{
          "hidden_size" => 128,
          "num_hidden_layers" => 4,
          "layer_types" => ~w(linear_attention linear_attention linear_attention full_attention),
          "hc_count" => 2,
          "hc_lowrank" => 64,
          "vocab_size" => 128,
          "eos_token_id" => 2,
          "output_gate_type" => "sigmoid",
          "linear_num_key_heads" => 1,
          "linear_num_value_heads" => 2,
          "linear_key_head_dim" => 64,
          "linear_value_head_dim" => 64,
          "linear_conv_kernel_dim" => 4,
          "num_attention_heads" => 2,
          "num_key_value_heads" => 1,
          "head_dim" => 64,
          "partial_rotary_factor" => 0.25,
          "rope_parameters" => %{"rope_theta" => 10_000.0},
          "indexer_n_heads" => 1,
          "indexer_kv_heads" => 1,
          "indexer_head_dim" => 64,
          "indexer_budget" => 16,
          "indexer_compress_ratio" => 4,
          "num_experts" => 4,
          "num_experts_per_tok" => 2,
          "moe_intermediate_size" => 128,
          "shared_expert_intermediate_size" => 128,
          "ple_layer_ids" => [2],
          "ple_embed_dim" => 256,
          "ple_conv_kernel_size" => 4,
          "ngram_size" => 3,
          "heads_per_ngram" => 2,
          "ngram_vocab_size_base" => 17
        },
        if(ple_store?,
          do: %{"ple_storage" => %{"manifest" => "ple-store.json", "cache_rows" => 0}},
          else: %{}
        )
      )

    cfg = %{
      "model_type" => "qwen4_moe",
      "quantization" => %{"bits" => 4, "group_size" => 64, "mode" => "affine"},
      "text_config" => text_cfg
    }

    File.write!(Path.join(dir, "config.json"), IO.iodata_to_binary(:json.encode(cfg)))

    moe_entries =
      for i <- 0..3, p <- ~w(gate_proj up_proj down_proj) do
        {"model.layers.#{i}.mlp.switch_mlp.#{p}.weight", [4, 128, 16], 32_768}
      end

    ple_entries =
      if ple_store?,
        do: [],
        else: [{"model.layers.1.ple.ple_embedding.ngram_embedding.0.weight", [1024, 8], 32_768}]

    write_st!(
      Path.join(dir, "model.safetensors"),
      [{"model.embed_tokens.weight", [128, 16], 8192}, {"lm_head.weight", [128, 16], 8192}] ++
        moe_entries ++ ple_entries
    )

    if ple_store? do
      off = write_st!(Path.join(dir, "ple-shard.safetensors"), [{"ple.weight", [100, 8], 3200}])
      ref = %{"file" => "ple-shard.safetensors", "offset" => off}

      manifest = %{
        "version" => 2,
        "source_root" => ".",
        "layout" => "safetensors_ranges",
        "row_width" => 64,
        "row_count" => 100,
        "quantization" => %{"bits" => 4, "group_size" => 64, "mode" => "affine"},
        "shards" => [
          %{
            "row_start" => 0,
            "row_count" => 100,
            "weight" => ref,
            "scales" => ref,
            "biases" => ref
          }
        ]
      }

      File.write!(Path.join(dir, "ple-store.json"), IO.iodata_to_binary(:json.encode(manifest)))
    end

    dir
  end

  describe "byte-size parser and option validation" do
    test "parses integers, unit tuples, atoms, and case-insensitive strings" do
      cases = [
        {4096, [], {:ok, 4096}},
        {0, [allow_zero: true], {:ok, 0}},
        {:auto, [], {:ok, :auto}},
        {:unlimited, [], {:ok, :unlimited}},
        {{:gb, 64}, [], {:ok, 64_000_000_000}},
        {{:gib, 24}, [], {:ok, 24 * @gib}},
        {{:mib, 512}, [], {:ok, 512 * @mib}},
        {{:mb, 500}, [], {:ok, 500_000_000}},
        {{:b, 1024}, [], {:ok, 1024}},
        {"64GB", [], {:ok, 64_000_000_000}},
        {" 24 GiB ", [], {:ok, 24 * @gib}},
        {"512mib", [], {:ok, 512 * @mib}},
        {"1.5GiB", [], {:ok, round(1.5 * @gib)}},
        {"AUTO", [], {:ok, :auto}},
        {"unlimited", [], {:ok, :unlimited}}
      ]

      for {input, opts, expected} <- cases do
        assert MemoryPolicy.parse_bytes(input, opts) == expected
      end
    end

    test "rejects malformed byte specs, unknown options, and invalid envelopes" do
      for bad <- [0, -10, {:gib, -2}, {:pb, 1}, "", "64XB", "64GBfoo"] do
        assert {:error, _} = MemoryPolicy.parse_bytes(bad)
      end

      caps = caps_m6_24g()

      for bad_opts <- [
            [unknown_key: 1],
            [profile: :turbo],
            [overflow: :ignore],
            [memory_budget: "0GB"],
            [expert_offload: [1, 1]],
            [memory_budget: {:gb, 16}, vram_budget: {:gb, 24}],
            [memory_budget: {:gb, 16}, host_ram_budget: {:gb, 20}]
          ] do
        assert {:error, _} = MemoryPolicy.resolve(bad_opts, caps, pure_ctx())
      end
    end
  end

  describe "6-level precedence resolution" do
    test "enforces opt > policy > profile > app_env > os_env > host_caps default" do
      caps = caps_ultra_512g()

      os_env = fn
        "DFM_MEMORY_BUDGET" -> "48GB"
        "DFM_GPU_CACHE_LIMIT" -> "192MiB"
        "DFM_MEMORY_PROFILE" -> "balanced"
        _ -> nil
      end

      app_env = fn
        :memory_budget -> {:gb, 32}
        :gpu_cache_limit -> {:mib, 96}
        :memory_profile -> :balanced
        _ -> nil
      end

      both = [env_fn: os_env, app_env_fn: app_env]

      p_def = resolve_p!([], caps)

      assert {p_def.sources.memory_budget_bytes, p_def.memory_budget_bytes,
              p_def.gpu_cache_limit_bytes} ==
               {:default, div(512 * @gib * 70, 100), 256 * @mib}

      p_os = resolve_p!([], caps, env_fn: os_env)

      assert {p_os.memory_budget_bytes, p_os.sources.memory_budget_bytes} ==
               {48_000_000_000, :os_env}

      assert {p_os.gpu_cache_limit_bytes, p_os.profile} == {192 * @mib, :balanced}

      p_app = resolve_p!([], caps, both)

      assert {p_app.memory_budget_bytes, p_app.sources.memory_budget_bytes} ==
               {32_000_000_000, :app_env}

      assert {p_app.gpu_cache_limit_bytes, p_app.sources.gpu_cache_limit_bytes} ==
               {96 * @mib, :app_env}

      p_prof = resolve_p!([profile: :low_memory], caps, both)

      assert {p_prof.profile, p_prof.gpu_cache_limit_bytes, p_prof.sources.gpu_cache_limit_bytes} ==
               {:low_memory, 0, :profile}

      assert p_prof.overrides.ple_offload == true and p_prof.overrides.lm_head_shortlist == :off

      assert p_prof.overrides.prefill_chunk_size == 256 and
               p_prof.overrides.prefault_weights == false

      assert p_prof.memory_budget_bytes == 32_000_000_000

      base = resolve_p!([memory_budget: {:gb, 24}, gpu_cache_limit: {:mib, 64}], caps)
      p_pol = resolve_p!([policy: base, profile: :low_memory], caps, both)

      assert {p_pol.memory_budget_bytes, p_pol.sources.memory_budget_bytes} ==
               {24_000_000_000, :policy}

      assert {p_pol.gpu_cache_limit_bytes, p_pol.sources.gpu_cache_limit_bytes} ==
               {64 * @mib, :policy}

      p_opt =
        resolve_p!(
          [policy: base, memory_budget: {:gb, 16}, gpu_cache_limit: {:mib, 32}],
          caps,
          both
        )

      assert {p_opt.memory_budget_bytes, p_opt.sources.memory_budget_bytes} ==
               {16_000_000_000, :opt}

      assert {p_opt.gpu_cache_limit_bytes, p_opt.sources.gpu_cache_limit_bytes} ==
               {32 * @mib, :opt}
    end

    test "supports legacy DFM_GPU_MEMORY_LIMIT including 0 as unlimited" do
      caps = caps_cuda_24g()

      p1 = resolve_p!([], caps, env_fn: &if(&1 == "DFM_GPU_MEMORY_LIMIT", do: "16000000000"))
      assert {p1.vram_budget_bytes, p1.sources.vram_budget_bytes} == {16_000_000_000, :os_env}

      p2 = resolve_p!([], caps, env_fn: &if(&1 == "DFM_GPU_MEMORY_LIMIT", do: "0"))
      assert p2.vram_budget_bytes == :unlimited
    end
  end

  describe "GPU default idle cache cap and apply_to_gpu" do
    test "caps default idle cache_limit at min(mem_limit / 8, 512 MiB)" do
      assert GPU.default_cache_limit_bytes(358 * @gib) == 512 * @mib
      assert GPU.default_cache_limit_bytes(34 * @gib) == 512 * @mib
      assert GPU.default_cache_limit_bytes(2_800 * @mib) == 350 * @mib
      assert GPU.default_cache_limit_bytes(0) == 256 * @mib
    end

    test "apply_to_gpu/2 and restore_gpu_limits/2 round-trip cleanly on live GPU" do
      case GPU.memory_info() do
        {:ok, orig} ->
          pol =
            resolve_p!(
              [
                memory_budget: {:gb, 12},
                gpu_cache_limit: {:mib, 32},
                residency_cap: {:mib, 64},
                scratch_cap: {:mib, 8}
              ],
              HostCaps.detect!()
            )

          try do
            assert {:ok, applied} = MemoryPolicy.apply_to_gpu(pol)

            assert {applied.cache_limit, applied.memory_limit, applied.residency_cap_bytes,
                    applied.scratch_cap_bytes} ==
                     {32 * @mib, MemoryPolicy.effective_gpu_limit_bytes(pol), 64 * @mib, 8 * @mib}

            assert {:ok, live} = GPU.memory_info()

            assert {live.memory_limit, live.cache_limit, live.residency_cap_bytes,
                    live.scratch_cap_bytes} ==
                     {applied.memory_limit, 32 * @mib, 64 * @mib, 8 * @mib}

            if GPU.metal4_bridge_info().context_ready do
              assert GPU.metal4_bridge_info().residency_cap_bytes == 64 * @mib
            end

            assert :ok = MemoryPolicy.restore_gpu_limits(applied)
            assert {:ok, restored} = GPU.memory_info()

            assert {restored.memory_limit, restored.cache_limit, restored.residency_cap_bytes,
                    restored.scratch_cap_bytes} ==
                     {orig.memory_limit, orig.cache_limit, orig.residency_cap_bytes,
                      orig.scratch_cap_bytes}
          after
            :ok =
              MemoryPolicy.restore_gpu_limits({
                orig.memory_limit,
                orig.cache_limit,
                orig.residency_cap_bytes,
                orig.scratch_cap_bytes
              })
          end

        {:error, _} ->
          assert :ok == GPU.set_residency_cap(0)
          assert :ok == GPU.set_scratch_cap(0)
      end
    end
  end

  describe "FitPlanner multi-machine scenarios" do
    test "512 GB host explicitly capped to 64 GB, 24 GB, and 16 GB strictly obeys the process cap" do
      caps = caps_ultra_512g()
      fp = qwen4_4bit_fp()

      assert {:ok, p64} =
               FitPlanner.plan(fp, resolve_p!([memory_budget: "64GB"], caps), host_caps: caps)

      assert {p64.placement, p64.ple_offload?, p64.expert_offload_layers, p64.lm_head_shortlist,
              p64.prefill_chunk_size} ==
               {:resident, false, [], :q2_top64, 1024}

      assert p64.total_committed_bytes <= 64_000_000_000 and p64.warnings == []

      assert {:ok, p24} =
               FitPlanner.plan(fp, resolve_p!([memory_budget: "24GB"], caps), host_caps: caps)

      assert {p24.placement, p24.ple_offload?, p24.expert_offload_layers, p24.lm_head_shortlist} ==
               {:ple_offload, true, [], :q2_top64}

      assert p24.total_committed_bytes <= 24_000_000_000

      assert {:ok, p16} =
               FitPlanner.plan(fp, resolve_p!([memory_budget: "16GB"], caps), host_caps: caps)

      assert p16.placement == :partial_moe_offload and p16.ple_offload?
      assert List.last(p16.expert_offload_layers) == 39 and p16.gpu_expert_slots_bytes > 0
      assert p16.total_committed_bytes <= 16_000_000_000
    end

    test "24 GB M6 UMA auto-plans PLE offload, headroom, and Q2 shortlist for 3-bit MLX-24GB" do
      caps = caps_m6_24g()

      fp_3b =
        qwen4_4bit_fp(
          model_name: "Qwen4-35B-A3B-MLX-24GB",
          non_expert_weight_bytes: 2_234_156_440,
          ple_requires_offload?: true,
          moe_layer_bytes: Map.new(0..39, &{&1, 327_155_712})
        )

      pol = resolve_p!([], caps)
      assert {:ok, plan} = FitPlanner.plan(fp_3b, pol, host_caps: caps)

      assert {plan.ple_offload?, plan.expert_offload_layers, plan.lm_head_shortlist,
              plan.headroom_bytes} ==
               {true, [], :q2_top64, @gib}

      assert plan.total_committed_bytes <= pol.memory_budget_bytes
    end

    test "48 GB M5 Max UMA runs 4-bit Qwen4 resident by default and offloads PLE under 22 GB cap" do
      caps = caps_m5_max_48g()
      fp = qwen4_4bit_fp()

      assert {:ok, p_auto} = FitPlanner.plan(fp, resolve_p!([], caps), host_caps: caps)

      assert {p_auto.placement, p_auto.ple_offload?, p_auto.expert_offload_layers,
              p_auto.lm_head_shortlist} ==
               {:resident, false, [], :q2_top64}

      assert {:ok, p_22g} =
               FitPlanner.plan(fp, resolve_p!([memory_budget: "22GB"], caps), host_caps: caps)

      assert {p_22g.placement, p_22g.ple_offload?, p_22g.expert_offload_layers} ==
               {:ple_offload, true, []}

      assert p_22g.total_committed_bytes <= 22_000_000_000
    end

    test "4-8 GB SBC handles heavy/full offload on 5-8 GB and fails closed on 4 GB for 35B Qwen4" do
      fp = qwen4_4bit_fp()

      pol8 = resolve_p!([], caps_sbc(8))
      assert {:ok, p8} = FitPlanner.plan(fp, pol8, host_caps: caps_sbc(8))
      assert p8.placement in [:partial_moe_offload, :full_moe_offload] and p8.ple_offload?
      assert length(p8.expert_offload_layers) >= 32 and p8.lm_head_shortlist == :off
      assert p8.total_committed_bytes <= pol8.memory_budget_bytes

      pol5 = resolve_p!([], caps_sbc(5))
      assert {:ok, p5} = FitPlanner.plan(fp, pol5, host_caps: caps_sbc(5))

      assert {p5.placement, p5.ple_offload?, length(p5.expert_offload_layers),
              p5.lm_head_shortlist} ==
               {:full_moe_offload, true, 40, :off}

      assert p5.total_committed_bytes <= pol5.memory_budget_bytes

      pol4 = resolve_p!([], caps_sbc(4))
      assert {:error, %FitError{} = err} = FitPlanner.plan(fp, pol4, host_caps: caps_sbc(4))
      assert err.deficit_bytes > 0 and err.suggestions != []
      assert FitPlanner.explain(err) =~ "Memory Policy Fit FAILED"
    end

    test "discrete 24 GB CUDA + 64 GB host RAM enforces split VRAM and host envelopes independently" do
      caps = caps_cuda_24g()
      pol = resolve_p!([], caps)

      assert {pol.unified_memory?, pol.memory_budget_bytes, pol.vram_budget_bytes} ==
               {false, nil, div(24 * @gib * 85, 100)}

      assert pol.host_ram_budget_bytes > 30 * @gib

      assert {:ok, plan} =
               FitPlanner.plan(qwen4_4bit_fp(shortlist_supported?: false), pol, host_caps: caps)

      assert plan.ple_offload?
      assert plan.total_gpu_bytes + plan.headroom_bytes <= pol.vram_budget_bytes
      assert plan.total_host_cache_bytes <= pol.host_ram_budget_bytes

      assert plan.surplus_vram_bytes ==
               pol.vram_budget_bytes - (plan.total_gpu_bytes + plan.headroom_bytes)

      assert FitPlanner.explain(plan) =~ "Discrete split"
    end

    test "selects reverse contiguous block-4 MoE layers and accounts for ExpertSlots overhead" do
      fp =
        ModelFootprint.new(
          model_name: "Synthetic-MoE-12L",
          num_layers: 12,
          non_expert_weight_bytes: 1_000 * @mib,
          moe_layer_bytes: Map.new(0..11, &{&1, 500 * @mib}),
          superblock_groups: [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]],
          moe_slot_overhead_fn: fn _ -> 750 * @mib end
        )

      pol =
        resolve_p!([memory_budget: {:mib, 6600}, headroom: 0, gpu_cache_limit: 0], caps_m6_24g())

      assert {:ok, plan} = FitPlanner.plan(fp, pol)

      assert {plan.expert_offload_layers, plan.gpu_expert_slots_bytes, plan.total_gpu_bytes} ==
               {[9, 10, 11], 750 * @mib, 6250 * @mib}

      assert Enum.all?(0..7, &(&1 not in plan.expert_offload_layers))
    end

    test "respects pinned overrides, fail-closed errors, KV clamp gating, and overflow: :warn" do
      caps = caps_m6_24g()
      fp = qwen4_4bit_fp()

      assert {:error, %FitError{reason: :pinned_overrides_exceed_budget} = err} =
               FitPlanner.plan(fp, resolve_p!([profile: :resident, memory_budget: "24GB"], caps))

      assert Enum.any?(err.suggestions, &String.contains?(&1, "PLE offload"))

      assert {:error, %FitError{reason: :ple_requires_offload}} =
               FitPlanner.plan(
                 qwen4_4bit_fp(ple_requires_offload?: true),
                 resolve_p!([ple_offload: false, memory_budget: "64GB"], caps)
               )

      kv_fp =
        ModelFootprint.new(
          model_name: "KV-Bound",
          non_expert_weight_bytes: 1_000 * @mib,
          kv_bytes_per_token_fn: fn _ -> @mib end,
          default_max_seq: 4096,
          min_max_seq: 128
        )

      base_kv = [memory_budget: {:mib, 2048}, headroom: 0, gpu_cache_limit: 0, max_seq: 4096]

      assert {:error, %FitError{reason: :pinned_overrides_exceed_budget}} =
               FitPlanner.plan(kv_fp, resolve_p!(base_kv, caps))

      assert {:ok, clamped} =
               FitPlanner.plan(kv_fp, resolve_p!(base_kv ++ [allow_kv_clamp: true], caps))

      assert clamped.max_seq in 128..1024

      assert {:ok, %ExecutionPlan{warnings: warns}} =
               FitPlanner.plan(kv_fp, resolve_p!(base_kv ++ [overflow: :warn], caps))

      assert Enum.any?(warns, &String.contains?(&1, "overflow: :warn"))
    end
  end

  describe "Qwen4 header-only adapter and CLI dry-run" do
    test "builds header-only footprints for legacy and ple-store checkpoints and runs CLI --dry-run" do
      tmp_root = Path.join(System.tmp_dir!(), "dfm_mempol_#{System.unique_integer([:positive])}")
      legacy_dir = write_synth_qwen4!(Path.join(tmp_root, "legacy"), false)
      store_dir = write_synth_qwen4!(Path.join(tmp_root, "ple_store"), true)

      try do
        fp_leg = MemoryPlanner.footprint(legacy_dir, metal4_available: false)

        assert {fp_leg.num_layers, fp_leg.ple_requires_offload?, fp_leg.ple_weight_bytes,
                map_size(fp_leg.moe_layer_bytes)} ==
                 {4, false, 32_768, 4}

        assert fp_leg.superblock_groups == [[0, 1, 2, 3]]

        fp_st = MemoryPlanner.footprint(store_dir, metal4_available: false)
        assert fp_st.ple_requires_offload? and fp_st.ple_weight_bytes > 0

        cfg = Qwen4.read_config!(legacy_dir)
        fake_store = %{total_bytes: 500 * @mib}
        tight = resolve_p!([memory_budget: {:mib, 256}, headroom: 0], caps_m5_max_48g())
        wide = resolve_p!([memory_budget: {:gib, 4}, headroom: 0], caps_m5_max_48g())

        assert PLE.resolve_effective_ple_offload!(
                 [memory_policy: tight],
                 cfg,
                 fake_store,
                 :legacy_tables,
                 48 * @gib
               ) == {true, 256}

        assert PLE.resolve_effective_ple_offload!(
                 [memory_policy: wide],
                 cfg,
                 fake_store,
                 :legacy_tables,
                 48 * @gib
               ) == {false, 0}

        out =
          ExUnit.CaptureIO.capture_io(fn ->
            assert :ok =
                     Qwen4Bench.main([
                       "--model-dir",
                       store_dir,
                       "--memory-budget",
                       "8GB",
                       "--dry-run"
                     ])
          end)

        assert out =~ "Memory Policy Plan" and out =~ "PLE=offloaded"

        ExUnit.CaptureIO.capture_io(fn ->
          assert_raise FitError, fn ->
            Qwen4Bench.main(["--model-dir", store_dir, "--memory-budget", "1MB", "--dry-run"])
          end
        end)
      after
        File.rm_rf!(tmp_root)
      end
    end

    test "live --dry-run on local Qwen4-35B-A3B-MLX-24GB checkpoint (when present)" do
      model_dir = "/Users/haru/models/Qwen4-35B-A3B-MLX-24GB"

      if File.dir?(model_dir) do
        out_18 =
          ExUnit.CaptureIO.capture_io(fn ->
            assert :ok =
                     Qwen4Bench.main([
                       "--model-dir",
                       model_dir,
                       "--memory-budget",
                       "18GB",
                       "--dry-run"
                     ])
          end)

        assert out_18 =~ "Memory Policy Plan (Qwen4-35B-A3B-MLX-24GB)"
        assert out_18 =~ "PLE=offloaded" and out_18 =~ "MoE=0/40 offloaded"

        out_14 =
          ExUnit.CaptureIO.capture_io(fn ->
            assert :ok =
                     Qwen4Bench.main([
                       "--model-dir",
                       model_dir,
                       "--memory-budget",
                       "14GB",
                       "--dry-run"
                     ])
          end)

        assert out_14 =~ "placement=partial_moe_offload" and out_14 =~ "ExpertSlots"
      end
    end
  end
end
