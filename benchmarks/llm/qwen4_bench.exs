Code.require_file("safetensors.ex", __DIR__)
Code.require_file("qwen4.ex", __DIR__)

defmodule DarkFlameMaster.Benchmarks.LLM.Qwen4Bench do
  @moduledoc false

  alias Benchmarks.LLM.Safetensors
  alias DarkFlameMaster.{GPU, MemoryPolicy, Metal4Plan, Pftrace}
  alias DarkFlameMaster.MemoryPolicy.{FitError, FitPlanner, HostCaps}
  alias DarkFlameMaster.Benchmarks.LLM.Qwen4
  alias DarkFlameMaster.Benchmarks.LLM.Qwen4.{MemoryPlanner, PLE}

  def main(argv) do
    argv =
      case argv do
        ["--" | rest] -> rest
        other -> other
      end

    {opts, _, invalid} =
      OptionParser.parse(argv,
        strict: [
          model_dir: :string,
          prompt_len: :integer,
          prompt_lens: :string,
          gen_tokens: :integer,
          max_seq: :integer,
          block_layers: :integer,
          runs: :integer,
          parity: :boolean,
          parity_ref: :string,
          profile: :boolean,
          sync_mode: :string,
          gpu_memory_limit_gb: :float,
          show_all_tokens: :boolean,
          ple_mode: :string,
          ple_offload: :boolean,
          ple_cache_mib: :integer,
          expert_offload: :string,
          expert_cache_mib: :integer,
          expert_io_threads: :integer,
          speculative_mode: :string,
          draft_len: :integer,
          tree_nodes: :integer,
          lm_head_shortlist: :string,
          prefault: :boolean,
          pftrace: :string,
          memory_budget: :string,
          vram_budget: :string,
          host_ram_budget: :string,
          memory_profile: :string,
          dry_run: :boolean
        ]
      )

    if invalid != [] do
      raise ArgumentError, "unknown options: #{inspect(invalid)}"
    end

    gen_tokens = Keyword.get(opts, :gen_tokens, 128)
    max_seq = Keyword.get(opts, :max_seq, 2048)
    block_layers = Keyword.get(opts, :block_layers, 4)
    runs = Keyword.get(opts, :runs, 3)
    parity? = Keyword.get(opts, :parity, false)
    parity_ref = Keyword.get(opts, :parity_ref)
    profile? = Keyword.get(opts, :profile, false)
    sync_mode = Keyword.get(opts, :sync_mode, "both")
    show_all? = Keyword.get(opts, :show_all_tokens, false)
    spec_mode = resolve_speculative_mode!(Keyword.get(opts, :speculative_mode, "none"))
    draft_len = Keyword.get(opts, :draft_len, 7)
    tree_nodes = Keyword.get(opts, :tree_nodes, 12)
    pftrace_path = Keyword.get(opts, :pftrace)
    ple_mode = resolve_ple_mode!(Keyword.get(opts, :ple_mode))
    ple_offload_opt = Keyword.get(opts, :ple_offload)
    ple_cache_opt = Keyword.get(opts, :ple_cache_mib)
    expert_offload_opt = resolve_expert_offload!(Keyword.get(opts, :expert_offload))
    expert_cache_opt = Keyword.get(opts, :expert_cache_mib)
    expert_io_threads_opt = Keyword.get(opts, :expert_io_threads)
    lm_head_shortlist_opt = resolve_lm_head_shortlist!(Keyword.get(opts, :lm_head_shortlist))
    prefault_opt = Keyword.get(opts, :prefault)
    memory_budget_opt = Keyword.get(opts, :memory_budget)
    vram_budget_opt = Keyword.get(opts, :vram_budget)
    host_ram_budget_opt = Keyword.get(opts, :host_ram_budget)
    memory_profile_opt = Keyword.get(opts, :memory_profile)
    dry_run? = Keyword.get(opts, :dry_run, false) == true
    explicit_max_seq? = Keyword.has_key?(opts, :max_seq)

    if ple_mode == nil and (ple_offload_opt != nil or ple_cache_opt != nil) do
      _ = Qwen4.resolve_ple_offload_opts!(ple_offload_opt, ple_cache_opt)
    end

    if gen_tokens < 1, do: raise(ArgumentError, "--gen-tokens must be >= 1, got #{gen_tokens}")
    if runs < 1, do: raise(ArgumentError, "--runs must be >= 1, got #{runs}")
    if max_seq < 2, do: raise(ArgumentError, "--max-seq must be >= 2, got #{max_seq}")
    if block_layers not in [1, 4], do: raise(ArgumentError, "--block-layers must be 1 or 4")

    if draft_len < 1 or draft_len > 15 do
      raise ArgumentError, "--draft-len must be in 1..15, got #{draft_len}"
    end

    if tree_nodes < 2 or tree_nodes > 16 do
      raise ArgumentError, "--tree-nodes must be in 2..16, got #{tree_nodes}"
    end

    spec_opts =
      if spec_mode != :none do
        [speculative_mode: spec_mode, draft_len: draft_len, tree_nodes: tree_nodes]
      else
        []
      end

    sync_modes = resolve_sync_modes!(sync_mode)

    prompt_lens =
      cond do
        is_binary(opts[:prompt_lens]) ->
          opts[:prompt_lens] |> String.split(",", trim: true) |> Enum.map(&String.to_integer/1)

        is_integer(opts[:prompt_len]) ->
          [opts[:prompt_len]]

        true ->
          [128, 512]
      end

    repo_id = Qwen4.default_repo_id()
    model_dir = Safetensors.resolve_hf_model_dir!(repo_id, model_dir: opts[:model_dir])
    cfg = Qwen4.read_config!(model_dir)

    if parity? do
      ref_early = load_parity_ref!(parity_ref)

      _ =
        build_parity_cases!(
          ref_early,
          max_seq,
          gen_tokens,
          cfg.indexer_budget,
          parity_probe_keys(cfg)
        )
    end

    decoder =
      cond do
        dry_run? ->
          nil

        parity? ->
          fn -> load_optional_decoder(model_dir) end

        not profile? and gen_tokens > 1 ->
          Safetensors.load_decoder!(model_dir)

        true ->
          nil
      end

    IO.puts("======================================================================")
    IO.puts("DarkFlameMaster Qwen4-35B-A3B (#{format_quant_banner(cfg)}, Metal 4 native)")
    IO.puts("======================================================================")
    IO.puts("Model dir     : #{Path.basename(model_dir)} (#{repo_id})")

    gdn_count = Enum.count(cfg.layer_types, &(&1 == :linear_attention))
    qsa_count = Enum.count(cfg.layer_types, &(&1 == :full_attention))

    IO.puts(
      "Config        : #{cfg.num_hidden_layers}L (#{gdn_count} GDN + #{qsa_count} QSA + PLE@L#{inspect(cfg.ple_layer_ids)}), " <>
        "H=#{cfg.hidden_size}, HC=#{cfg.hc_count}x#{cfg.hidden_size}, " <>
        "E=#{cfg.num_experts}/top#{cfg.num_experts_per_tok}, D_qsa=#{cfg.head_dim} (rot=#{cfg.rotary_dim})"
    )

    spec_str =
      case spec_mode do
        :none -> ""
        :prompt_lookup -> " | spec=prompt_lookup(K=#{draft_len}, M=#{draft_len + 1})"
        :tree_lookup -> " | spec=tree_lookup(K=#{draft_len}, M=#{tree_nodes})"
        :draft_ahead -> " | spec=draft_ahead(K=#{draft_len}, M=#{tree_nodes})"
      end

    has_memory_policy_flags? =
      dry_run? or memory_budget_opt != nil or vram_budget_opt != nil or
        host_ram_budget_opt != nil or memory_profile_opt != nil

    {planned_exec, max_seq} =
      if has_memory_policy_flags? do
        host_caps = HostCaps.detect!()

        policy_opts =
          []
          |> maybe_put_opt(:memory_budget, memory_budget_opt)
          |> maybe_put_opt(:vram_budget, vram_budget_opt)
          |> maybe_put_opt(:host_ram_budget, host_ram_budget_opt)
          |> maybe_put_opt(:profile, memory_profile_opt)
          |> then(fn po ->
            case Keyword.get(opts, :gpu_memory_limit_gb) do
              nil -> po
              gb -> Keyword.put_new(po, :vram_budget, trunc(gb * 1_000_000_000))
            end
          end)
          |> maybe_put_opt(
            :ple_offload,
            case ple_mode do
              :offload -> true
              :gpu -> false
              :auto -> :auto
              nil -> ple_offload_opt
            end
          )
          |> maybe_put_opt(:ple_cache_mib, ple_cache_opt)
          |> maybe_put_opt(:expert_offload, expert_offload_opt)
          |> maybe_put_opt(:expert_cache_mib, expert_cache_opt)
          |> maybe_put_opt(:expert_io_threads, expert_io_threads_opt)
          |> maybe_put_opt(:lm_head_shortlist, lm_head_shortlist_opt)
          |> maybe_put_opt(:prefault_weights, prefault_opt)
          |> maybe_put_opt(:max_seq, if(explicit_max_seq?, do: max_seq, else: nil))

        policy = MemoryPolicy.resolve!(policy_opts, host_caps)

        fp_opts =
          [
            max_seq: max_seq,
            speculative_mode: spec_mode,
            draft_len: draft_len,
            tree_nodes: tree_nodes,
            metal4_available: host_caps.api == :metal and Metal4Plan.bridge_enabled?()
          ]

        fp = MemoryPlanner.footprint(model_dir, fp_opts)
        plan_res = FitPlanner.plan(fp, policy, host_caps: host_caps)
        IO.puts(FitPlanner.explain(plan_res))

        case plan_res do
          {:ok, plan} ->
            {plan, plan.max_seq}

          {:error, %FitError{} = err} ->
            raise err
        end
      else
        {nil, max_seq}
      end

    if dry_run? do
      :ok
    else
      run_live_benchmark(
        model_dir,
        cfg,
        decoder,
        opts,
        max_seq,
        gen_tokens,
        block_layers,
        runs,
        parity?,
        parity_ref,
        profile?,
        sync_modes,
        show_all?,
        spec_mode,
        spec_opts,
        spec_str,
        draft_len,
        tree_nodes,
        prompt_lens,
        pftrace_path,
        ple_mode,
        ple_offload_opt,
        ple_cache_opt,
        expert_offload_opt,
        expert_cache_opt,
        expert_io_threads_opt,
        lm_head_shortlist_opt,
        prefault_opt,
        planned_exec
      )
    end
  end

  defp maybe_put_opt(acc, _key, nil), do: acc
  defp maybe_put_opt(acc, key, val), do: Keyword.put(acc, key, val)

  defp run_live_benchmark(
         model_dir,
         _cfg,
         decoder,
         opts,
         max_seq,
         gen_tokens,
         block_layers,
         runs,
         parity?,
         parity_ref,
         profile?,
         sync_modes,
         show_all?,
         spec_mode,
         spec_opts,
         spec_str,
         draft_len,
         tree_nodes,
         prompt_lens,
         pftrace_path,
         ple_mode,
         ple_offload_opt,
         ple_cache_opt,
         expert_offload_opt,
         expert_cache_opt,
         expert_io_threads_opt,
         lm_head_shortlist_opt,
         prefault_opt,
         planned_exec
       ) do
    load_opts =
      if planned_exec != nil do
        MemoryPlanner.plan_to_load_opts(planned_exec)
      else
        case Keyword.get(opts, :gpu_memory_limit_gb) do
          nil -> []
          gb -> [gpu_memory_limit: trunc(gb * 1_000_000_000)]
        end
        |> then(fn lo ->
          lo = if ple_mode != nil, do: Keyword.put(lo, :ple_mode, ple_mode), else: lo

          lo =
            if ple_offload_opt != nil,
              do: Keyword.put(lo, :ple_offload, ple_offload_opt),
              else: lo

          lo =
            if ple_cache_opt != nil, do: Keyword.put(lo, :ple_cache_mib, ple_cache_opt), else: lo

          lo =
            if expert_offload_opt != nil,
              do: Keyword.put(lo, :expert_offload, expert_offload_opt),
              else: lo

          lo =
            if expert_cache_opt != nil,
              do: Keyword.put(lo, :expert_cache_mib, expert_cache_opt),
              else: lo

          lo =
            if expert_io_threads_opt != nil,
              do: Keyword.put(lo, :expert_io_threads, expert_io_threads_opt),
              else: lo

          lo =
            if lm_head_shortlist_opt != nil,
              do: Keyword.put(lo, :lm_head_shortlist, lm_head_shortlist_opt),
              else: lo

          if prefault_opt != nil,
            do: Keyword.put(lo, :prefault, prefault_opt),
            else: lo
        end)
      end

    info_opts =
      load_opts
      |> Keyword.put_new(:gpu_memory_limit, Qwen4.default_gpu_memory_limit())
      |> Keyword.put_new(:gpu_cache_limit, 0)

    orig_limits =
      case GPU.memory_info(info_opts) do
        {:ok, info} ->
          {info.memory_limit, info.cache_limit}

        {:error, reason} ->
          raise RuntimeError, "failed to read initial GPU memory_info: #{inspect(reason)}"
      end

    trace =
      if is_binary(pftrace_path) and pftrace_path != "" do
        Pftrace.new(root_name: "DarkFlameMaster Qwen4")
      else
        nil
      end

    try do
      :ok = GPU.reset_peak_memory()

      {model, trace} =
        if trace != nil do
          {trace, life_uuid} = Pftrace.define_track(trace, "Lifecycle")

          Pftrace.span(trace, life_uuid, "load_model", [category: "lifecycle"], fn ->
            Qwen4.load_model!(model_dir, load_opts)
          end)
        else
          {Qwen4.load_model!(model_dir, load_opts), nil}
        end

      try do
        ple_mode_str =
          if model.ple_offload,
            do: "offloaded (TieredTable, cache=#{model.ple_cache_mib} MiB)",
            else: "GPU-resident"

        moe_mode_str =
          if Map.get(model, :expert_offload, false),
            do:
              " | MoE=offloaded (#{length(model.expert_offload_layers)}L, cache=#{model.expert_cache_mib} MiB)",
            else: ""

        shortlist_str =
          case Map.get(model, :lm_head_shortlist_mode, :off) do
            :off ->
              ""

            mode ->
              " | lm_head=#{mode} (#{fmt1(Map.get(model, :lm_head_shortlist_ms, 0.0))} ms)"
          end

        prefault_str =
          case Map.get(model, :prefault_stats) do
            %{pages: pages, buffers: bufs} ->
              " | prefault=#{fmt1(Map.get(model, :prefault_ms, 0.0))} ms (#{bufs} bufs, #{pages} pgs)"

            _ ->
              " | prefault=off"
          end

        IO.puts(
          "Block layers  : #{block_layers} | max_seq=#{max_seq} | gen_tokens=#{gen_tokens} | runs=#{runs} | PLE=#{ple_mode_str}#{moe_mode_str}#{shortlist_str}#{prefault_str}#{spec_str}"
        )

        IO.puts(
          "Load time     : #{fmt1(model.load_ms)} ms (#{fmt2(model.load_ms / 1000.0)} s) | " <>
            "weights=#{fmt3(model.weight_bytes / 1.0e9)} GB (PLE=#{fmt3(model.ple_bytes / 1.0e9)} GB, " <>
            "decode_read=#{fmt3(model.decode_weight_bytes / 1.0e9)} GB)"
        )

        # 1. Audit Metal 4 native plan lowering and strict buffer donation
        audit = Qwen4.audit_plans!(model, max_seq)

        gdn_summary =
          if audit.deltanet != nil,
            do: "GDN=#{audit.deltanet.cmds} cmds/#{audit.deltanet.jit_count} jit",
            else: "GDN=none"

        qsa_summary =
          if audit.qsa != nil,
            do: "QSA=#{audit.qsa.cmds} cmds/#{audit.qsa.jit_count} jit",
            else: "QSA=none"

        ple_summary =
          if audit.ple != nil do
            "PLE=#{audit.ple.cmds} cmds/#{audit.ple.jit_count} jit"
          else
            "PLE=none"
          end

        IO.puts(
          "Plan audit    : PASS (#{gdn_summary}, #{qsa_summary}, #{ple_summary}, " <>
            "LM=#{audit.lm_head.cmds} cmds/#{audit.lm_head.jit_count} jit)"
        )

        # 2. Compile engine (add +32 KV headroom when speculative mode is active)
        effective_max_seq = if spec_mode != :none, do: max_seq + 32, else: max_seq

        engine =
          Qwen4.compile_engine(model, effective_max_seq,
            block_layers: block_layers,
            prefill_lens: if(parity? or profile?, do: [], else: prompt_lens)
          )

        engine =
          if spec_mode != :none do
            spec_m = if spec_mode == :prompt_lookup, do: draft_len + 1, else: tree_nodes
            {_sp, eng} = Qwen4.ensure_speculative_compiled(engine, spec_m)
            eng
          else
            engine
          end

        IO.puts("Compile time  : #{fmt1(engine.compile_ms)} ms")

        # 3. Runtime zero-alloc donation verification across all 40 layers (resident mode)
        if not Map.get(model, :expert_offload, false) do
          verify_zero_alloc_layers!(engine)
        end

        if spec_mode != :none do
          spec_m = if spec_mode == :prompt_lookup, do: draft_len + 1, else: tree_nodes
          verify_zero_alloc_speculative_layers!(engine, spec_m)
        end

        m4_info_before = Metal4Plan.bridge_info()
        fb_before = fetch_fallback_count!(m4_info_before)

        trace =
          cond do
            parity? ->
              _ = run_parity(engine, decoder, parity_ref, gen_tokens, sync_modes)
              trace

            profile? ->
              _ = run_profile(engine, max_seq)
              trace

            true ->
              run_benchmarks(
                engine,
                decoder,
                prompt_lens,
                gen_tokens,
                runs,
                sync_modes,
                show_all?,
                spec_opts,
                trace
              )
          end

        m4_info_after = Metal4Plan.bridge_info()
        fb_after = fetch_fallback_count!(m4_info_after)
        fb_delta = fb_after - fb_before

        if fb_delta != 0 do
          raise "Metal 4 fallback occurred during execution (fallback_count delta=#{fb_delta})"
        end

        {:ok, mem} = GPU.memory_info()

        IO.puts("Metal 4 check : PASS (metal4_native=true, fallback_count=#{fb_after})")

        IO.puts(
          "GPU memory    : live=#{fmt2(mem.live_bytes / 1.0e9)} GB, " <>
            "peak=#{fmt2(mem.peak_bytes / 1.0e9)} GB, " <>
            "pooled=#{fmt2(mem.pooled_bytes / 1.0e9)} GB, " <>
            "device=#{mem.device_name} (#{mem.device_api})"
        )

        if model.ple_offload do
          for {layer_idx, ple_entry} <- Enum.sort_by(model.ple, &elem(&1, 0)) do
            st = Qwen4.ple_tiered_stats(ple_entry)

            IO.puts(
              "PLE@L#{layer_idx + 1} cache : cache=#{fmt2(st.cache_bytes / (1024 * 1024))} / " <>
                "#{fmt2(st.capacity_bytes / (1024 * 1024))} MiB | hits=#{st.hits} misses=#{st.misses} | " <>
                "disk_read=#{fmt2(st.disk_read_bytes / (1024 * 1024))} MiB | fds=#{st.open_fds}"
            )
          end
        end

        if Map.get(model, :expert_offload, false) do
          st = Qwen4.expert_offload_stats(model)

          IO.puts(
            "MoE offload   : #{st.layers}L | cache=#{fmt2(st.cache_bytes / (1024 * 1024))} / " <>
              "#{fmt2(st.capacity_bytes / (1024 * 1024))} MiB | hits=#{st.hits} misses=#{st.misses} | " <>
              "disk_read=#{fmt2(st.disk_read_bytes / (1024 * 1024))} MiB | fds=#{st.open_fds}"
          )
        end

        if trace != nil do
          Pftrace.write!(trace, pftrace_path)
          sz = File.stat!(pftrace_path).size
          IO.puts("Pftrace       : wrote #{pftrace_path} (#{sz} bytes)")
        end
      after
        Qwen4.close_model(model)
      end
    after
      {orig_mem_lim, orig_cache_lim} = orig_limits
      _ = GPU.set_memory_limit(orig_mem_lim)
      _ = GPU.set_cache_limit(orig_cache_lim)
    end
  end

  @doc false
  def verify_zero_alloc_layers!(engine) do
    backend = {DarkFlameMaster.Backend, device: :gpu}
    cfg = engine.model.config
    caches = Qwen4.init_caches(cfg, engine.max_seq, backend: backend)
    tok = Nx.tensor(min(814, cfg.vocab_size - 1), type: :s64) |> Nx.backend_transfer(backend)
    warm_pos_val = if engine.max_seq >= 2, do: min(16, engine.max_seq - 2), else: 0
    warm_pos = Nx.tensor(warm_pos_val, type: :s64) |> Nx.backend_transfer(backend)

    # Warm one decode pass to grow scratch arena once
    {_tok1, caches1} =
      Qwen4.run_decode_step(engine, tok, warm_pos, warm_pos_val, %{caches | pos: warm_pos_val})

    :ok = GPU.sync()

    # Re-read the advanced position from caches1 (clamping only for degenerate max_seq == 1)
    {pos_val, measure_caches} =
      if caches1.pos < engine.max_seq do
        {caches1.pos, caches1}
      else
        {warm_pos_val, %{caches1 | pos: warm_pos_val}}
      end

    pos = Nx.tensor(pos_val, type: :s64) |> Nx.backend_transfer(backend)

    # Check zero allocs across ALL layers (excluding embed + lm_head)
    ids_gpu = Nx.reshape(tok, {1, 1})
    h0 = engine.embed_dec_fn.(ids_gpu, engine.model.embed)
    :ok = GPU.sync()

    {:ok, m0} = GPU.memory_info()

    sparse? = pos_val >= cfg.indexer_budget

    {_h_final, _caches2} =
      Qwen4.run_decode_layers(engine, h0, ids_gpu, pos, sparse?, measure_caches)

    :ok = GPU.sync()
    {:ok, m1} = GPU.memory_info()
    alloc_delta = m1.alloc_seq - m0.alloc_seq

    if alloc_delta != 0 do
      raise "runtime donation check failed: expected 0 GPU allocs across #{cfg.num_hidden_layers}L decode, got #{alloc_delta}"
    end

    IO.puts(
      "Runtime alloc : PASS (0 GPU buffer allocations across all #{cfg.num_hidden_layers} layers, block_layers=#{engine.block_layers})"
    )
  end

  @doc false
  def verify_zero_alloc_speculative_layers!(engine, m) when is_integer(m) and m >= 2 do
    backend = {DarkFlameMaster.Backend, device: :gpu}
    cfg = engine.model.config
    {sp, engine} = Qwen4.ensure_speculative_compiled(engine, m)
    caches = Qwen4.init_caches(cfg, engine.max_seq, backend: backend)
    tapes = Qwen4.init_spec_tapes(cfg, m, backend: backend)

    tokens_m = for i <- 0..(m - 1), do: rem(i + 1, cfg.vocab_size)
    parents_m = [-1 | Enum.map(1..(m - 1), &(&1 - 1))]
    depths_m = Enum.to_list(0..(m - 1))
    masks_m = for i <- 0..(m - 1), do: Bitwise.bsl(1, i + 1) - 1
    warm_pos = 0

    ids_gpu = Nx.tensor([tokens_m], type: :s64) |> Nx.backend_transfer(backend)
    parents_gpu = Nx.tensor(parents_m, type: :s32) |> Nx.backend_transfer(backend)
    pd_gpu = Nx.tensor([warm_pos | depths_m], type: :s32) |> Nx.backend_transfer(backend)
    tm_gpu = Nx.tensor(masks_m, type: :u32) |> Nx.backend_transfer(backend)

    pl_gpu =
      Nx.tensor([2, 0, 1 | List.duplicate(0, m - 2)], type: :s32) |> Nx.backend_transfer(backend)

    # Warm one verify + commit pass to stabilize scratch arena
    h0 = sp.embed_ver_fn.(ids_gpu, Nx.donatable(tapes.h_buf), engine.model.embed)

    {hf, c_ver, t_ver} =
      Qwen4.run_verify_layers(
        engine,
        sp,
        h0,
        ids_gpu,
        parents_gpu,
        pd_gpu,
        tm_gpu,
        caches,
        tapes,
        tokens_m,
        parents_m
      )

    toks_g =
      sp.lm_ver_fn.(
        hf,
        Nx.donatable(t_ver.target_toks_buf),
        engine.model.final_hc,
        engine.model.lm_head
      )

    c_cm =
      Qwen4.run_commit_layers(
        engine,
        sp,
        ids_gpu,
        pd_gpu,
        pl_gpu,
        c_ver,
        t_ver,
        Enum.take(tokens_m, 2)
      )

    t_cm = %{t_ver | target_toks_buf: toks_g}
    :ok = GPU.sync()

    # Measure alloc_seq delta across full embed + verify + lm_head + commit
    {:ok, m0} = GPU.memory_info()
    h1 = sp.embed_ver_fn.(ids_gpu, Nx.donatable(t_cm.h_buf), engine.model.embed)

    {hf1, c_ver1, t_ver1} =
      Qwen4.run_verify_layers(
        engine,
        sp,
        h1,
        ids_gpu,
        parents_gpu,
        pd_gpu,
        tm_gpu,
        c_cm,
        t_cm,
        tokens_m,
        parents_m
      )

    _toks_g1 =
      sp.lm_ver_fn.(
        hf1,
        Nx.donatable(t_ver1.target_toks_buf),
        engine.model.final_hc,
        engine.model.lm_head
      )

    _c_cm1 =
      Qwen4.run_commit_layers(
        engine,
        sp,
        ids_gpu,
        pd_gpu,
        pl_gpu,
        c_ver1,
        t_ver1,
        Enum.take(tokens_m, 2)
      )

    :ok = GPU.sync()
    {:ok, m1} = GPU.memory_info()
    alloc_delta = m1.alloc_seq - m0.alloc_seq

    if alloc_delta != 0 do
      raise "speculative zero-alloc check failed: expected 0 GPU allocs across #{cfg.num_hidden_layers}L verify+commit (M=#{m}), got #{alloc_delta}"
    end

    IO.puts(
      "Spec alloc    : PASS (0 GPU buffer allocations across #{cfg.num_hidden_layers}L verify+commit, M=#{m})"
    )
  end

  defp resolve_ple_mode!(nil), do: nil
  defp resolve_ple_mode!("auto"), do: :auto
  defp resolve_ple_mode!("offload"), do: :offload
  defp resolve_ple_mode!("gpu"), do: :gpu

  defp resolve_ple_mode!(other) do
    raise ArgumentError, "--ple-mode must be auto, offload, or gpu, got #{inspect(other)}"
  end

  defp resolve_expert_offload!(nil), do: nil
  defp resolve_expert_offload!("none"), do: false
  defp resolve_expert_offload!("false"), do: false
  defp resolve_expert_offload!("all"), do: :all
  defp resolve_expert_offload!("true"), do: :all

  defp resolve_expert_offload!(csv) when is_binary(csv) do
    csv
    |> String.split(",", trim: true)
    |> Enum.map(&String.to_integer/1)
  end

  defp resolve_lm_head_shortlist!(nil), do: nil
  defp resolve_lm_head_shortlist!("false"), do: false
  defp resolve_lm_head_shortlist!("none"), do: false
  defp resolve_lm_head_shortlist!("off"), do: false
  defp resolve_lm_head_shortlist!("q2_top64"), do: :q2_top64
  defp resolve_lm_head_shortlist!("q2_top32"), do: :q2_top32
  defp resolve_lm_head_shortlist!("auto"), do: :auto

  defp resolve_lm_head_shortlist!(other) do
    raise ArgumentError,
          "--lm-head-shortlist must be false, none, q2_top64, q2_top32, or auto, got #{inspect(other)}"
  end

  defp format_quant_banner(cfg) do
    overrides = Map.get(cfg, :quant_overrides, %{})

    if map_size(overrides) > 0 do
      all_bits =
        [cfg.bits | Enum.map(Map.values(overrides), & &1.bits)]
        |> Enum.uniq()
        |> Enum.sort()
        |> Enum.map_join("/", &Integer.to_string/1)

      "mixed #{all_bits}-bit #{cfg.quant_mode}"
    else
      "#{cfg.bits}-bit #{cfg.quant_mode}, g=#{cfg.group_size}"
    end
  end

  defp resolve_speculative_mode!("none"), do: :none
  defp resolve_speculative_mode!("prompt_lookup"), do: :prompt_lookup
  defp resolve_speculative_mode!("tree_lookup"), do: :tree_lookup
  defp resolve_speculative_mode!("draft_ahead"), do: :draft_ahead

  defp resolve_speculative_mode!(other) do
    raise ArgumentError,
          "--speculative-mode must be none, prompt_lookup, tree_lookup, or draft_ahead, got #{inspect(other)}"
  end

  @parity_probe_keys [
    "embed",
    "layer_0",
    "after_ple",
    "layer_1",
    "layer_2",
    "layer_3",
    "layer_39",
    "final_mixed"
  ]

  @doc false
  def load_parity_ref!(ref_path) do
    if not is_binary(ref_path) or ref_path == "" do
      raise ArgumentError, "--parity requires --parity-ref <path>"
    end

    if not File.regular?(ref_path) do
      raise ArgumentError, "--parity-ref file does not exist: #{ref_path}"
    end

    ref = ref_path |> File.read!() |> :json.decode()

    if not is_map(ref) do
      raise ArgumentError, "--parity-ref must contain a JSON object: #{ref_path}"
    end

    ref
  end

  @doc false
  def resolve_sync_modes!(sync_mode) do
    case sync_mode do
      mode when mode in ["streaming", :streaming] ->
        [:streaming]

      mode when mode in ["pipelined", :pipelined] ->
        [:pipelined]

      mode when mode in ["both", :both] ->
        [:streaming, :pipelined]

      modes when is_list(modes) and modes != [] ->
        Enum.each(modes, fn m ->
          unless m in [:streaming, :pipelined] do
            raise ArgumentError,
                  "--sync-mode must be streaming, pipelined, or both, got #{inspect(sync_mode)}"
          end
        end)

        Enum.uniq(modes)

      other ->
        raise ArgumentError,
              "--sync-mode must be streaming, pipelined, or both, got #{inspect(other)}"
    end
  end

  defp parity_probe_keys(cfg) do
    last = cfg.num_hidden_layers - 1
    ple_keys = if map_size(Map.get(cfg, :ple_layers, %{})) > 0, do: ["after_ple"], else: []

    (["embed", "layer_0"] ++
       ple_keys ++
       for(idx <- [1, 2, 3, last], idx >= 0 and idx < cfg.num_hidden_layers, do: "layer_#{idx}") ++
       ["final_mixed"])
    |> Enum.uniq()
  end

  @doc false
  def build_parity_cases!(
        ref,
        max_seq,
        gen_tokens,
        indexer_budget \\ 2048,
        probe_keys \\ @parity_probe_keys
      )
      when is_map(ref) do
    eng = fetch_parity_section!(ref, "eng")
    eng_probes = Map.get(eng, "probes")

    if not is_map(eng_probes) do
      raise ArgumentError, "parity ref section \"eng\" is missing \"probes\" object"
    end

    Enum.each(probe_keys, fn key ->
      case Map.fetch(eng_probes, key) do
        {:ok, %{"last_first16" => first16, "last_l2" => l2}}
        when is_list(first16) and length(first16) == 16 and is_number(l2) ->
          unless Enum.all?(first16, &is_number/1) do
            raise ArgumentError, "parity ref probe #{inspect(key)} has non-numeric last_first16"
          end

        _ ->
          raise ArgumentError,
                "parity ref probe #{inspect(key)} must contain 16-element numeric last_first16 and numeric last_l2"
      end
    end)

    validate_top5_entry!(Map.get(eng_probes, "final_logits_top5"), "ref final_logits_top5")

    base_specs = [
      {"eng (oneshot)", "eng", "greedy_32_oneshot", 32, :oneshot},
      {"eng (split_last)", "eng", "greedy_32_genstep", 32, :split_last},
      {"code (oneshot)", "code", "greedy_32_oneshot", 32, :oneshot},
      {"pp128_anchor (oneshot)", "pp128_anchor", "greedy_32_oneshot", 32, :oneshot},
      {"pp128_anchor (127+1)", "pp128_anchor", "greedy_32_genstep", 32, :split_last},
      {"pp128_nonper (oneshot)", "pp128_nonper", "greedy_32_oneshot", 32, :oneshot},
      {"pp128_nonper (127+1)", "pp128_nonper", "greedy_32_genstep", 32, :split_last},
      {"pp512_nonper (oneshot)", "pp512_nonper", "greedy_32_oneshot", 32, :oneshot}
    ]

    all_specs =
      if Map.has_key?(ref, "sparse_2048") do
        base_specs ++
          [{"sparse_2048 (2048->2059)", "sparse_2048", "greedy_12_oneshot", 12, :oneshot}]
      else
        base_specs
      end

    Enum.map(all_specs, fn {label, section_key, exp_key, expected_len, pmode} ->
      section = fetch_parity_section!(ref, section_key)
      pids = Map.get(section, "prompt_ids")

      unless is_list(pids) and length(pids) > 0 and Enum.all?(pids, &is_integer/1) do
        raise ArgumentError,
              "parity ref case #{inspect(label)} has invalid or empty prompt_ids"
      end

      if section_key == "sparse_2048" and length(pids) < indexer_budget do
        raise ArgumentError,
              "parity ref case #{inspect(label)} requires prompt_ids length >= indexer_budget (#{indexer_budget}), got #{length(pids)}"
      end

      expected = Map.get(section, exp_key)

      unless is_list(expected) and length(expected) == expected_len and
               Enum.all?(expected, &is_integer/1) do
        got_desc = if is_list(expected), do: "length #{length(expected)}", else: inspect(expected)

        raise ArgumentError,
              "parity ref case #{inspect(label)} requires exactly #{expected_len} integer tokens in #{inspect(exp_key)}, got #{got_desc}"
      end

      n_gen = min(gen_tokens, expected_len)
      need_seq = length(pids) + n_gen - 1

      if max_seq < need_seq do
        raise ArgumentError,
              "parity ref case #{inspect(label)} requires max_seq >= #{need_seq}, got #{max_seq}; pass --max-seq #{need_seq}"
      end

      {label, pids, expected, expected_len, pmode}
    end)
  end

  defp fetch_parity_section!(ref, key) do
    case Map.fetch(ref, key) do
      {:ok, sec} when is_map(sec) -> sec
      _ -> raise ArgumentError, "parity ref is missing section #{inspect(key)}"
    end
  end

  @doc false
  def fetch_fallback_count!(info) when is_map(info) do
    case Map.fetch(info, :fallback_count) do
      {:ok, count} when is_integer(count) and count >= 0 ->
        count

      other ->
        raise RuntimeError,
              "Metal4Plan.bridge_info/0 missing valid integer :fallback_count (got #{inspect(other)})"
    end
  end

  @doc false
  def run_parity(engine, decoder, ref_path, gen_tokens, sync_mode) do
    sync_modes = resolve_sync_modes!(sync_mode)
    probe_keys = parity_probe_keys(engine.model.config)
    ref = load_parity_ref!(ref_path)

    cases =
      build_parity_cases!(
        ref,
        engine.max_seq,
        gen_tokens,
        engine.model.config.indexer_budget,
        probe_keys
      )

    eng = Map.fetch!(ref, "eng")

    IO.puts("\n--- Teacher-Forced Per-Layer Probes (non-periodic English prompt) ---")
    {probes, engine} = Qwen4.run_teacher_forced_probes(engine, eng["prompt_ids"])

    probe_failures =
      evaluate_teacher_forced_probes(probes, eng["probes"], probe_keys, true)

    t5_got = Map.fetch!(probes, "final_logits_top5")
    t5_ref = Map.fetch!(eng["probes"], "final_logits_top5")

    IO.puts(format_top5_line("top5 got", t5_got))
    IO.puts(format_top5_line("top5 ref", t5_ref))

    if probe_failures != [] do
      raise "teacher-forced probe divergence: #{Enum.join(probe_failures, ", ")}"
    end

    check_final_logits_top5!(t5_got, t5_ref)

    IO.puts("\n--- Live Greedy Token Parity vs mlx-lm main (qwen4_exp) ---")

    {engine_final, diffs_rev} =
      Enum.reduce(sync_modes, {engine, []}, fn mode, {eng_mode_acc, diffs_mode_acc} ->
        Enum.reduce(cases, {eng_mode_acc, diffs_mode_acc}, fn {label, pids, expected,
                                                               expected_len, pmode},
                                                              {eng_acc, diffs} ->
          n_gen = min(gen_tokens, expected_len)
          exp_slice = Enum.take(expected, n_gen)

          {res, eng_next} =
            Qwen4.generate(eng_acc, pids, n_gen, sync_mode: mode, prefill_mode: pmode)

          if length(res.token_ids) != n_gen do
            raise "parity case #{label} (#{mode}) returned #{length(res.token_ids)} tokens, expected #{n_gen}"
          end

          matches =
            Enum.zip(res.token_ids, exp_slice)
            |> Enum.count(fn {a, b} -> a == b end)

          first_mismatch =
            Enum.zip(res.token_ids, exp_slice)
            |> Enum.with_index()
            |> Enum.find(fn {{a, b}, _idx} -> a != b end)

          status = if matches == n_gen, do: "EXACT", else: "DIFF"
          mode_label = if length(sync_modes) > 1, do: "#{label} [#{mode}]", else: label

          IO.puts(
            "  #{String.pad_trailing(mode_label, 35)} #{status} #{matches}/#{n_gen} | " <>
              "prefill=#{fmt2(res.prefill_ms)} ms | decode=#{fmt2(res.decode_tok_s)} t/s"
          )

          if first_mismatch != nil do
            {{g, e}, idx} = first_mismatch

            resolved_decoder =
              case decoder do
                fun when is_function(fun, 0) -> fun.()
                other -> other
              end

            if resolved_decoder != nil do
              IO.puts(
                "    first diff @#{idx}: got=#{g} (#{inspect(Safetensors.decode_tokens(resolved_decoder, [g]))}) vs ref=#{e} (#{inspect(Safetensors.decode_tokens(resolved_decoder, [e]))})"
              )
            else
              IO.puts("    first diff @#{idx}: got=#{g} vs ref=#{e}")
            end

            IO.puts("    got: #{inspect(res.token_ids, limit: :infinity)}")
            IO.puts("    ref: #{inspect(exp_slice, limit: :infinity)}")
          end

          diffs_next = if matches == n_gen, do: diffs, else: [mode_label | diffs]
          {eng_next, diffs_next}
        end)
      end)

    if diffs_rev != [] do
      raise "parity mismatch in #{length(diffs_rev)} case(s): #{diffs_rev |> Enum.reverse() |> Enum.join(", ")}"
    end

    engine_final
  end

  defp run_profile(engine, max_seq) do
    cfg = engine.model.config
    backend = {DarkFlameMaster.Backend, device: :gpu}
    caches = Qwen4.init_caches(cfg, max_seq, backend: backend)
    tok_id = min(814, cfg.vocab_size - 1)
    tok = Nx.tensor(tok_id, type: :s64) |> Nx.backend_transfer(backend)
    ids1 = Nx.reshape(tok, {1, 1})
    pos_val = min(192, max_seq - 1)
    pos = Nx.tensor(pos_val, type: :s64) |> Nx.backend_transfer(backend)

    # Warmup
    {_t, caches} = Qwen4.run_decode_step(engine, tok, pos, pos_val, %{caches | pos: pos_val})
    :ok = GPU.sync()

    # Measure full decode step asynchronously (cold DRAM across all layers; inputs validated in warmup)
    iters_full = 16
    t0 = System.monotonic_time(:microsecond)

    caches_after =
      Enum.reduce(1..iters_full, caches, fn _, c ->
        elem(Qwen4.run_decode_step_unchecked(engine, tok, pos, pos_val, %{c | pos: pos_val}), 1)
      end)

    t_enq = System.monotonic_time(:microsecond)
    :ok = GPU.sync()
    t1 = System.monotonic_time(:microsecond)

    full_ms = (t1 - t0) / (iters_full * 1000.0)
    full_enq_ms = (t_enq - t0) / (iters_full * 1000.0)

    IO.puts(
      "\n--- 40-Layer Cold-DRAM Decode Profile (block_layers=#{engine.block_layers}, pos=#{pos_val}) ---"
    )

    IO.puts(
      "  Full 40L step (async) : #{fmt2(full_ms)} ms/tok (#{fmt2(1000.0 / full_ms)} tok/s) | host_enq=#{fmt2(full_enq_ms)} ms"
    )

    # Component breakdown across ALL real layer weights (cold DRAM, threading donated states)
    h0 = engine.embed_dec_fn.(ids1, engine.model.embed)
    :ok = GPU.sync()

    dn_pairs =
      Enum.zip([cfg.layer_types, engine.model.layers, caches_after.layers])
      |> Enum.filter(fn {lt, _, _} -> lt == :linear_attention end)

    qsa_pairs =
      Enum.zip([cfg.layer_types, engine.model.layers, caches_after.layers])
      |> Enum.filter(fn {lt, _, _} -> lt == :full_attention end)

    bench_state = fn label, n_reps, init_state, fun ->
      s_warm = fun.(init_state)
      :ok = GPU.sync()
      s0 = System.monotonic_time(:microsecond)
      s_end = Enum.reduce(1..n_reps, s_warm, fn _, st -> fun.(st) end)
      s_enq = System.monotonic_time(:microsecond)
      :ok = GPU.sync()
      s1 = System.monotonic_time(:microsecond)
      ms = (s1 - s0) / (n_reps * 1000.0)
      enq = (s_enq - s0) / (n_reps * 1000.0)
      IO.puts("  #{String.pad_trailing(label, 26)} #{fmt3(ms)} ms/tok (enq=#{fmt3(enq)} ms)")
      {ms, s_end}
    end

    audit = Qwen4.audit_plans!(engine.model, max_seq)
    IO.puts("\n--- Metal 4 Kernel IDs per Template (Decode M=1) ---")

    if audit.deltanet != nil do
      IO.puts(
        "  GDN (#{audit.deltanet.cmds} cmds, #{audit.deltanet.jit_count} jit): #{inspect(audit.deltanet.kids, limit: :infinity)}"
      )
    else
      IO.puts("  GDN (none)")
    end

    if audit.qsa != nil do
      IO.puts(
        "  QSA (#{audit.qsa.cmds} cmds, #{audit.qsa.jit_count} jit): #{inspect(audit.qsa.kids, limit: :infinity)}"
      )
    else
      IO.puts("  QSA (none)")
    end

    if audit.ple != nil do
      IO.puts(
        "  PLE (#{audit.ple.cmds} cmds, #{audit.ple.jit_count} jit): #{inspect(audit.ple.kids, limit: :infinity)}"
      )
    else
      IO.puts("  PLE (none)")
    end

    IO.puts(
      "  LM  (#{audit.lm_head.cmds} cmds, #{audit.lm_head.jit_count} jit): #{inspect(audit.lm_head.kids, limit: :infinity)}"
    )

    IO.puts("")

    {_emb_ms, _} =
      bench_state.("Embed (1x)", 40, nil, fn _ ->
        engine.embed_dec_fn.(ids1, engine.model.embed)
        nil
      end)

    ple_indices = engine.model.ple |> Map.keys() |> Enum.sort()

    h_cur =
      Enum.reduce(ple_indices, h0, fn ple_idx, h_in ->
        {pc0, ph0} = Map.fetch!(caches_after.ple, ple_idx)
        ple_entry = Map.fetch!(engine.model.ple, ple_idx)
        ple_w = ple_entry.weights
        ple_fn = Map.fetch!(engine.ple_dec_fns, ple_idx)

        if Map.get(ple_entry, :offloaded?, false) do
          ph_cpu0 = Map.get(caches_after, :ple_hist_cpu, %{})

          {_ple_ms, {h_next, _pc_end, _ph_cpu_end}} =
            bench_state.("PLE@L#{ple_idx + 1} offload (1x)", 40, {h_in, pc0, ph_cpu0}, fn {h_a,
                                                                                           pc_a,
                                                                                           ph_cpu_a} ->
              {emb, ph_cpu_n} =
                Qwen4.gather_ple_emb_cpu(cfg, ple_entry, [tok_id], ids1, ph0, ph_cpu_a, ple_idx)

              {hn, pcn} = ple_fn.(Nx.donatable(h_a), emb, Nx.donatable(pc_a), ple_w)
              {hn, pcn, ph_cpu_n}
            end)

          h_next
        else
          {_ple_ms, {h_next, _pc_end, _ph_end}} =
            bench_state.("PLE@L#{ple_idx + 1} (1x)", 40, {h_in, pc0, ph0}, fn {h_a, pc_a, ph_a} ->
              ple_fn.(Nx.donatable(h_a), ids1, Nx.donatable(pc_a), Nx.donatable(ph_a), ple_w)
            end)

          h_next
        end
      end)

    {h_cur, dn_pairs} =
      if dn_pairs != [] do
        {_dn_ms, res} =
          bench_state.("#{length(dn_pairs)}x DeltaNet (L=1 cold)", 10, {h_cur, dn_pairs}, fn {h_a,
                                                                                              pairs} ->
            {h_out, pairs_rev} =
              Enum.reduce(pairs, {h_a, []}, fn {lt, lw, {:linear, cs, rs}}, {ha, acc} ->
                {hn, csn, rsn} =
                  engine.dn_dec_fn.(Nx.donatable(ha), Nx.donatable(cs), Nx.donatable(rs), lw)

                {hn, [{lt, lw, {:linear, csn, rsn}} | acc]}
              end)

            {h_out, Enum.reverse(pairs_rev)}
          end)

        res
      else
        {h_cur, dn_pairs}
      end

    {h_cur, qsa_pairs} =
      if qsa_pairs != [] do
        {_qsa_ms, res} =
          bench_state.(
            "#{length(qsa_pairs)}x QSA dense (L=1 cold)",
            10,
            {h_cur, qsa_pairs},
            fn {h_a, pairs} ->
              {h_out, pairs_rev} =
                Enum.reduce(pairs, {h_a, []}, fn {lt, lw, {:attn, kc, vc, rk, bk}}, {ha, acc} ->
                  {hn, kcn, vcn, rkn, bkn} =
                    engine.qsa_dec_dense_fn.(
                      Nx.donatable(ha),
                      Nx.donatable(kc),
                      Nx.donatable(vc),
                      Nx.donatable(rk),
                      Nx.donatable(bk),
                      pos,
                      lw
                    )

                  {hn, [{lt, lw, {:attn, kcn, vcn, rkn, bkn}} | acc]}
                end)

              {h_out, Enum.reverse(pairs_rev)}
            end
          )

        res
      else
        {h_cur, qsa_pairs}
      end

    {_lm_ms, _} =
      bench_state.("FinalMixer+LMHead (1x)", 20, nil, fn _ ->
        engine.lm_dec_fn.(h_cur, engine.model.final_hc, engine.model.lm_head)
        nil
      end)

    # Sub-component cold breakdown (GatedResidual 80x, DeltaNet sublayer 30x, QSA sublayer 10x, MoE 40x)
    compile_opts =
      Keyword.merge(
        Map.get(engine.model, :gpu_limit_opts, []),
        device: :gpu,
        device_id: Map.get(engine, :device_id, 0),
        sync: false,
        metal4_native: true,
        gpu_jit: :auto
      )

    b_opts = [
      hidden_size: cfg.hidden_size,
      hc_count: cfg.hc_count,
      hc_lowrank: cfg.hc_lowrank,
      rms_norm_eps: cfg.rms_norm_eps,
      output_gate_type: cfg.output_gate_type,
      linear_num_key_heads: cfg.linear_num_key_heads,
      linear_num_value_heads: cfg.linear_num_value_heads,
      linear_key_head_dim: cfg.linear_key_head_dim,
      linear_value_head_dim: cfg.linear_value_head_dim,
      num_attention_heads: cfg.num_attention_heads,
      num_key_value_heads: cfg.num_key_value_heads,
      head_dim: cfg.head_dim,
      rotary_dim: cfg.rotary_dim,
      rope_theta: cfg.rope_theta,
      indexer_n_heads: cfg.indexer_n_heads,
      indexer_head_dim: cfg.indexer_head_dim,
      indexer_compress_ratio: cfg.indexer_compress_ratio,
      indexer_block_topk: cfg.indexer_block_topk,
      indexer_budget: cfg.indexer_budget,
      num_experts_per_tok: cfg.num_experts_per_tok,
      sparse?: false,
      last_token_only?: false
    ]

    {hc0, _sub0, _mhc0, moe0} = hd(engine.model.layers)

    x1 =
      Nx.broadcast(Nx.tensor(0.1, type: :bf16), {1, 1, cfg.hidden_size})
      |> Nx.backend_transfer(backend)

    f_hc_full =
      DarkFlameMaster.compile(
        fn h, x, hcw ->
          {mx, inj} = Qwen4.profile_hc_call(h, hcw, b_opts)
          {mx, Qwen4.profile_hc_inject(h, x, inj, b_opts)}
        end,
        [Nx.donatable(Nx.to_template(h_cur)), Nx.to_template(x1), Nx.to_template(hc0)],
        compile_opts
      )

    f_gdn_only =
      if dn_pairs != [] do
        {_, {_, gdn0, _, _}, {:linear, cs0, rs0}} = hd(dn_pairs)

        DarkFlameMaster.compile(
          fn x, cs, rs, gw -> Qwen4.profile_gdn_call(x, cs, rs, gw, b_opts) end,
          [
            Nx.to_template(x1),
            Nx.donatable(Nx.to_template(cs0)),
            Nx.donatable(Nx.to_template(rs0)),
            Nx.to_template(gdn0)
          ],
          compile_opts
        )
      end

    f_qsa_only =
      if qsa_pairs != [] do
        {_, {_, qsa3, _, _}, {:attn, kc3, vc3, rk3, bk3}} = hd(qsa_pairs)

        DarkFlameMaster.compile(
          fn x, kc, vc, rk, bk, p, qw ->
            Qwen4.profile_qsa_call(x, kc, vc, rk, bk, p, qw, b_opts)
          end,
          [
            Nx.to_template(x1),
            Nx.donatable(Nx.to_template(kc3)),
            Nx.donatable(Nx.to_template(vc3)),
            Nx.donatable(Nx.to_template(rk3)),
            Nx.donatable(Nx.to_template(bk3)),
            Nx.to_template(pos),
            Nx.to_template(qsa3)
          ],
          compile_opts
        )
      end

    f_moe_only =
      DarkFlameMaster.compile(
        fn x, mw -> Qwen4.profile_moe_call(x, mw, b_opts) end,
        [Nx.to_template(x1), Nx.to_template(moe0)],
        compile_opts
      )

    all_hcs = Enum.flat_map(engine.model.layers, fn {ahc, _, mhc, _} -> [ahc, mhc] end)
    all_moes = Enum.map(engine.model.layers, fn {_, _, _, mw} -> mw end)

    IO.puts("\n--- Sub-Component Cold-DRAM Decode Breakdown ---")

    {_hc_ms, _h_cur} =
      bench_state.("#{length(all_hcs)}x GatedResidual+inj", 10, h_cur, fn h_a ->
        Enum.reduce(all_hcs, h_a, fn hcw, acc ->
          {_mx, hn} = f_hc_full.(Nx.donatable(acc), x1, hcw)
          hn
        end)
      end)

    if dn_pairs != [] do
      {_gdn_ms, _dn_pairs} =
        bench_state.("#{length(dn_pairs)}x GDN sublayer only", 10, dn_pairs, fn pairs ->
          Enum.map(pairs, fn {lt, {ahc, gw, mhc, mw}, {:linear, cs, rs}} ->
            {_out, csn, rsn} = f_gdn_only.(x1, Nx.donatable(cs), Nx.donatable(rs), gw)
            {lt, {ahc, gw, mhc, mw}, {:linear, csn, rsn}}
          end)
        end)
    end

    if qsa_pairs != [] do
      {_qsa_ms, _qsa_pairs} =
        bench_state.("#{length(qsa_pairs)}x QSA sublayer only", 10, qsa_pairs, fn pairs ->
          Enum.map(pairs, fn {lt, {ahc, qw, mhc, mw}, {:attn, kc, vc, rk, bk}} ->
            {_out, kcn, vcn, rkn, bkn} =
              f_qsa_only.(
                x1,
                Nx.donatable(kc),
                Nx.donatable(vc),
                Nx.donatable(rk),
                Nx.donatable(bk),
                pos,
                qw
              )

            {lt, {ahc, qw, mhc, mw}, {:attn, kcn, vcn, rkn, bkn}}
          end)
        end)
    end

    {_moe_ms, _} =
      bench_state.("#{length(all_moes)}x SparseMoeBlock", 10, nil, fn _ ->
        Enum.each(all_moes, fn mw -> f_moe_only.(x1, mw) end)
        nil
      end)
  end

  defp run_benchmarks(
         engine,
         decoder,
         prompt_lens,
         gen_tokens,
         runs,
         sync_modes,
         show_all?,
         spec_opts,
         trace
       ) do
    vocab_size = engine.model.config.vocab_size
    spec_mode = Keyword.get(spec_opts, :speculative_mode, :none)
    ple_first = engine.model.ple |> Enum.sort_by(&elem(&1, 0)) |> List.first()

    # Warmup every prompt length + short decode
    engine =
      Enum.reduce(prompt_lens, engine, fn plen, eng ->
        p = default_prompt_ids(plen, vocab_size)
        {_res, eng2} = Qwen4.generate(eng, p, 1, sync_mode: :streaming)
        eng2
      end)

    warm_p = default_prompt_ids(hd(prompt_lens), vocab_size)
    warm_gen = min(4, max(1, engine.max_seq - length(warm_p) + 1))

    {_res, engine} =
      Qwen4.generate(engine, warm_p, warm_gen, Keyword.merge([sync_mode: :streaming], spec_opts))

    :ok = GPU.sync()
    :erlang.garbage_collect(self())
    :ok = GPU.free_pooled_memory()
    :ok = GPU.reset_peak_memory()

    # Prefill measurements
    {engine, trace} =
      Enum.reduce(prompt_lens, {engine, trace}, fn plen, {eng_acc, tr_acc} ->
        prompt_ids = default_prompt_ids(plen, vocab_size)

        {pre_runs, {eng_next, tr_next}} =
          Enum.map_reduce(1..runs, {eng_acc, tr_acc}, fn run_i, {e, tr} ->
            :erlang.garbage_collect(self())
            :ok = GPU.free_pooled_memory()

            {{res, e2}, tr2} =
              trace_bench_op(
                tr,
                "prefill_pp#{plen}_r#{run_i}",
                ple_first,
                [prompt_len: plen],
                fn ->
                  Qwen4.generate(e, prompt_ids, 1, sync_mode: :streaming)
                end
              )

            {{res.prefill_ms, res.prefill_tok_s, hd(res.token_ids)}, {e2, tr2}}
          end)

        med_ms = pre_runs |> Enum.map(&elem(&1, 0)) |> median()
        mean_ms = pre_runs |> Enum.map(&elem(&1, 0)) |> mean()
        med_tps = plen / (med_ms / 1000.0)
        first_tok = elem(hd(pre_runs), 2)

        if Enum.any?(tl(pre_runs), &(elem(&1, 2) != first_tok)) do
          raise "non-deterministic prefill first token across pp#{plen} runs"
        end

        IO.puts(
          "Prefill pp#{plen} : median=#{fmt2(med_ms)} ms (mean=#{fmt2(mean_ms)} ms) | " <>
            "#{fmt1(med_tps)} tok/s | first_tok=#{first_tok}"
        )

        {eng_next, tr_next}
      end)

    # Decode measurements
    if gen_tokens > 1 do
      dec_plen = hd(prompt_lens)
      dec_prompt = default_prompt_ids(dec_plen, vocab_size)

      modes =
        if spec_mode != :none do
          [:streaming]
        else
          resolve_sync_modes!(sync_modes)
        end

      {mode_tokens, {_eng_final, trace_final}} =
        Enum.map_reduce(modes, {engine, trace}, fn mode, {eng_acc, tr_acc} ->
          label =
            cond do
              spec_mode != :none -> "speculative/#{spec_mode}"
              mode == :streaming -> "streaming/0-step"
              true -> "pipelined/1-step"
            end

          {results, {eng_next, tr_next}} =
            Enum.map_reduce(1..runs, {eng_acc, tr_acc}, fn run_i, {e, tr} ->
              :erlang.garbage_collect(self())
              :ok = GPU.free_pooled_memory()

              {{res, e2}, tr2} =
                trace_bench_op(
                  tr,
                  "decode_tg#{gen_tokens}_#{mode}_r#{run_i}",
                  ple_first,
                  [prompt_len: dec_plen, gen_tokens: gen_tokens, mode: Atom.to_string(mode)],
                  fn ->
                    Qwen4.generate(
                      e,
                      dec_prompt,
                      gen_tokens,
                      Keyword.merge([sync_mode: mode], spec_opts)
                    )
                  end
                )

              {res, {e2, tr2}}
            end)

          dec_ms_list = Enum.map(results, & &1.decode_ms)
          med_ms = median(dec_ms_list)
          mean_ms = mean(dec_ms_list)
          steps = hd(results).decode_steps
          med_tps = steps / (med_ms / 1000.0)
          mean_tps = steps / (mean_ms / 1000.0)
          ms_per_tok = med_ms / steps
          bw_active = eng_next.model.decode_weight_bytes * med_tps / 1.0e9

          IO.puts(
            "Decode tg#{gen_tokens} (#{label}) : median=#{fmt2(med_tps)} tok/s (mean=#{fmt2(mean_tps)} tok/s, " <>
              "#{fmt2(ms_per_tok)} ms/tok) | eff_bw=#{fmt1(bw_active)} GB/s"
          )

          if spec_mode != :none do
            r0 = hd(results)
            ms_per_step = med_ms / max(r0.total_steps, 1)

            IO.puts(
              "Spec stats    : spec_steps=#{r0.spec_steps} fallback_steps=#{r0.fallback_decode_steps} | " <>
                "avg_accepted=#{fmt2(r0.avg_accepted)} tok/step (spec=#{fmt2(r0.spec_avg_accepted)}) | " <>
                "accept_rate=#{fmt1(r0.accept_rate * 100.0)}% | #{fmt2(ms_per_step)} ms/step | " <>
                "layer_allocs=#{r0.spec_layer_alloc_delta}"
            )
          end

          toks = hd(results).token_ids

          if Enum.any?(tl(results), &(&1.token_ids != toks)) do
            raise "non-deterministic decode tokens across #{label} runs"
          end

          if mode == :streaming or modes == [:pipelined] do
            preview = if show_all?, do: toks, else: Enum.take(toks, 32)
            IO.puts("Tokens[0..#{length(preview) - 1}] : #{inspect(preview, limit: :infinity)}")
            IO.puts("Decoded text  :\n#{Safetensors.decode_tokens(decoder, Enum.take(toks, 64))}")
          end

          {{mode, toks}, {eng_next, tr_next}}
        end)

      case mode_tokens do
        [{:streaming, s_ids}, {:pipelined, p_ids}] when s_ids != p_ids ->
          raise "decode parity mismatch between streaming/0-step and pipelined/1-step runs"

        _ ->
          :ok
      end

      trace_final
    else
      trace
    end
  end

  defp trace_bench_op(nil, _label, _ple_first, _annots, fun), do: {fun.(), nil}

  defp trace_bench_op(%Pftrace{} = trace, label, ple_first, annots, fun) do
    case ple_first do
      {_idx, %{offloaded?: true}} ->
        {{res, tr1}, ple_spans} =
          PLE.collect_gather_spans(fn ->
            Pftrace.trace_metal4_plan(trace, label, fun, annotations: annots)
          end)

        tr2 =
          Enum.reduce(ple_spans, tr1, fn {t0_mono, t1_mono, st0, st1}, tr_acc ->
            t0 = Pftrace.relative_ns(tr_acc, t0_mono)
            t1 = max(t0, Pftrace.relative_ns(tr_acc, t1_mono))

            Pftrace.record_tiered_table_span(
              tr_acc,
              label <> "_ple",
              t0,
              t1,
              st0,
              st1,
              annotations: annots
            )
          end)

        {res, tr2}

      _ ->
        Pftrace.trace_metal4_plan(trace, label, fun, annotations: annots)
    end
  end

  # Published pp128/pp512 anchor base tokens ("Explain how modern GPU memory hierarchies, warp scheduling, and quantized matrix multiplication work in detail. ")
  @anchor_base_ids [
    814,
    20_139,
    1204,
    6278,
    21_966,
    4779,
    12_056,
    1077,
    536,
    11,
    44_776,
    36_602,
    11,
    321,
    9966,
    1452,
    5979,
    44_896,
    944,
    303,
    7472,
    13,
    220
  ]

  defp default_prompt_ids(len, vocab_size) when is_integer(vocab_size) and vocab_size > 0 do
    reps = div(len, length(@anchor_base_ids)) + 2

    @anchor_base_ids
    |> Enum.map(&rem(&1, vocab_size))
    |> List.duplicate(reps)
    |> List.flatten()
    |> Enum.take(len)
  end

  @doc false
  def format_top5_line(label, entry) do
    {ids, vals, margin} = validate_top5_entry!(entry, label)
    rounded = Enum.map(vals, &Float.round(&1, 4))

    "  #{String.pad_trailing(label, 12)} : ids=#{inspect(ids)} vals=#{inspect(rounded)} margin=#{fmt3(margin)}"
  end

  @doc false
  def check_final_logits_top5!(t5_got, t5_ref) do
    {got_ids, got_vals, got_margin} = validate_top5_entry!(t5_got, "got final_logits_top5")
    {ref_ids, ref_vals, ref_margin} = validate_top5_entry!(t5_ref, "ref final_logits_top5")

    if hd(got_ids) != hd(ref_ids) do
      raise "teacher-forced top-1 logit mismatch: got=#{hd(got_ids)} vs ref=#{hd(ref_ids)}"
    end

    if MapSet.new(got_ids) != MapSet.new(ref_ids) do
      raise "teacher-forced final_logits_top5 token ID set mismatch: got=#{inspect(got_ids)} vs ref=#{inspect(ref_ids)}"
    end

    got_by_id = Enum.zip(got_ids, got_vals) |> Map.new()
    ref_by_id = Enum.zip(ref_ids, ref_vals) |> Map.new()

    max_val_diff =
      Enum.reduce(ref_ids, 0.0, fn id, acc ->
        max(acc, abs(Map.fetch!(got_by_id, id) - Map.fetch!(ref_by_id, id)))
      end)

    ref_scale = Enum.reduce(ref_vals, 0.0, fn x, m -> max(m, abs(x)) end)
    val_tol = max(0.10 * ref_scale, 0.5)
    margin_diff = abs(got_margin - ref_margin)
    margin_tol = max(0.25 * max(abs(ref_margin), 1.0), 0.5)

    Enum.zip([got_ids, ref_ids, ref_vals])
    |> Enum.with_index(1)
    |> Enum.each(fn {{g_id, r_id, r_val}, rank} ->
      if g_id != r_id and abs(Map.fetch!(ref_by_id, g_id) - r_val) > val_tol do
        raise "teacher-forced final_logits_top5 rank mismatch at rank #{rank}: got=#{g_id} vs ref=#{r_id}"
      end
    end)

    if not is_number(max_val_diff) or max_val_diff > val_tol or margin_diff > margin_tol do
      raise "teacher-forced final_logits_top5 value divergence: max_val_diff=#{fmt_probe(max_val_diff)} (tol=#{fmt_probe(val_tol)}), margin_diff=#{fmt_probe(margin_diff)} (tol=#{fmt_probe(margin_tol)})"
    end

    :ok
  end

  defp validate_top5_entry!(entry, label) when is_map(entry) do
    ids = Map.get(entry, :ids, Map.get(entry, "ids"))
    vals = Map.get(entry, :vals, Map.get(entry, "vals"))
    margin = Map.get(entry, :margin, Map.get(entry, "margin"))

    unless is_list(ids) and length(ids) == 5 and Enum.all?(ids, &is_integer/1) do
      raise ArgumentError, "#{label} must contain exactly 5 integer ids, got #{inspect(ids)}"
    end

    unless length(Enum.uniq(ids)) == 5 do
      raise ArgumentError, "#{label} must contain 5 distinct integer ids, got #{inspect(ids)}"
    end

    unless is_list(vals) and length(vals) == 5 and Enum.all?(vals, &is_number/1) do
      raise ArgumentError, "#{label} must contain exactly 5 numeric vals, got #{inspect(vals)}"
    end

    unless is_number(margin) do
      raise ArgumentError, "#{label} must contain numeric margin, got #{inspect(margin)}"
    end

    vals_f = Enum.map(vals, &(&1 * 1.0))
    margin_f = margin * 1.0
    [v0, v1, v2, v3, v4] = vals_f

    unless v0 >= v1 and v1 >= v2 and v2 >= v3 and v3 >= v4 do
      raise ArgumentError,
            "#{label} vals must be in non-increasing order, got #{inspect(vals)}"
    end

    expected_margin = v0 - v1
    margin_eps = max(1.0e-3, 1.0e-5 * max(abs(v0), abs(v1)))

    if abs(margin_f - expected_margin) > margin_eps do
      raise ArgumentError,
            "#{label} margin #{inspect(margin)} does not match vals[0] - vals[1] (#{expected_margin})"
    end

    {ids, vals_f, margin_f}
  end

  defp validate_top5_entry!(other, label) do
    raise ArgumentError, "#{label} must be a map, got #{inspect(other)}"
  end

  @doc false
  def check_teacher_forced_probes!(probes, ref_probes, keys) do
    failures = evaluate_teacher_forced_probes(probes, ref_probes, keys, false)

    if failures != [] do
      raise "teacher-forced probe divergence: #{Enum.join(failures, ", ")}"
    end

    :ok
  end

  defp evaluate_teacher_forced_probes(probes, ref_probes, keys, log?) do
    keys
    |> Enum.reduce([], fn key, acc ->
      p_got = Map.fetch!(probes, key)
      p_ref = Map.fetch!(ref_probes, key)
      got_first16 = p_got.last_first16
      ref_first16 = p_ref["last_first16"]

      max_d =
        if is_list(got_first16) and length(got_first16) == 16 and is_list(ref_first16) and
             length(ref_first16) == 16 do
          max_abs_diff(got_first16, ref_first16)
        else
          :truncated_probe
        end

      l2_rel =
        if is_number(p_got.last_l2) and is_number(p_ref["last_l2"]) do
          abs(p_got.last_l2 - p_ref["last_l2"]) / max(p_ref["last_l2"], 1.0e-9)
        else
          :non_finite
        end

      if log? do
        IO.puts(
          "  #{String.pad_trailing(key, 12)} max_first16_diff=#{fmt_probe(max_d)} | " <>
            "l2=#{fmt_probe(p_got.last_l2)} vs #{fmt_probe(p_ref["last_l2"])} (rel=#{fmt_probe(l2_rel)})"
        )
      end

      ref_max =
        if is_list(ref_first16) do
          Enum.reduce(ref_first16, 0.0, fn
            x, m when is_number(x) -> max(m, abs(x))
            _, m -> m
          end)
        else
          0.0
        end

      max_l2_rel = if key in ["layer_39", "final_mixed"], do: 0.15, else: 0.02

      max_d_tol =
        if key in ["layer_39", "final_mixed"],
          do: max(0.5 * ref_max, 0.5),
          else: max(0.05 * ref_max, 0.05)

      if not is_number(l2_rel) or l2_rel > max_l2_rel or not is_number(max_d) or
           max_d > max_d_tol do
        ["#{key}(l2_rel=#{fmt_probe(l2_rel)}, max_d=#{fmt_probe(max_d)})" | acc]
      else
        acc
      end
    end)
    |> Enum.reverse()
  end

  defp max_abs_diff(a, b) when is_list(a) and is_list(b) do
    if length(a) != length(b) do
      :length_mismatch
    else
      Enum.zip(a, b)
      |> Enum.reduce_while(0.0, fn
        {x, y}, acc when is_number(x) and is_number(y) ->
          {:cont, max(acc, abs(x - y))}

        _, _acc ->
          {:halt, :non_finite}
      end)
    end
  end

  defp max_abs_diff(_a, _b), do: :invalid

  defp fmt_probe(x) when is_number(x), do: fmt_sci(x)
  defp fmt_probe(other), do: inspect(other)

  defp load_optional_decoder(model_dir) do
    tok_path = Path.join(model_dir, "tokenizer.json")

    if File.regular?(tok_path) do
      try do
        Safetensors.load_decoder!(model_dir)
      rescue
        _ -> nil
      end
    else
      nil
    end
  end

  defp median(list) do
    sorted = Enum.sort(list)
    n = length(sorted)
    mid = div(n, 2)

    if rem(n, 2) == 1,
      do: Enum.at(sorted, mid),
      else: (Enum.at(sorted, mid - 1) + Enum.at(sorted, mid)) / 2.0
  end

  defp mean(list), do: Enum.sum(list) / length(list)
  defp fmt1(x), do: :erlang.float_to_binary(x * 1.0, decimals: 1)
  defp fmt2(x), do: :erlang.float_to_binary(x * 1.0, decimals: 2)
  defp fmt3(x), do: :erlang.float_to_binary(x * 1.0, decimals: 3)
  defp fmt_sci(x), do: :io_lib.format("~.2e", [x * 1.0]) |> IO.iodata_to_binary()
end

unless System.get_env("DFM_BENCH_NO_AUTORUN") == "1" or Process.whereis(ExUnit.Server) != nil do
  DarkFlameMaster.Benchmarks.LLM.Qwen4Bench.main(System.argv())
end
