defmodule DarkFlameMaster.Benchmarks.LLM.Qwen4.Schedule do
  @moduledoc """
  Signature-grouped Metal 4 compilation, homogeneous 4-layer superblock
  scheduling, O(1) per-layer closure binding, and plan auditing for Qwen4.

  Layers are grouped by their normalized `Layout.layer_signature/2` so
  heterogeneous cross-layer mixed-bit checkpoints compile and execute cleanly
  without relaxing `Dynamic.Schema`, while homogeneous 4-layer blocks keep
  zero-overhead superblock fusion intact.
  """

  alias DarkFlameMaster.{Donation, Dynamic, GPU, Metal4Plan}
  alias DarkFlameMaster.GPU.BufferChecks
  alias DarkFlameMaster.Metal4Plan.Inspect, as: PlanInspect
  alias DarkFlameMaster.Quantization.Q2Shortlist
  alias DarkFlameMaster.Benchmarks.LLM.Qwen4.{ExpertOffload, Layout, PLE}

  ## Signature Grouping Helpers

  defp layer_signatures(model) do
    Enum.zip([0..(model.config.num_hidden_layers - 1)//1, model.config.layer_types, model.layers])
    |> Enum.map(fn {idx, lt, lw} ->
      {idx, lt, Layout.layer_signature(lw, lt), lw}
    end)
  end

  defp compile_unique_layer_fns(entries, compile_one) do
    {fns_by_sig, first_by_type} =
      Enum.reduce(entries, {%{}, %{}}, fn {idx, lt, sig, lw}, {sig_acc, first_acc} ->
        case Map.fetch(sig_acc, sig) do
          {:ok, _fn} ->
            {sig_acc, first_acc}

          :error ->
            compiled = compile_one.(idx, lt, lw)
            next_first = Map.put_new(first_acc, lt, compiled)
            {Map.put(sig_acc, sig, compiled), next_first}
        end
      end)

    by_layer =
      entries
      |> Enum.map(fn {_idx, _lt, sig, _lw} -> Map.fetch!(fns_by_sig, sig) end)
      |> List.to_tuple()

    {by_layer, first_by_type, fns_by_sig}
  end

  ## Block-4 Schedule

  @doc false
  def build_block4_schedule(model) do
    cfg = model.config
    ple_map = Map.get(model, :ple, %{})

    Enum.zip([0..(cfg.num_hidden_layers - 1)//1, cfg.layer_types, model.layers])
    |> Enum.chunk_every(4)
    |> Enum.map(fn chunk ->
      types = Enum.map(chunk, &elem(&1, 1))
      ple_ids = for {idx, _, _} <- chunk, Map.has_key?(ple_map, idx), do: idx

      case {chunk, types, ple_ids} do
        {[{_, _, w0}, {_, _, w1}, {_, _, w2}, {_, _, w3}],
         [:linear_attention, :linear_attention, :linear_attention, :full_attention], []} ->
          if homogeneous_linear_triple?(w0, w1, w2) and not any_offloaded_chunk?(chunk) do
            {:regular4, {w0, w1, w2, w3}}
          else
            {:per_layer, Enum.map(chunk, fn {idx, _lt, lw} -> {idx, lw} end)}
          end

        {[{_, _, w0}, {i1, _, w1}, {_, _, w2}, {_, _, w3}],
         [:linear_attention, :linear_attention, :linear_attention, :full_attention], [i1]} ->
          if homogeneous_linear_triple?(w0, w1, w2) and not any_offloaded_chunk?(chunk) do
            {:ple1_4, i1, {w0, Map.fetch!(ple_map, i1).weights, w1, w2, w3}}
          else
            {:per_layer, Enum.map(chunk, fn {idx, _lt, lw} -> {idx, lw} end)}
          end

        _ ->
          {:per_layer, Enum.map(chunk, fn {idx, _lt, lw} -> {idx, lw} end)}
      end
    end)
  end

  defp any_offloaded_chunk?(chunk) do
    Enum.any?(chunk, fn {_idx, _lt, lw} -> ExpertOffload.offloaded_layer?(lw) end)
  end

  defp homogeneous_linear_triple?(w0, w1, w2) do
    s0 = Layout.layer_signature(w0, :linear_attention)
    s1 = Layout.layer_signature(w1, :linear_attention)
    s2 = Layout.layer_signature(w2, :linear_attention)
    s0 == s1 and s1 == s2
  end

  ## Engine, Prefill & Speculative Compilation

  @doc """
  Compiles the Metal 4 native Qwen4 decode engine (and prefill template cache) with
  `metal4_native: true, gpu_jit: :auto, sync: false`.
  """
  def compile_engine(model, max_seq, opts \\ []) do
    cfg = model.config
    device_id = Keyword.get(opts, :device_id, Map.get(model, :device_id, 0))
    block_layers = Keyword.get(opts, :block_layers, 4)
    prefill_lens = Keyword.get(opts, :prefill_lens, [])
    compile_sparse? = Keyword.get(opts, :compile_sparse, max_seq > cfg.indexer_budget)
    kernels = Keyword.fetch!(opts, :kernels)

    unless block_layers in [1, 4] do
      raise ArgumentError, "block_layers must be 1 or 4, got #{inspect(block_layers)}"
    end

    t0 = System.monotonic_time(:microsecond)

    compile_opts =
      Keyword.merge(
        Map.get(model, :gpu_limit_opts, []),
        device: :gpu,
        device_id: device_id,
        sync: false,
        metal4_native: true,
        gpu_jit: :auto
      )

    st = Layout.layer_state_templates(cfg, max_seq)
    b_opts = Layout.base_opts(cfg)
    dense_opts = Keyword.put(b_opts, :sparse?, false)
    sparse_opts = Keyword.put(b_opts, :sparse?, true)

    h1_tmpl = Nx.template({1, 1, cfg.hc_dim}, :bf16) |> Nx.donatable()
    ids1_tmpl = Nx.template({1, 1}, :s64)
    emb1_tmpl = Nx.template({1, 1, cfg.ple_embed_dim}, :bf16)
    pos_tmpl = Nx.template({}, :s64)

    embed_tmpl = Nx.to_template(model.embed)
    final_hc_tmpl = Nx.to_template(model.final_hc)
    lm_head_tmpl = Nx.to_template(model.lm_head)

    embed_dec_fn =
      DarkFlameMaster.compile(
        fn ids, eqw -> kernels.embed_tile.(ids, eqw, b_opts) end,
        [ids1_tmpl, embed_tmpl],
        compile_opts
      )

    ple_dec_fns =
      Map.new(model.ple, fn {layer_idx, ple_entry} ->
        p_opts = Layout.ple_opts_for(cfg, ple_entry)
        w_ple_tmpl = Nx.to_template(ple_entry.weights)

        compiled =
          if PLE.offloaded?(ple_entry) do
            DarkFlameMaster.compile(
              fn h, emb, pc, pw -> kernels.ple_block_from_emb.(h, emb, pc, pw, p_opts) end,
              [h1_tmpl, emb1_tmpl, st.ple_conv, w_ple_tmpl],
              compile_opts
            )
          else
            DarkFlameMaster.compile(
              fn h, ids, pc, ph, pw -> kernels.ple_block.(h, ids, pc, ph, pw, p_opts) end,
              [h1_tmpl, ids1_tmpl, st.ple_conv, st.ple_hist, w_ple_tmpl],
              compile_opts
            )
          end

        {layer_idx, compiled}
      end)

    ple_dec_fn = Map.get(ple_dec_fns, 1) || ple_dec_fns |> Map.values() |> List.first()

    has_expert_offload? = ExpertOffload.any_offloaded?(model)
    expert_offload = ExpertOffload.compile_decode(model, max_seq, compile_opts, compile_sparse?, kernels)

    layer_entries = layer_signatures(model)

    {dec_dense_by_layer, first_dense, _dense_by_sig} =
      if has_expert_offload? do
        {nil, %{}, %{}}
      else
        compile_unique_layer_fns(layer_entries, fn
          _idx, :linear_attention, lw ->
            w_tmpl = Nx.to_template(lw)

            DarkFlameMaster.compile(
              fn h, cs, rs, w -> kernels.deltanet_layer.(h, cs, rs, w, b_opts) end,
              [h1_tmpl, st.gdn_conv, st.gdn_rec, w_tmpl],
              compile_opts
            )

          _idx, :full_attention, lw ->
            w_tmpl = Nx.to_template(lw)

            DarkFlameMaster.compile(
              fn h, kc, vc, rk, bk, pos, w ->
                kernels.qsa_layer.(h, kc, vc, rk, bk, pos, w, dense_opts)
              end,
              [h1_tmpl, st.qsa_kv, st.qsa_kv, st.idx_k, st.idx_k, pos_tmpl, w_tmpl],
              compile_opts
            )
        end)
      end

    {dec_sparse_by_layer, qsa_dec_sparse_fn} =
      if compile_sparse? and not has_expert_offload? do
        {sparse_by_layer, first_sparse, _} =
          compile_unique_layer_fns(layer_entries, fn
            idx, :linear_attention, _lw ->
              elem(dec_dense_by_layer, idx)

            _idx, :full_attention, lw ->
              w_tmpl = Nx.to_template(lw)

              DarkFlameMaster.compile(
                fn h, kc, vc, rk, bk, pos, w ->
                  kernels.qsa_layer.(h, kc, vc, rk, bk, pos, w, sparse_opts)
                end,
                [h1_tmpl, st.qsa_kv, st.qsa_kv, st.idx_k, st.idx_k, pos_tmpl, w_tmpl],
                compile_opts
              )
          end)

        {sparse_by_layer, Map.get(first_sparse, :full_attention)}
      else
        {nil, nil}
      end

    dn_dec_fn = Map.get(first_dense, :linear_attention)
    qsa_dec_dense_fn = Map.get(first_dense, :full_attention)

    block4_schedule = build_block4_schedule(model)

    {ple1_block4_dense_fns, regular4_dense_fn, regular4_dense_by_chunk, ple1_block4_sparse_fns,
     regular4_sparse_fn, regular4_sparse_by_chunk} =
      if block_layers == 4 and not has_expert_offload? do
        compile_block4_fns(
          model,
          block4_schedule,
          st,
          h1_tmpl,
          ids1_tmpl,
          emb1_tmpl,
          pos_tmpl,
          dense_opts,
          sparse_opts,
          compile_sparse?,
          compile_opts,
          kernels
        )
      else
        {%{}, nil, nil, %{}, nil, nil}
      end

    h1_ro_tmpl = Nx.template({1, 1, cfg.hc_dim}, :bf16)
    lm_head_shortlist = Map.get(model, :lm_head_shortlist)

    lm_dec_fn =
      if match?(%Q2Shortlist{}, lm_head_shortlist) do
        shortlist_tmpl = Nx.to_template(lm_head_shortlist)

        sl_opts =
          b_opts
          |> Keyword.put(:shortlist_top_k, Map.get(model, :lm_head_shortlist_top_k) || 64)
          |> Keyword.put(:shortlist_force?, Map.get(model, :lm_head_shortlist_force?, false))

        compiled_sl =
          DarkFlameMaster.compile(
            fn h, fhc, lmh, sl ->
              kernels.final_mixer_decode_argmax_shortlist.(h, fhc, lmh, sl, sl_opts)
            end,
            [h1_ro_tmpl, final_hc_tmpl, lm_head_tmpl, shortlist_tmpl],
            compile_opts
          )

        fn h, fhc, lmh -> compiled_sl.(h, fhc, lmh, lm_head_shortlist) end
      else
        DarkFlameMaster.compile(
          fn h, fhc, lmh -> kernels.final_mixer_decode_argmax.(h, fhc, lmh, b_opts) end,
          [h1_ro_tmpl, final_hc_tmpl, lm_head_tmpl],
          compile_opts
        )
      end

    base_engine = %{
      model: model,
      kernels: kernels,
      max_seq: max_seq,
      device_id: device_id,
      gpu?: true,
      block_layers: block_layers,
      compile_sparse?: compile_sparse?,
      block4_schedule: block4_schedule,
      embed_dec_fn: embed_dec_fn,
      ple_dec_fn: ple_dec_fn,
      ple_dec_fns: ple_dec_fns,
      dn_dec_fn: dn_dec_fn,
      qsa_dec_dense_fn: qsa_dec_dense_fn,
      qsa_dec_sparse_fn: qsa_dec_sparse_fn,
      dec_dense_by_layer: dec_dense_by_layer,
      dec_sparse_by_layer: dec_sparse_by_layer,
      ple1_block4_dense_fns: ple1_block4_dense_fns,
      ple1_block4_sparse_fns: ple1_block4_sparse_fns,
      first4_dense_fn: Map.get(ple1_block4_dense_fns, 1),
      regular4_dense_fn: regular4_dense_fn,
      regular4_dense_by_chunk: regular4_dense_by_chunk,
      first4_sparse_fn: Map.get(ple1_block4_sparse_fns, 1),
      regular4_sparse_fn: regular4_sparse_fn,
      regular4_sparse_by_chunk: regular4_sparse_by_chunk,
      expert_offload: expert_offload,
      lm_dec_fn: lm_dec_fn,
      prefill_cache: %{},
      spec_cache: %{}
    }

    engine =
      Enum.reduce(Enum.uniq(prefill_lens), base_engine, fn seq, eng ->
        elem(ensure_prefill_compiled(eng, seq, seq > cfg.indexer_budget), 1)
      end)

    t1 = System.monotonic_time(:microsecond)
    Map.put(engine, :compile_ms, (t1 - t0) / 1000.0)
  end

  defp compile_block4_fns(
         model,
         block4_schedule,
         st,
         h1_tmpl,
         ids1_tmpl,
         emb1_tmpl,
         pos_tmpl,
         dense_opts,
         sparse_opts,
         compile_sparse?,
         compile_opts,
         kernels
       ) do
    cfg = model.config

    r4_st_tmpl =
      {st.gdn_conv, st.gdn_rec, st.gdn_conv, st.gdn_rec, st.gdn_conv, st.gdn_rec, st.qsa_kv,
       st.qsa_kv, st.idx_k, st.idx_k}

    {r4_d_by_sig, r4_s_by_sig, r4_first_d, r4_first_s, r4_chunk_d_rev, r4_chunk_s_rev} =
      Enum.reduce(
        block4_schedule,
        {%{}, %{}, nil, nil, [], []},
        fn
          {:regular4, w_grp}, {d_map, s_map, fd, fs, cd_acc, cs_acc} ->
            block_sig = Layout.tensor_signature(w_grp)

            {r4_d, d_map} =
              case Map.fetch(d_map, block_sig) do
                {:ok, fn_d} ->
                  {fn_d, d_map}

                :error ->
                  w_tmpl = Nx.to_template(w_grp)

                  fn_d =
                    DarkFlameMaster.compile(
                      fn h, s, pos, w -> kernels.regular4_block.(h, s, pos, w, dense_opts) end,
                      [h1_tmpl, r4_st_tmpl, pos_tmpl, w_tmpl],
                      compile_opts
                    )

                  {fn_d, Map.put(d_map, block_sig, fn_d)}
              end

            {r4_s, s_map} =
              if compile_sparse? do
                case Map.fetch(s_map, block_sig) do
                  {:ok, fn_s} ->
                    {fn_s, s_map}

                  :error ->
                    w_tmpl = Nx.to_template(w_grp)

                    fn_s =
                      DarkFlameMaster.compile(
                        fn h, s, pos, w -> kernels.regular4_block.(h, s, pos, w, sparse_opts) end,
                        [h1_tmpl, r4_st_tmpl, pos_tmpl, w_tmpl],
                        compile_opts
                      )

                    {fn_s, Map.put(s_map, block_sig, fn_s)}
                end
              else
                {nil, s_map}
              end

            {d_map, s_map, fd || r4_d, fs || r4_s, [r4_d | cd_acc], [r4_s | cs_acc]}

          _other, {d_map, s_map, fd, fs, cd_acc, cs_acc} ->
            {d_map, s_map, fd, fs, [nil | cd_acc], [nil | cs_acc]}
        end
      )

    _ = {r4_d_by_sig, r4_s_by_sig}
    r4_d_by_chunk = r4_chunk_d_rev |> Enum.reverse() |> List.to_tuple()
    r4_s_by_chunk = if compile_sparse?, do: r4_chunk_s_rev |> Enum.reverse() |> List.to_tuple(), else: nil

    f4_st_tmpl =
      {st.gdn_conv, st.gdn_rec, st.ple_conv, st.ple_hist, st.gdn_conv, st.gdn_rec, st.gdn_conv,
       st.gdn_rec, st.qsa_kv, st.qsa_kv, st.idx_k, st.idx_k}

    f4_offload_st_tmpl =
      {st.gdn_conv, st.gdn_rec, st.ple_conv, st.gdn_conv, st.gdn_rec, st.gdn_conv, st.gdn_rec,
       st.qsa_kv, st.qsa_kv, st.idx_k, st.idx_k}

    ple1_entries =
      for {:ple1_4, ple_idx, w_grp} <- block4_schedule, uniq: true, do: {ple_idx, w_grp}

    {f4_d_map, f4_s_map} =
      Enum.reduce(ple1_entries, {%{}, %{}}, fn {ple_idx, w_grp}, {d_acc, s_acc} ->
        ple_entry = Map.fetch!(model.ple, ple_idx)
        p_opts = Layout.ple_opts_for(cfg, ple_entry)
        p_dense_opts = Keyword.put(p_opts, :sparse?, false)
        p_sparse_opts = Keyword.put(p_opts, :sparse?, true)
        f4_w_tmpl = Nx.to_template(w_grp)

        {f4_d, f4_s} =
          if PLE.offloaded?(ple_entry) do
            fd =
              DarkFlameMaster.compile(
                fn h, emb, s, pos, w ->
                  kernels.first4_block_from_emb.(h, emb, s, pos, w, p_dense_opts)
                end,
                [h1_tmpl, emb1_tmpl, f4_offload_st_tmpl, pos_tmpl, f4_w_tmpl],
                compile_opts
              )

            fs =
              if compile_sparse? do
                DarkFlameMaster.compile(
                  fn h, emb, s, pos, w ->
                    kernels.first4_block_from_emb.(h, emb, s, pos, w, p_sparse_opts)
                  end,
                  [h1_tmpl, emb1_tmpl, f4_offload_st_tmpl, pos_tmpl, f4_w_tmpl],
                  compile_opts
                )
              else
                nil
              end

            {fd, fs}
          else
            fd =
              DarkFlameMaster.compile(
                fn h, ids, s, pos, w ->
                  kernels.first4_block.(h, ids, s, pos, w, p_dense_opts)
                end,
                [h1_tmpl, ids1_tmpl, f4_st_tmpl, pos_tmpl, f4_w_tmpl],
                compile_opts
              )

            fs =
              if compile_sparse? do
                DarkFlameMaster.compile(
                  fn h, ids, s, pos, w ->
                    kernels.first4_block.(h, ids, s, pos, w, p_sparse_opts)
                  end,
                  [h1_tmpl, ids1_tmpl, f4_st_tmpl, pos_tmpl, f4_w_tmpl],
                  compile_opts
                )
              else
                nil
              end

            {fd, fs}
          end

        {Map.put(d_acc, ple_idx, f4_d), Map.put(s_acc, ple_idx, f4_s)}
      end)

    {f4_d_map, r4_first_d, r4_d_by_chunk, f4_s_map, r4_first_s, r4_s_by_chunk}
  end

  @doc """
  Compiles (or retrieves from `engine.prefill_cache`) static-`seq` prefill functions for `seq`.
  """
  def ensure_prefill_compiled(engine, seq, sparse? \\ false, opts \\ [])
      when is_integer(seq) and seq >= 1 and is_list(opts) do
    prune_last? = Keyword.get(opts, :prune_last_layer?, true) and seq > 1
    key = {seq, sparse?, prune_last?}

    case Map.fetch(engine.prefill_cache, key) do
      {:ok, fns} ->
        {fns, engine}

      :error ->
        cfg = engine.model.config
        kernels = Map.fetch!(engine, :kernels)
        st = Layout.layer_state_templates(cfg, engine.max_seq)
        b_opts = Layout.base_opts(cfg)
        qsa_opts = Keyword.put(b_opts, :sparse?, sparse?)
        last_dn_opts = Keyword.put(b_opts, :last_token_only?, true)
        last_qsa_opts = Keyword.put(qsa_opts, :last_token_only?, true)
        last_idx = cfg.num_hidden_layers - 1
        last_layer_type = List.last(cfg.layer_types)

        compile_opts =
          Keyword.merge(
            Map.get(engine.model, :gpu_limit_opts, []),
            device: :gpu,
            device_id: Map.get(engine, :device_id, 0),
            sync: false,
            metal4_native: true,
            gpu_jit: :auto
          )

        h_tmpl = Nx.template({1, seq, cfg.hc_dim}, :bf16) |> Nx.donatable()
        h_ro_tmpl = Nx.template({1, seq, cfg.hc_dim}, :bf16)
        h_last_tmpl = Nx.template({1, 1, cfg.hc_dim}, :bf16)
        ids_tmpl = Nx.template({1, seq}, :s64)
        emb_tmpl = Nx.template({1, seq, cfg.ple_embed_dim}, :bf16)
        pos_tmpl = Nx.template({}, :s64)

        embed_tmpl = Nx.to_template(engine.model.embed)
        final_hc_tmpl = Nx.to_template(engine.model.final_hc)
        lm_head_tmpl = Nx.to_template(engine.model.lm_head)

        embed_fn =
          DarkFlameMaster.compile(
            fn ids, eqw -> kernels.embed_tile.(ids, eqw, b_opts) end,
            [ids_tmpl, embed_tmpl],
            compile_opts
          )

        ple_fns =
          Map.new(engine.model.ple, fn {layer_idx, ple_entry} ->
            p_opts = Layout.ple_opts_for(cfg, ple_entry)
            w_ple_tmpl = Nx.to_template(ple_entry.weights)

            compiled =
              if PLE.offloaded?(ple_entry) do
                DarkFlameMaster.compile(
                  fn h, emb, pc, pw -> kernels.ple_block_from_emb.(h, emb, pc, pw, p_opts) end,
                  [h_tmpl, emb_tmpl, st.ple_conv, w_ple_tmpl],
                  compile_opts
                )
              else
                DarkFlameMaster.compile(
                  fn h, ids, pc, ph, pw -> kernels.ple_block.(h, ids, pc, ph, pw, p_opts) end,
                  [h_tmpl, ids_tmpl, st.ple_conv, st.ple_hist, w_ple_tmpl],
                  compile_opts
                )
              end

            {layer_idx, compiled}
          end)

        ple_fn = Map.get(ple_fns, 1) || ple_fns |> Map.values() |> List.first()

        has_expert_offload? = ExpertOffload.any_offloaded?(engine.model)

        expert_offload_pf =
          ExpertOffload.compile_prefill(
            engine.model,
            engine.max_seq,
            seq,
            sparse?,
            prune_last?,
            Map.get(engine, :expert_offload),
            compile_opts,
            kernels
          )

        layer_entries = layer_signatures(engine.model)

        {pf_by_layer, first_pf, _} =
          if has_expert_offload? do
            {nil, %{}, %{}}
          else
            compile_unique_layer_fns(layer_entries, fn
              _idx, :linear_attention, lw ->
                w_tmpl = Nx.to_template(lw)

                DarkFlameMaster.compile(
                  fn h, cs, rs, w -> kernels.deltanet_layer.(h, cs, rs, w, b_opts) end,
                  [h_tmpl, st.gdn_conv, st.gdn_rec, w_tmpl],
                  compile_opts
                )

              _idx, :full_attention, lw ->
                w_tmpl = Nx.to_template(lw)

                DarkFlameMaster.compile(
                  fn h, kc, vc, rk, bk, pos, w ->
                    kernels.qsa_layer.(h, kc, vc, rk, bk, pos, w, qsa_opts)
                  end,
                  [h_tmpl, st.qsa_kv, st.qsa_kv, st.idx_k, st.idx_k, pos_tmpl, w_tmpl],
                  compile_opts
                )
            end)
          end

        last_w_tmpl =
          if has_expert_offload?,
            do: nil,
            else: Nx.to_template(Enum.at(engine.model.layers, last_idx))

        last_dn_fn =
          if not has_expert_offload? and prune_last? and last_layer_type == :linear_attention do
            DarkFlameMaster.compile(
              fn h, cs, rs, w -> kernels.deltanet_layer_last.(h, cs, rs, w, last_dn_opts) end,
              [h_ro_tmpl, st.gdn_conv, st.gdn_rec, last_w_tmpl],
              compile_opts
            )
          end

        last_qsa_fn =
          if not has_expert_offload? and prune_last? and last_layer_type == :full_attention do
            DarkFlameMaster.compile(
              fn h, kc, vc, rk, bk, pos, w ->
                kernels.qsa_layer_last.(h, kc, vc, rk, bk, pos, w, last_qsa_opts)
              end,
              [h_ro_tmpl, st.qsa_kv, st.qsa_kv, st.idx_k, st.idx_k, pos_tmpl, last_w_tmpl],
              compile_opts
            )
          end

        lm_h_tmpl = if prune_last?, do: h_last_tmpl, else: h_ro_tmpl

        lm_fn =
          DarkFlameMaster.compile(
            fn h, fhc, lmh -> kernels.final_mixer_argmax.(h, fhc, lmh, b_opts) end,
            [lm_h_tmpl, final_hc_tmpl, lm_head_tmpl],
            compile_opts
          )

        logits_fn =
          DarkFlameMaster.compile(
            fn h, fhc, lmh -> kernels.final_mixer_logits.(h, fhc, lmh, b_opts) end,
            [lm_h_tmpl, final_hc_tmpl, lm_head_tmpl],
            compile_opts
          )

        fns = %{
          embed_fn: embed_fn,
          ple_fn: ple_fn,
          ple_fns: ple_fns,
          dn_fn: Map.get(first_pf, :linear_attention),
          qsa_fn: Map.get(first_pf, :full_attention),
          layer_fns: pf_by_layer,
          last_dn_fn: last_dn_fn,
          last_qsa_fn: last_qsa_fn,
          expert_offload: expert_offload_pf,
          prune_last?: prune_last?,
          lm_fn: lm_fn,
          logits_fn: logits_fn
        }

        {fns, %{engine | prefill_cache: Map.put(engine.prefill_cache, key, fns)}}
    end
  end

  @doc """
  Compiles (or retrieves from `engine.spec_cache`) static-`m` speculative verify and
  zero-copy commit plans for `2 <= m <= 32`.
  """
  def ensure_speculative_compiled(engine, m) when is_integer(m) and m >= 2 and m <= 32 do
    spec_cache = Map.get(engine, :spec_cache, %{})

    case Map.fetch(spec_cache, m) do
      {:ok, fns} ->
        {fns, engine}

      :error ->
        cfg = engine.model.config
        kernels = Map.fetch!(engine, :kernels)
        st = Layout.layer_state_templates(cfg, engine.max_seq)
        b_opts = Layout.base_opts(cfg)
        dense_opts = Keyword.put(b_opts, :sparse?, false)

        compile_opts =
          Keyword.merge(
            Map.get(engine.model, :gpu_limit_opts, []),
            device: :gpu,
            device_id: Map.get(engine, :device_id, 0),
            sync: false,
            metal4_native: true,
            gpu_jit: :auto
          )

        conv_dim =
          cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2 +
            cfg.linear_num_value_heads * cfg.linear_value_head_dim

        h_don_tmpl = Nx.template({1, m, cfg.hc_dim}, :bf16) |> Nx.donatable()
        h_ro_tmpl = Nx.template({1, m, cfg.hc_dim}, :bf16)
        ids_tmpl = Nx.template({1, m}, :s64)
        emb_tmpl = Nx.template({1, m, cfg.ple_embed_dim}, :bf16)
        parents_tmpl = Nx.template({m}, :s32)
        pos_depths_tmpl = Nx.template({1 + m}, :s32)
        tree_mask_tmpl = Nx.template({m}, :u32)
        path_len_tmpl = Nx.template({1 + m}, :s32)
        target_out_tmpl = Nx.template({m}, :s64) |> Nx.donatable()

        conv_in_don = Nx.template({1, m, conv_dim}, :bf16) |> Nx.donatable()
        conv_in_ro = Nx.template({1, m, conv_dim}, :bf16)

        dt_don =
          Nx.template({1, m, cfg.linear_num_value_heads, cfg.linear_value_head_dim}, :f32)
          |> Nx.donatable()

        dt_ro = Nx.template({1, m, cfg.linear_num_value_heads, cfg.linear_value_head_dim}, :f32)

        kt_don =
          Nx.template({1, m, cfg.linear_num_key_heads, cfg.linear_key_head_dim}, :bf16)
          |> Nx.donatable()

        kt_ro = Nx.template({1, m, cfg.linear_num_key_heads, cfg.linear_key_head_dim}, :bf16)
        gt_don = Nx.template({1, m, cfg.linear_num_value_heads}, :f32) |> Nx.donatable()
        gt_ro = Nx.template({1, m, cfg.linear_num_value_heads}, :f32)
        raw_k_don = Nx.template({1, m, cfg.indexer_head_dim}, :bf16) |> Nx.donatable()
        raw_k_ro = Nx.template({1, m, cfg.indexer_head_dim}, :bf16)

        gdn_conv_ro = Nx.template({1, cfg.linear_conv_kernel_dim - 1, conv_dim}, :bf16)

        gdn_rec_ro =
          Nx.template(
            {1, cfg.linear_num_value_heads, cfg.linear_value_head_dim, cfg.linear_key_head_dim},
            :f32
          )

        ple_conv_ro = Nx.template({1, cfg.ple_short_conv_state_len, cfg.hc_dim}, :bf16)
        ple_hist_ro = Nx.template({1, 2}, :s64)

        idx_k_norm_tmpl = Nx.template({cfg.indexer_head_dim}, :bf16)
        embed_tmpl = Nx.to_template(engine.model.embed)
        final_hc_tmpl = Nx.to_template(engine.model.final_hc)
        lm_head_tmpl = Nx.to_template(engine.model.lm_head)

        embed_ver_fn =
          DarkFlameMaster.compile(
            fn ids, h_buf, eqw -> kernels.embed_tile_donated.(ids, h_buf, eqw, b_opts) end,
            [ids_tmpl, h_don_tmpl, embed_tmpl],
            compile_opts
          )

        ple_ver_fns =
          Map.new(engine.model.ple, fn {layer_idx, ple_entry} ->
            p_opts = Layout.ple_opts_for(cfg, ple_entry)
            w_ple_tmpl = Nx.to_template(ple_entry.weights)

            compiled =
              if PLE.offloaded?(ple_entry) do
                DarkFlameMaster.compile(
                  fn h, emb, pc, par, cib, pw ->
                    kernels.ple_verify_block_from_emb.(h, emb, pc, par, cib, pw, p_opts)
                  end,
                  [h_don_tmpl, emb_tmpl, ple_conv_ro, parents_tmpl, h_don_tmpl, w_ple_tmpl],
                  compile_opts
                )
              else
                DarkFlameMaster.compile(
                  fn h, ids, pc, ph, par, cib, pw ->
                    kernels.ple_verify_block.(h, ids, pc, ph, par, cib, pw, p_opts)
                  end,
                  [
                    h_don_tmpl,
                    ids_tmpl,
                    ple_conv_ro,
                    ple_hist_ro,
                    parents_tmpl,
                    h_don_tmpl,
                    w_ple_tmpl
                  ],
                  compile_opts
                )
              end

            {layer_idx, compiled}
          end)

        has_ple? = map_size(engine.model.ple) > 0

        ple_commit_fn =
          if has_ple? do
            DarkFlameMaster.compile(
              fn ci, pc, ids, ph, pl -> kernels.ple_commit_block.(ci, pc, ids, ph, pl) end,
              [h_ro_tmpl, st.ple_conv, ids_tmpl, st.ple_hist, path_len_tmpl],
              compile_opts
            )
          end

        ple_commit_offload_fn =
          if has_ple? do
            DarkFlameMaster.compile(
              fn ci, pc, pl -> kernels.ple_commit_conv_only.(ci, pc, pl) end,
              [h_ro_tmpl, st.ple_conv, path_len_tmpl],
              compile_opts
            )
          end

        layer_entries = layer_signatures(engine.model)

        {ver_fns_by_layer, first_ver, _} =
          compile_unique_layer_fns(layer_entries, fn
            _idx, :linear_attention, lw ->
              w_tmpl = Nx.to_template(lw)

              DarkFlameMaster.compile(
                fn h, cs, rs, par, ci, dt, kt, gt, w ->
                  kernels.deltanet_verify_layer.(h, cs, rs, par, ci, dt, kt, gt, w, b_opts)
                end,
                [
                  h_don_tmpl,
                  gdn_conv_ro,
                  gdn_rec_ro,
                  parents_tmpl,
                  conv_in_don,
                  dt_don,
                  kt_don,
                  gt_don,
                  w_tmpl
                ],
                compile_opts
              )

            _idx, :full_attention, lw ->
              w_tmpl = Nx.to_template(lw)

              DarkFlameMaster.compile(
                fn h, kc, vc, pd, tm, rkb, w ->
                  kernels.qsa_verify_layer.(h, kc, vc, pd, tm, rkb, w, dense_opts)
                end,
                [
                  h_don_tmpl,
                  st.qsa_kv,
                  st.qsa_kv,
                  pos_depths_tmpl,
                  tree_mask_tmpl,
                  raw_k_don,
                  w_tmpl
                ],
                compile_opts
              )
          end)

        dn_ver_fn = Map.get(first_ver, :linear_attention)
        qsa_ver_fn = Map.get(first_ver, :full_attention)

        dn_commit_fn =
          if dn_ver_fn != nil do
            DarkFlameMaster.compile(
              fn ci, cs, kt, dt, gt, pl, rs ->
                kernels.deltanet_commit_layer.(ci, cs, kt, dt, gt, pl, rs)
              end,
              [conv_in_ro, st.gdn_conv, kt_ro, dt_ro, gt_ro, path_len_tmpl, st.gdn_rec],
              compile_opts
            )
          end

        qsa_commit_fn =
          if qsa_ver_fn != nil do
            DarkFlameMaster.compile(
              fn kc, vc, rk, bk, rkn, pd, pl, ikn ->
                kernels.qsa_commit_layer.(kc, vc, rk, bk, rkn, pd, pl, ikn, dense_opts)
              end,
              [
                st.qsa_kv,
                st.qsa_kv,
                st.idx_k,
                st.idx_k,
                raw_k_ro,
                pos_depths_tmpl,
                path_len_tmpl,
                idx_k_norm_tmpl
              ],
              compile_opts
            )
          end

        lm_ver_fn =
          DarkFlameMaster.compile(
            fn h, out_buf, fhc, lmh ->
              kernels.final_mixer_verify_argmax.(h, out_buf, fhc, lmh, b_opts)
            end,
            [h_ro_tmpl, target_out_tmpl, final_hc_tmpl, lm_head_tmpl],
            compile_opts
          )

        fns = %{
          m: m,
          embed_ver_fn: embed_ver_fn,
          ple_ver_fns: ple_ver_fns,
          ple_commit_fn: ple_commit_fn,
          ple_commit_offload_fn: ple_commit_offload_fn,
          dn_ver_fn: dn_ver_fn,
          dn_commit_fn: dn_commit_fn,
          qsa_ver_fn: qsa_ver_fn,
          qsa_commit_fn: qsa_commit_fn,
          ver_fns_by_layer: ver_fns_by_layer,
          lm_ver_fn: lm_ver_fn
        }

        {fns, Map.put(engine, :spec_cache, Map.put(spec_cache, m, fns))}
    end
  end

  ## Decode Execution & Template Validation

  @doc false
  def layer_decode_fn(engine, idx, :linear, _sparse?) do
    case Map.get(engine, :dec_dense_by_layer) do
      tuple when is_tuple(tuple) -> elem(tuple, idx)
      nil -> engine.dn_dec_fn
    end
  end

  def layer_decode_fn(engine, idx, :attn, sparse?) do
    by_layer =
      if sparse?,
        do: Map.get(engine, :dec_sparse_by_layer),
        else: Map.get(engine, :dec_dense_by_layer)

    case by_layer do
      tuple when is_tuple(tuple) -> elem(tuple, idx)
      nil -> if sparse?, do: engine.qsa_dec_sparse_fn, else: engine.qsa_dec_dense_fn
    end
  end

  defp chunk_regular4_fn(engine, chunk_idx, sparse?) do
    by_chunk =
      if sparse?,
        do: Map.get(engine, :regular4_sparse_by_chunk),
        else: Map.get(engine, :regular4_dense_by_chunk)

    case by_chunk do
      tuple when is_tuple(tuple) -> elem(tuple, chunk_idx)
      nil -> if sparse?, do: engine.regular4_sparse_fn, else: engine.regular4_dense_fn
    end
  end

  @doc false
  def run_decode_1layer(engine, h0, ids_gpu, pos_gpu, sparse?, caches, ids_host) do
    cfg = engine.model.config
    validate_decode_1layer_templates!(engine, caches, sparse?)

    {h_final, layers_rev, new_ple, new_ple_hist_cpu} =
      Enum.zip([0..(cfg.num_hidden_layers - 1), engine.model.layers, caches.layers])
      |> Enum.reduce(
        {h0, [], caches.ple, Map.get(caches, :ple_hist_cpu, %{})},
        fn {idx, lw, lstate}, {h, acc, ple_acc, ple_hist_acc} ->
          {h, ple_acc, ple_hist_acc, _} =
            PLE.apply_step(
              h,
              idx,
              cfg,
              engine.model.ple,
              engine.ple_dec_fns,
              ids_host,
              ids_gpu,
              ple_acc,
              ple_hist_acc
            )

          case lstate do
            {:linear, cs, rs} ->
              dn_fn = layer_decode_fn(engine, idx, :linear, sparse?)
              {h_n, cs_n, rs_n} = dn_fn.(Nx.donatable(h), Nx.donatable(cs), Nx.donatable(rs), lw)
              {h_n, [{:linear, cs_n, rs_n} | acc], ple_acc, ple_hist_acc}

            {:attn, kc, vc, rk, bk} ->
              qsa_fn = layer_decode_fn(engine, idx, :attn, sparse?)

              {h_n, kc_n, vc_n, rk_n, bk_n} =
                qsa_fn.(
                  Nx.donatable(h),
                  Nx.donatable(kc),
                  Nx.donatable(vc),
                  Nx.donatable(rk),
                  Nx.donatable(bk),
                  pos_gpu,
                  lw
                )

              {h_n, [{:attn, kc_n, vc_n, rk_n, bk_n} | acc], ple_acc, ple_hist_acc}
          end
        end
      )

    {h_final,
     Map.merge(Map.take(caches, [:pos, :max_seq]), %{
       layers: Enum.reverse(layers_rev),
       ple: new_ple,
       ple_hist_cpu: new_ple_hist_cpu
     })}
  end

  @doc false
  def do_run_decode_block4(engine, h0, ids_gpu, pos_gpu, sparse?, caches, ids_host) do
    cfg = engine.model.config

    ids_host =
      if ids_host == nil and Map.get(engine.model, :ple_offload, false) do
        BufferChecks.read_tensor_flat_list_unpinned!(ids_gpu)
      else
        ids_host
      end

    f4_map = if sparse?, do: engine.ple1_block4_sparse_fns, else: engine.ple1_block4_dense_fns
    state_chunks = Enum.chunk_every(caches.layers, 4)

    validate_block4_templates!(engine, state_chunks, sparse?, f4_map)

    {h_final, layers_rev, new_ple, new_ple_hist_cpu} =
      Enum.zip([0..(length(engine.block4_schedule) - 1)//1, engine.block4_schedule, state_chunks])
      |> Enum.reduce(
        {h0, [], caches.ple, Map.get(caches, :ple_hist_cpu, %{})},
        fn
          {_chunk_idx, {:ple1_4, ple_idx, w_grp},
           [
             {:linear, c0, r0},
             {:linear, c1, r1},
             {:linear, c2, r2},
             {:attn, k3, v3, rk3, bk3}
           ]},
          {h, acc, ple_acc, ple_hist_acc} ->
            f4_fn = Map.fetch!(f4_map, ple_idx)
            {pc, ph} = Map.fetch!(ple_acc, ple_idx)
            ple_entry = Map.fetch!(engine.model.ple, ple_idx)

            if PLE.offloaded?(ple_entry) do
              {emb, ple_hist_next} =
                PLE.gather_emb_cpu(
                  cfg,
                  ple_entry,
                  ids_host,
                  ids_gpu,
                  ph,
                  ple_hist_acc,
                  ple_idx
                )

              f4_states_in =
                {Nx.donatable(c0), Nx.donatable(r0), Nx.donatable(pc), Nx.donatable(c1),
                 Nx.donatable(r1), Nx.donatable(c2), Nx.donatable(r2), Nx.donatable(k3),
                 Nx.donatable(v3), Nx.donatable(rk3), Nx.donatable(bk3)}

              {h_n, {c0n, r0n, pcn, c1n, r1n, c2n, r2n, k3n, v3n, rk3n, bk3n}} =
                f4_fn.(Nx.donatable(h), emb, f4_states_in, pos_gpu, w_grp)

              {h_n,
               [
                 {:attn, k3n, v3n, rk3n, bk3n},
                 {:linear, c2n, r2n},
                 {:linear, c1n, r1n},
                 {:linear, c0n, r0n}
                 | acc
               ], Map.put(ple_acc, ple_idx, {pcn, ph}), ple_hist_next}
            else
              f4_states_in =
                {Nx.donatable(c0), Nx.donatable(r0), Nx.donatable(pc), Nx.donatable(ph),
                 Nx.donatable(c1), Nx.donatable(r1), Nx.donatable(c2), Nx.donatable(r2),
                 Nx.donatable(k3), Nx.donatable(v3), Nx.donatable(rk3), Nx.donatable(bk3)}

              {h_n, {c0n, r0n, pcn, phn, c1n, r1n, c2n, r2n, k3n, v3n, rk3n, bk3n}} =
                f4_fn.(Nx.donatable(h), ids_gpu, f4_states_in, pos_gpu, w_grp)

              {h_n,
               [
                 {:attn, k3n, v3n, rk3n, bk3n},
                 {:linear, c2n, r2n},
                 {:linear, c1n, r1n},
                 {:linear, c0n, r0n}
                 | acc
               ], Map.put(ple_acc, ple_idx, {pcn, phn}), ple_hist_acc}
            end

          {chunk_idx, {:regular4, w_grp},
           [
             {:linear, ca, ra},
             {:linear, cb, rb},
             {:linear, cc, rc},
             {:attn, ka, va, rka, bka}
           ]},
          {h, acc, ple_acc, ple_hist_acc} ->
            r4_fn = chunk_regular4_fn(engine, chunk_idx, sparse?)

            st_in =
              {Nx.donatable(ca), Nx.donatable(ra), Nx.donatable(cb), Nx.donatable(rb),
               Nx.donatable(cc), Nx.donatable(rc), Nx.donatable(ka), Nx.donatable(va),
               Nx.donatable(rka), Nx.donatable(bka)}

            {h_n, {can, ran, cbn, rbn, ccn, rcn, kan, van, rkan, bkan}} =
              r4_fn.(Nx.donatable(h), st_in, pos_gpu, w_grp)

            {h_n,
             [
               {:attn, kan, van, rkan, bkan},
               {:linear, ccn, rcn},
               {:linear, cbn, rbn},
               {:linear, can, ran}
               | acc
             ], ple_acc, ple_hist_acc}

          {_chunk_idx, {:per_layer, layer_pairs}, chunk_states}, {h, acc, ple_acc, ple_hist_acc} ->
            Enum.zip(layer_pairs, chunk_states)
            |> Enum.reduce(
              {h, acc, ple_acc, ple_hist_acc},
              fn {{idx, lw}, lstate}, {h_i, acc_i, ple_i, ple_hist_i} ->
                {h_i, ple_i, ple_hist_i, _} =
                  PLE.apply_step(
                    h_i,
                    idx,
                    cfg,
                    engine.model.ple,
                    engine.ple_dec_fns,
                    ids_host,
                    ids_gpu,
                    ple_i,
                    ple_hist_i
                  )

                case lstate do
                  {:linear, cs, rs} ->
                    dn_fn = layer_decode_fn(engine, idx, :linear, sparse?)

                    {h_n, cs_n, rs_n} =
                      dn_fn.(Nx.donatable(h_i), Nx.donatable(cs), Nx.donatable(rs), lw)

                    {h_n, [{:linear, cs_n, rs_n} | acc_i], ple_i, ple_hist_i}

                  {:attn, kc, vc, rk, bk} ->
                    qsa_fn = layer_decode_fn(engine, idx, :attn, sparse?)

                    {h_n, kc_n, vc_n, rk_n, bk_n} =
                      qsa_fn.(
                        Nx.donatable(h_i),
                        Nx.donatable(kc),
                        Nx.donatable(vc),
                        Nx.donatable(rk),
                        Nx.donatable(bk),
                        pos_gpu,
                        lw
                      )

                    {h_n, [{:attn, kc_n, vc_n, rk_n, bk_n} | acc_i], ple_i, ple_hist_i}
                end
              end
            )
        end
      )

    {h_final,
     Map.merge(Map.take(caches, [:pos, :max_seq]), %{
       layers: Enum.reverse(layers_rev),
       ple: new_ple,
       ple_hist_cpu: new_ple_hist_cpu
     })}
  end

  @doc false
  def validate_decode_templates!(engine, caches, sparse?) do
    cond do
      ExpertOffload.any_offloaded?(engine.model) ->
        off = Map.get(engine, :expert_offload)

        if off == nil do
          raise ArgumentError, "missing compiled expert_offload decode templates"
        end

        if sparse? and off.sparse_by_layer == nil do
          raise ArgumentError,
                "sparse decode requested at kv_len > #{engine.model.config.indexer_budget} but engine was compiled with compile_sparse: false"
        end

        :ok

      engine.block_layers == 4 ->
        f4_map = if sparse?, do: engine.ple1_block4_sparse_fns, else: engine.ple1_block4_dense_fns
        state_chunks = Enum.chunk_every(caches.layers, 4)
        validate_block4_templates!(engine, state_chunks, sparse?, f4_map)

      true ->
        validate_decode_1layer_templates!(engine, caches, sparse?)
    end
  end

  defp validate_decode_1layer_templates!(engine, caches, sparse?) do
    cfg = engine.model.config

    sparse_msg =
      "sparse decode requested at kv_len > #{cfg.indexer_budget} but engine was compiled with compile_sparse: false"

    Enum.with_index(caches.layers)
    |> Enum.each(fn
      {{:linear, _, _}, idx} ->
        if layer_decode_fn(engine, idx, :linear, sparse?) == nil do
          raise ArgumentError, "missing compiled linear attention decode template"
        end

      {{:attn, _, _, _, _}, idx} ->
        if layer_decode_fn(engine, idx, :attn, sparse?) == nil do
          raise ArgumentError,
                if(sparse?, do: sparse_msg, else: "missing compiled QSA decode template")
        end
    end)

    Enum.each(engine.model.ple, fn {idx, _} ->
      if Map.get(engine.ple_dec_fns, idx) == nil do
        raise ArgumentError, "missing compiled PLE decode template for layer #{idx}"
      end
    end)
  end

  defp validate_block4_templates!(engine, state_chunks, sparse?, f4_map) do
    sparse_msg =
      "sparse decode requested at kv_len > #{engine.model.config.indexer_budget} but engine was compiled with compile_sparse: false"

    Enum.zip([0..(length(engine.block4_schedule) - 1)//1, engine.block4_schedule, state_chunks])
    |> Enum.each(fn
      {_chunk_idx, {:ple1_4, ple_idx, _w_grp}, _chunk_states} ->
        if Map.get(f4_map, ple_idx) == nil do
          raise ArgumentError,
                if(sparse?,
                  do: sparse_msg,
                  else: "missing compiled ple1_block4 decode template for layer #{ple_idx}"
                )
        end

      {chunk_idx, {:regular4, _w_grp}, _chunk_states} ->
        if chunk_regular4_fn(engine, chunk_idx, sparse?) == nil do
          raise ArgumentError,
                if(sparse?, do: sparse_msg, else: "missing compiled regular4 decode template")
        end

      {_chunk_idx, {:per_layer, layer_pairs}, chunk_states} ->
        Enum.zip(layer_pairs, chunk_states)
        |> Enum.each(fn {{idx, _lw}, lstate} ->
          if Map.has_key?(engine.model.ple, idx) and Map.get(engine.ple_dec_fns, idx) == nil do
            raise ArgumentError, "missing compiled PLE decode template for layer #{idx}"
          end

          case lstate do
            {:linear, _, _} ->
              if layer_decode_fn(engine, idx, :linear, sparse?) == nil do
                raise ArgumentError, "missing compiled linear attention decode template"
              end

            {:attn, _, _, _, _} ->
              if layer_decode_fn(engine, idx, :attn, sparse?) == nil do
                raise ArgumentError,
                      if(sparse?, do: sparse_msg, else: "missing compiled QSA decode template")
              end
          end
        end)
    end)
  end

  ## Metal 4 Plan & Donation Audit

  @doc """
  Audits Metal 4 native plan lowering and strict buffer donation across all unique
  layer compile signatures, PLE, and `lm_head`.
  """
  def audit_plans!(model, max_seq, opts \\ []) do
    cfg = model.config
    kernels = Keyword.fetch!(opts, :kernels)
    st = Layout.layer_state_templates(cfg, max_seq)
    b_opts = Layout.base_opts(cfg)
    dense_opts = Keyword.put(b_opts, :sparse?, false)
    ple_first = model.ple |> Enum.sort_by(&elem(&1, 0)) |> List.first()

    h1_tmpl = Nx.template({1, 1, cfg.hc_dim}, :bf16) |> Nx.donatable()
    ids1_tmpl = Nx.template({1, 1}, :s64)
    emb1_tmpl = Nx.template({1, 1, cfg.ple_embed_dim}, :bf16)
    pos_tmpl = Nx.template({}, :s64)

    final_hc_tmpl = Nx.to_template(model.final_hc)
    lm_head_tmpl = Nx.to_template(model.lm_head)

    device_id = Keyword.get(opts, :device_id, Map.get(model, :device_id, 0))
    limit_opts = Map.get(model, :gpu_limit_opts, [])
    {:ok, ctx} = GPU.context(Keyword.put(limit_opts, :device_id, device_id))
    info = Metal4Plan.bridge_info()

    compile_plan = fn name, fun, tmpls ->
      build_opts = Keyword.merge(limit_opts, device: :gpu, device_id: device_id)
      {graph, _schema} = Dynamic.build_graph(fun, tmpls, build_opts)

      m4_opts = [
        compile_jit: true,
        gpu_ctx: ctx,
        device_info: info,
        staged_w4_ok: Map.get(info, :staged_w4_ok, true),
        prefill_nax_ok: Map.get(info, :prefill_nax_ok, true),
        gpu_jit: :auto
      ]

      case Metal4Plan.compile(graph, m4_opts) do
        {:ok, plan} ->
          {:ok, bin, scr} = Metal4Plan.encode(plan, {})
          kids = PlanInspect.kernel_ids!(bin)
          don = Donation.plan(graph)

          %{
            name: name,
            cmds: length(kids),
            kids: kids,
            jit_count: length(plan.jit_kernels),
            scratch_bytes: scr,
            donation: don
          }

        other ->
          raise "Metal4Plan.compile failed for #{name}: #{inspect(other)}"
      end
    end

    unique_entries =
      model
      |> layer_signatures()
      |> Enum.uniq_by(&elem(&1, 2))

    dn_audits =
      for {_idx, :linear_attention, _sig, lw} <- unique_entries do
        if ExpertOffload.offloaded_layer?(lw) do
          ExpertOffload.audit_layer_variant(
            :linear_attention,
            lw,
            cfg,
            max_seq,
            device_id,
            compile_plan,
            kernels
          )
        else
          w_tmpl = Nx.to_template(lw)

          audit =
            compile_plan.(
              :deltanet_decode,
              fn h, cs, rs, w -> kernels.deltanet_layer.(h, cs, rs, w, b_opts) end,
              [h1_tmpl, st.gdn_conv, st.gdn_rec, w_tmpl]
            )

          unless donated_slot?(Enum.at(audit.donation, 1)) and
                   donated_slot?(Enum.at(audit.donation, 2)) do
            raise "DeltaNet state donation audit failed: #{inspect(audit.donation)}"
          end

          audit
        end
      end

    qsa_audits =
      for {_idx, :full_attention, _sig, lw} <- unique_entries do
        if ExpertOffload.offloaded_layer?(lw) do
          ExpertOffload.audit_layer_variant(
            :full_attention,
            lw,
            cfg,
            max_seq,
            device_id,
            compile_plan,
            kernels
          )
        else
          w_tmpl = Nx.to_template(lw)

          audit =
            compile_plan.(
              :qsa_decode_dense,
              fn h, kc, vc, rk, bk, pos, w ->
                kernels.qsa_layer.(h, kc, vc, rk, bk, pos, w, dense_opts)
              end,
              [h1_tmpl, st.qsa_kv, st.qsa_kv, st.idx_k, st.idx_k, pos_tmpl, w_tmpl]
            )

          qsa_slots = Enum.slice(audit.donation, 1, 4)

          unless length(qsa_slots) == 4 and Enum.all?(qsa_slots, &donated_slot?/1) do
            raise "QSA state donation audit failed: #{inspect(audit.donation)}"
          end

          audit
        end
      end

    ple_audit =
      case ple_first do
        {_idx, ple_entry} ->
          p_opts = Layout.ple_opts_for(cfg, ple_entry)
          w_ple_tmpl = Nx.to_template(ple_entry.weights)

          audit =
            if PLE.offloaded?(ple_entry) do
              compile_plan.(
                :ple_decode_offload,
                fn h, emb, pc, pw -> kernels.ple_block_from_emb.(h, emb, pc, pw, p_opts) end,
                [h1_tmpl, emb1_tmpl, st.ple_conv, w_ple_tmpl]
              )
            else
              compile_plan.(
                :ple_decode,
                fn h, ids, pc, ph, pw -> kernels.ple_block.(h, ids, pc, ph, pw, p_opts) end,
                [h1_tmpl, ids1_tmpl, st.ple_conv, st.ple_hist, w_ple_tmpl]
              )
            end

          unless donated_slot?(Enum.at(audit.donation, 1)) do
            raise "PLE conv state donation audit failed: #{inspect(audit.donation)}"
          end

          audit

        nil ->
          nil
      end

    lm_head_shortlist = Map.get(model, :lm_head_shortlist)

    lm_audit =
      if match?(%Q2Shortlist{}, lm_head_shortlist) do
        shortlist_tmpl = Nx.to_template(lm_head_shortlist)

        sl_opts =
          b_opts
          |> Keyword.put(:shortlist_top_k, Map.get(model, :lm_head_shortlist_top_k) || 64)
          |> Keyword.put(:shortlist_force?, Map.get(model, :lm_head_shortlist_force?, false))

        compile_plan.(
          :final_mixer_decode_argmax_shortlist,
          fn h, fhc, lmh, sl ->
            kernels.final_mixer_decode_argmax_shortlist.(h, fhc, lmh, sl, sl_opts)
          end,
          [h1_tmpl, final_hc_tmpl, lm_head_tmpl, shortlist_tmpl]
        )
      else
        compile_plan.(
          :final_mixer_decode_argmax,
          fn h, fhc, lmh -> kernels.final_mixer_decode_argmax.(h, fhc, lmh, b_opts) end,
          [h1_tmpl, final_hc_tmpl, lm_head_tmpl]
        )
      end

    %{
      deltanet: List.first(dn_audits),
      qsa: List.first(qsa_audits),
      deltanet_variants: dn_audits,
      qsa_variants: qsa_audits,
      ple: ple_audit,
      lm_head: lm_audit
    }
  end

  defp donated_slot?(d), do: is_integer(d) and d >= 0
end
