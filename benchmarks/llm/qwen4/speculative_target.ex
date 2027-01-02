defmodule DarkFlameMaster.Benchmarks.LLM.Qwen4.SpeculativeTarget do
  @moduledoc """
  Qwen4 speculative tree verification, zero-copy commit, and `DraftAhead` /
  `PromptLookup` target execution callbacks with measured GPU allocation tracking.
  """

  import Bitwise

  alias DarkFlameMaster.{Backend, GPU, Speculative}
  alias DarkFlameMaster.GPU.BufferChecks
  alias DarkFlameMaster.Speculative.{DraftAhead, PromptLookup, VerifyTree}
  alias DarkFlameMaster.Benchmarks.LLM.Qwen4.{PLE, Schedule}

  @doc """
  Pre-allocates reusable fixed-`M` tape buffers on GPU so speculative verify and commit
  passes run with 0 runtime GPU buffer allocations across all layers.
  """
  def init_spec_tapes(cfg, m, opts \\ []) when is_integer(m) and m >= 2 and m <= 32 do
    backend = Keyword.get(opts, :backend, {Backend, device: :gpu})

    conv_dim =
      cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2 +
        cfg.linear_num_value_heads * cfg.linear_value_head_dim

    h_shape = {1, m, cfg.hc_dim}
    conv_in_shape = {1, m, conv_dim}
    dt_shape = {1, m, cfg.linear_num_value_heads, cfg.linear_value_head_dim}
    kt_shape = {1, m, cfg.linear_num_key_heads, cfg.linear_key_head_dim}
    gt_shape = {1, m, cfg.linear_num_value_heads}
    raw_k_shape = {1, m, cfg.indexer_head_dim}

    h_bin = :binary.copy(<<0, 0>>, Tuple.product(h_shape))
    conv_in_bin = :binary.copy(<<0, 0>>, Tuple.product(conv_in_shape))
    dt_bin = :binary.copy(<<0, 0, 0, 0>>, Tuple.product(dt_shape))
    kt_bin = :binary.copy(<<0, 0>>, Tuple.product(kt_shape))
    gt_bin = :binary.copy(<<0, 0, 0, 0>>, Tuple.product(gt_shape))
    raw_k_bin = :binary.copy(<<0, 0>>, Tuple.product(raw_k_shape))

    h_buf =
      h_bin |> Nx.from_binary(:bf16) |> Nx.reshape(h_shape) |> Nx.backend_transfer(backend)

    target_toks_buf =
      Nx.broadcast(Nx.tensor(0, type: :s64), {m}) |> Nx.backend_transfer(backend)

    layers =
      Enum.map(cfg.layer_types, fn
        :linear_attention ->
          ci =
            conv_in_bin
            |> Nx.from_binary(:bf16)
            |> Nx.reshape(conv_in_shape)
            |> Nx.backend_transfer(backend)

          dt =
            dt_bin
            |> Nx.from_binary(:f32)
            |> Nx.reshape(dt_shape)
            |> Nx.backend_transfer(backend)

          kt =
            kt_bin
            |> Nx.from_binary(:bf16)
            |> Nx.reshape(kt_shape)
            |> Nx.backend_transfer(backend)

          gt =
            gt_bin
            |> Nx.from_binary(:f32)
            |> Nx.reshape(gt_shape)
            |> Nx.backend_transfer(backend)

          {:linear, ci, dt, kt, gt}

        :full_attention ->
          rk =
            raw_k_bin
            |> Nx.from_binary(:bf16)
            |> Nx.reshape(raw_k_shape)
            |> Nx.backend_transfer(backend)

          {:attn, rk}
      end)

    ple =
      Map.new(cfg.ple_layers, fn {layer_idx, _ple_idx} ->
        pci =
          h_bin |> Nx.from_binary(:bf16) |> Nx.reshape(h_shape) |> Nx.backend_transfer(backend)

        {layer_idx, pci}
      end)

    %{
      m: m,
      h_buf: h_buf,
      target_toks_buf: target_toks_buf,
      layers: layers,
      ple: ple
    }
  end

  defp pad_tree_for_m(%VerifyTree{size: k} = tree, m) when k >= 1 and k <= m do
    if k == m do
      {tree.tokens, tree.parents, tree.depths, tree.tree_mask}
    else
      pad = m - k
      pad_masks = for j <- k..(m - 1), do: bor(1, bsl(1, j))

      {
        tree.tokens ++ List.duplicate(0, pad),
        tree.parents ++ List.duplicate(0, pad),
        tree.depths ++ List.duplicate(1, pad),
        tree.tree_mask ++ pad_masks
      }
    end
  end

  defp verify_layer_fn(sp, idx, :linear) do
    case Map.get(sp, :ver_fns_by_layer) do
      tuple when is_tuple(tuple) -> elem(tuple, idx)
      nil -> sp.dn_ver_fn
    end
  end

  defp verify_layer_fn(sp, idx, :attn) do
    case Map.get(sp, :ver_fns_by_layer) do
      tuple when is_tuple(tuple) -> elem(tuple, idx)
      nil -> sp.qsa_ver_fn
    end
  end

  @doc false
  def run_verify_layers(
        engine,
        sp,
        h0,
        ids_gpu,
        parents_gpu,
        pos_and_depths_gpu,
        tree_mask_gpu,
        caches,
        spec_tapes,
        tokens_host,
        parents_host
      ) do
    cfg = engine.model.config
    ple_hist_cpu = Map.get(caches, :ple_hist_cpu, %{})

    {h_final, new_layers_rev, new_tapes_rev, new_ple_tapes} =
      Enum.zip([
        0..(cfg.num_hidden_layers - 1),
        engine.model.layers,
        caches.layers,
        spec_tapes.layers
      ])
      |> Enum.reduce(
        {h0, [], [], spec_tapes.ple},
        fn {idx, lw, lstate, ltape}, {h, l_acc, t_acc, ple_t_acc} ->
          {h, ple_t_acc} =
            PLE.apply_verify_step(
              h,
              idx,
              cfg,
              engine.model.ple,
              sp.ple_ver_fns,
              tokens_host,
              parents_host,
              ids_gpu,
              parents_gpu,
              caches.ple,
              ple_hist_cpu,
              ple_t_acc
            )

          case {lstate, ltape} do
            {{:linear, cs, rs}, {:linear, ci_b, dt_b, kt_b, gt_b}} ->
              dn_ver_fn = verify_layer_fn(sp, idx, :linear)

              {h_n, ci_n, dt_n, kt_n, gt_n} =
                dn_ver_fn.(
                  Nx.donatable(h),
                  cs,
                  rs,
                  parents_gpu,
                  Nx.donatable(ci_b),
                  Nx.donatable(dt_b),
                  Nx.donatable(kt_b),
                  Nx.donatable(gt_b),
                  lw
                )

              {h_n, [{:linear, cs, rs} | l_acc], [{:linear, ci_n, dt_n, kt_n, gt_n} | t_acc],
               ple_t_acc}

            {{:attn, kc, vc, rk, bk}, {:attn, rk_b}} ->
              qsa_ver_fn = verify_layer_fn(sp, idx, :attn)

              {h_n, kc_n, vc_n, rkn} =
                qsa_ver_fn.(
                  Nx.donatable(h),
                  Nx.donatable(kc),
                  Nx.donatable(vc),
                  pos_and_depths_gpu,
                  tree_mask_gpu,
                  Nx.donatable(rk_b),
                  lw
                )

              {h_n, [{:attn, kc_n, vc_n, rk, bk} | l_acc], [{:attn, rkn} | t_acc], ple_t_acc}
          end
        end
      )

    new_caches = %{caches | layers: Enum.reverse(new_layers_rev)}

    new_tapes = %{
      spec_tapes
      | h_buf: h_final,
        layers: Enum.reverse(new_tapes_rev),
        ple: new_ple_tapes
    }

    {h_final, new_caches, new_tapes}
  end

  @doc false
  def run_commit_layers(
        engine,
        sp,
        ids_gpu,
        pos_and_depths_gpu,
        path_with_len_gpu,
        caches,
        spec_tapes,
        accepted_tokens_host
      ) do
    cfg = engine.model.config

    {new_layers_rev, new_ple, new_ple_hist_cpu} =
      Enum.zip([
        0..(cfg.num_hidden_layers - 1),
        engine.model.layers,
        caches.layers,
        spec_tapes.layers
      ])
      |> Enum.reduce(
        {[], caches.ple, Map.get(caches, :ple_hist_cpu, %{})},
        fn {idx, lw, lstate, ltape}, {l_acc, ple_acc, ple_hist_acc} ->
          {ple_acc, ple_hist_acc} =
            PLE.apply_commit_step(
              idx,
              engine.model.ple,
              sp,
              ids_gpu,
              path_with_len_gpu,
              accepted_tokens_host,
              spec_tapes.ple,
              ple_acc,
              ple_hist_acc
            )

          case {lstate, ltape} do
            {{:linear, cs, rs}, {:linear, ci, dt, kt, gt}} ->
              {cs_n, rs_n} =
                sp.dn_commit_fn.(
                  ci,
                  Nx.donatable(cs),
                  kt,
                  dt,
                  gt,
                  path_with_len_gpu,
                  Nx.donatable(rs)
                )

              {[{:linear, cs_n, rs_n} | l_acc], ple_acc, ple_hist_acc}

            {{:attn, kc, vc, rk, bk}, {:attn, rkn}} ->
              {_attn_hc, {_qkv, _qn, _kn, _iqn, idx_k_norm, _op}, _mhc, _mw} = lw

              {kc_n, vc_n, rk_n, bk_n} =
                sp.qsa_commit_fn.(
                  Nx.donatable(kc),
                  Nx.donatable(vc),
                  Nx.donatable(rk),
                  Nx.donatable(bk),
                  rkn,
                  pos_and_depths_gpu,
                  path_with_len_gpu,
                  idx_k_norm
                )

              {[{:attn, kc_n, vc_n, rk_n, bk_n} | l_acc], ple_acc, ple_hist_acc}
          end
        end
      )

    %{
      caches
      | layers: Enum.reverse(new_layers_rev),
        ple: new_ple,
        ple_hist_cpu: new_ple_hist_cpu
    }
  end

  @doc """
  Launches batched GPU tree verification asynchronously (without syncing) for `tree`
  starting at `pos_int`, returning a pending handle completed with
  `await_speculative_verify/1` and committed via `commit_speculative_verify/3`.
  """
  def launch_speculative_verify(engine, %VerifyTree{} = tree, pos_int, caches, spec_tapes) do
    m = spec_tapes.m
    cfg = engine.model.config

    if tree.size > m do
      raise ArgumentError,
            "VerifyTree size #{tree.size} exceeds compiled speculative node count #{m}"
    end

    if pos_int < 0 or pos_int + m > caches.max_seq or pos_int + m > cfg.indexer_budget do
      raise ArgumentError,
            "speculative verify range [#{pos_int}, #{pos_int + m}) exceeds max_seq=#{caches.max_seq} or indexer_budget=#{cfg.indexer_budget}"
    end

    {sp, engine} = Schedule.ensure_speculative_compiled(engine, m)
    backend = {Backend, device: :gpu, device_id: Map.get(engine, :device_id, 0)}

    {tokens_m, parents_m, depths_m, masks_m} = pad_tree_for_m(tree, m)

    ids_gpu = Nx.tensor([tokens_m], type: :s64) |> Nx.backend_transfer(backend)
    parents_gpu = Nx.tensor(parents_m, type: :s32) |> Nx.backend_transfer(backend)

    pos_and_depths_gpu =
      Nx.tensor([pos_int | depths_m], type: :s32) |> Nx.backend_transfer(backend)

    tree_mask_gpu = Nx.tensor(masks_m, type: :u32) |> Nx.backend_transfer(backend)

    caches =
      if Map.get(engine.model, :ple_offload, false),
        do: PLE.ensure_hist_cpu_seeded(caches, engine.model.ple),
        else: caches

    {:ok, mv0} = GPU.memory_info()
    h0 = sp.embed_ver_fn.(ids_gpu, Nx.donatable(spec_tapes.h_buf), engine.model.embed)

    {h_final, caches_ver, tapes_ver} =
      run_verify_layers(
        engine,
        sp,
        h0,
        ids_gpu,
        parents_gpu,
        pos_and_depths_gpu,
        tree_mask_gpu,
        caches,
        spec_tapes,
        tokens_m,
        parents_m
      )

    target_toks_gpu =
      sp.lm_ver_fn.(
        h_final,
        Nx.donatable(tapes_ver.target_toks_buf),
        engine.model.final_hc,
        engine.model.lm_head
      )

    {:ok, mv_launch_end} = GPU.memory_info()

    %{
      engine: engine,
      sp: sp,
      backend: backend,
      tree: tree,
      m: m,
      pos_int: pos_int,
      ids_gpu: ids_gpu,
      pos_and_depths_gpu: pos_and_depths_gpu,
      caches_ver: caches_ver,
      tapes_ver: tapes_ver,
      target_toks_gpu: target_toks_gpu,
      launch_alloc_delta: mv_launch_end.alloc_seq - mv0.alloc_seq
    }
  end

  @doc """
  Reads target next-token predictions from an in-flight `launch_speculative_verify/5`
  handle.
  """
  def await_speculative_verify(%{target_toks_gpu: target_toks_gpu, tree: tree} = pending) do
    {:ok, ma0} = GPU.memory_info()
    target_next_tokens = BufferChecks.read_tensor_flat_list_unpinned!(target_toks_gpu)
    {:ok, ma1} = GPU.memory_info()

    %{
      next_tokens: Enum.take(target_next_tokens, tree.size),
      alloc_delta: pending.launch_alloc_delta + (ma1.alloc_seq - ma0.alloc_seq)
    }
  end

  @doc """
  Commits `accept_path` in place across all Qwen4 KV, GDN, conv1d, and PLE states
  from a completed `launch_speculative_verify/5` handle.
  """
  def commit_speculative_verify(pending, accept_path, accepted_tokens_host) do
    accept_len = length(accept_path)
    padded_path = accept_path ++ List.duplicate(0, pending.m - accept_len)

    path_with_len_gpu =
      Nx.tensor([accept_len | padded_path], type: :s32) |> Nx.backend_transfer(pending.backend)

    {:ok, mc0} = GPU.memory_info()

    caches_committed =
      run_commit_layers(
        pending.engine,
        pending.sp,
        pending.ids_gpu,
        pending.pos_and_depths_gpu,
        path_with_len_gpu,
        pending.caches_ver,
        pending.tapes_ver,
        accepted_tokens_host
      )

    {:ok, mc1} = GPU.memory_info()
    commit_alloc_delta = mc1.alloc_seq - mc0.alloc_seq

    tapes_next = %{pending.tapes_ver | target_toks_buf: pending.target_toks_gpu}

    caches_next =
      Map.merge(caches_committed, %{
        pos: pending.pos_int + accept_len,
        max_seq: pending.engine.max_seq
      })

    {caches_next, tapes_next, pending.engine, commit_alloc_delta}
  end

  @doc """
  Executes one end-to-end speculative tree verify + lossless greedy accept + zero-copy
  commit step on `tree` starting at `pos_int`.
  """
  def run_speculative_step(engine, %VerifyTree{} = tree, pos_int, caches, spec_tapes) do
    pending = launch_speculative_verify(engine, tree, pos_int, caches, spec_tapes)

    %{next_tokens: next_tokens, alloc_delta: verify_alloc_delta} =
      await_speculative_verify(pending)

    greedy = Speculative.verify_greedy(tree, next_tokens)
    accepted_tokens_host = VerifyTree.path_tokens(tree, greedy.accept_path)

    {caches_next, tapes_next, engine_next, commit_alloc_delta} =
      commit_speculative_verify(pending, greedy.accept_path, accepted_tokens_host)

    {greedy, caches_next, tapes_next, engine_next, verify_alloc_delta + commit_alloc_delta}
  end

  @doc """
  Builds the `DraftAhead` target callback map backed by Qwen4 speculative verify,
  commit, and single-token fallback decode with measured allocation deltas.
  """
  def build_target(backend, pos_gpu_by_pos, decode_step_fn) when is_function(decode_step_fn, 6) do
    %{
      launch_verify: fn state, tree ->
        pending =
          launch_speculative_verify(
            state.engine,
            tree,
            state.pos_int,
            state.caches,
            state.tapes
          )

        {pending, Map.put(state, :pending, pending)}
      end,
      await_verify: fn pending ->
        await_speculative_verify(pending)
      end,
      commit_path: fn state, accept_path, accepted_tokens ->
        {caches_next, tapes_next, engine_next, commit_alloc_delta} =
          commit_speculative_verify(state.pending, accept_path, accepted_tokens)

        next_state = %{
          state
          | engine: engine_next,
            caches: caches_next,
            tapes: tapes_next,
            pos_int: caches_next.pos,
            pending: nil
        }

        {:ok, next_state, commit_alloc_delta}
      end,
      decode_one: fn state, tok_id ->
        t_gpu = Nx.tensor(tok_id, type: :s64) |> Nx.backend_transfer(backend)

        p_gpu =
          Map.get(pos_gpu_by_pos, state.pos_int) ||
            Nx.tensor(state.pos_int, type: :s64) |> Nx.backend_transfer(backend)

        {next_tok_gpu, caches_next, layer_alloc_delta} =
          decode_step_fn.(state.engine, t_gpu, p_gpu, state.pos_int, state.caches, [tok_id])

        next_id = Nx.to_number(next_tok_gpu)

        {%{next_token: next_id, alloc_delta: layer_alloc_delta},
         %{state | caches: caches_next, pos_int: state.pos_int + 1}}
      end
    }
  end

  @doc false
  def run_draft_ahead_generate_loop(
        engine,
        session,
        spec_m,
        first_id,
        prompt_len,
        decode_steps,
        caches,
        spec_tapes,
        pos_gpu_by_pos,
        backend,
        decode_step_fn
      ) do
    cfg = engine.model.config
    target = build_target(backend, pos_gpu_by_pos, decode_step_fn)

    init_state = %{
      engine: engine,
      caches: caches,
      tapes: spec_tapes,
      pos_int: prompt_len,
      pending: nil
    }

    do_draft_ahead_loop(
      session,
      target,
      init_state,
      first_id,
      decode_steps,
      spec_m,
      cfg.indexer_budget,
      []
    )
  end

  defp do_draft_ahead_loop(
         session,
         _target,
         state,
         _root,
         remaining,
         _spec_m,
         _indexer_budget,
         rev_emitted
       )
       when remaining <= 0 do
    {Enum.reverse(rev_emitted), session, state.engine}
  end

  defp do_draft_ahead_loop(
         session,
         target,
         state,
         root_tok,
         remaining,
         spec_m,
         indexer_budget,
         rev_emitted
       ) do
    can_verify? =
      remaining >= 2 and state.pos_int + spec_m <= state.caches.max_seq and
        state.pos_int + spec_m <= indexer_budget

    step_opts =
      if can_verify? do
        [remaining: remaining]
      else
        [remaining: 1]
      end

    {step_res, next_session, next_state} =
      DraftAhead.step(session, target, state, root_tok, step_opts)

    emitted = Enum.take(step_res.committed_tokens, remaining)
    n_emitted = length(emitted)

    do_draft_ahead_loop(
      next_session,
      target,
      next_state,
      step_res.bonus_token,
      remaining - n_emitted,
      spec_m,
      indexer_budget,
      Enum.reverse(emitted) ++ rev_emitted
    )
  end

  @doc false
  def run_speculative_generate_loop(
        engine,
        _mode,
        _m,
        _draft_len,
        _drafter,
        _ctx_tokens,
        rev_ids,
        _tok_gpu,
        _tok_id,
        _pos_int,
        remaining,
        _caches,
        _tapes,
        _pos_gpu_by_pos,
        _backend,
        _decode_step_fn,
        stats
      )
      when remaining <= 0 do
    {rev_ids, stats, engine}
  end

  def run_speculative_generate_loop(
        engine,
        mode,
        m,
        draft_len,
        custom_drafter,
        ctx_tokens,
        rev_ids,
        tok_gpu,
        tok_id,
        pos_int,
        remaining,
        caches,
        tapes,
        pos_gpu_by_pos,
        backend,
        decode_step_fn,
        stats
      ) do
    cfg = engine.model.config

    can_verify? =
      remaining >= 2 and pos_int + m <= caches.max_seq and pos_int + m <= cfg.indexer_budget

    tree =
      if can_verify? do
        cond do
          is_function(custom_drafter, 2) ->
            custom_drafter.(ctx_tokens, tok_id)

          mode == :prompt_lookup ->
            drafts =
              PromptLookup.draft_chain(ctx_tokens, draft_len: min(draft_len, remaining - 1))

            VerifyTree.from_chain(tok_id, drafts)

          mode == :tree_lookup ->
            PromptLookup.draft_tree(ctx_tokens,
              draft_len: min(draft_len, remaining - 1),
              max_nodes: m
            )
        end
      else
        nil
      end

    if tree != nil and tree.size >= 2 do
      {greedy, caches_next, tapes_next, engine_next, layer_alloc_delta} =
        run_speculative_step(engine, tree, pos_int, caches, tapes)

      emitted = Enum.take(greedy.committed_tokens, remaining)
      n_emitted = length(emitted)
      next_tok_id = greedy.bonus_token
      next_rem = remaining - n_emitted

      next_stats = %{
        stats
        | spec_steps: stats.spec_steps + 1,
          spec_emitted: stats.spec_emitted + n_emitted,
          spec_accepted_drafts:
            stats.spec_accepted_drafts + min(greedy.accepted_drafts, max(n_emitted - 1, 0)),
          spec_proposed_depth: stats.spec_proposed_depth + tree.max_depth,
          spec_layer_alloc_delta: stats.spec_layer_alloc_delta + layer_alloc_delta
      }

      run_speculative_generate_loop(
        engine_next,
        mode,
        m,
        draft_len,
        custom_drafter,
        ctx_tokens ++ emitted,
        Enum.reverse(emitted) ++ rev_ids,
        nil,
        next_tok_id,
        caches_next.pos,
        next_rem,
        caches_next,
        tapes_next,
        pos_gpu_by_pos,
        backend,
        decode_step_fn,
        next_stats
      )
    else
      t_gpu = tok_gpu || Nx.tensor(tok_id, type: :s64) |> Nx.backend_transfer(backend)

      p_gpu =
        Map.get(pos_gpu_by_pos, pos_int) ||
          Nx.tensor(pos_int, type: :s64) |> Nx.backend_transfer(backend)

      {next_tok_gpu, caches_next, _layer_alloc_delta} =
        decode_step_fn.(engine, t_gpu, p_gpu, pos_int, caches, [tok_id])

      next_tok_id = Nx.to_number(next_tok_gpu)
      next_stats = %{stats | fallback_decode_steps: stats.fallback_decode_steps + 1}

      run_speculative_generate_loop(
        engine,
        mode,
        m,
        draft_len,
        custom_drafter,
        ctx_tokens ++ [next_tok_id],
        [next_tok_id | rev_ids],
        next_tok_gpu,
        next_tok_id,
        pos_int + 1,
        remaining - 1,
        caches_next,
        tapes,
        pos_gpu_by_pos,
        backend,
        decode_step_fn,
        next_stats
      )
    end
  end
end
