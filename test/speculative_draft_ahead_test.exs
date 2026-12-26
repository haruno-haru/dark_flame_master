defmodule DarkFlameMaster.SpeculativeDraftAheadTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.{Attention, Backend, GPU, Metal4Plan, NN, Recurrence}

  alias DarkFlameMaster.Speculative.{
    DraftAhead,
    NeuralDrafter,
    Shortlist,
    VerifyBudget,
    VerifyTree
  }

  ## Helpers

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

  defp read_s32_unpinned!(%Nx.Tensor{} = tensor) do
    parent = self()
    tag = make_ref()

    {pid, mon} =
      spawn_monitor(fn -> send(parent, {tag, Nx.to_flat_list(tensor)}) end)

    receive do
      {^tag, list} ->
        receive do
          {:DOWN, ^mon, :process, ^pid, _} -> list
        end
    end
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

  defp hash_next_token(history, vocab_size), do: :erlang.phash2({:target, history}, vocab_size)

  defp autoregressive_greedy(prompt, count, oracle_fn) do
    Enum.reduce(1..count, {prompt, []}, fn _, {hist, acc} ->
      tok = oracle_fn.(hist)
      {hist ++ [tok], [tok | acc]}
    end)
    |> elem(1)
    |> Enum.reverse()
  end

  defp make_oracle_target(oracle_fn) do
    %{
      launch_verify: fn history, %VerifyTree{size: size} = tree ->
        toks =
          for idx <- 0..(size - 1) do
            path = VerifyTree.ancestors(tree, idx)
            oracle_fn.(history ++ VerifyTree.path_tokens(tree, path))
          end

        {toks, history}
      end,
      await_verify: fn toks -> %{next_tokens: toks, alloc_delta: 0} end,
      commit_path: fn history, _accept_path, accepted_tokens -> history ++ accepted_tokens end,
      decode_one: fn history, token_id ->
        {oracle_fn.(history ++ [token_id]), history ++ [token_id]}
      end
    }
  end

  defp peaked_logits(vocab_size, primary, secondary, p_hi, p_mid) do
    for v <- 0..(vocab_size - 1) do
      cond do
        v == primary -> p_hi
        v == secondary -> p_mid
        true -> -2.0
      end
    end
  end

  ## 1. NeuralDrafter + Shortlist + VerifyTree.from_mass + Stateful Rollback

  describe "NeuralDrafter.Model and Shortlist integration" do
    test "pre-gathers shortlisted lm_head rows (>86% BW cut) and builds valid VerifyTree" do
      vocab_size = 64
      hidden_dim = 8
      lm_head = det_tensor({vocab_size, hidden_dim}, :f32, 101, 1.0)
      shortlist = Shortlist.build([2, 5, 11, 19, 31], [47, 59], vocab_size: vocab_size)

      qwen_sl = Shortlist.build(Enum.to_list(0..32_767), [240_000, 248_000], vocab_size: 248_320)
      assert Shortlist.bandwidth_reduction(qwen_sl).reduction_fraction > 0.86

      step_fn = fn hist, tok ->
        next_hist = hist ++ [tok]
        {det_tensor({hidden_dim}, :f32, :erlang.phash2(next_hist), 1.0), next_hist}
      end

      model =
        NeuralDrafter.Model.new(
          step_fn: step_fn,
          model_state: [2, 5],
          lm_head: lm_head,
          shortlist: shortlist,
          max_nodes: 10,
          top_k: 3,
          draft_ahead_branches: 2
        )

      assert model.short_lm_head.shape == {shortlist.size, hidden_dim}

      {:ok, draft, model_after} = NeuralDrafter.draft(NeuralDrafter.Model, model, 11)
      tree = draft.tree

      assert tree.size >= 2 and tree.size <= 10
      assert hd(tree.tokens) == 11
      assert draft.shortlist == shortlist
      assert draft.draft_indexing == :child
      assert length(draft.continuations) >= 1

      for tok <- tl(tree.tokens), do: assert(Shortlist.member?(shortlist, tok))

      model_updated = NeuralDrafter.Model.update_shortlist(model_after, [61, 63])
      assert model_updated.shortlist.size == shortlist.size + 2
      assert model_updated.short_lm_head.shape == {shortlist.size + 2, hidden_dim}
    end

    test "stateful commit_path stays bit-exact on partial accept and full reject without prefix recompute" do
      vocab_size = 16
      counter = :atomics.new(1, signed: false)

      step_fn = fn hist, tok ->
        :atomics.add(counter, 1, 1)
        next_hist = hist ++ [tok]
        t1 = rem(:erlang.phash2({:d1, next_hist}, vocab_size), vocab_size)
        t2 = rem(t1 + 3, vocab_size)
        {peaked_logits(vocab_size, t1, t2, 4.5, 3.2), next_hist}
      end

      init_prefix = [1, 4, 7]

      model0 =
        NeuralDrafter.Model.new(
          step_fn: step_fn,
          model_state: init_prefix,
          vocab_size: vocab_size,
          max_nodes: 8,
          top_k: 2
        )

      # Partial acceptance of internal node: 0 extra step_fn calls on commit
      {:ok, d1, m1_pending} = NeuralDrafter.draft(NeuralDrafter.Model, model0, 9)
      calls_before_commit = :atomics.get(counter, 1)
      partial_path = [0, 1]
      partial_tokens = VerifyTree.path_tokens(d1.tree, partial_path)

      {:ok, m1_committed} =
        NeuralDrafter.commit_path(NeuralDrafter.Model, m1_pending, partial_path, partial_tokens)

      assert :atomics.get(counter, 1) == calls_before_commit
      assert m1_committed.model_state == init_prefix ++ partial_tokens

      # Full rejection (only root [0] accepted): 0 extra step_fn calls, exact rollback
      {:ok, _d2, m2_pending} = NeuralDrafter.draft(NeuralDrafter.Model, m1_committed, 12)
      calls_before_reject = :atomics.get(counter, 1)
      {:ok, m2_rejected} = NeuralDrafter.commit_path(NeuralDrafter.Model, m2_pending, [0], [12])

      assert :atomics.get(counter, 1) == calls_before_reject
      assert m2_rejected.model_state == init_prefix ++ partial_tokens ++ [12]

      # Predicted leaf acceptance and advance/2 match sequential replay bit-for-bit
      {:ok, d3, m3_pending} = NeuralDrafter.draft(NeuralDrafter.Model, m2_rejected, 3)
      {pred_path, _pred_bonus} = hd(d3.continuations)
      pred_tokens = VerifyTree.path_tokens(d3.tree, pred_path)

      {:ok, m3_leaf} =
        NeuralDrafter.commit_path(NeuralDrafter.Model, m3_pending, pred_path, pred_tokens)

      {:ok, m3_adv} = NeuralDrafter.advance(NeuralDrafter.Model, m3_leaf, [5, 6])

      assert m3_adv.model_state == init_prefix ++ partial_tokens ++ [12] ++ pred_tokens ++ [5, 6]
      assert m3_adv.pending == nil
    end

    test "PromptLookup adapter satisfies NeuralDrafter contract losslessly under DraftAhead" do
      pattern = [4, 8, 12, 16, 20, 24]
      prompt = pattern ++ [4, 8]
      oracle = fn hist -> Enum.at(pattern, rem(length(hist), length(pattern))) end
      ref = autoregressive_greedy(prompt, 30, oracle)

      drafter = NeuralDrafter.from_prompt_lookup(Enum.drop(prompt, -1), mode: :tree)
      budget = VerifyBudget.new(alpha: 0.85, max_draft_len: 5, t_decode_ms: 2.0)

      session =
        DraftAhead.new(drafter,
          budget: budget,
          max_nodes: 8,
          draft_ahead?: true,
          record_timing?: false
        )

      {res, final_session, _target_st} =
        DraftAhead.generate(
          session,
          make_oracle_target(oracle),
          Enum.drop(prompt, -1),
          List.last(prompt),
          30
        )

      assert res.tokens == ref
      assert final_session.stats.spec_steps >= 3
      assert final_session.stats.accepted_drafts >= 20
      assert final_session.stats.draft_ahead_hits > 0
    end
  end

  ## 2. Three-Part DraftAhead: Greedy, Stochastic & VerifyBudget Closed-Loop

  describe "DraftAhead lossless equivalence and closed-loop VerifyBudget" do
    test "matches T=1 greedy decoding exactly across hits, misses, rollbacks, inline and task overlap" do
      vocab_size = 24
      oracle = &hash_next_token(&1, vocab_size)
      prompt = [1, 3, 5, 7]
      gen_n = 40
      ref = autoregressive_greedy(prompt, gen_n, oracle)

      step_fn = fn hist, tok ->
        next_hist = hist ++ [tok]
        true_next = oracle.(next_hist)

        pred =
          if rem(length(next_hist), 5) == 0,
            do: rem(true_next + 7, vocab_size),
            else: true_next

        {peaked_logits(vocab_size, pred, rem(pred + 1, vocab_size), 7.0, 2.0), next_hist}
      end

      for overlap_mode <- [:inline, :task] do
        drafter =
          NeuralDrafter.from_model(
            step_fn: step_fn,
            model_state: Enum.drop(prompt, -1),
            vocab_size: vocab_size,
            max_nodes: 6,
            top_k: 2
          )

        budget =
          VerifyBudget.new(
            alpha: 0.80,
            t_decode_ms: 5.0,
            verify_costs_ms: %{1 => 5.0, 4 => 6.5, 6 => 7.5},
            max_draft_len: 5
          )

        session =
          DraftAhead.new(drafter,
            budget: budget,
            max_nodes: 6,
            draft_ahead?: true,
            overlap: overlap_mode,
            record_timing?: false
          )

        target =
          if overlap_mode == :inline do
            make_oracle_target(oracle)
          else
            %{
              verify: fn history, %VerifyTree{size: size} = tree ->
                toks =
                  for idx <- 0..(size - 1) do
                    path = VerifyTree.ancestors(tree, idx)
                    oracle.(history ++ VerifyTree.path_tokens(tree, path))
                  end

                {toks, history}
              end,
              commit_path: fn history, _path, accepted -> history ++ accepted end,
              decode_one: fn history, tok -> {oracle.(history ++ [tok]), history ++ [tok]} end
            }
          end

        {res, final_session, final_target_hist} =
          DraftAhead.generate(session, target, Enum.drop(prompt, -1), List.last(prompt), gen_n)

        assert res.tokens == ref
        assert final_session.stats.draft_ahead_attempts > 0
        assert final_session.stats.draft_ahead_hits > 0
        assert final_session.stats.draft_ahead_misses > 0
        assert final_target_hist == prompt ++ Enum.drop(ref, -1)

        {:ok, flushed} =
          NeuralDrafter.advance(
            final_session.drafter_mod,
            final_session.drafter_state,
            Enum.reverse(final_session.pending_sync_tokens)
          )

        assert flushed.model_state == final_target_hist
      end
    end

    test "preserves exact stochastic target marginals with Shortlist and VerifyTree.from_mass" do
      target_dist = [0.20, 0.25, 0.15, 0.20, 0.10, 0.10]
      shortlist = Shortlist.build([1, 3], [5], vocab_size: 6)
      draft_short_probs = [0.65, 0.25, 0.10]

      drafter =
        NeuralDrafter.from_model(
          step_fn: fn st, _tok -> {{:probs, draft_short_probs}, st} end,
          model_state: :ok,
          vocab_size: 6,
          shortlist: shortlist,
          max_nodes: 4,
          top_k: 2
        )

      target = %{
        launch_verify: fn st, %VerifyTree{size: size} ->
          {List.duplicate(target_dist, size), st}
        end,
        await_verify: fn probs -> probs end,
        commit_path: fn st, _path, _toks -> st end,
        decode_one: fn st, _tok -> {target_dist, st} end
      }

      budget =
        VerifyBudget.new(
          alpha: 0.70,
          t_decode_ms: 10.0,
          verify_costs_ms: %{1 => 10.0, 2 => 10.5, 4 => 11.5},
          max_draft_len: 3
        )

      session =
        DraftAhead.new(drafter,
          budget: budget,
          mode: :stochastic,
          rng_state: :rand.seed_s(:exsss, {31, 41, 59}),
          max_nodes: 4,
          draft_ahead?: true,
          record_timing?: false
        )

      trials = 15_000
      {res, final_session, _} = DraftAhead.generate(session, target, :ok, 0, trials)

      assert length(res.tokens) == trials
      assert final_session.stats.draft_ahead_hits > 0
      assert final_session.stats.accepted_drafts > 0

      counts = Enum.frequencies(res.tokens)

      for {expected_p, tok} <- Enum.with_index(target_dist) do
        assert_in_delta Map.get(counts, tok, 0) / trials, expected_p, 0.015
      end
    end

    test "VerifyBudget auto-disables to T=1 on low acceptance, syncs drafter lazily, and recovers on probes" do
      vocab_size = 16

      oracle = fn hist ->
        if length(hist) < 28 do
          rem(:erlang.phash2({:chaos, hist}, vocab_size), vocab_size)
        else
          rem(List.last(hist) + 1, vocab_size)
        end
      end

      step_fn = fn hist, tok ->
        next_hist = hist ++ [tok]
        pred = rem(tok + 1, vocab_size)
        {peaked_logits(vocab_size, pred, rem(tok + 2, vocab_size), 8.0, 1.0), next_hist}
      end

      prompt = [2, 3, 4]
      gen_n = 75
      ref = autoregressive_greedy(prompt, gen_n, oracle)

      drafter =
        NeuralDrafter.from_model(
          step_fn: step_fn,
          model_state: Enum.drop(prompt, -1),
          vocab_size: vocab_size,
          max_nodes: 5,
          top_k: 1
        )

      budget =
        VerifyBudget.new(
          alpha: 0.70,
          ema_weight: 0.45,
          t_decode_ms: 10.0,
          t_draft_ms: 0.5,
          verify_costs_ms: %{1 => 10.0, 2 => 12.5, 5 => 16.0},
          max_draft_len: 4,
          probe_interval: 5,
          probe_draft_len: 2
        )

      session =
        DraftAhead.new(drafter,
          budget: budget,
          max_nodes: 5,
          draft_ahead?: true,
          record_timing?: false
        )

      {res, final_session, final_hist} =
        DraftAhead.generate(
          session,
          make_oracle_target(oracle),
          Enum.drop(prompt, -1),
          List.last(prompt),
          gen_n
        )

      assert res.tokens == ref
      assert final_session.stats.budget_disabled_steps >= 5
      assert final_session.stats.budget_probe_steps >= 1
      assert final_session.stats.fallback_steps >= 5
      assert final_session.budget.state == :active
      assert final_session.stats.accepted_drafts >= 15

      {:ok, synced} =
        NeuralDrafter.advance(
          final_session.drafter_mod,
          final_session.drafter_state,
          Enum.reverse(final_session.pending_sync_tokens)
        )

      assert synced.model_state == final_hist
    end
  end

  ## 3. Real Metal 4 GPU End-to-End 2-Layer Hybrid Target (GdnTape + kv_compact_path)

  describe "Metal 4 GPU end-to-end 2-layer hybrid target with DraftAhead" do
    defp build_hybrid_weights(cfg) do
      %{v: v, d: d, hk: hk, hv: hv, dk: dk, dv: dv, k_conv: k_conv, h_q: h_q, h_kv: h_kv, dh: dh} =
        cfg

      qkv_gdn_dim = 2 * hk * dk + hv * dv

      %{
        embed: det_tensor({v, d}, :bf16, 1, 0.4) |> to_gpu(),
        w_gdn_in: det_tensor({qkv_gdn_dim, d}, :bf16, 2, 0.25) |> to_gpu(),
        w_conv: det_tensor({qkv_gdn_dim, k_conv}, :bf16, 3, 0.3) |> to_gpu(),
        w_a: det_tensor({hv, d}, :bf16, 4, 0.15) |> to_gpu(),
        w_b: det_tensor({hv, d}, :bf16, 5, 0.2) |> to_gpu(),
        a_log: det_tensor({hv}, :f32, 12, 0.1) |> to_gpu(),
        dt_bias: det_tensor({hv}, :bf16, 13, 0.1) |> to_gpu(),
        w_gdn_out: det_tensor({d, hv * dv}, :bf16, 6, 0.25) |> to_gpu(),
        w_q: det_tensor({h_q * dh, d}, :bf16, 7, 0.25) |> to_gpu(),
        w_k: det_tensor({h_kv * dh, d}, :bf16, 8, 0.25) |> to_gpu(),
        w_v: det_tensor({h_kv * dh, d}, :bf16, 9, 0.25) |> to_gpu(),
        w_o: det_tensor({d, h_q * dh}, :bf16, 10, 0.25) |> to_gpu(),
        lm_head: det_tensor({v, d}, :bf16, 11, 0.35) |> to_gpu()
      }
    end

    defp hybrid_linear(x_2d, w_out_in), do: Nx.dot(x_2d, [1], w_out_in, [1])

    defp gdn_projections(h0, ww, cfg, len) do
      %{hk: hk, hv: hv, dk: dk, dv: dv} = cfg
      qkv_dim = 2 * hk * dk + hv * dv
      gdn_in = hybrid_linear(h0, ww.w_gdn_in) |> Nx.reshape({1, len, qkv_dim})
      a_in = hybrid_linear(h0, ww.w_a) |> Nx.reshape({1, len, hv})
      b_in = hybrid_linear(h0, ww.w_b) |> Nx.reshape({1, len, hv})
      {gdn_in, a_in, b_in}
    end

    defp split_gdn_qkv(c_out, cfg, len) do
      %{hk: hk, hv: hv, dk: dk, dv: dv} = cfg
      k_dim = hk * dk
      v_dim = hv * dv

      {
        Nx.slice_along_axis(c_out, 0, k_dim, axis: 2) |> Nx.reshape({1, len, hk, dk}),
        Nx.slice_along_axis(c_out, k_dim, k_dim, axis: 2) |> Nx.reshape({1, len, hk, dk}),
        Nx.slice_along_axis(c_out, 2 * k_dim, v_dim, axis: 2) |> Nx.reshape({1, len, hv, dv})
      }
    end

    defp gqa_forward(h1, kc, vc, pos_arg, pos_s, tmask, ww, cfg, len) do
      %{h_q: h_q, h_kv: h_kv, dh: dh} = cfg
      q_a = hybrid_linear(h1, ww.w_q) |> Nx.reshape({1, len, h_q, dh})
      k_a = hybrid_linear(h1, ww.w_k) |> Nx.reshape({1, len, h_kv, dh})
      v_a = hybrid_linear(h1, ww.w_v) |> Nx.reshape({1, len, h_kv, dh})

      {q_rot, kc_n, vc_n} =
        Attention.qkv_post_ex(q_a, k_a, v_a, kc, vc,
          rotary_dim: div(dh, 2),
          pos: pos_arg,
          q_layout: :bshd,
          kv_layout: :bhsd
        )

      gqa_opts =
        [q_layout: :bshd, kv_layout: :bhsd] ++ if(tmask != nil, do: [tree_mask: tmask], else: [])

      attn_y = Attention.flash_gqa(q_rot, kc_n, vc_n, pos_s, nil, gqa_opts)
      h2 = Nx.add(h1, hybrid_linear(Nx.reshape(attn_y, {len, h_q * dh}), ww.w_o))
      {h2, kc_n, vc_n}
    end

    defp compile_hybrid_gpu_model(cfg, w, m) do
      %{hk: hk, hv: hv, dk: dk, dv: dv, k_conv: k_conv, h_kv: h_kv, dh: dh, cap: cap} = cfg
      qkv_dim = 2 * hk * dk + hv * dv
      v_dim = hv * dv
      w_tmpl = Map.new(w, fn {k, t} -> {k, Nx.to_template(t)} end)
      c_opts = [device: :gpu, sync: false, metal4_native: true]
      t_cs = Nx.template({1, k_conv - 1, qkv_dim}, :bf16)
      t_gs = Nx.template({1, hv, dv, dk}, :f32)
      t_kv = Nx.template({1, h_kv, cap, dh}, :bf16)
      st_don = {Nx.donatable(t_cs), Nx.donatable(t_gs), Nx.donatable(t_kv), Nx.donatable(t_kv)}
      st_ver = {t_cs, t_gs, Nx.donatable(t_kv), Nx.donatable(t_kv)}

      tape_t =
        {Nx.template({1, m, qkv_dim}, :bf16), Nx.template({1, m, hv, dv}, :f32),
         Nx.template({1, m, hk, dk}, :bf16), Nx.template({1, m, hv}, :f32)}

      tape_don =
        tape_t |> Tuple.to_list() |> Enum.map(&Nx.donatable/1) |> List.to_tuple()

      decode_fn = fn tok_id, pos, {conv_st, gdn_st, kc, vc}, ww ->
        h0 = Nx.take(ww.embed, Nx.reshape(tok_id, {1}), axis: 0)
        {gdn_in, a_in, b_in} = gdn_projections(h0, ww, cfg, 1)
        {c_out, conv_n} = NN.causal_depthwise_conv1d(gdn_in, ww.w_conv, conv_st)
        {q_g, k_g, v_g} = split_gdn_qkv(c_out, cfg, 1)

        {gdn_y, gdn_n} =
          Recurrence.gated_delta_from_ab(q_g, k_g, v_g, a_in, b_in, ww.a_log, ww.dt_bias, gdn_st,
            normalize_qk: true
          )

        h1 = Nx.add(h0, hybrid_linear(Nx.reshape(gdn_y, {1, v_dim}), ww.w_gdn_out))
        {h2, kc_n, vc_n} = gqa_forward(h1, kc, vc, pos, pos, nil, ww, cfg, 1)
        next_tok = hybrid_linear(h2, ww.lm_head) |> Nx.argmax(axis: -1) |> Nx.reshape({})
        {next_tok, {conv_n, gdn_n, kc_n, vc_n}}
      end

      verify_fn = fn ids,
                     pars,
                     pos_d,
                     tmask,
                     {conv_st, gdn_st, kc, vc},
                     {cx_b, dt_b, kt_b, gt_b},
                     out_b,
                     ww ->
        h0 = Nx.take(ww.embed, ids, axis: 0)
        {gdn_in, a_in, b_in} = gdn_projections(h0, ww, cfg, m)
        c_out = NN.causal_depthwise_conv1d(gdn_in, ww.w_conv, conv_st, tree_parents: pars)
        {q_g, k_g, v_g} = split_gdn_qkv(c_out, cfg, m)

        {gdn_y, d_t, k_t, g_t} =
          Recurrence.gated_delta_from_ab_verify_tree(
            q_g,
            k_g,
            v_g,
            a_in,
            b_in,
            ww.a_log,
            ww.dt_bias,
            gdn_st,
            pars,
            normalize_qk: true
          )

        h1 = Nx.add(h0, hybrid_linear(Nx.reshape(gdn_y, {m, v_dim}), ww.w_gdn_out))
        pos_s = pos_d |> Nx.slice([0], [1]) |> Nx.reshape({})
        {h2, kc_v, vc_v} = gqa_forward(h1, kc, vc, pos_d, pos_s, tmask, ww, cfg, m)
        next_toks = hybrid_linear(h2, ww.lm_head) |> Nx.argmax(axis: -1) |> Nx.as_type(:s32)

        tapes =
          {Nx.put_slice(cx_b, [0, 0, 0], gdn_in), Nx.put_slice(dt_b, [0, 0, 0, 0], d_t),
           Nx.put_slice(kt_b, [0, 0, 0, 0], k_t), Nx.put_slice(gt_b, [0, 0, 0], g_t)}

        {Nx.put_slice(out_b, [0], next_toks), kc_v, vc_v, tapes}
      end

      commit_fn = fn pos_d, pwl, {conv_st, gdn_st, kc, vc}, {cx_t, dt_t, kt_t, gt_t} ->
        pos_s = pos_d |> Nx.slice([0], [1]) |> Nx.reshape({})
        alen = pwl |> Nx.slice([0], [1]) |> Nx.reshape({})
        path = Nx.slice(pwl, [1], [m])
        cs = NN.commit_conv1d_path(cx_t, conv_st, pwl)
        gs = Recurrence.gated_delta_commit_path(kt_t, dt_t, gt_t, pwl, gdn_st)
        {kc_n, vc_n} = Attention.compact_kv_path(kc, vc, pos_s, path, alen, kv_layout: :bhsd)
        {cs, gs, kc_n, vc_n}
      end

      %{
        decode:
          DarkFlameMaster.compile(
            decode_fn,
            [Nx.template({}, :s64), Nx.template({}, :s64), st_don, w_tmpl],
            c_opts
          ),
        verify:
          DarkFlameMaster.compile(
            verify_fn,
            [
              Nx.template({m}, :s64),
              Nx.template({m}, :s32),
              Nx.template({1 + m}, :s32),
              Nx.template({m}, :u32),
              st_ver,
              tape_don,
              Nx.donatable(Nx.template({m}, :s32)),
              w_tmpl
            ],
            c_opts
          ),
        commit:
          DarkFlameMaster.compile(
            commit_fn,
            [Nx.template({1 + m}, :s32), Nx.template({1 + m}, :s32), st_don, tape_t],
            c_opts
          )
      }
    end

    defp zeros_gpu(shape, type), do: Nx.broadcast(Nx.tensor(0, type: type), shape) |> to_gpu()

    defp init_hybrid_state(cfg, m) do
      %{hk: hk, hv: hv, dk: dk, dv: dv, k_conv: k_conv, h_kv: h_kv, dh: dh, cap: cap} = cfg
      qkv_dim = 2 * hk * dk + hv * dv

      %{
        pos: 0,
        kv_rec:
          {zeros_gpu({1, k_conv - 1, qkv_dim}, :bf16), zeros_gpu({1, hv, dv, dk}, :f32),
           zeros_gpu({1, h_kv, cap, dh}, :bf16), zeros_gpu({1, h_kv, cap, dh}, :bf16)},
        tapes:
          {zeros_gpu({1, m, qkv_dim}, :bf16), zeros_gpu({1, m, hv, dv}, :f32),
           zeros_gpu({1, m, hk, dk}, :bf16), zeros_gpu({1, m, hv}, :f32)},
        out_buf: zeros_gpu({m}, :s32),
        pending: nil
      }
    end

    defp don_tuple(tup),
      do: tup |> Tuple.to_list() |> Enum.map(&Nx.donatable/1) |> List.to_tuple()

    defp prefill_hybrid(compiled, w, cfg, m, prompt) do
      Enum.reduce(prompt, {nil, init_hybrid_state(cfg, m)}, fn tok, {_prev, st} ->
        {nt, next_kvr} =
          compiled.decode.(
            Nx.tensor(tok, type: :s64) |> to_gpu(),
            Nx.tensor(st.pos, type: :s64) |> to_gpu(),
            don_tuple(st.kv_rec),
            w
          )

        {Nx.to_number(nt), %{st | pos: st.pos + 1, kv_rec: next_kvr}}
      end)
    end

    defp build_hybrid_target(compiled, w, m) do
      %{
        launch_verify: fn st, tree ->
          pad = m - tree.size
          ids_g = Nx.tensor(tree.tokens ++ List.duplicate(0, pad), type: :s64) |> to_gpu()
          pars_g = Nx.tensor(tree.parents ++ List.duplicate(0, pad), type: :s32) |> to_gpu()

          pos_d_g =
            Nx.tensor([st.pos | tree.depths ++ List.duplicate(0, pad)], type: :s32) |> to_gpu()

          mask_g = Nx.tensor(tree.tree_mask ++ List.duplicate(1, pad), type: :u32) |> to_gpu()
          {cs, gs, kc, vc} = st.kv_rec
          {:ok, mv0} = GPU.memory_info()

          {out_b, kc_v, vc_v, tapes_v} =
            compiled.verify.(
              ids_g,
              pars_g,
              pos_d_g,
              mask_g,
              {cs, gs, Nx.donatable(kc), Nx.donatable(vc)},
              don_tuple(st.tapes),
              Nx.donatable(st.out_buf),
              w
            )

          p = %{tree_size: tree.size, out_buf: out_b, pos_d_g: pos_d_g, mv0_seq: mv0.alloc_seq}
          {p, %{st | kv_rec: {cs, gs, kc_v, vc_v}, tapes: tapes_v, out_buf: nil, pending: p}}
        end,
        await_verify: fn p ->
          toks = p.out_buf |> read_s32_unpinned!() |> Enum.take(p.tree_size)
          {:ok, mv1} = GPU.memory_info()
          %{next_tokens: toks, alloc_delta: mv1.alloc_seq - p.mv0_seq}
        end,
        commit_path: fn st, accept_path, _accepted_tokens ->
          alen = length(accept_path)

          pwl_g =
            Nx.tensor([alen | accept_path ++ List.duplicate(0, m - alen)], type: :s32) |> to_gpu()

          {:ok, mc0} = GPU.memory_info()
          next_kvr = compiled.commit.(st.pending.pos_d_g, pwl_g, don_tuple(st.kv_rec), st.tapes)
          {:ok, mc1} = GPU.memory_info()

          {:ok,
           %{
             st
             | pos: st.pos + alen,
               kv_rec: next_kvr,
               out_buf: st.pending.out_buf,
               pending: nil
           }, mc1.alloc_seq - mc0.alloc_seq}
        end,
        decode_one: fn st, tok_id ->
          {nt, next_kvr} =
            compiled.decode.(
              Nx.tensor(tok_id, type: :s64) |> to_gpu(),
              Nx.tensor(st.pos, type: :s64) |> to_gpu(),
              don_tuple(st.kv_rec),
              w
            )

          {Nx.to_number(nt), %{st | pos: st.pos + 1, kv_rec: next_kvr}}
        end
      }
    end

    @tag :gpu
    test "achieves exact greedy parity, 0 runtime GPU allocs, and draft-ahead hits/misses on Metal 4" do
      if metal4_enabled?() do
        cfg = %{
          v: 128,
          d: 64,
          hk: 2,
          hv: 4,
          dk: 32,
          dv: 32,
          k_conv: 4,
          h_q: 4,
          h_kv: 2,
          dh: 32,
          cap: 96
        }

        m = 8
        prompt = [5, 17, 23, 41]
        gen_n = 24

        w = build_hybrid_weights(cfg)
        compiled = compile_hybrid_gpu_model(cfg, w, m)
        fb_before = Map.get(Metal4Plan.bridge_info(), :fallback_count, 0)

        {first_tok, st_ref0} = prefill_hybrid(compiled, w, cfg, m, prompt)
        target = build_hybrid_target(compiled, w, m)

        {rev_ref, _} =
          Enum.reduce(1..gen_n, {[], first_tok, st_ref0}, fn _, {acc, tok, st} ->
            {next_tok, st_next} = target.decode_one.(st, tok)
            {[next_tok | acc], next_tok, st_next}
          end)
          |> then(fn {acc, _tok, st} -> {acc, st} end)

        ref_tokens = Enum.reverse(rev_ref)
        ref_seq = List.to_tuple([first_tok | ref_tokens])

        shortlist =
          Shortlist.build(Enum.uniq([first_tok | ref_tokens] ++ Enum.to_list(0..23)), prompt,
            vocab_size: cfg.v
          )

        drafter_step = fn pos_idx, _tok ->
          next_pos = pos_idx + 1

          {pred, alt} =
            if next_pos < tuple_size(ref_seq) do
              true_tok = elem(ref_seq, next_pos)
              chosen = if rem(next_pos, 7) == 0, do: rem(true_tok + 1, cfg.v), else: true_tok

              c_sl =
                if Shortlist.member?(shortlist, chosen),
                  do: chosen,
                  else: hd(shortlist.active_ids)

              {c_sl, Enum.find(shortlist.active_ids, c_sl, &(&1 != c_sl))}
            else
              {hd(shortlist.active_ids), Enum.at(shortlist.active_ids, 1)}
            end

          {:ok, s_pred} = Shortlist.to_short_id(shortlist, pred)
          {:ok, s_alt} = Shortlist.to_short_id(shortlist, alt)
          {{:top_k_logits, [{s_pred, 7.5}, {s_alt, 2.0}]}, next_pos}
        end

        # Warm up Metal 4 scratch buffers once before measuring 0 runtime allocs
        {_w_ft, st_warm} = prefill_hybrid(compiled, w, cfg, m, prompt)
        {w_p, st_wv} = target.launch_verify.(st_warm, VerifyTree.from_chain(first_tok, [1, 2]))
        _ = target.await_verify.(w_p)
        {:ok, _st_wc, _} = target.commit_path.(st_wv, [0], [first_tok])
        :ok = GPU.sync()

        for draft_ahead? <- [false, true] do
          {_ft, st_prefill} = prefill_hybrid(compiled, w, cfg, m, prompt)

          drafter =
            NeuralDrafter.from_model(
              step_fn: drafter_step,
              model_state: 0,
              vocab_size: cfg.v,
              shortlist: shortlist,
              max_nodes: m,
              top_k: 2
            )

          budget =
            VerifyBudget.new(
              alpha: 0.85,
              t_decode_ms: 2.0,
              verify_costs_ms: %{1 => 2.0, 4 => 2.4, 8 => 2.9},
              max_draft_len: m - 1
            )

          session =
            DraftAhead.new(drafter,
              budget: budget,
              max_nodes: m,
              draft_ahead?: draft_ahead?,
              overlap: :inline
            )

          {res, final_session, _st_end} =
            DraftAhead.generate(session, target, st_prefill, first_tok, gen_n)

          assert res.tokens == ref_tokens
          assert final_session.stats.alloc_delta_total == 0
          assert final_session.stats.spec_steps >= 3
          assert final_session.stats.accepted_drafts >= 14

          if draft_ahead? do
            assert final_session.stats.draft_ahead_attempts > 0
            assert final_session.stats.draft_ahead_hits > 0
            assert final_session.stats.draft_ahead_misses > 0
          else
            assert final_session.stats.draft_ahead_attempts == 0
          end
        end

        assert Map.get(Metal4Plan.bridge_info(), :fallback_count, 0) == fb_before
      end
    end
  end
end
