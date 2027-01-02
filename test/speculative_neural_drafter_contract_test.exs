unless Code.ensure_loaded?(Benchmarks.LLM.Safetensors) do
  Code.require_file("../benchmarks/llm/safetensors.ex", __DIR__)
end

unless Code.ensure_loaded?(DarkFlameMaster.Benchmarks.LLM.Qwen4) do
  Code.require_file("../benchmarks/llm/qwen4.ex", __DIR__)
end

defmodule DarkFlameMaster.SpeculativeNeuralDrafterContractTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.{GPU, Metal4Plan}
  alias DarkFlameMaster.Benchmarks.LLM.Qwen4
  alias DarkFlameMaster.TestSupport.Qwen4Fixture

  alias DarkFlameMaster.Speculative.{
    DraftAhead,
    NeuralDrafter,
    Shortlist,
    VerifyBudget,
    VerifyTree
  }

  alias DarkFlameMaster.Speculative.NeuralDrafter.Transformer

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

  defp make_budget(max_draft_len) do
    VerifyBudget.new(
      alpha: 0.85,
      t_decode_ms: 5.0,
      verify_costs_ms: %{1 => 5.0, 4 => 5.8, 8 => 6.4},
      max_draft_len: max_draft_len
    )
  end

  ## 1. DraftAhead Exception Safety & Cleanup

  describe "DraftAhead exception safety on drafter and target failures" do
    test "inline async verify always drains pending target handle on drafter raise, throw, and exit" do
      for {failure_kind, trigger} <- [
            {:raise, fn -> raise RuntimeError, "drafter exploded" end},
            {:throw, fn -> throw(:drafter_abort) end},
            {:exit, fn -> exit(:drafter_exit) end}
          ],
          use_cancel? <- [false, true] do
        calls = :atomics.new(3, signed: false)
        # 1 = launch_verify, 2 = await_verify, 3 = cancel_verify
        step_counter = :atomics.new(1, signed: false)

        drafter =
          NeuralDrafter.from_model(
            step_fn: fn st, tok ->
              n = :atomics.add_get(step_counter, 1, 1)
              # First tree (root + 2 nodes + continuation) succeeds; Part 2 draft-ahead fails.
              if n >= 5, do: trigger.()
              {{:top_k_logits, [{rem(tok + 1, 16), 6.0}, {rem(tok + 2, 16), 2.0}]}, st ++ [tok]}
            end,
            model_state: [0],
            vocab_size: 16,
            max_nodes: 4,
            top_k: 2
          )

        base_target = %{
          launch_verify: fn st, tree ->
            :atomics.add(calls, 1, 1)
            {%{handle: make_ref(), size: tree.size}, st}
          end,
          await_verify: fn %{size: size} ->
            :atomics.add(calls, 2, 1)
            List.duplicate(1, size)
          end,
          commit_path: fn st, _path, toks -> st ++ toks end
        }

        target =
          if use_cancel? do
            Map.put(base_target, :cancel_verify, fn _pending ->
              :atomics.add(calls, 3, 1)
              :ok
            end)
          else
            base_target
          end

        session =
          DraftAhead.new(drafter,
            budget: make_budget(3),
            max_nodes: 4,
            draft_ahead?: true,
            overlap: :inline,
            record_timing?: false
          )

        caught =
          try do
            DraftAhead.step(session, target, [0], 1)
            :did_not_fail
          catch
            kind, reason -> {kind, reason}
          end

        case failure_kind do
          :raise -> assert {:error, %RuntimeError{message: "drafter exploded"}} = caught
          :throw -> assert {:throw, :drafter_abort} = caught
          :exit -> assert {:exit, :drafter_exit} = caught
        end

        assert :atomics.get(calls, 1) == 1

        if use_cancel? do
          assert :atomics.get(calls, 3) == 1
          assert :atomics.get(calls, 2) == 0
        else
          assert :atomics.get(calls, 2) == 1
        end
      end
    end

    test "cleanup error never masks the original drafter exception and releases prior forks" do
      released = :atomics.new(1, signed: false)
      commit_n = :atomics.new(1, signed: false)
      await_called = :atomics.new(1, signed: false)

      drafter =
        NeuralDrafter.from_model(
          step_fn: fn st, tok ->
            {{:top_k_logits, [{rem(tok + 1, 16), 5.0}, {rem(tok + 2, 16), 4.0}]}, st ++ [tok]}
          end,
          model_state: [0],
          vocab_size: 16,
          max_nodes: 4,
          top_k: 2,
          draft_ahead_branches: 2,
          commit_fn: fn st, _ns, _path, toks ->
            if :atomics.add_get(commit_n, 1, 1) >= 2 do
              raise ArgumentError, "second branch commit failed"
            end

            st ++ toks
          end,
          release_fn: fn _st -> :atomics.add(released, 1, 1) end
        )

      target = %{
        launch_verify: fn st, _tree -> {:pending_ref, st} end,
        await_verify: fn :pending_ref ->
          :atomics.add(await_called, 1, 1)
          raise "secondary cleanup error"
        end,
        commit_path: fn st, _path, toks -> st ++ toks end
      }

      session =
        DraftAhead.new(drafter,
          budget: make_budget(3),
          max_nodes: 4,
          draft_ahead?: true,
          draft_ahead_branches: 2,
          overlap: :inline,
          record_timing?: false
        )

      assert_raise ArgumentError, "second branch commit failed", fn ->
        DraftAhead.step(session, target, [0], 1)
      end

      assert :atomics.get(await_called, 1) == 1
      assert :atomics.get(released, 1) >= 1
    end

    test "task overlap awaits target before propagating drafter error and kills worker on target error" do
      # Case A: Drafter raises inside background worker; target verify finishes cleanly first.
      target_awaited = :atomics.new(1, signed: false)
      fork_called = :atomics.new(1, signed: false)

      drafter_fail =
        NeuralDrafter.from_model(
          step_fn: fn st, tok ->
            {{:top_k_logits, [{rem(tok + 1, 16), 6.0}, {rem(tok + 2, 16), 1.0}]}, st ++ [tok]}
          end,
          model_state: [0],
          vocab_size: 16,
          max_nodes: 4,
          top_k: 2,
          fork_fn: fn _st ->
            :atomics.add(fork_called, 1, 1)
            raise RuntimeError, "worker drafter boom"
          end
        )

      target_ok = %{
        launch_verify: fn st, tree -> {tree.size, st} end,
        await_verify: fn size ->
          Process.sleep(15)
          :atomics.add(target_awaited, 1, 1)
          List.duplicate(2, size)
        end,
        commit_path: fn st, _path, toks -> st ++ toks end
      }

      session_a =
        DraftAhead.new(drafter_fail,
          budget: make_budget(3),
          max_nodes: 4,
          draft_ahead?: true,
          overlap: :task,
          record_timing?: false
        )

      assert_raise RuntimeError, "worker drafter boom", fn ->
        DraftAhead.step(session_a, target_ok, [0], 1)
      end

      assert :atomics.get(fork_called, 1) == 1
      assert :atomics.get(target_awaited, 1) == 1

      # Case B: Target raises while background drafter worker is blocked; worker is killed cleanly.
      parent = self()
      worker_tag = make_ref()

      drafter_slow =
        NeuralDrafter.from_model(
          step_fn: fn st, tok ->
            {{:top_k_logits, [{rem(tok + 1, 16), 6.0}, {rem(tok + 2, 16), 1.0}]}, st ++ [tok]}
          end,
          model_state: [0],
          vocab_size: 16,
          max_nodes: 4,
          top_k: 2,
          fork_fn: fn st ->
            send(parent, {worker_tag, self()})
            Process.sleep(5_000)
            st
          end
        )

      target_boom = %{
        verify: fn _st, _tree ->
          receive do
            {^worker_tag, pid} -> send(parent, {:captured_worker, pid})
          after
            500 -> flunk("background drafter worker did not start")
          end

          raise RuntimeError, "target verify boom"
        end,
        commit_path: fn st, _path, toks -> st ++ toks end
      }

      session_b =
        DraftAhead.new(drafter_slow,
          budget: make_budget(3),
          max_nodes: 4,
          draft_ahead?: true,
          overlap: :task,
          record_timing?: false
        )

      assert_raise RuntimeError, "target verify boom", fn ->
        DraftAhead.step(session_b, target_boom, [0], 1)
      end

      assert_receive {:captured_worker, worker_pid}, 200
      refute Process.alive?(worker_pid)
    end
  end

  ## 2. Branch-Local KV Snapshot/Rollback Contract & Fail-Closed Validation

  describe "NeuralDrafter branch-local KV contract and fail-closed validation" do
    test "snapshot_fn and restore_fn isolate sibling branches even with mutable in-place scratch KV" do
      # Simulate a mutable GPU scratch buffer backed by ETS that overwrites slots in-place.
      # Without branch-local snapshot/restore, sibling [r, b] would read [r, a]'s slot!
      scratch = :ets.new(:branch_kv_scratch, [:set, :private])

      vocab = 16
      committed_prefix = [2, 5, 8]
      :ets.insert(scratch, {:prefix, committed_prefix})
      :ets.insert(scratch, {:delta, []})

      step_fn = fn %{committed: prefix, scratch: tab}, tok ->
        [{:delta, cur_delta}] = :ets.lookup(tab, :delta)
        next_delta = cur_delta ++ [tok]
        # Mutate shared scratch buffer in-place!
        :ets.insert(tab, {:delta, next_delta})
        full_hist = prefix ++ next_delta
        t1 = rem(:erlang.phash2({:s1, full_hist}, vocab), vocab)
        t2 = rem(t1 + 3, vocab)
        t3 = rem(t1 + 7, vocab)

        logits =
          for v <- 0..(vocab - 1) do
            cond do
              v == t1 -> 4.0
              v == t2 -> 3.6
              v == t3 -> 3.2
              true -> -3.0
            end
          end

        {logits, %{committed: prefix, scratch: tab}}
      end

      snapshot_fn = fn %{scratch: tab} ->
        [{:delta, delta}] = :ets.lookup(tab, :delta)
        delta
      end

      restore_fn = fn %{committed: prefix, scratch: tab}, saved_delta ->
        :ets.insert(tab, {:delta, saved_delta})
        %{committed: prefix, scratch: tab}
      end

      commit_fn = fn %{committed: prefix, scratch: tab}, node_snaps, accept_path, accepted_toks ->
        last_node = List.last(accept_path)
        delta = Map.get(node_snaps, last_node, accepted_toks)
        assert delta == accepted_toks
        next_prefix = prefix ++ delta
        :ets.insert(tab, {:prefix, next_prefix})
        :ets.insert(tab, {:delta, []})
        %{committed: next_prefix, scratch: tab}
      end

      model =
        NeuralDrafter.Model.new(
          step_fn: step_fn,
          model_state: %{committed: committed_prefix, scratch: scratch},
          vocab_size: vocab,
          snapshot_fn: snapshot_fn,
          restore_fn: restore_fn,
          commit_fn: commit_fn,
          max_nodes: 12,
          top_k: 3
        )

      {:ok, draft, model_pend} = NeuralDrafter.draft(NeuralDrafter.Model, model, 9)
      tree = draft.tree
      assert tree.size == 12
      assert length(Map.fetch!(tree.children, 0)) >= 2

      # Committed prefix was NEVER mutated during multi-branch sibling expansion
      assert model_pend.model_state.committed == committed_prefix
      assert :ets.lookup(scratch, :prefix) == [{:prefix, committed_prefix}]

      # Verify every node snapshot equals its exact root-to-node path tokens (no sibling bleed!)
      for {node_idx, snap_delta} <- model_pend.pending.node_states do
        expected_path = VerifyTree.path_tokens(tree, VerifyTree.ancestors(tree, node_idx))
        assert snap_delta == expected_path
      end

      # Commit a non-first sibling branch (e.g. second child of root) and verify exact prefix
      second_child = Enum.at(Map.fetch!(tree.children, 0), 1)
      accept_path = VerifyTree.ancestors(tree, second_child)
      accepted_toks = VerifyTree.path_tokens(tree, accept_path)

      {:ok, model_committed} =
        NeuralDrafter.commit_path(NeuralDrafter.Model, model_pend, accept_path, accepted_toks)

      assert model_committed.model_state.committed == committed_prefix ++ accepted_toks
    end

    test "accepts sparse top-k tensor handoff and rejects unpaired snapshot/restore callbacks" do
      assert_raise ArgumentError, ~r/provided together/, fn ->
        NeuralDrafter.Model.new(
          step_fn: fn st, _tok -> {[1.0, 0.0], st} end,
          vocab_size: 2,
          snapshot_fn: & &1
        )
      end

      shortlist = Shortlist.build([1, 4, 7, 11], [], vocab_size: 16)

      model =
        NeuralDrafter.Model.new(
          step_fn: fn st, tok ->
            idx = Nx.tensor([2, 0], type: :s32)
            vals = Nx.tensor([5.0, 2.5], type: :f32)
            {{:top_k_logits, idx, vals}, st ++ [tok], %{alloc_delta: 3}}
          end,
          model_state: [],
          vocab_size: 16,
          shortlist: shortlist,
          max_nodes: 4,
          top_k: 2
        )

      {:ok, draft, _m_after} = NeuralDrafter.draft(NeuralDrafter.Model, model, 1)
      assert draft.tree.size == 4
      assert draft.alloc_delta > 0
      # Shortlist indices 2 -> 7 and 0 -> 1
      assert Enum.all?(tl(draft.tree.tokens), &(&1 in [1, 7]))
    end

    test "fails closed on NaN, Inf, -Inf, negative probs, and out-of-range tokens" do
      bad_outputs = [
        {:nan_dense_tensor, Nx.tensor([1.0, :nan, 0.0, 0.0], type: :f32)},
        {:inf_dense_tensor, Nx.tensor([1.0, :infinity, 0.0, 0.0], type: :f32)},
        {:neginf_dense_tensor, Nx.tensor([1.0, :neg_infinity, 0.0, 0.0], type: :f32)},
        {:nan_sparse_logits, {:top_k_logits, [{0, 1.0}, {1, :nan}]}},
        {:inf_sparse_logits, {:top_k_logits, [{0, 1.0}, {1, :infinity}]}},
        {:oob_sparse_logits, {:top_k_logits, [{0, 1.0}, {4, 2.0}]}},
        {:neg_id_sparse_logits, {:top_k_logits, [{-1, 1.0}]}},
        {:nan_sparse_probs, {:top_k_probs, [{0, 0.5}, {1, :nan}]}},
        {:neg_sparse_probs, {:top_k_probs, [{0, 0.5}, {1, -0.1}]}},
        {:zero_sparse_probs, {:top_k_probs, [{0, 0.0}, {1, 0.0}]}},
        {:oob_sparse_probs, {:top_k_probs, [{5, 1.0}]}},
        {:nan_topk_tensor,
         {:top_k_logits, Nx.tensor([0, 1], type: :s32), Nx.tensor([1.0, :nan], type: :f32)}},
        {:oob_topk_tensor,
         {:top_k_logits, Nx.tensor([0, 99], type: :s32), Nx.tensor([1.0, 2.0], type: :f32)}},
        {:neg_dense_probs, {:probs, [0.5, -0.2, 0.4, 0.3]}}
      ]

      for {label, bad_out} <- bad_outputs do
        model =
          NeuralDrafter.Model.new(
            step_fn: fn st, _tok -> {bad_out, st} end,
            model_state: :ok,
            vocab_size: 4,
            max_nodes: 3,
            top_k: 2
          )

        assert_raise ArgumentError,
                     fn ->
                       NeuralDrafter.draft(NeuralDrafter.Model, model, 0)
                     end
                     |> tap(fn _ -> assert label != nil end)
      end

      # Out-of-range root_token, commit_path token, and advance token fail closed
      ok_model =
        NeuralDrafter.Model.new(
          step_fn: fn st, _tok -> {[1.0, 2.0, 0.5, 0.1], st} end,
          model_state: :ok,
          vocab_size: 4,
          max_nodes: 3
        )

      assert_raise ArgumentError, ~r/out of range/, fn ->
        NeuralDrafter.draft(NeuralDrafter.Model, ok_model, 4)
      end

      assert_raise ArgumentError, ~r/out of range/, fn ->
        NeuralDrafter.commit_path(NeuralDrafter.Model, ok_model, [0], [4])
      end

      assert_raise ArgumentError, ~r/out of range/, fn ->
        NeuralDrafter.advance(NeuralDrafter.Model, ok_model, [1, 4])
      end

      # DraftAhead fallback decode_one fails closed on non-finite probs and invalid greedy tokens
      session_stoch =
        DraftAhead.new({NeuralDrafter.Model, ok_model},
          mode: :stochastic,
          rng_state: 42,
          budget: VerifyBudget.new(max_draft_len: 0)
        )

      bad_stoch_target = %{
        verify: fn st, _t -> {[[0.25, 0.25, 0.25, 0.25]], st} end,
        commit_path: fn st, _p, _t -> st end,
        decode_one: fn st, _tok -> {[0.5, :nan, 0.5, 0.0], st} end
      }

      assert_raise ArgumentError, ~r/finite non-negative/, fn ->
        DraftAhead.step(session_stoch, bad_stoch_target, :ok, 0)
      end

      session_greedy =
        DraftAhead.new({NeuralDrafter.Model, ok_model},
          mode: :greedy,
          budget: VerifyBudget.new(max_draft_len: 0)
        )

      bad_greedy_target = %{
        verify: fn st, _t -> {[0], st} end,
        commit_path: fn st, _p, _t -> st end,
        decode_one: fn st, _tok -> {-1, st} end
      }

      assert_raise ArgumentError, ~r/non-negative integer/, fn ->
        DraftAhead.step(session_greedy, bad_greedy_target, :ok, 0)
      end
    end
  end

  ## 3. Real Metal 4 GPU NeuralDrafter.Transformer + Qwen4 SpeculativeTarget End-to-End

  describe "Metal 4 GPU NeuralDrafter.Transformer integration" do
    defp kv_snapshot_bytes(committed_kv) do
      committed_kv
      |> Tuple.to_list()
      |> Enum.map(fn {k, v} ->
        {
          k |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary(),
          v |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()
        }
      end)
    end

    @tag :gpu
    test "Transformer drafter isolates sibling KV branches, preserves immutable prefix, and commits bit-identically with 0 fallbacks" do
      if metal4_enabled?() do
        fb0 = Map.get(Metal4Plan.bridge_info(), :fallback_count, 0)
        shortlist = Shortlist.build(Enum.to_list(0..31), [64, 99], vocab_size: 128)

        cfg = %{
          vocab_size: 128,
          hidden_size: 64,
          intermediate_size: 128,
          num_layers: 2,
          num_heads: 4,
          num_kv_heads: 2,
          head_dim: 32,
          rotary_dim: 16,
          max_seq: 64,
          max_delta: 8,
          top_k: 4,
          dtype: :bf16
        }

        prompt = [1, 5, 9, 13]
        weights = Transformer.init_weights(cfg, seed: 77)

        tr_a =
          Transformer.compile(cfg, weights: weights, shortlist: shortlist)
          |> Transformer.prefill(prompt)

        tr_ref =
          Transformer.compile(cfg, weights: weights, shortlist: shortlist)
          |> Transformer.prefill(prompt)

        {mod, m0} =
          NeuralDrafter.from_transformer(tr_a,
            max_nodes: 10,
            top_k: 3,
            draft_ahead_branches: 2
          )

        prefix_kv_before = kv_snapshot_bytes(m0.model_state.committed_kv)

        # Expand multi-branch tree from root token 17
        {:ok, draft, m_pend} = NeuralDrafter.draft(mod, m0, 17)
        tree = draft.tree
        assert tree.size == 10
        assert length(Map.fetch!(tree.children, 0)) >= 2

        # 1. Committed prefix KV is 100% bit-for-bit untouched by multi-branch tree expansion
        assert kv_snapshot_bytes(m_pend.model_state.committed_kv) == prefix_kv_before

        # 2. Forking and committing a predicted continuation leaves parent committed_kv untouched
        {pred_path, pred_bonus} = hd(draft.continuations)
        pred_tokens = VerifyTree.path_tokens(tree, pred_path)
        {:ok, m_fork} = NeuralDrafter.fork(mod, m_pend)
        {:ok, m_fork_com} = NeuralDrafter.commit_path(mod, m_fork, pred_path, pred_tokens)
        {:ok, _next_draft, _m_fork_pend} = NeuralDrafter.draft(mod, m_fork_com, pred_bonus)
        assert kv_snapshot_bytes(m_pend.model_state.committed_kv) == prefix_kv_before

        # 3. Pick a non-first sibling branch (rejected sibling 1 was expanded earlier!)
        second_child = Enum.at(Map.fetch!(tree.children, 0), 1)
        accept_path = VerifyTree.ancestors(tree, second_child)
        accepted_tokens = VerifyTree.path_tokens(tree, accept_path)

        {:ok, m_committed} = NeuralDrafter.commit_path(mod, m_pend, accept_path, accepted_tokens)

        # Compare against a clean reference Transformer that ONLY saw prompt ++ accepted_tokens
        tr_ref_after = Transformer.prefill(tr_ref, accepted_tokens)
        assert m_committed.model_state.committed_pos == tr_ref_after.state.committed_pos

        # Check active KV slots [0 .. committed_pos - 1] match bit-for-bit!
        pos = m_committed.model_state.committed_pos

        for {{kc_got, vc_got}, {kc_ref, vc_ref}} <-
              Enum.zip(
                Tuple.to_list(m_committed.model_state.committed_kv),
                Tuple.to_list(tr_ref_after.state.committed_kv)
              ) do
          got_k =
            kc_got |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.slice([0, 0, 0, 0], [1, pos, 2, 32])

          ref_k =
            kc_ref |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.slice([0, 0, 0, 0], [1, pos, 2, 32])

          got_v =
            vc_got |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.slice([0, 0, 0, 0], [1, pos, 2, 32])

          ref_v =
            vc_ref |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.slice([0, 0, 0, 0], [1, pos, 2, 32])

          assert Nx.to_binary(got_k) == Nx.to_binary(ref_k)
          assert Nx.to_binary(got_v) == Nx.to_binary(ref_v)
        end

        assert Map.get(Metal4Plan.bridge_info(), :fallback_count, 0) == fb0
      end
    end

    @tag :gpu
    test "end-to-end GPU Transformer drafter + Qwen4 SpeculativeTarget + DraftAhead matches T=1 decode with isolated alloc metrics" do
      if metal4_enabled?() do
        tmp_dir =
          Path.join(
            System.tmp_dir!(),
            "dfm_spec_tr_qwen4_#{System.unique_integer([:positive, :monotonic])}"
          )

        try do
          model =
            Qwen4.load_model!(Qwen4Fixture.build_mini_checkpoint!(tmp_dir, Qwen4),
              io_concurrency: 2
            )

          eng = Qwen4.compile_engine(model, 96, block_layers: 4, compile_sparse: true)
          prompt = [1, 7, 3, 19, 5, 11]
          gen_n = 20

          {ref_res, eng} =
            Qwen4.generate(eng, prompt, gen_n, sync_mode: :streaming, prefill_mode: :oneshot)

          # Warm speculative target plans once so target_alloc_delta reflects steady-state 0 allocs
          {_warm_sp, eng} = Qwen4.ensure_speculative_compiled(eng, 8)

          {_warm_res, eng} =
            Qwen4.generate(eng, prompt, 4,
              speculative_mode: :prompt_lookup,
              draft_len: 7
            )

          shortlist =
            Shortlist.build(Enum.uniq(ref_res.token_ids ++ Enum.to_list(0..31)), prompt,
              vocab_size: 128
            )

          drafter_cfg = %{
            vocab_size: 128,
            hidden_size: 64,
            intermediate_size: 128,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 32,
            rotary_dim: 16,
            max_seq: 96,
            max_delta: 8,
            top_k: 3,
            dtype: :bf16
          }

          tr =
            Transformer.compile(drafter_cfg, shortlist: shortlist, seed: 123)
            |> Transformer.prefill(prompt)

          drafter =
            NeuralDrafter.from_transformer(tr,
              max_nodes: 8,
              top_k: 3,
              draft_ahead_branches: 1
            )

          budget =
            VerifyBudget.new(
              alpha: 0.85,
              t_decode_ms: 5.0,
              verify_costs_ms: %{1 => 5.0, 4 => 5.5, 8 => 6.0},
              max_draft_len: 7
            )

          fb0 = Map.get(Metal4Plan.bridge_info(), :fallback_count, 0)

          {spec_res, _eng} =
            Qwen4.generate(eng, prompt, gen_n,
              speculative_mode: :draft_ahead,
              tree_nodes: 8,
              speculative_drafter: drafter,
              verify_budget: budget,
              draft_ahead_opts: [record_timing?: false, overlap: :inline, draft_ahead?: true]
            )

          fb1 = Map.get(Metal4Plan.bridge_info(), :fallback_count, 0)

          # Exact greedy equivalence against sequential T=1 Qwen4 decode
          assert spec_res.token_ids == ref_res.token_ids
          assert spec_res.spec_steps >= 1
          assert spec_res.draft_ahead_attempts >= 1
          assert fb1 == fb0

          # Clean separation of target vs drafter GPU allocation & timing metrics:
          # Target stays strictly 0 runtime allocs even while GPU drafter allocates in Part 2!
          assert spec_res.target_alloc_delta == 0
          assert spec_res.spec_layer_alloc_delta == 0
          assert spec_res.drafter_alloc_delta > 0
          assert spec_res.drafter_ms > 0.0
          assert spec_res.target_verify_ms > 0.0
        after
          File.rm_rf!(tmp_dir)
        end
      end
    end
  end
end
