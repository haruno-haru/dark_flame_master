defmodule DarkFlameMaster.SpeculativeSuffixDrafterTest do
  use ExUnit.Case, async: true

  alias DarkFlameMaster.Speculative
  alias DarkFlameMaster.Speculative.{DraftAhead, SuffixDrafter, VerifyBudget, VerifyTree}

  describe "ring buffer, incremental append, and bounded wrap-around eviction" do
    test "appends single tokens, lists, and 1D integer tensors identically" do
      seq = [10, 20, 30, 40, 50, 60, 10, 20, 30, 40]

      d_list = SuffixDrafter.from_tokens(seq, capacity: 64)
      d_single = Enum.reduce(seq, SuffixDrafter.new(capacity: 64), &SuffixDrafter.append(&2, &1))
      d_tensor = SuffixDrafter.from_tokens(Nx.tensor(seq, type: :s32), capacity: 64)

      p_list = SuffixDrafter.propose(d_list, draft_len: 4)
      p_single = SuffixDrafter.propose(d_single, draft_len: 4)
      p_tensor = SuffixDrafter.propose(d_tensor, draft_len: 4)

      assert p_list.tokens == [50, 60, 10, 20]
      assert p_single.tokens == p_list.tokens
      assert p_tensor.tokens == p_list.tokens
      assert p_list.matched_ngram == 4
      assert p_list.match_count == 1
    end

    test "evicts expired n-grams on wrap-around and keeps index size and memory bounded" do
      cap = 32
      early_pattern = [1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008]
      filler_a = Enum.to_list(2001..2024)
      d1 = SuffixDrafter.from_tokens(early_pattern ++ filler_a, capacity: cap)

      # Pattern is still inside the 32-token ring right before wrap.
      assert SuffixDrafter.size(d1) == 32
      prop_before = SuffixDrafter.propose(d1, [1001, 1002, 1003, 1004], draft_len: 4)
      assert prop_before.tokens == [1005, 1006, 1007, 1008]

      # Overwrite past capacity so early_pattern is fully evicted.
      filler_b = Enum.to_list(3001..3064)
      d2 = SuffixDrafter.append(d1, filler_b)
      stats_d1 = SuffixDrafter.stats(d1)
      stats_d2 = SuffixDrafter.stats(d2)

      assert SuffixDrafter.size(d2) == cap
      assert stats_d2.total_written == 96
      assert stats_d2.index2_keys <= cap - 1
      assert stats_d2.index4_keys <= cap - 3
      assert stats_d2.memory_bytes <= stats_d1.memory_bytes + 4096

      # Evicted early pattern must no longer match.
      prop_after = SuffixDrafter.propose(d2, [1001, 1002, 1003, 1004], draft_len: 4)
      assert prop_after.tokens == []
      assert prop_after.matched_ngram == 0
      assert prop_after.match_count == 0
      assert prop_after.tree.size == 1
    end

    test "handles large token IDs beyond 29-bit bit-packing limit" do
      big = [600_000_001, 600_000_002, 600_000_003, 600_000_004, 600_000_005, 600_000_006]
      d = SuffixDrafter.from_tokens(big ++ Enum.take(big, 4), capacity: 64)
      prop = SuffixDrafter.propose(d, draft_len: 2)
      assert prop.tokens == [600_000_005, 600_000_006]
      assert prop.matched_ngram == 4
    end
  end

  describe "2/4-gram longest-match, frequency voting, and weighted VerifyTree" do
    test "extends backward beyond 4-grams and prefers consensus frequency-weighted continuations" do
      # Shared 6-gram prefix [1,2,3,4,5,6] followed twice by [70, 71] and once by [80, 81].
      corpus =
        [1, 2, 3, 4, 5, 6, 70, 71, 900] ++
          [1, 2, 3, 4, 5, 6, 80, 81, 901] ++
          [1, 2, 3, 4, 5, 6, 70, 71, 902] ++
          [1, 2, 3, 4, 5, 6]

      d = SuffixDrafter.from_tokens(corpus, capacity: 256)
      prop = SuffixDrafter.propose(d, draft_len: 3, max_nodes: 8)

      assert prop.matched_ngram == 6
      assert prop.match_count == 3
      assert Enum.take(prop.tokens, 2) == [70, 71]

      # Tree must include both consensus branch (70 -> 71) and alternate branch (80 -> 81).
      assert %VerifyTree{} = prop.tree
      assert prop.tree.size <= 8
      assert hd(prop.tree.tokens) == 6
      assert 70 in prop.tree.tokens
      assert 80 in prop.tree.tokens
      assert length(prop.node_probs) == prop.tree.size
      assert length(prop.node_margins) == prop.tree.size
      assert length(prop.node_entropies) == prop.tree.size

      # Node 70 has 2/3 weight vs 1/3 for 80; entropy > 0 at the fork.
      idx_70 = Enum.find_index(prop.tree.tokens, &(&1 == 70))
      idx_80 = Enum.find_index(prop.tree.tokens, &(&1 == 80))
      assert_in_delta Enum.at(prop.node_probs, idx_70), 2.0 / 3.0, 1.0e-6
      assert_in_delta Enum.at(prop.node_probs, idx_80), 1.0 / 3.0, 1.0e-6
      assert Enum.at(prop.node_entropies, idx_70) > 0.5
    end

    test "falls back cleanly to 2-gram when no 4-gram exists and skips cleanly on miss" do
      corpus = [10, 20, 30, 40, 50, 99, 10, 20]
      d = SuffixDrafter.from_tokens(corpus, capacity: 64)

      # Only 2-gram [10, 20] matches (4-gram [50, 99, 10, 20] has no prior match).
      prop2 = SuffixDrafter.propose(d, draft_len: 3)
      assert prop2.matched_ngram == 2
      assert prop2.tokens == [30, 40, 50]

      # Restricting min_ngram: 4 skips the 2-gram match cleanly.
      prop4 = SuffixDrafter.propose(d, draft_len: 3, min_ngram: 4)
      assert prop4.tokens == []
      assert prop4.matched_ngram == 0
      assert prop4.tree.size == 1

      # Unseen suffix returns zero-match root-only tree.
      miss = SuffixDrafter.propose(d, [777, 888, 999], draft_len: 4)
      assert miss.tokens == []
      assert miss.matched_ngram == 0
      assert miss.match_count == 0
      assert miss.tree == VerifyTree.from_chain(999, [])
    end

    test "propose with uncommitted root_token does not mutate corpus and supports :chain mode" do
      d = SuffixDrafter.from_tokens([1, 2, 3, 4, 5, 6, 7, 1, 2, 3], capacity: 64)
      prop_chain = SuffixDrafter.propose(d, 4, draft_len: 3, mode: :chain)

      assert prop_chain.tokens == [5, 6, 7]
      assert prop_chain.tree == VerifyTree.from_chain(4, [5, 6, 7])
      assert SuffixDrafter.size(d) == 10
    end

    test "empty drafter returns empty proposal safely" do
      d = SuffixDrafter.new(capacity: 32)
      p = SuffixDrafter.propose(d)
      assert p.tokens == []
      assert p.tree == nil
      assert p.matched_ngram == 0
    end
  end

  describe "NeuralDrafter and DraftAhead end-to-end lossless parity" do
    test "DraftAhead with SuffixDrafter matches autoregressive greedy target token-for-token" do
      # Repetitive deterministic target sequence so SuffixDrafter proposes real matches.
      pattern = [11, 12, 13, 14, 15, 16, 17, 18]
      prompt = pattern ++ pattern ++ [11, 12, 13]
      root = 14

      oracle = fn full_prefix ->
        last = List.last(full_prefix)
        rem(last - 11 + 1, 8) + 11
      end

      # Ground-truth autoregressive greedy decoding (24 tokens).
      {_, expected_rev} =
        Enum.reduce(1..24, {prompt ++ [root], []}, fn _, {ctx, acc} ->
          nxt = oracle.(ctx)
          {ctx ++ [nxt], [nxt | acc]}
        end)

      expected = Enum.reverse(expected_rev)

      target = %{
        verify: fn hist, %VerifyTree{size: sz} = tree ->
          preds =
            for idx <- 0..(sz - 1) do
              path_toks = VerifyTree.path_tokens(tree, VerifyTree.ancestors(tree, idx))
              oracle.(hist ++ path_toks)
            end

          {preds, hist}
        end,
        commit_path: fn hist, _path, accepted_tokens ->
          hist ++ accepted_tokens
        end,
        decode_one: fn hist, tok ->
          nxt = oracle.(hist ++ [tok])
          {nxt, hist ++ [tok]}
        end
      }

      drafter = SuffixDrafter.from_tokens(prompt, capacity: 256) |> SuffixDrafter.to_drafter()

      budget =
        VerifyBudget.new(
          alpha: 0.7,
          t_decode_ms: 1.0,
          verify_costs_ms: %{1 => 1.0, 8 => 1.15, 16 => 1.3},
          max_draft_len: 7
        )

      session = DraftAhead.new(drafter, budget: budget, max_nodes: 12, record_timing?: false)

      {result, final_session, _final_target} =
        DraftAhead.generate(session, target, prompt, root, 24)

      assert result.tokens == expected
      assert final_session.stats.accepted_drafts > 0
      assert final_session.stats.steps < 24

      # Sanity check direct greedy verification on a SuffixDrafter proposal.
      prop = SuffixDrafter.propose(final_session.drafter_state, draft_len: 4)
      preds = Enum.map(prop.tree.tokens, &oracle.([&1]))
      ver = Speculative.verify_greedy(prop.tree, preds)
      assert ver.total_emitted >= 1
    end
  end

  describe "input validation" do
    test "rejects out-of-range options and negative tokens" do
      assert_raise ArgumentError, fn -> SuffixDrafter.new(capacity: 8) end
      assert_raise ArgumentError, fn -> SuffixDrafter.new(capacity: 2_000_000) end
      assert_raise ArgumentError, fn -> SuffixDrafter.new(max_bucket_size: 0) end

      d = SuffixDrafter.new(capacity: 32)
      assert_raise ArgumentError, fn -> SuffixDrafter.append(d, [-1, 2]) end
      assert_raise ArgumentError, fn -> SuffixDrafter.propose(d, min_ngram: 3) end
      assert_raise ArgumentError, fn -> SuffixDrafter.propose(d, mode: :invalid) end
    end
  end
end
