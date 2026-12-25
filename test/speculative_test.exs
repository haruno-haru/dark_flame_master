defmodule DarkFlameMaster.SpeculativeTest do
  use ExUnit.Case, async: true

  import Bitwise, only: [band: 2, bor: 2, bsl: 2, bsr: 2]

  alias DarkFlameMaster.Speculative
  alias DarkFlameMaster.Speculative.{PromptLookup, Shortlist, VerifyBudget, VerifyTree}

  ## Helpers

  defp popcount(0), do: 0
  defp popcount(n), do: band(n, 1) + popcount(bsr(n, 1))

  defp deterministic_oracle(prefix, vocab_size) do
    :erlang.phash2(prefix, vocab_size)
  end

  defp autoregressive_greedy(prompt, count, oracle_fn) do
    Enum.reduce(1..count, {prompt, []}, fn _, {prefix, emitted_rev} ->
      next = oracle_fn.(prefix)
      {prefix ++ [next], [next | emitted_rev]}
    end)
    |> elem(1)
    |> Enum.reverse()
  end

  defp eval_tree_with_oracle(%VerifyTree{size: size} = tree, history_before_root, oracle_fn) do
    for idx <- 0..(size - 1) do
      path = VerifyTree.ancestors(tree, idx)
      prefix = history_before_root ++ VerifyTree.path_tokens(tree, path)
      oracle_fn.(prefix)
    end
  end

  defp random_branching_tree(root_token, max_size, vocab_size, rand_state, oracle_hint_fn) do
    {m, s1} = :rand.uniform_s(max_size, rand_state)

    if m == 1 do
      {VerifyTree.from_chain(root_token, []), s1}
    else
      {tokens_rev, parents_rev, s_final} =
        Enum.reduce(1..(m - 1), {[root_token], [-1], s1}, fn idx, {t_rev, p_rev, s} ->
          {parent, s2} = :rand.uniform_s(idx, s)
          parent_idx = parent - 1
          {use_hint, s3} = :rand.uniform_s(s2)

          {tok, s4} =
            if use_hint < 0.45 and oracle_hint_fn != nil do
              partial_tree = VerifyTree.new(Enum.reverse(t_rev), Enum.reverse(p_rev))
              path = VerifyTree.ancestors(partial_tree, parent_idx)
              {oracle_hint_fn.(VerifyTree.path_tokens(partial_tree, path)), s3}
            else
              {raw, s_next} = :rand.uniform_s(vocab_size, s3)
              {raw - 1, s_next}
            end

          {[tok | t_rev], [parent_idx | p_rev], s4}
        end)

      {VerifyTree.new(Enum.reverse(tokens_rev), Enum.reverse(parents_rev)), s_final}
    end
  end

  defp sample_from_dist(probs, rand_state) do
    {u, next_state} = :rand.uniform_s(rand_state)
    tok = inverse_cdf(probs, 0, 0.0, u, 0)
    {tok, next_state}
  end

  defp inverse_cdf([], _idx, _cum, _u, last_pos), do: last_pos

  defp inverse_cdf([p | rest], idx, cum, u, last_pos) do
    next_cum = cum + p
    next_last = if p > 0.0, do: idx, else: last_pos

    if next_cum > u and p > 0.0 do
      idx
    else
      inverse_cdf(rest, idx + 1, next_cum, u, next_last)
    end
  end

  defp sample_without_replacement(probs, count, rand_state) do
    {toks_rev, s_out} =
      Enum.reduce(1..count, {[], probs, rand_state}, fn _, {acc, cur_p, s} ->
        total = Enum.sum(cur_p)

        if total <= 1.0e-12 do
          {acc, cur_p, s}
        else
          norm = Enum.map(cur_p, &(&1 / total))
          {tok, s2} = sample_from_dist(norm, s)
          next_p = List.replace_at(cur_p, tok, 0.0)
          {[tok | acc], next_p, s2}
        end
      end)
      |> then(fn {acc, _p, s} -> {acc, s} end)

    {Enum.reverse(toks_rev), s_out}
  end

  ## 1. VerifyTree construction, ancestor bitmask invariants & validation

  describe "VerifyTree construction and invariants" do
    test "from_chain handles M=1, mid-size chains, and M=32 full u32 mask" do
      t1 = VerifyTree.from_chain(42)
      assert t1.size == 1
      assert t1.max_depth == 0
      assert t1.tokens == [42]
      assert t1.parents == [-1]
      assert t1.depths == [0]
      assert t1.tree_mask == [1]
      assert t1.children == %{0 => []}

      t4 = VerifyTree.from_chain(10, [11, 12, 13])
      assert t4.size == 4
      assert t4.max_depth == 3
      assert t4.parents == [-1, 0, 1, 2]
      assert t4.depths == [0, 1, 2, 3]
      assert t4.tree_mask == [0b0001, 0b0011, 0b0111, 0b1111]
      assert t4.children == %{0 => [1], 1 => [2], 2 => [3], 3 => []}
      assert VerifyTree.new(t4.tokens, t4.parents) == t4

      drafts31 = Enum.to_list(1..31)
      t32 = VerifyTree.from_chain(0, drafts31)
      assert t32.size == 32
      assert t32.max_depth == 31
      assert Enum.at(t32.tree_mask, 31) == 0xFFFFFFFF
      assert VerifyTree.new(t32.tokens, t32.parents) == t32
    end

    test "new/2 computes exact depths, children, and u32 ancestor bitmasks on branching trees" do
      # Tree:
      #       0 (tok 5)
      #      / \
      #     1   2
      #    / \   \
      #   3   4   5
      #            \
      #             6
      tokens = [5, 10, 20, 30, 40, 50, 60]
      parents = [-1, 0, 0, 1, 1, 2, 5]
      tree = VerifyTree.new(tokens, parents)

      assert tree.size == 7
      assert tree.max_depth == 3
      assert tree.depths == [0, 1, 1, 2, 2, 2, 3]

      assert tree.children == %{
               0 => [1, 2],
               1 => [3, 4],
               2 => [5],
               3 => [],
               4 => [],
               5 => [6],
               6 => []
             }

      assert tree.tree_mask == [
               0b0000001,
               0b0000011,
               0b0000101,
               0b0001011,
               0b0010011,
               0b0100101,
               0b1100101
             ]

      assert VerifyTree.ancestors(tree, 6) == [0, 2, 5, 6]
      assert VerifyTree.path_tokens(tree, [0, 2, 5, 6]) == [5, 20, 50, 60]
      assert VerifyTree.ancestor?(tree, 0, 6)
      assert VerifyTree.ancestor?(tree, 2, 6)
      refute VerifyTree.ancestor?(tree, 1, 6)
      refute VerifyTree.ancestor?(tree, 3, 4)
    end

    test "ancestor bitmask algebraic invariants hold across random topologies up to M=32" do
      s0 = :rand.seed_s(:exsss, {101, 202, 303})

      Enum.reduce(1..40, s0, fn _, state ->
        {tree, next_state} = random_branching_tree(7, 32, 64, state, nil)

        for i <- 0..(tree.size - 1) do
          mask = Enum.at(tree.tree_mask, i)
          depth = Enum.at(tree.depths, i)
          anc = VerifyTree.ancestors(tree, i)
          expected_mask = Enum.reduce(anc, 0, fn a, acc -> bor(acc, bsl(1, a)) end)

          assert mask == expected_mask
          assert popcount(mask) == depth + 1
          assert band(mask, 1) == 1
          assert band(bsr(mask, i), 1) == 1
          assert bsr(mask, i + 1) == 0

          parent = Enum.at(tree.parents, i)

          if parent >= 0 do
            parent_mask = Enum.at(tree.tree_mask, parent)
            assert band(mask, parent_mask) == parent_mask
            assert mask == bor(parent_mask, bsl(1, i))
          end
        end

        next_state
      end)
    end

    test "rejects invalid node counts, non-topological parents, and bad tokens" do
      assert_raise ArgumentError, ~r/1\.\.32/, fn -> VerifyTree.new([], []) end

      assert_raise ArgumentError, ~r/1\.\.32/, fn ->
        VerifyTree.new(Enum.to_list(0..32), [-1 | Enum.to_list(0..31)])
      end

      assert_raise ArgumentError, ~r/at most 32/, fn ->
        VerifyTree.from_chain(0, Enum.to_list(1..32))
      end

      assert_raise ArgumentError, ~r/equal length/, fn -> VerifyTree.new([1, 2], [-1]) end
      assert_raise ArgumentError, ~r/parents\[0\] == -1/, fn -> VerifyTree.new([1], [0]) end
      assert_raise ArgumentError, ~r/topological/, fn -> VerifyTree.new([1, 2], [-1, 1]) end
      assert_raise ArgumentError, ~r/topological/, fn -> VerifyTree.new([1, 2, 3], [-1, 2, 0]) end
      assert_raise ArgumentError, ~r/topological/, fn -> VerifyTree.new([1, 2], [-1, -1]) end
      assert_raise ArgumentError, ~r/non-negative/, fn -> VerifyTree.new([-1], [-1]) end
    end
  end

  ## 2. Tensor ABI builders

  describe "VerifyTree tensor ABI builders" do
    test "emits exact shapes, dtypes, and packed values for attention/recurrence/KV primitives" do
      tree = VerifyTree.new([9, 10, 11, 12, 13], [-1, 0, 0, 1, 2])

      pos_s32 = VerifyTree.to_pos_and_depths(tree, 128)
      assert pos_s32.shape == {6}
      assert pos_s32.type == {:s, 32}
      assert Nx.to_flat_list(pos_s32) == [128, 0, 1, 1, 2, 2]

      pos_s64 = VerifyTree.to_pos_and_depths(tree, 4_000_000_000, :s64)
      assert pos_s64.shape == {6}
      assert pos_s64.type == {:s, 64}
      assert Nx.to_flat_list(pos_s64) == [4_000_000_000, 0, 1, 1, 2, 2]

      mask_t = VerifyTree.to_tree_mask_tensor(tree)
      assert mask_t.shape == {5}
      assert mask_t.type == {:u, 32}
      assert Nx.to_flat_list(mask_t) == tree.tree_mask

      full_mask_t =
        VerifyTree.from_chain(0, Enum.to_list(1..31)) |> VerifyTree.to_tree_mask_tensor()

      assert full_mask_t.shape == {32}
      assert full_mask_t.type == {:u, 32}
      assert Enum.at(Nx.to_flat_list(full_mask_t), 31) == 0xFFFFFFFF

      parents_t = VerifyTree.to_parents_tensor(tree)
      assert parents_t.shape == {5}
      assert parents_t.type == {:s, 32}
      assert Nx.to_flat_list(parents_t) == [-1, 0, 0, 1, 2]

      tokens_t = VerifyTree.to_tokens_tensor(tree)
      assert tokens_t.shape == {5}
      assert tokens_t.type == {:s, 32}
      assert Nx.to_flat_list(tokens_t) == [9, 10, 11, 12, 13]

      path_t = VerifyTree.to_path_tensor([0, 2, 4])
      assert path_t.shape == {3}
      assert path_t.type == {:s, 32}
      assert Nx.to_flat_list(path_t) == [0, 2, 4]

      padded_t = VerifyTree.to_path_tensor([0, 2, 4], 8)
      assert padded_t.shape == {8}
      assert padded_t.type == {:s, 32}
      assert Nx.to_flat_list(padded_t) == [0, 2, 4, -1, -1, -1, -1, -1]
    end

    test "validates tensor builder bounds and sentinel constraints" do
      tree = VerifyTree.from_chain(1, [2, 3])

      assert_raise ArgumentError, ~r/non-negative integer/, fn ->
        VerifyTree.to_pos_and_depths(tree, -1)
      end

      assert_raise ArgumentError, ~r/exceeds :s32/, fn ->
        VerifyTree.to_pos_and_depths(tree, 0x7FFFFFFF, :s32)
      end

      assert_raise ArgumentError, ~r/non-empty/, fn ->
        VerifyTree.to_path_tensor([])
      end

      assert_raise ArgumentError, ~r/pad_to/, fn ->
        VerifyTree.to_path_tensor([0, 1, 2], 2)
      end

      assert_raise ArgumentError, ~r/0\.\.31/, fn ->
        VerifyTree.to_path_tensor([0, 32])
      end
    end
  end

  ## 3. Lossless greedy tree verification

  describe "Speculative.verify_greedy/2" do
    test "handles M=1, full acceptance, zero-draft acceptance, branching paths, and Nx tensors" do
      t1 = VerifyTree.from_chain(5)

      assert Speculative.verify_greedy(t1, [99]) == %{
               accept_path: [0],
               committed_tokens: [99],
               bonus_token: 99,
               accepted_drafts: 0,
               total_emitted: 1
             }

      chain = VerifyTree.from_chain(1, [2, 3, 4])

      assert Speculative.verify_greedy(chain, [2, 3, 4, 5]) == %{
               accept_path: [0, 1, 2, 3],
               committed_tokens: [2, 3, 4, 5],
               bonus_token: 5,
               accepted_drafts: 3,
               total_emitted: 4
             }

      assert Speculative.verify_greedy(chain, [9, 3, 4, 5]) == %{
               accept_path: [0],
               committed_tokens: [9],
               bonus_token: 9,
               accepted_drafts: 0,
               total_emitted: 1
             }

      # Branching tree selecting non-contiguous path [0, 2, 5]
      tree = VerifyTree.new([5, 10, 20, 30, 40, 50], [-1, 0, 0, 1, 2, 2])
      targets_tensor = Nx.tensor([20, 99, 50, 88, 77, 61], type: :s32)

      assert Speculative.verify_greedy(tree, targets_tensor) == %{
               accept_path: [0, 2, 5],
               committed_tokens: [20, 50, 61],
               bonus_token: 61,
               accepted_drafts: 2,
               total_emitted: 3
             }

      assert_raise ArgumentError, ~r/expected 6/, fn ->
        Speculative.verify_greedy(tree, [1, 2])
      end

      assert_raise ArgumentError, ~r/1D integer tensor/, fn ->
        Speculative.verify_greedy(tree, Nx.tensor([[1, 2, 3, 4, 5, 6]], type: :s32))
      end
    end

    test "produces exact token-for-token autoregressive equivalence over random chains and branching trees" do
      vocab_size = 12
      oracle = &deterministic_oracle(&1, vocab_size)
      prompt = [3, 1, 4, 1, 5]
      total_to_generate = 64
      reference = autoregressive_greedy(prompt, total_to_generate, oracle)

      for {mode, seed} <- [
            {:chain, {11, 22, 33}},
            {:tree, {44, 55, 66}},
            {:tree_max32, {77, 88, 99}},
            {:adversarial_wrong_drafts, {12, 34, 56}}
          ] do
        {history_before_root, [root0]} = Enum.split(prompt, length(prompt) - 1)
        s0 = :rand.seed_s(:exsss, seed)

        {emitted, cycles, total_accepted} =
          Stream.unfold({history_before_root, root0, [], 0, 0, s0}, fn
            {_hist, _root, acc, _cyc, _acc_d, _s} when length(acc) >= total_to_generate ->
              nil

            {hist, root, acc, cyc, acc_d, s} ->
              hint = fn path_toks -> oracle.(hist ++ path_toks) end

              {tree, s_next} =
                case mode do
                  :chain ->
                    {k, s1} = :rand.uniform_s(15, s)

                    {drafts_rev, s2} =
                      Enum.reduce(1..k, {[], s1}, fn _, {d_rev, st} ->
                        {u, st2} = :rand.uniform_s(st)

                        if u < 0.6 do
                          tok = oracle.(hist ++ [root | Enum.reverse(d_rev)])
                          {[tok | d_rev], st2}
                        else
                          {r, st3} = :rand.uniform_s(vocab_size, st2)
                          {[r - 1 | d_rev], st3}
                        end
                      end)

                    {VerifyTree.from_chain(root, Enum.reverse(drafts_rev)), s2}

                  :tree ->
                    random_branching_tree(root, 16, vocab_size, s, hint)

                  :tree_max32 ->
                    random_branching_tree(root, 32, vocab_size, s, hint)

                  :adversarial_wrong_drafts ->
                    wrong = rem(oracle.(hist ++ [root]) + 1, vocab_size)
                    {VerifyTree.new([root, wrong, wrong, wrong], [-1, 0, 0, 1]), s}
                end

              target_next = eval_tree_with_oracle(tree, hist, oracle)
              res = Speculative.verify_greedy(tree, target_next)

              # Structural path invariants
              assert hd(res.accept_path) == 0
              assert res.total_emitted == length(res.accept_path)
              assert res.accepted_drafts == res.total_emitted - 1
              assert length(res.committed_tokens) == res.total_emitted
              assert List.last(res.committed_tokens) == res.bonus_token
              assert VerifyTree.ancestors(tree, List.last(res.accept_path)) == res.accept_path

              # Commit accepted path nodes into history; bonus_token becomes next root.
              committed_path_toks = VerifyTree.path_tokens(tree, res.accept_path)
              next_hist = hist ++ committed_path_toks
              next_acc = acc ++ res.committed_tokens

              next_state =
                {next_hist, res.bonus_token, next_acc, cyc + 1, acc_d + res.accepted_drafts,
                 s_next}

              {{next_acc, cyc + 1, acc_d + res.accepted_drafts}, next_state}
          end)
          |> Enum.to_list()
          |> List.last()

        assert Enum.take(emitted, total_to_generate) == reference
        assert cycles >= 1

        if mode in [:chain, :tree, :tree_max32] do
          assert total_accepted > 0
        else
          assert total_accepted == 0
          assert cycles == total_to_generate
        end
      end
    end
  end

  ## 4. Lossless stochastic tree rejection sampling

  describe "Speculative.verify_stochastic/5" do
    test "deterministic uniform replay covers acceptance, sibling residual adjustment, and RNG backends" do
      # Root 0 has children 1 (tok 0) and 2 (tok 1)
      # target_probs[0] = [0.2, 0.5, 0.3], draft_probs[0] = [0.8, 0.1, 0.1]
      # Child 1 (tok 0): accept_prob = 0.2 / 0.8 = 0.25 -> u=0.50 rejects!
      # Residual after rejecting child 1: norm(max(0, [0.2-0.8, 0.5-0.1, 0.3-0.1])) = norm([0, 0.4, 0.2]) = [0, 2/3, 1/3]
      # Child 2 (tok 1): accept_prob = min(1, (2/3) / 0.1) = 1.0 -> u=0.90 accepts child 2!
      # Child 2 is a leaf with target_probs[2] = [0.0, 0.25, 0.75] -> u_bonus=0.50 samples token 2!
      tree = VerifyTree.new([2, 0, 1], [-1, 0, 0])

      target_probs = [
        [0.2, 0.5, 0.3],
        [1.0, 0.0, 0.0],
        [0.0, 0.25, 0.75]
      ]

      draft_probs = [
        [0.8, 0.1, 0.1],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0]
      ]

      res =
        Speculative.verify_stochastic(tree, target_probs, draft_probs, [0.50, 0.90, 0.50, 0.11])

      assert res.accept_path == [0, 2]
      assert res.committed_tokens == [1, 2]
      assert res.bonus_token == 2
      assert res.accepted_drafts == 1
      assert res.total_emitted == 2
      assert res.rng_state == [0.11]

      # Reject both siblings and verify bonus draw skips zero-prob token 0 even at u=0.0
      # After child 2 rejects (only possible if target_probs[0] made accept_prob < 1):
      target2 = [[0.0, 0.5, 0.5], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
      draft2 = [[0.2, 0.8, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
      # Child 1 (tok 0): p=0 -> rejected with any u; p_res = norm([0, 0.0, 0.5]) = [0, 0, 1]
      # Child 2 (tok 1): p_res[1]=0 -> rejected; bonus draw u=0.0 MUST pick token 2 (never 0 or 1)!
      res2 = Speculative.verify_stochastic(tree, target2, draft2, [0.0, 0.0, 0.0])
      assert res2.accept_path == [0]
      assert res2.bonus_token == 2
      assert res2.committed_tokens == [2]

      # Verify Nx.Tensor probs + Nx.Random.key + integer seed + 1D uniform tensor all work
      t_nx = Nx.tensor(target_probs, type: :f32)
      d_nx = Nx.tensor(draft_probs, type: :f32)

      res_key = Speculative.verify_stochastic(tree, t_nx, d_nx, Nx.Random.key(7))
      assert hd(res_key.accept_path) == 0
      assert %Nx.Tensor{shape: {2}, type: {:u, 32}} = res_key.rng_state

      res_int = Speculative.verify_stochastic(tree, t_nx, d_nx, 1234)
      assert hd(res_int.accept_path) == 0
      assert is_tuple(res_int.rng_state)

      res_u =
        Speculative.verify_stochastic(tree, t_nx, d_nx, Nx.tensor([0.50, 0.90, 0.50], type: :f64))

      assert res_u.accept_path == [0, 2]
      assert res_u.bonus_token == 2
    end

    test "marginal distribution matches target_probs on chains regardless of draft quality" do
      target = [0.45, 0.30, 0.15, 0.10]
      leaf_target = [0.25, 0.25, 0.25, 0.25]

      drafts_to_test = [
        {"well-matched", [0.40, 0.35, 0.15, 0.10]},
        {"inverted", [0.05, 0.15, 0.30, 0.50]},
        {"peaked-wrong", [0.01, 0.01, 0.01, 0.97]},
        {"partial-support", [0.0, 0.5, 0.5, 0.0]}
      ]

      trials = 30_000

      for {_label, draft} <- drafts_to_test do
        {counts, _s} =
          Enum.reduce(
            1..trials,
            {%{0 => 0, 1 => 0, 2 => 0, 3 => 0}, :rand.seed_s(:exsss, {7, 8, 9})},
            fn _, {acc, s} ->
              {draft_tok, s1} = sample_from_dist(draft, s)
              tree = VerifyTree.from_chain(0, [draft_tok])

              res =
                Speculative.verify_stochastic(
                  tree,
                  [target, leaf_target],
                  [draft, [0.0, 0.0, 0.0, 0.0]],
                  s1
                )

              emitted_first = hd(res.committed_tokens)
              {Map.update!(acc, emitted_first, &(&1 + 1)), res.rng_state}
            end
          )

        for {expected_p, tok} <- Enum.with_index(target) do
          empirical = counts[tok] / trials
          assert_in_delta empirical, expected_p, 0.012
        end
      end
    end

    test "marginal and joint distributions match target_probs on branching trees (independent and without_replacement)" do
      root_probs = [0.50, 0.30, 0.15, 0.05]
      root_draft = [0.10, 0.20, 0.30, 0.40]

      # Distinct depth-2 target distributions conditioned on first token
      next_probs_by_tok = %{
        0 => [0.10, 0.70, 0.10, 0.10],
        1 => [0.60, 0.10, 0.20, 0.10],
        2 => [0.15, 0.15, 0.60, 0.10],
        3 => [0.25, 0.25, 0.25, 0.25]
      }

      next_draft = [0.25, 0.25, 0.25, 0.25]
      zero_row = [0.0, 0.0, 0.0, 0.0]
      trials = 25_000

      run_tree_sim = fn mode ->
        empty_counts = %{0 => 0, 1 => 0, 2 => 0, 3 => 0}
        init = {empty_counts, empty_counts, 0, 0, :rand.seed_s(:exsss, {41, 42, 43})}

        Enum.reduce(1..trials, init, fn _, {c1, c2_given_0, c2_0_n, acc_depth1, s} ->
          {d1_toks, s1} =
            case mode do
              :independent ->
                {a, sa} = sample_from_dist(root_draft, s)
                {b, sb} = sample_from_dist(root_draft, sa)
                {c, sc} = sample_from_dist(root_draft, sb)
                {[a, b, c], sc}

              :without_replacement ->
                sample_without_replacement(root_draft, 3, s)
            end

          # Attach 1 grandchild to each of the 3 depth-1 children (7-node branching tree)
          {g0, s2} = sample_from_dist(next_draft, s1)
          {g1, s3} = sample_from_dist(next_draft, s2)
          {g2, s4} = sample_from_dist(next_draft, s3)

          [a, b, c] = d1_toks
          tree = VerifyTree.new([0, a, b, c, g0, g1, g2], [-1, 0, 0, 0, 1, 2, 3])

          t_probs = [
            root_probs,
            next_probs_by_tok[a],
            next_probs_by_tok[b],
            next_probs_by_tok[c],
            next_draft,
            next_draft,
            next_draft
          ]

          d_probs = [root_draft, next_draft, next_draft, next_draft, zero_row, zero_row, zero_row]

          res =
            Speculative.verify_stochastic(tree, t_probs, d_probs, s4, sibling_sampling: mode)

          tok1 = Enum.at(res.committed_tokens, 0)
          c1_next = Map.update!(c1, tok1, &(&1 + 1))
          acc_next = acc_depth1 + if(res.accepted_drafts >= 1, do: 1, else: 0)

          # When depth-1 accepted tok1 == 0, tok2 is emitted from next_probs_by_tok[0]
          {c2_next, c2_n_next} =
            if res.accepted_drafts >= 1 and tok1 == 0 do
              tok2 = Enum.at(res.committed_tokens, 1)
              {Map.update!(c2_given_0, tok2, &(&1 + 1)), c2_0_n + 1}
            else
              {c2_given_0, c2_0_n}
            end

          {c1_next, c2_next, c2_n_next, acc_next, res.rng_state}
        end)
      end

      {c1_ind, c2_ind, n2_ind, acc_ind, _} = run_tree_sim.(:independent)
      {c1_wor, c2_wor, n2_wor, acc_wor, _} = run_tree_sim.(:without_replacement)

      for {c1, c2, n2} <- [{c1_ind, c2_ind, n2_ind}, {c1_wor, c2_wor, n2_wor}] do
        for {expected, tok} <- Enum.with_index(root_probs) do
          assert_in_delta c1[tok] / trials, expected, 0.012
        end

        assert n2 > 4_000

        for {expected, tok} <- Enum.with_index(next_probs_by_tok[0]) do
          assert_in_delta c2[tok] / n2, expected, 0.02
        end
      end

      # 3-branch without-replacement accepts strictly more often than i.i.d. sampling
      assert acc_wor > acc_ind
    end

    test "supports per-child draft distributions (draft_indexing: :child) and validates bad inputs" do
      root_probs = [0.55, 0.25, 0.15, 0.05]
      q_child1 = [0.10, 0.40, 0.30, 0.20]
      q_child2 = [0.35, 0.15, 0.25, 0.25]
      leaf = [0.25, 0.25, 0.25, 0.25]
      zero = [0.0, 0.0, 0.0, 0.0]
      trials = 20_000

      {counts, _s} =
        Enum.reduce(
          1..trials,
          {%{0 => 0, 1 => 0, 2 => 0, 3 => 0}, :rand.seed_s(:exsss, {5, 6, 7})},
          fn _, {acc, s} ->
            {t1, s1} = sample_from_dist(q_child1, s)
            {t2, s2} = sample_from_dist(q_child2, s1)
            tree = VerifyTree.new([0, t1, t2], [-1, 0, 0])

            res =
              Speculative.verify_stochastic(
                tree,
                [root_probs, leaf, leaf],
                [zero, q_child1, q_child2],
                s2,
                draft_indexing: :child
              )

            {Map.update!(acc, hd(res.committed_tokens), &(&1 + 1)), res.rng_state}
          end
        )

      for {expected, tok} <- Enum.with_index(root_probs) do
        assert_in_delta counts[tok] / trials, expected, 0.015
      end

      tree = VerifyTree.from_chain(0, [1])

      assert_raise ArgumentError, ~r/vocab mismatch/, fn ->
        Speculative.verify_stochastic(tree, [[0.5, 0.5], [0.5, 0.5]], [[1.0], [1.0]], [0.1, 0.2])
      end

      assert_raise ArgumentError, ~r/out of range/, fn ->
        bad_tree = VerifyTree.from_chain(0, [3])

        Speculative.verify_stochastic(
          bad_tree,
          [[0.5, 0.5], [0.5, 0.5]],
          [[0.5, 0.5], [0.0, 0.0]],
          [0.1, 0.2]
        )
      end

      assert_raise ArgumentError, ~r/finite non-negative/, fn ->
        Speculative.verify_stochastic(tree, [[-0.1, 1.1], [0.5, 0.5]], [[0.5, 0.5], [0.0, 0.0]], [
          0.1,
          0.2
        ])
      end

      assert_raise ArgumentError, ~r/positive probability mass/, fn ->
        Speculative.verify_stochastic(tree, [[0.0, 0.0], [0.5, 0.5]], [[0.5, 0.5], [0.0, 0.0]], [
          0.1,
          0.2
        ])
      end

      assert_raise ArgumentError, ~r/exhausted provided uniforms/, fn ->
        Speculative.verify_stochastic(
          tree,
          [[0.5, 0.5], [0.5, 0.5]],
          [[0.5, 0.5], [0.0, 0.0]],
          []
        )
      end

      assert_raise ArgumentError, ~r/\[0\.0, 1\.0\)/, fn ->
        Speculative.verify_stochastic(tree, [[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.0, 0.0]], [
          1.0,
          0.5
        ])
      end
    end
  end

  ## 5. Adaptive VerifyBudget cost controller

  describe "VerifyBudget" do
    test "expected_tokens and cost interpolation/extrapolation obey analytical formulas" do
      assert_in_delta VerifyBudget.expected_tokens(0.0, 0), 1.0, 1.0e-12
      assert_in_delta VerifyBudget.expected_tokens(0.0, 8), 1.0, 1.0e-12
      assert_in_delta VerifyBudget.expected_tokens(1.0, 8), 9.0, 1.0e-12
      assert_in_delta VerifyBudget.expected_tokens(0.5, 3), 1.875, 1.0e-12
      assert_in_delta VerifyBudget.expected_tokens(0.8, 4), 3.3616, 1.0e-12

      budget =
        VerifyBudget.new(
          t_decode_ms: 8.0,
          verify_costs_ms: %{1 => 8.0, 4 => 11.0, 8 => 15.0}
        )

      assert_in_delta VerifyBudget.t_verify_ms(budget, 1), 8.0, 1.0e-12
      assert_in_delta VerifyBudget.t_verify_ms(budget, 4), 11.0, 1.0e-12
      # Linear interpolation between (4, 11.0) and (8, 15.0): slope 1.0 ms/token
      assert_in_delta VerifyBudget.t_verify_ms(budget, 6), 13.0, 1.0e-12
      # Linear extrapolation above (8, 15.0): slope 1.0 ms/token
      assert_in_delta VerifyBudget.t_verify_ms(budget, 12), 19.0, 1.0e-12
      assert VerifyBudget.verify_cost_ms(budget, 6) == VerifyBudget.t_verify_ms(budget, 6)
    end

    test "recommend_draft_len disables speculation at low gain and picks optimal k at high gain" do
      measured_costs = %{1 => 10.0, 2 => 11.8, 4 => 14.0, 8 => 19.0, 16 => 32.0}

      # Low acceptance: best gain <= 1.0 -> returns 0 to bound worst-case slowdown
      low_b =
        VerifyBudget.new(
          alpha: 0.15,
          t_decode_ms: 10.0,
          t_draft_ms: 0.3,
          verify_costs_ms: measured_costs,
          max_draft_len: 15
        )

      assert VerifyBudget.recommend_draft_len(low_b) == 0
      assert Speculative.recommend_draft_len(low_b) == 0

      # High acceptance: picks exact throughput-maximizing k*
      high_b =
        VerifyBudget.new(
          alpha: 0.82,
          t_decode_ms: 10.0,
          t_draft_ms: 0.25,
          verify_costs_ms: measured_costs,
          max_draft_len: 15
        )

      k_opt = VerifyBudget.recommend_draft_len(high_b)
      assert k_opt > 0
      assert VerifyBudget.expected_speedup(high_b, k_opt) > 1.0

      # Verify k_opt matches brute-force argmax over 1..15
      {brute_k, _} =
        1..15
        |> Enum.map(fn k -> {k, VerifyBudget.expected_speedup(high_b, k)} end)
        |> Enum.max_by(fn {_k, gain} -> gain end)

      assert k_opt == brute_k

      # Higher per-draft cost shrinks or disables recommended k
      expensive_draft = %{high_b | t_draft_ms: 3.5}
      assert VerifyBudget.recommend_draft_len(expensive_draft) < k_opt

      # Respects min_gain threshold
      strict_b =
        VerifyBudget.new(
          alpha: 0.82,
          t_decode_ms: 10.0,
          t_draft_ms: 0.25,
          verify_costs_ms: measured_costs,
          min_gain: 5.0
        )

      assert VerifyBudget.recommend_draft_len(strict_b) == 0
    end

    test "record_acceptance tracks geometric alpha without truncation bias and record_timing updates costs" do
      for true_alpha <- [0.25, 0.75, 0.90] do
        draft_len = 8
        b0 = VerifyBudget.new(alpha: 0.5, ema_weight: 0.05)
        seed = :rand.seed_s(:exsss, {trunc(true_alpha * 100), 17, 29})

        {b_final, _s} =
          Enum.reduce(1..600, {b0, seed}, fn _, {b, s} ->
            # Simulate truncated geometric acceptance count in 0..draft_len
            {accepted, s_next} =
              Enum.reduce_while(1..draft_len, {0, s}, fn _, {acc, st} ->
                {u, st2} = :rand.uniform_s(st)
                if u < true_alpha, do: {:cont, {acc + 1, st2}}, else: {:halt, {acc, st2}}
              end)

            {VerifyBudget.record_acceptance(b, accepted, draft_len), s_next}
          end)

        assert b_final.observations == 600
        assert_in_delta b_final.alpha, true_alpha, 0.08
      end

      # draft_len == 0 is a no-op
      b = VerifyBudget.new(alpha: 0.6, t_decode_ms: 10.0, ema_weight: 0.5)
      assert VerifyBudget.record_acceptance(b, 0, 0) == b

      # record_timing updates t_decode_ms (m=1), verify_costs_ms[m], and t_draft_ms
      b1 = VerifyBudget.record_timing(b, 1, 12.0, draft_ms: 0.4)
      assert_in_delta b1.t_decode_ms, 11.0, 1.0e-12
      assert_in_delta b1.t_draft_ms, 0.4, 1.0e-12

      b2 = VerifyBudget.record_timing(b1, 8, 16.0, draft_ms: 0.6)
      assert_in_delta VerifyBudget.t_verify_ms(b2, 8), 16.0, 1.0e-12
      assert_in_delta b2.t_draft_ms, 0.5, 1.0e-12
    end
  end

  ## 6. Opt-in PromptLookup suffix drafter

  describe "PromptLookup" do
    test "draft_chain prefers longest n-gram then most recent match and respects bounds" do
      # Older 2-gram [10, 20] -> [99, 98]; more recent 3-gram [5, 10, 20] -> [30, 40, 50]
      context = [10, 20, 99, 98, 1, 5, 10, 20, 30, 40, 50, 2, 5, 10, 20]

      assert PromptLookup.draft_chain(context, max_ngram: 4, min_ngram: 1, draft_len: 4) ==
               [30, 40, 50, 2]

      # With max_ngram: 2, [10, 20] matches most recently at index 6 -> [30, 40, 50, 2]
      assert PromptLookup.draft_chain(context, max_ngram: 2, draft_len: 3) == [30, 40, 50]

      # Supports 1D integer Nx.Tensor context
      assert PromptLookup.draft_chain(Nx.tensor(context, type: :s32), draft_len: 3) == [
               30,
               40,
               50
             ]

      # Periodic sequence self-overlap match
      assert PromptLookup.draft_chain([1, 2, 1, 2, 1], max_ngram: 3, draft_len: 4) == [2, 1]

      # Window cap excludes older match
      assert PromptLookup.draft_chain([7, 8, 9, 1, 2, 3, 4, 7, 8], max_window: 4, draft_len: 4) ==
               []

      # No match / empty / draft_len: 0
      assert PromptLookup.draft_chain([1, 2, 3, 4], draft_len: 4) == []
      assert PromptLookup.draft_chain([], draft_len: 4) == []
      assert PromptLookup.draft_chain(context, draft_len: 0) == []
    end

    test "draft_tree builds deduplicated branching VerifyTree and integrates losslessly with verify_greedy" do
      # Multiple historical continuations after [10, 20]:
      #   [30, 40, 50] (shared prefix 30)
      #   [30, 41, 51] (shared prefix 30)
      #   [60, 70, 80] (distinct branch)
      context = [10, 20, 30, 40, 50, 1, 10, 20, 30, 41, 51, 2, 10, 20, 60, 70, 80, 3, 10, 20]

      tree =
        PromptLookup.draft_tree(context,
          max_ngram: 3,
          min_ngram: 2,
          draft_len: 3,
          max_nodes: 12,
          max_branches: 4
        )

      assert %VerifyTree{} = tree
      assert hd(tree.tokens) == 20
      assert tree.size <= 12
      assert tree.max_depth <= 3

      # Root branches to both 30 and 60 (deduplicated: 30 appears once under root!)
      root_child_tokens = Enum.map(tree.children[0], &Enum.at(tree.tokens, &1))
      assert Enum.sort(root_child_tokens) == [30, 60]

      # Node for shared prefix 30 branches to both 40 and 41
      node_30 = Enum.find(tree.children[0], fn c -> Enum.at(tree.tokens, c) == 30 end)
      node_30_child_tokens = Enum.map(tree.children[node_30], &Enum.at(tree.tokens, &1))
      assert Enum.sort(node_30_child_tokens) == [40, 41]

      # No duplicate sibling tokens anywhere in the tree
      for {_parent, kids} <- tree.children do
        kid_toks = Enum.map(kids, &Enum.at(tree.tokens, &1))
        assert length(kid_toks) == length(Enum.uniq(kid_toks))
      end

      # Single-match context collapses to a linear chain matching draft_chain
      single_ctx = [1, 2, 3, 4, 5, 6, 1, 2]
      chain_tree = PromptLookup.draft_tree(single_ctx, draft_len: 4, max_nodes: 16)

      assert chain_tree ==
               VerifyTree.from_chain(2, PromptLookup.draft_chain(single_ctx, draft_len: 4))

      # No-match returns 1-node root tree
      no_match_tree = PromptLookup.draft_tree([1, 2, 3, 4], draft_len: 4)
      assert no_match_tree == VerifyTree.from_chain(4, [])

      # Strict max_nodes cap
      capped =
        PromptLookup.draft_tree(context, max_ngram: 3, min_ngram: 2, draft_len: 5, max_nodes: 6)

      assert capped.size == 6

      # End-to-end speculative decoding on repetitive target pattern preserves exact parity & accepts drafts
      pattern = [10, 20, 30, 40, 50, 60]
      prompt = pattern ++ [10, 20]
      oracle = fn prefix -> Enum.at(pattern, rem(length(prefix), length(pattern))) end
      ref = autoregressive_greedy(prompt, 24, oracle)

      {emitted, total_accepted} =
        Stream.unfold({prompt, [], 0}, fn
          {_ctx, acc, _accepted} when length(acc) >= 24 ->
            nil

          {ctx, acc, accepted} ->
            draft_t =
              PromptLookup.draft_tree(ctx,
                max_ngram: 3,
                min_ngram: 1,
                draft_len: 5,
                max_nodes: 16
              )

            hist_before_root = Enum.drop(ctx, -1)
            targets = eval_tree_with_oracle(draft_t, hist_before_root, oracle)
            res = Speculative.verify_greedy(draft_t, targets)
            next_ctx = ctx ++ res.committed_tokens
            next_acc = acc ++ res.committed_tokens
            next_accepted = accepted + res.accepted_drafts
            {{next_acc, next_accepted}, {next_ctx, next_acc, next_accepted}}
        end)
        |> Enum.to_list()
        |> List.last()

      assert Enum.take(emitted, 24) == ref
      assert total_accepted >= 16
    end
  end

  ## 7. Mass-calibrated best-first VerifyTree builder (from_mass)

  describe "VerifyTree.from_mass/2,3" do
    defp tree_node_masses(
           %VerifyTree{size: size, tokens: tokens, parents: parents, depths: depths},
           depth_dists
         ) do
      toks = List.to_tuple(tokens)
      pars = List.to_tuple(parents)
      deps = List.to_tuple(depths)

      Enum.reduce(1..(size - 1)//1, %{0 => 1.0}, fn idx, acc ->
        p_idx = elem(pars, idx)
        p_mass = Map.fetch!(acc, p_idx)
        depth = elem(deps, idx)
        dist = Enum.at(depth_dists, depth - 1)
        tok = elem(toks, idx)
        Map.put(acc, idx, p_mass * Map.fetch!(dist, tok))
      end)
    end

    test "satisfies monotonic cumulative mass ordering and maximizes total prefix mass" do
      # Factorized per-depth candidate distributions (3 depths, 3 tokens each)
      d1 = %{10 => 0.55, 20 => 0.30, 30 => 0.15}
      d2 = %{11 => 0.70, 21 => 0.20, 31 => 0.10}
      d3 = %{12 => 0.60, 22 => 0.25, 32 => 0.15}
      dists = [d1, d2, d3]

      # Enumerate every valid node mass in the full 3-level tree (1 + 3 + 9 + 27 = 40 nodes)
      all_nodes =
        for({t1, p1} <- d1, do: {[t1], p1}) ++
          for({t1, p1} <- d1, {t2, p2} <- d2, do: {[t1, t2], p1 * p2}) ++
          for({t1, p1} <- d1, {t2, p2} <- d2, {t3, p3} <- d3, do: {[t1, t2, t3], p1 * p2 * p3})

      sorted_all_masses =
        all_nodes |> Enum.map(&elem(&1, 1)) |> Enum.sort(:desc)

      for m <- [1, 4, 8, 16, 32] do
        tree = VerifyTree.from_mass(7, dists, max_nodes: m)
        assert tree.size == m
        assert hd(tree.tokens) == 7

        masses = tree_node_masses(tree, dists)
        ordered_masses = for i <- 0..(m - 1), do: Map.fetch!(masses, i)

        # Monotonic non-increasing expansion order across all selected nodes
        for {a, b} <- Enum.zip(ordered_masses, tl(ordered_masses)) do
          assert a + 1.0e-12 >= b
        end

        # Monotonic non-increasing along every parent -> child edge
        for i <- 1..(m - 1)//1 do
          p = Enum.at(tree.parents, i)
          assert Map.fetch!(masses, p) + 1.0e-12 >= Map.fetch!(masses, i)
        end

        # Prefix mass optimality: sum of draft node masses equals exact top-(m-1) global sum
        selected_draft_sum = ordered_masses |> tl() |> Enum.sum()
        optimal_draft_sum = sorted_all_masses |> Enum.take(m - 1) |> Enum.sum()
        assert_in_delta selected_draft_sum, optimal_draft_sum, 1.0e-12

        # Valid u32 ancestor bitmask invariants
        if m == 32 do
          assert Enum.all?(tree.tree_mask, &(&1 >= 1 and &1 <= 0xFFFFFFFF))
        end
      end
    end

    test "supports logits, 2D Nx tensors, truncated sparse probs, path callbacks, and pruning bounds" do
      # Logits with temperature scaling match explicit softmax probabilities
      logits = [[2.0, 1.0, 0.0], [1.5, 0.5, -0.5]]
      t_logits = VerifyTree.from_mass(0, logits, max_nodes: 6, input: :logits, temperature: 0.5)
      assert t_logits.size == 6
      assert hd(t_logits.tokens) == 0
      # Highest-mass child of root must be token 0
      assert Enum.at(t_logits.tokens, 1) == 0

      # 2D Nx.Tensor input matches nested list input identically
      tensor_dists = Nx.tensor([[0.6, 0.3, 0.1], [0.7, 0.2, 0.1], [0.5, 0.3, 0.2]], type: :f32)
      t_nx = VerifyTree.from_mass(5, tensor_dists, max_nodes: 10)
      t_list = VerifyTree.from_mass(5, Nx.to_list(tensor_dists), max_nodes: 10)
      assert t_nx == t_list

      # Truncated sparse top-k probabilities preserve true mass (do NOT renormalize sum < 1)
      # Depth 1: tok 10 has p=0.40, tok 20 has p=0.35 (sum=0.75 < 1)
      # Depth 2: tok 11 has p=0.50 -> child (10,11) has mass 0.20 < 0.35 (tok 20 at depth 1!)
      # If wrongly renormalized, tok 10 would become 0.533 and depth-2 mass would be inflated.
      sparse_dists = [[{10, 0.40}, {20, 0.35}], [{11, 0.50}]]
      t_sparse = VerifyTree.from_mass(1, sparse_dists, max_nodes: 4, min_mass: 0.25)
      # Only tok 10 (0.40) and tok 20 (0.35) exceed min_mass 0.25; (10,11) is 0.20 <= 0.25
      assert t_sparse.tokens == [1, 10, 20]
      assert t_sparse.parents == [-1, 0, 0]

      # Path-conditioned callback expands distinct continuations per branch
      expand_fn = fn path, depth ->
        case {List.last(path), depth} do
          {9, 1} -> [{100, 0.6}, {200, 0.4}]
          {100, 2} -> [{101, 0.9}, {102, 0.1}]
          {200, 2} -> [{201, 0.5}]
          _ -> []
        end
      end

      t_cb = VerifyTree.from_mass(9, expand_fn, max_nodes: 5, top_k: 2)
      # Expansion order by mass:
      #   idx 1: tok 100 (mass 0.60, parent 0)
      #   idx 2: tok 101 (mass 0.54, parent 1)
      #   idx 3: tok 200 (mass 0.40, parent 0)
      #   idx 4: tok 201 (mass 0.20, parent 3)
      assert t_cb.tokens == [9, 100, 101, 200, 201]
      assert t_cb.parents == [-1, 0, 1, 0, 3]
      assert t_cb.depths == [0, 1, 2, 1, 2]

      # max_depth: 1 restricts to depth-1 siblings only
      t_shallow = VerifyTree.from_mass(9, expand_fn, max_nodes: 8, max_depth: 1)
      assert t_shallow.max_depth == 1
      assert t_shallow.tokens == [9, 100, 200]
    end
  end

  ## 8. Closed-loop adaptive VerifyBudget governor (batch cutoff + auto-disable + probing)

  describe "VerifyBudget closed-loop governor" do
    test "break_even_ratio and break_even_alpha match exact expected_speedup crossover" do
      budget =
        VerifyBudget.new(
          alpha: 0.5,
          t_decode_ms: 10.0,
          t_draft_ms: 0.25,
          verify_costs_ms: %{1 => 10.0, 2 => 11.5, 4 => 14.0, 8 => 19.0},
          min_gain: 1.05
        )

      for k <- [1, 3, 7] do
        ratio = VerifyBudget.break_even_ratio(budget, k)
        expected_ratio = (VerifyBudget.t_verify_ms(budget, k + 1) + k * 0.25) / 10.0
        assert_in_delta ratio, expected_ratio, 1.0e-12

        a_star = VerifyBudget.break_even_alpha(budget, k)
        assert is_float(a_star) and a_star > 0.0 and a_star < 1.0

        b_at_star = %{budget | alpha: a_star}
        assert_in_delta VerifyBudget.expected_speedup(b_at_star, k), budget.min_gain, 1.0e-7
      end

      # Unreachable when cost ratio * min_gain > k + 1
      impossible =
        VerifyBudget.new(
          t_decode_ms: 5.0,
          verify_costs_ms: %{1 => 5.0, 2 => 15.0},
          min_gain: 1.0
        )

      assert VerifyBudget.break_even_alpha(impossible, 1) == nil
    end

    test "auto-disables to K=0 on low live acceptance and recovers via periodic probing" do
      costs = %{1 => 10.0, 2 => 11.8, 4 => 14.0, 8 => 19.0}

      b0 =
        VerifyBudget.new(
          alpha: 0.80,
          ema_weight: 0.35,
          t_decode_ms: 10.0,
          t_draft_ms: 0.2,
          verify_costs_ms: costs,
          max_draft_len: 7,
          probe_interval: 5,
          probe_draft_len: 2
        )

      {k0, b1} = VerifyBudget.next_draft_len(b0)
      assert k0 > 0
      assert b1.state == :active

      # Drive acceptance down with 15 zero-accept steps -> governor must drop cleanly to K=0
      b_low =
        Enum.reduce(1..15, b1, fn _, b ->
          {k, b_step} = VerifyBudget.next_draft_len(b)
          if k > 0, do: VerifyBudget.observe(b_step, 0, k), else: b_step
        end)

      assert VerifyBudget.recommend_draft_len(b_low) == 0

      # While below break-even, next_draft_len stays at K=0 for (probe_interval - 1) steps,
      # then emits exactly 1 probe of width probe_draft_len on step probe_interval.
      b_reset = %{b_low | disabled_steps: 0, probe_count: 0}

      {emitted_ks, b_after_probe} =
        Enum.map_reduce(1..5, b_reset, fn _, b -> VerifyBudget.next_draft_len(b) end)

      assert emitted_ks == [0, 0, 0, 0, 2]
      assert b_after_probe.state == :probing
      assert b_after_probe.probe_count == 1
      assert b_after_probe.disabled_steps == 0

      # When the underlying regime becomes predictable again (full acceptance on probes),
      # the closed-loop governor automatically re-enables speculation (K > 0, state == :active).
      b_recovered =
        Enum.reduce(1..15, b_after_probe, fn _, b ->
          {k, b_step} = VerifyBudget.next_draft_len(b)
          if k > 0, do: VerifyBudget.observe(b_step, k, k), else: b_step
        end)

      assert b_recovered.state == :active
      assert VerifyBudget.recommend_draft_len(b_recovered) > 0
      assert b_recovered.alpha > VerifyBudget.break_even_alpha(b_recovered, 1)
    end

    test "enforces roofline batch-size cutoff and suppresses probing above cutoff" do
      costs = %{1 => 10.0, 2 => 11.5, 4 => 13.5, 8 => 18.0}

      b =
        VerifyBudget.new(
          alpha: 0.85,
          t_decode_ms: 10.0,
          t_draft_ms: 0.1,
          verify_costs_ms: costs,
          disable_above_batch_size: 16,
          probe_interval: 3,
          probe_draft_len: 2
        )

      # At or below cutoff -> active
      refute VerifyBudget.batch_cutoff_exceeded?(b, 16)
      assert VerifyBudget.recommend_draft_len(b, batch_size: 16) > 0

      # Above cutoff -> strictly K=0 even with high alpha and NEVER probes
      assert VerifyBudget.batch_cutoff_exceeded?(b, 17)
      assert VerifyBudget.recommend_draft_len(b, batch_size: 17) == 0
      assert Speculative.recommend_draft_len(b, batch_size: 32) == 0

      {ks_high_bs, b_high} =
        Enum.map_reduce(1..10, b, fn _, acc ->
          VerifyBudget.next_draft_len(acc, batch_size: 24)
        end)

      assert ks_high_bs == List.duplicate(0, 10)
      assert b_high.probe_count == 0
      assert b_high.state == :disabled

      # Dropping batch size back <= 16 immediately restores active speculation
      {k_resumed, b_resumed} = VerifyBudget.next_draft_len(b_high, batch_size: 8)
      assert k_resumed > 0
      assert b_resumed.state == :active
    end
  end

  ## 9. FR-Spec draft lm_head shortlisting

  describe "Shortlist" do
    test "builds sorted unique union with exact bijections, prompt preservation, alignment, and BW cut" do
      hot = [50, 10, 30, 10, 20, 40]
      prompt = [999, 30, 500, 999, 777]

      sl = Shortlist.build(hot, prompt, vocab_size: 2048)

      assert sl.active_ids == [10, 20, 30, 40, 50, 500, 777, 999]
      assert sl.size == 8
      assert sl.hot_count == 5
      assert sl.prompt_added_count == 3

      # Exact round-trip bijection on every active index and token
      for {full_id, short_idx} <- Enum.with_index(sl.active_ids) do
        assert Shortlist.member?(sl, full_id)
        assert Shortlist.to_short_id(sl, full_id) == {:ok, short_idx}
        assert Shortlist.to_full_id(sl, short_idx) == full_id
      end

      refute Shortlist.member?(sl, 123)
      assert Shortlist.to_short_id(sl, 123) == :error

      # List and Nx.Tensor mapping round-trips
      assert Shortlist.to_full_ids(sl, [0, 5, 7]) == [10, 500, 999]

      mapped_t = Shortlist.to_full_ids(sl, Nx.tensor([[0, 2], [6, 7]], type: :s32))
      assert mapped_t.shape == {2, 2}
      assert Nx.to_list(mapped_t) == [[10, 30], [777, 999]]

      # Prompt priority under max_size cap: rare prompt tokens are never evicted by hot tokens
      capped = Shortlist.build(hot, prompt, vocab_size: 2048, max_size: 5)
      assert capped.size == 5
      for tok <- Enum.uniq(prompt), do: assert(Shortlist.member?(capped, tok))
      assert capped.active_ids == Enum.sort(capped.active_ids)

      # Tile alignment padding preserves uniqueness, sorting, and vocab bounds
      aligned = Shortlist.build(hot, prompt, vocab_size: 2048, align_to: 16)
      assert aligned.size == 16
      assert rem(aligned.size, 16) == 0
      assert aligned.active_ids == Enum.uniq(Enum.sort(aligned.active_ids))

      # Incremental prompt update adds new tokens cleanly
      updated = Shortlist.update_prompt(sl, [1500, 500, 12])
      assert updated.size == 10
      assert Shortlist.member?(updated, 1500)
      assert Shortlist.member?(updated, 12)
      assert updated.active_ids == Enum.sort(updated.active_ids)

      # Bandwidth reduction check for V >= 100K (Qwen4 248,320 vocab with 32K shortlist)
      hot_32k = Enum.to_list(0..32_767)
      sl_qwen4 = Shortlist.build(hot_32k, [240_000, 248_000], vocab_size: 248_320)
      bw = Shortlist.bandwidth_reduction(sl_qwen4)
      assert bw.shortlist_size == 32_770
      assert bw.reduction_fraction > 0.86
    end

    test "gather_rows and scatter_probs integrate losslessly with Speculative.verify_stochastic/5" do
      # Full vocab V=8, draft restricted to 3-token shortlist [1, 4, 6]
      sl = Shortlist.build([4, 1], [6], vocab_size: 8)
      assert sl.active_ids == [1, 4, 6]

      # Verify gather_rows selects the exact active rows from a {V, K} matrix
      lm_head = Nx.iota({8, 3}, type: :f32)
      short_head = Shortlist.gather_rows(lm_head, sl)
      assert short_head.shape == {3, 3}
      assert Nx.to_list(short_head) == [[3.0, 4.0, 5.0], [12.0, 13.0, 14.0], [18.0, 19.0, 20.0]]

      # Full target distribution has support OUTSIDE the shortlist (tokens 0, 2, 3, 5, 7)
      target_full = [0.20, 0.25, 0.10, 0.05, 0.20, 0.05, 0.10, 0.05]
      draft_short = [0.50, 0.30, 0.20]
      leaf_target = List.duplicate(0.125, 8)
      zero_short = [0.0, 0.0, 0.0]

      draft_full_t = Shortlist.scatter_probs([draft_short, zero_short], sl)
      assert draft_full_t.shape == {2, 8}
      assert_in_delta Nx.to_number(Nx.sum(draft_full_t[0])), 1.0, 1.0e-6

      # Monte Carlo proof: even with draft restricted to 3/8 tokens, full-vocab verification
      # recovers the EXACT 8-token target distribution (including out-of-shortlist tokens!).
      trials = 25_000
      init_counts = Map.new(0..7, &{&1, 0})

      {counts, _s} =
        Enum.reduce(1..trials, {init_counts, :rand.seed_s(:exsss, {71, 72, 73})}, fn _,
                                                                                     {acc, s} ->
          {short_tok, s1} = sample_from_dist(draft_short, s)
          full_draft_tok = Shortlist.to_full_id(sl, short_tok)
          tree = VerifyTree.from_chain(0, [full_draft_tok])

          res =
            Speculative.verify_stochastic(
              tree,
              [target_full, leaf_target],
              draft_full_t,
              s1
            )

          {Map.update!(acc, hd(res.committed_tokens), &(&1 + 1)), res.rng_state}
        end)

      for {expected, tok} <- Enum.with_index(target_full) do
        assert_in_delta counts[tok] / trials, expected, 0.012
      end
    end
  end
end
