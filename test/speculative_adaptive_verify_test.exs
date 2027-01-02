defmodule DarkFlameMaster.SpeculativeAdaptiveVerifyTest do
  use ExUnit.Case, async: true

  alias DarkFlameMaster.Speculative.{AdaptiveVerify, SuffixDrafter, VerifyBudget, VerifyTree}

  defp ground_truth_prob(f) do
    z =
      -0.4 + 3.2 * (f.top1_prob - 0.5) + 1.4 * :math.tanh(f.logit_margin / 4.0) -
        1.1 * :math.tanh(f.entropy / 2.0) - 0.6 * ((f.position - 1) / 15.0) +
        0.9 * :math.tanh(f.streak / 4.0)

    1.0 / (1.0 + :math.exp(-z))
  end

  defp sample_mixed_stream(count, seed) do
    rng = :rand.seed_s(:exsss, seed)

    {rev, _} =
      Enum.reduce(1..count, {[], rng}, fn i, {acc, s} ->
        {u1, s1} = :rand.uniform_s(s)
        {u2, s2} = :rand.uniform_s(s1)
        {u3, s3} = :rand.uniform_s(s2)
        {u4, s4} = :rand.uniform_s(s3)
        {u5, s5} = :rand.uniform_s(s4)

        f =
          if rem(i, 2) == 0 do
            %{
              top1_prob: 0.6 + 0.38 * u1,
              logit_margin: 1.5 + 5.0 * u2,
              entropy: 0.1 + 0.8 * u3,
              position: rem(i, 8) + 1,
              streak: trunc(u4 * 8)
            }
          else
            %{
              top1_prob: 0.08 + 0.35 * u1,
              logit_margin: 0.1 + 1.2 * u2,
              entropy: 1.8 + 2.5 * u3,
              position: rem(i, 8) + 1,
              streak: trunc(u4 * 2)
            }
          end

        p = ground_truth_prob(f)
        {[{f, u5 < p, p} | acc], s5}
      end)

    Enum.reverse(rev)
  end

  describe "feature extraction and NaN/Inf fail-closed safety" do
    test "extracts top1_prob, logit_margin, and entropy from logits, probs, and Nx tensors" do
      logits = [4.0, 1.0, 0.0, -2.0]
      {:ok, f_list} = AdaptiveVerify.extract_features(logits, position: 2, streak: 3)

      {:ok, f_tensor} =
        AdaptiveVerify.extract_features(Nx.tensor(logits, type: :f32), position: 2, streak: 3)

      assert_in_delta f_list.top1_prob, f_tensor.top1_prob, 1.0e-5
      assert_in_delta f_list.logit_margin, 3.0, 1.0e-5
      assert f_list.top1_prob > 0.9
      assert f_list.entropy > 0.0 and f_list.entropy < 0.5
      assert f_list.position == 2.0
      assert f_list.streak == 3.0

      {:ok, f_probs} = AdaptiveVerify.extract_features(%{10 => 0.8, 20 => 0.2}, input: :probs)
      assert_in_delta f_probs.top1_prob, 0.8, 1.0e-6
      assert_in_delta f_probs.logit_margin, :math.log(4.0), 1.0e-6
    end

    test "fails closed on NaN, Inf, negative probs, and corrupted observations" do
      assert {:error, :non_finite} = AdaptiveVerify.extract_features([1.0, :nan, 0.5])
      assert {:error, :non_finite} = AdaptiveVerify.extract_features([1.0, :infinity])
      assert {:error, :non_finite} = AdaptiveVerify.extract_features([1.0, :neg_infinity])
      assert {:error, :non_finite} = AdaptiveVerify.extract_features([-0.1, 1.1], input: :probs)
      assert {:error, :empty} = AdaptiveVerify.extract_features([])

      nan_tensor =
        Nx.tensor([1.0, 0.0], type: :f32) |> Nx.divide(Nx.tensor([0.0, 0.0], type: :f32))

      assert {:error, :non_finite} = AdaptiveVerify.extract_features(nan_tensor)

      m = AdaptiveVerify.new()

      for bad <- [
            %{top1_prob: :nan},
            %{logit_margin: :infinity},
            %{entropy: :neg_infinity},
            %{top1_prob: 1.5},
            %{entropy: -1.0},
            %{position: 1.0e15},
            :not_a_map
          ] do
        assert AdaptiveVerify.predict_prob(m, bad) == 0.0
      end

      m_after =
        m
        |> AdaptiveVerify.observe(%{top1_prob: :nan}, true)
        |> AdaptiveVerify.observe(%{logit_margin: :infinity}, false)
        |> AdaptiveVerify.observe(%{top1_prob: 0.9}, :bad_outcome)

      assert m_after.weights == m.weights
      assert m_after.hessian == m.hessian
      assert m_after.observations == 0
      assert m_after.rejected_non_finite == 3
    end
  end

  describe "online logistic calibration convergence and regime shifts" do
    test "converges from cold-start zero weights within 20-50 steps for both :newton and :sgd" do
      train = sample_mixed_stream(60, 101)
      eval = sample_mixed_stream(300, 202)

      eval_brier_ece = fn model ->
        pairs = Enum.map(eval, fn {f, y, _} -> {AdaptiveVerify.predict_prob(model, f), y} end)
        AdaptiveVerify.calibration_metrics(pairs)
      end

      m_newton0 = AdaptiveVerify.new(optimizer: :newton, initial_weights: [0, 0, 0, 0, 0, 0])
      m_sgd0 = AdaptiveVerify.new(optimizer: :sgd, initial_weights: [0, 0, 0, 0, 0, 0])

      init_metrics = eval_brier_ece.(m_newton0)
      assert_in_delta init_metrics.brier_score, 0.25, 1.0e-6

      batch20 = Enum.take(train, 20) |> Enum.map(fn {f, y, _} -> {f, y} end)
      batch50 = Enum.take(train, 50) |> Enum.map(fn {f, y, _} -> {f, y} end)

      newton20 = eval_brier_ece.(AdaptiveVerify.observe(m_newton0, batch20))
      newton50 = eval_brier_ece.(AdaptiveVerify.observe(m_newton0, batch50))
      sgd50 = eval_brier_ece.(AdaptiveVerify.observe(m_sgd0, batch50))

      assert newton20.brier_score < 0.16
      assert newton50.brier_score < 0.145
      assert newton50.ece < 0.10
      assert sgd50.brier_score < 0.16

      assert newton20.brier_score <
               eval_brier_ece.(AdaptiveVerify.observe(m_sgd0, batch20)).brier_score
    end

    test "recalibrates online under sudden regime shift via forgetting factor" do
      high_feat = %{top1_prob: 0.9, logit_margin: 4.0, entropy: 0.2, position: 1, streak: 5}

      m_hi =
        Enum.reduce(1..30, AdaptiveVerify.new(decay: 0.92), fn _, m ->
          AdaptiveVerify.observe(m, high_feat, true)
        end)

      p_before = AdaptiveVerify.predict_prob(m_hi, high_feat)
      assert p_before > 0.85

      # Regime shifts: same confident draft features now consistently rejected.
      m_shifted =
        Enum.reduce(1..40, m_hi, fn _, m -> AdaptiveVerify.observe(m, high_feat, false) end)

      p_after = AdaptiveVerify.predict_prob(m_shifted, high_feat)
      assert p_after < 0.25
    end

    test "observe_verify_result applies unbiased truncated-geometric updates along a VerifyTree" do
      # Tree: 0 -> 1 -> 2 -> 3, plus sibling 0 -> 4
      tree = VerifyTree.new([10, 11, 12, 13, 14], [-1, 0, 1, 2, 0])

      feats = %{
        1 => %{top1_prob: 0.9, logit_margin: 3.0, entropy: 0.2, position: 1, streak: 1},
        2 => %{top1_prob: 0.7, logit_margin: 1.5, entropy: 0.5, position: 2, streak: 2},
        3 => %{top1_prob: 0.4, logit_margin: 0.5, entropy: 1.2, position: 3, streak: 3},
        4 => %{top1_prob: 0.3, logit_margin: 0.2, entropy: 1.5, position: 1, streak: 0}
      }

      # Accepted [0, 1]: node 1 accepted (+1), direct child 2 rejected (+1); node 3 unreached (skipped).
      m1 = AdaptiveVerify.observe_verify_result(AdaptiveVerify.new(), tree, feats, [0, 1])
      assert m1.observations == 2
      assert m1.accepted_observations == 1

      # Accepted [0, 1, 2, 3]: all 3 drafts accepted, leaf has no rejected children.
      m2 = AdaptiveVerify.observe_verify_result(AdaptiveVerify.new(), tree, feats, [0, 1, 2, 3])
      assert m2.observations == 3
      assert m2.accepted_observations == 3
    end
  end

  describe "running survival probabilities, tree pruning, and global budget allocation" do
    test "computes monotonic chain and tree survival probabilities and prefix-closed pruning" do
      m = AdaptiveVerify.new()

      chain_feats =
        for pos <- 1..6 do
          %{top1_prob: 0.85, logit_margin: 3.0, entropy: 0.3, position: pos, streak: 4}
        end

      surv = AdaptiveVerify.survival_probs(m, chain_feats)
      assert length(surv) == 6
      assert Enum.all?(Enum.zip(surv, tl(surv)), fn {a, b} -> a >= b and b > 0.0 end)

      # Branching tree with two high-prob siblings under root so sibling sum > 1.0 gets normalized.
      tree = VerifyTree.new([100, 101, 102, 103, 104], [-1, 0, 0, 1, 2])
      high = %{top1_prob: 0.95, logit_margin: 5.0, entropy: 0.1, position: 1, streak: 6}
      low = %{top1_prob: 0.10, logit_margin: 0.1, entropy: 3.0, position: 2, streak: 0}
      node_feats = [%{}, high, high, high, low]

      tree_surv = AdaptiveVerify.survival_probs(m, tree, node_feats)
      assert hd(tree_surv) == 1.0
      assert Enum.at(tree_surv, 1) + Enum.at(tree_surv, 2) <= 1.0 + 1.0e-9
      assert Enum.at(tree_surv, 3) <= Enum.at(tree_surv, 1)
      assert Enum.at(tree_surv, 4) < Enum.at(tree_surv, 3)

      {pruned, kept, kept_surv} = AdaptiveVerify.prune_tree(m, tree, node_feats, max_nodes: 4)
      assert pruned.size == 4
      assert hd(kept) == 0
      assert length(kept_surv) == 4
      # Low-confidence leaf (idx 4) is pruned first.
      refute 4 in kept
      assert VerifyTree.to_tree_mask_tensor(pruned).shape == {4}
    end

    test "globally allocates budget favoring high-acceptance code over low-acceptance prose" do
      train = sample_mixed_stream(50, 101) |> Enum.map(fn {f, y, _} -> {f, y} end)
      m = AdaptiveVerify.observe(AdaptiveVerify.new(optimizer: :newton), train)

      code_feats =
        for p <- 1..8,
            do: %{top1_prob: 0.92, logit_margin: 4.5, entropy: 0.2, position: p, streak: 6}

      prose_feats =
        for p <- 1..8,
            do: %{top1_prob: 0.15, logit_margin: 0.3, entropy: 2.8, position: p, streak: 0}

      reqs =
        for i <- 1..8 do
          %{id: i, features: if(i <= 4, do: code_feats, else: prose_feats)}
        end

      # Same budget B=32 (4 drafts/req average): adaptive puts nearly all slots on code requests.
      res_same = AdaptiveVerify.allocate(m, reqs, 32)
      assert res_same.total_draft_slots == 32
      assert res_same.total_slots == 40
      assert res_same.budget_remaining == 0

      code_slots =
        res_same.allocations |> Enum.take(4) |> Enum.map(& &1.draft_slots) |> Enum.sum()

      prose_slots =
        res_same.allocations |> Enum.drop(4) |> Enum.map(& &1.draft_slots) |> Enum.sum()

      assert code_slots >= 28
      assert prose_slots <= 4

      # With min_survival threshold, cuts ~50% verify draft slots by skipping prose drafts.
      res_trim = AdaptiveVerify.allocate(m, reqs, 64, min_survival: 0.25)
      assert res_trim.total_draft_slots <= 36
      assert res_trim.total_expected_accepted > 20.0

      # :total_slots mode reserves 1 mandatory root slot per request.
      res_total = AdaptiveVerify.allocate(m, reqs, 12, budget_mode: :total_slots)
      assert res_total.total_draft_slots == 4
      assert res_total.total_slots == 12
    end

    test "integrates with VerifyBudget roofline batch cutoff and SuffixDrafter weighted trees" do
      m = AdaptiveVerify.new()

      vb =
        VerifyBudget.new(
          t_decode_ms: 1.0,
          verify_costs_ms: %{1 => 1.0, 8 => 1.7},
          t_draft_ms: 0.02,
          max_draft_len: 7,
          disable_above_batch_size: 4
        )

      # Build real SuffixDrafter tree proposal and convert node stats into AdaptiveVerify features.
      corpus = [10, 11, 12, 13, 14, 15, 16, 17, 99, 10, 11, 12, 13]
      sd = SuffixDrafter.from_tokens(corpus, capacity: 64)
      prop = SuffixDrafter.propose(sd, draft_len: 4, max_nodes: 8)

      node_feats =
        Enum.map(0..(prop.tree.size - 1), fn idx ->
          %{
            top1_prob: Enum.at(prop.node_probs, idx),
            logit_margin: Enum.at(prop.node_margins, idx) * 4.0,
            entropy: Enum.at(prop.node_entropies, idx),
            position: Enum.at(prop.tree.depths, idx),
            streak: prop.matched_ngram
          }
        end)

      reqs_ok = [%{id: :r1, tree: prop.tree, node_features: node_feats}]
      res_ok = AdaptiveVerify.allocate(m, reqs_ok, 8, verify_budget: vb)
      refute res_ok.cutoff_disabled?
      assert res_ok.total_draft_slots > 0
      assert %VerifyTree{} = hd(res_ok.allocations).pruned_tree

      # Batch size 5 exceeds disable_above_batch_size (4) -> 0 drafts allocated.
      reqs_over = for i <- 1..5, do: %{id: i, tree: prop.tree, node_features: node_feats}
      res_over = AdaptiveVerify.allocate(m, reqs_over, 32, verify_budget: vb)
      assert res_over.cutoff_disabled?
      assert res_over.total_draft_slots == 0
      assert Enum.all?(res_over.allocations, &(&1.pruned_tree.size == 1))
    end
  end
end
