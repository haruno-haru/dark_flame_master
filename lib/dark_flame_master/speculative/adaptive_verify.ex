defmodule DarkFlameMaster.Speculative.AdaptiveVerify do
  @moduledoc """
  Online logistic acceptance calibrator and global verify-budget slot allocator.

  Requires zero trained confidence-head weights: fits a 6-feature online
  regularized logistic model `P(accept | x) = sigmoid(w^T x)` from observable
  draft features (`top1_prob`, `logit_margin`, `entropy`, `position`, `streak`,
  plus bias) and continuously recalibrates online from target verify outcomes
  (`observe/2,3`, `observe_verify_result/4`).

  Defaults to a bounded damped Online Newton step solved via exact 6x6 Cholesky
  factorization of the exponentially forgotten precision matrix
  `H_t = decay * H_{t-1} + (1 - decay) * l2 * I + s_t * x_t x_t^T` with fail-closed
  handling of non-finite (`:nan` / `:infinity` / `:neg_infinity`) inputs. Also
  supports `:sgd` mode. Computes running survival probabilities `prod_{j <= i} p_j`
  along chains or `%VerifyTree{}`s and globally allocates a verify budget `B`
  across `1` or `N` concurrent requests (`allocate/4`), integrating cleanly with
  `VerifyTree` and `VerifyBudget`.
  """

  alias DarkFlameMaster.Speculative.{VerifyBudget, VerifyTree}
  alias DarkFlameMaster.Speculative.AdaptiveVerify.Math

  @dim 6
  @min_curvature 0.02
  @default_weights {0.0, 2.0, 1.0, -1.0, -0.5, 0.5}

  @enforce_keys [
    :weights,
    :prior_weights,
    :hessian,
    :optimizer,
    :l2,
    :decay,
    :lr,
    :max_step,
    :max_weight,
    :observations,
    :accepted_observations,
    :rejected_non_finite
  ]
  defstruct @enforce_keys

  @type features :: %{
          optional(:top1_prob) => number() | atom(),
          optional(:logit_margin) => number() | atom(),
          optional(:entropy) => number() | atom(),
          optional(:position) => number() | atom(),
          optional(:streak) => number() | atom()
        }

  @type request_spec :: %{
          required(:id) => term(),
          optional(:features) => [features()],
          optional(:tree) => VerifyTree.t(),
          optional(:node_features) => [features()] | %{optional(non_neg_integer()) => features()},
          optional(:probs) => [float()],
          optional(:max_drafts) => non_neg_integer()
        }

  @type t :: %__MODULE__{
          weights: tuple(),
          prior_weights: tuple(),
          hessian: tuple(),
          optimizer: :newton | :sgd,
          l2: float(),
          decay: float(),
          lr: float(),
          max_step: float(),
          max_weight: float(),
          observations: non_neg_integer(),
          accepted_observations: non_neg_integer(),
          rejected_non_finite: non_neg_integer()
        }

  @doc """
  Creates a new `%AdaptiveVerify{}` online logistic calibrator.

  Options: `:optimizer` (`:newton` default or `:sgd`), `:l2` (default `0.25`),
  `:decay` in `(0.5, 1.0]` (default `0.985`), `:lr` (default `1.0` for `:newton`,
  `0.25` for `:sgd`), `:max_step` (default `1.0`), `:max_weight` (default `12.0`),
  `:initial_weights` (6-element list/tuple).
  """
  @spec new(keyword()) :: t()
  def new(opts \\ []) when is_list(opts) do
    opts =
      Keyword.validate!(opts,
        optimizer: :newton,
        l2: 0.25,
        decay: 0.985,
        lr: nil,
        max_step: 1.0,
        max_weight: 12.0,
        initial_weights: nil
      )

    opt = opts[:optimizer]
    unless opt in [:newton, :sgd], do: raise(ArgumentError, "invalid :optimizer #{inspect(opt)}")

    l2 = check_pos_float!(opts[:l2], ":l2")
    decay = check_float_range!(opts[:decay], 0.5, 1.0, false, true, ":decay")

    lr =
      check_float_range!(
        opts[:lr] || if(opt == :newton, do: 1.0, else: 0.25),
        0.0,
        2.0,
        false,
        true,
        ":lr"
      )

    max_step = check_pos_float!(opts[:max_step], ":max_step")
    max_weight = check_pos_float!(opts[:max_weight], ":max_weight")

    w =
      if opts[:initial_weights],
        do: normalize_weights!(opts[:initial_weights], max_weight),
        else: @default_weights

    %__MODULE__{
      weights: w,
      prior_weights: w,
      hessian: Math.diag_matrix(@dim, l2),
      optimizer: opt,
      l2: l2,
      decay: decay,
      lr: lr,
      max_step: max_step,
      max_weight: max_weight,
      observations: 0,
      accepted_observations: 0,
      rejected_non_finite: 0
    }
  end

  @doc """
  Extracts `%{top1_prob, logit_margin, entropy, position, streak}` from logits or
  probabilities (1D float tensor, dense list, sparse list, or map). Returns
  `{:error, :non_finite | :empty}` on invalid or non-finite values.
  """
  @spec extract_features(Nx.Tensor.t() | list() | map(), keyword()) ::
          {:ok, features()} | {:error, :non_finite | :empty}
  def extract_features(dist, opts \\ []) when is_list(opts) do
    opts = Keyword.validate!(opts, input: :logits, temperature: 1.0, position: 1, streak: 0)

    unless opts[:input] in [:logits, :probs],
      do: raise(ArgumentError, "invalid :input #{inspect(opts[:input])}")

    temp = check_pos_float!(opts[:temperature], ":temperature")
    pos = opts[:position]
    streak = opts[:streak]

    with true <- Math.finite?(pos) and pos >= 0,
         true <- Math.finite?(streak) and streak >= 0,
         {:ok, vals} <- Math.extract_raw_values(dist),
         {:ok, {p1, margin, ent}} <- Math.compute_dist_features(vals, opts[:input], temp) do
      {:ok,
       %{
         top1_prob: p1,
         logit_margin: margin,
         entropy: ent,
         position: pos * 1.0,
         streak: streak * 1.0
       }}
    else
      false -> {:error, :non_finite}
      {:error, reason} -> {:error, reason}
    end
  end

  @doc "Predicts calibrated acceptance probability in `[0.0, 1.0]` (`0.0` fail-closed on non-finite input)."
  @spec predict_prob(t(), features() | term()) :: float()
  def predict_prob(%__MODULE__{weights: w}, features) do
    case Math.encode_features(features) do
      {:ok, x} -> Math.sigmoid(Math.dot6(w, x))
      :error -> 0.0
    end
  end

  @doc "Updates the online calibrator with a batch of `{features, accepted?}` pairs or a single observation."
  @spec observe(t(), [{features(), boolean() | number()}]) :: t()
  def observe(%__MODULE__{} = model, batch) when is_list(batch) do
    Enum.reduce(batch, model, fn
      {f, outcome}, acc -> observe(acc, f, outcome)
      _, acc -> %{acc | rejected_non_finite: acc.rejected_non_finite + 1}
    end)
  end

  @spec observe(t(), features() | term(), boolean() | number() | term()) :: t()
  def observe(%__MODULE__{} = model, features, outcome) do
    with {:ok, x} <- Math.encode_features(features),
         {:ok, y} <- normalize_outcome(outcome) do
      apply_update(model, x, y)
    else
      :error -> %{model | rejected_non_finite: model.rejected_non_finite + 1}
    end
  end

  @doc """
  Records unbiased truncated-geometric verify outcomes from a `%VerifyTree{}` and
  its `accept_path` (`tl(accept_path)` accepted; direct children of `List.last(accept_path)`
  rejected; unreached descendants skipped).
  """
  @spec observe_verify_result(t(), VerifyTree.t(), [features()] | map(), [non_neg_integer()]) ::
          t()
  def observe_verify_result(
        %__MODULE__{} = model,
        %VerifyTree{} = tree,
        node_features,
        accept_path
      )
      when is_list(accept_path) and accept_path != [] do
    lookup = node_feature_lookup(node_features, tree.size)
    rejected = Map.get(tree.children, List.last(accept_path), [])

    m1 =
      Enum.reduce(tl(accept_path), model, fn idx, acc ->
        case lookup.(idx) do
          {:ok, f} -> observe(acc, f, true)
          :error -> acc
        end
      end)

    Enum.reduce(rejected, m1, fn idx, acc ->
      case lookup.(idx) do
        {:ok, f} -> observe(acc, f, false)
        :error -> acc
      end
    end)
  end

  @doc "Computes monotonic running survival probabilities `prod_{j <= i} p_j` for a chain or `%VerifyTree{}`."
  @spec survival_probs(t(), [features()]) :: [float()]
  def survival_probs(%__MODULE__{} = model, chain_features) when is_list(chain_features) do
    chain_features
    |> Enum.reduce({[], 1.0}, fn feat, {acc, run} ->
      s = run * predict_prob(model, feat)
      {[s | acc], s}
    end)
    |> elem(0)
    |> Enum.reverse()
  end

  @spec survival_probs(t(), VerifyTree.t(), [features()] | map()) :: [float()]
  def survival_probs(%__MODULE__{} = model, %VerifyTree{size: size} = tree, node_features) do
    lookup = node_feature_lookup(node_features, size)

    raw =
      for idx <- 0..(size - 1), into: %{} do
        if idx == 0 do
          {0, 1.0}
        else
          p =
            case lookup.(idx) do
              {:ok, f} -> predict_prob(model, f)
              :error -> 0.0
            end

          {idx, p}
        end
      end

    norm =
      Enum.reduce(tree.children, raw, fn {_par, kids}, acc ->
        if length(kids) > 1 do
          s = Enum.reduce(kids, 0.0, &(&2 + Map.fetch!(acc, &1)))

          if s > 1.0,
            do: Enum.reduce(kids, acc, &Map.update!(&2, &1, fn v -> v / s end)),
            else: acc
        else
          acc
        end
      end)

    surv =
      tree.parents
      |> Enum.with_index()
      |> Enum.reduce(%{0 => 1.0}, fn
        {-1, 0}, acc -> acc
        {par, idx}, acc -> Map.put(acc, idx, Map.fetch!(acc, par) * Map.fetch!(norm, idx))
      end)

    for idx <- 0..(size - 1), do: Map.fetch!(surv, idx)
  end

  @doc "Prunes a `%VerifyTree{}` to a prefix-closed subtree capped by `:max_nodes`/`:max_drafts` and `:min_survival`."
  @spec prune_tree(t(), VerifyTree.t(), [features()] | map(), keyword()) ::
          {VerifyTree.t(), [non_neg_integer()], [float()]}
  def prune_tree(%__MODULE__{} = model, %VerifyTree{size: size} = tree, node_features, opts \\ [])
      when is_list(opts) do
    opts = Keyword.validate!(opts, max_nodes: size, max_drafts: nil, min_survival: 0.0)
    max_nodes = check_int_range!(opts[:max_nodes], 1, VerifyTree.max_nodes(), ":max_nodes")

    max_drafts =
      if opts[:max_drafts] == nil,
        do: max_nodes - 1,
        else: check_int_range!(opts[:max_drafts], 0, VerifyTree.max_nodes() - 1, ":max_drafts")

    min_surv = check_float_range!(opts[:min_survival], 0.0, 1.0, true, true, ":min_survival")

    surv_t = survival_probs(model, tree, node_features) |> List.to_tuple()
    depth_t = List.to_tuple(tree.depths)

    selected =
      if max_drafts == 0 or size == 1 do
        []
      else
        1..(size - 1)
        |> Enum.filter(&(elem(surv_t, &1) >= min_surv and elem(surv_t, &1) > 0.0))
        |> Enum.sort_by(&{-elem(surv_t, &1), elem(depth_t, &1), &1})
        |> Enum.take(max_drafts)
        |> Enum.sort()
      end

    kept = [0 | selected]
    {rebuild_subtree(tree, kept), kept, Enum.map(kept, &elem(surv_t, &1))}
  end

  @doc """
  Globally allocates `global_budget` verify slots across `1..N` requests by
  maximizing total expected accepted tokens `sum_r sum_{i in S_r} survival_r(i)`.

  Options: `:budget_mode` (`:draft_slots` default or `:total_slots`),
  `:min_survival` (`0.0..1.0`), `:max_drafts_per_request` (`0..31`),
  `:verify_budget` (`%VerifyBudget{} | nil` for roofline batch cutoff & marginal cost floor).
  """
  @spec allocate(t(), [request_spec()], non_neg_integer(), keyword()) :: map()
  def allocate(%__MODULE__{} = model, requests, global_budget, opts \\ [])
      when is_list(requests) and is_integer(global_budget) and global_budget >= 0 and
             is_list(opts) do
    opts =
      Keyword.validate!(opts,
        budget_mode: :draft_slots,
        min_survival: 0.0,
        max_drafts_per_request: VerifyTree.max_nodes() - 1,
        verify_budget: nil
      )

    unless opts[:budget_mode] in [:draft_slots, :total_slots] do
      raise ArgumentError, "invalid :budget_mode #{inspect(opts[:budget_mode])}"
    end

    min_surv_opt = check_float_range!(opts[:min_survival], 0.0, 1.0, true, true, ":min_survival")

    max_per_req =
      check_int_range!(
        opts[:max_drafts_per_request],
        0,
        VerifyTree.max_nodes() - 1,
        ":max_drafts_per_request"
      )

    num_reqs = length(requests)
    {cutoff?, eff_min_surv} = resolve_budget_policy(opts[:verify_budget], num_reqs, min_surv_opt)

    avail =
      cond do
        cutoff? or num_reqs == 0 -> 0
        opts[:budget_mode] == :draft_slots -> global_budget
        true -> max(global_budget - num_reqs, 0)
      end

    prepared =
      requests
      |> Enum.with_index()
      |> Enum.map(fn {req, idx} -> prepare_request(model, req, idx, max_per_req) end)

    candidates =
      if avail == 0 do
        []
      else
        prepared
        |> Enum.flat_map(fn p ->
          Enum.filter(p.candidates, &(elem(&1, 2) >= eff_min_surv and elem(&1, 2) > 0.0))
        end)
        |> Enum.sort_by(fn {r, s, surv, d} -> {-surv, d, r, s} end)
      end

    {chosen_map, used} = select_global_slots(candidates, avail, prepared)

    {allocs_rev, total_exp} =
      Enum.reduce(prepared, {[], 0.0}, fn p, {acc, sum_e} ->
        chosen = chosen_map |> Map.get(p.req_idx, []) |> Enum.sort()
        exp = Enum.reduce(chosen, 0.0, &(&2 + elem(p.surv_tuple, &1)))
        pruned = if p.tree, do: rebuild_subtree(p.tree, [0 | chosen]), else: nil

        entry = %{
          id: p.id,
          draft_slots: length(chosen),
          total_slots: 1 + length(chosen),
          selected_indices: chosen,
          expected_accepted: exp,
          survivals: Enum.map(chosen, &elem(p.surv_tuple, &1)),
          pruned_tree: pruned
        }

        {[entry | acc], sum_e + exp}
      end)

    %{
      allocations: Enum.reverse(allocs_rev),
      total_draft_slots: used,
      total_slots: num_reqs + used,
      total_expected_accepted: total_exp,
      budget_remaining: max(avail - used, 0),
      cutoff_disabled?: cutoff?
    }
  end

  @doc "Computes Brier score and Expected Calibration Error (ECE) over `{pred_prob, accepted?}` pairs."
  @spec calibration_metrics([{float(), boolean() | number()}], keyword()) ::
          %{brier_score: float(), ece: float(), count: non_neg_integer()}
  def calibration_metrics(pairs, opts \\ []) when is_list(pairs) and is_list(opts) do
    opts = Keyword.validate!(opts, bins: 10)
    num_bins = check_int_range!(opts[:bins], 2, 50, ":bins")

    case pairs do
      [] ->
        %{brier_score: 0.0, ece: 0.0, count: 0}

      _ ->
        {brier, bins, n} =
          Enum.reduce(pairs, {0.0, %{}, 0}, fn {raw_p, out}, {bs, bm, cnt} ->
            p = Math.clamp(raw_p * 1.0, 0.0, 1.0)
            {:ok, y} = normalize_outcome(out)
            b = min(trunc(p * num_bins), num_bins - 1)
            bm2 = Map.update(bm, b, {1, p, y}, fn {c, ps, ys} -> {c + 1, ps + p, ys + y} end)
            {bs + (p - y) * (p - y), bm2, cnt + 1}
          end)

        ece = Enum.reduce(bins, 0.0, fn {_b, {_c, ps, ys}}, acc -> acc + abs(ps - ys) / n end)
        %{brier_score: brier / n, ece: ece, count: n}
    end
  end

  ## Online optimizer steps

  defp apply_update(%__MODULE__{optimizer: :sgd} = m, x, y) do
    err = Math.sigmoid(Math.dot6(m.weights, x)) - y
    pull = (1.0 - m.decay) * m.l2

    step =
      for i <- 0..(@dim - 1) do
        m.lr * (err * elem(x, i) + pull * (elem(m.weights, i) - elem(m.prior_weights, i)))
      end
      |> List.to_tuple()
      |> Math.cap_l2_norm(m.max_step)

    %{
      m
      | weights: Math.step_weights(m.weights, step, m.max_weight),
        observations: m.observations + 1,
        accepted_observations: m.accepted_observations + if(y >= 0.5, do: 1, else: 0)
    }
  end

  defp apply_update(%__MODULE__{optimizer: :newton} = m, x, y) do
    p = Math.sigmoid(Math.dot6(m.weights, x))
    err = p - y
    s = max(p * (1.0 - p), @min_curvature)
    pull = (1.0 - m.decay) * m.l2

    grad =
      for i <- 0..(@dim - 1) do
        err * elem(x, i) + pull * (elem(m.weights, i) - elem(m.prior_weights, i))
      end
      |> List.to_tuple()

    next_h = Math.update_hessian(m.hessian, x, s, m.decay, m.l2)

    case Math.cholesky_solve6(next_h, grad) do
      {:ok, raw} ->
        step = raw |> Math.scale6(m.lr) |> Math.cap_l2_norm(m.max_step)

        %{
          m
          | weights: Math.step_weights(m.weights, step, m.max_weight),
            hessian: next_h,
            observations: m.observations + 1,
            accepted_observations: m.accepted_observations + if(y >= 0.5, do: 1, else: 0)
        }

      :error ->
        %{m | rejected_non_finite: m.rejected_non_finite + 1}
    end
  end

  ## Allocation & tree helpers

  defp resolve_budget_policy(nil, _n, min_opt), do: {false, min_opt}

  defp resolve_budget_policy(%VerifyBudget{} = vb, n, min_opt) do
    cutoff? = n > 0 and VerifyBudget.batch_cutoff_exceeded?(vb, n)

    marginal =
      if vb.t_decode_ms > 0.0 do
        m_ref = min(max(vb.max_draft_len, 2), VerifyTree.max_nodes())
        dv = max(VerifyBudget.t_verify_ms(vb, m_ref) - vb.t_decode_ms, 0.0) / max(m_ref - 1, 1)
        Math.clamp((dv + vb.t_draft_ms) / vb.t_decode_ms * vb.min_gain, 0.0, 1.0)
      else
        0.0
      end

    {cutoff?, max(min_opt, marginal)}
  end

  defp resolve_budget_policy(other, _n, _min_opt),
    do:
      raise(ArgumentError, ":verify_budget must be nil or %VerifyBudget{}, got #{inspect(other)}")

  defp prepare_request(model, %{id: id, tree: %VerifyTree{} = tree} = req, r_idx, gcap) do
    cap = min(Map.get(req, :max_drafts, gcap), min(gcap, tree.size - 1))
    surv_t = survival_probs(model, tree, Map.get(req, :node_features, [])) |> List.to_tuple()
    depth_t = List.to_tuple(tree.depths)

    cands =
      if tree.size <= 1 or cap == 0,
        do: [],
        else: for(i <- 1..(tree.size - 1), do: {r_idx, i, elem(surv_t, i), elem(depth_t, i)})

    %{id: id, req_idx: r_idx, cap: cap, tree: tree, surv_tuple: surv_t, candidates: cands}
  end

  defp prepare_request(model, %{id: id, features: feats} = req, r_idx, gcap)
       when is_list(feats) do
    cap = min(Map.get(req, :max_drafts, gcap), min(gcap, length(feats)))
    surv_t = survival_probs(model, feats) |> List.to_tuple()

    cands =
      if cap == 0, do: [], else: for(i <- 0..(cap - 1), do: {r_idx, i, elem(surv_t, i), i + 1})

    %{id: id, req_idx: r_idx, cap: cap, tree: nil, surv_tuple: surv_t, candidates: cands}
  end

  defp prepare_request(_model, %{id: id, probs: probs} = req, r_idx, gcap) when is_list(probs) do
    cap = min(Map.get(req, :max_drafts, gcap), min(gcap, length(probs)))

    surv_t =
      probs
      |> Enum.reduce({[], 1.0}, fn p, {acc, run} ->
        s = run * if(Math.finite?(p), do: Math.clamp(p * 1.0, 0.0, 1.0), else: 0.0)
        {[s | acc], s}
      end)
      |> elem(0)
      |> Enum.reverse()
      |> List.to_tuple()

    cands =
      if cap == 0, do: [], else: for(i <- 0..(cap - 1), do: {r_idx, i, elem(surv_t, i), i + 1})

    %{id: id, req_idx: r_idx, cap: cap, tree: nil, surv_tuple: surv_t, candidates: cands}
  end

  defp prepare_request(_model, other, _r_idx, _gcap),
    do: raise(ArgumentError, "invalid request spec: #{inspect(other)}")

  defp select_global_slots(candidates, avail, prepared) do
    caps = Map.new(prepared, &{&1.req_idx, &1.cap})
    trees = Map.new(prepared, &{&1.req_idx, &1.tree})

    {chosen, _counts, used} =
      Enum.reduce_while(candidates, {%{}, %{}, 0}, fn {r, s, _surv, _d}, {ch, cnts, u} ->
        cond do
          u >= avail ->
            {:halt, {ch, cnts, u}}

          Map.get(cnts, r, 0) >= Map.fetch!(caps, r) ->
            {:cont, {ch, cnts, u}}

          not parent_selected?(Map.fetch!(trees, r), ch, r, s) ->
            {:cont, {ch, cnts, u}}

          true ->
            {:cont, {Map.update(ch, r, [s], &[s | &1]), Map.update(cnts, r, 1, &(&1 + 1)), u + 1}}
        end
      end)

    {chosen, used}
  end

  defp parent_selected?(nil, _ch, _r, 0), do: true
  defp parent_selected?(nil, ch, r, s), do: (s - 1) in Map.get(ch, r, [])

  defp parent_selected?(%VerifyTree{parents: ps}, ch, r, s) do
    par = Enum.at(ps, s)
    par == 0 or par in Map.get(ch, r, [])
  end

  defp rebuild_subtree(%VerifyTree{tokens: toks, parents: pars}, kept) do
    tt = List.to_tuple(toks)
    pt = List.to_tuple(pars)
    remap = kept |> Enum.with_index() |> Map.new()
    new_toks = Enum.map(kept, &elem(tt, &1))

    new_pars =
      Enum.map(kept, fn i ->
        p = elem(pt, i)
        if p == -1, do: -1, else: Map.fetch!(remap, p)
      end)

    VerifyTree.new(new_toks, new_pars)
  end

  defp node_feature_lookup(feats, _size) when is_map(feats), do: &Map.fetch(feats, &1)

  defp node_feature_lookup(feats, size) when is_list(feats) do
    t = List.to_tuple(feats)
    len = tuple_size(t)

    cond do
      len == size ->
        fn i -> if i >= 0 and i < len, do: {:ok, elem(t, i)}, else: :error end

      len == size - 1 ->
        fn i -> if i >= 1 and i - 1 < len, do: {:ok, elem(t, i - 1)}, else: :error end

      true ->
        fn i -> if i >= 0 and i < len, do: {:ok, elem(t, i)}, else: :error end
    end
  end

  defp normalize_outcome(true), do: {:ok, 1.0}
  defp normalize_outcome(false), do: {:ok, 0.0}
  defp normalize_outcome(1), do: {:ok, 1.0}
  defp normalize_outcome(0), do: {:ok, 0.0}
  defp normalize_outcome(v) when is_float(v) and v == 1.0, do: {:ok, 1.0}
  defp normalize_outcome(v) when is_float(v) and v == 0.0, do: {:ok, 0.0}
  defp normalize_outcome(_), do: :error

  defp normalize_weights!(vals, max_w) when is_tuple(vals),
    do: vals |> Tuple.to_list() |> normalize_weights!(max_w)

  defp normalize_weights!(vals, max_w) when is_list(vals) and length(vals) == @dim do
    vals
    |> Enum.map(fn v ->
      unless Math.finite?(v),
        do: raise(ArgumentError, ":initial_weights entries must be finite, got #{inspect(v)}")

      Math.clamp(v * 1.0, -max_w, max_w)
    end)
    |> List.to_tuple()
  end

  defp normalize_weights!(other, _max_w),
    do:
      raise(
        ArgumentError,
        ":initial_weights must be a 6-element list/tuple, got #{inspect(other)}"
      )

  defp check_pos_float!(v, label) do
    unless Math.finite?(v) and v > 0.0,
      do: raise(ArgumentError, "AdaptiveVerify #{label} must be > 0, got #{inspect(v)}")

    v * 1.0
  end

  defp check_float_range!(v, lo, hi, inc_lo, inc_hi, label) do
    ok_lo = Math.finite?(v) and if(inc_lo, do: v >= lo, else: v > lo)
    ok_hi = Math.finite?(v) and if(inc_hi, do: v <= hi, else: v < hi)

    unless ok_lo and ok_hi,
      do: raise(ArgumentError, "AdaptiveVerify #{label} out of range, got #{inspect(v)}")

    v * 1.0
  end

  defp check_int_range!(v, lo, hi, label) do
    unless is_integer(v) and v >= lo and v <= hi do
      raise ArgumentError, "AdaptiveVerify #{label} must be in #{lo}..#{hi}, got #{inspect(v)}"
    end

    v
  end
end
