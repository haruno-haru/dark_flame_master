defmodule DarkFlameMaster.Speculative.DraftAhead do
  @moduledoc """
  Three-part pipelined speculative decoding engine connecting
  `DarkFlameMaster.Speculative.NeuralDrafter` to `VerifyTree`, `VerifyBudget`,
  `Shortlist`, and zero-copy target verification/commit primitives.

  Each speculative cycle executes three coordinated parts:

    1. **Target Verify**: launches batched tree verification of the active
       `%VerifyTree{}` (`M <= 32`) on the target model. Targets exposing split
       `launch_verify/2` + `await_verify/1` hooks execute GPU verification
       asynchronously while the host immediately proceeds to Part 2.
    2. **Speculative Draft-Ahead Overlap**: while target verification executes,
       pre-generates candidate next-step draft trees keyed by predicted
       `{accept_path, bonus_token}` leaf continuations on forked drafter state.
    3. **Lossless Accept, Dual Commit & Closed-Loop `VerifyBudget`**: runs
       lossless greedy (`Speculative.verify_greedy/2`) or stochastic
       (`Speculative.verify_stochastic/5`, scattering shortlisted draft
       probabilities via `Shortlist.scatter_probs/2`) acceptance, commits the
       accepted path on both target and drafter, updates `VerifyBudget` (dropping
       cleanly to `T = 1` with lazy drafter sync when below break-even), and
       consumes the pre-drafted continuation on cache hit or discards it on miss.
  """

  alias DarkFlameMaster.Speculative
  alias DarkFlameMaster.Speculative.{NeuralDrafter, Shortlist, VerifyBudget, VerifyTree}

  @enforce_keys [
    :drafter_mod,
    :drafter_state,
    :budget,
    :mode,
    :stochastic_opts,
    :rng_state,
    :max_nodes,
    :draft_opts,
    :draft_ahead?,
    :draft_ahead_branches,
    :overlap,
    :record_timing?,
    :cached_draft,
    :pending_sync_tokens,
    :stats
  ]
  defstruct [
    :drafter_mod,
    :drafter_state,
    :budget,
    :mode,
    :stochastic_opts,
    :rng_state,
    :max_nodes,
    :draft_opts,
    :draft_ahead?,
    :draft_ahead_branches,
    :overlap,
    :record_timing?,
    :cached_draft,
    :pending_sync_tokens,
    :stats
  ]

  @type target_callbacks :: %{
          optional(:verify) => (term(), VerifyTree.t() -> {term(), term()}),
          optional(:launch_verify) => (term(), VerifyTree.t() -> {term(), term()}),
          optional(:await_verify) => (term() -> term()),
          optional(:cancel_verify) => (term() -> term()),
          required(:commit_path) => (term(), [non_neg_integer()], [non_neg_integer()] -> term()),
          optional(:decode_one) => (term(), non_neg_integer() -> {term(), term()})
        }

  @type stats :: %{
          steps: non_neg_integer(),
          spec_steps: non_neg_integer(),
          fallback_steps: non_neg_integer(),
          total_emitted: non_neg_integer(),
          spec_emitted: non_neg_integer(),
          accepted_drafts: non_neg_integer(),
          proposed_depth: non_neg_integer(),
          draft_ahead_attempts: non_neg_integer(),
          draft_ahead_hits: non_neg_integer(),
          draft_ahead_misses: non_neg_integer(),
          budget_disabled_steps: non_neg_integer(),
          budget_probe_steps: non_neg_integer(),
          verify_ms_total: float(),
          target_launch_ms_total: float(),
          target_await_ms_total: float(),
          draft_ms_total: float(),
          draft_ahead_ms_total: float(),
          drafter_commit_ms_total: float(),
          commit_ms_total: float(),
          wall_ms_total: float(),
          alloc_delta_total: integer(),
          target_alloc_delta_total: integer(),
          drafter_alloc_delta_total: integer()
        }

  @type t :: %__MODULE__{
          drafter_mod: module(),
          drafter_state: term(),
          budget: VerifyBudget.t(),
          mode: :greedy | :stochastic,
          stochastic_opts: keyword(),
          rng_state: term(),
          max_nodes: pos_integer(),
          draft_opts: keyword(),
          draft_ahead?: boolean(),
          draft_ahead_branches: pos_integer(),
          overlap: :auto | :inline | :task,
          record_timing?: boolean(),
          cached_draft:
            %{
              root_token: non_neg_integer(),
              draft: NeuralDrafter.draft_result(),
              drafter_state: term(),
              draft_ms: float()
            }
            | nil,
          pending_sync_tokens: [non_neg_integer()],
          stats: stats()
        }

  @doc """
  Creates a new `%DraftAhead{}` speculative decoding session.

  ## Arguments

    * `drafter` - `{drafter_mod, drafter_state}` implementing `NeuralDrafter`

  ## Options

    * `:budget` - `%VerifyBudget{}` governor (default `VerifyBudget.new()`)
    * `:mode` - `:greedy` (default) or `:stochastic`
    * `:rng_state` - RNG state / seed / `Nx.Random.key` (required when `mode: :stochastic`)
    * `:stochastic_opts` - options forwarded to `Speculative.verify_stochastic/5` (default `[]`)
    * `:max_nodes` - maximum verification tree node count in `2..32` (default `16`)
    * `:draft_opts` - keyword options forwarded to `drafter_mod.draft/3` (default `[]`)
    * `:draft_ahead?` - enable Part 2 speculative draft-ahead overlap (default `true`)
    * `:draft_ahead_branches` - predicted continuations pre-drafted per step (`1..4`, default `1`)
    * `:overlap` - `:auto` (default), `:inline`, or `:task`
    * `:record_timing?` - update `VerifyBudget` latency curves from live measurements
      (default `true`; set `false` to hold a pre-calibrated roofline curve fixed)
  """
  @spec new({module(), term()}, keyword()) :: t()
  def new({drafter_mod, drafter_state}, opts \\ [])
      when is_atom(drafter_mod) and is_list(opts) do
    opts =
      Keyword.validate!(opts,
        budget: nil,
        mode: :greedy,
        rng_state: nil,
        stochastic_opts: [],
        max_nodes: 16,
        draft_opts: [],
        draft_ahead?: true,
        draft_ahead_branches: 1,
        overlap: :auto,
        record_timing?: true
      )

    mode = opts[:mode]

    unless mode in [:greedy, :stochastic] do
      raise ArgumentError,
            "DraftAhead.new/2 :mode must be :greedy or :stochastic, got #{inspect(mode)}"
    end

    if mode == :stochastic and opts[:rng_state] == nil do
      raise ArgumentError,
            "DraftAhead.new/2 requires :rng_state when mode: :stochastic"
    end

    max_nodes = opts[:max_nodes]

    unless is_integer(max_nodes) and max_nodes >= 2 and max_nodes <= VerifyTree.max_nodes() do
      raise ArgumentError,
            "DraftAhead.new/2 :max_nodes must be an integer in 2..#{VerifyTree.max_nodes()}, got #{inspect(max_nodes)}"
    end

    branches = opts[:draft_ahead_branches]

    unless is_integer(branches) and branches >= 1 and branches <= 4 do
      raise ArgumentError,
            "DraftAhead.new/2 :draft_ahead_branches must be in 1..4, got #{inspect(branches)}"
    end

    overlap = opts[:overlap]

    unless overlap in [:auto, :inline, :task] do
      raise ArgumentError,
            "DraftAhead.new/2 :overlap must be :auto, :inline, or :task, got #{inspect(overlap)}"
    end

    budget =
      case opts[:budget] do
        nil ->
          VerifyBudget.new(max_draft_len: max_nodes - 1)

        %VerifyBudget{} = b ->
          b

        other ->
          raise ArgumentError,
                "DraftAhead.new/2 :budget must be %VerifyBudget{}, got #{inspect(other)}"
      end

    %__MODULE__{
      drafter_mod: drafter_mod,
      drafter_state: drafter_state,
      budget: budget,
      mode: mode,
      stochastic_opts: opts[:stochastic_opts],
      rng_state: normalize_initial_rng(opts[:rng_state]),
      max_nodes: max_nodes,
      draft_opts: opts[:draft_opts],
      draft_ahead?: opts[:draft_ahead?] == true,
      draft_ahead_branches: branches,
      overlap: overlap,
      record_timing?: opts[:record_timing?] != false,
      cached_draft: nil,
      pending_sync_tokens: [],
      stats: initial_stats()
    }
  end

  @doc """
  Executes one 3-part speculative decoding cycle (or a plain `T = 1` fallback
  cycle when `VerifyBudget` disables speculation or only 1 token remains).

  Returns `{step_result, next_session, next_target_state}`.

  ## Options

    * `:remaining` - remaining tokens requested (`pos_integer() | :infinity`, default `:infinity`)
    * `:batch_size` - active batch size override for `VerifyBudget` (default `session.budget.batch_size`)
  """
  @spec step(t(), target_callbacks(), term(), non_neg_integer(), keyword()) ::
          {map(), t(), term()}
  def step(%__MODULE__{} = session, target, target_state, root_token, opts \\ [])
      when is_map(target) and is_integer(root_token) and root_token >= 0 and is_list(opts) do
    opts = Keyword.validate!(opts, remaining: :infinity, batch_size: session.budget.batch_size)
    remaining = opts[:remaining]
    batch_size = opts[:batch_size]
    validate_target_callbacks!(target)

    t_wall_0 = System.monotonic_time(:microsecond)

    {planned_k, budget_planned} =
      VerifyBudget.next_draft_len(session.budget, batch_size: batch_size)

    eff_k =
      case remaining do
        :infinity -> planned_k
        n when is_integer(n) and n >= 1 -> min(planned_k, max(n - 1, 0))
      end

    stats_planned =
      session.stats
      |> maybe_inc(:budget_disabled_steps, budget_planned.state == :disabled)
      |> maybe_inc(:budget_probe_steps, budget_planned.state == :probing)

    session_planned = %{session | budget: budget_planned, stats: stats_planned}

    if eff_k == 0 do
      run_fallback_step(session_planned, target, target_state, root_token, t_wall_0)
    else
      run_speculative_cycle(
        session_planned,
        target,
        target_state,
        root_token,
        eff_k,
        remaining,
        batch_size,
        t_wall_0
      )
    end
  end

  @doc """
  Generates `num_tokens` new tokens starting from `root_token` (the latest already
  emitted token not yet committed into target/drafter state).

  Returns `{%{tokens: [non_neg_integer()], stats: stats()}, final_session, final_target_state}`.
  """
  @spec generate(t(), target_callbacks(), term(), non_neg_integer(), non_neg_integer(), keyword()) ::
          {%{tokens: [non_neg_integer()], stats: stats()}, t(), term()}
  def generate(session, target, target_state, root_token, num_tokens, opts \\ [])

  def generate(%__MODULE__{} = session, _target, target_state, _root_token, 0, _opts) do
    {%{tokens: [], stats: session.stats}, session, target_state}
  end

  def generate(%__MODULE__{} = session, target, target_state, root_token, num_tokens, opts)
      when is_integer(num_tokens) and num_tokens > 0 and is_list(opts) do
    batch_size = Keyword.get(opts, :batch_size, session.budget.batch_size)
    do_generate(session, target, target_state, root_token, num_tokens, batch_size, [])
  end

  ## Generation loop

  defp do_generate(session, _target, target_state, _root, remaining, _bs, rev_tokens)
       when remaining <= 0 do
    {%{tokens: Enum.reverse(rev_tokens), stats: session.stats}, session, target_state}
  end

  defp do_generate(session, target, target_state, root_token, remaining, batch_size, rev_tokens) do
    {step_res, next_session, next_target_state} =
      step(session, target, target_state, root_token,
        remaining: remaining,
        batch_size: batch_size
      )

    emitted = Enum.take(step_res.committed_tokens, remaining)
    n_emitted = length(emitted)

    do_generate(
      next_session,
      target,
      next_target_state,
      step_res.bonus_token,
      remaining - n_emitted,
      batch_size,
      Enum.reverse(emitted) ++ rev_tokens
    )
  end

  ## T=1 fallback path (zero drafter overhead via lazy token buffering)

  defp run_fallback_step(session, target, target_state, root_token, t_wall_0) do
    t_v0 = System.monotonic_time(:microsecond)

    {raw_out, target_next} =
      case Map.fetch(target, :decode_one) do
        {:ok, decode_fn} ->
          decode_fn.(target_state, root_token)

        :error ->
          single_tree = VerifyTree.from_chain(root_token, [])
          {v_out, t_ver} = invoke_verify_sync(target, target_state, single_tree)
          t_com = target.commit_path.(t_ver, [0], [root_token])
          {extract_single_from_verify(v_out, session.mode), t_com}
      end

    decode_ms = max((System.monotonic_time(:microsecond) - t_v0) / 1000.0, 1.0e-6)
    {next_tok, rng_next, alloc_delta} = resolve_decode_one_output(raw_out, session)

    budget_next =
      if session.record_timing?,
        do: VerifyBudget.record_timing(session.budget, 1, decode_ms),
        else: session.budget

    wall_ms = (System.monotonic_time(:microsecond) - t_wall_0) / 1000.0

    next_stats = %{
      session.stats
      | steps: session.stats.steps + 1,
        fallback_steps: session.stats.fallback_steps + 1,
        total_emitted: session.stats.total_emitted + 1,
        verify_ms_total: session.stats.verify_ms_total + decode_ms,
        wall_ms_total: session.stats.wall_ms_total + wall_ms,
        alloc_delta_total: session.stats.alloc_delta_total + alloc_delta,
        target_alloc_delta_total: session.stats.target_alloc_delta_total + alloc_delta
    }

    next_session = %{
      session
      | budget: budget_next,
        rng_state: rng_next,
        cached_draft: nil,
        pending_sync_tokens: [root_token | session.pending_sync_tokens],
        stats: next_stats
    }

    step_res = %{
      mode: :fallback,
      accept_path: [0],
      committed_tokens: [next_tok],
      bonus_token: next_tok,
      accepted_drafts: 0,
      total_emitted: 1,
      tree_size: 1,
      draft_ahead_hit: false,
      alloc_delta: alloc_delta,
      target_alloc_delta: alloc_delta,
      drafter_alloc_delta: 0
    }

    {step_res, next_session, target_next}
  end

  ## 3-Part Speculative Cycle

  defp run_speculative_cycle(
         session,
         target,
         target_state,
         root_token,
         eff_k,
         remaining,
         batch_size,
         t_wall_0
       ) do
    # Flush any tokens skipped while VerifyBudget was disabled.
    t_sync0 = System.monotonic_time(:microsecond)

    {:ok, synced_drafter} =
      case session.pending_sync_tokens do
        [] ->
          {:ok, session.drafter_state}

        rev_pending ->
          NeuralDrafter.advance(
            session.drafter_mod,
            session.drafter_state,
            Enum.reverse(rev_pending)
          )
      end

    sync_ms =
      if session.pending_sync_tokens == [],
        do: 0.0,
        else: (System.monotonic_time(:microsecond) - t_sync0) / 1000.0

    sync_alloc =
      if session.pending_sync_tokens == [],
        do: 0,
        else: NeuralDrafter.last_alloc_delta(synced_drafter)

    step_max_nodes = min(session.max_nodes, eff_k + 1)

    {draft, drafter_after_draft, draft_stall_ms, draft_alloc, cache_hit_used?} =
      obtain_active_draft(
        session,
        synced_drafter,
        root_token,
        step_max_nodes,
        eff_k
      )

    tree = draft.tree

    if tree.size < 2 do
      # Drafter produced no candidate continuations; avoid paying speculative verify cost.
      stats_with_draft = %{
        session.stats
        | draft_ms_total: session.stats.draft_ms_total + draft_stall_ms,
          drafter_commit_ms_total: session.stats.drafter_commit_ms_total + sync_ms,
          drafter_alloc_delta_total:
            session.stats.drafter_alloc_delta_total + sync_alloc + draft_alloc
      }

      run_fallback_step(
        %{
          session
          | drafter_state: synced_drafter,
            pending_sync_tokens: [],
            cached_draft: nil,
            stats: stats_with_draft
        },
        target,
        target_state,
        root_token,
        t_wall_0
      )
    else
      # Determine whether Part 2 should speculatively pre-draft next-step continuations.
      should_ahead? =
        session.draft_ahead? and
          draft.continuations != [] and
          (remaining == :infinity or remaining > 2)

      ahead_candidates =
        if should_ahead?,
          do: Enum.take(draft.continuations, session.draft_ahead_branches),
          else: []

      # Part 1 (Target Verify) overlapped with Part 2 (Speculative Draft-Ahead).
      {verify_raw, target_after_verify, verify_ms, target_launch_ms, target_await_ms, ahead_cache,
       ahead_ms, ahead_alloc} =
        execute_verify_and_draft_ahead(
          session,
          target,
          target_state,
          tree,
          drafter_after_draft,
          ahead_candidates,
          eff_k
        )

      # Part 3 (Lossless Accept + Dual Commit + VerifyBudget + Draft-Ahead Hit/Miss).
      {accept_res, rng_next, verify_alloc_delta} =
        try do
          run_lossless_verify(session, tree, draft, verify_raw)
        catch
          kind, reason ->
            stack = __STACKTRACE__
            release_ahead_cache(session.drafter_mod, ahead_cache)
            :erlang.raise(kind, reason, stack)
        end

      accept_path = accept_res.accept_path
      accepted_tokens = VerifyTree.path_tokens(tree, accept_path)
      bonus_token = accept_res.bonus_token

      t_c0 = System.monotonic_time(:microsecond)

      {target_next, commit_alloc_delta} =
        try do
          invoke_commit_path(target, target_after_verify, accept_path, accepted_tokens)
        catch
          kind, reason ->
            stack = __STACKTRACE__
            release_ahead_cache(session.drafter_mod, ahead_cache)
            :erlang.raise(kind, reason, stack)
        end

      commit_ms = (System.monotonic_time(:microsecond) - t_c0) / 1000.0
      total_target_alloc_delta = verify_alloc_delta + commit_alloc_delta

      # Update closed-loop VerifyBudget with exact acceptance and optional measured latency.
      proposed_depth = max(tree.max_depth, 1)
      per_draft_ms = draft_stall_ms / max(tree.size - 1, 1)

      b1 =
        VerifyBudget.record_acceptance(session.budget, accept_res.accepted_drafts, proposed_depth)

      b2 =
        if session.record_timing? do
          VerifyBudget.record_timing(b1, tree.size, max(verify_ms + commit_ms, 1.0e-6),
            draft_ms: per_draft_ms
          )
        else
          b1
        end

      budget_next = VerifyBudget.observe(b2, 0, 0, batch_size: batch_size)

      # Check Part 2 draft-ahead buffer for {accept_path, bonus_token}.
      {next_drafter_state, next_cached_draft, ahead_hit?, ahead_attempted?, drafter_commit_ms,
       drafter_commit_alloc} =
        resolve_draft_ahead_outcome(
          session,
          drafter_after_draft,
          accept_path,
          accepted_tokens,
          bonus_token,
          ahead_cache
        )

      total_drafter_alloc_delta = sync_alloc + draft_alloc + ahead_alloc + drafter_commit_alloc
      wall_ms = (System.monotonic_time(:microsecond) - t_wall_0) / 1000.0

      emitted_count =
        case remaining do
          :infinity -> accept_res.total_emitted
          n -> min(accept_res.total_emitted, n)
        end

      next_stats = %{
        session.stats
        | steps: session.stats.steps + 1,
          spec_steps: session.stats.spec_steps + 1,
          total_emitted: session.stats.total_emitted + emitted_count,
          spec_emitted: session.stats.spec_emitted + emitted_count,
          accepted_drafts:
            session.stats.accepted_drafts +
              min(accept_res.accepted_drafts, max(emitted_count - 1, 0)),
          proposed_depth: session.stats.proposed_depth + tree.max_depth,
          draft_ahead_attempts:
            session.stats.draft_ahead_attempts + if(ahead_attempted?, do: 1, else: 0),
          draft_ahead_hits: session.stats.draft_ahead_hits + if(ahead_hit?, do: 1, else: 0),
          draft_ahead_misses:
            session.stats.draft_ahead_misses +
              if(ahead_attempted? and not ahead_hit?, do: 1, else: 0),
          verify_ms_total: session.stats.verify_ms_total + verify_ms,
          target_launch_ms_total: session.stats.target_launch_ms_total + target_launch_ms,
          target_await_ms_total: session.stats.target_await_ms_total + target_await_ms,
          draft_ms_total: session.stats.draft_ms_total + draft_stall_ms,
          draft_ahead_ms_total: session.stats.draft_ahead_ms_total + ahead_ms,
          drafter_commit_ms_total:
            session.stats.drafter_commit_ms_total + sync_ms + drafter_commit_ms,
          commit_ms_total: session.stats.commit_ms_total + commit_ms,
          wall_ms_total: session.stats.wall_ms_total + wall_ms,
          alloc_delta_total: session.stats.alloc_delta_total + total_target_alloc_delta,
          target_alloc_delta_total:
            session.stats.target_alloc_delta_total + total_target_alloc_delta,
          drafter_alloc_delta_total:
            session.stats.drafter_alloc_delta_total + total_drafter_alloc_delta
      }

      next_session = %{
        session
        | drafter_state: next_drafter_state,
          budget: budget_next,
          rng_state: rng_next,
          cached_draft: next_cached_draft,
          pending_sync_tokens: [],
          stats: next_stats
      }

      step_res = %{
        mode: :speculative,
        accept_path: accept_path,
        committed_tokens: accept_res.committed_tokens,
        bonus_token: bonus_token,
        accepted_drafts: accept_res.accepted_drafts,
        total_emitted: accept_res.total_emitted,
        tree_size: tree.size,
        used_cached_draft: cache_hit_used?,
        draft_ahead_hit: ahead_hit?,
        alloc_delta: total_target_alloc_delta,
        target_alloc_delta: total_target_alloc_delta,
        drafter_alloc_delta: total_drafter_alloc_delta
      }

      {step_res, next_session, target_next}
    end
  end

  defp obtain_active_draft(session, synced_drafter, root_token, step_max_nodes, eff_k) do
    case session.cached_draft do
      %{root_token: ^root_token, draft: draft, drafter_state: cached_state}
      when session.pending_sync_tokens == [] ->
        tree = draft.tree
        probs_ok? = session.mode == :greedy or draft.draft_probs != nil

        if probs_ok? and tree.size <= step_max_nodes and tree.max_depth <= eff_k do
          {draft, cached_state, 0.0, 0, true}
        else
          NeuralDrafter.release(session.drafter_mod, cached_state)
          run_fresh_draft(session, synced_drafter, root_token, step_max_nodes, eff_k)
        end

      %{drafter_state: cached_state} ->
        NeuralDrafter.release(session.drafter_mod, cached_state)
        run_fresh_draft(session, synced_drafter, root_token, step_max_nodes, eff_k)

      nil ->
        run_fresh_draft(session, synced_drafter, root_token, step_max_nodes, eff_k)
    end
  end

  defp run_fresh_draft(session, drafter_state, root_token, step_max_nodes, eff_k) do
    opts = build_draft_opts(session, step_max_nodes, eff_k)
    t0 = System.monotonic_time(:microsecond)

    {:ok, draft, drafter_after} =
      NeuralDrafter.draft(session.drafter_mod, drafter_state, root_token, opts)

    draft_ms = (System.monotonic_time(:microsecond) - t0) / 1000.0
    draft_alloc = Map.get(draft, :alloc_delta, 0)
    {draft, drafter_after, draft_ms, draft_alloc, false}
  end

  defp execute_verify_and_draft_ahead(
         session,
         target,
         target_state,
         tree,
         drafter_after_draft,
         ahead_candidates,
         eff_k
       ) do
    has_async_verify? =
      Map.has_key?(target, :launch_verify) and Map.has_key?(target, :await_verify)

    next_max_nodes = min(session.max_nodes, eff_k + 1)

    cond do
      ahead_candidates == [] ->
        t0 = System.monotonic_time(:microsecond)
        {v_out, t_ver} = invoke_verify_sync(target, target_state, tree)
        v_ms = (System.monotonic_time(:microsecond) - t0) / 1000.0
        {v_out, t_ver, v_ms, v_ms, 0.0, %{}, 0.0, 0}

      has_async_verify? and session.overlap in [:auto, :inline] ->
        # Metal 4 optimal path: launch GPU command buffer asynchronously, overlap
        # draft-ahead directly in-process (zero task spawn), then await GPU.
        # On any exception/exit/throw in Part 2, cleanly drain/cancel the pending
        # target handle before re-raising the original failure.
        t_v0 = System.monotonic_time(:microsecond)
        {pending, t_ver} = target.launch_verify.(target_state, tree)
        launch_ms = (System.monotonic_time(:microsecond) - t_v0) / 1000.0

        {ahead_cache, ahead_ms, ahead_alloc} =
          try do
            t_a0 = System.monotonic_time(:microsecond)

            {cache, alloc} =
              build_draft_ahead_cache(
                session,
                tree,
                drafter_after_draft,
                ahead_candidates,
                next_max_nodes,
                eff_k
              )

            {cache, (System.monotonic_time(:microsecond) - t_a0) / 1000.0, alloc}
          catch
            kind, reason ->
              stack = __STACKTRACE__
              cleanup_pending_verify(target, pending)
              :erlang.raise(kind, reason, stack)
          end

        t_w0 = System.monotonic_time(:microsecond)

        v_out =
          try do
            target.await_verify.(pending)
          catch
            kind, reason ->
              stack = __STACKTRACE__
              release_ahead_cache(session.drafter_mod, ahead_cache)
              :erlang.raise(kind, reason, stack)
          end

        t_w1 = System.monotonic_time(:microsecond)
        await_ms = (t_w1 - t_w0) / 1000.0
        v_ms = (t_w1 - t_v0) / 1000.0
        {v_out, t_ver, v_ms, launch_ms, await_ms, ahead_cache, ahead_ms, ahead_alloc}

      session.overlap in [:auto, :task] ->
        # Blocking verify path: overlap Part 2 on an isolated monitored process so
        # neither a drafter raise/exit/throw nor a target failure can orphan the
        # background task or skip awaiting an in-flight target handle.
        parent = self()
        tag = make_ref()

        {worker_pid, worker_mon} =
          spawn_monitor(fn ->
            res =
              try do
                t_a0 = System.monotonic_time(:microsecond)

                {cache, alloc} =
                  build_draft_ahead_cache(
                    session,
                    tree,
                    drafter_after_draft,
                    ahead_candidates,
                    next_max_nodes,
                    eff_k
                  )

                {:ok, cache, (System.monotonic_time(:microsecond) - t_a0) / 1000.0, alloc}
              catch
                kind, reason ->
                  {:error, kind, reason, __STACKTRACE__}
              end

            send(parent, {tag, res})
          end)

        {v_out, t_ver, v_ms} =
          try do
            t_v0 = System.monotonic_time(:microsecond)
            {out, tv} = invoke_verify_sync(target, target_state, tree)
            {out, tv, (System.monotonic_time(:microsecond) - t_v0) / 1000.0}
          catch
            kind, reason ->
              stack = __STACKTRACE__
              shutdown_ahead_worker(session.drafter_mod, worker_pid, worker_mon, tag)
              :erlang.raise(kind, reason, stack)
          end

        {ahead_cache, ahead_ms, ahead_alloc} =
          await_ahead_worker!(worker_pid, worker_mon, tag)

        {v_out, t_ver, v_ms, v_ms, 0.0, ahead_cache, ahead_ms, ahead_alloc}

      true ->
        t_v0 = System.monotonic_time(:microsecond)
        {v_out, t_ver} = invoke_verify_sync(target, target_state, tree)
        v_ms = (System.monotonic_time(:microsecond) - t_v0) / 1000.0

        t_a0 = System.monotonic_time(:microsecond)

        {ahead_cache, ahead_alloc} =
          build_draft_ahead_cache(
            session,
            tree,
            drafter_after_draft,
            ahead_candidates,
            next_max_nodes,
            eff_k
          )

        ahead_ms = (System.monotonic_time(:microsecond) - t_a0) / 1000.0
        {v_out, t_ver, v_ms, v_ms, 0.0, ahead_cache, ahead_ms, ahead_alloc}
    end
  end

  defp cleanup_pending_verify(target, pending) do
    try do
      case Map.get(target, :cancel_verify) do
        cancel_fn when is_function(cancel_fn, 1) -> cancel_fn.(pending)
        _ -> target.await_verify.(pending)
      end
    catch
      _, _ -> :ok
    end

    :ok
  end

  defp shutdown_ahead_worker(drafter_mod, worker_pid, worker_mon, tag) do
    Process.exit(worker_pid, :kill)

    receive do
      {:DOWN, ^worker_mon, :process, ^worker_pid, _} -> :ok
    end

    receive do
      {^tag, {:ok, cache, _ahead_ms, _ahead_alloc}} ->
        release_ahead_cache(drafter_mod, cache)

      {^tag, _other} ->
        :ok
    after
      0 -> :ok
    end

    :ok
  end

  defp await_ahead_worker!(worker_pid, worker_mon, tag) do
    receive do
      {^tag, {:ok, cache, ahead_ms, ahead_alloc}} ->
        drain_worker_monitor(worker_pid, worker_mon)
        {cache, ahead_ms, ahead_alloc}

      {^tag, {:error, kind, reason, stack}} ->
        drain_worker_monitor(worker_pid, worker_mon)
        :erlang.raise(kind, reason, stack)

      {:DOWN, ^worker_mon, :process, ^worker_pid, reason} ->
        receive do
          {^tag, {:ok, cache, ahead_ms, ahead_alloc}} ->
            {cache, ahead_ms, ahead_alloc}

          {^tag, {:error, kind, err_reason, stack}} ->
            :erlang.raise(kind, err_reason, stack)
        after
          0 ->
            exit(reason)
        end
    end
  end

  defp drain_worker_monitor(worker_pid, worker_mon) do
    receive do
      {:DOWN, ^worker_mon, :process, ^worker_pid, _} -> :ok
    after
      0 ->
        Process.demonitor(worker_mon, [:flush])
        :ok
    end
  end

  defp release_ahead_cache(drafter_mod, ahead_cache) when is_map(ahead_cache) do
    Enum.each(ahead_cache, fn {_key, entry} ->
      safe_release_drafter(drafter_mod, Map.get(entry, :after_draft_state))
      safe_release_drafter(drafter_mod, Map.get(entry, :committed_state))
    end)

    :ok
  end

  defp safe_release_drafter(_drafter_mod, nil), do: :ok

  defp safe_release_drafter(drafter_mod, state) do
    try do
      NeuralDrafter.release(drafter_mod, state)
    catch
      _, _ -> :ok
    end

    :ok
  end

  defp build_draft_ahead_cache(
         session,
         tree,
         drafter_after_draft,
         ahead_candidates,
         next_max_nodes,
         eff_k
       ) do
    opts = build_draft_opts(session, next_max_nodes, eff_k)

    Enum.reduce(ahead_candidates, {%{}, 0}, fn {pred_path, pred_bonus}, {acc, alloc_acc} ->
      try do
        pred_tokens = VerifyTree.path_tokens(tree, pred_path)
        t0 = System.monotonic_time(:microsecond)
        {:ok, forked} = NeuralDrafter.fork(session.drafter_mod, drafter_after_draft)

        {:ok, pred_committed} =
          NeuralDrafter.commit_path(session.drafter_mod, forked, pred_path, pred_tokens)

        commit_alloc = NeuralDrafter.last_alloc_delta(pred_committed)

        {:ok, next_draft, pred_after_draft} =
          NeuralDrafter.draft(session.drafter_mod, pred_committed, pred_bonus, opts)

        draft_alloc = Map.get(next_draft, :alloc_delta, 0)
        dt_ms = (System.monotonic_time(:microsecond) - t0) / 1000.0

        entry = %{
          committed_state: pred_committed,
          draft: next_draft,
          after_draft_state: pred_after_draft,
          draft_ms: dt_ms
        }

        {Map.put(acc, {pred_path, pred_bonus}, entry), alloc_acc + commit_alloc + draft_alloc}
      catch
        kind, reason ->
          stack = __STACKTRACE__
          release_ahead_cache(session.drafter_mod, acc)
          :erlang.raise(kind, reason, stack)
      end
    end)
  end

  defp resolve_draft_ahead_outcome(
         session,
         drafter_after_draft,
         accept_path,
         accepted_tokens,
         bonus_token,
         ahead_cache
       ) do
    attempted? = map_size(ahead_cache) > 0
    hit_key = {accept_path, bonus_token}

    case Map.fetch(ahead_cache, hit_key) do
      {:ok, entry} ->
        release_ahead_cache(session.drafter_mod, Map.delete(ahead_cache, hit_key))

        cached = %{
          root_token: bonus_token,
          draft: entry.draft,
          drafter_state: entry.after_draft_state,
          draft_ms: entry.draft_ms
        }

        {entry.committed_state, cached, true, attempted?, 0.0, 0}

      :error ->
        release_ahead_cache(session.drafter_mod, ahead_cache)
        t_dc0 = System.monotonic_time(:microsecond)

        {:ok, committed_drafter} =
          NeuralDrafter.commit_path(
            session.drafter_mod,
            drafter_after_draft,
            accept_path,
            accepted_tokens
          )

        dc_ms = (System.monotonic_time(:microsecond) - t_dc0) / 1000.0
        dc_alloc = NeuralDrafter.last_alloc_delta(committed_drafter)
        {committed_drafter, nil, false, attempted?, dc_ms, dc_alloc}
    end
  end

  ## Lossless verification helpers

  defp run_lossless_verify(%__MODULE__{mode: :greedy} = session, tree, _draft, verify_raw) do
    {next_tokens, alloc_delta} = unwrap_greedy_verify(verify_raw)
    res = Speculative.verify_greedy(tree, next_tokens)
    {res, session.rng_state, alloc_delta}
  end

  defp run_lossless_verify(%__MODULE__{mode: :stochastic} = session, tree, draft, verify_raw) do
    {target_probs, alloc_delta} = unwrap_stochastic_verify(verify_raw)

    if draft.draft_probs == nil do
      raise ArgumentError,
            "DraftAhead stochastic mode requires drafter to return non-nil :draft_probs"
    end

    full_draft_probs =
      case draft.shortlist do
        %Shortlist{} = sl ->
          Shortlist.scatter_probs(draft.draft_probs, sl)

        nil ->
          draft.draft_probs
      end

    verify_opts =
      Keyword.put_new(
        session.stochastic_opts,
        :draft_indexing,
        Map.get(draft, :draft_indexing, :parent)
      )

    res =
      Speculative.verify_stochastic(
        tree,
        target_probs,
        full_draft_probs,
        session.rng_state,
        verify_opts
      )

    {res, res.rng_state, alloc_delta}
  end

  defp unwrap_greedy_verify(%{next_tokens: toks} = map),
    do: {toks, Map.get(map, :alloc_delta, 0)}

  defp unwrap_greedy_verify(toks), do: {toks, 0}

  defp unwrap_stochastic_verify(%{probs: probs} = map),
    do: {probs, Map.get(map, :alloc_delta, 0)}

  defp unwrap_stochastic_verify(probs), do: {probs, 0}

  defp resolve_decode_one_output(raw_out, %__MODULE__{mode: :greedy, rng_state: rng}) do
    {tok, alloc} =
      case raw_out do
        %{next_token: t} = map -> {t, Map.get(map, :alloc_delta, 0)}
        %Nx.Tensor{} = t -> {Nx.to_number(t), 0}
        t -> {t, 0}
      end

    unless is_integer(tok) and tok >= 0 do
      raise ArgumentError,
            "DraftAhead decode_one greedy output must be a non-negative integer token, got #{inspect(tok)}"
    end

    {tok, rng, alloc}
  end

  defp resolve_decode_one_output(raw_out, %__MODULE__{mode: :stochastic, rng_state: rng}) do
    {probs, alloc_delta} =
      case raw_out do
        %{probs: p} = map -> {p, Map.get(map, :alloc_delta, 0)}
        p -> {p, 0}
      end

    raw_list =
      case probs do
        %Nx.Tensor{} = t ->
          t |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32) |> Nx.to_flat_list()

        list when is_list(list) ->
          list

        other ->
          raise ArgumentError,
                "DraftAhead decode_one stochastic output must be a probability list or tensor, got #{inspect(other)}"
      end

    probs_list = validate_finite_probs!(raw_list)
    {u, rng_next} = draw_single_uniform(rng)
    tok = sample_categorical_list(probs_list, u)
    {tok, rng_next, alloc_delta}
  end

  defp validate_finite_probs!(list) when is_list(list) do
    {rev, sum} =
      Enum.reduce(list, {[], 0.0}, fn v, {acc, s} ->
        unless is_number(v) and v >= 0.0 do
          raise ArgumentError,
                "DraftAhead decode_one probabilities must be finite non-negative numbers, got #{inspect(v)}"
        end

        f = v * 1.0
        {[f | acc], s + f}
      end)

    if sum <= 0.0 do
      raise ArgumentError,
            "DraftAhead decode_one probabilities must have positive total mass"
    end

    rev |> Enum.reverse() |> Enum.map(&(&1 / sum))
  end

  defp extract_single_from_verify(verify_raw, :greedy) do
    {toks, alloc} = unwrap_greedy_verify(verify_raw)

    tok =
      case toks do
        %Nx.Tensor{} = t -> t |> Nx.to_flat_list() |> hd()
        [h | _] -> h
      end

    %{next_token: tok, alloc_delta: alloc}
  end

  defp extract_single_from_verify(verify_raw, :stochastic) do
    {probs, alloc} = unwrap_stochastic_verify(verify_raw)

    row0 =
      case probs do
        %Nx.Tensor{} = t -> Nx.slice(t, [0, 0], [1, elem(t.shape, 1)]) |> Nx.squeeze(axes: [0])
        [h | _] -> h
      end

    %{probs: row0, alloc_delta: alloc}
  end

  defp invoke_verify_sync(target, target_state, tree) do
    case Map.fetch(target, :verify) do
      {:ok, verify_fn} ->
        verify_fn.(target_state, tree)

      :error ->
        {pending, t_ver} = target.launch_verify.(target_state, tree)
        {target.await_verify.(pending), t_ver}
    end
  end

  defp invoke_commit_path(target, target_after_verify, accept_path, accepted_tokens) do
    case target.commit_path.(target_after_verify, accept_path, accepted_tokens) do
      {:ok, next_state, alloc_delta} when is_integer(alloc_delta) -> {next_state, alloc_delta}
      next_state -> {next_state, 0}
    end
  end

  defp build_draft_opts(session, max_nodes, max_depth) do
    session.draft_opts
    |> Keyword.put(:max_nodes, max_nodes)
    |> Keyword.put(:max_depth, max_depth)
    |> Keyword.put(:include_probs, session.mode == :stochastic)
    |> Keyword.put_new(:draft_ahead_branches, session.draft_ahead_branches)
  end

  defp validate_target_callbacks!(target) do
    has_sync? = is_function(Map.get(target, :verify), 2)

    has_async? =
      is_function(Map.get(target, :launch_verify), 2) and
        is_function(Map.get(target, :await_verify), 1)

    unless has_sync? or has_async? do
      raise ArgumentError,
            "DraftAhead target requires :verify/2 or both :launch_verify/2 and :await_verify/1"
    end

    unless is_function(Map.get(target, :commit_path), 3) do
      raise ArgumentError, "DraftAhead target requires :commit_path/3"
    end

    case Map.get(target, :cancel_verify) do
      nil ->
        :ok

      fun when is_function(fun, 1) ->
        :ok

      other ->
        raise ArgumentError,
              "DraftAhead target :cancel_verify must be nil or a function of arity 1, got #{inspect(other)}"
    end

    :ok
  end

  defp normalize_initial_rng(nil), do: nil
  defp normalize_initial_rng(seed) when is_integer(seed), do: :rand.seed_s(:exsss, seed)
  defp normalize_initial_rng(other), do: other

  defp draw_single_uniform(%Nx.Tensor{shape: {2}, type: {:u, 32}} = key) do
    {u_t, next_key} = Nx.Random.uniform(key, type: :f32)
    {Nx.to_number(u_t) * 1.0, next_key}
  end

  defp draw_single_uniform([u | rest]), do: {u * 1.0, rest}

  defp draw_single_uniform(rand_state) when is_tuple(rand_state) do
    :rand.uniform_s(rand_state)
  end

  defp sample_categorical_list(probs, u) do
    sum = Enum.sum(probs)
    norm = if sum > 0.0, do: Enum.map(probs, &(&1 / sum)), else: probs
    sample_categorical_loop(norm, 0, 0.0, u, 0)
  end

  defp sample_categorical_loop([], _idx, _cum, _u, last_pos), do: last_pos

  defp sample_categorical_loop([p | rest], idx, cum, u, last_pos) do
    next_cum = cum + p
    next_last = if p > 0.0, do: idx, else: last_pos

    if next_cum > u and p > 0.0 do
      idx
    else
      sample_categorical_loop(rest, idx + 1, next_cum, u, next_last)
    end
  end

  defp maybe_inc(stats, key, true), do: Map.update!(stats, key, &(&1 + 1))
  defp maybe_inc(stats, _key, false), do: stats

  defp initial_stats do
    %{
      steps: 0,
      spec_steps: 0,
      fallback_steps: 0,
      total_emitted: 0,
      spec_emitted: 0,
      accepted_drafts: 0,
      proposed_depth: 0,
      draft_ahead_attempts: 0,
      draft_ahead_hits: 0,
      draft_ahead_misses: 0,
      budget_disabled_steps: 0,
      budget_probe_steps: 0,
      verify_ms_total: 0.0,
      target_launch_ms_total: 0.0,
      target_await_ms_total: 0.0,
      draft_ms_total: 0.0,
      draft_ahead_ms_total: 0.0,
      drafter_commit_ms_total: 0.0,
      commit_ms_total: 0.0,
      wall_ms_total: 0.0,
      alloc_delta_total: 0,
      target_alloc_delta_total: 0,
      drafter_alloc_delta_total: 0
    }
  end
end
