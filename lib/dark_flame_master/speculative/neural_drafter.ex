defmodule DarkFlameMaster.Speculative.NeuralDrafter do
  @moduledoc """
  Pluggable drafter behaviour and concrete adapters for speculative tree decoding.

  Supports both stateful external neural draft models (running on GPU or CPU,
  with optional `DarkFlameMaster.Speculative.Shortlist` `lm_head` projection and
  mass-calibrated `DarkFlameMaster.Speculative.VerifyTree.from_mass/3` expansion)
  and a zero-dependency `DarkFlameMaster.Speculative.PromptLookup` fallback.

  ## State Synchronization Contract

  Every drafter maintains state synchronized with the target's committed prefix
  (excluding the current `root_token` that has not yet been committed):

    * `draft/3` - given committed state and `root_token`, returns a `%VerifyTree{}`
      rooted at `root_token`, optional `draft_probs` (for lossless stochastic
      verification), optional `%Shortlist{}`, ranked `{accept_path, bonus_token}`
      continuations for speculative draft-ahead, and an updated pending drafter state.
    * `commit_path/3` - commits the accepted node indices `accept_path` and their
      corresponding `accepted_tokens` (`[root_token | accepted_drafts]`) without
      recomputing the accepted prefix from scratch.
    * `advance/2` - advances the committed state over `committed_tokens` (used to
      re-synchronize lazily after `VerifyBudget` temporarily drops to `T = 1`).
    * `fork/1` (optional) - returns an isolated copy/view of drafter state for
      speculative draft-ahead so cache misses leave committed state untouched.
    * `release/1` (optional) - deterministic cleanup hook invoked on discarded
      speculative forks or cache entries.
  """

  alias DarkFlameMaster.{Quantization, QuantizedWeight}
  alias DarkFlameMaster.Speculative.{Shortlist, VerifyTree}

  @type continuation :: {[non_neg_integer()], non_neg_integer()}

  @type draft_result :: %{
          required(:tree) => VerifyTree.t(),
          optional(:draft_probs) => Nx.Tensor.t() | [[float()]] | nil,
          optional(:draft_indexing) => :parent | :child,
          optional(:shortlist) => Shortlist.t() | nil,
          optional(:continuations) => [continuation()],
          optional(:alloc_delta) => integer()
        }

  @callback draft(state :: term(), root_token :: non_neg_integer(), opts :: keyword()) ::
              {:ok, draft_result(), state :: term()}

  @callback commit_path(
              state :: term(),
              accept_path :: [non_neg_integer()],
              accepted_tokens :: [non_neg_integer()]
            ) :: {:ok, state :: term()}

  @callback advance(state :: term(), committed_tokens :: [non_neg_integer()]) ::
              {:ok, state :: term()}

  @callback fork(state :: term()) :: {:ok, state :: term()}

  @callback release(state :: term()) :: :ok

  @optional_callbacks fork: 1, release: 1

  @doc """
  Invokes `mod.draft(state, root_token, opts)` and normalizes optional keys in the
  returned draft result.
  """
  @spec draft(module(), term(), non_neg_integer(), keyword()) :: {:ok, draft_result(), term()}
  def draft(mod, state, root_token, opts \\ [])
      when is_atom(mod) and is_integer(root_token) and root_token >= 0 and is_list(opts) do
    {:ok, raw, next_state} = mod.draft(state, root_token, opts)

    normalized = %{
      tree: Map.fetch!(raw, :tree),
      draft_probs: Map.get(raw, :draft_probs),
      draft_indexing: Map.get(raw, :draft_indexing, :parent),
      shortlist: Map.get(raw, :shortlist),
      continuations: Map.get(raw, :continuations, []),
      alloc_delta: Map.get(raw, :alloc_delta, 0)
    }

    {:ok, normalized, next_state}
  end

  @doc """
  Commits `accept_path` and `accepted_tokens` onto the drafter state.
  """
  @spec commit_path(module(), term(), [non_neg_integer()], [non_neg_integer()]) :: {:ok, term()}
  def commit_path(mod, state, accept_path, accepted_tokens)
      when is_atom(mod) and is_list(accept_path) and is_list(accepted_tokens) do
    mod.commit_path(state, accept_path, accepted_tokens)
  end

  @doc """
  Advances the drafter's committed state over `committed_tokens`.
  """
  @spec advance(module(), term(), [non_neg_integer()]) :: {:ok, term()}
  def advance(_mod, state, []), do: {:ok, state}

  def advance(mod, state, committed_tokens)
      when is_atom(mod) and is_list(committed_tokens) do
    mod.advance(state, committed_tokens)
  end

  @doc """
  Forks drafter state for speculative draft-ahead. Modules with immutable functional
  states may omit `fork/1`, in which case `{:ok, state}` is returned directly.
  """
  @spec fork(module(), term()) :: {:ok, term()}
  def fork(mod, state) when is_atom(mod) do
    if function_exported?(mod, :fork, 1) do
      mod.fork(state)
    else
      {:ok, state}
    end
  end

  @doc """
  Releases a discarded drafter state if `mod` implements `release/1`.
  """
  @spec release(module(), term()) :: :ok
  def release(mod, state) when is_atom(mod) do
    if function_exported?(mod, :release, 1) do
      _ = mod.release(state)
    end

    :ok
  end

  @doc """
  Returns the GPU allocation delta reported by the most recent `commit_path/4` or
  `advance/3` call on `state` (`0` when not tracked).
  """
  @spec last_alloc_delta(term()) :: integer()
  def last_alloc_delta(%{last_alloc_delta: delta}) when is_integer(delta), do: delta
  def last_alloc_delta(_state), do: 0

  @doc """
  Builds a `{DarkFlameMaster.Speculative.NeuralDrafter.Model, state}` pair for an
  external GPU or CPU neural draft model.
  """
  @spec from_model(keyword()) :: {module(), DarkFlameMaster.Speculative.NeuralDrafter.Model.t()}
  def from_model(opts) when is_list(opts) do
    {__MODULE__.Model, __MODULE__.Model.new(opts)}
  end

  @doc """
  Builds a `{DarkFlameMaster.Speculative.NeuralDrafter.Model, state}` pair backed by
  a compiled GPU `DarkFlameMaster.Speculative.NeuralDrafter.Transformer` draft model.
  """
  @spec from_transformer(
          DarkFlameMaster.Speculative.NeuralDrafter.Transformer.t(),
          keyword()
        ) :: {module(), DarkFlameMaster.Speculative.NeuralDrafter.Model.t()}
  def from_transformer(transformer, opts \\ []) when is_list(opts) do
    __MODULE__.Transformer.to_drafter(transformer, opts)
  end

  @doc """
  Builds a `{DarkFlameMaster.Speculative.NeuralDrafter.PromptLookup, state}` pair
  using suffix-matching n-gram lookup as a fallback drafter.
  """
  @spec from_prompt_lookup([non_neg_integer()], keyword()) ::
          {module(), DarkFlameMaster.Speculative.NeuralDrafter.PromptLookup.t()}
  def from_prompt_lookup(committed_context \\ [], opts \\ []) do
    {__MODULE__.PromptLookup, __MODULE__.PromptLookup.new(committed_context, opts)}
  end
end

defmodule DarkFlameMaster.Speculative.NeuralDrafter.Model do
  @moduledoc """
  Concrete GPU/Nx neural drafter adapter implementing
  `DarkFlameMaster.Speculative.NeuralDrafter`.

  Connects any stateful or stateless neural draft model (`step_fn`) directly to:

    * `DarkFlameMaster.Speculative.Shortlist` - pre-gathers `{S, H}` rows from
      `lm_head` `{V, H}` so draft projection reads only shortlisted vocabulary rows
      (`> 86%` bandwidth reduction on `V >= 100K` vocabularies) while staying
      mathematically lossless under full-vocab target verification.
    * `DarkFlameMaster.Speculative.VerifyTree.from_mass/3` - builds a cumulative-mass
      pruned verification tree (`M <= 32`) with `u32` ancestor masks, evaluating
      `step_fn` at most once per expanded node.
    * Explicit branch-local KV snapshot/restore contract (`:snapshot_fn` /
      `:restore_fn`): keeps `model_state` (the committed prefix) strictly
      immutable during multi-branch sibling tree expansion. Before stepping any
      child node, `restore_fn.(committed_state, parent_snapshot)` materializes
      an isolated branch view and `snapshot_fn.(stepped_state)` captures the
      branch-private delta, preventing rejected siblings from corrupting parent
      or sibling KV state.
    * Exact stateful rollback / compaction via `commit_path/3`: functional states
      select the cached state along `accept_path` with zero prefix recomputation,
      and mutable GPU KV/recurrent caches may supply `:commit_fn` (e.g. delegating
      to `Attention.compact_kv_path/6` and `Recurrence.gated_delta_commit_path/5`).
  """

  @behaviour DarkFlameMaster.Speculative.NeuralDrafter

  alias DarkFlameMaster.{Quantization, QuantizedWeight}
  alias DarkFlameMaster.Speculative.{Shortlist, VerifyTree}

  @default_max_nodes 16
  @default_top_k 4
  @default_min_mass 0.0
  @default_temperature 1.0
  @default_draft_ahead_branches 1

  @enforce_keys [
    :step_fn,
    :model_state,
    :vocab_size,
    :lm_head,
    :shortlist,
    :short_lm_head,
    :snapshot_fn,
    :restore_fn,
    :release_fn,
    :commit_fn,
    :advance_fn,
    :fork_fn,
    :temperature,
    :top_k,
    :min_mass,
    :max_nodes,
    :max_depth,
    :draft_ahead_branches,
    :last_alloc_delta,
    :pending
  ]
  defstruct [
    :step_fn,
    :model_state,
    :vocab_size,
    :lm_head,
    :shortlist,
    :short_lm_head,
    :snapshot_fn,
    :restore_fn,
    :release_fn,
    :commit_fn,
    :advance_fn,
    :fork_fn,
    :temperature,
    :top_k,
    :min_mass,
    :max_nodes,
    :max_depth,
    :draft_ahead_branches,
    :last_alloc_delta,
    :pending
  ]

  @type step_output ::
          Nx.Tensor.t()
          | [number()]
          | {:logits, Nx.Tensor.t() | [number()]}
          | {:probs, Nx.Tensor.t() | [number()]}
          | {:top_k_logits, [{non_neg_integer(), number()}]}
          | {:top_k_probs, [{non_neg_integer(), number()}]}
          | {:top_k_logits, Nx.Tensor.t(), Nx.Tensor.t()}
          | {:top_k_probs, Nx.Tensor.t(), Nx.Tensor.t()}

  @type step_return ::
          {step_output(), term()}
          | {step_output(), term(), %{optional(:alloc_delta) => integer()}}

  @type t :: %__MODULE__{
          step_fn: (term(), non_neg_integer() -> step_return()),
          model_state: term(),
          vocab_size: pos_integer(),
          lm_head: Nx.Tensor.t() | QuantizedWeight.t() | nil,
          shortlist: Shortlist.t() | nil,
          short_lm_head: Nx.Tensor.t() | QuantizedWeight.t() | nil,
          snapshot_fn: (term() -> term()) | nil,
          restore_fn: (term(), term() -> term()) | nil,
          release_fn: (term() -> term()) | nil,
          commit_fn:
            (term(),
             %{optional(non_neg_integer()) => term()},
             [non_neg_integer()],
             [non_neg_integer()] ->
               term() | {:ok, term(), integer()})
            | nil,
          advance_fn: (term(), [non_neg_integer()] -> term() | {:ok, term(), integer()}) | nil,
          fork_fn: (term() -> term()) | nil,
          temperature: float(),
          top_k: pos_integer(),
          min_mass: float(),
          max_nodes: pos_integer(),
          max_depth: non_neg_integer() | nil,
          draft_ahead_branches: pos_integer(),
          last_alloc_delta: integer(),
          pending:
            %{
              tree: VerifyTree.t(),
              node_states: %{optional(non_neg_integer()) => term()}
            }
            | nil
        }

  @doc """
  Creates a new `%NeuralDrafter.Model{}` adapter.

  ## Options

    * `:step_fn` (required) - `(model_state, token_id) -> {output, next_model_state}`
      or `{output, next_model_state, %{alloc_delta: delta}}`.
      When `:lm_head` is supplied, `output` is a hidden state tensor `{H}` or `{1, H}`
      projected against `short_lm_head` (if `:shortlist` is set) or full `lm_head`.
      Otherwise `output` is a logits tensor/list (`{S}` when `:shortlist` is set,
      or `{V}`), `{:logits, vals}`, `{:probs, vals}`, `{:top_k_logits, pairs}`,
      `{:top_k_probs, pairs}`, `{:top_k_logits, idx_tensor, val_tensor}`, or
      `{:top_k_probs, idx_tensor, val_tensor}`.
    * `:model_state` - initial committed drafter state (default `nil`)
    * `:vocab_size` - full target vocabulary size `V` (inferred from `:lm_head` or
      `:shortlist` when omitted)
    * `:lm_head` - optional `{V, H}` float `Nx.Tensor` for draft output projection
    * `:shortlist` - optional `%Shortlist{}` for FR-Spec shortlisted draft projection
    * `:snapshot_fn` - optional `(branch_state -> snapshot)` capturing an immutable
      branch-local KV delta/snapshot (must be paired with `:restore_fn`)
    * `:restore_fn` - optional `(committed_state, snapshot -> branch_state)` restoring
      an isolated branch view from immutable committed prefix + parent snapshot
      before every child expansion (must be paired with `:snapshot_fn`)
    * `:release_fn` - optional `(snapshot_or_state -> term())` called to release
      discarded branch snapshots or forked states
    * `:commit_fn` - optional `(model_state, node_states, accept_path, accepted_tokens) -> next_model_state | {:ok, next_model_state, alloc_delta}`
    * `:advance_fn` - optional `(model_state, tokens) -> next_model_state | {:ok, next_model_state, alloc_delta}`
    * `:fork_fn` - optional `(model_state) -> forked_model_state`
    * `:temperature` - positive softmax temperature (default `1.0`)
    * `:top_k` - per-node branching cap passed to `VerifyTree.from_mass/3` (default `4`)
    * `:min_mass` - minimum cumulative path mass in `[0.0, 1.0]` (default `0.0`)
    * `:max_nodes` - default tree node cap in `1..32` (default `16`)
    * `:max_depth` - optional default depth cap in `0..31` (default `nil`)
    * `:draft_ahead_branches` - number of predicted `{accept_path, bonus_token}`
      continuations to emit per draft step (default `1`)
  """
  @spec new(keyword()) :: t()
  def new(opts) when is_list(opts) do
    opts =
      Keyword.validate!(opts, [
        :step_fn,
        model_state: nil,
        vocab_size: nil,
        lm_head: nil,
        shortlist: nil,
        snapshot_fn: nil,
        restore_fn: nil,
        release_fn: nil,
        commit_fn: nil,
        advance_fn: nil,
        fork_fn: nil,
        temperature: @default_temperature,
        top_k: @default_top_k,
        min_mass: @default_min_mass,
        max_nodes: @default_max_nodes,
        max_depth: nil,
        draft_ahead_branches: @default_draft_ahead_branches
      ])

    step_fn = opts[:step_fn]

    unless is_function(step_fn, 2) do
      raise ArgumentError,
            "NeuralDrafter.Model.new/1 requires :step_fn of arity 2, got #{inspect(step_fn)}"
    end

    lm_head = opts[:lm_head]
    shortlist = opts[:shortlist]

    if lm_head != nil do
      unless match?(%Nx.Tensor{shape: {_, _}}, lm_head) or
               match?(%QuantizedWeight{shape: {_, _}}, lm_head) do
        raise ArgumentError,
              "NeuralDrafter.Model.new/1 :lm_head must be a 2D {V, H} Nx.Tensor or QuantizedWeight, got #{inspect(lm_head)}"
      end
    end

    if shortlist != nil and not match?(%Shortlist{}, shortlist) do
      raise ArgumentError,
            "NeuralDrafter.Model.new/1 :shortlist must be a %Shortlist{}, got #{inspect(shortlist)}"
    end

    vocab_size = resolve_vocab_size!(opts[:vocab_size], lm_head, shortlist)

    if lm_head != nil and elem(lm_head.shape, 0) != vocab_size do
      raise ArgumentError,
            "NeuralDrafter.Model.new/1 :lm_head axis 0 (#{elem(lm_head.shape, 0)}) does not match vocab_size (#{vocab_size})"
    end

    if shortlist != nil and shortlist.vocab_size != vocab_size do
      raise ArgumentError,
            "NeuralDrafter.Model.new/1 :shortlist vocab_size (#{shortlist.vocab_size}) does not match vocab_size (#{vocab_size})"
    end

    short_lm_head =
      if lm_head != nil and shortlist != nil do
        Shortlist.gather_rows(lm_head, shortlist)
      else
        nil
      end

    validate_optional_fn!(opts[:snapshot_fn], 1, ":snapshot_fn")
    validate_optional_fn!(opts[:restore_fn], 2, ":restore_fn")
    validate_optional_fn!(opts[:release_fn], 1, ":release_fn")

    if opts[:snapshot_fn] == nil != (opts[:restore_fn] == nil) do
      raise ArgumentError,
            "NeuralDrafter.Model.new/1 requires :snapshot_fn and :restore_fn to be provided together"
    end

    validate_optional_fn!(opts[:commit_fn], 4, ":commit_fn")
    validate_optional_fn!(opts[:advance_fn], 2, ":advance_fn")
    validate_optional_fn!(opts[:fork_fn], 1, ":fork_fn")

    max_nodes =
      validate_int_range!(
        opts[:max_nodes],
        1,
        VerifyTree.max_nodes(),
        "NeuralDrafter.Model.new/1 :max_nodes"
      )

    max_depth =
      case opts[:max_depth] do
        nil ->
          nil

        d ->
          validate_int_range!(
            d,
            0,
            VerifyTree.max_nodes() - 1,
            "NeuralDrafter.Model.new/1 :max_depth"
          )
      end

    %__MODULE__{
      step_fn: step_fn,
      model_state: opts[:model_state],
      vocab_size: vocab_size,
      lm_head: lm_head,
      shortlist: shortlist,
      short_lm_head: short_lm_head,
      snapshot_fn: opts[:snapshot_fn],
      restore_fn: opts[:restore_fn],
      release_fn: opts[:release_fn],
      commit_fn: opts[:commit_fn],
      advance_fn: opts[:advance_fn],
      fork_fn: opts[:fork_fn],
      temperature:
        validate_pos_float!(opts[:temperature], "NeuralDrafter.Model.new/1 :temperature"),
      top_k: validate_pos_int!(opts[:top_k], "NeuralDrafter.Model.new/1 :top_k"),
      min_mass: validate_unit_float!(opts[:min_mass], "NeuralDrafter.Model.new/1 :min_mass"),
      max_nodes: max_nodes,
      max_depth: max_depth,
      draft_ahead_branches:
        validate_pos_int!(
          opts[:draft_ahead_branches],
          "NeuralDrafter.Model.new/1 :draft_ahead_branches"
        ),
      last_alloc_delta: 0,
      pending: nil
    }
  end

  @doc """
  Unions new prompt token IDs into the configured `%Shortlist{}` and refreshes the
  pre-gathered `short_lm_head` projection matrix if the shortlist changed.
  """
  @spec update_shortlist(t(), [non_neg_integer()] | Nx.Tensor.t(), keyword()) :: t()
  def update_shortlist(model, new_prompt_ids, opts \\ [])

  def update_shortlist(%__MODULE__{shortlist: nil} = model, _new_prompt_ids, _opts), do: model

  def update_shortlist(%__MODULE__{shortlist: sl} = model, new_prompt_ids, opts) do
    updated = Shortlist.update_prompt(sl, new_prompt_ids, opts)

    if updated == sl do
      model
    else
      short_head =
        if model.lm_head != nil, do: Shortlist.gather_rows(model.lm_head, updated), else: nil

      %{model | shortlist: updated, short_lm_head: short_head}
    end
  end

  @impl true
  def draft(%__MODULE__{} = model, root_token, opts \\ [])
      when is_integer(root_token) and root_token >= 0 and is_list(opts) do
    if root_token >= model.vocab_size do
      raise ArgumentError,
            "NeuralDrafter.Model.draft/3 root_token #{root_token} out of range for vocab_size #{model.vocab_size}"
    end

    opts =
      Keyword.validate!(opts,
        max_nodes: model.max_nodes,
        max_depth: model.max_depth,
        top_k: model.top_k,
        min_mass: model.min_mass,
        temperature: model.temperature,
        include_probs: false,
        draft_ahead_branches: model.draft_ahead_branches
      )

    max_nodes =
      validate_int_range!(
        opts[:max_nodes],
        1,
        VerifyTree.max_nodes(),
        "NeuralDrafter.Model.draft/3 :max_nodes"
      )

    max_depth =
      case opts[:max_depth] do
        nil ->
          max_nodes - 1

        d ->
          validate_int_range!(
            d,
            0,
            VerifyTree.max_nodes() - 1,
            "NeuralDrafter.Model.draft/3 :max_depth"
          )
      end

    top_k = validate_pos_int!(opts[:top_k], "NeuralDrafter.Model.draft/3 :top_k")
    min_mass = validate_unit_float!(opts[:min_mass], "NeuralDrafter.Model.draft/3 :min_mass")

    temperature =
      validate_pos_float!(opts[:temperature], "NeuralDrafter.Model.draft/3 :temperature")

    include_probs? = opts[:include_probs] == true

    branches =
      validate_pos_int!(
        opts[:draft_ahead_branches],
        "NeuralDrafter.Model.draft/3 :draft_ahead_branches"
      )

    # Keep committed prefix state strictly immutable across sibling branch expansion.
    root_entry = capture_branch_snapshot(model, model.model_state)
    cache_key = {__MODULE__, make_ref()}

    Process.put(cache_key, %{
      path_states: %{[] => root_entry},
      path_top_k: %{},
      alloc_delta: 0
    })

    try do
      expand_fn = fn path_tokens, _depth ->
        acc = Process.get(cache_key)
        parent_path = Enum.drop(path_tokens, -1)
        tok = List.last(path_tokens)
        parent_entry = Map.fetch!(acc.path_states, parent_path)

        {sparse_top_k, next_entry, step_alloc} =
          eval_branch_step(model, parent_entry, tok, temperature, top_k)

        next_acc = %{
          path_states: Map.put(acc.path_states, path_tokens, next_entry),
          path_top_k: Map.put(acc.path_top_k, path_tokens, sparse_top_k),
          alloc_delta: acc.alloc_delta + step_alloc
        }

        Process.put(cache_key, next_acc)
        sparse_top_k
      end

      tree =
        VerifyTree.from_mass(root_token, expand_fn,
          max_nodes: max_nodes,
          max_depth: max_depth,
          top_k: top_k,
          min_mass: min_mass,
          input: :probs
        )

      acc_after = Process.get(cache_key)

      # Ensure root (node 0) is evaluated even when max_nodes == 1 or max_depth == 0.
      acc_with_root =
        if Map.has_key?(acc_after.path_states, [root_token]) do
          acc_after
        else
          {sparse_top_k, root_next_entry, step_alloc} =
            eval_branch_step(model, root_entry, root_token, temperature, top_k)

          %{
            path_states: Map.put(acc_after.path_states, [root_token], root_next_entry),
            path_top_k: Map.put(acc_after.path_top_k, [root_token], sparse_top_k),
            alloc_delta: acc_after.alloc_delta + step_alloc
          }
        end

      idx_to_path =
        for idx <- 0..(tree.size - 1), into: %{} do
          {idx, VerifyTree.path_tokens(tree, VerifyTree.ancestors(tree, idx))}
        end

      node_states_0 =
        Enum.reduce(idx_to_path, %{}, fn {idx, path}, ns ->
          case Map.fetch(acc_with_root.path_states, path) do
            {:ok, st} -> Map.put(ns, idx, st)
            :error -> ns
          end
        end)

      {continuations, node_states, cont_alloc} =
        build_continuations(
          model,
          tree,
          idx_to_path,
          node_states_0,
          acc_with_root.path_top_k,
          temperature,
          top_k,
          branches
        )

      draft_probs =
        if include_probs? do
          build_child_proposal_matrix(model, tree)
        else
          nil
        end

      result = %{
        tree: tree,
        draft_probs: draft_probs,
        draft_indexing: :child,
        shortlist: model.shortlist,
        continuations: continuations,
        alloc_delta: acc_with_root.alloc_delta + cont_alloc
      }

      next_model = %{
        model
        | pending: %{tree: tree, node_states: node_states},
          last_alloc_delta: 0
      }

      {:ok, result, next_model}
    catch
      kind, reason ->
        stack = __STACKTRACE__
        release_cached_path_states(model, Process.get(cache_key))
        :erlang.raise(kind, reason, stack)
    after
      Process.delete(cache_key)
    end
  end

  @impl true
  def commit_path(%__MODULE__{} = model, accept_path, accepted_tokens)
      when is_list(accept_path) and is_list(accepted_tokens) and
             length(accept_path) == length(accepted_tokens) and accept_path != [] do
    Enum.each(accepted_tokens, fn tok ->
      unless is_integer(tok) and tok >= 0 and tok < model.vocab_size do
        raise ArgumentError,
              "NeuralDrafter.Model.commit_path/3 token #{inspect(tok)} out of range for vocab_size #{model.vocab_size}"
      end
    end)

    node_states =
      case model.pending do
        %{node_states: ns} -> ns
        nil -> %{}
      end

    {next_model_state, commit_alloc} =
      if model.commit_fn != nil do
        unwrap_state_alloc(
          model.commit_fn.(model.model_state, node_states, accept_path, accepted_tokens)
        )
      else
        resolve_committed_state(model, node_states, accept_path, accepted_tokens)
      end

    release_pending_states(model, node_states, accept_path)

    {:ok, %{model | model_state: next_model_state, last_alloc_delta: commit_alloc, pending: nil}}
  end

  @impl true
  def advance(%__MODULE__{} = model, []), do: {:ok, %{model | last_alloc_delta: 0, pending: nil}}

  def advance(%__MODULE__{} = model, committed_tokens) when is_list(committed_tokens) do
    Enum.each(committed_tokens, fn tok ->
      unless is_integer(tok) and tok >= 0 and tok < model.vocab_size do
        raise ArgumentError,
              "NeuralDrafter.Model.advance/2 token #{inspect(tok)} out of range for vocab_size #{model.vocab_size}"
      end
    end)

    {next_ms, adv_alloc} =
      if model.advance_fn != nil do
        unwrap_state_alloc(model.advance_fn.(model.model_state, committed_tokens))
      else
        Enum.reduce(committed_tokens, {model.model_state, 0}, fn tok, {ms, alloc} ->
          {_out, ms_next, step_alloc} = invoke_step_fn(model.step_fn, ms, tok)
          {ms_next, alloc + step_alloc}
        end)
      end

    {:ok, %{model | model_state: next_ms, last_alloc_delta: adv_alloc, pending: nil}}
  end

  @impl true
  def fork(%__MODULE__{fork_fn: nil, snapshot_fn: nil} = model), do: {:ok, model}

  def fork(%__MODULE__{fork_fn: nil, snapshot_fn: snap_fn, restore_fn: rest_fn} = model) do
    forked_ms = rest_fn.(model.model_state, snap_fn.(model.model_state))
    {:ok, %{model | model_state: forked_ms}}
  end

  def fork(%__MODULE__{fork_fn: fork_fn} = model) do
    forked_ms = fork_fn.(model.model_state)

    forked_pending =
      case model.pending do
        nil ->
          nil

        %{tree: tree, node_states: ns} ->
          # When snapshot_fn/restore_fn is active, node_states hold immutable branch
          # snapshots that do not require deep-forking.
          if model.snapshot_fn != nil do
            %{tree: tree, node_states: ns}
          else
            %{tree: tree, node_states: Map.new(ns, fn {k, v} -> {k, fork_fn.(v)} end)}
          end
      end

    {:ok, %{model | model_state: forked_ms, pending: forked_pending}}
  end

  @impl true
  def release(%__MODULE__{release_fn: nil}), do: :ok

  def release(%__MODULE__{release_fn: release_fn} = model) do
    case model.pending do
      %{node_states: ns} ->
        Enum.each(ns, fn {_k, v} -> safe_release(release_fn, v) end)

      nil ->
        :ok
    end

    safe_release(release_fn, model.model_state)
    :ok
  end

  ## Private helpers

  defp capture_branch_snapshot(%__MODULE__{snapshot_fn: nil}, state), do: state
  defp capture_branch_snapshot(%__MODULE__{snapshot_fn: snap_fn}, state), do: snap_fn.(state)

  defp restore_branch_state(%__MODULE__{restore_fn: nil}, state), do: state

  defp restore_branch_state(%__MODULE__{restore_fn: rest_fn, model_state: committed}, snapshot) do
    rest_fn.(committed, snapshot)
  end

  defp invoke_step_fn(step_fn, state, token_id) do
    case step_fn.(state, token_id) do
      {raw_out, next_state, %{alloc_delta: delta}} when is_integer(delta) ->
        {raw_out, next_state, delta}

      {raw_out, next_state, meta} when is_map(meta) ->
        {raw_out, next_state, Map.get(meta, :alloc_delta, 0)}

      {raw_out, next_state} ->
        {raw_out, next_state, 0}
    end
  end

  defp unwrap_state_alloc({:ok, next_state, alloc}) when is_integer(alloc),
    do: {next_state, alloc}

  defp unwrap_state_alloc(next_state), do: {next_state, 0}

  defp safe_release(release_fn, val) do
    try do
      release_fn.(val)
    catch
      _, _ -> :ok
    end

    :ok
  end

  defp release_cached_path_states(%__MODULE__{release_fn: nil}, _acc), do: :ok
  defp release_cached_path_states(_model, nil), do: :ok

  defp release_cached_path_states(%__MODULE__{release_fn: release_fn}, %{path_states: ps}) do
    Enum.each(ps, fn {path, st} ->
      if path != [], do: safe_release(release_fn, st)
    end)

    :ok
  end

  defp release_pending_states(%__MODULE__{release_fn: nil}, _ns, _accept_path), do: :ok

  defp release_pending_states(%__MODULE__{release_fn: release_fn}, node_states, accept_path) do
    keep_idx = List.last(accept_path)

    Enum.each(node_states, fn {idx, st} ->
      if idx != keep_idx, do: safe_release(release_fn, st)
    end)

    :ok
  end

  defp resolve_committed_state(model, node_states, accept_path, accepted_tokens) do
    # Walk from the deepest node in accept_path backwards to find the last cached state,
    # then step only the remaining un-evaluated tail tokens (0 for internal/predicted nodes,
    # at most 1 for an un-evaluated leaf).
    pairs = Enum.zip(accept_path, accepted_tokens)
    total = length(pairs)

    {start_pos, base_state} =
      pairs
      |> Enum.with_index()
      |> Enum.reverse()
      |> Enum.find_value({0, model.model_state}, fn {{node_idx, _tok}, pos} ->
        case Map.fetch(node_states, node_idx) do
          {:ok, st} -> {pos + 1, restore_branch_state(model, st)}
          :error -> nil
        end
      end)

    if start_pos >= total do
      {base_state, 0}
    else
      pairs
      |> Enum.drop(start_pos)
      |> Enum.reduce({base_state, 0}, fn {_node_idx, tok}, {ms, alloc} ->
        {_out, ms_next, step_alloc} = invoke_step_fn(model.step_fn, ms, tok)
        {ms_next, alloc + step_alloc}
      end)
    end
  end

  defp eval_branch_step(model, parent_entry, token_id, temperature, top_k) do
    branch_input = restore_branch_state(model, parent_entry)
    {raw_out, stepped_state, step_alloc} = invoke_step_fn(model.step_fn, branch_input, token_id)
    next_entry = capture_branch_snapshot(model, stepped_state)
    dist_len = expected_dist_len(model)

    sparse_top_k =
      case raw_out do
        {:top_k_probs, %Nx.Tensor{} = idx_t, %Nx.Tensor{} = val_t} ->
          zip_top_k_tensors!(idx_t, val_t)
          |> normalize_sparse_top_k_probs!(model.shortlist, dist_len, top_k)

        {:top_k_logits, %Nx.Tensor{} = idx_t, %Nx.Tensor{} = val_t} ->
          zip_top_k_tensors!(idx_t, val_t)
          |> normalize_sparse_top_k_logits!(model.shortlist, dist_len, temperature, top_k)

        {:top_k_probs, pairs} ->
          normalize_sparse_top_k_probs!(pairs, model.shortlist, dist_len, top_k)

        {:top_k_logits, pairs} ->
          normalize_sparse_top_k_logits!(pairs, model.shortlist, dist_len, temperature, top_k)

        {:probs, vals} ->
          vals
          |> normalize_prob_vec!(dist_len)
          |> extract_top_k_full(model.shortlist, top_k)

        {:logits, vals} ->
          vals
          |> softmax_vec!(dist_len, temperature)
          |> extract_top_k_full(model.shortlist, top_k)

        other ->
          logits_vec = if model.lm_head != nil, do: project_hidden(other, model), else: other

          logits_vec
          |> softmax_vec!(dist_len, temperature)
          |> extract_top_k_full(model.shortlist, top_k)
      end

    {sparse_top_k, next_entry, step_alloc}
  end

  defp zip_top_k_tensors!(%Nx.Tensor{type: {ik, _}} = idx_t, %Nx.Tensor{type: {vk, _}} = val_t)
       when ik in [:s, :u] and vk in [:f, :bf] do
    idxs = idx_t |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_flat_list()
    vals = val_t |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32) |> Nx.to_flat_list()

    if length(idxs) != length(vals) do
      raise ArgumentError,
            "NeuralDrafter.Model top_k tensor length mismatch: #{length(idxs)} indices vs #{length(vals)} values"
    end

    Enum.zip(idxs, vals)
  end

  defp zip_top_k_tensors!(idx_t, val_t) do
    raise ArgumentError,
          "NeuralDrafter.Model top_k tensors must be (integer indices, float values), got #{inspect(idx_t.type)} and #{inspect(val_t.type)}"
  end

  defp normalize_sparse_top_k_probs!(pairs, shortlist, dist_len, top_k) when is_list(pairs) do
    if pairs == [] do
      []
    else
      {validated_rev, sum} =
        Enum.reduce(pairs, {[], 0.0}, fn
          {id, p}, {acc, s} ->
            validate_dist_id!(id, dist_len, "top_k_probs")

            unless is_number(p) and p >= 0.0 do
              raise ArgumentError,
                    "NeuralDrafter.Model top_k_probs requires finite non-negative probabilities, got #{inspect(p)} for id #{id}"
            end

            f = p * 1.0
            if f > 0.0, do: {[{id, f} | acc], s + f}, else: {acc, s}

          other, _acc ->
            raise ArgumentError,
                  "NeuralDrafter.Model top_k_probs entries must be {id, prob}, got #{inspect(other)}"
        end)

      if sum <= 0.0 do
        raise ArgumentError,
              "NeuralDrafter.Model top_k_probs must contain positive probability mass"
      end

      validated_rev
      |> Enum.sort_by(fn {id, p} -> {p, -id} end, :desc)
      |> Enum.take(top_k)
      |> Enum.map(fn {id, p} ->
        full_tok = if shortlist != nil, do: Shortlist.to_full_id(shortlist, id), else: id
        {full_tok, p}
      end)
    end
  end

  defp normalize_sparse_top_k_logits!(pairs, shortlist, dist_len, temperature, top_k)
       when is_list(pairs) do
    if pairs == [] do
      []
    else
      scaled =
        Enum.map(pairs, fn
          {id, v} ->
            validate_dist_id!(id, dist_len, "top_k_logits")
            {id, safe_scale_logit!(v, temperature, "top_k_logits")}

          other ->
            raise ArgumentError,
                  "NeuralDrafter.Model top_k_logits entries must be {id, logit}, got #{inspect(other)}"
        end)

      max_v = scaled |> Enum.map(&elem(&1, 1)) |> Enum.max()
      exps = Enum.map(scaled, fn {id, v} -> {id, :math.exp(v - max_v)} end)
      sum = exps |> Enum.map(&elem(&1, 1)) |> Enum.sum()

      if not is_number(sum) or sum <= 0.0 do
        raise ArgumentError, "NeuralDrafter.Model top_k_logits produced non-positive softmax sum"
      end

      exps
      |> Enum.map(fn {id, e} -> {id, e / sum} end)
      |> Enum.sort_by(fn {id, p} -> {p, -id} end, :desc)
      |> Enum.take(top_k)
      |> Enum.map(fn {id, p} ->
        full_tok = if shortlist != nil, do: Shortlist.to_full_id(shortlist, id), else: id
        {full_tok, p}
      end)
    end
  end

  defp validate_dist_id!(id, dist_len, label) do
    unless is_integer(id) and id >= 0 and id < dist_len do
      raise ArgumentError,
            "NeuralDrafter.Model #{label} token id #{inspect(id)} out of range 0..#{dist_len - 1}"
    end

    :ok
  end

  defp safe_scale_logit!(v, temperature, label) do
    unless is_number(v) do
      raise ArgumentError,
            "NeuralDrafter.Model #{label} requires finite numeric logits, got #{inspect(v)}"
    end

    try do
      scaled = v * 1.0 / temperature
      _ = scaled - scaled
      scaled
    rescue
      ArithmeticError ->
        raise ArgumentError,
              "NeuralDrafter.Model #{label} logit #{inspect(v)} overflowed scaling by temperature #{temperature}"
    end
  end

  defp project_hidden(%Nx.Tensor{} = hidden, model) do
    head = model.short_lm_head || model.lm_head

    h_vec =
      case hidden.shape do
        {_h} -> hidden
        {1, h} -> Nx.reshape(hidden, {h})
        {1, 1, h} -> Nx.reshape(hidden, {h})
        other -> raise ArgumentError, "unexpected draft hidden shape #{inspect(other)}"
      end

    case head do
      %QuantizedWeight{} = qw -> Quantization.matmul(h_vec, qw)
      %Nx.Tensor{} = w -> Nx.dot(h_vec, [0], w, [1])
    end
  end

  defp expected_dist_len(%__MODULE__{shortlist: %Shortlist{size: s}}), do: s
  defp expected_dist_len(%__MODULE__{vocab_size: v}), do: v

  defp extract_top_k_full(probs_list, shortlist, top_k) do
    probs_list
    |> Enum.with_index()
    |> Enum.filter(fn {p, _idx} -> p > 0.0 end)
    |> Enum.sort_by(fn {p, idx} -> {p, -idx} end, :desc)
    |> Enum.take(top_k)
    |> Enum.map(fn {p, idx} ->
      full_tok = if shortlist != nil, do: Shortlist.to_full_id(shortlist, idx), else: idx
      {full_tok, p}
    end)
  end

  defp build_continuations(
         model,
         %VerifyTree{size: size} = tree,
         idx_to_path,
         node_states,
         path_top_k,
         temperature,
         top_k,
         branches
       ) do
    # Compute cumulative path mass for every node in the tree to rank leaf continuations.
    masses = compute_tree_masses(tree, idx_to_path, path_top_k)

    # Prefer leaf nodes (no children in tree) ranked by (depth > 0, mass, depth).
    candidates =
      0..(size - 1)
      |> Enum.filter(fn idx -> Map.get(tree.children, idx, []) == [] end)
      |> Enum.sort_by(
        fn idx ->
          depth = Enum.at(tree.depths, idx)
          {if(depth > 0, do: 1, else: 0), Map.fetch!(masses, idx), depth, -idx}
        end,
        :desc
      )
      |> Enum.take(max(branches, 1))

    {scored_rev, final_node_states, total_alloc} =
      Enum.reduce(candidates, {[], node_states, 0}, fn leaf_idx, {acc, ns, alloc_acc} ->
        accept_path = VerifyTree.ancestors(tree, leaf_idx)
        leaf_mass = Map.fetch!(masses, leaf_idx)

        {leaf_top_k, ns_next, step_alloc} =
          case Map.fetch(ns, leaf_idx) do
            {:ok, _st} ->
              path = Map.fetch!(idx_to_path, leaf_idx)

              case Map.fetch(path_top_k, path) do
                {:ok, tk} ->
                  {tk, ns, 0}

                :error ->
                  parent_idx = Enum.at(tree.parents, leaf_idx)
                  parent_st = Map.fetch!(ns, parent_idx)
                  tok = Enum.at(tree.tokens, leaf_idx)
                  {tk, st, da} = eval_branch_step(model, parent_st, tok, temperature, top_k)
                  {tk, Map.put(ns, leaf_idx, st), da}
              end

            :error ->
              parent_idx = Enum.at(tree.parents, leaf_idx)
              parent_st = Map.fetch!(ns, parent_idx)
              tok = Enum.at(tree.tokens, leaf_idx)
              {tk, st, da} = eval_branch_step(model, parent_st, tok, temperature, top_k)
              {tk, Map.put(ns, leaf_idx, st), da}
          end

        new_entries =
          leaf_top_k
          |> Enum.take(branches)
          |> Enum.map(fn {bonus_tok, p_bonus} ->
            {leaf_mass * p_bonus, accept_path, bonus_tok}
          end)

        {new_entries ++ acc, ns_next, alloc_acc + step_alloc}
      end)

    continuations =
      scored_rev
      |> Enum.sort_by(fn {score, path, tok} -> {score, length(path), -tok} end, :desc)
      |> Enum.map(fn {_score, path, tok} -> {path, tok} end)
      |> Enum.uniq()
      |> Enum.take(branches)

    {continuations, final_node_states, total_alloc}
  end

  defp compute_tree_masses(%VerifyTree{size: size} = tree, idx_to_path, path_top_k) do
    parents = List.to_tuple(tree.parents)
    tokens = List.to_tuple(tree.tokens)

    Enum.reduce(1..(size - 1)//1, %{0 => 1.0}, fn idx, acc ->
      p_idx = elem(parents, idx)
      p_mass = Map.fetch!(acc, p_idx)
      p_path = Map.fetch!(idx_to_path, p_idx)
      tok = elem(tokens, idx)

      tok_p =
        path_top_k
        |> Map.get(p_path, [])
        |> Enum.find_value(0.0, fn {t, p} -> if t == tok, do: p, else: nil end)

      Map.put(acc, idx, p_mass * tok_p)
    end)
  end

  # VerifyTree.from_mass expands distinct candidate tokens deterministically per
  # parent. The exact proposal distribution for each child node c is the one-hot
  # distribution at tree.tokens[c] (verified with draft_indexing: :child), which
  # preserves exact lossless target marginals across arbitrary branching trees
  # and shortlisted vocabularies.
  defp build_child_proposal_matrix(model, %VerifyTree{tokens: tokens}) do
    width = expected_dist_len(model)
    zero_row = List.duplicate(0.0, width)

    rows =
      tokens
      |> Enum.with_index()
      |> Enum.map(fn {tok, idx} ->
        if idx == 0 do
          zero_row
        else
          col =
            case model.shortlist do
              %Shortlist{} = sl ->
                {:ok, short_id} = Shortlist.to_short_id(sl, tok)
                short_id

              nil ->
                tok
            end

          List.replace_at(zero_row, col, 1.0)
        end
      end)

    Nx.tensor(rows, type: :f32)
  end

  defp softmax_vec!(vec, expected_len, temperature) do
    raw = to_flat_floats!(vec, expected_len)
    scaled = Enum.map(raw, &safe_scale_logit!(&1, temperature, "logits"))
    max_v = Enum.max(scaled)
    exps = Enum.map(scaled, &:math.exp(&1 - max_v))
    sum = Enum.sum(exps)

    if not is_number(sum) or sum <= 0.0 do
      raise ArgumentError, "NeuralDrafter.Model logits produced non-positive softmax sum"
    end

    Enum.map(exps, &(&1 / sum))
  end

  defp normalize_prob_vec!(vec, expected_len) do
    raw = to_flat_floats!(vec, expected_len)

    sum =
      Enum.reduce(raw, 0.0, fn v, acc ->
        if v < 0.0 do
          raise ArgumentError, "NeuralDrafter.Model probabilities must be >= 0, got #{inspect(v)}"
        end

        acc + v
      end)

    if not is_number(sum) or sum <= 0.0 do
      raise ArgumentError, "NeuralDrafter.Model probabilities must have positive sum"
    end

    Enum.map(raw, &(&1 / sum))
  end

  defp to_flat_floats!(%Nx.Tensor{} = tensor, expected_len) do
    list =
      tensor
      |> Nx.backend_copy(Nx.BinaryBackend)
      |> Nx.as_type(:f32)
      |> Nx.to_flat_list()

    if length(list) != expected_len do
      raise ArgumentError,
            "NeuralDrafter.Model expected distribution length #{expected_len}, got #{length(list)}"
    end

    Enum.map(list, fn v ->
      unless is_number(v) do
        raise ArgumentError,
              "NeuralDrafter.Model expected finite numeric tensor entries, got #{inspect(v)}"
      end

      v * 1.0
    end)
  end

  defp to_flat_floats!(list, expected_len) when is_list(list) do
    if length(list) != expected_len do
      raise ArgumentError,
            "NeuralDrafter.Model expected distribution length #{expected_len}, got #{length(list)}"
    end

    Enum.map(list, fn v ->
      unless is_number(v) do
        raise ArgumentError,
              "NeuralDrafter.Model expected finite numeric entries, got #{inspect(v)}"
      end

      v * 1.0
    end)
  end

  defp to_flat_floats!(other, _expected_len) do
    raise ArgumentError,
          "NeuralDrafter.Model expected distribution list or Nx.Tensor, got #{inspect(other)}"
  end

  defp resolve_vocab_size!(v, _lm_head, _shortlist) when is_integer(v) and v >= 1, do: v
  defp resolve_vocab_size!(nil, %Nx.Tensor{shape: {v, _}}, _sl), do: v
  defp resolve_vocab_size!(nil, %QuantizedWeight{shape: {v, _}}, _sl), do: v
  defp resolve_vocab_size!(nil, nil, %Shortlist{vocab_size: v}), do: v

  defp resolve_vocab_size!(other, _lm_head, _sl) do
    raise ArgumentError,
          "NeuralDrafter.Model.new/1 requires positive :vocab_size (or :lm_head / :shortlist), got #{inspect(other)}"
  end

  defp validate_optional_fn!(nil, _arity, _label), do: :ok

  defp validate_optional_fn!(fun, arity, label) do
    unless is_function(fun, arity) do
      raise ArgumentError,
            "NeuralDrafter.Model.new/1 #{label} must be nil or a function of arity #{arity}"
    end

    :ok
  end

  defp validate_pos_int!(val, label) do
    unless is_integer(val) and val >= 1 do
      raise ArgumentError, "#{label} must be a positive integer, got #{inspect(val)}"
    end

    val
  end

  defp validate_int_range!(val, lo, hi, label) do
    unless is_integer(val) and val >= lo and val <= hi do
      raise ArgumentError, "#{label} must be an integer in #{lo}..#{hi}, got #{inspect(val)}"
    end

    val
  end

  defp validate_unit_float!(val, label) do
    unless is_number(val) and val >= 0.0 and val <= 1.0 do
      raise ArgumentError, "#{label} must be a number in [0.0, 1.0], got #{inspect(val)}"
    end

    val * 1.0
  end

  defp validate_pos_float!(val, label) do
    unless is_number(val) and val > 0.0 do
      raise ArgumentError, "#{label} must be a positive number, got #{inspect(val)}"
    end

    val * 1.0
  end
end

defmodule DarkFlameMaster.Speculative.NeuralDrafter.PromptLookup do
  @moduledoc """
  Zero-dependency suffix-matching n-gram fallback adapter implementing
  `DarkFlameMaster.Speculative.NeuralDrafter` on top of
  `DarkFlameMaster.Speculative.PromptLookup`.
  """

  @behaviour DarkFlameMaster.Speculative.NeuralDrafter

  alias DarkFlameMaster.Speculative.{PromptLookup, VerifyTree}

  @enforce_keys [
    :context_tokens,
    :mode,
    :max_ngram,
    :min_ngram,
    :max_branches,
    :max_window,
    :draft_ahead_branches
  ]
  defstruct [
    :context_tokens,
    :mode,
    :max_ngram,
    :min_ngram,
    :max_branches,
    :max_window,
    :draft_ahead_branches
  ]

  @type t :: %__MODULE__{
          context_tokens: [non_neg_integer()],
          mode: :tree | :chain,
          max_ngram: pos_integer(),
          min_ngram: pos_integer(),
          max_branches: pos_integer(),
          max_window: pos_integer(),
          draft_ahead_branches: pos_integer()
        }

  @doc """
  Creates a new `%NeuralDrafter.PromptLookup{}` adapter initialized with the
  committed prefix `committed_context`.
  """
  @spec new([non_neg_integer()], keyword()) :: t()
  def new(committed_context \\ [], opts \\ [])
      when is_list(committed_context) and is_list(opts) do
    opts =
      Keyword.validate!(opts,
        mode: :tree,
        max_ngram: 4,
        min_ngram: 1,
        max_branches: 4,
        max_window: 4096,
        draft_ahead_branches: 1
      )

    unless opts[:mode] in [:tree, :chain] do
      raise ArgumentError,
            "NeuralDrafter.PromptLookup.new/2 :mode must be :tree or :chain, got #{inspect(opts[:mode])}"
    end

    %__MODULE__{
      context_tokens: tail_window(committed_context, opts[:max_window]),
      mode: opts[:mode],
      max_ngram: opts[:max_ngram],
      min_ngram: opts[:min_ngram],
      max_branches: opts[:max_branches],
      max_window: opts[:max_window],
      draft_ahead_branches: opts[:draft_ahead_branches]
    }
  end

  @impl true
  def draft(%__MODULE__{} = state, root_token, opts \\ [])
      when is_integer(root_token) and root_token >= 0 and is_list(opts) do
    max_nodes = Keyword.get(opts, :max_nodes, 16)
    max_depth = Keyword.get(opts, :max_depth, max_nodes - 1)
    branches = Keyword.get(opts, :draft_ahead_branches, state.draft_ahead_branches)
    search_ctx = state.context_tokens ++ [root_token]

    tree =
      case state.mode do
        :chain ->
          drafts =
            PromptLookup.draft_chain(search_ctx,
              max_ngram: state.max_ngram,
              min_ngram: state.min_ngram,
              draft_len: min(max_depth, max_nodes - 1),
              max_window: state.max_window
            )

          VerifyTree.from_chain(root_token, drafts)

        :tree ->
          PromptLookup.draft_tree(search_ctx,
            max_ngram: state.max_ngram,
            min_ngram: state.min_ngram,
            draft_len: min(max_depth, max_nodes - 1),
            max_nodes: max_nodes,
            max_branches: state.max_branches,
            max_window: state.max_window
          )
      end

    continuations = predict_lookup_continuations(state, tree, branches)

    {:ok, %{tree: tree, draft_probs: nil, shortlist: nil, continuations: continuations}, state}
  end

  @impl true
  def commit_path(%__MODULE__{} = state, _accept_path, accepted_tokens)
      when is_list(accepted_tokens) do
    {:ok,
     %{
       state
       | context_tokens: tail_window(state.context_tokens ++ accepted_tokens, state.max_window)
     }}
  end

  @impl true
  def advance(%__MODULE__{} = state, committed_tokens) when is_list(committed_tokens) do
    {:ok,
     %{
       state
       | context_tokens: tail_window(state.context_tokens ++ committed_tokens, state.max_window)
     }}
  end

  defp predict_lookup_continuations(_state, %VerifyTree{size: 1}, _branches), do: []

  defp predict_lookup_continuations(state, %VerifyTree{size: size} = tree, branches) do
    0..(size - 1)
    |> Enum.filter(fn idx -> Map.get(tree.children, idx, []) == [] end)
    |> Enum.sort_by(fn idx -> {Enum.at(tree.depths, idx), -idx} end, :desc)
    |> Enum.reduce_while([], fn leaf_idx, acc ->
      if length(acc) >= branches do
        {:halt, acc}
      else
        path = VerifyTree.ancestors(tree, leaf_idx)
        leaf_ctx = state.context_tokens ++ VerifyTree.path_tokens(tree, path)

        case PromptLookup.draft_chain(leaf_ctx,
               max_ngram: state.max_ngram,
               min_ngram: state.min_ngram,
               draft_len: 1,
               max_window: state.max_window
             ) do
          [bonus_tok] -> {:cont, [{path, bonus_tok} | acc]}
          [] -> {:cont, acc}
        end
      end
    end)
    |> Enum.reverse()
  end

  defp tail_window(tokens, max_window) do
    len = length(tokens)
    if len > max_window, do: Enum.drop(tokens, len - max_window), else: tokens
  end
end
