defmodule DarkFlameMaster.Speculative.NeuralDrafter.Transformer do
  @moduledoc """
  Compiled GPU Transformer drafter with branch-local KV snapshot/rollback and
  sparse GPU top-k logit handoff for `DarkFlameMaster.Speculative.NeuralDrafter`.

  ## Branch-Local KV Ownership Contract

  Each drafter state separates KV storage into two distinct layers:

    1. **Immutable Committed Prefix** (`committed_kv`, length `committed_pos`,
       shape `{1, max_seq + max_delta, num_kv_heads, head_dim}` per layer in `:bshd`
       layout): strictly read-only during multi-branch tree expansion (`draft/3`)
       and draft-ahead forks (`fork/1`). Never mutated or donated by any branch.
    2. **Branch-Private Delta Snapshot** (`delta_kv`, shape
       `{1, max_delta, num_kv_heads, head_dim}` per layer + `branch_depth`):
       holds only the `0..max_delta` draft K/V slots along the active root-to-node
       path. Stepping a child node overlays `delta_kv` onto a scratch view of
       `committed_kv` at `committed_pos`, executes causal GQA + SwiGLU + shortlisted
       `lm_head` + GPU `Nx.top_k`, and writes only the new token's K/V slice into
       a fresh immutable `next_delta_kv`.

  Sibling branches share the exact immutable parent snapshot without ever mutating
  parent or committed KV tensors in place. On `commit_path/3`, accepted branch
  deltas are written into `committed_kv` at `committed_pos` via a single native
  `put_slice_nd` kernel without recomputing accepted prefix tokens (donating
  `committed_kv` in place for primary commits and copying on speculative forks so
  draft-ahead cache misses leave parent KV untouched).
  """

  alias DarkFlameMaster.{Attention, Backend, GPU, NN, Quantization, QuantizedWeight}
  alias DarkFlameMaster.Speculative.{NeuralDrafter, Shortlist}

  @default_eps 1.0e-6

  @enforce_keys [
    :config,
    :weights,
    :shortlist,
    :effective_lm_head,
    :backend,
    :step_fn,
    :commit_inplace_fn,
    :commit_copy_fn,
    :state
  ]
  defstruct [
    :config,
    :weights,
    :shortlist,
    :effective_lm_head,
    :backend,
    :step_fn,
    :commit_inplace_fn,
    :commit_copy_fn,
    :state
  ]

  @type config :: %{
          vocab_size: pos_integer(),
          hidden_size: pos_integer(),
          intermediate_size: pos_integer(),
          num_layers: pos_integer(),
          num_heads: pos_integer(),
          num_kv_heads: pos_integer(),
          head_dim: pos_integer(),
          rotary_dim: non_neg_integer(),
          max_seq: pos_integer(),
          max_delta: pos_integer(),
          top_k: pos_integer(),
          dtype: Nx.Type.t(),
          eps: float()
        }

  @type kv_pair :: {Nx.Tensor.t(), Nx.Tensor.t()}

  @type branch_snapshot :: %{
          depth: non_neg_integer(),
          deltas: tuple()
        }

  @type runtime_state :: %{
          committed_pos: non_neg_integer(),
          committed_kv: tuple(),
          depth: non_neg_integer(),
          deltas: tuple(),
          forked?: boolean()
        }

  @type t :: %__MODULE__{
          config: config(),
          weights: map(),
          shortlist: Shortlist.t() | nil,
          effective_lm_head: Nx.Tensor.t() | QuantizedWeight.t(),
          backend: term(),
          step_fn: function(),
          commit_inplace_fn: function(),
          commit_copy_fn: function(),
          state: runtime_state()
        }

  @doc """
  Initializes deterministic weights for a small causal Transformer drafter
  matching `config` on `backend` (default `{DarkFlameMaster.Backend, device: :gpu}`).
  """
  @spec init_weights(map(), keyword()) :: map()
  def init_weights(config, opts \\ []) when is_map(config) and is_list(opts) do
    cfg = normalize_config!(config)
    seed = Keyword.get(opts, :seed, 42)
    backend = Keyword.get(opts, :backend, {Backend, device: :gpu})
    dtype = cfg.dtype
    d = cfg.hidden_size
    inter = cfg.intermediate_size
    q_dim = cfg.num_heads * cfg.head_dim
    kv_dim = cfg.num_kv_heads * cfg.head_dim
    v = cfg.vocab_size

    to_dev = fn t -> Nx.backend_transfer(t, backend) end

    layers =
      for l <- 0..(cfg.num_layers - 1) do
        base = seed * 100 + l * 16

        %{
          attn_norm: Nx.broadcast(Nx.tensor(1.0, type: dtype), {d}) |> to_dev.(),
          w_q: det_tensor({q_dim, d}, dtype, base + 1, 0.20) |> to_dev.(),
          w_k: det_tensor({kv_dim, d}, dtype, base + 2, 0.20) |> to_dev.(),
          w_v: det_tensor({kv_dim, d}, dtype, base + 3, 0.20) |> to_dev.(),
          w_o: det_tensor({d, q_dim}, dtype, base + 4, 0.20) |> to_dev.(),
          mlp_norm: Nx.broadcast(Nx.tensor(1.0, type: dtype), {d}) |> to_dev.(),
          w_gate_up: det_tensor({2 * inter, d}, dtype, base + 5, 0.20) |> to_dev.(),
          w_down: det_tensor({d, inter}, dtype, base + 7, 0.20) |> to_dev.()
        }
      end

    %{
      embed: det_tensor({v, d}, dtype, seed * 100 + 901, 0.35) |> to_dev.(),
      final_norm: Nx.broadcast(Nx.tensor(1.0, type: dtype), {d}) |> to_dev.(),
      lm_head: det_tensor({v, d}, dtype, seed * 100 + 902, 0.35) |> to_dev.(),
      layers: layers
    }
  end

  @doc """
  Compiles a GPU Transformer drafter and allocates its initial immutable committed
  KV prefix and zeroed branch-private delta buffers.

  ## Options

    * `:weights` - model weights map (generated via `init_weights/2` if omitted)
    * `:shortlist` - optional `%Shortlist{}` to pre-gather `{S, H}` `lm_head` rows
    * `:device` - `:gpu` (default) or `:cpu`
    * `:device_id` - GPU device ID (default `0`)
    * `:metal4_native` - enable native Metal 4 plan execution (default `true` on `:gpu`)
    * `:seed` - weight seed when `:weights` is omitted (default `42`)
  """
  @spec compile(map(), keyword()) :: t()
  def compile(config, opts \\ []) when is_map(config) and is_list(opts) do
    opts =
      Keyword.validate!(opts,
        weights: nil,
        shortlist: nil,
        device: :gpu,
        device_id: 0,
        metal4_native: nil,
        seed: 42
      )

    cfg = normalize_config!(config)
    device = opts[:device]
    device_id = opts[:device_id]

    backend =
      if device == :gpu,
        do: {Backend, device: :gpu, device_id: device_id},
        else: Nx.BinaryBackend

    metal4_native? =
      case opts[:metal4_native] do
        nil -> device == :gpu
        bool when is_boolean(bool) -> bool
      end

    shortlist = opts[:shortlist]

    if shortlist != nil do
      unless match?(%Shortlist{}, shortlist) and shortlist.vocab_size == cfg.vocab_size do
        raise ArgumentError,
              "NeuralDrafter.Transformer.compile/2 :shortlist vocab_size must match config vocab_size #{cfg.vocab_size}"
      end
    end

    weights =
      (opts[:weights] || init_weights(cfg, seed: opts[:seed], backend: backend))
      |> normalize_layer_weights(backend)

    effective_lm_head =
      if shortlist != nil do
        weights.lm_head
        |> Nx.backend_copy(Nx.BinaryBackend)
        |> Shortlist.gather_rows(shortlist)
        |> Nx.backend_transfer(backend)
      else
        weights.lm_head
      end

    out_vocab = elem(effective_lm_head.shape, 0)
    eff_top_k = min(cfg.top_k, out_vocab)
    cfg = %{cfg | top_k: eff_top_k}

    kv_cap = cfg.max_seq + cfg.max_delta
    c_kv_tmpl = Nx.template({1, kv_cap, cfg.num_kv_heads, cfg.head_dim}, cfg.dtype)
    d_kv_tmpl = Nx.template({1, cfg.max_delta, cfg.num_kv_heads, cfg.head_dim}, cfg.dtype)

    c_kv_tmpls =
      List.duplicate({c_kv_tmpl, c_kv_tmpl}, cfg.num_layers) |> List.to_tuple()

    c_kv_don_tmpls =
      List.duplicate({Nx.donatable(c_kv_tmpl), Nx.donatable(c_kv_tmpl)}, cfg.num_layers)
      |> List.to_tuple()

    d_kv_tmpls =
      List.duplicate({d_kv_tmpl, d_kv_tmpl}, cfg.num_layers) |> List.to_tuple()

    weights_tmpl = weights_to_template(weights, effective_lm_head)

    compile_opts =
      if device == :gpu do
        [device: :gpu, device_id: device_id, sync: false, metal4_native: metal4_native?]
      else
        [device: :cpu]
      end

    step_fn =
      DarkFlameMaster.compile(
        fn tok_id, base_pos, branch_depth, committed_kv, delta_kv, w ->
          transformer_branch_step(tok_id, base_pos, branch_depth, committed_kv, delta_kv, w, cfg)
        end,
        [
          Nx.template({1}, :s64),
          Nx.template({}, :s64),
          Nx.template({}, :s64),
          c_kv_tmpls,
          d_kv_tmpls,
          weights_tmpl
        ],
        compile_opts
      )

    commit_graph = fn committed_kv, delta_kv, base_pos ->
      Enum.zip(Tuple.to_list(committed_kv), Tuple.to_list(delta_kv))
      |> Enum.map(fn {{ck, cv}, {dk, dv}} ->
        {
          Nx.put_slice(ck, [0, base_pos, 0, 0], dk),
          Nx.put_slice(cv, [0, base_pos, 0, 0], dv)
        }
      end)
      |> List.to_tuple()
    end

    commit_inplace_fn =
      DarkFlameMaster.compile(
        commit_graph,
        [c_kv_don_tmpls, d_kv_tmpls, Nx.template({}, :s64)],
        compile_opts
      )

    commit_copy_fn =
      DarkFlameMaster.compile(
        commit_graph,
        [c_kv_tmpls, d_kv_tmpls, Nx.template({}, :s64)],
        compile_opts
      )

    init_committed =
      for _ <- 1..cfg.num_layers do
        {zeros_on(backend, {1, kv_cap, cfg.num_kv_heads, cfg.head_dim}, cfg.dtype),
         zeros_on(backend, {1, kv_cap, cfg.num_kv_heads, cfg.head_dim}, cfg.dtype)}
      end
      |> List.to_tuple()

    init_deltas = empty_deltas(cfg, backend)

    %__MODULE__{
      config: cfg,
      weights: weights,
      shortlist: shortlist,
      effective_lm_head: effective_lm_head,
      backend: backend,
      step_fn: step_fn,
      commit_inplace_fn: commit_inplace_fn,
      commit_copy_fn: commit_copy_fn,
      state: %{
        committed_pos: 0,
        committed_kv: init_committed,
        depth: 0,
        deltas: init_deltas,
        forked?: false
      }
    }
  end

  @doc """
  Advances the drafter's committed KV prefix over `prompt_tokens`.
  """
  @spec prefill(t(), [non_neg_integer()]) :: t()
  def prefill(%__MODULE__{} = tr, []), do: tr

  def prefill(%__MODULE__{} = tr, prompt_tokens) when is_list(prompt_tokens) do
    {:ok, next_state, _alloc} = advance_runtime_state(tr, tr.state, prompt_tokens)
    %{tr | state: next_state}
  end

  @doc """
  Wraps `tr` into a `{DarkFlameMaster.Speculative.NeuralDrafter.Model, model}` pair
  with explicit branch-local `:snapshot_fn` / `:restore_fn` callbacks, sparse GPU
  top-k logit handoff, zero-recompute `:commit_fn`, and non-mutating `:fork_fn`.
  """
  @spec to_drafter(t(), keyword()) :: {module(), NeuralDrafter.Model.t()}
  def to_drafter(%__MODULE__{} = tr, opts \\ []) when is_list(opts) do
    runtime_weights = runtime_weights_map(tr.weights, tr.effective_lm_head)

    step_cb = fn rt_state, token_id ->
      run_branch_step(tr, runtime_weights, rt_state, token_id)
    end

    snapshot_cb = fn rt_state ->
      %{depth: rt_state.depth, deltas: rt_state.deltas}
    end

    restore_cb = fn committed_state, %{depth: depth, deltas: deltas} ->
      %{
        committed_pos: committed_state.committed_pos,
        committed_kv: committed_state.committed_kv,
        depth: depth,
        deltas: deltas,
        forked?: committed_state.forked?
      }
    end

    commit_cb = fn committed_state, node_states, accept_path, accepted_tokens ->
      commit_runtime_path(
        tr,
        runtime_weights,
        committed_state,
        node_states,
        accept_path,
        accepted_tokens
      )
    end

    advance_cb = fn committed_state, tokens ->
      advance_runtime_state(tr, committed_state, tokens)
    end

    fork_cb = fn committed_state ->
      %{committed_state | forked?: true}
    end

    base_opts = [
      step_fn: step_cb,
      model_state: tr.state,
      vocab_size: tr.config.vocab_size,
      shortlist: tr.shortlist,
      snapshot_fn: snapshot_cb,
      restore_fn: restore_cb,
      commit_fn: commit_cb,
      advance_fn: advance_cb,
      fork_fn: fork_cb,
      top_k: tr.config.top_k,
      max_nodes: min(tr.config.max_delta + 1, 16),
      max_depth: tr.config.max_delta
    ]

    NeuralDrafter.from_model(Keyword.merge(base_opts, opts))
  end

  ## Compiled Graph Definition

  defp transformer_branch_step(tok_id, base_pos, branch_depth, committed_kv, delta_kv, w, cfg) do
    pos = Nx.add(base_pos, branch_depth)
    kv_cap = cfg.max_seq + cfg.max_delta
    h_q = cfg.num_heads
    h_kv = cfg.num_kv_heads
    dh = cfg.head_dim

    h0 = Nx.take(w.embed, tok_id, axis: 0)

    {h_out, next_deltas_rev} =
      Enum.zip([Tuple.to_list(w.layers), Tuple.to_list(committed_kv), Tuple.to_list(delta_kv)])
      |> Enum.reduce({h0, []}, fn {lw, {ck, cv}, {dk, dv}}, {h, d_acc} ->
        h_norm = NN.rms_norm_ex(h, lw.attn_norm, eps: cfg.eps)

        q = linear_proj(h_norm, lw.w_q) |> Nx.reshape({1, 1, h_q, dh})
        k = linear_proj(h_norm, lw.w_k) |> Nx.reshape({1, 1, h_kv, dh})
        v = linear_proj(h_norm, lw.w_v) |> Nx.reshape({1, 1, h_kv, dh})

        # Overlay branch-private deltas onto a scratch view of read-only committed_kv.
        kc_work = Nx.put_slice(ck, [0, base_pos, 0, 0], dk)
        vc_work = Nx.put_slice(cv, [0, base_pos, 0, 0], dv)

        {q_rot, kc_after, vc_after} =
          Attention.qkv_post_ex(q, k, v, kc_work, vc_work,
            num_heads: h_q,
            rotary_dim: cfg.rotary_dim,
            pos: pos,
            q_layout: :bshd,
            kv_layout: :bshd
          )

        attn_y =
          Attention.flash_gqa(q_rot, kc_after, vc_after, pos, nil,
            causal: true,
            q_layout: :bshd,
            kv_layout: :bshd
          )

        h1 = Nx.add(h, linear_proj(Nx.reshape(attn_y, {1, h_q * dh}), lw.w_o))

        h1_norm = NN.rms_norm_ex(h1, lw.mlp_norm, eps: cfg.eps)
        gate_up = linear_proj(h1_norm, lw.w_gate_up)
        gate = Nx.slice_along_axis(gate_up, 0, cfg.intermediate_size, axis: 1)
        up = Nx.slice_along_axis(gate_up, cfg.intermediate_size, cfg.intermediate_size, axis: 1)
        mlp_mid = Nx.multiply(Nx.multiply(gate, Nx.sigmoid(gate)), up)
        h2 = Nx.add(h1, linear_proj(mlp_mid, lw.w_down))

        # Extract the newly written rotated K/V slot at `pos` into next branch delta.
        pos_1d = Nx.reshape(pos, {1})

        k_slot =
          kc_after
          |> Nx.reshape({kv_cap, h_kv, dh})
          |> Nx.take(pos_1d, axis: 0)
          |> Nx.reshape({1, 1, h_kv, dh})

        v_slot =
          vc_after
          |> Nx.reshape({kv_cap, h_kv, dh})
          |> Nx.take(pos_1d, axis: 0)
          |> Nx.reshape({1, 1, h_kv, dh})

        next_dk = Nx.put_slice(dk, [0, branch_depth, 0, 0], k_slot)
        next_dv = Nx.put_slice(dv, [0, branch_depth, 0, 0], v_slot)

        {h2, [{next_dk, next_dv} | d_acc]}
      end)

    h_final = NN.rms_norm_ex(h_out, w.final_norm, eps: cfg.eps)
    logits = linear_proj(h_final, w.lm_head) |> Nx.as_type(:f32)
    {top_vals, top_idx} = Nx.top_k(logits, k: cfg.top_k)

    {
      Nx.reshape(top_idx, {cfg.top_k}),
      Nx.reshape(top_vals, {cfg.top_k}),
      next_deltas_rev |> Enum.reverse() |> List.to_tuple()
    }
  end

  defp linear_proj(x, %QuantizedWeight{} = qw), do: Quantization.matmul(x, qw)
  defp linear_proj(x, %Nx.Tensor{} = w), do: Nx.dot(x, [1], w, [1])

  ## Runtime Execution Helpers

  defp run_branch_step(%__MODULE__{config: cfg, backend: backend} = tr, w, rt_state, token_id) do
    if rt_state.depth >= cfg.max_delta do
      raise ArgumentError,
            "NeuralDrafter.Transformer branch depth #{rt_state.depth} reached max_delta=#{cfg.max_delta}"
    end

    if rt_state.committed_pos + rt_state.depth >= cfg.max_seq do
      raise ArgumentError,
            "NeuralDrafter.Transformer sequence position #{rt_state.committed_pos + rt_state.depth} exceeds max_seq=#{cfg.max_seq}"
    end

    alloc0 = gpu_alloc_seq(backend)

    tok_t = Nx.tensor([token_id], type: :s64) |> transfer_if_gpu(backend)
    base_pos_t = Nx.tensor(rt_state.committed_pos, type: :s64) |> transfer_if_gpu(backend)
    depth_t = Nx.tensor(rt_state.depth, type: :s64) |> transfer_if_gpu(backend)

    {top_idx, top_vals, next_deltas} =
      tr.step_fn.(tok_t, base_pos_t, depth_t, rt_state.committed_kv, rt_state.deltas, w)

    alloc1 = gpu_alloc_seq(backend)

    next_state = %{
      rt_state
      | depth: rt_state.depth + 1,
        deltas: next_deltas
    }

    {{:top_k_logits, top_idx, top_vals}, next_state, %{alloc_delta: alloc1 - alloc0}}
  end

  defp commit_runtime_path(
         %__MODULE__{config: cfg, backend: backend} = tr,
         w,
         committed_state,
         node_states,
         accept_path,
         accepted_tokens
       ) do
    accept_len = length(accept_path)

    if committed_state.committed_pos + accept_len > cfg.max_seq do
      raise ArgumentError,
            "NeuralDrafter.Transformer commit range exceeds max_seq=#{cfg.max_seq}"
    end

    pairs = Enum.zip(accept_path, accepted_tokens)
    total = length(pairs)

    {start_pos, base_snap} =
      pairs
      |> Enum.with_index()
      |> Enum.reverse()
      |> Enum.find_value({0, %{depth: 0, deltas: committed_state.deltas}}, fn {{node_idx, _tok},
                                                                               pos} ->
        case Map.fetch(node_states, node_idx) do
          {:ok, snap} -> {pos + 1, snap}
          :error -> nil
        end
      end)

    {final_rt, tail_alloc} =
      if start_pos >= total do
        {%{committed_state | depth: base_snap.depth, deltas: base_snap.deltas}, 0}
      else
        init_rt = %{committed_state | depth: base_snap.depth, deltas: base_snap.deltas}

        pairs
        |> Enum.drop(start_pos)
        |> Enum.reduce({init_rt, 0}, fn {_node_idx, tok}, {st, a_acc} ->
          {_out, st_next, %{alloc_delta: da}} = run_branch_step(tr, w, st, tok)
          {st_next, a_acc + da}
        end)
      end

    alloc0 = gpu_alloc_seq(backend)
    base_pos_t = Nx.tensor(committed_state.committed_pos, type: :s64) |> transfer_if_gpu(backend)

    next_committed_kv =
      if committed_state.forked? do
        tr.commit_copy_fn.(committed_state.committed_kv, final_rt.deltas, base_pos_t)
      else
        don_committed =
          committed_state.committed_kv
          |> Tuple.to_list()
          |> Enum.map(fn {ck, cv} ->
            {Nx.donatable(ck), Nx.donatable(cv)}
          end)
          |> List.to_tuple()

        tr.commit_inplace_fn.(don_committed, final_rt.deltas, base_pos_t)
      end

    fresh_deltas = empty_deltas(cfg, backend)
    alloc1 = gpu_alloc_seq(backend)

    next_committed_state = %{
      committed_pos: committed_state.committed_pos + accept_len,
      committed_kv: next_committed_kv,
      depth: 0,
      deltas: fresh_deltas,
      forked?: false
    }

    {:ok, next_committed_state, tail_alloc + (alloc1 - alloc0)}
  end

  defp advance_runtime_state(%__MODULE__{config: cfg} = tr, committed_state, tokens) do
    w = runtime_weights_map(tr.weights, tr.effective_lm_head)
    chunks = Enum.chunk_every(tokens, cfg.max_delta)

    Enum.reduce(chunks, {:ok, committed_state, 0}, fn chunk, {:ok, st, alloc_acc} ->
      {rt_after, step_alloc} =
        Enum.reduce(chunk, {st, 0}, fn tok, {cur, a} ->
          {_out, nxt, %{alloc_delta: da}} = run_branch_step(tr, w, cur, tok)
          {nxt, a + da}
        end)

      fake_path = Enum.to_list(0..(length(chunk) - 1))
      last_idx = List.last(fake_path)
      node_states = %{last_idx => %{depth: rt_after.depth, deltas: rt_after.deltas}}

      {:ok, st_committed, commit_alloc} =
        commit_runtime_path(tr, w, st, node_states, fake_path, chunk)

      {:ok, st_committed, alloc_acc + step_alloc + commit_alloc}
    end)
  end

  ## Normalization & Tensor Helpers

  defp normalize_config!(cfg) do
    vocab_size = fetch_pos_int!(cfg, :vocab_size)
    hidden_size = fetch_pos_int!(cfg, :hidden_size)
    intermediate_size = Map.get(cfg, :intermediate_size, hidden_size * 2)
    num_layers = Map.get(cfg, :num_layers, 1)
    num_heads = Map.get(cfg, :num_heads, 2)
    num_kv_heads = Map.get(cfg, :num_kv_heads, num_heads)
    head_dim = Map.get(cfg, :head_dim, div(hidden_size, num_heads))
    rotary_dim = Map.get(cfg, :rotary_dim, div(head_dim, 2))
    max_seq = Map.get(cfg, :max_seq, 128)
    max_delta = Map.get(cfg, :max_delta, 16)
    top_k = Map.get(cfg, :top_k, 4)
    dtype = Nx.Type.normalize!(Map.get(cfg, :dtype, :bf16))
    eps = Map.get(cfg, :eps, @default_eps) * 1.0

    unless dtype in [{:bf, 16}, {:f, 16}, {:f, 32}] do
      raise ArgumentError,
            "NeuralDrafter.Transformer :dtype must be :bf16, :f16, or :f32, got #{inspect(dtype)}"
    end

    unless num_layers >= 1 and num_heads >= 1 and num_kv_heads >= 1 and
             rem(num_heads, num_kv_heads) == 0 and head_dim >= 2 and
             max_delta >= 1 and max_delta <= 32 and top_k >= 1 and top_k <= 64 do
      raise ArgumentError, "NeuralDrafter.Transformer invalid geometry in config #{inspect(cfg)}"
    end

    %{
      vocab_size: vocab_size,
      hidden_size: hidden_size,
      intermediate_size: intermediate_size,
      num_layers: num_layers,
      num_heads: num_heads,
      num_kv_heads: num_kv_heads,
      head_dim: head_dim,
      rotary_dim: rotary_dim,
      max_seq: max_seq,
      max_delta: max_delta,
      top_k: top_k,
      dtype: dtype,
      eps: eps
    }
  end

  defp fetch_pos_int!(map, key) do
    case Map.fetch(map, key) do
      {:ok, v} when is_integer(v) and v >= 1 ->
        v

      other ->
        raise ArgumentError,
              "NeuralDrafter.Transformer requires positive integer #{inspect(key)}, got #{inspect(other)}"
    end
  end

  defp runtime_weights_map(weights, effective_lm_head) do
    layers = if is_tuple(weights.layers), do: weights.layers, else: List.to_tuple(weights.layers)

    %{
      embed: weights.embed,
      final_norm: weights.final_norm,
      lm_head: effective_lm_head,
      layers: layers
    }
  end

  defp normalize_layer_weights(weights, backend) do
    layers_list =
      if is_tuple(weights.layers), do: Tuple.to_list(weights.layers), else: weights.layers

    norm_layers =
      Enum.map(layers_list, fn lw ->
        if Map.has_key?(lw, :w_gate_up) do
          lw
        else
          w_gu = concat_gate_up_rows(lw.w_gate, lw.w_up, backend)

          lw
          |> Map.drop([:w_gate, :w_up])
          |> Map.put(:w_gate_up, w_gu)
        end
      end)

    %{weights | layers: norm_layers}
  end

  defp concat_gate_up_rows(%QuantizedWeight{} = wg, %QuantizedWeight{} = wu, backend) do
    unless wg.bits == wu.bits and wg.group_size == wu.group_size and wg.mode == wu.mode and
             wg.type == wu.type and elem(wg.shape, 1) == elem(wu.shape, 1) do
      raise ArgumentError,
            "NeuralDrafter.Transformer w_gate and w_up QuantizedWeight configs must match"
    end

    packed =
      Nx.concatenate(
        [
          Nx.backend_copy(wg.packed, Nx.BinaryBackend),
          Nx.backend_copy(wu.packed, Nx.BinaryBackend)
        ],
        axis: 0
      )
      |> transfer_if_gpu(backend)

    scales =
      Nx.concatenate(
        [
          Nx.backend_copy(wg.scales, Nx.BinaryBackend),
          Nx.backend_copy(wu.scales, Nx.BinaryBackend)
        ],
        axis: 0
      )
      |> transfer_if_gpu(backend)

    biases =
      if wg.biases != nil do
        Nx.concatenate(
          [
            Nx.backend_copy(wg.biases, Nx.BinaryBackend),
            Nx.backend_copy(wu.biases, Nx.BinaryBackend)
          ],
          axis: 0
        )
        |> transfer_if_gpu(backend)
      else
        nil
      end

    {ng, k} = wg.shape
    {nu, _} = wu.shape
    %{wg | packed: packed, scales: scales, biases: biases, shape: {ng + nu, k}}
  end

  defp concat_gate_up_rows(%Nx.Tensor{} = wg, %Nx.Tensor{} = wu, backend) do
    Nx.concatenate(
      [
        Nx.backend_copy(wg, Nx.BinaryBackend),
        Nx.backend_copy(wu, Nx.BinaryBackend)
      ],
      axis: 0
    )
    |> transfer_if_gpu(backend)
  end

  defp weights_to_template(weights, effective_lm_head) do
    layers_list =
      if is_tuple(weights.layers), do: Tuple.to_list(weights.layers), else: weights.layers

    %{
      embed: Nx.to_template(weights.embed),
      final_norm: Nx.to_template(weights.final_norm),
      lm_head: Nx.to_template(effective_lm_head),
      layers:
        layers_list
        |> Enum.map(fn lw ->
          Map.new(lw, fn {k, v} -> {k, Nx.to_template(v)} end)
        end)
        |> List.to_tuple()
    }
  end

  defp empty_deltas(cfg, backend) do
    for _ <- 1..cfg.num_layers do
      {zeros_on(backend, {1, cfg.max_delta, cfg.num_kv_heads, cfg.head_dim}, cfg.dtype),
       zeros_on(backend, {1, cfg.max_delta, cfg.num_kv_heads, cfg.head_dim}, cfg.dtype)}
    end
    |> List.to_tuple()
  end

  defp zeros_on(backend, shape, dtype) do
    Nx.broadcast(Nx.tensor(0.0, type: dtype, backend: Nx.BinaryBackend), shape)
    |> transfer_if_gpu(backend)
  end

  defp transfer_if_gpu(t, {Backend, _opts} = backend), do: Nx.backend_transfer(t, backend)
  defp transfer_if_gpu(t, _cpu_backend), do: t

  defp gpu_alloc_seq({Backend, opts}) do
    case GPU.memory_info(opts) do
      {:ok, %{alloc_seq: seq}} -> seq
      _ -> 0
    end
  end

  defp gpu_alloc_seq(_), do: 0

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
end
