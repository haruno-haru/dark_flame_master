defmodule DarkFlameMaster.NN do
  @moduledoc """
  Neural network primitives with native Metal 4 kernels and pure `Nx` fallbacks.

  Every operation works eagerly on `Nx.BinaryBackend` and `DarkFlameMaster.Backend`,
  as well as inside `Nx.defn` (including semi-dynamic compilation with `DarkFlameMaster.dyn/3`).
  """

  import Nx.Defn, only: [deftransform: 2]

  alias DarkFlameMaster.CustomKernel.Builtin

  @float_types [{:bf, 16}, {:f, 16}, {:f, 32}]

  @doc """
  Causal depthwise 1D convolution with an in-place rolling state cache.

  ## Shapes

    * `x` - `{B, T, C}` (`:bf16`, `:f16`, or `:f32`)
    * `weight` - `{C, K}` or `{C, K, 1}` matching `x.type`, with `1 <= K <= 8`
      (tap `0` is oldest `t - (K - 1) * dilation`, tap `K - 1` is current `t`)
    * `state` - `{B, (K - 1) * dilation, C}` matching `x.type` (donated in-place when unique)

  ## Options

    * `:dilation` - positive integer dilation factor (default `1`)
    * `:activation` - `nil` (default) or `:silu`
    * `:bias` - optional `{C}` tensor matching `x.type`
    * `:mask` - optional `{B, T}` `:u8` mask (`0` freezes rolling state and writes zero output)
    * `:tree_parents` - optional `{T}` `:s32` ancestor-index tensor (`1 <= T <= 32`,
      `parents[0] = -1`, `parents[i] in -1..(i-1)`). Mutually exclusive with `:mask`.
      When provided, `state` is strictly read-only (never mutated or donated) and the
      function returns only `y` (`{B, T, C}`).
    * `:round_conv` - when `activation: :silu`, rounds pre-activation conv output to `x.type`
      before SiLU (default `true`)

  Returns `{y, new_state}` with shapes `{B, T, C}` and `{B, (K - 1) * dilation, C}`, or
  only `y` (`{B, T, C}`) when `:tree_parents` is provided.
  """
  deftransform causal_depthwise_conv1d(x, weight, state, opts \\ []) do
    do_causal_depthwise_conv1d(x, weight, state, opts)
  end

  @doc """
  Commits an accepted speculative tree path into a rolling depthwise conv1d state buffer
  strictly in-place without recomputing convolution outputs.

  ## Shapes

    * `x` - `{B, T, C}` (`:bf16`, `:f16`, or `:f32`, `T >= 1`)
    * `state` - `{B, S, C}` matching `x.type` (`0 <= S <= 1024`, donated in-place when unique)
    * `path_with_len` - `{1 + max_accept}` `:s32` tensor (`1 <= max_accept <= 32`) holding
      `[accept_len, path_0, ..., path_{max_accept - 1}]` with `0 <= accept_len <= max_accept`
      and node indices `path_j` clamped to `0..(T - 1)`. When `accept_len == 0`, `state` is
      left unchanged.

  Returns `new_state` with shape `{B, S, C}` matching `x.type`.
  """
  deftransform commit_conv1d_path(x, state, path_with_len, opts \\ []) do
    do_commit_conv1d_path(x, state, path_with_len, opts)
  end

  @doc false
  def do_causal_depthwise_conv1d(
        %Nx.Tensor{} = x,
        %Nx.Tensor{} = weight,
        %Nx.Tensor{} = state,
        opts
      )
      when is_list(opts) do
    opts =
      Keyword.validate!(opts,
        dilation: 1,
        activation: nil,
        bias: nil,
        mask: nil,
        tree_parents: nil,
        round_conv: true
      )

    dil = Keyword.fetch!(opts, :dilation)
    activation = Keyword.fetch!(opts, :activation)
    bias = Keyword.fetch!(opts, :bias)
    mask = Keyword.fetch!(opts, :mask)
    tree_parents = Keyword.fetch!(opts, :tree_parents)
    round_conv? = Keyword.fetch!(opts, :round_conv)

    if mask != nil and tree_parents != nil do
      raise ArgumentError,
            "NN.causal_depthwise_conv1d/4 :mask and :tree_parents are mutually exclusive"
    end

    unless is_integer(dil) and dil >= 1 do
      raise ArgumentError,
            "NN.causal_depthwise_conv1d/4 :dilation must be a positive integer, got: #{inspect(dil)}"
    end

    unless activation in [nil, :silu] do
      raise ArgumentError,
            "NN.causal_depthwise_conv1d/4 :activation must be nil or :silu, got: #{inspect(activation)}"
    end

    unless is_boolean(round_conv?) do
      raise ArgumentError,
            "NN.causal_depthwise_conv1d/4 :round_conv must be a boolean, got: #{inspect(round_conv?)}"
    end

    unless x.type in @float_types do
      raise ArgumentError,
            "NN.causal_depthwise_conv1d/4 requires :bf16, :f16, or :f32 input, got: #{inspect(x.type)}"
    end

    unless tuple_size(x.shape) == 3 do
      raise ArgumentError,
            "NN.causal_depthwise_conv1d/4 requires rank-3 x {B, T, C}, got: #{inspect(x.shape)}"
    end

    {b, t, c} = x.shape

    k =
      case weight.shape do
        {^c, k_dim} ->
          k_dim

        {^c, k_dim, 1} ->
          k_dim

        other ->
          raise ArgumentError,
                "NN.causal_depthwise_conv1d/4 requires weight shape {#{c}, K} or {#{c}, K, 1}, got: #{inspect(other)}"
      end

    unless is_integer(k) and k >= 1 and k <= 8 do
      raise ArgumentError,
            "NN.causal_depthwise_conv1d/4 requires 1 <= K <= 8, got: #{inspect(k)}"
    end

    if weight.type != x.type do
      raise ArgumentError,
            "NN.causal_depthwise_conv1d/4 weight type #{inspect(weight.type)} must match x type #{inspect(x.type)}"
    end

    state_rows = (k - 1) * dil

    if state.shape != {b, state_rows, c} or state.type != x.type do
      raise ArgumentError,
            "NN.causal_depthwise_conv1d/4 requires state of shape #{inspect({b, state_rows, c})} and type #{inspect(x.type)}, got #{inspect(state.shape)} #{inspect(state.type)}"
    end

    if bias != nil do
      unless match?(%Nx.Tensor{}, bias) and bias.shape == {c} and bias.type == x.type do
        raise ArgumentError,
              "NN.causal_depthwise_conv1d/4 :bias must be a tensor of shape {#{c}} and type #{inspect(x.type)}"
      end
    end

    if mask != nil do
      unless match?(%Nx.Tensor{}, mask) and mask.shape == {b, t} and mask.type == {:u, 8} do
        raise ArgumentError,
              "NN.causal_depthwise_conv1d/4 :mask must be a :u8 tensor of shape #{inspect({b, t})}"
      end
    end

    if tree_parents != nil do
      if t < 1 or t > 32 do
        raise ArgumentError,
              "NN.causal_depthwise_conv1d/4 with :tree_parents requires 1 <= T <= 32, got T=#{t}"
      end

      unless match?(%Nx.Tensor{}, tree_parents) and tree_parents.shape == {t} and
               tree_parents.type == {:s, 32} do
        raise ArgumentError,
              "NN.causal_depthwise_conv1d/4 :tree_parents must be an :s32 tensor of shape {#{t}}"
      end
    end

    has_bias? = bias != nil
    has_mask? = mask != nil
    tree_verify? = tree_parents != nil
    eff_round_conv? = activation == :silu and round_conv?

    if tree_verify? do
      args =
        [x, weight, state] ++
          if(has_bias?, do: [bias], else: []) ++
          [tree_parents]

      attrs = %{
        dilation: dil,
        activation: activation,
        has_bias?: has_bias?,
        has_mask?: false,
        tree_verify_readonly?: true,
        round_conv?: eff_round_conv?
      }

      fallback =
        build_conv1d_tree_fallback(dil, activation, eff_round_conv?, has_bias?)

      Builtin.invoke(
        :causal_depthwise_conv1d,
        args,
        Nx.to_template(x),
        attrs,
        fallback: fallback,
        in_place: []
      )
    else
      args =
        [x, weight, state] ++
          if(has_bias?, do: [bias], else: []) ++
          if(has_mask?, do: [mask], else: [])

      attrs = %{
        dilation: dil,
        activation: activation,
        has_bias?: has_bias?,
        has_mask?: has_mask?,
        tree_verify_readonly?: false,
        round_conv?: eff_round_conv?
      }

      output_template = {Nx.to_template(x), Nx.to_template(state)}

      fallback =
        build_conv1d_fallback(
          dil,
          activation,
          eff_round_conv?,
          has_bias?,
          has_mask?
        )

      Builtin.invoke(
        :causal_depthwise_conv1d,
        args,
        output_template,
        attrs,
        fallback: fallback,
        in_place: [{1, 2, :strict}]
      )
    end
  end

  @doc false
  def do_commit_conv1d_path(
        %Nx.Tensor{} = x,
        %Nx.Tensor{} = state,
        %Nx.Tensor{} = path_with_len,
        opts
      )
      when is_list(opts) do
    Keyword.validate!(opts, [])

    unless x.type in @float_types do
      raise ArgumentError,
            "NN.commit_conv1d_path/4 requires :bf16, :f16, or :f32 x, got: #{inspect(x.type)}"
    end

    unless tuple_size(x.shape) == 3 do
      raise ArgumentError,
            "NN.commit_conv1d_path/4 requires rank-3 x {B, T, C}, got: #{inspect(x.shape)}"
    end

    {b, t, c} = x.shape

    if t < 1 do
      raise ArgumentError,
            "NN.commit_conv1d_path/4 requires T >= 1, got shape #{inspect(x.shape)}"
    end

    unless tuple_size(state.shape) == 3 and state.type == x.type do
      raise ArgumentError,
            "NN.commit_conv1d_path/4 requires rank-3 state matching x.type #{inspect(x.type)}, got #{inspect(state.shape)} #{inspect(state.type)}"
    end

    {sb, s, sc} = state.shape

    if sb != b or sc != c or s < 0 or s > 1024 do
      raise ArgumentError,
            "NN.commit_conv1d_path/4 requires state shape {#{b}, S, #{c}} with 0 <= S <= 1024, got #{inspect(state.shape)}"
    end

    unless tuple_size(path_with_len.shape) == 1 and path_with_len.type == {:s, 32} do
      raise ArgumentError,
            "NN.commit_conv1d_path/4 requires rank-1 :s32 path_with_len, got #{inspect(path_with_len.shape)} #{inspect(path_with_len.type)}"
    end

    {plen} = path_with_len.shape
    max_accept = plen - 1

    if max_accept < 1 or max_accept > 32 do
      raise ArgumentError,
            "NN.commit_conv1d_path/4 requires path_with_len length in 2..33 (1 <= max_accept <= 32), got #{plen}"
    end

    if s == 0 do
      state
    else
      Builtin.invoke(
        :commit_conv1d_path,
        [x, state, path_with_len],
        Nx.to_template(state),
        %{},
        fallback: &commit_conv1d_path_fallback/3,
        in_place: [{0, 1, :strict}]
      )
    end
  end

  @doc """
  Extended RMSNorm supporting channel grouping, optional output gating, optional residual
  pre-addition, optional gamma weight, and optional gamma shift.

  ## Arguments

    * `x` - floating-point tensor (`:bf16`, `:f16`, or `:f32`) of rank >= 1 (`{..., C}`)
    * `weight` - `nil` for unweighted RMSNorm, or a tensor matching `x.type` with shape `{C}`,
      `{group_size}`, or `{C / group_size, group_size}`

  ## Options

    * `:eps` - non-negative finite epsilon added to mean square (default `1.0e-6`)
    * `:group_size` - positive integer dividing `C`, or `nil` for full last axis `C`
    * `:gamma_shift` - finite scalar added to `weight` before scaling (default `0.0`)
    * `:cast_before_gamma` - cast normalized activations to `x.type` before multiplying by
      `weight` (default `false`)
    * `:round_shift` - round `weight + gamma_shift` to `x.type` before multiplying (default `false`)
    * `:gate` - optional tensor matching `x.shape` and `x.type`
    * `:gate_activation` - `:sigmoid` (default, `f32` sigmoid), `:silu` (`f32` SiLU), or
      `:sigmoid_native` (sigmoid cast to `x.type` before multiplying)
    * `:round_before_gate` - round normalized output to `x.type` before multiplying by the
      activated gate (default `true`)
    * `:residual` - optional tensor matching `x.shape` and `x.type`, added to `x` prior to
      normalization
    * `:round_preadd` - round `x + residual` to `x.type` prior to normalization (default `false`)
  """
  deftransform rms_norm_ex(x, weight \\ nil, opts \\ []) do
    do_rms_norm_ex(x, weight, opts)
  end

  @doc """
  Convenience wrapper for grouped RMSNorm over `group_size`-channel groups along the last axis.
  """
  deftransform grouped_rms_norm(x, weight, group_size, opts \\ []) do
    do_rms_norm_ex(x, weight, Keyword.put(opts, :group_size, group_size))
  end

  @doc """
  Convenience wrapper for gated RMSNorm (`rms_norm(x, weight) * act(gate)`).
  """
  deftransform gated_rms_norm(x, weight, gate, opts \\ []) do
    do_rms_norm_ex(x, weight, Keyword.put(opts, :gate, gate))
  end

  @doc false
  def do_rms_norm_ex(%Nx.Tensor{} = x, weight, opts) when is_list(opts) do
    opts =
      Keyword.validate!(opts,
        eps: 1.0e-6,
        group_size: nil,
        gamma_shift: 0.0,
        cast_before_gamma: false,
        round_shift: false,
        gate: nil,
        gate_activation: :sigmoid,
        round_before_gate: true,
        residual: nil,
        round_preadd: false
      )

    eps = Keyword.fetch!(opts, :eps)
    group_size_opt = Keyword.fetch!(opts, :group_size)
    gamma_shift = Keyword.fetch!(opts, :gamma_shift)
    cast_before_gamma? = Keyword.fetch!(opts, :cast_before_gamma)
    round_shift? = Keyword.fetch!(opts, :round_shift)
    gate = Keyword.fetch!(opts, :gate)
    gate_activation = Keyword.fetch!(opts, :gate_activation)
    round_before_gate? = Keyword.fetch!(opts, :round_before_gate)
    residual = Keyword.fetch!(opts, :residual)
    round_preadd? = Keyword.fetch!(opts, :round_preadd)

    unless x.type in @float_types do
      raise ArgumentError,
            "NN.rms_norm_ex/3 requires :bf16, :f16, or :f32 input, got: #{inspect(x.type)}"
    end

    rank = tuple_size(x.shape)

    if rank < 1 do
      raise ArgumentError,
            "NN.rms_norm_ex/3 requires rank >= 1 input, got shape #{inspect(x.shape)}"
    end

    c = elem(x.shape, rank - 1)

    if c <= 0 do
      raise ArgumentError,
            "NN.rms_norm_ex/3 requires a positive last dimension, got shape #{inspect(x.shape)}"
    end

    group_size =
      case group_size_opt do
        nil ->
          c

        gs when is_integer(gs) and gs > 0 and rem(c, gs) == 0 ->
          gs

        other ->
          raise ArgumentError,
                "NN.rms_norm_ex/3 :group_size must be nil or a positive divisor of #{c}, got: #{inspect(other)}"
      end

    num_groups = div(c, group_size)

    unless is_number(eps) and eps >= 0 do
      raise ArgumentError,
            "NN.rms_norm_ex/3 :eps must be a non-negative number, got: #{inspect(eps)}"
    end

    unless is_number(gamma_shift) do
      raise ArgumentError,
            "NN.rms_norm_ex/3 :gamma_shift must be a number, got: #{inspect(gamma_shift)}"
    end

    unless gate_activation in [:sigmoid, :silu, :sigmoid_native] do
      raise ArgumentError,
            "NN.rms_norm_ex/3 :gate_activation must be :sigmoid, :silu, or :sigmoid_native, got: #{inspect(gate_activation)}"
    end

    unless is_boolean(cast_before_gamma?) and is_boolean(round_shift?) and
             is_boolean(round_before_gate?) and is_boolean(round_preadd?) do
      raise ArgumentError, "NN.rms_norm_ex/3 boolean options must be true or false"
    end

    gamma_mode =
      case weight do
        nil ->
          if cast_before_gamma? or round_shift? or gamma_shift != 0 do
            raise ArgumentError,
                  "NN.rms_norm_ex/3 gamma options require a non-nil weight tensor"
          end

          :none

        %Nx.Tensor{} = w ->
          if w.type != x.type do
            raise ArgumentError,
                  "NN.rms_norm_ex/3 weight type #{inspect(w.type)} must match x type #{inspect(x.type)}"
          end

          cond do
            w.shape == {group_size} ->
              :per_group

            w.shape == {c} or w.shape == {num_groups, group_size} ->
              if num_groups == 1, do: :per_group, else: :full

            true ->
              raise ArgumentError,
                    "NN.rms_norm_ex/3 weight shape #{inspect(w.shape)} incompatible with C=#{c}, group_size=#{group_size}"
          end

        other ->
          raise ArgumentError,
                "NN.rms_norm_ex/3 weight must be nil or %Nx.Tensor{}, got: #{inspect(other)}"
      end

    has_gate? = gate != nil

    if has_gate? do
      unless match?(%Nx.Tensor{}, gate) and gate.shape == x.shape and gate.type == x.type do
        raise ArgumentError,
              "NN.rms_norm_ex/3 :gate must match x shape #{inspect(x.shape)} and type #{inspect(x.type)}"
      end
    end

    has_preadd? = residual != nil

    if has_preadd? do
      unless match?(%Nx.Tensor{}, residual) and residual.shape == x.shape and
               residual.type == x.type do
        raise ArgumentError,
              "NN.rms_norm_ex/3 :residual must match x shape #{inspect(x.shape)} and type #{inspect(x.type)}"
      end
    end

    has_gamma? = gamma_mode != :none
    eff_gate_act = if has_gate?, do: gate_activation, else: :none
    eff_round_before_gate? = has_gate? and round_before_gate?
    eff_round_preadd? = has_preadd? and round_preadd?
    eff_cbg? = has_gamma? and cast_before_gamma?
    eff_round_shift? = has_gamma? and round_shift? and gamma_shift != 0

    args =
      [x] ++
        if(has_gamma?, do: [weight], else: []) ++
        if(has_gate?, do: [gate], else: []) ++
        if(has_preadd?, do: [residual], else: [])

    attrs = %{
      group_size: if(group_size_opt == nil, do: :full, else: group_size),
      gamma_mode: gamma_mode,
      eps: eps * 1.0,
      gamma_shift: if(has_gamma?, do: gamma_shift * 1.0, else: 0.0),
      cast_before_gamma?: eff_cbg?,
      round_shift?: eff_round_shift?,
      gate_activation: eff_gate_act,
      round_before_gate?: eff_round_before_gate?,
      has_preadd?: has_preadd?,
      round_preadd?: eff_round_preadd?
    }

    fallback = build_rms_norm_ex_fallback(attrs)

    Builtin.invoke(
      :rms_norm_ex,
      args,
      Nx.to_template(x),
      attrs,
      fallback: fallback,
      in_place: [{0, 0, :strict}]
    )
  end

  ## Pure-Nx Fallbacks

  defp build_conv1d_tree_fallback(dil, activation, round_conv?, false) do
    fn x, weight, state, parents ->
      conv1d_tree_fallback(x, weight, state, nil, parents, dil, activation, round_conv?)
    end
  end

  defp build_conv1d_tree_fallback(dil, activation, round_conv?, true) do
    fn x, weight, state, bias, parents ->
      conv1d_tree_fallback(x, weight, state, bias, parents, dil, activation, round_conv?)
    end
  end

  defp conv1d_tree_fallback(x, weight, state, bias, parents, dil, activation, round_conv?) do
    {b, t, c} = x.shape
    type = x.type
    k = elem(weight.shape, 1)
    s = (k - 1) * dil
    w_f32 = weight |> Nx.reshape({c, k}) |> Nx.as_type(:f32)

    idx = Nx.iota({t}, type: :s32)
    valid_p = Nx.logical_and(Nx.greater_equal(parents, 0), Nx.less(parents, idx))
    p_safe = Nx.select(valid_p, parents, -1)
    full = if s > 0, do: Nx.concatenate([state, x], axis: 1), else: x

    acc =
      Enum.reduce(0..(k - 1), nil, fn j, prev ->
        d = (k - 1 - j) * dil
        steps = min(d, t)

        {cur, rem_steps} =
          if steps == 0 do
            {idx, Nx.broadcast(Nx.tensor(0, type: :s32), {t})}
          else
            Enum.reduce(
              0..(steps - 1),
              {idx, Nx.broadcast(Nx.tensor(d, type: :s32), {t})},
              fn _step, {cur_v, rem_v} ->
                active = Nx.logical_and(Nx.greater(rem_v, 0), Nx.greater_equal(cur_v, 0))
                p_next = Nx.take(p_safe, Nx.max(cur_v, 0))
                has_p = Nx.logical_and(active, Nx.greater_equal(p_next, 0))
                hit_root = Nx.logical_and(active, Nx.less(p_next, 0))
                next_cur = Nx.select(has_p, p_next, Nx.select(hit_root, -1, cur_v))
                next_rem = Nx.select(has_p, Nx.subtract(rem_v, 1), rem_v)
                {next_cur, next_rem}
              end
            )
          end

        from_x = Nx.greater_equal(cur, 0)

        from_state =
          Nx.logical_and(
            Nx.logical_not(from_x),
            Nx.logical_and(Nx.greater_equal(rem_steps, 1), Nx.less_equal(rem_steps, s))
          )

        gather_idx =
          Nx.select(
            from_x,
            Nx.add(s, cur),
            Nx.select(from_state, Nx.subtract(s, rem_steps), 0)
          )

        valid_tap =
          Nx.logical_or(from_x, from_state)
          |> Nx.reshape({1, t, 1})
          |> Nx.broadcast({b, t, c})

        tap =
          full
          |> Nx.take(gather_idx, axis: 1)
          |> Nx.as_type(:f32)
          |> then(&Nx.select(valid_tap, &1, 0.0))

        wj = w_f32 |> Nx.slice([0, j], [c, 1]) |> Nx.reshape({1, 1, c})
        term = Nx.multiply(tap, wj)
        if prev == nil, do: term, else: Nx.add(prev, term)
      end)

    acc =
      if bias != nil do
        Nx.add(acc, Nx.reshape(Nx.as_type(bias, :f32), {1, 1, c}))
      else
        acc
      end

    apply_conv1d_activation(acc, type, activation, round_conv?)
  end

  defp commit_conv1d_path_fallback(x, state, path_with_len) do
    {_b, t, _c} = x.shape
    {_sb, s, _sc} = state.shape
    {plen} = path_with_len.shape
    max_accept = plen - 1

    if s == 0 or t == 0 do
      state
    else
      a =
        path_with_len
        |> Nx.slice([0], [1])
        |> Nx.reshape({})
        |> Nx.as_type(:s32)
        |> Nx.max(0)
        |> Nx.min(max_accept)

      path =
        path_with_len
        |> Nx.slice([1], [max_accept])
        |> Nx.as_type(:s32)
        |> Nx.max(0)
        |> Nx.min(t - 1)

      x_path = Nx.take(x, path, axis: 1)
      full = Nx.concatenate([state, x_path], axis: 1)
      idx = Nx.add(Nx.iota({s}, type: :s32), a)
      Nx.take(full, idx, axis: 1)
    end
  end

  defp build_conv1d_fallback(dil, activation, round_conv?, has_bias?, has_mask?) do
    run = fn all_args ->
      [x, weight, state | rest] = all_args
      {bias, rest} = if has_bias?, do: {hd(rest), tl(rest)}, else: {nil, rest}
      mask = if has_mask?, do: hd(rest), else: nil
      conv1d_fallback(x, weight, state, bias, mask, dil, activation, round_conv?)
    end

    case 3 + bool_int(has_bias?) + bool_int(has_mask?) do
      3 -> fn a, b, c -> run.([a, b, c]) end
      4 -> fn a, b, c, d -> run.([a, b, c, d]) end
      5 -> fn a, b, c, d, e -> run.([a, b, c, d, e]) end
    end
  end

  defp conv1d_fallback(x, _weight, state, _bias, _mask, _dil, _activation, _round_conv?)
       when elem(x.shape, 1) == 0 do
    {x, state}
  end

  defp conv1d_fallback(x, weight, state, bias, nil, dil, activation, round_conv?) do
    {b, t, c} = x.shape
    type = x.type
    k = elem(weight.shape, 1)
    s = (k - 1) * dil
    w_f32 = weight |> Nx.reshape({c, k}) |> Nx.as_type(:f32)

    {acc, new_state} =
      if k == 1 do
        w0 = Nx.reshape(w_f32, {1, 1, c})
        {Nx.multiply(Nx.as_type(x, :f32), w0), state}
      else
        full = Nx.concatenate([state, x], axis: 1)

        acc_sum =
          Enum.reduce(0..(k - 1), nil, fn j, prev ->
            tap = full |> Nx.slice([0, j * dil, 0], [b, t, c]) |> Nx.as_type(:f32)
            wj = w_f32 |> Nx.slice([0, j], [c, 1]) |> Nx.reshape({1, 1, c})
            term = Nx.multiply(tap, wj)
            if prev == nil, do: term, else: Nx.add(prev, term)
          end)

        st_out =
          full
          |> Nx.reverse(axes: [1])
          |> Nx.slice([0, 0, 0], [b, s, c])
          |> Nx.reverse(axes: [1])

        {acc_sum, st_out}
      end

    acc =
      if bias != nil do
        Nx.add(acc, Nx.reshape(Nx.as_type(bias, :f32), {1, 1, c}))
      else
        acc
      end

    y = apply_conv1d_activation(acc, type, activation, round_conv?)
    {y, new_state}
  end

  defp conv1d_fallback(x, weight, state, bias, mask, dil, activation, round_conv?) do
    {b, t, c} = x.shape
    type = x.type
    k = elem(weight.shape, 1)
    s = (k - 1) * dil
    w_f32 = weight |> Nx.reshape({c, k}) |> Nx.as_type(:f32)
    b_f32 = if bias != nil, do: Nx.reshape(Nx.as_type(bias, :f32), {1, 1, c}), else: nil

    if match?(%Nx.Defn.Expr{}, x.data) do
      conv1d_masked_while_fallback(
        x,
        w_f32,
        state,
        b_f32,
        mask,
        type,
        b,
        t,
        c,
        k,
        dil,
        s,
        activation,
        round_conv?
      )
    else
      conv1d_masked_unrolled_fallback(
        x,
        w_f32,
        state,
        b_f32,
        mask,
        type,
        b,
        t,
        c,
        k,
        dil,
        s,
        activation,
        round_conv?
      )
    end
  end

  defp conv1d_masked_step(
         x,
         w_f32,
         b_f32,
         mask,
         cur_state,
         tau,
         type,
         b,
         c,
         k,
         dil,
         s,
         activation,
         round_conv?
       ) do
    zero_step = Nx.broadcast(Nx.tensor(0.0, type: type), {b, 1, c})
    x_t = Nx.slice(x, [0, tau, 0], [b, 1, c])
    m_t = mask |> Nx.slice([0, tau], [b, 1]) |> Nx.not_equal(0) |> Nx.reshape({b, 1, 1})

    {conv_acc, next_state} =
      if k == 1 do
        w0 = Nx.reshape(w_f32, {1, 1, c})
        {Nx.multiply(Nx.as_type(x_t, :f32), w0), cur_state}
      else
        full_t = Nx.concatenate([cur_state, x_t], axis: 1)

        sum_t =
          Enum.reduce(0..(k - 1), nil, fn j, prev ->
            tap = full_t |> Nx.slice([0, j * dil, 0], [b, 1, c]) |> Nx.as_type(:f32)
            wj = w_f32 |> Nx.slice([0, j], [c, 1]) |> Nx.reshape({1, 1, c})
            term = Nx.multiply(tap, wj)
            if prev == nil, do: term, else: Nx.add(prev, term)
          end)

        cand_state = Nx.slice(full_t, [0, 1, 0], [b, s, c])
        m_st = Nx.broadcast(m_t, {b, s, c})
        {sum_t, Nx.select(m_st, cand_state, cur_state)}
      end

    conv_acc = if b_f32 != nil, do: Nx.add(conv_acc, b_f32), else: conv_acc
    y_cand = apply_conv1d_activation(conv_acc, type, activation, round_conv?)
    y_t = Nx.select(Nx.broadcast(m_t, {b, 1, c}), y_cand, zero_step)
    {y_t, next_state}
  end

  defp conv1d_masked_unrolled_fallback(
         x,
         w_f32,
         state,
         b_f32,
         mask,
         type,
         b,
         t,
         c,
         k,
         dil,
         s,
         activation,
         round_conv?
       ) do
    {ys_rev, final_state} =
      Enum.reduce(0..(t - 1), {[], state}, fn tau, {acc_ys, cur_state} ->
        {y_t, next_state} =
          conv1d_masked_step(
            x,
            w_f32,
            b_f32,
            mask,
            cur_state,
            tau,
            type,
            b,
            c,
            k,
            dil,
            s,
            activation,
            round_conv?
          )

        {[y_t | acc_ys], next_state}
      end)

    y = ys_rev |> Enum.reverse() |> Nx.concatenate(axis: 1)
    {y, final_state}
  end

  defp conv1d_masked_while_fallback(
         x,
         w_f32,
         state,
         nil,
         mask,
         type,
         b,
         t,
         c,
         k,
         dil,
         s,
         activation,
         round_conv?
       ) do
    y_init = Nx.broadcast(Nx.tensor(0.0, type: type), {b, t, c})
    tau_init = Nx.tensor(0, type: :s32)
    initial = {tau_init, state, y_init, x, w_f32, mask}

    {_tau, final_state, y_out, _xw, _ww, _mw} =
      Nx.Defn.Expr.defn_while(
        __ENV__.file,
        __ENV__.line,
        initial,
        :none,
        fn
          :condition, {tau, _st, _y, _xw, _ww, _mw} ->
            Nx.less(tau, t)

          :body, {tau, cur_state, y_acc, xw, ww, mw} ->
            {y_t, next_state} =
              conv1d_masked_step(
                xw,
                ww,
                nil,
                mw,
                cur_state,
                tau,
                type,
                b,
                c,
                k,
                dil,
                s,
                activation,
                round_conv?
              )

            y_next = Nx.put_slice(y_acc, [0, tau, 0], y_t)
            {Nx.add(tau, 1), next_state, y_next, xw, ww, mw}
        end,
        []
      )

    {y_out, final_state}
  end

  defp conv1d_masked_while_fallback(
         x,
         w_f32,
         state,
         b_f32,
         mask,
         type,
         b,
         t,
         c,
         k,
         dil,
         s,
         activation,
         round_conv?
       ) do
    y_init = Nx.broadcast(Nx.tensor(0.0, type: type), {b, t, c})
    tau_init = Nx.tensor(0, type: :s32)
    initial = {tau_init, state, y_init, x, w_f32, b_f32, mask}

    {_tau, final_state, y_out, _xw, _ww, _bw, _mw} =
      Nx.Defn.Expr.defn_while(
        __ENV__.file,
        __ENV__.line,
        initial,
        :none,
        fn
          :condition, {tau, _st, _y, _xw, _ww, _bw, _mw} ->
            Nx.less(tau, t)

          :body, {tau, cur_state, y_acc, xw, ww, bw, mw} ->
            {y_t, next_state} =
              conv1d_masked_step(
                xw,
                ww,
                bw,
                mw,
                cur_state,
                tau,
                type,
                b,
                c,
                k,
                dil,
                s,
                activation,
                round_conv?
              )

            y_next = Nx.put_slice(y_acc, [0, tau, 0], y_t)
            {Nx.add(tau, 1), next_state, y_next, xw, ww, bw, mw}
        end,
        []
      )

    {y_out, final_state}
  end

  defp apply_conv1d_activation(acc, type, nil, _round_conv?), do: Nx.as_type(acc, type)

  defp apply_conv1d_activation(acc, type, :silu, round_conv?) do
    v = if round_conv?, do: acc |> Nx.as_type(type) |> Nx.as_type(:f32), else: acc
    v |> Nx.divide(Nx.add(1.0, Nx.exp(Nx.negate(v)))) |> Nx.as_type(type)
  end

  defp build_rms_norm_ex_fallback(attrs) do
    has_gamma? = attrs.gamma_mode != :none
    has_gate? = attrs.gate_activation != :none
    has_preadd? = attrs.has_preadd?

    run = fn all_args ->
      [x | rest] = all_args
      {gamma, rest} = if has_gamma?, do: {hd(rest), tl(rest)}, else: {nil, rest}
      {gate, rest} = if has_gate?, do: {hd(rest), tl(rest)}, else: {nil, rest}
      residual = if has_preadd?, do: hd(rest), else: nil
      rms_norm_ex_fallback(x, gamma, gate, residual, attrs)
    end

    case 1 + bool_int(has_gamma?) + bool_int(has_gate?) + bool_int(has_preadd?) do
      1 -> fn a -> run.([a]) end
      2 -> fn a, b -> run.([a, b]) end
      3 -> fn a, b, c -> run.([a, b, c]) end
      4 -> fn a, b, c, d -> run.([a, b, c, d]) end
    end
  end

  defp rms_norm_ex_fallback(x, gamma, gate, residual, attrs) do
    type = x.type
    rank = tuple_size(x.shape)
    dims = Tuple.to_list(x.shape)
    leading = Enum.drop(dims, -1)
    c = List.last(dims)
    group_size = if attrs.group_size == :full, do: c, else: attrs.group_size
    num_groups = div(c, group_size)

    x_f32 =
      if residual != nil do
        sum = Nx.add(Nx.as_type(x, :f32), Nx.as_type(residual, :f32))
        if attrs.round_preadd?, do: sum |> Nx.as_type(type) |> Nx.as_type(:f32), else: sum
      else
        Nx.as_type(x, :f32)
      end

    grouped_shape = List.to_tuple(leading ++ [num_groups, group_size])
    xg = Nx.reshape(x_f32, grouped_shape)
    ms = xg |> Nx.multiply(xg) |> Nx.mean(axes: [-1], keep_axes: true)
    inv_rms = Nx.rsqrt(Nx.add(ms, Nx.tensor(attrs.eps, type: :f32)))
    nv = Nx.multiply(xg, inv_rms)

    nv =
      if gamma != nil do
        nv =
          if attrs.cast_before_gamma? do
            nv |> Nx.as_type(type) |> Nx.as_type(:f32)
          else
            nv
          end

        gamma_groups = if attrs.gamma_mode == :full, do: num_groups, else: 1
        g_shape = List.to_tuple(List.duplicate(1, rank - 1) ++ [gamma_groups, group_size])
        gv = gamma |> Nx.reshape(g_shape) |> Nx.as_type(:f32)

        gv =
          if attrs.gamma_shift != 0.0 do
            shifted = Nx.add(gv, Nx.tensor(attrs.gamma_shift, type: :f32))

            if attrs.round_shift?,
              do: shifted |> Nx.as_type(type) |> Nx.as_type(:f32),
              else: shifted
          else
            gv
          end

        Nx.multiply(nv, gv)
      else
        nv
      end

    nv = Nx.reshape(nv, x.shape)

    nv =
      if gate != nil do
        nv =
          if attrs.round_before_gate? do
            nv |> Nx.as_type(type) |> Nx.as_type(:f32)
          else
            nv
          end

        zf = Nx.as_type(gate, :f32)
        sig = Nx.divide(1.0, Nx.add(1.0, Nx.exp(Nx.negate(zf))))

        gf =
          case attrs.gate_activation do
            :sigmoid -> sig
            :silu -> Nx.multiply(zf, sig)
            :sigmoid_native -> sig |> Nx.as_type(type) |> Nx.as_type(:f32)
          end

        Nx.multiply(nv, gf)
      else
        nv
      end

    Nx.as_type(nv, type)
  end

  @doc """
  Fused gated group reduction over `groups` channel groups along the last axis.

  Given `weights` and `x` of shape `{..., groups * D}`, computes
  `sigmoid(weights) * x` reshaped to `{..., groups, D}` and reduces across the
  `groups` axis by `:mean` (default) or `:sum`, returning `{..., D}`.

  ## Options

    * `:reduce` - `:mean` (default) or `:sum`
    * `:round_intermediate` - round intermediate `sigmoid(weights)`, elementwise product,
      and pre-division sum to `x.type` for parity with unfused reduced-precision graphs
      (default `true`)
  """
  deftransform gated_group_mix(weights, x, groups, opts \\ []) do
    do_gated_group_mix(weights, x, groups, opts)
  end

  @doc false
  def do_gated_group_mix(%Nx.Tensor{} = weights, %Nx.Tensor{} = x, groups, opts)
      when is_list(opts) do
    opts = Keyword.validate!(opts, reduce: :mean, round_intermediate: true)
    reduce = Keyword.fetch!(opts, :reduce)
    round_inter? = Keyword.fetch!(opts, :round_intermediate)

    unless is_integer(groups) and groups >= 1 and groups <= 64 do
      raise ArgumentError,
            "NN.gated_group_mix/4 groups must be an integer in 1..64, got: #{inspect(groups)}"
    end

    unless reduce in [:mean, :sum] do
      raise ArgumentError,
            "NN.gated_group_mix/4 :reduce must be :mean or :sum, got: #{inspect(reduce)}"
    end

    unless is_boolean(round_inter?) do
      raise ArgumentError,
            "NN.gated_group_mix/4 :round_intermediate must be a boolean, got: #{inspect(round_inter?)}"
    end

    unless x.type in @float_types and weights.type == x.type do
      raise ArgumentError,
            "NN.gated_group_mix/4 requires matching :bf16, :f16, or :f32 tensors, got: #{inspect(weights.type)} and #{inspect(x.type)}"
    end

    unless weights.shape == x.shape and tuple_size(x.shape) >= 1 do
      raise ArgumentError,
            "NN.gated_group_mix/4 requires matching non-scalar shapes, got: #{inspect(weights.shape)} and #{inspect(x.shape)}"
    end

    rank = tuple_size(x.shape)
    cols = elem(x.shape, rank - 1)

    unless is_integer(cols) and cols > 0 and rem(cols, groups) == 0 do
      raise ArgumentError,
            "NN.gated_group_mix/4 requires static last axis divisible by groups=#{groups}, got shape #{inspect(x.shape)}"
    end

    d = div(cols, groups)
    out_shape = put_elem(x.shape, rank - 1, d)
    out_tmpl = Nx.template(out_shape, x.type)

    attrs = %{
      groups: groups,
      out_mean?: reduce == :mean,
      round_inter?: round_inter?
    }

    fallback = build_gated_group_mix_fallback(groups, d, reduce == :mean, round_inter?)

    Builtin.invoke(
      :gated_group_mean,
      [weights, x],
      out_tmpl,
      attrs,
      fallback: fallback,
      in_place: []
    )
  end

  defp build_gated_group_mix_fallback(groups, d, out_mean?, round_inter?) do
    fn w, x ->
      type = x.type
      rank = tuple_size(x.shape)
      outer = Tuple.delete_at(x.shape, rank - 1)
      shape_gd = outer |> Tuple.insert_at(rank - 1, groups) |> Tuple.insert_at(rank, d)

      w_gd = Nx.reshape(w, shape_gd)
      x_gd = Nx.reshape(x, shape_gd)

      prod =
        if round_inter? and type in [{:bf, 16}, {:f, 16}] do
          sv = Nx.sigmoid(w_gd) |> Nx.as_type(type)
          Nx.multiply(sv, x_gd) |> Nx.as_type(type)
        else
          wf = Nx.as_type(w_gd, :f32)
          xf = Nx.as_type(x_gd, :f32)
          Nx.multiply(Nx.sigmoid(wf), xf)
        end

      acc = Nx.sum(Nx.as_type(prod, :f32), axes: [-2])

      res =
        if out_mean? do
          acc2 =
            if round_inter? and type in [{:bf, 16}, {:f, 16}] do
              acc |> Nx.as_type(type) |> Nx.as_type(:f32)
            else
              acc
            end

          div_t = Nx.tensor(groups * 1.0, type: type) |> Nx.as_type(:f32)
          Nx.divide(acc2, div_t)
        else
          acc
        end

      Nx.as_type(res, type)
    end
  end

  @doc """
  Fused broadcast-gated residual addition across `groups` channel groups along the last axis.

  Given `base` (`{..., groups * D}`), `src` (`{..., D}`), and `scales` (`{..., S}` with
  `offset + groups <= S`), computes `base + reshape(src, {..., 1, D}) * act(scales[..., offset:offset+groups])`
  with strict in-place donation of `base`.

  ## Options

    * `:offset` - starting index along the last axis of `scales` (default `0`)
    * `:activation` - `:none` (default) or `:sigmoid_scale` (`scale_mul * sigmoid(x / scale_div)`)
    * `:scale_div` - positive finite divisor for `:sigmoid_scale` (default `1.0`)
    * `:scale_mul` - finite multiplier for `:sigmoid_scale` (default `1.0`)
    * `:round_act` - round intermediate activation and gated product to `base.type` (default `true`)
  """
  deftransform broadcast_gated_add(base, src, scales, groups, opts \\ []) do
    do_broadcast_gated_add(base, src, scales, groups, opts)
  end

  @doc false
  def do_broadcast_gated_add(
        %Nx.Tensor{} = base,
        %Nx.Tensor{} = src,
        %Nx.Tensor{} = scales,
        groups,
        opts
      )
      when is_list(opts) do
    opts =
      Keyword.validate!(opts,
        offset: 0,
        activation: :none,
        scale_div: 1.0,
        scale_mul: 1.0,
        round_act: true
      )

    offset = Keyword.fetch!(opts, :offset)
    activation = Keyword.fetch!(opts, :activation)
    scale_div = Keyword.fetch!(opts, :scale_div)
    scale_mul = Keyword.fetch!(opts, :scale_mul)
    round_act? = Keyword.fetch!(opts, :round_act)

    unless is_integer(groups) and groups >= 1 and groups <= 64 do
      raise ArgumentError,
            "NN.broadcast_gated_add/5 groups must be an integer in 1..64, got: #{inspect(groups)}"
    end

    unless is_integer(offset) and offset >= 0 do
      raise ArgumentError,
            "NN.broadcast_gated_add/5 :offset must be a non-negative integer, got: #{inspect(offset)}"
    end

    unless activation in [:none, :sigmoid_scale] do
      raise ArgumentError,
            "NN.broadcast_gated_add/5 :activation must be :none or :sigmoid_scale, got: #{inspect(activation)}"
    end

    unless is_number(scale_div) and scale_div > 0 and is_number(scale_mul) do
      raise ArgumentError,
            "NN.broadcast_gated_add/5 requires positive :scale_div and numeric :scale_mul"
    end

    unless is_boolean(round_act?) do
      raise ArgumentError,
            "NN.broadcast_gated_add/5 :round_act must be a boolean, got: #{inspect(round_act?)}"
    end

    unless base.type in @float_types and src.type == base.type and scales.type == base.type do
      raise ArgumentError,
            "NN.broadcast_gated_add/5 requires matching :bf16, :f16, or :f32 tensors"
    end

    rank = tuple_size(base.shape)

    unless rank >= 1 and tuple_size(src.shape) == rank and tuple_size(scales.shape) == rank do
      raise ArgumentError,
            "NN.broadcast_gated_add/5 requires equal rank >= 1 for base, src, and scales"
    end

    outer = Tuple.delete_at(base.shape, rank - 1)
    cols = elem(base.shape, rank - 1)
    d = elem(src.shape, rank - 1)
    s_stride = elem(scales.shape, rank - 1)

    unless Tuple.delete_at(src.shape, rank - 1) == outer and
             Tuple.delete_at(scales.shape, rank - 1) == outer and
             is_integer(cols) and is_integer(d) and d > 0 and cols == groups * d and
             is_integer(s_stride) and offset + groups <= s_stride do
      raise ArgumentError,
            "NN.broadcast_gated_add/5 shape mismatch: base=#{inspect(base.shape)}, src=#{inspect(src.shape)}, scales=#{inspect(scales.shape)}, groups=#{groups}, offset=#{offset}"
    end

    attrs = %{
      groups: groups,
      offset: offset,
      activation: activation,
      scale_div: scale_div * 1.0,
      scale_mul: scale_mul * 1.0,
      round_act?: round_act?
    }

    fallback =
      build_bcast_gated_add_fallback(
        groups,
        d,
        offset,
        activation,
        scale_div,
        scale_mul,
        round_act?
      )

    Builtin.invoke(
      :bcast_gated_add,
      [base, src, scales],
      Nx.to_template(base),
      attrs,
      fallback: fallback,
      in_place: [{0, 0, :strict}]
    )
  end

  defp build_bcast_gated_add_fallback(
         groups,
         d,
         offset,
         activation,
         scale_div,
         scale_mul,
         round_act?
       ) do
    fn base, src, scales ->
      type = base.type
      rank = tuple_size(base.shape)
      outer = Tuple.delete_at(base.shape, rank - 1)
      src_shape = outer |> Tuple.insert_at(rank - 1, 1) |> Tuple.insert_at(rank, d)
      sc_shape = outer |> Tuple.insert_at(rank - 1, groups) |> Tuple.insert_at(rank, 1)

      g_raw = Nx.slice_along_axis(scales, offset, groups, axis: -1)
      round_low? = round_act? and type in [{:bf, 16}, {:f, 16}]

      g_act =
        case activation do
          :none ->
            g_raw

          :sigmoid_scale ->
            if round_low? do
              div_t = Nx.tensor(scale_div * 1.0, type: type)
              mul_t = Nx.tensor(scale_mul * 1.0, type: type)
              sc = Nx.divide(g_raw, div_t) |> Nx.as_type(type)
              sg = Nx.sigmoid(sc) |> Nx.as_type(type)
              Nx.multiply(mul_t, sg) |> Nx.as_type(type)
            else
              div_t = Nx.tensor(scale_div * 1.0, type: :f32)
              mul_t = Nx.tensor(scale_mul * 1.0, type: :f32)
              sc = Nx.divide(Nx.as_type(g_raw, :f32), div_t)
              Nx.multiply(mul_t, Nx.sigmoid(sc))
            end
        end

      prod =
        if round_low? do
          Nx.multiply(Nx.reshape(src, src_shape), Nx.reshape(g_act, sc_shape))
          |> Nx.reshape(base.shape)
          |> Nx.as_type(type)
        else
          Nx.multiply(
            Nx.reshape(Nx.as_type(src, :f32), src_shape),
            Nx.reshape(Nx.as_type(g_act, :f32), sc_shape)
          )
          |> Nx.reshape(base.shape)
        end

      Nx.add(Nx.as_type(base, :f32), Nx.as_type(prod, :f32))
      |> Nx.as_type(type)
    end
  end

  @doc """
  Extracts the final sequence position along `axis` (default `1` for `{B, T, ...}`
  tensors) while preserving tensor rank (`axis_size` becomes `1`).

  When the sequence axis already has length `1`, returns `x` unchanged as a
  zero-cost no-op. Works both eagerly and inside `Nx.defn`.

  ## Options

    * `:axis` - sequence axis index (supports negative indexing, default `1`)
  """
  deftransform slice_last_token(x, opts \\ []) do
    do_slice_last_token(x, opts)
  end

  @doc false
  def do_slice_last_token(%Nx.Tensor{} = x, opts) when is_list(opts) do
    opts = Keyword.validate!(opts, axis: 1)
    rank = tuple_size(x.shape)

    if rank < 1 do
      raise ArgumentError,
            "NN.slice_last_token/2 requires a tensor of rank >= 1, got shape #{inspect(x.shape)}"
    end

    raw_axis = Keyword.fetch!(opts, :axis)

    unless is_integer(raw_axis) do
      raise ArgumentError,
            "NN.slice_last_token/2 :axis must be an integer, got #{inspect(raw_axis)}"
    end

    axis = if raw_axis < 0, do: rank + raw_axis, else: raw_axis

    if axis < 0 or axis >= rank do
      raise ArgumentError,
            "NN.slice_last_token/2 :axis #{raw_axis} out of range for rank #{rank}"
    end

    seq_len = elem(x.shape, axis)

    if seq_len < 1 do
      raise ArgumentError,
            "NN.slice_last_token/2 requires non-empty axis #{axis}, got shape #{inspect(x.shape)}"
    end

    if seq_len == 1 do
      x
    else
      Nx.slice_along_axis(x, seq_len - 1, 1, axis: axis)
    end
  end

  defp bool_int(true), do: 1
  defp bool_int(false), do: 0
end
