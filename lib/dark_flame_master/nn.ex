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
    * `:round_conv` - when `activation: :silu`, rounds pre-activation conv output to `x.type`
      before SiLU (default `true`)

  Returns `{y, new_state}` with shapes `{B, T, C}` and `{B, (K - 1) * dilation, C}`.
  """
  deftransform causal_depthwise_conv1d(x, weight, state, opts \\ []) do
    do_causal_depthwise_conv1d(x, weight, state, opts)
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
        round_conv: true
      )

    dil = Keyword.fetch!(opts, :dilation)
    activation = Keyword.fetch!(opts, :activation)
    bias = Keyword.fetch!(opts, :bias)
    mask = Keyword.fetch!(opts, :mask)
    round_conv? = Keyword.fetch!(opts, :round_conv)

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

    has_bias? = bias != nil
    has_mask? = mask != nil
    eff_round_conv? = activation == :silu and round_conv?

    args =
      [x, weight, state] ++
        if(has_bias?, do: [bias], else: []) ++
        if(has_mask?, do: [mask], else: [])

    attrs = %{
      dilation: dil,
      activation: activation,
      has_bias?: has_bias?,
      has_mask?: has_mask?,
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

  defp bool_int(true), do: 1
  defp bool_int(false), do: 0
end
