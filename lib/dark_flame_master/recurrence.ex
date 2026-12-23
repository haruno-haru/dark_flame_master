defmodule DarkFlameMaster.Recurrence do
  @moduledoc """
  Linear recurrence primitives with native Metal 4 kernels and pure `Nx` fallbacks.
  """

  import Nx.Defn, only: [deftransform: 2]

  alias DarkFlameMaster.CustomKernel.Builtin

  @float_types [{:bf, 16}, {:f, 16}, {:f, 32}]

  @doc """
  Gated delta rule linear recurrence over a sequence `{B, T, ...}` with an `f32` state matrix.

  ## Shapes

    * `q`, `k` - `{B, T, Hk, Dk}` (`:bf16`, `:f16`, or `:f32`, with `32 <= Dk <= 512`, `rem(Dk, 32) == 0`)
    * `v` - `{B, T, Hv, Dv}` matching `q.type` (`rem(Hv, Hk) == 0`)
    * `g` - `{B, T, Hv}` (`:f32` scalar decay gate per head)
    * `beta` - `{B, T, Hv}` (`q.type` or `:f32` step size per head)
    * `state` - `{B, Hv, Dv, Dk}` (`:f32`, donated in-place when unique)

  ## Options

    * `:mask` - optional `{B, T}` `:u8` mask (`0` freezes state and writes zero output)
    * `:normalize_qk` - apply L2-RMS normalization to `q` and `k` with `Dk**-0.5` readout
      scaling folded into `q` (default `false`)
    * `:eps` - non-negative epsilon used when `:normalize_qk` is `true` (default `1.0e-6`)

  Returns `{y, new_state}` with shapes `{B, T, Hv, Dv}` (`q.type`) and `{B, Hv, Dv, Dk}` (`:f32`).
  """
  deftransform gated_delta(q, k, v, g, beta, state, opts \\ []) do
    do_gated_delta(q, k, v, g, beta, state, opts)
  end

  @doc """
  Fused gated delta rule recurrence computing `g = exp(-exp(f32(a_log)) * softplus(a + dt_bias))`
  and `beta = sigmoid(b)` in-kernel without intermediate tensors.

  ## Shapes

    * `q`, `k` - `{B, T, Hk, Dk}` (`:bf16`, `:f16`, or `:f32`)
    * `v` - `{B, T, Hv, Dv}` matching `q.type` (`rem(Hv, Hk) == 0`)
    * `a`, `b` - `{B, T, Hv}` matching `q.type`
    * `a_log` - `{Hv}` (`q.type` or `:f32`)
    * `dt_bias` - `{Hv}` matching `q.type`
    * `state` - `{B, Hv, Dv, Dk}` (`:f32`, donated in-place when unique)

  Accepts the same `:mask`, `:normalize_qk`, and `:eps` options as `gated_delta/7`.
  """
  deftransform gated_delta_from_ab(q, k, v, a, b, a_log, dt_bias, state, opts \\ []) do
    do_gated_delta_from_ab(q, k, v, a, b, a_log, dt_bias, state, opts)
  end

  @doc false
  def do_gated_delta(
        %Nx.Tensor{} = q,
        %Nx.Tensor{} = k,
        %Nx.Tensor{} = v,
        %Nx.Tensor{} = g,
        %Nx.Tensor{} = beta,
        %Nx.Tensor{} = state,
        opts
      )
      when is_list(opts) do
    opts = Keyword.validate!(opts, mask: nil, normalize_qk: false, eps: 1.0e-6)
    mask = Keyword.fetch!(opts, :mask)
    norm_qk? = Keyword.fetch!(opts, :normalize_qk)
    eps = Keyword.fetch!(opts, :eps)

    {b, t, _hk, hv, _dk, dv} = validate_qkv_state!(q, k, v, state, mask, norm_qk?, eps)

    if g.shape != {b, t, hv} or g.type != {:f, 32} do
      raise ArgumentError,
            "Recurrence.gated_delta/7 requires g of shape #{inspect({b, t, hv})} and type {:f, 32}, got #{inspect(g.shape)} #{inspect(g.type)}"
    end

    if beta.shape != {b, t, hv} or beta.type not in [q.type, {:f, 32}] do
      raise ArgumentError,
            "Recurrence.gated_delta/7 requires beta of shape #{inspect({b, t, hv})} and type #{inspect(q.type)} or {:f, 32}, got #{inspect(beta.shape)} #{inspect(beta.type)}"
    end

    has_mask? = mask != nil
    beta_is_f32? = beta.type == {:f, 32} and q.type != {:f, 32}
    args = [q, k, v, g, beta, state] ++ if(has_mask?, do: [mask], else: [])

    attrs = %{
      mode: :direct,
      normalize_qk?: norm_qk?,
      eps: if(norm_qk?, do: eps * 1.0, else: 0.0),
      beta_is_f32?: beta_is_f32?,
      alog_is_f32?: false,
      has_mask?: has_mask?
    }

    y_tmpl = Nx.template({b, t, hv, dv}, q.type)
    st_tmpl = Nx.to_template(state)

    fallback = build_direct_fallback(norm_qk?, eps * 1.0, has_mask?)

    Builtin.invoke(
      :gated_delta,
      args,
      {y_tmpl, st_tmpl},
      attrs,
      fallback: fallback,
      in_place: [{1, 5, :strict}]
    )
  end

  @doc false
  def do_gated_delta_from_ab(
        %Nx.Tensor{} = q,
        %Nx.Tensor{} = k,
        %Nx.Tensor{} = v,
        %Nx.Tensor{} = a,
        %Nx.Tensor{} = b_in,
        %Nx.Tensor{} = a_log,
        %Nx.Tensor{} = dt_bias,
        %Nx.Tensor{} = state,
        opts
      )
      when is_list(opts) do
    opts = Keyword.validate!(opts, mask: nil, normalize_qk: false, eps: 1.0e-6)
    mask = Keyword.fetch!(opts, :mask)
    norm_qk? = Keyword.fetch!(opts, :normalize_qk)
    eps = Keyword.fetch!(opts, :eps)

    {b, t, _hk, hv, _dk, dv} = validate_qkv_state!(q, k, v, state, mask, norm_qk?, eps)

    if a.shape != {b, t, hv} or a.type != q.type do
      raise ArgumentError,
            "Recurrence.gated_delta_from_ab/9 requires a of shape #{inspect({b, t, hv})} and type #{inspect(q.type)}, got #{inspect(a.shape)} #{inspect(a.type)}"
    end

    if b_in.shape != {b, t, hv} or b_in.type != q.type do
      raise ArgumentError,
            "Recurrence.gated_delta_from_ab/9 requires b of shape #{inspect({b, t, hv})} and type #{inspect(q.type)}, got #{inspect(b_in.shape)} #{inspect(b_in.type)}"
    end

    if a_log.shape != {hv} or a_log.type not in [q.type, {:f, 32}] do
      raise ArgumentError,
            "Recurrence.gated_delta_from_ab/9 requires a_log of shape {#{hv}} and type #{inspect(q.type)} or {:f, 32}, got #{inspect(a_log.shape)} #{inspect(a_log.type)}"
    end

    if dt_bias.shape != {hv} or dt_bias.type != q.type do
      raise ArgumentError,
            "Recurrence.gated_delta_from_ab/9 requires dt_bias of shape {#{hv}} and type #{inspect(q.type)}, got #{inspect(dt_bias.shape)} #{inspect(dt_bias.type)}"
    end

    has_mask? = mask != nil
    alog_is_f32? = a_log.type == {:f, 32} and q.type != {:f, 32}
    args = [q, k, v, a, b_in, a_log, dt_bias, state] ++ if(has_mask?, do: [mask], else: [])

    attrs = %{
      mode: :from_ab,
      normalize_qk?: norm_qk?,
      eps: if(norm_qk?, do: eps * 1.0, else: 0.0),
      beta_is_f32?: false,
      alog_is_f32?: alog_is_f32?,
      has_mask?: has_mask?
    }

    y_tmpl = Nx.template({b, t, hv, dv}, q.type)
    st_tmpl = Nx.to_template(state)

    fallback = build_from_ab_fallback(norm_qk?, eps * 1.0, has_mask?)

    Builtin.invoke(
      :gated_delta,
      args,
      {y_tmpl, st_tmpl},
      attrs,
      fallback: fallback,
      in_place: [{1, 7, :strict}]
    )
  end

  defp validate_qkv_state!(q, k, v, state, mask, norm_qk?, eps) do
    unless q.type in @float_types do
      raise ArgumentError,
            "Recurrence.gated_delta requires :bf16, :f16, or :f32 q/k/v, got: #{inspect(q.type)}"
    end

    unless is_boolean(norm_qk?) do
      raise ArgumentError,
            "Recurrence.gated_delta :normalize_qk must be a boolean, got: #{inspect(norm_qk?)}"
    end

    unless is_number(eps) and eps >= 0 do
      raise ArgumentError,
            "Recurrence.gated_delta :eps must be a non-negative number, got: #{inspect(eps)}"
    end

    unless tuple_size(q.shape) == 4 and tuple_size(k.shape) == 4 and tuple_size(v.shape) == 4 do
      raise ArgumentError,
            "Recurrence.gated_delta requires rank-4 q, k, v tensors, got #{inspect(q.shape)}, #{inspect(k.shape)}, #{inspect(v.shape)}"
    end

    {b, t, hk, dk} = q.shape
    {bv, tv, hv, dv} = v.shape

    if k.shape != q.shape or k.type != q.type do
      raise ArgumentError,
            "Recurrence.gated_delta requires k to match q shape #{inspect(q.shape)} and type #{inspect(q.type)}"
    end

    if bv != b or tv != t or v.type != q.type do
      raise ArgumentError,
            "Recurrence.gated_delta requires v batch/seq/type to match q, got #{inspect(v.shape)} #{inspect(v.type)}"
    end

    if hk <= 0 or hv <= 0 or rem(hv, hk) != 0 do
      raise ArgumentError,
            "Recurrence.gated_delta requires Hv (#{hv}) divisible by Hk (#{hk})"
    end

    if dk < 32 or dk > 512 or rem(dk, 32) != 0 or dv <= 0 do
      raise ArgumentError,
            "Recurrence.gated_delta requires 32 <= Dk <= 512 with rem(Dk, 32) == 0 and Dv > 0, got Dk=#{dk}, Dv=#{dv}"
    end

    if state.shape != {b, hv, dv, dk} or state.type != {:f, 32} do
      raise ArgumentError,
            "Recurrence.gated_delta requires f32 state of shape #{inspect({b, hv, dv, dk})}, got #{inspect(state.shape)} #{inspect(state.type)}"
    end

    if mask != nil do
      unless match?(%Nx.Tensor{}, mask) and mask.shape == {b, t} and mask.type == {:u, 8} do
        raise ArgumentError,
              "Recurrence.gated_delta :mask must be a :u8 tensor of shape #{inspect({b, t})}"
      end
    end

    {b, t, hk, hv, dk, dv}
  end

  ## Pure-Nx Fallbacks

  defp build_direct_fallback(norm_qk?, eps, false) do
    fn q, k, v, g, beta, state ->
      gated_delta_fallback(q, k, v, g, beta, state, nil, norm_qk?, eps)
    end
  end

  defp build_direct_fallback(norm_qk?, eps, true) do
    fn q, k, v, g, beta, state, mask ->
      gated_delta_fallback(q, k, v, g, beta, state, mask, norm_qk?, eps)
    end
  end

  defp build_from_ab_fallback(norm_qk?, eps, false) do
    fn q, k, v, a, b_in, a_log, dt_bias, state ->
      {g, beta} = compute_g_beta_fallback(a, b_in, a_log, dt_bias, q.type)
      gated_delta_fallback(q, k, v, g, beta, state, nil, norm_qk?, eps)
    end
  end

  defp build_from_ab_fallback(norm_qk?, eps, true) do
    fn q, k, v, a, b_in, a_log, dt_bias, state, mask ->
      {g, beta} = compute_g_beta_fallback(a, b_in, a_log, dt_bias, q.type)
      gated_delta_fallback(q, k, v, g, beta, state, mask, norm_qk?, eps)
    end
  end

  defp compute_g_beta_fallback(a, b_in, a_log, dt_bias, type) do
    hv = elem(dt_bias.shape, 0)
    dt_b = Nx.reshape(dt_bias, {1, 1, hv})

    u =
      Nx.add(Nx.as_type(a, :f32), Nx.as_type(dt_b, :f32)) |> Nx.as_type(type) |> Nx.as_type(:f32)

    zero = Nx.tensor(0.0, type: :f32)
    alog_b = a_log |> Nx.as_type(:f32) |> Nx.reshape({1, 1, hv})
    any_nan = Nx.logical_or(Nx.is_nan(u), Nx.is_nan(alog_b))
    u_safe = Nx.select(any_nan, zero, u)
    alog_safe = Nx.select(any_nan, zero, alog_b)

    # Compute log(softplus(u)) in f32 across all tails so exp(a_log) * softplus(u) ==
    # exp(a_log + log_sp) never overflows or underflows for extreme a_log or large u.
    one = Nx.tensor(1.0, type: :f32)
    neg_tail = Nx.less_equal(u_safe, -18.0)
    pos_tail = Nx.greater_equal(u_safe, 20.0)
    u_pos_safe = Nx.select(pos_tail, u_safe, one)
    log_pos = Nx.log(u_pos_safe)

    maxv = Nx.max(u_safe, zero)
    minv = Nx.min(u_safe, zero)
    e_diff = Nx.exp(Nx.subtract(minv, maxv))
    u1 = Nx.add(1.0, e_diff)

    log1p_e =
      Nx.select(
        Nx.equal(u1, 1.0),
        e_diff,
        Nx.multiply(Nx.log(u1), Nx.divide(e_diff, Nx.subtract(u1, 1.0)))
      )

    sp = Nx.add(maxv, log1p_e)
    sp_safe = Nx.max(sp, Nx.tensor(1.0e-30, type: :f32))
    log_sp = Nx.select(neg_tail, u_safe, Nx.select(pos_tail, log_pos, Nx.log(sp_safe)))
    log_space_g = Nx.exp(Nx.negate(Nx.exp(Nx.add(alog_safe, log_sp))))

    mid_normal =
      Nx.logical_and(
        Nx.logical_not(Nx.logical_or(neg_tail, pos_tail)),
        Nx.less_equal(Nx.abs(alog_safe), 80.0)
      )

    alog_mid = Nx.select(mid_normal, alog_safe, zero)
    direct_g = Nx.exp(Nx.negate(Nx.multiply(Nx.exp(alog_mid), sp)))
    g = Nx.select(any_nan, Nx.Constants.nan(:f32), Nx.select(mid_normal, direct_g, log_space_g))

    bf = Nx.as_type(b_in, :f32)
    en = Nx.exp(Nx.negate(Nx.abs(bf)))
    denom = Nx.add(1.0, en)
    pos_sig = Nx.divide(1.0, denom)
    neg_sig = Nx.divide(en, denom)
    beta = Nx.select(Nx.greater_equal(bf, zero), pos_sig, neg_sig) |> Nx.as_type(type)
    {g, beta}
  end

  defp gated_delta_fallback(q, _k, v, _g, _beta, state, _mask, _norm_qk?, _eps)
       when elem(q.shape, 1) == 0 do
    {v, state}
  end

  defp gated_delta_fallback(q, k, v, g, beta, state, mask, norm_qk?, eps) do
    {b, t, hk, dk} = q.shape
    {_bv, _tv, hv, dv} = v.shape
    type = q.type

    {q, k} =
      if norm_qk? do
        rms_eps = Nx.tensor(eps / dk, type: :f32)
        q_scale = Nx.tensor(1.0 / dk, type: :f32)
        k_scale = Nx.tensor(:math.pow(dk, -0.5), type: type) |> Nx.as_type(:f32)

        q_f = Nx.as_type(q, :f32)

        q_rn =
          Nx.multiply(
            q_f,
            Nx.rsqrt(Nx.add(Nx.mean(Nx.multiply(q_f, q_f), axes: [-1], keep_axes: true), rms_eps))
          )
          |> Nx.as_type(type)
          |> Nx.as_type(:f32)

        k_f = Nx.as_type(k, :f32)

        k_rn =
          Nx.multiply(
            k_f,
            Nx.rsqrt(Nx.add(Nx.mean(Nx.multiply(k_f, k_f), axes: [-1], keep_axes: true), rms_eps))
          )
          |> Nx.as_type(type)
          |> Nx.as_type(:f32)

        {Nx.multiply(q_rn, q_scale) |> Nx.as_type(type),
         Nx.multiply(k_rn, k_scale) |> Nx.as_type(type)}
      else
        {q, k}
      end

    repeat_factor = div(hv, hk)

    {q_exp, k_exp} =
      if repeat_factor > 1 do
        q_r =
          q
          |> Nx.reshape({b, t, hk, 1, dk})
          |> Nx.broadcast({b, t, hk, repeat_factor, dk})
          |> Nx.reshape({b, t, hv, dk})

        k_r =
          k
          |> Nx.reshape({b, t, hk, 1, dk})
          |> Nx.broadcast({b, t, hk, repeat_factor, dk})
          |> Nx.reshape({b, t, hv, dk})

        {q_r, k_r}
      else
        {q, k}
      end

    q_f32 = Nx.as_type(q_exp, :f32)
    k_f32 = Nx.as_type(k_exp, :f32)
    v_f32 = Nx.as_type(v, :f32)
    g_f32 = Nx.as_type(g, :f32)
    beta_f32 = Nx.as_type(beta, :f32)

    if match?(%Nx.Defn.Expr{}, q_f32.data) and t > 1 do
      gated_delta_while_fallback(
        q_f32,
        k_f32,
        v_f32,
        g_f32,
        beta_f32,
        state,
        mask,
        type,
        b,
        t,
        hv,
        dk,
        dv
      )
    else
      gated_delta_unrolled_fallback(
        q_f32,
        k_f32,
        v_f32,
        g_f32,
        beta_f32,
        state,
        mask,
        type,
        b,
        t,
        hv,
        dk,
        dv
      )
    end
  end

  defp gated_delta_step_tensors(
         q_f32,
         k_f32,
         v_f32,
         g_f32,
         beta_f32,
         st,
         mask,
         tau,
         type,
         b,
         hv,
         dk,
         dv
       ) do
    qt = q_f32 |> Nx.slice([0, tau, 0, 0], [b, 1, hv, dk]) |> Nx.reshape({b, hv, 1, dk})
    kt = k_f32 |> Nx.slice([0, tau, 0, 0], [b, 1, hv, dk]) |> Nx.reshape({b, hv, 1, dk})
    vt = v_f32 |> Nx.slice([0, tau, 0, 0], [b, 1, hv, dv]) |> Nx.reshape({b, hv, dv})
    gt = g_f32 |> Nx.slice([0, tau, 0], [b, 1, hv]) |> Nx.reshape({b, hv, 1, 1})
    bt = beta_f32 |> Nx.slice([0, tau, 0], [b, 1, hv]) |> Nx.reshape({b, hv, 1})

    s_dec = Nx.multiply(st, gt)
    kv_mem = s_dec |> Nx.multiply(kt) |> Nx.sum(axes: [-1])
    delta = Nx.multiply(Nx.subtract(vt, kv_mem), bt) |> Nx.reshape({b, hv, dv, 1})
    s_new = Nx.add(s_dec, Nx.multiply(kt, delta))

    yt =
      s_new
      |> Nx.multiply(qt)
      |> Nx.sum(axes: [-1])
      |> Nx.as_type(type)
      |> Nx.reshape({b, 1, hv, dv})

    if mask != nil do
      zero_y = Nx.broadcast(Nx.tensor(0.0, type: type), {b, 1, hv, dv})
      mt = mask |> Nx.slice([0, tau], [b, 1]) |> Nx.not_equal(0)
      mt_st = mt |> Nx.reshape({b, 1, 1, 1}) |> Nx.broadcast({b, hv, dv, dk})
      mt_y = mt |> Nx.reshape({b, 1, 1, 1}) |> Nx.broadcast({b, 1, hv, dv})
      {Nx.select(mt_y, yt, zero_y), Nx.select(mt_st, s_new, st)}
    else
      {yt, s_new}
    end
  end

  defp gated_delta_unrolled_fallback(
         q_f32,
         k_f32,
         v_f32,
         g_f32,
         beta_f32,
         state,
         mask,
         type,
         b,
         t,
         hv,
         dk,
         dv
       ) do
    {ys_rev, final_state} =
      Enum.reduce(0..(t - 1), {[], state}, fn tau, {acc_ys, st} ->
        {yt, s_next} =
          gated_delta_step_tensors(
            q_f32,
            k_f32,
            v_f32,
            g_f32,
            beta_f32,
            st,
            mask,
            tau,
            type,
            b,
            hv,
            dk,
            dv
          )

        {[yt | acc_ys], s_next}
      end)

    y = ys_rev |> Enum.reverse() |> Nx.concatenate(axis: 1)
    {y, final_state}
  end

  defp gated_delta_while_fallback(
         q_f32,
         k_f32,
         v_f32,
         g_f32,
         beta_f32,
         state,
         nil,
         type,
         b,
         t,
         hv,
         dk,
         dv
       ) do
    y_init = Nx.broadcast(Nx.tensor(0.0, type: type), {b, t, hv, dv})
    tau_init = Nx.tensor(0, type: :s32)
    initial = {tau_init, state, y_init, q_f32, k_f32, v_f32, g_f32, beta_f32}

    {_tau, final_state, y_out, _q, _k, _v, _g, _beta} =
      Nx.Defn.Expr.defn_while(
        __ENV__.file,
        __ENV__.line,
        initial,
        :none,
        fn
          :condition, {tau, _st, _y, _qw, _kw, _vw, _gw, _bw} ->
            Nx.less(tau, t)

          :body, {tau, st, y_acc, qw, kw, vw, gw, bw} ->
            {yt, s_next} =
              gated_delta_step_tensors(qw, kw, vw, gw, bw, st, nil, tau, type, b, hv, dk, dv)

            y_next = Nx.put_slice(y_acc, [0, tau, 0, 0], yt)
            {Nx.add(tau, 1), s_next, y_next, qw, kw, vw, gw, bw}
        end,
        []
      )

    {y_out, final_state}
  end

  defp gated_delta_while_fallback(
         q_f32,
         k_f32,
         v_f32,
         g_f32,
         beta_f32,
         state,
         mask,
         type,
         b,
         t,
         hv,
         dk,
         dv
       ) do
    y_init = Nx.broadcast(Nx.tensor(0.0, type: type), {b, t, hv, dv})
    tau_init = Nx.tensor(0, type: :s32)
    initial = {tau_init, state, y_init, q_f32, k_f32, v_f32, g_f32, beta_f32, mask}

    {_tau, final_state, y_out, _q, _k, _v, _g, _beta, _m} =
      Nx.Defn.Expr.defn_while(
        __ENV__.file,
        __ENV__.line,
        initial,
        :none,
        fn
          :condition, {tau, _st, _y, _qw, _kw, _vw, _gw, _bw, _mw} ->
            Nx.less(tau, t)

          :body, {tau, st, y_acc, qw, kw, vw, gw, bw, mw} ->
            {yt, s_next} =
              gated_delta_step_tensors(qw, kw, vw, gw, bw, st, mw, tau, type, b, hv, dk, dv)

            y_next = Nx.put_slice(y_acc, [0, tau, 0, 0], yt)
            {Nx.add(tau, 1), s_next, y_next, qw, kw, vw, gw, bw, mw}
        end,
        []
      )

    {y_out, final_state}
  end
end
