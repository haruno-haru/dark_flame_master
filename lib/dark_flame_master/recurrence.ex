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

  @doc """
  Read-only speculative tree verification for the gated delta rule linear recurrence.

  Evaluates every node `i in 0..(M - 1)` along its ancestor chain in `parents` without
  copying or mutating `state`, producing `{y, delta_tape, k_tape, g_tape}` so the
  accepted path can later be committed via `gated_delta_commit_path/5`.

  ## Shapes

    * `q`, `k` - `{B, M, Hk, Dk}` (`:bf16`, `:f16`, or `:f32`, `1 <= M <= 32`,
      `32 <= Dk <= 512`, `rem(Dk, 32) == 0`)
    * `v` - `{B, M, Hv, Dv}` matching `q.type` (`rem(Hv, Hk) == 0`)
    * `g` - `{B, M, Hv}` (`:f32`)
    * `beta` - `{B, M, Hv}` (`q.type` or `:f32`)
    * `state` - `{B, Hv, Dv, Dk}` (`:f32`, strictly read-only)
    * `parents` - `{M}` (`:s32`, `parents[0] = -1`, `parents[i] in -1..(i - 1)`)

  Returns `{y, delta_tape, k_tape, g_tape}` with shapes `{B, M, Hv, Dv}` (`q.type`),
  `{B, M, Hv, Dv}` (`:f32`), `{B, M, Hk, Dk}` (`q.type`), and `{B, M, Hv}` (`:f32`).
  """
  deftransform gated_delta_verify_tree(q, k, v, g, beta, state, parents, opts \\ []) do
    do_gated_delta_verify_tree(q, k, v, g, beta, state, parents, opts)
  end

  @doc """
  Read-only speculative tree verification for fused `gated_delta_from_ab` recurrence.

  Computes `g` and `beta` from `(a, b, a_log, dt_bias)` in-kernel and evaluates every
  node along its `parents` ancestor chain without copying or mutating `state`.
  Returns `{y, delta_tape, k_tape, g_tape}`.
  """
  deftransform gated_delta_from_ab_verify_tree(
                 q,
                 k,
                 v,
                 a,
                 b,
                 a_log,
                 dt_bias,
                 state,
                 parents,
                 opts \\ []
               ) do
    do_gated_delta_from_ab_verify_tree(q, k, v, a, b, a_log, dt_bias, state, parents, opts)
  end

  @doc """
  Commits an accepted speculative tree path of rank `a` strictly in-place into `state`
  using the deferred tape produced by `gated_delta_verify_tree/8` or
  `gated_delta_from_ab_verify_tree/10`.

  ## Shapes

    * `k_tape` - `{B, M, Hk, Dk}` (`:bf16`, `:f16`, or `:f32`, `1 <= M <= 32`)
    * `delta_tape` - `{B, M, Hv, Dv}` (`:f32`)
    * `g_tape` - `{B, M, Hv}` (`:f32`)
    * `path_with_len` - `{1 + max_accept}` (`:s32`, `1 <= max_accept <= 32`) holding
      `[accept_len, n_0, ..., n_{max_accept - 1}]`
    * `state` - `{B, Hv, Dv, Dk}` (`:f32`, donated strictly in-place)

  Returns `new_state` with shape `{B, Hv, Dv, Dk}` (`:f32`).
  """
  deftransform gated_delta_commit_path(k_tape, delta_tape, g_tape, path_with_len, state) do
    do_gated_delta_commit_path(k_tape, delta_tape, g_tape, path_with_len, state)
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

  @doc false
  def do_gated_delta_verify_tree(
        %Nx.Tensor{} = q,
        %Nx.Tensor{} = k,
        %Nx.Tensor{} = v,
        %Nx.Tensor{} = g,
        %Nx.Tensor{} = beta,
        %Nx.Tensor{} = state,
        %Nx.Tensor{} = parents,
        opts
      )
      when is_list(opts) do
    opts = Keyword.validate!(opts, normalize_qk: false, eps: 1.0e-6)
    norm_qk? = Keyword.fetch!(opts, :normalize_qk)
    eps = Keyword.fetch!(opts, :eps)

    {b, m, hk, hv, dk, dv} = validate_qkv_state!(q, k, v, state, nil, norm_qk?, eps)
    validate_parents!(parents, m, "Recurrence.gated_delta_verify_tree/8")

    if g.shape != {b, m, hv} or g.type != {:f, 32} do
      raise ArgumentError,
            "Recurrence.gated_delta_verify_tree/8 requires g of shape #{inspect({b, m, hv})} and type {:f, 32}, got #{inspect(g.shape)} #{inspect(g.type)}"
    end

    if beta.shape != {b, m, hv} or beta.type not in [q.type, {:f, 32}] do
      raise ArgumentError,
            "Recurrence.gated_delta_verify_tree/8 requires beta of shape #{inspect({b, m, hv})} and type #{inspect(q.type)} or {:f, 32}, got #{inspect(beta.shape)} #{inspect(beta.type)}"
    end

    beta_is_f32? = beta.type == {:f, 32} and q.type != {:f, 32}

    attrs = %{
      mode: :direct,
      normalize_qk?: norm_qk?,
      eps: if(norm_qk?, do: eps * 1.0, else: 0.0),
      beta_is_f32?: beta_is_f32?,
      alog_is_f32?: false
    }

    y_tmpl = Nx.template({b, m, hv, dv}, q.type)
    dt_tmpl = Nx.template({b, m, hv, dv}, :f32)
    kt_tmpl = Nx.template({b, m, hk, dk}, q.type)
    gt_tmpl = Nx.template({b, m, hv}, :f32)

    fallback = fn q_, k_, v_, g_, beta_, parents_, st_ ->
      gated_delta_verify_tree_fallback(q_, k_, v_, g_, beta_, parents_, st_, norm_qk?, eps * 1.0)
    end

    Builtin.invoke(
      :gated_delta_verify_tree,
      [q, k, v, g, beta, parents, state],
      {y_tmpl, dt_tmpl, kt_tmpl, gt_tmpl},
      attrs,
      fallback: fallback,
      in_place: []
    )
  end

  @doc false
  def do_gated_delta_from_ab_verify_tree(
        %Nx.Tensor{} = q,
        %Nx.Tensor{} = k,
        %Nx.Tensor{} = v,
        %Nx.Tensor{} = a,
        %Nx.Tensor{} = b_in,
        %Nx.Tensor{} = a_log,
        %Nx.Tensor{} = dt_bias,
        %Nx.Tensor{} = state,
        %Nx.Tensor{} = parents,
        opts
      )
      when is_list(opts) do
    opts = Keyword.validate!(opts, normalize_qk: false, eps: 1.0e-6)
    norm_qk? = Keyword.fetch!(opts, :normalize_qk)
    eps = Keyword.fetch!(opts, :eps)

    {b, m, hk, hv, dk, dv} = validate_qkv_state!(q, k, v, state, nil, norm_qk?, eps)
    validate_parents!(parents, m, "Recurrence.gated_delta_from_ab_verify_tree/10")

    if a.shape != {b, m, hv} or a.type != q.type do
      raise ArgumentError,
            "Recurrence.gated_delta_from_ab_verify_tree/10 requires a of shape #{inspect({b, m, hv})} and type #{inspect(q.type)}, got #{inspect(a.shape)} #{inspect(a.type)}"
    end

    if b_in.shape != {b, m, hv} or b_in.type != q.type do
      raise ArgumentError,
            "Recurrence.gated_delta_from_ab_verify_tree/10 requires b of shape #{inspect({b, m, hv})} and type #{inspect(q.type)}, got #{inspect(b_in.shape)} #{inspect(b_in.type)}"
    end

    if a_log.shape != {hv} or a_log.type not in [q.type, {:f, 32}] do
      raise ArgumentError,
            "Recurrence.gated_delta_from_ab_verify_tree/10 requires a_log of shape {#{hv}} and type #{inspect(q.type)} or {:f, 32}, got #{inspect(a_log.shape)} #{inspect(a_log.type)}"
    end

    if dt_bias.shape != {hv} or dt_bias.type != q.type do
      raise ArgumentError,
            "Recurrence.gated_delta_from_ab_verify_tree/10 requires dt_bias of shape {#{hv}} and type #{inspect(q.type)}, got #{inspect(dt_bias.shape)} #{inspect(dt_bias.type)}"
    end

    alog_is_f32? = a_log.type == {:f, 32} and q.type != {:f, 32}

    attrs = %{
      mode: :from_ab,
      normalize_qk?: norm_qk?,
      eps: if(norm_qk?, do: eps * 1.0, else: 0.0),
      beta_is_f32?: false,
      alog_is_f32?: alog_is_f32?
    }

    y_tmpl = Nx.template({b, m, hv, dv}, q.type)
    dt_tmpl = Nx.template({b, m, hv, dv}, :f32)
    kt_tmpl = Nx.template({b, m, hk, dk}, q.type)
    gt_tmpl = Nx.template({b, m, hv}, :f32)

    fallback = fn q_, k_, v_, a_, b_, alog_, dtb_, parents_, st_ ->
      {g_, beta_} = compute_g_beta_fallback(a_, b_, alog_, dtb_, q_.type)
      gated_delta_verify_tree_fallback(q_, k_, v_, g_, beta_, parents_, st_, norm_qk?, eps * 1.0)
    end

    Builtin.invoke(
      :gated_delta_verify_tree,
      [q, k, v, a, b_in, a_log, dt_bias, parents, state],
      {y_tmpl, dt_tmpl, kt_tmpl, gt_tmpl},
      attrs,
      fallback: fallback,
      in_place: []
    )
  end

  @doc false
  def do_gated_delta_commit_path(
        %Nx.Tensor{} = k_tape,
        %Nx.Tensor{} = delta_tape,
        %Nx.Tensor{} = g_tape,
        %Nx.Tensor{} = path_with_len,
        %Nx.Tensor{} = state
      ) do
    unless k_tape.type in @float_types do
      raise ArgumentError,
            "Recurrence.gated_delta_commit_path/5 requires :bf16, :f16, or :f32 k_tape, got: #{inspect(k_tape.type)}"
    end

    unless tuple_size(k_tape.shape) == 4 and tuple_size(delta_tape.shape) == 4 and
             tuple_size(g_tape.shape) == 3 do
      raise ArgumentError,
            "Recurrence.gated_delta_commit_path/5 requires rank-4 k_tape/delta_tape and rank-3 g_tape"
    end

    {b, m, hk, dk} = k_tape.shape
    {bd, md, hv, dv} = delta_tape.shape

    if m < 1 or m > 32 do
      raise ArgumentError,
            "Recurrence.gated_delta_commit_path/5 requires 1 <= M <= 32, got M=#{m}"
    end

    if bd != b or md != m or delta_tape.type != {:f, 32} do
      raise ArgumentError,
            "Recurrence.gated_delta_commit_path/5 requires :f32 delta_tape of shape #{inspect({b, m, hv, dv})}, got #{inspect(delta_tape.shape)} #{inspect(delta_tape.type)}"
    end

    if g_tape.shape != {b, m, hv} or g_tape.type != {:f, 32} do
      raise ArgumentError,
            "Recurrence.gated_delta_commit_path/5 requires :f32 g_tape of shape #{inspect({b, m, hv})}, got #{inspect(g_tape.shape)} #{inspect(g_tape.type)}"
    end

    if hk <= 0 or hv <= 0 or rem(hv, hk) != 0 do
      raise ArgumentError,
            "Recurrence.gated_delta_commit_path/5 requires Hv (#{hv}) divisible by Hk (#{hk})"
    end

    if dk < 32 or dk > 512 or rem(dk, 32) != 0 or dv <= 0 do
      raise ArgumentError,
            "Recurrence.gated_delta_commit_path/5 requires 32 <= Dk <= 512 with rem(Dk, 32) == 0 and Dv > 0, got Dk=#{dk}, Dv=#{dv}"
    end

    if state.shape != {b, hv, dv, dk} or state.type != {:f, 32} do
      raise ArgumentError,
            "Recurrence.gated_delta_commit_path/5 requires :f32 state of shape #{inspect({b, hv, dv, dk})}, got #{inspect(state.shape)} #{inspect(state.type)}"
    end

    unless tuple_size(path_with_len.shape) == 1 and path_with_len.type == {:s, 32} do
      raise ArgumentError,
            "Recurrence.gated_delta_commit_path/5 requires rank-1 :s32 path_with_len, got #{inspect(path_with_len.shape)} #{inspect(path_with_len.type)}"
    end

    {plen} = path_with_len.shape
    max_accept = plen - 1

    if max_accept < 1 or max_accept > 32 do
      raise ArgumentError,
            "Recurrence.gated_delta_commit_path/5 requires path_with_len length in 2..33 (1 <= max_accept <= 32), got #{plen}"
    end

    Builtin.invoke(
      :gated_delta_commit_path,
      [k_tape, delta_tape, g_tape, path_with_len, state],
      Nx.to_template(state),
      %{},
      fallback: &gated_delta_commit_path_fallback/5,
      in_place: [{0, 4, :strict}]
    )
  end

  defp validate_parents!(parents, m, label) do
    if m < 1 or m > 32 do
      raise ArgumentError, "#{label} requires 1 <= M <= 32, got M=#{m}"
    end

    unless match?(%Nx.Tensor{}, parents) and parents.shape == {m} and parents.type == {:s, 32} do
      raise ArgumentError,
            "#{label} requires :s32 parents of shape {#{m}}, got #{inspect(parents.shape)} #{inspect(parents.type)}"
    end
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

  defp gated_delta_verify_tree_fallback(q, k, v, g, beta, parents, state, norm_qk?, eps) do
    {b, m, hk, dk} = q.shape
    {_bv, _mv, hv, dv} = v.shape
    type = q.type

    {q_norm, k_norm} =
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

    k_tape = k_norm
    g_tape = Nx.as_type(g, :f32)

    repeat_factor = div(hv, hk)

    {q_exp, k_exp} =
      if repeat_factor > 1 do
        q_r =
          q_norm
          |> Nx.reshape({b, m, hk, 1, dk})
          |> Nx.broadcast({b, m, hk, repeat_factor, dk})
          |> Nx.reshape({b, m, hv, dk})

        k_r =
          k_norm
          |> Nx.reshape({b, m, hk, 1, dk})
          |> Nx.broadcast({b, m, hk, repeat_factor, dk})
          |> Nx.reshape({b, m, hv, dk})

        {q_r, k_r}
      else
        {q_norm, k_norm}
      end

    q_f32 = Nx.as_type(q_exp, :f32)
    k_f32 = Nx.as_type(k_exp, :f32)
    v_f32 = Nx.as_type(v, :f32)
    beta_f32 = Nx.as_type(beta, :f32)

    idx = Nx.iota({m}, type: :s32)
    valid_p = Nx.logical_and(Nx.greater_equal(parents, 0), Nx.less(parents, idx))
    p_safe = Nx.select(valid_p, parents, -1)

    init_states = Nx.reshape(state, {1, b, hv, dv, dk})

    {ys_rev, deltas_rev, _states_buf} =
      Enum.reduce(0..(m - 1), {[], [], init_states}, fn i, {acc_y, acc_d, st_buf} ->
        st_idx = p_safe |> Nx.slice([i], [1]) |> Nx.add(1)
        st_parent = st_buf |> Nx.take(st_idx, axis: 0) |> Nx.reshape({b, hv, dv, dk})

        qi = q_f32 |> Nx.slice([0, i, 0, 0], [b, 1, hv, dk]) |> Nx.reshape({b, hv, 1, dk})
        ki = k_f32 |> Nx.slice([0, i, 0, 0], [b, 1, hv, dk]) |> Nx.reshape({b, hv, 1, dk})
        vi = v_f32 |> Nx.slice([0, i, 0, 0], [b, 1, hv, dv]) |> Nx.reshape({b, hv, dv})
        gi = g_tape |> Nx.slice([0, i, 0], [b, 1, hv]) |> Nx.reshape({b, hv, 1, 1})
        bi = beta_f32 |> Nx.slice([0, i, 0], [b, 1, hv]) |> Nx.reshape({b, hv, 1})

        s_dec = Nx.multiply(st_parent, gi)
        kv_mem = s_dec |> Nx.multiply(ki) |> Nx.sum(axes: [-1])
        delta_i = Nx.multiply(Nx.subtract(vi, kv_mem), bi)
        s_new = Nx.add(s_dec, Nx.multiply(ki, Nx.reshape(delta_i, {b, hv, dv, 1})))

        yi =
          s_new
          |> Nx.multiply(qi)
          |> Nx.sum(axes: [-1])
          |> Nx.as_type(type)
          |> Nx.reshape({b, 1, hv, dv})

        di = Nx.reshape(delta_i, {b, 1, hv, dv})
        next_buf = Nx.concatenate([st_buf, Nx.reshape(s_new, {1, b, hv, dv, dk})], axis: 0)
        {[yi | acc_y], [di | acc_d], next_buf}
      end)

    y = ys_rev |> Enum.reverse() |> Nx.concatenate(axis: 1)
    delta_tape = deltas_rev |> Enum.reverse() |> Nx.concatenate(axis: 1)
    {y, delta_tape, k_tape, g_tape}
  end

  defp gated_delta_commit_path_fallback(k_tape, delta_tape, g_tape, path_with_len, state) do
    {b, m, hk, dk} = k_tape.shape
    {_bd, _md, hv, dv} = delta_tape.shape
    {plen} = path_with_len.shape
    max_a = min(plen - 1, m)

    repeat_factor = div(hv, hk)

    k_exp_f32 =
      if repeat_factor > 1 do
        k_tape
        |> Nx.reshape({b, m, hk, 1, dk})
        |> Nx.broadcast({b, m, hk, repeat_factor, dk})
        |> Nx.reshape({b, m, hv, dk})
        |> Nx.as_type(:f32)
      else
        Nx.as_type(k_tape, :f32)
      end

    a =
      path_with_len
      |> Nx.slice([0], [1])
      |> Nx.reshape({})
      |> Nx.as_type(:s32)
      |> Nx.max(0)
      |> Nx.min(max_a)

    Enum.reduce(0..(max_a - 1), state, fn j, st ->
      active = Nx.less(Nx.tensor(j, type: :s32), a)

      node_idx =
        path_with_len
        |> Nx.slice([1 + j], [1])
        |> Nx.as_type(:s32)
        |> Nx.max(0)
        |> Nx.min(m - 1)

      kj = k_exp_f32 |> Nx.take(node_idx, axis: 1) |> Nx.reshape({b, hv, 1, dk})
      dj = delta_tape |> Nx.take(node_idx, axis: 1) |> Nx.reshape({b, hv, dv, 1})
      gj = g_tape |> Nx.take(node_idx, axis: 1) |> Nx.reshape({b, hv, 1, 1})
      cand = Nx.add(Nx.multiply(st, gj), Nx.multiply(kj, dj))
      Nx.select(Nx.broadcast(active, {b, hv, dv, dk}), cand, st)
    end)
  end
end
