defmodule DarkFlameMaster.Codegen.MSL.Ops do
  @moduledoc false

  import Bitwise

  alias DarkFlameMaster.{SymDim, Types}

  @f32_max 3.4028234663852886e38
  @f16_max 65504.0

  @supported_types [
    {:bf, 16},
    {:f, 16},
    {:f, 32},
    {:s, 8},
    {:s, 16},
    {:s, 32},
    {:s, 64},
    {:u, 8},
    {:u, 16},
    {:u, 32},
    {:u, 64}
  ]

  @doc """
  Returns true iff `type` is natively supported by the Metal MSL JIT emitter.
  """
  @spec supported_type?(term()) :: boolean()
  def supported_type?(type), do: type in @supported_types

  @doc """
  Returns the MSL scalar type name for an Nx type tuple.
  """
  @spec msl_type(Types.nx_type()) :: {:ok, binary()} | :unsupported
  def msl_type({:bf, 16}), do: {:ok, "bfloat"}
  def msl_type({:f, 16}), do: {:ok, "half"}
  def msl_type({:f, 32}), do: {:ok, "float"}
  def msl_type({:s, 8}), do: {:ok, "int8_t"}
  def msl_type({:s, 16}), do: {:ok, "int16_t"}
  def msl_type({:s, 32}), do: {:ok, "int32_t"}
  def msl_type({:s, 64}), do: {:ok, "int64_t"}
  def msl_type({:u, 8}), do: {:ok, "uint8_t"}
  def msl_type({:u, 16}), do: {:ok, "uint16_t"}
  def msl_type({:u, 32}), do: {:ok, "uint32_t"}
  def msl_type({:u, 64}), do: {:ok, "uint64_t"}
  def msl_type(_), do: :unsupported

  @spec msl_type!(Types.nx_type()) :: binary()
  def msl_type!(type) do
    case msl_type(type) do
      {:ok, name} -> name
      :unsupported -> raise ArgumentError, "unsupported MSL type: #{inspect(type)}"
    end
  end

  @spec unsigned_msl_type(Types.nx_type()) :: binary()
  def unsigned_msl_type({_, 8}), do: "uint8_t"
  def unsigned_msl_type({_, 16}), do: "uint16_t"
  def unsigned_msl_type({_, 32}), do: "uint32_t"
  def unsigned_msl_type({_, 64}), do: "uint64_t"

  @spec int_suffix(Types.nx_type()) :: binary()
  def int_suffix({:s, 8}), do: "s8"
  def int_suffix({:s, 16}), do: "s16"
  def int_suffix({:s, 32}), do: "s32"
  def int_suffix({:s, 64}), do: "s64"
  def int_suffix({:u, 8}), do: "u8"
  def int_suffix({:u, 16}), do: "u16"
  def int_suffix({:u, 32}), do: "u32"
  def int_suffix({:u, 64}), do: "u64"

  @spec float_type?(Types.nx_type()) :: boolean()
  def float_type?({:bf, 16}), do: true
  def float_type?({:f, 16}), do: true
  def float_type?({:f, 32}), do: true
  def float_type?(_), do: false

  @spec signed_int?(Types.nx_type()) :: boolean()
  def signed_int?({:s, _}), do: true
  def signed_int?(_), do: false

  @spec unsigned_int?(Types.nx_type()) :: boolean()
  def unsigned_int?({:u, _}), do: true
  def unsigned_int?(_), do: false

  @spec int_type?(Types.nx_type()) :: boolean()
  def int_type?({k, _}) when k in [:s, :u], do: true
  def int_type?(_), do: false

  @doc """
  Formats a constant literal into exact bit-preserving MSL syntax.
  Returns `:unsupported` for out-of-range floats (e.g. `> FLT_MAX` or `> F16_MAX`).
  """
  @spec format_literal(term(), Types.nx_type()) :: {:ok, binary()} | :unsupported
  def format_literal(:nan, {:f, 32}), do: {:ok, "NAN"}
  def format_literal(:infinity, {:f, 32}), do: {:ok, "INFINITY"}
  def format_literal(:neg_infinity, {:f, 32}), do: {:ok, "(-INFINITY)"}
  def format_literal(:nan, {:f, 16}), do: {:ok, "half(NAN)"}
  def format_literal(:infinity, {:f, 16}), do: {:ok, "half(INFINITY)"}
  def format_literal(:neg_infinity, {:f, 16}), do: {:ok, "half(-INFINITY)"}
  def format_literal(:nan, {:bf, 16}), do: {:ok, "bfloat(NAN)"}
  def format_literal(:infinity, {:bf, 16}), do: {:ok, "bfloat(INFINITY)"}
  def format_literal(:neg_infinity, {:bf, 16}), do: {:ok, "bfloat(-INFINITY)"}

  def format_literal(val, {:f, 32}) when is_integer(val) do
    case f32_u32_from_int(val) do
      {:ok, bits} -> {:ok, "as_type<float>(0x#{hex(bits, 8)}u)"}
      :unsupported -> :unsupported
    end
  end

  def format_literal(val, {:f, 32}) when is_float(val) do
    case to_safe_float(val, @f32_max) do
      {:ok, f} ->
        <<bits::unsigned-little-32>> = <<f::float-little-32>>
        {:ok, "as_type<float>(0x#{hex(bits, 8)}u)"}

      :unsupported ->
        :unsupported
    end
  end

  def format_literal(val, {:f, 16}) when is_number(val) do
    case to_safe_float(val, @f16_max) do
      {:ok, f} ->
        <<bits::unsigned-little-16>> = <<f::float-little-16>>
        {:ok, "as_type<half>(uint16_t(0x#{hex(bits, 4)}u))"}

      :unsupported ->
        :unsupported
    end
  end

  def format_literal(val, {:bf, 16}) when is_integer(val) do
    case bf16_u16_from_int(val) do
      {:ok, bits} -> {:ok, "as_type<bfloat>(uint16_t(0x#{hex(bits, 4)}u))"}
      :unsupported -> :unsupported
    end
  end

  def format_literal(val, {:bf, 16}) when is_float(val) do
    case bf16_u16_from_float(val) do
      {:ok, bits} -> {:ok, "as_type<bfloat>(uint16_t(0x#{hex(bits, 4)}u))"}
      :unsupported -> :unsupported
    end
  end

  def format_literal(val, {:s, bits}) when is_integer(val) and bits in [8, 16, 32, 64] do
    mask = (1 <<< bits) - 1
    u = val &&& mask

    case bits do
      8 -> {:ok, "as_type<int8_t>(uint8_t(0x#{hex(u, 2)}u))"}
      16 -> {:ok, "as_type<int16_t>(uint16_t(0x#{hex(u, 4)}u))"}
      32 -> {:ok, "as_type<int32_t>(0x#{hex(u, 8)}u)"}
      64 -> {:ok, "as_type<int64_t>(0x#{hex(u, 16)}ul)"}
    end
  end

  def format_literal(val, {:u, bits}) when is_integer(val) and bits in [8, 16, 32, 64] do
    mask = (1 <<< bits) - 1
    u = val &&& mask

    case bits do
      8 -> {:ok, "uint8_t(0x#{hex(u, 2)}u)"}
      16 -> {:ok, "uint16_t(0x#{hex(u, 4)}u)"}
      32 -> {:ok, "0x#{hex(u, 8)}u"}
      64 -> {:ok, "0x#{hex(u, 16)}ul"}
    end
  end

  def format_literal(_, _), do: :unsupported

  @doc """
  Emits an MSL expression for a single fused elementwise node, threading `state`
  (accumulating `helpers` set and any dynamic param allocations via `ctx.dim_fn`).

  Returns `{:ok, expr_str, state}` or `{:unsupported, reason}`.
  """
  @spec emit_node_expr(map(), map(), map(), map()) ::
          {:ok, binary(), map()} | {:unsupported, term()}
  def emit_node_expr(node, all_nodes, ctx, state) do
    if not supported_type?(node.type) do
      {:unsupported, {:unsupported_type, node.type}}
    else
      do_emit_node(node, all_nodes, ctx, state)
    end
  end

  defp do_emit_node(%{op: :constant, value: val, type: type}, _all_nodes, _ctx, state) do
    case format_literal(val, type) do
      {:ok, expr} -> {:ok, expr, state}
      :unsupported -> {:unsupported, {:unrepresentable_constant, val, type}}
    end
  end

  defp do_emit_node(%{op: :sym_constant, const_spec: spec, type: type}, _all_nodes, ctx, state) do
    emit_sym_constant(spec, type, ctx, state)
  end

  defp do_emit_node(%{op: :iota, shape: shape, axis: axis, type: type}, _all_nodes, ctx, state) do
    emit_iota(shape, axis, type, ctx, state)
  end

  defp do_emit_node(%{op: :eye, shape: shape, type: type}, _all_nodes, ctx, state) do
    emit_eye(shape, type, ctx, state)
  end

  defp do_emit_node(%{op: op, args: [cid]}, _all_nodes, ctx, state)
       when op in [:reshape, :squeeze, :new_axis] do
    {:ok, ctx.ref_fn.(cid), state}
  end

  defp do_emit_node(%{op: :broadcast} = node, all_nodes, ctx, state) do
    [cid] = node.args
    child = Map.fetch!(all_nodes, cid)

    cond do
      child.op == :constant ->
        case format_literal(child.value, node.type) do
          {:ok, expr} -> {:ok, expr, state}
          :unsupported -> {:unsupported, {:unrepresentable_constant, child.value, node.type}}
        end

      child.op == :sym_constant ->
        emit_sym_constant(child.const_spec, node.type, ctx, state)

      MapSet.member?(ctx.scope_ids, cid) ->
        if SymDim.static_eq?(Types.shape_size(child.shape), 1) or
             Types.shape_size(child.shape) == Types.shape_size(node.shape) do
          {:ok, ctx.ref_fn.(cid), state}
        else
          {:unsupported, {:internal_non_scalar_broadcast, child.shape, node.shape}}
        end

      true ->
        # External buffer broadcast already loaded in ctx.bcast_ref_fn
        {:ok, ctx.bcast_ref_fn.(node.id), state}
    end
  end

  defp do_emit_node(%{op: :as_type, args: [cid], type: dst}, all_nodes, ctx, state) do
    src = Map.fetch!(all_nodes, cid).type

    if not supported_type?(src) do
      {:unsupported, {:unsupported_type, src}}
    else
      emit_cast(ctx.ref_fn.(cid), src, dst, state)
    end
  end

  defp do_emit_node(%{op: :bitcast, args: [cid], type: dst}, all_nodes, ctx, state) do
    src = Map.fetch!(all_nodes, cid).type
    val = ctx.ref_fn.(cid)

    cond do
      not supported_type?(src) ->
        {:unsupported, {:unsupported_type, src}}

      src == dst ->
        {:ok, val, state}

      Types.byte_width(src) == Types.byte_width(dst) ->
        {:ok, "as_type<#{msl_type!(dst)}>(#{val})", state}

      true ->
        {:unsupported, {:bitcast_width_mismatch, src, dst}}
    end
  end

  defp do_emit_node(%{op: :negate, args: [cid], type: type}, _all_nodes, ctx, state) do
    v = ctx.ref_fn.(cid)

    cond do
      type == {:f, 32} ->
        {:ok, "(-(#{v}))", state}

      type == {:f, 16} ->
        {:ok, "(-(#{v}))", state}

      type == {:bf, 16} ->
        {:ok, "bfloat(-(float(#{v})))", state}

      int_type?(type) ->
        {:ok, "dfm_neg_#{int_suffix(type)}(#{v})", need(state, :int_wrap)}
    end
  end

  defp do_emit_node(%{op: :abs, args: [cid], type: type}, _all_nodes, ctx, state) do
    v = ctx.ref_fn.(cid)

    cond do
      type == {:f, 32} ->
        {:ok, "fabs(#{v})", state}

      type == {:f, 16} ->
        {:ok, "fabs(#{v})", state}

      type == {:bf, 16} ->
        {:ok, "bfloat(fabs(float(#{v})))", state}

      signed_int?(type) ->
        {:ok, "dfm_abs_#{int_suffix(type)}(#{v})", need(state, :int_wrap)}

      unsigned_int?(type) ->
        {:ok, v, state}
    end
  end

  defp do_emit_node(%{op: :bitwise_not, args: [cid], type: type}, _all_nodes, ctx, state) do
    if int_type?(type) do
      u = unsigned_msl_type(type)
      t = msl_type!(type)
      v = ctx.ref_fn.(cid)

      if signed_int?(type) do
        {:ok, "as_type<#{t}>(#{u}(~as_type<#{u}>(#{v})))", state}
      else
        {:ok, "#{u}(~(#{v}))", state}
      end
    else
      {:unsupported, {:bitwise_not_type, type}}
    end
  end

  defp do_emit_node(%{op: :count_leading_zeros, args: [cid], type: type}, _all_nodes, ctx, state) do
    if int_type?(type) do
      u = unsigned_msl_type(type)
      t = msl_type!(type)
      v = ctx.ref_fn.(cid)

      if signed_int?(type) do
        {:ok, "as_type<#{t}>(#{u}(clz(as_type<#{u}>(#{v}))))", state}
      else
        {:ok, "#{u}(clz(#{v}))", state}
      end
    else
      {:unsupported, {:clz_type, type}}
    end
  end

  defp do_emit_node(%{op: :population_count, args: [cid], type: type}, _all_nodes, ctx, state) do
    if int_type?(type) do
      u = unsigned_msl_type(type)
      t = msl_type!(type)
      v = ctx.ref_fn.(cid)

      if signed_int?(type) do
        {:ok, "as_type<#{t}>(#{u}(popcount(as_type<#{u}>(#{v}))))", state}
      else
        {:ok, "#{u}(popcount(#{v}))", state}
      end
    else
      {:unsupported, {:popcount_type, type}}
    end
  end

  defp do_emit_node(%{op: :is_nan, args: [cid]}, all_nodes, ctx, state) do
    ct = Map.fetch!(all_nodes, cid).type

    cond do
      not supported_type?(ct) -> {:unsupported, {:unsupported_type, ct}}
      float_type?(ct) -> {:ok, "uint8_t(isnan(#{to_f32(ctx.ref_fn.(cid), ct)}) ? 1u : 0u)", state}
      true -> {:ok, "uint8_t(0u)", state}
    end
  end

  defp do_emit_node(%{op: :is_infinity, args: [cid]}, all_nodes, ctx, state) do
    ct = Map.fetch!(all_nodes, cid).type

    cond do
      not supported_type?(ct) -> {:unsupported, {:unsupported_type, ct}}
      float_type?(ct) -> {:ok, "uint8_t(isinf(#{to_f32(ctx.ref_fn.(cid), ct)}) ? 1u : 0u)", state}
      true -> {:ok, "uint8_t(0u)", state}
    end
  end

  defp do_emit_node(%{op: :sign, args: [cid], type: type}, _all_nodes, ctx, state) do
    v = ctx.ref_fn.(cid)

    cond do
      float_type?(type) ->
        {:ok, from_f32("dfm_fsign(#{to_f32(v, type)})", type), need(state, :special_math)}

      signed_int?(type) ->
        t = msl_type!(type)
        {:ok, "(((#{v}) > #{t}(0)) ? #{t}(1) : (((#{v}) < #{t}(0)) ? #{t}(-1) : #{t}(0)))", state}

      unsigned_int?(type) ->
        t = msl_type!(type)
        {:ok, "(((#{v}) > #{t}(0)) ? #{t}(1) : #{t}(0))", state}
    end
  end

  defp do_emit_node(%{op: :round, args: [cid], type: type}, _all_nodes, ctx, state) do
    v = ctx.ref_fn.(cid)

    if float_type?(type) do
      # MSL round() rounds halfway cases away from zero (matching _dfm_round); never rint().
      {:ok, from_f32("round(#{to_f32(v, type)})", type), state}
    else
      {:ok, v, state}
    end
  end

  defp do_emit_node(%{op: op, args: [cid], type: type}, _all_nodes, ctx, state)
       when op in [:ceil, :floor] do
    v = ctx.ref_fn.(cid)

    if float_type?(type) do
      {:ok, from_f32("#{op}(#{to_f32(v, type)})", type), state}
    else
      {:ok, v, state}
    end
  end

  defp do_emit_node(%{op: op, args: [cid], type: type}, _all_nodes, ctx, state)
       when op in [:exp, :sigmoid, :tanh, :cosh, :sinh, :acos, :asin, :expm1, :log1p, :cbrt] do
    if float_type?(type) do
      v = to_f32(ctx.ref_fn.(cid), type)
      {:ok, from_f32("dfm_#{op}(#{v})", type), need(state, :special_math)}
    else
      {:unsupported, {:float_op_on_int, op, type}}
    end
  end

  defp do_emit_node(%{op: op, args: [cid], type: type}, _all_nodes, ctx, state)
       when op in [:erf, :erfc] do
    if float_type?(type) do
      v = to_f32(ctx.ref_fn.(cid), type)
      {:ok, from_f32("dfm_#{op}(#{v})", type), need(state, :erf)}
    else
      {:unsupported, {:float_op_on_int, op, type}}
    end
  end

  defp do_emit_node(%{op: :erf_inv, args: [cid], type: type}, _all_nodes, ctx, state) do
    if float_type?(type) do
      v = to_f32(ctx.ref_fn.(cid), type)
      {:ok, from_f32("dfm_erf_inv(#{v})", type), need(state, :erf_inv)}
    else
      {:unsupported, {:float_op_on_int, :erf_inv, type}}
    end
  end

  defp do_emit_node(%{op: op, args: [cid], type: type}, _all_nodes, ctx, state)
       when op in [:log, :sqrt, :rsqrt, :sin, :cos, :tan, :atan, :asinh, :acosh, :atanh] do
    if float_type?(type) do
      v = to_f32(ctx.ref_fn.(cid), type)
      {:ok, from_f32("#{op}(#{v})", type), state}
    else
      {:unsupported, {:float_op_on_int, op, type}}
    end
  end

  defp do_emit_node(%{op: op, args: [l, r], type: type}, _all_nodes, ctx, state)
       when op in [:add, :subtract, :multiply] do
    lv = ctx.ref_fn.(l)
    rv = ctx.ref_fn.(r)

    {sym, fn_prefix} =
      case op do
        :add -> {"+", "add"}
        :subtract -> {"-", "sub"}
        :multiply -> {"*", "mul"}
      end

    cond do
      type == {:f, 32} ->
        {:ok, "((#{lv}) #{sym} (#{rv}))", state}

      type == {:f, 16} ->
        {:ok, "((#{lv}) #{sym} (#{rv}))", state}

      type == {:bf, 16} ->
        {:ok, "bfloat(float(#{lv}) #{sym} float(#{rv}))", state}

      int_type?(type) ->
        {:ok, "dfm_#{fn_prefix}_#{int_suffix(type)}(#{lv}, #{rv})", need(state, :int_wrap)}
    end
  end

  defp do_emit_node(%{op: :divide, args: [l, r], type: type}, _all_nodes, ctx, state) do
    lv = ctx.ref_fn.(l)
    rv = ctx.ref_fn.(r)

    cond do
      type == {:f, 32} -> {:ok, "((#{lv}) / (#{rv}))", state}
      type == {:f, 16} -> {:ok, "((#{lv}) / (#{rv}))", state}
      type == {:bf, 16} -> {:ok, "bfloat(float(#{lv}) / float(#{rv}))", state}
      true -> {:unsupported, {:divide_on_int, type}}
    end
  end

  defp do_emit_node(%{op: :pow, args: [l, r], type: type}, all_nodes, ctx, state) do
    lv = ctx.ref_fn.(l)
    rv = ctx.ref_fn.(r)
    r_node = Map.fetch!(all_nodes, r)

    cond do
      float_type?(type) ->
        case r_node do
          %{op: :constant, value: v} when v == 2 or v == 2.0 ->
            if type == {:f, 16} do
              {:ok, "((#{lv}) * (#{lv}))", state}
            else
              lf = to_f32(lv, type)
              {:ok, from_f32("((#{lf}) * (#{lf}))", type), state}
            end

          %{op: :constant, value: v} when v == 3 or v == 3.0 ->
            lf = to_f32(lv, type)
            {:ok, from_f32("(((#{lf}) * (#{lf})) * (#{lf}))", type), state}

          _ ->
            lf = to_f32(lv, type)
            rf = to_f32(rv, type)
            {:ok, from_f32("dfm_pow_f32(#{lf}, #{rf})", type), need(state, :pow)}
        end

      signed_int?(type) ->
        t = msl_type!(type)
        u = unsigned_msl_type(type)
        {:ok, "dfm_spow_t<#{t}, #{u}>(#{lv}, #{rv})", need(state, :int_pow)}

      unsigned_int?(type) ->
        u = unsigned_msl_type(type)
        {:ok, "dfm_upow_t<#{u}>(#{lv}, #{rv})", need(state, :int_pow)}
    end
  end

  defp do_emit_node(%{op: :atan2, args: [l, r], type: type}, _all_nodes, ctx, state) do
    if float_type?(type) do
      lf = to_f32(ctx.ref_fn.(l), type)
      rf = to_f32(ctx.ref_fn.(r), type)
      {:ok, from_f32("atan2(#{lf}, #{rf})", type), state}
    else
      {:unsupported, {:atan2_on_int, type}}
    end
  end

  defp do_emit_node(%{op: op, args: [l, r], type: type}, _all_nodes, ctx, state)
       when op in [:max, :min] do
    lv = ctx.ref_fn.(l)
    rv = ctx.ref_fn.(r)
    fname = if op == :max, do: "dfm_fmax", else: "dfm_fmin"

    cond do
      type == {:f, 32} ->
        {:ok, "#{fname}_f32(#{lv}, #{rv})", need(state, :fmax_fmin)}

      type == {:f, 16} ->
        {:ok, "#{fname}_f16(#{lv}, #{rv})", need(state, :fmax_fmin)}

      type == {:bf, 16} ->
        {:ok, "bfloat(#{fname}_f32(float(#{lv}), float(#{rv})))", need(state, :fmax_fmin)}

      int_type?(type) ->
        {:ok, "#{op}(#{lv}, #{rv})", state}
    end
  end

  defp do_emit_node(%{op: :remainder, args: [l, r], type: type}, _all_nodes, ctx, state) do
    lv = ctx.ref_fn.(l)
    rv = ctx.ref_fn.(r)

    cond do
      float_type?(type) ->
        lf = to_f32(lv, type)
        rf = to_f32(rv, type)
        {:ok, from_f32("dfm_frem_f32(#{lf}, #{rf})", type), need(state, :frem_f32)}

      signed_int?(type) ->
        t = msl_type!(type)
        u = unsigned_msl_type(type)
        {:ok, "dfm_srem_t<#{t}, #{u}>(#{lv}, #{rv})", need(state, :int_divrem)}

      unsigned_int?(type) ->
        u = unsigned_msl_type(type)
        {:ok, "dfm_urem_t<#{u}>(#{lv}, #{rv})", need(state, :int_divrem)}
    end
  end

  defp do_emit_node(%{op: :quotient, args: [l, r], type: type}, _all_nodes, ctx, state) do
    lv = ctx.ref_fn.(l)
    rv = ctx.ref_fn.(r)

    cond do
      signed_int?(type) ->
        t = msl_type!(type)
        u = unsigned_msl_type(type)
        {:ok, "dfm_sdiv_t<#{t}, #{u}>(#{lv}, #{rv})", need(state, :int_divrem)}

      unsigned_int?(type) ->
        u = unsigned_msl_type(type)
        {:ok, "dfm_udiv_t<#{u}>(#{lv}, #{rv})", need(state, :int_divrem)}

      true ->
        {:unsupported, {:quotient_type, type}}
    end
  end

  defp do_emit_node(%{op: op, args: [l, r], type: type}, _all_nodes, ctx, state)
       when op in [:bitwise_and, :bitwise_or, :bitwise_xor] do
    if int_type?(type) do
      sym =
        case op do
          :bitwise_and -> "&"
          :bitwise_or -> "|"
          :bitwise_xor -> "^"
        end

      lv = ctx.ref_fn.(l)
      rv = ctx.ref_fn.(r)
      t = msl_type!(type)
      u = unsigned_msl_type(type)

      if signed_int?(type) do
        {:ok, "as_type<#{t}>(#{u}(as_type<#{u}>(#{lv}) #{sym} as_type<#{u}>(#{rv})))", state}
      else
        {:ok, "#{u}((#{lv}) #{sym} (#{rv}))", state}
      end
    else
      {:unsupported, {:bitwise_type, op, type}}
    end
  end

  defp do_emit_node(%{op: :left_shift, args: [l, r], type: type}, _all_nodes, ctx, state) do
    lv = ctx.ref_fn.(l)
    rv = ctx.ref_fn.(r)

    cond do
      signed_int?(type) ->
        t = msl_type!(type)
        u = unsigned_msl_type(type)
        {:ok, "dfm_sshl_t<#{t}, #{u}>(#{lv}, #{rv})", need(state, :int_shift)}

      unsigned_int?(type) ->
        u = unsigned_msl_type(type)
        {:ok, "dfm_ushl_t<#{u}>(#{lv}, #{rv})", need(state, :int_shift)}

      true ->
        {:unsupported, {:shift_type, type}}
    end
  end

  defp do_emit_node(%{op: :right_shift, args: [l, r], type: type}, _all_nodes, ctx, state) do
    lv = ctx.ref_fn.(l)
    rv = ctx.ref_fn.(r)

    cond do
      signed_int?(type) ->
        t = msl_type!(type)
        u = unsigned_msl_type(type)
        {:ok, "dfm_sashr_t<#{t}, #{u}>(#{lv}, #{rv})", need(state, :int_shift)}

      unsigned_int?(type) ->
        u = unsigned_msl_type(type)
        {:ok, "dfm_ushr_t<#{u}>(#{lv}, #{rv})", need(state, :int_shift)}

      true ->
        {:unsupported, {:shift_type, type}}
    end
  end

  defp do_emit_node(%{op: op, args: [l, r]}, all_nodes, ctx, state)
       when op in [:equal, :not_equal, :greater, :less, :greater_equal, :less_equal] do
    lt = Map.fetch!(all_nodes, l).type
    rt = Map.fetch!(all_nodes, r).type

    if not (supported_type?(lt) and supported_type?(rt) and lt == rt) do
      {:unsupported, {:cmp_types, op, lt, rt}}
    else
      sym =
        case op do
          :equal -> "=="
          :not_equal -> "!="
          :greater -> ">"
          :less -> "<"
          :greater_equal -> ">="
          :less_equal -> "<="
        end

      lv = cmp_operand(ctx.ref_fn.(l), lt)
      rv = cmp_operand(ctx.ref_fn.(r), rt)
      {:ok, "uint8_t(((#{lv}) #{sym} (#{rv})) ? 1u : 0u)", state}
    end
  end

  defp do_emit_node(%{op: op, args: [l, r]}, all_nodes, ctx, state)
       when op in [:logical_and, :logical_or, :logical_xor] do
    lt = Map.fetch!(all_nodes, l).type
    rt = Map.fetch!(all_nodes, r).type

    if not (supported_type?(lt) and supported_type?(rt)) do
      {:unsupported, {:logical_types, op, lt, rt}}
    else
      lb = nonzero_cond(ctx.ref_fn.(l), lt)
      rb = nonzero_cond(ctx.ref_fn.(r), rt)

      expr =
        case op do
          :logical_and -> "(#{lb} && #{rb})"
          :logical_or -> "(#{lb} || #{rb})"
          :logical_xor -> "(#{lb} != #{rb})"
        end

      {:ok, "uint8_t(#{expr} ? 1u : 0u)", state}
    end
  end

  defp do_emit_node(%{op: :select, args: [p, t, f]}, all_nodes, ctx, state) do
    pt = Map.fetch!(all_nodes, p).type

    if not supported_type?(pt) do
      {:unsupported, {:select_pred_type, pt}}
    else
      cond_expr = nonzero_cond(ctx.ref_fn.(p), pt)
      {:ok, "(#{cond_expr} ? (#{ctx.ref_fn.(t)}) : (#{ctx.ref_fn.(f)}))", state}
    end
  end

  defp do_emit_node(%{op: :clip, args: [x, lo, hi], type: type}, _all_nodes, ctx, state) do
    xv = ctx.ref_fn.(x)
    lov = ctx.ref_fn.(lo)
    hiv = ctx.ref_fn.(hi)

    cond do
      type == {:f, 32} ->
        {:ok, "dfm_fmin_f32(dfm_fmax_f32(#{xv}, #{lov}), #{hiv})", need(state, :fmax_fmin)}

      type == {:f, 16} ->
        {:ok, "dfm_fmin_f16(dfm_fmax_f16(#{xv}, #{lov}), #{hiv})", need(state, :fmax_fmin)}

      type == {:bf, 16} ->
        {:ok, "bfloat(dfm_fmin_f32(dfm_fmax_f32(float(#{xv}), float(#{lov})), float(#{hiv})))",
         need(state, :fmax_fmin)}

      int_type?(type) ->
        {:ok, "min(max(#{xv}, #{lov}), #{hiv})", state}
    end
  end

  defp do_emit_node(%{op: op}, _all_nodes, _ctx, _state) do
    {:unsupported, {:unsupported_op, op}}
  end

  ## Casts

  @doc """
  Emits an MSL scalar type cast expression from `src` to `dst`, updating helper dependencies.
  """
  @spec emit_cast(binary(), Types.nx_type(), Types.nx_type(), map()) ::
          {:ok, binary(), map()} | {:unsupported, term()}
  def emit_cast(expr, same, same, state), do: {:ok, expr, state}

  def emit_cast(expr, src, dst, state) do
    cond do
      float_type?(src) and int_type?(dst) ->
        {:ok, "dfm_ftoi_#{int_suffix(dst)}(#{to_f32(expr, src)})", need(state, :ftoi)}

      signed_int?(src) and dst == {:bf, 16} ->
        {:ok, "dfm_i2bf16(int64_t(#{expr}))", need(state, :i2bf16)}

      unsigned_int?(src) and dst == {:bf, 16} ->
        {:ok, "dfm_u2bf16(uint64_t(#{expr}))", need(state, :i2bf16)}

      int_type?(src) and dst == {:f, 16} ->
        {:ok, "half(float(#{expr}))", state}

      int_type?(src) and dst == {:f, 32} ->
        {:ok, "float(#{expr})", state}

      float_type?(src) and float_type?(dst) ->
        {:ok, from_f32(to_f32(expr, src), dst), state}

      int_type?(src) and int_type?(dst) ->
        # Signed/unsigned integer width conversions use unsigned narrowing to avoid UB.
        dst_t = msl_type!(dst)
        dst_u = unsigned_msl_type(dst)

        if signed_int?(dst) do
          if signed_int?(src) do
            {:ok, "as_type<#{dst_t}>(#{dst_u}(int64_t(#{expr})))", state}
          else
            {:ok, "as_type<#{dst_t}>(#{dst_u}(uint64_t(#{expr})))", state}
          end
        else
          if signed_int?(src) do
            {:ok, "#{dst_u}(int64_t(#{expr}))", state}
          else
            {:ok, "#{dst_u}(uint64_t(#{expr}))", state}
          end
        end

      true ->
        {:unsupported, {:unsupported_cast, src, dst}}
    end
  end

  ## Symbolic Constants, Iota, Eye & Coordinate Helpers

  defp emit_sym_constant({:poly, expr}, type, ctx, state) do
    if SymDim.static_int?(expr) do
      case format_literal(expr, type) do
        {:ok, lit} -> {:ok, lit, state}
        :unsupported -> {:unsupported, {:unrepresentable_constant, expr, type}}
      end
    else
      case ctx.alloc_sym_i64.(expr, state) do
        {:ok, i64_expr, state} ->
          emit_cast(i64_expr, {:s, 64}, type, state)

        {:unsupported, reason} ->
          {:unsupported, reason}
      end
    end
  end

  defp emit_sym_constant({:inv, num, den_expr}, type, ctx, state) do
    if not float_type?(type) do
      {:unsupported, {:sym_inv_non_float, type}}
    else
      case format_literal(num, {:f, 32}) do
        {:ok, num_f32} ->
          if SymDim.static_int?(den_expr) do
            case format_literal(den_expr, {:f, 32}) do
              {:ok, den_f32} ->
                {:ok, from_f32("(#{num_f32} / #{den_f32})", type), state}

              :unsupported ->
                {:unsupported, {:unrepresentable_constant, den_expr, {:f, 32}}}
            end
          else
            case ctx.alloc_sym_i64.(den_expr, state) do
              {:ok, den_i64, state} ->
                {:ok, from_f32("(#{num_f32} / float(#{den_i64}))", type), state}

              {:unsupported, reason} ->
                {:unsupported, reason}
            end
          end

        :unsupported ->
          {:unsupported, {:unrepresentable_constant, num, {:f, 32}}}
      end
    end
  end

  defp emit_sym_constant(other, _type, _ctx, _state) do
    {:unsupported, {:unsupported_sym_constant, other}}
  end

  defp emit_iota(_shape, nil, type, ctx, state) do
    emit_cast(ctx.idx_var, {:u, 64}, type, state)
  end

  defp emit_iota(shape, axis, type, ctx, state) when is_integer(axis) do
    dims = Tuple.to_list(shape)
    strides = Types.row_major_strides(shape)

    with {:ok, coord, state} <- emit_coord_u64(ctx.idx_var, axis, dims, strides, ctx, state) do
      emit_cast(coord, {:u, 64}, type, state)
    end
  end

  defp emit_eye(shape, type, ctx, state) do
    dims = Tuple.to_list(shape)
    rank = length(dims)

    if rank < 2 do
      {:unsupported, {:eye_rank, rank}}
    else
      strides = Types.row_major_strides(shape)

      with {:ok, r_coord, state} <-
             emit_coord_u64(ctx.idx_var, rank - 2, dims, strides, ctx, state),
           {:ok, c_coord, state} <-
             emit_coord_u64(ctx.idx_var, rank - 1, dims, strides, ctx, state),
           {:ok, one} <- format_literal(1, type),
           {:ok, zero} <- format_literal(0, type) do
        {:ok, "(((#{r_coord}) == (#{c_coord})) ? (#{one}) : (#{zero}))", state}
      else
        :unsupported -> {:unsupported, {:eye_literal, type}}
        {:unsupported, _} = err -> err
      end
    end
  end

  @doc """
  Emits a `uint64_t` coordinate expression `(idx / stride[ax]) % dim[ax]` using explicit
  64-bit arithmetic before any multiplication or division.
  """
  @spec emit_coord_u64(binary(), non_neg_integer(), [SymDim.t()], [SymDim.t()], map(), map()) ::
          {:ok, binary(), map()} | {:unsupported, term()}
  def emit_coord_u64(idx_var, ax, dims, strides, ctx, state) do
    dim = Enum.at(dims, ax)
    stride = Enum.at(strides, ax)

    if SymDim.static_eq?(dim, 1) do
      {:ok, "0ul", state}
    else
      with {:ok, shifted, state} <- emit_div_u64(idx_var, stride, ctx, state) do
        if ax == 0 or Enum.all?(Enum.take(dims, ax), &SymDim.static_eq?(&1, 1)) do
          {:ok, shifted, state}
        else
          emit_rem_u64(shifted, dim, ctx, state)
        end
      end
    end
  end

  @doc """
  Emits a `uint64_t` flat source index expression for ND broadcasting `src_shape` into
  `out_shape` along `axes`.
  """
  @spec emit_broadcast_index_u64(binary(), tuple(), tuple(), [non_neg_integer()], map(), map()) ::
          {:ok, binary(), map()} | {:unsupported, term()}
  def emit_broadcast_index_u64(idx_var, out_shape, src_shape, axes, ctx, state) do
    out_dims = Tuple.to_list(out_shape)
    out_strides = Types.row_major_strides(out_shape)
    src_dims = Tuple.to_list(src_shape)
    src_strides = Types.row_major_strides(src_shape)

    axes
    |> Enum.with_index()
    |> Enum.reduce_while({:ok, [], state}, fn {out_ax, src_ax}, {:ok, terms, st} ->
      src_dim = Enum.at(src_dims, src_ax)

      if SymDim.static_lte?(src_dim, 1) do
        {:cont, {:ok, terms, st}}
      else
        case emit_coord_u64(idx_var, out_ax, out_dims, out_strides, ctx, st) do
          {:ok, coord, st} ->
            src_stride = Enum.at(src_strides, src_ax)

            if SymDim.static_eq?(src_stride, 1) do
              {:cont, {:ok, [coord | terms], st}}
            else
              case ctx.dim_u64.(src_stride, st) do
                {:ok, stride_e, st} ->
                  {:cont, {:ok, ["((#{coord}) * (#{stride_e}))" | terms], st}}

                {:unsupported, reason} ->
                  {:halt, {:unsupported, reason}}
              end
            end

          {:unsupported, reason} ->
            {:halt, {:unsupported, reason}}
        end
      end
    end)
    |> case do
      {:ok, [], st} -> {:ok, "0ul", st}
      {:ok, terms, st} -> {:ok, terms |> Enum.reverse() |> Enum.join(" + "), st}
      {:unsupported, reason} -> {:unsupported, reason}
    end
  end

  defp emit_div_u64(expr, stride, ctx, state) do
    cond do
      SymDim.static_eq?(stride, 0) ->
        {:unsupported, :zero_divisor}

      SymDim.static_eq?(stride, 1) ->
        {:ok, expr, state}

      SymDim.static_int?(stride) and stride > 0 and (stride &&& stride - 1) == 0 ->
        sh = trunc(:math.log2(stride))
        {:ok, "((#{expr}) >> #{sh}u)", state}

      true ->
        with {:ok, s_expr, state} <- call_div_dim_u64(stride, ctx, state) do
          {:ok, "((#{expr}) / (#{s_expr}))", state}
        end
    end
  end

  defp emit_rem_u64(expr, dim, ctx, state) do
    cond do
      SymDim.static_eq?(dim, 0) ->
        {:unsupported, :zero_divisor}

      SymDim.static_int?(dim) and dim > 0 and (dim &&& dim - 1) == 0 ->
        {:ok, "((#{expr}) & #{dim - 1}ul)", state}

      true ->
        with {:ok, d_expr, state} <- call_div_dim_u64(dim, ctx, state) do
          {:ok, "((#{expr}) % (#{d_expr}))", state}
        end
    end
  end

  defp call_div_dim_u64(expr, ctx, state) do
    div_fn = Map.get(ctx, :div_dim_u64, ctx.dim_u64)
    div_fn.(expr, state)
  end

  ## Helpers

  defp need(state, tag), do: %{state | helpers: MapSet.put(state.helpers, tag)}

  defp to_f32(expr, {:f, 32}), do: expr
  defp to_f32(expr, {:f, 16}), do: "float(#{expr})"
  defp to_f32(expr, {:bf, 16}), do: "float(#{expr})"

  defp from_f32(expr, {:f, 32}), do: expr
  defp from_f32(expr, {:f, 16}), do: "half(#{expr})"
  defp from_f32(expr, {:bf, 16}), do: "bfloat(#{expr})"

  defp cmp_operand(expr, type) when type in [{:f, 16}, {:bf, 16}], do: "float(#{expr})"
  defp cmp_operand(expr, _type), do: expr

  defp nonzero_cond(expr, type) when type in [{:f, 32}, {:f, 16}, {:bf, 16}] do
    "(#{to_f32(expr, type)} != 0.0f)"
  end

  defp nonzero_cond(expr, type) do
    "((#{expr}) != #{msl_type!(type)}(0))"
  end

  defp to_safe_float(val, max_abs) do
    f =
      try do
        val * 1.0
      rescue
        ArithmeticError -> :overflow
      end

    if f == :overflow or abs(f) > max_abs do
      :unsupported
    else
      {:ok, f}
    end
  end

  defp hex(val, width) do
    val
    |> Integer.to_string(16)
    |> String.pad_leading(width, "0")
  end

  defp f32_u32_from_int(0), do: {:ok, 0}

  defp f32_u32_from_int(val) when is_integer(val) do
    sign = if val < 0, do: 1, else: 0
    mag = abs(val)
    e = int_msb_index(mag)

    {f32_exp, f32_frac} =
      if e <= 23 do
        sig24 = mag <<< (23 - e)
        {e + 127, sig24 &&& 0x7FFFFF}
      else
        shift = e - 23
        top24 = mag >>> shift
        rem_bits = mag &&& (1 <<< shift) - 1
        half = 1 <<< (shift - 1)
        inc = if rem_bits > half or (rem_bits == half and (top24 &&& 1) == 1), do: 1, else: 0
        rounded24 = top24 + inc

        if rounded24 == 0x1000000 do
          {e + 128, 0}
        else
          {e + 127, rounded24 &&& 0x7FFFFF}
        end
      end

    if f32_exp >= 255 do
      :unsupported
    else
      {:ok, sign <<< 31 ||| f32_exp <<< 23 ||| f32_frac}
    end
  end

  defp bf16_u16_from_int(0), do: {:ok, 0}

  defp bf16_u16_from_int(val) when is_integer(val) do
    sign = if val < 0, do: 1, else: 0
    mag = abs(val)
    e = int_msb_index(mag)

    {bf_exp, bf_frac} =
      if e <= 7 do
        sig8 = mag <<< (7 - e)
        {e + 127, sig8 &&& 0x7F}
      else
        shift = e - 7
        top8 = mag >>> shift
        rem_bits = mag &&& (1 <<< shift) - 1
        half = 1 <<< (shift - 1)
        inc = if rem_bits > half or (rem_bits == half and (top8 &&& 1) == 1), do: 1, else: 0
        rounded8 = top8 + inc

        if rounded8 == 256 do
          {e + 128, 0}
        else
          {e + 127, rounded8 &&& 0x7F}
        end
      end

    if bf_exp >= 255 do
      :unsupported
    else
      {:ok, sign <<< 15 ||| bf_exp <<< 7 ||| bf_frac}
    end
  end

  defp bf16_u16_from_float(f) when is_float(f) do
    <<sign::1, exp64::11, frac64::52>> = <<f::float-big-64>>

    cond do
      exp64 == 2047 ->
        :unsupported

      exp64 == 0 ->
        {:ok, sign <<< 15}

      true ->
        e = exp64 - 1023
        sig53 = 1 <<< 52 ||| frac64

        cond do
          e < -134 ->
            {:ok, sign <<< 15}

          e < -126 ->
            shift = 45 + (-126 - e)
            top = sig53 >>> shift
            rem_bits = sig53 &&& (1 <<< shift) - 1
            half = 1 <<< (shift - 1)
            inc = if rem_bits > half or (rem_bits == half and (top &&& 1) == 1), do: 1, else: 0
            rounded = top + inc
            bf_exp = rounded >>> 7
            bf_frac = rounded &&& 0x7F
            {:ok, sign <<< 15 ||| bf_exp <<< 7 ||| bf_frac}

          true ->
            top8 = sig53 >>> 45
            rem45 = sig53 &&& (1 <<< 45) - 1
            half45 = 1 <<< 44
            inc = if rem45 > half45 or (rem45 == half45 and (top8 &&& 1) == 1), do: 1, else: 0
            rounded8 = top8 + inc

            {bf_exp, bf_frac} =
              if rounded8 == 256 do
                {e + 128, 0}
              else
                {e + 127, rounded8 &&& 0x7F}
              end

            if bf_exp >= 255 do
              :unsupported
            else
              {:ok, sign <<< 15 ||| bf_exp <<< 7 ||| bf_frac}
            end
        end
    end
  end

  defp int_msb_index(n) when n > 0 do
    bin = :binary.encode_unsigned(n)
    first = :binary.first(bin)
    (byte_size(bin) - 1) * 8 + byte_msb_index(first, 0)
  end

  defp byte_msb_index(1, acc), do: acc
  defp byte_msb_index(b, acc), do: byte_msb_index(b >>> 1, acc + 1)
end
