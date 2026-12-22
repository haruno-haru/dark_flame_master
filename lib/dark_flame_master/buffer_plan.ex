defmodule DarkFlameMaster.BufferPlan do
  @moduledoc false

  alias DarkFlameMaster.SymDim

  @max_i64 9_223_372_036_854_775_807
  @min_i64 -9_223_372_036_854_775_808

  @type size_expr ::
          SymDim.t()
          | {:max, [size_expr()]}
          | {:add, [size_expr()]}
          | {:prod, [size_expr()]}
          | {:max1, size_expr()}
          | {:align, size_expr(), pos_integer()}

  @type interval :: {term(), non_neg_integer(), non_neg_integer(), size_expr()}

  @type region_spec ::
          {:cond_region, non_neg_integer(), [plan_spec()]}
          | {:while_region, non_neg_integer(), [interval()], plan_spec(), plan_spec()}

  @type plan_spec :: %{
          optional(:intervals) => [interval()],
          optional(:regions) => [region_spec()]
        }

  ## Pure Proof-Friendly Kernel (integers, tuples, lists, structural recursion only)

  def align_up(0, align) when is_integer(align) and align > 0, do: 0
  def align_up(n, 1) when is_integer(n) and n >= 0, do: n

  def align_up(n, align)
      when is_integer(n) and n > 0 and is_integer(align) and align > 1 do
    div(n + align - 1, align) * align
  end

  def overlaps?(b1, d1, b2, d2)
      when is_integer(b1) and is_integer(d1) and is_integer(b2) and is_integer(d2) do
    b1 <= d2 and b2 <= d1
  end

  def spans_disjoint?(off1, sz1, off2, sz2)
      when is_integer(off1) and is_integer(sz1) and is_integer(off2) and is_integer(sz2) do
    sz1 == 0 or sz2 == 0 or off1 + sz1 <= off2 or off2 + sz2 <= off1
  end

  def conflict_free?(_b, _d, _off, _sz, []), do: true

  def conflict_free?(b, d, off, sz, [{_k, ob, od, ooff, osz} | rest])
      when is_integer(b) and is_integer(d) and is_integer(off) and is_integer(sz) and
             is_integer(ob) and is_integer(od) and is_integer(ooff) and is_integer(osz) do
    (not overlaps?(b, d, ob, od) or spans_disjoint?(off, sz, ooff, osz)) and
      conflict_free?(b, d, off, sz, rest)
  end

  def conflict_free?(_b, _d, _off, _sz, _other), do: false

  def max_end([]), do: 0

  def max_end([{_k, _b, _d, off, sz} | rest]) when is_integer(off) and is_integer(sz) do
    r = max_end(rest)
    e = off + sz
    if e >= r, do: e, else: r
  end

  def max_end(_), do: 0

  def top_offset(placed, align) when is_integer(align) and align > 0 do
    e = max_end(placed)
    if e <= 0, do: 0, else: align_up(e, align)
  end

  def valid_entry?({_k, b, d, off, sz}, align)
      when is_integer(b) and is_integer(d) and is_integer(off) and is_integer(sz) and
             is_integer(align) and align > 0 do
    b <= d and off >= 0 and sz >= 0 and rem(off, align) == 0 and rem(sz, align) == 0
  end

  def valid_entry?(_, _), do: false

  def valid_plan?([], align) when is_integer(align) and align > 0, do: true

  def valid_plan?([{_k, b, d, off, sz} = entry | rest], align)
      when is_integer(align) and align > 0 do
    valid_entry?(entry, align) and conflict_free?(b, d, off, sz, rest) and
      valid_plan?(rest, align)
  end

  def valid_plan?(_, _), do: false

  def same_span?({_k1, b1, d1, off1, sz1}, {_k2, b2, d2, off2, sz2})
      when is_integer(b1) and is_integer(d1) and is_integer(off1) and is_integer(sz1) and
             is_integer(b2) and is_integer(d2) and is_integer(off2) and is_integer(sz2) do
    b1 == b2 and d1 == d2 and off1 == off2 and sz1 == sz2
  end

  def same_span?(_, _), do: false

  def member_entry?(_e, []), do: false

  def member_entry?(e, [h | t]) do
    same_span?(e, h) or member_entry?(e, t)
  end

  def member_entry?(_, _), do: false

  def pair_in_plan?(_e1, _e2, []), do: false

  def pair_in_plan?(e1, e2, [h | t]) do
    (same_span?(h, e1) and member_entry?(e2, t)) or pair_in_plan?(e1, e2, t)
  end

  def pair_in_plan?(_, _, _), do: false

  def valid_item?({_k, b, d, sz, hint})
      when is_integer(b) and is_integer(d) and is_integer(sz) and is_integer(hint) do
    b <= d and sz >= 0
  end

  def valid_item?(_), do: false

  def place_one({key, b, d, sz, hint}, placed, align)
      when is_integer(b) and is_integer(d) and is_integer(sz) and sz >= 0 and
             is_integer(hint) and is_integer(align) and align > 0 do
    asz = align_up(sz, align)

    off =
      if hint >= 0 and rem(hint, align) == 0 and conflict_free?(b, d, hint, asz, placed) do
        hint
      else
        top_offset(placed, align)
      end

    [{key, b, d, off, asz} | placed]
  end

  def shifted_children_valid?([], _reg_off, _reg_sz, _stage_idx, _align, _parent_others, _total),
    do: true

  def shifted_children_valid?(
        [{_ck, cb, cd, c_off, c_sz} | rest],
        reg_off,
        reg_sz,
        stage_idx,
        align,
        parent_others,
        total
      )
      when is_integer(cb) and is_integer(cd) and is_integer(c_off) and is_integer(c_sz) and
             is_integer(reg_off) and is_integer(reg_sz) and is_integer(stage_idx) and
             is_integer(align) and align > 0 and is_integer(total) do
    shifted_off = reg_off + c_off

    cb <= cd and c_off >= 0 and c_sz >= 0 and c_off + c_sz <= reg_sz and
      rem(shifted_off, align) == 0 and rem(c_sz, align) == 0 and
      shifted_off + c_sz <= total and
      conflict_free?(stage_idx, stage_idx, shifted_off, c_sz, parent_others) and
      shifted_children_valid?(rest, reg_off, reg_sz, stage_idx, align, parent_others, total)
  end

  def shifted_children_valid?(_, _, _, _, _, _, _), do: false

  def can_share_slot?(_b, _d, []), do: true

  def can_share_slot?(b, d, [{ob, od} | rest])
      when is_integer(b) and is_integer(d) and is_integer(ob) and is_integer(od) do
    not overlaps?(b, d, ob, od) and can_share_slot?(b, d, rest)
  end

  def can_share_slot?(_, _, _), do: false

  def slot_busy_disjoint?([]), do: true

  def slot_busy_disjoint?([{b, d} | rest]) when is_integer(b) and is_integer(d) do
    b <= d and can_share_slot?(b, d, rest) and slot_busy_disjoint?(rest)
  end

  def slot_busy_disjoint?(_), do: false

  ## Runtime-Max Symbolic Size Expressions & Dominance

  @spec plain_sym?(term()) :: boolean()
  def plain_sym?({:max, _}), do: false
  def plain_sym?({:add, _}), do: false
  def plain_sym?({:prod, _}), do: false
  def plain_sym?({:max1, _}), do: false
  def plain_sym?({:align, _, _}), do: false
  def plain_sym?(_), do: true

  @spec size_align(size_expr(), pos_integer()) :: size_expr()
  def size_align(0, align) when is_integer(align) and align > 0, do: 0

  def size_align(n, align) when is_integer(n) and n > 0 and is_integer(align) and align > 0 do
    align_up(n, align)
  end

  def size_align(expr, 1), do: expr

  def size_align({:max, terms}, align) when is_integer(align) and align > 0 do
    Enum.reduce(terms, 0, fn t, acc -> size_max(acc, size_align(t, align)) end)
  end

  def size_align({:add, terms} = expr, align) when is_integer(align) and align > 0 do
    cond do
      Enum.all?(terms, &is_integer/1) ->
        sum = Enum.sum(terms)
        if sum <= 0, do: 0, else: align_up(sum, align)

      Enum.all?(terms, &size_divisible_by?(&1, align)) ->
        expr

      true ->
        {:align, expr, align}
    end
  end

  def size_align({:align, _expr, a} = expr, align)
      when is_integer(a) and a > 0 and is_integer(align) and align > 0 and rem(a, align) == 0 do
    expr
  end

  def size_align(expr, align) when is_integer(align) and align > 0 do
    cond do
      size_divisible_by?(expr, align) -> expr
      plain_sym?(expr) -> SymDim.align_up(expr, align)
      true -> {:align, expr, align}
    end
  end

  @spec size_divisible_by?(size_expr(), pos_integer()) :: boolean()
  def size_divisible_by?(_expr, 1), do: true

  def size_divisible_by?({:max, terms}, align),
    do: Enum.all?(terms, &size_divisible_by?(&1, align))

  def size_divisible_by?({:add, terms}, align),
    do: Enum.all?(terms, &size_divisible_by?(&1, align))

  def size_divisible_by?({:prod, factors}, align),
    do: Enum.any?(factors, &size_divisible_by?(&1, align))

  def size_divisible_by?({:align, _expr, a}, align) when is_integer(a) and a > 0,
    do: rem(a, align) == 0

  def size_divisible_by?({:max1, _expr}, _align), do: false

  def size_divisible_by?(sym, align), do: SymDim.divisible_by?(sym, align)

  @spec size_add(size_expr(), size_expr()) :: size_expr()
  def size_add(a, 0), do: a
  def size_add(0, b), do: b
  def size_add(a, b) when is_integer(a) and is_integer(b), do: a + b

  def size_add(a, b) do
    if plain_sym?(a) and plain_sym?(b) do
      SymDim.add(a, b)
    else
      parts = flatten_add(a) ++ flatten_add(b)
      {plain, non_plain} = Enum.split_with(parts, &plain_sym?/1)
      plain_sum = Enum.reduce(plain, 0, &SymDim.add(&2, &1))

      combined =
        if plain_sum == 0 do
          non_plain
        else
          [plain_sum | non_plain]
        end

      case combined do
        [] -> 0
        [single] -> single
        many -> {:add, many}
      end
    end
  end

  @spec size_max(size_expr(), size_expr()) :: size_expr()
  def size_max(a, 0), do: a
  def size_max(0, b), do: b
  def size_max(a, a), do: a
  def size_max(a, b) when is_integer(a) and is_integer(b), do: max(a, b)

  def size_max(a, b) do
    cond do
      dominates?(a, b) ->
        a

      dominates?(b, a) ->
        b

      true ->
        terms = flatten_max(a) ++ flatten_max(b)
        pruned = prune_dominated_max_terms(terms)

        case pruned do
          [] -> 0
          [single] -> single
          many -> {:max, many}
        end
    end
  end

  @spec eval_size(size_expr(), tuple()) :: non_neg_integer()
  def eval_size(expr, dims) do
    val = eval_i64_signed(expr, dims)
    if val < 0, do: 0, else: val
  end

  defp eval_i64_signed(n, _dims) when is_integer(n) do
    validate_i64_range!(n)
    n
  end

  defp eval_i64_signed({:add, terms}, dims) do
    val = Enum.reduce(terms, 0, fn t, acc -> acc + eval_i64_signed(t, dims) end)
    validate_i64_range!(val)
    val
  end

  defp eval_i64_signed({:max, []}, _dims), do: 0

  defp eval_i64_signed({:max, [first | rest]}, dims) do
    val =
      Enum.reduce(rest, eval_i64_signed(first, dims), fn t, acc ->
        max(acc, eval_i64_signed(t, dims))
      end)

    validate_i64_range!(val)
    val
  end

  defp eval_i64_signed({:prod, _} = prod, dims) do
    eval_prod_i64(flatten_prod(prod), dims)
  end

  defp eval_i64_signed({:max1, expr}, dims) do
    max(eval_i64_signed(expr, dims), 1)
  end

  defp eval_i64_signed({:align, expr, align}, dims) do
    validate_pos_i64!(align, "alignment")
    v = eval_i64_signed(expr, dims)
    val = if v <= 0, do: 0, else: align_up(v, align)
    validate_i64_range!(val)
    val
  end

  defp eval_i64_signed(%SymDim.Align{expr: expr, align: align}, dims) do
    validate_pos_i64!(align, "alignment")
    v = eval_i64_signed(expr, dims)
    val = if v <= 0, do: 0, else: align_up(v, align)
    validate_i64_range!(val)
    val
  end

  defp eval_i64_signed(%SymDim.Max1{expr: expr}, dims) do
    max(eval_i64_signed(expr, dims), 1)
  end

  defp eval_i64_signed(%SymDim.Div{num: num, den: den, mode: :ceil}, dims) do
    validate_pos_i64!(den, "ceiling division denominator")
    n = eval_i64_signed(num, dims)
    val = if n <= 0, do: 0, else: div(n - 1, den) + 1
    validate_i64_range!(val)
    val
  end

  defp eval_i64_signed(%SymDim.Div{num: num, den: den, mode: :floor}, dims) do
    validate_pos_i64!(den, "floor division denominator")
    n = eval_i64_signed(num, dims)
    val = Integer.floor_div(n, den)
    validate_i64_range!(val)
    val
  end

  defp eval_i64_signed(%SymDim.Sum{parts: parts}, dims) do
    val = Enum.reduce(parts, 0, fn p, acc -> acc + eval_i64_signed(p, dims) end)
    validate_i64_range!(val)
    val
  end

  defp eval_i64_signed(%SymDim.Prod{} = prod, dims) do
    eval_prod_i64(flatten_prod(prod), dims)
  end

  defp eval_i64_signed(%SymDim{terms: terms}, dims) when is_tuple(dims) do
    val =
      Enum.reduce(terms, 0, fn {c, vars}, acc ->
        validate_i64_range!(c)

        prod =
          Enum.reduce(vars, c, fn {idx, exp}, p ->
            d = elem(dims, idx)
            validate_i64_range!(d)
            p * pow_int(d, exp)
          end)

        acc + prod
      end)

    validate_i64_range!(val)
    val
  end

  defp eval_prod_i64(factors, dims) do
    val =
      Enum.reduce_while(factors, [], fn f, acc ->
        case eval_i64_signed(f, dims) do
          0 -> {:halt, 0}
          v -> {:cont, [v | acc]}
        end
      end)
      |> case do
        0 -> 0
        vals -> Enum.reduce(vals, 1, &(&1 * &2))
      end

    validate_i64_range!(val)
    val
  end

  defp pow_int(_base, 0), do: 1
  defp pow_int(base, 1), do: base

  defp pow_int(base, exp) when is_integer(exp) and exp > 1 do
    half = pow_int(base, div(exp, 2))
    if rem(exp, 2) == 0, do: half * half, else: half * half * base
  end

  @spec to_mojo_int(size_expr()) :: String.t()
  def to_mojo_int(n) when is_integer(n) do
    validate_i64_range!(n)
    Integer.to_string(n)
  end

  def to_mojo_int({:add, []}), do: "0"
  def to_mojo_int({:add, [single]}), do: to_mojo_int(single)

  def to_mojo_int({:add, terms}) do
    "(" <> Enum.map_join(terms, " + ", &to_mojo_int/1) <> ")"
  end

  def to_mojo_int({:max, []}), do: "0"
  def to_mojo_int({:max, [single]}), do: to_mojo_int(single)

  def to_mojo_int({:max, [first | rest]}) do
    Enum.reduce(rest, to_mojo_int(first), fn t, acc ->
      "max(" <> acc <> ", " <> to_mojo_int(t) <> ")"
    end)
  end

  def to_mojo_int({:prod, _} = prod), do: emit_mojo_prod(flatten_prod(prod))

  def to_mojo_int({:max1, expr}), do: "max(#{to_mojo_int(expr)}, 1)"

  def to_mojo_int({:align, expr, align}) do
    validate_pos_i64!(align, "alignment")
    e = to_mojo_int(expr)

    if align == 1 do
      "max(0, #{e})"
    else
      "(0 if (#{e}) <= 0 else (((#{e} - 1) // #{align}) + 1) * #{align})"
    end
  end

  def to_mojo_int(%SymDim.Div{num: num, den: den, mode: :ceil}) do
    validate_pos_i64!(den, "ceiling division denominator")
    e = to_mojo_int(num)

    if den == 1 do
      "(0 if (#{e}) <= 0 else #{e})"
    else
      "(0 if (#{e}) <= 0 else (((#{e} - 1) // #{den}) + 1))"
    end
  end

  def to_mojo_int(%SymDim.Div{num: num, den: den, mode: :floor}) do
    validate_pos_i64!(den, "floor division denominator")
    if den == 1, do: to_mojo_int(num), else: "(#{to_mojo_int(num)} // #{den})"
  end

  def to_mojo_int(%SymDim.Align{expr: expr, align: align}) do
    validate_pos_i64!(align, "alignment")
    e = to_mojo_int(expr)

    if align == 1 do
      "max(0, #{e})"
    else
      "(0 if (#{e}) <= 0 else (((#{e} - 1) // #{align}) + 1) * #{align})"
    end
  end

  def to_mojo_int(%SymDim.Max1{expr: expr}), do: "max(#{to_mojo_int(expr)}, 1)"

  def to_mojo_int(%SymDim.Sum{parts: []}), do: "0"
  def to_mojo_int(%SymDim.Sum{parts: [single]}), do: to_mojo_int(single)

  def to_mojo_int(%SymDim.Sum{parts: parts}) do
    "(" <> Enum.map_join(parts, " + ", &to_mojo_int/1) <> ")"
  end

  def to_mojo_int(%SymDim.Prod{} = prod), do: emit_mojo_prod(flatten_prod(prod))

  def to_mojo_int(%SymDim{terms: terms} = sym) do
    Enum.each(terms, fn {c, _vars} -> validate_i64_range!(c) end)
    SymDim.to_mojo_int(sym)
  end

  @spec to_mojo_i64(size_expr()) :: String.t()
  def to_mojo_i64(expr), do: "Int64(#{to_mojo_int(expr)})"

  @spec to_mojo_row_major([size_expr()] | tuple()) :: String.t()
  def to_mojo_row_major(shape) when is_tuple(shape),
    do: to_mojo_row_major(Tuple.to_list(shape))

  def to_mojo_row_major(dims) when is_list(dims) do
    if Enum.all?(dims, &is_integer/1) do
      Enum.each(dims, &validate_i64_range!/1)
      "row_major[#{Enum.join(dims, ", ")}]()"
    else
      coords =
        Enum.map_join(dims, ", ", fn
          d when is_integer(d) ->
            validate_i64_range!(d)
            "Idx[#{d}]"

          d ->
            to_mojo_int(d)
        end)

      "row_major(Coord(#{coords}))"
    end
  end

  defp emit_mojo_prod([]), do: "1"
  defp emit_mojo_prod([single]), do: to_mojo_int(single)

  defp emit_mojo_prod(factors) do
    prod_expr = "(" <> Enum.map_join(factors, " * ", &to_mojo_int/1) <> ")"

    if Enum.any?(factors, &(not SymDim.always_positive?(&1))) do
      zero_cond = Enum.map_join(factors, " or ", &"(#{to_mojo_int(&1)} == 0)")
      "(0 if (#{zero_cond}) else #{prod_expr})"
    else
      prod_expr
    end
  end

  defp flatten_prod({:prod, factors}), do: Enum.flat_map(factors, &flatten_prod/1)
  defp flatten_prod(%SymDim.Prod{factors: factors}), do: Enum.flat_map(factors, &flatten_prod/1)
  defp flatten_prod(other), do: [other]

  defp validate_i64_range!(n) when is_integer(n) do
    if n < @min_i64 or n > @max_i64 do
      raise ArithmeticError, "buffer plan integer literal overflowed Int64: #{n}"
    end

    :ok
  end

  defp validate_i64_signed!(n) when is_integer(n) do
    if n < -@max_i64 or n > @max_i64 do
      raise ArithmeticError, "buffer plan integer literal overflowed Int64: #{n}"
    end

    :ok
  end

  defp validate_pos_i64!(n, label) do
    unless is_integer(n) and n >= 1 and n <= @max_i64 do
      raise ArgumentError, "buffer plan #{label} must be in 1..#{@max_i64}, got: #{inspect(n)}"
    end

    :ok
  end

  @doc false
  # Conservative sound dominance check: returns true only when `cap >= req` holds for all
  # valid dynamic dimensions (>= 1). Never calls `SymDim.neg/1` on non-polynomial structs.
  @spec dominates?(size_expr(), size_expr()) :: boolean()
  def dominates?(cap, req) when cap == req, do: true
  def dominates?(cap, 0) when is_integer(cap) and cap >= 0, do: true

  def dominates?(cap, req)
      when is_integer(cap) and is_integer(req) and cap >= 0 and req >= 0 do
    cap >= req
  end

  def dominates?(cap, {:max, terms}), do: Enum.all?(terms, &dominates?(cap, &1))
  def dominates?({:max, terms}, req), do: Enum.any?(terms, &dominates?(&1, req))

  def dominates?(%SymDim.Align{expr: e, align: a}, req) when is_integer(a) and a > 0 do
    case req do
      %SymDim.Align{expr: e2, align: a2} when a == a2 -> dominates?(e, e2)
      {:align, e2, a2} when a == a2 -> dominates?(e, e2)
      _ -> dominates?(e, req)
    end
  end

  def dominates?({:align, e, a}, req) when is_integer(a) and a > 0 do
    case req do
      {:align, e2, a2} when a == a2 -> dominates?(e, e2)
      %SymDim.Align{expr: e2, align: a2} when a == a2 -> dominates?(e, e2)
      _ -> dominates?(e, req)
    end
  end

  def dominates?(%SymDim.Max1{expr: e}, req) do
    case req do
      %SymDim.Max1{expr: e2} -> dominates?(e, e2)
      {:max1, e2} -> dominates?(e, e2)
      1 -> true
      0 -> true
      _ -> dominates?(e, req)
    end
  end

  def dominates?({:max1, e}, req) do
    case req do
      {:max1, e2} -> dominates?(e, e2)
      %SymDim.Max1{expr: e2} -> dominates?(e, e2)
      1 -> true
      0 -> true
      _ -> dominates?(e, req)
    end
  end

  def dominates?({:prod, fs1}, {:prod, fs2}) when length(fs1) == length(fs2) do
    Enum.all?(Enum.zip(fs1, fs2), fn {a, b} ->
      nonneg_size_expr?(a) and nonneg_size_expr?(b) and dominates?(a, b)
    end)
  end

  def dominates?(
        %SymDim.Div{num: n1, den: d, mode: m},
        %SymDim.Div{num: n2, den: d, mode: m}
      )
      when is_integer(d) and d > 0 do
    dominates?(n1, n2)
  end

  def dominates?(cap, req) do
    with {:ok, cap_map} <- pure_nonneg_poly_map(cap),
         {:ok, req_map} <- pure_nonneg_poly_map(req) do
      poly_dominates?(cap_map, req_map)
    else
      _ -> false
    end
  end

  defp pure_nonneg_poly_map(n) when is_integer(n) and n >= 0 do
    if n == 0, do: {:ok, %{}}, else: {:ok, %{[] => n}}
  end

  defp pure_nonneg_poly_map(%SymDim{terms: terms}) do
    if Enum.all?(terms, fn {c, _v} -> is_integer(c) and c >= 0 end) do
      acc =
        Enum.reduce(terms, %{}, fn {c, v}, m ->
          if c == 0, do: m, else: Map.update(m, v, c, &(&1 + c))
        end)

      {:ok, acc}
    else
      :error
    end
  end

  defp pure_nonneg_poly_map(_), do: :error

  defp poly_dominates?(cap_map, req_map) do
    Enum.all?(req_map, fn {vars, req_c} ->
      Map.get(cap_map, vars, 0) >= req_c
    end)
  end

  defp flatten_add({:add, terms}), do: Enum.flat_map(terms, &flatten_add/1)
  defp flatten_add(0), do: []
  defp flatten_add(other), do: [other]

  defp flatten_max({:max, terms}), do: Enum.flat_map(terms, &flatten_max/1)
  defp flatten_max(0), do: []
  defp flatten_max(other), do: [other]

  defp prune_dominated_max_terms(terms) do
    indexed = terms |> Enum.uniq() |> Enum.with_index()

    indexed
    |> Enum.reject(fn {t, i} ->
      Enum.any?(indexed, fn {other, j} ->
        j != i and dominates?(other, t) and (not dominates?(t, other) or j < i)
      end)
    end)
    |> Enum.map(&elem(&1, 0))
  end

  ## Verified Static + Symbolic + Hierarchical Drivers

  @doc false
  # Plans a flat list of static intervals `{key, b, d, raw_bytes}` across three deterministic
  # orderings (stable `{birth, -bytes}` first-fit, tie-broken `{birth, -bytes, death, key}`
  # first-fit, and size-descending `{-bytes, birth, death, key}` best-fit), passing every
  # placement through the Lean-proved `place_one/3` kernel and runtime-asserting `valid_plan?/2`.
  @spec plan_static([interval()], pos_integer()) ::
          {%{optional(term()) => non_neg_integer()}, non_neg_integer(), list()}
  def plan_static([], _align), do: {%{}, 0, []}

  def plan_static(intervals, align) when is_integer(align) and align > 0 do
    assert_unique_interval_keys!(intervals)

    norm =
      Enum.map(intervals, fn {key, b, d, bytes} ->
        sz = align_up(max(bytes, 0), align)
        {key, b, max(b, d), sz}
      end)

    orig_order = Enum.sort_by(norm, fn {_key, b, _d, sz} -> {b, -sz} end)
    ff_order = Enum.sort_by(norm, fn {key, b, d, sz} -> {b, -sz, d, key} end)
    bf_order = Enum.sort_by(norm, fn {key, b, d, sz} -> {-sz, b, d, key} end)

    candidates = [
      run_static_strategy(orig_order, :first_fit, align),
      run_static_strategy(ff_order, :first_fit, align),
      run_static_strategy(bf_order, :best_fit, align)
    ]

    {best_placed, best_total} =
      Enum.min_by(candidates, fn {_placed, total} -> total end)

    if not valid_plan?(best_placed, align) do
      raise RuntimeError, "BufferPlan internal error: invalid static buffer layout"
    end

    offsets = Map.new(best_placed, fn {key, _b, _d, off, _sz} -> {key, off} end)
    {offsets, best_total, best_placed}
  end

  defp run_static_strategy(ordered, mode, align) do
    placed =
      Enum.reduce(ordered, [], fn {key, b, d, sz}, acc ->
        hint = compute_hint(acc, b, d, sz, mode)
        place_one({key, b, d, sz, hint}, acc, align)
      end)

    {placed, top_offset(placed, align)}
  end

  defp compute_hint(_placed, _b, _d, 0, _mode), do: 0

  defp compute_hint(placed, b, d, sz, mode) do
    active =
      for(
        {_k, ob, od, ooff, osz} <- placed,
        osz > 0 and overlaps?(b, d, ob, od),
        do: {ooff, ooff + osz}
      )
      |> Enum.sort()

    case mode do
      :first_fit -> find_first_fit(active, 0, sz)
      :best_fit -> find_best_fit(active, 0, sz, nil)
    end
  end

  defp find_first_fit([], cursor, _sz), do: cursor

  defp find_first_fit([{s, e} | rest], cursor, sz) do
    if cursor + sz <= s do
      cursor
    else
      find_first_fit(rest, max(cursor, e), sz)
    end
  end

  defp find_best_fit([], cursor, _sz, nil), do: cursor
  defp find_best_fit([], _cursor, _sz, {_gap, best_off}), do: best_off

  defp find_best_fit([{s, e} | rest], cursor, sz, best) do
    best =
      if cursor + sz <= s do
        gap = s - cursor

        case best do
          nil -> {gap, cursor}
          {best_gap, _} when gap < best_gap -> {gap, cursor}
          _ -> best
        end
      else
        best
      end

    find_best_fit(rest, max(cursor, e), sz, best)
  end

  @doc false
  # Plans a flat list of mixed static and symbolic intervals:
  # - Static intervals pack cleanly into `[0, static_total)` via verified `plan_static/2`.
  # - Symbolic intervals pack into disjoint runtime-max slots starting at
  #   `align_up(static_total, align)`, never calling `SymDim.neg/1` on non-polynomials.
  @spec plan_mixed([interval()], pos_integer()) ::
          {%{optional(term()) => size_expr()}, size_expr()}
  def plan_mixed(intervals, align) when is_integer(align) and align > 0 do
    {offsets, total, _static_placed, _static_total} = plan_mixed_detailed(intervals, align)
    {offsets, total}
  end

  defp plan_mixed_detailed([], _align), do: {%{}, 0, [], 0}

  defp plan_mixed_detailed(intervals, align) when is_integer(align) and align > 0 do
    assert_unique_interval_keys!(intervals)

    {static_iv, sym_iv} =
      Enum.split_with(intervals, fn {_k, _b, _d, bytes} -> is_integer(bytes) end)

    {static_offsets, static_total, static_placed} = plan_static(static_iv, align)

    if sym_iv == [] do
      {static_offsets, static_total, static_placed, static_total}
    else
      sym_base = align_up(static_total, align)
      {sym_offsets, total_bytes} = pack_symbolic_slots(sym_iv, sym_base, align)

      {merge_unique_offsets!(static_offsets, sym_offsets), total_bytes, static_placed,
       static_total}
    end
  end

  defp pack_symbolic_slots(sym_intervals, sym_base, align) do
    sorted =
      sym_intervals
      |> Enum.map(fn {key, b, d, bytes} ->
        if not nonneg_size_expr?(bytes) do
          raise ArgumentError,
                "symbolic buffer size must be provably non-negative for key #{inspect(key)}, got: #{inspect(bytes)}"
        end

        {key, b, max(b, d), size_align(bytes, align)}
      end)
      |> Enum.sort_by(fn {key, b, d, _bytes} -> {b, d, key} end)

    {assignments, slots} =
      Enum.reduce(sorted, {[], []}, fn {key, b, d, bytes}, {assigns, slots} ->
        case find_best_symbolic_slot(slots, b, d, bytes) do
          {:ok, slot_idx, new_size} ->
            slot = Enum.at(slots, slot_idx)

            updated = %{
              slot
              | size: new_size,
                busy: [{b, d} | slot.busy],
                reqs: [bytes | slot.reqs]
            }

            {[{key, slot_idx} | assigns], List.replace_at(slots, slot_idx, updated)}

          :none ->
            slot_idx = length(slots)
            new_slot = %{size: bytes, busy: [{b, d}], reqs: [bytes]}
            {[{key, slot_idx} | assigns], slots ++ [new_slot]}
        end
      end)

    if not valid_symbolic_slots?(slots, align) do
      raise RuntimeError, "BufferPlan internal error: invalid symbolic slot packing"
    end

    {slot_offset_list, total_bytes} =
      Enum.map_reduce(slots, sym_base, fn slot, cursor ->
        {cursor, size_add(cursor, slot.size)}
      end)

    slot_offset_tuple = List.to_tuple(slot_offset_list)

    offsets =
      Map.new(assignments, fn {key, slot_idx} ->
        {key, elem(slot_offset_tuple, slot_idx)}
      end)

    {offsets, total_bytes}
  end

  defp valid_symbolic_slots?(slots, align) do
    Enum.all?(slots, fn slot ->
      slot_busy_disjoint?(slot.busy) and
        nonneg_size_expr?(slot.size) and
        size_divisible_by?(slot.size, align) and
        Enum.all?(slot.reqs, &dominates?(slot.size, &1))
    end)
  end

  defp nonneg_size_expr?(n) when is_integer(n), do: n >= 0

  defp nonneg_size_expr?(%SymDim.Align{expr: expr, align: a})
       when is_integer(a) and a > 0,
       do: nonneg_size_expr?(expr)

  defp nonneg_size_expr?(%SymDim.Max1{}), do: true

  defp nonneg_size_expr?({:align, expr, a})
       when is_integer(a) and a > 0,
       do: nonneg_size_expr?(expr)

  defp nonneg_size_expr?({:max1, {:prod, _} = prod}), do: nonneg_size_expr?(prod)
  defp nonneg_size_expr?({:max1, _expr}), do: true

  defp nonneg_size_expr?(%SymDim{terms: terms}) do
    {nonconst_neg?, pos_sum, const_sum} =
      Enum.reduce(terms, {false, 0, 0}, fn {c, vars}, {neg?, p, k} ->
        cond do
          not is_integer(c) -> {true, p, k}
          vars == [] -> {neg?, p, k + c}
          c < 0 -> {true, p, k}
          true -> {neg?, p + c, k}
        end
      end)

    not nonconst_neg? and pos_sum + const_sum >= 0
  end

  defp nonneg_size_expr?(%SymDim.Div{num: num, den: den}) when is_integer(den) and den > 0 do
    nonneg_size_expr?(num)
  end

  defp nonneg_size_expr?(%SymDim.Sum{parts: parts}),
    do: Enum.all?(parts, &nonneg_size_expr?/1)

  defp nonneg_size_expr?(%SymDim.Prod{factors: factors}),
    do: Enum.all?(factors, &nonneg_size_expr?/1)

  defp nonneg_size_expr?({:add, terms}), do: Enum.all?(terms, &nonneg_size_expr?/1)
  defp nonneg_size_expr?({:max, terms}), do: Enum.all?(terms, &nonneg_size_expr?/1)
  defp nonneg_size_expr?({:prod, factors}), do: Enum.all?(factors, &nonneg_size_expr?/1)
  defp nonneg_size_expr?(_), do: false

  defp assert_unique_interval_keys!(intervals) do
    Enum.reduce(intervals, MapSet.new(), fn {key, _b, _d, _sz}, seen ->
      if MapSet.member?(seen, key) do
        raise ArgumentError, "duplicate buffer key in BufferPlan: #{inspect(key)}"
      end

      MapSet.put(seen, key)
    end)

    :ok
  end

  defp merge_unique_offsets!(left, right) do
    Enum.reduce(right, left, fn {k, v}, acc ->
      if Map.has_key?(acc, k) do
        raise ArgumentError, "duplicate buffer key across hierarchical BufferPlan: #{inspect(k)}"
      end

      Map.put(acc, k, v)
    end)
  end

  defp find_best_symbolic_slot(slots, b, d, bytes) do
    indexed = Enum.with_index(slots)

    disjoint =
      Enum.filter(indexed, fn {slot, _idx} ->
        can_share_slot?(b, d, slot.busy)
      end)

    cond do
      match = Enum.find(disjoint, fn {slot, _idx} -> slot.size == bytes end) ->
        {slot, idx} = match
        {:ok, idx, slot.size}

      match = Enum.find(disjoint, fn {slot, _idx} -> dominates?(slot.size, bytes) end) ->
        {slot, idx} = match
        {:ok, idx, slot.size}

      match = Enum.find(disjoint, fn {slot, _idx} -> dominates?(bytes, slot.size) end) ->
        {_slot, idx} = match
        {:ok, idx, bytes}

      match = List.first(disjoint) ->
        {slot, idx} = match
        {:ok, idx, size_max(slot.size, bytes)}

      true ->
        :none
    end
  end

  @doc false
  # Hierarchical region-aware buffer planner supporting arbitrarily nested `:cond`
  # branch overlays and `:while` state-vs-body-local disjoint regions across both
  # static and symbolic buffer sizes. Validates every static sub-plan and shifted
  # region placement against the parent layout via `valid_plan?/2` and
  # `shifted_children_valid?/7`.
  @spec plan_hierarchical(plan_spec(), pos_integer()) ::
          {%{optional(term()) => size_expr()}, size_expr()}
  def plan_hierarchical(spec, align) when is_integer(align) and align > 0 do
    {offsets, total_bytes, _static_entries} = plan_hierarchical_detailed(spec, align)
    {offsets, total_bytes}
  end

  defp plan_hierarchical_detailed(spec, align) do
    base_intervals = Map.get(spec, :intervals, [])
    regions = Map.get(spec, :regions, [])

    {region_intervals, child_plans} =
      Enum.reduce(regions, {[], []}, fn region, {iv_acc, ch_acc} ->
        case region do
          {:cond_region, stage_idx, branch_specs} ->
            branch_results = Enum.map(branch_specs, &plan_hierarchical_detailed(&1, align))

            peak_bytes =
              Enum.reduce(branch_results, 0, fn {_offs, sub_total, _sub_static}, acc ->
                size_max(acc, size_align(sub_total, align))
              end)

            child_offsets =
              Enum.reduce(branch_results, %{}, fn {offs, _, _}, acc ->
                merge_unique_offsets!(acc, offs)
              end)

            branch_static_sets = Enum.map(branch_results, fn {_, _, st} -> st end)
            region_key = {:__region__, :cond, stage_idx}

            if peak_bytes == 0 do
              {iv_acc, [{:zero, child_offsets, stage_idx, 0, branch_static_sets} | ch_acc]}
            else
              {[{region_key, stage_idx, stage_idx, peak_bytes} | iv_acc],
               [{region_key, child_offsets, stage_idx, peak_bytes, branch_static_sets} | ch_acc]}
            end

          {:while_region, stage_idx, state_intervals, cond_spec, body_spec} ->
            # State buffers are live concurrently for the entire loop lifetime.
            norm_states =
              Enum.map(state_intervals, fn {k, _b, _d, sz} -> {k, 0, 0, sz} end)

            {state_offsets, state_total, state_static, _} =
              plan_mixed_detailed(norm_states, align)

            aligned_state_total = size_align(state_total, align)

            {cond_offsets, cond_total, cond_static} =
              plan_hierarchical_detailed(cond_spec, align)

            {body_offsets, body_total, body_static} =
              plan_hierarchical_detailed(body_spec, align)

            aligned_loop_local =
              size_max(size_align(cond_total, align), size_align(body_total, align))

            shifted_cond = shift_offsets(cond_offsets, aligned_state_total)
            shifted_body = shift_offsets(body_offsets, aligned_state_total)

            while_child_offsets =
              state_offsets
              |> merge_unique_offsets!(shifted_cond)
              |> merge_unique_offsets!(shifted_body)

            while_total = size_add(aligned_state_total, aligned_loop_local)

            while_static_sets =
              if is_integer(while_total) and is_integer(aligned_state_total) do
                shifted_cond_static = shift_placed(cond_static, aligned_state_total)
                shifted_body_static = shift_placed(body_static, aligned_state_total)

                max_cond_d = max_death(shifted_cond_static)
                max_body_d = max_death(shifted_body_static)
                state_for_cond = extend_state_lifetimes(state_static, max_cond_d)
                state_for_body = extend_state_lifetimes(state_static, max_body_d)

                if not valid_plan?(state_for_cond ++ shifted_cond_static, align) or
                     not valid_plan?(state_for_body ++ shifted_body_static, align) do
                  raise RuntimeError,
                        "BufferPlan internal error: invalid static :while state/local layout"
                end

                [state_static ++ shifted_cond_static, state_static ++ shifted_body_static]
              else
                []
              end

            region_key = {:__region__, :while, stage_idx}

            if while_total == 0 do
              {iv_acc, [{:zero, while_child_offsets, stage_idx, 0, while_static_sets} | ch_acc]}
            else
              {[{region_key, stage_idx, stage_idx, while_total} | iv_acc],
               [
                 {region_key, while_child_offsets, stage_idx, while_total, while_static_sets}
                 | ch_acc
               ]}
            end
        end
      end)

    {parent_offsets, total_bytes, parent_static, parent_static_total} =
      plan_mixed_detailed(base_intervals ++ region_intervals, align)

    {final_offsets, all_static_entries} =
      Enum.reduce(child_plans, {parent_offsets, base_static_only(parent_static)}, fn
        {:zero, child_offs, _stage_idx, _reg_sz, _static_sets}, {acc, st_acc} ->
          {merge_unique_offsets!(acc, child_offs), st_acc}

        {region_key, child_offs, stage_idx, reg_sz, static_sets}, {acc, st_acc} ->
          base_off = Map.fetch!(acc, region_key)

          new_st_acc =
            if is_integer(base_off) and is_integer(reg_sz) do
              parent_others = Enum.reject(parent_static, &(elem(&1, 0) == region_key))

              Enum.each(static_sets, fn child_static ->
                if not shifted_children_valid?(
                     child_static,
                     base_off,
                     reg_sz,
                     stage_idx,
                     align,
                     parent_others,
                     parent_static_total
                   ) do
                  raise RuntimeError,
                        "BufferPlan internal error: invalid shifted hierarchical region layout"
                end
              end)

              # Represent the region as its verified bounding span at [stage_idx, stage_idx]
              # for any enclosing parent region verification.
              [{region_key, stage_idx, stage_idx, base_off, reg_sz} | st_acc]
            else
              st_acc
            end

          shifted = shift_offsets(child_offs, base_off)
          {acc |> Map.delete(region_key) |> merge_unique_offsets!(shifted), new_st_acc}
      end)

    {final_offsets, total_bytes, all_static_entries}
  end

  defp base_static_only(parent_static) do
    Enum.reject(parent_static, fn
      {{:__region__, _, _}, _, _, _, _} -> true
      _ -> false
    end)
  end

  defp shift_placed(entries, 0), do: entries

  defp shift_placed(entries, delta) when is_integer(delta) do
    Enum.map(entries, fn {k, b, d, off, sz} -> {k, b, d, off + delta, sz} end)
  end

  defp max_death([]), do: 0
  defp max_death(entries), do: entries |> Enum.map(&elem(&1, 2)) |> Enum.max()

  defp extend_state_lifetimes(entries, max_d) do
    Enum.map(entries, fn {k, b, d, off, sz} -> {k, b, max(d, max_d), off, sz} end)
  end

  defp shift_offsets(offsets, 0), do: offsets

  defp shift_offsets(offsets, base_off) do
    Map.new(offsets, fn {k, off} -> {k, size_add(base_off, off)} end)
  end

  ## Graph Liveness, Alias Resolution, WAR Detection & Checked i64 Codegen

  @doc false
  @spec resolve_alias_root(integer(), %{optional(integer()) => integer()}) :: integer()
  def resolve_alias_root(id, alias_map) when is_map(alias_map) do
    resolve_alias_root(id, id, alias_map, map_size(alias_map) + 1)
  end

  defp resolve_alias_root(_id, orig_id, _alias_map, 0) do
    raise ArgumentError, "cyclic view_alias map detected starting at node #{orig_id}"
  end

  defp resolve_alias_root(id, orig_id, alias_map, fuel) do
    case Map.get(alias_map, id) do
      nil ->
        id

      ^id ->
        raise ArgumentError, "cyclic view_alias map detected starting at node #{orig_id}"

      src ->
        resolve_alias_root(src, orig_id, alias_map, fuel - 1)
    end
  end

  @doc false
  @spec collect_alias_map([tuple()]) :: %{optional(integer()) => integer()}
  def collect_alias_map(stages) when is_list(stages) do
    collect_alias_map(stages, %{})
  end

  defp collect_alias_map(stages, acc) do
    Enum.reduce(stages, acc, fn
      {:view_alias, st}, m ->
        Map.put(m, st.out_node, st.src)

      {:cond, st}, m ->
        subs = Enum.flat_map(st.clauses, fn c -> [c.pred_sub, c.branch_sub] end) ++ [st.else_sub]
        Enum.reduce(subs, m, fn sub, m_acc -> collect_alias_map(sub.stages, m_acc) end)

      {:while, st}, m ->
        m
        |> then(&collect_alias_map(st.cond_sub.stages, &1))
        |> then(&collect_alias_map(st.body_sub.stages, &1))

      _, m ->
        m
    end)
  end

  @doc false
  # Root-aware write-after-read conflict detection for `:while` loop `step_copies`.
  # Returns the sorted list of body output node IDs that must be staged before any
  # state buffer is overwritten (e.g., `(a, b) -> (b, a)` or aliased state swaps).
  @spec while_war_conflicts(map(), %{optional(integer()) => integer()}) :: [integer()]
  def while_war_conflicts(st, alias_map) do
    step_pairs = Enum.zip(st.body_sub.output_ids, st.state_ids)

    {_written_roots, war_srcs} =
      Enum.reduce(step_pairs, {MapSet.new(), MapSet.new()}, fn {bout_id, sid}, {written, conf} ->
        if bout_id == sid do
          {written, conf}
        else
          src_root = resolve_alias_root(bout_id, alias_map)
          dst_root = resolve_alias_root(sid, alias_map)

          conf =
            if src_root == dst_root or MapSet.member?(written, src_root) do
              MapSet.put(conf, bout_id)
            else
              conf
            end

          {MapSet.put(written, dst_root), conf}
        end
      end)

    war_srcs |> MapSet.to_list() |> Enum.sort()
  end

  @doc false
  # Emits an overflow-checked Mojo `Int` expression using `<prefix>*` helpers (default
  # `"_dfm_ws_chk_"`). Evaluates signed polynomial, factored product, and division
  # sub-expressions using `Int.min` as the overflow sentinel and wraps symbolic expressions
  # with `<prefix>size(...)`, returning `-1` on any negative top-level result or 64-bit
  # signed overflow.
  @spec to_mojo_checked_i64(size_expr(), String.t()) :: String.t()
  def to_mojo_checked_i64(expr, prefix \\ "_dfm_ws_chk_")

  def to_mojo_checked_i64(n, _prefix) when is_integer(n) do
    cond do
      n < 0 -> "-1"
      n > @max_i64 -> raise ArithmeticError, "buffer plan byte size overflowed Int64: #{n}"
      true -> Integer.to_string(n)
    end
  end

  def to_mojo_checked_i64(expr, prefix) when is_binary(prefix) do
    "#{prefix}size(" <> to_mojo_checked_i64_signed(expr, prefix) <> ")"
  end

  defp to_mojo_checked_i64_signed(n, _p) when is_integer(n) do
    validate_i64_signed!(n)
    Integer.to_string(n)
  end

  defp to_mojo_checked_i64_signed({:add, []}, _p), do: "0"

  defp to_mojo_checked_i64_signed({:add, [single]}, p),
    do: to_mojo_checked_i64_signed(single, p)

  defp to_mojo_checked_i64_signed({:add, [first | rest]}, p) do
    Enum.reduce(rest, to_mojo_checked_i64_signed(first, p), fn t, acc ->
      "#{p}add(" <> acc <> ", " <> to_mojo_checked_i64_signed(t, p) <> ")"
    end)
  end

  defp to_mojo_checked_i64_signed({:max, []}, _p), do: "0"

  defp to_mojo_checked_i64_signed({:max, [single]}, p),
    do: to_mojo_checked_i64_signed(single, p)

  defp to_mojo_checked_i64_signed({:max, [first | rest]}, p) do
    Enum.reduce(rest, to_mojo_checked_i64_signed(first, p), fn t, acc ->
      "#{p}max(" <> acc <> ", " <> to_mojo_checked_i64_signed(t, p) <> ")"
    end)
  end

  defp to_mojo_checked_i64_signed({:prod, _} = prod, p) do
    emit_checked_prod(flatten_prod(prod), p, true)
  end

  defp to_mojo_checked_i64_signed({:max1, e}, p) do
    "#{p}max(" <> to_mojo_checked_i64_signed(e, p) <> ", 1)"
  end

  defp to_mojo_checked_i64_signed({:align, e, a}, p) do
    validate_pos_i64!(a, "alignment")
    "#{p}align(" <> to_mojo_checked_i64_signed(e, p) <> ", " <> Integer.to_string(a) <> ")"
  end

  defp to_mojo_checked_i64_signed(%SymDim.Align{expr: e, align: a}, p) do
    validate_pos_i64!(a, "alignment")
    "#{p}align(" <> to_mojo_checked_i64_signed(e, p) <> ", " <> Integer.to_string(a) <> ")"
  end

  defp to_mojo_checked_i64_signed(%SymDim.Max1{expr: e}, p) do
    "#{p}max(" <> to_mojo_checked_i64_signed(e, p) <> ", 1)"
  end

  defp to_mojo_checked_i64_signed(%SymDim.Div{num: num, den: den, mode: :floor}, p) do
    validate_pos_i64!(den, "floor division denominator")

    "#{p}div(" <>
      to_mojo_checked_i64_signed(num, p) <> ", " <> Integer.to_string(den) <> ")"
  end

  defp to_mojo_checked_i64_signed(%SymDim.Div{num: num, den: den, mode: :ceil}, p) do
    validate_pos_i64!(den, "ceiling division denominator")

    "#{p}cdiv(" <>
      to_mojo_checked_i64_signed(num, p) <> ", " <> Integer.to_string(den) <> ")"
  end

  defp to_mojo_checked_i64_signed(%SymDim.Sum{parts: []}, _p), do: "0"

  defp to_mojo_checked_i64_signed(%SymDim.Sum{parts: [single]}, p),
    do: to_mojo_checked_i64_signed(single, p)

  defp to_mojo_checked_i64_signed(%SymDim.Sum{parts: [first | rest]}, p) do
    Enum.reduce(rest, to_mojo_checked_i64_signed(first, p), fn t, acc ->
      "#{p}add(" <> acc <> ", " <> to_mojo_checked_i64_signed(t, p) <> ")"
    end)
  end

  defp to_mojo_checked_i64_signed(%SymDim.Prod{} = prod, p) do
    flat = flatten_prod(prod)
    emit_checked_prod(flat, p, Enum.all?(flat, &nonneg_size_expr?/1))
  end

  defp to_mojo_checked_i64_signed(%SymDim{terms: []}, _p), do: "0"

  defp to_mojo_checked_i64_signed(%SymDim{terms: terms}, p) do
    [first | rest] = Enum.map(terms, &checked_signed_poly_term(&1, p))

    Enum.reduce(rest, first, fn t, acc ->
      "#{p}add(" <> acc <> ", " <> t <> ")"
    end)
  end

  defp to_mojo_checked_i64_signed(other, _p) do
    raise ArgumentError,
          "unsupported symbolic size expression for checked i64 codegen: #{inspect(other)}"
  end

  defp emit_checked_prod([], _p, _use_prod?), do: "1"
  defp emit_checked_prod([single], p, _use_prod?), do: to_mojo_checked_i64_signed(single, p)

  defp emit_checked_prod(factors, p, true) do
    "#{p}prod(" <> Enum.map_join(factors, ", ", &to_mojo_checked_i64_signed(&1, p)) <> ")"
  end

  defp emit_checked_prod([first | rest], p, false) do
    Enum.reduce(rest, to_mojo_checked_i64_signed(first, p), fn t, acc ->
      "#{p}mul(" <> acc <> ", " <> to_mojo_checked_i64_signed(t, p) <> ")"
    end)
  end

  defp checked_signed_poly_term({c, []}, p), do: to_mojo_checked_i64_signed(c, p)

  defp checked_signed_poly_term({c, vars}, p) do
    var_factors =
      Enum.flat_map(vars, fn {idx, exp} ->
        List.duplicate("Int(_dim_#{idx})", exp)
      end)

    factors =
      if c == 1 do
        var_factors
      else
        [to_mojo_checked_i64_signed(c, p) | var_factors]
      end

    case factors do
      [single] ->
        single

      [first | rest] ->
        Enum.reduce(rest, first, fn f, acc ->
          "#{p}mul(" <> acc <> ", " <> f <> ")"
        end)
    end
  end

  @doc false
  # Computes a buffer's raw (unaligned, >= 1 element) byte-size expression while keeping
  # multi-axis shapes with potentially-zero extents factored so zero-volume tensors never
  # trigger intermediate monomial overflow during checked i64 workspace sizing.
  @spec factored_raw_bytes(tuple(), DarkFlameMaster.Types.nx_type()) :: size_expr()
  def factored_raw_bytes(shape, type) when is_tuple(shape) do
    bw = DarkFlameMaster.Types.byte_width(type)
    size = DarkFlameMaster.Types.shape_size(shape)

    dims = Tuple.to_list(shape)
    sym_count = Enum.count(dims, &(not is_integer(&1)))
    non_unit_count = Enum.count(dims, &(&1 != 1))

    cond do
      is_integer(size) ->
        max(size, 1) * bw

      sym_count >= 1 and non_unit_count >= 2 and
        not Enum.all?(dims, &SymDim.always_positive?/1) and
          Enum.all?(dims, &nonneg_size_expr?/1) ->
        {:prod, [{:max1, {:prod, dims}}, bw]}

      true ->
        SymDim.mul(SymDim.max_one(size), bw)
    end
  end

  defp buffer_raw_bytes(buf) do
    cond do
      is_integer(buf.size) ->
        max(buf.size, 1) * DarkFlameMaster.Types.byte_width(buf.type)

      Map.has_key?(buf, :shape) and is_tuple(buf.shape) ->
        factored_raw_bytes(buf.shape, buf.type)

      true ->
        SymDim.mul(SymDim.max_one(buf.size), DarkFlameMaster.Types.byte_width(buf.type))
    end
  end

  @doc false
  # Builds a hierarchical `plan_spec` for a list of stages and local/temp buffers.
  # Supports optional per-stage scratch interval callbacks (`:extra_stage_intervals_fn`)
  # and per-while state staging buffer callbacks (`:extra_while_state_fn`).
  @spec build_region_spec([tuple()], [map()], [integer()], pos_integer(), keyword()) ::
          plan_spec()
  def build_region_spec(stages, buffers, output_ids, align, opts \\ []) do
    alias_map = Keyword.get(opts, :alias_map, %{})
    stage_reads_fn = Keyword.get(opts, :stage_reads_fn, &stage_reads/1)
    stage_writes_fn = Keyword.get(opts, :stage_writes_fn, &stage_writes/1)
    extra_stage_fn = Keyword.get(opts, :extra_stage_intervals_fn, fn _st, _idx -> [] end)
    extra_while_fn = Keyword.get(opts, :extra_while_state_fn, fn _st, _idx -> [] end)

    local_alias_map = collect_alias_map(stages, alias_map)
    child_opts = Keyword.put(opts, :alias_map, local_alias_map)

    temp_ids = MapSet.new(buffers, & &1.node_id)
    num_stages = length(stages)

    {births, deaths} =
      stages
      |> Enum.with_index()
      |> Enum.reduce({%{}, %{}}, fn {stage, idx}, {b_acc, d_acc} ->
        writes = stage_writes_fn.(stage)
        reads = collect_stage_reads(stage, stage_reads_fn)

        b_acc =
          Enum.reduce(writes, b_acc, fn nid, acc ->
            if MapSet.member?(temp_ids, nid),
              do: Map.update(acc, nid, idx, &min(&1, idx)),
              else: acc
          end)

        d_acc =
          Enum.reduce(reads ++ writes, d_acc, fn nid, acc ->
            root = resolve_alias_root(nid, local_alias_map)

            acc =
              if MapSet.member?(temp_ids, root),
                do: Map.update(acc, root, idx, &max(&1, idx)),
                else: acc

            if nid != root and MapSet.member?(temp_ids, nid),
              do: Map.update(acc, nid, idx, &max(&1, idx)),
              else: acc
          end)

        {b_acc, d_acc}
      end)

    deaths =
      Enum.reduce(output_ids, deaths, fn oid, acc ->
        root = resolve_alias_root(oid, local_alias_map)

        acc =
          if MapSet.member?(temp_ids, root),
            do: Map.put(acc, root, num_stages),
            else: acc

        if oid != root and MapSet.member?(temp_ids, oid),
          do: Map.put(acc, oid, num_stages),
          else: acc
      end)

    temp_intervals =
      Enum.map(buffers, fn buf ->
        b = Map.get(births, buf.node_id, 0)
        d = Map.get(deaths, buf.node_id, b)
        bytes = size_align(buffer_raw_bytes(buf), align)
        {{:temp, buf.node_id}, b, max(b, d), bytes}
      end)

    extra_intervals =
      stages
      |> Enum.with_index()
      |> Enum.flat_map(fn {stage, idx} -> extra_stage_fn.(stage, idx) end)

    regions =
      stages
      |> Enum.with_index()
      |> Enum.flat_map(fn
        {{:cond, st}, idx} ->
          subs =
            Enum.flat_map(st.clauses, fn c -> [c.pred_sub, c.branch_sub] end) ++ [st.else_sub]

          branch_specs =
            Enum.map(subs, fn sub ->
              build_region_spec(sub.stages, sub.local_buffers, sub.output_ids, align, child_opts)
            end)

          [{:cond_region, idx, branch_specs}]

        {{:while, st}, idx} ->
          state_ids = MapSet.new(st.state_buffers, & &1.node_id)

          state_intervals =
            Enum.map(st.state_buffers, fn sbuf ->
              bytes = size_align(buffer_raw_bytes(sbuf), align)
              {{:temp, sbuf.node_id}, 0, 0, bytes}
            end) ++ extra_while_fn.(st, idx)

          cond_bufs =
            Enum.reject(st.cond_sub.local_buffers, &MapSet.member?(state_ids, &1.node_id))

          body_bufs =
            Enum.reject(st.body_sub.local_buffers, &MapSet.member?(state_ids, &1.node_id))

          cond_spec =
            build_region_spec(
              st.cond_sub.stages,
              cond_bufs,
              st.cond_sub.output_ids,
              align,
              child_opts
            )

          body_spec =
            build_region_spec(
              st.body_sub.stages,
              body_bufs,
              st.body_sub.output_ids,
              align,
              child_opts
            )

          [{:while_region, idx, state_intervals, cond_spec, body_spec}]

        _ ->
          []
      end)

    %{
      intervals: temp_intervals ++ extra_intervals,
      regions: regions
    }
  end

  @doc false
  def stage_writes({:fused_elem, st}), do: Map.get(st, :out_nodes, [st.out_node])
  def stage_writes({:view_alias, _st}), do: []
  def stage_writes({:rms_norm, st}), do: [st.out_node]
  def stage_writes({:layer_norm, st}), do: [st.out_node]
  def stage_writes({:cross_entropy_soft, st}), do: [st.out_node]
  def stage_writes({:cross_entropy_idx, st}), do: [st.out_node]
  def stage_writes({:rope, st}), do: [st.out_node]
  def stage_writes({:qkv_post, st}), do: st.outputs
  def stage_writes({:split_elem, st}), do: Map.get(st, :out_nodes, [st.out_node])
  def stage_writes({:softmax, st}), do: [st.out_node]
  def stage_writes({:flash_attention, st}), do: [st.out_node]
  def stage_writes({:reduce, st}), do: [st.out_node]
  def stage_writes({:arg_reduce, st}), do: [st.out_node]
  def stage_writes({:custom_reduce, st}), do: [st.out_node]
  def stage_writes({:window_reduce, st}), do: [st.out_node]
  def stage_writes({:custom_window_reduce, st}), do: [st.out_node]
  def stage_writes({:window_scatter, st}), do: [st.out_node]
  def stage_writes({:sort, st}), do: [st.out_node]
  def stage_writes({:cumulative_scan, st}), do: [st.out_node]
  def stage_writes({:conv, st}), do: [st.out_node]
  def stage_writes({:triangular_solve, st}), do: [st.out_node]
  def stage_writes({:fft, st}), do: [st.out_node]
  def stage_writes({:eigh, st}), do: st.outputs
  def stage_writes({:svd, st}), do: st.outputs
  def stage_writes({:cholesky, st}), do: [st.out_node]
  def stage_writes({:lu, st}), do: st.outputs
  def stage_writes({:solve, st}), do: [st.out_node]
  def stage_writes({:determinant, st}), do: [st.out_node]
  def stage_writes({:qr, st}), do: st.outputs
  def stage_writes({:top_k, st}), do: st.outputs
  def stage_writes({:weighted_combine, st}), do: [st.out_node]
  def stage_writes({:quant_quantize, st}), do: st.outputs
  def stage_writes({:quant_dequantize, st}), do: [st.out_node]
  def stage_writes({:quant_matmul, st}), do: [st.out_node]
  def stage_writes({:gather_quant_matmul, st}), do: [st.out_node]
  def stage_writes({:dot, st}), do: [st.out_node]
  def stage_writes({:dot_fused, st}), do: [st.out_node]
  def stage_writes({:transpose, st}), do: [st.out_node]
  def stage_writes({:slice, st}), do: [st.out_node]
  def stage_writes({:put_slice, st}), do: [st.out_node]
  def stage_writes({:reverse, st}), do: [st.out_node]
  def stage_writes({:pad, st}), do: [st.out_node]
  def stage_writes({:gather, st}), do: [st.out_node]
  def stage_writes({:indexed_scatter, st}), do: [st.out_node]
  def stage_writes({:concatenate, st}), do: [st.out_node]
  def stage_writes({:cond, st}), do: st.outputs
  def stage_writes({:while, st}), do: st.outputs
  def stage_writes({:custom_kernel, st}), do: st.outputs

  @doc false
  def stage_reads({:fused_elem, st}), do: st.inputs
  def stage_reads({:view_alias, st}), do: [st.src]
  def stage_reads({:rms_norm, st}), do: [st.input | if(st.gamma, do: [st.gamma], else: [])]

  def stage_reads({:layer_norm, st}) do
    [st.input] ++
      if(st.gamma, do: [st.gamma], else: []) ++
      if(st.beta, do: [st.beta], else: [])
  end

  def stage_reads({:cross_entropy_soft, st}), do: [st.logits, st.targets]
  def stage_reads({:cross_entropy_idx, st}), do: [st.logits, st.indices]

  def stage_reads({:rope, st}) do
    [st.input, st.cos, st.sin] ++
      if(Map.get(st, :norm_gamma), do: [st.norm_gamma], else: []) ++
      if(Map.get(st, :scatter_target), do: [st.scatter_target], else: []) ++
      Map.get(st, :scatter_dyn_start_ids, [])
  end

  def stage_reads({:qkv_post, st}) do
    [st.q_input, st.k_input, st.v_input, st.cos, st.sin, st.k_target, st.v_target] ++
      if(st.q_norm_gamma, do: [st.q_norm_gamma], else: []) ++
      if(st.k_norm_gamma, do: [st.k_norm_gamma], else: []) ++
      st.scatter_dyn_start_ids
  end

  def stage_reads({:split_elem, st}), do: [st.src | st.extra_inputs]
  def stage_reads({:softmax, st}), do: [st.input | if(st.mask, do: [st.mask], else: [])]

  def stage_reads({:flash_attention, st}),
    do: if(Map.get(st, :mask), do: [st.q, st.k, st.v, st.mask], else: [st.q, st.k, st.v])

  def stage_reads({:reduce, st}), do: [st.input]
  def stage_reads({:arg_reduce, st}), do: [st.input]
  def stage_reads({:custom_reduce, st}), do: [st.input, st.acc]
  def stage_reads({:window_reduce, st}), do: [st.input]
  def stage_reads({:custom_window_reduce, st}), do: [st.input, st.acc]
  def stage_reads({:window_scatter, st}), do: [st.input, st.source, st.init_value]
  def stage_reads({:sort, st}), do: [st.input]
  def stage_reads({:cumulative_scan, st}), do: [st.input]
  def stage_reads({:conv, st}), do: [st.input, st.kernel]
  def stage_reads({:triangular_solve, st}), do: [st.a, st.b]
  def stage_reads({:fft, st}), do: [st.input]
  def stage_reads({:eigh, st}), do: [st.input]
  def stage_reads({:svd, st}), do: [st.input]
  def stage_reads({:cholesky, st}), do: [st.input]
  def stage_reads({:lu, st}), do: [st.input]
  def stage_reads({:solve, st}), do: [st.a, st.b]
  def stage_reads({:determinant, st}), do: [st.input]
  def stage_reads({:qr, st}), do: [st.input]
  def stage_reads({:top_k, st}), do: [st.input]

  def stage_reads({:weighted_combine, st}) do
    [st.x, st.weights] ++ if(st.residual, do: [st.residual], else: [])
  end

  def stage_reads({:quant_quantize, st}), do: [st.input]

  def stage_reads({:quant_dequantize, st}),
    do: if(st.biases, do: [st.packed, st.scales, st.biases], else: [st.packed, st.scales])

  def stage_reads({:quant_matmul, st}) do
    [st.x, st.packed, st.scales] ++
      if(st.biases, do: [st.biases], else: []) ++
      if(Map.get(st, :residual), do: [st.residual], else: [])
  end

  def stage_reads({:gather_quant_matmul, st}) do
    [st.x, st.packed, st.scales, st.rhs_indices] ++
      if(st.biases, do: [st.biases], else: []) ++
      if(st.lhs_indices, do: [st.lhs_indices], else: [])
  end

  def stage_reads({:dot, st}), do: [st.lhs, st.rhs]

  def stage_reads({:dot_fused, st}) do
    extra = Enum.reject(st.epilogue.inputs, &(&1 == st.dot.out_node))
    [st.dot.lhs, st.dot.rhs | extra]
  end

  def stage_reads({:transpose, st}), do: [st.input]
  def stage_reads({:slice, st}), do: [st.input | st.dyn_start_ids]
  def stage_reads({:put_slice, st}), do: [st.target, st.slice | st.dyn_start_ids]
  def stage_reads({:reverse, st}), do: [st.input]
  def stage_reads({:pad, st}), do: [st.input, st.pad_value]
  def stage_reads({:gather, st}), do: [st.input, st.indices]
  def stage_reads({:indexed_scatter, st}), do: [st.target, st.indices, st.updates]
  def stage_reads({:concatenate, st}), do: Enum.map(st.inputs, & &1.id)

  def stage_reads({:cond, st}), do: collect_stage_reads({:cond, st}, &stage_reads/1)
  def stage_reads({:while, st}), do: collect_stage_reads({:while, st}, &stage_reads/1)

  def stage_reads({:custom_kernel, st}),
    do: st.inputs ++ Map.get(st, :scalar_inputs, [])

  defp collect_stage_reads({:cond, st}, reads_fn) do
    subs = Enum.flat_map(st.clauses, fn c -> [c.pred_sub, c.branch_sub] end) ++ [st.else_sub]

    sub_reads =
      Enum.flat_map(subs, fn sub ->
        sub.output_ids ++ Enum.flat_map(sub.stages, &collect_stage_reads(&1, reads_fn))
      end)

    Enum.uniq(st.inputs ++ Map.get(st, :lazy_reads, []) ++ sub_reads)
  end

  defp collect_stage_reads({:while, st}, reads_fn) do
    sub_reads =
      st.cond_sub.output_ids ++
        st.body_sub.output_ids ++
        Enum.flat_map(
          st.cond_sub.stages ++ st.body_sub.stages,
          &collect_stage_reads(&1, reads_fn)
        )

    Enum.uniq(st.inputs ++ st.init_ids ++ sub_reads)
  end

  defp collect_stage_reads(stage, reads_fn), do: reads_fn.(stage)
end
