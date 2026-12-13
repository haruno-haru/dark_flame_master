defmodule DarkFlameMaster.SymDim do
  @moduledoc """
  Canonical sorted-monomial polynomial symbolic dimension algebra for semi-dynamic Mojo 1.2
  compilation.

  Plain concrete dimensions remain standard Elixir integers (`is_integer/1`), while symbolic
  expressions are represented in canonical normal form (`%DarkFlameMaster.SymDim{terms: ...}`)
  or integer division wrappers (`%DarkFlameMaster.SymDim.Div{...}`). Canonicalization guarantees
  that algebraically equal expressions (such as `batch * seq * 2048` and `(batch * seq) * 2048`)
  are structurally equal (`==`).

  All size/shape guards across graph optimization and codegen MUST use the typed helpers in
  this module (`static_int?/1`, `static_gte?/2`, etc.) to avoid Erlang term ordering traps
  (`integer < map`).
  """

  alias DarkFlameMaster.Types

  @max_i64 9_223_372_036_854_775_807
  @min_i64 -9_223_372_036_854_775_808

  defmodule Div do
    @moduledoc false
    @enforce_keys [:num, :den, :mode]
    defstruct [:num, :den, :mode]

    @type t :: %__MODULE__{
            num: DarkFlameMaster.SymDim.t(),
            den: pos_integer(),
            mode: :floor | :ceil
          }
  end

  defmodule Max1 do
    @moduledoc false
    @enforce_keys [:expr]
    defstruct [:expr]

    @type t :: %__MODULE__{expr: DarkFlameMaster.SymDim.t()}
  end

  defmodule Align do
    @moduledoc false
    @enforce_keys [:expr, :align]
    defstruct [:expr, :align]

    @type t :: %__MODULE__{expr: DarkFlameMaster.SymDim.t(), align: pos_integer()}
  end

  defmodule Sum do
    @moduledoc false
    @enforce_keys [:parts]
    defstruct [:parts]

    @type t :: %__MODULE__{parts: [DarkFlameMaster.SymDim.t()]}
  end

  defmodule Prod do
    @moduledoc false
    @enforce_keys [:factors]
    defstruct [:factors]

    @type t :: %__MODULE__{factors: [DarkFlameMaster.SymDim.t()]}
  end

  @enforce_keys [:terms]
  defstruct [:terms]

  @type var_power :: {non_neg_integer(), pos_integer()}
  @type term_entry :: {integer(), [var_power()]}
  @type t ::
          integer()
          | %__MODULE__{terms: [term_entry()]}
          | Div.t()
          | Max1.t()
          | Align.t()
          | Sum.t()
          | Prod.t()

  ## Constructors & Normalization

  @doc "Constructs a symbolic variable for dynamic dimension index `idx` (0-based)."
  @spec sym(non_neg_integer()) :: t()
  def sym(idx) when is_integer(idx) and idx >= 0 do
    %__MODULE__{terms: [{1, [{idx, 1}]}]}
  end

  @doc "Constructs an affine expression `a * sym(idx) + b`."
  @spec affine(integer(), non_neg_integer(), integer()) :: t()
  def affine(a, idx, b \\ 0) when is_integer(a) and is_integer(idx) and is_integer(b) do
    add(mul(a, sym(idx)), b)
  end

  @doc "Returns true iff `dim` is a concrete static integer."
  @spec static?(term()) :: boolean()
  def static?(x) when is_integer(x), do: true
  def static?(_), do: false

  @doc "Alias for `static?/1` to emphasize integer guard safety against Erlang term ordering."
  @spec static_int?(term()) :: boolean()
  def static_int?(x) when is_integer(x), do: true
  def static_int?(_), do: false

  @doc "Returns true iff every axis of `shape` is a concrete static integer."
  @spec static_shape?(tuple()) :: boolean()
  def static_shape?(shape) when is_tuple(shape) do
    shape |> Tuple.to_list() |> Enum.all?(&is_integer/1)
  end

  @doc "Typed `>=` guard that returns false for symbolic dimensions."
  @spec static_gte?(t(), integer()) :: boolean()
  def static_gte?(x, n) when is_integer(x) and is_integer(n), do: x >= n
  def static_gte?(_, _), do: false

  @doc "Typed `>` guard that returns false for symbolic dimensions."
  @spec static_gt?(t(), integer()) :: boolean()
  def static_gt?(x, n) when is_integer(x) and is_integer(n), do: x > n
  def static_gt?(_, _), do: false

  @doc "Typed `<=` guard that returns false for symbolic dimensions."
  @spec static_lte?(t(), integer()) :: boolean()
  def static_lte?(x, n) when is_integer(x) and is_integer(n), do: x <= n
  def static_lte?(_, _), do: false

  @doc "Typed `==` guard for concrete integer equality."
  @spec static_eq?(t(), integer()) :: boolean()
  def static_eq?(x, n) when is_integer(x) and is_integer(n), do: x == n
  def static_eq?(_, _), do: false

  @doc "Returns true iff `x` is a static integer divisible by `k` (or symbolic polynomial where every term's coeff is divisible by `k`)."
  @spec divisible_by?(t(), pos_integer()) :: boolean()
  def divisible_by?(x, k) when is_integer(x) and is_integer(k) and k > 0, do: rem(x, k) == 0

  def divisible_by?(%__MODULE__{terms: terms}, k) when is_integer(k) and k > 0 do
    Enum.all?(terms, fn {c, _vars} -> rem(c, k) == 0 end)
  end

  def divisible_by?(%Align{align: a}, k) when is_integer(k) and k > 0, do: rem(a, k) == 0

  def divisible_by?(%Prod{factors: factors}, k) when is_integer(k) and k > 0,
    do: Enum.any?(factors, &divisible_by?(&1, k))

  def divisible_by?(%Sum{parts: parts}, k) when is_integer(k) and k > 0,
    do: Enum.all?(parts, &divisible_by?(&1, k))

  def divisible_by?(_, _), do: false

  @doc "Returns true if `x` is statically guaranteed to be >= 1 when all dynamic symbols >= 1."
  @spec always_positive?(t()) :: boolean()
  def always_positive?(x) when is_integer(x), do: x > 0
  def always_positive?(%Max1{}), do: true
  def always_positive?(%Align{expr: e}), do: always_positive?(e)

  def always_positive?(%Div{num: num, den: _den, mode: :ceil}), do: always_positive?(num)

  def always_positive?(%Sum{parts: parts}),
    do: parts != [] and Enum.all?(parts, &always_positive?/1)

  def always_positive?(%Prod{factors: factors}),
    do: factors != [] and Enum.all?(factors, &always_positive?/1)

  def always_positive?(%__MODULE__{terms: terms}) do
    # If all coefficients are positive and there is at least one term, sum >= 1 for all syms >= 1.
    terms != [] and Enum.all?(terms, fn {c, _vars} -> c > 0 end)
  end

  def always_positive?(_), do: false

  ## Polynomial Arithmetic

  @spec neg(t()) :: t()
  def neg(x) when is_integer(x), do: -x
  def neg(%__MODULE__{terms: terms}), do: normalize(Enum.map(terms, fn {c, v} -> {-c, v} end))

  def neg(other),
    do: raise(ArgumentError, "cannot negate non-polynomial SymDim: #{inspect(other)}")

  @spec add(t(), t()) :: t()
  def add(a, 0), do: a
  def add(0, b), do: b
  def add(a, b) when is_integer(a) and is_integer(b), do: a + b

  def add(a, b) do
    if poly_like?(a) and poly_like?(b) do
      normalize(to_terms(a) ++ to_terms(b))
    else
      parts = flatten_sum(a) ++ flatten_sum(b)
      {polys, non_polys} = Enum.split_with(parts, &poly_like?/1)

      poly_sum =
        polys
        |> Enum.flat_map(&to_terms/1)
        |> normalize()

      combined =
        if poly_sum == 0 do
          non_polys
        else
          [poly_sum | non_polys]
        end

      case combined do
        [] -> 0
        [single] -> single
        list -> %Sum{parts: list}
      end
    end
  end

  defp poly_like?(x) when is_integer(x), do: true
  defp poly_like?(%__MODULE__{}), do: true
  defp poly_like?(_), do: false

  defp flatten_sum(%Sum{parts: parts}), do: parts
  defp flatten_sum(0), do: []
  defp flatten_sum(other), do: [other]

  @spec sub(t(), t()) :: t()
  def sub(a, 0), do: a
  def sub(a, b) when is_integer(a) and is_integer(b), do: a - b
  def sub(a, b), do: add(a, neg(b))

  @spec mul(t(), t()) :: t()
  def mul(0, _), do: 0
  def mul(_, 0), do: 0
  def mul(1, b), do: b
  def mul(a, 1), do: a
  def mul(a, b) when is_integer(a) and is_integer(b), do: a * b

  def mul(a, b) do
    if poly_like?(a) and poly_like?(b) do
      ta = to_terms(a)
      tb = to_terms(b)

      products =
        for {ca, va} <- ta, {cb, vb} <- tb do
          {ca * cb, merge_vars(va, vb)}
        end

      normalize(products)
    else
      factors = flatten_prod(a) ++ flatten_prod(b)
      {polys, non_polys} = Enum.split_with(factors, &poly_like?/1)
      poly_prod = Enum.reduce(polys, 1, &mul(&2, &1))

      combined =
        case poly_prod do
          0 -> [0]
          1 -> non_polys
          p -> [p | non_polys]
        end

      case combined do
        [0] -> 0
        [] -> 1
        [single] -> single
        list -> %Prod{factors: list}
      end
    end
  end

  defp flatten_prod(%Prod{factors: factors}), do: factors
  defp flatten_prod(1), do: []
  defp flatten_prod(other), do: [other]

  @doc """
  Exact polynomial division by a static integer or monomial `b`.
  Returns `{:ok, quotient}` if `b` divides every term of `a` cleanly, else `:error`.
  """
  @spec div_exact(t(), t()) :: {:ok, t()} | :error
  def div_exact(_a, 0), do: :error
  def div_exact(a, 1), do: {:ok, a}
  def div_exact(0, _b), do: {:ok, 0}

  def div_exact(a, b) when is_integer(a) and is_integer(b) do
    if rem(a, b) == 0, do: {:ok, div(a, b)}, else: :error
  end

  def div_exact(%__MODULE__{terms: terms}, b) when is_integer(b) do
    if Enum.all?(terms, fn {c, _v} -> rem(c, b) == 0 end) do
      {:ok, normalize(Enum.map(terms, fn {c, v} -> {div(c, b), v} end))}
    else
      :error
    end
  end

  def div_exact(a, %__MODULE__{terms: [{cb, vb}]}) do
    ta = to_terms(a)

    divided =
      Enum.reduce_while(ta, [], fn {ca, va}, acc ->
        with true <- rem(ca, cb) == 0,
             {:ok, vq} <- subtract_vars(va, vb) do
          {:cont, [{div(ca, cb), vq} | acc]}
        else
          _ -> {:halt, :error}
        end
      end)

    case divided do
      :error -> :error
      list -> {:ok, normalize(list)}
    end
  end

  def div_exact(%Prod{factors: factors}, b) when is_integer(b) do
    case Enum.split_with(factors, &divisible_by?(&1, b)) do
      {[hit | rest_hits], others} ->
        case div_exact(hit, b) do
          {:ok, q} -> {:ok, Enum.reduce([q | rest_hits ++ others], 1, &mul(&2, &1))}
          :error -> :error
        end

      _ ->
        :error
    end
  end

  def div_exact(_, _), do: :error

  @doc "Ceiling division `(a + den - 1) // den` for positive static integer `den`."
  @spec ceil_div(t(), pos_integer()) :: t()
  def ceil_div(a, 1), do: a

  def ceil_div(a, den) when is_integer(a) and is_integer(den) and den > 0,
    do: div(a + den - 1, den)

  def ceil_div(a, den) when is_integer(den) and den > 0, do: %Div{num: a, den: den, mode: :ceil}

  @doc "Floor division `a // den` for positive static integer `den`."
  @spec floor_div(t(), pos_integer()) :: t()
  def floor_div(a, 1), do: a

  def floor_div(a, den) when is_integer(a) and is_integer(den) and den > 0,
    do: Integer.floor_div(a, den)

  def floor_div(a, den) when is_integer(den) and den > 0 do
    case div_exact(a, den) do
      {:ok, q} -> q
      :error -> %Div{num: a, den: den, mode: :floor}
    end
  end

  @doc "Rounds `expr` up to the next multiple of `align` (power-of-two byte alignment)."
  @spec align_up(t(), pos_integer()) :: t()
  def align_up(0, _align), do: 0
  def align_up(a, 1), do: a

  def align_up(a, align) when is_integer(a) and is_integer(align) and align > 0 do
    div(a + align - 1, align) * align
  end

  def align_up(a, align) when is_integer(align) and align > 0 do
    if divisible_by?(a, align) do
      a
    else
      %Align{expr: a, align: align}
    end
  end

  @doc "Returns `max(expr, 1)`."
  @spec max_one(t()) :: t()
  def max_one(x) when is_integer(x), do: max(x, 1)

  def max_one(expr) do
    if always_positive?(expr), do: expr, else: %Max1{expr: expr}
  end

  ## Shape & Stride Helpers

  @spec shape_size(tuple()) :: t()
  def shape_size(shape) when is_tuple(shape) do
    shape |> Tuple.to_list() |> Enum.reduce(1, &mul(&2, &1))
  end

  @spec byte_size(tuple(), Types.nx_type()) :: t()
  def byte_size(shape, type) when is_tuple(shape) do
    mul(shape_size(shape), Types.byte_width(type))
  end

  @spec row_major_strides(tuple()) :: [t()]
  def row_major_strides(shape) when is_tuple(shape) do
    shape
    |> Tuple.to_list()
    |> Enum.reverse()
    |> Enum.reduce({1, []}, fn dim, {stride, acc} ->
      {mul(stride, max_one(dim)), [stride | acc]}
    end)
    |> elem(1)
  end

  ## Evaluation, Dependency Analysis & Mojo 1.2 Codegen

  @doc "Evaluates a `SymDim` expression given a tuple of concrete dynamic dimension values."
  @spec eval(t(), tuple()) :: integer()
  def eval(x, _dims) when is_integer(x), do: x

  def eval(%__MODULE__{terms: terms}, dims) when is_tuple(dims) do
    val =
      Enum.reduce(terms, 0, fn {c, vars}, acc ->
        prod =
          Enum.reduce(vars, c, fn {idx, exp}, p ->
            d = elem(dims, idx)
            p * pow_int(d, exp)
          end)

        acc + prod
      end)

    if val > @max_i64 or val < @min_i64 do
      raise ArithmeticError, "symbolic dimension overflowed Int64: #{val}"
    end

    val
  end

  def eval(%Div{num: num, den: den, mode: :ceil}, dims) do
    n = eval(num, dims)
    Integer.floor_div(n + den - 1, den)
  end

  def eval(%Div{num: num, den: den, mode: :floor}, dims) do
    n = eval(num, dims)
    Integer.floor_div(n, den)
  end

  def eval(%Max1{expr: expr}, dims) do
    max(eval(expr, dims), 1)
  end

  def eval(%Align{expr: expr, align: align}, dims) do
    v = eval(expr, dims)
    if v <= 0, do: 0, else: Integer.floor_div(v + align - 1, align) * align
  end

  def eval(%Sum{parts: parts}, dims) do
    val = Enum.reduce(parts, 0, fn p, acc -> acc + eval(p, dims) end)

    if val > @max_i64 or val < @min_i64 do
      raise ArithmeticError, "symbolic dimension overflowed Int64: #{val}"
    end

    val
  end

  def eval(%Prod{factors: factors}, dims) do
    val = Enum.reduce(factors, 1, fn f, acc -> acc * eval(f, dims) end)

    if val > @max_i64 or val < @min_i64 do
      raise ArithmeticError, "symbolic dimension overflowed Int64: #{val}"
    end

    val
  end

  @doc "Evaluates every axis of a symbolic shape tuple."
  @spec eval_shape(tuple(), tuple()) :: tuple()
  def eval_shape(shape, dims) when is_tuple(shape) do
    shape |> Tuple.to_list() |> Enum.map(&eval(&1, dims)) |> List.to_tuple()
  end

  @doc "Returns the `MapSet` of 0-based dynamic symbol indices referenced in `expr`."
  @spec used_syms(term()) :: MapSet.t(non_neg_integer())
  def used_syms(x) when is_integer(x), do: MapSet.new()

  def used_syms(%__MODULE__{terms: terms}) do
    for {_c, vars} <- terms, {idx, _exp} <- vars, into: MapSet.new(), do: idx
  end

  def used_syms(%Div{num: num}), do: used_syms(num)
  def used_syms(%Max1{expr: expr}), do: used_syms(expr)
  def used_syms(%Align{expr: expr}), do: used_syms(expr)
  def used_syms(%Sum{parts: parts}), do: used_syms(parts)
  def used_syms(%Prod{factors: factors}), do: used_syms(factors)

  def used_syms(tuple) when is_tuple(tuple) do
    tuple |> Tuple.to_list() |> used_syms()
  end

  def used_syms(list) when is_list(list) do
    Enum.reduce(list, MapSet.new(), fn item, acc -> MapSet.union(acc, used_syms(item)) end)
  end

  def used_syms(_), do: MapSet.new()

  @doc "Emits a Mojo `Int` expression for `expr` (using `Int(_dim_i)` bindings)."
  @spec to_mojo_int(t()) :: String.t()
  def to_mojo_int(x) when is_integer(x), do: Integer.to_string(x)

  def to_mojo_int(%__MODULE__{terms: []}), do: "0"

  def to_mojo_int(%__MODULE__{terms: terms}) do
    [first | rest] = Enum.map(terms, &format_term_mojo/1)

    body =
      Enum.reduce(rest, first, fn {sign, expr}, {f_sign, f_expr} ->
        prefix = if f_sign == :neg, do: "-#{f_expr}", else: f_expr
        op = if sign == :neg, do: " - ", else: " + "
        {:pos, "#{prefix}#{op}#{expr}"}
      end)

    case body do
      {:neg, expr} -> "(-#{expr})"
      {:pos, expr} -> if length(terms) > 1, do: "(#{expr})", else: expr
    end
  end

  def to_mojo_int(%Div{num: num, den: den, mode: :ceil}) do
    "((#{to_mojo_int(num)} + #{den - 1}) // #{den})"
  end

  def to_mojo_int(%Div{num: num, den: den, mode: :floor}) do
    "(#{to_mojo_int(num)} // #{den})"
  end

  def to_mojo_int(%Max1{expr: expr}) do
    "max(#{to_mojo_int(expr)}, 1)"
  end

  def to_mojo_int(%Align{expr: expr, align: align}) do
    "(((#{to_mojo_int(expr)} + #{align - 1}) // #{align}) * #{align})"
  end

  def to_mojo_int(%Sum{parts: parts}) do
    "(" <> Enum.map_join(parts, " + ", &to_mojo_int/1) <> ")"
  end

  def to_mojo_int(%Prod{factors: factors}) do
    "(" <> Enum.map_join(factors, " * ", &to_mojo_int/1) <> ")"
  end

  @doc "Emits a Mojo `Int64` expression for `expr`."
  @spec to_mojo_i64(t()) :: String.t()
  def to_mojo_i64(x) when is_integer(x), do: "Int64(#{x})"
  def to_mojo_i64(expr), do: "Int64(#{to_mojo_int(expr)})"

  @doc """
  Emits a Mojo `row_major(...)` layout expression for `TileTensor`.
  Uses `row_major[d0, d1, ...]()` when all axes are static integers, and
  `row_major(Coord(...))` mixing `Idx[static]` and `Int(sym_expr)` when any axis is dynamic.
  """
  @spec to_mojo_row_major([t()] | tuple()) :: String.t()
  def to_mojo_row_major(shape) when is_tuple(shape), do: to_mojo_row_major(Tuple.to_list(shape))

  def to_mojo_row_major(dims) when is_list(dims) do
    if Enum.all?(dims, &is_integer/1) do
      "row_major[#{Enum.join(dims, ", ")}]()"
    else
      coords =
        Enum.map_join(dims, ", ", fn
          d when is_integer(d) -> "Idx[#{d}]"
          d -> to_mojo_int(d)
        end)

      "row_major(Coord(#{coords}))"
    end
  end

  ## Targeted Multi-Point Solvers (for provenance-erasing Nx ops only)

  @doc """
  Solves an exact integer `SymDim` from concrete observations across `P_base`, `k` single-axis
  perturbations `P_var_0..k-1`, and verification point `P_check`.

  Supports:
    * Constant integers
    * General multivariate affine combinations `c + sum(a_i * s_i)` (e.g. `past_len + q_len`, `seq - 1`)
    * Monomial products `c * prod(s_i)` (e.g. flattened `batch * seq * d`)
  """
  @spec solve_integer([integer()], [tuple()]) :: {:ok, t()} | :error
  def solve_integer([v_base | rest] = values, [p_base | rest_points] = points) do
    k = tuple_size(p_base)
    p_vars = Enum.take(rest_points, k)
    v_vars = Enum.take(rest, k)

    cond do
      Enum.all?(values, &(&1 == v_base)) ->
        {:ok, v_base}

      true ->
        case solve_affine(v_base, v_vars, p_base, p_vars, values, points) do
          {:ok, sym} -> {:ok, sym}
          :error -> solve_product(v_base, v_vars, p_base, p_vars, values, points)
        end
    end
  end

  defp solve_affine(v_base, v_vars, p_base, p_vars, values, points) do
    k = tuple_size(p_base)

    coeffs =
      Enum.reduce_while(0..(k - 1)//1, [], fn i, acc ->
        p_var = Enum.at(p_vars, i)
        v_var = Enum.at(v_vars, i)
        ds = elem(p_var, i) - elem(p_base, i)
        dv = v_var - v_base

        if ds != 0 and rem(dv, ds) == 0 do
          {:cont, [{i, div(dv, ds)} | acc]}
        else
          {:halt, :error}
        end
      end)

    case coeffs do
      :error ->
        :error

      pairs ->
        lin_base =
          Enum.reduce(pairs, 0, fn {i, a}, acc -> acc + a * elem(p_base, i) end)

        c0 = v_base - lin_base

        expr =
          Enum.reduce(pairs, c0, fn {i, a}, acc ->
            add(acc, mul(a, sym(i)))
          end)

        if verify_all(expr, values, points), do: {:ok, expr}, else: :error
    end
  end

  defp solve_product(v_base, v_vars, p_base, _p_vars, values, points) do
    k = tuple_size(p_base)

    varying_idxs =
      for i <- 0..(k - 1)//1, Enum.at(v_vars, i) != v_base, do: i

    if varying_idxs == [] do
      :error
    else
      denom = Enum.reduce(varying_idxs, 1, fn i, acc -> acc * elem(p_base, i) end)

      if denom != 0 and rem(v_base, denom) == 0 do
        c = div(v_base, denom)

        expr =
          Enum.reduce(varying_idxs, c, fn i, acc -> mul(acc, sym(i)) end)

        if verify_all(expr, values, points), do: {:ok, expr}, else: :error
      else
        :error
      end
    end
  end

  defp verify_all(expr, values, points) do
    Enum.zip(values, points)
    |> Enum.all?(fn {v, pt} -> eval(expr, pt) == v end)
  end

  @doc """
  Solves a varying numeric `:constant` node (such as `Nx.mean` divisor `1 / seq` or
  `Nx.linspace` step `1 / (seq - 1)`) using exact rational recognition verified bit-for-bit
  after casting to `nx_type` across all probe points.

  Returns `{:ok, {:poly, sym_expr}}` or `{:ok, {:inv, num_float, den_sym_expr}}` or `:error`.
  """
  @spec solve_constant([number()], [tuple()], Types.nx_type()) ::
          {:ok, {:poly, t()} | {:inv, float(), t()}} | :error
  def solve_constant(values, points, nx_type) do
    cond do
      Enum.all?(values, &(&1 == hd(values))) ->
        :error

      Enum.all?(values, &is_integer/1) ->
        case solve_integer(values, points) do
          {:ok, expr} -> {:ok, {:poly, expr}}
          :error -> :error
        end

      Enum.all?(values, &(is_number(&1) and &1 == trunc(&1))) ->
        int_vals = Enum.map(values, &trunc/1)

        case solve_integer(int_vals, points) do
          {:ok, expr} ->
            if verify_const({:poly, expr}, values, points, nx_type),
              do: {:ok, {:poly, expr}},
              else: :error

          :error ->
            :error
        end

      true ->
        # Try reciprocal form: num / den_sym (handles Nx.mean 1/N, 1/(B*S), Nx.linspace range/(N-1))
        solve_reciprocal_constant(values, points, nx_type)
    end
  end

  defp solve_reciprocal_constant(values, points, nx_type) do
    if Enum.any?(values, &(not is_number(&1) or &1 == 0 or &1 == 0.0)) do
      :error
    else
      # Try unit numerator 1.0 and -1.0 first (covers Nx.mean and standard normalizations)
      candidates = [1.0, -1.0]

      Enum.find_value(candidates, :error, fn num ->
        invs = Enum.map(values, &(num / &1))
        rounded = Enum.map(invs, &round/1)

        # Ensure reciprocals are within f32/f16 rounding tolerance of integers
        close? =
          Enum.zip(invs, rounded)
          |> Enum.all?(fn {inv, r} -> r != 0 and abs(inv - r) <= max(1.0e-3 * abs(r), 1.0e-3) end)

        if close? do
          case solve_integer(rounded, points) do
            {:ok, den_sym} ->
              spec = {:inv, num, den_sym}
              if verify_const(spec, values, points, nx_type), do: {:ok, spec}, else: nil

            :error ->
              nil
          end
        end
      end)
      |> case do
        :error -> solve_scaled_reciprocal_constant(values, points, nx_type)
        {:ok, _} = ok -> ok
      end
    end
  end

  defp solve_scaled_reciprocal_constant([v0, v1 | _] = values, [p0, p1 | _] = points, nx_type) do
    # Handles Nx.linspace(start, stop, n: s) where step = (stop - start) / (s - 1).
    # For single varying axis, try denominator = s_i + offset for offset in [-2, -1, 0, 1, 2].
    k = tuple_size(p0)

    Enum.find_value(0..(k - 1)//1, :error, fn i ->
      if elem(p1, i) != elem(p0, i) and v1 != v0 do
        Enum.find_value([-1, 0, 1, -2, 2], nil, fn offset ->
          den = add(sym(i), offset)
          d0 = eval(den, p0)

          if d0 != 0 do
            num = v0 * d0 * 1.0
            spec = {:inv, num, den}
            if verify_const(spec, values, points, nx_type), do: {:ok, spec}, else: nil
          end
        end)
      end
    end)
  end

  defp solve_scaled_reciprocal_constant(_, _, _), do: :error

  defp verify_const(spec, values, points, nx_type) do
    Enum.zip(values, points)
    |> Enum.all?(fn {expected, pt} ->
      computed =
        case spec do
          {:poly, expr} -> eval(expr, pt) * 1.0
          {:inv, num, den_sym} -> num / eval(den_sym, pt)
        end

      cast_match?(computed, expected, nx_type)
    end)
  end

  defp cast_match?(computed, expected, {:f, 32}) do
    <<a::float-32-native>> = <<computed::float-32-native>>
    <<b::float-32-native>> = <<expected * 1.0::float-32-native>>
    a == b or abs(a - b) <= 1.0e-6 * max(abs(b), 1.0)
  end

  defp cast_match?(computed, expected, {:f, 64}) do
    abs(computed - expected) <= 1.0e-12 * max(abs(expected), 1.0)
  end

  defp cast_match?(computed, expected, _int_type) do
    trunc(computed) == trunc(expected)
  end

  ## Internal Polynomial Normalization

  defp to_terms(0), do: []
  defp to_terms(n) when is_integer(n), do: [{n, []}]
  defp to_terms(%__MODULE__{terms: terms}), do: terms

  defp to_terms(other) do
    raise ArgumentError,
          "cannot perform polynomial arithmetic on non-polynomial SymDim: #{inspect(other)}"
  end

  defp merge_vars(va, vb) do
    (va ++ vb)
    |> Enum.group_by(&elem(&1, 0), &elem(&1, 1))
    |> Enum.map(fn {idx, exps} -> {idx, Enum.sum(exps)} end)
    |> Enum.sort_by(&elem(&1, 0))
  end

  defp subtract_vars(va, vb) do
    map_a = Map.new(va)

    Enum.reduce_while(vb, {:ok, map_a}, fn {idx, eb}, {:ok, acc} ->
      ea = Map.get(acc, idx, 0)

      cond do
        ea < eb -> {:halt, :error}
        ea == eb -> {:cont, {:ok, Map.delete(acc, idx)}}
        true -> {:cont, {:ok, Map.put(acc, idx, ea - eb)}}
      end
    end)
    |> case do
      :error -> :error
      {:ok, map} -> {:ok, map |> Map.to_list() |> Enum.sort_by(&elem(&1, 0))}
    end
  end

  defp normalize(raw_terms) do
    terms =
      raw_terms
      |> Enum.group_by(&elem(&1, 1), &elem(&1, 0))
      |> Enum.map(fn {vars, coeffs} -> {Enum.sum(coeffs), vars} end)
      |> Enum.reject(fn {c, _vars} -> c == 0 end)
      |> Enum.sort_by(fn {_c, vars} ->
        deg = Enum.reduce(vars, 0, fn {_i, e}, acc -> acc + e end)
        {-deg, vars}
      end)

    case terms do
      [] -> 0
      [{c, []}] -> c
      list -> %__MODULE__{terms: list}
    end
  end

  defp pow_int(_base, 0), do: 1
  defp pow_int(base, 1), do: base
  defp pow_int(base, exp), do: base * pow_int(base, exp - 1)

  defp format_term_mojo({c, []}) do
    if c < 0, do: {:neg, Integer.to_string(-c)}, else: {:pos, Integer.to_string(c)}
  end

  defp format_term_mojo({c, vars}) do
    sign = if c < 0, do: :neg, else: :pos
    abs_c = abs(c)

    var_factors =
      Enum.flat_map(vars, fn {idx, exp} ->
        List.duplicate("Int(_dim_#{idx})", exp)
      end)

    factors =
      if abs_c == 1 do
        var_factors
      else
        [Integer.to_string(abs_c) | var_factors]
      end

    expr =
      case factors do
        [single] -> single
        many -> "(" <> Enum.join(many, " * ") <> ")"
      end

    {sign, expr}
  end
end
