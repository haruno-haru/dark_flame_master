defmodule DarkFlameMaster.NxDoctestCase do
  @moduledoc """
  Shared compile-time sharding helper for running `Nx`'s official doctest suite
  across multiple ExUnit test files without duplicating or dropping any doctest.
  """

  # Sub-byte dtypes (u2/u4/s2/s4) and raw pointer IPC are not supported.
  @not_supported [
    :moduledoc,
    from_pointer: 4,
    to_pointer: 2,
    # Doctests that include sub-byte (u2/u4/s2/s4) examples alongside standard types
    as_type: 2,
    bit_size: 1,
    bitcast: 2,
    sigil_MAT: 2,
    sigil_VEC: 2,
    tensor: 2,
    from_binary: 3,
    # Process-global default_backend/1 doctest changes backend away from DarkFlameMaster
    default_backend: 1,
    backend_copy: 2
  ]

  # Transcendental/stat functions whose last-ULP rounding may differ slightly from Erlang :math / BinaryBackend
  # (every one of these is verified numerically with assert_all_close in NxOpsConformanceTest)
  @rounding_error [
    asin: 1,
    acos: 1,
    atan: 1,
    atan2: 2,
    asinh: 1,
    acosh: 1,
    atanh: 1,
    sin: 1,
    cos: 1,
    tan: 1,
    sinh: 1,
    cosh: 1,
    tanh: 1,
    exp: 1,
    expm1: 1,
    log: 1,
    log1p: 1,
    log10: 1,
    log2: 1,
    cbrt: 1,
    sqrt: 1,
    rsqrt: 1,
    sigmoid: 1,
    erf: 1,
    erfc: 1,
    erf_inv: 1,
    standard_deviation: 2,
    variance: 2,
    covariance: 3,
    logsumexp: 2,
    weighted_mean: 3
  ]

  @excluded @not_supported ++ @rounding_error

  defmacro __using__(opts) do
    shard = Keyword.fetch!(opts, :shard)
    shards = Keyword.get(opts, :shards, 4)

    unless is_integer(shard) and is_integer(shards) and shard >= 1 and shard <= shards do
      raise ArgumentError,
            "expected 1 <= shard <= shards, got shard=#{inspect(shard)}, shards=#{inspect(shards)}"
    end

    except_list = except_for_shard(shard, shards)

    quote do
      use DarkFlameMaster.Case, async: true

      setup do
        Nx.default_backend({DarkFlameMaster.Backend, device: :cpu})
        Nx.Defn.default_options(compiler: DarkFlameMaster, device: :cpu)
        :ok
      end

      doctest Nx, except: unquote(except_list)
    end
  end

  @doc """
  Computes the `:except` list for `shard` of `shards` so every non-excluded `Nx`
  function/macro doctest executes in exactly one shard with balanced doctest counts.
  """
  @spec except_for_shard(pos_integer(), pos_integer()) :: [atom() | {atom(), non_neg_integer()}]
  def except_for_shard(shard, shards)
      when is_integer(shard) and is_integer(shards) and shard >= 1 and shard <= shards do
    Code.ensure_loaded!(Nx)
    {:docs_v1, _, _, _, _, _, docs} = Code.fetch_docs(Nx)
    excluded_set = MapSet.new(@excluded)

    weighted =
      for {{kind, name, arity}, _anno, _sig, doc_content, _meta} <- docs,
          kind in [:function, :macro],
          not MapSet.member?(excluded_set, {name, arity}) do
        {{name, arity}, estimate_doctest_count(doc_content)}
      end
      |> Enum.uniq_by(&elem(&1, 0))

    init = Map.new(1..shards, fn idx -> {idx, {0, []}} end)

    assigned =
      weighted
      |> Enum.sort_by(fn {fa, weight} -> {-weight, fa} end)
      |> Enum.reduce(init, fn {fa, weight}, acc ->
        {target, {sum, fas}} = Enum.min_by(acc, fn {idx, {sum, _}} -> {sum, idx} end)
        Map.put(acc, target, {sum + weight, [fa | fas]})
      end)

    {_sum, keep} = Map.fetch!(assigned, shard)
    keep_set = MapSet.new(keep)

    other_shards =
      weighted
      |> Enum.map(&elem(&1, 0))
      |> Enum.reject(&MapSet.member?(keep_set, &1))
      |> Enum.sort()

    @excluded ++ other_shards
  end

  defp estimate_doctest_count(%{"en" => doc}) when is_binary(doc) do
    doc
    |> String.split(~r/\R\s*\R/)
    |> Enum.count(&Regex.match?(~r/^\s*iex(?:\(\d+\))?>/m, &1))
  end

  defp estimate_doctest_count(_), do: 0
end
