defmodule DarkFlameMaster.Kernel do
  @moduledoc """
  Represents an AOT-compiled Mojo shared library loaded into the BEAM via `DarkFlameMaster.NIF`.
  """

  alias DarkFlameMaster.{Application, GPU, Mojo, NIF, Toolchain}

  @enforce_keys [:ref, :path, :symbol, :hash, :target, :source]
  defstruct [
    :ref,
    :path,
    :symbol,
    :hash,
    :target,
    :source,
    cached: false,
    parallel_range?: false,
    needs_cpu_ctx?: false
  ]

  @type t :: %__MODULE__{
          ref: reference(),
          path: String.t(),
          symbol: String.t(),
          hash: String.t(),
          target: :cpu | :gpu,
          source: String.t(),
          cached: boolean(),
          parallel_range?: boolean(),
          needs_cpu_ctx?: boolean()
        }

  @doc """
  Compiles Mojo source code (a string or `%DarkFlameMaster.Mojo{}`) into a shared library
  (with disk and in-memory caching) and loads the requested C-ABI symbol.
  """
  @spec compile(String.t() | Mojo.t(), keyword()) :: {:ok, t()} | {:error, String.t()}
  def compile(source, opts \\ [])

  def compile(%Mojo{} = mojo, opts) do
    opts = Keyword.update(opts, :source_origins, [mojo], &[mojo | &1])
    compile(mojo.code, opts)
  end

  def compile(source, opts) when is_binary(source) do
    symbol = Keyword.get(opts, :symbol, "dfm_entry")
    target = Keyword.get(opts, :target, :cpu)
    parallel_range? = Keyword.get(opts, :parallel_range?, false)
    needs_cpu_ctx? = Keyword.get(opts, :needs_cpu_ctx?, false)
    default_abi = if parallel_range?, do: :range, else: :raw
    abi_kind = Keyword.get(opts, :abi, default_abi)
    force? = Keyword.get(opts, :force, false)

    with {:ok, build} <- Toolchain.compile_shared_lib(source, opts),
         {:ok, _cpu_ctx} <- maybe_cpu_ctx(needs_cpu_ctx?, opts) do
      cache_key = {:loaded_kernel, build.path, symbol, abi_kind}

      case {force?, lookup_cache(cache_key)} do
        {false, %__MODULE__{} = kernel} ->
          {:ok, %{kernel | cached: true}}

        _ ->
          case NIF.load_kernel(build.path, symbol, abi_kind) do
            {:ok, ref} ->
              kernel = %__MODULE__{
                ref: ref,
                path: build.path,
                symbol: symbol,
                hash: build.hash,
                target: target,
                source: source,
                cached: build.cached,
                parallel_range?: parallel_range?,
                needs_cpu_ctx?: needs_cpu_ctx?
              }

              store_cache(cache_key, kernel)
              {:ok, kernel}

            {:error, reason} ->
              {:error,
               "failed to load Mojo kernel symbol #{symbol} from #{build.path}: #{reason}"}
          end
      end
    end
  end

  @doc """
  Invokes a loaded CPU kernel with zero-copy input binaries, output byte sizes, and optional
  dynamic dimensions tuple.
  """
  @spec invoke(t(), [binary()], [non_neg_integer()], tuple()) ::
          {:ok, [binary()]} | {:error, integer() | binary()}
  def invoke(%__MODULE__{ref: ref, needs_cpu_ctx?: needs_ctx?}, inputs, output_sizes, dims \\ {}) do
    with {:ok, cpu_ctx} <- maybe_cpu_ctx(needs_ctx?) do
      NIF.invoke_kernel(cpu_ctx, ref, inputs, output_sizes, dims)
    end
  end

  @doc """
  Invokes a range-partitioned CPU kernel across multiple POSIX threads.
  """
  @spec invoke_parallel(
          t(),
          [binary()],
          [non_neg_integer()],
          non_neg_integer(),
          non_neg_integer(),
          tuple()
        ) ::
          {:ok, [binary()]} | {:error, integer() | binary()}
  def invoke_parallel(
        %__MODULE__{ref: ref, needs_cpu_ctx?: needs_ctx?},
        inputs,
        output_sizes,
        total_items,
        num_threads \\ 0,
        dims \\ {}
      ) do
    with {:ok, cpu_ctx} <- maybe_cpu_ctx(needs_ctx?) do
      NIF.invoke_parallel_range(
        cpu_ctx,
        ref,
        inputs,
        output_sizes,
        total_items,
        num_threads,
        dims
      )
    end
  end

  @doc """
  Clears the in-memory loaded kernel ETS cache.
  """
  @spec clear_cache() :: :ok
  def clear_cache do
    table = Application.cache_table()

    if :ets.whereis(table) != :undefined do
      :ets.delete_all_objects(table)
    end

    :ok
  end

  defp maybe_cpu_ctx(false, _opts), do: {:ok, nil}
  defp maybe_cpu_ctx(true, opts), do: GPU.cpu_context(opts)
  defp maybe_cpu_ctx(needs_ctx?), do: maybe_cpu_ctx(needs_ctx?, [])

  defp lookup_cache(key) do
    table = Application.cache_table()

    if :ets.whereis(table) != :undefined do
      case :ets.lookup(table, key) do
        [{^key, val}] -> val
        [] -> nil
      end
    else
      nil
    end
  end

  defp store_cache(key, val) do
    table = Application.cache_table()

    if :ets.whereis(table) != :undefined do
      :ets.insert(table, {key, val})
    end

    :ok
  end
end
