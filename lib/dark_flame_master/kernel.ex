defmodule DarkFlameMaster.Kernel do
  @moduledoc """
  Represents an AOT-compiled Mojo shared library loaded into the BEAM via `DarkFlameMaster.NIF`.
  """

  alias DarkFlameMaster.{Application, NIF, Toolchain}

  @enforce_keys [:ref, :path, :symbol, :hash, :target, :source]
  defstruct [
    :ref,
    :path,
    :symbol,
    :hash,
    :target,
    :source,
    cached: false,
    parallel_range?: false
  ]

  @type t :: %__MODULE__{
          ref: reference(),
          path: String.t(),
          symbol: String.t(),
          hash: String.t(),
          target: :cpu | :gpu,
          source: String.t(),
          cached: boolean(),
          parallel_range?: boolean()
        }

  @doc """
  Compiles Mojo source code into a shared library (with disk and in-memory caching) and loads
  the requested C-ABI symbol.
  """
  @spec compile(String.t(), keyword()) :: {:ok, t()} | {:error, String.t()}
  def compile(source, opts \\ []) when is_binary(source) do
    symbol = Keyword.get(opts, :symbol, "dfm_entry")
    target = Keyword.get(opts, :target, :cpu)
    parallel_range? = Keyword.get(opts, :parallel_range?, false)
    force? = Keyword.get(opts, :force, false)

    with {:ok, build} <- Toolchain.compile_shared_lib(source, opts) do
      cache_key = {:loaded_kernel, build.path, symbol}

      case {force?, lookup_cache(cache_key)} do
        {false, %__MODULE__{} = kernel} ->
          {:ok, %{kernel | cached: true}}

        _ ->
          case NIF.load_kernel(build.path, symbol) do
            {:ok, ref} ->
              kernel = %__MODULE__{
                ref: ref,
                path: build.path,
                symbol: symbol,
                hash: build.hash,
                target: target,
                source: source,
                cached: build.cached,
                parallel_range?: parallel_range?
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
  Invokes a loaded kernel with zero-copy input binaries and output byte sizes.
  """
  @spec invoke(t(), [binary()], [non_neg_integer()]) ::
          {:ok, [binary()]} | {:error, integer() | binary()}
  def invoke(%__MODULE__{ref: ref}, inputs, output_sizes) do
    NIF.invoke_kernel(ref, inputs, output_sizes)
  end

  @doc """
  Invokes a range-partitioned CPU kernel across multiple POSIX threads.
  """
  @spec invoke_parallel(
          t(),
          [binary()],
          [non_neg_integer()],
          non_neg_integer(),
          non_neg_integer()
        ) ::
          {:ok, [binary()]} | {:error, integer() | binary()}
  def invoke_parallel(%__MODULE__{ref: ref}, inputs, output_sizes, total_items, num_threads \\ 0) do
    NIF.invoke_parallel_range(ref, inputs, output_sizes, total_items, num_threads)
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
