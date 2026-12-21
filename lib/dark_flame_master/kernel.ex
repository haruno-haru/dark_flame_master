defmodule DarkFlameMaster.Kernel do
  @moduledoc false

  alias DarkFlameMaster.{Coordinator, GPU, Hardware, Mojo, NIF, Toolchain}

  @min_items_per_thread 4_096

  @enforce_keys [:ref, :path, :symbol, :hash, :source]
  defstruct [
    :ref,
    :path,
    :symbol,
    :hash,
    :source,
    abi: :raw,
    cached: false,
    parallel_range?: false,
    needs_cpu_ctx?: false
  ]

  @type t :: %__MODULE__{
          ref: reference(),
          path: String.t(),
          symbol: String.t(),
          hash: String.t(),
          source: String.t(),
          abi: :raw | :entry | :range,
          cached: boolean(),
          parallel_range?: boolean(),
          needs_cpu_ctx?: boolean()
        }

  @spec compile(String.t() | Mojo.t(), keyword()) :: {:ok, t()} | {:error, String.t()}
  def compile(source, opts \\ [])

  def compile(%Mojo{} = mojo, opts) do
    opts = Keyword.update(opts, :source_origins, [mojo], &[mojo | &1])
    compile(mojo.code, opts)
  end

  def compile(source, opts) when is_binary(source) do
    case Keyword.get(opts, :device, :cpu) do
      :cpu ->
        do_compile_cpu(source, opts)

      other ->
        {:error,
         "DarkFlameMaster.Kernel only compiles CPU Mojo kernels (got device: #{inspect(other)}); " <>
           "use DarkFlameMaster.mojo_kernel/2 inside Nx.defn for GPU kernels"}
    end
  end

  defp do_compile_cpu(source, opts) do
    symbol = Keyword.get(opts, :symbol, "dfm_entry")
    parallel_range? = Keyword.get(opts, :parallel_range?, false)
    needs_cpu_ctx? = Keyword.get(opts, :needs_cpu_ctx?, false)
    default_abi = if parallel_range?, do: :range, else: :raw
    abi_kind = Keyword.get(opts, :abi, default_abi)
    force? = Keyword.get(opts, :force, false)
    aot_ctx = Keyword.get(opts, :aot_build)

    if is_nil(aot_ctx) and Toolchain.cross_target?(opts) do
      t_triple = Toolchain.target_triple(opts)

      {:error,
       "cross-compilation target #{t_triple} cannot be loaded on host #{Toolchain.host_os_arch_abi()}; " <>
         "use DarkFlameMaster.AOT.precompile/2 or `mix dfm.compile --target-triple #{t_triple}`"}
    else
      src_hash = :crypto.hash(:sha256, source)

      fast_key =
        {:loaded_kernel_src, src_hash, symbol, abi_kind, parallel_range?, needs_cpu_ctx?,
         Toolchain.compile_opts_key(opts)}

      case {force? or is_map(aot_ctx), Coordinator.cache_get(fast_key)} do
        {false, {:ok, %__MODULE__{} = kernel}} ->
          {:ok, %{kernel | cached: true}}

        _ ->
          with {:ok, build} <-
                 Toolchain.compile_shared_lib(source, Keyword.put(opts, :device, :cpu)),
               {:ok, _cpu_ctx} <- maybe_cpu_ctx(needs_cpu_ctx?, opts) do
            path_key =
              {:loaded_kernel, build.path, symbol, abi_kind, parallel_range?, needs_cpu_ctx?}

            case {force?, Coordinator.cache_get(path_key)} do
              {false, {:ok, %__MODULE__{} = kernel}} ->
                Coordinator.cache_put(fast_key, kernel)
                {:ok, %{kernel | cached: true}}

              _ ->
                load_cpu_kernel(
                  build,
                  source,
                  symbol,
                  abi_kind,
                  parallel_range?,
                  needs_cpu_ctx?,
                  fast_key,
                  opts
                )
            end
          end
      end
    end
  end

  defp load_cpu_kernel(
         build,
         source,
         symbol,
         abi_kind,
         parallel_range?,
         needs_cpu_ctx?,
         fast_key,
         opts
       ) do
    case Toolchain.load_with_private_fallback(
           build,
           source,
           Keyword.put(opts, :device, :cpu),
           &NIF.load_kernel(&1, symbol, abi_kind)
         ) do
      {:ok, ref, loaded_build} ->
        kernel = %__MODULE__{
          ref: ref,
          path: loaded_build.path,
          symbol: symbol,
          hash: loaded_build.hash,
          source: source,
          abi: abi_kind,
          cached: loaded_build.cached,
          parallel_range?: parallel_range?,
          needs_cpu_ctx?: needs_cpu_ctx?
        }

        Coordinator.cache_put(fast_key, kernel)

        Coordinator.cache_put(
          {:loaded_kernel, build.path, symbol, abi_kind, parallel_range?, needs_cpu_ctx?},
          kernel
        )

        if loaded_build.path != build.path do
          Coordinator.cache_put(
            {:loaded_kernel, loaded_build.path, symbol, abi_kind, parallel_range?,
             needs_cpu_ctx?},
            kernel
          )
        end

        {:ok, kernel}

      {:error, reason} ->
        {:error, "failed to load Mojo kernel symbol #{symbol}: #{reason}"}
    end
  end

  @spec invoke(t(), [binary()], [non_neg_integer()], tuple()) ::
          {:ok, [binary()]} | {:error, {:kernel_error, integer()} | binary()}
  def invoke(kernel, inputs, output_sizes, dims \\ {})

  def invoke(%__MODULE__{abi: :range}, _inputs, _output_sizes, _dims) do
    raise ArgumentError, "range-ABI kernels must be called via invoke_parallel/6"
  end

  def invoke(%__MODULE__{parallel_range?: true}, _inputs, _output_sizes, _dims) do
    raise ArgumentError, "range-ABI kernels must be called via invoke_parallel/6"
  end

  def invoke(%__MODULE__{ref: ref, needs_cpu_ctx?: needs_ctx?}, inputs, output_sizes, dims) do
    plan = Hardware.cpu_execution_plan()

    with {:ok, cpu_ctx} <- maybe_cpu_ctx(needs_ctx?) do
      NIF.cpu_invoke(cpu_ctx, ref, inputs, output_sizes, dims, 0, plan.threads, plan.cpu_ids_bin)
    end
  end

  @spec invoke_parallel(
          t(),
          [binary()],
          [non_neg_integer()],
          non_neg_integer(),
          non_neg_integer(),
          tuple()
        ) ::
          {:ok, [binary()]} | {:error, {:kernel_error, integer()} | binary()}
  def invoke_parallel(
        %__MODULE__{ref: ref, needs_cpu_ctx?: needs_ctx?},
        inputs,
        output_sizes,
        total_items,
        num_threads \\ 0,
        dims \\ {}
      ) do
    plan = Hardware.cpu_execution_plan()

    max_threads =
      if is_integer(num_threads) and num_threads > 0 do
        num_threads
      else
        plan.threads
      end

    threads = min(max_threads, max(1, div(total_items, @min_items_per_thread)))

    with {:ok, cpu_ctx} <- maybe_cpu_ctx(needs_ctx?) do
      NIF.cpu_invoke(
        cpu_ctx,
        ref,
        inputs,
        output_sizes,
        dims,
        total_items,
        threads,
        plan.cpu_ids_bin
      )
    end
  end

  defp maybe_cpu_ctx(false, _opts), do: {:ok, nil}
  defp maybe_cpu_ctx(true, opts), do: GPU.cpu_context(opts)
  defp maybe_cpu_ctx(needs_ctx?), do: maybe_cpu_ctx(needs_ctx?, [])
end
