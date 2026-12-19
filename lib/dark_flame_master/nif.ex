defmodule DarkFlameMaster.NIF do
  @moduledoc false

  @on_load :load_nif

  @doc false
  def load_nif do
    path = :filename.join(:code.priv_dir(:dark_flame_master), ~c"dfm_nif")
    :erlang.load_nif(path, 0)
  end

  ## OS Primitives

  @spec geteuid() :: non_neg_integer()
  def geteuid, do: :erlang.nif_error(:nif_not_loaded)

  @spec mkdir_private(binary()) :: :ok | {:error, atom() | {:errno, integer()} | binary()}
  def mkdir_private(_path), do: :erlang.nif_error(:nif_not_loaded)

  @spec libc_abi() :: binary()
  def libc_abi, do: :erlang.nif_error(:nif_not_loaded)

  @spec standalone_shared_lib(binary()) :: boolean()
  def standalone_shared_lib(_path), do: :erlang.nif_error(:nif_not_loaded)

  ## Process-Lifetime Mojo Runtime Lock & Runtime Handle

  @spec lock_and_preload_runtime(binary(), [binary()]) ::
          :ok
          | {:error,
             {:runtime_mismatch, binary()}
             | {:foreign_runtime, binary()}
             | {:dlopen_failed, {binary(), binary()}}
             | binary()}
  def lock_and_preload_runtime(_runtime_sha256, _paths),
    do: :erlang.nif_error(:nif_not_loaded)

  @spec runtime_open(binary()) ::
          {:ok, reference()}
          | {:error,
             :runtime_not_locked
             | {:foreign_runtime, binary()}
             | {:dlopen_failed, binary()}
             | binary()}
  def runtime_open(_rt_lib_path), do: :erlang.nif_error(:nif_not_loaded)

  @spec cpu_init_runtime(reference(), binary() | nil) :: {:ok, reference()} | {:error, binary()}
  def cpu_init_runtime(_rt_handle, _cpu_ids_bin \\ nil), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_device_count(reference()) :: {:ok, non_neg_integer()} | {:error, binary()}
  def gpu_device_count(_rt_handle), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_device_info(reference(), non_neg_integer()) :: {:ok, map()} | {:error, binary()}
  def gpu_device_info(_rt_handle, _device_id), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_init_runtime(
          reference(),
          non_neg_integer(),
          :auto | :auto_unified | :discrete | :unified
        ) ::
          {:ok, reference(), :created | :existing} | {:error, binary()}
  def gpu_init_runtime(_rt_handle, _device_id, _memory_mode),
    do: :erlang.nif_error(:nif_not_loaded)

  ## CPU Kernel Loading & Invocation

  @spec load_kernel(binary(), binary(), :raw | :entry | :range) ::
          {:ok, reference()}
          | {:error,
             :runtime_not_locked
             | {:foreign_runtime, binary()}
             | {:dlopen_failed, binary()}
             | binary()}
  def load_kernel(_path, _symbol, _abi_kind), do: :erlang.nif_error(:nif_not_loaded)

  @spec cpu_invoke(
          reference() | nil,
          reference(),
          [binary()],
          [non_neg_integer()],
          tuple(),
          non_neg_integer(),
          pos_integer(),
          binary() | nil
        ) :: {:ok, [binary()]} | {:error, {:kernel_error, integer()} | binary()}
  def cpu_invoke(
        _cpu_ctx,
        _kernel,
        _inputs,
        _output_sizes,
        _dims_tuple,
        _total_items,
        _num_threads,
        _cpu_ids_bin \\ nil
      ),
      do: :erlang.nif_error(:nif_not_loaded)

  ## Persistent GPU Runtime, Buffers & Execution

  @spec gpu_load_kernel(reference(), binary()) ::
          {:ok, reference()}
          | {:error,
             :runtime_not_locked
             | {:foreign_runtime, binary()}
             | {:dlopen_failed, binary()}
             | binary()}
  def gpu_load_kernel(_gpu_ctx, _path), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_from_binary(reference(), binary()) ::
          {:ok, reference()}
          | {:error,
             {:oom_hard | :oom_retry, non_neg_integer()}
             | {:kernel_error, integer()}
             | binary()}
  def gpu_from_binary(_gpu_ctx, _binary), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_to_binary(reference(), :all | non_neg_integer()) ::
          {:ok, binary()}
          | {:error, :buffer_deallocated | {:kernel_error, integer()} | binary()}
  def gpu_to_binary(_gpu_buf, _byte_limit), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_alias(reference()) ::
          {:ok, reference()} | {:error, :buffer_deallocated | binary()}
  def gpu_alias(_gpu_buf), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_deallocate(reference()) :: :ok | :already_deallocated
  def gpu_deallocate(_gpu_buf), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_invoke(
          reference(),
          [reference() | binary()],
          [non_neg_integer()],
          non_neg_integer(),
          tuple(),
          :device | :device_async | :host,
          [integer()]
        ) ::
          {:ok, [reference() | binary()]}
          | {:error,
             {:oom_hard | :oom_retry, non_neg_integer()}
             | :buffer_deallocated
             | :device_mismatch
             | {:kernel_error, integer()}
             | binary()}
  def gpu_invoke(
        _gpu_kernel,
        _inputs,
        _out_sizes,
        _scratch_bytes,
        _dims_tuple,
        _mode,
        _donations \\ []
      ),
      do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_sync(reference()) :: :ok | {:error, {:kernel_error, integer()}}
  def gpu_sync(_gpu_ctx), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_clear_cache(reference()) :: :ok
  def gpu_clear_cache(_gpu_ctx), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_reset_peak_memory(reference()) :: :ok
  def gpu_reset_peak_memory(_gpu_ctx), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_set_limits(reference(), integer(), integer()) :: :ok
  def gpu_set_limits(_gpu_ctx, _memory_limit, _cache_limit),
    do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_counters(reference()) :: map()
  def gpu_counters(_gpu_ctx), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_memory_info(reference()) :: map() | {:error, binary()}
  def gpu_memory_info(_gpu_ctx), do: :erlang.nif_error(:nif_not_loaded)
end
