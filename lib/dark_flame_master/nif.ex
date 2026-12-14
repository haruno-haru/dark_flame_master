defmodule DarkFlameMaster.NIF do
  @moduledoc """
  Low-level NIF loader and zero-copy invoker for AOT-compiled Mojo CPU and persistent GPU
  shared libraries and device-resident GPU buffers.
  """

  @on_load :load_nif

  def load_nif do
    path = :filename.join(:code.priv_dir(:dark_flame_master), ~c"dfm_nif")
    :erlang.load_nif(path, 0)
  end

  @doc "Returns the number of online logical CPU cores."
  @spec cpu_count() :: pos_integer()
  def cpu_count, do: :erlang.nif_error(:nif_not_loaded)

  @doc "Initializes the persistent singleton Mojo CPU DeviceContext runtime."
  @spec cpu_init_runtime(binary()) :: {:ok, reference()} | {:error, binary()}
  def cpu_init_runtime(_rt_lib_path), do: :erlang.nif_error(:nif_not_loaded)

  @doc "Loads a compiled Mojo CPU shared library and resolves a tagged C-ABI symbol (:raw | :entry | :range)."
  @spec load_kernel(binary(), binary(), :raw | :entry | :range) ::
          {:ok, reference()} | {:error, binary()}
  def load_kernel(_path, _symbol, _abi_kind), do: :erlang.nif_error(:nif_not_loaded)

  @doc "Invokes a loaded CPU C-ABI kernel zero-copy on input/output BEAM binaries."
  @spec invoke_kernel(reference() | nil, reference(), [binary()], [non_neg_integer()], tuple()) ::
          {:ok, [binary()]} | {:error, integer() | binary()}
  def invoke_kernel(_cpu_ctx, _kernel, _inputs, _output_sizes, _dims_tuple),
    do: :erlang.nif_error(:nif_not_loaded)

  @doc "Invokes a range-partitioned CPU kernel across multiple POSIX threads."
  @spec invoke_parallel_range(
          reference() | nil,
          reference(),
          [binary()],
          [non_neg_integer()],
          non_neg_integer(),
          non_neg_integer(),
          tuple()
        ) :: {:ok, [binary()]} | {:error, integer() | binary()}
  def invoke_parallel_range(
        _cpu_ctx,
        _kernel,
        _inputs,
        _output_sizes,
        _total_items,
        _num_threads,
        _dims_tuple
      ),
      do: :erlang.nif_error(:nif_not_loaded)

  ## Persistent GPU Runtime, Memory Governance & Device Buffer NIFs

  @spec gpu_device_count(binary()) :: {:ok, non_neg_integer()} | {:error, binary()}
  def gpu_device_count(_rt_lib_path), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_init_runtime(binary(), non_neg_integer()) :: {:ok, reference()} | {:error, binary()}
  def gpu_init_runtime(_rt_lib_path, _device_id), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_ctx_info(reference()) :: map()
  def gpu_ctx_info(_gpu_ctx), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_from_binary(reference(), binary()) ::
          {:ok, reference()}
          | {:error, {:oom_hard | :oom_retry, non_neg_integer()} | integer() | binary()}
  def gpu_from_binary(_gpu_ctx, _binary), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_to_binary(reference(), reference()) ::
          {:ok, binary()}
          | {:error, :buffer_deallocated | :device_mismatch | integer() | binary()}
  def gpu_to_binary(_gpu_ctx, _gpu_buf), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_buf_size(reference()) :: non_neg_integer()
  def gpu_buf_size(_gpu_buf), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_deallocate(reference()) :: :ok | :already_deallocated
  def gpu_deallocate(_gpu_buf), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_sync(reference()) :: :ok | {:error, integer()}
  def gpu_sync(_gpu_ctx), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_clear_cache(reference()) :: :ok
  def gpu_clear_cache(_gpu_ctx), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_reset_peak_memory(reference()) :: :ok
  def gpu_reset_peak_memory(_gpu_ctx), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_set_memory_limit(reference(), pos_integer()) :: :ok
  def gpu_set_memory_limit(_gpu_ctx, _limit_bytes), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_set_cache_limit(reference(), non_neg_integer()) :: :ok
  def gpu_set_cache_limit(_gpu_ctx, _limit_bytes), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_memory_info(reference()) :: map()
  def gpu_memory_info(_gpu_ctx), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_load_kernel(reference(), binary()) :: {:ok, reference()} | {:error, binary()}
  def gpu_load_kernel(_gpu_ctx, _path), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_invoke_device(
          reference(),
          reference(),
          [reference() | binary()],
          [non_neg_integer()],
          non_neg_integer(),
          tuple(),
          integer()
        ) ::
          {:ok, [reference()]}
          | {:error,
             {:oom_hard | :oom_retry, non_neg_integer()}
             | :buffer_deallocated
             | :device_mismatch
             | integer()
             | binary()}
  def gpu_invoke_device(
        _gpu_ctx,
        _gpu_kernel,
        _inputs,
        _out_sizes,
        _scratch_bytes,
        _dims_tuple,
        _do_sync
      ),
      do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_invoke_host(
          reference(),
          reference(),
          [binary()],
          [non_neg_integer()],
          non_neg_integer(),
          tuple()
        ) ::
          {:ok, [binary()]}
          | {:error,
             {:oom_hard | :oom_retry, non_neg_integer()} | :device_mismatch | integer() | binary()}
  def gpu_invoke_host(_gpu_ctx, _gpu_kernel, _in_bins, _out_sizes, _scratch_bytes, _dims_tuple),
    do: :erlang.nif_error(:nif_not_loaded)
end
