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

  @doc "Loads a compiled Mojo shared library and resolves a C-ABI symbol."
  @spec load_kernel(binary(), binary()) :: {:ok, reference()} | {:error, binary()}
  def load_kernel(_path, _symbol), do: :erlang.nif_error(:nif_not_loaded)

  @doc "Invokes a loaded CPU C-ABI kernel zero-copy on input/output BEAM binaries."
  @spec invoke_kernel(reference(), [binary()], [non_neg_integer()]) ::
          {:ok, [binary()]} | {:error, integer() | binary()}
  def invoke_kernel(_kernel, _inputs, _output_sizes), do: :erlang.nif_error(:nif_not_loaded)

  @doc "Invokes a range-partitioned CPU kernel across multiple POSIX threads."
  @spec invoke_parallel_range(
          reference(),
          [binary()],
          [non_neg_integer()],
          non_neg_integer(),
          non_neg_integer()
        ) :: {:ok, [binary()]} | {:error, integer() | binary()}
  def invoke_parallel_range(_kernel, _inputs, _output_sizes, _total_items, _num_threads),
    do: :erlang.nif_error(:nif_not_loaded)

  ## Persistent GPU Runtime & Device Buffer NIFs

  @spec gpu_init_runtime(binary()) :: {:ok, reference()} | {:error, binary()}
  def gpu_init_runtime(_rt_lib_path), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_from_binary(reference(), binary()) :: {:ok, reference()} | {:error, binary()}
  def gpu_from_binary(_gpu_ctx, _binary), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_to_binary(reference(), reference()) ::
          {:ok, binary()} | {:error, integer() | binary()}
  def gpu_to_binary(_gpu_ctx, _gpu_buf), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_buf_size(reference()) :: non_neg_integer()
  def gpu_buf_size(_gpu_buf), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_sync(reference()) :: :ok | {:error, integer()}
  def gpu_sync(_gpu_ctx), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_load_kernel(reference(), binary()) :: {:ok, reference()} | {:error, binary()}
  def gpu_load_kernel(_gpu_ctx, _path), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_invoke_device(reference(), reference(), [reference()], [non_neg_integer()], integer()) ::
          {:ok, [reference()]} | {:error, integer() | binary()}
  def gpu_invoke_device(_gpu_ctx, _gpu_kernel, _in_bufs, _out_sizes, _do_sync),
    do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_invoke_host(reference(), reference(), [binary()], [non_neg_integer()]) ::
          {:ok, [binary()]} | {:error, integer() | binary()}
  def gpu_invoke_host(_gpu_ctx, _gpu_kernel, _in_bins, _out_sizes),
    do: :erlang.nif_error(:nif_not_loaded)
end
