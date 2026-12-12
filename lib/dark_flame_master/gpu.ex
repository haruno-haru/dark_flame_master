defmodule DarkFlameMaster.GPU do
  @moduledoc """
  Manages the singleton persistent Mojo GPU `DeviceContext` runtime, device-resident GPU
  buffers, and cached persistent GPU kernel instances.
  """

  alias DarkFlameMaster.{Application, NIF, Toolchain}

  @gpu_runtime_source """
  from std.ffi import c_int
  from std.memory import alloc, Layout
  from max.gpu.host import DeviceContext, DeviceBuffer

  @export("dfm_gpu_ctx_create")
  def dfm_gpu_ctx_create() abi("C") -> UInt64:
      try:
          var p = alloc(Layout[DeviceContext](count=1)).unsafe_leak()
          p.unsafe_write(DeviceContext())
          return UInt64(Int(p))
      except:
          return UInt64(0)

  @export("dfm_gpu_ctx_destroy")
  def dfm_gpu_ctx_destroy(ctx_addr: UInt64) abi("C") -> c_int:
      if ctx_addr == 0:
          return 0
      var p = Pointer[DeviceContext, MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
      p.unsafe_deinit_pointee()
      p.unsafe_free()
      return 0

  @export("dfm_gpu_ctx_sync")
  def dfm_gpu_ctx_sync(ctx_addr: UInt64) abi("C") -> c_int:
      try:
          var ctx = Pointer[DeviceContext, MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
          ctx[].synchronize()
          return 0
      except:
          return -1

  @export("dfm_gpu_buf_alloc")
  def dfm_gpu_buf_alloc(ctx_addr: UInt64, nbytes: Int64) abi("C") -> UInt64:
      try:
          var ctx = Pointer[DeviceContext, MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
          var sz = Int(nbytes) if nbytes > 0 else 1
          var p = alloc(Layout[DeviceBuffer[DType.uint8]](count=1)).unsafe_leak()
          p.unsafe_write(ctx[].enqueue_create_buffer[DType.uint8](sz))
          return UInt64(Int(p))
      except:
          return UInt64(0)

  @export("dfm_gpu_buf_wrap_host")
  def dfm_gpu_buf_wrap_host(ctx_addr: UInt64, host_addr: UInt64, nbytes: Int64) abi("C") -> UInt64:
      try:
          var ctx = Pointer[DeviceContext, MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
          var hptr = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(host_addr))
          var p = alloc(Layout[DeviceBuffer[DType.uint8]](count=1)).unsafe_leak()
          p.unsafe_write(ctx[].wrap_host_memory[DType.uint8](hptr, Int(nbytes)))
          return UInt64(Int(p))
      except:
          return UInt64(0)

  @export("dfm_gpu_buf_from_host")
  def dfm_gpu_buf_from_host(ctx_addr: UInt64, host_addr: UInt64, nbytes: Int64) abi("C") -> UInt64:
      try:
          var ctx = Pointer[DeviceContext, MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
          var sz = Int(nbytes) if nbytes > 0 else 1
          var p = alloc(Layout[DeviceBuffer[DType.uint8]](count=1)).unsafe_leak()
          p.unsafe_write(ctx[].enqueue_create_buffer[DType.uint8](sz))
          if nbytes > 0:
              var src = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(host_addr))
              p[].enqueue_copy_from(src)
              ctx[].synchronize()
          return UInt64(Int(p))
      except:
          return UInt64(0)

  @export("dfm_gpu_buf_upload")
  def dfm_gpu_buf_upload(ctx_addr: UInt64, buf_addr: UInt64, host_addr: UInt64, nbytes: Int64, do_sync: c_int) abi("C") -> c_int:
      try:
          var ctx = Pointer[DeviceContext, MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
          var buf = Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(buf_addr))
          if nbytes > 0:
              var src = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(host_addr))
              buf[].enqueue_copy_from(src)
              if do_sync != 0:
                  ctx[].synchronize()
          return 0
      except:
          return -1

  @export("dfm_gpu_buf_to_host")
  def dfm_gpu_buf_to_host(ctx_addr: UInt64, buf_addr: UInt64, host_addr: UInt64, nbytes: Int64) abi("C") -> c_int:
      try:
          var ctx = Pointer[DeviceContext, MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
          var buf = Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(buf_addr))
          if nbytes > 0:
              var dst = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(host_addr))
              buf[].enqueue_copy_to(dst)
              ctx[].synchronize()
          return 0
      except:
          return -1

  @export("dfm_gpu_buf_destroy")
  def dfm_gpu_buf_destroy(buf_addr: UInt64) abi("C") -> c_int:
      if buf_addr == 0:
          return 0
      var p = Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(buf_addr))
      p.unsafe_deinit_pointee()
      p.unsafe_free()
      return 0
  """

  @doc """
  Returns the singleton persistent GPU `DeviceContext` NIF resource, compiling and loading the
  Mojo GPU runtime shared library lazily on first use.
  """
  @spec context(keyword()) :: {:ok, reference()} | {:error, String.t()}
  def context(opts \\ []) do
    key = {__MODULE__, :singleton_ctx}

    case :persistent_term.get(key, nil) do
      ref when is_reference(ref) ->
        {:ok, ref}

      nil ->
        with {:ok, build} <-
               Toolchain.compile_shared_lib(@gpu_runtime_source, Keyword.put(opts, :target, :gpu)),
             {:ok, ctx_ref} <- NIF.gpu_init_runtime(build.path) do
          :persistent_term.put(key, ctx_ref)
          {:ok, ctx_ref}
        end
    end
  end

  @doc """
  Returns the singleton persistent GPU `DeviceContext` resource or raises on failure.
  """
  @spec context!(keyword()) :: reference()
  def context!(opts \\ []) do
    case context(opts) do
      {:ok, ref} ->
        ref

      {:error, reason} ->
        raise RuntimeError, "failed to initialize GPU context: #{inspect(reason)}"
    end
  end

  @doc """
  Uploads a host binary into a persistent GPU device buffer.
  """
  @spec from_binary(binary(), keyword()) :: {:ok, reference()} | {:error, term()}
  def from_binary(bin, opts \\ []) when is_binary(bin) do
    with {:ok, ctx} <- context(opts) do
      NIF.gpu_from_binary(ctx, bin)
    end
  end

  @doc """
  Downloads a GPU device buffer back into a BEAM binary.
  """
  @spec to_binary(reference(), keyword()) :: {:ok, binary()} | {:error, term()}
  def to_binary(buf_ref, opts \\ []) when is_reference(buf_ref) do
    with {:ok, ctx} <- context(opts) do
      NIF.gpu_to_binary(ctx, buf_ref)
    end
  end

  @doc """
  Synchronizes all pending asynchronous work on the persistent GPU stream.
  """
  @spec sync(keyword()) :: :ok | {:error, term()}
  def sync(opts \\ []) do
    with {:ok, ctx} <- context(opts) do
      NIF.gpu_sync(ctx)
    end
  end

  @doc """
  Compiles and loads a persistent GPU Mojo kernel (with disk + ETS caching), running
  `dfm_gpu_init` once to pre-allocate intermediate GPU buffers.
  """
  @spec compile_kernel(String.t(), keyword()) ::
          {:ok,
           %{
             ctx: reference(),
             ref: reference(),
             path: String.t(),
             hash: String.t(),
             cached: boolean()
           }}
          | {:error, term()}
  def compile_kernel(source, opts \\ []) when is_binary(source) do
    force? = Keyword.get(opts, :force, false)

    with {:ok, ctx} <- context(opts),
         {:ok, build} <- Toolchain.compile_shared_lib(source, Keyword.put(opts, :target, :gpu)) do
      cache_key = {:loaded_gpu_kernel, build.path}

      case {force?, lookup_cache(cache_key)} do
        {false, %{ref: ref} = entry} when is_reference(ref) ->
          {:ok, %{entry | cached: true}}

        _ ->
          with {:ok, kref} <- NIF.gpu_load_kernel(ctx, build.path) do
            entry = %{
              ctx: ctx,
              ref: kref,
              path: build.path,
              hash: build.hash,
              cached: build.cached
            }

            store_cache(cache_key, entry)
            {:ok, entry}
          end
      end
    end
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
