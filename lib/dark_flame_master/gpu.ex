defmodule DarkFlameMaster.GPU do
  @moduledoc """
  GPU device discovery, stream synchronization, VRAM governance, and process-isolated
  execution scopes.

  All public functions that interact with a GPU accept an optional `:device_id`
  (non-negative integer, default `0`) and return `{:ok, value} | {:error, reason}`
  (or `:ok | {:error, reason}` for side-effecting operations).

  ## Memory Mode Configuration

  GPU buffer allocation mode can be configured via `:gpu_memory_mode` (in application config
  or compile options) or the `DFM_GPU_MEMORY_MODE` environment variable:

    * `:auto` (default) - uses zero-copy host-wrapped unified memory on Apple Metal GPUs,
      while using native device allocations on CUDA (including unified-memory CUDA SoCs,
      which still apply the unified RAM memory limit cap) and ROCm GPUs
    * `:discrete` - forces native device VRAM allocation on all GPUs
    * `:unified` - explicitly requires zero-copy host-wrapped memory (errors if unsupported)
  """

  alias DarkFlameMaster.{Coordinator, Hardware, NIF, Toolchain, Types}
  alias DarkFlameMaster.GPU.OutOfMemoryError

  @default_fallback_cache_bytes 256 * 1024 * 1024
  @max_default_cache_bytes 512 * 1024 * 1024

  defp runtime_source(_opts) do
    """
    from std.ffi import c_int
    from std.memory import alloc, Layout
    from std.sys import CompilationTarget
    from std.sys.info import _current_target
    from max.gpu.host import DeviceContext, DeviceBuffer, HostBuffer
    comptime _DfmCpuCtx = DeviceContext[CompilationTarget[_mlir_value=_current_target()]()]

    @export("dfm_cpu_ctx_create")
    def dfm_cpu_ctx_create() abi("C") -> UInt64:
        try:
            var ctx = _DfmCpuCtx(api="cpu")
            var p = alloc(Layout[_DfmCpuCtx](length=1)).unsafe_leak()
            p.unsafe_write(ctx^)
            return UInt64(Int(p))
        except:
            return UInt64(0)

    @export("dfm_cpu_ctx_destroy")
    def dfm_cpu_ctx_destroy(ctx_addr: UInt64) abi("C") -> c_int:
        if ctx_addr == 0:
            return 0
        var p = Pointer[_DfmCpuCtx, MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
        p.unsafe_deinit_pointee()
        p.unsafe_free()
        return 0

    def _copy_cstr(s: String, dst: Pointer[UInt8, MutAnyOrigin], cap: Int64):
        if cap <= 0:
            return
        var bs = s.as_bytes()
        var n = len(bs)
        var max_n = Int(cap) - 1
        if n > max_n:
            n = max_n
        for i in range(n):
            dst[unsafe_offset=i] = bs[i]
        dst[unsafe_offset=n] = 0

    @export("dfm_gpu_device_count")
    def dfm_gpu_device_count() abi("C") -> c_int:
        try:
            return c_int(DeviceContext.number_of_devices())
        except:
            return c_int(0)

    @export("dfm_gpu_ctx_create")
    def dfm_gpu_ctx_create(device_id: c_int) abi("C") -> UInt64:
        if device_id < 0:
            return UInt64(0)
        try:
            var ctx = DeviceContext(device_id=Int(device_id))
            var p = alloc(Layout[DeviceContext[]](length=1)).unsafe_leak()
            p.unsafe_write(ctx^)
            return UInt64(Int(p))
        except:
            return UInt64(0)

    @export("dfm_gpu_ctx_info")
    def dfm_gpu_ctx_info(
        ctx_addr: UInt64,
        out_name: Pointer[UInt8, MutAnyOrigin],
        name_cap: Int64,
        out_api: Pointer[UInt8, MutAnyOrigin],
        api_cap: Int64,
        out_id: Pointer[c_int, MutAnyOrigin],
    ) abi("C") -> c_int:
        try:
            var ctx = Pointer[DeviceContext[], MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
            _copy_cstr(ctx[].device().get_name(), out_name, name_cap)
            _copy_cstr(ctx[].api(), out_api, api_cap)
            out_id[unsafe_offset=0] = c_int(ctx[].device().id)
            return 0
        except:
            return -1

    @export("dfm_gpu_ctx_destroy")
    def dfm_gpu_ctx_destroy(ctx_addr: UInt64) abi("C") -> c_int:
        if ctx_addr == 0:
            return 0
        var p = Pointer[DeviceContext[], MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
        p.unsafe_deinit_pointee()
        p.unsafe_free()
        return 0

    @export("dfm_gpu_ctx_sync")
    def dfm_gpu_ctx_sync(ctx_addr: UInt64) abi("C") -> c_int:
        try:
            var ctx = Pointer[DeviceContext[], MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
            ctx[].synchronize()
            return 0
        except:
            return -1

    @export("dfm_gpu_mem_info")
    def dfm_gpu_mem_info(
        ctx_addr: UInt64,
        out_free: Pointer[Int64, MutAnyOrigin],
        out_total: Pointer[Int64, MutAnyOrigin],
    ) abi("C") -> c_int:
        try:
            var ctx = Pointer[DeviceContext[], MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
            var info = ctx[].get_memory_info()
            out_free[unsafe_offset=0] = Int64(info[0])
            out_total[unsafe_offset=0] = Int64(info[1])
            return 0
        except:
            return -1

    @export("dfm_gpu_buf_alloc")
    def dfm_gpu_buf_alloc(ctx_addr: UInt64, nbytes: Int64) abi("C") -> UInt64:
        try:
            var ctx = Pointer[DeviceContext[], MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
            var sz = Int(nbytes) if nbytes > 0 else 1
            var buf = ctx[].enqueue_create_buffer[DType.uint8](sz)
            if ctx[].api() == "hip":
                ctx[].synchronize()
            var p = alloc(Layout[DeviceBuffer[DType.uint8]](length=1)).unsafe_leak()
            p.unsafe_write(buf^)
            return UInt64(Int(p))
        except:
            return UInt64(0)

    @export("dfm_gpu_buf_wrap_host")
    def dfm_gpu_buf_wrap_host(ctx_addr: UInt64, host_addr: UInt64, nbytes: Int64) abi("C") -> UInt64:
        try:
            var ctx = Pointer[DeviceContext[], MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
            var hptr = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(host_addr))
            var buf = ctx[].wrap_host_memory[DType.uint8](hptr, Int(nbytes))
            var p = alloc(Layout[DeviceBuffer[DType.uint8]](length=1)).unsafe_leak()
            p.unsafe_write(buf^)
            return UInt64(Int(p))
        except:
            return UInt64(0)

    @export("dfm_gpu_buf_subview")
    def dfm_gpu_buf_subview(
        ctx_addr: UInt64,
        slab_buf_addr: UInt64,
        offset: Int64,
        nbytes: Int64,
    ) abi("C") -> UInt64:
        try:
            var ctx = Pointer[DeviceContext[], MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
            var slab = Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(slab_buf_addr))
            var sz = Int(nbytes) if nbytes > 0 else 1
            var view = DeviceBuffer[DType.uint8](
                ctx[],
                slab[].unsafe_ptr().unsafe_offset(Int(offset)),
                sz,
                owning=False,
            )
            var p = alloc(Layout[DeviceBuffer[DType.uint8]](length=1)).unsafe_leak()
            p.unsafe_write(view^)
            return UInt64(Int(p))
        except:
            return UInt64(0)

    @export("dfm_gpu_buf_upload")
    def dfm_gpu_buf_upload(ctx_addr: UInt64, buf_addr: UInt64, host_addr: UInt64, nbytes: Int64, do_sync: c_int) abi("C") -> c_int:
        try:
            var ctx = Pointer[DeviceContext[], MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
            var buf = Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(buf_addr))
            if nbytes > 0:
                var src = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(host_addr))
                var view = DeviceBuffer[DType.uint8](ctx[], buf[].unsafe_ptr(), Int(nbytes), owning=False)
                view.enqueue_copy_from(src)
                if do_sync != 0:
                    ctx[].synchronize()
            return 0
        except:
            return -1

    @export("dfm_gpu_buf_to_host")
    def dfm_gpu_buf_to_host(ctx_addr: UInt64, buf_addr: UInt64, host_addr: UInt64, nbytes: Int64) abi("C") -> c_int:
        try:
            var ctx = Pointer[DeviceContext[], MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
            var buf = Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(buf_addr))
            if nbytes > 0:
                var dst = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(host_addr))
                var view = DeviceBuffer[DType.uint8](ctx[], buf[].unsafe_ptr(), Int(nbytes), owning=False)
                view.enqueue_copy_to(dst)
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

    @export("dfm_gpu_buf_device_ptr")
    def dfm_gpu_buf_device_ptr(buf_addr: UInt64) abi("C") -> UInt64:
        if buf_addr == 0:
            return UInt64(0)
        var p = Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(buf_addr))
        return UInt64(Int(p[].unsafe_ptr()))

    @export("dfm_gpu_buf_wrap_device")
    def dfm_gpu_buf_wrap_device(ctx_addr: UInt64, dev_addr: UInt64, nbytes: Int64) abi("C") -> UInt64:
        try:
            var ctx = Pointer[DeviceContext[], MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
            var dptr = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(dev_addr))
            var sz = Int(nbytes) if nbytes > 0 else 1
            var view = DeviceBuffer[DType.uint8](ctx[], dptr, sz, owning=False)
            var p = alloc(Layout[DeviceBuffer[DType.uint8]](length=1)).unsafe_leak()
            p.unsafe_write(view^)
            return UInt64(Int(p))
        except:
            return UInt64(0)

    @export("dfm_gpu_host_buf_alloc")
    def dfm_gpu_host_buf_alloc(
        ctx_addr: UInt64,
        nbytes: Int64,
        out_ptr: Pointer[UInt64, MutAnyOrigin],
    ) abi("C") -> UInt64:
        try:
            var ctx = Pointer[DeviceContext[], MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
            var sz = Int(nbytes) if nbytes > 0 else 1
            var hbuf = ctx[].enqueue_create_host_buffer[DType.uint8](sz)
            ctx[].synchronize()
            out_ptr[unsafe_offset=0] = UInt64(Int(hbuf.unsafe_ptr()))
            var p = alloc(Layout[HostBuffer[DType.uint8]](length=1)).unsafe_leak()
            p.unsafe_write(hbuf^)
            return UInt64(Int(p))
        except:
            out_ptr[unsafe_offset=0] = UInt64(0)
            return UInt64(0)

    @export("dfm_gpu_host_buf_destroy")
    def dfm_gpu_host_buf_destroy(hbuf_addr: UInt64) abi("C") -> c_int:
        if hbuf_addr == 0:
            return 0
        var p = Pointer[HostBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(hbuf_addr))
        p.unsafe_deinit_pointee()
        p.unsafe_free()
        return 0

    @export("dfm_gpu_buf_upload_offset")
    def dfm_gpu_buf_upload_offset(
        ctx_addr: UInt64,
        buf_addr: UInt64,
        dev_offset: Int64,
        host_addr: UInt64,
        nbytes: Int64,
        do_sync: c_int,
    ) abi("C") -> c_int:
        try:
            var ctx = Pointer[DeviceContext[], MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
            var buf = Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(buf_addr))
            if nbytes > 0:
                var src = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(host_addr))
                var view = DeviceBuffer[DType.uint8](
                    ctx[],
                    buf[].unsafe_ptr().unsafe_offset(Int(dev_offset)),
                    Int(nbytes),
                    owning=False,
                )
                view.enqueue_copy_from(src)
                if do_sync != 0:
                    ctx[].synchronize()
            return 0
        except:
            return -1

    @export("dfm_gpu_buf_to_host_offset")
    def dfm_gpu_buf_to_host_offset(
        ctx_addr: UInt64,
        buf_addr: UInt64,
        dev_offset: Int64,
        host_addr: UInt64,
        nbytes: Int64,
        do_sync: c_int,
    ) abi("C") -> c_int:
        try:
            var ctx = Pointer[DeviceContext[], MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
            var buf = Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(buf_addr))
            if nbytes > 0:
                var dst = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(host_addr))
                var view = DeviceBuffer[DType.uint8](
                    ctx[],
                    buf[].unsafe_ptr().unsafe_offset(Int(dev_offset)),
                    Int(nbytes),
                    owning=False,
                )
                view.enqueue_copy_to(dst)
                if do_sync != 0:
                    ctx[].synchronize()
            return 0
        except:
            return -1
    """
  end

  ## Public Device Discovery, Sync & Memory Governance API

  @doc """
  Returns the number of GPU devices exposed by the Mojo runtime on the host accelerator API.
  """
  @spec device_count(keyword()) :: {:ok, non_neg_integer()} | {:error, term()}
  def device_count(opts \\ []) do
    Coordinator.fetch_or_store({__MODULE__, :device_count}, fn ->
      with {:ok, rt} <- runtime_handle(opts),
           {:ok, count} <- NIF.gpu_device_count(rt) do
        {:store, {:ok, count}}
      else
        error -> {:skip, error}
      end
    end)
  end

  @doc """
  Returns metadata for the GPU selected by `:device_id` (default `0`):
  `%{id, name, api, unified_memory, host_wrap, total_vram}`.

  Does not pin a persistent GPU context on uninitialized devices.
  """
  @spec device_info(keyword()) :: {:ok, map()} | {:error, term()}
  def device_info(opts \\ []) do
    device_id = device_id_from_opts!(opts)

    with {:ok, rt} <- runtime_handle(opts),
         {:ok, info} <- NIF.gpu_device_info(rt, device_id) do
      if is_binary(info.device_api) and info.device_api != "" do
        Coordinator.runtime_put({__MODULE__, :device_api, device_id}, info.device_api)
      end

      existing? = Map.get(info, :existing, false)

      cold_metal_discrete? =
        not existing? and info.device_api == "metal" and resolve_memory_mode(opts) == :discrete

      unified? =
        cond do
          cold_metal_discrete? ->
            false

          info.unified_memory ->
            true

          existing? ->
            false

          true ->
            Hardware.linux_device_unified?(info.device_api, info.device_name)
        end

      host_wrap? =
        if cold_metal_discrete? do
          false
        else
          Map.get(info, :host_wrap, info.device_api == "metal" and unified?)
        end

      {:ok,
       %{
         id: info.device_id,
         name: info.device_name,
         api: info.device_api,
         unified_memory: unified?,
         host_wrap: host_wrap?,
         total_vram: info.device_total
       }}
    end
  end

  @doc """
  Returns metadata for all available GPU devices (`0..(device_count - 1)`).
  """
  @spec devices(keyword()) :: {:ok, [map()]} | {:error, term()}
  def devices(opts \\ []) do
    with {:ok, count} <- device_count(opts) do
      if count == 0 do
        {:ok, []}
      else
        Enum.reduce_while(0..(count - 1), {:ok, []}, fn id, {:ok, acc} ->
          case device_info(Keyword.put(opts, :device_id, id)) do
            {:ok, info} -> {:cont, {:ok, [info | acc]}}
            {:error, reason} -> {:halt, {:error, reason}}
          end
        end)
        |> case do
          {:ok, list} -> {:ok, Enum.reverse(list)}
          error -> error
        end
      end
    end
  end

  @doc """
  Synchronizes all pending asynchronous work on the persistent GPU stream(s).
  """
  @spec sync(keyword()) :: :ok | {:error, term()}
  def sync(opts \\ []) do
    with {:ok, ctx} <- context(opts) do
      NIF.gpu_sync(ctx)
    end
  end

  @doc """
  Returns the active worker stream count for the GPU selected by `:device_id` (default `0`).
  """
  @spec stream_count(keyword()) :: {:ok, pos_integer()} | {:error, term()}
  def stream_count(opts \\ []) do
    with {:ok, ctx} <- context(opts) do
      {:ok, NIF.gpu_stream_count(ctx)}
    end
  end

  @doc """
  Returns the maximum supported concurrent worker streams for the GPU selected by `:device_id`.

  Backends whose runtime buffer table is not safe for multi-context concurrent allocation
  report `1`.
  """
  @spec max_streams(keyword()) :: {:ok, pos_integer()} | {:error, term()}
  def max_streams(opts \\ []) do
    with {:ok, ctx} <- context(opts) do
      {:ok, NIF.gpu_max_streams(ctx)}
    end
  end

  @doc """
  Returns a handle for an existing worker stream index (default `0`).
  """
  @spec stream(non_neg_integer(), keyword()) :: {:ok, reference()} | {:error, term()}
  def stream(stream_idx \\ 0, opts \\ []) when is_integer(stream_idx) and stream_idx >= 0 do
    with {:ok, ctx} <- context(opts) do
      NIF.gpu_get_stream(ctx, stream_idx)
    end
  end

  @doc """
  Creates an additional independent GPU worker stream when supported by the backend.
  Returns `{:error, :single_stream_backend}` on backends pinned to a single stream.
  """
  @spec create_stream(keyword()) :: {:ok, reference(), pos_integer()} | {:error, term()}
  def create_stream(opts \\ []) do
    with {:ok, ctx} <- context(opts) do
      NIF.gpu_create_stream(ctx)
    end
  end

  @doc """
  Synchronizes all pending asynchronous work on a specific GPU stream handle.
  """
  @spec sync_stream(reference()) :: :ok | {:error, term()}
  def sync_stream(stream_ref) when is_reference(stream_ref) do
    NIF.gpu_sync_stream(stream_ref)
  end

  @doc """
  Returns current GPU VRAM accounting and device memory telemetry.
  """
  @spec memory_info(keyword()) :: {:ok, map()} | {:error, term()}
  def memory_info(opts \\ []) do
    with {:ok, ctx} <- context(opts) do
      case NIF.gpu_memory_info(ctx) do
        %{} = info -> {:ok, info}
        {:error, reason} -> {:error, reason}
      end
    end
  end

  @doc """
  Synchronizes any pending async GPU work and frees all idle pooled buffers and idle scratch
  memory back to the GPU driver.
  """
  @spec free_pooled_memory(keyword()) :: :ok | {:error, term()}
  def free_pooled_memory(opts \\ []) do
    with {:ok, ctx} <- context(opts) do
      NIF.gpu_clear_cache(ctx)
    end
  end

  @doc """
  Resets the tracked peak GPU VRAM watermark to the current live allocation size.
  """
  @spec reset_peak_memory(keyword()) :: :ok | {:error, term()}
  def reset_peak_memory(opts \\ []) do
    with {:ok, ctx} <- context(opts) do
      NIF.gpu_reset_peak_memory(ctx)
    end
  end

  @doc """
  Sets the soft GPU VRAM limit in bytes enforced before triggering OOM recovery.
  Pass `0` to disable the soft limit (unlimited).
  """
  @spec set_memory_limit(non_neg_integer(), keyword()) :: :ok | {:error, term()}
  def set_memory_limit(limit_bytes, opts \\ [])
      when is_integer(limit_bytes) and limit_bytes >= 0 do
    with {:ok, ctx} <- context_for_setter(Keyword.put(opts, :gpu_memory_limit, limit_bytes)) do
      NIF.gpu_set_limits(ctx, limit_bytes, -1)
    end
  end

  @doc """
  Sets the maximum idle buffer pool cache size in bytes and trims excess cached buffers.
  Pass `0` to disable idle buffer pooling.
  """
  @spec set_cache_limit(non_neg_integer(), keyword()) :: :ok | {:error, term()}
  def set_cache_limit(limit_bytes, opts \\ [])
      when is_integer(limit_bytes) and limit_bytes >= 0 do
    with {:ok, ctx} <- context_for_setter(Keyword.put(opts, :gpu_cache_limit, limit_bytes)) do
      NIF.gpu_set_limits(ctx, -1, limit_bytes)
    end
  end

  @doc """
  Sets the maximum persistent Metal 4 residency-set budget in bytes for the GPU selected by
  `:device_id`.

  When `cap_bytes > 0` and adding a persistent buffer would exceed the cap, that buffer fails
  soft and stays non-persistent (tracked per command buffer in the transient residency set).
  Pass `0` for unlimited (default). Safe no-op returning `:ok` on non-Metal platforms.
  """
  @spec set_residency_cap(non_neg_integer(), keyword()) :: :ok | {:error, term()}
  def set_residency_cap(cap_bytes, opts \\ [])
      when is_integer(cap_bytes) and cap_bytes >= 0 and cap_bytes <= 0x7FFF_FFFF_FFFF_FFFF and
             is_list(opts) do
    _ = device_id_from_opts!(opts)

    case context_for_setter(opts) do
      {:ok, ctx} ->
        NIF.gpu_set_residency_cap(ctx, cap_bytes)

      {:error, _} = err ->
        if :os.type() == {:unix, :darwin}, do: err, else: :ok
    end
  end

  @doc """
  Sets the maximum retained Metal 4 scratch allocation size in bytes for the GPU selected by
  `:device_id`.

  When `cap_bytes > 0` and a transient large prefill scratch buffer exceeds `cap_bytes`,
  the oversized allocation is released back to the OS once GPU execution completes.
  Pass `0` for unlimited (default). Safe no-op returning `:ok` on non-Metal platforms.
  """
  @spec set_scratch_cap(non_neg_integer(), keyword()) :: :ok | {:error, term()}
  def set_scratch_cap(cap_bytes, opts \\ [])
      when is_integer(cap_bytes) and cap_bytes >= 0 and cap_bytes <= 0x7FFF_FFFF_FFFF_FFFF and
             is_list(opts) do
    _ = device_id_from_opts!(opts)

    case context_for_setter(opts) do
      {:ok, ctx} ->
        NIF.gpu_set_scratch_cap(ctx, cap_bytes)

      {:error, _} = err ->
        if :os.type() == {:unix, :darwin}, do: err, else: :ok
    end
  end

  @doc """
  Configures double-buffered pinned host staging thresholds for GPUs without host-pointer
  wrapping (CUDA, including CUDA UMA, and ROCm) host-to-device and device-to-host transfers.
  Skipped automatically on host-wrapped Metal GPUs.

  ## Options

    * `:device_id` - non-negative GPU device index (default `0`)
    * `:pinned_staging_threshold` - minimum transfer size in bytes to use double-buffered
      pinned staging (`0` disables pinned staging; default `32_768`)
    * `:pinned_staging_chunk_bytes` - per-slot pinned staging chunk size in bytes
      (two slots `2 x C` per stream, range `4_096..67_108_864`; default `1_048_576`)
  """
  @spec set_pinned_staging(keyword()) :: :ok | {:error, term()}
  def set_pinned_staging(opts \\ []) when is_list(opts) do
    opts =
      Keyword.validate!(opts,
        device_id: 0,
        pinned_staging_threshold: :unset,
        pinned_staging_chunk_bytes: :unset
      )

    threshold =
      case Keyword.fetch!(opts, :pinned_staging_threshold) do
        :unset ->
          -1

        v when is_integer(v) and v >= 0 and v <= 0x7FFF_FFFF_FFFF_FFFF ->
          v

        other ->
          raise ArgumentError,
                "invalid :pinned_staging_threshold: #{inspect(other)}, " <>
                  "expected an integer in 0..#{0x7FFF_FFFF_FFFF_FFFF}"
      end

    chunk =
      case Keyword.fetch!(opts, :pinned_staging_chunk_bytes) do
        :unset ->
          -1

        v when is_integer(v) and v >= 4_096 and v <= 67_108_864 ->
          v

        other ->
          raise ArgumentError,
                "invalid :pinned_staging_chunk_bytes: #{inspect(other)}, expected an integer in 4096..67108864"
      end

    ctx_opts =
      [device_id: Keyword.fetch!(opts, :device_id)]
      |> maybe_put_setter_opt(:pinned_staging_threshold, threshold)
      |> maybe_put_setter_opt(:pinned_staging_chunk_bytes, chunk)

    with {:ok, ctx} <- context_for_setter(ctx_opts) do
      NIF.gpu_set_pinned_staging(ctx, threshold, chunk)
    end
  end

  defp maybe_put_setter_opt(opts, _key, -1), do: opts
  defp maybe_put_setter_opt(opts, key, val), do: Keyword.put(opts, key, val)

  @doc """
  Runs `fun` inside a linked ephemeral BEAM process and returns its result.

  GPU tensor handles copy across the process boundary in O(1) without copying GPU memory,
  while every unreachable intermediate buffer is retired immediately when `fun` exits (and
  reclaimed on the next GPU operation or `free_pooled_memory/1`).
  """
  @spec isolated((-> result)) :: result when result: var
  def isolated(fun) when is_function(fun, 0) do
    %Task{pid: pid, ref: ref} =
      Task.async(fn ->
        try do
          {:ok, fun.()}
        catch
          kind, reason -> {:raised, kind, reason, __STACKTRACE__}
        end
      end)

    result =
      receive do
        {^ref, value} ->
          receive do
            {:DOWN, ^ref, :process, ^pid, _reason} -> :ok
          end

          receive do
            {:EXIT, ^pid, :normal} -> :ok
          after
            0 -> :ok
          end

          value

        {:DOWN, ^ref, :process, ^pid, reason} ->
          receive do
            {:EXIT, ^pid, ^reason} -> :ok
          after
            0 -> :ok
          end

          exit(reason)
      end

    case result do
      {:ok, value} -> value
      {:raised, kind, reason, stack} -> :erlang.raise(kind, reason, stack)
    end
  end

  ## Internal Runtime, Buffer & Kernel Primitives

  @doc false
  @spec runtime_handle(keyword()) :: {:ok, reference()} | {:error, String.t()}
  def runtime_handle(opts \\ []) do
    Coordinator.fetch_or_store({__MODULE__, :runtime_handle}, fn ->
      rt_opts = runtime_compile_opts(opts)
      rt_src = runtime_source(opts)

      with {:ok, build} <- Toolchain.compile_shared_lib(rt_src, rt_opts),
           {:ok, rt_ref, _loaded} <-
             Toolchain.load_with_private_fallback(
               build,
               rt_src,
               rt_opts,
               &NIF.runtime_open/1
             ) do
        {:store, {:ok, rt_ref}}
      else
        error -> {:skip, error}
      end
    end)
  end

  @doc false
  @spec cpu_runtime_handle(keyword()) :: {:ok, reference()} | {:error, String.t()}
  def cpu_runtime_handle(opts \\ []) do
    Coordinator.fetch_or_store({__MODULE__, :cpu_runtime_handle}, fn ->
      case Coordinator.runtime_get({__MODULE__, :runtime_handle}) do
        {:ok, {:ok, rt_ref}} ->
          {:store, {:ok, rt_ref}}

        _ ->
          rt_opts = cpu_runtime_compile_opts(opts)
          rt_src = runtime_source(opts)

          case maybe_load_precompiled_cpu_runtime(rt_src, rt_opts, opts) do
            {:ok, rt_ref} ->
              {:store, {:ok, rt_ref}}

            {:error, reason} ->
              {:skip, {:error, reason}}

            :miss ->
              with {:ok, build} <- Toolchain.compile_shared_lib(rt_src, rt_opts),
                   {:ok, rt_ref, _loaded} <-
                     Toolchain.load_with_private_fallback(
                       build,
                       rt_src,
                       rt_opts,
                       &NIF.runtime_open/1
                     ) do
                {:store, {:ok, rt_ref}}
              else
                error -> {:skip, error}
              end
          end
      end
    end)
  end

  defp maybe_load_precompiled_cpu_runtime(rt_src, rt_opts, opts) do
    if Toolchain.precompiled_dir(opts) == nil do
      :miss
    else
      case Toolchain.lookup_precompiled(:cpu, rt_src, rt_opts) do
        {:ok, build} ->
          case Toolchain.load_with_private_fallback(build, rt_src, rt_opts, &NIF.runtime_open/1) do
            {:ok, rt_ref, _loaded} -> {:ok, rt_ref}
            error -> error
          end

        {:error, reason} ->
          {:error, reason}

        :miss ->
          gpu_rt_opts = runtime_compile_opts(opts)

          case Toolchain.lookup_precompiled(:gpu, rt_src, gpu_rt_opts) do
            {:ok, _gpu_build} -> runtime_handle(opts)
            {:error, reason} -> {:error, reason}
            :miss -> :miss
          end
      end
    end
  end

  @doc false
  @spec cpu_context(keyword()) :: {:ok, reference()} | {:error, String.t()}
  def cpu_context(opts \\ []) do
    Coordinator.fetch_or_store({__MODULE__, :singleton_cpu_ctx}, fn ->
      with {:ok, rt} <- cpu_runtime_handle(opts),
           {:ok, ctx_ref} <- NIF.cpu_init_runtime(rt, Hardware.cpu_affinity_bin(opts)) do
        {:store, {:ok, ctx_ref}}
      else
        error -> {:skip, error}
      end
    end)
  end

  @doc false
  @spec context(keyword()) :: {:ok, reference()} | {:error, String.t()}
  def context(opts \\ []) do
    with {:ok, ctx_ref, _api} <- context_with_api(opts) do
      {:ok, ctx_ref}
    end
  end

  defp context_for_setter(opts) do
    context(opts)
  end

  defp validate_explicit_memory_policy_opts!(opts) do
    for key <- [:gpu_memory_limit, :gpu_cache_limit, :pinned_staging_threshold] do
      if Keyword.has_key?(opts, key) do
        case Keyword.get(opts, key) do
          v when v in [nil, ""] -> :ok
          other -> validate_optional_non_neg_int_value!(other, key)
        end
      end
    end

    if Keyword.has_key?(opts, :pinned_staging_chunk_bytes) do
      case Keyword.get(opts, :pinned_staging_chunk_bytes) do
        v when v in [nil, ""] ->
          :ok

        other ->
          chunk = validate_optional_non_neg_int_value!(other, :pinned_staging_chunk_bytes)

          if chunk != -1 and (chunk < 4_096 or chunk > 67_108_864) do
            raise ArgumentError,
                  "invalid :pinned_staging_chunk_bytes: #{inspect(chunk)}, expected an integer in 4096..67108864"
          end
      end
    end

    :ok
  end

  defp check_memory_mode_compat(device_id, memory_mode, ctx_ref, host_wrap?, api) do
    cond do
      memory_mode == :discrete and host_wrap? ->
        {:error,
         "GPU context for device_id=#{device_id} is already initialized in unified memory mode"}

      memory_mode == :unified and not host_wrap? ->
        {:error,
         "GPU context for device_id=#{device_id} is already initialized in discrete memory mode"}

      true ->
        {:ok, ctx_ref, api}
    end
  end

  defp context_with_api(opts) do
    device_id = device_id_from_opts!(opts)
    memory_mode = resolve_memory_mode(opts)
    validate_explicit_memory_policy_opts!(opts)

    case Coordinator.fetch_or_store({__MODULE__, :ctx, device_id}, fn ->
           policy_key = {__MODULE__, :policy_initialized, device_id}
           policy_initialized? = :persistent_term.get(policy_key, false)

           # Validate init-only env policy before creating a fresh C context, but skip it
           # once initialized so Coordinator-restart `:existing` recovery is never blocked.
           memory_policy =
             if policy_initialized? do
               nil
             else
               parse_default_memory_policy!(opts)
             end

           with {:ok, rt} <- runtime_handle(opts),
                nif_mode =
                  if(memory_mode == :auto,
                    do: Hardware.resolve_auto_gpu_memory_mode(rt, device_id),
                    else: memory_mode
                  ),
                {:ok, ctx_ref, status} <- NIF.gpu_init_runtime(rt, device_id, nif_mode) do
             unless policy_initialized? do
               :persistent_term.put(policy_key, true)
             end

             info = NIF.gpu_memory_info(ctx_ref)

             # Apply default memory limits ONLY when the C context is newly created.
             # On Coordinator restart (`:existing`), preserve any user-configured limits.
             if status == :created do
               policy = memory_policy || parse_default_memory_policy!(opts)
               apply_default_memory_policy(ctx_ref, info, policy)
             end

             api =
               case info do
                 %{device_api: dev_api} when is_binary(dev_api) -> dev_api
                 _ -> nil
               end

             if is_binary(api) and api != "" do
               Coordinator.runtime_put({__MODULE__, :device_api, device_id}, api)
             end

             host_wrap? =
               case info do
                 %{host_wrap: hw} when is_boolean(hw) -> hw
                 %{device_api: "metal", unified_memory: u} when is_boolean(u) -> u
                 _ -> NIF.gpu_supports_host_wrap(ctx_ref)
               end

             {:store, {:ok, ctx_ref, host_wrap?, api}}
           else
             error -> {:skip, error}
           end
         end) do
      {:ok, ctx_ref, host_wrap?, api} ->
        check_memory_mode_compat(device_id, memory_mode, ctx_ref, host_wrap?, api)

      error ->
        error
    end
  end

  @doc false
  @spec context!(keyword()) :: reference()
  def context!(opts \\ []) do
    case context(opts) do
      {:ok, ref} ->
        ref

      {:error, reason} ->
        raise RuntimeError, "failed to initialize GPU context: #{inspect(reason)}"
    end
  end

  @doc false
  @spec from_binary(binary(), keyword()) :: {:ok, reference()} | {:error, term()}
  def from_binary(bin, opts \\ []) when is_binary(bin) do
    alloc_mode = Keyword.get(opts, :alloc_mode, :default)

    unless alloc_mode in [:default, :persistent_weight] do
      raise ArgumentError,
            "invalid :alloc_mode #{inspect(alloc_mode)}, expected :default or :persistent_weight"
    end

    with {:ok, ctx} <- context(opts) do
      case alloc_mode do
        :default ->
          with_oom_recovery(ctx, fn -> NIF.gpu_from_binary(ctx, bin) end)

        :persistent_weight ->
          with_oom_recovery(ctx, fn -> NIF.gpu_from_binary_persistent(ctx, bin) end)
      end
    end
  end

  @doc false
  @spec buf_from_file_ranges(non_neg_integer(), [NIF.file_range()], keyword()) ::
          {:ok, reference()} | {:error, term()}
  def buf_from_file_ranges(total_bytes, ranges, opts \\ [])
      when is_integer(total_bytes) and total_bytes >= 0 and is_list(ranges) and is_list(opts) do
    alloc_mode = Keyword.get(opts, :alloc_mode, :persistent_weight)

    unless alloc_mode in [:persistent_weight, :default] do
      raise ArgumentError,
            "invalid :alloc_mode #{inspect(alloc_mode)}, expected :persistent_weight or :default"
    end

    with {:ok, ctx} <- context(opts) do
      with_oom_recovery(ctx, fn ->
        NIF.gpu_buf_from_file_ranges(ctx, total_bytes, ranges, alloc_mode)
      end)
    end
  end

  @doc """
  Streams one or more contiguous or strided file ranges directly into page-aligned
  GPU storage and returns an `Nx.Tensor` backed by `DarkFlameMaster.Backend`.

  Each range entry is either:

    * `{path, file_offset, dst_offset, byte_len}` for a contiguous slice, or
    * `{path, file_offset, dst_offset, row_bytes, dst_stride, row_count}` for a
      strided multi-row scatter (e.g. rank-3 axis-1 weight concatenation).

  Symlinks and non-regular files are rejected by the NIF; callers reading through
  symlinked checkpoint directories must resolve canonical regular file paths first.
  """
  @spec from_file_ranges(Nx.Type.t(), tuple(), [NIF.file_range()], keyword()) ::
          {:ok, Nx.Tensor.t()} | {:error, term()}
  def from_file_ranges(type, shape, ranges, opts \\ [])
      when is_tuple(shape) and is_list(ranges) and is_list(opts) do
    norm_type = Nx.Type.normalize!(type)
    Types.validate_target_type!(norm_type, :gpu)

    dims = Tuple.to_list(shape)

    unless Enum.all?(dims, &(is_integer(&1) and &1 >= 0)) do
      raise ArgumentError,
            "invalid shape #{inspect(shape)}, expected a tuple of non-negative integers"
    end

    names =
      case Keyword.get(opts, :names) do
        nil ->
          List.duplicate(nil, tuple_size(shape))

        list when is_list(list) and length(list) == tuple_size(shape) ->
          list

        other ->
          raise ArgumentError,
                "invalid :names #{inspect(other)}, expected a list of length #{tuple_size(shape)}"
      end

    device_id = device_id_from_opts!(opts)
    elem_count = Enum.reduce(dims, 1, &*/2)
    total_bytes = elem_count * Types.byte_width(norm_type)

    with {:ok, ref} <- buf_from_file_ranges(total_bytes, ranges, opts) do
      backend_data =
        struct!(DarkFlameMaster.Backend, ref: ref, device: :gpu, device_id: device_id)

      {:ok,
       %Nx.Tensor{
         type: norm_type,
         shape: shape,
         names: names,
         data: backend_data,
         donatable?: false
       }}
    end
  end

  @doc """
  Same as `from_file_ranges/4`, raising on failure.
  """
  @spec from_file_ranges!(Nx.Type.t(), tuple(), [NIF.file_range()], keyword()) :: Nx.Tensor.t()
  def from_file_ranges!(type, shape, ranges, opts \\ []) do
    case from_file_ranges(type, shape, ranges, opts) do
      {:ok, tensor} ->
        tensor

      {:error, %OutOfMemoryError{} = err} ->
        raise err

      {:error, reason} ->
        raise RuntimeError, "GPU file-range load failed: #{inspect(reason)}"
    end
  end

  @doc false
  @spec to_binary(reference(), :all | non_neg_integer()) :: {:ok, binary()} | {:error, term()}
  def to_binary(buf_ref, byte_limit \\ :all) when is_reference(buf_ref) do
    NIF.gpu_to_binary(buf_ref, byte_limit)
  end

  @doc false
  @spec alias(reference()) :: {:ok, reference()} | {:error, term()}
  def alias(buf_ref) when is_reference(buf_ref) do
    NIF.gpu_alias(buf_ref)
  end

  @doc false
  @spec deallocate(reference()) :: :ok | :already_deallocated
  def deallocate(buf_ref) when is_reference(buf_ref) do
    NIF.gpu_deallocate(buf_ref)
  end

  @doc false
  @spec unified_memory?(keyword()) :: {:ok, boolean()} | {:error, term()}
  def unified_memory?(opts \\ []) do
    with {:ok, ctx} <- context(opts) do
      {:ok, NIF.gpu_is_unified(ctx)}
    end
  end

  @doc false
  @spec host_wrap?(keyword()) :: {:ok, boolean()} | {:error, term()}
  def host_wrap?(opts \\ []) do
    with {:ok, ctx} <- context(opts) do
      {:ok, NIF.gpu_supports_host_wrap(ctx)}
    end
  end

  @doc false
  @spec to_pointer(reference(), keyword()) ::
          {:ok, non_neg_integer(), non_neg_integer()} | {:error, term()}
  def to_pointer(buf_ref, opts \\ []) when is_reference(buf_ref) do
    sync? = Keyword.get(opts, :sync, true)
    NIF.gpu_to_pointer(buf_ref, sync?)
  end

  @doc false
  @spec from_pointer(non_neg_integer(), non_neg_integer(), keyword()) ::
          {:ok, reference()} | {:error, term()}
  def from_pointer(addr, nbytes, opts \\ [])
      when is_integer(addr) and addr >= 0 and is_integer(nbytes) and nbytes >= 0 do
    writable? = Keyword.get(opts, :writable, false)
    copy_if_unaligned? = Keyword.get(opts, :copy_if_unaligned, false)

    with {:ok, ctx} <- context(opts) do
      with_oom_recovery(ctx, fn ->
        NIF.gpu_from_pointer(ctx, addr, nbytes, writable?, copy_if_unaligned?)
      end)
    end
  end

  @doc false
  @spec from_dlpack(reference() | non_neg_integer(), keyword()) ::
          {:ok, reference(), tuple(), non_neg_integer(), non_neg_integer()} | {:error, term()}
  def from_dlpack(cap_or_ptr, opts \\ []) do
    versioned? = Keyword.get(opts, :versioned, false)
    copy_if_unaligned? = Keyword.get(opts, :copy_if_unaligned, false)
    copy_if_host? = Keyword.get(opts, :copy_if_host, false)

    with {:ok, ctx} <- context(opts) do
      with_oom_recovery(ctx, fn ->
        NIF.dlpack_import_gpu(ctx, cap_or_ptr, versioned?, copy_if_unaligned?, copy_if_host?)
      end)
    end
  end

  @doc """
  Returns runtime capability and telemetry info for the native Apple Metal 4 bridge.
  """
  @spec metal4_bridge_info() :: map()
  def metal4_bridge_info do
    NIF.gpu_metal4_bridge_info()
  end

  @doc """
  Recovers a faulted native Apple Metal 4 stream after synchronizing any in-flight work.
  Previously faulted buffer outputs remain permanently unreadable while new work can resume.
  """
  @spec reset_metal4_stream(keyword()) :: :ok | {:error, term()}
  def reset_metal4_stream(opts \\ []) when is_list(opts) do
    stream_idx = Keyword.get(opts, :stream_idx, 0)

    with {:ok, ctx} <- context(opts) do
      NIF.gpu_reset_metal4_stream(ctx, stream_idx)
    end
  end

  @doc """
  Creates a reusable cross-thread CPU/GPU shared event (`MTLSharedEvent` on
  Apple Metal 4/3, software fallback elsewhere) for asynchronous I/O overlap.
  """
  @spec create_event(keyword()) :: {:ok, reference()} | {:error, term()}
  def create_event(opts \\ []) when is_list(opts) do
    with {:ok, ctx} <- context(opts) do
      NIF.gpu_event_create(ctx)
    end
  end

  @doc """
  Signals `event` from the host CPU to `value`, waking any GPU stream waiting
  on `value` or lower.
  """
  @spec signal_event(reference(), non_neg_integer()) :: :ok
  def signal_event(event, value)
      when is_reference(event) and is_integer(value) and value >= 0 do
    NIF.gpu_event_signal(event, value)
  end

  @doc """
  Returns the current signaled value of `event`.
  """
  @spec event_value(reference()) :: non_neg_integer()
  def event_value(event) when is_reference(event) do
    NIF.gpu_event_value(event)
  end

  @doc """
  Flushes any open work on the target stream and schedules a GPU-side wait on
  `event` reaching `value` before subsequent dispatches execute on that stream.
  """
  @spec stream_wait_event(reference(), non_neg_integer(), keyword()) :: :ok | {:error, term()}
  def stream_wait_event(event, value, opts \\ [])
      when is_reference(event) and is_integer(value) and value >= 0 and is_list(opts) do
    stream_idx = Keyword.get(opts, :stream_idx, 0)

    with {:ok, ctx} <- context(opts) do
      NIF.gpu_stream_wait_event(ctx, event, value, stream_idx)
    end
  end

  @doc false
  @spec jit_compile(
          reference(),
          binary(),
          {binary(), binary() | nil},
          binary(),
          nil | {binary(), binary()} | {binary() | nil, binary(), binary()}
        ) :: {:ok, reference(), map()} | {:error, term()}
  def jit_compile(ctx, source_bin, entries, desc_bin, archive_paths \\ nil)
      when is_reference(ctx) and is_binary(source_bin) and is_tuple(entries) and
             is_binary(desc_bin) do
    NIF.gpu_jit_compile(ctx, source_bin, entries, desc_bin, archive_paths)
  end

  @doc false
  @spec exec_metal4(
          reference(),
          binary(),
          [reference() | binary()],
          [non_neg_integer()],
          non_neg_integer(),
          :device | :device_async | :host,
          [integer()],
          non_neg_integer(),
          [reference()]
        ) :: {:ok, [reference() | binary()]} | {:error, term()}
  def exec_metal4(
        ctx,
        plan_bin,
        inputs,
        out_sizes,
        scratch_bytes,
        mode,
        donations \\ [],
        stream_idx \\ 0,
        jit_refs \\ []
      )
      when is_binary(plan_bin) and mode in [:device, :device_async, :host] and is_list(donations) and
             is_integer(stream_idx) and stream_idx >= 0 and is_list(jit_refs) do
    with_oom_recovery(ctx, fn ->
      NIF.gpu_exec_metal4(
        ctx,
        plan_bin,
        inputs,
        out_sizes,
        scratch_bytes,
        mode,
        donations,
        stream_idx,
        jit_refs
      )
    end)
  end

  @doc false
  @spec invoke(
          reference(),
          reference(),
          [reference() | binary() | {:scalar, non_neg_integer()}],
          [non_neg_integer()],
          non_neg_integer(),
          tuple(),
          :device | :device_async | :host,
          [integer()],
          non_neg_integer()
        ) :: {:ok, [reference() | binary()]} | {:error, term()}
  def invoke(
        ctx,
        kernel_ref,
        inputs,
        out_sizes,
        scratch_bytes,
        dims_tuple,
        mode,
        donations \\ [],
        stream_idx \\ 0
      )
      when mode in [:device, :device_async, :host] and is_list(donations) and
             is_integer(stream_idx) and stream_idx >= 0 do
    with_oom_recovery(ctx, fn ->
      NIF.gpu_invoke(
        kernel_ref,
        inputs,
        out_sizes,
        scratch_bytes,
        dims_tuple,
        mode,
        donations,
        stream_idx
      )
    end)
  end

  @doc false
  @spec compile_kernel(String.t(), keyword()) ::
          {:ok,
           %{
             ctx: reference(),
             ref: reference(),
             device_id: non_neg_integer(),
             path: String.t(),
             hash: String.t(),
             cached: boolean()
           }}
          | {:error, term()}
  def compile_kernel(source, opts \\ []) when is_binary(source) do
    force? = Keyword.get(opts, :force, false)
    cache_in_ets? = Keyword.get(opts, :cache_in_ets, true)
    aot_ctx = Keyword.get(opts, :aot_build)
    device_id = device_id_from_opts!(opts)

    src_hash = :crypto.hash(:sha256, source)
    fast_key = {:loaded_gpu_kernel_src, device_id, src_hash, Toolchain.compile_opts_key(opts)}

    case {force? or is_map(aot_ctx), Coordinator.cache_get(fast_key)} do
      {false, {:ok, %{ref: ref} = entry}} when is_reference(ref) ->
        with {:ok, _ctx, _api} <- context_with_api(opts) do
          {:ok, %{entry | cached: true}}
        end

      _ ->
        compile_opts = Keyword.put(opts, :device, :gpu)

        with {:ok, ctx, api} <- context_with_api(opts) do
          # On AMD ROCm/HIP, spawning `mojo` while async GPU work is queued can corrupt /dev/kfd.
          if api == "hip" or
               Coordinator.runtime_get({__MODULE__, :device_api, device_id}) == {:ok, "hip"} do
            _ = NIF.gpu_sync(ctx)
          end

          with {:ok, build} <- Toolchain.compile_shared_lib(source, compile_opts) do
            if not cache_in_ets? do
              case Toolchain.load_with_private_fallback(
                     build,
                     source,
                     compile_opts,
                     &NIF.gpu_load_kernel(ctx, &1)
                   ) do
                {:ok, kref, loaded} ->
                  {:ok,
                   %{
                     ctx: ctx,
                     ref: kref,
                     device_id: device_id,
                     path: loaded.path,
                     hash: loaded.hash,
                     cached: loaded.cached
                   }}

                {:error, reason} ->
                  {:error, reason}
              end
            else
              path_key = {:loaded_gpu_kernel, device_id, build.path}

              load_fn = fn ->
                case Toolchain.load_with_private_fallback(
                       build,
                       source,
                       compile_opts,
                       &NIF.gpu_load_kernel(ctx, &1)
                     ) do
                  {:ok, kref, loaded} ->
                    entry = %{
                      ctx: ctx,
                      ref: kref,
                      device_id: device_id,
                      path: loaded.path,
                      hash: loaded.hash,
                      cached: loaded.cached
                    }

                    Coordinator.cache_put(fast_key, entry)

                    if loaded.path != build.path do
                      Coordinator.cache_put({:loaded_gpu_kernel, device_id, loaded.path}, entry)
                    end

                    {:store, {:ok, entry}}

                  {:error, reason} ->
                    {:skip, {:error, reason}}
                end
              end

              if force? do
                Coordinator.cache_force_refresh(path_key, load_fn)
              else
                case Coordinator.cache_fetch_or_store(path_key, load_fn) do
                  {:ok, entry} ->
                    Coordinator.cache_put(fast_key, entry)
                    {:ok, entry}

                  {:error, reason} ->
                    {:error, reason}
                end
              end
            end
          end
        end
    end
  end

  @doc false
  @spec precompile_runtime(keyword()) ::
          {:ok,
           %{
             path: String.t(),
             cached: boolean(),
             hash: String.t(),
             source_path: String.t() | nil
           }}
          | {:error, String.t()}
  def precompile_runtime(opts \\ []) do
    compile_runtime_lib(opts)
  end

  @doc false
  @spec precompile_cpu_runtime(keyword()) ::
          {:ok,
           %{
             path: String.t(),
             cached: boolean(),
             hash: String.t(),
             source_path: String.t() | nil
           }}
          | {:error, String.t()}
  def precompile_cpu_runtime(opts \\ []) do
    Toolchain.compile_shared_lib(runtime_source(opts), cpu_runtime_compile_opts(opts))
  end

  @doc false
  @spec validate_memory_opts!(keyword(), boolean()) :: :auto | :discrete | :unified
  def validate_memory_opts!(opts, include_env? \\ true) when is_list(opts) do
    mode =
      cond do
        include_env? ->
          resolve_memory_mode(opts)

        Keyword.has_key?(opts, :gpu_memory_mode) ->
          case Keyword.get(opts, :gpu_memory_mode) do
            v when v in [nil, ""] -> :auto
            other -> validate_memory_mode_value!(other)
          end

        true ->
          :auto
      end

    check_init_env? = include_env? and not policy_initialized_for_opts?(opts)

    if check_init_env? do
      _ = parse_optional_non_neg_int(opts, :gpu_memory_limit, "DFM_GPU_MEMORY_LIMIT")
      _ = parse_optional_non_neg_int(opts, :gpu_cache_limit, "DFM_GPU_CACHE_LIMIT")
    else
      if Keyword.has_key?(opts, :gpu_memory_limit) do
        case Keyword.get(opts, :gpu_memory_limit) do
          v when v in [nil, ""] -> :ok
          other -> validate_optional_non_neg_int_value!(other, :gpu_memory_limit)
        end
      end

      if Keyword.has_key?(opts, :gpu_cache_limit) do
        case Keyword.get(opts, :gpu_cache_limit) do
          v when v in [nil, ""] -> :ok
          other -> validate_optional_non_neg_int_value!(other, :gpu_cache_limit)
        end
      end
    end

    mode
  end

  defp policy_initialized_for_opts?(opts) do
    case Keyword.get(opts, :device_id, 0) do
      device_id when is_integer(device_id) and device_id >= 0 ->
        :persistent_term.get({__MODULE__, :policy_initialized, device_id}, false)

      _ ->
        false
    end
  end

  ## Private Helpers

  defp resolve_memory_mode(opts) do
    opts
    |> Toolchain.config_value(:gpu_memory_mode, "DFM_GPU_MEMORY_MODE", :auto)
    |> validate_memory_mode_value!()
  end

  defp validate_memory_mode_value!(mode) when mode in [:discrete, "discrete"], do: :discrete
  defp validate_memory_mode_value!(mode) when mode in [:unified, "unified"], do: :unified
  defp validate_memory_mode_value!(mode) when mode in [:auto, "auto"], do: :auto

  defp validate_memory_mode_value!(other) do
    raise ArgumentError,
          "invalid :gpu_memory_mode: #{inspect(other)}, expected :auto, :discrete, or :unified"
  end

  defp parse_default_memory_policy!(opts) do
    mem_limit = parse_optional_non_neg_int(opts, :gpu_memory_limit, "DFM_GPU_MEMORY_LIMIT")
    cache_limit = parse_optional_non_neg_int(opts, :gpu_cache_limit, "DFM_GPU_CACHE_LIMIT")

    thresh =
      parse_optional_non_neg_int(opts, :pinned_staging_threshold, "DFM_PINNED_STAGING_THRESHOLD")

    chunk =
      parse_optional_non_neg_int(
        opts,
        :pinned_staging_chunk_bytes,
        "DFM_PINNED_STAGING_CHUNK_BYTES"
      )

    if chunk != -1 and (chunk < 4_096 or chunk > 67_108_864) do
      raise ArgumentError,
            "invalid :pinned_staging_chunk_bytes: #{inspect(chunk)}, expected an integer in 4096..67108864"
    end

    {mem_limit, cache_limit, thresh, chunk}
  end

  defp apply_default_memory_policy(ctx_ref, info, {raw_mem_limit, raw_cache_limit, thresh, chunk}) do
    mem_limit =
      case raw_mem_limit do
        v when v >= 0 ->
          v

        _ ->
          if is_map(info) and info.device_total > 0 do
            pct = if info.unified_memory, do: 70, else: 85
            div(info.device_total * pct, 100)
          else
            0
          end
      end

    cache_limit =
      case raw_cache_limit do
        v when v >= 0 ->
          v

        _ ->
          default_cache_limit_bytes(mem_limit)
      end

    NIF.gpu_set_limits(ctx_ref, mem_limit, cache_limit)

    if thresh != -1 or chunk != -1 do
      NIF.gpu_set_pinned_staging(ctx_ref, thresh, chunk)
    end
  end

  @doc false
  @spec default_cache_limit_bytes(non_neg_integer()) :: non_neg_integer()
  def default_cache_limit_bytes(mem_limit) when is_integer(mem_limit) and mem_limit > 0 do
    min(div(mem_limit, 8), @max_default_cache_bytes)
  end

  def default_cache_limit_bytes(_), do: @default_fallback_cache_bytes

  defp parse_optional_non_neg_int(opts, key, env_var) do
    opts
    |> Toolchain.config_value(key, env_var, nil)
    |> validate_optional_non_neg_int_value!(key)
  end

  defp validate_optional_non_neg_int_value!(nil, _key), do: -1

  defp validate_optional_non_neg_int_value!(v, _key)
       when is_integer(v) and v >= 0 and v <= 0x7FFF_FFFF_FFFF_FFFF do
    v
  end

  defp validate_optional_non_neg_int_value!(s, key) when is_binary(s) do
    case Integer.parse(String.trim(s)) do
      {v, ""} when v >= 0 and v <= 0x7FFF_FFFF_FFFF_FFFF ->
        v

      _ ->
        raise ArgumentError, "invalid #{key}: #{inspect(s)}, expected a non-negative integer"
    end
  end

  @doc false
  defp validate_optional_non_neg_int_value!(other, key) do
    raise ArgumentError, "invalid #{key}: #{inspect(other)}, expected a non-negative integer"
  end

  @doc """
  Touches one byte per 16 KiB Apple Silicon GPU page across the provided GPU buffers,
  tensors, or quantized weights via `dfm_m4_prefault_pages` so XNU/AGX GPU IOPT page
  tables are wired once at load time instead of stalling Request #1.

  Zero-length, CPU-backed, discrete/private, and non-Metal-4 buffers are skipped
  gracefully without error.
  """
  @spec prefault_buffers([term()], keyword()) ::
          {:ok,
           %{
             buffers: non_neg_integer(),
             pages: non_neg_integer(),
             bytes: non_neg_integer(),
             skipped: non_neg_integer()
           }}
          | {:error, term()}
  def prefault_buffers(items, opts \\ []) when is_list(items) and is_list(opts) do
    device_id = device_id_from_opts!(opts)
    stream_idx = Keyword.get(opts, :stream_idx, 0)

    unless is_integer(stream_idx) and stream_idx >= 0 do
      raise ArgumentError,
            "invalid :stream_idx option: #{inspect(stream_idx)}, expected a non-negative integer"
    end

    case collect_prefault_refs(items, device_id, [], 0) do
      {:error, _} = err ->
        err

      {:ok, refs_rev, skipped} ->
        refs = refs_rev |> Enum.reverse() |> Enum.uniq()

        if refs == [] do
          {:ok, %{buffers: 0, pages: 0, bytes: 0, skipped: skipped}}
        else
          with {:ok, ctx} <- context(opts),
               {:ok, stats} <- NIF.gpu_prefault_buffers(ctx, refs, stream_idx) do
            {:ok, %{stats | skipped: stats.skipped + skipped}}
          end
        end
    end
  end

  defp collect_prefault_refs([], _device_id, refs_acc, skipped),
    do: {:ok, refs_acc, skipped}

  defp collect_prefault_refs([item | rest], device_id, refs_acc, skipped) do
    case extract_prefault_item(item, device_id, refs_acc, skipped) do
      {:ok, refs_next, skipped_next} ->
        collect_prefault_refs(rest, device_id, refs_next, skipped_next)

      {:error, _} = err ->
        err
    end
  end

  defp extract_prefault_item(nil, _device_id, refs, skipped), do: {:ok, refs, skipped + 1}

  defp extract_prefault_item(ref, _device_id, refs, skipped) when is_reference(ref),
    do: {:ok, [ref | refs], skipped}

  defp extract_prefault_item(
         %Nx.Tensor{data: %DarkFlameMaster.Backend{device: :gpu, device_id: dev_id, ref: ref}},
         device_id,
         refs,
         skipped
       )
       when is_reference(ref) do
    if dev_id == device_id do
      {:ok, [ref | refs], skipped}
    else
      {:error, :device_mismatch}
    end
  end

  defp extract_prefault_item(%Nx.Tensor{}, _device_id, refs, skipped),
    do: {:ok, refs, skipped + 1}

  defp extract_prefault_item(%Nx.Pointer{}, _device_id, refs, skipped),
    do: {:ok, refs, skipped + 1}

  defp extract_prefault_item(ptr, _device_id, refs, skipped) when is_integer(ptr),
    do: {:ok, refs, skipped + 1}

  defp extract_prefault_item(%DarkFlameMaster.QuantizedWeight{} = qw, device_id, refs, skipped) do
    items = [qw.packed, qw.scales | if(qw.biases != nil, do: [qw.biases], else: [])]
    collect_prefault_refs(items, device_id, refs, skipped)
  end

  defp extract_prefault_item(
         %DarkFlameMaster.Quantization.Q2Shortlist{w2: w2, sb2: sb2},
         device_id,
         refs,
         skipped
       ) do
    collect_prefault_refs([w2, sb2], device_id, refs, skipped)
  end

  defp extract_prefault_item(list, device_id, refs, skipped) when is_list(list),
    do: collect_prefault_refs(list, device_id, refs, skipped)

  defp extract_prefault_item(tuple, device_id, refs, skipped) when is_tuple(tuple),
    do: collect_prefault_refs(Tuple.to_list(tuple), device_id, refs, skipped)

  defp extract_prefault_item(%{} = map, device_id, refs, skipped) when not is_struct(map),
    do: collect_prefault_refs(Map.values(map), device_id, refs, skipped)

  defp extract_prefault_item(_other, _device_id, refs, skipped),
    do: {:ok, refs, skipped + 1}

  defp device_id_from_opts!(opts) do
    device_id = Keyword.get(opts, :device_id, 0)

    unless is_integer(device_id) and device_id >= 0 do
      raise ArgumentError,
            "invalid :device_id option: #{inspect(device_id)}, expected a non-negative integer"
    end

    device_id
  end

  defp runtime_compile_opts(opts) do
    opts
    |> Keyword.delete(:source_origins)
    |> Keyword.delete(:device_id)
    |> Keyword.put(:device, :gpu)
  end

  defp cpu_runtime_compile_opts(opts) do
    opts
    |> Keyword.delete(:source_origins)
    |> Keyword.delete(:device_id)
    |> Keyword.put(:device, :cpu)
  end

  defp compile_runtime_lib(opts) do
    Toolchain.compile_shared_lib(runtime_source(opts), runtime_compile_opts(opts))
  end

  defp with_oom_recovery(ctx, op_fun) do
    case op_fun.() do
      {:error, {:oom_hard, needed}} ->
        {:error, OutOfMemoryError.new(needed, NIF.gpu_memory_info(ctx))}

      {:error, {:oom_retry, _needed}} ->
        # First attempt: synchronous caller GC (zero mailbox pollution) + retry.
        :erlang.garbage_collect(self())

        case op_fun.() do
          {:error, {:oom_retry, needed2}} ->
            # Fallback: single-flight disposable cross-process collector with bounded timeout + retry.
            Coordinator.reclaim_oom(ctx, needed2)

            case op_fun.() do
              {:error, {:oom_retry, needed3}} ->
                {:error, OutOfMemoryError.new(needed3, NIF.gpu_memory_info(ctx))}

              {:error, {:oom_hard, needed3}} ->
                {:error, OutOfMemoryError.new(needed3, NIF.gpu_memory_info(ctx))}

              other ->
                other
            end

          {:error, {:oom_hard, needed2}} ->
            {:error, OutOfMemoryError.new(needed2, NIF.gpu_memory_info(ctx))}

          other ->
            other
        end

      other ->
        other
    end
  end
end
