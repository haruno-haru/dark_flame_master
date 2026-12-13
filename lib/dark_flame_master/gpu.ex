defmodule DarkFlameMaster.GPU do
  @moduledoc """
  Manages singleton persistent Mojo CPU and GPU `DeviceContext` runtimes, device-resident GPU
  buffers, VRAM governance and OOM recovery, safe BEAM reclamation helpers, and cached GPU
  kernel instances.
  """

  alias DarkFlameMaster.{Application, Coordinator, NIF, Toolchain}
  alias DarkFlameMaster.GPU.OutOfMemoryError

  defp runtime_source do
    v14? = Toolchain.mojo_v14?()

    cpu_ctx_imports =
      if v14? do
        """
        from std.sys import CompilationTarget
        from std.sys.info import _current_target
        comptime _DfmCpuCtx = DeviceContext[CompilationTarget[_mlir_value=_current_target()]()]
        """
      else
        "comptime _DfmCpuCtx = DeviceContext[]"
      end

    """
    from std.ffi import c_int
    from std.memory import alloc, Layout
    from max.gpu.host import DeviceContext, DeviceBuffer
    #{cpu_ctx_imports}

    @export("dfm_cpu_ctx_create")
    def dfm_cpu_ctx_create() abi("C") -> UInt64:
        try:
            var p = alloc(Layout[_DfmCpuCtx](count=1)).unsafe_leak()
            p.unsafe_write(_DfmCpuCtx(api="cpu"))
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

    @export("dfm_gpu_ctx_create")
    def dfm_gpu_ctx_create() abi("C") -> UInt64:
        try:
            var p = alloc(Layout[DeviceContext[]](count=1)).unsafe_leak()
            p.unsafe_write(DeviceContext())
            return UInt64(Int(p))
        except:
            return UInt64(0)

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
            var p = alloc(Layout[DeviceBuffer[DType.uint8]](count=1)).unsafe_leak()
            p.unsafe_write(ctx[].enqueue_create_buffer[DType.uint8](sz))
            return UInt64(Int(p))
        except:
            return UInt64(0)

    @export("dfm_gpu_buf_wrap_host")
    def dfm_gpu_buf_wrap_host(ctx_addr: UInt64, host_addr: UInt64, nbytes: Int64) abi("C") -> UInt64:
        try:
            var ctx = Pointer[DeviceContext[], MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
            var hptr = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(host_addr))
            var p = alloc(Layout[DeviceBuffer[DType.uint8]](count=1)).unsafe_leak()
            p.unsafe_write(ctx[].wrap_host_memory[DType.uint8](hptr, Int(nbytes)))
            return UInt64(Int(p))
        except:
            return UInt64(0)

    @export("dfm_gpu_buf_from_host")
    def dfm_gpu_buf_from_host(ctx_addr: UInt64, host_addr: UInt64, nbytes: Int64) abi("C") -> UInt64:
        try:
            var ctx = Pointer[DeviceContext[], MutAnyOrigin](unsafe_from_address=Int(ctx_addr))
            var sz = Int(nbytes) if nbytes > 0 else 1
            var p = alloc(Layout[DeviceBuffer[DType.uint8]](count=1)).unsafe_leak()
            p.unsafe_write(ctx[].enqueue_create_buffer[DType.uint8](sz))
            if nbytes > 0:
                var src = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(host_addr))
                var view = DeviceBuffer[DType.uint8](ctx[], p[].unsafe_ptr(), Int(nbytes), owning=False)
                view.enqueue_copy_from(src)
                ctx[].synchronize()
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
    """
  end

  ## Persistent CPU & GPU Contexts

  @doc """
  Returns the singleton persistent Mojo CPU `DeviceContext(api="cpu")` NIF resource.

  Initializing a persistent CPU `DeviceContext` enables cross-platform `linalg.matmul` and
  `batched_matmul` on both Linux (aarch64/x86_64) and macOS when loaded via `dlopen`.
  """
  @spec cpu_context(keyword()) :: {:ok, reference()} | {:error, String.t()}
  def cpu_context(opts \\ []) do
    key = {__MODULE__, :singleton_cpu_ctx}

    case :persistent_term.get(key, nil) do
      ref when is_reference(ref) ->
        {:ok, ref}

      nil ->
        Coordinator.single_flight(key, fn ->
          case :persistent_term.get(key, nil) do
            ref when is_reference(ref) ->
              {:ok, ref}

            nil ->
              with {:ok, build} <- compile_runtime_lib(opts),
                   {:ok, ctx_ref} <- NIF.cpu_init_runtime(build.path) do
                :persistent_term.put(key, ctx_ref)
                {:ok, ctx_ref}
              end
          end
        end)
    end
  end

  @doc """
  Returns the singleton persistent GPU `DeviceContext` NIF resource, compiling and loading the
  Mojo runtime shared library lazily on first use.
  """
  @spec context(keyword()) :: {:ok, reference()} | {:error, String.t()}
  def context(opts \\ []) do
    key = {__MODULE__, :singleton_ctx}

    case :persistent_term.get(key, nil) do
      ref when is_reference(ref) ->
        {:ok, ref}

      nil ->
        Coordinator.single_flight(key, fn ->
          case :persistent_term.get(key, nil) do
            ref when is_reference(ref) ->
              {:ok, ref}

            nil ->
              with {:ok, build} <- compile_runtime_lib(opts),
                   {:ok, ctx_ref} <- NIF.gpu_init_runtime(build.path) do
                :persistent_term.put(key, ctx_ref)
                {:ok, ctx_ref}
              end
          end
        end)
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

  ## Buffer I/O & Execution with Automatic OOM Recovery

  @doc """
  Uploads a host binary into a persistent GPU device buffer, returning its NIF resource reference.
  """
  @spec from_binary(binary(), keyword()) :: {:ok, reference()} | {:error, term()}
  def from_binary(bin, opts \\ []) when is_binary(bin) do
    with {:ok, ctx} <- context(opts) do
      with_oom_recovery(ctx, fn -> NIF.gpu_from_binary(ctx, bin) end)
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
  Explicitly detaches and retires a GPU buffer handle immediately without waiting for BEAM GC.
  Safe even when zero-copy `to_binary/2` binaries or concurrent kernel invocations still pin it.
  """
  @spec deallocate(reference()) :: :ok | :already_deallocated
  def deallocate(buf_ref) when is_reference(buf_ref) do
    NIF.gpu_deallocate(buf_ref)
  end

  @doc """
  Invokes a compiled GPU kernel on device buffers (or mixed device buffers + raw host binaries)
  with automatic BEAM GC OOM recovery.
  """
  @spec invoke_device(
          reference(),
          reference(),
          [reference() | binary()],
          [non_neg_integer()],
          non_neg_integer(),
          tuple(),
          integer()
        ) :: {:ok, [reference()]} | {:error, term()}
  def invoke_device(ctx, kernel_ref, inputs, out_sizes, scratch_bytes, dims_tuple, do_sync) do
    with_oom_recovery(ctx, fn ->
      NIF.gpu_invoke_device(
        ctx,
        kernel_ref,
        inputs,
        out_sizes,
        scratch_bytes,
        dims_tuple,
        do_sync
      )
    end)
  end

  @doc """
  Invokes a compiled GPU kernel on host binaries (host-bridged execution) with automatic
  BEAM GC OOM recovery.
  """
  @spec invoke_host(
          reference(),
          reference(),
          [binary()],
          [non_neg_integer()],
          non_neg_integer(),
          tuple()
        ) :: {:ok, [binary()]} | {:error, term()}
  def invoke_host(ctx, kernel_ref, in_bins, out_sizes, scratch_bytes, dims_tuple) do
    with_oom_recovery(ctx, fn ->
      NIF.gpu_invoke_host(ctx, kernel_ref, in_bins, out_sizes, scratch_bytes, dims_tuple)
    end)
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

  ## VRAM Governance, Telemetry & Safe Deterministic Scope Helpers

  @doc """
  Returns current GPU VRAM accounting and device memory telemetry.
  """
  @spec memory_info(keyword()) :: map()
  def memory_info(opts \\ []) do
    ctx = context!(opts)
    NIF.gpu_memory_info(ctx)
  end

  @doc """
  Synchronizes any pending async GPU work and frees all idle pooled buffers and idle scratch.
  """
  @spec clear_cache(keyword()) :: :ok
  def clear_cache(opts \\ []) do
    ctx = context!(opts)
    NIF.gpu_clear_cache(ctx)
  end

  @doc """
  Resets the tracked peak GPU VRAM watermark to the current live allocation size.
  """
  @spec reset_peak_memory(keyword()) :: :ok
  def reset_peak_memory(opts \\ []) do
    ctx = context!(opts)
    NIF.gpu_reset_peak_memory(ctx)
  end

  @doc """
  Sets the soft GPU VRAM limit in bytes enforced before triggering OOM recovery.
  """
  @spec set_memory_limit(pos_integer(), keyword()) :: :ok
  def set_memory_limit(limit_bytes, opts \\ [])
      when is_integer(limit_bytes) and limit_bytes > 0 do
    ctx = context!(opts)
    NIF.gpu_set_memory_limit(ctx, limit_bytes)
  end

  @doc """
  Sets the maximum idle buffer pool cache size in bytes and trims excess cached buffers.
  """
  @spec set_cache_limit(non_neg_integer(), keyword()) :: :ok
  def set_cache_limit(limit_bytes, opts \\ [])
      when is_integer(limit_bytes) and limit_bytes >= 0 do
    ctx = context!(opts)
    NIF.gpu_set_cache_limit(ctx, limit_bytes)
  end

  @doc """
  Runs `fun` and immediately triggers a full garbage collection on the calling process on exit,
  reclaiming all unreachable intermediate GPU tensors using BEAM's exact root-set tracer.
  """
  @spec with_reclaim((-> result)) :: result when result: var
  def with_reclaim(fun) when is_function(fun, 0) do
    try do
      fun.()
    after
      :erlang.garbage_collect(self())
    end
  end

  @doc """
  Runs `fun` inside a linked ephemeral BEAM process and returns its result.

  GPU tensor handles copy across the process boundary in O(1) without copying GPU memory,
  while every unreachable intermediate buffer dies deterministically the instant `fun` returns
  or raises.
  """
  @spec isolated((-> result)) :: result when result: var
  def isolated(fun) when is_function(fun, 0) do
    parent = self()
    tag = make_ref()

    {pid, mon} =
      spawn_monitor(fn ->
        result =
          try do
            {:ok, fun.()}
          catch
            kind, reason -> {:raised, kind, reason, __STACKTRACE__}
          end

        send(parent, {tag, result})
      end)

    receive do
      {^tag, {:ok, value}} ->
        receive do
          {:DOWN, ^mon, :process, ^pid, _} -> :ok
        after
          1_000 -> Process.demonitor(mon, [:flush])
        end

        value

      {^tag, {:raised, kind, reason, stack}} ->
        receive do
          {:DOWN, ^mon, :process, ^pid, _} -> :ok
        after
          1_000 -> Process.demonitor(mon, [:flush])
        end

        :erlang.raise(kind, reason, stack)

      {:DOWN, ^mon, :process, ^pid, reason} ->
        exit(reason)
    end
  end

  ## Kernel Compilation & Caching

  @doc """
  Compiles and loads a persistent GPU Mojo kernel (with disk + ETS caching).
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

  ## Internal Helpers

  defp compile_runtime_lib(opts) do
    runtime_opts =
      opts
      |> Keyword.delete(:source_origins)
      |> Keyword.put(:target, :gpu)

    Toolchain.compile_shared_lib(runtime_source(), runtime_opts)
  end

  defp with_oom_recovery(ctx, op_fun) do
    case op_fun.() do
      {:error, {:oom_hard, needed}} ->
        {:error, OutOfMemoryError.new(needed, NIF.gpu_memory_info(ctx))}

      {:error, {:oom_retry, _needed}} ->
        # First attempt: synchronous caller GC (zero mailbox pollution) + retry
        :erlang.garbage_collect(self())

        case op_fun.() do
          {:error, {:oom_retry, needed2}} ->
            # Fallback: single-flight disposable cross-process collector (50 ms hard timeout, early-stop) + retry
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
