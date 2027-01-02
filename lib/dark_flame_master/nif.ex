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
  def gpu_device_info(rt_handle, device_id) do
    ref = make_ref()

    case gpu_device_info_async(rt_handle, device_id, ref) do
      :pending ->
        receive do
          {^ref, reply} -> reply
        end

      other ->
        other
    end
  end

  @doc false
  def gpu_device_info_async(_rt_handle, _device_id, _ref),
    do: :erlang.nif_error(:nif_not_loaded)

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

  ## Persistent GPU Runtime, Buffers, Streams & Execution

  @spec gpu_load_kernel(reference(), binary()) ::
          {:ok, reference()}
          | {:error,
             :runtime_not_locked
             | {:foreign_runtime, binary()}
             | {:dlopen_failed, binary()}
             | {:kernel_error, integer()}
             | binary()}
  def gpu_load_kernel(gpu_ctx, path) do
    ref = make_ref()

    case gpu_load_kernel_async(gpu_ctx, path, ref) do
      :pending ->
        receive do
          {^ref, reply} -> reply
        end

      other ->
        other
    end
  end

  @doc false
  def gpu_load_kernel_async(_gpu_ctx, _path, _ref), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_from_binary(reference(), binary()) ::
          {:ok, reference()}
          | {:error,
             {:oom_hard | :oom_retry, non_neg_integer()}
             | {:kernel_error, integer()}
             | binary()}
  def gpu_from_binary(gpu_ctx, binary) do
    ref = make_ref()

    case gpu_from_binary_async(gpu_ctx, binary, ref) do
      :use_dirty_cpu ->
        case gpu_from_binary_dirty_cpu(gpu_ctx, binary, ref) do
          :pending ->
            receive do
              {^ref, reply} -> reply
            end

          other ->
            other
        end

      :pending ->
        receive do
          {^ref, reply} -> reply
        end

      other ->
        other
    end
  end

  @doc false
  def gpu_from_binary_async(_gpu_ctx, _binary, _ref), do: :erlang.nif_error(:nif_not_loaded)

  @doc false
  def gpu_from_binary_dirty_cpu(_gpu_ctx, _binary, _ref), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_from_binary_persistent(reference(), binary()) ::
          {:ok, reference()}
          | {:error,
             {:oom_hard | :oom_retry, non_neg_integer()}
             | {:kernel_error, integer()}
             | binary()}
  def gpu_from_binary_persistent(gpu_ctx, binary) do
    ref = make_ref()

    case gpu_from_binary_persistent_async(gpu_ctx, binary, ref) do
      :use_dirty_cpu ->
        case gpu_from_binary_persistent_dirty_cpu(gpu_ctx, binary, ref) do
          :pending ->
            receive do
              {^ref, reply} -> reply
            end

          other ->
            other
        end

      :pending ->
        receive do
          {^ref, reply} -> reply
        end

      other ->
        other
    end
  end

  @doc false
  def gpu_from_binary_persistent_async(_gpu_ctx, _binary, _ref),
    do: :erlang.nif_error(:nif_not_loaded)

  @doc false
  def gpu_from_binary_persistent_dirty_cpu(_gpu_ctx, _binary, _ref),
    do: :erlang.nif_error(:nif_not_loaded)

  @type file_range ::
          {binary(), non_neg_integer(), non_neg_integer(), non_neg_integer()}
          | {binary(), non_neg_integer(), non_neg_integer(), non_neg_integer(), non_neg_integer(),
             non_neg_integer()}

  @spec gpu_buf_from_file_ranges(
          reference(),
          non_neg_integer(),
          [file_range()],
          :persistent_weight | :default
        ) ::
          {:ok, reference()}
          | {:error,
             {:oom_hard | :oom_retry, non_neg_integer()}
             | :invalid_range
             | :not_regular_file
             | :symlink_not_allowed
             | :unexpected_eof
             | {:errno, integer()}
             | {:kernel_error, integer()}
             | binary()}
  def gpu_buf_from_file_ranges(gpu_ctx, total_bytes, ranges, alloc_mode \\ :persistent_weight) do
    ref = make_ref()

    case gpu_buf_from_file_ranges_dirty_io(gpu_ctx, total_bytes, ranges, alloc_mode, ref) do
      :pending ->
        receive do
          {^ref, reply} -> reply
        end

      other ->
        other
    end
  end

  @doc false
  def gpu_buf_from_file_ranges_dirty_io(_gpu_ctx, _total_bytes, _ranges, _alloc_mode, _ref),
    do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_to_binary(reference(), :all | non_neg_integer()) ::
          {:ok, binary()}
          | {:error, :buffer_deallocated | {:kernel_error, integer()} | binary()}
  def gpu_to_binary(gpu_buf, byte_limit) do
    ref = make_ref()

    case gpu_to_binary_async(gpu_buf, byte_limit, ref) do
      :pending ->
        receive do
          {^ref, reply} -> reply
        end

      other ->
        other
    end
  end

  @doc false
  def gpu_to_binary_async(_gpu_buf, _byte_limit, _ref), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_alias(reference()) ::
          {:ok, reference()} | {:error, :buffer_deallocated | binary()}
  def gpu_alias(_gpu_buf), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_deallocate(reference()) :: :ok | :already_deallocated
  def gpu_deallocate(_gpu_buf), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_invoke(
          reference(),
          [reference() | binary() | {:scalar, non_neg_integer()}],
          [non_neg_integer()],
          non_neg_integer(),
          tuple(),
          :device | :device_async | :host,
          [integer()],
          non_neg_integer()
        ) ::
          {:ok, [reference() | binary()]}
          | {:error,
             {:oom_hard | :oom_retry, non_neg_integer()}
             | :buffer_deallocated
             | :device_mismatch
             | :invalid_stream
             | {:kernel_error, integer()}
             | binary()}
  @max_causal_sync_retries 8

  def gpu_invoke(
        gpu_kernel,
        inputs,
        out_sizes,
        scratch_bytes,
        dims_tuple,
        mode,
        donations \\ [],
        stream_idx \\ 0
      ) do
    do_gpu_invoke(
      gpu_kernel,
      inputs,
      out_sizes,
      scratch_bytes,
      dims_tuple,
      mode,
      donations,
      stream_idx,
      @max_causal_sync_retries
    )
  end

  defp do_gpu_invoke(
         gpu_kernel,
         inputs,
         out_sizes,
         scratch_bytes,
         dims_tuple,
         mode,
         donations,
         stream_idx,
         attempts_left
       ) do
    ref = make_ref()

    case gpu_invoke_async(
           gpu_kernel,
           inputs,
           out_sizes,
           scratch_bytes,
           dims_tuple,
           mode,
           donations,
           stream_idx,
           ref
         ) do
      :pending ->
        receive do
          {^ref, reply} -> reply
        end

      {:need_sync, sync_pairs} when attempts_left > 1 ->
        case sync_causal_pairs(gpu_kernel, sync_pairs) do
          :ok ->
            do_gpu_invoke(
              gpu_kernel,
              inputs,
              out_sizes,
              scratch_bytes,
              dims_tuple,
              mode,
              donations,
              stream_idx,
              attempts_left - 1
            )

          error ->
            error
        end

      {:need_sync, _sync_pairs} when attempts_left == 1 ->
        case gpu_sync(gpu_kernel) do
          :ok ->
            do_gpu_invoke(
              gpu_kernel,
              inputs,
              out_sizes,
              scratch_bytes,
              dims_tuple,
              mode,
              donations,
              stream_idx,
              0
            )

          error ->
            error
        end

      {:need_sync, _sync_pairs} ->
        {:error, "cross-stream causal barrier retry limit exceeded"}

      other ->
        other
    end
  end

  @doc false
  def gpu_invoke_async(
        _gpu_kernel,
        _inputs,
        _out_sizes,
        _scratch_bytes,
        _dims_tuple,
        _mode,
        _donations,
        _stream_idx,
        _ref
      ),
      do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_metal4_bridge_info() :: map()
  def gpu_metal4_bridge_info, do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_jit_compile(
          reference(),
          binary(),
          {binary(), binary() | nil},
          binary(),
          nil | {binary(), binary()} | {binary() | nil, binary(), binary()}
        ) ::
          {:ok, reference(), map()}
          | {:error, :desc_invalid | :metal4_unavailable | {:compile, binary()} | binary()}
  def gpu_jit_compile(_gpu_ctx, _source_bin, _entries, _desc_bin, _archive_paths \\ nil),
    do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_exec_metal4(
          reference(),
          binary(),
          [reference() | binary()],
          [non_neg_integer()],
          non_neg_integer(),
          :device | :device_async | :host,
          [integer()],
          non_neg_integer(),
          [reference()]
        ) ::
          {:ok, [reference() | binary()]}
          | {:error,
             :metal4_unsupported
             | :metal4_bounds_error
             | :readonly_input_mutated
             | {:oom_hard | :oom_retry, non_neg_integer()}
             | :buffer_deallocated
             | :device_mismatch
             | :invalid_stream
             | {:kernel_error, integer()}
             | binary()}
  def gpu_exec_metal4(
        gpu_ctx,
        plan_bin,
        inputs,
        out_sizes,
        scratch_bytes,
        mode,
        donations \\ [],
        stream_idx \\ 0,
        jit_refs \\ []
      ) do
    do_gpu_exec_metal4(
      gpu_ctx,
      plan_bin,
      jit_refs,
      inputs,
      out_sizes,
      scratch_bytes,
      mode,
      donations,
      stream_idx,
      @max_causal_sync_retries
    )
  end

  defp do_gpu_exec_metal4(
         gpu_ctx,
         plan_bin,
         jit_refs,
         inputs,
         out_sizes,
         scratch_bytes,
         mode,
         donations,
         stream_idx,
         attempts_left
       ) do
    ref = make_ref()

    case gpu_exec_metal4_async(
           gpu_ctx,
           plan_bin,
           jit_refs,
           inputs,
           out_sizes,
           scratch_bytes,
           mode,
           donations,
           stream_idx,
           ref
         ) do
      :pending ->
        receive do
          {^ref, reply} -> reply
        end

      {:need_sync, sync_pairs} when attempts_left > 1 ->
        case sync_causal_pairs(gpu_ctx, sync_pairs) do
          :ok ->
            do_gpu_exec_metal4(
              gpu_ctx,
              plan_bin,
              jit_refs,
              inputs,
              out_sizes,
              scratch_bytes,
              mode,
              donations,
              stream_idx,
              attempts_left - 1
            )

          error ->
            error
        end

      {:need_sync, _sync_pairs} when attempts_left == 1 ->
        case gpu_sync(gpu_ctx) do
          :ok ->
            do_gpu_exec_metal4(
              gpu_ctx,
              plan_bin,
              jit_refs,
              inputs,
              out_sizes,
              scratch_bytes,
              mode,
              donations,
              stream_idx,
              0
            )

          error ->
            error
        end

      {:need_sync, _sync_pairs} ->
        {:error, "cross-stream causal barrier retry limit exceeded"}

      other ->
        other
    end
  end

  @doc false
  def gpu_exec_metal4_async(
        _gpu_ctx,
        _plan_bin,
        _jit_refs,
        _inputs,
        _out_sizes,
        _scratch_bytes,
        _mode,
        _donations,
        _stream_idx,
        _ref
      ),
      do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_reset_metal4_stream(reference(), non_neg_integer()) ::
          :ok | {:error, :invalid_stream | {:kernel_error, integer()} | binary()}
  def gpu_reset_metal4_stream(gpu_ctx, stream_idx \\ 0) do
    ref = make_ref()

    case gpu_reset_metal4_stream_async(gpu_ctx, stream_idx, ref) do
      :pending ->
        receive do
          {^ref, reply} -> reply
        end

      other ->
        other
    end
  end

  @doc false
  def gpu_reset_metal4_stream_async(_gpu_ctx, _stream_idx, _ref),
    do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_event_create(reference()) :: {:ok, reference()} | {:error, term()}
  def gpu_event_create(_gpu_ctx), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_event_signal(reference(), non_neg_integer()) :: :ok
  def gpu_event_signal(_event, _value), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_event_value(reference()) :: non_neg_integer()
  def gpu_event_value(_event), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_stream_wait_event(reference(), reference(), non_neg_integer(), non_neg_integer()) ::
          :ok
          | {:error, :device_mismatch | :invalid_stream | {:kernel_error, integer()} | binary()}
  def gpu_stream_wait_event(gpu_ctx, event, value, stream_idx \\ 0) do
    ref = make_ref()

    case gpu_stream_wait_event_async(gpu_ctx, event, value, stream_idx, ref) do
      :pending ->
        receive do
          {^ref, reply} -> reply
        end

      other ->
        other
    end
  end

  @doc false
  def gpu_stream_wait_event_async(_gpu_ctx, _event, _value, _stream_idx, _ref),
    do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_prefault_buffers(reference(), [reference()], non_neg_integer()) ::
          {:ok,
           %{
             buffers: non_neg_integer(),
             pages: non_neg_integer(),
             bytes: non_neg_integer(),
             skipped: non_neg_integer()
           }}
          | {:error,
             :buffer_deallocated
             | :device_mismatch
             | :invalid_stream
             | {:kernel_error, integer()}
             | binary()}
  def gpu_prefault_buffers(gpu_ctx, buf_refs, stream_idx \\ 0)
      when is_reference(gpu_ctx) and is_list(buf_refs) and is_integer(stream_idx) and
             stream_idx >= 0 do
    ref = make_ref()

    case gpu_prefault_buffers_async(gpu_ctx, buf_refs, stream_idx, ref) do
      :pending ->
        receive do
          {^ref, reply} -> reply
        end

      other ->
        other
    end
  end

  @doc false
  def gpu_prefault_buffers_async(_gpu_ctx, _buf_refs, _stream_idx, _ref),
    do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_sync(reference()) :: :ok | {:error, {:kernel_error, integer()} | :invalid_stream}
  def gpu_sync(dev_or_kernel) do
    ns = gpu_stream_count(dev_or_kernel)

    if ns <= 1 do
      gpu_sync_to_seq(dev_or_kernel, 0, 0)
    else
      pending =
        for idx <- 0..(ns - 1)//1 do
          ref = make_ref()
          {ref, gpu_sync_to_seq_async(dev_or_kernel, idx, 0, ref)}
        end

      sync_res =
        Enum.reduce(pending, :ok, fn {ref, status}, acc ->
          reply =
            case status do
              :pending ->
                receive do
                  {^ref, r} -> r
                end

              other ->
                other
            end

          if acc == :ok, do: reply, else: acc
        end)

      # Run a post-sync drain on Stream 0 once all streams have completed so any retired
      # buffers re-queued while another stream was still finishing are immediately reclaimed.
      if sync_res == :ok do
        gpu_sync_to_seq(dev_or_kernel, 0, 0)
      else
        sync_res
      end
    end
  end

  @spec gpu_sync_to_seq(reference(), non_neg_integer(), non_neg_integer()) ::
          :ok | {:error, {:kernel_error, integer()} | :invalid_stream}
  def gpu_sync_to_seq(dev_or_kernel, stream_idx, target_seq) do
    ref = make_ref()

    case gpu_sync_to_seq_async(dev_or_kernel, stream_idx, target_seq, ref) do
      :pending ->
        receive do
          {^ref, reply} -> reply
        end

      other ->
        other
    end
  end

  @doc false
  def gpu_sync_to_seq_async(_dev_or_kernel, _stream_idx, _target_seq, _ref),
    do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_clear_cache(reference()) :: :ok | {:error, term()}
  def gpu_clear_cache(gpu_ctx) do
    ns = gpu_stream_count(gpu_ctx)

    if ns <= 1 do
      ref = make_ref()

      case gpu_clear_cache_async(gpu_ctx, 0, ref) do
        :pending ->
          receive do
            {^ref, reply} -> reply
          end

        other ->
          other
      end
    else
      with :ok <- gpu_sync(gpu_ctx) do
        Enum.reduce(0..(ns - 1)//1, :ok, fn idx, acc ->
          ref = make_ref()

          reply =
            case gpu_clear_cache_async(gpu_ctx, idx, ref) do
              :pending ->
                receive do
                  {^ref, r} -> r
                end

              other ->
                other
            end

          case {acc, reply} do
            {:ok, :ok} -> :ok
            {:ok, err} -> err
            {err, _} -> err
          end
        end)
      end
    end
  end

  @doc false
  def gpu_clear_cache_async(_gpu_ctx, _stream_idx, _ref),
    do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_reset_peak_memory(reference()) :: :ok
  def gpu_reset_peak_memory(_gpu_ctx), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_set_limits(reference(), integer(), integer()) :: :ok | {:error, binary()}
  def gpu_set_limits(gpu_ctx, memory_limit, cache_limit) do
    ref = make_ref()

    case gpu_set_limits_async(gpu_ctx, memory_limit, cache_limit, ref) do
      :pending ->
        receive do
          {^ref, reply} -> reply
        end

      other ->
        other
    end
  end

  @doc false
  def gpu_set_limits_async(_gpu_ctx, _memory_limit, _cache_limit, _ref),
    do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_set_residency_cap(reference(), non_neg_integer()) :: :ok
  def gpu_set_residency_cap(_gpu_ctx, _cap_bytes),
    do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_set_scratch_cap(reference(), non_neg_integer()) :: :ok | {:error, binary()}
  def gpu_set_scratch_cap(gpu_ctx, cap_bytes) do
    ref = make_ref()

    case gpu_set_scratch_cap_async(gpu_ctx, cap_bytes, ref) do
      :pending ->
        receive do
          {^ref, reply} -> reply
        end

      other ->
        other
    end
  end

  @doc false
  def gpu_set_scratch_cap_async(_gpu_ctx, _cap_bytes, _ref),
    do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_counters(reference()) :: map()
  def gpu_counters(_gpu_ctx), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_memory_info(reference()) :: map() | {:error, binary()}
  def gpu_memory_info(gpu_ctx) do
    ref = make_ref()

    case gpu_memory_info_async(gpu_ctx, ref) do
      :pending ->
        receive do
          {^ref, reply} -> reply
        end

      other ->
        other
    end
  end

  @doc false
  def gpu_memory_info_async(_gpu_ctx, _ref), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_stream_count(reference()) :: pos_integer()
  def gpu_stream_count(_gpu_ctx), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_max_streams(reference()) :: pos_integer()
  def gpu_max_streams(_gpu_ctx), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_get_stream(reference(), non_neg_integer()) ::
          {:ok, reference()} | {:error, :invalid_stream | binary()}
  def gpu_get_stream(_gpu_ctx, _stream_idx), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_create_stream(reference()) ::
          {:ok, reference(), pos_integer()}
          | {:error, :single_stream_backend | :invalid_stream | binary()}
  def gpu_create_stream(_gpu_ctx), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_sync_stream(reference()) ::
          :ok | {:error, {:kernel_error, integer()} | :invalid_stream | binary()}
  def gpu_sync_stream(stream_ref) do
    ref = make_ref()

    case gpu_sync_stream_async(stream_ref, ref) do
      :pending ->
        receive do
          {^ref, reply} -> reply
        end

      other ->
        other
    end
  end

  @doc false
  def gpu_sync_stream_async(_stream_ref, _ref), do: :erlang.nif_error(:nif_not_loaded)

  ## External Pointers, Pinned Staging & DLPack

  @spec gpu_is_unified(reference()) :: boolean()
  def gpu_is_unified(_gpu_ctx), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_supports_host_wrap(reference()) :: boolean()
  def gpu_supports_host_wrap(_gpu_ctx), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_to_pointer(reference(), boolean()) ::
          {:ok, non_neg_integer(), non_neg_integer()} | {:error, term()}
  def gpu_to_pointer(gpu_buf, sync?) when is_boolean(sync?) do
    ref = make_ref()

    case gpu_to_pointer_async(gpu_buf, sync?, ref) do
      :pending ->
        receive do
          {^ref, reply} -> reply
        end

      other ->
        other
    end
  end

  @doc false
  def gpu_to_pointer_async(_gpu_buf, _sync?, _ref), do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_from_pointer(
          reference(),
          non_neg_integer(),
          non_neg_integer(),
          boolean(),
          boolean()
        ) :: {:ok, reference()} | {:error, term()}
  def gpu_from_pointer(gpu_ctx, addr, nbytes, writable?, copy_if_unaligned?)
      when is_boolean(writable?) and is_boolean(copy_if_unaligned?) do
    ref = make_ref()

    case gpu_from_pointer_async(gpu_ctx, addr, nbytes, writable?, copy_if_unaligned?, ref) do
      :pending ->
        receive do
          {^ref, reply} -> reply
        end

      other ->
        other
    end
  end

  @doc false
  def gpu_from_pointer_async(_gpu_ctx, _addr, _nbytes, _writable?, _copy_if_unaligned?, _ref),
    do: :erlang.nif_error(:nif_not_loaded)

  @spec gpu_set_pinned_staging(reference(), integer(), integer()) :: :ok
  def gpu_set_pinned_staging(_gpu_ctx, _threshold_bytes, _chunk_bytes),
    do: :erlang.nif_error(:nif_not_loaded)

  @spec dlpack_from_cpu_binary(
          binary(),
          non_neg_integer(),
          non_neg_integer(),
          tuple(),
          boolean()
        ) :: {:ok, reference()} | {:error, term()}
  def dlpack_from_cpu_binary(_bin, _type_code, _bits, _shape_tuple, _versioned?),
    do: :erlang.nif_error(:nif_not_loaded)

  @spec dlpack_from_gpu(
          reference(),
          non_neg_integer(),
          non_neg_integer(),
          tuple(),
          boolean(),
          boolean()
        ) :: {:ok, reference()} | {:error, term()}
  def dlpack_from_gpu(gpu_buf, type_code, bits, shape_tuple, sync?, versioned?)
      when is_boolean(sync?) and is_boolean(versioned?) do
    ref = make_ref()

    case dlpack_from_gpu_async(gpu_buf, type_code, bits, shape_tuple, sync?, versioned?, ref) do
      :pending ->
        receive do
          {^ref, reply} -> reply
        end

      other ->
        other
    end
  end

  @doc false
  def dlpack_from_gpu_async(
        _gpu_buf,
        _type_code,
        _bits,
        _shape_tuple,
        _sync?,
        _versioned?,
        _ref
      ),
      do: :erlang.nif_error(:nif_not_loaded)

  @spec dlpack_capsule_address(reference()) ::
          {:ok, non_neg_integer()} | {:error, :already_consumed}
  def dlpack_capsule_address(_capsule), do: :erlang.nif_error(:nif_not_loaded)

  @spec dlpack_capsule_take(reference()) ::
          {:ok, non_neg_integer()} | {:error, :already_consumed}
  def dlpack_capsule_take(_capsule), do: :erlang.nif_error(:nif_not_loaded)

  @spec dlpack_capsule_mark_consumed(reference()) :: :ok | {:error, :already_consumed}
  def dlpack_capsule_mark_consumed(_capsule), do: :erlang.nif_error(:nif_not_loaded)

  @spec dlpack_capsule_consumed(reference()) :: boolean()
  def dlpack_capsule_consumed(_capsule), do: :erlang.nif_error(:nif_not_loaded)

  @spec dlpack_inspect(reference() | non_neg_integer(), boolean()) ::
          {:ok, map()} | {:error, term()}
  def dlpack_inspect(_capsule_or_ptr, _versioned?), do: :erlang.nif_error(:nif_not_loaded)

  @spec dlpack_import_cpu(reference() | non_neg_integer(), boolean(), boolean()) ::
          {:ok, binary(), tuple(), non_neg_integer(), non_neg_integer()} | {:error, term()}
  def dlpack_import_cpu(_capsule_or_ptr, _versioned?, _copy_if_strided?),
    do: :erlang.nif_error(:nif_not_loaded)

  @spec dlpack_import_cpu_strided(reference() | non_neg_integer(), boolean(), boolean()) ::
          {:ok, binary(), tuple(), non_neg_integer(), non_neg_integer()} | {:error, term()}
  def dlpack_import_cpu_strided(_capsule_or_ptr, _versioned?, _copy_if_strided?),
    do: :erlang.nif_error(:nif_not_loaded)

  @spec dlpack_claim_copy_strided_cpu(reference() | non_neg_integer(), boolean()) ::
          {:ok, binary(), tuple(), non_neg_integer(), non_neg_integer()} | {:error, term()}
  def dlpack_claim_copy_strided_cpu(_capsule_or_ptr, _versioned?),
    do: :erlang.nif_error(:nif_not_loaded)

  @spec dlpack_finish_claimed(reference() | non_neg_integer(), boolean(), boolean()) ::
          :ok | {:error, term()}
  def dlpack_finish_claimed(_capsule_or_ptr, _versioned?, _commit?),
    do: :erlang.nif_error(:nif_not_loaded)

  @spec dlpack_import_gpu(
          reference(),
          reference() | non_neg_integer(),
          boolean(),
          boolean(),
          boolean()
        ) :: {:ok, reference(), tuple(), non_neg_integer(), non_neg_integer()} | {:error, term()}
  def dlpack_import_gpu(gpu_ctx, capsule_or_ptr, versioned?, copy_if_unaligned?, copy_if_host?)
      when is_boolean(versioned?) and is_boolean(copy_if_unaligned?) and is_boolean(copy_if_host?) do
    ref = make_ref()

    case dlpack_import_gpu_async(
           gpu_ctx,
           capsule_or_ptr,
           versioned?,
           copy_if_unaligned?,
           copy_if_host?,
           ref
         ) do
      :pending ->
        receive do
          {^ref, reply} -> reply
        end

      other ->
        other
    end
  end

  @doc false
  def dlpack_import_gpu_async(
        _gpu_ctx,
        _capsule_or_ptr,
        _versioned?,
        _copy_if_unaligned?,
        _copy_if_host?,
        _ref
      ),
      do: :erlang.nif_error(:nif_not_loaded)

  ## Storage-Backed Quantized Row Store (TieredTable)

  @spec tiered_table_open(
          [tuple()],
          non_neg_integer(),
          boolean()
          | {boolean(), non_neg_integer()}
          | {boolean(), non_neg_integer(), non_neg_integer()}
        ) ::
          {:ok, reference()}
          | {:error,
             :invalid_range
             | :not_regular_file
             | :symlink_not_allowed
             | {:errno, integer()}
             | binary()}
  def tiered_table_open(_tables, _cache_mib, _nocache_or_opts),
    do: :erlang.nif_error(:nif_not_loaded)

  @spec tiered_table_gather_rows(reference(), binary(), :s32 | :u32 | :s64, boolean()) ::
          {:ok, binary()}
          | {:error, :closed | :unexpected_eof | {:errno, integer()} | binary()}
  def tiered_table_gather_rows(_handle, _indices_bin, _idx_dtype, _zero_oob?),
    do: :erlang.nif_error(:nif_not_loaded)

  @spec tiered_table_gather_slabs(
          reference(),
          non_neg_integer(),
          binary(),
          :s32 | :u32 | :s64,
          pos_integer(),
          boolean()
        ) ::
          {:ok, {binary(), binary(), binary() | nil}}
          | {:error, :closed | :unexpected_eof | {:errno, integer()} | binary()}
  def tiered_table_gather_slabs(
        _handle,
        _table_idx,
        _indices_bin,
        _idx_dtype,
        _slab_rows,
        _zero_oob?
      ),
      do: :erlang.nif_error(:nif_not_loaded)

  @spec tiered_table_prefetch_rows(reference(), binary(), :s32 | :u32 | :s64, boolean()) ::
          {:ok, non_neg_integer()} | {:error, :closed | binary()}
  def tiered_table_prefetch_rows(_handle, _indices_bin, _idx_dtype, _zero_oob?),
    do: :erlang.nif_error(:nif_not_loaded)

  @spec tiered_table_prefetch_pages(reference(), binary()) ::
          {:ok, non_neg_integer()} | {:error, :closed | binary()}
  def tiered_table_prefetch_pages(_handle, _page_pairs_bin),
    do: :erlang.nif_error(:nif_not_loaded)

  @spec tiered_table_prefetch_slabs(
          reference(),
          non_neg_integer(),
          binary(),
          :s32 | :u32 | :s64,
          pos_integer(),
          boolean()
        ) ::
          {:ok, non_neg_integer()} | {:error, :closed | binary()}
  def tiered_table_prefetch_slabs(
        _handle,
        _table_idx,
        _indices_bin,
        _idx_dtype,
        _slab_rows,
        _zero_oob?
      ),
      do: :erlang.nif_error(:nif_not_loaded)

  @spec tiered_table_classify_slabs(reference(), binary(), binary(), binary()) ::
          {:ok, binary()} | {:error, :closed | binary()}
  def tiered_table_classify_slabs(_handle, _table_indices_bin, _expert_ids_bin, _slab_rows_bin),
    do: :erlang.nif_error(:nif_not_loaded)

  @spec tiered_table_gather_slabs_gpu_async(
          reference(),
          binary(),
          binary(),
          binary(),
          [{reference(), reference(), reference() | nil}],
          reference() | nil,
          non_neg_integer()
        ) :: {:ok, reference()} | {:error, term()}
  def tiered_table_gather_slabs_gpu_async(
        _handle,
        _table_indices_bin,
        _expert_ids_bin,
        _slab_rows_bin,
        _dst_bufs,
        _event_or_nil,
        _signal_val
      ),
      do: :erlang.nif_error(:nif_not_loaded)

  @spec tiered_table_async_done(reference()) :: boolean()
  def tiered_table_async_done(_ticket), do: :erlang.nif_error(:nif_not_loaded)

  @spec tiered_table_async_wait(reference()) ::
          :ok | {:error, :closed | :unexpected_eof | {:errno, integer()} | binary()}
  def tiered_table_async_wait(_ticket), do: :erlang.nif_error(:nif_not_loaded)

  @spec tiered_table_stats(reference()) :: map()
  def tiered_table_stats(_handle), do: :erlang.nif_error(:nif_not_loaded)

  @spec tiered_table_close(reference()) :: :ok
  def tiered_table_close(_handle), do: :erlang.nif_error(:nif_not_loaded)

  defp sync_causal_pairs(_target, []), do: :ok

  defp sync_causal_pairs(target, [{stream_idx, seq}]) do
    gpu_sync_to_seq(target, stream_idx, seq)
  end

  defp sync_causal_pairs(target, sync_pairs) do
    pending =
      Enum.map(sync_pairs, fn {stream_idx, seq} ->
        ref = make_ref()
        {ref, gpu_sync_to_seq_async(target, stream_idx, seq, ref)}
      end)

    Enum.reduce(pending, :ok, fn {ref, status}, acc ->
      reply =
        case status do
          :pending ->
            receive do
              {^ref, r} -> r
            end

          other ->
            other
        end

      if acc == :ok, do: reply, else: acc
    end)
  end
end
