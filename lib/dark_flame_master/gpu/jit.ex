defmodule DarkFlameMaster.GPU.JIT do
  @moduledoc false

  alias DarkFlameMaster.{Coordinator, NIF, Toolchain}
  alias DarkFlameMaster.GPU.JIT.{IR, Kernel}

  @ets_tag :gpu_jit_kernel
  @epoch_pt_key {__MODULE__, :cache_epoch}
  @stale_tmp_age_secs 3600

  @doc """
  Resolves the backend module for a backend atom.
  The dispatch table lives inside a function body to avoid compile-time cycles.
  """
  @spec backend_module(atom()) :: {:ok, module()} | {:error, {:unknown_backend, term()}}
  def backend_module(backend) do
    backends = %{
      metal: DarkFlameMaster.GPU.JIT.Metal
    }

    case Map.fetch(backends, backend) do
      {:ok, mod} ->
        {:ok, mod}

      :error ->
        {:error, {:unknown_backend, backend}}
    end
  end

  @doc """
  Pure lowering dispatch from a graph stage tuple or `IR` struct into a backend `Kernel`.
  """
  @spec lower(IR.t() | tuple(), map(), map()) :: {:ok, Kernel.t()} | {:unsupported, term()}
  def lower(stage_or_ir, all_nodes \\ %{}, ctx \\ %{})

  def lower(%IR{} = ir, _all_nodes, ctx) when is_map(ctx) do
    with {:ok, backend_mod} <- resolve_backend_mod(ctx) do
      backend_mod.emit(ir)
    else
      {:error, reason} -> {:unsupported, reason}
    end
  end

  def lower(stage, all_nodes, ctx) when is_tuple(stage) and is_map(all_nodes) and is_map(ctx) do
    with {:ok, ir} <- IR.from_stage(stage, all_nodes, ctx),
         {:ok, backend_mod} <- resolve_backend_mod(ctx) do
      backend_mod.emit(ir)
    else
      {:unsupported, reason} -> {:unsupported, reason}
      {:error, reason} -> {:unsupported, reason}
    end
  end

  @doc """
  Lowers a graph stage tuple into zero or more compiled kernel specs (partitioning
  multi-output or >14-arg stages when supported by the backend).
  """
  @spec lower_stage(tuple(), map(), map()) :: {:ok, [Kernel.t()]} | {:unsupported, term()}
  def lower_stage(stage, all_nodes \\ %{}, ctx \\ %{})
      when is_tuple(stage) and is_map(all_nodes) and is_map(ctx) do
    with {:ok, ir} <- IR.from_stage(stage, all_nodes, ctx),
         {:ok, backend_mod} <- resolve_backend_mod(ctx),
         {:ok, sub_irs} <- partition_for_backend(backend_mod, ir) do
      emit_sub_irs(sub_irs, backend_mod, [])
    else
      {:unsupported, reason} -> {:unsupported, reason}
      {:error, reason} -> {:unsupported, reason}
    end
  end

  defp partition_for_backend(backend_mod, ir) do
    if Code.ensure_loaded?(backend_mod) and function_exported?(backend_mod, :partition_ir, 1) do
      backend_mod.partition_ir(ir)
    else
      {:ok, [ir]}
    end
  end

  defp emit_sub_irs([], _backend_mod, acc), do: {:ok, Enum.reverse(acc)}

  defp emit_sub_irs([ir | rest], backend_mod, acc) do
    case backend_mod.emit(ir) do
      {:ok, %Kernel{} = kernel} -> emit_sub_irs(rest, backend_mod, [kernel | acc])
      {:unsupported, reason} -> {:unsupported, reason}
    end
  end

  @doc """
  Computes the full environment-bound SHA-256 cache key for a compiled kernel.
  """
  @spec archive_key(binary(), Kernel.t()) :: binary()
  def archive_key(toolchain_id, %Kernel{key: key})
      when is_binary(toolchain_id) and is_binary(key) do
    :crypto.hash(:sha256, [
      "dfm_jit_a1:",
      <<byte_size(toolchain_id)::unsigned-little-32>>,
      toolchain_id,
      ":",
      key
    ])
    |> Base.encode16(case: :lower)
  end

  @doc """
  Returns (and creates with `0700` private permissions) the on-disk JIT archive directory
  for `backend` under the DarkFlameMaster cache root.
  """
  @spec cache_dir(atom(), keyword()) :: Path.t()
  def cache_dir(backend, opts \\ []) when is_atom(backend) and is_list(opts) do
    root = Toolchain.cache_root(opts)
    target = Path.join([root, "gpu_jit", Atom.to_string(backend)])

    if Keyword.get(opts, :ensure, true) do
      ensure_private_tree!(root, ["gpu_jit", Atom.to_string(backend)])
      prune_stale_tmp_files(target)
    end

    target
  end

  @doc """
  Clears all runtime-compiled JIT kernel entries from the Coordinator L1 ETS cache.
  Live plans and callers holding NIF resource references remain valid.
  """
  @spec clear_cache() :: :ok
  def clear_cache do
    bump_epoch()
    Coordinator.clear_cache_tag(@ets_tag)
  end

  @doc false
  @spec bump_epoch() :: :ok
  def bump_epoch do
    :atomics.add(cache_epoch_ref(), 1, 1)
    :ok
  end

  @doc """
  Deduplicates `kernels` by `{backend, key}` in first-use order and resolves compiled
  handles through L1 ETS, single-flight Coordinator compilation, and optional on-disk
  binary archives.

  Under `gpu_jit: :auto` (default), deterministic permanent compile/descriptor errors are
  negatively cached in L1 ETS and returned as `{:error, reason}`. Under `gpu_jit: true`,
  cached errors are ignored and compile errors raise.
  """
  @spec load_all([Kernel.t()], term(), keyword()) ::
          {:ok, [term()], [map()]} | {:error, term()}
  def load_all(kernels, gpu_ctx, opts \\ [])

  def load_all([], _gpu_ctx, _opts), do: {:ok, [], []}

  def load_all(kernels, gpu_ctx, opts) when is_list(kernels) and is_list(opts) do
    gpu_jit_mode = Keyword.get(opts, :gpu_jit, :auto)
    force? = Keyword.get(opts, :force, false)
    device_id = Keyword.get(opts, :device_id, 0)
    disk_cache? = Keyword.get(opts, :disk_cache, true)

    unique_kernels = deduplicate_first_use(kernels)
    explicit_info = Keyword.get(opts, :device_info)
    epoch = current_cache_epoch()

    {prepared, _tc_cache} =
      Enum.map_reduce(unique_kernels, %{}, fn %Kernel{} = kernel, tc_cache ->
        backend_mod = resolve_load_backend!(kernel.backend, opts)
        backend_name = backend_mod.name()

        {{tid, registry_id}, tc_cache} =
          case Map.fetch(tc_cache, backend_name) do
            {:ok, entry} ->
              {entry, tc_cache}

            :error ->
              entry =
                resolve_toolchain_identity(backend_mod, backend_name, device_id, explicit_info)

              {entry, Map.put(tc_cache, backend_name, entry)}
          end

        akey = archive_key(tid, kernel)
        ets_key = {@ets_tag, epoch, backend_name, {device_id, registry_id}, akey}

        item = %{
          kernel: kernel,
          backend_mod: backend_mod,
          backend_name: backend_name,
          akey: akey,
          epoch: epoch,
          ets_key: ets_key
        }

        {item, tc_cache}
      end)

    {hits_map, misses} =
      prepared
      |> Enum.with_index()
      |> Enum.reduce({%{}, []}, fn {item, idx}, {hits, miss_rev} ->
        case lookup_l1(item.ets_key, force?, gpu_jit_mode) do
          {:hit, res} -> {Map.put(hits, idx, res), miss_rev}
          :miss -> {hits, [{item, idx} | miss_rev]}
        end
      end)

    misses = Enum.reverse(misses)

    compiled_map =
      compile_misses(misses, gpu_ctx, gpu_jit_mode, force?, disk_cache?, opts)

    results =
      0..(length(prepared) - 1)
      |> Enum.map(fn idx ->
        case Map.fetch(hits_map, idx) do
          {:ok, res} -> res
          :error -> Map.fetch!(compiled_map, idx)
        end
      end)

    finalize_load_results(results, gpu_jit_mode)
  end

  defp lookup_l1(_ets_key, true, _gpu_jit_mode), do: :miss

  defp lookup_l1(ets_key, false, gpu_jit_mode) do
    case Coordinator.cache_get(ets_key) do
      {:ok, {:ok, ref, meta}} ->
        {:hit, {:ok, ref, Map.put(meta, :l1_hit, true)}}

      {:ok, {:error, _reason}} when gpu_jit_mode == true ->
        :miss

      {:ok, {:error, reason}} ->
        {:hit, {:error, reason}}

      :miss ->
        :miss
    end
  end

  defp cached_error?(ets_key) do
    match?({:ok, {:error, _}}, Coordinator.cache_get(ets_key))
  end

  @doc false
  @spec cacheable_error?(term()) :: boolean()
  def cacheable_error?(:desc_invalid), do: true
  def cacheable_error?({:compile, _}), do: true
  def cacheable_error?(_), do: false

  defp compile_misses([], _gpu_ctx, _gpu_jit_mode, _force?, _disk_cache?, _opts), do: %{}

  defp compile_misses([{item, idx}], gpu_ctx, gpu_jit_mode, force?, disk_cache?, opts) do
    %{idx => compile_one(item, gpu_ctx, gpu_jit_mode, force?, disk_cache?, opts)}
  end

  defp compile_misses(misses, gpu_ctx, gpu_jit_mode, force?, disk_cache?, opts) do
    default_conc = max(1, :erlang.system_info(:dirty_io_schedulers))
    max_conc = Keyword.get(opts, :max_concurrency, default_conc)
    max_conc = max(1, min(max_conc, length(misses)))

    misses
    |> Task.async_stream(
      fn {item, idx} ->
        {idx, compile_one(item, gpu_ctx, gpu_jit_mode, force?, disk_cache?, opts)}
      end,
      max_concurrency: max_conc,
      ordered: true,
      timeout: :infinity
    )
    |> Enum.reduce(%{}, fn
      {:ok, {idx, res}}, acc ->
        Map.put(acc, idx, res)

      {:exit, reason}, _acc ->
        raise RuntimeError, "GPU JIT compilation worker exited: #{inspect(reason)}"
    end)
  end

  defp compile_one(item, gpu_ctx, gpu_jit_mode, force?, disk_cache?, opts) do
    work = fn ->
      archive = build_archive_paths(item.backend_name, item.akey, disk_cache?, force?, opts)

      compile_res =
        try do
          item.backend_mod.compile(gpu_ctx, item.kernel, archive)
        rescue
          e -> {:error, {:exception, e}}
        catch
          :throw, value -> {:error, {:throw, value}}
          :exit, reason -> {:error, {:exit, reason}}
        end

      still_current? = current_cache_epoch() == item.epoch

      case compile_res do
        {:ok, ref, meta} ->
          enriched =
            meta
            |> Map.put(:key, item.kernel.key)
            |> Map.put(:archive_key, item.akey)
            |> Map.put(:l1_hit, false)

          if still_current? do
            {:store, {:ok, ref, enriched}}
          else
            {:skip, {:ok, ref, enriched}}
          end

        {:error, reason} ->
          if not force? and still_current? and cacheable_error?(reason) do
            {:store, {:error, reason}}
          else
            {:skip, {:error, reason}}
          end
      end
    end

    if force? or (gpu_jit_mode == true and cached_error?(item.ets_key)) do
      Coordinator.cache_force_refresh(item.ets_key, work)
    else
      Coordinator.cache_fetch_or_store(item.ets_key, work)
    end
  end

  defp finalize_load_results(results, gpu_jit_mode) do
    case Enum.find(results, &match?({:error, _}, &1)) do
      {:error, reason} ->
        if gpu_jit_mode == true do
          raise RuntimeError, "GPU JIT compilation failed: #{format_error(reason)}"
        else
          {:error, reason}
        end

      nil ->
        refs = Enum.map(results, fn {:ok, ref, _meta} -> ref end)
        metas = Enum.map(results, fn {:ok, _ref, meta} -> meta end)
        {:ok, refs, metas}
    end
  end

  defp build_archive_paths(_backend_name, _akey, false, _force?, _opts), do: nil

  defp build_archive_paths(backend_name, akey, true, force?, opts) do
    case safe_cache_dir(backend_name, opts) do
      {:ok, dir} ->
        final_path = Path.join(dir, "#{akey}.metallib.bin")
        uniq = System.unique_integer([:positive, :monotonic])
        tmp_path = Path.join(dir, "#{akey}.tmp.#{System.pid()}.#{uniq}")

        if force? do
          {nil, final_path, tmp_path}
        else
          {final_path, tmp_path}
        end

      :error ->
        nil
    end
  end

  defp cache_epoch_ref do
    case :persistent_term.get(@epoch_pt_key, nil) do
      nil ->
        Coordinator.serialized(@epoch_pt_key, fn ->
          case :persistent_term.get(@epoch_pt_key, nil) do
            nil ->
              ref = :atomics.new(1, signed: false)
              :persistent_term.put(@epoch_pt_key, ref)
              ref

            ref ->
              ref
          end
        end)

      ref ->
        ref
    end
  end

  defp current_cache_epoch do
    :atomics.get(cache_epoch_ref(), 1)
  end

  defp prune_stale_tmp_files(dir) do
    now = System.os_time(:second)

    case File.ls(dir) do
      {:ok, names} ->
        Enum.each(names, fn name ->
          if String.contains?(name, ".tmp.") do
            path = Path.join(dir, name)

            case File.stat(path, time: :posix) do
              {:ok, %File.Stat{type: :regular, mtime: mtime}}
              when now - mtime > @stale_tmp_age_secs ->
                _ = File.rm(path)

              _ ->
                :ok
            end
          end
        end)

      _ ->
        :ok
    end
  end

  defp safe_cache_dir(backend_name, opts) do
    {:ok, cache_dir(backend_name, opts)}
  rescue
    _ -> :error
  end

  defp ensure_private_tree!(root, segments) do
    parent = Path.dirname(root)

    if parent != root and not File.dir?(parent) do
      File.mkdir_p!(parent)
    end

    ensure_private_single!(root)

    Enum.reduce(segments, root, fn seg, acc ->
      cur = Path.join(acc, seg)
      ensure_private_single!(cur)
      cur
    end)

    :ok
  end

  defp ensure_private_single!(dir) do
    case NIF.mkdir_private(dir) do
      :ok ->
        Toolchain.validate_private_dir!(dir)

      {:error, :eexist} ->
        Toolchain.validate_private_dir!(dir)

      {:error, reason} when is_atom(reason) ->
        raise File.Error,
          reason: reason,
          action: "make private GPU JIT cache directory",
          path: dir

      {:error, reason} ->
        raise RuntimeError,
              "failed to create private GPU JIT cache directory #{dir}: #{inspect(reason)}"
    end
  end

  defp deduplicate_first_use(kernels) do
    {uniq_rev, _seen} =
      Enum.reduce(kernels, {[], MapSet.new()}, fn %Kernel{} = k, {acc, seen} ->
        id = {k.backend, k.key}

        if MapSet.member?(seen, id) do
          {acc, seen}
        else
          {[k | acc], MapSet.put(seen, id)}
        end
      end)

    Enum.reverse(uniq_rev)
  end

  defp resolve_backend_mod(ctx) do
    case Map.get(ctx, :backend_module) do
      mod when is_atom(mod) and not is_nil(mod) ->
        {:ok, mod}

      _ ->
        backend = Map.get(ctx, :backend, :metal)
        backend_module(backend)
    end
  end

  defp resolve_load_backend!(backend, opts) do
    case Keyword.get(opts, :backend_module) do
      mod when is_atom(mod) and not is_nil(mod) ->
        mod

      _ ->
        case backend_module(backend) do
          {:ok, mod} ->
            mod

          {:error, reason} ->
            raise ArgumentError, "unsupported GPU JIT backend: #{inspect(reason)}"
        end
    end
  end

  defp resolve_toolchain_identity(backend_mod, _backend_name, _device_id, explicit_info)
       when is_map(explicit_info) do
    {backend_mod.toolchain_id(explicit_info), Map.get(explicit_info, :registry_id, 0)}
  end

  defp resolve_toolchain_identity(backend_mod, :metal, device_id, _explicit_info) do
    rt_key = {__MODULE__, :toolchain_identity, :metal, device_id}

    case Coordinator.runtime_get(rt_key) do
      {:ok, {tid, registry_id}} ->
        {tid, registry_id}

      :miss ->
        info = safe_metal4_bridge_info()
        entry = {backend_mod.toolchain_id(info), Map.get(info, :registry_id, 0)}

        if Map.get(info, :context_ready, false) == true and Map.get(info, :jit_ok, false) == true do
          Coordinator.runtime_put(rt_key, entry)
        end

        entry
    end
  end

  defp resolve_toolchain_identity(backend_mod, _backend_name, _device_id, _explicit_info) do
    {backend_mod.toolchain_id(%{}), 0}
  end

  defp safe_metal4_bridge_info do
    case NIF.gpu_metal4_bridge_info() do
      info when is_map(info) -> info
      _ -> %{}
    end
  rescue
    _ -> %{}
  catch
    _, _ -> %{}
  end

  defp format_error({:compile, msg}) when is_binary(msg), do: msg
  defp format_error({:exception, e}) when is_exception(e), do: Exception.message(e)
  defp format_error({:throw, value}), do: "throw #{inspect(value)}"
  defp format_error({:exit, reason}), do: "exit #{inspect(reason)}"
  defp format_error(reason) when is_binary(reason), do: reason
  defp format_error(reason), do: inspect(reason)
end
