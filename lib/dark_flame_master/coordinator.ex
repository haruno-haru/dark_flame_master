defmodule DarkFlameMaster.Coordinator do
  @moduledoc false
  # Single-flight coordinator for runtime initialization, concurrent Mojo builds, and
  # emergency cross-process GPU VRAM garbage collection.
  use GenServer

  alias DarkFlameMaster.NIF

  @runtime_table :dark_flame_master_runtime_state
  @cache_table :dark_flame_master_kernel_cache

  @default_oom_cooldown_ms 200
  @default_oom_collector_timeout_ms 150
  @default_oom_batch_size 64

  def start_link(opts \\ []) do
    GenServer.start_link(__MODULE__, :ok, Keyword.put_new(opts, :name, __MODULE__))
  end

  @doc """
  Serializes concurrent callers sharing the same `key` so only one process performs the
  initialization or compilation work while waiters receive the identical result.
  """
  @spec single_flight(term(), (-> term())) :: term()
  def single_flight(key, fun) when is_function(fun, 0) do
    call_or_reraise({:single_flight, key, fun}, fun)
  end

  @doc """
  Looks up `key` in the Coordinator-owned `:protected` runtime ETS table (lock-free read).

  On miss, serializes concurrent callers via single-flight; when `fun.()` returns
  `{:store, value}`, `Coordinator` persists `{key, value}` before replying `value`, whereas
  `{:skip, value}` replies without caching. Falls back to direct execution if `Coordinator`
  is not running.
  """
  @spec fetch_or_store(term(), (-> {:store, term()} | {:skip, term()})) :: term()
  def fetch_or_store(key, fun) when is_function(fun, 0) do
    fetch_or_store_in(@runtime_table, key, fun)
  end

  @doc """
  Looks up `key` in the Coordinator-owned `:protected` runtime ETS table (lock-free read,
  zero side effects).
  """
  @spec runtime_get(term()) :: {:ok, term()} | :miss
  def runtime_get(key), do: lookup_ets(@runtime_table, key)

  @doc """
  Inserts `{key, value}` into the Coordinator-owned `:protected` runtime ETS table.
  """
  @spec runtime_put(term(), term()) :: :ok
  def runtime_put(key, value) do
    call_coordinator({:runtime_put, key, value}, fn -> :ok end)
  end

  @doc """
  Looks up `key` in the `:public` kernel/JIT cache table (lock-free read).
  """
  @spec cache_get(term()) :: {:ok, term()} | :miss
  def cache_get(key), do: lookup_ets(@cache_table, key)

  @doc """
  Inserts `{key, value}` directly into the `:public` kernel/JIT cache table without
  serializing through the Coordinator GenServer.
  """
  @spec cache_put(term(), term()) :: :ok
  def cache_put(key, value) do
    if :ets.whereis(@cache_table) != :undefined do
      :ets.insert(@cache_table, {key, value})
    end

    :ok
  end

  @doc """
  Looks up `key` in the kernel/JIT cache table (lock-free read), serializing misses via
  single-flight and storing `{:store, value}` results in the cache table.
  """
  @spec cache_fetch_or_store(term(), (-> {:store, term()} | {:skip, term()})) :: term()
  def cache_fetch_or_store(key, fun) when is_function(fun, 0) do
    fetch_or_store_in(@cache_table, key, fun)
  end

  @doc """
  Forces a fresh computation for `key` in the cache table using the same flight key as
  `cache_fetch_or_store/2` so concurrent readers wait on the refreshed entry instead of
  serving stale data or compiling duplicates in parallel.
  """
  @spec cache_force_refresh(term(), (-> {:store, term()} | {:skip, term()})) :: term()
  def cache_force_refresh(key, fun) when is_function(fun, 0) do
    call_or_reraise({:force_refresh, @cache_table, key, fun}, fn ->
      case fun.() do
        {:store, value} -> value
        {:skip, value} -> value
      end
    end)
  end

  @doc """
  Executes `fun` strictly sequentially (FIFO) per `key` without merging or dropping
  concurrent callers' closures (for side-effecting writers such as manifest updates).
  """
  @spec serialized(term(), (-> result)) :: result when result: var
  def serialized(key, fun) when is_function(fun, 0) do
    call_or_reraise({:serialized, key, fun}, fun)
  end

  @doc """
  Clears all entries from the kernel/JIT cache table without disturbing runtime singletons.
  """
  @spec clear_cache() :: :ok
  def clear_cache do
    if :ets.whereis(@cache_table) != :undefined do
      :ets.delete_all_objects(@cache_table)
    end

    :ok
  end

  @doc """
  Deletes all kernel/JIT cache entries whose key is a tuple starting with `tag`.
  """
  @spec clear_cache_tag(atom()) :: :ok
  def clear_cache_tag(tag) when is_atom(tag) do
    if :ets.whereis(@cache_table) != :undefined do
      match_spec = [
        {{:"$1", :_}, [{:andalso, {:is_tuple, :"$1"}, {:==, {:element, 1, :"$1"}, tag}}], [true]}
      ]

      :ets.select_delete(@cache_table, match_spec)
    end

    :ok
  end

  @doc """
  Runs at most one cross-process emergency GPU VRAM GC sweep across the node (deduplicated
  with a cooldown so concurrent OOM callers never stampede). Always executes inside a
  short-lived disposable collector process with a bounded timeout so no caller or GenServer
  mailbox is ever polluted and Dirty NIFs cannot block the Coordinator.
  """
  @spec reclaim_oom(reference(), non_neg_integer()) :: :ok
  def reclaim_oom(gpu_ctx, needed_bytes \\ 0)
      when is_reference(gpu_ctx) and is_integer(needed_bytes) and needed_bytes >= 0 do
    caller_seq = NIF.gpu_counters(gpu_ctx).alloc_seq

    case call_coordinator({:reclaim_oom, gpu_ctx, needed_bytes, caller_seq}, fn -> :fallback end) do
      :ok ->
        :ok

      :cooldown ->
        NIF.gpu_clear_cache(gpu_ctx)
        :ok

      :fallback ->
        {_pid, ref} =
          spawn_monitor(fn ->
            _ = run_disposable_collector(gpu_ctx, needed_bytes)
          end)

        receive do
          {:DOWN, ^ref, :process, _pid, _reason} -> :ok
        end
    end
  end

  ## GenServer Callbacks

  @impl true
  def init(:ok) do
    :ets.new(@runtime_table, [:named_table, :protected, :set, read_concurrency: true])

    :ets.new(@cache_table, [
      :named_table,
      :public,
      :set,
      read_concurrency: true,
      write_concurrency: true
    ])

    {:ok, initial_state(@runtime_table, @cache_table, nil)}
  end

  def init({:isolated, opts}) when is_map(opts) do
    runtime_table = :ets.new(:dfm_runtime_isolated, [:protected, :set])
    cache_table = :ets.new(:dfm_cache_isolated, [:public, :set])
    {:ok, initial_state(runtime_table, cache_table, opts)}
  end

  defp initial_state(runtime_table, cache_table, oom_ops) do
    %{
      runtime_table: runtime_table,
      cache_table: cache_table,
      oom_ops: oom_ops,
      in_flight: %{},
      worker_refs: %{},
      serial_active: %{},
      serial_refs: %{},
      oom_workers: %{},
      oom_refs: %{},
      oom_cooldown: %{}
    }
  end

  @impl true
  def code_change(_old_vsn, state, _extra) do
    :ets.delete_all_objects(state.cache_table)
    {:ok, state}
  end

  @impl true
  def handle_call({:runtime_put, key, value}, _from, state) do
    :ets.insert(state.runtime_table, {key, value})
    {:reply, :ok, state}
  end

  def handle_call({:fetch_or_store, table, key, fun}, from, state) do
    target = resolve_table(table, state)

    case lookup_ets(target, key) do
      {:ok, value} ->
        {:reply, value, state}

      :miss ->
        enqueue_worker({target, key}, fun, {:store_done, target, key}, from, state)
    end
  end

  def handle_call({:force_refresh, table, key, fun}, from, state) do
    target = resolve_table(table, state)
    delete_ets(target, key)
    enqueue_worker({target, key}, fun, {:store_done, target, key}, from, state)
  end

  def handle_call({:single_flight, key, fun}, from, state) do
    enqueue_worker({:single_flight, key}, fun, :single_flight_done, from, state)
  end

  def handle_call({:serialized, key, fun}, from, state) do
    case Map.get(state.serial_active, key) do
      nil ->
        {:noreply, start_serial_worker(key, from, fun, :queue.new(), state)}

      {active_ref, active_from, queue} ->
        serial_active =
          Map.put(
            state.serial_active,
            key,
            {active_ref, active_from, :queue.in({from, fun}, queue)}
          )

        {:noreply, %{state | serial_active: serial_active}}
    end
  end

  def handle_call({:reclaim_oom, gpu_ctx, needed_bytes, caller_seq}, from, state) do
    case Map.get(state.oom_workers, gpu_ctx) do
      {ref, waiters} ->
        {:noreply,
         %{state | oom_workers: Map.put(state.oom_workers, gpu_ctx, {ref, [from | waiters]})}}

      nil ->
        now = oom_now_ms(state)
        cooldown_ms = oom_cooldown_ms(state)

        in_cooldown? =
          case Map.get(state.oom_cooldown, gpu_ctx) do
            {last_ms, last_seq}
            when is_integer(last_ms) and now - last_ms < cooldown_ms and caller_seq == last_seq ->
              true

            _ ->
              false
          end

        if in_cooldown? do
          {:reply, :cooldown, state}
        else
          oom_ops = state.oom_ops

          {_pid, ref} =
            spawn_monitor(fn ->
              {reclaimed?, after_seq} = oom_collect(oom_ops, gpu_ctx, needed_bytes)
              exit({:oom_reclaim_done, reclaimed?, after_seq})
            end)

          {:noreply,
           %{
             state
             | oom_workers: Map.put(state.oom_workers, gpu_ctx, {ref, [from]}),
               oom_refs: Map.put(state.oom_refs, ref, gpu_ctx)
           }}
        end
    end
  end

  @impl true
  def handle_info({:DOWN, ref, :process, _pid, reason}, state) do
    cond do
      Map.has_key?(state.oom_refs, ref) ->
        {gpu_ctx, oom_refs} = Map.pop(state.oom_refs, ref)
        {{^ref, waiters}, oom_workers} = Map.pop(state.oom_workers, gpu_ctx)

        for waiter <- waiters do
          GenServer.reply(waiter, :ok)
        end

        oom_cooldown =
          case reason do
            {:oom_reclaim_done, true, _seq} ->
              Map.delete(state.oom_cooldown, gpu_ctx)

            {:oom_reclaim_done, false, seq} ->
              Map.put(state.oom_cooldown, gpu_ctx, {oom_now_ms(state), seq})

            _ ->
              Map.put(state.oom_cooldown, gpu_ctx, {oom_now_ms(state), nil})
          end

        {:noreply,
         %{state | oom_workers: oom_workers, oom_refs: oom_refs, oom_cooldown: oom_cooldown}}

      Map.has_key?(state.serial_refs, ref) ->
        {key, serial_refs} = Map.pop(state.serial_refs, ref)
        {{^ref, active_from, queue}, serial_active} = Map.pop(state.serial_active, key)

        case reason do
          {:serial_done, {:ok, val}} ->
            GenServer.reply(active_from, val)

          {:serial_done, {:raised, kind, err, stack}} ->
            GenServer.reply(active_from, {:__dfm_reraise__, kind, err, stack})

          other ->
            GenServer.reply(active_from, {:__dfm_reraise__, :exit, other, []})
        end

        state = %{state | serial_refs: serial_refs, serial_active: serial_active}

        case :queue.out(queue) do
          {{:value, {next_from, next_fun}}, rest_q} ->
            {:noreply, start_serial_worker(key, next_from, next_fun, rest_q, state)}

          {:empty, _} ->
            {:noreply, state}
        end

      Map.has_key?(state.worker_refs, ref) ->
        {flight_key, worker_refs} = Map.pop(state.worker_refs, ref)
        {waiters, in_flight} = Map.pop(state.in_flight, flight_key, [])

        reply =
          case reason do
            {:single_flight_done, {:ok, val}} ->
              {:ok, val}

            {:single_flight_done, {:raised, kind, err, stack}} ->
              {:raised, kind, err, stack}

            {{:store_done, table, key}, {:ok, {:store, val}}} ->
              :ets.insert(table, {key, val})
              {:ok, val}

            {{:store_done, _table, _key}, {:ok, {:skip, val}}} ->
              {:ok, val}

            {{:store_done, _table, _key}, {:raised, kind, err, stack}} ->
              {:raised, kind, err, stack}

            other ->
              {:raised, :exit, other, []}
          end

        for waiter <- waiters do
          case reply do
            {:ok, val} ->
              GenServer.reply(waiter, val)

            {:raised, kind, err, stack} ->
              GenServer.reply(waiter, {:__dfm_reraise__, kind, err, stack})
          end
        end

        {:noreply, %{state | in_flight: in_flight, worker_refs: worker_refs}}

      true ->
        {:noreply, state}
    end
  end

  def handle_info(_msg, state) do
    {:noreply, state}
  end

  defp start_serial_worker(key, from, fun, queue, state) do
    {_pid, ref} =
      spawn_monitor(fn ->
        res =
          try do
            {:ok, fun.()}
          catch
            kind, reason -> {:raised, kind, reason, __STACKTRACE__}
          end

        exit({:serial_done, res})
      end)

    %{
      state
      | serial_active: Map.put(state.serial_active, key, {ref, from, queue}),
        serial_refs: Map.put(state.serial_refs, ref, key)
    }
  end

  defp enqueue_worker(flight_key, fun, done_tag, from, state) do
    case Map.get(state.in_flight, flight_key) do
      nil ->
        {_pid, ref} =
          spawn_monitor(fn ->
            res =
              try do
                {:ok, fun.()}
              catch
                kind, reason -> {:raised, kind, reason, __STACKTRACE__}
              end

            exit({done_tag, res})
          end)

        state = %{
          state
          | in_flight: Map.put(state.in_flight, flight_key, [from]),
            worker_refs: Map.put(state.worker_refs, ref, flight_key)
        }

        {:noreply, state}

      waiters ->
        {:noreply, %{state | in_flight: Map.put(state.in_flight, flight_key, [from | waiters])}}
    end
  end

  defp fetch_or_store_in(table, key, fun) do
    case lookup_ets(table, key) do
      {:ok, value} ->
        value

      :miss ->
        call_or_reraise({:fetch_or_store, table, key, fun}, fn ->
          case fun.() do
            {:store, value} -> value
            {:skip, value} -> value
          end
        end)
    end
  end

  defp call_or_reraise(msg, fallback_fun) do
    case call_coordinator(msg, fallback_fun) do
      {:__dfm_reraise__, kind, reason, stack} -> :erlang.raise(kind, reason, stack)
      value -> value
    end
  end

  defp call_coordinator(msg, fallback_fun) do
    case Process.whereis(__MODULE__) do
      nil ->
        fallback_fun.()

      pid ->
        try do
          GenServer.call(pid, msg, :infinity)
        catch
          :exit, {:noproc, _} -> fallback_fun.()
        end
    end
  end

  defp resolve_table(:runtime, state), do: state.runtime_table
  defp resolve_table(:cache, state), do: state.cache_table
  defp resolve_table(table, _state), do: table

  defp oom_now_ms(%{oom_ops: %{clock: clock}}) when is_function(clock, 0), do: clock.()
  defp oom_now_ms(_state), do: System.monotonic_time(:millisecond)

  defp oom_cooldown_ms(%{oom_ops: %{cooldown_ms: ms}}) when is_integer(ms), do: ms

  defp oom_cooldown_ms(_state) do
    Application.get_env(:dark_flame_master, :oom_cooldown_ms, @default_oom_cooldown_ms)
  end

  defp oom_collect(%{collect: collect}, gpu_ctx, needed_bytes) when is_function(collect, 2) do
    collect.(gpu_ctx, needed_bytes)
  end

  defp oom_collect(_oom_ops, gpu_ctx, needed_bytes) do
    reclaimed? = run_disposable_collector(gpu_ctx, needed_bytes)
    after_seq = NIF.gpu_counters(gpu_ctx).alloc_seq
    {reclaimed?, after_seq}
  end

  defp lookup_ets(table, key) when is_reference(table) do
    case :ets.lookup(table, key) do
      [{^key, val}] -> {:ok, val}
      [] -> :miss
    end
  end

  defp lookup_ets(table, key) do
    if :ets.whereis(table) != :undefined do
      case :ets.lookup(table, key) do
        [{^key, val}] -> {:ok, val}
        [] -> :miss
      end
    else
      :miss
    end
  end

  defp delete_ets(table, key) when is_reference(table) do
    :ets.delete(table, key)
    :ok
  end

  defp delete_ets(table, key) do
    if :ets.whereis(table) != :undefined do
      :ets.delete(table, key)
    end

    :ok
  end

  ## Disposable Cross-Process Collector

  defp run_disposable_collector(gpu_ctx, needed_bytes) do
    before_live = NIF.gpu_counters(gpu_ctx).live_bytes
    self_pid = self()
    coord_pid = Process.whereis(__MODULE__)

    timeout_ms =
      Application.get_env(
        :dark_flame_master,
        :oom_collector_timeout_ms,
        @default_oom_collector_timeout_ms
      )

    batch_size =
      Application.get_env(:dark_flame_master, :oom_batch_size, @default_oom_batch_size)

    deadline = System.monotonic_time(:millisecond) + timeout_ms

    if timeout_ms <= 0 do
      NIF.gpu_clear_cache(gpu_ctx)
    else
      targets =
        Process.list()
        |> Enum.reduce([], fn pid, acc ->
          if pid == self_pid or pid == coord_pid do
            acc
          else
            case Process.info(pid, [:registered_name, :garbage_collection_info]) do
              [
                {:registered_name, reg_name},
                {:garbage_collection_info, gc_info}
              ] ->
                vheap =
                  Keyword.get(gc_info, :bin_vheap_size, 0) +
                    Keyword.get(gc_info, :bin_old_vheap_size, 0)

                heap =
                  Keyword.get(gc_info, :heap_size, 0) +
                    Keyword.get(gc_info, :old_heap_size, 0)

                # Prioritize unregistered user processes holding off-heap refs first,
                # smallest heap first, bounded naturally by the collector deadline.
                is_named = if is_atom(reg_name), do: 1, else: 0
                has_vheap = if vheap > 0, do: 0, else: 1
                [{{has_vheap, is_named, heap}, pid} | acc]

              _ ->
                acc
            end
          end
        end)
        |> Enum.sort_by(&elem(&1, 0), :asc)
        |> Enum.map(&elem(&1, 1))

      sweep_batches(targets, gpu_ctx, needed_bytes, batch_size, deadline)
    end

    after_live = NIF.gpu_counters(gpu_ctx).live_bytes
    after_live < before_live
  end

  defp sweep_batches([], gpu_ctx, _needed_bytes, _batch_size, _deadline) do
    NIF.gpu_clear_cache(gpu_ctx)
    :ok
  end

  defp sweep_batches(pids, gpu_ctx, needed_bytes, batch_size, deadline) do
    if System.monotonic_time(:millisecond) >= deadline do
      NIF.gpu_clear_cache(gpu_ctx)
      :ok
    else
      {batch, rest} = Enum.split(pids, batch_size)

      pending =
        Enum.reduce(batch, MapSet.new(), fn pid, set ->
          ref = make_ref()
          :erlang.garbage_collect(pid, async: ref)
          MapSet.put(set, ref)
        end)

      await_gc_replies(pending, deadline)
      NIF.gpu_clear_cache(gpu_ctx)

      if enough_headroom?(gpu_ctx, needed_bytes) do
        :ok
      else
        sweep_batches(rest, gpu_ctx, needed_bytes, batch_size, deadline)
      end
    end
  end

  defp enough_headroom?(_gpu_ctx, 0), do: false

  defp enough_headroom?(gpu_ctx, needed_bytes) do
    counters = NIF.gpu_counters(gpu_ctx)

    counters.memory_limit > 0 and
      counters.live_bytes + counters.scratch_bytes + needed_bytes <= counters.memory_limit
  end

  defp await_gc_replies(pending, deadline) do
    if MapSet.size(pending) == 0 do
      :ok
    else
      remaining = max(deadline - System.monotonic_time(:millisecond), 0)

      receive do
        {:garbage_collect, ref, _result} ->
          await_gc_replies(MapSet.delete(pending, ref), deadline)
      after
        remaining ->
          :ok
      end
    end
  end
end
