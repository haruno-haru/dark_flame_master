defmodule DarkFlameMaster.Coordinator do
  @moduledoc false
  # Single-flight coordinator for runtime initialization, concurrent Mojo builds, and
  # emergency cross-process GPU VRAM garbage collection.
  use GenServer

  alias DarkFlameMaster.NIF

  @runtime_table :dark_flame_master_runtime_state

  @oom_cooldown_ms 200
  @oom_collector_timeout_ms 150
  @oom_batch_size 64
  @oom_max_targets 512

  @system_process_names MapSet.new([
                          :init,
                          :erts_code_purger,
                          :erl_prim_loader,
                          :logger,
                          :logger_sup,
                          :logger_handler_watcher,
                          :logger_proxy,
                          :application_controller,
                          :kernel_sup,
                          :kernel_refc,
                          :kernel_safe_sup,
                          :code_server,
                          :file_server_2,
                          :error_logger,
                          :global_name_server,
                          :global_group,
                          :inet_db,
                          :rex,
                          :standard_error,
                          :standard_error_sup,
                          :user,
                          :user_drv,
                          :elixir_sup,
                          :elixir_config,
                          :elixir_code_server,
                          __MODULE__,
                          DarkFlameMaster.Supervisor
                        ])

  def start_link(opts \\ []) do
    GenServer.start_link(__MODULE__, :ok, Keyword.put_new(opts, :name, __MODULE__))
  end

  @doc """
  Serializes concurrent callers sharing the same `key` so only one process performs the
  initialization or compilation work while waiters receive the identical result.
  """
  @spec single_flight(term(), (-> term())) :: term()
  def single_flight(key, fun) when is_function(fun, 0) do
    if Process.whereis(__MODULE__) != nil do
      case GenServer.call(__MODULE__, {:single_flight, key, fun}, :infinity) do
        {:__dfm_reraise__, kind, reason, stack} -> :erlang.raise(kind, reason, stack)
        value -> value
      end
    else
      fun.()
    end
  end

  @doc """
  Looks up `key` in the Coordinator-owned `:protected` ETS table (lock-free read).

  On miss, serializes concurrent callers via single-flight; when `fun.()` returns
  `{:store, value}`, `Coordinator` persists `{key, value}` before replying `value`, whereas
  `{:skip, value}` replies without caching. Falls back to direct execution if `Coordinator`
  is not running.
  """
  @spec fetch_or_store(term(), (-> {:store, term()} | {:skip, term()})) :: term()
  def fetch_or_store(key, fun) when is_function(fun, 0) do
    case lookup_runtime(key) do
      {:ok, value} ->
        value

      :miss ->
        if Process.whereis(__MODULE__) != nil do
          case GenServer.call(__MODULE__, {:fetch_or_store, key, fun}, :infinity) do
            {:__dfm_reraise__, kind, reason, stack} -> :erlang.raise(kind, reason, stack)
            value -> value
          end
        else
          case fun.() do
            {:store, value} -> value
            {:skip, value} -> value
          end
        end
    end
  end

  @doc """
  Runs at most one cross-process emergency GPU VRAM GC sweep across the node (deduplicated
  with a cooldown so concurrent OOM callers never stampede). Uses a short-lived disposable
  collector process with a hard timeout so no user mailbox is ever polluted and Dirty NIFs
  cannot cause deadlocks.
  """
  @spec reclaim_oom(reference(), non_neg_integer()) :: :ok
  def reclaim_oom(gpu_ctx, needed_bytes \\ 0)
      when is_reference(gpu_ctx) and is_integer(needed_bytes) and needed_bytes >= 0 do
    if Process.whereis(__MODULE__) != nil do
      GenServer.call(__MODULE__, {:reclaim_oom, gpu_ctx, needed_bytes}, :infinity)
    else
      _ = run_disposable_collector(gpu_ctx, needed_bytes)
      :ok
    end
  end

  ## GenServer Callbacks

  @impl true
  def init(:ok) do
    :ets.new(@runtime_table, [:named_table, :protected, :set, read_concurrency: true])

    {:ok,
     %{
       in_flight: %{},
       worker_refs: %{},
       oom_waiters: [],
       oom_worker: nil,
       last_oom_empty_ms: nil,
       last_oom_empty_seq: nil
     }}
  end

  @impl true
  def handle_call({:fetch_or_store, key, fun}, from, state) do
    case lookup_runtime(key) do
      {:ok, value} ->
        {:reply, value, state}

      :miss ->
        case Map.get(state.in_flight, key) do
          nil ->
            {_pid, ref} =
              spawn_monitor(fn ->
                res =
                  try do
                    {:ok, fun.()}
                  catch
                    kind, reason -> {:raised, kind, reason, __STACKTRACE__}
                  end

                exit({:fetch_or_store_done, res})
              end)

            state = %{
              state
              | in_flight: Map.put(state.in_flight, key, [from]),
                worker_refs: Map.put(state.worker_refs, ref, key)
            }

            {:noreply, state}

          waiters ->
            {:noreply, %{state | in_flight: Map.put(state.in_flight, key, [from | waiters])}}
        end
    end
  end

  def handle_call({:single_flight, key, fun}, from, state) do
    case Map.get(state.in_flight, key) do
      nil ->
        {_pid, ref} =
          spawn_monitor(fn ->
            res =
              try do
                {:ok, fun.()}
              catch
                kind, reason -> {:raised, kind, reason, __STACKTRACE__}
              end

            exit({:single_flight_done, res})
          end)

        state = %{
          state
          | in_flight: Map.put(state.in_flight, key, [from]),
            worker_refs: Map.put(state.worker_refs, ref, key)
        }

        {:noreply, state}

      waiters ->
        {:noreply, %{state | in_flight: Map.put(state.in_flight, key, [from | waiters])}}
    end
  end

  def handle_call({:reclaim_oom, gpu_ctx, needed_bytes}, from, state) do
    now = System.monotonic_time(:millisecond)
    cur_seq = NIF.gpu_memory_info(gpu_ctx).alloc_seq

    in_cooldown? =
      state.last_oom_empty_ms != nil and
        now - state.last_oom_empty_ms < @oom_cooldown_ms and
        cur_seq == state.last_oom_empty_seq

    cond do
      state.oom_worker != nil ->
        {:noreply, %{state | oom_waiters: [from | state.oom_waiters]}}

      in_cooldown? ->
        # A recent cross-process sweep reclaimed 0 bytes and no new GPU allocations occurred since.
        NIF.gpu_clear_cache(gpu_ctx)
        {:reply, :ok, state}

      true ->
        {_pid, ref} =
          spawn_monitor(fn ->
            reclaimed? = run_disposable_collector(gpu_ctx, needed_bytes)
            after_seq = NIF.gpu_memory_info(gpu_ctx).alloc_seq
            exit({:oom_reclaim_done, reclaimed?, after_seq})
          end)

        {:noreply, %{state | oom_worker: ref, oom_waiters: [from]}}
    end
  end

  @impl true
  def handle_info({:DOWN, ref, :process, _pid, reason}, %{oom_worker: ref} = state) do
    for waiter <- state.oom_waiters do
      GenServer.reply(waiter, :ok)
    end

    {last_empty_ms, last_empty_seq} =
      case reason do
        {:oom_reclaim_done, true, _seq} ->
          {nil, nil}

        {:oom_reclaim_done, false, seq} ->
          {System.monotonic_time(:millisecond), seq}

        _ ->
          {System.monotonic_time(:millisecond), nil}
      end

    {:noreply,
     %{
       state
       | oom_worker: nil,
         oom_waiters: [],
         last_oom_empty_ms: last_empty_ms,
         last_oom_empty_seq: last_empty_seq
     }}
  end

  def handle_info({:DOWN, ref, :process, _pid, reason}, state) do
    case Map.pop(state.worker_refs, ref) do
      {nil, _} ->
        {:noreply, state}

      {key, worker_refs} ->
        {waiters, in_flight} = Map.pop(state.in_flight, key, [])

        reply =
          case reason do
            {:single_flight_done, {:ok, val}} ->
              {:ok, val}

            {:single_flight_done, {:raised, kind, err, stack}} ->
              {:raised, kind, err, stack}

            {:fetch_or_store_done, {:ok, {:store, val}}} ->
              :ets.insert(@runtime_table, {key, val})
              {:ok, val}

            {:fetch_or_store_done, {:ok, {:skip, val}}} ->
              {:ok, val}

            {:fetch_or_store_done, {:raised, kind, err, stack}} ->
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
    end
  end

  def handle_info(_msg, state) do
    {:noreply, state}
  end

  defp lookup_runtime(key) do
    if :ets.whereis(@runtime_table) != :undefined do
      case :ets.lookup(@runtime_table, key) do
        [{^key, val}] -> {:ok, val}
        [] -> :miss
      end
    else
      :miss
    end
  end

  ## Disposable Cross-Process Collector

  defp run_disposable_collector(gpu_ctx, needed_bytes) do
    # Runs inside an isolated short-lived process: all `{:garbage_collect, ref, bool}` replies
    # arrive ONLY in this disposable mailbox and never touch any caller or GenServer mailbox.
    before_live = NIF.gpu_memory_info(gpu_ctx).live_bytes
    self_pid = self()

    targets =
      Process.list()
      |> Enum.reduce([], fn pid, acc ->
        if pid == self_pid do
          acc
        else
          case Process.info(pid, [:registered_name, :garbage_collection_info]) do
            [
              {:registered_name, reg_name},
              {:garbage_collection_info, gc_info}
            ] ->
              if is_atom(reg_name) and MapSet.member?(@system_process_names, reg_name) do
                acc
              else
                vheap =
                  Keyword.get(gc_info, :bin_vheap_size, 0) +
                    Keyword.get(gc_info, :bin_old_vheap_size, 0)

                heap =
                  Keyword.get(gc_info, :heap_size, 0) +
                    Keyword.get(gc_info, :old_heap_size, 0)

                # Prioritize unregistered user processes with off-heap refs first (smallest heap
                # first so lightweight workers reclaim in < 1 ms), then named non-system processes,
                # then any remaining user processes.
                is_named = if is_atom(reg_name), do: 1, else: 0
                has_vheap = if vheap > 0, do: 0, else: 1
                priority = {has_vheap, is_named, heap}
                [{priority, pid} | acc]
              end

            _ ->
              acc
          end
        end
      end)
      |> Enum.sort_by(&elem(&1, 0), :asc)
      |> Enum.take(@oom_max_targets)
      |> Enum.map(&elem(&1, 1))

    deadline = System.monotonic_time(:millisecond) + @oom_collector_timeout_ms
    sweep_batches(targets, gpu_ctx, needed_bytes, deadline)

    after_live = NIF.gpu_memory_info(gpu_ctx).live_bytes
    after_live < before_live
  end

  defp sweep_batches([], gpu_ctx, _needed_bytes, _deadline) do
    NIF.gpu_clear_cache(gpu_ctx)
    :ok
  end

  defp sweep_batches(pids, gpu_ctx, needed_bytes, deadline) do
    if System.monotonic_time(:millisecond) >= deadline do
      NIF.gpu_clear_cache(gpu_ctx)
      :ok
    else
      {batch, rest} = Enum.split(pids, @oom_batch_size)

      pending =
        Enum.reduce(batch, MapSet.new(), fn pid, set ->
          ref = make_ref()

          if :erlang.garbage_collect(pid, async: ref) do
            MapSet.put(set, ref)
          else
            set
          end
        end)

      await_gc_replies(pending, deadline)
      NIF.gpu_clear_cache(gpu_ctx)

      if enough_headroom?(gpu_ctx, needed_bytes) do
        :ok
      else
        sweep_batches(rest, gpu_ctx, needed_bytes, deadline)
      end
    end
  end

  defp enough_headroom?(_gpu_ctx, 0), do: false

  defp enough_headroom?(gpu_ctx, needed_bytes) do
    info = NIF.gpu_memory_info(gpu_ctx)

    info.memory_limit > 0 and
      info.live_bytes + info.scratch_bytes + needed_bytes <= info.memory_limit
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
