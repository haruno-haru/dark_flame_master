defmodule DarkFlameMasterFormal.FlightHistory do
  @moduledoc false
  use Lynx.Recorder
  use Lynx.Collector

  def init(_arg), do: %{worker_downs: 0}

  def collect({:info, {:DOWN, _ref, :process, _pid, _reason}, _sender}, %{worker_downs: n}) do
    %{worker_downs: n + 1}
  end

  def collect(_event, state), do: state
end

defmodule DarkFlameMasterFormal.CacheSteadyClient do
  @moduledoc false
  use Lynx.Recorder
  use Lynx.Client

  def init(%{coord: coord}, _arg), do: %{coord: coord, ok_count: 0, bad_count: 0}

  def turn(state) do
    res =
      GenServer.call(
        state.coord,
        {:fetch_or_store, :cache, :plan_a, fn -> {:store, :compiled_v1} end},
        :infinity
      )

    case res do
      :compiled_v1 -> {:ok, %{state | ok_count: state.ok_count + 1}}
      _other -> {:ok, %{state | bad_count: state.bad_count + 1}}
    end
  end
end

defmodule DarkFlameMasterFormal.CacheFaultyClient do
  @moduledoc false
  use Lynx.Recorder
  use Lynx.Client

  def init(%{coord: coord}, _arg), do: %{coord: coord, saw_stored: false, violated: false}

  def turn(state) do
    mode =
      choices do
        :store -> :store
        :skip -> :skip
        :crash -> :crash
      end

    fun =
      case mode do
        :store -> fn -> {:store, :compiled_v1} end
        :skip -> fn -> {:skip, :transient_v0} end
        :crash -> fn -> exit(:compiler_oom) end
      end

    case GenServer.call(state.coord, {:fetch_or_store, :cache, :plan_a, fun}, :infinity) do
      :compiled_v1 ->
        {:ok, %{state | saw_stored: true}}

      :transient_v0 ->
        {:ok, %{state | violated: state.violated or state.saw_stored}}

      {:__dfm_reraise__, _kind, _reason, _stack} ->
        {:ok, %{state | violated: state.violated or state.saw_stored}}

      _unexpected ->
        {:ok, %{state | violated: true}}
    end
  end
end

defmodule DarkFlameMasterFormal.RefreshRaceClient do
  @moduledoc false
  use Lynx.Recorder
  use Lynx.Client

  def init(%{coord: coord}, _arg), do: %{coord: coord, ok: true}

  def turn(state) do
    res =
      choices do
        :fetch ->
          GenServer.call(
            state.coord,
            {:fetch_or_store, :cache, :plan_a, fn -> {:store, :v1} end},
            :infinity
          )

        :refresh ->
          GenServer.call(
            state.coord,
            {:force_refresh, :cache, :plan_a, fn -> {:store, :v2} end},
            :infinity
          )
      end

    valid? = res == :v1 or res == :v2
    {:ok, %{state | ok: state.ok and valid?}}
  end
end

defmodule DarkFlameMasterFormal.SingleFlightClient do
  @moduledoc false
  use Lynx.Recorder
  use Lynx.Client

  def init(%{coord: coord}, _arg), do: %{coord: coord, ok: true}

  def turn(state) do
    fun =
      choices do
        :ok -> fn -> :ready end
        :fail -> fn -> exit(:init_failed) end
      end

    valid? =
      case GenServer.call(state.coord, {:single_flight, :runtime_init, fun}, :infinity) do
        :ready -> true
        {:__dfm_reraise__, :exit, :init_failed, _stack} -> true
        _other -> false
      end

    {:ok, %{state | ok: state.ok and valid?}}
  end
end

defmodule DarkFlameMasterFormal.SerializedClient do
  @moduledoc false
  use Lynx.Recorder
  use Lynx.Client

  def init(%{coord: coord}, _arg), do: %{coord: coord, step: 0, ok: true}

  def turn(%{coord: coord, step: step, ok: ok} = state) do
    token = {self(), step}

    valid? =
      choices do
        :ok ->
          res = GenServer.call(coord, {:serialized, :manifest_lock, fn -> token end}, :infinity)
          res == token

        :crash ->
          case GenServer.call(
                 coord,
                 {:serialized, :manifest_lock, fn -> exit({:boom, token}) end},
                 :infinity
               ) do
            {:__dfm_reraise__, :exit, {:boom, ^token}, _stack} -> true
            _other -> false
          end
      end

    {:ok, %{state | step: step + 1, ok: ok and valid?}}
  end
end

defmodule DarkFlameMasterFormal.OomClient do
  @moduledoc false
  use Lynx.Recorder
  use Lynx.Client

  def init(%{coord: coord}, _arg), do: %{coord: coord, ok: true}

  def turn(state) do
    seq =
      choices do
        :seq1 -> 1
        :seq2 -> 2
      end

    res = GenServer.call(state.coord, {:reclaim_oom, :gpu0, 1024, seq}, :infinity)
    valid? = res == :ok or res == :cooldown
    {:ok, %{state | ok: state.ok and valid?}}
  end
end

defmodule DarkFlameMasterFormal.OomHarness do
  @moduledoc false
  use Lynx.Recorder

  def fixed_clock, do: 1_000
  def no_reclaim_collector(_gpu_ctx, _needed_bytes), do: {false, 1}
  def crashing_collector(_gpu_ctx, _needed_bytes), do: exit(:collector_crash)
end

defmodule DarkFlameMasterFormal.OomCooldownClient do
  @moduledoc false
  use Lynx.Recorder
  use Lynx.Client

  def init(%{coord: coord}, _arg), do: %{coord: coord, turn: 0, ok: true}

  def turn(%{coord: coord, turn: 0, ok: ok} = state) do
    res = GenServer.call(coord, {:reclaim_oom, :gpu0, 1024, 1}, :infinity)
    {:ok, %{state | turn: 1, ok: ok and (res == :ok or res == :cooldown)}}
  end

  def turn(%{coord: coord, turn: 1, ok: ok} = state) do
    # Second call with unchanged alloc_seq within cooldown_ms must hit :cooldown.
    res = GenServer.call(coord, {:reclaim_oom, :gpu0, 1024, 1}, :infinity)
    {:ok, %{state | turn: 2, ok: ok and res == :cooldown}}
  end
end

defmodule DarkFlameMasterFormal.CoordinatorProtocolTest do
  use ExUnit.Case, async: true
  use Lynx.Case

  @moduletag timeout: :infinity

  alias DarkFlameMaster.Coordinator

  alias DarkFlameMasterFormal.{
    CacheFaultyClient,
    CacheSteadyClient,
    FlightHistory,
    OomClient,
    OomCooldownClient,
    OomHarness,
    RefreshRaceClient,
    SerializedClient,
    SingleFlightClient
  }

  # Explicit recursive checks avoid pulling Enum into every explored interleaving.
  def all_steady_ok?([]), do: true

  def all_steady_ok?([%{state: %{ok_count: 2, bad_count: 0}} | rest]),
    do: all_steady_ok?(rest)

  def all_steady_ok?(_), do: false

  def none_violated?([]), do: true
  def none_violated?([%{state: %{violated: false}} | rest]), do: none_violated?(rest)
  def none_violated?(_), do: false

  def all_ok?([]), do: true
  def all_ok?([%{state: %{ok: true}} | rest]), do: all_ok?(rest)
  def all_ok?(_), do: false

  def flight_bijection?(state) do
    map_size(state.worker_refs) == map_size(state.in_flight) and
      map_size(state.worker_refs) <= 1
  end

  def flight_settled?([%{state: state}]) do
    map_size(state.in_flight) == 0 and map_size(state.worker_refs) == 0
  end

  def serial_bijection?(state) do
    map_size(state.serial_refs) == map_size(state.serial_active) and
      map_size(state.serial_refs) <= 1
  end

  def serial_settled?([%{state: state}]) do
    map_size(state.serial_active) == 0 and map_size(state.serial_refs) == 0
  end

  def oom_bijection?(state) do
    map_size(state.oom_refs) == map_size(state.oom_workers) and
      map_size(state.oom_refs) <= 1
  end

  def oom_settled?([%{state: state}]) do
    map_size(state.oom_workers) == 0 and map_size(state.oom_refs) == 0
  end

  laws "Coordinator concurrency protocols" do
    dynamic &OomHarness.fixed_clock/0
    dynamic &OomHarness.no_reclaim_collector/2
    dynamic &OomHarness.crashing_collector/2
    cutoff &ArgumentError.exception/1
    cutoff &String.Chars.to_string/1
    cutoff &Kernel.inspect/1
    cutoff &Kernel.inspect/2
    cutoff IO
    cutoff Inspect.Algebra
    cutoff Range
    cutoff &System.monotonic_time/1
    cutoff &:erlang.monotonic_time/1
    cutoff &Application.get_env/3
    cutoff &:application.get_env/3
    cutoff &Process.whereis/1
    cutoff &:erlang.whereis/1
    cutoff &:erlang.processes/0
    cutoff &:ets.whereis/1
    cutoff &:ets.delete_all_objects/1
    cutoff &:erlang.garbage_collect/2
    cutoff &DarkFlameMaster.NIF.gpu_counters/1
    cutoff &DarkFlameMaster.NIF.gpu_clear_cache/1
    cutoff_impls Enumerable, except: [List]

    # 1a. Cache single-flight deduplication (verified inside Lean's kernel):
    # Across every interleaving of 2 concurrent callers doing 2 fetches each,
    # the real Coordinator spawns at most 1 worker (worker_downs <= 1), serves
    # :compiled_v1 to all 4 calls, and leaves zero leaked refs/waiters.
    server_law cache_fetch_or_store_deduplicates_compile,
      servers: [coord: {Coordinator, {:isolated, %{}}}],
      clients: [callers: {CacheSteadyClient, nil}],
      turns: 2,
      instances: 2,
      history: {FlightHistory, nil},
      invariants: [
        coord: flight_bijection?(state) and history.worker_downs <= 1
      ],
      ensures: flight_settled?(servers.coord) and all_steady_ok?(clients.callers),
      proof: ~LEAN"""
      first | lynx_check (depth := 24) | lynx_counterexample (depth := 24)
      """

    # 1b. Cache fetch_or_store under non-deterministic store / skip / worker crash:
    # No caller ever hangs, a worker crash or :skip never poisons a stored entry,
    # and Coordinator ends with zero leaked worker_refs or in_flight waiters.
    server_law cache_fetch_or_store_crash_and_skip_safety,
      servers: [coord: {Coordinator, {:isolated, %{}}}],
      clients: [callers: {CacheFaultyClient, nil}],
      turns: 2,
      instances: 2,
      invariants: [coord: flight_bijection?(state)],
      ensures: flight_settled?(servers.coord) and none_violated?(clients.callers),
      trust: :native,
      proof: ~LEAN"""
      first | lynx_check (depth := 24) | lynx_counterexample (depth := 24)
      """

    # 1c. Concurrent fetch_or_store racing with force_refresh on the same key:
    # Maintains single-worker exclusion and clean waiter/ref cleanup across all schedules.
    server_law cache_force_refresh_race_safety,
      servers: [coord: {Coordinator, {:isolated, %{}}}],
      clients: [callers: {RefreshRaceClient, nil}],
      turns: 2,
      instances: 2,
      invariants: [coord: flight_bijection?(state)],
      ensures: flight_settled?(servers.coord) and all_ok?(clients.callers),
      trust: :native,
      proof: ~LEAN"""
      first | lynx_check (depth := 24) | lynx_counterexample (depth := 24)
      """

    # 2. single_flight broadcasts both values and raised/exited failures to all waiters:
    server_law single_flight_broadcasts_results_and_errors,
      servers: [coord: {Coordinator, {:isolated, %{}}}],
      clients: [callers: {SingleFlightClient, nil}],
      turns: 2,
      instances: 2,
      invariants: [coord: flight_bijection?(state)],
      ensures: flight_settled?(servers.coord) and all_ok?(clients.callers),
      trust: :native,
      proof: ~LEAN"""
      first | lynx_check (depth := 24) | lynx_counterexample (depth := 24)
      """

    # 3. serialized executes per-key FIFO without merging/dropping closures or leaking refs:
    # Each caller verifies it receives its own unique {pid, step} result (or its own crash).
    server_law serialized_fifo_mutual_exclusion_and_delivery,
      servers: [coord: {Coordinator, {:isolated, %{}}}],
      clients: [callers: {SerializedClient, nil}],
      turns: 2,
      instances: 2,
      invariants: [coord: serial_bijection?(state)],
      ensures: serial_settled?(servers.coord) and all_ok?(clients.callers),
      trust: :native,
      proof: ~LEAN"""
      first | lynx_check (depth := 24) | lynx_counterexample (depth := 24)
      """

    # 4a. reclaim_oom coalesces concurrent OOM sweeps and prevents stampede via cooldown:
    # With an unchanged alloc_seq after a non-reclaiming sweep, the 2nd turn hits :cooldown
    # and Coordinator never runs more than 1 collector total (verified in Lean's kernel).
    server_law reclaim_oom_cooldown_suppresses_stampede,
      servers: [
        coord:
          {Coordinator,
           {:isolated,
            %{
              clock: &OomHarness.fixed_clock/0,
              cooldown_ms: 200,
              collect: &OomHarness.no_reclaim_collector/2
            }}}
      ],
      clients: [callers: {OomCooldownClient, nil}],
      turns: 2,
      instances: 2,
      history: {FlightHistory, nil},
      invariants: [
        coord: oom_bijection?(state) and history.worker_downs <= 1
      ],
      ensures: oom_settled?(servers.coord) and all_ok?(clients.callers),
      proof: ~LEAN"""
      first | lynx_check (depth := 24) | lynx_counterexample (depth := 24)
      """

    # 4b. reclaim_oom with mixed alloc_seq callers (bypassing vs hitting cooldown):
    server_law reclaim_oom_mixed_seq_safety,
      servers: [
        coord:
          {Coordinator,
           {:isolated,
            %{
              clock: &OomHarness.fixed_clock/0,
              cooldown_ms: 200,
              collect: &OomHarness.no_reclaim_collector/2
            }}}
      ],
      clients: [callers: {OomClient, nil}],
      turns: 2,
      instances: 2,
      invariants: [coord: oom_bijection?(state)],
      ensures: oom_settled?(servers.coord) and all_ok?(clients.callers),
      trust: :native,
      proof: ~LEAN"""
      first | lynx_check (depth := 24) | lynx_counterexample (depth := 24)
      """

    # 4c. reclaim_oom collector crash unblocks all coalesced waiters and never wedges state:
    server_law reclaim_oom_crash_unblocks_waiters,
      servers: [
        coord:
          {Coordinator,
           {:isolated,
            %{
              clock: &OomHarness.fixed_clock/0,
              cooldown_ms: 200,
              collect: &OomHarness.crashing_collector/2
            }}}
      ],
      clients: [callers: {OomClient, nil}],
      turns: 2,
      instances: 2,
      invariants: [coord: oom_bijection?(state)],
      ensures: oom_settled?(servers.coord) and all_ok?(clients.callers),
      trust: :native,
      proof: ~LEAN"""
      first | lynx_check (depth := 24) | lynx_counterexample (depth := 24)
      """
  end
end
