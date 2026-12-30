defmodule DarkFlameMaster.TieredTable.ExpertSlots do
  @moduledoc """
  Bounded pool of pre-allocated GPU expert weight slots for safe asynchronous
  storage-to-GPU overlap.

  Each slot owns:

    * pre-allocated unified-memory `QuantizedWeight` destination buffers
    * its own dedicated `MTLSharedEvent` with an independent monotonic generation
      counter, preventing out-of-order completion on one slot from overtaking
      another slot's wait fence
    * an explicit ownership state machine (`:idle | {:gathering, ticket, gen} | {:in_use, stream_idx}`)
      that prevents a slot from being overwritten until BOTH the prior I/O
      ticket has been awaited AND the consuming GPU stream has finished reading it

  ## Explicit I/O Failure Boundary

  The NIF signals a slot's shared event even when a storage read fails (so any
  GPU stream already waiting on the event cannot deadlock). Callers with live
  or donated GPU state (such as KV cache or recurrent state) MUST verify I/O
  status via `await_slot_ready/3` (before dispatching cold-weight consumers) or
  `verify_io/2` / `verify_io!/2` (before committing state) so failed reads never
  silently feed uninitialized weights into GPU kernels.
  """

  alias DarkFlameMaster.{GPU, NIF, QuantizedWeight, TieredTable}
  alias DarkFlameMaster.TieredTable.ExpertSelection

  defmodule Slot do
    @moduledoc false
    @enforce_keys [:id, :weights, :dst_bufs, :event, :gen, :state]
    defstruct [:id, :weights, :dst_bufs, :event, :gen, :state, ticket: nil, stream_idx: nil]
  end

  @enforce_keys [:slots, :count, :max_experts, :device_id, :table_indices, :single?]
  defstruct @enforce_keys

  @type slot_id :: non_neg_integer()
  @type slot_state ::
          :idle | {:gathering, reference(), pos_integer()} | {:in_use, non_neg_integer()}

  @type t :: %__MODULE__{
          slots: tuple(),
          count: pos_integer(),
          max_experts: pos_integer(),
          device_id: non_neg_integer(),
          table_indices: [non_neg_integer()],
          single?: boolean()
        }

  @doc """
  Allocates a bounded pool of `count` independent GPU expert slot sets, each
  sized for up to `max_experts` active experts and paired with its own
  `MTLSharedEvent`.

  ## Options

    * `:count` - number of independent slot sets (default `2` for double-buffering)
    * `:table` - `:auto` (default), `:all`, or an integer table index
    * `:device_id` - GPU device index (default `0`)
  """
  @spec new(TieredTable.t(), pos_integer(), keyword()) :: {:ok, t()} | {:error, term()}
  def new(handle, max_experts, opts \\ [])

  def new(%TieredTable{expert_specs: nil}, _max_experts, _opts) do
    raise ArgumentError,
          "ExpertSlots.new/3 requires a handle opened with TieredTable.open_experts/2"
  end

  def new(%TieredTable{expert_specs: metas} = handle, max_experts, opts)
      when is_integer(max_experts) and max_experts > 0 and is_list(opts) do
    opts = Keyword.validate!(opts, count: 2, table: :auto, device_id: 0)
    count = Keyword.fetch!(opts, :count)
    table_opt = Keyword.fetch!(opts, :table)
    device_id = Keyword.fetch!(opts, :device_id)

    unless is_integer(count) and count > 0 do
      raise ArgumentError,
            "ExpertSlots.new/3 :count must be a positive integer, got #{inspect(count)}"
    end

    unless is_integer(device_id) and device_id >= 0 do
      raise ArgumentError,
            "ExpertSlots.new/3 :device_id must be a non-negative integer, got #{inspect(device_id)}"
    end

    {table_indices, single?} = ExpertSelection.resolve_tables!(table_opt, handle.num_tables)

    slots_res =
      Enum.reduce_while(0..(count - 1), {:ok, []}, fn id, {:ok, acc} ->
        with {:ok, weights} <-
               TieredTable.allocate_expert_slots(handle, max_experts,
                 table: table_opt,
                 device_id: device_id
               ),
             {:ok, event} <- GPU.create_event(device_id: device_id) do
          dst_list =
            if single? and match?(%QuantizedWeight{}, weights), do: [weights], else: weights

          dst_bufs = TieredTable.extract_dst_gpu_bufs!(dst_list, table_indices, metas)

          slot = %Slot{
            id: id,
            weights: weights,
            dst_bufs: dst_bufs,
            event: event,
            gen: 0,
            state: :idle,
            ticket: nil,
            stream_idx: nil
          }

          {:cont, {:ok, [slot | acc]}}
        else
          {:error, _reason} = err -> {:halt, err}
        end
      end)

    case slots_res do
      {:ok, slots_rev} ->
        {:ok,
         %__MODULE__{
           slots: slots_rev |> Enum.reverse() |> List.to_tuple(),
           count: count,
           max_experts: max_experts,
           device_id: device_id,
           table_indices: table_indices,
           single?: single?
         }}

      {:error, _reason} = err ->
        err
    end
  end

  def new(_handle, max_experts, _opts) do
    raise ArgumentError,
          "ExpertSlots.new/3 max_experts must be a positive integer, got #{inspect(max_experts)}"
  end

  @doc """
  Same as `new/3`, raising on failure.
  """
  @spec new!(TieredTable.t(), pos_integer(), keyword()) :: t()
  def new!(handle, max_experts, opts \\ []) do
    case new(handle, max_experts, opts) do
      {:ok, pool} -> pool
      {:error, reason} -> raise RuntimeError, "ExpertSlots.new!/3 failed: #{inspect(reason)}"
    end
  end

  @doc """
  Acquires an `:idle` slot, increments that slot's independent generation
  counter, and starts an asynchronous direct-to-GPU gather from `handle` into
  that slot's pre-allocated buffers.

  Accepts either a prepared `%ExpertSelection{}` (zero redundant dedup, sorting,
  binary packing, or index tensor allocation) or raw `expert_indices`
  (`Nx.Tensor` or integer list).

  Returns `{:ok, updated_pool, slot_id, local_indices}` on success, or:

    * `{:error, :no_idle_slots}` when `slot: :auto` finds no `:idle` slot
    * `{:error, {:slot_busy, slot_id, state}}` when an explicitly requested slot is not `:idle`
    * `{:error, {:exceeds_slot_capacity, count, max_experts}}` when active experts exceed slot capacity
    * `{:error, reason}` if the NIF rejects the gather (for example `:closed`)

  ## Options

    * `:slot` - `:auto` (default, selects first `:idle` slot) or explicit `slot_id`
    * `:subset` - `:all` (default), `:resident`, or `:missing` (used with `%ExpertSelection{}`)
    * `:backend` - target backend for `local_indices` when given raw indices (default `Nx.BinaryBackend`)
    * `:deduplicate` - deduplicate raw indices (default `true`)
  """
  @spec start_gather(
          t(),
          TieredTable.t(),
          ExpertSelection.t() | Nx.Tensor.t() | [integer()],
          keyword()
        ) :: {:ok, t(), slot_id(), Nx.Tensor.t()} | {:error, term()}
  def start_gather(pool, handle, selection_or_indices, opts \\ [])

  def start_gather(_pool, %TieredTable{expert_specs: nil}, _selection_or_indices, _opts) do
    raise ArgumentError,
          "ExpertSlots.start_gather/4 requires a handle opened with TieredTable.open_experts/2"
  end

  def start_gather(
        %__MODULE__{} = pool,
        %TieredTable{expert_specs: metas} = handle,
        selection_or_indices,
        opts
      )
      when is_list(opts) do
    opts =
      Keyword.validate!(opts,
        slot: :auto,
        subset: :all,
        backend: Nx.BinaryBackend,
        deduplicate: true
      )

    slot_opt = Keyword.fetch!(opts, :slot)
    subset = Keyword.fetch!(opts, :subset)
    backend = Keyword.fetch!(opts, :backend)
    deduplicate? = Keyword.fetch!(opts, :deduplicate)

    unless subset in [:all, :resident, :missing] do
      raise ArgumentError,
            "ExpertSlots.start_gather/4 :subset must be :all, :resident, or :missing, got #{inspect(subset)}"
    end

    unless is_boolean(deduplicate?) do
      raise ArgumentError,
            "ExpertSlots.start_gather/4 :deduplicate must be a boolean, got #{inspect(deduplicate?)}"
    end

    with {:ok, %Slot{} = slot} <- acquire_idle_slot(pool, slot_opt),
         {:ok, tbl_bin, eid_bin, rows_bin, local_indices} <-
           resolve_gather_inputs(
             pool,
             metas,
             selection_or_indices,
             subset,
             backend,
             deduplicate?
           ) do
      next_gen = slot.gen + 1

      case NIF.tiered_table_gather_slabs_gpu_async(
             handle.ref,
             tbl_bin,
             eid_bin,
             rows_bin,
             slot.dst_bufs,
             slot.event,
             next_gen
           ) do
        {:ok, ticket} ->
          updated_slot = %Slot{
            slot
            | gen: next_gen,
              state: {:gathering, ticket, next_gen},
              ticket: ticket,
              stream_idx: nil
          }

          updated_pool = put_slot(pool, updated_slot)
          {:ok, updated_pool, slot.id, local_indices}

        {:error, _reason} = err ->
          err
      end
    end
  end

  @doc """
  Explicit I/O failure boundary: awaits the slot's asynchronous I/O ticket and
  verifies that every backing read succeeded BEFORE transitioning the slot to
  `{:in_use, stream_idx}` for GPU consumption.

  If any backing read failed (such as `:closed`, `:unexpected_eof`, or
  `{:errno, _}`), returns `{:error, reason}` without marking the slot ready.
  Call `reset_slot/3` to reclaim a failed slot back to `:idle`.

  ## Options

    * `:stream_idx` - consuming GPU stream index (default `0`)
  """
  @spec await_slot_ready(t(), slot_id(), keyword()) :: {:ok, t()} | {:error, term()}
  def await_slot_ready(%__MODULE__{} = pool, slot_id, opts \\ []) when is_list(opts) do
    opts = Keyword.validate!(opts, stream_idx: 0)
    stream_idx = validate_stream_idx!(Keyword.fetch!(opts, :stream_idx), :await_slot_ready)
    %Slot{} = slot = fetch_slot!(pool, slot_id)

    case slot.state do
      {:gathering, ticket, _gen} ->
        case TieredTable.await_async(ticket) do
          :ok ->
            updated = %Slot{
              slot
              | state: {:in_use, stream_idx},
                ticket: nil,
                stream_idx: stream_idx
            }

            {:ok, put_slot(pool, updated)}

          {:error, _reason} = err ->
            err
        end

      other ->
        {:error, {:invalid_slot_state, slot_id, other}}
    end
  end

  @doc """
  Enqueues a GPU-side wait on `slot_id`'s dedicated `MTLSharedEvent` and
  generation on `stream_idx`, allowing GPU work to overlap with remaining I/O.

  Transitions the slot to `{:in_use, stream_idx}` while retaining the unverified
  I/O ticket so callers MUST still establish a failure boundary with
  `verify_io/2` or `verify_io!/2` (and `release_slot/3` will also refuse to
  silently swallow an unverified I/O error).

  ## Options

    * `:stream_idx` - target GPU stream index (default `0`)
  """
  @spec submit_wait(t(), slot_id(), keyword()) :: {:ok, t()} | {:error, term()}
  def submit_wait(%__MODULE__{} = pool, slot_id, opts \\ []) when is_list(opts) do
    opts = Keyword.validate!(opts, stream_idx: 0)
    stream_idx = validate_stream_idx!(Keyword.fetch!(opts, :stream_idx), :submit_wait)
    %Slot{} = slot = fetch_slot!(pool, slot_id)

    case slot.state do
      {:gathering, ticket, gen} ->
        case GPU.stream_wait_event(slot.event, gen,
               device_id: pool.device_id,
               stream_idx: stream_idx
             ) do
          :ok ->
            updated = %Slot{
              slot
              | state: {:in_use, stream_idx},
                ticket: ticket,
                stream_idx: stream_idx
            }

            {:ok, put_slot(pool, updated)}

          {:error, _reason} = err ->
            err
        end

      other ->
        {:error, {:invalid_slot_state, slot_id, other}}
    end
  end

  @doc """
  Awaits and verifies the I/O ticket attached to `slot_id` (for slots that used
  `submit_wait/3`), returning `{:ok, updated_pool}` on success or `{:error, reason}`
  if any disk read failed.
  """
  @spec verify_io(t(), slot_id()) :: {:ok, t()} | {:error, term()}
  def verify_io(%__MODULE__{} = pool, slot_id) do
    %Slot{} = slot = fetch_slot!(pool, slot_id)

    case slot.ticket do
      nil ->
        {:ok, pool}

      ticket ->
        case TieredTable.await_async(ticket) do
          :ok ->
            new_state =
              case slot.state do
                {:gathering, _tk, _gen} -> {:in_use, slot.stream_idx || 0}
                other -> other
              end

            updated = %Slot{
              slot
              | state: new_state,
                ticket: nil,
                stream_idx:
                  case new_state do
                    {:in_use, s} -> s
                    _ -> nil
                  end
            }

            {:ok, put_slot(pool, updated)}

          {:error, _reason} = err ->
            err
        end
    end
  end

  @doc """
  Same as `verify_io/2`, raising `RuntimeError` if storage I/O failed.
  """
  @spec verify_io!(t(), slot_id()) :: t()
  def verify_io!(%__MODULE__{} = pool, slot_id) do
    case verify_io(pool, slot_id) do
      {:ok, updated_pool} ->
        updated_pool

      {:error, reason} ->
        raise RuntimeError, "ExpertSlots slot #{slot_id} storage I/O failed: #{inspect(reason)}"
    end
  end

  @doc """
  Releases `slot_id` back to `:idle` ONLY after BOTH:

    1. any unawaited I/O ticket on the slot has completed, AND
    2. if the slot is `{:in_use, stream_idx}`, the consuming GPU stream has
       finished reading the slot buffers (synchronized via `GPU.sync_stream/1`
       by default, or skipped when `fence: :synced` / `sync: false` is passed
       after an external `GPU.sync/1`).

  If an unverified I/O ticket failed, returns `{:error, reason}` unless
  `allow_io_error: true` is specified (see `reset_slot/3`).
  """
  @spec release_slot(t(), slot_id(), keyword()) :: {:ok, t()} | {:error, term()}
  def release_slot(%__MODULE__{} = pool, slot_id, opts \\ []) when is_list(opts) do
    opts = Keyword.validate!(opts, sync: true, fence: :sync, allow_io_error: false)
    sync? = Keyword.fetch!(opts, :sync)
    fence = Keyword.fetch!(opts, :fence)
    allow_io_error? = Keyword.fetch!(opts, :allow_io_error)

    unless is_boolean(sync?) do
      raise ArgumentError,
            "ExpertSlots.release_slot/3 :sync must be a boolean, got #{inspect(sync?)}"
    end

    unless fence in [:sync, :synced] do
      raise ArgumentError,
            "ExpertSlots.release_slot/3 :fence must be :sync or :synced, got #{inspect(fence)}"
    end

    unless is_boolean(allow_io_error?) do
      raise ArgumentError,
            "ExpertSlots.release_slot/3 :allow_io_error must be a boolean, got #{inspect(allow_io_error?)}"
    end

    %Slot{} = slot = fetch_slot!(pool, slot_id)

    io_res =
      case slot.ticket do
        nil -> :ok
        ticket -> TieredTable.await_async(ticket)
      end

    sync_res =
      case {slot.state, sync? and fence == :sync} do
        {{:in_use, stream_idx}, true} -> sync_consumer_stream(pool.device_id, stream_idx)
        _ -> :ok
      end

    cond do
      sync_res != :ok ->
        sync_res

      io_res != :ok and not allow_io_error? ->
        io_res

      true ->
        updated = %Slot{slot | state: :idle, ticket: nil, stream_idx: nil}
        {:ok, put_slot(pool, updated)}
    end
  end

  @doc """
  Alias for `release_slot/3`: fences/synchronizes GPU consumption and returns
  the slot to `:idle`.
  """
  @spec mark_consumed(t(), slot_id(), keyword()) :: {:ok, t()} | {:error, term()}
  def mark_consumed(%__MODULE__{} = pool, slot_id, opts \\ []) do
    release_slot(pool, slot_id, opts)
  end

  @doc """
  Reclaims a slot back to `:idle` after an explicit I/O failure has been
  handled by the caller, still waiting on any in-flight ticket and syncing any
  consuming GPU stream before allowing reuse.
  """
  @spec reset_slot(t(), slot_id(), keyword()) :: {:ok, t()} | {:error, term()}
  def reset_slot(%__MODULE__{} = pool, slot_id, opts \\ []) when is_list(opts) do
    release_slot(pool, slot_id, Keyword.put(opts, :allow_io_error, true))
  end

  @doc """
  Releases all non-idle slots in `pool` back to `:idle`.
  """
  @spec release_all(t(), keyword()) :: {:ok, t()} | {:error, term()}
  def release_all(%__MODULE__{} = pool, opts \\ []) when is_list(opts) do
    Enum.reduce_while(0..(pool.count - 1), {:ok, pool}, fn id, {:ok, acc} ->
      case slot_state(acc, id) do
        :idle ->
          {:cont, {:ok, acc}}

        _ ->
          case release_slot(acc, id, opts) do
            {:ok, next_pool} -> {:cont, {:ok, next_pool}}
            {:error, _reason} = err -> {:halt, err}
          end
      end
    end)
  end

  @doc """
  Returns the pre-allocated destination `QuantizedWeight` (or list of weights)
  owned by `slot_id`.
  """
  @spec slot_weights(t(), slot_id()) :: QuantizedWeight.t() | [QuantizedWeight.t()]
  def slot_weights(%__MODULE__{} = pool, slot_id) do
    fetch_slot!(pool, slot_id).weights
  end

  @doc """
  Returns the dedicated `MTLSharedEvent` reference owned by `slot_id`.
  """
  @spec slot_event(t(), slot_id()) :: reference()
  def slot_event(%__MODULE__{} = pool, slot_id) do
    fetch_slot!(pool, slot_id).event
  end

  @doc """
  Returns the current monotonic generation counter for `slot_id`.
  """
  @spec slot_gen(t(), slot_id()) :: non_neg_integer()
  def slot_gen(%__MODULE__{} = pool, slot_id) do
    fetch_slot!(pool, slot_id).gen
  end

  @doc """
  Returns the current ownership state of `slot_id`:
  `:idle | {:gathering, ticket, gen} | {:in_use, stream_idx}`.
  """
  @spec slot_state(t(), slot_id()) :: slot_state()
  def slot_state(%__MODULE__{} = pool, slot_id) do
    fetch_slot!(pool, slot_id).state
  end

  @doc """
  Returns the ordered list of currently `:idle` slot IDs.
  """
  @spec idle_slot_ids(t()) :: [slot_id()]
  def idle_slot_ids(%__MODULE__{} = pool) do
    for id <- 0..(pool.count - 1), elem(pool.slots, id).state == :idle, do: id
  end

  ## Helpers

  defp acquire_idle_slot(%__MODULE__{} = pool, :auto) do
    case Enum.find(0..(pool.count - 1), fn id -> elem(pool.slots, id).state == :idle end) do
      nil -> {:error, :no_idle_slots}
      id -> {:ok, elem(pool.slots, id)}
    end
  end

  defp acquire_idle_slot(%__MODULE__{} = pool, slot_id) when is_integer(slot_id) do
    slot = fetch_slot!(pool, slot_id)

    case slot.state do
      :idle -> {:ok, slot}
      busy_state -> {:error, {:slot_busy, slot_id, busy_state}}
    end
  end

  defp acquire_idle_slot(_pool, other) do
    raise ArgumentError,
          "ExpertSlots :slot must be :auto or a valid slot_id, got #{inspect(other)}"
  end

  defp resolve_gather_inputs(
         %__MODULE__{} = pool,
         _metas,
         %ExpertSelection{} = sel,
         subset,
         _backend,
         _deduplicate?
       ) do
    if sel.table_indices != pool.table_indices do
      raise ArgumentError,
            "ExpertSlots.start_gather/4 selection table_indices #{inspect(sel.table_indices)} do not match slot table_indices #{inspect(pool.table_indices)}"
    end

    ids = ExpertSelection.subset_ids(sel, subset)
    count = length(ids)

    if count > pool.max_experts do
      {:error, {:exceeds_slot_capacity, count, pool.max_experts}}
    else
      {:ok, sel.tbl_bin, ExpertSelection.subset_eid_bin(sel, subset), sel.rows_bin,
       ExpertSelection.local_indices(sel, subset)}
    end
  end

  defp resolve_gather_inputs(
         %__MODULE__{} = pool,
         metas,
         expert_indices,
         _subset,
         backend,
         deduplicate?
       ) do
    {raw_ids, idx_shape} = ExpertSelection.extract_indices!(expert_indices, :start_gather)
    num_experts = hd(metas).experts
    {fetch_ids, local_bin} = ExpertSelection.dedup_and_remap(raw_ids, num_experts, deduplicate?)
    count = length(fetch_ids)

    if count > pool.max_experts do
      {:error, {:exceeds_slot_capacity, count, pool.max_experts}}
    else
      {tbl_bin, rows_bin} = ExpertSelection.pack_table_specs(pool.table_indices, metas)
      eid_bin = ExpertSelection.pack_eids(fetch_ids)

      local_indices =
        local_bin
        |> Nx.from_binary({:s, 32}, backend: backend)
        |> Nx.reshape(idx_shape)

      {:ok, tbl_bin, eid_bin, rows_bin, local_indices}
    end
  end

  defp fetch_slot!(%__MODULE__{count: count, slots: slots}, slot_id)
       when is_integer(slot_id) and slot_id >= 0 and slot_id < count do
    elem(slots, slot_id)
  end

  defp fetch_slot!(%__MODULE__{count: count}, slot_id) do
    raise ArgumentError,
          "ExpertSlots invalid slot_id #{inspect(slot_id)}, expected integer in 0..#{count - 1}"
  end

  defp put_slot(%__MODULE__{slots: slots} = pool, %Slot{id: id} = slot) do
    %__MODULE__{pool | slots: put_elem(slots, id, slot)}
  end

  defp validate_stream_idx!(idx, _fun) when is_integer(idx) and idx >= 0, do: idx

  defp validate_stream_idx!(other, fun) do
    raise ArgumentError,
          "ExpertSlots.#{fun}/3 :stream_idx must be a non-negative integer, got #{inspect(other)}"
  end

  defp sync_consumer_stream(device_id, stream_idx) do
    with {:ok, stream_ref} <- GPU.stream(stream_idx, device_id: device_id) do
      GPU.sync_stream(stream_ref)
    end
  end
end
