defmodule DarkFlameMaster.Pftrace do
  @moduledoc """
  Zero-dependency, opt-in Perfetto `.pftrace` protobuf trace writer.

  Encodes `perfetto.protos.Trace` (`TracePacket`, `TrackDescriptor`,
  `CounterDescriptor`, `TrackEvent`, and `DebugAnnotation`) directly to binary
  with no external dependencies. Output files open directly in `ui.perfetto.dev`
  and `trace_processor_shell`.

  All instrumentation helpers (`span/5`, `trace_metal4_plan/4`,
  `trace_tiered_table/5`) are strictly opt-in so disabled execution paths incur
  zero allocation or timing overhead.
  """

  import Bitwise

  alias DarkFlameMaster.{GPU, Metal4Plan, NIF, TieredTable}

  @u32_max 0xFFFFFFFF
  @u64_max 0xFFFFFFFFFFFFFFFF
  @i64_min -9_223_372_036_854_775_808
  @i64_max 9_223_372_036_854_775_807

  # Perfetto protobuf field numbers and enum values.
  @f_trace_packet 1
  @f_packet_timestamp 8
  @f_packet_trusted_seq_id 10
  @f_packet_track_event 11
  @f_packet_track_descriptor 60

  @f_desc_uuid 1
  @f_desc_name 2
  @f_desc_parent_uuid 5
  @f_desc_counter 8

  @f_counter_unit 3
  @f_counter_unit_multiplier 4
  @f_counter_is_incremental 5
  @f_counter_unit_name 6

  @f_event_debug_annotations 4
  @f_event_type 9
  @f_event_track_uuid 11
  @f_event_categories 22
  @f_event_name 23
  @f_event_counter_value 30
  @f_event_double_counter_value 44

  @f_annot_bool 2
  @f_annot_uint 3
  @f_annot_int 4
  @f_annot_double 5
  @f_annot_string 6
  @f_annot_name 10

  @ev_type_slice_begin 1
  @ev_type_slice_end 2
  @ev_type_instant 3
  @ev_type_counter 4

  @wire_varint 0
  @wire_fixed64 1
  @wire_len_delim 2

  @plan_magic 0x344D4644
  @plan_abi 2
  @plan_flag_flush 1
  @plan_flag_concurrent 2
  @plan_hdr_bytes 24
  @plan_cmd_bytes 504
  @plan_max_args 14
  @plan_jit_base 0x8000

  @type track_uuid :: pos_integer()
  @type annotation_value :: boolean() | integer() | float() | String.t() | atom() | nil
  @type annotations :: %{optional(String.t() | atom()) => annotation_value()} | keyword()
  @type counter_unit :: :unspecified | :ns | :count | :bytes

  @type t :: %__MODULE__{
          sequence_id: pos_integer(),
          base_ns: integer(),
          root_uuid: track_uuid() | nil,
          tracks: [map()],
          track_uuids: %{optional(track_uuid()) => true},
          named_tracks: %{optional(term()) => track_uuid()},
          track_watermarks: %{optional(track_uuid()) => non_neg_integer()},
          events: [tuple()],
          next_uuid: pos_integer(),
          next_seq: non_neg_integer()
        }

  defstruct sequence_id: 1,
            base_ns: 0,
            root_uuid: nil,
            tracks: [],
            track_uuids: %{},
            named_tracks: %{},
            track_watermarks: %{},
            events: [],
            next_uuid: 1,
            next_seq: 0

  @doc """
  Creates a new empty trace accumulator.

  ## Options

    * `:sequence_id` - positive 32-bit `trusted_packet_sequence_id` (default `1`)
    * `:base_ns` - monotonic reference timestamp in nanoseconds for live helpers
      (defaults to `System.monotonic_time(:nanosecond)`)
    * `:root_name` - optional top-level `TrackDescriptor` name used as the default
      `parent_uuid` for subsequent tracks
  """
  @spec new(keyword()) :: t()
  def new(opts \\ []) when is_list(opts) do
    opts = Keyword.validate!(opts, sequence_id: 1, base_ns: nil, root_name: nil)
    seq_id = validate_u32_pos!(opts[:sequence_id], :sequence_id)

    base_ns =
      case opts[:base_ns] do
        nil ->
          System.monotonic_time(:nanosecond)

        v when is_integer(v) ->
          v

        other ->
          raise ArgumentError, "Pftrace.new/1 :base_ns must be an integer, got #{inspect(other)}"
      end

    trace = %__MODULE__{sequence_id: seq_id, base_ns: base_ns}

    case opts[:root_name] do
      nil ->
        trace

      root_name ->
        {trace, root_uuid} = define_track(trace, root_name, parent_uuid: nil)
        %{trace | root_uuid: root_uuid}
    end
  end

  @doc """
  Registers a `TrackDescriptor` on `trace` and returns `{trace, uuid}`.

  ## Options

    * `:uuid` - explicit positive 64-bit integer UUID (auto-allocated if omitted)
    * `:parent_uuid` - parent track UUID (defaults to `trace.root_uuid`, or `nil`)
    * `:counter` - `false` (default), `true`, or keyword options for
      `CounterDescriptor`: `:unit` (`:unspecified | :ns | :count | :bytes`),
      `:unit_name`, `:unit_multiplier`, `:is_incremental`
  """
  @spec define_track(t(), String.t(), keyword()) :: {t(), track_uuid()}
  def define_track(%__MODULE__{} = trace, name, opts \\ []) when is_list(opts) do
    validate_utf8!(name, :name)
    opts = Keyword.validate!(opts, uuid: nil, parent_uuid: :default, counter: false)

    {uuid, next_uuid} =
      case opts[:uuid] do
        nil ->
          allocated = allocate_uuid(trace.next_uuid, trace.track_uuids)
          {allocated, allocated + 1}

        explicit ->
          u = validate_u64_pos!(explicit, :uuid)

          if Map.has_key?(trace.track_uuids, u),
            do: raise(ArgumentError, "Pftrace.define_track/3 duplicate uuid #{u}")

          {u, max(trace.next_uuid, u + 1)}
      end

    parent_uuid =
      case opts[:parent_uuid] do
        :default -> trace.root_uuid
        nil -> nil
        p -> validate_u64_pos!(p, :parent_uuid)
      end

    descriptor = %{
      uuid: uuid,
      name: name,
      parent_uuid: parent_uuid,
      counter: normalize_counter_opts!(opts[:counter])
    }

    updated = %{
      trace
      | tracks: [descriptor | trace.tracks],
        track_uuids: Map.put(trace.track_uuids, uuid, true),
        next_uuid: next_uuid
    }

    {updated, uuid}
  end

  @doc """
  Records a paired `TYPE_SLICE_BEGIN` / `TYPE_SLICE_END` interval `[start_ns, end_ns]`
  on `track_uuid`.

  Options: `:category`, `:categories`, `:annotations`.
  """
  @spec slice(t(), track_uuid(), String.t(), non_neg_integer(), non_neg_integer(), keyword()) ::
          t()
  def slice(%__MODULE__{} = trace, track_uuid, name, start_ns, end_ns, opts \\ [])
      when is_list(opts) do
    uuid = validate_u64_pos!(track_uuid, :track_uuid)
    validate_utf8!(name, :name)
    s_ns = validate_u64_nonneg!(start_ns, :start_ns)
    e_ns = validate_u64_nonneg!(end_ns, :end_ns)

    if e_ns < s_ns,
      do: raise(ArgumentError, "Pftrace.slice/6 requires end_ns (#{e_ns}) >= start_ns (#{s_ns})")

    {categories, annots} = normalize_event_opts!(opts)
    seq = trace.next_seq

    begin_pkt =
      encode_event_pkt(
        s_ns,
        trace.sequence_id,
        @ev_type_slice_begin,
        uuid,
        name,
        categories,
        annots,
        nil
      )

    end_pkt =
      encode_event_pkt(e_ns, trace.sequence_id, @ev_type_slice_end, uuid, nil, [], [], nil)

    # Sort key `{ts, kind_rank, tie_seq, sub}` ensures prior END closes before adjacent BEGIN,
    # nested slices sharing an END close LIFO (`-seq`), and zero-duration slices stay paired.
    {begin_key, end_key} =
      if s_ns == e_ns,
        do: {{s_ns, 1, seq, 0}, {e_ns, 1, seq, 1}},
        else: {{s_ns, 2, seq, 0}, {e_ns, 0, -seq, 0}}

    %{
      trace
      | events: [{end_key, end_pkt}, {begin_key, begin_pkt} | trace.events],
        next_seq: seq + 1
    }
  end

  @doc """
  Records a `TYPE_INSTANT` marker event at `ts_ns` on `track_uuid`.
  """
  @spec instant(t(), track_uuid(), String.t(), non_neg_integer(), keyword()) :: t()
  def instant(%__MODULE__{} = trace, track_uuid, name, ts_ns, opts \\ []) when is_list(opts) do
    uuid = validate_u64_pos!(track_uuid, :track_uuid)
    validate_utf8!(name, :name)
    t_ns = validate_u64_nonneg!(ts_ns, :ts_ns)
    {categories, annots} = normalize_event_opts!(opts)
    seq = trace.next_seq

    pkt =
      encode_event_pkt(
        t_ns,
        trace.sequence_id,
        @ev_type_instant,
        uuid,
        name,
        categories,
        annots,
        nil
      )

    %{trace | events: [{{t_ns, 1, seq, 0}, pkt} | trace.events], next_seq: seq + 1}
  end

  @doc """
  Records a `TYPE_COUNTER` sample at `ts_ns` on `track_uuid` (int64 or IEEE-754 double).
  """
  @spec counter(t(), track_uuid(), non_neg_integer(), integer() | float(), keyword()) :: t()
  def counter(%__MODULE__{} = trace, track_uuid, ts_ns, value, opts \\ []) when is_list(opts) do
    uuid = validate_u64_pos!(track_uuid, :track_uuid)
    t_ns = validate_u64_nonneg!(ts_ns, :ts_ns)
    val_spec = validate_counter_value!(value)
    {categories, annots} = normalize_event_opts!(opts)
    seq = trace.next_seq

    pkt =
      encode_event_pkt(
        t_ns,
        trace.sequence_id,
        @ev_type_counter,
        uuid,
        nil,
        categories,
        annots,
        val_spec
      )

    %{trace | events: [{{t_ns, 1, seq, 0}, pkt} | trace.events], next_seq: seq + 1}
  end

  @doc """
  Measures wall-clock execution of `fun` relative to `trace.base_ns` and records
  the slice on `track_uuid`, returning `{result, trace}`.
  """
  @spec span(t(), track_uuid(), String.t(), keyword(), (-> result)) :: {result, t()}
        when result: term()
  def span(%__MODULE__{} = trace, track_uuid, name, opts \\ [], fun)
      when is_list(opts) and is_function(fun, 0) do
    t0 = relative_now_ns(trace)
    result = fun.()
    t1 = max(t0, relative_now_ns(trace))
    {result, slice(trace, track_uuid, name, t0, t1, opts)}
  end

  @doc """
  Builds a `%Pftrace{}` from a declarative sequence of track and event tuples or maps.
  """
  @spec from_events(Enumerable.t(), keyword()) :: t()
  def from_events(events, opts \\ []) when is_list(opts) do
    Enum.reduce(events, new(opts), &apply_event_entry/2)
  end

  @doc """
  Opt-in live Metal 4 execution tracer around a 0-arity `fun`.

  Captures wall time alongside native Metal 4 bridge deltas (`gpu_time_ns`,
  `host_encode_ns`, `exec_count`, `dispatch_count`, `cb_commit_count`,
  `concurrent_exec_count`, `concurrent_barrier_count`), plus optional plan
  command and hazard-batch metadata when `:plan_bin` or `:plan` is supplied.
  """
  @spec trace_metal4_plan(t(), String.t(), (-> result), keyword()) :: {result, t()}
        when result: term()
  def trace_metal4_plan(%__MODULE__{} = trace, label, fun, opts \\ [])
      when is_function(fun, 0) and is_list(opts) do
    validate_utf8!(label, :label)

    opts =
      Keyword.validate!(opts,
        sync: true,
        device_id: 0,
        gpu_ctx: nil,
        plan_bin: nil,
        plan: nil,
        dims: {},
        category: "metal4",
        annotations: [],
        bridge_info_fun: nil,
        sync_fun: nil
      )

    category = opts[:category]
    extra_annots = normalize_annotations_list!(opts[:annotations])

    info_fun =
      resolve_fun!(opts[:bridge_info_fun], 0, &GPU.metal4_bridge_info/0, :bridge_info_fun)

    sync_fn =
      build_sync_fun(opts[:sync_fun], opts[:sync] == true, opts[:gpu_ctx], opts[:device_id])

    plan_summary = resolve_plan_summary(opts[:plan_bin], opts[:plan], opts[:dims])

    sync_fn.()
    before_info = safe_info(info_fun)
    t0 = relative_now_ns(trace)

    result = fun.()

    sync_fn.()
    t1 = max(t0, relative_now_ns(trace))
    after_info = safe_info(info_fun)

    gpu_ns = counter_delta(before_info, after_info, :gpu_time_ns)
    host_encode_ns = counter_delta(before_info, after_info, :host_encode_ns)
    exec_delta = counter_delta(before_info, after_info, :exec_count)
    dispatch_delta = counter_delta(before_info, after_info, :dispatch_count)
    cb_commit_delta = counter_delta(before_info, after_info, :cb_commit_count)
    concurrent_exec_delta = counter_delta(before_info, after_info, :concurrent_exec_count)
    concurrent_barrier_delta = counter_delta(before_info, after_info, :concurrent_barrier_count)

    annots =
      [
        {"gpu_time_ns", gpu_ns},
        {"host_encode_ns", host_encode_ns},
        {"exec_count", exec_delta},
        {"dispatch_count", dispatch_delta},
        {"cb_commit_count", cb_commit_delta},
        {"concurrent_exec_count", concurrent_exec_delta},
        {"concurrent_barrier_count", concurrent_barrier_delta},
        {"api_version", Map.get(after_info, :api_version)},
        {"gpu_arch", non_empty_string(Map.get(after_info, :gpu_arch))}
      ] ++ plan_annotations(plan_summary) ++ extra_annots

    {trace, wall_uuid} = ensure_named_track(trace, :metal4_wall, "Metal 4 Wall", [])
    {trace, enc_uuid} = ensure_named_track(trace, :metal4_encode, "Metal 4 Host Encode", [])
    {trace, gpu_uuid} = ensure_named_track(trace, :metal4_gpu, "Metal 4 GPU", [])

    {trace, gpu_cnt_uuid} =
      ensure_named_track(trace, :metal4_gpu_ns, "Metal 4 GPU Time (ns)", counter: [unit: :ns])

    {trace, disp_cnt_uuid} =
      ensure_named_track(trace, :metal4_dispatches, "Metal 4 Dispatches", counter: [unit: :count])

    trace =
      trace
      |> slice(wall_uuid, label, t0, t1, category: category, annotations: annots)
      |> counter(gpu_cnt_uuid, t1, gpu_ns, category: category)
      |> counter(disp_cnt_uuid, t1, dispatch_delta, category: category)
      |> maybe_record_encode_slice(
        enc_uuid,
        label,
        t0,
        t1,
        host_encode_ns,
        dispatch_delta,
        category
      )
      |> maybe_record_gpu_slice(gpu_uuid, label, t0, t1, gpu_ns, category, annots)
      |> maybe_record_barriers(t1, concurrent_exec_delta, concurrent_barrier_delta, category)

    {result, trace}
  end

  @doc """
  Opt-in live `TieredTable` I/O tracer around a 0-arity `fun`.

  Snapshots `TieredTable.stats/1` before and after `fun` to record I/O stall
  duration, cache hits/misses, direct disk bytes read, and host cache occupancy.
  """
  @spec trace_tiered_table(t(), TieredTable.t() | term(), String.t(), (-> result), keyword()) ::
          {result, t()}
        when result: term()
  def trace_tiered_table(%__MODULE__{} = trace, table, label, fun, opts \\ [])
      when is_function(fun, 0) and is_list(opts) do
    validate_utf8!(label, :label)
    opts = Keyword.validate!(opts, category: "tiered_io", annotations: [], stats_fun: nil)
    category = opts[:category]
    extra_annots = normalize_annotations_list!(opts[:annotations])
    stats_fn = resolve_fun!(opts[:stats_fun], 1, &TieredTable.stats/1, :stats_fun)

    before_stats = stats_fn.(table)
    t0 = relative_now_ns(trace)
    result = fun.()
    t1 = max(t0, relative_now_ns(trace))
    after_stats = stats_fn.(table)

    hits_delta = counter_delta(before_stats, after_stats, :hits)
    misses_delta = counter_delta(before_stats, after_stats, :misses)
    disk_bytes_delta = counter_delta(before_stats, after_stats, :disk_read_bytes)
    cache_bytes = Map.get(after_stats, :cache_bytes, 0)

    annots =
      [
        {"hits", hits_delta},
        {"misses", misses_delta},
        {"disk_read_bytes", disk_bytes_delta},
        {"prefetches", counter_delta(before_stats, after_stats, :prefetches)},
        {"io_uring_reads", counter_delta(before_stats, after_stats, :io_uring_reads)},
        {"cache_bytes", cache_bytes},
        {"protected_bytes", Map.get(after_stats, :protected_bytes, 0)},
        {"probationary_bytes", Map.get(after_stats, :probationary_bytes, 0)}
      ] ++ extra_annots

    {trace, io_uuid} = ensure_named_track(trace, :tiered_io, "TieredTable I/O", [])

    {trace, disk_uuid} =
      ensure_named_track(trace, :tiered_disk_bytes, "TieredTable Disk Read (bytes)",
        counter: [unit: :bytes]
      )

    {trace, miss_uuid} =
      ensure_named_track(trace, :tiered_misses, "TieredTable Cache Misses",
        counter: [unit: :count]
      )

    {trace, occ_uuid} =
      ensure_named_track(trace, :tiered_cache_bytes, "TieredTable Cache Occupancy (bytes)",
        counter: [unit: :bytes]
      )

    trace =
      trace
      |> slice(io_uuid, label, t0, t1, category: category, annotations: annots)
      |> counter(disk_uuid, t1, disk_bytes_delta, category: category)
      |> counter(miss_uuid, t1, misses_delta, category: category)
      |> counter(occ_uuid, t1, cache_bytes, category: category)

    {result, trace}
  end

  @doc """
  Decodes header, commands, and hazard-separated concurrent batches from an
  encoded `Metal4Plan` binary.
  """
  @spec inspect_metal4_plan(binary()) :: {:ok, map()} | {:error, term()}
  def inspect_metal4_plan(
        <<@plan_magic::unsigned-little-32, abi::unsigned-little-32, ncmd::unsigned-little-32,
          flags::unsigned-little-32, scratch_bytes::unsigned-little-64, rest::binary>>
      ) do
    expected_bytes = ncmd * @plan_cmd_bytes

    cond do
      abi != @plan_abi ->
        {:error, {:unsupported_plan_abi, abi}}

      byte_size(rest) != expected_bytes ->
        {:error, {:invalid_plan_size, byte_size(rest), expected_bytes}}

      true ->
        concurrent? = (flags &&& @plan_flag_concurrent) != 0
        raw_cmds = decode_plan_cmds(rest, ncmd, [])
        {commands, batch_count} = assign_hazard_batches(raw_cmds, concurrent?)

        {:ok,
         %{
           abi: abi,
           command_count: ncmd,
           concurrent?: concurrent?,
           flush?: (flags &&& @plan_flag_flush) != 0,
           scratch_bytes: scratch_bytes,
           batch_count: batch_count,
           commands: commands
         }}
    end
  end

  def inspect_metal4_plan(bin) when is_binary(bin) do
    if byte_size(bin) < @plan_hdr_bytes,
      do: {:error, :truncated_plan_header},
      else: {:error, :invalid_plan_magic}
  end

  @doc """
  Encodes `trace` into a Perfetto `.pftrace` protobuf binary.
  """
  @spec encode(t()) :: binary()
  def encode(%__MODULE__{} = trace) do
    descriptors =
      trace.tracks
      |> Enum.reverse()
      |> Enum.map(&field_bytes(@f_trace_packet, encode_descriptor_pkt(&1)))

    events =
      trace.events
      |> Enum.sort_by(&elem(&1, 0))
      |> Enum.map(fn {_key, pkt} -> field_bytes(@f_trace_packet, pkt) end)

    IO.iodata_to_binary([descriptors, events])
  end

  @doc """
  Encodes `trace` and writes the `.pftrace` binary to `path`.
  """
  @spec write!(t(), Path.t()) :: :ok
  def write!(%__MODULE__{} = trace, path) when is_binary(path) do
    File.write!(path, encode(trace))
  end

  ## Track & Event Helpers

  defp ensure_named_track(%__MODULE__{named_tracks: named} = trace, key, name, opts) do
    case Map.fetch(named, key) do
      {:ok, uuid} ->
        {trace, uuid}

      :error ->
        {trace, uuid} = define_track(trace, name, opts)
        {%{trace | named_tracks: Map.put(trace.named_tracks, key, uuid)}, uuid}
    end
  end

  defp maybe_record_encode_slice(trace, _uuid, _label, _t0, _t1, 0, _disp, _cat), do: trace

  defp maybe_record_encode_slice(trace, uuid, label, t0, t1, enc_ns, disp_delta, cat) do
    enc_start = max(t0, Map.get(trace.track_watermarks, uuid, 0))
    enc_end = max(enc_start, min(enc_start + enc_ns, max(t1, enc_start)))

    trace
    |> slice(uuid, "#{label} [encode]", enc_start, enc_end,
      category: cat,
      annotations: [{"host_encode_ns", enc_ns}, {"dispatch_count", disp_delta}]
    )
    |> put_watermark(uuid, enc_end)
  end

  defp maybe_record_gpu_slice(trace, _uuid, _label, _t0, _t1, 0, _cat, _annots), do: trace

  defp maybe_record_gpu_slice(trace, uuid, label, t0, t1, gpu_ns, cat, annots) do
    ideal_start = if t1 - t0 >= gpu_ns, do: t1 - gpu_ns, else: t0
    gpu_start = max(Map.get(trace.track_watermarks, uuid, 0), ideal_start)
    gpu_end = gpu_start + gpu_ns

    trace
    |> slice(uuid, "#{label} [gpu]", gpu_start, gpu_end, category: cat, annotations: annots)
    |> put_watermark(uuid, gpu_end)
  end

  defp maybe_record_barriers(trace, _t1, 0, 0, _cat), do: trace

  defp maybe_record_barriers(trace, t1, _conc_exec, barriers, cat) do
    {trace, uuid} =
      ensure_named_track(trace, :metal4_barriers, "Metal 4 Concurrent Barriers",
        counter: [unit: :count]
      )

    counter(trace, uuid, t1, barriers, category: cat)
  end

  defp put_watermark(%__MODULE__{} = trace, uuid, end_ns) do
    %{trace | track_watermarks: Map.put(trace.track_watermarks, uuid, end_ns)}
  end

  defp apply_event_entry({:track, uuid, name}, trace),
    do: elem(define_track(trace, name, uuid: uuid), 0)

  defp apply_event_entry({:track, uuid, name, opts}, trace) when is_list(opts),
    do: elem(define_track(trace, name, Keyword.put(opts, :uuid, uuid)), 0)

  defp apply_event_entry({:slice, uuid, name, s, e}, trace), do: slice(trace, uuid, name, s, e)

  defp apply_event_entry({:slice, uuid, name, s, e, opts}, trace),
    do: slice(trace, uuid, name, s, e, opts)

  defp apply_event_entry({:counter, uuid, ts, val}, trace), do: counter(trace, uuid, ts, val)

  defp apply_event_entry({:counter, uuid, ts, val, opts}, trace),
    do: counter(trace, uuid, ts, val, opts)

  defp apply_event_entry({:instant, uuid, name, ts}, trace), do: instant(trace, uuid, name, ts)

  defp apply_event_entry({:instant, uuid, name, ts, opts}, trace),
    do: instant(trace, uuid, name, ts, opts)

  defp apply_event_entry(%{type: :track, name: name} = e, trace) do
    opts =
      []
      |> maybe_put(:uuid, Map.get(e, :uuid))
      |> maybe_put(:parent_uuid, Map.get(e, :parent_uuid, :default))
      |> maybe_put(:counter, Map.get(e, :counter, false))

    elem(define_track(trace, name, opts), 0)
  end

  defp apply_event_entry(%{type: :slice, track_uuid: u, name: n, start_ns: s, end_ns: e} = m, tr),
    do: slice(tr, u, n, s, e, map_event_opts(m))

  defp apply_event_entry(%{type: :counter, track_uuid: u, ts_ns: ts, value: v} = m, tr),
    do: counter(tr, u, ts, v, map_event_opts(m))

  defp apply_event_entry(%{type: :instant, track_uuid: u, name: n, ts_ns: ts} = m, tr),
    do: instant(tr, u, n, ts, map_event_opts(m))

  defp apply_event_entry(other, _trace),
    do: raise(ArgumentError, "Pftrace.from_events/2 unsupported entry: #{inspect(other)}")

  defp map_event_opts(m) do
    []
    |> maybe_put(:category, Map.get(m, :category))
    |> maybe_put(:categories, Map.get(m, :categories))
    |> maybe_put(:annotations, Map.get(m, :annotations))
  end

  defp maybe_put(opts, _k, nil), do: opts
  defp maybe_put(opts, k, v), do: Keyword.put(opts, k, v)

  ## Metal 4 Plan Inspection & Live Helpers

  defp resolve_fun!(nil, _arity, default, _opt), do: default
  defp resolve_fun!(f, arity, _default, _opt) when is_function(f, arity), do: f

  defp resolve_fun!(other, arity, _default, opt) do
    raise ArgumentError, ":#{opt} must be a #{arity}-arity function, got #{inspect(other)}"
  end

  defp build_sync_fun(f, _sync?, _ctx, _dev) when is_function(f, 0), do: f
  defp build_sync_fun(nil, false, _ctx, _dev), do: fn -> :ok end

  defp build_sync_fun(nil, true, ctx, _dev) when is_reference(ctx),
    do: fn -> NIF.gpu_sync(ctx) end

  defp build_sync_fun(nil, true, nil, device_id) do
    fn ->
      try do
        GPU.sync(device_id: device_id)
      rescue
        _ -> :ok
      catch
        _, _ -> :ok
      end
    end
  end

  defp build_sync_fun(other, _sync?, _ctx, _dev),
    do: raise(ArgumentError, ":sync_fun must be a 0-arity function, got #{inspect(other)}")

  defp safe_info(info_fun) do
    case info_fun.() do
      %{} = map -> map
      _ -> %{}
    end
  rescue
    _ -> %{}
  catch
    _, _ -> %{}
  end

  defp resolve_plan_summary(bin, _plan, _dims) when is_binary(bin) do
    case inspect_metal4_plan(bin) do
      {:ok, summary} -> summary
      {:error, _} -> nil
    end
  end

  defp resolve_plan_summary(nil, %Metal4Plan{} = plan, dims) when is_tuple(dims) do
    case Metal4Plan.encode(plan, dims) do
      {:ok, bin, _scr} -> resolve_plan_summary(bin, nil, dims)
      _ -> nil
    end
  end

  defp resolve_plan_summary(nil, nil, _dims), do: nil

  defp resolve_plan_summary(bin, plan, _dims) do
    raise ArgumentError,
          "Pftrace.trace_metal4_plan/4 invalid :plan_bin (#{inspect(bin)}) or :plan (#{inspect(plan)})"
  end

  defp plan_annotations(nil), do: []

  defp plan_annotations(summary) do
    unique_kernels =
      summary.commands
      |> Enum.map(& &1.kernel_id)
      |> Enum.uniq()
      |> Enum.take(16)
      |> Enum.map_join(",", &Integer.to_string/1)

    [
      {"plan_commands", summary.command_count},
      {"plan_concurrent", summary.concurrent?},
      {"plan_batches", summary.batch_count},
      {"plan_scratch_bytes", summary.scratch_bytes},
      {"plan_jit_commands", Enum.count(summary.commands, & &1.jit?)},
      {"plan_kernel_ids", unique_kernels}
    ]
  end

  defp decode_plan_cmds(<<>>, 0, acc), do: Enum.reverse(acc)

  defp decode_plan_cmds(
         <<kid::unsigned-little-16, _kip::unsigned-little-16, nargs::unsigned-8,
           _plen::unsigned-8, _aa::unsigned-8, _ab::unsigned-8, _cf::unsigned-little-32,
           _res::unsigned-little-32, gx::unsigned-little-32, gy::unsigned-little-32,
           gz::unsigned-little-32, tx::unsigned-little-32, ty::unsigned-little-32,
           tz::unsigned-little-32, args_bin::binary-size(336), _params::binary-size(128),
           rest::binary>>,
         rem_cmds,
         acc
       )
       when rem_cmds > 0 do
    clamped = min(nargs, @plan_max_args)

    cmd = %{
      kernel_id: kid,
      jit?: kid >= @plan_jit_base,
      nargs: clamped,
      grid: {gx, gy, gz},
      tg: {tx, ty, tz},
      args: decode_plan_args(args_bin, clamped, [])
    }

    decode_plan_cmds(rest, rem_cmds - 1, [cmd | acc])
  end

  defp decode_plan_args(_bin, 0, acc), do: Enum.reverse(acc)

  defp decode_plan_args(
         <<space::unsigned-8, flags::unsigned-8, slot::unsigned-little-16,
           _pad::unsigned-little-32, offset::unsigned-little-64, length::unsigned-little-64,
           rest::binary>>,
         rem_args,
         acc
       ) do
    decode_plan_args(rest, rem_args - 1, [
      %{space: space, flags: flags, slot: slot, offset: offset, length: length} | acc
    ])
  end

  defp assign_hazard_batches([], _concurrent?), do: {[], 0}

  defp assign_hazard_batches(cmds, false) do
    annotated =
      cmds
      |> Enum.with_index()
      |> Enum.map(fn {cmd, idx} -> cmd |> Map.delete(:args) |> Map.put(:batch_index, idx) end)

    {annotated, length(annotated)}
  end

  defp assign_hazard_batches(cmds, true) do
    {rev_cmds, batch_idx, _reads, _writes} =
      Enum.reduce(cmds, {[], 0, [], []}, fn cmd, {acc, cur_batch, reads, writes} ->
        {cmd_r, cmd_w} = split_cmd_ranges(cmd.args)

        hazard? =
          ranges_conflict?(cmd_r, writes) or
            ranges_conflict?(cmd_w, writes) or
            ranges_conflict?(cmd_w, reads)

        {next_batch, next_r, next_w} =
          if hazard?,
            do: {cur_batch + 1, cmd_r, cmd_w},
            else: {cur_batch, cmd_r ++ reads, cmd_w ++ writes}

        entry = cmd |> Map.delete(:args) |> Map.put(:batch_index, next_batch)
        {[entry | acc], next_batch, next_r, next_w}
      end)

    {Enum.reverse(rev_cmds), batch_idx + 1}
  end

  defp split_cmd_ranges(args) do
    Enum.reduce(args, {[], []}, fn arg, {reads, writes} ->
      if arg.space == 0 or arg.length == 0 do
        {reads, writes}
      else
        range = {arg.space, arg.slot, arg.offset, arg.offset + arg.length}
        reads = if (arg.flags &&& 1) != 0, do: [range | reads], else: reads
        writes = if (arg.flags &&& 2) != 0, do: [range | writes], else: writes
        {reads, writes}
      end
    end)
  end

  defp ranges_conflict?([], _rhs), do: false
  defp ranges_conflict?(_lhs, []), do: false

  defp ranges_conflict?(lhs, rhs) do
    Enum.any?(lhs, fn {sp1, sl1, s1, e1} ->
      Enum.any?(rhs, fn {sp2, sl2, s2, e2} ->
        sp1 == sp2 and sl1 == sl2 and s1 < e2 and s2 < e1
      end)
    end)
  end

  defp counter_delta(before_map, after_map, key) do
    b = Map.get(before_map, key, 0)
    a = Map.get(after_map, key, 0)
    if is_integer(a) and is_integer(b) and a >= b, do: a - b, else: 0
  end

  defp relative_now_ns(%__MODULE__{base_ns: base_ns}),
    do: max(System.monotonic_time(:nanosecond) - base_ns, 0)

  defp non_empty_string(s) when is_binary(s) and byte_size(s) > 0, do: s
  defp non_empty_string(_), do: nil

  ## Protobuf Wire Encoder

  defp encode_descriptor_pkt(desc) do
    inner = [
      field_varint(@f_desc_uuid, desc.uuid),
      field_bytes(@f_desc_name, desc.name),
      if(desc.parent_uuid, do: field_varint(@f_desc_parent_uuid, desc.parent_uuid), else: []),
      if(desc.counter, do: encode_counter_desc(desc.counter), else: [])
    ]

    field_bytes(@f_packet_track_descriptor, inner)
  end

  defp encode_counter_desc(cnt) do
    unit_code =
      case cnt.unit do
        :unspecified -> 0
        :ns -> 1
        :count -> 2
        :bytes -> 3
      end

    inner = [
      if(unit_code != 0, do: field_varint(@f_counter_unit, unit_code), else: []),
      if(cnt.unit_multiplier,
        do: field_int64(@f_counter_unit_multiplier, cnt.unit_multiplier),
        else: []
      ),
      if(cnt.is_incremental, do: field_varint(@f_counter_is_incremental, 1), else: []),
      if(cnt.unit_name, do: field_bytes(@f_counter_unit_name, cnt.unit_name), else: [])
    ]

    field_bytes(@f_desc_counter, inner)
  end

  defp encode_event_pkt(ts_ns, seq_id, ev_type, track_uuid, name, categories, annots, cnt_val) do
    ev_inner = [
      field_varint(@f_event_type, ev_type),
      field_varint(@f_event_track_uuid, track_uuid),
      Enum.map(categories, &field_bytes(@f_event_categories, &1)),
      if(name, do: field_bytes(@f_event_name, name), else: []),
      encode_counter_val(cnt_val),
      Enum.map(annots, &encode_annotation/1)
    ]

    [
      field_varint(@f_packet_timestamp, ts_ns),
      field_varint(@f_packet_trusted_seq_id, seq_id),
      field_bytes(@f_packet_track_event, ev_inner)
    ]
  end

  defp encode_counter_val(nil), do: []
  defp encode_counter_val({:int, v}), do: field_int64(@f_event_counter_value, v)
  defp encode_counter_val({:double, v}), do: field_double(@f_event_double_counter_value, v)

  defp encode_annotation({key, val}) do
    val_field =
      cond do
        is_boolean(val) -> field_varint(@f_annot_bool, if(val, do: 1, else: 0))
        is_integer(val) and val <= @i64_max -> field_int64(@f_annot_int, val)
        is_integer(val) -> field_varint(@f_annot_uint, val)
        is_float(val) -> field_double(@f_annot_double, val)
        is_binary(val) -> field_bytes(@f_annot_string, val)
      end

    field_bytes(@f_event_debug_annotations, [field_bytes(@f_annot_name, key), val_field])
  end

  defp field_varint(field, val), do: [encode_tag(field, @wire_varint), encode_varint(val)]

  defp field_int64(field, val),
    do: [encode_tag(field, @wire_varint), encode_varint(band(val, @u64_max))]

  defp field_double(field, val), do: [encode_tag(field, @wire_fixed64), <<val::float-little-64>>]

  defp field_bytes(field, payload),
    do: [encode_tag(field, @wire_len_delim), encode_varint(IO.iodata_length(payload)), payload]

  defp encode_tag(field, wire_type), do: encode_varint(field <<< 3 ||| wire_type)
  defp encode_varint(n) when n < 128, do: <<n>>
  defp encode_varint(n), do: encode_varint_acc(n, [])
  defp encode_varint_acc(n, acc) when n < 128, do: Enum.reverse([n | acc])
  defp encode_varint_acc(n, acc), do: encode_varint_acc(n >>> 7, [(n &&& 0x7F) ||| 0x80 | acc])

  ## Validation Helpers

  defp allocate_uuid(cand, existing) do
    if Map.has_key?(existing, cand),
      do: allocate_uuid(cand + 1, existing),
      else: validate_u64_pos!(cand, :uuid)
  end

  defp validate_u32_pos!(v, _) when is_integer(v) and v >= 1 and v <= @u32_max, do: v

  defp validate_u32_pos!(v, f),
    do: raise(ArgumentError, "Pftrace #{f} must be in 1..#{@u32_max}, got #{inspect(v)}")

  defp validate_u64_pos!(v, _) when is_integer(v) and v >= 1 and v <= @u64_max, do: v

  defp validate_u64_pos!(v, f),
    do: raise(ArgumentError, "Pftrace #{f} must be a positive uint64, got #{inspect(v)}")

  defp validate_u64_nonneg!(v, _) when is_integer(v) and v >= 0 and v <= @u64_max, do: v

  defp validate_u64_nonneg!(v, f),
    do: raise(ArgumentError, "Pftrace #{f} must be a non-negative uint64, got #{inspect(v)}")

  defp validate_utf8!(s, _) when is_binary(s) do
    unless String.valid?(s), do: raise(ArgumentError, "Pftrace expected valid UTF-8 string")
    s
  end

  defp validate_utf8!(other, f),
    do: raise(ArgumentError, "Pftrace #{f} must be a UTF-8 string, got #{inspect(other)}")

  defp normalize_counter_opts!(false), do: nil

  defp normalize_counter_opts!(true),
    do: %{unit: :unspecified, unit_name: nil, unit_multiplier: nil, is_incremental: false}

  defp normalize_counter_opts!(opts) when is_list(opts) do
    opts =
      Keyword.validate!(opts,
        unit: :unspecified,
        unit_name: nil,
        unit_multiplier: nil,
        is_incremental: false
      )

    unless opts[:unit] in [:unspecified, :ns, :count, :bytes],
      do: raise(ArgumentError, "Pftrace counter :unit invalid: #{inspect(opts[:unit])}")

    unless is_boolean(opts[:is_incremental]),
      do:
        raise(
          ArgumentError,
          "Pftrace :is_incremental must be boolean, got #{inspect(opts[:is_incremental])}"
        )

    unit_name =
      case opts[:unit_name] do
        nil -> nil
        "" -> nil
        s -> validate_utf8!(s, :unit_name)
      end

    unit_mult =
      case opts[:unit_multiplier] do
        nil ->
          nil

        v when is_integer(v) and v >= @i64_min and v <= @i64_max ->
          v

        other ->
          raise(ArgumentError, "Pftrace :unit_multiplier must be int64, got #{inspect(other)}")
      end

    %{
      unit: opts[:unit],
      unit_name: unit_name,
      unit_multiplier: unit_mult,
      is_incremental: opts[:is_incremental]
    }
  end

  defp normalize_counter_opts!(other),
    do:
      raise(
        ArgumentError,
        "Pftrace :counter must be boolean or keyword list, got #{inspect(other)}"
      )

  defp normalize_event_opts!(opts) do
    opts = Keyword.validate!(opts, category: nil, categories: [], annotations: [])

    unless is_list(opts[:categories]),
      do:
        raise(
          ArgumentError,
          "Pftrace :categories must be a list, got #{inspect(opts[:categories])}"
        )

    cats =
      if(opts[:category], do: [opts[:category] | opts[:categories]], else: opts[:categories])
      |> Enum.map(&validate_utf8!(&1, :category))
      |> Enum.uniq()

    {cats, normalize_annotations_list!(opts[:annotations])}
  end

  defp normalize_annotations_list!(nil), do: []

  defp normalize_annotations_list!(annots) when is_map(annots),
    do:
      annots |> Enum.sort_by(fn {k, _} -> annotation_key!(k) end) |> normalize_annotations_list!()

  defp normalize_annotations_list!(annots) when is_list(annots) do
    Enum.flat_map(annots, fn
      {_k, nil} -> []
      {k, v} -> [{annotation_key!(k), normalize_annotation_value!(k, v)}]
      other -> raise(ArgumentError, "Pftrace invalid annotation entry: #{inspect(other)}")
    end)
  end

  defp normalize_annotations_list!(other),
    do:
      raise(
        ArgumentError,
        "Pftrace :annotations must be map or keyword list, got #{inspect(other)}"
      )

  defp annotation_key!(k) when is_atom(k), do: Atom.to_string(k)
  defp annotation_key!(k) when is_binary(k), do: validate_utf8!(k, :annotation_key)

  defp annotation_key!(other),
    do: raise(ArgumentError, "Pftrace invalid annotation key: #{inspect(other)}")

  defp normalize_annotation_value!(_k, v) when is_boolean(v), do: v

  defp normalize_annotation_value!(_k, v) when is_integer(v) and v >= @i64_min and v <= @u64_max,
    do: v

  defp normalize_annotation_value!(_k, v) when is_float(v), do: v

  defp normalize_annotation_value!(_k, v) when is_binary(v),
    do: validate_utf8!(v, :annotation_value)

  defp normalize_annotation_value!(_k, v) when is_atom(v), do: Atom.to_string(v)

  defp normalize_annotation_value!(k, other),
    do:
      raise(
        ArgumentError,
        "Pftrace unsupported annotation value for #{inspect(k)}: #{inspect(other)}"
      )

  defp validate_counter_value!(v) when is_integer(v) and v >= @i64_min and v <= @i64_max,
    do: {:int, v}

  defp validate_counter_value!(v) when is_float(v), do: {:double, v}

  defp validate_counter_value!(other),
    do:
      raise(
        ArgumentError,
        "Pftrace.counter/5 value must be int64 or float, got #{inspect(other)}"
      )
end
