defmodule DarkFlameMaster.PftraceTest do
  use ExUnit.Case, async: false

  import Bitwise

  alias DarkFlameMaster.{Backend, GPU, Pftrace, Quantization, TieredTable}

  @gpu_backend {Backend, device: :gpu}

  ## Minimal Zero-Dependency Protobuf Wire Decoder for Verification

  defp decode_fields(bin), do: decode_fields(bin, [])

  defp decode_fields(<<>>, acc), do: Enum.reverse(acc)

  defp decode_fields(bin, acc) do
    {tag, rest} = decode_varint(bin)
    field_num = tag >>> 3
    wire_type = tag &&& 0x7

    {val, rest2} =
      case wire_type do
        0 ->
          decode_varint(rest)

        1 ->
          <<bits::little-unsigned-64, tail::binary>> = rest
          {{:fixed64, bits}, tail}

        2 ->
          {len, tail} = decode_varint(rest)
          <<payload::binary-size(^len), tail2::binary>> = tail
          {{:bytes, payload}, tail2}
      end

    decode_fields(rest2, [{field_num, wire_type, val} | acc])
  end

  defp decode_varint(bin), do: decode_varint(bin, 0, 0)

  defp decode_varint(<<byte::unsigned-8, rest::binary>>, shift, acc) do
    val = acc ||| (byte &&& 0x7F) <<< shift

    if (byte &&& 0x80) == 0 do
      {val, rest}
    else
      decode_varint(rest, shift + 7, val)
    end
  end

  defp u64_to_i64(u) when u >= 0x8000000000000000, do: u - 0x10000000000000000
  defp u64_to_i64(u), do: u

  defp fixed64_to_double(bits) do
    <<f::float-little-64>> = <<bits::unsigned-little-64>>
    f
  end

  defp decode_trace(bin) do
    for {1, 2, {:bytes, pkt_bin}} <- decode_fields(bin) do
      decode_packet(pkt_bin)
    end
  end

  defp decode_packet(bin) do
    Enum.reduce(decode_fields(bin), %{}, fn
      {8, 0, ts}, acc ->
        Map.put(acc, :timestamp, ts)

      {10, 0, seq}, acc ->
        Map.put(acc, :trusted_packet_sequence_id, seq)

      {11, 2, {:bytes, ev}}, acc ->
        Map.put(acc, :track_event, decode_track_event(ev))

      {60, 2, {:bytes, desc}}, acc ->
        Map.put(acc, :track_descriptor, decode_track_descriptor(desc))
    end)
  end

  defp decode_track_descriptor(bin) do
    Enum.reduce(decode_fields(bin), %{}, fn
      {1, 0, uuid}, acc -> Map.put(acc, :uuid, uuid)
      {2, 2, {:bytes, name}}, acc -> Map.put(acc, :name, name)
      {5, 0, parent}, acc -> Map.put(acc, :parent_uuid, parent)
      {8, 2, {:bytes, cnt}}, acc -> Map.put(acc, :counter, decode_counter_descriptor(cnt))
    end)
  end

  defp decode_counter_descriptor(bin) do
    Enum.reduce(decode_fields(bin), %{}, fn
      {3, 0, unit}, acc -> Map.put(acc, :unit, unit)
      {4, 0, mult}, acc -> Map.put(acc, :unit_multiplier, u64_to_i64(mult))
      {5, 0, inc}, acc -> Map.put(acc, :is_incremental, inc == 1)
      {6, 2, {:bytes, uname}}, acc -> Map.put(acc, :unit_name, uname)
    end)
  end

  defp decode_track_event(bin) do
    Enum.reduce(decode_fields(bin), %{categories: [], annotations: %{}}, fn
      {4, 2, {:bytes, abin}}, acc ->
        {k, v} = decode_debug_annotation(abin)
        %{acc | annotations: Map.put(acc.annotations, k, v)}

      {9, 0, typ}, acc ->
        Map.put(acc, :type, typ)

      {11, 0, uuid}, acc ->
        Map.put(acc, :track_uuid, uuid)

      {22, 2, {:bytes, cat}}, acc ->
        %{acc | categories: acc.categories ++ [cat]}

      {23, 2, {:bytes, name}}, acc ->
        Map.put(acc, :name, name)

      {30, 0, iv}, acc ->
        Map.put(acc, :counter_value, u64_to_i64(iv))

      {44, 1, {:fixed64, bits}}, acc ->
        Map.put(acc, :double_counter_value, fixed64_to_double(bits))
    end)
  end

  defp decode_debug_annotation(bin) do
    fields = decode_fields(bin)
    {_, _, {:bytes, name}} = Enum.find(fields, fn {f, _, _} -> f == 10 end)

    val =
      Enum.find_value(fields, fn
        {2, 0, b} -> b == 1
        {3, 0, u} -> {:uint, u}
        {4, 0, i} -> u64_to_i64(i)
        {5, 1, {:fixed64, bits}} -> fixed64_to_double(bits)
        {6, 2, {:bytes, s}} -> s
        _ -> nil
      end)

    {name, val}
  end

  defp make_synthetic_plan(concurrent?, cmds) do
    hdr_flags = if concurrent?, do: 2, else: 0

    hdr =
      <<0x344D4644::unsigned-little-32, 2::unsigned-little-32, length(cmds)::unsigned-little-32,
        hdr_flags::unsigned-little-32, 4096::unsigned-little-64>>

    zero_arg = :binary.copy(<<0>>, 24)

    cmd_bins =
      Enum.map(cmds, fn {kid, args} ->
        arg_bins =
          Enum.map(args, fn {space, flags, slot, off, len} ->
            <<space::unsigned-8, flags::unsigned-8, slot::unsigned-little-16,
              0::unsigned-little-32, off::unsigned-little-64, len::unsigned-little-64>>
          end)

        pad = :binary.copy(zero_arg, 14 - length(args))

        IO.iodata_to_binary([
          <<kid::unsigned-little-16, 0xFFFF::unsigned-little-16, length(args)::unsigned-8,
            0::unsigned-8, 0xFF::unsigned-8, 0xFF::unsigned-8, 0::unsigned-little-32,
            0::unsigned-little-32, 4::unsigned-little-32, 1::unsigned-little-32,
            1::unsigned-little-32, 128::unsigned-little-32, 1::unsigned-little-32,
            1::unsigned-little-32>>,
          arg_bins,
          pad,
          :binary.copy(<<0>>, 128)
        ])
      end)

    IO.iodata_to_binary([hdr | cmd_bins])
  end

  ## Wire Format & Core API Tests

  test "encodes TrackDescriptor hierarchy, UTF-8 names, and paired slices with exact wire layout" do
    trace = Pftrace.new(sequence_id: 7, root_name: "DarkFlameMaster")
    {trace, gpu_uuid} = Pftrace.define_track(trace, "Metal 4 GPU / 推論")
    {trace, top_uuid} = Pftrace.define_track(trace, "Top Level", uuid: 42, parent_uuid: nil)

    trace =
      trace
      |> Pftrace.slice(gpu_uuid, "qmm_w4_nax", 500, 1_250,
        category: "metal4",
        annotations: %{
          ok: true,
          delta: -42,
          big_u64: 0x9000000000000001,
          ratio: 0.75,
          label: "αβγ",
          mode: :nax,
          skipped: nil
        }
      )
      |> Pftrace.instant(top_uuid, "sync_point", 900, categories: ["runtime", "sync"])

    bin = Pftrace.encode(trace)
    packets = decode_trace(bin)

    descriptors = Enum.filter(packets, &Map.has_key?(&1, :track_descriptor))
    events = Enum.filter(packets, &Map.has_key?(&1, :track_event))

    assert length(descriptors) == 3
    assert Enum.take(packets, 3) == descriptors

    [d_root, d_gpu, d_top] = Enum.map(descriptors, & &1.track_descriptor)
    assert d_root == %{uuid: 1, name: "DarkFlameMaster"}
    assert d_gpu == %{uuid: gpu_uuid, name: "Metal 4 GPU / 推論", parent_uuid: 1}
    assert d_top == %{uuid: 42, name: "Top Level"}

    assert Enum.map(events, & &1.timestamp) == [500, 900, 1_250]
    assert Enum.all?(events, &(&1.trusted_packet_sequence_id == 7))

    [ev_begin, ev_instant, ev_end] = Enum.map(events, & &1.track_event)
    assert ev_begin.type == 1
    assert ev_begin.track_uuid == gpu_uuid
    assert ev_begin.name == "qmm_w4_nax"
    assert ev_begin.categories == ["metal4"]
    assert ev_begin.annotations["ok"] == true
    assert ev_begin.annotations["delta"] == -42
    assert ev_begin.annotations["big_u64"] == {:uint, 0x9000000000000001}
    assert_in_delta ev_begin.annotations["ratio"], 0.75, 1.0e-12
    assert ev_begin.annotations["label"] == "αβγ"
    assert ev_begin.annotations["mode"] == "nax"
    refute Map.has_key?(ev_begin.annotations, "skipped")

    assert ev_instant.type == 3
    assert ev_instant.track_uuid == 42
    assert ev_instant.name == "sync_point"
    assert ev_instant.categories == ["runtime", "sync"]

    assert ev_end.type == 2
    assert ev_end.track_uuid == gpu_uuid
    refute Map.has_key?(ev_end, :name)
  end

  test "orders adjacent, nested, shared-boundary, and zero-duration slices deterministically" do
    {trace, t_uuid} = Pftrace.new() |> Pftrace.define_track("Timeline")

    trace =
      trace
      # Deliberately insert out of chronological order
      |> Pftrace.slice(t_uuid, "second", 200, 300)
      |> Pftrace.slice(t_uuid, "outer", 100, 300)
      |> Pftrace.slice(t_uuid, "inner_same_start", 100, 150)
      |> Pftrace.slice(t_uuid, "inner_same_end", 200, 300)
      |> Pftrace.slice(t_uuid, "first", 100, 200)
      |> Pftrace.slice(t_uuid, "zero_a", 200, 200)
      |> Pftrace.slice(t_uuid, "zero_b", 200, 200)

    events =
      trace
      |> Pftrace.encode()
      |> decode_trace()
      |> Enum.filter(&Map.has_key?(&1, :track_event))
      |> Enum.map(fn pkt ->
        {pkt.timestamp, pkt.track_event.type, Map.get(pkt.track_event, :name)}
      end)

    # Verify non-decreasing timestamps overall
    timestamps = Enum.map(events, &elem(&1, 0))
    assert timestamps == Enum.sort(timestamps)

    # At t = 200: prior END(first) precedes zero-duration BEGIN/END pairs, which precede new BEGINs
    at_200 = Enum.filter(events, fn {ts, _, _} -> ts == 200 end)

    assert at_200 == [
             {200, 2, nil},
             {200, 1, "zero_a"},
             {200, 2, nil},
             {200, 1, "zero_b"},
             {200, 2, nil},
             {200, 1, "second"},
             {200, 1, "inner_same_end"}
           ]

    # At t = 300: three balanced ENDs close all three open slices
    at_300 = Enum.filter(events, fn {ts, _, _} -> ts == 300 end)
    assert length(at_300) == 3
    assert Enum.all?(at_300, fn {_, typ, _} -> typ == 2 end)
  end

  test "encodes integer (including negative int64) and float counter tracks with CounterDescriptor" do
    trace = Pftrace.new()

    {trace, bytes_uuid} =
      Pftrace.define_track(trace, "Disk Read",
        counter: [unit: :bytes, unit_multiplier: 1024, is_incremental: true]
      )

    {trace, temp_uuid} =
      Pftrace.define_track(trace, "Utilization", counter: [unit_name: "pct"])

    {trace, bare_uuid} = Pftrace.define_track(trace, "Bare Counter", counter: true)

    trace =
      trace
      |> Pftrace.counter(bytes_uuid, 10, 65_536)
      |> Pftrace.counter(bytes_uuid, 20, -128)
      |> Pftrace.counter(temp_uuid, 15, 87.25)
      |> Pftrace.counter(bare_uuid, 25, 0)

    packets = trace |> Pftrace.encode() |> decode_trace()
    descs = for %{track_descriptor: d} <- packets, do: d
    evs = for %{track_event: e, timestamp: ts} <- packets, do: {ts, e}

    assert Enum.find(descs, &(&1.uuid == bytes_uuid)).counter == %{
             unit: 3,
             unit_multiplier: 1024,
             is_incremental: true
           }

    assert Enum.find(descs, &(&1.uuid == temp_uuid)).counter == %{unit_name: "pct"}
    assert Enum.find(descs, &(&1.uuid == bare_uuid)).counter == %{}

    assert [{10, e1}, {15, e2}, {20, e3}, {25, e4}] = evs
    assert e1.type == 4 and e1.counter_value == 65_536
    assert e2.type == 4
    assert_in_delta e2.double_counter_value, 87.25, 1.0e-12
    assert e3.type == 4 and e3.counter_value == -128
    assert e4.type == 4 and e4.counter_value == 0
  end

  test "supports from_events/2, span/5, write!/2, and rejects malformed inputs" do
    trace =
      Pftrace.from_events(
        [
          {:track, 10, "Host"},
          %{type: :track, uuid: 11, name: "Bandwidth", counter: [unit: :bytes]},
          {:slice, 10, "encode", 100, 250, [category: "host"]},
          %{type: :counter, track_uuid: 11, ts_ns: 250, value: 4096},
          %{type: :instant, track_uuid: 10, name: "commit", ts_ns: 260}
        ],
        sequence_id: 9
      )

    {res, trace} = Pftrace.span(trace, 10, "live_work", [category: "host"], fn -> {:ok, 123} end)
    assert res == {:ok, 123}

    path =
      Path.join(
        System.tmp_dir!(),
        "dfm_pftrace_test_#{System.unique_integer([:positive, :monotonic])}.pftrace"
      )

    on_exit(fn -> File.rm(path) end)
    assert :ok == Pftrace.write!(trace, path)

    raw = File.read!(path)
    assert raw == Pftrace.encode(trace)
    packets = decode_trace(raw)
    assert Enum.any?(packets, &match?(%{track_event: %{name: "live_work", type: 1}}, &1))

    assert_raise ArgumentError, fn -> Pftrace.slice(trace, 10, "bad", 300, 200) end
    assert_raise ArgumentError, fn -> Pftrace.slice(trace, 10, "bad", -1, 10) end
    assert_raise ArgumentError, fn -> Pftrace.define_track(trace, "dup", uuid: 10) end
    assert_raise ArgumentError, fn -> Pftrace.define_track(trace, <<0xFF, 0xFE>>) end
    assert_raise ArgumentError, fn -> Pftrace.new(sequence_id: 0) end
  end

  ## Plan Inspection & Opt-In Instrumentation Helpers

  test "inspect_metal4_plan/1 decodes header, commands, and hazard-separated concurrent batches" do
    # Cmd 0 writes scratch[0..256), Cmd 1 writes scratch[256..512) (independent -> same batch 0),
    # Cmd 2 reads scratch[0..256) (RAW hazard with Cmd 0 -> new batch 1),
    # Cmd 3 is a JIT kernel reading scratch[256..512) (independent of Cmd 2 -> batch 1).
    cmds = [
      {12, [{1, 1, 0, 0, 256}, {3, 2, 0, 0, 256}]},
      {12, [{1, 1, 1, 0, 256}, {3, 2, 0, 256, 256}]},
      {44, [{3, 1, 0, 0, 256}, {2, 2, 0, 0, 256}]},
      {0x8001, [{3, 1, 0, 256, 256}, {2, 2, 1, 0, 256}]}
    ]

    conc_bin = make_synthetic_plan(true, cmds)
    assert {:ok, conc} = Pftrace.inspect_metal4_plan(conc_bin)
    assert conc.abi == 2
    assert conc.command_count == 4
    assert conc.concurrent? == true
    assert conc.scratch_bytes == 4096
    assert conc.batch_count == 2
    assert Enum.map(conc.commands, & &1.batch_index) == [0, 0, 1, 1]
    assert Enum.map(conc.commands, & &1.jit?) == [false, false, false, true]

    serial_bin = make_synthetic_plan(false, cmds)
    assert {:ok, serial} = Pftrace.inspect_metal4_plan(serial_bin)
    assert serial.concurrent? == false
    assert serial.batch_count == 4
    assert Enum.map(serial.commands, & &1.batch_index) == [0, 1, 2, 3]

    assert {:error, :truncated_plan_header} = Pftrace.inspect_metal4_plan(<<1, 2, 3>>)
    assert {:error, :invalid_plan_magic} = Pftrace.inspect_metal4_plan(:binary.copy(<<0>>, 24))
  end

  test "trace_metal4_plan/4 records hardware deltas, plan metadata, and reuses tracks across calls" do
    snapshots = [
      %{
        gpu_time_ns: 1_000,
        host_encode_ns: 500,
        exec_count: 10,
        dispatch_count: 40,
        cb_commit_count: 5,
        concurrent_exec_count: 2,
        concurrent_barrier_count: 4,
        api_version: 4,
        gpu_arch: "apple11"
      },
      %{
        gpu_time_ns: 51_000,
        host_encode_ns: 8_500,
        exec_count: 11,
        dispatch_count: 48,
        cb_commit_count: 6,
        concurrent_exec_count: 3,
        concurrent_barrier_count: 7,
        api_version: 4,
        gpu_arch: "apple11"
      },
      %{
        gpu_time_ns: 51_000,
        host_encode_ns: 8_500,
        exec_count: 11,
        dispatch_count: 48,
        cb_commit_count: 6,
        concurrent_exec_count: 3,
        concurrent_barrier_count: 7,
        api_version: 4,
        gpu_arch: "apple11"
      },
      %{
        gpu_time_ns: 91_000,
        host_encode_ns: 12_500,
        exec_count: 12,
        dispatch_count: 52,
        cb_commit_count: 7,
        concurrent_exec_count: 3,
        concurrent_barrier_count: 7,
        api_version: 4,
        gpu_arch: "apple11"
      }
    ]

    {:ok, agent} = Agent.start_link(fn -> snapshots end)
    on_exit(fn -> if Process.alive?(agent), do: Agent.stop(agent) end)

    info_fun = fn ->
      Agent.get_and_update(agent, fn [h | t] -> {h, t} end)
    end

    plan_bin = make_synthetic_plan(true, [{12, [{1, 1, 0, 0, 128}, {2, 2, 0, 0, 128}]}])
    trace = Pftrace.new(root_name: "Session")

    {r1, trace} =
      Pftrace.trace_metal4_plan(trace, "decode_a", fn -> :ok1 end,
        bridge_info_fun: info_fun,
        sync_fun: fn -> :ok end,
        plan_bin: plan_bin
      )

    {r2, trace} =
      Pftrace.trace_metal4_plan(trace, "decode_b", fn -> :ok2 end,
        bridge_info_fun: info_fun,
        sync_fun: fn -> :ok end
      )

    assert {r1, r2} == {:ok1, :ok2}

    packets = trace |> Pftrace.encode() |> decode_trace()
    descs = for %{track_descriptor: d} <- packets, do: d
    desc_names = Enum.map(descs, & &1.name)

    # Shared tracks must be defined once, not duplicated on the second call
    assert length(desc_names) == length(Enum.uniq(desc_names))
    assert "Metal 4 Wall" in desc_names
    assert "Metal 4 GPU" in desc_names
    assert "Metal 4 Concurrent Barriers" in desc_names

    gpu_track_uuid = Enum.find(descs, &(&1.name == "Metal 4 GPU")).uuid

    gpu_events =
      for %{timestamp: ts, track_event: %{track_uuid: ^gpu_track_uuid} = ev} <- packets,
          do: {ts, ev}

    assert [
             {s1, %{type: 1, name: "decode_a [gpu]", annotations: a1}},
             {e1, %{type: 2}},
             {s2, %{type: 1, name: "decode_b [gpu]"}},
             {e2, %{type: 2}}
           ] = gpu_events

    assert e1 - s1 == 50_000
    assert e2 - s2 == 40_000
    assert a1["dispatch_count"] == 8
    assert a1["concurrent_barrier_count"] == 3
    assert a1["plan_commands"] == 1
    assert a1["plan_concurrent"] == true
  end

  test "trace_tiered_table/5 captures real TieredTable I/O stats and counter samples" do
    dir =
      Path.join(
        System.tmp_dir!(),
        "dfm_pftrace_tiered_#{System.unique_integer([:positive, :monotonic])}"
      )

    File.mkdir_p!(dir)
    on_exit(fn -> File.rm_rf!(dir) end)

    path = Path.join(dir, "table.bin")
    key = Nx.Random.key(77)
    {raw_f32, _} = Nx.Random.normal(key, 0.0, 1.0, shape: {64, 64}, type: :f32)
    qw = Quantization.quantize(Nx.as_type(raw_f32, :bf16), bits: 4, group_size: 32, mode: :affine)

    w_bin = Nx.to_binary(qw.packed)
    s_bin = Nx.to_binary(qw.scales)
    b_bin = Nx.to_binary(qw.biases)
    File.write!(path, IO.iodata_to_binary([w_bin, s_bin, b_bin]))

    spec = %{
      path: path,
      w_offset: 0,
      s_offset: byte_size(w_bin),
      b_offset: byte_size(w_bin) + byte_size(s_bin),
      rows: 64,
      dim: 64,
      bits: 4,
      group_size: 32,
      mode: :affine,
      type: :bf16
    }

    table = TieredTable.open!([spec], cache_mib: 4, nocache: true)
    on_exit(fn -> TieredTable.close(table) end)

    indices = Nx.tensor([[0], [17], [42]], type: :s64)
    trace = Pftrace.new()

    {{:ok, rows}, trace} =
      Pftrace.trace_tiered_table(trace, table, "cold_gather", fn ->
        TieredTable.gather_rows(table, indices)
      end)

    assert Nx.shape(rows) == {3, 64}

    packets = trace |> Pftrace.encode() |> decode_trace()
    io_begin = Enum.find(packets, &match?(%{track_event: %{name: "cold_gather", type: 1}}, &1))
    assert io_begin != nil
    assert io_begin.track_event.annotations["misses"] > 0
    assert io_begin.track_event.annotations["disk_read_bytes"] > 0
    assert io_begin.track_event.annotations["cache_bytes"] > 0
  end

  test "end-to-end live Metal 4 trace capture records real non-zero GPU nanosecond duration" do
    _ = GPU.context()
    info = GPU.metal4_bridge_info()

    ready? =
      info.compiled == true and info.available == true and info.enabled == true and
        info.context_ready == true

    if System.get_env("DFM_REQUIRE_METAL4") == "1" do
      assert ready?, "DFM_REQUIRE_METAL4=1 set but Metal 4 bridge is not ready: #{inspect(info)}"
    end

    if ready? do
      a = Nx.broadcast(Nx.tensor(0.5, type: :f16), {64, 256}) |> Nx.backend_copy(@gpu_backend)
      b = Nx.broadcast(Nx.tensor(0.25, type: :f16), {256, 256}) |> Nx.backend_copy(@gpu_backend)

      compiled =
        DarkFlameMaster.compile(
          fn x, y -> Nx.dot(x, [1], y, [1]) end,
          [a, b],
          device: :gpu,
          metal4_native: true
        )

      # Warm up once so pipelines and residency sets are initialized before measuring
      _ = compiled.(a, b)
      assert :ok == GPU.sync()

      trace = Pftrace.new(root_name: "Metal4 Live Capture")

      {out, trace} =
        Pftrace.trace_metal4_plan(trace, "gemm_64x256x256_f16", fn ->
          compiled.(a, b)
        end)

      assert Nx.shape(out) == {64, 256}

      path =
        Path.join(
          System.tmp_dir!(),
          "dfm_metal4_live_#{System.unique_integer([:positive, :monotonic])}.pftrace"
        )

      on_exit(fn -> File.rm(path) end)
      assert :ok == Pftrace.write!(trace, path)

      raw = File.read!(path)
      assert byte_size(raw) > 0

      packets = decode_trace(raw)
      descs = for %{track_descriptor: d} <- packets, do: d
      gpu_track_uuid = Enum.find(descs, &(&1.name == "Metal 4 GPU")).uuid

      gpu_slices =
        for %{timestamp: ts, track_event: %{track_uuid: ^gpu_track_uuid} = ev} <- packets,
            do: {ts, ev}

      assert [
               {gpu_start, %{type: 1, name: "gemm_64x256x256_f16 [gpu]", annotations: annots}},
               {gpu_end, %{type: 2}}
             ] = gpu_slices

      gpu_dur_ns = gpu_end - gpu_start
      assert gpu_dur_ns > 0
      assert annots["gpu_time_ns"] == gpu_dur_ns
      assert annots["exec_count"] >= 1
      assert annots["dispatch_count"] >= 1

      event_timestamps = for %{timestamp: ts, track_event: _} <- packets, do: ts
      assert event_timestamps == Enum.sort(event_timestamps)
    end
  end
end
