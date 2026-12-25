unless Code.ensure_loaded?(Benchmarks.LLM.Safetensors) do
  Code.require_file("../benchmarks/llm/safetensors.ex", __DIR__)
end

defmodule DarkFlameMaster.GPUFileLoaderTest do
  use ExUnit.Case, async: false

  alias Benchmarks.LLM.Safetensors
  alias DarkFlameMaster.{Backend, GPU}

  @gpu_backend {Backend, device: :gpu}

  defp metal4_enabled? do
    _ = GPU.context()
    info = GPU.metal4_bridge_info()

    if System.get_env("DFM_REQUIRE_METAL4") == "1" do
      assert info.compiled == true and info.available == true and info.enabled == true
      assert info.context_ready == true
      true
    else
      info.compiled == true and info.available == true and info.enabled == true and
        info.context_ready == true
    end
  end

  defp make_tmp_dir! do
    dir =
      Path.join(
        System.tmp_dir!(),
        "dfm_file_loader_test_#{System.unique_integer([:positive, :monotonic])}"
      )

    File.mkdir_p!(dir)
    dir
  end

  defp write_safetensors_raw!(path, header_json_bin, payload_bin) do
    header_len = byte_size(header_json_bin)

    File.write!(
      path,
      <<header_len::little-unsigned-64, header_json_bin::binary, payload_bin::binary>>
    )

    path
  end

  defp write_json_shard!(dir, header_map, payload_bin) do
    File.mkdir_p!(dir)
    hdr = header_map |> :json.encode() |> IO.iodata_to_binary()
    write_safetensors_raw!(Path.join(dir, "model.safetensors"), hdr, payload_bin)
  end

  defp write_index!(dir, weight_map) do
    File.mkdir_p!(dir)
    json = %{"weight_map" => weight_map} |> :json.encode() |> IO.iodata_to_binary()
    File.write!(Path.join(dir, "model.safetensors.index.json"), json)
  end

  defp build_safetensors_file!(path, tensors, extra_pad_bytes \\ 0) do
    {entries, payload_rev, _off} =
      Enum.reduce(tensors, {%{}, [], 0}, fn {name, dtype, shape, bin}, {acc_h, acc_p, off} ->
        next_off = off + byte_size(bin)

        meta = %{
          "dtype" => dtype,
          "shape" => Tuple.to_list(shape),
          "data_offsets" => [off, next_off]
        }

        {Map.put(acc_h, name, meta), [bin | acc_p], next_off}
      end)

    base_json = entries |> :json.encode() |> IO.iodata_to_binary()
    padded_json = base_json <> String.duplicate(" ", extra_pad_bytes)
    payload = payload_rev |> Enum.reverse() |> IO.iodata_to_binary()
    write_safetensors_raw!(path, padded_json, payload)
  end

  describe "safetensors 64-bit manifest validation (host-only)" do
    test "rejects duplicate keys, weight_map mismatches, reversed/OOB offsets, and byte-length mismatches" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      # Single-shard duplicate key, reversed offsets, OOB end, byte-length mismatch
      shard = Path.join(dir, "model.safetensors")

      for {json, payload, err_pat} <- [
            {~s({"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}),
             :binary.copy(<<0>>, 8), ~r/duplicate safetensors header key/},
            {~s({"a":{"dtype":"F32","shape":[1],"data_offsets":[8,4]}}), :binary.copy(<<0>>, 16),
             ~r/invalid safetensors data_offsets/},
            {~s({"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}), :binary.copy(<<0>>, 8),
             ~r/exceeds file size/},
            {~s({"a":{"dtype":"F32","shape":[4],"data_offsets":[0,12]}}), :binary.copy(<<0>>, 16),
             ~r/byte length mismatch/}
          ] do
        write_safetensors_raw!(shard, json, payload)
        assert_raise RuntimeError, err_pat, fn -> Safetensors.open!(dir) end
      end

      # Multi-shard weight_map mismatches (duplicate key, undeclared extra key, missing declared key)
      ms_dir = Path.join(dir, "multi")
      File.mkdir_p!(ms_dir)
      s1 = Path.join(ms_dir, "s1.safetensors")
      s2 = Path.join(ms_dir, "s2.safetensors")
      f2 = <<1.0::float-32-little, 2.0::float-32-little>>

      build_safetensors_file!(s1, [{"dup.weight", "F32", {2}, f2}])
      build_safetensors_file!(s2, [{"dup.weight", "F32", {2}, f2}])

      write_index!(ms_dir, %{"dup.weight" => "s1.safetensors", "other.weight" => "s2.safetensors"})

      assert_raise ArgumentError, ~r/weight_map mismatch/, fn -> Safetensors.open!(ms_dir) end

      build_safetensors_file!(s2, [
        {"other.weight", "F32", {2}, f2},
        {"extra.weight", "F32", {2}, f2}
      ])

      assert_raise ArgumentError, ~r/weight_map mismatch/, fn -> Safetensors.open!(ms_dir) end

      build_safetensors_file!(s2, [{"other.weight", "F32", {2}, f2}])

      write_index!(ms_dir, %{
        "dup.weight" => "s1.safetensors",
        "other.weight" => "s2.safetensors",
        "missing.weight" => "s2.safetensors"
      })

      assert_raise ArgumentError, ~r/weight_map mismatch/, fn -> Safetensors.open!(ms_dir) end
    end

    test "validates 64-bit offsets >= 4 GiB and resolves HF snapshot symlinked shards" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      hub_dir = Path.join(dir, "hub")
      repo_dir = Path.join(hub_dir, "models--test--demo")
      blobs_dir = Path.join(repo_dir, "blobs")
      snap_dir = Path.join([repo_dir, "snapshots", "rev1"])
      link_model_dir = Path.join(dir, "model_link")
      File.mkdir_p!(blobs_dir)
      File.mkdir_p!(snap_dir)
      :ok = File.ln_s(snap_dir, link_model_dir)

      blob_path = Path.join(blobs_dir, "blob_4g.bin")
      big_off = 4 * 1024 * 1024 * 1024 + 4096

      payload =
        <<1.5::float-32-little, -2.25::float-32-little, 3.75::float-32-little,
          4.0::float-32-little>>

      header_json =
        %{
          "pad" => %{"dtype" => "U8", "shape" => [big_off], "data_offsets" => [0, big_off]},
          "big.weight" => %{
            "dtype" => "F32",
            "shape" => [4],
            "data_offsets" => [big_off, big_off + byte_size(payload)]
          }
        }
        |> :json.encode()
        |> IO.iodata_to_binary()

      data_base = 8 + byte_size(header_json)
      {:ok, fd} = :file.open(blob_path, [:write, :read, :raw, :binary])

      try do
        :ok =
          :file.pwrite(fd, 0, <<byte_size(header_json)::little-unsigned-64, header_json::binary>>)

        :ok = :file.pwrite(fd, data_base + big_off, payload)
      after
        :file.close(fd)
      end

      :ok = File.ln_s("../../blobs/blob_4g.bin", Path.join(snap_dir, "model.safetensors"))
      prev_hub = System.get_env("HF_HUB_CACHE")
      System.put_env("HF_HUB_CACHE", hub_dir)

      try do
        store = Safetensors.open!(link_model_dir)
        meta = Map.fetch!(store.entries, "big.weight")

        assert meta.offset == data_base + big_off and meta.offset > 0xFFFF_FFFF and
                 meta.byte_len == 16

        assert String.ends_with?(meta.real_path, "/models--test--demo/blobs/blob_4g.bin")

        assert {^payload, {:f, 32}, {4}} =
                 Safetensors.with_reader(store, &Safetensors.read_raw!(&1, "big.weight"))

        System.put_env("HF_HUB_CACHE", Path.join(dir, "other_hub"))

        assert Map.fetch!(Safetensors.open!(snap_dir).entries, "big.weight").real_path ==
                 meta.real_path
      after
        if prev_hub == nil,
          do: System.delete_env("HF_HUB_CACHE"),
          else: System.put_env("HF_HUB_CACHE", prev_hub)
      end
    end

    test "handles 0-byte empty tensors and rejects gaps, trailing bytes, invalid metadata, and empty concat" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      empty_dir = Path.join(dir, "empty_ok")

      write_json_shard!(
        empty_dir,
        %{
          "__metadata__" => %{"format" => "test"},
          "empty.weight" => %{"dtype" => "F32", "shape" => [0, 4], "data_offsets" => [0, 0]},
          "real.weight" => %{"dtype" => "F32", "shape" => [2], "data_offsets" => [0, 8]}
        },
        <<1.0::float-32-little, 2.0::float-32-little>>
      )

      store = Safetensors.open!(empty_dir)

      assert {<<>>, {:f, 32}, {0, 4}} =
               Safetensors.with_reader(store, &Safetensors.read_raw!(&1, "empty.weight"))

      assert_raise ArgumentError, ~r/non-empty/, fn ->
        Safetensors.load_axis0_concat_to_gpu!(store, [])
      end

      assert_raise ArgumentError, ~r/non-empty/, fn ->
        Safetensors.load_3d_axis1_concat!(store, [])
      end

      for {sub, hdr, payload, pat} <- [
            {"gap",
             %{
               "a" => %{"dtype" => "U8", "shape" => [4], "data_offsets" => [0, 4]},
               "b" => %{"dtype" => "U8", "shape" => [4], "data_offsets" => [8, 12]}
             }, :binary.copy(<<0>>, 12), ~r/gap in safetensors/},
            {"trail", %{"a" => %{"dtype" => "U8", "shape" => [4], "data_offsets" => [0, 4]}},
             :binary.copy(<<0>>, 8), ~r/trailing bytes/},
            {"bad_meta",
             %{
               "__metadata__" => %{"bad" => 123},
               "a" => %{"dtype" => "U8", "shape" => [4], "data_offsets" => [0, 4]}
             }, :binary.copy(<<0>>, 4), ~r/invalid safetensors __metadata__/}
          ] do
        sub_dir = Path.join(dir, sub)
        write_json_shard!(sub_dir, hdr, payload)
        assert_raise ArgumentError, pat, fn -> Safetensors.open!(sub_dir) end
      end
    end
  end

  describe "direct GPU file-range streaming and page-aligned persistent weights" do
    @tag :gpu
    test "streams odd unaligned offsets, 2D concat, 3D axis-1 interleave, paired tables, and >=4 GiB offsets" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      shard1 = Path.join(dir, "model-00001-of-00002.safetensors")
      shard2 = Path.join(dir, "model-00002-of-00002.safetensors")

      w_a =
        for i <- 0..(64 * 16 - 1), into: <<>>, do: <<rem(i * 37 + 11, 65536)::unsigned-little-32>>

      w_b =
        for i <- 0..(32 * 16 - 1), into: <<>>, do: <<rem(i * 53 + 19, 65536)::unsigned-little-32>>

      gate_t = Nx.iota({4, 8, 16}, type: :u32) |> Nx.add(1000)
      up_t = Nx.iota({4, 8, 16}, type: :u32) |> Nx.add(5000)
      tab0 = Nx.iota({12, 8}, type: :bf16)
      tab1 = Nx.iota({12, 8}, type: :bf16) |> Nx.add(100)

      # Deliberately odd data_base offset to verify unaligned U32/BF16 reads
      build_safetensors_file!(
        shard1,
        [{"proj.a", "U32", {64, 16}, w_a}, {"moe.gate", "U32", {4, 8, 16}, Nx.to_binary(gate_t)}],
        2701
      )

      build_safetensors_file!(shard2, [
        {"proj.b", "U32", {32, 16}, w_b},
        {"moe.up", "U32", {4, 8, 16}, Nx.to_binary(up_t)},
        {"tab.0", "BF16", {12, 8}, Nx.to_binary(tab0)},
        {"tab.1", "BF16", {12, 8}, Nx.to_binary(tab1)}
      ])

      write_index!(dir, %{
        "proj.a" => "model-00001-of-00002.safetensors",
        "moe.gate" => "model-00001-of-00002.safetensors",
        "proj.b" => "model-00002-of-00002.safetensors",
        "moe.up" => "model-00002-of-00002.safetensors",
        "tab.0" => "model-00002-of-00002.safetensors",
        "tab.1" => "model-00002-of-00002.safetensors"
      })

      store = Safetensors.open!(dir)

      if rem(store.entries["proj.a"].offset, 2) == 0 do
        build_safetensors_file!(
          shard1,
          [
            {"proj.a", "U32", {64, 16}, w_a},
            {"moe.gate", "U32", {4, 8, 16}, Nx.to_binary(gate_t)}
          ],
          2702
        )
      end

      store = Safetensors.open!(dir)
      assert rem(store.entries["proj.a"].offset, 2) == 1

      t_a = Safetensors.load_tensor_to_gpu!(store, "proj.a")
      assert %Nx.Tensor{type: {:u, 32}, shape: {64, 16}, data: %Backend{device: :gpu}} = t_a
      assert Nx.to_binary(t_a) == w_a

      t_ab = Safetensors.load_axis0_concat_to_gpu!(store, ["proj.a", "proj.b"])
      assert t_ab.shape == {96, 16} and Nx.to_binary(t_ab) == w_a <> w_b

      expected_3d = Nx.concatenate([gate_t, up_t], axis: 1) |> Nx.to_binary()
      t_3d = Safetensors.load_3d_axis1_concat!(store, ["moe.gate", "moe.up"])
      t_3d_pair = Safetensors.load_3d_axis1_concat!(store, "moe.gate", "moe.up", @gpu_backend)

      assert t_3d.shape == {4, 16, 16} and Nx.to_binary(t_3d) == expected_3d and
               Nx.to_binary(t_3d_pair) == expected_3d

      [{t_pair, offsets}] =
        Safetensors.load_paired_tables!(store, [{"tab.0", "tab.1"}], @gpu_backend)

      assert offsets == [0, 12] and t_pair.shape == {24, 8}
      assert Nx.to_binary(t_pair) == Nx.to_binary(Nx.concatenate([tab0, tab1], axis: 0))

      # Sparse file >= 4 GiB offset direct GPU load
      sparse_path = Path.join(dir, "sparse_4g.bin")
      big_off = 4 * 1024 * 1024 * 1024 + 2903
      big_payload = for i <- 0..63, into: <<>>, do: <<i * 0.5::float-32-native>>
      {:ok, sfd} = :file.open(sparse_path, [:write, :read, :raw, :binary])

      try do
        :ok = :file.pwrite(sfd, big_off, big_payload)
      after
        :file.close(sfd)
      end

      t_big =
        GPU.from_file_ranges!(:f32, {64}, [{sparse_path, big_off, 0, byte_size(big_payload)}])

      assert Nx.to_binary(t_big) == big_payload
      Enum.each([t_a, t_ab, t_3d, t_3d_pair, t_pair, t_big], &Nx.backend_deallocate/1)
    end

    @tag :gpu
    test "persistent weight buffers use exact page rounding, bypass reuse pool, and execute directly on Metal 4" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)
      {:ok, orig_info} = GPU.memory_info()

      on_exit(fn ->
        _ = GPU.set_memory_limit(orig_info.memory_limit)
        _ = GPU.set_cache_limit(orig_info.cache_limit)
        _ = GPU.free_pooled_memory()
      end)

      :ok = GPU.free_pooled_memory()
      :ok = GPU.set_cache_limit(64 * 1024 * 1024)
      {:ok, before_info} = GPU.memory_info()

      n_elems = 164_000
      n_bytes = n_elems * 4
      weight_path = Path.join(dir, "exact_weight.bin")

      File.write!(
        weight_path,
        for(i <- 0..(n_elems - 1), into: <<>>, do: <<rem(i, 17) * 0.25::float-32-native>>)
      )

      t_w =
        GPU.from_file_ranges!(:f32, {n_elems}, [{weight_path, 0, 0, n_bytes}],
          alloc_mode: :persistent_weight
        )

      {:ok, during_info} = GPU.memory_info()
      delta_live = during_info.live_bytes - before_info.live_bytes
      assert delta_live in [659_456, 671_744] and rem(delta_live, 4096) == 0

      t_default =
        GPU.from_file_ranges!(:f32, {n_elems}, [{weight_path, 0, 0, n_bytes}],
          alloc_mode: :default
        )

      {:ok, after_default_info} = GPU.memory_info()
      assert after_default_info.live_bytes - during_info.live_bytes == 720_896
      Nx.backend_deallocate(t_default)

      x_gpu =
        Nx.broadcast(Nx.tensor(2.0, type: :f32), {n_elems}) |> Nx.backend_transfer(@gpu_backend)

      f =
        DarkFlameMaster.compile(fn a, b -> Nx.add(a, b) end, [t_w, x_gpu],
          device: :gpu,
          metal4_native: metal4_enabled?()
        )

      m4_before = GPU.metal4_bridge_info().exec_count
      out = f.(t_w, x_gpu)

      out_vals =
        out
        |> Nx.to_binary(limit: 8)
        |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
        |> Nx.to_flat_list()

      for {got, exp} <- Enum.zip(out_vals, for(i <- 0..7, do: rem(i, 17) * 0.25 + 2.0)) do
        assert_in_delta got, exp, 1.0e-5
      end

      if metal4_enabled?(), do: assert(GPU.metal4_bridge_info().exec_count > m4_before)

      Nx.backend_deallocate(x_gpu)
      Nx.backend_deallocate(out)
      :ok = GPU.free_pooled_memory()
      {:ok, pre_free} = GPU.memory_info()
      assert pre_free.pooled_bytes == 0

      # Persistent weight destroys directly without entering reuse pool
      Nx.backend_deallocate(t_w)
      :ok = GPU.sync()
      {:ok, post_free} = GPU.memory_info()

      assert post_free.pooled_bytes == 0 and
               post_free.live_bytes == pre_free.live_bytes - delta_live
    end

    @tag :gpu
    test "rejects symlinks, non-regular files, and out-of-bounds ranges" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      reg = Path.join(dir, "reg.bin")
      sym = Path.join(dir, "sym.bin")
      File.write!(reg, :binary.copy(<<1, 2, 3, 4>>, 16))
      :ok = File.ln_s(reg, sym)
      fifo = Path.join(dir, "pipe.fifo")
      {_, 0} = System.cmd("mkfifo", [fifo])

      assert {:error, :symlink_not_allowed} = GPU.from_file_ranges(:u8, {16}, [{sym, 0, 0, 16}])
      assert {:error, :not_regular_file} = GPU.from_file_ranges(:u8, {16}, [{dir, 0, 0, 0}])
      assert {:error, :not_regular_file} = GPU.from_file_ranges(:u8, {16}, [{fifo, 0, 0, 16}])

      small_t = GPU.from_file_ranges!(:u8, {1}, [{reg, 0, 0, 1}], alloc_mode: :default)
      assert Nx.to_flat_list(Nx.backend_transfer(small_t, Nx.BinaryBackend)) == [1]
      Nx.backend_deallocate(small_t)

      assert {:error, :invalid_range} = GPU.from_file_ranges(:u8, {16}, [{reg, 60, 0, 16}])
      assert {:error, :invalid_range} = GPU.from_file_ranges(:u8, {16}, [{reg, 0, 12, 8}])
      assert {:error, :invalid_range} = GPU.from_file_ranges(:u8, {32}, [{reg, 0, 0, 16, 8, 2}])
    end

    @tag :gpu
    test "aligned bounce-buffer reads preserve exact bytes across odd offsets, >4 MiB spans, and VM pressure gate" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      # 5 MiB + 17 bytes deterministic pattern covering multi-chunk >4 MiB and sub-page tails.
      n_bytes = 5 * 1024 * 1024 + 17
      pattern = :binary.copy(for(i <- 0..250, into: <<>>, do: <<rem(i * 41 + 7, 256)>>), 21_000)
      raw = binary_part(pattern, 0, n_bytes)
      path = Path.join(dir, "bounce_exact.bin")
      File.write!(path, raw)

      for {off, len} <- [
            {1, 4 * 1024 * 1024 + 513},
            {512, 65_537},
            {16_383, 19},
            {16_385, 32_769}
          ] do
        t =
          GPU.from_file_ranges!(:u8, {len}, [{path, off, 0, len}], alloc_mode: :persistent_weight)

        assert Nx.to_binary(t) == binary_part(raw, off, len)
        Nx.backend_deallocate(t)
      end

      # Unaligned dst offset concat (first slice 333 bytes, second starts at dst offset 333).
      t_cat =
        GPU.from_file_ranges!(
          :u8,
          {20_000},
          [{path, 16_383, 0, 333}, {path, 512, 333, 19_667}],
          alloc_mode: :persistent_weight
        )

      assert Nx.to_binary(t_cat) ==
               binary_part(raw, 16_383, 333) <> binary_part(raw, 512, 19_667)

      Nx.backend_deallocate(t_cat)

      # macOS HOST_VM_INFO64 persistent-weight pressure gate: reject huge reserve, allow 0/unset.
      if match?({:unix, :darwin}, :os.type()) do
        prev = System.get_env("DFM_VM_PRESSURE_RESERVE_MB")

        on_exit(fn ->
          if prev == nil,
            do: System.delete_env("DFM_VM_PRESSURE_RESERVE_MB"),
            else: System.put_env("DFM_VM_PRESSURE_RESERVE_MB", prev)
        end)

        System.put_env("DFM_VM_PRESSURE_RESERVE_MB", "99999999")

        assert {:error, %GPU.OutOfMemoryError{}} =
                 GPU.from_file_ranges(:u8, {4096}, [{path, 512, 0, 4096}],
                   alloc_mode: :persistent_weight
                 )

        System.put_env("DFM_VM_PRESSURE_RESERVE_MB", "0")

        t_ok =
          GPU.from_file_ranges!(:u8, {4096}, [{path, 512, 0, 4096}],
            alloc_mode: :persistent_weight
          )

        assert Nx.to_binary(t_ok) == binary_part(raw, 512, 4096)
        Nx.backend_deallocate(t_ok)
      end

      :ok = GPU.sync()
    end
  end

  describe "Safetensors index and interval security validation" do
    test "rejects overlapping intervals, weight_map path escapes, symlink shards, and shard mutation" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      # 1. Overlapping payload intervals
      ov_dir = Path.join(dir, "overlap")

      write_json_shard!(
        ov_dir,
        %{
          "a" => %{"dtype" => "U8", "shape" => [8], "data_offsets" => [0, 8]},
          "b" => %{"dtype" => "U8", "shape" => [8], "data_offsets" => [4, 12]}
        },
        <<0::size(96)>>
      )

      assert_raise ArgumentError, ~r/overlapping safetensors data_offsets/, fn ->
        Safetensors.open!(ov_dir)
      end

      # 2. weight_map path escapes and malformed/duplicate index JSON
      for bad_path <- ["../escape.safetensors", "/etc/passwd", "sub/../../escape.safetensors"] do
        esc_dir = Path.join(dir, "esc_#{:erlang.phash2(bad_path)}")
        write_index!(esc_dir, %{"w" => bad_path})

        assert_raise ArgumentError, ~r/escapes model directory|unsafe weight_map/, fn ->
          Safetensors.open!(esc_dir)
        end
      end

      bad_json_dir = Path.join(dir, "bad_json")
      File.mkdir_p!(bad_json_dir)
      File.write!(Path.join(bad_json_dir, "model.safetensors.index.json"), "{not-valid-json")
      assert_raise ArgumentError, ~r/malformed JSON/, fn -> Safetensors.open!(bad_json_dir) end

      dup_json_dir = Path.join(dir, "dup_json")
      File.mkdir_p!(dup_json_dir)

      File.write!(
        Path.join(dup_json_dir, "model.safetensors.index.json"),
        ~s({"weight_map":{"a":"x.safetensors","a":"y.safetensors"}})
      )

      assert_raise RuntimeError, ~r/duplicate safetensors header key/, fn ->
        Safetensors.open!(dup_json_dir)
      end

      # 3. External symlink shard and HF Hub snapshot symlink escaping blobs/
      outside_dir = Path.join(dir, "outside")
      File.mkdir_p!(outside_dir)
      outside_shard = Path.join(outside_dir, "secret.safetensors")
      build_safetensors_file!(outside_shard, [{"w", "U8", {4}, <<1, 2, 3, 4>>}])

      ext_link_dir = Path.join(dir, "ext_symlink")
      File.mkdir_p!(ext_link_dir)
      :ok = File.ln_s(outside_shard, Path.join(ext_link_dir, "shard.safetensors"))
      write_index!(ext_link_dir, %{"w" => "shard.safetensors"})

      assert_raise ArgumentError, ~r/symlink safetensors shard/, fn ->
        Safetensors.open!(ext_link_dir)
      end

      hub_esc = Path.join(dir, "hub_esc")
      snap_esc = Path.join([hub_esc, "models--test--bad", "snapshots", "rev1"])
      File.mkdir_p!(Path.join([hub_esc, "models--test--bad", "blobs"]))
      File.mkdir_p!(snap_esc)
      :ok = File.ln_s(outside_shard, Path.join(snap_esc, "model.safetensors"))
      prev_hub = System.get_env("HF_HUB_CACHE")
      System.put_env("HF_HUB_CACHE", hub_esc)

      try do
        assert_raise ArgumentError, ~r/escapes HF cache blobs/, fn ->
          Safetensors.open!(snap_esc)
        end
      after
        if prev_hub == nil,
          do: System.delete_env("HF_HUB_CACHE"),
          else: System.put_env("HF_HUB_CACHE", prev_hub)
      end

      # 4. Post-open shard replacement detected before reading
      mut_dir = Path.join(dir, "mut_shard")
      File.mkdir_p!(mut_dir)
      mut_shard = Path.join(mut_dir, "model.safetensors")
      build_safetensors_file!(mut_shard, [{"a", "U8", {4}, <<1, 2, 3, 4>>}])
      mut_store = Safetensors.open!(mut_dir)
      repl_shard = Path.join(mut_dir, "replacement.safetensors")
      build_safetensors_file!(repl_shard, [{"a", "U8", {4}, <<9, 9, 9, 9>>}])
      File.rename!(repl_shard, mut_shard)

      assert_raise RuntimeError, ~r/changed on disk since header parse/, fn ->
        Safetensors.with_reader(mut_store, &Safetensors.read_raw!(&1, "a"))
      end
    end

    @tag :gpu
    test "load_3d_axis1_concat! handles zero-row 3D tensors cleanly without invalid_range" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      build_safetensors_file!(Path.join(dir, "model.safetensors"), [
        {"z_a", "U32", {0, 2, 4}, <<>>},
        {"z_b", "U32", {0, 3, 4}, <<>>}
      ])

      zero3d_store = Safetensors.open!(dir)

      case GPU.context() do
        {:ok, _} ->
          z_out = Safetensors.load_3d_axis1_concat!(zero3d_store, ["z_a", "z_b"])
          assert z_out.shape == {0, 5, 4} and z_out.type == {:u, 32}

        other ->
          refute System.get_env("DFM_REQUIRE_METAL4") == "1",
                 "expected GPU.context(), got #{inspect(other)}"
      end
    end

    @tag :gpu
    test "validates GPU memory limits, pool flush, and conflicting memory modes on warm JIT" do
      {:ok, orig} = GPU.memory_info()
      conflicting_mode = if orig.host_wrap, do: :discrete, else: :unified

      on_exit(fn ->
        _ = GPU.set_memory_limit(orig.memory_limit)
        _ = GPU.set_cache_limit(orig.cache_limit)
      end)

      assert_raise ArgumentError, ~r/gpu_memory_limit/, fn ->
        GPU.context(gpu_memory_limit: "not-a-number")
      end

      assert_raise ArgumentError, ~r/gpu_cache_limit/, fn -> GPU.context(gpu_cache_limit: -1) end

      assert_raise ArgumentError, ~r/gpu_memory_limit/, fn ->
        GPU.context(gpu_memory_limit: 0x8000_0000_0000_0000)
      end

      assert_raise ArgumentError, ~r/pinned_staging_chunk_bytes/, fn ->
        GPU.context(pinned_staging_chunk_bytes: 1024)
      end

      custom_limit = max(orig.live_bytes + 512 * 1024 * 1024, 1024 * 1024 * 1024)
      :ok = GPU.set_cache_limit(64 * 1024 * 1024)
      {:ok, tmp_buf} = GPU.from_binary(:binary.copy(<<1>>, 256 * 1024))
      :ok = GPU.deallocate(tmp_buf)
      :ok = GPU.sync()

      :ok =
        Safetensors.configure_gpu_memory_limits!(
          gpu_memory_limit: custom_limit,
          gpu_cache_limit: 32 * 1024 * 1024,
          free_pooled_memory: true
        )

      {:ok, updated} = GPU.memory_info()

      assert updated.memory_limit == custom_limit and updated.cache_limit == 32 * 1024 * 1024 and
               updated.pooled_bytes == 0

      fun = fn x -> Nx.add(x, 1.0) end
      x = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32) |> Nx.backend_transfer(@gpu_backend)

      assert DarkFlameMaster.jit(fun, device: :gpu).(x)
             |> Nx.backend_copy(Nx.BinaryBackend)
             |> Nx.to_flat_list() == [2.0, 3.0, 4.0, 5.0]

      assert_raise ArgumentError, ~r/gpu_memory_limit/, fn ->
        DarkFlameMaster.jit(fun, device: :gpu, gpu_memory_limit: -1).(x)
      end

      assert_raise ArgumentError, ~r/gpu_memory_mode/, fn ->
        DarkFlameMaster.jit(fun, device: :gpu, gpu_memory_mode: :invalid_mode).(x)
      end

      assert_raise RuntimeError, ~r/already initialized in (unified|discrete) memory mode/, fn ->
        DarkFlameMaster.jit(fun, device: :gpu, gpu_memory_mode: conflicting_mode).(x)
      end

      Nx.backend_deallocate(x)
    end
  end
end
