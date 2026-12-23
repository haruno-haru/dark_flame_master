unless Code.ensure_loaded?(Benchmarks.LLM.Safetensors) do
  Code.require_file("../benchmarks/llm/safetensors.ex", __DIR__)
end

defmodule DarkFlameMaster.GPUFileLoaderTest do
  use ExUnit.Case, async: false

  alias Benchmarks.LLM.Safetensors
  alias DarkFlameMaster.{Backend, GPU, NIF}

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
    test "rejects duplicate keys inside a single shard JSON header" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      shard = Path.join(dir, "model.safetensors")

      dup_json =
        ~s({"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})

      write_safetensors_raw!(shard, dup_json, :binary.copy(<<0>>, 8))

      assert_raise RuntimeError, ~r/duplicate safetensors header key/, fn ->
        Safetensors.open!(dir)
      end
    end

    test "rejects duplicate keys and weight_map mismatches across shards in multi-shard index" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      s1 = Path.join(dir, "s1.safetensors")
      s2 = Path.join(dir, "s2.safetensors")

      build_safetensors_file!(s1, [
        {"dup.weight", "F32", {2}, <<1.0::float-32-little, 2.0::float-32-little>>}
      ])

      build_safetensors_file!(s2, [
        {"dup.weight", "F32", {2}, <<3.0::float-32-little, 4.0::float-32-little>>}
      ])

      index =
        %{
          "weight_map" => %{
            "dup.weight" => "s1.safetensors",
            "other.weight" => "s2.safetensors"
          }
        }
        |> :json.encode()
        |> IO.iodata_to_binary()

      File.write!(Path.join(dir, "model.safetensors.index.json"), index)

      assert_raise ArgumentError, ~r/weight_map mismatch/, fn ->
        Safetensors.open!(dir)
      end

      # Reject shard containing an undeclared extra key
      build_safetensors_file!(s2, [
        {"other.weight", "F32", {2}, <<3.0::float-32-little, 4.0::float-32-little>>},
        {"extra.weight", "F32", {2}, <<5.0::float-32-little, 6.0::float-32-little>>}
      ])

      assert_raise ArgumentError, ~r/weight_map mismatch/, fn ->
        Safetensors.open!(dir)
      end

      # Also reject shard strictly missing a key declared in weight_map (with zero extra keys)
      build_safetensors_file!(s2, [
        {"other.weight", "F32", {2}, <<3.0::float-32-little, 4.0::float-32-little>>}
      ])

      missing_index =
        %{
          "weight_map" => %{
            "dup.weight" => "s1.safetensors",
            "other.weight" => "s2.safetensors",
            "missing.weight" => "s2.safetensors"
          }
        }
        |> :json.encode()
        |> IO.iodata_to_binary()

      File.write!(Path.join(dir, "model.safetensors.index.json"), missing_index)

      assert_raise ArgumentError, ~r/weight_map mismatch/, fn ->
        Safetensors.open!(dir)
      end
    end

    test "rejects reversed offsets, OOB end offsets, and shape/byte-length mismatches" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      shard = Path.join(dir, "model.safetensors")

      # Reversed offsets [8, 4]
      rev_json = ~s({"a":{"dtype":"F32","shape":[1],"data_offsets":[8,4]}})
      write_safetensors_raw!(shard, rev_json, :binary.copy(<<0>>, 16))

      assert_raise RuntimeError, ~r/invalid safetensors data_offsets/, fn ->
        Safetensors.open!(dir)
      end

      # End offset past EOF
      oob_json = ~s({"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})
      write_safetensors_raw!(shard, oob_json, :binary.copy(<<0>>, 8))

      assert_raise RuntimeError, ~r/exceeds file size/, fn ->
        Safetensors.open!(dir)
      end

      # Exact byte length mismatch vs shape * dtype_bytes
      mismatch_json = ~s({"a":{"dtype":"F32","shape":[4],"data_offsets":[0,12]}})
      write_safetensors_raw!(shard, mismatch_json, :binary.copy(<<0>>, 16))

      assert_raise RuntimeError, ~r/byte length mismatch/, fn ->
        Safetensors.open!(dir)
      end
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
      link_path = Path.join(snap_dir, "model.safetensors")

      big_off = 4 * 1024 * 1024 * 1024 + 4096

      payload =
        <<1.5::float-32-little, -2.25::float-32-little, 3.75::float-32-little,
          4.0::float-32-little>>

      header_json =
        %{
          "pad" => %{
            "dtype" => "U8",
            "shape" => [big_off],
            "data_offsets" => [0, big_off]
          },
          "big.weight" => %{
            "dtype" => "F32",
            "shape" => [4],
            "data_offsets" => [big_off, big_off + byte_size(payload)]
          }
        }
        |> :json.encode()
        |> IO.iodata_to_binary()

      header_len = byte_size(header_json)
      data_base = 8 + header_len

      {:ok, fd} = :file.open(blob_path, [:write, :read, :raw, :binary])

      try do
        :ok = :file.pwrite(fd, 0, <<header_len::little-unsigned-64, header_json::binary>>)
        :ok = :file.pwrite(fd, data_base + big_off, payload)
      after
        :file.close(fd)
      end

      :ok = File.ln_s("../../blobs/blob_4g.bin", link_path)

      prev_hub = System.get_env("HF_HUB_CACHE")
      System.put_env("HF_HUB_CACHE", hub_dir)

      try do
        # Access through a symlinked model_dir pointing at the HF snapshot directory
        store = Safetensors.open!(link_model_dir)
        meta = Map.fetch!(store.entries, "big.weight")
        assert meta.offset == data_base + big_off
        assert meta.offset > 0xFFFF_FFFF
        assert meta.byte_len == 16
        assert String.ends_with?(meta.real_path, "/models--test--demo/blobs/blob_4g.bin")

        assert {^payload, {:f, 32}, {4}} =
                 Safetensors.with_reader(store, &Safetensors.read_raw!(&1, "big.weight"))

        # Alternate HF cache root (HF_HUB_CACHE pointing elsewhere) must also resolve ../../blobs
        System.put_env("HF_HUB_CACHE", Path.join(dir, "other_hub"))
        alt_store = Safetensors.open!(snap_dir)
        assert Map.fetch!(alt_store.entries, "big.weight").real_path == meta.real_path
      after
        if prev_hub == nil do
          System.delete_env("HF_HUB_CACHE")
        else
          System.put_env("HF_HUB_CACHE", prev_hub)
        end
      end
    end

    test "handles 0-byte empty tensors and rejects gaps, trailing bytes, invalid metadata, and empty concat" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      # 1. Valid 0-byte empty tensor + valid __metadata__
      empty_dir = Path.join(dir, "empty_ok")
      File.mkdir_p!(empty_dir)

      empty_header =
        %{
          "__metadata__" => %{"format" => "test"},
          "empty.weight" => %{"dtype" => "F32", "shape" => [0, 4], "data_offsets" => [0, 0]},
          "real.weight" => %{"dtype" => "F32", "shape" => [2], "data_offsets" => [0, 8]}
        }
        |> :json.encode()
        |> IO.iodata_to_binary()

      write_safetensors_raw!(
        Path.join(empty_dir, "model.safetensors"),
        empty_header,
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

      # 2. Reject payload gap [0, 4] then [8, 12]
      gap_dir = Path.join(dir, "gap")
      File.mkdir_p!(gap_dir)

      gap_header =
        %{
          "a" => %{"dtype" => "U8", "shape" => [4], "data_offsets" => [0, 4]},
          "b" => %{"dtype" => "U8", "shape" => [4], "data_offsets" => [8, 12]}
        }
        |> :json.encode()
        |> IO.iodata_to_binary()

      write_safetensors_raw!(
        Path.join(gap_dir, "model.safetensors"),
        gap_header,
        :binary.copy(<<0>>, 12)
      )

      assert_raise ArgumentError, ~r/gap in safetensors/, fn ->
        Safetensors.open!(gap_dir)
      end

      # 3. Reject trailing uncovered bytes past last tensor
      trail_dir = Path.join(dir, "trail")
      File.mkdir_p!(trail_dir)

      trail_header =
        %{"a" => %{"dtype" => "U8", "shape" => [4], "data_offsets" => [0, 4]}}
        |> :json.encode()
        |> IO.iodata_to_binary()

      write_safetensors_raw!(
        Path.join(trail_dir, "model.safetensors"),
        trail_header,
        :binary.copy(<<0>>, 8)
      )

      assert_raise ArgumentError, ~r/trailing bytes/, fn ->
        Safetensors.open!(trail_dir)
      end

      # 4. Reject invalid non-string __metadata__ values
      bad_meta_dir = Path.join(dir, "bad_meta")
      File.mkdir_p!(bad_meta_dir)

      bad_meta_header =
        %{
          "__metadata__" => %{"bad" => 123},
          "a" => %{"dtype" => "U8", "shape" => [4], "data_offsets" => [0, 4]}
        }
        |> :json.encode()
        |> IO.iodata_to_binary()

      write_safetensors_raw!(
        Path.join(bad_meta_dir, "model.safetensors"),
        bad_meta_header,
        :binary.copy(<<0>>, 4)
      )

      assert_raise ArgumentError, ~r/invalid safetensors __metadata__/, fn ->
        Safetensors.open!(bad_meta_dir)
      end
    end
  end

  describe "direct GPU file-range streaming and page-aligned persistent weights" do
    @tag :gpu
    test "streams odd unaligned offsets, 2D concat, 3D axis-1 interleave, paired tables, and >=4 GiB offsets" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      # Build a shard whose data_base is deliberately odd (2903 bytes) to verify unaligned U32/BF16 reads.
      shard1 = Path.join(dir, "model-00001-of-00002.safetensors")
      shard2 = Path.join(dir, "model-00002-of-00002.safetensors")

      w_a =
        for i <- 0..(64 * 16 - 1), into: <<>>, do: <<rem(i * 37 + 11, 65536)::unsigned-little-32>>

      w_b =
        for i <- 0..(32 * 16 - 1), into: <<>>, do: <<rem(i * 53 + 19, 65536)::unsigned-little-32>>

      # Rank-3 expert weights: gate [E=4, I=8, K=16] and up [E=4, I=8, K=16] in U32
      gate_t =
        Nx.iota({4, 8, 16}, type: :u32)
        |> Nx.add(1000)

      up_t =
        Nx.iota({4, 8, 16}, type: :u32)
        |> Nx.add(5000)

      tab0 = Nx.iota({12, 8}, type: :bf16)
      tab1 = Nx.iota({12, 8}, type: :bf16) |> Nx.add(100)

      base_h1 =
        %{
          "proj.a" => %{
            "dtype" => "U32",
            "shape" => [64, 16],
            "data_offsets" => [0, byte_size(w_a)]
          },
          "moe.gate" => %{
            "dtype" => "U32",
            "shape" => [4, 8, 16],
            "data_offsets" => [byte_size(w_a), byte_size(w_a) + byte_size(Nx.to_binary(gate_t))]
          }
        }
        |> :json.encode()
        |> IO.iodata_to_binary()

      # Pad JSON with trailing spaces so 8 + byte_size(padded) == 2903 (odd!).
      pad_len = max(2903 - 8 - byte_size(base_h1), 1)
      pad_len = if rem(8 + byte_size(base_h1) + pad_len, 2) == 0, do: pad_len + 1, else: pad_len

      build_safetensors_file!(
        shard1,
        [
          {"proj.a", "U32", {64, 16}, w_a},
          {"moe.gate", "U32", {4, 8, 16}, Nx.to_binary(gate_t)}
        ],
        pad_len
      )

      build_safetensors_file!(
        shard2,
        [
          {"proj.b", "U32", {32, 16}, w_b},
          {"moe.up", "U32", {4, 8, 16}, Nx.to_binary(up_t)},
          {"tab.0", "BF16", {12, 8}, Nx.to_binary(tab0)},
          {"tab.1", "BF16", {12, 8}, Nx.to_binary(tab1)}
        ]
      )

      index =
        %{
          "weight_map" => %{
            "proj.a" => "model-00001-of-00002.safetensors",
            "moe.gate" => "model-00001-of-00002.safetensors",
            "proj.b" => "model-00002-of-00002.safetensors",
            "moe.up" => "model-00002-of-00002.safetensors",
            "tab.0" => "model-00002-of-00002.safetensors",
            "tab.1" => "model-00002-of-00002.safetensors"
          }
        }
        |> :json.encode()
        |> IO.iodata_to_binary()

      File.write!(Path.join(dir, "model.safetensors.index.json"), index)

      store = Safetensors.open!(dir)
      assert rem(store.entries["proj.a"].offset, 2) == 1

      # 1. Single-range odd-offset load
      t_a = Safetensors.load_tensor_to_gpu!(store, "proj.a")
      assert %Nx.Tensor{type: {:u, 32}, shape: {64, 16}, data: %Backend{device: :gpu}} = t_a
      assert Nx.to_binary(t_a) == w_a

      # 2. 2D horizontal concat across two shards
      t_ab = Safetensors.load_axis0_concat_to_gpu!(store, ["proj.a", "proj.b"])
      assert %Nx.Tensor{type: {:u, 32}, shape: {96, 16}, data: %Backend{device: :gpu}} = t_ab
      assert Nx.to_binary(t_ab) == w_a <> w_b

      # 3. 3D [E, 2*I, K] axis-1 interleave (both list and 2-key arities)
      expected_3d = Nx.concatenate([gate_t, up_t], axis: 1) |> Nx.to_binary()

      t_3d = Safetensors.load_3d_axis1_concat!(store, ["moe.gate", "moe.up"])
      assert %Nx.Tensor{type: {:u, 32}, shape: {4, 16, 16}, data: %Backend{device: :gpu}} = t_3d
      assert Nx.to_binary(t_3d) == expected_3d

      t_3d_pair = Safetensors.load_3d_axis1_concat!(store, "moe.gate", "moe.up", @gpu_backend)
      assert Nx.to_binary(t_3d_pair) == expected_3d

      # 4. Paired tables
      [{t_pair, offsets}] =
        Safetensors.load_paired_tables!(store, [{"tab.0", "tab.1"}], @gpu_backend)

      assert offsets == [0, 12]
      assert t_pair.shape == {24, 8}
      assert Nx.to_binary(t_pair) == Nx.to_binary(Nx.concatenate([tab0, tab1], axis: 0))

      # 5. Sparse file >= 4 GiB offset direct GPU load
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

      # Clean up tensors explicitly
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

      # 656_000 bytes (164_000 f32):
      # - 1/8-power-of-two quantize_alloc_bytes rounds to 720_896 B (+64_896 B)
      # - exact OS page rounding rounds to 671_744 B (16 KiB) or 659_456 B (4 KiB)
      n_elems = 164_000
      n_bytes = n_elems * 4
      quantized_bytes = 720_896
      weight_path = Path.join(dir, "exact_weight.bin")
      w_data = for i <- 0..(n_elems - 1), into: <<>>, do: <<rem(i, 17) * 0.25::float-32-native>>
      File.write!(weight_path, w_data)

      t_w =
        GPU.from_file_ranges!(:f32, {n_elems}, [{weight_path, 0, 0, n_bytes}],
          alloc_mode: :persistent_weight
        )

      {:ok, during_info} = GPU.memory_info()
      delta_live = during_info.live_bytes - before_info.live_bytes
      assert delta_live >= n_bytes
      # Strictly matches OS page rounding (659_456 B at 4 KiB or 671_744 B at 16 KiB),
      # strictly below 1/8-power-of-two quantized class (720_896 B).
      assert delta_live in [659_456, 671_744]
      assert delta_live < quantized_bytes
      assert rem(delta_live, 4096) == 0

      # Verify :default mode uses 1/8-power-of-two quantization (720_896 B) for the same size
      t_default =
        GPU.from_file_ranges!(:f32, {n_elems}, [{weight_path, 0, 0, n_bytes}],
          alloc_mode: :default
        )

      {:ok, after_default_info} = GPU.memory_info()
      delta_default = after_default_info.live_bytes - during_info.live_bytes
      assert delta_default == quantized_bytes
      assert delta_default > delta_live
      Nx.backend_deallocate(t_default)

      # Directly consume the persistent weight buffer inside a compiled GPU kernel (Metal 4 when enabled).
      x_gpu =
        Nx.broadcast(Nx.tensor(2.0, type: :f32), {n_elems})
        |> Nx.backend_transfer(@gpu_backend)

      f =
        DarkFlameMaster.compile(
          fn a, b -> Nx.add(a, b) end,
          [t_w, x_gpu],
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

      expected_vals = for i <- 0..7, do: rem(i, 17) * 0.25 + 2.0

      for {got, exp} <- Enum.zip(out_vals, expected_vals) do
        assert_in_delta got, exp, 1.0e-5
      end

      if metal4_enabled?() do
        m4_after = GPU.metal4_bridge_info().exec_count
        assert m4_after > m4_before
      end

      Nx.backend_deallocate(x_gpu)
      Nx.backend_deallocate(out)
      :ok = GPU.free_pooled_memory()
      {:ok, pre_free} = GPU.memory_info()
      assert pre_free.pooled_bytes == 0

      # Deallocate persistent weight and sync: MUST destroy directly without entering reuse pool!
      Nx.backend_deallocate(t_w)
      :ok = GPU.sync()
      {:ok, post_free} = GPU.memory_info()
      assert post_free.pooled_bytes == 0
      assert post_free.live_bytes == pre_free.live_bytes - delta_live
    end

    @tag :gpu
    test "rejects symlinks, non-regular files, and out-of-bounds ranges, and configures memory limits" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      reg = Path.join(dir, "reg.bin")
      sym = Path.join(dir, "sym.bin")
      File.write!(reg, :binary.copy(<<1, 2, 3, 4>>, 16))
      :ok = File.ln_s(reg, sym)

      assert {:error, :symlink_not_allowed} =
               GPU.from_file_ranges(:u8, {16}, [{sym, 0, 0, 16}])

      assert {:error, :not_regular_file} =
               GPU.from_file_ranges(:u8, {16}, [{dir, 0, 0, 0}])

      fifo = Path.join(dir, "pipe.fifo")
      {_, 0} = System.cmd("mkfifo", [fifo])

      assert {:error, :not_regular_file} =
               GPU.from_file_ranges(:u8, {16}, [{fifo, 0, 0, 16}])

      # Small :default mode load uses slab storage without standalone 16 KiB wrap mismatch.
      small_t =
        GPU.from_file_ranges!(:u8, {1}, [{reg, 0, 0, 1}], alloc_mode: :default)

      assert Nx.to_flat_list(Nx.backend_transfer(small_t, Nx.BinaryBackend)) == [1]
      Nx.backend_deallocate(small_t)

      assert {:error, :invalid_range} =
               GPU.from_file_ranges(:u8, {16}, [{reg, 60, 0, 16}])

      assert {:error, :invalid_range} =
               GPU.from_file_ranges(:u8, {16}, [{reg, 0, 12, 8}])

      assert {:error, :invalid_range} =
               GPU.from_file_ranges(:u8, {32}, [{reg, 0, 0, 16, 8, 2}])

      # Verify Safetensors.configure_gpu_memory_limits!/1 flushes pooled memory even with a
      # non-zero gpu_cache_limit (so gpu_cache_limit: 0 cannot mask free_pooled_memory: true).
      {:ok, orig} = GPU.memory_info()

      on_exit(fn ->
        _ = GPU.set_memory_limit(orig.memory_limit)
        _ = GPU.set_cache_limit(orig.cache_limit)
      end)

      custom_limit = max(orig.live_bytes + 512 * 1024 * 1024, 1024 * 1024 * 1024)
      initial_cache_limit = 64 * 1024 * 1024
      target_cache_limit = 32 * 1024 * 1024
      :ok = GPU.set_cache_limit(initial_cache_limit)
      {:ok, tmp_buf} = GPU.from_binary(:binary.copy(<<1>>, 256 * 1024))
      :ok = GPU.deallocate(tmp_buf)
      :ok = GPU.sync()
      {:ok, before_flush} = GPU.memory_info()
      assert before_flush.pooled_bytes > 0

      :ok =
        Safetensors.configure_gpu_memory_limits!(
          gpu_memory_limit: custom_limit,
          gpu_cache_limit: target_cache_limit,
          free_pooled_memory: true
        )

      {:ok, updated} = GPU.memory_info()
      assert updated.memory_limit == custom_limit
      assert updated.cache_limit == target_cache_limit
      assert updated.pooled_bytes == 0

      # Verify post-read stat verification (safetensors.ex:963) catches mid-read shard replacement
      # AND releases the loaded GPU buffer without leaking live_bytes.
      post_dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(post_dir) end)
      chunk_4m = :binary.copy(<<0xAB>>, 4 * 1024 * 1024)
      post_shard = Path.join(post_dir, "model.safetensors")
      post_repl = Path.join(post_dir, "repl.safetensors")
      build_safetensors_file!(post_shard, [{"big", "U8", {byte_size(chunk_4m)}, chunk_4m}])

      build_safetensors_file!(post_repl, [
        {"big", "U8", {byte_size(chunk_4m)}, :binary.copy(<<0xCD>>, 4 * 1024 * 1024)}
      ])

      post_store = Safetensors.open!(post_dir)
      post_meta = Map.fetch!(post_store.entries, "big")
      post_real = Map.get(post_meta, :real_path, post_meta.shard)

      # Read 16 x 4 MiB = 64 MiB so a concurrent rename lands deterministically between pre-read
      # and post-read stat checks (proved by alloc_seq incrementing when load_ranges_to_gpu! runs).
      ranges_64m =
        for i <- 0..15 do
          {post_real, post_meta.offset, i * byte_size(chunk_4m), byte_size(chunk_4m)}
        end

      :ok = GPU.sync()
      :ok = GPU.free_pooled_memory()
      {:ok, mem_pre_postread} = GPU.memory_info()

      hit_postread? =
        Enum.reduce_while(0..15, false, fn attempt, _acc ->
          if attempt > 0 do
            build_safetensors_file!(post_shard, [{"big", "U8", {byte_size(chunk_4m)}, chunk_4m}])

            build_safetensors_file!(post_repl, [
              {"big", "U8", {byte_size(chunk_4m)}, :binary.copy(<<0xCD>>, 4 * 1024 * 1024)}
            ])
          end

          st = Safetensors.open!(post_dir)
          pm = Map.fetch!(st.entries, "big")
          {:ok, mem_try_before} = GPU.memory_info()
          delay_ms = div(attempt, 2)

          renamer =
            Task.async(fn ->
              if delay_ms > 0, do: Process.sleep(delay_ms)
              File.rename!(post_repl, post_shard)
            end)

          res =
            try do
              t =
                Safetensors.load_ranges_verified_to_gpu!(
                  {:u, 8},
                  {16 * byte_size(chunk_4m)},
                  ranges_64m,
                  [pm]
                )

              _ = Nx.backend_deallocate(t)
              :succeeded
            rescue
              e in RuntimeError ->
                {:raised, Exception.message(e)}
            end

          Task.await(renamer, :infinity)
          {:ok, mem_try_after} = GPU.memory_info()

          case res do
            {:raised, msg} ->
              assert msg =~ "changed on disk since header parse"

              if mem_try_after.alloc_seq > mem_try_before.alloc_seq do
                {:halt, true}
              else
                {:cont, false}
              end

            :succeeded ->
              {:cont, false}
          end
        end)

      assert hit_postread?,
             "expected concurrent shard replacement to hit post-read stat verification"

      :ok = GPU.sync()
      :ok = GPU.free_pooled_memory()
      {:ok, mem_post_postread} = GPU.memory_info()
      assert mem_post_postread.live_bytes - mem_pre_postread.live_bytes < 1024 * 1024

      # Verify NIF.gpu_from_binary_persistent/2 allocates page-aligned (>= 16 KiB) persistent storage
      # and releases live_bytes cleanly on deallocate.
      :ok = GPU.sync()
      :ok = GPU.free_pooled_memory()
      {:ok, mem_p0} = GPU.memory_info()
      {:ok, ctx} = GPU.context()
      {:ok, pbuf} = NIF.gpu_from_binary_persistent(ctx, :binary.copy(<<7>>, 5000))
      {:ok, mem_p1} = GPU.memory_info()
      p_delta = mem_p1.live_bytes - mem_p0.live_bytes
      assert p_delta >= 16_384 and rem(p_delta, 4096) == 0
      assert {:ok, <<7, 7, 7, 7>>} = NIF.gpu_to_binary(pbuf, 4)
      assert :ok = NIF.gpu_deallocate(pbuf)
      :ok = GPU.sync()
      :ok = GPU.free_pooled_memory()
      {:ok, mem_p2} = GPU.memory_info()
      assert mem_p2.live_bytes - mem_p0.live_bytes == 0

      # Verify verify_metas_stats! deduplicates by {real_path, stat}, NOT real_path alone,
      # so a second stale meta sharing real_path MUST still be rejected.
      dedup_dir = Path.join(dir, "dedup_stat")
      File.mkdir_p!(dedup_dir)
      dedup_shard = Path.join(dedup_dir, "model.safetensors")
      build_safetensors_file!(dedup_shard, [{"a", "U8", {16}, :binary.copy(<<1>>, 16)}])
      st_d = Safetensors.open!(dedup_dir)
      m_good = Map.fetch!(st_d.entries, "a")
      m_stale = %{m_good | stat: {m_good.stat |> elem(0), (m_good.stat |> elem(1)) + 1, 0, 0}}

      assert_raise RuntimeError, ~r/changed on disk since header parse/, fn ->
        Safetensors.load_ranges_verified_to_gpu!(
          {:u, 8},
          {16},
          [{m_good.real_path, m_good.offset, 0, m_good.byte_len}],
          [m_good, m_stale]
        )
      end

      # Verify with_reader/2 frees loaded GPU tensors in its return value if post-read stat check fails,
      # load_paired_tables!/4 validates ALL groups upfront before allocating any GPU buffer, and
      # gpu_backend_device_id rejects invalid backend keys like device_idx: 1.
      wr_dir = Path.join(dir, "wr_cleanup")
      File.mkdir_p!(wr_dir)
      wr_shard = Path.join(wr_dir, "model.safetensors")
      wr_repl = Path.join(wr_dir, "wr_repl.safetensors")
      big_1m = :binary.copy(<<0x5A>>, 1024 * 1024)
      qw_w = :binary.copy(<<0x11, 0x22, 0x33, 0x44>>, 8)
      qw_s = :binary.copy(<<0x00, 0x3C>>, 1)

      build_safetensors_file!(wr_shard, [
        {"big", "U8", {byte_size(big_1m)}, big_1m},
        {"p.weight", "U32", {1, 8}, qw_w},
        {"p.scales", "BF16", {1, 1}, qw_s},
        {"p.biases", "BF16", {1, 1}, qw_s}
      ])

      build_safetensors_file!(wr_repl, [
        {"big", "U8", {byte_size(big_1m)}, :binary.copy(<<0x3C>>, 1024 * 1024)}
      ])

      wr_store = Safetensors.open!(wr_dir)
      caller_gpu = Nx.tensor([7.0, 8.0], type: :f32) |> Nx.backend_transfer(@gpu_backend)

      :ok = GPU.sync()
      :ok = GPU.free_pooled_memory()
      {:ok, mem_wr0} = GPU.memory_info()

      assert_raise RuntimeError, ~r/changed on disk since header parse/, fn ->
        Safetensors.with_reader(wr_store, fn reader ->
          t_gpu = Safetensors.load_tensor_to_gpu!(wr_store, "big")

          qw =
            Safetensors.load_quantized_weight!(
              reader,
              "p",
              %{bits: 4, group_size: 64},
              @gpu_backend
            )

          File.rename!(wr_repl, wr_shard)
          %{caller: caller_gpu, loaded: t_gpu, qw: qw}
        end)
      end

      # Pre-existing caller-owned GPU tensor MUST remain live after with_reader/2 rollback.
      assert Nx.to_flat_list(Nx.backend_copy(caller_gpu, Nx.BinaryBackend)) == [7.0, 8.0]
      :ok = Nx.backend_deallocate(caller_gpu)

      :erlang.garbage_collect()
      :ok = GPU.sync()
      :ok = GPU.free_pooled_memory()
      {:ok, mem_wr1} = GPU.memory_info()
      assert mem_wr1.live_bytes - mem_wr0.live_bytes < 512 * 1024

      # load_paired_tables! pre-validates later groups before allocating any GPU buffer
      lp_dir = Path.join(dir, "lp_preval")
      File.mkdir_p!(lp_dir)

      build_safetensors_file!(Path.join(lp_dir, "model.safetensors"), [
        {"g0", "U8", {16}, :binary.copy(<<1>>, 16)},
        {"g1", "F32", {4}, <<0::size(128)>>}
      ])

      lp_store = Safetensors.open!(lp_dir)
      {:ok, mem_lp0} = GPU.memory_info()

      assert_raise ArgumentError, ~r/mismatched axis-0 concat/, fn ->
        Safetensors.load_paired_tables!(
          lp_store,
          [{"g0", "g0"}, {"g0", "g1"}],
          @gpu_backend
        )
      end

      {:ok, mem_lp1} = GPU.memory_info()
      assert mem_lp1.alloc_seq == mem_lp0.alloc_seq

      # Invalid backend option key (:device_idx) must raise ArgumentError via Backend.init/1
      assert_raise ArgumentError, ~r/unknown|device_idx|invalid/i, fn ->
        Safetensors.load_paired_tables!(
          lp_store,
          [{"g0", "g0"}],
          {DarkFlameMaster.Backend, device: :gpu, device_idx: 1}
        )
      end
    end
  end

  describe "Safetensors index and interval security validation" do
    test "rejects overlapping payload intervals, weight_map path escapes, and malformed JSON index" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      # 1. Overlapping tensor payload intervals within a single shard
      ov_dir = Path.join(dir, "overlap")
      File.mkdir_p!(ov_dir)

      ov_header =
        :json.encode(%{
          "a" => %{"dtype" => "U8", "shape" => [8], "data_offsets" => [0, 8]},
          "b" => %{"dtype" => "U8", "shape" => [8], "data_offsets" => [4, 12]}
        })
        |> IO.iodata_to_binary()

      File.write!(
        Path.join(ov_dir, "model.safetensors"),
        <<byte_size(ov_header)::little-unsigned-64, ov_header::binary, 0::size(96)>>
      )

      assert_raise ArgumentError, ~r/overlapping safetensors data_offsets/, fn ->
        Safetensors.open!(ov_dir)
      end

      # 2. weight_map path escapes (.. and absolute paths)
      for bad_path <- ["../escape.safetensors", "/etc/passwd", "sub/../../escape.safetensors"] do
        esc_dir = Path.join(dir, "esc_#{:erlang.phash2(bad_path)}")
        File.mkdir_p!(esc_dir)

        idx =
          :json.encode(%{"weight_map" => %{"w" => bad_path}})
          |> IO.iodata_to_binary()

        File.write!(Path.join(esc_dir, "model.safetensors.index.json"), idx)

        assert_raise ArgumentError, ~r/escapes model directory|unsafe weight_map/, fn ->
          Safetensors.open!(esc_dir)
        end
      end

      # 3. Malformed JSON and duplicate keys in index
      bad_json_dir = Path.join(dir, "bad_json")
      File.mkdir_p!(bad_json_dir)
      File.write!(Path.join(bad_json_dir, "model.safetensors.index.json"), "{not-valid-json")

      assert_raise ArgumentError, ~r/malformed JSON/, fn ->
        Safetensors.open!(bad_json_dir)
      end

      dup_json_dir = Path.join(dir, "dup_json")
      File.mkdir_p!(dup_json_dir)

      File.write!(
        Path.join(dup_json_dir, "model.safetensors.index.json"),
        ~s({"weight_map":{"a":"x.safetensors","a":"y.safetensors"}})
      )

      assert_raise RuntimeError, ~r/duplicate safetensors header key/, fn ->
        Safetensors.open!(dup_json_dir)
      end

      # 4. External and internal symlink shards are rejected in non-HF directories
      outside_dir = Path.join(dir, "outside")
      File.mkdir_p!(outside_dir)
      outside_shard = Path.join(outside_dir, "secret.safetensors")
      build_safetensors_file!(outside_shard, [{"w", "U8", {4}, <<1, 2, 3, 4>>}])

      ext_link_dir = Path.join(dir, "ext_symlink")
      File.mkdir_p!(ext_link_dir)
      :ok = File.ln_s(outside_shard, Path.join(ext_link_dir, "shard.safetensors"))

      File.write!(
        Path.join(ext_link_dir, "model.safetensors.index.json"),
        :json.encode(%{"weight_map" => %{"w" => "shard.safetensors"}}) |> IO.iodata_to_binary()
      )

      assert_raise ArgumentError, ~r/symlink safetensors shard/, fn ->
        Safetensors.open!(ext_link_dir)
      end

      # 4b. Internal symlink shard pointing to a regular file INSIDE model_dir is also rejected
      int_link_dir = Path.join(dir, "int_symlink")
      File.mkdir_p!(int_link_dir)
      int_real = Path.join(int_link_dir, "real.safetensors")
      build_safetensors_file!(int_real, [{"w", "U8", {4}, <<5, 6, 7, 8>>}])
      :ok = File.ln_s(int_real, Path.join(int_link_dir, "link.safetensors"))

      File.write!(
        Path.join(int_link_dir, "model.safetensors.index.json"),
        :json.encode(%{"weight_map" => %{"w" => "link.safetensors"}}) |> IO.iodata_to_binary()
      )

      assert_raise ArgumentError, ~r/symlink safetensors shard/, fn ->
        Safetensors.open!(int_link_dir)
      end

      # 5. Subdirectory symlink escaping model_dir via regular file target is rejected
      sub_esc_dir = Path.join(dir, "sub_esc")
      File.mkdir_p!(sub_esc_dir)
      :ok = File.ln_s(outside_dir, Path.join(sub_esc_dir, "sub"))

      File.write!(
        Path.join(sub_esc_dir, "model.safetensors.index.json"),
        :json.encode(%{"weight_map" => %{"w" => "sub/secret.safetensors"}})
        |> IO.iodata_to_binary()
      )

      assert_raise ArgumentError, ~r/escapes model directory/, fn ->
        Safetensors.open!(sub_esc_dir)
      end

      # 6. HF Hub snapshot symlink escaping blobs/ is rejected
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

        # 7. HF Hub repo blobs/ symlink escaping HF_HUB_CACHE is rejected
        hub_bad_blobs = Path.join(dir, "hub_bad_blobs")
        repo_bad = Path.join(hub_bad_blobs, "models--test--badblobs")
        snap_bad = Path.join([repo_bad, "snapshots", "rev1"])
        File.mkdir_p!(snap_bad)
        :ok = File.ln_s(outside_dir, Path.join(repo_bad, "blobs"))

        :ok =
          File.ln_s(
            Path.join([repo_bad, "blobs", "secret.safetensors"]),
            Path.join(snap_bad, "model.safetensors")
          )

        System.put_env("HF_HUB_CACHE", hub_bad_blobs)

        assert_raise ArgumentError, ~r/symlink safetensors shard|escapes HF cache blobs/, fn ->
          Safetensors.open!(snap_bad)
        end
      after
        if prev_hub == nil do
          System.delete_env("HF_HUB_CACHE")
        else
          System.put_env("HF_HUB_CACHE", prev_hub)
        end
      end

      # 8. Post-open shard replacement or mutation is detected across reopen and GPU loaders
      mut_dir = Path.join(dir, "mut_shard")
      File.mkdir_p!(mut_dir)
      mut_shard = Path.join(mut_dir, "model.safetensors")

      build_safetensors_file!(mut_shard, [
        {"a", "F32", {1, 2, 2},
         <<1.0::float-little-32, 2.0::float-little-32, 3.0::float-little-32,
           4.0::float-little-32>>},
        {"b", "F32", {1, 2, 2},
         <<5.0::float-little-32, 6.0::float-little-32, 7.0::float-little-32,
           8.0::float-little-32>>}
      ])

      mut_store = Safetensors.open!(mut_dir)
      repl_shard = Path.join(mut_dir, "replacement.safetensors")

      build_safetensors_file!(repl_shard, [
        {"a", "F32", {1, 2, 2},
         <<9.0::float-little-32, 9.0::float-little-32, 9.0::float-little-32,
           9.0::float-little-32>>},
        {"b", "F32", {1, 2, 2},
         <<9.0::float-little-32, 9.0::float-little-32, 9.0::float-little-32,
           9.0::float-little-32>>}
      ])

      File.rename!(repl_shard, mut_shard)

      assert_raise RuntimeError, ~r/changed on disk since header parse/, fn ->
        Safetensors.with_reader(mut_store, fn _r -> :ok end)
      end

      assert_raise RuntimeError, ~r/changed on disk since header parse/, fn ->
        Safetensors.load_tensor_to_gpu!(mut_store, "a")
      end

      assert_raise RuntimeError, ~r/changed on disk since header parse/, fn ->
        Safetensors.load_axis0_concat_to_gpu!(mut_store, ["a", "b"])
      end

      assert_raise RuntimeError, ~r/changed on disk since header parse/, fn ->
        Safetensors.load_3d_axis1_concat!(mut_store, ["a", "b"])
      end

      meta_a = Map.fetch!(mut_store.entries, "a")

      assert_raise RuntimeError, ~r/changed on disk since header parse/, fn ->
        Safetensors.load_ranges_verified_to_gpu!(
          meta_a.nx_type,
          meta_a.shape,
          [{Map.get(meta_a, :real_path, meta_a.shard), meta_a.offset, 0, meta_a.byte_len}],
          [meta_a]
        )
      end

      # 9. with_reader and read_raw! detect mid-session shard replacement after open
      mid_dir = Path.join(dir, "mid_mut_shard")
      File.mkdir_p!(mid_dir)
      mid_shard = Path.join(mid_dir, "model.safetensors")

      build_safetensors_file!(mid_shard, [
        {"x", "U8", {4}, <<1, 2, 3, 4>>}
      ])

      mid_store = Safetensors.open!(mid_dir)
      mid_repl = Path.join(mid_dir, "mid_repl.safetensors")
      build_safetensors_file!(mid_repl, [{"x", "U8", {4}, <<9, 9, 9, 9>>}])

      assert_raise RuntimeError, ~r/changed on disk since header parse/, fn ->
        Safetensors.with_reader(mid_store, fn reader ->
          File.rename!(mid_repl, mid_shard)
          Safetensors.read_raw!(reader, "x")
        end)
      end

      # 10. canonical_real_path! resolves symlinks component-by-component before collapsing ".."
      posix_root = Path.join(dir, "posix_root")
      real_other_sub = Path.join([posix_root, "other", "sub"])
      real_other_model = Path.join([posix_root, "other", "model"])
      decoy_model = Path.join(posix_root, "model")
      File.mkdir_p!(real_other_sub)
      File.mkdir_p!(real_other_model)
      File.mkdir_p!(decoy_model)

      build_safetensors_file!(Path.join(real_other_model, "model.safetensors"), [
        {"from_other", "U8", {4}, <<7, 8, 9, 10>>}
      ])

      build_safetensors_file!(Path.join(decoy_model, "model.safetensors"), [
        {"from_decoy", "U8", {4}, <<1, 1, 1, 1>>}
      ])

      :ok = File.ln_s(real_other_sub, Path.join(posix_root, "link"))
      via_symlink = Path.join([posix_root, "link", "..", "model"])
      opened = Safetensors.open!(via_symlink)
      assert Map.has_key?(opened.entries, "from_other")
      refute Map.has_key?(opened.entries, "from_decoy")

      # resolve_hf_model_dir!/2 must match open!/1 canonical POSIX symlink resolution
      resolved_dir = Safetensors.resolve_hf_model_dir!("unused/repo", model_dir: via_symlink)
      assert String.ends_with?(resolved_dir, "/other/model")
      opened_resolved = Safetensors.open!(resolved_dir)
      assert Map.has_key?(opened_resolved.entries, "from_other")
      refute Map.has_key?(opened_resolved.entries, "from_decoy")

      assert_raise File.Error, fn ->
        Safetensors.resolve_hf_model_dir!("unused/repo",
          model_dir: Path.join(real_other_model, "model.safetensors")
        )
      end

      assert_raise File.Error, fn ->
        Safetensors.resolve_hf_model_dir!("unused/repo",
          model_dir: Path.join(posix_root, "does_not_exist")
        )
      end

      # 11. open! enforces strict 64 MiB byte cap on model.safetensors.index.json
      huge_idx_dir = Path.join(dir, "huge_index")
      File.mkdir_p!(huge_idx_dir)
      huge_idx_path = Path.join(huge_idx_dir, "model.safetensors.index.json")
      {:ok, huge_fd} = :file.open(huge_idx_path, [:write, :raw, :binary])

      try do
        :ok = :file.pwrite(huge_fd, 0, "{")
        :ok = :file.pwrite(huge_fd, 64 * 1024 * 1024 + 16, "}")
      after
        :file.close(huge_fd)
      end

      assert_raise ArgumentError, ~r/exceeds maximum allowed/, fn ->
        Safetensors.open!(huge_idx_dir)
      end
    end

    @tag :gpu
    test "load_3d_axis1_concat! handles zero-row 3D tensors cleanly without invalid_range" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      zero3d_dir = Path.join(dir, "zero_3d")
      File.mkdir_p!(zero3d_dir)

      build_safetensors_file!(Path.join(zero3d_dir, "model.safetensors"), [
        {"z_a", "U32", {0, 2, 4}, <<>>},
        {"z_b", "U32", {0, 3, 4}, <<>>}
      ])

      zero3d_store = Safetensors.open!(zero3d_dir)

      case GPU.context() do
        {:ok, _} ->
          z_out = Safetensors.load_3d_axis1_concat!(zero3d_store, ["z_a", "z_b"])
          assert z_out.shape == {0, 5, 4}
          assert z_out.type == {:u, 32}

        other ->
          refute System.get_env("DFM_REQUIRE_METAL4") == "1",
                 "expected GPU.context() under DFM_REQUIRE_METAL4=1, got #{inspect(other)}"
      end
    end

    @tag :gpu
    test "GPU.context/1 validates memory policy before initializing the C context" do
      assert_raise ArgumentError, ~r/gpu_memory_limit/, fn ->
        GPU.context(gpu_memory_limit: "not-a-number")
      end

      assert_raise ArgumentError, ~r/gpu_cache_limit/, fn ->
        GPU.context(gpu_cache_limit: -1)
      end

      assert_raise ArgumentError, ~r/gpu_memory_limit/, fn ->
        GPU.context(gpu_memory_limit: 0x8000_0000_0000_0000)
      end

      assert_raise ArgumentError, ~r/pinned_staging_chunk_bytes/, fn ->
        GPU.context(pinned_staging_chunk_bytes: 1024)
      end

      # Verify in a fresh BEAM process that invalid DFM_GPU_MEMORY_LIMIT AND DFM_GPU_CACHE_LIMIT
      # each raise before NIF.gpu_init_runtime/3 creates the C context, so retrying with valid config
      # applies non-zero default limits instead of leaving the context pinned at 0/0.
      mix_bin = System.find_executable("mix")
      assert is_binary(mix_bin)

      for {env_key, bad_val} <- [
            {"DFM_GPU_MEMORY_LIMIT", "not-a-number"},
            {"DFM_GPU_CACHE_LIMIT", "not-a-number"}
          ] do
        script = """
        System.put_env(#{inspect(env_key)}, #{inspect(bad_val)})
        try do
          DarkFlameMaster.GPU.context()
          raise "expected ArgumentError for invalid #{env_key}"
        rescue
          ArgumentError -> :ok
        end
        System.delete_env(#{inspect(env_key)})
        {:ok, ctx} = DarkFlameMaster.GPU.context()
        info = DarkFlameMaster.NIF.gpu_memory_info(ctx)
        unless info.memory_limit > 0 and info.cache_limit > 0 do
          raise "expected non-zero default GPU limits after retry, got \#{inspect(info)}"
        end
        IO.puts("POLICY_RETRY_OK")
        """

        {out, status} =
          System.cmd(mix_bin, ["run", "--no-compile", "-e", script],
            env: [{"MIX_ENV", "test"}],
            stderr_to_stdout: true
          )

        assert status == 0,
               "fresh BEAM #{env_key} policy retry check failed (status=#{status}):\n#{out}"

        assert out =~ "POLICY_RETRY_OK"
      end

      # Cached explicit setters (set_memory_limit, set_cache_limit, set_pinned_staging) MUST succeed
      # even when init-only GPU policy env vars are malformed, while still enforcing DFM_GPU_MEMORY_MODE.
      {:ok, base_info} = GPU.memory_info()
      conflicting_env_mode = if base_info.host_wrap, do: "discrete", else: "unified"

      saved_setter_env =
        Map.new(
          [
            "DFM_GPU_MEMORY_LIMIT",
            "DFM_GPU_CACHE_LIMIT",
            "DFM_GPU_MEMORY_MODE",
            "DFM_GPU_ALLOC_MODE",
            "DFM_PINNED_STAGING_CHUNK_BYTES"
          ],
          &{&1, System.get_env(&1)}
        )

      try do
        System.put_env("DFM_GPU_MEMORY_LIMIT", "bad-mem")
        System.put_env("DFM_GPU_CACHE_LIMIT", "bad-cache")
        System.put_env("DFM_GPU_ALLOC_MODE", "bad-alloc")
        System.put_env("DFM_PINNED_STAGING_CHUNK_BYTES", "1")
        System.delete_env("DFM_GPU_MEMORY_MODE")

        assert :ok == GPU.set_memory_limit(base_info.memory_limit)
        assert :ok == GPU.set_memory_limit(base_info.memory_limit, gpu_memory_mode: nil)
        assert :ok == GPU.set_cache_limit(base_info.cache_limit, gpu_memory_mode: "")
        assert :ok == GPU.set_pinned_staging(pinned_staging_threshold: 0)

        # Cached GPU.sync/0, GPU.free_pooled_memory/0, and from_binary MUST succeed under invalid
        # init-only env vars.
        assert :ok == GPU.sync()
        assert :ok == GPU.free_pooled_memory()
        t_env = Nx.from_binary(<<1, 0, 0, 0>>, {:u, 32}, backend: @gpu_backend)
        assert Nx.to_flat_list(Nx.backend_copy(t_env, Nx.BinaryBackend)) == [1]
        :ok = Nx.backend_deallocate(t_env)

        # Conflicting DFM_GPU_MEMORY_MODE env var must still be enforced on cached setters.
        System.put_env("DFM_GPU_MEMORY_MODE", conflicting_env_mode)
        assert {:error, _} = GPU.set_memory_limit(base_info.memory_limit)
      after
        for {k, v} <- saved_setter_env do
          if is_nil(v), do: System.delete_env(k), else: System.put_env(k, v)
        end

        _ = GPU.set_memory_limit(base_info.memory_limit)
        _ = GPU.set_cache_limit(base_info.cache_limit)
      end
    end

    @tag :gpu
    test "warm GPU JIT cache hits still validate :gpu_memory_* options and reject conflicting mode" do
      {:ok, info} = GPU.memory_info()
      conflicting_mode = if info.host_wrap, do: :discrete, else: :unified

      fun = fn x -> Nx.add(x, 1.0) end
      x = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32) |> Nx.backend_transfer(@gpu_backend)

      # Warm ETS cache with valid opts
      j_warm = DarkFlameMaster.jit(fun, device: :gpu)
      warm_out = j_warm.(x) |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_flat_list()
      assert warm_out == [2.0, 3.0, 4.0, 5.0]

      # Invalid :gpu_memory_limit, :gpu_cache_limit, :gpu_memory_mode must raise ArgumentError
      # even when the GPU JIT plan is already warm in ETS.
      assert_raise ArgumentError, ~r/gpu_memory_limit/, fn ->
        DarkFlameMaster.jit(fun, device: :gpu, gpu_memory_limit: -1).(x)
      end

      assert_raise ArgumentError, ~r/gpu_cache_limit/, fn ->
        DarkFlameMaster.jit(fun, device: :gpu, gpu_cache_limit: -1).(x)
      end

      assert_raise ArgumentError, ~r/gpu_memory_mode/, fn ->
        DarkFlameMaster.jit(fun, device: :gpu, gpu_memory_mode: :invalid_mode).(x)
      end

      assert_raise ArgumentError, ~r/gpu_memory_limit/, fn ->
        DarkFlameMaster.jit(
          fun,
          device: :gpu,
          gpu_memory_mode: conflicting_mode,
          gpu_memory_limit: -1
        ).(x)
      end

      assert_raise ArgumentError, ~r/gpu_memory_limit/, fn ->
        DarkFlameMaster.jit_apply(fun, [x], device: :gpu, gpu_memory_limit: -1)
      end

      # Conflicting :gpu_memory_mode must NOT silently hit the warm :auto cache entry.
      assert_raise RuntimeError, ~r/already initialized in (unified|discrete) memory mode/, fn ->
        DarkFlameMaster.jit(fun, device: :gpu, gpu_memory_mode: conflicting_mode).(x)
      end

      if metal4_enabled?() do
        j_m4 = DarkFlameMaster.jit(fun, device: :gpu, metal4_native: true)
        m4_out = j_m4.(x) |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_flat_list()
        assert m4_out == [2.0, 3.0, 4.0, 5.0]

        assert_raise RuntimeError,
                     ~r/already initialized in (unified|discrete) memory mode/,
                     fn ->
                       DarkFlameMaster.jit(
                         fun,
                         device: :gpu,
                         metal4_native: true,
                         gpu_memory_mode: conflicting_mode
                       ).(x)
                     end
      end
    end

    defmodule SegmentedMemOverrideFixtures do
      import Nx.Defn

      def rc_double_tensor(t, _opts) do
        t
        |> Nx.backend_copy(Nx.BinaryBackend)
        |> Nx.multiply(2.0)
      end

      def rc_bare_scalar(t, _opts) do
        t
        |> Nx.backend_copy(Nx.BinaryBackend)
        |> Nx.sum()
        |> Nx.to_number()
      end

      def seg_fun(x) do
        y = Nx.add(x, 1.0)
        y = Nx.io_call(y, :seg_mem_override_tap, &Function.identity/1)
        rc_out = Nx.runtime_call(Nx.template({4}, :f32), y, &__MODULE__.rc_double_tensor/2)
        Nx.add(rc_out, 0.5)
      end

      defn seg_defn(x) do
        y = Nx.add(x, 1.0)
        y = Nx.io_call(y, :seg_mem_override_defn_tap, &Function.identity/1)
        rc_out = Nx.runtime_call(Nx.template({4}, :f32), y, &__MODULE__.rc_double_tensor/2)
        Nx.add(rc_out, 0.5)
      end

      def seg_bare_scalar_fun(x) do
        y = Nx.add(x, 1.0)
        s = Nx.runtime_call(Nx.template({}, :f32), y, &__MODULE__.rc_bare_scalar/2)
        Nx.add(s, 2.0)
      end
    end

    @tag :gpu
    test "segmented GPU plans preserve explicit :gpu_memory_* overrides across warm jit/defn cache hits without leaking caller limits" do
      {:ok, info} = GPU.memory_info()
      valid_mode = if info.host_wrap, do: :unified, else: :discrete

      env_keys = ["DFM_GPU_MEMORY_LIMIT", "DFM_GPU_CACHE_LIMIT", "DFM_GPU_MEMORY_MODE"]
      saved_env = Map.new(env_keys, &{&1, System.get_env(&1)})

      x_host = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32, backend: Nx.BinaryBackend)
      expected = [4.5, 6.5, 8.5, 10.5]

      ets_keys_for_tag = fn tag ->
        :ets.tab2list(:dark_flame_master_kernel_cache)
        |> Enum.filter(fn {k, _v} -> is_tuple(k) and elem(k, 0) == tag end)
        |> Enum.map(&elem(&1, 0))
        |> Enum.sort()
      end

      try do
        :ok = DarkFlameMaster.clear_cache()

        # 1) Warm ETS cache for BOTH jit and Nx.Defn with the same :gpu_memory_mode
        #    and capture-free functions so ETS actually caches the segmented GPU plans.
        warm_opts = [device: :gpu, gpu_memory_mode: valid_mode]

        j_warm = DarkFlameMaster.jit(&SegmentedMemOverrideFixtures.seg_fun/1, warm_opts)

        assert j_warm.(x_host) |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_flat_list() ==
                 expected

        jit_keys_before = ets_keys_for_tag.(:dfm_jit)
        assert length(jit_keys_before) == 1

        defn_warm =
          Nx.Defn.jit_apply(
            &SegmentedMemOverrideFixtures.seg_defn/1,
            [x_host],
            [compiler: DarkFlameMaster] ++ warm_opts
          )

        assert defn_warm |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_flat_list() == expected
        defn_keys_before = ets_keys_for_tag.(:dfm_defn_plan)
        assert length(defn_keys_before) == 1

        # Create Caller B's jit closure BEFORE setting invalid env (no explicit limits).
        j_caller_b = DarkFlameMaster.jit(&SegmentedMemOverrideFixtures.seg_fun/1, warm_opts)

        # Invalidate all three GPU memory env vars.
        System.put_env("DFM_GPU_MEMORY_LIMIT", "not-a-number")
        System.put_env("DFM_GPU_CACHE_LIMIT", "still-invalid")
        System.put_env("DFM_GPU_MEMORY_MODE", "bogus-mode")

        explicit_opts = [
          device: :gpu,
          gpu_memory_mode: valid_mode,
          gpu_memory_limit: info.memory_limit,
          gpu_cache_limit: info.cache_limit
        ]

        # 2) Direct compile with explicit overrides succeeds under invalid env vars.
        compiled =
          DarkFlameMaster.compile(
            &SegmentedMemOverrideFixtures.seg_fun/1,
            [Nx.to_template(x_host)],
            explicit_opts
          )

        assert compiled.(x_host) |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_flat_list() ==
                 expected

        # 3) Warm jit cache hit rebinds per-call explicit overrides without creating a new ETS entry.
        got_jit =
          DarkFlameMaster.jit(&SegmentedMemOverrideFixtures.seg_fun/1, explicit_opts).(x_host)
          |> Nx.backend_copy(Nx.BinaryBackend)
          |> Nx.to_flat_list()

        assert got_jit == expected
        assert ets_keys_for_tag.(:dfm_jit) == jit_keys_before

        # 4) Warm Nx.Defn cache hit ALSO rebinds per-call explicit overrides on the same ETS entry.
        got_defn =
          Nx.Defn.jit_apply(
            &SegmentedMemOverrideFixtures.seg_defn/1,
            [x_host],
            [compiler: DarkFlameMaster] ++ explicit_opts
          )
          |> Nx.backend_copy(Nx.BinaryBackend)
          |> Nx.to_flat_list()

        assert got_defn == expected
        assert ets_keys_for_tag.(:dfm_defn_plan) == defn_keys_before

        # 5) Caller A's non-keyed memory limits MUST NOT leak via ETS to Caller B, and post-init
        #    calls ignore malformed init-only limit env vars while validating explicit opts.
        :ok = DarkFlameMaster.clear_cache()

        assert DarkFlameMaster.jit(&SegmentedMemOverrideFixtures.seg_fun/1, explicit_opts).(
                 x_host
               )
               |> Nx.backend_copy(Nx.BinaryBackend)
               |> Nx.to_flat_list() == expected

        assert length(ets_keys_for_tag.(:dfm_jit)) == 1

        [{_, cached_seg_plan}] =
          :ets.tab2list(:dark_flame_master_kernel_cache)
          |> Enum.filter(fn {k, _v} -> is_tuple(k) and elem(k, 0) == :dfm_jit end)

        refute Keyword.has_key?(cached_seg_plan.gpu_upload_opts, :gpu_memory_limit)
        refute Keyword.has_key?(cached_seg_plan.gpu_upload_opts, :gpu_cache_limit)

        System.delete_env("DFM_GPU_MEMORY_MODE")
        System.put_env("DFM_GPU_MEMORY_LIMIT", "not-a-number")
        System.delete_env("DFM_GPU_CACHE_LIMIT")

        # Post-init calls ignore init-only limit env vars while still validating explicit opts.
        assert DarkFlameMaster.jit(&SegmentedMemOverrideFixtures.seg_fun/1, warm_opts).(x_host)
               |> Nx.backend_copy(Nx.BinaryBackend)
               |> Nx.to_flat_list() == expected

        assert j_caller_b.(x_host) |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_flat_list() ==
                 expected

        assert_raise ArgumentError, ~r/gpu_memory_limit/, fn ->
          DarkFlameMaster.jit(
            &SegmentedMemOverrideFixtures.seg_fun/1,
            Keyword.put(warm_opts, :gpu_memory_limit, "not-a-number")
          ).(x_host)
        end

        System.delete_env("DFM_GPU_MEMORY_LIMIT")
        System.put_env("DFM_GPU_CACHE_LIMIT", "still-invalid")

        assert DarkFlameMaster.jit(&SegmentedMemOverrideFixtures.seg_fun/1, warm_opts).(x_host)
               |> Nx.backend_copy(Nx.BinaryBackend)
               |> Nx.to_flat_list() == expected

        assert_raise ArgumentError, ~r/gpu_cache_limit/, fn ->
          DarkFlameMaster.jit(
            &SegmentedMemOverrideFixtures.seg_fun/1,
            Keyword.put(warm_opts, :gpu_cache_limit, "still-invalid")
          ).(x_host)
        end

        # Restore all three invalid env vars for subsequent override checks.
        System.put_env("DFM_GPU_MEMORY_LIMIT", "not-a-number")
        System.put_env("DFM_GPU_CACHE_LIMIT", "still-invalid")
        System.put_env("DFM_GPU_MEMORY_MODE", "bogus-mode")

        # 6) Bare numeric runtime_call output under GPU default backend converts on BinaryBackend
        #    first and uploads via explicit gpu_upload_opts (never touching default GPU backend).
        c_bare =
          DarkFlameMaster.compile(
            &SegmentedMemOverrideFixtures.seg_bare_scalar_fun/1,
            [Nx.to_template(x_host)],
            explicit_opts
          )

        got_bare =
          Nx.with_default_backend(@gpu_backend, fn ->
            c_bare.(x_host)
          end)

        assert Nx.to_number(Nx.backend_copy(got_bare, Nx.BinaryBackend)) == 16.0

        # 7) Safetensors.configure_gpu_memory_limits!/1 validates both limits up front before
        #    mutating either limit (two-sided atomicity with guaranteed-distinct candidate limits).
        {:ok, before_cfg} = GPU.memory_info(explicit_opts)
        orig_mem_lim = before_cfg.memory_limit
        orig_cache_lim = before_cfg.cache_limit

        alt_mem_lim =
          if orig_mem_lim == 512 * 1024 * 1024, do: 768 * 1024 * 1024, else: 512 * 1024 * 1024

        alt_cache_lim =
          if orig_cache_lim == 32 * 1024 * 1024, do: 64 * 1024 * 1024, else: 32 * 1024 * 1024

        try do
          assert_raise ArgumentError, ~r/invalid :gpu_cache_limit/, fn ->
            Safetensors.configure_gpu_memory_limits!(
              device_id: 0,
              gpu_memory_mode: valid_mode,
              gpu_memory_limit: alt_mem_lim,
              gpu_cache_limit: "0"
            )
          end

          {:ok, after_bad_cache} = GPU.memory_info(explicit_opts)
          assert after_bad_cache.memory_limit == orig_mem_lim
          assert after_bad_cache.cache_limit == orig_cache_lim

          assert_raise ArgumentError, ~r/invalid :gpu_memory_limit/, fn ->
            Safetensors.configure_gpu_memory_limits!(
              device_id: 0,
              gpu_memory_mode: valid_mode,
              gpu_memory_limit: "0",
              gpu_cache_limit: alt_cache_lim
            )
          end

          {:ok, after_bad_mem} = GPU.memory_info(explicit_opts)
          assert after_bad_mem.memory_limit == orig_mem_lim
          assert after_bad_mem.cache_limit == orig_cache_lim
        after
          _ =
            Safetensors.configure_gpu_memory_limits!(
              device_id: 0,
              gpu_memory_mode: valid_mode,
              gpu_memory_limit: info.memory_limit,
              gpu_cache_limit: info.cache_limit,
              free_pooled_memory: true
            )
        end
      after
        for {k, v} <- saved_env do
          if is_nil(v), do: System.delete_env(k), else: System.put_env(k, v)
        end
      end
    end
  end
end
