defmodule DarkFlameMaster.TieredTableTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.{Backend, GPU, Quantization, TieredTable}
  alias DarkFlameMaster.TieredTable.ExpertSelection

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
        "dfm_tiered_table_test_#{System.unique_integer([:positive, :monotonic])}"
      )

    File.mkdir_p!(dir)
    dir
  end

  defp build_quant_table_data(rows, dim, bits, group_size, mode, type, seed) do
    key = Nx.Random.key(seed)
    {raw_f32, _} = Nx.Random.normal(key, 0.0, 1.5, shape: {rows, dim}, type: :f32)
    raw = Nx.as_type(raw_f32, type)
    Quantization.quantize(raw, bits: bits, group_size: group_size, mode: mode)
  end

  defp write_tables_to_file!(path, qws, leading_pad) do
    pad = :binary.copy(<<0>>, leading_pad)

    {specs_rev, chunks_rev, _off} =
      Enum.reduce(qws, {[], [pad], leading_pad}, fn qw, {s_acc, c_acc, off} ->
        w_bin = Nx.to_binary(qw.packed)
        s_bin = Nx.to_binary(qw.scales)
        b_bin = if qw.biases != nil, do: Nx.to_binary(qw.biases), else: nil

        w_off = off
        s_off = w_off + byte_size(w_bin)
        b_off = if b_bin != nil, do: s_off + byte_size(s_bin), else: nil

        next_off =
          if b_bin != nil, do: b_off + byte_size(b_bin), else: s_off + byte_size(s_bin)

        {rows, dim} = qw.shape

        spec = %{
          path: path,
          w_offset: w_off,
          s_offset: s_off,
          b_offset: b_off,
          rows: rows,
          dim: dim,
          bits: qw.bits,
          group_size: qw.group_size,
          mode: qw.mode,
          type: qw.type
        }

        c_next =
          if b_bin != nil do
            [b_bin, s_bin, w_bin | c_acc]
          else
            [s_bin, w_bin | c_acc]
          end

        {[spec | s_acc], c_next, next_off}
      end)

    File.write!(path, chunks_rev |> Enum.reverse() |> IO.iodata_to_binary())
    Enum.reverse(specs_rev)
  end

  defp bf16_to_f32(<<bits::little-unsigned-16>>) do
    <<f::little-float-32>> = <<0::16, bits::little-unsigned-16>>
    f
  end

  defp f32_to_bf16_rne(f) do
    <<u::little-unsigned-32>> = <<f::little-float-32>>

    cond do
      Bitwise.band(u, 0x7F800000) == 0x7F800000 ->
        enc =
          if Bitwise.band(u, 0x007FFFFF) != 0,
            do: Bitwise.bor(Bitwise.bsr(u, 16), 0x0040),
            else: Bitwise.bsr(u, 16)

        <<enc::little-unsigned-16>>

      true ->
        bias = 0x7FFF + Bitwise.band(Bitwise.bsr(u, 16), 1)
        enc = Bitwise.band(Bitwise.bsr(u + bias, 16), 0xFFFF)
        <<enc::little-unsigned-16>>
    end
  end

  # Exact IEEE-754 float32 -> bf16 RNE reference (Nx.BinaryBackend truncates bf16 instead of RNE).
  defp ref_dequant_row_bf16_rne(%DarkFlameMaster.QuantizedWeight{} = qw, row) do
    {_rows, dim} = qw.shape
    gs = qw.group_size
    num_groups = div(dim, gs)
    w_row_bytes = if qw.bits == 4, do: div(dim, 2), else: dim
    sb_row_bytes = num_groups * 2

    w_bin = binary_part(Nx.to_binary(qw.packed), row * w_row_bytes, w_row_bytes)
    s_bin = binary_part(Nx.to_binary(qw.scales), row * sb_row_bytes, sb_row_bytes)

    b_bin =
      if qw.mode == :affine,
        do: binary_part(Nx.to_binary(qw.biases), row * sb_row_bytes, sb_row_bytes),
        else: nil

    for g <- 0..(num_groups - 1), into: <<>> do
      sc = bf16_to_f32(binary_part(s_bin, g * 2, 2))
      bi = if b_bin != nil, do: bf16_to_f32(binary_part(b_bin, g * 2, 2)), else: 0.0

      if qw.bits == 4 do
        wpg = div(gs, 8)

        for wi <- 0..(wpg - 1), into: <<>> do
          <<word::little-unsigned-32>> = binary_part(w_bin, (g * wpg + wi) * 4, 4)

          for ni <- 0..7, into: <<>> do
            q = Bitwise.band(Bitwise.bsr(word, ni * 4), 0xF)
            val = if qw.mode == :affine, do: q * sc + bi, else: (q - 8) * sc
            f32_to_bf16_rne(val)
          end
        end
      else
        wpg = div(gs, 4)

        for wi <- 0..(wpg - 1), into: <<>> do
          <<word::little-unsigned-32>> = binary_part(w_bin, (g * wpg + wi) * 4, 4)

          for qi <- 0..3, into: <<>> do
            q = Bitwise.band(Bitwise.bsr(word, qi * 8), 0xFF)
            val = if qw.mode == :affine, do: q * sc + bi, else: (q - 128) * sc
            f32_to_bf16_rne(val)
          end
        end
      end
    end
  end

  describe "TieredTable lifecycle, validation, and host LRU bounds" do
    test "validates inputs, rejects symlinks and OOB extents, and closes idempotently" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      file_path = Path.join(dir, "weights.bin")
      qw = build_quant_table_data(16, 64, 4, 64, :affine, :bf16, 11)
      [spec] = write_tables_to_file!(file_path, [qw], 512)

      assert_raise ArgumentError, ~r/non-empty list/, fn ->
        apply(TieredTable, :open, [[]])
      end

      assert_raise ArgumentError, ~r/:cache_mib/, fn ->
        TieredTable.open([spec], cache_mib: -1)
      end

      assert_raise ArgumentError, ~r/:io_threads/, fn ->
        TieredTable.open([spec], io_threads: -1)
      end

      assert_raise ArgumentError, ~r/:io_threads/, fn ->
        TieredTable.open([spec], io_threads: :auto)
      end

      assert_raise ArgumentError, ~r/:eviction_policy/, fn ->
        TieredTable.open([spec], eviction_policy: :fifo)
      end

      assert_raise ArgumentError, ~r/:bits/, fn ->
        TieredTable.open([%{spec | bits: 3}])
      end

      assert_raise ArgumentError, ~r/:group_size/, fn ->
        TieredTable.open([%{spec | group_size: 48}])
      end

      assert_raise ArgumentError, ~r/:dim/, fn ->
        TieredTable.open([%{spec | dim: 96}])
      end

      assert_raise ArgumentError, ~r/:mode/, fn ->
        TieredTable.open([%{spec | mode: :invalid}])
      end

      assert_raise ArgumentError, ~r/:b_offset must be nil/, fn ->
        TieredTable.open([%{spec | mode: :symmetric, b_offset: 0}])
      end

      # Mismatched output dtypes across tables
      spec_f16 = %{spec | type: :f16}

      assert_raise ArgumentError, ~r/does not match prior table type/, fn ->
        TieredTable.open([spec, spec_f16])
      end

      # Symlink rejection
      sym_path = Path.join(dir, "weights_link.bin")
      :ok = File.ln_s(file_path, sym_path)
      assert {:error, :symlink_not_allowed} == TieredTable.open([%{spec | path: sym_path}])

      # OOB file range rejection
      assert {:error, :invalid_range} ==
               TieredTable.open([%{spec | w_offset: File.stat!(file_path).size}])

      # Missing file returns errno tuple
      assert {:error, {:errno, _}} =
               TieredTable.open([%{spec | path: Path.join(dir, "missing.bin")}])

      # Normal open, io_threads capping, stats, gather, idempotent close, post-close error
      {:ok, tbl_capped} = TieredTable.open([spec], cache_mib: 1, nocache: true, io_threads: 64)
      assert tbl_capped.io_threads == 16
      assert :ok == TieredTable.close(tbl_capped)

      {:ok, tbl} = TieredTable.open([spec], cache_mib: 1, nocache: true)
      assert tbl.io_threads == 0
      st0 = TieredTable.stats(tbl)
      assert st0.open_fds == 1
      assert st0.cache_bytes == 0
      assert st0.capacity_bytes == 1024 * 1024
      assert st0.hits == 0 and st0.misses == 0
      assert is_boolean(st0.io_uring_enabled)
      assert is_integer(st0.io_uring_reads) and st0.io_uring_reads == 0

      idx = Nx.tensor([[[0], [3]]], type: :s64, backend: Nx.BinaryBackend)
      {:ok, out} = TieredTable.gather_rows(tbl, idx)
      assert out.shape == {1, 2, 64}
      assert out.type == {:bf, 16}

      assert :ok == TieredTable.close(tbl)
      assert :ok == TieredTable.close(tbl)
      assert {:error, :closed} == TieredTable.gather_rows(tbl, idx)

      st_closed = TieredTable.stats(tbl)
      assert st_closed.open_fds == 0
      assert st_closed.cache_bytes == 0
    end

    test "deduplicates fds across tables and supports per-component multi-shard paths" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      qw0 = build_quant_table_data(32, 64, 4, 64, :affine, :bf16, 21)
      qw1 = build_quant_table_data(24, 128, 4, 64, :affine, :bf16, 22)

      w_shard = Path.join(dir, "shard_w.bin")
      s_shard = Path.join(dir, "shard_s.bin")
      b_shard = Path.join(dir, "shard_b.bin")

      w0 = Nx.to_binary(qw0.packed)
      w1 = Nx.to_binary(qw1.packed)
      s0 = Nx.to_binary(qw0.scales)
      s1 = Nx.to_binary(qw1.scales)
      b0 = Nx.to_binary(qw0.biases)
      b1 = Nx.to_binary(qw1.biases)

      File.write!(w_shard, w0 <> w1)
      File.write!(s_shard, s0 <> s1)
      File.write!(b_shard, b0 <> b1)

      specs = [
        %{
          w_path: w_shard,
          w_offset: 0,
          s_path: s_shard,
          s_offset: 0,
          b_path: b_shard,
          b_offset: 0,
          rows: 32,
          dim: 64,
          bits: 4,
          group_size: 64,
          mode: :affine,
          type: :bf16
        },
        %{
          w_path: w_shard,
          w_offset: byte_size(w0),
          s_path: s_shard,
          s_offset: byte_size(s0),
          b_path: b_shard,
          b_offset: byte_size(b0),
          rows: 24,
          dim: 128,
          bits: 4,
          group_size: 64,
          mode: :affine,
          type: :bf16
        }
      ]

      tbl = TieredTable.open!(specs, cache_mib: 2)
      on_exit(fn -> TieredTable.close(tbl) end)

      assert TieredTable.stats(tbl).open_fds == 3

      idx = Nx.tensor([[[5, 11], [31, 0]]], type: :s32, backend: Nx.BinaryBackend)
      out = TieredTable.gather_rows!(tbl, idx)
      assert out.shape == {1, 2, 192}

      exp_t0 = ref_dequant_row_bf16_rne(qw0, 5) <> ref_dequant_row_bf16_rne(qw1, 11)
      exp_t1 = ref_dequant_row_bf16_rne(qw0, 31) <> ref_dequant_row_bf16_rne(qw1, 0)

      assert Nx.to_binary(out) == exp_t0 <> exp_t1
    end

    test "enforces bounded host LRU capacity under heavy eviction and supports cache_mib: 0" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      # 32,768 rows * 64 B/row = 2 MiB weights (> 1 MiB LRU cap of 64 pages)
      rows = 32_768
      dim = 128
      file_path = Path.join(dir, "big_table.bin")

      w_bin =
        for r <- 0..(rows - 1), into: <<>> do
          pat = rem(r, 16) * 0x11111111
          :binary.copy(<<pat::little-unsigned-32>>, 16)
        end

      s_bin = :binary.copy(Nx.to_binary(Nx.tensor([0.5, 0.25], type: :bf16)), rows)
      b_bin = :binary.copy(Nx.to_binary(Nx.tensor([-1.0, 0.5], type: :bf16)), rows)

      pad = 777
      w_off = pad
      s_off = w_off + byte_size(w_bin)
      b_off = s_off + byte_size(s_bin)
      File.write!(file_path, :binary.copy(<<0>>, pad) <> w_bin <> s_bin <> b_bin)

      spec = %{
        path: file_path,
        w_offset: w_off,
        s_offset: s_off,
        b_offset: b_off,
        rows: rows,
        dim: dim,
        bits: 4,
        group_size: 64,
        mode: :affine,
        type: :bf16
      }

      tbl_lru = TieredTable.open!([spec], cache_mib: 1, nocache: true)
      tbl_nocache = TieredTable.open!([spec], cache_mib: 0, nocache: true)

      on_exit(fn ->
        TieredTable.close(tbl_lru)
        TieredTable.close(tbl_nocache)
      end)

      # Touch 128 distinct 16 KiB pages (every 256th row spans a distinct 16 KiB weight page)
      sweep_rows = for p <- 0..127, do: [p * 256 + rem(p * 7, 255)]
      idx_sweep = Nx.tensor([sweep_rows], type: :s64, backend: Nx.BinaryBackend)

      out_lru_1 = TieredTable.gather_rows!(tbl_lru, idx_sweep)
      out_uncached = TieredTable.gather_rows!(tbl_nocache, idx_sweep)
      assert Nx.to_binary(out_lru_1) == Nx.to_binary(out_uncached)

      st_lru = TieredTable.stats(tbl_lru)
      assert st_lru.capacity_bytes == 1024 * 1024
      assert st_lru.cache_bytes == 1024 * 1024
      assert st_lru.misses > 64

      st_nc = TieredTable.stats(tbl_nocache)
      assert st_nc.capacity_bytes == 0
      assert st_nc.cache_bytes == 0
      assert st_nc.hits == 0
      assert st_nc.misses > 0

      # Re-read the hottest 16 rows (all resident in LRU): zero new misses or disk reads
      hot_rows = Enum.take(sweep_rows, -16)
      idx_hot = Nx.tensor([hot_rows], type: :s64, backend: Nx.BinaryBackend)
      disk_before = st_lru.disk_read_bytes
      misses_before = st_lru.misses
      hits_before = st_lru.hits

      out_hot = TieredTable.gather_rows!(tbl_lru, idx_hot)
      st_after_hot = TieredTable.stats(tbl_lru)

      assert st_after_hot.misses == misses_before
      assert st_after_hot.disk_read_bytes == disk_before
      assert st_after_hot.hits > hits_before

      # Re-read evicted cold rows (first 8 pages): still exact bitwise match
      cold_rows = Enum.take(sweep_rows, 8)
      idx_cold = Nx.tensor([cold_rows], type: :s64, backend: Nx.BinaryBackend)
      out_cold_lru = TieredTable.gather_rows!(tbl_lru, idx_cold)
      out_cold_nc = TieredTable.gather_rows!(tbl_nocache, idx_cold)
      assert Nx.to_binary(out_cold_lru) == Nx.to_binary(out_cold_nc)
      assert out_hot.shape == {1, 16, dim}
    end

    test "handles OOB indices (zero_oob true vs false), empty tables, binary inputs, and large dim > stack scratch" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      # dim=2048 forces the heap scratch path (> 1024 B stack_w)
      qw = build_quant_table_data(8, 2048, 8, 64, :affine, :bf16, 99)
      file_path = Path.join(dir, "large_dim.bin")
      [spec] = write_tables_to_file!(file_path, [qw], 123)

      # Also include a 0-row empty table spec
      empty_spec = %{spec | rows: 0}
      tbl = TieredTable.open!([spec, empty_spec], cache_mib: 1)
      on_exit(fn -> TieredTable.close(tbl) end)

      ref_row0 = ref_dequant_row_bf16_rne(qw, 0)
      ref_row3 = ref_dequant_row_bf16_rne(qw, 3)
      ref_row7 = ref_dequant_row_bf16_rne(qw, 7)

      # OOB zeroing (default zero_oob: true)
      idx = Nx.tensor([[[-5, 0], [3, 0], [8, 0]]], type: :s64, backend: Nx.BinaryBackend)
      out_zero = TieredTable.gather_rows!(tbl, idx, zero_oob: true)
      assert out_zero.shape == {1, 3, 4096}
      zeros_2048 = :binary.copy(<<0, 0>>, 2048)

      assert Nx.to_binary(out_zero[0][0][0..2047]) == zeros_2048
      assert Nx.to_binary(out_zero[0][0][2048..4095]) == zeros_2048
      assert Nx.to_binary(out_zero[0][1][0..2047]) == ref_row3
      assert Nx.to_binary(out_zero[0][1][2048..4095]) == zeros_2048
      assert Nx.to_binary(out_zero[0][2][0..2047]) == zeros_2048
      assert Nx.to_binary(out_zero[0][2][2048..4095]) == zeros_2048

      # OOB clamping (zero_oob: false)
      out_clamp = TieredTable.gather_rows!(tbl, idx, zero_oob: false)
      assert Nx.to_binary(out_clamp[0][0][0..2047]) == ref_row0
      assert Nx.to_binary(out_clamp[0][1][0..2047]) == ref_row3
      assert Nx.to_binary(out_clamp[0][2][0..2047]) == ref_row7

      # Raw binary input (u32) -> binary and tensor outputs, plus empty T=0
      raw_u32 = <<3::little-unsigned-32, 0::little-unsigned-32>>
      out_bin = TieredTable.gather_rows!(tbl, raw_u32, index_type: :u32)
      assert byte_size(out_bin) == 4096 * 2
      assert binary_part(out_bin, 0, 4096) == ref_row3

      out_t =
        TieredTable.gather_rows!(tbl, raw_u32,
          index_type: :u32,
          format: :tensor,
          shape: {1, 1, 2}
        )

      assert out_t.shape == {1, 1, 4096}
      assert Nx.to_binary(out_t) == out_bin

      assert <<>> == TieredTable.gather_rows!(tbl, <<>>, index_type: :s64)
    end

    test "parallel cold-miss pread pool matches serial output bit-for-bit across cached eviction and uncached modes" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      # 8 tables spanning > 4 MiB total at odd offset +777 B to force page straddling and > 64-page evictions
      rows = 8_192
      dim = 128
      file_path = Path.join(dir, "parallel_tables.bin")

      {specs_rev, chunks_rev, _off} =
        Enum.reduce(0..7, {[], [:binary.copy(<<0>>, 777)], 777}, fn h, {s_acc, c_acc, off} ->
          mode = if rem(h, 2) == 0, do: :affine, else: :symmetric
          bits = if rem(h, 3) == 0, do: 8, else: 4

          w_bin =
            if bits == 4 do
              for r <- 0..(rows - 1), into: <<>> do
                pat = rem(r + h * 3, 16) * 0x11111111
                :binary.copy(<<pat::little-unsigned-32>>, 16)
              end
            else
              for r <- 0..(rows - 1), into: <<>> do
                qv = 120 + rem(r + h * 5, 17)
                :binary.copy(<<qv::8>>, 128)
              end
            end

          s_bin =
            :binary.copy(
              Nx.to_binary(Nx.tensor([0.5 + h * 0.0625, 0.25], type: :bf16)),
              rows
            )

          b_bin =
            if mode == :affine do
              :binary.copy(
                Nx.to_binary(Nx.tensor([-1.0 + h * 0.125, 0.5], type: :bf16)),
                rows
              )
            else
              nil
            end

          w_off = off
          s_off = w_off + byte_size(w_bin)
          b_off = if b_bin != nil, do: s_off + byte_size(s_bin), else: nil

          next_off =
            if b_bin != nil,
              do: b_off + byte_size(b_bin) + 19,
              else: s_off + byte_size(s_bin) + 19

          spec = %{
            path: file_path,
            w_offset: w_off,
            s_offset: s_off,
            b_offset: b_off,
            rows: rows,
            dim: dim,
            bits: bits,
            group_size: 64,
            mode: mode,
            type: :bf16
          }

          c_next =
            if b_bin != nil do
              [:binary.copy(<<0>>, 19), b_bin, s_bin, w_bin | c_acc]
            else
              [:binary.copy(<<0>>, 19), s_bin, w_bin | c_acc]
            end

          {[spec | s_acc], c_next, next_off}
        end)

      File.write!(file_path, chunks_rev |> Enum.reverse() |> IO.iodata_to_binary())
      specs = Enum.reverse(specs_rev)

      t_lru_s1 = TieredTable.open!(specs, cache_mib: 1, nocache: true, io_threads: 1)
      t_lru_p8 = TieredTable.open!(specs, cache_mib: 1, nocache: true, io_threads: 8)
      t_nc_s1 = TieredTable.open!(specs, cache_mib: 0, nocache: true, io_threads: 1)
      t_nc_p8 = TieredTable.open!(specs, cache_mib: 0, nocache: true, io_threads: 8)

      on_exit(fn ->
        TieredTable.close(t_lru_s1)
        TieredTable.close(t_lru_p8)
        TieredTable.close(t_nc_s1)
        TieredTable.close(t_nc_p8)
      end)

      assert t_lru_s1.io_threads == 1
      assert t_lru_p8.io_threads == 8

      # Small call (< 4 unique misses when only table 0 is in-bounds and others are OOB zeroed)
      small_idx = Nx.tensor([[[17, -1, -1, -1, -1, -1, -1, -1]]], type: :s32)

      assert TieredTable.gather_rows!(t_lru_p8, small_idx, format: :binary) ==
               TieredTable.gather_rows!(t_lru_s1, small_idx, format: :binary)

      assert TieredTable.gather_rows!(t_nc_p8, small_idx, format: :binary) ==
               TieredTable.gather_rows!(t_nc_s1, small_idx, format: :binary)

      # Large multi-token sweep spanning > 200 distinct pages with OOB entries
      sweep_rows =
        for t <- 0..95 do
          for h <- 0..7 do
            cond do
              t == 11 and h == 2 -> -7
              t == 37 and h == 5 -> rows + 9
              true -> rem(t * 257 + h * 131, rows)
            end
          end
        end

      idx_s64 = Nx.tensor([sweep_rows], type: :s64, backend: Nx.BinaryBackend)

      for zero_oob? <- [true, false] do
        ref_bin =
          TieredTable.gather_rows!(t_lru_s1, idx_s64, zero_oob: zero_oob?, format: :binary)

        par_lru =
          TieredTable.gather_rows!(t_lru_p8, idx_s64, zero_oob: zero_oob?, format: :binary)

        ser_nc = TieredTable.gather_rows!(t_nc_s1, idx_s64, zero_oob: zero_oob?, format: :binary)
        par_nc = TieredTable.gather_rows!(t_nc_p8, idx_s64, zero_oob: zero_oob?, format: :binary)

        assert par_lru == ref_bin
        assert ser_nc == ref_bin
        assert par_nc == ref_bin
      end

      st_par_lru = TieredTable.stats(t_lru_p8)
      assert st_par_lru.capacity_bytes == 1024 * 1024
      assert st_par_lru.cache_bytes <= 1024 * 1024
      assert st_par_lru.misses > 64

      st_par_nc = TieredTable.stats(t_nc_p8)
      assert st_par_nc.capacity_bytes == 0
      assert st_par_nc.cache_bytes == 0
      assert st_par_nc.hits == 0
      assert st_par_nc.misses > 0

      # Warm re-read of the tail token must hit 100% in LRU with zero new disk reads
      hot_idx = Nx.tensor([[List.last(sweep_rows)]], type: :s32, backend: Nx.BinaryBackend)
      m_before = st_par_lru.misses
      d_before = st_par_lru.disk_read_bytes
      h_before = st_par_lru.hits

      hot_par = TieredTable.gather_rows!(t_lru_p8, hot_idx, format: :binary)
      hot_ref = TieredTable.gather_rows!(t_nc_s1, hot_idx, format: :binary)
      assert hot_par == hot_ref

      st_after = TieredTable.stats(t_lru_p8)
      assert st_after.misses == m_before
      assert st_after.disk_read_bytes == d_before
      assert st_after.hits > h_before
    end

    test "2-segment SLRU protects hot working set from one-shot cold scans across serial and parallel I/O" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      # 32,768 rows * 64 B/row = 2 MiB weights (> 1 MiB cache cap of 64 pages: 48 Protected + 16 Probationary)
      rows = 32_768
      dim = 128
      file_path = Path.join(dir, "slru_scan.bin")

      w_bin =
        for r <- 0..(rows - 1), into: <<>> do
          pat = rem(r, 16) * 0x11111111
          :binary.copy(<<pat::little-unsigned-32>>, 16)
        end

      s_bin = :binary.copy(Nx.to_binary(Nx.tensor([0.5, 0.25], type: :bf16)), rows)
      b_bin = :binary.copy(Nx.to_binary(Nx.tensor([-1.0, 0.5], type: :bf16)), rows)

      w_off = 0
      s_off = byte_size(w_bin)
      b_off = s_off + byte_size(s_bin)
      File.write!(file_path, w_bin <> s_bin <> b_bin)

      spec = %{
        path: file_path,
        w_offset: w_off,
        s_offset: s_off,
        b_offset: b_off,
        rows: rows,
        dim: dim,
        bits: 4,
        group_size: 64,
        mode: :affine,
        type: :bf16
      }

      # 16 hot pages (256 rows/page) -> 16 weight pages + 2 s/b pages = 18 pages (< 48 Protected cap)
      hot_rows = for p <- 0..15, do: [p * 256]
      # 96 one-shot cold scan pages (> 64 total cache capacity -> completely evicts plain LRU)
      scan_rows = for p <- 32..127, do: [p * 256]

      idx_hot = Nx.tensor([hot_rows], type: :s64, backend: Nx.BinaryBackend)
      idx_scan = Nx.tensor([scan_rows], type: :s64, backend: Nx.BinaryBackend)

      for io_threads <- [1, 8] do
        t_lru =
          TieredTable.open!([spec],
            cache_mib: 1,
            nocache: true,
            io_threads: io_threads,
            eviction_policy: :lru
          )

        t_slru =
          TieredTable.open!([spec],
            cache_mib: 1,
            nocache: true,
            io_threads: io_threads,
            eviction_policy: :slru
          )

        on_exit(fn ->
          TieredTable.close(t_lru)
          TieredTable.close(t_slru)
        end)

        assert t_lru.eviction_policy == :lru
        assert t_slru.eviction_policy == :slru

        # Access 1: loads the 16 distinct weight pages into Probationary (shared s/b pages hit 16x and promote)
        ref_hot = TieredTable.gather_rows!(t_lru, idx_hot, format: :binary)
        assert TieredTable.gather_rows!(t_slru, idx_hot, format: :binary) == ref_hot
        st_slru_1 = TieredTable.stats(t_slru)
        assert st_slru_1.probationary_bytes == 16 * 16_384

        # Access 2: promotes hot set into Protected segment in SLRU
        assert TieredTable.gather_rows!(t_lru, idx_hot, format: :binary) == ref_hot
        assert TieredTable.gather_rows!(t_slru, idx_hot, format: :binary) == ref_hot
        st_slru_2 = TieredTable.stats(t_slru)
        assert st_slru_2.protected_bytes == st_slru_2.cache_bytes
        assert st_slru_2.probationary_bytes == 0

        # One-shot cold scan (> 1.5x total cache capacity)
        scan_lru = TieredTable.gather_rows!(t_lru, idx_scan, format: :binary)
        scan_slru = TieredTable.gather_rows!(t_slru, idx_scan, format: :binary)
        assert scan_slru == scan_lru

        st_lru_pre = TieredTable.stats(t_lru)
        st_slru_pre = TieredTable.stats(t_slru)
        assert st_slru_pre.cache_bytes == 1024 * 1024
        assert st_slru_pre.protected_bytes <= 48 * 16_384
        assert st_slru_pre.protected_bytes >= st_slru_2.protected_bytes

        # Re-read hot set: SLRU hits 100% with ZERO misses; plain LRU misses all 16 hot weight pages
        assert TieredTable.gather_rows!(t_lru, idx_hot, format: :binary) == ref_hot
        assert TieredTable.gather_rows!(t_slru, idx_hot, format: :binary) == ref_hot

        st_lru_post = TieredTable.stats(t_lru)
        st_slru_post = TieredTable.stats(t_slru)

        assert st_slru_post.misses == st_slru_pre.misses
        assert st_slru_post.disk_read_bytes == st_slru_pre.disk_read_bytes
        assert st_lru_post.misses >= st_lru_pre.misses + 16
      end
    end

    test "non-blocking prefetch_rows and prefetch_pages warm cache asynchronously without SLRU pollution" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      rows = 16_384
      dim = 128
      file_path = Path.join(dir, "prefetch_table.bin")

      w_bin =
        for r <- 0..(rows - 1), into: <<>> do
          pat = rem(r * 3 + 1, 16) * 0x11111111
          :binary.copy(<<pat::little-unsigned-32>>, 16)
        end

      s_bin = :binary.copy(Nx.to_binary(Nx.tensor([0.5, 0.25], type: :bf16)), rows)
      b_bin = :binary.copy(Nx.to_binary(Nx.tensor([-0.5, 0.25], type: :bf16)), rows)

      File.write!(file_path, w_bin <> s_bin <> b_bin)

      spec = %{
        path: file_path,
        w_offset: 0,
        s_offset: byte_size(w_bin),
        b_offset: byte_size(w_bin) + byte_size(s_bin),
        rows: rows,
        dim: dim,
        bits: 4,
        group_size: 64,
        mode: :affine,
        type: :bf16
      }

      t_ref = TieredTable.open!([spec], cache_mib: 0, nocache: true, io_threads: 1)

      t_slru =
        TieredTable.open!([spec],
          cache_mib: 2,
          nocache: true,
          io_threads: 4,
          eviction_policy: :slru
        )

      t_nc = TieredTable.open!([spec], cache_mib: 0, nocache: true, io_threads: 4)

      on_exit(fn ->
        TieredTable.close(t_ref)
        TieredTable.close(t_slru)
        TieredTable.close(t_nc)
      end)

      # Uncached handle returns {:ok, 0} without error
      pf_rows = for p <- 0..15, do: [p * 256]
      idx_pf = Nx.tensor([pf_rows], type: :s64, backend: Nx.BinaryBackend)
      assert {:ok, 0} == TieredTable.prefetch_rows(t_nc, idx_pf)
      assert {:ok, 0} == TieredTable.prefetch_pages(t_nc, [0, {0, 1}, {0, 2, 2}])

      # Invalid page spec raises ArgumentError
      assert_raise ArgumentError, ~r/invalid page spec/, fn ->
        TieredTable.prefetch_pages(t_slru, [{1, 0}])
      end

      # Prefetch 16 distinct row pages asynchronously
      {:ok, enq} = TieredTable.prefetch_rows(t_slru, idx_pf)
      assert enq >= 16

      # Wait briefly for background I/O pool to complete all enqueued pages
      wait_until_prefetched = fn tbl, target ->
        Enum.reduce_while(1..200, nil, fn _, _ ->
          if TieredTable.stats(tbl).prefetches >= target do
            {:halt, :ok}
          else
            Process.sleep(1)
            {:cont, :timeout}
          end
        end)
      end

      assert :ok == wait_until_prefetched.(t_slru, enq)

      st_after_pf = TieredTable.stats(t_slru)
      assert st_after_pf.misses == 0
      assert st_after_pf.protected_bytes == 0
      assert st_after_pf.probationary_bytes == enq * 16_384

      # 1st demand gather_rows hits 100% with 0 misses; the 16 unique weight pages stay in Probationary
      # (shared scale/bias pages are read 16x across the batch and legitimately promote to Protected)
      ref_bin = TieredTable.gather_rows!(t_ref, idx_pf, format: :binary)
      got_1 = TieredTable.gather_rows!(t_slru, idx_pf, format: :binary)
      assert got_1 == ref_bin

      st_after_read1 = TieredTable.stats(t_slru)
      assert st_after_read1.misses == 0
      assert st_after_read1.disk_read_bytes == st_after_pf.disk_read_bytes
      assert st_after_read1.hits >= 16
      assert st_after_read1.probationary_bytes == 16 * 16_384

      # 2nd demand gather_rows promotes to Protected
      got_2 = TieredTable.gather_rows!(t_slru, idx_pf, format: :binary)
      assert got_2 == ref_bin
      st_after_read2 = TieredTable.stats(t_slru)
      assert st_after_read2.protected_bytes == enq * 16_384
      assert st_after_read2.probationary_bytes == 0

      # prefetch_pages warms additional pages (including range tuple & OOB skip)
      {:ok, enq_pages} = TieredTable.prefetch_pages(t_slru, [{0, 20, 4}, {0, 999_999}])
      assert enq_pages == 4
      assert :ok == wait_until_prefetched.(t_slru, enq + 4)

      idx_p20 = Nx.tensor([[20 * 256], [21 * 256], [22 * 256], [23 * 256]], type: :u32)
      idx_p20_bin = Nx.to_binary(idx_p20)
      misses_pre = TieredTable.stats(t_slru).misses

      assert TieredTable.gather_rows!(t_slru, idx_p20_bin, index_type: :u32) ==
               TieredTable.gather_rows!(t_ref, idx_p20_bin, index_type: :u32)

      # Only the 1 scale/bias page if uncached; all 4 weight pages were prefetched
      assert TieredTable.stats(t_slru).misses <= misses_pre + 2

      # Concurrent prefetch + gather + close stress test
      idx_burst = Nx.tensor([for(p <- 24..63, do: [p * 256])], type: :s32)
      {:ok, _} = TieredTable.prefetch_rows(t_slru, idx_burst)
      assert :ok == TieredTable.close(t_slru)
      assert {:error, :closed} == TieredTable.prefetch_rows(t_slru, idx_pf)
      assert {:error, :closed} == TieredTable.prefetch_pages(t_slru, [0])

      st_closed = TieredTable.stats(t_slru)
      assert st_closed.open_fds == 0
      assert st_closed.cache_bytes == 0
      assert st_closed.protected_bytes == 0
      assert st_closed.probationary_bytes == 0
    end

    test "coalesced multi-page pread handles contiguous runs, gaps, cross-fd boundaries, fragmented slots, and partial EOF tails" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      # Three separate shard files with partial EOF tails (not multiples of 16 KiB):
      # 1,500 rows * 1024 B/row = 1,536,000 B = 93 * 16_384 + 12_288 B (partial tail page 93).
      rows = 1_500
      dim = 2048
      w_path = Path.join(dir, "coal_w.bin")
      s_path = Path.join(dir, "coal_s.bin")
      b_path = Path.join(dir, "coal_b.bin")

      w_bin =
        for r <- 0..(rows - 1), into: <<>> do
          pat = rem(r * 7 + 3, 16) * 0x11111111
          :binary.copy(<<pat::little-unsigned-32>>, 256)
        end

      # 32 groups/row * 2 B = 64 B/row -> 96,000 B = 5 * 16_384 + 14_080 B (partial tail page 5).
      s_row =
        for g <- 0..31, into: <<>> do
          Nx.to_binary(Nx.tensor(0.25 + rem(g, 4) * 0.125, type: :bf16))
        end

      b_row =
        for g <- 0..31, into: <<>> do
          Nx.to_binary(Nx.tensor(-0.5 + rem(g, 3) * 0.25, type: :bf16))
        end

      File.write!(w_path, w_bin)
      File.write!(s_path, :binary.copy(s_row, rows))
      File.write!(b_path, :binary.copy(b_row, rows))

      spec = %{
        w_path: w_path,
        w_offset: 0,
        s_path: s_path,
        s_offset: 0,
        b_path: b_path,
        b_offset: 0,
        rows: rows,
        dim: dim,
        bits: 4,
        group_size: 64,
        mode: :affine,
        type: :bf16
      }

      # 1) Reference serial uncached vs coalesced cached/uncached across io_threads 1 and 8:
      #    Includes: > 16-page contiguous run (pages 0..23), 1-page gaps (25..27, 29..31),
      #    out-of-order demand order, cross-fd boundaries (w/s/b fds all starting at page 0),
      #    and partial EOF tail pages (pages 90..93 -> row 1499).
      target_pages =
        Enum.reverse(0..23) ++ [25, 26, 27, 29, 30, 31, 90, 91, 92, 93]

      idx_rows =
        Enum.map(target_pages, fn p ->
          [min(p * 16 + 15, rows - 1)]
        end)

      idx = Nx.tensor([idx_rows], type: :s64, backend: Nx.BinaryBackend)

      t_c1 = TieredTable.open!([spec], cache_mib: 4, nocache: true, io_threads: 1)
      t_c8 = TieredTable.open!([spec], cache_mib: 4, nocache: true, io_threads: 8)
      t_u1 = TieredTable.open!([spec], cache_mib: 0, nocache: true, io_threads: 1)
      t_u8 = TieredTable.open!([spec], cache_mib: 0, nocache: true, io_threads: 8)

      # Small 1 MiB cache (64 pages) to force post-eviction fragmented slots -> bounce scatter path
      t_frag =
        TieredTable.open!([spec],
          cache_mib: 1,
          nocache: true,
          io_threads: 8,
          eviction_policy: :lru
        )

      on_exit(fn ->
        for t <- [t_c1, t_c8, t_u1, t_u8, t_frag], do: TieredTable.close(t)
      end)

      # Pre-fragment t_frag with strided accesses across the file before reading target_pages
      frag_idx =
        Nx.tensor([for(p <- 0..89, rem(p, 2) == 1, do: [p * 16])],
          type: :s64,
          backend: Nx.BinaryBackend
        )

      _ = TieredTable.gather_rows!(t_frag, frag_idx, format: :binary)

      out_c1 = TieredTable.gather_rows!(t_c1, idx, format: :binary)
      out_c8 = TieredTable.gather_rows!(t_c8, idx, format: :binary)
      out_u1 = TieredTable.gather_rows!(t_u1, idx, format: :binary)
      out_u8 = TieredTable.gather_rows!(t_u8, idx, format: :binary)
      out_frag = TieredTable.gather_rows!(t_frag, idx, format: :binary)

      assert out_c8 == out_c1
      assert out_u1 == out_c1
      assert out_u8 == out_c1
      assert out_frag == out_c1

      # Exact disk_read_bytes must match across cached/uncached/serial/parallel (no over-read of gap pages)
      st_c1 = TieredTable.stats(t_c1)
      st_c8 = TieredTable.stats(t_c8)
      st_u1 = TieredTable.stats(t_u1)
      st_u8 = TieredTable.stats(t_u8)
      assert st_c1.misses == st_c8.misses
      assert st_c1.disk_read_bytes == st_c8.disk_read_bytes
      assert st_u1.disk_read_bytes == st_u8.disk_read_bytes
      assert st_c1.disk_read_bytes == st_u1.disk_read_bytes

      # 2) Coalesced background prefetch_pages across contiguous run + gaps + partial EOF tail page
      t_pf =
        TieredTable.open!([spec],
          cache_mib: 4,
          nocache: true,
          io_threads: 8,
          eviction_policy: :slru
        )

      on_exit(fn -> TieredTable.close(t_pf) end)

      {:ok, enq} = TieredTable.prefetch_pages(t_pf, [{0, 0, 24}, {0, 25, 3}, {0, 90, 4}])
      assert enq == 31

      wait_pf = fn tbl, target ->
        Enum.reduce_while(1..200, :timeout, fn _, _ ->
          if TieredTable.stats(tbl).prefetches >= target do
            {:halt, :ok}
          else
            Process.sleep(1)
            {:cont, :timeout}
          end
        end)
      end

      assert :ok == wait_pf.(t_pf, 31)

      pf_rows =
        for p <- Enum.to_list(0..23) ++ [25, 26, 27, 90, 91, 92, 93],
            do: [min(p * 16 + 15, rows - 1)]

      pf_idx = Nx.tensor([pf_rows], type: :s64, backend: Nx.BinaryBackend)

      assert TieredTable.gather_rows!(t_pf, pf_idx, format: :binary) ==
               TieredTable.gather_rows!(t_u1, pf_idx, format: :binary)

      # 3) Truncation mid-coalesced-run must return {:error, :unexpected_eof} cleanly
      trunc_path = Path.join(dir, "coal_trunc.bin")
      File.write!(trunc_path, :binary.copy(<<0x33>>, 64 * 16_384))

      trunc_spec = %{
        spec
        | w_path: trunc_path,
          w_offset: 0,
          s_path: trunc_path,
          s_offset: 0,
          b_path: trunc_path,
          b_offset: 0,
          rows: 1000
      }

      t_trunc = TieredTable.open!([trunc_spec], cache_mib: 2, nocache: true, io_threads: 4)
      on_exit(fn -> TieredTable.close(t_trunc) end)
      # Truncate after open so coalesced read of pages 0..15 hits short EOF mid-run
      File.write!(trunc_path, :binary.copy(<<0x33>>, 3 * 16_384))

      trunc_idx =
        Nx.tensor([for(p <- 0..15, do: [p * 16])], type: :s64, backend: Nx.BinaryBackend)

      assert {:error, :unexpected_eof} == TieredTable.gather_rows(t_trunc, trunc_idx)
    end
  end

  describe "Bit-identical GPU Metal 4 quantization parity" do
    @tag :gpu
    test "matches Metal 4 dfm_m4_quant_gather_w4_{bf16,f16} bit-for-bit across modes, group sizes, and OOB" do
      if metal4_enabled?() do
        dir = make_tmp_dir!()
        on_exit(fn -> File.rm_rf!(dir) end)

        for dtype <- [:bf16, :f16],
            mode <- [:affine, :symmetric],
            gs <- [32, 64, 128] do
          dim = max(128, gs * 2)
          rows_list = [41, 53, 37, 61]

          qws =
            rows_list
            |> Enum.with_index()
            |> Enum.map(fn {r, h} ->
              build_quant_table_data(
                r,
                dim,
                4,
                gs,
                mode,
                dtype,
                1000 + h * 17 + gs + if(dtype == :f16, do: 500, else: 0)
              )
            end)

          # Write to disk at an unaligned offset spanning page boundaries
          path = Path.join(dir, "w4_#{dtype}_#{mode}_g#{gs}.bin")
          specs = write_tables_to_file!(path, qws, 16_300)
          tbl = TieredTable.open!(specs, cache_mib: 2, nocache: true)

          # Pack paired arenas on GPU and run Metal 4 quant_gather_w4
          arenas =
            qws
            |> Enum.chunk_every(2)
            |> Enum.map(fn pair ->
              Quantization.pack_table_arena(pair) |> Nx.backend_transfer(@gpu_backend)
            end)

          idx_host =
            Nx.tensor(
              [
                [[0, 52, 36, 0], [40, 17, 12, 60], [-1, 53, 5, 100]],
                [[19, 0, 0, 31], [7, 29, 18, 44], [41, -4, 37, 15]]
              ],
              type: :s32,
              backend: Nx.BinaryBackend
            )

          idx_gpu = Nx.backend_transfer(idx_host, @gpu_backend)

          for zero_oob? <- [true, false] do
            gpu_fn =
              DarkFlameMaster.compile(
                fn a0, a1, ids ->
                  Quantization.gather_paired_tables([a0, a1], rows_list, ids,
                    dim: dim,
                    type: dtype,
                    group_size: gs,
                    mode: mode,
                    zero_oob: zero_oob?
                  )
                  |> Nx.reshape({2, 3, 4 * dim})
                end,
                [
                  Nx.to_template(Enum.at(arenas, 0)),
                  Nx.to_template(Enum.at(arenas, 1)),
                  Nx.to_template(idx_gpu)
                ],
                device: :gpu,
                metal4_native: true
              )

            gpu_out = gpu_fn.(Enum.at(arenas, 0), Enum.at(arenas, 1), idx_gpu)
            :ok = GPU.sync()
            gpu_bin = gpu_out |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()

            tt_out =
              TieredTable.gather_rows!(tbl, idx_host,
                zero_oob: zero_oob?,
                backend: @gpu_backend
              )

            :ok = GPU.sync()
            tt_bin = tt_out |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()

            assert tt_bin == gpu_bin,
                   "bitwise mismatch for W4 #{dtype} #{mode} g=#{gs} zero_oob=#{zero_oob?}"
          end

          TieredTable.close(tbl)
        end
      end
    end

    @tag :gpu
    test "matches Metal 4 W8 dequantize bit-for-bit across affine/symmetric, bf16/f16, and IEEE-754 RNE edge values" do
      if metal4_enabled?() do
        dir = make_tmp_dir!()
        on_exit(fn -> File.rm_rf!(dir) end)

        for dtype <- [:bf16, :f16],
            mode <- [:affine, :symmetric],
            gs <- [32, 64, 128] do
          dim = max(128, gs * 2)

          %DarkFlameMaster.QuantizedWeight{} =
            qw = build_quant_table_data(19, dim, 8, gs, mode, dtype, 4200 + gs)

          path = Path.join(dir, "w8_#{dtype}_#{mode}_g#{gs}.bin")
          [spec] = write_tables_to_file!(path, [qw], 509)

          tbl = TieredTable.open!([spec], cache_mib: 1, nocache: true)

          qw_gpu = %DarkFlameMaster.QuantizedWeight{
            qw
            | packed: Nx.backend_transfer(qw.packed, @gpu_backend),
              scales: Nx.backend_transfer(qw.scales, @gpu_backend),
              biases: if(qw.biases, do: Nx.backend_transfer(qw.biases, @gpu_backend), else: nil)
          }

          deq_fn =
            DarkFlameMaster.compile(
              fn q -> Quantization.dequantize(q) end,
              [Nx.to_template(qw_gpu)],
              device: :gpu,
              metal4_native: true
            )

          gpu_deq = deq_fn.(qw_gpu)
          :ok = GPU.sync()
          gpu_deq_host = Nx.backend_copy(gpu_deq, Nx.BinaryBackend)

          idx =
            Nx.tensor([Enum.map(0..18, &[&1])], type: :s64, backend: Nx.BinaryBackend)

          tt_out = TieredTable.gather_rows!(tbl, idx)
          assert tt_out.shape == {1, 19, dim}

          assert Nx.to_binary(tt_out) == Nx.to_binary(gpu_deq_host),
                 "bitwise mismatch for W8 #{dtype} #{mode} g=#{gs}"

          TieredTable.close(tbl)
        end

        # Explicit IEEE-754 RNE edge-case matrix (ties to even/odd, subnormals, -0.0, extremes) vs Metal 4 GPU
        for dtype <- [:bf16, :f16] do
          # Pack all 16 nibble values 0..15 repeated across 64 elements (8 u32 words)
          w_row =
            :binary.copy(<<0x76543210::little-unsigned-32, 0xFEDCBA98::little-unsigned-32>>, 4)

          edge_pairs =
            case dtype do
              :bf16 ->
                [
                  # Exact RNE ties with odd/even upper mantissas, subnormals, -0.0, large values
                  {0x3F80, 0x3F81},
                  {0x3F81, 0x3B80},
                  {0x0001, 0x0001},
                  {0x8000, 0x8000},
                  {0x3780, 0x3F80},
                  {0x7E00, 0xFE00}
                ]

              :f16 ->
                [
                  {0x3C00, 0x3C01},
                  {0x3C01, 0x1000},
                  {0x0001, 0x0001},
                  {0x8000, 0x8000},
                  {0x0400, 0x0001},
                  {0x7800, 0xF800}
                ]
            end

          n_rows = length(edge_pairs)
          w_bin = :binary.copy(w_row, n_rows)

          s_bin =
            for {s, _b} <- edge_pairs, into: <<>>, do: <<s::little-unsigned-16>>

          b_bin =
            for {_s, b} <- edge_pairs, into: <<>>, do: <<b::little-unsigned-16>>

          edge_path = Path.join(dir, "edge_#{dtype}.bin")
          File.write!(edge_path, w_bin <> s_bin <> b_bin)

          spec = %{
            path: edge_path,
            w_offset: 0,
            s_offset: byte_size(w_bin),
            b_offset: byte_size(w_bin) + byte_size(s_bin),
            rows: n_rows,
            dim: 64,
            bits: 4,
            group_size: 64,
            mode: :affine,
            type: dtype
          }

          tbl = TieredTable.open!([spec], cache_mib: 1, nocache: true)

          qw_gpu =
            Quantization.new(
              Nx.from_binary(w_bin, {:u, 32}, backend: @gpu_backend) |> Nx.reshape({n_rows, 8}),
              Nx.from_binary(s_bin, dtype, backend: @gpu_backend) |> Nx.reshape({n_rows, 1}),
              Nx.from_binary(b_bin, dtype, backend: @gpu_backend) |> Nx.reshape({n_rows, 1}),
              bits: 4,
              group_size: 64,
              mode: :affine
            )

          idx_host =
            Nx.tensor([Enum.map(0..(n_rows - 1), &[&1])], type: :s64, backend: Nx.BinaryBackend)

          idx_gpu = Nx.backend_transfer(idx_host, @gpu_backend)

          gpu_fn =
            DarkFlameMaster.compile(
              fn q, ids -> Quantization.gather_rows(q, ids) |> Nx.reshape({1, n_rows, 64}) end,
              [Nx.to_template(qw_gpu), Nx.to_template(idx_gpu)],
              device: :gpu,
              metal4_native: true
            )

          gpu_out = gpu_fn.(qw_gpu, idx_gpu)
          :ok = GPU.sync()
          gpu_bin = gpu_out |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()
          tt_bin = TieredTable.gather_rows!(tbl, idx_host, format: :binary)

          # Apple10 flushes FP32 subnormals (including bf16 0x0001 = 2^-133) to 0.0 in shader FMA,
          # whereas Apple11 and IEEE-754 CPU preserve them. Verify exact bit parity on all normal
          # rows and accept either exact subnormal preservation or FTZ zeros on the bf16 subnormal row.
          row_bytes = 64 * 2

          for r <- 0..(n_rows - 1) do
            tt_row = binary_part(tt_bin, r * row_bytes, row_bytes)
            gpu_row = binary_part(gpu_bin, r * row_bytes, row_bytes)

            if dtype == :bf16 and elem(Enum.at(edge_pairs, r), 0) == 0x0001 do
              assert gpu_row == tt_row or gpu_row == :binary.copy(<<0>>, row_bytes),
                     "bf16 subnormal row #{r} neither matched IEEE-754 nor FTZ zero"
            else
              assert tt_row == gpu_row,
                     "IEEE-754 RNE edge-case bitwise mismatch for #{dtype} row #{r}"
            end
          end

          TieredTable.close(tbl)
        end
      end
    end
  end

  describe "MoE cold-expert tiering (open_experts, gather_experts, prefetch_experts)" do
    defp build_moe_qw(experts, out_features, in_features, bits, group_size, mode, type, seed) do
      key = Nx.Random.key(seed)

      {raw_f32, _} =
        Nx.Random.normal(key, 0.0, 0.75, shape: {experts, out_features, in_features}, type: :f32)

      raw = Nx.as_type(raw_f32, type)
      Quantization.quantize(raw, bits: bits, group_size: group_size, mode: mode)
    end

    defp write_experts_to_file!(path, qws, leading_pad, trailing_pad \\ 137) do
      pad = :binary.copy(<<0>>, leading_pad)

      {specs_rev, chunks_rev, _off} =
        Enum.reduce(qws, {[], [pad], leading_pad}, fn qw, {s_acc, c_acc, off} ->
          w_bin = Nx.to_binary(qw.packed)
          s_bin = Nx.to_binary(qw.scales)
          b_bin = if qw.biases != nil, do: Nx.to_binary(qw.biases), else: nil

          w_off = off
          s_off = w_off + byte_size(w_bin)
          b_off = if b_bin != nil, do: s_off + byte_size(s_bin), else: nil

          next_off =
            if b_bin != nil, do: b_off + byte_size(b_bin), else: s_off + byte_size(s_bin)

          {experts, out_features, in_features} = qw.shape

          spec = %{
            path: path,
            w_offset: w_off,
            s_offset: s_off,
            b_offset: b_off,
            experts: experts,
            out_features: out_features,
            in_features: in_features,
            bits: qw.bits,
            group_size: qw.group_size,
            mode: qw.mode,
            type: qw.type
          }

          c_next =
            if b_bin != nil do
              [b_bin, s_bin, w_bin | c_acc]
            else
              [s_bin, w_bin | c_acc]
            end

          {[spec | s_acc], c_next, next_off}
        end)

      chunks = Enum.reverse([:binary.copy(<<0>>, trailing_pad) | chunks_rev])
      File.write!(path, IO.iodata_to_binary(chunks))
      Enum.reverse(specs_rev)
    end

    test "matches in-memory Quantization.gather_matmul bit-for-bit across modes, bit-widths, dtypes, M=1, M=16 deduplication, and OOB" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      # Matrix covering affine & symmetric, 4-bit & 8-bit, bf16 / f16 / f32, group sizes 32 / 64 / 128
      configs = [
        {4, 64, :affine, :bf16, 101},
        {4, 32, :symmetric, :f16, 102},
        {4, 128, :affine, :f32, 103},
        {8, 64, :affine, :bf16, 104},
        {8, 32, :symmetric, :f32, 105},
        {8, 128, :symmetric, :f16, 106}
      ]

      experts = 16
      out_features = 24
      in_features = 128

      for {bits, gs, mode, dtype, seed} <- configs do
        qw_full = build_moe_qw(experts, out_features, in_features, bits, gs, mode, dtype, seed)
        path = Path.join(dir, "moe_#{bits}b_g#{gs}_#{mode}_#{dtype}.bin")
        [spec] = write_experts_to_file!(path, [qw_full], 512)

        t_cached = TieredTable.open_experts!(spec, cache_mib: 2, nocache: true)
        t_uncached = TieredTable.open_experts!(spec, cache_mib: 0, nocache: true)

        # Single-token M=1, top_k=4 with an OOB sentinel (-1)
        x_m1 =
          Nx.Random.key(seed + 10)
          |> Nx.Random.normal(0.0, 1.0, shape: {1, in_features}, type: :f32)
          |> elem(0)
          |> Nx.as_type(dtype)

        idx_m1 = Nx.tensor([[11, 2, -1, 11]], type: :s32, backend: Nx.BinaryBackend)

        ref_m1 = Quantization.gather_matmul(x_m1, qw_full, idx_m1)
        {qw_m1, local_m1} = TieredTable.gather_experts!(t_cached, idx_m1)
        # Deduplication collapses [11, 2, -1, 11] -> 2 unique experts [2, 11]
        assert qw_m1.shape == {2, out_features, in_features}
        assert Nx.to_flat_list(local_m1) == [1, 0, -1, 1]

        got_m1 = Quantization.gather_matmul(x_m1, qw_m1, local_m1)
        assert Nx.to_binary(got_m1) == Nx.to_binary(ref_m1)

        # Batched M=16, top_k=8 with heavy expert duplication and OOB (-1 and >= E) sentinels
        x_m16 =
          Nx.Random.key(seed + 20)
          |> Nx.Random.normal(0.0, 1.0, shape: {16, in_features}, type: :f32)
          |> elem(0)
          |> Nx.as_type(dtype)

        rows_m16 =
          for tok <- 0..15 do
            for k <- 0..7 do
              cond do
                tok == 3 and k == 2 -> -1
                tok == 9 and k == 5 -> experts + 4
                # Concentrate onto 9 unique active experts across 128 routed slots
                true -> rem(tok * 3 + k * 2, 9)
              end
            end
          end

        idx_m16 = Nx.tensor(rows_m16, type: :s32, backend: Nx.BinaryBackend)
        ref_m16 = Quantization.gather_matmul(x_m16, qw_full, idx_m16)

        {qw_c, local_c} = TieredTable.gather_experts!(t_cached, idx_m16)
        {qw_u, local_u} = TieredTable.gather_experts!(t_uncached, idx_m16)

        # Only 9 unique experts fetched across all 128 (M=16, top_k=8) slots
        assert qw_c.shape == {9, out_features, in_features}
        assert qw_u.shape == {9, out_features, in_features}
        assert Nx.to_binary(qw_c.packed) == Nx.to_binary(qw_u.packed)
        assert Nx.to_binary(qw_c.scales) == Nx.to_binary(qw_u.scales)
        assert Nx.to_binary(local_c) == Nx.to_binary(local_u)

        got_m16_c = Quantization.gather_matmul(x_m16, qw_c, local_c)
        got_m16_u = Quantization.gather_matmul(x_m16, qw_u, local_u)
        assert Nx.to_binary(got_m16_c) == Nx.to_binary(ref_m16)
        assert Nx.to_binary(got_m16_u) == Nx.to_binary(ref_m16)

        # Non-deduplicated mode & :tensors format parity
        {qw_nd, local_nd} = TieredTable.gather_experts!(t_cached, idx_m1, deduplicate: false)
        assert qw_nd.shape == {4, out_features, in_features}
        got_nd = Quantization.gather_matmul(x_m1, qw_nd, local_nd)
        assert Nx.to_binary(got_nd) == Nx.to_binary(ref_m1)

        {{p_t, s_t, b_t}, _} = TieredTable.gather_experts!(t_cached, idx_m1, format: :tensors)
        assert Nx.to_binary(p_t) == Nx.to_binary(qw_m1.packed)
        assert Nx.to_binary(s_t) == Nx.to_binary(qw_m1.scales)
        assert b_t == nil == (mode == :symmetric)

        # All-OOB batch (0 valid unique experts): zero disk reads, exact zero gather_matmul output
        idx_oob = Nx.tensor([[-1, experts], [experts + 2, -9]], type: :s32)
        st_pre_oob = TieredTable.stats(t_cached)
        {qw_oob, local_oob} = TieredTable.gather_experts!(t_cached, idx_oob)
        assert TieredTable.stats(t_cached).disk_read_bytes == st_pre_oob.disk_read_bytes
        assert qw_oob.shape == {1, out_features, in_features}
        assert Nx.to_flat_list(local_oob) == [-1, -1, -1, -1]
        x_m2 = Nx.slice_along_axis(x_m16, 0, 2, axis: 0)
        got_oob = Quantization.gather_matmul(x_m2, qw_oob, local_oob)
        ref_oob = Quantization.gather_matmul(x_m2, qw_full, idx_oob)
        assert Nx.to_binary(got_oob) == Nx.to_binary(ref_oob)

        TieredTable.close(t_cached)
        TieredTable.close(t_uncached)
        assert {:error, :closed} == TieredTable.gather_experts(t_cached, idx_m1)
        assert {:error, :closed} == TieredTable.gather_experts(t_cached, idx_oob)
        assert {:error, :closed} == TieredTable.prefetch_experts(t_cached, idx_m1)
      end
    end

    test "multi-table MoE layer [gate, up, down] shares one handle and matches full FFN on CPU and Metal 4 GPU" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      experts = 16
      hidden = 128
      inter = 64

      gate_full = build_moe_qw(experts, inter, hidden, 4, 64, :affine, :bf16, 301)
      up_full = build_moe_qw(experts, inter, hidden, 4, 64, :affine, :bf16, 302)
      down_full = build_moe_qw(experts, hidden, inter, 4, 64, :affine, :bf16, 303)

      path = Path.join(dir, "moe_layer.bin")
      specs = write_experts_to_file!(path, [gate_full, up_full, down_full], 777)

      tbl = TieredTable.open_experts!(specs, cache_mib: 4, nocache: true)
      on_exit(fn -> TieredTable.close(tbl) end)
      assert TieredTable.stats(tbl).open_fds == 1

      {x_f32, _} = Nx.Random.normal(Nx.Random.key(304), 0.0, 0.5, shape: {8, hidden}, type: :f32)
      x = Nx.as_type(x_f32, :bf16)

      idx =
        Nx.tensor(
          [
            [0, 5, 11, 15],
            [5, 2, 11, -1],
            [0, 7, 5, 2],
            [15, 0, 7, 11],
            [2, 5, 0, 15],
            [7, 11, 2, 5],
            [15, 7, 0, 2],
            [5, 11, 15, 0]
          ],
          type: :s32,
          backend: Nx.BinaryBackend
        )

      moe_ffn = fn xv, g_qw, u_qw, d_qw, r_idx ->
        g = Quantization.gather_matmul(xv, g_qw, r_idx)
        u = Quantization.gather_matmul(xv, u_qw, r_idx)
        mid = Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u)
        Quantization.gather_matmul(mid, d_qw, r_idx)
      end

      ref_cpu = moe_ffn.(x, gate_full, up_full, down_full, idx)
      {[g_qw, u_qw, d_qw], local_idx} = TieredTable.gather_experts!(tbl, idx)
      assert g_qw.shape == {6, inter, hidden}
      assert u_qw.shape == {6, inter, hidden}
      assert d_qw.shape == {6, hidden, inter}
      got_cpu = moe_ffn.(x, g_qw, u_qw, d_qw, local_idx)
      assert Nx.to_binary(got_cpu) == Nx.to_binary(ref_cpu)

      if metal4_enabled?() do
        x_gpu = Nx.backend_transfer(x, @gpu_backend)
        idx_gpu = Nx.backend_transfer(idx, @gpu_backend)

        to_gpu_qw = fn %DarkFlameMaster.QuantizedWeight{} = qw ->
          %DarkFlameMaster.QuantizedWeight{
            qw
            | packed: Nx.backend_transfer(qw.packed, @gpu_backend),
              scales: Nx.backend_transfer(qw.scales, @gpu_backend),
              biases: Nx.backend_transfer(qw.biases, @gpu_backend)
          }
        end

        g_full_gpu = to_gpu_qw.(gate_full)
        u_full_gpu = to_gpu_qw.(up_full)
        d_full_gpu = to_gpu_qw.(down_full)

        full_fn =
          DarkFlameMaster.compile(
            moe_ffn,
            [
              Nx.to_template(x_gpu),
              Nx.to_template(g_full_gpu),
              Nx.to_template(u_full_gpu),
              Nx.to_template(d_full_gpu),
              Nx.to_template(idx_gpu)
            ],
            device: :gpu,
            metal4_native: true
          )

        ref_gpu = full_fn.(x_gpu, g_full_gpu, u_full_gpu, d_full_gpu, idx_gpu)
        :ok = GPU.sync()
        ref_gpu_bin = ref_gpu |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()

        {[g_t_gpu, u_t_gpu, d_t_gpu], local_gpu} =
          TieredTable.gather_experts!(tbl, idx, backend: @gpu_backend)

        tiered_fn =
          DarkFlameMaster.compile(
            moe_ffn,
            [
              Nx.to_template(x_gpu),
              Nx.to_template(g_t_gpu),
              Nx.to_template(u_t_gpu),
              Nx.to_template(d_t_gpu),
              Nx.to_template(local_gpu)
            ],
            device: :gpu,
            metal4_native: true
          )

        got_gpu = tiered_fn.(x_gpu, g_t_gpu, u_t_gpu, d_t_gpu, local_gpu)
        :ok = GPU.sync()
        got_gpu_bin = got_gpu |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()

        assert got_gpu_bin == ref_gpu_bin
      end
    end

    test "SLRU protects hot Zipf experts from cold uniform scans and prefetch_experts warms cold slabs asynchronously" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      # 32 experts * (128 rows * 1024 B/row = 128 KiB weights = 8 pages + 8 KiB scales + 8 KiB biases = ~9 pages/expert)
      # Total ~4.5 MiB backing file > 2 MiB cache cap (128 pages: 96 Protected + 32 Probationary)
      experts = 32
      out_features = 128
      in_features = 2048
      file_path = Path.join(dir, "moe_slru_prefetch.bin")

      w_expert_bytes = out_features * div(in_features, 2)

      w_bin =
        for e <- 0..(experts - 1), into: <<>> do
          pat = rem(e * 5 + 1, 16) * 0x11111111
          :binary.copy(<<pat::little-unsigned-32>>, div(w_expert_bytes, 4))
        end

      s_bin =
        :binary.copy(
          Nx.to_binary(Nx.tensor(0.5, type: :bf16)),
          experts * out_features * div(in_features, 64)
        )

      b_bin =
        :binary.copy(
          Nx.to_binary(Nx.tensor(-0.25, type: :bf16)),
          experts * out_features * div(in_features, 64)
        )

      File.write!(file_path, w_bin <> s_bin <> b_bin)

      spec = %{
        path: file_path,
        w_offset: 0,
        s_offset: byte_size(w_bin),
        b_offset: byte_size(w_bin) + byte_size(s_bin),
        experts: experts,
        out_features: out_features,
        in_features: in_features,
        bits: 4,
        group_size: 64,
        mode: :affine,
        type: :bf16
      }

      t_lru =
        TieredTable.open_experts!(spec,
          cache_mib: 2,
          nocache: true,
          io_threads: 4,
          eviction_policy: :lru
        )

      t_slru =
        TieredTable.open_experts!(spec,
          cache_mib: 2,
          nocache: true,
          io_threads: 4,
          eviction_policy: :slru
        )

      t_pf =
        TieredTable.open_experts!(spec,
          cache_mib: 4,
          nocache: true,
          io_threads: 4,
          eviction_policy: :slru
        )

      on_exit(fn ->
        TieredTable.close(t_lru)
        TieredTable.close(t_slru)
        TieredTable.close(t_pf)
      end)

      # 1) SLRU hot-expert retention under Zipf hot set (6 experts ~54 pages < 96 Protected)
      #    followed by a uniform cold scan of 20 experts (~180 pages > 128 total cache).
      hot_experts = [0, 1, 2, 3, 4, 5]
      cold_scan = Enum.to_list(10..29)

      # Warm hot experts twice so SLRU promotes them to Protected
      {ref_hot, _} = TieredTable.gather_experts!(t_lru, hot_experts)
      {slru_hot_1, _} = TieredTable.gather_experts!(t_slru, hot_experts)
      assert Nx.to_binary(slru_hot_1.packed) == Nx.to_binary(ref_hot.packed)

      _ = TieredTable.gather_experts!(t_lru, hot_experts)
      _ = TieredTable.gather_experts!(t_slru, hot_experts)
      st_slru_warm = TieredTable.stats(t_slru)
      assert st_slru_warm.protected_bytes > 0

      # Uniform cold scan evicts plain LRU completely while SLRU retains Protected hot experts
      _ = TieredTable.gather_experts!(t_lru, cold_scan)
      _ = TieredTable.gather_experts!(t_slru, cold_scan)

      st_lru_pre = TieredTable.stats(t_lru)
      st_slru_pre = TieredTable.stats(t_slru)

      {lru_hot_after, _} = TieredTable.gather_experts!(t_lru, hot_experts)
      {slru_hot_after, _} = TieredTable.gather_experts!(t_slru, hot_experts)
      assert Nx.to_binary(lru_hot_after.packed) == Nx.to_binary(ref_hot.packed)
      assert Nx.to_binary(slru_hot_after.packed) == Nx.to_binary(ref_hot.packed)

      st_lru_post = TieredTable.stats(t_lru)
      st_slru_post = TieredTable.stats(t_slru)

      # SLRU serves all 6 hot experts with ZERO disk misses; plain LRU re-reads all 6 (~48+ pages)
      assert st_slru_post.misses == st_slru_pre.misses
      assert st_slru_post.disk_read_bytes == st_slru_pre.disk_read_bytes
      assert st_lru_post.misses >= st_lru_pre.misses + 48

      # 2) Non-blocking prefetch_experts warms 8 cold experts asynchronously -> 0 demand misses
      pf_experts = Nx.tensor([[2, 14, 7, 25, 14, 2, -1, 30]], type: :s32)
      {:ok, enq} = TieredTable.prefetch_experts(t_pf, pf_experts)
      assert enq >= 40

      wait_pf = fn tbl, target ->
        Enum.reduce_while(1..400, :timeout, fn _, _ ->
          if TieredTable.stats(tbl).prefetches >= target do
            {:halt, :ok}
          else
            Process.sleep(1)
            {:cont, :timeout}
          end
        end)
      end

      assert :ok == wait_pf.(t_pf, enq)

      st_pf_ready = TieredTable.stats(t_pf)
      assert st_pf_ready.misses == 0
      assert st_pf_ready.probationary_bytes == enq * 16_384

      {qw_pf, local_pf} = TieredTable.gather_experts!(t_pf, pf_experts)
      assert qw_pf.shape == {5, out_features, in_features}
      assert Nx.to_flat_list(local_pf) == [0, 2, 1, 3, 2, 0, -1, 4]

      st_pf_after = TieredTable.stats(t_pf)
      assert st_pf_after.misses == 0
      assert st_pf_after.disk_read_bytes == st_pf_ready.disk_read_bytes
      assert st_pf_after.hits >= 40
    end

    test "supports MLX W3 (3b_g128) and W6 (6b_g64) expert slabs with exact parity and rejects gather_rows" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      configs = [
        {3, 128, :affine, :bf16, 401},
        {3, 64, :symmetric, :f16, 402},
        {6, 64, :affine, :bf16, 403},
        {6, 128, :symmetric, :f32, 404}
      ]

      experts = 12
      out_features = 32
      in_features = 128

      for {bits, gs, mode, dtype, seed} <- configs do
        qw_full = build_moe_qw(experts, out_features, in_features, bits, gs, mode, dtype, seed)
        path = Path.join(dir, "moe_w#{bits}_g#{gs}_#{mode}_#{dtype}.bin")
        [spec] = write_experts_to_file!(path, [qw_full], 333)

        assert_raise ArgumentError, ~r/:bits/, fn ->
          TieredTable.open_experts([%{spec | bits: 5}])
        end

        t_cached = TieredTable.open_experts!(spec, cache_mib: 2, nocache: true)
        t_uncached = TieredTable.open_experts!(spec, cache_mib: 0, nocache: true)

        # CPU row dequantization MUST reject 3/6-bit tables cleanly (no silent W8 fallback).
        if dtype != :f32 do
          assert {:error, :unsupported_dtype} ==
                   TieredTable.gather_rows(t_cached, Nx.tensor([[0]], type: :s64))
        end

        {x_f32, _} =
          Nx.Random.normal(Nx.Random.key(seed + 11), 0.0, 0.5,
            shape: {4, in_features},
            type: :f32
          )

        x = Nx.as_type(x_f32, dtype)
        idx = Nx.tensor([[9, 2, -1, 9], [0, 11, 2, 12], [5, 5, 0, 9], [11, 2, 0, -3]], type: :s32)

        ref = Quantization.gather_matmul(x, qw_full, idx)
        {qw_c, local_c} = TieredTable.gather_experts!(t_cached, idx)
        {qw_u, local_u} = TieredTable.gather_experts!(t_uncached, idx)

        assert qw_c.bits == bits
        assert qw_c.shape == {5, out_features, in_features}
        assert Nx.to_binary(qw_c.packed) == Nx.to_binary(qw_u.packed)
        assert Nx.to_binary(qw_c.scales) == Nx.to_binary(qw_u.scales)
        assert Nx.to_binary(local_c) == Nx.to_binary(local_u)

        assert Nx.to_binary(Quantization.gather_matmul(x, qw_c, local_c)) == Nx.to_binary(ref)
        assert Nx.to_binary(Quantization.gather_matmul(x, qw_u, local_u)) == Nx.to_binary(ref)

        assert {:ok, _enq} = TieredTable.prefetch_experts(t_cached, [1, 3, 4])

        TieredTable.close(t_cached)
        TieredTable.close(t_uncached)
      end
    end

    test "ExpertSelection.prepare/3 performs single-pass dedup, residency split, and local remapping" do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      experts = 16
      qw = build_moe_qw(experts, 128, 128, 4, 64, :affine, :bf16, 511)
      [spec] = write_experts_to_file!(Path.join(dir, "sel_test.bin"), [qw], 0)
      tbl = TieredTable.open_experts!(spec, cache_mib: 4, nocache: true)
      on_exit(fn -> TieredTable.close(tbl) end)

      # 1. All-cold selection with duplicates and OOB sentinels
      idx_cold = Nx.tensor([[10, 3, -1, 10], [3, 16, 7, 10]], type: :s32)
      {:ok, sel_cold} = ExpertSelection.prepare(tbl, idx_cold)
      assert sel_cold.unique_ids == [3, 7, 10]
      assert sel_cold.resident_ids == []
      assert sel_cold.missing_ids == [3, 7, 10]
      assert ExpertSelection.all_missing?(sel_cold)
      refute ExpertSelection.all_resident?(sel_cold)
      refute ExpertSelection.empty?(sel_cold)
      assert sel_cold.eid_bin == sel_cold.missing_eid_bin
      assert sel_cold.resident_eid_bin == <<>>
      assert Nx.to_flat_list(sel_cold.all_local_indices) == [2, 0, -1, 2, 0, -1, 1, 2]
      assert Nx.to_flat_list(sel_cold.missing_local_indices) == [2, 0, -1, 2, 0, -1, 1, 2]
      assert Nx.to_flat_list(sel_cold.resident_local_indices) == [-1, -1, -1, -1, -1, -1, -1, -1]

      # Warm experts 0..3 into SLRU
      _ = TieredTable.gather_experts!(tbl, [0, 1, 2, 3])

      # 2. All-resident selection
      idx_hot = Nx.tensor([[3, 0, 3, -1]], type: :s32)
      {:ok, sel_hot} = ExpertSelection.prepare(tbl, idx_hot)
      assert sel_hot.unique_ids == [0, 3]
      assert sel_hot.resident_ids == [0, 3]
      assert sel_hot.missing_ids == []
      assert ExpertSelection.all_resident?(sel_hot)
      refute ExpertSelection.all_missing?(sel_hot)
      assert sel_hot.eid_bin == sel_hot.resident_eid_bin
      assert sel_hot.missing_eid_bin == <<>>
      assert Nx.to_flat_list(sel_hot.all_local_indices) == [1, 0, 1, -1]
      assert Nx.to_flat_list(sel_hot.resident_local_indices) == [1, 0, 1, -1]
      assert Nx.to_flat_list(sel_hot.missing_local_indices) == [-1, -1, -1, -1]

      # 3. Mixed selection (2 resident + 2 cold + duplicates + OOB)
      idx_mix = Nx.tensor([[12, 1, 12, 3], [14, -2, 1, 99]], type: :s32)
      {:ok, sel_mix} = ExpertSelection.prepare(tbl, idx_mix)
      assert sel_mix.unique_ids == [1, 3, 12, 14]
      assert sel_mix.resident_ids == [1, 3]
      assert sel_mix.missing_ids == [12, 14]
      refute ExpertSelection.all_resident?(sel_mix)
      refute ExpertSelection.all_missing?(sel_mix)
      assert Nx.to_flat_list(sel_mix.all_local_indices) == [2, 0, 2, 1, 3, -1, 0, -1]
      assert Nx.to_flat_list(sel_mix.resident_local_indices) == [-1, 0, -1, 1, -1, -1, 0, -1]
      assert Nx.to_flat_list(sel_mix.missing_local_indices) == [0, -1, 0, -1, 1, -1, -1, -1]

      # 4. Empty list and all-OOB selections
      {:ok, sel_empty} = ExpertSelection.prepare(tbl, [])
      assert ExpertSelection.empty?(sel_empty)
      assert sel_empty.shape == {0}
      assert sel_empty.eid_bin == <<>>

      {:ok, sel_oob} = ExpertSelection.prepare(tbl, [-1, 16, 100])
      assert ExpertSelection.empty?(sel_oob)
      assert ExpertSelection.all_resident?(sel_oob)
      assert Nx.to_flat_list(sel_oob.all_local_indices) == [-1, -1, -1]

      # 5. Closed table returns {:error, :closed}
      :ok = TieredTable.close(tbl)
      assert {:error, :closed} == ExpertSelection.prepare(tbl, [0, 1])
    end
  end
end
