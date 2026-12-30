defmodule DarkFlameMaster.TieredTableOverlapTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.{Backend, GPU, Quantization, QuantizedWeight, TieredTable}
  alias DarkFlameMaster.TieredTable.{ExpertSelection, ExpertSlots}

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
        "dfm_tiered_overlap_test_#{System.unique_integer([:positive, :monotonic])}"
      )

    File.mkdir_p!(dir)
    dir
  end

  defp build_moe_qw(experts, out_f, in_f, seed, opts \\ []) do
    bits = Keyword.get(opts, :bits, 4)
    group_size = Keyword.get(opts, :group_size, 64)
    mode = Keyword.get(opts, :mode, :affine)
    dtype = Keyword.get(opts, :type, :bf16)

    {raw_f32, _} =
      Nx.Random.normal(Nx.Random.key(seed), 0.0, 0.25, shape: {experts, out_f, in_f}, type: :f32)

    Quantization.quantize(Nx.as_type(raw_f32, dtype),
      bits: bits,
      group_size: group_size,
      mode: mode
    )
  end

  defp write_experts_file!(path, qws, leading_pad) do
    {specs_rev, chunks_rev, _off} =
      Enum.reduce(qws, {[], [:binary.copy(<<0>>, leading_pad)], leading_pad}, fn qw,
                                                                                 {s_acc, c_acc,
                                                                                  off} ->
        w_bin = Nx.to_binary(qw.packed)
        s_bin = Nx.to_binary(qw.scales)
        b_bin = Nx.to_binary(qw.biases)
        {experts, out_f, in_f} = qw.shape

        spec = %{
          path: path,
          w_offset: off,
          s_offset: off + byte_size(w_bin),
          b_offset: off + byte_size(w_bin) + byte_size(s_bin),
          experts: experts,
          out_features: out_f,
          in_features: in_f,
          bits: qw.bits,
          group_size: qw.group_size,
          mode: qw.mode,
          type: qw.type
        }

        {[spec | s_acc], [b_bin, s_bin, w_bin | c_acc],
         off + byte_size(w_bin) + byte_size(s_bin) + byte_size(b_bin)}
      end)

    File.write!(path, chunks_rev |> Enum.reverse() |> IO.iodata_to_binary())
    Enum.reverse(specs_rev)
  end

  defp to_gpu_qw(%QuantizedWeight{} = qw) do
    %QuantizedWeight{
      qw
      | packed: Nx.backend_transfer(qw.packed, @gpu_backend),
        scales: Nx.backend_transfer(qw.scales, @gpu_backend),
        biases: Nx.backend_transfer(qw.biases, @gpu_backend)
    }
  end

  test "classify_experts, GPU shared events, split resident/missing overlap, and pre-compute async prefetch match full GPU MoE" do
    if metal4_enabled?() do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      experts = 16
      hidden = 256
      inter = 256

      gate_full = build_moe_qw(experts, inter, hidden, 701)
      up_full = build_moe_qw(experts, inter, hidden, 702)
      down_full = build_moe_qw(experts, hidden, inter, 703)

      specs =
        write_experts_file!(
          Path.join(dir, "moe_overlap.bin"),
          [gate_full, up_full, down_full],
          777
        )

      tbl = TieredTable.open_experts!(specs, cache_mib: 8, nocache: true, io_threads: 4)
      on_exit(fn -> TieredTable.close(tbl) end)

      # Pre-warm experts 0..3 into SLRU; experts 8..15 remain cold on disk.
      _ = TieredTable.gather_experts!(tbl, [0, 1, 2, 3])

      {x_f32, _} = Nx.Random.normal(Nx.Random.key(704), 0.0, 0.5, shape: {1, hidden}, type: :f32)
      x_gpu = Nx.backend_transfer(Nx.as_type(x_f32, :bf16), @gpu_backend)
      w_route = Nx.tensor([[0.15, 0.10, 0.12, 0.13, 0.14, 0.11, 0.12, 0.13]], type: :f32)
      w_route_gpu = Nx.backend_transfer(w_route, @gpu_backend)

      moe_combine_fn = fn xv, g_qw, u_qw, d_qw, r_idx, rw ->
        g = Quantization.gather_matmul(xv, g_qw, r_idx)
        u = Quantization.gather_matmul(xv, u_qw, r_idx)
        mid = Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u)
        y = Quantization.gather_matmul(mid, d_qw, r_idx)
        Nx.sum(Nx.multiply(Nx.as_type(y, :f32), Nx.new_axis(rw, -1)), axes: [1])
      end

      g_fg = to_gpu_qw(gate_full)
      u_fg = to_gpu_qw(up_full)
      d_fg = to_gpu_qw(down_full)

      res_slots = TieredTable.allocate_expert_slots!(tbl, 8)
      miss_slots = TieredTable.allocate_expert_slots!(tbl, 8)

      {:ok, ev} = GPU.create_event()
      assert GPU.event_value(ev) == 0

      idx_tmpl = Nx.template({1, 8}, :s32)

      ref_compiled =
        DarkFlameMaster.compile(
          moe_combine_fn,
          [
            Nx.to_template(x_gpu),
            Nx.to_template(g_fg),
            Nx.to_template(u_fg),
            Nx.to_template(d_fg),
            idx_tmpl,
            Nx.to_template(w_route_gpu)
          ],
          device: :gpu,
          metal4_native: true
        )

      slot_compiled =
        DarkFlameMaster.compile(
          moe_combine_fn,
          [
            Nx.to_template(x_gpu),
            Nx.to_template(Enum.at(res_slots, 0)),
            Nx.to_template(Enum.at(res_slots, 1)),
            Nx.to_template(Enum.at(res_slots, 2)),
            idx_tmpl,
            Nx.to_template(w_route_gpu)
          ],
          device: :gpu,
          metal4_native: true
        )

      # Mix of 0% miss (all hot), 50% miss (4 hot + 4 cold), and 100% miss (all cold).
      cases = [
        {1, [0, 1, 2, 3, 0, 1, 2, 3], 4, 0},
        {2, [0, 1, 2, 3, 8, 9, 10, 11], 4, 4},
        {3, [12, 13, 14, 15, 12, 13, 14, 15], 0, 4}
      ]

      for {sig_val, raw_eids, exp_res, exp_miss} <- cases do
        idx_cpu = Nx.tensor([raw_eids], type: :s32)
        idx_gpu = Nx.backend_transfer(idx_cpu, @gpu_backend)

        ref_out = ref_compiled.(x_gpu, g_fg, u_fg, d_fg, idx_gpu, w_route_gpu)
        :ok = GPU.sync()

        ref_list =
          ref_out |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32) |> Nx.to_flat_list()

        {:ok, split} = TieredTable.classify_experts(tbl, idx_cpu, backend: @gpu_backend)
        assert length(split.resident_ids) == exp_res
        assert length(split.missing_ids) == exp_miss

        got_out =
          cond do
            split.missing_ids == [] ->
              {:ok, local_all} =
                TieredTable.gather_experts_into_gpu(tbl, idx_cpu, res_slots,
                  backend: @gpu_backend
                )

              [rg, ru, rd] = res_slots
              slot_compiled.(x_gpu, rg, ru, rd, local_all, w_route_gpu)

            split.resident_ids == [] ->
              {:ok, ticket, local_miss} =
                TieredTable.gather_experts_async(tbl, idx_cpu, miss_slots, ev, sig_val,
                  backend: @gpu_backend
                )

              :ok = GPU.stream_wait_event(ev, sig_val)
              [mg, mu, md] = miss_slots
              out = slot_compiled.(x_gpu, mg, mu, md, local_miss, w_route_gpu)
              :ok = GPU.sync()
              assert :ok == TieredTable.await_async(ticket)
              assert TieredTable.async_done?(ticket) == true
              assert GPU.event_value(ev) >= sig_val
              out

            true ->
              # Launch cold missing read asynchronously first, then run resident pass on GPU while I/O runs.
              {:ok, ticket, _miss_ids_local} =
                TieredTable.gather_experts_async(tbl, split.missing_ids, miss_slots, ev, sig_val,
                  backend: @gpu_backend
                )

              {:ok, _res_ids_local} =
                TieredTable.gather_experts_into_gpu(tbl, split.resident_ids, res_slots,
                  backend: @gpu_backend
                )

              [rg, ru, rd] = res_slots
              [mg, mu, md] = miss_slots

              out_res =
                slot_compiled.(x_gpu, rg, ru, rd, split.resident_local_indices, w_route_gpu)

              :ok = GPU.stream_wait_event(ev, sig_val)

              out_miss =
                slot_compiled.(x_gpu, mg, mu, md, split.missing_local_indices, w_route_gpu)

              out = Nx.add(out_res, out_miss)
              :ok = GPU.sync()
              assert :ok == TieredTable.await_async(ticket)
              assert TieredTable.async_done?(ticket) == true
              assert GPU.event_value(ev) >= sig_val
              out
          end

        :ok = GPU.sync()

        got_list =
          got_out |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32) |> Nx.to_flat_list()

        max_diff =
          Enum.zip(ref_list, got_list)
          |> Enum.reduce(0.0, fn {a, b}, acc -> max(acc, abs(a - b)) end)

        if exp_miss == 0 or exp_res == 0 do
          assert max_diff == 0.0
        else
          assert max_diff <= 1.0e-5
        end
      end

      # Pre-compute async prefetch overlap: launch cold slab read before a GPU matmul block.
      {:ok, tbl_pre} =
        TieredTable.open_experts(specs, cache_mib: 8, nocache: true, io_threads: 4)

      on_exit(fn -> TieredTable.close(tbl_pre) end)
      pre_slots = TieredTable.allocate_expert_slots!(tbl_pre, 8)
      pre_idx = Nx.tensor([[4, 5, 6, 7, 12, 13, 14, 15]], type: :s32)
      pre_idx_gpu = Nx.backend_transfer(pre_idx, @gpu_backend)

      ref_pre = ref_compiled.(x_gpu, g_fg, u_fg, d_fg, pre_idx_gpu, w_route_gpu)
      :ok = GPU.sync()
      ref_pre_bin = ref_pre |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()

      {a_f32, _} = Nx.Random.normal(Nx.Random.key(709), 0.0, 0.25, shape: {64, 256}, type: :f32)
      a_gpu = Nx.backend_transfer(Nx.as_type(a_f32, :bf16), @gpu_backend)
      b_gpu = Nx.backend_transfer(Nx.as_type(a_f32, :bf16), @gpu_backend)

      {:ok, pre_ticket, pre_local} =
        TieredTable.gather_experts_async(tbl_pre, pre_idx, pre_slots, ev, 10,
          backend: @gpu_backend
        )

      _attn_proxy = Nx.dot(a_gpu, [1], b_gpu, [1])
      :ok = GPU.stream_wait_event(ev, 10)
      [pg, pu, pd] = pre_slots
      got_pre = slot_compiled.(x_gpu, pg, pu, pd, pre_local, w_route_gpu)
      :ok = GPU.sync()
      assert :ok == TieredTable.await_async(pre_ticket)
      assert TieredTable.async_done?(pre_ticket) == true
      assert got_pre |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary() == ref_pre_bin

      # Verify concurrent GPU.deallocate and dropped ticket GC keep backing memory safe until I/O finishes.
      {:ok, tbl_drop} =
        TieredTable.open_experts(specs, cache_mib: 0, nocache: true, io_threads: 4)

      on_exit(fn -> TieredTable.close(tbl_drop) end)
      drop_slots = TieredTable.allocate_expert_slots!(tbl_drop, 4)
      {:ok, ev_drop} = GPU.create_event()

      Task.async(fn ->
        {:ok, _dropped_ticket, _} =
          TieredTable.gather_experts_async(tbl_drop, [0, 1, 2, 3], drop_slots, ev_drop, 5,
            backend: @gpu_backend
          )

        for qw <- drop_slots do
          :ok = GPU.deallocate(qw.packed.data.ref)
          :ok = GPU.deallocate(qw.scales.data.ref)
          if qw.biases != nil, do: :ok = GPU.deallocate(qw.biases.data.ref)
        end
      end)
      |> Task.await(10_000)

      :erlang.garbage_collect()
      :ok = GPU.stream_wait_event(ev_drop, 5)
      :ok = GPU.sync()
      assert GPU.event_value(ev_drop) >= 5

      # Verify host manual signal and closed-table async error handling.
      assert :ok == GPU.signal_event(ev, 99)
      assert GPU.event_value(ev) == 99
      :ok = TieredTable.close(tbl)
      assert {:error, :closed} == TieredTable.classify_experts(tbl, [0, 1])

      assert {:error, :closed} ==
               TieredTable.gather_experts_async(tbl, [0, 1], miss_slots, ev, 100)
    end
  end

  test "W3 (3b_g128) and W6 (6b_g64) async slab gather matches full Metal 4 GPU MoE bit-for-bit" do
    if metal4_enabled?() do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      experts = 12
      hidden = 256
      inter = 256

      for {bits, gs, seed_base} <- [{3, 128, 801}, {6, 64, 811}] do
        gate_full = build_moe_qw(experts, inter, hidden, seed_base, bits: bits, group_size: gs)
        up_full = build_moe_qw(experts, inter, hidden, seed_base + 1, bits: bits, group_size: gs)

        down_full =
          build_moe_qw(experts, hidden, inter, seed_base + 2, bits: bits, group_size: gs)

        specs =
          write_experts_file!(
            Path.join(dir, "moe_w#{bits}_g#{gs}.bin"),
            [gate_full, up_full, down_full],
            512
          )

        tbl = TieredTable.open_experts!(specs, cache_mib: 4, nocache: true, io_threads: 4)
        on_exit(fn -> TieredTable.close(tbl) end)

        {x_f32, _} =
          Nx.Random.normal(Nx.Random.key(seed_base + 3), 0.0, 0.5, shape: {1, hidden}, type: :f32)

        x_gpu = Nx.backend_transfer(Nx.as_type(x_f32, :bf16), @gpu_backend)

        w_route_gpu =
          Nx.backend_transfer(Nx.tensor([[0.25, 0.25, 0.25, 0.25]], type: :f32), @gpu_backend)

        moe_fn = fn xv, g_qw, u_qw, d_qw, r_idx, rw ->
          g = Quantization.gather_matmul(xv, g_qw, r_idx)
          u = Quantization.gather_matmul(xv, u_qw, r_idx)
          mid = Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u)
          y = Quantization.gather_matmul(mid, d_qw, r_idx)
          Nx.sum(Nx.multiply(Nx.as_type(y, :f32), Nx.new_axis(rw, -1)), axes: [1])
        end

        g_fg = to_gpu_qw(gate_full)
        u_fg = to_gpu_qw(up_full)
        d_fg = to_gpu_qw(down_full)

        pool = ExpertSlots.new!(tbl, 4, count: 1)
        [sg, su, sd] = ExpertSlots.slot_weights(pool, 0)
        idx_cpu = Nx.tensor([[11, 2, 7, 2]], type: :s32)
        idx_gpu = Nx.backend_transfer(idx_cpu, @gpu_backend)

        ref_compiled =
          DarkFlameMaster.compile(
            moe_fn,
            [
              Nx.to_template(x_gpu),
              Nx.to_template(g_fg),
              Nx.to_template(u_fg),
              Nx.to_template(d_fg),
              Nx.to_template(idx_gpu),
              Nx.to_template(w_route_gpu)
            ],
            device: :gpu,
            metal4_native: true
          )

        slot_compiled =
          DarkFlameMaster.compile(
            moe_fn,
            [
              Nx.to_template(x_gpu),
              Nx.to_template(sg),
              Nx.to_template(su),
              Nx.to_template(sd),
              Nx.to_template(idx_gpu),
              Nx.to_template(w_route_gpu)
            ],
            device: :gpu,
            metal4_native: true
          )

        ref_out = ref_compiled.(x_gpu, g_fg, u_fg, d_fg, idx_gpu, w_route_gpu)
        :ok = GPU.sync()
        ref_bin = ref_out |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()

        {:ok, sel} = ExpertSelection.prepare(tbl, idx_cpu, backend: @gpu_backend)
        {:ok, pool, 0, local_all} = ExpertSlots.start_gather(pool, tbl, sel, subset: :all)
        {:ok, pool} = ExpertSlots.await_slot_ready(pool, 0)
        got_out = slot_compiled.(x_gpu, sg, su, sd, local_all, w_route_gpu)
        {:ok, _pool} = ExpertSlots.release_slot(pool, 0)
        got_bin = got_out |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()

        assert got_bin == ref_bin
      end
    end
  end

  test "ExpertSlots enforces per-slot event isolation, out-of-order completion, exclusive ownership, and I/O failure boundary" do
    if metal4_enabled?() do
      dir = make_tmp_dir!()
      on_exit(fn -> File.rm_rf!(dir) end)

      experts = 16
      hidden = 256
      inter = 256

      gate_full = build_moe_qw(experts, inter, hidden, 901)
      up_full = build_moe_qw(experts, inter, hidden, 902)
      down_full = build_moe_qw(experts, hidden, inter, 903)

      file_path = Path.join(dir, "moe_slots.bin")
      specs = write_experts_file!(file_path, [gate_full, up_full, down_full], 512)

      tbl = TieredTable.open_experts!(specs, cache_mib: 8, nocache: true, io_threads: 4)
      on_exit(fn -> TieredTable.close(tbl) end)

      # Pre-warm experts 0..3 into SLRU; experts 8..15 stay cold.
      _ = TieredTable.gather_experts!(tbl, [0, 1, 2, 3])

      pool = ExpertSlots.new!(tbl, 4, count: 2)
      assert ExpertSlots.idle_slot_ids(pool) == [0, 1]
      ev0 = ExpertSlots.slot_event(pool, 0)
      ev1 = ExpertSlots.slot_event(pool, 1)
      assert ev0 != ev1
      assert GPU.event_value(ev0) == 0
      assert GPU.event_value(ev1) == 0

      # Exceeding slot capacity is rejected cleanly without mutating slot state.
      assert {:error, {:exceeds_slot_capacity, 5, 4}} ==
               ExpertSlots.start_gather(pool, tbl, [0, 1, 2, 3, 4])

      assert ExpertSlots.slot_state(pool, 0) == :idle

      # Prepare a single selection covering 4 hot + 4 cold experts.
      idx_mix = Nx.tensor([[0, 1, 2, 3, 8, 9, 10, 11]], type: :s32)
      {:ok, sel} = ExpertSelection.prepare(tbl, idx_mix, backend: @gpu_backend)
      assert sel.resident_ids == [0, 1, 2, 3]
      assert sel.missing_ids == [8, 9, 10, 11]

      # Start cold gather on slot 0 and fast all-resident gather on slot 1 simultaneously.
      {:ok, pool, 0, local_miss} =
        ExpertSlots.start_gather(pool, tbl, sel, slot: 0, subset: :missing)

      {:ok, pool, 1, local_res} =
        ExpertSlots.start_gather(pool, tbl, sel, slot: 1, subset: :resident)

      assert match?({:gathering, _, 1}, ExpertSlots.slot_state(pool, 0))
      assert match?({:gathering, _, 1}, ExpertSlots.slot_state(pool, 1))
      assert ExpertSlots.slot_gen(pool, 0) == 1
      assert ExpertSlots.slot_gen(pool, 1) == 1
      assert ExpertSlots.idle_slot_ids(pool) == []

      # Double-use rejection while both slots are in-flight.
      assert {:error, {:slot_busy, 0, {:gathering, _, 1}}} =
               ExpertSlots.start_gather(pool, tbl, [0, 1], slot: 0)

      assert {:error, :no_idle_slots} == ExpertSlots.start_gather(pool, tbl, [0, 1])

      # Slot 1 (all-resident) completes out-of-order first and advances ONLY ev1.
      assert GPU.event_value(ev1) == 1
      {:ok, pool} = ExpertSlots.await_slot_ready(pool, 1)
      assert ExpertSlots.slot_state(pool, 1) == {:in_use, 0}

      # Slot 1 still cannot be overwritten while :in_use!
      assert {:error, {:slot_busy, 1, {:in_use, 0}}} ==
               ExpertSlots.start_gather(pool, tbl, [0], slot: 1)

      # Dispatch resident GPU work on slot 1, then submit_wait + GPU work on slot 0.
      {x_f32, _} = Nx.Random.normal(Nx.Random.key(904), 0.0, 0.5, shape: {1, hidden}, type: :f32)
      x_gpu = Nx.backend_transfer(Nx.as_type(x_f32, :bf16), @gpu_backend)

      w_route_gpu =
        Nx.backend_transfer(
          Nx.tensor([[0.15, 0.10, 0.12, 0.13, 0.14, 0.11, 0.12, 0.13]], type: :f32),
          @gpu_backend
        )

      moe_fn = fn xv, g_qw, u_qw, d_qw, r_idx, rw ->
        g = Quantization.gather_matmul(xv, g_qw, r_idx)
        u = Quantization.gather_matmul(xv, u_qw, r_idx)
        mid = Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u)
        y = Quantization.gather_matmul(mid, d_qw, r_idx)
        Nx.sum(Nx.multiply(Nx.as_type(y, :f32), Nx.new_axis(rw, -1)), axes: [1])
      end

      [g0, u0, d0] = ExpertSlots.slot_weights(pool, 0)
      [g1, u1, d1] = ExpertSlots.slot_weights(pool, 1)

      slot_compiled =
        DarkFlameMaster.compile(
          moe_fn,
          [
            Nx.to_template(x_gpu),
            Nx.to_template(g1),
            Nx.to_template(u1),
            Nx.to_template(d1),
            Nx.to_template(local_res),
            Nx.to_template(w_route_gpu)
          ],
          device: :gpu,
          metal4_native: true
        )

      out_res = slot_compiled.(x_gpu, g1, u1, d1, local_res, w_route_gpu)
      {:ok, pool} = ExpertSlots.submit_wait(pool, 0)
      assert ExpertSlots.slot_state(pool, 0) == {:in_use, 0}
      out_miss = slot_compiled.(x_gpu, g0, u0, d0, local_miss, w_route_gpu)
      out_total = Nx.add(out_res, out_miss)

      # Explicit I/O verification + release fences GPU stream before slots return to :idle.
      pool = ExpertSlots.verify_io!(pool, 0)
      {:ok, pool} = ExpertSlots.mark_consumed(pool, 1)
      {:ok, pool} = ExpertSlots.release_slot(pool, 0)
      assert ExpertSlots.idle_slot_ids(pool) == [0, 1]
      assert GPU.event_value(ev0) == 1
      assert GPU.event_value(ev1) == 1

      # Verify numerical parity vs full GPU MoE.
      g_fg = to_gpu_qw(gate_full)
      u_fg = to_gpu_qw(up_full)
      d_fg = to_gpu_qw(down_full)
      idx_gpu = Nx.backend_transfer(idx_mix, @gpu_backend)

      ref_compiled =
        DarkFlameMaster.compile(
          moe_fn,
          [
            Nx.to_template(x_gpu),
            Nx.to_template(g_fg),
            Nx.to_template(u_fg),
            Nx.to_template(d_fg),
            Nx.to_template(idx_gpu),
            Nx.to_template(w_route_gpu)
          ],
          device: :gpu,
          metal4_native: true
        )

      ref_out = ref_compiled.(x_gpu, g_fg, u_fg, d_fg, idx_gpu, w_route_gpu)
      :ok = GPU.sync()

      ref_list =
        ref_out |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32) |> Nx.to_flat_list()

      got_list =
        out_total |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32) |> Nx.to_flat_list()

      max_diff =
        Enum.zip(ref_list, got_list)
        |> Enum.reduce(0.0, fn {a, b}, acc -> max(acc, abs(a - b)) end)

      assert max_diff <= 1.0e-5

      # Reuse slot 1 increments ONLY slot 1's generation (gen 1 -> 2), leaving slot 0 at gen 1.
      {:ok, pool, 1, _} = ExpertSlots.start_gather(pool, tbl, [0, 1], slot: 1)
      assert ExpertSlots.slot_gen(pool, 1) == 2
      assert ExpertSlots.slot_gen(pool, 0) == 1
      {:ok, pool} = ExpertSlots.await_slot_ready(pool, 1)
      {:ok, pool} = ExpertSlots.release_slot(pool, 1)

      # Explicit I/O failure boundary: truncated backing file MUST NOT be silently marked valid!
      trunc_path = Path.join(dir, "moe_trunc.bin")
      trunc_specs = write_experts_file!(trunc_path, [gate_full, up_full, down_full], 0)

      tbl_trunc =
        TieredTable.open_experts!(trunc_specs, cache_mib: 0, nocache: true, io_threads: 2)

      on_exit(fn -> TieredTable.close(tbl_trunc) end)

      # Truncate file after open so background pread hits EOF.
      {:ok, fd_trunc} = :file.open(trunc_path, [:read, :write, :raw, :binary])
      {:ok, 0} = :file.position(fd_trunc, 0)
      :ok = :file.truncate(fd_trunc)
      :ok = :file.close(fd_trunc)

      {:ok, pool_err, 0, _} = ExpertSlots.start_gather(pool, tbl_trunc, [0, 1], slot: 0)
      assert {:error, :unexpected_eof} == ExpertSlots.await_slot_ready(pool_err, 0)

      # Unverified release_slot also refuses to swallow the I/O error.
      assert {:error, :unexpected_eof} == ExpertSlots.release_slot(pool_err, 0)

      # Explicit recovery with reset_slot reclaims the slot cleanly back to :idle.
      {:ok, pool_err} = ExpertSlots.reset_slot(pool_err, 0)
      assert ExpertSlots.slot_state(pool_err, 0) == :idle

      # submit_wait + verify_io / verify_io! also surface the I/O error explicitly.
      {:ok, pool_err, 0, _} = ExpertSlots.start_gather(pool_err, tbl_trunc, [2, 3], slot: 0)
      {:ok, pool_err} = ExpertSlots.submit_wait(pool_err, 0)
      assert {:error, :unexpected_eof} == ExpertSlots.verify_io(pool_err, 0)

      assert_raise RuntimeError, ~r/storage I\/O failed.*unexpected_eof/, fn ->
        ExpertSlots.verify_io!(pool_err, 0)
      end

      {:ok, pool_err} = ExpertSlots.reset_slot(pool_err, 0)
      assert ExpertSlots.idle_slot_ids(pool_err) == [0, 1]

      # Closed table is rejected immediately without dirtying slot state.
      :ok = TieredTable.close(tbl_trunc)
      assert {:error, :closed} == ExpertSlots.start_gather(pool_err, tbl_trunc, [0, 1], slot: 0)
      assert ExpertSlots.slot_state(pool_err, 0) == :idle
    end
  end
end
