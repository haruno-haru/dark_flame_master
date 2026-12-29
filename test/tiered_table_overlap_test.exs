defmodule DarkFlameMaster.TieredTableOverlapTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.{Backend, GPU, Quantization, QuantizedWeight, TieredTable}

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

  defp build_moe_qw(experts, out_f, in_f, seed) do
    {raw_f32, _} =
      Nx.Random.normal(Nx.Random.key(seed), 0.0, 0.25, shape: {experts, out_f, in_f}, type: :f32)

    Quantization.quantize(Nx.as_type(raw_f32, :bf16), bits: 4, group_size: 64, mode: :affine)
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
end
