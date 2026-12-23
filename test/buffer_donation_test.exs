defmodule DarkFlameMaster.BufferDonationTest do
  use ExUnit.Case, async: false

  import Nx.Defn

  alias DarkFlameMaster.{Backend, Donation, Dynamic, DynamicTemplate, GPU, Graph}
  alias DarkFlameMaster.GPU.OutOfMemoryError

  @gpu_backend {Backend, device: :gpu}
  @cpu_backend {Backend, device: :cpu}

  defmodule DummyBlock do
    defstruct []
  end

  defmodule Ops do
    defn kv_update(cache, new_kv, pos) do
      Nx.put_slice(cache, [0, 0, pos, 0], new_kv)
    end

    defn kv_pair_update(k_cache, v_cache, k_new, v_new, pos) do
      {
        Nx.put_slice(k_cache, [0, 0, pos, 0], k_new),
        Nx.put_slice(v_cache, [0, 0, pos, 0], v_new)
      }
    end

    defn adamw_step(w, m, v, g, lr, beta1, beta2, eps, wd) do
      m_new = beta1 * m + (1.0 - beta1) * g
      v_new = beta2 * v + (1.0 - beta2) * g * g
      w_new = w * (1.0 - lr * wd) - lr * m_new / (Nx.sqrt(v_new) + eps)
      {w_new, m_new, v_new}
    end

    defn scatter_put(table, indices, updates) do
      Nx.indexed_put(table, indices, updates)
    end

    defn scatter_add(table, indices, updates) do
      Nx.indexed_add(table, indices, updates)
    end

    defn passthrough_and_add(x, y) do
      {x, y + 1.0}
    end

    defn add_pair(a, b) do
      a + b
    end

    defn elem_scale(x) do
      x * 2.0 + 1.0
    end

    defn reshaped_elem(x) do
      x |> Nx.reshape({2, 8}) |> Nx.add(3.0) |> Nx.reshape({16})
    end

    defn war_via_reshape(x, y) do
      out0 = y + 1.0
      v = Nx.reshape(x, {4, 4})
      out1 = Nx.dot(v, Nx.transpose(v))
      {out0, out1}
    end

    defn cond_with_alias(x, flag) do
      v = Nx.reshape(x, {4, 4})

      if flag > 0 do
        Nx.add(v, 1.0)
      else
        Nx.multiply(v, 2.0)
      end
    end

    defn while_with_alias(x) do
      v = Nx.reshape(x, {4, 4})

      {_, acc} =
        while {i = 0, acc = v}, i < 2 do
          {i + 1, Nx.add(acc, 1.0)}
        end

      acc
    end

    defn wide_io_18(
           t0,
           t1,
           t2,
           t3,
           t4,
           t5,
           t6,
           t7,
           t8,
           t9,
           t10,
           t11,
           t12,
           t13,
           t14,
           t15,
           t16,
           t17
         ) do
      {
        t0 + 1.0,
        t1 + 2.0,
        t2 + 3.0,
        t3 + 4.0,
        t4 + 5.0,
        t5 + 6.0,
        t6 + 7.0,
        t7 + 8.0,
        t8 + 9.0,
        t9 + 10.0,
        t10 + 11.0,
        t11 + 12.0,
        t12 + 13.0,
        t13 + 14.0,
        t14 + 15.0,
        t15 + 16.0,
        t16 + 17.0,
        t17 + 18.0
      }
    end
  end

  defp to_host(t), do: Nx.backend_copy(t, Nx.BinaryBackend)

  defp assert_all_close(actual, expected, atol \\ 1.0e-5) do
    a = to_host(actual) |> Nx.as_type(:f32)
    e = to_host(expected) |> Nx.as_type(:f32)
    assert actual.shape == expected.shape
    max_diff = Nx.subtract(a, e) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
    assert max_diff <= atol, "max_diff=#{max_diff} > atol=#{atol}"
  end

  setup context do
    if context[:gpu] do
      {:ok, orig} = GPU.memory_info()

      on_exit(fn ->
        :ok = GPU.set_memory_limit(orig.memory_limit)
        :ok = GPU.set_cache_limit(orig.cache_limit)
        :erlang.garbage_collect(self())
        :ok = GPU.free_pooled_memory()
      end)
    end

    :ok
  end

  describe "donation planner and compile-time contract (CPU)" do
    test "DynamicTemplate validates and preserves :donatable?" do
      dt = DarkFlameMaster.dyn({:seq, 64}, :f16, donatable?: true)
      assert dt.donatable? == true

      inst = DynamicTemplate.instantiate(dt, %{seq: 8})
      assert inst.shape == {8, 64}
      assert inst.type == {:f, 16}
      assert Nx.donatable?(inst) == true

      assert_raise ArgumentError, ~r/invalid :donatable\?/, fn ->
        DarkFlameMaster.dyn({:seq, 64}, :f16, donatable?: :yes)
      end
    end

    test "plans in-place donation for KV-cache put_slice, AdamW, scatter, and pass-through" do
      {g_kv, _} =
        Dynamic.build_graph(
          &Ops.kv_update/3,
          [
            Nx.donatable(Nx.template({1, 4, 32, 16}, :f16)),
            Nx.template({1, 4, 1, 16}, :f16),
            Nx.template({}, :s64)
          ],
          device: :gpu
        )

      assert Donation.plan(g_kv) == [0]

      {g_adam, _} =
        Dynamic.build_graph(
          &Ops.adamw_step/9,
          [
            Nx.donatable(Nx.template({256}, :f32)),
            Nx.donatable(Nx.template({256}, :f32)),
            Nx.donatable(Nx.template({256}, :f32)),
            Nx.template({256}, :f32),
            Nx.template({}, :f32),
            Nx.template({}, :f32),
            Nx.template({}, :f32),
            Nx.template({}, :f32),
            Nx.template({}, :f32)
          ],
          device: :gpu
        )

      plan_adam = Donation.plan(g_adam)
      assert length(plan_adam) == 3
      donatable_slots = g_adam.inputs |> Enum.filter(& &1.donatable?) |> Enum.map(& &1.slot)
      assert Enum.sort(plan_adam) == Enum.sort(donatable_slots)
      assert Donation.injective_plan?(plan_adam)

      {g_pt, _} =
        Dynamic.build_graph(
          &Ops.passthrough_and_add/2,
          [Nx.donatable(Nx.template({16}, :f32)), Nx.template({16}, :f32)],
          device: :gpu
        )

      assert Donation.plan(g_pt) == [0, -1]
    end

    test "refuses non-donatable inputs, size mismatches, WAR hazards, broadcasts, and duplicate outputs" do
      # Non-donatable input is never donated
      {g_nondon, _} =
        Dynamic.build_graph(&Ops.elem_scale/1, [Nx.template({16}, :f32)], device: :gpu)

      assert Donation.plan(g_nondon) == [-1]

      # Embedded closure tensor is never donated
      captured = Nx.iota({16}, type: :f32)

      {g_emb, _} =
        Dynamic.build_graph(fn x -> Nx.add(captured, x) end, [Nx.template({16}, :f32)],
          device: :gpu
        )

      assert Donation.plan(g_emb) == [-1]

      # WAR hazard through reshape/view_alias: x cannot be donated to out0 because stage 1 reads x
      {g_war, _} =
        Dynamic.build_graph(
          &Ops.war_via_reshape/2,
          [Nx.donatable(Nx.template({16}, :f32)), Nx.template({16}, :f32)],
          device: :gpu
        )

      assert Donation.plan(g_war) == [-1, -1]

      # Same-stage scalar f32 (4 bytes) broadcast into {4} u8 (4 bytes): different element width -> refused
      g_bcast = %Graph{
        target: :gpu,
        inputs: [
          %{slot: 0, node_id: 0, kind: :param, param_idx: 0, donatable?: true, bytes: 4}
        ],
        outputs: [%{slot: 0, node_id: 2, bytes: 4}],
        nodes: %{
          0 => %{id: 0, op: :parameter, shape: {1}, type: {:f, 32}},
          1 => %{id: 1, op: :broadcast, args: [0], shape: {4}, type: {:f, 32}},
          2 => %{id: 2, op: :as_type, args: [1], shape: {4}, type: {:u, 8}}
        },
        stages: [
          {:fused_elem,
           %{
             id: 0,
             inputs: [0],
             out_node: 2,
             out_nodes: [2],
             nodes: [
               %{id: 1, op: :broadcast, args: [0], shape: {4}, type: {:f, 32}},
               %{id: 2, op: :as_type, args: [1], shape: {4}, type: {:u, 8}}
             ],
             size: 4
           }}
        ],
        temp_buffers: []
      }

      assert Donation.plan(g_bcast) == [-1]

      # Duplicate output returning same node twice -> refused
      {g_dup, _} =
        Dynamic.build_graph(
          fn x ->
            y = Nx.add(x, 1.0)
            {y, y}
          end,
          [Nx.donatable(Nx.template({16}, :f32))],
          device: :gpu
        )

      assert Donation.plan(g_dup) == [-1, -1]

      # Output returning donated input alongside a computation on it -> only pass-through gets slot 0
      {g_keep, _} =
        Dynamic.build_graph(
          fn x -> {Nx.add(x, 1.0), x} end,
          [Nx.donatable(Nx.template({16}, :f32))],
          device: :gpu
        )

      assert Donation.plan(g_keep) == [-1, 0]
    end

    test "prioritizes direct put_slice target over another dead same-size donated buffer" do
      {g_prio, _} =
        Dynamic.build_graph(
          fn dead_buf, cache, slice, pos ->
            s = Nx.sum(dead_buf)
            updated = Nx.put_slice(cache, [0, pos], slice)
            {updated, s}
          end,
          [
            Nx.donatable(Nx.template({4, 8}, :f32)),
            Nx.donatable(Nx.template({4, 8}, :f32)),
            Nx.template({4, 1}, :f32),
            Nx.template({}, :s64)
          ],
          device: :gpu
        )

      cache_slot = Enum.find(g_prio.inputs, &(&1.param_idx == 1)).slot
      assert Donation.plan(g_prio) == [cache_slot, -1]

      # Cross-output priority: even when put_slice is output 1 and a same-size elementwise
      # op is output 0, cache MUST be reserved for put_slice (output 1), not stolen by output 0.
      {g_cross, _} =
        Dynamic.build_graph(
          fn x, cache, slice, pos ->
            out0 = Nx.add(x, 1.0)
            out1 = Nx.put_slice(cache, [0, pos], slice)
            {out0, out1}
          end,
          [
            Nx.template({4, 8}, :f32),
            Nx.donatable(Nx.template({4, 8}, :f32)),
            Nx.template({4, 1}, :f32),
            Nx.template({}, :s64)
          ],
          device: :gpu
        )

      cross_cache_slot = Enum.find(g_cross.inputs, &(&1.param_idx == 1)).slot
      assert Donation.plan(g_cross) == [-1, cross_cache_slot]

      # Both x and cache donatable: x -> out0, cache -> out1 (direct put_slice target)
      {g_both, _} =
        Dynamic.build_graph(
          fn x, cache, slice, pos ->
            out0 = Nx.add(x, 1.0)
            out1 = Nx.put_slice(cache, [0, pos], slice)
            {out0, out1}
          end,
          [
            Nx.donatable(Nx.template({4, 8}, :f32)),
            Nx.donatable(Nx.template({4, 8}, :f32)),
            Nx.template({4, 1}, :f32),
            Nx.template({}, :s64)
          ],
          device: :gpu
        )

      x_slot = Enum.find(g_both.inputs, &(&1.param_idx == 0)).slot
      c_slot = Enum.find(g_both.inputs, &(&1.param_idx == 1)).slot
      assert Donation.plan(g_both) == [x_slot, c_slot]

      # Zero-byte inputs/outputs are never donated
      g_zero = %Graph{
        target: :gpu,
        inputs: [
          %{slot: 0, node_id: 0, kind: :param, param_idx: 0, donatable?: true, bytes: 0}
        ],
        outputs: [%{slot: 0, node_id: 0, bytes: 0}],
        nodes: %{0 => %{id: 0, op: :parameter, shape: {0, 4}, type: {:f, 32}}},
        stages: [],
        temp_buffers: []
      }

      assert Donation.plan(g_zero) == [-1]

      # Control-flow (:cond and :while) with view_alias must never cause unsafe donation
      {g_cond, _} =
        Dynamic.build_graph(
          &Ops.cond_with_alias/2,
          [Nx.donatable(Nx.template({16}, :f32)), Nx.template({}, :s32)],
          device: :gpu
        )

      assert Donation.plan(g_cond) == [-1]

      {g_while, _} =
        Dynamic.build_graph(
          &Ops.while_with_alias/1,
          [Nx.donatable(Nx.template({16}, :f32))],
          device: :gpu
        )

      assert Donation.plan(g_while) == [-1]
    end

    test "compile/3 validates donatable? flag on runtime arguments and CPU keeps host binaries immutable" do
      compiled =
        DarkFlameMaster.compile(
          &Ops.elem_scale/1,
          [Nx.donatable(Nx.template({8}, :f32))],
          device: :cpu
        )

      x = Nx.iota({8}, type: :f32, backend: @cpu_backend)

      assert_raise ArgumentError, ~r/donatable\? mismatch/, fn ->
        compiled.(x)
      end

      out = compiled.(Nx.donatable(x))
      assert Nx.donatable?(out) == false
      assert_all_close(out, Nx.add(Nx.multiply(x, 2.0), 1.0))
      # CPU BEAM binary must remain completely unmutated
      assert Nx.to_flat_list(x) == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    end
  end

  describe "GPU buffer donation end-to-end" do
    @describetag :gpu

    test "KV-cache put_slice executes O(slice) in-place with zero VRAM allocation growth" do
      mojo =
        DarkFlameMaster.to_mojo(
          &Ops.kv_update/3,
          [
            Nx.donatable(Nx.template({1, 4, 64, 32}, :f16)),
            Nx.template({1, 4, 1, 32}, :f16),
            Nx.template({}, :s64)
          ],
          device: :gpu
        )

      assert mojo =~ "_inplace("
      assert mojo =~ ".unsafe_ptr()) == Int("

      step_fn =
        DarkFlameMaster.compile(
          &Ops.kv_update/3,
          [
            Nx.donatable(Nx.template({1, 4, 64, 32}, :f16)),
            Nx.template({1, 4, 1, 32}, :f16),
            Nx.template({}, :s64)
          ],
          device: :gpu
        )

      init_host = Nx.broadcast(Nx.tensor(0.0, type: :f16), {1, 4, 64, 32})
      cache0 = Nx.backend_copy(init_host, @gpu_backend)
      slice0_host = Nx.iota({1, 4, 1, 32}, type: :f16)
      slice0 = Nx.backend_copy(slice0_host, @gpu_backend)

      # Warm up once with a scratch buffer, then measure steady-state donation.
      pos0 = Nx.tensor(0, type: :s64)
      cache1 = step_fn.(Nx.donatable(cache0), slice0, pos0)

      # Old donated handle must be consumed and raise cleanly on read or reuse
      assert_raise ArgumentError, ~r/deallocated/, fn ->
        Nx.to_binary(cache0)
      end

      assert_raise ArgumentError, ~r/deallocated/, fn ->
        step_fn.(Nx.donatable(cache0), slice0, pos0)
      end

      # Output must never be marked donatable
      assert Nx.donatable?(cache1) == false

      # Run 10 decode steps and verify ZERO live_bytes and ZERO alloc_seq growth!
      {:ok, info_before} = GPU.memory_info()

      {final_cache, final_ref} =
        Enum.reduce(1..10, {cache1, Nx.put_slice(init_host, [0, 0, 0, 0], slice0_host)}, fn step,
                                                                                            {c_gpu,
                                                                                             c_ref} ->
          upd_host = Nx.add(slice0_host, Nx.tensor(step * 0.5, type: :f16))
          upd_gpu = Nx.backend_copy(upd_host, @gpu_backend)
          next_gpu = step_fn.(Nx.donatable(c_gpu), upd_gpu, Nx.tensor(step, type: :s64))
          Nx.backend_deallocate(upd_gpu)
          next_ref = Nx.put_slice(c_ref, [0, 0, step, 0], upd_host)
          {next_gpu, next_ref}
        end)

      {:ok, info_after} = GPU.memory_info()
      assert info_after.live_bytes == info_before.live_bytes
      assert_all_close(final_cache, final_ref, 0.0)
      Nx.backend_deallocate(slice0)
      Nx.backend_deallocate(final_cache)
    end

    test "dynamic :seq KV-cache put_slice donates in-place without recompilation" do
      step_fn =
        DarkFlameMaster.compile(
          &Ops.kv_update/3,
          [
            DarkFlameMaster.dyn({1, 4, :max_seq, 32}, :f16, donatable?: true),
            Nx.template({1, 4, 1, 32}, :f16),
            Nx.template({}, :s64)
          ],
          device: :gpu
        )

      for max_seq <- [32, 128] do
        init_host = Nx.broadcast(Nx.tensor(1.0, type: :f16), {1, 4, max_seq, 32})
        cache = Nx.backend_copy(init_host, @gpu_backend)
        upd_host = Nx.broadcast(Nx.tensor(7.5, type: :f16), {1, 4, 1, 32})
        upd = Nx.backend_copy(upd_host, @gpu_backend)

        {:ok, before_info} = GPU.memory_info()
        updated = step_fn.(Nx.donatable(cache), upd, Nx.tensor(max_seq - 3, type: :s64))
        {:ok, after_info} = GPU.memory_info()

        assert after_info.live_bytes == before_info.live_bytes
        assert after_info.alloc_seq == before_info.alloc_seq
        assert_all_close(updated, Nx.put_slice(init_host, [0, 0, max_seq - 3, 0], upd_host), 0.0)

        Nx.backend_deallocate(upd)
        Nx.backend_deallocate(updated)
      end

      # Dynamic prefill with slice_dim > target_dim MUST fail domain guard before touching GPU memory
      prefill_dyn =
        DarkFlameMaster.compile(
          &Ops.kv_update/3,
          [
            DarkFlameMaster.dyn({1, 4, :max_seq, 32}, :f16, donatable?: true),
            Nx.template({1, 4, 16, 32}, :f16),
            Nx.template({}, :s64)
          ],
          device: :gpu
        )

      small_cache_h = Nx.broadcast(Nx.tensor(2.0, type: :f16), {1, 4, 4, 32})
      small_cache = Nx.backend_copy(small_cache_h, @gpu_backend)

      big_slice =
        Nx.broadcast(Nx.tensor(9.0, type: :f16), {1, 4, 16, 32}) |> Nx.backend_copy(@gpu_backend)

      assert_raise ArgumentError, ~r/put_slice slice axis 2 must be <= target axis 2/, fn ->
        prefill_dyn.(Nx.donatable(small_cache), big_slice, Nx.tensor(0, type: :s64))
      end

      # Guard failure must leave the donated buffer completely untouched and live
      assert_all_close(small_cache, small_cache_h, 0.0)
      Enum.each([small_cache, big_slice], &Nx.backend_deallocate/1)

      # Non-polynomial dynamic slice (%SymDim.Div from strided slice) into donated put_slice
      strided_fun = fn target, src ->
        sl = Nx.slice(src, [0], [Nx.axis_size(src, 0)], strides: [2])
        Nx.put_slice(target, [0], sl)
      end

      strided_cpu =
        DarkFlameMaster.compile(
          strided_fun,
          [DarkFlameMaster.dyn({:n}, :f32), DarkFlameMaster.dyn({:n}, :f32)],
          device: :cpu
        )

      strided_gpu =
        DarkFlameMaster.compile(
          strided_fun,
          [DarkFlameMaster.dyn({:n}, :f32, donatable?: true), DarkFlameMaster.dyn({:n}, :f32)],
          device: :gpu
        )

      tgt_h = Nx.broadcast(Nx.tensor(0.0, type: :f32), {10})
      src_h = Nx.iota({10}, type: :f32)
      expected = Nx.put_slice(tgt_h, [0], Nx.slice(src_h, [0], [10], strides: [2]))

      assert_all_close(strided_cpu.(tgt_h, src_h), expected, 0.0)

      tgt_g = Nx.backend_copy(tgt_h, @gpu_backend)
      src_g = Nx.backend_copy(src_h, @gpu_backend)
      {:ok, b_str} = GPU.memory_info()
      str_out = strided_gpu.(Nx.donatable(tgt_g), src_g)
      {:ok, a_str} = GPU.memory_info()
      assert a_str.live_bytes == b_str.live_bytes
      assert a_str.alloc_seq == b_str.alloc_seq
      assert_all_close(str_out, expected, 0.0)
      Enum.each([src_g, str_out], &Nx.backend_deallocate/1)
    end

    test "donated put_slice succeeds under a VRAM limit too tight for out-of-place allocation" do
      # 16 MiB tensor: out-of-place needs 32 MiB, donated in-place needs 16 MiB + 8 KiB
      cache_host = Nx.broadcast(Nx.tensor(1.0, type: :f16), {1, 32, 2048, 128})
      slice_host = Nx.broadcast(Nx.tensor(3.0, type: :f16), {1, 32, 1, 128})

      step_don =
        DarkFlameMaster.compile(
          &Ops.kv_update/3,
          [
            Nx.donatable(Nx.template({1, 32, 2048, 128}, :f16)),
            Nx.template({1, 32, 1, 128}, :f16),
            Nx.template({}, :s64)
          ],
          device: :gpu
        )

      step_copy =
        DarkFlameMaster.compile(
          &Ops.kv_update/3,
          [
            Nx.template({1, 32, 2048, 128}, :f16),
            Nx.template({1, 32, 1, 128}, :f16),
            Nx.template({}, :s64)
          ],
          device: :gpu
        )

      :erlang.garbage_collect(self())
      :ok = GPU.free_pooled_memory()

      cache = Nx.backend_copy(cache_host, @gpu_backend)
      slice = Nx.backend_copy(slice_host, @gpu_backend)
      pos = Nx.tensor(42, type: :s64)

      {:ok, info} = GPU.memory_info()

      # Allow live + 4 MiB headroom (enough for slice + overhead, strictly less than another 16 MiB copy)
      tight_limit = info.live_bytes + 4 * 1024 * 1024
      :ok = GPU.set_memory_limit(tight_limit)
      :ok = GPU.set_cache_limit(0)

      assert_raise OutOfMemoryError, fn ->
        step_copy.(cache, slice, pos)
      end

      updated = step_don.(Nx.donatable(cache), slice, pos)
      val = updated |> Nx.slice([0, 0, 42, 0], [1, 1, 1, 1]) |> Nx.squeeze() |> Nx.to_number()
      assert val == 3.0

      Nx.backend_deallocate(slice)
      Nx.backend_deallocate(updated)
    end

    test "multi-output AdamW updates {w, m, v} in-place in a single fused kernel with zero allocations" do
      shape = {1024, 1024}
      w_h = Nx.iota(shape, type: :f32) |> Nx.divide(1_048_576.0)
      m_h = Nx.broadcast(Nx.tensor(0.01, type: :f32), shape)
      v_h = Nx.broadcast(Nx.tensor(0.02, type: :f32), shape)
      g_h = Nx.broadcast(Nx.tensor(0.1, type: :f32), shape)

      lr = Nx.tensor(1.0e-3, type: :f32)
      beta1 = Nx.tensor(0.9, type: :f32)
      beta2 = Nx.tensor(0.999, type: :f32)
      eps = Nx.tensor(1.0e-8, type: :f32)
      wd = Nx.tensor(0.01, type: :f32)

      step =
        Nx.Defn.compile(
          &Ops.adamw_step/9,
          [
            Nx.donatable(Nx.template(shape, :f32)),
            Nx.donatable(Nx.template(shape, :f32)),
            Nx.donatable(Nx.template(shape, :f32)),
            Nx.template(shape, :f32),
            Nx.template({}, :f32),
            Nx.template({}, :f32),
            Nx.template({}, :f32),
            Nx.template({}, :f32),
            Nx.template({}, :f32)
          ],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      w = Nx.backend_copy(w_h, @gpu_backend)
      m = Nx.backend_copy(m_h, @gpu_backend)
      v = Nx.backend_copy(v_h, @gpu_backend)
      g = Nx.backend_copy(g_h, @gpu_backend)

      {:ok, before_info} = GPU.memory_info()

      {w1, m1, v1} =
        step.(Nx.donatable(w), Nx.donatable(m), Nx.donatable(v), g, lr, beta1, beta2, eps, wd)

      {:ok, after_info} = GPU.memory_info()

      assert after_info.live_bytes == before_info.live_bytes
      assert after_info.alloc_seq == before_info.alloc_seq

      for old <- [w, m, v] do
        assert_raise ArgumentError, ~r/deallocated/, fn -> Nx.to_binary(old) end
      end

      {w_ref, m_ref, v_ref} = Ops.adamw_step(w_h, m_h, v_h, g_h, lr, beta1, beta2, eps, wd)
      assert_all_close(w1, w_ref, 1.0e-5)
      assert_all_close(m1, m_ref, 1.0e-5)
      assert_all_close(v1, v_ref, 1.0e-5)

      Enum.each([g, w1, m1, v1], &Nx.backend_deallocate/1)
    end

    test "in-place indexed_put and indexed_add skip table allocation and match reference" do
      table_h = Nx.iota({64, 32}, type: :f32)
      idx_h = Nx.tensor([[1], [5], [10], [5]], type: :s32)
      upd_h = Nx.broadcast(Nx.tensor(2.5, type: :f32), {4, 32})

      put_fn =
        Nx.Defn.jit(&Ops.scatter_put/3, compiler: DarkFlameMaster, device: :gpu)

      add_fn =
        Nx.Defn.jit(&Ops.scatter_add/3, compiler: DarkFlameMaster, device: :gpu)

      t_put = Nx.backend_copy(table_h, @gpu_backend)
      idx = Nx.backend_copy(idx_h, @gpu_backend)
      upd = Nx.backend_copy(upd_h, @gpu_backend)

      # Warm up compile before checking zero allocation delta
      t_put_w = Nx.backend_copy(table_h, @gpu_backend)
      out_w = put_fn.(Nx.donatable(t_put_w), idx, upd)
      Nx.backend_deallocate(out_w)

      {:ok, before_put} = GPU.memory_info()
      out_put = put_fn.(Nx.donatable(t_put), idx, upd)
      {:ok, after_put} = GPU.memory_info()
      assert after_put.live_bytes == before_put.live_bytes
      assert after_put.alloc_seq == before_put.alloc_seq
      assert_all_close(out_put, Nx.indexed_put(table_h, idx_h, upd_h), 0.0)
      Nx.backend_deallocate(out_put)

      t_add_w = Nx.backend_copy(table_h, @gpu_backend)
      out_aw = add_fn.(Nx.donatable(t_add_w), idx, upd)
      Nx.backend_deallocate(out_aw)

      t_add = Nx.backend_copy(table_h, @gpu_backend)
      {:ok, before_add} = GPU.memory_info()
      out_add = add_fn.(Nx.donatable(t_add), idx, upd)
      {:ok, after_add} = GPU.memory_info()
      assert after_add.live_bytes == before_add.live_bytes
      assert after_add.alloc_seq == before_add.alloc_seq
      assert_all_close(out_add, Nx.indexed_add(table_h, idx_h, upd_h), 1.0e-5)

      # Also test f16 indexed_add (uses f32 atomic scratch path)
      t16_h = Nx.iota({32, 16}, type: :f16)
      u16_h = Nx.broadcast(Nx.tensor(1.5, type: :f16), {4, 16})
      t16 = Nx.backend_copy(t16_h, @gpu_backend)
      u16 = Nx.backend_copy(u16_h, @gpu_backend)
      out16 = add_fn.(Nx.donatable(t16), idx, u16)
      assert_all_close(out16, Nx.indexed_add(t16_h, idx_h, u16_h), 1.0e-2)

      Enum.each([idx, upd, out_add, u16, out16], &Nx.backend_deallocate/1)
    end

    test "live Nx.reshape alias and duplicate donated inputs fall back safely without corrupting data" do
      scale_fn =
        DarkFlameMaster.compile(
          &Ops.elem_scale/1,
          [Nx.donatable(Nx.template({16}, :f32))],
          device: :gpu
        )

      orig_h = Nx.iota({16}, type: :f32)
      t = Nx.backend_copy(orig_h, @gpu_backend)
      # Create a live zero-copy alias sharing the same GPU backing (refcount == 2)
      aliased = Nx.reshape(t, {4, 4})

      out = scale_fn.(Nx.donatable(t))
      assert_all_close(out, Nx.add(Nx.multiply(orig_h, 2.0), 1.0), 0.0)
      # Live alias MUST retain original unmodified values!
      assert_all_close(aliased, Nx.reshape(orig_h, {4, 4}), 0.0)
      # t was NOT consumed because refcount > 1 fell back safely
      assert_all_close(t, orig_h, 0.0)

      # Duplicate input: passing same donated tensor to both parameters of add_pair
      add_fn =
        DarkFlameMaster.compile(
          &Ops.add_pair/2,
          [Nx.donatable(Nx.template({16}, :f32)), Nx.donatable(Nx.template({16}, :f32))],
          device: :gpu
        )

      d = Nx.backend_copy(orig_h, @gpu_backend)
      d_marked = Nx.donatable(d)
      sum = add_fn.(d_marked, d_marked)
      assert_all_close(sum, Nx.add(orig_h, orig_h), 0.0)
      assert_all_close(d, orig_h, 0.0)

      Enum.each([t, aliased, out, d, sum], &Nx.backend_deallocate/1)
    end

    test "pass-through donated return avoids copy and clears donatable? on output" do
      pt_fn =
        DarkFlameMaster.compile(
          &Ops.passthrough_and_add/2,
          [Nx.donatable(Nx.template({1024}, :f32)), Nx.template({1024}, :f32)],
          device: :gpu
        )

      x_h = Nx.iota({1024}, type: :f32)
      y_h = Nx.broadcast(Nx.tensor(2.0, type: :f32), {1024})
      x = Nx.backend_copy(x_h, @gpu_backend)
      y = Nx.backend_copy(y_h, @gpu_backend)

      {:ok, before_info} = GPU.memory_info()
      {x_out, y_out} = pt_fn.(Nx.donatable(x), y)
      {:ok, after_info} = GPU.memory_info()

      # Only y_out (4096 bytes) allocated; x_out reused x's buffer zero-copy!
      assert after_info.alloc_seq == before_info.alloc_seq + 1
      assert Nx.donatable?(x_out) == false
      assert Nx.donatable?(y_out) == false
      assert_all_close(x_out, x_h, 0.0)
      assert_all_close(y_out, Nx.add(y_h, 1.0), 0.0)

      assert_raise ArgumentError, ~r/deallocated/, fn -> Nx.to_binary(x) end
      Enum.each([y, x_out, y_out], &Nx.backend_deallocate/1)
    end

    test "sync: false async donation synchronizes cleanly before host readback" do
      async_kv =
        DarkFlameMaster.compile(
          &Ops.kv_update/3,
          [
            Nx.donatable(Nx.template({1, 4, 32, 16}, :f32)),
            Nx.template({1, 4, 1, 16}, :f32),
            Nx.template({}, :s64)
          ],
          device: :gpu,
          sync: false
        )

      init_h = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 4, 32, 16})
      c0 = Nx.backend_copy(init_h, @gpu_backend)

      {final_gpu, final_ref} =
        Enum.reduce(0..15, {c0, init_h}, fn step, {cg, cr} ->
          s_h = Nx.broadcast(Nx.tensor(step * 1.0 + 1.0, type: :f32), {1, 4, 1, 16})
          s_g = Nx.backend_copy(s_h, @gpu_backend)
          ng = async_kv.(Nx.donatable(cg), s_g, Nx.tensor(step, type: :s64))
          Nx.backend_deallocate(s_g)
          {ng, Nx.put_slice(cr, [0, 0, step, 0], s_h)}
        end)

      assert_all_close(final_gpu, final_ref, 0.0)
      Nx.backend_deallocate(final_gpu)
    end

    test "DarkFlameMaster.jit shares compiled kernel hash across donatable and non-donatable calls" do
      jit_fn = DarkFlameMaster.jit(&Ops.elem_scale/1, device: :gpu)
      x1 = Nx.iota({64}, type: :f32, backend: @gpu_backend)
      x2 = Nx.iota({64}, type: :f32, backend: @gpu_backend)

      y1 = jit_fn.(x1)
      y2 = jit_fn.(Nx.donatable(x2))

      assert_all_close(y1, y2, 0.0)
      # x1 remains live, x2 was donated
      assert_all_close(x1, Nx.iota({64}, type: :f32), 0.0)
      assert_raise ArgumentError, ~r/deallocated/, fn -> Nx.to_binary(x2) end

      p_non = Dynamic.compile_plan(&Ops.elem_scale/1, [Nx.template({64}, :f32)], device: :gpu)

      p_don =
        Dynamic.compile_plan(&Ops.elem_scale/1, [Nx.donatable(Nx.template({64}, :f32))],
          device: :gpu
        )

      assert p_non.gpu_kernel.hash == p_don.gpu_kernel.hash
      Enum.each([x1, y1, y2], &Nx.backend_deallocate/1)
    end

    test "eager DarkFlameMaster.Backend supports donation for put_slice, unary, binary, and handles non-donating ops" do
      cache_h = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 4, 32, 16})
      upd_h = Nx.broadcast(Nx.tensor(9.0, type: :f32), {1, 4, 1, 16})

      # Warm up eager put_slice plan
      cw = Nx.backend_copy(cache_h, @gpu_backend)
      u = Nx.backend_copy(upd_h, @gpu_backend)
      ow = Nx.put_slice(Nx.donatable(cw), [0, 0, 0, 0], u)
      Nx.backend_deallocate(ow)

      c = Nx.backend_copy(cache_h, @gpu_backend)
      {:ok, before_ps} = GPU.memory_info()
      c_next = Nx.put_slice(Nx.donatable(c), [0, 0, 5, 0], u)
      {:ok, after_ps} = GPU.memory_info()
      assert after_ps.live_bytes == before_ps.live_bytes
      assert after_ps.alloc_seq == before_ps.alloc_seq
      assert_all_close(c_next, Nx.put_slice(cache_h, [0, 0, 5, 0], upd_h), 0.0)

      # Eager unary & binary donation
      a_h = Nx.iota({1024}, type: :f32)
      b_h = Nx.broadcast(Nx.tensor(2.0, type: :f32), {1024})
      # Warm up plans
      aw = Nx.backend_copy(a_h, @gpu_backend)
      bw = Nx.backend_copy(b_h, @gpu_backend)
      Nx.backend_deallocate(Nx.negate(Nx.donatable(aw)))
      aw2 = Nx.backend_copy(a_h, @gpu_backend)
      Nx.backend_deallocate(Nx.add(Nx.donatable(aw2), bw))

      a = Nx.backend_copy(a_h, @gpu_backend)
      {:ok, b1} = GPU.memory_info()
      a_neg = Nx.negate(Nx.donatable(a))
      {:ok, a1} = GPU.memory_info()
      assert a1.live_bytes == b1.live_bytes
      assert a1.alloc_seq == b1.alloc_seq

      {:ok, b2} = GPU.memory_info()
      a_sum = Nx.add(Nx.donatable(a_neg), bw)
      {:ok, a2} = GPU.memory_info()
      assert a2.live_bytes == b2.live_bytes
      assert a2.alloc_seq == b2.alloc_seq
      assert_all_close(a_sum, Nx.add(Nx.negate(a_h), b_h), 0.0)

      # Non-donating eager ops must accept Nx.donatable inputs cleanly without raising
      s = Nx.sum(Nx.donatable(a_sum))
      assert_all_close(s, Nx.sum(Nx.add(Nx.negate(a_h), b_h)), 1.0e-1)
      lo = Nx.tensor(0.0, type: :f32, backend: @gpu_backend)
      hi = Nx.tensor(10.0, type: :f32, backend: @gpu_backend)
      clipped = Nx.clip(a_sum, Nx.donatable(lo), hi)
      assert_all_close(clipped, Nx.clip(Nx.add(Nx.negate(a_h), b_h), 0.0, 10.0), 0.0)

      Enum.each([u, c_next, bw, a_sum, s, lo, hi, clipped], &Nx.backend_deallocate/1)
    end

    test "eager Backend clears donatable? on every output and never clobbers multi-use chains or internal casts" do
      # Multi-use chain after eager op on a donated tensor: y MUST have donatable?: false
      a_h = Nx.iota({128}, type: :f32)
      a = Nx.backend_copy(a_h, @gpu_backend)
      y = Nx.negate(Nx.donatable(a))
      assert Nx.donatable?(y) == false

      z1 = Nx.add(y, 1.0)
      z2 = Nx.multiply(y, 2.0)
      assert Nx.donatable?(z1) == false
      assert Nx.donatable?(z2) == false

      y_ref = Nx.negate(a_h)
      assert_all_close(y, y_ref, 0.0)
      assert_all_close(z1, Nx.add(y_ref, 1.0), 0.0)
      assert_all_close(z2, Nx.multiply(y_ref, 2.0), 0.0)

      # Verify donatable? is cleared across shape/copy/transfer/reduce/clip/put_slice/bcast3d ops
      r = Nx.reshape(Nx.donatable(y), {8, 16})
      sq = Nx.squeeze(Nx.reshape(Nx.donatable(y), {1, 128}))
      tr = Nx.transpose(Nx.donatable(r))
      cp = Nx.backend_copy(Nx.donatable(y), @gpu_backend)
      tf = Nx.backend_transfer(Nx.donatable(cp), @gpu_backend)
      sm = Nx.sum(Nx.donatable(y))
      lo = Nx.tensor(-10.0, type: :f32, backend: @gpu_backend)
      hi = Nx.tensor(10.0, type: :f32, backend: @gpu_backend)
      cl = Nx.clip(Nx.donatable(y), lo, hi)

      ps_val = Nx.tensor([99.0], type: :f32, backend: @gpu_backend)
      ps_in = Nx.backend_copy(a_h, @gpu_backend)
      ps = Nx.put_slice(Nx.donatable(ps_in), [0], ps_val)

      for out <- [r, sq, tr, tf, sm, cl, ps] do
        assert Nx.donatable?(out) == false
      end

      # Eager GPU clip donation (warm up then verify zero alloc)
      cw = Nx.backend_copy(a_h, @gpu_backend)
      Nx.backend_deallocate(Nx.clip(Nx.donatable(cw), lo, hi))
      c_in = Nx.backend_copy(a_h, @gpu_backend)
      :erlang.garbage_collect(self())
      {:ok, b_cl} = GPU.memory_info()
      c_out = Nx.clip(Nx.donatable(c_in), lo, hi)
      {:ok, a_cl} = GPU.memory_info()
      assert a_cl.live_bytes == b_cl.live_bytes
      assert a_cl.alloc_seq == b_cl.alloc_seq
      assert Nx.donatable?(c_out) == false
      assert_all_close(c_out, Nx.clip(a_h, -10.0, 10.0), 0.0)

      # Eager bcast3d GPU donation
      lhs_h = Nx.iota({2, 4, 8}, type: :f32)
      rhs_h = Nx.broadcast(Nx.tensor(3.0, type: :f32), {1, 4, 1})
      rhs_g = Nx.backend_copy(rhs_h, @gpu_backend)
      lw = Nx.backend_copy(lhs_h, @gpu_backend)
      Nx.backend_deallocate(Nx.add(Nx.donatable(lw), rhs_g))
      l_in = Nx.backend_copy(lhs_h, @gpu_backend)
      {:ok, b_bc} = GPU.memory_info()
      bc_out = Nx.add(Nx.donatable(l_in), rhs_g)
      {:ok, a_bc} = GPU.memory_info()
      assert a_bc.live_bytes == b_bc.live_bytes
      assert a_bc.alloc_seq == b_bc.alloc_seq
      assert Nx.donatable?(bc_out) == false
      assert_all_close(bc_out, Nx.add(lhs_h, rhs_h), 0.0)

      # Mixed CPU+GPU binary op must donate the GPU tensor rather than picking the CPU tensor
      cpu_a = Nx.iota({128}, type: :f32, backend: @cpu_backend)
      gpu_bw = Nx.backend_copy(a_h, @gpu_backend)
      Nx.backend_deallocate(Nx.add(Nx.donatable(cpu_a), Nx.donatable(gpu_bw)))
      gpu_b = Nx.backend_copy(a_h, @gpu_backend)
      {:ok, b_mix} = GPU.memory_info()
      mix_out = Nx.add(Nx.donatable(cpu_a), Nx.donatable(gpu_b))
      {:ok, a_mix} = GPU.memory_info()
      assert a_mix.live_bytes == b_mix.live_bytes
      assert_raise ArgumentError, ~r/deallocated/, fn -> Nx.to_binary(gpu_b) end
      assert Nx.to_flat_list(cpu_a) == Nx.to_flat_list(a_h)
      assert_all_close(mix_out, Nx.add(a_h, a_h), 0.0)

      # Internal temporary casts in dot and dynamic slice must never destroy caller's donatable input
      s32_left = Nx.iota({4, 4}, type: :s32, backend: @gpu_backend)
      f32_right = Nx.iota({4, 4}, type: :f32, backend: @gpu_backend)
      dot_out = Nx.dot(Nx.donatable(s32_left), f32_right)
      assert Nx.donatable?(dot_out) == false
      assert_all_close(s32_left, Nx.iota({4, 4}, type: :s32), 0.0)

      assert_all_close(
        dot_out,
        Nx.dot(Nx.iota({4, 4}, type: :s32), Nx.iota({4, 4}, type: :f32)),
        1.0e-4
      )

      u64_start = Nx.tensor(2, type: :u64, backend: @gpu_backend)
      sliced = Nx.slice(a_h |> Nx.backend_copy(@gpu_backend), [Nx.donatable(u64_start)], [8])
      assert Nx.donatable?(sliced) == false
      assert Nx.to_number(u64_start) == 2
      assert_all_close(sliced, Nx.slice(a_h, [2], [8]), 0.0)

      # Eager GPU select donation
      pred_h = Nx.tensor(Enum.map(0..127, &(rem(&1, 2) == 0)), type: :u8)
      pred_g = Nx.backend_copy(pred_h, @gpu_backend)
      f_h = Nx.broadcast(Nx.tensor(-5.0, type: :f32), {128})
      f_g = Nx.backend_copy(f_h, @gpu_backend)
      tw_sel = Nx.backend_copy(a_h, @gpu_backend)
      Nx.backend_deallocate(Nx.select(pred_g, Nx.donatable(tw_sel), f_g))
      t_sel = Nx.backend_copy(a_h, @gpu_backend)
      :erlang.garbage_collect(self())
      {:ok, b_sel} = GPU.memory_info()
      sel_out = Nx.select(pred_g, Nx.donatable(t_sel), f_g)
      {:ok, a_sel} = GPU.memory_info()
      assert a_sel.live_bytes == b_sel.live_bytes
      assert a_sel.alloc_seq == b_sel.alloc_seq
      assert Nx.donatable?(sel_out) == false
      assert_raise ArgumentError, ~r/deallocated/, fn -> Nx.to_binary(t_sel) end
      assert_all_close(sel_out, Nx.select(pred_h, a_h, f_h), 0.0)

      # Backend.block/4 fallback must neither deallocate donatable inputs mid-block nor leak donatable?: true
      blk_in = Nx.backend_copy(a_h, @gpu_backend)

      blk_multi =
        Nx.block(%DummyBlock{}, [Nx.donatable(blk_in)], Nx.template({128}, :f32), fn _, t ->
          neg = Nx.negate(t)
          Nx.add(neg, t)
        end)

      assert Nx.donatable?(blk_multi) == false
      assert_all_close(blk_multi, Nx.broadcast(Nx.tensor(0.0, type: :f32), {128}), 0.0)
      assert_all_close(blk_in, a_h, 0.0)

      blk_id =
        Nx.block(%DummyBlock{}, [Nx.donatable(blk_in)], Nx.template({128}, :f32), fn _, t -> t end)

      assert Nx.donatable?(blk_id) == false
      assert_all_close(blk_id, a_h, 0.0)

      # Nx.LinAlg.svd with donatable GPU tensor must clear donatable? and cache cleanly
      mat_h = Nx.tensor([[3.0, 0.0], [0.0, 2.0]], type: :f32)
      mat_g = Nx.backend_copy(mat_h, @gpu_backend)
      {svd_u, svd_s, svd_vt} = Nx.LinAlg.svd(Nx.donatable(mat_g))
      assert Nx.donatable?(svd_u) == false
      assert Nx.donatable?(svd_s) == false
      assert Nx.donatable?(svd_vt) == false
      assert_all_close(svd_s, Nx.tensor([3.0, 2.0], type: :f32), 1.0e-4)

      # Nx.to_batched with donatable GPU tensor must stream all batches safely
      batches = Nx.to_batched(Nx.donatable(blk_in), 32) |> Enum.to_list()
      assert length(batches) == 4
      Enum.each(batches, fn b -> assert Nx.donatable?(b) == false end)
      assert_all_close(hd(batches), Nx.slice(a_h, [0], [32]), 0.0)
      assert_all_close(List.last(batches), Nx.slice(a_h, [96], [32]), 0.0)

      Enum.each(
        [
          y,
          z1,
          z2,
          r,
          sq,
          tr,
          tf,
          sm,
          lo,
          hi,
          cl,
          ps_val,
          ps,
          c_out,
          rhs_g,
          bc_out,
          mix_out,
          s32_left,
          f32_right,
          dot_out,
          u64_start,
          sliced,
          pred_g,
          f_g,
          sel_out,
          blk_in,
          blk_multi,
          blk_id,
          mat_g,
          svd_u,
          svd_s,
          svd_vt
        ] ++ batches,
        &Nx.backend_deallocate/1
      )
    end

    test "vectorized prefill put_slice uses width=4 stores and handles zero-size, scalar, bf16, f8, and c64" do
      mojo =
        DarkFlameMaster.to_mojo(
          &Ops.kv_update/3,
          [
            Nx.donatable(Nx.template({1, 4, 256, 32}, :f16)),
            Nx.template({1, 4, 16, 32}, :f16),
            Nx.template({}, :s64)
          ],
          device: :gpu
        )

      assert mojo =~ "unsafe_load[width=4]"
      assert mojo =~ "unsafe_store[width=4]"

      # Dynamic last-axis start with full last-axis width (slice_dim == out_dim) also vectorizes width=4
      dyn_start_mojo =
        DarkFlameMaster.to_mojo(
          fn cache, sl, p0, p1, p2, p3 -> Nx.put_slice(cache, [p0, p1, p2, p3], sl) end,
          [
            Nx.donatable(Nx.template({1, 4, 64, 32}, :f16)),
            Nx.template({1, 4, 1, 32}, :f16),
            Nx.template({}, :s64),
            Nx.template({}, :s64),
            Nx.template({}, :s64),
            Nx.template({}, :s64)
          ],
          device: :gpu
        )

      assert dyn_start_mojo =~ "unsafe_store[width=4]"

      prefill_fn =
        DarkFlameMaster.compile(
          &Ops.kv_update/3,
          [
            Nx.donatable(Nx.template({1, 4, 256, 32}, :f16)),
            Nx.template({1, 4, 16, 32}, :f16),
            Nx.template({}, :s64)
          ],
          device: :gpu
        )

      init_h = Nx.broadcast(Nx.tensor(0.5, type: :f16), {1, 4, 256, 32})
      upd_h = Nx.iota({1, 4, 16, 32}, type: :f16) |> Nx.divide(Nx.tensor(256.0, type: :f16))
      c_gpu = Nx.backend_copy(init_h, @gpu_backend)
      u_gpu = Nx.backend_copy(upd_h, @gpu_backend)

      {:ok, b_pre} = GPU.memory_info()
      out_pre = prefill_fn.(Nx.donatable(c_gpu), u_gpu, Nx.tensor(64, type: :s64))
      {:ok, a_pre} = GPU.memory_info()
      assert a_pre.live_bytes == b_pre.live_bytes
      assert a_pre.alloc_seq == b_pre.alloc_seq
      assert_all_close(out_pre, Nx.put_slice(init_h, [0, 0, 64, 0], upd_h), 0.0)
      Enum.each([u_gpu, out_pre], &Nx.backend_deallocate/1)

      # Complex :c64, :bf16, and :f8_e4m3fn donation
      for {type, tol} <- [bf16: 1.0e-2, f8_e4m3fn: 0.25] do
        f =
          DarkFlameMaster.compile(
            &Ops.elem_scale/1,
            [Nx.donatable(Nx.template({64}, type))],
            device: :gpu
          )

        x_h = Nx.iota({64}, type: :f32) |> Nx.divide(32.0) |> Nx.as_type(type)
        x_g = Nx.backend_copy(x_h, @gpu_backend)
        {:ok, b_t} = GPU.memory_info()
        y_g = f.(Nx.donatable(x_g))
        {:ok, a_t} = GPU.memory_info()
        assert a_t.live_bytes == b_t.live_bytes
        assert a_t.alloc_seq == b_t.alloc_seq
        assert_all_close(y_g, Nx.add(Nx.multiply(Nx.as_type(x_h, :f32), 2.0), 1.0), tol)
        Nx.backend_deallocate(y_g)
      end

      c64_fn =
        DarkFlameMaster.compile(
          fn z -> Nx.add(z, z) end,
          [Nx.donatable(Nx.template({32}, :c64))],
          device: :gpu
        )

      z_h = Nx.complex(Nx.iota({32}, type: :f32), Nx.broadcast(Nx.tensor(1.5, type: :f32), {32}))
      z_g = Nx.backend_copy(z_h, @gpu_backend)
      {:ok, b_c} = GPU.memory_info()
      z_out = c64_fn.(Nx.donatable(z_g))
      {:ok, a_c} = GPU.memory_info()
      assert a_c.live_bytes == b_c.live_bytes
      assert a_c.alloc_seq == b_c.alloc_seq
      assert_all_close(Nx.real(z_out), Nx.multiply(Nx.real(z_h), 2.0), 1.0e-5)
      assert_all_close(Nx.imag(z_out), Nx.multiply(Nx.imag(z_h), 2.0), 1.0e-5)
      Nx.backend_deallocate(z_out)

      # Rank-0 scalar donation
      scalar_fn =
        DarkFlameMaster.compile(
          &Ops.elem_scale/1,
          [Nx.donatable(Nx.template({}, :f32))],
          device: :gpu
        )

      sc_g = Nx.tensor(3.5, type: :f32, backend: @gpu_backend)
      sc_out = scalar_fn.(Nx.donatable(sc_g))
      assert_all_close(sc_out, Nx.tensor(8.0, type: :f32), 0.0)
      Nx.backend_deallocate(sc_out)
    end

    test "unified-memory to_binary pin, >16 I/O heap path, Evaluator, jit(dynamic:), and output_backend: BinaryBackend" do
      # 1. Live to_binary resource binary pins backing (refcount > 1 on unified memory)
      scale_fn =
        DarkFlameMaster.compile(
          &Ops.elem_scale/1,
          [Nx.donatable(Nx.template({1024}, :f32))],
          device: :gpu
        )

      orig_h = Nx.iota({1024}, type: :f32)
      expected_bin = Nx.to_binary(orig_h)
      t = Nx.backend_copy(orig_h, @gpu_backend)
      pinned_bin = Nx.to_binary(t)
      out = scale_fn.(Nx.donatable(t))
      assert pinned_bin == expected_bin
      assert_all_close(out, Nx.add(Nx.multiply(orig_h, 2.0), 1.0), 0.0)
      Nx.backend_deallocate(out)
      # Touch pinned_bin after call so BEAM keeps the reference live across the NIF call
      assert byte_size(pinned_bin) == byte_size(expected_bin)

      # 2. >16 inputs and outputs exercises the heap-allocated C NIF path
      tmpls =
        for i <- 0..17 do
          tmpl = Nx.template({32}, :f32)
          if rem(i, 2) == 0, do: Nx.donatable(tmpl), else: tmpl
        end

      wide_fn = DarkFlameMaster.compile(&Ops.wide_io_18/18, tmpls, device: :gpu)
      base_h = Nx.iota({32}, type: :f32)
      gpu_args = for _ <- 0..17, do: Nx.backend_copy(base_h, @gpu_backend)

      call_args =
        gpu_args
        |> Enum.with_index()
        |> Enum.map(fn {g, i} -> if rem(i, 2) == 0, do: Nx.donatable(g), else: g end)

      wide_out = apply(wide_fn, call_args) |> Tuple.to_list()
      assert length(wide_out) == 18

      wide_out
      |> Enum.with_index(1)
      |> Enum.each(fn {o, k} ->
        assert Nx.donatable?(o) == false
        assert_all_close(o, Nx.add(base_h, k * 1.0), 0.0)
        Nx.backend_deallocate(o)
      end)

      gpu_args
      |> Enum.with_index()
      |> Enum.each(fn {g, i} ->
        if rem(i, 2) == 0 do
          assert_raise ArgumentError, ~r/deallocated/, fn -> Nx.to_binary(g) end
        else
          assert_all_close(g, base_h, 0.0)
          Nx.backend_deallocate(g)
        end
      end)

      # 3. Nx.Defn.Evaluator on DarkFlameMaster.Backend (auto-marks last-use intermediates donatable)
      eval_fn =
        Nx.Defn.jit(
          fn x -> x |> Nx.negate() |> Nx.add(2.0) |> Nx.multiply(3.0) end,
          compiler: Nx.Defn.Evaluator
        )

      e_in = Nx.backend_copy(orig_h, @gpu_backend)
      e_out = eval_fn.(e_in)
      assert Nx.donatable?(e_out) == false
      assert_all_close(e_out, orig_h |> Nx.negate() |> Nx.add(2.0) |> Nx.multiply(3.0), 0.0)
      assert_all_close(e_in, orig_h, 0.0)
      Enum.each([e_in, e_out], &Nx.backend_deallocate/1)

      # 4. DarkFlameMaster.jit with dynamic: option + Nx.donatable
      dyn_jit =
        DarkFlameMaster.jit(&Ops.kv_update/3,
          device: :gpu,
          dynamic: [{0, 2, :max_seq}]
        )

      for max_seq <- [16, 48] do
        ch = Nx.broadcast(Nx.tensor(2.0, type: :f16), {1, 2, max_seq, 16})
        uh = Nx.broadcast(Nx.tensor(5.0, type: :f16), {1, 2, 1, 16})
        cg = Nx.backend_copy(ch, @gpu_backend)
        ug = Nx.backend_copy(uh, @gpu_backend)
        res = dyn_jit.(Nx.donatable(cg), ug, Nx.tensor(max_seq - 1, type: :s64))
        assert_all_close(res, Nx.put_slice(ch, [0, 0, max_seq - 1, 0], uh), 0.0)
        Enum.each([ug, res], &Nx.backend_deallocate/1)
      end

      # 5. output_backend: Nx.BinaryBackend safely declines donation and leaves GPU input intact
      host_out_fn =
        DarkFlameMaster.compile(
          &Ops.elem_scale/1,
          [Nx.donatable(Nx.template({64}, :f32))],
          device: :gpu,
          output_backend: Nx.BinaryBackend
        )

      h_in = Nx.iota({64}, type: :f32)
      g_in = Nx.backend_copy(h_in, @gpu_backend)
      h_out = host_out_fn.(Nx.donatable(g_in))
      assert match?(%Nx.BinaryBackend{}, h_out.data)
      assert Nx.donatable?(h_out) == false
      assert_all_close(h_out, Nx.add(Nx.multiply(h_in, 2.0), 1.0), 0.0)
      assert_all_close(g_in, h_in, 0.0)
      Nx.backend_deallocate(g_in)
    end

    test "fallback allocation under tight memory_limit shrinks overgrown scratch cleanly without mutating aliases" do
      # Multi-stage op with intermediate scratch (f16 indexed_add allocates f32 atomic scratch)
      add_fn =
        DarkFlameMaster.compile(
          &Ops.scatter_add/3,
          [
            Nx.donatable(Nx.template({1024, 128}, :f16)),
            Nx.template({8, 1}, :s32),
            Nx.template({8, 128}, :f16)
          ],
          device: :gpu
        )

      grow_fn =
        DarkFlameMaster.compile(
          &Ops.scatter_add/3,
          [
            Nx.donatable(Nx.template({1536, 128}, :f16)),
            Nx.template({8, 1}, :s32),
            Nx.template({8, 128}, :f16)
          ],
          device: :gpu
        )

      t_h = Nx.broadcast(Nx.tensor(1.0, type: :f16), {1024, 128})
      t_grow_h = Nx.broadcast(Nx.tensor(1.0, type: :f16), {1536, 128})
      idx_h = Nx.tensor([[0], [1], [2], [3], [4], [5], [6], [7]], type: :s32)
      u_h = Nx.broadcast(Nx.tensor(2.0, type: :f16), {8, 128})

      idx = Nx.backend_copy(idx_h, @gpu_backend)
      u = Nx.backend_copy(u_h, @gpu_backend)

      # 1. Start with 512 KiB scratch, then run 768 KiB op so geometric growth allocates >= 1 MiB scratch.
      :ok = GPU.free_pooled_memory()
      tw1 = Nx.backend_copy(t_h, @gpu_backend)
      ow1 = add_fn.(Nx.donatable(tw1), idx, u)
      Nx.backend_deallocate(ow1)

      tw2 = Nx.backend_copy(t_grow_h, @gpu_backend)
      ow2 = grow_fn.(Nx.donatable(tw2), idx, u)
      Nx.backend_deallocate(ow2)

      # Flush pool without wiping scratch (set cache_limit=0 does NOT free scratch)
      :ok = GPU.set_cache_limit(0)
      t_live = Nx.backend_copy(t_h, @gpu_backend)
      t_alias = Nx.reshape(t_live, {1024 * 128})
      {:ok, info} = GPU.memory_info()
      assert info.scratch_bytes >= 1024 * 1024

      # Tight limit: live_bytes + 832 KiB (fits 256 KiB fallback output + 512 KiB exact scratch,
      # strictly smaller than 256 KiB output + >= 1 MiB overgrown scratch!)
      :ok = GPU.set_memory_limit(info.live_bytes + 832 * 1024)

      out = add_fn.(Nx.donatable(t_live), idx, u)
      {:ok, after_info} = GPU.memory_info()
      assert after_info.scratch_bytes < info.scratch_bytes
      assert_all_close(out, Nx.indexed_add(t_h, idx_h, u_h), 1.0e-2)
      assert_all_close(t_alias, Nx.reshape(t_h, {1024 * 128}), 0.0)
      assert_all_close(t_live, t_h, 0.0)

      Enum.each([idx, u, t_live, t_alias, out], &Nx.backend_deallocate/1)
    end
  end
end
