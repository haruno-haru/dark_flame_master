defmodule DarkFlameMaster.CudaGraphTest do
  use ExUnit.Case, async: false

  import Nx.Defn

  alias DarkFlameMaster.{Codegen, Donation, Dynamic, GPU, Quantization}

  @gpu_backend {DarkFlameMaster.Backend, device: :gpu}

  defnp single_add(x, y) do
    Nx.add(x, y)
  end

  defnp multi_op_chain(x, w1, w2, scale) do
    rms = Nx.rsqrt(Nx.add(Nx.mean(Nx.multiply(x, x), axes: [-1], keep_axes: true), 1.0e-5))
    h0 = Nx.multiply(Nx.multiply(x, rms), scale)
    h1 = Nx.dot(h0, w1)
    h2 = Nx.multiply(h1, Nx.sigmoid(h1))
    h3 = Nx.dot(h2, w2)
    Nx.add(x, h3)
  end

  defnp env_killswitch_chain(x, w1, w2, scale) do
    rms = Nx.rsqrt(Nx.add(Nx.mean(Nx.multiply(x, x), axes: [-1], keep_axes: true), 1.0e-5))
    h0 = Nx.multiply(Nx.multiply(x, rms), scale)
    h1 = Nx.dot(h0, w1)
    h2 = Nx.multiply(h1, Nx.sigmoid(h1))
    h3 = Nx.dot(h2, w2)
    rms2 = Nx.rsqrt(Nx.add(Nx.mean(Nx.multiply(h3, h3), axes: [-1], keep_axes: true), 1.0e-5))
    Nx.add(Nx.multiply(x, 0.5), Nx.multiply(h3, rms2))
  end

  defnp pure_multi_stage_chain(x, s1, s2) do
    rms1 = Nx.rsqrt(Nx.add(Nx.mean(Nx.multiply(x, x), axes: [-1], keep_axes: true), 1.0e-5))
    h1 = Nx.multiply(Nx.multiply(x, rms1), s1)
    h2 = Nx.multiply(h1, Nx.sigmoid(h1))
    rms2 = Nx.rsqrt(Nx.add(Nx.mean(Nx.multiply(h2, h2), axes: [-1], keep_axes: true), 1.0e-5))
    Nx.add(x, Nx.multiply(Nx.multiply(h2, rms2), s2))
  end

  defnp donated_accum_step(acc, delta, w) do
    rms = Nx.rsqrt(Nx.add(Nx.mean(Nx.multiply(acc, acc), axes: [-1], keep_axes: true), 1.0e-5))
    h0 = Nx.multiply(acc, rms)
    h1 = Nx.dot(h0, w)
    h2 = Nx.add(Nx.multiply(h1, 0.01), delta)
    rms2 = Nx.rsqrt(Nx.add(Nx.mean(Nx.multiply(h2, h2), axes: [-1], keep_axes: true), 1.0e-5))
    Nx.add(acc, Nx.multiply(h2, rms2))
  end

  defnp ping_pong_step(src, w, bias) do
    rms = Nx.rsqrt(Nx.add(Nx.mean(Nx.multiply(src, src), axes: [-1], keep_axes: true), 1.0e-5))
    h0 = Nx.multiply(src, rms)
    h = Nx.dot(h0, w)
    h2 = Nx.add(h, bias)
    Nx.tanh(h2)
  end

  defnp dynamic_mlp(x, w1, w2) do
    h = Nx.dot(x, w1)
    h2 = Nx.multiply(h, Nx.sigmoid(h))
    Nx.dot(h2, w2)
  end

  defnp cond_graph(pred, x, w) do
    if Nx.greater(pred, 0) do
      Nx.add(Nx.dot(x, w), 1.0)
    else
      Nx.subtract(Nx.dot(x, w), 1.0)
    end
  end

  defnp while_graph(x, w) do
    {i, acc, _w} =
      while {i = 0, acc = x, w}, i < 2 do
        {i + 1, Nx.add(Nx.dot(acc, w), 0.1), w}
      end

    {i, acc}
  end

  defnp softmax_last(x) do
    m = Nx.reduce_max(x, axes: [-1], keep_axes: true)
    e = Nx.exp(Nx.subtract(x, m))
    Nx.divide(e, Nx.sum(e, axes: [-1], keep_axes: true))
  end

  defnp transformer_decode_block(
          x,
          rms_w1,
          rms_w2,
          wq,
          wk,
          wv,
          wo,
          w_gate,
          w_up,
          w_down,
          k_cache,
          v_cache,
          pos,
          kv_mask,
          cos_t,
          sin_t
        ) do
    x_f32 = Nx.as_type(x, :f32)

    inv1 =
      Nx.rsqrt(Nx.add(Nx.mean(Nx.multiply(x_f32, x_f32), axes: [-1], keep_axes: true), 1.0e-5))

    h_norm = Nx.multiply(Nx.as_type(Nx.multiply(x_f32, inv1), :f16), rms_w1)

    q_flat = Quantization.matmul(h_norm, wq)
    k_flat = Quantization.matmul(h_norm, wk)
    v_flat = Quantization.matmul(h_norm, wv)

    q = Nx.reshape(q_flat, {1, 4, 1, 64})
    k = Nx.reshape(k_flat, {1, 2, 1, 64})
    v = Nx.reshape(v_flat, {1, 2, 1, 64})

    q1 = Nx.slice_along_axis(q, 0, 32, axis: 3)
    q2 = Nx.slice_along_axis(q, 32, 32, axis: 3)

    q_rot =
      Nx.concatenate(
        [
          Nx.subtract(Nx.multiply(q1, cos_t), Nx.multiply(q2, sin_t)),
          Nx.add(Nx.multiply(q2, cos_t), Nx.multiply(q1, sin_t))
        ],
        axis: 3
      )

    k1 = Nx.slice_along_axis(k, 0, 32, axis: 3)
    k2 = Nx.slice_along_axis(k, 32, 32, axis: 3)

    k_rot =
      Nx.concatenate(
        [
          Nx.subtract(Nx.multiply(k1, cos_t), Nx.multiply(k2, sin_t)),
          Nx.add(Nx.multiply(k2, cos_t), Nx.multiply(k1, sin_t))
        ],
        axis: 3
      )

    k_cache_new = Nx.put_slice(k_cache, [0, 0, pos, 0], k_rot)
    v_cache_new = Nx.put_slice(v_cache, [0, 0, pos, 0], v)

    q5 = Nx.reshape(q_rot, {1, 2, 2, 1, 64})
    scale = Nx.rsqrt(Nx.as_type(64, :f16))
    scores = Nx.multiply(Nx.dot(q5, [4], [0, 1], k_cache_new, [3], [0, 1]), scale)
    fill = Nx.Constants.neg_infinity(:f16)
    masked = Nx.select(Nx.broadcast(kv_mask, Nx.shape(scores)), scores, fill)
    probs = softmax_last(masked)
    attn = Nx.dot(probs, [4], [0, 1], v_cache_new, [2], [0, 1]) |> Nx.reshape({1, 256})

    h_attn = Nx.add(x, Quantization.matmul(attn, wo))

    h_f32 = Nx.as_type(h_attn, :f32)

    inv2 =
      Nx.rsqrt(Nx.add(Nx.mean(Nx.multiply(h_f32, h_f32), axes: [-1], keep_axes: true), 1.0e-5))

    h_norm2 = Nx.multiply(Nx.as_type(Nx.multiply(h_f32, inv2), :f16), rms_w2)

    gate = Quantization.matmul(h_norm2, w_gate)
    up = Quantization.matmul(h_norm2, w_up)
    swiglu = Nx.multiply(Nx.multiply(gate, Nx.sigmoid(gate)), up)
    out = Nx.add(h_attn, Quantization.matmul(swiglu, w_down))

    {out, k_cache_new, v_cache_new}
  end

  defp to_gpu(t), do: Nx.backend_transfer(t, @gpu_backend)

  defp rand_tensor(seed, shape, type, std \\ 0.2) do
    key = Nx.Random.key(seed)
    {t, _} = Nx.Random.normal(key, 0.0, std, shape: shape, type: :f32)
    Nx.as_type(t, type)
  end

  defp max_abs_diff(a, b) do
    af = a |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    bf = b |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    Nx.subtract(af, bf) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
  end

  defp assert_bit_exact(a, b) do
    ab = a |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()
    bb = b |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()
    assert ab == bb, "expected bit-identical binary outputs (max_abs_diff=#{max_abs_diff(a, b)})"
  end

  describe "CUDA Graph codegen eligibility and option handling" do
    test "emits DeviceGraph capture wrapper only for eligible multi-launch CUDA graphs" do
      x = Nx.template({16, 64}, :f32)
      w = Nx.template({64, 64}, :f32)
      s = Nx.template({64}, :f32)

      g_chain = DarkFlameMaster.to_graph(&multi_op_chain/4, [x, w, w, s], device: :gpu)

      src_cuda =
        Codegen.GPU.generate(g_chain,
          target_accelerator: "sm_120",
          apple_metal4_mma: false
        )

      assert src_cuda =~ "struct _DfmCgCache(Movable):"
      assert src_cuda =~ "var enabled: Atomic[Int32]"
      assert src_cuda =~ ~s[getenv("DFM_CUDA_GRAPH", "1").strip().lower()]
      assert src_cuda =~ ~s[getenv("DFM_CUDA_GRAPH_CACHE_SIZE", "").strip()]
      assert src_cuda =~ ~s[getenv("DFM_CUDA_GRAPH_STATS", "0").strip().lower()]
      assert src_cuda =~ "DeviceGraph.create(ctx[], _dfm_cg_build)"
      assert src_cuda =~ "def _dfm_gpu_exec_body("
      assert src_cuda =~ "def record_failure(mut self):"
      assert src_cuda =~ "self.enabled.store(Int32(0))"
      refute src_cuda =~ "var slot_0:"
      refute src_cuda =~ "var seen_0:"

      # Verify runtime cache size default (128), clamping [4, 256], 1x admission ring, and disabled-path zero-alloc
      assert src_cuda =~ "var _cap = 128"
      assert src_cuda =~ "var _seen_cap = _cap\n"
      assert src_cuda =~ "self.seen_capacity = _seen_cap"
      refute src_cuda =~ "_cap * 2"
      assert src_cuda =~ "if _en == Int32(0):"

      assert src_cuda =~
               "if _cap < 4:\n            _cap = 4\n        elif _cap > 256:\n            _cap = 256"

      assert src_cuda =~ "var _seen_p = alloc(Layout[UInt64](length=_seen_cap)).unsafe_leak()"
      assert src_cuda =~ "var _hashes_p = alloc(Layout[UInt64](length=_cap)).unsafe_leak()"
      assert src_cuda =~ "var _slots_p = alloc(Layout[_DfmCgSlot](length=_cap)).unsafe_leak()"
      assert src_cuda =~ "def admit_hash(mut self, key_hash: UInt64, count_reject: Bool) -> Bool:"

      assert src_cuda =~
               "for _i in range(self.seen_capacity):\n            if seen_p[unsafe_offset=_i] == key_hash:"

      # Verify same-context-only LRU eviction guard and safe bypass when no victim matches ctx_addr
      assert src_cuda =~ "def pick_victim(self, ctx_addr: UInt64) -> Int:"
      assert src_cuda =~ "if sp[unsafe_offset=_i].ctx_addr == ctx_addr:"
      assert src_cuda =~ "var vic = -1"

      # Verify telemetry counters and stats reporting helper
      for field <- [
            "var hits: Int64",
            "var misses: Int64",
            "var admit_rejects: Int64",
            "var captures: Int64",
            "var evictions: Int64",
            "var no_victim: Int64",
            "var failures: Int64",
            "var lock_contended: Atomic[Int64]",
            "def print_stats(self):",
            "\" no_victim=\","
          ] do
        assert src_cuda =~ field
      end

      assert src_cuda =~ "_cg[].no_victim += Int64(1)"

      # Verify atomic enabled is re-checked under lock and pick_victim(ctx_addr) guards capture
      assert length(String.split(src_cuda, "if _cg[].enabled.load() != Int32(0):")) == 3

      assert Regex.match?(
               ~r/var _vic = _cg\[\]\.pick_victim\(ctx_addr\)\n\s+if _vic >= 0:/,
               src_cuda
             )

      assert Regex.match?(
               ~r/ctx\[\]\.synchronize\(\)\n\s+var _cap_ok = False\n\s+try:\n\s+var _g = DeviceGraph\.create\(ctx\[\], _dfm_cg_build\)\n\s+_cg\[\]\.store_and_replay\(_vic, _g\^, _cg_hash, ctx_addr/,
               src_cuda
             )

      # Verify store_and_replay publishes valid = True and hash only after replay() succeeds
      assert Regex.match?(
               ~r/sp\[unsafe_offset=vic\]\.graph\.value\(\)\.replay\(\)\n\s+except e:\n\s+sp\[unsafe_offset=vic\]\.graph = None\n\s+raise e\^\n\s+hp\[unsafe_offset=vic\] = key_hash\n\s+sp\[unsafe_offset=vic\]\.valid = True\n\s+self\.captures \+= Int64\(1\)/,
               src_cuda
             )

      src_disabled =
        Codegen.GPU.generate(g_chain,
          target_accelerator: "sm_120",
          apple_metal4_mma: false,
          cuda_graph: false
        )

      refute src_disabled =~ "_DfmCgCache"
      refute src_disabled =~ "DeviceGraph"

      src_metal =
        Codegen.GPU.generate(g_chain,
          target_accelerator: "apple-m5-metal4",
          apple_metal4_mma: true
        )

      refute src_metal =~ "_DfmCgCache"
      refute src_metal =~ "DeviceGraph"

      g_single = DarkFlameMaster.to_graph(&single_add/2, [x, x], device: :gpu)

      src_single =
        Codegen.GPU.generate(g_single,
          target_accelerator: "sm_120",
          apple_metal4_mma: false
        )

      refute src_single =~ "_DfmCgCache"

      g_cond =
        DarkFlameMaster.to_graph(&cond_graph/3, [Nx.template({}, :s32), x, w], device: :gpu)

      src_cond =
        Codegen.GPU.generate(g_cond, target_accelerator: "sm_120", apple_metal4_mma: false)

      refute src_cond =~ "_DfmCgCache"

      g_while = DarkFlameMaster.to_graph(&while_graph/2, [x, w], device: :gpu)

      src_while =
        Codegen.GPU.generate(g_while, target_accelerator: "sm_120", apple_metal4_mma: false)

      refute src_while =~ "_DfmCgCache"

      # Verify donated test graphs are both genuinely CUDA-Graph-eligible and slot-0 donated
      x_don = Nx.donatable(Nx.template({16, 64}, :f32))
      w1_t = Nx.template({64, 128}, :f32)
      w2_t = Nx.template({128, 64}, :f32)

      for {fun, args} <- [
            {&donated_accum_step/3, [x_don, Nx.template({16, 64}, :f32), w]},
            {&ping_pong_step/3, [x_don, w, s]},
            {&env_killswitch_chain/4, [x_don, w1_t, w2_t, s]}
          ] do
        g_don = DarkFlameMaster.to_graph(fun, args, device: :gpu)
        assert Donation.plan(g_don) == [0]

        src_don =
          Codegen.GPU.generate(g_don, target_accelerator: "sm_120", apple_metal4_mma: false)

        assert src_don =~ "_DfmCgCache"
      end

      assert_raise ArgumentError, ~r/invalid :cuda_graph option/, fn ->
        Dynamic.normalize_opts!(device: :gpu, cuda_graph: :yes)
      end
    end

    test "1x admission ring eliminates round-robin thrashing when working set exceeds capacity" do
      # Mirrors _DfmCgCache (try_replay, admit_hash, pick_victim, store_and_replay)
      # with default cap = 128 and seen_capacity = 128 across 20 round-robin passes.
      sim_round_robin = fn cap, seen_cap, n_keys, passes ->
        init = %{
          slots: %{},
          seen: :array.new(seen_cap, default: nil),
          seen_next: 0,
          tick: 0,
          hits: 0,
          misses: 0,
          admit_rejects: 0,
          captures: 0,
          evictions: 0
        }

        keys = for _pass <- 1..passes, k <- 1..n_keys, do: k

        Enum.reduce(keys, init, fn key, st ->
          case Map.fetch(st.slots, key) do
            {:ok, _lu} ->
              tick = st.tick + 1
              %{st | tick: tick, hits: st.hits + 1, slots: Map.put(st.slots, key, tick)}

            :error ->
              st = %{st | misses: st.misses + 1}

              admitted? =
                Enum.any?(0..(seen_cap - 1), fn i -> :array.get(i, st.seen) == key end)

              if admitted? do
                tick = st.tick + 1

                {slots, evictions} =
                  if map_size(st.slots) < cap do
                    {Map.put(st.slots, key, tick), st.evictions}
                  else
                    {victim_key, _} = Enum.min_by(st.slots, fn {_k, lu} -> lu end)
                    {st.slots |> Map.delete(victim_key) |> Map.put(key, tick), st.evictions + 1}
                  end

                %{
                  st
                  | tick: tick,
                    slots: slots,
                    captures: st.captures + 1,
                    evictions: evictions
                }
              else
                seen = :array.set(st.seen_next, key, st.seen)
                seen_next = rem(st.seen_next + 1, seen_cap)
                %{st | seen: seen, seen_next: seen_next, admit_rejects: st.admit_rejects + 1}
              end
          end
        end)
      end

      # N == cap (128): pass 1 populates seen ring, pass 2 captures all 128, passes 3..20 hit 100%
      fit = sim_round_robin.(128, 128, 128, 20)
      assert fit.captures == 128
      assert fit.evictions == 0
      assert fit.hits == 18 * 128

      # N > cap (129 and 160): with seen_capacity == cap, keys rotate out of seen before repeating,
      # proving 0 captures, 0 evictions, and 0 sync/capture thrashing.
      for n_keys <- [129, 160, 256] do
        over = sim_round_robin.(128, 128, n_keys, 20)
        assert over.captures == 0, "expected 0 thrash captures for N=#{n_keys}"
        assert over.evictions == 0, "expected 0 thrash evictions for N=#{n_keys}"
        assert over.hits == 0
        assert over.admit_rejects == 20 * n_keys
      end
    end

    test "emits scaled indexed CUDA Graph cache for NVIDIA targets and skips AMD/Apple targets" do
      x = Nx.template({16, 64}, :f32)
      w = Nx.template({64, 64}, :f32)
      s = Nx.template({64}, :f32)
      g_chain = DarkFlameMaster.to_graph(&multi_op_chain/4, [x, w, w, s], device: :gpu)

      for accel <- [
            "sm_80",
            "nvidia:sm_90a",
            "nvidia:sm_103a",
            "nvidia:sm_120a",
            "nvidia:sm_121a"
          ] do
        src = Codegen.GPU.generate(g_chain, target_accelerator: accel, mojo_path: :disabled)
        assert src =~ "struct _DfmCgCache(Movable):"
        assert src =~ "self.capacity = _cap"
        assert src =~ "def pick_victim(self, ctx_addr: UInt64) -> Int:"
        assert src =~ "def print_stats(self):"
        assert src =~ "self.slots_addr != 0:"
        assert src =~ "sp.unsafe_offset(_i).unsafe_deinit_pointee()"
      end

      for accel <- ["amd:gfx942", "amd:gfx1100", "apple:m1", "apple:m5-metal4"] do
        src = Codegen.GPU.generate(g_chain, target_accelerator: accel, mojo_path: :disabled)
        refute src =~ "_DfmCgCache"
        refute src =~ "DeviceGraph"
      end

      # Dynamic dimensions and scalar-only inputs are hashed and compared under the indexed cache
      dyn_x = DarkFlameMaster.dyn({:m, 64}, :f32)
      g_dyn = DarkFlameMaster.to_graph(&dynamic_mlp/3, [dyn_x, w, w], device: :gpu)

      src_dyn =
        Codegen.GPU.generate(g_dyn, target_accelerator: "nvidia:sm_103a", mojo_path: :disabled)

      assert src_dyn =~ "dims_ptr[unsafe_offset=_d]"
      assert src_dyn =~ "def compute_hash("
      assert src_dyn =~ "def admit_hash(mut self, key_hash: UInt64, count_reject: Bool) -> Bool:"
    end
  end

  describe "CUDA Graph execution parity, caching, eviction, and concurrency" do
    @tag :gpu
    test "multi-stage chain matches cuda_graph: false and DFM_CUDA_GRAPH=0 bit-for-bit" do
      w1 = rand_tensor(101, {64, 128}, :f32) |> to_gpu()
      w2 = rand_tensor(102, {128, 64}, :f32) |> to_gpu()
      sc = rand_tensor(103, {64}, :f32, 0.5) |> to_gpu()

      # Strict IEEE f32 guarantees identical algorithms under capture and eager across all SM gens
      f_cg =
        DarkFlameMaster.jit(&multi_op_chain/4,
          device: :gpu,
          cuda_graph: true,
          allow_tf32: false
        )

      f_eager =
        DarkFlameMaster.jit(&multi_op_chain/4,
          device: :gpu,
          cuda_graph: false,
          allow_tf32: false
        )

      for step <- 1..8 do
        x = rand_tensor(200 + step, {16, 64}, :f32) |> to_gpu()
        out_cg = f_cg.(x, w1, w2, sc)
        out_eager = f_eager.(x, w1, w2, sc)
        assert_bit_exact(out_cg, out_eager)
      end

      # Default TF32 mode also executes accurately across eager and captured replay
      f_cg_tf32 = DarkFlameMaster.jit(&multi_op_chain/4, device: :gpu, cuda_graph: true)
      f_eager_tf32 = DarkFlameMaster.jit(&multi_op_chain/4, device: :gpu, cuda_graph: false)

      for step <- 1..5 do
        x = rand_tensor(220 + step, {16, 64}, :f32) |> to_gpu()
        out_cg = f_cg_tf32.(x, w1, w2, sc)
        out_eager = f_eager_tf32.(x, w1, w2, sc)
        assert max_abs_diff(out_cg, out_eager) <= 0.1
      end

      # Runtime DFM_CUDA_GRAPH kill-switch tested case-insensitively on fresh kernel loads
      prev = System.get_env("DFM_CUDA_GRAPH")
      x0_host = rand_tensor(250, {16, 64}, :f32)

      try do
        System.put_env("DFM_CUDA_GRAPH", "False")

        f_env0 =
          DarkFlameMaster.jit(&env_killswitch_chain/4,
            device: :gpu,
            cuda_graph: true,
            allow_tf32: false,
            force: true
          )

        acc0 = to_gpu(x0_host)

        acc0_final =
          Enum.reduce(1..4, acc0, fn _, acc ->
            {:ok, b_info} = GPU.memory_info()
            next = f_env0.(Nx.donatable(acc), w1, w2, sc)
            {:ok, a_info} = GPU.memory_info()
            assert a_info.alloc_seq == b_info.alloc_seq
            next
          end)

        System.put_env("DFM_CUDA_GRAPH", "1")

        f_env1 =
          DarkFlameMaster.jit(&env_killswitch_chain/4,
            device: :gpu,
            cuda_graph: true,
            allow_tf32: false,
            force: true
          )

        acc1 = to_gpu(x0_host)

        acc1_final =
          Enum.reduce(1..4, acc1, fn _, acc ->
            {:ok, b_info} = GPU.memory_info()
            next = f_env1.(Nx.donatable(acc), w1, w2, sc)
            {:ok, a_info} = GPU.memory_info()
            assert a_info.alloc_seq == b_info.alloc_seq
            next
          end)

        assert_bit_exact(acc0_final, acc1_final)
      after
        if prev == nil,
          do: System.delete_env("DFM_CUDA_GRAPH"),
          else: System.put_env("DFM_CUDA_GRAPH", prev)
      end
    end

    @tag :gpu
    test "donated in-place loop achieves stable address reuse with exact bit parity" do
      w = rand_tensor(301, {64, 64}, :f32, 0.05) |> to_gpu()
      delta = rand_tensor(302, {16, 64}, :f32, 0.02) |> to_gpu()
      init = rand_tensor(303, {16, 64}, :f32, 0.1)

      f_cg =
        DarkFlameMaster.jit(&donated_accum_step/3,
          device: :gpu,
          cuda_graph: true,
          allow_tf32: false
        )

      f_eager =
        DarkFlameMaster.jit(&donated_accum_step/3,
          device: :gpu,
          cuda_graph: false,
          allow_tf32: false
        )

      acc_cg = to_gpu(init)
      acc_eager = to_gpu(init)

      {final_cg, final_eager} =
        Enum.reduce(1..12, {acc_cg, acc_eager}, fn _step, {a_cg, a_ea} ->
          {:ok, b_info} = GPU.memory_info()
          next_cg = f_cg.(Nx.donatable(a_cg), delta, w)
          {:ok, a_info} = GPU.memory_info()
          assert a_info.alloc_seq == b_info.alloc_seq
          next_ea = f_eager.(Nx.donatable(a_ea), delta, w)
          {next_cg, next_ea}
        end)

      assert_bit_exact(final_cg, final_eager)
    end

    @tag :gpu
    test "ping-pong double-buffered donation and LRU eviction match eager bit-for-bit" do
      w = rand_tensor(401, {64, 64}, :f32, 0.08) |> to_gpu()
      b = rand_tensor(402, {64}, :f32, 0.05) |> to_gpu()

      prev_cap = System.get_env("DFM_CUDA_GRAPH_CACHE_SIZE")
      System.put_env("DFM_CUDA_GRAPH_CACHE_SIZE", "4")

      try do
        f_cg =
          DarkFlameMaster.jit(&ping_pong_step/3,
            device: :gpu,
            cuda_graph: true,
            allow_tf32: false,
            force: true
          )

        f_eager =
          DarkFlameMaster.jit(&ping_pong_step/3,
            device: :gpu,
            cuda_graph: false,
            allow_tf32: false
          )

        a_init = rand_tensor(403, {8, 64}, :f32, 0.2)
        b_init = rand_tensor(404, {8, 64}, :f32, 0.2)

        a_cg = to_gpu(a_init)
        b_cg = to_gpu(b_init)
        a_ea = to_gpu(a_init)
        b_ea = to_gpu(b_init)

        {a_cg, b_cg, a_ea, b_ea} =
          Enum.reduce(1..10, {a_cg, b_cg, a_ea, b_ea}, fn step, {ac, bc, ae, be} ->
            if rem(step, 2) == 1 do
              {f_cg.(Nx.donatable(ac), w, b), bc, f_eager.(Nx.donatable(ae), w, b), be}
            else
              {ac, f_cg.(Nx.donatable(bc), w, b), ae, f_eager.(Nx.donatable(be), w, b)}
            end
          end)

        assert_bit_exact(a_cg, a_ea)
        assert_bit_exact(b_cg, b_ea)

        # Exercise 4-slot LRU capture, replay, and eviction across 6 simultaneously live buffers
        live_pairs =
          for i <- 1..6 do
            buf_init = rand_tensor(500 + i, {8, 64}, :f32, 0.2)
            {to_gpu(buf_init), to_gpu(buf_init)}
          end

        updated_pairs =
          Enum.map(live_pairs, fn {buf_cg, buf_ea} ->
            Enum.reduce(1..4, {buf_cg, buf_ea}, fn _, {bc, be} ->
              {:ok, b_info} = GPU.memory_info()
              next_cg = f_cg.(Nx.donatable(bc), w, b)
              {:ok, a_info} = GPU.memory_info()
              assert a_info.alloc_seq == b_info.alloc_seq
              {next_cg, f_eager.(Nx.donatable(be), w, b)}
            end)
          end)

        for {final_cg, final_ea} <- updated_pairs do
          assert_bit_exact(final_cg, final_ea)
        end

        # Exercise non-repeating unique-address streaming without cache thrashing
        distinct_inputs =
          for i <- 1..8 do
            rand_tensor(520 + i, {8, 64}, :f32, 0.2) |> to_gpu()
          end

        for x <- distinct_inputs do
          out_cg = f_cg.(x, w, b)
          out_ea = f_eager.(x, w, b)
          assert_bit_exact(out_cg, out_ea)
        end
      after
        if prev_cap == nil,
          do: System.delete_env("DFM_CUDA_GRAPH_CACHE_SIZE"),
          else: System.put_env("DFM_CUDA_GRAPH_CACHE_SIZE", prev_cap)
      end
    end

    @tag :gpu
    test "dynamic shapes key per dynamic dimension with exact bit parity" do
      w1 = rand_tensor(601, {64, 128}, :f32, 0.15) |> to_gpu()
      w2 = rand_tensor(602, {128, 64}, :f32, 0.15) |> to_gpu()

      dyn_x = DarkFlameMaster.dyn({:m, 64}, :f32)
      t_w1 = Nx.template({64, 128}, :f32)
      t_w2 = Nx.template({128, 64}, :f32)

      f_cg =
        DarkFlameMaster.compile(&dynamic_mlp/3, [dyn_x, t_w1, t_w2],
          device: :gpu,
          cuda_graph: true
        )

      f_eager =
        DarkFlameMaster.compile(&dynamic_mlp/3, [dyn_x, t_w1, t_w2],
          device: :gpu,
          cuda_graph: false
        )

      for {m, idx} <- Enum.with_index([8, 16, 24, 32, 48, 64, 16, 8, 32]) do
        x = rand_tensor(610 + idx, {m, 64}, :f32, 0.2) |> to_gpu()
        out_cg = f_cg.(x, w1, w2)
        out_ea = f_eager.(x, w1, w2)
        assert Nx.shape(out_cg) == {m, 64}
        assert_bit_exact(out_cg, out_ea)
      end
    end

    @tag :gpu
    test "transformer decode block with W4A16, RMSNorm, RoPE, donated KV cache, and FlashDecode matches eager bit-for-bit" do
      h = 256
      kv_h = 128
      inter = 512
      kv_cap = 128

      rms_w1 = rand_tensor(701, {h}, :f16, 0.5) |> to_gpu()
      rms_w2 = rand_tensor(702, {h}, :f16, 0.5) |> to_gpu()

      wq =
        rand_tensor(703, {h, h}, :f16, 0.15)
        |> Quantization.quantize(bits: 4, group_size: 64)
        |> to_gpu()

      wk =
        rand_tensor(704, {kv_h, h}, :f16, 0.15)
        |> Quantization.quantize(bits: 4, group_size: 64)
        |> to_gpu()

      wv =
        rand_tensor(705, {kv_h, h}, :f16, 0.15)
        |> Quantization.quantize(bits: 4, group_size: 64)
        |> to_gpu()

      wo =
        rand_tensor(706, {h, h}, :f16, 0.15)
        |> Quantization.quantize(bits: 4, group_size: 64)
        |> to_gpu()

      wg =
        rand_tensor(707, {inter, h}, :f16, 0.15)
        |> Quantization.quantize(bits: 4, group_size: 64)
        |> to_gpu()

      wu =
        rand_tensor(708, {inter, h}, :f16, 0.15)
        |> Quantization.quantize(bits: 4, group_size: 64)
        |> to_gpu()

      wd =
        rand_tensor(709, {h, inter}, :f16, 0.15)
        |> Quantization.quantize(bits: 4, group_size: 64)
        |> to_gpu()

      cos_t = rand_tensor(710, {1, 1, 1, 32}, :f16, 0.5) |> to_gpu()
      sin_t = rand_tensor(711, {1, 1, 1, 32}, :f16, 0.5) |> to_gpu()

      f_cg = DarkFlameMaster.jit(&transformer_decode_block/16, device: :gpu, cuda_graph: true)
      f_ea = DarkFlameMaster.jit(&transformer_decode_block/16, device: :gpu, cuda_graph: false)

      k_init = Nx.broadcast(Nx.tensor(0.0, type: :f16), {1, 2, kv_cap, 64})
      v_init = Nx.broadcast(Nx.tensor(0.0, type: :f16), {1, 2, kv_cap, 64})

      kc_cg = to_gpu(k_init)
      vc_cg = to_gpu(v_init)
      kc_ea = to_gpu(k_init)
      vc_ea = to_gpu(v_init)

      Enum.reduce(0..5, {kc_cg, vc_cg, kc_ea, vc_ea}, fn step, {k1, v1, k2, v2} ->
        x = rand_tensor(720 + step, {1, h}, :f16, 0.25) |> to_gpu()
        pos = Nx.tensor(step, type: :s32) |> to_gpu()

        mask =
          Nx.less_equal(Nx.iota({1, 1, 1, 1, kv_cap}), step)
          |> Nx.as_type(:u8)
          |> to_gpu()

        {out_cg, k1_next, v1_next} =
          f_cg.(
            x,
            rms_w1,
            rms_w2,
            wq,
            wk,
            wv,
            wo,
            wg,
            wu,
            wd,
            Nx.donatable(k1),
            Nx.donatable(v1),
            pos,
            mask,
            cos_t,
            sin_t
          )

        {out_ea, k2_next, v2_next} =
          f_ea.(
            x,
            rms_w1,
            rms_w2,
            wq,
            wk,
            wv,
            wo,
            wg,
            wu,
            wd,
            Nx.donatable(k2),
            Nx.donatable(v2),
            pos,
            mask,
            cos_t,
            sin_t
          )

        assert_bit_exact(out_cg, out_ea)
        assert_bit_exact(k1_next, k2_next)
        assert_bit_exact(v1_next, v2_next)
        {k1_next, v1_next, k2_next, v2_next}
      end)
    end

    @tag :gpu
    test "multi-stream concurrent execution sharing one compiled graph is race-free and bit-exact" do
      case GPU.max_streams(device_id: 0) do
        {:ok, n} when n >= 2 ->
          {:ok, cur_streams} = GPU.stream_count(device_id: 0)

          if cur_streams < 2 do
            {:ok, _ref, _idx} = GPU.create_stream(device_id: 0)
          end

          x_t = Nx.template({16, 64}, :f32)
          s1_t = Nx.template({64}, :f32)
          s2_t = Nx.template({64}, :f32)

          g = DarkFlameMaster.to_graph(&pure_multi_stage_chain/3, [x_t, s1_t, s2_t], device: :gpu)
          src = Codegen.GPU.generate(g, cuda_graph: true)
          scratch_bytes = Codegen.GPU.scratch_bytes(g)
          {:ok, kern} = GPU.compile_kernel(src, device_id: 0)

          s1 = rand_tensor(801, {64}, :f32, 0.5)
          s2 = rand_tensor(802, {64}, :f32, 0.5)

          {:ok, s1_buf} = GPU.from_binary(Nx.to_binary(s1), device_id: 0)
          {:ok, s2_buf} = GPU.from_binary(Nx.to_binary(s2), device_id: 0)

          f_ref = DarkFlameMaster.jit(&pure_multi_stage_chain/3, device: :gpu, cuda_graph: false)

          pairs =
            for i <- 1..8 do
              x = rand_tensor(810 + i, {16, 64}, :f32, 0.2)
              {:ok, x_buf} = GPU.from_binary(Nx.to_binary(x), device_id: 0)
              ref = f_ref.(to_gpu(x), to_gpu(s1), to_gpu(s2))
              {x_buf, ref}
            end

          out_bytes = 16 * 64 * 4

          try do
            tasks =
              for stream_id <- [0, 1] do
                Task.async(fn ->
                  for _iter <- 1..3, {x_buf, ref} <- pairs do
                    arg_tuple = {x_buf, s1_buf, s2_buf}
                    in_bufs = Enum.map(g.inputs, &elem(arg_tuple, &1.param_idx))

                    {:ok, [out_buf]} =
                      GPU.invoke(
                        kern.ctx,
                        kern.ref,
                        in_bufs,
                        [out_bytes],
                        scratch_bytes,
                        {},
                        :device,
                        [],
                        stream_id
                      )

                    {:ok, bin} = GPU.to_binary(out_buf)
                    :ok = GPU.deallocate(out_buf)
                    got = Nx.from_binary(bin, :f32) |> Nx.reshape({16, 64})
                    assert_bit_exact(got, ref)
                  end
                end)
              end

            Enum.each(tasks, &Task.await(&1, 60_000))
          after
            :ok = GPU.deallocate(s1_buf)
            :ok = GPU.deallocate(s2_buf)

            for {x_buf, _} <- pairs do
              :ok = GPU.deallocate(x_buf)
            end
          end

        _ ->
          :ok
      end
    end
  end
end
