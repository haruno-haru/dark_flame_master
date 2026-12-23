defmodule DarkFlameMaster.GpuMetalSlabFusionAndMmaTest do
  use ExUnit.Case, async: false

  import Nx.Defn

  alias DarkFlameMaster.{AOT, Backend, Codegen, Donation, GPU, Quantization, Toolchain}

  @gpu_backend {Backend, device: :gpu}

  defmodule Ops do
    @inv_sqrt_128 1.0 / :math.sqrt(128.0)

    defn slice_non_contiguous_2d(x) do
      Nx.slice(x, [0, 16], [2, 16]) |> Nx.multiply(2.0)
    end

    defn slice_clamped_start(x) do
      Nx.slice(x, [0, 99], [1, 16]) |> Nx.multiply(2.0)
    end

    defn rms_norm_rope(x, gamma, cos, sin) do
      sq_mean = Nx.sum(x * x, axes: [-1], keep_axes: true) / Nx.axis_size(x, -1)
      h = x * Nx.rsqrt(sq_mean + 1.0e-6) * gamma
      half = div(Nx.axis_size(h, -1), 2)
      x1 = Nx.slice_along_axis(h, 0, half, axis: -1)
      x2 = Nx.slice_along_axis(h, half, half, axis: -1)
      r1 = Nx.subtract(Nx.multiply(x1, cos), Nx.multiply(x2, sin))
      r2 = Nx.add(Nx.multiply(x2, cos), Nx.multiply(x1, sin))
      Nx.concatenate([r1, r2], axis: -1)
    end

    defn rope_put_slice_kv(x, gamma, cos, sin, cache, pos) do
      rot = rms_norm_rope(x, gamma, cos, sin)
      Nx.put_slice(cache, [0, pos, 0, 0], rot)
    end

    defn qkv_post_with_norm(qkv, q_gamma, k_gamma, cos, sin, k_cache, v_cache, pos) do
      q_raw = Nx.slice(qkv, [0, 0, 0], [1, 1, 512]) |> Nx.reshape({1, 1, 4, 128})
      k_raw = Nx.slice(qkv, [0, 0, 512], [1, 1, 256]) |> Nx.reshape({1, 1, 2, 128})
      v_raw = Nx.slice(qkv, [0, 0, 768], [1, 1, 256]) |> Nx.reshape({1, 1, 2, 128})

      q = rms_norm_rope(q_raw, q_gamma, cos, sin)
      k_rot = rms_norm_rope(k_raw, k_gamma, cos, sin)
      k_new = Nx.put_slice(k_cache, [0, pos, 0, 0], k_rot)
      v_new = Nx.put_slice(v_cache, [0, pos, 0, 0], v_raw)
      {q, k_new, v_new}
    end

    defn qkv_post_k_norm_only(qkv, k_gamma, cos, sin, k_cache, v_cache, pos) do
      q_raw = Nx.slice(qkv, [0, 0, 0], [1, 1, 512]) |> Nx.reshape({1, 1, 4, 128})
      k_raw = Nx.slice(qkv, [0, 0, 512], [1, 1, 256]) |> Nx.reshape({1, 1, 2, 128})
      v_raw = Nx.slice(qkv, [0, 0, 768], [1, 1, 256]) |> Nx.reshape({1, 1, 2, 128})

      q1 = Nx.slice_along_axis(q_raw, 0, 64, axis: -1)
      q2 = Nx.slice_along_axis(q_raw, 64, 64, axis: -1)
      q = Nx.concatenate([q1 * cos - q2 * sin, q2 * cos + q1 * sin], axis: -1)

      k_rot = rms_norm_rope(k_raw, k_gamma, cos, sin)
      k_new = Nx.put_slice(k_cache, [0, pos, 0, 0], k_rot)
      v_new = Nx.put_slice(v_cache, [0, pos, 0, 0], v_raw)
      {q, k_new, v_new}
    end

    defn flash_decode_masked(q, k_cache, v_cache, kv_mask) do
      # q: {1, 1, 4, 128}, k/v: {1, S, 2, 128}, kv_mask: {1, 1, 1, 1, S}
      q_bhsd = Nx.transpose(q, axes: [0, 2, 1, 3])
      k_bhsd = Nx.transpose(k_cache, axes: [0, 2, 1, 3])
      v_bhsd = Nx.transpose(v_cache, axes: [0, 2, 1, 3])
      q5 = Nx.reshape(q_bhsd, {1, 2, 2, 1, 128})
      scale = Nx.tensor(@inv_sqrt_128, type: Nx.type(q))
      scores = Nx.multiply(Nx.dot(q5, [4], [0, 1], k_bhsd, [3], [0, 1]), scale)
      fill = Nx.Constants.neg_infinity(Nx.type(scores))
      masked = Nx.select(Nx.broadcast(kv_mask, Nx.shape(scores)), scores, fill)
      m = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
      ex = Nx.exp(Nx.subtract(masked, m))
      probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))

      Nx.dot(probs, [4], [0, 1], v_bhsd, [2], [0, 1])
      |> Nx.reshape({1, 4, 1, 128})
      |> Nx.transpose(axes: [0, 2, 1, 3])
    end

    defn(qmm_plain(x, qw), do: Quantization.matmul(x, qw))
    defn(qmm_res(x, qw, res), do: Nx.add(Quantization.matmul(x, qw), res))
  end

  defp make_qw(n, k, opts) do
    bits = Keyword.get(opts, :bits, 4)
    gs = Keyword.get(opts, :group_size, 64)
    mode = Keyword.get(opts, :mode, :affine)
    dtype = Keyword.get(opts, :dtype, :bf16)
    seed = Keyword.get(opts, :seed, n * 31 + k * 7 + gs)
    {w, _} = Nx.Random.normal(Nx.Random.key(seed), 0.0, 0.4, shape: {n, k}, type: dtype)
    Quantization.quantize(w, bits: bits, group_size: gs, mode: mode)
  end

  describe "contiguous slice view_alias elision and alignment guards" do
    test "elides 32-byte aligned GPU slice to zero-copy offset view_alias and keeps unaligned slice safe" do
      g_non_contig =
        DarkFlameMaster.to_graph(&Ops.slice_non_contiguous_2d/1, [Nx.template({2, 32}, :bf16)],
          device: :gpu
        )

      # {1, 32} -> contiguous {1, 16} slice at offset 16 (16*2=32B aligned) -> offset view_alias
      g_aligned_1d =
        DarkFlameMaster.to_graph(
          fn x ->
            Nx.slice(x, [0, 16], [1, 16]) |> Nx.multiply(2.0)
          end,
          [Nx.template({1, 32}, :bf16)],
          device: :gpu
        )

      assert Enum.any?(g_aligned_1d.stages, fn
               {:view_alias, %{elem_offset: 16}} -> true
               _ -> false
             end)

      refute Enum.any?(g_aligned_1d.stages, &match?({:slice, _}, &1))

      # 6 bf16 elems = 12 bytes (NOT 32B aligned) -> must NOT become offset view_alias on GPU
      g_unaligned =
        DarkFlameMaster.to_graph(
          fn x ->
            Nx.slice(x, [0, 6], [1, 6]) |> Nx.multiply(2.0)
          end,
          [Nx.template({1, 12}, :bf16)],
          device: :gpu
        )

      refute Enum.any?(g_unaligned.stages, fn
               {:view_alias, %{elem_offset: off}} when off > 0 -> true
               _ -> false
             end)

      # Clamped start index (99 clamped to 32 - 16 = 16 -> 32B aligned) works on CPU
      x = Nx.iota({1, 32}, type: :f32)
      f_cpu = DarkFlameMaster.jit(&Ops.slice_clamped_start/1, device: :cpu)
      got = f_cpu.(x)
      expected = Nx.multiply(Nx.slice(x, [0, 16], [1, 16]), 2.0)
      assert Nx.to_flat_list(got) == Nx.to_flat_list(expected)

      # Non-contiguous 2D slice stays a :slice stage (never aliased)
      assert Enum.any?(g_non_contig.stages, &match?({:slice, _}, &1))
      refute Enum.any?(g_non_contig.stages, &match?({:view_alias, _}, &1))
    end
  end

  describe "fused rms_norm+rope, rope+put_slice, horizontal qkv_post, and codegen" do
    test "fuses rms_norm into rope and rope into put_slice on GPU graphs" do
      x = Nx.template({1, 1, 2, 128}, :bf16)
      gamma = Nx.template({128}, :bf16)
      cos = Nx.template({1, 1, 1, 64}, :bf16)
      sin = Nx.template({1, 1, 1, 64}, :bf16)
      cache = Nx.template({1, 64, 2, 128}, :bf16) |> Nx.donatable()
      pos = Nx.template({}, :s64)

      g_nr = DarkFlameMaster.to_graph(&Ops.rms_norm_rope/4, [x, gamma, cos, sin], device: :gpu)
      assert [{:rope, %{norm_gamma: g_id}}] = g_nr.stages
      assert is_integer(g_id)

      g_rps =
        DarkFlameMaster.to_graph(&Ops.rope_put_slice_kv/6, [x, gamma, cos, sin, cache, pos],
          device: :gpu
        )

      assert [{:rope, %{norm_gamma: g2, scatter_target: tgt}}] = g_rps.stages
      assert is_integer(g2) and is_integer(tgt)
      cache_slot = g_rps.inputs |> Enum.find(& &1.donatable?) |> Map.fetch!(:slot)
      assert Donation.plan(g_rps) == [cache_slot]
    end

    test "fuses independent Q/K/V post-processing into a single horizontal :qkv_post stage with KV donation" do
      qkv = Nx.template({1, 1, 1024}, :bf16)
      qg = Nx.template({128}, :bf16)
      kg = Nx.template({128}, :bf16)
      cos = Nx.template({1, 1, 1, 64}, :bf16)
      sin = Nx.template({1, 1, 1, 64}, :bf16)
      kc = Nx.template({1, 64, 2, 128}, :bf16) |> Nx.donatable()
      vc = Nx.template({1, 64, 2, 128}, :bf16) |> Nx.donatable()
      pos = Nx.template({}, :s64)

      g_norm =
        DarkFlameMaster.to_graph(
          &Ops.qkv_post_with_norm/8,
          [qkv, qg, kg, cos, sin, kc, vc, pos],
          device: :gpu
        )

      assert Enum.any?(
               g_norm.stages,
               &match?({:qkv_post, %{q_norm_gamma: qg_id}} when is_integer(qg_id), &1)
             )

      refute Enum.any?(g_norm.stages, &match?({:rope, _}, &1))
      refute Enum.any?(g_norm.stages, &match?({:put_slice, _}, &1))

      [k_slot, v_slot] = g_norm.inputs |> Enum.filter(& &1.donatable?) |> Enum.map(& &1.slot)
      assert Donation.plan(g_norm) == [-1, k_slot, v_slot]

      src = Codegen.generate(g_norm, device: :gpu)
      assert src =~ "ctx.compile_function["
      assert src =~ "def __deinit__(deinit self):"
      assert src =~ "enqueue_function(_fp_"

      g_knorm =
        DarkFlameMaster.to_graph(
          &Ops.qkv_post_k_norm_only/7,
          [qkv, kg, cos, sin, kc, vc, pos],
          device: :gpu
        )

      assert Enum.any?(
               g_knorm.stages,
               &match?(
                 {:qkv_post, %{q_norm_gamma: nil, k_norm_gamma: k_id}} when is_integer(k_id),
                 &1
               )
             )
    end

    test "emits single-launch BLOCK=512 fast-mask-skip FlashDecode and Metal 4 MMA opt-in/opt-out" do
      q = Nx.template({1, 1, 4, 128}, :bf16)
      k = Nx.template({1, 512, 2, 128}, :bf16)
      v = Nx.template({1, 512, 2, 128}, :bf16)
      mask = Nx.template({1, 1, 1, 1, 512}, :u8)

      g = DarkFlameMaster.to_graph(&Ops.flash_decode_masked/4, [q, k, v, mask], device: :gpu)
      assert Enum.any?(g.stages, &match?({:flash_attention, _}, &1))
      src = Codegen.generate(g, device: :gpu, target_accelerator: "apple-m5-metal4")
      assert src =~ "block_dim=512"
      refute src =~ "_fa_combine_"

      # Toolchain target_accelerator & opt-in/opt-out gating
      assert Toolchain.apple_metal4_mma_gpu?(apple_metal4_mma: false) == false
      assert Toolchain.apple_metal4_mma_gpu?(apple_metal4_mma: true) == true
      assert Toolchain.apple_metal4_mma_gpu?(target_accelerator: "sm_90") == false
      assert Toolchain.apple_metal4_mma_gpu?(target_accelerator: "gfx942") == false
      assert Toolchain.apple_metal4_mma_gpu?(target_accelerator: "apple-m4") == false
      assert Toolchain.apple_metal4_mma_gpu?(target_accelerator: "apple-m4-metal4") == false
      assert Toolchain.apple_metal4_mma_gpu?(target_accelerator: "apple-m5") == false
      assert Toolchain.apple_metal4_mma_gpu?(target_accelerator: "apple-m5-metal4") == true

      # Invalid :apple_metal4_mma option rejected cleanly
      assert_raise ArgumentError, ~r/invalid :apple_metal4_mma/, fn ->
        DarkFlameMaster.Dynamic.normalize_opts!(device: :gpu, apple_metal4_mma: :yes)
      end

      assert src =~ "def _free_fns(mut self):"
      assert src =~ "self._free_fns()"
    end

    test "preserves dynamic put_slice domain guards on fused :rope and :qkv_post and rejects mismatched Q/K ranks" do
      # Dynamic max_seq KV cache on fused :rope + :put_slice
      x = Nx.template({1, 1, 2, 128}, :bf16)
      gamma = Nx.template({128}, :bf16)
      cos = Nx.template({1, 1, 1, 64}, :bf16)
      sin = Nx.template({1, 1, 1, 64}, :bf16)
      dyn_cache = DarkFlameMaster.dyn({1, :max_seq, 2, 128}, :bf16)
      pos = Nx.template({}, :s64)

      {g_dyn_rope, _} =
        DarkFlameMaster.Dynamic.build_graph(
          &Ops.rope_put_slice_kv/6,
          [x, gamma, cos, sin, dyn_cache, pos],
          device: :gpu
        )

      assert [{:rope, %{scatter_target: tgt}}] = g_dyn_rope.stages
      assert is_integer(tgt)

      assert Enum.any?(
               g_dyn_rope.domain_guards,
               &match?({:lte, 1, %DarkFlameMaster.SymDim{}, _}, &1)
             )

      # Dynamic max_seq KV cache on fused :qkv_post
      qkv = Nx.template({1, 1, 1024}, :bf16)

      {g_dyn_qkv, _} =
        DarkFlameMaster.Dynamic.build_graph(
          &Ops.qkv_post_with_norm/8,
          [qkv, gamma, gamma, cos, sin, dyn_cache, dyn_cache, pos],
          device: :gpu
        )

      assert Enum.any?(g_dyn_qkv.stages, &match?({:qkv_post, _}, &1))

      assert Enum.any?(
               g_dyn_qkv.domain_guards,
               &match?({:lte, 1, %DarkFlameMaster.SymDim{}, _}, &1)
             )

      # Mismatched Q (rank 4) vs K (rank 3) ranks must not fuse into :qkv_post
      g_mismatch =
        DarkFlameMaster.to_graph(
          fn q4, k3, v3, qg, kg, c1d, s1d, kc3, vc3, p ->
            q_out = Ops.rms_norm_rope(q4, qg, c1d, s1d)
            k_rot = Ops.rms_norm_rope(k3, kg, c1d, s1d)
            {q_out, Nx.put_slice(kc3, [p, 0, 0], k_rot), Nx.put_slice(vc3, [p, 0, 0], v3)}
          end,
          [
            Nx.template({1, 1, 4, 128}, :bf16),
            Nx.template({1, 2, 128}, :bf16),
            Nx.template({1, 2, 128}, :bf16),
            gamma,
            gamma,
            Nx.template({64}, :bf16),
            Nx.template({64}, :bf16),
            Nx.template({16, 2, 128}, :bf16),
            Nx.template({16, 2, 128}, :bf16),
            pos
          ],
          device: :gpu
        )

      refute Enum.any?(g_mismatch.stages, &match?({:qkv_post, _}, &1))
    end
  end

  describe "live GPU verification: slab coalescing, fusions, FlashDecode, and Apple M5 W4 MMA" do
    @tag :gpu
    test "Metal unified-memory slab allocator coalesces and releases back to exact zero" do
      assert :ok = GPU.free_pooled_memory()
      {:ok, info0} = GPU.memory_info()

      # Allocate many varied-size buffers inside an isolated scope so slab growth,
      # best-fit splitting, and left/right coalescing are all exercised.
      sum =
        GPU.isolated(fn ->
          tensors =
            for i <- 1..48 do
              n = rem(i * 137, 2048) + 64
              Nx.iota({n}, type: :f32, backend: @gpu_backend)
            end

          # Drop every second tensor to exercise holes & coalescing, then re-allocate
          kept = Enum.take_every(tensors, 2)
          :erlang.garbage_collect()

          more =
            for i <- 1..24 do
              Nx.broadcast(Nx.tensor(i * 1.0, type: :f32), {512})
              |> Nx.backend_transfer(@gpu_backend)
            end

          all = kept ++ more
          Enum.reduce(all, 0.0, fn t, acc -> acc + (Nx.sum(t) |> Nx.to_number()) end)
        end)

      assert is_float(sum) and sum > 0.0
      :erlang.garbage_collect()
      assert :ok = GPU.free_pooled_memory()
      {:ok, info1} = GPU.memory_info()
      assert info1.live_bytes == info0.live_bytes
      assert info1.pooled_bytes == 0

      # Verify cache_limit: 0 forces direct slab slice release without leaks
      assert :ok = GPU.set_cache_limit(0)

      try do
        GPU.isolated(fn ->
          for i <- 1..16 do
            t = Nx.iota({1024 + i * 64}, type: :f32, backend: @gpu_backend)
            assert Nx.to_number(Nx.sum(t)) > 0.0
          end
        end)

        :erlang.garbage_collect()
        assert :ok = GPU.free_pooled_memory()
        {:ok, info2} = GPU.memory_info()
        assert info2.live_bytes == info0.live_bytes
        assert info2.pooled_bytes == 0
      after
        assert :ok = GPU.set_cache_limit(256 * 1024 * 1024)
      end
    end

    @tag :gpu
    test "GPU aligned offset view_alias and complex (:c64) CPU/GPU offset view_alias match reference" do
      # Aligned GPU bf16 slice (offset 16 = 32B)
      x = Nx.iota({1, 32}, type: :bf16)

      f_bf16 =
        DarkFlameMaster.jit(fn t -> Nx.slice(t, [0, 16], [1, 16]) |> Nx.multiply(2.0) end,
          device: :gpu
        )

      got_bf16 = f_bf16.(x) |> Nx.backend_transfer()
      ref_bf16 = Nx.slice(x, [0, 16], [1, 16]) |> Nx.multiply(2.0)
      assert Nx.to_flat_list(got_bf16) == Nx.to_flat_list(ref_bf16)

      # Complex :c64 offset view_alias on CPU (offset 1) and GPU (offset 4 = 32B aligned)
      z = Nx.complex(Nx.iota({1, 8}, type: :f32), Nx.multiply(Nx.iota({1, 8}, type: :f32), 2.0))

      f_c64_cpu =
        DarkFlameMaster.jit(fn t -> Nx.slice(t, [0, 1], [1, 4]) |> Nx.conjugate() end,
          device: :cpu
        )

      assert Nx.to_flat_list(f_c64_cpu.(z)) ==
               Nx.to_flat_list(Nx.slice(z, [0, 1], [1, 4]) |> Nx.conjugate())

      f_c64_gpu =
        DarkFlameMaster.jit(fn t -> Nx.slice(t, [0, 4], [1, 4]) |> Nx.conjugate() end,
          device: :gpu
        )

      got_c64_gpu = f_c64_gpu.(z) |> Nx.backend_transfer()

      assert Nx.to_flat_list(got_c64_gpu) ==
               Nx.to_flat_list(Nx.slice(z, [0, 4], [1, 4]) |> Nx.conjugate())
    end

    @tag :gpu
    test "apple_metal4_mma: false public JIT option executes fallback prefill path cleanly" do
      key = Nx.Random.key(4242)
      {x, _} = Nx.Random.normal(key, 0.0, 0.4, shape: {32, 128}, type: :bf16)
      qw = make_qw(64, 128, bits: 4, group_size: 64, mode: :affine, dtype: :bf16)

      ref =
        Nx.dot(Nx.as_type(x, :f32), Nx.transpose(Nx.as_type(Quantization.dequantize(qw), :f32)))
        |> Nx.as_type(:bf16)

      f_fb = DarkFlameMaster.jit(&Ops.qmm_plain/2, device: :gpu, apple_metal4_mma: false)
      got_fb = f_fb.(x, qw) |> Nx.backend_transfer()

      err =
        Nx.reduce_max(Nx.abs(Nx.subtract(Nx.as_type(got_fb, :f32), Nx.as_type(ref, :f32))))
        |> Nx.to_number()

      assert err <= 0.125
    end

    @tag :gpu
    test "dynamic max_seq = 0 KV cache is rejected before GPU launch on fused :qkv_post" do
      qkv = Nx.iota({1, 1, 1024}, type: :bf16)
      g = Nx.broadcast(Nx.tensor(1.0, type: :bf16), {128})
      cs = Nx.broadcast(Nx.tensor(1.0, type: :bf16), {1, 1, 1, 64})
      dyn_cache = DarkFlameMaster.dyn({1, :max_seq, 2, 128}, :bf16)
      pos = Nx.tensor(0, type: :s64)

      compiled =
        DarkFlameMaster.compile(
          &Ops.qkv_post_with_norm/8,
          [qkv, g, g, cs, cs, dyn_cache, dyn_cache, pos],
          device: :gpu
        )

      empty_cache = Nx.from_binary(<<>>, :bf16) |> Nx.reshape({1, 0, 2, 128})

      assert_raise ArgumentError, ~r/must be >= 1|put_slice slice axis 1/, fn ->
        compiled.(qkv, g, g, cs, cs, empty_cache, empty_cache, pos)
      end
    end

    @tag :gpu
    test "fused rms_norm+rope, rope+put_slice, and horizontal qkv_post match Nx.BinaryBackend (donated & non-donated)" do
      key = Nx.Random.key(2026)
      {qkv, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {1, 1, 1024}, type: :bf16)
      {qg, key} = Nx.Random.normal(key, 1.0, 0.1, shape: {128}, type: :bf16)
      {kg, key} = Nx.Random.normal(key, 1.0, 0.1, shape: {128}, type: :bf16)
      {ang, key} = Nx.Random.uniform(key, 0.0, 3.14, shape: {1, 1, 1, 64}, type: :f32)
      cos = Nx.as_type(Nx.cos(ang), :bf16)
      sin = Nx.as_type(Nx.sin(ang), :bf16)
      {kc0, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {1, 64, 2, 128}, type: :bf16)
      {vc0, _} = Nx.Random.normal(key, 0.0, 0.3, shape: {1, 64, 2, 128}, type: :bf16)
      pos = Nx.tensor(19, type: :s64)

      # Reference on BinaryBackend
      {q_ref, k_ref, v_ref} = Ops.qkv_post_with_norm(qkv, qg, kg, cos, sin, kc0, vc0, pos)

      # 1. Non-donated GPU
      f_nondon = DarkFlameMaster.jit(&Ops.qkv_post_with_norm/8, device: :gpu)
      {q_nd, k_nd, v_nd} = f_nondon.(qkv, qg, kg, cos, sin, kc0, vc0, pos)

      for {got, ref} <- [{q_nd, q_ref}, {k_nd, k_ref}, {v_nd, v_ref}] do
        err =
          Nx.reduce_max(
            Nx.abs(Nx.subtract(Nx.as_type(Nx.backend_transfer(got), :f32), Nx.as_type(ref, :f32)))
          )
          |> Nx.to_number()

        assert err <= 0.0625
      end

      # 2. Donated KV caches on GPU
      f_don = DarkFlameMaster.jit(&Ops.qkv_post_with_norm/8, device: :gpu)
      qkv_g = Nx.backend_transfer(qkv, @gpu_backend)
      qg_g = Nx.backend_transfer(qg, @gpu_backend)
      kg_g = Nx.backend_transfer(kg, @gpu_backend)
      cos_g = Nx.backend_transfer(cos, @gpu_backend)
      sin_g = Nx.backend_transfer(sin, @gpu_backend)
      kc_g = Nx.backend_transfer(kc0, @gpu_backend) |> Nx.donatable()
      vc_g = Nx.backend_transfer(vc0, @gpu_backend) |> Nx.donatable()
      pos_g = Nx.backend_transfer(pos, @gpu_backend)

      {q_d, k_d, v_d} = f_don.(qkv_g, qg_g, kg_g, cos_g, sin_g, kc_g, vc_g, pos_g)

      for {got, ref} <- [{q_d, q_ref}, {k_d, k_ref}, {v_d, v_ref}] do
        err =
          Nx.reduce_max(
            Nx.abs(Nx.subtract(Nx.as_type(Nx.backend_transfer(got), :f32), Nx.as_type(ref, :f32)))
          )
          |> Nx.to_number()

        assert err <= 0.0625
      end

      # 3. K-norm-only horizontal qkv_post (exercises q_norm_gamma: nil path)
      {qn_ref, kn_ref, vn_ref} = Ops.qkv_post_k_norm_only(qkv, kg, cos, sin, kc0, vc0, pos)
      f_nn = DarkFlameMaster.jit(&Ops.qkv_post_k_norm_only/7, device: :gpu)
      {qn_g, kn_g, vn_g} = f_nn.(qkv, kg, cos, sin, kc0, vc0, pos)

      for {got, ref} <- [{qn_g, qn_ref}, {kn_g, kn_ref}, {vn_g, vn_ref}] do
        err =
          Nx.reduce_max(
            Nx.abs(Nx.subtract(Nx.as_type(Nx.backend_transfer(got), :f32), Nx.as_type(ref, :f32)))
          )
          |> Nx.to_number()

        assert err <= 0.0625
      end
    end

    @tag :gpu
    test "single-launch BLOCK=512 fast-mask-skip FlashDecode matches reference on aligned and unaligned s_kv" do
      for {s_kv, valid} <- [{512, 137}, {307, 93}] do
        key = Nx.Random.key(s_kv * 17 + valid)
        {q, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {1, 1, 4, 128}, type: :bf16)
        {k, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {1, s_kv, 2, 128}, type: :bf16)
        {v, _} = Nx.Random.normal(key, 0.0, 0.5, shape: {1, s_kv, 2, 128}, type: :bf16)
        idx = Nx.iota({1, 1, 1, 1, s_kv})
        mask = Nx.less(idx, valid) |> Nx.as_type(:u8)

        ref = Ops.flash_decode_masked(q, k, v, mask)
        f = DarkFlameMaster.jit(&Ops.flash_decode_masked/4, device: :gpu)
        got = f.(q, k, v, mask) |> Nx.backend_transfer()

        err =
          Nx.reduce_max(Nx.abs(Nx.subtract(Nx.as_type(got, :f32), Nx.as_type(ref, :f32))))
          |> Nx.to_number()

        assert err <= 0.02, "s_kv=#{s_kv} valid=#{valid} err=#{err}"
      end
    end

    @tag :gpu
    test "W4A16 prefill MMA kernel matches f32 reference across group sizes, modes, dtypes, ragged shapes, and donated residual" do
      cases = [
        {131, 71, 128, 32, :affine, :bf16, true},
        {131, 70, 128, 64, :affine, :bf16, true},
        {65, 130, 256, 128, :affine, :bf16, false},
        {128, 128, 128, 64, :symmetric, :f16, true},
        {17, 19, 64, 32, :symmetric, :bf16, false}
      ]

      for {m, n, k, gs, mode, dt, res?} <- cases do
        key = Nx.Random.key(m * 997 + n * 13 + gs)
        {x, key} = Nx.Random.normal(key, 0.0, 0.4, shape: {m, k}, type: dt)
        {r, _} = Nx.Random.normal(key, 0.0, 0.4, shape: {m, n}, type: dt)
        qw = make_qw(n, k, bits: 4, group_size: gs, mode: mode, dtype: dt)

        ref =
          Nx.dot(Nx.as_type(x, :f32), Nx.transpose(Nx.as_type(Quantization.dequantize(qw), :f32)))
          |> then(fn y -> if res?, do: Nx.add(y, Nx.as_type(r, :f32)), else: y end)
          |> Nx.as_type(dt)

        got =
          if res? do
            f = DarkFlameMaster.jit(&Ops.qmm_res/3, device: :gpu)
            r_don = Nx.backend_transfer(r, @gpu_backend) |> Nx.donatable()
            f.(Nx.backend_transfer(x, @gpu_backend), qw, r_don) |> Nx.backend_transfer()
          else
            f = DarkFlameMaster.jit(&Ops.qmm_plain/2, device: :gpu)
            f.(Nx.backend_transfer(x, @gpu_backend), qw) |> Nx.backend_transfer()
          end

        err =
          Nx.reduce_max(Nx.abs(Nx.subtract(Nx.as_type(got, :f32), Nx.as_type(ref, :f32))))
          |> Nx.to_number()

        tol = if dt == :f16, do: 0.05, else: 0.25
        assert err <= tol, "#{m}x#{n}x#{k} g=#{gs} #{mode} #{dt} res=#{res?} err=#{err}"
      end
    end

    @tag :gpu
    test "AOT precompile with apple_metal4_mma: false and target_accelerator override does not poison manifest.etf" do
      tmp_dir =
        Path.join(
          System.tmp_dir!(),
          "dfm_aot_mma_optout_#{System.unique_integer([:positive])}"
        )

      try do
        key = Nx.Random.key(777)
        {x, _} = Nx.Random.normal(key, 0.0, 0.4, shape: {32, 128}, type: :bf16)
        qw = make_qw(64, 128, bits: 4, group_size: 64, mode: :affine, dtype: :bf16)

        specs = [
          {&Ops.qmm_plain/2, [x, qw], [device: :gpu, apple_metal4_mma: false]}
        ]

        assert {:ok, summary} = AOT.precompile(specs, output_dir: tmp_dir)
        assert summary.compiled >= 1

        manifest = Toolchain.read_manifest(tmp_dir)
        assert manifest.apple_metal4_mma == false

        Enum.each(manifest.target_meta, fn {_k, meta} ->
          assert meta.apple_metal4_mma == false
        end)

        # Verify offline load (no mojo compiler) matches the non-MMA precompiled artifact
        f_offline =
          DarkFlameMaster.compile(&Ops.qmm_plain/2, [x, qw],
            device: :gpu,
            precompiled_dir: tmp_dir,
            mojo_path: :disabled
          )

        ref =
          Nx.dot(Nx.as_type(x, :f32), Nx.transpose(Nx.as_type(Quantization.dequantize(qw), :f32)))
          |> Nx.as_type(:bf16)

        got = f_offline.(x, qw) |> Nx.backend_transfer()

        err =
          Nx.reduce_max(Nx.abs(Nx.subtract(Nx.as_type(got, :f32), Nx.as_type(ref, :f32))))
          |> Nx.to_number()

        assert err <= 0.125

        # Also verify top-level target_accelerator: "apple-m4" propagates to codegen & manifest
        if :os.type() == {:unix, :darwin} do
          m4_dir =
            Path.join(
              System.tmp_dir!(),
              "dfm_aot_m4_target_#{System.unique_integer([:positive])}"
            )

          try do
            assert {:ok, _} =
                     AOT.precompile(
                       [{&Ops.qmm_plain/2, [x, qw], [device: :gpu]}],
                       output_dir: m4_dir,
                       target_accelerator: "apple-m4"
                     )

            m4_manifest = Toolchain.read_manifest(m4_dir)
            assert m4_manifest.apple_metal4_mma == false

            Enum.each(m4_manifest.target_meta, fn {_k, meta} ->
              assert meta.apple_metal4_mma == false
            end)
          after
            File.rm_rf!(m4_dir)
          end
        end
      after
        File.rm_rf!(tmp_dir)
      end
    end
  end
end
