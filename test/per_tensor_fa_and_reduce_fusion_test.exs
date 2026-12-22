defmodule DarkFlameMaster.PerTensorFaAndReduceFusionTest do
  use ExUnit.Case, async: false

  import Nx.Defn

  alias DarkFlameMaster.{BufferPlan, Codegen, Donation}

  defn mixed_fa_qo_bshd_kv_bhsd_gqa(q_bshd, k_bhsd, v_bhsd) do
    {b, _sq, hq, d} = Nx.shape(q_bshd)
    {_b, hkv, skv, _d} = Nx.shape(k_bhsd)
    g = div(hq, hkv)
    q = Nx.transpose(q_bshd, axes: [0, 2, 1, 3])

    k =
      Nx.reshape(
        Nx.broadcast(Nx.reshape(k_bhsd, {b, hkv, 1, skv, d}), {b, hkv, g, skv, d}),
        {b, hq, skv, d}
      )

    v =
      Nx.reshape(
        Nx.broadcast(Nx.reshape(v_bhsd, {b, hkv, 1, skv, d}), {b, hkv, g, skv, d}),
        {b, hq, skv, d}
      )

    scale = Nx.rsqrt(Nx.as_type(d, :f32)) |> Nx.as_type(Nx.type(q))
    scores = Nx.multiply(Nx.dot(q, [3], [0, 1], k, [3], [0, 1]), scale)
    mx = Nx.reduce_max(scores, axes: [-1], keep_axes: true)
    ex = Nx.exp(Nx.subtract(scores, mx))
    probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
    out = Nx.dot(probs, [3], [0, 1], v, [2], [0, 1])
    Nx.transpose(out, axes: [0, 2, 1, 3])
  end

  defn mixed_fa_q_bhsd_kv_bshd_o_bhsd(q_bhsd, k_bshd, v_bshd) do
    {_b, _hq, _sq, d} = Nx.shape(q_bhsd)
    k = Nx.transpose(k_bshd, axes: [0, 2, 1, 3])
    v = Nx.transpose(v_bshd, axes: [0, 2, 1, 3])
    scale = Nx.rsqrt(Nx.as_type(d, :f32)) |> Nx.as_type(Nx.type(q_bhsd))
    scores = Nx.multiply(Nx.dot(q_bhsd, [3], [0, 1], k, [3], [0, 1]), scale)
    mx = Nx.reduce_max(scores, axes: [-1], keep_axes: true)
    ex = Nx.exp(Nx.subtract(scores, mx))
    probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
    Nx.dot(probs, [3], [0, 1], v, [2], [0, 1])
  end

  defn mixed_fa_shared_kv_multi_consumer(q_bshd, kv_bshd) do
    {_b, _sq, _hq, d} = Nx.shape(q_bshd)
    q = Nx.transpose(q_bshd, axes: [0, 2, 1, 3])
    kv = Nx.transpose(kv_bshd, axes: [0, 2, 1, 3])
    scale = Nx.rsqrt(Nx.as_type(d, :f32)) |> Nx.as_type(Nx.type(q))
    scores = Nx.multiply(Nx.dot(q, [3], [0, 1], kv, [3], [0, 1]), scale)
    mx = Nx.reduce_max(scores, axes: [-1], keep_axes: true)
    ex = Nx.exp(Nx.subtract(scores, mx))
    probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
    out = Nx.dot(probs, [3], [0, 1], kv, [2], [0, 1])
    {Nx.transpose(out, axes: [0, 2, 1, 3]), Nx.add(kv, 1.0)}
  end

  defn mixed_fa_3d_partial(q_shd, k_hsd, v_shd) do
    {_s, _h, d} = Nx.shape(q_shd)
    q = Nx.transpose(q_shd, axes: [1, 0, 2])
    v = Nx.transpose(v_shd, axes: [1, 0, 2])
    scale = Nx.rsqrt(Nx.as_type(d, :f32))
    scores = Nx.multiply(Nx.dot(q, [2], [0], k_hsd, [2], [0]), scale)
    mx = Nx.reduce_max(scores, axes: [-1], keep_axes: true)
    ex = Nx.exp(Nx.subtract(scores, mx))
    probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
    Nx.dot(probs, [2], [0], v, [1], [0])
  end

  defn self_attn_shared_transpose_residual(x_bshd) do
    {_b, _s, _h, d} = Nx.shape(x_bshd)
    x = Nx.transpose(x_bshd, axes: [0, 2, 1, 3])
    scale = Nx.rsqrt(Nx.as_type(d, :f32))
    scores = Nx.multiply(Nx.dot(x, [3], [0, 1], x, [3], [0, 1]), scale)
    mx = Nx.reduce_max(scores, axes: [-1], keep_axes: true)
    ex = Nx.exp(Nx.subtract(scores, mx))
    probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
    out = Nx.dot(probs, [3], [0, 1], x, [2], [0, 1])
    Nx.add(out, x)
  end

  defn tied_qk_transpose_with_sum(t_bshd, v_bhsd) do
    {_b, _s, _h, d} = Nx.shape(t_bshd)
    t = Nx.transpose(t_bshd, axes: [0, 2, 1, 3])
    scale = Nx.rsqrt(Nx.as_type(d, :f32))
    scores = Nx.multiply(Nx.dot(t, [3], [0, 1], t, [3], [0, 1]), scale)
    mx = Nx.reduce_max(scores, axes: [-1], keep_axes: true)
    ex = Nx.exp(Nx.subtract(scores, mx))
    probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
    out = Nx.dot(probs, [3], [0, 1], v_bhsd, [2], [0, 1])
    {out, Nx.sum(t)}
  end

  defn bshd_repeat_kv_returned_k_transpose(q_bshd, k_bshd, v_bshd) do
    {b, _sq, hq, d} = Nx.shape(q_bshd)
    {_b, skv, hkv, _d} = Nx.shape(k_bshd)
    g = div(hq, hkv)

    q = Nx.transpose(q_bshd, axes: [0, 2, 1, 3])

    k_rep =
      Nx.reshape(
        Nx.broadcast(Nx.reshape(k_bshd, {b, skv, hkv, 1, d}), {b, skv, hkv, g, d}),
        {b, skv, hq, d}
      )

    v_rep =
      Nx.reshape(
        Nx.broadcast(Nx.reshape(v_bshd, {b, skv, hkv, 1, d}), {b, skv, hkv, g, d}),
        {b, skv, hq, d}
      )

    k_t = Nx.transpose(k_rep, axes: [0, 2, 1, 3])
    v_t = Nx.transpose(v_rep, axes: [0, 2, 1, 3])
    scale = Nx.rsqrt(Nx.as_type(d, :f32))
    scores = Nx.multiply(Nx.dot(q, [3], [0, 1], k_t, [3], [0, 1]), scale)
    mx = Nx.reduce_max(scores, axes: [-1], keep_axes: true)
    ex = Nx.exp(Nx.subtract(scores, mx))
    probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
    out = Nx.dot(probs, [3], [0, 1], v_t, [2], [0, 1])
    {Nx.transpose(out, axes: [0, 2, 1, 3]), k_t}
  end

  defn mixed_fa_k_ne_v_causal_nonsquare(q_bshd, k_bhsd, v_bshd) do
    {_b, sq, _hq, d} = Nx.shape(q_bshd)
    {_b, _hkv, skv, _d} = Nx.shape(k_bhsd)
    q = Nx.transpose(q_bshd, axes: [0, 2, 1, 3])
    v = Nx.transpose(v_bshd, axes: [0, 2, 1, 3])
    scale = Nx.rsqrt(Nx.as_type(d, :f32))
    scores = Nx.multiply(Nx.dot(q, [3], [0, 1], k_bhsd, [3], [0, 1]), scale)
    rows = Nx.iota({sq, skv}, axis: 0)
    cols = Nx.iota({sq, skv}, axis: 1)
    mask = Nx.broadcast(Nx.greater_equal(rows, cols), Nx.shape(scores))
    neg_inf = Nx.Constants.neg_infinity(Nx.type(scores))
    masked = Nx.select(mask, scores, neg_inf)
    mx = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
    ex = Nx.exp(Nx.subtract(masked, mx))
    probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
    out = Nx.dot(probs, [3], [0, 1], v, [2], [0, 1])
    Nx.transpose(out, axes: [0, 2, 1, 3])
  end

  defn mixed_fa_k_ne_v_additive_bias(q_bhsd, k_bshd, v_bhsd, key_mask) do
    {_b, _hq, _sq, d} = Nx.shape(q_bhsd)
    k = Nx.transpose(k_bshd, axes: [0, 2, 1, 3])
    scale = Nx.rsqrt(Nx.as_type(d, :f32))
    bias = Nx.select(key_mask, 0.0, Nx.Constants.min_finite(:f32))
    scores = Nx.add(Nx.multiply(Nx.dot(q_bhsd, [3], [0, 1], k, [3], [0, 1]), scale), bias)
    mx = Nx.reduce_max(scores, axes: [-1], keep_axes: true)
    ex = Nx.exp(Nx.subtract(scores, mx))
    probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
    Nx.dot(probs, [3], [0, 1], v_bhsd, [2], [0, 1])
  end

  defn bhsd_repeat_kv_tied_qkv(x_bhsd) do
    {b, _hkv, s, d} = Nx.shape(x_bhsd)
    r = Nx.broadcast(x_bhsd, {b, 2, s, d})
    scale = Nx.rsqrt(Nx.as_type(d, :f32))
    scores = Nx.multiply(Nx.dot(r, [3], [0, 1], r, [3], [0, 1]), scale)
    mx = Nx.reduce_max(scores, axes: [-1], keep_axes: true)
    ex = Nx.exp(Nx.subtract(scores, mx))
    probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
    Nx.dot(probs, [3], [0, 1], r, [2], [0, 1])
  end

  defn bhsd_repeat_kv_used_by_q_chain(x_bhsd) do
    {b, _hkv, s, d} = Nx.shape(x_bhsd)
    r = Nx.broadcast(x_bhsd, {b, 2, s, d})
    q = Nx.add(r, 0.25)
    scale = Nx.rsqrt(Nx.as_type(d, :f32))
    scores = Nx.multiply(Nx.dot(q, [3], [0, 1], r, [3], [0, 1]), scale)
    mx = Nx.reduce_max(scores, axes: [-1], keep_axes: true)
    ex = Nx.exp(Nx.subtract(scores, mx))
    probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
    Nx.dot(probs, [3], [0, 1], r, [2], [0, 1])
  end

  defn bshd_shared_repeat_kv_transpose(q_bshd, kv_bshd) do
    {b, _sq, hq, d} = Nx.shape(q_bshd)
    {_b, skv, hkv, _d} = Nx.shape(kv_bshd)
    g = div(hq, hkv)
    q = Nx.transpose(q_bshd, axes: [0, 2, 1, 3])

    kv_rep =
      Nx.reshape(
        Nx.broadcast(Nx.reshape(kv_bshd, {b, skv, hkv, 1, d}), {b, skv, hkv, g, d}),
        {b, skv, hq, d}
      )

    kv_t = Nx.transpose(kv_rep, axes: [0, 2, 1, 3])
    scale = Nx.rsqrt(Nx.as_type(d, :f32))
    scores = Nx.multiply(Nx.dot(q, [3], [0, 1], kv_t, [3], [0, 1]), scale)
    mx = Nx.reduce_max(scores, axes: [-1], keep_axes: true)
    ex = Nx.exp(Nx.subtract(scores, mx))
    probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
    out = Nx.dot(probs, [3], [0, 1], kv_t, [2], [0, 1])
    Nx.transpose(out, axes: [0, 2, 1, 3])
  end

  defp assert_well_formed_graph!(graph) do
    defined = MapSet.new(graph.inputs, & &1.node_id)

    final_defined =
      Enum.reduce(graph.stages, defined, fn stage, def_set ->
        for rid <- BufferPlan.stage_reads(stage) do
          assert MapSet.member?(def_set, rid),
                 "stage #{inspect(elem(stage, 0))} references undefined node #{rid} (defined: #{inspect(MapSet.to_list(def_set))})"
        end

        writes =
          case stage do
            {:view_alias, st} -> [st.out_node]
            _ -> BufferPlan.stage_writes(stage)
          end

        Enum.reduce(writes, def_set, &MapSet.put(&2, &1))
      end)

    for out <- graph.outputs do
      assert MapSet.member?(final_defined, out.node_id),
             "graph output #{out.node_id} is undefined"
    end
  end

  defp assert_close(actual, expected, tol) do
    a = actual |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    e = expected |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    diff = a |> Nx.subtract(e) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
    assert diff <= tol, "expected max abs diff <= #{tol}, got #{diff}"
  end

  defp eval_ref(fun, args) do
    Nx.Defn.jit_apply(fun, args, compiler: Nx.Defn.Evaluator)
  end

  defp max_ulp_distance(actual, expected) do
    a_bin = actual |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()
    e_bin = expected |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary()

    case Nx.type(actual) do
      {:f, 32} ->
        a_ord =
          for <<u::unsigned-little-32 <- a_bin>> do
            if Bitwise.band(u, 0x80000000) != 0,
              do: Bitwise.bxor(u, 0xFFFFFFFF),
              else: Bitwise.bor(u, 0x80000000)
          end

        e_ord =
          for <<u::unsigned-little-32 <- e_bin>> do
            if Bitwise.band(u, 0x80000000) != 0,
              do: Bitwise.bxor(u, 0xFFFFFFFF),
              else: Bitwise.bor(u, 0x80000000)
          end

        Enum.zip_with(a_ord, e_ord, &abs(&1 - &2)) |> Enum.max(fn -> 0 end)

      {:f, 64} ->
        a_ord =
          for <<u::unsigned-little-64 <- a_bin>> do
            if Bitwise.band(u, 0x8000000000000000) != 0,
              do: Bitwise.bxor(u, 0xFFFFFFFFFFFFFFFF),
              else: Bitwise.bor(u, 0x8000000000000000)
          end

        e_ord =
          for <<u::unsigned-little-64 <- e_bin>> do
            if Bitwise.band(u, 0x8000000000000000) != 0,
              do: Bitwise.bxor(u, 0xFFFFFFFFFFFFFFFF),
              else: Bitwise.bor(u, 0x8000000000000000)
          end

        Enum.zip_with(a_ord, e_ord, &abs(&1 - &2)) |> Enum.max(fn -> 0 end)
    end
  end

  describe "per-tensor FlashAttention layout absorption and scratch savings" do
    test "absorbs partial Q/O BSHD + K/V BHSD transposes with zero remaining transpose stages and minimal CUDA/Metal 4 scratch" do
      q_pre = Nx.template({2, 64, 8, 64}, :f16)
      k_pre = Nx.template({2, 2, 64, 64}, :f16)
      v_pre = Nx.template({2, 2, 64, 64}, :f16)

      g_pre =
        DarkFlameMaster.to_graph(&mixed_fa_qo_bshd_kv_bhsd_gqa/3, [q_pre, k_pre, v_pre],
          device: :gpu
        )

      assert [
               {:flash_attention,
                %{
                  q_layout: :bshd,
                  k_layout: :bhsd,
                  v_layout: :bhsd,
                  o_layout: :bshd,
                  heads: 8,
                  kv_heads: 2
                } = fa_st}
             ] = g_pre.stages

      refute Map.has_key?(fa_st, :layout)

      # Metal 4 prefill handles arbitrary per-tensor BSHD/BHSD with zero scratch
      assert Codegen.GPU.scratch_bytes(g_pre, target_accelerator: "apple-m5-metal4") == 0

      # CUDA MAX path allocates scratch ONLY for :k and :v (NOT :q or :o)
      cuda_layout = Codegen.GPU.scratch_layout(g_pre, target_accelerator: "sm_90a")
      fa_offs = Map.fetch!(cuda_layout.fa_offsets, fa_st.id)
      assert Map.has_key?(fa_offs, :k)
      assert Map.has_key?(fa_offs, :v)
      refute Map.has_key?(fa_offs, :q)
      refute Map.has_key?(fa_offs, :o)

      # Decode (s_q = 1) with Q/O BSHD + K/V BHSD
      q_dec = Nx.template({1, 1, 8, 64}, :f32)
      k_dec = Nx.template({1, 2, 256, 64}, :f32)
      v_dec = Nx.template({1, 2, 256, 64}, :f32)

      g_dec =
        DarkFlameMaster.to_graph(&mixed_fa_qo_bshd_kv_bhsd_gqa/3, [q_dec, k_dec, v_dec],
          device: :gpu
        )

      assert [
               {:flash_attention,
                %{q_layout: :bshd, k_layout: :bhsd, v_layout: :bhsd, o_layout: :bshd}}
             ] = g_dec.stages

      # Shared KV transpose with extra consumer is bypassed by FA but preserved for the other consumer
      q_s = Nx.template({2, 32, 4, 64}, :f32)
      kv_s = Nx.template({2, 32, 4, 64}, :f32)

      g_shared =
        DarkFlameMaster.to_graph(&mixed_fa_shared_kv_multi_consumer/2, [q_s, kv_s], device: :gpu)

      assert Enum.any?(g_shared.stages, fn
               {:flash_attention,
                %{q_layout: :bshd, k_layout: :bshd, v_layout: :bshd, o_layout: :bshd}} ->
                 true

               _ ->
                 false
             end)

      assert Enum.any?(g_shared.stages, &match?({:transpose, _}, &1))
      assert_well_formed_graph!(g_pre)
      assert_well_formed_graph!(g_dec)
      assert_well_formed_graph!(g_shared)

      # Surviving-consumer safety: tied Q=K=V transpose with residual addition and tied Q=K + sum
      x_self = Nx.template({2, 40, 6, 64}, :f32)
      v_self = Nx.template({2, 6, 40, 64}, :f32)

      for device <- [:cpu, :gpu] do
        g_res =
          DarkFlameMaster.to_graph(&self_attn_shared_transpose_residual/1, [x_self],
            device: device
          )

        assert_well_formed_graph!(g_res)
        assert Enum.any?(g_res.stages, &match?({:flash_attention, _}, &1))
        assert Enum.any?(g_res.stages, &match?({:transpose, _}, &1))

        g_sum =
          DarkFlameMaster.to_graph(&tied_qk_transpose_with_sum/2, [x_self, v_self],
            device: device
          )

        assert_well_formed_graph!(g_sum)
        assert Enum.any?(g_sum.stages, &match?({:flash_attention, _}, &1))
        assert Enum.any?(g_sum.stages, &match?({:transpose, _}, &1))

        # BSHD repeat_kv must NOT be dropped when k_t is returned as a graph output
        q_rk = Nx.template({2, 40, 6, 64}, :f32)
        kv_rk = Nx.template({2, 48, 3, 64}, :f32)

        g_rk =
          DarkFlameMaster.to_graph(&bshd_repeat_kv_returned_k_transpose/3, [q_rk, kv_rk, kv_rk],
            device: device
          )

        assert_well_formed_graph!(g_rk)
        assert Enum.any?(g_rk.stages, &match?({:flash_attention, _}, &1))

        # BHSD repeat_kv tied to Q (Q = K = V = r, and Q = r + 0.25) must keep r defined
        x_tied = Nx.template({1, 1, 32, 64}, :f32)

        for fun <- [&bhsd_repeat_kv_tied_qkv/1, &bhsd_repeat_kv_used_by_q_chain/1] do
          g_tied = DarkFlameMaster.to_graph(fun, [x_tied], device: device)
          assert_well_formed_graph!(g_tied)
          assert Enum.any?(g_tied.stages, &match?({:flash_attention, _}, &1))
        end

        # Shared BSHD K/V transpose still absorbs repeat_kv cleanly when no surviving consumer remains
        q_sh = Nx.template({1, 32, 4, 64}, :f32)
        kv_sh = Nx.template({1, 32, 1, 64}, :f32)

        g_sh =
          DarkFlameMaster.to_graph(&bshd_shared_repeat_kv_transpose/2, [q_sh, kv_sh],
            device: device
          )

        assert_well_formed_graph!(g_sh)

        assert [
                 {:flash_attention,
                  %{
                    q_layout: :bshd,
                    k_layout: :bshd,
                    v_layout: :bshd,
                    o_layout: :bshd,
                    heads: 4,
                    kv_heads: 1
                  }}
               ] = g_sh.stages
      end

      # Mixed K != V layout with causal mask
      q_c = Nx.template({2, 48, 4, 64}, :f32)
      k_c = Nx.template({2, 4, 48, 64}, :f32)
      v_c = Nx.template({2, 48, 4, 64}, :f32)

      g_knv =
        DarkFlameMaster.to_graph(&mixed_fa_k_ne_v_causal_nonsquare/3, [q_c, k_c, v_c],
          device: :gpu
        )

      assert_well_formed_graph!(g_knv)

      assert [
               {:flash_attention,
                %{
                  q_layout: :bshd,
                  k_layout: :bhsd,
                  v_layout: :bshd,
                  o_layout: :bshd,
                  mask_kind: :causal,
                  seq: 48,
                  kv_seq: 48,
                  head_dim: 64
                }}
             ] = g_knv.stages

      # Mixed K != V layout with additive bias mask and non-square Sq != Skv != D
      q_nb = Nx.template({2, 4, 36, 64}, :f32)
      k_nb = Nx.template({2, 48, 4, 64}, :f32)
      v_nb = Nx.template({2, 4, 48, 64}, :f32)
      km_nb = Nx.template({2, 1, 1, 48}, :u8)

      g_bias =
        DarkFlameMaster.to_graph(&mixed_fa_k_ne_v_additive_bias/4, [q_nb, k_nb, v_nb, km_nb],
          device: :gpu
        )

      assert_well_formed_graph!(g_bias)

      assert Enum.any?(
               g_bias.stages,
               &match?(
                 {:flash_attention,
                  %{
                    q_layout: :bhsd,
                    k_layout: :bshd,
                    v_layout: :bhsd,
                    o_layout: :bhsd,
                    mask_kind: :bias_mask,
                    seq: 36,
                    kv_seq: 48,
                    head_dim: 64
                  }},
                 &1
               )
             )
    end

    test "CPU executes mixed 4D/3D per-tensor FlashAttention layouts accurately" do
      key = Nx.Random.key(1101)
      {q_bs, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 32, 8, 64}, type: :f32)
      {k_bh, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 2, 48, 64}, type: :f32)
      {v_bh, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 2, 48, 64}, type: :f32)

      assert_close(
        DarkFlameMaster.jit_apply(&mixed_fa_qo_bshd_kv_bhsd_gqa/3, [q_bs, k_bh, v_bh],
          device: :cpu
        ),
        eval_ref(&mixed_fa_qo_bshd_kv_bhsd_gqa/3, [q_bs, k_bh, v_bh]),
        1.0e-4
      )

      {q_bh, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 4, 32, 64}, type: :f32)
      {k_bs, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 40, 4, 64}, type: :f32)
      {v_bs, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 40, 4, 64}, type: :f32)

      assert_close(
        DarkFlameMaster.jit_apply(&mixed_fa_q_bhsd_kv_bshd_o_bhsd/3, [q_bh, k_bs, v_bs],
          device: :cpu
        ),
        eval_ref(&mixed_fa_q_bhsd_kv_bshd_o_bhsd/3, [q_bh, k_bs, v_bs]),
        1.0e-4
      )

      {q3, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {32, 4, 64}, type: :f32)
      {k3, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {4, 32, 64}, type: :f32)
      {v3, _key} = Nx.Random.normal(key, 0.0, 0.3, shape: {32, 4, 64}, type: :f32)

      assert_close(
        DarkFlameMaster.jit_apply(&mixed_fa_3d_partial/3, [q3, k3, v3], device: :cpu),
        eval_ref(&mixed_fa_3d_partial/3, [q3, k3, v3]),
        1.0e-4
      )

      # Surviving-consumer transpose + returned k_t + K != V causal/bias on CPU
      {x_self, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 40, 6, 64}, type: :f32)
      {v_self, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 6, 40, 64}, type: :f32)

      assert_close(
        DarkFlameMaster.jit_apply(&self_attn_shared_transpose_residual/1, [x_self], device: :cpu),
        eval_ref(&self_attn_shared_transpose_residual/1, [x_self]),
        1.0e-4
      )

      {got_o, got_s} =
        DarkFlameMaster.jit_apply(&tied_qk_transpose_with_sum/2, [x_self, v_self], device: :cpu)

      {ref_o, ref_s} = eval_ref(&tied_qk_transpose_with_sum/2, [x_self, v_self])
      assert_close(got_o, ref_o, 1.0e-4)
      assert_close(got_s, ref_s, 1.0e-3)

      {k_rk, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 48, 3, 64}, type: :f32)
      {v_rk, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 48, 3, 64}, type: :f32)

      {got_rko, got_rkt} =
        DarkFlameMaster.jit_apply(&bshd_repeat_kv_returned_k_transpose/3, [x_self, k_rk, v_rk],
          device: :cpu
        )

      {ref_rko, ref_rkt} = eval_ref(&bshd_repeat_kv_returned_k_transpose/3, [x_self, k_rk, v_rk])
      assert_close(got_rko, ref_rko, 1.0e-4)
      assert_close(got_rkt, ref_rkt, 1.0e-5)

      {q_ns, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 48, 4, 64}, type: :f32)
      {k_ns, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 4, 48, 64}, type: :f32)
      {v_ns, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 48, 4, 64}, type: :f32)

      assert_close(
        DarkFlameMaster.jit_apply(&mixed_fa_k_ne_v_causal_nonsquare/3, [q_ns, k_ns, v_ns],
          device: :cpu
        ),
        eval_ref(&mixed_fa_k_ne_v_causal_nonsquare/3, [q_ns, k_ns, v_ns]),
        1.0e-4
      )

      {q_nb, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 4, 36, 64}, type: :f32)
      {k_nb, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 48, 4, 64}, type: :f32)
      {v_nb, _key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 4, 48, 64}, type: :f32)

      km_nb =
        Nx.less(Nx.iota({2, 1, 1, 48}, axis: 3), Nx.tensor([[[[40]]], [[[32]]]]))
        |> Nx.as_type(:u8)

      assert_close(
        DarkFlameMaster.jit_apply(&mixed_fa_k_ne_v_additive_bias/4, [q_nb, k_nb, v_nb, km_nb],
          device: :cpu
        ),
        eval_ref(&mixed_fa_k_ne_v_additive_bias/4, [q_nb, k_nb, v_nb, km_nb]),
        1.0e-4
      )

      # BHSD repeat_kv tied to Q + shared BSHD repeat_kv transpose on CPU
      {x_tied, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {1, 1, 32, 64}, type: :f32)

      for fun <- [&bhsd_repeat_kv_tied_qkv/1, &bhsd_repeat_kv_used_by_q_chain/1] do
        assert_close(
          DarkFlameMaster.jit_apply(fun, [x_tied], device: :cpu),
          eval_ref(fun, [x_tied]),
          1.0e-4
        )
      end

      {q_sh, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {1, 32, 4, 64}, type: :f32)
      {kv_sh, _key} = Nx.Random.normal(key, 0.0, 0.3, shape: {1, 32, 1, 64}, type: :f32)

      assert_close(
        DarkFlameMaster.jit_apply(&bshd_shared_repeat_kv_transpose/2, [q_sh, kv_sh],
          device: :cpu
        ),
        eval_ref(&bshd_shared_repeat_kv_transpose/2, [q_sh, kv_sh]),
        1.0e-4
      )
    end

    @tag :gpu
    test "live Metal GPU executes mixed 4D/3D prefill and multi-split decode FlashAttention accurately" do
      key = Nx.Random.key(2202)
      # Prefill Q/O BSHD + K/V BHSD (GQA)
      {q_pre, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 64, 8, 64}, type: :f32)
      {k_pre, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 2, 64, 64}, type: :f32)
      {v_pre, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 2, 64, 64}, type: :f32)

      assert_close(
        DarkFlameMaster.jit_apply(&mixed_fa_qo_bshd_kv_bhsd_gqa/3, [q_pre, k_pre, v_pre],
          device: :gpu
        ),
        eval_ref(&mixed_fa_qo_bshd_kv_bhsd_gqa/3, [q_pre, k_pre, v_pre]),
        2.0e-3
      )

      # Multi-split FlashDecode (s_q = 1, s_kv = 512) Q/O BSHD + K/V BHSD
      {q_dec, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {1, 1, 8, 64}, type: :f32)
      {k_dec, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {1, 2, 512, 64}, type: :f32)
      {v_dec, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {1, 2, 512, 64}, type: :f32)

      assert_close(
        DarkFlameMaster.jit_apply(&mixed_fa_qo_bshd_kv_bhsd_gqa/3, [q_dec, k_dec, v_dec],
          device: :gpu
        ),
        eval_ref(&mixed_fa_qo_bshd_kv_bhsd_gqa/3, [q_dec, k_dec, v_dec]),
        2.0e-3
      )

      # Q BHSD + K/V BSHD + O BHSD
      {q_bh, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 4, 32, 64}, type: :f32)
      {k_bs, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 48, 4, 64}, type: :f32)
      {v_bs, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 48, 4, 64}, type: :f32)

      assert_close(
        DarkFlameMaster.jit_apply(&mixed_fa_q_bhsd_kv_bshd_o_bhsd/3, [q_bh, k_bs, v_bs],
          device: :gpu
        ),
        eval_ref(&mixed_fa_q_bhsd_kv_bshd_o_bhsd/3, [q_bh, k_bs, v_bs]),
        2.0e-3
      )

      # Shared KV multi-consumer bypass
      {q_s, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 32, 4, 64}, type: :f32)
      {kv_s, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 32, 4, 64}, type: :f32)

      {got_a, got_b} =
        DarkFlameMaster.jit_apply(&mixed_fa_shared_kv_multi_consumer/2, [q_s, kv_s], device: :gpu)

      {ref_a, ref_b} = eval_ref(&mixed_fa_shared_kv_multi_consumer/2, [q_s, kv_s])
      assert_close(got_a, ref_a, 2.0e-3)
      assert_close(got_b, ref_b, 1.0e-4)

      # 3D partial transpose absorption
      {q3, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {32, 4, 64}, type: :f32)
      {k3, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {4, 32, 64}, type: :f32)
      {v3, _key} = Nx.Random.normal(key, 0.0, 0.3, shape: {32, 4, 64}, type: :f32)

      assert_close(
        DarkFlameMaster.jit_apply(&mixed_fa_3d_partial/3, [q3, k3, v3], device: :gpu),
        eval_ref(&mixed_fa_3d_partial/3, [q3, k3, v3]),
        2.0e-3
      )

      # Surviving-consumer transpose + returned k_t + K != V causal/bias on GPU
      {x_self, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 40, 6, 64}, type: :f32)
      {v_self, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 6, 40, 64}, type: :f32)

      assert_close(
        DarkFlameMaster.jit_apply(&self_attn_shared_transpose_residual/1, [x_self], device: :gpu),
        eval_ref(&self_attn_shared_transpose_residual/1, [x_self]),
        2.0e-3
      )

      {got_o, got_s} =
        DarkFlameMaster.jit_apply(&tied_qk_transpose_with_sum/2, [x_self, v_self], device: :gpu)

      {ref_o, ref_s} = eval_ref(&tied_qk_transpose_with_sum/2, [x_self, v_self])
      assert_close(got_o, ref_o, 2.0e-3)
      assert_close(got_s, ref_s, 1.0e-2)

      {k_rk, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 48, 3, 64}, type: :f32)
      {v_rk, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 48, 3, 64}, type: :f32)

      {got_rko, got_rkt} =
        DarkFlameMaster.jit_apply(&bshd_repeat_kv_returned_k_transpose/3, [x_self, k_rk, v_rk],
          device: :gpu
        )

      {ref_rko, ref_rkt} = eval_ref(&bshd_repeat_kv_returned_k_transpose/3, [x_self, k_rk, v_rk])
      assert_close(got_rko, ref_rko, 2.0e-3)
      assert_close(got_rkt, ref_rkt, 1.0e-5)

      {q_ns, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 48, 4, 64}, type: :f32)
      {k_ns, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 4, 48, 64}, type: :f32)
      {v_ns, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 48, 4, 64}, type: :f32)

      assert_close(
        DarkFlameMaster.jit_apply(&mixed_fa_k_ne_v_causal_nonsquare/3, [q_ns, k_ns, v_ns],
          device: :gpu
        ),
        eval_ref(&mixed_fa_k_ne_v_causal_nonsquare/3, [q_ns, k_ns, v_ns]),
        2.0e-3
      )

      {q_nb, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 4, 36, 64}, type: :f32)
      {k_nb, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 48, 4, 64}, type: :f32)
      {v_nb, _key} = Nx.Random.normal(key, 0.0, 0.3, shape: {2, 4, 48, 64}, type: :f32)

      km_nb =
        Nx.less(Nx.iota({2, 1, 1, 48}, axis: 3), Nx.tensor([[[[40]]], [[[32]]]]))
        |> Nx.as_type(:u8)

      assert_close(
        DarkFlameMaster.jit_apply(&mixed_fa_k_ne_v_additive_bias/4, [q_nb, k_nb, v_nb, km_nb],
          device: :gpu
        ),
        eval_ref(&mixed_fa_k_ne_v_additive_bias/4, [q_nb, k_nb, v_nb, km_nb]),
        2.0e-3
      )

      # BHSD repeat_kv tied to Q + shared BSHD repeat_kv transpose on GPU
      {x_tied, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {1, 1, 32, 64}, type: :f32)

      for fun <- [&bhsd_repeat_kv_tied_qkv/1, &bhsd_repeat_kv_used_by_q_chain/1] do
        assert_close(
          DarkFlameMaster.jit_apply(fun, [x_tied], device: :gpu),
          eval_ref(fun, [x_tied]),
          2.0e-3
        )
      end

      {q_sh, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {1, 32, 4, 64}, type: :f32)
      {kv_sh, _key} = Nx.Random.normal(key, 0.0, 0.3, shape: {1, 32, 1, 64}, type: :f32)

      assert_close(
        DarkFlameMaster.jit_apply(&bshd_shared_repeat_kv_transpose/2, [q_sh, kv_sh],
          device: :gpu
        ),
        eval_ref(&bshd_shared_repeat_kv_transpose/2, [q_sh, kv_sh]),
        2.0e-3
      )
    end
  end

  describe "post-matcher unary reduce prologue/epilogue fusion" do
    test "fuses unary prologue+epilogue into single :reduce stage while blocking multi-input producers and preserving high-level matchers" do
      f_l2 = fn x -> Nx.sqrt(Nx.add(Nx.sum(Nx.multiply(x, x), axes: [-1]), 1.0e-6)) end
      x_t = Nx.template({16, 128}, :f32)
      g_l2 = DarkFlameMaster.to_graph(f_l2, [x_t], device: :gpu)

      assert [{:reduce, %{op: :sum, prologue: %{}, epilogue: %{}}}] = g_l2.stages
      assert g_l2.temp_buffers == []
      assert Codegen.GPU.scratch_bytes(g_l2) == 0

      # Multi-input producer sum(x + y) MUST NOT fuse prologue (100% donation-safe)
      f_two = fn x, y -> Nx.sum(Nx.add(x, y), axes: [-1]) end
      g_two = DarkFlameMaster.to_graph(f_two, [x_t, x_t], device: :gpu)
      assert length(g_two.stages) == 2

      assert Enum.any?(g_two.stages, fn
               {:reduce, st} -> Map.get(st, :prologue) == nil
               _ -> false
             end)

      # High-level RMSNorm and Softmax matchers still fire ahead of unary reduce fusion
      f_rms = fn x, g ->
        ms = Nx.mean(Nx.multiply(x, x), axes: [-1], keep_axes: true)
        Nx.multiply(Nx.multiply(x, Nx.rsqrt(Nx.add(ms, 1.0e-5))), g)
      end

      g_rms = DarkFlameMaster.to_graph(f_rms, [x_t, Nx.template({128}, :f32)], device: :gpu)
      assert [{:rms_norm, _}] = g_rms.stages

      f_sm = fn x ->
        mx = Nx.reduce_max(x, axes: [-1], keep_axes: true)
        ex = Nx.exp(Nx.subtract(x, mx))
        Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
      end

      g_sm = DarkFlameMaster.to_graph(f_sm, [x_t], device: :gpu)
      assert [{:softmax, _}] = g_sm.stages

      # Donation analysis exercises full liveness/aliasing check on a donatable fused unary reduce:
      # 1) single-output same-byte {16, 1} -> {16} MUST NOT donate (reduce is out-of-place -> [-1]);
      # 2) multi-output graph donates dead independent input y -> [1, -1].
      g_don_single =
        DarkFlameMaster.to_graph(f_l2, [Nx.template({16, 1}, :f32)], device: :gpu)

      g_don_single = %{
        g_don_single
        | inputs: Enum.map(g_don_single.inputs, &Map.put(&1, :donatable?, true))
      }

      assert [-1] == Donation.plan(g_don_single)

      f_donate_pair = fn x, y ->
        {Nx.add(y, 1.0), Nx.sqrt(Nx.add(Nx.sum(Nx.multiply(x, x), axes: [-1]), 1.0e-6))}
      end

      g_don =
        DarkFlameMaster.to_graph(
          f_donate_pair,
          [Nx.template({16, 16}, :f32), Nx.template({16}, :f32)],
          device: :gpu
        )

      g_don = %{
        g_don
        | inputs: Enum.map(g_don.inputs, &Map.put(&1, :donatable?, true))
      }

      y_slot = Enum.find(g_don.inputs, &(&1.shape == {16})).slot
      assert [y_slot, -1] == Donation.plan(g_don)
    end

    test "CPU complex-domain reductions keep parallel elementwise stages unfused while preserving exact numerics" do
      key = Nx.Random.key(4404)
      {x_big, key} = Nx.Random.normal(key, 0.0, 0.4, shape: {512, 64}, type: :f32)
      {zr, key} = Nx.Random.normal(key, 0.0, 0.2, shape: {1024, 1024}, type: :f32)
      {zi, _key} = Nx.Random.normal(key, 0.0, 0.2, shape: {1024, 1024}, type: :f32)
      z_big = Nx.complex(zr, zi)

      # Complex-domain prologue/epilogue stay unfused on CPU so elementwise ops retain parallel dispatch
      f_cexp_sum = fn z -> Nx.sum(Nx.exp(z)) end
      g_cexp = DarkFlameMaster.to_graph(f_cexp_sum, [z_big], device: :cpu)
      assert [:fused_elem, :reduce] = Enum.map(g_cexp.stages, &elem(&1, 0))
      src_cexp = DarkFlameMaster.to_mojo(f_cexp_sum, [z_big], device: :cpu)
      assert src_cexp =~ "_dfm_cpu_par_range("

      f_cepi = fn z -> Nx.abs(Nx.sum(z, axes: [-1])) end
      g_cepi = DarkFlameMaster.to_graph(f_cepi, [Nx.template({1_048_576, 2}, :c64)], device: :cpu)
      assert [:reduce, :fused_elem] = Enum.map(g_cepi.stages, &elem(&1, 0))

      f_real_c64 = fn t -> Nx.real(Nx.sum(Nx.as_type(t, :c64))) end
      g_rc = DarkFlameMaster.to_graph(f_real_c64, [Nx.template({512, 64}, :f32)], device: :cpu)
      assert [:fused_elem, :reduce, :fused_elem] = Enum.map(g_rc.stages, &elem(&1, 0))

      assert_close(
        DarkFlameMaster.jit_apply(f_real_c64, [x_big], device: :cpu),
        eval_ref(f_real_c64, [x_big]),
        1.0e-3
      )

      f_abs_cexp = fn t ->
        i = Nx.complex(0.0, 1.0)
        Nx.abs(Nx.sum(Nx.exp(Nx.multiply(Nx.as_type(t, :c64), i)), axes: [-1]))
      end

      assert_close(
        DarkFlameMaster.jit_apply(f_abs_cexp, [x_big], device: :cpu),
        eval_ref(f_abs_cexp, [x_big]),
        1.0e-3
      )

      compiled_dyn =
        DarkFlameMaster.compile(f_abs_cexp, [DarkFlameMaster.dyn({:m, :k}, :f32)], device: :cpu)

      for {m, k} <- [{8, 16}, {512, 64}] do
        {xd, _} = Nx.Random.normal(Nx.Random.key(m * 31 + k), 0.0, 0.4, shape: {m, k}, type: :f32)
        assert_close(compiled_dyn.(xd), eval_ref(f_abs_cexp, [xd]), 1.0e-3)
      end
    end

    test "CPU SIMD vectorization of unary sum prologues preserves 0B temp and exact f32/f64 lane fold order for >= 32768 elements" do
      key = Nx.Random.key(5505)

      # Exact bit-for-bit identity against 2-stage unfused SIMD _vsum (including non-_RW-multiple tails)
      for {dtype, shape, f_fused, f_unfused} <- [
            {:f32, {4096, 64}, fn x -> Nx.sum(Nx.abs(x), axes: [-1]) end,
             fn x ->
               tmp = Nx.abs(x)
               {Nx.sum(tmp, axes: [-1]), tmp}
             end},
            {:f32, {4096, 67}, fn x -> Nx.sum(Nx.abs(x), axes: [-1]) end,
             fn x ->
               tmp = Nx.abs(x)
               {Nx.sum(tmp, axes: [-1]), tmp}
             end},
            {:f64, {4096, 67}, fn x -> Nx.sum(Nx.abs(x), axes: [-1]) end,
             fn x ->
               tmp = Nx.abs(x)
               {Nx.sum(tmp, axes: [-1]), tmp}
             end},
            {:f32, {1027, 67}, fn x -> Nx.sum(Nx.exp(x)) end,
             fn x ->
               tmp = Nx.exp(x)
               {Nx.sum(tmp), tmp}
             end},
            {:f64, {256, 256}, fn x -> Nx.sum(Nx.exp(x)) end,
             fn x ->
               tmp = Nx.exp(x)
               {Nx.sum(tmp), tmp}
             end}
          ] do
        {x, _} = Nx.Random.normal(key, 0.0, 0.5, shape: shape, type: dtype)
        g = DarkFlameMaster.to_graph(f_fused, [x], device: :cpu)
        assert [{:reduce, %{op: :sum, prologue: %{simd?: true}}}] = g.stages
        assert g.temp_buffers == []

        src = DarkFlameMaster.to_mojo(f_fused, [x], device: :cpu)
        assert src =~ "var _vsum = SIMD["
        assert src =~ "unsafe_load[width=_RW_"

        got_fused =
          DarkFlameMaster.jit_apply(f_fused, [x], device: :cpu)
          |> Nx.backend_copy(Nx.BinaryBackend)

        {got_unfused, _tmp} =
          DarkFlameMaster.jit_apply(f_unfused, [x], device: :cpu)

        got_unfused = Nx.backend_copy(got_unfused, Nx.BinaryBackend)
        assert Nx.to_binary(got_fused) == Nx.to_binary(got_unfused)
      end

      # FMA-contracted sum(x * x, axes: [-1]) stays on SIMD _vsum with 0B temp and tight ULP bound
      for {dtype, shape} <- [{:f32, {4096, 67}}, {:f64, {4096, 67}}] do
        {x, _} = Nx.Random.normal(key, 0.0, 0.5, shape: shape, type: dtype)
        f_sq = fn t -> Nx.sum(Nx.multiply(t, t), axes: [-1]) end

        f_sq_unfused = fn t ->
          tmp = Nx.multiply(t, t)
          {Nx.sum(tmp, axes: [-1]), tmp}
        end

        g = DarkFlameMaster.to_graph(f_sq, [x], device: :cpu)
        assert [{:reduce, %{op: :sum, prologue: %{simd?: true}}}] = g.stages
        assert g.temp_buffers == []
        src = DarkFlameMaster.to_mojo(f_sq, [x], device: :cpu)
        assert src =~ "var _vsum = SIMD["
        assert src =~ "unsafe_load[width=_RW_"

        got_f =
          DarkFlameMaster.jit_apply(f_sq, [x], device: :cpu) |> Nx.backend_copy(Nx.BinaryBackend)

        {got_u, _} = DarkFlameMaster.jit_apply(f_sq_unfused, [x], device: :cpu)
        got_u = Nx.backend_copy(got_u, Nx.BinaryBackend)

        # Positive summands (x * x >= 0) with identical _RW lane fold order differ by at most a few ULPs from FMA contraction
        assert max_ulp_distance(got_f, got_u) <= 8
      end

      # Few-row fused prologue (outer < 64, total >= 32768) still dispatches across rows in parallel
      f_few_rows = fn t -> Nx.sum(Nx.exp(t), axes: [-1]) end
      x_few = Nx.iota({8, 16384}, type: :f32) |> Nx.multiply(1.0e-5)
      src_few = DarkFlameMaster.to_mojo(f_few_rows, [x_few], device: :cpu)
      assert src_few =~ "_osz_"
      assert src_few =~ ">= 2 and _osz_"

      {ref_few, _} =
        DarkFlameMaster.jit_apply(
          fn t ->
            tmp = Nx.exp(t)
            {Nx.sum(tmp, axes: [-1]), tmp}
          end,
          [x_few],
          device: :cpu
        )

      got_few =
        DarkFlameMaster.jit_apply(f_few_rows, [x_few], device: :cpu)
        |> Nx.backend_copy(Nx.BinaryBackend)

      assert Nx.to_binary(got_few) == Nx.to_binary(Nx.backend_copy(ref_few, Nx.BinaryBackend))

      # Large CPU non-sum, <=32767 static total, dynamic row-count, non-contiguous, and f16/bf16/int
      # reductions keep SIMD producers unfused rather than scalarizing or serializing the prologue.
      for {fun, tmpl} <- [
            {fn t -> Nx.reduce_max(Nx.exp(t)) end, Nx.template({256, 256}, :f32)},
            {fn t -> Nx.sum(Nx.exp(t), axes: [-1]) end, Nx.template({32, 1000}, :f32)},
            {fn t -> Nx.sum(Nx.exp(t), axes: [-1]) end, DarkFlameMaster.dyn({:m, :n}, :f32)},
            {fn t -> Nx.sum(Nx.exp(t), axes: [0]) end, Nx.template({256, 256}, :f32)},
            {fn t -> Nx.sum(Nx.exp(t), axes: [-1]) end, Nx.template({256, 256}, :f16)},
            {fn t -> Nx.sum(Nx.multiply(t, 2), axes: [-1]) end, Nx.template({256, 256}, :s32)}
          ] do
        g_unf = DarkFlameMaster.to_graph(fun, [tmpl], device: :cpu)
        assert [:fused_elem, :reduce] = Enum.map(g_unf.stages, &elem(&1, 0))
      end

      # Verify {32, 1000} sum(exp(x), axes: [-1]) retains vectorize[...] on CPU
      src_32k =
        DarkFlameMaster.to_mojo(
          fn t -> Nx.sum(Nx.exp(t), axes: [-1]) end,
          [Nx.template({32, 1000}, :f32)],
          device: :cpu
        )

      assert src_32k =~ "vectorize["

      # Real-domain reductions with complex boundary input/output stay on parallel SIMD/worker path
      {x_row, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {4096, 64}, type: :f32)
      {x_full, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {1024, 1024}, type: :f32)
      {zr, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {1024, 1024}, type: :f32)
      {zi, _key} = Nx.Random.normal(key, 0.0, 0.5, shape: {1024, 1024}, type: :f32)
      z_big = Nx.complex(zr, zi)

      # Non-trivial varying unit-scale magnitudes so product(abs(z)) exercises actual multiplications
      phase = Nx.iota({1024, 1024}, type: :f32) |> Nx.multiply(1.0e-4)
      scale = Nx.add(1.0, Nx.multiply(Nx.sin(phase), 1.0e-4))
      z_unit = Nx.complex(Nx.multiply(scale, Nx.cos(phase)), Nx.multiply(scale, Nx.sin(phase)))

      for {inp, f_fused, f_unfused, expect_vsum?} <- [
            {x_row, fn t -> Nx.as_type(Nx.sum(t, axes: [-1]), :c64) end,
             fn t ->
               tmp = Nx.sum(t, axes: [-1])
               {Nx.as_type(tmp, :c64), tmp}
             end, true},
            {x_full, fn t -> Nx.as_type(Nx.sum(t), :c64) end,
             fn t ->
               tmp = Nx.sum(t)
               {Nx.as_type(tmp, :c64), tmp}
             end, true},
            {z_big, fn z -> Nx.reduce_max(Nx.abs(z)) end,
             fn z ->
               tmp = Nx.abs(z)
               {Nx.reduce_max(tmp), tmp}
             end, false},
            {z_unit, fn z -> Nx.product(Nx.abs(z)) end,
             fn z ->
               tmp = Nx.abs(z)
               {Nx.product(tmp), tmp}
             end, false}
          ] do
        g_cb = DarkFlameMaster.to_graph(f_fused, [inp], device: :cpu)
        assert [{:reduce, _}] = g_cb.stages
        src_cb = DarkFlameMaster.to_mojo(f_fused, [inp], device: :cpu)
        assert src_cb =~ "def _pw_"
        if expect_vsum?, do: assert(src_cb =~ "var _vsum = SIMD[")

        got_cb =
          DarkFlameMaster.jit_apply(f_fused, [inp], device: :cpu)
          |> Nx.backend_copy(Nx.BinaryBackend)

        {ref_cb, _} = DarkFlameMaster.jit_apply(f_unfused, [inp], device: :cpu)
        assert Nx.to_binary(got_cb) == Nx.to_binary(Nx.backend_copy(ref_cb, Nx.BinaryBackend))
      end
    end

    test "non-identity broadcast axes are never folded into unary reduce prologues on CPU" do
      run_permuted_broadcast_reduce_check(:cpu)
    end

    @tag :gpu
    test "non-identity broadcast axes are never folded into unary reduce prologues on GPU" do
      run_permuted_broadcast_reduce_check(:gpu)
    end

    test "CPU unary reduce fusion matches reference across L2 norm, exp sum, NaN max/min, narrowing casts, empty axis, and dynamic shapes" do
      run_reduce_suite(:cpu)
    end

    @tag :gpu
    test "live Metal GPU unary reduce fusion matches reference across L2 norm, exp sum, NaN max/min, narrowing casts, empty axis, and dynamic shapes" do
      run_reduce_suite(:gpu)

      # Runtime-empty dynamic reduction axes with fused unary prologue must guard first_prep
      # and store identity/epilogue (never reading OOB or computing exp(0) = 1)
      f_dyn_empty = fn x -> Nx.sum(Nx.exp(x), axes: [0]) end
      f_dyn_empty_epi = fn x -> Nx.add(Nx.sum(Nx.exp(x), axes: [0]), 5.0) end

      g_de =
        DarkFlameMaster.to_graph(f_dyn_empty, [DarkFlameMaster.dyn({:n, 2}, :f32)], device: :gpu)

      assert [{:reduce, %{prologue: %{}}}] = g_de.stages

      # Invoke compiled {N, 2} GPU kernel directly at N = 0 to verify runtime _rtot == 0 guard
      for {fun, expected} <- [
            {f_dyn_empty, Nx.tensor([0.0, 0.0], type: :f32)},
            {f_dyn_empty_epi, Nx.tensor([5.0, 5.0], type: :f32)}
          ] do
        g_n0 = DarkFlameMaster.to_graph(fun, [DarkFlameMaster.dyn({:n, 2}, :f32)], device: :gpu)
        src_n0 = DarkFlameMaster.Codegen.GPU.generate(g_n0)
        assert src_n0 =~ "if _rtot > 0:"
        {:ok, %{ctx: ctx_n0, ref: ref_n0}} = DarkFlameMaster.GPU.compile_kernel(src_n0)

        {:ok, [out_bin]} =
          DarkFlameMaster.GPU.invoke(ctx_n0, ref_n0, [<<0::32>>], [8], 0, {0}, :host)

        assert_close(Nx.from_binary(out_bin, :f32), expected, 0.0)
      end

      nonempty_42 = Nx.tensor([[0.0, 1.0], [0.5, -0.5], [1.0, 0.0], [-1.0, 0.25]], type: :f32)

      # End-to-end sliced runtime-empty reduction axis {n - 1, 2} at n = 1 (and non-empty n = 4)
      f_slice_empty = fn x ->
        n = Nx.axis_size(x, 0)
        Nx.slice(x, [0, 0], [n - 1, 2]) |> Nx.exp() |> Nx.sum(axes: [0])
      end

      f_slice_empty_epi = fn x ->
        n = Nx.axis_size(x, 0)
        Nx.add(Nx.slice(x, [0, 0], [n - 1, 2]) |> Nx.exp() |> Nx.sum(axes: [0]), 5.0)
      end

      g_se =
        DarkFlameMaster.to_graph(f_slice_empty, [DarkFlameMaster.dyn({:n, 2}, :f32)],
          device: :gpu
        )

      assert [:view_alias, {:reduce, %{prologue: %{}}}] =
               Enum.map(g_se.stages, fn
                 {:reduce, st} -> {:reduce, st}
                 {tag, _} -> tag
               end)

      c_se =
        DarkFlameMaster.compile(f_slice_empty, [DarkFlameMaster.dyn({:n, 2}, :f32)], device: :gpu)

      c_se_epi =
        DarkFlameMaster.compile(f_slice_empty_epi, [DarkFlameMaster.dyn({:n, 2}, :f32)],
          device: :gpu
        )

      one_row = Nx.tensor([[3.0, 4.0]], type: :f32)
      assert_close(c_se.(one_row), Nx.tensor([0.0, 0.0], type: :f32), 0.0)
      assert_close(c_se_epi.(one_row), Nx.tensor([5.0, 5.0], type: :f32), 0.0)
      assert_close(c_se.(nonempty_42), eval_ref(f_slice_empty, [nonempty_42]), 1.0e-4)
      assert_close(c_se_epi.(nonempty_42), eval_ref(f_slice_empty_epi, [nonempty_42]), 1.0e-4)
    end

    @tag :gpu
    test "live Metal GPU GQA multi-split zero-mass splits exercise both parallel and serial GQA epilogues" do
      # Exercises both _dfm_flash_gqa_par_finish (USE_PAR_EPILOGUE=True: G=4, D=64)
      # and _dfm_flash_gqa_reduce_store (USE_PAR_EPILOGUE=False: G=8, D=256) with gl == 0 splits.
      gqa_decode = fn q, k, v ->
        {b, hq, sq, d} = Nx.shape(q)
        {_b, hkv, _skv, _d} = Nx.shape(k)
        g = div(hq, hkv)
        scale = Nx.rsqrt(Nx.as_type(d, Nx.type(q)))
        q5 = Nx.reshape(q, {b, hkv, g, sq, d})
        scores = Nx.multiply(Nx.dot(q5, [4], [0, 1], k, [3], [0, 1]), scale)
        max_s = Nx.reduce_max(scores, axes: [-1], keep_axes: true)
        exp_s = Nx.exp(Nx.subtract(scores, max_s))
        probs = Nx.divide(exp_s, Nx.sum(exp_s, axes: [-1], keep_axes: true))
        Nx.dot(probs, [4], [0, 1], v, [2], [0, 1]) |> Nx.reshape({b, hq, sq, d})
      end

      neg_inf = Nx.Constants.neg_infinity(:f32)

      for {hq, d} <- [{4, 64}, {8, 256}] do
        skv = 256

        tmpls = [
          Nx.template({1, hq, 1, d}, :f32),
          Nx.template({1, 1, skv, d}, :f32),
          Nx.template({1, 1, skv, d}, :f32)
        ]

        graph = DarkFlameMaster.to_graph(gqa_decode, tmpls, device: :gpu)
        assert [{:flash_attention, %{heads: ^hq, kv_heads: 1, head_dim: ^d}}] = graph.stages

        src = DarkFlameMaster.Codegen.GPU.generate(graph, target_accelerator: "nvidia:sm_90a")
        assert src =~ "_dfm_gpu_flash_decode_gqa_split["
        assert src =~ "_dfm_gpu_flash_decode_combine["

        scratch_bytes =
          DarkFlameMaster.Codegen.GPU.scratch_bytes(graph, target_accelerator: "nvidia:sm_90a")

        {:ok, %{ctx: ctx, ref: ref}} = DarkFlameMaster.GPU.compile_kernel(src)

        q =
          Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, hq, 1, d})
          |> Nx.put_slice([0, 0, 0, 0], Nx.broadcast(Nx.tensor(1.0, type: :f32), {1, hq, 1, 1}))

        v = Nx.iota({1, 1, skv, 1}, axis: 2, type: :f32) |> Nx.broadcast({1, 1, skv, d})
        q_bin = Nx.to_binary(q)
        v_bin = Nx.to_binary(v)
        out_bytes = hq * d * 4

        for {label, valid_range, expect_val} <- [
              {"first_split_neg_inf", 64..255, 159.5},
              {"last_split_neg_inf", 0..191, 95.5},
              {"all_splits_neg_inf", nil, :nan}
            ] do
          k_col =
            for i <- 0..(skv - 1) do
              if valid_range != nil and i in valid_range,
                do: Nx.tensor(0.0, type: :f32),
                else: neg_inf
            end
            |> Nx.stack()
            |> Nx.reshape({1, 1, skv, 1})

          k =
            Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 1, skv, d})
            |> Nx.put_slice([0, 0, 0, 0], k_col)

          {:ok, [out_bin]} =
            DarkFlameMaster.GPU.invoke(
              ctx,
              ref,
              [q_bin, Nx.to_binary(k), v_bin],
              [out_bytes],
              scratch_bytes,
              {},
              :host
            )

          got = Nx.from_binary(out_bin, :f32) |> Nx.reshape({1, hq, 1, d})

          if expect_val == :nan do
            assert Nx.all(Nx.is_nan(got)) |> Nx.to_number() == 1,
                   "expected all NaN for G=#{hq}, D=#{d}, #{label}"
          else
            assert Nx.all(Nx.is_nan(got) |> Nx.logical_not()) |> Nx.to_number() == 1,
                   "zero-mass GQA split poisoned row for G=#{hq}, D=#{d}, #{label}"

            err = got |> Nx.subtract(expect_val) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
            assert err < 1.0e-3, "wrong value for G=#{hq}, D=#{d}, #{label}: max_err=#{err}"
          end
        end
      end
    end
  end

  defp run_reduce_suite(device) do
    key = Nx.Random.key(3303)
    {x, _key} = Nx.Random.normal(key, 0.0, 0.5, shape: {16, 128}, type: :f32)

    # 1. Prologue + epilogue L2 norm (block-parallel on GPU, row-parallel on CPU)
    f_l2 = fn t -> Nx.sqrt(Nx.add(Nx.sum(Nx.multiply(t, t), axes: [-1]), 1.0e-6)) end

    assert_close(
      DarkFlameMaster.jit_apply(f_l2, [x], device: device),
      eval_ref(f_l2, [x]),
      1.0e-4
    )

    # 2. Full scalar reduction with prologue + epilogue (1 output element)
    f_full = fn t -> Nx.log(Nx.sum(Nx.exp(t))) end

    assert_close(
      DarkFlameMaster.jit_apply(f_full, [x], device: device),
      eval_ref(f_full, [x]),
      1.0e-3
    )

    # 3. Non-contiguous axis reduction (axes: [0]) with prologue + epilogue
    f_ax0 = fn t -> Nx.multiply(Nx.reduce_max(Nx.abs(t), axes: [0]), 2.0) end

    assert_close(
      DarkFlameMaster.jit_apply(f_ax0, [x], device: device),
      eval_ref(f_ax0, [x]),
      1.0e-4
    )

    # 4. NaN propagation preserved in float reduce_max / reduce_min with prologue + narrowing int epilogue
    nan_val = Nx.divide(Nx.tensor(0.0, type: :f32), Nx.tensor(0.0, type: :f32))
    x_nan = Nx.put_slice(Nx.iota({4, 64}, type: :f32), [1, 17], Nx.reshape(nan_val, {1, 1}))
    f_max_nan = fn t -> Nx.add(Nx.reduce_max(Nx.abs(t), axes: [-1]), 1.0) end

    got_nan =
      DarkFlameMaster.jit_apply(f_max_nan, [x_nan], device: device)
      |> Nx.backend_copy(Nx.BinaryBackend)

    assert Nx.to_number(Nx.is_nan(got_nan[1])) == 1
    assert_close(got_nan[0], Nx.tensor(64.0, type: :f32), 1.0e-4)

    f_narrow = fn t -> Nx.as_type(Nx.reduce_max(Nx.multiply(t, 2.0), axes: [-1]), :s32) end
    got_narrow = DarkFlameMaster.jit_apply(f_narrow, [x], device: device)
    ref_narrow = eval_ref(f_narrow, [x])
    assert_close(got_narrow, ref_narrow, 0.0)

    # 5. Empty-axis reduction with epilogue must apply epilogue to identity value
    empty = Nx.tensor([], type: :f32) |> Nx.reshape({4, 0})
    f_empty = fn t -> Nx.add(Nx.sum(Nx.multiply(t, t), axes: [1]), 5.0) end
    got_empty = DarkFlameMaster.jit_apply(f_empty, [empty], device: device)
    assert_close(got_empty, Nx.broadcast(Nx.tensor(5.0, type: :f32), {4}), 1.0e-5)

    # 6. Dynamic shape reduction with prologue + epilogue
    compiled =
      DarkFlameMaster.compile(f_l2, [DarkFlameMaster.dyn({:m, :k}, :f32)], device: device)

    for {m, k} <- [{3, 17}, {8, 64}] do
      {xd, _} = Nx.Random.normal(Nx.Random.key(m * 100 + k), 0.0, 0.4, shape: {m, k}, type: :f32)
      assert_close(compiled.(xd), eval_ref(f_l2, [xd]), 1.0e-4)
    end
  end

  defp run_permuted_broadcast_reduce_check(device) do
    x = Nx.tensor([[1.0, 2.0], [3.0, 4.0]], type: :f32)

    f_direct = fn t ->
      Nx.Defn.Expr.broadcast(t, t, {2, 2}, [1, 0]) |> Nx.sum(axes: [0])
    end

    f_chained = fn t ->
      u = Nx.add(t, 1.0)
      Nx.Defn.Expr.broadcast(u, u, {2, 2}, [1, 0]) |> Nx.sum(axes: [0])
    end

    for {fun, expected} <- [
          {f_direct, Nx.tensor([3.0, 7.0], type: :f32)},
          {f_chained, Nx.tensor([5.0, 9.0], type: :f32)}
        ] do
      g = DarkFlameMaster.to_graph(fun, [x], device: device)
      refute match?([{:reduce, %{prologue: %{}}}], g.stages)

      assert_close(
        DarkFlameMaster.jit_apply(fun, [x], device: device),
        expected,
        1.0e-5
      )
    end
  end
end
