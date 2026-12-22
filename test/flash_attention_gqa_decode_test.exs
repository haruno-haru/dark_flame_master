defmodule DarkFlameMaster.FlashAttentionGqaDecodeTest do
  use ExUnit.Case, async: false

  import Nx.Defn

  alias DarkFlameMaster.Codegen

  defnp softmax_last(x) do
    m = Nx.reduce_max(x, axes: [-1], keep_axes: true)
    e = Nx.exp(Nx.subtract(x, m))
    Nx.divide(e, Nx.sum(e, axes: [-1], keep_axes: true))
  end

  defnp mha_4d_bhsd_causal(q, k, v) do
    {_b, _h, s, d} = Nx.shape(q)
    scale = Nx.rsqrt(Nx.as_type(d, Nx.type(q)))
    scores = Nx.multiply(Nx.dot(q, [3], [0, 1], k, [3], [0, 1]), scale)
    rows = Nx.iota({s, s}, axis: 0)
    cols = Nx.iota({s, s}, axis: 1)
    mask = Nx.less_equal(cols, rows)
    fill = Nx.Constants.neg_infinity(Nx.type(scores))
    masked = Nx.select(Nx.broadcast(mask, Nx.shape(scores), axes: [2, 3]), scores, fill)
    probs = softmax_last(masked)
    Nx.dot(probs, [3], [0, 1], v, [2], [0, 1])
  end

  defnp mha_4d_bhsd_bidir(q, kt, v) do
    {_b, _h, _s, d} = Nx.shape(q)
    scale = Nx.rsqrt(Nx.as_type(d, Nx.type(q)))
    scores = Nx.multiply(Nx.dot(q, [3], [0, 1], kt, [2], [0, 1]), scale)
    probs = softmax_last(scores)
    Nx.dot(probs, [3], [0, 1], v, [2], [0, 1])
  end

  defnp mha_4d_bshd_causal(q_bshd, k_bshd, v_bshd) do
    {_b, s, _h, d} = Nx.shape(q_bshd)
    q = Nx.transpose(q_bshd, axes: [0, 2, 1, 3])
    k = Nx.transpose(k_bshd, axes: [0, 2, 1, 3])
    v = Nx.transpose(v_bshd, axes: [0, 2, 1, 3])
    scale = Nx.rsqrt(Nx.as_type(d, Nx.type(q)))
    scores = Nx.multiply(Nx.dot(q, [3], [0, 1], k, [3], [0, 1]), scale)
    rows = Nx.iota({s, s}, axis: 0)
    cols = Nx.iota({s, s}, axis: 1)
    mask = Nx.less_equal(cols, rows)
    fill = Nx.Constants.neg_infinity(Nx.type(scores))
    masked = Nx.select(Nx.broadcast(mask, Nx.shape(scores), axes: [2, 3]), scores, fill)
    probs = softmax_last(masked)
    Nx.dot(probs, [3], [0, 1], v, [2], [0, 1]) |> Nx.transpose(axes: [0, 2, 1, 3])
  end

  defnp gqa_4d_repeat_causal(q, k, v) do
    {b, hkv, skv, d} = Nx.shape(k)
    hq = elem(Nx.shape(q), 1)
    sq = elem(Nx.shape(q), 2)
    g = div(hq, hkv)

    k_rep =
      k |> Nx.new_axis(2) |> Nx.broadcast({b, hkv, g, skv, d}) |> Nx.reshape({b, hq, skv, d})

    v_rep =
      v |> Nx.new_axis(2) |> Nx.broadcast({b, hkv, g, skv, d}) |> Nx.reshape({b, hq, skv, d})

    scale = Nx.rsqrt(Nx.as_type(d, Nx.type(q)))
    scores = Nx.multiply(Nx.dot(q, [3], [0, 1], k_rep, [3], [0, 1]), scale)
    rows = Nx.iota({sq, skv}, axis: 0)
    cols = Nx.iota({sq, skv}, axis: 1)
    mask = Nx.less_equal(cols, rows)
    fill = Nx.Constants.neg_infinity(Nx.type(scores))
    masked = Nx.select(Nx.broadcast(mask, Nx.shape(scores), axes: [2, 3]), scores, fill)
    probs = softmax_last(masked)
    Nx.dot(probs, [3], [0, 1], v_rep, [2], [0, 1])
  end

  defnp gqa_4d_bshd_repeat_causal(q_bshd, k_bshd, v_bshd) do
    {b, skv, hkv, d} = Nx.shape(k_bshd)
    hq = elem(Nx.shape(q_bshd), 2)
    sq = elem(Nx.shape(q_bshd), 1)
    g = div(hq, hkv)

    q = Nx.transpose(q_bshd, axes: [0, 2, 1, 3])
    k = Nx.transpose(k_bshd, axes: [0, 2, 1, 3])
    v = Nx.transpose(v_bshd, axes: [0, 2, 1, 3])

    k_rep =
      k |> Nx.new_axis(2) |> Nx.broadcast({b, hkv, g, skv, d}) |> Nx.reshape({b, hq, skv, d})

    v_rep =
      v |> Nx.new_axis(2) |> Nx.broadcast({b, hkv, g, skv, d}) |> Nx.reshape({b, hq, skv, d})

    scale = Nx.rsqrt(Nx.as_type(d, Nx.type(q)))
    scores = Nx.multiply(Nx.dot(q, [3], [0, 1], k_rep, [3], [0, 1]), scale)
    rows = Nx.iota({sq, skv}, axis: 0)
    cols = Nx.iota({sq, skv}, axis: 1)
    mask = Nx.less_equal(cols, rows)
    fill = Nx.Constants.neg_infinity(Nx.type(scores))
    masked = Nx.select(Nx.broadcast(mask, Nx.shape(scores), axes: [2, 3]), scores, fill)
    probs = softmax_last(masked)
    Nx.dot(probs, [3], [0, 1], v_rep, [2], [0, 1]) |> Nx.transpose(axes: [0, 2, 1, 3])
  end

  defnp bumblebee_bshd_gqa_causal(q_bshd, k_bshd, v_bshd) do
    {b, skv, hkv, d} = Nx.shape(k_bshd)
    hq = elem(Nx.shape(q_bshd), 2)
    sq = elem(Nx.shape(q_bshd), 1)
    g = div(hq, hkv)

    # Bumblebee repeats KV in BSHD layout BEFORE transposing to BHSD for Nx.dot
    k_rep =
      k_bshd
      |> Nx.reshape({b, skv, hkv, 1, d})
      |> Nx.broadcast({b, skv, hkv, g, d})
      |> Nx.reshape({b, skv, hq, d})

    v_rep =
      v_bshd
      |> Nx.reshape({b, skv, hkv, 1, d})
      |> Nx.broadcast({b, skv, hkv, g, d})
      |> Nx.reshape({b, skv, hq, d})

    q = Nx.transpose(q_bshd, axes: [0, 2, 1, 3])
    k = Nx.transpose(k_rep, axes: [0, 2, 1, 3])
    v = Nx.transpose(v_rep, axes: [0, 2, 1, 3])

    scale = Nx.rsqrt(Nx.as_type(d, Nx.type(q)))
    scores = Nx.multiply(Nx.dot(q, [3], [0, 1], k, [3], [0, 1]), scale)
    rows = Nx.iota({sq, skv}, axis: 0)
    cols = Nx.iota({sq, skv}, axis: 1)
    mask = Nx.less_equal(cols, rows)
    fill = Nx.Constants.neg_infinity(Nx.type(scores))
    masked = Nx.select(Nx.broadcast(mask, Nx.shape(scores), axes: [2, 3]), scores, fill)
    probs = softmax_last(masked)
    Nx.dot(probs, [3], [0, 1], v, [2], [0, 1]) |> Nx.transpose(axes: [0, 2, 1, 3])
  end

  defnp gqa_5d_native_causal(q, k, v) do
    {b, hkv, skv, d} = Nx.shape(k)
    hq = elem(Nx.shape(q), 1)
    sq = elem(Nx.shape(q), 2)
    g = div(hq, hkv)
    q5 = Nx.reshape(q, {b, hkv, g, sq, d})
    scale = Nx.rsqrt(Nx.as_type(d, Nx.type(q)))
    scores = Nx.multiply(Nx.dot(q5, [4], [0, 1], k, [3], [0, 1]), scale)
    rows = Nx.iota({sq, skv}, axis: 0)
    cols = Nx.iota({sq, skv}, axis: 1)
    mask = Nx.less_equal(cols, rows)
    fill = Nx.Constants.neg_infinity(Nx.type(scores))
    masked = Nx.select(Nx.broadcast(mask, Nx.shape(scores), axes: [3, 4]), scores, fill)
    probs = softmax_last(masked)
    Nx.dot(probs, [4], [0, 1], v, [2], [0, 1]) |> Nx.reshape({b, hq, sq, d})
  end

  defnp gqa_4d_mixed_f32_softmax(q, k, v) do
    {b, hkv, skv, d} = Nx.shape(k)
    hq = elem(Nx.shape(q), 1)
    sq = elem(Nx.shape(q), 2)
    g = div(hq, hkv)

    k_rep =
      k |> Nx.new_axis(2) |> Nx.broadcast({b, hkv, g, skv, d}) |> Nx.reshape({b, hq, skv, d})

    v_rep =
      v |> Nx.new_axis(2) |> Nx.broadcast({b, hkv, g, skv, d}) |> Nx.reshape({b, hq, skv, d})

    scale = Nx.rsqrt(Nx.as_type(d, :f32))
    scores = Nx.dot(q, [3], [0, 1], k_rep, [3], [0, 1]) |> Nx.as_type(:f32) |> Nx.multiply(scale)
    rows = Nx.iota({sq, skv}, axis: 0)
    cols = Nx.iota({sq, skv}, axis: 1)
    mask = Nx.less_equal(cols, rows)

    masked =
      Nx.select(
        Nx.broadcast(mask, Nx.shape(scores), axes: [2, 3]),
        scores,
        Nx.Constants.neg_infinity(:f32)
      )

    probs = softmax_last(masked) |> Nx.as_type(Nx.type(q))
    Nx.dot(probs, [3], [0, 1], v_rep, [2], [0, 1])
  end

  defnp mqa_4d_bcast_bidir(q, k, v) do
    {b, hq, _sq, d} = Nx.shape(q)
    skv = elem(Nx.shape(k), 2)
    k_rep = Nx.broadcast(k, {b, hq, skv, d})
    v_rep = Nx.broadcast(v, {b, hq, skv, d})
    scale = Nx.rsqrt(Nx.as_type(d, Nx.type(q)))
    scores = Nx.multiply(Nx.dot(q, [3], [0, 1], k_rep, [3], [0, 1]), scale)
    probs = softmax_last(scores)
    Nx.dot(probs, [3], [0, 1], v_rep, [2], [0, 1])
  end

  defnp gqa_chunked_prefill_causal(q, k, v) do
    {b, hkv, skv, d} = Nx.shape(k)
    hq = elem(Nx.shape(q), 1)
    sq = elem(Nx.shape(q), 2)
    g = div(hq, hkv)
    q5 = Nx.reshape(q, {b, hkv, g, sq, d})
    scale = Nx.rsqrt(Nx.as_type(d, Nx.type(q)))
    scores = Nx.multiply(Nx.dot(q5, [4], [0, 1], k, [3], [0, 1]), scale)
    rows = Nx.iota({sq, skv}, axis: 0)
    cols = Nx.iota({sq, skv}, axis: 1)
    mask = Nx.less_equal(cols, Nx.add(rows, skv - sq))
    fill = Nx.Constants.neg_infinity(Nx.type(scores))
    masked = Nx.select(Nx.broadcast(mask, Nx.shape(scores), axes: [3, 4]), scores, fill)
    probs = softmax_last(masked)
    Nx.dot(probs, [4], [0, 1], v, [2], [0, 1]) |> Nx.reshape({b, hq, sq, d})
  end

  defnp gqa_decode_unmasked(q, k, v) do
    {b, hkv, _skv, d} = Nx.shape(k)
    hq = elem(Nx.shape(q), 1)
    sq = elem(Nx.shape(q), 2)
    g = div(hq, hkv)
    q5 = Nx.reshape(q, {b, hkv, g, sq, d})
    scale = Nx.rsqrt(Nx.as_type(d, Nx.type(q)))
    scores = Nx.multiply(Nx.dot(q5, [4], [0, 1], k, [3], [0, 1]), scale)
    probs = softmax_last(scores)
    Nx.dot(probs, [4], [0, 1], v, [2], [0, 1]) |> Nx.reshape({b, hq, sq, d})
  end

  defnp gqa_decode_bshd_unmasked(q_bshd, k_bshd, v_bshd) do
    {b, skv, hkv, d} = Nx.shape(k_bshd)
    hq = elem(Nx.shape(q_bshd), 2)
    g = div(hq, hkv)
    q = Nx.transpose(q_bshd, axes: [0, 2, 1, 3])
    k = Nx.transpose(k_bshd, axes: [0, 2, 1, 3])
    v = Nx.transpose(v_bshd, axes: [0, 2, 1, 3])

    k_rep =
      k |> Nx.new_axis(2) |> Nx.broadcast({b, hkv, g, skv, d}) |> Nx.reshape({b, hq, skv, d})

    v_rep =
      v |> Nx.new_axis(2) |> Nx.broadcast({b, hkv, g, skv, d}) |> Nx.reshape({b, hq, skv, d})

    scale = Nx.rsqrt(Nx.as_type(d, Nx.type(q)))
    scores = Nx.multiply(Nx.dot(q, [3], [0, 1], k_rep, [3], [0, 1]), scale)
    probs = softmax_last(scores)
    Nx.dot(probs, [3], [0, 1], v_rep, [2], [0, 1]) |> Nx.transpose(axes: [0, 2, 1, 3])
  end

  defnp gqa_decode_masked(q, k, v, valid_mask) do
    {b, hkv, _skv, d} = Nx.shape(k)
    hq = elem(Nx.shape(q), 1)
    sq = elem(Nx.shape(q), 2)
    g = div(hq, hkv)
    q5 = Nx.reshape(q, {b, hkv, g, sq, d})
    scale = Nx.rsqrt(Nx.as_type(d, Nx.type(q)))
    scores = Nx.multiply(Nx.dot(q5, [4], [0, 1], k, [3], [0, 1]), scale)
    fill = Nx.Constants.neg_infinity(Nx.type(scores))
    m_bcast = Nx.broadcast(valid_mask, Nx.shape(scores))
    masked = Nx.select(m_bcast, scores, fill)
    probs = softmax_last(masked)
    Nx.dot(probs, [4], [0, 1], v, [2], [0, 1]) |> Nx.reshape({b, hq, sq, d})
  end

  defnp gqa_decode_bias_masked(q, k, v, bias_mask) do
    {b, hkv, _skv, d} = Nx.shape(k)
    hq = elem(Nx.shape(q), 1)
    sq = elem(Nx.shape(q), 2)
    g = div(hq, hkv)
    q5 = Nx.reshape(q, {b, hkv, g, sq, d})
    scale = Nx.rsqrt(Nx.as_type(d, Nx.type(q)))
    scores = Nx.multiply(Nx.dot(q5, [4], [0, 1], k, [3], [0, 1]), scale)
    masked = Nx.add(scores, Nx.broadcast(bias_mask, Nx.shape(scores)))
    probs = softmax_last(masked)
    Nx.dot(probs, [4], [0, 1], v, [2], [0, 1]) |> Nx.reshape({b, hq, sq, d})
  end

  defnp mha_4d_runtime_mask(q, k, v, rt_mask) do
    {_b, _h, _s, d} = Nx.shape(q)
    scale = Nx.rsqrt(Nx.as_type(d, Nx.type(q)))
    scores = Nx.multiply(Nx.dot(q, [3], [0, 1], k, [3], [0, 1]), scale)
    fill = Nx.Constants.neg_infinity(Nx.type(scores))
    masked = Nx.select(Nx.broadcast(rt_mask, Nx.shape(scores)), scores, fill)
    probs = softmax_last(masked)
    Nx.dot(probs, [3], [0, 1], v, [2], [0, 1])
  end

  defp rand_normal(key, mean, std, shape, dtype) do
    {t, next_key} = Nx.Random.normal(key, mean, std, shape: shape, type: :f32)
    {Nx.as_type(t, dtype), next_key}
  end

  defp ref_eval(fun, args) do
    f32_args =
      Enum.map(args, fn t ->
        if Nx.type(t) in [{:f, 16}, {:bf, 16}], do: Nx.as_type(t, :f32), else: t
      end)

    Nx.Defn.jit_apply(fun, f32_args, compiler: Nx.Defn.Evaluator)
  end

  defp assert_close(actual, expected, tol) do
    a = actual |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    e = expected |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    diff = a |> Nx.subtract(e) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
    assert diff <= tol, "expected max abs diff <= #{tol}, got #{diff}"
  end

  describe "4D FlashAttention, GQA/MQA, and FlashDecoding graph fusion & codegen" do
    test "fuses 4D MHA, GQA repeat_kv, MQA broadcast, 5D GQA, mixed f32 softmax, and BSHD absorption" do
      q = Nx.template({2, 16, 64, 64}, :f16)
      k_mha = Nx.template({2, 16, 64, 64}, :f16)
      k_gqa = Nx.template({2, 4, 64, 64}, :f16)
      k_mqa = Nx.template({2, 1, 64, 64}, :f16)

      # 4D MHA BHSD causal
      g_mha = DarkFlameMaster.to_graph(&mha_4d_bhsd_causal/3, [q, k_mha, k_mha], device: :gpu)

      assert [
               {:flash_attention,
                %{
                  batch: 2,
                  heads: 16,
                  kv_heads: 16,
                  seq: 64,
                  kv_seq: 64,
                  q_layout: :bhsd,
                  k_layout: :bhsd,
                  v_layout: :bhsd,
                  o_layout: :bhsd,
                  mask_kind: :causal
                }}
             ] = g_mha.stages

      # 4D MHA BSHD absorbs all 4 transposes
      q_bs = Nx.template({2, 64, 16, 64}, :f16)
      k_bs = Nx.template({2, 64, 16, 64}, :f16)
      g_bshd = DarkFlameMaster.to_graph(&mha_4d_bshd_causal/3, [q_bs, k_bs, k_bs], device: :gpu)

      assert [
               {:flash_attention,
                %{
                  batch: 2,
                  heads: 16,
                  kv_heads: 16,
                  q_layout: :bshd,
                  k_layout: :bshd,
                  v_layout: :bshd,
                  o_layout: :bshd,
                  mask_kind: :causal
                }}
             ] = g_bshd.stages

      # 4D GQA repeat_kv completely absorbs repeat broadcasts
      g_gqa = DarkFlameMaster.to_graph(&gqa_4d_repeat_causal/3, [q, k_gqa, k_gqa], device: :gpu)

      assert [
               {:flash_attention,
                %{
                  batch: 2,
                  heads: 16,
                  kv_heads: 4,
                  q_layout: :bhsd,
                  k_layout: :bhsd,
                  v_layout: :bhsd,
                  o_layout: :bhsd,
                  mask_kind: :causal
                }}
             ] = g_gqa.stages

      # 4D GQA BSHD absorbs both repeat_kv and all 4 transposes
      k_bs_gqa = Nx.template({2, 64, 4, 64}, :f16)

      g_gqa_bs =
        DarkFlameMaster.to_graph(&gqa_4d_bshd_repeat_causal/3, [q_bs, k_bs_gqa, k_bs_gqa],
          device: :gpu
        )

      assert [
               {:flash_attention,
                %{
                  batch: 2,
                  heads: 16,
                  kv_heads: 4,
                  q_layout: :bshd,
                  k_layout: :bshd,
                  v_layout: :bshd,
                  o_layout: :bshd,
                  mask_kind: :causal
                }}
             ] = g_gqa_bs.stages

      # Bumblebee direct-BSHD Nx.dot(..., [0, 2]) + BSHD repeat_kv fuses zero-transpose
      g_bb =
        DarkFlameMaster.to_graph(&bumblebee_bshd_gqa_causal/3, [q_bs, k_bs_gqa, k_bs_gqa],
          device: :gpu
        )

      assert [
               {:flash_attention,
                %{
                  batch: 2,
                  heads: 16,
                  kv_heads: 4,
                  q_layout: :bshd,
                  k_layout: :bshd,
                  v_layout: :bshd,
                  o_layout: :bshd,
                  mask_kind: :causal
                }}
             ] = g_bb.stages

      # 5D native GQA fuses and absorbs leading/trailing reshapes
      g_5d = DarkFlameMaster.to_graph(&gqa_5d_native_causal/3, [q, k_gqa, k_gqa], device: :gpu)

      assert [
               {:flash_attention,
                %{
                  batch: 2,
                  heads: 16,
                  kv_heads: 4,
                  q_layout: :bhsd,
                  k_layout: :bhsd,
                  v_layout: :bhsd,
                  o_layout: :bhsd,
                  mask_kind: :causal,
                  out_shape: {2, 16, 64, 64}
                }}
             ] = g_5d.stages

      # Mixed-precision f32 softmax fuses into f16 FlashAttention
      g_mix =
        DarkFlameMaster.to_graph(&gqa_4d_mixed_f32_softmax/3, [q, k_gqa, k_gqa], device: :gpu)

      assert [
               {:flash_attention,
                %{batch: 2, heads: 16, kv_heads: 4, type: {:f, 16}, mask_kind: :causal}}
             ] = g_mix.stages

      # MQA direct broadcast absorbs K/V expansion
      g_mqa = DarkFlameMaster.to_graph(&mqa_4d_bcast_bidir/3, [q, k_mqa, k_mqa], device: :gpu)

      assert [
               {:flash_attention, %{batch: 2, heads: 16, kv_heads: 1, mask_kind: :none}}
             ] = g_mqa.stages
    end

    test "fuses chunked prefill and KV-cache decode (short, split-K, masked, non-standard D) and rejects arbitrary prefill masks" do
      # Chunked prefill Sq=32, Skv=128 shifted bottom-right causal mask
      qc = Nx.template({2, 8, 32, 64}, :bf16)
      kc = Nx.template({2, 2, 128, 64}, :bf16)

      g_chunk =
        DarkFlameMaster.to_graph(&gqa_chunked_prefill_causal/3, [qc, kc, kc], device: :gpu)

      assert [
               {:flash_attention,
                %{batch: 2, heads: 8, kv_heads: 2, seq: 32, kv_seq: 128, mask_kind: :causal}}
             ] = g_chunk.stages

      # Short-context decode Skv=64 emits single-split decode with zero combine kernel
      qd_s = Nx.template({1, 16, 1, 80}, :f16)
      kd_s = Nx.template({1, 4, 64, 80}, :f16)
      g_dec_s = DarkFlameMaster.to_graph(&gqa_decode_unmasked/3, [qd_s, kd_s, kd_s], device: :gpu)
      assert [{:flash_attention, %{seq: 1, kv_seq: 64, head_dim: 80}}] = g_dec_s.stages
      src_s_metal = Codegen.GPU.generate(g_dec_s, target_accelerator: "apple-m5-metal4")
      assert src_s_metal =~ "_dfm_gpu_flash_decode_split["
      refute src_s_metal =~ "_dfm_gpu_flash_decode_combine["
      refute src_s_metal =~ "flash_attention("

      src_s_cuda = Codegen.GPU.generate(g_dec_s, target_accelerator: "sm_120")
      assert src_s_cuda =~ "_dfm_gpu_flash_decode_split["
      refute src_s_cuda =~ "_dfm_gpu_flash_decode_combine["

      # Masked decode Skv=512: Apple Metal uses single-launch BLOCK=512; CUDA uses GQA-grouped Split-K
      qd_l = Nx.template({2, 16, 1, 128}, :f16)
      kd_l = Nx.template({2, 4, 512, 128}, :f16)
      md_b = Nx.template({2, 1, 1, 1, 512}, :u8)

      g_dec_m =
        DarkFlameMaster.to_graph(&gqa_decode_masked/4, [qd_l, kd_l, kd_l, md_b], device: :gpu)

      assert [
               {:flash_attention,
                %{
                  seq: 1,
                  kv_seq: 512,
                  heads: 16,
                  kv_heads: 4,
                  mask_kind: :kv_mask,
                  mask_batched?: true
                }}
             ] = g_dec_m.stages

      src_m_metal = Codegen.GPU.generate(g_dec_m, target_accelerator: "apple-m5-metal4")
      assert src_m_metal =~ "_dfm_gpu_flash_decode_split["
      assert src_m_metal =~ "block_dim=512"
      refute src_m_metal =~ "_dfm_gpu_flash_decode_combine["

      src_m_cuda = Codegen.GPU.generate(g_dec_m, target_accelerator: "sm_120")
      assert src_m_cuda =~ "_dfm_gpu_flash_decode_gqa_split["
      assert src_m_cuda =~ "_dfm_gpu_flash_decode_combine["

      # Long-context masked decode Skv=4096 (> 2048) emits Split-K decode + combine on all targets
      kd_xl = Nx.template({2, 4, 4096, 128}, :f16)
      md_xl = Nx.template({2, 1, 1, 1, 4096}, :u8)

      g_dec_xl =
        DarkFlameMaster.to_graph(&gqa_decode_masked/4, [qd_l, kd_xl, kd_xl, md_xl], device: :gpu)

      src_xl_metal = Codegen.GPU.generate(g_dec_xl, target_accelerator: "apple-m5-metal4")
      assert src_xl_metal =~ "_dfm_gpu_flash_decode_split["
      assert src_xl_metal =~ "_dfm_gpu_flash_decode_combine["

      src_xl_cuda = Codegen.GPU.generate(g_dec_xl, target_accelerator: "sm_120")
      assert src_xl_cuda =~ "_dfm_gpu_flash_decode_gqa_split["
      assert src_xl_cuda =~ "_dfm_gpu_flash_decode_combine["

      # Arbitrary runtime 4D prefill mask MUST NOT unsafely fuse to FlashAttention
      q4 = Nx.template({2, 4, 64, 64}, :f32)
      rt_m = Nx.template({2, 1, 64, 64}, :u8)
      g_rt = DarkFlameMaster.to_graph(&mha_4d_runtime_mask/4, [q4, q4, q4, rt_m], device: :gpu)
      refute Enum.any?(g_rt.stages, &match?({:flash_attention, _}, &1))
    end
  end

  describe "4D FlashAttention and GQA/MQA GPU execution" do
    for {dt, tol} <- [{:f32, 1.5e-3}, {:f16, 0.015}, {:bf16, 0.05}] do
      @tag :gpu
      test "4D MHA and MQA match reference (#{dt})" do
        dt = unquote(dt)
        tol = unquote(tol)
        key = Nx.Random.key(901)

        # 4D MHA BHSD causal + BSHD causal + BHDS bidir
        {q, key} = rand_normal(key, 0.0, 0.35, {2, 8, 64, 64}, dt)
        {k, key} = rand_normal(key, 0.0, 0.35, {2, 8, 64, 64}, dt)
        {v, key} = rand_normal(key, 0.0, 0.35, {2, 8, 64, 64}, dt)

        out_bhsd =
          Nx.Defn.jit_apply(&mha_4d_bhsd_causal/3, [q, k, v],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert_close(out_bhsd, ref_eval(&mha_4d_bhsd_causal/3, [q, k, v]), tol)

        kt = Nx.transpose(k, axes: [0, 1, 3, 2])

        out_bidir =
          Nx.Defn.jit_apply(&mha_4d_bhsd_bidir/3, [q, kt, v],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert_close(out_bidir, ref_eval(&mha_4d_bhsd_bidir/3, [q, kt, v]), tol)

        q_bs = Nx.transpose(q, axes: [0, 2, 1, 3])
        k_bs = Nx.transpose(k, axes: [0, 2, 1, 3])
        v_bs = Nx.transpose(v, axes: [0, 2, 1, 3])

        out_bshd =
          Nx.Defn.jit_apply(&mha_4d_bshd_causal/3, [q_bs, k_bs, v_bs],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert_close(out_bshd, ref_eval(&mha_4d_bshd_causal/3, [q_bs, k_bs, v_bs]), tol)

        # 4D MQA
        {qg, key} = rand_normal(key, 0.0, 0.35, {2, 16, 64, 64}, dt)
        {km, key} = rand_normal(key, 0.0, 0.35, {2, 1, 64, 64}, dt)
        {vm, _key} = rand_normal(key, 0.0, 0.35, {2, 1, 64, 64}, dt)

        out_mqa =
          Nx.Defn.jit_apply(&mqa_4d_bcast_bidir/3, [qg, km, vm],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert_close(out_mqa, ref_eval(&mqa_4d_bcast_bidir/3, [qg, km, vm]), tol)
      end

      @tag :gpu
      test "4D GQA and chunked prefill match reference (#{dt})" do
        dt = unquote(dt)
        tol = unquote(tol)
        key = Nx.Random.key(905)

        # 4D GQA (repeat_kv, 5D native, BSHD)
        {qg, key} = rand_normal(key, 0.0, 0.35, {2, 16, 64, 64}, dt)
        {kg, key} = rand_normal(key, 0.0, 0.35, {2, 4, 64, 64}, dt)
        {vg, key} = rand_normal(key, 0.0, 0.35, {2, 4, 64, 64}, dt)

        out_gqa_rep =
          Nx.Defn.jit_apply(&gqa_4d_repeat_causal/3, [qg, kg, vg],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        ref_gqa = ref_eval(&gqa_4d_repeat_causal/3, [qg, kg, vg])
        assert_close(out_gqa_rep, ref_gqa, tol)

        out_gqa_5d =
          Nx.Defn.jit_apply(&gqa_5d_native_causal/3, [qg, kg, vg],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert_close(out_gqa_5d, ref_gqa, tol)

        qg_bs = Nx.transpose(qg, axes: [0, 2, 1, 3])
        kg_bs = Nx.transpose(kg, axes: [0, 2, 1, 3])
        vg_bs = Nx.transpose(vg, axes: [0, 2, 1, 3])

        out_gqa_bs =
          Nx.Defn.jit_apply(&gqa_4d_bshd_repeat_causal/3, [qg_bs, kg_bs, vg_bs],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert_close(out_gqa_bs, Nx.transpose(ref_gqa, axes: [0, 2, 1, 3]), tol)

        out_bb =
          Nx.Defn.jit_apply(&bumblebee_bshd_gqa_causal/3, [qg_bs, kg_bs, vg_bs],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert_close(out_bb, Nx.transpose(ref_gqa, axes: [0, 2, 1, 3]), tol)

        # Chunked prefill GQA (Sq=32, Skv=128, shifted bottom-right causal)
        {qc, key} = rand_normal(key, 0.0, 0.35, {2, 8, 32, 64}, dt)
        {kc, key} = rand_normal(key, 0.0, 0.35, {2, 2, 128, 64}, dt)
        {vc, _key} = rand_normal(key, 0.0, 0.35, {2, 2, 128, 64}, dt)

        out_chunk =
          Nx.Defn.jit_apply(&gqa_chunked_prefill_causal/3, [qc, kc, vc],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert_close(out_chunk, ref_eval(&gqa_chunked_prefill_causal/3, [qc, kc, vc]), tol)
      end
    end

    @tag :gpu
    test "mixed-precision f32 softmax GQA and non-causal 4D runtime mask match reference" do
      key = Nx.Random.key(902)
      {qg, key} = rand_normal(key, 0.0, 0.35, {2, 16, 64, 64}, :f16)
      {kg, key} = rand_normal(key, 0.0, 0.35, {2, 4, 64, 64}, :f16)
      {vg, key} = rand_normal(key, 0.0, 0.35, {2, 4, 64, 64}, :f16)

      out_mix =
        Nx.Defn.jit_apply(&gqa_4d_mixed_f32_softmax/3, [qg, kg, vg],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      assert Nx.type(out_mix) == {:f, 16}
      assert_close(out_mix, ref_eval(&gqa_4d_repeat_causal/3, [qg, kg, vg]), 0.015)

      # Non-causal upper-triangular 4D runtime mask (stays on generalized masked softmax)
      {q4, key} = rand_normal(key, 0.0, 0.35, {2, 4, 64, 64}, :f32)
      {k4, key} = rand_normal(key, 0.0, 0.35, {2, 4, 64, 64}, :f32)
      {v4, _key} = rand_normal(key, 0.0, 0.35, {2, 4, 64, 64}, :f32)
      rows = Nx.iota({64, 64}, axis: 0)
      cols = Nx.iota({64, 64}, axis: 1)
      upper0 = Nx.greater_equal(cols, rows)
      upper1 = Nx.less_equal(cols, rows)
      rt_mask = Nx.stack([upper0, upper1]) |> Nx.reshape({2, 1, 64, 64})

      out_rt =
        Nx.Defn.jit_apply(&mha_4d_runtime_mask/4, [q4, k4, v4, rt_mask],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      assert_close(out_rt, ref_eval(&mha_4d_runtime_mask/4, [q4, k4, v4, rt_mask]), 1.5e-3)
    end
  end

  describe "KV-Cache FlashDecoding GPU execution" do
    for {dt, tol} <- [{:f32, 5.0e-4}, {:f16, 0.01}, {:bf16, 0.04}] do
      @tag :gpu
      test "GQA short, Split-K, BSHD, and BHDS decode match reference (#{dt})" do
        dt = unquote(dt)
        tol = unquote(tol)
        key = Nx.Random.key(910)

        # 1. Short-context single-split decode (Skv=64, D=80 non-standard head dim)
        {qs, key} = rand_normal(key, 0.0, 0.4, {2, 16, 1, 80}, dt)
        {ks, key} = rand_normal(key, 0.0, 0.4, {2, 4, 64, 80}, dt)
        {vs, key} = rand_normal(key, 0.0, 0.4, {2, 4, 64, 80}, dt)

        out_s =
          Nx.Defn.jit_apply(&gqa_decode_unmasked/3, [qs, ks, vs],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert_close(out_s, ref_eval(&gqa_decode_unmasked/3, [qs, ks, vs]), tol)

        # 2. Long-context Split-K decode (Skv=512, D=128) in BHSD, BSHD, and BHDS
        {ql, key} = rand_normal(key, 0.0, 0.35, {2, 16, 1, 128}, dt)
        {kl, key} = rand_normal(key, 0.0, 0.35, {2, 4, 512, 128}, dt)
        {vl, key} = rand_normal(key, 0.0, 0.35, {2, 4, 512, 128}, dt)

        ref_l = ref_eval(&gqa_decode_unmasked/3, [ql, kl, vl])

        out_l =
          Nx.Defn.jit_apply(&gqa_decode_unmasked/3, [ql, kl, vl],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert_close(out_l, ref_l, tol)

        ql_bs = Nx.transpose(ql, axes: [0, 2, 1, 3])
        kl_bs = Nx.transpose(kl, axes: [0, 2, 1, 3])
        vl_bs = Nx.transpose(vl, axes: [0, 2, 1, 3])

        out_l_bs =
          Nx.Defn.jit_apply(&gqa_decode_bshd_unmasked/3, [ql_bs, kl_bs, vl_bs],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert_close(out_l_bs, Nx.transpose(ref_l, axes: [0, 2, 1, 3]), tol)

        # Pre-transposed K^T (:bhds) decode
        {qm, key} = rand_normal(key, 0.0, 0.35, {2, 8, 1, 64}, dt)
        {km_t, key} = rand_normal(key, 0.0, 0.35, {2, 8, 64, 256}, dt)
        {vm_l, _key} = rand_normal(key, 0.0, 0.35, {2, 8, 256, 64}, dt)

        out_bhds =
          Nx.Defn.jit_apply(&mha_4d_bhsd_bidir/3, [qm, km_t, vm_l],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert_close(out_bhds, ref_eval(&mha_4d_bhsd_bidir/3, [qm, km_t, vm_l]), tol)
      end

      @tag :gpu
      test "speculative causal and masked KV-cache decode match reference (#{dt})" do
        dt = unquote(dt)
        tol = unquote(tol)
        key = Nx.Random.key(915)

        # 1. Speculative multi-token decode (Sq=4, Skv=256, shifted causal)
        {qsp, key} = rand_normal(key, 0.0, 0.35, {2, 8, 4, 64}, dt)
        {ksp, key} = rand_normal(key, 0.0, 0.35, {2, 2, 256, 64}, dt)
        {vsp, key} = rand_normal(key, 0.0, 0.35, {2, 2, 256, 64}, dt)

        out_sp =
          Nx.Defn.jit_apply(&gqa_chunked_prefill_causal/3, [qsp, ksp, vsp],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert_close(out_sp, ref_eval(&gqa_chunked_prefill_causal/3, [qsp, ksp, vsp]), tol)

        # 2. Static pre-allocated KV-cache decode with shared and per-batch dynamic valid masks
        {ql, key} = rand_normal(key, 0.0, 0.35, {2, 16, 1, 128}, dt)
        {kl, key} = rand_normal(key, 0.0, 0.35, {2, 4, 512, 128}, dt)
        {vl, _key} = rand_normal(key, 0.0, 0.35, {2, 4, 512, 128}, dt)

        fn_shared =
          DarkFlameMaster.compile(
            &gqa_decode_masked/4,
            [
              Nx.template({2, 16, 1, 128}, dt),
              Nx.template({2, 4, 512, 128}, dt),
              Nx.template({2, 4, 512, 128}, dt),
              Nx.template({1, 1, 1, 1, 512}, :u8)
            ],
            device: :gpu
          )

        shared_mask = Nx.less(Nx.iota({512}), 219) |> Nx.reshape({1, 1, 1, 1, 512})

        assert_close(
          fn_shared.(ql, kl, vl, shared_mask),
          ref_eval(&gqa_decode_masked/4, [ql, kl, vl, shared_mask]),
          tol
        )

        fn_masked =
          DarkFlameMaster.compile(
            &gqa_decode_masked/4,
            [
              Nx.template({2, 16, 1, 128}, dt),
              Nx.template({2, 4, 512, 128}, dt),
              Nx.template({2, 4, 512, 128}, dt),
              Nx.template({2, 1, 1, 1, 512}, :u8)
            ],
            device: :gpu
          )

        for {len0, len1} <- [{17, 311}, {1, 512}] do
          idx = Nx.iota({512})
          m0 = Nx.less(idx, len0)
          m1 = Nx.less(idx, len1)
          vmask = Nx.stack([m0, m1]) |> Nx.reshape({2, 1, 1, 1, 512})
          out_m = fn_masked.(ql, kl, vl, vmask)
          assert_close(out_m, ref_eval(&gqa_decode_masked/4, [ql, kl, vl, vmask]), tol)
        end
      end
    end

    @tag :gpu
    test "D=256 Gemma-style decode and dynamic-shape prefill/decode work on GPU" do
      key = Nx.Random.key(920)
      {q256, key} = rand_normal(key, 0.0, 0.25, {1, 8, 1, 256}, :f16)
      {k256, key} = rand_normal(key, 0.0, 0.25, {1, 2, 384, 256}, :f16)
      {v256, key} = rand_normal(key, 0.0, 0.25, {1, 2, 384, 256}, :f16)

      out_256 =
        Nx.Defn.jit_apply(&gqa_decode_unmasked/3, [q256, k256, v256],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      assert_close(out_256, ref_eval(&gqa_decode_unmasked/3, [q256, k256, v256]), 0.015)

      # Dynamic B and S for 4D GQA prefill
      dyn_q = DarkFlameMaster.dyn({:b, 8, :s, 64}, :f16)
      dyn_kv = DarkFlameMaster.dyn({:b, 2, :s, 64}, :f16)

      fn_prefill =
        DarkFlameMaster.compile(&gqa_5d_native_causal/3, [dyn_q, dyn_kv, dyn_kv], device: :gpu)

      for {b, s} <- [{1, 64}, {3, 96}] do
        {qb, key} = rand_normal(key, 0.0, 0.35, {b, 8, s, 64}, :f16)
        {kb, key} = rand_normal(key, 0.0, 0.35, {b, 2, s, 64}, :f16)
        {vb, _} = rand_normal(key, 0.0, 0.35, {b, 2, s, 64}, :f16)

        assert_close(
          fn_prefill.(qb, kb, vb),
          ref_eval(&gqa_5d_native_causal/3, [qb, kb, vb]),
          0.015
        )
      end

      # Dynamic Skv for KV-cache decode (exercises both single-split Skv=64 and Split-K Skv=512 on one binary!)
      dyn_dq = DarkFlameMaster.dyn({:b, 16, 1, 128}, :f16)
      dyn_dkv = DarkFlameMaster.dyn({:b, 4, :skv, 128}, :f16)

      fn_decode =
        DarkFlameMaster.compile(&gqa_decode_unmasked/3, [dyn_dq, dyn_dkv, dyn_dkv], device: :gpu)

      for {b, skv} <- [{1, 64}, {2, 512}] do
        {qb, key} = rand_normal(key, 0.0, 0.35, {b, 16, 1, 128}, :f16)
        {kb, key} = rand_normal(key, 0.0, 0.35, {b, 4, skv, 128}, :f16)
        {vb, _} = rand_normal(key, 0.0, 0.35, {b, 4, skv, 128}, :f16)

        assert_close(
          fn_decode.(qb, kb, vb),
          ref_eval(&gqa_decode_unmasked/3, [qb, kb, vb]),
          0.015
        )
      end
    end

    @tag :gpu
    test "non-power-of-2 GQA (G=5, H_q=40, H_kv=8, D=128) prefill and Split-K masked decode in bf16" do
      key = Nx.Random.key(940)
      {q_bshd, key} = rand_normal(key, 0.0, 0.35, {1, 128, 40, 128}, :bf16)
      {k_bshd, key} = rand_normal(key, 0.0, 0.35, {1, 128, 8, 128}, :bf16)
      {v_bshd, key} = rand_normal(key, 0.0, 0.35, {1, 128, 8, 128}, :bf16)

      g_bshd =
        DarkFlameMaster.to_graph(&gqa_4d_bshd_repeat_causal/3, [q_bshd, k_bshd, v_bshd],
          device: :gpu
        )

      assert [
               {:flash_attention,
                %{
                  heads: 40,
                  kv_heads: 8,
                  q_layout: :bshd,
                  k_layout: :bshd,
                  v_layout: :bshd,
                  o_layout: :bshd
                }}
             ] = g_bshd.stages

      out_bshd =
        Nx.Defn.jit_apply(&gqa_4d_bshd_repeat_causal/3, [q_bshd, k_bshd, v_bshd],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      assert_close(
        out_bshd,
        ref_eval(&gqa_4d_bshd_repeat_causal/3, [q_bshd, k_bshd, v_bshd]),
        0.03
      )

      q_bhsd = Nx.transpose(q_bshd, axes: [0, 2, 1, 3])
      k_bhsd = Nx.transpose(k_bshd, axes: [0, 2, 1, 3])
      v_bhsd = Nx.transpose(v_bshd, axes: [0, 2, 1, 3])

      out_bhsd =
        Nx.Defn.jit_apply(&gqa_4d_repeat_causal/3, [q_bhsd, k_bhsd, v_bhsd],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      assert_close(out_bhsd, ref_eval(&gqa_4d_repeat_causal/3, [q_bhsd, k_bhsd, v_bhsd]), 0.03)

      {q_dec, key} = rand_normal(key, 0.0, 0.35, {1, 40, 1, 128}, :bf16)
      {k_dec, key} = rand_normal(key, 0.0, 0.35, {1, 8, 512, 128}, :bf16)
      {v_dec, _key} = rand_normal(key, 0.0, 0.35, {1, 8, 512, 128}, :bf16)
      valid_mask = Nx.less(Nx.iota({512}), 273) |> Nx.reshape({1, 1, 1, 1, 512})

      g_dec =
        DarkFlameMaster.to_graph(&gqa_decode_masked/4, [q_dec, k_dec, v_dec, valid_mask],
          device: :gpu
        )

      assert [{:flash_attention, %{heads: 40, kv_heads: 8, mask_kind: :kv_mask}}] = g_dec.stages

      out_dec =
        Nx.Defn.jit_apply(&gqa_decode_masked/4, [q_dec, k_dec, v_dec, valid_mask],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      assert_close(
        out_dec,
        ref_eval(&gqa_decode_masked/4, [q_dec, k_dec, v_dec, valid_mask]),
        0.02
      )
    end
  end

  describe "4D FlashAttention and GQA/MQA CPU fusion and execution" do
    test "fuses 4D MHA, BSHD, GQA, 5D GQA, and masked decode on CPU using C thread pool" do
      q = Nx.template({2, 8, 32, 64}, :f16)
      k_gqa = Nx.template({2, 2, 32, 64}, :f16)
      q_bs = Nx.template({2, 32, 8, 64}, :f16)
      k_bs = Nx.template({2, 32, 2, 64}, :f16)

      g_bhsd = DarkFlameMaster.to_graph(&gqa_5d_native_causal/3, [q, k_gqa, k_gqa], device: :cpu)

      assert [
               {:flash_attention,
                %{
                  batch: 2,
                  heads: 8,
                  kv_heads: 2,
                  q_layout: :bhsd,
                  k_layout: :bhsd,
                  v_layout: :bhsd,
                  o_layout: :bhsd,
                  mask_kind: :causal
                }}
             ] = g_bhsd.stages

      src_bhsd = Codegen.CPU.generate(g_bhsd)
      assert src_bhsd =~ "_dfm_cpu_flash_attention["
      assert src_bhsd =~ "_dfm_cpu_par_range("
      refute src_bhsd =~ "parallelize("
      refute src_bhsd =~ "num_physical_cores"
      refute Codegen.CPU.needs_cpu_ctx?(g_bhsd)

      g_bshd =
        DarkFlameMaster.to_graph(&gqa_4d_bshd_repeat_causal/3, [q_bs, k_bs, k_bs], device: :cpu)

      assert [
               {:flash_attention,
                %{
                  batch: 2,
                  heads: 8,
                  kv_heads: 2,
                  q_layout: :bshd,
                  k_layout: :bshd,
                  v_layout: :bshd,
                  o_layout: :bshd,
                  mask_kind: :causal
                }}
             ] = g_bshd.stages

      q_dec = Nx.template({1, 16, 1, 128}, :bf16)
      k_dec = Nx.template({1, 4, 256, 128}, :bf16)
      m_dec = Nx.template({1, 1, 1, 1, 256}, :u8)

      g_dec =
        DarkFlameMaster.to_graph(&gqa_decode_masked/4, [q_dec, k_dec, k_dec, m_dec], device: :cpu)

      assert [
               {:flash_attention,
                %{batch: 1, heads: 16, kv_heads: 4, seq: 1, kv_seq: 256, mask_kind: :kv_mask}}
             ] = g_dec.stages
    end

    for {dt, tol} <- [{:f32, 1.5e-3}, {:f16, 0.015}, {:bf16, 0.05}] do
      test "CPU FlashAttention matches reference across BHSD/BSHD/K_TR/GQA/MQA/masked decode (#{dt})" do
        dt = unquote(dt)
        tol = unquote(tol)
        key = Nx.Random.key(980)

        # 4D MHA BHSD causal + BHDS (K_TR) bidir + BSHD causal (s=32 >= 32 -> proven fused!)
        {q, key} = rand_normal(key, 0.0, 0.35, {2, 4, 32, 64}, dt)
        {k, key} = rand_normal(key, 0.0, 0.35, {2, 4, 32, 64}, dt)
        {v, key} = rand_normal(key, 0.0, 0.35, {2, 4, 32, 64}, dt)

        assert [
                 {:flash_attention,
                  %{
                    q_layout: :bhsd,
                    k_layout: :bhsd,
                    v_layout: :bhsd,
                    o_layout: :bhsd,
                    mask_kind: :causal
                  }}
               ] =
                 DarkFlameMaster.to_graph(&mha_4d_bhsd_causal/3, [q, k, v], device: :cpu).stages

        out_bhsd =
          Nx.Defn.jit_apply(&mha_4d_bhsd_causal/3, [q, k, v],
            compiler: DarkFlameMaster,
            device: :cpu
          )

        assert_close(out_bhsd, ref_eval(&mha_4d_bhsd_causal/3, [q, k, v]), tol)

        kt = Nx.transpose(k, axes: [0, 1, 3, 2])

        assert [
                 {:flash_attention,
                  %{
                    q_layout: :bhsd,
                    k_layout: :bhds,
                    v_layout: :bhsd,
                    o_layout: :bhsd,
                    mask_kind: :none
                  }}
               ] =
                 DarkFlameMaster.to_graph(&mha_4d_bhsd_bidir/3, [q, kt, v], device: :cpu).stages

        out_bidir =
          Nx.Defn.jit_apply(&mha_4d_bhsd_bidir/3, [q, kt, v],
            compiler: DarkFlameMaster,
            device: :cpu
          )

        assert_close(out_bidir, ref_eval(&mha_4d_bhsd_bidir/3, [q, kt, v]), tol)

        q_bs = Nx.transpose(q, axes: [0, 2, 1, 3])
        k_bs = Nx.transpose(k, axes: [0, 2, 1, 3])
        v_bs = Nx.transpose(v, axes: [0, 2, 1, 3])

        assert [
                 {:flash_attention,
                  %{
                    q_layout: :bshd,
                    k_layout: :bshd,
                    v_layout: :bshd,
                    o_layout: :bshd,
                    mask_kind: :causal
                  }}
               ] =
                 DarkFlameMaster.to_graph(&mha_4d_bshd_causal/3, [q_bs, k_bs, v_bs], device: :cpu).stages

        out_bshd =
          Nx.Defn.jit_apply(&mha_4d_bshd_causal/3, [q_bs, k_bs, v_bs],
            compiler: DarkFlameMaster,
            device: :cpu
          )

        assert_close(out_bshd, ref_eval(&mha_4d_bshd_causal/3, [q_bs, k_bs, v_bs]), tol)

        # 5D native GQA chunked prefill + MQA broadcast
        {qg, key} = rand_normal(key, 0.0, 0.35, {2, 8, 12, 64}, dt)
        {kg, key} = rand_normal(key, 0.0, 0.35, {2, 2, 32, 64}, dt)
        {vg, key} = rand_normal(key, 0.0, 0.35, {2, 2, 32, 64}, dt)

        assert [{:flash_attention, %{heads: 8, kv_heads: 2, seq: 12, kv_seq: 32}}] =
                 DarkFlameMaster.to_graph(&gqa_chunked_prefill_causal/3, [qg, kg, vg],
                   device: :cpu
                 ).stages

        out_chunk =
          Nx.Defn.jit_apply(&gqa_chunked_prefill_causal/3, [qg, kg, vg],
            compiler: DarkFlameMaster,
            device: :cpu
          )

        assert_close(out_chunk, ref_eval(&gqa_chunked_prefill_causal/3, [qg, kg, vg]), tol)

        # Masked KV-cache decode (partial mask + all-zero masked batch row -> NaN matching Nx)
        {qd, key} = rand_normal(key, 0.0, 0.35, {2, 8, 1, 72}, dt)
        {kd, key} = rand_normal(key, 0.0, 0.35, {2, 2, 128, 72}, dt)
        {vd, _key} = rand_normal(key, 0.0, 0.35, {2, 2, 128, 72}, dt)

        row0_mask = Nx.less(Nx.iota({128}), 37)
        row1_mask = Nx.broadcast(Nx.tensor(0, type: :u8), {128})
        mask_2b = Nx.stack([row0_mask, row1_mask], axis: 0) |> Nx.reshape({2, 1, 1, 1, 128})

        assert [{:flash_attention, %{mask_kind: :kv_mask, head_dim: 72}}] =
                 DarkFlameMaster.to_graph(&gqa_decode_masked/4, [qd, kd, vd, mask_2b],
                   device: :cpu
                 ).stages

        out_masked =
          Nx.Defn.jit_apply(&gqa_decode_masked/4, [qd, kd, vd, mask_2b],
            compiler: DarkFlameMaster,
            device: :cpu
          )

        # Batch 0 matches Evaluator reference
        ref_b0 =
          ref_eval(&gqa_decode_masked/4, [
            Nx.slice_along_axis(qd, 0, 1, axis: 0),
            Nx.slice_along_axis(kd, 0, 1, axis: 0),
            Nx.slice_along_axis(vd, 0, 1, axis: 0),
            Nx.reshape(row0_mask, {1, 1, 1, 1, 128})
          ])

        assert_close(Nx.slice_along_axis(out_masked, 0, 1, axis: 0), ref_b0, tol)

        # Batch 1 is 100% masked out -> NaN matching Nx Evaluator
        got_b1 = Nx.slice_along_axis(out_masked, 1, 1, axis: 0) |> Nx.as_type(:f32)
        assert Nx.to_number(Nx.all(Nx.is_nan(got_b1))) == 1
      end
    end

    test "CPU FlashAttention supports dynamic dims, head_dim > 256 heap fallback, and extreme negative scores" do
      key = Nx.Random.key(991)

      # Dynamic B and S on CPU
      dyn_q = DarkFlameMaster.dyn({:b, 8, :s, 64}, :f16)
      dyn_kv = DarkFlameMaster.dyn({:b, 2, :s, 64}, :f16)

      assert [{:flash_attention, %{heads: 8, kv_heads: 2, mask_kind: :causal}}] =
               DarkFlameMaster.to_graph(&gqa_5d_native_causal/3, [dyn_q, dyn_kv, dyn_kv],
                 device: :cpu
               ).stages

      fn_cpu =
        DarkFlameMaster.compile(&gqa_5d_native_causal/3, [dyn_q, dyn_kv, dyn_kv], device: :cpu)

      for {b, s} <- [{1, 16}, {2, 32}] do
        {qb, key} = rand_normal(key, 0.0, 0.35, {b, 8, s, 64}, :f16)
        {kb, key} = rand_normal(key, 0.0, 0.35, {b, 2, s, 64}, :f16)
        {vb, _} = rand_normal(key, 0.0, 0.35, {b, 2, s, 64}, :f16)

        assert_close(fn_cpu.(qb, kb, vb), ref_eval(&gqa_5d_native_causal/3, [qb, kb, vb]), 0.015)
      end

      # D = 288 (> 256 stack threshold) with Skv = 32 is proven fused and exercises heap fallback
      {ql, key} = rand_normal(key, 0.0, 0.25, {1, 4, 8, 288}, :f32)
      {kl, key} = rand_normal(key, 0.0, 0.25, {1, 2, 32, 288}, :f32)
      {vl, _} = rand_normal(key, 0.0, 0.25, {1, 2, 32, 288}, :f32)

      assert [{:flash_attention, %{head_dim: 288, kv_seq: 32}}] =
               DarkFlameMaster.to_graph(&gqa_chunked_prefill_causal/3, [ql, kl, vl], device: :cpu).stages

      out_big_d =
        Nx.Defn.jit_apply(&gqa_chunked_prefill_causal/3, [ql, kl, vl],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert_close(out_big_d, ref_eval(&gqa_chunked_prefill_causal/3, [ql, kl, vl]), 1.5e-3)

      # Extreme negative finite scores (-FLT_MAX) must initialize m_val via has_valid, not zero output
      q_neg = Nx.broadcast(Nx.tensor(1.0e19, type: :f32), {1, 2, 1, 32})
      k_neg = Nx.broadcast(Nx.tensor(-6.01539897850436e18, type: :f32), {1, 2, 32, 32})
      v_neg = Nx.broadcast(Nx.tensor(3.5, type: :f32), {1, 2, 32, 32})

      assert [{:flash_attention, %{head_dim: 32, kv_seq: 32}}] =
               DarkFlameMaster.to_graph(&gqa_decode_unmasked/3, [q_neg, k_neg, v_neg],
                 device: :cpu
               ).stages

      out_neg =
        Nx.Defn.jit_apply(&gqa_decode_unmasked/3, [q_neg, k_neg, v_neg],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert_close(out_neg, Nx.broadcast(Nx.tensor(3.5, type: :f32), {1, 2, 1, 32}), 1.0e-3)
    end

    test "CPU Softmax and FlashAttention preserve true -Inf and +Inf NaN semantics" do
      # 1. Replacement -Inf softmax with all-false mask returns NaN matching Nx
      masked_sm = fn x, m ->
        masked = Nx.select(m, x, Nx.Constants.neg_infinity(:f32))
        mx = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
        ex = Nx.exp(Nx.subtract(masked, mx))
        Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
      end

      x_sm = Nx.tensor([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]], type: :f32)
      m_sm = Nx.tensor([[1, 0, 1, 0], [0, 0, 0, 0]], type: :u8)
      got_sm = DarkFlameMaster.jit(masked_sm, device: :cpu).(x_sm, m_sm)
      ref_sm = ref_eval(masked_sm, [x_sm, m_sm])
      assert_close(got_sm[0], ref_sm[0], 1.0e-5)
      assert Nx.to_number(Nx.all(Nx.is_nan(got_sm[1]))) == 1

      # 2. CPU FlashAttention with [+Inf, -Inf, ...] score returns NaN matching Nx
      q_inf = Nx.broadcast(Nx.tensor(1.0e20, type: :f32), {1, 2, 1, 32})

      k_inf =
        Nx.concatenate(
          [
            Nx.broadcast(Nx.tensor(1.0e20, type: :f32), {1, 2, 1, 32}),
            Nx.broadcast(Nx.tensor(-1.0e20, type: :f32), {1, 2, 31, 32})
          ],
          axis: 2
        )

      v_inf = Nx.broadcast(Nx.tensor(2.0, type: :f32), {1, 2, 32, 32})

      got_inf =
        Nx.Defn.jit_apply(&gqa_decode_unmasked/3, [q_inf, k_inf, v_inf],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert Nx.to_number(Nx.all(Nx.is_nan(got_inf))) == 1

      # 3. CPU FlashAttention with all -Inf scores returns NaN matching Nx
      k_all_ninf = Nx.broadcast(Nx.tensor(-1.0e20, type: :f32), {1, 2, 32, 32})

      got_all_ninf =
        Nx.Defn.jit_apply(&gqa_decode_unmasked/3, [q_inf, k_all_ninf, v_inf],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert Nx.to_number(Nx.all(Nx.is_nan(got_all_ninf))) == 1
    end

    @tag :gpu
    test "GPU Softmax, FlashDecode boolean-mask -Inf guard, and M5 FlashPrefill true -Inf parity" do
      # 1. Replacement -Inf softmax with all-false mask returns NaN on GPU
      masked_sm = fn x, m ->
        masked = Nx.select(m, x, Nx.Constants.neg_infinity(:f32))
        mx = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
        ex = Nx.exp(Nx.subtract(masked, mx))
        Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
      end

      x_sm = Nx.tensor([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]], type: :f32)
      m_sm = Nx.tensor([[1, 0, 1, 0], [0, 0, 0, 0]], type: :u8)
      got_sm = DarkFlameMaster.jit(masked_sm, device: :gpu).(x_sm, m_sm)
      ref_sm = ref_eval(masked_sm, [x_sm, m_sm])
      assert_close(got_sm[0], ref_sm[0], 1.0e-5)
      assert Nx.to_number(Nx.all(Nx.is_nan(got_sm[1]))) == 1

      # 2. GPU scalar online softmax (cols = 3) and vec4 (cols = 4) on [+Inf, -Inf, ...] -> NaN
      pos_inf = Nx.Constants.infinity(:f32)
      neg_inf = Nx.Constants.neg_infinity(:f32)
      sm_plain = fn x -> softmax_last(x) end

      x_scalar = Nx.stack([pos_inf, neg_inf, neg_inf]) |> Nx.reshape({1, 3})
      got_scalar = DarkFlameMaster.jit(sm_plain, device: :gpu).(x_scalar)
      assert Nx.to_number(Nx.all(Nx.is_nan(got_scalar))) == 1

      x_vec4 = Nx.stack([pos_inf, neg_inf, neg_inf, neg_inf]) |> Nx.reshape({1, 4})
      got_vec4 = DarkFlameMaster.jit(sm_plain, device: :gpu).(x_vec4)
      assert Nx.to_number(Nx.all(Nx.is_nan(got_vec4))) == 1

      # 2b. Live GPU online-vec4 Softmax (cols = 1028 > 1024, rem(1028, 4) == 0)
      sm_1028_src =
        DarkFlameMaster.to_mojo(sm_plain, [Nx.template({3, 1028}, :f32)], device: :gpu)

      assert sm_1028_src =~ "_smem_max = stack_allocation["
      assert sm_1028_src =~ "while _c < 1028:"

      finite_1028 = Nx.iota({1, 1028}, type: :f32) |> Nx.multiply(0.001)

      pos_neg_1028 =
        Nx.concatenate(
          [
            Nx.reshape(pos_inf, {1, 1}),
            Nx.broadcast(neg_inf, {1, 1027})
          ],
          axis: 1
        )

      all_ninf_1028 = Nx.broadcast(neg_inf, {1, 1028})
      x_1028 = Nx.concatenate([finite_1028, pos_neg_1028, all_ninf_1028], axis: 0)
      got_1028 = DarkFlameMaster.jit(sm_plain, device: :gpu).(x_1028)
      ref_1028_fin = ref_eval(sm_plain, [finite_1028])
      assert_close(got_1028[0], ref_1028_fin[0], 1.0e-5)
      assert Nx.to_number(Nx.all(Nx.is_nan(got_1028[1]))) == 1
      assert Nx.to_number(Nx.all(Nx.is_nan(got_1028[2]))) == 1

      m_1028 =
        Nx.concatenate(
          [
            Nx.broadcast(Nx.tensor(1, type: :u8), {1, 1028}),
            Nx.broadcast(Nx.tensor(0, type: :u8), {1, 1028})
          ],
          axis: 0
        )

      x_1028_m = Nx.concatenate([finite_1028, finite_1028], axis: 0)
      got_1028_m = DarkFlameMaster.jit(masked_sm, device: :gpu).(x_1028_m, m_1028)
      assert_close(got_1028_m[0], ref_1028_fin[0], 1.0e-5)
      assert Nx.to_number(Nx.all(Nx.is_nan(got_1028_m[1]))) == 1

      # 3. GPU FlashDecode boolean-mask with -Inf score on a valid key does NOT poison finite keys
      q_d = Nx.broadcast(Nx.tensor(1.0e20, type: :f32), {1, 2, 1, 32})

      k_d =
        Nx.concatenate(
          [
            Nx.broadcast(Nx.tensor(-1.0e20, type: :f32), {1, 2, 1, 32}),
            Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 2, 31, 32})
          ],
          axis: 2
        )

      v_d =
        Nx.concatenate(
          [
            Nx.broadcast(Nx.tensor(99.0, type: :f32), {1, 2, 1, 32}),
            Nx.broadcast(Nx.tensor(4.5, type: :f32), {1, 2, 31, 32})
          ],
          axis: 2
        )

      mask_all_valid = Nx.broadcast(Nx.tensor(1, type: :u8), {1, 1, 1, 1, 32})

      got_ninf_guard =
        Nx.Defn.jit_apply(&gqa_decode_masked/4, [q_d, k_d, v_d, mask_all_valid],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      assert_close(
        got_ninf_guard,
        Nx.broadcast(Nx.tensor(4.5, type: :f32), {1, 2, 1, 32}),
        1.0e-3
      )

      # 4. GPU FlashDecode all-masked row and all-(-Inf) / (+Inf, -Inf) rows return NaN matching Nx
      mask_all_false = Nx.broadcast(Nx.tensor(0, type: :u8), {1, 1, 1, 1, 32})

      got_masked_nan =
        Nx.Defn.jit_apply(&gqa_decode_masked/4, [q_d, k_d, v_d, mask_all_false],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      assert Nx.to_number(Nx.all(Nx.is_nan(got_masked_nan))) == 1

      k_pos_neg =
        Nx.concatenate(
          [
            Nx.broadcast(Nx.tensor(1.0e20, type: :f32), {1, 2, 1, 32}),
            Nx.broadcast(Nx.tensor(-1.0e20, type: :f32), {1, 2, 31, 32})
          ],
          axis: 2
        )

      got_pos_nan =
        Nx.Defn.jit_apply(&gqa_decode_unmasked/3, [q_d, k_pos_neg, v_d],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      assert Nx.to_number(Nx.all(Nx.is_nan(got_pos_nan))) == 1

      # 5. M5 Metal 4 FlashPrefill uses true -Inf sentinel (not finite -3.4028234e38)
      m5_src =
        DarkFlameMaster.to_mojo(
          &gqa_5d_native_causal/3,
          [
            Nx.template({1, 8, 64, 128}, :bf16),
            Nx.template({1, 2, 64, 128}, :bf16),
            Nx.template({1, 2, 64, 128}, :bf16)
          ],
          device: :gpu,
          apple_metal4_mma: true
        )

      assert m5_src =~ "Float32(-1.0) / Float32(0.0)"
      refute m5_src =~ "-3.4028234e38"

      # Both unmasked full-tile loop and masked loop must guard m_new != neg_inf while preserving NaN lanes
      assert length(
               Regex.scan(~r/if m_new_lo != neg_inf else s0_lo\.eq\(s0_lo\)\.select/, m5_src)
             ) ==
               2

      assert length(
               Regex.scan(~r/if m_new_hi != neg_inf else s0_hi\.eq\(s0_hi\)\.select/, m5_src)
             ) ==
               2

      # 6. Live GPU unmasked FlashPrefill with all-(-Inf) first KV tile followed by finite KV tile
      unmasked_prefill_bhsd = fn q, k, v ->
        scale = 1.0 / :math.sqrt(64.0)
        scores = Nx.multiply(Nx.dot(q, [3], [0, 1], k, [3], [0, 1]), scale)
        mx = Nx.reduce_max(scores, axes: [-1], keep_axes: true)
        ex = Nx.exp(Nx.subtract(scores, mx))
        probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
        Nx.dot(probs, [3], [0, 1], v, [2], [0, 1])
      end

      q_pf = Nx.broadcast(Nx.tensor(1.0e20, type: :f32), {1, 4, 32, 64})

      k_pf =
        Nx.concatenate(
          [
            Nx.broadcast(Nx.tensor(-1.0e20, type: :f32), {1, 4, 16, 64}),
            Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 4, 16, 64})
          ],
          axis: 2
        )

      v_pf =
        Nx.concatenate(
          [
            Nx.broadcast(Nx.tensor(99.0, type: :f32), {1, 4, 16, 64}),
            Nx.broadcast(Nx.tensor(4.5, type: :f32), {1, 4, 16, 64})
          ],
          axis: 2
        )

      got_pf = DarkFlameMaster.jit(unmasked_prefill_bhsd, device: :gpu).(q_pf, k_pf, v_pf)
      assert Nx.to_number(Nx.any(Nx.is_nan(got_pf))) == 0
      assert_close(got_pf, Nx.broadcast(Nx.tensor(4.5, type: :f32), {1, 4, 32, 64}), 1.0e-3)

      # All-(-Inf) KV tiles across the entire sequence must return NaN matching Nx
      k_pf_all_ninf = Nx.broadcast(Nx.tensor(-1.0e20, type: :f32), {1, 4, 32, 64})

      got_pf_ninf =
        DarkFlameMaster.jit(unmasked_prefill_bhsd, device: :gpu).(q_pf, k_pf_all_ninf, v_pf)

      assert Nx.to_number(Nx.all(Nx.is_nan(got_pf_ninf))) == 1

      # 7. Live GPU unmasked FlashPrefill with 1 NaN + 15 -Inf scores in tile 0 followed by 16 finite keys (V=4.5)
      # Metal fmaxnm(NaN, -Inf) = -Inf must NOT erase the NaN lane
      nan_f32 = Nx.Constants.nan(:f32)

      k_pf_mixed_nan =
        Nx.concatenate(
          [
            Nx.broadcast(nan_f32, {1, 4, 1, 64}),
            Nx.broadcast(Nx.tensor(-1.0e20, type: :f32), {1, 4, 15, 64}),
            Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 4, 16, 64})
          ],
          axis: 2
        )

      got_pf_mixed_nan =
        DarkFlameMaster.jit(unmasked_prefill_bhsd, device: :gpu).(q_pf, k_pf_mixed_nan, v_pf)

      assert Nx.to_number(Nx.all(Nx.is_nan(got_pf_mixed_nan))) == 1

      # Causal (masked-loop) FlashPrefill with key 0 = NaN and keys 1..15 = -Inf must also return NaN
      got_pf_causal_nan =
        DarkFlameMaster.jit(&mha_4d_bhsd_causal/3, device: :gpu).(q_pf, k_pf_mixed_nan, v_pf)

      assert Nx.to_number(Nx.all(Nx.is_nan(got_pf_causal_nan))) == 1
    end
  end

  describe "GQA-grouped and masked Split-K FlashDecode edge cases" do
    @tag :gpu
    test "G=1,2,4,5,8 across f16/bf16/f32, bshd/bhsd, and KV=64..8192 match reference" do
      key = Nx.Random.key(2101)

      for {hq, hkv, kv, d, dt, tol} <- [
            {8, 8, 256, 64, :f16, 0.01},
            {8, 4, 64, 64, :f16, 0.01},
            {12, 4, 256, 64, :f16, 0.01},
            {12, 2, 256, 128, :f16, 0.01},
            {16, 4, 137, 128, :f32, 1.0e-3},
            {20, 4, 512, 128, :bf16, 0.04},
            {32, 4, 1024, 128, :f16, 0.01},
            {16, 2, 512, 256, :f16, 0.015},
            {32, 8, 2048, 128, :bf16, 0.04},
            {32, 8, 8192, 128, :bf16, 0.05}
          ] do
        {q, key} = rand_normal(key, 0.0, 0.3, {1, hq, 1, d}, dt)
        {k, key} = rand_normal(key, 0.0, 0.3, {1, hkv, kv, d}, dt)
        {v, _key} = rand_normal(key, 0.0, 0.3, {1, hkv, kv, d}, dt)

        got =
          Nx.Defn.jit_apply(&gqa_decode_unmasked/3, [q, k, v],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        ref =
          if kv >= 2048 do
            Nx.Defn.jit_apply(&gqa_decode_unmasked/3, [q, k, v],
              compiler: DarkFlameMaster,
              device: :cpu
            )
          else
            ref_eval(&gqa_decode_unmasked/3, [q, k, v])
          end

        assert_close(got, ref, tol)

        if kv <= 512 do
          q_bshd = Nx.transpose(q, axes: [0, 2, 1, 3])
          k_bshd = Nx.transpose(k, axes: [0, 2, 1, 3])
          v_bshd = Nx.transpose(v, axes: [0, 2, 1, 3])

          got_bshd =
            Nx.Defn.jit_apply(&gqa_decode_bshd_unmasked/3, [q_bshd, k_bshd, v_bshd],
              compiler: DarkFlameMaster,
              device: :gpu
            )

          ref_bshd = ref_eval(&gqa_decode_bshd_unmasked/3, [q_bshd, k_bshd, v_bshd])
          assert_close(got_bshd, ref_bshd, tol)
        end
      end
    end

    @tag :gpu
    test "masked Split-K handles prefix, sparse non-prefix, single-token, all-masked, and dynamic KV" do
      key = Nx.Random.key(2202)
      {q, key} = rand_normal(key, 0.0, 0.3, {2, 16, 1, 128}, :f16)
      {k, key} = rand_normal(key, 0.0, 0.3, {2, 4, 2048, 128}, :f16)
      {v, key} = rand_normal(key, 0.0, 0.3, {2, 4, 2048, 128}, :f16)

      f_masked = DarkFlameMaster.jit(&gqa_decode_masked/4, device: :gpu)

      # 1. Batched prefix mask with different live lengths per batch item (17 and 1025)
      idx = Nx.iota({1, 2048})
      m0 = Nx.less(idx, 17)
      m1 = Nx.less(idx, 1025)

      m_prefix =
        Nx.concatenate([m0, m1], axis: 0) |> Nx.reshape({2, 1, 1, 1, 2048}) |> Nx.as_type(:u8)

      assert_close(
        f_masked.(q, k, v, m_prefix),
        ref_eval(&gqa_decode_masked/4, [q, k, v, m_prefix]),
        0.015
      )

      # 2. Sparse non-prefix mask with completely empty interior splits and active trailing split
      m_sparse =
        Nx.logical_or(
          Nx.equal(idx, 5),
          Nx.logical_or(Nx.equal(idx, 1029), Nx.equal(idx, 2047))
        )
        |> Nx.broadcast({2, 2048})
        |> Nx.reshape({2, 1, 1, 1, 2048})
        |> Nx.as_type(:u8)

      assert_close(
        f_masked.(q, k, v, m_sparse),
        ref_eval(&gqa_decode_masked/4, [q, k, v, m_sparse]),
        0.015
      )

      # 3. Single valid token at last index KV-1
      m_last =
        Nx.equal(idx, 2047)
        |> Nx.broadcast({2, 2048})
        |> Nx.reshape({2, 1, 1, 1, 2048})
        |> Nx.as_type(:u8)

      assert_close(
        f_masked.(q, k, v, m_last),
        ref_eval(&gqa_decode_masked/4, [q, k, v, m_last]),
        0.015
      )

      # 4. All-masked returns NaN cleanly across all heads
      m_zero = Nx.broadcast(Nx.tensor(0, type: :u8), {2, 1, 1, 1, 2048})
      got_zero = f_masked.(q, k, v, m_zero)
      assert Nx.to_number(Nx.all(Nx.is_nan(got_zero))) == 1

      # 5. Dynamic s_kv compiled once and invoked across single-split and multi-split lengths
      dyn_q = Nx.template({1, 16, 1, 64}, :f16)
      dyn_k = DarkFlameMaster.dyn({1, 4, :kv, 64}, :f16)
      dyn_v = DarkFlameMaster.dyn({1, 4, :kv, 64}, :f16)
      f_dyn = DarkFlameMaster.compile(&gqa_decode_unmasked/3, [dyn_q, dyn_k, dyn_v], device: :gpu)

      for kv_len <- [32, 64, 128, 513, 2048] do
        {qd, key} = rand_normal(key, 0.0, 0.3, {1, 16, 1, 64}, :f16)
        {kd, key} = rand_normal(key, 0.0, 0.3, {1, 4, kv_len, 64}, :f16)
        {vd, _} = rand_normal(key, 0.0, 0.3, {1, 4, kv_len, 64}, :f16)
        assert_close(f_dyn.(qd, kd, vd), ref_eval(&gqa_decode_unmasked/3, [qd, kd, vd]), 0.015)
      end
    end

    @tag :gpu
    test "f32 FlashDecode avoids value-accumulator overflow on large V magnitudes across single and split-K" do
      big_v = :math.pow(2.0, 127)

      for {hq, hkv, kv} <- [{4, 4, 256}, {16, 4, 256}, {16, 4, 64}] do
        q = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, hq, 1, 64})
        k = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, hkv, kv, 64})
        v = Nx.broadcast(Nx.tensor(big_v, type: :f32), {1, hkv, kv, 64})

        got =
          Nx.Defn.jit_apply(&gqa_decode_unmasked/3, [q, k, v],
            compiler: DarkFlameMaster,
            device: :gpu
          )
          |> Nx.backend_copy(Nx.BinaryBackend)

        assert Nx.all(Nx.is_nan(got) |> Nx.logical_not()) |> Nx.to_number() == 1
        assert Nx.all(Nx.is_infinity(got) |> Nx.logical_not()) |> Nx.to_number() == 1

        rel_err =
          got
          |> Nx.subtract(big_v)
          |> Nx.abs()
          |> Nx.reduce_max()
          |> Nx.to_number()
          |> Kernel./(big_v)

        assert rel_err < 1.0e-5,
               "f32 FlashDecode V=2^127 overflowed for #{inspect({hq, hkv, kv})}: rel_err=#{rel_err}"
      end
    end

    @tag :gpu
    test "f32 FlashDecode smaller-mass 1-div complement avoids FLT_MAX warp-merge overflow, preserves wide-gap weights, Inf values, varying V, NaN, and all-masked -Inf" do
      # 1. Exact FLT_MAX (3.4028234e38) across single-split and multi-split KV lengths
      #    (all verified to hit :flash_attention), plus 14 active keys (warp masses [4,4,3,3]
      #    under 4 warps) where reciprocal-normalized warp merge overflows to +Inf.
      flt_max = 3.4028234e38

      for {hq, hkv, kv} <- [
            {1, 1, 32},
            {4, 4, 32},
            {16, 4, 256},
            {32, 4, 2048},
            {32, 8, 2048}
          ] do
        q = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, hq, 1, 64})
        k = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, hkv, kv, 64})
        v = Nx.broadcast(Nx.tensor(flt_max, type: :f32), {1, hkv, kv, 64})

        g = DarkFlameMaster.to_graph(&gqa_decode_unmasked/3, [q, k, v], device: :gpu)
        assert [{:flash_attention, _}] = g.stages

        got =
          Nx.Defn.jit_apply(&gqa_decode_unmasked/3, [q, k, v],
            compiler: DarkFlameMaster,
            device: :gpu
          )
          |> Nx.backend_copy(Nx.BinaryBackend)

        assert Nx.all(Nx.is_nan(got) |> Nx.logical_not()) |> Nx.to_number() == 1
        assert Nx.all(Nx.is_infinity(got) |> Nx.logical_not()) |> Nx.to_number() == 1

        rel_err =
          got
          |> Nx.subtract(flt_max)
          |> Nx.abs()
          |> Nx.reduce_max()
          |> Nx.to_number()
          |> Kernel./(flt_max)

        assert rel_err < 1.0e-4,
               "f32 FlashDecode FLT_MAX overflowed for #{inspect({hq, hkv, kv})}: rel_err=#{rel_err}"
      end

      # 1b. Exact 14-active-key warp-mass [4, 4, 3, 3] under Skv=32 (both unmasked via -1000 scores
      #     and masked via prefix mask < 14) with V = FLT_MAX -> must stay finite FLT_MAX.
      q_unit =
        Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 1, 1, 64})
        |> Nx.put_slice([0, 0, 0, 0], Nx.tensor([[[[8.0]]]], type: :f32))

      k_14_scores = for i <- 0..31, do: if(i < 14, do: 0.0, else: -1000.0)

      k_14 =
        Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 1, 32, 64})
        |> Nx.put_slice(
          [0, 0, 0, 0],
          Nx.tensor(k_14_scores, type: :f32) |> Nx.reshape({1, 1, 32, 1})
        )

      v_14 = Nx.broadcast(Nx.tensor(flt_max, type: :f32), {1, 1, 32, 64})
      g_14 = DarkFlameMaster.to_graph(&gqa_decode_unmasked/3, [q_unit, k_14, v_14], device: :gpu)
      assert [{:flash_attention, _}] = g_14.stages

      got_14 =
        Nx.Defn.jit_apply(&gqa_decode_unmasked/3, [q_unit, k_14, v_14],
          compiler: DarkFlameMaster,
          device: :gpu
        )
        |> Nx.backend_copy(Nx.BinaryBackend)

      assert Nx.all(Nx.is_nan(got_14) |> Nx.logical_not()) |> Nx.to_number() == 1
      assert Nx.all(Nx.is_infinity(got_14) |> Nx.logical_not()) |> Nx.to_number() == 1

      rel_err_14 =
        got_14
        |> Nx.subtract(flt_max)
        |> Nx.abs()
        |> Nx.reduce_max()
        |> Nx.to_number()
        |> Kernel./(flt_max)

      assert rel_err_14 < 1.0e-4

      # Masked exact [4, 4, 3, 3] warp masses per 8-key chunk (keys 0..3, 8..11, 16..18, 24..26)
      # across Skv=32 (single-split) and Skv=256 (single-split on Apple Metal; multi-split GQA on CUDA/ROCm).
      for kv_len <- [32, 256] do
        q_g14 = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 16, 1, 64})
        k_g14 = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 4, kv_len, 64})
        v_g14 = Nx.broadcast(Nx.tensor(flt_max, type: :f32), {1, 4, kv_len, 64})

        mask_bits =
          for i <- 0..(kv_len - 1) do
            if i in [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 24, 25, 26], do: 1, else: 0
          end

        mask_14 =
          Nx.tensor(mask_bits, type: :u8) |> Nx.reshape({1, 1, 1, 1, kv_len})

        g_g14 =
          DarkFlameMaster.to_graph(&gqa_decode_masked/4, [q_g14, k_g14, v_g14, mask_14],
            device: :gpu
          )

        assert [{:flash_attention, _}] = g_g14.stages

        got_g14 =
          Nx.Defn.jit_apply(&gqa_decode_masked/4, [q_g14, k_g14, v_g14, mask_14],
            compiler: DarkFlameMaster,
            device: :gpu
          )
          |> Nx.backend_copy(Nx.BinaryBackend)

        assert Nx.all(Nx.is_nan(got_g14) |> Nx.logical_not()) |> Nx.to_number() == 1
        assert Nx.all(Nx.is_infinity(got_g14) |> Nx.logical_not()) |> Nx.to_number() == 1

        rel_err_g14 =
          got_g14
          |> Nx.subtract(flt_max)
          |> Nx.abs()
          |> Nx.reduce_max()
          |> Nx.to_number()
          |> Kernel./(flt_max)

        assert rel_err_g14 < 1.0e-4,
               "masked [4,4,3,3] FLT_MAX mismatch for kv_len=#{kv_len}: rel_err=#{rel_err_g14}"
      end

      # 2. Wide logit gap within the same warp (keys 0 and 4 under 4 warps):
      #    scores = [0, 20, -1000...], V[0, 0] = 1e30, all other V = 0.
      #    Naive 1-div complement rounds 1 - p/l_new to 0 and outputs 0; smaller-mass 1-div outputs ~2.061e21.
      q_gap = q_unit

      # Note: gqa_decode_unmasked multiplies Q*K^T by 1/sqrt(64) = 1/8, so Q[0]=8 gives score = K[k, 0].
      k_scores =
        for i <- 0..31 do
          case i do
            0 -> 0.0
            4 -> 20.0
            _ -> -1000.0
          end
        end

      k_gap =
        Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 1, 32, 64})
        |> Nx.put_slice(
          [0, 0, 0, 0],
          Nx.tensor(k_scores, type: :f32) |> Nx.reshape({1, 1, 32, 1})
        )

      v_gap =
        Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 1, 32, 64})
        |> Nx.put_slice([0, 0, 0, 0], Nx.tensor([[[[1.0e30]]]], type: :f32))

      got_gap =
        Nx.Defn.jit_apply(&gqa_decode_unmasked/3, [q_gap, k_gap, v_gap],
          compiler: DarkFlameMaster,
          device: :gpu
        )
        |> Nx.backend_copy(Nx.BinaryBackend)

      expected_gap = 1.0e30 * :math.exp(-20.0) / (1.0 + :math.exp(-20.0))
      got_gap_0 = Nx.to_number(got_gap[[0, 0, 0, 0]])

      assert abs(got_gap_0 - expected_gap) / expected_gap < 1.0e-4,
             "wide-gap V=1e30 lost contribution: got=#{got_gap_0}, expected=#{expected_gap}"

      # 3. Wide logit gap with small-alpha precision (alpha = 2^-30, V = [1.0, 1e-7])
      gap_30 = 30.0 * :math.log(2.0)

      k_scores_30 =
        for i <- 0..31 do
          case i do
            0 -> 0.0
            4 -> gap_30
            _ -> -1000.0
          end
        end

      k_gap30 =
        Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 1, 32, 64})
        |> Nx.put_slice(
          [0, 0, 0, 0],
          Nx.tensor(k_scores_30, type: :f32) |> Nx.reshape({1, 1, 32, 1})
        )

      v_gap30 =
        Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 1, 32, 64})
        |> Nx.put_slice([0, 0, 0, 0], Nx.tensor([[[[1.0]]]], type: :f32))
        |> Nx.put_slice([0, 0, 4, 0], Nx.tensor([[[[1.0e-7]]]], type: :f32))

      got_gap30 =
        Nx.Defn.jit_apply(&gqa_decode_unmasked/3, [q_gap, k_gap30, v_gap30],
          compiler: DarkFlameMaster,
          device: :gpu
        )
        |> Nx.backend_copy(Nx.BinaryBackend)

      alpha30 = :math.pow(2.0, -30)
      expected_gap30 = (1.0 * alpha30 + 1.0e-7) / (1.0 + alpha30)
      got_gap30_0 = Nx.to_number(got_gap30[[0, 0, 0, 0]])

      assert abs(got_gap30_0 - expected_gap30) / expected_gap30 < 1.0e-4,
             "wide-gap 2^-30 precision mismatch: got=#{got_gap30_0}, expected=#{expected_gap30}"

      # 4. Wide logit gap with V = [+Inf, 1.0] must yield +Inf (NOT NaN from (+Inf)*0)
      v_inf =
        Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 1, 32, 64})
        |> Nx.put_slice([0, 0, 0, 0], Nx.reshape(Nx.Constants.infinity(:f32), {1, 1, 1, 1}))
        |> Nx.put_slice([0, 0, 4, 0], Nx.tensor([[[[1.0]]]], type: :f32))

      got_inf =
        Nx.Defn.jit_apply(&gqa_decode_unmasked/3, [q_gap, k_gap, v_inf],
          compiler: DarkFlameMaster,
          device: :gpu
        )
        |> Nx.backend_copy(Nx.BinaryBackend)

      got_inf_0 = got_inf[[0, 0, 0, 0]]
      assert Nx.to_number(Nx.is_nan(got_inf_0)) == 0
      assert Nx.to_number(Nx.is_infinity(got_inf_0)) == 1
      assert Nx.to_number(Nx.greater(got_inf_0, 0.0)) == 1

      # 4b. Key-order independent +Inf propagation under exp(-120) underflow across warps and splits:
      #     scores = [0, 60, 120, -1000...] and swapped [0, 120, 60, -1000...] with V[0] = +Inf
      #     must both yield NaN (0 * +Inf = NaN) against global max 120, in both single-split
      #     warp merge (Skv=32) and 3-split combine (Skv=192, keys 0/64/128).
      for {kv_len, positions} <- [
            {32, [{0, 0.0}, {1, 60.0}, {2, 120.0}]},
            {32, [{0, 0.0}, {1, 120.0}, {2, 60.0}]},
            {192, [{0, 0.0}, {64, 60.0}, {128, 120.0}]},
            {192, [{0, 0.0}, {64, 120.0}, {128, 60.0}]}
          ] do
        pos_map = Map.new(positions)
        scores_u = for i <- 0..(kv_len - 1), do: Map.get(pos_map, i, -1000.0)

        k_u =
          Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 1, kv_len, 64})
          |> Nx.put_slice(
            [0, 0, 0, 0],
            Nx.tensor(scores_u, type: :f32) |> Nx.reshape({1, 1, kv_len, 1})
          )

        v_u =
          Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 1, kv_len, 64})
          |> Nx.put_slice([0, 0, 0, 0], Nx.reshape(Nx.Constants.infinity(:f32), {1, 1, 1, 1}))

        got_u =
          Nx.Defn.jit_apply(&gqa_decode_unmasked/3, [q_gap, k_u, v_u],
            compiler: DarkFlameMaster,
            device: :gpu
          )
          |> Nx.backend_copy(Nx.BinaryBackend)

        assert Nx.to_number(Nx.is_nan(got_u[[0, 0, 0, 0]])) == 1,
               "expected NaN for exp(-120) underflow with V[0]=+Inf (kv_len=#{kv_len}, pos=#{inspect(positions)})"
      end

      # 5. Non-uniform value-varying V across multi-split GQA matches f64 exact reference
      key = Nx.Random.key(2026)
      {qv, key} = Nx.Random.normal(key, 0.0, 0.8, shape: {1, 16, 1, 64}, type: :f32)
      {kv_t, key} = Nx.Random.normal(key, 0.0, 0.8, shape: {1, 4, 512, 64}, type: :f32)
      {vv_t, _key} = Nx.Random.normal(key, 0.0, 2.5, shape: {1, 4, 512, 64}, type: :f32)

      got_var =
        Nx.Defn.jit_apply(&gqa_decode_unmasked/3, [qv, kv_t, vv_t],
          compiler: DarkFlameMaster,
          device: :gpu
        )
        |> Nx.backend_copy(Nx.BinaryBackend)

      ref_var =
        Nx.Defn.jit_apply(
          &gqa_decode_unmasked/3,
          [Nx.as_type(qv, :f64), Nx.as_type(kv_t, :f64), Nx.as_type(vv_t, :f64)],
          compiler: Nx.Defn.Evaluator
        )
        |> Nx.as_type(:f32)

      max_var_err =
        got_var |> Nx.subtract(ref_var) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()

      assert max_var_err < 1.0e-4, "varying-V f32 FlashDecode mismatch: max_err=#{max_var_err}"

      # 6. Masked single-split and multi-split with V = FLT_MAX, plus all-masked -Inf -> NaN
      q_m = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 16, 1, 64})
      k_m = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 4, 2048, 64})
      v_m = Nx.broadcast(Nx.tensor(flt_max, type: :f32), {1, 4, 2048, 64})
      idx = Nx.iota({1, 2048})
      mask_prefix = Nx.less(idx, 1030) |> Nx.reshape({1, 1, 1, 1, 2048}) |> Nx.as_type(:u8)

      got_masked =
        Nx.Defn.jit_apply(&gqa_decode_masked/4, [q_m, k_m, v_m, mask_prefix],
          compiler: DarkFlameMaster,
          device: :gpu
        )
        |> Nx.backend_copy(Nx.BinaryBackend)

      assert Nx.all(Nx.is_nan(got_masked) |> Nx.logical_not()) |> Nx.to_number() == 1
      assert Nx.all(Nx.is_infinity(got_masked) |> Nx.logical_not()) |> Nx.to_number() == 1

      rel_err_m =
        got_masked
        |> Nx.subtract(flt_max)
        |> Nx.abs()
        |> Nx.reduce_max()
        |> Nx.to_number()
        |> Kernel./(flt_max)

      assert rel_err_m < 1.0e-4

      mask_none = Nx.broadcast(Nx.tensor(0, type: :u8), {1, 1, 1, 1, 2048})

      got_all_masked =
        Nx.Defn.jit_apply(&gqa_decode_masked/4, [q_m, k_m, v_m, mask_none],
          compiler: DarkFlameMaster,
          device: :gpu
        )
        |> Nx.backend_copy(Nx.BinaryBackend)

      assert Nx.all(Nx.is_nan(got_all_masked)) |> Nx.to_number() == 1

      # 7. NaN score propagation across multi-split combine
      k_nan =
        Nx.concatenate(
          [
            Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 4, 1500, 64}),
            Nx.broadcast(Nx.Constants.nan(:f32), {1, 4, 1, 64}),
            Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 4, 547, 64})
          ],
          axis: 2
        )

      got_nan =
        Nx.Defn.jit_apply(&gqa_decode_unmasked/3, [q_m, k_nan, v_m],
          compiler: DarkFlameMaster,
          device: :gpu
        )
        |> Nx.backend_copy(Nx.BinaryBackend)

      assert Nx.all(Nx.is_nan(got_nan)) |> Nx.to_number() == 1

      # 8. Multi-split zero-mass / all-(-Inf) splits must NOT poison otherwise valid rows:
      #    - Unmasked Skv=192 (3 splits of 64 on Apple Metal and CUDA): first split -Inf, last split -Inf, all -Inf
      #    - :bias_mask Skv=256 (4 splits of 64 on Apple Metal and CUDA): first split -Inf, last split -Inf, all -Inf
      #    - :kv_mask Skv=192 and Skv=256 (multi-split on CUDA) plus dynamic :kv_mask (multi-split on Apple Metal)
      neg_inf = Nx.Constants.neg_infinity(:f32)

      # 8a. Unmasked Skv=192 with -Inf scores on first/last/all splits
      v_192 =
        Nx.iota({1, 1, 192, 1}, axis: 2, type: :f32)
        |> Nx.broadcast({1, 1, 192, 64})

      for {label, k_scores_192, expect_val} <- [
            {"first_split_neg_inf",
             for(i <- 0..191, do: if(i < 64, do: neg_inf, else: Nx.tensor(0.0, type: :f32))),
             127.5},
            {"last_split_neg_inf",
             for(i <- 0..191, do: if(i < 128, do: Nx.tensor(0.0, type: :f32), else: neg_inf)),
             63.5},
            {"all_splits_neg_inf", List.duplicate(neg_inf, 192), :nan}
          ] do
        k_col = Nx.stack(k_scores_192) |> Nx.reshape({1, 1, 192, 1})

        k_192 =
          Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 1, 192, 64})
          |> Nx.put_slice([0, 0, 0, 0], k_col)

        got_192 =
          Nx.Defn.jit_apply(&gqa_decode_unmasked/3, [q_unit, k_192, v_192],
            compiler: DarkFlameMaster,
            device: :gpu
          )
          |> Nx.backend_copy(Nx.BinaryBackend)

        if expect_val == :nan do
          assert Nx.all(Nx.is_nan(got_192)) |> Nx.to_number() == 1,
                 "expected all NaN for #{label}"
        else
          assert Nx.all(Nx.is_nan(got_192) |> Nx.logical_not()) |> Nx.to_number() == 1,
                 "zero-mass split poisoned row with NaN for #{label}"

          err =
            got_192 |> Nx.subtract(expect_val) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()

          assert err < 1.0e-3, "wrong value for #{label}: max_err=#{err}"
        end
      end

      # 8b. :bias_mask Skv=256 (executes 4-split combine on Apple Metal 4 and CUDA)
      q_b256 = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 16, 1, 64})
      k_b256 = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 4, 256, 64})

      v_b256 =
        Nx.iota({1, 1, 256, 1}, axis: 2, type: :f32)
        |> Nx.broadcast({1, 4, 256, 64})

      bias_src =
        DarkFlameMaster.to_mojo(
          &gqa_decode_bias_masked/4,
          [q_b256, k_b256, v_b256, Nx.template({1, 1, 1, 1, 256}, :f32)],
          device: :gpu
        )

      assert bias_src =~ "_dfm_gpu_flash_decode_combine"

      for {label, valid_range, expect_val} <- [
            {"bias_first_split_masked", 64..255, 159.5},
            {"bias_last_split_masked", 0..191, 95.5},
            {"bias_all_splits_masked", nil, :nan}
          ] do
        b_vals =
          for i <- 0..255 do
            if valid_range != nil and i in valid_range,
              do: Nx.tensor(0.0, type: :f32),
              else: neg_inf
          end

        bias_t = Nx.stack(b_vals) |> Nx.reshape({1, 1, 1, 1, 256})

        got_b =
          Nx.Defn.jit_apply(&gqa_decode_bias_masked/4, [q_b256, k_b256, v_b256, bias_t],
            compiler: DarkFlameMaster,
            device: :gpu
          )
          |> Nx.backend_copy(Nx.BinaryBackend)

        if expect_val == :nan do
          assert Nx.all(Nx.is_nan(got_b)) |> Nx.to_number() == 1,
                 "expected all NaN for #{label}"
        else
          assert Nx.all(Nx.is_nan(got_b) |> Nx.logical_not()) |> Nx.to_number() == 1,
                 "zero-mass bias split poisoned row with NaN for #{label}"

          err = got_b |> Nx.subtract(expect_val) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
          assert err < 1.0e-3, "wrong value for #{label}: max_err=#{err}"
        end
      end

      # 8c. :kv_mask Skv=192 and Skv=256 (multi-split on CUDA) plus dynamic :kv_mask
      #     (which executes multi-split combine on Apple Metal 4 as well!)
      for kv_len <- [192, 256] do
        q_k = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 16, 1, 64})
        k_k = Nx.broadcast(Nx.tensor(0.0, type: :f32), {1, 4, kv_len, 64})

        v_k =
          Nx.iota({1, 1, kv_len, 1}, axis: 2, type: :f32)
          |> Nx.broadcast({1, 4, kv_len, 64})

        for {label, valid_range, expect_val} <- [
              {"kv_first_split_masked", 64..(kv_len - 1), (64 + kv_len - 1) / 2.0},
              {"kv_last_split_masked", 0..(kv_len - 65), (kv_len - 65) / 2.0},
              {"kv_all_splits_masked", nil, :nan}
            ] do
          m_bits =
            for i <- 0..(kv_len - 1) do
              if valid_range != nil and i in valid_range, do: 1, else: 0
            end

          m_t = Nx.tensor(m_bits, type: :u8) |> Nx.reshape({1, 1, 1, 1, kv_len})

          got_k =
            Nx.Defn.jit_apply(&gqa_decode_masked/4, [q_k, k_k, v_k, m_t],
              compiler: DarkFlameMaster,
              device: :gpu
            )
            |> Nx.backend_copy(Nx.BinaryBackend)

          if expect_val == :nan do
            assert Nx.all(Nx.is_nan(got_k)) |> Nx.to_number() == 1,
                   "expected all NaN for #{label} kv_len=#{kv_len}"
          else
            assert Nx.all(Nx.is_nan(got_k) |> Nx.logical_not()) |> Nx.to_number() == 1,
                   "zero-mass kv_mask split poisoned row for #{label} kv_len=#{kv_len}"

            err =
              got_k |> Nx.subtract(expect_val) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()

            assert err < 1.0e-3, "wrong value for #{label} kv_len=#{kv_len}: max_err=#{err}"
          end
        end
      end

      # Dynamic :kv_mask executes multi-split combine on Apple Metal 4
      dyn_kv_tmpls = [
        Nx.template({1, 16, 1, 64}, :f32),
        DarkFlameMaster.dyn({1, 4, :skv, 64}, :f32),
        DarkFlameMaster.dyn({1, 4, :skv, 64}, :f32),
        DarkFlameMaster.dyn({1, 1, 1, 1, :skv}, :u8)
      ]

      dyn_kv_src = DarkFlameMaster.to_mojo(&gqa_decode_masked/4, dyn_kv_tmpls, device: :gpu)
      assert dyn_kv_src =~ "_dfm_gpu_flash_decode_combine"

      dyn_kv_compiled = DarkFlameMaster.compile(&gqa_decode_masked/4, dyn_kv_tmpls, device: :gpu)

      for {label, valid_range, expect_val} <- [
            {"dyn_kv_first_split_masked", 64..255, 159.5},
            {"dyn_kv_last_split_masked", 0..191, 95.5},
            {"dyn_kv_all_splits_masked", nil, :nan}
          ] do
        m_bits = for i <- 0..255, do: if(valid_range != nil and i in valid_range, do: 1, else: 0)
        m_t = Nx.tensor(m_bits, type: :u8) |> Nx.reshape({1, 1, 1, 1, 256})

        got_dk =
          dyn_kv_compiled.(q_b256, k_b256, v_b256, m_t)
          |> Nx.backend_copy(Nx.BinaryBackend)

        if expect_val == :nan do
          assert Nx.all(Nx.is_nan(got_dk)) |> Nx.to_number() == 1,
                 "expected all NaN for #{label}"
        else
          assert Nx.all(Nx.is_nan(got_dk) |> Nx.logical_not()) |> Nx.to_number() == 1,
                 "dynamic multi-split kv_mask poisoned row for #{label}"

          err = got_dk |> Nx.subtract(expect_val) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
          assert err < 1.0e-3, "wrong value for #{label}: max_err=#{err}"
        end
      end
    end

    test "f32 FlashDecode emitted Mojo uses smaller-mass 1-div complement and global-max warp/split merges" do
      src =
        DarkFlameMaster.to_mojo(
          &gqa_decode_unmasked/3,
          [
            Nx.template({1, 16, 1, 64}, :f32),
            Nx.template({1, 4, 2048, 64}, :f32),
            Nx.template({1, 4, 2048, 64}, :f32)
          ],
          device: :gpu
        )

      assert src =~ "var ws = (p if p_le else l_old) / l_new"
      assert src =~ "var ws = (sl_cur if sl_le else wl) / wl_new"
      assert src =~ "var ws = (l_cur if cur_le else gl) / l_new"
      assert src =~ "zero_nan = zero_nan + (-abs(wo)) * Float32(0.0)"
      assert src =~ "elif not (gl > Float32(0.0)):"
      assert src =~ "if (sl_i - sl_i) != Float32(0.0) or (sm_i - sm_i) != Float32(0.0):"
      refute src =~ "var inv_gl = Float32(1.0) / gl"
      refute src =~ "l_old / l_new"
      refute src =~ "wl_old / wl_new"

      # Verify multi-split combine is generated on sm_90a for :kv_mask Skv=256 and on Apple for :bias_mask Skv=256
      g_kv_cuda =
        DarkFlameMaster.to_graph(
          &gqa_decode_masked/4,
          [
            Nx.template({1, 16, 1, 64}, :f32),
            Nx.template({1, 4, 256, 64}, :f32),
            Nx.template({1, 4, 256, 64}, :f32),
            Nx.template({1, 1, 1, 1, 256}, :u8)
          ],
          device: :gpu
        )

      cuda_src = Codegen.GPU.generate(g_kv_cuda, target_accelerator: "nvidia:sm_90a")
      assert cuda_src =~ "_dfm_gpu_flash_decode_combine"
      assert cuda_src =~ "elif not (gl > Float32(0.0)):"

      g_bias_apple =
        DarkFlameMaster.to_graph(
          &gqa_decode_bias_masked/4,
          [
            Nx.template({1, 16, 1, 64}, :f32),
            Nx.template({1, 4, 256, 64}, :f32),
            Nx.template({1, 4, 256, 64}, :f32),
            Nx.template({1, 1, 1, 1, 256}, :f32)
          ],
          device: :gpu
        )

      apple_src = Codegen.GPU.generate(g_bias_apple, target_accelerator: "apple:m5")
      assert apple_src =~ "_dfm_gpu_flash_decode_combine"
      assert apple_src =~ "elif not (gl > Float32(0.0)):"
    end
  end
end
