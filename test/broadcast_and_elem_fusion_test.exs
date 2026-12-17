defmodule DarkFlameMaster.BroadcastAndElemFusionTest do
  @moduledoc """
  Tests contiguous vs permuting broadcast lowering in SIMD stages, scalar constant
  folding for static slices of embedded constant tensors, multi-output elementwise
  stage fusion, and intermediate temp-buffer promotion after 5D GQA FlashAttention.
  """

  use DarkFlameMaster.Case, async: true

  import Nx.Defn

  defn rank_changing_identity_broadcast(x, y) do
    b = Nx.broadcast(x, {1, 1, 1, 12}, axes: [3])
    Nx.add(Nx.reshape(b, {12}), y)
  end

  defn non_contiguous_axis0_broadcast(a) do
    Nx.broadcast(a, {4, 4}, axes: [0])
  end

  defn same_shape_broadcast_of_intermediate(a, b) do
    c = Nx.add(a, b)
    Nx.broadcast(c, {4, 4}, axes: [0, 1])
  end

  defn nhwc_conv_norm_grad(x, kernel, bias, gamma, beta, weights) do
    grad({kernel, bias, gamma, beta}, fn {k, b, g, bt} ->
      y =
        x
        |> Nx.conv(k,
          strides: [1, 1],
          padding: :same,
          input_permutation: [0, 3, 1, 2],
          kernel_permutation: [3, 2, 0, 1],
          output_permutation: [0, 3, 1, 2]
        )
        |> Nx.add(Nx.reshape(b, {1, 1, 1, 12}))

      mean = Nx.mean(y, axes: [0, 1, 2], keep_axes: true)
      var = Nx.mean(Nx.pow(Nx.subtract(y, mean), 2), axes: [0, 1, 2], keep_axes: true)
      normed = Nx.divide(Nx.subtract(y, mean), Nx.sqrt(Nx.add(var, 1.0e-5)))

      out =
        normed
        |> Nx.multiply(Nx.reshape(g, {1, 1, 1, 12}))
        |> Nx.add(Nx.reshape(bt, {1, 1, 1, 12}))
        |> Nx.max(0.0)

      Nx.sum(Nx.multiply(out, weights))
    end)
  end

  defn adam_multi_output_step(p, g, m, v) do
    m_new = Nx.add(Nx.multiply(0.9, m), Nx.multiply(0.1, g))
    v_new = Nx.add(Nx.multiply(0.999, v), Nx.multiply(0.001, Nx.multiply(g, g)))
    p_new = Nx.subtract(p, Nx.divide(Nx.multiply(0.01, m_new), Nx.add(Nx.sqrt(v_new), 1.0e-8)))
    {p_new, m_new, v_new}
  end

  defn threefry_uniform_sample(key) do
    {u, next_key} = Nx.Random.uniform(key, shape: {36}, type: :f32)
    {u, next_key}
  end

  defn gqa_5d_intermediate_proj(q, k, v, wo, mask) do
    {b, hkv, _skv, d} = Nx.shape(k)
    hq = elem(Nx.shape(q), 1)
    sq = elem(Nx.shape(q), 2)
    g = div(hq, hkv)
    q5 = Nx.reshape(q, {b, hkv, g, sq, d})
    scale = Nx.rsqrt(Nx.as_type(d, Nx.type(q)))
    scores = Nx.multiply(Nx.dot(q5, [4], [0, 1], k, [3], [0, 1]), scale)
    fill = Nx.Constants.neg_infinity(Nx.type(scores))
    masked = Nx.select(Nx.broadcast(mask, Nx.shape(scores)), scores, fill)
    m = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
    e = Nx.exp(Nx.subtract(masked, m))
    probs = Nx.divide(e, Nx.sum(e, axes: [-1], keep_axes: true))

    attn =
      Nx.dot(probs, [4], [0, 1], v, [2], [0, 1])
      |> Nx.reshape({b, hq, sq, d})
      |> Nx.transpose(axes: [0, 2, 1, 3])
      |> Nx.reshape({b, sq, hq * d})

    Nx.dot(attn, [2], wo, [0])
  end

  test "size-preserving rank-changing broadcast stays SIMD and matches on CPU and GPU" do
    x = Nx.iota({12}, type: :f32) |> Nx.add(1.0)
    y = Nx.iota({12}, type: :f32) |> Nx.multiply(0.25)

    graph = DarkFlameMaster.to_graph(&rank_changing_identity_broadcast/2, [x, y], device: :cpu)
    assert [{:fused_elem, %{simd?: true}}] = graph.stages

    assert_dfm_matches_evaluator(&rank_changing_identity_broadcast/2, [x, y],
      atol: 1.0e-5,
      rtol: 1.0e-5
    )
  end

  test "contiguous_identity_broadcast? distinguishes identity vs permuting and expanding broadcasts" do
    alias DarkFlameMaster.Codegen.Ops

    assert Ops.contiguous_identity_broadcast?({12}, {1, 1, 1, 12}, [3])
    assert Ops.contiguous_identity_broadcast?({3, 4}, {1, 3, 1, 4}, [1, 3])
    assert Ops.contiguous_identity_broadcast?({4, 4}, {4, 4}, [0, 1])
    refute Ops.contiguous_identity_broadcast?({4, 4}, {4, 4}, [1, 0])
    refute Ops.contiguous_identity_broadcast?({3, 4}, {4, 3}, [1, 0])
    refute Ops.contiguous_identity_broadcast?({4}, {4, 4}, [0])

    v = Nx.iota({4}, type: :f32)
    g = DarkFlameMaster.to_graph(&non_contiguous_axis0_broadcast/1, [v], device: :cpu)
    assert [{:fused_elem, %{simd?: false}}] = g.stages

    assert_dfm_matches_evaluator(&non_contiguous_axis0_broadcast/1, [v],
      atol: 1.0e-5,
      rtol: 1.0e-5
    )

    a = Nx.iota({4, 4}, type: :f32)
    b = Nx.iota({4, 4}, type: :f32) |> Nx.multiply(0.1)

    assert_dfm_matches_evaluator(&same_shape_broadcast_of_intermediate/2, [a, b],
      atol: 1.0e-5,
      rtol: 1.0e-5
    )
  end

  test "NHWC conv bias and channel norm gamma/beta gradients match on CPU and GPU" do
    key = Nx.Random.key(101)
    {x, key} = Nx.Random.normal(key, 0.0, 1.0, shape: {2, 6, 6, 3}, type: :f32)
    {k, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {3, 3, 3, 12}, type: :f32)
    {b, key} = Nx.Random.normal(key, 0.0, 0.2, shape: {12}, type: :f32)
    {g, key} = Nx.Random.normal(key, 1.0, 0.2, shape: {12}, type: :f32)
    {bt, key} = Nx.Random.normal(key, 0.0, 0.2, shape: {12}, type: :f32)
    {w, _} = Nx.Random.normal(key, 0.0, 1.0, shape: {2, 6, 6, 12}, type: :f32)

    assert_dfm_matches_evaluator(&nhwc_conv_norm_grad/6, [x, k, b, g, bt, w],
      atol: 1.0e-4,
      rtol: 1.0e-4
    )
  end

  test "multi-output elementwise fusion collapses Adam step into one stage on CPU and GPU" do
    key = Nx.Random.key(202)
    {p, key} = Nx.Random.normal(key, 0.0, 1.0, shape: {64}, type: :f32)
    {g, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {64}, type: :f32)
    {m, key} = Nx.Random.normal(key, 0.0, 0.1, shape: {64}, type: :f32)
    {v, _} = Nx.Random.uniform(key, 0.01, 1.0, shape: {64}, type: :f32)

    graph = DarkFlameMaster.to_graph(&adam_multi_output_step/4, [p, g, m, v], device: :gpu)
    assert [{:fused_elem, %{out_nodes: outs}}] = graph.stages
    assert length(outs) == 3

    assert_dfm_matches_evaluator(&adam_multi_output_step/4, [p, g, m, v],
      atol: 1.0e-5,
      rtol: 1.0e-5
    )
  end

  test "Threefry2x32 scalar slice folding and Feistel chain fusion collapse stage count" do
    key = Nx.Random.key(303)
    graph = DarkFlameMaster.to_graph(&threefry_uniform_sample/1, [key], device: :gpu)

    # Without constant folding + multi-output fusion, Threefry2x32 generates >170 stages.
    assert length(graph.stages) < 25

    assert_dfm_matches_evaluator(&threefry_uniform_sample/1, [key], atol: 1.0e-6, rtol: 1.0e-6)
  end

  @tag :gpu
  test "intermediate 5D GQA FlashAttention promotes absorbed view_alias temp buffer on GPU" do
    key = Nx.Random.key(404)
    {q, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {1, 8, 1, 32}, type: :f32)
    {k, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {1, 2, 64, 32}, type: :f32)
    {v, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {1, 2, 64, 32}, type: :f32)
    {wo, _} = Nx.Random.normal(key, 0.0, 0.2, shape: {256, 256}, type: :f32)

    q = Nx.as_type(q, :f16)
    k = Nx.as_type(k, :f16)
    v = Nx.as_type(v, :f16)
    wo = Nx.as_type(wo, :f16)
    mask = Nx.less_equal(Nx.iota({64}), 15) |> Nx.reshape({1, 1, 1, 1, 64})

    graph =
      DarkFlameMaster.to_graph(&gqa_5d_intermediate_proj/5, [q, k, v, wo, mask], device: :gpu)

    assert Enum.any?(graph.stages, &match?({:flash_attention, _}, &1))

    gpu_out =
      DarkFlameMaster.jit_apply(&gqa_5d_intermediate_proj/5, [q, k, v, wo, mask], device: :gpu)
      |> Nx.backend_copy(Nx.BinaryBackend)
      |> Nx.as_type(:f32)

    ref_out =
      Nx.Defn.jit_apply(&gqa_5d_intermediate_proj/5, [q, k, v, wo, mask],
        compiler: Nx.Defn.Evaluator
      )
      |> Nx.as_type(:f32)

    max_diff =
      Nx.subtract(gpu_out, ref_out)
      |> Nx.abs()
      |> Nx.reduce_max()
      |> Nx.to_number()

    assert max_diff < 1.0e-2
  end
end
