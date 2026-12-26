defmodule DarkFlameMaster.GradEquivalenceTest do
  @moduledoc """
  Verifies `Nx.Defn.grad/2` numerical equivalence between `DarkFlameMaster` (CPU & GPU)
  and `Nx.Defn.Evaluator` (`Nx.BinaryBackend`) across elementwise chains, reductions,
  convolutions, pooling (`window_scatter_max`/`min`), and indexing (`indexed_add`).
  """

  use DarkFlameMaster.Case, async: true

  import Nx.Defn

  defn smooth_chain_loss(x) do
    x
    |> Nx.sin()
    |> Nx.multiply(Nx.cos(x))
    |> Nx.add(Nx.log1p(Nx.abs(x)))
    |> Nx.subtract(Nx.tanh(x))
    |> Nx.multiply(Nx.sigmoid(x))
    |> Nx.add(Nx.atan(x))
    |> Nx.add(Nx.erf(x))
    |> Nx.sum()
  end

  defn(smooth_chain_grad(x), do: grad(x, &smooth_chain_loss/1))

  defn pooling_max_grad(x) do
    grad(x, fn t ->
      t
      |> Nx.window_max({1, 1, 2, 2}, strides: [1, 1, 2, 2], padding: :same)
      |> Nx.multiply(Nx.iota({1, 2, 3, 3}, type: :f32) |> Nx.add(1.0))
      |> Nx.sum()
    end)
  end

  defn pooling_min_grad(x) do
    grad(x, fn t ->
      t
      |> Nx.window_min({1, 1, 2, 2}, strides: [1, 1, 2, 2], padding: :valid)
      |> Nx.sum()
    end)
  end

  defn pooling_sum_grad(x) do
    grad(x, fn t ->
      t
      |> Nx.window_sum({1, 1, 3, 3}, strides: [1, 1, 1, 1], padding: :same)
      |> Nx.pow(2)
      |> Nx.sum()
    end)
  end

  defn conv_input_and_kernel_grad(x, k) do
    grad({x, k}, fn {tx, tk} ->
      tx
      |> Nx.conv(tk, strides: [1, 1], padding: :same, feature_group_size: 2)
      |> Nx.tanh()
      |> Nx.sum()
    end)
  end

  defn take_gather_pad_reverse_grad(emb, toks) do
    grad(emb, fn e ->
      e
      |> Nx.take(toks, axis: 0)
      |> Nx.pad(0.0, [{1, 1, 0}, {0, 0, 0}])
      |> Nx.reverse(axes: [0])
      |> Nx.multiply(Nx.iota({6, 4}, type: :f32) |> Nx.add(0.5))
      |> Nx.sum()
    end)
  end

  defn matmul_softmax_grad(x, w) do
    grad({x, w}, fn {tx, tw} ->
      logits = Nx.dot(tx, tw)
      m = Nx.reduce_max(logits, axes: [-1], keep_axes: true)
      ex = Nx.exp(logits - m)
      probs = ex / Nx.sum(ex, axes: [-1], keep_axes: true)
      Nx.sum(probs * probs)
    end)
  end

  test "smooth transcendental elementwise chain grad matches on CPU and GPU" do
    x = Nx.tensor([[-1.2, -0.4, 0.3, 0.9], [1.4, -0.7, 0.1, 2.1]], type: :f32)
    assert_dfm_matches_evaluator(&smooth_chain_grad/1, [x], atol: 1.0e-4, rtol: 1.0e-4)
  end

  test "pooling window_max, window_min, and window_sum grads match on CPU and GPU" do
    # Unique non-tied values so max/min selection is unique
    img =
      0..49
      |> Enum.map(fn i -> (i - 25) * 0.37 + 0.6 end)
      |> Nx.tensor(type: :f32)
      |> Nx.reshape({1, 2, 5, 5})

    # Nx.BinaryBackend in nx 1.1.0 pads window_scatter_max with init_value (0.0)
    # before selecting maxima (fixed upstream in elixir-nx/nx#1987), dropping
    # gradients for all-negative :same-padded windows. Verify exact analytical
    # gradients on mixed-sign input and differential evaluator parity on positive
    # input where nx 1.1.0 BinaryBackend agrees with upstream semantics.
    expected_max_grad =
      Nx.tensor(
        [
          [
            [
              [0.0, 0.0, 0.0, 0.0, 0.0],
              [0.0, 1.0, 0.0, 2.0, 3.0],
              [0.0, 0.0, 0.0, 0.0, 0.0],
              [0.0, 4.0, 0.0, 5.0, 6.0],
              [0.0, 7.0, 0.0, 8.0, 9.0]
            ],
            [
              [0.0, 0.0, 0.0, 0.0, 0.0],
              [0.0, 10.0, 0.0, 11.0, 12.0],
              [0.0, 0.0, 0.0, 0.0, 0.0],
              [0.0, 13.0, 0.0, 14.0, 15.0],
              [0.0, 16.0, 0.0, 17.0, 18.0]
            ]
          ]
        ],
        type: :f32
      )

    for target <- default_targets() do
      got =
        Nx.Defn.jit_apply(&pooling_max_grad/1, [img], compiler: DarkFlameMaster, device: target)

      assert_all_close(got, expected_max_grad, atol: 1.0e-4, rtol: 1.0e-4)
    end

    pos_img = Nx.add(img, 20.0)
    assert_dfm_matches_evaluator(&pooling_max_grad/1, [pos_img], atol: 1.0e-4, rtol: 1.0e-4)
    assert_dfm_matches_evaluator(&pooling_min_grad/1, [img], atol: 1.0e-4, rtol: 1.0e-4)
    assert_dfm_matches_evaluator(&pooling_sum_grad/1, [img], atol: 1.0e-4, rtol: 1.0e-4)
  end

  test "grouped 2D convolution grad wrt input and kernel matches on CPU and GPU" do
    x = Nx.iota({2, 4, 5, 5}, type: :f32) |> Nx.divide(20.0)
    k = Nx.iota({4, 2, 3, 3}, type: :f32) |> Nx.divide(30.0)

    assert_dfm_matches_evaluator(&conv_input_and_kernel_grad/2, [x, k],
      atol: 1.0e-4,
      rtol: 1.0e-4
    )
  end

  test "take (duplicate indices -> indexed_add), pad, and reverse grad matches on CPU and GPU" do
    emb = Nx.iota({5, 4}, type: :f32) |> Nx.divide(10.0)
    toks = Nx.tensor([3, 1, 1, 4], type: :s32)

    assert_dfm_matches_evaluator(
      &take_gather_pad_reverse_grad/2,
      [emb, toks],
      atol: 1.0e-4,
      rtol: 1.0e-4
    )
  end

  test "matmul + softmax grad matches on CPU and GPU" do
    x = Nx.iota({4, 6}, type: :f32) |> Nx.divide(10.0)
    w = Nx.iota({6, 5}, type: :f32) |> Nx.subtract(15.0) |> Nx.divide(20.0)

    assert_dfm_matches_evaluator(&matmul_softmax_grad/2, [x, w], atol: 1.0e-4, rtol: 1.0e-4)
  end
end
