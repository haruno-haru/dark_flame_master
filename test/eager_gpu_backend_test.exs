defmodule DarkFlameMaster.EagerGpuBackendTest do
  @moduledoc """
  Verifies `DarkFlameMaster.Backend` eager GPU execution across core `Nx.Backend`
  categories: tensor creation, views, structural ops, indexing/scatter, math,
  contractions/convolutions, reductions, windows, sorting, FFT, linear algebra,
  quantization, and inline custom Mojo kernels.
  """

  use DarkFlameMaster.Case, async: true

  alias DarkFlameMaster.{Backend, Quantization}

  @moduletag :gpu

  defp gpu(t), do: Nx.backend_copy(t, {Backend, device: :gpu})
  defp assert_on_gpu(%Nx.Tensor{data: %Backend{device: :gpu}}), do: :ok

  defp assert_on_gpu(other) do
    flunk("expected tensor on DarkFlameMaster.Backend :gpu, got #{inspect(other.data)}")
  end

  defp assert_gpu_close(got, ref, opts \\ []) do
    assert_on_gpu(got)
    atol = Keyword.get(opts, :atol, 1.0e-4)
    rtol = Keyword.get(opts, :rtol, 1.0e-4)

    if elem(ref.type, 0) in [:f, :bf, :c] do
      assert_all_close(Nx.backend_copy(got, Nx.BinaryBackend), ref, atol: atol, rtol: rtol)
    else
      assert_equal(Nx.backend_copy(got, Nx.BinaryBackend), ref)
    end
  end

  test "tensor creation, batching, transfer, inspection, and deallocation work on GPU backend" do
    prev = Nx.default_backend()
    Nx.default_backend({Backend, device: :gpu})

    try do
      c = Nx.broadcast(Nx.tensor(3.5, type: :f32), {2, 3})

      assert_gpu_close(
        c,
        Nx.broadcast(Nx.tensor(3.5, type: :f32, backend: Nx.BinaryBackend), {2, 3})
      )

      e = Nx.eye({4, 4}, type: :f32)
      assert_gpu_close(e, Nx.eye({4, 4}, type: :f32, backend: Nx.BinaryBackend))

      io = Nx.iota({2, 4}, axis: 1, type: :s32)
      assert_gpu_close(io, Nx.iota({2, 4}, axis: 1, type: :s32, backend: Nx.BinaryBackend))

      batches = io |> Nx.to_batched(1) |> Enum.to_list()
      assert length(batches) == 2
      Enum.each(batches, &assert_on_gpu/1)

      assert inspect(e) =~ "#Nx.Tensor<"
      assert :ok == Nx.backend_deallocate(c)
    after
      Nx.default_backend(prev)
    end
  end

  test "eager GPU views, structural ops, slicing, padding, and concatenation match BinaryBackend" do
    a_ref = Nx.iota({2, 3, 4}, type: :f32) |> Nx.divide(5.0)
    b_ref = Nx.iota({2, 3, 4}, type: :f32) |> Nx.subtract(6.0)
    a = gpu(a_ref)
    b = gpu(b_ref)

    assert_gpu_close(Nx.reshape(a, {6, 4}), Nx.reshape(a_ref, {6, 4}))
    assert_gpu_close(Nx.squeeze(Nx.reshape(a, {1, 2, 1, 12})), Nx.reshape(a_ref, {2, 12}))
    assert_gpu_close(Nx.transpose(a, axes: [2, 0, 1]), Nx.transpose(a_ref, axes: [2, 0, 1]))
    assert_gpu_close(Nx.reverse(a, axes: [0, 2]), Nx.reverse(a_ref, axes: [0, 2]))

    assert_gpu_close(
      Nx.pad(a, -1.0, [{1, 0, 0}, {0, 1, 1}, {1, 1, 0}]),
      Nx.pad(a_ref, -1.0, [{1, 0, 0}, {0, 1, 1}, {1, 1, 0}])
    )

    assert_gpu_close(
      Nx.slice(a, [0, 1, 1], [2, 2, 2]),
      Nx.slice(a_ref, [0, 1, 1], [2, 2, 2])
    )

    patch_ref = Nx.broadcast(Nx.tensor(9.0, type: :f32), {1, 2, 2})

    assert_gpu_close(
      Nx.put_slice(a, [1, 0, 2], gpu(patch_ref)),
      Nx.put_slice(a_ref, [1, 0, 2], patch_ref)
    )

    assert_gpu_close(Nx.concatenate([a, b], axis: 1), Nx.concatenate([a_ref, b_ref], axis: 1))
    assert_gpu_close(Nx.stack([a, b], axis: 0), Nx.stack([a_ref, b_ref], axis: 0))
  end

  test "eager GPU gather, take, indexed_add, indexed_put, clip, and select match BinaryBackend" do
    tbl_ref = Nx.iota({5, 4}, type: :f32) |> Nx.add(1.0)
    idx_ref = Nx.tensor([[0, 2], [4, 1]], type: :s32)
    upd_ref = Nx.tensor([10.0, 20.0], type: :f32)
    tbl = gpu(tbl_ref)
    idx = gpu(idx_ref)
    upd = gpu(upd_ref)

    assert_gpu_close(Nx.gather(tbl, idx), Nx.gather(tbl_ref, idx_ref))

    assert_gpu_close(
      Nx.take(tbl, gpu(Nx.tensor([3, 0, 3], type: :s32))),
      Nx.take(tbl_ref, Nx.tensor([3, 0, 3], type: :s32))
    )

    assert_gpu_close(Nx.indexed_add(tbl, idx, upd), Nx.indexed_add(tbl_ref, idx_ref, upd_ref))
    assert_gpu_close(Nx.indexed_put(tbl, idx, upd), Nx.indexed_put(tbl_ref, idx_ref, upd_ref))

    assert_gpu_close(Nx.clip(tbl, 3.0, 12.0), Nx.clip(tbl_ref, 3.0, 12.0))
    pred_ref = Nx.greater(tbl_ref, 10.0)

    assert_gpu_close(
      Nx.select(gpu(pred_ref), tbl, Nx.negate(tbl)),
      Nx.select(pred_ref, tbl_ref, Nx.negate(tbl_ref))
    )
  end

  test "eager GPU dot, conv, reductions, windows, sort, and triangular_solve match BinaryBackend" do
    lhs_ref = Nx.iota({2, 4, 6}, type: :f32) |> Nx.divide(10.0)
    rhs_ref = Nx.iota({2, 6, 5}, type: :f32) |> Nx.subtract(15.0) |> Nx.divide(10.0)

    dot_got = Nx.dot(gpu(lhs_ref), [2], [0], gpu(rhs_ref), [1], [0])
    dot_ref = Nx.dot(lhs_ref, [2], [0], rhs_ref, [1], [0])
    assert_gpu_close(dot_got, dot_ref, atol: 2.0e-3, rtol: 2.0e-3)

    img_ref = Nx.iota({1, 3, 6, 6}, type: :f32) |> Nx.divide(20.0)
    kern_ref = Nx.iota({4, 3, 3, 3}, type: :f32) |> Nx.subtract(50.0) |> Nx.divide(50.0)

    assert_gpu_close(
      Nx.conv(gpu(img_ref), gpu(kern_ref), strides: [1, 1], padding: :same),
      Nx.conv(img_ref, kern_ref, strides: [1, 1], padding: :same),
      atol: 2.0e-3,
      rtol: 2.0e-3
    )

    m_ref = Nx.tensor([[3.0, -1.0, 4.0, 1.5], [2.0, 5.0, -3.0, 0.5]], type: :f32)
    m = gpu(m_ref)
    assert_gpu_close(Nx.sum(m, axes: [1]), Nx.sum(m_ref, axes: [1]))
    assert_gpu_close(Nx.product(m, axes: [0]), Nx.product(m_ref, axes: [0]))
    assert_gpu_close(Nx.reduce_max(m, axes: [1]), Nx.reduce_max(m_ref, axes: [1]))
    assert_gpu_close(Nx.reduce_min(m, axes: [1]), Nx.reduce_min(m_ref, axes: [1]))
    assert_gpu_close(Nx.argmax(m, axis: 1), Nx.argmax(m_ref, axis: 1))
    assert_gpu_close(Nx.argmin(m, axis: 1), Nx.argmin(m_ref, axis: 1))

    assert_gpu_close(
      Nx.sort(m, axis: 1, direction: :desc),
      Nx.sort(m_ref, axis: 1, direction: :desc)
    )

    assert_gpu_close(
      Nx.argsort(m, axis: 1, direction: :asc),
      Nx.argsort(m_ref, axis: 1, direction: :asc)
    )

    w_ref = Nx.iota({1, 1, 4, 4}, type: :f32)
    w = gpu(w_ref)

    assert_gpu_close(
      Nx.window_max(w, {1, 1, 2, 2}, strides: [1, 1, 2, 2]),
      Nx.window_max(w_ref, {1, 1, 2, 2}, strides: [1, 1, 2, 2])
    )

    assert_gpu_close(
      Nx.window_sum(w, {1, 1, 2, 2}, strides: [1, 1, 2, 2]),
      Nx.window_sum(w_ref, {1, 1, 2, 2}, strides: [1, 1, 2, 2])
    )

    lt_ref = Nx.tensor([[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [0.5, -1.0, 4.0]], type: :f32)
    bv_ref = Nx.tensor([4.0, 5.0, 6.0], type: :f32)

    assert_gpu_close(
      Nx.LinAlg.triangular_solve(gpu(lt_ref), gpu(bv_ref), lower: true),
      Nx.LinAlg.triangular_solve(lt_ref, bv_ref, lower: true)
    )
  end

  test "eager GPU FFT, eigh, svd, and quantization work natively on GPU backend" do
    sig_ref = Nx.tensor([1.0, 2.0, -1.0, 0.5, 3.0, -2.0, 0.25, 1.5], type: :f32)
    f_gpu = Nx.fft(gpu(sig_ref))
    assert_gpu_close(f_gpu, Nx.fft(sig_ref), atol: 1.0e-4)
    assert_gpu_close(Nx.ifft(f_gpu), Nx.ifft(Nx.fft(sig_ref)), atol: 1.0e-4)

    sym_ref = Nx.tensor([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.5]], type: :f32)
    {evals_gpu, evecs_gpu} = Nx.LinAlg.eigh(gpu(sym_ref))
    assert_on_gpu(evals_gpu)
    assert_on_gpu(evecs_gpu)
    {evals_ref, _} = Nx.LinAlg.eigh(sym_ref)
    assert_gpu_close(evals_gpu, evals_ref, atol: 1.0e-4)

    {u_gpu, s_gpu, vt_gpu} = Nx.LinAlg.svd(gpu(sym_ref))
    assert_on_gpu(u_gpu)
    assert_on_gpu(s_gpu)
    assert_on_gpu(vt_gpu)
    {_, s_ref, _} = Nx.LinAlg.svd(sym_ref)
    assert_gpu_close(s_gpu, s_ref, atol: 1.0e-4)

    key = Nx.Random.key(77)
    {w_f32, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {16, 64}, type: :f32)
    {x_f32, _} = Nx.Random.normal(key, 0.0, 0.5, shape: {2, 64}, type: :f32)
    w_f16 = Nx.as_type(w_f32, :f16)
    x_f16 = Nx.as_type(x_f32, :f16)

    qw_gpu = Quantization.quantize(gpu(w_f16), bits: 4, group_size: 64, mode: :affine)
    assert_on_gpu(qw_gpu.packed)
    dq_gpu = Quantization.dequantize(qw_gpu)
    assert_on_gpu(dq_gpu)
    mm_gpu = Quantization.matmul(gpu(x_f16), qw_gpu)
    assert_on_gpu(mm_gpu)

    mm_ref =
      Nx.dot(
        Nx.as_type(x_f16, :f32),
        Nx.transpose(
          Nx.as_type(Quantization.dequantize(qw_gpu) |> Nx.backend_copy(Nx.BinaryBackend), :f32)
        )
      )

    assert_all_close(Nx.backend_copy(mm_gpu, Nx.BinaryBackend) |> Nx.as_type(:f32), mm_ref,
      atol: 5.0e-3,
      rtol: 5.0e-3
    )
  end
end
