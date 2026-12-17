defmodule DarkFlameMaster.BackendDynamicEagerTest do
  @moduledoc """
  Verifies shape-polymorphic eager kernel reuse across unseen shapes and ranks on
  `DarkFlameMaster.Backend` (CPU and GPU), edge-case and fallback semantics, and
  complete isolation from AOT `Nx.defn` compilation.
  """

  use DarkFlameMaster.Case, async: false

  alias DarkFlameMaster.{Backend, Quantization, Toolchain}

  @cache_table :dark_flame_master_kernel_cache

  defp put_on(t, device), do: Nx.backend_copy(t, {Backend, device: device})

  defp assert_on_device(%Nx.Tensor{data: %Backend{device: device}}, device), do: :ok

  defp assert_on_device(other, expected) do
    flunk("expected tensor on DarkFlameMaster.Backend :#{expected}, got #{inspect(other.data)}")
  end

  defp assert_matches(got, ref, device, opts \\ []) do
    assert_on_device(got, device)
    assert got.shape == ref.shape
    assert got.type == ref.type
    atol = Keyword.get(opts, :atol, 1.0e-4)
    rtol = Keyword.get(opts, :rtol, 1.0e-4)
    got_bin = Nx.backend_copy(got, Nx.BinaryBackend)

    if elem(ref.type, 0) in [:f, :bf, :c, :f8_e4m3fn] do
      assert_all_close(got_bin, ref, atol: atol, rtol: rtol)
    else
      assert_equal(got_bin, ref)
    end
  end

  defp compiled_artifact_count do
    dir = Toolchain.cache_root()
    Path.wildcard(Path.join([dir, "**", "libdfm_*.{dylib,so}"])) |> length()
  end

  defp cache_size do
    case :ets.info(@cache_table, :size) do
      :undefined -> 0
      n when is_integer(n) -> n
    end
  end

  defp assert_zero_recompiles(label, fun) do
    ets_before = cache_size()
    disk_before = compiled_artifact_count()
    result = fun.()
    ets_after = cache_size()
    disk_after = compiled_artifact_count()

    assert ets_after == ets_before,
           "#{label}: expected 0 new kernel cache entries, got #{ets_after - ets_before}"

    assert disk_after == disk_before,
           "#{label}: expected 0 new compiled Mojo artifacts on disk, got #{disk_after - disk_before}"

    result
  end

  defp make_f32(shape, offset \\ 1.0, scale \\ 0.125) do
    Nx.iota(shape, type: :f32, backend: Nx.BinaryBackend)
    |> Nx.add(offset)
    |> Nx.multiply(scale)
  end

  defp run_dynamic_eager_reuse_suite(device) do
    backend = {Backend, device: device}

    # 1. Creation and views: eye, iota, broadcast, reshape, squeeze
    _ = Nx.eye({3, 3}, type: :f32, backend: backend)
    _ = Nx.iota({2, 3}, axis: 1, type: :f32, backend: backend)
    _ = Nx.broadcast(Nx.tensor(2.5, type: :f32, backend: backend), {2, 3})

    _ =
      Nx.broadcast(Nx.tensor([1.0, 2.0, 3.0], type: :f32, backend: backend), {1, 3, 1}, axes: [1])

    _ = Nx.broadcast(Nx.tensor([1.0, 2.0, 3.0], type: :f32, backend: backend), {2, 3})
    _ = Nx.reshape(Nx.iota({6}, type: :f32, backend: backend), {2, 3})
    _ = Nx.squeeze(Nx.iota({1, 3, 1}, type: :f32, backend: backend))

    assert_zero_recompiles("#{device} creation and views", fn ->
      for n <- [5, 7, 11] do
        assert_matches(
          Nx.eye({n, n}, type: :f32, backend: backend),
          Nx.eye({n, n}, type: :f32, backend: Nx.BinaryBackend),
          device
        )
      end

      for {shape, axis} <- [{{7}, 0}, {{5, 7}, 1}, {{2, 3, 5}, 2}] do
        assert_matches(
          Nx.iota(shape, axis: axis, type: :f32, backend: backend),
          Nx.iota(shape, axis: axis, type: :f32, backend: Nx.BinaryBackend),
          device
        )
      end

      for shape <- [{7}, {3, 5}, {2, 3, 5}] do
        s = Nx.tensor(3.25, type: :f32, backend: backend)
        s_ref = Nx.tensor(3.25, type: :f32, backend: Nx.BinaryBackend)
        assert_matches(Nx.broadcast(s, shape), Nx.broadcast(s_ref, shape), device)
      end

      v_ref = make_f32({5})
      v = put_on(v_ref, device)

      assert_matches(
        Nx.broadcast(v, {1, 5, 1}, axes: [1]),
        Nx.broadcast(v_ref, {1, 5, 1}, axes: [1]),
        device
      )

      assert_matches(Nx.broadcast(v, {3, 5}), Nx.broadcast(v_ref, {3, 5}), device)
      assert_matches(Nx.broadcast(v, {2, 3, 5}), Nx.broadcast(v_ref, {2, 3, 5}), device)

      r_ref = make_f32({2, 3, 5})
      r = put_on(r_ref, device)
      assert_matches(Nx.reshape(r, {5, 6}), Nx.reshape(r_ref, {5, 6}), device)
      assert_matches(Nx.reshape(r, {1, 30, 1}), Nx.reshape(r_ref, {1, 30, 1}), device)

      sq_ref = make_f32({1, 7, 1, 3, 1})
      sq = put_on(sq_ref, device)
      assert_matches(Nx.squeeze(sq), Nx.squeeze(sq_ref), device)
    end)

    # 2. Unary and binary (equal, scalar RHS/LHS, 3D canonical broadcast, outer broadcast)
    w_a = put_on(make_f32({2, 3}), device)
    w_b = put_on(make_f32({2, 3}, 2.0), device)
    w_s = put_on(Nx.tensor(1.5, type: :f32, backend: Nx.BinaryBackend), device)
    w_row = put_on(make_f32({3}), device)
    w_col = put_on(make_f32({2, 1}), device)
    w_o1 = put_on(make_f32({2, 1}), device)
    w_o2 = put_on(make_f32({1, 3}), device)

    _ = Nx.sin(w_a)
    _ = Nx.add(w_a, w_b)
    _ = Nx.add(w_a, w_s)
    _ = Nx.subtract(w_s, w_a)
    _ = Nx.add(w_a, w_row)
    _ = Nx.add(w_row, w_a)
    _ = Nx.add(w_a, w_col)
    _ = Nx.add(w_o1, w_o2)
    _ = Nx.multiply(w_o2, w_o1)

    assert_zero_recompiles("#{device} unary and binary broadcasts", fn ->
      for shape <- [{7}, {3, 5}, {2, 4, 3}, {2, 3, 2, 5}] do
        a_ref = make_f32(shape, 1.0)
        b_ref = make_f32(shape, -2.0)
        a = put_on(a_ref, device)
        b = put_on(b_ref, device)

        assert_matches(Nx.sin(a), Nx.sin(a_ref), device)
        assert_matches(Nx.add(a, b), Nx.add(a_ref, b_ref), device)
        assert_matches(Nx.add(a, 2.5), Nx.add(a_ref, 2.5), device)
        assert_matches(Nx.subtract(4.0, a), Nx.subtract(4.0, a_ref), device)

        one_ref = Nx.tensor([[1.5]], type: :f32, backend: Nx.BinaryBackend)
        assert_matches(Nx.add(a, put_on(one_ref, device)), Nx.add(a_ref, one_ref), device)
      end

      # Row, col, and CNN channel broadcasts all reuse :bcast3d_rhs / :bcast3d_lhs
      for {lhs_shape, rhs_shape} <- [
            {{5, 7}, {7}},
            {{5, 7}, {5, 1}},
            {{2, 3, 5}, {3, 1}},
            {{2, 5, 3, 7}, {1, 5, 1, 1}},
            {{2, 3, 5, 7}, {1, 1, 5, 7}}
          ] do
        l_ref = make_f32(lhs_shape, 1.0)
        r_ref = make_f32(rhs_shape, 0.5)
        l = put_on(l_ref, device)
        r = put_on(r_ref, device)
        assert_matches(Nx.add(l, r), Nx.add(l_ref, r_ref), device)
        assert_matches(Nx.add(r, l), Nx.add(r_ref, l_ref), device)
      end

      # Outer broadcasts across unseen dims
      for {m, n} <- [{5, 7}, {3, 11}] do
        a_ref = make_f32({m, 1})
        b_ref = make_f32({1, n})
        a = put_on(a_ref, device)
        b = put_on(b_ref, device)
        assert_matches(Nx.add(a, b), Nx.add(a_ref, b_ref), device)
        assert_matches(Nx.multiply(b, a), Nx.multiply(b_ref, a_ref), device)
      end
    end)

    # 3. Clip and select
    p_w = put_on(Nx.greater(make_f32({2, 3}, -2.0), 0.0), device)
    _ = Nx.clip(w_a, 0.2, 0.7)
    _ = Nx.select(p_w, w_a, w_b)
    _ = Nx.select(p_w, w_a, w_s)
    _ = Nx.select(put_on(Nx.tensor(1, type: :u8, backend: Nx.BinaryBackend), device), w_a, w_b)

    assert_zero_recompiles("#{device} clip and select", fn ->
      for shape <- [{7}, {3, 5}, {2, 3, 5}] do
        a_ref = make_f32(shape, -4.0)
        b_ref = make_f32(shape, 3.0)
        p_ref = Nx.greater(a_ref, 0.0)
        s_ref = Nx.tensor(-9.0, type: :f32, backend: Nx.BinaryBackend)
        ps_ref = Nx.tensor(0, type: :u8, backend: Nx.BinaryBackend)

        a = put_on(a_ref, device)
        b = put_on(b_ref, device)
        p = put_on(p_ref, device)

        assert_matches(Nx.clip(a, -0.25, 0.5), Nx.clip(a_ref, -0.25, 0.5), device)
        assert_matches(Nx.select(p, a, b), Nx.select(p_ref, a_ref, b_ref), device)

        assert_matches(
          Nx.select(p, a, put_on(s_ref, device)),
          Nx.select(p_ref, a_ref, s_ref),
          device
        )

        assert_matches(
          Nx.select(put_on(ps_ref, device), a, b),
          Nx.select(ps_ref, a_ref, b_ref),
          device
        )
      end
    end)

    # 4. Slicing and to_batched
    s_w = put_on(make_f32({4, 3}), device)
    _ = Nx.slice_along_axis(s_w, 0, 1, axis: 0)
    _ = Nx.slice_along_axis(s_w, 0, 2, axis: 0)

    _ =
      Nx.slice(s_w, [put_on(Nx.tensor(1, type: :s32, backend: Nx.BinaryBackend), device), 0], [
        1,
        3
      ])

    _ = s_w |> Nx.to_batched(2) |> Enum.to_list()

    assert_zero_recompiles("#{device} single-axis slice and to_batched", fn ->
      # t[i] indexing across unseen ranks/shapes/indices (len = 1)
      for shape <- [{7}, {5, 7}, {3, 5, 4}] do
        ref = make_f32(shape)
        t = put_on(ref, device)
        last = elem(shape, 0) - 1

        for idx <- [0, 1, last] do
          assert_matches(t[idx], ref[idx], device)
        end

        dyn_idx = put_on(Nx.tensor(1, type: :s32, backend: Nx.BinaryBackend), device)

        assert_matches(
          Nx.slice(t, [dyn_idx | List.duplicate(0, tuple_size(shape) - 1)], [
            1 | tl(Tuple.to_list(shape))
          ]),
          Nx.slice(ref, [1 | List.duplicate(0, tuple_size(shape) - 1)], [
            1 | tl(Tuple.to_list(shape))
          ]),
          device
        )
      end

      # Slice along interior axis with len = 2
      ref3 = make_f32({3, 7, 5})
      t3 = put_on(ref3, device)

      for start <- [0, 2, 5] do
        assert_matches(
          Nx.slice_along_axis(t3, start, 2, axis: 1),
          Nx.slice_along_axis(ref3, start, 2, axis: 1),
          device
        )
      end

      # to_batched across 8 full batches with unseen shape (16 x 7)
      bat_ref = make_f32({16, 7})
      bat = put_on(bat_ref, device)
      got_batches = bat |> Nx.to_batched(2) |> Enum.to_list()
      ref_batches = bat_ref |> Nx.to_batched(2) |> Enum.to_list()
      assert length(got_batches) == 8

      Enum.zip(got_batches, ref_batches)
      |> Enum.each(fn {g, r} -> assert_matches(g, r, device) end)
    end)

    # 5. Structural: transpose, reverse, concatenate, stack
    _ = Nx.transpose(w_a)
    _ = Nx.transpose(put_on(make_f32({2, 3, 4}), device), axes: [2, 0, 1])
    _ = Nx.transpose(put_on(make_f32({2, 2, 3, 4}), device), axes: [0, 2, 1, 3])
    _ = Nx.reverse(w_a, axes: [0])
    _ = Nx.concatenate([w_a, w_b], axis: 1)
    _ = Nx.stack([w_a, w_b], axis: 0)

    assert_zero_recompiles("#{device} transpose, reverse, concat, stack", fn ->
      for shape <- [{5, 7}, {3, 11}] do
        ref = make_f32(shape)
        t = put_on(ref, device)
        assert_matches(Nx.transpose(t), Nx.transpose(ref), device)
      end

      t3_ref = make_f32({3, 5, 7})
      t3 = put_on(t3_ref, device)

      assert_matches(
        Nx.transpose(t3, axes: [2, 0, 1]),
        Nx.transpose(t3_ref, axes: [2, 0, 1]),
        device
      )

      t4_ref = make_f32({2, 5, 3, 7})
      t4 = put_on(t4_ref, device)

      assert_matches(
        Nx.transpose(t4, axes: [0, 2, 1, 3]),
        Nx.transpose(t4_ref, axes: [0, 2, 1, 3]),
        device
      )

      # Reverse single and multi-axis across ranks
      assert_matches(Nx.reverse(t3, axes: [1]), Nx.reverse(t3_ref, axes: [1]), device)
      assert_matches(Nx.reverse(t3, axes: [0, 2]), Nx.reverse(t3_ref, axes: [0, 2]), device)

      # Concatenate 2 and 4 tensors + stack along multiple axes
      c1_ref = make_f32({3, 2, 5}, 1.0)
      c2_ref = make_f32({3, 4, 5}, 10.0)
      c3_ref = make_f32({3, 3, 5}, 20.0)
      c4_ref = make_f32({3, 1, 5}, 30.0)
      [c1, c2, c3, c4] = Enum.map([c1_ref, c2_ref, c3_ref, c4_ref], &put_on(&1, device))

      assert_matches(
        Nx.concatenate([c1, c2], axis: 1),
        Nx.concatenate([c1_ref, c2_ref], axis: 1),
        device
      )

      assert_matches(
        Nx.concatenate([c1, c2, c3, c4], axis: 1),
        Nx.concatenate([c1_ref, c2_ref, c3_ref, c4_ref], axis: 1),
        device
      )

      s1_ref = make_f32({5, 7}, 1.0)
      s2_ref = make_f32({5, 7}, 2.0)
      s3_ref = make_f32({5, 7}, 3.0)
      [s1, s2, s3] = Enum.map([s1_ref, s2_ref, s3_ref], &put_on(&1, device))

      for ax <- [0, 1, 2] do
        assert_matches(
          Nx.stack([s1, s2, s3], axis: ax),
          Nx.stack([s1_ref, s2_ref, s3_ref], axis: ax),
          device
        )
      end
    end)

    # 6. Reductions, argmax/argmin, sort/argsort
    _ = Nx.sum(w_a)
    _ = Nx.sum(w_a, axes: [1])
    _ = Nx.product(w_a, axes: [0])
    _ = Nx.reduce_max(w_a)
    _ = Nx.reduce_max(w_a, axes: [1])
    _ = Nx.reduce_min(w_a)
    _ = Nx.reduce_min(w_a, axes: [1])
    _ = Nx.all(w_a)
    _ = Nx.any(w_a)
    _ = Nx.any(w_a, axes: [1])
    _ = Nx.argmax(w_a)
    _ = Nx.argmax(w_a, axis: 1)
    _ = Nx.argmin(w_a, axis: 1, tie_break: :high)
    _ = Nx.sort(w_a, axis: 1, direction: :desc)
    _ = Nx.argsort(w_a, axis: 1, direction: :asc)

    assert_zero_recompiles("#{device} reductions, argmax/argmin, sort/argsort", fn ->
      for shape <- [{7}, {5, 7}, {2, 3, 5}] do
        ref = make_f32(shape, -3.0)
        t = put_on(ref, device)
        last_ax = tuple_size(shape) - 1

        assert_matches(Nx.sum(t), Nx.sum(ref), device, atol: 1.0e-3)

        assert_matches(
          Nx.sum(t, axes: [last_ax], keep_axes: true),
          Nx.sum(ref, axes: [last_ax], keep_axes: true),
          device,
          atol: 1.0e-3
        )

        assert_matches(Nx.reduce_max(t), Nx.reduce_max(ref), device)

        assert_matches(
          Nx.reduce_max(t, axes: [0]),
          Nx.reduce_max(ref, axes: [0]),
          device
        )

        assert_matches(
          Nx.reduce_min(t, axes: [last_ax]),
          Nx.reduce_min(ref, axes: [last_ax]),
          device
        )

        assert_matches(Nx.all(t), Nx.all(ref), device)
        assert_matches(Nx.any(t, axes: [last_ax]), Nx.any(ref, axes: [last_ax]), device)
        assert_matches(Nx.argmax(t), Nx.argmax(ref), device)
        assert_matches(Nx.argmax(t, axis: last_ax), Nx.argmax(ref, axis: last_ax), device)

        assert_matches(
          Nx.argmin(t, axis: last_ax, tie_break: :high),
          Nx.argmin(ref, axis: last_ax, tie_break: :high),
          device
        )

        assert_matches(
          Nx.sort(t, axis: last_ax, direction: :desc),
          Nx.sort(ref, axis: last_ax, direction: :desc),
          device
        )

        assert_matches(
          Nx.argsort(t, axis: last_ax, direction: :asc),
          Nx.argsort(ref, axis: last_ax, direction: :asc),
          device
        )
      end

      # Contiguous multi-axis reduction {2, 3, 5, 4} over axes [1, 2]
      m4_ref = make_f32({2, 3, 5, 4}, 0.5, 0.05)
      m4 = put_on(m4_ref, device)

      assert_matches(
        Nx.sum(m4, axes: [1, 2]),
        Nx.sum(m4_ref, axes: [1, 2]),
        device,
        atol: 1.0e-3
      )

      assert_matches(
        Nx.product(m4, axes: [1, 2], keep_axes: true),
        Nx.product(m4_ref, axes: [1, 2], keep_axes: true),
        device,
        atol: 1.0e-3
      )
    end)

    # 7. Dot: 1D, 2D NN/NT/TN, mat-vec, vec-mat, NDx2D linear, 3D/4D batched NN/NT/TN
    v_w = put_on(make_f32({3}), device)
    m1_w = put_on(make_f32({2, 3}), device)
    m2_w = put_on(make_f32({3, 4}), device)
    m3_w = put_on(make_f32({4, 3}), device)
    m4_w = put_on(make_f32({2, 4}), device)
    b1_w = put_on(make_f32({2, 2, 3}), device)
    b2_w = put_on(make_f32({2, 3, 4}), device)
    b3_w = put_on(make_f32({2, 4, 3}), device)
    b4_w = put_on(make_f32({2, 2, 4}), device)

    _ = Nx.dot(v_w, v_w)
    _ = Nx.dot(m1_w, m2_w)
    _ = Nx.dot(m1_w, [1], m3_w, [1])
    _ = Nx.dot(m1_w, [0], m4_w, [0])
    _ = Nx.dot(b1_w, [2], [0], b2_w, [1], [0])
    _ = Nx.dot(b1_w, [2], [0], b3_w, [2], [0])
    _ = Nx.dot(b1_w, [1], [0], b4_w, [1], [0])

    assert_zero_recompiles("#{device} dot variants across shapes and ranks", fn ->
      # 1D inner
      u_ref = make_f32({11})
      v_ref = make_f32({11}, -2.0)

      assert_matches(
        Nx.dot(put_on(u_ref, device), put_on(v_ref, device)),
        Nx.dot(u_ref, v_ref),
        device,
        atol: 1.0e-3
      )

      # 2D NN, NT, TN, mat-vec, vec-mat, 3D linear
      a_ref = make_f32({5, 7}, 0.5, 0.05)
      b_ref = make_f32({7, 9}, -1.0, 0.05)
      bt_ref = make_f32({9, 7}, -1.0, 0.05)
      at_ref = make_f32({5, 9}, 0.2, 0.05)
      vec7_ref = make_f32({7}, 0.5, 0.05)
      vec5_ref = make_f32({5}, 0.5, 0.05)
      seq_ref = make_f32({2, 5, 7}, 0.5, 0.05)

      a = put_on(a_ref, device)
      b = put_on(b_ref, device)
      bt = put_on(bt_ref, device)
      at = put_on(at_ref, device)
      vec7 = put_on(vec7_ref, device)
      vec5 = put_on(vec5_ref, device)
      seq = put_on(seq_ref, device)

      dot_tol = if device == :gpu, do: [atol: 2.0e-3, rtol: 2.0e-3], else: [atol: 1.0e-3]

      assert_matches(Nx.dot(a, b), Nx.dot(a_ref, b_ref), device, dot_tol)

      assert_matches(Nx.dot(a, [1], bt, [1]), Nx.dot(a_ref, [1], bt_ref, [1]), device, dot_tol)

      assert_matches(Nx.dot(a, [0], at, [0]), Nx.dot(a_ref, [0], at_ref, [0]), device, dot_tol)

      assert_matches(Nx.dot(a, vec7), Nx.dot(a_ref, vec7_ref), device, dot_tol)
      assert_matches(Nx.dot(vec5, a), Nx.dot(vec5_ref, a_ref), device, dot_tol)
      assert_matches(Nx.dot(seq, b), Nx.dot(seq_ref, b_ref), device, dot_tol)

      assert_matches(
        Nx.dot(seq, [2], bt, [1]),
        Nx.dot(seq_ref, [2], bt_ref, [1]),
        device,
        dot_tol
      )

      # 4D multi-head attention Q@K^T, P@V, and TN
      q_ref = make_f32({2, 3, 5, 7}, 0.1, 0.02)
      k_ref = make_f32({2, 3, 6, 7}, -0.5, 0.02)
      v4_ref = make_f32({2, 3, 7, 4}, 0.3, 0.02)
      q = put_on(q_ref, device)
      k = put_on(k_ref, device)
      v4 = put_on(v4_ref, device)

      assert_matches(
        Nx.dot(q, [3], [0, 1], k, [3], [0, 1]),
        Nx.dot(q_ref, [3], [0, 1], k_ref, [3], [0, 1]),
        device,
        dot_tol
      )

      assert_matches(
        Nx.dot(q, [3], [0, 1], v4, [2], [0, 1]),
        Nx.dot(q_ref, [3], [0, 1], v4_ref, [2], [0, 1]),
        device,
        dot_tol
      )

      t4a_ref = make_f32({2, 3, 5, 4}, 0.2, 0.02)
      t4b_ref = make_f32({2, 3, 5, 6}, -0.2, 0.02)

      assert_matches(
        Nx.dot(put_on(t4a_ref, device), [2], [0, 1], put_on(t4b_ref, device), [2], [0, 1]),
        Nx.dot(t4a_ref, [2], [0, 1], t4b_ref, [2], [0, 1]),
        device,
        dot_tol
      )
    end)

    # 8. FFT / IFFT and LinAlg.eigh
    sig_w = put_on(make_f32({4}), device)
    fw = Nx.fft(sig_w)
    _ = Nx.ifft(fw)

    sym_w =
      put_on(Nx.tensor([[3.0, 0.5], [0.5, 2.0]], type: :f32, backend: Nx.BinaryBackend), device)

    _ = Nx.LinAlg.eigh(sym_w)

    assert_zero_recompiles("#{device} fft/ifft and eigh", fn ->
      for shape <- [{8}, {3, 6}, {2, 2, 10}] do
        ref = make_f32(shape, -2.0, 0.1)
        t = put_on(ref, device)
        f = Nx.fft(t)
        f_ref = Nx.fft(ref)
        assert_matches(f, f_ref, device, atol: 1.0e-3)
        assert_matches(Nx.ifft(f), Nx.ifft(f_ref), device, atol: 1.0e-3)
      end

      for {batch_dims, n} <- [{[], 3}, {[], 5}, {[2], 4}, {[2, 2], 3}] do
        a_ref = make_f32(List.to_tuple(batch_dims ++ [n, n]), 0.5, 0.05)
        rank = tuple_size(a_ref.shape)
        perm = Enum.to_list(0..(rank - 3)//1) ++ [rank - 1, rank - 2]
        sym_ref = Nx.add(a_ref, Nx.transpose(a_ref, axes: perm))
        {w_got, v_got} = Nx.LinAlg.eigh(put_on(sym_ref, device))
        {w_ref, _v_ref} = Nx.LinAlg.eigh(sym_ref)
        assert_matches(w_got, w_ref, device, atol: 1.0e-3)
        assert_on_device(v_got, device)
        assert v_got.shape == sym_ref.shape
      end
    end)
  end

  defp run_edge_cases_and_fallbacks(device) do
    # Empty tensors and reduction identities
    empty_f32_ref = Nx.tensor([], type: :f32, backend: Nx.BinaryBackend)
    empty_f32 = put_on(empty_f32_ref, device)
    assert_matches(Nx.sum(empty_f32), Nx.sum(empty_f32_ref), device)
    assert_matches(Nx.product(empty_f32), Nx.product(empty_f32_ref), device)
    assert_matches(Nx.all(empty_f32), Nx.all(empty_f32_ref), device)
    assert_matches(Nx.any(empty_f32), Nx.any(empty_f32_ref), device)

    # Empty dot contracting dim k=0 -> zero matrix
    z_l_ref = Nx.iota({2, 0}, type: :f32, backend: Nx.BinaryBackend)
    z_r_ref = Nx.iota({0, 3}, type: :f32, backend: Nx.BinaryBackend)

    assert_matches(
      Nx.dot(put_on(z_l_ref, device), put_on(z_r_ref, device)),
      Nx.dot(z_l_ref, z_r_ref),
      device
    )

    # Concatenate with an empty input
    non_empty_ref = make_f32({2, 3})
    empty_2d_ref = Nx.iota({0, 3}, type: :f32, backend: Nx.BinaryBackend)

    assert_matches(
      Nx.concatenate([put_on(empty_2d_ref, device), put_on(non_empty_ref, device)], axis: 0),
      Nx.concatenate([empty_2d_ref, non_empty_ref], axis: 0),
      device
    )

    # Empty axes reduction for :all/:any must normalize to boolean 0/1
    int_ref = Nx.tensor([2, 0, -5], type: :s32, backend: Nx.BinaryBackend)
    int_t = put_on(int_ref, device)
    assert_matches(Nx.all(int_t, axes: []), Nx.all(int_ref, axes: []), device)
    assert_matches(Nx.any(int_t, axes: []), Nx.any(int_ref, axes: []), device)

    # Mixed-dtype dot and concatenate
    s32_ref = Nx.tensor([[1, 2, 3], [4, 5, 6]], type: :s32, backend: Nx.BinaryBackend)

    f32_ref =
      Nx.tensor([[0.5, -1.0], [1.5, 2.0], [-0.5, 0.25]], type: :f32, backend: Nx.BinaryBackend)

    assert_matches(
      Nx.dot(put_on(s32_ref, device), put_on(f32_ref, device)),
      Nx.dot(s32_ref, f32_ref),
      device
    )

    c_s32 = Nx.tensor([1, 2], type: :s32, backend: Nx.BinaryBackend)
    c_f32 = Nx.tensor([3.5, 4.5], type: :f32, backend: Nx.BinaryBackend)

    assert_matches(
      Nx.concatenate([put_on(c_s32, device), put_on(c_f32, device)]),
      Nx.concatenate([c_s32, c_f32]),
      device
    )

    # Specialized fallback paths: non-contiguous broadcast, non-contiguous reduce, strided slice
    a3_ref = make_f32({2, 3, 4})
    g_ref = make_f32({2, 1, 4}, 2.0)

    assert_matches(
      Nx.add(put_on(a3_ref, device), put_on(g_ref, device)),
      Nx.add(a3_ref, g_ref),
      device
    )

    assert_matches(
      Nx.sum(put_on(a3_ref, device), axes: [0, 2]),
      Nx.sum(a3_ref, axes: [0, 2]),
      device
    )

    assert_matches(
      Nx.slice(put_on(a3_ref, device), [0, 0, 0], [2, 3, 4], strides: [1, 2, 2]),
      Nx.slice(a3_ref, [0, 0, 0], [2, 3, 4], strides: [1, 2, 2]),
      device
    )

    # to_batched with leftover: :repeat
    rep_ref = make_f32({5, 3})
    rep_got = put_on(rep_ref, device) |> Nx.to_batched(2, leftover: :repeat) |> Enum.to_list()
    rep_exp = rep_ref |> Nx.to_batched(2, leftover: :repeat) |> Enum.to_list()
    assert length(rep_got) == 3

    Enum.zip(rep_got, rep_exp)
    |> Enum.each(fn {g, r} -> assert_matches(g, r, device) end)
  end

  test "CPU Backend reuses dynamic eager kernels with zero recompilations across unseen shapes" do
    run_dynamic_eager_reuse_suite(:cpu)
  end

  test "CPU Backend handles empty tensors, mixed dtypes, and fallback ops accurately" do
    run_edge_cases_and_fallbacks(:cpu)
  end

  @tag :gpu
  test "GPU Backend reuses dynamic eager kernels with zero recompilations across unseen shapes" do
    run_dynamic_eager_reuse_suite(:gpu)
  end

  @tag :gpu
  test "GPU Backend handles empty tensors, mixed dtypes, buffer independence, and extra dtypes" do
    run_edge_cases_and_fallbacks(:gpu)

    # Verify GPU copy_1d allocates independent DeviceBuffers across view ops
    for {shape, op} <- [
          {{2, 6}, &Nx.reshape(&1, {3, 4})},
          {{1, 2, 6, 1}, &Nx.squeeze/1},
          {{2, 6}, &Nx.broadcast(&1, {1, 2, 6})},
          {{1, 2, 6}, &Nx.transpose(&1, axes: [1, 0, 2])}
        ] do
      src_ref = make_f32(shape)
      src = put_on(src_ref, :gpu)
      derived = op.(src)
      assert :ok == Nx.backend_deallocate(src)
      assert_matches(derived, op.(src_ref), :gpu)
    end

    # Verify f16, bf16, c64, and f8_e4m3fn eager dynamic paths on GPU
    for type <- [:f16, :bf16] do
      a_ref = Nx.iota({3, 5}, type: type, backend: Nx.BinaryBackend) |> Nx.divide(8.0)
      b_ref = Nx.iota({5}, type: type, backend: Nx.BinaryBackend) |> Nx.divide(8.0)
      a = put_on(a_ref, :gpu)
      b = put_on(b_ref, :gpu)
      assert_matches(Nx.add(a, b), Nx.add(a_ref, b_ref), :gpu, atol: 1.0e-2, rtol: 1.0e-2)

      assert_matches(Nx.sum(a, axes: [1]), Nx.sum(a_ref, axes: [1]), :gpu,
        atol: 1.0e-2,
        rtol: 1.0e-2
      )
    end

    c_ref =
      Nx.complex(
        make_f32({2, 4}, 1.0),
        make_f32({2, 4}, -1.0)
      )

    c_gpu = put_on(c_ref, :gpu)
    assert_matches(Nx.reshape(c_gpu, {8}), Nx.reshape(c_ref, {8}), :gpu)
    assert_matches(Nx.fft(c_gpu), Nx.fft(c_ref), :gpu, atol: 1.0e-3)

    fp8_ref =
      Nx.tensor([[1.0, -2.0, 0.5], [0.25, 4.0, -1.5]],
        type: :f8_e4m3fn,
        backend: Nx.BinaryBackend
      )

    fp8_gpu = put_on(fp8_ref, :gpu)
    assert_matches(Nx.reshape(fp8_gpu, {3, 2}), Nx.reshape(fp8_ref, {3, 2}), :gpu, atol: 0.1)
    assert_matches(Nx.transpose(fp8_gpu), Nx.transpose(fp8_ref), :gpu, atol: 0.1)
  end

  test "production Nx.defn CPU codegen and execution are completely isolated from eager Backend" do
    mlp = fn x, w1, b1, w2 ->
      h = Nx.dot(x, w1) |> Nx.add(b1)
      h = Nx.multiply(h, Nx.sigmoid(h))
      Nx.dot(h, w2)
    end

    tmpls = [
      Nx.template({8, 16}, :f32),
      Nx.template({16, 32}, :f32),
      Nx.template({32}, :f32),
      Nx.template({32, 16}, :f32)
    ]

    prev = Nx.default_backend()

    {src_bin, src_dfm} =
      try do
        Nx.default_backend(Nx.BinaryBackend)
        s1 = DarkFlameMaster.to_mojo(mlp, tmpls, device: :cpu)
        Nx.default_backend({Backend, device: :cpu})
        _ = Nx.add(Nx.iota({3, 5}, type: :f32), Nx.iota({5}, type: :f32))
        s2 = DarkFlameMaster.to_mojo(mlp, tmpls, device: :cpu)
        {s1, s2}
      after
        Nx.default_backend(prev)
      end

    assert src_bin == src_dfm

    # Verify fused static execution produces exact numerical output
    args = [
      make_f32({8, 16}, 0.1, 0.01),
      make_f32({16, 32}, -0.2, 0.01),
      make_f32({32}, 0.05, 0.01),
      make_f32({32, 16}, 0.3, 0.01)
    ]

    ref = apply(mlp, args)
    got = Nx.Defn.jit_apply(mlp, args, compiler: DarkFlameMaster, device: :cpu)
    assert_all_close(got, ref, atol: 1.0e-3, rtol: 1.0e-3)
  end

  @tag :gpu
  test "production Nx.defn GPU and quantized codegen are byte-identical under eager GPU Backend" do
    mlp = fn x, w1, b1, w2 ->
      h = Nx.dot(x, w1) |> Nx.add(b1)
      h = Nx.multiply(h, Nx.sigmoid(h))
      Nx.dot(h, w2)
    end

    mlp_tmpls = [
      Nx.template({16, 64}, :f16),
      Nx.template({64, 128}, :f16),
      Nx.template({128}, :f16),
      Nx.template({128, 64}, :f16)
    ]

    w_raw = Nx.iota({64, 128}, type: :f16, backend: Nx.BinaryBackend) |> Nx.divide(1000.0)
    qw = Quantization.quantize(w_raw, bits: 4, group_size: 64)
    qmm = fn x, q -> Quantization.matmul(x, q) end

    prev = Nx.default_backend()

    {mlp_bin, mlp_dfm, qmm_bin, qmm_dfm} =
      try do
        Nx.default_backend(Nx.BinaryBackend)
        m1 = DarkFlameMaster.to_mojo(mlp, mlp_tmpls, device: :gpu)
        q1 = DarkFlameMaster.to_mojo(qmm, [Nx.template({4, 128}, :f16), qw], device: :gpu)

        Nx.default_backend({Backend, device: :gpu})
        _ = Nx.dot(Nx.iota({3, 5}, type: :f32), Nx.iota({5, 4}, type: :f32))
        m2 = DarkFlameMaster.to_mojo(mlp, mlp_tmpls, device: :gpu)
        q2 = DarkFlameMaster.to_mojo(qmm, [Nx.template({4, 128}, :f16), qw], device: :gpu)
        {m1, m2, q1, q2}
      after
        Nx.default_backend(prev)
      end

    assert mlp_bin == mlp_dfm
    assert qmm_bin == qmm_dfm

    # Verify GPU defn execution under default GPU backend stays fused and accurate
    x_ref = Nx.iota({16, 64}, type: :f16, backend: Nx.BinaryBackend) |> Nx.divide(1000.0)
    w1_ref = Nx.iota({64, 128}, type: :f16, backend: Nx.BinaryBackend) |> Nx.divide(8000.0)
    b1_ref = Nx.iota({128}, type: :f16, backend: Nx.BinaryBackend) |> Nx.divide(1000.0)
    w2_ref = Nx.iota({128, 64}, type: :f16, backend: Nx.BinaryBackend) |> Nx.divide(8000.0)

    ref = mlp.(x_ref, w1_ref, b1_ref, w2_ref)

    got =
      Nx.Defn.jit_apply(
        mlp,
        Enum.map([x_ref, w1_ref, b1_ref, w2_ref], &put_on(&1, :gpu)),
        compiler: DarkFlameMaster,
        device: :gpu
      )

    assert_matches(got, ref, :gpu, atol: 2.0e-2, rtol: 2.0e-2)
  end
end
