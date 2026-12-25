defmodule DarkFlameMaster.LinAlgNativeKernelsTest do
  use DarkFlameMaster.Case, async: false

  alias DarkFlameMaster.{Backend, Codegen, Dynamic, Graph}

  describe "native single-kernel codegen for eigh and svd" do
    test "eigh and svd lower to a single native GPU kernel instead of multi-shader defn loops" do
      eigh_expr = Nx.Defn.debug_expr_apply(&Nx.LinAlg.eigh/1, [Nx.template({4, 4}, :f32)])
      eigh_graph = Graph.from_expr(eigh_expr, device: :gpu)
      assert [{:eigh, _}] = eigh_graph.stages
      eigh_mojo = Codegen.GPU.generate(eigh_graph)
      assert length(Regex.scan(~r/^def _gpu_stage_/m, eigh_mojo)) == 1

      svd_expr = Nx.Defn.debug_expr_apply(&Nx.LinAlg.svd/1, [Nx.template({5, 3}, :f32)])
      svd_graph = Graph.from_expr(svd_expr, device: :gpu)
      assert [{:svd, _}] = svd_graph.stages
      svd_mojo = Codegen.GPU.generate(svd_graph)
      assert length(Regex.scan(~r/^def _gpu_stage_/m, svd_mojo)) == 1
    end
  end

  describe "native eigh on CPU and GPU" do
    test "real symmetric single, negative/repeated eigenvalues, 1x1, and batched matrices" do
      cases = [
        Nx.tensor([[7.0]], type: :f32),
        Nx.tensor([[2.0, 5.0], [5.0, 6.0]], type: :f32),
        Nx.tensor(
          [
            [3.0, 1.0, 0.0, -1.0],
            [1.0, 2.0, 1.0, 0.5],
            [0.0, 1.0, 3.0, -0.5],
            [-1.0, 0.5, -0.5, 4.0]
          ],
          type: :f32
        ),
        Nx.tensor(
          [
            [[2.0, 5.0], [5.0, 6.0]],
            [[1.0, 0.0], [0.0, 4.0]],
            [[-3.0, 2.0], [2.0, -3.0]]
          ],
          type: :f32
        )
      ]

      for a <- cases do
        {ref_w, _} = Nx.Defn.jit_apply(&Nx.LinAlg.eigh/1, [a], compiler: Nx.Defn.Evaluator)
        n = elem(a.shape, tuple_size(a.shape) - 1)
        batch_rank = tuple_size(a.shape) - 2
        batch_axes = Enum.to_list(0..(batch_rank - 1)//1)
        eye = Nx.broadcast(Nx.eye(n, type: :f32), a.shape)

        for target <- default_targets() do
          {w, v} = Nx.Defn.jit(&Nx.LinAlg.eigh/1, compiler: DarkFlameMaster, device: target).(a)
          assert_all_close(w, ref_w, atol: 1.0e-4, rtol: 1.0e-4)

          vt = Nx.transpose(v, axes: batch_axes ++ [batch_rank + 1, batch_rank])
          vw = Nx.multiply(v, Nx.new_axis(w, -2))
          recon = Nx.dot(vw, [batch_rank + 1], batch_axes, vt, [batch_rank], batch_axes)
          ortho = Nx.dot(vt, [batch_rank + 1], batch_axes, v, [batch_rank], batch_axes)

          assert_all_close(recon, a, atol: 1.0e-4, rtol: 1.0e-4)
          assert_all_close(ortho, eye, atol: 1.0e-4, rtol: 1.0e-4)
        end
      end
    end

    test "complex Hermitian eigh (c64 CPU/GPU and c128 CPU) satisfies A = V diag(W) V^H and V^H V = I" do
      h64 =
        Nx.tensor(
          [
            [Complex.new(4.0, 0.0), Complex.new(1.0, -2.0), Complex.new(0.5, 1.0)],
            [Complex.new(1.0, 2.0), Complex.new(3.0, 0.0), Complex.new(-1.0, 0.5)],
            [Complex.new(0.5, -1.0), Complex.new(-1.0, -0.5), Complex.new(2.0, 0.0)]
          ],
          type: :c64
        )

      {ref_w, _} = Nx.Defn.jit_apply(&Nx.LinAlg.eigh/1, [h64], compiler: Nx.Defn.Evaluator)
      eye64 = Nx.eye(3, type: :c64)

      for target <- default_targets() do
        {w, v} = Nx.Defn.jit(&Nx.LinAlg.eigh/1, compiler: DarkFlameMaster, device: target).(h64)
        assert_all_close(w, ref_w, atol: 1.0e-4, rtol: 1.0e-4)

        vh = Nx.LinAlg.adjoint(v)
        recon = Nx.dot(Nx.multiply(v, Nx.new_axis(w, -2)), vh)
        ortho = Nx.dot(vh, v)

        assert_all_close(recon, h64, atol: 1.0e-4, rtol: 1.0e-4)
        assert_all_close(ortho, eye64, atol: 1.0e-4, rtol: 1.0e-4)
      end

      h128 = Nx.as_type(h64, :c128)

      {w128, v128} =
        Nx.Defn.jit(&Nx.LinAlg.eigh/1, compiler: DarkFlameMaster, device: :cpu).(h128)

      vh128 = Nx.LinAlg.adjoint(v128)

      assert_all_close(Nx.dot(Nx.multiply(v128, Nx.new_axis(w128, -2)), vh128), h128,
        atol: 1.0e-11,
        rtol: 1.0e-11
      )

      assert_all_close(Nx.dot(vh128, v128), Nx.eye(3, type: :c128), atol: 1.0e-11, rtol: 1.0e-11)
    end
  end

  describe "native svd, matrix_rank, pinv, and least_squares on CPU and GPU" do
    test "square, tall, wide, rank-deficient, all-zero, 1x1, and batched SVD with full_matrices? true and false" do
      matrices = [
        Nx.tensor([[-3.5]], type: :f32),
        Nx.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]], type: :f32),
        Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]], type: :f32),
        Nx.tensor(
          [
            [1.0, 2.0, -1.0],
            [3.0, -1.0, 2.0],
            [0.5, 1.5, 2.5],
            [-2.0, 0.0, 1.0],
            [1.0, -2.0, 0.5]
          ],
          type: :f32
        ),
        Nx.tensor(
          [
            [1.0, 2.0, -1.0, 0.5, 3.0],
            [-2.0, 0.5, 1.5, -1.0, 2.0],
            [0.0, 3.0, -0.5, 2.0, -1.5]
          ],
          type: :f32
        ),
        # Rank-deficient (rank 1)
        Nx.tensor([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [-1.0, -2.0, -3.0]], type: :f32),
        # All-zero rectangular
        Nx.broadcast(Nx.tensor(0.0, type: :f32), {4, 2}),
        # Batched tall
        Nx.tensor(
          [
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            [[-1.0, 0.5], [2.0, -1.5], [0.5, 3.0]]
          ],
          type: :f32
        ),
        # Batched wide
        Nx.tensor(
          [
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            [[-1.0, 0.5, 2.0], [1.5, -2.0, 0.5]]
          ],
          type: :f32
        )
      ]

      for a <- matrices do
        {ref_full, ref_thin} =
          Nx.Defn.jit_apply(
            fn x ->
              {Nx.LinAlg.svd(x, full_matrices?: true), Nx.LinAlg.svd(x, full_matrices?: false)}
            end,
            [a],
            compiler: Nx.Defn.Evaluator
          )

        rank = tuple_size(a.shape)
        m = elem(a.shape, rank - 2)
        n = elem(a.shape, rank - 1)
        k = min(m, n)
        batch_rank = rank - 2
        batch_axes = Enum.to_list(0..(batch_rank - 1)//1)
        batch_shape = a.shape |> Tuple.to_list() |> Enum.take(batch_rank)

        for target <- default_targets() do
          {res_full, res_thin} =
            Nx.Defn.jit(
              fn x ->
                {Nx.LinAlg.svd(x, full_matrices?: true), Nx.LinAlg.svd(x, full_matrices?: false)}
              end,
              compiler: DarkFlameMaster,
              device: target
            ).(a)

          for {full?, {u, s, vt}, {_ru, ref_s, _rvt}} <- [
                {true, res_full, ref_full},
                {false, res_thin, ref_thin}
              ] do
            u_cols = if full?, do: m, else: k
            vt_rows = if full?, do: n, else: k

            assert u.shape == List.to_tuple(batch_shape ++ [m, u_cols])
            assert s.shape == List.to_tuple(batch_shape ++ [k])
            assert vt.shape == List.to_tuple(batch_shape ++ [vt_rows, n])
            assert_all_close(s, ref_s, atol: 1.0e-3, rtol: 1.0e-3)

            # Reconstruct A = U[:, :k] * S * Vt[:k, :]
            u_thin = Nx.slice_along_axis(u, 0, k, axis: -1)
            vt_thin = Nx.slice_along_axis(vt, 0, k, axis: -2)
            us = Nx.multiply(u_thin, Nx.new_axis(s, -2))
            recon = Nx.dot(us, [batch_rank + 1], batch_axes, vt_thin, [batch_rank], batch_axes)
            assert_all_close(recon, a, atol: 1.0e-3, rtol: 1.0e-3)

            # Orthonormality: U^T U = I_{u_cols}, Vt Vt^T = I_{vt_rows}
            ut = Nx.transpose(u, axes: batch_axes ++ [batch_rank + 1, batch_rank])
            utu = Nx.dot(ut, [batch_rank + 1], batch_axes, u, [batch_rank], batch_axes)

            eye_u =
              Nx.broadcast(
                Nx.eye(u_cols, type: :f32),
                List.to_tuple(batch_shape ++ [u_cols, u_cols])
              )

            assert_all_close(utu, eye_u, atol: 1.0e-3, rtol: 1.0e-3)

            v = Nx.transpose(vt, axes: batch_axes ++ [batch_rank + 1, batch_rank])
            vtv = Nx.dot(vt, [batch_rank + 1], batch_axes, v, [batch_rank], batch_axes)

            eye_v =
              Nx.broadcast(
                Nx.eye(vt_rows, type: :f32),
                List.to_tuple(batch_shape ++ [vt_rows, vt_rows])
              )

            assert_all_close(vtv, eye_v, atol: 1.0e-3, rtol: 1.0e-3)
          end
        end
      end
    end

    test "rectangular matrix_rank, pinv, least_squares, eager backend, f64 CPU, and dynamic batches" do
      tall = Nx.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.5], [-1.0, 2.5]], type: :f32)
      rhs = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32)

      assert_dfm_matches_evaluator(
        fn a, b ->
          {Nx.LinAlg.matrix_rank(a), Nx.LinAlg.pinv(a), Nx.LinAlg.least_squares(a, b)}
        end,
        [tall, rhs],
        targets: [:cpu, :gpu],
        atol: 1.0e-3,
        rtol: 1.0e-3
      )

      # Eager Backend on CPU and GPU
      sym = Nx.tensor([[4.0, 1.0], [1.0, 3.0]], type: :f32, backend: Nx.BinaryBackend)

      for dev <- default_targets() do
        bsym = Nx.backend_copy(sym, {Backend, device: dev})
        {w, v} = Nx.LinAlg.eigh(bsym)
        assert %Backend{device: ^dev} = w.data
        assert %Backend{device: ^dev} = v.data
        assert_all_close(Nx.dot(Nx.multiply(v, w), Nx.transpose(v)), sym, atol: 1.0e-4)

        btall = Nx.backend_copy(tall, {Backend, device: dev})
        {u, s, vt} = Nx.LinAlg.svd(btall, full_matrices?: false)
        assert %Backend{device: ^dev} = u.data
        assert %Backend{device: ^dev} = s.data
        assert %Backend{device: ^dev} = vt.data
        assert_all_close(Nx.dot(Nx.multiply(u, s), vt), tall, atol: 1.0e-4)
      end

      # Double-precision f64 on CPU
      tall64 = Nx.as_type(tall, :f64)

      {u64, s64, vt64} =
        Nx.Defn.jit(fn x -> Nx.LinAlg.svd(x, full_matrices?: false) end,
          compiler: DarkFlameMaster,
          device: :cpu
        ).(tall64)

      assert_all_close(Nx.dot(Nx.multiply(u64, s64), vt64), tall64, atol: 1.0e-11, rtol: 1.0e-11)

      # Dynamic batch compilation for eigh and svd on CPU and GPU
      for target <- default_targets() do
        dyn_eigh =
          Dynamic.compile(&Nx.LinAlg.eigh/1, [DarkFlameMaster.dyn({:b, 3, 3}, :f32)],
            device: target
          )

        dyn_svd =
          Dynamic.compile(
            fn x -> Nx.LinAlg.svd(x, full_matrices?: false) end,
            [DarkFlameMaster.dyn({:b, 4, 2}, :f32)],
            device: target
          )

        for b <- [1, 3] do
          sym_b =
            Nx.stack(
              for i <- 1..b do
                Nx.tensor([[4.0 + i, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.5]], type: :f32)
              end
            )

          {wb, vb} = dyn_eigh.(sym_b)
          vtb = Nx.transpose(vb, axes: [0, 2, 1])
          recon_b = Nx.dot(Nx.multiply(vb, Nx.new_axis(wb, -2)), [2], [0], vtb, [1], [0])
          assert_all_close(recon_b, sym_b, atol: 1.0e-4, rtol: 1.0e-4)

          rect_b = Nx.stack(List.duplicate(tall, b))
          {ub, sb, vtb2} = dyn_svd.(rect_b)
          recon_s = Nx.dot(Nx.multiply(ub, Nx.new_axis(sb, -2)), [2], [0], vtb2, [1], [0])
          assert_all_close(recon_s, rect_b, atol: 1.0e-4, rtol: 1.0e-4)
        end
      end
    end
  end

  describe "linalg nil eps, QR small-tail, and rank-deficient SVD/pinv" do
    test "eigh accepts nil eps in eager backend and defn, QR preserves 1e-5 tail, and pinv zeroes rank-deficient f32 singular values" do
      sym = Nx.tensor([[2.0, 5.0], [5.0, 6.0]], type: :f32)
      qr_tail = Nx.tensor([[1.0], [1.0e-5]], type: :f32)

      eigh_nil_eps = fn x ->
        out = {Nx.template({2}, :f32), Nx.template({2, 2}, :f32)}

        Nx.block(%Nx.Block.LinAlg.Eigh{max_iter: 1000, eps: nil}, [x], out, fn _, t ->
          Nx.LinAlg.eigh(t)
        end)
      end

      # Rank-2 3x4, 3x3, and 4x3 matrices with true singular values [4, 1, 0]
      :rand.seed(:exsss, 10)

      pinv_cases =
        for {m, n} <- [{3, 4}, {3, 3}, {4, 3}] do
          {u, _} =
            Nx.LinAlg.qr(
              Nx.tensor(for(_ <- 1..m, do: for(_ <- 1..m, do: :rand.uniform())), type: :f32)
            )

          {vt, _} =
            Nx.LinAlg.qr(
              Nx.tensor(for(_ <- 1..n, do: for(_ <- 1..n, do: :rand.uniform())), type: :f32)
            )

          zeros = Nx.broadcast(Nx.tensor(0.0, type: :f32), {m, n})
          s = Nx.put_diagonal(zeros, Nx.tensor([1.0, 4.0, 0.0], type: :f32))
          s_inv = Nx.put_diagonal(Nx.transpose(zeros), Nx.tensor([1.0, 0.25, 0.0], type: :f32))
          a = u |> Nx.dot(s) |> Nx.dot(vt)
          expected = Nx.transpose(vt) |> Nx.dot(s_inv) |> Nx.dot(Nx.transpose(u))
          {a, expected}
        end

      for target <- default_targets() do
        {w_jit, v_jit} =
          Nx.Defn.jit_apply(eigh_nil_eps, [sym], compiler: DarkFlameMaster, device: target)

        assert_all_close(Nx.dot(Nx.multiply(v_jit, w_jit), Nx.transpose(v_jit)), sym,
          atol: 1.0e-4
        )

        sym_dev = Nx.backend_copy(sym, {Backend, device: target})
        {w_eager, v_eager} = eigh_nil_eps.(sym_dev)
        assert_all_close(w_eager, w_jit, atol: 1.0e-4)

        assert_all_close(Nx.dot(Nx.multiply(v_eager, w_eager), Nx.transpose(v_eager)), sym,
          atol: 1.0e-4
        )

        {q, r} =
          Nx.Defn.jit_apply(&Nx.LinAlg.qr/1, [qr_tail], compiler: DarkFlameMaster, device: target)

        assert_all_close(Nx.dot(q, r), qr_tail, atol: 1.0e-10)

        for {a, expected} <- pinv_cases do
          got_pinv =
            Nx.Defn.jit_apply(&Nx.LinAlg.pinv/1, [a], compiler: DarkFlameMaster, device: target)

          assert_all_close(got_pinv, expected, atol: 1.0e-2)
        end
      end
    end
  end
end
