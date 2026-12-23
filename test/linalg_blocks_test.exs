defmodule DarkFlameMaster.LinAlgBlocksTest do
  use DarkFlameMaster.Case, async: false

  alias DarkFlameMaster.{Backend, Codegen, Dynamic, Graph, NIF, Toolchain}

  defmodule QrHookOps do
    import Nx.Defn

    defn qr_hooked(x) do
      {q, r} = Nx.LinAlg.qr(x)
      q = Nx.io_call(q, :qr_tap)
      {q, r}
    end
  end

  defp make_spd(seed, n, type) do
    key = Nx.Random.key(seed)
    {m, _} = Nx.Random.normal(key, shape: {n, n}, type: :f64)
    # A = (M^T M) / n + 2 * I for well-conditioned SPD across sizes up to N=64
    mtm = Nx.divide(Nx.dot(m, [0], m, [0]), n * 1.0)
    spd = Nx.add(mtm, Nx.multiply(Nx.eye(n, type: :f64), 2.0))
    Nx.as_type(spd, type)
  end

  defp make_batched_spd(seed, batch, n, type) do
    Nx.stack(for b <- 0..(batch - 1), do: make_spd(seed + b * 17, n, type))
  end

  defp make_invertible(seed, n, type) do
    key = Nx.Random.key(seed)
    {m, _} = Nx.Random.normal(key, shape: {n, n}, type: :f64)
    mat = Nx.add(Nx.divide(m, :math.sqrt(n)), Nx.multiply(Nx.eye(n, type: :f64), 1.5))
    Nx.as_type(mat, type)
  end

  defp batched_matmul(a, b) do
    rank = tuple_size(a.shape)
    batch_axes = Enum.to_list(0..(rank - 3)//1)
    Nx.dot(a, [rank - 1], batch_axes, b, [rank - 2], batch_axes)
  end

  defp batched_transpose(a) do
    rank = tuple_size(a.shape)
    batch_axes = Enum.to_list(0..(rank - 3)//1)
    Nx.transpose(a, axes: batch_axes ++ [rank - 1, rank - 2])
  end

  describe "single-kernel lowering and kernel count reduction" do
    test "cholesky, lu, solve, determinant, and qr lower to a single native stage and GPU kernel" do
      cases = [
        {:cholesky, &Nx.LinAlg.cholesky/1, [Nx.template({16, 16}, :f32)]},
        {:lu, &Nx.LinAlg.lu/1, [Nx.template({16, 16}, :f32)]},
        {:solve, &Nx.LinAlg.solve/2, [Nx.template({16, 16}, :f32), Nx.template({16, 3}, :f32)]},
        {:determinant, &Nx.LinAlg.determinant/1, [Nx.template({16, 16}, :f32)]},
        {:qr, &Nx.LinAlg.qr/1, [Nx.template({32, 8}, :f32)]}
      ]

      for {expected_stage, fun, tmpls} <- cases do
        expr = Nx.Defn.debug_expr_apply(fun, tmpls)

        for dev <- [:cpu, :gpu] do
          g = Graph.from_expr(expr, device: dev)
          assert [{^expected_stage, _}] = g.stages
        end

        gpu_g = Graph.from_expr(expr, device: :gpu)
        mojo = Codegen.GPU.generate(gpu_g)
        assert length(Regex.scan(~r/^def _gpu_stage_/m, mojo)) == 1
      end
    end

    test "ridge-style solve and multi-QR power iteration graphs stay compact" do
      ridge_fn = fn x, y ->
        xtx = Nx.dot(x, [0], x, [0])
        a = Nx.add(xtx, Nx.eye(16, type: :f32))
        xty = Nx.dot(x, [0], y, [0])
        Nx.LinAlg.solve(a, xty)
      end

      ridge_expr =
        Nx.Defn.debug_expr_apply(ridge_fn, [
          Nx.template({256, 16}, :f32),
          Nx.template({256}, :f32)
        ])

      ridge_g = Graph.from_expr(ridge_expr, device: :gpu)

      ridge_exec =
        ridge_g |> Graph.all_stages() |> Enum.reject(&match?({:view_alias, _}, &1))

      assert length(ridge_exec) <= 8
      assert Enum.any?(ridge_exec, &match?({:solve, _}, &1))
      refute Enum.any?(ridge_exec, &match?({:while, _}, &1))

      tsvd_qr_fn = fn x ->
        {q0, _} = Nx.LinAlg.qr(x)
        q1 = Nx.dot(x, [1], Nx.dot(x, [0], q0, [0]), [0])
        {q1, _} = Nx.LinAlg.qr(q1)
        q2 = Nx.dot(x, [1], Nx.dot(x, [0], q1, [0]), [0])
        {q2, _} = Nx.LinAlg.qr(q2)
        q3 = Nx.dot(x, [1], Nx.dot(x, [0], q2, [0]), [0])
        {q3, _} = Nx.LinAlg.qr(q3)
        q4 = Nx.dot(x, [1], Nx.dot(x, [0], q3, [0]), [0])
        Nx.LinAlg.qr(q4)
      end

      tsvd_expr = Nx.Defn.debug_expr_apply(tsvd_qr_fn, [Nx.template({256, 16}, :f32)])
      tsvd_g = Graph.from_expr(tsvd_expr, device: :gpu)

      tsvd_exec =
        tsvd_g |> Graph.all_stages() |> Enum.reject(&match?({:view_alias, _}, &1))

      assert length(tsvd_exec) < 15
      assert Enum.count(tsvd_exec, &match?({:qr, _}, &1)) == 5
      refute Enum.any?(tsvd_exec, &match?({:while, _}, &1))
    end

    test "standalone pure-libc CPU compilation succeeds with zero Modular runtime symbols" do
      cases = [
        {"cholesky_2d", &Nx.LinAlg.cholesky/1, [Nx.template({16, 16}, :f32)]},
        {"cholesky_batched", &Nx.LinAlg.cholesky/1, [Nx.template({4, 16, 16}, :f32)]},
        {"lu_2d", &Nx.LinAlg.lu/1, [Nx.template({16, 16}, :f32)]},
        {"lu_batched", &Nx.LinAlg.lu/1, [Nx.template({4, 16, 16}, :f32)]},
        {"solve_2d", &Nx.LinAlg.solve/2, [Nx.template({16, 16}, :f32), Nx.template({16}, :f32)]},
        {"solve_batched", &Nx.LinAlg.solve/2,
         [Nx.template({4, 16, 16}, :f32), Nx.template({4, 16, 3}, :f32)]},
        {"det_2d", &Nx.LinAlg.determinant/1, [Nx.template({16, 16}, :f32)]},
        {"det_batched", &Nx.LinAlg.determinant/1, [Nx.template({4, 16, 16}, :f32)]},
        {"qr_2d", &Nx.LinAlg.qr/1, [Nx.template({32, 8}, :f32)]},
        {"qr_batched", &Nx.LinAlg.qr/1, [Nx.template({4, 32, 8}, :f32)]},
        {"svd_full_2d", fn a -> Nx.LinAlg.svd(a, full_matrices?: true) end,
         [Nx.template({32, 8}, :f32)]},
        {"svd_full_batched", fn a -> Nx.LinAlg.svd(a, full_matrices?: true) end,
         [Nx.template({4, 32, 8}, :f32)]}
      ]

      for {label, fun, tmpls} <- cases do
        expr = Nx.Defn.debug_expr_apply(fun, tmpls)
        g = Graph.from_expr(expr, device: :cpu)
        src = Codegen.generate(g, device: :cpu)
        {:ok, meta} = Toolchain.compile_shared_lib(src, device: :cpu)
        assert meta.standalone == true, "expected standalone CPU build for #{label}"

        assert NIF.standalone_shared_lib(meta.path) == true,
               "expected pure-libc binary for #{label}"
      end
    end
  end

  describe "native cholesky" do
    test "2D and batched SPD matrices across N=1..64 match L @ L^T == A and Evaluator" do
      for n <- [1, 2, 4, 16, 32, 64] do
        a = make_spd(100 + n, n, :f32)

        for target <- default_targets() do
          l =
            Nx.Defn.jit_apply(&Nx.LinAlg.cholesky/1, [a],
              compiler: DarkFlameMaster,
              device: target
            )

          assert l.shape == {n, n}
          assert l.type == {:f, 32}

          recon = Nx.dot(l, Nx.transpose(l))
          assert_all_close(recon, a, atol: 1.0e-4, rtol: 1.0e-4)

          upper = Nx.triu(l, k: 1)
          assert_all_close(upper, Nx.broadcast(0.0, {n, n}), atol: 0.0, rtol: 0.0)
        end

        if n <= 16 do
          assert_dfm_matches_evaluator(&Nx.LinAlg.cholesky/1, [a], atol: 1.0e-4, rtol: 1.0e-4)
        end
      end

      # Batched 3D f32 on CPU/GPU and f64 on CPU
      batched32 = make_batched_spd(200, 4, 8, :f32)
      assert_dfm_matches_evaluator(&Nx.LinAlg.cholesky/1, [batched32], atol: 1.0e-4, rtol: 1.0e-4)

      batched64 = make_batched_spd(250, 3, 16, :f64)

      l64 =
        Nx.Defn.jit_apply(&Nx.LinAlg.cholesky/1, [batched64],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert l64.type == {:f, 64}

      assert_all_close(batched_matmul(l64, batched_transpose(l64)), batched64,
        atol: 1.0e-12,
        rtol: 1.0e-12
      )
    end

    test "non-SPD, singular PSD, zero diagonal, integer input, eager backend, and dynamic batch" do
      neg = Nx.tensor([[-1.0, 0.0], [0.0, 1.0]], type: :f32)
      psd_rank1 = Nx.tensor([[1.0, 1.0], [1.0, 1.0]], type: :f32)
      zero_diag = Nx.tensor([[0.0, 0.0], [0.0, 1.0]], type: :f32)
      int_spd = Nx.tensor([[4, 2], [2, 5]], type: :s32)

      for m <- [neg, psd_rank1, zero_diag, int_spd] do
        assert_dfm_matches_evaluator(&Nx.LinAlg.cholesky/1, [m],
          atol: 1.0e-5,
          rtol: 1.0e-5,
          equal_nan: true
        )
      end

      spd = make_spd(311, 4, :f32)

      for dev <- default_targets() do
        b_spd = Nx.backend_copy(spd, {Backend, device: dev})
        l = Nx.LinAlg.cholesky(b_spd)
        assert %Backend{device: ^dev} = l.data
        assert_all_close(Nx.dot(l, Nx.transpose(l)), spd, atol: 1.0e-4, rtol: 1.0e-4)

        dyn =
          Dynamic.compile(&Nx.LinAlg.cholesky/1, [DarkFlameMaster.dyn({:b, 4, 4}, :f32)],
            device: dev
          )

        for b <- [1, 3] do
          batch_a = make_batched_spd(320 + b, b, 4, :f32)
          batch_l = dyn.(batch_a)

          assert_all_close(batched_matmul(batch_l, batched_transpose(batch_l)), batch_a,
            atol: 1.0e-4,
            rtol: 1.0e-4
          )
        end
      end
    end

    @tag :gpu
    test "f16 and bf16 cholesky, solve, and qr on GPU" do
      for {dt, tol} <- [{:f16, 2.0e-2}, {:bf16, 5.0e-2}] do
        expected_type = Nx.Type.normalize!(dt)
        a = make_spd(340, 8, dt)
        l = Nx.Defn.jit_apply(&Nx.LinAlg.cholesky/1, [a], compiler: DarkFlameMaster, device: :gpu)
        assert l.type == expected_type
        l32 = Nx.as_type(l, :f32)

        assert_all_close(Nx.dot(l32, Nx.transpose(l32)), Nx.as_type(a, :f32),
          atol: tol,
          rtol: tol
        )

        {b_rhs, _} = Nx.Random.normal(Nx.Random.key(341), shape: {8}, type: :f32)
        b_dt = Nx.as_type(b_rhs, dt)

        x =
          Nx.Defn.jit_apply(&Nx.LinAlg.solve/2, [a, b_dt],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert x.type == expected_type

        assert_all_close(Nx.dot(Nx.as_type(a, :f32), Nx.as_type(x, :f32)), Nx.as_type(b_dt, :f32),
          atol: tol,
          rtol: tol
        )

        {q, r} = Nx.Defn.jit_apply(&Nx.LinAlg.qr/1, [a], compiler: DarkFlameMaster, device: :gpu)
        assert q.type == expected_type
        assert r.type == expected_type

        assert_all_close(Nx.dot(Nx.as_type(q, :f32), Nx.as_type(r, :f32)), Nx.as_type(a, :f32),
          atol: tol,
          rtol: tol
        )
      end
    end
  end

  describe "native lu" do
    test "2D and batched LU across N=1..64 satisfies P @ L @ U == A with partial pivoting" do
      for n <- [1, 2, 4, 16, 32, 64] do
        a = make_invertible(400 + n, n, :f32)

        for target <- default_targets() do
          {p, l, u} =
            Nx.Defn.jit_apply(&Nx.LinAlg.lu/1, [a], compiler: DarkFlameMaster, device: target)

          assert p.shape == {n, n}
          assert l.shape == {n, n}
          assert u.shape == {n, n}
          assert p.type == {:f, 32}
          assert l.type == {:f, 32}
          assert u.type == {:f, 32}

          recon = p |> Nx.dot(l) |> Nx.dot(u)
          assert_all_close(recon, a, atol: 5.0e-4, rtol: 5.0e-4)

          # P is orthogonal permutation, L is unit lower triangular, U is upper triangular
          assert_all_close(Nx.dot(Nx.transpose(p), p), Nx.eye(n, type: :f32), atol: 1.0e-6)
          assert_all_close(Nx.triu(l, k: 1), Nx.broadcast(0.0, {n, n}), atol: 0.0)
          assert_all_close(Nx.take_diagonal(l), Nx.broadcast(1.0, {n}), atol: 0.0)
          assert_all_close(Nx.tril(u, k: -1), Nx.broadcast(0.0, {n, n}), atol: 0.0)
        end
      end

      # Zero-diagonal pivoting, singular, and integer input type preservation on P
      piv_cases = [
        Nx.tensor([[0.0, 1.0, 2.0], [1.0, 2.0, 3.0], [4.0, 5.0, 0.0]], type: :f32),
        Nx.tensor([[0.0, 0.0, 3.0], [0.0, 2.0, 0.0], [1.0, 0.0, 0.0]], type: :f32),
        Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], type: :s32),
        Nx.tensor([[1, 0, 1], [-1, 0, -1], [1, 1, 1]], type: :s32)
      ]

      for a <- piv_cases do
        assert_dfm_matches_evaluator(&Nx.LinAlg.lu/1, [a], atol: 1.0e-4, rtol: 1.0e-4)
      end

      # Batched 3D f32 on CPU/GPU and f64 on CPU
      batched =
        Nx.stack([
          Nx.tensor([[0.0, 2.0, 1.0], [3.0, 1.0, 0.0], [1.0, 4.0, 2.0]], type: :f32),
          Nx.tensor([[2.0, -1.0, 0.5], [-1.0, 3.0, 1.0], [0.5, 1.0, 4.0]], type: :f32),
          Nx.tensor([[0.0, 0.0, 1.0], [0.0, 5.0, 2.0], [4.0, 1.0, 3.0]], type: :f32)
        ])

      assert_dfm_matches_evaluator(&Nx.LinAlg.lu/1, [batched], atol: 1.0e-4, rtol: 1.0e-4)

      b64 = Nx.stack(for i <- 0..3, do: make_invertible(450 + i, 16, :f64))

      {p64, l64, u64} =
        Nx.Defn.jit_apply(&Nx.LinAlg.lu/1, [b64], compiler: DarkFlameMaster, device: :cpu)

      recon64 = batched_matmul(batched_matmul(p64, l64), u64)
      assert_all_close(recon64, b64, atol: 1.0e-12, rtol: 1.0e-12)
    end
  end

  describe "native solve" do
    test "1D RHS, 2D multi-RHS, batched, pivoting, and ridge normal equations" do
      for n <- [1, 2, 4, 16, 32, 64] do
        a = make_invertible(500 + n, n, :f32)
        key = Nx.Random.key(600 + n)
        {b_vec, key} = Nx.Random.normal(key, shape: {n}, type: :f32)
        {b_mat, _} = Nx.Random.normal(key, shape: {n, 3}, type: :f32)

        for target <- default_targets() do
          x_vec =
            Nx.Defn.jit_apply(&Nx.LinAlg.solve/2, [a, b_vec],
              compiler: DarkFlameMaster,
              device: target
            )

          assert x_vec.shape == {n}
          assert_all_close(Nx.dot(a, x_vec), b_vec, atol: 1.0e-3, rtol: 1.0e-3)

          x_mat =
            Nx.Defn.jit_apply(&Nx.LinAlg.solve/2, [a, b_mat],
              compiler: DarkFlameMaster,
              device: target
            )

          assert x_mat.shape == {n, 3}
          assert_all_close(Nx.dot(a, x_mat), b_mat, atol: 1.0e-3, rtol: 1.0e-3)
        end
      end

      # Zero-diagonal pivoting + mixed integer/float inputs
      a_piv = Nx.tensor([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [4.0, 5.0, 0.0]], type: :f32)
      b_piv = Nx.tensor([5.0, 7.0, 14.0], type: :f32)
      assert_dfm_matches_evaluator(&Nx.LinAlg.solve/2, [a_piv, b_piv], atol: 1.0e-4, rtol: 1.0e-4)

      a_int = Nx.tensor([[1, 3, 2, 1], [2, 1, 0, 0], [1, 0, 1, 0], [1, 1, 1, 1]], type: :s32)
      b_int = Nx.tensor([-3, 0, 4, -2], type: :s32)
      assert_dfm_matches_evaluator(&Nx.LinAlg.solve/2, [a_int, b_int], atol: 1.0e-4, rtol: 1.0e-4)

      # Batched 3D with 2D vector RHS and 3D matrix RHS
      a_batch = Nx.stack(for i <- 0..3, do: make_invertible(700 + i, 8, :f32))
      key = Nx.Random.key(710)
      {b_batch_vec, key} = Nx.Random.normal(key, shape: {4, 8}, type: :f32)
      {b_batch_mat, _} = Nx.Random.normal(key, shape: {4, 8, 5}, type: :f32)

      assert_dfm_matches_evaluator(&Nx.LinAlg.solve/2, [a_batch, b_batch_vec],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )

      assert_dfm_matches_evaluator(&Nx.LinAlg.solve/2, [a_batch, b_batch_mat],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )

      # f64 CPU solve
      a64 = make_invertible(720, 32, :f64)
      {b64, _} = Nx.Random.normal(Nx.Random.key(721), shape: {32, 4}, type: :f64)

      x64 =
        Nx.Defn.jit_apply(&Nx.LinAlg.solve/2, [a64, b64], compiler: DarkFlameMaster, device: :cpu)

      assert_all_close(Nx.dot(a64, x64), b64, atol: 1.0e-12, rtol: 1.0e-12)

      # Ridge-style normal equations end-to-end
      key = Nx.Random.key(730)
      {x_data, key} = Nx.Random.normal(key, shape: {256, 16}, type: :f32)
      {y_data, _} = Nx.Random.normal(key, shape: {256}, type: :f32)

      ridge_fn = fn x, y ->
        a = Nx.add(Nx.dot(x, [0], x, [0]), Nx.eye(16, type: :f32))
        Nx.LinAlg.solve(a, Nx.dot(x, [0], y, [0]))
      end

      assert_dfm_matches_evaluator(ridge_fn, [x_data, y_data], atol: 1.0e-3, rtol: 1.0e-3)

      # Eager Backend + Dynamic batch
      for dev <- default_targets() do
        ba = Nx.backend_copy(a_piv, {Backend, device: dev})
        bb = Nx.backend_copy(b_piv, {Backend, device: dev})
        x = Nx.LinAlg.solve(ba, bb)
        assert %Backend{device: ^dev} = x.data
        assert_all_close(Nx.dot(a_piv, x), b_piv, atol: 1.0e-4, rtol: 1.0e-4)

        dyn =
          Dynamic.compile(
            &Nx.LinAlg.solve/2,
            [DarkFlameMaster.dyn({:b, 4, 4}, :f32), DarkFlameMaster.dyn({:b, 4, 2}, :f32)],
            device: dev
          )

        for b <- [1, 3] do
          da = Nx.stack(for i <- 0..(b - 1), do: make_invertible(750 + i, 4, :f32))
          {db, _} = Nx.Random.normal(Nx.Random.key(760 + b), shape: {b, 4, 2}, type: :f32)
          dx = dyn.(da, db)
          assert_all_close(batched_matmul(da, dx), db, atol: 1.0e-4, rtol: 1.0e-4)
        end
      end
    end
  end

  describe "native determinant" do
    test "2D, batched, singular, negative, large N=1..64, and multiple dets in one graph" do
      exact_cases = [
        Nx.tensor([[5.5]], type: :f32),
        Nx.tensor([[1, 2], [3, 4]], type: :s32),
        Nx.tensor([[1.0, 2.0, 3.0], [1.0, -2.0, 3.0], [7.0, 8.0, 9.0]], type: :f32),
        Nx.tensor([[1.0, 0.0], [3.0, 0.0]], type: :f32),
        Nx.tensor([[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0], [4.0, 5.0, 6.0]], type: :f32),
        Nx.tensor(
          [
            [0.0, 0.0, 0.0, 0.0, -1.0],
            [0.0, 1.0, 2.0, 3.0, 0.0],
            [0.0, 1.0, -2.0, 3.0, 0.0],
            [0.0, 7.0, 8.0, 9.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0]
          ],
          type: :f32
        ),
        Nx.tensor(
          [
            [
              [2.0, 4.0, 6.0, 7.0],
              [5.0, 1.0, 8.0, 8.0],
              [1.0, 7.0, 3.0, 1.0],
              [3.0, 9.0, 2.0, 4.0]
            ],
            [
              [2.0, 5.0, 1.0, 3.0],
              [4.0, 1.0, 7.0, 9.0],
              [6.0, 8.0, 3.0, 2.0],
              [7.0, 8.0, 1.0, 4.0]
            ]
          ],
          type: :f32
        )
      ]

      for a <- exact_cases do
        assert_dfm_matches_evaluator(&Nx.LinAlg.determinant/1, [a], atol: 1.0e-3, rtol: 1.0e-4)
      end

      # Larger N=16, 32, 64 upper-triangular + row-swap known determinants
      for n <- [16, 32, 64] do
        # Upper triangular with diagonal = 1.02 (and negated first entry) -> exact det = -1.02^(n-1)
        diag_vals = Nx.tensor([-1.0 | List.duplicate(1.02, n - 1)], type: :f32)
        key = Nx.Random.key(800 + n)
        {r, _} = Nx.Random.uniform(key, -0.1, 0.1, shape: {n, n}, type: :f32)
        u_mat = Nx.add(Nx.make_diagonal(diag_vals), Nx.triu(r, k: 1))
        # Reverse rows to exercise full pivoting: floor(n/2) swaps -> sign = (-1)^floor(n/2)
        a_perm = Nx.reverse(u_mat, axes: [0])
        swaps = div(n, 2)
        swap_sign = if rem(swaps, 2) == 0, do: 1.0, else: -1.0
        expected = swap_sign * -1.0 * :math.pow(1.02, n - 1)

        for target <- default_targets() do
          got =
            Nx.Defn.jit_apply(&Nx.LinAlg.determinant/1, [a_perm],
              compiler: DarkFlameMaster,
              device: target
            )

          assert got.shape == {}
          assert_all_close(got, Nx.tensor(expected, type: :f32), atol: 1.0e-3, rtol: 1.0e-4)
        end
      end

      # Multiple determinant stages in one graph + batched small N=2,3 and large N=8
      multi_fn = fn a, b ->
        {Nx.LinAlg.determinant(a), Nx.LinAlg.determinant(b)}
      end

      b2 = Nx.tensor([[[1.0, 2.0], [3.0, 4.0]], [[2.0, 0.0], [0.0, 3.0]]], type: :f32)
      b4 = make_batched_spd(820, 4, 4, :f32)
      assert_dfm_matches_evaluator(multi_fn, [b2, b4], atol: 1.0e-3, rtol: 1.0e-4)

      # Singular N=8 produces exact 0.0
      sing8 = Nx.put_slice(make_invertible(830, 8, :f32), [3, 0], Nx.broadcast(0.0, {1, 8}))

      for target <- default_targets() do
        d =
          Nx.Defn.jit_apply(&Nx.LinAlg.determinant/1, [sing8],
            compiler: DarkFlameMaster,
            device: target
          )

        assert Nx.to_number(d) == 0.0
      end
    end
  end

  describe "native qr" do
    test "reduced and complete QR for square, tall, wide, batched, and extreme scales" do
      shapes = [{1, 1}, {4, 4}, {16, 16}, {32, 32}, {16, 4}, {64, 16}, {4, 16}, {16, 64}]

      for {m, n} <- shapes, mode <- [:reduced, :complete] do
        key = Nx.Random.key(900 + m * 31 + n)
        {a, _} = Nx.Random.normal(key, shape: {m, n}, type: :f32)
        k = min(m, n)
        q_cols = if mode == :complete, do: m, else: k
        r_rows = if mode == :complete, do: m, else: k

        for target <- default_targets() do
          {q, r} =
            Nx.Defn.jit_apply(fn x -> Nx.LinAlg.qr(x, mode: mode) end, [a],
              compiler: DarkFlameMaster,
              device: target
            )

          assert q.shape == {m, q_cols}
          assert r.shape == {r_rows, n}
          assert_all_close(Nx.dot(q, r), a, atol: 5.0e-4, rtol: 5.0e-4)

          assert_all_close(Nx.dot(Nx.transpose(q), q), Nx.eye(q_cols, type: :f32),
            atol: 5.0e-4,
            rtol: 5.0e-4
          )

          assert_all_close(Nx.tril(r, k: -1), Nx.broadcast(0.0, {r_rows, n}), atol: 0.0)
        end
      end

      # Exact sign-convention parity vs Evaluator (including already upper-triangular matrices)
      parity_cases = [
        {Nx.tensor([[-3, 2, 1], [0, 1, 1], [0, 0, -1]], type: :s32), :reduced},
        {Nx.tensor([[3.0, 2.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
           type: :f32
         ), :reduced},
        {Nx.tensor([[3.0, 2.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]],
           type: :f32
         ), :complete},
        {Nx.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], type: :f32), :reduced}
      ]

      for {a, mode} <- parity_cases do
        assert_dfm_matches_evaluator(fn x -> Nx.LinAlg.qr(x, mode: mode) end, [a],
          atol: 1.0e-4,
          rtol: 1.0e-4
        )
      end

      # Batched tall and wide
      key = Nx.Random.key(950)
      {btall, key} = Nx.Random.normal(key, shape: {4, 12, 5}, type: :f32)
      {bwide, _} = Nx.Random.normal(key, shape: {4, 5, 12}, type: :f32)

      for {mat, mode} <- [{btall, :reduced}, {btall, :complete}, {bwide, :reduced}],
          target <- default_targets() do
        {q, r} =
          Nx.Defn.jit_apply(fn x -> Nx.LinAlg.qr(x, mode: mode) end, [mat],
            compiler: DarkFlameMaster,
            device: target
          )

        q_cols = elem(q.shape, 2)
        eye = Nx.broadcast(Nx.eye(q_cols, type: :f32), {4, q_cols, q_cols})
        assert_all_close(batched_matmul(q, r), mat, atol: 5.0e-4, rtol: 5.0e-4)
        assert_all_close(batched_matmul(batched_transpose(q), q), eye, atol: 5.0e-4, rtol: 5.0e-4)
      end

      # Extreme scales (overflow/underflow immunity via column max-abs scaling)
      base = Nx.tensor([[1.0, 2.0], [3.0, 4.0], [-2.0, 5.0]], type: :f32)

      for scale <- [1.0e20, 1.0e-20], target <- default_targets() do
        scaled = Nx.multiply(base, scale)

        {q, r} =
          Nx.Defn.jit_apply(&Nx.LinAlg.qr/1, [scaled],
            compiler: DarkFlameMaster,
            device: target
          )

        assert_all_close(Nx.dot(Nx.transpose(q), q), Nx.eye(2, type: :f32), atol: 1.0e-5)
        assert_all_close(Nx.divide(Nx.dot(q, r), scale), base, atol: 1.0e-4, rtol: 1.0e-4)
      end

      # f64 CPU precision
      {a64, _} = Nx.Random.normal(Nx.Random.key(970), shape: {24, 10}, type: :f64)

      {q64, r64} =
        Nx.Defn.jit_apply(fn x -> Nx.LinAlg.qr(x, mode: :complete) end, [a64],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert_all_close(Nx.dot(q64, r64), a64, atol: 1.0e-12, rtol: 1.0e-12)
      assert_all_close(Nx.dot(Nx.transpose(q64), q64), Nx.eye(24, type: :f64), atol: 1.0e-12)
    end
  end

  describe "fast full_matrices?: true SVD" do
    test "tall {256, 16} and wide {16, 256} full SVD are accurate and fast on CPU and GPU" do
      {tall, _} = Nx.Random.normal(Nx.Random.key(1001), shape: {256, 16}, type: :f32)
      wide = Nx.transpose(tall)

      for {label, a} <- [{"tall_256x16", tall}, {"wide_16x256", wide}],
          target <- default_targets() do
        {m, n} = a.shape
        k = min(m, n)

        svd_fn =
          Nx.Defn.jit(fn x -> Nx.LinAlg.svd(x, full_matrices?: true) end,
            compiler: DarkFlameMaster,
            device: target
          )

        # Warmup
        {u, s, vt} = svd_fn.(a)
        assert u.shape == {m, m}
        assert s.shape == {k}
        assert vt.shape == {n, n}

        # Reconstruction A == U[:, :k] @ diag(S) @ Vt[:k, :]
        u_thin = Nx.slice_along_axis(u, 0, k, axis: -1)
        vt_thin = Nx.slice_along_axis(vt, 0, k, axis: -2)
        recon = Nx.dot(Nx.multiply(u_thin, Nx.new_axis(s, -2)), vt_thin)
        assert_all_close(recon, a, atol: 1.0e-3, rtol: 1.0e-3)

        # Full orthonormality: U^T U == I_m and Vt Vt^T == I_n
        assert_all_close(Nx.dot(Nx.transpose(u), u), Nx.eye(m, type: :f32),
          atol: 1.0e-3,
          rtol: 1.0e-3
        )

        assert_all_close(Nx.dot(vt, Nx.transpose(vt)), Nx.eye(n, type: :f32),
          atol: 1.0e-3,
          rtol: 1.0e-3
        )

        # Verify warm latency avoids the O(M^3) MGS cliff (~60-70 ms before)
        times_us =
          for _ <- 1..5 do
            t0 = System.monotonic_time(:microsecond)
            {u_w, _s_w, _vt_w} = svd_fn.(a)
            _ = Nx.backend_transfer(u_w, Nx.BinaryBackend)
            System.monotonic_time(:microsecond) - t0
          end
          |> Enum.sort()

        med_ms = Enum.at(times_us, 2) / 1000.0
        limit_ms = if target == :cpu, do: 15.0, else: 20.0

        assert med_ms < limit_ms,
               "expected fast full SVD for #{label} on #{target}, got #{Float.round(med_ms, 2)} ms"
      end
    end

    test "rank-deficient tall and batched full SVD preserve exact orthonormality" do
      key = Nx.Random.key(1050)
      {lhs, key} = Nx.Random.normal(key, shape: {64, 3}, type: :f32)
      {rhs, _} = Nx.Random.normal(key, shape: {3, 8}, type: :f32)
      # Rank-3 matrix of shape {64, 8}
      rank3 = Nx.dot(lhs, rhs)
      # Batched where batch 0 is full rank and batch 1 is rank-deficient (zero col)
      b0 = Nx.Random.normal(Nx.Random.key(1060), shape: {32, 6}, type: :f32) |> elem(0)
      b1 = Nx.put_slice(b0, [0, 2], Nx.broadcast(0.0, {32, 2}))
      batched = Nx.stack([b0, b1])

      for target <- default_targets() do
        {u, s, vt} =
          Nx.Defn.jit_apply(fn x -> Nx.LinAlg.svd(x, full_matrices?: true) end, [rank3],
            compiler: DarkFlameMaster,
            device: target
          )

        u_thin = Nx.slice_along_axis(u, 0, 8, axis: -1)
        recon = Nx.dot(Nx.multiply(u_thin, Nx.new_axis(s, -2)), vt)
        assert_all_close(recon, rank3, atol: 1.0e-3, rtol: 1.0e-3)
        assert_all_close(Nx.dot(Nx.transpose(u), u), Nx.eye(64, type: :f32), atol: 1.0e-3)
        assert_all_close(Nx.dot(vt, Nx.transpose(vt)), Nx.eye(8, type: :f32), atol: 1.0e-3)

        {bu, bs, bvt} =
          Nx.Defn.jit_apply(fn x -> Nx.LinAlg.svd(x, full_matrices?: true) end, [batched],
            compiler: DarkFlameMaster,
            device: target
          )

        bu_thin = Nx.slice_along_axis(bu, 0, 6, axis: -1)
        brecon = batched_matmul(Nx.multiply(bu_thin, Nx.new_axis(bs, -2)), bvt)
        assert_all_close(brecon, batched, atol: 1.0e-3, rtol: 1.0e-3)

        eye32 = Nx.broadcast(Nx.eye(32, type: :f32), {2, 32, 32})
        assert_all_close(batched_matmul(batched_transpose(bu), bu), eye32, atol: 1.0e-3)
      end
    end
  end

  describe "LinAlg QR/SVD/solve/det edge cases and dynamic aspect-ratio specialization" do
    test "QR DLARFG handles extreme reflector scaling without NaN and honors custom eps on CPU and GPU" do
      # Extreme f64 CPU case: [[1, 0], [1e-100, 1e250]] with both default eps and eps: 0.0
      a64 = Nx.tensor([[1.0, 0.0], [1.0e-100, 1.0e250]], type: :f64)

      for eps_val <- [1.0e-10, 0.0] do
        {q64, r64} =
          Nx.Defn.jit_apply(fn x -> Nx.LinAlg.qr(x, eps: eps_val) end, [a64],
            compiler: DarkFlameMaster,
            device: :cpu
          )

        assert Nx.to_number(Nx.any(Nx.is_nan(q64))) == 0
        assert Nx.to_number(Nx.any(Nx.is_infinity(q64))) == 0
        assert Nx.to_number(Nx.any(Nx.is_nan(r64))) == 0
        assert Nx.to_number(Nx.any(Nx.is_infinity(r64))) == 0
        assert_all_close(Nx.dot(Nx.transpose(q64), q64), Nx.eye(2, type: :f64), atol: 1.0e-12)
        assert_all_close(Nx.dot(q64, r64), a64, atol: 1.0e-12, rtol: 1.0e-12)
      end

      # Extreme f32 scaling on CPU & GPU with eps: 0.0
      a32 = Nx.tensor([[1.0, 0.0], [1.0e-18, 1.0e35]], type: :f32)

      for target <- default_targets() do
        {q32, r32} =
          Nx.Defn.jit_apply(fn x -> Nx.LinAlg.qr(x, eps: 0.0) end, [a32],
            compiler: DarkFlameMaster,
            device: target
          )

        assert Nx.to_number(Nx.any(Nx.is_nan(q32))) == 0
        assert Nx.to_number(Nx.any(Nx.is_infinity(q32))) == 0
        assert Nx.to_number(Nx.any(Nx.is_nan(r32))) == 0
        assert Nx.to_number(Nx.any(Nx.is_infinity(r32))) == 0
        assert_all_close(Nx.dot(Nx.transpose(q32), q32), Nx.eye(2, type: :f32), atol: 1.0e-5)
        recon32 = Nx.dot(q32, r32)
        rel_err = Nx.to_number(Nx.reduce_max(Nx.abs(Nx.subtract(recon32, a32)))) / 1.0e35
        assert rel_err <= 1.0e-5
      end

      # Custom eps: 1.0e-3 zeroing parity vs Evaluator on CPU & GPU
      mat_eps = Nx.tensor([[3.0, 1.0e-4], [1.0e-4, 2.0]], type: :f32)
      {ref_q, ref_r} = Nx.Defn.jit_apply(fn x -> Nx.LinAlg.qr(x, eps: 1.0e-3) end, [mat_eps])

      for target <- default_targets() do
        {got_q, got_r} =
          Nx.Defn.jit_apply(fn x -> Nx.LinAlg.qr(x, eps: 1.0e-3) end, [mat_eps],
            compiler: DarkFlameMaster,
            device: target
          )

        assert_all_close(got_q, ref_q, atol: 1.0e-5)
        assert_all_close(got_r, ref_r, atol: 1.0e-5)
      end

      # Near-triangular default-eps reflector skip matches Evaluator sign convention
      near_tri = Nx.tensor([[1.0, 2.0], [1.0e-7, 3.0]], type: :f32)
      {nt_ref_q, nt_ref_r} = Nx.Defn.jit_apply(&Nx.LinAlg.qr/1, [near_tri])

      for target <- default_targets() do
        {nt_q, nt_r} =
          Nx.Defn.jit_apply(&Nx.LinAlg.qr/1, [near_tri],
            compiler: DarkFlameMaster,
            device: target
          )

        assert_all_close(nt_q, nt_ref_q, atol: 1.0e-5)
        assert_all_close(nt_r, nt_ref_r, atol: 1.0e-5)
      end
    end

    test "dynamic {:m, 4} reduced QR and SVD guard aspect crossings in compile and specialize cleanly in jit" do
      key = Nx.Random.key(2026)
      {a6, key} = Nx.Random.normal(key, shape: {6, 4}, type: :f32)
      {a2, _} = Nx.Random.normal(key, shape: {2, 4}, type: :f32)

      qr_red = fn x -> Nx.LinAlg.qr(x, mode: :reduced) end
      qr_comp = fn x -> Nx.LinAlg.qr(x, mode: :complete) end
      svd_red = fn x -> Nx.LinAlg.svd(x, full_matrices?: false) end
      svd_full = fn x -> Nx.LinAlg.svd(x, full_matrices?: true) end

      tmpl = DarkFlameMaster.dyn({:m, 4}, :f32)

      for target <- default_targets() do
        # Dynamic.compile rejects crossing M < N via domain guard before launch
        c_qr = DarkFlameMaster.compile(qr_red, [tmpl], device: target)
        {q6, r6} = c_qr.(a6)
        assert q6.shape == {6, 4} and r6.shape == {4, 4}
        assert_all_close(Nx.dot(q6, r6), a6, atol: 1.0e-4)

        assert_raise ArgumentError, ~r/domain guard failed.*QR reduced/, fn ->
          c_qr.(a2)
        end

        c_svd = DarkFlameMaster.compile(svd_red, [tmpl], device: target)
        {u6, s6, vt6} = c_svd.(a6)
        assert u6.shape == {6, 4} and s6.shape == {4} and vt6.shape == {4, 4}

        assert_raise ArgumentError, ~r/domain guard failed.*SVD/, fn ->
          c_svd.(a2)
        end

        c_svd_f = DarkFlameMaster.compile(svd_full, [tmpl], device: target)
        {uf6, sf6, vtf6} = c_svd_f.(a6)
        assert uf6.shape == {6, 6} and sf6.shape == {4} and vtf6.shape == {4, 4}

        assert_raise ArgumentError, ~r/domain guard failed.*SVD/, fn ->
          c_svd_f.(a2)
        end

        # Dynamic.compile complete QR handles both m=6 and m=2 in a single compiled plan
        c_qrc = DarkFlameMaster.compile(qr_comp, [tmpl], device: target)
        {qc6, rc6} = c_qrc.(a6)
        {qc2, rc2} = c_qrc.(a2)
        assert qc6.shape == {6, 6} and rc6.shape == {6, 4}
        assert qc2.shape == {2, 2} and rc2.shape == {2, 4}
        assert_all_close(Nx.dot(qc6, rc6), a6, atol: 1.0e-4)
        assert_all_close(Nx.dot(qc2, rc2), a2, atol: 1.0e-4)

        # Dynamic.jit seamlessly handles both m=6 and m=2 via concrete fallback
        j_qr = DarkFlameMaster.jit(qr_red, device: target, dynamic: [{0, 0, :m}])
        {jq6, jr6} = j_qr.(a6)
        {jq2, jr2} = j_qr.(a2)
        assert jq6.shape == {6, 4} and jr6.shape == {4, 4}
        assert jq2.shape == {2, 2} and jr2.shape == {2, 4}
        assert_all_close(Nx.dot(jq6, jr6), a6, atol: 1.0e-4)
        assert_all_close(Nx.dot(jq2, jr2), a2, atol: 1.0e-4)

        j_svd = DarkFlameMaster.jit(svd_red, device: target, dynamic: [{0, 0, :m}])
        {ju6, js6, jvt6} = j_svd.(a6)
        {ju2, js2, jvt2} = j_svd.(a2)
        assert ju6.shape == {6, 4} and js6.shape == {4} and jvt6.shape == {4, 4}
        assert ju2.shape == {2, 2} and js2.shape == {2} and jvt2.shape == {2, 4}
        assert_all_close(Nx.dot(Nx.multiply(ju2, js2), jvt2), a2, atol: 1.0e-3)
      end
    end

    test "svd full_matrices? on zero-dim rectangular inputs, singular solve NaN, and scaled determinant" do
      z30 = Nx.broadcast(Nx.tensor(0.0, type: :f32), {3, 0})
      z03 = Nx.broadcast(Nx.tensor(0.0, type: :f32), {0, 3})
      zb = Nx.broadcast(Nx.tensor(0.0, type: :f32), {2, 3, 0})
      eye3 = Nx.eye(3, type: :f32)

      # Invoke %Nx.Block.LinAlg.SVD directly with a sentinel fallback (99.0) so Nx 1.1.0's
      # fallback revectorize(:auto) does not abort tracing on 0-dim inputs and we prove the
      # native CPU/GPU :svd stage writes identity (not uninitialized memory or fallback).
      svd_block_full = fn x ->
        {u_shape, s_shape, vt_shape} = Nx.Shape.svd(Nx.shape(x), full_matrices?: true)
        out_type = Nx.Type.to_floating(Nx.type(x))

        out_tmpl = {
          Nx.template(u_shape, out_type),
          Nx.template(s_shape, out_type),
          Nx.template(vt_shape, out_type)
        }

        Nx.block(
          %Nx.Block.LinAlg.SVD{max_iter: 100, full_matrices?: true},
          [x],
          out_tmpl,
          fn _, _ ->
            {
              Nx.broadcast(Nx.tensor(99.0, type: out_type), u_shape),
              Nx.broadcast(Nx.tensor(99.0, type: out_type), s_shape),
              Nx.broadcast(Nx.tensor(99.0, type: out_type), vt_shape)
            }
          end
        )
      end

      sing_a = Nx.tensor([[1.0, 0.0], [0.0, 0.0]], type: :f32)
      sing_b = Nx.tensor([1.0, 1.0], type: :f32)
      det_f32 = Nx.make_diagonal(Nx.tensor([1.0e30, 1.0e30, 1.0e-30, 1.0e-30], type: :f32))

      for target <- default_targets() do
        {u30, s30, vt30} =
          Nx.Defn.jit_apply(svd_block_full, [z30],
            compiler: DarkFlameMaster,
            device: target
          )

        assert u30.shape == {3, 3} and s30.shape == {0} and vt30.shape == {0, 0}
        assert_all_close(u30, eye3, atol: 1.0e-6)

        {u03, s03, vt03} =
          Nx.Defn.jit_apply(svd_block_full, [z03],
            compiler: DarkFlameMaster,
            device: target
          )

        assert u03.shape == {0, 0} and s03.shape == {0} and vt03.shape == {3, 3}
        assert_all_close(vt03, eye3, atol: 1.0e-6)

        {ub, sb, vtb} =
          Nx.Defn.jit_apply(svd_block_full, [zb],
            compiler: DarkFlameMaster,
            device: target
          )

        assert ub.shape == {2, 3, 3} and sb.shape == {2, 0} and vtb.shape == {2, 0, 0}
        assert_all_close(ub, Nx.broadcast(eye3, {2, 3, 3}), atol: 1.0e-6)

        got_sing =
          Nx.Defn.jit_apply(&Nx.LinAlg.solve/2, [sing_a, sing_b],
            compiler: DarkFlameMaster,
            device: target
          )

        assert Nx.to_number(Nx.all(Nx.is_nan(got_sing))) == 1

        got_det32 =
          Nx.Defn.jit_apply(&Nx.LinAlg.determinant/1, [det_f32],
            compiler: DarkFlameMaster,
            device: target
          )

        assert_all_close(got_det32, Nx.tensor(1.0, type: :f32), atol: 1.0e-5)
      end

      # f64 CPU determinant with 1e200 * 1e200 * 1e-200 * 1e-200 = 1.0
      det_f64 = Nx.make_diagonal(Nx.tensor([1.0e200, 1.0e200, 1.0e-200, 1.0e-200], type: :f64))

      got_det64 =
        Nx.Defn.jit_apply(&Nx.LinAlg.determinant/1, [det_f64],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert_all_close(got_det64, Nx.tensor(1.0, type: :f64), atol: 1.0e-12)

      # 3x3 scaled determinant must NOT overflow intermediate products (1e-20 * 1e20 * 1e20 = 1e20)
      det3_f32 = Nx.make_diagonal(Nx.tensor([1.0e-20, 1.0e20, 1.0e20], type: :f32))
      det3_f64 = Nx.make_diagonal(Nx.tensor([1.0e-200, 1.0e200, 1.0e200], type: :f64))

      for target <- default_targets() do
        got3 =
          Nx.Defn.jit_apply(&Nx.LinAlg.determinant/1, [det3_f32],
            compiler: DarkFlameMaster,
            device: target
          )

        assert Nx.to_number(Nx.is_infinity(got3)) == 0
        assert Nx.to_number(Nx.is_nan(got3)) == 0
        assert abs(Nx.to_number(got3) - 1.0e20) / 1.0e20 < 1.0e-5
      end

      got3_64 =
        Nx.Defn.jit_apply(&Nx.LinAlg.determinant/1, [det3_f64],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert Nx.to_number(Nx.is_infinity(got3_64)) == 0
      assert abs(Nx.to_number(got3_64) - 1.0e200) / 1.0e200 < 1.0e-12
    end

    test "QR handles subnormal tails, explicit eps, and near-max scaling on CPU and GPU" do
      qr_default = fn a -> Nx.LinAlg.qr(a) end
      qr_eps = fn a -> Nx.LinAlg.qr(a, eps: 0.001) end

      # 1. Subnormal tails: no NaN/Inf from 1/sub_max reciprocal overflow
      sub_f64 = Nx.tensor([[1.0, 0.0], [1.0e-315, 1.0]], type: :f64)
      sub_f32 = Nx.tensor([[1.0, 0.0], [1.0e-40, 1.0]], type: :f32)

      {q64, r64} =
        Nx.Defn.jit_apply(qr_default, [sub_f64], compiler: DarkFlameMaster, device: :cpu)

      {rq64, rr64} = Nx.Defn.jit_apply(qr_default, [sub_f64], compiler: Nx.Defn.Evaluator)
      assert Nx.to_number(Nx.any(Nx.is_nan(q64))) == 0
      assert Nx.to_number(Nx.any(Nx.is_nan(r64))) == 0
      assert_all_close(q64, rq64, atol: 1.0e-12)
      assert_all_close(r64, rr64, atol: 1.0e-12)

      # 2. Explicit eps: [[1.0, 0.0], [0.01, 1.0]] with eps: 0.001 matches Nx exactly
      eps_mat = Nx.tensor([[1.0, 0.0], [0.01, 1.0]], type: :f32)
      {rq_eps, rr_eps} = Nx.Defn.jit_apply(qr_eps, [eps_mat], compiler: Nx.Defn.Evaluator)

      # 3. Near-max matrix where unscaled v^T R dot product would overflow
      big_f32 = Nx.tensor([[1.0e20, 2.0e20], [3.0e20, 4.0e20]], type: :f32)
      big_f64 = Nx.tensor([[1.0e155, 2.0e155], [3.0e155, 4.0e155]], type: :f64)

      {qb64, rb64} =
        Nx.Defn.jit_apply(qr_default, [big_f64], compiler: DarkFlameMaster, device: :cpu)

      assert Nx.to_number(Nx.any(Nx.is_nan(qb64))) == 0
      assert Nx.to_number(Nx.any(Nx.is_infinity(rb64))) == 0

      assert_all_close(Nx.divide(Nx.dot(qb64, rb64), 1.0e155), Nx.divide(big_f64, 1.0e155),
        atol: 1.0e-12
      )

      for target <- default_targets() do
        {q32, r32} =
          Nx.Defn.jit_apply(qr_default, [sub_f32], compiler: DarkFlameMaster, device: target)

        {rq32, rr32} = Nx.Defn.jit_apply(qr_default, [sub_f32], compiler: Nx.Defn.Evaluator)
        assert Nx.to_number(Nx.any(Nx.is_nan(q32))) == 0
        assert Nx.to_number(Nx.any(Nx.is_nan(r32))) == 0
        assert_all_close(q32, rq32, atol: 1.0e-6)
        assert_all_close(r32, rr32, atol: 1.0e-6)

        {qe, re} =
          Nx.Defn.jit_apply(qr_eps, [eps_mat], compiler: DarkFlameMaster, device: target)

        assert_all_close(qe, rq_eps, atol: 1.0e-5)
        assert_all_close(re, rr_eps, atol: 1.0e-5)

        {qb32, rb32} =
          Nx.Defn.jit_apply(qr_default, [big_f32], compiler: DarkFlameMaster, device: target)

        assert Nx.to_number(Nx.any(Nx.is_nan(qb32))) == 0
        assert Nx.to_number(Nx.any(Nx.is_infinity(rb32))) == 0

        assert_all_close(Nx.divide(Nx.dot(qb32, rb32), 1.0e20), Nx.divide(big_f32, 1.0e20),
          atol: 1.0e-5
        )
      end

      # 4. Explicit eps skipped earlier column: later reflectors must transform c < k where tau[c] == 0
      qr_eps_01 = fn a -> Nx.LinAlg.qr(a, eps: 0.01) end
      qr_eps_01_complete = fn a -> Nx.LinAlg.qr(a, eps: 0.01, mode: :complete) end

      skip_3x3 =
        Nx.tensor([[1.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.06, 1.0, 0.0]], type: :f32)

      skip_3x2 = Nx.tensor([[1.0, 0.0], [0.02, 0.0], [0.06, 1.0]], type: :f32)
      {rq_s3, rr_s3} = Nx.Defn.jit_apply(qr_eps_01, [skip_3x3], compiler: Nx.Defn.Evaluator)
      {rq_s2, rr_s2} = Nx.Defn.jit_apply(qr_eps_01, [skip_3x2], compiler: Nx.Defn.Evaluator)

      {rq_s2c, rr_s2c} =
        Nx.Defn.jit_apply(qr_eps_01_complete, [skip_3x2], compiler: Nx.Defn.Evaluator)

      # 5. Near-max scaled column must NOT underflow unaffected rows where u_r == 0
      pow2_126 = :math.pow(2.0, 126)
      pow2_m26 = :math.pow(2.0, -26)

      no_uf_f32 =
        Nx.tensor(
          [[0.0, 1.0, pow2_126], [1.0, 0.0, 0.0], [0.0, 0.0, pow2_m26]],
          type: :f32
        )

      # 5b. Uninvolved row holding H (u_2 == 0) must NOT inflate c_max and underflow reflected row t
      refl_no_uf_f32 =
        Nx.tensor(
          [[0.0, 0.0, pow2_m26], [1.0, 0.0, 0.0], [0.0, 0.0, pow2_126]],
          type: :f32
        )

      for target <- default_targets() do
        {qs3, rs3} =
          Nx.Defn.jit_apply(qr_eps_01, [skip_3x3], compiler: DarkFlameMaster, device: target)

        assert_all_close(Nx.dot(qs3, rs3), skip_3x3, atol: 1.0e-5)
        assert_all_close(qs3, rq_s3, atol: 1.0e-5)
        assert_all_close(rs3, rr_s3, atol: 1.0e-5)

        {qs2, rs2} =
          Nx.Defn.jit_apply(qr_eps_01, [skip_3x2], compiler: DarkFlameMaster, device: target)

        assert_all_close(qs2, rq_s2, atol: 1.0e-5)
        assert_all_close(rs2, rr_s2, atol: 1.0e-5)

        {qs2c, rs2c} =
          Nx.Defn.jit_apply(qr_eps_01_complete, [skip_3x2],
            compiler: DarkFlameMaster,
            device: target
          )

        assert_all_close(Nx.dot(qs2c, rs2c), skip_3x2, atol: 1.0e-5)
        assert_all_close(qs2c, rq_s2c, atol: 1.0e-5)
        assert_all_close(rs2c, rr_s2c, atol: 1.0e-5)

        {quf, ruf} =
          Nx.Defn.jit_apply(qr_default, [no_uf_f32], compiler: DarkFlameMaster, device: target)

        assert_all_close(Nx.dot(quf, Nx.transpose(quf)), Nx.eye(3, type: :f32), atol: 1.0e-5)
        r22 = Nx.to_number(ruf[2][2])
        assert abs(r22 - pow2_m26) / pow2_m26 < 1.0e-5

        {qrn, rrn} =
          Nx.Defn.jit_apply(qr_default, [refl_no_uf_f32],
            compiler: DarkFlameMaster,
            device: target
          )

        assert_all_close(Nx.dot(qrn, Nx.transpose(qrn)), Nx.eye(3, type: :f32), atol: 1.0e-5)
        assert abs(Nx.to_number(rrn[0][2])) <= 1.0e-12
        assert abs(abs(Nx.to_number(rrn[1][2])) - pow2_m26) / pow2_m26 < 1.0e-5
        assert abs(abs(Nx.to_number(rrn[2][2])) - pow2_126) / pow2_126 < 1.0e-5
      end

      # Also exercise CPU f64 near-max scaling path (a_max > 1e140) with unaffected tiny row and reflected tiny row
      pow2_500 = :math.pow(2.0, 500)
      pow2_m600 = :math.pow(2.0, -600)
      qr_tiny_eps = fn a -> Nx.LinAlg.qr(a, eps: 1.0e-200) end

      no_uf_f64 =
        Nx.tensor(
          [[0.0, 1.0, pow2_500], [1.0, 0.0, 0.0], [0.0, 0.0, pow2_m600]],
          type: :f64
        )

      {quf64, ruf64} =
        Nx.Defn.jit_apply(qr_tiny_eps, [no_uf_f64], compiler: DarkFlameMaster, device: :cpu)

      assert_all_close(Nx.dot(quf64, Nx.transpose(quf64)), Nx.eye(3, type: :f64), atol: 1.0e-12)
      r22_64 = Nx.to_number(ruf64[2][2])
      assert abs(r22_64 - pow2_m600) / pow2_m600 < 1.0e-12

      refl_no_uf_f64 =
        Nx.tensor(
          [[0.0, 0.0, pow2_m600], [1.0, 0.0, 0.0], [0.0, 0.0, pow2_500]],
          type: :f64
        )

      {qrn64, rrn64} =
        Nx.Defn.jit_apply(qr_tiny_eps, [refl_no_uf_f64], compiler: DarkFlameMaster, device: :cpu)

      assert_all_close(Nx.dot(qrn64, Nx.transpose(qrn64)), Nx.eye(3, type: :f64), atol: 1.0e-12)
      assert abs(Nx.to_number(rrn64[0][2])) <= 1.0e-12 * pow2_m600
      assert abs(abs(Nx.to_number(rrn64[1][2])) - pow2_m600) / pow2_m600 < 1.0e-12
      assert abs(abs(Nx.to_number(rrn64[2][2])) - pow2_500) / pow2_500 < 1.0e-12
    end

    test "Dynamic QR and SVD handle {:m, 32} probe straddling, {:m, :n}, segmented io_call, and preserve compile errors" do
      key = Nx.Random.key(777)
      {a10, key} = Nx.Random.normal(key, 0.0, 1.0, shape: {10, 32}, type: :f32)
      {a40, key} = Nx.Random.normal(key, 0.0, 1.0, shape: {40, 32}, type: :f32)
      {b1020, key} = Nx.Random.normal(key, 0.0, 1.0, shape: {10, 20}, type: :f32)
      {b2010, _} = Nx.Random.normal(key, 0.0, 1.0, shape: {20, 10}, type: :f32)

      qr_red = fn x -> Nx.LinAlg.qr(x) end
      svd_red = fn x -> Nx.LinAlg.svd(x, full_matrices?: false) end

      for target <- default_targets() do
        # Order A: call m=10 (< 32) first, then m=40 (> 32) on {:m, 32}
        j_qr_a = DarkFlameMaster.jit(qr_red, device: target, dynamic: [{0, 0, :m}])
        {q10, r10} = j_qr_a.(a10)
        {q40, r40} = j_qr_a.(a40)
        assert q10.shape == {10, 10} and r10.shape == {10, 32}
        assert q40.shape == {40, 32} and r40.shape == {32, 32}
        assert_all_close(Nx.dot(q10, r10), a10, atol: 1.0e-3)
        assert_all_close(Nx.dot(q40, r40), a40, atol: 1.0e-3)

        # SVD on {:m, 32} called with m=40 then m=10
        j_svd = DarkFlameMaster.jit(svd_red, device: target, dynamic: [{0, 0, :m}])
        {u40, s40, vt40} = j_svd.(a40)
        {u10, s10, vt10} = j_svd.(a10)
        assert u40.shape == {40, 32} and s40.shape == {32} and vt40.shape == {32, 32}
        assert u10.shape == {10, 10} and s10.shape == {10} and vt10.shape == {10, 32}
        assert_all_close(Nx.dot(Nx.multiply(u10, s10), vt10), a10, atol: 5.0e-3)

        # Two dynamic dims {:m, :n} called with both tall and wide shapes
        j_qr_mn =
          DarkFlameMaster.jit(qr_red, device: target, dynamic: [{0, 0, :m}, {0, 1, :n}])

        {q1, r1} = j_qr_mn.(b1020)
        {q2, r2} = j_qr_mn.(b2010)
        assert q1.shape == {10, 10} and r1.shape == {10, 20}
        assert q2.shape == {20, 10} and r2.shape == {10, 10}
        assert_all_close(Nx.dot(q1, r1), b1020, atol: 1.0e-3)
        assert_all_close(Nx.dot(q2, r2), b2010, atol: 1.0e-3)

        # Segmented dynamic QR (with defn hook / io_call) also falls back cleanly
        parent = self()

        j_seg =
          DarkFlameMaster.jit(&QrHookOps.qr_hooked/1,
            device: target,
            dynamic: [{0, 0, :m}],
            hooks: %{qr_tap: fn t -> send(parent, {:tap, t.shape}) end}
          )

        {sq10, sr10} = j_seg.(a10)
        assert_receive {:tap, {10, 10}}
        {sq40, sr40} = j_seg.(a40)
        assert_receive {:tap, {40, 32}}
        assert_all_close(Nx.dot(sq10, sr10), a10, atol: 1.0e-3)
        assert_all_close(Nx.dot(sq40, sr40), a40, atol: 1.0e-3)
      end

      # Non-specialization domain guard (slice OOB) raises directly without masking compile errors
      bad_slice = fn x -> Nx.slice(x, [0, 0], [16, 4]) end
      j_slice = DarkFlameMaster.jit(bad_slice, device: :cpu, dynamic: [{0, 0, :m}])

      assert_raise ArgumentError, ~r/domain guard failed.*slice/, fn ->
        j_slice.(Nx.broadcast(0.0, {4, 4}))
      end

      # Structural shape-specialization guard tag on Dynamic.build_graph
      {g_qr_spec, _} =
        DarkFlameMaster.Dynamic.build_graph(
          qr_red,
          [DarkFlameMaster.dyn({:m, 4}, :f32)],
          device: :cpu
        )

      assert Enum.any?(g_qr_spec.domain_guards, &match?({:shape_spec, {:lte, _, _, _}}, &1))

      # Composed function: {300} lookup table sliced to :m + {:m, 32} QR + downstream slice on Q
      # Monotone retry must bound by straddle_dim_bound (32), NOT unrelated static dim (300),
      # and concrete fallback must trigger even when downstream slice guard also fails for m < 32
      table_300 = Nx.iota({300}, type: :f32) |> Nx.multiply(0.01)

      composed_qr = fn x, tbl ->
        m = Nx.axis_size(x, 0)
        {q, r} = Nx.LinAlg.qr(x)
        k = Nx.axis_size(q, 1)
        q_head = Nx.slice_along_axis(q, 0, k, axis: 0)
        t_slice = Nx.slice_along_axis(tbl, 0, m, axis: 0)
        {q_head, r, t_slice}
      end

      for target <- default_targets() do
        j_comp = DarkFlameMaster.jit(composed_qr, device: target, dynamic: [{0, 0, :m}])
        {qh10, r10c, ts10} = j_comp.(a10, table_300)
        {qh40, r40c, ts40} = j_comp.(a40, table_300)

        assert qh10.shape == {10, 10} and r10c.shape == {10, 32} and ts10.shape == {10}
        assert qh40.shape == {32, 32} and r40c.shape == {32, 32} and ts40.shape == {40}
        assert_all_close(Nx.dot(qh10, r10c), a10, atol: 1.0e-3)
        assert_all_close(ts10, Nx.slice(table_300, [0], [10]), atol: 1.0e-6)
        assert_all_close(ts40, Nx.slice(table_300, [0], [40]), atol: 1.0e-6)
      end

      # Tight static table {36} with straddling QR dims:
      # 1) {:m, 30} + table_36 genuinely straddles (probes [18, 27, 31] cross 30) and monotone retry
      #    probes >= 32 (39 > 36) fail tracing, exercising retry_dynamic_monotone's rescue fallback.
      table_36 = Nx.iota({36}, type: :f32)
      {a10_30, _} = Nx.Random.normal(Nx.Random.key(778), 0.0, 1.0, shape: {10, 30}, type: :f32)

      assert_raise ArgumentError, ~r/axis size of 36/, fn ->
        DarkFlameMaster.Dynamic.build_graph(
          composed_qr,
          [DarkFlameMaster.dyn({:m, 30}, :f32), Nx.template({36}, :f32)],
          device: :cpu
        )
      end

      j_tight_30 = DarkFlameMaster.jit(composed_qr, device: :cpu, dynamic: [{0, 0, :m}])
      {qht, rt, tst} = j_tight_30.(a10_30, table_36)
      assert qht.shape == {10, 10} and rt.shape == {10, 30} and tst.shape == {10}
      assert_all_close(Nx.dot(qht, rt), a10_30, atol: 1.0e-3)

      # 2) {:m, 20} + table_36 straddles [18, 27, 31], retries cleanly [22, 29, 33], and serves both regimes
      {g_tight_20, _schema_20} =
        DarkFlameMaster.Dynamic.build_graph(
          composed_qr,
          [DarkFlameMaster.dyn({:m, 20}, :f32), Nx.template({36}, :f32)],
          device: :cpu
        )

      assert Enum.any?(g_tight_20.stages, &match?({:qr, _}, &1))

      {a10_20, key_20} =
        Nx.Random.normal(Nx.Random.key(779), 0.0, 1.0, shape: {10, 20}, type: :f32)

      {a25_20, _} = Nx.Random.normal(key_20, 0.0, 1.0, shape: {25, 20}, type: :f32)
      j_tight_20 = DarkFlameMaster.jit(composed_qr, device: :cpu, dynamic: [{0, 0, :m}])
      {qh20a, r20a, ts20a} = j_tight_20.(a10_20, table_36)
      {qh20b, r20b, ts20b} = j_tight_20.(a25_20, table_36)
      assert qh20a.shape == {10, 10} and r20a.shape == {10, 20} and ts20a.shape == {10}
      assert qh20b.shape == {20, 20} and r20b.shape == {20, 20} and ts20b.shape == {25}
      assert_all_close(Nx.dot(qh20a, r20a), a10_20, atol: 1.0e-3)

      # verify_prior_probes! must return its refined combined DAG: on {:m, 20}, retry probes alone
      # cannot distinguish ceil((m + 5) / 8) from ceil((m + 6) / 8), whereas retained prior probe
      # m = 27 distinguishes them (32 -> 4 blocks vs 33 -> 5 blocks).
      qr_custom_grid = fn x ->
        {q, r} = Nx.LinAlg.qr(x)
        m = Nx.axis_size(x, 0)
        n_in = m + 5
        n_out = m + 6
        seed = Nx.iota({n_in}, type: :f32)

        out =
          DarkFlameMaster.mojo_kernel([seed],
            name: "qr_prior_probe_grid",
            output: Nx.template({n_out}, :f32),
            dynamic_args: [n_in, n_out],
            grid_dim: div(n_out + 7, 8),
            block_dim: 8,
            zero_outputs: true,
            gpu: """
            def fill_idx(
                inp: Pointer[Float32, MutAnyOrigin],
                dst: Pointer[Float32, MutAnyOrigin],
                _n_in: Int64,
                n_out: Int64,
            ):
                var i = Int(block_idx.x * block_dim.x + thread_idx.x)
                if i < Int(n_out):
                    dst[unsafe_offset=i] = Float32(i) + inp[unsafe_offset=0]
            """,
            cpu: """
            def fill_idx(
                inp: Pointer[Float32, MutAnyOrigin],
                dst: Pointer[Float32, MutAnyOrigin],
                _n_in: Int64,
                n_out: Int64,
            ):
                for i in range(Int(n_out)):
                    dst[unsafe_offset=i] = Float32(i) + inp[unsafe_offset=0]
            """,
            fallback: fn _ -> Nx.iota({n_out}, type: :f32) end
          )

        {q, r, out}
      end

      {g_grid, _} =
        DarkFlameMaster.Dynamic.build_graph(
          qr_custom_grid,
          [DarkFlameMaster.dyn({:m, 20}, :f32)],
          device: :gpu
        )

      {:custom_kernel, ck_stage} =
        Enum.find(g_grid.stages, &match?({:custom_kernel, _}, &1))

      assert ck_stage.spec.grid_dim ==
               %DarkFlameMaster.SymDim.Div{
                 num: %DarkFlameMaster.SymDim{terms: [{1, [{0, 1}]}, {6, []}]},
                 den: 8,
                 mode: :ceil
               }

      eye_27 = Nx.eye({27, 20}, type: :f32)
      eye_25 = Nx.eye({25, 20}, type: :f32)

      for target <- default_targets() do
        j_grid = DarkFlameMaster.jit(qr_custom_grid, device: target, dynamic: [{0, 0, :m}])
        {_qg27, _rg27, out_g27} = j_grid.(eye_27)
        assert out_g27.shape == {33}
        assert_all_close(out_g27, Nx.iota({33}, type: :f32), atol: 1.0e-5)
      end

      # Pre-equivalence straddle throw must retain original probes and check them against final guards:
      # on {:m, 20}, initial probe m=27 traces :negate inside m >= 20, so retry must NOT install a
      # dynamic plan that drops :negate at m=27.
      branch_qr = fn x ->
        {q, r} = Nx.LinAlg.qr(x)
        if Nx.axis_size(x, 0) == 27, do: {Nx.negate(q), r}, else: {q, r}
      end

      assert_raise ArgumentError, ~r/computation graph structure changed/, fn ->
        DarkFlameMaster.Dynamic.build_graph(
          branch_qr,
          [DarkFlameMaster.dyn({:m, 20}, :f32)],
          device: :cpu
        )
      end

      for target <- default_targets() do
        j_branch = DarkFlameMaster.jit(branch_qr, device: target, dynamic: [{0, 0, :m}])
        {qb27, _rb27} = j_branch.(eye_27)
        {qb25, _rb25} = j_branch.(eye_25)
        assert_all_close(qb27[0][0], Nx.tensor(-1.0, type: :f32), atol: 1.0e-5)
        assert_all_close(qb25[0][0], Nx.tensor(1.0, type: :f32), atol: 1.0e-5)
      end

      # verify_structural_equivalence! must also reject output container nesting changes ({{q, r}} vs {q, r})
      nest_qr = fn x ->
        {q, r} = Nx.LinAlg.qr(x)
        if Nx.axis_size(x, 0) == 27, do: {{q, r}}, else: {q, r}
      end

      assert_raise ArgumentError, ~r/computation graph structure changed/, fn ->
        DarkFlameMaster.Dynamic.build_graph(
          nest_qr,
          [DarkFlameMaster.dyn({:m, 20}, :f32)],
          device: :cpu
        )
      end

      for target <- default_targets() do
        j_nest = DarkFlameMaster.jit(nest_qr, device: target, dynamic: [{0, 0, :m}])
        res_27 = j_nest.(eye_27)
        res_25 = j_nest.(eye_25)
        assert is_tuple(res_27) and tuple_size(res_27) == 1
        assert {{qn27, rn27}} = res_27
        assert qn27.shape == {27, 20} and rn27.shape == {20, 20}
        assert is_tuple(res_25) and tuple_size(res_25) == 2
        assert {qn25, rn25} = res_25
        assert qn25.shape == {25, 20} and rn25.shape == {20, 20}
      end

      # verify_structural_equivalence! must use strict !== on Nx.Container keep: fields (1 vs 1.0)
      tagged_qr = fn x ->
        {q, _r} = Nx.LinAlg.qr(x)
        scale = if Nx.axis_size(x, 0) == 27, do: 1.0, else: 1
        %DarkFlameMaster.TestSupport.ScaledWeight{weight: q, scale: scale}
      end

      assert_raise ArgumentError, ~r/computation graph structure changed/, fn ->
        DarkFlameMaster.Dynamic.build_graph(
          tagged_qr,
          [DarkFlameMaster.dyn({:m, 20}, :f32)],
          device: :cpu
        )
      end

      j_tagged = DarkFlameMaster.jit(tagged_qr, device: :cpu, dynamic: [{0, 0, :m}])
      assert %DarkFlameMaster.TestSupport.ScaledWeight{scale: scale_27} = j_tagged.(eye_27)
      assert %DarkFlameMaster.TestSupport.ScaledWeight{scale: scale_25} = j_tagged.(eye_25)
      assert scale_27 === 1.0
      assert scale_25 === 1

      # unify_launch_dim! must reject differing grid_dim tuple ranks ({1, 1} vs {1, 1, 2})
      # rather than silently dropping the extra coordinate
      rank_mismatch_grid = fn x ->
        {q, r} = Nx.LinAlg.qr(x)
        grid = if Nx.axis_size(x, 0) == 27, do: {1, 1, 2}, else: {1, 1}

        out =
          DarkFlameMaster.mojo_kernel([x],
            name: "launch_dim_rank_mismatch",
            output: Nx.template({4}, :f32),
            grid_dim: grid,
            block_dim: 4,
            gpu: """
            def rank_k(inp: Pointer[Float32, MutAnyOrigin], dst: Pointer[Float32, MutAnyOrigin]):
                var i = Int(thread_idx.x)
                if i < 4:
                    dst[unsafe_offset=i] = inp[unsafe_offset=0]
            """,
            fallback: fn _ -> Nx.iota({4}, type: :f32) end
          )

        {q, r, out}
      end

      assert_raise ArgumentError, ~r/grid_dim tuple rank changed/, fn ->
        DarkFlameMaster.Dynamic.build_graph(
          rank_mismatch_grid,
          [DarkFlameMaster.dyn({:m, 20}, :f32)],
          device: :gpu
        )
      end

      # verify_static_node_attrs! must use strict !== on runtime_call rc_opts ([tag: 1] vs [tag: 1.0])
      # and io_call callback_spec closures capturing 1 vs 1.0
      rc_tag_cb = fn t, opts ->
        if is_float(Keyword.fetch!(opts, :tag)), do: Nx.negate(t), else: t
      end

      rc_tagged_qr = fn x ->
        {q, r} = Nx.LinAlg.qr(x)
        tag = if Nx.axis_size(x, 0) == 27, do: 1.0, else: 1
        out = Nx.runtime_call(Nx.template(Nx.shape(q), :f32), q, [tag: tag], rc_tag_cb)
        {out, r}
      end

      assert_raise ArgumentError,
                   ~r/runtime_call callback, options, or container structure/,
                   fn ->
                     DarkFlameMaster.Dynamic.build_graph(
                       rc_tagged_qr,
                       [DarkFlameMaster.dyn({:m, 20}, :f32)],
                       device: :cpu
                     )
                   end

      for target <- default_targets() do
        j_rc = DarkFlameMaster.jit(rc_tagged_qr, device: target, dynamic: [{0, 0, :m}])
        {out_27, _r27} = j_rc.(eye_27)
        {out_25, _r25} = j_rc.(eye_25)
        assert_all_close(out_27[0][0], Nx.tensor(-1.0, type: :f32), atol: 1.0e-5)
        assert_all_close(out_25[0][0], Nx.tensor(1.0, type: :f32), atol: 1.0e-5)
      end

      io_tagged_fn = fn x ->
        tag = if Nx.axis_size(x, 0) == 27, do: 1.0, else: 1
        Nx.io_call(x, :tag_tap, fn _t -> tag end)
      end

      assert_raise ArgumentError, ~r/io_call callback or input container structure/, fn ->
        DarkFlameMaster.Dynamic.build_graph(
          io_tagged_fn,
          [DarkFlameMaster.dyn({:m}, :f32)],
          device: :cpu
        )
      end

      # CustomKernel must reject explicit grid_dim: nil or block_dim: nil when :gpu has no :gpu_launch
      for bad_dims <- [[grid_dim: nil, block_dim: 4], [grid_dim: 1, block_dim: nil]] do
        assert_raise ArgumentError, ~r/requires :grid_dim and :block_dim/, fn ->
          DarkFlameMaster.mojo_kernel(
            [Nx.template({4}, :f32)],
            Keyword.merge(
              [
                name: "explicit_nil_dim",
                output: Nx.template({4}, :f32),
                gpu: """
                def nil_dim_k(inp: Pointer[Float32, MutAnyOrigin], dst: Pointer[Float32, MutAnyOrigin]):
                    var i = Int(thread_idx.x)
                    if i < 4:
                        dst[unsafe_offset=i] = inp[unsafe_offset=i]
                """
              ],
              bad_dims
            )
          )
        end
      end

      # Dynamic.verify_static_node_attrs! must reject nil-vs-tuple grid_dim/block_dim parity
      # even when the base probe (m = 18) has nil and a subsequent probe (m = 27) has a tuple/int
      nil_vs_tuple_grid = fn x ->
        grid = if rem(Nx.axis_size(x, 0), 2) == 0, do: nil, else: {1, 2}

        DarkFlameMaster.mojo_kernel([x],
          name: "nil_vs_tuple_grid",
          output: Nx.template({4}, :f32),
          grid_dim: grid,
          gpu: """
          def nvt_k(inp: Pointer[Float32, MutAnyOrigin], dst: Pointer[Float32, MutAnyOrigin]):
              var i = Int(thread_idx.x)
              if i < 4:
                  dst[unsafe_offset=i] = inp[unsafe_offset=0]
          """,
          gpu_launch:
            "        ctx[].enqueue_function[nvt_k](in_0.unsafe_ptr(), out_0.unsafe_ptr(), grid_dim=1, block_dim=4)\n",
          fallback: fn _ -> Nx.iota({4}, type: :f32) end
        )
      end

      assert_raise ArgumentError, ~r/:grid_dim\/:block_dim\/:shared_mem_bytes presence/, fn ->
        DarkFlameMaster.Dynamic.build_graph(
          nil_vs_tuple_grid,
          [DarkFlameMaster.dyn({:m}, :f32)],
          device: :gpu
        )
      end

      nil_vs_int_block = fn x ->
        blk = if rem(Nx.axis_size(x, 0), 2) == 0, do: nil, else: 4

        DarkFlameMaster.mojo_kernel([x],
          name: "nil_vs_int_block",
          output: Nx.template({4}, :f32),
          block_dim: blk,
          gpu: """
          def nvb_k(inp: Pointer[Float32, MutAnyOrigin], dst: Pointer[Float32, MutAnyOrigin]):
              var i = Int(thread_idx.x)
              if i < 4:
                  dst[unsafe_offset=i] = inp[unsafe_offset=0]
          """,
          gpu_launch:
            "        ctx[].enqueue_function[nvb_k](in_0.unsafe_ptr(), out_0.unsafe_ptr(), grid_dim=1, block_dim=4)\n",
          fallback: fn _ -> Nx.iota({4}, type: :f32) end
        )
      end

      assert_raise ArgumentError, ~r/:grid_dim\/:block_dim\/:shared_mem_bytes presence/, fn ->
        DarkFlameMaster.Dynamic.build_graph(
          nil_vs_int_block,
          [DarkFlameMaster.dyn({:m}, :f32)],
          device: :gpu
        )
      end

      # Generic verify_static_node_attrs! must use strict !== (rejecting integer 2 vs float 2.0)
      max_iter_type_mismatch = fn x ->
        max_iter = if Nx.axis_size(x, 0) == 27, do: 2.0, else: 2
        Nx.LinAlg.eigh(x, max_iter: max_iter)
      end

      assert_raise ArgumentError, ~r/attribute :max_iter changed across probe shapes/, fn ->
        DarkFlameMaster.Dynamic.build_graph(
          max_iter_type_mismatch,
          [DarkFlameMaster.dyn({:m, 3, 3}, :f32)],
          device: :cpu
        )
      end

      # CustomKernel must reject zero-thread {:ceil_div, 0, block} in :block_dim (scalar or tuple),
      # while still permitting {:ceil_div, 0, block} in :grid_dim and guarding dynamic block_exprs.
      for bad_block <- [{:ceil_div, 0, 8}, {4, {:ceil_div, 0, 8}}, {4, 1, {:ceil_div, 0, 8}}] do
        assert_raise ArgumentError,
                     ~r/:block_dim element must be a positive integer or \{:ceil_div, pos_int, pos_int\}/,
                     fn ->
                       DarkFlameMaster.mojo_kernel([Nx.template({4}, :f32)],
                         name: "zero_ceil_block",
                         output: Nx.template({4}, :f32),
                         grid_dim: 1,
                         block_dim: bad_block,
                         gpu: """
                         def zblk_k(inp: Pointer[Float32, MutAnyOrigin], dst: Pointer[Float32, MutAnyOrigin]):
                             var i = Int(thread_idx.x)
                             if i < 4:
                                 dst[unsafe_offset=i] = inp[unsafe_offset=i]
                         """
                       )
                     end
      end

      zero_grid_src =
        DarkFlameMaster.to_mojo(
          fn x ->
            DarkFlameMaster.mojo_kernel([x],
              name: "zero_ceil_grid",
              output: Nx.template({4}, :f32),
              grid_dim: {:ceil_div, 0, 8},
              block_dim: 8,
              gpu: """
              def zgrid_k(inp: Pointer[Float32, MutAnyOrigin], dst: Pointer[Float32, MutAnyOrigin]):
                  var i = Int(thread_idx.x)
                  if i < 4:
                      dst[unsafe_offset=i] = inp[unsafe_offset=i]
              """,
              fallback: fn t -> t end
            )
          end,
          [Nx.template({4}, :f32)],
          device: :gpu
        )

      assert zero_grid_src =~ "if 0 > 0:"

      dyn_block_no_scalar = fn x ->
        m = Nx.axis_size(x, 0)

        DarkFlameMaster.mojo_kernel([x],
          name: "dyn_block_guard",
          output: Nx.template({m}, :f32),
          grid_dim: 1,
          block_dim: {:ceil_div, m - 1, 8},
          dynamic_args: [m],
          gpu: """
          def dblk_k(inp: Pointer[Float32, MutAnyOrigin], dst: Pointer[Float32, MutAnyOrigin], n: Int64):
              var i = Int(thread_idx.x)
              if i < Int(n):
                  dst[unsafe_offset=i] = inp[unsafe_offset=i]
          """,
          fallback: fn t -> t end
        )
      end

      {g_dblk, _} =
        DarkFlameMaster.Dynamic.build_graph(
          dyn_block_no_scalar,
          [DarkFlameMaster.dyn({:m}, :f32)],
          device: :gpu
        )

      assert Codegen.GPU.generate(g_dblk) =~
               "if (0 if ((Int(_dim_0) - 1)) <= 0 else ((((Int(_dim_0) - 1) - 1) // 8) + 1)) > 0:"

      dyn_block_with_scalar = fn x, s ->
        m = Nx.axis_size(x, 0)

        DarkFlameMaster.mojo_kernel([x],
          name: "dyn_block_scalar_guard",
          output: Nx.template({m}, :f32),
          scalars: [s],
          grid_dim: 1,
          block_dim: {:ceil_div, m - 1, 8},
          dynamic_args: [m],
          gpu: """
          def dblk_sc_k(inp: Pointer[Float32, MutAnyOrigin], dst: Pointer[Float32, MutAnyOrigin], scale: Float32, n: Int64):
              var i = Int(thread_idx.x)
              if i < Int(n):
                  dst[unsafe_offset=i] = inp[unsafe_offset=i] * scale
          """,
          fallback: fn t, scale -> Nx.multiply(t, scale) end
        )
      end

      {g_dblk_sc, _} =
        DarkFlameMaster.Dynamic.build_graph(
          dyn_block_with_scalar,
          [DarkFlameMaster.dyn({:m}, :f32), Nx.template({}, :f32)],
          device: :gpu
        )

      assert Codegen.GPU.generate(g_dblk_sc) =~
               "if (0 if ((Int(_dim_0) - 1)) <= 0 else ((((Int(_dim_0) - 1) - 1) // 8) + 1)) > 0:"
    end

    @tag :gpu
    test "GPU multi-warp eigh uniform barrier and rank-deficient svd_full barrier codegen and parity" do
      # Codegen checks: uniform _sflag skip in real & complex eigh, barrier before s_s = 0.0 in svd_full
      eigh_real_src =
        DarkFlameMaster.to_mojo(&Nx.LinAlg.eigh/1, [Nx.template({64, 64}, :f32)], device: :gpu)

      assert eigh_real_src =~ "_sflag = stack_allocation[1, Int32"
      assert eigh_real_src =~ "if _do_rot == Int32(0):"

      eigh_cplx_src =
        DarkFlameMaster.to_mojo(&Nx.LinAlg.eigh/1, [Nx.template({16, 16}, :c64)], device: :gpu)

      assert eigh_cplx_src =~ "_sflag = stack_allocation[1, Int32"
      assert eigh_cplx_src =~ "if _do_rot == Int32(0):"

      svd_src =
        DarkFlameMaster.to_mojo(
          fn x -> Nx.LinAlg.svd(x, full_matrices?: true) end,
          [Nx.template({8, 8}, :f32)],
          device: :gpu
        )

      assert svd_src =~ ~r/var _sc = s_s\[[^\]]+\]\n\s*_dfm_gpu_device_barrier\(\)/

      # Live multi-warp (64x64) diagonal/sparse real eigh where nearly all off-diagonal pairs skip
      diag_vals = Nx.iota({64}, type: :f32) |> Nx.add(1.0)
      diag64 = Nx.make_diagonal(diag_vals)

      {evals, evecs} =
        Nx.Defn.jit_apply(&Nx.LinAlg.eigh/1, [diag64], compiler: DarkFlameMaster, device: :gpu)

      assert_all_close(Nx.sort(evals), diag_vals, atol: 1.0e-3)
      recon = Nx.dot(Nx.multiply(evecs, evals), Nx.transpose(evecs))
      assert_all_close(recon, diag64, atol: 1.0e-3)

      # Live rank-deficient 8x8 svd_full (multiple zero singular values exercising s_s[_c] = 0.0)
      u_raw = Nx.iota({8, 2}, type: :f32) |> Nx.add(1.0) |> Nx.multiply(0.1)
      rank2 = Nx.dot(u_raw, Nx.transpose(u_raw))

      {u, s, vt} =
        Nx.Defn.jit_apply(
          fn x -> Nx.LinAlg.svd(x, full_matrices?: true) end,
          [rank2],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      assert_all_close(Nx.dot(Nx.multiply(u, s), vt), rank2, atol: 1.0e-3)
      assert_all_close(Nx.dot(u, Nx.transpose(u)), Nx.eye(8, type: :f32), atol: 1.0e-3)
      assert_all_close(Nx.dot(vt, Nx.transpose(vt)), Nx.eye(8, type: :f32), atol: 1.0e-3)

      # Live multi-warp (64x64, block_dim=64) rank-deficient svd_full (62 zero singular values)
      svd_src_64 =
        DarkFlameMaster.to_mojo(
          fn x -> Nx.LinAlg.svd(x, full_matrices?: true) end,
          [Nx.template({64, 64}, :f32)],
          device: :gpu
        )

      assert svd_src_64 =~ "block_dim=64"

      u_raw64 = Nx.iota({64, 2}, type: :f32) |> Nx.add(1.0) |> Nx.multiply(0.02)
      rank2_64 = Nx.dot(u_raw64, Nx.transpose(u_raw64))

      {u64, s64, vt64} =
        Nx.Defn.jit_apply(
          fn x -> Nx.LinAlg.svd(x, full_matrices?: true) end,
          [rank2_64],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      assert_all_close(Nx.dot(Nx.multiply(u64, s64), vt64), rank2_64, atol: 5.0e-3)
      assert_all_close(Nx.dot(u64, Nx.transpose(u64)), Nx.eye(64, type: :f32), atol: 5.0e-3)
      assert_all_close(Nx.dot(vt64, Nx.transpose(vt64)), Nx.eye(64, type: :f32), atol: 5.0e-3)

      s64_sorted = s64 |> Nx.to_flat_list() |> Enum.sort(:desc)
      assert length(s64_sorted) == 64
      assert Enum.at(s64_sorted, 0) > 1.0
      assert Enum.at(s64_sorted, 1) > 1.0e-3
      assert Enum.all?(Enum.drop(s64_sorted, 2), fn v -> abs(v) <= 1.0e-3 end)
    end
  end

  describe "dynamic monotone probe retry preserves escalated base start" do
    test "dynamic {:m, :n} combining Nx.LinAlg.qr with slice_along_axis(..., 32, axis: 0) compiles and enforces guards" do
      qr_slice_fn = fn x ->
        {q, r} = Nx.LinAlg.qr(x)
        head = Nx.slice_along_axis(x, 0, 32, axis: 0)
        {q, r, head}
      end

      compiled =
        DarkFlameMaster.compile(
          qr_slice_fn,
          [DarkFlameMaster.dyn({:m, :n}, :f32)],
          device: :cpu
        )

      for {m, n} <- [{35, 40}, {40, 40}] do
        x =
          Nx.iota({m, n}, type: :f32, backend: Nx.BinaryBackend)
          |> Nx.divide(m * n * 1.0)
          |> Nx.add(Nx.eye({m, n}, type: :f32, backend: Nx.BinaryBackend))

        {ref_q, ref_r, ref_h} = qr_slice_fn.(x)
        {got_q, got_r, got_h} = compiled.(x)

        assert Nx.shape(got_q) == Nx.shape(ref_q)
        assert Nx.shape(got_r) == Nx.shape(ref_r)
        assert_all_close(got_h, ref_h, atol: 1.0e-5)
        assert_all_close(Nx.dot(got_q, got_r), x, atol: 1.0e-3)
      end

      small_x = Nx.eye({20, 40}, type: :f32, backend: Nx.BinaryBackend)

      assert_raise ArgumentError, ~r/domain guard failed/, fn ->
        compiled.(small_x)
      end

      tall_x = Nx.eye({45, 40}, type: :f32, backend: Nx.BinaryBackend)

      assert_raise ArgumentError, ~r/domain guard failed/, fn ->
        compiled.(tall_x)
      end

      # Dynamic JIT handles both m <= n (dynamic plan) and m > n (static fallback)
      j = DarkFlameMaster.jit(qr_slice_fn, device: :cpu, dynamic: [{0, 0, :m}, {0, 1, :n}])

      for {m, n} <- [{35, 40}, {40, 35}] do
        x =
          Nx.iota({m, n}, type: :f32, backend: Nx.BinaryBackend)
          |> Nx.divide(m * n * 1.0)
          |> Nx.add(Nx.eye({m, n}, type: :f32, backend: Nx.BinaryBackend))

        {_ref_q, _ref_r, ref_h} = qr_slice_fn.(x)
        {got_q, got_r, got_h} = j.(x)
        assert_all_close(got_h, ref_h, atol: 1.0e-5)
        assert_all_close(Nx.dot(got_q, got_r), x, atol: 1.0e-3)
      end
    end

    test "escalated probe rungs stay sound for unbounded ops, reject bounded escalated domains cleanly, and preserve non-escalated bounded graphs" do
      guards_ok? = fn guards, pt ->
        Enum.all?(guards, &DarkFlameMaster.Dynamic.Exec.domain_guard_satisfied?(&1, pt))
      end

      # 1) Unbounded high-rung floor-division window_sum (p_large scaling catches non-affine shape)
      floor_div_fn = fn x ->
        s = Nx.slice_along_axis(x, 0, 40_000, axis: 0)
        {s, Nx.window_sum(x, {64}, strides: [64])}
      end

      assert_raise ArgumentError, ~r/could not unify :window_sum axis 0 from probe values/, fn ->
        DarkFlameMaster.Dynamic.build_graph(
          floor_div_fn,
          [DarkFlameMaster.dyn({:n}, :f32)],
          device: :cpu
        )
      end

      # 2) Bounded + escalated domains (used_start > 18 where p_large fails) MUST reject cleanly
      #    in Dynamic.build_graph (zero silent miscompilation) and execute soundly via Dynamic.JIT
      #    static fallback. Covers [64, 1024] clamped slice/mod-3/coarse-div, [120, 250] strided
      #    conv batch freeze, [40_000, 95_000] / [40_000, 70_000] windows & slices, and bounded QR.
      clamped_1022_fn = fn x ->
        s = Nx.slice_along_axis(x, 0, 64, axis: 0)
        y = Nx.broadcast(0.0, {1024})
        u = Nx.slice_along_axis(y, 0, Nx.axis_size(x, 0), axis: 0)
        {s, u, Nx.slice_along_axis(x, 1022, 1, axis: 0)}
      end

      assert_raise ArgumentError,
                   ~r/cannot slice|slice length|exceeds axis size|length at axis/,
                   fn ->
                     DarkFlameMaster.Dynamic.build_graph(
                       clamped_1022_fn,
                       [DarkFlameMaster.dyn({:n}, :f32)],
                       device: :cpu
                     )
                   end

      j_1022 = DarkFlameMaster.jit(clamped_1022_fn, device: :cpu, dynamic: [{0, 0, :n}])

      for n <- [64, 1023, 1024] do
        x = Nx.iota({n}, type: :f32, backend: Nx.BinaryBackend)
        {_, _, ref_v} = clamped_1022_fn.(x)
        {_, _, got_v} = j_1022.(x)
        assert_all_close(got_v, ref_v, atol: 1.0e-5)
      end

      mod3_fn = fn x ->
        s = Nx.slice_along_axis(x, 0, 64, axis: 0)
        y = Nx.broadcast(0.0, {1024})
        u = Nx.slice_along_axis(y, 0, Nx.axis_size(x, 0), axis: 0)
        {s, u, Nx.sum(Nx.slice_along_axis(x, 0, rem(Nx.axis_size(x, 0), 3) + 1, axis: 0))}
      end

      assert_raise ArgumentError,
                   ~r/cannot slice|slice length|exceeds axis size|length at axis|could not unify/,
                   fn ->
                     DarkFlameMaster.Dynamic.build_graph(
                       mod3_fn,
                       [DarkFlameMaster.dyn({:n}, :f32)],
                       device: :cpu
                     )
                   end

      j_mod3 = DarkFlameMaster.jit(mod3_fn, device: :cpu, dynamic: [{0, 0, :n}])

      for n <- [64, 65, 66] do
        x = Nx.iota({n}, type: :f32, backend: Nx.BinaryBackend) |> Nx.add(1.0)
        {_, _, ref_s} = mod3_fn.(x)
        {_, _, got_s} = j_mod3.(x)
        assert_all_close(got_s, ref_s, atol: 1.0e-5)
      end

      conv_batch_freeze_fn = fn x ->
        s = Nx.slice_along_axis(x, 0, 120, axis: 0)
        y = Nx.broadcast(0.0, {250})
        u = Nx.slice_along_axis(y, 0, Nx.axis_size(x, 0), axis: 0)
        sub = Nx.slice(x, [0, 0, 0], [Nx.axis_size(x, 0), 1, 4], strides: [128, 1, 1])
        k = Nx.broadcast(1.0, {1, 1, 1})
        {s, u, Nx.conv(sub, k)}
      end

      assert_raise ArgumentError,
                   ~r/cannot slice|slice length|exceeds axis size|length at axis|could not unify/,
                   fn ->
                     DarkFlameMaster.Dynamic.build_graph(
                       conv_batch_freeze_fn,
                       [DarkFlameMaster.dyn({:n, 1, 4}, :f32)],
                       device: :cpu
                     )
                   end

      j_cbf = DarkFlameMaster.jit(conv_batch_freeze_fn, device: :cpu, dynamic: [{0, 0, :n}])

      for n <- [120, 200] do
        x = Nx.iota({n, 1, 4}, type: :f32, backend: Nx.BinaryBackend) |> Nx.divide(100.0)
        {_, _, ref_c} = conv_batch_freeze_fn.(x)
        {_, _, got_c} = j_cbf.(x)
        assert Nx.shape(got_c) == Nx.shape(ref_c)
        assert_all_close(got_c, ref_c, atol: 1.0e-4)
      end

      for bounded_esc_fn <- [
            fn x ->
              s = Nx.slice_along_axis(x, 0, 40_000, axis: 0)
              y = Nx.broadcast(0.0, {70_000})
              u = Nx.slice_along_axis(y, 0, Nx.axis_size(x, 0), axis: 0)
              {s, u, Nx.window_sum(x, {64}, strides: [64])}
            end,
            fn x ->
              s = Nx.slice_along_axis(x, 0, 40_000, axis: 0)
              y = Nx.broadcast(0.0, {95_000})
              u = Nx.slice_along_axis(y, 0, Nx.axis_size(x, 0), axis: 0)
              {s, u, Nx.slice_along_axis(x, 90_000, 1, axis: 0)}
            end,
            fn x ->
              s = Nx.slice_along_axis(x, 0, 64, axis: 0)
              y = Nx.broadcast(0.0, {1024})
              u = Nx.slice_along_axis(y, 0, Nx.axis_size(x, 0), axis: 0)
              {s, u, Nx.slice_along_axis(x, 0, div(Nx.axis_size(x, 0), 512) + 1, axis: 0)}
            end
          ] do
        assert_raise ArgumentError, fn ->
          DarkFlameMaster.Dynamic.build_graph(
            bounded_esc_fn,
            [DarkFlameMaster.dyn({:n}, :f32)],
            device: :cpu
          )
        end
      end

      bounded_qr_fn = fn x ->
        s = Nx.slice_along_axis(x, 0, 260, axis: 0)
        {q, r} = Nx.LinAlg.qr(x)
        buf = Nx.broadcast(0.0, {300, 256})
        {s, Nx.put_slice(buf, [0, 0], q), r}
      end

      assert_raise ArgumentError, fn ->
        DarkFlameMaster.Dynamic.build_graph(
          bounded_qr_fn,
          [DarkFlameMaster.dyn({:m, 256}, :f32)],
          device: :cpu
        )
      end

      # 3) Strided window_sum floor-vs-truncate-toward-zero guard:
      #    {slice(x, [0], [32]), window_sum(concat([x, x]), {65}, strides: [2])}
      #    infers out_dim = n - 32 and MUST emit 2*n >= 65 so n = 32 falls back to static {1}.
      win_trunc_fn = fn x ->
        s = Nx.slice(x, [0], [32])
        w = Nx.window_sum(Nx.concatenate([x, x]), {65}, strides: [2])
        {s, w}
      end

      {g_wtrunc, _} =
        DarkFlameMaster.Dynamic.build_graph(
          win_trunc_fn,
          [DarkFlameMaster.dyn({:n}, :f32)],
          device: :cpu
        )

      refute guards_ok?.(g_wtrunc.domain_guards, {32})
      assert guards_ok?.(g_wtrunc.domain_guards, {33})

      c_wtrunc =
        DarkFlameMaster.compile(win_trunc_fn, [DarkFlameMaster.dyn({:n}, :f32)], device: :cpu)

      x_32 = Nx.iota({32}, type: :f32, backend: Nx.BinaryBackend) |> Nx.add(1.0)

      assert_raise ArgumentError, ~r/domain guard failed/, fn ->
        c_wtrunc.(x_32)
      end

      j_wtrunc = DarkFlameMaster.jit(win_trunc_fn, device: :cpu, dynamic: [{0, 0, :n}])
      {got_s32, got_w32} = j_wtrunc.(x_32)
      assert Nx.shape(got_w32) == {1}
      assert byte_size(Nx.to_binary(got_w32)) == 4
      assert_all_close(got_s32, x_32, atol: 1.0e-5)

      # Sum of [1..32, 1..32] with 1 zero-pad element in the {65} window = 2 * (32 * 33 / 2) = 1056.0
      assert_all_close(got_w32, Nx.tensor([1056.0], type: :f32, backend: Nx.BinaryBackend),
        atol: 1.0e-3
      )

      for n <- [33, 40] do
        x = Nx.iota({n}, type: :f32, backend: Nx.BinaryBackend) |> Nx.add(1.0)
        {ref_s, ref_w} = win_trunc_fn.(x)
        {got_s, got_w} = j_wtrunc.(x)
        assert Nx.shape(got_w) == Nx.shape(ref_w)
        assert_all_close(got_s, ref_s, atol: 1.0e-5)
        assert_all_close(got_w, ref_w, atol: 1.0e-3)
      end

      # 4) Escalated rung prior probes MUST NOT be discarded via unverified higher-rung guards:
      #    {18, 25} succeeds with [10, 10], {27, 25} fails (n=25<26), rung 37 infers [13, 26] +
      #    n >= 26 -> unifying {18, 25} directly rejects the branch mismatch cleanly.
      branch_prior_fn = fn x ->
        {m, _n} = Nx.shape(x)

        if m < 26 do
          Nx.slice(x, [0, 0], [10, 10])
        else
          Nx.slice(x, [0, 0], [13, 26])
        end
      end

      assert_raise ArgumentError, ~r/could not unify slice length/, fn ->
        DarkFlameMaster.Dynamic.build_graph(
          branch_prior_fn,
          [DarkFlameMaster.dyn({:m, :n}, :f32)],
          device: :cpu
        )
      end

      j_bp = DarkFlameMaster.jit(branch_prior_fn, device: :cpu, dynamic: [{0, 0, :m}, {0, 1, :n}])

      x_20_30 = Nx.iota({20, 30}, type: :f32, backend: Nx.BinaryBackend)
      x_30_30 = Nx.iota({30, 30}, type: :f32, backend: Nx.BinaryBackend)
      assert_all_close(j_bp.(x_20_30), branch_prior_fn.(x_20_30), atol: 1.0e-5)
      assert_all_close(j_bp.(x_30_30), branch_prior_fn.(x_30_30), atol: 1.0e-5)

      # 4b) Coprime p_large rejects ALL mod-3 / mod-7 escalated probe alignments (including stride-3
      #     concat+window_sum and div(n,3)*3) while Dynamic.JIT handles them via static fallback.
      cat3_fn = fn x ->
        n = Nx.axis_size(x, 0)
        a = Nx.slice(x, [0], [n], strides: [3])
        {Nx.slice(x, [0], [24]), Nx.window_sum(Nx.concatenate([a, a, a]), {1})}
      end

      assert_raise ArgumentError, ~r/could not unify/, fn ->
        DarkFlameMaster.Dynamic.build_graph(
          cat3_fn,
          [DarkFlameMaster.dyn({:n}, :f32)],
          device: :cpu
        )
      end

      j_cat3 = DarkFlameMaster.jit(cat3_fn, device: :cpu, dynamic: [{0, 0, :n}])

      for n <- [24, 25, 26] do
        x = Nx.iota({n}, type: :f32, backend: Nx.BinaryBackend) |> Nx.add(1.0)
        {ref_s, ref_w} = cat3_fn.(x)
        {got_s, got_w} = j_cat3.(x)
        assert Nx.shape(got_w) == Nx.shape(ref_w)
        assert_all_close(got_s, ref_s, atol: 1.0e-5)
        assert_all_close(got_w, ref_w, atol: 1.0e-5)
      end

      for periodic_fn <- [
            fn x ->
              n = Nx.axis_size(x, 0)
              {Nx.slice(x, [0], [34]), Nx.slice(x, [0], [rem(n, 3) + 1])}
            end,
            fn x ->
              n = Nx.axis_size(x, 0)
              {Nx.slice(x, [0], [34]), Nx.slice(x, [0], [div(n, 3) * 3])}
            end,
            fn x ->
              n = Nx.axis_size(x, 0)
              {Nx.slice(x, [0], [36]), Nx.slice(x, [0], [rem(n - 3, 7) + 1])}
            end
          ] do
        assert_raise ArgumentError, ~r/could not unify/, fn ->
          DarkFlameMaster.Dynamic.build_graph(
            periodic_fn,
            [DarkFlameMaster.dyn({:n}, :f32)],
            device: :cpu
          )
        end
      end

      # 4c) verify_rejected_probes! catches hidden host lower-bound checks (n < 32) even when a
      #     weaker domain guard (slice 20) already rejects the failed lower probe (n = 18)!
      masked_branch_fn = fn x ->
        n = Nx.axis_size(x, 0)
        if n < 32, do: raise(ArgumentError, "requires n >= 32")
        Nx.slice(x, [0], [20])
      end

      assert_raise ArgumentError, ~r/rejected lower probe|requires n >= 32/, fn ->
        DarkFlameMaster.Dynamic.build_graph(
          masked_branch_fn,
          [DarkFlameMaster.dyn({:n}, :f32)],
          device: :cpu
        )
      end

      # 4d) Escalated p_large keeps @probe_large_start when max_probe_val < 65_537, so 3 reduced
      #     QRs {n, 40k/70k/120k} unify cleanly in 1 retry without exhausting retry budget!
      three_qr_fn = fn a, b, c ->
        {qa, ra} = Nx.LinAlg.qr(a)
        {qb, rb} = Nx.LinAlg.qr(b)
        {qc, rc} = Nx.LinAlg.qr(c)
        {qa, ra, qb, rb, qc, rc}
      end

      {g_3qr, _} =
        DarkFlameMaster.Dynamic.build_graph(
          three_qr_fn,
          [
            DarkFlameMaster.dyn({:n, 40_000}, :f32),
            DarkFlameMaster.dyn({:n, 70_000}, :f32),
            DarkFlameMaster.dyn({:n, 120_000}, :f32)
          ],
          device: :cpu
        )

      assert g_3qr.dynamic_dims == [:n]

      # 4e) Constant reshape over %SymDim.Sum{%SymDim.Div} (ceil(n/2) + ceil((131071-n)/2) == 65536)
      sum_div_reshape_fn = fn x ->
        n = Nx.axis_size(x, 0)
        y = Nx.broadcast(1.0, {131_071})
        a = Nx.slice(x, [0], [n], strides: [2])
        b = Nx.slice(y, [0], [131_071 - n], strides: [2])
        Nx.reshape(Nx.concatenate([a, b]), {65_536})
      end

      c_sdr =
        DarkFlameMaster.compile(
          sum_div_reshape_fn,
          [DarkFlameMaster.dyn({:n}, :f32)],
          device: :cpu
        )

      for n <- [10, 11, 100] do
        x = Nx.iota({n}, type: :f32, backend: Nx.BinaryBackend)
        got = c_sdr.(x)
        ref = sum_div_reshape_fn.(x)
        assert Nx.shape(got) == {65_536}
        assert_all_close(got, ref, atol: 1.0e-5)
      end

      # 4f) Attention.key_compress_append with tensor :pos and dynamic :t enforces t <= cap guard
      kca_tensor_pos_fn = fn rk, rc, bc, pos_t ->
        DarkFlameMaster.Attention.key_compress_append(rk, rc, bc, pos_t, compress_ratio: 4)
      end

      c_kca =
        DarkFlameMaster.compile(
          kca_tensor_pos_fn,
          [
            DarkFlameMaster.dyn({1, :t, 32}, :f32),
            Nx.template({1, 16, 32}, :f32),
            Nx.template({1, 16, 32}, :f32),
            Nx.template({}, :s64)
          ],
          device: :cpu
        )

      rc16 = Nx.broadcast(Nx.tensor(0.0, type: :f32, backend: Nx.BinaryBackend), {1, 16, 32})
      bc16 = Nx.broadcast(Nx.tensor(0.0, type: :f32, backend: Nx.BinaryBackend), {1, 16, 32})
      pos0 = Nx.tensor(0, type: :s64, backend: Nx.BinaryBackend)

      rk_ok = Nx.broadcast(Nx.tensor(1.0, type: :f32, backend: Nx.BinaryBackend), {1, 4, 32})
      {rc_g, bc_g} = c_kca.(rk_ok, rc16, bc16, pos0)
      {rc_r, bc_r} = kca_tensor_pos_fn.(rk_ok, rc16, bc16, pos0)
      assert_all_close(rc_g, rc_r, atol: 1.0e-5)
      assert_all_close(bc_g, bc_r, atol: 1.0e-5)

      rk_oob = Nx.broadcast(Nx.tensor(1.0, type: :f32, backend: Nx.BinaryBackend), {1, 17, 32})

      assert_raise ArgumentError, ~r/domain guard failed/, fn ->
        c_kca.(rk_oob, rc16, bc16, pos0)
      end

      # 5) Non-escalated bounded domains & valid strided/div ops MUST compile with zero regression:
      #    (a) bounded positional embedding offset slice pe:{1026, 8}
      pe_offset_fn = fn x ->
        pe = Nx.iota({1026, 8}, type: :f32)
        n = Nx.axis_size(x, 0)
        Nx.add(x, Nx.slice_along_axis(pe, 2, n, axis: 0))
      end

      c_pe =
        DarkFlameMaster.compile(
          pe_offset_fn,
          [DarkFlameMaster.dyn({:n, 8}, :f32)],
          device: :cpu
        )

      for n <- [1, 5, 1024, 1025, 1026] do
        x = Nx.broadcast(Nx.tensor(1.0, type: :f32, backend: Nx.BinaryBackend), {n, 8})
        assert_all_close(c_pe.(x), pe_offset_fn.(x), atol: 1.0e-5)
      end

      assert_raise ArgumentError, ~r/domain guard failed/, fn ->
        c_pe.(Nx.broadcast(Nx.tensor(1.0, type: :f32, backend: Nx.BinaryBackend), {1027, 8}))
      end

      #    (b) non-escalated bounded strided slice (2047 - n, strides: 2)
      bounded_strided_fn = fn x ->
        n = Nx.axis_size(x, 0)
        y = Nx.iota({2048}, type: :f32)
        u = Nx.slice_along_axis(y, 0, n + 1024, axis: 0)
        inner = Nx.slice(y, [0], [2047 - n], strides: [2])
        {u, inner}
      end

      c_bs =
        DarkFlameMaster.compile(
          bounded_strided_fn,
          [DarkFlameMaster.dyn({:n}, :f32)],
          device: :cpu
        )

      for n <- [1, 17, 100] do
        x = Nx.broadcast(Nx.tensor(0.0, type: :f32, backend: Nx.BinaryBackend), {n})
        {ref_u, ref_in} = bounded_strided_fn.(x)
        {got_u, got_in} = c_bs.(x)
        assert_all_close(got_u, ref_u, atol: 1.0e-5)
        assert_all_close(got_in, ref_in, atol: 1.0e-5)
      end

      #    (c) stride-2 window_scatter_max, stride-1 window_sum on ceil_div(2n, 2), and
      #        stride-1 conv with matched symbolic kernel (in = u + 2, ker = u)
      wsm_ok_fn = fn x, src ->
        flat_x = Nx.reshape(x, {:auto})
        Nx.window_scatter_max(flat_x, src, 0.0, {2}, strides: [2])
      end

      c_wsm =
        DarkFlameMaster.compile(
          wsm_ok_fn,
          [DarkFlameMaster.dyn({:n, 2}, :f32), DarkFlameMaster.dyn({:n}, :f32)],
          device: :cpu
        )

      x_wsm = Nx.iota({5, 2}, type: :f32, backend: Nx.BinaryBackend)
      s_wsm = Nx.tensor([1.0, 2.0, 3.0, 4.0, 5.0], type: :f32, backend: Nx.BinaryBackend)
      assert_all_close(c_wsm.(x_wsm, s_wsm), wsm_ok_fn.(x_wsm, s_wsm), atol: 1.0e-5)

      ceil_win_fn = fn x ->
        two_x = Nx.concatenate([x, x])
        sub = Nx.slice(two_x, [0], [Nx.axis_size(two_x, 0)], strides: [2])
        Nx.window_sum(sub, {3}, strides: [1])
      end

      c_cwin =
        DarkFlameMaster.compile(ceil_win_fn, [DarkFlameMaster.dyn({:n}, :f32)], device: :cpu)

      x_cw = Nx.iota({7}, type: :f32, backend: Nx.BinaryBackend)
      assert_all_close(c_cwin.(x_cw), ceil_win_fn.(x_cw), atol: 1.0e-5)

      matched_conv_fn = fn x ->
        padded = Nx.pad(x, 0.0, [{0, 0, 0}, {0, 0, 0}, {1, 1, 0}])
        Nx.conv(padded, x)
      end

      c_mconv =
        DarkFlameMaster.compile(
          matched_conv_fn,
          [DarkFlameMaster.dyn({1, 1, :n}, :f32)],
          device: :cpu
        )

      x_mc = Nx.iota({1, 1, 6}, type: :f32, backend: Nx.BinaryBackend) |> Nx.divide(10.0)
      assert_all_close(c_mconv.(x_mc), matched_conv_fn.(x_mc), atol: 1.0e-4)

      #    (d) constant-probed reshape [] branch verifies output element count == symbolic input size
      reshape_bad_fn = fn x ->
        y = Nx.broadcast(0.0, {256})
        u = Nx.slice_along_axis(y, 0, Nx.axis_size(x, 0), axis: 0)
        sl = Nx.slice(x, [0, 0], [Nx.axis_size(x, 0), 32], strides: [256, 1])
        {u, Nx.reshape(sl, {1, 1, 32})}
      end

      assert_raise ArgumentError,
                   ~r/reshape output element count 32 does not match input element count/,
                   fn ->
                     DarkFlameMaster.Dynamic.build_graph(
                       reshape_bad_fn,
                       [DarkFlameMaster.dyn({:n, 32}, :f32)],
                       device: :cpu
                     )
                   end

      # 6) Attention.qkv_post_ex dynamic compile enforces BOTH t >= 1 AND t <= capacity
      #    (even when :pos is a scalar tensor, matching Metal4Plan encode bounds).
      for use_pos_buf? <- [false, true] do
        qkv_t0_fn = fn q, k, v, kc, vc, pos_t ->
          t_len = Nx.axis_size(q, 1) - 5
          qs = Nx.slice_along_axis(q, 0, t_len, axis: 1)
          ks = Nx.slice_along_axis(k, 0, t_len, axis: 1)
          vs = Nx.slice_along_axis(v, 0, t_len, axis: 1)
          pos_opt = if use_pos_buf?, do: pos_t, else: 0

          DarkFlameMaster.Attention.qkv_post_ex(qs, ks, vs, kc, vc,
            num_heads: 1,
            rotary_dim: 0,
            pos: pos_opt,
            q_norm: false,
            k_norm: false
          )
        end

        {g_qkv_t0, _} =
          DarkFlameMaster.Dynamic.build_graph(
            qkv_t0_fn,
            [
              DarkFlameMaster.dyn({1, :n, 1, 4}, :f32),
              DarkFlameMaster.dyn({1, :n, 1, 4}, :f32),
              DarkFlameMaster.dyn({1, :n, 1, 4}, :f32),
              Nx.template({1, 1, 64, 4}, :f32),
              Nx.template({1, 1, 64, 4}, :f32),
              Nx.template({}, :s64)
            ],
            device: :cpu
          )

        assert guards_ok?.(g_qkv_t0.domain_guards, {6})
        assert guards_ok?.(g_qkv_t0.domain_guards, {69})
        refute guards_ok?.(g_qkv_t0.domain_guards, {5})
        refute guards_ok?.(g_qkv_t0.domain_guards, {70})
      end

      # 7) Unbounded escalated positive controls (slice/top_k of length 34 and slice of length 40_000)
      {g_s34, _} =
        DarkFlameMaster.Dynamic.build_graph(
          fn x -> Nx.slice_along_axis(x, 0, 34, axis: 0) end,
          [DarkFlameMaster.dyn({:n}, :f32)],
          device: :cpu
        )

      assert guards_ok?.(g_s34.domain_guards, {34})
      refute guards_ok?.(g_s34.domain_guards, {33})

      {g_tk34, _} =
        DarkFlameMaster.Dynamic.build_graph(
          fn x -> elem(Nx.top_k(x, k: 34), 0) end,
          [DarkFlameMaster.dyn({:n}, :f32)],
          device: :cpu
        )

      assert guards_ok?.(g_tk34.domain_guards, {34})
      refute guards_ok?.(g_tk34.domain_guards, {33})

      {g_s40k, _} =
        DarkFlameMaster.Dynamic.build_graph(
          fn x -> Nx.slice_along_axis(x, 0, 40_000, axis: 0) end,
          [DarkFlameMaster.dyn({:n}, :f32)],
          device: :cpu
        )

      assert guards_ok?.(g_s40k.domain_guards, {40_000})
      refute guards_ok?.(g_s40k.domain_guards, {39_999})

      # 8) Escalated 3-residue mod-3 coverage, non-escalated near=33 put_slice, 3-QR monotone
      #    {40k,50k,120k}, wide-QR :shape_spec, lower-boundary host div(32,n), cond inactive branch,
      #    and flash_gqa s_q >= 1 guard.
      weighted_mod3_fn = fn x ->
        n = Nx.axis_size(x, 0)
        a = Nx.slice(x, [0], [n], strides: [3])
        b = Nx.slice(Nx.pad(x, 0.0, [{0, 2, 0}]), [0], [n + 2], strides: [3])
        {Nx.slice(x, [0], [25]), Nx.window_sum(Nx.concatenate([a, a, b]), {1})}
      end

      assert_raise ArgumentError, ~r/could not unify/, fn ->
        DarkFlameMaster.Dynamic.build_graph(
          weighted_mod3_fn,
          [DarkFlameMaster.dyn({:n}, :f32)],
          device: :cpu
        )
      end

      {g_ps34, _} =
        DarkFlameMaster.Dynamic.build_graph(
          fn x -> Nx.put_slice(Nx.broadcast(0.0, {34, 31}), [0, 0], x) end,
          [DarkFlameMaster.dyn({:n, 31}, :f32)],
          device: :cpu
        )

      assert guards_ok?.(g_ps34.domain_guards, {34})
      refute guards_ok?.(g_ps34.domain_guards, {35})

      {g_3qr_50k, _} =
        DarkFlameMaster.Dynamic.build_graph(
          three_qr_fn,
          [
            DarkFlameMaster.dyn({:n, 40_000}, :f32),
            DarkFlameMaster.dyn({:n, 50_000}, :f32),
            DarkFlameMaster.dyn({:n, 120_000}, :f32)
          ],
          device: :cpu
        )

      assert g_3qr_50k.dynamic_dims == [:n]

      {g_wqr, _} =
        DarkFlameMaster.Dynamic.build_graph(
          fn x ->
            {m, _} = x.shape
            {q, _r} = Nx.LinAlg.qr(x)
            Nx.add(q, Nx.eye(m))
          end,
          [DarkFlameMaster.dyn({:n, 64}, :f32)],
          device: :cpu
        )

      assert guards_ok?.(g_wqr.domain_guards, {64})
      refute guards_ok?.(g_wqr.domain_guards, {65})

      assert_raise ArgumentError, fn ->
        DarkFlameMaster.Dynamic.build_graph(
          fn x ->
            n = Nx.axis_size(x, 0)
            Nx.add(Nx.slice(x, [0], [32]), div(32, n))
          end,
          [DarkFlameMaster.dyn({:n}, :f32)],
          device: :cpu
        )
      end

      {g_fgqa, _} =
        DarkFlameMaster.Dynamic.build_graph(
          fn q, kc, vc, pos_t ->
            s_q = Nx.axis_size(q, 2) - 5
            qs = Nx.slice_along_axis(q, 0, s_q, axis: 2)
            DarkFlameMaster.Attention.flash_gqa(qs, kc, vc, pos_t, nil, causal: true)
          end,
          [
            DarkFlameMaster.dyn({1, 1, :n, 4}, :f32),
            Nx.template({1, 1, 16, 4}, :f32),
            Nx.template({1, 1, 16, 4}, :f32),
            Nx.template({}, :s64)
          ],
          device: :cpu
        )

      assert guards_ok?.(g_fgqa.domain_guards, {6})
      refute guards_ok?.(g_fgqa.domain_guards, {5})

      {g_tk_dyn_k, _} =
        DarkFlameMaster.Dynamic.build_graph(
          fn x -> Nx.top_k(x, k: elem(x.shape, 0)) end,
          [DarkFlameMaster.dyn({:n}, :f32)],
          device: :gpu
        )

      assert g_tk_dyn_k.dynamic_dims == [:n]

      assert_raise ArgumentError, ~r/top_k_max_k/, fn ->
        DarkFlameMaster.Dynamic.Opts.normalize_opts!([device: :gpu, top_k_max_k: 64],
          allow_nx_opts?: true
        )
      end

      expr_tk33 =
        Nx.Defn.debug_expr_apply(fn x -> Nx.top_k(x, k: 33) end, [Nx.template({64}, :f32)])

      dag_tk33 = DarkFlameMaster.Graph.lower_dag(expr_tk33, device: :gpu, top_k_max_k: 64)
      refute Enum.any?(Map.values(dag_tk33.nodes), &(&1.op == :top_k))
    end
  end
end
