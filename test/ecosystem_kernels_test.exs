defmodule DarkFlameMaster.EcosystemKernelsTest do
  use DarkFlameMaster.Case, async: false

  alias DarkFlameMaster.{Backend, Codegen, Dynamic, Graph, Toolchain}

  describe "standalone pure-libc CPU AOT for fft, eigh, and svd" do
    test "all 9 fft, ifft, eigh, and svd variants compile as standalone zero-runtime shared libraries with exact parity" do
      variants = [
        {"fft_pow2", fn x -> Nx.fft(x, length: 256) end, Nx.template({256}, :f32)},
        {"fft_bluestein_1d", fn x -> Nx.fft(x, length: 400) end, Nx.template({400}, :f32)},
        {"fft_bluestein_batched", fn x -> Nx.fft(x, length: 400) end,
         Nx.template({16, 400}, :f32)},
        {"ifft_pow2", fn x -> Nx.ifft(x, length: 256) end, Nx.template({256}, :c64)},
        {"eigh_f32", &Nx.LinAlg.eigh/1, Nx.template({8, 8}, :f32)},
        {"eigh_f64", &Nx.LinAlg.eigh/1, Nx.template({8, 8}, :f64)},
        {"eigh_c64", &Nx.LinAlg.eigh/1, Nx.template({8, 8}, :c64)},
        {"svd_thin", fn x -> Nx.LinAlg.svd(x, full_matrices?: false) end,
         Nx.template({16, 8}, :f32)},
        {"svd_full", fn x -> Nx.LinAlg.svd(x, full_matrices?: true) end,
         Nx.template({16, 8}, :f32)}
      ]

      for {label, fun, tmpl} <- variants do
        expr = Nx.Defn.debug_expr_apply(fun, [tmpl])
        graph = Graph.from_expr(expr, device: :cpu)
        source = Codegen.CPU.generate(graph)

        assert source =~ "_DfmCpuBuf[", "#{label} did not emit _DfmCpuBuf"
        refute source =~ "List[", "#{label} still emits List["

        {:ok, build} = Toolchain.compile_shared_lib(source, device: :cpu)

        assert Toolchain.standalone_shared_lib?(build.path),
               "#{label} is not a standalone pure-libc shared library: #{build.path}"

        if :os.type() == {:unix, :darwin} do
          {otool_out, 0} = System.cmd("otool", ["-L", build.path])

          deps =
            otool_out
            |> String.split("\n")
            |> Enum.drop(2)
            |> Enum.map(&String.trim/1)
            |> Enum.reject(&(&1 == ""))

          assert Enum.all?(deps, &String.starts_with?(&1, "/usr/lib/libSystem.B.dylib")),
                 "#{label} has unexpected macOS dylib deps: #{inspect(deps)}"
        end
      end

      # Verify numerical execution parity on CPU for representative inputs across all families
      key = Nx.Random.key(101)
      {x256, key} = Nx.Random.uniform(key, shape: {256}, type: :f32)
      {x400, key} = Nx.Random.uniform(key, shape: {101, 400}, type: :f32)
      {xc_re, key} = Nx.Random.uniform(key, shape: {256}, type: :f32)
      {xc_im, key} = Nx.Random.uniform(key, shape: {256}, type: :f32)
      xc256 = Nx.complex(xc_re, xc_im)

      assert_dfm_matches_evaluator(fn x -> Nx.fft(x, length: 256) end, [x256],
        targets: [:cpu],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )

      assert_dfm_matches_evaluator(fn x -> Nx.fft(x, length: 400) end, [x400],
        targets: [:cpu],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )

      assert_dfm_matches_evaluator(fn x -> Nx.ifft(x, length: 256) end, [xc256],
        targets: [:cpu],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )

      # Real f32, f64, and complex Hermitian c64 eigh
      {m_raw, key} = Nx.Random.uniform(key, shape: {8, 8}, type: :f32)
      sym32 = Nx.add(m_raw, Nx.transpose(m_raw))
      sym64 = Nx.as_type(sym32, :f64)

      for {mat, tol} <- [{sym32, 1.0e-4}, {sym64, 1.0e-11}] do
        {ref_w, _} = eval_reference(&Nx.LinAlg.eigh/1, [mat])

        {w, v} =
          Nx.Defn.jit_apply(&Nx.LinAlg.eigh/1, [mat], compiler: DarkFlameMaster, device: :cpu)

        assert_all_close(w, ref_w, atol: tol, rtol: tol)
        recon = Nx.dot(Nx.multiply(v, Nx.new_axis(w, -2)), Nx.transpose(v))
        assert_all_close(recon, mat, atol: tol, rtol: tol)
      end

      {hr, key} = Nx.Random.uniform(key, shape: {6, 6}, type: :f32)
      {hi, key} = Nx.Random.uniform(key, shape: {6, 6}, type: :f32)
      herm = Nx.complex(Nx.add(hr, Nx.transpose(hr)), Nx.subtract(hi, Nx.transpose(hi)))
      {ref_hw, _} = eval_reference(&Nx.LinAlg.eigh/1, [herm])

      {hw, hv} =
        Nx.Defn.jit_apply(&Nx.LinAlg.eigh/1, [herm], compiler: DarkFlameMaster, device: :cpu)

      assert_all_close(hw, ref_hw, atol: 1.0e-4, rtol: 1.0e-4)
      h_recon = Nx.dot(Nx.multiply(hv, Nx.new_axis(hw, -2)), Nx.LinAlg.adjoint(hv))
      assert_all_close(h_recon, herm, atol: 1.0e-4, rtol: 1.0e-4)

      # SVD thin and full reconstruction
      {svd_in, _key} = Nx.Random.uniform(key, shape: {16, 8}, type: :f32)

      for full? <- [false, true] do
        fun = fn x -> Nx.LinAlg.svd(x, full_matrices?: full?) end
        {_ru, ref_s, _rvt} = eval_reference(fun, [svd_in])
        {u, s, vt} = Nx.Defn.jit_apply(fun, [svd_in], compiler: DarkFlameMaster, device: :cpu)
        assert_all_close(s, ref_s, atol: 1.0e-3, rtol: 1.0e-3)
        u_thin = Nx.slice_along_axis(u, 0, 8, axis: -1)
        vt_thin = Nx.slice_along_axis(vt, 0, 8, axis: -2)
        recon = Nx.dot(Nx.multiply(u_thin, Nx.new_axis(s, -2)), vt_thin)
        assert_all_close(recon, svd_in, atol: 1.0e-3, rtol: 1.0e-3)
      end
    end

    test "parallel CPU FFT hoists Bluestein prep and handles multi-axis and dynamic outer batches" do
      expr =
        Nx.Defn.debug_expr_apply(
          fn x -> Nx.fft(x, length: 400) end,
          [Nx.template({101, 400}, :f32)]
        )

      source = expr |> Graph.from_expr(device: :cpu) |> Codegen.CPU.generate()
      assert source =~ "_dfm_cpu_par_range("
      assert source =~ "_dfm_cpu_fft_bluestein_prep("

      # Non-last axis batched Bluestein FFT + IFFT roundtrip
      key = Nx.Random.key(202)
      {x3d, _key} = Nx.Random.uniform(key, shape: {12, 100, 3}, type: :f32)

      assert_dfm_matches_evaluator(
        fn x ->
          f = Nx.fft(x, axis: 1, length: 100)
          Nx.ifft(f, axis: 1, length: 100)
        end,
        [x3d],
        targets: [:cpu],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )

      # Dynamic outer frame count crossing sequential (<8) and parallel (>=8) threshold
      dyn =
        Dynamic.compile(
          fn x -> Nx.fft(x, length: 100) end,
          [DarkFlameMaster.dyn({:frames, 100}, :f32)],
          device: :cpu
        )

      for frames <- [1, 4, 16] do
        {inp, _} = Nx.Random.uniform(Nx.Random.key(frames + 7), shape: {frames, 100}, type: :f32)
        ref = eval_reference(fn x -> Nx.fft(x, length: 100) end, [inp])
        got = dyn.(inp)
        assert_all_close(got, ref, atol: 1.0e-4, rtol: 1.0e-4)
      end
    end
  end

  describe "parallel GPU atomic c64 indexed_add" do
    test "GPU codegen emits dual Float32 Atomic.fetch_add over parallel update threads for c64" do
      expr =
        Nx.Defn.debug_expr_apply(
          fn t, idx, u -> Nx.indexed_add(t, idx, u) end,
          [Nx.template({1024}, :c64), Nx.template({2048, 1}, :s32), Nx.template({2048}, :c64)]
        )

      source = expr |> Graph.from_expr(device: :gpu) |> Codegen.GPU.generate()
      assert source =~ "from std.atomic import Atomic"
      assert source =~ "Atomic.fetch_add(b_out.unsafe_offset(_dst * 2), _uv.re)"
      assert source =~ "Atomic.fetch_add(b_out.unsafe_offset(_dst * 2 + 1), _uv.im)"
    end

    test "overlap_and_add, heavy duplicate-index contention, 2D slice scatter, and OOB indices match evaluator" do
      # 1. STFT/ISTFT-style overlap_and_add (128 frames x 256, hop=128 -> 16512)
      target_1d = Nx.broadcast(Nx.tensor(Complex.new(0.25, -0.5), type: :c64), {16_512})
      idx_list = for f <- 0..127, k <- 0..255, do: [f * 128 + k]
      idx_1d = Nx.tensor(idx_list, type: :s32)
      key = Nx.Random.key(303)
      {ur, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {32_768}, type: :f32)
      {ui, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {32_768}, type: :f32)
      upd_1d = Nx.complex(ur, ui)

      assert_dfm_matches_evaluator(
        fn t, i, u -> Nx.indexed_add(t, i, u) end,
        [target_1d, idx_1d, upd_1d],
        atol: 1.0e-5,
        rtol: 1.0e-5
      )

      # 2. Heavy concurrent contention: 1024 updates into 8 buckets
      target_hot = Nx.broadcast(Nx.tensor(Complex.new(1.0, -2.0), type: :c64), {8})
      idx_hot = Nx.tensor(for(i <- 0..1023, do: [rem(i * 5, 8)]), type: :s32)
      {hr, key} = Nx.Random.uniform(key, -0.5, 0.5, shape: {1024}, type: :f32)
      {hi, key} = Nx.Random.uniform(key, -0.5, 0.5, shape: {1024}, type: :f32)
      upd_hot = Nx.complex(hr, hi)

      assert_dfm_matches_evaluator(
        fn t, i, u -> Nx.indexed_add(t, i, u) end,
        [target_hot, idx_hot, upd_hot],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )

      # 3. 2D slice scatter (slice_elems > 1) + OOB indices (ignored)
      {tr, key} = Nx.Random.uniform(key, shape: {8, 6}, type: :f32)
      {ti, key} = Nx.Random.uniform(key, shape: {8, 6}, type: :f32)
      target_2d = Nx.complex(tr, ti)
      idx_2d = Nx.tensor([[0], [3], [3], [7], [0], [5]], type: :s32)
      {u2r, key} = Nx.Random.uniform(key, shape: {6, 6}, type: :f32)
      {u2i, _key} = Nx.Random.uniform(key, shape: {6, 6}, type: :f32)
      upd_2d = Nx.complex(u2r, u2i)

      assert_dfm_matches_evaluator(
        fn t, i, u -> Nx.indexed_add(t, i, u) end,
        [target_2d, idx_2d, upd_2d],
        atol: 1.0e-5,
        rtol: 1.0e-5
      )
    end

    @tag :gpu
    test "donated GPU c64 indexed_add updates in-place with exact parity" do
      target = Nx.broadcast(Nx.tensor(Complex.new(0.5, 0.25), type: :c64), {256})
      idx = Nx.tensor(for(i <- 0..511, do: [rem(i, 256)]), type: :s32)
      key = Nx.Random.key(404)
      {ur, key} = Nx.Random.uniform(key, shape: {512}, type: :f32)
      {ui, _} = Nx.Random.uniform(key, shape: {512}, type: :f32)
      upd = Nx.complex(ur, ui)

      fun = fn t, i, u -> Nx.indexed_add(t, i, u) end
      ref = eval_reference(fun, [target, idx, upd])

      dev_t = Nx.backend_transfer(target, {Backend, device: :gpu})
      dev_i = Nx.backend_transfer(idx, {Backend, device: :gpu})
      dev_u = Nx.backend_transfer(upd, {Backend, device: :gpu})

      jit_fn = Nx.Defn.jit(fun, compiler: DarkFlameMaster, device: :gpu)
      got = jit_fn.(Nx.donatable(dev_t), dev_i, dev_u) |> Nx.backend_transfer(Nx.BinaryBackend)
      assert_all_close(got, ref, atol: 1.0e-5, rtol: 1.0e-5)
    end
  end

  describe "general Nx.dot rank-flattening, transpose absorption, and parallel CPU fallback" do
    test "codegen routes rank-2 transpose combos and rank-3 resize contractions to hardware GEMM and parallelizes CPU general dot" do
      # Rank-2 A^T @ B and A^T @ B^T emit matmul on CPU and GPU
      for {c1, c2, rhs_shape} <- [{[0], [0], {64, 16}}, {[0], [1], {16, 64}}] do
        expr =
          Nx.Defn.debug_expr_apply(
            fn a, b -> Nx.dot(a, c1, b, c2) end,
            [Nx.template({64, 32}, :f32), Nx.template(rhs_shape, :f32)]
          )

        cpu_src = expr |> Graph.from_expr(device: :cpu) |> Codegen.CPU.generate()
        gpu_src = expr |> Graph.from_expr(device: :gpu) |> Codegen.GPU.generate()

        assert cpu_src =~ "matmul"
        refute cpu_src =~ "General dot contraction"
        assert gpu_src =~ "matmul"
      end

      # Rank-3 resize contractions: axis 0 and axis 1
      resize_expr =
        Nx.Defn.debug_expr_apply(
          fn img, wh, ww ->
            t1 = Nx.dot(img, [0], wh, [1]) |> Nx.transpose(axes: [2, 0, 1])
            Nx.dot(t1, [1], ww, [1]) |> Nx.transpose(axes: [0, 2, 1])
          end,
          [
            Nx.template({720, 1280, 3}, :f32),
            Nx.template({224, 720}, :f32),
            Nx.template({224, 1280}, :f32)
          ]
        )

      cpu_resize = resize_expr |> Graph.from_expr(device: :cpu) |> Codegen.CPU.generate()
      gpu_resize = resize_expr |> Graph.from_expr(device: :gpu) |> Codegen.GPU.generate()

      assert cpu_resize =~ "matmul"
      assert cpu_resize =~ "_dfm_cpu_transpose_3d["
      refute cpu_resize =~ "General dot contraction"
      assert gpu_resize =~ "matmul"
      assert gpu_resize =~ "_dfm_gpu_transpose_skinny["

      # Exotic non-contiguous contraction uses parallel CPU general dot
      exotic_expr =
        Nx.Defn.debug_expr_apply(
          fn a, b -> Nx.dot(a, [0, 2], b, [0, 2]) end,
          [Nx.template({8, 16, 8, 4}, :f32), Nx.template({8, 16, 8}, :f32)]
        )

      cpu_exotic = exotic_expr |> Graph.from_expr(device: :cpu) |> Codegen.CPU.generate()
      assert cpu_exotic =~ "Parallel general dot contraction"
      assert cpu_exotic =~ "_dfm_cpu_par_range("
    end

    test "all 4 rank-2 transpose combos including X^T @ dY and N<K vs K<=N match evaluator in f32 and f64" do
      for {fun, [lhs, rhs]} <- rank2_dot_cases() do
        # f32 on CPU & GPU (with strict IEEE f32 check on GPU too)
        ref = eval_reference(fun, [lhs, rhs])

        for target <- default_targets() do
          opts =
            if target == :gpu,
              do: [compiler: DarkFlameMaster, device: :gpu, allow_tf32: false],
              else: [compiler: DarkFlameMaster, device: :cpu]

          got = Nx.Defn.jit_apply(fun, [lhs, rhs], opts)
          assert_all_close(got, ref, atol: 1.0e-4, rtol: 1.0e-4)
        end

        # f64 on CPU
        assert_dfm_matches_evaluator(fun, [Nx.as_type(lhs, :f64), Nx.as_type(rhs, :f64)],
          targets: [:cpu],
          atol: 1.0e-11,
          rtol: 1.0e-11
        )
      end
    end

    test "all 4 rank-2 transpose combos including X^T @ dY and N<K vs K<=N match evaluator in f16 and bf16" do
      for {fun, [lhs, rhs]} <- rank2_dot_cases() do
        for dt <- [:f16, :bf16] do
          assert_dfm_matches_evaluator(fun, [Nx.as_type(lhs, dt), Nx.as_type(rhs, dt)],
            atol: 5.0e-2,
            rtol: 5.0e-2
          )
        end
      end
    end

    defp rank2_dot_cases do
      key = Nx.Random.key(505)
      {a, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {32, 48}, type: :f32)
      {b, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {48, 20}, type: :f32)
      {at, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {48, 32}, type: :f32)
      {bt_small, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {20, 48}, type: :f32)
      {bt_large, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {64, 48}, type: :f32)

      # LogisticRegression-shaped X^T @ dY
      {x_lr, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {256, 16}, type: :f32)
      {dy_lr, _key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {256, 4}, type: :f32)

      [
        {fn x, y -> Nx.dot(x, [1], y, [0]) end, [a, b]},
        {fn x, y -> Nx.dot(x, [1], y, [1]) end, [a, bt_small]},
        {fn x, y -> Nx.dot(x, [0], y, [0]) end, [at, b]},
        {fn x, y -> Nx.dot(x, [0], y, [1]) end, [at, bt_small]},
        {fn x, y -> Nx.dot(x, [0], y, [1]) end, [at, bt_large]},
        {fn x, y -> Nx.dot(x, [0], y, [0]) end, [x_lr, dy_lr]}
      ]
    end

    test "rank-3 resize contractions (HWC, CHW, NHWC, swapped operand order) match evaluator" do
      key = Nx.Random.key(606)
      {img_hwc, key} = Nx.Random.uniform(key, shape: {64, 96, 3}, type: :f32)
      {img_chw, key} = Nx.Random.uniform(key, shape: {3, 64, 96}, type: :f32)
      {img_nhwc, key} = Nx.Random.uniform(key, shape: {4, 32, 48, 3}, type: :f32)
      {wh_raw, key} = Nx.Random.uniform(key, shape: {24, 64}, type: :f32)
      wh = Nx.divide(wh_raw, Nx.sum(wh_raw, axes: [1], keep_axes: true))
      {ww_raw, key} = Nx.Random.uniform(key, shape: {24, 96}, type: :f32)
      ww = Nx.divide(ww_raw, Nx.sum(ww_raw, axes: [1], keep_axes: true))
      {wh_b, key} = Nx.Random.uniform(key, shape: {16, 32}, type: :f32)
      wh_b = Nx.divide(wh_b, Nx.sum(wh_b, axes: [1], keep_axes: true))
      {ww_b, _key} = Nx.Random.uniform(key, shape: {16, 48}, type: :f32)
      ww_b = Nx.divide(ww_b, Nx.sum(ww_b, axes: [1], keep_axes: true))

      hwc_fn = fn img, w_h, w_w ->
        t1 = Nx.dot(img, [0], w_h, [1]) |> Nx.transpose(axes: [2, 0, 1])
        Nx.dot(t1, [1], w_w, [1]) |> Nx.transpose(axes: [0, 2, 1])
      end

      hwc_swapped_fn = fn img, w_h, w_w ->
        t1 = Nx.dot(w_h, [1], img, [0])
        Nx.dot(w_w, [1], t1, [1]) |> Nx.transpose(axes: [1, 0, 2])
      end

      chw_fn = fn img, w_h, w_w ->
        t1 = Nx.dot(img, [1], w_h, [1]) |> Nx.transpose(axes: [0, 2, 1])
        Nx.dot(t1, [2], w_w, [1])
      end

      nhwc_fn = fn img, w_h, w_w ->
        t1 = Nx.dot(img, [1], w_h, [1]) |> Nx.transpose(axes: [0, 3, 1, 2])
        Nx.dot(t1, [2], w_w, [1]) |> Nx.transpose(axes: [0, 1, 3, 2])
      end

      for {fun, args} <- [
            {hwc_fn, [img_hwc, wh, ww]},
            {hwc_swapped_fn, [img_hwc, wh, ww]},
            {chw_fn, [img_chw, wh, ww]},
            {nhwc_fn, [img_nhwc, wh_b, ww_b]}
          ] do
        ref = eval_reference(fun, args)

        for target <- default_targets() do
          opts =
            if target == :gpu,
              do: [compiler: DarkFlameMaster, device: :gpu, allow_tf32: false],
              else: [compiler: DarkFlameMaster, device: :cpu]

          got = Nx.Defn.jit_apply(fun, args, opts)
          assert_all_close(got, ref, atol: 1.0e-5, rtol: 1.0e-5)
        end
      end
    end

    test "batched transposed contractions, multi-axis contractions, zero-K, vector products, and exotic non-GEMM contractions match evaluator" do
      key = Nx.Random.key(707)

      # 1. Batched A^T @ B and A^T @ B^T
      {ba, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {4, 24, 16}, type: :f32)
      {bb, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {4, 24, 12}, type: :f32)
      {bbt, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {4, 12, 24}, type: :f32)

      assert_dfm_matches_evaluator(
        fn x, y -> Nx.dot(x, [1], [0], y, [1], [0]) end,
        [ba, bb],
        atol: 5.0e-3,
        rtol: 5.0e-3
      )

      assert_dfm_matches_evaluator(
        fn x, y -> Nx.dot(x, [1], [0], y, [2], [0]) end,
        [ba, bbt],
        atol: 5.0e-3,
        rtol: 5.0e-3
      )

      # 2. Multi-axis contiguous rank-4 contraction
      {m4a, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {4, 5, 6, 3}, type: :f32)
      {m4b, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {6, 3, 7}, type: :f32)

      assert_dfm_matches_evaluator(
        fn x, y -> Nx.dot(x, [2, 3], y, [0, 1]) end,
        [m4a, m4b],
        atol: 5.0e-3,
        rtol: 5.0e-3
      )

      # 3. Matrix-vector A^T @ v (zero-transpose swap_ab?) and 1D inner product
      {mv_a, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {32, 16}, type: :f32)
      {mv_v, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {32}, type: :f32)
      {v2, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {32}, type: :f32)

      assert_dfm_matches_evaluator(fn x, y -> Nx.dot(x, [0], y, [0]) end, [mv_a, mv_v],
        atol: 5.0e-3,
        rtol: 5.0e-3
      )

      assert_dfm_matches_evaluator(fn x, y -> Nx.dot(x, [0], y, [0]) end, [mv_v, v2],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )

      # 4. Zero-K contractions produce exact zeros
      z_lhs = Nx.tensor([], type: :f32) |> Nx.reshape({0, 8})
      z_rhs = Nx.tensor([], type: :f32) |> Nx.reshape({0, 6})

      assert_dfm_matches_evaluator(fn x, y -> Nx.dot(x, [0], y, [0]) end, [z_lhs, z_rhs],
        atol: 0.0,
        rtol: 0.0
      )

      # 5. Exotic non-GEMM contractions (non-contiguous K, reversed K, non-leading batch)
      # Large enough to exercise parallel DfmCpuPool emit_general_dot on CPU
      {ex_a, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {8, 16, 8, 4}, type: :f32)
      {ex_b, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {8, 16, 8}, type: :f32)

      assert_dfm_matches_evaluator(
        fn x, y -> Nx.dot(x, [0, 2], y, [0, 2]) end,
        [ex_a, ex_b],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )

      {rev_a, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {12, 6, 8}, type: :f32)
      {rev_b, _key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {8, 6, 10}, type: :f32)

      assert_dfm_matches_evaluator(
        fn x, y -> Nx.dot(x, [2, 1], y, [0, 1]) end,
        [rev_a, rev_b],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )

      # Integer rank-3 contraction also exercises parallel CPU general dot
      int_a = Nx.iota({16, 8, 8}, type: :s32) |> Nx.remainder(7)
      int_b = Nx.iota({12, 8}, type: :s32) |> Nx.remainder(5)

      assert_dfm_matches_evaluator(
        fn x, y -> Nx.dot(x, [1], y, [1]) end,
        [int_a, int_b]
      )
    end

    test "dynamic symbolic shapes work for transposed A^T @ B and rank-3 contractions" do
      for target <- default_targets() do
        dyn_xt =
          Dynamic.compile(
            fn x, dy -> Nx.dot(x, [0], dy, [0]) end,
            [DarkFlameMaster.dyn({:n, 16}, :f32), DarkFlameMaster.dyn({:n, 4}, :f32)],
            device: target
          )

        dyn_r3 =
          Dynamic.compile(
            fn img, w -> Nx.dot(img, [1], w, [1]) end,
            [DarkFlameMaster.dyn({:h, 32, 3}, :f32), Nx.template({16, 32}, :f32)],
            device: target
          )

        for n <- [1, 17, 64] do
          key = Nx.Random.key(800 + n)
          {x, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {n, 16}, type: :f32)
          {dy, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {n, 4}, type: :f32)
          ref_xt = eval_reference(fn a, b -> Nx.dot(a, [0], b, [0]) end, [x, dy])
          got_xt = dyn_xt.(x, dy)
          assert_all_close(got_xt, ref_xt, atol: 5.0e-3, rtol: 5.0e-3)

          {img, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {n, 32, 3}, type: :f32)
          {w, _key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {16, 32}, type: :f32)
          ref_r3 = eval_reference(fn a, b -> Nx.dot(a, [1], b, [1]) end, [img, w])
          got_r3 = dyn_r3.(img, w)
          assert_all_close(got_r3, ref_r3, atol: 5.0e-3, rtol: 5.0e-3)
        end
      end
    end

    @tag :gpu
    test "repeated 3D-by-2D bf16 and strict-f32 GEMMs deduplicate host launches without DeviceBuffer locals" do
      for {dtype, opts, tol} <- [
            {:f32, [allow_tf32: false], 1.0e-4},
            {:bf16, [], 5.0e-2}
          ] do
        key = Nx.Random.key(910)
        {x, key} = Nx.Random.normal(key, 0.0, 0.2, shape: {1, 32, 64}, type: dtype)
        {w1, key} = Nx.Random.normal(key, 0.0, 0.1, shape: {64, 64}, type: dtype)
        {w2, _key} = Nx.Random.normal(key, 0.0, 0.1, shape: {64, 64}, type: dtype)

        fun = fn a, b, c -> Nx.dot(Nx.dot(a, [2], b, [0]), [2], c, [0]) end
        gpu_opts = Keyword.merge([device: :gpu], opts)
        mojo_src = DarkFlameMaster.to_mojo(fun, [x, w1, w2], gpu_opts)

        assert length(Regex.scan(~r/^def _gpu_dispatch_dedup_/m, mojo_src)) == 1
        refute mojo_src =~ ~r/var d_\d+ = DeviceBuffer/

        ref = eval_reference(fun, [x, w1, w2])
        got = Nx.Defn.jit(fun, Keyword.merge([compiler: DarkFlameMaster], gpu_opts)).(x, w1, w2)
        assert_all_close(got, ref, atol: tol, rtol: tol)
      end
    end
  end
end
