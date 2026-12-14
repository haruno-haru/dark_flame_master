defmodule DarkFlameMaster.NxOpsConformanceTest do
  use DarkFlameMaster.Case, async: true

  import Nx.Defn

  defmodule ControlFlowKernels do
    import Nx.Defn

    defn multi_cond(x) do
      cond do
        Nx.all(x > 0) -> {x * 2.0, x + 1.0}
        Nx.any(x < -5.0) -> {x * -1.0, x - 1.0}
        true -> {x, Nx.negate(x)}
      end
    end

    defn while_with_nested_cond(x) do
      {acc, _i, _x} =
        while {acc = Nx.tensor(0.0), i = 0, x}, i < 6 do
          v = if rem(i, 2) == 0, do: x[i], else: -x[i]
          {acc + v, i + 1, x}
        end

      acc
    end

    defn nested_while_sum(mat) do
      {total, _r, _m} =
        while {total = Nx.tensor(0.0), r = 0, mat}, r < 3 do
          {row_sum, _c, _r2, _m2} =
            while {row_sum = Nx.tensor(0.0), c = 0, r, mat}, c < 4 do
              {row_sum + mat[r][c], c + 1, r, mat}
            end

          {total + row_sum, r + 1, mat}
        end

      total
    end
  end

  describe "elementwise unary math, predicates, and NaN/Inf/round semantics" do
    test "all transcendental, hyperbolic, inverse, erf, round, sign, and predicate ops (f32 CPU & GPU)" do
      x = Nx.tensor([-0.8, -0.5, -0.1, 0.0, 0.1, 0.5, 0.8, 0.95], type: :f32)
      y = Nx.tensor([1.05, 1.5, 2.0, 3.0, 4.5, 1.2, 2.5, 5.0], type: :f32)
      nf = Nx.tensor([:nan, :infinity, :neg_infinity, -0.0, 0.0, -2.5, 2.5, 3.5], type: :f32)

      edge_round =
        Nx.tensor([-1.5, -0.5, -0.49999997, 0.49999997, 0.5, 1.5, 2.5, -2.5], type: :f32)

      assert_dfm_matches_evaluator(
        fn x, y, nf, er ->
          {
            Nx.negate(x),
            Nx.abs(x),
            Nx.exp(x),
            Nx.expm1(x),
            Nx.log(y),
            Nx.log1p(x),
            Nx.sqrt(y),
            Nx.rsqrt(y),
            Nx.cbrt(x),
            Nx.sin(x),
            Nx.cos(x),
            Nx.tan(x),
            Nx.asin(x),
            Nx.acos(x),
            Nx.atan(x),
            Nx.sinh(x),
            Nx.cosh(x),
            Nx.tanh(x),
            Nx.asinh(x),
            Nx.acosh(y),
            Nx.atanh(x),
            Nx.sigmoid(x),
            Nx.erf(x),
            Nx.erfc(x),
            Nx.erf_inv(x),
            Nx.ceil(nf),
            Nx.floor(nf),
            Nx.round(nf),
            Nx.round(er),
            Nx.sign(nf),
            Nx.is_nan(nf),
            Nx.is_infinity(nf)
          }
        end,
        [x, y, nf, edge_round],
        atol: 1.0e-5,
        rtol: 1.0e-5
      )
    end

    test "f64 full unary/binary math including erf_inv on CPU" do
      x = Nx.tensor([-0.9, -0.5, 0.0, 0.1, 0.5, 0.9], type: :f64)
      y = Nx.tensor([1.1, 1.5, 2.0, 3.0, 4.0, 5.0], type: :f64)

      assert_dfm_matches_evaluator(
        fn x, y ->
          {
            Nx.asin(x),
            Nx.acos(x),
            Nx.atan(x),
            Nx.asinh(x),
            Nx.acosh(y),
            Nx.atanh(x),
            Nx.atan2(x, y),
            Nx.erfc(x),
            Nx.round(Nx.tensor([-2.5, -0.5, 0.5, 2.5, 3.5, :nan], type: :f64))
          }
        end,
        [x, y],
        targets: [:cpu],
        atol: 1.0e-12,
        rtol: 1.0e-12
      )

      # Verify erf_inv(erf(x)) == x to full f64 precision (Nx.BinaryBackend uses single-precision approximation)
      erf_inv_out = Nx.Defn.jit_apply(&Nx.erf_inv/1, [x], compiler: DarkFlameMaster, target: :cpu)

      roundtrip =
        Nx.Defn.jit_apply(&Nx.erf/1, [erf_inv_out], compiler: DarkFlameMaster, target: :cpu)

      assert_all_close(roundtrip, x, atol: 1.0e-13, rtol: 1.0e-13)
    end

    test "f16 and bf16 arithmetic and transcendental ops on CPU and GPU" do
      h = Nx.tensor([-1.5, -0.5, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0], type: :f16)
      bf = Nx.tensor([-1.5, -0.5, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0], type: :bf16)

      assert_dfm_matches_evaluator(
        fn h, bf ->
          {
            Nx.add(Nx.sin(h), Nx.exp(Nx.multiply(h, 0.25))),
            Nx.add(Nx.sin(bf), Nx.exp(Nx.multiply(bf, 0.25))),
            Nx.as_type(h, :f32),
            Nx.as_type(bf, :f32),
            Nx.bitcast(h, :u16),
            Nx.bitcast(bf, :u16)
          }
        end,
        [h, bf],
        atol: 2.0e-2,
        rtol: 2.0e-2
      )
    end
  end

  describe "binary arithmetic, bitwise, shifts, bitcast, and NaN propagation" do
    test "signed integer quotient, remainder, bitwise, shifts, clz, pop_count, bitcast (CPU & GPU)" do
      a = Nx.tensor([-7, 7, -7, 7, 0, 1, -1, 256], type: :s32)
      b = Nx.tensor([2, -2, -2, 2, 1, 3, 2, 1], type: :s32)
      sh = Nx.tensor([1, 2, 0, 3, 1, 2, 4, 2], type: :s32)
      u = Nx.tensor([0, 1, 15, 248, 255, 128, 64, 3], type: :u8)
      us = Nx.tensor([1, 2, 1, 3, 4, 1, 2, 0], type: :u8)

      assert_dfm_matches_evaluator(
        fn a, b, sh, u, us ->
          {
            Nx.quotient(a, b),
            Nx.remainder(a, b),
            Nx.bitwise_not(a),
            Nx.bitwise_and(a, b),
            Nx.bitwise_or(a, b),
            Nx.bitwise_xor(a, b),
            Nx.left_shift(a, sh),
            Nx.right_shift(a, sh),
            Nx.count_leading_zeros(a),
            Nx.population_count(a),
            Nx.bitcast(a, :f32),
            Nx.bitcast(a, :u32),
            Nx.is_nan(a),
            Nx.is_infinity(a),
            Nx.sign(u),
            Nx.bitwise_not(u),
            Nx.right_shift(u, us),
            Nx.left_shift(u, us),
            Nx.count_leading_zeros(u),
            Nx.population_count(u)
          }
        end,
        [a, b, sh, u, us]
      )
    end

    test "float remainder, atan2, NaN-propagating max/min, comparisons, select, clip (CPU & GPU)" do
      a = Nx.tensor([-7.0, 7.0, -7.0, 7.0, :nan, 1.0, -2.5, 3.5], type: :f32)
      b = Nx.tensor([2.0, -2.0, -2.0, 2.0, 1.0, :nan, 1.5, -1.5], type: :f32)
      fa = Nx.tensor([-7.0, 7.0, -7.0, 7.0, 3.0, -3.0, 5.5, -5.5], type: :f32)
      fb = Nx.tensor([2.0, -2.0, -2.0, 2.0, 4.0, -4.0, 2.5, 2.5], type: :f32)

      assert_dfm_matches_evaluator(
        fn a, b, fa, fb ->
          {
            Nx.remainder(fa, fb),
            Nx.atan2(fa, fb),
            Nx.max(a, b),
            Nx.min(a, b),
            Nx.equal(a, b),
            Nx.not_equal(a, b),
            Nx.greater(a, b),
            Nx.less(a, b),
            Nx.clip(fa, -3.0, 4.0),
            Nx.select(Nx.greater(fa, 0.0), fa, fb)
          }
        end,
        [a, b, fa, fb]
      )
    end
  end

  describe "reductions, argmax/argmin, and custom reduce" do
    test "all, any, sum, product, reduce_max, reduce_min (with NaN), argmax, argmin, custom reduce" do
      m = Nx.tensor([[1.0, 3.0, 3.0, 0.0], [2.0, -1.0, -1.0, 4.0]], type: :f32)
      mn = Nx.tensor([1.0, :nan, 3.0, :nan], type: :f32)

      assert_dfm_matches_evaluator(
        fn m, mn ->
          {
            Nx.all(m),
            Nx.all(m, axes: [1]),
            Nx.any(m, axes: [0], keep_axes: true),
            Nx.all(mn),
            Nx.any(mn),
            Nx.sum(m, axes: [1]),
            Nx.product(Nx.add(m, 2.0), axes: [0]),
            Nx.reduce_max(mn),
            Nx.reduce_min(mn),
            Nx.argmax(m),
            Nx.argmax(m, axis: 1, tie_break: :low),
            Nx.argmax(m, axis: 1, tie_break: :high),
            Nx.argmin(m, axis: 1, tie_break: :low, keep_axis: true),
            Nx.argmin(m, axis: 1, tie_break: :high),
            Nx.argmax(mn, tie_break: :low),
            Nx.argmin(mn, tie_break: :high),
            Nx.reduce(m, 1.0, [axes: [1]], fn x, acc -> Nx.add(acc, Nx.multiply(x, x)) end)
          }
        end,
        [m, mn]
      )
    end
  end

  describe "structural, padding, indexing, gather, and scatter ops" do
    test "stack, concatenate, reverse, pad (negative & interior), dynamic slice, put_slice" do
      t = Nx.iota({3, 4}, type: :f32)
      s0 = Nx.tensor(-2)
      s1 = Nx.tensor(10)

      assert_dfm_matches_evaluator(
        fn t, s0, s1 ->
          {
            Nx.stack([t, Nx.multiply(t, 2.0)], axis: 1),
            Nx.concatenate([t, Nx.add(t, 10.0)], axis: 0),
            Nx.reverse(t, axes: [0]),
            Nx.reverse(t, axes: [0, 1]),
            Nx.pad(t, -1.0, [{1, 2, 1}, {-1, 1, 0}]),
            Nx.slice(t, [0, 1], [3, 3], strides: [2, 1]),
            Nx.slice(t, [s0, s1], [2, 2]),
            Nx.put_slice(t, [1, 2], Nx.tensor([[99.0, 98.0], [97.0, 96.0]])),
            Nx.put_slice(t, [s0, s1], Nx.tensor([[88.0, 87.0]]))
          }
        end,
        [t, s0, s1]
      )
    end

    test "gather, take, take_along_axis, indexed_add (32-bit atomic + s16), indexed_put" do
      emb = Nx.iota({5, 4}, type: :f32)
      emb16 = Nx.iota({5, 4}, type: :s16)
      toks = Nx.tensor([3, 1, 1, 4], type: :s32)
      idx2 = Nx.tensor([[1], [1], [3]], type: :s32)
      upds = Nx.tensor([[10.0, 10.0, 10.0, 10.0], [5.0, 5.0, 5.0, 5.0], [1.0, 2.0, 3.0, 4.0]])
      upds16 = Nx.as_type(upds, :s16)

      assert_dfm_matches_evaluator(
        fn emb, emb16, toks, idx2, upds, upds16 ->
          {
            Nx.gather(emb, Nx.tensor([[0, 2], [4, 1]]), axes: [0, 1]),
            Nx.take(emb, toks, axis: 0),
            Nx.take_along_axis(emb, Nx.tensor([[3, 0], [1, 2], [0, 0], [2, 1], [3, 3]]), axis: 1),
            Nx.indexed_add(emb, idx2, upds),
            Nx.indexed_add(emb16, idx2, upds16),
            Nx.indexed_put(emb, idx2, upds)
          }
        end,
        [emb, emb16, toks, idx2, upds, upds16]
      )
    end
  end

  describe "windowing, sorting, convolution, triangular_solve, and control flow" do
    test "window_sum, window_product, window_max, window_min, custom window_reduce" do
      img = Nx.iota({1, 2, 5, 5}, type: :f32) |> Nx.subtract(12.0)

      assert_dfm_matches_evaluator(
        fn img ->
          {
            Nx.window_sum(img, {1, 1, 2, 2},
              strides: [1, 1, 2, 2],
              padding: [{0, 0}, {0, 0}, {1, 1}, {1, 0}]
            ),
            Nx.window_product(Nx.add(Nx.abs(img), 1.0), {1, 1, 2, 2}, strides: [1, 1, 2, 2]),
            Nx.window_max(img, {1, 1, 2, 2},
              strides: [1, 1, 1, 1],
              window_dilations: [1, 1, 2, 2]
            ),
            Nx.window_min(img, {1, 1, 3, 3}, strides: [1, 1, 2, 2], padding: :same),
            Nx.window_reduce(img, 0.0, {1, 1, 2, 2}, [strides: [1, 1, 2, 2]], fn x, acc ->
              Nx.add(acc, Nx.abs(x))
            end)
          }
        end,
        [img]
      )
    end

    test "sort and argsort handle asc/desc, ties, NaN, +/-Inf, and multi-axis" do
      s = Nx.tensor([[3.0, 1.0, :nan, 1.0, -2.0, :infinity, :neg_infinity, :nan]], type: :f32)
      si = Nx.tensor([[5, 2, 5, 1], [4, 4, 0, -3]], type: :s32)

      s3d =
        Nx.tensor(
          [
            [[4, 5, 2], [2, 5, 3], [5, 0, 2]],
            [[1, 9, 8], [2, 1, 3], [2, 1, 4]]
          ],
          type: :s32
        )

      assert_dfm_matches_evaluator(
        fn s, si, s3d ->
          {
            Nx.sort(s, axis: 1, direction: :asc),
            Nx.sort(s, axis: 1, direction: :desc),
            Nx.argsort(s, axis: 1, direction: :asc),
            Nx.argsort(s, axis: 1, direction: :desc),
            Nx.sort(si, axis: 0, direction: :asc),
            Nx.argsort(si, axis: 1, direction: :desc),
            Nx.sort(s3d, axis: 0, direction: :asc),
            Nx.sort(s3d, axis: 1, direction: :asc),
            Nx.argsort(s3d, axis: 1, direction: :asc),
            Nx.argsort(s3d, axis: 0, direction: :desc)
          }
        end,
        [s, si, s3d]
      )
    end

    test "conv supports 1D/2D/3D, groups, batch groups, dilations, and permutations" do
      x1 = Nx.iota({2, 3, 7}, type: :f32) |> Nx.divide(10.0)
      k1 = Nx.iota({4, 3, 3}, type: :f32) |> Nx.divide(10.0)
      x2 = Nx.iota({2, 4, 6, 6}, type: :f32) |> Nx.divide(10.0)
      k2 = Nx.iota({4, 2, 3, 3}, type: :f32) |> Nx.divide(20.0)
      kbg = Nx.iota({4, 4, 3, 3}, type: :f32) |> Nx.divide(20.0)
      xnhwc = Nx.transpose(x2, axes: [0, 2, 3, 1])
      knhwc = Nx.transpose(k2, axes: [2, 3, 1, 0])
      x3 = Nx.iota({1, 2, 4, 4, 4}, type: :f32) |> Nx.divide(20.0)
      k3 = Nx.iota({2, 2, 2, 2, 2}, type: :f32) |> Nx.divide(20.0)

      assert_dfm_matches_evaluator(
        fn x1, k1, x2, k2, kbg, xnhwc, knhwc, x3, k3 ->
          {
            Nx.conv(x1, k1, strides: [2], padding: :same),
            Nx.conv(x2, k2,
              strides: [2, 1],
              padding: :same,
              feature_group_size: 2,
              kernel_dilation: [2, 1]
            ),
            Nx.conv(x2, kbg,
              strides: [1, 1],
              padding: [{1, 0}, {0, 1}],
              input_dilation: [2, 2],
              batch_group_size: 2
            ),
            Nx.conv(xnhwc, knhwc,
              feature_group_size: 2,
              input_permutation: [0, 3, 1, 2],
              kernel_permutation: [3, 2, 0, 1],
              output_permutation: [0, 3, 1, 2]
            ),
            Nx.conv(x3, k3, strides: [2, 2, 2], padding: :valid)
          }
        end,
        [x1, k1, x2, k2, kbg, xnhwc, knhwc, x3, k3],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )
    end

    test "triangular_solve matches across all 8 option combinations (batched 1D and 2D)" do
      lt =
        Nx.tensor(
          [
            [[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [-1.0, 2.0, 4.0]],
            [[3.0, 0.0, 0.0], [2.0, 2.0, 0.0], [1.0, -1.0, 5.0]]
          ],
          type: :f32
        )

      ut = Nx.transpose(lt, axes: [0, 2, 1])
      bv = Nx.tensor([[4.0, 5.0, 6.0], [6.0, 4.0, 3.0]], type: :f32)
      bm = Nx.iota({2, 3, 2}, type: :f32) |> Nx.add(1.0)
      bmr = Nx.iota({2, 2, 3}, type: :f32) |> Nx.add(1.0)

      assert_dfm_matches_evaluator(
        fn lt, ut, bv, bm, bmr ->
          {
            Nx.LinAlg.triangular_solve(lt, bv, lower: true, left_side: true, transform_a: :none),
            Nx.LinAlg.triangular_solve(lt, bm, lower: true, left_side: true, transform_a: :none),
            Nx.LinAlg.triangular_solve(ut, bm, lower: false, left_side: true, transform_a: :none),
            Nx.LinAlg.triangular_solve(lt, bm,
              lower: true,
              left_side: true,
              transform_a: :transpose
            ),
            Nx.LinAlg.triangular_solve(ut, bm,
              lower: false,
              left_side: true,
              transform_a: :transpose
            ),
            Nx.LinAlg.triangular_solve(lt, bmr,
              lower: true,
              left_side: false,
              transform_a: :none
            ),
            Nx.LinAlg.triangular_solve(ut, bmr,
              lower: false,
              left_side: false,
              transform_a: :none
            ),
            Nx.LinAlg.triangular_solve(lt, bmr,
              lower: true,
              left_side: false,
              transform_a: :transpose
            ),
            Nx.LinAlg.triangular_solve(ut, bmr,
              lower: false,
              left_side: false,
              transform_a: :transpose
            )
          }
        end,
        [lt, ut, bv, bm, bmr],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )
    end

    test "cond, while with nested cond, and nested while match Nx.Defn.Evaluator" do
      assert_dfm_matches_evaluator(&ControlFlowKernels.multi_cond/1, [Nx.tensor([1.0, 2.0, 3.0])])

      assert_dfm_matches_evaluator(&ControlFlowKernels.multi_cond/1, [Nx.tensor([-6.0, 2.0, 3.0])])

      assert_dfm_matches_evaluator(&ControlFlowKernels.multi_cond/1, [Nx.tensor([-1.0, 2.0, 3.0])])

      assert_dfm_matches_evaluator(
        &ControlFlowKernels.while_with_nested_cond/1,
        [Nx.tensor([10.0, 3.0, 5.0, 2.0, 8.0, 1.0])]
      )

      assert_dfm_matches_evaluator(
        &ControlFlowKernels.nested_while_sum/1,
        [Nx.iota({3, 4}, type: :f32)]
      )
    end
  end

  describe "dynamic symbolic dimensions on new ops" do
    test "take/gather, pad, reverse, argmax, sort, and window_max run across unseen dynamic shapes" do
      fun = fn emb, toks ->
        picked = Nx.take(emb, toks, axis: 0)
        padded = Nx.pad(picked, 0.0, [{1, 1, 0}, {0, 0, 0}])
        rev = Nx.reverse(padded, axes: [0])
        sorted = Nx.sort(rev, axis: 1, direction: :desc)
        pooled = Nx.window_max(sorted, {2, 2}, strides: [1, 1])
        {pooled, Nx.argmax(sorted, axis: 1)}
      end

      for target <- default_targets() do
        compiled =
          DarkFlameMaster.compile(
            fun,
            [
              DarkFlameMaster.dyn({8, 4}, :f32),
              DarkFlameMaster.dyn({{:dyn, :b}}, :s32)
            ],
            target: target
          )

        emb = Nx.iota({8, 4}, type: :f32) |> Nx.sin()

        for b <- [2, 5, 7] do
          toks = Nx.remainder(Nx.iota({b}, type: :s32), 8)
          {got_p, got_i} = compiled.(emb, toks)
          {ref_p, ref_i} = eval_reference(fun, [emb, toks])
          assert_all_close(got_p, ref_p, atol: 1.0e-5, rtol: 1.0e-5)
          assert_equal(got_i, ref_i)
        end
      end
    end
  end

  describe "DarkFlameMaster.Backend eager Mojo dispatch (CPU and GPU)" do
    test "executes eager Nx ops natively on CPU and GPU backends with zero silent fallback" do
      for device <- default_targets() do
        opts = [device: device]

        a =
          Nx.tensor([[1.0, -2.0], [3.0, 4.0]],
            type: :f32,
            backend: {DarkFlameMaster.Backend, opts}
          )

        b =
          Nx.tensor([[2.0, 5.0], [-1.0, 3.0]],
            type: :f32,
            backend: {DarkFlameMaster.Backend, opts}
          )

        assert %DarkFlameMaster.Backend{device: ^device} = a.data
        c = Nx.add(Nx.sin(a), Nx.atan2(a, b))
        assert %DarkFlameMaster.Backend{device: ^device} = c.data

        ref =
          Nx.add(
            Nx.sin(Nx.backend_copy(a, Nx.BinaryBackend)),
            Nx.atan2(Nx.backend_copy(a, Nx.BinaryBackend), Nx.backend_copy(b, Nx.BinaryBackend))
          )

        assert_all_close(c, ref, atol: 1.0e-5, rtol: 1.0e-5)

        s = Nx.sort(c, axis: 1, direction: :desc)
        assert %DarkFlameMaster.Backend{device: ^device} = s.data
        assert_all_close(s, Nx.sort(ref, axis: 1, direction: :desc), atol: 1.0e-5, rtol: 1.0e-5)

        f = Nx.fft(a)
        assert %DarkFlameMaster.Backend{device: ^device} = f.data

        assert_all_close(f, Nx.fft(Nx.backend_copy(a, Nx.BinaryBackend)),
          atol: 1.0e-5,
          rtol: 1.0e-5
        )
      end
    end
  end
end
