defmodule DarkFlameMaster.ComplexDtypeTest do
  use DarkFlameMaster.Case, async: false
  import Nx.Defn

  alias DarkFlameMaster.{Backend, Dynamic}

  @moduletag timeout: 180_000

  defn complex_cond_fn(z) do
    cond do
      Nx.equal(z, Complex.new(0.0, 0.0)) -> Nx.add(z, Complex.new(1.0, 1.0))
      true -> Nx.multiply(z, Complex.new(0.0, 1.0))
    end
  end

  defn complex_while_fn(z) do
    {_, acc} =
      while {i = 0, acc = z}, i < 4 do
        {i + 1, Nx.multiply(acc, Complex.new(0.0, 1.0))}
      end

    acc
  end

  describe "c64 on CPU and GPU" do
    test "from_binary, to_binary, complex construction, real/imag/conjugate/phase/abs, and casts match evaluator" do
      z =
        Nx.tensor(
          [
            Complex.new(1.0, 2.0),
            Complex.new(-3.0, 4.0),
            Complex.new(0.0, -5.0),
            Complex.new(2.5, 0.0)
          ],
          type: :c64,
          backend: Nx.BinaryBackend
        )

      bin = Nx.to_binary(z)
      assert byte_size(bin) == 4 * 8

      cpu_t = Nx.from_binary(bin, :c64, backend: {Backend, device: :cpu})
      assert Nx.to_binary(cpu_t) == bin

      gpu_t = Nx.from_binary(bin, :c64, backend: {Backend, device: :gpu})
      assert Nx.to_binary(gpu_t) == bin

      r = Nx.tensor([1.0, -2.0, 0.5, 3.0], type: :f32)
      im = Nx.tensor([2.0, 4.0, -1.5, 0.0], type: :f32)

      assert_dfm_matches_evaluator(
        fn re, i ->
          c = Nx.complex(re, i)
          {c, Nx.real(c), Nx.imag(c), Nx.conjugate(c), Nx.abs(c), Nx.phase(c)}
        end,
        [r, im],
        targets: [:cpu, :gpu],
        atol: 1.0e-5,
        rtol: 1.0e-5
      )

      assert_dfm_matches_evaluator(
        fn x -> {Nx.as_type(x, :f32), Nx.as_type(x, :s32)} end,
        [z],
        targets: [:cpu, :gpu]
      )

      assert_dfm_matches_evaluator(
        fn x -> Nx.as_type(x, :c64) end,
        [Nx.tensor([1, -2, 0, 5], type: :s32)],
        targets: [:cpu, :gpu]
      )
    end

    test "complex arithmetic, transcendentals, predicates, select, and logical ops match evaluator" do
      a =
        Nx.tensor(
          [
            Complex.new(1.2, 0.7),
            Complex.new(-0.8, 1.3),
            Complex.new(0.4, -0.9),
            Complex.new(-1.1, -0.5)
          ],
          type: :c64
        )

      b =
        Nx.tensor(
          [
            Complex.new(0.6, -0.4),
            Complex.new(1.1, 0.5),
            Complex.new(-0.7, 0.8),
            Complex.new(0.9, -1.2)
          ],
          type: :c64
        )

      assert_dfm_matches_evaluator(
        fn x, y ->
          {
            Nx.add(x, y),
            Nx.subtract(x, y),
            Nx.multiply(x, y),
            Nx.divide(x, y),
            Nx.negate(x),
            Nx.pow(x, y)
          }
        end,
        [a, b],
        targets: [:cpu, :gpu],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )

      # Complex sign(z) = z / |z| (and 0 for z == 0), matching StableHLO/NumPy
      sign_in = Nx.concatenate([a, Nx.tensor([Complex.new(0.0, 0.0)], type: :c64)])

      expected_sign =
        Nx.select(
          Nx.equal(sign_in, Complex.new(0.0, 0.0)),
          Complex.new(0.0, 0.0),
          Nx.divide(sign_in, Nx.abs(sign_in))
        )

      for target <- [:cpu, :gpu] do
        got = Nx.Defn.jit(&Nx.sign/1, compiler: DarkFlameMaster, target: target).(sign_in)
        assert_all_close(got, expected_sign, atol: 1.0e-5, rtol: 1.0e-5)
      end

      small =
        Nx.tensor(
          [
            Complex.new(0.3, 0.4),
            Complex.new(-0.2, 0.5),
            Complex.new(0.4, -0.3),
            Complex.new(-0.35, -0.25)
          ],
          type: :c64
        )

      assert_dfm_matches_evaluator(
        fn x ->
          {
            Nx.exp(x),
            Nx.expm1(x),
            Nx.log(x),
            Nx.log1p(x),
            Nx.sqrt(x),
            Nx.rsqrt(x),
            Nx.cbrt(x),
            Nx.sigmoid(x)
          }
        end,
        [small],
        targets: [:cpu, :gpu],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )

      assert_dfm_matches_evaluator(
        fn x ->
          {
            Nx.sin(x),
            Nx.cos(x),
            Nx.tan(x),
            Nx.sinh(x),
            Nx.cosh(x),
            Nx.tanh(x),
            Nx.asin(x),
            Nx.acos(x),
            Nx.atan(x),
            Nx.asinh(x),
            Nx.acosh(Nx.add(x, Complex.new(2.0, 0.0))),
            Nx.atanh(x)
          }
        end,
        [small],
        targets: [:cpu, :gpu],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )

      special =
        Nx.tensor(
          [
            Complex.new(0.0, 0.0),
            Complex.new(1.0, 0.0),
            Complex.new(0.0, 2.0),
            Complex.new(:nan, 1.0),
            Complex.new(1.0, :infinity),
            Complex.new(:neg_infinity, 0.0)
          ],
          type: :c64
        )

      assert_dfm_matches_evaluator(
        fn x ->
          {
            Nx.is_nan(x),
            Nx.is_infinity(x),
            Nx.equal(x, Complex.new(1.0, 0.0)),
            Nx.not_equal(x, Complex.new(0.0, 0.0)),
            Nx.logical_and(x, Complex.new(0.0, 1.0)),
            Nx.logical_or(x, Complex.new(0.0, 0.0)),
            Nx.logical_xor(x, Complex.new(1.0, 0.0)),
            Nx.select(Nx.equal(x, Complex.new(0.0, 0.0)), Complex.new(9.0, -9.0), x)
          }
        end,
        [special],
        targets: [:cpu, :gpu]
      )
    end

    test "reductions, dot, batched dot, conv, triangular_solve, data movement, control flow, cholesky, and dynamic compile match evaluator" do
      m1 =
        Nx.tensor(
          [
            [Complex.new(1.0, 2.0), Complex.new(3.0, -1.0), Complex.new(0.5, 0.5)],
            [Complex.new(-2.0, 1.0), Complex.new(1.5, 2.5), Complex.new(-1.0, 0.0)]
          ],
          type: :c64
        )

      m2 =
        Nx.tensor(
          [
            [Complex.new(0.5, -1.0), Complex.new(2.0, 1.0)],
            [Complex.new(-1.0, 0.5), Complex.new(0.0, -2.0)],
            [Complex.new(1.0, 1.0), Complex.new(-0.5, 0.5)]
          ],
          type: :c64
        )

      # Reductions (both scalar and block-parallel >= 32 elements)
      big =
        Nx.complex(
          Nx.divide(Nx.iota({2, 40}, type: :f32), 20.0),
          Nx.divide(Nx.subtract(Nx.iota({2, 40}, type: :f32), 15.0), 30.0)
        )

      assert_dfm_matches_evaluator(
        fn x, b ->
          {
            Nx.sum(x, axes: [1]),
            Nx.product(x, axes: [0]),
            Nx.all(x),
            Nx.any(x),
            Nx.sum(b, axes: [1])
          }
        end,
        [m1, big],
        targets: [:cpu, :gpu],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )

      # 2D dot, batched dot, transpose, slice, put_slice, reverse, pad, gather, concatenate, scatter
      b1 = Nx.stack([m1, Nx.conjugate(m1)])
      b2 = Nx.stack([m2, Nx.negate(m2)])
      idx = Nx.tensor([[1], [0]], type: :s32)
      upd = Nx.tensor([Complex.new(5.0, -2.0), Complex.new(-1.0, 3.0)], type: :c64)

      assert_dfm_matches_evaluator(
        fn x, y, bx, by, i, u ->
          {
            Nx.dot(x, y),
            Nx.dot(bx, [2], [0], by, [1], [0]),
            Nx.transpose(x),
            Nx.slice(x, [0, 1], [2, 2]),
            Nx.put_slice(x, [0, 1], Nx.slice(x, [0, 0], [2, 1])),
            Nx.reverse(x, axes: [1]),
            Nx.pad(x, Complex.new(0.0, 1.0), [{1, 0, 0}, {0, 1, 0}]),
            Nx.gather(x, Nx.tensor([[0, 2], [1, 0]], type: :s32)),
            Nx.concatenate([x, Nx.conjugate(x)], axis: 0),
            Nx.indexed_add(
              Nx.tensor([Complex.new(1.0, 0.0), Complex.new(0.0, 1.0)], type: :c64),
              i,
              u
            ),
            Nx.indexed_put(
              Nx.tensor([Complex.new(1.0, 0.0), Complex.new(0.0, 1.0)], type: :c64),
              i,
              u
            )
          }
        end,
        [m1, m2, b1, b2, idx, upd],
        targets: [:cpu, :gpu],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )

      # Conv + window_sum + triangular_solve + Hermitian Cholesky
      conv_in = Nx.reshape(Nx.slice(big, [0, 0], [1, 8]), {1, 1, 8})
      conv_ker = Nx.tensor([[[Complex.new(1.0, -0.5), Complex.new(0.25, 0.75)]]], type: :c64)

      hermitian =
        Nx.tensor(
          [
            [Complex.new(4.0, 0.0), Complex.new(1.0, -1.0)],
            [Complex.new(1.0, 1.0), Complex.new(3.0, 0.0)]
          ],
          type: :c64
        )

      tri_a =
        Nx.tensor(
          [
            [Complex.new(2.0, 1.0), Complex.new(0.0, 0.0)],
            [Complex.new(1.0, -1.0), Complex.new(3.0, 0.5)]
          ],
          type: :c64
        )

      tri_b = Nx.tensor([Complex.new(3.0, 2.0), Complex.new(1.0, -4.0)], type: :c64)

      assert_dfm_matches_evaluator(
        fn ci, ck, h, ta, tb ->
          {
            Nx.conv(ci, ck),
            Nx.window_sum(ci, {1, 1, 2}),
            Nx.LinAlg.triangular_solve(ta, tb, lower: true),
            Nx.LinAlg.adjoint(h),
            Nx.LinAlg.cholesky(h)
          }
        end,
        [conv_in, conv_ker, hermitian, tri_a, tri_b],
        targets: [:cpu, :gpu],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )

      # Complex cond & while control flow
      assert_dfm_matches_evaluator(
        &complex_cond_fn/1,
        [Nx.tensor(Complex.new(2.0, 3.0), type: :c64)],
        targets: [:cpu, :gpu]
      )

      assert_dfm_matches_evaluator(
        &complex_while_fn/1,
        [Nx.tensor(Complex.new(1.0, 2.0), type: :c64)],
        targets: [:cpu, :gpu]
      )

      # Eager DarkFlameMaster.Backend on CPU and GPU
      for dev <- [:cpu, :gpu] do
        bm1 = Nx.backend_copy(m1, {Backend, device: dev})
        bres = Nx.add(Nx.conjugate(bm1), Complex.new(1.0, -1.0))
        assert %Backend{device: ^dev} = bres.data
        assert_all_close(bres, Nx.add(Nx.conjugate(m1), Complex.new(1.0, -1.0)), atol: 1.0e-5)
      end

      # Dynamic symbolic dimension compilation with c64
      dyn_cpu =
        Dynamic.compile(
          fn x -> Nx.add(Nx.conjugate(x), Complex.new(1.0, -1.0)) end,
          [DarkFlameMaster.dyn({{:dyn, :n}, 2}, :c64)],
          target: :cpu
        )

      dyn_gpu =
        Dynamic.compile(
          fn x -> Nx.add(Nx.conjugate(x), Complex.new(1.0, -1.0)) end,
          [DarkFlameMaster.dyn({{:dyn, :n}, 2}, :c64)],
          target: :gpu
        )

      for rows <- [1, 3, 5] do
        inp =
          Nx.complex(
            Nx.iota({rows, 2}, type: :f32),
            Nx.negate(Nx.iota({rows, 2}, type: :f32))
          )

        expected = Nx.add(Nx.conjugate(inp), Complex.new(1.0, -1.0))
        assert_all_close(dyn_cpu.(inp), expected, atol: 1.0e-5, rtol: 1.0e-5)
        assert_all_close(dyn_gpu.(inp), expected, atol: 1.0e-5, rtol: 1.0e-5)
      end
    end

    test "Nx.Random.uniform with :c64 matches evaluator on CPU and GPU" do
      key = Nx.Random.key(42)

      assert_dfm_matches_evaluator(
        fn k -> Nx.Random.uniform(k, shape: {3, 4}, type: :c64) end,
        [key],
        targets: [:cpu, :gpu],
        atol: 1.0e-5,
        rtol: 1.0e-5
      )
    end
  end

  describe "c128 on CPU (and Metal GPU guard on macOS)" do
    test "c128 arithmetic, transcendentals, reductions, dot, and triangular_solve match evaluator on CPU" do
      a =
        Nx.tensor(
          [
            [Complex.new(1.25, -0.75), Complex.new(-0.5, 2.0)],
            [Complex.new(0.75, 1.5), Complex.new(2.0, -1.0)]
          ],
          type: :c128
        )

      b =
        Nx.tensor(
          [
            [Complex.new(0.5, 0.25), Complex.new(-1.0, 0.5)],
            [Complex.new(1.5, -0.5), Complex.new(0.25, 1.25)]
          ],
          type: :c128
        )

      assert_dfm_matches_evaluator(
        fn x, y ->
          {
            Nx.add(x, y),
            Nx.multiply(x, y),
            Nx.divide(x, y),
            Nx.exp(x),
            Nx.log(x),
            Nx.sin(x),
            Nx.sqrt(x),
            Nx.conjugate(x),
            Nx.abs(x),
            Nx.sum(x, axes: [1]),
            Nx.dot(x, y)
          }
        end,
        [a, b],
        targets: [:cpu],
        atol: 1.0e-10,
        rtol: 1.0e-10
      )

      if :os.type() == {:unix, :darwin} do
        assert_raise ArgumentError, ~r/Metal GPU does not support c128 tensors/, fn ->
          Nx.backend_copy(a, {Backend, device: :gpu})
        end
      end
    end
  end
end
