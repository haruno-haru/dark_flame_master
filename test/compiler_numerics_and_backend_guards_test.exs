defmodule DarkFlameMaster.CompilerNumericsAndBackendGuardsTest do
  use ExUnit.Case, async: false

  import Nx.Defn

  alias DarkFlameMaster.{Codegen, Quantization, Toolchain, Types}

  defmodule MathOps do
    import Nx.Defn

    defn f16_overflow_literals(x) do
      a = Nx.broadcast(Nx.tensor(-1.0e5, type: :f16), Nx.shape(x))
      b = Nx.broadcast(Nx.tensor(-1.0e9, type: :f16), Nx.shape(x))
      c = Nx.broadcast(Nx.tensor(65_520.0, type: :f16), Nx.shape(x))
      {Nx.add(x, a), Nx.add(x, b), Nx.add(x, c)}
    end

    defn f32_overflow_literal(x) do
      c = Nx.broadcast(Nx.tensor(5.1e38, type: :f32), Nx.shape(x))
      Nx.add(x, c)
    end

    defn(atan2_op(y, x), do: Nx.atan2(y, x))
    defn(acos_op(x), do: Nx.acos(x))
    defn(tanh_op(x), do: Nx.tanh(x))
    defn(exp_op(x), do: Nx.exp(x))
    defn(sigmoid_op(x), do: Nx.sigmoid(x))
    defn(cosh_op(x), do: Nx.cosh(x))
    defn(pow_op(a, b), do: Nx.pow(a, b))
    defn(cabs_and_cdiv(a, b), do: {Nx.abs(a), Nx.divide(a, b)})
    defn(csqrt_op(z), do: Nx.sqrt(z))
    defn(eigh_op(a), do: Nx.LinAlg.eigh(a))
    defn(dot_plus_res(a, b, res), do: Nx.add(Nx.dot(a, b), res))
    defn(cast_s8(x), do: Nx.as_type(x, :s8))
    defn(cast_s16(x), do: Nx.as_type(x, :s16))
    defn(cast_s32(x), do: Nx.as_type(x, :s32))
    defn(cast_s64(x), do: Nx.as_type(x, :s64))
    defn(cast_u8(x), do: Nx.as_type(x, :u8))
    defn(cast_u16(x), do: Nx.as_type(x, :u16))
    defn(cast_u32(x), do: Nx.as_type(x, :u32))
    defn(cast_u64(x), do: Nx.as_type(x, :u64))

    defn bf16_rounding(x) do
      {Nx.ceil(x), Nx.floor(x), Nx.round(x)}
    end

    defn bf16_splat_add(s, x) do
      Nx.add(x, Nx.broadcast(Nx.as_type(s, :bf16), Nx.shape(x)))
    end

    defn bshd_bias_mask_attention(q, k, v, mask) do
      qt = Nx.transpose(q, axes: [0, 2, 1, 3])
      kt = Nx.transpose(k, axes: [0, 2, 1, 3])
      vt = Nx.transpose(v, axes: [0, 2, 1, 3])
      scores = Nx.dot(qt, [3], [0, 1], kt, [3], [0, 1]) |> Nx.divide(Nx.sqrt(64.0))
      bias = Nx.select(mask, 0.0, Nx.Constants.neg_infinity(:f32))
      masked = Nx.add(scores, bias)
      mx = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
      ex = Nx.exp(Nx.subtract(masked, mx))
      probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
      Nx.dot(probs, [3], [0, 1], vt, [2], [0, 1]) |> Nx.transpose(axes: [0, 2, 1, 3])
    end

    defn bshd_dynamic_causal_attention(q, k, v) do
      {b, s, h, _d} = Nx.shape(q)
      qt = Nx.transpose(q, axes: [0, 2, 1, 3])
      kt = Nx.transpose(k, axes: [0, 2, 1, 3])
      vt = Nx.transpose(v, axes: [0, 2, 1, 3])
      scores = Nx.dot(qt, [3], [0, 1], kt, [3], [0, 1]) |> Nx.divide(Nx.sqrt(64.0))
      causal = Nx.greater_equal(Nx.iota({s, 1}, axis: 0), Nx.iota({1, s}, axis: 1))

      masked =
        Nx.select(
          Nx.broadcast(causal, {b, h, s, s}, axes: [2, 3]),
          scores,
          Nx.Constants.neg_infinity(:f32)
        )

      mx = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
      ex = Nx.exp(Nx.subtract(masked, mx))
      probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
      Nx.dot(probs, [3], [0, 1], vt, [2], [0, 1]) |> Nx.transpose(axes: [0, 2, 1, 3])
    end
  end

  defp fresh_temp_dir(prefix) do
    dir = Path.join(System.tmp_dir!(), "#{prefix}_#{:erlang.unique_integer([:positive])}")
    File.mkdir_p!(dir)
    on_exit(fn -> File.rm_rf(dir) end)
    dir
  end

  defp mojo_cross_env do
    case :os.type() do
      {:unix, :darwin} ->
        cond do
          System.get_env("DEVELOPER_DIR") not in [nil, ""] ->
            []

          File.dir?("/Applications/Xcode.app/Contents/Developer") ->
            [{"DEVELOPER_DIR", "/Applications/Xcode.app/Contents/Developer"}]

          true ->
            []
        end

      _ ->
        []
    end
  end

  defp metal_compiler_available? do
    if :os.type() == {:unix, :darwin} do
      {_out, rc} =
        System.cmd("xcrun", ["-f", "metal"], env: mojo_cross_env(), stderr_to_stdout: true)

      rc == 0
    else
      false
    end
  end

  defp assert_close_list(got_t, ref_t, tol) do
    got = got_t |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32) |> Nx.to_flat_list()
    ref = ref_t |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32) |> Nx.to_flat_list()
    assert length(got) == length(ref)

    for {g, r} <- Enum.zip(got, ref) do
      cond do
        r == :nan ->
          assert g == :nan, "expected :nan, got #{inspect(g)}"

        r in [:infinity, :neg_infinity] ->
          assert g == r, "expected #{inspect(r)}, got #{inspect(g)}"

        true ->
          assert is_number(g) and abs(g - r) <= tol,
                 "expected #{inspect(r)} +/- #{tol}, got #{inspect(g)}"
      end
    end
  end

  describe "overflow-binade float literal clamping" do
    test "Types.format_literal/2 maps overflow-binade f16, bf16, and f32 literals to +/-Inf" do
      assert Types.format_literal(-1.0e5, {:f, 16}) == "Float16(-1.0) / Float16(0.0)"
      assert Types.format_literal(-1.0e9, {:f, 16}) == "Float16(-1.0) / Float16(0.0)"
      assert Types.format_literal(65_520.0, {:f, 16}) == "Float16(1.0) / Float16(0.0)"
      assert Types.format_literal(65_504.0, {:f, 16}) == "Float16(65504.0)"

      assert Types.format_literal(3.4e38, {:bf, 16}) == "BFloat16(1.0) / BFloat16(0.0)"
      assert Types.format_literal(-3.4e38, {:bf, 16}) == "BFloat16(-1.0) / BFloat16(0.0)"
      assert Types.format_literal(3.38e38, {:bf, 16}) == "BFloat16(3.38e38)"

      assert Types.format_literal(5.1e38, {:f, 32}) == "Float32(1.0) / Float32(0.0)"
      assert Types.format_literal(-5.1e38, {:f, 32}) == "Float32(-1.0) / Float32(0.0)"
      assert Types.format_literal(3.4e38, {:f, 32}) == "Float32(3.4e38)"
    end

    test "compiled CPU kernels materialize overflow-binade f16 and f32 literals as +/-Inf, not NaN" do
      x16 = Nx.tensor([0.0, 1.0, -1.0, 2.0], type: :f16)

      {a, b, c} =
        Nx.Defn.jit_apply(&MathOps.f16_overflow_literals/1, [x16],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert Nx.to_flat_list(a) == List.duplicate(:neg_infinity, 4)
      assert Nx.to_flat_list(b) == List.duplicate(:neg_infinity, 4)
      assert Nx.to_flat_list(c) == List.duplicate(:infinity, 4)

      x32 = Nx.tensor([0.0, 1.0, -1.0, 2.0], type: :f32)

      out32 =
        Nx.Defn.jit_apply(&MathOps.f32_overflow_literal/1, [x32],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert Nx.to_flat_list(out32) == List.duplicate(:infinity, 4)
    end
  end

  describe "CPU math NaN propagation, domain clamping, and half-precision atan2" do
    test "atan2 on f16 and bf16 matches Nx.BinaryBackend" do
      for {type, tol} <- [{:f16, 2.0e-3}, {:bf16, 2.0e-2}] do
        y = Nx.tensor([3.0, -3.0, 1.0, 0.0, -1.0, 2.5, -0.5, 4.0], type: type)
        x = Nx.tensor([2.0, 2.0, -1.0, 1.0, -1.0, 0.5, -2.0, 0.0], type: type)

        got =
          Nx.Defn.jit_apply(&MathOps.atan2_op/2, [y, x],
            compiler: DarkFlameMaster,
            device: :cpu
          )

        ref = Nx.atan2(y, x)
        assert_close_list(got, ref, tol)
      end
    end

    test "acos returns NaN outside [-1, 1] across f32, f16, bf16, and f64" do
      for {type, tol} <- [{:f32, 1.0e-5}, {:f16, 5.0e-3}, {:bf16, 3.0e-2}, {:f64, 1.0e-12}] do
        x = Nx.tensor([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, :nan], type: type)

        got =
          Nx.Defn.jit_apply(&MathOps.acos_op/1, [x],
            compiler: DarkFlameMaster,
            device: :cpu
          )

        ref = Nx.acos(x)
        assert_close_list(got, ref, tol)
      end
    end

    test "tanh, exp, sigmoid, cosh, and pow preserve NaN and f32 tanh stays in [-1, 1]" do
      for type <- [:f32, :f64, :f16, :bf16] do
        x = Nx.tensor([:nan, -2.0, 0.0, 2.0, 8.5, 8.9, -8.5, 1.0], type: type)

        got_tanh =
          Nx.Defn.jit_apply(&MathOps.tanh_op/1, [x], compiler: DarkFlameMaster, device: :cpu)

        got_exp =
          Nx.Defn.jit_apply(&MathOps.exp_op/1, [x], compiler: DarkFlameMaster, device: :cpu)

        got_sig =
          Nx.Defn.jit_apply(&MathOps.sigmoid_op/1, [x], compiler: DarkFlameMaster, device: :cpu)

        got_cosh =
          Nx.Defn.jit_apply(&MathOps.cosh_op/1, [x], compiler: DarkFlameMaster, device: :cpu)

        assert hd(Nx.to_flat_list(got_tanh)) == :nan
        assert hd(Nx.to_flat_list(got_exp)) == :nan
        assert hd(Nx.to_flat_list(got_sig)) == :nan
        assert hd(Nx.to_flat_list(got_cosh)) == :nan

        finite_tanh = got_tanh |> Nx.to_flat_list() |> Enum.drop(1)

        for v <- finite_tanh do
          assert is_number(v) and v >= -1.0 and v <= 1.0,
                 "tanh(#{type}) out of [-1, 1]: #{inspect(v)}"
        end
      end

      # Tiny |x| f32 tanh preserves exact input without ULP blowup
      tiny = Nx.tensor([1.0e-37, -1.0e-37, 1.0e-6, -1.0e-6], type: :f32)

      got_tiny =
        Nx.Defn.jit_apply(&MathOps.tanh_op/1, [tiny], compiler: DarkFlameMaster, device: :cpu)

      assert Nx.to_binary(got_tiny) == Nx.to_binary(tiny)

      # Runtime pow NaN propagation (both lhs NaN and rhs NaN)
      for type <- [:f32, :f64] do
        a = Nx.tensor([:nan, 2.0, :nan, 2.0], type: type)
        b = Nx.tensor([2.0, :nan, 0.0, 3.0], type: type)

        got_pow =
          Nx.Defn.jit_apply(&MathOps.pow_op/2, [a, b], compiler: DarkFlameMaster, device: :cpu)

        [p0, p1, p2, p3] = Nx.to_flat_list(got_pow)
        assert p0 == :nan
        assert p1 == :nan
        assert p2 == :nan
        assert_in_delta p3, 8.0, 1.0e-5
      end
    end
  end

  describe "complex norm, complex division, and Hermitian eigh overflow guards" do
    test "c64 and c128 abs and divide avoid squared-norm overflow on huge magnitudes" do
      z64 =
        Nx.tensor(
          [
            Complex.new(1.0e25, 1.0e25),
            Complex.new(3.0, 4.0),
            Complex.new(1.0e-25, 1.0e-25),
            Complex.new(0.0, 0.0)
          ],
          type: :c64
        )

      w64 =
        Nx.tensor(
          [
            Complex.new(1.0e25, 1.0e25),
            Complex.new(1.0, 2.0),
            Complex.new(1.0e-25, 1.0e-25),
            Complex.new(1.0, 0.0)
          ],
          type: :c64
        )

      {n64, d64} =
        Nx.Defn.jit_apply(&MathOps.cabs_and_cdiv/2, [z64, w64],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      [n0, n1, n2, n3] = Nx.to_flat_list(n64)
      assert is_number(n0) and abs(n0 - 1.4142135e25) / 1.4142135e25 < 1.0e-5
      assert_in_delta n1, 5.0, 1.0e-5
      assert is_number(n2) and abs(n2 - 1.4142135e-25) / 1.4142135e-25 < 1.0e-5
      assert n3 == 0.0

      [d0, _d1, d2, d3] = Nx.to_flat_list(d64)
      assert_in_delta d0.re, 1.0, 1.0e-5
      assert_in_delta d0.im, 0.0, 1.0e-5
      assert_in_delta d2.re, 1.0, 1.0e-5
      assert_in_delta d2.im, 0.0, 1.0e-5
      assert_in_delta d3.re, 0.0, 1.0e-5
      assert_in_delta d3.im, 0.0, 1.0e-5

      z128 = Nx.tensor([Complex.new(1.0e200, 1.0e200)], type: :c128)

      {n128, d128} =
        Nx.Defn.jit_apply(&MathOps.cabs_and_cdiv/2, [z128, z128],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      [m0] = Nx.to_flat_list(n128)

      assert is_number(m0) and
               abs(m0 - :math.sqrt(2.0) * 1.0e200) / (:math.sqrt(2.0) * 1.0e200) < 1.0e-12

      [q0] = Nx.to_flat_list(d128)
      assert_in_delta q0.re, 1.0, 1.0e-12
      assert_in_delta q0.im, 0.0, 1.0e-12

      # Top-binade complex division and square root avoid intermediate overflow
      p1023 = :math.pow(2.0, 1023)
      z_top128 = Nx.tensor([Complex.new(p1023, p1023)], type: :c128)

      {_n_top, d_top128} =
        Nx.Defn.jit_apply(&MathOps.cabs_and_cdiv/2, [z_top128, z_top128],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      [dt0] = Nx.to_flat_list(d_top128)
      assert is_number(dt0.re) and abs(dt0.re - 1.0) < 1.0e-12
      assert is_number(dt0.im) and abs(dt0.im) < 1.0e-12

      p127 = :math.pow(2.0, 127)
      z_top64 = Nx.tensor([Complex.new(p127, p127)], type: :c64)

      {_n_top64, d_top64} =
        Nx.Defn.jit_apply(&MathOps.cabs_and_cdiv/2, [z_top64, z_top64],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      [dt64] = Nx.to_flat_list(d_top64)
      assert is_number(dt64.re) and abs(dt64.re - 1.0) < 1.0e-6
      assert is_number(dt64.im) and abs(dt64.im) < 1.0e-6

      z_sqrt128 =
        Nx.tensor([Complex.new(p1023, 0.0), Complex.new(-p1023, 0.0)], type: :c128)

      got_sqrt128 =
        Nx.Defn.jit_apply(&MathOps.csqrt_op/1, [z_sqrt128],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      [sr0, sr1] = Nx.to_flat_list(got_sqrt128)
      exp_sqrt128 = :math.pow(2.0, 511.5)
      assert is_number(sr0.re) and abs(sr0.re - exp_sqrt128) / exp_sqrt128 < 1.0e-12
      assert sr0.im == 0.0
      assert sr1.re == 0.0
      assert is_number(sr1.im) and abs(sr1.im - exp_sqrt128) / exp_sqrt128 < 1.0e-12

      # Complex sqrt preserves NaN (NaN + 0i, 0 + NaN*i), handles NaN + Inf*i, and respects -0.0i branch cut
      neg_zero_c64 =
        Nx.from_binary(<<-4.0::float-native-32, 0x80000000::unsigned-native-32>>, :c64)
        |> Nx.reshape({1})

      neg_zero_c128 =
        Nx.from_binary(<<-4.0::float-native-64, 0x8000000000000000::unsigned-native-64>>, :c128)
        |> Nx.reshape({1})

      for {type, neg_zero_t} <- [{:c64, neg_zero_c64}, {:c128, neg_zero_c128}] do
        z_edges =
          Nx.concatenate([
            Nx.tensor(
              [
                Complex.new(:nan, 0.0),
                Complex.new(0.0, :nan),
                Complex.new(:nan, :infinity),
                Complex.new(-4.0, 0.0)
              ],
              type: type
            ),
            neg_zero_t
          ])

        got_edges =
          Nx.Defn.jit_apply(&MathOps.csqrt_op/1, [z_edges],
            compiler: DarkFlameMaster,
            device: :cpu
          )

        [e_nan_re, e_nan_im, e_nan_inf, e_pos_cut, e_neg_cut] = Nx.to_flat_list(got_edges)
        assert e_nan_re.re == :nan and e_nan_re.im == :nan
        assert e_nan_im.re == :nan and e_nan_im.im == :nan
        assert e_nan_inf.re == :infinity and e_nan_inf.im == :infinity
        assert e_pos_cut.re == 0.0 and abs(e_pos_cut.im - 2.0) < 1.0e-6
        assert e_neg_cut.re == 0.0 and abs(e_neg_cut.im + 2.0) < 1.0e-6
      end
    end

    test "Hermitian eigh handles top-binade entries without scale overflow and propagates off-diagonal NaN" do
      scale = 1.0e200

      h =
        Nx.tensor(
          [
            [Complex.new(2.0 * scale, 0.0), Complex.new(scale, scale)],
            [Complex.new(scale, -scale), Complex.new(2.0 * scale, 0.0)]
          ],
          type: :c128
        )

      {evals, evecs} =
        Nx.Defn.jit_apply(&MathOps.eigh_op/1, [h], compiler: DarkFlameMaster, device: :cpu)

      vals = evals |> Nx.to_flat_list() |> Enum.sort_by(& &1.re)
      expected = [(2.0 - :math.sqrt(2.0)) * scale, (2.0 + :math.sqrt(2.0)) * scale]

      for {v, e} <- Enum.zip(vals, expected) do
        assert is_number(v.re) and abs(v.re - e) / e < 1.0e-10
        assert v.im == 0.0
      end

      refute evecs |> Nx.is_nan() |> Nx.any() |> Nx.to_number() == 1

      # Top-binade [[2^1023, 2^1021], [2^1021, 2^1023]] must rotate to [3*2^1021, 5*2^1021]
      p1023 = :math.pow(2.0, 1023)
      p1021 = :math.pow(2.0, 1021)

      h_top =
        Nx.tensor(
          [
            [Complex.new(p1023, 0.0), Complex.new(p1021, 0.0)],
            [Complex.new(p1021, 0.0), Complex.new(p1023, 0.0)]
          ],
          type: :c128
        )

      {evals_top, evecs_top} =
        Nx.Defn.jit_apply(&MathOps.eigh_op/1, [h_top], compiler: DarkFlameMaster, device: :cpu)

      vals_top = evals_top |> Nx.to_flat_list() |> Enum.sort_by(& &1.re)

      for {v, e} <- Enum.zip(vals_top, [3.0 * p1021, 5.0 * p1021]) do
        assert is_number(v.re) and abs(v.re - e) / e < 1.0e-12
        assert v.im == 0.0
      end

      refute evecs_top |> Nx.is_nan() |> Nx.any() |> Nx.to_number() == 1

      # Off-diagonal NaN must propagate to NaN eigenvalues rather than returning finite diagonals
      h_nan =
        Nx.tensor(
          [
            [Complex.new(1.0, 0.0), Complex.new(:nan, 0.0)],
            [Complex.new(:nan, 0.0), Complex.new(2.0, 0.0)]
          ],
          type: :c128
        )

      {evals_nan, _evecs_nan} =
        Nx.Defn.jit_apply(&MathOps.eigh_op/1, [h_nan], compiler: DarkFlameMaster, device: :cpu)

      assert Enum.all?(Nx.to_flat_list(evals_nan), fn v -> v.re == :nan end)
    end
  end

  describe "finite out-of-range float-to-int saturation" do
    test "clamps finite overflow and negative-to-unsigned values deterministically on CPU" do
      vals_f32 =
        Nx.tensor(
          [-1.0e20, -200.0, -5.0, -0.5, 0.0, 42.9, 300.0, 1.0e20, :nan, :infinity, :neg_infinity],
          type: :f32
        )

      assert Nx.Defn.jit_apply(&MathOps.cast_s8/1, [vals_f32],
               compiler: DarkFlameMaster,
               device: :cpu
             )
             |> Nx.to_flat_list() == [-128, -128, -5, 0, 0, 42, 127, 127, 0, 127, -128]

      assert Nx.Defn.jit_apply(&MathOps.cast_u8/1, [vals_f32],
               compiler: DarkFlameMaster,
               device: :cpu
             )
             |> Nx.to_flat_list() == [0, 0, 0, 0, 0, 42, 255, 255, 0, 255, 0]

      assert Nx.Defn.jit_apply(&MathOps.cast_s16/1, [vals_f32],
               compiler: DarkFlameMaster,
               device: :cpu
             )
             |> Nx.to_flat_list() == [-32768, -200, -5, 0, 0, 42, 300, 32767, 0, 32767, -32768]

      assert Nx.Defn.jit_apply(&MathOps.cast_u16/1, [vals_f32],
               compiler: DarkFlameMaster,
               device: :cpu
             )
             |> Nx.to_flat_list() == [0, 0, 0, 0, 0, 42, 300, 65535, 0, 65535, 0]

      assert Nx.Defn.jit_apply(&MathOps.cast_s32/1, [vals_f32],
               compiler: DarkFlameMaster,
               device: :cpu
             )
             |> Nx.to_flat_list() ==
               [
                 -2_147_483_648,
                 -200,
                 -5,
                 0,
                 0,
                 42,
                 300,
                 2_147_483_647,
                 0,
                 2_147_483_647,
                 -2_147_483_648
               ]

      assert Nx.Defn.jit_apply(&MathOps.cast_u32/1, [vals_f32],
               compiler: DarkFlameMaster,
               device: :cpu
             )
             |> Nx.to_flat_list() == [0, 0, 0, 0, 0, 42, 300, 4_294_967_295, 0, 4_294_967_295, 0]

      vals_f64 =
        Nx.tensor(
          [
            -1.0e25,
            -9.223372036854776e18,
            -5.0,
            9.223372036854776e18,
            1.8446744073709552e19,
            1.0e25,
            :nan
          ],
          type: :f64
        )

      assert Nx.Defn.jit_apply(&MathOps.cast_s64/1, [vals_f64],
               compiler: DarkFlameMaster,
               device: :cpu
             )
             |> Nx.to_flat_list() == [
               -9_223_372_036_854_775_808,
               -9_223_372_036_854_775_808,
               -5,
               9_223_372_036_854_775_807,
               9_223_372_036_854_775_807,
               9_223_372_036_854_775_807,
               0
             ]

      assert Nx.Defn.jit_apply(&MathOps.cast_u64/1, [vals_f64],
               compiler: DarkFlameMaster,
               device: :cpu
             )
             |> Nx.to_flat_list() == [
               0,
               0,
               0,
               9_223_372_036_854_775_808,
               18_446_744_073_709_551_615,
               18_446_744_073_709_551_615,
               0
             ]

      # Half-precision source dtypes promote cleanly through f32 without literal overflow
      vals_f16 = Nx.tensor([-1000.0, -5.0, 500.0, :nan], type: :f16)

      assert Nx.Defn.jit_apply(&MathOps.cast_u8/1, [vals_f16],
               compiler: DarkFlameMaster,
               device: :cpu
             )
             |> Nx.to_flat_list() == [0, 0, 255, 0]
    end
  end

  describe "x86_64 avxneconvert toolchain guard" do
    test "guard_avxneconvert_features/4 handles all non-AVX512VL CPUs, last-token-wins ordering, and end-to-end parse_semver" do
      assert {:ok, {1, 3}} = Toolchain.parse_semver("1.3.0")
      assert {:ok, {1, 3}} = Toolchain.parse_semver("mojo 1.3.1 (abc)")

      for cpu <- [
            "arrowlake",
            "arrowlake-s",
            "lunarlake",
            "sierraforest",
            "grandridge",
            "clearwaterforest",
            "pantherlake"
          ] do
        assert Toolchain.guard_avxneconvert_features(cpu, nil, {1, 3}, :error) ==
                 "-avxneconvert",
               "expected #{cpu} to disable avxneconvert"
      end

      assert Toolchain.guard_avxneconvert_features("arrowlake-s", "+fma", {1, 3}, :error) ==
               "+fma,-avxneconvert"

      # Idempotent when last token disables avxneconvert
      assert Toolchain.guard_avxneconvert_features(
               "arrowlake",
               "-avxneconvert",
               {1, 3},
               :error
             ) ==
               "-avxneconvert"

      assert Toolchain.guard_avxneconvert_features(
               "arrowlake",
               "+avxneconvert,-avxneconvert",
               {1, 3},
               :error
             ) == "+avxneconvert,-avxneconvert"

      # Last-token-wins: re-enabling +avxneconvert after -avxneconvert must NOT short-circuit
      assert Toolchain.guard_avxneconvert_features(
               nil,
               "-avxneconvert,+avxneconvert",
               {1, 3},
               :error
             ) == "-avxneconvert,+avxneconvert,-avxneconvert"

      assert Toolchain.guard_avxneconvert_features(
               "arrowlake",
               "-avxneconvert,+avxneconvert",
               {1, 3},
               :error
             ) == "-avxneconvert,+avxneconvert,-avxneconvert"

      assert Toolchain.guard_avxneconvert_features(
               nil,
               "+avx512vl,+avxneconvert,-avx512vl",
               {1, 3},
               :error
             ) == "+avx512vl,+avxneconvert,-avx512vl,-avxneconvert"

      # Host topology matching Silico.CPU %{host: %{arch: ...}, isa: %{features: ...}}
      al_topo = {:ok, %{host: %{arch: :x86_64}, isa: %{features: [:avx2, :avx_ne_convert]}}}

      assert Toolchain.guard_avxneconvert_features(nil, nil, {1, 3}, al_topo) ==
               "-avxneconvert"

      # Host topology WITH :avx512vl needs no guard
      spr_topo =
        {:ok, %{host: %{arch: :x86_64}, isa: %{features: [:avx2, :avx_ne_convert, :avx512vl]}}}

      assert Toolchain.guard_avxneconvert_features(nil, nil, {1, 3}, spr_topo) == nil

      # Automatically retired on Mojo >= 1.4.0
      assert Toolchain.guard_avxneconvert_features("arrowlake", nil, {1, 4}, al_topo) == nil

      # End-to-end: parse_semver("1.3.0") -> resolve_target_flags_and_effective_target
      {:ok, mojo} = Toolchain.find_mojo()
      {:ok, semver13} = Toolchain.parse_semver("1.3.0")

      assert {:ok, cpu_flags, _eff} =
               Toolchain.resolve_target_flags_and_effective_target(
                 mojo,
                 :cpu,
                 "x86_64-unknown-linux-gnu",
                 "arrowlake",
                 nil,
                 nil,
                 nil,
                 semver13
               )

      assert "--target-features" in cpu_flags
      assert "-avxneconvert" in cpu_flags

      # GPU compilation must NOT append CPU-only -avxneconvert flag
      assert {:ok, gpu_flags, _eff_gpu} =
               Toolchain.resolve_target_flags_and_effective_target(
                 mojo,
                 :gpu,
                 "x86_64-unknown-linux-gnu",
                 "arrowlake",
                 nil,
                 nil,
                 nil,
                 semver13
               )

      refute "-avxneconvert" in gpu_flags
    end

    test "x86_64 arrowlake bf16 splat kernel compiles cleanly with -avxneconvert" do
      {:ok, mojo} = Toolchain.find_mojo()
      dir = fresh_temp_dir("dfm_arrowlake_bf16")

      src =
        DarkFlameMaster.to_mojo(
          &MathOps.bf16_splat_add/2,
          [Nx.template({}, :f32), Nx.template({64}, :bf16)],
          device: :cpu
        )

      src_path = Path.join(dir, "bf16_splat.mojo")
      obj_path = Path.join(dir, "bf16_splat.o")
      File.write!(src_path, src)

      {out, rc} =
        System.cmd(
          mojo,
          [
            "build",
            "--emit",
            "object",
            "--target-triple",
            "x86_64-unknown-linux-gnu",
            "--target-cpu",
            "arrowlake",
            "--target-features",
            "-avxneconvert",
            src_path,
            "-o",
            obj_path
          ],
          stderr_to_stdout: true
        )

      assert rc == 0, "arrowlake bf16 splat compile failed: #{out}"
      assert File.regular?(obj_path)
    end
  end

  describe "live GPU numerics, Metal bf16 rounding, and FlashAttention guards" do
    @tag :gpu
    test "GPU bf16 ceil, floor, and round compile and match Nx.BinaryBackend" do
      for len <- [3, 16] do
        base =
          [-2.5, -1.25, -0.5, 0.0, 0.5, 1.25, 2.5, :nan, :infinity, :neg_infinity]
          |> Stream.cycle()
          |> Enum.take(len)

        x = Nx.tensor(base, type: :bf16)

        {got_ceil, got_floor, got_round} =
          Nx.Defn.jit_apply(&MathOps.bf16_rounding/1, [x],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert_close_list(got_ceil, Nx.ceil(x), 1.0e-3)
        assert_close_list(got_floor, Nx.floor(x), 1.0e-3)
        assert_close_list(got_round, Nx.round(x), 1.0e-3)
      end
    end

    @tag :gpu
    test "GPU acos, tanh, atan2, complex abs/div, Hermitian eigh, and ftoi saturation match reference" do
      x_acos = Nx.tensor([-2.0, -1.0, 0.0, 1.0, 2.0, :nan], type: :f32)

      got_acos =
        Nx.Defn.jit_apply(&MathOps.acos_op/1, [x_acos], compiler: DarkFlameMaster, device: :gpu)

      assert_close_list(got_acos, Nx.acos(x_acos), 1.0e-5)

      x_tanh = Nx.tensor([:nan, -8.5, 0.0, 8.5], type: :f32)

      got_tanh =
        Nx.Defn.jit_apply(&MathOps.tanh_op/1, [x_tanh], compiler: DarkFlameMaster, device: :gpu)

      [t0, t1, t2, t3] = Nx.to_flat_list(got_tanh)
      assert t0 == :nan
      assert t1 >= -1.0 and t1 <= 1.0
      assert t2 == 0.0
      assert t3 >= -1.0 and t3 <= 1.0

      y16 = Nx.tensor([3.0, -3.0, 1.0, -1.0], type: :f16)
      x16 = Nx.tensor([2.0, 2.0, -1.0, -1.0], type: :f16)

      got_atan2 =
        Nx.Defn.jit_apply(&MathOps.atan2_op/2, [y16, x16],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      assert_close_list(got_atan2, Nx.atan2(y16, x16), 2.0e-3)

      z64 = Nx.tensor([Complex.new(1.0e25, 1.0e25), Complex.new(3.0, 4.0)], type: :c64)

      {n64, d64} =
        Nx.Defn.jit_apply(&MathOps.cabs_and_cdiv/2, [z64, z64],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      [n0, n1] = Nx.to_flat_list(n64)
      assert is_number(n0) and abs(n0 - 1.4142135e25) / 1.4142135e25 < 1.0e-5
      assert_in_delta n1, 5.0, 1.0e-5
      [d0, d1] = Nx.to_flat_list(d64)
      assert_in_delta d0.re, 1.0, 1.0e-5
      assert_in_delta d0.im, 0.0, 1.0e-5
      assert_in_delta d1.re, 1.0, 1.0e-5
      assert_in_delta d1.im, 0.0, 1.0e-5

      scale = 1.0e25

      h64 =
        Nx.tensor(
          [
            [Complex.new(2.0 * scale, 0.0), Complex.new(scale, scale)],
            [Complex.new(scale, -scale), Complex.new(2.0 * scale, 0.0)]
          ],
          type: :c64
        )

      {evals, evecs} =
        Nx.Defn.jit_apply(&MathOps.eigh_op/1, [h64], compiler: DarkFlameMaster, device: :gpu)

      vals = evals |> Nx.to_flat_list() |> Enum.sort_by(& &1.re)
      expected = [(2.0 - :math.sqrt(2.0)) * scale, (2.0 + :math.sqrt(2.0)) * scale]

      for {v, e} <- Enum.zip(vals, expected) do
        assert is_number(v.re) and abs(v.re - e) / e < 1.0e-4
        assert v.im == 0.0
      end

      refute evecs |> Nx.is_nan() |> Nx.any() |> Nx.to_number() == 1

      # GPU top-binade c64 cdiv, csqrt, Hermitian eigh, and off-diagonal NaN propagation
      p127 = :math.pow(2.0, 127)
      z_top64 = Nx.tensor([Complex.new(p127, p127)], type: :c64)

      {_nt64, dt64} =
        Nx.Defn.jit_apply(&MathOps.cabs_and_cdiv/2, [z_top64, z_top64],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      [dt64_0] = Nx.to_flat_list(dt64)
      assert is_number(dt64_0.re) and abs(dt64_0.re - 1.0) < 1.0e-5
      assert is_number(dt64_0.im) and abs(dt64_0.im) < 1.0e-5

      got_sqrt64 =
        Nx.Defn.jit_apply(&MathOps.csqrt_op/1, [Nx.tensor([Complex.new(p127, 0.0)], type: :c64)],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      [sr64] = Nx.to_flat_list(got_sqrt64)
      exp_sqrt64 = :math.pow(2.0, 63.5)
      assert is_number(sr64.re) and abs(sr64.re - exp_sqrt64) / exp_sqrt64 < 1.0e-5
      assert sr64.im == 0.0

      gpu_csqrt_edges =
        Nx.concatenate([
          Nx.tensor(
            [
              Complex.new(:nan, 0.0),
              Complex.new(0.0, :nan),
              Complex.new(:nan, :infinity),
              Complex.new(-4.0, 0.0)
            ],
            type: :c64
          ),
          Nx.from_binary(<<-4.0::float-native-32, 0x80000000::unsigned-native-32>>, :c64)
          |> Nx.reshape({1})
        ])

      [g_nan_re, g_nan_im, g_nan_inf, g_pos_cut, g_neg_cut] =
        Nx.Defn.jit_apply(&MathOps.csqrt_op/1, [gpu_csqrt_edges],
          compiler: DarkFlameMaster,
          device: :gpu
        )
        |> Nx.to_flat_list()

      assert g_nan_re.re == :nan and g_nan_re.im == :nan
      assert g_nan_im.re == :nan and g_nan_im.im == :nan
      assert g_nan_inf.re == :infinity and g_nan_inf.im == :infinity
      assert g_pos_cut.re == 0.0 and abs(g_pos_cut.im - 2.0) < 1.0e-5
      assert g_neg_cut.re == 0.0 and abs(g_neg_cut.im + 2.0) < 1.0e-5

      p126 = :math.pow(2.0, 126)
      p124 = :math.pow(2.0, 124)

      h64_top =
        Nx.tensor(
          [
            [Complex.new(p126, 0.0), Complex.new(p124, 0.0)],
            [Complex.new(p124, 0.0), Complex.new(p126, 0.0)]
          ],
          type: :c64
        )

      {evals_top64, evecs_top64} =
        Nx.Defn.jit_apply(&MathOps.eigh_op/1, [h64_top], compiler: DarkFlameMaster, device: :gpu)

      vals_top64 = evals_top64 |> Nx.to_flat_list() |> Enum.sort_by(& &1.re)

      for {v, e} <- Enum.zip(vals_top64, [3.0 * p124, 5.0 * p124]) do
        assert is_number(v.re) and abs(v.re - e) / e < 1.0e-5
        assert v.im == 0.0
      end

      refute evecs_top64 |> Nx.is_nan() |> Nx.any() |> Nx.to_number() == 1

      h64_nan =
        Nx.tensor(
          [
            [Complex.new(1.0, 0.0), Complex.new(:nan, 0.0)],
            [Complex.new(:nan, 0.0), Complex.new(2.0, 0.0)]
          ],
          type: :c64
        )

      {evals_nan64, _evecs_nan64} =
        Nx.Defn.jit_apply(&MathOps.eigh_op/1, [h64_nan], compiler: DarkFlameMaster, device: :gpu)

      assert Enum.all?(Nx.to_flat_list(evals_nan64), fn v -> v.re == :nan end)

      # K == 0 fused GPU GEMM + residual (static K == 0 with normal and donated residual, plus dynamic K)
      a_k0 = Nx.tensor([[], []], type: :f32)
      b_k0 = Nx.broadcast(Nx.tensor(0.0, type: :f32), {0, 3})
      res_k0 = Nx.tensor([[1.25, -2.5, 3.75], [4.0, 5.5, -6.25]], type: :f32)

      got_k0 =
        Nx.Defn.jit_apply(&MathOps.dot_plus_res/3, [a_k0, b_k0, res_k0],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      assert_close_list(got_k0, res_k0, 1.0e-6)

      got_k0_don =
        Nx.Defn.jit_apply(&MathOps.dot_plus_res/3, [a_k0, b_k0, Nx.donatable(res_k0)],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      assert_close_list(got_k0_don, res_k0, 1.0e-6)

      # K == 0 fuses into :dot_fused and emits zero-dot epilogue rather than skipping epilogue
      g_k0_fused =
        DarkFlameMaster.to_graph(
          &MathOps.dot_plus_res/3,
          [Nx.template({2, 0}, :f32), Nx.template({0, 3}, :f32), Nx.template({2, 3}, :f32)],
          device: :gpu
        )

      assert Enum.any?(g_k0_fused.stages, &match?({:dot_fused, _}, &1))

      k0_fused_src =
        Codegen.GPU.generate(g_k0_fused, target_accelerator: "sm_120", apple_metal4_mma: false)

      assert k0_fused_src =~ "_gpu_stage_0_ep0"
      refute k0_fused_src =~ "matmul("

      dyn_k_fn =
        DarkFlameMaster.compile(
          &MathOps.dot_plus_res/3,
          [
            DarkFlameMaster.dyn({2, :k}, :f32),
            DarkFlameMaster.dyn({:k, 3}, :f32),
            Nx.template({2, 3}, :f32)
          ],
          device: :gpu
        )

      a_k2 = Nx.tensor([[1.0, 2.0], [3.0, 4.0]], type: :f32)
      b_k2 = Nx.tensor([[1.0, 0.0, -1.0], [0.5, 1.0, 2.0]], type: :f32)
      ref_k2 = Nx.add(Nx.dot(a_k2, b_k2), res_k0)
      assert_close_list(dyn_k_fn.(a_k2, b_k2, res_k0), ref_k2, 1.0e-5)

      vals_f32 = Nx.tensor([-1.0e20, -5.0, 42.9, 1.0e20, :nan], type: :f32)

      assert Nx.Defn.jit_apply(&MathOps.cast_u8/1, [vals_f32],
               compiler: DarkFlameMaster,
               device: :gpu
             )
             |> Nx.to_flat_list() == [0, 0, 42, 255, 0]
    end

    @tag :gpu
    test "Metal flash_attention does not leak masked V values on all-masked rows and handles dynamic s_q" do
      q = Nx.broadcast(Nx.tensor(0.1, type: :f32), {1, 32, 2, 64})
      k = Nx.broadcast(Nx.tensor(0.1, type: :f32), {1, 32, 2, 64})
      v = Nx.broadcast(Nx.tensor(7.5, type: :f32), {1, 32, 2, 64})
      row0 = Nx.broadcast(Nx.tensor(0, type: :u8), {1, 1, 1, 32})
      rest = Nx.broadcast(Nx.tensor(1, type: :u8), {1, 1, 31, 32})
      mask = Nx.concatenate([row0, rest], axis: 2)

      graph =
        DarkFlameMaster.to_graph(&MathOps.bshd_bias_mask_attention/4, [q, k, v, mask],
          device: :gpu
        )

      assert Enum.any?(
               graph.stages,
               &match?({:flash_attention, %{mask_kind: :bias_mask}}, &1)
             )

      out =
        Nx.Defn.jit_apply(&MathOps.bshd_bias_mask_attention/4, [q, k, v, mask],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      assert out[[0, 0, 0, 0..3]] |> Nx.is_nan() |> Nx.all() |> Nx.to_number() == 1
      assert_in_delta Nx.to_number(out[[0, 1, 0, 0]]), 7.5, 1.0e-3

      # Dynamic s_q causal attention routes s_q <= 8 through FlashDecode and matches BinaryBackend
      q_dyn = DarkFlameMaster.dyn({1, :sq, 2, 64}, :f32)

      dyn_mojo =
        DarkFlameMaster.to_mojo(&MathOps.bshd_dynamic_causal_attention/3, [q_dyn, q_dyn, q_dyn],
          device: :gpu,
          apple_metal4_mma: false
        )

      assert dyn_mojo =~ "if Int(_dim_0) <= 8:"
      assert dyn_mojo =~ "_dfm_gpu_flash_decode_split"
      # Dynamic causal prefill (s_q > 8) uses FlashAttention, not single-split FlashDecode
      refute dyn_mojo =~ ~s[comptime if _accelerator_arch().startswith("metal")]

      # Dynamic s_q decode scratch is capped by ceil(512 / (B * H_q)) and omitted when 1
      q_dyn_big = DarkFlameMaster.dyn({64, :sq, 32, 64}, :f32)

      g_dyn_big =
        DarkFlameMaster.to_graph(
          &MathOps.bshd_dynamic_causal_attention/3,
          [q_dyn_big, q_dyn_big, q_dyn_big],
          device: :gpu
        )

      assert Enum.any?(g_dyn_big.stages, &match?({:flash_attention, _}, &1))

      big_layout =
        Codegen.GPU.scratch_layout(g_dyn_big,
          target_accelerator: "sm_120",
          apple_metal4_mma: false
        )

      assert big_layout.fa_offsets == %{}

      big_src =
        Codegen.GPU.generate(g_dyn_big,
          target_accelerator: "sm_120",
          apple_metal4_mma: false
        )

      refute big_src =~ "_dfm_gpu_flash_decode_combine["

      q_dyn_med = DarkFlameMaster.dyn({2, :sq, 32, 64}, :f32)

      g_dyn_med =
        DarkFlameMaster.to_graph(
          &MathOps.bshd_dynamic_causal_attention/3,
          [q_dyn_med, q_dyn_med, q_dyn_med],
          device: :gpu
        )

      # B*H_q = 64 -> max_splits = ceil(512 / 64) = 8 (4x smaller than uncapped 32 splits)
      med_layout =
        Codegen.GPU.scratch_layout(g_dyn_med,
          target_accelerator: "sm_120",
          apple_metal4_mma: false
        )

      assert map_size(med_layout.fa_offsets) == 1
      med_bytes_at_sq1 = DarkFlameMaster.SymDim.eval(med_layout.total_bytes, {1})
      expected_8_splits = 2 * 32 * 8 * 8 * (64 * 4 + 8)
      assert med_bytes_at_sq1 <= expected_8_splits + 256
      assert med_bytes_at_sq1 < expected_8_splits * 2

      # Batched FP8 f32 GEMM includes AMD rocBLAS vendor_blas.matmul guard
      fp8_bmm_src =
        DarkFlameMaster.to_mojo(
          fn a, b -> Nx.dot(Nx.as_type(a, :f32), [2], [0], Nx.as_type(b, :f32), [1], [0]) end,
          [Nx.template({2, 16, 32}, :f8_e4m3fn), Nx.template({2, 32, 16}, :f8_e4m3fn)],
          device: :gpu,
          target_accelerator: "amdgpu:gfx1201",
          apple_metal4_mma: false
        )

      assert fp8_bmm_src =~ "vendor_blas.matmul("

      compiled =
        DarkFlameMaster.compile(&MathOps.bshd_dynamic_causal_attention/3, [q_dyn, q_dyn, q_dyn],
          device: :gpu
        )

      for sq <- [1, 4, 16] do
        qd = Nx.iota({1, sq, 2, 64}, type: :f32) |> Nx.multiply(0.001)
        kd = Nx.iota({1, sq, 2, 64}, type: :f32) |> Nx.multiply(0.001)
        vd = Nx.iota({1, sq, 2, 64}, type: :f32) |> Nx.multiply(0.002)
        got = compiled.(qd, kd, vd)
        ref = Nx.Defn.jit_apply(&MathOps.bshd_dynamic_causal_attention/3, [qd, kd, vd])
        assert_close_list(got, ref, 5.0e-3)
      end
    end
  end

  describe "multi-target GPU cross-compilation for backend guards" do
    test "CUDA/AMD bf16 and f32 vendor_blas, GPU f64 acos/asin, and dynamic FlashDecode cross-compile cleanly" do
      {:ok, mojo} = Toolchain.find_mojo()
      dir = fresh_temp_dir("dfm_gpu_guards_xcompile")
      env = mojo_cross_env()

      bf_gemm =
        DarkFlameMaster.to_mojo(
          fn a, b -> Nx.dot(a, b) end,
          [Nx.template({64, 128}, :bf16), Nx.template({128, 300}, :bf16)],
          device: :gpu
        )

      f32_gemm =
        DarkFlameMaster.to_mojo(
          fn a, b -> Nx.dot(a, b) end,
          [Nx.template({64, 128}, :f32), Nx.template({128, 300}, :f32)],
          device: :gpu
        )

      qw =
        Quantization.quantize(Nx.broadcast(Nx.tensor(0.25, type: :bf16), {300, 128}),
          bits: 4,
          group_size: 64
        )

      bf_qmm =
        DarkFlameMaster.to_mojo(
          fn x, w -> Quantization.matmul(x, w) end,
          [Nx.template({64, 128}, :bf16), qw],
          device: :gpu,
          apple_metal4_mma: false,
          cuda_w4_mma: false
        )

      q_dyn = DarkFlameMaster.dyn({1, :sq, 4, 64}, :f32)

      fa_dyn =
        DarkFlameMaster.to_mojo(
          &MathOps.bshd_dynamic_causal_attention/3,
          [q_dyn, q_dyn, q_dyn],
          device: :gpu,
          apple_metal4_mma: false
        )

      g_f64 =
        DarkFlameMaster.to_graph(
          fn x -> {Nx.acos(x), Nx.asin(x)} end,
          [Nx.template({16}, :f64)],
          device: :cpu
        )

      f64_trig = Codegen.GPU.generate(%{g_f64 | target: :gpu})

      assert bf_gemm =~ "vendor_blas.matmul"
      assert f32_gemm =~ "vendor_blas.matmul"
      assert bf_qmm =~ "vendor_blas.matmul"
      assert fa_dyn =~ "if Int(_dim_0) <= 8:"
      assert fa_dyn =~ "_dfm_gpu_flash_decode_split"
      assert f64_trig =~ "_dfm_acos"
      assert f64_trig =~ "_dfm_asin_f64"

      non_metal_targets = [
        "nvidia:sm_80",
        "nvidia:sm_89",
        "nvidia:sm_90a",
        "nvidia:sm_120a",
        "amdgpu:gfx942",
        "amdgpu:gfx1201"
      ]

      all_targets =
        if metal_compiler_available?(),
          do: non_metal_targets ++ ["metal:5"],
          else: non_metal_targets

      jobs =
        for {name, src, targets} <- [
              {"bf_gemm", bf_gemm, all_targets},
              {"f32_gemm", f32_gemm, all_targets},
              {"bf_qmm", bf_qmm, all_targets},
              {"fa_dyn", fa_dyn, all_targets},
              {"f64_trig", f64_trig, non_metal_targets}
            ],
            target <- targets do
          {name, src, target}
        end

      results =
        Task.async_stream(
          jobs,
          fn {name, src, target} ->
            safe_t = String.replace(target, ":", "_")
            src_path = Path.join(dir, "#{name}_#{safe_t}.mojo")
            obj_path = Path.join(dir, "#{name}_#{safe_t}.o")
            File.write!(src_path, src)

            {out, rc} =
              System.cmd(
                mojo,
                [
                  "build",
                  "--emit",
                  "object",
                  "--target-accelerator",
                  target,
                  src_path,
                  "-o",
                  obj_path
                ],
                env: env,
                stderr_to_stdout: true
              )

            {name, target, rc, out}
          end,
          max_concurrency: 6,
          timeout: 120_000
        )
        |> Enum.map(fn {:ok, res} -> res end)

      for {name, target, rc, out} <- results do
        assert rc == 0,
               "cross-compile failed for #{name} on #{target} (rc=#{rc}): #{String.slice(out, 0, 600)}"
      end
    end
  end
end
