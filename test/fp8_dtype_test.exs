defmodule DarkFlameMaster.FP8DtypeTest do
  use DarkFlameMaster.Case, async: false

  alias DarkFlameMaster.Backend

  for {fp8_type, special_vals, cast_vals} <- [
        {:f8_e4m3fn, [0.0, 1.5, -2.25, 16.0, -32.0, 128.0, 448.0, -448.0, :nan],
         [-1000.0, -448.0, -2.25, 0.0, 1.5, 448.0, 1000.0, :nan]},
        {:f8, [0.0, 1.5, -2.25, 16.0, -32.0, 128.0, :infinity, :neg_infinity, :nan],
         [-100_000.0, -57344.0, -2.25, 0.0, 1.5, 60000.0, 100_000.0, :nan]}
      ] do
    describe "#{fp8_type} on CPU and GPU" do
      test "from_binary, to_binary, bitcast, and cross-dtype as_type match Nx.BinaryBackend" do
        type = unquote(fp8_type)
        ref_t = Nx.tensor(unquote(special_vals), type: type, backend: Nx.BinaryBackend)
        ref_bin = Nx.to_binary(ref_t)

        for dev <- default_targets() do
          t = Nx.from_binary(ref_bin, type, backend: {Backend, device: dev})
          assert Nx.to_binary(t) == ref_bin
        end

        # Bitcast fp8 <-> u8
        assert_dfm_matches_evaluator(fn x -> Nx.bitcast(x, :u8) end, [ref_t],
          targets: [:cpu, :gpu]
        )

        # Cross-dtype casts (f32 -> fp8 -> f32, s32 -> fp8 -> f16)
        f32_in = Nx.tensor(unquote(cast_vals), type: :f32)

        assert_dfm_matches_evaluator(fn x -> Nx.as_type(x, type) end, [f32_in],
          targets: [:cpu, :gpu]
        )

        assert_dfm_matches_evaluator(
          fn x -> x |> Nx.as_type(type) |> Nx.as_type(:f32) end,
          [f32_in],
          targets: [:cpu, :gpu]
        )

        s32_in = Nx.tensor([-16, -3, 0, 1, 7, 32], type: :s32)

        assert_dfm_matches_evaluator(
          fn x -> x |> Nx.as_type(type) |> Nx.as_type(:f16) end,
          [s32_in],
          targets: [:cpu, :gpu]
        )
      end

      test "elementwise arithmetic, math, comparisons, select, clip, and special predicates match evaluator" do
        type = unquote(fp8_type)
        a = Nx.tensor([1.0, -2.0, 3.5, 0.5, -1.5, 4.0, 2.5, -0.5], type: type)
        b = Nx.tensor([0.5, 1.5, -1.0, 2.0, 1.5, -2.0, 0.5, 1.0], type: type)

        assert_dfm_matches_evaluator(
          fn x, y ->
            sum = Nx.add(x, y)
            diff = Nx.subtract(x, y)
            prod = Nx.multiply(sum, diff)
            quot = Nx.divide(x, Nx.add(Nx.abs(y), Nx.tensor(1.0, type: type)))
            {prod, quot, Nx.negate(x), Nx.clip(x, -1.5, 2.5)}
          end,
          [a, b],
          targets: [:cpu, :gpu]
        )

        pos = Nx.tensor([0.25, 0.5, 1.0, 2.0, 4.0, 0.125, 1.5, 3.0], type: type)

        assert_dfm_matches_evaluator(
          fn x -> {Nx.exp(x), Nx.log(x), Nx.sqrt(x), Nx.tanh(x), Nx.sigmoid(x)} end,
          [pos],
          targets: [:cpu, :gpu]
        )

        special = Nx.tensor(unquote(special_vals), type: type)

        assert_dfm_matches_evaluator(
          fn x ->
            {
              Nx.is_nan(x),
              Nx.is_infinity(x),
              Nx.greater(x, Nx.tensor(0.0, type: type)),
              Nx.select(
                Nx.greater(x, Nx.tensor(0.0, type: type)),
                x,
                Nx.tensor(-1.0, type: type)
              )
            }
          end,
          [special],
          targets: [:cpu, :gpu]
        )
      end

      test "reductions, argmax, sort, dot, batched dot, conv, window, transpose, slice, and dynamic compile match evaluator" do
        type = unquote(fp8_type)

        m =
          Nx.tensor(
            [
              [1.0, -2.0, 3.0, 0.5],
              [0.5, 4.0, -1.0, 2.0],
              [-1.5, 0.25, 2.5, -0.5]
            ],
            type: type
          )

        assert_dfm_matches_evaluator(
          fn x ->
            {
              Nx.sum(x, axes: [1]),
              Nx.reduce_max(x, axes: [1]),
              Nx.reduce_min(x, axes: [0]),
              Nx.argmax(x, axis: 1),
              Nx.argmin(x, axis: 1),
              Nx.sort(x, axis: 1),
              Nx.argsort(x, axis: 1)
            }
          end,
          [m],
          targets: [:cpu, :gpu]
        )

        # 2D dot and batched dot
        rhs =
          Nx.tensor(
            [
              [1.0, 0.5],
              [-0.5, 1.0],
              [0.25, -0.25],
              [1.0, 0.5]
            ],
            type: type
          )

        assert_dfm_matches_evaluator(&Nx.dot/2, [m, rhs], targets: [:cpu, :gpu])

        ba = Nx.broadcast(m, {2, 3, 4})
        bb = Nx.broadcast(rhs, {2, 4, 2})

        assert_dfm_matches_evaluator(
          fn x, y -> Nx.dot(x, [2], [0], y, [1], [0]) end,
          [ba, bb],
          targets: [:cpu, :gpu]
        )

        # Transpose, slice, concatenate, window_max, conv
        assert_dfm_matches_evaluator(
          fn x ->
            t = Nx.transpose(x)
            s = Nx.slice(t, [0, 0], [2, 3])
            Nx.concatenate([s, s], axis: 0)
          end,
          [m],
          targets: [:cpu, :gpu]
        )

        img = Nx.iota({1, 1, 4, 4}, type: :s32) |> Nx.as_type(type)
        ker = Nx.tensor([[[[1.0, 0.5], [-0.5, 1.0]]]], type: type)

        assert_dfm_matches_evaluator(
          fn x, k -> {Nx.conv(x, k), Nx.window_max(x, {1, 1, 2, 2}, strides: [1, 1, 2, 2])} end,
          [img, ker],
          targets: [:cpu, :gpu]
        )

        # Eager DarkFlameMaster.Backend on both CPU and GPU
        for dev <- default_targets() do
          bt = Nx.backend_copy(m, {Backend, device: dev})
          res = Nx.add(bt, Nx.tensor(1.0, type: type, backend: {Backend, device: dev}))
          assert %Backend{device: ^dev} = res.data
          expected = Nx.add(m, Nx.tensor(1.0, type: type, backend: Nx.BinaryBackend))
          assert Nx.to_binary(res) == Nx.to_binary(expected)
        end

        # Semi-dynamic compilation with FP8
        for target <- default_targets() do
          compiled =
            DarkFlameMaster.compile(
              fn x ->
                Nx.add(Nx.multiply(x, Nx.tensor(2.0, type: type)), Nx.tensor(0.5, type: type))
              end,
              [DarkFlameMaster.dyn({:n, 4}, type)],
              device: target
            )

          r1 = compiled.(m)
          e1 = Nx.add(Nx.multiply(m, Nx.tensor(2.0, type: type)), Nx.tensor(0.5, type: type))
          assert_all_close(Nx.as_type(r1, :f32), Nx.as_type(e1, :f32), atol: 0.25, rtol: 0.25)

          m2 = Nx.concatenate([m, m], axis: 0)
          r2 = compiled.(m2)
          e2 = Nx.add(Nx.multiply(m2, Nx.tensor(2.0, type: type)), Nx.tensor(0.5, type: type))
          assert_all_close(Nx.as_type(r2, :f32), Nx.as_type(e2, :f32), atol: 0.25, rtol: 0.25)
        end
      end
    end
  end

  test "f8_e4m3fn saturates +/-infinity to +/-448.0 consistently across CPU, GPU, and Nx.BinaryBackend" do
    inf_t = Nx.tensor([:infinity, :neg_infinity, :nan, 448.0, -448.0], type: :f32)
    ref_e4 = Nx.as_type(inf_t, :f8_e4m3fn)
    ref_f32 = Nx.as_type(ref_e4, :f32) |> Nx.to_flat_list()

    assert Enum.take(ref_f32, 2) == [448.0, -448.0]

    for target <- default_targets() do
      got_e4 =
        Nx.Defn.jit_apply(fn x -> Nx.as_type(x, :f8_e4m3fn) end, [inf_t],
          compiler: DarkFlameMaster,
          device: target
        )

      got_bytes = Nx.to_binary(got_e4) |> :binary.bin_to_list()
      assert Enum.at(got_bytes, 0) == 0x7E
      assert Enum.at(got_bytes, 1) == 0xFE
      assert Bitwise.band(Enum.at(got_bytes, 2), 0x7F) == 0x7F
      assert Enum.at(got_bytes, 3) == 0x7E
      assert Enum.at(got_bytes, 4) == 0xFE

      got_f32 =
        Nx.Defn.jit_apply(fn x -> x |> Nx.as_type(:f8_e4m3fn) |> Nx.as_type(:f32) end, [inf_t],
          compiler: DarkFlameMaster,
          device: target
        )
        |> Nx.to_flat_list()

      assert Enum.take(got_f32, 2) == [448.0, -448.0]
      assert Enum.at(got_f32, 2) == :nan
    end
  end

  test "Types.format_literal encodes FP8 literals with exact round-to-nearest-even" do
    alias DarkFlameMaster.Types

    # E5M2 RNE + exponent carry
    assert Types.format_literal(1.24, {:f, 8}) == "bitcast[DType.float8_e5m2, 1](UInt8(0x3D))"
    assert Types.format_literal(1.9, {:f, 8}) == "bitcast[DType.float8_e5m2, 1](UInt8(0x40))"
    assert Types.format_literal(-1.9, {:f, 8}) == "bitcast[DType.float8_e5m2, 1](UInt8(0xC0))"
    assert Types.format_literal(1.0e50, {:f, 8}) == "bitcast[DType.float8_e5m2, 1](UInt8(0x7C))"

    # E4M3FN RNE + subnormal-to-normal carry + normal exponent carry
    assert Types.format_literal(1.95, {:f8_e4m3fn, 8}) ==
             "bitcast[DType.float8_e4m3fn, 1](UInt8(0x40))"

    assert Types.format_literal(0.015, {:f8_e4m3fn, 8}) ==
             "bitcast[DType.float8_e4m3fn, 1](UInt8(0x08))"

    assert Types.format_literal(9.765625e-4, {:f8_e4m3fn, 8}) ==
             "bitcast[DType.float8_e4m3fn, 1](UInt8(0x00))"

    assert Types.format_literal(0.0029296875, {:f8_e4m3fn, 8}) ==
             "bitcast[DType.float8_e4m3fn, 1](UInt8(0x02))"

    assert Types.format_literal(1.0e50, {:f8_e4m3fn, 8}) ==
             "bitcast[DType.float8_e4m3fn, 1](UInt8(0x7E))"
  end
end
