defmodule DarkFlameMaster.Metal4JitParityTest do
  use ExUnit.Case, async: false

  import Nx.Defn

  alias DarkFlameMaster.{Backend, Coordinator, Dynamic, GPU, Metal4Plan}
  alias DarkFlameMaster.Codegen.MSL.Elementwise, as: MSLElementwise
  alias DarkFlameMaster.Codegen.MSL.Ops, as: MSLOps
  alias DarkFlameMaster.GPU.JIT.IR

  defmodule TransientJitBackend do
    @behaviour DarkFlameMaster.GPU.JIT.Backend

    @impl true
    def name, do: :metal

    @impl true
    def toolchain_id(_info), do: "transient_mock_tc"

    @impl true
    def emit(ir), do: DarkFlameMaster.GPU.JIT.Metal.emit(ir)

    @impl true
    def compile(gpu_ctx, kernel, archive) do
      case :persistent_term.get({__MODULE__, :mode}, :transient) do
        :transient -> {:error, "out of memory"}
        :compile -> {:error, {:compile, "syntax error"}}
        :metal -> DarkFlameMaster.GPU.JIT.Metal.compile(gpu_ctx, kernel, archive)
      end
    end
  end

  @gpu_backend {Backend, device: :gpu}

  defmodule Ops do
    import Nx.Defn

    defn fused_chain_f(x, y, z) do
      a = Nx.add(Nx.multiply(x, y), z)
      b = Nx.sigmoid(a)
      Nx.subtract(Nx.multiply(a, b), Nx.rsqrt(Nx.add(Nx.abs(x), 1.0)))
    end

    defn special_math_a(x) do
      {
        Nx.erf(x),
        Nx.erfc(x),
        Nx.expm1(x),
        Nx.log1p(Nx.add(Nx.abs(x), 0.1)),
        Nx.tanh(x),
        Nx.sinh(x),
        Nx.cosh(x)
      }
    end

    defn special_math_b(x, y) do
      {
        Nx.atan2(x, y),
        Nx.pow(x, y),
        Nx.pow(x, 2.0),
        Nx.pow(x, 3.0),
        Nx.round(x),
        Nx.cbrt(x),
        Nx.remainder(x, y)
      }
    end

    defn erf_inv_op(x) do
      Nx.erf_inv(x)
    end

    defn trig_and_bounds(x) do
      {
        Nx.sin(x),
        Nx.cos(x),
        Nx.tan(x),
        Nx.asin(x),
        Nx.acos(x),
        Nx.atan(x),
        Nx.asinh(x),
        Nx.acosh(Nx.add(Nx.abs(x), 1.0)),
        Nx.atanh(Nx.multiply(x, 0.5)),
        Nx.ceil(x),
        Nx.floor(x),
        Nx.sign(x)
      }
    end

    defn fmax_fmin_select(a, b, pred) do
      {
        Nx.max(a, b),
        Nx.min(a, b),
        Nx.select(pred, a, b),
        Nx.clip(a, -2.0, 2.0)
      }
    end

    defn cmp_and_logic(a, b) do
      {
        Nx.equal(a, b),
        Nx.not_equal(a, b),
        Nx.greater(a, b),
        Nx.less(a, b),
        Nx.greater_equal(a, b),
        Nx.less_equal(a, b),
        Nx.logical_and(a, b),
        Nx.logical_or(a, b),
        Nx.logical_xor(a, b),
        Nx.is_nan(a),
        Nx.is_infinity(a)
      }
    end

    defn int_signed_ops(a, b, sh) do
      {
        Nx.add(a, b),
        Nx.subtract(a, b),
        Nx.multiply(a, b),
        Nx.negate(a),
        Nx.abs(a),
        Nx.quotient(a, b),
        Nx.remainder(a, b),
        Nx.bitwise_and(a, b),
        Nx.bitwise_or(a, b),
        Nx.bitwise_xor(a, b),
        Nx.bitwise_not(a),
        Nx.left_shift(a, sh),
        Nx.right_shift(a, sh),
        Nx.count_leading_zeros(a),
        Nx.population_count(a),
        Nx.sign(a)
      }
    end

    defn int_unsigned_ops(a, b, sh) do
      {
        Nx.add(a, b),
        Nx.subtract(a, b),
        Nx.multiply(a, b),
        Nx.quotient(a, b),
        Nx.remainder(a, b),
        Nx.bitwise_and(a, b),
        Nx.bitwise_or(a, b),
        Nx.bitwise_xor(a, b),
        Nx.bitwise_not(a),
        Nx.left_shift(a, sh),
        Nx.right_shift(a, sh),
        Nx.count_leading_zeros(a),
        Nx.population_count(a),
        Nx.sign(a)
      }
    end

    defn geglu_split(x) do
      n = div(Nx.axis_size(x, -1), 2)
      gate = Nx.slice_along_axis(x, 0, n, axis: -1)
      up = Nx.slice_along_axis(x, n, n, axis: -1)
      c = 0.7978845608028654
      gelu = 0.5 * gate * (1.0 + Nx.tanh(c * (gate + 0.044715 * gate * gate * gate)))
      gelu * up
    end

    defn reglu_split_bias(x, bias) do
      n = div(Nx.axis_size(x, -1), 2)
      gate = Nx.slice_along_axis(x, 0, n, axis: -1)
      up = Nx.slice_along_axis(x, n, n, axis: -1)
      Nx.multiply(Nx.max(gate, 0.0), up) + bias
    end

    defn swiglu_split(x) do
      n = div(Nx.axis_size(x, -1), 2)
      gate = Nx.slice_along_axis(x, 0, n, axis: -1)
      up = Nx.slice_along_axis(x, n, n, axis: -1)
      gate * Nx.sigmoid(gate) * up
    end

    defn multi_out_donated(x, y) do
      {Nx.add(Nx.multiply(x, 2.0), y), Nx.subtract(x, Nx.multiply(y, 0.5))}
    end

    defn dual_donated(x, y) do
      {Nx.add(x, 1.0), Nx.multiply(y, 3.0)}
    end

    defn cyclic_donated(x, y) do
      {Nx.add(x, y), Nx.subtract(y, x)}
    end

    defn bf16_rounding_chain(a, b, c) do
      t = Nx.add(a, b)
      Nx.multiply(t, c)
    end

    defn bcast_nd(a, b, c) do
      Nx.add(Nx.multiply(a, b), c)
    end

    defn dyn_fused_bcast(x, scale) do
      # Uses runtime shape polymorphism + broadcasting + special math
      y = Nx.add(Nx.multiply(x, scale), Nx.sin(x))
      Nx.tanh(y)
    end

    defn sixteen_buf_multi_out(x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13) do
      o0 = x0 + x1 + x2 + x3 + x4 + x5 + x6
      o1 = x7 + x8 + x9 + x10 + x11 + x12 + x13
      {o0, o1}
    end

    defn fifteen_in_single_out(x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14) do
      s1 = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7
      s2 = x8 + x9 + x10 + x11 + x12 + x13 + x14
      Nx.multiply(s1, s2)
    end

    defn fourteen_in_donated_chain(
           x0,
           x1,
           x2,
           x3,
           x4,
           x5,
           x6,
           x7,
           x8,
           x9,
           x10,
           x11,
           x12,
           x13
         ) do
      a = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + x10 + x11 + x12
      b = a + x13
      {a, b}
    end
  end

  defp metal4_test_enabled? do
    _ = GPU.context()
    info = GPU.metal4_bridge_info()

    if System.get_env("DFM_REQUIRE_METAL4") == "1" do
      true
    else
      info.compiled == true and info.available == true and info.enabled == true and
        info.jit_ok == true
    end
  end

  defp mojo_gpu_enabled? do
    System.get_env("MTL_SHADER_VALIDATION") != "1"
  end

  defp to_gpu(t), do: Nx.backend_transfer(t, @gpu_backend)
  defp to_cpu(t), do: Nx.backend_copy(t, Nx.BinaryBackend)

  defp compile_m4_jit(fun, args, opts \\ []) do
    DarkFlameMaster.compile(
      fun,
      args,
      Keyword.merge([device: :gpu, metal4_native: true, gpu_jit: true], opts)
    )
  end

  defp compile_mojo(fun, args, opts \\ []) do
    DarkFlameMaster.compile(
      fun,
      args,
      Keyword.merge([device: :gpu, metal4_native: false], opts)
    )
  end

  defp run_m4_jit!(fun, args, opts \\ []) do
    compiled = compile_m4_jit(fun, args, opts)
    b = GPU.metal4_bridge_info()
    res = apply(compiled, args)
    a = GPU.metal4_bridge_info()

    assert a.exec_count > b.exec_count, "expected native Metal 4 execution"
    assert a.fallback_count == b.fallback_count, "unexpected fallback to Mojo"
    assert a.queue_switch_count == b.queue_switch_count, "unexpected queue switch"
    {res, a.jit_dispatch_count - b.jit_dispatch_count}
  end

  defp assert_close_or_nan(actual, expected, opts \\ []) do
    atol = Keyword.get(opts, :atol, 1.0e-5)
    rtol = Keyword.get(opts, :rtol, 1.0e-5)
    check_sign_zero? = Keyword.get(opts, :check_sign_zero?, false)

    a_cpu = to_cpu(actual)
    e_cpu = to_cpu(expected)
    assert Nx.type(a_cpu) == Nx.type(e_cpu)
    assert Nx.shape(a_cpu) == Nx.shape(e_cpu)

    type = Nx.type(a_cpu)

    cond do
      elem(type, 0) in [:s, :u] ->
        assert Nx.to_binary(a_cpu) == Nx.to_binary(e_cpu),
               "integer mismatch for #{inspect(type)}: got #{inspect(Nx.to_flat_list(a_cpu))} vs #{inspect(Nx.to_flat_list(e_cpu))}"

      true ->
        a_list = Nx.to_flat_list(Nx.as_type(a_cpu, :f32))
        e_list = Nx.to_flat_list(Nx.as_type(e_cpu, :f32))

        a_bits =
          if check_sign_zero? and type == {:f, 32} do
            for <<u::unsigned-little-32 <- Nx.to_binary(a_cpu)>>, do: u
          else
            List.duplicate(nil, length(a_list))
          end

        e_bits =
          if check_sign_zero? and type == {:f, 32} do
            for <<u::unsigned-little-32 <- Nx.to_binary(e_cpu)>>, do: u
          else
            List.duplicate(nil, length(e_list))
          end

        Enum.zip([a_list, e_list, a_bits, e_bits])
        |> Enum.with_index()
        |> Enum.each(fn {{av, ev, ab, eb}, idx} ->
          cond do
            av == :nan and ev == :nan ->
              :ok

            av == :infinity and ev == :infinity ->
              :ok

            av == :neg_infinity and ev == :neg_infinity ->
              :ok

            is_number(av) and is_number(ev) ->
              if check_sign_zero? and av == 0.0 and ev == 0.0 and ab != nil and eb != nil do
                assert ab == eb,
                       "signed zero mismatch at idx #{idx}: got 0x#{Integer.to_string(ab, 16)} vs 0x#{Integer.to_string(eb, 16)}"
              end

              diff = abs(av - ev)
              tol = atol + rtol * abs(ev)

              assert diff <= tol,
                     "mismatch at idx #{idx} (#{inspect(type)}): actual=#{inspect(av)} expected=#{inspect(ev)} diff=#{diff} tol=#{tol}"

            true ->
              flunk(
                "value class mismatch at idx #{idx}: actual=#{inspect(av)} expected=#{inspect(ev)}"
              )
          end
        end)
    end
  end

  defp assert_tuple_close(actual, expected, opts \\ []) do
    a_elems = Tuple.to_list(actual)
    e_elems = Tuple.to_list(expected)
    assert length(a_elems) == length(e_elems)

    Enum.zip(a_elems, e_elems)
    |> Enum.each(fn {a, e} -> assert_close_or_nan(a, e, opts) end)
  end

  defp rand_tensor(shape, type, seed, scale) do
    key = Nx.Random.key(seed)
    {t, _} = Nx.Random.normal(key, 0.0, scale, shape: shape, type: :f32)
    Nx.as_type(t, type)
  end

  describe "fused elementwise DAGs across all float dtypes and special math" do
    @tag :gpu
    test "fused multi-op chains match BinaryBackend and Mojo across f32, f16, bf16" do
      if metal4_test_enabled?() do
        for {type, tol} <- [{{:f, 32}, 1.0e-5}, {{:f, 16}, 2.0e-3}, {{:bf, 16}, 2.0e-2}] do
          x = rand_tensor({17, 19}, type, 101, 0.8)
          y = rand_tensor({17, 19}, type, 102, 0.8)
          z = rand_tensor({17, 19}, type, 103, 0.5)

          {xg, yg, zg} = {to_gpu(x), to_gpu(y), to_gpu(z)}
          {out, jit_dispatches} = run_m4_jit!(&Ops.fused_chain_f/3, [xg, yg, zg])
          assert jit_dispatches >= 1

          ref_cpu = Ops.fused_chain_f(x, y, z)
          assert_close_or_nan(out, ref_cpu, atol: tol, rtol: tol)

          if mojo_gpu_enabled?() do
            ref_mojo = compile_mojo(&Ops.fused_chain_f/3, [xg, yg, zg]).(xg, yg, zg)
            assert_close_or_nan(out, ref_mojo, atol: tol, rtol: tol)
          end
        end
      end
    end

    @tag :gpu
    test "preserves per-DAG-node bf16 and f16 rounding points" do
      if metal4_test_enabled?() do
        for type <- [{:bf, 16}, {:f, 16}] do
          # Chosen values where intermediate bf16/f16 rounding of (a + b) changes (a + b) * c
          a = Nx.tensor([1.0, 100.0, -3.5, 0.001953125, 64.0, 0.1, -0.3, 12.25], type: type)

          b =
            Nx.tensor([0.00390625, 0.25, 0.0078125, 0.0001, 0.125, 0.2, 0.7, 0.03125], type: type)

          c = Nx.tensor([3.0, 1.5, -2.25, 17.0, 0.75, 5.0, -4.0, 2.5], type: type)

          {ag, bg, cg} = {to_gpu(a), to_gpu(b), to_gpu(c)}
          {out, jit_d} = run_m4_jit!(&Ops.bf16_rounding_chain/3, [ag, bg, cg])
          assert jit_d >= 1

          if mojo_gpu_enabled?() do
            ref_mojo = compile_mojo(&Ops.bf16_rounding_chain/3, [ag, bg, cg]).(ag, bg, cg)
            assert Nx.to_binary(to_cpu(out)) == Nx.to_binary(to_cpu(ref_mojo))
          end
        end
      end
    end

    @tag :gpu
    test "special math (erf, erfc, expm1, log1p, erf_inv, tanh, sinh, cosh, atan2, pow, round, cbrt, frem) matches BinaryBackend and Mojo including edge values" do
      if metal4_test_enabled?() do
        # Include signed zeros, subnormals, tiny values, tails, +/-Inf, NaN
        neg_zero_f32 = Nx.bitcast(Nx.tensor([0x80000000], type: :u32), :f32)
        subnorm_f32 = Nx.bitcast(Nx.tensor([0x00000001], type: :u32), :f32)

        xs =
          Nx.concatenate([
            Nx.tensor(
              [
                -10.5,
                -5.0,
                -2.5,
                -1.1,
                -0.84375,
                -0.5,
                -1.0e-5,
                -1.0e-7,
                0.0,
                1.0e-7,
                1.0e-5,
                0.25,
                0.84375,
                1.0,
                1.25,
                2.85,
                5.0,
                10.5,
                :infinity,
                :neg_infinity,
                :nan
              ],
              type: :f32
            ),
            neg_zero_f32,
            subnorm_f32
          ])

        xsg = to_gpu(xs)
        {out_a, jit_a} = run_m4_jit!(&Ops.special_math_a/1, [xsg])
        assert jit_a >= 1

        # Compare erf, erfc, expm1, log1p, sinh, cosh against BinaryBackend on full corpus
        # (including +/-Inf, +/-0, NaN); compare tanh against IEEE endpoints on +/-Inf since
        # Nx.BinaryBackend delegates tanh to Complex.tanh which returns NaN on +/-Inf.
        {m_erf, m_erfc, m_expm1, m_log1p, m_tanh, m_sinh, m_cosh} = out_a
        {c_erf, c_erfc, c_expm1, c_log1p, _c_tanh, c_sinh, c_cosh} = Ops.special_math_a(xs)
        assert_close_or_nan(m_erf, c_erf, atol: 1.0e-5, rtol: 1.0e-5, check_sign_zero?: true)
        assert_close_or_nan(m_erfc, c_erfc, atol: 1.0e-5, rtol: 1.0e-5)
        assert_close_or_nan(m_expm1, c_expm1, atol: 1.0e-5, rtol: 1.0e-5)
        assert_close_or_nan(m_log1p, c_log1p, atol: 1.0e-5, rtol: 1.0e-5)
        assert_close_or_nan(m_sinh, c_sinh, atol: 1.0e-5, rtol: 1.0e-5, check_sign_zero?: true)
        assert_close_or_nan(m_cosh, c_cosh, atol: 1.0e-5, rtol: 1.0e-5)

        # Verify IEEE signed-zero preservation on expm1(-0.0) == -0.0
        expm1_bits = for <<u::unsigned-little-32 <- Nx.to_binary(to_cpu(m_expm1))>>, do: u
        assert Enum.at(expm1_bits, 21) == 0x80000000

        # Verify tanh IEEE endpoints (+Inf -> +1, -Inf -> -1, NaN -> NaN, -0.0 -> -0.0, tiny |x| passthrough)
        tanh_vals = Nx.to_flat_list(to_cpu(m_tanh))
        assert Enum.at(tanh_vals, 18) == 1.0
        assert Enum.at(tanh_vals, 19) == -1.0
        assert Enum.at(tanh_vals, 20) == :nan

        assert_close_or_nan(Nx.slice(to_cpu(m_tanh), [0], [18]), Nx.tanh(Nx.slice(xs, [0], [18])),
          atol: 1.0e-5,
          rtol: 1.0e-5
        )

        if mojo_gpu_enabled?() do
          ref_a_mojo = compile_mojo(&Ops.special_math_a/1, [xsg]).(xsg)

          assert_tuple_close(out_a, ref_a_mojo,
            atol: 1.0e-5,
            rtol: 1.0e-5,
            check_sign_zero?: true
          )
        end

        # erf_inv across (-1, 1), endpoints, out-of-domain, +/-0, NaN
        ei_x =
          Nx.concatenate([
            Nx.tensor([-1.5, -1.0, -0.999, -0.75, -0.25, 0.0, 0.25, 0.75, 0.999, 1.0, 1.5, :nan],
              type: :f32
            ),
            neg_zero_f32
          ])

        ei_g = to_gpu(ei_x)
        {ei_out, jit_ei} = run_m4_jit!(&Ops.erf_inv_op/1, [ei_g])
        assert jit_ei >= 1
        ei_list = Nx.to_flat_list(to_cpu(ei_out))
        assert Enum.at(ei_list, 0) == :nan
        assert Enum.at(ei_list, 1) == :neg_infinity
        assert Enum.at(ei_list, 9) == :infinity
        assert Enum.at(ei_list, 10) == :nan
        assert Enum.at(ei_list, 11) == :nan

        assert_close_or_nan(
          Nx.slice(to_cpu(ei_out), [2], [7]),
          Ops.erf_inv_op(Nx.slice(ei_x, [2], [7])),
          atol: 1.0e-4,
          rtol: 1.0e-4
        )

        if mojo_gpu_enabled?() do
          ei_mojo = compile_mojo(&Ops.erf_inv_op/1, [ei_g]).(ei_g)
          assert_close_or_nan(ei_out, ei_mojo, atol: 1.0e-5, rtol: 1.0e-5)
        end

        # Binary special math: atan2 quadrants, pow (negative bases, int/non-int/NaN/Inf/0), round ties-away, cbrt, frem
        p_a =
          Nx.concatenate([
            Nx.tensor(
              [
                -2.0,
                -2.0,
                -2.0,
                2.5,
                -2.5,
                3.5,
                -3.5,
                0.0,
                0.0,
                1.0,
                :nan,
                -1.0,
                :infinity,
                :neg_infinity,
                7.25,
                -7.25
              ],
              type: :f32
            ),
            neg_zero_f32,
            neg_zero_f32
          ])

        p_b =
          Nx.concatenate([
            Nx.tensor(
              [
                3.0,
                2.0,
                0.5,
                1.5,
                -1.5,
                2.0,
                -2.0,
                0.0,
                -3.0,
                :nan,
                0.0,
                :infinity,
                2.0,
                3.0,
                2.5,
                -2.5
              ],
              type: :f32
            ),
            Nx.tensor([3.0], type: :f32),
            neg_zero_f32
          ])

        {pag, pbg} = {to_gpu(p_a), to_gpu(p_b)}
        {out_b, jit_b} = run_m4_jit!(&Ops.special_math_b/2, [pag, pbg])
        assert jit_b >= 1

        if mojo_gpu_enabled?() do
          ref_b_mojo = compile_mojo(&Ops.special_math_b/2, [pag, pbg]).(pag, pbg)
          assert_tuple_close(out_b, ref_b_mojo, atol: 1.0e-5, rtol: 1.0e-5)
        else
          # Verify pow special cases, round ties away from zero, cbrt, and frem directly
          # (Complex.pow in Nx.BinaryBackend crashes on negative float base with float exponent)
          {_, pow_m4, pow2_m4, pow3_m4, r_m4, cbrt_m4, frem_m4} = out_b
          pow_l = Nx.to_flat_list(to_cpu(pow_m4))
          assert_in_delta Enum.at(pow_l, 0), -8.0, 1.0e-5
          assert_in_delta Enum.at(pow_l, 1), 4.0, 1.0e-5
          assert Enum.at(pow_l, 2) == :nan
          assert Enum.at(pow_l, 7) == 1.0
          assert Enum.at(pow_l, 8) == :infinity
          assert Enum.at(pow_l, 9) == :nan
          assert Enum.at(pow_l, 10) == :nan
          assert Enum.at(pow_l, 11) == 1.0
          assert_close_or_nan(pow2_m4, Nx.multiply(p_a, p_a), atol: 1.0e-5, rtol: 1.0e-5)

          assert_close_or_nan(pow3_m4, Nx.multiply(Nx.multiply(p_a, p_a), p_a),
            atol: 1.0e-5,
            rtol: 1.0e-5
          )

          assert_close_or_nan(r_m4, Nx.round(p_a), atol: 0.0, rtol: 0.0)
          assert_close_or_nan(cbrt_m4, Nx.cbrt(p_a), atol: 1.0e-5, rtol: 1.0e-5)

          assert_close_or_nan(
            Nx.slice(to_cpu(frem_m4), [0], [7]),
            Nx.remainder(Nx.slice(p_a, [0], [7]), Nx.slice(p_b, [0], [7])),
            atol: 1.0e-5,
            rtol: 1.0e-5
          )

          assert Enum.at(Nx.to_flat_list(to_cpu(frem_m4)), 7) == :nan
        end

        # Trig & bounds (include out-of-domain +/-1.5 for asin/acos -> NaN)
        tx_in = Nx.tensor([-0.9, -0.5, 0.0, 0.5, 0.9], type: :f32)
        tx = Nx.concatenate([tx_in, Nx.tensor([-1.5, -1.0, 1.0, 1.5, :nan], type: :f32)])
        txg = to_gpu(tx)
        {out_t, jit_t} = run_m4_jit!(&Ops.trig_and_bounds/1, [txg])
        assert jit_t >= 1

        # In-domain [-0.9..0.9] compared against BinaryBackend (Complex.asin returns Complex on |x|>1)
        out_t_in =
          out_t
          |> Tuple.to_list()
          |> Enum.map(&Nx.slice(to_cpu(&1), [0], [5]))
          |> List.to_tuple()

        assert_tuple_close(out_t_in, Ops.trig_and_bounds(tx_in), atol: 1.0e-5, rtol: 1.0e-5)

        # Out-of-domain asin/acos must return NaN
        {_, _, _, m_asin, m_acos, _, _, _, _, _, _, _} = out_t
        asin_l = Nx.to_flat_list(to_cpu(m_asin))
        acos_l = Nx.to_flat_list(to_cpu(m_acos))

        assert Enum.at(asin_l, 5) == :nan and Enum.at(asin_l, 8) == :nan and
                 Enum.at(asin_l, 9) == :nan

        assert Enum.at(acos_l, 5) == :nan and Enum.at(acos_l, 8) == :nan and
                 Enum.at(acos_l, 9) == :nan

        if mojo_gpu_enabled?() do
          ref_t_mojo = compile_mojo(&Ops.trig_and_bounds/1, [txg]).(txg)
          assert_tuple_close(out_t, ref_t_mojo, atol: 1.0e-5, rtol: 1.0e-5)
        end

        # Signed-zero quadrants for atan2, log(+/-0, -1), rsqrt(+/-0), exp(+/-inf, NaN)
        pos0 = Nx.tensor([0.0], type: :f32)
        neg0 = neg_zero_f32

        ay =
          Nx.concatenate([
            pos0,
            neg0,
            pos0,
            neg0,
            Nx.tensor([1.0, -1.0, :infinity, :neg_infinity], type: :f32)
          ])

        ax =
          Nx.concatenate([
            pos0,
            pos0,
            neg0,
            neg0,
            Nx.tensor([:infinity, :neg_infinity, :infinity, :neg_infinity], type: :f32)
          ])

        quad_fn = fn y, x -> {Nx.atan2(y, x), Nx.rsqrt(y), Nx.log(y), Nx.exp(x)} end
        {ayg, axg} = {to_gpu(ay), to_gpu(ax)}
        {out_q, jit_q} = run_m4_jit!(quad_fn, [ayg, axg])
        assert jit_q >= 1

        if mojo_gpu_enabled?() do
          ref_q_mojo = compile_mojo(quad_fn, [ayg, axg]).(ayg, axg)

          assert_tuple_close(out_q, ref_q_mojo,
            atol: 1.0e-5,
            rtol: 1.0e-5,
            check_sign_zero?: true
          )
        else
          {_q_atan2, q_rsqrt, q_log, q_exp} = out_q
          # rsqrt(+0) == +inf, rsqrt(-0) == -inf; log(+0) == -inf, log(-0) == -inf
          assert Enum.take(Nx.to_flat_list(to_cpu(q_rsqrt)), 2) == [:infinity, :neg_infinity]
          assert Enum.take(Nx.to_flat_list(to_cpu(q_log)), 2) == [:neg_infinity, :neg_infinity]
          assert Enum.at(Nx.to_flat_list(to_cpu(q_exp)), 5) == 0.0
        end

        # Half/bfloat16 special math promotion parity
        for {type, tol} <- [{{:f, 16}, 3.0e-3}, {{:bf, 16}, 3.0e-2}] do
          hx = Nx.tensor([-2.0, -0.5, 0.0, 0.5, 1.5, 3.0, :nan], type: type)
          hxg = to_gpu(hx)

          h_fn = fn v ->
            {Nx.erf(v), Nx.erfc(v), Nx.expm1(v), Nx.log1p(Nx.abs(v)), Nx.tanh(v), Nx.round(v)}
          end

          {h_out, h_jit} = run_m4_jit!(h_fn, [hxg])
          assert h_jit >= 1
          assert_tuple_close(h_out, h_fn.(hx), atol: tol, rtol: tol)

          if mojo_gpu_enabled?() do
            ref_h = compile_mojo(h_fn, [hxg]).(hxg)
            assert_tuple_close(h_out, ref_h, atol: tol, rtol: tol)
          end
        end
      end
    end

    @tag :gpu
    test "fmax/fmin NaN payload propagation, signed-zero ties, select isolation, and comparisons/logicals" do
      if metal4_test_enabled?() do
        # Construct custom payload NaN and +/-0
        nan_p1 = Nx.bitcast(Nx.tensor([0x7FC01234], type: :u32), :f32)
        nan_p2 = Nx.bitcast(Nx.tensor([0x7FC05678], type: :u32), :f32)
        neg_zero = Nx.bitcast(Nx.tensor([0x80000000], type: :u32), :f32)
        pos_zero = Nx.tensor([0.0], type: :f32)

        a =
          Nx.concatenate([
            nan_p1,
            Nx.tensor([1.0], type: :f32),
            pos_zero,
            neg_zero,
            Nx.tensor([-3.0, 5.0, :infinity, :neg_infinity], type: :f32)
          ])

        b =
          Nx.concatenate([
            Nx.tensor([2.0], type: :f32),
            nan_p2,
            neg_zero,
            pos_zero,
            Nx.tensor([4.0, -1.0, :neg_infinity, :infinity], type: :f32)
          ])

        # Predicate includes NaN (must be truthy in select!), 0 (falsy), 1 (truthy)
        pred =
          Nx.concatenate([
            Nx.tensor([0.0, 1.0, 1.0, 0.0], type: :f32),
            nan_p1,
            Nx.tensor([0.0, 1.0, 0.0], type: :f32)
          ])

        {ag, bg, pg} = {to_gpu(a), to_gpu(b), to_gpu(pred)}
        {out_f, jit_f} = run_m4_jit!(&Ops.fmax_fmin_select/3, [ag, bg, pg])
        assert jit_f >= 1

        # Select[0] picks b[0]=2.0 even though a[0] is NaN!
        {mx, mn, sel, cl} = out_f
        sel_list = Nx.to_flat_list(to_cpu(sel))
        assert Enum.at(sel_list, 0) == 2.0
        # Select[4] has NaN predicate -> truthy -> picks a[4] = -3.0
        assert Enum.at(sel_list, 4) == -3.0

        assert_tuple_close(out_f, Ops.fmax_fmin_select(a, b, pred), atol: 0.0, rtol: 0.0)

        if mojo_gpu_enabled?() do
          {mx_m, mn_m, sel_m, cl_m} =
            compile_mojo(&Ops.fmax_fmin_select/3, [ag, bg, pg]).(ag, bg, pg)

          assert_close_or_nan(mx, mx_m, atol: 0.0, rtol: 0.0, check_sign_zero?: true)
          assert_close_or_nan(mn, mn_m, atol: 0.0, rtol: 0.0, check_sign_zero?: true)
          assert_close_or_nan(sel, sel_m, atol: 0.0, rtol: 0.0, check_sign_zero?: true)

          # Non-NaN clip elements match Mojo bit-for-bit; NaN clip propagates NaN matching Nx.BinaryBackend.
          assert_close_or_nan(
            Nx.slice(to_cpu(cl), [1], [7]),
            Nx.slice(to_cpu(cl_m), [1], [7]),
            atol: 0.0,
            rtol: 0.0
          )
        end

        {out_c, jit_c} = run_m4_jit!(&Ops.cmp_and_logic/2, [ag, bg])
        assert jit_c >= 1
        assert_tuple_close(out_c, Ops.cmp_and_logic(a, b))

        if mojo_gpu_enabled?() do
          ref_c_mojo = compile_mojo(&Ops.cmp_and_logic/2, [ag, bg]).(ag, bg)
          assert_tuple_close(out_c, ref_c_mojo)
        end
      end
    end
  end

  describe "integer wrapping, safe div/rem, shifts, bitwise, and casts across s8..s64 and u8..u64" do
    @tag :gpu
    test "signed integers s8..s64 wrap without UB and handle INT_MIN, /0, and oversized shifts" do
      if metal4_test_enabled?() do
        for {type, min_v, max_v, w} <- [
              {{:s, 8}, -128, 127, 8},
              {{:s, 16}, -32768, 32767, 16},
              {{:s, 32}, -2_147_483_648, 2_147_483_647, 32},
              {{:s, 64}, -9_223_372_036_854_775_808, 9_223_372_036_854_775_807, 64}
            ] do
          a = Nx.tensor([min_v, min_v, max_v, -7, 7, 0, -1, 42], type: type)
          b = Nx.tensor([-1, 0, 1, 2, -2, 0, 3, -5], type: type)
          sh = Nx.tensor([0, 1, 2, 3, w - 1, w, w + 1, 0], type: type)

          {ag, bg, shg} = {to_gpu(a), to_gpu(b), to_gpu(sh)}
          {out, jit_d} = run_m4_jit!(&Ops.int_signed_ops/3, [ag, bg, shg])
          assert jit_d >= 1

          {add_o, sub_o, mul_o, neg_o, abs_o, quot_o, rem_o, band_o, bor_o, bxor_o, bnot_o, shl_o,
           shr_o, clz_o, pop_o, sign_o} = out

          # Verify exact safe quotient/remainder edge cases
          q_list = Nx.to_flat_list(to_cpu(quot_o))
          r_list = Nx.to_flat_list(to_cpu(rem_o))
          assert Enum.at(q_list, 0) == min_v
          assert Enum.at(q_list, 1) == 0
          assert Enum.at(q_list, 3) == -3
          assert Enum.at(q_list, 4) == -3
          assert Enum.at(r_list, 0) == 0
          assert Enum.at(r_list, 1) == 0
          assert Enum.at(r_list, 3) == -1
          assert Enum.at(r_list, 4) == 1

          # Verify wrapping arithmetic & abs(INT_MIN) == INT_MIN
          assert Enum.at(Nx.to_flat_list(to_cpu(neg_o)), 0) == min_v
          assert Enum.at(Nx.to_flat_list(to_cpu(abs_o)), 0) == min_v
          assert Enum.at(Nx.to_flat_list(to_cpu(add_o)), 2) == min_v

          # Verify oversized shifts: shl >= w -> 0; ashr >= w -> -1 if a < 0 else 0
          shl_list = Nx.to_flat_list(to_cpu(shl_o))
          shr_list = Nx.to_flat_list(to_cpu(shr_o))
          assert Enum.at(shl_list, 5) == 0
          assert Enum.at(shl_list, 6) == 0
          assert Enum.at(shr_list, 5) == 0
          assert Enum.at(shr_list, 6) == -1

          # Verify bitwise, clz, popcount, sign, wrapping sub/mul against BinaryBackend
          assert_close_or_nan(sub_o, Nx.subtract(a, b))
          assert_close_or_nan(mul_o, Nx.multiply(a, b))
          assert_close_or_nan(band_o, Nx.bitwise_and(a, b))
          assert_close_or_nan(bor_o, Nx.bitwise_or(a, b))
          assert_close_or_nan(bxor_o, Nx.bitwise_xor(a, b))
          assert_close_or_nan(bnot_o, Nx.bitwise_not(a))
          assert_close_or_nan(clz_o, Nx.count_leading_zeros(a))
          assert_close_or_nan(pop_o, Nx.population_count(a))
          assert_close_or_nan(sign_o, Nx.sign(a))

          # Compare safe-range shifts & div/rem against Mojo GPU when shader validation is off
          if mojo_gpu_enabled?() do
            sh_safe = Nx.tensor([0, 1, 2, 3, w - 1, 1, 2, 0], type: type) |> to_gpu()
            {m4_safe, _} = run_m4_jit!(&Ops.int_signed_ops/3, [ag, bg, sh_safe])
            mojo_safe = compile_mojo(&Ops.int_signed_ops/3, [ag, bg, sh_safe]).(ag, bg, sh_safe)
            assert_tuple_close(m4_safe, mojo_safe)
          end
        end
      end
    end

    @tag :gpu
    test "unsigned integers u8..u64 wrap without UB and handle /0 and oversized shifts" do
      if metal4_test_enabled?() do
        for {type, max_v, w} <- [
              {{:u, 8}, 255, 8},
              {{:u, 16}, 65535, 16},
              {{:u, 32}, 4_294_967_295, 32},
              {{:u, 64}, 18_446_744_073_709_551_615, 64}
            ] do
          a = Nx.tensor([0, 1, max_v, max_v, 100, 200, 17, 42], type: type)
          b = Nx.tensor([0, 2, 1, max_v, 7, 0, 5, 13], type: type)
          sh = Nx.tensor([0, 1, 2, w - 1, w, w + 1, 3, 1], type: type)

          {ag, bg, shg} = {to_gpu(a), to_gpu(b), to_gpu(sh)}
          {out, jit_d} = run_m4_jit!(&Ops.int_unsigned_ops/3, [ag, bg, shg])
          assert jit_d >= 1

          {add_o, sub_o, mul_o, quot_o, rem_o, _ba, _bo, _bx, _bn, shl_o, shr_o, _clz, _pop, _sg} =
            out

          assert Enum.at(Nx.to_flat_list(to_cpu(add_o)), 2) == 0
          assert Enum.at(Nx.to_flat_list(to_cpu(sub_o)), 1) == max_v
          assert Enum.at(Nx.to_flat_list(to_cpu(mul_o)), 3) == 1
          assert Enum.at(Nx.to_flat_list(to_cpu(quot_o)), 0) == 0
          assert Enum.at(Nx.to_flat_list(to_cpu(rem_o)), 5) == 0
          assert Enum.at(Nx.to_flat_list(to_cpu(shl_o)), 4) == 0
          assert Enum.at(Nx.to_flat_list(to_cpu(shl_o)), 5) == 0
          assert Enum.at(Nx.to_flat_list(to_cpu(shr_o)), 4) == 0
          assert Enum.at(Nx.to_flat_list(to_cpu(shr_o)), 5) == 0

          if mojo_gpu_enabled?() do
            sh_safe = Nx.tensor([0, 1, 2, w - 1, 1, 2, 3, 1], type: type) |> to_gpu()
            {m4_safe, _} = run_m4_jit!(&Ops.int_unsigned_ops/3, [ag, bg, sh_safe])
            mojo_safe = compile_mojo(&Ops.int_unsigned_ops/3, [ag, bg, sh_safe]).(ag, bg, sh_safe)
            assert_tuple_close(m4_safe, mojo_safe)
          end
        end
      end
    end

    @tag :gpu
    test "saturating ftoi casts and single-rounded int->bf16 casts (including u64 >= 2^63)" do
      if metal4_test_enabled?() do
        f =
          Nx.tensor(
            [
              -1.0e20,
              -2_147_483_648.0,
              -129.5,
              -1.9,
              0.0,
              1.9,
              127.9,
              256.0,
              2_147_483_648.0,
              1.0e20,
              :nan,
              :infinity,
              :neg_infinity
            ],
            type: :f32
          )

        fg = to_gpu(f)

        cast_all = fn x ->
          # Fused add + cast forces JIT path for every destination integer type
          y = Nx.add(x, 0.0)

          {
            Nx.as_type(y, :s8),
            Nx.as_type(y, :s16),
            Nx.as_type(y, :s32),
            Nx.as_type(y, :s64),
            Nx.as_type(y, :u8),
            Nx.as_type(y, :u16),
            Nx.as_type(y, :u32),
            Nx.as_type(y, :u64)
          }
        end

        {out, jit_d} = run_m4_jit!(cast_all, [fg])
        assert jit_d >= 1
        {s8, _s16, s32, _s64, u8, _u16, u32, _u64} = out

        # NaN -> 0, exact power-of-two upper saturation
        s8_l = Nx.to_flat_list(to_cpu(s8))
        assert Enum.at(s8_l, 0) == -128
        assert Enum.at(s8_l, 6) == 127
        assert Enum.at(s8_l, 10) == 0

        s32_l = Nx.to_flat_list(to_cpu(s32))
        assert Enum.at(s32_l, 1) == -2_147_483_648
        assert Enum.at(s32_l, 8) == 2_147_483_647
        assert Enum.at(s32_l, 10) == 0

        u8_l = Nx.to_flat_list(to_cpu(u8))
        assert Enum.at(u8_l, 3) == 0
        assert Enum.at(u8_l, 7) == 255
        assert Enum.at(u8_l, 10) == 0

        u32_l = Nx.to_flat_list(to_cpu(u32))
        assert Enum.at(u32_l, 9) == 4_294_967_295
        assert Enum.at(u32_l, 10) == 0

        if mojo_gpu_enabled?() do
          ref_mojo = compile_mojo(cast_all, [fg]).(fg)
          assert_tuple_close(out, ref_mojo)
        end

        # u64 >= 2^63 -> bf16 single-rounded ties-to-even (must NOT sign-flip!)
        u64_vals =
          Nx.tensor(
            [
              0,
              1,
              255,
              257,
              9_223_372_036_854_775_808,
              18_446_744_073_709_551_615
            ],
            type: :u64
          )

        u64_g = to_gpu(u64_vals)
        u64_to_bf16 = fn x -> Nx.as_type(Nx.add(x, 0), :bf16) end
        {bf_out, jit_u64} = run_m4_jit!(u64_to_bf16, [u64_g])
        assert jit_u64 >= 1

        bf_f32 = Nx.to_flat_list(Nx.as_type(to_cpu(bf_out), :f32))
        assert Enum.at(bf_f32, 4) > 0.0
        assert Enum.at(bf_f32, 5) > 0.0

        if mojo_gpu_enabled?() do
          ref_bf_mojo = compile_mojo(u64_to_bf16, [u64_g]).(u64_g)
          assert Nx.to_binary(to_cpu(bf_out)) == Nx.to_binary(to_cpu(ref_bf_mojo))
        end
      end
    end
  end

  describe "split_elem (GeGLU, ReGLU, custom) and SwiGLU AOT precedence" do
    @tag :gpu
    test "lowers GeGLU and ReGLU+bias via JIT while keeping SwiGLU on precompiled Metal 4" do
      if metal4_test_enabled?() do
        for {type, tol} <- [{{:f, 32}, 1.0e-5}, {{:bf, 16}, 2.0e-2}] do
          x = rand_tensor({7, 64}, type, 201, 0.6)
          bias = rand_tensor({1, 32}, type, 202, 0.3)
          {xg, bg} = {to_gpu(x), to_gpu(bias)}

          # 1. GeGLU -> JIT
          {g_out, g_jit} = run_m4_jit!(&Ops.geglu_split/1, [xg])
          assert g_jit >= 1
          assert_close_or_nan(g_out, Ops.geglu_split(x), atol: tol, rtol: tol)

          if mojo_gpu_enabled?() do
            ref_g = compile_mojo(&Ops.geglu_split/1, [xg]).(xg)
            assert_close_or_nan(g_out, ref_g, atol: tol, rtol: tol)
          end

          # 2. ReGLU + broadcast bias -> JIT
          {r_out, r_jit} = run_m4_jit!(&Ops.reglu_split_bias/2, [xg, bg])
          assert r_jit >= 1
          assert_close_or_nan(r_out, Ops.reglu_split_bias(x, bias), atol: tol, rtol: tol)

          if mojo_gpu_enabled?() do
            ref_r = compile_mojo(&Ops.reglu_split_bias/2, [xg, bg]).(xg, bg)
            assert_close_or_nan(r_out, ref_r, atol: tol, rtol: tol)
          end

          # 3. SwiGLU -> stays on precompiled Metal 4 (0 JIT dispatches!)
          {s_out, s_jit} = run_m4_jit!(&Ops.swiglu_split/1, [xg])
          assert s_jit == 0
          assert_close_or_nan(s_out, Ops.swiglu_split(x), atol: tol, rtol: tol)
        end
      end
    end
  end

  describe "ranks 0..6, sizes 0..1025, ND broadcast, misaligned offsets, donations, >14-arg split, and dynamic polymorphism" do
    @tag :gpu
    test "handles ranks 0..6, sizes 0..1025, and ND broadcasting" do
      if metal4_test_enabled?() do
        # Sizes 0..1025 including empty, non-multiples of 4, and > threadgroup size
        for sz <- [0, 1, 2, 3, 4, 5, 17, 255, 256, 257, 1024, 1025] do
          x =
            if sz == 0 do
              Nx.broadcast(Nx.tensor(0.0, type: :f32), {0})
            else
              rand_tensor({sz}, :f32, 300 + sz, 0.5)
            end

          xg = to_gpu(x)
          fun = fn t -> Nx.tanh(Nx.add(Nx.multiply(t, 1.5), 0.25)) end
          compiled = compile_m4_jit(fun, [xg])
          out = compiled.(xg)
          assert Nx.shape(out) == {sz}

          if sz > 0 do
            assert_close_or_nan(out, fun.(x), atol: 1.0e-5, rtol: 1.0e-5)
          end
        end

        # Rank 0 scalar fused chain
        s0 = Nx.tensor(0.75, type: :f32)
        s0g = to_gpu(s0)
        {out0, _} = run_m4_jit!(fn t -> Nx.exp(Nx.add(t, 0.5)) end, [s0g])
        assert Nx.shape(out0) == {}
        assert_close_or_nan(out0, Nx.exp(Nx.add(s0, 0.5)), atol: 1.0e-5, rtol: 1.0e-5)

        # Rank 6 ND broadcasting
        a6 = rand_tensor({2, 1, 3, 1, 2, 5}, :f32, 401, 0.5)
        b6 = rand_tensor({1, 2, 1, 4, 1, 5}, :f32, 402, 0.5)
        c6 = rand_tensor({2, 2, 3, 4, 2, 1}, :f32, 403, 0.5)

        {a6g, b6g, c6g} = {to_gpu(a6), to_gpu(b6), to_gpu(c6)}
        {out6, jit6} = run_m4_jit!(&Ops.bcast_nd/3, [a6g, b6g, c6g])
        assert jit6 >= 1
        assert Nx.shape(out6) == {2, 2, 3, 4, 2, 5}
        assert_close_or_nan(out6, Ops.bcast_nd(a6, b6, c6), atol: 1.0e-5, rtol: 1.0e-5)

        if mojo_gpu_enabled?() do
          ref6 = compile_mojo(&Ops.bcast_nd/3, [a6g, b6g, c6g]).(a6g, b6g, c6g)
          assert_close_or_nan(out6, ref6, atol: 1.0e-5, rtol: 1.0e-5)
        end
      end
    end

    @tag :gpu
    test "executes safely on misaligned slice/view offsets (scalar fallback with zero UB)" do
      if metal4_test_enabled?() do
        for type <- [{:u, 8}, {:bf, 16}, {:f, 32}] do
          base =
            if type == {:u, 8} do
              Nx.iota({37}, type: :u8)
            else
              rand_tensor({37}, type, 450, 0.5)
            end

          base_g = to_gpu(base)

          # Slice starting at odd offset 1 -> misaligned relative to vec<T, 4>
          misaligned_fun = fn t ->
            s = Nx.slice(t, [1], [32])

            if Nx.type(t) == {:u, 8} do
              Nx.add(Nx.bitwise_xor(s, 0x5A), 3)
            else
              Nx.add(Nx.multiply(s, 2.0), 1.0)
            end
          end

          {out, jit_d} = run_m4_jit!(misaligned_fun, [base_g])
          assert jit_d >= 1
          tol = if type == {:bf, 16}, do: 2.0e-2, else: 1.0e-5
          assert_close_or_nan(out, misaligned_fun.(base), atol: tol, rtol: tol)
        end
      end
    end

    @tag :gpu
    test "handles accepted donation, refused donation, multi-output donation, dual donation, and cyclic fallback" do
      if metal4_test_enabled?() do
        x = rand_tensor({256}, :f32, 501, 0.5)
        y = rand_tensor({256}, :f32, 502, 0.5)

        # 1. Multi-output fused_elem with donated x: loads x BEFORE overwriting out0
        xg_tmpl = to_gpu(x)
        yg = to_gpu(y)
        compiled_mo = compile_m4_jit(&Ops.multi_out_donated/2, [Nx.donatable(xg_tmpl), yg])

        # Accepted donation
        xg_don = to_gpu(x)
        {o1_acc, o2_acc} = compiled_mo.(Nx.donatable(xg_don), yg)
        {e1, e2} = Ops.multi_out_donated(x, y)
        assert_close_or_nan(o1_acc, e1, atol: 1.0e-5, rtol: 1.0e-5)
        assert_close_or_nan(o2_acc, e2, atol: 1.0e-5, rtol: 1.0e-5)

        # Refused donation at runtime (buffer has live alias refcount > 1 so NIF allocates fresh
        # output and runs out-of-place entry while keeping original xg_keep intact!)
        %Nx.Tensor{data: %Backend{ref: keep_ref} = keep_data} = xg_keep = to_gpu(x)
        {:ok, alias_ref} = GPU.alias(keep_ref)
        xg_alias = %Nx.Tensor{xg_keep | data: %Backend{keep_data | ref: alias_ref}}
        {o1_ref, o2_ref} = compiled_mo.(Nx.donatable(xg_alias), yg)
        assert_close_or_nan(o1_ref, e1, atol: 1.0e-5, rtol: 1.0e-5)
        assert_close_or_nan(o2_ref, e2, atol: 1.0e-5, rtol: 1.0e-5)
        assert_close_or_nan(xg_keep, x, atol: 0.0, rtol: 0.0)

        # 2. Independent dual donation (2 alias pairs -> splits cleanly into 2 Metal 4 JIT kernels!)
        compiled_dual =
          compile_m4_jit(&Ops.dual_donated/2, [Nx.donatable(to_gpu(x)), Nx.donatable(to_gpu(y))])

        {d1, d2} = compiled_dual.(Nx.donatable(to_gpu(x)), Nx.donatable(to_gpu(y)))
        {de1, de2} = Ops.dual_donated(x, y)
        assert_close_or_nan(d1, de1, atol: 1.0e-5, rtol: 1.0e-5)
        assert_close_or_nan(d2, de2, atol: 1.0e-5, rtol: 1.0e-5)

        # 3. Cyclic 2-output donation (x->o0 reads y, y->o1 reads x): cannot split without hazard,
        # cleanly rejected by Metal4Plan and falls back under :auto!
        {g_cyc, _} =
          Dynamic.build_graph(
            &Ops.cyclic_donated/2,
            [Nx.donatable(to_gpu(x)), Nx.donatable(to_gpu(y))],
            device: :gpu
          )

        assert :unsupported == Metal4Plan.compile(g_cyc)

        if mojo_gpu_enabled?() do
          cyc_fn =
            DarkFlameMaster.compile(
              &Ops.cyclic_donated/2,
              [Nx.donatable(to_gpu(x)), Nx.donatable(to_gpu(y))],
              device: :gpu,
              gpu_jit: :auto
            )

          {c1, c2} = cyc_fn.(Nx.donatable(to_gpu(x)), Nx.donatable(to_gpu(y)))
          {ce1, ce2} = Ops.cyclic_donated(x, y)
          assert_close_or_nan(c1, ce1, atol: 1.0e-5, rtol: 1.0e-5)
          assert_close_or_nan(c2, ce2, atol: 1.0e-5, rtol: 1.0e-5)
        end

        # 4. Cross-type same-byte-width donated cast (f32 -> s32) is rejected as unsatisfiable
        # donation by Metal4Plan and falls back safely under :auto
        cast_don_fn = fn v -> Nx.as_type(Nx.add(v, 1.0), :s32) end

        {g_xtype, _} =
          Dynamic.build_graph(cast_don_fn, [Nx.donatable(to_gpu(x))], device: :gpu)

        assert :unsupported == Metal4Plan.compile(g_xtype)

        # 5. Dynamic iota + eye + sym_constant inside fused_elem
        dyn_sym_fn = fn v ->
          {_b, s} = Nx.shape(v)
          idx = Nx.as_type(Nx.iota(Nx.shape(v), axis: 1), :f32)
          Nx.add(v, Nx.divide(idx, Nx.as_type(s, :f32)))
        end

        dyn_sym_compiled = compile_m4_jit(dyn_sym_fn, [DarkFlameMaster.dyn({:b, :s}, :f32)])

        for {b, s} <- [{2, 5}, {3, 16}, {1, 33}] do
          inp = rand_tensor({b, s}, :f32, 750 + s, 0.5)
          inpg = to_gpu(inp)
          out = dyn_sym_compiled.(inpg)
          assert_close_or_nan(out, dyn_sym_fn.(inp), atol: 1.0e-5, rtol: 1.0e-5)
        end

        # Static eye + fused scale
        eye_fn = fn v -> Nx.add(v, Nx.eye({8, 8}, type: :f32)) end
        eye_in = rand_tensor({8, 8}, :f32, 790, 0.5)
        {eye_out, eye_jit} = run_m4_jit!(eye_fn, [to_gpu(eye_in)])
        assert eye_jit >= 1
        assert_close_or_nan(eye_out, eye_fn.(eye_in), atol: 1.0e-5, rtol: 1.0e-5)
      end
    end

    @tag :gpu
    test "partitions >14-arg multi-output and >13-input single-output fused_elem natively" do
      if metal4_test_enabled?() do
        xs = for i <- 0..14, do: rand_tensor({128}, :f32, 600 + i, 0.25)
        xsg = Enum.map(xs, &to_gpu/1)

        # 16 buffers (14 inputs + 2 outputs > MAX_ARGS 14) -> partitioned into 2 JIT kernels
        {mo_out, mo_jit} = run_m4_jit!(&Ops.sixteen_buf_multi_out/14, Enum.take(xsg, 14))
        assert mo_jit >= 2
        mo_ref = apply(&Ops.sixteen_buf_multi_out/14, Enum.take(xs, 14))
        assert_tuple_close(mo_out, mo_ref, atol: 1.0e-4, rtol: 1.0e-4)

        # 16 buffers (15 inputs + 1 output > MAX_ARGS 14) -> internal scratch cut into >= 2 JIT kernels
        {so_out, so_jit} = run_m4_jit!(&Ops.fifteen_in_single_out/15, xsg)
        assert so_jit >= 2
        so_ref = apply(&Ops.fifteen_in_single_out/15, xs)
        assert_close_or_nan(so_out, so_ref, atol: 1.0e-4, rtol: 1.0e-4)
      end
    end

    @tag :gpu
    test "shape-polymorphic dynamic plan executes 3 distinct shapes with 0 jit_compile_count and 0 queue_switch_count delta" do
      if metal4_test_enabled?() do
        compiled =
          compile_m4_jit(
            &Ops.dyn_fused_bcast/2,
            [DarkFlameMaster.dyn({:b, :s}, :f32), DarkFlameMaster.dyn({1, :s}, :f32)]
          )

        # Execute across 3 distinct dynamic shapes AFTER compile
        info_before = GPU.metal4_bridge_info()

        for {b, s, seed} <- [{2, 17, 701}, {5, 129, 702}, {3, 513, 703}] do
          x = rand_tensor({b, s}, :f32, seed, 0.7)
          sc = rand_tensor({1, s}, :f32, seed + 50, 0.5)
          {xg, scg} = {to_gpu(x), to_gpu(sc)}

          out = compiled.(xg, scg)
          assert Nx.shape(out) == {b, s}
          assert_close_or_nan(out, Ops.dyn_fused_bcast(x, sc), atol: 1.0e-5, rtol: 1.0e-5)
        end

        info_after = GPU.metal4_bridge_info()
        assert info_after.jit_compile_count == info_before.jit_compile_count
        assert info_after.queue_switch_count == info_before.queue_switch_count
        assert info_after.jit_dispatch_count >= info_before.jit_dispatch_count + 3
        assert info_after.fallback_count == info_before.fallback_count
      end
    end

    @tag :gpu
    test "validates gpu_jit option (:auto, true, false) and rejects invalid configurations" do
      assert_raise ArgumentError, ~r/invalid :gpu_jit option/, fn ->
        Dynamic.normalize_opts!(device: :gpu, gpu_jit: :bogus)
      end

      assert_raise ArgumentError, ~r/gpu_jit: true requires device: :gpu/, fn ->
        Dynamic.normalize_opts!(device: :cpu, gpu_jit: true)
      end

      assert_raise ArgumentError,
                   ~r/gpu_jit: true cannot be combined with metal4_native: false/,
                   fn ->
                     Dynamic.normalize_opts!(device: :gpu, metal4_native: false, gpu_jit: true)
                   end

      assert_raise ArgumentError, ~r/unknown DarkFlameMaster option/, fn ->
        Dynamic.normalize_opts!(device: :gpu, compile_jit: false)
      end

      assert_raise ArgumentError, ~r/unknown DarkFlameMaster option/, fn ->
        Dynamic.normalize_opts!([device: :gpu, compile_jit: false], allow_nx_opts?: true)
      end

      if metal4_test_enabled?() do
        x = rand_tensor({32}, :f32, 801, 0.5) |> to_gpu()
        y = rand_tensor({32}, :f32, 802, 0.5) |> to_gpu()
        z = rand_tensor({32}, :f32, 803, 0.5) |> to_gpu()

        # gpu_jit: false disables JIT lowering so strict metal4_native rejects multi-op fused_elem
        assert_raise ArgumentError, ~r/unsupported by Metal4Plan/, fn ->
          DarkFlameMaster.compile(&Ops.fused_chain_f/3, [x, y, z],
            device: :gpu,
            metal4_native: true,
            gpu_jit: false
          )
        end

        # gpu_jit: true strictly raises on unsupported graphs instead of falling back to Mojo
        assert_raise ArgumentError,
                     ~r/gpu_jit: true requested but graph contains operations unsupported by Metal4Plan/,
                     fn ->
                       DarkFlameMaster.compile(
                         &Ops.cyclic_donated/2,
                         [
                           Nx.donatable(to_gpu(rand_tensor({32}, :f32, 804, 0.5))),
                           Nx.donatable(to_gpu(rand_tensor({32}, :f32, 805, 0.5)))
                         ],
                         device: :gpu,
                         gpu_jit: true
                       )
                     end

        # gpu_jit: true runtime unsupported error accurately attributes gpu_jit: true
        x_pg = rand_tensor({4096}, :f32, 806, 0.5) |> to_gpu()
        y_pg = rand_tensor({4096}, :f32, 807, 0.5) |> to_gpu()
        z_pg = rand_tensor({4096}, :f32, 808, 0.5) |> to_gpu()

        strict_jit =
          DarkFlameMaster.compile(&Ops.fused_chain_f/3, [x_pg, y_pg, z_pg],
            device: :gpu,
            gpu_jit: true
          )

        {:ok, cap} = DarkFlameMaster.DLPack.to_dlpack(Nx.backend_copy(x_pg, @gpu_backend))
        {:ok, x_foreign} = DarkFlameMaster.DLPack.from_dlpack(cap, device: :gpu)

        assert_raise ArgumentError, ~r/gpu_jit: true requested but runtime inputs/, fn ->
          strict_jit.(x_foreign, y_pg, z_pg)
        end

        # gpu_jit: :auto and gpu_jit: true both compile and execute natively on Metal 4
        for mode <- [:auto, true] do
          {out, jit_d} = run_m4_jit!(&Ops.fused_chain_f/3, [x, y, z], gpu_jit: mode)
          assert jit_d >= 1

          assert_close_or_nan(out, Ops.fused_chain_f(to_cpu(x), to_cpu(y), to_cpu(z)),
            atol: 1.0e-5,
            rtol: 1.0e-5
          )
        end
      end
    end
  end

  describe "elementwise safety invariants, rounding precision, and crafted-plan bounds" do
    test "single-rounds large integer f32 literals and rejects mismatched direct external loads" do
      import Bitwise

      # Value strictly below midpoint between 0x5A800001 and 0x5A800002 that double-rounds via f64
      val = (1 <<< 54) + (1 <<< 31) + (1 <<< 30) - 1
      assert {:ok, "as_type<float>(0x5A800001u)"} == MSLOps.format_literal(val, {:f, 32})

      # Direct external non-constant load whose shape_size is neither 1 nor ir.size must be rejected
      x_node = %{id: 0, op: :parameter, args: [], shape: {3, 2}, type: {:s, 32}}
      bad_ext = %{id: 1, op: :parameter, args: [], shape: {2}, type: {:s, 32}}
      out_node = %{id: 2, op: :bitwise_xor, args: [0, 1], shape: {3, 2}, type: {:s, 32}}

      ir = %IR{
        kind: :fused_elem,
        inputs: [0, 1],
        outputs: [2],
        shape: {3, 2},
        size: 6,
        type: {:s, 32},
        nodes: [out_node],
        all_nodes: %{0 => x_node, 1 => bad_ext, 2 => out_node}
      }

      assert {:unsupported, {:direct_ext_size_mismatch, {2}, 6}} == MSLElementwise.emit(ir)
    end

    test "distinguishes transient JIT failures from permanent compile errors in Metal4Plan" do
      {g, _} =
        Dynamic.build_graph(
          &Ops.fused_chain_f/3,
          [
            Nx.template({16}, :f32),
            Nx.template({16}, :f32),
            Nx.template({16}, :f32)
          ],
          device: :gpu
        )

      try do
        GPU.JIT.clear_cache()
        :persistent_term.put({TransientJitBackend, :mode}, :transient)

        assert {:transient_error, "out of memory"} ==
                 Metal4Plan.compile(g,
                   gpu_ctx: make_ref(),
                   backend_module: TransientJitBackend,
                   device_info: %{gpu_arch: "transient_plan_test"},
                   disk_cache: false,
                   gpu_jit: :auto
                 )

        :persistent_term.put({TransientJitBackend, :mode}, :compile)

        assert :unsupported ==
                 Metal4Plan.compile(g,
                   gpu_ctx: make_ref(),
                   backend_module: TransientJitBackend,
                   device_info: %{gpu_arch: "transient_plan_test"},
                   disk_cache: false,
                   gpu_jit: :auto
                 )
      after
        :persistent_term.erase({TransientJitBackend, :mode})
        GPU.JIT.clear_cache()
      end
    end

    @tag :gpu
    test "transient JIT failure falls back without poisoning Dynamic.PlanCache ETS" do
      if metal4_test_enabled?() do
        x = rand_tensor({16}, :f32, 911, 0.5) |> to_gpu()
        y = rand_tensor({16}, :f32, 912, 0.5) |> to_gpu()
        z = rand_tensor({16}, :f32, 913, 0.5) |> to_gpu()

        {g, schema} = Dynamic.build_graph(&Ops.fused_chain_f/3, [x, y, z], device: :gpu)
        norm_opts = Dynamic.Opts.normalize_opts!(device: :gpu, gpu_jit: :auto)

        base_opts =
          norm_opts
          |> Keyword.put(:backend_module, TransientJitBackend)
          |> Keyword.put(:disk_cache, false)

        try do
          GPU.JIT.clear_cache()
          :persistent_term.put({TransientJitBackend, :mode}, :transient)

          assert :fallback_uncached ==
                   Dynamic.Metal4.maybe_build_metal4_plan(g, schema, base_opts, nil, false)

          assert_raise RuntimeError, ~r/metal4_native: true/, fn ->
            strict_opts = Keyword.put(base_opts, :metal4_native, true)
            Dynamic.Metal4.maybe_build_metal4_plan(g, schema, strict_opts, nil, false)
          end

          if mojo_gpu_enabled?() do
            uniq = System.unique_integer([:positive, :monotonic])
            fkey = {:transient_plan_cache_test, uniq}
            cache_opts = {:transient_plan_cache_opts, uniq}
            cache_key = {:dfm_jit, fkey, :static_shape, cache_opts}

            fb_plan =
              Dynamic.PlanCache.fetch_or_compile_jit_plan(
                &Ops.fused_chain_f/3,
                {:ok, fkey},
                :static_shape,
                [x, y, z],
                %{},
                base_opts,
                cache_opts,
                false
              )

            assert Map.get(fb_plan, :cache_plan?) == false
            refute Map.has_key?(fb_plan, :metal4_plan)
            assert Coordinator.cache_get(cache_key) == :miss

            :persistent_term.put({TransientJitBackend, :mode}, :metal)

            m4_plan =
              Dynamic.PlanCache.fetch_or_compile_jit_plan(
                &Ops.fused_chain_f/3,
                {:ok, fkey},
                :static_shape,
                [x, y, z],
                %{},
                base_opts,
                cache_opts,
                false
              )

            assert %{metal4_plan: %Metal4Plan{}} = m4_plan
            assert {:ok, ^m4_plan} = Coordinator.cache_get(cache_key)
          end
        after
          :persistent_term.erase({TransientJitBackend, :mode})
          GPU.JIT.clear_cache()
        end
      end
    end

    @tag :gpu
    test "inlines materialized broadcast constants without OOB buffer reads" do
      if metal4_test_enabled?() do
        fun = fn x ->
          c = Nx.broadcast(Nx.tensor(3, type: :s32), {2})
          {c, Nx.bitwise_xor(x, c)}
        end

        x = Nx.tensor([[1, 2], [4, 5], [7, 8]], type: :s32)
        xg = to_gpu(x)
        {{c_out, xor_out}, jit_d} = run_m4_jit!(fun, [xg])
        assert jit_d >= 1
        {c_ref, xor_ref} = fun.(x)
        assert_close_or_nan(c_out, c_ref)
        assert_close_or_nan(xor_out, xor_ref)
      end
    end

    @tag :gpu
    test "multi-output cut uses synthetic scratch without clobbering donated graph outputs" do
      if metal4_test_enabled?() do
        xs = for i <- 0..13, do: rand_tensor({64}, :f32, 900 + i, 0.25)

        # Donated x0 -> a while b = a + x13 requires cutting [b] before [a]
        xsg_tmpl = [Nx.donatable(to_gpu(hd(xs))) | Enum.map(tl(xs), &to_gpu/1)]
        compiled_don = compile_m4_jit(&Ops.fourteen_in_donated_chain/14, xsg_tmpl)

        xsg_run = [Nx.donatable(to_gpu(hd(xs))) | Enum.map(tl(xs), &to_gpu/1)]
        {a_don, b_don} = apply(compiled_don, xsg_run)
        {a_ref, b_ref} = apply(&Ops.fourteen_in_donated_chain/14, xs)
        assert_close_or_nan(a_don, a_ref, atol: 1.0e-4, rtol: 1.0e-4)
        assert_close_or_nan(b_don, b_ref, atol: 1.0e-4, rtol: 1.0e-4)

        # Non-donated execution also produces exact outputs with zero clobber
        xsg_plain = Enum.map(xs, &to_gpu/1)
        {{a_p, b_p}, jit_d} = run_m4_jit!(&Ops.fourteen_in_donated_chain/14, xsg_plain)
        assert jit_d >= 3
        assert_close_or_nan(a_p, a_ref, atol: 1.0e-4, rtol: 1.0e-4)
        assert_close_or_nan(b_p, b_ref, atol: 1.0e-4, rtol: 1.0e-4)
      end
    end

    @tag :gpu
    test "handles negative symbolic reciprocals, single-rounded f16 pow3, and tightened erfc" do
      if metal4_test_enabled?() do
        # Negative symbolic reciprocal -1.0 / n
        neg_inv_fn = fn x ->
          {_b, n} = Nx.shape(x)
          Nx.add(x, Nx.divide(-1.0, Nx.as_type(n, :f32)))
        end

        compiled_inv = compile_m4_jit(neg_inv_fn, [DarkFlameMaster.dyn({:b, :n}, :f32)])

        for {b, n} <- [{2, 4}, {3, 7}] do
          inp = rand_tensor({b, n}, :f32, 940 + n, 0.5)
          out = compiled_inv.(to_gpu(inp))
          assert_close_or_nan(out, neg_inv_fn.(inp), atol: 1.0e-5, rtol: 1.0e-5)
        end

        # FP16 pow(x, 3.0) uses single FP32->FP16 rounding
        hx = Nx.tensor([1.1, 1.3, 3.7, -2.3, 0.75, -0.35], type: :f16)
        {hp_out, _} = run_m4_jit!(fn v -> Nx.pow(v, 3.0) end, [to_gpu(hx)])
        hp_ref = Nx.as_type(Nx.pow(Nx.as_type(hx, :f32), 3.0), :f16)
        assert Nx.to_binary(to_cpu(hp_out)) == Nx.to_binary(hp_ref)

        # dfm_erfc precision near x = 0.8301 (within <= 2.5 f32 ULPs)
        ex = Nx.tensor([0.8301], type: :f32)
        {eo, _} = run_m4_jit!(fn v -> Nx.erfc(v) end, [to_gpu(ex)])
        [got_erfc] = Nx.to_flat_list(to_cpu(eo))
        ref_erfc = :math.erfc(0.83010000000000006)
        <<got_u32::unsigned-little-32>> = <<got_erfc::float-little-32>>
        <<ref_u32::unsigned-little-32>> = <<ref_erfc::float-little-32>>
        assert abs(got_u32 - ref_u32) <= 3
      end
    end

    @tag :gpu
    test "scalar fused_elem and split_elem safely guard crafted JitParams bounds" do
      if metal4_test_enabled?() do
        {:ok, ctx} = GPU.context()

        # 1. Scalar fused_elem ignores tampered p.w0 > 1 (hardcoded n = 1ul)
        s_fun = fn x -> Nx.exp(Nx.add(x, 0.5)) end
        s_in = Nx.tensor(0.25, type: :f32)
        {g_s, _} = Dynamic.build_graph(s_fun, [to_gpu(s_in)], device: :gpu)
        {:ok, plan_s} = Metal4Plan.compile(g_s, gpu_ctx: ctx, gpu_jit: true)
        {:ok, bin_s, scr_s} = Metal4Plan.encode(plan_s, {})

        <<hdr::binary-size(24), cmd_pre::binary-size(376), _old_p0::unsigned-little-32,
          params_rest::binary-size(124)>> = bin_s

        tampered_s =
          <<hdr::binary, cmd_pre::binary, 99::unsigned-little-32, params_rest::binary>>

        {:ok, [out_bin_s]} =
          GPU.exec_metal4(
            ctx,
            tampered_s,
            [Nx.to_binary(s_in)],
            [4],
            scr_s,
            :host,
            [],
            0,
            plan_s.jit_refs
          )

        <<got_s::float-little-32>> = out_bin_s
        assert_in_delta got_s, :math.exp(0.75), 1.0e-5

        # 2. Dynamic 3D split_elem ({:b, :s, 16}) uses 64-bit indexing (idx32: false) and binds
        # `rows` directly into src/out Arg.dyn_words so forged rows (0 or 999_999) are rejected
        {g_sp, _} =
          Dynamic.build_graph(
            &Ops.geglu_split/1,
            [DarkFlameMaster.dyn({:b, :s, 16}, :f32)],
            device: :gpu
          )

        {:ok, plan_sp} = Metal4Plan.compile(g_sp, gpu_ctx: ctx, gpu_jit: true)
        [sp_kernel] = plan_sp.jit_kernels
        assert sp_kernel.sig.idx32 == false

        {:ok, bin_sp, scr_sp} = Metal4Plan.encode(plan_sp, {2, 3})
        in_bin_sp = rand_tensor({2, 3, 16}, :f32, 960, 0.5) |> Nx.to_binary()

        <<hdr2::binary-size(24), pre2::binary-size(376), _old_rows::unsigned-little-32,
          params2_rest::binary-size(124)>> = bin_sp

        for forged_rows <- [0, 999_999] do
          tampered_sp =
            <<hdr2::binary, pre2::binary, forged_rows::unsigned-little-32, params2_rest::binary>>

          assert {:error, :metal4_bounds_error} ==
                   GPU.exec_metal4(
                     ctx,
                     tampered_sp,
                     [in_bin_sp],
                     [2 * 3 * 8 * 4],
                     scr_sp,
                     :host,
                     [],
                     0,
                     plan_sp.jit_refs
                   )
        end

        # 3. Dynamic ND fused_elem clamps forged p.w0 (n = 999_999 > b * s) to certified buffer
        # capacity so crafted params pass validation yet execute with zero GPU OOB
        {g_nd, _} =
          Dynamic.build_graph(
            &Ops.dyn_fused_bcast/2,
            [DarkFlameMaster.dyn({:b, :s}, :f32), DarkFlameMaster.dyn({1, :s}, :f32)],
            device: :gpu
          )

        {:ok, plan_nd} = Metal4Plan.compile(g_nd, gpu_ctx: ctx, gpu_jit: true)
        {:ok, bin_nd, scr_nd} = Metal4Plan.encode(plan_nd, {2, 8})
        nd_x = rand_tensor({2, 8}, :f32, 961, 0.5)
        nd_sc = rand_tensor({1, 8}, :f32, 962, 0.5)

        <<hdr3::binary-size(24), pre3::binary-size(376), _old_n::unsigned-little-32,
          params3_rest::binary-size(124)>> = bin_nd

        tampered_nd =
          <<hdr3::binary, pre3::binary, 999_999::unsigned-little-32, params3_rest::binary>>

        {:ok, [out_nd_bin]} =
          GPU.exec_metal4(
            ctx,
            tampered_nd,
            [Nx.to_binary(nd_x), Nx.to_binary(nd_sc)],
            [2 * 8 * 4],
            scr_nd,
            :host,
            [],
            0,
            plan_nd.jit_refs
          )

        out_nd = Nx.from_binary(out_nd_bin, :f32) |> Nx.reshape({2, 8})
        assert_close_or_nan(out_nd, Ops.dyn_fused_bcast(nd_x, nd_sc), atol: 1.0e-5, rtol: 1.0e-5)
      end
    end
  end
end
