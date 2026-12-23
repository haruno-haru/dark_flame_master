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

    defn reduce_all6_last(x) do
      {
        Nx.sum(x, axes: [-1]),
        Nx.product(x, axes: [-1]),
        Nx.reduce_max(x, axes: [-1]),
        Nx.reduce_min(x, axes: [-1]),
        Nx.all(x, axes: [-1]),
        Nx.any(x, axes: [-1])
      }
    end

    defn reduce_strided_multi(x) do
      {
        Nx.sum(x, axes: [0, 2]),
        Nx.product(x, axes: [0, 2]),
        Nx.reduce_max(x, axes: [0, 2]),
        Nx.reduce_min(x, axes: [0, 2]),
        Nx.all(x, axes: [0, 2]),
        Nx.any(x, axes: [0, 2])
      }
    end

    defn reduce_scalar_all(x) do
      {
        Nx.sum(x),
        Nx.product(x),
        Nx.reduce_max(x),
        Nx.reduce_min(x),
        Nx.all(x),
        Nx.any(x)
      }
    end

    defn reduce_prologue_epilogue(x) do
      Nx.sqrt(Nx.add(Nx.sum(Nx.multiply(x, x), axes: [-1]), 1.0e-5))
    end

    defn reduce_dyn_sum_max(x) do
      {Nx.sum(x, axes: [-1]), Nx.reduce_max(x, axes: [-1])}
    end

    defn reduce_dyn_strided(x) do
      Nx.sum(x, axes: [1])
    end

    defn softmax_plain(x) do
      m = Nx.reduce_max(x, axes: [-1], keep_axes: true)
      e = Nx.exp(Nx.subtract(x, m))
      Nx.divide(e, Nx.sum(e, axes: [-1], keep_axes: true))
    end

    defn softmax_scaled_select_mask(x, mask) do
      scaled = Nx.multiply(x, 0.125)
      neg_inf = Nx.Constants.neg_infinity(Nx.type(x)) |> Nx.broadcast(Nx.shape(x))
      masked = Nx.select(Nx.broadcast(mask, Nx.shape(x)), scaled, neg_inf)
      m = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
      e = Nx.exp(Nx.subtract(masked, m))
      Nx.divide(e, Nx.sum(e, axes: [-1], keep_axes: true))
    end

    defn softmax_additive_select_mask(x, mask) do
      zero = Nx.tensor(0.0, type: Nx.type(x)) |> Nx.broadcast(Nx.shape(x))
      fill = Nx.tensor(-1.0e9, type: Nx.type(x)) |> Nx.broadcast(Nx.shape(x))
      bias = Nx.select(Nx.broadcast(mask, Nx.shape(x)), zero, fill)
      masked = Nx.add(x, bias)
      m = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
      e = Nx.exp(Nx.subtract(masked, m))
      Nx.divide(e, Nx.sum(e, axes: [-1], keep_axes: true))
    end

    defn softmax_float_bias(x, bias) do
      masked = Nx.add(Nx.multiply(x, 0.25), Nx.broadcast(bias, Nx.shape(x)))
      m = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
      e = Nx.exp(Nx.subtract(masked, m))
      Nx.divide(e, Nx.sum(e, axes: [-1], keep_axes: true))
    end

    defn layer_norm_full(x, gamma, beta) do
      mean = Nx.mean(x, axes: [-1], keep_axes: true)
      diff = Nx.subtract(x, mean)
      var = Nx.mean(Nx.multiply(diff, diff), axes: [-1], keep_axes: true)
      norm = Nx.multiply(diff, Nx.rsqrt(Nx.add(var, 1.0e-5)))
      Nx.add(Nx.multiply(norm, gamma), beta)
    end

    defn layer_norm_no_affine(x) do
      mean = Nx.mean(x, axes: [-1], keep_axes: true)
      diff = Nx.subtract(x, mean)
      var = Nx.mean(Nx.multiply(diff, diff), axes: [-1], keep_axes: true)
      Nx.multiply(diff, Nx.rsqrt(Nx.add(var, 1.0e-5)))
    end

    defn layer_norm_gamma_only(x, gamma) do
      mean = Nx.mean(x, axes: [-1], keep_axes: true)
      diff = Nx.subtract(x, mean)
      var = Nx.mean(Nx.multiply(diff, diff), axes: [-1], keep_axes: true)
      Nx.multiply(Nx.multiply(diff, Nx.rsqrt(Nx.add(var, 1.0e-5))), gamma)
    end

    defn layer_norm_beta_only(x, beta) do
      mean = Nx.mean(x, axes: [-1], keep_axes: true)
      diff = Nx.subtract(x, mean)
      var = Nx.mean(Nx.multiply(diff, diff), axes: [-1], keep_axes: true)
      Nx.add(Nx.multiply(diff, Nx.rsqrt(Nx.add(var, 1.0e-5))), beta)
    end

    defn layer_norm_bessel(x, gamma, beta) do
      cols = Nx.axis_size(x, -1)
      mean = Nx.divide(Nx.sum(x, axes: [-1], keep_axes: true), Nx.as_type(cols, Nx.type(x)))
      diff = Nx.subtract(x, mean)

      var =
        Nx.divide(
          Nx.sum(Nx.multiply(diff, diff), axes: [-1], keep_axes: true),
          Nx.as_type(cols - 1, Nx.type(x))
        )

      norm = Nx.multiply(diff, Nx.rsqrt(Nx.add(var, 1.0e-5)))
      Nx.add(Nx.multiply(norm, gamma), beta)
    end

    defn transpose_2d(x) do
      Nx.transpose(x, axes: [1, 0])
    end

    defn transpose_3d_batched(x) do
      Nx.transpose(x, axes: [0, 2, 1])
    end

    defn transpose_attn_bshd_to_bhsd(x) do
      Nx.transpose(x, axes: [0, 2, 1, 3])
    end

    defn transpose_attn_kv(x) do
      Nx.transpose(x, axes: [0, 1, 3, 2])
    end

    defn transpose_attn_0231(x) do
      Nx.transpose(x, axes: [0, 2, 3, 1])
    end

    defn transpose_5d(x) do
      Nx.transpose(x, axes: [4, 2, 0, 3, 1])
    end

    defn transpose_6d(x) do
      Nx.transpose(x, axes: [5, 3, 1, 4, 2, 0])
    end

    defn transpose_8d(x) do
      Nx.transpose(x, axes: [7, 5, 3, 1, 6, 4, 2, 0])
    end

    defn concat_3_mid(a, b, c) do
      Nx.concatenate([a, b, c], axis: 1)
    end

    defn concat_13_last(x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12) do
      Nx.concatenate([x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12], axis: -1)
    end

    defn concat_15_mid(x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14) do
      Nx.concatenate(
        [x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14],
        axis: 1
      )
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

  describe "MSL reductions: all 6 ops, contiguous/strided/scalar, fused unary, NaN, int wrap, empty, and dynamic" do
    @tag :gpu
    test "lowers all 6 reduction ops across f32, f16, bf16 (contiguous, strided multi-axis, scalar, fused unary)" do
      if metal4_test_enabled?() do
        for {type, tol} <- [{{:f, 32}, 1.0e-4}, {{:f, 16}, 5.0e-3}, {{:bf, 16}, 3.0e-2}] do
          # Contiguous suffix (TG-parallel, > 256 cols and small < 16 cols)
          for cols <- [7, 300] do
            # Scale near 1.0 so product stays finite across cols (use small values for product test on cols=7)
            x =
              if cols == 7 do
                rand_tensor({5, cols}, type, 900 + cols, 0.5) |> Nx.add(Nx.as_type(0.8, type))
              else
                rand_tensor({5, cols}, type, 900 + cols, 0.05) |> Nx.add(Nx.as_type(0.98, type))
              end

            xg = to_gpu(x)
            {out, jit_d} = run_m4_jit!(&Ops.reduce_all6_last/1, [xg])
            assert jit_d >= 6
            assert_tuple_close(out, Ops.reduce_all6_last(x), atol: tol, rtol: tol)

            if mojo_gpu_enabled?() do
              ref_m = compile_mojo(&Ops.reduce_all6_last/1, [xg]).(xg)
              assert_tuple_close(out, ref_m, atol: tol, rtol: tol)
            end
          end

          # General strided multi-axis reduction (axes: [0, 2] on 3D)
          x3 = rand_tensor({3, 5, 4}, type, 910, 0.3) |> Nx.add(Nx.as_type(0.9, type))
          x3g = to_gpu(x3)
          {out3, jit3} = run_m4_jit!(&Ops.reduce_strided_multi/1, [x3g])
          assert jit3 >= 6
          assert_tuple_close(out3, Ops.reduce_strided_multi(x3), atol: tol, rtol: tol)

          if mojo_gpu_enabled?() do
            ref3 = compile_mojo(&Ops.reduce_strided_multi/1, [x3g]).(x3g)
            assert_tuple_close(out3, ref3, atol: tol, rtol: tol)
          end

          # Rank-0 scalar output reducing all axes
          x2 = rand_tensor({4, 6}, type, 920, 0.25) |> Nx.add(Nx.as_type(0.95, type))
          x2g = to_gpu(x2)
          {outs, jits} = run_m4_jit!(&Ops.reduce_scalar_all/1, [x2g])
          assert jits >= 6
          assert Nx.shape(elem(outs, 0)) == {}
          assert_tuple_close(outs, Ops.reduce_scalar_all(x2), atol: tol, rtol: tol)

          # Fused unary prologue + epilogue
          xf = rand_tensor({6, 73}, type, 930, 0.6)
          xfg = to_gpu(xf)
          {g_pe, _} = Dynamic.build_graph(&Ops.reduce_prologue_epilogue/1, [xfg], device: :gpu)
          assert [{:reduce, %{prologue: %{}, epilogue: %{}}}] = g_pe.stages
          {out_pe, jit_pe} = run_m4_jit!(&Ops.reduce_prologue_epilogue/1, [xfg])
          assert jit_pe == 1
          assert_close_or_nan(out_pe, Ops.reduce_prologue_epilogue(xf), atol: tol, rtol: tol)

          if mojo_gpu_enabled?() do
            ref_pe = compile_mojo(&Ops.reduce_prologue_epilogue/1, [xfg]).(xfg)
            assert_close_or_nan(out_pe, ref_pe, atol: tol, rtol: tol)
          end
        end

        # Verify AOT argmax keeps precompiled precedence (0 JIT dispatches)
        xa = rand_tensor({4, 128}, :f32, 935, 1.0) |> to_gpu()
        {amax_out, amax_jit} = run_m4_jit!(fn t -> Nx.argmax(t, axis: -1) end, [xa])
        assert amax_jit == 0
        assert_close_or_nan(amax_out, Nx.argmax(to_cpu(xa), axis: -1))
      end
    end

    @tag :gpu
    test "preserves NaN in float reduce_max/reduce_min across TG-parallel and strided ND paths" do
      if metal4_test_enabled?() do
        for type <- [{:f, 32}, {:f, 16}, {:bf, 16}] do
          # Row 0: clean, Row 1: NaN at col 0, Row 2: NaN at col 37 (sg 1), Row 3: NaN at col 299 (second stride)
          row0 =
            List.duplicate(1.0, 300) |> List.replace_at(50, 5.0) |> List.replace_at(100, -4.0)

          row1 = List.duplicate(2.0, 300) |> List.replace_at(0, :nan)
          row2 = List.duplicate(-3.0, 300) |> List.replace_at(37, :nan)
          row3 = List.duplicate(4.0, 300) |> List.replace_at(299, :nan)
          x = Nx.tensor([row0, row1, row2, row3], type: type)
          xg = to_gpu(x)

          fun_last = fn t -> {Nx.reduce_max(t, axes: [-1]), Nx.reduce_min(t, axes: [-1])} end
          {out_last, jit_l} = run_m4_jit!(fun_last, [xg])
          assert jit_l >= 2
          assert_tuple_close(out_last, fun_last.(x), atol: 1.0e-3, rtol: 1.0e-3)

          {mx_l, mn_l} = out_last
          assert [5.0, :nan, :nan, :nan] == Nx.to_flat_list(Nx.as_type(to_cpu(mx_l), :f32))
          assert [-4.0, :nan, :nan, :nan] == Nx.to_flat_list(Nx.as_type(to_cpu(mn_l), :f32))

          # Strided axis 0 reduction with NaN
          fun_ax0 = fn t -> {Nx.reduce_max(t, axes: [0]), Nx.reduce_min(t, axes: [0])} end
          {out_ax0, jit_0} = run_m4_jit!(fun_ax0, [xg])
          assert jit_0 >= 2
          assert_tuple_close(out_ax0, fun_ax0.(x), atol: 1.0e-3, rtol: 1.0e-3)
        end
      end
    end

    @tag :gpu
    test "matches integer reductions bit-for-bit across s8..s64, u8..u64 including signed overflow wrapping and all/any" do
      if metal4_test_enabled?() do
        # Signed wrapping overflow tests across s8, s16, s32, s64 (both TG-parallel cols=64 and strided axis 0)
        int_cases = [
          {{:s, 8}, [100, 100, -128, -128, 7, 13, -9, 127]},
          {{:s, 16}, [30_000, 30_000, -32_768, -32_768, 257, 19, -5, 32_767]},
          {{:s, 32}, [2_000_000_000, 2_000_000_000, -2_147_483_648, -1, 65_537, 65_537, 3, -7]},
          {{:s, 64},
           [
             9_000_000_000_000_000_000,
             9_000_000_000_000_000_000,
             -9_223_372_036_854_775_808,
             -1,
             3,
             5,
             -7,
             11
           ]},
          {{:u, 8}, [200, 200, 0, 1, 255, 17, 3, 9]},
          {{:u, 16}, [50_000, 50_000, 0, 1, 65_535, 19, 5, 7]},
          {{:u, 32}, [3_000_000_000, 3_000_000_000, 0, 1, 4_294_967_295, 3, 5, 7]},
          {{:u, 64},
           [
             10_000_000_000_000_000_000,
             10_000_000_000_000_000_000,
             0,
             1,
             18_446_744_073_709_551_615,
             3,
             5,
             7
           ]}
        ]

        for {type, vals} <- int_cases do
          # Repeat to 64 columns to exercise TG-parallel simd/shfl64 path
          row_a = List.flatten(List.duplicate(vals, 8))
          row_b = Enum.reverse(row_a)
          x = Nx.tensor([row_a, row_b], type: type)
          xg = to_gpu(x)

          fun_int = fn t ->
            {
              Nx.sum(t, axes: [-1]),
              Nx.product(t, axes: [-1]),
              Nx.reduce_max(t, axes: [-1]),
              Nx.reduce_min(t, axes: [-1]),
              Nx.all(t, axes: [-1]),
              Nx.any(t, axes: [-1]),
              Nx.sum(t, axes: [0]),
              Nx.reduce_max(t, axes: [0]),
              Nx.reduce_min(t, axes: [0])
            }
          end

          {out, jit_d} = run_m4_jit!(fun_int, [xg])
          assert jit_d >= 9

          if mojo_gpu_enabled?() do
            ref_m = compile_mojo(fun_int, [xg]).(xg)
            assert_tuple_close(out, ref_m)
          end

          # Compare max/min/all/any directly against BinaryBackend
          assert_close_or_nan(elem(out, 2), Nx.reduce_max(x, axes: [-1]))
          assert_close_or_nan(elem(out, 3), Nx.reduce_min(x, axes: [-1]))
          assert_close_or_nan(elem(out, 4), Nx.all(x, axes: [-1]))
          assert_close_or_nan(elem(out, 5), Nx.any(x, axes: [-1]))
          assert_close_or_nan(elem(out, 7), Nx.reduce_max(x, axes: [0]))
          assert_close_or_nan(elem(out, 8), Nx.reduce_min(x, axes: [0]))
        end

        # Verify narrow signed integer wrapping (s8, s16, s32) directly through Codegen.MSL.Reduce
        for {type, msl_u} <- [
              {{:s, 8}, "as_type<int8_t>(uint8_t("},
              {{:s, 16}, "as_type<int16_t>(uint16_t("},
              {{:s, 32}, "as_type<int32_t>("}
            ] do
          all_nodes = %{
            1 => %{id: 1, type: type, shape: {2, 64}},
            2 => %{id: 2, type: type, shape: {2}}
          }

          for op <- [:sum, :product] do
            stage =
              {:reduce,
               %{
                 id: 1,
                 out_node: 2,
                 op: op,
                 input: 1,
                 input_shape: {2, 64},
                 input_type: type,
                 axes: [1],
                 keep_axes: false,
                 out_shape: {2},
                 type: type,
                 size: 2
               }}

            {:ok, k} = DarkFlameMaster.GPU.JIT.lower(stage, all_nodes)
            assert k.source =~ msl_u
            {:ok, ctx} = GPU.context()

            assert {:ok, [_ref], [_meta]} =
                     DarkFlameMaster.GPU.JIT.load_all([k], ctx, gpu_jit: true)
          end
        end
      end
    end

    @tag :gpu
    test "emits exact empty-reduction identities and handles empty outputs and dynamic-shape reductions with 0 recompile" do
      if metal4_test_enabled?() do
        # 1. Static empty reductions (red_size == 0, out_size > 0) for float, s32, u8
        for type <- [{:f, 32}, {:s, 32}, {:u, 8}] do
          x_empty = Nx.broadcast(Nx.tensor(0, type: type), {4, 0})
          xg = to_gpu(x_empty)

          fun_e = fn t ->
            {
              Nx.sum(t, axes: [1]),
              Nx.product(t, axes: [1]),
              Nx.reduce_max(t, axes: [1]),
              Nx.reduce_min(t, axes: [1]),
              Nx.all(t, axes: [1]),
              Nx.any(t, axes: [1])
            }
          end

          {out_e, jit_e} = run_m4_jit!(fun_e, [xg])
          assert jit_e >= 6

          if mojo_gpu_enabled?() do
            ref_e = compile_mojo(fun_e, [xg]).(xg)
            assert_tuple_close(out_e, ref_e)
          end

          # Verify exact identity values
          {s_out, p_out, mx_out, mn_out, all_out, any_out} = out_e
          assert Nx.to_flat_list(to_cpu(all_out)) == [1, 1, 1, 1]
          assert Nx.to_flat_list(to_cpu(any_out)) == [0, 0, 0, 0]

          case type do
            {:f, 32} ->
              assert Nx.to_flat_list(to_cpu(s_out)) == [0.0, 0.0, 0.0, 0.0]
              assert Nx.to_flat_list(to_cpu(p_out)) == [1.0, 1.0, 1.0, 1.0]

              assert Nx.to_flat_list(to_cpu(mx_out)) == [
                       :neg_infinity,
                       :neg_infinity,
                       :neg_infinity,
                       :neg_infinity
                     ]

              assert Nx.to_flat_list(to_cpu(mn_out)) == [
                       :infinity,
                       :infinity,
                       :infinity,
                       :infinity
                     ]

            {:s, 32} ->
              assert Nx.to_flat_list(to_cpu(s_out)) == [0, 0, 0, 0]
              assert Nx.to_flat_list(to_cpu(p_out)) == [1, 1, 1, 1]
              assert Nx.to_flat_list(to_cpu(mx_out)) == List.duplicate(-2_147_483_648, 4)
              assert Nx.to_flat_list(to_cpu(mn_out)) == List.duplicate(2_147_483_647, 4)

            {:u, 8} ->
              assert Nx.to_flat_list(to_cpu(s_out)) == [0, 0, 0, 0]
              assert Nx.to_flat_list(to_cpu(p_out)) == [1, 1, 1, 1]
              assert Nx.to_flat_list(to_cpu(mx_out)) == [0, 0, 0, 0]
              assert Nx.to_flat_list(to_cpu(mn_out)) == [255, 255, 255, 255]
          end
        end

        # 2. Static empty output ({0, 8} -> {0}) emits 0 cmds
        x_empty_out = Nx.broadcast(Nx.tensor(0.0, type: :f32), {0, 8}) |> to_gpu()
        c_empty_out = compile_m4_jit(fn t -> Nx.sum(t, axes: [1]) end, [x_empty_out])
        assert Nx.shape(c_empty_out.(x_empty_out)) == {0}

        # 3. Dynamic-shape contiguous reduction (including 1..311) with 0 recompile
        dyn_red = compile_m4_jit(&Ops.reduce_dyn_sum_max/1, [DarkFlameMaster.dyn({:b, :n}, :f32)])
        b0 = GPU.metal4_bridge_info()

        for {b, n, seed} <- [{3, 1, 950}, {2, 7, 951}, {4, 37, 952}, {5, 311, 953}] do
          x = rand_tensor({b, n}, :f32, seed, 0.8)
          xg = to_gpu(x)
          {os, om} = dyn_red.(xg)
          assert Nx.shape(os) == {b}
          assert Nx.shape(om) == {b}

          {rs, rm} = Ops.reduce_dyn_sum_max(x)
          assert_close_or_nan(os, rs, atol: 1.0e-4, rtol: 1.0e-4)
          assert_close_or_nan(om, rm, atol: 1.0e-5, rtol: 1.0e-5)
        end

        a0 = GPU.metal4_bridge_info()
        assert a0.jit_compile_count == b0.jit_compile_count
        assert a0.queue_switch_count == b0.queue_switch_count
        assert a0.fallback_count == b0.fallback_count

        # 4. Dynamic-shape strided ND reduction with 0 recompile
        dyn_str =
          compile_m4_jit(&Ops.reduce_dyn_strided/1, [DarkFlameMaster.dyn({:a, :b, :c}, :f32)])

        b1 = GPU.metal4_bridge_info()

        for {da, db, dc, seed} <- [{2, 5, 7, 960}, {3, 19, 11, 961}, {4, 1, 6, 962}] do
          x = rand_tensor({da, db, dc}, :f32, seed, 0.5)
          out = dyn_str.(to_gpu(x))
          assert Nx.shape(out) == {da, dc}
          assert_close_or_nan(out, Ops.reduce_dyn_strided(x), atol: 1.0e-4, rtol: 1.0e-4)
        end

        a1 = GPU.metal4_bridge_info()
        assert a1.jit_compile_count == b1.jit_compile_count
        assert a1.queue_switch_count == b1.queue_switch_count
        assert a1.fallback_count == b1.fallback_count

        # 5. Dynamic multi-axis non-contiguous strided reduce ({2, 3, N} over axes [0, 2])
        #    at runtime N = 4 and N = 0 across all 6 reduce ops and f32/bf16/s32
        {:ok, ctx_m} = GPU.context()

        dyn_multi_fun = fn t ->
          {
            Nx.sum(t, axes: [0, 2]),
            Nx.product(t, axes: [0, 2]),
            Nx.reduce_max(t, axes: [0, 2]),
            Nx.reduce_min(t, axes: [0, 2]),
            Nx.all(t, axes: [0, 2]),
            Nx.any(t, axes: [0, 2])
          }
        end

        for {type, eb, tol} <- [{{:f, 32}, 4, 1.0e-4}, {{:bf, 16}, 2, 3.0e-2}, {{:s, 32}, 4, 0.0}] do
          {g_m, _} =
            Dynamic.build_graph(dyn_multi_fun, [DarkFlameMaster.dyn({2, 3, :n}, type)],
              device: :gpu
            )

          {:ok, plan_m} = Metal4Plan.compile(g_m, gpu_ctx: ctx_m, gpu_jit: true)
          bm = GPU.metal4_bridge_info()
          out_sizes = [3 * eb, 3 * eb, 3 * eb, 3 * eb, 3, 3]
          out_types = [type, type, type, type, {:u, 8}, {:u, 8}]

          decode_tuple = fn bins ->
            Enum.zip_with(bins, out_types, &Nx.from_binary(&1, &2)) |> List.to_tuple()
          end

          x4 =
            case type do
              {:s, 32} ->
                Nx.tensor(
                  [
                    [[1, -2, 3, -1], [0, 2, -1, 1], [2, 1, -2, 1]],
                    [[-1, 2, 1, 2], [1, 0, -2, 3], [2, -1, 1, 1]]
                  ],
                  type: :s32
                )

              _ ->
                rand_tensor({2, 3, 4}, type, 970, 0.5)
            end

          x0 = Nx.broadcast(Nx.tensor(0, type: type), {2, 3, 0})

          # Run N = 4 first, then N = 0 (proving empty identity fill runs before red-axis divisor guards)
          {:ok, bin4, scr4} = Metal4Plan.encode(plan_m, {4})

          {:ok, bins4} =
            GPU.exec_metal4(
              ctx_m,
              bin4,
              [Nx.to_binary(x4)],
              out_sizes,
              scr4,
              :host,
              [],
              0,
              plan_m.jit_refs
            )

          assert_tuple_close(decode_tuple.(bins4), dyn_multi_fun.(x4), atol: tol, rtol: tol)

          {:ok, bin0, scr0} = Metal4Plan.encode(plan_m, {0})

          {:ok, bins0} =
            GPU.exec_metal4(
              ctx_m,
              bin0,
              [Nx.to_binary(x0)],
              out_sizes,
              scr0,
              :host,
              [],
              0,
              plan_m.jit_refs
            )

          out0 = decode_tuple.(bins0)
          assert_tuple_close(out0, dyn_multi_fun.(x0), atol: 0.0, rtol: 0.0)

          {s0, p0, mx0, mn0, all0, any0} = out0
          assert Nx.to_flat_list(all0) == [1, 1, 1]
          assert Nx.to_flat_list(any0) == [0, 0, 0]

          case type do
            {:s, 32} ->
              assert Nx.to_flat_list(s0) == [0, 0, 0]
              assert Nx.to_flat_list(p0) == [1, 1, 1]
              assert Nx.to_flat_list(mx0) == List.duplicate(-2_147_483_648, 3)
              assert Nx.to_flat_list(mn0) == List.duplicate(2_147_483_647, 3)

            _ ->
              assert Nx.to_flat_list(s0) == [0.0, 0.0, 0.0]
              assert Nx.to_flat_list(p0) == [1.0, 1.0, 1.0]
              assert Nx.to_flat_list(mx0) == [:neg_infinity, :neg_infinity, :neg_infinity]
              assert Nx.to_flat_list(mn0) == [:infinity, :infinity, :infinity]
          end

          am = GPU.metal4_bridge_info()
          assert am.jit_compile_count == bm.jit_compile_count
          assert am.queue_switch_count == bm.queue_switch_count
          assert am.fallback_count == bm.fallback_count
        end
      end
    end
  end

  describe "MSL softmax: dtypes, all mask modes, >8192 online path, NaN/all-masked rows, and dynamic" do
    @tag :gpu
    test "matches BinaryBackend and Mojo across f32, f16, bf16 and small/medium/large (>8192) widths" do
      if metal4_test_enabled?() do
        for {type, tol} <- [{{:f, 32}, 1.0e-5}, {{:f, 16}, 3.0e-3}, {{:bf, 16}, 2.0e-2}] do
          for {rows, cols, seed} <- [{4, 13, 1001}, {3, 512, 1002}, {2, 9000, 1003}] do
            x = rand_tensor({rows, cols}, type, seed, 1.5)
            xg = to_gpu(x)

            {g, _} = Dynamic.build_graph(&Ops.softmax_plain/1, [xg], device: :gpu)
            assert [{:softmax, %{mask: nil}}] = g.stages

            {out, jit_d} = run_m4_jit!(&Ops.softmax_plain/1, [xg])
            assert jit_d == 1
            assert_close_or_nan(out, Ops.softmax_plain(x), atol: tol, rtol: tol)

            if mojo_gpu_enabled?() do
              ref_m = compile_mojo(&Ops.softmax_plain/1, [xg]).(xg)
              assert_close_or_nan(out, ref_m, atol: tol, rtol: tol)
            end
          end
        end
      end
    end

    @tag :gpu
    test "supports all softmax mask modes (full, col, seq_col, batch_col, batch_seq_col, head_seq_col, additive select, float bias)" do
      if metal4_test_enabled?() do
        x4 = rand_tensor({2, 3, 5, 7}, :f32, 1010, 1.2)
        x4g = to_gpu(x4)

        # Causal mask {1, 1, 5, 7} (:seq_col)
        r_idx = Nx.iota({1, 1, 5, 1}, axis: 2, type: :s64)
        c_idx = Nx.iota({1, 1, 1, 7}, axis: 3, type: :s64)
        causal_mask = Nx.less_equal(c_idx, r_idx)

        mask_cases = [
          {:full, Nx.greater(rand_tensor({2, 3, 5, 7}, :f32, 1011, 1.0), -0.5)},
          {:col, Nx.tensor([[[[1, 1, 0, 1, 0, 1, 1]]]], type: :u8)},
          {:seq_col, causal_mask},
          {:batch_col,
           Nx.tensor([[[[1, 1, 1, 0, 0, 0, 0]]], [[[1, 0, 1, 0, 1, 1, 0]]]], type: :u8)},
          {:batch_seq_col,
           Nx.logical_or(
             Nx.broadcast(causal_mask, {2, 1, 5, 7}),
             Nx.equal(Nx.iota({2, 1, 5, 7}, axis: 3), 0)
           )},
          {:head_seq_col,
           Nx.logical_or(
             Nx.broadcast(causal_mask, {1, 3, 5, 7}),
             Nx.equal(Nx.iota({1, 3, 5, 7}, axis: 3), 0)
           )}
        ]

        for {expected_mode, mask} <- mask_cases do
          mg = to_gpu(mask)

          {g, _} =
            Dynamic.build_graph(&Ops.softmax_scaled_select_mask/2, [x4g, mg], device: :gpu)

          assert [{:softmax, %{mask_mode: ^expected_mode}}] = g.stages

          {out, jit_d} = run_m4_jit!(&Ops.softmax_scaled_select_mask/2, [x4g, mg])
          assert jit_d == 1

          assert_close_or_nan(out, Ops.softmax_scaled_select_mask(x4, mask),
            atol: 1.0e-5,
            rtol: 1.0e-5
          )

          if mojo_gpu_enabled?() do
            ref_m = compile_mojo(&Ops.softmax_scaled_select_mask/2, [x4g, mg]).(x4g, mg)
            assert_close_or_nan(out, ref_m, atol: 1.0e-5, rtol: 1.0e-5)
          end
        end

        # Inline additive select mask (scores + select(mask, 0.0, -1.0e9))
        m_add = causal_mask
        m_add_g = to_gpu(m_add)

        {g_add, _} =
          Dynamic.build_graph(&Ops.softmax_additive_select_mask/2, [x4g, m_add_g], device: :gpu)

        assert [{:softmax, %{mask_additive?: true}}] = g_add.stages
        {out_add, jit_add} = run_m4_jit!(&Ops.softmax_additive_select_mask/2, [x4g, m_add_g])
        assert jit_add == 1

        assert_close_or_nan(out_add, Ops.softmax_additive_select_mask(x4, m_add),
          atol: 1.0e-5,
          rtol: 1.0e-5
        )

        # External additive float bias ({1, 1, 5, 7})
        bias = rand_tensor({1, 1, 5, 7}, :f32, 1020, 0.5)
        bg = to_gpu(bias)
        {g_bias, _} = Dynamic.build_graph(&Ops.softmax_float_bias/2, [x4g, bg], device: :gpu)
        assert [{:softmax, %{mask_fill: :bias_general}}] = g_bias.stages
        {out_bias, jit_bias} = run_m4_jit!(&Ops.softmax_float_bias/2, [x4g, bg])
        assert jit_bias == 1

        assert_close_or_nan(out_bias, Ops.softmax_float_bias(x4, bias),
          atol: 1.0e-5,
          rtol: 1.0e-5
        )
      end
    end

    @tag :gpu
    test "handles NaN, +Inf, and all-masked (-Inf) rows in both cached and >8192 online softmax, plus dynamic shapes with 0 recompile" do
      if metal4_test_enabled?() do
        for cols <- [64, 9000] do
          # Row 0: normal finite + some -Inf, Row 1: all -Inf, Row 2: contains NaN in later simdgroup, Row 3: contains +Inf
          row0 =
            List.duplicate(-1.0, cols)
            |> List.replace_at(0, 2.0)
            |> List.replace_at(cols - 1, :neg_infinity)

          row1 = List.duplicate(:neg_infinity, cols)
          row2 = List.duplicate(0.5, cols) |> List.replace_at(45, :nan)
          row3 = List.duplicate(0.5, cols) |> List.replace_at(cols - 2, :infinity)
          x = Nx.tensor([row0, row1, row2, row3], type: :f32)
          xg = to_gpu(x)

          {out, jit_d} = run_m4_jit!(&Ops.softmax_plain/1, [xg])
          assert jit_d == 1
          assert_close_or_nan(out, Ops.softmax_plain(x), atol: 1.0e-5, rtol: 1.0e-5)

          out_cpu = to_cpu(out)
          assert Enum.all?(Nx.to_flat_list(out_cpu[1]), &(&1 == :nan))
          assert Enum.all?(Nx.to_flat_list(out_cpu[2]), &(&1 == :nan))
          assert Enum.all?(Nx.to_flat_list(out_cpu[3]), &(&1 == :nan))
          assert Nx.to_number(out_cpu[0][cols - 1]) == 0.0
        end

        # Dynamic softmax spanning small -> medium -> >8192 online path with 0 recompilations
        dyn_sm = compile_m4_jit(&Ops.softmax_plain/1, [DarkFlameMaster.dyn({:b, :cols}, :f32)])
        b0 = GPU.metal4_bridge_info()

        for {b, cols, seed} <- [{3, 17, 1030}, {2, 512, 1031}, {2, 9000, 1032}] do
          x = rand_tensor({b, cols}, :f32, seed, 1.0)
          out = dyn_sm.(to_gpu(x))
          assert Nx.shape(out) == {b, cols}
          assert_close_or_nan(out, Ops.softmax_plain(x), atol: 1.0e-5, rtol: 1.0e-5)
        end

        a0 = GPU.metal4_bridge_info()
        assert a0.jit_compile_count == b0.jit_compile_count
        assert a0.queue_switch_count == b0.queue_switch_count
        assert a0.fallback_count == b0.fallback_count
      end
    end
  end

  describe "MSL layer_norm: dtypes, gamma/beta combinations, Bessel denom, cast_before_gamma, donation, >8192, and dynamic" do
    @tag :gpu
    test "matches BinaryBackend and Mojo across f32, f16, bf16, affine variants, Bessel variance, and >8192 cols" do
      if metal4_test_enabled?() do
        for {type, tol} <- [{{:f, 32}, 1.0e-4}, {{:f, 16}, 5.0e-3}, {{:bf, 16}, 3.0e-2}] do
          for cols <- [32, 300, 9000] do
            x = rand_tensor({3, cols}, type, 1100 + cols, 1.0)
            g = rand_tensor({cols}, type, 1110 + cols, 0.5) |> Nx.add(Nx.as_type(1.0, type))
            b = rand_tensor({cols}, type, 1120 + cols, 0.25)
            {xg, gg, bg} = {to_gpu(x), to_gpu(g), to_gpu(b)}

            {gr, _} = Dynamic.build_graph(&Ops.layer_norm_full/3, [xg, gg, bg], device: :gpu)
            assert [{:layer_norm, %{gamma: gid, beta: bid}}] = gr.stages
            assert gid != nil and bid != nil

            {out, jit_d} = run_m4_jit!(&Ops.layer_norm_full/3, [xg, gg, bg])
            assert jit_d == 1
            assert_close_or_nan(out, Ops.layer_norm_full(x, g, b), atol: tol, rtol: tol)

            if mojo_gpu_enabled?() do
              ref_m = compile_mojo(&Ops.layer_norm_full/3, [xg, gg, bg]).(xg, gg, bg)
              assert_close_or_nan(out, ref_m, atol: tol, rtol: tol)
            end
          end
        end

        # Without gamma/beta, gamma-only, beta-only, and Bessel-corrected (cols - 1) variance
        x = rand_tensor({4, 128}, :f32, 1130, 1.2)
        g = rand_tensor({128}, :f32, 1131, 0.4) |> Nx.add(1.0)
        b = rand_tensor({128}, :f32, 1132, 0.3)
        {xg, gg, bg} = {to_gpu(x), to_gpu(g), to_gpu(b)}

        {o_na, j_na} = run_m4_jit!(&Ops.layer_norm_no_affine/1, [xg])
        assert j_na == 1
        assert_close_or_nan(o_na, Ops.layer_norm_no_affine(x), atol: 1.0e-4, rtol: 1.0e-4)

        {o_go, j_go} = run_m4_jit!(&Ops.layer_norm_gamma_only/2, [xg, gg])
        assert j_go == 1
        assert_close_or_nan(o_go, Ops.layer_norm_gamma_only(x, g), atol: 1.0e-4, rtol: 1.0e-4)

        {o_bo, j_bo} = run_m4_jit!(&Ops.layer_norm_beta_only/2, [xg, bg])
        assert j_bo == 1
        assert_close_or_nan(o_bo, Ops.layer_norm_beta_only(x, b), atol: 1.0e-4, rtol: 1.0e-4)

        {g_bes, _} = Dynamic.build_graph(&Ops.layer_norm_bessel/3, [xg, gg, bg], device: :gpu)

        assert [{:layer_norm, %{denom_mean: {:static, 128.0}, denom_var: {:static, 127.0}}}] =
                 g_bes.stages

        {o_bes, j_bes} = run_m4_jit!(&Ops.layer_norm_bessel/3, [xg, gg, bg])
        assert j_bes == 1
        assert_close_or_nan(o_bes, Ops.layer_norm_bessel(x, g, b), atol: 1.0e-4, rtol: 1.0e-4)
      end
    end

    @tag :gpu
    test "supports layer_norm in-place donation (accepted & refused, cached & >8192), cast_before_gamma, and dynamic shapes" do
      if metal4_test_enabled?() do
        # 1. In-place donation (both cached cols=256 and 3-pass cols=9000)
        for cols <- [256, 9000] do
          x = rand_tensor({3, cols}, :f32, 1140 + cols, 1.0)
          g = rand_tensor({cols}, :f32, 1141 + cols, 0.3) |> Nx.add(1.0)
          b = rand_tensor({cols}, :f32, 1142 + cols, 0.2)
          {gg, bg} = {to_gpu(g), to_gpu(b)}
          expected = Ops.layer_norm_full(x, g, b)

          compiled = compile_m4_jit(&Ops.layer_norm_full/3, [Nx.donatable(to_gpu(x)), gg, bg])

          # Accepted donation (in-place entry runs)
          out_acc = compiled.(Nx.donatable(to_gpu(x)), gg, bg)
          assert_close_or_nan(out_acc, expected, atol: 1.0e-4, rtol: 1.0e-4)

          # Refused donation at runtime (aliased ref keeps original x untouched)
          %Nx.Tensor{data: %Backend{ref: keep_ref} = keep_data} = x_keep = to_gpu(x)
          {:ok, alias_ref} = GPU.alias(keep_ref)
          x_alias = %Nx.Tensor{x_keep | data: %Backend{keep_data | ref: alias_ref}}
          out_ref = compiled.(Nx.donatable(x_alias), gg, bg)
          assert_close_or_nan(out_ref, expected, atol: 1.0e-4, rtol: 1.0e-4)
          assert_close_or_nan(x_keep, x, atol: 0.0, rtol: 0.0)
        end

        # 2. cast_before_gamma? flag in Codegen.MSL.Norm emits intermediate bf16/f16 cast
        all_nodes = %{
          1 => %{id: 1, type: {:bf, 16}, shape: {2, 64}},
          2 => %{id: 2, type: {:bf, 16}, shape: {64}},
          3 => %{id: 3, type: {:bf, 16}, shape: {2, 64}}
        }

        base_ln = %{
          id: 1,
          out_node: 3,
          input: 1,
          input_type: {:bf, 16},
          gamma: 2,
          beta: nil,
          denom_mean: {:static, 64.0},
          denom_var: {:static, 64.0},
          eps: 1.0e-5,
          rows: 2,
          cols: 64,
          out_shape: {2, 64},
          type: {:bf, 16},
          size: 128
        }

        {:ok, k_cbg_false} =
          DarkFlameMaster.GPU.JIT.lower(
            {:layer_norm, Map.put(base_ln, :cast_before_gamma?, false)},
            all_nodes
          )

        {:ok, k_cbg_true} =
          DarkFlameMaster.GPU.JIT.lower(
            {:layer_norm, Map.put(base_ln, :cast_before_gamma?, true)},
            all_nodes
          )

        assert k_cbg_false.key != k_cbg_true.key
        assert k_cbg_true.source =~ "float(bfloat("
        refute k_cbg_false.source =~ "float(bfloat("

        # 3. Dynamic layer_norm (including dynamic Bessel denom_var = cols - 1) with 0 recompile
        dyn_ln =
          compile_m4_jit(
            &Ops.layer_norm_bessel/3,
            [
              DarkFlameMaster.dyn({:b, :cols}, :f32),
              DarkFlameMaster.dyn({:cols}, :f32),
              DarkFlameMaster.dyn({:cols}, :f32)
            ]
          )

        b0 = GPU.metal4_bridge_info()

        for {b, cols, seed} <- [{2, 32, 1150}, {4, 256, 1151}, {2, 9000, 1152}] do
          x = rand_tensor({b, cols}, :f32, seed, 1.0)
          g = rand_tensor({cols}, :f32, seed + 10, 0.3) |> Nx.add(1.0)
          be = rand_tensor({cols}, :f32, seed + 20, 0.2)
          out = dyn_ln.(to_gpu(x), to_gpu(g), to_gpu(be))
          assert Nx.shape(out) == {b, cols}
          assert_close_or_nan(out, Ops.layer_norm_bessel(x, g, be), atol: 1.0e-4, rtol: 1.0e-4)
        end

        a0 = GPU.metal4_bridge_info()
        assert a0.jit_compile_count == b0.jit_compile_count
        assert a0.queue_switch_count == b0.queue_switch_count
        assert a0.fallback_count == b0.fallback_count
      end
    end

    @tag :gpu
    test "strided reduce and masked softmax safely guard crafted JitParams bounds" do
      if metal4_test_enabled?() do
        {:ok, ctx} = GPU.context()

        # 1. Dynamic strided multi-axis reduce: tamper stride/divisor words (w2..) to 0 and 999_999
        red_fn = fn x -> Nx.sum(x, axes: [0, 2]) end

        {g_red, _} =
          Dynamic.build_graph(red_fn, [DarkFlameMaster.dyn({:a, :b, :c}, :f32)], device: :gpu)

        {:ok, plan_red} = Metal4Plan.compile(g_red, gpu_ctx: ctx, gpu_jit: true)
        [red_k] = plan_red.jit_kernels
        assert length(red_k.params_layout) >= 3

        {:ok, bin_red, scr_red} = Metal4Plan.encode(plan_red, {2, 3, 4})
        red_in = rand_tensor({2, 3, 4}, :f32, 1180, 0.5) |> Nx.to_binary()

        <<hdr_r::binary-size(24), pre_r::binary-size(376), w01::binary-size(8),
          _rest_w::binary-size(120)>> = bin_red

        for forged <- [0, 999_999] do
          forged_tail =
            for _ <- 1..30, into: <<>>, do: <<forged::unsigned-little-32>>

          tampered_r = <<hdr_r::binary, pre_r::binary, w01::binary, forged_tail::binary>>

          {:ok, [_out_r]} =
            GPU.exec_metal4(
              ctx,
              tampered_r,
              [red_in],
              [3 * 4],
              scr_red,
              :host,
              [],
              0,
              plan_red.jit_refs
            )
        end

        # 2. Masked :batch_col softmax: tamper per-batch word `w_pb` to 0 (div-by-zero) and 1 (OOB)
        sm_x = rand_tensor({2, 3, 4, 8}, :f32, 1181, 0.5)
        sm_m = Nx.tensor([[[[1, 1, 1, 1, 0, 0, 0, 0]]], [[[1, 1, 0, 0, 0, 0, 0, 0]]]], type: :u8)

        {g_sm, _} =
          Dynamic.build_graph(&Ops.softmax_scaled_select_mask/2, [to_gpu(sm_x), to_gpu(sm_m)],
            device: :gpu
          )

        assert [{:softmax, %{mask_mode: :batch_col}}] = g_sm.stages
        {:ok, plan_sm} = Metal4Plan.compile(g_sm, gpu_ctx: ctx, gpu_jit: true)
        [sm_k] = plan_sm.jit_kernels
        pb_idx = length(sm_k.params_layout) - 1
        assert pb_idx >= 4

        {:ok, bin_sm, scr_sm} = Metal4Plan.encode(plan_sm, {})
        <<hdr_s::binary-size(24), pre_s::binary-size(376), params_s::binary-size(128)>> = bin_sm
        pb_byte_off = pb_idx * 4
        pb_tail_len = 128 - pb_byte_off - 4

        <<p_head::binary-size(^pb_byte_off), _old_pb::unsigned-little-32,
          p_tail::binary-size(^pb_tail_len)>> = params_s

        sm_params = {Nx.to_binary(sm_x), Nx.to_binary(sm_m)}
        sm_inputs = Enum.map(g_sm.inputs, fn %{param_idx: i} -> elem(sm_params, i) end)

        for forged_pb <- [0, 1] do
          tampered_s =
            <<hdr_s::binary, pre_s::binary, p_head::binary, forged_pb::unsigned-little-32,
              p_tail::binary>>

          {:ok, [_out_s]} =
            GPU.exec_metal4(
              ctx,
              tampered_s,
              sm_inputs,
              [2 * 3 * 4 * 8 * 4],
              scr_sm,
              :host,
              [],
              0,
              plan_sm.jit_refs
            )
        end
      end
    end
  end

  describe "MSL transpose: 2D/3D tiled, 4D..8D permutations, all dtypes, empty, misaligned, and dynamic" do
    @tag :gpu
    test "matches BinaryBackend and Mojo across 2D tiled (square/non-square/unaligned), 3D/4D attention, 5D/6D/8D, and all 11 dtypes" do
      if metal4_test_enabled?() do
        # 1. Verify 2D and 4D [0,1,3,2] collapse to bank-conflict-free tiled 2D entry
        {g2, _} =
          Dynamic.build_graph(&Ops.transpose_2d/1, [Nx.template({17, 53}, :f32)], device: :gpu)

        assert [{:transpose, _} = tr_stage] = g2.stages
        {:ok, k_tiled} = DarkFlameMaster.GPU.JIT.lower(tr_stage, g2.nodes)
        assert k_tiled.entry == "dfm_jit_transpose_tiled_2d"
        assert k_tiled.source =~ "tile[16][17]"

        {g_kv, _} =
          Dynamic.build_graph(&Ops.transpose_attn_kv/1, [Nx.template({2, 4, 19, 37}, :f16)],
            device: :gpu
          )

        assert [{:transpose, _} = kv_stage] = g_kv.stages
        {:ok, k_kv} = DarkFlameMaster.GPU.JIT.lower(kv_stage, g_kv.nodes)
        assert k_kv.entry == "dfm_jit_transpose_tiled_2d"

        # 2. 2D tiled across square, non-square, tiny, odd, and > tile sizes
        for shape <- [{1, 1}, {1, 17}, {17, 1}, {3, 5}, {16, 16}, {17, 53}, {129, 31}, {64, 64}] do
          x = rand_tensor(shape, :f32, 1200 + elem(shape, 0) + elem(shape, 1), 1.0)
          xg = to_gpu(x)
          {out, jit_d} = run_m4_jit!(&Ops.transpose_2d/1, [xg])
          assert jit_d == 1
          assert Nx.to_binary(to_cpu(out)) == Nx.to_binary(Ops.transpose_2d(x))

          if mojo_gpu_enabled?() do
            ref_m = compile_mojo(&Ops.transpose_2d/1, [xg]).(xg)
            assert Nx.to_binary(to_cpu(out)) == Nx.to_binary(to_cpu(ref_m))
          end
        end

        # 3. 3D batched tiled, 4D attention layouts ([0,2,1,3], [0,1,3,2], [0,2,3,1]), 5D, 6D, 8D
        nd_cases = [
          {&Ops.transpose_3d_batched/1, {5, 19, 37}},
          {&Ops.transpose_attn_bshd_to_bhsd/1, {2, 17, 4, 13}},
          {&Ops.transpose_attn_kv/1, {2, 4, 17, 13}},
          {&Ops.transpose_attn_0231/1, {2, 5, 7, 11}},
          {&Ops.transpose_5d/1, {2, 3, 4, 3, 5}},
          {&Ops.transpose_6d/1, {2, 3, 2, 3, 2, 5}},
          {&Ops.transpose_8d/1, {2, 2, 2, 3, 2, 2, 2, 3}}
        ]

        for {fun, shape} <- nd_cases do
          x = Nx.iota(shape, type: :s32)
          xg = to_gpu(x)
          {out, jit_d} = run_m4_jit!(fun, [xg])
          assert jit_d == 1
          assert Nx.to_binary(to_cpu(out)) == Nx.to_binary(fun.(x))

          if mojo_gpu_enabled?() do
            ref_m = compile_mojo(fun, [xg]).(xg)
            assert Nx.to_binary(to_cpu(out)) == Nx.to_binary(to_cpu(ref_m))
          end
        end

        # 4. All 11 Metal dtypes (both tiled 2D and 4D attention [0, 2, 1, 3])
        all_dtypes = [
          {:bf, 16},
          {:f, 16},
          {:f, 32},
          {:s, 8},
          {:s, 16},
          {:s, 32},
          {:s, 64},
          {:u, 8},
          {:u, 16},
          {:u, 32},
          {:u, 64}
        ]

        for type <- all_dtypes do
          x2 = Nx.iota({19, 23}, type: type)
          x4 = Nx.iota({2, 5, 3, 7}, type: type)
          {o2, j2} = run_m4_jit!(&Ops.transpose_2d/1, [to_gpu(x2)])
          {o4, j4} = run_m4_jit!(&Ops.transpose_attn_bshd_to_bhsd/1, [to_gpu(x4)])
          assert j2 == 1
          assert j4 == 1
          assert Nx.to_binary(to_cpu(o2)) == Nx.to_binary(Ops.transpose_2d(x2))
          assert Nx.to_binary(to_cpu(o4)) == Nx.to_binary(Ops.transpose_attn_bshd_to_bhsd(x4))
        end

        # 5. Unit-dim collapse identity transpose, empty tensors, and misaligned slice input
        x_unit = Nx.iota({1, 7, 1, 11}, type: :f32)
        unit_fn = fn t -> Nx.transpose(t, axes: [2, 1, 0, 3]) end
        {o_u, j_u} = run_m4_jit!(unit_fn, [to_gpu(x_unit)])
        assert j_u == 1
        assert Nx.to_binary(to_cpu(o_u)) == Nx.to_binary(unit_fn.(x_unit))

        x_empty = Nx.broadcast(Nx.tensor(0.0, type: :f32), {4, 0, 8}) |> to_gpu()
        c_empty = compile_m4_jit(&Ops.transpose_3d_batched/1, [x_empty])
        assert Nx.shape(c_empty.(x_empty)) == {4, 8, 0}

        x_big = Nx.iota({23, 29}, type: :bf16)
        mis_fn = fn t -> Nx.slice(t, [1, 1], [19, 23]) |> Nx.transpose(axes: [1, 0]) end
        {o_mis, j_mis} = run_m4_jit!(mis_fn, [to_gpu(x_big)])
        assert j_mis >= 1
        assert Nx.to_binary(to_cpu(o_mis)) == Nx.to_binary(mis_fn.(x_big))

        # 6. Dynamic polymorphism for both tiled 2D ([0,1,3,2]) and general 4D ([0,2,1,3]) with 0 recompile
        dyn_tiled =
          compile_m4_jit(&Ops.transpose_attn_kv/1, [DarkFlameMaster.dyn({:b, :h, :s, :d}, :f32)])

        dyn_nd =
          compile_m4_jit(
            &Ops.transpose_attn_bshd_to_bhsd/1,
            [DarkFlameMaster.dyn({:b, :s, :h, :d}, :f32)]
          )

        b0 = GPU.metal4_bridge_info()

        for {b, h, s, d} <- [{1, 2, 5, 7}, {3, 4, 19, 33}, {2, 8, 32, 64}] do
          xt = Nx.iota({b, h, s, d}, type: :f32)
          ot = dyn_tiled.(to_gpu(xt))
          assert Nx.shape(ot) == {b, h, d, s}
          assert Nx.to_binary(to_cpu(ot)) == Nx.to_binary(Ops.transpose_attn_kv(xt))

          xn = Nx.iota({b, s, h, d}, type: :f32)
          on = dyn_nd.(to_gpu(xn))
          assert Nx.shape(on) == {b, h, s, d}
          assert Nx.to_binary(to_cpu(on)) == Nx.to_binary(Ops.transpose_attn_bshd_to_bhsd(xn))
        end

        a0 = GPU.metal4_bridge_info()
        assert a0.jit_compile_count == b0.jit_compile_count
        assert a0.queue_switch_count == b0.queue_switch_count
        assert a0.fallback_count == b0.fallback_count
      end
    end
  end

  describe "MSL concatenate: all axes, 2..13 and >13 inputs, all dtypes, empty inputs, and dynamic" do
    @tag :gpu
    test "matches BinaryBackend and Mojo across axis 0/middle/last, 2..13 and 15 inputs, repeated buffers, all dtypes, empty inputs, and dynamic shapes" do
      if metal4_test_enabled?() do
        # 1. Axis 0, middle, and last across 2 and 3 inputs
        a = Nx.iota({2, 3, 4}, type: :f32)
        b = Nx.add(Nx.iota({2, 5, 4}, type: :f32), 100.0)
        c = Nx.add(Nx.iota({2, 1, 4}, type: :f32), 200.0)
        {ag, bg, cg} = {to_gpu(a), to_gpu(b), to_gpu(c)}
        {o_mid, j_mid} = run_m4_jit!(&Ops.concat_3_mid/3, [ag, bg, cg])
        assert j_mid == 1
        assert Nx.to_binary(to_cpu(o_mid)) == Nx.to_binary(Ops.concat_3_mid(a, b, c))

        if mojo_gpu_enabled?() do
          ref_mid = compile_mojo(&Ops.concat_3_mid/3, [ag, bg, cg]).(ag, bg, cg)
          assert Nx.to_binary(to_cpu(o_mid)) == Nx.to_binary(to_cpu(ref_mid))
        end

        for ax <- [0, 1, 2] do
          x0 = Nx.iota({3, 4, 5}, type: :s32)
          x1 = Nx.add(Nx.iota({3, 4, 5}, type: :s32), 1000)
          fn_ax = fn u, v -> Nx.concatenate([u, v], axis: ax) end
          {o_ax, j_ax} = run_m4_jit!(fn_ax, [to_gpu(x0), to_gpu(x1)])
          assert j_ax == 1
          assert Nx.to_binary(to_cpu(o_ax)) == Nx.to_binary(fn_ax.(x0, x1))
        end

        # 2. Repeated identical input buffer (read-read aliasing allowed!)
        rep_fn = fn u -> Nx.concatenate([u, u, u], axis: 1) end
        x_rep = Nx.iota({4, 7}, type: :f32)
        {o_rep, j_rep} = run_m4_jit!(rep_fn, [to_gpu(x_rep)])
        assert j_rep == 1
        assert Nx.to_binary(to_cpu(o_rep)) == Nx.to_binary(rep_fn.(x_rep))

        # 3. 13 inputs (max single-dispatch) and 15 inputs (>13 multi-dispatch scratch tree!)
        in13 = for i <- 0..12, do: Nx.add(Nx.iota({3, 2, rem(i, 4) + 1}, type: :f32), i * 100.0)
        in13_g = Enum.map(in13, &to_gpu/1)
        {o13, j13} = run_m4_jit!(&Ops.concat_13_last/13, in13_g)
        assert j13 == 1
        assert Nx.to_binary(to_cpu(o13)) == Nx.to_binary(apply(&Ops.concat_13_last/13, in13))

        in15 = for i <- 0..14, do: Nx.add(Nx.iota({2, rem(i, 3) + 1, 5}, type: :f32), i * 100.0)
        in15_g = Enum.map(in15, &to_gpu/1)
        {o15, j15} = run_m4_jit!(&Ops.concat_15_mid/15, in15_g)
        assert j15 == 2
        assert Nx.to_binary(to_cpu(o15)) == Nx.to_binary(apply(&Ops.concat_15_mid/15, in15))

        if mojo_gpu_enabled?() do
          ref15 = apply(compile_mojo(&Ops.concat_15_mid/15, in15_g), in15_g)
          assert Nx.to_binary(to_cpu(o15)) == Nx.to_binary(to_cpu(ref15))
        end

        # 4. All 11 Metal dtypes
        all_dtypes = [
          {:bf, 16},
          {:f, 16},
          {:f, 32},
          {:s, 8},
          {:s, 16},
          {:s, 32},
          {:s, 64},
          {:u, 8},
          {:u, 16},
          {:u, 32},
          {:u, 64}
        ]

        for type <- all_dtypes do
          u = Nx.iota({2, 3, 4}, type: type)
          v = Nx.iota({2, 5, 4}, type: type)
          fn_t = fn p, q -> Nx.concatenate([p, q], axis: 1) end
          {ot, jt} = run_m4_jit!(fn_t, [to_gpu(u), to_gpu(v)])
          assert jt == 1
          assert Nx.to_binary(to_cpu(ot)) == Nx.to_binary(fn_t.(u, v))
        end

        # 5. Empty inputs (mixed empty + nonempty, and all-empty -> 0 cmds)
        e0 = Nx.broadcast(Nx.tensor(0.0, type: :f32), {2, 0, 4})
        ne1 = Nx.iota({2, 3, 4}, type: :f32)
        ne2 = Nx.add(Nx.iota({2, 2, 4}, type: :f32), 50.0)
        {o_me, j_me} = run_m4_jit!(&Ops.concat_3_mid/3, [to_gpu(e0), to_gpu(ne1), to_gpu(ne2)])
        assert j_me == 1
        assert Nx.to_binary(to_cpu(o_me)) == Nx.to_binary(Ops.concat_3_mid(e0, ne1, ne2))

        all_e_fn = fn u, v -> Nx.concatenate([u, v], axis: 1) end
        c_all_e = compile_m4_jit(all_e_fn, [to_gpu(e0), to_gpu(e0)])
        assert Nx.shape(c_all_e.(to_gpu(e0), to_gpu(e0))) == {2, 0, 4}

        # 6. Dynamic shapes (3-input and 15-input >13 tree) with 0 recompile and 0 queue switch
        dyn_cat3 =
          compile_m4_jit(
            &Ops.concat_3_mid/3,
            [
              DarkFlameMaster.dyn({:b, :s1, :d}, :f32),
              DarkFlameMaster.dyn({:b, :s2, :d}, :f32),
              DarkFlameMaster.dyn({:b, :s3, :d}, :f32)
            ]
          )

        dyn_cat15 =
          compile_m4_jit(
            &Ops.concat_15_mid/15,
            List.duplicate(DarkFlameMaster.dyn({:b, :s, :d}, :f32), 15)
          )

        b0 = GPU.metal4_bridge_info()

        for {b, s1, s2, s3, d} <- [{1, 2, 3, 4, 5}, {3, 7, 1, 9, 11}, {2, 5, 5, 5, 16}] do
          u1 = Nx.iota({b, s1, d}, type: :f32)
          u2 = Nx.add(Nx.iota({b, s2, d}, type: :f32), 100.0)
          u3 = Nx.add(Nx.iota({b, s3, d}, type: :f32), 200.0)
          o3 = dyn_cat3.(to_gpu(u1), to_gpu(u2), to_gpu(u3))
          assert Nx.shape(o3) == {b, s1 + s2 + s3, d}
          assert Nx.to_binary(to_cpu(o3)) == Nx.to_binary(Ops.concat_3_mid(u1, u2, u3))

          xs15 = for i <- 0..14, do: Nx.add(Nx.iota({b, s1, d}, type: :f32), i * 10.0)
          o15_d = apply(dyn_cat15, Enum.map(xs15, &to_gpu/1))
          assert Nx.shape(o15_d) == {b, 15 * s1, d}
          assert Nx.to_binary(to_cpu(o15_d)) == Nx.to_binary(apply(&Ops.concat_15_mid/15, xs15))
        end

        a0 = GPU.metal4_bridge_info()
        assert a0.jit_compile_count == b0.jit_compile_count
        assert a0.queue_switch_count == b0.queue_switch_count
        assert a0.fallback_count == b0.fallback_count
      end
    end

    @tag :gpu
    test "concatenate, rank-5 transpose_nd, and tiled_transpose_2d safely guard crafted plans" do
      if metal4_test_enabled?() do
        {:ok, ctx} = GPU.context()

        # 1. Concatenate: total_axis=3 with c0=1, c1=1 passes validator yet exits safely (zero OOB)
        cat_fn = fn a, b -> Nx.concatenate([a, b], axis: 0) end
        ca = Nx.tensor([1.0, 2.0], type: :f32)
        cb = Nx.tensor([3.0], type: :f32)
        {g_cat, _} = Dynamic.build_graph(cat_fn, [to_gpu(ca), to_gpu(cb)], device: :gpu)
        {:ok, plan_cat} = Metal4Plan.compile(g_cat, gpu_ctx: ctx, gpu_jit: true)
        {:ok, bin_cat, scr_cat} = Metal4Plan.encode(plan_cat, {})

        <<hdr_c::binary-size(24), pre_c::binary-size(376), w_outer::unsigned-little-32,
          w_inner::unsigned-little-32, _w_tot::unsigned-little-32, _w_c0::unsigned-little-32,
          _w_c1::unsigned-little-32, tail_c::binary-size(108)>> = bin_cat

        tampered_cat =
          <<hdr_c::binary, pre_c::binary, w_outer::unsigned-little-32,
            w_inner::unsigned-little-32, 3::unsigned-little-32, 1::unsigned-little-32,
            1::unsigned-little-32, tail_c::binary>>

        cat_params = {Nx.to_binary(ca), Nx.to_binary(cb)}
        cat_inputs = Enum.map(g_cat.inputs, fn %{param_idx: i} -> elem(cat_params, i) end)

        {:ok, [_out_cat]} =
          GPU.exec_metal4(
            ctx,
            tampered_cat,
            cat_inputs,
            [3 * 4],
            scr_cat,
            :host,
            [],
            0,
            plan_cat.jit_refs
          )

        # 2. Rank-5 transpose_nd (k > 4): forged zero dim, product > w_tot, and u64 overflow all exit safely
        t5_fn = fn x -> Nx.transpose(x, axes: [4, 2, 0, 3, 1]) end
        t5_in = Nx.iota({2, 2, 2, 2, 2}, type: :f32)
        {g_t5, _} = Dynamic.build_graph(t5_fn, [to_gpu(t5_in)], device: :gpu)
        {:ok, plan_t5} = Metal4Plan.compile(g_t5, gpu_ctx: ctx, gpu_jit: true)
        {:ok, bin_t5, scr_t5} = Metal4Plan.encode(plan_t5, {})

        <<hdr_t5::binary-size(24), pre_t5::binary-size(376), _d0_4::binary-size(20),
          w_tot_t5::unsigned-little-32, tail_t5::binary-size(104)>> = bin_t5

        assert w_tot_t5 == 32

        for forged_dims <- [
              [0, 2, 2, 2, 2],
              [1000, 2, 2, 2, 2],
              [0x100000, 0x100000, 0x100000, 0x100000, 0x100000]
            ] do
          d_bin = for d <- forged_dims, into: <<>>, do: <<d::unsigned-little-32>>

          tampered_t5 =
            <<hdr_t5::binary, pre_t5::binary, d_bin::binary, w_tot_t5::unsigned-little-32,
              tail_t5::binary>>

          {:ok, [_out_t5]} =
            GPU.exec_metal4(
              ctx,
              tampered_t5,
              [Nx.to_binary(t5_in)],
              [32 * 4],
              scr_t5,
              :host,
              [],
              0,
              plan_t5.jit_refs
            )
        end

        # 3. tiled_transpose_2d with smaller crafted tg ({128,1,1} and {32,1,1}):
        # loops over all 256 tile positions so output is exact with zero uninit reads
        t2_fn = fn x -> Nx.transpose(x, axes: [0, 2, 1]) end
        t2_in = Nx.iota({2, 17, 19}, type: :f32)
        {g_t2, _} = Dynamic.build_graph(t2_fn, [to_gpu(t2_in)], device: :gpu)
        {:ok, plan_t2} = Metal4Plan.compile(g_t2, gpu_ctx: ctx, gpu_jit: true)
        {:ok, bin_t2, scr_t2} = Metal4Plan.encode(plan_t2, {})

        # tx sits at cmd offset 28 (plan offset 24 + 28 = 52)
        <<hdr_t2::binary-size(24), cmd_hdr_pre::binary-size(28), _old_tx::unsigned-little-32,
          cmd_rest::binary>> = bin_t2

        expected_t2 = Nx.to_binary(t2_fn.(t2_in))

        for small_tx <- [128, 32] do
          tampered_t2 =
            <<hdr_t2::binary, cmd_hdr_pre::binary, small_tx::unsigned-little-32,
              cmd_rest::binary>>

          {:ok, [out_t2_bin]} =
            GPU.exec_metal4(
              ctx,
              tampered_t2,
              [Nx.to_binary(t2_in)],
              [2 * 17 * 19 * 4],
              scr_t2,
              :host,
              [],
              0,
              plan_t2.jit_refs
            )

          assert out_t2_bin == expected_t2
        end

        # Metal4Plan.encode also accepts hardware-capped max_tg < 256 (e.g. 128) cleanly
        {g_t2_dyn, _} =
          Dynamic.build_graph(t2_fn, [DarkFlameMaster.dyn({2, :r, 19}, :f32)], device: :gpu)

        {:ok, plan_t2_dyn} = Metal4Plan.compile(g_t2_dyn, gpu_ctx: ctx, gpu_jit: true)
        capped_plan = %{plan_t2_dyn | jit_metas: [%{max_tg: 128}]}
        {:ok, bin_capped, scr_capped} = Metal4Plan.encode(capped_plan, {17})
        <<_hdr_cap::binary-size(52), cap_tx::unsigned-little-32, _cap_rest::binary>> = bin_capped
        assert cap_tx == 128

        {:ok, [out_cap_bin]} =
          GPU.exec_metal4(
            ctx,
            bin_capped,
            [Nx.to_binary(t2_in)],
            [2 * 17 * 19 * 4],
            scr_capped,
            :host,
            [],
            0,
            plan_t2_dyn.jit_refs
          )

        assert out_cap_bin == expected_t2
      end
    end

    test "direct GPU.JIT.lower rejects invalid concatenate axis and mismatched input ranks cleanly" do
      base_st = %{
        id: 1,
        inputs: [
          %{id: 10, shape: {2, 3}, type: {:f, 32}},
          %{id: 11, shape: {2, 4}, type: {:f, 32}}
        ],
        out_node: 20,
        out_shape: {2, 7},
        size: 14,
        type: {:f, 32},
        axis: 2
      }

      assert {:unsupported, {:invalid_concat_axis, 2, 2}} ==
               GPU.JIT.lower({:concatenate, base_st}, %{}, %{})

      assert {:unsupported, {:invalid_concat_axis, -1, 2}} ==
               GPU.JIT.lower({:concatenate, %{base_st | axis: -1}}, %{}, %{})

      bad_rank_st = %{
        base_st
        | axis: 1,
          inputs: [%{id: 10, shape: {7}, type: {:f, 32}}]
      }

      assert {:unsupported, {:invalid_concat_input_rank, 2}} ==
               GPU.JIT.lower({:concatenate, bad_rank_st}, %{}, %{})
    end
  end
end
