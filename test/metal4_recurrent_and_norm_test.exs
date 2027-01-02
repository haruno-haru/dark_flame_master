defmodule DarkFlameMaster.Metal4RecurrentAndNormTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.{
    Backend,
    Donation,
    Dynamic,
    GPU,
    Graph,
    Metal4Plan,
    NN,
    Quantization,
    Recurrence
  }

  defp metal4_enabled? do
    _ = GPU.context()
    info = GPU.metal4_bridge_info()

    if System.get_env("DFM_REQUIRE_METAL4") == "1" do
      assert info.compiled == true and info.available == true and info.enabled == true
      assert info.context_ready == true
      true
    else
      Metal4Plan.bridge_enabled?() and Map.get(info, :context_ready, false) == true
    end
  end

  defp shader_validation_enabled? do
    System.get_env("MTL_SHADER_VALIDATION") == "1"
  end

  defp to_gpu(t) do
    Nx.backend_transfer(t, {Backend, device: :gpu})
  end

  defp host_f32_list(t) do
    t
    |> Nx.backend_copy(Nx.BinaryBackend)
    |> Nx.as_type(:f32)
    |> Nx.to_flat_list()
  end

  defp max_abs_diff(a, b) do
    al = host_f32_list(a)
    bl = host_f32_list(b)
    assert length(al) == length(bl)

    Enum.zip(al, bl)
    |> Enum.reduce(0.0, fn {x, y}, acc -> max(acc, abs(x - y)) end)
  end

  defp assert_allclose(a, b, type) do
    al = host_f32_list(a)
    bl = host_f32_list(b)
    assert length(al) == length(bl)
    {atol, rtol} = tol_pair(type)

    Enum.zip(al, bl)
    |> Enum.each(fn {x, y} ->
      diff = abs(x - y)
      limit = atol + rtol * abs(y)

      assert diff <= limit,
             "mismatch #{x} vs #{y} (diff=#{diff}, limit=#{limit}, type=#{inspect(type)})"
    end)
  end

  defp tol_pair({:f, 32}), do: {1.0e-5, 1.0e-5}
  defp tol_pair({:f, 16}), do: {5.0e-3, 5.0e-3}
  defp tol_pair({:bf, 16}), do: {1.6e-2, 1.6e-2}

  defp deterministic_tensor(shape, type, seed, scale \\ 0.5) do
    n = Tuple.product(shape)

    vals =
      for i <- 0..(n - 1) do
        v = rem((i * 1103 + seed * 7919) * 37, 2003) - 1001
        v / 1001.0 * scale
      end

    Nx.tensor(vals, type: :f32, backend: Nx.BinaryBackend)
    |> Nx.reshape(shape)
    |> Nx.as_type(type)
  end

  defp aperiodic_tensor(shape, type, seed, scale) do
    n = Tuple.product(shape)

    vals =
      for i <- 0..(n - 1) do
        v = :erlang.phash2({seed, i}, 2003) - 1001
        v / 1001.0 * scale
      end

    Nx.tensor(vals, type: :f32, backend: Nx.BinaryBackend)
    |> Nx.reshape(shape)
    |> Nx.as_type(type)
  end

  defp transfer_qw(qw) do
    Quantization.new(
      to_gpu(qw.packed),
      to_gpu(qw.scales),
      if(qw.biases, do: to_gpu(qw.biases), else: nil),
      bits: qw.bits,
      group_size: qw.group_size,
      mode: qw.mode
    )
  end

  defp make_qw(shape, type, seed, scale), do: make_qw(shape, type, seed, scale, 64, :affine)

  defp make_qw(shape, type, seed, scale, gs, mode) do
    Quantization.quantize(aperiodic_tensor(shape, type, seed, scale),
      bits: 4,
      group_size: gs,
      mode: mode
    )
  end

  defp tmpls(list), do: Enum.map(list, &Nx.to_template/1)
  defp gpu_list(list), do: Enum.map(list, &to_gpu/1)
  defp don_t(t), do: Nx.donatable(Nx.to_template(t))

  defp compile_m4(fun, ts, opts \\ []) do
    DarkFlameMaster.compile(fun, ts, Keyword.merge([device: :gpu, metal4_native: true], opts))
  end

  defp jit_m4(fun, opts \\ []) do
    DarkFlameMaster.jit(fun, Keyword.merge([device: :gpu, metal4_native: true], opts))
  end

  defp ptr_of(t) do
    {:ok, addr, _} = GPU.to_pointer(t.data.ref, sync: false)
    addr
  end

  defp host_const(val, type, shape) do
    Nx.broadcast(Nx.tensor(val, type: type, backend: Nx.BinaryBackend), shape)
  end

  describe "NN.causal_depthwise_conv1d/4 validation, CPU fallback, and Metal 4 lowering" do
    test "validates arguments and matches direct reference on BinaryBackend and compiled CPU" do
      x = deterministic_tensor({2, 6, 8}, {:f, 32}, 11)
      w = deterministic_tensor({8, 4}, {:f, 32}, 12)
      st = deterministic_tensor({2, 3, 8}, {:f, 32}, 13)

      assert_raise ArgumentError, ~r/requires 1 <= K <= 8/, fn ->
        NN.causal_depthwise_conv1d(x, deterministic_tensor({8, 9}, {:f, 32}, 1), st)
      end

      assert_raise ArgumentError, ~r/requires state of shape/, fn ->
        NN.causal_depthwise_conv1d(x, w, deterministic_tensor({2, 2, 8}, {:f, 32}, 1))
      end

      # Empty sequence (T == 0) fallback must return empty output and unchanged state cleanly
      x_empty = Nx.from_binary(<<>>, {:f, 32}, backend: Nx.BinaryBackend) |> Nx.reshape({2, 0, 8})
      m_empty = Nx.from_binary(<<>>, {:u, 8}, backend: Nx.BinaryBackend) |> Nx.reshape({2, 0})

      {y_empty_u, st_empty_u} = NN.causal_depthwise_conv1d(x_empty, w, st)
      assert y_empty_u.shape == {2, 0, 8}
      assert max_abs_diff(st_empty_u, st) == 0.0

      {y_empty_m, st_empty_m} = NN.causal_depthwise_conv1d(x_empty, w, st, mask: m_empty)
      assert y_empty_m.shape == {2, 0, 8}
      assert max_abs_diff(st_empty_m, st) == 0.0

      # Zero-width rms_norm_ex must raise ArgumentError (not ArithmeticError)
      x_zero_c = Nx.from_binary(<<>>, {:f, 32}, backend: Nx.BinaryBackend) |> Nx.reshape({2, 0})

      assert_raise ArgumentError, ~r/requires a positive last dimension/, fn ->
        NN.rms_norm_ex(x_zero_c, nil)
      end

      for {dil, act} <- [{1, nil}, {1, :silu}, {3, :silu}] do
        s_rows = 3 * dil
        state = deterministic_tensor({2, s_rows, 8}, {:f, 32}, 20 + dil)
        bias = deterministic_tensor({8}, {:f, 32}, 30 + dil, 0.25)

        fun = fn a, b, c, d ->
          NN.causal_depthwise_conv1d(a, b, c, dilation: dil, activation: act, bias: d)
        end

        {y_bin, st_bin} = fun.(x, w, state, bias)

        cpu_fn = DarkFlameMaster.compile(fun, tmpls([x, w, state, bias]), device: :cpu)
        {y_cpu, st_cpu} = cpu_fn.(x, w, state, bias)
        assert max_abs_diff(y_cpu, y_bin) <= 1.0e-5
        assert max_abs_diff(st_cpu, st_bin) <= 1.0e-5

        # Verify Metal 4 plan compiles and grants strict state donation
        {gpu_graph, _} =
          Dynamic.build_graph(
            fun,
            [Nx.to_template(x), Nx.to_template(w), don_t(state), Nx.to_template(bias)],
            device: :gpu
          )

        assert Graph.has_builtin_custom_kernels?(gpu_graph)
        assert Donation.plan(gpu_graph) == [-1, 2]
        assert {:ok, %Metal4Plan{}} = Metal4Plan.compile(gpu_graph)
      end
    end
  end

  describe "NN.rms_norm_ex/3 validation, CPU fallback, and Metal 4 lowering" do
    test "validates arguments and matches BinaryBackend on CPU across grouped/gated/pre-add modes" do
      x = deterministic_tensor({2, 16}, {:f, 32}, 41)
      g_full = deterministic_tensor({16}, {:f, 32}, 42, 0.8)
      g_grp = deterministic_tensor({4}, {:f, 32}, 43, 0.8)
      gate = deterministic_tensor({2, 16}, {:f, 32}, 44)
      res = deterministic_tensor({2, 16}, {:f, 32}, 45)

      assert_raise ArgumentError, ~r/positive divisor/, fn ->
        NN.grouped_rms_norm(x, g_full, 5)
      end

      cases = [
        fn a, w, z, r ->
          NN.rms_norm_ex(a, w,
            group_size: 4,
            gate: z,
            gate_activation: :sigmoid,
            residual: r
          )
        end,
        fn a, _w, z, _r ->
          NN.rms_norm_ex(a, nil, group_size: 4, gate: z, gate_activation: :silu)
        end,
        fn a, _w, z, _r ->
          NN.gated_rms_norm(a, g_grp, z, group_size: 4, gate_activation: :sigmoid_native)
        end
      ]

      for fun <- cases do
        y_bin = fun.(x, g_full, gate, res)
        cpu_fn = DarkFlameMaster.compile(fun, tmpls([x, g_full, gate, res]), device: :cpu)
        assert max_abs_diff(cpu_fn.(x, g_full, gate, res), y_bin) <= 1.0e-5
      end

      # Verify Metal 4 lowering grants in-place x -> out donation
      norm_fun = fn a, w, z -> NN.gated_rms_norm(a, w, z, group_size: 4) end

      {gpu_graph, _} =
        Dynamic.build_graph(norm_fun, [don_t(x) | tmpls([g_full, gate])], device: :gpu)

      assert Donation.plan(gpu_graph) == [0]
      assert {:ok, %Metal4Plan{}} = Metal4Plan.compile(gpu_graph)
    end
  end

  describe "Recurrence.gated_delta validation, CPU fallback, and Metal 4 lowering" do
    test "validates inputs, matches BinaryBackend on CPU, and grants strict state donation" do
      q = deterministic_tensor({1, 4, 2, 32}, {:f, 32}, 901, 0.2)
      k = deterministic_tensor({1, 4, 2, 32}, {:f, 32}, 902, 0.2)
      v = deterministic_tensor({1, 4, 4, 16}, {:f, 32}, 903, 0.2)
      g = deterministic_tensor({1, 4, 4}, {:f, 32}, 904, 0.3) |> Nx.add(0.6)
      beta = deterministic_tensor({1, 4, 4}, {:f, 32}, 905, 0.3) |> Nx.add(0.5)
      st = deterministic_tensor({1, 4, 16, 32}, {:f, 32}, 906, 0.1)

      assert_raise ArgumentError, ~r/divisible by Hk/, fn ->
        Recurrence.gated_delta(
          q,
          k,
          deterministic_tensor({1, 4, 3, 16}, {:f, 32}, 1),
          deterministic_tensor({1, 4, 3}, {:f, 32}, 2),
          deterministic_tensor({1, 4, 3}, {:f, 32}, 3),
          deterministic_tensor({1, 3, 16, 32}, {:f, 32}, 4)
        )
      end

      fun = fn a, b, c, d, e, f ->
        Recurrence.gated_delta(a, b, c, d, e, f, normalize_qk: true)
      end

      {y_bin, st_bin} = fun.(q, k, v, g, beta, st)
      cpu_fn = DarkFlameMaster.compile(fun, tmpls([q, k, v, g, beta, st]), device: :cpu)
      {y_cpu, st_cpu} = cpu_fn.(q, k, v, g, beta, st)
      assert max_abs_diff(y_cpu, y_bin) <= 1.0e-5
      assert max_abs_diff(st_cpu, st_bin) <= 1.0e-5

      {gpu_graph, _} =
        Dynamic.build_graph(fun, tmpls([q, k, v, g, beta]) ++ [don_t(st)], device: :gpu)

      assert Graph.has_builtin_custom_kernels?(gpu_graph)
      assert Donation.plan(gpu_graph) == [-1, 5]
      assert {:ok, %Metal4Plan{}} = Metal4Plan.compile(gpu_graph)

      # Empty sequence (T == 0) fallback must return empty output and unchanged state
      q0 = Nx.from_binary(<<>>, {:f, 32}, backend: Nx.BinaryBackend) |> Nx.reshape({1, 0, 1, 32})
      v0 = Nx.from_binary(<<>>, {:f, 32}, backend: Nx.BinaryBackend) |> Nx.reshape({1, 0, 1, 8})
      g0 = Nx.from_binary(<<>>, {:f, 32}, backend: Nx.BinaryBackend) |> Nx.reshape({1, 0, 1})
      st0 = deterministic_tensor({1, 1, 8, 32}, {:f, 32}, 99, 0.2)
      {y0, st0_out} = Recurrence.gated_delta(q0, q0, v0, g0, g0, st0)
      assert y0.shape == {1, 0, 1, 8}
      assert max_abs_diff(st0_out, st0) == 0.0

      # Negative softplus stability (a=-20, dt_bias=0, a_log=20 -> g = exp(-1)) and NaN preservation
      q_sp = host_const(0.0, :f32, {1, 1, 1, 32})
      v_sp = host_const(0.0, :f32, {1, 1, 1, 4})
      a_neg = Nx.tensor([[[-20.0]]], type: :f32, backend: Nx.BinaryBackend)
      b_zero = Nx.tensor([[[0.0]]], type: :f32, backend: Nx.BinaryBackend)
      alog_20 = Nx.tensor([20.0], type: :f32, backend: Nx.BinaryBackend)
      dt_zero = Nx.tensor([0.0], type: :f32, backend: Nx.BinaryBackend)
      st_ones = host_const(1.0, :f32, {1, 1, 4, 32})

      {_y_sp, st_sp} =
        Recurrence.gated_delta_from_ab(q_sp, q_sp, v_sp, a_neg, b_zero, alog_20, dt_zero, st_ones)

      assert_in_delta hd(host_f32_list(st_sp)), :math.exp(-1.0), 1.0e-5
      a_nan = Nx.broadcast(Nx.Constants.nan(:f32, backend: Nx.BinaryBackend), {1, 1, 1})

      {_y_nan, st_nan} =
        Recurrence.gated_delta_from_ab(q_sp, q_sp, v_sp, a_nan, b_zero, alog_20, dt_zero, st_ones)

      assert Nx.any(Nx.is_nan(st_nan)) |> Nx.to_number() == 1
    end
  end

  describe "GPU execution (Metal 4 differential parity, donation, and Mojo parity)" do
    @tag :gpu
    test "causal_depthwise_conv1d matches BinaryBackend across dtypes, T, dilation, silu, mask, and donation" do
      if metal4_enabled?() do
        for type <- [{:bf, 16}, {:f, 16}, {:f, 32}],
            {dil, t_len, act, use_3d_w?} <- [
              {1, 1, nil, false},
              {1, 16, :silu, true},
              {3, 5, :silu, false},
              {6, 5, :silu, true}
            ] do
          s_rows = 3 * dil
          x_h = aperiodic_tensor({2, t_len, 64}, type, 100 + t_len + dil, 1.2)

          w_h =
            aperiodic_tensor(if(use_3d_w?, do: {64, 4, 1}, else: {64, 4}), type, 200 + dil, 0.35)
            |> Nx.add(Nx.tensor(0.65, type: type))

          st_h = aperiodic_tensor({2, s_rows, 64}, type, 300 + dil, 1.0)
          bi_h = aperiodic_tensor({64}, type, 400 + dil, 0.2)

          fun = fn a, w, s, bi ->
            NN.causal_depthwise_conv1d(a, w, s, dilation: dil, activation: act, bias: bi)
          end

          {ref_y, ref_st} = fun.(x_h, w_h, st_h, bi_h)

          c =
            compile_m4(fun, [
              Nx.to_template(x_h),
              Nx.to_template(w_h),
              don_t(st_h),
              Nx.to_template(bi_h)
            ])

          {x_g, w_g, bi_g} = {to_gpu(x_h), to_gpu(w_h), to_gpu(bi_h)}

          # Donated state -> 1 dispatch; refused alias -> 2 dispatches with alias untouched
          i0 = GPU.metal4_bridge_info().dispatch_count
          {y_g, st_out} = c.(x_g, w_g, Nx.donatable(to_gpu(st_h)), bi_g)
          assert GPU.metal4_bridge_info().dispatch_count - i0 == 1
          assert_allclose(y_g, ref_y, type)
          assert_allclose(st_out, ref_st, type)

          st_sh = to_gpu(st_h)
          st_al = Nx.reshape(st_sh, {1, 2 * s_rows * 64})
          i2 = GPU.metal4_bridge_info().dispatch_count
          {y2, st2} = c.(x_g, w_g, Nx.donatable(st_sh), bi_g)
          assert GPU.metal4_bridge_info().dispatch_count - i2 == 2
          assert_allclose(y2, ref_y, type)
          assert_allclose(st2, ref_st, type)
          assert max_abs_diff(st_al, st_h) == 0.0
        end

        # Masked conv1d (S <= 16 ring path and S > 16 direct state path)
        for {dil, t_len} <- [{1, 8}, {3, 5}, {6, 8}] do
          x_h = aperiodic_tensor({2, t_len, 32}, {:bf, 16}, 500 + dil * 10 + t_len, 1.2)

          w_h =
            aperiodic_tensor({32, 4}, {:bf, 16}, 510 + dil, 0.35)
            |> Nx.add(Nx.tensor(0.65, type: :bf16))

          st_h = aperiodic_tensor({2, 3 * dil, 32}, {:bf, 16}, 520 + dil, 1.2)
          bi_h = aperiodic_tensor({32}, {:bf, 16}, 530 + dil, 0.6)

          m_rows = [
            Enum.take([1, 0, 1, 1, 0, 1, 0, 1], t_len),
            Enum.take([0, 1, 1, 0, 1, 1, 1, 0], t_len)
          ]

          m_h = Nx.tensor(m_rows, type: :u8, backend: Nx.BinaryBackend)

          fun = fn a, w, s, bi, m ->
            NN.causal_depthwise_conv1d(a, w, s,
              dilation: dil,
              activation: :silu,
              bias: bi,
              mask: m
            )
          end

          {ref_y, ref_st} = fun.(x_h, w_h, st_h, bi_h, m_h)
          c = compile_m4(fun, tmpls([x_h, w_h]) ++ [don_t(st_h) | tmpls([bi_h, m_h])])

          {y_g, st_g} =
            c.(to_gpu(x_h), to_gpu(w_h), Nx.donatable(to_gpu(st_h)), to_gpu(bi_h), to_gpu(m_h))

          assert_allclose(y_g, ref_y, {:bf, 16})
          assert_allclose(st_g, ref_st, {:bf, 16})
        end

        # Dynamic T multi-step decode equivalence + Mojo fallback parity
        fun_d = fn a, w, s ->
          NN.causal_depthwise_conv1d(a, w, s, dilation: 3, activation: :silu)
        end

        dyn_c = jit_m4(fun_d, dynamic: [{0, 1, :t}])
        x_full = deterministic_tensor({1, 12, 32}, {:f, 32}, 601)
        w_d = deterministic_tensor({32, 4}, {:f, 32}, 602, 0.3)
        st0 = deterministic_tensor({1, 9, 32}, {:f, 32}, 603)
        {y_pf, st_pf} = dyn_c.(to_gpu(x_full), to_gpu(w_d), Nx.donatable(to_gpu(st0)))

        {ys, st_step} =
          Enum.reduce(0..11, {[], to_gpu(st0)}, fn tau, {acc, cur} ->
            {yt, nst} =
              dyn_c.(
                Nx.slice(x_full, [0, tau, 0], [1, 1, 32]) |> to_gpu(),
                to_gpu(w_d),
                Nx.donatable(cur)
              )

            {[Nx.backend_transfer(yt, Nx.BinaryBackend) | acc], nst}
          end)

        assert max_abs_diff(ys |> Enum.reverse() |> Nx.concatenate(axis: 1), y_pf) <= 1.0e-5
        assert max_abs_diff(st_step, st_pf) <= 1.0e-5

        if not shader_validation_enabled?() do
          mojo_fn = compile_m4(fun_d, tmpls([x_full, w_d, st0]), metal4_native: false)
          {y_m, st_m} = mojo_fn.(to_gpu(x_full), to_gpu(w_d), to_gpu(st0))
          assert max_abs_diff(y_m, y_pf) <= 1.0e-5 and max_abs_diff(st_m, st_pf) <= 1.0e-5
        end
      end
    end

    @tag :gpu
    test "causal_depthwise_conv1d 2D (C, T) tiled prefill parity across T, K, dilation, silu, and dtypes" do
      if metal4_enabled?() do
        # Edge-case T sweep (T=1 decode, T<K, T==K, unroll tail, uneven 2D rem, long prefill)
        # across K=2/4/8, dil=1/3, silu+round_conv on/off, and bf16/f16/f32.
        cases = [
          {1, 1, 32, 4, 1, {:bf, 16}, :silu, true, false},
          {1, 2, 32, 4, 1, {:bf, 16}, :silu, true, true},
          {1, 3, 32, 4, 1, {:bf, 16}, :silu, true, false},
          {1, 4, 32, 4, 1, {:bf, 16}, :silu, false, true},
          {1, 17, 64, 4, 1, {:bf, 16}, :silu, true, false},
          {2, 67, 300, 4, 1, {:bf, 16}, :silu, true, true},
          {1, 512, 32, 4, 1, {:bf, 16}, :silu, true, false},
          {1, 2048, 32, 4, 1, {:bf, 16}, :silu, true, false},
          {1, 2048, 32, 4, 1, {:bf, 16}, nil, false, false},
          {1, 512, 32, 4, 3, {:bf, 16}, :silu, true, false},
          {1, 2048, 32, 4, 1, {:f, 16}, :silu, true, false},
          {1, 2048, 32, 4, 1, {:f, 32}, :silu, false, true},
          {1, 512, 32, 2, 1, {:bf, 16}, :silu, true, false},
          {1, 512, 32, 8, 1, {:f, 32}, :silu, false, false},
          {1, 67, 32, 8, 2, {:f, 16}, nil, false, true}
        ]

        for {b, t_len, c_dim, ksz, dil, type, act, rc?, use_bias?} <- cases do
          s_rows = (ksz - 1) * dil
          seed = b * 10_000 + t_len * 13 + ksz * 7 + dil * 3
          x_h = aperiodic_tensor({b, t_len, c_dim}, type, seed + 1, 1.4)
          w_h = aperiodic_tensor({c_dim, ksz}, type, seed + 2, 0.45)
          st_h = aperiodic_tensor({b, s_rows, c_dim}, type, seed + 3, 1.1)
          bi_h = if use_bias?, do: aperiodic_tensor({c_dim}, type, seed + 4, 0.25), else: nil

          fun =
            if use_bias? do
              fn a, w, s, bi ->
                NN.causal_depthwise_conv1d(a, w, s,
                  dilation: dil,
                  activation: act,
                  round_conv: rc?,
                  bias: bi
                )
              end
            else
              fn a, w, s ->
                NN.causal_depthwise_conv1d(a, w, s,
                  dilation: dil,
                  activation: act,
                  round_conv: rc?
                )
              end
            end

          {ref_y, ref_st} =
            if use_bias?, do: fun.(x_h, w_h, st_h, bi_h), else: fun.(x_h, w_h, st_h)

          {y_g, st_g} =
            if use_bias? do
              c =
                compile_m4(fun, [
                  Nx.to_template(x_h),
                  Nx.to_template(w_h),
                  don_t(st_h),
                  Nx.to_template(bi_h)
                ])

              c.(to_gpu(x_h), to_gpu(w_h), Nx.donatable(to_gpu(st_h)), to_gpu(bi_h))
            else
              c = compile_m4(fun, [Nx.to_template(x_h), Nx.to_template(w_h), don_t(st_h)])
              c.(to_gpu(x_h), to_gpu(w_h), Nx.donatable(to_gpu(st_h)))
            end

          assert_allclose(y_g, ref_y, type)
          assert max_abs_diff(st_g, ref_st) == 0.0
        end
      end
    end

    @tag :gpu
    test "rms_norm_ex matches BinaryBackend across grouped 8192/2048, gated 128, pre-add, and inplace" do
      if metal4_enabled?() do
        for type <- [{:bf, 16}, {:f, 16}, {:f, 32}] do
          x1 =
            Nx.concatenate(
              for(
                {s, sc} <- [{701, 0.25}, {702, 1.0}, {703, 3.0}, {704, 6.0}],
                do: deterministic_tensor({2, 2048}, type, s, sc)
              ),
              axis: 1
            )

          w1 = deterministic_tensor({8192}, type, 705, 0.8)

          f_grp = fn a, w ->
            NN.grouped_rms_norm(a, w, 2048, eps: 1.0e-6, cast_before_gamma: true)
          end

          c_grp = compile_m4(f_grp, [don_t(x1), Nx.to_template(w1)])
          x1_g = Nx.donatable(to_gpu(x1))
          addr1 = ptr_of(x1_g)
          out1 = c_grp.(x1_g, to_gpu(w1))
          assert ptr_of(out1) == addr1
          assert_allclose(out1, f_grp.(x1, w1), type)

          for gate_act <- [:sigmoid, :silu, :sigmoid_native] do
            x2 = deterministic_tensor({2, 3, 8, 128}, type, 710)
            w2 = deterministic_tensor({128}, type, 711, 0.9)
            z2 = deterministic_tensor({2, 3, 8, 128}, type, 712, 1.2)

            g_opts = [
              group_size: 128,
              eps: 1.0e-6,
              gate_activation: gate_act,
              round_before_gate: true
            ]

            f_gate = fn a, w, z -> NN.gated_rms_norm(a, w, z, g_opts) end
            ref2 = f_gate.(x2, w2, z2)
            c_gate = compile_m4(f_gate, [don_t(x2) | tmpls([w2, z2])])

            x2_don = Nx.donatable(to_gpu(x2))
            addr2 = ptr_of(x2_don)
            out2 = c_gate.(x2_don, to_gpu(w2), to_gpu(z2))
            assert ptr_of(out2) == addr2
            assert_allclose(out2, ref2, type)

            x2_sh = to_gpu(x2)
            x2_al = Nx.reshape(x2_sh, {1, Nx.size(x2)})
            assert_allclose(c_gate.(Nx.donatable(x2_sh), to_gpu(w2), to_gpu(z2)), ref2, type)
            assert max_abs_diff(x2_al, x2) == 0.0
          end

          {x3, r3, w3} =
            {deterministic_tensor({2, 5120}, type, 720),
             deterministic_tensor({2, 5120}, type, 721),
             deterministic_tensor({5120}, type, 722, 0.25)}

          p_opts = [eps: 1.0e-6, gamma_shift: 1.0, round_shift: true, round_preadd: true]
          f_pre = fn a, w, r -> NN.rms_norm_ex(a, w, Keyword.put(p_opts, :residual, r)) end

          assert_allclose(
            apply(compile_m4(f_pre, tmpls([x3, w3, r3])), gpu_list([x3, w3, r3])),
            f_pre.(x3, w3, r3),
            type
          )

          f_unw = fn a, r -> NN.rms_norm_ex(a, nil, eps: 1.0e-6, residual: r) end

          assert_allclose(
            compile_m4(f_unw, tmpls([x3, r3])).(to_gpu(x3), to_gpu(r3)),
            f_unw.(x3, r3),
            type
          )
        end

        if not shader_validation_enabled?() do
          args = [
            deterministic_tensor({2, 512}, {:f, 32}, 750),
            deterministic_tensor({512}, {:f, 32}, 751, 0.7),
            deterministic_tensor({2, 512}, {:f, 32}, 752)
          ]

          fun_m = fn a, w, z ->
            NN.gated_rms_norm(a, w, z, group_size: 128, gate_activation: :sigmoid)
          end

          m4_out = apply(compile_m4(fun_m, tmpls(args)), gpu_list(args))
          mojo_out = apply(compile_m4(fun_m, tmpls(args), metal4_native: false), gpu_list(args))
          assert max_abs_diff(m4_out, mojo_out) <= 1.0e-5
        end
      end
    end

    @tag :gpu
    test "Recurrence.gated_delta packed path matches reference with donation and dynamic T" do
      if metal4_enabled?() do
        fun = fn q, k, v, g, bt, st -> Recurrence.gated_delta(q, k, v, g, bt, st) end

        for type <- [{:bf, 16}, {:f, 16}, {:f, 32}], t_len <- [1, 16] do
          q_h = aperiodic_tensor({2, t_len, 2, 128}, type, 801 + t_len, 0.25)
          k_h = aperiodic_tensor({2, t_len, 2, 128}, type, 802 + t_len, 0.2)
          v_h = aperiodic_tensor({2, t_len, 4, 128}, type, 803 + t_len, 0.35)
          g_h = aperiodic_tensor({2, t_len, 4}, {:f, 32}, 804 + t_len, 0.4) |> Nx.add(0.5)

          b_h =
            aperiodic_tensor({2, t_len, 4}, type, 805 + t_len, 0.3)
            |> Nx.add(Nx.tensor(0.5, type: type))

          st_h = aperiodic_tensor({2, 4, 128, 128}, {:f, 32}, 806 + t_len, 0.2)
          {ref_y, ref_st} = fun.(q_h, k_h, v_h, g_h, b_h, st_h)

          c = compile_m4(fun, tmpls([q_h, k_h, v_h, g_h, b_h]) ++ [don_t(st_h)])
          [q_g, k_g, v_g, g_g, b_g] = gpu_list([q_h, k_h, v_h, g_h, b_h])

          st_don = Nx.donatable(to_gpu(st_h))
          st_addr = ptr_of(st_don)
          i0 = GPU.metal4_bridge_info().dispatch_count
          {y_g, st_g} = c.(q_g, k_g, v_g, g_g, b_g, st_don)
          assert ptr_of(st_g) == st_addr
          assert GPU.metal4_bridge_info().dispatch_count - i0 == 1
          assert_allclose(y_g, ref_y, type)
          assert max_abs_diff(st_g, ref_st) <= 1.0e-4

          st_sh = to_gpu(st_h)
          st_al = Nx.reshape(st_sh, {1, Nx.size(st_h)})
          i2 = GPU.metal4_bridge_info().dispatch_count
          {y2, st2} = c.(q_g, k_g, v_g, g_g, b_g, Nx.donatable(st_sh))
          assert GPU.metal4_bridge_info().dispatch_count - i2 == 2
          assert_allclose(y2, ref_y, type)
          assert max_abs_diff(st2, ref_st) <= 1.0e-4
          assert max_abs_diff(st_al, st_h) == 0.0
        end

        # Dynamic T: single prefill vs sequential T=1 steps match bitwise
        dyn_gd = jit_m4(fun, dynamic: Enum.map(0..4, &{&1, 1, :t}))

        q_s = deterministic_tensor({1, 8, 2, 128}, {:bf, 16}, 860, 0.2)
        k_s = deterministic_tensor({1, 8, 2, 128}, {:bf, 16}, 861, 0.2)
        v_s = deterministic_tensor({1, 8, 4, 128}, {:bf, 16}, 862, 0.2)
        g_s = deterministic_tensor({1, 8, 4}, {:f, 32}, 863, 0.3) |> Nx.add(0.6)

        b_s =
          deterministic_tensor({1, 8, 4}, {:bf, 16}, 864, 0.2)
          |> Nx.add(Nx.tensor(0.5, type: :bf16))

        st_s = deterministic_tensor({1, 4, 128, 128}, {:f, 32}, 865, 0.1)

        {y_pf, st_pf} =
          apply(dyn_gd, gpu_list([q_s, k_s, v_s, g_s, b_s]) ++ [Nx.donatable(to_gpu(st_s))])

        {ys, st_end} =
          Enum.reduce(0..7, {[], to_gpu(st_s)}, fn tau, {acc, cur} ->
            step_args = [
              Nx.slice(q_s, [0, tau, 0, 0], [1, 1, 2, 128]),
              Nx.slice(k_s, [0, tau, 0, 0], [1, 1, 2, 128]),
              Nx.slice(v_s, [0, tau, 0, 0], [1, 1, 4, 128]),
              Nx.slice(g_s, [0, tau, 0], [1, 1, 4]),
              Nx.slice(b_s, [0, tau, 0], [1, 1, 4])
            ]

            {yt, nst} = apply(dyn_gd, gpu_list(step_args) ++ [Nx.donatable(cur)])
            {[Nx.backend_copy(yt, Nx.BinaryBackend) | acc], nst}
          end)

        assert Nx.to_binary(ys |> Enum.reverse() |> Nx.concatenate(axis: 1)) ==
                 Nx.to_binary(Nx.backend_copy(y_pf, Nx.BinaryBackend))

        assert Nx.to_binary(Nx.backend_copy(st_end, Nx.BinaryBackend)) ==
                 Nx.to_binary(Nx.backend_copy(st_pf, Nx.BinaryBackend))
      end
    end

    @tag :gpu
    test "Recurrence.gated_delta general/masked path and gated_delta_from_ab match reference" do
      if metal4_enabled?() do
        # Fused from_ab + normalize_qk on packed path
        ab_args = [
          aperiodic_tensor({2, 8, 2, 128}, {:bf, 16}, 820, 0.3),
          aperiodic_tensor({2, 8, 2, 128}, {:bf, 16}, 821, 0.3),
          aperiodic_tensor({2, 8, 4, 128}, {:bf, 16}, 822, 0.45),
          aperiodic_tensor({2, 8, 4}, {:bf, 16}, 823, 0.4) |> Nx.add(Nx.tensor(2.0, type: :bf16)),
          aperiodic_tensor({2, 8, 4}, {:bf, 16}, 824, 0.4) |> Nx.add(Nx.tensor(2.0, type: :bf16)),
          aperiodic_tensor({4}, {:bf, 16}, 825, 0.4),
          aperiodic_tensor({4}, {:bf, 16}, 826, 0.4) |> Nx.subtract(Nx.tensor(3.0, type: :bf16))
        ]

        st_ab = aperiodic_tensor({2, 4, 128, 128}, {:f, 32}, 827, 1.0)

        ab_fun = fn q, k, v, a, b, al, dt, st ->
          Recurrence.gated_delta_from_ab(q, k, v, a, b, al, dt, st,
            normalize_qk: true,
            eps: 1.0e-6
          )
        end

        {ab_ry, ab_rst} = apply(ab_fun, ab_args ++ [st_ab])
        ab_c = compile_m4(ab_fun, tmpls(ab_args) ++ [don_t(st_ab)])
        {ab_gy, ab_gst} = apply(ab_c, gpu_list(ab_args) ++ [Nx.donatable(to_gpu(st_ab))])
        assert_allclose(ab_gy, ab_ry, {:bf, 16})
        assert max_abs_diff(ab_gst, ab_rst) <= 2.0e-2

        # General path (Dk=64, Dv=37 odd + mask + f32 beta across f32/bf16/f16)
        m_gen =
          Nx.tensor([[1, 0, 1, 1, 0, 1], [0, 1, 1, 0, 1, 1]],
            type: :u8,
            backend: Nx.BinaryBackend
          )

        for qt <- [{:f, 32}, {:bf, 16}, {:f, 16}] do
          gen_args = [
            deterministic_tensor({2, 6, 2, 64}, qt, 840, 0.4),
            deterministic_tensor({2, 6, 2, 64}, qt, 841, 0.4),
            deterministic_tensor({2, 6, 4, 37}, qt, 842, 1.2),
            deterministic_tensor({2, 6, 4}, {:f, 32}, 843, 0.3) |> Nx.add(0.6),
            deterministic_tensor({2, 6, 4}, {:f, 32}, 844, 0.3) |> Nx.add(0.5)
          ]

          st_g = deterministic_tensor({2, 4, 37, 64}, {:f, 32}, 845, 0.8)

          gen_fun = fn q, k, v, g, bt, st, m ->
            Recurrence.gated_delta(q, k, v, g, bt, st, mask: m, normalize_qk: true)
          end

          {ry, rst} = apply(gen_fun, gen_args ++ [st_g, m_gen])
          c = compile_m4(gen_fun, tmpls(gen_args) ++ [don_t(st_g), Nx.to_template(m_gen)])
          {gy, gst} = apply(c, gpu_list(gen_args) ++ [Nx.donatable(to_gpu(st_g)), to_gpu(m_gen)])
          assert_allclose(gy, ry, qt)
          assert max_abs_diff(gst, rst) <= if(qt == {:f, 32}, do: 1.0e-5, else: 2.0e-3)
        end
      end
    end

    @tag :gpu
    test "short-K subgroup-local W4 g64 GEMV lowers expected kernels and matches reference" do
      if metal4_enabled?() do
        for {n, k, plain_kid, res_kid, inplace_kid} <- [
              {32, 128, 126, 126, 127},
              {32, 512, 130, 130, 131},
              {32, 8192, 202, 101, 102},
              {64, 8192, 101, 101, 102},
              {1, 64, 97, 97, 98}
            ] do
          x_t = Nx.template({1, k}, :bf16)
          res_t = Nx.donatable(Nx.template({1, n}, :bf16))

          qw_t =
            Quantization.new(
              Nx.template({n, div(k, 8)}, :u32),
              Nx.template({n, div(k, 64)}, :bf16),
              Nx.template({n, div(k, 64)}, :bf16),
              bits: 4,
              group_size: 64,
              mode: :affine
            )

          {g, _} =
            Dynamic.build_graph(fn x, qw -> Quantization.matmul(x, qw) end, [x_t, qw_t],
              device: :gpu
            )

          {:ok, p} = Metal4Plan.compile(g)
          {:ok, bin, _} = Metal4Plan.encode(p, {})
          <<_::binary-size(24), kid::unsigned-little-16, ip::unsigned-little-16, _::binary>> = bin
          assert kid == plain_kid and ip == 0xFFFF

          {g2, _} =
            Dynamic.build_graph(
              fn x, qw, r -> Nx.add(Quantization.matmul(x, qw), r) end,
              [x_t, qw_t, res_t],
              device: :gpu
            )

          {:ok, plan2} = Metal4Plan.compile(g2)
          {:ok, bin2, _} = Metal4Plan.encode(plan2, {})
          <<_::binary-size(24), ko::unsigned-little-16, ki::unsigned-little-16, _::binary>> = bin2
          assert ko == res_kid and ki == inplace_kid
        end

        for {n, k} <- [{33, 64}, {37, 256}, {35, 512}],
            type <- [{:bf, 16}, {:f, 16}],
            mode <- [:affine, :symmetric] do
          x_h = aperiodic_tensor({1, k}, type, 901 + k, 0.5)
          res_h = aperiodic_tensor({1, n}, type, 903 + n, 0.3)
          qw_h = make_qw({n, k}, type, 902 + n, 0.5, 64, mode)
          qw_g = transfer_qw(qw_h)
          ref_plain = Quantization.matmul(x_h, qw_h)
          f_plain = jit_m4(fn x, qw -> Quantization.matmul(x, qw) end)

          f_inpl =
            compile_m4(
              fn x, qw, r -> Nx.add(Quantization.matmul(x, qw), r) end,
              tmpls([x_h, qw_h]) ++ [don_t(res_h)]
            )

          assert_allclose(f_plain.(to_gpu(x_h), qw_g), ref_plain, type)
          res_don = Nx.donatable(to_gpu(res_h))
          addr = ptr_of(res_don)
          y_inpl = f_inpl.(to_gpu(x_h), qw_g, res_don)
          assert ptr_of(y_inpl) == addr
          assert_allclose(y_inpl, Nx.add(ref_plain, res_h), type)
        end
      end
    end

    @tag :gpu
    test "Quantization.gather_rows and gather_paired_tables match reference and clamp adversarial OOB indices" do
      if metal4_enabled?() do
        for type <- [{:bf, 16}, {:f, 16}], mode <- [:affine, :symmetric], gs <- [32, 64, 128] do
          qw_h = make_qw({23, 256}, type, 940 + gs, 0.5, gs, mode)
          qw_g = transfer_qw(qw_h)

          for {idx_h, zero_oob?} <- [
                {Nx.tensor([0, 5, 22, -1, 23, 999_999, -2_147_483_648], type: :s32), false},
                {Nx.tensor([0, 11, 22, 23, 4_294_967_295], type: :u32), false},
                {Nx.tensor(
                   [[1, -7, 4_294_967_301], [22, -4_294_967_291, 9_223_372_036_854_775_807]],
                   type: :s64
                 ), true}
              ] do
            f_g = jit_m4(fn qw, ids -> Quantization.gather_rows(qw, ids, zero_oob: zero_oob?) end)
            out_g = f_g.(qw_g, to_gpu(idx_h))

            assert_allclose(
              out_g,
              Quantization.gather_rows(qw_h, idx_h, zero_oob: zero_oob?),
              type
            )

            if zero_oob? and idx_h.type == {:s, 64} do
              out_h = Nx.backend_copy(out_g, Nx.BinaryBackend)

              for {r, c} <- [{0, 1}, {0, 2}, {1, 1}, {1, 2}] do
                assert Enum.all?(
                         Nx.slice(out_h, [r, c, 0], [1, 1, 256]) |> host_f32_list(),
                         &(&1 == 0.0)
                       )
              end
            end
          end
        end

        # 16-table 8-arena paired gather in 1 dispatch + empty-table & dynamic {:bytes} guard
        rows_list = [13, 17, 19, 23, 11, 29, 7, 31, 15, 5, 9, 21, 3, 25, 14, 18]
        r0 = [0, 16, 18, 22, 10, 28, 6, 30, 14, 4, 8, 20, 2, 24, 13, 17]
        r1 = [-1, 17, -99, 999, 0, 29, 7, -2_147_483_648, 2_147_483_647, 5, 9, 21, -5, 25, 14, 18]
        ids_16 = Nx.tensor([r0, r1], type: :s32)

        for type <- [{:bf, 16}, {:f, 16}],
            mode <- [:affine, :symmetric],
            zero_oob? <- [false, true] do
          arenas_h =
            rows_list
            |> Enum.with_index()
            |> Enum.map(fn {r, i} -> make_qw({r, 128}, type, 960 + i, 0.4, 64, mode) end)
            |> Enum.chunk_every(2)
            |> Enum.map(&Quantization.pack_table_arena/1)

          opts = [dim: 128, type: type, group_size: 64, mode: mode, zero_oob: zero_oob?]

          f_p =
            jit_m4(fn tup, ids ->
              Quantization.gather_paired_tables(Tuple.to_list(tup), rows_list, ids, opts)
            end)

          i0 = GPU.metal4_bridge_info().dispatch_count
          out_g = f_p.(List.to_tuple(gpu_list(arenas_h)), to_gpu(ids_16))
          assert GPU.metal4_bridge_info().dispatch_count - i0 == 1

          assert_allclose(
            out_g,
            Quantization.gather_paired_tables(arenas_h, rows_list, ids_16, opts),
            type
          )
        end

        e_u = Nx.from_binary(<<>>, :u32) |> Nx.reshape({0, 16})
        e_b = Nx.from_binary(<<>>, :bf16) |> Nx.reshape({0, 2})
        qw_empty = Quantization.new(e_u, e_b, e_b, bits: 4, group_size: 64, mode: :affine)
        arena_mix = Quantization.pack_table_arena([qw_empty, make_qw({5, 128}, :bf16, 999, 0.4)])
        m_opts = [dim: 128, type: :bf16, group_size: 64, mode: :affine]

        f_mix =
          jit_m4(fn a0, ids -> Quantization.gather_paired_tables([a0], [0, 5], ids, m_opts) end)

        out_mix =
          f_mix.(to_gpu(arena_mix), to_gpu(Nx.tensor([[0, 3], [99, -1]], type: :s32)))
          |> Nx.backend_copy(Nx.BinaryBackend)

        assert Enum.all?(
                 Nx.slice(out_mix, [0, 0, 0], [2, 1, 128]) |> host_f32_list(),
                 &(&1 == 0.0)
               )

        dyn_arena = Quantization.pack_table_arena([make_qw({1, 64}, {:bf, 16}, 899, 0.6)])
        dyn_ids = Nx.tensor([[0], [0]], type: :s64, backend: Nx.BinaryBackend)
        d_opts = [dim: 64, type: :bf16, group_size: 64, mode: :affine]
        dyn_fun = fn a0, ids -> Quantization.gather_paired_tables([a0], [1], ids, d_opts) end
        dyn_c = compile_m4(dyn_fun, [DarkFlameMaster.dyn({:bytes}, :u8), Nx.to_template(dyn_ids)])

        assert_allclose(
          dyn_c.(to_gpu(dyn_arena), to_gpu(dyn_ids)),
          dyn_fun.(dyn_arena, dyn_ids),
          {:bf, 16}
        )

        assert_raise ArgumentError, ~r/domain guard failed/, fn ->
          dyn_c.(to_gpu(Nx.broadcast(Nx.tensor(0, type: :u8), {48})), to_gpu(dyn_ids))
        end
      end
    end

    @tag :gpu
    test "NN.gated_group_mix and NN.broadcast_gated_add match reference across dtypes, donation, and dynamic T" do
      if metal4_enabled?() do
        for type <- [{:bf, 16}, {:f, 16}, {:f, 32}], reduce <- [:mean, :sum] do
          w = aperiodic_tensor({2, 5, 256}, type, 1101, 0.5)
          x = aperiodic_tensor({2, 5, 256}, type, 1102, 0.5)

          fun = fn wv, xv ->
            NN.gated_group_mix(wv, xv, 4, reduce: reduce, round_intermediate: true)
          end

          assert_allclose(compile_m4(fun, tmpls([w, x])).(to_gpu(w), to_gpu(x)), fun.(w, x), type)
        end

        for type <- [{:bf, 16}, {:f, 16}, {:f, 32}], act <- [:none, :sigmoid_scale] do
          base = deterministic_tensor({1, 7, 256}, type, 1110, 0.4)
          src = deterministic_tensor({1, 7, 64}, type, 1111, 0.4)
          scales = deterministic_tensor({1, 7, 260}, type, 1112, 0.5)

          bga_opts = [
            offset: 256,
            activation: act,
            scale_div: 4.0,
            scale_mul: 2.0,
            round_act: true
          ]

          fun = fn bv, sv, scv -> NN.broadcast_gated_add(bv, sv, scv, 4, bga_opts) end
          ref = fun.(base, src, scales)
          c = compile_m4(fun, [don_t(base) | tmpls([src, scales])])
          base_don = Nx.donatable(to_gpu(base))
          addr = ptr_of(base_don)
          got = c.(base_don, to_gpu(src), to_gpu(scales))
          assert ptr_of(got) == addr
          assert_allclose(got, ref, type)
          base_g = to_gpu(base)
          base_al = Nx.reshape(base_g, {7 * 256})
          assert_allclose(c.(Nx.donatable(base_g), to_gpu(src), to_gpu(scales)), ref, type)
          assert_allclose(base_al, Nx.reshape(base, {7 * 256}), type)
        end

        bga_d_opts = [
          offset: 12,
          activation: :sigmoid_scale,
          scale_div: 4.0,
          scale_mul: 2.0,
          round_act: true
        ]

        dyn_gm =
          jit_m4(
            fn wv, xv ->
              NN.gated_group_mix(wv, xv, 4, reduce: :mean, round_intermediate: true)
            end,
            dynamic: [{0, 1, :t}, {1, 1, :t}]
          )

        dyn_bga =
          jit_m4(fn bv, sv, scv -> NN.broadcast_gated_add(bv, sv, scv, 4, bga_d_opts) end,
            dynamic: [{0, 1, :t}, {1, 1, :t}, {2, 1, :t}]
          )

        for t <- [1, 13] do
          w = deterministic_tensor({1, t, 256}, {:bf, 16}, 1120 + t, 0.4)
          x = deterministic_tensor({1, t, 256}, {:bf, 16}, 1130 + t, 0.4)
          src = deterministic_tensor({1, t, 64}, {:bf, 16}, 1140 + t, 0.4)
          sc = deterministic_tensor({1, t, 16}, {:bf, 16}, 1150 + t, 0.5)

          assert_allclose(
            dyn_gm.(to_gpu(w), to_gpu(x)),
            NN.gated_group_mix(w, x, 4, reduce: :mean, round_intermediate: true),
            {:bf, 16}
          )

          assert_allclose(
            dyn_bga.(to_gpu(x), to_gpu(src), to_gpu(sc)),
            NN.broadcast_gated_add(x, src, sc, 4, bga_d_opts),
            {:bf, 16}
          )
        end
      end
    end

    @tag :gpu
    test "fused short-K W4 GEMV + gated group mix fires kernel 176/177 and matches reference" do
      if metal4_enabled?() do
        for {type, expected_kid} <- [{{:bf, 16}, 176}, {{:f, 16}, 177}],
            g <- [4, 2],
            k <- [128, 256],
            pro_silu? <- [true, false] do
          x_raw = aperiodic_tensor({1, 1, k}, type, 1200 + g, if(pro_silu?, do: 4.0, else: 1.0))
          aux = aperiodic_tensor({1, 1, g * 64}, type, 1201 + g, 1.0)
          qw_h = make_qw({g * 64, k}, type, 1202 + g, 0.5)

          fun =
            if pro_silu? do
              fn xv, qwv, auxv ->
                sc = Nx.divide(xv, Nx.tensor(4.0, type: type))

                NN.gated_group_mix(
                  Quantization.matmul(Nx.multiply(sc, Nx.sigmoid(sc)), qwv),
                  auxv,
                  g,
                  reduce: :mean,
                  round_intermediate: true
                )
              end
            else
              fn xv, qwv, auxv ->
                NN.gated_group_mix(Quantization.matmul(xv, qwv), auxv, g,
                  reduce: :sum,
                  round_intermediate: true
                )
              end
            end

          t_list = tmpls([x_raw, qw_h, aux])
          {graph, _} = Dynamic.build_graph(fun, t_list, device: :gpu)
          {:ok, plan} = Metal4Plan.compile(graph)
          {:ok, bin, _} = Metal4Plan.encode(plan, {})
          <<_::binary-size(8), ncmd::unsigned-little-32, _::binary-size(12), cmds::binary>> = bin

          assert ncmd == 1

          assert for(<<kid::unsigned-little-16, _::binary-size(502) <- cmds>>, do: kid) == [
                   expected_kid
                 ]

          c = compile_m4(fun, t_list)

          assert_allclose(
            c.(to_gpu(x_raw), transfer_qw(qw_h), to_gpu(aux)),
            fun.(x_raw, qw_h, aux),
            type
          )
        end
      end
    end

    @tag :gpu
    test "fused prefill W4/W8 g64 NAX + gated group mix fires 344..347 and matches unfused parity" do
      if metal4_enabled?() do
        {:ok, _} = GPU.context()
        staged_ok? = Map.get(GPU.metal4_bridge_info(), :staged_w4_ok, false)

        if staged_ok? do
          for {bits, type, expected_kid} <- [
                {4, {:bf, 16}, 344},
                {4, {:f, 16}, 345},
                {8, {:bf, 16}, 346},
                {8, {:f, 16}, 347}
              ],
              {m, d, k, g, mode, reduce, round_inter?} <- [
                {16, 64, 64, 4, :affine, :mean, true},
                {17, 65, 64, 4, :affine, :mean, true},
                {65, 131, 128, 2, :symmetric, :sum, false},
                {131, 128, 256, 4, :affine, :mean, true}
              ] do
            x_h = aperiodic_tensor({1, m, k}, type, 1240 + m + bits, 0.4)
            aux_h = aperiodic_tensor({1, m, g * d}, type, 1241 + d + bits, 0.5)
            w_h = aperiodic_tensor({g * d, k}, type, 1242 + k + bits, 0.25)
            qw_h = Quantization.quantize(w_h, bits: bits, group_size: 64, mode: mode)

            fun = fn xv, qwv, auxv ->
              NN.gated_group_mix(Quantization.matmul(xv, qwv), auxv, g,
                reduce: reduce,
                round_intermediate: round_inter?
              )
            end

            t_list = tmpls([x_h, qw_h, aux_h])
            {graph, _} = Dynamic.build_graph(fun, t_list, device: :gpu)
            {:ok, plan} = Metal4Plan.compile(graph)
            {:ok, bin, scr} = Metal4Plan.encode(plan, {})

            <<_::binary-size(8), ncmd::unsigned-little-32, _::binary-size(12), cmds::binary>> =
              bin

            assert ncmd == 1
            assert scr == 0

            assert for(<<kid::unsigned-little-16, _::binary-size(502) <- cmds>>, do: kid) == [
                     expected_kid
                   ]

            {:ok, unfused_plan} = Metal4Plan.compile(graph, staged_w4_ok: false)
            {:ok, ubin, _} = Metal4Plan.encode(unfused_plan, {})
            <<_::binary-size(8), uncmd::unsigned-little-32, _::binary-size(12), _::binary>> = ubin
            assert uncmd == 2

            c = compile_m4(fun, t_list)
            got = c.(to_gpu(x_h), transfer_qw(qw_h), to_gpu(aux_h))
            ref = fun.(x_h, qw_h, aux_h)
            assert_allclose(got, ref, type)
          end

          # Dynamic M across decode (M=1), tree-verify (M=12), unaligned (M=17, 65), and prefill (M=128)
          for {bits, type} <- [{4, {:bf, 16}}, {4, {:f, 16}}, {8, {:bf, 16}}] do
            g = 4
            d = 67
            k = 64
            w_h = aperiodic_tensor({g * d, k}, type, 1270 + bits, 0.25)
            qw_h = Quantization.quantize(w_h, bits: bits, group_size: 64, mode: :affine)
            qw_g = transfer_qw(qw_h)

            dyn_fn =
              jit_m4(
                fn xv, qwv, auxv ->
                  NN.gated_group_mix(Quantization.matmul(xv, qwv), auxv, g,
                    reduce: :mean,
                    round_intermediate: true
                  )
                end,
                dynamic: [{0, 1, :m}, {2, 1, :m}]
              )

            for m <- [1, 12, 16, 17, 65, 128] do
              x_h = aperiodic_tensor({1, m, k}, type, 1280 + m, 0.4)
              aux_h = aperiodic_tensor({1, m, g * d}, type, 1290 + m, 0.5)

              ref =
                NN.gated_group_mix(Quantization.matmul(x_h, qw_h), aux_h, g,
                  reduce: :mean,
                  round_intermediate: true
                )

              got = dyn_fn.(to_gpu(x_h), qw_g, to_gpu(aux_h))
              assert_allclose(got, ref, type)
            end
          end

          # Extreme F16 scale triggering F32 overflow fallback path cleanly
          for bits <- [4, 8] do
            m = 17
            d = 64
            k = 64
            g = 4
            x_h = aperiodic_tensor({1, m, k}, {:f, 16}, 1310 + bits, 0.01)
            aux_h = aperiodic_tensor({1, m, g * d}, {:f, 16}, 1311 + bits, 0.5)
            w_h = aperiodic_tensor({g * d, k}, {:f, 16}, 1312 + bits, 50.0)
            qw0 = Quantization.quantize(w_h, bits: bits, group_size: 64, mode: :affine)
            big_s = Nx.broadcast(Nx.tensor(5000.0, type: {:f, 16}), Nx.shape(qw0.scales))
            qw_h = %{qw0 | scales: big_s}

            fun = fn xv, qwv, auxv ->
              NN.gated_group_mix(Quantization.matmul(xv, qwv), auxv, g,
                reduce: :mean,
                round_intermediate: true
              )
            end

            c = compile_m4(fun, tmpls([x_h, qw_h, aux_h]))

            assert_allclose(
              c.(to_gpu(x_h), transfer_qw(qw_h), to_gpu(aux_h)),
              fun.(x_h, qw_h, aux_h),
              {:f, 16}
            )
          end
        end
      end
    end

    @tag :gpu
    test "staged64 arbitrary N and Split-K W4 NAX partial + reduce match reference" do
      if metal4_enabled?() do
        {:ok, _} = GPU.context()
        staged_w4_ok? = Map.get(GPU.metal4_bridge_info(), :staged_w4_ok, false)

        for {type, sm_kid, sp_kid, part_kid, red_kid} <- [
              {{:bf, 16}, 16, 91, 187, 189},
              {{:f, 16}, 22, 93, 188, 191}
            ],
            {m, n, k, expected_kids} <- [
              {19, 258, 128, [sm_kid]},
              {19, 259, 128, [sm_kid]},
              {35, 258, 128, [sp_kid]},
              {35, 259, 128, [sp_kid]},
              {19, 258, 2048, [part_kid, red_kid]},
              {19, 259, 2048, [part_kid, red_kid]},
              {19, 1, 2048, [part_kid, red_kid]}
            ] do
          x_h = aperiodic_tensor({1, m, k}, type, 1300 + n + k, 0.25)
          res_h = aperiodic_tensor({1, m, n}, type, 1302 + n + k, 0.2)
          qw_h = make_qw({n, k}, type, 1301 + n + k, 0.2)
          qw_g = transfer_qw(qw_h)
          mm = fn xv, qwv -> Quantization.matmul(xv, qwv) end
          {graph, _} = Dynamic.build_graph(mm, tmpls([x_h, qw_h]), device: :gpu)
          {:ok, pf} = Metal4Plan.compile(graph, staged_w4_ok: true)
          {:ok, bf, _} = Metal4Plan.encode(pf, {})
          <<_::binary-size(24), cmds::binary>> = bf
          kids = for <<kid::unsigned-little-16, _::binary-size(502) <- cmds>>, do: kid
          assert kids == expected_kids

          if staged_w4_ok? do
            {:ok, ph} = Metal4Plan.compile(graph)
            {:ok, bh, _} = Metal4Plan.encode(ph, {})
            <<_::binary-size(24), cmds_h::binary>> = bh

            assert for(<<kid::unsigned-little-16, _::binary-size(502) <- cmds_h>>, do: kid) ==
                     kids
          end

          ref_plain = Quantization.matmul(x_h, qw_h)
          f_plain = jit_m4(mm)

          f_res =
            compile_m4(
              fn xv, qwv, rv -> Nx.add(Quantization.matmul(xv, qwv), rv) end,
              tmpls([x_h, qw_h]) ++ [don_t(res_h)]
            )

          assert_allclose(f_plain.(to_gpu(x_h), qw_g), ref_plain, type)

          assert_allclose(
            f_res.(to_gpu(x_h), qw_g, Nx.donatable(to_gpu(res_h))),
            Nx.add(ref_plain, res_h),
            type
          )
        end
      end
    end

    @tag :gpu
    test "gated_delta_from_ab decay stays finite and accurate under extreme a_log and softplus magnitudes" do
      cases = [
        {{:f, 16}, 20.0, -19.0, -1.5, :neg_u},
        {{:bf, 16}, 120.0, -119.0, -2.0, :neg_u},
        {{:f, 32}, 120.0, -121.0, 0.5, :neg_u},
        {{:f, 16}, -20.0, 18.5, 1.5, 1.0},
        {{:f, 32}, -81.0, 1.0e35, 0.0, :from_a},
        {{:bf, 16}, -85.0, 1.0e37, 0.0, :from_a}
      ]

      for {dtype, alog_val, a_val, dt_val, spec} <- cases, seq_t <- [1, 4] do
        q = host_const(0.0, dtype, {1, seq_t, 1, 32})
        a = host_const(a_val, dtype, {1, seq_t, 1})
        b = host_const(-10.0, dtype, {1, seq_t, 1})
        alog = Nx.tensor([alog_val], type: :f32, backend: Nx.BinaryBackend)
        dtb = Nx.tensor([dt_val], type: dtype, backend: Nx.BinaryBackend)
        st = host_const(1.0, :f32, {1, 1, 32, 32})

        fun = fn qv, kv, vv, av, bv, al, dt, s ->
          Recurrence.gated_delta_from_ab(qv, kv, vv, av, bv, al, dt, s, normalize_qk: false)
        end

        exp_g =
          case spec do
            :from_a ->
              :math.exp(-:math.exp(alog_val + :math.log(hd(host_f32_list(a)))))

            :neg_u ->
              :math.exp(-:math.exp(alog_val + hd(host_f32_list(a)) + hd(host_f32_list(dtb))))

            val ->
              val
          end

        exp_st = :math.pow(exp_g, seq_t)
        args = [q, q, q, a, b, alog, dtb, st]
        {_, s_ref} = apply(fun, args)
        assert Enum.all?(host_f32_list(s_ref), &(is_float(&1) and abs(&1 - exp_st) < 1.0e-3))

        if metal4_enabled?() do
          {_, s_g} = apply(compile_m4(fun, tmpls(args)), gpu_list(args))
          assert Enum.all?(host_f32_list(s_g), &(is_float(&1) and abs(&1 - exp_st) < 1.0e-3))
        end
      end
    end

    @tag :gpu
    test "Recurrence.gated_delta chunked NAX prefill matches sequential recurrence across dtypes, lengths, and edge cases" do
      if metal4_enabled?() do
        nx_max_diff = fn a, b ->
          ah = Nx.backend_copy(a, Nx.BinaryBackend) |> Nx.as_type(:f32)
          bh = Nx.backend_copy(b, Nx.BinaryBackend) |> Nx.as_type(:f32)
          Nx.subtract(ah, bh) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
        end

        # 1. Bitwise parity for T=2,3,8,16 small-T packed path vs sequential T=1 steps
        for t_small <- [2, 3] do
          fun_d = fn q, k, v, g, bt, st ->
            Recurrence.gated_delta(q, k, v, g, bt, st, normalize_qk: true)
          end

          dyn_small = jit_m4(fun_d, dynamic: Enum.map(0..4, &{&1, 1, :t}))
          q_s = deterministic_tensor({1, t_small, 2, 128}, {:bf, 16}, 1600 + t_small, 0.25)
          k_s = deterministic_tensor({1, t_small, 2, 128}, {:bf, 16}, 1610 + t_small, 0.25)
          v_s = deterministic_tensor({1, t_small, 4, 128}, {:bf, 16}, 1620 + t_small, 0.3)

          g_s =
            deterministic_tensor({1, t_small, 4}, {:f, 32}, 1630 + t_small, 0.3) |> Nx.add(0.6)

          b_s =
            deterministic_tensor({1, t_small, 4}, {:bf, 16}, 1640 + t_small, 0.2)
            |> Nx.add(Nx.tensor(0.5, type: :bf16))

          st_s = deterministic_tensor({1, 4, 128, 128}, {:f, 32}, 1650 + t_small, 0.2)

          {y_pf, st_pf} =
            apply(dyn_small, gpu_list([q_s, k_s, v_s, g_s, b_s]) ++ [Nx.donatable(to_gpu(st_s))])

          {ys, st_end} =
            Enum.reduce(0..(t_small - 1), {[], to_gpu(st_s)}, fn tau, {acc, cur} ->
              step_args = [
                Nx.slice(q_s, [0, tau, 0, 0], [1, 1, 2, 128]),
                Nx.slice(k_s, [0, tau, 0, 0], [1, 1, 2, 128]),
                Nx.slice(v_s, [0, tau, 0, 0], [1, 1, 4, 128]),
                Nx.slice(g_s, [0, tau, 0], [1, 1, 4]),
                Nx.slice(b_s, [0, tau, 0], [1, 1, 4])
              ]

              {yt, nst} = apply(dyn_small, gpu_list(step_args) ++ [Nx.donatable(cur)])
              {[Nx.backend_copy(yt, Nx.BinaryBackend) | acc], nst}
            end)

          assert Nx.to_binary(ys |> Enum.reverse() |> Nx.concatenate(axis: 1)) ==
                   Nx.to_binary(Nx.backend_copy(y_pf, Nx.BinaryBackend))

          assert Nx.to_binary(Nx.backend_copy(st_end, Nx.BinaryBackend)) ==
                   Nx.to_binary(Nx.backend_copy(st_pf, Nx.BinaryBackend))
        end

        # 2. Chunked NAX prefill across bf16/f16/f32, tail lengths (32, 33, 63, 128),
        #    g == 0 mid-chunk state resets, norm_qk true/false, donation, and Dv % 32 != 0 fallback
        for type <- [{:bf, 16}, {:f, 16}, {:f, 32}],
            {t_len, dv, norm_qk?, zero_g?} <- [
              {32, 128, true, false},
              {33, 128, true, true},
              {63, 128, false, true},
              {128, 128, true, true},
              {33, 40, true, false}
            ] do
          q_h = aperiodic_tensor({1, t_len, 1, 128}, type, 1700 + t_len + dv, 0.35)
          k_h = aperiodic_tensor({1, t_len, 1, 128}, type, 1710 + t_len + dv, 0.35)
          v_h = aperiodic_tensor({1, t_len, 2, dv}, type, 1720 + t_len + dv, 0.4)

          g_base =
            aperiodic_tensor({1, t_len, 2}, {:f, 32}, 1730 + t_len + dv, 0.24)
            |> Nx.add(0.74)

          g_h =
            if zero_g? do
              z_row =
                Nx.broadcast(Nx.tensor(0.0, type: :f32, backend: Nx.BinaryBackend), {1, 1, 2})

              g_base
              |> Nx.put_slice([0, 0, 0], z_row)
              |> Nx.put_slice([0, 15, 0], z_row)
              |> Nx.put_slice([0, 17, 0], z_row)
              |> then(fn gt ->
                if t_len > 40, do: Nx.put_slice(gt, [0, 40, 0], z_row), else: gt
              end)
            else
              g_base
            end

          b_h =
            aperiodic_tensor({1, t_len, 2}, type, 1740 + t_len + dv, 0.3)
            |> Nx.add(Nx.tensor(0.5, type: type))

          st_h = aperiodic_tensor({1, 2, dv, 128}, {:f, 32}, 1750 + t_len + dv, 0.25)

          fun = fn q, k, v, g, bt, st ->
            Recurrence.gated_delta(q, k, v, g, bt, st, normalize_qk: norm_qk?)
          end

          {ref_y, ref_st} = fun.(q_h, k_h, v_h, g_h, b_h, st_h)
          c = compile_m4(fun, tmpls([q_h, k_h, v_h, g_h, b_h]) ++ [don_t(st_h)])
          [q_g, k_g, v_g, g_g, b_g] = gpu_list([q_h, k_h, v_h, g_h, b_h])

          st_don = Nx.donatable(to_gpu(st_h))
          st_addr = ptr_of(st_don)
          i0 = GPU.metal4_bridge_info().dispatch_count
          {y_g, st_g} = c.(q_g, k_g, v_g, g_g, b_g, st_don)
          assert ptr_of(st_g) == st_addr
          exp_dispatches = if(type in [{:bf, 16}, {:f, 16}] and rem(dv, 16) == 0, do: 2, else: 1)
          assert GPU.metal4_bridge_info().dispatch_count - i0 == exp_dispatches

          y_tol = if(type == {:f, 32}, do: 1.0e-5, else: 2.0e-2)
          st_tol = if(type == {:f, 32}, do: 1.0e-5, else: 2.0e-3)
          assert nx_max_diff.(y_g, ref_y) <= y_tol
          assert nx_max_diff.(st_g, ref_st) <= st_tol
        end

        # 3. Long-sequence chunked NAX parity (T=512, 1024) with gated_delta_from_ab + normalize_qk
        #    and f32 a_log / bf16 dt_bias vs GPU sequential T=1 ground truth
        for type <- [{:bf, 16}, {:f, 16}, {:f, 32}], t_long <- [512, 1024] do
          q_h = deterministic_tensor({1, t_long, 1, 128}, type, 1800 + t_long, 0.35)
          k_h = deterministic_tensor({1, t_long, 1, 128}, type, 1810 + t_long, 0.35)
          v_h = deterministic_tensor({1, t_long, 2, 128}, type, 1820 + t_long, 0.35)

          a_h =
            deterministic_tensor({1, t_long, 2}, type, 1830 + t_long, 0.4)
            |> Nx.add(Nx.tensor(1.5, type: type))

          b_h =
            deterministic_tensor({1, t_long, 2}, type, 1840 + t_long, 0.5)
            |> Nx.add(Nx.tensor(0.2, type: type))

          alog_h = deterministic_tensor({2}, {:f, 32}, 1850 + t_long, 0.3) |> Nx.subtract(1.5)

          dtb_h =
            deterministic_tensor({2}, type, 1860 + t_long, 0.3)
            |> Nx.subtract(Nx.tensor(2.0, type: type))

          st_h = deterministic_tensor({1, 2, 128, 128}, {:f, 32}, 1870 + t_long, 0.25)

          ab_fun = fn q, k, v, a, b, al, dt, st ->
            Recurrence.gated_delta_from_ab(q, k, v, a, b, al, dt, st,
              normalize_qk: true,
              eps: 1.0e-6
            )
          end

          # Compare chunked T=t_long against sequential 8-token slices (T=8 small-T)
          ab_full =
            compile_m4(ab_fun, tmpls([q_h, k_h, v_h, a_h, b_h, alog_h, dtb_h]) ++ [don_t(st_h)])

          {y_long, st_long} =
            apply(
              ab_full,
              gpu_list([q_h, k_h, v_h, a_h, b_h, alog_h, dtb_h]) ++ [Nx.donatable(to_gpu(st_h))]
            )

          step8_tmpls = [
            Nx.template({1, 8, 1, 128}, type),
            Nx.template({1, 8, 1, 128}, type),
            Nx.template({1, 8, 2, 128}, type),
            Nx.template({1, 8, 2}, type),
            Nx.template({1, 8, 2}, type),
            Nx.template({2}, {:f, 32}),
            Nx.template({2}, type),
            don_t(st_h)
          ]

          ab_step8 = compile_m4(ab_fun, step8_tmpls)
          alog_g = to_gpu(alog_h)
          dtb_g = to_gpu(dtb_h)

          {y_chunks, st_seq} =
            Enum.reduce(0..(div(t_long, 8) - 1), {[], to_gpu(st_h)}, fn blk, {acc, cur} ->
              off = blk * 8

              {yc, nst} =
                ab_step8.(
                  to_gpu(Nx.slice(q_h, [0, off, 0, 0], [1, 8, 1, 128])),
                  to_gpu(Nx.slice(k_h, [0, off, 0, 0], [1, 8, 1, 128])),
                  to_gpu(Nx.slice(v_h, [0, off, 0, 0], [1, 8, 2, 128])),
                  to_gpu(Nx.slice(a_h, [0, off, 0], [1, 8, 2])),
                  to_gpu(Nx.slice(b_h, [0, off, 0], [1, 8, 2])),
                  alog_g,
                  dtb_g,
                  Nx.donatable(cur)
                )

              {[Nx.backend_copy(yc, Nx.BinaryBackend) | acc], nst}
            end)

          y_seq = y_chunks |> Enum.reverse() |> Nx.concatenate(axis: 1)
          y_tol = if(type == {:f, 32}, do: 1.0e-5, else: 2.0e-3)
          st_tol = if(type == {:f, 32}, do: 1.0e-5, else: 1.0e-4)
          assert nx_max_diff.(y_long, y_seq) <= y_tol
          assert nx_max_diff.(st_long, st_seq) <= st_tol
        end

        # 4. Extreme a_log/softplus and NaN preservation on T=33 chunked NAX path
        q33 = host_const(0.0, :bf16, {1, 33, 1, 128})
        v33 = host_const(0.0, :bf16, {1, 33, 1, 128})
        a33 = host_const(-119.0, :bf16, {1, 33, 1})
        b33 = host_const(-10.0, :bf16, {1, 33, 1})
        alog33 = Nx.tensor([120.0], type: :f32, backend: Nx.BinaryBackend)
        dtb33 = Nx.tensor([-2.0], type: :bf16, backend: Nx.BinaryBackend)
        st33 = host_const(1.0, :f32, {1, 1, 128, 128})

        ab_no_norm = fn q, k, v, a, b, al, dt, s ->
          Recurrence.gated_delta_from_ab(q, k, v, a, b, al, dt, s, normalize_qk: false)
        end

        args33 = [q33, q33, v33, a33, b33, alog33, dtb33, st33]
        c33 = compile_m4(ab_no_norm, tmpls(args33))
        {_, st33_g} = apply(c33, gpu_list(args33))
        exp_g33 = :math.exp(-:math.exp(120.0 + hd(host_f32_list(a33)) + hd(host_f32_list(dtb33))))
        exp_st33 = :math.pow(exp_g33, 33)
        st33_h = Nx.backend_copy(st33_g, Nx.BinaryBackend)

        assert Nx.all(Nx.less(Nx.abs(Nx.subtract(st33_h, exp_st33)), 1.0e-3)) |> Nx.to_number() ==
                 1

        a33_nan = Nx.broadcast(Nx.Constants.nan(:bf16, backend: Nx.BinaryBackend), {1, 33, 1})

        {y33_nan, st33_nan} =
          apply(c33, gpu_list([q33, q33, v33, a33_nan, b33, alog33, dtb33, st33]))

        assert Nx.any(Nx.is_nan(Nx.backend_copy(st33_nan, Nx.BinaryBackend))) |> Nx.to_number() ==
                 1

        assert Nx.any(Nx.is_nan(Nx.backend_copy(y33_nan, Nx.BinaryBackend))) |> Nx.to_number() ==
                 1
      end
    end

    @tag :gpu
    test "masked NN.causal_depthwise_conv1d compiles and executes with dynamic T on CPU and auto GPU" do
      w = aperiodic_tensor({8, 4}, {:f, 32}, 1451, 0.5)
      st = aperiodic_tensor({2, 3, 8}, {:f, 32}, 1452, 0.5)
      bias = aperiodic_tensor({8}, {:f, 32}, 1453, 0.25)

      fun = fn xv, wv, sv, bv, mv ->
        NN.causal_depthwise_conv1d(xv, wv, sv, bias: bv, activation: :silu, mask: mv)
      end

      t_list =
        [DarkFlameMaster.dyn({2, :t, 8}, :f32) | tmpls([w, st, bias])] ++
          [DarkFlameMaster.dyn({2, :t}, :u8)]

      masks = %{
        1 => [[1], [0]],
        4 => [[1, 1, 0, 1], [1, 1, 1, 1]],
        7 => [[1, 1, 0, 1, 1, 1, 1], [1, 0, 1, 1, 1, 0, 1]]
      }

      c_cpu = DarkFlameMaster.compile(fun, t_list, device: :cpu)
      c_auto = if metal4_enabled?(), do: compile_m4(fun, t_list, metal4_native: :auto)

      for seq_t <- [1, 4, 7] do
        x = aperiodic_tensor({2, seq_t, 8}, {:f, 32}, 1460 + seq_t, 0.5)
        mask = Nx.tensor(Map.fetch!(masks, seq_t), type: :u8)
        {y_ref, s_ref} = fun.(x, w, st, bias, mask)
        {y_cpu, s_cpu} = c_cpu.(x, w, st, bias, mask)
        assert_allclose(y_cpu, y_ref, {:f, 32})
        assert_allclose(s_cpu, s_ref, {:f, 32})

        if c_auto do
          i0 = GPU.metal4_bridge_info()
          {y_g, s_g} = apply(c_auto, gpu_list([x, w, st, bias, mask]))
          i1 = GPU.metal4_bridge_info()

          assert i1.dispatch_count > i0.dispatch_count and
                   Map.get(i1, :fallback_count, 0) == Map.get(i0, :fallback_count, 0)

          assert_allclose(y_g, y_ref, {:f, 32})
          assert_allclose(s_g, s_ref, {:f, 32})
        end
      end
    end

    @tag :gpu
    test "fuses T=1 gated_delta_step + gated rms_norm_ex across bf16/f16/f32 with donation and parity" do
      for {type, expected_kid, dk, dv, gate_act} <- [
            {{:bf, 16}, 199, 128, 128, :silu},
            {{:f, 16}, 200, 64, 48, :sigmoid},
            {{:f, 32}, 201, 128, 192, :sigmoid_native}
          ] do
        {b, hk, hv} = {2, 2, 4}
        q = aperiodic_tensor({b, 1, hk, dk}, type, 1501 + dv, 0.3)
        k = aperiodic_tensor({b, 1, hk, dk}, type, 1502 + dv, 0.3)
        v = aperiodic_tensor({b, 1, hv, dv}, type, 1503 + dv, 0.3)
        a = aperiodic_tensor({b, 1, hv}, type, 1504 + dv, 0.25)
        b_in = aperiodic_tensor({b, 1, hv}, type, 1505 + dv, 0.25)
        alog = aperiodic_tensor({hv}, {:f, 32}, 1506 + dv, 0.5)
        dtb = aperiodic_tensor({hv}, type, 1507 + dv, 0.1)
        st = aperiodic_tensor({b, hv, dv, dk}, {:f, 32}, 1508 + dv, 0.2)
        gam = aperiodic_tensor({dv}, type, 1509 + dv, 0.8)
        z = aperiodic_tensor({b, 1, hv, dv}, type, 1510 + dv, 0.4)

        fun = fn qv, kv, vv, av, bv, al, dt, sv, gw, zv ->
          {y, st_next} =
            Recurrence.gated_delta_from_ab(qv, kv, vv, av, bv, al, dt, sv,
              normalize_qk: true,
              eps: 1.0e-6
            )

          normed =
            NN.gated_rms_norm(y, gw, zv,
              eps: 1.0e-6,
              cast_before_gamma: true,
              gate_activation: gate_act,
              round_before_gate: true
            )

          {normed, st_next}
        end

        args = [q, k, v, a, b_in, alog, dtb, st, gam, z]
        ts = List.replace_at(tmpls(args), 7, don_t(st))
        {graph, _} = Dynamic.build_graph(fun, ts, device: :gpu)
        assert Donation.plan(graph) == [-1, 7]
        {:ok, plan} = Metal4Plan.compile(graph)
        {:ok, bin, _} = Metal4Plan.encode(plan, {})
        <<_::binary-size(24), cmds::binary>> = bin
        kids = for <<kid::unsigned-little-16, _::binary-size(502) <- cmds>>, do: kid
        assert kids == [69, expected_kid]

        if metal4_enabled?() do
          {ref_y, ref_st} = apply(fun, args)

          unfused_fun = fn qv, kv, vv, av, bv, al, dt, sv, gw, zv ->
            {y, st_next} =
              Recurrence.gated_delta_from_ab(qv, kv, vv, av, bv, al, dt, sv,
                normalize_qk: true,
                eps: 1.0e-6
              )

            normed =
              NN.gated_rms_norm(y, gw, zv,
                eps: 1.0e-6,
                cast_before_gamma: true,
                gate_activation: gate_act,
                round_before_gate: true
              )

            {normed, st_next, y}
          end

          c_unfused = compile_m4(unfused_fun, tmpls(args))
          {uy, ust, _} = apply(c_unfused, gpu_list(args))

          c_don = compile_m4(fun, ts)
          c_nodon = compile_m4(fun, tmpls(args))
          st_g = to_gpu(st)
          st_ptr = ptr_of(st_g)
          gpu_args = List.replace_at(gpu_list(args), 7, Nx.donatable(st_g))
          {y_don, st_don} = apply(c_don, gpu_args)
          assert ptr_of(st_don) == st_ptr
          assert_allclose(y_don, ref_y, type)
          assert_allclose(st_don, ref_st, type)
          assert max_abs_diff(st_don, ust) == 0.0
          assert max_abs_diff(y_don, uy) <= if(dv <= 128, do: 0.0, else: 1.0e-5)

          {y_nd, st_nd} = apply(c_nodon, gpu_list(args))
          assert max_abs_diff(y_nd, y_don) == 0.0
          assert max_abs_diff(st_nd, st_don) == 0.0
        end
      end
    end
  end

  describe "CPU and fallback parity for quantized embedding gather and gated group ops" do
    test "NN.gated_group_mix and NN.broadcast_gated_add work on CPU fallback path" do
      w = deterministic_tensor({1, 3, 128}, {:bf, 16}, 1401, 0.4)
      x = deterministic_tensor({1, 3, 128}, {:bf, 16}, 1402, 0.4)
      src = deterministic_tensor({1, 3, 32}, {:bf, 16}, 1403, 0.4)
      sc = deterministic_tensor({1, 3, 12}, {:bf, 16}, 1404, 0.4)
      gm = fn wv, xv -> NN.gated_group_mix(wv, xv, 4, reduce: :mean, round_intermediate: true) end
      assert_allclose(DarkFlameMaster.jit(gm, device: :cpu).(w, x), gm.(w, x), {:bf, 16})

      opts = [
        offset: 8,
        activation: :sigmoid_scale,
        scale_div: 4.0,
        scale_mul: 2.0,
        round_act: true
      ]

      bga = fn bv, sv, scv -> NN.broadcast_gated_add(bv, sv, scv, 4, opts) end

      assert_allclose(
        DarkFlameMaster.jit(bga, device: :cpu).(x, src, sc),
        bga.(x, src, sc),
        {:bf, 16}
      )
    end

    test "pack_table_arena/1 rejects vectorized tensors and gather ops work on CPU fallback paths" do
      qw0 = make_qw({9, 128}, :bf16, 1001, 0.4)
      qw1 = make_qw({11, 128}, :bf16, 1002, 0.4)
      vec_p = Nx.stack([qw0.packed, qw0.packed]) |> Nx.vectorize(:batch)

      assert_raise ArgumentError, ~r/vectorized axes/, fn ->
        Quantization.pack_table_arena([%{qw0 | packed: vec_p}, qw1])
      end

      arena = Quantization.pack_table_arena([qw0, qw1])
      ids_s = Nx.tensor([0, 8, -2, 99], type: :s32)
      gr = fn qw, ids -> Quantization.gather_rows(qw, ids, zero_oob: false) end

      assert_allclose(
        DarkFlameMaster.jit(gr, device: :cpu).(qw0, ids_s),
        gr.(qw0, ids_s),
        {:bf, 16}
      )

      ids_p = Nx.tensor([[0, 10], [-1, 50]], type: :s32)
      pair_opts = [dim: 128, type: :bf16, group_size: 64, mode: :affine, zero_oob: true]
      gp = fn a0, ids -> Quantization.gather_paired_tables([a0], [9, 11], ids, pair_opts) end

      assert_allclose(
        DarkFlameMaster.jit(gp, device: :cpu).(arena, ids_p),
        gp.(arena, ids_p),
        {:bf, 16}
      )
    end
  end

  describe "read-only tree verification and zero-copy path commit for conv1d and gated delta" do
    defp tree_path_to(parents_list, node) do
      do_tree_path(parents_list, node, [])
    end

    defp do_tree_path(_parents_list, -1, acc), do: acc

    defp do_tree_path(parents_list, node, acc) do
      do_tree_path(parents_list, Enum.at(parents_list, node), [node | acc])
    end

    defp pad_path_with_len(path, max_accept) do
      a = length(path)
      padded = path ++ List.duplicate(0, max_accept - a)
      Nx.tensor([a | padded], type: :s32)
    end

    test "conv1d tree_parents and commit_conv1d_path match sequential paths on CPU fallback" do
      parents_list = [-1, 0, 1, 2, 0, 4, 5, 1, 7, 8, 9, 4, 11, 2, 13, 0]
      parents = Nx.tensor(parents_list, type: :s32)
      x = aperiodic_tensor({1, 16, 12}, {:f, 32}, 1501, 0.3)
      w = aperiodic_tensor({12, 4}, {:f, 32}, 1502, 0.3)
      b_bias = aperiodic_tensor({12}, {:f, 32}, 1503, 0.2)
      st = aperiodic_tensor({1, 9, 12}, {:f, 32}, 1504, 0.3)

      ver_fn = fn xv, wv, sv, bv, pv ->
        NN.causal_depthwise_conv1d(xv, wv, sv,
          dilation: 3,
          bias: bv,
          activation: :silu,
          tree_parents: pv
        )
      end

      y_eager = ver_fn.(x, w, st, b_bias, parents)
      y_cpu = DarkFlameMaster.jit(ver_fn, device: :cpu).(x, w, st, b_bias, parents)
      assert max_abs_diff(y_cpu, y_eager) <= 1.0e-6

      for node <- 0..15 do
        path = tree_path_to(parents_list, node)
        x_seq = Nx.take(x, Nx.tensor(path, type: :s32), axis: 1)

        {y_seq, st_seq} =
          NN.causal_depthwise_conv1d(x_seq, w, st, dilation: 3, bias: b_bias, activation: :silu)

        y_last = Nx.slice(y_seq, [0, length(path) - 1, 0], [1, 1, 12])
        y_node = Nx.slice(y_cpu, [0, node, 0], [1, 1, 12])
        assert max_abs_diff(y_node, y_last) <= 1.0e-6

        pl = pad_path_with_len(path, 16)
        cm_fn = fn xv, sv, pv -> NN.commit_conv1d_path(xv, sv, pv) end
        st_cm = DarkFlameMaster.jit(cm_fn, device: :cpu).(x, st, pl)
        assert max_abs_diff(st_cm, st_seq) == 0.0
      end

      pl0 = pad_path_with_len([], 16)
      assert max_abs_diff(NN.commit_conv1d_path(x, st, pl0), st) == 0.0
    end

    @tag :gpu
    test "Metal 4 conv1d tree_parents read-only verify and strict in-place commit_conv1d_path" do
      if metal4_enabled?() do
        parents_list = [-1, 0, 1, 2, 0, 4, 5, 1, 7, 8, 9, 4, 11, 2, 13, 0]
        parents = Nx.tensor(parents_list, type: :s32)

        for type <- [{:bf, 16}, {:f, 16}, {:f, 32}],
            {k, dil, act, use_bias?} <- [
              {4, 1, :silu, true},
              {4, 3, nil, false},
              {1, 1, nil, true}
            ] do
          s_rows = (k - 1) * dil
          x = aperiodic_tensor({2, 16, 48}, type, 1520 + k * 7 + dil, 0.25)
          w = aperiodic_tensor({48, k}, type, 1530 + k * 7 + dil, 0.25)
          bias = if use_bias?, do: aperiodic_tensor({48}, type, 1540 + k, 0.1), else: nil

          st =
            if s_rows == 0 do
              Nx.from_binary(<<>>, type) |> Nx.reshape({2, 0, 48})
            else
              aperiodic_tensor({2, s_rows, 48}, type, 1550 + dil, 0.25)
            end

          ver_fun =
            if use_bias? do
              fn xv, wv, sv, bv, pv ->
                NN.causal_depthwise_conv1d(xv, wv, sv,
                  dilation: dil,
                  activation: act,
                  bias: bv,
                  tree_parents: pv
                )
              end
            else
              fn xv, wv, sv, pv ->
                NN.causal_depthwise_conv1d(xv, wv, sv,
                  dilation: dil,
                  activation: act,
                  tree_parents: pv
                )
              end
            end

          ver_args = if use_bias?, do: [x, w, st, bias, parents], else: [x, w, st, parents]
          c_ver = compile_m4(ver_fun, tmpls(ver_args))
          st_g = to_gpu(st)
          st_snap = Nx.backend_copy(st_g, Nx.BinaryBackend)

          ver_gpu_args =
            if use_bias?,
              do: [to_gpu(x), to_gpu(w), st_g, to_gpu(bias), to_gpu(parents)],
              else: [to_gpu(x), to_gpu(w), st_g, to_gpu(parents)]

          y_gpu = apply(c_ver, ver_gpu_args)
          y_ref = apply(ver_fun, ver_args)

          # Read-only state must remain bit-for-bit untouched
          assert max_abs_diff(st_g, st_snap) == 0.0
          assert_allclose(y_gpu, y_ref, type)

          # Verify every single tree node against sequential conv1d along its root-to-node path
          for node <- [0, 3, 6, 10, 12, 14, 15] do
            path = tree_path_to(parents_list, node)
            x_seq = Nx.take(x, Nx.tensor(path, type: :s32), axis: 1)

            seq_opts =
              [dilation: dil, activation: act] ++ if(use_bias?, do: [bias: bias], else: [])

            {y_seq, st_seq} = NN.causal_depthwise_conv1d(x_seq, w, st, seq_opts)
            y_last = Nx.slice(y_seq, [0, length(path) - 1, 0], [2, 1, 48])
            y_node = Nx.slice(Nx.backend_copy(y_gpu, Nx.BinaryBackend), [0, node, 0], [2, 1, 48])
            assert_allclose(y_node, y_last, type)

            if s_rows > 0 do
              pl = pad_path_with_len(path, 16)
              cm_fun = fn xv, sv, pv -> NN.commit_conv1d_path(xv, sv, pv) end
              c_cm = compile_m4(cm_fun, [Nx.to_template(x), don_t(st), Nx.to_template(pl)])
              st_cm_in = Nx.donatable(to_gpu(st))
              addr = ptr_of(st_cm_in)
              x_g = to_gpu(x)
              pl_g = to_gpu(pl)
              # Warmup already compiled; measure alloc_seq delta across commit execution
              {:ok, m0} = GPU.memory_info()
              st_cm_out = c_cm.(x_g, st_cm_in, pl_g)
              {:ok, m1} = GPU.memory_info()
              assert ptr_of(st_cm_out) == addr
              assert m1.alloc_seq == m0.alloc_seq
              assert max_abs_diff(st_cm_out, st_seq) == 0.0
            end
          end

          # Zero-accept commit must be a bit-for-bit no-op
          if s_rows > 0 do
            pl0 = pad_path_with_len([], 16)
            cm_fun = fn xv, sv, pv -> NN.commit_conv1d_path(xv, sv, pv) end
            c_cm = compile_m4(cm_fun, [Nx.to_template(x), don_t(st), Nx.to_template(pl0)])
            st_cm_in = Nx.donatable(to_gpu(st))
            addr = ptr_of(st_cm_in)
            st_cm_out = c_cm.(to_gpu(x), st_cm_in, to_gpu(pl0))
            assert ptr_of(st_cm_out) == addr
            assert max_abs_diff(st_cm_out, st) == 0.0
          end
        end
      end
    end

    test "gated_delta verify_tree and commit_path match sequential recurrence on CPU fallback" do
      parents_list = [-1, 0, 1, 2, 0, 4, 5, 1, 7, 8]
      parents = Nx.tensor(parents_list, type: :s32)
      m = length(parents_list)

      q = aperiodic_tensor({1, m, 2, 32}, {:f, 32}, 1601, 0.2)
      k = aperiodic_tensor({1, m, 2, 32}, {:f, 32}, 1602, 0.2)
      v = aperiodic_tensor({1, m, 4, 16}, {:f, 32}, 1603, 0.2)

      g =
        Nx.tensor([for(i <- 0..(m - 1), do: [0.9, 0.0, 0.75, 0.5 - rem(i, 3) * 0.1])], type: :f32)

      beta = aperiodic_tensor({1, m, 4}, {:f, 32}, 1604, 0.3) |> Nx.abs()
      st = aperiodic_tensor({1, 4, 16, 32}, {:f, 32}, 1605, 0.2)

      ver_fn = fn qv, kv, vv, gv, bv, sv, pv ->
        Recurrence.gated_delta_verify_tree(qv, kv, vv, gv, bv, sv, pv, normalize_qk: true)
      end

      {y_cpu, dt_cpu, kt_cpu, gt_cpu} =
        DarkFlameMaster.jit(ver_fn, device: :cpu).(q, k, v, g, beta, st, parents)

      for node <- 0..(m - 1) do
        path = tree_path_to(parents_list, node)
        idx = Nx.tensor(path, type: :s32)

        {y_seq, st_seq} =
          Recurrence.gated_delta(
            Nx.take(q, idx, axis: 1),
            Nx.take(k, idx, axis: 1),
            Nx.take(v, idx, axis: 1),
            Nx.take(g, idx, axis: 1),
            Nx.take(beta, idx, axis: 1),
            st,
            normalize_qk: true
          )

        y_last = Nx.slice(y_seq, [0, length(path) - 1, 0, 0], [1, 1, 4, 16])
        y_node = Nx.slice(y_cpu, [0, node, 0, 0], [1, 1, 4, 16])
        assert max_abs_diff(y_node, y_last) <= 1.0e-6

        pl = pad_path_with_len(path, 16)
        cm_fn = fn kt, dt, gt, p, s -> Recurrence.gated_delta_commit_path(kt, dt, gt, p, s) end
        st_cm = DarkFlameMaster.jit(cm_fn, device: :cpu).(kt_cpu, dt_cpu, gt_cpu, pl, st)
        assert max_abs_diff(st_cm, st_seq) <= 1.0e-6
      end
    end

    @tag :gpu
    test "Metal 4 gated_delta verify_tree (read-only) and commit_path (strict in-place) match sequential parity" do
      if metal4_enabled?() do
        parents16 = [-1, 0, 1, 2, 0, 4, 5, 1, 7, 8, 9, 4, 11, 2, 13, 0]

        configs = [
          {{:bf, 16}, 1, 16, 2, 4, 128, 19, true, :from_ab, parents16},
          {{:f, 16}, 1, 16, 2, 4, 128, 32, true, :from_ab, parents16},
          {{:f, 32}, 1, 16, 2, 4, 128, 19, true, :from_ab, parents16},
          {{:bf, 16}, 1, 16, 2, 4, 64, 12, false, :direct, parents16},
          {{:f, 32}, 1, 16, 1, 2, 256, 8, true, :direct, parents16}
        ]

        for {type, b, m, hk, hv, dk, dv, norm_qk?, mode, p_list} <- configs do
          parents = Nx.tensor(p_list, type: :s32)
          q = aperiodic_tensor({b, m, hk, dk}, type, 1610 + dk, 0.15)
          k = aperiodic_tensor({b, m, hk, dk}, type, 1620 + dk, 0.15)
          v = aperiodic_tensor({b, m, hv, dv}, type, 1630 + dv, 0.15)
          st = aperiodic_tensor({b, hv, dv, dk}, {:f, 32}, 1640 + dk, 0.1)

          {ver_fun, ver_args, seq_step_fn, seq_step_gpu_fn} =
            case mode do
              :direct ->
                # Include explicit g == 0.0 on head 1 to prove zero-division safety
                g_vals =
                  for _bi <- 0..(b - 1) do
                    for mi <- 0..(m - 1) do
                      for hi <- 0..(hv - 1) do
                        if hi == 1 and rem(mi, 2) == 1,
                          do: 0.0,
                          else: 0.85 - rem(mi + hi, 4) * 0.12
                      end
                    end
                  end

                g = Nx.tensor(g_vals, type: :f32)
                beta = aperiodic_tensor({b, m, hv}, type, 1650 + dk, 0.25) |> Nx.abs()

                vf = fn qv, kv, vv, gv, bv, sv, pv ->
                  Recurrence.gated_delta_verify_tree(qv, kv, vv, gv, bv, sv, pv,
                    normalize_qk: norm_qk?
                  )
                end

                sf = fn path_idx, st_in ->
                  Recurrence.gated_delta(
                    Nx.take(q, path_idx, axis: 1),
                    Nx.take(k, path_idx, axis: 1),
                    Nx.take(v, path_idx, axis: 1),
                    Nx.take(g, path_idx, axis: 1),
                    Nx.take(beta, path_idx, axis: 1),
                    st_in,
                    normalize_qk: norm_qk?
                  )
                end

                sf_gpu = fn path_idx, st_in ->
                  qs = Nx.take(q, path_idx, axis: 1)
                  ks = Nx.take(k, path_idx, axis: 1)
                  vs = Nx.take(v, path_idx, axis: 1)
                  gs = Nx.take(g, path_idx, axis: 1)
                  bs = Nx.take(beta, path_idx, axis: 1)

                  f = fn qv, kv, vv, gv, bv, sv ->
                    Recurrence.gated_delta(qv, kv, vv, gv, bv, sv, normalize_qk: norm_qk?)
                  end

                  compile_m4(f, tmpls([qs, ks, vs, gs, bs, st_in])).(
                    to_gpu(qs),
                    to_gpu(ks),
                    to_gpu(vs),
                    to_gpu(gs),
                    to_gpu(bs),
                    to_gpu(st_in)
                  )
                end

                {vf, [q, k, v, g, beta, st, parents], sf, sf_gpu}

              :from_ab ->
                a = aperiodic_tensor({b, m, hv}, type, 1660 + dk, 0.3)
                b_in = aperiodic_tensor({b, m, hv}, type, 1670 + dk, 0.3)
                a_log = aperiodic_tensor({hv}, {:f, 32}, 1680 + hv, 0.2)
                dt_bias = aperiodic_tensor({hv}, type, 1690 + hv, 0.2)

                vf = fn qv, kv, vv, av, bv, al, dt, sv, pv ->
                  Recurrence.gated_delta_from_ab_verify_tree(
                    qv,
                    kv,
                    vv,
                    av,
                    bv,
                    al,
                    dt,
                    sv,
                    pv,
                    normalize_qk: norm_qk?
                  )
                end

                sf = fn path_idx, st_in ->
                  Recurrence.gated_delta_from_ab(
                    Nx.take(q, path_idx, axis: 1),
                    Nx.take(k, path_idx, axis: 1),
                    Nx.take(v, path_idx, axis: 1),
                    Nx.take(a, path_idx, axis: 1),
                    Nx.take(b_in, path_idx, axis: 1),
                    a_log,
                    dt_bias,
                    st_in,
                    normalize_qk: norm_qk?
                  )
                end

                sf_gpu = fn path_idx, st_in ->
                  qs = Nx.take(q, path_idx, axis: 1)
                  ks = Nx.take(k, path_idx, axis: 1)
                  vs = Nx.take(v, path_idx, axis: 1)
                  as = Nx.take(a, path_idx, axis: 1)
                  bs = Nx.take(b_in, path_idx, axis: 1)

                  f = fn qv, kv, vv, av, bv, al, dt, sv ->
                    Recurrence.gated_delta_from_ab(qv, kv, vv, av, bv, al, dt, sv,
                      normalize_qk: norm_qk?
                    )
                  end

                  compile_m4(f, tmpls([qs, ks, vs, as, bs, a_log, dt_bias, st_in])).(
                    to_gpu(qs),
                    to_gpu(ks),
                    to_gpu(vs),
                    to_gpu(as),
                    to_gpu(bs),
                    to_gpu(a_log),
                    to_gpu(dt_bias),
                    to_gpu(st_in)
                  )
                end

                {vf, [q, k, v, a, b_in, a_log, dt_bias, st, parents], sf, sf_gpu}
            end

          c_ver = compile_m4(ver_fun, tmpls(ver_args))
          st_idx_in_args = length(ver_args) - 2
          gpu_args = gpu_list(ver_args)
          st_g = Enum.at(gpu_args, st_idx_in_args)
          st_snap = Nx.backend_copy(st_g, Nx.BinaryBackend)

          {y_gpu, dt_gpu, kt_gpu, gt_gpu} = apply(c_ver, gpu_args)
          # Read-only state MUST be bit-for-bit untouched
          assert max_abs_diff(st_g, st_snap) == 0.0

          y_host = Nx.backend_copy(y_gpu, Nx.BinaryBackend)
          y_tol = if(type == {:f, 32}, do: 1.0e-6, else: 1.0e-4)

          cm_fun = fn kt, dt, gt, pl, s ->
            Recurrence.gated_delta_commit_path(kt, dt, gt, pl, s)
          end

          pl_tmpl = Nx.template({1 + 16}, :s32)

          c_cm =
            compile_m4(cm_fun, [
              Nx.to_template(kt_gpu),
              Nx.to_template(dt_gpu),
              Nx.to_template(gt_gpu),
              pl_tmpl,
              don_t(st)
            ])

          for node <- 0..(m - 1) do
            path = tree_path_to(p_list, node)
            path_idx = Nx.tensor(path, type: :s32)
            {y_seq_cpu, st_seq_cpu} = seq_step_fn.(path_idx, st)
            y_last_cpu = Nx.slice(y_seq_cpu, [0, length(path) - 1, 0, 0], [b, 1, hv, dv])
            y_node = Nx.slice(y_host, [0, node, 0, 0], [b, 1, hv, dv])
            assert_allclose(y_node, y_last_cpu, type)

            if node in [0, 3, 6, 10, 12, 15] do
              {y_seq_gpu, st_seq_gpu} = seq_step_gpu_fn.(path_idx, st)

              y_last_gpu =
                Nx.slice(
                  Nx.backend_copy(y_seq_gpu, Nx.BinaryBackend),
                  [0, length(path) - 1, 0, 0],
                  [b, 1, hv, dv]
                )

              assert max_abs_diff(y_node, y_last_gpu) <= y_tol

              pl = pad_path_with_len(path, 16)
              pl_g = to_gpu(pl)
              st_in_g = Nx.donatable(to_gpu(st))
              addr = ptr_of(st_in_g)
              {:ok, m0} = GPU.memory_info()
              st_cm = c_cm.(kt_gpu, dt_gpu, gt_gpu, pl_g, st_in_g)
              {:ok, m1} = GPU.memory_info()
              assert ptr_of(st_cm) == addr
              assert m1.alloc_seq == m0.alloc_seq
              assert max_abs_diff(st_cm, st_seq_gpu) <= 1.0e-5
              assert_allclose(st_cm, st_seq_cpu, type)
            end
          end

          # Zero-accept commit is an exact no-op
          pl0_g = to_gpu(pad_path_with_len([], 16))
          st0_in = Nx.donatable(to_gpu(st))
          addr0 = ptr_of(st0_in)
          st0_out = c_cm.(kt_gpu, dt_gpu, gt_gpu, pl0_g, st0_in)
          assert ptr_of(st0_out) == addr0
          assert max_abs_diff(st0_out, st) == 0.0
        end

        # M = 32 edge case (exercises bf16 SM_K_CAP=32 fast path AND f32 M > 16 general path)
        parents32 = [
          -1 | Enum.map(1..31, fn i -> if rem(i, 5) == 0, do: div(i, 5) - 1, else: i - 1 end)
        ]

        p32 = Nx.tensor(parents32, type: :s32)

        for type <- [{:bf, 16}, {:f, 32}] do
          q = aperiodic_tensor({1, 32, 2, 128}, type, 1701, 0.1)
          k = aperiodic_tensor({1, 32, 2, 128}, type, 1702, 0.1)
          v = aperiodic_tensor({1, 32, 4, 16}, type, 1703, 0.1)
          g = Nx.broadcast(Nx.tensor(0.85, type: :f32), {1, 32, 4})
          beta = Nx.broadcast(Nx.tensor(0.25, type: type), {1, 32, 4})
          st = aperiodic_tensor({1, 4, 16, 128}, {:f, 32}, 1704, 0.1)

          vf = fn qv, kv, vv, gv, bv, sv, pv ->
            Recurrence.gated_delta_verify_tree(qv, kv, vv, gv, bv, sv, pv, normalize_qk: true)
          end

          {y_g, dt_g, kt_g, gt_g} =
            compile_m4(vf, tmpls([q, k, v, g, beta, st, p32])).(
              to_gpu(q),
              to_gpu(k),
              to_gpu(v),
              to_gpu(g),
              to_gpu(beta),
              to_gpu(st),
              to_gpu(p32)
            )

          path = tree_path_to(parents32, 31)
          idx = Nx.tensor(path, type: :s32)

          {y_seq_gpu, st_seq_gpu} =
            compile_m4(
              fn qv, kv, vv, gv, bv, sv ->
                Recurrence.gated_delta(qv, kv, vv, gv, bv, sv, normalize_qk: true)
              end,
              tmpls([
                Nx.take(q, idx, axis: 1),
                Nx.take(k, idx, axis: 1),
                Nx.take(v, idx, axis: 1),
                Nx.take(g, idx, axis: 1),
                Nx.take(beta, idx, axis: 1),
                st
              ])
            ).(
              to_gpu(Nx.take(q, idx, axis: 1)),
              to_gpu(Nx.take(k, idx, axis: 1)),
              to_gpu(Nx.take(v, idx, axis: 1)),
              to_gpu(Nx.take(g, idx, axis: 1)),
              to_gpu(Nx.take(beta, idx, axis: 1)),
              to_gpu(st)
            )

          y_last =
            Nx.slice(
              Nx.backend_copy(y_seq_gpu, Nx.BinaryBackend),
              [0, length(path) - 1, 0, 0],
              [1, 1, 4, 16]
            )

          y_node = Nx.slice(Nx.backend_copy(y_g, Nx.BinaryBackend), [0, 31, 0, 0], [1, 1, 4, 16])
          assert max_abs_diff(y_node, y_last) <= if(type == {:f, 32}, do: 1.0e-6, else: 1.0e-4)

          pl = pad_path_with_len(path, 32)
          cm = fn kt, dt, gt, p, s -> Recurrence.gated_delta_commit_path(kt, dt, gt, p, s) end

          st_cm =
            compile_m4(cm, [
              Nx.to_template(kt_g),
              Nx.to_template(dt_g),
              Nx.to_template(gt_g),
              Nx.to_template(pl),
              don_t(st)
            ]).(kt_g, dt_g, gt_g, to_gpu(pl), Nx.donatable(to_gpu(st)))

          assert max_abs_diff(st_cm, st_seq_gpu) <= 1.0e-5
        end
      end
    end

    @tag :gpu
    test "last-dim slice folding eliminates slice_nd across GDN prefill, batched T=1 decode, and tree verify" do
      if metal4_enabled?() do
        alias DarkFlameMaster.Metal4Plan.Inspect

        hk = 2
        hv = 4
        dk = 128
        dv = 32
        key_dim = hk * dk
        val_dim = hv * dv
        conv_dim = 2 * key_dim + val_dim
        proj_dim = conv_dim + val_dim + 2 * hv

        gdn_block = fn proj, cw, al, dtb, nw, cs, rs, b, t ->
          mixed_qkv = Nx.slice_along_axis(proj, 0, conv_dim, axis: -1)
          z = Nx.slice_along_axis(proj, conv_dim, val_dim, axis: -1) |> Nx.reshape({b, t, hv, dv})
          a_in = Nx.slice_along_axis(proj, conv_dim + val_dim, hv, axis: -1)
          b_in = Nx.slice_along_axis(proj, conv_dim + val_dim + hv, hv, axis: -1)

          {co, cs2} =
            NN.causal_depthwise_conv1d(mixed_qkv, cw, cs,
              dilation: 1,
              activation: :silu,
              round_conv: true
            )

          q = Nx.slice_along_axis(co, 0, key_dim, axis: -1) |> Nx.reshape({b, t, hk, dk})
          k = Nx.slice_along_axis(co, key_dim, key_dim, axis: -1) |> Nx.reshape({b, t, hk, dk})

          v =
            Nx.slice_along_axis(co, 2 * key_dim, val_dim, axis: -1) |> Nx.reshape({b, t, hv, dv})

          {go, rs2} =
            Recurrence.gated_delta_from_ab(q, k, v, a_in, b_in, al, dtb, rs,
              normalize_qk: true,
              eps: 1.0e-6
            )

          normed =
            NN.gated_rms_norm(go, nw, z,
              eps: 1.0e-6,
              cast_before_gamma: true,
              gate_activation: :silu,
              round_before_gate: true
            )

          {normed, cs2, rs2}
        end

        for type <- [{:bf, 16}, {:f, 16}, {:f, 32}],
            {b, t} <- [{1, 18}, {2, 1}, {2, 6}] do
          proj = aperiodic_tensor({b, t, proj_dim}, type, 3101 + b * 31 + t, 0.25)
          cw = aperiodic_tensor({conv_dim, 4, 1}, type, 3102, 0.25)
          al = aperiodic_tensor({hv}, {:f, 32}, 3103, 0.5) |> Nx.subtract(1.0)
          dtb = aperiodic_tensor({hv}, type, 3104, 0.1)
          nw = aperiodic_tensor({dv}, type, 3105, 0.2) |> Nx.add(Nx.tensor(1.0, type: type))
          cs = aperiodic_tensor({b, 3, conv_dim}, type, 3106, 0.2)
          rs = aperiodic_tensor({b, hv, dv, dk}, {:f, 32}, 3107, 0.1)

          fun = fn p, w, a, d, n, c, r -> gdn_block.(p, w, a, d, n, c, r, b, t) end
          ts = [tmpls([proj, cw, al, dtb, nw]), [don_t(cs), don_t(rs)]] |> List.flatten()
          {g, _} = Dynamic.build_graph(fun, ts, device: :gpu)
          {:ok, plan} = Metal4Plan.compile(g)
          {:ok, bin, _scr} = Metal4Plan.encode(plan, {})
          {:ok, info} = Inspect.inspect_plan(bin)
          kids = Enum.map(info.commands, & &1.kernel_id)
          refute 70 in kids

          if t == 1 do
            assert Enum.any?(kids, &(&1 in [199, 200, 201]))
          end

          {ref_y, ref_cs, ref_rs} = fun.(proj, cw, al, dtb, nw, cs, rs)
          cfn = compile_m4(fun, ts)
          fb0 = GPU.metal4_bridge_info().fallback_count

          {got_y, got_cs, got_rs} =
            cfn.(
              to_gpu(proj),
              to_gpu(cw),
              to_gpu(al),
              to_gpu(dtb),
              to_gpu(nw),
              Nx.donatable(to_gpu(cs)),
              Nx.donatable(to_gpu(rs))
            )

          assert GPU.metal4_bridge_info().fallback_count == fb0
          assert_allclose(got_y, ref_y, type)
          assert_allclose(got_cs, ref_cs, type)

          if type == {:f, 32} and t >= 16 do
            assert max_abs_diff(got_rs, ref_rs) <= 1.0e-4
          else
            assert_allclose(got_rs, ref_rs, type)
          end
        end

        # Verify tree-verify path also folds all 7 last-dim slices cleanly
        b = 1
        m = 8
        proj = aperiodic_tensor({b, m, proj_dim}, {:bf, 16}, 3201, 0.25)
        cw = aperiodic_tensor({conv_dim, 4, 1}, {:bf, 16}, 3202, 0.25)
        al = aperiodic_tensor({hv}, {:f, 32}, 3203, 0.5) |> Nx.subtract(1.0)
        dtb = aperiodic_tensor({hv}, {:bf, 16}, 3204, 0.1)
        nw = aperiodic_tensor({dv}, {:bf, 16}, 3205, 0.2) |> Nx.add(Nx.tensor(1.0, type: :bf16))
        cs = aperiodic_tensor({b, 3, conv_dim}, {:bf, 16}, 3206, 0.2)
        rs = aperiodic_tensor({b, hv, dv, dk}, {:f, 32}, 3207, 0.1)
        parents = Nx.tensor([-1, 0, 1, 0, 3, 1, 5, 4], type: :s32)

        vfun = fn p, w, a, d, n, c, r, par ->
          mixed_qkv = Nx.slice_along_axis(p, 0, conv_dim, axis: -1)
          z = Nx.slice_along_axis(p, conv_dim, val_dim, axis: -1) |> Nx.reshape({b, m, hv, dv})
          a_in = Nx.slice_along_axis(p, conv_dim + val_dim, hv, axis: -1)
          b_in = Nx.slice_along_axis(p, conv_dim + val_dim + hv, hv, axis: -1)

          co =
            NN.causal_depthwise_conv1d(mixed_qkv, w, c,
              dilation: 1,
              activation: :silu,
              round_conv: true,
              tree_parents: par
            )

          q = Nx.slice_along_axis(co, 0, key_dim, axis: -1) |> Nx.reshape({b, m, hk, dk})
          k = Nx.slice_along_axis(co, key_dim, key_dim, axis: -1) |> Nx.reshape({b, m, hk, dk})

          v =
            Nx.slice_along_axis(co, 2 * key_dim, val_dim, axis: -1) |> Nx.reshape({b, m, hv, dv})

          {go, dt, kt, gt} =
            Recurrence.gated_delta_from_ab_verify_tree(q, k, v, a_in, b_in, a, d, r, par,
              normalize_qk: true,
              eps: 1.0e-6
            )

          normed =
            NN.gated_rms_norm(go, n, z,
              eps: 1.0e-6,
              cast_before_gamma: true,
              gate_activation: :silu,
              round_before_gate: true
            )

          {normed, dt, kt, gt}
        end

        vts = tmpls([proj, cw, al, dtb, nw, cs, rs, parents])
        {vg, _} = Dynamic.build_graph(vfun, vts, device: :gpu)
        {:ok, vplan} = Metal4Plan.compile(vg)
        {:ok, vbin, _} = Metal4Plan.encode(vplan, {})
        {:ok, vinfo} = Inspect.inspect_plan(vbin)
        refute 70 in Enum.map(vinfo.commands, & &1.kernel_id)

        {ref_vn, ref_dt, ref_kt, ref_gt} = vfun.(proj, cw, al, dtb, nw, cs, rs, parents)

        {got_vn, got_dt, got_kt, got_gt} =
          compile_m4(vfun, vts).(
            to_gpu(proj),
            to_gpu(cw),
            to_gpu(al),
            to_gpu(dtb),
            to_gpu(nw),
            to_gpu(cs),
            to_gpu(rs),
            to_gpu(parents)
          )

        assert_allclose(got_vn, ref_vn, {:bf, 16})
        assert_allclose(got_dt, ref_dt, {:bf, 16})
        assert_allclose(got_kt, ref_kt, {:bf, 16})
        assert_allclose(got_gt, ref_gt, {:bf, 16})

        # Preserves slice_nd when the sliced tensor is also returned as a graph output
        keep_fun = fn p, w, n, c ->
          mixed_qkv = Nx.slice_along_axis(p, 0, conv_dim, axis: -1)
          z = Nx.slice_along_axis(p, conv_dim, val_dim, axis: -1) |> Nx.reshape({1, 4, hv, dv})
          {co, cs2} = NN.causal_depthwise_conv1d(mixed_qkv, w, c, dilation: 1, activation: :silu)

          v =
            Nx.slice_along_axis(co, 2 * key_dim, val_dim, axis: -1) |> Nx.reshape({1, 4, hv, dv})

          normed = NN.gated_rms_norm(v, n, z, eps: 1.0e-6, gate_activation: :silu)
          {normed, mixed_qkv, cs2}
        end

        p4 = aperiodic_tensor({1, 4, proj_dim}, {:bf, 16}, 3301, 0.25)
        kts = [Nx.to_template(p4), Nx.to_template(cw), Nx.to_template(nw), don_t(cs)]
        {kg, _} = Dynamic.build_graph(keep_fun, kts, device: :gpu)
        {:ok, kplan} = Metal4Plan.compile(kg)
        {:ok, kbin, _} = Metal4Plan.encode(kplan, {})
        {:ok, kinfo} = Inspect.inspect_plan(kbin)
        assert 70 in Enum.map(kinfo.commands, & &1.kernel_id)
        {ref_kn, ref_mq, ref_kcs} = keep_fun.(p4, cw, nw, cs)

        {got_kn, got_mq, got_kcs} =
          compile_m4(keep_fun, kts).(to_gpu(p4), to_gpu(cw), to_gpu(nw), Nx.donatable(to_gpu(cs)))

        assert_allclose(got_kn, ref_kn, {:bf, 16})
        assert max_abs_diff(got_mq, ref_mq) == 0.0
        assert_allclose(got_kcs, ref_kcs, {:bf, 16})
      end
    end

    @tag :gpu
    test "two-pass factorized GDN prefill matches single-pass bitwise and CPU reference across shapes and ratios" do
      if metal4_enabled?() do
        alias DarkFlameMaster.Metal4Plan.Inspect

        prev_env = System.get_env("DFM_M4_GDN_2PASS")

        try do
          for {type, b, t, hk, hv, dv, from_ab?} <- [
                {{:bf, 16}, 1, 33, 2, 4, 32, true},
                {{:bf, 16}, 2, 64, 2, 6, 48, true},
                {{:bf, 16}, 1, 128, 4, 4, 64, false},
                {{:f, 16}, 1, 49, 2, 4, 32, true},
                {{:f, 16}, 2, 32, 2, 8, 16, false}
              ] do
            q = aperiodic_tensor({b, t, hk, 128}, type, 4101 + t + hv, 0.25)
            k = aperiodic_tensor({b, t, hk, 128}, type, 4102 + t + hv, 0.25)
            v = aperiodic_tensor({b, t, hv, dv}, type, 4103 + t + hv, 0.3)
            st = aperiodic_tensor({b, hv, dv, 128}, {:f, 32}, 4104 + t + hv, 0.15)

            {fun, args, exp_kids} =
              if from_ab? do
                a =
                  aperiodic_tensor({b, t, hv}, type, 4105 + t, 0.4)
                  |> Nx.subtract(Nx.tensor(1.5, type: type))

                b_in = aperiodic_tensor({b, t, hv}, type, 4106 + t, 0.5)
                al = aperiodic_tensor({hv}, {:f, 32}, 4107 + hv, 0.4) |> Nx.subtract(1.0)
                dt = aperiodic_tensor({hv}, type, 4108 + hv, 0.1)

                f = fn qq, kk, vv, aa, bb, alog, dtb, s0 ->
                  Recurrence.gated_delta_from_ab(qq, kk, vv, aa, bb, alog, dtb, s0,
                    normalize_qk: true,
                    eps: 1.0e-6
                  )
                end

                kids = if type == {:bf, 16}, do: [340, 342], else: [341, 343]
                {f, [q, k, v, a, b_in, al, dt, st], kids}
              else
                g = aperiodic_tensor({b, t, hv}, {:f, 32}, 4109 + t, 0.35) |> Nx.add(0.55)

                bt =
                  aperiodic_tensor({b, t, hv}, type, 4110 + t, 0.3)
                  |> Nx.add(Nx.tensor(0.5, type: type))

                f = fn qq, kk, vv, gg, bb, s0 ->
                  Recurrence.gated_delta(qq, kk, vv, gg, bb, s0)
                end

                kids = if type == {:bf, 16}, do: [340, 342], else: [341, 343]
                {f, [q, k, v, g, bt, st], kids}
              end

            System.delete_env("DFM_M4_GDN_2PASS")
            in_ts = tmpls(Enum.slice(args, 0..-2//1)) ++ [don_t(st)]
            {graph, _} = Dynamic.build_graph(fun, in_ts, device: :gpu)
            {:ok, plan} = Metal4Plan.compile(graph)
            {:ok, bin2, _scr} = Metal4Plan.encode(plan, {})
            {:ok, info2} = Inspect.inspect_plan(bin2)
            kids2 = Enum.map(info2.commands, & &1.kernel_id)
            assert Enum.all?(exp_kids, &(&1 in kids2))

            {ref_y, ref_st} = apply(fun, args)
            c2 = compile_m4(fun, in_ts)
            g_inputs = gpu_list(Enum.slice(args, 0..-2//1))
            {y2, st2} = apply(c2, g_inputs ++ [Nx.donatable(to_gpu(st))])

            assert_allclose(y2, ref_y, type)
            assert max_abs_diff(st2, ref_st) <= if(from_ab?, do: 5.0e-3, else: 1.0e-4)

            # Bitwise parity against single-pass packed kernel when Dv % 32 == 0
            if rem(dv, 32) == 0 do
              System.put_env("DFM_M4_GDN_2PASS", "0")
              c1 = compile_m4(fun, in_ts)
              {y1, st1} = apply(c1, g_inputs ++ [Nx.donatable(to_gpu(st))])
              assert max_abs_diff(y2, y1) == 0.0
              assert max_abs_diff(st2, st1) == 0.0
            end
          end
        after
          if is_nil(prev_env),
            do: System.delete_env("DFM_M4_GDN_2PASS"),
            else: System.put_env("DFM_M4_GDN_2PASS", prev_env)
        end
      end
    end
  end
end
