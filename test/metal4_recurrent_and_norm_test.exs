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

        cpu_fn =
          DarkFlameMaster.compile(
            fun,
            [
              Nx.to_template(x),
              Nx.to_template(w),
              Nx.to_template(state),
              Nx.to_template(bias)
            ],
            device: :cpu
          )

        {y_cpu, st_cpu} = cpu_fn.(x, w, state, bias)
        assert max_abs_diff(y_cpu, y_bin) <= 1.0e-5
        assert max_abs_diff(st_cpu, st_bin) <= 1.0e-5

        # Verify Metal 4 plan compiles and grants strict state donation
        {gpu_graph, _} =
          Dynamic.build_graph(
            fun,
            [
              Nx.to_template(x),
              Nx.to_template(w),
              Nx.donatable(Nx.to_template(state)),
              Nx.to_template(bias)
            ],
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

        cpu_fn =
          DarkFlameMaster.compile(
            fun,
            [
              Nx.to_template(x),
              Nx.to_template(g_full),
              Nx.to_template(gate),
              Nx.to_template(res)
            ],
            device: :cpu
          )

        y_cpu = cpu_fn.(x, g_full, gate, res)
        assert max_abs_diff(y_cpu, y_bin) <= 1.0e-5
      end

      # Verify Metal 4 lowering grants in-place x -> out donation
      norm_fun = fn a, w, z -> NN.gated_rms_norm(a, w, z, group_size: 4) end

      {gpu_graph, _} =
        Dynamic.build_graph(
          norm_fun,
          [Nx.donatable(Nx.to_template(x)), Nx.to_template(g_full), Nx.to_template(gate)],
          device: :gpu
        )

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

      cpu_fn =
        DarkFlameMaster.compile(
          fun,
          [
            Nx.to_template(q),
            Nx.to_template(k),
            Nx.to_template(v),
            Nx.to_template(g),
            Nx.to_template(beta),
            Nx.to_template(st)
          ],
          device: :cpu
        )

      {y_cpu, st_cpu} = cpu_fn.(q, k, v, g, beta, st)
      assert max_abs_diff(y_cpu, y_bin) <= 1.0e-5
      assert max_abs_diff(st_cpu, st_bin) <= 1.0e-5

      {gpu_graph, _} =
        Dynamic.build_graph(
          fun,
          [
            Nx.to_template(q),
            Nx.to_template(k),
            Nx.to_template(v),
            Nx.to_template(g),
            Nx.to_template(beta),
            Nx.donatable(Nx.to_template(st))
          ],
          device: :gpu
        )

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
      q_sp = Nx.broadcast(Nx.tensor(0.0, type: :f32, backend: Nx.BinaryBackend), {1, 1, 1, 32})
      k_sp = q_sp
      v_sp = Nx.broadcast(Nx.tensor(0.0, type: :f32, backend: Nx.BinaryBackend), {1, 1, 1, 4})
      a_neg = Nx.tensor([[[-20.0]]], type: :f32, backend: Nx.BinaryBackend)
      b_zero = Nx.tensor([[[0.0]]], type: :f32, backend: Nx.BinaryBackend)
      alog_20 = Nx.tensor([20.0], type: :f32, backend: Nx.BinaryBackend)
      dt_zero = Nx.tensor([0.0], type: :f32, backend: Nx.BinaryBackend)
      st_ones = Nx.broadcast(Nx.tensor(1.0, type: :f32, backend: Nx.BinaryBackend), {1, 1, 4, 32})

      {_y_sp, st_sp} =
        Recurrence.gated_delta_from_ab(q_sp, k_sp, v_sp, a_neg, b_zero, alog_20, dt_zero, st_ones)

      assert_in_delta hd(host_f32_list(st_sp)), :math.exp(-1.0), 1.0e-5

      a_nan = Nx.broadcast(Nx.Constants.nan(:f32, backend: Nx.BinaryBackend), {1, 1, 1})

      {_y_nan, st_nan} =
        Recurrence.gated_delta_from_ab(q_sp, k_sp, v_sp, a_nan, b_zero, alog_20, dt_zero, st_ones)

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
              {1, 128, :silu, false},
              {3, 1, :silu, true},
              {3, 5, :silu, false},
              {3, 16, :silu, false},
              {6, 5, :silu, true}
            ] do
          b = 2
          c = 64
          k = 4
          s_rows = (k - 1) * dil

          x_h = aperiodic_tensor({b, t_len, c}, type, 100 + t_len + dil, 1.2)
          w_shape = if use_3d_w?, do: {c, k, 1}, else: {c, k}

          w_h =
            aperiodic_tensor(w_shape, type, 200 + dil, 0.35)
            |> Nx.add(Nx.tensor(0.65, type: type, backend: Nx.BinaryBackend))

          # Give st_h strongly alternating row signs (+1.5 / -1.5) so any 1-step stale state shift
          # flips taps across every (dtype, dilation, t_len, silu) case by >> atol.
          row_sign =
            for r <- 0..(s_rows - 1) do
              if rem(r, 2) == 0, do: 1.5, else: -1.5
            end
            |> Nx.tensor(type: type, backend: Nx.BinaryBackend)
            |> Nx.reshape({1, s_rows, 1})
            |> Nx.broadcast({b, s_rows, c})

          st_h = Nx.add(aperiodic_tensor({b, s_rows, c}, type, 300 + dil, 0.5), row_sign)
          bias_h = aperiodic_tensor({c}, type, 400 + dil, 0.2)

          fun = fn a, w, s, bi ->
            NN.causal_depthwise_conv1d(a, w, s,
              dilation: dil,
              activation: act,
              bias: bi
            )
          end

          {ref_y, ref_st} = fun.(x_h, w_h, st_h, bias_h)

          # Sensitivity check: 1-step stale state and unshifted state MUST exceed atol significantly
          {atol, _rtol} = tol_pair(type)

          stale_st =
            Nx.concatenate(
              [
                Nx.slice(st_h, [0, 0, 0], [b, 1, c]),
                Nx.slice(st_h, [0, 0, 0], [b, s_rows - 1, c])
              ],
              axis: 1
            )

          {ref_y_stale, _} = fun.(x_h, w_h, stale_st, bias_h)
          assert max_abs_diff(ref_y_stale, ref_y) > atol * 5.0
          assert max_abs_diff(ref_st, st_h) > atol * 10.0

          compiled =
            DarkFlameMaster.compile(
              fun,
              [
                Nx.to_template(x_h),
                Nx.to_template(w_h),
                Nx.donatable(Nx.to_template(st_h)),
                Nx.to_template(bias_h)
              ],
              device: :gpu,
              metal4_native: true
            )

          # Donated state -> 0 COPY_BYTES (1 dispatch total)
          x_g = to_gpu(x_h)
          w_g = to_gpu(w_h)
          st_g = to_gpu(st_h)
          bi_g = to_gpu(bias_h)

          info0 = GPU.metal4_bridge_info()
          {y_g, st_out_g} = compiled.(x_g, w_g, Nx.donatable(st_g), bi_g)
          info1 = GPU.metal4_bridge_info()
          assert info1.dispatch_count - info0.dispatch_count == 1
          assert_allclose(y_g, ref_y, type)
          assert_allclose(st_out_g, ref_st, type)

          # Refused donation via live alias -> COPY_BYTES + CONV1D (2 dispatches), alias untouched
          st_shared = to_gpu(st_h)
          st_alias = Nx.reshape(st_shared, {1, b * s_rows * c})
          info2 = GPU.metal4_bridge_info()
          {y_g2, st_out_g2} = compiled.(x_g, w_g, Nx.donatable(st_shared), bi_g)
          info3 = GPU.metal4_bridge_info()
          assert info3.dispatch_count - info2.dispatch_count == 2
          assert_allclose(y_g2, ref_y, type)
          assert_allclose(st_out_g2, ref_st, type)
          assert max_abs_diff(st_alias, st_h) == 0.0
        end

        # Masked conv1d (both S <= 16 ring path and S > 16 direct state path) with bias and 1 < T < S
        # Use aperiodic_tensor (immune to 32*751 = -4 mod 2003 stride collisions) so shifting
        # x, zeroing oldest state, zeroing bias, or using wrong dilation taps (e.g. [0,4,8] vs [0,6,12])
        # all produce large (> 5 * atol) output deltas.
        for {k, dil, t_len} <- [{4, 1, 8}, {4, 3, 5}, {4, 3, 8}, {4, 6, 5}, {4, 6, 8}] do
          b = 2
          c = 32
          s_rows = (k - 1) * dil
          x_h = aperiodic_tensor({b, t_len, c}, {:bf, 16}, 500 + dil * 10 + t_len, 1.4)

          w_h =
            aperiodic_tensor({c, k}, {:bf, 16}, 510 + dil, 0.35)
            |> Nx.add(Nx.tensor(0.65, type: :bf16, backend: Nx.BinaryBackend))

          st_h = aperiodic_tensor({b, s_rows, c}, {:bf, 16}, 520 + dil, 1.6)
          bias_h = aperiodic_tensor({c}, {:bf, 16}, 530 + dil, 0.9)

          mask_h =
            Nx.tensor(
              [
                Enum.take([1, 0, 1, 1, 0, 1, 0, 1], t_len),
                Enum.take([0, 1, 1, 0, 1, 1, 1, 0], t_len)
              ],
              type: :u8,
              backend: Nx.BinaryBackend
            )

          fun = fn a, w, s, bi, m ->
            NN.causal_depthwise_conv1d(a, w, s,
              dilation: dil,
              activation: :silu,
              bias: bi,
              mask: m
            )
          end

          {ref_y, ref_st} = fun.(x_h, w_h, st_h, bias_h, mask_h)

          # Sensitivity checks: unshifted state, zeroed bias, shifted x, zeroed oldest state row,
          # and wrong dilation taps (dil - 1 and dil - 2 when dil >= 6) MUST all exceed 5 * atol
          {bf_atol, _} = tol_pair({:bf, 16})
          assert max_abs_diff(ref_st, st_h) > bf_atol * 10.0

          zero_bias = Nx.broadcast(Nx.tensor(0.0, type: :bf16, backend: Nx.BinaryBackend), {c})
          {ref_y_nobias, _} = fun.(x_h, w_h, st_h, zero_bias, mask_h)
          assert max_abs_diff(ref_y_nobias, ref_y) > bf_atol * 5.0

          x_shifted =
            Nx.concatenate(
              [Nx.slice(x_h, [0, 1, 0], [b, t_len - 1, c]), Nx.slice(x_h, [0, 0, 0], [b, 1, c])],
              axis: 1
            )

          {ref_y_xshift, _} = fun.(x_shifted, w_h, st_h, bias_h, mask_h)
          assert max_abs_diff(ref_y_xshift, ref_y) > bf_atol * 5.0

          st_no_oldest =
            Nx.put_slice(
              st_h,
              [0, 0, 0],
              Nx.broadcast(Nx.tensor(0.0, type: :bf16, backend: Nx.BinaryBackend), {b, 1, c})
            )

          {ref_y_no_oldest, _} = fun.(x_h, w_h, st_no_oldest, bias_h, mask_h)
          assert max_abs_diff(ref_y_no_oldest, ref_y) > bf_atol * 5.0

          for bad_dil <- Enum.filter([dil - 1, dil - 2], &(&1 >= 1)) do
            st_bad_dil = Nx.slice(st_h, [0, 0, 0], [b, (k - 1) * bad_dil, c])

            {ref_y_bad_dil, _} =
              NN.causal_depthwise_conv1d(x_h, w_h, st_bad_dil,
                dilation: bad_dil,
                activation: :silu,
                bias: bias_h,
                mask: mask_h
              )

            assert max_abs_diff(ref_y_bad_dil, ref_y) > bf_atol * 5.0
          end

          compiled =
            DarkFlameMaster.compile(
              fun,
              [
                Nx.to_template(x_h),
                Nx.to_template(w_h),
                Nx.donatable(Nx.to_template(st_h)),
                Nx.to_template(bias_h),
                Nx.to_template(mask_h)
              ],
              device: :gpu,
              metal4_native: true
            )

          {y_g, st_g} =
            compiled.(
              to_gpu(x_h),
              to_gpu(w_h),
              Nx.donatable(to_gpu(st_h)),
              to_gpu(bias_h),
              to_gpu(mask_h)
            )

          assert_allclose(y_g, ref_y, {:bf, 16})
          assert_allclose(st_g, ref_st, {:bf, 16})
        end

        # Dynamic T compilation + multi-step decode equivalence against single prefill
        dyn_conv =
          DarkFlameMaster.jit(
            fn a, w, s ->
              NN.causal_depthwise_conv1d(a, w, s, dilation: 3, activation: :silu)
            end,
            device: :gpu,
            metal4_native: true,
            dynamic: [{0, 1, :t}]
          )

        x_full = deterministic_tensor({1, 12, 32}, {:f, 32}, 601)
        w_d = deterministic_tensor({32, 4}, {:f, 32}, 602, 0.3)
        st0 = deterministic_tensor({1, 9, 32}, {:f, 32}, 603)

        {y_prefill, st_prefill} =
          dyn_conv.(to_gpu(x_full), to_gpu(w_d), Nx.donatable(to_gpu(st0)))

        {ys_step, st_step} =
          Enum.reduce(0..11, {[], to_gpu(st0)}, fn tau, {acc, cur_st} ->
            xt = Nx.slice(x_full, [0, tau, 0], [1, 1, 32]) |> to_gpu()
            {yt, nst} = dyn_conv.(xt, to_gpu(w_d), Nx.donatable(cur_st))
            {[Nx.backend_transfer(yt, Nx.BinaryBackend) | acc], nst}
          end)

        y_step_cat = ys_step |> Enum.reverse() |> Nx.concatenate(axis: 1)
        assert max_abs_diff(y_step_cat, y_prefill) <= 1.0e-5
        assert max_abs_diff(st_step, st_prefill) <= 1.0e-5

        # Differential check vs Mojo GPU fallback (when not under MTL_SHADER_VALIDATION=1)
        if not shader_validation_enabled?() do
          fun_m = fn a, w, s ->
            NN.causal_depthwise_conv1d(a, w, s, dilation: 3, activation: :silu)
          end

          mojo_fn =
            DarkFlameMaster.compile(
              fun_m,
              [Nx.to_template(x_full), Nx.to_template(w_d), Nx.to_template(st0)],
              device: :gpu,
              metal4_native: false
            )

          {y_mojo, st_mojo} = mojo_fn.(to_gpu(x_full), to_gpu(w_d), to_gpu(st0))
          assert max_abs_diff(y_mojo, y_prefill) <= 1.0e-5
          assert max_abs_diff(st_mojo, st_prefill) <= 1.0e-5
        end
      end
    end

    @tag :gpu
    test "rms_norm_ex matches BinaryBackend across grouped 8192/2048, gated 128, pre-add, and inplace" do
      if metal4_enabled?() do
        for type <- [{:bf, 16}, {:f, 16}, {:f, 32}] do
          # 1. Grouped full-channel gamma (C=8192, group_size=2048, cast_before_gamma)
          #    Scale the 4 groups asymmetrically (0.25x, 1.0x, 3.0x, 6.0x) so grouped 2048 RMS
          #    differs dramatically from ungrouped 8192 RMS.
          x1 =
            Nx.concatenate(
              [
                deterministic_tensor({2, 2048}, type, 701, 0.25),
                deterministic_tensor({2, 2048}, type, 702, 1.0),
                deterministic_tensor({2, 2048}, type, 703, 3.0),
                deterministic_tensor({2, 2048}, type, 704, 6.0)
              ],
              axis: 1
            )

          w1 = deterministic_tensor({8192}, type, 705, 0.8)

          f_grp = fn a, w ->
            NN.grouped_rms_norm(a, w, 2048, eps: 1.0e-6, cast_before_gamma: true)
          end

          ref1 = f_grp.(x1, w1)
          ref1_ungrouped = NN.rms_norm_ex(x1, w1, eps: 1.0e-6, cast_before_gamma: true)
          {grp_atol, _} = tol_pair(type)
          assert max_abs_diff(ref1, ref1_ungrouped) > grp_atol * 10.0

          c_grp =
            DarkFlameMaster.compile(
              f_grp,
              [Nx.donatable(Nx.to_template(x1)), Nx.to_template(w1)],
              device: :gpu,
              metal4_native: true
            )

          x1_g_don = Nx.donatable(to_gpu(x1))
          w1_g = to_gpu(w1)
          {:ok, x1_addr, _} = GPU.to_pointer(x1_g_don.data.ref, sync: false)
          :ok = GPU.sync()
          {:ok, m_g0} = GPU.memory_info()
          out1 = c_grp.(x1_g_don, w1_g)
          :ok = GPU.sync()
          {:ok, m_g1} = GPU.memory_info()
          {:ok, out1_addr, _} = GPU.to_pointer(out1.data.ref, sync: false)
          assert out1_addr == x1_addr
          assert m_g1.alloc_seq == m_g0.alloc_seq
          assert_allclose(out1, ref1, type)

          # 2. Gated per-group RMSNorm (group_size=128 -> barrier-free 32-thread path)
          for gate_act <- [:sigmoid, :silu, :sigmoid_native] do
            x2 = deterministic_tensor({2, 3, 8, 128}, type, 710)
            w2 = deterministic_tensor({128}, type, 711, 0.9)
            z2 = deterministic_tensor({2, 3, 8, 128}, type, 712, 1.2)

            f_gate = fn a, w, z ->
              NN.gated_rms_norm(a, w, z,
                group_size: 128,
                eps: 1.0e-6,
                gate_activation: gate_act,
                round_before_gate: true
              )
            end

            ref2 = f_gate.(x2, w2, z2)

            c_gate =
              DarkFlameMaster.compile(
                f_gate,
                [Nx.donatable(Nx.to_template(x2)), Nx.to_template(w2), Nx.to_template(z2)],
                device: :gpu,
                metal4_native: true
              )

            x2_g_don = Nx.donatable(to_gpu(x2))
            w2_g = to_gpu(w2)
            z2_g = to_gpu(z2)
            {:ok, x2_addr, _} = GPU.to_pointer(x2_g_don.data.ref, sync: false)
            :ok = GPU.sync()
            {:ok, m_gt0} = GPU.memory_info()
            out2 = c_gate.(x2_g_don, w2_g, z2_g)
            :ok = GPU.sync()
            {:ok, m_gt1} = GPU.memory_info()
            {:ok, out2_addr, _} = GPU.to_pointer(out2.data.ref, sync: false)
            assert out2_addr == x2_addr
            assert m_gt1.alloc_seq == m_gt0.alloc_seq
            assert_allclose(out2, ref2, type)

            # Refused donation via live alias preserves original x2
            x2_shared = to_gpu(x2)
            x2_alias = Nx.reshape(x2_shared, {1, Nx.size(x2)})
            out2_b = c_gate.(Nx.donatable(x2_shared), to_gpu(w2), to_gpu(z2))
            assert_allclose(out2_b, ref2, type)
            assert max_abs_diff(x2_alias, x2) == 0.0
          end

          # 3. Unweighted + pre-add residual + gamma_shift (and > 4096 arbitrary-size fallback)
          x3 = deterministic_tensor({2, 5120}, type, 720)
          r3 = deterministic_tensor({2, 5120}, type, 721)
          w3 = deterministic_tensor({5120}, type, 722, 0.25)

          f_pre = fn a, w, r ->
            NN.rms_norm_ex(a, w,
              eps: 1.0e-6,
              gamma_shift: 1.0,
              round_shift: true,
              residual: r,
              round_preadd: true
            )
          end

          ref3 = f_pre.(x3, w3, r3)

          c_pre =
            DarkFlameMaster.compile(
              f_pre,
              [Nx.to_template(x3), Nx.to_template(w3), Nx.to_template(r3)],
              device: :gpu,
              metal4_native: true
            )

          out3 = c_pre.(to_gpu(x3), to_gpu(w3), to_gpu(r3))
          assert_allclose(out3, ref3, type)

          f_unw = fn a, r -> NN.rms_norm_ex(a, nil, eps: 1.0e-6, residual: r) end
          ref4 = f_unw.(x3, r3)

          c_unw =
            DarkFlameMaster.compile(
              f_unw,
              [Nx.to_template(x3), Nx.to_template(r3)],
              device: :gpu,
              metal4_native: true
            )

          out4 = c_unw.(to_gpu(x3), to_gpu(r3))
          assert_allclose(out4, ref4, type)
        end

        # Differential check against Mojo GPU fallback when not under MTL_SHADER_VALIDATION=1
        if not shader_validation_enabled?() do
          x_m = deterministic_tensor({2, 512}, {:f, 32}, 750)
          w_m = deterministic_tensor({512}, {:f, 32}, 751, 0.7)
          z_m = deterministic_tensor({2, 512}, {:f, 32}, 752)

          fun_m = fn a, w, z ->
            NN.gated_rms_norm(a, w, z, group_size: 128, gate_activation: :sigmoid)
          end

          m4_out =
            DarkFlameMaster.compile(
              fun_m,
              [Nx.to_template(x_m), Nx.to_template(w_m), Nx.to_template(z_m)],
              device: :gpu,
              metal4_native: true
            ).(to_gpu(x_m), to_gpu(w_m), to_gpu(z_m))

          mojo_out =
            DarkFlameMaster.compile(
              fun_m,
              [Nx.to_template(x_m), Nx.to_template(w_m), Nx.to_template(z_m)],
              device: :gpu,
              metal4_native: false
            ).(to_gpu(x_m), to_gpu(w_m), to_gpu(z_m))

          assert max_abs_diff(m4_out, mojo_out) <= 1.0e-5
        end
      end
    end

    @tag :gpu
    test "Recurrence.gated_delta and gated_delta_from_ab match reference across packed/general/masked/donation" do
      if metal4_enabled?() do
        # 1. Packed path (B=2, Dk=128, Dv=128, Hk=2, Hv=4, bf16/f16/f32) - direct g/beta + donated & refused state
        for type <- [{:bf, 16}, {:f, 16}, {:f, 32}], t_len <- [1, 16] do
          b = 2
          hk = 2
          hv = 4
          dk = 128
          dv = 128

          q_h = aperiodic_tensor({b, t_len, hk, dk}, type, 801 + t_len, 0.25)

          # Offset hk=0 vs hk=1 on the first 8 channels (keeping ||k||^2 contractive across t=16!)
          # so contiguous GQA head mapping (0,1 -> k0; 2,3 -> k1) diverges far above tol from
          # interleaved mapping (0,2 -> k0; 1,3 -> k1).
          hk_bias_head =
            Nx.concatenate(
              [
                Nx.broadcast(
                  Nx.tensor(-0.22, type: type, backend: Nx.BinaryBackend),
                  {b, t_len, 1, 8}
                ),
                Nx.broadcast(
                  Nx.tensor(0.22, type: type, backend: Nx.BinaryBackend),
                  {b, t_len, 1, 8}
                )
              ],
              axis: 2
            )

          hk_bias =
            Nx.concatenate(
              [
                hk_bias_head,
                Nx.broadcast(
                  Nx.tensor(0.0, type: type, backend: Nx.BinaryBackend),
                  {b, t_len, hk, dk - 8}
                )
              ],
              axis: 3
            )

          k_h =
            aperiodic_tensor({b, t_len, hk, dk}, type, 802 + t_len, 0.16)
            |> Nx.add(hk_bias)

          v_h = aperiodic_tensor({b, t_len, hv, dv}, type, 803 + t_len, 0.35)

          g_h =
            aperiodic_tensor({b, t_len, hv}, {:f, 32}, 804 + t_len, 0.4)
            |> Nx.add(0.5)

          beta_h =
            aperiodic_tensor({b, t_len, hv}, type, 805 + t_len, 0.3)
            |> Nx.add(Nx.tensor(0.5, type: type))

          st_h = aperiodic_tensor({b, hv, dv, dk}, {:f, 32}, 806 + t_len, 0.2)

          fun = fn q, k, v, g, beta, st ->
            Recurrence.gated_delta(q, k, v, g, beta, st)
          end

          {ref_y, ref_st} = fun.(q_h, k_h, v_h, g_h, beta_h, st_h)
          {atol, _} = tol_pair(type)

          # Verify batch 0 and batch 1 diverge strongly AND contiguous Hk->Hv mapping differs from interleaved
          assert max_abs_diff(
                   Nx.slice_along_axis(ref_y, 0, 1, axis: 0),
                   Nx.slice_along_axis(ref_y, 1, 1, axis: 0)
                 ) > atol * 5.0

          q_interleaved =
            Nx.concatenate(
              [
                Nx.slice_along_axis(q_h, 0, 1, axis: 2),
                Nx.slice_along_axis(q_h, 1, 1, axis: 2),
                Nx.slice_along_axis(q_h, 0, 1, axis: 2),
                Nx.slice_along_axis(q_h, 1, 1, axis: 2)
              ],
              axis: 2
            )

          k_interleaved =
            Nx.concatenate(
              [
                Nx.slice_along_axis(k_h, 0, 1, axis: 2),
                Nx.slice_along_axis(k_h, 1, 1, axis: 2),
                Nx.slice_along_axis(k_h, 0, 1, axis: 2),
                Nx.slice_along_axis(k_h, 1, 1, axis: 2)
              ],
              axis: 2
            )

          {ref_y_interleaved, _} = fun.(q_interleaved, k_interleaved, v_h, g_h, beta_h, st_h)
          assert max_abs_diff(ref_y, ref_y_interleaved) > atol * 5.0

          compiled =
            DarkFlameMaster.compile(
              fun,
              [
                Nx.to_template(q_h),
                Nx.to_template(k_h),
                Nx.to_template(v_h),
                Nx.to_template(g_h),
                Nx.to_template(beta_h),
                Nx.donatable(Nx.to_template(st_h))
              ],
              device: :gpu,
              metal4_native: true
            )

          q_g = to_gpu(q_h)
          k_g = to_gpu(k_h)
          v_g = to_gpu(v_h)
          g_g = to_gpu(g_h)
          beta_g = to_gpu(beta_h)

          # Donated state -> 1 dispatch (0 COPY_BYTES, genuine pointer reuse & 0 state alloc)
          st_g_don = Nx.donatable(to_gpu(st_h))
          {:ok, st_don_addr, _} = GPU.to_pointer(st_g_don.data.ref, sync: false)
          info0 = GPU.metal4_bridge_info()
          {y_g, st_g} = compiled.(q_g, k_g, v_g, g_g, beta_g, st_g_don)
          info1 = GPU.metal4_bridge_info()
          {:ok, st_out_addr, _} = GPU.to_pointer(st_g.data.ref, sync: false)
          assert st_out_addr == st_don_addr
          assert info1.dispatch_count - info0.dispatch_count == 1
          assert_allclose(y_g, ref_y, type)
          assert max_abs_diff(st_g, ref_st) <= 1.0e-4

          # Refused donation via live alias -> 2 dispatches, original state untouched
          st_shared = to_gpu(st_h)
          st_alias = Nx.reshape(st_shared, {1, Nx.size(st_h)})
          info2 = GPU.metal4_bridge_info()
          {y_g2, st_g2} = compiled.(q_g, k_g, v_g, g_g, beta_g, Nx.donatable(st_shared))
          info3 = GPU.metal4_bridge_info()
          assert info3.dispatch_count - info2.dispatch_count == 2
          assert_allclose(y_g2, ref_y, type)
          assert max_abs_diff(st_g2, ref_st) <= 1.0e-4
          assert max_abs_diff(st_alias, st_h) == 0.0
        end

        # 2. Fused from_ab + normalize_qk on packed path (B=2, Dk=128, Dv=128, Hk=2, Hv=4, bf16)
        # Use aperiodic_tensor with aligned q/k and strong dt_bias so batch 0 vs 1, v_ab[t7],
        # and dt_bias ALL have strong (> 5 * atol) sensitivity.
        k_base = aperiodic_tensor({2, 8, 2, 128}, {:bf, 16}, 821, 0.2)

        k_raw =
          Nx.select(
            Nx.greater_equal(k_base, 0.0),
            Nx.add(k_base, 0.45),
            Nx.subtract(k_base, 0.45)
          )
          |> Nx.as_type(:bf16)

        q_raw =
          Nx.add(Nx.multiply(k_raw, 0.96), aperiodic_tensor({2, 8, 2, 128}, {:bf, 16}, 820, 0.12))
          |> Nx.as_type(:bf16)

        v_ab =
          aperiodic_tensor({2, 8, 4, 128}, {:bf, 16}, 822, 0.45)
          |> Nx.put_slice([0, 7, 0, 0], aperiodic_tensor({2, 1, 4, 128}, {:bf, 16}, 829, 1.15))

        a_ab =
          aperiodic_tensor({2, 8, 4}, {:bf, 16}, 823, 0.4)
          |> Nx.add(Nx.tensor(2.5, type: :bf16, backend: Nx.BinaryBackend))

        b_ab =
          aperiodic_tensor({2, 8, 4}, {:bf, 16}, 824, 0.4)
          |> Nx.add(Nx.tensor(2.2, type: :bf16, backend: Nx.BinaryBackend))

        alog_ab = aperiodic_tensor({4}, {:bf, 16}, 825, 0.4)

        dt_ab =
          aperiodic_tensor({4}, {:bf, 16}, 826, 0.4)
          |> Nx.subtract(Nx.tensor(4.5, type: :bf16, backend: Nx.BinaryBackend))

        st_ab =
          aperiodic_tensor({2, 4, 128, 128}, {:f, 32}, 827, 2.0)
          |> Nx.add(2.0)

        ab_fun = fn q, k, v, a, b_in, alog, dt, st ->
          Recurrence.gated_delta_from_ab(q, k, v, a, b_in, alog, dt, st,
            normalize_qk: true,
            eps: 1.0e-6
          )
        end

        {ab_ref_y, ab_ref_st} = ab_fun.(q_raw, k_raw, v_ab, a_ab, b_ab, alog_ab, dt_ab, st_ab)

        # Verify distinct B=2 outputs, b0/t7/h0 sensitivity to v_ab, and strong dt_bias sensitivity
        {bf_ab_atol, _} = tol_pair({:bf, 16})

        assert max_abs_diff(
                 Nx.slice_along_axis(ab_ref_y, 0, 1, axis: 0),
                 Nx.slice_along_axis(ab_ref_y, 1, 1, axis: 0)
               ) > bf_ab_atol * 5.0

        t7_h0_slice = Nx.slice(ab_ref_y, [0, 7, 0, 0], [1, 1, 1, 128])
        assert t7_h0_slice |> host_f32_list() |> Enum.map(&abs/1) |> Enum.max() > bf_ab_atol * 3.0

        v_ab_zero_t7 =
          Nx.put_slice(
            v_ab,
            [0, 7, 0, 0],
            Nx.broadcast(Nx.tensor(0.0, type: :bf16, backend: Nx.BinaryBackend), {1, 1, 1, 128})
          )

        {ab_ref_y_z7, _} =
          ab_fun.(q_raw, k_raw, v_ab_zero_t7, a_ab, b_ab, alog_ab, dt_ab, st_ab)

        assert max_abs_diff(
                 t7_h0_slice,
                 Nx.slice(ab_ref_y_z7, [0, 7, 0, 0], [1, 1, 1, 128])
               ) > bf_ab_atol * 5.0

        dt_ab_zero = Nx.broadcast(Nx.tensor(0.0, type: :bf16, backend: Nx.BinaryBackend), {4})

        {ab_ref_y_nodt, ab_ref_st_nodt} =
          ab_fun.(q_raw, k_raw, v_ab, a_ab, b_ab, alog_ab, dt_ab_zero, st_ab)

        assert max_abs_diff(ab_ref_y, ab_ref_y_nodt) > bf_ab_atol * 5.0
        assert max_abs_diff(ab_ref_st, ab_ref_st_nodt) > 0.5

        ab_compiled =
          DarkFlameMaster.compile(
            ab_fun,
            [
              Nx.to_template(q_raw),
              Nx.to_template(k_raw),
              Nx.to_template(v_ab),
              Nx.to_template(a_ab),
              Nx.to_template(b_ab),
              Nx.to_template(alog_ab),
              Nx.to_template(dt_ab),
              Nx.donatable(Nx.to_template(st_ab))
            ],
            device: :gpu,
            metal4_native: true
          )

        {ab_y_g, ab_st_g} =
          ab_compiled.(
            to_gpu(q_raw),
            to_gpu(k_raw),
            to_gpu(v_ab),
            to_gpu(a_ab),
            to_gpu(b_ab),
            to_gpu(alog_ab),
            to_gpu(dt_ab),
            Nx.donatable(to_gpu(st_ab))
          )

        assert_allclose(ab_y_g, ab_ref_y, {:bf, 16})
        assert max_abs_diff(ab_st_g, ab_ref_st) <= 2.0e-2

        # 3. General path (Dk=64, Dv=37 odd + mask + f32 beta across F32, BF16, and F16 Q/K/V)
        for qkv_type <- [{:f, 32}, {:bf, 16}, {:f, 16}] do
          q_gen = deterministic_tensor({2, 6, 2, 64}, qkv_type, 840, 0.4)
          k_gen = deterministic_tensor({2, 6, 2, 64}, qkv_type, 841, 0.4)
          v_gen = deterministic_tensor({2, 6, 4, 37}, qkv_type, 842, 1.4)
          g_gen = deterministic_tensor({2, 6, 4}, {:f, 32}, 843, 0.3) |> Nx.add(0.6)
          b_gen = deterministic_tensor({2, 6, 4}, {:f, 32}, 844, 0.3) |> Nx.add(0.5)
          st_gen = deterministic_tensor({2, 4, 37, 64}, {:f, 32}, 845, 1.0)

          m_gen =
            Nx.tensor([[1, 0, 1, 1, 0, 1], [0, 1, 1, 0, 1, 1]],
              type: :u8,
              backend: Nx.BinaryBackend
            )

          gen_fun = fn q, k, v, g, bt, st, m ->
            Recurrence.gated_delta(q, k, v, g, bt, st, mask: m, normalize_qk: true)
          end

          gen_tmpls = [
            Nx.to_template(q_gen),
            Nx.to_template(k_gen),
            Nx.to_template(v_gen),
            Nx.to_template(g_gen),
            Nx.to_template(b_gen),
            Nx.donatable(Nx.to_template(st_gen)),
            Nx.to_template(m_gen)
          ]

          {gen_graph, _} =
            Dynamic.build_graph(gen_fun, gen_tmpls, Dynamic.normalize_opts!(device: :gpu))

          {:ok, gen_plan} = Metal4Plan.compile(gen_graph)
          {:ok, gen_bin, _} = Metal4Plan.encode(gen_plan, {})

          <<_hdr::binary-size(24), gen_cmds::binary>> = gen_bin

          expected_gd_kid =
            case qkv_type do
              {:bf, 16} -> 120
              {:f, 16} -> 121
              {:f, 32} -> 122
            end

          gd_cmd =
            for <<kid::unsigned-little-16, _cmd_hdr::binary-size(38), _args::binary-size(336),
                  params::binary-size(128) <- gen_cmds>>,
                kid == expected_gd_kid do
              params
            end

          assert [gd_params] = gd_cmd
          <<gd_flags::unsigned-little-32>> = binary_part(gd_params, 24, 4)

          expected_beta_f32_bit = if qkv_type == {:f, 32}, do: 0, else: 8
          assert Bitwise.band(gd_flags, 8) == expected_beta_f32_bit
          assert Bitwise.band(gd_flags, 1) == 1
          assert Bitwise.band(gd_flags, 32) == 32

          {gen_ref_y, gen_ref_st} = gen_fun.(q_gen, k_gen, v_gen, g_gen, b_gen, st_gen, m_gen)

          # Sensitivity check: every active (b, t) step (including b0, t5) must have signal >> atol
          {gen_atol, _} = tol_pair(qkv_type)

          zero_step =
            Nx.broadcast(Nx.tensor(0.0, type: :f32, backend: Nx.BinaryBackend), {1, 1, 4, 37})

          for {row_mask, b_i} <- Enum.with_index([[1, 0, 1, 1, 0, 1], [0, 1, 1, 0, 1, 1]]),
              {mv, t_i} <- Enum.with_index(row_mask),
              mv == 1 do
            step_y = Nx.slice(gen_ref_y, [b_i, t_i, 0, 0], [1, 1, 4, 37])
            assert max_abs_diff(step_y, zero_step) > gen_atol * 5.0
          end

          gen_compiled =
            DarkFlameMaster.compile(
              gen_fun,
              gen_tmpls,
              device: :gpu,
              metal4_native: true
            )

          {gen_y_g, gen_st_g} =
            gen_compiled.(
              to_gpu(q_gen),
              to_gpu(k_gen),
              to_gpu(v_gen),
              to_gpu(g_gen),
              to_gpu(b_gen),
              Nx.donatable(to_gpu(st_gen)),
              to_gpu(m_gen)
            )

          assert_allclose(gen_y_g, gen_ref_y, qkv_type)
          st_tol = if qkv_type == {:f, 32}, do: 1.0e-5, else: 2.0e-3
          assert max_abs_diff(gen_st_g, gen_ref_st) <= st_tol
        end

        # Dynamic T: single-call prefill vs sequential T=1 steps must match bitwise!
        dyn_gd =
          DarkFlameMaster.jit(
            fn q, k, v, g, bt, st -> Recurrence.gated_delta(q, k, v, g, bt, st) end,
            device: :gpu,
            metal4_native: true,
            dynamic: [{0, 1, :t}, {1, 1, :t}, {2, 1, :t}, {3, 1, :t}, {4, 1, :t}]
          )

        q_seq = deterministic_tensor({1, 8, 2, 128}, {:bf, 16}, 860, 0.2)
        k_seq = deterministic_tensor({1, 8, 2, 128}, {:bf, 16}, 861, 0.2)
        v_seq = deterministic_tensor({1, 8, 4, 128}, {:bf, 16}, 862, 0.2)
        g_seq = deterministic_tensor({1, 8, 4}, {:f, 32}, 863, 0.3) |> Nx.add(0.6)

        b_seq =
          deterministic_tensor({1, 8, 4}, {:bf, 16}, 864, 0.2)
          |> Nx.add(Nx.tensor(0.5, type: :bf16))

        st_seq = deterministic_tensor({1, 4, 128, 128}, {:f, 32}, 865, 0.1)

        {y_pf, st_pf} =
          dyn_gd.(
            to_gpu(q_seq),
            to_gpu(k_seq),
            to_gpu(v_seq),
            to_gpu(g_seq),
            to_gpu(b_seq),
            Nx.donatable(to_gpu(st_seq))
          )

        {ys_st, st_end} =
          Enum.reduce(0..7, {[], to_gpu(st_seq)}, fn tau, {acc, cur} ->
            {yt, nst} =
              dyn_gd.(
                Nx.slice(q_seq, [0, tau, 0, 0], [1, 1, 2, 128]) |> to_gpu(),
                Nx.slice(k_seq, [0, tau, 0, 0], [1, 1, 2, 128]) |> to_gpu(),
                Nx.slice(v_seq, [0, tau, 0, 0], [1, 1, 4, 128]) |> to_gpu(),
                Nx.slice(g_seq, [0, tau, 0], [1, 1, 4]) |> to_gpu(),
                Nx.slice(b_seq, [0, tau, 0], [1, 1, 4]) |> to_gpu(),
                Nx.donatable(cur)
              )

            {[Nx.backend_copy(yt, Nx.BinaryBackend) | acc], nst}
          end)

        y_step_cat = ys_st |> Enum.reverse() |> Nx.concatenate(axis: 1)
        assert Nx.to_binary(y_step_cat) == Nx.to_binary(Nx.backend_copy(y_pf, Nx.BinaryBackend))

        assert Nx.to_binary(Nx.backend_copy(st_end, Nx.BinaryBackend)) ==
                 Nx.to_binary(Nx.backend_copy(st_pf, Nx.BinaryBackend))

        # Metal 4 negative softplus precision (a=-16, dt_bias=-4 -> u=-20, a_log=20 -> decay exp(-1))
        # with explicit dt_bias sensitivity guard & NaN preservation
        q_sp = Nx.broadcast(Nx.tensor(0.5, type: :f32, backend: Nx.BinaryBackend), {1, 1, 1, 32})
        k_sp = Nx.broadcast(Nx.tensor(0.0, type: :f32, backend: Nx.BinaryBackend), {1, 1, 1, 32})
        v_sp = Nx.broadcast(Nx.tensor(0.0, type: :f32, backend: Nx.BinaryBackend), {1, 1, 1, 4})
        a_neg = Nx.tensor([[[-16.0]]], type: :f32, backend: Nx.BinaryBackend)
        b_zero = Nx.tensor([[[0.0]]], type: :f32, backend: Nx.BinaryBackend)
        alog_20 = Nx.tensor([20.0], type: :f32, backend: Nx.BinaryBackend)
        dt_neg4 = Nx.tensor([-4.0], type: :f32, backend: Nx.BinaryBackend)
        dt_zero = Nx.tensor([0.0], type: :f32, backend: Nx.BinaryBackend)

        st_ones =
          Nx.broadcast(Nx.tensor(1.0, type: :f32, backend: Nx.BinaryBackend), {1, 1, 4, 32})

        sp_core = fn q, k, v, a, b, al, dt, st ->
          Recurrence.gated_delta_from_ab(q, k, v, a, b, al, dt, st)
        end

        {yr_sp, str_sp} =
          sp_core.(q_sp, k_sp, v_sp, a_neg, b_zero, alog_20, dt_neg4, st_ones)

        {yr_sp_nodt, str_sp_nodt} =
          sp_core.(q_sp, k_sp, v_sp, a_neg, b_zero, alog_20, dt_zero, st_ones)

        assert max_abs_diff(str_sp, str_sp_nodt) > 0.35
        assert max_abs_diff(yr_sp, yr_sp_nodt) > 5.0

        sp_fn =
          DarkFlameMaster.compile(
            sp_core,
            [
              Nx.to_template(q_sp),
              Nx.to_template(k_sp),
              Nx.to_template(v_sp),
              Nx.to_template(a_neg),
              Nx.to_template(b_zero),
              Nx.to_template(alog_20),
              Nx.to_template(dt_neg4),
              Nx.to_template(st_ones)
            ],
            device: :gpu,
            metal4_native: true
          )

        {yg_sp, stg_sp} =
          sp_fn.(
            to_gpu(q_sp),
            to_gpu(k_sp),
            to_gpu(v_sp),
            to_gpu(a_neg),
            to_gpu(b_zero),
            to_gpu(alog_20),
            to_gpu(dt_neg4),
            to_gpu(st_ones)
          )

        assert_allclose(stg_sp, str_sp, {:f, 32})
        assert Enum.all?(host_f32_list(stg_sp), &(abs(&1 - :math.exp(-1.0)) <= 1.0e-5))
        assert_allclose(yg_sp, yr_sp, {:f, 32})
        assert Enum.all?(host_f32_list(yg_sp), &(abs(&1 - 16.0 * :math.exp(-1.0)) <= 1.0e-4))

        a_nan = Nx.broadcast(Nx.Constants.nan(:f32, backend: Nx.BinaryBackend), {1, 1, 1})

        {yg_nan, stg_nan} =
          sp_fn.(
            to_gpu(q_sp),
            to_gpu(k_sp),
            to_gpu(v_sp),
            to_gpu(a_nan),
            to_gpu(b_zero),
            to_gpu(alog_20),
            to_gpu(dt_neg4),
            to_gpu(st_ones)
          )

        assert Nx.any(Nx.is_nan(Nx.backend_copy(stg_nan, Nx.BinaryBackend))) |> Nx.to_number() ==
                 1

        assert Nx.any(Nx.is_nan(Nx.backend_copy(yg_nan, Nx.BinaryBackend))) |> Nx.to_number() == 1

        # F16 negative b=-12.0 preserves subnormal beta (~6.14e-6) without exp(|b|) overflow,
        # while a=1.5, dt_bias=-1.5 (u=0.0), a_log=1.0 gives strong sensitivity to a_log,
        # dt_bias, and subnormal beta across the full y and state tensors.
        q_b12 = Nx.broadcast(Nx.tensor(1.0, type: :f16, backend: Nx.BinaryBackend), {1, 1, 1, 32})
        k_b12 = Nx.broadcast(Nx.tensor(1.0, type: :f16, backend: Nx.BinaryBackend), {1, 1, 1, 32})

        v_b12 =
          Nx.broadcast(Nx.tensor(32768.0, type: :f16, backend: Nx.BinaryBackend), {1, 1, 1, 4})

        a_b12 = Nx.tensor([[[1.5]]], type: :f16, backend: Nx.BinaryBackend)
        b_b12 = Nx.tensor([[[-12.0]]], type: :f16, backend: Nx.BinaryBackend)
        alog_b12 = Nx.tensor([1.0], type: :f32, backend: Nx.BinaryBackend)
        dt_b12 = Nx.tensor([-1.5], type: :f16, backend: Nx.BinaryBackend)

        st_b12 =
          Nx.broadcast(Nx.tensor(0.25, type: :f32, backend: Nx.BinaryBackend), {1, 1, 4, 32})

        b12_fun = fn q, k, v, a, b, al, dt, st ->
          Recurrence.gated_delta_from_ab(q, k, v, a, b, al, dt, st)
        end

        {yr_b12, str_b12} = b12_fun.(q_b12, k_b12, v_b12, a_b12, b_b12, alog_b12, dt_b12, st_b12)

        {yr_no_alog, _} =
          b12_fun.(
            q_b12,
            k_b12,
            v_b12,
            a_b12,
            b_b12,
            Nx.tensor([0.0], type: :f32, backend: Nx.BinaryBackend),
            dt_b12,
            st_b12
          )

        {yr_no_dt, _} =
          b12_fun.(
            q_b12,
            k_b12,
            v_b12,
            a_b12,
            b_b12,
            alog_b12,
            Nx.tensor([0.0], type: :f16, backend: Nx.BinaryBackend),
            st_b12
          )

        {yr_no_beta, _} =
          b12_fun.(
            q_b12,
            k_b12,
            v_b12,
            a_b12,
            Nx.tensor([[[-100.0]]], type: :f16, backend: Nx.BinaryBackend),
            alog_b12,
            dt_b12,
            st_b12
          )

        assert max_abs_diff(yr_b12, yr_no_alog) > 2.0
        assert max_abs_diff(yr_b12, yr_no_dt) > 1.0
        assert max_abs_diff(yr_b12, yr_no_beta) > 5.0

        b12_gpu_fn =
          DarkFlameMaster.compile(
            b12_fun,
            Enum.map(
              [q_b12, k_b12, v_b12, a_b12, b_b12, alog_b12, dt_b12, st_b12],
              &Nx.to_template/1
            ),
            device: :gpu,
            metal4_native: true
          )

        {yg_b12, stg_b12} =
          b12_gpu_fn.(
            to_gpu(q_b12),
            to_gpu(k_b12),
            to_gpu(v_b12),
            to_gpu(a_b12),
            to_gpu(b_b12),
            to_gpu(alog_b12),
            to_gpu(dt_b12),
            to_gpu(st_b12)
          )

        assert max_abs_diff(stg_b12, str_b12) <= 1.0e-4
        assert_allclose(yg_b12, yr_b12, {:f, 16})
        assert max_abs_diff(yg_b12, yr_no_alog) > 2.0
        assert max_abs_diff(yg_b12, yr_no_dt) > 1.0
        assert max_abs_diff(yg_b12, yr_no_beta) > 5.0
      end
    end

    @tag :gpu
    test "short-K subgroup-local W4 g64 GEMV match reference including extreme scales" do
      if metal4_enabled?() do
        # Verify exact plain vs donated in-place GEMV kernel selection (plain GEMV MUST NEVER emit
        # in-place partner IDs 127/131/98/102, while donated residual MUST emit the in-place ID)
        for {n, k, plain_kid, inplace_kid} <- [
              {32, 128, 126, 127},
              {32, 256, 126, 127},
              {32, 512, 130, 131},
              {32, 8192, 101, 102},
              {1, 64, 97, 98},
              {17, 4096, 101, 102}
            ] do
          x_t = Nx.template({1, k}, :bf16)
          res_t = Nx.template({1, n}, :bf16) |> Nx.donatable()

          qw_t =
            Quantization.new(
              Nx.template({n, div(k, 8)}, :u32),
              Nx.template({n, div(k, 64)}, :bf16),
              Nx.template({n, div(k, 64)}, :bf16),
              bits: 4,
              group_size: 64,
              mode: :affine
            )

          {graph, _} =
            Dynamic.build_graph(
              fn x, qw -> Quantization.matmul(x, qw) end,
              [x_t, qw_t],
              Dynamic.normalize_opts!(device: :gpu)
            )

          {:ok, plan} = Metal4Plan.compile(graph)
          {:ok, bin, _} = Metal4Plan.encode(plan, {})
          <<_hdr::binary-size(24), cmd0::binary-size(504), _::binary>> = bin
          <<kid::unsigned-little-16, ip_kid::unsigned-little-16, _::binary>> = cmd0

          assert kid == plain_kid and ip_kid == 0xFFFF,
                 "Expected plain GEMV kid #{plain_kid} (no inplace) for N=#{n} K=#{k}, got kid=#{kid} inplace=#{ip_kid}"

          {graph_ip, _} =
            Dynamic.build_graph(
              fn x, qw, r -> Nx.add(Quantization.matmul(x, qw), r) end,
              [x_t, qw_t, res_t],
              Dynamic.normalize_opts!(device: :gpu)
            )

          {:ok, plan_ip} = Metal4Plan.compile(graph_ip)
          {:ok, bin_ip, _} = Metal4Plan.encode(plan_ip, {})
          <<_hdr::binary-size(24), cmd_ip::binary-size(504), _::binary>> = bin_ip
          <<kid_o::unsigned-little-16, kid_ip::unsigned-little-16, _::binary>> = cmd_ip

          assert kid_o == plain_kid and kid_ip == inplace_kid,
                 "Expected residual GEMV kids {#{plain_kid}, #{inplace_kid}} for N=#{n} K=#{k}, got {#{kid_o}, #{kid_ip}}"
        end

        # Numerical parity across SHORTK8 (K=64, 128, 256) and SHORTK16 (K=512) using aperiodic
        # asymmetric inputs so swapping wd.z / wd.w nibbles breaks parity >> tol.
        for {n, k} <- [{33, 64}, {33, 128}, {37, 256}, {35, 512}],
            type <- [{:bf, 16}, {:f, 16}],
            mode <- [:affine, :symmetric] do
          x_h = aperiodic_tensor({1, k}, type, 901 + k, 0.5)
          w_dense = aperiodic_tensor({n, k}, type, 902 + n, 0.5)
          res_h = aperiodic_tensor({1, n}, type, 903 + n, 0.3)
          qw_h = Quantization.quantize(w_dense, bits: 4, group_size: 64, mode: mode)
          ref_plain = Quantization.matmul(x_h, qw_h)
          ref_res = Nx.add(ref_plain, res_h)

          qw_g =
            Quantization.new(
              to_gpu(qw_h.packed),
              to_gpu(qw_h.scales),
              if(qw_h.biases, do: to_gpu(qw_h.biases), else: nil),
              bits: 4,
              group_size: 64,
              mode: mode
            )

          f_plain =
            DarkFlameMaster.jit(fn x, qw -> Quantization.matmul(x, qw) end,
              device: :gpu,
              metal4_native: true
            )

          f_inpl =
            DarkFlameMaster.compile(
              fn x, qw, r -> Nx.add(Quantization.matmul(x, qw), r) end,
              [Nx.to_template(x_h), Nx.to_template(qw_h), Nx.donatable(Nx.to_template(res_h))],
              device: :gpu,
              metal4_native: true
            )

          y_plain = f_plain.(to_gpu(x_h), qw_g)
          res_don_g = Nx.donatable(to_gpu(res_h))
          {:ok, res_don_addr, _} = GPU.to_pointer(res_don_g.data.ref, sync: false)
          y_inpl = f_inpl.(to_gpu(x_h), qw_g, res_don_g)
          {:ok, y_inpl_addr, _} = GPU.to_pointer(y_inpl.data.ref, sync: false)
          assert y_inpl_addr == res_don_addr
          assert_allclose(y_plain, ref_plain, type)
          assert_allclose(y_inpl, ref_res, type)
        end

        # Order-sensitive dequantize-first underflow/overflow safety on SHORTK8 (N=16, K=256) with
        # per-row distinct asymmetric nibbles in qlo (nibble 3) and qhi (nibble 5) and asymmetric
        # x[3]=2^-126, x[5]=2^-125 so swapping qlo/qhi or dropping dequant-first fails on every row!
        x_u =
          Nx.tensor(
            [
              [
                0.0,
                0.0,
                0.0,
                :math.pow(2.0, -126),
                0.0,
                :math.pow(2.0, -125) | List.duplicate(0.0, 250)
              ]
            ],
            type: :bf16,
            backend: Nx.BinaryBackend
          )

        w_u_col0 =
          for row <- 0..15 do
            qlo = 1 + rem(row, 4)
            qhi = 2 + rem(row * 3 + 1, 5)
            Bitwise.bor(Bitwise.bsl(qlo, 12), Bitwise.bsl(qhi, 20))
          end
          |> Nx.tensor(type: :u32, backend: Nx.BinaryBackend)
          |> Nx.reshape({16, 1})

        w_u =
          Nx.broadcast(Nx.tensor(0, type: :u32, backend: Nx.BinaryBackend), {16, 32})
          |> Nx.put_slice([0, 0], w_u_col0)

        s_u =
          Nx.broadcast(
            Nx.tensor(:math.pow(2.0, 125), type: :bf16, backend: Nx.BinaryBackend),
            {16, 4}
          )

        b_u = Nx.broadcast(Nx.tensor(0.0, type: :bf16, backend: Nx.BinaryBackend), {16, 4})

        qw_u =
          Quantization.new(to_gpu(w_u), to_gpu(s_u), to_gpu(b_u),
            bits: 4,
            group_size: 64,
            mode: :affine
          )

        f_u =
          DarkFlameMaster.jit(fn x, qw -> Quantization.matmul(x, qw) end,
            device: :gpu,
            metal4_native: true
          )

        out_u = f_u.(to_gpu(x_u), qw_u) |> host_f32_list()

        expected_u =
          for row <- 0..15 do
            qlo = 1 + rem(row, 4)
            qhi = 2 + rem(row * 3 + 1, 5)
            qlo * 0.5 + qhi * 1.0
          end

        assert length(Enum.uniq(expected_u)) >= 6

        Enum.zip(out_u, expected_u)
        |> Enum.each(fn {g, e} -> assert abs(g - e) <= 1.0e-4 end)
      end
    end

    test "pack_table_arena/1 rejects vectorized tensors and gather_paired_tables/4 fallback gathers u8 rows before widening" do
      w0 = deterministic_tensor({24, 128}, :bf16, 1081, 0.4)
      w1 = deterministic_tensor({20, 128}, :bf16, 1082, 0.4)
      qw0 = Quantization.quantize(w0, bits: 4, group_size: 64, mode: :affine)
      qw1 = Quantization.quantize(w1, bits: 4, group_size: 64, mode: :affine)

      # Vectorized packed / scales / biases must raise ArgumentError instead of corrupting arena offsets.
      vec_p = Nx.stack([qw0.packed, qw0.packed]) |> Nx.vectorize(:batch)
      vec_s = Nx.stack([qw0.scales, qw0.scales]) |> Nx.vectorize(:batch)
      vec_b = Nx.stack([qw0.biases, qw0.biases]) |> Nx.vectorize(:batch)

      assert_raise ArgumentError, ~r/vectorized axes/, fn ->
        Quantization.pack_table_arena([%{qw0 | packed: vec_p}, qw1])
      end

      assert_raise ArgumentError, ~r/vectorized axes/, fn ->
        Quantization.pack_table_arena([%{qw0 | scales: vec_s}, qw1])
      end

      assert_raise ArgumentError, ~r/vectorized axes/, fn ->
        Quantization.pack_table_arena([%{qw0 | biases: vec_b}, qw1])
      end

      # Fallback must gather only n_tok rows in raw u8 before widening to u32/u16, matching gather_rows bit-for-bit.
      for type <- [{:bf, 16}, {:f, 16}],
          mode <- [:affine, :symmetric],
          zero_oob? <- [true, false] do
        wa = deterministic_tensor({32, 128}, type, 1091, 0.5)
        wb = deterministic_tensor({28, 128}, type, 1092, 0.5)
        qwa = Quantization.quantize(wa, bits: 4, group_size: 64, mode: mode)
        qwb = Quantization.quantize(wb, bits: 4, group_size: 64, mode: mode)
        arena = Quantization.pack_table_arena([qwa, qwb])

        ids = Nx.tensor([[0, 27], [31, -1], [99, 13]], type: :s32, backend: Nx.BinaryBackend)

        got =
          Quantization.gather_paired_tables([arena], [32, 28], ids,
            dim: 128,
            type: type,
            group_size: 64,
            mode: mode,
            zero_oob: zero_oob?
          )

        ref_a =
          Quantization.gather_rows(
            qwa,
            Nx.slice(ids, [0, 0], [3, 1]) |> Nx.reshape({3}),
            zero_oob: zero_oob?
          )
          |> Nx.reshape({3, 1, 128})

        ref_b =
          Quantization.gather_rows(
            qwb,
            Nx.slice(ids, [0, 1], [3, 1]) |> Nx.reshape({3}),
            zero_oob: zero_oob?
          )
          |> Nx.reshape({3, 1, 128})

        ref = Nx.concatenate([ref_a, ref_b], axis: 1)
        assert Nx.to_binary(got) == Nx.to_binary(ref)
      end

      # Verify lowered inlined fallback graph never widens full vocab rows (64) to :u32/:u16 (only n_tok=2 rows).
      w_big = deterministic_tensor({64, 128}, :bf16, 1095, 0.4)
      qw_big = Quantization.quantize(w_big, bits: 4, group_size: 64, mode: :affine)
      arena_big = Quantization.pack_table_arena([qw_big])
      ids_2 = Nx.tensor([[1], [5]], type: :s64, backend: Nx.BinaryBackend)

      {fb_graph, _schema} =
        DarkFlameMaster.Dynamic.build_graph(
          fn a0, ids ->
            Quantization.gather_paired_tables([a0], [64], ids,
              dim: 128,
              type: :bf16,
              group_size: 64,
              mode: :affine
            )
          end,
          [Nx.to_template(arena_big), Nx.to_template(ids_2)],
          device: :cpu
        )

      u32_cast_sizes =
        fb_graph.nodes
        |> Map.values()
        |> Enum.filter(&(&1.op == :as_type and &1.type in [{:u, 32}, {:u, 16}]))
        |> Enum.map(&Tuple.product(&1.shape))

      assert u32_cast_sizes != []
      # Full vocab table has 64*64=4096 w bytes; n_tok=2 rows has only 2*64=128 w bytes.
      assert Enum.max(u32_cast_sizes) <= 128
    end

    @tag :gpu
    test "Quantization.gather_rows and gather_paired_tables match reference and clamp adversarial OOB indices" do
      if metal4_enabled?() do
        # 1) Single-table gather_rows across dtypes, modes, group sizes, index dtypes, and OOB clamping/zeroing
        for type <- [{:bf, 16}, {:f, 16}],
            mode <- [:affine, :symmetric],
            gs <- [32, 64, 128] do
          v_rows = 23
          dim = 256
          w_dense = deterministic_tensor({v_rows, dim}, type, 940 + gs, 0.5)
          qw_h = Quantization.quantize(w_dense, bits: 4, group_size: gs, mode: mode)

          qw_g =
            Quantization.new(
              to_gpu(qw_h.packed),
              to_gpu(qw_h.scales),
              if(qw_h.biases, do: to_gpu(qw_h.biases), else: nil),
              bits: 4,
              group_size: gs,
              mode: mode
            )

          for {idx_h, zero_oob?} <- [
                {Nx.tensor([0, 5, 22, -1, 23, 999_999, -2_147_483_648], type: :s32), false},
                {Nx.tensor([0, 5, 22, -1, 23, 2_147_483_647], type: :s32), true},
                {Nx.tensor([0, 11, 22, 23, 4_294_967_295], type: :u32), false},
                {Nx.tensor(
                   [[1, -7, 4_294_967_301], [22, -4_294_967_291, 9_223_372_036_854_775_807]],
                   type: :s64
                 ), true},
                {Nx.tensor(
                   [[1, -7, 4_294_967_301], [22, -4_294_967_291, 9_223_372_036_854_775_807]],
                   type: :s64
                 ), false}
              ] do
            ref = Quantization.gather_rows(qw_h, idx_h, zero_oob: zero_oob?)

            f_g =
              DarkFlameMaster.jit(
                fn qw, ids -> Quantization.gather_rows(qw, ids, zero_oob: zero_oob?) end,
                device: :gpu,
                metal4_native: true
              )

            out_g = f_g.(qw_g, to_gpu(idx_h))

            if type == {:f, 16} do
              assert Nx.to_binary(Nx.backend_copy(out_g, Nx.BinaryBackend)) == Nx.to_binary(ref)
            else
              assert_allclose(out_g, ref, type)
            end

            if zero_oob? and idx_h.type == {:s, 64} do
              # 4_294_967_301 (0x1_0000_0005 -> wraps to valid row 5 if truncated to u32) and
              # -4_294_967_291 MUST produce exact 0.0 rows under zero_oob: true
              out_host = Nx.backend_copy(out_g, Nx.BinaryBackend)

              for {r_i, c_i} <- [{0, 1}, {0, 2}, {1, 1}, {1, 2}] do
                oob_row = Nx.slice(out_host, [r_i, c_i, 0], [1, 1, dim]) |> host_f32_list()
                assert Enum.all?(oob_row, &(&1 == 0.0))
              end
            end
          end
        end

        # 2) Multi-table 16-table 8-arena paired gather in ONE single Metal 4 dispatch (with adversarial OOB!)
        for type <- [{:bf, 16}, {:f, 16}], mode <- [:affine, :symmetric] do
          dim = 128
          rows_list = [13, 17, 19, 23, 11, 29, 7, 31, 15, 5, 9, 21, 3, 25, 14, 18]

          qws_h =
            Enum.with_index(rows_list)
            |> Enum.map(fn {r, idx} ->
              w = deterministic_tensor({r, dim}, type, 960 + idx, 0.4)
              Quantization.quantize(w, bits: 4, group_size: 64, mode: mode)
            end)

          arenas_h =
            qws_h
            |> Enum.chunk_every(2)
            |> Enum.map(&Quantization.pack_table_arena/1)

          arenas_g = Enum.map(arenas_h, &to_gpu/1)

          # Include negative, in-range, boundary, and huge OOB indices across all 16 tables
          ids_h =
            Nx.tensor(
              [
                [0, 16, 18, 22, 10, 28, 6, 30, 14, 4, 8, 20, 2, 24, 13, 17],
                [
                  -1,
                  17,
                  -99,
                  999,
                  0,
                  29,
                  7,
                  -2_147_483_648,
                  2_147_483_647,
                  5,
                  9,
                  21,
                  -5,
                  25,
                  14,
                  18
                ],
                [5, 8, 9, 11, 5, 14, 3, 15, 7, 2, 4, 10, 1, 12, 6, 9]
              ],
              type: :s32
            )

          for zero_oob? <- [false, true] do
            ref =
              Quantization.gather_paired_tables(arenas_h, rows_list, ids_h,
                dim: dim,
                type: type,
                group_size: 64,
                mode: mode,
                zero_oob: zero_oob?
              )

            f_p =
              DarkFlameMaster.jit(
                fn a_tuple, ids ->
                  Quantization.gather_paired_tables(Tuple.to_list(a_tuple), rows_list, ids,
                    dim: dim,
                    type: type,
                    group_size: 64,
                    mode: mode,
                    zero_oob: zero_oob?
                  )
                end,
                device: :gpu,
                metal4_native: true
              )

            info0 = GPU.metal4_bridge_info()
            out_g = f_p.(List.to_tuple(arenas_g), to_gpu(ids_h))
            info1 = GPU.metal4_bridge_info()
            assert info1.dispatch_count - info0.dispatch_count == 1

            if type == {:f, 16} do
              assert Nx.to_binary(Nx.backend_copy(out_g, Nx.BinaryBackend)) == Nx.to_binary(ref)
            else
              assert_allclose(out_g, ref, type)
            end
          end
        end

        # 3) Empty-table (0 rows) safety: zero-fills without touching memory
        qw_empty_h =
          Quantization.new(
            Nx.from_binary(<<>>, :u32) |> Nx.reshape({0, 16}),
            Nx.from_binary(<<>>, :bf16) |> Nx.reshape({0, 2}),
            Nx.from_binary(<<>>, :bf16) |> Nx.reshape({0, 2}),
            bits: 4,
            group_size: 64,
            mode: :affine
          )

        qw_nonempty_h =
          deterministic_tensor({5, 128}, :bf16, 999, 0.3)
          |> Quantization.quantize(bits: 4, group_size: 64, mode: :affine)

        arena_mix_h = Quantization.pack_table_arena([qw_empty_h, qw_nonempty_h])
        ids_mix = Nx.tensor([[0, 3], [99, -1]], type: :s32)

        ref_mix =
          Quantization.gather_paired_tables([arena_mix_h], [0, 5], ids_mix,
            dim: 128,
            type: :bf16,
            group_size: 64,
            mode: :affine
          )

        f_mix =
          DarkFlameMaster.jit(
            fn a0, ids ->
              Quantization.gather_paired_tables([a0], [0, 5], ids,
                dim: 128,
                type: :bf16,
                group_size: 64,
                mode: :affine
              )
            end,
            device: :gpu,
            metal4_native: true
          )

        out_mix = f_mix.(to_gpu(arena_mix_h), to_gpu(ids_mix))
        assert_allclose(out_mix, ref_mix, {:bf, 16})

        # Empty table 0 (both batches) MUST be exact 0.0 (not 0.015625), while non-empty
        # table 1 clamps -1 to row 0 and returns genuine non-zero values for both batches.
        out_mix_host = Nx.backend_copy(out_mix, Nx.BinaryBackend)

        for {b_i, t_i} <- [{0, 0}, {1, 0}] do
          zero_row = Nx.slice(out_mix_host, [b_i, t_i, 0], [1, 1, 128]) |> host_f32_list()
          assert Enum.all?(zero_row, &(&1 == 0.0))
        end

        valid_row = Nx.slice(out_mix_host, [0, 1, 0], [1, 1, 128]) |> host_f32_list()
        assert Enum.max_by(valid_row, &abs/1) |> abs() > 0.1

        # All-empty tables [0, 0] MUST also zero-fill strictly to exact 0.0 without OOB access
        arena_all_empty_h = Quantization.pack_table_arena([qw_empty_h, qw_empty_h])

        f_all_empty =
          DarkFlameMaster.jit(
            fn a0, ids ->
              Quantization.gather_paired_tables([a0], [0, 0], ids,
                dim: 128,
                type: :bf16,
                group_size: 64,
                mode: :affine
              )
            end,
            device: :gpu,
            metal4_native: true
          )

        out_all_empty = f_all_empty.(to_gpu(arena_all_empty_h), to_gpu(ids_mix))
        assert Enum.all?(host_f32_list(out_all_empty), &(&1 == 0.0))

        # Dynamic arena size {:bytes} with need=50 unifies cleanly past smaller probe widths
        # and enforces bytes >= 50 at runtime (aperiodic weights ensure distinct packed u32 words)
        dyn_w = aperiodic_tensor({1, 64}, {:bf, 16}, 899, 0.6)
        dyn_qw = Quantization.quantize(dyn_w, bits: 4, group_size: 64, mode: :affine)
        assert length(Enum.uniq(Nx.to_flat_list(dyn_qw.packed))) > 4
        dyn_arena_50 = Quantization.pack_table_arena([dyn_qw])
        assert dyn_arena_50.shape == {50}

        dyn_arena_fun = fn a0, ids ->
          Quantization.gather_paired_tables([a0], [1], ids,
            dim: 64,
            type: :bf16,
            group_size: 64,
            mode: :affine
          )
        end

        dyn_ids = Nx.tensor([[0], [0]], type: :s64, backend: Nx.BinaryBackend)
        ref_dyn50 = dyn_arena_fun.(dyn_arena_50, dyn_ids)

        for m4_mode <- [:auto, true] do
          dyn_compiled =
            DarkFlameMaster.compile(
              dyn_arena_fun,
              [DarkFlameMaster.dyn({:bytes}, :u8), Nx.to_template(dyn_ids)],
              device: :gpu,
              metal4_native: m4_mode
            )

          got_50 = dyn_compiled.(to_gpu(dyn_arena_50), to_gpu(dyn_ids))
          assert_allclose(got_50, ref_dyn50, {:bf, 16})

          dyn_arena_64 =
            Nx.concatenate([
              dyn_arena_50,
              Nx.broadcast(Nx.tensor(0, type: :u8, backend: Nx.BinaryBackend), {14})
            ])

          got_64 = dyn_compiled.(to_gpu(dyn_arena_64), to_gpu(dyn_ids))
          assert_allclose(got_64, ref_dyn50, {:bf, 16})

          too_small = Nx.broadcast(Nx.tensor(0, type: :u8, backend: Nx.BinaryBackend), {48})

          assert_raise ArgumentError, ~r/domain guard failed/, fn ->
            dyn_compiled.(to_gpu(too_small), to_gpu(dyn_ids))
          end
        end

        # Dynamic arena size {:bytes} with need=288 (> 258) unifies past small probe retries
        # and enforces bytes >= 288 at runtime (8 rows, dim=64, group_size=64, bf16, affine)
        dyn8_w = aperiodic_tensor({8, 64}, {:bf, 16}, 907, 0.6)
        dyn8_qw = Quantization.quantize(dyn8_w, bits: 4, group_size: 64, mode: :affine)
        dyn_arena_288 = Quantization.pack_table_arena([dyn8_qw])
        assert dyn_arena_288.shape == {288}

        dyn_arena288_fun = fn a0, ids ->
          Quantization.gather_paired_tables([a0], [8], ids,
            dim: 64,
            type: :bf16,
            group_size: 64,
            mode: :affine
          )
        end

        dyn8_ids = Nx.tensor([[0], [3], [7]], type: :s64, backend: Nx.BinaryBackend)
        ref_dyn288 = dyn_arena288_fun.(dyn_arena_288, dyn8_ids)

        for m4_mode <- [:auto, true] do
          dyn288_compiled =
            DarkFlameMaster.compile(
              dyn_arena288_fun,
              [DarkFlameMaster.dyn({:bytes}, :u8), Nx.to_template(dyn8_ids)],
              device: :gpu,
              metal4_native: m4_mode
            )

          got_288 = dyn288_compiled.(to_gpu(dyn_arena_288), to_gpu(dyn8_ids))
          assert_allclose(got_288, ref_dyn288, {:bf, 16})

          dyn_arena_320 =
            Nx.concatenate([
              dyn_arena_288,
              Nx.broadcast(Nx.tensor(0, type: :u8, backend: Nx.BinaryBackend), {32})
            ])

          got_320 = dyn288_compiled.(to_gpu(dyn_arena_320), to_gpu(dyn8_ids))
          assert_allclose(got_320, ref_dyn288, {:bf, 16})

          too_small_258 = Nx.broadcast(Nx.tensor(0, type: :u8, backend: Nx.BinaryBackend), {258})

          assert_raise ArgumentError, ~r/domain guard failed/, fn ->
            dyn288_compiled.(to_gpu(too_small_258), to_gpu(dyn8_ids))
          end
        end

        # Dynamic arena size {:bytes} with need=18_432 (> 16_386) escalates past 16_386
        # and enforces bytes >= 18_432 at runtime (512 rows, dim=64, group_size=64, bf16, affine)
        dyn512_w = aperiodic_tensor({512, 64}, {:bf, 16}, 911, 0.6)
        dyn512_qw = Quantization.quantize(dyn512_w, bits: 4, group_size: 64, mode: :affine)
        dyn_arena_18432 = Quantization.pack_table_arena([dyn512_qw])
        assert dyn_arena_18432.shape == {18_432}

        dyn_arena18432_fun = fn a0, ids ->
          Quantization.gather_paired_tables([a0], [512], ids,
            dim: 64,
            type: :bf16,
            group_size: 64,
            mode: :affine
          )
        end

        dyn512_ids = Nx.tensor([[0], [255], [511]], type: :s64, backend: Nx.BinaryBackend)
        ref_dyn18432 = dyn_arena18432_fun.(dyn_arena_18432, dyn512_ids)

        for m4_mode <- [:auto, true] do
          dyn18432_compiled =
            DarkFlameMaster.compile(
              dyn_arena18432_fun,
              [DarkFlameMaster.dyn({:bytes}, :u8), Nx.to_template(dyn512_ids)],
              device: :gpu,
              metal4_native: m4_mode
            )

          got_18432 = dyn18432_compiled.(to_gpu(dyn_arena_18432), to_gpu(dyn512_ids))
          assert_allclose(got_18432, ref_dyn18432, {:bf, 16})

          dyn_arena_18560 =
            Nx.concatenate([
              dyn_arena_18432,
              Nx.broadcast(Nx.tensor(0, type: :u8, backend: Nx.BinaryBackend), {128})
            ])

          got_18560 = dyn18432_compiled.(to_gpu(dyn_arena_18560), to_gpu(dyn512_ids))
          assert_allclose(got_18560, ref_dyn18432, {:bf, 16})

          too_small_16386 =
            Nx.broadcast(Nx.tensor(0, type: :u8, backend: Nx.BinaryBackend), {16_386})

          assert_raise ArgumentError, ~r/domain guard failed/, fn ->
            dyn18432_compiled.(to_gpu(too_small_16386), to_gpu(dyn512_ids))
          end
        end
      end
    end

    @tag :gpu
    test "NN.gated_group_mix and NN.broadcast_gated_add match reference across dtypes, donation, and dynamic T" do
      if metal4_enabled?() do
        for type <- [{:bf, 16}, {:f, 16}, {:f, 32}],
            reduce <- [:mean, :sum],
            round_inter? <- [true, false] do
          w = aperiodic_tensor({2, 5, 4 * 64}, type, 1101, 0.5)
          x = aperiodic_tensor({2, 5, 4 * 64}, type, 1102, 0.5)

          fun = fn wv, xv ->
            NN.gated_group_mix(wv, xv, 4, reduce: reduce, round_intermediate: round_inter?)
          end

          ref = fun.(w, x)

          compiled =
            DarkFlameMaster.compile(
              fun,
              [Nx.to_template(w), Nx.to_template(x)],
              device: :gpu,
              metal4_native: true
            )

          got = compiled.(to_gpu(w), to_gpu(x))
          assert_allclose(got, ref, type)
        end

        for type <- [{:bf, 16}, {:f, 16}, {:f, 32}],
            act <- [:none, :sigmoid_scale],
            round_act? <- [true, false] do
          base = deterministic_tensor({1, 7, 4 * 64}, type, 1110, 0.4)
          src = deterministic_tensor({1, 7, 64}, type, 1111, 0.4)
          scales = deterministic_tensor({1, 7, 260}, type, 1112, 0.5)

          fun = fn bv, sv, scv ->
            NN.broadcast_gated_add(bv, sv, scv, 4,
              offset: 256,
              activation: act,
              scale_div: 4.0,
              scale_mul: 2.0,
              round_act: round_act?
            )
          end

          ref = fun.(base, src, scales)

          compiled =
            DarkFlameMaster.compile(
              fun,
              [
                Nx.donatable(Nx.to_template(base)),
                Nx.to_template(src),
                Nx.to_template(scales)
              ],
              device: :gpu,
              metal4_native: true
            )

          # Donated base -> in-place kernel (verify genuine zero-alloc pointer reuse!)
          base_g_don = Nx.donatable(to_gpu(base))
          src_g_bga = to_gpu(src)
          scales_g_bga = to_gpu(scales)
          {:ok, base_don_addr, _} = GPU.to_pointer(base_g_don.data.ref, sync: false)
          :ok = GPU.sync()
          {:ok, m_bga0} = GPU.memory_info()
          got_inpl = compiled.(base_g_don, src_g_bga, scales_g_bga)
          :ok = GPU.sync()
          {:ok, m_bga1} = GPU.memory_info()
          {:ok, got_inpl_addr, _} = GPU.to_pointer(got_inpl.data.ref, sync: false)
          assert got_inpl_addr == base_don_addr
          assert m_bga1.alloc_seq == m_bga0.alloc_seq
          assert_allclose(got_inpl, ref, type)

          # Live alias -> refused donation, out-of-place kernel preserves original base
          base_g = to_gpu(base)
          base_alias = Nx.reshape(base_g, {7 * 4 * 64})
          got_oop = compiled.(Nx.donatable(base_g), to_gpu(src), to_gpu(scales))
          assert_allclose(got_oop, ref, type)
          assert_allclose(base_alias, Nx.reshape(base, {7 * 4 * 64}), type)
        end

        # Dynamic T execution for both builtins
        dyn_gmix =
          DarkFlameMaster.jit(
            fn wv, xv ->
              NN.gated_group_mix(wv, xv, 4, reduce: :mean, round_intermediate: true)
            end,
            device: :gpu,
            metal4_native: true,
            dynamic: [{0, 1, :t}, {1, 1, :t}]
          )

        dyn_bga =
          DarkFlameMaster.jit(
            fn bv, sv, scv ->
              NN.broadcast_gated_add(bv, sv, scv, 4,
                offset: 12,
                activation: :sigmoid_scale,
                scale_div: 4.0,
                scale_mul: 2.0,
                round_act: true
              )
            end,
            device: :gpu,
            metal4_native: true,
            dynamic: [{0, 1, :t}, {1, 1, :t}, {2, 1, :t}]
          )

        for t <- [1, 13] do
          w = deterministic_tensor({1, t, 4 * 64}, {:bf, 16}, 1120 + t, 0.4)
          x = deterministic_tensor({1, t, 4 * 64}, {:bf, 16}, 1130 + t, 0.4)
          src = deterministic_tensor({1, t, 64}, {:bf, 16}, 1140 + t, 0.4)
          sc = deterministic_tensor({1, t, 16}, {:bf, 16}, 1150 + t, 0.5)

          ref_gm = NN.gated_group_mix(w, x, 4, reduce: :mean, round_intermediate: true)
          assert_allclose(dyn_gmix.(to_gpu(w), to_gpu(x)), ref_gm, {:bf, 16})

          ref_bga =
            NN.broadcast_gated_add(x, src, sc, 4,
              offset: 12,
              activation: :sigmoid_scale,
              scale_div: 4.0,
              scale_mul: 2.0,
              round_act: true
            )

          assert_allclose(dyn_bga.(to_gpu(x), to_gpu(src), to_gpu(sc)), ref_bga, {:bf, 16})
        end

        # F16 round_act: false keeps scale_div and scale_mul in exact f32 (no half underflow/rounding)
        bga_base_f16 =
          Nx.broadcast(Nx.tensor(0.0, type: :f16, backend: Nx.BinaryBackend), {1, 2, 4 * 16})

        bga_src_f16 =
          Nx.broadcast(Nx.tensor(1.0, type: :f16, backend: Nx.BinaryBackend), {1, 2, 16})

        bga_sc0_f16 =
          Nx.broadcast(Nx.tensor(0.0, type: :f16, backend: Nx.BinaryBackend), {1, 2, 4})

        bga_sc1_f16 =
          Nx.broadcast(Nx.tensor(1.0, type: :f16, backend: Nx.BinaryBackend), {1, 2, 4})

        # Subnormal-in-f16 scale_div=1.0e-8 stays exact f32 (0 / 1e-8 = 0 -> sigmoid=0.5 -> 1.0, not NaN)
        bga_div_fun = fn bv, sv, scv ->
          NN.broadcast_gated_add(bv, sv, scv, 4,
            offset: 0,
            activation: :sigmoid_scale,
            scale_div: 1.0e-8,
            scale_mul: 2.0,
            round_act: false
          )
        end

        ref_div = bga_div_fun.(bga_base_f16, bga_src_f16, bga_sc0_f16)
        assert hd(host_f32_list(ref_div)) == 1.0

        c_div =
          DarkFlameMaster.compile(
            bga_div_fun,
            [
              Nx.to_template(bga_base_f16),
              Nx.to_template(bga_src_f16),
              Nx.to_template(bga_sc0_f16)
            ],
            device: :gpu,
            metal4_native: true
          )

        got_div = c_div.(to_gpu(bga_base_f16), to_gpu(bga_src_f16), to_gpu(bga_sc0_f16))
        assert hd(host_f32_list(got_div)) == 1.0
        assert_allclose(got_div, ref_div, {:f, 16})

        # Unrepresentable-in-f16 scale_mul=2049.0 stays exact f32 (2049*sigmoid(1)=1498.0h vs 2048->1497.0h)
        bga_mul_fun = fn bv, sv, scv ->
          NN.broadcast_gated_add(bv, sv, scv, 4,
            offset: 0,
            activation: :sigmoid_scale,
            scale_div: 1.0,
            scale_mul: 2049.0,
            round_act: false
          )
        end

        ref_mul = bga_mul_fun.(bga_base_f16, bga_src_f16, bga_sc1_f16)
        assert hd(host_f32_list(ref_mul)) == 1498.0

        c_mul =
          DarkFlameMaster.compile(
            bga_mul_fun,
            [
              Nx.to_template(bga_base_f16),
              Nx.to_template(bga_src_f16),
              Nx.to_template(bga_sc1_f16)
            ],
            device: :gpu,
            metal4_native: true
          )

        got_mul = c_mul.(to_gpu(bga_base_f16), to_gpu(bga_src_f16), to_gpu(bga_sc1_f16))
        assert hd(host_f32_list(got_mul)) == 1498.0
        assert_allclose(got_mul, ref_mul, {:f, 16})
      end
    end

    @tag :gpu
    test "fused short-K W4 GEMV + gated group mix fires kernel 176/177 and matches reference" do
      if metal4_enabled?() do
        for {type, expected_kid} <- [{{:bf, 16}, 176}, {{:f, 16}, 177}],
            g <- [4, 2],
            k <- [128, 256],
            mode <- [:affine, :symmetric],
            pro_silu? <- [true, false],
            reduce_mode <- [:mean, :sum] do
          d = 64
          n = g * d
          x_scale = if pro_silu?, do: 4.5, else: 1.0
          x_raw = aperiodic_tensor({1, 1, k}, type, 1200 + g, x_scale)
          aux = aperiodic_tensor({1, 1, n}, type, 1201 + g, 1.0)
          w_dense = aperiodic_tensor({n, k}, type, 1202 + g, 0.5)
          qw_h = Quantization.quantize(w_dense, bits: 4, group_size: 64, mode: mode)

          qw_g =
            Quantization.new(
              to_gpu(qw_h.packed),
              to_gpu(qw_h.scales),
              if(qw_h.biases, do: to_gpu(qw_h.biases), else: nil),
              bits: 4,
              group_size: 64,
              mode: mode
            )

          fun =
            if pro_silu? do
              fn xv, qwv, auxv ->
                sc = Nx.divide(xv, Nx.tensor(4.0, type: type))
                act = Nx.multiply(sc, Nx.sigmoid(sc))
                up = Quantization.matmul(act, qwv)
                NN.gated_group_mix(up, auxv, g, reduce: reduce_mode, round_intermediate: true)
              end
            else
              fn xv, qwv, auxv ->
                up = Quantization.matmul(xv, qwv)
                NN.gated_group_mix(up, auxv, g, reduce: reduce_mode, round_intermediate: true)
              end
            end

          {graph, _} =
            Dynamic.build_graph(
              fun,
              [Nx.to_template(x_raw), Nx.to_template(qw_h), Nx.to_template(aux)],
              Dynamic.normalize_opts!(device: :gpu)
            )

          {:ok, plan} = Metal4Plan.compile(graph)
          {:ok, bin, _} = Metal4Plan.encode(plan, {})

          <<_hdr::binary-size(8), ncmd::unsigned-little-32, _pad::binary-size(12), cmds::binary>> =
            bin

          kids = for <<kid::unsigned-little-16, _::binary-size(502) <- cmds>>, do: kid
          assert ncmd == 1
          assert kids == [expected_kid]

          ref = fun.(x_raw, qw_h, aux)

          # Ensure GEMV output strongly shifts sigmoid(up) AND swapping reduce_mode diverges >> tol
          zero_up = Nx.broadcast(Nx.tensor(0.0, type: type, backend: Nx.BinaryBackend), {1, 1, n})

          zero_gemv_ref =
            NN.gated_group_mix(zero_up, aux, g, reduce: reduce_mode, round_intermediate: true)

          other_reduce = if reduce_mode == :mean, do: :sum, else: :mean

          other_reduce_ref =
            if pro_silu? do
              sc = Nx.divide(x_raw, Nx.tensor(4.0, type: type))
              up = Quantization.matmul(Nx.multiply(sc, Nx.sigmoid(sc)), qw_h)
              NN.gated_group_mix(up, aux, g, reduce: other_reduce, round_intermediate: true)
            else
              up = Quantization.matmul(x_raw, qw_h)
              NN.gated_group_mix(up, aux, g, reduce: other_reduce, round_intermediate: true)
            end

          {atol, _rtol} = tol_pair(type)
          assert max_abs_diff(ref, zero_gemv_ref) > atol * 5.0
          assert max_abs_diff(ref, other_reduce_ref) > atol * 5.0

          compiled =
            DarkFlameMaster.compile(
              fun,
              [Nx.to_template(x_raw), Nx.to_template(qw_h), Nx.to_template(aux)],
              device: :gpu,
              metal4_native: true
            )

          got = compiled.(to_gpu(x_raw), qw_g, to_gpu(aux))
          assert_allclose(got, ref, type)
          assert max_abs_diff(got, zero_gemv_ref) > atol * 5.0
        end
      end
    end

    @tag :gpu
    test "staged64 arbitrary N and Split-K W4 NAX partial + reduce match reference" do
      if metal4_enabled?() do
        {:ok, _} = GPU.context()
        staged_w4_ok? = Map.get(GPU.metal4_bridge_info(), :staged_w4_ok, false)

        # 1) Non-overflow single-pass staged64 arbitrary N (N % 4 in {2, 3}) + Split-K (split_k == 4,
        #    N % 4 in {0, 1, 2, 3}) across BF16 and F16
        for {type, sp_kid, part_kid, red_kid} <- [
              {{:bf, 16}, 91, 187, 189},
              {{:f, 16}, 93, 188, 191}
            ],
            {m, n, k, expect_splitk?} <- [
              {19, 258, 128, false},
              {19, 259, 128, false},
              {19, 258, 2112, true},
              {19, 258, 2048, true},
              {19, 259, 2048, true},
              {19, 260, 2048, true},
              {19, 1, 2048, true}
            ] do
          x_h = aperiodic_tensor({1, m, k}, type, 1300 + n + k, 0.25)
          w_dense = aperiodic_tensor({n, k}, type, 1301 + n + k, 0.2)
          res_h = aperiodic_tensor({1, m, n}, type, 1302 + n + k, 0.2)
          qw_h = Quantization.quantize(w_dense, bits: 4, group_size: 64, mode: :affine)

          qw_g =
            Quantization.new(
              to_gpu(qw_h.packed),
              to_gpu(qw_h.scales),
              to_gpu(qw_h.biases),
              bits: 4,
              group_size: 64,
              mode: :affine
            )

          {graph, _} =
            Dynamic.build_graph(
              fn xv, qwv -> Quantization.matmul(xv, qwv) end,
              [Nx.to_template(x_h), Nx.to_template(qw_h)],
              Dynamic.normalize_opts!(device: :gpu)
            )

          {:ok, plan_forced} = Metal4Plan.compile(graph, staged_w4_ok: true)
          {:ok, bin_forced, _} = Metal4Plan.encode(plan_forced, {})

          <<_hdr::binary-size(8), ncmd::unsigned-little-32, _pad::binary-size(12), cmds::binary>> =
            bin_forced

          cmd_entries =
            for <<kid::unsigned-little-16, _cmd_hdr::binary-size(38), _args::binary-size(336),
                  params::binary-size(128) <- cmds>> do
              {kid, params}
            end

          kids = Enum.map(cmd_entries, &elem(&1, 0))

          if expect_splitk? do
            assert ncmd == 2
            assert kids == [part_kid, red_kid]
            [{_, part_params}, {_, red_params}] = cmd_entries
            <<part_sk::unsigned-little-32>> = binary_part(part_params, 24, 4)
            <<red_sk::unsigned-little-32>> = binary_part(red_params, 4, 4)
            assert part_sk == 4
            assert red_sk == 4
          else
            assert ncmd == 1
            assert kids == [sp_kid]
          end

          if staged_w4_ok? do
            {:ok, plan_host} = Metal4Plan.compile(graph)
            {:ok, bin_host, _} = Metal4Plan.encode(plan_host, {})
            <<_::binary-size(24), cmds_host::binary>> = bin_host

            assert for(<<kid::unsigned-little-16, _::binary-size(502) <- cmds_host>>, do: kid) ==
                     kids
          end

          # Compare GPU staged64 / Split-K against independent host/CPU dequantize + dot reference
          ref_plain = Quantization.matmul(x_h, qw_h)
          {atol, _rtol} = tol_pair(type)
          max_abs_ref = ref_plain |> host_f32_list() |> Enum.map(&abs/1) |> Enum.max()
          assert max_abs_ref > atol * 10.0

          f_plain =
            DarkFlameMaster.jit(
              fn xv, qwv -> Quantization.matmul(xv, qwv) end,
              device: :gpu,
              metal4_native: true
            )

          f_res =
            DarkFlameMaster.compile(
              fn xv, qwv, rv -> Nx.add(Quantization.matmul(xv, qwv), rv) end,
              [Nx.to_template(x_h), Nx.to_template(qw_h), Nx.donatable(Nx.to_template(res_h))],
              device: :gpu,
              metal4_native: true
            )

          ref_res = Nx.add(ref_plain, res_h)
          got_plain = f_plain.(to_gpu(x_h), qw_g)
          got_res = f_res.(to_gpu(x_h), qw_g, Nx.donatable(to_gpu(res_h)))
          assert_allclose(got_plain, ref_plain, type)
          assert_allclose(got_res, ref_res, type)

          # Non-donated residual preserves original alias
          res_g = to_gpu(res_h)
          res_alias = Nx.reshape(res_g, {m * n})
          got_oop = f_res.(to_gpu(x_h), qw_g, Nx.donatable(res_g))
          assert_allclose(got_oop, ref_res, type)
          assert_allclose(res_alias, Nx.reshape(res_h, {m * n}), type)
        end

        # 2) Verify staged64 single-pass & Split-K (N=18 multi-col spanning 2 NAX col blocks,
        #    nibbles > 1 in BOTH qlo and qhi, all 4 K-partitions with split_k == 4) avoid F16/BF16
        #    dequant overflow before multiply via dfm_qmm_w4_k64_f32_fallback!
        #    GPU execution is gated on staged_w4_ok? (supported staged_w4_ok=false bridges route to
        #    generic NAX kids 16/22 without staged64 F32 fallback).
        n_ovf = 18
        k2048_parts = [{0, 0.03125}, {512, 0.0625}, {1024, 0.09375}, {1536, 0.125}]
        isolated_rows = [{5, 0, 0.125}, {6, 512, 0.1875}, {7, 1024, 0.25}, {8, 1536, 0.0625}]

        build_part_x_pair = fn k_dim, active_parts, dtype, lo_off, hi_off, lo_mult, hi_mult ->
          base =
            Enum.reduce(
              active_parts,
              Nx.broadcast(Nx.tensor(0.0, type: dtype, backend: Nx.BinaryBackend), {9, k_dim}),
              fn {k_pos, x_val}, acc ->
                rows = if k_dim == 2048, do: 5, else: 9

                acc
                |> Nx.put_slice(
                  [0, k_pos + lo_off],
                  Nx.broadcast(
                    Nx.tensor(x_val * lo_mult, type: dtype, backend: Nx.BinaryBackend),
                    {rows, 1}
                  )
                )
                |> Nx.put_slice(
                  [0, k_pos + hi_off],
                  Nx.broadcast(
                    Nx.tensor(x_val * hi_mult, type: dtype, backend: Nx.BinaryBackend),
                    {rows, 1}
                  )
                )
              end
            )

          if k_dim == 2048 do
            Enum.reduce(isolated_rows, base, fn {row_i, k_pos, x_val}, acc ->
              acc
              |> Nx.put_slice(
                [row_i, k_pos + lo_off],
                Nx.tensor([[x_val * lo_mult]], type: dtype, backend: Nx.BinaryBackend)
              )
              |> Nx.put_slice(
                [row_i, k_pos + hi_off],
                Nx.tensor([[x_val * hi_mult]], type: dtype, backend: Nx.BinaryBackend)
              )
            end)
          else
            base
          end
        end

        # 2a) F16 overflow across N=18 cols, multi-pass K=128 (it=0,1; more=true) & Split-K K=2048,
        #     hitting BOTH wi=0 and wi=3 (k+24..31), asymmetric qlo != qhi, non-constant per-group
        #     scale & bias (catching any hardcoded wi==0, it==0, or g==0 assumptions!).
        for {k_dim, expected_kids, active_parts, word_idx} <- [
              {64, [93], [{0, 0.125}], 0},
              {128, [93], [{0, 0.0625}, {64, 0.125}], 3},
              {2048, [188, 191], k2048_parts, 2}
            ] do
          k_w = div(k_dim, 8)
          k_g = div(k_dim, 64)
          lo_off = word_idx * 8 + 1
          hi_off = word_idx * 8 + 5
          x_f16 = build_part_x_pair.(k_dim, active_parts, :f16, lo_off, hi_off, 1.0, 1.0)

          w_f16 =
            Enum.with_index(active_parts)
            |> Enum.reduce(
              Nx.broadcast(Nx.tensor(0, type: :u32, backend: Nx.BinaryBackend), {n_ovf, k_w}),
              fn {{k_pos, _}, pi}, acc ->
                col_words =
                  for col <- 0..(n_ovf - 1) do
                    qlo = 3 + rem(col + pi, 5)
                    qhi = 11 + rem(col + pi * 2, 5)
                    Bitwise.bor(Bitwise.bsl(qlo, 4), Bitwise.bsl(qhi, 20))
                  end
                  |> Nx.tensor(type: :u32, backend: Nx.BinaryBackend)
                  |> Nx.reshape({n_ovf, 1})

                Nx.put_slice(acc, [0, div(k_pos, 8) + word_idx], col_words)
              end
            )

          s_f16 =
            for col <- 0..(n_ovf - 1), g <- 0..(k_g - 1) do
              8192.0 + 1024.0 * rem(col + g, 3)
            end
            |> Nx.tensor(type: :f16, backend: Nx.BinaryBackend)
            |> Nx.reshape({n_ovf, k_g})

          b_f16 =
            for col <- 0..(n_ovf - 1), g <- 0..(k_g - 1) do
              2048.0 + 512.0 * rem(col + g * 2, 4)
            end
            |> Nx.tensor(type: :f16, backend: Nx.BinaryBackend)
            |> Nx.reshape({n_ovf, k_g})

          qw_f16 = Quantization.new(w_f16, s_f16, b_f16, bits: 4, group_size: 64, mode: :affine)
          ref_f16 = Quantization.matmul(x_f16, qw_f16)
          ref_f16_vals = host_f32_list(ref_f16)
          assert length(ref_f16_vals) == 9 * n_ovf
          assert Enum.all?(ref_f16_vals, &(is_float(&1) and abs(&1) < 65_504.0))

          # Saturating F16 dequant (clamping w to 65504) must diverge from exact F32 on EVERY element!
          w_f16_sat =
            Quantization.dequantize(qw_f16)
            |> Nx.as_type(:f32)
            |> Nx.clip(-65_504.0, 65_504.0)

          sat_f16_vals =
            Nx.dot(Nx.as_type(x_f16, :f32), [1], w_f16_sat, [1]) |> host_f32_list()

          assert Enum.zip(ref_f16_vals, sat_f16_vals)
                 |> Enum.all?(fn {r, s} -> abs(r - s) > 0.12 * abs(r) end)

          {g_ovf, _} =
            Dynamic.build_graph(
              fn xv, qwv -> Quantization.matmul(xv, qwv) end,
              [Nx.to_template(x_f16), Nx.to_template(qw_f16)],
              Dynamic.normalize_opts!(device: :gpu)
            )

          {:ok, p_ovf} = Metal4Plan.compile(g_ovf, staged_w4_ok: true)
          {:ok, bin_ovf, _} = Metal4Plan.encode(p_ovf, {})
          <<_::binary-size(24), cmds_ovf::binary>> = bin_ovf

          assert for(<<kid::unsigned-little-16, _::binary-size(502) <- cmds_ovf>>, do: kid) ==
                   expected_kids

          if staged_w4_ok? do
            {:ok, p_ovf_h} = Metal4Plan.compile(g_ovf)
            {:ok, bin_ovf_h, _} = Metal4Plan.encode(p_ovf_h, {})
            <<_::binary-size(24), cmds_ovf_h::binary>> = bin_ovf_h

            assert for(<<kid::unsigned-little-16, _::binary-size(502) <- cmds_ovf_h>>, do: kid) ==
                     expected_kids

            c_ovf =
              DarkFlameMaster.compile(
                fn xv, qwv -> Quantization.matmul(xv, qwv) end,
                [Nx.to_template(x_f16), Nx.to_template(qw_f16)],
                device: :gpu,
                metal4_native: true
              )

            qw_f16_g =
              Quantization.new(to_gpu(w_f16), to_gpu(s_f16), to_gpu(b_f16),
                bits: 4,
                group_size: 64,
                mode: :affine
              )

            got_f16 = c_ovf.(to_gpu(x_f16), qw_f16_g)
            assert_allclose(got_f16, ref_f16, {:f, 16})
          end
        end

        # 2b) BF16 staged64 single-pass (K=64, wi=0), multi-pass (K=128, it=0,1, wi=2, more=true),
        #     and Split-K (K=2048, wi=3) across N=18 cols and ALL 4 K-partitions with asymmetric
        #     qlo != qhi, BOTH strictly in (BF16_MAX, FLT_MAX), and group+column-varying scales/biases:
        #     even g: bias = 0x7F78 (248*2^120); even col sc=0x7B02 q=(14,15), odd col sc=0x7B63 q=(8,9)
        #     odd  g: bias = 0x7F74 (244*2^120); even col sc=0x7B4C q=(14,15), odd col sc=0x7B6B q=(12,13)
        #     With exact normal BF16 x[k+0]=x[k+4]=-s*255*2^-127 and x[k+1]=x[k+5]=+s*bi_m*2^-127:
        #       saturating BF16 clamp = EXACT 0.0 on EVERY element (100% wrong >> BF16 atol 0.016!)
        #       exact F32 dequant     >= 0.35 on EVERY element (100% distinct across cols/groups/rows!)
        #       dropped bias          > 12x wrong on EVERY element!
        bf16_sc_e0 = Nx.from_binary(<<0x02, 0x7B>>, :bf16) |> Nx.reshape({})
        bf16_sc_o0 = Nx.from_binary(<<0x63, 0x7B>>, :bf16) |> Nx.reshape({})
        bf16_sc_e1 = Nx.from_binary(<<0x4C, 0x7B>>, :bf16) |> Nx.reshape({})
        bf16_sc_o1 = Nx.from_binary(<<0x6B, 0x7B>>, :bf16) |> Nx.reshape({})
        bf16_bi_e = Nx.from_binary(<<0x78, 0x7F>>, :bf16) |> Nx.reshape({})
        bf16_bi_o = Nx.from_binary(<<0x74, 0x7F>>, :bf16) |> Nx.reshape({})
        isolated_bf_rows = [{5, 0, 0.25}, {6, 576, 0.5}, {7, 1024, 1.0}, {8, 1600, 2.0}]

        for {k_dim, expected_kids, active_parts, word_idx} <- [
              {64, [91], [{0, 1.0}], 0},
              {128, [91], [{0, 0.5}, {64, 1.0}], 2},
              {2048, [187, 189], [{0, 0.5}, {576, 1.0}, {1024, 2.0}, {1600, 4.0}], 3}
            ] do
          k_w = div(k_dim, 8)
          k_g = div(k_dim, 64)
          base_scale = :math.pow(2.0, -127)
          w_base = word_idx * 8

          x_bf_base =
            Enum.reduce(
              active_parts,
              Nx.broadcast(Nx.tensor(0.0, type: :bf16, backend: Nx.BinaryBackend), {9, k_dim}),
              fn {k_pos, x_val}, acc ->
                rows = if k_dim == 2048, do: 5, else: 9
                bi_m = if rem(div(k_pos, 64), 2) == 0, do: 248.0, else: 244.0

                acc
                |> Nx.put_slice(
                  [0, k_pos + w_base + 0],
                  Nx.broadcast(
                    Nx.tensor(-x_val * 255.0 * base_scale,
                      type: :bf16,
                      backend: Nx.BinaryBackend
                    ),
                    {rows, 1}
                  )
                )
                |> Nx.put_slice(
                  [0, k_pos + w_base + 1],
                  Nx.broadcast(
                    Nx.tensor(x_val * bi_m * base_scale, type: :bf16, backend: Nx.BinaryBackend),
                    {rows, 1}
                  )
                )
                |> Nx.put_slice(
                  [0, k_pos + w_base + 4],
                  Nx.broadcast(
                    Nx.tensor(-x_val * 255.0 * base_scale,
                      type: :bf16,
                      backend: Nx.BinaryBackend
                    ),
                    {rows, 1}
                  )
                )
                |> Nx.put_slice(
                  [0, k_pos + w_base + 5],
                  Nx.broadcast(
                    Nx.tensor(x_val * bi_m * base_scale, type: :bf16, backend: Nx.BinaryBackend),
                    {rows, 1}
                  )
                )
              end
            )

          x_bf =
            if k_dim == 2048 do
              Enum.reduce(isolated_bf_rows, x_bf_base, fn {row_i, k_pos, x_val}, acc ->
                bi_m = if rem(div(k_pos, 64), 2) == 0, do: 248.0, else: 244.0

                acc
                |> Nx.put_slice(
                  [row_i, k_pos + w_base + 0],
                  Nx.tensor([[-x_val * 255.0 * base_scale]],
                    type: :bf16,
                    backend: Nx.BinaryBackend
                  )
                )
                |> Nx.put_slice(
                  [row_i, k_pos + w_base + 1],
                  Nx.tensor([[x_val * bi_m * base_scale]], type: :bf16, backend: Nx.BinaryBackend)
                )
                |> Nx.put_slice(
                  [row_i, k_pos + w_base + 4],
                  Nx.tensor([[-x_val * 255.0 * base_scale]],
                    type: :bf16,
                    backend: Nx.BinaryBackend
                  )
                )
                |> Nx.put_slice(
                  [row_i, k_pos + w_base + 5],
                  Nx.tensor([[x_val * bi_m * base_scale]], type: :bf16, backend: Nx.BinaryBackend)
                )
              end)
            else
              x_bf_base
            end

          w_bf =
            Enum.reduce(
              active_parts,
              Nx.broadcast(Nx.tensor(0, type: :u32, backend: Nx.BinaryBackend), {n_ovf, k_w}),
              fn {k_pos, _}, acc ->
                g = div(k_pos, 64)

                col_words =
                  for col <- 0..(n_ovf - 1) do
                    # Asymmetric qlo != qhi, BOTH strictly in (BF16_MAX, FLT_MAX)
                    {qlo_act, qhi_act} =
                      case {rem(g, 2), rem(col, 2)} do
                        {0, 0} -> {14, 15}
                        {0, 1} -> {8, 9}
                        {1, 0} -> {14, 15}
                        {1, 1} -> {12, 13}
                      end

                    extra_nibble = 2 + rem(col + g, 6)

                    Bitwise.bor(
                      Bitwise.bsl(qlo_act, 4),
                      Bitwise.bor(Bitwise.bsl(extra_nibble, 8), Bitwise.bsl(qhi_act, 20))
                    )
                  end
                  |> Nx.tensor(type: :u32, backend: Nx.BinaryBackend)
                  |> Nx.reshape({n_ovf, 1})

                Nx.put_slice(acc, [0, div(k_pos, 8) + word_idx], col_words)
              end
            )

          s_bf =
            for col <- 0..(n_ovf - 1) do
              for g <- 0..(k_g - 1) do
                case {rem(g, 2), rem(col, 2)} do
                  {0, 0} -> bf16_sc_e0
                  {0, 1} -> bf16_sc_o0
                  {1, 0} -> bf16_sc_e1
                  {1, 1} -> bf16_sc_o1
                end
              end
              |> Nx.stack()
            end
            |> Nx.stack()

          b_bf =
            for _col <- 0..(n_ovf - 1) do
              for g <- 0..(k_g - 1) do
                if rem(g, 2) == 0, do: bf16_bi_e, else: bf16_bi_o
              end
              |> Nx.stack()
            end
            |> Nx.stack()

          qw_bf = Quantization.new(w_bf, s_bf, b_bf, bits: 4, group_size: 64, mode: :affine)

          qw_bf_nobias =
            Quantization.new(
              w_bf,
              s_bf,
              Nx.broadcast(Nx.tensor(0.0, type: :bf16, backend: Nx.BinaryBackend), {n_ovf, k_g}),
              bits: 4,
              group_size: 64,
              mode: :affine
            )

          {g_bf, _} =
            Dynamic.build_graph(
              fn xv, qwv -> Quantization.matmul(xv, qwv) end,
              [Nx.to_template(x_bf), Nx.to_template(qw_bf)],
              Dynamic.normalize_opts!(device: :gpu)
            )

          {:ok, p_bf} = Metal4Plan.compile(g_bf, staged_w4_ok: true)
          {:ok, bin_bf, _} = Metal4Plan.encode(p_bf, {})
          <<_::binary-size(24), cmds_bf::binary>> = bin_bf

          assert for(<<kid::unsigned-little-16, _::binary-size(502) <- cmds_bf>>, do: kid) ==
                   expected_kids

          ref_bf = Quantization.matmul(x_bf, qw_bf)
          ref_bf_nobias = Quantization.matmul(x_bf, qw_bf_nobias)
          ref_bf_vals = host_f32_list(ref_bf)
          nobias_vals = host_f32_list(ref_bf_nobias)
          assert length(ref_bf_vals) == 9 * n_ovf
          assert length(Enum.uniq(ref_bf_vals)) >= if(k_dim == 2048, do: 10, else: 2)

          # Saturating BF16 dequant (clamping to BF16_MAX) yields exact 0.0 on EVERY element,
          # while exact F32 yields >= 0.35 (> 20 * BF16 atol) on EVERY element!
          assert Enum.all?(ref_bf_vals, &(is_float(&1) and &1 >= 0.35))

          assert Enum.zip(ref_bf_vals, nobias_vals)
                 |> Enum.all?(fn {r, nb} -> abs(nb - r) > 10.0 * abs(r) end)

          if staged_w4_ok? do
            {:ok, p_bf_h} = Metal4Plan.compile(g_bf)
            {:ok, bin_bf_h, _} = Metal4Plan.encode(p_bf_h, {})
            <<_::binary-size(24), cmds_bf_h::binary>> = bin_bf_h

            assert for(<<kid::unsigned-little-16, _::binary-size(502) <- cmds_bf_h>>, do: kid) ==
                     expected_kids

            c_bf =
              DarkFlameMaster.compile(
                fn xv, qwv -> Quantization.matmul(xv, qwv) end,
                [Nx.to_template(x_bf), Nx.to_template(qw_bf)],
                device: :gpu,
                metal4_native: true
              )

            qw_bf_g =
              Quantization.new(to_gpu(w_bf), to_gpu(s_bf), to_gpu(b_bf),
                bits: 4,
                group_size: 64,
                mode: :affine
              )

            got_bf = c_bf.(to_gpu(x_bf), qw_bf_g)
            got_bf_vals = host_f32_list(got_bf)
            assert Enum.all?(got_bf_vals, &(is_float(&1) and &1 >= 0.35))
            assert_allclose(got_bf, ref_bf, {:bf, 16})

            # Check EVERY element (not hd() only) against saturating BF16 (0.0) and dropped bias!
            assert Enum.zip(got_bf_vals, nobias_vals)
                   |> Enum.all?(fn {g, nb} -> abs(nb - g) > 10.0 * abs(g) end)
          end
        end

        # Verify Dk=128 coalesced float4 gated_delta fast path with normalize_qk: true matches
        # CPU reference AND masked scalar path bitwise across T=1 (120), multi-step T=2 & T=3
        # (unmasked 1<T<4 fast loop on kid 120), AND T=9 prefill (kid 123).
        for {seq_t, expected_kid} <- [{1, 120}, {2, 120}, {3, 120}, {9, 123}] do
          q128 = aperiodic_tensor({2, seq_t, 2, 128}, {:bf, 16}, 1350 + seq_t, 0.35)
          k128 = aperiodic_tensor({2, seq_t, 2, 128}, {:bf, 16}, 1351 + seq_t, 0.35)
          v128 = aperiodic_tensor({2, seq_t, 4, 128}, {:bf, 16}, 1352 + seq_t, 0.5)

          a128 =
            aperiodic_tensor({2, seq_t, 4}, {:bf, 16}, 1353 + seq_t, 0.4)
            |> Nx.add(Nx.tensor(1.5, type: :bf16, backend: Nx.BinaryBackend))

          b128 = aperiodic_tensor({2, seq_t, 4}, {:bf, 16}, 1354 + seq_t, 0.4)
          alog = aperiodic_tensor({4}, {:f, 32}, 1355 + seq_t, 0.3) |> Nx.subtract(0.3)

          dtb =
            aperiodic_tensor({4}, {:bf, 16}, 1356 + seq_t, 0.4)
            |> Nx.subtract(Nx.tensor(2.5, type: :bf16, backend: Nx.BinaryBackend))

          st128 = aperiodic_tensor({2, 4, 128, 128}, {:f, 32}, 1357 + seq_t, 2.0)
          ones_mask = Nx.broadcast(Nx.tensor(1, type: :u8), {2, seq_t})

          fast_fn = fn qv, kv, vv, av, bv, al, dt, s ->
            Recurrence.gated_delta_from_ab(qv, kv, vv, av, bv, al, dt, s,
              normalize_qk: true,
              eps: 1.0e-6
            )
          end

          {ref_fast_o, ref_fast_s} = fast_fn.(q128, k128, v128, a128, b128, alog, dtb, st128)
          dtb_zero = Nx.broadcast(Nx.tensor(0.0, type: :bf16, backend: Nx.BinaryBackend), {4})

          {ref_nodt_o, ref_nodt_s} =
            fast_fn.(q128, k128, v128, a128, b128, alog, dtb_zero, st128)

          {bf_atol_f, _} = tol_pair({:bf, 16})
          assert max_abs_diff(ref_fast_o, ref_nodt_o) > bf_atol_f * 5.0
          assert max_abs_diff(ref_fast_s, ref_nodt_s) > 0.05

          assert max_abs_diff(
                   Nx.slice_along_axis(ref_fast_o, 0, 1, axis: 0),
                   Nx.slice_along_axis(ref_fast_o, 1, 1, axis: 0)
                 ) > bf_atol_f * 5.0

          {gd_graph, _} =
            Dynamic.build_graph(
              fast_fn,
              Enum.map([q128, k128, v128, a128, b128, alog, dtb, st128], &Nx.to_template/1),
              Dynamic.normalize_opts!(device: :gpu)
            )

          {:ok, gd_plan} = Metal4Plan.compile(gd_graph)
          {:ok, gd_bin, _} = Metal4Plan.encode(gd_plan, {})
          <<_hdr::binary-size(24), gd_cmds::binary>> = gd_bin
          gd_kids = for <<kid::unsigned-little-16, _::binary-size(502) <- gd_cmds>>, do: kid
          assert expected_kid in gd_kids

          f_fast = DarkFlameMaster.jit(fast_fn, device: :gpu, metal4_native: true)

          f_scalar =
            DarkFlameMaster.jit(
              fn qv, kv, vv, av, bv, al, dt, s, m ->
                Recurrence.gated_delta_from_ab(qv, kv, vv, av, bv, al, dt, s,
                  normalize_qk: true,
                  eps: 1.0e-6,
                  mask: m
                )
              end,
              device: :gpu,
              metal4_native: true
            )

          {o_fast, s_fast} =
            f_fast.(
              to_gpu(q128),
              to_gpu(k128),
              to_gpu(v128),
              to_gpu(a128),
              to_gpu(b128),
              to_gpu(alog),
              to_gpu(dtb),
              to_gpu(st128)
            )

          {o_sc, s_sc} =
            f_scalar.(
              to_gpu(q128),
              to_gpu(k128),
              to_gpu(v128),
              to_gpu(a128),
              to_gpu(b128),
              to_gpu(alog),
              to_gpu(dtb),
              to_gpu(st128),
              to_gpu(ones_mask)
            )

          assert_allclose(o_fast, ref_fast_o, {:bf, 16})
          assert max_abs_diff(s_fast, ref_fast_s) <= 1.0e-2

          assert Nx.to_binary(Nx.backend_copy(o_fast, Nx.BinaryBackend)) ==
                   Nx.to_binary(Nx.backend_copy(o_sc, Nx.BinaryBackend))

          assert Nx.to_binary(Nx.backend_copy(s_fast, Nx.BinaryBackend)) ==
                   Nx.to_binary(Nx.backend_copy(s_sc, Nx.BinaryBackend))
        end
      end
    end

    @tag :gpu
    test "gated_delta_from_ab decay stays finite and accurate under extreme a_log and softplus magnitudes" do
      exp_neg1 = :math.exp(-1.0)

      # Include non-zero dt_bias AND a_log + u != 0 cases across F16/BF16/F32
      cases = [
        {{:f, 16}, 20.0, -19.0, -1.5, :compute_neg_u},
        {{:f, 16}, 37.0, -35.0, -2.5, :compute_neg_u},
        {{:bf, 16}, 120.0, -119.0, -2.0, :compute_neg_u},
        {{:f, 32}, 120.0, -121.0, 0.5, :compute_neg_u},
        {{:f, 16}, 20.0, -18.5, -1.5, exp_neg1},
        {{:f, 16}, -20.0, 18.5, 1.5, 1.0},
        {{:bf, 16}, -120.0, 118.0, 2.0, 1.0},
        {{:f, 32}, -81.0, 1.0e35, 0.0, :compute_from_a},
        {{:bf, 16}, -85.0, 1.0e37, 0.0, :compute_from_a}
      ]

      for {dtype, alog_val, a_val, dt_val, exp_g_spec} <- cases, seq_t <- [1, 4] do
        q =
          Nx.broadcast(Nx.tensor(0.0, type: dtype, backend: Nx.BinaryBackend), {1, seq_t, 1, 32})

        k =
          Nx.broadcast(Nx.tensor(0.0, type: dtype, backend: Nx.BinaryBackend), {1, seq_t, 1, 32})

        v =
          Nx.broadcast(Nx.tensor(0.0, type: dtype, backend: Nx.BinaryBackend), {1, seq_t, 1, 32})

        a = Nx.broadcast(Nx.tensor(a_val, type: dtype, backend: Nx.BinaryBackend), {1, seq_t, 1})
        b = Nx.broadcast(Nx.tensor(-10.0, type: dtype, backend: Nx.BinaryBackend), {1, seq_t, 1})
        alog = Nx.tensor([alog_val], type: :f32, backend: Nx.BinaryBackend)
        dtb = Nx.tensor([dt_val], type: dtype, backend: Nx.BinaryBackend)
        st = Nx.broadcast(Nx.tensor(1.0, type: :f32, backend: Nx.BinaryBackend), {1, 1, 32, 32})

        fun = fn qv, kv, vv, av, bv, al, dt, s ->
          Recurrence.gated_delta_from_ab(qv, kv, vv, av, bv, al, dt, s, normalize_qk: false)
        end

        exp_g =
          case exp_g_spec do
            :compute_from_a ->
              actual_a = hd(host_f32_list(a))
              :math.exp(-:math.exp(alog_val + :math.log(actual_a)))

            :compute_neg_u ->
              actual_u = hd(host_f32_list(a)) + hd(host_f32_list(dtb))
              :math.exp(-:math.exp(alog_val + actual_u))

            val ->
              val
          end

        expected_state = :math.pow(exp_g, seq_t)

        {_o_ref, s_ref} = fun.(q, k, v, a, b, alog, dtb, st)

        assert Enum.all?(
                 host_f32_list(s_ref),
                 &(is_float(&1) and abs(&1 - expected_state) < 1.0e-3)
               )

        if exp_g_spec == :compute_neg_u do
          dtb_zero = Nx.tensor([0.0], type: dtype, backend: Nx.BinaryBackend)
          {_o_nodt, s_nodt} = fun.(q, k, v, a, b, alog, dtb_zero, st)
          assert max_abs_diff(s_ref, s_nodt) > 0.08
        end

        if metal4_enabled?() do
          c_gpu =
            DarkFlameMaster.compile(
              fun,
              Enum.map([q, k, v, a, b, alog, dtb, st], &Nx.to_template/1),
              device: :gpu,
              metal4_native: true
            )

          {_o_g, s_g} =
            c_gpu.(
              to_gpu(q),
              to_gpu(k),
              to_gpu(v),
              to_gpu(a),
              to_gpu(b),
              to_gpu(alog),
              to_gpu(dtb),
              to_gpu(st)
            )

          assert Enum.all?(
                   host_f32_list(s_g),
                   &(is_float(&1) and abs(&1 - expected_state) < 1.0e-3)
                 )
        end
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

      tmpls = [
        DarkFlameMaster.dyn({2, :t, 8}, :f32),
        Nx.to_template(w),
        Nx.to_template(st),
        Nx.to_template(bias),
        DarkFlameMaster.dyn({2, :t}, :u8)
      ]

      # seq_t = 4 and 7 exercise full 3-row ring wrap (>= 5 active tokens at seq_t = 7)
      masks_by_t = %{
        1 => [[1], [0]],
        4 => [[1, 1, 0, 1], [1, 1, 1, 1]],
        7 => [[1, 1, 0, 1, 1, 1, 1], [1, 0, 1, 1, 1, 0, 1]]
      }

      c_cpu = DarkFlameMaster.compile(fun, tmpls, device: :cpu)

      for seq_t <- [1, 4, 7] do
        x = aperiodic_tensor({2, seq_t, 8}, {:f, 32}, 1460 + seq_t, 0.5)
        mask = Nx.tensor(Map.fetch!(masks_by_t, seq_t), type: :u8)

        {y_ref, s_ref} = fun.(x, w, st, bias, mask)
        {y_cpu, s_cpu} = c_cpu.(x, w, st, bias, mask)
        assert_allclose(y_cpu, y_ref, {:f, 32})
        assert_allclose(s_cpu, s_ref, {:f, 32})
      end

      if metal4_enabled?() do
        c_auto = DarkFlameMaster.compile(fun, tmpls, device: :gpu, metal4_native: :auto)

        for seq_t <- [1, 4, 7] do
          x = aperiodic_tensor({2, seq_t, 8}, {:f, 32}, 1470 + seq_t, 0.5)
          mask = Nx.tensor(Map.fetch!(masks_by_t, seq_t), type: :u8)

          {y_ref, s_ref} = fun.(x, w, st, bias, mask)
          i_c0 = GPU.metal4_bridge_info()
          {y_gpu, s_gpu} = c_auto.(to_gpu(x), to_gpu(w), to_gpu(st), to_gpu(bias), to_gpu(mask))
          i_c1 = GPU.metal4_bridge_info()
          assert i_c1.dispatch_count > i_c0.dispatch_count
          assert Map.get(i_c1, :fallback_count, 0) == Map.get(i_c0, :fallback_count, 0)
          assert_allclose(y_gpu, y_ref, {:f, 32})
          assert_allclose(s_gpu, s_ref, {:f, 32})
        end
      end
    end
  end

  describe "CPU and fallback parity for quantized embedding gather and gated group ops" do
    test "NN.gated_group_mix and NN.broadcast_gated_add work on CPU fallback path" do
      w = deterministic_tensor({1, 3, 4 * 32}, {:bf, 16}, 1401, 0.4)
      x = deterministic_tensor({1, 3, 4 * 32}, {:bf, 16}, 1402, 0.4)
      src = deterministic_tensor({1, 3, 32}, {:bf, 16}, 1403, 0.4)
      sc = deterministic_tensor({1, 3, 12}, {:bf, 16}, 1404, 0.4)

      ref_gm = NN.gated_group_mix(w, x, 4, reduce: :mean, round_intermediate: true)

      f_gm_cpu =
        DarkFlameMaster.jit(
          fn wv, xv -> NN.gated_group_mix(wv, xv, 4, reduce: :mean, round_intermediate: true) end,
          device: :cpu
        )

      assert_allclose(f_gm_cpu.(w, x), ref_gm, {:bf, 16})

      ref_bga =
        NN.broadcast_gated_add(x, src, sc, 4,
          offset: 8,
          activation: :sigmoid_scale,
          scale_div: 4.0,
          scale_mul: 2.0,
          round_act: true
        )

      f_bga_cpu =
        DarkFlameMaster.jit(
          fn bv, sv, scv ->
            NN.broadcast_gated_add(bv, sv, scv, 4,
              offset: 8,
              activation: :sigmoid_scale,
              scale_div: 4.0,
              scale_mul: 2.0,
              round_act: true
            )
          end,
          device: :cpu
        )

      assert_allclose(f_bga_cpu.(x, src, sc), ref_bga, {:bf, 16})
    end

    test "Quantization.gather_rows and gather_paired_tables work on CPU and fallback paths" do
      w0 = deterministic_tensor({9, 128}, :bf16, 1001, 0.4)
      w1 = deterministic_tensor({11, 128}, :bf16, 1002, 0.4)
      qw0 = Quantization.quantize(w0, bits: 4, group_size: 64, mode: :affine)
      qw1 = Quantization.quantize(w1, bits: 4, group_size: 64, mode: :affine)
      arena = Quantization.pack_table_arena([qw0, qw1])

      ids_single = Nx.tensor([0, 8, -2, 99], type: :s32)
      ref_single = Quantization.gather_rows(qw0, ids_single, zero_oob: false)

      f_cpu =
        DarkFlameMaster.jit(
          fn qw, ids -> Quantization.gather_rows(qw, ids, zero_oob: false) end,
          device: :cpu
        )

      assert_allclose(f_cpu.(qw0, ids_single), ref_single, {:bf, 16})

      ids_pair = Nx.tensor([[0, 10], [-1, 50]], type: :s32)

      ref_pair =
        Quantization.gather_paired_tables([arena], [9, 11], ids_pair,
          dim: 128,
          type: :bf16,
          group_size: 64,
          mode: :affine,
          zero_oob: true
        )

      f_pair_cpu =
        DarkFlameMaster.jit(
          fn a0, ids ->
            Quantization.gather_paired_tables([a0], [9, 11], ids,
              dim: 128,
              type: :bf16,
              group_size: 64,
              mode: :affine,
              zero_oob: true
            )
          end,
          device: :cpu
        )

      assert_allclose(f_pair_cpu.(arena, ids_pair), ref_pair, {:bf, 16})
    end
  end
end
