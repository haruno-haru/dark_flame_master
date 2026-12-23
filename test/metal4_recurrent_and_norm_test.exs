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
    if System.get_env("DFM_REQUIRE_METAL4") == "1" do
      {:ok, _} = GPU.context()
      info = GPU.metal4_bridge_info()
      assert info.compiled == true and info.available == true and info.enabled == true
      assert info.context_ready == true
      true
    else
      Metal4Plan.bridge_enabled?()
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
              {3, 16, :silu, false}
            ] do
          b = 2
          c = 64
          k = 4
          s_rows = (k - 1) * dil

          x_h = deterministic_tensor({b, t_len, c}, type, 100 + t_len + dil, 1.2)
          w_shape = if use_3d_w?, do: {c, k, 1}, else: {c, k}

          w_h =
            deterministic_tensor(w_shape, type, 200 + dil, 0.35)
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

          st_h = Nx.add(deterministic_tensor({b, s_rows, c}, type, 300 + dil, 0.5), row_sign)
          bias_h = deterministic_tensor({c}, type, 400 + dil, 0.2)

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

        # Masked conv1d (both S <= 16 ring path and S > 16 direct state path)
        for {k, dil} <- [{4, 1}, {4, 3}, {4, 6}] do
          b = 2
          t_len = 8
          c = 32
          s_rows = (k - 1) * dil
          x_h = deterministic_tensor({b, t_len, c}, {:bf, 16}, 500 + dil, 1.2)

          w_h =
            deterministic_tensor({c, k}, {:bf, 16}, 510 + dil, 0.35)
            |> Nx.add(Nx.tensor(0.65, type: :bf16, backend: Nx.BinaryBackend))

          # Alternating row signs (+1.5 / -1.5) ensure both oldest-state zeroing and dilation
          # mismatch produce large (> 5 * atol) output deltas on BF16 masked conv1d.
          m_row_sign =
            for r <- 0..(s_rows - 1) do
              if rem(r, 2) == 0, do: 1.5, else: -1.5
            end
            |> Nx.tensor(type: :bf16, backend: Nx.BinaryBackend)
            |> Nx.reshape({1, s_rows, 1})
            |> Nx.broadcast({b, s_rows, c})

          st_h =
            Nx.add(deterministic_tensor({b, s_rows, c}, {:bf, 16}, 520 + dil, 0.5), m_row_sign)

          mask_h =
            Nx.tensor([[1, 0, 1, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1, 1]],
              type: :u8,
              backend: Nx.BinaryBackend
            )

          fun = fn a, w, s, m ->
            NN.causal_depthwise_conv1d(a, w, s, dilation: dil, activation: :silu, mask: m)
          end

          {ref_y, ref_st} = fun.(x_h, w_h, st_h, mask_h)

          # Sensitivity checks: unshifted state, zeroed oldest state row, and wrong dilation MUST exceed atol
          {bf_atol, _} = tol_pair({:bf, 16})
          assert max_abs_diff(ref_st, st_h) > bf_atol * 10.0

          st_no_oldest =
            Nx.put_slice(
              st_h,
              [0, 0, 0],
              Nx.broadcast(Nx.tensor(0.0, type: :bf16, backend: Nx.BinaryBackend), {b, 1, c})
            )

          {ref_y_no_oldest, _} = fun.(x_h, w_h, st_no_oldest, mask_h)
          assert max_abs_diff(ref_y_no_oldest, ref_y) > bf_atol * 5.0

          if dil > 1 do
            bad_dil = dil - 1
            st_bad_dil = Nx.slice(st_h, [0, 0, 0], [b, (k - 1) * bad_dil, c])

            {ref_y_bad_dil, _} =
              NN.causal_depthwise_conv1d(x_h, w_h, st_bad_dil,
                dilation: bad_dil,
                activation: :silu,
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
                Nx.to_template(mask_h)
              ],
              device: :gpu,
              metal4_native: true
            )

          {y_g, st_g} =
            compiled.(to_gpu(x_h), to_gpu(w_h), Nx.donatable(to_gpu(st_h)), to_gpu(mask_h))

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

          out1 = c_grp.(Nx.donatable(to_gpu(x1)), to_gpu(w1))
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

            out2 = c_gate.(Nx.donatable(to_gpu(x2)), to_gpu(w2), to_gpu(z2))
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
        # 1. Packed path (Dk=128, Dv=128, Hk=2, Hv=4, bf16/f16/f32) - direct g/beta + donated & refused state
        for type <- [{:bf, 16}, {:f, 16}, {:f, 32}], t_len <- [1, 16] do
          b = 1
          hk = 2
          hv = 4
          dk = 128
          dv = 128

          q_h = deterministic_tensor({b, t_len, hk, dk}, type, 801 + t_len, 0.2)
          k_h = deterministic_tensor({b, t_len, hk, dk}, type, 802 + t_len, 0.2)
          v_h = deterministic_tensor({b, t_len, hv, dv}, type, 803 + t_len, 0.3)

          g_h =
            deterministic_tensor({b, t_len, hv}, {:f, 32}, 804 + t_len, 0.4)
            |> Nx.add(0.5)

          beta_h =
            deterministic_tensor({b, t_len, hv}, type, 805 + t_len, 0.3)
            |> Nx.add(Nx.tensor(0.5, type: type))

          st_h = deterministic_tensor({b, hv, dv, dk}, {:f, 32}, 806 + t_len, 0.1)

          fun = fn q, k, v, g, beta, st ->
            Recurrence.gated_delta(q, k, v, g, beta, st)
          end

          {ref_y, ref_st} = fun.(q_h, k_h, v_h, g_h, beta_h, st_h)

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

          # Donated state -> 1 dispatch (0 COPY_BYTES)
          info0 = GPU.metal4_bridge_info()
          {y_g, st_g} = compiled.(q_g, k_g, v_g, g_g, beta_g, Nx.donatable(to_gpu(st_h)))
          info1 = GPU.metal4_bridge_info()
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

        # 2. Fused from_ab + normalize_qk on packed path (Dk=128, Dv=128, Hk=2, Hv=4, bf16)
        q_raw = deterministic_tensor({1, 8, 2, 128}, {:bf, 16}, 820, 0.5)
        k_raw = deterministic_tensor({1, 8, 2, 128}, {:bf, 16}, 821, 0.5)
        v_ab = deterministic_tensor({1, 8, 4, 128}, {:bf, 16}, 822, 0.5)
        a_ab = deterministic_tensor({1, 8, 4}, {:bf, 16}, 823, 0.8)
        b_ab = deterministic_tensor({1, 8, 4}, {:bf, 16}, 824, 0.8)
        alog_ab = deterministic_tensor({4}, {:bf, 16}, 825, 0.4)
        dt_ab = deterministic_tensor({4}, {:bf, 16}, 826, 0.4)
        st_ab = deterministic_tensor({1, 4, 128, 128}, {:f, 32}, 827, 0.1)

        ab_fun = fn q, k, v, a, b_in, alog, dt, st ->
          Recurrence.gated_delta_from_ab(q, k, v, a, b_in, alog, dt, st,
            normalize_qk: true,
            eps: 1.0e-6
          )
        end

        {ab_ref_y, ab_ref_st} = ab_fun.(q_raw, k_raw, v_ab, a_ab, b_ab, alog_ab, dt_ab, st_ab)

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
        assert max_abs_diff(ab_st_g, ab_ref_st) <= 2.0e-3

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
          zero_step = Nx.broadcast(Nx.tensor(0.0, type: :f32, backend: Nx.BinaryBackend), {1, 1, 4, 37})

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

        # Metal 4 negative softplus precision (a=-20, dt_bias=0, a_log=20 -> decay exp(-1)) & NaN preservation
        q_sp = Nx.broadcast(Nx.tensor(0.0, type: :f32, backend: Nx.BinaryBackend), {1, 1, 1, 32})
        v_sp = Nx.broadcast(Nx.tensor(0.0, type: :f32, backend: Nx.BinaryBackend), {1, 1, 1, 4})
        a_neg = Nx.tensor([[[-20.0]]], type: :f32, backend: Nx.BinaryBackend)
        b_zero = Nx.tensor([[[0.0]]], type: :f32, backend: Nx.BinaryBackend)
        alog_20 = Nx.tensor([20.0], type: :f32, backend: Nx.BinaryBackend)
        dt_zero = Nx.tensor([0.0], type: :f32, backend: Nx.BinaryBackend)

        st_ones =
          Nx.broadcast(Nx.tensor(1.0, type: :f32, backend: Nx.BinaryBackend), {1, 1, 4, 32})

        sp_fn =
          DarkFlameMaster.compile(
            fn q, k, v, a, b, al, dt, st ->
              Recurrence.gated_delta_from_ab(q, k, v, a, b, al, dt, st)
            end,
            [
              Nx.to_template(q_sp),
              Nx.to_template(q_sp),
              Nx.to_template(v_sp),
              Nx.to_template(a_neg),
              Nx.to_template(b_zero),
              Nx.to_template(alog_20),
              Nx.to_template(dt_zero),
              Nx.to_template(st_ones)
            ],
            device: :gpu,
            metal4_native: true
          )

        {_yg_sp, stg_sp} =
          sp_fn.(
            to_gpu(q_sp),
            to_gpu(q_sp),
            to_gpu(v_sp),
            to_gpu(a_neg),
            to_gpu(b_zero),
            to_gpu(alog_20),
            to_gpu(dt_zero),
            to_gpu(st_ones)
          )

        assert_in_delta hd(host_f32_list(stg_sp)), :math.exp(-1.0), 1.0e-5

        a_nan = Nx.broadcast(Nx.Constants.nan(:f32, backend: Nx.BinaryBackend), {1, 1, 1})

        {_yg_nan, stg_nan} =
          sp_fn.(
            to_gpu(q_sp),
            to_gpu(q_sp),
            to_gpu(v_sp),
            to_gpu(a_nan),
            to_gpu(b_zero),
            to_gpu(alog_20),
            to_gpu(dt_zero),
            to_gpu(st_ones)
          )

        assert Nx.any(Nx.is_nan(Nx.backend_copy(stg_nan, Nx.BinaryBackend))) |> Nx.to_number() ==
                 1

        # F16 negative b=-12.0 preserves subnormal beta (~6.14e-6) without exp(|b|) overflow
        q_b12 = Nx.broadcast(Nx.tensor(1.0, type: :f16, backend: Nx.BinaryBackend), {1, 1, 1, 32})
        k_b12 = Nx.broadcast(Nx.tensor(1.0, type: :f16, backend: Nx.BinaryBackend), {1, 1, 1, 32})

        v_b12 =
          Nx.broadcast(Nx.tensor(32768.0, type: :f16, backend: Nx.BinaryBackend), {1, 1, 1, 4})

        a_b12 = Nx.tensor([[[-10.0]]], type: :f16, backend: Nx.BinaryBackend)
        b_b12 = Nx.tensor([[[-12.0]]], type: :f16, backend: Nx.BinaryBackend)
        alog_b12 = Nx.tensor([0.0], type: :f32, backend: Nx.BinaryBackend)
        dt_b12 = Nx.tensor([0.0], type: :f16, backend: Nx.BinaryBackend)

        st_b12 =
          Nx.broadcast(Nx.tensor(0.0, type: :f32, backend: Nx.BinaryBackend), {1, 1, 4, 32})

        b12_fun = fn q, k, v, a, b, al, dt, st ->
          Recurrence.gated_delta_from_ab(q, k, v, a, b, al, dt, st)
        end

        {_yr_b12, str_b12} = b12_fun.(q_b12, k_b12, v_b12, a_b12, b_b12, alog_b12, dt_b12, st_b12)
        ref_b12_val = hd(host_f32_list(str_b12))
        assert_in_delta ref_b12_val, 0.20117, 1.0e-3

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

        {_yg_b12, stg_b12} =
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

        assert_in_delta hd(host_f32_list(stg_b12)), ref_b12_val, 1.0e-4
      end
    end

    @tag :gpu
    test "short-K subgroup-local W4 g64 GEMV match reference including extreme scales" do
      if metal4_enabled?() do
        # Verify kernel selection rules cleanly without disturbing small-N g64 or large-K g64x2
        for {n, k, expected_ids} <- [
              {32, 128, [126, 127]},
              {32, 256, [126, 127]},
              {32, 512, [130, 131]},
              {32, 8192, [101, 102]},
              {1, 64, [97, 98]},
              {17, 4096, [101, 102]}
            ] do
          x_t = Nx.template({1, k}, :bf16)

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
          <<kid::unsigned-little-16, _::binary>> = cmd0

          assert kid in expected_ids,
                 "Expected kid in #{inspect(expected_ids)} for N=#{n} K=#{k}, got #{kid}"
        end

        # Numerical parity across SHORTK8 (K=128, 256) and SHORTK16 (K=512)
        for {n, k} <- [{33, 128}, {37, 256}, {35, 512}],
            type <- [{:bf, 16}, {:f, 16}],
            mode <- [:affine, :symmetric] do
          x_h = deterministic_tensor({1, k}, type, 901 + k, 0.25)
          w_dense = deterministic_tensor({n, k}, type, 902 + n, 0.25)
          res_h = deterministic_tensor({1, n}, type, 903 + n, 0.2)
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
          y_inpl = f_inpl.(to_gpu(x_h), qw_g, Nx.donatable(to_gpu(res_h)))
          assert_allclose(y_plain, ref_plain, type)
          assert_allclose(y_inpl, ref_res, type)
        end

        # Exact dequantize-first underflow/overflow safety on SHORTK8 (N=16, K=256)
        x_u =
          Nx.tensor(
            [[0.0, 0.0, 0.0, :math.pow(2.0, -126) | List.duplicate(0.0, 252)]],
            type: :bf16
          )

        w_u = Nx.broadcast(Nx.tensor(0x00001000, type: :u32), {16, 32})
        s_u = Nx.broadcast(Nx.tensor(:math.pow(2.0, 126), type: :bf16), {16, 4})
        b_u = Nx.broadcast(Nx.tensor(0.0, type: :bf16), {16, 4})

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
        assert Enum.all?(out_u, fn v -> abs(v - 1.0) <= 1.0e-5 end)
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
                {Nx.tensor([[1, -7], [22, 9_223_372_036_854_775_807]], type: :s64), true}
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

        # Dynamic arena size {:bytes} with need=50 unifies cleanly past smaller probe widths
        # and enforces bytes >= 50 at runtime
        dyn_w = deterministic_tensor({1, 64}, {:bf, 16}, 899, 0.4)
        dyn_qw = Quantization.quantize(dyn_w, bits: 4, group_size: 64, mode: :affine)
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
        dyn8_w = deterministic_tensor({8, 64}, {:bf, 16}, 907, 0.4)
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
        dyn512_w = deterministic_tensor({512, 64}, {:bf, 16}, 911, 0.4)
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
  end

  describe "CPU and fallback parity for quantized embedding gather" do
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
