defmodule DarkFlameMaster.Metal4RecurrentAndNormTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.{Backend, Donation, Dynamic, GPU, Graph, Metal4Plan, NN}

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
  end
end
