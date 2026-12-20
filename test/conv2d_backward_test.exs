defmodule DarkFlameMaster.Conv2dBackwardTest do
  use ExUnit.Case, async: false

  import Nx.Defn

  alias DarkFlameMaster.{Backend, DynamicTemplate, GPU, Toolchain}

  defp rand_normal(key, std, shape, dtype) do
    {t, key} = Nx.Random.normal(key, 0.0, std, shape: shape, type: :f32)
    {Nx.as_type(t, dtype), key}
  end

  defp assert_all_close(actual, expected, opts \\ []) do
    atol = Keyword.get(opts, :atol, 1.0e-3)
    rtol = Keyword.get(opts, :rtol, 1.0e-3)
    assert actual.shape == expected.shape
    a_list = actual |> Nx.as_type(:f32) |> Nx.to_flat_list()
    e_list = expected |> Nx.as_type(:f32) |> Nx.to_flat_list()

    Enum.zip(a_list, e_list)
    |> Enum.with_index()
    |> Enum.each(fn {{a, e}, idx} ->
      diff = abs(a - e)
      tol = atol + rtol * abs(e)

      assert diff <= tol,
             "mismatch at flat index #{idx}: actual=#{a}, expected=#{e}, diff=#{diff}, tol=#{tol}"
    end)
  end

  defp conv_value_and_grad(x, w, g_out, conv_opts, compiler_opts) do
    fun = fn xx, ww, gg ->
      Nx.Defn.value_and_grad({xx, ww}, fn {xa, wa} ->
        Nx.sum(Nx.multiply(Nx.conv(xa, wa, conv_opts), gg))
      end)
    end

    Nx.Defn.jit_apply(fun, [x, w, g_out], compiler_opts)
  end

  defp conv_output_shape(x_shape, w_shape, dtype, conv_opts) do
    Nx.Defn.debug_expr_apply(
      fn x, w -> Nx.conv(x, w, conv_opts) end,
      [Nx.template(x_shape, dtype), Nx.template(w_shape, dtype)]
    ).shape
  end

  defp dtype_tol(:f32, :gpu), do: [atol: 1.0e-2, rtol: 1.0e-2]
  defp dtype_tol(:f32, :cpu), do: [atol: 2.0e-3, rtol: 2.0e-3]
  defp dtype_tol(:f16, _), do: [atol: 5.0e-2, rtol: 5.0e-2]
  defp dtype_tol(:bf16, _), do: [atol: 2.0e-1, rtol: 1.5e-1]

  defp verify_conv_backward_case(
         label,
         x_shape,
         w_shape,
         conv_opts,
         dtype,
         device,
         extra_opts \\ []
       ) do
    key = Nx.Random.key(:erlang.phash2({label, x_shape, w_shape, dtype}))
    {x, key} = rand_normal(key, 0.2, x_shape, dtype)
    {w, key} = rand_normal(key, 0.2, w_shape, dtype)
    y_shape = conv_output_shape(x_shape, w_shape, dtype, conv_opts)
    {g, _key} = rand_normal(key, 0.2, y_shape, dtype)

    {ref_val, {ref_dx, ref_dw}} =
      conv_value_and_grad(x, w, g, conv_opts, compiler: Nx.Defn.Evaluator)

    {x_in, w_in, g_in} =
      if device == :gpu do
        {
          Nx.backend_copy(x, {Backend, device: :gpu}),
          Nx.backend_copy(w, {Backend, device: :gpu}),
          Nx.backend_copy(g, {Backend, device: :gpu})
        }
      else
        {x, w, g}
      end

    {got_val, {got_dx, got_dw}} =
      conv_value_and_grad(
        x_in,
        w_in,
        g_in,
        conv_opts,
        Keyword.merge([compiler: DarkFlameMaster, device: device], extra_opts)
      )

    tol = Keyword.get(extra_opts, :tol, dtype_tol(dtype, device))

    assert_all_close(got_val, ref_val, tol)
    assert_all_close(got_dx, ref_dx, tol)
    assert_all_close(got_dw, ref_dw, tol)
  end

  defp numerical_grad_fd(loss_fn, tensor, eps \\ 1.0e-3) do
    flat = tensor |> Nx.as_type(:f32) |> Nx.to_flat_list()
    shape = tensor.shape

    grads =
      flat
      |> Enum.with_index()
      |> Enum.map(fn {v, idx} ->
        plus =
          flat
          |> List.replace_at(idx, v + eps)
          |> Nx.tensor(type: :f32)
          |> Nx.reshape(shape)

        minus =
          flat
          |> List.replace_at(idx, v - eps)
          |> Nx.tensor(type: :f32)
          |> Nx.reshape(shape)

        (Nx.to_number(loss_fn.(plus)) - Nx.to_number(loss_fn.(minus))) / (2.0 * eps)
      end)

    grads |> Nx.tensor(type: :f32) |> Nx.reshape(shape)
  end

  defn cnn_step(w1, w2, x, target, lr) do
    {loss, {dw1, dw2}} =
      value_and_grad({w1, w2}, fn {k1, k2} ->
        h = Nx.max(Nx.conv(x, k1, strides: [1, 1], padding: :same), 0.0)
        pred = Nx.conv(h, k2, strides: [1, 1], padding: :same)
        diff = Nx.subtract(pred, target)
        Nx.mean(Nx.multiply(diff, diff))
      end)

    {loss, Nx.subtract(w1, Nx.multiply(dw1, lr)), Nx.subtract(w2, Nx.multiply(dw2, lr))}
  end

  describe "codegen strategy verification for conv2d backward fast paths" do
    test "GPU and CPU emit native fast paths for dx and dw across standard, strided, 1x1, depthwise, and grouped conv2d" do
      cases = [
        {{4, 32, 28, 28}, {32, 32, 3, 3}, [strides: [1, 1], padding: :same],
         ["_dfm_gpu_conv_dw_im2col["], ["_pw_im2c_", "_pw_dwic_"]},
        {{4, 32, 28, 28}, {64, 32, 3, 3}, [strides: [2, 2], padding: [{1, 1}, {1, 1}]],
         ["_dfm_gpu_conv_dx_col2im_nchw[", "_dfm_gpu_conv_dw_im2col["],
         ["_pw_dxc2_", "_pw_dwic_"]},
        {{4, 64, 14, 14}, {64, 64, 1, 1}, [strides: [1, 1], padding: :valid], ["matmul"],
         ["matmul"]},
        {{4, 32, 28, 28}, {32, 1, 3, 3},
         [strides: [1, 1], padding: :same, feature_group_size: 32], ["_dw(", "_dwdw("],
         ["_cpu_stage_dedup_", "_dfm_cpu_par_range(", "_pw_dwdw_"]},
        {{4, 32, 28, 28}, {32, 1, 3, 3},
         [strides: [2, 2], padding: [{1, 1}, {1, 1}], feature_group_size: 32], ["_dw(", "_dwdw("],
         ["_pw_dw2d_", "_pw_dwdw_"]},
        {{4, 32, 28, 28}, {32, 8, 3, 3}, [strides: [1, 1], padding: :same, feature_group_size: 4],
         ["_dfm_gpu_conv_grp_im2col[", "_dfm_gpu_conv_dw_im2col["], ["_pw_im2c_", "_pw_dwic_"]}
      ]

      for {x_sh, w_sh, opts, gpu_patterns, cpu_patterns} <- cases do
        xt = Nx.template(x_sh, :f32)
        wt = Nx.template(w_sh, :f32)
        y_sh = conv_output_shape(x_sh, w_sh, :f32, opts)
        gt = Nx.template(y_sh, :f32)

        fun = fn x, w, g ->
          Nx.Defn.value_and_grad({x, w}, fn {xx, ww} ->
            Nx.sum(Nx.multiply(Nx.conv(xx, ww, opts), g))
          end)
        end

        gpu_src = DarkFlameMaster.to_mojo(fun, [xt, wt, gt], device: :gpu)
        cpu_src = DarkFlameMaster.to_mojo(fun, [xt, wt, gt], device: :cpu)

        for pat <- gpu_patterns do
          assert gpu_src =~ pat, "expected GPU conv2d backward codegen to contain #{inspect(pat)}"
        end

        refute gpu_src =~ "gy_blocks",
               "GPU conv2d kernels must cap grid_dim.y/grid_dim.z instead of folding z into grid_dim.y"

        for pat <- cpu_patterns do
          assert cpu_src =~ pat, "expected CPU conv2d backward codegen to contain #{inspect(pat)}"
        end
      end
    end

    test "CPU depthwise conv2d forward and strided NHWC/NCHW backward compile as standalone zero-Modular-runtime shared libraries" do
      nhwc_dw_opts = [
        strides: [2, 2],
        padding: [{1, 1}, {1, 1}],
        feature_group_size: 16,
        input_permutation: [0, 3, 1, 2],
        kernel_permutation: [3, 2, 0, 1],
        output_permutation: [0, 3, 1, 2]
      ]

      nchw_dw_opts = [strides: [2, 2], padding: [{1, 1}, {1, 1}], feature_group_size: 16]

      for {tag, x_sh, w_sh, opts} <- [
            {"nchw", {2, 16, 12, 12}, {16, 1, 3, 3}, nchw_dw_opts},
            {"nhwc", {2, 12, 12, 16}, {3, 3, 1, 16}, nhwc_dw_opts}
          ] do
        xt = Nx.template(x_sh, :f32)
        wt = Nx.template(w_sh, :f32)
        y_sh = conv_output_shape(x_sh, w_sh, :f32, opts)
        gt = Nx.template(y_sh, :f32)

        fun = fn x, w, g ->
          Nx.Defn.value_and_grad({x, w}, fn {xx, ww} ->
            Nx.sum(Nx.multiply(Nx.conv(xx, ww, opts), g))
          end)
        end

        {graph, _schema} = DarkFlameMaster.Dynamic.build_graph(fun, [xt, wt, gt], device: :cpu)
        source = DarkFlameMaster.Codegen.generate(graph, device: :cpu)
        refute source =~ "unsafe_leak"
        assert source =~ "_DfmCpuBuf["

        tmp_dir =
          Path.join(
            System.tmp_dir!(),
            "dfm_dw_standalone_#{tag}_#{System.unique_integer([:positive])}"
          )

        try do
          {:ok, build} =
            Toolchain.compile_shared_lib(source,
              device: :cpu,
              cache_dir: tmp_dir,
              standalone_cpu: true
            )

          assert File.regular?(build.path)
          assert build.standalone == true
          assert Toolchain.standalone_shared_lib?(build.path)

          if :os.type() == {:unix, :darwin} do
            {otool_out, 0} = System.cmd("otool", ["-L", build.path], stderr_to_stdout: true)
            refute otool_out =~ "KGEN"
            refute otool_out =~ "AsyncRT"
          end
        after
          File.rm_rf!(tmp_dir)
        end
      end
    end
  end

  describe "CPU conv2d backward accuracy (dx & dw) vs Nx.Defn.Evaluator" do
    for dt <- [:f32, :f16, :bf16] do
      test "standard 3x3 s1/s2, 1x1, depthwise, and grouped conv2d backward match reference (#{dt})" do
        dt = unquote(dt)

        # Standard 3x3 stride 1 (batch > 1 and batch == 1)
        verify_conv_backward_case(
          :std_3x3_s1,
          {2, 16, 14, 14},
          {16, 16, 3, 3},
          [strides: [1, 1], padding: :same],
          dt,
          :cpu
        )

        verify_conv_backward_case(
          :std_3x3_s1_b1,
          {1, 16, 12, 12},
          {12, 16, 3, 3},
          [strides: [1, 1], padding: :same],
          dt,
          :cpu
        )

        # Downsampling 3x3 stride 2 (input_dilation=[2,2] in dx, kernel_dilation=[2,2] in dw)
        verify_conv_backward_case(
          :downsample_3x3_s2,
          {2, 16, 16, 16},
          {24, 16, 3, 3},
          [strides: [2, 2], padding: [{1, 1}, {1, 1}]],
          dt,
          :cpu
        )

        # Pointwise 1x1
        verify_conv_backward_case(
          :pointwise_1x1,
          {2, 32, 10, 10},
          {32, 32, 1, 1},
          [strides: [1, 1], padding: :valid],
          dt,
          :cpu
        )

        # Depthwise 3x3 s1, 3x3 s2, and 7x7 s1
        verify_conv_backward_case(
          :depthwise_3x3_s1,
          {2, 16, 14, 14},
          {16, 1, 3, 3},
          [strides: [1, 1], padding: :same, feature_group_size: 16],
          dt,
          :cpu
        )

        verify_conv_backward_case(
          :depthwise_3x3_s2,
          {2, 16, 16, 16},
          {16, 1, 3, 3},
          [strides: [2, 2], padding: [{1, 1}, {1, 1}], feature_group_size: 16],
          dt,
          :cpu
        )

        verify_conv_backward_case(
          :depthwise_7x7_s1,
          {2, 8, 16, 16},
          {8, 1, 7, 7},
          [strides: [1, 1], padding: :same, feature_group_size: 8],
          dt,
          :cpu
        )

        # Grouped conv (groups=2 and groups=4, s1 and s2)
        verify_conv_backward_case(
          :grouped_g4_s1,
          {2, 16, 12, 12},
          {16, 4, 3, 3},
          [strides: [1, 1], padding: :same, feature_group_size: 4],
          dt,
          :cpu
        )

        verify_conv_backward_case(
          :grouped_g2_s2,
          {2, 16, 14, 14},
          {24, 8, 3, 3},
          [strides: [2, 2], padding: [{1, 1}, {1, 1}], feature_group_size: 2],
          dt,
          :cpu
        )
      end
    end

    test "asymmetric kernels, asymmetric/negative padding, dilation, NHWC, odd dims, and zero-size on CPU" do
      # Asymmetric kernels 1x3 and 3x5
      verify_conv_backward_case(
        :asym_1x3,
        {2, 12, 12, 12},
        {16, 12, 1, 3},
        [strides: [1, 1], padding: [{0, 0}, {1, 1}]],
        :f32,
        :cpu
      )

      verify_conv_backward_case(
        :asym_3x5,
        {2, 8, 13, 15},
        {12, 8, 3, 5},
        [strides: [1, 1], padding: [{1, 2}, {0, 1}]],
        :f32,
        :cpu
      )

      # Large forward padding triggers negative backward pad_lo in dx
      verify_conv_backward_case(
        :neg_bwd_pad,
        {2, 8, 10, 10},
        {8, 8, 3, 3},
        [strides: [1, 1], padding: [{3, 3}, {3, 3}]],
        :f32,
        :cpu
      )

      # Forward kernel_dilation > 1
      verify_conv_backward_case(
        :dilated_2x2,
        {2, 12, 14, 14},
        {12, 12, 3, 3},
        [strides: [1, 1], padding: [{2, 2}, {2, 2}], kernel_dilation: [2, 2]],
        :f32,
        :cpu
      )

      # NHWC permutations (standard s1, stride-2, 1x1, depthwise, grouped)
      nhwc_base = [
        input_permutation: [0, 3, 1, 2],
        kernel_permutation: [3, 2, 0, 1],
        output_permutation: [0, 3, 1, 2]
      ]

      verify_conv_backward_case(
        :nhwc_3x3_s1,
        {2, 12, 12, 16},
        {3, 3, 16, 16},
        Keyword.merge(nhwc_base, strides: [1, 1], padding: :same),
        :f32,
        :cpu
      )

      verify_conv_backward_case(
        :nhwc_3x3_s2,
        {2, 14, 14, 16},
        {3, 3, 16, 24},
        Keyword.merge(nhwc_base, strides: [2, 2], padding: [{1, 1}, {1, 1}]),
        :f32,
        :cpu
      )

      verify_conv_backward_case(
        :nhwc_1x1,
        {2, 10, 10, 16},
        {1, 1, 16, 20},
        Keyword.merge(nhwc_base, strides: [1, 1], padding: :valid),
        :f32,
        :cpu
      )

      verify_conv_backward_case(
        :nhwc_dw_3x3,
        {2, 12, 12, 16},
        {3, 3, 1, 16},
        Keyword.merge(nhwc_base, strides: [1, 1], padding: :same, feature_group_size: 16),
        :f32,
        :cpu
      )

      verify_conv_backward_case(
        :nhwc_grouped_g4,
        {2, 12, 12, 16},
        {3, 3, 4, 16},
        Keyword.merge(nhwc_base, strides: [1, 1], padding: :same, feature_group_size: 4),
        :f32,
        :cpu
      )

      # Odd non-aligned dimensions
      verify_conv_backward_case(
        :odd_dims,
        {3, 13, 11, 17},
        {11, 13, 3, 3},
        [strides: [2, 1], padding: [{1, 0}, {2, 1}]],
        :f32,
        :cpu
      )

      # Zero-size batch edge case
      x0 = Nx.tensor([], type: :f32) |> Nx.reshape({0, 4, 8, 8})
      w0 = Nx.broadcast(Nx.tensor(0.1, type: :f32), {6, 4, 3, 3})
      g0 = Nx.tensor([], type: :f32) |> Nx.reshape({0, 6, 8, 8})

      {v0, {dx0, dw0}} =
        conv_value_and_grad(x0, w0, g0, [strides: [1, 1], padding: :same],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert_all_close(v0, Nx.tensor(0.0, type: :f32))
      assert dx0.shape == {0, 4, 8, 8}
      assert_all_close(dw0, Nx.broadcast(Nx.tensor(0.0, type: :f32), {6, 4, 3, 3}))

      # NHWC strided depthwise conv2d backward (strides: [2, 2], exercises id_h/id_w > 1)
      for dt <- [:f32, :f16] do
        verify_conv_backward_case(
          :"cpu_nhwc_depthwise_s2_#{dt}",
          {2, 12, 12, 16},
          {3, 3, 1, 16},
          Keyword.merge(nhwc_base,
            strides: [2, 2],
            padding: [{1, 1}, {1, 1}],
            feature_group_size: 16
          ),
          dt,
          :cpu
        )
      end

      # Depthwise heap fallback (> 256 width NCHW and > 256 channels NHWC)
      verify_conv_backward_case(
        :cpu_depthwise_wide_nchw,
        {1, 4, 4, 264},
        {4, 1, 3, 3},
        [strides: [1, 1], padding: :same, feature_group_size: 4],
        :f32,
        :cpu
      )

      verify_conv_backward_case(
        :cpu_depthwise_wide_ch_nhwc,
        {1, 6, 6, 272},
        {3, 3, 1, 272},
        Keyword.merge(nhwc_base,
          strides: [2, 2],
          padding: [{1, 1}, {1, 1}],
          feature_group_size: 272
        ),
        :f32,
        :cpu
      )

      # Zero-spatial input with positive padding producing non-empty output on CPU (NCHW & NHWC)
      for {x_sh, w_sh, opts} <- [
            {{2, 8, 0, 8}, {8, 8, 3, 3}, [strides: [1, 1], padding: [{2, 2}, {1, 1}]]},
            {{2, 0, 8, 8}, {3, 3, 8, 8},
             Keyword.merge(nhwc_base, strides: [1, 1], padding: [{2, 2}, {1, 1}])},
            {{2, 8, 0, 8}, {8, 1, 3, 3},
             [strides: [1, 1], padding: [{2, 2}, {1, 1}], feature_group_size: 8]}
          ] do
        xz = Nx.tensor([], type: :f32) |> Nx.reshape(x_sh)
        wz = Nx.broadcast(Nx.tensor(0.25, type: :f32), w_sh)
        y_sh = conv_output_shape(x_sh, w_sh, :f32, opts)
        gz = Nx.broadcast(Nx.tensor(1.0, type: :f32), y_sh)

        {vz, {dxz, dwz}} =
          conv_value_and_grad(xz, wz, gz, opts, compiler: DarkFlameMaster, device: :cpu)

        assert_all_close(vz, Nx.tensor(0.0, type: :f32))
        assert dxz.shape == x_sh
        assert_all_close(dwz, Nx.broadcast(Nx.tensor(0.0, type: :f32), w_sh))
      end
    end

    test "dynamic-shape conv2d backward (batch and spatial) matches reference on CPU" do
      opts = [strides: [2, 2], padding: [{1, 1}, {1, 1}]]

      dyn_fn =
        DarkFlameMaster.compile(
          fn x, w, g ->
            Nx.Defn.value_and_grad({x, w}, fn {xx, ww} ->
              Nx.sum(Nx.multiply(Nx.conv(xx, ww, opts), g))
            end)
          end,
          [
            DynamicTemplate.new({:n, 8, 12, 12}, :f32),
            Nx.template({12, 8, 3, 3}, :f32),
            DynamicTemplate.new({:n, 12, 6, 6}, :f32)
          ],
          device: :cpu
        )

      key = Nx.Random.key(4141)
      {w, key} = rand_normal(key, 0.2, {12, 8, 3, 3}, :f32)

      for n <- [1, 3, 5] do
        {x, key2} = rand_normal(key, 0.4, {n, 8, 12, 12}, :f32)
        {g, _} = rand_normal(key2, 0.4, {n, 12, 6, 6}, :f32)

        {v, {dx, dw}} = dyn_fn.(x, w, g)

        {v_ref, {dx_ref, dw_ref}} =
          conv_value_and_grad(x, w, g, opts, compiler: Nx.Defn.Evaluator)

        assert_all_close(v, v_ref, atol: 2.0e-3, rtol: 2.0e-3)
        assert_all_close(dx, dx_ref, atol: 2.0e-3, rtol: 2.0e-3)
        assert_all_close(dw, dw_ref, atol: 2.0e-3, rtol: 2.0e-3)
      end
    end

    test "matches numerical central finite differences on CPU (f32)" do
      fd_cases = [
        {:std_s1, {2, 3, 5, 5}, {4, 3, 3, 3}, [strides: [1, 1], padding: :same]},
        {:strided_s2, {2, 3, 6, 6}, {4, 3, 3, 3}, [strides: [2, 2], padding: [{1, 1}, {1, 1}]]},
        {:asym_pad, {1, 2, 5, 6}, {3, 2, 3, 3}, [strides: [1, 1], padding: [{1, 2}, {0, 1}]]},
        {:neg_bwd_pad, {1, 2, 4, 4}, {2, 2, 3, 3}, [strides: [1, 1], padding: [{3, 3}, {3, 3}]]},
        {:dilated, {1, 2, 6, 6}, {3, 2, 3, 3},
         [strides: [1, 1], padding: [{2, 2}, {2, 2}], kernel_dilation: [2, 2]]},
        {:depthwise, {2, 4, 5, 5}, {4, 1, 3, 3},
         [strides: [1, 1], padding: :same, feature_group_size: 4]},
        {:grouped, {2, 4, 5, 5}, {4, 2, 3, 3},
         [strides: [1, 1], padding: :same, feature_group_size: 2]}
      ]

      for {tag, x_sh, w_sh, opts} <- fd_cases do
        key = Nx.Random.key(:erlang.phash2({:fd, tag}))
        {x, key} = rand_normal(key, 0.3, x_sh, :f32)
        {w, key} = rand_normal(key, 0.3, w_sh, :f32)
        y_sh = conv_output_shape(x_sh, w_sh, :f32, opts)
        {g, _} = rand_normal(key, 0.3, y_sh, :f32)

        {_v, {dx, dw}} =
          conv_value_and_grad(x, w, g, opts, compiler: DarkFlameMaster, device: :cpu)

        fd_dx =
          numerical_grad_fd(fn xx -> Nx.sum(Nx.multiply(Nx.conv(xx, w, opts), g)) end, x)

        fd_dw =
          numerical_grad_fd(fn ww -> Nx.sum(Nx.multiply(Nx.conv(x, ww, opts), g)) end, w)

        assert_all_close(dx, fd_dx, atol: 2.0e-3, rtol: 2.0e-3)
        assert_all_close(dw, fd_dw, atol: 2.0e-3, rtol: 2.0e-3)
      end
    end

    test "multi-step CNN training converges strictly on CPU" do
      key = Nx.Random.key(2026)
      {x, key} = rand_normal(key, 0.5, {4, 4, 8, 8}, :f32)
      {target, key} = rand_normal(key, 0.5, {4, 4, 8, 8}, :f32)
      {w1, key} = rand_normal(key, 0.2, {8, 4, 3, 3}, :f32)
      {w2, _key} = rand_normal(key, 0.2, {4, 8, 3, 3}, :f32)
      lr = Nx.tensor(0.1, type: :f32)

      step_fn =
        DarkFlameMaster.compile(
          &cnn_step/5,
          Enum.map([w1, w2, x, target, lr], &Nx.to_template/1),
          device: :cpu
        )

      {losses, _, _} =
        Enum.reduce(1..20, {[], w1, w2}, fn _, {ls, cur_w1, cur_w2} ->
          {loss, next_w1, next_w2} = step_fn.(cur_w1, cur_w2, x, target, lr)
          {[Nx.to_number(loss) | ls], next_w1, next_w2}
        end)

      losses = Enum.reverse(losses)
      assert hd(losses) > List.last(losses) * 1.5
    end
  end

  describe "Metal GPU conv2d backward accuracy (dx & dw), convergence, and zero VRAM leaks" do
    @describetag :gpu

    for dt <- [:f32, :f16, :bf16] do
      test "standard 3x3 s1/s2, 1x1, depthwise, and grouped conv2d backward fast paths match reference (#{dt})" do
        dt = unquote(dt)

        # Sizes chosen so total_macs >= 65_536 even for f32 (exercises GPU fast paths, not fallback!)
        verify_conv_backward_case(
          :gpu_std_3x3_s1,
          {4, 24, 16, 16},
          {24, 24, 3, 3},
          [strides: [1, 1], padding: :same],
          dt,
          :gpu
        )

        verify_conv_backward_case(
          :gpu_std_3x3_s1_b1,
          {1, 32, 16, 16},
          {32, 32, 3, 3},
          [strides: [1, 1], padding: :same],
          dt,
          :gpu
        )

        verify_conv_backward_case(
          :gpu_downsample_3x3_s2,
          {4, 24, 16, 16},
          {32, 24, 3, 3},
          [strides: [2, 2], padding: [{1, 1}, {1, 1}]],
          dt,
          :gpu
        )

        verify_conv_backward_case(
          :gpu_pointwise_1x1,
          {4, 32, 14, 14},
          {32, 32, 1, 1},
          [strides: [1, 1], padding: :valid],
          dt,
          :gpu
        )

        verify_conv_backward_case(
          :gpu_depthwise_3x3_s1,
          {4, 32, 16, 16},
          {32, 1, 3, 3},
          [strides: [1, 1], padding: :same, feature_group_size: 32],
          dt,
          :gpu
        )

        verify_conv_backward_case(
          :gpu_depthwise_3x3_s2,
          {4, 32, 16, 16},
          {32, 1, 3, 3},
          [strides: [2, 2], padding: [{1, 1}, {1, 1}], feature_group_size: 32],
          dt,
          :gpu
        )

        verify_conv_backward_case(
          :gpu_depthwise_7x7_s1,
          {4, 16, 16, 16},
          {16, 1, 7, 7},
          [strides: [1, 1], padding: :same, feature_group_size: 16],
          dt,
          :gpu
        )

        verify_conv_backward_case(
          :gpu_grouped_g4_s1,
          {4, 32, 16, 16},
          {32, 8, 3, 3},
          [strides: [1, 1], padding: :same, feature_group_size: 4],
          dt,
          :gpu
        )

        verify_conv_backward_case(
          :gpu_grouped_g2_s2,
          {4, 24, 16, 16},
          {32, 12, 3, 3},
          [strides: [2, 2], padding: [{1, 1}, {1, 1}], feature_group_size: 2],
          dt,
          :gpu
        )
      end
    end

    test "asymmetric kernels/padding, negative backward pad, dilation, NHWC, odd dims, strict f32, and zero-size on GPU" do
      verify_conv_backward_case(
        :gpu_asym_1x3,
        {2, 16, 14, 14},
        {20, 16, 1, 3},
        [strides: [1, 1], padding: [{0, 0}, {1, 1}]],
        :f32,
        :gpu
      )

      verify_conv_backward_case(
        :gpu_asym_3x5,
        {2, 16, 15, 17},
        {16, 16, 3, 5},
        [strides: [1, 1], padding: [{1, 2}, {0, 1}]],
        :f32,
        :gpu
      )

      verify_conv_backward_case(
        :gpu_neg_bwd_pad,
        {2, 16, 12, 12},
        {16, 16, 3, 3},
        [strides: [1, 1], padding: [{3, 3}, {3, 3}]],
        :f32,
        :gpu
      )

      verify_conv_backward_case(
        :gpu_dilated_2x2,
        {2, 16, 16, 16},
        {16, 16, 3, 3},
        [strides: [1, 1], padding: [{2, 2}, {2, 2}], kernel_dilation: [2, 2]],
        :f32,
        :gpu
      )

      # Strict IEEE f32 (allow_tf32: false) on GPU
      verify_conv_backward_case(
        :gpu_strict_f32_s2,
        {2, 16, 16, 16},
        {24, 16, 3, 3},
        [strides: [2, 2], padding: [{1, 1}, {1, 1}]],
        :f32,
        :gpu,
        allow_tf32: false,
        tol: [atol: 1.0e-4, rtol: 1.0e-4]
      )

      # NHWC fast paths on GPU
      nhwc_base = [
        input_permutation: [0, 3, 1, 2],
        kernel_permutation: [3, 2, 0, 1],
        output_permutation: [0, 3, 1, 2]
      ]

      verify_conv_backward_case(
        :gpu_nhwc_3x3_s1,
        {4, 16, 16, 24},
        {3, 3, 24, 24},
        Keyword.merge(nhwc_base, strides: [1, 1], padding: :same),
        :f32,
        :gpu
      )

      verify_conv_backward_case(
        :gpu_nhwc_3x3_s2,
        {4, 16, 16, 24},
        {3, 3, 24, 32},
        Keyword.merge(nhwc_base, strides: [2, 2], padding: [{1, 1}, {1, 1}]),
        :f32,
        :gpu
      )

      verify_conv_backward_case(
        :gpu_nhwc_1x1,
        {4, 14, 14, 32},
        {1, 1, 32, 32},
        Keyword.merge(nhwc_base, strides: [1, 1], padding: :valid),
        :f32,
        :gpu
      )

      verify_conv_backward_case(
        :gpu_nhwc_dw_3x3,
        {4, 16, 16, 24},
        {3, 3, 1, 24},
        Keyword.merge(nhwc_base, strides: [1, 1], padding: :same, feature_group_size: 24),
        :f32,
        :gpu
      )

      verify_conv_backward_case(
        :gpu_nhwc_grouped_g4,
        {4, 16, 16, 24},
        {3, 3, 6, 24},
        Keyword.merge(nhwc_base, strides: [1, 1], padding: :same, feature_group_size: 4),
        :f32,
        :gpu
      )

      # Odd non-aligned channels and spatial dims on GPU
      verify_conv_backward_case(
        :gpu_odd_dims,
        {3, 17, 15, 19},
        {19, 17, 3, 3},
        [strides: [2, 1], padding: [{1, 0}, {2, 1}]],
        :f32,
        :gpu
      )

      # NHWC strided depthwise conv2d backward (strides: [2, 2]) on GPU
      for dt <- [:f32, :f16] do
        verify_conv_backward_case(
          :"gpu_nhwc_depthwise_s2_#{dt}",
          {2, 12, 12, 16},
          {3, 3, 1, 16},
          Keyword.merge(nhwc_base,
            strides: [2, 2],
            padding: [{1, 1}, {1, 1}],
            feature_group_size: 16
          ),
          dt,
          :gpu
        )
      end

      # Pre-dirty pooled VRAM with non-zero bytes so any missing memset on zero-reduction paths
      # surfaces immediately as non-zero garbage instead of silent zero-initialized pages.
      dirty =
        Nx.broadcast(Nx.tensor(42.5, type: :f32), {64, 64, 16})
        |> Nx.backend_copy({Backend, device: :gpu})

      assert :ok = Nx.backend_deallocate(dirty)
      assert :ok = GPU.sync()

      # Zero-size batch GPU conv2d backward across f32, f16, and bf16 (standard, strided, 1x1, depthwise, grouped)
      for dt <- [:f32, :f16, :bf16],
          {x_sh, w_sh, opts} <- [
            {{0, 4, 8, 8}, {6, 4, 3, 3}, [strides: [1, 1], padding: :same]},
            {{0, 4, 8, 8}, {8, 4, 3, 3}, [strides: [2, 2], padding: [{1, 1}, {1, 1}]]},
            {{0, 8, 6, 6}, {8, 8, 1, 1}, [strides: [1, 1], padding: :valid]},
            {{0, 8, 8, 8}, {8, 1, 3, 3},
             [strides: [1, 1], padding: :same, feature_group_size: 8]},
            {{0, 8, 8, 8}, {8, 4, 3, 3}, [strides: [1, 1], padding: :same, feature_group_size: 2]}
          ] do
        x0 = Nx.tensor([], type: dt, backend: {Backend, device: :gpu}) |> Nx.reshape(x_sh)

        w0 =
          Nx.broadcast(Nx.tensor(0.25, type: dt), w_sh)
          |> Nx.backend_copy({Backend, device: :gpu})

        y_sh = conv_output_shape(x_sh, w_sh, dt, opts)
        g0 = Nx.tensor([], type: dt, backend: {Backend, device: :gpu}) |> Nx.reshape(y_sh)

        {v0, {dx0, dw0}} =
          conv_value_and_grad(x0, w0, g0, opts, compiler: DarkFlameMaster, device: :gpu)

        assert_all_close(v0, Nx.tensor(0.0, type: dt), atol: 0.0, rtol: 0.0)
        assert dx0.shape == x_sh
        assert_all_close(dw0, Nx.broadcast(Nx.tensor(0.0, type: dt), w_sh), atol: 0.0, rtol: 0.0)
      end

      # Zero-spatial input with positive padding producing non-empty output on GPU (f32, f16, bf16)
      for dt <- [:f32, :f16, :bf16],
          {x_sh, w_sh, opts} <- [
            {{2, 8, 0, 8}, {8, 8, 3, 3}, [strides: [1, 1], padding: [{2, 2}, {1, 1}]]},
            {{2, 8, 0, 8}, {8, 4, 3, 3},
             [strides: [1, 1], padding: [{2, 2}, {1, 1}], feature_group_size: 2]},
            {{2, 8, 0, 8}, {8, 1, 3, 3},
             [strides: [1, 1], padding: [{2, 2}, {1, 1}], feature_group_size: 8]}
          ] do
        xz = Nx.tensor([], type: dt, backend: {Backend, device: :gpu}) |> Nx.reshape(x_sh)

        wz =
          Nx.broadcast(Nx.tensor(0.5, type: dt), w_sh)
          |> Nx.backend_copy({Backend, device: :gpu})

        y_sh = conv_output_shape(x_sh, w_sh, dt, opts)

        gz =
          Nx.broadcast(Nx.tensor(1.0, type: dt), y_sh)
          |> Nx.backend_copy({Backend, device: :gpu})

        y_fwd =
          Nx.Defn.jit_apply(fn a, b -> Nx.conv(a, b, opts) end, [xz, wz],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert_all_close(y_fwd, Nx.broadcast(Nx.tensor(0.0, type: dt), y_sh),
          atol: 0.0,
          rtol: 0.0
        )

        {vz, {dxz, dwz}} =
          conv_value_and_grad(xz, wz, gz, opts, compiler: DarkFlameMaster, device: :gpu)

        assert_all_close(vz, Nx.tensor(0.0, type: dt), atol: 0.0, rtol: 0.0)
        assert dxz.shape == x_sh
        assert_all_close(dwz, Nx.broadcast(Nx.tensor(0.0, type: dt), w_sh), atol: 0.0, rtol: 0.0)
      end
    end

    test "dynamic-shape conv2d backward across multiple batch sizes matches reference on GPU" do
      opts = [strides: [2, 2], padding: [{1, 1}, {1, 1}]]

      dyn_fn =
        DarkFlameMaster.compile(
          fn x, w, g ->
            Nx.Defn.value_and_grad({x, w}, fn {xx, ww} ->
              Nx.sum(Nx.multiply(Nx.conv(xx, ww, opts), g))
            end)
          end,
          [
            DynamicTemplate.new({:n, 8, 12, 12}, :f16),
            Nx.template({12, 8, 3, 3}, :f16),
            DynamicTemplate.new({:n, 12, 6, 6}, :f16)
          ],
          device: :gpu
        )

      key = Nx.Random.key(5252)
      {w_c, key} = rand_normal(key, 0.2, {12, 8, 3, 3}, :f16)
      w = Nx.backend_copy(w_c, {Backend, device: :gpu})

      for n <- [4, 1, 2] do
        {x_c, key2} = rand_normal(key, 0.35, {n, 8, 12, 12}, :f16)
        {g_c, _} = rand_normal(key2, 0.35, {n, 12, 6, 6}, :f16)

        x = Nx.backend_copy(x_c, {Backend, device: :gpu})
        g = Nx.backend_copy(g_c, {Backend, device: :gpu})
        {v, {dx, dw}} = dyn_fn.(x, w, g)

        {v_ref, {dx_ref, dw_ref}} =
          conv_value_and_grad(x_c, w_c, g_c, opts, compiler: Nx.Defn.Evaluator)

        assert_all_close(v, v_ref, atol: 5.0e-2, rtol: 3.0e-2)
        assert_all_close(dx, dx_ref, atol: 3.0e-2, rtol: 3.0e-2)
        assert_all_close(dw, dw_ref, atol: 5.0e-2, rtol: 3.0e-2)
      end
    end

    test "multi-step CNN training converges strictly on GPU with zero VRAM leaks" do
      key = Nx.Random.key(2027)
      {x_c, key} = rand_normal(key, 0.5, {4, 16, 12, 12}, :f32)
      {t_c, key} = rand_normal(key, 0.5, {4, 16, 12, 12}, :f32)
      {w1_c, key} = rand_normal(key, 0.15, {24, 16, 3, 3}, :f32)
      {w2_c, _key} = rand_normal(key, 0.15, {16, 24, 3, 3}, :f32)

      :erlang.garbage_collect()
      assert :ok = GPU.sync()
      {:ok, %{live_bytes: pre_bytes}} = GPU.memory_info()

      x = Nx.backend_copy(x_c, {Backend, device: :gpu})
      target = Nx.backend_copy(t_c, {Backend, device: :gpu})
      w1 = Nx.backend_copy(w1_c, {Backend, device: :gpu})
      w2 = Nx.backend_copy(w2_c, {Backend, device: :gpu})
      lr = Nx.tensor(0.05, type: :f32) |> Nx.backend_copy({Backend, device: :gpu})

      step_fn =
        DarkFlameMaster.compile(
          &cnn_step/5,
          Enum.map([w1, w2, x, target, lr], &Nx.to_template/1),
          device: :gpu
        )

      # Warmup once before capturing VRAM baseline
      {loss_w, w1_w, w2_w} = step_fn.(w1, w2, x, target, lr)
      assert :ok = Nx.backend_deallocate(loss_w)
      assert :ok = Nx.backend_deallocate(w1_w)
      assert :ok = Nx.backend_deallocate(w2_w)

      :erlang.garbage_collect()
      assert :ok = GPU.sync()
      {:ok, %{live_bytes: base_bytes}} = GPU.memory_info()
      assert base_bytes > pre_bytes

      {losses, final_w1, final_w2} =
        Enum.reduce(1..15, {[], w1, w2}, fn idx, {ls, cur_w1, cur_w2} ->
          {loss, next_w1, next_w2} = step_fn.(cur_w1, cur_w2, x, target, lr)
          lval = Nx.to_number(loss)
          assert :ok = Nx.backend_deallocate(loss)

          if idx > 1 do
            assert :ok = Nx.backend_deallocate(cur_w1)
            assert :ok = Nx.backend_deallocate(cur_w2)
          end

          {[lval | ls], next_w1, next_w2}
        end)

      losses = Enum.reverse(losses)
      assert hd(losses) > List.last(losses) * 1.5

      assert :ok = Nx.backend_deallocate(final_w1)
      assert :ok = Nx.backend_deallocate(final_w2)
      :erlang.garbage_collect()
      assert :ok = GPU.sync()
      {:ok, %{live_bytes: after_bytes}} = GPU.memory_info()
      assert after_bytes == base_bytes

      # Deallocate base inputs explicitly after measurement to keep them live across the check
      # and confirm zero residual VRAM remains above the pre-test baseline.
      Enum.each([x, target, w1, w2, lr], fn t -> assert :ok = Nx.backend_deallocate(t) end)
      :erlang.garbage_collect()
      assert :ok = GPU.sync()
      {:ok, %{live_bytes: final_bytes}} = GPU.memory_info()
      assert final_bytes == pre_bytes
    end
  end
end
