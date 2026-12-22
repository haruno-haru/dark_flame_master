defmodule DarkFlameMaster.ConvTransposeFp8GemmTest do
  use ExUnit.Case, async: false

  import Nx.Defn

  alias DarkFlameMaster.Codegen

  defnp(dot_rhs_t(a, b), do: Nx.dot(a, Nx.transpose(b)))
  defnp(dot_rhs_t_bias_relu(x, w, b), do: Nx.max(Nx.dot(x, Nx.transpose(w)) + b, 0.0))
  defnp(dot_self_t(x), do: Nx.dot(Nx.transpose(x), Nx.transpose(x)))

  defnp bmm_rhs_t(a, b) do
    bt = Nx.transpose(b, axes: [0, 2, 1])
    Nx.dot(a, [2], [0], bt, [1], [0])
  end

  defnp(tr_2d(x), do: Nx.transpose(x, axes: [1, 0]))
  defnp(tr_3d_021(x), do: Nx.transpose(x, axes: [0, 2, 1]))
  defnp(tr_4d_nchw_nhwc(x), do: Nx.transpose(x, axes: [0, 2, 3, 1]))
  defnp(tr_4d_nhwc_nchw(x), do: Nx.transpose(x, axes: [0, 3, 1, 2]))
  defnp(tr_4d_0213(x), do: Nx.transpose(x, axes: [0, 2, 1, 3]))
  defnp(tr_4d_2301(x), do: Nx.transpose(x, axes: [2, 3, 0, 1]))

  defnp(conv2d_1x1_nchw(x, k), do: Nx.conv(x, k, strides: [1, 1], padding: :valid))

  defnp conv2d_1x1_nhwc(x, k) do
    Nx.conv(x, k,
      strides: [1, 1],
      padding: :valid,
      input_permutation: [0, 3, 1, 2],
      kernel_permutation: [0, 3, 1, 2],
      output_permutation: [0, 3, 1, 2]
    )
  end

  defnp(conv2d_3x3_same(x, k), do: Nx.conv(x, k, strides: [1, 1], padding: :same))
  defnp(conv2d_3x3_s2(x, k), do: Nx.conv(x, k, strides: [2, 2], padding: [{1, 1}, {1, 1}]))

  defnp conv2d_3x3_nhwc_hwio(x, k) do
    Nx.conv(x, k,
      strides: [1, 1],
      padding: [{1, 1}, {1, 1}],
      input_permutation: [0, 3, 1, 2],
      kernel_permutation: [3, 2, 0, 1],
      output_permutation: [0, 3, 1, 2]
    )
  end

  defnp(conv2d_5x5_valid(x, k), do: Nx.conv(x, k, strides: [1, 1], padding: :valid))
  defnp(conv1d_s2_pad1(x, k), do: Nx.conv(x, k, strides: [2], padding: [{1, 1}]))

  defnp conv1d_nlc(x, k) do
    Nx.conv(x, k,
      strides: [1],
      padding: [{1, 1}],
      input_permutation: [0, 2, 1],
      kernel_permutation: [0, 2, 1],
      output_permutation: [0, 2, 1]
    )
  end

  defnp conv2d_dw_3x3_s1(x, k) do
    Nx.conv(x, k, strides: [1, 1], padding: :same, feature_group_size: 16)
  end

  defnp conv2d_dw_3x3_s2(x, k) do
    Nx.conv(x, k, strides: [2, 2], padding: [{1, 1}, {1, 1}], feature_group_size: 16)
  end

  defnp conv2d_dw_5x5_dil(x, k) do
    Nx.conv(x, k,
      strides: [1, 1],
      padding: [{1, 2}, {2, 1}],
      kernel_dilation: [2, 2],
      feature_group_size: 8
    )
  end

  defnp conv2d_grouped_fallback(x, k) do
    Nx.conv(x, k, strides: [1, 1], padding: [{1, 1}, {1, 1}], feature_group_size: 2)
  end

  defnp conv2d_dilated_fallback(x, k) do
    Nx.conv(x, k, strides: [1, 1], padding: [{2, 2}, {2, 2}], kernel_dilation: [2, 2])
  end

  defnp(mm_nn(a, b), do: Nx.dot(a, b))
  defnp(mm_nt(a, b), do: Nx.dot(a, [1], b, [1]))
  defnp(mm_bias(a, b, bias), do: Nx.add(Nx.dot(a, b), bias))
  defnp(bmm_nn(a, b), do: Nx.dot(a, [2], [0], b, [1], [0]))
  defnp(bmm_nt(a, b), do: Nx.dot(a, [2], [0], b, [2], [0]))

  defp fp8_dot_fun(out_shape, out_type, transpose_b?) do
    c2 = if transpose_b?, do: [1], else: [0]
    out_tmpl = Nx.template(out_shape, out_type)
    fn a, b -> Nx.Defn.Expr.dot(out_tmpl, a, [1], [], b, c2, []) end
  end

  defp fp8_bmm_fun(out_shape, out_type, transpose_b?) do
    c2 = if transpose_b?, do: [2], else: [1]
    out_tmpl = Nx.template(out_shape, out_type)
    fn a, b -> Nx.Defn.Expr.dot(out_tmpl, a, [2], [0], b, c2, [0]) end
  end

  defp rand_normal(key, mean, std, shape, dtype) do
    {t, next_key} = Nx.Random.normal(key, mean, std, shape: shape, type: :f32)
    {Nx.as_type(t, dtype), next_key}
  end

  defp ref_eval(fun, args) do
    f32_args =
      Enum.map(args, fn t ->
        if Nx.type(t) in [{:f, 16}, {:bf, 16}, {:f8_e4m3fn, 8}, {:f, 8}],
          do: Nx.as_type(t, :f32),
          else: t
      end)

    Nx.Defn.jit_apply(fun, f32_args, compiler: Nx.Defn.Evaluator)
  end

  defp assert_close(actual, expected, tol) do
    a = actual |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    e = expected |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    diff = a |> Nx.subtract(e) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
    assert diff <= tol, "expected max abs diff <= #{tol}, got #{diff}"
  end

  describe "graph transpose absorption and GPU codegen" do
    test "absorbs RHS transpose into 2D dot, fused epilogue, and batched dot" do
      a = Nx.template({32, 64}, :f16)
      b = Nx.template({48, 64}, :f16)
      bias = Nx.template({48}, :f16)

      g_dot = DarkFlameMaster.to_graph(&dot_rhs_t/2, [a, b], device: :gpu)
      assert [{:dot, %{c2: [1]}}] = g_dot.stages

      g_fused = DarkFlameMaster.to_graph(&dot_rhs_t_bias_relu/3, [a, b, bias], device: :gpu)
      assert [{:dot_fused, %{dot: %{c2: [1]}}}] = g_fused.stages

      ba = Nx.template({4, 16, 32}, :f32)
      bb = Nx.template({4, 24, 32}, :f32)
      g_bmm = DarkFlameMaster.to_graph(&bmm_rhs_t/2, [ba, bb], device: :gpu)
      assert [{:dot, %{c2: [2]}}] = g_bmm.stages

      # Shared transpose used as both LHS and RHS must NOT be dropped
      sq = Nx.template({16, 16}, :f32)
      g_self = DarkFlameMaster.to_graph(&dot_self_t/1, [sq], device: :gpu)
      assert Enum.any?(g_self.stages, &match?({:transpose, _}, &1))
    end

    test "emits tiled transpose, fast conv paths, and FP8 GPU GEMM codegen" do
      # 4D NCHW -> NHWC collapses into batched 2D tiled transpose
      t4 = Nx.template({8, 32, 28, 28}, :f16)

      tr_src =
        DarkFlameMaster.to_graph(&tr_4d_nchw_nhwc/1, [t4], device: :gpu) |> Codegen.GPU.generate()

      assert tr_src =~ "_dfm_gpu_transpose_tiled["

      # 4D [B, H, S, D] -> [B, S, H, D] f16 emits 128-bit width=8 vectorized copy
      t4_att = Nx.template({2, 8, 32, 64}, :f16)

      att_src =
        DarkFlameMaster.to_graph(&tr_4d_0213/1, [t4_att], device: :gpu) |> Codegen.GPU.generate()

      assert att_src =~ "width=8"

      # Depthwise Conv2D emits shared-memory halo-tiled kernel
      xdw = Nx.template({4, 16, 28, 28}, :f16)
      kdw = Nx.template({16, 1, 3, 3}, :f16)

      dw_src =
        DarkFlameMaster.to_graph(&conv2d_dw_3x3_s1/2, [xdw, kdw], device: :gpu)
        |> Codegen.GPU.generate()

      assert dw_src =~ "_dw("
      assert dw_src =~ "stack_allocation["

      # Standard 3x3 Conv2D emits implicit GEMM (or apple_fb im2col)
      x3 = Nx.template({4, 32, 28, 28}, :f16)
      k3 = Nx.template({32, 32, 3, 3}, :f16)

      c3_src =
        DarkFlameMaster.to_graph(&conv2d_3x3_same/2, [x3, k3], device: :gpu)
        |> Codegen.GPU.generate()

      if DarkFlameMaster.Toolchain.apple_fallback_gpu?() do
        assert c3_src =~ "_dfm_gpu_conv_nhwc_im2col["
      else
        assert c3_src =~ "enqueue_apple_conv2d["
        assert c3_src =~ "_dfm_gpu_conv_nhwc_im2col["
      end

      # FP8 GEMM emits native arch guard + sm_89 cuBLASLt vendor_matmul + Float16 fallback cast
      fa = Nx.template({64, 64}, :f8_e4m3fn)
      fb = Nx.template({64, 64}, :f8_e4m3fn)

      fp8_src =
        DarkFlameMaster.to_graph(&mm_nn/2, [fa, fb], device: :gpu) |> Codegen.GPU.generate()

      if not DarkFlameMaster.Toolchain.apple_fallback_gpu?() do
        assert fp8_src =~ "vendor_matmul[transpose_b=True]"
      end

      assert fp8_src =~ "_dfm_gpu_fp8_to_f16["
      assert fp8_src =~ "_dfm_gpu_f16_to_out["
    end

    test "routes Hopper sm_90 FP8 NN/NT aligned vs unaligned GEMM and zero-fills K == 0 FP8 GEMM/BMM" do
      fa = Nx.template({64, 64}, :f8_e4m3fn)
      fb = Nx.template({64, 64}, :f8_e4m3fn)
      opts_sm90 = [target_accelerator: "sm_90a", apple_metal4_mma: false]

      if not DarkFlameMaster.Toolchain.apple_fallback_gpu?() do
        # Aligned sm_90 FP8 NN (-> f8, bf16, f16, f32) and NT (-> f16, f32) route via cuBLASLt vendor_matmul
        for {out_type, transpose_b?} <- [
              {:f8_e4m3fn, false},
              {:bf16, false},
              {:f16, false},
              {:f32, false},
              {:f16, true},
              {:f32, true}
            ] do
          fun = fp8_dot_fun({64, 64}, out_type, transpose_b?)

          src =
            DarkFlameMaster.to_graph(fun, [fa, fb], device: :gpu)
            |> Codegen.GPU.generate(opts_sm90)

          assert src =~ "vendor_matmul[transpose_b=True]"
          assert src =~ ~s|_accelerator_arch() == "nvidia:sm_90"|

          if not transpose_b? do
            assert src =~ "_dfm_gpu_transpose_tiled["
          else
            refute src =~ "_dfm_gpu_transpose_tiled["
          end
        end

        # Aligned sm_90 FP8 NT (-> f8, bf16) keeps native WGMMA matmul[transpose_b=True] while excluding sm_90 from cuBLASLt elif
        for out_type <- [:f8_e4m3fn, :bf16] do
          fun = fp8_dot_fun({64, 64}, out_type, true)

          src =
            DarkFlameMaster.to_graph(fun, [fa, fb], device: :gpu)
            |> Codegen.GPU.generate(opts_sm90)

          assert src =~ "matmul[transpose_b=True]"
          assert src =~ ~s|elif (_accelerator_arch() == "nvidia:sm_90"|
          # cuBLASLt elif for sm_89/sm_120/sm_121 must NOT match sm_90
          [elif_vendor | _] = Regex.run(~r/elif[^\n]*sm_89[^\n]*/, src)
          refute elif_vendor =~ "sm_90"
        end

        # Unaligned shapes bypass cuBLASLt vendor_matmul
        fu_a = Nx.template({37, 65}, :f8_e4m3fn)
        fu_b = Nx.template({65, 43}, :f8_e4m3fn)

        for out_type <- [:f32, :bf16, :f16] do
          fun = fp8_dot_fun({37, 43}, out_type, false)

          src =
            DarkFlameMaster.to_graph(fun, [fu_a, fu_b], device: :gpu)
            |> Codegen.GPU.generate(opts_sm90)

          refute src =~ "vendor_matmul[transpose_b=True]"
        end
      end

      # K == 0 FP8 2D GEMM and batched GEMM emit enqueue_memset zero-fill rather than unguarded skip
      src_2d_k0 =
        DarkFlameMaster.to_graph(
          fp8_dot_fun({2, 3}, :f32, false),
          [Nx.template({2, 0}, :f8_e4m3fn), Nx.template({0, 3}, :f8_e4m3fn)],
          device: :gpu
        )
        |> Codegen.GPU.generate(opts_sm90)

      assert src_2d_k0 =~ "enqueue_memset("
      refute src_2d_k0 =~ "vendor_matmul["
      refute src_2d_k0 =~ "_dfm_gpu_fp8_to_f32["

      src_bmm_k0 =
        DarkFlameMaster.to_graph(
          fp8_bmm_fun({4, 2, 3}, :f32, false),
          [Nx.template({4, 2, 0}, :f8_e4m3fn), Nx.template({4, 0, 3}, :f8_e4m3fn)],
          device: :gpu
        )
        |> Codegen.GPU.generate(opts_sm90)

      assert src_bmm_k0 =~ "enqueue_memset("
      refute src_bmm_k0 =~ "_dfm_gpu_fp8_to_f32["
    end
  end

  describe "GPU transpose fast paths" do
    @tag :gpu
    test "tiled 2D/3D/4D and vectorized transposes match reference for f32, f16, bf16" do
      key = Nx.Random.key(701)

      for dt <- [:f32, :f16, :bf16] do
        # Odd non-tile-multiple shapes exercise partial-tile boundary checks
        {m2, key} = rand_normal(key, 0.0, 1.0, {37, 53}, dt)
        {m3, key} = rand_normal(key, 0.0, 1.0, {5, 19, 41}, dt)
        {m4, key} = rand_normal(key, 0.0, 1.0, {3, 17, 13, 19}, dt)
        {m4h, key} = rand_normal(key, 0.0, 1.0, {3, 13, 19, 17}, dt)
        {m4a, key} = rand_normal(key, 0.0, 1.0, {2, 6, 17, 32}, dt)
        {m4p, _key} = rand_normal(key, 0.0, 1.0, {3, 5, 7, 11}, dt)

        for {fun, inp} <- [
              {&tr_2d/1, m2},
              {&tr_3d_021/1, m3},
              {&tr_4d_nchw_nhwc/1, m4},
              {&tr_4d_nhwc_nchw/1, m4h},
              {&tr_4d_0213/1, m4a},
              {&tr_4d_2301/1, m4p}
            ] do
          out = Nx.Defn.jit_apply(fun, [inp], compiler: DarkFlameMaster, device: :gpu)
          assert Nx.type(out) == Nx.type(inp)
          assert_close(out, ref_eval(fun, [inp]), 0.0)
        end
      end
    end

    @tag :gpu
    test "absorbed RHS transpose in dot and shared self-transpose dot match reference" do
      key = Nx.Random.key(702)
      {a, key} = rand_normal(key, 0.0, 0.25, {48, 64}, :f16)
      {b, key} = rand_normal(key, 0.0, 0.25, {32, 64}, :f16)
      {bias, key} = rand_normal(key, 0.0, 0.1, {32}, :f16)

      out1 = Nx.Defn.jit_apply(&dot_rhs_t/2, [a, b], compiler: DarkFlameMaster, device: :gpu)
      assert_close(out1, ref_eval(&dot_rhs_t/2, [a, b]), 0.02)

      out2 =
        Nx.Defn.jit_apply(&dot_rhs_t_bias_relu/3, [a, b, bias],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      assert_close(out2, ref_eval(&dot_rhs_t_bias_relu/3, [a, b, bias]), 0.02)

      {sq, _} = rand_normal(key, 0.0, 0.25, {24, 24}, :f32)
      ref3 = ref_eval(&dot_self_t/1, [sq])
      out3 = Nx.Defn.jit_apply(&dot_self_t/1, [sq], compiler: DarkFlameMaster, device: :gpu)
      assert_close(out3, ref3, 2.0e-3)

      out3_strict =
        Nx.Defn.jit_apply(&dot_self_t/1, [sq],
          compiler: DarkFlameMaster,
          device: :gpu,
          allow_tf32: false
        )

      assert_close(out3_strict, ref3, 1.0e-4)
    end
  end

  describe "GPU convolution fast paths" do
    for {dt, tol} <- [{:f32, 3.0e-3}, {:f16, 0.02}, {:bf16, 0.08}] do
      @tag :gpu
      test "1x1 pointwise and Conv1D match reference (#{dt})" do
        dt = unquote(dt)
        tol = unquote(tol)
        key = Nx.Random.key(801)

        # 1x1 pointwise (NCHW and NHWC)
        {x1, key} = rand_normal(key, 0.0, 0.25, {4, 32, 14, 14}, dt)
        {k1, key} = rand_normal(key, 0.0, 0.25, {48, 32, 1, 1}, dt)

        out_1x1 =
          Nx.Defn.jit_apply(&conv2d_1x1_nchw/2, [x1, k1], compiler: DarkFlameMaster, device: :gpu)

        assert_close(out_1x1, ref_eval(&conv2d_1x1_nchw/2, [x1, k1]), tol)

        x1_nhwc = Nx.transpose(x1, axes: [0, 2, 3, 1])
        k1_ohwi = Nx.transpose(k1, axes: [0, 2, 3, 1])

        out_1x1_nhwc =
          Nx.Defn.jit_apply(&conv2d_1x1_nhwc/2, [x1_nhwc, k1_ohwi],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert_close(out_1x1_nhwc, ref_eval(&conv2d_1x1_nhwc/2, [x1_nhwc, k1_ohwi]), tol)

        # Conv1D (NCL stride 2 and NLC stride 1)
        {x1d, key} = rand_normal(key, 0.0, 0.2, {3, 16, 65}, dt)
        {k1d, _key} = rand_normal(key, 0.0, 0.2, {32, 16, 3}, dt)

        out_1d =
          Nx.Defn.jit_apply(&conv1d_s2_pad1/2, [x1d, k1d],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert_close(out_1d, ref_eval(&conv1d_s2_pad1/2, [x1d, k1d]), tol)

        x1d_nlc = Nx.transpose(x1d, axes: [0, 2, 1])
        k1d_olc = Nx.transpose(k1d, axes: [0, 2, 1])

        out_1d_nlc =
          Nx.Defn.jit_apply(&conv1d_nlc/2, [x1d_nlc, k1d_olc],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert_close(out_1d_nlc, ref_eval(&conv1d_nlc/2, [x1d_nlc, k1d_olc]), tol)
      end

      @tag :gpu
      test "3x3/5x5 Conv2D and NHWC/HWIO match reference (#{dt})" do
        dt = unquote(dt)
        tol = unquote(tol)
        key = Nx.Random.key(811)

        # 3x3 Conv2D stride 1, stride 2, and odd channels + NHWC/HWIO
        {x3, key} = rand_normal(key, 0.0, 0.2, {2, 16, 15, 17}, dt)
        {k3, key} = rand_normal(key, 0.0, 0.2, {24, 16, 3, 3}, dt)

        out_3s1 =
          Nx.Defn.jit_apply(&conv2d_3x3_same/2, [x3, k3], compiler: DarkFlameMaster, device: :gpu)

        assert_close(out_3s1, ref_eval(&conv2d_3x3_same/2, [x3, k3]), tol)

        out_3s2 =
          Nx.Defn.jit_apply(&conv2d_3x3_s2/2, [x3, k3], compiler: DarkFlameMaster, device: :gpu)

        assert_close(out_3s2, ref_eval(&conv2d_3x3_s2/2, [x3, k3]), tol)

        {x_nhwc, key} = rand_normal(key, 0.0, 0.2, {2, 11, 13, 3}, dt)
        {k_hwio, key} = rand_normal(key, 0.0, 0.2, {3, 3, 3, 7}, dt)

        out_nhwc =
          Nx.Defn.jit_apply(&conv2d_3x3_nhwc_hwio/2, [x_nhwc, k_hwio],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert_close(out_nhwc, ref_eval(&conv2d_3x3_nhwc_hwio/2, [x_nhwc, k_hwio]), tol)

        # 5x5 valid Conv2D
        {k5, _key} = rand_normal(key, 0.0, 0.15, {12, 16, 5, 5}, dt)

        out_5 =
          Nx.Defn.jit_apply(&conv2d_5x5_valid/2, [x3, k5],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert_close(out_5, ref_eval(&conv2d_5x5_valid/2, [x3, k5]), tol)
      end
    end

    @tag :gpu
    test "halo-tiled depthwise Conv2D and fallback grouped/dilated Conv2D match reference" do
      key = Nx.Random.key(802)

      for {dt, tol, dilated_tol} <- [
            {:f32, 1.0e-4, 3.0e-3},
            {:f16, 0.02, 0.02},
            {:bf16, 0.08, 0.08}
          ] do
        {xdw, key} = rand_normal(key, 0.0, 0.4, {3, 16, 21, 23}, dt)
        {kdw3, key} = rand_normal(key, 0.0, 0.4, {16, 1, 3, 3}, dt)

        out_s1 =
          Nx.Defn.jit_apply(&conv2d_dw_3x3_s1/2, [xdw, kdw3],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert_close(out_s1, ref_eval(&conv2d_dw_3x3_s1/2, [xdw, kdw3]), tol)

        out_s2 =
          Nx.Defn.jit_apply(&conv2d_dw_3x3_s2/2, [xdw, kdw3],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert_close(out_s2, ref_eval(&conv2d_dw_3x3_s2/2, [xdw, kdw3]), tol)

        {xdw5, key} = rand_normal(key, 0.0, 0.3, {2, 8, 19, 17}, dt)
        {kdw5, key} = rand_normal(key, 0.0, 0.3, {8, 1, 5, 5}, dt)

        out_dil =
          Nx.Defn.jit_apply(&conv2d_dw_5x5_dil/2, [xdw5, kdw5],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert_close(out_dil, ref_eval(&conv2d_dw_5x5_dil/2, [xdw5, kdw5]), tol)

        # Fallback grouped and dilated non-DW conv with Float32 accumulation
        {xg, key} = rand_normal(key, 0.0, 0.25, {2, 8, 11, 11}, dt)
        {kg, key} = rand_normal(key, 0.0, 0.25, {12, 4, 3, 3}, dt)

        out_grp =
          Nx.Defn.jit_apply(&conv2d_grouped_fallback/2, [xg, kg],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert_close(out_grp, ref_eval(&conv2d_grouped_fallback/2, [xg, kg]), tol)

        {kd, _key} = rand_normal(key, 0.0, 0.25, {12, 8, 3, 3}, dt)

        ref_df = ref_eval(&conv2d_dilated_fallback/2, [xg, kd])

        out_df =
          Nx.Defn.jit_apply(&conv2d_dilated_fallback/2, [xg, kd],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert_close(out_df, ref_df, dilated_tol)

        if dt == :f32 do
          out_df_strict =
            Nx.Defn.jit_apply(&conv2d_dilated_fallback/2, [xg, kd],
              compiler: DarkFlameMaster,
              device: :gpu,
              allow_tf32: false
            )

          assert_close(out_df_strict, ref_df, 1.0e-4)
        end
      end
    end

    @tag :gpu
    test "dynamic batch Conv2D and Depthwise Conv2D work on GPU" do
      key = Nx.Random.key(803)
      dyn_x = DarkFlameMaster.dyn({:b, 16, 14, 14}, :f16)
      k3 = Nx.template({24, 16, 3, 3}, :f16)
      kdw = Nx.template({16, 1, 3, 3}, :f16)

      fn_3x3 = DarkFlameMaster.compile(&conv2d_3x3_same/2, [dyn_x, k3], device: :gpu)
      fn_dw = DarkFlameMaster.compile(&conv2d_dw_3x3_s1/2, [dyn_x, kdw], device: :gpu)

      {w3, key} = rand_normal(key, 0.0, 0.2, {24, 16, 3, 3}, :f16)
      {wdw, key} = rand_normal(key, 0.0, 0.3, {16, 1, 3, 3}, :f16)

      for batch <- [1, 4] do
        {x, _} = rand_normal(key, 0.0, 0.2, {batch, 16, 14, 14}, :f16)
        assert_close(fn_3x3.(x, w3), ref_eval(&conv2d_3x3_same/2, [x, w3]), 0.02)
        assert_close(fn_dw.(x, wdw), ref_eval(&conv2d_dw_3x3_s1/2, [x, wdw]), 0.02)
      end
    end
  end

  describe "FP8 (f8_e4m3fn and f8 E5M2) hardware GPU GEMM" do
    for {dt, tol} <- [{:f8_e4m3fn, 0.5}, {:f8, 1.0}] do
      @tag :gpu
      test "2D NN/NT and batched NN/NT FP8 GEMM match f32 reference (#{dt})" do
        dt = unquote(dt)
        tol = unquote(tol)
        key = Nx.Random.key(901)

        # Non-aligned shapes + standard shapes
        {a, key} = rand_normal(key, 0.0, 0.25, {37, 65}, dt)
        {b, key} = rand_normal(key, 0.0, 0.25, {65, 43}, dt)
        {bt, key} = rand_normal(key, 0.0, 0.25, {43, 65}, dt)

        out_nn = Nx.Defn.jit_apply(&mm_nn/2, [a, b], compiler: DarkFlameMaster, device: :gpu)
        assert Nx.type(out_nn) == Nx.type(a)
        assert_close(out_nn, Nx.as_type(ref_eval(&mm_nn/2, [a, b]), dt), tol)

        out_nt = Nx.Defn.jit_apply(&mm_nt/2, [a, bt], compiler: DarkFlameMaster, device: :gpu)
        assert Nx.type(out_nt) == Nx.type(a)
        assert_close(out_nt, Nx.as_type(ref_eval(&mm_nt/2, [a, bt]), dt), tol)

        out_abs =
          Nx.Defn.jit_apply(&dot_rhs_t/2, [a, bt], compiler: DarkFlameMaster, device: :gpu)

        assert_close(out_abs, Nx.as_type(ref_eval(&dot_rhs_t/2, [a, bt]), dt), tol)

        {ba, key} = rand_normal(key, 0.0, 0.2, {4, 32, 64}, dt)
        {bb, key} = rand_normal(key, 0.0, 0.2, {4, 64, 48}, dt)
        {bbt, _key} = rand_normal(key, 0.0, 0.2, {4, 48, 64}, dt)

        out_bnn = Nx.Defn.jit_apply(&bmm_nn/2, [ba, bb], compiler: DarkFlameMaster, device: :gpu)
        assert Nx.type(out_bnn) == Nx.type(ba)
        assert_close(out_bnn, Nx.as_type(ref_eval(&bmm_nn/2, [ba, bb]), dt), tol)

        out_bnt = Nx.Defn.jit_apply(&bmm_nt/2, [ba, bbt], compiler: DarkFlameMaster, device: :gpu)
        assert Nx.type(out_bnt) == Nx.type(ba)
        assert_close(out_bnt, Nx.as_type(ref_eval(&bmm_nt/2, [ba, bbt]), dt), tol)

        # K == 0 nonempty outputs must be zero-filled on both 2D and batched FP8 GEMM
        a0 = Nx.broadcast(Nx.tensor(0.0, type: dt), {2, 0})
        b0 = Nx.broadcast(Nx.tensor(0.0, type: dt), {0, 3})
        bt0 = Nx.broadcast(Nx.tensor(0.0, type: dt), {3, 0})
        zero_2d = Nx.broadcast(Nx.tensor(0.0, type: :f32), {2, 3})

        for {fun, rhs} <- [
              {&mm_nn/2, b0},
              {&mm_nt/2, bt0},
              {fp8_dot_fun({2, 3}, :f32, false), b0}
            ] do
          out0 = Nx.Defn.jit_apply(fun, [a0, rhs], compiler: DarkFlameMaster, device: :gpu)
          assert_close(out0, zero_2d, 0.0)
        end

        ba0 = Nx.broadcast(Nx.tensor(0.0, type: dt), {4, 2, 0})
        bb0 = Nx.broadcast(Nx.tensor(0.0, type: dt), {4, 0, 3})
        bbt0 = Nx.broadcast(Nx.tensor(0.0, type: dt), {4, 3, 0})
        zero_3d = Nx.broadcast(Nx.tensor(0.0, type: :f32), {4, 2, 3})

        for {fun, rhs} <- [
              {&bmm_nn/2, bb0},
              {&bmm_nt/2, bbt0},
              {fp8_bmm_fun({4, 2, 3}, :f32, false), bb0}
            ] do
          out_b0 = Nx.Defn.jit_apply(fun, [ba0, rhs], compiler: DarkFlameMaster, device: :gpu)
          assert_close(out_b0, zero_3d, 0.0)
        end
      end
    end

    @tag :gpu
    test "large 2048x2048 f32 GEMM (no-split-K Apple fast path) matches reference" do
      # Analytical rank-1 / structured matrices verify exactness without slow f32 CPU Evaluator on 2048^3
      a = Nx.broadcast(Nx.tensor(0.25, type: :f32), {2048, 64})
      b = Nx.broadcast(Nx.tensor(0.5, type: :f32), {64, 2048})
      out = Nx.Defn.jit_apply(&mm_nn/2, [a, b], compiler: DarkFlameMaster, device: :gpu)
      expected = Nx.broadcast(Nx.tensor(8.0, type: :f32), {2048, 2048})
      assert_close(out, expected, 1.0e-4)

      bt = Nx.broadcast(Nx.tensor(0.5, type: :f32), {2048, 64})
      out_nt = Nx.Defn.jit_apply(&mm_nt/2, [a, bt], compiler: DarkFlameMaster, device: :gpu)
      assert_close(out_nt, expected, 1.0e-4)
    end
  end

  describe "strict IEEE f32 mode (allow_tf32: false)" do
    test "routes f32 MatMul and Conv2D to strict IEEE codegen paths" do
      a = Nx.template({256, 256}, :f32)
      b = Nx.template({256, 256}, :f32)
      mm_src = DarkFlameMaster.to_mojo(&mm_nn/2, [a, b], device: :gpu, allow_tf32: false)

      assert mm_src =~ "enqueue_apple_matmul_8x8["
      refute mm_src =~ "enqueue_apple_matmul["

      if not DarkFlameMaster.Toolchain.apple_fallback_gpu?() do
        assert mm_src =~ "vendor_blas.matmul[use_tf32=False]"
        assert mm_src =~ "_dfm_apple_gemm_fb[DType.float32,"
      end

      x3 = Nx.template({2, 32, 16, 16}, :f32)
      k3 = Nx.template({32, 32, 3, 3}, :f32)

      c3_src =
        DarkFlameMaster.to_mojo(&conv2d_3x3_same/2, [x3, k3], device: :gpu, allow_tf32: false)

      refute c3_src =~ "enqueue_apple_conv2d["
      refute c3_src =~ "conv_gpu["
      refute c3_src =~ "_dfm_gpu_conv_nhwc_im2col["

      k1 = Nx.template({64, 32, 1, 1}, :f32)

      c1_src =
        DarkFlameMaster.to_mojo(&conv2d_1x1_nchw/2, [x3, k1], device: :gpu, allow_tf32: false)

      assert c1_src =~ "enqueue_apple_matmul_8x8["
      refute c1_src =~ "enqueue_apple_conv2d["
    end

    @tag :gpu
    test "matches Nx.Defn.Evaluator within 1.0e-5 on 0.1-valued f32 MatMul, dot_fused, BMM, and Conv2D" do
      a = Nx.broadcast(Nx.tensor(0.1, type: :f32), {256, 256})
      b = Nx.broadcast(Nx.tensor(0.1, type: :f32), {256, 256})
      bias = Nx.broadcast(Nx.tensor(0.1, type: :f32), {256})
      ba = Nx.broadcast(Nx.tensor(0.1, type: :f32), {2, 64, 64})
      bb = Nx.broadcast(Nx.tensor(0.1, type: :f32), {2, 64, 64})
      x3 = Nx.broadcast(Nx.tensor(0.1, type: :f32), {2, 32, 16, 16})
      k3 = Nx.broadcast(Nx.tensor(0.1, type: :f32), {32, 32, 3, 3})
      k1 = Nx.broadcast(Nx.tensor(0.1, type: :f32), {64, 32, 1, 1})

      strict_opts = [compiler: DarkFlameMaster, device: :gpu, allow_tf32: false]

      out_mm = Nx.Defn.jit_apply(&mm_nn/2, [a, b], strict_opts)
      assert_close(out_mm, ref_eval(&mm_nn/2, [a, b]), 1.0e-5)

      out_fused = Nx.Defn.jit_apply(&mm_bias/3, [a, b, bias], strict_opts)
      assert_close(out_fused, ref_eval(&mm_bias/3, [a, b, bias]), 1.0e-5)

      out_bmm = Nx.Defn.jit_apply(&bmm_nn/2, [ba, bb], strict_opts)
      assert_close(out_bmm, ref_eval(&bmm_nn/2, [ba, bb]), 1.0e-5)

      out_c3 = Nx.Defn.jit_apply(&conv2d_3x3_same/2, [x3, k3], strict_opts)
      assert_close(out_c3, ref_eval(&conv2d_3x3_same/2, [x3, k3]), 1.0e-5)

      out_c1 = Nx.Defn.jit_apply(&conv2d_1x1_nchw/2, [x3, k1], strict_opts)
      assert_close(out_c1, ref_eval(&conv2d_1x1_nchw/2, [x3, k1]), 1.0e-5)
    end
  end

  defnp(cpu_reduce_sum_all(x), do: Nx.sum(x))
  defnp(cpu_reduce_max_all(x), do: Nx.reduce_max(x))
  defnp(cpu_reduce_min_all(x), do: Nx.reduce_min(x))
  defnp(cpu_reduce_sum_rows(x), do: Nx.sum(x, axes: [1]))
  defnp(cpu_reduce_max_rows(x), do: Nx.reduce_max(x, axes: [1]))
  defnp(cpu_reduce_min_rows(x), do: Nx.reduce_min(x, axes: [1]))

  defnp cpu_mlp_dot_gelu(a, b) do
    y = Nx.dot(a, b)
    c = 0.7978845608028654
    0.5 * y * (1.0 + Nx.tanh(c * (y + 0.044715 * Nx.pow(y, 3.0))))
  end

  describe "CPU parallel Conv2D, tiled Transpose, Reduce, and multi-stage elementwise fast paths" do
    test "emits im2col+matmul Conv2D, tiled Transpose, parallel Reduce, and parallel multi-stage SIMD" do
      xc = Nx.template({2, 16, 20, 20}, :f32)
      kc = Nx.template({16, 16, 3, 3}, :f32)
      conv_src = DarkFlameMaster.to_mojo(&conv2d_3x3_same/2, [xc, kc], device: :cpu)
      assert conv_src =~ "_pw_im2c_"
      assert conv_src =~ "matmul"
      refute conv_src =~ "num_physical_cores"
      refute conv_src =~ "parallelize("

      tr_src = DarkFlameMaster.to_mojo(&tr_2d/1, [Nx.template({130, 130}, :f32)], device: :cpu)
      assert tr_src =~ "tiled CPU transpose"
      assert tr_src =~ "_dfm_cpu_par_range("
      refute tr_src =~ "num_physical_cores"
      refute tr_src =~ "parallelize("

      small_tr_src =
        DarkFlameMaster.to_mojo(&tr_2d/1, [Nx.template({16, 16}, :f32)], device: :cpu)

      assert small_tr_src =~ "tiled CPU transpose"
      refute small_tr_src =~ "_dfm_cpu_par_range("

      red_src =
        DarkFlameMaster.to_mojo(&cpu_reduce_sum_all/1, [Nx.template({40_000}, :f32)],
          device: :cpu
        )

      assert red_src =~ "_dfm_cpu_par_range("
      refute red_src =~ "num_physical_cores"

      mlp_src =
        DarkFlameMaster.to_mojo(
          &cpu_mlp_dot_gelu/2,
          [Nx.template({192, 192}, :f32), Nx.template({192, 192}, :f32)],
          device: :cpu
        )

      assert mlp_src =~ "_dfm_cpu_par_range("
      refute mlp_src =~ "num_physical_cores"
    end

    for {dt, tol} <- [{:f32, 1.0e-3}, {:f16, 3.0e-2}, {:bf16, 1.5e-1}] do
      test "CPU im2col+matmul and parallel fallback Conv2D match reference (#{dt})" do
        dt = unquote(dt)
        tol = unquote(tol)
        key = Nx.Random.key(901)
        {x, key} = rand_normal(key, 0.0, 0.25, {2, 16, 18, 18}, dt)
        {k3, key} = rand_normal(key, 0.0, 0.25, {16, 16, 3, 3}, dt)

        for fun <- [&conv2d_3x3_same/2, &conv2d_3x3_s2/2, &conv2d_dilated_fallback/2] do
          out = Nx.Defn.jit_apply(fun, [x, k3], compiler: DarkFlameMaster, device: :cpu)
          assert Nx.type(out) == Nx.type(x)
          assert_close(out, ref_eval(fun, [x, k3]), tol)
        end

        # Grouped conv exercises the parallel general CPU conv fallback
        {kg, _} = rand_normal(key, 0.0, 0.25, {16, 8, 3, 3}, dt)

        out_g =
          Nx.Defn.jit_apply(&conv2d_grouped_fallback/2, [x, kg],
            compiler: DarkFlameMaster,
            device: :cpu
          )

        assert_close(out_g, ref_eval(&conv2d_grouped_fallback/2, [x, kg]), tol)
      end
    end

    test "CPU tiled 2D/3D and general 4D parallel Transpose match reference above threshold" do
      key = Nx.Random.key(902)
      {m2, key} = rand_normal(key, 0.0, 1.0, {130, 131}, :f32)
      {m3, key} = rand_normal(key, 0.0, 1.0, {4, 65, 67}, :f32)
      {m4, _key} = rand_normal(key, 0.0, 1.0, {2, 8, 32, 33}, :f32)

      for {fun, inp} <- [{&tr_2d/1, m2}, {&tr_3d_021/1, m3}, {&tr_4d_nchw_nhwc/1, m4}] do
        out = Nx.Defn.jit_apply(fun, [inp], compiler: DarkFlameMaster, device: :cpu)
        assert_close(out, ref_eval(fun, [inp]), 0.0)
      end
    end

    test "CPU parallel full and outer reductions match reference and preserve NaN semantics" do
      key = Nx.Random.key(903)
      {v, key} = rand_normal(key, 0.0, 1.0, {40_000}, :f32)
      {m, _key} = rand_normal(key, 0.0, 1.0, {128, 300}, :f32)

      for {fun, inp, tol} <- [
            {&cpu_reduce_sum_all/1, v, 5.0e-2},
            {&cpu_reduce_max_all/1, v, 0.0},
            {&cpu_reduce_min_all/1, v, 0.0},
            {&cpu_reduce_sum_rows/1, m, 1.0e-3},
            {&cpu_reduce_max_rows/1, m, 0.0},
            {&cpu_reduce_min_rows/1, m, 0.0}
          ] do
        out = Nx.Defn.jit_apply(fun, [inp], compiler: DarkFlameMaster, device: :cpu)
        assert_close(out, ref_eval(fun, [inp]), tol)
      end

      # Dynamic reductions cross both serial (< 32K) and parallel (>= 32K) paths and emit defensive identity fallbacks
      dyn_sum_all_src =
        DarkFlameMaster.to_mojo(&cpu_reduce_sum_all/1, [DarkFlameMaster.dyn({:n}, :f32)],
          device: :cpu
        )

      assert dyn_sum_all_src =~ "else:\n        b_"

      dyn_sum_all =
        DarkFlameMaster.compile(&cpu_reduce_sum_all/1, [DarkFlameMaster.dyn({:n}, :f32)],
          device: :cpu
        )

      assert_close(dyn_sum_all.(Nx.tensor([3.5], type: :f32)), Nx.tensor(3.5, type: :f32), 1.0e-5)
      assert_close(dyn_sum_all.(v), ref_eval(&cpu_reduce_sum_all/1, [v]), 5.0e-2)

      dyn_sum_rows_src =
        DarkFlameMaster.to_mojo(&cpu_reduce_sum_rows/1, [DarkFlameMaster.dyn({128, :n}, :f32)],
          device: :cpu
        )

      assert dyn_sum_rows_src =~ "elif _osz_"

      dyn_sum_rows =
        DarkFlameMaster.compile(&cpu_reduce_sum_rows/1, [DarkFlameMaster.dyn({128, :n}, :f32)],
          device: :cpu
        )

      assert_close(dyn_sum_rows.(m), ref_eval(&cpu_reduce_sum_rows/1, [m]), 1.0e-3)

      # NaN propagation across worker shards (start, middle, end positions)
      nan_f32 = Nx.Constants.nan(:f32)

      for idx <- [0, 19_999, 39_999] do
        v_nan = Nx.indexed_put(v, Nx.tensor([[idx]]), Nx.reshape(nan_f32, {1}))

        for fun <- [&cpu_reduce_max_all/1, &cpu_reduce_min_all/1] do
          out = Nx.Defn.jit_apply(fun, [v_nan], compiler: DarkFlameMaster, device: :cpu)
          assert Nx.is_nan(out) |> Nx.to_number() == 1
        end
      end

      m_nan = Nx.indexed_put(m, Nx.tensor([[73, 151]]), Nx.reshape(nan_f32, {1}))

      for fun <- [&cpu_reduce_max_rows/1, &cpu_reduce_min_rows/1] do
        out = Nx.Defn.jit_apply(fun, [m_nan], compiler: DarkFlameMaster, device: :cpu)
        assert Nx.is_nan(out[73]) |> Nx.to_number() == 1
        assert Nx.is_nan(out[72]) |> Nx.to_number() == 0
      end
    end

    test "CPU multi-stage parallel fused elementwise matches reference above 32K elements" do
      key = Nx.Random.key(904)
      {a, key} = rand_normal(key, 0.0, 0.1, {192, 192}, :f32)
      {b, _key} = rand_normal(key, 0.0, 0.1, {192, 192}, :f32)

      out =
        Nx.Defn.jit_apply(&cpu_mlp_dot_gelu/2, [a, b], compiler: DarkFlameMaster, device: :cpu)

      assert_close(out, ref_eval(&cpu_mlp_dot_gelu/2, [a, b]), 1.0e-3)
    end
  end
end
