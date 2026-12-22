defmodule DarkFlameMaster.HalfPrecisionFastPathTest do
  use ExUnit.Case, async: false

  import Nx.Defn

  alias DarkFlameMaster.Codegen

  defnp(gemm_nn(a, b), do: Nx.dot(a, b))

  defnp(gemm_nt(a, b), do: Nx.dot(a, [1], b, [1]))

  defnp gemm_bias_silu(x, w, b) do
    h = Nx.dot(x, w) + b
    h * Nx.sigmoid(h)
  end

  defnp gemm_nt_bias_relu(x, w, b) do
    h = Nx.dot(x, [1], w, [1]) + b
    Nx.max(h, Nx.as_type(0.0, Nx.type(h)))
  end

  defnp(bmm_nn(a, b), do: Nx.dot(a, [2], [0], b, [1], [0]))

  defnp(bmm_nt(a, b), do: Nx.dot(a, [2], [0], b, [2], [0]))

  defnp rms_norm_gamma(x, gamma) do
    sq_mean = Nx.sum(x * x, axes: [-1], keep_axes: true) / Nx.axis_size(x, -1)
    x * Nx.rsqrt(sq_mean + 1.0e-5) * gamma
  end

  defnp l2_norm(x) do
    sq_sum = Nx.sum(x * x, axes: [-1], keep_axes: true)
    x * Nx.rsqrt(sq_sum + 1.0e-5)
  end

  defnp softmax_last(x) do
    m = Nx.reduce_max(x, axes: [-1], keep_axes: true)
    e = Nx.exp(x - m)
    e / Nx.sum(e, axes: [-1], keep_axes: true)
  end

  defnp masked_softmax_neginf(x, mask) do
    neg = Nx.Constants.neg_infinity(Nx.type(x))
    scaled = x * 0.125
    masked = Nx.select(mask, scaled, neg)
    softmax_last(masked)
  end

  defnp sdpa_causal_hsd_direct(q, k, v) do
    s = Nx.axis_size(q, 1)
    h = Nx.axis_size(q, 0)
    scores = Nx.dot(q, [2], [0], k, [2], [0]) * 0.125
    rows = Nx.iota({s, s}, axis: 0)
    cols = Nx.iota({s, s}, axis: 1)
    mask = Nx.greater_equal(rows, cols)
    neg = Nx.Constants.neg_infinity(Nx.type(q))
    masked = Nx.select(Nx.broadcast(mask, {h, s, s}), scores, neg)
    probs = softmax_last(masked)
    Nx.dot(probs, [2], [0], v, [1], [0])
  end

  defnp sdpa_causal_shd(q_shd, k_shd, v_shd) do
    s = Nx.axis_size(q_shd, 0)
    h = Nx.axis_size(q_shd, 1)
    q = Nx.transpose(q_shd, axes: [1, 0, 2])
    k = Nx.transpose(k_shd, axes: [1, 0, 2])
    v = Nx.transpose(v_shd, axes: [1, 0, 2])
    scores = Nx.dot(q, [2], [0], k, [2], [0]) * 0.125
    rows = Nx.iota({s, s}, axis: 0)
    cols = Nx.iota({s, s}, axis: 1)
    mask = Nx.greater_equal(rows, cols)
    neg = Nx.Constants.neg_infinity(Nx.type(q_shd))
    masked = Nx.select(Nx.broadcast(mask, {h, s, s}), scores, neg)
    probs = softmax_last(masked)
    out = Nx.dot(probs, [2], [0], v, [1], [0])
    Nx.transpose(out, axes: [1, 0, 2])
  end

  defnp sdpa_bidir_hds(q, k_t, v) do
    scores = Nx.dot(q, [2], [0], k_t, [1], [0]) * 0.125
    probs = softmax_last(scores)
    Nx.dot(probs, [2], [0], v, [1], [0])
  end

  defnp(sum_last(x), do: Nx.sum(x, axes: [-1]))

  defnp gelu_tanh(x) do
    c = Nx.as_type(0.7978845608028654, Nx.type(x))
    k = Nx.as_type(0.044715, Nx.type(x))
    half = Nx.as_type(0.5, Nx.type(x))
    one = Nx.as_type(1.0, Nx.type(x))
    half * x * (one + Nx.tanh(c * (x + k * x * x * x)))
  end

  defnp(sigmoid_op(x), do: Nx.sigmoid(x))

  defp rand_normal(key, mean, std, shape, dtype) do
    {t, next_key} = Nx.Random.normal(key, mean, std, shape: shape, type: :f32)
    {Nx.as_type(t, dtype), next_key}
  end

  defp ref_eval(fun, args) do
    f32_args =
      Enum.map(args, fn t ->
        if Nx.type(t) in [{:f, 16}, {:bf, 16}], do: Nx.as_type(t, :f32), else: t
      end)

    Nx.Defn.jit_apply(fun, f32_args, compiler: Nx.Defn.Evaluator)
  end

  defp max_abs_diff(actual, expected) do
    actual_f32 = actual |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    expected_f32 = expected |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)

    actual_f32
    |> Nx.subtract(expected_f32)
    |> Nx.abs()
    |> Nx.reduce_max()
    |> Nx.to_number()
  end

  defp assert_close(actual, expected, tol) do
    diff = max_abs_diff(actual, expected)

    assert diff <= tol,
           "expected max abs diff <= #{tol}, got #{diff} (actual type #{inspect(Nx.type(actual))})"
  end

  for {dtype, mm_tol, norm_tol} <- [{:f16, 0.02, 0.01}, {:bf16, 0.08, 0.03}] do
    describe "graph fusion and codegen (#{dtype})" do
      test "fuses dot_fused, rms_norm, softmax, and flash_attention for #{dtype}" do
        t = Nx.Type.normalize!(unquote(dtype))

        # 1. dot_fused (both NN and NT)
        x = Nx.template({32, 64}, unquote(dtype))
        w = Nx.template({64, 48}, unquote(dtype))
        w_t = Nx.template({48, 64}, unquote(dtype))
        b = Nx.template({48}, unquote(dtype))

        g_nn = DarkFlameMaster.to_graph(&gemm_bias_silu/3, [x, w, b], device: :gpu)
        assert [{:dot_fused, %{type: ^t}}] = g_nn.stages

        g_nt = DarkFlameMaster.to_graph(&gemm_nt_bias_relu/3, [x, w_t, b], device: :gpu)
        assert [{:dot_fused, %{type: ^t, dot: %{c2: [1]}}}] = g_nt.stages

        # 2. rms_norm and softmax fuse on BOTH CPU and GPU
        xr = Nx.template({16, 64}, unquote(dtype))
        gamma = Nx.template({64}, unquote(dtype))
        mask = Nx.template({16, 64}, :u8)

        for target <- [:cpu, :gpu] do
          g_rms = DarkFlameMaster.to_graph(&rms_norm_gamma/2, [xr, gamma], device: target)
          assert [{:rms_norm, %{type: ^t, gamma: gid}}] = g_rms.stages
          assert is_integer(gid)

          g_sm = DarkFlameMaster.to_graph(&masked_softmax_neginf/2, [xr, mask], device: target)
          assert [{:softmax, %{type: ^t, mask_fill: :neg_infinity}}] = g_sm.stages
        end

        # 3. flash_attention fuses direct HSD (c2=[2]), SHD absorbed, and HDS (c2=[1])
        q = Nx.template({4, 64, 64}, unquote(dtype))
        k = Nx.template({4, 64, 64}, unquote(dtype))
        v = Nx.template({4, 64, 64}, unquote(dtype))

        g_fa_hsd = DarkFlameMaster.to_graph(&sdpa_causal_hsd_direct/3, [q, k, v], device: :gpu)

        assert [
                 {:flash_attention,
                  %{
                    q_layout: :hsd,
                    k_layout: :hsd,
                    v_layout: :hsd,
                    o_layout: :hsd,
                    mask_kind: :causal,
                    type: ^t
                  }}
               ] =
                 g_fa_hsd.stages

        q_shd = Nx.template({64, 4, 64}, unquote(dtype))

        g_fa_shd =
          DarkFlameMaster.to_graph(&sdpa_causal_shd/3, [q_shd, q_shd, q_shd], device: :gpu)

        assert [
                 {:flash_attention,
                  %{
                    q_layout: :shd,
                    k_layout: :shd,
                    v_layout: :shd,
                    o_layout: :shd,
                    mask_kind: :causal,
                    type: ^t
                  }}
               ] =
                 g_fa_shd.stages

        # Verify CPU codegen emits NEON/bf16 fast-path guards for large GEMM
        x_lg = Nx.template({64, 128}, unquote(dtype))
        w_lg = Nx.template({64, 128}, unquote(dtype))

        cpu_mm_src =
          DarkFlameMaster.to_graph(&gemm_nt/2, [x_lg, w_lg], device: :cpu)
          |> Codegen.CPU.generate()

        assert cpu_mm_src =~ "transpose_b=True"
        assert cpu_mm_src =~ "CompilationTarget.is_apple_silicon()"

        if unquote(dtype) == :bf16 do
          assert cpu_mm_src =~ "CompilationTarget.has_neon() and not CompilationTarget.is_macos()"
          assert cpu_mm_src =~ "_dfm_cpu_bf16_mmla_matmul["
        end

        # Verify GPU codegen emits native flash attention on non-fallback targets
        gpu_fa_src = Codegen.GPU.generate(g_fa_shd)

        cond do
          DarkFlameMaster.Toolchain.apple_fallback_gpu?() ->
            assert gpu_fa_src =~ "enqueue_apple_matmul_8x8["
            refute gpu_fa_src =~ "mha_gpu_naive("

          DarkFlameMaster.Toolchain.apple_metal4_mma_gpu?() ->
            assert gpu_fa_src =~ "_dfm_gpu_flash_prefill_apple_m5["
            refute gpu_fa_src =~ "mha_gpu_naive("

            gpu_fa_portable = Codegen.GPU.generate(g_fa_shd, apple_metal4_mma: false)
            assert gpu_fa_portable =~ "flash_attention("
            assert gpu_fa_portable =~ "_accelerator_arch()"

          true ->
            assert gpu_fa_src =~ "flash_attention("
            assert gpu_fa_src =~ "_accelerator_arch()"
        end
      end
    end

    describe "CPU fast paths (#{dtype})" do
      test "2D GEMM and transpose_b GEMM match reference (#{dtype})" do
        dtype = unquote(dtype)
        tol = unquote(mm_tol)
        key = Nx.Random.key(101)

        # Small shape exercises the direct CPU path (< 262_144 MACs)
        {sa, key} = rand_normal(key, 0.0, 0.25, {16, 32}, dtype)
        {sb, key} = rand_normal(key, 0.0, 0.25, {32, 24}, dtype)
        {sbt, key} = rand_normal(key, 0.0, 0.25, {24, 32}, dtype)

        out_snn = Nx.Defn.jit_apply(&gemm_nn/2, [sa, sb], compiler: DarkFlameMaster, device: :cpu)
        assert Nx.type(out_snn) == Nx.type(sa)
        assert_close(out_snn, ref_eval(&gemm_nn/2, [sa, sb]), tol)

        out_snt =
          Nx.Defn.jit_apply(&gemm_nt/2, [sa, sbt], compiler: DarkFlameMaster, device: :cpu)

        assert Nx.type(out_snt) == Nx.type(sa)
        assert_close(out_snt, ref_eval(&gemm_nt/2, [sa, sbt]), tol)

        # Large shape exercises the Apple Silicon / NEON / bf16 MMLA path (>= 262_144 MACs)
        {a, key} = rand_normal(key, 0.0, 0.25, {96, 128}, dtype)
        {b, key} = rand_normal(key, 0.0, 0.25, {128, 96}, dtype)
        {bt, _key} = rand_normal(key, 0.0, 0.25, {96, 128}, dtype)

        out_nn = Nx.Defn.jit_apply(&gemm_nn/2, [a, b], compiler: DarkFlameMaster, device: :cpu)
        assert Nx.type(out_nn) == Nx.type(a)
        assert_close(out_nn, ref_eval(&gemm_nn/2, [a, b]), tol)

        out_nt = Nx.Defn.jit_apply(&gemm_nt/2, [a, bt], compiler: DarkFlameMaster, device: :cpu)
        assert Nx.type(out_nt) == Nx.type(a)
        assert_close(out_nt, ref_eval(&gemm_nt/2, [a, bt]), tol)
      end

      test "2D GEMM unaligned shapes match reference (#{dtype})" do
        dtype = unquote(dtype)
        tol = unquote(mm_tol)
        key = Nx.Random.key(109)

        # Unaligned large shape (non-multiples of 4 and 8 on M, K, N; >= 262_144 MACs)
        {ua, key} = rand_normal(key, 0.0, 0.25, {67, 71}, dtype)
        {ub, key} = rand_normal(key, 0.0, 0.25, {71, 69}, dtype)
        {ubt, _key} = rand_normal(key, 0.0, 0.25, {69, 71}, dtype)

        out_unn = Nx.Defn.jit_apply(&gemm_nn/2, [ua, ub], compiler: DarkFlameMaster, device: :cpu)
        assert Nx.type(out_unn) == Nx.type(ua)
        assert_close(out_unn, ref_eval(&gemm_nn/2, [ua, ub]), tol)

        out_unt =
          Nx.Defn.jit_apply(&gemm_nt/2, [ua, ubt], compiler: DarkFlameMaster, device: :cpu)

        assert Nx.type(out_unt) == Nx.type(ua)
        assert_close(out_unt, ref_eval(&gemm_nt/2, [ua, ubt]), tol)
      end

      test "2D fused-epilogue GEMM matches reference (#{dtype})" do
        dtype = unquote(dtype)
        tol = unquote(mm_tol)
        key = Nx.Random.key(121)

        {a, key} = rand_normal(key, 0.0, 0.25, {96, 128}, dtype)
        {b, key} = rand_normal(key, 0.0, 0.25, {128, 96}, dtype)
        {bt, key} = rand_normal(key, 0.0, 0.25, {96, 128}, dtype)
        {bias, _key} = rand_normal(key, 0.0, 0.1, {96}, dtype)

        out_f =
          Nx.Defn.jit_apply(
            &gemm_bias_silu/3,
            [a, b, bias],
            compiler: DarkFlameMaster,
            device: :cpu,
            fuse_matmul_epilogue: true
          )

        assert Nx.type(out_f) == Nx.type(a)
        assert_close(out_f, ref_eval(&gemm_bias_silu/3, [a, b, bias]), tol)

        out_nt_f =
          Nx.Defn.jit_apply(
            &gemm_nt_bias_relu/3,
            [a, bt, bias],
            compiler: DarkFlameMaster,
            device: :cpu,
            fuse_matmul_epilogue: true
          )

        assert Nx.type(out_nt_f) == Nx.type(a)
        assert_close(out_nt_f, ref_eval(&gemm_nt_bias_relu/3, [a, bt, bias]), tol)
      end

      test "batched GEMM and transpose_b batched GEMM match reference (#{dtype})" do
        dtype = unquote(dtype)
        tol = unquote(mm_tol)
        key = Nx.Random.key(151)

        # Cover both B < 4 (multi-core slice) and B >= 4 (parallel per-batch AMX) paths
        for batch <- [2, 6] do
          {ba, key} = rand_normal(key, 0.0, 0.25, {batch, 64, 64}, dtype)
          {bb, key} = rand_normal(key, 0.0, 0.25, {batch, 64, 48}, dtype)
          {bbt, _key} = rand_normal(key, 0.0, 0.25, {batch, 48, 64}, dtype)

          out_bmm =
            Nx.Defn.jit_apply(&bmm_nn/2, [ba, bb], compiler: DarkFlameMaster, device: :cpu)

          assert_close(out_bmm, ref_eval(&bmm_nn/2, [ba, bb]), tol)

          out_bmm_nt =
            Nx.Defn.jit_apply(&bmm_nt/2, [ba, bbt], compiler: DarkFlameMaster, device: :cpu)

          assert_close(out_bmm_nt, ref_eval(&bmm_nt/2, [ba, bbt]), tol)
        end
      end

      test "wide-range GELU and sigmoid stay accurate without half-precision overflow (#{dtype})" do
        dtype = unquote(dtype)
        tol = unquote(mm_tol)
        x = Nx.linspace(-11.5, 11.5, n: 256, type: :f32) |> Nx.as_type(dtype)

        out_gelu = Nx.Defn.jit_apply(&gelu_tanh/1, [x], compiler: DarkFlameMaster, device: :cpu)
        assert Nx.type(out_gelu) == Nx.type(x)
        assert_close(out_gelu, ref_eval(&gelu_tanh/1, [x]), tol)

        out_sig = Nx.Defn.jit_apply(&sigmoid_op/1, [x], compiler: DarkFlameMaster, device: :cpu)
        assert Nx.type(out_sig) == Nx.type(x)
        assert_close(out_sig, ref_eval(&sigmoid_op/1, [x]), unquote(norm_tol))
      end

      test "fused CPU RMSNorm, Softmax, and Float32-accumulated sum match reference (#{dtype})" do
        dtype = unquote(dtype)
        tol = unquote(norm_tol)
        key = Nx.Random.key(202)

        for {rows, cols} <- [{8, 37}, {64, 256}] do
          {x, key} = rand_normal(key, 0.0, 1.0, {rows, cols}, dtype)
          {gamma, _key} = rand_normal(key, 1.0, 0.2, {cols}, dtype)

          out_rms =
            Nx.Defn.jit_apply(&rms_norm_gamma/2, [x, gamma],
              compiler: DarkFlameMaster,
              device: :cpu
            )

          assert Nx.type(out_rms) == Nx.type(x)
          assert_close(out_rms, ref_eval(&rms_norm_gamma/2, [x, gamma]), tol)

          out_l2 = Nx.Defn.jit_apply(&l2_norm/1, [x], compiler: DarkFlameMaster, device: :cpu)
          assert_close(out_l2, ref_eval(&l2_norm/1, [x]), tol)

          out_sm =
            Nx.Defn.jit_apply(&softmax_last/1, [x], compiler: DarkFlameMaster, device: :cpu)

          assert_close(out_sm, ref_eval(&softmax_last/1, [x]), tol)

          row_idx = Nx.iota({rows, cols}, axis: 0)
          col_idx = Nx.iota({rows, cols}, axis: 1)
          mask = Nx.less_equal(col_idx, Nx.add(Nx.remainder(row_idx, cols), 1))

          out_msm =
            Nx.Defn.jit_apply(&masked_softmax_neginf/2, [x, mask],
              compiler: DarkFlameMaster,
              device: :cpu
            )

          assert_close(out_msm, ref_eval(&masked_softmax_neginf/2, [x, mask]), tol)
        end

        # Verify Float32 reduction accumulation prevents f16 precision loss on long sums
        ones = Nx.broadcast(Nx.tensor(0.5, type: dtype), {2, 8192})
        summed = Nx.Defn.jit_apply(&sum_last/1, [ones], compiler: DarkFlameMaster, device: :cpu)
        assert_close(summed, Nx.tensor([4096.0, 4096.0], type: :f32), 1.0)
      end
    end

    describe "GPU fast paths (#{dtype})" do
      @tag :gpu
      test "GEMM, transpose_b GEMM, fused epilogue, and batched GEMM match reference (#{dtype})" do
        dtype = unquote(dtype)
        tol = unquote(mm_tol)
        key = Nx.Random.key(303)

        {a, key} = rand_normal(key, 0.0, 0.25, {64, 128}, dtype)
        {b, key} = rand_normal(key, 0.0, 0.25, {128, 96}, dtype)
        {bt, key} = rand_normal(key, 0.0, 0.25, {96, 128}, dtype)
        {bias, key} = rand_normal(key, 0.0, 0.1, {96}, dtype)

        out_nn = Nx.Defn.jit_apply(&gemm_nn/2, [a, b], compiler: DarkFlameMaster, device: :gpu)
        assert Nx.type(out_nn) == Nx.type(a)
        assert_close(out_nn, ref_eval(&gemm_nn/2, [a, b]), tol)

        out_nt = Nx.Defn.jit_apply(&gemm_nt/2, [a, bt], compiler: DarkFlameMaster, device: :gpu)
        assert Nx.type(out_nt) == Nx.type(a)
        assert_close(out_nt, ref_eval(&gemm_nt/2, [a, bt]), tol)

        out_f =
          Nx.Defn.jit_apply(&gemm_bias_silu/3, [a, b, bias],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert Nx.type(out_f) == Nx.type(a)
        assert_close(out_f, ref_eval(&gemm_bias_silu/3, [a, b, bias]), tol)

        out_nt_f =
          Nx.Defn.jit_apply(&gemm_nt_bias_relu/3, [a, bt, bias],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert Nx.type(out_nt_f) == Nx.type(a)
        assert_close(out_nt_f, ref_eval(&gemm_nt_bias_relu/3, [a, bt, bias]), tol)

        {ba, key} = rand_normal(key, 0.0, 0.25, {4, 64, 64}, dtype)
        {bb, key} = rand_normal(key, 0.0, 0.25, {4, 64, 48}, dtype)
        {bbt, _key} = rand_normal(key, 0.0, 0.25, {4, 48, 64}, dtype)

        out_bmm = Nx.Defn.jit_apply(&bmm_nn/2, [ba, bb], compiler: DarkFlameMaster, device: :gpu)
        assert_close(out_bmm, ref_eval(&bmm_nn/2, [ba, bb]), tol)

        out_bmm_nt =
          Nx.Defn.jit_apply(&bmm_nt/2, [ba, bbt], compiler: DarkFlameMaster, device: :gpu)

        assert_close(out_bmm_nt, ref_eval(&bmm_nt/2, [ba, bbt]), tol)
      end

      @tag :gpu
      test "fused GPU RMSNorm, Softmax, FlashAttention, and Float32-accumulated sum (#{dtype})" do
        dtype = unquote(dtype)
        tol = unquote(norm_tol)
        key = Nx.Random.key(404)

        # RMSNorm & Softmax across short, wide (> 1024), and unaligned row widths
        for {rows, cols} <- [{16, 37}, {32, 256}, {8, 1536}] do
          {x, key} = rand_normal(key, 0.0, 1.0, {rows, cols}, dtype)
          {gamma, _key} = rand_normal(key, 1.0, 0.2, {cols}, dtype)

          out_rms =
            Nx.Defn.jit_apply(&rms_norm_gamma/2, [x, gamma],
              compiler: DarkFlameMaster,
              device: :gpu
            )

          assert_close(out_rms, ref_eval(&rms_norm_gamma/2, [x, gamma]), tol)

          out_sm =
            Nx.Defn.jit_apply(&softmax_last/1, [x], compiler: DarkFlameMaster, device: :gpu)

          assert_close(out_sm, ref_eval(&softmax_last/1, [x]), tol)
        end

        # Masked softmax with :neg_infinity
        {xm, key} = rand_normal(key, 0.0, 1.0, {32, 64}, dtype)
        mask = Nx.less_equal(Nx.iota({32, 64}, axis: 1), Nx.add(Nx.iota({32, 64}, axis: 0), 1))

        out_msm =
          Nx.Defn.jit_apply(&masked_softmax_neginf/2, [xm, mask],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert_close(out_msm, ref_eval(&masked_softmax_neginf/2, [xm, mask]), tol)

        # FlashAttention: HSD direct (k_layout: :hsd), SHD absorbed, and HDS bidirectional
        {q, key} = rand_normal(key, 0.0, 0.3, {4, 64, 64}, dtype)
        {k, key} = rand_normal(key, 0.0, 0.3, {4, 64, 64}, dtype)
        {v, key} = rand_normal(key, 0.0, 0.3, {4, 64, 64}, dtype)

        out_hsd =
          Nx.Defn.jit_apply(&sdpa_causal_hsd_direct/3, [q, k, v],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert Nx.type(out_hsd) == Nx.type(q)
        assert_close(out_hsd, ref_eval(&sdpa_causal_hsd_direct/3, [q, k, v]), tol)

        q_shd = Nx.transpose(q, axes: [1, 0, 2])
        k_shd = Nx.transpose(k, axes: [1, 0, 2])
        v_shd = Nx.transpose(v, axes: [1, 0, 2])

        out_shd =
          Nx.Defn.jit_apply(&sdpa_causal_shd/3, [q_shd, k_shd, v_shd],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert Nx.type(out_shd) == Nx.type(q_shd)
        assert_close(out_shd, ref_eval(&sdpa_causal_shd/3, [q_shd, k_shd, v_shd]), tol)

        k_t = Nx.transpose(k, axes: [0, 2, 1])

        out_hds =
          Nx.Defn.jit_apply(&sdpa_bidir_hds/3, [q, k_t, v],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert_close(out_hds, ref_eval(&sdpa_bidir_hds/3, [q, k_t, v]), tol)

        # Dynamic-dimension FlashAttention + RMSNorm on GPU
        dyn_q = DarkFlameMaster.dyn({:s, 4, 64}, dtype)
        dyn_fn = DarkFlameMaster.compile(&sdpa_causal_shd/3, [dyn_q, dyn_q, dyn_q], device: :gpu)

        for seq <- [32, 64] do
          {dq, _} = rand_normal(key, 0.0, 0.25, {seq, 4, 64}, dtype)
          out_dyn = dyn_fn.(dq, dq, dq)
          assert Nx.shape(out_dyn) == {seq, 4, 64}
          assert_close(out_dyn, ref_eval(&sdpa_causal_shd/3, [dq, dq, dq]), tol)
        end

        # Wide-range GELU and sigmoid stay accurate without half-precision overflow on GPU
        x_wide = Nx.linspace(-11.5, 11.5, n: 256, type: :f32) |> Nx.as_type(dtype)

        out_gelu =
          Nx.Defn.jit_apply(&gelu_tanh/1, [x_wide], compiler: DarkFlameMaster, device: :gpu)

        assert_close(out_gelu, ref_eval(&gelu_tanh/1, [x_wide]), unquote(mm_tol))

        out_sig =
          Nx.Defn.jit_apply(&sigmoid_op/1, [x_wide], compiler: DarkFlameMaster, device: :gpu)

        assert_close(out_sig, ref_eval(&sigmoid_op/1, [x_wide]), tol)

        # Verify Float32 reduction accumulation prevents f16 precision loss on long GPU sums
        ones = Nx.broadcast(Nx.tensor(0.5, type: dtype), {2, 8192})
        summed = Nx.Defn.jit_apply(&sum_last/1, [ones], compiler: DarkFlameMaster, device: :gpu)
        assert_close(summed, Nx.tensor([4096.0, 4096.0], type: :f32), 1.0)
      end
    end
  end
end
