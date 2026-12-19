defmodule DarkFlameMaster.AdvancedModesAndGradTest do
  @moduledoc """
  Covers cross-feature combinations and boundary contracts: AOT precompilation of
  quantized and 4D FlashAttention graphs, `QuantizedWeight` serialization and
  activation gradients, expanded `Nx.Defn.grad` equivalence (SDPA, LayerNorm,
  RMSNorm, half precision, slicing/concatenation/batched dot), dynamic dimensions
  on conv/FFT/control flow, and explicit error contracts for unsupported Nx ops.
  """

  use DarkFlameMaster.Case, async: true

  import Nx.Defn

  alias DarkFlameMaster.{AOT, Backend, Quantization, QuantizedWeight}

  defmodule ModeKernels do
    import Nx.Defn

    defn quant_linear(x, qw) do
      Quantization.matmul(x, qw)
    end

    defn quant_activation_grad(x, qw, target) do
      grad(x, fn tx ->
        y = Quantization.matmul(tx, qw)
        Nx.mean(Nx.pow(Nx.subtract(y, target), 2))
      end)
    end

    defn layer_norm_grad(x, gamma, beta, weights) do
      grad({x, gamma, beta}, fn {tx, g, b} ->
        mean = Nx.mean(tx, axes: [-1], keep_axes: true)
        var = Nx.mean(Nx.pow(Nx.subtract(tx, mean), 2), axes: [-1], keep_axes: true)
        normed = Nx.divide(Nx.subtract(tx, mean), Nx.sqrt(Nx.add(var, 1.0e-5)))
        out = Nx.add(Nx.multiply(normed, g), b)
        Nx.sum(Nx.multiply(out, weights))
      end)
    end

    defn rms_norm_grad(x, gamma, weights) do
      grad({x, gamma}, fn {tx, g} ->
        v = Nx.mean(Nx.multiply(tx, tx), axes: [-1], keep_axes: true)
        out = Nx.multiply(Nx.multiply(tx, Nx.rsqrt(Nx.add(v, 1.0e-5))), g)
        Nx.sum(Nx.multiply(out, weights))
      end)
    end

    defn sdpa_4d_grad(q, k, v, weights) do
      grad({q, k, v}, fn {tq, tk, tv} ->
        d = elem(Nx.shape(tq), 3)
        scale = Nx.rsqrt(Nx.as_type(d, Nx.type(tq)))
        scores = Nx.multiply(Nx.dot(tq, [3], [0, 1], tk, [3], [0, 1]), scale)
        m = Nx.reduce_max(scores, axes: [-1], keep_axes: true)
        e = Nx.exp(Nx.subtract(scores, m))
        probs = Nx.divide(e, Nx.sum(e, axes: [-1], keep_axes: true))
        out = Nx.dot(probs, [3], [0, 1], tv, [2], [0, 1])
        Nx.sum(Nx.multiply(out, weights))
      end)
    end

    defn half_mlp_grad(x, w1, b1, w2, b2) do
      grad({x, w1, b1, w2, b2}, fn {tx, tw1, tb1, tw2, tb2} ->
        h = Nx.add(Nx.dot(tx, tw1), tb1)
        h = Nx.multiply(h, Nx.sigmoid(h))
        y = Nx.add(Nx.dot(h, tw2), tb2)
        Nx.mean(Nx.multiply(y, y))
      end)
    end

    defn slice_concat_bmm_grad(a, b, c) do
      grad({a, b, c}, fn {ta, tb, tc} ->
        s1 = Nx.slice_along_axis(ta, 0, 2, axis: 1)
        s2 = Nx.slice_along_axis(ta, 2, 2, axis: 1)
        rejoined = Nx.concatenate([s2, s1], axis: 1)
        patched = Nx.put_slice(rejoined, [0, 1, 0], tb)
        out = Nx.dot(patched, [2], [0], Nx.transpose(tc, axes: [0, 2, 1]), [1], [0])
        Nx.sum(out)
      end)
    end

    defn gqa_4d_forward(q, k, v) do
      {b, hkv, skv, d} = Nx.shape(k)
      hq = elem(Nx.shape(q), 1)
      g = div(hq, hkv)

      k_exp =
        k
        |> Nx.new_axis(2)
        |> Nx.broadcast({b, hkv, g, skv, d})
        |> Nx.reshape({b, hq, skv, d})

      v_exp =
        v
        |> Nx.new_axis(2)
        |> Nx.broadcast({b, hkv, g, skv, d})
        |> Nx.reshape({b, hq, skv, d})

      scale = Nx.rsqrt(Nx.as_type(d, Nx.type(q)))
      scores = Nx.multiply(Nx.dot(q, [3], [0, 1], k_exp, [3], [0, 1]), scale)
      m = Nx.reduce_max(scores, axes: [-1], keep_axes: true)
      e = Nx.exp(Nx.subtract(scores, m))
      probs = Nx.divide(e, Nx.sum(e, axes: [-1], keep_axes: true))
      Nx.dot(probs, [3], [0, 1], v_exp, [2], [0, 1])
    end

    defn dyn_conv2d(x, kernel) do
      Nx.conv(x, kernel, strides: [1, 1], padding: :same)
    end

    defn dyn_fft(x) do
      Nx.fft(x)
    end

    defn dyn_cond_while(x, flag) do
      scaled =
        cond do
          flag > 0 -> Nx.multiply(x, 2.0)
          true -> Nx.add(x, 1.0)
        end

      {acc, _i} =
        while {acc = scaled, i = 0}, i < 3 do
          {Nx.add(acc, 0.5), i + 1}
        end

      acc
    end

    def identity_cb(t, _opts), do: t

    defn uses_runtime_call(x) do
      Nx.runtime_call(x, x, &identity_cb/2)
    end

    defn uses_print_value(x) do
      print_value(x)
    end
  end

  defp fresh_temp_dir(prefix) do
    dir = Path.join(System.tmp_dir!(), "#{prefix}_#{:erlang.unique_integer([:positive])}")
    File.mkdir_p!(dir)
    on_exit(fn -> File.rm_rf(dir) end)
    dir
  end

  describe "QuantizedWeight serialization and activation gradients" do
    test "Nx.serialize and Nx.deserialize round-trip affine and symmetric QuantizedWeight" do
      key = Nx.Random.key(501)
      {w_f32, key} = Nx.Random.normal(key, 0.0, 0.3, shape: {16, 64}, type: :f32)
      {x_f32, _} = Nx.Random.normal(key, 0.0, 0.5, shape: {2, 64}, type: :f32)
      w = Nx.as_type(w_f32, :f16)
      x = Nx.as_type(x_f32, :f16)

      for {bits, mode} <- [{4, :affine}, {4, :symmetric}, {8, :affine}, {8, :symmetric}] do
        qw = Quantization.quantize(w, bits: bits, group_size: 64, mode: :affine)

        qw =
          if mode == :symmetric,
            do: Quantization.quantize(w, bits: bits, group_size: 64, mode: :symmetric),
            else: qw

        bin = Nx.serialize(qw)
        restored = Nx.deserialize(bin)

        assert %QuantizedWeight{
                 shape: {16, 64},
                 bits: ^bits,
                 group_size: 64,
                 mode: ^mode,
                 type: {:f, 16}
               } = restored

        assert_equal(restored.packed, qw.packed)
        assert_equal(restored.scales, qw.scales)

        if mode == :affine do
          assert_equal(restored.biases, qw.biases)
        else
          assert restored.biases == nil
        end

        y_orig =
          Nx.Defn.jit_apply(&ModeKernels.quant_linear/2, [x, qw],
            compiler: DarkFlameMaster,
            device: :cpu
          )

        y_rest =
          Nx.Defn.jit_apply(&ModeKernels.quant_linear/2, [x, restored],
            compiler: DarkFlameMaster,
            device: :cpu
          )

        assert_equal(y_orig, y_rest)
      end
    end

    test "Nx.Defn.grad differentiates activations through frozen QuantizedWeight on CPU and GPU" do
      key = Nx.Random.key(502)
      {w, key} = Nx.Random.normal(key, 0.0, 0.25, shape: {16, 64}, type: :f32)
      {x, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {3, 64}, type: :f32)
      {tgt, _} = Nx.Random.normal(key, 0.0, 0.5, shape: {3, 16}, type: :f32)

      qw = Quantization.quantize(w, bits: 4, group_size: 64, mode: :affine)
      ref = eval_reference(&ModeKernels.quant_activation_grad/3, [x, qw, tgt])

      for target <- default_targets() do
        got_strict =
          Nx.Defn.jit_apply(&ModeKernels.quant_activation_grad/3, [x, qw, tgt],
            compiler: DarkFlameMaster,
            device: target,
            allow_tf32: false
          )

        assert_all_close(Nx.backend_copy(got_strict, Nx.BinaryBackend), ref,
          atol: 1.0e-5,
          rtol: 1.0e-5
        )
      end

      assert_dfm_matches_evaluator(&ModeKernels.quant_activation_grad/3, [x, qw, tgt],
        atol: 5.0e-4,
        rtol: 5.0e-4
      )
    end
  end

  describe "expanded Nx.Defn.grad equivalence on CPU and GPU" do
    test "LayerNorm and RMSNorm backward grads match Evaluator on CPU and GPU" do
      key = Nx.Random.key(601)
      {x, key} = Nx.Random.normal(key, 0.0, 1.0, shape: {4, 16}, type: :f32)
      {gamma, key} = Nx.Random.normal(key, 1.0, 0.2, shape: {16}, type: :f32)
      {beta, key} = Nx.Random.normal(key, 0.0, 0.2, shape: {16}, type: :f32)
      {w, _} = Nx.Random.normal(key, 0.0, 1.0, shape: {4, 16}, type: :f32)

      assert_dfm_matches_evaluator(&ModeKernels.layer_norm_grad/4, [x, gamma, beta, w],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )

      assert_dfm_matches_evaluator(&ModeKernels.rms_norm_grad/3, [x, gamma, w],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )
    end

    test "4D SDPA attention backward grad matches Evaluator on CPU and GPU" do
      key = Nx.Random.key(602)
      {q, key} = Nx.Random.normal(key, 0.0, 0.4, shape: {2, 4, 8, 16}, type: :f32)
      {k, key} = Nx.Random.normal(key, 0.0, 0.4, shape: {2, 4, 8, 16}, type: :f32)
      {v, key} = Nx.Random.normal(key, 0.0, 0.4, shape: {2, 4, 8, 16}, type: :f32)
      {w, _} = Nx.Random.normal(key, 0.0, 0.4, shape: {2, 4, 8, 16}, type: :f32)

      assert_dfm_matches_evaluator(&ModeKernels.sdpa_4d_grad/4, [q, k, v, w],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )
    end

    test "f16 and bf16 MLP backward grads match Evaluator on CPU and GPU" do
      key = Nx.Random.key(603)
      {x, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {4, 16}, type: :f32)
      {w1, key} = Nx.Random.normal(key, 0.0, 0.2, shape: {16, 24}, type: :f32)
      {b1, key} = Nx.Random.normal(key, 0.0, 0.1, shape: {24}, type: :f32)
      {w2, key} = Nx.Random.normal(key, 0.0, 0.2, shape: {24, 8}, type: :f32)
      {b2, _} = Nx.Random.normal(key, 0.0, 0.1, shape: {8}, type: :f32)

      for dt <- [:f16, :bf16] do
        args = Enum.map([x, w1, b1, w2, b2], &Nx.as_type(&1, dt))
        tol = if dt == :bf16, do: 5.0e-2, else: 2.0e-2
        assert_dfm_matches_evaluator(&ModeKernels.half_mlp_grad/5, args, atol: tol, rtol: tol)
      end
    end

    test "slice, put_slice, concatenate, transpose, and batched dot grads match on CPU and GPU" do
      key = Nx.Random.key(604)
      {a, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {2, 4, 6}, type: :f32)
      {b, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {2, 2, 6}, type: :f32)
      {c, _} = Nx.Random.normal(key, 0.0, 0.5, shape: {2, 5, 6}, type: :f32)

      assert_dfm_matches_evaluator(&ModeKernels.slice_concat_bmm_grad/3, [a, b, c],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )
    end
  end

  describe "dynamic symbolic dimensions on conv, FFT, and control flow" do
    test "dynamic batch 2D conv, dynamic batch FFT, and dynamic cond/while run across unseen shapes" do
      key = Nx.Random.key(701)
      {kernel, _} = Nx.Random.normal(key, 0.0, 0.3, shape: {4, 3, 3, 3}, type: :f32)

      for target <- default_targets() do
        conv_fn =
          DarkFlameMaster.compile(
            &ModeKernels.dyn_conv2d/2,
            [DarkFlameMaster.dyn({:b, 3, 8, 8}, :f32), Nx.template({4, 3, 3, 3}, :f32)],
            device: target,
            allow_tf32: false
          )

        for b <- [1, 2, 4] do
          x = Nx.iota({b, 3, 8, 8}, type: :f32) |> Nx.divide(50.0)
          got = conv_fn.(x, kernel) |> Nx.backend_copy(Nx.BinaryBackend)

          ref =
            Nx.Defn.jit_apply(&ModeKernels.dyn_conv2d/2, [x, kernel], compiler: Nx.Defn.Evaluator)

          assert_all_close(got, ref, atol: 1.0e-4, rtol: 1.0e-4)
        end

        fft_fn =
          DarkFlameMaster.compile(
            &ModeKernels.dyn_fft/1,
            [DarkFlameMaster.dyn({:b, 16}, :f32)],
            device: target
          )

        for b <- [1, 3, 5] do
          x = Nx.iota({b, 16}, type: :f32) |> Nx.divide(10.0)
          got = fft_fn.(x) |> Nx.backend_copy(Nx.BinaryBackend)
          ref = Nx.Defn.jit_apply(&ModeKernels.dyn_fft/1, [x], compiler: Nx.Defn.Evaluator)
          assert_all_close(got, ref, atol: 1.0e-4, rtol: 1.0e-4)
        end

        cw_fn =
          DarkFlameMaster.compile(
            &ModeKernels.dyn_cond_while/2,
            [DarkFlameMaster.dyn({:n, 4}, :f32), Nx.template({}, :s32)],
            device: target
          )

        for {n, flag} <- [{2, 1}, {5, 0}, {9, 1}] do
          x = Nx.iota({n, 4}, type: :f32) |> Nx.divide(4.0)
          f = Nx.s32(flag)
          got = cw_fn.(x, f) |> Nx.backend_copy(Nx.BinaryBackend)

          ref =
            Nx.Defn.jit_apply(&ModeKernels.dyn_cond_while/2, [x, f], compiler: Nx.Defn.Evaluator)

          assert_all_close(got, ref, atol: 1.0e-5, rtol: 1.0e-5)
        end
      end
    end
  end

  describe "AOT precompilation of QuantizedWeight and 4D FlashAttention without mojo" do
    test "AOT.precompile builds dynamic W4A16 quantized matmul on CPU and executes offline" do
      out_dir = fresh_temp_dir("dfm_aot_quant_cpu")
      key = Nx.Random.key(801)
      {w_f32, key} = Nx.Random.normal(key, 0.0, 0.25, shape: {32, 64}, type: :f32)
      qw = Quantization.quantize(Nx.as_type(w_f32, :f16), bits: 4, group_size: 64, mode: :affine)

      specs = [
        {ModeKernels, :quant_linear, [DarkFlameMaster.dyn({:m, 64}, :f16), qw], [device: :cpu]}
      ]

      {:ok, summary} = AOT.precompile(specs, output_dir: out_dir)
      # 1 standalone quantized CPU kernel (uses C DfmCpuPool, needs_cpu_ctx? == false)
      assert summary.compiled == 1

      empty_cache = fresh_temp_dir("dfm_aot_quant_cpu_empty")
      offline_opts = [mojo_path: :disabled, precompiled_dir: out_dir, cache_dir: empty_cache]

      compiled =
        DarkFlameMaster.compile(
          &ModeKernels.quant_linear/2,
          [DarkFlameMaster.dyn({:m, 64}, :f16), qw],
          [device: :cpu] ++ offline_opts
        )

      for m <- [1, 7] do
        {x_f32, _} = Nx.Random.normal(key, 0.0, 0.5, shape: {m, 64}, type: :f32)
        x = Nx.as_type(x_f32, :f16)
        got = compiled.(x, qw)
        ref = Nx.Defn.jit_apply(&ModeKernels.quant_linear/2, [x, qw], compiler: Nx.Defn.Evaluator)
        assert_all_close(Nx.as_type(got, :f32), Nx.as_type(ref, :f32), atol: 5.0e-3, rtol: 5.0e-3)
      end
    end

    @tag :gpu
    test "AOT.precompile builds dynamic W4A16 matmul and 4D GQA FlashAttention on GPU and executes offline" do
      out_dir = fresh_temp_dir("dfm_aot_quant_fa_gpu")
      key = Nx.Random.key(802)
      {w_f32, key} = Nx.Random.normal(key, 0.0, 0.25, shape: {32, 64}, type: :f32)
      qw = Quantization.quantize(Nx.as_type(w_f32, :f16), bits: 4, group_size: 64, mode: :affine)

      fa_templates = [
        Nx.template({1, 4, 32, 32}, :f16),
        Nx.template({1, 2, 32, 32}, :f16),
        Nx.template({1, 2, 32, 32}, :f16)
      ]

      specs = [
        {ModeKernels, :quant_linear, [DarkFlameMaster.dyn({:m, 64}, :f16), qw], [device: :gpu]},
        {ModeKernels, :gqa_4d_forward, fa_templates, [device: :gpu]}
      ]

      {:ok, summary} = AOT.precompile(specs, output_dir: out_dir)
      assert summary.compiled == 3

      empty_cache = fresh_temp_dir("dfm_aot_quant_fa_gpu_empty")
      offline_opts = [mojo_path: :disabled, precompiled_dir: out_dir, cache_dir: empty_cache]

      q_compiled =
        DarkFlameMaster.compile(
          &ModeKernels.quant_linear/2,
          [DarkFlameMaster.dyn({:m, 64}, :f16), qw],
          [device: :gpu] ++ offline_opts
        )

      for m <- [1, 16] do
        {x_f32, _} = Nx.Random.normal(key, 0.0, 0.5, shape: {m, 64}, type: :f32)
        x = Nx.as_type(x_f32, :f16)
        got = q_compiled.(x, qw) |> Nx.backend_copy(Nx.BinaryBackend)
        ref = Nx.Defn.jit_apply(&ModeKernels.quant_linear/2, [x, qw], compiler: Nx.Defn.Evaluator)
        assert_all_close(Nx.as_type(got, :f32), Nx.as_type(ref, :f32), atol: 1.0e-2, rtol: 1.0e-2)
      end

      {q, key} = Nx.Random.normal(key, 0.0, 0.4, shape: {1, 4, 32, 32}, type: :f32)
      {k, key} = Nx.Random.normal(key, 0.0, 0.4, shape: {1, 2, 32, 32}, type: :f32)
      {v, _} = Nx.Random.normal(key, 0.0, 0.4, shape: {1, 2, 32, 32}, type: :f32)
      [q, k, v] = Enum.map([q, k, v], &Nx.as_type(&1, :f16))

      fa_got =
        Nx.Defn.jit_apply(
          &ModeKernels.gqa_4d_forward/3,
          [q, k, v],
          [compiler: DarkFlameMaster, device: :gpu] ++ offline_opts
        )
        |> Nx.backend_copy(Nx.BinaryBackend)

      fa_ref =
        Nx.Defn.jit_apply(&ModeKernels.gqa_4d_forward/3, [q, k, v], compiler: Nx.Defn.Evaluator)

      assert_all_close(Nx.as_type(fa_got, :f32), Nx.as_type(fa_ref, :f32),
        atol: 1.0e-2,
        rtol: 1.0e-2
      )
    end
  end

  describe "explicit error contracts for unsupported Nx operations" do
    test "CPU from_pointer/to_pointer and standalone to_mojo for host callbacks raise clean ArgumentError" do
      t = Nx.tensor([1.0, 2.0], type: :f32, backend: {Backend, device: :cpu})

      assert_raise ArgumentError, ~r/to_pointer/, fn ->
        Nx.to_pointer(t)
      end

      assert_raise ArgumentError, ~r/from_pointer/, fn ->
        Nx.from_pointer({Backend, device: :cpu}, 0, {:f, 32}, {2})
      end

      g_rc = DarkFlameMaster.to_graph(&ModeKernels.uses_runtime_call/1, [t])
      assert Enum.any?(g_rc.stages, &match?({:runtime_call, _}, &1))

      assert_raise ArgumentError, ~r/Elixir host callbacks/, fn ->
        DarkFlameMaster.to_mojo(&ModeKernels.uses_runtime_call/1, [t])
      end

      g_pv = DarkFlameMaster.to_graph(&ModeKernels.uses_print_value/1, [t])
      assert Enum.any?(g_pv.stages, &match?({:io_call, _}, &1))

      assert_raise ArgumentError, ~r/Elixir host callbacks/, fn ->
        DarkFlameMaster.to_mojo(&ModeKernels.uses_print_value/1, [t])
      end
    end
  end
end
