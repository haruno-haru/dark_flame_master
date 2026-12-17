defmodule DarkFlameMaster.MixedPrecisionTrainingAndGpuOpsTest do
  use ExUnit.Case, async: false

  import Nx.Defn

  @moduletag :gpu

  defmodule TransformerTrain do
    import Nx.Defn

    defn forward_loss(params, token_ids, targets) do
      %{
        embed: embed,
        gamma: gamma,
        wq: wq,
        wk: wk,
        wv: wv,
        wo: wo,
        w_gate: w_gate,
        w_up: w_up,
        w_down: w_down,
        lm_head: lm_head
      } = params

      dt = Nx.type(embed)
      {batch, seq} = Nx.shape(token_ids)
      {_, d_model} = Nx.shape(embed)
      n_heads = 2
      head_dim = div(d_model, n_heads)

      # Embedding lookup (backward lowers to f16/bf16 indexed_add with collisions)
      flat_ids = Nx.reshape(token_ids, {batch * seq})
      x = Nx.take(embed, flat_ids, axis: 0) |> Nx.reshape({batch, seq, d_model})

      # RMSNorm in f32 accumulation, cast back to model dtype
      x_f32 = Nx.as_type(x, :f32)
      rms = Nx.rsqrt(Nx.mean(x_f32 * x_f32, axes: [-1], keep_axes: true) + 1.0e-5)
      h = Nx.as_type(x_f32 * rms, dt) * gamma

      # Multi-head causal self-attention
      q =
        Nx.dot(h, [2], wq, [0])
        |> Nx.reshape({batch, seq, n_heads, head_dim})
        |> Nx.transpose(axes: [0, 2, 1, 3])

      k =
        Nx.dot(h, [2], wk, [0])
        |> Nx.reshape({batch, seq, n_heads, head_dim})
        |> Nx.transpose(axes: [0, 2, 1, 3])

      v =
        Nx.dot(h, [2], wv, [0])
        |> Nx.reshape({batch, seq, n_heads, head_dim})
        |> Nx.transpose(axes: [0, 2, 1, 3])

      scale = Nx.rsqrt(Nx.as_type(head_dim, :f32))
      scores = Nx.as_type(Nx.dot(q, [3], [0, 1], k, [3], [0, 1]), :f32) * scale
      rows = Nx.iota({seq, seq}, axis: 0)
      cols = Nx.iota({seq, seq}, axis: 1)
      causal = Nx.broadcast(Nx.greater_equal(rows, cols), {batch, n_heads, seq, seq})
      masked = Nx.select(causal, scores, Nx.tensor(-1.0e4, type: :f32))
      max_s = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
      exp_s = Nx.exp(masked - max_s)
      probs = Nx.as_type(exp_s / Nx.sum(exp_s, axes: [-1], keep_axes: true), dt)

      attn =
        Nx.dot(probs, [3], [0, 1], v, [2], [0, 1])
        |> Nx.transpose(axes: [0, 2, 1, 3])
        |> Nx.reshape({batch, seq, d_model})

      x1 = x + Nx.dot(attn, [2], wo, [0])

      # SwiGLU MLP
      gate = Nx.dot(x1, [2], w_gate, [0])
      silu_gate = gate * Nx.sigmoid(gate)
      up = Nx.dot(x1, [2], w_up, [0])
      x2 = x1 + Nx.dot(silu_gate * up, [2], w_down, [0])

      # LM head + cross-entropy loss in f32
      logits = Nx.as_type(Nx.dot(x2, [2], lm_head, [0]), :f32)
      vocab = Nx.axis_size(logits, 2)
      flat_logits = Nx.reshape(logits, {batch * seq, vocab})
      flat_targets = Nx.reshape(targets, {batch * seq, 1})
      max_l = Nx.reduce_max(flat_logits, axes: [-1], keep_axes: true)

      log_probs =
        flat_logits - max_l -
          Nx.log(Nx.sum(Nx.exp(flat_logits - max_l), axes: [-1], keep_axes: true))

      target_lp = Nx.take_along_axis(log_probs, flat_targets, axis: 1)
      -Nx.mean(target_lp)
    end

    defn step_grads(params, token_ids, targets) do
      value_and_grad(params, fn p -> forward_loss(p, token_ids, targets) end)
    end
  end

  defmodule CnnMaxPoolTrain do
    import Nx.Defn

    defn forward_loss(params, x, targets) do
      %{c1_w: c1_w, c1_b: c1_b, c2_w: c2_w, c2_b: c2_b, fc_w: fc_w, fc_b: fc_b} = params

      h1 = Nx.conv(x, c1_w, padding: :same) + Nx.reshape(c1_b, {1, :auto, 1, 1})
      h1 = Nx.max(h1, Nx.tensor(0.0, type: Nx.type(h1)))

      # MaxPool2D 2x2 (backward lowers to f16/bf16 window_scatter_max)
      p1 = Nx.window_max(h1, {1, 1, 2, 2}, strides: [1, 1, 2, 2])

      h2 = Nx.conv(p1, c2_w, padding: :same) + Nx.reshape(c2_b, {1, :auto, 1, 1})
      h2 = Nx.max(h2, Nx.tensor(0.0, type: Nx.type(h2)))

      pooled = Nx.mean(h2, axes: [2, 3])
      logits = Nx.as_type(Nx.dot(pooled, fc_w) + fc_b, :f32)

      max_l = Nx.reduce_max(logits, axes: [-1], keep_axes: true)

      log_probs =
        logits - max_l - Nx.log(Nx.sum(Nx.exp(logits - max_l), axes: [-1], keep_axes: true))

      target_lp = Nx.take_along_axis(log_probs, Nx.reshape(targets, {:auto, 1}), axis: 1)
      -Nx.mean(target_lp)
    end

    defn step_grads(params, x, targets) do
      value_and_grad(params, fn p -> forward_loss(p, x, targets) end)
    end
  end

  defp rand_typed(key, shape, scale, dt) do
    {x, key} = Nx.Random.normal(key, 0.0, scale, shape: shape, type: :f32)
    {Nx.as_type(x, dt), key}
  end

  defp assert_all_finite!(tensor, label) do
    t = Nx.backend_copy(tensor, Nx.BinaryBackend)
    infs = Nx.to_number(Nx.sum(Nx.is_infinity(t)))
    nans = Nx.to_number(Nx.sum(Nx.is_nan(t)))
    assert infs == 0, "#{label} contained #{infs} Inf values"
    assert nans == 0, "#{label} contained #{nans} NaN values"
  end

  describe "mixed-precision Transformer training on GPU" do
    for {dt, grad_tol} <- [{:f16, 2.5e-2}, {:bf16, 6.0e-2}] do
      test "value_and_grad parity and multi-step loss convergence in #{dt}" do
        dt = unquote(dt)
        grad_tol = unquote(grad_tol)
        key = Nx.Random.key(101)
        vocab = 24
        d_model = 16
        d_ff = 32

        {embed, key} = rand_typed(key, {vocab, d_model}, 0.2, dt)
        gamma = Nx.broadcast(Nx.tensor(1.0, type: dt), {d_model})
        {wq, key} = rand_typed(key, {d_model, d_model}, 0.2, dt)
        {wk, key} = rand_typed(key, {d_model, d_model}, 0.2, dt)
        {wv, key} = rand_typed(key, {d_model, d_model}, 0.2, dt)
        {wo, key} = rand_typed(key, {d_model, d_model}, 0.2, dt)
        {w_gate, key} = rand_typed(key, {d_model, d_ff}, 0.2, dt)
        {w_up, key} = rand_typed(key, {d_model, d_ff}, 0.2, dt)
        {w_down, key} = rand_typed(key, {d_ff, d_model}, 0.2, dt)
        {lm_head, key} = rand_typed(key, {d_model, vocab}, 0.2, dt)

        params = %{
          embed: embed,
          gamma: gamma,
          wq: wq,
          wk: wk,
          wv: wv,
          wo: wo,
          w_gate: w_gate,
          w_up: w_up,
          w_down: w_down,
          lm_head: lm_head
        }

        # Heavy repeated tokens so Embedding backward exercises atomic indexed_add collisions
        {token_ids, key} = Nx.Random.randint(key, 0, 8, shape: {4, 12}, type: :s32)
        {targets, _key} = Nx.Random.randint(key, 0, vocab, shape: {4, 12}, type: :s32)

        {ref_loss, ref_grads} =
          Nx.Defn.jit_apply(&TransformerTrain.step_grads/3, [params, token_ids, targets],
            compiler: Nx.Defn.Evaluator
          )

        gpu_step =
          Nx.Defn.compile(&TransformerTrain.step_grads/3, [params, token_ids, targets],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        {gpu_loss, gpu_grads} = gpu_step.(params, token_ids, targets)

        assert_all_finite!(gpu_loss, "transformer #{dt} loss")

        assert abs(Nx.to_number(gpu_loss) - Nx.to_number(ref_loss)) < grad_tol,
               "transformer #{dt} loss mismatch: gpu=#{Nx.to_number(gpu_loss)} ref=#{Nx.to_number(ref_loss)}"

        for {k, g_gpu} <- gpu_grads do
          assert_all_finite!(g_gpu, "transformer #{dt} grad #{k}")
          g_ref = Map.fetch!(ref_grads, k)

          max_diff =
            Nx.subtract(Nx.as_type(g_gpu, :f32), Nx.as_type(g_ref, :f32))
            |> Nx.abs()
            |> Nx.reduce_max()
            |> Nx.to_number()

          assert max_diff < grad_tol,
                 "transformer #{dt} grad #{k} max_diff=#{max_diff} >= #{grad_tol}"
        end

        # 10 SGD steps on GPU with f32 master weights -> loss must drop monotonically
        lr = 0.4

        master =
          Map.new(params, fn {k, v} -> {k, Nx.as_type(v, :f32)} end)

        {losses, _} =
          Enum.map_reduce(1..10, master, fn _step, m ->
            p_dt = Map.new(m, fn {k, v} -> {k, Nx.as_type(v, dt)} end)
            {loss, grads} = gpu_step.(p_dt, token_ids, targets)
            loss_val = Nx.to_number(loss)

            m_next =
              Map.new(m, fn {k, v} ->
                g = Nx.as_type(Map.fetch!(grads, k), :f32)
                {k, Nx.subtract(v, Nx.multiply(lr, g))}
              end)

            {loss_val, m_next}
          end)

        for {prev, next} <- Enum.zip(losses, tl(losses)) do
          assert next < prev,
                 "transformer #{dt} loss did not decrease monotonically: #{inspect(losses)}"
        end

        assert List.last(losses) < hd(losses) * 0.80,
               "transformer #{dt} loss did not converge: #{inspect(losses)}"
      end
    end
  end

  describe "mixed-precision CNN + MaxPool2D training on GPU" do
    for {dt, grad_tol} <- [{:f16, 3.0e-2}, {:bf16, 8.0e-2}] do
      test "value_and_grad parity (window_scatter_max) and convergence in #{dt}" do
        dt = unquote(dt)
        grad_tol = unquote(grad_tol)
        key = Nx.Random.key(202)

        {c1_w, key} = rand_typed(key, {8, 3, 3, 3}, 0.25, dt)
        c1_b = Nx.broadcast(Nx.tensor(0.0, type: dt), {8})
        {c2_w, key} = rand_typed(key, {12, 8, 3, 3}, 0.25, dt)
        c2_b = Nx.broadcast(Nx.tensor(0.0, type: dt), {12})
        {fc_w, key} = rand_typed(key, {12, 6}, 0.25, dt)
        fc_b = Nx.broadcast(Nx.tensor(0.0, type: dt), {6})

        params = %{c1_w: c1_w, c1_b: c1_b, c2_w: c2_w, c2_b: c2_b, fc_w: fc_w, fc_b: fc_b}

        {x, key} = rand_typed(key, {4, 3, 12, 12}, 1.0, dt)
        {targets, _key} = Nx.Random.randint(key, 0, 6, shape: {4}, type: :s32)

        {ref_loss, ref_grads} =
          Nx.Defn.jit_apply(&CnnMaxPoolTrain.step_grads/3, [params, x, targets],
            compiler: Nx.Defn.Evaluator
          )

        gpu_step =
          Nx.Defn.compile(&CnnMaxPoolTrain.step_grads/3, [params, x, targets],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        {gpu_loss, gpu_grads} = gpu_step.(params, x, targets)

        assert_all_finite!(gpu_loss, "cnn #{dt} loss")

        assert abs(Nx.to_number(gpu_loss) - Nx.to_number(ref_loss)) < grad_tol,
               "cnn #{dt} loss mismatch: gpu=#{Nx.to_number(gpu_loss)} ref=#{Nx.to_number(ref_loss)}"

        for {k, g_gpu} <- gpu_grads do
          assert_all_finite!(g_gpu, "cnn #{dt} grad #{k}")
          g_ref = Map.fetch!(ref_grads, k)

          max_diff =
            Nx.subtract(Nx.as_type(g_gpu, :f32), Nx.as_type(g_ref, :f32))
            |> Nx.abs()
            |> Nx.reduce_max()
            |> Nx.to_number()

          assert max_diff < grad_tol, "cnn #{dt} grad #{k} max_diff=#{max_diff} >= #{grad_tol}"
        end

        lr = 0.2
        master = Map.new(params, fn {k, v} -> {k, Nx.as_type(v, :f32)} end)

        {losses, _} =
          Enum.map_reduce(1..6, master, fn _step, m ->
            p_dt = Map.new(m, fn {k, v} -> {k, Nx.as_type(v, dt)} end)
            {loss, grads} = gpu_step.(p_dt, x, targets)
            loss_val = Nx.to_number(loss)

            m_next =
              Map.new(m, fn {k, v} ->
                g = Nx.as_type(Map.fetch!(grads, k), :f32)
                {k, Nx.subtract(v, Nx.multiply(lr, g))}
              end)

            {loss_val, m_next}
          end)

        assert List.last(losses) < hd(losses) * 0.85,
               "cnn #{dt} loss did not converge: #{inspect(losses)}"
      end
    end
  end

  describe "parallel GPU bitonic sort, argsort, and top_k" do
    test "matches Nx.Defn.Evaluator across smem, global, non-pow2, ties, NaN, and non-last axis" do
      key = Nx.Random.key(303)

      cases = [
        {{1}, 0, :f32},
        {{17}, 0, :f32},
        {{257}, 0, :f16},
        {{513}, 0, :bf16},
        {{1024}, 0, :s32},
        {{1025}, 0, :f32},
        {{2, 1500, 3}, 1, :f32},
        {{2050}, 0, :f16},
        {{1500}, 0, :f8_e4m3fn}
      ]

      Enum.reduce(cases, key, fn {shape, axis, dt}, k ->
        {x0, k} =
          if dt == :s32 do
            Nx.Random.randint(k, -8, 8, shape: shape, type: :s32)
          else
            {xf, k} = Nx.Random.normal(k, shape: shape, type: :f32)
            {Nx.as_type(Nx.round(Nx.multiply(xf, 3.0)), dt), k}
          end

        x =
          if dt in [:f32, :f16, :bf16] and Nx.size(x0) >= 8 do
            flat = Nx.reshape(x0, {:auto})
            vals = Nx.tensor([:nan, :infinity, :neg_infinity, 0.0, 0.0, :nan], type: dt)
            Nx.put_slice(flat, [1], vals) |> Nx.reshape(shape)
          else
            x0
          end

        for dir <- [:asc, :desc], op <- [:sort, :argsort] do
          fun = fn t -> apply(Nx, op, [t, [axis: axis, direction: dir]]) end
          ref = Nx.Defn.jit_apply(fun, [x], compiler: Nx.Defn.Evaluator)
          got = Nx.Defn.jit_apply(fun, [x], compiler: DarkFlameMaster, device: :gpu)

          if op == :sort and dt in [:f32, :f16, :bf16, :f8_e4m3fn] do
            assert Nx.to_binary(Nx.is_nan(got)) == Nx.to_binary(Nx.is_nan(ref))

            assert Nx.to_binary(Nx.select(Nx.is_nan(got), 0, got)) ==
                     Nx.to_binary(Nx.select(Nx.is_nan(ref), 0, ref))
          else
            assert Nx.to_binary(got) == Nx.to_binary(ref)
          end
        end

        k
      end)
    end

    test "supports dynamic outer batch with global bitonic argsort and LLM-scale top_k" do
      key = Nx.Random.key(404)

      dyn_argsort =
        DarkFlameMaster.compile(
          fn x -> Nx.argsort(x, axis: 1, direction: :desc) end,
          [DarkFlameMaster.dyn({:b, 1500}, :f32)],
          device: :gpu
        )

      for batch <- [1, 3] do
        {x, _} = Nx.Random.normal(key, shape: {batch, 1500}, type: :f32)
        got = dyn_argsort.(x)
        ref = Nx.argsort(x, axis: 1, direction: :desc)
        assert Nx.to_binary(got) == Nx.to_binary(ref)
      end

      # 32,768 and 128,256 vocab top_k parity
      {logits, _} = Nx.Random.normal(key, shape: {1, 128_256}, type: :f32)

      {vals_gpu, idx_gpu} =
        Nx.Defn.jit_apply(fn x -> Nx.top_k(x, k: 50) end, [logits],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      {vals_ref, idx_ref} = Nx.top_k(logits, k: 50)
      assert Nx.to_binary(vals_gpu) == Nx.to_binary(vals_ref)
      assert Nx.to_binary(idx_gpu) == Nx.to_binary(idx_ref)
    end
  end

  describe "large GPU eager Backend.constant/3 and scalar broadcast/4" do
    test "fills large tensors on GPU across unseen shapes without recompiling" do
      backend = {DarkFlameMaster.Backend, device: :gpu}

      # Warm up the single {:fill_1d, {:f, 32}} dynamic kernel once
      t0 = Nx.broadcast(Nx.tensor(1.25, type: :f32, backend: backend), {512, 512})
      assert Nx.to_number(Nx.reduce_min(t0)) == 1.25
      assert Nx.to_number(Nx.reduce_max(t0)) == 1.25

      cache_dir = DarkFlameMaster.Toolchain.cache_root()
      before_libs = Path.wildcard(Path.join(cache_dir, "**/*.{dylib,so}")) |> MapSet.new()

      t1 =
        DarkFlameMaster.Backend.constant(
          %Nx.Tensor{type: {:f, 32}, shape: {700, 700}, names: [nil, nil]},
          -3.5,
          device: :gpu
        )

      t2 = Nx.broadcast(Nx.tensor(0.0, type: :f32, backend: backend), {1024, 512})

      after_libs = Path.wildcard(Path.join(cache_dir, "**/*.{dylib,so}")) |> MapSet.new()
      assert MapSet.size(MapSet.difference(after_libs, before_libs)) == 0

      assert Nx.to_number(Nx.reduce_min(t1)) == -3.5
      assert Nx.to_number(Nx.reduce_max(t1)) == -3.5
      assert Nx.to_number(Nx.sum(t2)) == 0.0

      # Verify half-precision and complex large GPU fills
      t_f16 =
        DarkFlameMaster.Backend.constant(
          %Nx.Tensor{type: {:f, 16}, shape: {512, 512}, names: [nil, nil]},
          2.0,
          device: :gpu
        )

      t_c64 =
        DarkFlameMaster.Backend.constant(
          %Nx.Tensor{type: {:c, 64}, shape: {256, 256}, names: [nil, nil]},
          Complex.new(1.5, -2.5),
          device: :gpu
        )

      assert Nx.to_number(Nx.reduce_min(t_f16)) == 2.0
      assert Nx.to_number(t_c64[0][0]) == Complex.new(1.5, -2.5)
      assert Nx.to_number(t_c64[255][255]) == Complex.new(1.5, -2.5)
    end
  end
end
