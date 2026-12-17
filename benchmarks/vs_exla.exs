Mix.install(
  [
    {:nx, "~> 1.1"},
    {:exla, "~> 1.1"},
    {:dark_flame_master, path: Path.expand("..", __DIR__)}
  ],
  config: [
    exla: [
      default_client: :cuda,
      clients: [
        cuda: [platform: :cuda, preallocate: false],
        host: [platform: :host]
      ]
    ]
  ]
)

defmodule DfmVsExla do
  import Nx.Defn

  defn gelu_tanh(x) do
    c = 0.7978845608028654
    0.5 * x * (1.0 + Nx.tanh(c * (x + 0.044715 * Nx.pow(x, 3.0))))
  end

  defn swiglu_chain(x, y) do
    a = x * Nx.sigmoid(x) * y
    b = Nx.tanh(a * 0.5 + 0.1)
    Nx.exp(-b * b) * a + Nx.sqrt(Nx.abs(y) + 1.0e-5)
  end

  defn softmax_last(x) do
    m = Nx.reduce_max(x, axes: [-1], keep_axes: true)
    e = Nx.exp(x - m)
    e / Nx.sum(e, axes: [-1], keep_axes: true)
  end

  defn rms_norm(x, gamma) do
    sq_mean = Nx.sum(x * x, axes: [-1], keep_axes: true) / Nx.axis_size(x, -1)
    x * Nx.rsqrt(sq_mean + 1.0e-5) * gamma
  end

  defn matmul(a, b) do
    Nx.dot(a, b)
  end

  defn matmul_nt(a, b) do
    Nx.dot(a, [1], b, [1])
  end

  defn conv2d_same(x, k) do
    Nx.conv(x, k, padding: :same)
  end

  defn causal_sdpa(q, k, v) do
    {_b, _h, s, d} = Nx.shape(q)
    scale = Nx.rsqrt(Nx.as_type(d, Nx.type(q)))
    scores = Nx.multiply(Nx.dot(q, [3], [0, 1], k, [3], [0, 1]), scale)
    rows = Nx.iota({s, s}, axis: 0)
    cols = Nx.iota({s, s}, axis: 1)
    mask = Nx.less_equal(cols, rows)
    fill = Nx.Constants.neg_infinity(Nx.type(scores))
    masked = Nx.select(Nx.broadcast(mask, Nx.shape(scores), axes: [2, 3]), scores, fill)
    probs = softmax_last(masked)
    Nx.dot(probs, [3], [0, 1], v, [2], [0, 1])
  end

  defn flash_decode(q, k, v) do
    {_b, _h, _sq, d} = Nx.shape(q)
    scale = Nx.rsqrt(Nx.as_type(d, Nx.type(q)))
    scores = Nx.multiply(Nx.dot(q, [3], [0, 1], k, [3], [0, 1]), scale)
    probs = softmax_last(scores)
    Nx.dot(probs, [3], [0, 1], v, [2], [0, 1])
  end

  defn mlp_forward(x, w1, b1, w2, b2) do
    h = Nx.dot(x, w1) + b1
    h = h * Nx.sigmoid(h)
    logits = Nx.dot(h, w2) + b2
    softmax_last(logits)
  end

  defn first_scalar(t) do
    Nx.reshape(t, {:auto})[0]
  end

  # Steady-state pipelined timing: runs `iters` GPU executions back-to-back and
  # synchronizes once at the end (via a 1-element scalar read for EXLA, avoiding
  # PJRT's full-tensor ToLiteralSync D2H copy, and GPU.sync() for DFM).
  defp time_pipelined_ms(run_fn, sync_fn, iters) do
    # Warmup
    last_w = Enum.reduce(1..5, nil, fn _, _ -> run_fn.() end)
    sync_fn.(last_w)

    # Best of 3 runs of `iters` back-to-back launches
    samples =
      for _ <- 1..3 do
        t0 = System.monotonic_time(:microsecond)
        last = Enum.reduce(1..iters, nil, fn _, _ -> run_fn.() end)
        sync_fn.(last)
        (System.monotonic_time(:microsecond) - t0) / 1000.0 / iters
      end
      |> Enum.sort()

    Enum.at(samples, 1)
  end

  defp diff_stats(dfm_t, exla_t) do
    a_bin = Nx.backend_copy(dfm_t, Nx.BinaryBackend)
    b_bin = Nx.backend_copy(exla_t, Nx.BinaryBackend)
    a = Nx.backend_copy(a_bin, {EXLA.Backend, client: :host}) |> Nx.as_type(:f32)
    b = Nx.backend_copy(b_bin, {EXLA.Backend, client: :host}) |> Nx.as_type(:f32)
    diff = Nx.abs(Nx.subtract(a, b))
    mean_err = diff |> Nx.mean() |> Nx.to_number()
    max_err = diff |> Nx.reduce_max() |> Nx.to_number()
    {mean_err, max_err}
  end

  defp rand_normal(key, mean, std, shape, type) do
    {t, next_key} =
      Nx.with_default_backend({EXLA.Backend, client: :host}, fn ->
        Nx.Random.normal(key, mean, std, shape: shape, type: type)
      end)

    {Nx.backend_copy(t, Nx.BinaryBackend), next_key}
  end

  def run do
    {:ok, mojo_ver} = DarkFlameMaster.mojo_version()

    IO.puts(
      "Mojo: #{mojo_ver} | EXLA: #{Application.spec(:exla, :vsn)} | XLA: #{Application.spec(:xla, :vsn)}"
    )

    IO.puts(String.duplicate("=", 116))

    IO.puts(
      String.pad_trailing("Workload", 36) <>
        String.pad_leading("EXLA GPU", 12) <>
        String.pad_leading("DFM GPU", 12) <>
        String.pad_leading("DFM/EXLA", 10) <>
        String.pad_leading("DFM Metric", 16) <>
        String.pad_leading("Mean Err", 14) <>
        String.pad_leading("Max Err", 14)
    )

    IO.puts(String.duplicate("-", 116))

    key = Nx.Random.key(42)

    x_gelu = Nx.linspace(-3.0, 3.0, n: 4_194_304, type: :f32)

    run_case("Fused GELU (4M f32)", &gelu_tanh/1, [x_gelu], 30, [], [], fn ms ->
      fmt_bw(4_194_304 * 8, ms)
    end)

    x_gelu64 =
      Nx.with_default_backend({EXLA.Backend, client: :host}, fn ->
        Nx.linspace(-3.0, 3.0, n: 67_108_864, type: :f32)
      end)
      |> Nx.backend_copy(Nx.BinaryBackend)

    run_case("Fused GELU (64M f32, 512 MB)", &gelu_tanh/1, [x_gelu64], 15, [], [], fn ms ->
      fmt_bw(67_108_864 * 8, ms)
    end)

    {x1, key} = rand_normal(key, 0.0, 1.0, {4_194_304}, :f32)
    {x2, key} = rand_normal(key, 0.0, 1.0, {4_194_304}, :f32)

    run_case("Fused 8-op Chain (4M f32)", &swiglu_chain/2, [x1, x2], 30, [], [], fn ms ->
      fmt_bw(4_194_304 * 12, ms)
    end)

    {x_sm, key} = rand_normal(key, 0.0, 1.0, {512, 1024}, :f32)

    run_case("Softmax (512x1024 f32)", &softmax_last/1, [x_sm], 40, [], [], fn ms ->
      fmt_bw(512 * 1024 * 8, ms)
    end)

    gamma = Nx.linspace(0.5, 1.5, n: 1024, type: :f32)

    run_case("RMSNorm (512x1024 f32)", &rms_norm/2, [x_sm, gamma], 40, [], [], fn ms ->
      fmt_bw(512 * 1024 * 8, ms)
    end)

    for n <- [2048, 4096] do
      flops = 2.0 * n * n * n
      {a32, key} = rand_normal(key, 0.0, 0.05, {n, n}, :f32)
      {b32, key} = rand_normal(key, 0.0, 0.05, {n, n}, :f32)

      run_case("MatMul #{n}x#{n} (f32 TF32)", &matmul/2, [a32, b32], 20, [], [], fn ms ->
        fmt_tf(flops, ms)
      end)

      run_case(
        "MatMul #{n}x#{n} (f32 strict IEEE)",
        &matmul/2,
        [a32, b32],
        15,
        [precision: :highest],
        [allow_tf32: false],
        fn ms -> fmt_tf(flops, ms) end
      )

      {a16, b16} =
        Nx.with_default_backend({EXLA.Backend, client: :host}, fn ->
          {Nx.as_type(a32, :f16) |> Nx.backend_copy(Nx.BinaryBackend),
           Nx.as_type(b32, :f16) |> Nx.backend_copy(Nx.BinaryBackend)}
        end)

      run_case("MatMul #{n}x#{n} (f16)", &matmul/2, [a16, b16], 25, [], [], fn ms ->
        fmt_tf(flops, ms)
      end)

      {ab16, bb16} =
        Nx.with_default_backend({EXLA.Backend, client: :host}, fn ->
          {Nx.as_type(a32, :bf16) |> Nx.backend_copy(Nx.BinaryBackend),
           Nx.as_type(b32, :bf16) |> Nx.backend_copy(Nx.BinaryBackend)}
        end)

      run_case("MatMul #{n}x#{n} (bf16)", &matmul/2, [ab16, bb16], 25, [], [], fn ms ->
        fmt_tf(flops, ms)
      end)

      {af8, bf8} =
        Nx.with_default_backend({EXLA.Backend, client: :host}, fn ->
          {Nx.as_type(a32, :f8_e4m3fn) |> Nx.backend_copy(Nx.BinaryBackend),
           Nx.as_type(b32, :f8_e4m3fn) |> Nx.backend_copy(Nx.BinaryBackend)}
        end)

      run_case("MatMul #{n}x#{n} (f8_e4m3fn NN)", &matmul/2, [af8, bf8], 20, [], [], fn ms ->
        fmt_tf(flops, ms)
      end)

      run_case("MatMul #{n}x#{n} (f8_e4m3fn NT)", &matmul_nt/2, [af8, bf8], 20, [], [], fn ms ->
        fmt_tf(flops, ms)
      end)

      _ = key
    end

    {cx32, key} = rand_normal(key, 0.0, 0.2, {1, 64, 56, 56}, :f32)
    {ck32, key} = rand_normal(key, 0.0, 0.2, {64, 64, 3, 3}, :f32)
    cflops = 2.0 * 64 * 64 * 9 * 56 * 56

    run_case("Conv2D 1x64x56x56 3x3 (f32)", &conv2d_same/2, [cx32, ck32], 30, [], [], fn ms ->
      fmt_tf(cflops, ms)
    end)

    run_case(
      "Conv2D 1x64x56x56 3x3 (f16)",
      &conv2d_same/2,
      [Nx.as_type(cx32, :f16), Nx.as_type(ck32, :f16)],
      30,
      [],
      [],
      fn ms -> fmt_tf(cflops, ms) end
    )

    {q_fa, key} = rand_normal(key, 0.0, 0.2, {1, 32, 1024, 128}, :f16)
    {k_fa, key} = rand_normal(key, 0.0, 0.2, {1, 32, 1024, 128}, :f16)
    {v_fa, key} = rand_normal(key, 0.0, 0.2, {1, 32, 1024, 128}, :f16)
    fa_flops = 2.0 * 32 * 1024 * 1024 * 128 * 2 / 2.0

    run_case(
      "Causal SDPA (32hx1024x128 f16)",
      &causal_sdpa/3,
      [q_fa, k_fa, v_fa],
      25,
      [],
      [],
      fn ms -> fmt_tf(fa_flops, ms) end
    )

    {q_dec, key} = rand_normal(key, 0.0, 0.2, {1, 32, 1, 128}, :f16)
    {k_dec, key} = rand_normal(key, 0.0, 0.2, {1, 32, 2048, 128}, :f16)
    {v_dec, key} = rand_normal(key, 0.0, 0.2, {1, 32, 2048, 128}, :f16)
    dec_bytes = 2 * 32 * 2048 * 128 * 2

    run_case(
      "Split-K FlashDecode (32hx1x2048)",
      &flash_decode/3,
      [q_dec, k_dec, v_dec],
      30,
      [],
      [],
      fn ms -> fmt_bw(dec_bytes, ms) end
    )

    {xm, key} = rand_normal(key, 0.0, 1.0, {256, 1024}, :f32)
    {w1, key} = rand_normal(key, 0.0, 0.04, {1024, 1024}, :f32)
    {b1, key} = rand_normal(key, 0.0, 0.04, {1024}, :f32)
    {w2, key} = rand_normal(key, 0.0, 0.04, {1024, 256}, :f32)
    {b2, _key} = rand_normal(key, 0.0, 0.04, {256}, :f32)

    run_case(
      "MLP+Softmax (256x1024 f32)",
      &mlp_forward/5,
      [xm, w1, b1, w2, b2],
      30,
      [],
      [],
      fn _ -> "-" end
    )

    IO.puts(String.duplicate("=", 116))

    IO.puts(
      "Device-resident inputs; pipelined steady-state GPU latency with end-of-batch stream sync (median of 3 runs)."
    )
  end

  defp run_case(label, fun, args_bin, iters, exla_extra_opts, dfm_extra_opts, metric_fn) do
    args_exla = Enum.map(args_bin, &Nx.backend_copy(&1, {EXLA.Backend, client: :cuda}))
    args_dfm = Enum.map(args_bin, &Nx.backend_copy(&1, {DarkFlameMaster.Backend, device: :gpu}))

    exla_opts = Keyword.merge([compiler: EXLA, client: :cuda], exla_extra_opts)
    exla_fn = Nx.Defn.compile(fun, args_exla, exla_opts)

    dfm_opts = Keyword.merge([compiler: DarkFlameMaster, device: :gpu], dfm_extra_opts)
    dfm_fn = Nx.Defn.compile(fun, args_dfm, dfm_opts)

    exla_out = apply(exla_fn, args_exla)
    dfm_out = apply(dfm_fn, args_dfm)
    DarkFlameMaster.GPU.sync()
    {mean_err, max_err} = diff_stats(dfm_out, exla_out)

    exla_sync_fn = Nx.Defn.compile(&first_scalar/1, [exla_out], compiler: EXLA, client: :cuda)

    sync_exla = fn t ->
      _ = exla_sync_fn.(t) |> Nx.to_binary()
      :ok
    end

    sync_dfm = fn _ -> DarkFlameMaster.GPU.sync() end

    exla_ms = time_pipelined_ms(fn -> apply(exla_fn, args_exla) end, sync_exla, iters)
    dfm_ms = time_pipelined_ms(fn -> apply(dfm_fn, args_dfm) end, sync_dfm, iters)
    speedup = exla_ms / dfm_ms

    IO.puts(
      String.pad_trailing(label, 36) <>
        String.pad_leading(fmt_ms(exla_ms), 12) <>
        String.pad_leading(fmt_ms(dfm_ms), 12) <>
        String.pad_leading(fmt_x(speedup), 10) <>
        String.pad_leading(metric_fn.(dfm_ms), 16) <>
        String.pad_leading(fmt_err(mean_err), 14) <>
        String.pad_leading(fmt_err(max_err), 14)
    )
  end

  defp fmt_ms(ms), do: :io_lib.format("~.3f ms", [ms]) |> IO.iodata_to_binary()
  defp fmt_x(x), do: :io_lib.format("~.2fx", [x]) |> IO.iodata_to_binary()
  defp fmt_err(e), do: :io_lib.format("~.2e", [e * 1.0]) |> IO.iodata_to_binary()

  defp fmt_bw(bytes, ms),
    do: :io_lib.format("~.1f GB/s", [bytes / (ms * 1.0e6)]) |> IO.iodata_to_binary()

  defp fmt_tf(flops, ms),
    do: :io_lib.format("~.2f TFLOPS", [flops / (ms * 1.0e9)]) |> IO.iodata_to_binary()
end

DfmVsExla.run()
