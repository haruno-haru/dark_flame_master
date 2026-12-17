Mix.install([
  {:nx, "~> 1.1"},
  {:emlx, "~> 0.6"},
  {:dark_flame_master, path: Path.expand("..", __DIR__)}
])

defmodule DfmVsEmlx do
  import Nx.Defn

  defn gelu_tanh(x) do
    c = 0.7978845608028654
    0.5 * x * (1.0 + Nx.tanh(c * (x + 0.044715 * Nx.pow(x, 3.0))))
  end

  defn swiglu_chain(x, y) do
    # Deep multi-op fused elementwise chain (8 ops)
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

  defn mlp_forward(x, w1, b1, w2, b2) do
    h = Nx.dot(x, w1) + b1
    h = h * Nx.sigmoid(h)
    logits = Nx.dot(h, w2) + b2
    softmax_last(logits)
  end

  defp sync_emlx(%Nx.Tensor{} = t) do
    # Force MLX lazy graph evaluation to complete cleanly for fair wall-clock timing
    _ = Nx.to_binary(t)
    :ok
  end

  defp sync_emlx_device(%Nx.Tensor{data: %EMLX.Backend{}} = t) do
    EMLX.eval(EMLX.Backend.from_nx(t))
    :ok
  end

  defp sync_emlx_device(t), do: sync_emlx(t)

  defp time_ms(fun, iters) do
    _ = fun.()
    _ = fun.()
    t0 = System.monotonic_time(:microsecond)
    for _ <- 1..iters, do: fun.()
    t1 = System.monotonic_time(:microsecond)
    (t1 - t0) / 1000.0 / iters
  end

  defp max_diff(a, b) do
    a_bin = Nx.backend_copy(a, Nx.BinaryBackend)
    b_bin = Nx.backend_copy(b, Nx.BinaryBackend)

    a_bin
    |> Nx.subtract(b_bin)
    |> Nx.abs()
    |> Nx.reduce_max()
    |> Nx.to_number()
  end

  def run do
    {:ok, mojo_ver} = DarkFlameMaster.mojo_version()
    IO.puts("Mojo: #{mojo_ver} | CPUs: #{:erlang.system_info(:logical_processors_available)} | EMLX: #{Application.spec(:emlx, :vsn)}")
    IO.puts(String.duplicate("=", 115))

    IO.puts(
      String.pad_trailing("Workload", 26) <>
        String.pad_leading("EMLX CPU", 12) <>
        String.pad_leading("DFM CPU", 12) <>
        String.pad_leading("EMLX GPU*", 13) <>
        String.pad_leading("DFM GPU*", 13) <>
        String.pad_leading("EMLX+D2H", 13) <>
        String.pad_leading("DFM+D2H", 13) <>
        String.pad_leading("err", 10)
    )

    IO.puts(String.duplicate("-", 115))

    key = Nx.Random.key(42)

    # 1. Fused GELU (4M f32 = 16 MB)
    x_gelu = Nx.linspace(-3.0, 3.0, n: 4_000_000, type: :f32)
    run_case("Fused GELU (4M f32)", &gelu_tanh/1, [x_gelu], 30)

    # 2. Deep fused chain (4M f32 = 16 MB)
    {x1, key} = Nx.Random.normal(key, shape: {4_000_000}, type: :f32)
    {x2, key} = Nx.Random.normal(key, shape: {4_000_000}, type: :f32)
    run_case("Fused 8-op Chain (4M)", &swiglu_chain/2, [x1, x2], 30)

    # 3. Softmax (512 x 1024 f32)
    {x_sm, key} = Nx.Random.normal(key, shape: {512, 1024}, type: :f32)
    run_case("Softmax (512x1024)", &softmax_last/1, [x_sm], 30)

    # 4. RMSNorm (512 x 1024 f32)
    gamma = Nx.linspace(0.5, 1.5, n: 1024, type: :f32)
    run_case("RMSNorm (512x1024)", &rms_norm/2, [x_sm, gamma], 30)

    # 5. MatMul (1024 x 1024 f32)
    {a, key} = Nx.Random.normal(key, shape: {1024, 1024}, type: :f32)
    {b, key} = Nx.Random.normal(key, shape: {1024, 1024}, type: :f32)
    run_case("MatMul (1024x1024)", &matmul/2, [a, b], 20)

    # 6. 2-Layer MLP + Softmax (256 x 1024 -> 1024 -> 256)
    {x, key} = Nx.Random.normal(key, shape: {256, 1024}, type: :f32)
    {w1, key} = Nx.Random.normal(key, 0.0, 0.04, shape: {1024, 1024}, type: :f32)
    {b1, key} = Nx.Random.normal(key, 0.0, 0.04, shape: {1024}, type: :f32)
    {w2, key} = Nx.Random.normal(key, 0.0, 0.04, shape: {1024, 256}, type: :f32)
    {b2, _key} = Nx.Random.normal(key, 0.0, 0.04, shape: {256}, type: :f32)
    run_case("MLP+Softmax (256x1024)", &mlp_forward/5, [x, w1, b1, w2, b2], 20)

    IO.puts(String.duplicate("=", 115))
    IO.puts("* GPU* = device-resident inputs/outputs (EMLX.Backend vs DarkFlameMaster.Backend, synchronized each iter);")
    IO.puts("  +D2H = full host BinaryBackend round-trip (H2D + compute + D2H).")
  end

  defp run_case(label, fun, args_bin, iters) do
    args_emlx_cpu = Enum.map(args_bin, &Nx.backend_copy(&1, {EMLX.Backend, device: :cpu}))
    args_emlx_gpu = Enum.map(args_bin, &Nx.backend_copy(&1, {EMLX.Backend, device: :gpu}))
    args_dfm_gpu = Enum.map(args_bin, &Nx.backend_copy(&1, {DarkFlameMaster.Backend, device: :gpu}))

    emlx_cpu_fn = Nx.Defn.compile(fun, args_emlx_cpu, compiler: EMLX)
    emlx_gpu_fn = Nx.Defn.compile(fun, args_emlx_gpu, compiler: EMLX)
    dfm_cpu_fn = Nx.Defn.compile(fun, args_bin, compiler: DarkFlameMaster, device: :cpu)
    dfm_gpu_dev_fn = Nx.Defn.compile(fun, args_dfm_gpu, compiler: DarkFlameMaster, device: :gpu, sync: true)
    dfm_gpu_host_fn = Nx.Defn.compile(fun, args_bin, compiler: DarkFlameMaster, device: :gpu)

    # Accuracy check against EMLX GPU
    emlx_ref = apply(emlx_gpu_fn, args_emlx_gpu)
    dfm_cpu_out = apply(dfm_cpu_fn, args_bin)
    dfm_gpu_out = apply(dfm_gpu_dev_fn, args_dfm_gpu)
    err = max(max_diff(dfm_cpu_out, emlx_ref), max_diff(dfm_gpu_out, emlx_ref))

    emlx_cpu_ms =
      time_ms(fn -> apply(emlx_cpu_fn, args_emlx_cpu) |> sync_emlx_device() end, iters)

    dfm_cpu_ms = time_ms(fn -> apply(dfm_cpu_fn, args_bin) end, iters)

    emlx_gpu_dev_ms =
      time_ms(fn -> apply(emlx_gpu_fn, args_emlx_gpu) |> sync_emlx_device() end, iters)

    dfm_gpu_dev_ms = time_ms(fn -> apply(dfm_gpu_dev_fn, args_dfm_gpu) end, iters)

    emlx_gpu_d2h_ms =
      time_ms(
        fn ->
          gpu_in = Enum.map(args_bin, &Nx.backend_copy(&1, {EMLX.Backend, device: :gpu}))
          apply(emlx_gpu_fn, gpu_in) |> sync_emlx()
        end,
        iters
      )

    dfm_gpu_d2h_ms = time_ms(fn -> apply(dfm_gpu_host_fn, args_bin) end, iters)

    IO.puts(
      String.pad_trailing(label, 26) <>
        String.pad_leading(fmt_ms(emlx_cpu_ms), 12) <>
        String.pad_leading(fmt_ms(dfm_cpu_ms), 12) <>
        String.pad_leading(fmt_ms(emlx_gpu_dev_ms), 13) <>
        String.pad_leading(fmt_ms(dfm_gpu_dev_ms), 13) <>
        String.pad_leading(fmt_ms(emlx_gpu_d2h_ms), 13) <>
        String.pad_leading(fmt_ms(dfm_gpu_d2h_ms), 13) <>
        String.pad_leading(fmt_err(err), 10)
    )
  end

  defp fmt_ms(ms), do: :io_lib.format("~.2f ms", [ms]) |> IO.iodata_to_binary()
  defp fmt_err(e), do: :io_lib.format("~.2e", [e * 1.0]) |> IO.iodata_to_binary()
end

DfmVsEmlx.run()
