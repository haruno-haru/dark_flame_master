defmodule DarkFlameMaster.Bench do
  import Nx.Defn

  defn gelu_tanh(x) do
    c = 0.7978845608028654
    0.5 * x * (1.0 + Nx.tanh(c * (x + 0.044715 * Nx.pow(x, 3.0))))
  end

  defn softmax_last(x) do
    m = Nx.reduce_max(x, axes: [-1], keep_axes: true)
    e = Nx.exp(x - m)
    e / Nx.sum(e, axes: [-1], keep_axes: true)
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

  def time_ms(fun, iters) do
    # Warmup
    _ = fun.()
    t0 = System.monotonic_time(:microsecond)
    for _ <- 1..iters, do: fun.()
    t1 = System.monotonic_time(:microsecond)
    (t1 - t0) / 1000.0 / iters
  end

  def max_diff(a, b) do
    a
    |> Nx.subtract(b)
    |> Nx.abs()
    |> Nx.reduce_max()
    |> Nx.to_number()
  end

  def run do
    {:ok, mojo_ver} = DarkFlameMaster.mojo_version()
    IO.puts("Mojo: #{mojo_ver} | CPUs: #{:erlang.system_info(:logical_processors_available)}")
    IO.puts(String.duplicate("=", 86))

    IO.puts(
      String.pad_trailing("Workload", 30) <>
        String.pad_leading("Nx.Binary", 12) <>
        String.pad_leading("DFM CPU", 12) <>
        String.pad_leading("DFM GPU", 12) <>
        String.pad_leading("CPU x", 10) <>
        String.pad_leading("GPU x", 10)
    )

    IO.puts(String.duplicate("-", 86))

    # 1. Fused GELU (1M f32)
    x_gelu = Nx.linspace(-3.0, 3.0, n: 1_000_000, type: :f32)
    run_case("Fused GELU (1M f32)", &gelu_tanh/1, [x_gelu], 2, 50, 20)

    # 2. Softmax (256 x 1024 f32)
    key = Nx.Random.key(1)
    {x_sm, key} = Nx.Random.normal(key, shape: {256, 1024}, type: :f32)
    run_case("Softmax (256x1024 f32)", &softmax_last/1, [x_sm], 2, 30, 20)

    # 3. 2D MatMul (512 x 512 f32)
    {a, key} = Nx.Random.normal(key, shape: {512, 512}, type: :f32)
    {b, key} = Nx.Random.normal(key, shape: {512, 512}, type: :f32)
    run_case("MatMul (512x512 f32)", &matmul/2, [a, b], 1, 20, 20)

    # 4. 2-Layer MLP + Softmax (128x512 -> 512 -> 128 f32)
    {x, key} = Nx.Random.normal(key, shape: {128, 512}, type: :f32)
    {w1, key} = Nx.Random.normal(key, 0.0, 0.05, shape: {512, 512}, type: :f32)
    {b1, key} = Nx.Random.normal(key, 0.0, 0.05, shape: {512}, type: :f32)
    {w2, key} = Nx.Random.normal(key, 0.0, 0.05, shape: {512, 128}, type: :f32)
    {b2, _key} = Nx.Random.normal(key, 0.0, 0.05, shape: {128}, type: :f32)
    run_case("MLP+Softmax (128x512x512)", &mlp_forward/5, [x, w1, b1, w2, b2], 1, 20, 20)

    IO.puts(String.duplicate("=", 86))
  end

  defp run_case(label, fun, args, ref_iters, cpu_iters, gpu_iters) do
    ref_fn = Nx.Defn.compile(fun, args, compiler: Nx.Defn.Evaluator)
    cpu_fn = Nx.Defn.compile(fun, args, compiler: DarkFlameMaster, device: :cpu)
    gpu_fn = Nx.Defn.compile(fun, args, compiler: DarkFlameMaster, device: :gpu)

    ref_out = apply(ref_fn, args)
    cpu_out = apply(cpu_fn, args)
    gpu_out = apply(gpu_fn, args)

    cpu_err = max_diff(cpu_out, ref_out)
    gpu_err = max_diff(gpu_out, ref_out)

    if cpu_err > 1.0e-2 or gpu_err > 1.0e-2 do
      raise "Accuracy check failed for #{label}: cpu_err=#{cpu_err} gpu_err=#{gpu_err}"
    end

    ref_ms = time_ms(fn -> apply(ref_fn, args) end, ref_iters)
    cpu_ms = time_ms(fn -> apply(cpu_fn, args) end, cpu_iters)
    gpu_ms = time_ms(fn -> apply(gpu_fn, args) end, gpu_iters)

    IO.puts(
      String.pad_trailing(label, 30) <>
        String.pad_leading(fmt_ms(ref_ms), 12) <>
        String.pad_leading(fmt_ms(cpu_ms), 12) <>
        String.pad_leading(fmt_ms(gpu_ms), 12) <>
        String.pad_leading(fmt_x(ref_ms / cpu_ms), 10) <>
        String.pad_leading(fmt_x(ref_ms / gpu_ms), 10)
    )
  end

  defp fmt_ms(ms), do: :io_lib.format("~.2f ms", [ms]) |> IO.iodata_to_binary()
  defp fmt_x(x), do: :io_lib.format("~.1fx", [x]) |> IO.iodata_to_binary()
end

DarkFlameMaster.Bench.run()
