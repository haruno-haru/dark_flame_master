alias DarkFlameMaster.GPU
alias DarkFlameMaster.GPU.JIT
alias DarkFlameMaster.GPU.JIT.KernelSig
alias DarkFlameMaster.GPU.JIT.KernelSig.Arg

defmodule Metal4JitBench do
  @warmup_msl """
  #include <metal_stdlib>
  using namespace metal;
  struct W { uint n; };
  kernel void dfm_jit_warmup(device float *out [[buffer(0)]], constant W &p [[buffer(1)]], uint gid [[thread_position_in_grid]], uint gsize [[threads_per_grid]]) {
      for (uint i = gid; i < p.n; i += gsize) { out[i] = 0.0f; }
  }
  """

  @bench_msl """
  #pragma METAL fp contract(off)
  #include <metal_stdlib>
  using namespace metal;

  struct BenchParams {
      uint n;
  };

  kernel void dfm_jit_bench_gelu_f32(
      const device float *x [[buffer(0)]],
      const device float *bias [[buffer(1)]],
      device float *out [[buffer(2)]],
      constant BenchParams &p [[buffer(3)]],
      uint gid [[thread_position_in_grid]],
      uint gsize [[threads_per_grid]]
  ) {
      for (uint i = gid; i < p.n; i += gsize) {
          float v = x[i] + bias[i];
          float c = 0.7978845608028654f * (v + 0.044715f * v * v * v);
          out[i] = 0.5f * v * (1.0f + tanh(c));
      }
  }

  kernel void dfm_jit_bench_gelu_f32_inplace(
      const device float *x_unused [[buffer(0)]],
      const device float *bias [[buffer(1)]],
      device float *out [[buffer(2)]],
      constant BenchParams &p [[buffer(3)]],
      uint gid [[thread_position_in_grid]],
      uint gsize [[threads_per_grid]]
  ) {
      (void)x_unused;
      for (uint i = gid; i < p.n; i += gsize) {
          float v = out[i] + bias[i];
          float c = 0.7978845608028654f * (v + 0.044715f * v * v * v);
          out[i] = 0.5f * v * (1.0f + tanh(c));
      }
  }
  """

  def warmup_compiler(ctx) do
    sig = %KernelSig{
      args: [%Arg{access: :write, full_write: true, elem_bytes: 4, dyn_words: [0]}],
      params_len: 4
    }

    {:ok, k} = JIT.lower({:raw, %{source: @warmup_msl, entry: "dfm_jit_warmup", sig: sig}})
    {:ok, [_], [_]} = JIT.load_all([k], ctx, disk_cache: false, gpu_jit: true)
    :ok
  end

  def build_kernel(salt) do
    src = "// bench_salt=#{salt}\n" <> @bench_msl

    sig = %KernelSig{
      args: [
        %Arg{access: :read, elem_bytes: 4, dyn_words: [0]},
        %Arg{access: :read, elem_bytes: 4, dyn_words: [0]},
        %Arg{access: :write, full_write: true, elem_bytes: 4, dyn_words: [0]}
      ],
      params_len: 4,
      alias_a: 0,
      alias_b: 2,
      tg_multiple: 32,
      tg_max: 256
    }

    {:ok, kernel} =
      JIT.lower(
        {:raw,
         %{
           source: src,
           entry: "dfm_jit_bench_gelu_f32",
           entry_inplace: "dfm_jit_bench_gelu_f32_inplace",
           sig: sig
         }}
      )

    kernel
  end

  def run_child(mode, cache_dir, salt) do
    {:ok, ctx} = GPU.context()
    # Warm up MTLCompilerService XPC connection once on an unrelated kernel.
    warmup_compiler(ctx)
    kernel = build_kernel(salt)

    t0 = System.monotonic_time(:microsecond)
    {:ok, [_ref], [meta]} = JIT.load_all([kernel], ctx, cache_dir: cache_dir, gpu_jit: true)
    t1 = System.monotonic_time(:microsecond)

    wall_ms = (t1 - t0) / 1000.0
    archive_hit = if meta.archive == :hit, do: 1, else: 0
    lib_ms = meta.lib_ns / 1_000_000.0
    pso_ms = meta.pso_ns / 1_000_000.0

    l1_us =
      if mode == "warm" do
        iters = 1000
        l0 = System.monotonic_time(:microsecond)

        for _ <- 1..iters do
          {:ok, [_], [%{l1_hit: true}]} =
            JIT.load_all([kernel], ctx, cache_dir: cache_dir, gpu_jit: true)
        end

        l1 = System.monotonic_time(:microsecond)
        (l1 - l0) / iters
      else
        0.0
      end

    IO.puts(
      "CHILD_RESULT #{mode} #{:erlang.float_to_binary(wall_ms, decimals: 3)} #{archive_hit} #{meta.archive} #{:erlang.float_to_binary(lib_ms, decimals: 3)} #{:erlang.float_to_binary(pso_ms, decimals: 3)} #{:erlang.float_to_binary(l1_us, decimals: 3)}"
    )
  end

  def run do
    case System.get_env("DFM_JIT_BENCH_CHILD_MODE") do
      nil ->
        run_parent()

      mode ->
        salt = System.fetch_env!("DFM_JIT_BENCH_SALT")
        cache_dir = System.fetch_env!("DFM_JIT_BENCH_CACHE_DIR")
        run_child(mode, cache_dir, salt)
    end
  end

  defp spawn_child!(mode, salt, cache_dir) do
    {out, 0} =
      System.cmd(
        "mix",
        ["run", "--no-compile", __ENV__.file],
        env: [
          {"DFM_JIT_BENCH_CHILD_MODE", mode},
          {"DFM_JIT_BENCH_SALT", salt},
          {"DFM_JIT_BENCH_CACHE_DIR", cache_dir}
        ],
        stderr_to_stdout: true
      )

    [_, ^mode, wall_ms, hit, archive, lib_ms, pso_ms, l1_us] =
      Regex.run(
        ~r/CHILD_RESULT\s+(\S+)\s+([0-9.]+)\s+(\d+)\s+(\S+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)/,
        out
      )

    %{
      wall_ms: wall_ms,
      archive_hit: hit,
      archive: archive,
      lib_ms: lib_ms,
      pso_ms: pso_ms,
      l1_us: l1_us
    }
  end

  defp run_parent do
    {:ok, _ctx} = GPU.context()
    info = GPU.metal4_bridge_info()

    unless info.jit_ok do
      IO.puts("Metal 4 JIT unavailable on this host (#{info.reason}).")
      System.halt(0)
    end

    rand = :crypto.strong_rand_bytes(8) |> Base.encode16(case: :lower)

    tmp =
      Path.join(
        System.tmp_dir!(),
        "dfm_jit_bench_#{System.pid()}_#{System.unique_integer([:positive, :monotonic])}_#{rand}"
      )

    File.mkdir!(tmp)
    File.chmod!(tmp, 0o700)

    try do
      salt = "cold_#{System.os_time(:nanosecond)}"

      # 1. Process A: Cold compile into empty archive cache, then exit cleanly.
      cold = spawn_child!("cold", salt, tmp)

      # 2. Process B: Fresh BEAM process warm reload from MTLBinaryArchive + L1 ETS lookup.
      warm = spawn_child!("warm", salt, tmp)

      IO.puts("Metal 4 Runtime JIT Benchmark")

      IO.puts(
        "  Device:              #{info.device_name} (#{info.gpu_arch}, OS #{info.os_build}, MSL #{info.jit_lang})"
      )

      IO.puts(
        "  Cold compile:        #{cold.wall_ms} ms (lib=#{cold.lib_ms} ms, pso=#{cold.pso_ms} ms, archive=#{cold.archive})"
      )

      IO.puts(
        "  Cross-proc warm:     #{warm.wall_ms} ms (lib=#{warm.lib_ms} ms, pso=#{warm.pso_ms} ms, archive_hit=#{warm.archive_hit})"
      )

      IO.puts("  In-process L1 ETS:   #{warm.l1_us} us")
    after
      File.rm_rf!(tmp)
    end
  end
end

Metal4JitBench.run()
