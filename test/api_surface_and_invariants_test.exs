defmodule DarkFlameMaster.ApiSurfaceAndInvariantsTest do
  use DarkFlameMaster.Case, async: false

  import Nx.Defn

  alias DarkFlameMaster.{AOT, Backend, Coordinator, GPU, Kernel, NIF, Quantization, Toolchain}
  alias DarkFlameMaster.TestSupport.{LazyOnlyTensor, ScaledWeight}

  @cache_table :dark_flame_master_kernel_cache

  defn add_one(x) do
    Nx.add(x, 1.0)
  end

  defn fused_affine_tanh(x) do
    x |> Nx.multiply(1.25) |> Nx.add(0.5) |> Nx.tanh()
  end

  defn quant_mm_eval(x, qw) do
    Quantization.matmul(x, qw)
  end

  defn add_with_opts(x, opts \\ []) do
    opts = keyword!(opts, scale: 2.0)
    Nx.multiply(x, opts[:scale])
  end

  defn sum_named_feat(x) do
    Nx.sum(x, axes: [:feat])
  end

  defn apply_scaled_weight(x, %ScaledWeight{weight: w, scale: scale}) do
    Nx.add(x, Nx.multiply(w, scale))
  end

  defn sum_twenty_two(
         a1,
         a2,
         a3,
         a4,
         a5,
         a6,
         a7,
         a8,
         a9,
         a10,
         a11,
         a12,
         a13,
         a14,
         a15,
         a16,
         a17,
         a18,
         a19,
         a20,
         a21,
         a22
       ) do
    a1
    |> Nx.add(a2)
    |> Nx.add(a3)
    |> Nx.add(a4)
    |> Nx.add(a5)
    |> Nx.add(a6)
    |> Nx.add(a7)
    |> Nx.add(a8)
    |> Nx.add(a9)
    |> Nx.add(a10)
    |> Nx.add(a11)
    |> Nx.add(a12)
    |> Nx.add(a13)
    |> Nx.add(a14)
    |> Nx.add(a15)
    |> Nx.add(a16)
    |> Nx.add(a17)
    |> Nx.add(a18)
    |> Nx.add(a19)
    |> Nx.add(a20)
    |> Nx.add(a21)
    |> Nx.add(a22)
  end

  defn host_branch_above_512(x) do
    {seq, _d} = Nx.shape(x)
    if seq > 512, do: Nx.exp(x), else: Nx.sin(x)
  end

  defn user_guard_above_100(x) do
    {seq, _d} = Nx.shape(x)
    if seq > 100, do: raise(ArgumentError, "custom limit exceeded")
    Nx.add(x, 1.0)
  end

  defn no_fallback_custom_cpu(x) do
    DarkFlameMaster.mojo_kernel(
      [x],
      name: "no_fb_cpu",
      cpu: """
      def no_fb_fn(
          # comment with : colon and raises word
          src: Pointer[Float32, MutAnyOrigin],
          dst: Pointer[Float32, MutAnyOrigin],
      ):
          for i in range(4):
              dst[unsafe_offset=i] = src[unsafe_offset=i] + Float32(7.0)
      """,
      output: Nx.template({4}, :f32)
    )
  end

  defn int_div_rem(a, b) do
    {Nx.quotient(a, b), Nx.remainder(a, b)}
  end

  defn float_rem(a, b) do
    Nx.remainder(a, b)
  end

  defn(cast_to_s8(x), do: Nx.as_type(x, :s8))
  defn(cast_to_u8(x), do: Nx.as_type(x, :u8))
  defn(cast_to_s64(x), do: Nx.as_type(x, :s64))
  defn(cast_to_u64(x), do: Nx.as_type(x, :u64))

  defn neg_static_slice(x) do
    Nx.slice(x, [-1, -1], [2, 2])
  end

  defn dyn_u64_slice(x, s) do
    Nx.slice(x, [s], [2])
  end

  defn dyn_u64_gather(x, idx) do
    Nx.gather(x, idx)
  end

  defn dyn_u64_scatter_add(x, idx, updates) do
    Nx.indexed_add(x, idx, updates)
  end

  defn dyn_u64_scatter_put(x, idx, updates) do
    Nx.indexed_put(x, idx, updates)
  end

  defn slice_tensor_start_100(x) do
    Nx.slice(x, [Nx.tensor(100)], [4])
  end

  defn slice_tensor_start_5000(x) do
    Nx.slice(x, [Nx.tensor(5000)], [4])
  end

  defn slice_raw_int_start_100(x) do
    Nx.slice(x, [100], [4])
  end

  defn slice_raw_int_start_5000(x) do
    Nx.slice(x, [5000], [4])
  end

  defn put_tail_dyn(x, v) do
    {n} = Nx.shape(x)
    Nx.put_slice(x, [n - 1], v)
  end

  defn slice_tail_sum(x) do
    {n} = Nx.shape(x)
    Nx.sum(Nx.slice(x, [n - 4], [4]))
  end

  defn mismatched_fallback_kernel(x) do
    DarkFlameMaster.mojo_kernel(
      [x],
      name: "bad_out_fb",
      cpu: """
      def bad_out_fn(
          src: Pointer[Float32, MutAnyOrigin],
          dst: Pointer[Float32, MutAnyOrigin],
      ):
          for i in range(4):
              dst[unsafe_offset=i] = src[unsafe_offset=i]
      """,
      output: Nx.template({4}, :f32),
      fallback: fn a -> Nx.as_type(a, :f16) end
    )
  end

  deftransformp(neg_zero?(f), do: <<f::float-64>> == <<-0.0::float-64>>)

  defn zero_sign_opt(x, opts \\ []) do
    opts = keyword!(opts, sign: 0.0)
    if neg_zero?(opts[:sign]), do: Nx.negate(x), else: x
  end

  deftransformp eager_pad_constant do
    base = Nx.tensor([1.0, 2.0], type: :f32, backend: {Backend, device: :cpu})
    pad_val = Nx.tensor(0.0, type: :f32, backend: {Backend, device: :cpu})
    base |> Nx.pad(pad_val, [{1, 1, 0}]) |> Nx.backend_copy(Nx.BinaryBackend)
  end

  defn pad_captured_inside_defn(x) do
    # Exercises Backend.jit_op inside an active Nx.Defn trace (on_conflict: :force)
    Nx.add(x, eager_pad_constant())
  end

  defn custom_ten_input_sum_cpu(a1, a2, a3, a4, a5, a6, a7, a8, a9, a10) do
    DarkFlameMaster.mojo_kernel(
      [a1, a2, a3, a4, a5, a6, a7, a8, a9, a10],
      name: "ten_input_sum_cpu",
      cpu: """
      def _helper_that_raises(v: Float32) raises -> Float32:
          return v

      def ten_input_sum_cpu(
          p0: Pointer[Float32, MutAnyOrigin],
          p1: Pointer[Float32, MutAnyOrigin],
          p2: Pointer[Float32, MutAnyOrigin],
          p3: Pointer[Float32, MutAnyOrigin],
          p4: Pointer[Float32, MutAnyOrigin],
          p5: Pointer[Float32, MutAnyOrigin],
          p6: Pointer[Float32, MutAnyOrigin],
          p7: Pointer[Float32, MutAnyOrigin],
          p8: Pointer[Float32, MutAnyOrigin],
          p9: Pointer[Float32, MutAnyOrigin],
          dst: Pointer[Float32, MutAnyOrigin],
      ):
          for i in range(4):
              dst[unsafe_offset=i] = (
                  p0[unsafe_offset=i] + p1[unsafe_offset=i] + p2[unsafe_offset=i] +
                  p3[unsafe_offset=i] + p4[unsafe_offset=i] + p5[unsafe_offset=i] +
                  p6[unsafe_offset=i] + p7[unsafe_offset=i] + p8[unsafe_offset=i] +
                  p9[unsafe_offset=i]
              )
      """,
      cpu_symbol: "ten_input_sum_cpu",
      output: Nx.template({4}, :f32),
      fallback: fn x1, x2, x3, x4, x5, x6, x7, x8, x9, x10 ->
        x1
        |> Nx.add(x2)
        |> Nx.add(x3)
        |> Nx.add(x4)
        |> Nx.add(x5)
        |> Nx.add(x6)
        |> Nx.add(x7)
        |> Nx.add(x8)
        |> Nx.add(x9)
        |> Nx.add(x10)
      end
    )
  end

  defn custom_ten_input_sum_gpu(a1, a2, a3, a4, a5, a6, a7, a8, a9, a10) do
    DarkFlameMaster.mojo_kernel(
      [a1, a2, a3, a4, a5, a6, a7, a8, a9, a10],
      name: "ten_input_sum_gpu",
      gpu: """
      def _unused_helper_raises(v: Float32) raises -> Float32:
          return v

      def ten_input_sum_gpu(
          p0: Pointer[Float32, MutAnyOrigin],
          p1: Pointer[Float32, MutAnyOrigin],
          p2: Pointer[Float32, MutAnyOrigin],
          p3: Pointer[Float32, MutAnyOrigin],
          p4: Pointer[Float32, MutAnyOrigin],
          p5: Pointer[Float32, MutAnyOrigin],
          p6: Pointer[Float32, MutAnyOrigin],
          p7: Pointer[Float32, MutAnyOrigin],
          p8: Pointer[Float32, MutAnyOrigin],
          p9: Pointer[Float32, MutAnyOrigin],
          dst: Pointer[Float32, MutAnyOrigin],
      ):
          var i = Int(block_idx.x * block_dim.x + thread_idx.x)
          if i < 4:
              dst[unsafe_offset=i] = (
                  p0[unsafe_offset=i] + p1[unsafe_offset=i] + p2[unsafe_offset=i] +
                  p3[unsafe_offset=i] + p4[unsafe_offset=i] + p5[unsafe_offset=i] +
                  p6[unsafe_offset=i] + p7[unsafe_offset=i] + p8[unsafe_offset=i] +
                  p9[unsafe_offset=i]
              )
      """,
      gpu_symbol: "ten_input_sum_gpu",
      grid_dim: {1, 1, 1},
      block_dim: {4, 1, 1},
      output: Nx.template({4}, :f32),
      fallback: fn x1, x2, x3, x4, x5, x6, x7, x8, x9, x10 ->
        x1
        |> Nx.add(x2)
        |> Nx.add(x3)
        |> Nx.add(x4)
        |> Nx.add(x5)
        |> Nx.add(x6)
        |> Nx.add(x7)
        |> Nx.add(x8)
        |> Nx.add(x9)
        |> Nx.add(x10)
      end
    )
  end

  defp cache_size do
    case :ets.info(@cache_table, :size) do
      :undefined -> 0
      n when is_integer(n) -> n
    end
  end

  defp fresh_tmp_dir(prefix) do
    dir = Path.join(System.tmp_dir!(), "#{prefix}_#{System.unique_integer([:positive])}")
    File.mkdir_p!(dir)
    on_exit(fn -> File.rm_rf(dir) end)
    dir
  end

  defp wait_for_new_coordinator(old_pid, attempts_left) when attempts_left > 0 do
    case Process.whereis(Coordinator) do
      pid when is_pid(pid) and pid != old_pid ->
        pid

      _ ->
        receive do
        after
          5 -> wait_for_new_coordinator(old_pid, attempts_left - 1)
        end
    end
  end

  defp wait_for_new_coordinator(_old_pid, 0) do
    flunk("Coordinator did not restart within bounded timeout")
  end

  describe "public API surface and option validation" do
    test "Backend defaults to CPU device and rejects deprecated :target and unknown options" do
      t = Nx.tensor([1.0, 2.0, 3.0], type: :f32, backend: Backend)
      assert %Backend{device: :cpu, device_id: nil} = t.data

      assert_raise ArgumentError, ~r/unknown option :target/, fn ->
        Nx.tensor([1.0], type: :f32, backend: {Backend, target: :cpu})
      end

      assert_raise ArgumentError, ~r/unknown DarkFlameMaster\.Backend option/, fn ->
        Nx.tensor([1.0], type: :f32, backend: {Backend, bogus: true})
      end
    end

    test "compile, jit, Nx.Defn, and AOT reject deprecated :target, unknown keys, and invalid :output_backend" do
      x = Nx.tensor([1.0, 2.0], type: :f32)

      assert_raise ArgumentError, ~r/unknown option :target/, fn ->
        DarkFlameMaster.compile(&add_one/1, [x], target: :cpu)
      end

      assert_raise ArgumentError, ~r/unknown option :target/, fn ->
        DarkFlameMaster.jit(&add_one/1, target: :cpu)
      end

      assert_raise ArgumentError, ~r/unknown option :target/, fn ->
        Nx.Defn.compile(&add_one/1, [x], compiler: DarkFlameMaster, target: :cpu)
      end

      assert_raise ArgumentError, ~r/unknown DarkFlameMaster option/, fn ->
        DarkFlameMaster.compile(&add_one/1, [x], device: :cpu, bogus_option: true)
      end

      assert_raise ArgumentError, ~r/invalid :output_backend/, fn ->
        DarkFlameMaster.compile(&add_one/1, [x], device: :cpu, output_backend: :not_a_backend)
      end

      aot_dir = fresh_tmp_dir("dfm_aot_reject")

      assert_raise ArgumentError, ~r/unknown option :target/, fn ->
        AOT.precompile([{&add_one/1, [x], [target: :cpu]}], output_dir: aot_dir)
      end

      # Internal plumbing options must be rejected on public APIs
      assert_raise ArgumentError, ~r/unknown DarkFlameMaster option/, fn ->
        DarkFlameMaster.compile(&add_one/1, [x], device: :cpu, aot_build: %{})
      end

      assert_raise ArgumentError, ~r/unknown DarkFlameMaster option/, fn ->
        DarkFlameMaster.compile(&add_one/1, [x], device: :cpu, source_origins: [])
      end

      # Foreign global Nx.Defn default options (e.g., EXLA's :client) must not crash Nx.Defn path
      out_foreign =
        Nx.Defn.jit_apply(&add_one/1, [x], compiler: DarkFlameMaster, device: :cpu, client: :host)

      assert_all_close(out_foreign, Nx.tensor([2.0, 3.0], type: :f32))

      # dyn/3 rejects unknown options
      assert_raise ArgumentError, ~r/unknown keys/, fn ->
        DarkFlameMaster.dyn({:seq, 4}, :f32, bogus: true)
      end
    end

    test "compile_mojo, run_mojo, AOT {:mojo, ...}, and clean guard validate contracts strictly" do
      src = """
      from std.ffi import c_int

      @export("noop_sym")
      def noop_sym(inputs: Pointer[UInt64, MutAnyOrigin], outputs: Pointer[UInt64, MutAnyOrigin]) abi("C") -> c_int:
          return 0
      """

      assert_raise ArgumentError, ~r/requires the :symbol option/, fn ->
        DarkFlameMaster.compile_mojo(src, [])
      end

      assert_raise ArgumentError, ~r/non-empty string/, fn ->
        DarkFlameMaster.compile_mojo(src, symbol: "")
      end

      assert_raise ArgumentError, ~r/does not accept :device or :target/, fn ->
        DarkFlameMaster.compile_mojo(src, symbol: "noop_sym", device: :gpu)
      end

      assert_raise ArgumentError, ~r/does not accept :device or :target/, fn ->
        DarkFlameMaster.compile_mojo(src, symbol: "noop_sym", target: :cpu)
      end

      assert_raise ArgumentError, ~r/unknown compile_mojo\/2 option/, fn ->
        DarkFlameMaster.compile_mojo(src, symbol: "noop_sym", bogus: true)
      end

      assert {:error, msg} = Kernel.compile(src, symbol: "noop_sym", device: :gpu)
      assert msg =~ "only compiles CPU Mojo kernels"

      aot_dir = fresh_tmp_dir("dfm_aot_mojo_guard")

      assert_raise ArgumentError, ~r/does not accept :device or :target/, fn ->
        AOT.precompile([{:mojo, src, symbol: "noop_sym", device: :gpu}], output_dir: aot_dir)
      end

      assert_raise ArgumentError, ~r/unknown AOT/, fn ->
        AOT.precompile([{:mojo, src, symbol: "noop_sym", bogus: true}], output_dir: aot_dir)
      end

      # clean: true refuses to wipe a non-empty directory that lacks manifest.etf
      non_manifest_dir = fresh_tmp_dir("dfm_non_manifest")
      sentinel = Path.join(non_manifest_dir, "important.txt")
      File.write!(sentinel, "keep")

      assert_raise ArgumentError, ~r/does not contain manifest\.etf/, fn ->
        AOT.precompile([], output_dir: non_manifest_dir, clean: true)
      end

      assert File.regular?(sentinel)

      # Plain-data {:dyn, shape, type} specs work in AOT.precompile (for config/config.exs)
      dyn_aot_dir = fresh_tmp_dir("dfm_aot_plain_dyn")

      assert {:ok, summary} =
               AOT.precompile([{&add_one/1, [{:dyn, {:seq, 4}, :f32}], device: :cpu}],
                 output_dir: dyn_aot_dir
               )

      assert summary.compiled + summary.cached >= 1

      # run_mojo validates output specs and rejects sub-byte types cleanly via {:error, ...}
      {:ok, k} = DarkFlameMaster.compile_mojo(src, symbol: "noop_sym")
      assert {:error, {:invalid_output_spec, _}} = DarkFlameMaster.run_mojo(k, [], [:bogus])
      assert {:error, {:invalid_output_spec, _}} = DarkFlameMaster.run_mojo(k, [], [{{4}, :u4}])
      assert {:error, {:invalid_output_spec, _}} = DarkFlameMaster.run_mojo(k, [], [{{-1}, :f32}])
    end

    test "facade removes duplicate GPU helpers in favor of DarkFlameMaster.GPU" do
      Code.ensure_loaded!(DarkFlameMaster)
      refute function_exported?(DarkFlameMaster, :gpu_devices, 1)
      refute function_exported?(DarkFlameMaster, :gpu_device_count, 1)
      refute function_exported?(DarkFlameMaster, :sync, 1)
      refute function_exported?(Kernel, :clear_cache, 0)
      refute function_exported?(GPU, :with_reclaim, 1)
      refute function_exported?(GPU, :device_count!, 1)
    end
  end

  describe "plan caching, one-shot force, and cache-key isolation" do
    test "Nx.Defn.jit_apply hits ETS plan cache while closures capturing tensors never serve stale values" do
      x = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32)

      # First call populates ETS plan cache
      out1 = Nx.Defn.jit_apply(&add_one/1, [x], compiler: DarkFlameMaster, device: :cpu)
      assert_all_close(out1, Nx.tensor([2.0, 3.0, 4.0, 5.0], type: :f32))

      ets_after_first = cache_size()
      out2 = Nx.Defn.jit_apply(&add_one/1, [x], compiler: DarkFlameMaster, device: :cpu)
      assert_all_close(out2, out1)
      assert cache_size() == ets_after_first

      # Capturing different runtime host tensors in closures hits cache per content hash and isolates values
      make_adder = fn bias -> fn t -> Nx.add(t, bias) end end
      f10 = make_adder.(Nx.tensor([10.0, 10.0, 10.0, 10.0], type: :f32))
      f99 = make_adder.(Nx.tensor([99.0, 99.0, 99.0, 99.0], type: :f32))

      assert_all_close(
        Nx.Defn.jit_apply(f10, [x], compiler: DarkFlameMaster, device: :cpu),
        Nx.tensor([11.0, 12.0, 13.0, 14.0], type: :f32)
      )

      ets_after_f10 = cache_size()

      assert_all_close(
        Nx.Defn.jit_apply(f10, [x], compiler: DarkFlameMaster, device: :cpu),
        Nx.tensor([11.0, 12.0, 13.0, 14.0], type: :f32)
      )

      assert cache_size() == ets_after_f10

      assert_all_close(
        Nx.Defn.jit_apply(f99, [x], compiler: DarkFlameMaster, device: :cpu),
        Nx.tensor([100.0, 101.0, 102.0, 103.0], type: :f32)
      )

      # Backend compiled fallbacks (e.g. Nx.pad capturing a template) hit ETS cache on repeat calls
      bx = Nx.tensor([1.0, 2.0, 3.0], type: :f32, backend: {Backend, device: :cpu})
      p1 = Nx.pad(bx, 0.0, [{1, 1, 0}])
      ets_after_pad = cache_size()
      p2 = Nx.pad(bx, 0.0, [{1, 1, 0}])

      assert_all_close(
        Nx.backend_copy(p1, Nx.BinaryBackend),
        Nx.backend_copy(p2, Nx.BinaryBackend)
      )

      assert cache_size() == ets_after_pad

      # Defn with keyword list option argument (Nx wraps key fun in Nx.Defn.Compiler.fun/2) caches cleanly
      o1 =
        Nx.Defn.jit_apply(&add_with_opts/2, [x, [scale: 3.0]],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      ets_after_opts = cache_size()

      o2 =
        Nx.Defn.jit_apply(&add_with_opts/2, [x, [scale: 3.0]],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert_all_close(o1, Nx.tensor([3.0, 6.0, 9.0, 12.0], type: :f32))
      assert_all_close(o2, o1)
      assert cache_size() == ets_after_opts

      # Nx.Defn.grad caches cleanly
      grad_fn = Nx.Defn.grad(fn t -> Nx.sum(Nx.multiply(t, t)) end)
      g1 = Nx.Defn.jit_apply(grad_fn, [x], compiler: DarkFlameMaster, device: :cpu)
      ets_after_grad = cache_size()
      g2 = Nx.Defn.jit_apply(grad_fn, [x], compiler: DarkFlameMaster, device: :cpu)
      assert_all_close(g1, Nx.tensor([2.0, 4.0, 6.0, 8.0], type: :f32))
      assert_all_close(g2, g1)
      assert cache_size() == ets_after_grad

      # IEx / Code.eval_string closures (carrying :elixir eval handlers in env) cache cleanly
      {eval_fun, _} = Code.eval_string("fn t -> Nx.add(t, 2.0) end")
      j_eval = DarkFlameMaster.jit(eval_fun, device: :cpu)
      e1 = j_eval.(x)
      ets_after_eval = cache_size()
      e2 = j_eval.(x)
      assert_all_close(e1, Nx.tensor([3.0, 4.0, 5.0, 6.0], type: :f32))
      assert_all_close(e2, e1)
      assert cache_size() == ets_after_eval

      # Improper list in closure env safely bypasses cache without crashing
      improper = Enum.at([[1 | 2]], 0)
      imp_fun = fn t -> if improper != nil, do: Nx.add(t, 1.0), else: t end
      assert_all_close(DarkFlameMaster.jit_apply(imp_fun, [x], device: :cpu), out1)
    end

    test "Nx.Defn.jit and DarkFlameMaster.jit with force: true are one-shot and do not leak shared libraries" do
      dir = fresh_tmp_dir("dfm_force_oneshot")
      x = Nx.tensor([3.0, 4.0], type: :f32)
      ext = Toolchain.shared_lib_ext()
      priv_dir = Toolchain.node_private_cache_dir()

      priv_before =
        Path.wildcard(Path.join([priv_dir, "**", "libdfm_*" <> ext])) |> MapSet.new()

      jitted = DarkFlameMaster.jit(&add_one/1, device: :cpu, force: true, cache_dir: dir)

      assert_all_close(jitted.(x), Nx.tensor([4.0, 5.0], type: :f32))

      priv_after_first =
        Path.wildcard(Path.join([priv_dir, "**", "libdfm_*" <> ext])) |> MapSet.new()

      assert MapSet.size(MapSet.difference(priv_after_first, priv_before)) == 1
      ets_after_first = cache_size()

      # 2nd and 3rd calls must hit ETS cache without recompiling or creating new private artifacts
      assert_all_close(jitted.(x), Nx.tensor([4.0, 5.0], type: :f32))
      assert_all_close(jitted.(x), Nx.tensor([4.0, 5.0], type: :f32))

      priv_after_repeat =
        Path.wildcard(Path.join([priv_dir, "**", "libdfm_*" <> ext])) |> MapSet.new()

      assert cache_size() == ets_after_first
      assert priv_after_repeat == priv_after_first

      # Nx.Defn.jit with force: true must also be one-shot per cache key
      dir_defn = fresh_tmp_dir("dfm_defn_force_oneshot")
      priv_before_defn = priv_after_repeat

      defn_jit =
        Nx.Defn.jit(&add_one/1,
          compiler: DarkFlameMaster,
          device: :cpu,
          force: true,
          cache_dir: dir_defn
        )

      assert_all_close(defn_jit.(x), Nx.tensor([4.0, 5.0], type: :f32))

      priv_after_defn_1 =
        Path.wildcard(Path.join([priv_dir, "**", "libdfm_*" <> ext])) |> MapSet.new()

      assert MapSet.size(MapSet.difference(priv_after_defn_1, priv_before_defn)) == 1

      assert_all_close(defn_jit.(x), Nx.tensor([4.0, 5.0], type: :f32))
      assert_all_close(defn_jit.(x), Nx.tensor([4.0, 5.0], type: :f32))

      priv_after_defn_3 =
        Path.wildcard(Path.join([priv_dir, "**", "libdfm_*" <> ext])) |> MapSet.new()

      assert priv_after_defn_3 == priv_after_defn_1
    end

    test "cache key and compile/3 isolate named tensors, reject vectorized tensors, and verify struct metadata and strict static equality" do
      dir_a = fresh_tmp_dir("dfm_iso_a")
      dir_b = fresh_tmp_dir("dfm_iso_b")
      x = Nx.tensor([1.0, 2.0], type: :f32)

      ja = DarkFlameMaster.jit(&add_one/1, device: :cpu, cache_dir: dir_a)
      jb = DarkFlameMaster.jit(&add_one/1, device: :cpu, cache_dir: dir_b)

      assert_all_close(ja.(x), Nx.tensor([2.0, 3.0], type: :f32))
      assert_all_close(jb.(x), Nx.tensor([2.0, 3.0], type: :f32))

      libs_a = Path.wildcard(Path.join([dir_a, "**", "libdfm_*" <> Toolchain.shared_lib_ext()]))
      libs_b = Path.wildcard(Path.join([dir_b, "**", "libdfm_*" <> Toolchain.shared_lib_ext()]))
      assert length(libs_a) == 1
      assert length(libs_b) == 1

      # Named tensors with swapped axis names must NOT collide in jit cache
      t_bf = Nx.tensor([[1.0, 2.0], [10.0, 20.0]], type: :f32, names: [:b, :feat])
      t_fb = Nx.tensor([[1.0, 2.0], [10.0, 20.0]], type: :f32, names: [:feat, :b])
      j_named = DarkFlameMaster.jit(&sum_named_feat/1, device: :cpu)
      assert_all_close(j_named.(t_bf), Nx.tensor([3.0, 30.0], type: :f32))
      assert_all_close(j_named.(t_fb), Nx.tensor([11.0, 22.0], type: :f32))

      # compile/3 must reject mismatched tensor names at call time
      c_named = DarkFlameMaster.compile(&sum_named_feat/1, [t_bf], device: :cpu)
      assert_raise ArgumentError, ~r/argument tensor names mismatch/, fn -> c_named.(t_fb) end

      # Vectorized tensors must raise clearly instead of silently flattening
      vect = Nx.vectorize(Nx.tensor([[1.0, 2.0], [3.0, 4.0]], type: :f32), :batch)

      assert_raise ArgumentError, ~r/does not support vectorized tensors/, fn ->
        DarkFlameMaster.compile(&add_one/1, [vect], device: :cpu)
      end

      assert_raise ArgumentError, ~r/does not support vectorized tensors/, fn ->
        DarkFlameMaster.jit_apply(&add_one/1, [vect], device: :cpu)
      end

      # Custom Nx.Container struct with identical tensor shapes/types but different non-tensor :scale
      w = Nx.tensor([2.0, 3.0], type: :f32)
      s2 = %ScaledWeight{weight: w, scale: 2.0}
      s5 = %ScaledWeight{weight: w, scale: 5.0}

      j_scaled = DarkFlameMaster.jit(&apply_scaled_weight/2, device: :cpu)
      assert_all_close(j_scaled.(x, s2), Nx.tensor([5.0, 8.0], type: :f32))
      assert_all_close(j_scaled.(x, s5), Nx.tensor([11.0, 17.0], type: :f32))

      # compile/3 must reject changed non-tensor struct metadata at runtime
      c_scaled = DarkFlameMaster.compile(&apply_scaled_weight/2, [x, s2], device: :cpu)
      assert_all_close(c_scaled.(x, s2), Nx.tensor([5.0, 8.0], type: :f32))

      assert_raise ArgumentError, ~r/struct container metadata mismatch/, fn ->
        c_scaled.(x, s5)
      end

      # compile/3 static non-container arg uses strict !== (1 vs 1.0 rejected)
      c_opts = DarkFlameMaster.compile(&add_with_opts/2, [x, [scale: 2]], device: :cpu)

      assert_raise ArgumentError, ~r/static compile-time argument mismatch/, fn ->
        c_opts.(x, scale: 2.0)
      end
    end

    test "dynamic probe catches host branches above 512 and preserves user ArgumentError checks" do
      x_tmpl = DarkFlameMaster.dyn({:seq, 4}, :f32)

      assert_raise ArgumentError, ~r/dynamic compilation failed/, fn ->
        DarkFlameMaster.compile(&host_branch_above_512/1, [x_tmpl], device: :cpu)
      end

      assert_raise ArgumentError, ~r/custom limit exceeded/, fn ->
        DarkFlameMaster.compile(&user_guard_above_100/1, [x_tmpl], device: :cpu)
      end
    end
  end

  describe "removed artificial limits, custom kernel contracts, and integer safety" do
    test "compile and jit support functions with >20 arguments (22-arity compiled wrap_arity)" do
      args = for i <- 1..22, do: Nx.tensor([i * 1.0, i * 2.0], type: :f32)
      expected = Nx.tensor([253.0, 506.0], type: :f32)

      compiled = DarkFlameMaster.compile(&sum_twenty_two/22, args, device: :cpu)
      assert_all_close(apply(compiled, args), expected)

      jitted = DarkFlameMaster.jit(&sum_twenty_two/22, device: :cpu)
      assert_all_close(apply(jitted, args), expected)
    end

    test "mojo_kernel without :fallback fails loudly via Nx.runtime_call, validates opts, and parses fn + comments" do
      x = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32)

      # Works on DarkFlameMaster CPU (auto-detected `fn no_fb_fn`, ignored `#` comment with `: raises`)
      assert_all_close(
        Nx.Defn.jit_apply(&no_fallback_custom_cpu/1, [x],
          compiler: DarkFlameMaster,
          device: :cpu
        ),
        Nx.tensor([8.0, 9.0, 10.0, 11.0], type: :f32)
      )

      # Fails loudly on non-DarkFlameMaster evaluator AND traced default expr is :runtime_call (never silent zeros)
      assert_raise RuntimeError, ~r/has no :fallback/, fn ->
        Nx.Defn.jit_apply(&no_fallback_custom_cpu/1, [x], compiler: Nx.Defn.Evaluator)
      end

      traced = Nx.Defn.debug_expr_apply(&no_fallback_custom_cpu/1, [Nx.template({4}, :f32)])
      assert %Nx.Defn.Expr{op: :block, args: [_, _, default_expr, _]} = traced.data
      assert %Nx.Defn.Expr{op: :metadata, args: [inner_rc, %{custom_grad: _}]} = default_expr.data
      assert %Nx.Defn.Expr{op: :runtime_call} = inner_rc.data

      # Gradients through mojo_kernel without :fallback must raise (never return silent zeros)
      grad_no_fb = Nx.Defn.grad(&Nx.sum(no_fallback_custom_cpu(&1)))

      assert_raise ArgumentError, ~r/not differentiable without a :fallback/, fn ->
        Nx.Defn.jit_apply(grad_no_fb, [x], compiler: DarkFlameMaster, device: :cpu)
      end

      assert_raise ArgumentError, ~r/not differentiable without a :fallback/, fn ->
        Nx.Defn.jit_apply(grad_no_fb, [x], compiler: Nx.Defn.Evaluator)
      end

      # Fallback returning incompatible shape/type with :output must raise
      assert_raise ArgumentError, ~r/incompatible with :output template/, fn ->
        Nx.Defn.jit_apply(&mismatched_fallback_kernel/1, [x],
          compiler: DarkFlameMaster,
          device: :cpu
        )
      end

      # Option validation rejects typos, non-function :fallback, and malformed :grid_dim
      assert_raise ArgumentError, ~r/unknown mojo_kernel\/2 option/, fn ->
        DarkFlameMaster.CustomKernel.do_mojo_kernel([Nx.template({4}, :f32)],
          output: Nx.template({4}, :f32),
          cpu: "fn f(): pass",
          fallbak: fn a -> a end
        )
      end

      assert_raise ArgumentError, ~r/:fallback must be a function or nil/, fn ->
        DarkFlameMaster.CustomKernel.do_mojo_kernel([Nx.template({4}, :f32)],
          output: Nx.template({4}, :f32),
          cpu: "fn f(): pass",
          fallback: :not_a_fun
        )
      end

      assert_raise ArgumentError, ~r/:grid_dim element/, fn ->
        DarkFlameMaster.CustomKernel.do_mojo_kernel([Nx.template({4}, :f32)],
          output: Nx.template({4}, :f32),
          gpu: "def g(): pass",
          grid_dim: :bad,
          block_dim: 64
        )
      end
    end

    test "integer quotient and remainder guard divide-by-zero and INT_MIN / -1 without SIGFPE" do
      s8_a = Nx.tensor([-128, 7, -7, 10], type: :s8)
      s8_b = Nx.tensor([-1, 0, 2, 3], type: :s8)

      {q8, r8} =
        Nx.Defn.jit_apply(&int_div_rem/2, [s8_a, s8_b], compiler: DarkFlameMaster, device: :cpu)

      assert Nx.to_flat_list(q8) == [-128, 0, -3, 3]
      assert Nx.to_flat_list(r8) == [0, 0, -1, 1]

      s64_a = Nx.tensor([-9_223_372_036_854_775_808, 42], type: :s64)
      s64_b = Nx.tensor([-1, 0], type: :s64)

      {q64, r64} =
        Nx.Defn.jit_apply(&int_div_rem/2, [s64_a, s64_b], compiler: DarkFlameMaster, device: :cpu)

      assert Nx.to_flat_list(q64) == [-9_223_372_036_854_775_808, 0]
      assert Nx.to_flat_list(r64) == [0, 0]

      u32_a = Nx.tensor([10, 7], type: :u32)
      u32_b = Nx.tensor([0, 3], type: :u32)

      {qu, ru} =
        Nx.Defn.jit_apply(&int_div_rem/2, [u32_a, u32_b], compiler: DarkFlameMaster, device: :cpu)

      assert Nx.to_flat_list(qu) == [0, 2]
      assert Nx.to_flat_list(ru) == [0, 1]
    end

    test "Quantization validates options and struct shapes" do
      w = Nx.iota({4, 64}, type: :f32)

      assert_raise ArgumentError, ~r/unknown keys/, fn ->
        Quantization.quantize(w, bits: 4, group_size: 64, bogus: true)
      end

      qw = Quantization.quantize(w, bits: 4, group_size: 64)

      assert_raise ArgumentError, ~r/unknown keys/, fn ->
        Quantization.new(qw.packed, qw.scales, qw.biases, bogus: true)
      end

      bad_qw = %{qw | shape: {8, 64}}

      assert_raise ArgumentError, ~r/does not match expected/, fn ->
        Quantization.dequantize(bad_qw)
      end
    end

    test "concurrent Toolchain.write_manifest_batch! preserves all entries and resets stale headers" do
      dir = fresh_tmp_dir("dfm_manifest_serial")

      entry_meta = %{
        standalone: true,
        effective_target: "--target-triple aarch64-unknown-linux-gnu",
        target_flags: [],
        native_host_cpu: false,
        apple_metal4_mma: false,
        required_cpu_features: [],
        os_arch_abi: Toolchain.host_os_arch_abi()
      }

      tasks =
        for i <- 1..8 do
          Task.async(fn ->
            Toolchain.write_manifest_batch!(dir, [
              %{
                key: "k_#{i}",
                filename: "libdfm_#{i}.so",
                device: :cpu,
                semver: {1, 2},
                apple_fallback_gpu: false,
                meta: entry_meta
              }
            ])
          end)
        end

      Enum.each(tasks, &Task.await(&1, 10_000))
      manifest = Toolchain.read_manifest(dir)
      assert map_size(manifest.entries) == 8

      # Overwrite header with a stale cache_schema and verify next batch resets stale entries
      stale = %{manifest | cache_schema: 0}
      File.write!(Path.join(dir, "manifest.etf"), :erlang.term_to_binary(stale))

      Toolchain.write_manifest_batch!(dir, [
        %{
          key: "fresh_key",
          filename: "libdfm_fresh.so",
          device: :cpu,
          semver: {1, 2},
          apple_fallback_gpu: false,
          meta: entry_meta
        }
      ])

      reset_manifest = Toolchain.read_manifest(dir)
      assert Map.keys(reset_manifest.entries) == ["fresh_key"]
    end

    test "mojo_kernel supports >8 inputs on CPU and ignores raises in helper functions" do
      args = for i <- 1..10, do: Nx.tensor([i * 1.0, i * 2.0, i * 3.0, i * 4.0], type: :f32)
      expected = Nx.tensor([55.0, 110.0, 165.0, 220.0], type: :f32)

      compiled = DarkFlameMaster.compile(&custom_ten_input_sum_cpu/10, args, device: :cpu)
      assert_all_close(apply(compiled, args), expected)
      assert_all_close(Nx.Defn.jit_apply(&custom_ten_input_sum_cpu/10, args), expected)
    end

    @tag :gpu
    test "mojo_kernel supports >8 inputs on GPU and ignores raises in helper functions" do
      args = for i <- 1..10, do: Nx.tensor([i * 1.0, i * 2.0, i * 3.0, i * 4.0], type: :f32)
      expected = Nx.tensor([55.0, 110.0, 165.0, 220.0], type: :f32)

      compiled = DarkFlameMaster.compile(&custom_ten_input_sum_gpu/10, args, device: :gpu)
      assert_all_close(apply(compiled, args), expected)
    end

    test "Backend supports >8-tensor concatenate/stack and rank-5 transpose on CPU" do
      tensors =
        for i <- 1..12,
            do:
              Nx.tensor([[i * 1.0, i * 1.0 + 0.5]], type: :f32, backend: {Backend, device: :cpu})

      refs = Enum.map(tensors, &Nx.backend_copy(&1, Nx.BinaryBackend))

      assert_all_close(
        Nx.backend_copy(Nx.concatenate(tensors, axis: 0), Nx.BinaryBackend),
        Nx.concatenate(refs, axis: 0)
      )

      assert_all_close(
        Nx.backend_copy(Nx.stack(tensors, axis: 0), Nx.BinaryBackend),
        Nx.stack(refs, axis: 0)
      )

      t5_ref = Nx.iota({2, 2, 2, 2, 2}, type: :f32, backend: Nx.BinaryBackend)
      t5 = Nx.backend_copy(t5_ref, {Backend, device: :cpu})

      assert_all_close(
        Nx.backend_copy(Nx.transpose(t5, axes: [4, 2, 0, 3, 1]), Nx.BinaryBackend),
        Nx.transpose(t5_ref, axes: [4, 2, 0, 3, 1])
      )
    end
  end

  describe "GPU zero-copy aliasing, zero-byte sentinel, mixed :host invoke, and OOM isolation" do
    @tag :gpu
    test "GPU reshape, squeeze, and same-device backend_copy alias zero-copy with independent deallocation" do
      gpu = {Backend, device: :gpu}
      :ok = GPU.free_pooled_memory()
      {:ok, %{live_bytes: base_live}} = GPU.memory_info()

      src_host = Nx.iota({1, 256, 1, 256}, type: :f32, backend: Nx.BinaryBackend)
      orig = Nx.backend_copy(src_host, gpu)
      {:ok, %{live_bytes: after_orig}} = GPU.memory_info()
      assert after_orig > base_live

      reshaped = Nx.reshape(orig, {256, 256})
      squeezed = Nx.squeeze(orig)
      copied = Nx.backend_copy(orig, gpu)

      # Zero additional VRAM allocated for zero-copy aliases
      {:ok, %{live_bytes: after_aliases}} = GPU.memory_info()
      assert after_aliases == after_orig

      # Deallocating original must keep every alias intact and readable (read inside isolated
      # task so temporary zero-copy resource binaries on unified memory are collected cleanly).
      :ok = Nx.backend_deallocate(orig)
      assert :already_deallocated == Nx.backend_deallocate(orig)

      Task.async(fn ->
        assert_all_close(
          Nx.backend_copy(reshaped, Nx.BinaryBackend),
          Nx.reshape(src_host, {256, 256})
        )

        assert_all_close(Nx.backend_copy(squeezed, Nx.BinaryBackend), Nx.squeeze(src_host))
        assert_all_close(Nx.backend_copy(copied, Nx.BinaryBackend), src_host)
      end)
      |> Task.await(15_000)

      # Backing stays live until all aliases are deallocated
      {:ok, %{live_bytes: still_live}} = GPU.memory_info()
      assert still_live == after_orig

      :ok = Nx.backend_deallocate(reshaped)
      :ok = Nx.backend_deallocate(squeezed)
      :ok = Nx.backend_deallocate(copied)
      :erlang.garbage_collect()
      :ok = GPU.free_pooled_memory()

      {:ok, %{live_bytes: after_all}} = GPU.memory_info()
      assert after_all == base_live
    end

    @tag :gpu
    test "zero-byte GPU tensor allocates zero VRAM and round-trips cleanly" do
      gpu = {Backend, device: :gpu}
      :ok = GPU.free_pooled_memory()
      {:ok, %{live_bytes: base_live}} = GPU.memory_info()

      empty = Nx.from_binary(<<>>, :f32, backend: gpu) |> Nx.reshape({0, 4})
      {:ok, %{live_bytes: after_empty}} = GPU.memory_info()
      assert after_empty == base_live
      assert Nx.to_binary(empty) == <<>>
      assert :ok == Nx.backend_deallocate(empty)
    end

    @tag :gpu
    test "GPU :host execution accepts mixed GPU-resident and host BinaryBackend inputs without re-uploading" do
      gpu_weight =
        Nx.tensor([10.0, 20.0, 30.0, 40.0], type: :f32, backend: {Backend, device: :gpu})

      host_x = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32, backend: Nx.BinaryBackend)

      fun = fn x, w -> Nx.add(x, w) end

      compiled =
        DarkFlameMaster.compile(fun, [host_x, gpu_weight],
          device: :gpu,
          output_backend: Nx.BinaryBackend
        )

      out = compiled.(host_x, gpu_weight)
      assert %Nx.BinaryBackend{} = out.data
      assert_all_close(out, Nx.tensor([11.0, 22.0, 33.0, 44.0], type: :f32))
      :ok = Nx.backend_deallocate(gpu_weight)
    end

    @tag :gpu
    test "NIF.gpu_counters and Coordinator.reclaim_oom keep caller mailbox clean" do
      {:ok, ctx} = GPU.context()
      counters = NIF.gpu_counters(ctx)
      assert is_map(counters)
      assert is_integer(counters.live_bytes)
      assert is_integer(counters.alloc_seq)

      assert :ok == Coordinator.reclaim_oom(ctx, 0)
      assert :ok == Coordinator.reclaim_oom(ctx, 0)
      assert {:message_queue_len, 0} == Process.info(self(), :message_queue_len)
    end

    @tag :gpu
    test "partial GPU to_binary does not pin unified VRAM, compile strips GPU template payloads, and GPU closures cache cleanly" do
      gpu = {Backend, device: :gpu}
      :ok = GPU.free_pooled_memory()
      {:ok, %{live_bytes: base_live}} = GPU.memory_info()

      # 1. Partial to_binary (as used by inspect/2) must NOT pin the full VRAM backing
      big_host = Nx.iota({256, 256}, type: :f32, backend: Nx.BinaryBackend)
      big_gpu = Nx.backend_copy(big_host, gpu)
      {:ok, %{live_bytes: with_big}} = GPU.memory_info()
      assert with_big > base_live

      partial = Nx.to_binary(big_gpu, limit: 4)
      assert byte_size(partial) == 16
      :ok = Nx.backend_deallocate(big_gpu)
      :erlang.garbage_collect()
      :ok = GPU.free_pooled_memory()

      # Keeping `partial` alive must not pin the 256 KiB VRAM backing
      {:ok, %{live_bytes: after_partial}} = GPU.memory_info()
      assert after_partial == base_live
      assert byte_size(partial) == 16

      # 2. compile/3 must strip live GPU tensors from schema.template_args
      tmpl_gpu = Nx.backend_copy(big_host, gpu)
      compiled = DarkFlameMaster.compile(&add_one/1, [tmpl_gpu], device: :gpu)
      :ok = Nx.backend_deallocate(tmpl_gpu)
      :erlang.garbage_collect()
      :ok = GPU.free_pooled_memory()
      {:ok, %{live_bytes: after_compile}} = GPU.memory_info()
      assert after_compile == base_live
      assert is_function(compiled, 1)

      # 3. Closure capturing a host weight tensor compiled for GPU caches cleanly without re-uploading
      w_host = Nx.tensor([10.0, 20.0, 30.0, 40.0], type: :f32, backend: Nx.BinaryBackend)
      x_gpu = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32, backend: gpu)
      j_gpu_cap = DarkFlameMaster.jit(fn t -> Nx.add(t, w_host) end, device: :gpu)

      r1 = j_gpu_cap.(x_gpu)
      ets_after_cap = cache_size()
      r2 = j_gpu_cap.(x_gpu)
      assert cache_size() == ets_after_cap

      assert_all_close(
        Nx.backend_copy(r1, Nx.BinaryBackend),
        Nx.tensor([11.0, 22.0, 33.0, 44.0], type: :f32)
      )

      assert_all_close(
        Nx.backend_copy(r2, Nx.BinaryBackend),
        Nx.tensor([11.0, 22.0, 33.0, 44.0], type: :f32)
      )

      :ok = Nx.backend_deallocate(r1)
      :ok = Nx.backend_deallocate(r2)
      :ok = Nx.backend_deallocate(x_gpu)
    end

    @tag :gpu
    test "GPU.device_info, independent memory/cache limits, and Quantization.matmul mixed CPU+GPU operands work cleanly" do
      {:ok, info} = GPU.device_info(device_id: 0)
      assert is_binary(info.name) and info.name != ""
      assert is_binary(info.api) and info.api != ""

      # Independent set_memory_limit and set_cache_limit must not clobber each other
      {:ok, before} = GPU.memory_info()

      try do
        :ok = GPU.set_memory_limit(512 * 1024 * 1024)
        :ok = GPU.set_cache_limit(64 * 1024 * 1024)
        {:ok, m1} = GPU.memory_info()
        assert m1.memory_limit == 512 * 1024 * 1024
        assert m1.cache_limit == 64 * 1024 * 1024

        :ok = GPU.set_memory_limit(256 * 1024 * 1024)
        {:ok, m2} = GPU.memory_info()
        assert m2.memory_limit == 256 * 1024 * 1024
        assert m2.cache_limit == 64 * 1024 * 1024
      after
        :ok = GPU.set_memory_limit(before.memory_limit)
        :ok = GPU.set_cache_limit(before.cache_limit)
      end

      # Quantization.matmul with CPU activation + GPU QuantizedWeight runs on GPU
      w_host = Nx.iota({8, 64}, type: :f32, backend: Nx.BinaryBackend) |> Nx.divide(512.0)
      x_cpu = Nx.iota({2, 64}, type: :f32, backend: {Backend, device: :cpu}) |> Nx.divide(64.0)

      qw_gpu =
        Quantization.quantize(Nx.backend_copy(w_host, {Backend, device: :gpu}),
          bits: 4,
          group_size: 64
        )

      y_gpu = Quantization.matmul(x_cpu, qw_gpu)
      assert %Backend{device: :gpu} = y_gpu.data

      qw_ref = Quantization.quantize(w_host, bits: 4, group_size: 64)
      y_ref = Quantization.matmul(Nx.backend_copy(x_cpu, Nx.BinaryBackend), qw_ref)
      assert_all_close(Nx.backend_copy(y_gpu, Nx.BinaryBackend), y_ref, atol: 1.0e-3)

      # Dynamic GPU kernel with scratch_bytes == 0 executes safely (non-NULL empty sentinel)
      dyn_add =
        DarkFlameMaster.compile(&add_one/1, [DarkFlameMaster.dyn({:seq, 8}, :f32)], device: :gpu)

      out_dyn = dyn_add.(Nx.iota({5, 8}, type: :f32, backend: {Backend, device: :gpu}))

      assert_all_close(
        Nx.backend_copy(out_dyn, Nx.BinaryBackend),
        Nx.add(Nx.iota({5, 8}, type: :f32), 1.0)
      )
    end

    @tag :gpu
    test "user GPU memory/cache limits and device_api survive Coordinator restart and conflicting memory_mode fails closed" do
      {:ok, info} = GPU.device_info(device_id: 0)
      {:ok, before} = GPU.memory_info()
      custom_mem = 384 * 1024 * 1024
      custom_cache = 48 * 1024 * 1024

      try do
        :ok = GPU.set_memory_limit(custom_mem)
        :ok = GPU.set_cache_limit(custom_cache)

        # Conflicting memory_mode request on an active GPU context must fail closed
        if before.host_wrap do
          assert {:error, msg} = GPU.context(device_id: 0, gpu_memory_mode: :discrete)
          assert msg =~ "already initialized in unified memory mode"
        else
          assert {:error, msg} = GPU.context(device_id: 0, gpu_memory_mode: :unified)
          assert msg =~ "already initialized in discrete memory mode"
        end

        # Stop Coordinator and wait for supervisor to restart a fresh Coordinator instance
        old_pid = Process.whereis(Coordinator)
        assert is_pid(old_pid)
        ref = Process.monitor(old_pid)
        Process.exit(old_pid, :kill)
        assert_receive {:DOWN, ^ref, :process, ^old_pid, :killed}, 5_000

        new_pid = wait_for_new_coordinator(old_pid, 400)
        assert new_pid != old_pid

        # Re-attaching the existing native GPU context must preserve user limits, restore
        # device_api, and ignore invalid init-only env vars on Coordinator restart
        prev_chunk = System.get_env("DFM_PINNED_STAGING_CHUNK_BYTES")

        {:ok, after_restart} =
          try do
            System.put_env("DFM_PINNED_STAGING_CHUNK_BYTES", "1")
            GPU.memory_info()
          after
            if is_nil(prev_chunk) do
              System.delete_env("DFM_PINNED_STAGING_CHUNK_BYTES")
            else
              System.put_env("DFM_PINNED_STAGING_CHUNK_BYTES", prev_chunk)
            end
          end

        assert after_restart.memory_limit == custom_mem
        assert after_restart.cache_limit == custom_cache
        assert Coordinator.runtime_get({GPU, :device_api, 0}) == {:ok, info.api}
      after
        :ok = GPU.set_memory_limit(before.memory_limit)
        :ok = GPU.set_cache_limit(before.cache_limit)
      end
    end
  end

  describe "slice/gather bounds, dynamic put_slice, float remainder/cast semantics, and task safety" do
    test "negative static slice start, u64 >= 2^63 slice/gather, and constant strided scalar slice match BinaryBackend" do
      m = Nx.iota({4, 4}, type: :f32)

      assert_all_close(
        Nx.Defn.jit_apply(&neg_static_slice/1, [m], compiler: DarkFlameMaster, device: :cpu),
        Nx.slice(m, [-1, -1], [2, 2])
      )

      v = Nx.iota({6}, type: :f32)
      huge_u64 = Nx.tensor(0xFFFF_FFFF_FFFF_FFFF, type: :u64)

      assert_all_close(
        Nx.Defn.jit_apply(&dyn_u64_slice/2, [v, huge_u64],
          compiler: DarkFlameMaster,
          device: :cpu
        ),
        Nx.tensor([4.0, 5.0], type: :f32)
      )

      huge_idx = Nx.tensor([[0xFFFF_FFFF_FFFF_FFFF]], type: :u64)

      assert_all_close(
        Nx.Defn.jit_apply(&dyn_u64_gather/2, [v, huge_idx],
          compiler: DarkFlameMaster,
          device: :cpu
        ),
        Nx.tensor([5.0], type: :f32)
      )

      # u64 >= 2^63 scatter (indexed_add and indexed_put) safely ignores out-of-bounds updates
      upd = Nx.tensor([99.0], type: :f32)

      assert_all_close(
        Nx.Defn.jit_apply(&dyn_u64_scatter_add/3, [v, huge_idx, upd],
          compiler: DarkFlameMaster,
          device: :cpu
        ),
        v
      )

      assert_all_close(
        Nx.Defn.jit_apply(&dyn_u64_scatter_put/3, [v, huge_idx, upd],
          compiler: DarkFlameMaster,
          device: :cpu
        ),
        v
      )

      # Constant-folded strided scalar slice clamps to dim - len (not dim - ((len-1)*stride+1))
      const_slice_fn = fn _x ->
        Nx.slice(Nx.iota({10}, type: :s32), [9], [1], strides: [2]) |> Nx.reshape({})
      end

      assert Nx.to_number(
               Nx.Defn.jit_apply(const_slice_fn, [Nx.tensor(0)],
                 compiler: DarkFlameMaster,
                 device: :cpu
               )
             ) == 9
    end

    test "dynamic put_slice and grad(slice) solve symbolic starts instead of freezing probe values" do
      compiled_put =
        DarkFlameMaster.compile(
          &put_tail_dyn/2,
          [DarkFlameMaster.dyn({:n}, :f32), Nx.template({1}, :f32)],
          device: :cpu
        )

      x100 = Nx.broadcast(0.0, {100})
      val = Nx.tensor([42.0], type: :f32)
      out = compiled_put.(x100, val)
      assert Nx.to_number(out[99]) == 42.0
      assert Nx.to_number(out[17]) == 0.0

      grad_slice = Nx.Defn.grad(&slice_tail_sum/1)

      compiled_grad =
        DarkFlameMaster.compile(grad_slice, [DarkFlameMaster.dyn({:n}, :f32)], device: :cpu)

      g100 = compiled_grad.(x100)
      assert Nx.to_flat_list(Nx.slice(g100, [96], [4])) == [1.0, 1.0, 1.0, 1.0]
      assert Nx.to_number(g100[17]) == 0.0
    end

    test "dynamic fixed slice starts clamp at runtime via scalar tensor and reject trace-clamped raw integers" do
      # Fixed start > small probes passed as scalar tensor stays runtime-clamped across all sizes
      c100 =
        DarkFlameMaster.compile(&slice_tensor_start_100/1, [DarkFlameMaster.dyn({:n}, :f32)],
          device: :cpu
        )

      assert_all_close(
        c100.(Nx.iota({10}, type: :f32)),
        Nx.tensor([6.0, 7.0, 8.0, 9.0], type: :f32)
      )

      assert_all_close(
        c100.(Nx.iota({200}, type: :f32)),
        Nx.tensor([100.0, 101.0, 102.0, 103.0], type: :f32)
      )

      # Domain guard enforces slice_len <= n
      assert_raise ArgumentError, ~r/exceeds/, fn ->
        c100.(Nx.iota({2}, type: :f32))
      end

      c5000 =
        DarkFlameMaster.compile(&slice_tensor_start_5000/1, [DarkFlameMaster.dyn({:n}, :f32)],
          device: :cpu
        )

      assert_all_close(
        c5000.(Nx.iota({10}, type: :f32)),
        Nx.tensor([6.0, 7.0, 8.0, 9.0], type: :f32)
      )

      assert_all_close(
        c5000.(Nx.iota({6000}, type: :f32)),
        Nx.tensor([5000.0, 5001.0, 5002.0, 5003.0], type: :f32)
      )

      # Raw integer starts > small probes get clamped at trace time by Nx.Shape.slice,
      # so symbolic fitting must reject them rather than falsely fitting `n - len`.
      assert_raise ArgumentError, ~r/dynamic compilation failed/, fn ->
        DarkFlameMaster.compile(&slice_raw_int_start_100/1, [DarkFlameMaster.dyn({:n}, :f32)],
          device: :cpu
        )
      end

      assert_raise ArgumentError, ~r/dynamic compilation failed/, fn ->
        DarkFlameMaster.compile(&slice_raw_int_start_5000/1, [DarkFlameMaster.dyn({:n}, :f32)],
          device: :cpu
        )
      end
    end

    test "exact float remainder and non-finite float-to-int as_type saturation match Nx semantics" do
      # Float remainder (bf16, f32, f64)
      bf_out =
        Nx.Defn.jit_apply(
          &float_rem/2,
          [Nx.tensor([1000.0, -7.5], type: :bf16), Nx.tensor([3.0, 2.0], type: :bf16)],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert_all_close(Nx.as_type(bf_out, :f32), Nx.tensor([1.0, -1.5], type: :f32))

      f32_out =
        Nx.Defn.jit_apply(
          &float_rem/2,
          [Nx.tensor([1.0e8, -1.0e8], type: :f32), Nx.tensor([7.0, 7.0], type: :f32)],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert_all_close(f32_out, Nx.tensor([2.0, -2.0], type: :f32))

      f64_out =
        Nx.Defn.jit_apply(
          &float_rem/2,
          [Nx.tensor([1.0e20, 1.0e8], type: :f64), Nx.tensor([7.0, 7.0], type: :f64)],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert_all_close(f64_out, Nx.tensor([2.0, 2.0], type: :f64))

      # Float-to-int non-finite saturation: +inf -> MAX, -inf -> MIN, NaN -> 0
      nf_signed = Nx.tensor([:infinity, :neg_infinity, :nan, -3.7], type: :f32)
      nf_unsigned = Nx.tensor([:infinity, :neg_infinity, :nan, 3.7], type: :f32)

      assert Nx.to_flat_list(
               Nx.Defn.jit_apply(&cast_to_s8/1, [nf_signed],
                 compiler: DarkFlameMaster,
                 device: :cpu
               )
             ) == [127, -128, 0, -3]

      assert Nx.to_flat_list(
               Nx.Defn.jit_apply(&cast_to_u8/1, [nf_unsigned],
                 compiler: DarkFlameMaster,
                 device: :cpu
               )
             ) == [255, 0, 0, 3]

      assert Nx.to_flat_list(
               Nx.Defn.jit_apply(&cast_to_s64/1, [nf_signed],
                 compiler: DarkFlameMaster,
                 device: :cpu
               )
             ) == [9_223_372_036_854_775_807, -9_223_372_036_854_775_808, 0, -3]

      assert Nx.to_flat_list(
               Nx.Defn.jit_apply(&cast_to_u64/1, [nf_unsigned],
                 compiler: DarkFlameMaster,
                 device: :cpu
               )
             ) == [18_446_744_073_709_551_615, 0, 0, 3]
    end

    test "eager Backend put_slice reuses one kernel across integer starts and works inside defn trace" do
      kv =
        Nx.broadcast(
          Nx.tensor(0.0, type: :f32, backend: {Backend, device: :cpu}),
          {1, 8, 2}
        )

      sl = Nx.tensor([[[5.0, 6.0]]], type: :f32, backend: {Backend, device: :cpu})

      first = Nx.put_slice(kv, [0, 0, 0], sl)
      assert Nx.to_flat_list(Nx.backend_copy(first, Nx.BinaryBackend)[0][0]) == [5.0, 6.0]
      ets_after_first = cache_size()

      for pos <- 1..6 do
        res = Nx.put_slice(kv, [0, pos, 0], sl)
        assert Nx.to_flat_list(Nx.backend_copy(res, Nx.BinaryBackend)[0][pos]) == [5.0, 6.0]
      end

      assert cache_size() == ets_after_first

      # Backend.jit_op inside an active defn trace must not raise on_conflict
      x4 = Nx.tensor([10.0, 20.0, 30.0, 40.0], type: :f32)

      assert_all_close(
        Nx.Defn.jit_apply(&pad_captured_inside_defn/1, [x4],
          compiler: DarkFlameMaster,
          device: :cpu
        ),
        Nx.tensor([10.0, 21.0, 32.0, 40.0], type: :f32)
      )
    end

    test "Nx.Defn rejects vectorized tensors, isolates 0.0/-0.0 keys, handles uncacheable force once, rejects sub-byte run_mojo inputs, and rejects NUL paths" do
      vect = Nx.vectorize(Nx.tensor([[1.0, 2.0], [3.0, 4.0]], type: :f32), :batch)

      assert_raise ArgumentError, ~r/does not support vectorized tensors/, fn ->
        Nx.Defn.jit_apply(&add_one/1, [vect], compiler: DarkFlameMaster, device: :cpu)
      end

      # 0.0 vs -0.0 float static arg must not collide in cache
      x = Nx.tensor([1.0, 2.0], type: :f32)
      j_zero = DarkFlameMaster.jit(&zero_sign_opt/2, device: :cpu)
      assert_all_close(j_zero.(x, sign: 0.0), Nx.tensor([1.0, 2.0], type: :f32))
      assert_all_close(j_zero.(x, sign: -0.0), Nx.tensor([-1.0, -2.0], type: :f32))

      # Uncacheable closure (capturing a ref) with force: true through Nx.Defn must not leak .so files
      ext = Toolchain.shared_lib_ext()
      priv_dir = Toolchain.node_private_cache_dir()
      dir_u = fresh_tmp_dir("dfm_uncacheable_force")
      tag = make_ref()

      uncacheable = fn t ->
        _ = tag
        Nx.add(t, 3.0)
      end

      priv_before =
        Path.wildcard(Path.join([priv_dir, "**", "libdfm_*" <> ext])) |> MapSet.new()

      f_u =
        Nx.Defn.jit(uncacheable,
          compiler: DarkFlameMaster,
          device: :cpu,
          force: true,
          cache_dir: dir_u
        )

      assert_all_close(f_u.(x), Nx.tensor([4.0, 5.0], type: :f32))

      priv_after_1 =
        Path.wildcard(Path.join([priv_dir, "**", "libdfm_*" <> ext])) |> MapSet.new()

      assert MapSet.size(MapSet.difference(priv_after_1, priv_before)) == 1
      assert_all_close(f_u.(x), Nx.tensor([4.0, 5.0], type: :f32))

      priv_after_2 =
        Path.wildcard(Path.join([priv_dir, "**", "libdfm_*" <> ext])) |> MapSet.new()

      assert priv_after_2 == priv_after_1

      # run_mojo rejects sub-byte tensor inputs cleanly with {:error, {:invalid_input, _}}
      src = """
      from std.ffi import c_int

      @export("noop_in_sym")
      def noop_in_sym(inputs: Pointer[UInt64, MutAnyOrigin], outputs: Pointer[UInt64, MutAnyOrigin]) abi("C") -> c_int:
          return 0
      """

      {:ok, k} = DarkFlameMaster.compile_mojo(src, symbol: "noop_in_sym")
      u4_in = Nx.tensor([1, 2, 3], type: :u4)
      assert {:error, {:invalid_input, _}} = DarkFlameMaster.run_mojo(k, [u4_in], [])

      # NIF rejects embedded NUL bytes in path strings
      assert_raise ArgumentError, fn ->
        NIF.mkdir_private(<<"/tmp/dfm_nul", 0, "bad">>)
      end

      # Struct implementing ONLY Nx.LazyContainer (without Nx.Container) must raise clearly
      lazy_only = %LazyOnlyTensor{tensor: x}

      assert_raise ArgumentError, ~r/Nx\.LazyContainer without Nx\.Container/, fn ->
        DarkFlameMaster.compile(&add_one/1, [lazy_only], device: :cpu)
      end

      assert_raise ArgumentError, ~r/Nx\.LazyContainer without Nx\.Container/, fn ->
        DarkFlameMaster.jit_apply(&add_one/1, [lazy_only], device: :cpu)
      end

      c_plain = DarkFlameMaster.compile(&add_one/1, [x], device: :cpu)

      assert_raise ArgumentError, ~r/argument container mismatch/, fn ->
        c_plain.(lazy_only)
      end

      # Range-ABI kernels reject non-parallel Kernel.invoke/4
      assert_raise ArgumentError, ~r/invoke_parallel\/6/, fn ->
        Kernel.invoke(%{k | abi: :range}, [], [])
      end

      # ABI compatibility matching requires exact libc boundary (rejects xgnu prefix)
      refute Toolchain.abi_compatible?("linux-x86_64-xgnu2.35", "linux-x86_64-gnu2.35")
      assert Toolchain.abi_compatible?("linux-x86_64-gnu2.31", "linux-x86_64-gnu2.35")
      refute Toolchain.abi_compatible?("linux-x86_64-gnu2.39", "linux-x86_64-gnu2.35")
    end

    test "AOT --clean and dfm.cache.prune protect user files, validate specs before clean, and reject dangerous paths" do
      # AOT --clean refuses empty output_dir, cwd, bare priv, $HOME, and filesystem root
      assert_raise ArgumentError, ~r/non-empty/, fn ->
        AOT.precompile([], output_dir: "")
      end

      assert_raise ArgumentError, ~r/project directory or ancestor/, fn ->
        AOT.precompile([], output_dir: File.cwd!(), clean: true)
      end

      assert_raise ArgumentError, ~r/bare priv directory/, fn ->
        AOT.precompile([], output_dir: Path.join(File.cwd!(), "priv"), clean: true)
      end

      if home = System.user_home() do
        assert_raise ArgumentError, ~r/user home directory/, fn ->
          AOT.precompile([], output_dir: home, clean: true)
        end
      end

      assert_raise ArgumentError, ~r/filesystem root/, fn ->
        AOT.precompile([], output_dir: "/", clean: true)
      end

      # A lone .tmp directory without manifest.etf or libdfm_* must not qualify for --clean
      lone_tmp_dir = fresh_tmp_dir("dfm_aot_lone_tmp")
      File.mkdir_p!(Path.join(lone_tmp_dir, ".tmp"))
      File.write!(Path.join([lone_tmp_dir, ".tmp", "keep.txt"]), "keep")

      assert_raise ArgumentError, ~r/does not contain manifest\.etf/, fn ->
        AOT.precompile([], output_dir: lone_tmp_dir, clean: true)
      end

      assert File.regular?(Path.join([lone_tmp_dir, ".tmp", "keep.txt"]))

      # Unsupported AOT spec raises BEFORE cleaning existing artifacts
      pre_clean_dir = fresh_tmp_dir("dfm_aot_validate_before_clean")
      existing_lib = Path.join(pre_clean_dir, "libdfm_existing.so")
      File.write!(existing_lib, "existing")

      assert_raise ArgumentError, ~r/unsupported AOT spec/, fn ->
        AOT.precompile([:not_a_valid_spec], output_dir: pre_clean_dir, clean: true)
      end

      assert File.regular?(existing_lib)

      # Tampered manifest.etf containing "..", ".", "", traversal, or user filenames
      # must delete ONLY real DFM artifacts inside output_dir and keep user/parent files intact.
      parent_dir = fresh_tmp_dir("dfm_aot_parent")
      sibling_file = Path.join(parent_dir, "sibling_keep.txt")
      File.write!(sibling_file, "sibling")
      clean_dir = Path.join(parent_dir, "out")
      File.mkdir_p!(clean_dir)
      user_file = Path.join(clean_dir, "keep_user_data.txt")
      dfm_stub = Path.join(clean_dir, "libdfm_old_kernel.so")
      File.write!(user_file, "precious")
      File.write!(dfm_stub, "old")

      File.write!(
        Path.join(clean_dir, "manifest.etf"),
        :erlang.term_to_binary(%{
          version: 2,
          entries: %{
            "dotdot" => "..",
            "dot" => ".",
            "empty" => "",
            "escape" => "../sibling_keep.txt",
            "user" => "keep_user_data.txt",
            "real" => "libdfm_old_kernel.so"
          }
        })
      )

      {:ok, _} = AOT.precompile([], output_dir: clean_dir, clean: true)
      assert File.dir?(parent_dir)
      assert File.regular?(sibling_file)
      assert File.dir?(clean_dir)
      assert File.regular?(user_file)
      refute File.exists?(dfm_stub)

      # mix dfm.cache.prune scopes --tmp-only, --older-than-days, and --all strictly to DFM layout
      prune_dir = fresh_tmp_dir("dfm_prune_layout_isolation")
      unrelated_file = Path.join(prune_dir, "unrelated_user_file.txt")
      unrelated_tmp_file = Path.join([prune_dir, "other_project", ".tmp", "keep.txt"])
      unrelated_lib = Path.join([prune_dir, "other_project", "libdfm_fake.so"])
      root_tmp_entry = Path.join([prune_dir, ".tmp", "stale_stage"])
      v2_tmp_entry = Path.join([prune_dir, "v2", "env1", ".tmp", "stale_build"])
      v2_lib_entry = Path.join([prune_dir, "v2", "env1", "libdfm_old.so"])

      File.write!(unrelated_file, "precious")
      File.mkdir_p!(Path.dirname(unrelated_tmp_file))
      File.write!(unrelated_tmp_file, "keep")
      File.write!(unrelated_lib, "keep")
      File.mkdir_p!(root_tmp_entry)
      File.mkdir_p!(v2_tmp_entry)
      File.write!(v2_lib_entry, "old")

      # --tmp-only deletes only DFM .tmp entries, never other_project/.tmp
      Mix.Tasks.Dfm.Cache.Prune.run(["--cache-dir", prune_dir, "--tmp-only"])
      assert File.regular?(unrelated_tmp_file)
      assert File.regular?(unrelated_lib)
      assert File.regular?(v2_lib_entry)
      refute File.exists?(root_tmp_entry)
      refute File.exists?(v2_tmp_entry)

      # --older-than-days 0 deletes only stale DFM artifacts under v<N>/node_private, never other_project/
      past_time = {{2020, 1, 1}, {0, 0, 0}}
      File.touch!(v2_lib_entry, past_time)
      File.touch!(unrelated_lib, past_time)

      Mix.Tasks.Dfm.Cache.Prune.run(["--cache-dir", prune_dir, "--older-than-days", "0"])
      assert File.regular?(unrelated_lib)
      assert File.regular?(unrelated_tmp_file)
      refute File.exists?(v2_lib_entry)

      # --all removes DFM layout dirs (v2, .tmp) and preserves unrelated user files and directories
      Mix.Tasks.Dfm.Cache.Prune.run(["--cache-dir", prune_dir, "--all"])
      assert File.regular?(unrelated_file)
      assert File.regular?(unrelated_lib)
      assert File.regular?(unrelated_tmp_file)
      refute File.exists?(Path.join(prune_dir, "v2"))

      # Mutually exclusive flags raise Mix.Error
      assert_raise Mix.Error, ~r/mutually exclusive/, fn ->
        Mix.Tasks.Dfm.Cache.Prune.run(["--cache-dir", prune_dir, "--all", "--tmp-only"])
      end

      # Dangerous prune roots raise Mix.Error
      assert_raise Mix.Error, ~r/filesystem root/, fn ->
        Mix.Tasks.Dfm.Cache.Prune.run(["--cache-dir", "/", "--dry-run"])
      end
    end

    test "target_cpu normalization is consistent across Toolchain and AOT including whitespace and casing" do
      assert Toolchain.classify_target_cpu("native") == :native
      assert Toolchain.classify_target_cpu("  Native  ") == :native
      assert Toolchain.classify_target_cpu("   ") == :default
      assert Toolchain.classify_target_cpu(nil) == :default
      assert Toolchain.classify_target_cpu("  cortex-a76  ") == {:explicit, "cortex-a76"}

      assert Toolchain.target_cpu(target_cpu: "native") == nil
      assert Toolchain.target_cpu(target_cpu: "  Native  ") == nil
      assert Toolchain.target_cpu(target_cpu: "   ") == nil

      key_native = Toolchain.compile_opts_key(device: :cpu, target_cpu: "native")
      key_padded = Toolchain.compile_opts_key(device: :cpu, target_cpu: "  Native  ")
      key_blank = Toolchain.compile_opts_key(device: :cpu, target_cpu: "   ")
      assert key_native == key_padded
      assert key_native == key_blank

      if Toolchain.target_cpu([]) == nil do
        assert key_native == Toolchain.compile_opts_key(device: :cpu)
      end

      x = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32)
      expected = Nx.tensor([2.0, 3.0, 4.0, 5.0], type: :f32)

      compiled = DarkFlameMaster.compile(&add_one/1, [x], device: :cpu, target_cpu: "  Native  ")
      assert_all_close(compiled.(x), expected)

      jitted = DarkFlameMaster.jit(&add_one/1, device: :cpu, target_cpu: "native")
      assert_all_close(jitted.(x), expected)

      # Padded/cased native marks native_host_cpu: true in AOT manifest
      aot_native_dir = fresh_tmp_dir("dfm_aot_native_cpu")

      {:ok, _summary} =
        AOT.precompile([{&add_one/1, [Nx.template({4}, :f32)]}],
          output_dir: aot_native_dir,
          device: :cpu,
          target_cpu: "  Native  "
        )

      manifest_native = Toolchain.read_manifest(aot_native_dir)
      assert manifest_native.native_host_cpu == true
      assert [{key_n, filename_n}] = Map.to_list(manifest_native.entries)
      assert manifest_native.target_meta[key_n].native_host_cpu == true

      # Whitespace-only target_cpu resolves to portable baseline (never silently native)
      aot_blank_dir = fresh_tmp_dir("dfm_aot_blank_cpu")

      {:ok, _summary} =
        AOT.precompile([{&add_one/1, [Nx.template({4}, :f32)]}],
          output_dir: aot_blank_dir,
          device: :cpu,
          target_cpu: "   "
        )

      manifest_blank = Toolchain.read_manifest(aot_blank_dir)
      expected_native_blank? = is_nil(Toolchain.default_aot_target_cpu())
      assert manifest_blank.native_host_cpu == expected_native_blank?
      assert [{key_b, _filename_b}] = Map.to_list(manifest_blank.entries)
      assert manifest_blank.target_meta[key_b].native_host_cpu == expected_native_blank?

      # Per-spec target_cpu uses the same normalizer: padded "  Native  " marks native_host_cpu: true,
      # while whitespace-only "   " inherits the top-level portable baseline.
      aot_spec_native_dir = fresh_tmp_dir("dfm_aot_spec_native")

      {:ok, _summary} =
        AOT.precompile(
          [{&add_one/1, [Nx.template({4}, :f32)], device: :cpu, target_cpu: "  Native  "}],
          output_dir: aot_spec_native_dir,
          device: :cpu
        )

      manifest_spec_native = Toolchain.read_manifest(aot_spec_native_dir)
      assert manifest_spec_native.native_host_cpu == true
      assert [{key_sn, _}] = Map.to_list(manifest_spec_native.entries)
      assert manifest_spec_native.target_meta[key_sn].native_host_cpu == true

      aot_spec_blank_dir = fresh_tmp_dir("dfm_aot_spec_blank")

      {:ok, _summary} =
        AOT.precompile(
          [{&add_one/1, [Nx.template({4}, :f32)], device: :cpu, target_cpu: "   "}],
          output_dir: aot_spec_blank_dir,
          device: :cpu
        )

      manifest_spec_blank = Toolchain.read_manifest(aot_spec_blank_dir)
      assert manifest_spec_blank.native_host_cpu == expected_native_blank?
      assert [{key_sb, _}] = Map.to_list(manifest_spec_blank.entries)
      assert manifest_spec_blank.target_meta[key_sb].native_host_cpu == expected_native_blank?

      # On Linux aarch64, verify 64 KiB ELF PT_LOAD alignment on both dfm_nif.so and Mojo AOT .so
      sys_arch = :erlang.system_info(:system_architecture) |> List.to_string()

      if :os.type() == {:unix, :linux} and
           (String.contains?(sys_arch, "aarch64") or String.contains?(sys_arch, "arm64")) and
           System.find_executable("readelf") != nil do
        nif_so = Path.join(:code.priv_dir(:dark_flame_master), "dfm_nif.so")
        aot_so = Path.join(aot_native_dir, filename_n)

        for path <- [nif_so, aot_so] do
          {out, 0} = System.cmd("readelf", ["-lW", path])

          load_aligns =
            out
            |> String.split("\n")
            |> Enum.filter(&String.contains?(&1, "LOAD"))
            |> Enum.map(fn line -> line |> String.split() |> List.last() end)

          assert load_aligns != []
          assert Enum.all?(load_aligns, &(&1 == "0x10000"))
        end
      end
    end

    test "concurrent CPU range-ABI invocations and worker error propagation behave cleanly" do
      n = 65_536
      x = Nx.linspace(-2.0, 2.0, n: n, type: :f32)
      expected = Nx.Defn.jit_apply(&fused_affine_tanh/1, [x], compiler: Nx.Defn.Evaluator)
      compiled = DarkFlameMaster.compile(&fused_affine_tanh/1, [x], device: :cpu)

      # Single-caller warm call exercises the persistent CPU worker pool
      assert_all_close(compiled.(x), expected, atol: 1.0e-5, rtol: 1.0e-5)

      # 12 concurrent callers exercise multi-process CPU range-ABI dispatch under contention
      results =
        1..12
        |> Enum.map(fn i ->
          scale = 0.5 + i * 0.05
          xi = Nx.multiply(x, scale)
          {xi, Task.async(fn -> compiled.(xi) end)}
        end)
        |> Enum.map(fn {xi, task} -> {xi, Task.await(task, 30_000)} end)

      for {xi, out} <- results do
        ref = Nx.Defn.jit_apply(&fused_affine_tanh/1, [xi], compiler: Nx.Defn.Evaluator)
        assert_all_close(out, ref, atol: 1.0e-5, rtol: 1.0e-5)
      end

      # Range-ABI worker returning non-zero rc propagates {:kernel_error, rc} and leaves pool healthy
      err_src = """
      from std.ffi import c_int

      @export("dfm_range_err_test")
      def dfm_range_err_test(
          inputs: Pointer[UInt64, MutAnyOrigin],
          outputs: Pointer[UInt64, MutAnyOrigin],
          start: Int64,
          stop: Int64,
          cpu_ctx_addr: UInt64,
          dims_ptr: Pointer[Int64, MutAnyOrigin],
          num_dims: Int64,
      ) abi("C") -> c_int:
          _ = inputs
          _ = outputs
          _ = cpu_ctx_addr
          _ = dims_ptr
          _ = num_dims
          if start <= 4096 and stop > 4096:
              return 7
          return 0
      """

      {:ok, err_k} = DarkFlameMaster.compile_mojo(err_src, symbol: "dfm_range_err_test")
      {:ok, range_ref} = NIF.load_kernel(err_k.path, "dfm_range_err_test", :range)
      err_range_k = %{err_k | ref: range_ref, abi: :range}

      assert {:error, {:kernel_error, 7}} =
               Kernel.invoke_parallel(err_range_k, [], [4], 65_536, 4, {})

      # Subsequent healthy pool call must still succeed with exact results
      assert_all_close(compiled.(x), expected, atol: 1.0e-5, rtol: 1.0e-5)
    end

    test "CPU quantized matmul matches dequantized reference across group sizes, tails, and M > 256" do
      key = Nx.Random.key(7331)

      for {bits, group_size, mode, dtype, {m, n, k}, tol} <- [
            # Decode (M=1, N=19 non-multiple-of-4 tail) across group sizes 32, 64, 128
            {4, 32, :affine, :f32, {1, 19, 128}, 1.0e-3},
            {4, 64, :symmetric, :bf16, {1, 19, 128}, 5.0e-2},
            {8, 128, :affine, :f32, {1, 19, 128}, 1.0e-3},
            {8, 64, :symmetric, :bf16, {1, 19, 128}, 5.0e-2},
            # Unaligned batched prefill (M=11 non-multiple-of-4, N=19 non-multiple-of-4)
            {4, 32, :affine, :f32, {11, 19, 128}, 2.0e-3},
            {8, 128, :symmetric, :bf16, {11, 19, 128}, 5.0e-2},
            # Multi-panel prefill (M=12 >= 4, N=300)
            {4, 64, :affine, :f32, {12, 300, 128}, 2.0e-3},
            {8, 64, :symmetric, :bf16, {12, 300, 128}, 5.0e-2},
            # Multi-M-block prefill (M=260 > 256 block boundary) for both f32 and bf16
            {4, 64, :affine, :f32, {260, 20, 64}, 2.0e-3},
            {8, 64, :symmetric, :bf16, {260, 20, 64}, 5.0e-2}
          ] do
        {x_f32, key} = Nx.Random.normal(key, 0.0, 0.25, shape: {m, k}, type: :f32)
        {w_f32, _key} = Nx.Random.normal(key, 0.0, 0.25, shape: {n, k}, type: :f32)
        x = Nx.as_type(x_f32, dtype)
        w = Nx.as_type(w_f32, dtype)
        qw = Quantization.quantize(w, bits: bits, group_size: group_size, mode: mode)

        w_deq = Quantization.dequantize(qw)
        ref = Nx.dot(Nx.as_type(x, :f32), [1], Nx.as_type(w_deq, :f32), [1]) |> Nx.as_type(dtype)

        out =
          Nx.Defn.jit_apply(&quant_mm_eval/2, [x, qw],
            compiler: DarkFlameMaster,
            device: :cpu
          )

        assert Nx.type(out) == Nx.type(ref)
        assert Nx.shape(out) == {m, n}
        assert_all_close(out, ref, atol: tol, rtol: tol)
      end
    end
  end
end
