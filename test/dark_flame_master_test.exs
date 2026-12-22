defmodule DarkFlameMasterTest do
  use ExUnit.Case

  import Nx.Defn

  defmodule MathKernels do
    import Nx.Defn
    import DarkFlameMaster, only: [mojo_kernel: 2]

    defn silu(x) do
      x * Nx.sigmoid(x)
    end

    defn gelu_tanh(x) do
      c = 0.7978845608028654
      0.5 * x * (1.0 + Nx.tanh(c * (x + 0.044715 * Nx.pow(x, 3.0))))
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

    defn mlp_forward(x, w1, b1, w2, b2) do
      h = Nx.dot(x, w1) + b1
      h = h * Nx.sigmoid(h)
      logits = Nx.dot(h, w2) + b2
      softmax_last(logits)
    end

    defn relu_select(x) do
      Nx.select(Nx.greater(x, 0.0), x, 0.0)
    end

    defn multi_output(x, y) do
      %{sum: x + y, diff: x - y, dot: Nx.dot(x, y)}
    end

    defn custom_affine_chain(x, bias) do
      y = x * 2.0
      n = Nx.size(y)
      cols = Nx.axis_size(y, -1)

      z =
        mojo_kernel([y, bias],
          name: "affine_relu",
          output: Nx.template(Nx.shape(y), :f32),
          grid_dim: div(n + 255, 256),
          block_dim: 256,
          gpu: """
          def affine_relu(
              inp: Pointer[Float32, MutAnyOrigin],
              b: Pointer[Float32, MutAnyOrigin],
              dst: Pointer[Float32, MutAnyOrigin],
          ):
              var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
              if idx < #{n}:
                  var v = inp[unsafe_offset=idx] + b[unsafe_offset=idx % #{cols}]
                  dst[unsafe_offset=idx] = max(v, Float32(0.0))
          """,
          cpu: """
          def affine_relu(
              inp: Pointer[Float32, MutAnyOrigin],
              b: Pointer[Float32, MutAnyOrigin],
              dst: Pointer[Float32, MutAnyOrigin],
          ):
              for idx in range(#{n}):
                  var v = inp[unsafe_offset=idx] + b[unsafe_offset=idx % #{cols}]
                  dst[unsafe_offset=idx] = max(v, Float32(0.0))
          """,
          fallback: fn a, b_in -> Nx.max(Nx.add(a, b_in), 0.0) end
        )

      z + 1.0
    end

    defn fused_rope_qk(q, k, cos_t, sin_t) do
      {seq, heads, hd} = Nx.shape(q)
      half = div(hd, 2)
      total_pairs = seq * heads * half

      mojo_kernel([q, k, cos_t, sin_t],
        name: "joint_rope_qk",
        output: {Nx.template({seq, heads, hd}, :f32), Nx.template({seq, heads, hd}, :f32)},
        grid_dim: div(total_pairs + 255, 256),
        block_dim: 256,
        gpu: """
        def rope_qk_gpu(
            q_in: Pointer[Float32, MutAnyOrigin],
            k_in: Pointer[Float32, MutAnyOrigin],
            c_in: Pointer[Float32, MutAnyOrigin],
            s_in: Pointer[Float32, MutAnyOrigin],
            q_out: Pointer[Float32, MutAnyOrigin],
            k_out: Pointer[Float32, MutAnyOrigin],
        ):
            var p = Int(block_idx.x * block_dim.x + thread_idx.x)
            if p < #{total_pairs}:
                var j = p % #{half}
                var row = p // #{half}
                var s = row // #{heads}
                var off = row * #{hd} + j
                var c = c_in[unsafe_offset=s * #{half} + j]
                var sn = s_in[unsafe_offset=s * #{half} + j]
                var q0 = q_in[unsafe_offset=off]
                var q1 = q_in[unsafe_offset=off + #{half}]
                q_out[unsafe_offset=off] = q0 * c - q1 * sn
                q_out[unsafe_offset=off + #{half}] = q0 * sn + q1 * c
                var k0 = k_in[unsafe_offset=off]
                var k1 = k_in[unsafe_offset=off + #{half}]
                k_out[unsafe_offset=off] = k0 * c - k1 * sn
                k_out[unsafe_offset=off + #{half}] = k0 * sn + k1 * c
        """,
        fallback: fn q_in, k_in, c_in, s_in ->
          c = Nx.reshape(c_in, {seq, 1, half})
          sn = Nx.reshape(s_in, {seq, 1, half})
          q0 = Nx.slice(q_in, [0, 0, 0], [seq, heads, half])
          q1 = Nx.slice(q_in, [0, 0, half], [seq, heads, half])
          k0 = Nx.slice(k_in, [0, 0, 0], [seq, heads, half])
          k1 = Nx.slice(k_in, [0, 0, half], [seq, heads, half])

          qr =
            Nx.concatenate(
              [
                Nx.subtract(Nx.multiply(q0, c), Nx.multiply(q1, sn)),
                Nx.add(Nx.multiply(q0, sn), Nx.multiply(q1, c))
              ],
              axis: 2
            )

          kr =
            Nx.concatenate(
              [
                Nx.subtract(Nx.multiply(k0, c), Nx.multiply(k1, sn)),
                Nx.add(Nx.multiply(k0, sn), Nx.multiply(k1, c))
              ],
              axis: 2
            )

          {qr, kr}
        end
      )
    end

    defn repeated_and_launch_custom(x) do
      n = Nx.size(x)

      a =
        DarkFlameMaster.mojo_kernel([x],
          output: Nx.template(Nx.shape(x), :f32),
          grid_dim: div(n + 255, 256),
          block_dim: 256,
          gpu: """
          def my_op(inp: Pointer[Float32, MutAnyOrigin], dst: Pointer[Float32, MutAnyOrigin]):
              var i = Int(block_idx.x * block_dim.x + thread_idx.x)
              if i < #{n}:
                  dst[unsafe_offset=i] = inp[unsafe_offset=i] + Float32(3.0)
          """,
          fallback: fn t -> Nx.add(t, 3.0) end
        )

      # Same Mojo symbol name `my_op` + explicit raw `gpu_launch` snippet!
      DarkFlameMaster.mojo_kernel([a],
        output: Nx.template(Nx.shape(x), :f32),
        gpu: """
        def my_op(inp: Pointer[Float32, MutAnyOrigin], dst: Pointer[Float32, MutAnyOrigin]):
            var i = Int(block_idx.x * block_dim.x + thread_idx.x)
            if i < #{n}:
                dst[unsafe_offset=i] = inp[unsafe_offset=i] * Float32(2.0)
        """,
        gpu_launch: """
        ctx[].enqueue_function[my_op](in_0, out_0, grid_dim=#{div(n + 255, 256)}, block_dim=256)
        """,
        fallback: fn t -> Nx.multiply(t, 2.0) end
      )
    end

    defn gpu_only_no_fallback(x) do
      n = Nx.size(x)

      mojo_kernel([x],
        name: "neg_only",
        output: Nx.template(Nx.shape(x), :f32),
        grid_dim: div(n + 255, 256),
        block_dim: 256,
        gpu: """
        def neg_only(inp: Pointer[Float32, MutAnyOrigin], dst: Pointer[Float32, MutAnyOrigin]):
            var i = Int(block_idx.x * block_dim.x + thread_idx.x)
            if i < #{n}:
                dst[unsafe_offset=i] = -inp[unsafe_offset=i]
        """
      )
    end
  end

  defp assert_all_close(actual, expected, opts \\ []) do
    atol = Keyword.get(opts, :atol, 1.0e-4)
    rtol = Keyword.get(opts, :rtol, 1.0e-4)

    assert Nx.shape(actual) == Nx.shape(expected)
    assert Nx.type(actual) == Nx.type(expected)

    a_list = Nx.to_flat_list(actual)
    e_list = Nx.to_flat_list(expected)

    Enum.zip(a_list, e_list)
    |> Enum.with_index()
    |> Enum.each(fn {{a, e}, idx} ->
      diff = abs(a - e)
      tol = atol + rtol * abs(e)

      assert diff <= tol,
             "mismatch at index #{idx}: actual=#{inspect(a)} expected=#{inspect(e)} diff=#{diff} tol=#{tol}"
    end)
  end

  defp eval_ref(fun, args) do
    Nx.Defn.jit_apply(fun, args, compiler: Nx.Defn.Evaluator)
  end

  defp eval_dfm(fun, args, opts \\ []) do
    Nx.Defn.jit_apply(fun, args, Keyword.merge([compiler: DarkFlameMaster], opts))
  end

  describe "direct Mojo AOT kernel compilation and zero-copy execution" do
    test "compiles and invokes a custom Mojo shared-lib kernel on Nx tensors" do
      source = """
      from std.ffi import c_int

      @export("scale_add")
      def scale_add(
          inputs: Pointer[UInt64, MutAnyOrigin],
          outputs: Pointer[UInt64, MutAnyOrigin],
      ) abi("C") -> c_int:
          var x = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(inputs[unsafe_offset=0]))
          var dst = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(outputs[unsafe_offset=0]))
          for i in range(8):
              dst[unsafe_offset=i] = x[unsafe_offset=i] * Float32(3.0) + Float32(1.5)
          return 0
      """

      {:ok, kernel} = DarkFlameMaster.compile_mojo(source, symbol: "scale_add")
      x = Nx.tensor([0.0, 1.0, 2.0, 3.0, -1.0, 4.0, 0.5, -2.5], type: :f32)
      {:ok, [out]} = DarkFlameMaster.run_mojo(kernel, [x], [{{8}, :f32}])

      expected = Nx.add(Nx.multiply(x, 3.0), 1.5)
      assert_all_close(out, expected)

      # Second compile with identical source hits cache
      {:ok, cached_kernel} = DarkFlameMaster.compile_mojo(source, symbol: "scale_add")
      assert cached_kernel.cached == true
      assert cached_kernel.hash == kernel.hash
    end
  end

  describe "graph fusion and Mojo code inspection" do
    test "fuses SiLU and GELU chains into a single SIMD parallel-range stage" do
      x_tmpl = Nx.template({4096}, :f32)

      silu_graph = DarkFlameMaster.to_graph(&MathKernels.silu/1, [x_tmpl], device: :cpu)
      assert length(silu_graph.stages) == 1
      assert silu_graph.temp_buffers == []
      assert silu_graph.parallel_range_eligible? == true
      [{:fused_elem, st}] = silu_graph.stages
      assert st.simd? == true

      mojo_code = DarkFlameMaster.to_mojo(&MathKernels.silu/1, [x_tmpl], device: :cpu)
      assert mojo_code =~ "dfm_entry_range"
      assert mojo_code =~ "vectorize["
      assert mojo_code =~ "simd_width_of[DType.float32]()"

      gelu_graph = DarkFlameMaster.to_graph(&MathKernels.gelu_tanh/1, [x_tmpl], device: :cpu)
      assert length(gelu_graph.stages) == 1
      assert gelu_graph.temp_buffers == []
      assert gelu_graph.parallel_range_eligible? == true
    end

    test "fuses post-matmul bias and activation chains into linalg.matmul epilogues" do
      x_t = Nx.template({32, 64}, :f32)
      w1_t = Nx.template({64, 128}, :f32)
      b1_t = Nx.template({128}, :f32)
      w2_t = Nx.template({128, 16}, :f32)
      b2_t = Nx.template({16}, :f32)

      mlp_graph =
        DarkFlameMaster.to_graph(&MathKernels.mlp_forward/5, [x_t, w1_t, b1_t, w2_t, b2_t],
          device: :gpu
        )

      fused_count = Enum.count(mlp_graph.stages, &match?({:dot_fused, _}, &1))
      plain_dot_count = Enum.count(mlp_graph.stages, &match?({:dot, _}, &1))
      softmax_count = Enum.count(mlp_graph.stages, &match?({:softmax, _}, &1))
      assert fused_count == 2
      assert plain_dot_count == 0
      assert softmax_count == 1
      assert length(mlp_graph.stages) == 3
      assert length(mlp_graph.temp_buffers) == 2

      gpu_mojo =
        DarkFlameMaster.to_mojo(&MathKernels.mlp_forward/5, [x_t, w1_t, b1_t, w2_t, b2_t],
          device: :gpu
        )

      cond do
        DarkFlameMaster.Toolchain.apple_fallback_gpu?() ->
          assert gpu_mojo =~ "enqueue_apple_matmul_8x8["
          assert gpu_mojo =~ "def _gpu_stage_0_ep("

        :os.type() == {:unix, :darwin} ->
          assert gpu_mojo =~ "def _gpu_stage_0_ep("

        true ->
          assert gpu_mojo =~ "_ep_0, ctx[]"
      end

      # Default CPU target keeps matmul unfused so MAX hits vendor BLAS/AMX, while explicit opt-in fuses.
      cpu_default_graph =
        DarkFlameMaster.to_graph(&MathKernels.mlp_forward/5, [x_t, w1_t, b1_t, w2_t, b2_t],
          device: :cpu
        )

      assert Enum.count(cpu_default_graph.stages, &match?({:dot, _}, &1)) == 2
      assert Enum.count(cpu_default_graph.stages, &match?({:dot_fused, _}, &1)) == 0

      cpu_fused_mojo =
        DarkFlameMaster.to_mojo(&MathKernels.mlp_forward/5, [x_t, w1_t, b1_t, w2_t, b2_t],
          device: :cpu,
          fuse_matmul_epilogue: true
        )

      assert cpu_fused_mojo =~ "_ep_0, _cpu_ctx[]"
      assert cpu_fused_mojo =~ ") {var "
      assert cpu_fused_mojo =~ "} -> SIMD[_dtype, width]:"
    end

    test "resolves fallback Apple Silicon accelerator target when host exceeds Mojo table" do
      supported = """
      Apple Silicon GPU:
        apple-m1         - Apple M1
        apple-m1-metal4  - Apple M1 (Metal 4.0 / macOS 26+)
        apple-m4         - Apple M4
        apple-m4-metal4  - Apple M4 (Metal 4.0 / macOS 26+)
        apple-m5         - Apple M5
        apple-m5-metal4  - Apple M5 (Metal 4.0 / macOS 26+)
      """

      assert DarkFlameMaster.Toolchain.resolve_apple_silicon_fallback(
               "Apple M5",
               supported,
               26
             ) == nil

      assert DarkFlameMaster.Toolchain.resolve_apple_silicon_fallback(
               "Apple M9",
               supported,
               27
             ) == "apple-m5-metal4"

      assert DarkFlameMaster.Toolchain.resolve_apple_silicon_fallback(
               "Apple M9",
               supported,
               25
             ) == "apple-m5"

      assert DarkFlameMaster.Toolchain.resolve_apple_silicon_fallback(
               "Apple A18 Pro",
               supported,
               26
             ) == "apple-m4-metal4"

      assert DarkFlameMaster.Toolchain.resolve_apple_silicon_fallback(
               "Apple A18 Pro",
               supported,
               25
             ) == "apple-m4"

      assert DarkFlameMaster.Toolchain.resolve_apple_silicon_fallback(
               "Apple A18 Pro",
               supported <> "  apple-a18-metal4 - Apple A18\n",
               26
             ) == nil
    end

    test "validate_mojo_version accepts SemVer >= 1.3 and rejects legacy CalVer 25.x and pre-1.3" do
      assert :ok == DarkFlameMaster.Toolchain.validate_mojo_version("Mojo 1.3.0 (421b1046)")
      assert :ok == DarkFlameMaster.Toolchain.validate_mojo_version("Mojo 1.4.0.dev2026121305")
      assert :ok == DarkFlameMaster.Toolchain.validate_mojo_version("Mojo 2.0.0")

      assert {:error, msg_calver} =
               DarkFlameMaster.Toolchain.validate_mojo_version("Mojo 25.4.0 (fbeca2fa)")

      assert msg_calver =~ "unsupported Mojo version"
      assert msg_calver =~ "Python 3.10-3.14"

      assert {:error, _} = DarkFlameMaster.Toolchain.validate_mojo_version("Mojo 0.26.2.0")
      assert {:error, _} = DarkFlameMaster.Toolchain.validate_mojo_version("Mojo 1.1.0")

      assert {:error, _} =
               DarkFlameMaster.Toolchain.validate_mojo_version("Mojo 1.2.0 (2016d0cd)")

      assert {:error, _} = DarkFlameMaster.Toolchain.validate_mojo_version("garbage")
    end

    test "Coordinator.clear_cache_tag clears only tagged entries while DarkFlameMaster.clear_cache clears all cached entries" do
      cpu_key = {:loaded_kernel, "/tmp/test_cpu_kernel", "sym", :raw}
      jit_key = {:dfm_jit, :test_sentinel_fn, {}, {}}
      :ok = DarkFlameMaster.Coordinator.cache_put(cpu_key, :cpu_entry)
      :ok = DarkFlameMaster.Coordinator.cache_put(jit_key, :jit_entry)

      :ok = DarkFlameMaster.Coordinator.clear_cache_tag(:loaded_kernel)
      assert :miss == DarkFlameMaster.Coordinator.cache_get(cpu_key)
      assert {:ok, :jit_entry} == DarkFlameMaster.Coordinator.cache_get(jit_key)

      :ok = DarkFlameMaster.clear_cache()
      assert :miss == DarkFlameMaster.Coordinator.cache_get(jit_key)
    end

    test "GPU.isolated links its worker to the caller and propagates exceptions cleanly" do
      assert_raise RuntimeError, "isolated boom", fn ->
        DarkFlameMaster.GPU.isolated(fn -> raise "isolated boom" end)
      end

      parent = self()

      caller =
        spawn(fn ->
          DarkFlameMaster.GPU.isolated(fn ->
            send(parent, {:worker_pid, self()})

            receive do
              :never -> :ok
            end
          end)
        end)

      assert_receive {:worker_pid, worker_pid}, 2_000
      mon = Process.monitor(worker_pid)
      Process.exit(caller, :kill)
      assert_receive {:DOWN, ^mon, :process, ^worker_pid, :killed}, 2_000
    end
  end

  describe "Nx.Defn CPU SIMD backend" do
    test "fused elementwise activations match Nx.BinaryBackend" do
      x = Nx.linspace(-3.0, 3.0, n: 20_000, type: :f32)

      assert_all_close(eval_dfm(&MathKernels.silu/1, [x]), eval_ref(&MathKernels.silu/1, [x]))

      assert_all_close(
        eval_dfm(&MathKernels.gelu_tanh/1, [x]),
        eval_ref(&MathKernels.gelu_tanh/1, [x]),
        atol: 1.0e-4
      )

      assert_all_close(
        eval_dfm(&MathKernels.relu_select/1, [x]),
        eval_ref(&MathKernels.relu_select/1, [x])
      )
    end

    test "supports f64, integer arithmetic, comparisons, clip, and as_type" do
      fun = fn a, b ->
        c = Nx.clip(Nx.add(a, Nx.multiply(b, 2)), -5, 10)
        mask = Nx.greater_equal(c, 0)
        Nx.select(mask, Nx.as_type(c, :f64), Nx.as_type(Nx.negate(c), :f64))
      end

      a = Nx.tensor([-10, -2, 0, 3, 7, 12], type: :s32)
      b = Nx.tensor([1, -3, 2, 1, 2, -1], type: :s32)

      assert_all_close(eval_dfm(fun, [a, b]), eval_ref(fun, [a, b]))
    end

    test "supports Softmax and RMSNorm with axis reductions and broadcasting" do
      key = Nx.Random.key(42)
      {x, _key} = Nx.Random.normal(key, shape: {16, 64}, type: :f32)
      gamma = Nx.linspace(0.5, 1.5, n: 64, type: :f32)

      assert_all_close(
        eval_dfm(&MathKernels.softmax_last/1, [x]),
        eval_ref(&MathKernels.softmax_last/1, [x]),
        atol: 1.0e-5
      )

      assert_all_close(
        eval_dfm(&MathKernels.rms_norm/2, [x, gamma]),
        eval_ref(&MathKernels.rms_norm/2, [x, gamma]),
        atol: 1.0e-4
      )
    end

    test "supports 2D matmul, batched matmul, and general dot contractions" do
      key = Nx.Random.key(7)
      {a, key} = Nx.Random.normal(key, shape: {13, 19}, type: :f32)
      {b, key} = Nx.Random.normal(key, shape: {19, 23}, type: :f32)

      assert_all_close(eval_dfm(&Nx.dot/2, [a, b]), eval_ref(&Nx.dot/2, [a, b]), atol: 1.0e-3)

      {ba, key} = Nx.Random.normal(key, shape: {4, 8, 12}, type: :f32)
      {bb, _key} = Nx.Random.normal(key, shape: {4, 12, 10}, type: :f32)
      bmm = fn x, y -> Nx.dot(x, [2], [0], y, [1], [0]) end

      assert_all_close(eval_dfm(bmm, [ba, bb]), eval_ref(bmm, [ba, bb]), atol: 1.0e-3)

      v1 = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32)
      v2 = Nx.tensor([5.0, 6.0, 7.0, 8.0], type: :f32)
      assert_all_close(eval_dfm(&Nx.dot/2, [v1, v2]), eval_ref(&Nx.dot/2, [v1, v2]))

      # f64 CPU 2D matmul (uses SIMD GEMM fallback cleanly without AsyncRT crash)
      a64 = Nx.as_type(a, :f64)
      b64 = Nx.as_type(b, :f64)

      assert_all_close(eval_dfm(&Nx.dot/2, [a64, b64]), eval_ref(&Nx.dot/2, [a64, b64]),
        atol: 1.0e-6
      )
    end

    test "supports transpose, reshape, slice, concatenate, iota, and eye" do
      fun = fn x ->
        t = Nx.transpose(x, axes: [1, 0])
        s1 = Nx.slice(t, [0, 0], [3, 2], strides: [1, 2])
        s2 = Nx.slice(t, [0, 1], [3, 2], strides: [1, 2])
        cat = Nx.concatenate([s1, s2], axis: 1)
        Nx.add(cat, Nx.iota({3, 2}, axis: 1, type: :f32))
      end

      x = Nx.iota({4, 3}, type: :f32)
      assert_all_close(eval_dfm(fun, [x]), eval_ref(fun, [x]))

      eye_fn = fn x -> Nx.add(x, Nx.eye({4, 4}, type: :f32)) end
      m = Nx.broadcast(2.0, {4, 4}) |> Nx.as_type(:f32)
      assert_all_close(eval_dfm(eye_fn, [m]), eval_ref(eye_fn, [m]))
    end

    test "supports full 2-layer MLP forward pass and multi-output containers" do
      key = Nx.Random.key(123)
      {x, key} = Nx.Random.normal(key, shape: {8, 16}, type: :f32)
      {w1, key} = Nx.Random.normal(key, 0.0, 0.2, shape: {16, 32}, type: :f32)
      {b1, key} = Nx.Random.normal(key, 0.0, 0.1, shape: {32}, type: :f32)
      {w2, key} = Nx.Random.normal(key, 0.0, 0.2, shape: {32, 10}, type: :f32)
      {b2, _key} = Nx.Random.normal(key, 0.0, 0.1, shape: {10}, type: :f32)

      actual = eval_dfm(&MathKernels.mlp_forward/5, [x, w1, b1, w2, b2])
      expected = eval_ref(&MathKernels.mlp_forward/5, [x, w1, b1, w2, b2])
      assert_all_close(actual, expected, atol: 1.0e-4)

      # Embedded closure tensor weights
      closure_mlp = fn inp -> MathKernels.mlp_forward(inp, w1, b1, w2, b2) end
      assert_all_close(eval_dfm(closure_mlp, [x]), expected, atol: 1.0e-4)

      # Multi-output container (map)
      u = Nx.tensor([1.0, 2.0, 3.0], type: :f32)
      v = Nx.tensor([4.0, 5.0, 6.0], type: :f32)
      res = eval_dfm(&MathKernels.multi_output/2, [u, v])
      ref = eval_ref(&MathKernels.multi_output/2, [u, v])
      assert_all_close(res.sum, ref.sum)
      assert_all_close(res.diff, ref.diff)
      assert_all_close(res.dot, ref.dot)
    end

    test "executes fused matmul epilogues with bias, residual, row scale, and multi-consumer fallback on CPU" do
      key = Nx.Random.key(314)
      {a, key} = Nx.Random.normal(key, 0.0, 0.25, shape: {13, 19}, type: :f32)
      {b, key} = Nx.Random.normal(key, 0.0, 0.25, shape: {19, 17}, type: :f32)
      {bias, key} = Nx.Random.normal(key, 0.0, 0.1, shape: {17}, type: :f32)
      {row_scale, key} = Nx.Random.normal(key, 1.0, 0.2, shape: {13, 1}, type: :f32)
      {residual, _key} = Nx.Random.normal(key, 0.0, 0.1, shape: {13, 17}, type: :f32)

      fused_fn = fn x, w, bv, rs, res ->
        y =
          Nx.dot(x, w)
          |> Nx.add(bv)
          |> Nx.multiply(rs)
          |> Nx.add(res)

        MathKernels.gelu_tanh(y)
      end

      assert_all_close(
        eval_dfm(fused_fn, [a, b, bias, row_scale, residual],
          device: :cpu,
          fuse_matmul_epilogue: true
        ),
        eval_ref(fused_fn, [a, b, bias, row_scale, residual]),
        atol: 1.0e-3
      )

      # No-capture epilogue
      nocap_fn = fn x, w -> Nx.tanh(Nx.multiply(Nx.dot(x, w), 0.5)) end

      assert_all_close(
        eval_dfm(nocap_fn, [a, b], device: :cpu, fuse_matmul_epilogue: true),
        eval_ref(nocap_fn, [a, b]),
        atol: 1.0e-4
      )

      # Multi-consumer dot must NOT fuse/eliminate raw dot output
      shared_fn = fn x, w, bv ->
        raw = Nx.dot(x, w)
        %{raw: raw, shifted: Nx.add(raw, bv)}
      end

      shared_graph =
        DarkFlameMaster.to_graph(
          shared_fn,
          [Nx.template({13, 19}, :f32), Nx.template({19, 17}, :f32), Nx.template({17}, :f32)],
          device: :gpu
        )

      assert Enum.any?(shared_graph.stages, &match?({:dot, _}, &1))
      refute Enum.any?(shared_graph.stages, &match?({:dot_fused, _}, &1))

      actual_shared = eval_dfm(shared_fn, [a, b, bias], device: :cpu)
      expected_shared = eval_ref(shared_fn, [a, b, bias])
      assert_all_close(actual_shared.raw, expected_shared.raw, atol: 1.0e-3)
      assert_all_close(actual_shared.shifted, expected_shared.shifted, atol: 1.0e-3)
    end
  end

  describe "Nx.Defn GPU backend (Apple Silicon Metal / CUDA / ROCm)" do
    @describetag :gpu
    test "executes fused SiLU, GELU, Softmax, and RMSNorm on GPU" do
      key = Nx.Random.key(99)
      {x, _key} = Nx.Random.normal(key, shape: {32, 128}, type: :f32)
      gamma = Nx.linspace(0.5, 1.5, n: 128, type: :f32)

      assert_all_close(
        eval_dfm(&MathKernels.silu/1, [x], device: :gpu),
        eval_ref(&MathKernels.silu/1, [x]),
        atol: 1.0e-4
      )

      assert_all_close(
        eval_dfm(&MathKernels.gelu_tanh/1, [x], device: :gpu),
        eval_ref(&MathKernels.gelu_tanh/1, [x]),
        atol: 1.0e-4
      )

      assert_all_close(
        eval_dfm(&MathKernels.softmax_last/1, [x], device: :gpu),
        eval_ref(&MathKernels.softmax_last/1, [x]),
        atol: 1.0e-4
      )

      assert_all_close(
        eval_dfm(&MathKernels.rms_norm/2, [x, gamma], device: :gpu),
        eval_ref(&MathKernels.rms_norm/2, [x, gamma]),
        atol: 1.0e-4
      )
    end

    test "executes 2D GEMM, batched GEMM, and full 2-layer MLP end-to-end on GPU" do
      key = Nx.Random.key(2026)
      {x, key} = Nx.Random.normal(key, shape: {32, 64}, type: :f32)
      {w1, key} = Nx.Random.normal(key, 0.0, 0.2, shape: {64, 128}, type: :f32)
      {b1, key} = Nx.Random.normal(key, 0.0, 0.1, shape: {128}, type: :f32)
      {w2, key} = Nx.Random.normal(key, 0.0, 0.2, shape: {128, 16}, type: :f32)
      {b2, key} = Nx.Random.normal(key, 0.0, 0.1, shape: {16}, type: :f32)

      actual = eval_dfm(&MathKernels.mlp_forward/5, [x, w1, b1, w2, b2], device: :gpu)
      expected = eval_ref(&MathKernels.mlp_forward/5, [x, w1, b1, w2, b2])
      assert_all_close(actual, expected, atol: 1.0e-3)

      {ba, key} = Nx.Random.normal(key, shape: {4, 16, 24}, type: :f32)
      {bb, _key} = Nx.Random.normal(key, shape: {4, 24, 20}, type: :f32)
      bmm = fn a, b -> Nx.dot(a, [2], [0], b, [1], [0]) end

      assert_all_close(
        eval_dfm(bmm, [ba, bb], device: :gpu),
        eval_ref(bmm, [ba, bb]),
        atol: 1.0e-3
      )
    end

    test "executes transpose, slice, and concatenate on GPU" do
      fun = fn x ->
        t = Nx.transpose(x, axes: [1, 0])
        s1 = Nx.slice(t, [0, 0], [3, 2], strides: [1, 2])
        s2 = Nx.slice(t, [0, 1], [3, 2], strides: [1, 2])
        Nx.concatenate([s1, s2], axis: 1)
      end

      x = Nx.iota({4, 3}, type: :f32)
      assert_all_close(eval_dfm(fun, [x], device: :gpu), eval_ref(fun, [x]))
    end

    test "supports device-resident DarkFlameMaster.Backend across chained GPU calls" do
      key = Nx.Random.key(777)
      {x_host, _key} = Nx.Random.normal(key, shape: {32, 128}, type: :f32)
      x_gpu = Nx.backend_copy(x_host, {DarkFlameMaster.Backend, device: :gpu})
      assert %DarkFlameMaster.Backend{device: :gpu} = x_gpu.data

      # Chain two compiled GPU defns completely on device (zero intermediate host copies)
      y_gpu = eval_dfm(&MathKernels.silu/1, [x_gpu], device: :gpu, sync: false)
      assert %DarkFlameMaster.Backend{device: :gpu} = y_gpu.data

      z_gpu = eval_dfm(&MathKernels.softmax_last/1, [y_gpu], device: :gpu, sync: true)
      assert %DarkFlameMaster.Backend{device: :gpu} = z_gpu.data
      assert :ok = DarkFlameMaster.GPU.sync()

      z_host = Nx.backend_copy(z_gpu, Nx.BinaryBackend)
      expected = eval_ref(&MathKernels.softmax_last/1, [eval_ref(&MathKernels.silu/1, [x_host])])
      assert_all_close(z_host, expected, atol: 1.0e-4)
    end

    test "executes fused matmul epilogues and preserves zero-copy unified-memory binary immutability on GPU" do
      key = Nx.Random.key(2718)
      {a, key} = Nx.Random.normal(key, 0.0, 0.2, shape: {64, 64}, type: :f32)
      {b, key} = Nx.Random.normal(key, 0.0, 0.2, shape: {64, 64}, type: :f32)
      {bias, key} = Nx.Random.normal(key, 0.0, 0.1, shape: {64}, type: :f32)
      {row_scale, key} = Nx.Random.normal(key, 1.0, 0.2, shape: {64, 1}, type: :f32)
      {residual, key} = Nx.Random.normal(key, 0.0, 0.1, shape: {64, 64}, type: :f32)
      {a2, _key} = Nx.Random.normal(key, 0.0, 0.2, shape: {64, 64}, type: :f32)

      fused_fn = fn x, w, bv, rs, res ->
        y =
          Nx.dot(x, w)
          |> Nx.add(bv)
          |> Nx.multiply(rs)
          |> Nx.add(res)

        MathKernels.gelu_tanh(y)
      end

      expected1 = eval_ref(fused_fn, [a, b, bias, row_scale, residual])
      expected2 = eval_ref(fused_fn, [a2, b, bias, row_scale, residual])

      # Host-bridged GPU execution
      assert_all_close(
        eval_dfm(fused_fn, [a, b, bias, row_scale, residual], device: :gpu),
        expected1,
        atol: 1.0e-3
      )

      # Device-resident execution + zero-copy resource-binary D2H immutability across subsequent calls
      [a_d, b_d, bias_d, rs_d, res_d, a2_d] =
        Enum.map(
          [a, b, bias, row_scale, residual, a2],
          &Nx.backend_copy(&1, {DarkFlameMaster.Backend, device: :gpu})
        )

      compiled =
        Nx.Defn.compile(fused_fn, [a_d, b_d, bias_d, rs_d, res_d],
          compiler: DarkFlameMaster,
          device: :gpu,
          sync: false
        )

      out1_dev = compiled.(a_d, b_d, bias_d, rs_d, res_d)
      # Force zero-copy D2H while sync: false was used (NIF must synchronize automatically)
      out1_bin = Nx.to_binary(out1_dev)

      # Run another GPU call of the exact same buffer size; must never overwrite out1_bin
      out2_dev = compiled.(a2_d, b_d, bias_d, rs_d, res_d)
      out2_bin = Nx.to_binary(out2_dev)

      assert_all_close(Nx.from_binary(out1_bin, :f32) |> Nx.reshape({64, 64}), expected1,
        atol: 1.0e-3
      )

      assert_all_close(Nx.from_binary(out2_bin, :f32) |> Nx.reshape({64, 64}), expected2,
        atol: 1.0e-3
      )

      # No-capture GPU epilogue
      nocap_fn = fn x, w -> Nx.tanh(Nx.multiply(Nx.dot(x, w), 0.5)) end

      assert_all_close(
        eval_dfm(nocap_fn, [a, b], device: :gpu),
        eval_ref(nocap_fn, [a, b]),
        atol: 1.0e-3
      )
    end

    test "executes fused GPU RMSNorm, L2Norm, online wide Softmax, and causal masked Softmax" do
      key = Nx.Random.key(9001)

      # 1. Wide online Softmax (cols > 1024) + odd-width scalar online Softmax
      {x_wide, key} = Nx.Random.normal(key, shape: {8, 2048}, type: :f32)

      assert_all_close(
        eval_dfm(&MathKernels.softmax_last/1, [x_wide], device: :gpu),
        eval_ref(&MathKernels.softmax_last/1, [x_wide]),
        atol: 1.0e-5
      )

      {x_odd, key} = Nx.Random.normal(key, shape: {8, 77}, type: :f32)

      assert_all_close(
        eval_dfm(&MathKernels.softmax_last/1, [x_odd], device: :gpu),
        eval_ref(&MathKernels.softmax_last/1, [x_odd]),
        atol: 1.0e-5
      )

      # 2. Wide 2048-col register-cached RMSNorm + L2Norm (no gamma)
      gamma_wide = Nx.linspace(0.5, 1.5, n: 2048, type: :f32)

      assert_all_close(
        eval_dfm(&MathKernels.rms_norm/2, [x_wide, gamma_wide], device: :gpu),
        eval_ref(&MathKernels.rms_norm/2, [x_wide, gamma_wide]),
        atol: 1.0e-4
      )

      l2_fn = fn x ->
        Nx.multiply(
          x,
          Nx.rsqrt(Nx.add(Nx.sum(Nx.multiply(x, x), axes: [-1], keep_axes: true), 1.0e-6))
        )
      end

      l2_graph = DarkFlameMaster.to_graph(l2_fn, [Nx.template({8, 2048}, :f32)], device: :gpu)
      assert [{:rms_norm, %{gamma: nil}}] = l2_graph.stages

      assert_all_close(
        eval_dfm(l2_fn, [x_wide], device: :gpu),
        eval_ref(l2_fn, [x_wide]),
        atol: 1.0e-4
      )

      # 3. Causal Masked + Scaled Softmax (3D multi-head attention scores)
      {scores, _key} = Nx.Random.normal(key, shape: {4, 64, 64}, type: :f32)
      rows = Nx.iota({64, 64}, axis: 0)
      cols = Nx.iota({64, 64}, axis: 1)
      mask = Nx.less_equal(cols, rows) |> Nx.reshape({1, 64, 64})

      masked_sm = fn s, m ->
        scaled = Nx.multiply(s, 0.125)
        MathKernels.softmax_last(Nx.select(m, scaled, -1.0e9))
      end

      msm_graph =
        DarkFlameMaster.to_graph(
          masked_sm,
          [Nx.template({4, 64, 64}, :f32), Nx.template({1, 64, 64}, :u8)],
          device: :gpu
        )

      assert [{:softmax, %{mask: mask_id, scale: scale}}] = msm_graph.stages
      assert is_integer(mask_id)
      assert_in_delta scale, 0.125, 1.0e-6

      assert_all_close(
        eval_dfm(masked_sm, [scores, mask], device: :gpu),
        eval_ref(masked_sm, [scores, mask]),
        atol: 1.0e-4
      )
    end

    test "automatically fuses causal and bidirectional SDPA into GPU FlashAttention (both SHD and HSD layouts)" do
      key = Nx.Random.key(4040)
      seq = 64
      heads = 4
      hd = 64
      d = heads * hd

      {q_shd, key} = Nx.Random.normal(key, 0.0, 0.4, shape: {seq, d}, type: :f32)
      {k_shd, key} = Nx.Random.normal(key, 0.0, 0.4, shape: {seq, d}, type: :f32)
      {v_shd, key} = Nx.Random.normal(key, 0.0, 0.4, shape: {seq, d}, type: :f32)

      # 1. Causal SHD FlashAttention absorbing all 4 Q/K/V/Out transposes
      mha_causal = fn q_in, k_in, v_in ->
        scale = Nx.rsqrt(Nx.as_type(hd, :f32))
        rows = Nx.iota({seq, seq}, axis: 0)
        cols = Nx.iota({seq, seq}, axis: 1)
        cmask = Nx.less_equal(cols, rows)

        q = q_in |> Nx.reshape({seq, heads, hd}) |> Nx.transpose(axes: [1, 0, 2])
        kt = k_in |> Nx.reshape({seq, heads, hd}) |> Nx.transpose(axes: [1, 2, 0])
        v = v_in |> Nx.reshape({seq, heads, hd}) |> Nx.transpose(axes: [1, 0, 2])
        scores = Nx.multiply(Nx.dot(q, [2], [0], kt, [1], [0]), scale)

        probs =
          MathKernels.softmax_last(Nx.select(cmask, scores, Nx.Constants.neg_infinity(:f32)))

        Nx.dot(probs, [2], [0], v, [1], [0])
        |> Nx.transpose(axes: [1, 0, 2])
        |> Nx.reshape({seq, d})
      end

      shd_graph =
        DarkFlameMaster.to_graph(
          mha_causal,
          [Nx.template({seq, d}, :f32), Nx.template({seq, d}, :f32), Nx.template({seq, d}, :f32)],
          device: :gpu
        )

      assert Enum.any?(
               shd_graph.stages,
               &match?(
                 {:flash_attention,
                  %{
                    q_layout: :shd,
                    k_layout: :shd,
                    v_layout: :shd,
                    o_layout: :shd,
                    mask_kind: :causal
                  }},
                 &1
               )
             )

      refute Enum.any?(shd_graph.stages, &match?({:transpose, _}, &1))

      assert_all_close(
        eval_dfm(mha_causal, [q_shd, k_shd, v_shd], device: :gpu),
        eval_ref(mha_causal, [q_shd, k_shd, v_shd]),
        atol: 1.0e-3
      )

      # 2. Bidirectional (NullMask) HSD FlashAttention
      {qh, key} = Nx.Random.normal(key, 0.0, 0.4, shape: {heads, seq, hd}, type: :f32)
      {kth, key} = Nx.Random.normal(key, 0.0, 0.4, shape: {heads, hd, seq}, type: :f32)
      {vh, _key} = Nx.Random.normal(key, 0.0, 0.4, shape: {heads, seq, hd}, type: :f32)

      sdpa_bidir = fn q, kt, v ->
        scale = Nx.rsqrt(Nx.as_type(hd, :f32))
        scores = Nx.multiply(Nx.dot(q, [2], [0], kt, [1], [0]), scale)
        probs = MathKernels.softmax_last(scores)
        Nx.dot(probs, [2], [0], v, [1], [0])
      end

      bidir_graph =
        DarkFlameMaster.to_graph(
          sdpa_bidir,
          [
            Nx.template({heads, seq, hd}, :f32),
            Nx.template({heads, hd, seq}, :f32),
            Nx.template({heads, seq, hd}, :f32)
          ],
          device: :gpu
        )

      assert [
               {:flash_attention,
                %{q_layout: :hsd, v_layout: :hsd, o_layout: :hsd, mask_kind: :none}}
             ] = bidir_graph.stages

      assert_all_close(
        eval_dfm(sdpa_bidir, [qh, kth, vh], device: :gpu),
        eval_ref(sdpa_bidir, [qh, kth, vh]),
        atol: 1.0e-3
      )

      # 3. Runtime arbitrary mask parameter must NOT unsafely fuse to CausalMask
      sdpa_runtime_mask = fn q, kt, v, m ->
        scale = Nx.rsqrt(Nx.as_type(hd, :f32))
        scores = Nx.multiply(Nx.dot(q, [2], [0], kt, [1], [0]), scale)
        probs = MathKernels.softmax_last(Nx.select(m, scores, Nx.Constants.neg_infinity(:f32)))
        Nx.dot(probs, [2], [0], v, [1], [0])
      end

      rt_graph =
        DarkFlameMaster.to_graph(
          sdpa_runtime_mask,
          [
            Nx.template({heads, seq, hd}, :f32),
            Nx.template({heads, hd, seq}, :f32),
            Nx.template({heads, seq, hd}, :f32),
            Nx.template({1, seq, seq}, :u8)
          ],
          device: :gpu
        )

      refute Enum.any?(rt_graph.stages, &match?({:flash_attention, _}, &1))

      # Non-causal upper-triangular mask verifies exact runtime mask semantics
      rows = Nx.iota({seq, seq}, axis: 0)
      cols = Nx.iota({seq, seq}, axis: 1)
      upper_mask = Nx.greater_equal(cols, rows) |> Nx.reshape({1, seq, seq})

      assert_all_close(
        eval_dfm(sdpa_runtime_mask, [qh, kth, vh, upper_mask], device: :gpu),
        eval_ref(sdpa_runtime_mask, [qh, kth, vh, upper_mask]),
        atol: 1.0e-3
      )
    end

    if elem(:os.type(), 1) == :darwin do
      test "raises clear error when passing unsupported f64 tensor to Metal GPU target" do
        x = Nx.tensor([1.0, 2.0, 3.0], type: :f64)

        assert_raise ArgumentError, ~r/Metal GPU does not support f64/, fn ->
          eval_dfm(&MathKernels.silu/1, [x], device: :gpu)
        end
      end
    end
  end

  describe "inline custom Mojo kernels inside Nx.defn (Nx.block escape hatch)" do
    test "fuses single-output custom Mojo CPU kernel inline with surrounding Nx.defn ops" do
      key = Nx.Random.key(8080)
      {x, key} = Nx.Random.normal(key, shape: {16, 64}, type: :f32)
      {bias, _key} = Nx.Random.normal(key, shape: {64}, type: :f32)

      expected = eval_ref(&MathKernels.custom_affine_chain/2, [x, bias])

      cpu_graph =
        DarkFlameMaster.to_graph(
          &MathKernels.custom_affine_chain/2,
          [Nx.template({16, 64}, :f32), Nx.template({64}, :f32)],
          device: :cpu
        )

      assert Enum.any?(cpu_graph.stages, &match?({:custom_kernel, _}, &1))

      assert_all_close(
        eval_dfm(&MathKernels.custom_affine_chain/2, [x, bias], device: :cpu),
        expected
      )
    end

    @tag :gpu
    test "fuses single-output custom Mojo GPU kernel inline with surrounding Nx.defn ops" do
      key = Nx.Random.key(8080)
      {x, key} = Nx.Random.normal(key, shape: {16, 64}, type: :f32)
      {bias, _key} = Nx.Random.normal(key, shape: {64}, type: :f32)

      expected = eval_ref(&MathKernels.custom_affine_chain/2, [x, bias])

      assert_all_close(
        eval_dfm(&MathKernels.custom_affine_chain/2, [x, bias], device: :gpu),
        expected
      )

      x_gpu = Nx.backend_copy(x, {DarkFlameMaster.Backend, device: :gpu})
      b_gpu = Nx.backend_copy(bias, {DarkFlameMaster.Backend, device: :gpu})
      out_gpu = eval_dfm(&MathKernels.custom_affine_chain/2, [x_gpu, b_gpu], device: :gpu)
      assert %DarkFlameMaster.Backend{device: :gpu} = out_gpu.data
      assert_all_close(Nx.backend_copy(out_gpu, Nx.BinaryBackend), expected)
    end

    test "lowers GPU-only multi-output custom Mojo kernel through automatic CPU fallback" do
      key = Nx.Random.key(8081)
      seq = 32
      heads = 4
      hd = 64
      half = div(hd, 2)

      {q, key} = Nx.Random.normal(key, shape: {seq, heads, hd}, type: :f32)
      {k, key} = Nx.Random.normal(key, shape: {seq, heads, hd}, type: :f32)
      {angles, _key} = Nx.Random.normal(key, shape: {seq, half}, type: :f32)
      cos_t = Nx.cos(angles)
      sin_t = Nx.sin(angles)

      {ref_q, ref_k} = eval_ref(&MathKernels.fused_rope_qk/4, [q, k, cos_t, sin_t])

      gpu_graph =
        DarkFlameMaster.to_graph(
          &MathKernels.fused_rope_qk/4,
          [
            Nx.template({seq, heads, hd}, :f32),
            Nx.template({seq, heads, hd}, :f32),
            Nx.template({seq, half}, :f32),
            Nx.template({seq, half}, :f32)
          ],
          device: :gpu
        )

      assert [{:custom_kernel, %{outputs: [_, _]}}] = gpu_graph.stages

      # CPU has no :cpu Mojo source -> automatically lowers the :fallback Nx graph cleanly!
      {cpu_q, cpu_k} = eval_dfm(&MathKernels.fused_rope_qk/4, [q, k, cos_t, sin_t], device: :cpu)
      assert_all_close(cpu_q, ref_q, atol: 1.0e-5)
      assert_all_close(cpu_k, ref_k, atol: 1.0e-5)
    end

    @tag :gpu
    test "executes multi-output custom Mojo GPU kernel (joint Q/K RoPE)" do
      key = Nx.Random.key(8081)
      seq = 32
      heads = 4
      hd = 64
      half = div(hd, 2)

      {q, key} = Nx.Random.normal(key, shape: {seq, heads, hd}, type: :f32)
      {k, key} = Nx.Random.normal(key, shape: {seq, heads, hd}, type: :f32)
      {angles, _key} = Nx.Random.normal(key, shape: {seq, half}, type: :f32)
      cos_t = Nx.cos(angles)
      sin_t = Nx.sin(angles)

      {ref_q, ref_k} = eval_ref(&MathKernels.fused_rope_qk/4, [q, k, cos_t, sin_t])
      {gpu_q, gpu_k} = eval_dfm(&MathKernels.fused_rope_qk/4, [q, k, cos_t, sin_t], device: :gpu)
      assert_all_close(gpu_q, ref_q, atol: 1.0e-5)
      assert_all_close(gpu_k, ref_k, atol: 1.0e-5)
    end

    test "raises clearly for no-fallback GPU-only kernel on CPU and runs Nx.Block.LogicalNot on CPU" do
      x = Nx.tensor([-2.0, -0.5, 0.0, 1.5, 4.0, 8.0], type: :f32)

      assert_raise ArgumentError, ~r/has no :cpu implementation and no :fallback/, fn ->
        eval_dfm(&MathKernels.gpu_only_no_fallback/1, [x], device: :cpu)
      end

      lnot_fn = fn t -> Nx.logical_not(Nx.greater(t, 0.0)) end
      assert_all_close(eval_dfm(lnot_fn, [x], device: :cpu), eval_ref(lnot_fn, [x]))
    end

    @tag :gpu
    test "namespaces duplicate custom Mojo symbols, supports gpu_launch, no-fallback GPU kernel, and Nx.Block ops on GPU" do
      x = Nx.tensor([-2.0, -0.5, 0.0, 1.5, 4.0, 8.0], type: :f32)

      expected = eval_ref(&MathKernels.repeated_and_launch_custom/1, [x])

      assert_all_close(
        eval_dfm(&MathKernels.repeated_and_launch_custom/1, [x], device: :gpu),
        expected
      )

      assert_all_close(
        eval_dfm(&MathKernels.gpu_only_no_fallback/1, [x], device: :gpu),
        Nx.negate(x)
      )

      lnot_fn = fn t -> Nx.logical_not(Nx.greater(t, 0.0)) end
      assert_all_close(eval_dfm(lnot_fn, [x], device: :gpu), eval_ref(lnot_fn, [x]))
    end
  end

  describe "s64 INT64_MIN reduce_max and window_max identities" do
    test "CPU preserves exact INT64_MIN for s64 window_max and empty reduce_max" do
      min_s64 = -9_223_372_036_854_775_808
      t = Nx.tensor([min_s64, min_s64, min_s64], type: :s64)

      win_fn = fn x -> Nx.window_max(x, {2}) end
      assert Nx.to_flat_list(eval_dfm(win_fn, [t], device: :cpu)) == [min_s64, min_s64]

      empty = Nx.iota({2, 0}, type: :s64)
      red_fn = fn x -> Nx.reduce_max(x, axes: [1]) end
      assert Nx.to_flat_list(eval_dfm(red_fn, [empty], device: :cpu)) == [min_s64, min_s64]
    end

    @tag :gpu
    test "GPU preserves exact INT64_MIN for s64 window_max and empty reduce_max" do
      min_s64 = -9_223_372_036_854_775_808
      t = Nx.tensor([min_s64, min_s64, min_s64], type: :s64)

      win_fn = fn x -> Nx.window_max(x, {2}) end
      assert Nx.to_flat_list(eval_dfm(win_fn, [t], device: :gpu)) == [min_s64, min_s64]

      empty = Nx.iota({2, 0}, type: :s64)
      red_fn = fn x -> Nx.reduce_max(x, axes: [1]) end
      assert Nx.to_flat_list(eval_dfm(red_fn, [empty], device: :gpu)) == [min_s64, min_s64]
    end
  end
end
