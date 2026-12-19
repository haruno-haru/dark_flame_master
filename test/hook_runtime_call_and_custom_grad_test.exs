defmodule DarkFlameMaster.HookRuntimeCallAndCustomGradTest do
  use ExUnit.Case, async: false

  import Nx.Defn
  use DarkFlameMaster

  alias DarkFlameMaster.{Backend, DynamicTemplate, GPU}
  alias DarkFlameMaster.TestSupport.ScaledWeight

  defmodule TestKernels do
    import Nx.Defn
    use DarkFlameMaster

    alias DarkFlameMaster.TestSupport.ScaledWeight

    defn tap_named_only(x) do
      y = Nx.add(x, 1.0)
      y = Nx.io_call(y, :inspect_mid)
      Nx.multiply(y, 2.0)
    end

    def default_hook_cb(t) do
      send(self(), {:default_hook, t})
    end

    defn tap_named_with_default(x) do
      y = Nx.add(x, 1.0)
      y = Nx.io_call(y, :mid_default, &default_hook_cb/1)
      Nx.multiply(y, 2.0)
    end

    defn ordered_independent_hooks(x, y) do
      a = Nx.io_call(Nx.add(x, 1.0), :first)
      b = Nx.io_call(Nx.add(y, 2.0), :second)
      {b, a}
    end

    defn chained_hooks(x) do
      a = Nx.add(x, 1.0)
      a = Nx.io_call(a, :h1)
      b = Nx.multiply(a, 3.0)
      b = Nx.io_call(b, :h2)
      c = Nx.subtract(b, 2.0)
      Nx.io_call(c, :h3)
    end

    defn print_value_and_expr(x) do
      y = Nx.add(x, 1.0)
      _ = print_expr(y, label: "traced_y")
      y = print_value(y, label: "val_y")
      Nx.multiply(y, 2.0)
    end

    defn container_io_call(x, y) do
      %{left: a, right: b} =
        Nx.io_call(%{left: Nx.add(x, 1.0), right: Nx.multiply(y, 2.0)}, :map_tap)

      Nx.add(a, b)
    end

    defn struct_io_call(%ScaledWeight{weight: w, scale: scale}) do
      %ScaledWeight{weight: w2, scale: s2} =
        Nx.io_call(%ScaledWeight{weight: Nx.multiply(w, 2.0), scale: scale}, :struct_tap)

      Nx.multiply(w2, s2)
    end

    def host_scale_add(t, opts) do
      send(self(), {:rc_input, t, opts})
      scale = Keyword.fetch!(opts, :scale)
      bias = Keyword.fetch!(opts, :bias)
      Nx.add(Nx.multiply(t, scale), bias)
    end

    def host_return_binary(t, _opts) do
      send(self(), {:rc_bin_input, t})
      vals = t |> Nx.to_flat_list() |> Enum.map(&(&1 * 3.0 + 1.0))
      Nx.tensor(vals, type: Nx.type(t), backend: Nx.BinaryBackend) |> Nx.reshape(Nx.shape(t))
    end

    def host_tuple_swap({a, b}, _opts) do
      send(self(), {:rc_tuple_input, {a, b}})
      {Nx.add(b, 10.0), Nx.multiply(a, 2.0)}
    end

    def host_map_transform(%{a: a, b: b}, _opts) do
      send(self(), {:rc_map_input, %{a: a, b: b}})
      %{sum: Nx.add(a, b), diff: Nx.subtract(a, b)}
    end

    def host_return_bare_float(t, _opts) do
      send(self(), {:rc_bare_float, t})
      3.0
    end

    def host_return_bare_int(t, _opts) do
      send(self(), {:rc_bare_int, t})
      5
    end

    def host_return_bare_complex(t, _opts) do
      send(self(), {:rc_bare_complex, t})
      Complex.new(1.5, -2.5)
    end

    def host_return_aliased_input(t, _opts) do
      send(self(), {:rc_aliased, t})
      t
    end

    def host_order_rc(t, opts) do
      send(self(), {:order_event, Keyword.fetch!(opts, :tag)})
      Nx.add(t, 1.0)
    end

    defn rc_bare_scalars(x) do
      f = Nx.runtime_call(Nx.template({}, :f32), x, [], &host_return_bare_float/2)
      i = Nx.runtime_call(Nx.template({}, :s32), x, [], &host_return_bare_int/2)
      c = Nx.runtime_call(Nx.template({}, :c64), x, [], &host_return_bare_complex/2)
      {Nx.add(x, f), Nx.add(i, 2), Nx.add(c, Complex.new(0.5, 0.5))}
    end

    defn rc_aliased_passthrough(x) do
      y = Nx.add(x, 1.0)

      z =
        Nx.runtime_call(Nx.template(Nx.shape(y), Nx.type(y)), y, [], &host_return_aliased_input/2)

      {Nx.multiply(z, 2.0), Nx.add(y, 10.0)}
    end

    defn order_rc_then_io(x, y) do
      a =
        Nx.runtime_call(
          Nx.template(Nx.shape(x), Nx.type(x)),
          x,
          [tag: :rc_first],
          &host_order_rc/2
        )

      b = Nx.io_call(Nx.add(y, 2.0), :io_second)
      {a, b}
    end

    defn order_io_rc_io_reversed(x, y, z) do
      a = Nx.io_call(Nx.add(x, 1.0), :io_1)

      b =
        Nx.runtime_call(Nx.template(Nx.shape(y), Nx.type(y)), y, [tag: :rc_mid], &host_order_rc/2)

      c = Nx.io_call(Nx.add(z, 3.0), :io_2)
      {a, c, b}
    end

    def host_bad_shape(t, _opts) do
      Nx.sum(t)
    end

    def host_raise(_t, _opts) do
      raise "boom inside runtime_call"
    end

    defn rc_device_op(x) do
      y = Nx.add(x, 1.0)

      z =
        Nx.runtime_call(
          Nx.template(Nx.shape(y), Nx.type(y)),
          y,
          [scale: 2.5, bias: 0.5],
          &host_scale_add/2
        )

      Nx.multiply(z, 2.0)
    end

    defn rc_binary_return(x) do
      y = Nx.add(x, 2.0)
      z = Nx.runtime_call(Nx.template(Nx.shape(y), Nx.type(y)), y, [], &host_return_binary/2)
      Nx.add(z, 5.0)
    end

    defn rc_tuple_io(x, y) do
      out_tmpl = {Nx.template(Nx.shape(y), Nx.type(y)), Nx.template(Nx.shape(x), Nx.type(x))}
      {p, q} = Nx.runtime_call(out_tmpl, {Nx.add(x, 1.0), Nx.add(y, 2.0)}, [], &host_tuple_swap/2)
      {Nx.add(p, 1.0), Nx.add(q, 1.0)}
    end

    defn rc_map_io(x, y) do
      out_tmpl = %{
        sum: Nx.template(Nx.shape(x), Nx.type(x)),
        diff: Nx.template(Nx.shape(x), Nx.type(x))
      }

      %{sum: s, diff: d} =
        Nx.runtime_call(out_tmpl, %{a: x, b: y}, [], &host_map_transform/2)

      Nx.add(Nx.multiply(s, 2.0), d)
    end

    defn rc_shape_mismatch(x) do
      Nx.runtime_call(Nx.template(Nx.shape(x), Nx.type(x)), x, [], &host_bad_shape/2)
    end

    defn rc_raises(x) do
      y = Nx.multiply(x, 2.0)
      Nx.runtime_call(Nx.template(Nx.shape(y), Nx.type(y)), y, [], &host_raise/2)
    end

    defn cond_with_hooks_and_raise(x, flag) do
      cond do
        flag > 0 ->
          y = Nx.io_call(Nx.multiply(x, 2.0), :then_branch)
          Nx.add(y, 1.0)

        flag == 0 ->
          Nx.add(x, runtime_raise("zero flag forbidden"))

        true ->
          y = Nx.io_call(Nx.add(x, 10.0), :else_branch)
          Nx.multiply(y, 3.0)
      end
    end

    defn while_with_hook_and_rc(x, iters) do
      {acc, _i, _iters} =
        while {acc = x, i = 0, iters}, i < iters do
          step = Nx.add(acc, 1.0)
          step = Nx.io_call(step, :loop_tap)

          step =
            Nx.runtime_call(
              Nx.template(Nx.shape(step), Nx.type(step)),
              step,
              [scale: 1.0, bias: 0.5],
              &host_scale_add/2
            )

          {step, i + 1, iters}
        end

      acc
    end

    defn donation_around_hook(x, y) do
      # x is observed by hook (must NEVER be donated); y is dead before hook
      y2 = Nx.add(y, 5.0)
      x_obs = Nx.io_call(x, :observe_x)
      Nx.add(x_obs, y2)
    end

    defn aliased_param_across_hook(x, y) do
      a = Nx.add(x, 1.0)
      a = Nx.io_call(a, :mid)
      Nx.add(a, y)
    end

    ## defn-level custom_grad and differentiable ~MOJO kernels

    defn custom_grad_single(x) do
      # Forward computes x^2, custom backward pretends derivative is 10 * x
      custom_grad(Nx.multiply(x, x), [x], fn g ->
        [Nx.multiply(g, Nx.multiply(10.0, x))]
      end)
    end

    defn custom_grad_tuple(x, y) do
      {a, b} =
        custom_grad({Nx.add(x, y), Nx.multiply(x, y)}, [x, y], fn {ga, gb} ->
          [
            Nx.add(Nx.multiply(ga, 3.0), Nx.multiply(gb, 5.0)),
            Nx.add(Nx.multiply(ga, 7.0), Nx.multiply(gb, 11.0))
          ]
        end)

      Nx.add(Nx.multiply(a, 2.0), Nx.multiply(b, 4.0))
    end

    defn custom_grad_container_loss(params, x) do
      %ScaledWeight{weight: w, scale: s} = params.layer
      b = params.bias

      pred =
        custom_grad(Nx.add(Nx.multiply(x, w), b), [w, b], fn g ->
          [Nx.multiply(g, Nx.multiply(x, 2.0)), Nx.multiply(g, 3.0)]
        end)

      Nx.sum(Nx.multiply(pred, s))
    end

    defn stop_grad_expr(x, y) do
      s = stop_grad(Nx.multiply(x, 5.0))
      Nx.sum(Nx.add(Nx.multiply(s, y), Nx.multiply(x, x)))
    end

    defn stop_grad_tuple_expr(x, y) do
      {sx, sy} = stop_grad({Nx.multiply(x, 3.0), Nx.multiply(y, 4.0)})
      Nx.sum(Nx.add(Nx.multiply(sx, y), Nx.multiply(sy, x)))
    end

    defn nested_custom_grad_first(x) do
      grad(x, fn z ->
        # First derivative is 3 * z^2; second derivative through custom_grad rule is 6 * z
        Nx.sum(
          custom_grad(Nx.multiply(z, Nx.multiply(z, z)), [z], fn g ->
            [
              custom_grad(Nx.multiply(g, Nx.multiply(3.0, Nx.multiply(z, z))), [z], fn g2 ->
                [Nx.multiply(g2, Nx.multiply(6.0, z))]
              end)
            ]
          end)
        )
      end)
    end

    defn nested_custom_grad_second(x) do
      grad(x, fn w -> Nx.sum(nested_custom_grad_first(w)) end)
    end

    defn custom_grad_with_unused_and_concrete(x, _unused) do
      c = Nx.tensor([2.0, 4.0, 6.0, 8.0], type: :f32)

      y =
        custom_grad(Nx.add(x, c), [x], fn g ->
          [Nx.multiply(g, c)]
        end)

      Nx.sum(y)
    end

    defn custom_grad_with_hooks(x) do
      x_logged = Nx.io_call(x, :fwd_in)

      y =
        custom_grad(Nx.multiply(x_logged, x_logged), [x_logged], fn g ->
          g_logged = Nx.io_call(g, :bwd_g)
          [Nx.multiply(g_logged, Nx.multiply(4.0, x_logged))]
        end)

      Nx.sum(Nx.io_call(y, :fwd_out))
    end

    # Differentiable ~MOJO kernel wrapped in Nx.Defn.Kernel.custom_grad/3 (no :custom_grad/:fallback on mojo_kernel)
    defn mojo_cube_fwd(x) do
      n = Nx.size(x)

      mojo_kernel([x],
        name: "cube_fwd",
        output: Nx.template(Nx.shape(x), Nx.type(x)),
        dynamic_args: [n],
        grid_dim: {:ceil_div, n, 256},
        block_dim: 256,
        in_place: true,
        gpu: ~MOJO"""
        def cube_fwd_gpu(
            x: Pointer[Float32, MutAnyOrigin],
            dst: Pointer[Float32, MutAnyOrigin],
            n: Int64,
        ):
            var i = Int(block_idx.x * block_dim.x + thread_idx.x)
            if i < Int(n):
                var v = x[unsafe_offset=i]
                dst[unsafe_offset=i] = v * v * v
        """,
        cpu: ~MOJO"""
        def cube_fwd_cpu(
            x: Pointer[Float32, MutAnyOrigin],
            dst: Pointer[Float32, MutAnyOrigin],
            n: Int64,
        ):
            for i in range(Int(n)):
                var v = x[unsafe_offset=i]
                dst[unsafe_offset=i] = v * v * v
        """
      )
    end

    defn mojo_cube_bwd(x, g) do
      n = Nx.size(x)

      mojo_kernel([x, g],
        name: "cube_bwd",
        output: Nx.template(Nx.shape(x), Nx.type(x)),
        dynamic_args: [n],
        grid_dim: {:ceil_div, n, 256},
        block_dim: 256,
        gpu: ~MOJO"""
        def cube_bwd_gpu(
            x: Pointer[Float32, MutAnyOrigin],
            g: Pointer[Float32, MutAnyOrigin],
            dst: Pointer[Float32, MutAnyOrigin],
            n: Int64,
        ):
            var i = Int(block_idx.x * block_dim.x + thread_idx.x)
            if i < Int(n):
                var v = x[unsafe_offset=i]
                dst[unsafe_offset=i] = Float32(3.0) * v * v * g[unsafe_offset=i]
        """,
        cpu: ~MOJO"""
        def cube_bwd_cpu(
            x: Pointer[Float32, MutAnyOrigin],
            g: Pointer[Float32, MutAnyOrigin],
            dst: Pointer[Float32, MutAnyOrigin],
            n: Int64,
        ):
            for i in range(Int(n)):
                var v = x[unsafe_offset=i]
                dst[unsafe_offset=i] = Float32(3.0) * v * v * g[unsafe_offset=i]
        """
      )
    end

    defn mojo_cube_wrapped_custom_grad(x) do
      y = mojo_cube_fwd(x)
      custom_grad(y, [x], fn g -> [mojo_cube_bwd(x, g)] end)
    end

    defn mojo_scale_inplace_opt_grad(x) do
      n = Nx.size(x)

      mojo_kernel([x],
        name: "scale_inplace",
        output: Nx.template(Nx.shape(x), Nx.type(x)),
        dynamic_args: [n],
        grid_dim: {:ceil_div, n, 256},
        block_dim: 256,
        in_place: true,
        gpu: ~MOJO"""
        def scale_ip_gpu(
            x: Pointer[Float32, MutAnyOrigin],
            dst: Pointer[Float32, MutAnyOrigin],
            n: Int64,
        ):
            var i = Int(block_idx.x * block_dim.x + thread_idx.x)
            if i < Int(n):
                dst[unsafe_offset=i] = Float32(5.0) * x[unsafe_offset=i]
        """,
        cpu: ~MOJO"""
        def scale_ip_cpu(
            x: Pointer[Float32, MutAnyOrigin],
            dst: Pointer[Float32, MutAnyOrigin],
            n: Int64,
        ):
            for i in range(Int(n)):
                dst[unsafe_offset=i] = Float32(5.0) * x[unsafe_offset=i]
        """,
        custom_grad: fn g -> [Nx.multiply(g, 5.0)] end
      )
    end

    defn value_and_grad_mojo_cube(x) do
      value_and_grad(x, fn z -> Nx.sum(mojo_cube_wrapped_custom_grad(z)) end)
    end

    defn value_and_grad_mojo_scale(x) do
      value_and_grad(x, fn z -> Nx.sum(mojo_scale_inplace_opt_grad(z)) end)
    end
  end

  defp assert_all_close(actual, expected, opts \\ []) do
    atol = Keyword.get(opts, :atol, 1.0e-5)
    rtol = Keyword.get(opts, :rtol, 1.0e-5)
    assert actual.shape == expected.shape
    a_list = actual |> Nx.as_type(:f32) |> Nx.to_flat_list()
    e_list = expected |> Nx.as_type(:f32) |> Nx.to_flat_list()

    Enum.zip(a_list, e_list)
    |> Enum.each(fn {a, e} ->
      diff = abs(a - e)
      tol = atol + rtol * abs(e)
      assert diff <= tol, "mismatch: actual=#{a}, expected=#{e}, diff=#{diff}, tol=#{tol}"
    end)
  end

  defp flush_messages do
    receive do
      _ -> flush_messages()
    after
      0 -> :ok
    end
  end

  defp collect_messages(acc \\ []) do
    receive do
      msg -> collect_messages([msg | acc])
    after
      0 -> Enum.reverse(acc)
    end
  end

  defp gpu_live_bytes do
    :erlang.garbage_collect()
    assert :ok = GPU.sync()
    {:ok, info} = GPU.memory_info()
    info.live_bytes
  end

  setup do
    flush_messages()
    :ok
  end

  ## Host callback (io_call / print_value / runtime_call) CPU tests

  describe "io_call, print_value, print_expr, and runtime_call on CPU" do
    test "named io_call without default is completely elided when hooks are absent" do
      x = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32)
      graph = DarkFlameMaster.to_graph(&TestKernels.tap_named_only/1, [x], device: :cpu)
      refute Enum.any?(graph.stages, &match?({:io_call, _}, &1))

      res =
        Nx.Defn.jit_apply(&TestKernels.tap_named_only/1, [x],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert_all_close(res, Nx.tensor([4.0, 6.0, 8.0, 10.0], type: :f32))
    end

    test "named io_call delivers DarkFlameMaster.Backend CPU tensors and supports hooks override" do
      x = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32)

      # Default callback runs when :hooks does not override :mid_default
      res_default =
        Nx.Defn.jit_apply(&TestKernels.tap_named_with_default/1, [x],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert_all_close(res_default, Nx.tensor([4.0, 6.0, 8.0, 10.0], type: :f32))
      assert_received {:default_hook, delivered}
      assert %Backend{device: :cpu} = delivered.data
      assert_all_close(delivered, Nx.tensor([2.0, 3.0, 4.0, 5.0], type: :f32))

      # Runtime :hooks map overrides default callback
      res_override =
        Nx.Defn.jit_apply(&TestKernels.tap_named_with_default/1, [x],
          compiler: DarkFlameMaster,
          device: :cpu,
          hooks: %{mid_default: fn t -> send(self(), {:override_hook, t}) end}
        )

      assert_all_close(res_override, Nx.tensor([4.0, 6.0, 8.0, 10.0], type: :f32))
      assert_received {:override_hook, delivered2}
      refute_received {:default_hook, _}
      assert %Backend{device: :cpu} = delivered2.data
      assert_all_close(delivered2, Nx.tensor([2.0, 3.0, 4.0, 5.0], type: :f32))
    end

    test "preserves monotonic definition order across independent and chained hooks" do
      x = Nx.tensor([1.0, 2.0], type: :f32)
      y = Nx.tensor([10.0, 20.0], type: :f32)

      {b, a} =
        Nx.Defn.jit_apply(&TestKernels.ordered_independent_hooks/2, [x, y],
          compiler: DarkFlameMaster,
          device: :cpu,
          hooks: %{
            first: fn t -> send(self(), {:order, :first, Nx.to_flat_list(t)}) end,
            second: fn t -> send(self(), {:order, :second, Nx.to_flat_list(t)}) end
          }
        )

      assert_all_close(a, Nx.tensor([2.0, 3.0], type: :f32))
      assert_all_close(b, Nx.tensor([12.0, 22.0], type: :f32))

      assert collect_messages() == [
               {:order, :first, [2.0, 3.0]},
               {:order, :second, [12.0, 22.0]}
             ]

      res =
        DarkFlameMaster.jit(&TestKernels.chained_hooks/1,
          device: :cpu,
          hooks: %{
            h1: fn t -> send(self(), {:chain, :h1, Nx.to_flat_list(t)}) end,
            h2: fn t -> send(self(), {:chain, :h2, Nx.to_flat_list(t)}) end,
            h3: fn t -> send(self(), {:chain, :h3, Nx.to_flat_list(t)}) end
          }
        ).(x)

      assert_all_close(res, Nx.tensor([4.0, 7.0], type: :f32))

      assert collect_messages() == [
               {:chain, :h1, [2.0, 3.0]},
               {:chain, :h2, [6.0, 9.0]},
               {:chain, :h3, [4.0, 7.0]}
             ]
    end

    test "print_value and print_expr work cleanly" do
      x = Nx.tensor([1.0, 2.0, 3.0], type: :f32)

      expr_io =
        ExUnit.CaptureIO.capture_io(fn ->
          _ = Nx.Defn.debug_expr_apply(&TestKernels.print_value_and_expr/1, [x])
        end)

      assert expr_io =~ "traced_y:"

      io_out =
        ExUnit.CaptureIO.capture_io(fn ->
          res =
            Nx.Defn.jit_apply(&TestKernels.print_value_and_expr/1, [x],
              compiler: DarkFlameMaster,
              device: :cpu
            )

          assert_all_close(res, Nx.tensor([4.0, 6.0, 8.0], type: :f32))
        end)

      assert io_out =~ "val_y:"
      assert io_out =~ "[2.0, 3.0, 4.0]"
    end

    test "io_call and runtime_call support map, tuple, and struct containers plus error validation" do
      x = Nx.tensor([1.0, 2.0], type: :f32)
      y = Nx.tensor([3.0, 4.0], type: :f32)

      res_map =
        Nx.Defn.jit_apply(&TestKernels.container_io_call/2, [x, y],
          compiler: DarkFlameMaster,
          device: :cpu,
          hooks: %{map_tap: fn m -> send(self(), {:map_val, m}) end}
        )

      assert_all_close(res_map, Nx.tensor([8.0, 11.0], type: :f32))
      assert_received {:map_val, %{left: l, right: r}}
      assert %Backend{device: :cpu} = l.data
      assert %Backend{device: :cpu} = r.data

      s = %ScaledWeight{weight: x, scale: 3.0}

      res_struct =
        Nx.Defn.jit_apply(&TestKernels.struct_io_call/1, [s],
          compiler: DarkFlameMaster,
          device: :cpu,
          hooks: %{struct_tap: fn st -> send(self(), {:struct_val, st}) end}
        )

      assert_all_close(res_struct, Nx.tensor([6.0, 12.0], type: :f32))
      assert_received {:struct_val, %ScaledWeight{weight: w2, scale: 3.0}}
      assert %Backend{device: :cpu} = w2.data

      # runtime_call single, tuple, map, binary backend return, and mismatch error
      res_rc =
        Nx.Defn.jit_apply(&TestKernels.rc_device_op/1, [x],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert_all_close(res_rc, Nx.tensor([11.0, 16.0], type: :f32))
      assert_received {:rc_input, rc_t, [scale: 2.5, bias: 0.5]}
      assert %Backend{device: :cpu} = rc_t.data

      res_bin =
        Nx.Defn.jit_apply(&TestKernels.rc_binary_return/1, [x],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert_all_close(res_bin, Nx.tensor([15.0, 18.0], type: :f32))

      {p, q} =
        Nx.Defn.jit_apply(&TestKernels.rc_tuple_io/2, [x, y],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert_all_close(p, Nx.tensor([16.0, 17.0], type: :f32))
      assert_all_close(q, Nx.tensor([5.0, 7.0], type: :f32))

      res_rc_map =
        Nx.Defn.jit_apply(&TestKernels.rc_map_io/2, [x, y],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert_all_close(res_rc_map, Nx.tensor([6.0, 10.0], type: :f32))

      assert_raise ArgumentError, ~r/match the given output template/, fn ->
        Nx.Defn.jit_apply(&TestKernels.rc_shape_mismatch/1, [x],
          compiler: DarkFlameMaster,
          device: :cpu
        )
      end
    end

    test "runtime_call bare numbers, Complex, aliased input, relative ordering vs io_call, and cached hooks reuse on CPU" do
      x = Nx.tensor([1.0, 2.0], type: :f32)
      y = Nx.tensor([3.0, 4.0], type: :f32)
      z = Nx.tensor([5.0, 6.0], type: :f32)

      # Bare Elixir float, integer, and %Complex{} returned directly from runtime_call
      {rf, ri, rc} =
        Nx.Defn.jit_apply(&TestKernels.rc_bare_scalars/1, [x],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert_all_close(rf, Nx.tensor([4.0, 5.0], type: :f32))
      assert Nx.to_number(ri) == 7
      assert rc.type == {:c, 64}
      cval = Nx.to_number(rc)
      assert_in_delta cval.re, 2.0, 1.0e-5
      assert_in_delta cval.im, -2.0, 1.0e-5
      flush_messages()

      # Returning aliased input tensor from runtime_call preserves both paths
      {z2, y10} =
        Nx.Defn.jit_apply(&TestKernels.rc_aliased_passthrough/1, [x],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert_all_close(z2, Nx.tensor([4.0, 6.0], type: :f32))
      assert_all_close(y10, Nx.tensor([12.0, 13.0], type: :f32))
      flush_messages()

      # Independent runtime_call defined before io_call MUST execute before io_call
      {ra, rb} =
        Nx.Defn.jit_apply(&TestKernels.order_rc_then_io/2, [x, y],
          compiler: DarkFlameMaster,
          device: :cpu,
          hooks: %{io_second: fn _ -> send(self(), {:order_event, :io_second}) end}
        )

      assert_all_close(ra, Nx.tensor([2.0, 3.0], type: :f32))
      assert_all_close(rb, Nx.tensor([5.0, 6.0], type: :f32))
      assert collect_messages() == [{:order_event, :rc_first}, {:order_event, :io_second}]

      # Interleaved io_call / runtime_call / io_call with reversed output tuple
      {_o1, _o2, _o3} =
        Nx.Defn.jit_apply(&TestKernels.order_io_rc_io_reversed/3, [x, y, z],
          compiler: DarkFlameMaster,
          device: :cpu,
          hooks: %{
            io_1: fn _ -> send(self(), {:order_event, :io_1}) end,
            io_2: fn _ -> send(self(), {:order_event, :io_2}) end
          }
        )

      events = collect_messages() |> Enum.map(&elem(&1, 1))
      assert Enum.find_index(events, &(&1 == :io_1)) < Enum.find_index(events, &(&1 == :io_2))
      assert :rc_mid in events

      # Cached segmented plans keyed by sorted active hook names reuse the ETS entry without
      # recompiling and invoke the new callback (zero stale closure), plus nil fallback/elision.
      f1 = fn t -> send(self(), {:cached_hook, :v1, Nx.to_flat_list(t)}) end
      f2 = fn t -> send(self(), {:cached_hook, :v2, Nx.to_flat_list(t)}) end

      _ =
        DarkFlameMaster.jit_apply(&TestKernels.tap_named_only/1, [x],
          device: :cpu,
          hooks: %{inspect_mid: f1}
        )

      assert_received {:cached_hook, :v1, [2.0, 3.0]}
      cache_size_after_f1 = :ets.info(:dfm_compile_cache, :size)

      _ =
        DarkFlameMaster.jit_apply(&TestKernels.tap_named_only/1, [x],
          device: :cpu,
          hooks: %{inspect_mid: f2}
        )

      assert_received {:cached_hook, :v2, [2.0, 3.0]}
      refute_received {:cached_hook, :v1, _}
      assert :ets.info(:dfm_compile_cache, :size) == cache_size_after_f1

      # Same zero-recompile swap via Nx.Defn.jit_apply
      _ =
        Nx.Defn.jit_apply(&TestKernels.tap_named_only/1, [x],
          compiler: DarkFlameMaster,
          device: :cpu,
          hooks: %{inspect_mid: f1}
        )

      assert_received {:cached_hook, :v1, [2.0, 3.0]}
      defn_cache_size = :ets.info(:dfm_compile_cache, :size)

      _ =
        Nx.Defn.jit_apply(&TestKernels.tap_named_only/1, [x],
          compiler: DarkFlameMaster,
          device: :cpu,
          hooks: %{inspect_mid: f2}
        )

      assert_received {:cached_hook, :v2, [2.0, 3.0]}
      refute_received {:cached_hook, :v1, _}
      assert :ets.info(:dfm_compile_cache, :size) == defn_cache_size

      # hooks: %{name => nil} falls back to default callback when present, or elides cleanly
      r_nil_default =
        Nx.Defn.jit_apply(&TestKernels.tap_named_with_default/1, [x],
          compiler: DarkFlameMaster,
          device: :cpu,
          hooks: %{mid_default: nil}
        )

      assert_all_close(r_nil_default, Nx.tensor([4.0, 6.0], type: :f32))
      assert_received {:default_hook, _}

      r_nil_elided =
        Nx.Defn.jit_apply(&TestKernels.tap_named_only/1, [x],
          compiler: DarkFlameMaster,
          device: :cpu,
          hooks: %{inspect_mid: nil}
        )

      assert_all_close(r_nil_elided, Nx.tensor([4.0, 6.0], type: :f32))
      assert collect_messages() == []
    end

    test "cond, runtime_raise, while loops, zero-size tensors, and dynamic shapes on CPU" do
      x = Nx.tensor([1.0, 2.0, 3.0], type: :f32)

      hooks = %{
        then_branch: fn t -> send(self(), {:branch, :then, Nx.to_flat_list(t)}) end,
        else_branch: fn t -> send(self(), {:branch, :else, Nx.to_flat_list(t)}) end
      }

      r_then =
        Nx.Defn.jit_apply(&TestKernels.cond_with_hooks_and_raise/2, [x, Nx.tensor(1)],
          compiler: DarkFlameMaster,
          device: :cpu,
          hooks: hooks
        )

      assert_all_close(r_then, Nx.tensor([3.0, 5.0, 7.0], type: :f32))
      assert collect_messages() == [{:branch, :then, [2.0, 4.0, 6.0]}]

      r_else =
        Nx.Defn.jit_apply(&TestKernels.cond_with_hooks_and_raise/2, [x, Nx.tensor(-1)],
          compiler: DarkFlameMaster,
          device: :cpu,
          hooks: hooks
        )

      assert_all_close(r_else, Nx.tensor([33.0, 36.0, 39.0], type: :f32))
      assert collect_messages() == [{:branch, :else, [11.0, 12.0, 13.0]}]

      assert_raise RuntimeError, ~r/zero flag forbidden/, fn ->
        Nx.Defn.jit_apply(&TestKernels.cond_with_hooks_and_raise/2, [x, Nx.tensor(0)],
          compiler: DarkFlameMaster,
          device: :cpu,
          hooks: hooks
        )
      end

      # While loop with both io_call and runtime_call
      r_loop =
        Nx.Defn.jit_apply(&TestKernels.while_with_hook_and_rc/2, [x, Nx.tensor(4)],
          compiler: DarkFlameMaster,
          device: :cpu,
          hooks: %{loop_tap: fn t -> send(self(), {:iter, Nx.to_flat_list(t)}) end}
        )

      assert_all_close(r_loop, Nx.tensor([7.0, 8.0, 9.0], type: :f32))
      msgs = collect_messages()
      iter_msgs = for {:iter, vals} <- msgs, do: vals
      assert iter_msgs == [[2.0, 3.0, 4.0], [3.5, 4.5, 5.5], [5.0, 6.0, 7.0], [6.5, 7.5, 8.5]]

      # Dynamic shapes with io_call and runtime_call
      dyn_rc =
        DarkFlameMaster.compile(
          &TestKernels.rc_device_op/1,
          [DynamicTemplate.new({:n, 2}, :f32)],
          device: :cpu
        )

      d1 = dyn_rc.(Nx.tensor([[1.0, 2.0], [3.0, 4.0]], type: :f32))
      d2 = dyn_rc.(Nx.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], type: :f32))
      assert_all_close(d1, Nx.tensor([[11.0, 16.0], [21.0, 26.0]], type: :f32))
      assert_all_close(d2, Nx.tensor([[11.0, 16.0], [21.0, 26.0], [31.0, 36.0]], type: :f32))
      flush_messages()

      # Zero-size tensor
      empty = Nx.tensor([], type: :f32) |> Nx.reshape({0, 4})

      r_empty =
        Nx.Defn.jit_apply(&TestKernels.tap_named_only/1, [empty],
          compiler: DarkFlameMaster,
          device: :cpu,
          hooks: %{inspect_mid: fn t -> send(self(), {:empty_shape, t.shape, t.data}) end}
        )

      assert r_empty.shape == {0, 4}
      assert_received {:empty_shape, {0, 4}, %Backend{device: :cpu}}
    end
  end

  ## Host callback GPU tests (device-resident semantics, VRAM leak-freedom, donation safety)

  describe "io_call, print_value, and runtime_call on GPU" do
    @describetag :gpu

    test "io_call and runtime_call deliver device-resident GPU tensors with zero CPU copy-back" do
      x = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32, backend: {Backend, device: :gpu})

      res =
        Nx.Defn.jit_apply(&TestKernels.tap_named_only/1, [x],
          compiler: DarkFlameMaster,
          device: :gpu,
          hooks: %{
            inspect_mid: fn t ->
              # Must remain GPU-resident DarkFlameMaster.Backend (EXLA/EMLX semantics)
              assert %Backend{device: :gpu, device_id: 0} = t.data
              # Standard Nx ops work transparently on the delivered GPU tensor
              sum_val = Nx.sum(t) |> Nx.to_number()
              bin_val = Nx.to_binary(t)
              send(self(), {:gpu_hook_ok, sum_val, byte_size(bin_val)})
            end
          }
        )

      assert %Backend{device: :gpu} = res.data
      assert_all_close(res, Nx.tensor([4.0, 6.0, 8.0, 10.0], type: :f32))
      assert_received {:gpu_hook_ok, sum_val, 16}
      assert_in_delta sum_val, 14.0, 1.0e-5

      # runtime_call receives GPU tensor and handles both GPU-resident and BinaryBackend returns
      res_gpu_rc =
        Nx.Defn.jit_apply(&TestKernels.rc_device_op/1, [x],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      assert %Backend{device: :gpu} = res_gpu_rc.data
      assert_all_close(res_gpu_rc, Nx.tensor([11.0, 16.0, 21.0, 26.0], type: :f32))
      assert_received {:rc_input, rc_t, [scale: 2.5, bias: 0.5]}
      assert %Backend{device: :gpu, device_id: 0} = rc_t.data

      res_bin_rc =
        Nx.Defn.jit_apply(&TestKernels.rc_binary_return/1, [x],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      assert %Backend{device: :gpu} = res_bin_rc.data
      assert_all_close(res_bin_rc, Nx.tensor([15.0, 18.0, 21.0, 24.0], type: :f32))
      assert_received {:rc_bin_input, rc_bt}
      assert %Backend{device: :gpu, device_id: 0} = rc_bt.data
    end

    test "callback deallocating delivered GPU tensor and donation boundaries never corrupt data" do
      x = Nx.tensor([10.0, 20.0, 30.0, 40.0], type: :f32, backend: {Backend, device: :gpu})
      y = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32, backend: {Backend, device: :gpu})
      x_don = %{x | donatable?: true}
      y_don = %{y | donatable?: true}

      res =
        Nx.Defn.jit_apply(&TestKernels.donation_around_hook/2, [x_don, y_don],
          compiler: DarkFlameMaster,
          device: :gpu,
          hooks: %{
            observe_x: fn t ->
              assert %Backend{device: :gpu} = t.data
              assert_all_close(t, Nx.tensor([10.0, 20.0, 30.0, 40.0], type: :f32))

              # Explicitly deallocate the callback's aliased handle; downstream graph must survive!
              assert :ok = Nx.backend_deallocate(t)
            end
          }
        )

      assert_all_close(res, Nx.tensor([16.0, 27.0, 38.0, 49.0], type: :f32))
      # x was exposed to hook, so caller's handle must remain intact and uncorrupted
      assert_all_close(x, Nx.tensor([10.0, 20.0, 30.0, 40.0], type: :f32))

      # Caller-aliased GPU tensor passed to both args across a hook boundary must not corrupt y
      shared = Nx.tensor([3.0, 4.0, 5.0, 6.0], type: :f32, backend: {Backend, device: :gpu})
      shared_don = %{shared | donatable?: true}

      res_alias =
        Nx.Defn.jit_apply(&TestKernels.aliased_param_across_hook/2, [shared_don, shared_don],
          compiler: DarkFlameMaster,
          device: :gpu,
          hooks: %{mid: fn _t -> :ok end}
        )

      assert_all_close(res_alias, Nx.tensor([7.0, 9.0, 11.0, 13.0], type: :f32))
    end

    test "zero VRAM leaks on io_call and runtime_call exceptions and O(1) VRAM in while loops" do
      # Warm up compiled plans first so embedded/plan allocations are in baseline
      x_warm =
        Nx.tensor(Enum.map(1..4096, &(&1 * 0.01)), type: :f32, backend: {Backend, device: :gpu})

      _ =
        Nx.Defn.jit_apply(&TestKernels.while_with_hook_and_rc/2, [x_warm, Nx.tensor(2)],
          compiler: DarkFlameMaster,
          device: :gpu,
          hooks: %{loop_tap: fn _t -> :ok end}
        )

      _ =
        Nx.Defn.jit_apply(&TestKernels.tap_named_only/1, [x_warm],
          compiler: DarkFlameMaster,
          device: :gpu,
          hooks: %{inspect_mid: fn _t -> :ok end}
        )

      catch_error(
        Nx.Defn.jit_apply(&TestKernels.rc_raises/1, [x_warm],
          compiler: DarkFlameMaster,
          device: :gpu
        )
      )

      flush_messages()
      baseline = gpu_live_bytes()

      # 1. io_call exception must release all owned intermediate GPU buffers
      assert_raise RuntimeError, "boom inside io_call", fn ->
        Nx.Defn.jit_apply(&TestKernels.tap_named_only/1, [x_warm],
          compiler: DarkFlameMaster,
          device: :gpu,
          hooks: %{inspect_mid: fn _t -> raise "boom inside io_call" end}
        )
      end

      assert gpu_live_bytes() == baseline

      # 2. runtime_call exception must release all owned intermediate GPU buffers
      assert_raise RuntimeError, "boom inside runtime_call", fn ->
        Nx.Defn.jit_apply(&TestKernels.rc_raises/1, [x_warm],
          compiler: DarkFlameMaster,
          device: :gpu
        )
      end

      assert gpu_live_bytes() == baseline

      # 3. 25-iteration while loop with hooks + runtime_call must stay O(1) VRAM and leave 0 leaks
      loop_res =
        Nx.Defn.jit_apply(&TestKernels.while_with_hook_and_rc/2, [x_warm, Nx.tensor(25)],
          compiler: DarkFlameMaster,
          device: :gpu,
          hooks: %{
            loop_tap: fn t ->
              assert %Backend{device: :gpu} = t.data
              :ok
            end
          }
        )

      assert_all_close(
        Nx.slice(loop_res, [0], [4]),
        Nx.tensor([37.51, 37.52, 37.53, 37.54], type: :f32),
        atol: 1.0e-3
      )

      assert :ok = Nx.backend_deallocate(loop_res)
      flush_messages()
      # Keep x_warm live across the measurement so baseline includes x_warm (16384 bytes)
      assert gpu_live_bytes() == baseline
      assert :ok = Nx.backend_deallocate(x_warm)
      assert gpu_live_bytes() == baseline - 16_384
    end

    test "cond with GPU-resident io_call and short-circuited runtime_raise on GPU" do
      x = Nx.tensor([1.0, 2.0, 3.0], type: :f32, backend: {Backend, device: :gpu})

      hooks = %{
        then_branch: fn t ->
          assert %Backend{device: :gpu} = t.data
          send(self(), {:gpu_branch, :then, Nx.to_flat_list(t)})
        end,
        else_branch: fn t ->
          assert %Backend{device: :gpu} = t.data
          send(self(), {:gpu_branch, :else, Nx.to_flat_list(t)})
        end
      }

      r_then =
        Nx.Defn.jit_apply(&TestKernels.cond_with_hooks_and_raise/2, [x, Nx.tensor(1)],
          compiler: DarkFlameMaster,
          device: :gpu,
          hooks: hooks
        )

      assert %Backend{device: :gpu} = r_then.data
      assert_all_close(r_then, Nx.tensor([3.0, 5.0, 7.0], type: :f32))
      assert collect_messages() == [{:gpu_branch, :then, [2.0, 4.0, 6.0]}]

      assert_raise RuntimeError, ~r/zero flag forbidden/, fn ->
        Nx.Defn.jit_apply(&TestKernels.cond_with_hooks_and_raise/2, [x, Nx.tensor(0)],
          compiler: DarkFlameMaster,
          device: :gpu,
          hooks: hooks
        )
      end
    end

    test "dynamic shapes and zero-size tensors with hooks and runtime_call on GPU" do
      dyn_fn =
        DarkFlameMaster.compile(
          &TestKernels.rc_device_op/1,
          [DynamicTemplate.new({:n, 2}, :f32)],
          device: :gpu
        )

      a = Nx.tensor([[1.0, 2.0], [3.0, 4.0]], type: :f32, backend: {Backend, device: :gpu})

      b =
        Nx.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
          type: :f32,
          backend: {Backend, device: :gpu}
        )

      r1 = dyn_fn.(a)
      r2 = dyn_fn.(b)
      assert %Backend{device: :gpu} = r1.data
      assert %Backend{device: :gpu} = r2.data
      assert_all_close(r1, Nx.tensor([[11.0, 16.0], [21.0, 26.0]], type: :f32))
      assert_all_close(r2, Nx.tensor([[11.0, 16.0], [21.0, 26.0], [31.0, 36.0]], type: :f32))
      flush_messages()

      empty = Nx.tensor([], type: :f32, backend: {Backend, device: :gpu}) |> Nx.reshape({0, 4})

      r_empty =
        Nx.Defn.jit_apply(&TestKernels.tap_named_only/1, [empty],
          compiler: DarkFlameMaster,
          device: :gpu,
          hooks: %{inspect_mid: fn t -> send(self(), {:gpu_empty, t.shape, t.data}) end}
        )

      assert r_empty.shape == {0, 4}
      assert_received {:gpu_empty, {0, 4}, %Backend{device: :gpu}}
    end

    test "runtime_call bare numbers, Complex, aliased GPU tensor, ordering vs io_call, and cached hooks reuse on GPU" do
      base_bytes = gpu_live_bytes()
      x = Nx.tensor([1.0, 2.0], type: :f32, backend: {Backend, device: :gpu})
      y = Nx.tensor([3.0, 4.0], type: :f32, backend: {Backend, device: :gpu})

      # Bare float, integer, and %Complex{} returned from runtime_call on GPU
      {rf, ri, rc} =
        Nx.Defn.jit_apply(&TestKernels.rc_bare_scalars/1, [x],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      assert %Backend{device: :gpu} = rf.data
      assert %Backend{device: :gpu} = ri.data
      assert %Backend{device: :gpu} = rc.data
      assert_all_close(rf, Nx.tensor([4.0, 5.0], type: :f32))
      assert Nx.to_number(ri) == 7
      cval = Nx.to_number(rc)
      assert_in_delta cval.re, 2.0, 1.0e-5
      assert_in_delta cval.im, -2.0, 1.0e-5
      assert :ok = Nx.backend_deallocate(rf)
      assert :ok = Nx.backend_deallocate(ri)
      assert :ok = Nx.backend_deallocate(rc)
      flush_messages()

      # Returning aliased GPU input tensor from runtime_call stays independent & leak-free
      {z2, y10} =
        Nx.Defn.jit_apply(&TestKernels.rc_aliased_passthrough/1, [x],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      assert %Backend{device: :gpu} = z2.data
      assert %Backend{device: :gpu} = y10.data
      assert_received {:rc_aliased, aliased_gpu}
      assert %Backend{device: :gpu} = aliased_gpu.data
      assert :ok = Nx.backend_deallocate(aliased_gpu)
      assert_all_close(z2, Nx.tensor([4.0, 6.0], type: :f32))
      assert_all_close(y10, Nx.tensor([12.0, 13.0], type: :f32))
      assert :ok = Nx.backend_deallocate(z2)
      assert :ok = Nx.backend_deallocate(y10)

      # Exact relative order: runtime_call before independent io_call on GPU
      {ra, rb} =
        Nx.Defn.jit_apply(&TestKernels.order_rc_then_io/2, [x, y],
          compiler: DarkFlameMaster,
          device: :gpu,
          hooks: %{
            io_second: fn t ->
              assert %Backend{device: :gpu} = t.data
              send(self(), {:order_event, :io_second})
            end
          }
        )

      assert_all_close(ra, Nx.tensor([2.0, 3.0], type: :f32))
      assert_all_close(rb, Nx.tensor([5.0, 6.0], type: :f32))
      assert collect_messages() == [{:order_event, :rc_first}, {:order_event, :io_second}]
      assert :ok = Nx.backend_deallocate(ra)
      assert :ok = Nx.backend_deallocate(rb)

      # Cached segmented GPU plan reuse across swapped :hooks closures (zero recompile)
      f1 = fn t ->
        assert %Backend{device: :gpu} = t.data
        send(self(), {:gpu_cached_hook, :v1, Nx.to_flat_list(t)})
      end

      f2 = fn t ->
        assert %Backend{device: :gpu} = t.data
        send(self(), {:gpu_cached_hook, :v2, Nx.to_flat_list(t)})
      end

      r1 =
        DarkFlameMaster.jit_apply(&TestKernels.tap_named_only/1, [x],
          device: :gpu,
          hooks: %{inspect_mid: f1}
        )

      assert_received {:gpu_cached_hook, :v1, [2.0, 3.0]}
      assert :ok = Nx.backend_deallocate(r1)
      gpu_cache_size = :ets.info(:dfm_compile_cache, :size)

      r2 =
        DarkFlameMaster.jit_apply(&TestKernels.tap_named_only/1, [x],
          device: :gpu,
          hooks: %{inspect_mid: f2}
        )

      assert_received {:gpu_cached_hook, :v2, [2.0, 3.0]}
      refute_received {:gpu_cached_hook, :v1, _}
      assert :ets.info(:dfm_compile_cache, :size) == gpu_cache_size
      assert :ok = Nx.backend_deallocate(r2)

      assert :ok = Nx.backend_deallocate(x)
      assert :ok = Nx.backend_deallocate(y)
      assert gpu_live_bytes() == base_bytes
    end
  end

  ## defn-level custom_grad and differentiable ~MOJO kernel tests (CPU & GPU)

  describe "defn-level custom_grad and differentiable ~MOJO kernels on CPU" do
    test "single, tuple, nested container, stop_grad, nested grad, unused/concrete, and hooks" do
      x = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32)
      y = Nx.tensor([5.0, 6.0, 7.0, 8.0], type: :f32)

      # Single tensor value_and_grad
      {val, gx} =
        Nx.Defn.jit_apply(
          fn a -> value_and_grad(a, &Nx.sum(TestKernels.custom_grad_single(&1))) end,
          [x],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert_all_close(val, Nx.tensor(30.0, type: :f32))
      assert_all_close(gx, Nx.tensor([10.0, 20.0, 30.0, 40.0], type: :f32))

      # Tuple output custom_grad
      {gt_x, gt_y} =
        Nx.Defn.jit_apply(
          fn a, b ->
            grad({a, b}, fn {aa, bb} -> Nx.sum(TestKernels.custom_grad_tuple(aa, bb)) end)
          end,
          [x, y],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      # ga = 2.0, gb = 4.0 -> dx = 2*3 + 4*5 = 26, dy = 2*7 + 4*11 = 58
      assert_all_close(gt_x, Nx.tensor([26.0, 26.0, 26.0, 26.0], type: :f32))
      assert_all_close(gt_y, Nx.tensor([58.0, 58.0, 58.0, 58.0], type: :f32))

      # Nested map + struct container custom_grad
      params = %{
        layer: %ScaledWeight{weight: Nx.tensor([2.0, 3.0], type: :f32), scale: 4.0},
        bias: Nx.tensor([0.5, 1.0], type: :f32)
      }

      inp = Nx.tensor([1.5, 2.5], type: :f32)

      {c_val, c_grads} =
        Nx.Defn.jit_apply(
          fn p, v -> value_and_grad(p, &TestKernels.custom_grad_container_loss(&1, v)) end,
          [params, inp],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      {ref_val, ref_grads} =
        Nx.Defn.jit_apply(
          fn p, v -> value_and_grad(p, &TestKernels.custom_grad_container_loss(&1, v)) end,
          [params, inp],
          compiler: Nx.Defn.Evaluator
        )

      assert_all_close(c_val, ref_val)
      assert_all_close(c_grads.layer.weight, ref_grads.layer.weight)
      assert_all_close(c_grads.bias, ref_grads.bias)

      # stop_grad (single and tuple)
      {sg_x, sg_y} =
        Nx.Defn.jit_apply(
          fn a, b -> grad({a, b}, fn {aa, bb} -> TestKernels.stop_grad_expr(aa, bb) end) end,
          [x, y],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      # d/dx = 2*x (stop_grad blocks 5*y), d/dy = 5*x
      assert_all_close(sg_x, Nx.multiply(x, 2.0))
      assert_all_close(sg_y, Nx.multiply(x, 5.0))

      {sgt_x, sgt_y} =
        Nx.Defn.jit_apply(
          fn a, b ->
            grad({a, b}, fn {aa, bb} -> TestKernels.stop_grad_tuple_expr(aa, bb) end)
          end,
          [x, y],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert_all_close(sgt_x, Nx.multiply(y, 4.0))
      assert_all_close(sgt_y, Nx.multiply(x, 3.0))

      # Higher-order nested custom_grad (2nd derivative = 6 * x)
      d2x =
        Nx.Defn.jit_apply(&TestKernels.nested_custom_grad_second/1, [x],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert_all_close(d2x, Nx.multiply(x, 6.0))

      # Unused input + concrete constant inside custom_grad
      {gu_x, gu_unused} =
        Nx.Defn.jit_apply(
          fn a, u ->
            grad({a, u}, fn {aa, uu} ->
              TestKernels.custom_grad_with_unused_and_concrete(aa, uu)
            end)
          end,
          [x, y],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert_all_close(gu_x, Nx.tensor([2.0, 4.0, 6.0, 8.0], type: :f32))
      assert_all_close(gu_unused, Nx.tensor([0.0, 0.0, 0.0, 0.0], type: :f32))

      # Concrete non-Expr tensor wrapped directly by custom_grad
      concrete_const = Nx.tensor([1.0, 2.0], type: :f32)

      {cv, cg} =
        Nx.Defn.jit_apply(
          fn a ->
            value_and_grad(a, fn aa ->
              Nx.sum(
                Nx.Defn.Kernel.custom_grad(concrete_const, [aa], fn g ->
                  [Nx.multiply(g, 9.0)]
                end)
              )
            end)
          end,
          [Nx.tensor([3.0, 4.0], type: :f32)],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert_all_close(cv, Nx.tensor(3.0, type: :f32))
      assert_all_close(cg, Nx.tensor([9.0, 9.0], type: :f32))

      # custom_grad combined with io_call hooks in both forward & backward passes
      {hv, hg} =
        Nx.Defn.jit_apply(
          fn a -> value_and_grad(a, &TestKernels.custom_grad_with_hooks/1) end,
          [x],
          compiler: DarkFlameMaster,
          device: :cpu,
          hooks: %{
            fwd_in: fn t -> send(self(), {:cg_hook, :fwd_in, Nx.to_flat_list(t)}) end,
            fwd_out: fn t -> send(self(), {:cg_hook, :fwd_out, Nx.to_flat_list(t)}) end,
            bwd_g: fn t -> send(self(), {:cg_hook, :bwd_g, Nx.to_flat_list(t)}) end
          }
        )

      assert_all_close(hv, Nx.tensor(30.0, type: :f32))
      assert_all_close(hg, Nx.tensor([4.0, 8.0, 12.0, 16.0], type: :f32))
      hook_tags = collect_messages() |> Enum.map(&elem(&1, 1))
      assert :fwd_in in hook_tags
      assert :fwd_out in hook_tags
      assert :bwd_g in hook_tags
    end

    test "differentiable ~MOJO kernels via custom_grad/3 and :custom_grad with dynamic shapes on CPU" do
      x = Nx.tensor([1.0, -2.0, 3.0, 0.5], type: :f32)

      # Wrapping mojo_kernel inside Nx.Defn.Kernel.custom_grad/3 (with in_place: true on fwd)
      {val, gx} =
        Nx.Defn.jit_apply(&TestKernels.value_and_grad_mojo_cube/1, [x],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      # sum(x^3) = 1 - 8 + 27 + 0.125 = 20.125; d/dx = 3 * x^2 = [3, 12, 27, 0.75]
      assert_all_close(val, Nx.tensor(20.125, type: :f32))
      assert_all_close(gx, Nx.tensor([3.0, 12.0, 27.0, 0.75], type: :f32))

      # Dynamic shape compile + jit for ~MOJO custom_grad
      dyn_vg =
        DarkFlameMaster.compile(
          &TestKernels.value_and_grad_mojo_cube/1,
          [DynamicTemplate.new({:n}, :f32)],
          device: :cpu
        )

      {v1, g1} = dyn_vg.(Nx.tensor([2.0, 3.0], type: :f32))
      {v2, g2} = dyn_vg.(Nx.tensor([1.0, 2.0, 3.0, 4.0, 5.0], type: :f32))
      assert_all_close(v1, Nx.tensor(35.0, type: :f32))
      assert_all_close(g1, Nx.tensor([12.0, 27.0], type: :f32))
      assert_all_close(v2, Nx.tensor(225.0, type: :f32))
      assert_all_close(g2, Nx.tensor([3.0, 12.0, 27.0, 48.0, 75.0], type: :f32))
    end
  end

  describe "defn-level custom_grad and differentiable ~MOJO kernels on GPU" do
    @describetag :gpu

    test "custom_grad, nested grad, containers, hooks, and ~MOJO in_place donation safety on GPU" do
      # in_place: true on mojo_cube_fwd MUST NOT donate x when mojo_cube_bwd reads x!
      x = Nx.tensor([1.0, -2.0, 3.0, 4.0], type: :f32, backend: {Backend, device: :gpu})
      x_don = %{x | donatable?: true}

      {val, gx} =
        Nx.Defn.jit_apply(&TestKernels.value_and_grad_mojo_cube/1, [x_don],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      assert %Backend{device: :gpu} = val.data
      assert %Backend{device: :gpu} = gx.data
      # sum(1 - 8 + 27 + 64) = 84; 3*x^2 = [3, 12, 27, 48]
      assert_all_close(val, Nx.tensor(84.0, type: :f32))
      assert_all_close(gx, Nx.tensor([3.0, 12.0, 27.0, 48.0], type: :f32))
      # x was NOT donated (still valid and unchanged because backward needed it)
      assert_all_close(x, Nx.tensor([1.0, -2.0, 3.0, 4.0], type: :f32))

      # When backward does NOT read x (mojo_scale_inplace_opt_grad), donatable?: true works cleanly
      x2 = Nx.tensor([2.0, 3.0, 4.0, 5.0], type: :f32, backend: {Backend, device: :gpu})
      x2_don = %{x2 | donatable?: true}

      {sval, sgx} =
        Nx.Defn.jit_apply(&TestKernels.value_and_grad_mojo_scale/1, [x2_don],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      assert_all_close(sval, Nx.tensor(70.0, type: :f32))
      assert_all_close(sgx, Nx.tensor([5.0, 5.0, 5.0, 5.0], type: :f32))

      # Nested 2nd-order custom_grad + dynamic shapes on GPU
      dyn_d2 =
        DarkFlameMaster.compile(
          &TestKernels.nested_custom_grad_second/1,
          [DynamicTemplate.new({:n}, :f32)],
          device: :gpu
        )

      d2_res = dyn_d2.(Nx.tensor([1.0, 2.0, 3.0], type: :f32, backend: {Backend, device: :gpu}))
      assert %Backend{device: :gpu} = d2_res.data
      assert_all_close(d2_res, Nx.tensor([6.0, 12.0, 18.0], type: :f32))

      # custom_grad combined with GPU-resident io_call hooks
      {hv, hg} =
        Nx.Defn.jit_apply(
          fn a -> value_and_grad(a, &TestKernels.custom_grad_with_hooks/1) end,
          [x],
          compiler: DarkFlameMaster,
          device: :gpu,
          hooks: %{
            fwd_in: fn t ->
              assert %Backend{device: :gpu} = t.data
              send(self(), {:gpu_cg, :fwd_in})
            end,
            fwd_out: fn t ->
              assert %Backend{device: :gpu} = t.data
              send(self(), {:gpu_cg, :fwd_out})
            end,
            bwd_g: fn t ->
              assert %Backend{device: :gpu} = t.data
              send(self(), {:gpu_cg, :bwd_g})
            end
          }
        )

      assert_all_close(hv, Nx.tensor(30.0, type: :f32))
      assert_all_close(hg, Nx.tensor([4.0, -8.0, 12.0, 16.0], type: :f32))
      tags = collect_messages() |> Enum.map(&elem(&1, 1))
      assert :fwd_in in tags and :fwd_out in tags and :bwd_g in tags
    end
  end
end
