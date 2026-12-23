defmodule DarkFlameMaster.CustomKernelBuiltinTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.{
    Backend,
    Codegen,
    Donation,
    Dynamic,
    GPU,
    Graph,
    Metal4Plan
  }

  alias DarkFlameMaster.CustomKernel.Builtin
  alias DarkFlameMaster.Dynamic.Metal4, as: DynamicMetal4

  def runtime_call_meta_add(x, opts) do
    meta = Keyword.fetch!(opts, :meta)
    delta = Map.fetch!(meta, :group_id) * 3.0 + Map.fetch!(meta, :io_ref) * 0.25
    Nx.with_default_backend(Nx.BinaryBackend, fn -> Nx.add(x, delta) end)
  end

  def runtime_call_bitstring_add(x, opts) do
    bits = Keyword.fetch!(opts, :sub_bits)
    expected_bits = Keyword.fetch!(opts, :expected_bit_size)
    expected_sha = Keyword.fetch!(opts, :expected_prefix_sha)
    expected_tail = Keyword.fetch!(opts, :expected_tail_bits)

    unless is_bitstring(bits) and not is_binary(bits) and bit_size(bits) == expected_bits do
      raise ArgumentError, "unexpected sub-bitstring in rc_opts: bit_size=#{bit_size(bits)}"
    end

    n_bytes = div(bit_size(bits), 8)
    rem_bits = rem(bit_size(bits), 8)
    <<prefix::binary-size(^n_bytes), tail::unsigned-integer-size(^rem_bits)>> = bits

    unless :crypto.hash(:sha256, prefix) == expected_sha and tail == expected_tail do
      raise ArgumentError, "corrupted sub-bitstring contents in rc_opts"
    end

    Nx.with_default_backend(Nx.BinaryBackend, fn -> Nx.add(x, 1.5) end)
  end

  @k_copy_bytes 69
  @k_elem_binary_f32_inplace 87
  @flag_skip_if_same_buf 1
  @no_inplace 0xFFFF
  @no_alias 0xFF

  defp metal4_enabled? do
    _ = GPU.context()
    info = GPU.metal4_bridge_info()

    if System.get_env("DFM_REQUIRE_METAL4") == "1" do
      assert info.compiled == true and info.available == true and info.enabled == true
      assert info.context_ready == true
      true
    else
      info.compiled == true and info.available == true and info.enabled == true and
        info.context_ready == true
    end
  end

  defp shader_validation_enabled? do
    System.get_env("MTL_SHADER_VALIDATION") == "1"
  end

  defp host_list(t) do
    t
    |> Nx.backend_transfer(Nx.BinaryBackend)
    |> Nx.to_flat_list()
  end

  defp assert_close_lists(actual, expected, tol \\ 1.0e-4) do
    assert length(actual) == length(expected)

    Enum.zip(actual, expected)
    |> Enum.each(fn {a, b} ->
      assert_in_delta a, b, tol
    end)
  end

  defp decode_plan_cmds(bin) do
    <<_magic::unsigned-little-32, _abi::unsigned-little-16, _flags::unsigned-little-16,
      ncmd::unsigned-little-32, _rsv::unsigned-little-32, _scr::unsigned-little-64, rest::binary>> =
      bin

    for <<cmd::binary-size(504) <- rest>> do
      <<kid::unsigned-little-16, kid_inpl::unsigned-little-16, nargs::unsigned-8,
        plen::unsigned-8, alias_a::unsigned-8, alias_b::unsigned-8, cmd_flags::unsigned-little-32,
        _reserved::unsigned-little-32, _grid::binary-size(12), _tg::binary-size(12),
        args::binary-size(336), _params::binary-size(128)>> = cmd

      parsed_args =
        for <<space::unsigned-8, flags::unsigned-8, slot::unsigned-little-16,
              _pad::unsigned-little-32, off::unsigned-little-64,
              len::unsigned-little-64 <- binary_part(args, 0, nargs * 24)>> do
          %{space: space, flags: flags, slot: slot, offset: off, length: len}
        end

      %{
        kernel_id: kid,
        kernel_inplace: kid_inpl,
        nargs: nargs,
        params_len: plen,
        alias_a: alias_a,
        alias_b: alias_b,
        cmd_flags: cmd_flags,
        args: parsed_args
      }
    end
    |> then(fn cmds ->
      assert length(cmds) == ncmd
      cmds
    end)
  end

  describe "Builtin validation and IR lowering" do
    test "rejects missing fallback, wrong fallback arity, non-static attrs, and bad in_place" do
      s0 = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32, backend: Nx.BinaryBackend)
      d0 = Nx.tensor([0.5, 0.5, 0.5, 0.5], type: :f32, backend: Nx.BinaryBackend)
      tmpl = Nx.to_template(s0)

      assert_raise ArgumentError, ~r/requires a :fallback function of arity 2/, fn ->
        Builtin.invoke(:sample_builtin, [s0, d0], tmpl, %{}, [])
      end

      assert_raise ArgumentError, ~r/requires a :fallback function of arity 2/, fn ->
        Builtin.invoke(:sample_builtin, [s0, d0], tmpl, %{}, fallback: fn a -> a end)
      end

      assert_raise ArgumentError, ~r/plain shape-independent values/, fn ->
        Builtin.invoke(:sample_builtin, [s0, d0], tmpl, %{bad: s0}, fallback: &Nx.add/2)
      end

      assert_raise ArgumentError, ~r/plain shape-independent values/, fn ->
        Builtin.invoke(:sample_builtin, [s0, d0], tmpl, %{bad: fn x -> x end},
          fallback: &Nx.add/2
        )
      end

      assert_raise ArgumentError, ~r/matching shape and type/, fn ->
        wrong_tmpl = Nx.template({4}, :f16)

        Builtin.invoke(:sample_builtin, [s0, d0], wrong_tmpl, %{},
          fallback: fn a, b -> Nx.as_type(Nx.add(a, b), :f16) end,
          in_place: [{0, 0, :strict}]
        )
      end

      assert_raise ArgumentError, ~r/incompatible with output template/, fn ->
        Builtin.invoke(:sample_builtin, [s0, d0], Nx.template({2}, :f32), %{},
          fallback: &Nx.add/2
        )
      end
    end

    test "preserves builtin stage on GPU, grants multi-state donation, and inlines on CPU or inline_builtins: true" do
      fun = fn s0, s1, d0, d1 ->
        Builtin.inplace_elem_binary_group([s0, s1], [d0, d1], ops: [:add, :multiply])
      end

      t = Nx.template({16}, :f32)
      td = Nx.donatable(t)
      {gpu_graph, _} = Dynamic.build_graph(fun, [td, td, t, t], device: :gpu)

      assert Graph.has_builtin_custom_kernels?(gpu_graph)
      assert Donation.plan(gpu_graph) == [0, 1]

      # Donation must refuse an aliased state input (s0 also used as rhs0)
      aliased_fun = fn s0, s1, d1 ->
        Builtin.inplace_elem_binary_group([s0, s1], [s0, d1], ops: [:add, :multiply])
      end

      {aliased_graph, _} = Dynamic.build_graph(aliased_fun, [td, td, t], device: :gpu)
      assert Donation.plan(aliased_graph) == [-1, 1]

      # CPU target inlines the fallback automatically
      {cpu_graph, _} = Dynamic.build_graph(fun, [t, t, t, t], device: :cpu)
      refute Graph.has_builtin_custom_kernels?(cpu_graph)

      # Explicit inline_builtins: true on GPU inlines the fallback
      expr = Nx.Defn.debug_expr_apply(fun, [t, t, t, t])
      inlined_gpu = Graph.from_expr(expr, device: :gpu, inline_builtins: true)
      refute Graph.has_builtin_custom_kernels?(inlined_gpu)

      # Raw un-inlined builtin graph must be rejected by Mojo GPU codegen
      assert_raise ArgumentError, ~r/re-lower with inline_builtins: true/, fn ->
        Codegen.generate(gpu_graph, device: :gpu)
      end

      # DarkFlameMaster.to_mojo/3 inlines builtins automatically for GPU Mojo inspection
      mojo_src = DarkFlameMaster.to_mojo(fun, [t, t, t, t], device: :gpu)
      assert is_binary(mojo_src) and byte_size(mojo_src) > 0

      # Cache key must distinguish inline_builtins: true vs false
      opt_default = Dynamic.normalize_opts!(device: :gpu)
      opt_inlined = Keyword.put(opt_default, :inline_builtins, true)

      assert Dynamic.Opts.cache_opts_key(opt_default) !=
               Dynamic.Opts.cache_opts_key(opt_inlined)

      # 1-element multi-rank RHS ({1, 1} with {2}) must work in fallback without shape error
      s_vec = Nx.tensor([3.0, 5.0], type: :f32, backend: Nx.BinaryBackend)
      r_1x1 = Nx.tensor([[2.0]], type: :f32, backend: Nx.BinaryBackend)
      multi_rank_out = Builtin.inplace_elem_binary_group([s_vec], [r_1x1], op: :add)
      assert_close_lists(host_list(multi_rank_out), [5.0, 7.0])

      cpu_mr =
        DarkFlameMaster.compile(
          fn s, r -> Builtin.inplace_elem_binary_group([s], [r], op: :add) end,
          [Nx.template({2}, :f32), Nx.template({1, 1}, :f32)],
          device: :cpu
        )

      assert_close_lists(host_list(cpu_mr.(s_vec, r_1x1)), [5.0, 7.0])
    end

    test "Metal4Plan emits COPY_BYTES SKIP_IF_SAME_BUF + RW OUT bindings and declines unknown builtins" do
      fun = fn s0, s1, d0, d1 ->
        Builtin.inplace_elem_binary_group([s0, s1], [d0, d1], ops: [:add, :subtract])
      end

      t = Nx.template({16}, :f32)
      {gpu_graph, _} = Dynamic.build_graph(fun, [t, t, t, t], device: :gpu)

      {:ok, m4_plan} = Metal4Plan.compile(gpu_graph)
      {:ok, bin, scratch_bytes} = Metal4Plan.encode(m4_plan, {})
      assert scratch_bytes == 0

      cmds = decode_plan_cmds(bin)
      assert length(cmds) == 4

      [copy0, copy1, upd0, upd1] = cmds

      for {copy, slot} <- [{copy0, 0}, {copy1, 1}] do
        assert copy.kernel_id == @k_copy_bytes
        assert copy.kernel_inplace == @no_inplace
        assert copy.alias_a == 0
        assert copy.alias_b == 1
        assert copy.cmd_flags == @flag_skip_if_same_buf

        assert [%{space: 1, flags: 1, slot: ^slot}, %{space: 2, flags: 2, slot: ^slot}] =
                 copy.args
      end

      for {upd, rhs_slot, out_slot} <- [{upd0, 2, 0}, {upd1, 3, 1}] do
        assert upd.kernel_id == @k_elem_binary_f32_inplace
        assert upd.kernel_inplace == @no_inplace
        assert upd.alias_a == @no_alias
        assert upd.alias_b == @no_alias
        assert upd.cmd_flags == 0

        assert [
                 %{space: 0, flags: 1, slot: 0, length: 0, offset: 0},
                 %{space: 1, flags: 1, slot: ^rhs_slot},
                 %{space: 2, flags: 3, slot: ^out_slot}
               ] = upd.args
      end

      # Unregistered builtin kind returns :unsupported cleanly (triggering Mojo re-lower fallback)
      unknown_fun = fn a, b ->
        Builtin.invoke(
          :unregistered_test_builtin,
          [a, b],
          Nx.to_template(a),
          %{scale: 2},
          fallback: fn x, y -> Nx.add(Nx.multiply(x, 2.0), y) end,
          in_place: [{0, 0, :strict}]
        )
      end

      {unk_graph, _} = Dynamic.build_graph(unknown_fun, [Nx.donatable(t), t], device: :gpu)
      assert Graph.has_builtin_custom_kernels?(unk_graph)
      assert Donation.plan(unk_graph) == [0]
      assert Metal4Plan.compile(unk_graph, gpu_jit: false) == :unsupported
    end

    test "dynamic unification enforces invariant builtin attrs and accepts shape-independent attrs" do
      bad_fun = fn s0, d0 ->
        {n} = s0.shape

        Builtin.invoke(
          :shape_varying_attr_builtin,
          [s0, d0],
          Nx.to_template(s0),
          %{captured_n: n},
          fallback: &Nx.add/2,
          in_place: [{0, 0, :strict}]
        )
      end

      dyn_t = DarkFlameMaster.dyn({:n}, :f32)

      assert_raise ArgumentError,
                   ~r/builtin custom kernel kind or static attributes varied/,
                   fn ->
                     Dynamic.build_graph(bad_fun, [dyn_t, dyn_t], device: :gpu)
                   end

      good_fun = fn s0, s1, d0, d1 ->
        Builtin.inplace_elem_binary_group([s0, s1], [d0, d1], ops: [:add, :multiply])
      end

      dyn_td = DarkFlameMaster.dyn({:n}, :f32, donatable?: true)

      {dyn_graph, _schema} =
        Dynamic.build_graph(good_fun, [dyn_td, dyn_td, dyn_t, dyn_t], device: :gpu)

      assert Graph.has_builtin_custom_kernels?(dyn_graph)
      assert Donation.plan(dyn_graph) == [0, 1]
      assert {:ok, %Metal4Plan{}} = Metal4Plan.compile(dyn_graph)
    end
  end

  describe "Nx.BinaryBackend and CPU fallback execution" do
    test "executes multi-state and unregistered builtins via Nx.BinaryBackend, compiled CPU, and eager CPU" do
      s0 = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32, backend: Nx.BinaryBackend)
      s1 = Nx.tensor([10.0, 20.0, 30.0, 40.0], type: :f32, backend: Nx.BinaryBackend)
      d0 = Nx.tensor([0.5, -1.0, 2.5, 4.0], type: :f32, backend: Nx.BinaryBackend)
      d1 = Nx.tensor([2.0, 0.5, -1.0, 0.25], type: :f32, backend: Nx.BinaryBackend)

      fun = fn a0, a1, b0, b1 ->
        Builtin.inplace_elem_binary_group([a0, a1], [b0, b1], ops: [:add, :multiply])
      end

      {bin_o0, bin_o1} = fun.(s0, s1, d0, d1)
      assert_close_lists(host_list(bin_o0), [1.5, 1.0, 5.5, 8.0])
      assert_close_lists(host_list(bin_o1), [20.0, 10.0, -30.0, 10.0])

      # Compiled CPU (inlines fallback automatically)
      t = Nx.template({4}, :f32)
      cpu_fn = DarkFlameMaster.compile(fun, [t, t, t, t], device: :cpu)
      {cpu_o0, cpu_o1} = cpu_fn.(s0, s1, d0, d1)
      assert_close_lists(host_list(cpu_o0), host_list(bin_o0))
      assert_close_lists(host_list(cpu_o1), host_list(bin_o1))

      # Eager DarkFlameMaster.Backend CPU
      cpu_s0 = Nx.backend_transfer(s0, {Backend, device: :cpu})
      cpu_s1 = Nx.backend_transfer(s1, {Backend, device: :cpu})
      cpu_d0 = Nx.backend_transfer(d0, {Backend, device: :cpu})
      cpu_d1 = Nx.backend_transfer(d1, {Backend, device: :cpu})
      {eager_o0, eager_o1} = fun.(cpu_s0, cpu_s1, cpu_d0, cpu_d1)
      assert_close_lists(host_list(eager_o0), host_list(bin_o0))
      assert_close_lists(host_list(eager_o1), host_list(bin_o1))

      # Unregistered builtin runs cleanly on Nx.BinaryBackend and compiled CPU
      unk_fun = fn a, b ->
        Builtin.invoke(
          :unregistered_cpu_test_builtin,
          [a, b],
          Nx.to_template(a),
          %{gain: 3},
          fallback: fn x, y -> Nx.subtract(Nx.multiply(x, 3.0), y) end,
          in_place: [{0, 0, :strict}]
        )
      end

      bin_u = unk_fun.(s0, d0)
      cpu_u = DarkFlameMaster.compile(unk_fun, [t, t], device: :cpu).(s0, d0)
      assert_close_lists(host_list(cpu_u), host_list(bin_u))
      assert_close_lists(host_list(cpu_u), [2.5, 7.0, 6.5, 8.0])
    end
  end

  describe "GPU execution (Metal 4 multi-state donation and Mojo fallback)" do
    @tag :gpu
    test "Metal 4 multi-state donation skips COPY_BYTES when donated and copies safely when refused" do
      if metal4_enabled?() do
        fun = fn s0, s1, d0, d1 ->
          Builtin.inplace_elem_binary_group([s0, s1], [d0, d1], ops: [:add, :multiply])
        end

        n = 64
        t = Nx.template({n}, :f32)
        td = Nx.donatable(t)
        compiled = DarkFlameMaster.compile(fun, [td, td, t, t], device: :gpu, metal4_native: true)

        s0_host = Nx.iota({n}, type: :f32, backend: Nx.BinaryBackend) |> Nx.add(1.0)

        s1_host =
          Nx.iota({n}, type: :f32, backend: Nx.BinaryBackend) |> Nx.multiply(0.5) |> Nx.add(2.0)

        d0_host = Nx.iota({n}, type: :f32, backend: Nx.BinaryBackend) |> Nx.multiply(0.25)
        d1_host = Nx.broadcast(Nx.tensor(1.5, type: :f32, backend: Nx.BinaryBackend), {n})

        {ref0, ref1} = fun.(s0_host, s1_host, d0_host, d1_host)
        ref0_list = host_list(ref0)
        ref1_list = host_list(ref1)

        to_gpu = fn h ->
          Nx.backend_transfer(h, {Backend, device: :gpu})
        end

        # 1. Both states uniquely owned & donated -> 0 COPY_BYTES executed (2 dispatches), 0 allocations
        g_s0 = to_gpu.(s0_host)
        g_s1 = to_gpu.(s1_host)
        g_d0 = to_gpu.(d0_host)
        g_d1 = to_gpu.(d1_host)

        info0 = GPU.metal4_bridge_info()
        {:ok, mem0} = GPU.memory_info()
        {o0, o1} = compiled.(Nx.donatable(g_s0), Nx.donatable(g_s1), g_d0, g_d1)
        info1 = GPU.metal4_bridge_info()
        {:ok, mem1} = GPU.memory_info()

        assert info1.dispatch_count - info0.dispatch_count == 2
        assert mem1.alloc_seq - mem0.alloc_seq == 0
        assert_close_lists(host_list(o0), ref0_list)
        assert_close_lists(host_list(o1), ref1_list)

        # 2. State 0 donated, state 1 shared via live zero-copy alias (refcount == 2 -> runtime refusal)
        #    -> 1 COPY_BYTES ran (3 dispatches), shared state 1 and its live alias remain untouched
        g_s0_b = to_gpu.(s0_host)
        g_s1_shared = to_gpu.(s1_host)
        g_s1_alias = Nx.reshape(g_s1_shared, {1, n})

        info2 = GPU.metal4_bridge_info()
        {o0_b, o1_b} = compiled.(Nx.donatable(g_s0_b), Nx.donatable(g_s1_shared), g_d0, g_d1)
        info3 = GPU.metal4_bridge_info()

        assert info3.dispatch_count - info2.dispatch_count == 3
        assert_close_lists(host_list(o0_b), ref0_list)
        assert_close_lists(host_list(o1_b), ref1_list)
        assert_close_lists(host_list(g_s1_shared), host_list(s1_host))
        assert_close_lists(host_list(g_s1_alias), host_list(s1_host))

        # 3. Both states shared via live zero-copy aliases (both refused at runtime)
        #    -> 2 COPY_BYTES ran (4 dispatches), both shared inputs and aliases remain untouched
        g_s0_shared = to_gpu.(s0_host)
        g_s0_alias = Nx.reshape(g_s0_shared, {1, n})
        g_s1_shared2 = to_gpu.(s1_host)
        g_s1_alias2 = Nx.reshape(g_s1_shared2, {1, n})

        info4 = GPU.metal4_bridge_info()

        {o0_c, o1_c} =
          compiled.(Nx.donatable(g_s0_shared), Nx.donatable(g_s1_shared2), g_d0, g_d1)

        info5 = GPU.metal4_bridge_info()

        assert info5.dispatch_count - info4.dispatch_count == 4
        assert_close_lists(host_list(o0_c), ref0_list)
        assert_close_lists(host_list(o1_c), ref1_list)
        assert_close_lists(host_list(g_s0_shared), host_list(s0_host))
        assert_close_lists(host_list(g_s0_alias), host_list(s0_host))
        assert_close_lists(host_list(g_s1_shared2), host_list(s1_host))
        assert_close_lists(host_list(g_s1_alias2), host_list(s1_host))

        # 4. Compiled with non-donatable templates -> 4 dispatches, both inputs untouched
        non_don_compiled =
          DarkFlameMaster.compile(fun, [t, t, t, t], device: :gpu, metal4_native: true)

        g_s0_nd = to_gpu.(s0_host)
        g_s1_nd = to_gpu.(s1_host)

        info6 = GPU.metal4_bridge_info()
        {o0_d, o1_d} = non_don_compiled.(g_s0_nd, g_s1_nd, g_d0, g_d1)
        info7 = GPU.metal4_bridge_info()

        assert info7.dispatch_count - info6.dispatch_count == 4
        assert_close_lists(host_list(o0_d), ref0_list)
        assert_close_lists(host_list(o1_d), ref1_list)
        assert_close_lists(host_list(g_s0_nd), host_list(s0_host))
        assert_close_lists(host_list(g_s1_nd), host_list(s1_host))
      end
    end

    @tag :gpu
    test "Metal 4 handles mixed-dtype states, scratch intermediates, dynamic shapes, and eager Backend.block" do
      if metal4_enabled?() do
        # Mixed shapes + dtypes + scalar rhs
        mixed_fun = fn s0, s1, d0, d1 ->
          Builtin.inplace_elem_binary_group([s0, s1], [d0, d1], ops: [:add, :multiply])
        end

        s0_h = Nx.iota({16}, type: :f32, backend: Nx.BinaryBackend) |> Nx.add(1.0)

        s1_h =
          Nx.iota({4, 8}, type: :bf16, backend: Nx.BinaryBackend)
          |> Nx.multiply(Nx.tensor(0.25, type: :bf16, backend: Nx.BinaryBackend))

        d0_h = Nx.tensor(2.5, type: :f32, backend: Nx.BinaryBackend)
        d1_h = Nx.broadcast(Nx.tensor(2.0, type: :bf16, backend: Nx.BinaryBackend), {4, 8})
        {ref0, ref1} = mixed_fun.(s0_h, s1_h, d0_h, d1_h)

        compiled_mixed =
          DarkFlameMaster.compile(
            mixed_fun,
            [
              Nx.donatable(Nx.template({16}, :f32)),
              Nx.donatable(Nx.template({4, 8}, :bf16)),
              Nx.template({}, :f32),
              Nx.template({4, 8}, :bf16)
            ],
            device: :gpu,
            metal4_native: true
          )

        {m0, m1} =
          compiled_mixed.(
            Nx.donatable(Nx.backend_transfer(s0_h, {Backend, device: :gpu})),
            Nx.donatable(Nx.backend_transfer(s1_h, {Backend, device: :gpu})),
            Nx.backend_transfer(d0_h, {Backend, device: :gpu}),
            Nx.backend_transfer(d1_h, {Backend, device: :gpu})
          )

        assert_close_lists(host_list(m0), host_list(ref0), 1.0e-4)
        assert_close_lists(host_list(m1), host_list(ref1), 1.0e-2)

        # Intermediate scratch states inside a larger Metal 4 graph
        mid_fun = fn x0, x1, d0, d1 ->
          {u0, u1} =
            Builtin.inplace_elem_binary_group([Nx.add(x0, 1.0), Nx.multiply(x1, 2.0)], [d0, d1],
              ops: [:add, :subtract]
            )

          Nx.add(u0, u1)
        end

        t16 = Nx.template({16}, :f32)

        compiled_mid =
          DarkFlameMaster.compile(mid_fun, [t16, t16, t16, t16],
            device: :gpu,
            metal4_native: true
          )

        x0_h = Nx.iota({16}, type: :f32, backend: Nx.BinaryBackend)
        x1_h = Nx.iota({16}, type: :f32, backend: Nx.BinaryBackend) |> Nx.add(3.0)
        v0_h = Nx.broadcast(Nx.tensor(0.5, type: :f32, backend: Nx.BinaryBackend), {16})
        v1_h = Nx.broadcast(Nx.tensor(1.5, type: :f32, backend: Nx.BinaryBackend), {16})
        mid_ref = mid_fun.(x0_h, x1_h, v0_h, v1_h)

        mid_out =
          compiled_mid.(
            Nx.backend_transfer(x0_h, {Backend, device: :gpu}),
            Nx.backend_transfer(x1_h, {Backend, device: :gpu}),
            Nx.backend_transfer(v0_h, {Backend, device: :gpu}),
            Nx.backend_transfer(v1_h, {Backend, device: :gpu})
          )

        assert_close_lists(host_list(mid_out), host_list(mid_ref))

        # Dynamic shape unification on Metal 4
        dyn_jit =
          DarkFlameMaster.jit(
            fn a0, a1, b0, b1 ->
              Builtin.inplace_elem_binary_group([a0, a1], [b0, b1], ops: [:add, :multiply])
            end,
            device: :gpu,
            metal4_native: true,
            dynamic: [{0, 0, :n}, {1, 0, :n}, {2, 0, :n}, {3, 0, :n}]
          )

        for len <- [8, 32] do
          a0 = Nx.iota({len}, type: :f32, backend: Nx.BinaryBackend) |> Nx.add(1.0)
          a1 = Nx.iota({len}, type: :f32, backend: Nx.BinaryBackend) |> Nx.add(2.0)
          b0 = Nx.broadcast(Nx.tensor(3.0, type: :f32, backend: Nx.BinaryBackend), {len})
          b1 = Nx.broadcast(Nx.tensor(0.5, type: :f32, backend: Nx.BinaryBackend), {len})
          {r0, r1} = Builtin.inplace_elem_binary_group([a0, a1], [b0, b1], ops: [:add, :multiply])

          info_a = GPU.metal4_bridge_info()

          {go0, go1} =
            dyn_jit.(
              %{Nx.backend_transfer(a0, {Backend, device: :gpu}) | donatable?: true},
              %{Nx.backend_transfer(a1, {Backend, device: :gpu}) | donatable?: true},
              Nx.backend_transfer(b0, {Backend, device: :gpu}),
              Nx.backend_transfer(b1, {Backend, device: :gpu})
            )

          info_b = GPU.metal4_bridge_info()
          assert info_b.dispatch_count - info_a.dispatch_count == 2
          assert_close_lists(host_list(go0), host_list(r0))
          assert_close_lists(host_list(go1), host_list(r1))
        end

        # Eager Backend.block on GPU with donation: verify zero new GPU output allocation & pointer reuse
        eg_s0 = %{Nx.backend_transfer(x0_h, {Backend, device: :gpu}) | donatable?: true}
        eg_s1 = %{Nx.backend_transfer(x1_h, {Backend, device: :gpu}) | donatable?: true}
        eg_d0 = Nx.backend_transfer(v0_h, {Backend, device: :gpu})
        eg_d1 = Nx.backend_transfer(v1_h, {Backend, device: :gpu})
        {:ok, eg_s0_addr, _} = GPU.to_pointer(eg_s0.data.ref, sync: false)
        {:ok, eg_s1_addr, _} = GPU.to_pointer(eg_s1.data.ref, sync: false)
        :ok = GPU.sync()
        {:ok, mem_eg0} = GPU.memory_info()
        info_eg0 = GPU.metal4_bridge_info()

        {eg_o0, eg_o1} =
          Builtin.inplace_elem_binary_group([eg_s0, eg_s1], [eg_d0, eg_d1],
            ops: [:add, :multiply]
          )

        :ok = GPU.sync()
        {:ok, mem_eg1} = GPU.memory_info()
        info_eg1 = GPU.metal4_bridge_info()
        {:ok, eg_o0_addr, _} = GPU.to_pointer(eg_o0.data.ref, sync: false)
        {:ok, eg_o1_addr, _} = GPU.to_pointer(eg_o1.data.ref, sync: false)

        assert info_eg1.dispatch_count - info_eg0.dispatch_count == 2
        assert mem_eg1.alloc_seq == mem_eg0.alloc_seq
        assert eg_o0_addr == eg_s0_addr
        assert eg_o1_addr == eg_s1_addr

        {eg_r0, eg_r1} =
          Builtin.inplace_elem_binary_group([x0_h, x1_h], [v0_h, v1_h], ops: [:add, :multiply])

        assert_close_lists(host_list(eg_o0), host_list(eg_r0))
        assert_close_lists(host_list(eg_o1), host_list(eg_r1))

        # Non-strict Metal 4 plan stores pure-data inlined fallback graph (zero closures)
        # and strips already-uploaded embedded closure weights from fb_blob.
        embedded_w = Nx.iota({16}, type: :f32, backend: Nx.BinaryBackend) |> Nx.add(1.0)

        auto_plan =
          Dynamic.compile_plan(
            fn a0, a1, b0, b1 ->
              {o0, o1} =
                Builtin.inplace_elem_binary_group([a0, a1], [b0, b1], ops: [:add, :multiply])

              {Nx.add(o0, embedded_w), o1}
            end,
            [t16, t16, t16, t16],
            device: :gpu,
            metal4_native: :auto
          )

        assert {:uncached_full_plan, fb_blob, _fb_opts, _ref} = auto_plan.fallback_ref
        fb_graph = :erlang.binary_to_term(fb_blob)
        refute Graph.has_builtin_custom_kernels?(fb_graph)
        assert map_size(auto_plan.reused_fallback_handles) == 1

        assert Enum.all?(fb_graph.inputs, fn
                 %{kind: :embedded, binary: bin} -> bin == <<>>
                 _ -> true
               end)

        # Segmented graph (host callback hook + builtin) in :auto mode must never produce :no_builtin_fallback
        seg_fun = fn s, d ->
          out = Builtin.inplace_elem_binary_group([s], [d], op: :add)
          Nx.io_call(out, :tap_builtin)
        end

        parent = self()

        seg_plan =
          Dynamic.compile_plan(
            seg_fun,
            [t16, t16],
            device: :gpu,
            metal4_native: :auto,
            hooks: %{tap_builtin: fn val -> send(parent, {:tapped, host_list(val)}) end}
          )

        assert seg_plan.segmented? == true

        for {:mojo_segment, %{plan: sp}} <- seg_plan.root_scope.steps do
          refute Map.get(sp, :fallback_ref) == :no_builtin_fallback
        end

        seg_res =
          Dynamic.execute_plan(
            seg_plan,
            [
              Nx.backend_transfer(x0_h, {Backend, device: :gpu}),
              Nx.backend_transfer(v0_h, {Backend, device: :gpu})
            ],
            %{tap_builtin: fn val -> send(parent, {:tapped, host_list(val)}) end}
          )

        assert_receive {:tapped, tapped_vals}
        assert_close_lists(tapped_vals, host_list(Nx.add(x0_h, v0_h)))
        assert_close_lists(host_list(seg_res), host_list(Nx.add(x0_h, v0_h)))
      end
    end

    @tag :gpu
    test "AOT GPU precompile succeeds for functions invoking builtin custom kernels" do
      if not shader_validation_enabled?() do
        tmp_dir =
          Path.join(System.tmp_dir!(), "dfm_aot_builtin_#{System.unique_integer([:positive])}")

        File.mkdir_p!(tmp_dir)
        on_exit(fn -> File.rm_rf!(tmp_dir) end)

        fun = fn a, b ->
          Builtin.inplace_elem_binary_group([a], [b], op: :add)
        end

        t = Nx.template({16}, :f32)

        assert {:ok, manifest} =
                 DarkFlameMaster.AOT.precompile(
                   [{fun, [t, t], device: :gpu}],
                   output_dir: tmp_dir
                 )

        assert Enum.count(manifest.artifacts, &(&1.kind == :defn)) == 1
      end
    end

    @tag :gpu
    test "Mojo GPU fallback automatically re-lowers builtins when Metal 4 is disabled or declines" do
      if not shader_validation_enabled?() do
        fun = fn s0, s1, d0, d1 ->
          Builtin.inplace_elem_binary_group([s0, s1], [d0, d1], ops: [:add, :multiply])
        end

        unk_fun = fn a, b ->
          Builtin.invoke(
            :unregistered_gpu_fallback_builtin,
            [a, b],
            Nx.to_template(a),
            %{bias: 5},
            fallback: fn x, y -> Nx.add(Nx.add(x, y), 5.0) end,
            in_place: [{0, 0, :strict}]
          )
        end

        t = Nx.template({16}, :f32)
        s0 = Nx.iota({16}, type: :f32, backend: Nx.BinaryBackend) |> Nx.add(1.0)
        s1 = Nx.iota({16}, type: :f32, backend: Nx.BinaryBackend) |> Nx.add(2.0)
        d0 = Nx.broadcast(Nx.tensor(0.5, type: :f32, backend: Nx.BinaryBackend), {16})
        d1 = Nx.broadcast(Nx.tensor(2.0, type: :f32, backend: Nx.BinaryBackend), {16})

        {ref0, ref1} = fun.(s0, s1, d0, d1)
        mojo_fn = DarkFlameMaster.compile(fun, [t, t, t, t], device: :gpu, metal4_native: false)

        {mo0, mo1} =
          mojo_fn.(
            Nx.backend_transfer(s0, {Backend, device: :gpu}),
            Nx.backend_transfer(s1, {Backend, device: :gpu}),
            Nx.backend_transfer(d0, {Backend, device: :gpu}),
            Nx.backend_transfer(d1, {Backend, device: :gpu})
          )

        assert_close_lists(host_list(mo0), host_list(ref0))
        assert_close_lists(host_list(mo1), host_list(ref1))

        # Unregistered builtin with metal4_native: :auto automatically re-lowers to Mojo GPU
        unk_ref = unk_fun.(s0, d0)
        unk_fn = DarkFlameMaster.compile(unk_fun, [t, t], device: :gpu, metal4_native: :auto)

        unk_out =
          unk_fn.(
            Nx.backend_transfer(s0, {Backend, device: :gpu}),
            Nx.backend_transfer(d0, {Backend, device: :gpu})
          )

        assert_close_lists(host_list(unk_out), host_list(unk_ref))

        # Nx.Defn.jit path (PlanCache.fetch_or_compile_defn_plan) also re-lowers cleanly
        defn_unk_out =
          Nx.Defn.jit_apply(
            unk_fun,
            [
              Nx.backend_transfer(s0, {Backend, device: :gpu}),
              Nx.backend_transfer(d0, {Backend, device: :gpu})
            ],
            compiler: DarkFlameMaster,
            device: :gpu,
            metal4_native: :auto
          )

        assert_close_lists(host_list(defn_unk_out), host_list(unk_ref))

        # Builtin fallback containing Nx.io_call routes to segmented compilation cleanly
        parent = self()

        io_builtin_fun = fn a, b ->
          Builtin.invoke(
            :unregistered_io_callback_builtin,
            [a, b],
            Nx.to_template(a),
            %{},
            fallback: fn x, y ->
              sum = Nx.add(x, y)

              Nx.io_call(sum, :builtin_io_seen, fn val ->
                send(
                  parent,
                  {:builtin_io_seen, Nx.to_flat_list(Nx.backend_copy(val, Nx.BinaryBackend))}
                )
              end)
            end
          )
        end

        io_ref = Nx.add(s0, d0)

        for m4_opt <- [false, :auto] do
          io_fn =
            DarkFlameMaster.compile(io_builtin_fun, [t, t],
              device: :gpu,
              metal4_native: m4_opt
            )

          io_out =
            io_fn.(
              Nx.backend_transfer(s0, {Backend, device: :gpu}),
              Nx.backend_transfer(d0, {Backend, device: :gpu})
            )

          assert_close_lists(host_list(io_out), host_list(io_ref))
          assert_receive {:builtin_io_seen, seen_vals}
          assert_close_lists(seen_vals, host_list(io_ref))
        end

        io_defn_out =
          Nx.Defn.jit_apply(
            io_builtin_fun,
            [
              Nx.backend_transfer(s0, {Backend, device: :gpu}),
              Nx.backend_transfer(d0, {Backend, device: :gpu})
            ],
            compiler: DarkFlameMaster,
            device: :gpu,
            metal4_native: :auto
          )

        assert_close_lists(host_list(io_defn_out), host_list(io_ref))
        assert_receive {:builtin_io_seen, seen_defn_vals}
        assert_close_lists(seen_defn_vals, host_list(io_ref))
      end
    end

    @tag :gpu
    test "uncached Metal 4 builtin fallback caches only handle-free templates and clear_cache/0 purges them" do
      if metal4_enabled?() and not shader_validation_enabled?() do
        DarkFlameMaster.clear_cache()

        has_embedded_gpu_handle? = fn entries ->
          term_has_handle? = fn
            {:embedded, _}, _self ->
              true

            %Backend{device: :gpu}, _self ->
              true

            ref, _self when is_reference(ref) ->
              true

            fun, self when is_function(fun) ->
              case :erlang.fun_info(fun, :env) do
                {:env, env} when is_list(env) -> self.(env, self)
                _ -> false
              end

            t, self when is_tuple(t) ->
              self.(Tuple.to_list(t), self)

            [h | t], self ->
              self.(h, self) or self.(t, self)

            [], _self ->
              false

            m, self when is_map(m) ->
              Enum.any?(Map.to_list(m), fn {k, v} -> self.(k, self) or self.(v, self) end)

            _, _self ->
              false
          end

          plan_has_handle? = fn
            {:template, %{device: :gpu, gpu_kernel: %{ctx: c, ref: r} = gk} = tmpl}, _rec
            when is_reference(c) and is_reference(r) ->
              term_has_handle?.(Map.drop(gk, [:ctx, :ref]), term_has_handle?) or
                term_has_handle?.(Map.delete(tmpl, :gpu_kernel), term_has_handle?)

            {tag, %{segmented?: true, embedded_tensors: emb, root_scope: %{steps: steps}} = sp},
            rec
            when tag in [:plan, :segmented_template] ->
              map_size(emb) > 0 or
                Enum.any?(steps, fn
                  {:mojo_segment,
                   %{plan: %{device: :gpu, gpu_kernel: %{ctx: c, ref: r} = gk} = mp} = seg}
                  when is_reference(c) and is_reference(r) ->
                    Enum.any?(Map.get(mp, :inputs, []), &match?({:embedded, _}, &1)) or
                      term_has_handle?.(Map.drop(gk, [:ctx, :ref]), term_has_handle?) or
                      term_has_handle?.(Map.delete(mp, :gpu_kernel), term_has_handle?) or
                      term_has_handle?.(Map.delete(seg, :plan), term_has_handle?)

                  other_step ->
                    rec.(other_step, rec)
                end) or
                term_has_handle?.(
                  Map.drop(sp, [:embedded_tensors, :root_scope]),
                  term_has_handle?
                )

            other, _rec ->
              term_has_handle?.(other, term_has_handle?)
          end

          Enum.any?(entries, fn
            {plan_ref, entry} when is_reference(plan_ref) ->
              plan_has_handle?.(entry, plan_has_handle?)

            other ->
              term_has_handle?.(other, term_has_handle?)
          end)
        end

        # Use 4096 floats (16 KiB) so s0_gpu is guaranteed page-aligned for zero-copy from_pointer/5.
        captured = Nx.iota({4096}, type: :f32, backend: Nx.BinaryBackend) |> Nx.multiply(1.0e-3)
        s0 = Nx.iota({4096}, type: :f32, backend: Nx.BinaryBackend) |> Nx.multiply(2.0e-3)
        d0 = Nx.broadcast(Nx.tensor(0.5, type: :f32, backend: Nx.BinaryBackend), {4096})

        fb_fun = fn a, b ->
          out = Builtin.inplace_elem_binary_group([a], [b], op: :add)
          Nx.add(out, captured)
        end

        ref = fb_fun.(s0, d0)

        s0_gpu = Nx.backend_transfer(s0, {Backend, device: :gpu})
        d0_gpu = Nx.backend_transfer(d0, {Backend, device: :gpu})

        borrowed_s0 =
          Nx.from_pointer({Backend, device: :gpu}, Nx.to_pointer(s0_gpu), :f32, {4096})

        compiled =
          DarkFlameMaster.compile(
            fb_fun,
            [Nx.to_template(s0), Nx.to_template(d0)],
            device: :gpu,
            metal4_native: :auto
          )

        fb_before = GPU.metal4_bridge_info().fallback_count
        got1 = compiled.(borrowed_s0, d0_gpu)
        assert GPU.metal4_bridge_info().fallback_count > fb_before
        assert_close_lists(host_list(got1), host_list(ref))

        # Must NOT pin fallback plans in the caller's process dictionary.
        assert Process.get({DarkFlameMaster.Dynamic, :m4_uncached_fallback_cache}) == nil

        # Global ETS holds ONLY handle-free compiled templates (0 embedded GPU weight handles).
        assert {:ok, {_epoch, cached_entries}} =
                 DarkFlameMaster.Coordinator.cache_get({:m4_uncached_fallback_cache, :full})

        assert length(cached_entries) == 1
        refute has_embedded_gpu_handle?.(cached_entries)

        # Second call hits cached handle-free template (identical ETS entry) and binds plan-owned GPU handles cleanly.
        got_hit = compiled.(borrowed_s0, d0_gpu)
        assert_close_lists(host_list(got_hit), host_list(ref))

        assert {:ok, {_epoch_hit, cached_entries_hit}} =
                 DarkFlameMaster.Coordinator.cache_get({:m4_uncached_fallback_cache, :full})

        assert cached_entries_hit == cached_entries

        :ok = DarkFlameMaster.clear_cache()

        assert :miss =
                 DarkFlameMaster.Coordinator.cache_get({:m4_uncached_fallback_cache, :full})

        # Re-invoking after clear_cache/0 rebuilds cleanly and matches reference.
        got2 = compiled.(borrowed_s0, d0_gpu)
        assert_close_lists(host_list(got2), host_list(ref))

        # Segmented builtin fallback with captured GPU weights must NEVER be cached in global ETS.
        :ok = DarkFlameMaster.clear_cache()
        test_pid = self()

        seg_fb_fun = fn a, b ->
          out =
            Builtin.invoke(
              :inplace_elem_binary_group,
              [a, b],
              Nx.to_template(a),
              %{ops: [:add]},
              in_place: [{0, 0, :strict}],
              fallback: fn x, y ->
                sum = Nx.add(x, y)
                Nx.io_call(sum, :seg_fb_probe, fn t -> send(test_pid, {:seg_seen, t.shape}) end)
              end
            )

          Nx.add(out, captured)
        end

        seg_compiled =
          DarkFlameMaster.compile(
            seg_fb_fun,
            [Nx.to_template(s0), Nx.to_template(d0)],
            device: :gpu,
            metal4_native: :auto
          )

        :erlang.garbage_collect()
        seg_fb_before = GPU.metal4_bridge_info().fallback_count
        got_seg = seg_compiled.(borrowed_s0, d0_gpu)
        assert GPU.metal4_bridge_info().fallback_count > seg_fb_before
        assert_close_lists(host_list(got_seg), host_list(ref))
        assert_receive {:seg_seen, {4096}}

        # Segmented builtin fallback with captured host weights reuses outer plan handles and
        # caches ONLY a handle-free :segmented_template in global ETS (0 embedded GPU handles),
        # while a segmented fallback capturing a live GPU tensor in its io_call closure MUST NOT
        # be cached in global ETS at all.
        assert {:ok, {_seg_ep, seg_entries}} =
                 DarkFlameMaster.Coordinator.cache_get({:m4_uncached_fallback_cache, :full})

        assert length(seg_entries) == 1
        refute has_embedded_gpu_handle?.(seg_entries)

        :ok = DarkFlameMaster.clear_cache()
        gpu_seg_pin = Nx.backend_transfer(captured, {Backend, device: :gpu})

        seg_gpu_pin_fun = fn a, b ->
          out =
            Builtin.invoke(
              :inplace_elem_binary_group,
              [a, b],
              Nx.to_template(a),
              %{ops: [:add]},
              in_place: [{0, 0, :strict}],
              fallback: fn x, y ->
                sum = Nx.add(x, y)

                Nx.io_call(sum, :seg_gpu_pin_probe, fn t ->
                  send(test_pid, {:seg_gpu_pin_seen, t.shape, gpu_seg_pin.shape})
                end)
              end
            )

          Nx.add(out, captured)
        end

        seg_gpu_pin_compiled =
          DarkFlameMaster.compile(
            seg_gpu_pin_fun,
            [Nx.to_template(s0), Nx.to_template(d0)],
            device: :gpu,
            metal4_native: :auto
          )

        got_seg_pin = seg_gpu_pin_compiled.(borrowed_s0, d0_gpu)
        assert_close_lists(host_list(got_seg_pin), host_list(ref))
        assert_receive {:seg_gpu_pin_seen, {4096}, {4096}}

        assert :miss =
                 DarkFlameMaster.Coordinator.cache_get({:m4_uncached_fallback_cache, :full})

        # Static list arg and closure arg capturing a GPU tensor must execute cleanly on fallback
        # without pinning any GPU tensor/handle in global ETS.
        :ok = DarkFlameMaster.clear_cache()
        gpu_pin = Nx.backend_transfer(captured, {Backend, device: :gpu})
        static_list_arg = [gpu_pin]
        closure_arg = fn -> gpu_pin end

        list_fb_fun = fn a, b, [extra_t] ->
          out = Builtin.inplace_elem_binary_group([a], [b], op: :add)
          Nx.add(out, Nx.backend_copy(extra_t, Nx.BinaryBackend))
        end

        closure_fb_fun = fn a, b, get_t ->
          out = Builtin.inplace_elem_binary_group([a], [b], op: :add)
          Nx.add(out, Nx.backend_copy(get_t.(), Nx.BinaryBackend))
        end

        compiled_list_fb =
          DarkFlameMaster.compile(
            list_fb_fun,
            [Nx.to_template(s0), Nx.to_template(d0), static_list_arg],
            device: :gpu,
            metal4_native: :auto
          )

        :erlang.garbage_collect()
        list_fb_before = GPU.metal4_bridge_info().fallback_count
        got_list_fb = compiled_list_fb.(borrowed_s0, d0_gpu, static_list_arg)
        assert GPU.metal4_bridge_info().fallback_count > list_fb_before
        assert_close_lists(host_list(got_list_fb), host_list(ref))

        compiled_closure_fb =
          DarkFlameMaster.compile(
            closure_fb_fun,
            [Nx.to_template(s0), Nx.to_template(d0), closure_arg],
            device: :gpu,
            metal4_native: :auto
          )

        :erlang.garbage_collect()
        closure_fb_before = GPU.metal4_bridge_info().fallback_count
        got_closure_fb = compiled_closure_fb.(borrowed_s0, d0_gpu, closure_arg)
        assert GPU.metal4_bridge_info().fallback_count > closure_fb_before
        assert_close_lists(host_list(got_closure_fb), host_list(ref))

        assert {:ok, {_epoch, fb_entries}} =
                 DarkFlameMaster.Coordinator.cache_get({:m4_uncached_fallback_cache, :full})

        assert length(fb_entries) == 2
        refute has_embedded_gpu_handle?.(fb_entries)

        # Capture-free segmented builtin fallback (no embedded weights or GPU handles)
        # MUST be cacheable (cache_plan?: true) and reuse its ETS-cached segmented fallback plan.
        :ok = DarkFlameMaster.clear_cache()

        pure_seg_fb_fun = fn a, b ->
          Builtin.invoke(
            :inplace_elem_binary_group,
            [a, b],
            Nx.to_template(a),
            %{ops: [:add]},
            in_place: [{0, 0, :strict}],
            fallback: fn x, y ->
              sum = Nx.add(x, y)
              Nx.io_call(sum, :pure_seg_fb_probe, &Function.identity/1)
            end
          )
        end

        pure_seg_plan =
          Dynamic.compile_plan(
            pure_seg_fb_fun,
            [Nx.to_template(s0), Nx.to_template(d0)],
            device: :gpu,
            metal4_native: :auto
          )

        assert Map.get(pure_seg_plan, :cache_plan?, true) == true

        pure_seg_compiled =
          DarkFlameMaster.compile(
            pure_seg_fb_fun,
            [Nx.to_template(s0), Nx.to_template(d0)],
            device: :gpu,
            metal4_native: :auto
          )

        got_pseg_1 = pure_seg_compiled.(borrowed_s0, d0_gpu)
        assert_close_lists(host_list(got_pseg_1), host_list(Nx.add(s0, d0)))

        assert {:ok, {_pseg_epoch, pseg_entries}} =
                 DarkFlameMaster.Coordinator.cache_get({:m4_uncached_fallback_cache, :full})

        assert length(pseg_entries) == 1
        refute has_embedded_gpu_handle?.(pseg_entries)

        got_pseg_2 = pure_seg_compiled.(borrowed_s0, d0_gpu)
        assert_close_lists(host_list(got_pseg_2), host_list(Nx.add(s0, d0)))

        assert {:ok, {_pseg_epoch_2, pseg_entries_2}} =
                 DarkFlameMaster.Coordinator.cache_get({:m4_uncached_fallback_cache, :full})

        assert pseg_entries_2 == pseg_entries

        # Segmented builtin fallback with :embedded host weights MUST reuse outer plan handles
        # (never uploading GPU handles inside Coordinator or leaking them when caller exits).
        :ok = DarkFlameMaster.clear_cache()
        :ok = GPU.sync()
        :ok = GPU.free_pooled_memory()
        {:ok, mem_before_seg_emb} = GPU.memory_info()

        seg_emb_task =
          Task.async(fn ->
            big_host_w =
              Nx.broadcast(Nx.tensor(3.0, type: :f32, backend: Nx.BinaryBackend), {4096})

            seg_emb_fun = fn a, b ->
              out =
                Builtin.invoke(
                  :inplace_elem_binary_group,
                  [a, b],
                  Nx.to_template(a),
                  %{ops: [:add]},
                  in_place: [{0, 0, :strict}],
                  fallback: fn x, y ->
                    sum = Nx.add(x, y)
                    Nx.io_call(sum, :seg_emb_reuse_probe, &Function.identity/1)
                  end
                )

              Nx.add(out, big_host_w)
            end

            seg_emb_plan =
              Dynamic.compile_plan(
                seg_emb_fun,
                [Nx.to_template(s0), Nx.to_template(d0)],
                device: :gpu,
                metal4_native: :auto
              )

            assert map_size(seg_emb_plan.reused_fallback_handles) == 1

            seg_emb_c =
              DarkFlameMaster.compile(
                seg_emb_fun,
                [Nx.to_template(s0), Nx.to_template(d0)],
                device: :gpu,
                metal4_native: :auto
              )

            got_se = seg_emb_c.(borrowed_s0, d0_gpu)
            assert_close_lists(host_list(got_se), host_list(Nx.add(Nx.add(s0, d0), 3.0)))
            :ok
          end)

        seg_emb_mon = Process.monitor(seg_emb_task.pid)
        assert :ok == Task.await(seg_emb_task, :infinity)
        assert_receive {:DOWN, ^seg_emb_mon, :process, _, _}, 5_000

        assert {:ok, {_se_ep, se_entries}} =
                 DarkFlameMaster.Coordinator.cache_get({:m4_uncached_fallback_cache, :full})

        refute has_embedded_gpu_handle?.(se_entries)

        :erlang.garbage_collect()
        :ok = GPU.sync()
        :ok = GPU.free_pooled_memory()
        {:ok, mem_after_seg_emb} = GPU.memory_info()
        assert mem_after_seg_emb.live_bytes - mem_before_seg_emb.live_bytes < 512 * 1024

        # Canonical graph hashing must deduplicate :cached_live_plan across force: true recompiles
        # despite fresh :group_id / :io_ref references (zero unbounded ETS entry leak).
        :ok = DarkFlameMaster.clear_cache()

        io_inlined_opts =
          Dynamic.normalize_opts!(device: :gpu) |> Keyword.put(:inline_builtins, true)

        io_g1 =
          DarkFlameMaster.Graph.from_expr(
            Nx.Defn.debug_expr_apply(pure_seg_fb_fun, [Nx.to_template(s0), Nx.to_template(d0)]),
            io_inlined_opts
          )

        io_g2 =
          DarkFlameMaster.Graph.from_expr(
            Nx.Defn.debug_expr_apply(pure_seg_fb_fun, [Nx.to_template(s0), Nx.to_template(d0)]),
            io_inlined_opts
          )

        assert Dynamic.Metal4.hash_canonical_graph(io_g1) ==
                 Dynamic.Metal4.hash_canonical_graph(io_g2)

        for _ <- 1..2 do
          j_forced =
            DarkFlameMaster.jit(pure_seg_fb_fun,
              device: :gpu,
              metal4_native: :auto,
              force: true
            )

          got_forced = j_forced.(borrowed_s0, d0_gpu)
          assert_close_lists(host_list(got_forced), host_list(Nx.add(s0, d0)))
        end

        m4_fb_keys =
          :ets.tab2list(:dark_flame_master_kernel_cache)
          |> Enum.filter(fn {k, _v} ->
            is_tuple(k) and elem(k, 0) == :m4_builtin_fallback_plan
          end)
          |> Enum.map(&elem(&1, 0))

        assert length(m4_fb_keys) == 1

        # Nested Metal 4 fallback_ref MUST strip Caller A's unkeyed memory limits on ETS store
        # AND rebind Caller B's per-call overrides on runtime fallback under invalid DFM_GPU_* env.
        {:ok, m4_mem_info} = GPU.memory_info()
        m4_valid_mode = if m4_mem_info.host_wrap, do: :unified, else: :discrete

        m4_env_keys = ["DFM_GPU_MEMORY_LIMIT", "DFM_GPU_CACHE_LIMIT", "DFM_GPU_MEMORY_MODE"]
        m4_saved_env = Map.new(m4_env_keys, &{&1, System.get_env(&1)})

        rc_fb_identity = fn t, _opts -> Nx.backend_copy(t, Nx.BinaryBackend) end

        m4_rc_fb_fun = fn a, b ->
          Builtin.invoke(
            :inplace_elem_binary_group,
            [a, b],
            Nx.to_template(a),
            %{ops: [:add]},
            in_place: [{0, 0, :strict}],
            fallback: fn x, y ->
              sum = Nx.add(x, y)
              Nx.runtime_call(Nx.template({4096}, :f32), sum, rc_fb_identity)
            end
          )
        end

        try do
          :ok = DarkFlameMaster.clear_cache()

          warm_m4_opts = [device: :gpu, metal4_native: :auto, gpu_memory_mode: m4_valid_mode]

          explicit_m4_opts = [
            device: :gpu,
            metal4_native: :auto,
            gpu_memory_mode: m4_valid_mode,
            gpu_memory_limit: m4_mem_info.memory_limit,
            gpu_cache_limit: m4_mem_info.cache_limit
          ]

          # (i) Caller A warms ETS under valid env (no limits) and triggers fallback once;
          #     Caller B hits the warm ETS plan WITH explicit limits under invalid env -> MUST succeed.
          j_m4_warm = DarkFlameMaster.jit(m4_rc_fb_fun, warm_m4_opts)

          assert_close_lists(
            host_list(j_m4_warm.(borrowed_s0, d0_gpu)),
            host_list(Nx.add(s0, d0))
          )

          m4_jit_keys_1 =
            :ets.tab2list(:dark_flame_master_kernel_cache)
            |> Enum.filter(fn {k, _v} -> is_tuple(k) and elem(k, 0) == :dfm_jit end)
            |> Enum.map(&elem(&1, 0))

          assert length(m4_jit_keys_1) == 1

          j_m4_caller_b = DarkFlameMaster.jit(m4_rc_fb_fun, warm_m4_opts)

          System.put_env("DFM_GPU_MEMORY_LIMIT", "not-a-number")
          System.put_env("DFM_GPU_CACHE_LIMIT", "still-invalid")
          System.put_env("DFM_GPU_MEMORY_MODE", "bogus-mode")

          got_m4_override =
            DarkFlameMaster.jit(m4_rc_fb_fun, explicit_m4_opts).(borrowed_s0, d0_gpu)

          assert_close_lists(host_list(got_m4_override), host_list(Nx.add(s0, d0)))

          m4_jit_keys_2 =
            :ets.tab2list(:dark_flame_master_kernel_cache)
            |> Enum.filter(fn {k, _v} -> is_tuple(k) and elem(k, 0) == :dfm_jit end)
            |> Enum.map(&elem(&1, 0))

          assert m4_jit_keys_2 == m4_jit_keys_1

          # (ii) Caller A warms ETS WITH explicit limits and triggers fallback; verify cached ETS
          #      entry stripped unkeyed limits, post-init calls ignore init-only limit env vars,
          #      and explicit invalid limits still raise ArgumentError.
          :ok = DarkFlameMaster.clear_cache()

          assert_close_lists(
            host_list(DarkFlameMaster.jit(m4_rc_fb_fun, explicit_m4_opts).(borrowed_s0, d0_gpu)),
            host_list(Nx.add(s0, d0))
          )

          [{_, cached_m4_plan}] =
            :ets.tab2list(:dark_flame_master_kernel_cache)
            |> Enum.filter(fn {k, _v} -> is_tuple(k) and elem(k, 0) == :dfm_jit end)

          refute Keyword.has_key?(cached_m4_plan.gpu_upload_opts, :gpu_memory_limit)
          refute Keyword.has_key?(cached_m4_plan.gpu_upload_opts, :gpu_cache_limit)

          System.delete_env("DFM_GPU_MEMORY_MODE")
          System.put_env("DFM_GPU_MEMORY_LIMIT", "not-a-number")
          System.delete_env("DFM_GPU_CACHE_LIMIT")

          # Once GPU memory policy is initialized, malformed init-only env vars must not break
          # fresh jit calls or already-created closures; explicit invalid opts still raise.
          assert_close_lists(
            host_list(DarkFlameMaster.jit(m4_rc_fb_fun, warm_m4_opts).(borrowed_s0, d0_gpu)),
            host_list(Nx.add(s0, d0))
          )

          assert_close_lists(
            host_list(j_m4_caller_b.(borrowed_s0, d0_gpu)),
            host_list(Nx.add(s0, d0))
          )

          assert_raise ArgumentError, ~r/gpu_memory_limit/, fn ->
            DarkFlameMaster.jit(
              m4_rc_fb_fun,
              Keyword.put(warm_m4_opts, :gpu_memory_limit, "not-a-number")
            ).(borrowed_s0, d0_gpu)
          end

          System.delete_env("DFM_GPU_MEMORY_LIMIT")
          System.put_env("DFM_GPU_CACHE_LIMIT", "still-invalid")

          assert_close_lists(
            host_list(DarkFlameMaster.jit(m4_rc_fb_fun, warm_m4_opts).(borrowed_s0, d0_gpu)),
            host_list(Nx.add(s0, d0))
          )

          assert_raise ArgumentError, ~r/gpu_cache_limit/, fn ->
            DarkFlameMaster.jit(
              m4_rc_fb_fun,
              Keyword.put(warm_m4_opts, :gpu_cache_limit, "still-invalid")
            ).(borrowed_s0, d0_gpu)
          end
        after
          for {k, v} <- m4_saved_env do
            if is_nil(v), do: System.delete_env(k), else: System.put_env(k, v)
          end
        end

        # Unified Metal zero-copy Nx.to_binary/1 resource binaries (both byte-aligned and
        # non-byte-aligned sub-bitstrings) captured inside ETS-cached Metal 4 fallbacks MUST be
        # detached via :binary.copy/1 so deallocating the source GPU tensor releases GPU backing.
        ets_tag_count = fn tag ->
          :ets.tab2list(:dark_flame_master_kernel_cache)
          |> Enum.count(fn {k, _v} -> is_tuple(k) and elem(k, 0) == tag end)
        end

        :ok = DarkFlameMaster.clear_cache()
        :ok = GPU.sync()
        :ok = GPU.free_pooled_memory()
        {:ok, mem_before_zc} = GPU.memory_info()

        :ok =
          Task.async(fn ->
            # 1 MiB GPU tensor -> Nx.backend_copy(Nx.BinaryBackend) produces a zero-copy resource bin
            big_gpu =
              Nx.broadcast(Nx.tensor(1.5, type: :f32, backend: Nx.BinaryBackend), {1024, 256})
              |> Nx.backend_transfer({Backend, device: :gpu})

            :ok = GPU.sync()
            big_host_zc = Nx.backend_copy(big_gpu, Nx.BinaryBackend)
            :ok = Nx.backend_deallocate(big_gpu)

            zc_fb_fun = fn a, b ->
              Builtin.invoke(
                :inplace_elem_binary_group,
                [a, b],
                Nx.to_template(a),
                %{ops: [:add]},
                in_place: [{0, 0, :strict}],
                fallback: fn x, y ->
                  sum = Nx.add(x, y)
                  sum = Nx.io_call(sum, :zc_detached_probe, &Function.identity/1)
                  first_row = Nx.slice(big_host_zc, [0, 0], [16, 256]) |> Nx.reshape({4096})
                  Nx.add(sum, first_row)
                end
              )
            end

            j_zc = DarkFlameMaster.jit(zc_fb_fun, device: :gpu, metal4_native: :auto)
            got_zc = j_zc.(borrowed_s0, d0_gpu)
            assert_close_lists(host_list(got_zc), host_list(Nx.add(Nx.add(s0, d0), 1.5)))
            :ok
          end)
          |> Task.await(:infinity)

        # Prove :dfm_jit actually cached the detached plan in ETS (disabled cache would fail!)
        assert ets_tag_count.(:dfm_jit) >= 1

        :erlang.garbage_collect()
        :ok = GPU.sync()
        :ok = GPU.free_pooled_memory()
        {:ok, mem_after_emb_zc} = GPU.memory_info()
        # Even though the plan remains cached in ETS, the 1 MiB GPU backing MUST be freed!
        assert mem_after_emb_zc.live_bytes - mem_before_zc.live_bytes < 512 * 1024

        # Non-byte-aligned sub-bitstring of a 1 MiB UMA resource binary passed in Nx.runtime_call
        # rc_opts (with ZERO embedded_tensors so BOTH :dfm_jit AND :m4_builtin_fallback_plan are
        # cached in ETS!) MUST be detached without pinning GPU backing memory.
        :ok = DarkFlameMaster.clear_cache()
        :ok = GPU.sync()
        :ok = GPU.free_pooled_memory()
        {:ok, mem_before_sub_zc} = GPU.memory_info()

        :ok =
          Task.async(fn ->
            big_gpu =
              Nx.broadcast(Nx.tensor(1.5, type: :f32, backend: Nx.BinaryBackend), {1024, 256})
              |> Nx.backend_transfer({Backend, device: :gpu})

            :ok = GPU.sync()
            big_bin_zc = Nx.to_binary(big_gpu)
            :ok = Nx.backend_deallocate(big_gpu)
            expected_bits = 1_048_576 * 8 - 1
            <<_::1, ref_sub_bits::bitstring>> = :binary.copy(big_bin_zc)
            ref_n_bytes = div(expected_bits, 8)
            ref_rem_bits = rem(expected_bits, 8)

            <<ref_prefix::binary-size(^ref_n_bytes),
              ref_tail::unsigned-integer-size(^ref_rem_bits)>> = ref_sub_bits

            ref_sha = :crypto.hash(:sha256, ref_prefix)

            rc_sub_fun = fn a, b ->
              Builtin.invoke(
                :inplace_elem_binary_group,
                [a, b],
                Nx.to_template(a),
                %{ops: [:add]},
                in_place: [{0, 0, :strict}],
                fallback: fn x, y ->
                  <<_::1, sub_bits::bitstring>> = big_bin_zc
                  sum = Nx.add(x, y)

                  Nx.runtime_call(
                    Nx.to_template(sum),
                    sum,
                    [
                      sub_bits: sub_bits,
                      expected_bit_size: expected_bits,
                      expected_prefix_sha: ref_sha,
                      expected_tail_bits: ref_tail
                    ],
                    &__MODULE__.runtime_call_bitstring_add/2
                  )
                end
              )
            end

            j_sub = DarkFlameMaster.jit(rc_sub_fun, device: :gpu, metal4_native: :auto)
            got_sub = j_sub.(borrowed_s0, d0_gpu)
            assert_close_lists(host_list(got_sub), host_list(Nx.add(Nx.add(s0, d0), 1.5)))
            :ok
          end)
          |> Task.await(:infinity)

        assert ets_tag_count.(:dfm_jit) >= 1
        assert ets_tag_count.(:m4_builtin_fallback_plan) >= 1

        :erlang.garbage_collect()
        :ok = GPU.sync()
        :ok = GPU.free_pooled_memory()
        {:ok, mem_after_sub_zc} = GPU.memory_info()
        assert mem_after_sub_zc.live_bytes - mem_before_sub_zc.live_bytes < 512 * 1024

        # Zero-copy Nx.to_binary/1 (both byte-aligned binary and non-byte-aligned sub-bitstring)
        # captured inside an opaque io_call closure (WITHOUT capturing any PID, verified via
        # PlanCache.jit_fun_key/1!) cannot be rewritten via :binary.copy/1, so ETS caching MUST
        # be skipped on BOTH runtime fallback (metal4_native: :auto) AND compile-time segmented
        # fallback (metal4_native: false), releasing all 1 MiB UMA backing when the caller exits.
        probe_reg = :dfm_zc_clo_probe_receiver
        Process.register(self(), probe_reg)

        try do
          for m4_mode <- [:auto, false], slice_mode <- [:binary, :sub_bitstring] do
            :ok = DarkFlameMaster.clear_cache()
            :ok = GPU.sync()
            :ok = GPU.free_pooled_memory()
            {:ok, mem_before_clo_zc} = GPU.memory_info()

            task =
              Task.async(fn ->
                big_gpu =
                  Nx.broadcast(Nx.tensor(2.0, type: :f32, backend: Nx.BinaryBackend), {1024, 256})
                  |> Nx.backend_transfer({Backend, device: :gpu})

                :ok = GPU.sync()
                raw_bin = Nx.to_binary(big_gpu)
                :ok = Nx.backend_deallocate(big_gpu)

                captured =
                  case slice_mode do
                    :binary ->
                      raw_bin

                    :sub_bitstring ->
                      <<_::1, tail::bitstring>> = raw_bin
                      tail
                  end

                # Capture only cacheable terms (atom probe_reg, atom slice_mode, and the
                # zero-copy binary/sub-bitstring) so PlanCache.jit_fun_key/1 succeeds and
                # ETS rejection is proved to come solely from closure_env_has_pinned_resource?/1.
                zc_clo_fun = fn a, b ->
                  Builtin.invoke(
                    :inplace_elem_binary_group,
                    [a, b],
                    Nx.to_template(a),
                    %{ops: [:add]},
                    in_place: [{0, 0, :strict}],
                    fallback: fn x, y ->
                      sum = Nx.add(x, y)

                      Nx.io_call(sum, :zc_clo_probe, fn t ->
                        send(
                          probe_reg,
                          {:zc_clo_seen, m4_mode, slice_mode, t.shape, bit_size(captured)}
                        )
                      end)
                    end
                  )
                end

                # Prove closure_env_has_pinned_resource?/1 rejects BOTH byte-aligned binaries and
                # non-byte-aligned sub-bitstrings directly (independent of PlanCache.jit_fun_key/1).
                assert DarkFlameMaster.Dynamic.Metal4.term_has_embedded_gpu_handle?(fn ->
                         bit_size(captured)
                       end)

                if slice_mode == :binary do
                  assert {:ok, _} = DarkFlameMaster.Dynamic.PlanCache.jit_fun_key(zc_clo_fun)
                else
                  # Non-byte-aligned sub-bitstrings cannot serialize via term_to_binary cleanly in jit_fun_key
                  # OR produce a valid key; in either case cache_plan? MUST be false.
                  assert match?(
                           {:ok, _},
                           DarkFlameMaster.Dynamic.PlanCache.jit_fun_key(zc_clo_fun)
                         ) or
                           DarkFlameMaster.Dynamic.PlanCache.jit_fun_key(zc_clo_fun) ==
                             :uncacheable
                end

                zc_plan =
                  Dynamic.compile_plan(
                    zc_clo_fun,
                    [Nx.to_template(s0), Nx.to_template(d0)],
                    device: :gpu,
                    metal4_native: m4_mode
                  )

                assert Map.get(zc_plan, :cache_plan?, true) == false

                # Verify Segmented.scope_cacheable?/1 rejects a closure capturing a pinned resource
                # independently in out_template ONLY AND in in_template ONLY.
                out_tmpl_pin_fun = fn a ->
                  pin_cb = fn -> bit_size(captured) end
                  sum = Nx.add(a, a)

                  out =
                    Nx.runtime_call(
                      %DarkFlameMaster.TestSupport.ScaledWeight{
                        weight: Nx.to_template(sum),
                        scale: pin_cb
                      },
                      sum,
                      [],
                      fn inp, _opts ->
                        %DarkFlameMaster.TestSupport.ScaledWeight{weight: inp, scale: 1}
                      end
                    )

                  out.weight
                end

                in_tmpl_pin_fun = fn a ->
                  pin_cb = fn -> bit_size(captured) end
                  sum = Nx.add(a, a)

                  Nx.runtime_call(
                    Nx.to_template(sum),
                    %DarkFlameMaster.TestSupport.ScaledWeight{
                      weight: sum,
                      scale: pin_cb
                    },
                    [],
                    fn inp, _opts -> inp.weight end
                  )
                end

                for tmpl_pin_fun <- [out_tmpl_pin_fun, in_tmpl_pin_fun] do
                  tmpl_pin_plan =
                    Dynamic.compile_plan(
                      tmpl_pin_fun,
                      [Nx.to_template(s0)],
                      device: :gpu,
                      metal4_native: false
                    )

                  assert Map.get(tmpl_pin_plan, :cache_plan?, true) == false
                end

                j_zc_clo = DarkFlameMaster.jit(zc_clo_fun, device: :gpu, metal4_native: m4_mode)
                got_zc_clo = j_zc_clo.(borrowed_s0, d0_gpu)
                assert_close_lists(host_list(got_zc_clo), host_list(Nx.add(s0, d0)))
                :ok
              end)

            mon = Process.monitor(task.pid)
            assert :ok = Task.await(task, :infinity)
            assert_receive {:DOWN, ^mon, :process, _, _}, 5_000

            expected_bits = if slice_mode == :binary, do: 1_048_576 * 8, else: 1_048_576 * 8 - 1
            assert_receive {:zc_clo_seen, ^m4_mode, ^slice_mode, {4096}, ^expected_bits}

            :erlang.garbage_collect()
            :ok = GPU.sync()
            :ok = GPU.free_pooled_memory()
            {:ok, mem_after_clo_zc} = GPU.memory_info()
            assert mem_after_clo_zc.live_bytes - mem_before_clo_zc.live_bytes < 512 * 1024

            assert :miss =
                     DarkFlameMaster.Coordinator.cache_get({:m4_uncached_fallback_cache, :full})

            assert ets_tag_count.(:dfm_jit) == 0
            assert ets_tag_count.(:m4_builtin_fallback_plan) == 0
          end
        after
          if Process.whereis(probe_reg) == self(), do: Process.unregister(probe_reg)
        end

        # Compile-time builtin fallback (metal4_native: false) MUST also detach zero-copy
        # non-byte-aligned sub-bitstrings in rc_opts while keeping ETS caching intact.
        :ok = DarkFlameMaster.clear_cache()
        :ok = GPU.sync()
        :ok = GPU.free_pooled_memory()
        {:ok, mem_before_ct_sub} = GPU.memory_info()

        :ok =
          Task.async(fn ->
            big_gpu =
              Nx.broadcast(Nx.tensor(1.5, type: :f32, backend: Nx.BinaryBackend), {1024, 256})
              |> Nx.backend_transfer({Backend, device: :gpu})

            :ok = GPU.sync()
            big_bin_zc = Nx.to_binary(big_gpu)
            :ok = Nx.backend_deallocate(big_gpu)
            expected_bits = 1_048_576 * 8 - 1
            <<_::1, ref_sub_bits::bitstring>> = :binary.copy(big_bin_zc)
            ref_n_bytes = div(expected_bits, 8)
            ref_rem_bits = rem(expected_bits, 8)

            <<ref_prefix::binary-size(^ref_n_bytes),
              ref_tail::unsigned-integer-size(^ref_rem_bits)>> = ref_sub_bits

            ref_sha = :crypto.hash(:sha256, ref_prefix)

            ct_sub_fun = fn a, b ->
              Builtin.invoke(
                :inplace_elem_binary_group,
                [a, b],
                Nx.to_template(a),
                %{ops: [:add]},
                in_place: [{0, 0, :strict}],
                fallback: fn x, y ->
                  <<_::1, sub_bits::bitstring>> = big_bin_zc
                  sum = Nx.add(x, y)

                  Nx.runtime_call(
                    Nx.to_template(sum),
                    sum,
                    [
                      sub_bits: sub_bits,
                      expected_bit_size: expected_bits,
                      expected_prefix_sha: ref_sha,
                      expected_tail_bits: ref_tail
                    ],
                    &__MODULE__.runtime_call_bitstring_add/2
                  )
                end
              )
            end

            j_ct_sub = DarkFlameMaster.jit(ct_sub_fun, device: :gpu, metal4_native: false)
            got_ct_sub = j_ct_sub.(borrowed_s0, d0_gpu)
            assert_close_lists(host_list(got_ct_sub), host_list(Nx.add(Nx.add(s0, d0), 1.5)))
            :ok
          end)
          |> Task.await(:infinity)

        assert ets_tag_count.(:dfm_jit) >= 1
        :erlang.garbage_collect()
        :ok = GPU.sync()
        :ok = GPU.free_pooled_memory()
        {:ok, mem_after_ct_sub} = GPU.memory_info()
        assert mem_after_ct_sub.live_bytes - mem_before_ct_sub.live_bytes < 512 * 1024

        # Fallback-only :shape_spec guards (e.g. reduced QR inside a builtin fallback) MUST
        # propagate into outer plan.domain_guards so dynamic JIT specializes statically on
        # aspect-ratio flip instead of raising inside runtime fallback.
        :ok = DarkFlameMaster.clear_cache()

        qr_fb_fun = fn a, b, c ->
          res =
            Builtin.invoke(
              :inplace_elem_binary_group,
              [a, b],
              Nx.to_template(a),
              %{ops: [:add]},
              in_place: [{0, 0, :strict}],
              fallback: fn x, y ->
                {q, r} = Nx.LinAlg.qr(Nx.add(x, y))
                Nx.add(Nx.dot(q, r), 10.0)
              end
            )

          Nx.add(res, Nx.reshape(Nx.slice(c, [0], [1]), {1, 1}))
        end

        qr_fb_plan =
          Dynamic.compile_plan(
            qr_fb_fun,
            [
              DarkFlameMaster.dyn({:m, 8}, :f32),
              DarkFlameMaster.dyn({:m, 8}, :f32),
              Nx.to_template(s0)
            ],
            device: :gpu,
            metal4_native: :auto
          )

        assert Enum.any?(
                 qr_fb_plan.domain_guards,
                 &DarkFlameMaster.Dynamic.Exec.shape_specialization_guard?/1
               )

        j_qr_fb =
          DarkFlameMaster.jit(qr_fb_fun,
            device: :gpu,
            metal4_native: :auto,
            dynamic: [{0, 0, :m}, {1, 0, :m}]
          )

        s0_first = s0 |> Nx.slice([0], [1]) |> Nx.squeeze() |> Nx.to_number()

        for m <- [12, 4] do
          a_h =
            Nx.iota({m, 8}, type: :f32, backend: Nx.BinaryBackend)
            |> Nx.divide(m * 8.0)
            |> Nx.add(Nx.eye({m, 8}, type: :f32, backend: Nx.BinaryBackend))

          b_h = Nx.broadcast(Nx.tensor(0.25, type: :f32, backend: Nx.BinaryBackend), {m, 8})
          a_g = Nx.backend_transfer(a_h, {Backend, device: :gpu})
          b_g = Nx.backend_transfer(b_h, {Backend, device: :gpu})

          # Pass borrowed_s0 (from_pointer GPU view) so Metal 4 returns :metal4_unsupported at
          # runtime, forcing the QR fallback (+10.0 distinguishes QR fallback from fast a + b!).
          qr_fb_before = GPU.metal4_bridge_info().fallback_count
          got_qr = j_qr_fb.(a_g, b_g, borrowed_s0)
          assert GPU.metal4_bridge_info().fallback_count > qr_fb_before

          expected_qr = Nx.add(Nx.add(a_h, b_h), 10.0 + s0_first)
          assert_close_lists(host_list(got_qr), host_list(expected_qr), 1.0e-3)
        end

        # Nx.Defn :alloc_mode option MUST be validated upfront (independent of embedded GPU.from_binary)
        # and isolated in ETS cache keys; GPU.from_binary/2 MUST also validate :alloc_mode before context/1.
        :ok = DarkFlameMaster.clear_cache()

        assert_raise ArgumentError, ~r/invalid :alloc_mode/, fn ->
          GPU.from_binary(<<1, 2, 3, 4>>, device_id: 99, alloc_mode: :bogus)
        end

        pure_alloc_fun = fn x -> Nx.add(x, x) end

        x_alloc_g =
          Nx.tensor([10.0, 20.0, 30.0, 40.0], type: :f32, backend: Nx.BinaryBackend)
          |> Nx.backend_transfer({Backend, device: :gpu})

        assert_raise ArgumentError, ~r/invalid :alloc_mode/, fn ->
          Nx.Defn.jit_apply(pure_alloc_fun, [x_alloc_g],
            compiler: DarkFlameMaster,
            device: :gpu,
            alloc_mode: :bogus
          )
        end

        defn_alloc_fun = fn x ->
          Nx.add(x, Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32, backend: Nx.BinaryBackend))
        end

        :ok = GPU.sync()
        :ok = GPU.free_pooled_memory()
        {:ok, mem_pw0} = GPU.memory_info()

        got_pw =
          Nx.Defn.jit_apply(defn_alloc_fun, [x_alloc_g],
            compiler: DarkFlameMaster,
            device: :gpu,
            alloc_mode: :persistent_weight
          )

        :ok = GPU.sync()
        {:ok, mem_pw1} = GPU.memory_info()

        # :persistent_weight uploads the 16B embedded constant into page-aligned (>= 16 KiB) storage
        assert mem_pw1.live_bytes - mem_pw0.live_bytes >= 16_384

        got_def =
          Nx.Defn.jit_apply(defn_alloc_fun, [x_alloc_g],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        assert_close_lists(host_list(got_pw), [11.0, 22.0, 33.0, 44.0])
        assert_close_lists(host_list(got_def), [11.0, 22.0, 33.0, 44.0])
        assert ets_tag_count.(:dfm_defn_plan) == 2

        # User runtime_call rc_opts maps carrying :group_id / :io_ref keys MUST NOT be rewritten
        # by canonicalize_graph_for_hash/1, preventing :m4_builtin_fallback_plan cache collisions,
        # while compiler-owned :group_id refs and :io_call :io_ref counters still canonicalize identically.
        :ok = DarkFlameMaster.clear_cache()

        mk_rc_meta_fun = fn gid, ior ->
          fn a, b ->
            Builtin.invoke(
              :inplace_elem_binary_group,
              [a, b],
              Nx.to_template(a),
              %{ops: [:add]},
              in_place: [{0, 0, :strict}],
              fallback: fn x, y ->
                sum = Nx.add(x, y)
                sum = Nx.io_call(sum, :meta_io_order, &Function.identity/1)

                Nx.runtime_call(
                  Nx.to_template(sum),
                  sum,
                  [meta: %{group_id: gid, io_ref: ior}],
                  &__MODULE__.runtime_call_meta_add/2
                )
              end
            )
          end
        end

        mk_inlined_meta_graph = fn gid, ior ->
          {g, _} =
            Dynamic.build_graph(
              fn x, y ->
                sum = Nx.add(x, y)
                sum = Nx.io_call(sum, :meta_io_order, &Function.identity/1)

                Nx.runtime_call(
                  Nx.to_template(sum),
                  sum,
                  [meta: %{group_id: gid, io_ref: ior}],
                  &__MODULE__.runtime_call_meta_add/2
                )
              end,
              [Nx.to_template(s0), Nx.to_template(d0)],
              device: :gpu
            )

          g
        end

        g_meta_base_a = mk_inlined_meta_graph.(7, 11)
        g_meta_base_b = mk_inlined_meta_graph.(7, 11)
        g_meta_gid_only = mk_inlined_meta_graph.(9, 11)
        g_meta_ior_only = mk_inlined_meta_graph.(7, 23)

        assert DynamicMetal4.hash_canonical_graph(g_meta_base_a) ==
                 DynamicMetal4.hash_canonical_graph(g_meta_base_b)

        # Vary :group_id alone (fixed :io_ref) AND vary :io_ref alone (fixed :group_id)
        assert DynamicMetal4.hash_canonical_graph(g_meta_base_a) !=
                 DynamicMetal4.hash_canonical_graph(g_meta_gid_only)

        assert DynamicMetal4.hash_canonical_graph(g_meta_base_a) !=
                 DynamicMetal4.hash_canonical_graph(g_meta_ior_only)

        assert DynamicMetal4.hash_canonical_graph(g_meta_gid_only) !=
                 DynamicMetal4.hash_canonical_graph(g_meta_ior_only)

        j_meta_base =
          DarkFlameMaster.jit(mk_rc_meta_fun.(7, 11), device: :gpu, metal4_native: :auto)

        j_meta_gid =
          DarkFlameMaster.jit(mk_rc_meta_fun.(9, 11), device: :gpu, metal4_native: :auto)

        j_meta_ior =
          DarkFlameMaster.jit(mk_rc_meta_fun.(7, 23), device: :gpu, metal4_native: :auto)

        got_meta_base = j_meta_base.(borrowed_s0, d0_gpu)
        got_meta_gid = j_meta_gid.(borrowed_s0, d0_gpu)
        got_meta_ior = j_meta_ior.(borrowed_s0, d0_gpu)

        assert_close_lists(host_list(got_meta_base), host_list(Nx.add(Nx.add(s0, d0), 23.75)))
        assert_close_lists(host_list(got_meta_gid), host_list(Nx.add(Nx.add(s0, d0), 29.75)))
        assert_close_lists(host_list(got_meta_ior), host_list(Nx.add(Nx.add(s0, d0), 26.75)))
        assert ets_tag_count.(:m4_builtin_fallback_plan) == 3

        # Capture-free segmented GPU JIT plan and top_k GPU plan under metal4_native: :auto
        # MUST remain ETS-cacheable (compiler-internal :group_id refs must not disable caching).
        :ok = DarkFlameMaster.clear_cache()

        seg_jit_fun = fn x ->
          y = Nx.add(x, 1.0)
          y = Nx.io_call(y, :capture_free_seg_jit, &Function.identity/1)
          Nx.multiply(y, 2.0)
        end

        seg_jit_in = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32, backend: Nx.BinaryBackend)
        seg_jit_gpu = Nx.backend_transfer(seg_jit_in, {Backend, device: :gpu})
        seg_jit_fn = DarkFlameMaster.jit(seg_jit_fun, device: :gpu, metal4_native: :auto)
        assert host_list(seg_jit_fn.(seg_jit_gpu)) == [4.0, 6.0, 8.0, 10.0]

        seg_jit_entries_1 =
          :ets.tab2list(:dark_flame_master_kernel_cache)
          |> Enum.filter(fn {k, _v} -> is_tuple(k) and elem(k, 0) == :dfm_jit end)

        assert length(seg_jit_entries_1) == 1
        assert host_list(seg_jit_fn.(seg_jit_gpu)) == [4.0, 6.0, 8.0, 10.0]

        seg_jit_entries_2 =
          :ets.tab2list(:dark_flame_master_kernel_cache)
          |> Enum.filter(fn {k, _v} -> is_tuple(k) and elem(k, 0) == :dfm_jit end)

        assert seg_jit_entries_2 == seg_jit_entries_1

        topk_plan =
          Dynamic.compile_plan(
            fn x ->
              {v, _i} = Nx.top_k(x, k: 2)
              v
            end,
            [Nx.template({8}, :f32)],
            device: :gpu,
            metal4_native: :auto
          )

        assert Map.get(topk_plan, :cache_plan?, true) == true

        # Scalar-only embedded input in a builtin fallback whose bytes match an uploaded embedded
        # tensor in the outer graph must NOT be stripped to <<>> before scalar extraction.
        :ok = DarkFlameMaster.clear_cache()
        emb_vec = Nx.tensor([2.5], type: :f32, backend: Nx.BinaryBackend)
        emb_scalar = Nx.tensor(2.5, type: :f32, backend: Nx.BinaryBackend)

        scalar_reuse_fb_fun = fn a, b ->
          out =
            Builtin.invoke(
              :inplace_elem_binary_group,
              [a, b],
              Nx.to_template(a),
              %{ops: [:add]},
              in_place: [{0, 0, :strict}],
              fallback: fn x, y ->
                sum = Nx.add(x, y)
                # Construct a 0D %Nx.Defn.Expr{op: :tensor} node so it lowers as an :embedded
                # scalar-only input (in Codegen.GPU.scalar_only_input_ids/1) rather than folding
                # to a :constant node, with exact bytes matching outer emb_vec.
                emb_sc_expr = %Nx.Tensor{
                  data: %Nx.Defn.Expr{
                    id: make_ref(),
                    op: :tensor,
                    args: [emb_scalar],
                    context: x.data.context
                  },
                  type: {:f, 32},
                  shape: {},
                  names: []
                }

                DarkFlameMaster.mojo_kernel(
                  [sum],
                  name: "m4_fb_scalar_reuse_mul",
                  scalars: [emb_sc_expr],
                  output: Nx.template({4096}, :f32),
                  grid_dim: {16, 1, 1},
                  block_dim: {256, 1, 1},
                  gpu: """
                  def m4_fb_scalar_reuse_mul(
                      src: Pointer[Float32, ImmAnyOrigin],
                      dst: Pointer[Float32, MutAnyOrigin],
                      scale: Float32,
                  ):
                      var i = Int(block_dim.x * block_idx.x + thread_idx.x)
                      if i < 4096:
                          dst[unsafe_offset=i] = src[unsafe_offset=i] * scale
                  """
                )
              end
            )

          Nx.add(out, emb_vec)
        end

        inlined_scalar_graph =
          DarkFlameMaster.Graph.from_expr(
            Nx.Defn.debug_expr_apply(scalar_reuse_fb_fun, [Nx.to_template(s0), Nx.to_template(d0)]),
            Dynamic.normalize_opts!(device: :gpu) |> Keyword.put(:inline_builtins, true)
          )

        assert MapSet.size(
                 DarkFlameMaster.Codegen.GPU.scalar_only_input_ids(inlined_scalar_graph)
               ) ==
                 1

        c_scalar_fb =
          DarkFlameMaster.compile(
            scalar_reuse_fb_fun,
            [Nx.to_template(s0), Nx.to_template(d0)],
            device: :gpu,
            metal4_native: :auto
          )

        scalar_fb_before = GPU.metal4_bridge_info().fallback_count
        got_scalar_fb = c_scalar_fb.(borrowed_s0, d0_gpu)
        assert GPU.metal4_bridge_info().fallback_count > scalar_fb_before
        expected_scalar_fb = Nx.add(Nx.multiply(Nx.add(s0, d0), 2.5), 2.5)
        assert_close_lists(host_list(got_scalar_fb), host_list(expected_scalar_fb))

        # Host callback closure capturing a GPU tensor (sole live owner inside the compiled fallback,
        # never round-tripped through term_to_binary) must survive GC, read exact tensor VALUES,
        # and NEVER be cached in global ETS.
        :ok = DarkFlameMaster.clear_cache()

        build_io_gpu_cap = fn ->
          local_gpu_pin = Nx.backend_transfer(captured, {Backend, device: :gpu})

          io_gpu_cap_fun = fn a, b ->
            Builtin.invoke(
              :inplace_elem_binary_group,
              [a, b],
              Nx.to_template(a),
              %{ops: [:add]},
              in_place: [{0, 0, :strict}],
              fallback: fn x, y ->
                sum = Nx.add(x, y)

                Nx.io_call(sum, :io_gpu_cap_probe, fn t ->
                  vals =
                    local_gpu_pin
                    |> Nx.backend_copy(Nx.BinaryBackend)
                    |> Nx.to_flat_list()

                  send(test_pid, {:io_cap_seen, t.shape, vals})
                end)
              end
            )
          end

          DarkFlameMaster.compile(
            io_gpu_cap_fun,
            [Nx.to_template(s0), Nx.to_template(d0)],
            device: :gpu,
            metal4_native: :auto
          )
        end

        io_cap_compiled = build_io_gpu_cap.()
        :erlang.garbage_collect()
        :ok = GPU.sync()

        io_fb_before = GPU.metal4_bridge_info().fallback_count
        got_io_cap = io_cap_compiled.(borrowed_s0, d0_gpu)
        assert GPU.metal4_bridge_info().fallback_count > io_fb_before
        assert_close_lists(host_list(got_io_cap), host_list(Nx.add(s0, d0)))
        assert_receive {:io_cap_seen, {4096}, seen_gpu_vals}
        assert_close_lists(seen_gpu_vals, host_list(captured))

        assert :miss =
                 DarkFlameMaster.Coordinator.cache_get({:m4_uncached_fallback_cache, :full})

        # Host callback closure capturing ONLY a bare GPU.from_binary/2 NIF ref (no captured binary)
        # must survive GC, read exact bytes back via GPU.to_binary/2, and NEVER pin in global ETS.
        :ok = DarkFlameMaster.clear_cache()
        raw_bin = for i <- 0..255, into: <<>>, do: <<rem(i * 7 + 3, 256)>>
        raw_len = byte_size(raw_bin)

        build_io_bare_ref = fn ->
          {:ok, raw_ref} = GPU.from_binary(raw_bin, device_id: 0)

          io_bare_ref_fun = fn a, b ->
            Builtin.invoke(
              :inplace_elem_binary_group,
              [a, b],
              Nx.to_template(a),
              %{ops: [:add]},
              in_place: [{0, 0, :strict}],
              fallback: fn x, y ->
                sum = Nx.add(x, y)

                Nx.io_call(sum, :io_bare_ref_probe, fn t ->
                  {:ok, got_raw_bin} = GPU.to_binary(raw_ref, raw_len)
                  send(test_pid, {:io_bare_ref_seen, t.shape, got_raw_bin})
                end)
              end
            )
          end

          DarkFlameMaster.compile(
            io_bare_ref_fun,
            [Nx.to_template(s0), Nx.to_template(d0)],
            device: :gpu,
            metal4_native: :auto
          )
        end

        io_bare_ref_compiled = build_io_bare_ref.()
        :erlang.garbage_collect()
        :ok = GPU.sync()

        bare_fb_before = GPU.metal4_bridge_info().fallback_count
        got_bare_ref = io_bare_ref_compiled.(borrowed_s0, d0_gpu)
        assert GPU.metal4_bridge_info().fallback_count > bare_fb_before
        assert_close_lists(host_list(got_bare_ref), host_list(Nx.add(s0, d0)))
        assert_receive {:io_bare_ref_seen, {4096}, ^raw_bin}

        assert :miss =
                 DarkFlameMaster.Coordinator.cache_get({:m4_uncached_fallback_cache, :full})

        # Keep s0_gpu explicitly alive past the final borrowed_s0 call (prevents UAF on GC).
        assert_close_lists(host_list(s0_gpu), host_list(s0))
      end
    end

    test "uncached Metal 4 fallback cache epoch check never resurrects entries cleared concurrently" do
      cache_key = {:m4_uncached_fallback_cache, :full}
      :ok = DarkFlameMaster.clear_cache()

      ref1 = make_ref()

      assert {:ok_entry, 1} =
               DarkFlameMaster.Dynamic.Metal4.fetch_or_store_uncached_fallback(
                 cache_key,
                 ref1,
                 fn -> {:ok_entry, 1} end
               )

      assert {:ok, {epoch1, [{^ref1, {:ok_entry, 1}}]}} =
               DarkFlameMaster.Coordinator.cache_get(cache_key)

      assert is_reference(epoch1)

      assert {:ok, {:ok_entry, 1}} =
               DarkFlameMaster.Dynamic.Metal4.lookup_uncached_fallback(cache_key, ref1)

      # Concurrent clear_cache/0 during build_fn MUST NOT resurrect ref1 or insert stale ref2.
      ref2 = make_ref()

      assert {:ok_entry, 2} =
               DarkFlameMaster.Dynamic.Metal4.fetch_or_store_uncached_fallback(
                 cache_key,
                 ref2,
                 fn ->
                   :ok = DarkFlameMaster.clear_cache()
                   {:ok_entry, 2}
                 end
               )

      assert :miss = DarkFlameMaster.Coordinator.cache_get(cache_key)
      assert :miss = DarkFlameMaster.Dynamic.Metal4.lookup_uncached_fallback(cache_key, ref2)

      # Concurrent clear_cache/0 when cache_key started absent MUST NOT insert stale ref3.
      ref3 = make_ref()

      assert {:ok_entry, 3} =
               DarkFlameMaster.Dynamic.Metal4.fetch_or_store_uncached_fallback(
                 cache_key,
                 ref3,
                 fn ->
                   :ok = DarkFlameMaster.clear_cache()
                   {:ok_entry, 3}
                 end
               )

      assert :miss = DarkFlameMaster.Coordinator.cache_get(cache_key)

      # Concurrent clear_cache_tag/1 starting from an ABSENT cache state invalidates the
      # freshly created tag epoch and prevents inserting stale ref3b.
      ref3b = make_ref()

      assert {:ok_entry, :tag_absent} =
               DarkFlameMaster.Dynamic.Metal4.fetch_or_store_uncached_fallback(
                 cache_key,
                 ref3b,
                 fn ->
                   :ok = DarkFlameMaster.Coordinator.clear_cache_tag(:m4_uncached_fallback_cache)
                   {:ok_entry, :tag_absent}
                 end
               )

      assert :miss = DarkFlameMaster.Coordinator.cache_get(cache_key)
      assert :miss = DarkFlameMaster.Dynamic.Metal4.lookup_uncached_fallback(cache_key, ref3b)

      # Concurrent clear_cache_tag/1 also invalidates an existing entry's epoch and prevents resurrection.
      ref4 = make_ref()

      assert {:ok_entry, 4} =
               DarkFlameMaster.Dynamic.Metal4.fetch_or_store_uncached_fallback(
                 cache_key,
                 ref4,
                 fn -> {:ok_entry, 4} end
               )

      assert {:ok, {_epoch4, [{^ref4, {:ok_entry, 4}}]}} =
               DarkFlameMaster.Coordinator.cache_get(cache_key)

      ref5 = make_ref()

      assert {:ok_entry, 5} =
               DarkFlameMaster.Dynamic.Metal4.fetch_or_store_uncached_fallback(
                 cache_key,
                 ref5,
                 fn ->
                   :ok = DarkFlameMaster.Coordinator.clear_cache_tag(:m4_uncached_fallback_cache)
                   {:ok_entry, 5}
                 end
               )

      assert :miss = DarkFlameMaster.Coordinator.cache_get(cache_key)

      # Lock-free lookup MUST treat any stale-epoch cache row as :miss (zero post-clear visibility
      # window) both when the epoch sentinel is absent and when a newer live epoch is installed.
      stale_epoch = make_ref()
      stale_ref = make_ref()
      DarkFlameMaster.Coordinator.cache_put(cache_key, {stale_epoch, [{stale_ref, :stale}]})
      assert :miss = DarkFlameMaster.Dynamic.Metal4.lookup_uncached_fallback(cache_key, stale_ref)

      live_epoch = make_ref()

      DarkFlameMaster.Coordinator.cache_put(
        {:m4_uncached_fallback_cache, {:epoch, :full}},
        live_epoch
      )

      assert :miss = DarkFlameMaster.Dynamic.Metal4.lookup_uncached_fallback(cache_key, stale_ref)

      # Ordinary heap/literal strings like print_value(x, label: "loss") remain ETS-cached
      # (only refc binaries > 64 bytes or non-byte-aligned sub-bitstrings disable GPU caching).
      small_label = "loss"
      big_bin = :binary.copy(<<1>>, 128)
      refute DarkFlameMaster.Dynamic.Metal4.term_has_embedded_gpu_handle?(fn -> small_label end)
      refute DarkFlameMaster.Dynamic.Metal4.term_has_embedded_gpu_handle?(embedded: "loss")
      assert DarkFlameMaster.Dynamic.Metal4.term_has_embedded_gpu_handle?({:embedded, make_ref()})
      assert DarkFlameMaster.Dynamic.Metal4.term_has_embedded_gpu_handle?(fn -> big_bin end)

      refute DarkFlameMaster.Dynamic.Metal4.term_has_embedded_gpu_handle?(
               fn -> big_bin end,
               false
             )

      :ok = DarkFlameMaster.clear_cache()

      pv_plan =
        DarkFlameMaster.Dynamic.compile_plan(
          fn x -> Nx.Defn.Kernel.print_value(x, label: "loss") end,
          [Nx.template({4}, :f32)],
          device: :cpu
        )

      assert Map.get(pv_plan, :cache_plan?, true) == true

      :ok = DarkFlameMaster.clear_cache()
    end
  end
end
