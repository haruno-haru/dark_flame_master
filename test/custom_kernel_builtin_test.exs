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

  defp to_gpu(t), do: Nx.backend_transfer(t, {Backend, device: :gpu})
  defp host_t(v, type \\ :f32), do: Nx.tensor(v, type: type, backend: Nx.BinaryBackend)
  defp iota_t(shape, type \\ :f32), do: Nx.iota(shape, type: type, backend: Nx.BinaryBackend)

  defp compile_m4(fun, ts, opts \\ []) do
    DarkFlameMaster.compile(fun, ts, Keyword.merge([device: :gpu, metal4_native: true], opts))
  end

  defp ptr_of(t) do
    {:ok, addr, _} = GPU.to_pointer(t.data.ref, sync: false)
    addr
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

    test "preserves builtin node on GPU, grants multi-state donation, and inlines on CPU or inline_builtins: true" do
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
        compiled = compile_m4(fun, [td, td, t, t])

        s0_host = iota_t({n}) |> Nx.add(1.0)
        s1_host = iota_t({n}) |> Nx.multiply(0.5) |> Nx.add(2.0)
        d0_host = iota_t({n}) |> Nx.multiply(0.25)
        d1_host = Nx.broadcast(host_t(1.5), {n})

        {ref0, ref1} = fun.(s0_host, s1_host, d0_host, d1_host)
        {ref0_list, ref1_list} = {host_list(ref0), host_list(ref1)}
        {g_d0, g_d1} = {to_gpu(d0_host), to_gpu(d1_host)}

        # 1. Both states uniquely owned & donated -> 0 COPY_BYTES executed (2 dispatches), 0 allocations
        {g_s0, g_s1} = {Nx.donatable(to_gpu(s0_host)), Nx.donatable(to_gpu(s1_host))}
        info0 = GPU.metal4_bridge_info()
        {:ok, mem0} = GPU.memory_info()

        {o0, o1} = compiled.(g_s0, g_s1, g_d0, g_d1)

        info1 = GPU.metal4_bridge_info()
        {:ok, mem1} = GPU.memory_info()

        assert info1.dispatch_count - info0.dispatch_count == 2
        assert mem1.alloc_seq - mem0.alloc_seq == 0
        assert_close_lists(host_list(o0), ref0_list)
        assert_close_lists(host_list(o1), ref1_list)

        # 2. State 0 donated, state 1 shared via live zero-copy alias -> 1 COPY_BYTES (3 dispatches)
        g_s1_shared = to_gpu(s1_host)
        g_s1_alias = Nx.reshape(g_s1_shared, {1, n})

        info2 = GPU.metal4_bridge_info()

        {o0_b, o1_b} =
          compiled.(Nx.donatable(to_gpu(s0_host)), Nx.donatable(g_s1_shared), g_d0, g_d1)

        assert GPU.metal4_bridge_info().dispatch_count - info2.dispatch_count == 3
        assert_close_lists(host_list(o0_b), ref0_list)
        assert_close_lists(host_list(o1_b), ref1_list)
        assert_close_lists(host_list(g_s1_shared), host_list(s1_host))
        assert_close_lists(host_list(g_s1_alias), host_list(s1_host))

        # 3. Non-donatable templates -> 4 dispatches, both inputs untouched
        non_don_compiled = compile_m4(fun, [t, t, t, t])
        {g_s0_nd, g_s1_nd} = {to_gpu(s0_host), to_gpu(s1_host)}
        info6 = GPU.metal4_bridge_info()
        {o0_d, o1_d} = non_don_compiled.(g_s0_nd, g_s1_nd, g_d0, g_d1)
        assert GPU.metal4_bridge_info().dispatch_count - info6.dispatch_count == 4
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

        s0_h = iota_t({16}) |> Nx.add(1.0)
        s1_h = iota_t({4, 8}, :bf16) |> Nx.multiply(host_t(0.25, :bf16))
        d0_h = host_t(2.5)
        d1_h = Nx.broadcast(host_t(2.0, :bf16), {4, 8})
        {ref0, ref1} = mixed_fun.(s0_h, s1_h, d0_h, d1_h)

        compiled_mixed =
          compile_m4(mixed_fun, [
            Nx.donatable(Nx.template({16}, :f32)),
            Nx.donatable(Nx.template({4, 8}, :bf16)),
            Nx.template({}, :f32),
            Nx.template({4, 8}, :bf16)
          ])

        {m0, m1} =
          compiled_mixed.(
            Nx.donatable(to_gpu(s0_h)),
            Nx.donatable(to_gpu(s1_h)),
            to_gpu(d0_h),
            to_gpu(d1_h)
          )

        assert_close_lists(host_list(m0), host_list(ref0), 1.0e-4)
        assert_close_lists(host_list(m1), host_list(ref1), 1.0e-2)

        # Intermediate scratch states + dynamic shape unification on Metal 4
        mid_fun = fn x0, x1, d0, d1 ->
          {u0, u1} =
            Builtin.inplace_elem_binary_group([Nx.add(x0, 1.0), Nx.multiply(x1, 2.0)], [d0, d1],
              ops: [:add, :subtract]
            )

          Nx.add(u0, u1)
        end

        t16 = Nx.template({16}, :f32)
        compiled_mid = compile_m4(mid_fun, [t16, t16, t16, t16])
        x0_h = iota_t({16})
        x1_h = iota_t({16}) |> Nx.add(3.0)
        v0_h = Nx.broadcast(host_t(0.5), {16})
        v1_h = Nx.broadcast(host_t(1.5), {16})

        assert_close_lists(
          host_list(compiled_mid.(to_gpu(x0_h), to_gpu(x1_h), to_gpu(v0_h), to_gpu(v1_h))),
          host_list(mid_fun.(x0_h, x1_h, v0_h, v1_h))
        )

        dyn_jit =
          DarkFlameMaster.jit(mixed_fun,
            device: :gpu,
            metal4_native: true,
            dynamic: [{0, 0, :n}, {1, 0, :n}, {2, 0, :n}, {3, 0, :n}]
          )

        for len <- [8, 32] do
          {a0, a1} = {iota_t({len}) |> Nx.add(1.0), iota_t({len}) |> Nx.add(2.0)}
          {b0, b1} = {Nx.broadcast(host_t(3.0), {len}), Nx.broadcast(host_t(0.5), {len})}
          {r0, r1} = mixed_fun.(a0, a1, b0, b1)
          info_a = GPU.metal4_bridge_info()

          {go0, go1} =
            dyn_jit.(Nx.donatable(to_gpu(a0)), Nx.donatable(to_gpu(a1)), to_gpu(b0), to_gpu(b1))

          assert GPU.metal4_bridge_info().dispatch_count - info_a.dispatch_count == 2
          assert_close_lists(host_list(go0), host_list(r0))
          assert_close_lists(host_list(go1), host_list(r1))
        end

        # Eager Backend.block on GPU with donation: zero output allocation & pointer reuse
        {eg_s0, eg_s1} = {Nx.donatable(to_gpu(x0_h)), Nx.donatable(to_gpu(x1_h))}
        {eg_v0, eg_v1} = {to_gpu(v0_h), to_gpu(v1_h)}
        {eg_s0_addr, eg_s1_addr} = {ptr_of(eg_s0), ptr_of(eg_s1)}
        :ok = GPU.sync()
        {:ok, mem_eg0} = GPU.memory_info()
        info_eg0 = GPU.metal4_bridge_info()
        {eg_o0, eg_o1} = mixed_fun.(eg_s0, eg_s1, eg_v0, eg_v1)
        :ok = GPU.sync()
        {:ok, mem_eg1} = GPU.memory_info()
        assert GPU.metal4_bridge_info().dispatch_count - info_eg0.dispatch_count == 2

        assert mem_eg1.alloc_seq == mem_eg0.alloc_seq and ptr_of(eg_o0) == eg_s0_addr and
                 ptr_of(eg_o1) == eg_s1_addr

        {eg_r0, eg_r1} = mixed_fun.(x0_h, x1_h, v0_h, v1_h)
        assert_close_lists(host_list(eg_o0), host_list(eg_r0))
        assert_close_lists(host_list(eg_o1), host_list(eg_r1))

        # Non-strict Metal 4 plan stores pure-data inlined fallback graph (zero closures)
        embedded_w = iota_t({16}) |> Nx.add(1.0)

        auto_plan =
          Dynamic.compile_plan(
            fn a0, a1, b0, b1 ->
              {o0, o1} = mixed_fun.(a0, a1, b0, b1)
              {Nx.add(o0, embedded_w), o1}
            end,
            [t16, t16, t16, t16],
            device: :gpu,
            metal4_native: :auto
          )

        assert {:uncached_full_plan, fb_blob, _fb_opts, _ref} = auto_plan.fallback_ref
        refute Graph.has_builtin_custom_kernels?(:erlang.binary_to_term(fb_blob))
        assert map_size(auto_plan.reused_fallback_handles) == 1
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
        {s0, s1} = {iota_t({16}) |> Nx.add(1.0), iota_t({16}) |> Nx.add(2.0)}
        {d0, d1} = {Nx.broadcast(host_t(0.5), {16}), Nx.broadcast(host_t(2.0), {16})}

        {ref0, ref1} = fun.(s0, s1, d0, d1)

        {mo0, mo1} =
          compile_m4(fun, [t, t, t, t], metal4_native: false).(
            to_gpu(s0),
            to_gpu(s1),
            to_gpu(d0),
            to_gpu(d1)
          )

        assert_close_lists(host_list(mo0), host_list(ref0))
        assert_close_lists(host_list(mo1), host_list(ref1))

        # Unregistered builtin with metal4_native: :auto automatically re-lowers to Mojo GPU
        unk_ref = unk_fun.(s0, d0)
        unk_out = compile_m4(unk_fun, [t, t], metal4_native: :auto).(to_gpu(s0), to_gpu(d0))
        assert_close_lists(host_list(unk_out), host_list(unk_ref))

        defn_unk_out =
          Nx.Defn.jit_apply(unk_fun, [to_gpu(s0), to_gpu(d0)],
            compiler: DarkFlameMaster,
            device: :gpu,
            metal4_native: :auto
          )

        assert_close_lists(host_list(defn_unk_out), host_list(unk_ref))

        # Builtin fallback containing Nx.io_call routes to segmented compilation cleanly
        parent = self()

        io_builtin_fun = fn a, b ->
          Builtin.invoke(:unregistered_io_callback_builtin, [a, b], Nx.to_template(a), %{},
            fallback: fn x, y ->
              sum = Nx.add(x, y)

              Nx.io_call(sum, :builtin_io_seen, fn val ->
                send(parent, {:builtin_io_seen, host_list(val)})
              end)
            end
          )
        end

        io_ref = Nx.add(s0, d0)

        for m4_opt <- [false, :auto] do
          io_out =
            compile_m4(io_builtin_fun, [t, t], metal4_native: m4_opt).(to_gpu(s0), to_gpu(d0))

          assert_close_lists(host_list(io_out), host_list(io_ref))
          assert_receive {:builtin_io_seen, seen_vals}
          assert_close_lists(seen_vals, host_list(io_ref))
        end
      end
    end

    @tag :gpu
    test "uncached Metal 4 builtin fallback caches handle-free templates, purges on clear_cache/0, and guards epochs" do
      cache_key = {:m4_uncached_fallback_cache, :full}
      :ok = DarkFlameMaster.clear_cache()

      # Epoch guard: concurrent clear_cache/0 and clear_cache_tag/1 must never resurrect stale entries
      ref1 = make_ref()

      assert {:ok_entry, 1} =
               DynamicMetal4.fetch_or_store_uncached_fallback(cache_key, ref1, fn ->
                 {:ok_entry, 1}
               end)

      assert {:ok, {:ok_entry, 1}} = DynamicMetal4.lookup_uncached_fallback(cache_key, ref1)

      ref2 = make_ref()

      assert {:ok_entry, 2} =
               DynamicMetal4.fetch_or_store_uncached_fallback(cache_key, ref2, fn ->
                 :ok = DarkFlameMaster.clear_cache()
                 {:ok_entry, 2}
               end)

      assert :miss = DarkFlameMaster.Coordinator.cache_get(cache_key)
      assert :miss = DynamicMetal4.lookup_uncached_fallback(cache_key, ref2)

      ref3 = make_ref()

      assert {:ok_entry, 3} =
               DynamicMetal4.fetch_or_store_uncached_fallback(cache_key, ref3, fn ->
                 :ok = DarkFlameMaster.Coordinator.clear_cache_tag(:m4_uncached_fallback_cache)
                 {:ok_entry, 3}
               end)

      assert :miss = DarkFlameMaster.Coordinator.cache_get(cache_key)

      stale_ref = make_ref()
      DarkFlameMaster.Coordinator.cache_put(cache_key, {make_ref(), [{stale_ref, :stale}]})
      assert :miss = DynamicMetal4.lookup_uncached_fallback(cache_key, stale_ref)

      # Small heap labels stay cacheable; embedded GPU handles and large refc binaries do not
      small_label = "loss"
      big_bin = :binary.copy(<<1>>, 128)
      refute DynamicMetal4.term_has_embedded_gpu_handle?(fn -> small_label end)
      assert DynamicMetal4.term_has_embedded_gpu_handle?({:embedded, make_ref()})
      assert DynamicMetal4.term_has_embedded_gpu_handle?(fn -> big_bin end)

      if metal4_enabled?() and not shader_validation_enabled?() do
        :ok = DarkFlameMaster.clear_cache()

        captured = iota_t({4096}) |> Nx.multiply(1.0e-3)
        s0 = iota_t({4096}) |> Nx.multiply(2.0e-3)
        d0 = Nx.broadcast(host_t(0.5), {4096})

        fb_fun = fn a, b ->
          Builtin.inplace_elem_binary_group([a], [b], op: :add) |> Nx.add(captured)
        end

        ref = fb_fun.(s0, d0)
        {s0_gpu, d0_gpu} = {to_gpu(s0), to_gpu(d0)}

        borrowed_s0 =
          Nx.from_pointer({Backend, device: :gpu}, Nx.to_pointer(s0_gpu), :f32, {4096})

        compiled =
          compile_m4(fb_fun, [Nx.to_template(s0), Nx.to_template(d0)], metal4_native: :auto)

        fb_before = GPU.metal4_bridge_info().fallback_count
        got1 = compiled.(borrowed_s0, d0_gpu)
        assert GPU.metal4_bridge_info().fallback_count > fb_before
        assert_close_lists(host_list(got1), host_list(ref))

        assert {:ok, {_epoch, cached_entries}} = DarkFlameMaster.Coordinator.cache_get(cache_key)
        assert length(cached_entries) == 1

        got_hit = compiled.(borrowed_s0, d0_gpu)
        assert_close_lists(host_list(got_hit), host_list(ref))
        assert {:ok, {_, ^cached_entries}} = DarkFlameMaster.Coordinator.cache_get(cache_key)

        :ok = DarkFlameMaster.clear_cache()
        assert :miss = DarkFlameMaster.Coordinator.cache_get(cache_key)

        got2 = compiled.(borrowed_s0, d0_gpu)
        assert_close_lists(host_list(got2), host_list(ref))
        assert_close_lists(host_list(s0_gpu), host_list(s0))
      end

      :ok = DarkFlameMaster.clear_cache()
    end
  end
end
