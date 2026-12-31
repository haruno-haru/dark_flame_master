defmodule DarkFlameMaster.Metal4PlanInspectTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.{Backend, GPU, Metal4Plan}
  alias DarkFlameMaster.GPU.BufferChecks
  alias DarkFlameMaster.Metal4Plan.Inspect, as: PlanInspect

  defp make_plan(abi, flags, cmds) do
    hdr =
      <<0x344D4644::unsigned-little-32, abi::unsigned-little-32, length(cmds)::unsigned-little-32,
        flags::unsigned-little-32, 1024::unsigned-little-64>>

    zero_arg = :binary.copy(<<0>>, 24)

    cmd_bins =
      Enum.map(cmds, fn {kid, args} ->
        arg_bins =
          Enum.map(args, fn {space, aflags, slot, off, len} ->
            <<space::unsigned-8, aflags::unsigned-8, slot::unsigned-little-16,
              0::unsigned-little-32, off::unsigned-little-64, len::unsigned-little-64>>
          end)

        pad = :binary.copy(zero_arg, 14 - length(args))

        IO.iodata_to_binary([
          <<kid::unsigned-little-16, 0xFFFF::unsigned-little-16, length(args)::unsigned-8,
            0::unsigned-8, 0xFF::unsigned-8, 0xFF::unsigned-8, 0::unsigned-little-32,
            0::unsigned-little-32, 1::unsigned-little-32, 1::unsigned-little-32,
            1::unsigned-little-32, 32::unsigned-little-32, 1::unsigned-little-32,
            1::unsigned-little-32>>,
          arg_bins,
          pad,
          :binary.copy(<<0>>, 128)
        ])
      end)

    IO.iodata_to_binary([hdr | cmd_bins])
  end

  test "Metal4Plan.Inspect validates magic, ABI version, command size, and extracts kernel IDs" do
    noop = PlanInspect.noop_plan_binary()
    assert {:ok, summary} = PlanInspect.inspect_plan(noop)
    assert summary.abi == 2
    assert summary.command_count == 0
    assert summary.batch_count == 0
    assert {:ok, []} == PlanInspect.kernel_ids(noop)
    assert [] == PlanInspect.kernel_ids!(noop)

    plan =
      make_plan(2, 2, [
        {274, [{1, 1, 0, 0, 128}, {3, 2, 0, 0, 128}]},
        {280, [{3, 1, 0, 0, 128}, {2, 2, 0, 0, 128}]}
      ])

    assert {:ok, parsed} = PlanInspect.inspect_plan(plan)
    assert parsed.command_count == 2
    assert parsed.concurrent? == true
    assert parsed.batch_count == 2
    assert [274, 280] == PlanInspect.kernel_ids!(plan)

    assert {:error, :truncated_plan_header} == PlanInspect.inspect_plan(<<1, 2, 3>>)
    assert {:error, :invalid_plan_magic} == PlanInspect.inspect_plan(:binary.copy(<<0>>, 24))
    assert {:error, {:unsupported_plan_abi, 1}} == PlanInspect.inspect_plan(make_plan(1, 0, []))

    assert {:error, {:invalid_plan_size, 10, 1008}} ==
             PlanInspect.inspect_plan(binary_part(plan, 0, 34))

    assert_raise ArgumentError, ~r/unsupported_plan_abi/, fn ->
      PlanInspect.kernel_ids!(make_plan(99, 0, []))
    end

    assert_raise ArgumentError, ~r/invalid_plan_magic/, fn ->
      PlanInspect.kernel_ids!(:binary.copy(<<0>>, 24))
    end
  end

  test "GPU.BufferChecks validates liveness, aliasing, byte sizes, and Metal 4 ownership" do
    cpu_t = Nx.tensor([1, 2, 3], type: :s64, backend: Nx.BinaryBackend)
    assert [1, 2, 3] == BufferChecks.read_tensor_flat_list_unpinned!(cpu_t)

    assert_raise ArgumentError, ~r/spec mismatch/, fn ->
      BufferChecks.validate_cache_tensor!(
        cpu_t,
        {2},
        {:s, 64},
        "bad_shape",
        BufferChecks.new_seen(),
        []
      )
    end

    tmpl = Function.identity(Nx.template({3}, :s64))

    assert_raise ArgumentError, ~r/Nx.TemplateBackend/, fn ->
      BufferChecks.validate_cache_tensor!(
        tmpl,
        {3},
        {:s, 64},
        "tmpl",
        BufferChecks.new_seen(),
        []
      )
    end

    _ = GPU.context()
    info = GPU.metal4_bridge_info()

    if Metal4Plan.bridge_enabled?() and Map.get(info, :context_ready, false) == true do
      backend = {Backend, device: :gpu, device_id: 0}
      t1 = Nx.tensor([10, 20], type: :s64) |> Nx.backend_transfer(backend)
      t2 = Nx.tensor([30, 40], type: :s64) |> Nx.backend_transfer(backend)

      assert [10, 20] == BufferChecks.read_tensor_flat_list_unpinned!(t1)

      seen0 = BufferChecks.new_seen()

      seen1 =
        BufferChecks.validate_cache_tensor!(t1, {2}, {:s, 64}, "t1", seen0,
          device_id: 0,
          require_gpu?: true
        )

      seen2 =
        BufferChecks.validate_cache_tensor!(t2, {2}, {:s, 64}, "t2", seen1,
          device_id: 0,
          require_gpu?: true
        )

      assert :ok == BufferChecks.validate_metal4_owned!(Enum.reverse(seen2.gpu_refs), 0)

      # Aliasing the exact same handle twice must be rejected
      assert_raise ArgumentError, ~r/duplicate GPU buffer handle/, fn ->
        BufferChecks.validate_cache_tensor!(t1, {2}, {:s, 64}, "t1_dup", seen1,
          device_id: 0,
          require_gpu?: true
        )
      end

      # Deallocated buffer must fail liveness check
      %Backend{ref: ref1} = t1.data
      :ok = Nx.backend_deallocate(t1)

      assert_raise ArgumentError, ~r/deallocated GPU buffer/, fn ->
        BufferChecks.validate_live!(ref1, "freed_t1")
      end

      _ = Nx.backend_deallocate(t2)
    end
  end
end
