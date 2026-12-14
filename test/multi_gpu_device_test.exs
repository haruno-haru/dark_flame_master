defmodule DarkFlameMaster.MultiGpuDeviceTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.{Backend, GPU}

  @moduletag :gpu

  defp assert_all_close(actual, expected, tol \\ 1.0e-5) do
    a = Nx.to_flat_list(actual)
    e = Nx.to_flat_list(expected)
    assert length(a) == length(e)

    Enum.zip(a, e)
    |> Enum.each(fn {x, y} ->
      assert_in_delta x, y, tol
    end)
  end

  test "discovers available GPU devices and exposes per-device metadata" do
    assert {:ok, count} = DarkFlameMaster.gpu_device_count()
    assert is_integer(count) and count >= 1
    assert GPU.device_count!() == count

    assert {:ok, devices} = DarkFlameMaster.gpu_devices()
    assert length(devices) == count

    Enum.with_index(devices, fn dev, idx ->
      assert dev.id == idx
      assert is_binary(dev.name) and byte_size(dev.name) > 0
      assert dev.api in ["metal", "cuda", "hip"]
      assert is_boolean(dev.unified_memory)
      assert is_integer(dev.total_vram) and dev.total_vram > 0
    end)

    assert {:ok, info0} = GPU.device_info(device_id: 0)
    assert info0 == hd(devices)

    mem0 = GPU.memory_info(device_id: 0)
    assert mem0.device_id == 0
    assert mem0.device_name == info0.name
    assert mem0.device_api == info0.api
  end

  test "validates invalid and out-of-range device_id options cleanly" do
    assert_raise ArgumentError, ~r/invalid :device_id/, fn ->
      GPU.context(device_id: -1)
    end

    assert_raise ArgumentError, ~r/invalid :device_id/, fn ->
      GPU.context(device_id: "0")
    end

    assert_raise ArgumentError, ~r/invalid :device_id/, fn ->
      Backend.init(device: :gpu, device_id: -1)
    end

    assert {:error, reason} = GPU.context(device_id: 9999)
    assert is_binary(reason) and reason =~ "device 9999"

    # Failed context creation must never be cached
    assert {:error, _} = GPU.context(device_id: 9999)
  end

  test "supports explicit device_id across Backend, Compiler, Dynamic, and sync" do
    x =
      Nx.tensor([[1.0, 2.0], [3.0, 4.0]],
        type: :f32,
        backend: {Backend, device: :gpu, device_id: 0}
      )

    assert %Backend{device: :gpu, device_id: 0} = x.data
    assert inspect(x) =~ "#Nx.Tensor<"

    y = Nx.add(x, 10.0)
    assert %Backend{device: :gpu, device_id: 0} = y.data
    assert_all_close(y, Nx.tensor([[11.0, 12.0], [13.0, 14.0]], type: :f32))

    # Same-device backend_transfer is a zero-copy no-op
    same = Nx.backend_transfer(y, {Backend, device: :gpu, device_id: 0})
    assert same.data.ref == y.data.ref

    # CPU backend sets device_id: nil
    cpu_t = Nx.backend_copy(y, {Backend, device: :cpu})
    assert %Backend{device: :cpu, device_id: nil} = cpu_t.data
    assert inspect(cpu_t) =~ "#Nx.Tensor<"

    # Nx.Defn.jit_apply with explicit device_id
    out_jit =
      Nx.Defn.jit_apply(
        fn t -> Nx.multiply(t, 2.0) end,
        [x],
        compiler: DarkFlameMaster,
        target: :gpu,
        device_id: 0
      )

    assert %Backend{device: :gpu, device_id: 0} = out_jit.data
    assert_all_close(out_jit, Nx.tensor([[2.0, 4.0], [6.0, 8.0]], type: :f32))

    # Dynamic.compile and Dynamic.jit with explicit device_id
    compiled =
      DarkFlameMaster.compile(
        fn t -> Nx.add(t, 1.0) end,
        [DarkFlameMaster.dyn({{:dyn, :n}, 2}, :f32)],
        target: :gpu,
        device_id: 0
      )

    out_dyn = compiled.(x)
    assert %Backend{device: :gpu, device_id: 0} = out_dyn.data
    assert_all_close(out_dyn, Nx.tensor([[2.0, 3.0], [4.0, 5.0]], type: :f32))

    jitted =
      DarkFlameMaster.jit(
        fn t -> Nx.subtract(t, 1.0) end,
        target: :gpu,
        device_id: 0,
        dynamic: [{0, 0, :n}]
      )

    out_dj = jitted.(x)
    assert %Backend{device: :gpu, device_id: 0} = out_dj.data
    assert_all_close(out_dj, Nx.tensor([[0.0, 1.0], [2.0, 3.0]], type: :f32))

    assert :ok == DarkFlameMaster.sync(device_id: 0)
  end

  test "rejects mixing tensors from different GPU device_ids" do
    t0 = Nx.tensor([1.0, 2.0, 3.0], type: :f32, backend: {Backend, device: :gpu, device_id: 0})
    fake_t1 = %{t0 | data: %{t0.data | device_id: 1}}

    assert_raise ArgumentError, ~r/different devices: device 0 and device 1/, fn ->
      Nx.add(t0, fake_t1)
    end

    assert_raise ArgumentError,
                 ~r/GPU tensor on device 1 cannot be passed to a kernel compiled for device 0/,
                 fn ->
                   Nx.Defn.jit_apply(
                     fn a -> Nx.add(a, 1.0) end,
                     [fake_t1],
                     compiler: DarkFlameMaster,
                     target: :gpu,
                     device_id: 0,
                     output_backend: Backend
                   )
                 end

    compiled =
      DarkFlameMaster.compile(
        fn a -> Nx.add(a, 1.0) end,
        [DarkFlameMaster.dyn({{:dyn, :n}}, :f32)],
        target: :gpu,
        device_id: 0,
        output_backend: Backend
      )

    assert_raise ArgumentError,
                 ~r/GPU tensor on device 1 cannot be passed to a kernel compiled for device 0/,
                 fn ->
                   compiled.(fake_t1)
                 end
  end

  test "executes independently across multiple physical GPUs when present" do
    {:ok, count} = DarkFlameMaster.gpu_device_count()

    if count >= 2 do
      a0 =
        Nx.tensor([1.0, 2.0, 3.0, 4.0],
          type: :f32,
          backend: {Backend, device: :gpu, device_id: 0}
        )

      a1 = Nx.backend_copy(a0, {Backend, device: :gpu, device_id: 1})
      assert %Backend{device: :gpu, device_id: 1} = a1.data

      r1 = Nx.multiply(a1, 3.0)
      assert %Backend{device: :gpu, device_id: 1} = r1.data
      assert_all_close(r1, Nx.tensor([3.0, 6.0, 9.0, 12.0], type: :f32))

      r0 = Nx.backend_transfer(r1, {Backend, device: :gpu, device_id: 0})
      assert %Backend{device: :gpu, device_id: 0} = r0.data
      assert_all_close(r0, Nx.tensor([3.0, 6.0, 9.0, 12.0], type: :f32))

      # Low-level NIF rejects cross-context buffer downloads cleanly
      assert {:error, :device_mismatch} = GPU.to_binary(r0.data.ref, device_id: 1)
    end
  end
end
