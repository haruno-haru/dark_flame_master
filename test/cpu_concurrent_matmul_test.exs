defmodule DarkFlameMaster.CpuConcurrentMatmulTest do
  use ExUnit.Case, async: false

  import Nx.Defn

  defmodule Ops do
    defn matmul_2d(a, b) do
      Nx.dot(a, b)
    end

    defn batched_matmul_3d(a, b) do
      Nx.dot(a, [2], [0], b, [1], [0])
    end

    defn matmul_with_parallel_post(a, b, bias) do
      mm = Nx.dot(a, b) + bias
      shifted = mm - Nx.reduce_max(mm, axes: [-1], keep_axes: true)
      ex = Nx.exp(shifted)
      ex / Nx.sum(ex, axes: [-1], keep_axes: true)
    end
  end

  defp det_tensor(shape, type, scale, offset) do
    n = Tuple.product(shape)

    Nx.iota({n}, type: :f32)
    |> Nx.multiply(scale)
    |> Nx.add(offset)
    |> Nx.sin()
    |> Nx.reshape(shape)
    |> Nx.as_type(type)
  end

  defp eval_ref(fun, args) do
    Nx.Defn.jit_apply(fun, args, compiler: Nx.Defn.Evaluator)
  end

  defp assert_all_close(actual, expected, tol) do
    a = Nx.as_type(Nx.backend_copy(actual, Nx.BinaryBackend), :f32)
    e = Nx.as_type(Nx.backend_copy(expected, Nx.BinaryBackend), :f32)
    assert actual.shape == expected.shape
    assert actual.type == expected.type
    diff = Nx.abs(Nx.subtract(a, e)) |> Nx.reduce_max() |> Nx.to_number()
    assert diff <= tol, "max abs diff #{diff} exceeds tolerance #{tol}"
  end

  defp worker_count do
    max(20, 2 * :erlang.system_info(:dirty_cpu_schedulers_online))
  end

  describe "concurrent CPU matmul and batched_matmul under default Dirty CPU stack" do
    test "f32 and bf16 2D Nx.dot and 3D batched_matmul match BinaryBackend across concurrent tasks" do
      a32 = det_tensor({64, 64}, :f32, 0.13, 0.1)
      b32 = det_tensor({64, 64}, :f32, 0.17, -0.2)
      a16 = det_tensor({64, 64}, :bf16, 0.11, 0.3)
      b16 = det_tensor({64, 64}, :bf16, 0.19, -0.4)

      ba32 = det_tensor({4, 32, 48}, :f32, 0.09, 0.2)
      bb32 = det_tensor({4, 48, 32}, :f32, 0.15, -0.1)
      ba16 = det_tensor({4, 32, 48}, :bf16, 0.07, 0.4)
      bb16 = det_tensor({4, 48, 32}, :bf16, 0.13, -0.3)

      ref_mm32 = eval_ref(&Ops.matmul_2d/2, [a32, b32])
      ref_mm16 = eval_ref(&Ops.matmul_2d/2, [a16, b16])
      ref_bmm32 = eval_ref(&Ops.batched_matmul_3d/2, [ba32, bb32])
      ref_bmm16 = eval_ref(&Ops.batched_matmul_3d/2, [ba16, bb16])

      mm32 =
        DarkFlameMaster.compile(
          &Ops.matmul_2d/2,
          [Nx.template({64, 64}, :f32), Nx.template({64, 64}, :f32)],
          device: :cpu
        )

      mm16 =
        DarkFlameMaster.compile(
          &Ops.matmul_2d/2,
          [Nx.template({64, 64}, :bf16), Nx.template({64, 64}, :bf16)],
          device: :cpu
        )

      bmm32 =
        DarkFlameMaster.compile(
          &Ops.batched_matmul_3d/2,
          [Nx.template({4, 32, 48}, :f32), Nx.template({4, 48, 32}, :f32)],
          device: :cpu
        )

      bmm16 =
        DarkFlameMaster.compile(
          &Ops.batched_matmul_3d/2,
          [Nx.template({4, 32, 48}, :bf16), Nx.template({4, 48, 32}, :bf16)],
          device: :cpu
        )

      n_tasks = worker_count()

      tasks =
        for _ <- 1..n_tasks do
          Task.async(fn ->
            for _ <- 1..12 do
              assert_all_close(mm32.(a32, b32), ref_mm32, 1.0e-4)
              assert_all_close(mm16.(a16, b16), ref_mm16, 1.5e-1)
              assert_all_close(bmm32.(ba32, bb32), ref_bmm32, 1.0e-4)
              assert_all_close(bmm16.(ba16, bb16), ref_bmm16, 1.5e-1)
            end

            :ok
          end)
        end

      results = Task.await_many(tasks, 120_000)
      assert Enum.all?(results, &(&1 == :ok))
    end

    test "multi-op matmul plus parallel post-op executes concurrently without pool deadlock" do
      a = det_tensor({64, 64}, :f32, 0.13, 0.1)
      b = det_tensor({64, 128}, :f32, 0.17, -0.2)
      bias = det_tensor({128}, :f32, 0.23, 0.05)

      ref = eval_ref(&Ops.matmul_with_parallel_post/3, [a, b, bias])

      compiled =
        DarkFlameMaster.compile(
          &Ops.matmul_with_parallel_post/3,
          [
            Nx.template({64, 64}, :f32),
            Nx.template({64, 128}, :f32),
            Nx.template({128}, :f32)
          ],
          device: :cpu
        )

      n_tasks = worker_count()

      tasks =
        for _ <- 1..n_tasks do
          Task.async(fn ->
            for _ <- 1..8 do
              assert_all_close(compiled.(a, b, bias), ref, 1.0e-4)
            end

            :ok
          end)
        end

      results = Task.await_many(tasks, 120_000)
      assert Enum.all?(results, &(&1 == :ok))
    end

    test "raw compile_mojo kernel with 768 KiB stack frame succeeds concurrently" do
      source = """
      from std.ffi import c_int
      from std.memory import stack_allocation

      @no_inline
      def _touch_stack(buf: Pointer[Float32, MutAnyOrigin], seed: Float32) -> Float32:
          for i in range(0, 196608, 1024):
              buf[unsafe_offset=i] = seed + Float32(i // 1024)
          var acc = Float32(0.0)
          for i in range(0, 196608, 1024):
              acc += buf[unsafe_offset=i]
          return acc

      @export("dfm_large_stack_raw_probe")
      def dfm_large_stack_raw_probe(
          inputs: Pointer[UInt64, MutAnyOrigin],
          outputs: Pointer[UInt64, MutAnyOrigin],
      ) abi("C") -> c_int:
          var x = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(inputs[unsafe_offset=0]))
          var dst = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(outputs[unsafe_offset=0]))
          var buf = stack_allocation[196608, Float32]()
          dst[unsafe_offset=0] = _touch_stack(buf.unsafe_origin_cast[MutAnyOrigin](), x[unsafe_offset=0])
          return 0
      """

      {:ok, kernel} = DarkFlameMaster.compile_mojo(source, symbol: "dfm_large_stack_raw_probe")

      n_tasks = worker_count()
      # Sum_{k=0}^{191} (seed + k) = 192 * seed + (191 * 192 / 2) = 192 * seed + 18336
      tasks =
        for t <- 1..n_tasks do
          Task.async(fn ->
            seed = t * 1.0
            x = Nx.tensor([seed], type: :f32)
            expected = 192.0 * seed + 18_336.0

            for _ <- 1..6 do
              {:ok, [out]} = DarkFlameMaster.run_mojo(kernel, [x], [{{1}, :f32}])
              [val] = Nx.to_flat_list(out)
              assert_in_delta val, expected, 1.0e-2
            end

            :ok
          end)
        end

      results = Task.await_many(tasks, 120_000)
      assert Enum.all?(results, &(&1 == :ok))
    end
  end
end
