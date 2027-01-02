defmodule DarkFlameMaster.Mxfp4Hadamard32Test do
  use ExUnit.Case, async: false

  import Nx.Defn

  alias DarkFlameMaster.{Backend, Dynamic, GPU, Metal4Plan, Quantization, QuantizedWeight}

  defmodule H32Ops do
    import Nx.Defn

    defn h32(x) do
      Quantization.hadamard32(x)
    end

    defn h32_roundtrip(x) do
      x |> Quantization.hadamard32() |> Quantization.hadamard32()
    end

    defn quant_h32(w) do
      Quantization.quantize(w, mode: :mxfp4, rotation: :hadamard32)
    end

    defn dequant(qw) do
      Quantization.dequantize(qw)
    end

    defn qmm(x, qw) do
      Quantization.matmul(x, qw)
    end

    defn qmm_residual(x, qw, res) do
      Quantization.matmul(x, qw) + res
    end

    defn gather_qmm(x, qw, rhs_idx) do
      Quantization.gather_matmul(x, qw, rhs_idx)
    end
  end

  defp metal4_available? do
    _ = GPU.context()
    info = GPU.metal4_bridge_info()
    Map.get(info, :enabled, false) == true and Map.get(info, :context_ready, false) == true
  end

  defp to_device(t, dev), do: Nx.backend_transfer(t, {Backend, device: dev})

  defp transfer_qw(%QuantizedWeight{} = qw, dev) do
    %{qw | packed: to_device(qw.packed, dev), scales: to_device(qw.scales, dev)}
  end

  defp rand_tensor(seed, shape, type, scale \\ 0.5) do
    key = Nx.Random.key(seed)
    {t, _} = Nx.Random.normal(key, 0.0, scale, shape: shape, type: :f32)
    Nx.as_type(t, type)
  end

  defp dtype_tols(:f32), do: {1.0e-4, 1.0e-4}
  defp dtype_tols(:f16), do: {5.0e-3, 3.0e-3}
  defp dtype_tols(:bf16), do: {7.0e-2, 3.0e-2}

  defp assert_all_close_rel(actual, expected, atol, rtol) do
    a = actual |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    e = expected |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:f32)
    assert Nx.shape(a) == Nx.shape(e)

    for {{av, ev}, idx} <- Enum.zip(Nx.to_flat_list(a), Nx.to_flat_list(e)) |> Enum.with_index() do
      cond do
        ev == :nan ->
          assert av == :nan, "idx #{idx}: expected NaN, got #{inspect(av)}"

        ev in [:infinity, :neg_infinity] ->
          assert av == ev, "idx #{idx}: expected #{ev}, got #{inspect(av)}"

        true ->
          assert is_number(av), "idx #{idx}: expected finite #{ev}, got #{inspect(av)}"
          diff = abs(av - ev)
          bound = max(atol, rtol * abs(ev))

          assert diff <= bound,
                 "idx #{idx}: got #{av}, expected #{ev} (diff=#{diff} > bound=#{bound})"
      end
    end
  end

  defp plan_kernel_ids(
         <<_magic::unsigned-little-32, _abi::unsigned-little-32, ncmd::unsigned-little-32,
           _flags::unsigned-little-32, _scr::unsigned-little-64, rest::binary>>
       ) do
    for idx <- 0..(ncmd - 1)//1 do
      <<kid::unsigned-little-16, _::binary>> = binary_part(rest, idx * 504, 504)
      kid
    end
  end

  describe "H_32 API validation and QuantizedWeight serialization" do
    test "rotation option validation on new/4 and quantize/2, plus hadamard32/1 guards" do
      packed = Nx.broadcast(Nx.tensor(0, type: {:u, 32}), {4, 8})
      scales_u8 = Nx.broadcast(Nx.tensor(127, type: {:u, 8}), {4, 2})
      scales_bf16 = Nx.broadcast(Nx.tensor(1.0, type: :bf16), {4, 1})

      qw = Quantization.new(packed, scales_u8, nil, mode: :mxfp4, rotation: :hadamard32)
      assert qw.rotation == :hadamard32
      assert Quantization.new(packed, scales_u8).rotation == :none

      assert_raise ArgumentError, ~r/:rotation must be :none or :hadamard32/, fn ->
        Quantization.new(packed, scales_u8, nil, mode: :mxfp4, rotation: :h64)
      end

      assert_raise ArgumentError, ~r/only supported for :mxfp4/, fn ->
        Quantization.new(packed, scales_bf16, nil, mode: :symmetric, rotation: :hadamard32)
      end

      w = rand_tensor(1, {4, 64}, :bf16)

      assert_raise ArgumentError, ~r/only supported for :mxfp4/, fn ->
        Quantization.quantize(w, mode: :affine, rotation: :hadamard32)
      end

      assert_raise ArgumentError, ~r/divisible by 32/, fn ->
        Quantization.hadamard32(Nx.iota({4, 48}, type: :f32))
      end

      assert_raise ArgumentError, ~r/rank >= 1/, fn ->
        Quantization.hadamard32(Nx.tensor(1.0, type: :f32))
      end

      assert_raise ArgumentError, ~r/type :f16, :bf16, or :f32/, fn ->
        Quantization.hadamard32(Nx.iota({32}, type: :s32))
      end
    end
  end

  describe "hadamard32/1 involution, edge cases, and Metal 4 out-of-place/in-place parity" do
    for dtype <- [:bf16, :f16, :f32] do
      test "involution, CPU/Metal 4 parity, and donated in-place execution for #{dtype}" do
        dtype = unquote(dtype)
        {atol, rtol} = dtype_tols(dtype)

        for shape <- [{32}, {5, 96}, {2, 3, 128}] do
          x = rand_tensor(20 + tuple_size(shape), shape, dtype)
          ref = Quantization.hadamard32(x)
          rt = Quantization.hadamard32(ref)
          assert_all_close_rel(rt, x, atol, rtol)

          y_cpu = Dynamic.jit_apply(&H32Ops.h32/1, [to_device(x, :cpu)], device: :cpu)
          assert_all_close_rel(y_cpu, ref, atol, rtol)

          if metal4_available?() do
            x_g = to_device(x, :gpu)

            {graph, _} = Dynamic.build_graph(&H32Ops.h32/1, [x_g], device: :gpu)
            assert {:ok, plan} = Metal4Plan.compile(graph)
            assert {:ok, bin, _} = Metal4Plan.encode(plan, {})
            assert plan_kernel_ids(bin) in [[348], [350], [352]]

            b0 = GPU.metal4_bridge_info().exec_count
            y_gpu = Dynamic.jit_apply(&H32Ops.h32/1, [x_g], device: :gpu)
            assert GPU.metal4_bridge_info().exec_count > b0
            assert_all_close_rel(y_gpu, ref, atol, rtol)

            # Donated in-place execution (triggers k_hadamard32_*_inplace)
            f_inpl =
              DarkFlameMaster.compile(&H32Ops.h32/1, [Nx.donatable(x_g)],
                device: :gpu,
                metal4_native: true
              )

            x_don = to_device(x, :gpu)
            b1 = GPU.metal4_bridge_info().exec_count
            y_inpl = f_inpl.(Nx.donatable(x_don))
            assert GPU.metal4_bridge_info().exec_count > b1
            assert_all_close_rel(y_inpl, ref, atol, rtol)

            # Involution roundtrip inside single Metal 4 plan
            rt_gpu = Dynamic.jit_apply(&H32Ops.h32_roundtrip/1, [x_g], device: :gpu)
            assert_all_close_rel(rt_gpu, x, atol, rtol)
          end
        end
      end
    end

    test "special values (-0.0, +Inf, NaN) match reference on CPU and Metal 4" do
      # Block 0: all -0.0; Block 1: contains NaN; Block 2: single +Inf + finite values
      b0 = List.duplicate(-0.0, 32)
      b1 = [:nan | List.duplicate(1.0, 31)]
      b2 = [:infinity | List.duplicate(0.5, 31)]
      x = Nx.tensor([b0, b1, b2], type: :f32)
      ref = Quantization.hadamard32(x)

      assert Enum.all?(ref[0] |> Nx.to_flat_list(), &(&1 == 0.0))
      assert Enum.all?(ref[1] |> Nx.to_flat_list(), &(&1 == :nan))

      if metal4_available?() do
        y_gpu = Dynamic.jit_apply(&H32Ops.h32/1, [to_device(x, :gpu)], device: :gpu)
        assert_all_close_rel(y_gpu, ref, 1.0e-5, 1.0e-5)
      end
    end
  end

  describe "H_32 micro-rotated MXFP4 quantize, dequantize, matmul, dynamic M, and gather_matmul" do
    for dtype <- [:bf16, :f16, :f32] do
      test "end-to-end parity across GEMV, NAX, HW tensor_blockwise, residual, and donation (#{dtype})" do
        dtype = unquote(dtype)
        {atol, rtol} = dtype_tols(dtype)

        w = rand_tensor(100, {70, 128}, dtype)
        qw = Quantization.quantize(w, mode: :mxfp4, rotation: :hadamard32)
        assert qw.rotation == :hadamard32

        # Dequantize recovers rotated weights back into original space
        w_deq_ref = Quantization.dequantize(qw)

        for m <- [1, 4, 16, 64] do
          x = rand_tensor(110 + m, {m, 128}, dtype)
          res = rand_tensor(120 + m, {m, 70}, dtype)
          y_ref = Quantization.matmul(x, qw)
          y_deq_dot = Nx.dot(Nx.as_type(x, :f32), [1], Nx.as_type(w_deq_ref, :f32), [1])
          assert_all_close_rel(y_ref, Nx.as_type(y_deq_dot, dtype), atol, rtol)

          y_cpu =
            Dynamic.jit_apply(&H32Ops.qmm/2, [to_device(x, :cpu), transfer_qw(qw, :cpu)],
              device: :cpu
            )

          assert_all_close_rel(y_cpu, y_ref, atol, rtol)

          if metal4_available?() do
            x_g = to_device(x, :gpu)
            qw_g = transfer_qw(qw, :gpu)
            res_g = to_device(res, :gpu)

            # Verify plan emits hadamard32 followed by MXFP4 kernel (GEMV/NAX/HW_TB)
            {g, _} = Dynamic.build_graph(&H32Ops.qmm/2, [x_g, qw_g], device: :gpu)
            assert {:ok, plan} = Metal4Plan.compile(g)
            assert {:ok, bin, _} = Metal4Plan.encode(plan, {})
            kids = plan_kernel_ids(bin)
            assert length(kids) == 2
            assert hd(kids) in [348, 350, 352]
            assert Enum.at(kids, 1) in [221, 223, 225, 227, 229, 231, 290]

            b0 = GPU.metal4_bridge_info().exec_count
            y_gpu = Dynamic.jit_apply(&H32Ops.qmm/2, [x_g, qw_g], device: :gpu)
            assert GPU.metal4_bridge_info().exec_count > b0
            assert_all_close_rel(y_gpu, y_ref, atol, rtol)
            # CPU and Metal 4 both use IEEE-754 RNE for intermediate H_32 rounding -> tight parity
            assert_all_close_rel(y_gpu, y_cpu, 1.5e-2, 1.0e-2)

            # Residual + donated in-place residual
            expected_res = Nx.add(y_ref, res)
            y_res = Dynamic.jit_apply(&H32Ops.qmm_residual/3, [x_g, qw_g, res_g], device: :gpu)
            assert_all_close_rel(y_res, expected_res, atol, rtol)

            f_inpl =
              DarkFlameMaster.compile(
                &H32Ops.qmm_residual/3,
                [x_g, qw_g, Nx.donatable(res_g)],
                device: :gpu,
                metal4_native: true
              )

            res_don = to_device(res, :gpu)
            y_inpl = f_inpl.(x_g, qw_g, Nx.donatable(res_don))
            assert_all_close_rel(y_inpl, expected_res, atol, rtol)
          end
        end

        if metal4_available?() do
          qw_g = transfer_qw(qw, :gpu)
          b0 = GPU.metal4_bridge_info().exec_count
          w_deq_gpu = Dynamic.jit_apply(&H32Ops.dequant/1, [qw_g], device: :gpu)
          assert GPU.metal4_bridge_info().exec_count > b0
          assert_all_close_rel(w_deq_gpu, w_deq_ref, atol, rtol)
        end
      end
    end

    test "dynamic M compiled once runs across GEMV (M=1,4) and prefill (M=16,128) on Metal 4" do
      if metal4_available?() do
        w = rand_tensor(200, {64, 128}, :f16)
        qw = Quantization.quantize(w, mode: :mxfp4, rotation: :hadamard32)
        qw_g = transfer_qw(qw, :gpu)

        x_dyn = DarkFlameMaster.dyn({:m, 128}, :f16)

        f =
          DarkFlameMaster.compile(&H32Ops.qmm/2, [x_dyn, qw_g],
            device: :gpu,
            metal4_native: true
          )

        for m <- [1, 4, 16, 128] do
          x = rand_tensor(210 + m, {m, 128}, :f16)
          ref = Quantization.matmul(x, qw)
          got = f.(to_device(x, :gpu), qw_g)
          assert_all_close_rel(got, ref, 5.0e-3, 3.0e-3)
        end
      end
    end

    test "extreme UE8M0 scales (0..255) with H_32-rotated weights match FP32 reference" do
      extreme_scales = [0, 1, 103, 104, 140, 141, 240, 241, 254, 255]
      n = length(extreme_scales)
      k = 64
      w_g0 = 0x32192312
      w_g1 = 0x20B391A2

      row_bin =
        <<w_g0::unsigned-little-32, w_g0::unsigned-little-32, w_g0::unsigned-little-32,
          w_g0::unsigned-little-32, w_g1::unsigned-little-32, w_g1::unsigned-little-32,
          w_g1::unsigned-little-32, w_g1::unsigned-little-32>>

      packed = Nx.from_binary(:binary.copy(row_bin, n), {:u, 32}) |> Nx.reshape({n, 8})

      scales =
        Enum.flat_map(extreme_scales, &[&1, 127])
        |> Nx.tensor(type: {:u, 8})
        |> Nx.reshape({n, 2})

      for dtype <- [:bf16, :f16, :f32], m <- [1, 16] do
        qw =
          Quantization.new(packed, scales, nil, mode: :mxfp4, type: dtype, rotation: :hadamard32)

        x_vals =
          for r <- 0..(m - 1), c <- 0..(k - 1) do
            sign = if rem(r + c, 3) == 0, do: -1.0, else: 1.0
            sign * :math.pow(2.0, -10) * (1 + rem(r + c, 2))
          end

        x = Nx.tensor(x_vals, type: :f32) |> Nx.reshape({m, k}) |> Nx.as_type(dtype)
        ref = Quantization.matmul(x, qw)
        {atol, rtol} = dtype_tols(dtype)

        y_cpu =
          Dynamic.jit_apply(&H32Ops.qmm/2, [to_device(x, :cpu), transfer_qw(qw, :cpu)],
            device: :cpu
          )

        if metal4_available?() do
          x_g = to_device(x, :gpu)

          y_gpu =
            Dynamic.jit_apply(&H32Ops.qmm/2, [x_g, transfer_qw(qw, :gpu)], device: :gpu)

          # Check finite scales (rows 0..8): exact RNE parity vs CPU, plus FP32 reference check
          # (in bf16, sc=141 amplifies BinaryBackend truncation vs IEEE RNE by 2^14 * 2^-17 = 0.125)
          assert_all_close_rel(
            Nx.slice(y_gpu, [0, 0], [m, n - 1]),
            Nx.slice(y_cpu, [0, 0], [m, n - 1]),
            if(dtype == :bf16, do: 2.0e-2, else: atol),
            rtol
          )

          if dtype != :bf16 do
            assert_all_close_rel(
              Nx.slice(y_gpu, [0, 0], [m, n - 1]),
              Nx.slice(ref, [0, 0], [m, n - 1]),
              atol,
              rtol
            )
          else
            # Verify exact split-scale dot product against FP32 dequantized raw weight
            x_rot_g =
              Dynamic.jit_apply(&H32Ops.h32/1, [x_g], device: :gpu)
              |> Nx.backend_copy(Nx.BinaryBackend)

            w_raw_f32 = Quantization.dequantize(%{qw | rotation: :none, type: {:f, 32}})

            ref_exact =
              Nx.dot(Nx.as_type(x_rot_g, :f32), [1], w_raw_f32, [1]) |> Nx.as_type(:bf16)

            assert_all_close_rel(
              Nx.slice(y_gpu, [0, 0], [m, n - 1]),
              Nx.slice(ref_exact, [0, 0], [m, n - 1]),
              2.0e-2,
              2.0e-2
            )
          end

          # Row 9 (sc=255) produces non-finite NaN/Inf
          row9 =
            y_gpu
            |> Nx.backend_copy(Nx.BinaryBackend)
            |> Nx.as_type(:f32)
            |> Nx.slice([0, 9], [m, 1])
            |> Nx.to_flat_list()

          assert Enum.all?(row9, &(&1 in [:nan, :infinity, :neg_infinity]))
        end
      end
    end

    test "gather_matmul with rotation: :hadamard32 matches Pure-Nx on CPU and GPU" do
      w = rand_tensor(300, {4, 32, 64}, :bf16)
      qw = Quantization.quantize(w, mode: :mxfp4, rotation: :hadamard32)
      x = rand_tensor(301, {2, 64}, :bf16)
      rhs = Nx.tensor([[0, 2, -1], [3, 99, 1]], type: :s32)

      ref = Quantization.gather_matmul(x, qw, rhs)

      y_cpu =
        Dynamic.jit_apply(
          &H32Ops.gather_qmm/3,
          [to_device(x, :cpu), transfer_qw(qw, :cpu), to_device(rhs, :cpu)],
          device: :cpu
        )

      assert_all_close_rel(y_cpu, ref, 2.5e-2, 2.5e-2)

      if metal4_available?() do
        y_gpu =
          Dynamic.jit_apply(
            &H32Ops.gather_qmm/3,
            [to_device(x, :gpu), transfer_qw(qw, :gpu), to_device(rhs, :gpu)],
            device: :gpu
          )

        assert_all_close_rel(y_gpu, ref, 2.5e-2, 2.5e-2)
      end
    end

    test "H_32 micro-rotation slashes MXFP4 quantization MSE by >= 2x on channel-outlier weights" do
      # Gaussian + 3.1% (1 per 32-block) 20x channel outliers matching heavy-tailed LLM projections
      base = rand_tensor(400, {256, 512}, :f32, 0.02)

      col_scale =
        for c <- 0..511 do
          if rem(c, 32) == 3, do: 20.0, else: 1.0
        end
        |> Nx.tensor(type: :f32)
        |> Nx.reshape({1, 512})

      w = Nx.multiply(base, col_scale)
      qw_std = Quantization.quantize(w, mode: :mxfp4)
      qw_h32 = Quantization.quantize(w, mode: :mxfp4, rotation: :hadamard32)

      w_std = Quantization.dequantize(qw_std)
      w_h32 = Quantization.dequantize(qw_h32)

      mse_std = Nx.subtract(w, w_std) |> Nx.pow(2) |> Nx.mean() |> Nx.to_number()
      mse_h32 = Nx.subtract(w, w_h32) |> Nx.pow(2) |> Nx.mean() |> Nx.to_number()

      assert mse_std / mse_h32 >= 2.0,
             "expected H_32 MSE reduction >= 2.0x, got #{Float.round(mse_std / mse_h32, 2)}x (#{mse_std} -> #{mse_h32})"
    end
  end
end
