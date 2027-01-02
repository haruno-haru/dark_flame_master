defmodule DarkFlameMaster.Metal4MoeTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.{Backend, Donation, Dynamic, GPU, Metal4Plan, Quantization}
  require DarkFlameMaster.Metal4Plan.ABI, as: ABI

  defp metal4_enabled? do
    _ = GPU.context()
    info = GPU.metal4_bridge_info()

    if System.get_env("DFM_REQUIRE_METAL4") == "1" do
      assert info.compiled == true and info.available == true and info.enabled == true
      assert info.context_ready == true
      true
    else
      Metal4Plan.bridge_enabled?() and Map.get(info, :context_ready, false) == true
    end
  end

  defp staged_w4_enabled? do
    if metal4_enabled?() do
      {:ok, _} = GPU.context()
      Map.get(GPU.metal4_bridge_info(), :staged_w4_ok, false) == true
    else
      false
    end
  end

  defp decode_compile_opts do
    if metal4_enabled?(), do: [device: :gpu, metal4_native: true], else: [device: :gpu]
  end

  defp prefill_compile_opts do
    if staged_w4_enabled?(), do: [device: :gpu, metal4_native: true], else: [device: :gpu]
  end

  defp prefill_dirty_pool!(byte_size) when is_integer(byte_size) and byte_size > 0 do
    {:ok, dirty} = GPU.from_binary(:binary.copy(<<0x7F>>, byte_size))
    :ok = GPU.deallocate(dirty)
    :ok = GPU.sync()
  end

  defp to_gpu(t) do
    Nx.backend_transfer(t, {Backend, device: :gpu})
  end

  defp to_host_f32(t) do
    t
    |> Nx.backend_copy(Nx.BinaryBackend)
    |> Nx.as_type(:f32)
    |> Nx.to_flat_list()
  end

  defp max_abs_diff(a, b) do
    al = to_host_f32(a)
    bl = to_host_f32(b)
    assert length(al) == length(bl)

    Enum.zip(al, bl)
    |> Enum.reduce(0.0, fn {x, y}, acc -> max(acc, abs(x - y)) end)
  end

  defp to_host_list(t) do
    t
    |> Nx.backend_copy(Nx.BinaryBackend)
    |> Nx.to_flat_list()
  end

  defp deterministic_tensor(shape, type, seed, scale) do
    n = Tuple.product(shape)

    vals =
      for i <- 0..(n - 1) do
        v = rem((i * 1103 + seed * 7919) * 37, 2003) - 1001
        v / 1001.0 * scale
      end

    Nx.tensor(vals, type: :f32, backend: Nx.BinaryBackend)
    |> Nx.reshape(shape)
    |> Nx.as_type(type)
  end

  defp aperiodic_tensor(shape, type, seed, scale) do
    n = Tuple.product(shape)

    vals =
      for i <- 0..(n - 1) do
        v = :erlang.phash2({seed, i}, 2003) - 1001
        v / 1001.0 * scale
      end

    Nx.tensor(vals, type: :f32, backend: Nx.BinaryBackend)
    |> Nx.reshape(shape)
    |> Nx.as_type(type)
  end

  defp tol_pair({:f, 32}), do: {1.0e-4, 1.0e-4}
  defp tol_pair({:f, 16}), do: {8.0e-3, 8.0e-3}
  defp tol_pair({:bf, 16}), do: {2.5e-2, 2.5e-2}

  defp assert_allclose(a, b, type, tol_override \\ nil) do
    al = to_host_f32(a)
    bl = to_host_f32(b)
    assert length(al) == length(bl)
    {atol, rtol} = tol_override || tol_pair(type)

    Enum.zip(al, bl)
    |> Enum.each(fn {x, y} ->
      if is_atom(x) or is_atom(y) do
        assert x == y
      else
        diff = abs(x - y)
        limit = atol + rtol * abs(y)

        assert diff <= limit,
               "mismatch #{x} vs #{y} (diff=#{diff}, limit=#{limit}, type=#{inspect(type)})"
      end
    end)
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

  defp compile_plan_kids(fun, templates, plan_opts \\ []) do
    {graph, _schema} = Dynamic.build_graph(fun, templates, device: :gpu)
    {:ok, plan} = Metal4Plan.compile(graph, plan_opts)
    {:ok, bin, _scr} = Metal4Plan.encode(plan, {})
    plan_kernel_ids(bin)
  end

  defp make_qw(shape, dtype, seed, scale, mode \\ :affine) do
    Quantization.quantize(aperiodic_tensor(shape, dtype, seed, scale),
      bits: 4,
      group_size: 64,
      mode: mode
    )
  end

  defp transfer_qw(qw) do
    %{
      qw
      | packed: to_gpu(qw.packed),
        scales: to_gpu(qw.scales),
        biases: if(qw.biases, do: to_gpu(qw.biases), else: nil)
    }
  end

  defp route_top_k(x, rw, k_top) do
    logits = Nx.dot(Nx.as_type(x, :f32), [1], Nx.as_type(rw, :f32), [1])
    {vals, idx} = Nx.top_k(logits, k: k_top)
    vm = Nx.reduce_max(vals, axes: [-1], keep_axes: true)
    ve = Nx.exp(Nx.subtract(vals, vm))
    {Nx.divide(ve, Nx.sum(ve, axes: [-1], keep_axes: true)), idx}
  end

  defp paired_moe_ffn(x, rw, gq, uq, dq, k_top, dtype, res \\ nil) do
    {wts, idx} = route_top_k(x, rw, k_top)
    g = Quantization.gather_matmul(x, gq, idx)
    u = Quantization.gather_matmul(x, uq, idx)
    d = Quantization.gather_matmul(Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u), dq, idx)
    comb = Nx.sum(Nx.multiply(Nx.as_type(d, :f32), Nx.new_axis(wts, -1)), axes: [1])

    if res,
      do: Nx.as_type(Nx.add(comb, Nx.as_type(res, :f32)), dtype),
      else: Nx.as_type(comb, dtype)
  end

  describe "Metal 4 plan lowering for router GEMV/GEMM, top-k norm, and weighted combine" do
    test "lowers router bf16-to-f32 dot (eliminating weight cast), top-k (k <= 32), and weighted combine" do
      # Router M=1, N=256 (fused by Graph.Fuse.MatMul) -> BF16_GEMV_F32 (139) + TOP_K_NORM_F32 (136)
      router_fun = fn x, w ->
        logits = Nx.dot(x, [1], Nx.as_type(w, :f32), [1])
        {vals, idx} = Nx.top_k(logits, k: 8)
        m = Nx.reduce_max(vals, axes: [-1], keep_axes: true)
        e = Nx.exp(Nx.subtract(vals, m))
        probs = Nx.divide(e, Nx.sum(e, axes: [-1], keep_axes: true))
        {probs, idx}
      end

      kids_m1 =
        compile_plan_kids(router_fun, [
          Nx.template({1, 256}, :f32),
          Nx.template({256, 256}, :bf16)
        ])

      assert kids_m1 == [139, 136]

      # Prefill M=128 -> BF16_GEMM_F32 (140) + TOP_K_NORM_F32 (136)
      kids_m128 =
        compile_plan_kids(router_fun, [
          Nx.template({128, 256}, :bf16),
          Nx.template({256, 256}, :bf16)
        ])

      assert kids_m128 == [140, 136]

      # Large N=640 (> 512) weight cast eliminated by Metal4Plan peephole -> single BF16_GEMV_F32 (139)
      big_n_fun = fn x, w -> Nx.dot(x, [1], Nx.as_type(w, :f32), [1]) end

      kids_big_n =
        compile_plan_kids(big_n_fun, [
          Nx.template({1, 128}, :f32),
          Nx.template({640, 128}, :bf16)
        ])

      assert kids_big_n == [139]

      # Top-k with k=24 (> 16) lowers cleanly to TOP_K_NORM_BF16 (137)
      topk24_fun = fn x -> Nx.top_k(x, k: 24) end
      assert compile_plan_kids(topk24_fun, [Nx.template({4, 300}, :bf16)]) == [137]

      # Weighted combine with donated residual lowers to WEIGHTED_COMBINE_BF16 (141) with donation
      wc_fun = fn x, w, r ->
        summed = Nx.sum(Nx.multiply(Nx.as_type(x, :f32), Nx.new_axis(w, -1)), axes: [1])
        Nx.as_type(Nx.add(summed, Nx.as_type(r, :f32)), :bf16)
      end

      wc_templates = [
        Nx.template({4, 8, 64}, :bf16),
        Nx.template({4, 8}, :f32),
        Nx.donatable(Nx.template({4, 64}, :bf16))
      ]

      {wc_graph, _} = Dynamic.build_graph(wc_fun, wc_templates, device: :gpu)
      assert Donation.plan(wc_graph) == [2]
      assert compile_plan_kids(wc_fun, wc_templates) == [141]

      # Dynamic > INT32_MAX dims on TOP_K_NORM (rows) and WEIGHTED_COMBINE (m_outer, k, d)
      # decline Metal 4 encoding with :unsupported instead of tripping validator BOUNDS
      over_i32 = 2_147_483_648

      {tk_dyn_g, _} =
        Dynamic.build_graph(
          fn x -> Nx.top_k(x, k: 4) end,
          [DarkFlameMaster.dyn({:r, 32}, :f32)],
          device: :gpu
        )

      {:ok, tk_dyn_plan} = Metal4Plan.compile(tk_dyn_g)
      assert :unsupported == Metal4Plan.encode(tk_dyn_plan, {over_i32})

      {wc_dyn_g, _} =
        Dynamic.build_graph(
          fn x, w -> Nx.sum(Nx.multiply(Nx.as_type(x, :f32), Nx.new_axis(w, -1)), axes: [1]) end,
          [
            DarkFlameMaster.dyn({:m, :k, :d}, :bf16),
            DarkFlameMaster.dyn({:m, :k}, :f32)
          ],
          device: :gpu
        )

      {:ok, wc_dyn_plan} = Metal4Plan.compile(wc_dyn_g)
      assert :unsupported == Metal4Plan.encode(wc_dyn_plan, {over_i32, 4, 8})
      assert :unsupported == Metal4Plan.encode(wc_dyn_plan, {2, over_i32, 8})
      assert :unsupported == Metal4Plan.encode(wc_dyn_plan, {2, 4, over_i32})
    end
  end

  describe "GPU execution: TOP_K_NORM differential parity" do
    @tag :gpu
    test "matches Nx.BinaryBackend across dtypes, norm modes, k up to 32, warp & block paths, ties, and NaNs" do
      compile_opts =
        if metal4_enabled?(), do: [device: :gpu, metal4_native: true], else: [device: :gpu]

      # 1) All 3 dtypes x all 3 norm modes x warp (cols<=256) and block (cols>256) paths + k=1,8,24,32
      configs = [
        {1, 256, 8, {:f, 32}, :none},
        {1, 256, 8, {:f, 32}, :softmax},
        {1, 256, 8, {:f, 32}, :sum},
        {4, 128, 1, {:bf, 16}, :none},
        {4, 256, 16, {:bf, 16}, :softmax},
        {128, 256, 8, {:f, 16}, :sum},
        {2, 240, 24, {:f, 32}, :softmax},
        {2, 320, 24, {:f, 32}, :none},
        {2, 320, 24, {:f, 32}, :softmax},
        {3, 512, 32, {:bf, 16}, :none},
        {2, 300, 32, {:f, 16}, :sum}
      ]

      for {rows, cols, k, dtype, norm} <- configs do
        base = aperiodic_tensor({rows, cols}, dtype, rows * 31 + cols + k, 2.0)
        # Shift positive for :sum mode so denominator is well-conditioned
        x =
          if norm == :sum,
            do: Nx.add(Nx.abs(base), Nx.tensor(0.25, type: dtype, backend: Nx.BinaryBackend)),
            else: base

        fun =
          case norm do
            :none ->
              fn t -> Nx.top_k(t, k: k) end

            :softmax ->
              fn t ->
                {v, idx} = Nx.top_k(t, k: k)
                vf = Nx.as_type(v, :f32)
                m = Nx.reduce_max(vf, axes: [-1], keep_axes: true)
                e = Nx.exp(Nx.subtract(vf, m))
                {Nx.divide(e, Nx.sum(e, axes: [-1], keep_axes: true)), idx}
              end

            :sum ->
              fn t ->
                {v, idx} = Nx.top_k(t, k: k)
                vf = Nx.as_type(v, :f32)
                {Nx.divide(vf, Nx.sum(vf, axes: [-1], keep_axes: true)), idx}
              end
          end

        {ref_v, ref_i} = fun.(x)
        compiled = DarkFlameMaster.compile(fun, [Nx.to_template(x)], compile_opts)
        {gpu_v, gpu_i} = compiled.(to_gpu(x))

        assert to_host_list(gpu_i) == to_host_list(ref_i),
               "top_k index mismatch for #{inspect({rows, cols, k, dtype, norm})}"

        out_type = if norm == :none, do: dtype, else: {:f, 32}
        tol = if out_type == {:f, 32}, do: {1.0e-5, 1.0e-5}, else: nil
        assert_allclose(gpu_v, ref_v, out_type, tol)
      end

      # 2) Ties (exact duplicates, -0.0 vs +0.0, +/-inf) and NaNs on both warp (cols=16) and block (cols=300)
      for cols <- [16, 300] do
        prefix = [
          1.0,
          :nan,
          5.0,
          5.0,
          :neg_infinity,
          :infinity,
          :nan,
          5.0,
          -0.0,
          0.0,
          :infinity,
          2.0
        ]

        tail = List.duplicate(1.0, cols - length(prefix))
        row_list = prefix ++ tail
        x = Nx.tensor([row_list], type: :f32, backend: Nx.BinaryBackend)

        fun = fn t -> Nx.top_k(t, k: 8) end
        {ref_v, ref_i} = fun.(x)
        compiled = DarkFlameMaster.compile(fun, [Nx.to_template(x)], compile_opts)
        {gpu_v, gpu_i} = compiled.(to_gpu(x))

        # Exact index tie-breaking (NaNs first by smallest index, then +Inf by smallest index, then 5.0 by smallest index)
        assert to_host_list(gpu_i) == to_host_list(ref_i)
        assert to_host_list(gpu_i) == [1, 6, 5, 10, 2, 3, 7, 11]
        assert_allclose(gpu_v, ref_v, {:f, 32})
      end

      # 3) Large-vocab multi-TG 11-bit radix Top-K (k up to 64, aligned & unaligned cols, bf16/f16/f32, norm modes)
      radix_configs = [
        {1, 129_280, 64, {:bf, 16}, :none},
        {2, 8_195, 64, {:f, 32}, :softmax},
        {2, 4_096, 48, {:f, 16}, :sum},
        {1, 512, 64, {:f, 32}, :none}
      ]

      for {rows, cols, k, dtype, norm} <- radix_configs do
        base = aperiodic_tensor({rows, cols}, dtype, rows * 53 + cols + k, 3.0)

        x =
          if norm == :sum,
            do: Nx.add(Nx.abs(base), Nx.tensor(0.25, type: dtype, backend: Nx.BinaryBackend)),
            else: base

        fun =
          case norm do
            :none ->
              fn t -> Nx.top_k(t, k: k) end

            :softmax ->
              fn t ->
                {v, idx} = Nx.top_k(t, k: k)
                vf = Nx.as_type(v, :f32)
                m = Nx.reduce_max(vf, axes: [-1], keep_axes: true)
                e = Nx.exp(Nx.subtract(vf, m))
                {Nx.divide(e, Nx.sum(e, axes: [-1], keep_axes: true)), idx}
              end

            :sum ->
              fn t ->
                {v, idx} = Nx.top_k(t, k: k)
                vf = Nx.as_type(v, :f32)
                {Nx.divide(vf, Nx.sum(vf, axes: [-1], keep_axes: true)), idx}
              end
          end

        {ref_v, ref_i} = fun.(x)
        compiled = DarkFlameMaster.compile(fun, [Nx.to_template(x)], compile_opts)
        {gpu_v, gpu_i} = compiled.(to_gpu(x))

        assert to_host_list(gpu_i) == to_host_list(ref_i),
               "radix top_k index mismatch for #{inspect({rows, cols, k, dtype, norm})}"

        out_type = if norm == :none, do: dtype, else: {:f, 32}
        tol = if out_type == {:f, 32}, do: {1.0e-5, 1.0e-5}, else: nil
        assert_allclose(gpu_v, ref_v, out_type, tol)
      end

      # 4) Radix Top-K overflow/tie-cluster + NaN/+inf/-inf/-0.0/+0.0 exactness (cols=4096, k=64)
      prefix = [
        1.0,
        :nan,
        5.0,
        5.0,
        :neg_infinity,
        :infinity,
        :nan,
        5.0,
        -0.0,
        0.0,
        :infinity,
        2.0
      ]

      tail = List.duplicate(5.0, 4096 - length(prefix))
      x_tie = Nx.tensor([prefix ++ tail], type: :f32, backend: Nx.BinaryBackend)
      fun64 = fn t -> Nx.top_k(t, k: 64) end
      {ref_tv, ref_ti} = fun64.(x_tie)
      compiled64 = DarkFlameMaster.compile(fun64, [Nx.to_template(x_tie)], compile_opts)
      {gpu_tv, gpu_ti} = compiled64.(to_gpu(x_tie))
      assert to_host_list(gpu_ti) == to_host_list(ref_ti)
      assert_allclose(gpu_tv, ref_tv, {:f, 32})
    end

    @tag :gpu
    test "supports s64 index output in TOP_K_NORM directly on Metal 4" do
      if metal4_enabled?() do
        {:ok, gpu_ctx} = GPU.context()

        x =
          Nx.tensor([[1.0, 4.0, 4.0, -2.0, 7.5, 0.0, 3.0, 7.5]],
            type: :f32,
            backend: Nx.BinaryBackend
          )

        x_g = to_gpu(x)

        arg = fn sp, fl, slot, len ->
          <<sp::unsigned-8, fl::unsigned-8, slot::unsigned-little-16, 0::unsigned-little-32,
            0::unsigned-little-64, len::unsigned-little-64>>
        end

        zero_arg = <<0::size(192)>>

        params =
          <<1::unsigned-little-32, 8::unsigned-little-32, 4::unsigned-little-32,
            0::unsigned-little-32, 2::unsigned-little-32, 1::unsigned-little-32,
            0::unsigned-little-32, 0::unsigned-little-32>>

        args = [arg.(1, 1, 0, 32), arg.(2, 2, 0, 16), arg.(2, 2, 1, 32)]

        cmd =
          IO.iodata_to_binary([
            <<136::unsigned-little-16, 0xFFFF::unsigned-little-16, 3::unsigned-8,
              byte_size(params)::unsigned-8, 0xFF::unsigned-8, 0xFF::unsigned-8,
              0::unsigned-little-32, 0::unsigned-little-32, 1::unsigned-little-32,
              1::unsigned-little-32, 1::unsigned-little-32, 32::unsigned-little-32,
              1::unsigned-little-32, 1::unsigned-little-32>>,
            args,
            :binary.copy(zero_arg, 11),
            params,
            :binary.copy(<<0>>, 128 - byte_size(params))
          ])

        plan =
          <<0x344D4644::unsigned-little-32, 2::unsigned-little-32, 1::unsigned-little-32,
            0::unsigned-little-32, 0::unsigned-little-64, cmd::binary>>

        assert {:ok, [v_bin, i_bin]} =
                 DarkFlameMaster.NIF.gpu_exec_metal4(
                   gpu_ctx,
                   plan,
                   [x_g.data.ref],
                   [16, 32],
                   0,
                   :host,
                   [-1, -1],
                   0
                 )

        assert Nx.from_binary(i_bin, :s64) |> Nx.to_flat_list() == [4, 7, 1, 2]
        assert Nx.from_binary(v_bin, :f32) |> Nx.to_flat_list() == [7.5, 7.5, 4.0, 4.0]
      end
    end
  end

  describe "GPU execution: BF16/F16-weight to F32 GEMV/GEMM differential parity" do
    @tag :gpu
    test "matches Nx.BinaryBackend across M=1,4,8,128, x in {f32,bf16,f16}, NT & NN, aligned & odd K" do
      compile_opts = decode_compile_opts()

      cases = [
        {1, 256, 256, {:f, 32}, {:bf, 16}, true},
        {4, 256, 256, {:f, 32}, {:bf, 16}, true},
        {1, 256, 1027, {:f, 32}, {:bf, 16}, true},
        {8, 128, 71, {:f, 32}, {:bf, 16}, true},
        {128, 256, 256, {:bf, 16}, {:bf, 16}, true},
        {1, 640, 128, {:f, 32}, {:bf, 16}, true},
        {16, 64, 96, {:f, 32}, {:bf, 16}, false},
        {32, 96, 64, {:f, 16}, {:f, 16}, true}
      ]

      for {m, n, k, xt, wt, trans_b?} <- cases do
        x = aperiodic_tensor({m, k}, xt, m * 17 + k, 0.35)
        w = aperiodic_tensor(if(trans_b?, do: {n, k}, else: {k, n}), wt, n * 23 + k, 0.35)
        c2 = if trans_b?, do: [1], else: [0]
        fun = fn a, b -> Nx.dot(Nx.as_type(a, :f32), [1], Nx.as_type(b, :f32), c2) end

        compiled =
          DarkFlameMaster.compile(fun, [Nx.to_template(x), Nx.to_template(w)], compile_opts)

        assert_allclose(compiled.(to_gpu(x), to_gpu(w)), fun.(x, w), {:f, 32})
      end

      for m <- [1, 4] do
        x = aperiodic_tensor({m, 256}, {:bf, 16}, 700 + m, 0.3)
        w = aperiodic_tensor({256, 256}, {:bf, 16}, 710 + m, 0.3)
        fun = fn a, b -> Nx.dot(a, [1], b, [1]) end

        compiled =
          DarkFlameMaster.compile(fun, [Nx.to_template(x), Nx.to_template(w)], compile_opts)

        assert_allclose(compiled.(to_gpu(x), to_gpu(w)), fun.(x, w), {:bf, 16})
      end

      # Dynamic symbolic last-axis {1, :n} with k: 32 enforces n >= 32
      dyn_tk32_fun = fn xv -> Nx.top_k(xv, k: 32) end

      dyn_tk32 =
        DarkFlameMaster.compile(dyn_tk32_fun, [DarkFlameMaster.dyn({1, :n}, :f32)], compile_opts)

      x_n64 = deterministic_tensor({1, 64}, {:f, 32}, 733, 1.0)
      {ref_v64, ref_i64} = dyn_tk32_fun.(x_n64)
      {got_v64, got_i64} = dyn_tk32.(to_gpu(x_n64))
      assert_allclose(got_v64, ref_v64, {:f, 32})
      assert to_host_list(got_i64) == to_host_list(ref_i64)

      assert_raise ArgumentError, ~r/domain guard failed/, fn ->
        dyn_tk32.(to_gpu(deterministic_tensor({1, 16}, {:f, 32}, 734, 1.0)))
      end
    end
  end

  describe "GPU execution: WEIGHTED_COMBINE differential parity and residual donation" do
    @tag :gpu
    test "matches Nx.BinaryBackend across dtypes, aligned & odd D, with/without residual and donation" do
      compile_opts = decode_compile_opts()

      for {m, k, d, x_t, w_t, out_t, with_res?} <- [
            {1, 8, 256, {:bf, 16}, {:f, 32}, {:bf, 16}, false},
            {1, 8, 256, {:bf, 16}, {:f, 32}, {:bf, 16}, true},
            {4, 8, 67, {:bf, 16}, {:bf, 16}, {:bf, 16}, true},
            {128, 8, 256, {:f, 16}, {:f, 32}, {:f, 16}, true},
            {16, 4, 128, {:f, 32}, {:f, 32}, {:f, 32}, false},
            {16, 4, 128, {:f, 32}, {:f, 32}, {:f, 32}, true}
          ] do
        x = aperiodic_tensor({m, k, d}, x_t, m * 13 + d, 0.65)
        w = aperiodic_tensor({m, k}, w_t, m * 29 + k, 0.6)

        if with_res? do
          res = aperiodic_tensor({m, d}, out_t, m * 37 + d, 0.5)

          fun = fn xv, wv, rv ->
            s =
              Nx.sum(Nx.multiply(Nx.as_type(xv, :f32), Nx.new_axis(Nx.as_type(wv, :f32), -1)),
                axes: [1]
              )

            Nx.as_type(Nx.add(s, Nx.as_type(rv, :f32)), out_t)
          end

          ref = fun.(x, w, res)

          compiled =
            DarkFlameMaster.compile(
              fun,
              [Nx.to_template(x), Nx.to_template(w), Nx.donatable(Nx.to_template(res))],
              compile_opts
            )

          m4_wc? = metal4_enabled?()
          res_don_g = Nx.donatable(to_gpu(res))

          res_don_addr =
            if m4_wc? do
              {:ok, addr, _} = GPU.to_pointer(res_don_g.data.ref, sync: false)
              addr
            end

          got_don = compiled.(to_gpu(x), to_gpu(w), res_don_g)

          if m4_wc? do
            {:ok, got_don_addr, _} = GPU.to_pointer(got_don.data.ref, sync: false)
            assert got_don_addr == res_don_addr
          end

          assert_allclose(got_don, ref, out_t)

          res_g = to_gpu(res)
          res_alias = Nx.reshape(res_g, {m * d})
          assert_allclose(compiled.(to_gpu(x), to_gpu(w), Nx.donatable(res_g)), ref, out_t)
          assert_allclose(res_alias, res, out_t)
        else
          fun = fn xv, wv ->
            Nx.sum(Nx.multiply(Nx.as_type(xv, :f32), Nx.new_axis(Nx.as_type(wv, :f32), -1)),
              axes: [1]
            )
            |> Nx.as_type(out_t)
          end

          compiled =
            DarkFlameMaster.compile(fun, [Nx.to_template(x), Nx.to_template(w)], compile_opts)

          assert_allclose(compiled.(to_gpu(x), to_gpu(w)), fun.(x, w), out_t)
        end
      end
    end
  end

  describe "Metal 4 plan lowering for 2-dispatch W4 g64 MoE decode" do
    test "fuses paired, stacked, and shared-residual MoE decode graphs into 2 W4 MoE dispatches" do
      g_qw = make_qw({8, 64, 128}, :bf16, 1, 0.2)
      u_qw = make_qw({8, 64, 128}, :bf16, 2, 0.2)
      d_qw = make_qw({8, 128, 64}, :bf16, 3, 0.2)
      paired = fn x, rw, gq, uq, dq, r -> paired_moe_ffn(x, rw, gq, uq, dq, 4, :bf16, r) end

      for m <- [1, 4] do
        tmpls = [
          Nx.template({m, 128}, :bf16),
          Nx.template({8, 128}, :bf16),
          Nx.to_template(g_qw),
          Nx.to_template(u_qw),
          Nx.to_template(d_qw),
          Nx.donatable(Nx.template({m, 128}, :bf16))
        ]

        assert compile_plan_kids(paired, tmpls) == [139, 136, 149, 151]
      end

      stacked = fn x, rw, guq, dq ->
        {wts, idx} = route_top_k(x, rw, 4)
        gu = Quantization.gather_matmul(x, guq, idx)
        g = Nx.slice_along_axis(gu, 0, 64, axis: -1)
        u = Nx.slice_along_axis(gu, 64, 64, axis: -1)
        d = Quantization.gather_matmul(Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u), dq, idx)

        Nx.as_type(
          Nx.sum(Nx.multiply(Nx.as_type(d, :f32), Nx.new_axis(wts, -1)), axes: [1]),
          :f16
        )
      end

      assert compile_plan_kids(stacked, [
               Nx.template({1, 128}, :f16),
               Nx.template({8, 128}, :f16),
               Nx.to_template(make_qw({8, 128, 128}, :f16, 4, 0.2)),
               Nx.to_template(make_qw({8, 128, 64}, :f16, 5, 0.2))
             ]) == [139, 136, 150, 153]

      shared = fn x, rw, gq, uq, dq, sq ->
        {wts, idx} = route_top_k(x, rw, 4)
        g = Quantization.gather_matmul(x, gq, idx)
        u = Quantization.gather_matmul(x, uq, idx)
        d = Quantization.gather_matmul(Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u), dq, idx)
        sh = Quantization.matmul(x, sq)
        comb = Nx.sum(Nx.multiply(Nx.as_type(d, :f32), Nx.new_axis(wts, -1)), axes: [1])
        Nx.as_type(Nx.add(comb, Nx.as_type(sh, :f32)), :bf16)
      end

      tmpls_sh = [
        Nx.template({1, 128}, :bf16),
        Nx.template({8, 128}, :bf16),
        Nx.to_template(g_qw),
        Nx.to_template(u_qw),
        Nx.to_template(d_qw),
        Nx.to_template(make_qw({128, 128}, :bf16, 9, 0.2))
      ]

      assert compile_plan_kids(shared, tmpls_sh) == [
               139,
               136,
               149,
               ABI.k_gather_qmm_w4g64_combine_shared_bf16()
             ]
    end

    test "fuses MoE combine_shared with trailing broadcast_gated_add and co-schedules top_k_norm sibling" do
      {e, h, inter, g_hc} = {16, 128, 64, 4}
      g_qw = make_qw({e, inter, h}, :bf16, 21, 0.2)
      u_qw = make_qw({e, inter, h}, :bf16, 22, 0.2)
      d_qw = make_qw({e, h, inter}, :bf16, 23, 0.2)
      sgu_qw = make_qw({2 * inter, h}, :bf16, 24, 0.2)
      sdw_qw = make_qw({h, inter}, :bf16, 25, 0.2)
      sgw_qw = make_qw({1, h}, :bf16, 26, 0.2)

      moe_hc = fn x, hyper, inj, rw, gq, uq, dq, sgu, sdw, sgw ->
        {wts, idx} = route_top_k(x, rw, 4)
        gu = Quantization.matmul(x, sgu)
        sg = Nx.slice_along_axis(gu, 0, inter, axis: -1)
        su = Nx.slice_along_axis(gu, inter, inter, axis: -1)
        sh_mid = Nx.multiply(Nx.multiply(sg, Nx.sigmoid(sg)), su)
        sh_out = Quantization.matmul(sh_mid, sdw)
        sh_gate = Nx.sigmoid(Quantization.matmul(x, sgw))
        sh_gated = Nx.multiply(sh_gate, sh_out)

        g = Quantization.gather_matmul(x, gq, idx)
        u = Quantization.gather_matmul(x, uq, idx)
        mid = Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u)
        down = Quantization.gather_matmul(mid, dq, idx)

        comb =
          Nx.sum(Nx.multiply(Nx.as_type(down, :f32), Nx.new_axis(wts, -1)), axes: [1])
          |> Nx.as_type(:bf16)

        mlp_out = Nx.add(comb, sh_gated) |> Nx.reshape({1, 1, h})

        DarkFlameMaster.NN.broadcast_gated_add(hyper, mlp_out, inj, g_hc,
          offset: 8,
          activation: :sigmoid_scale,
          scale_div: g_hc * 1.0,
          scale_mul: 2.0,
          round_act: true
        )
      end

      tmpls = [
        Nx.template({1, h}, :bf16),
        Nx.donatable(Nx.template({1, 1, g_hc * h}, :bf16)),
        Nx.template({1, 1, 8 + g_hc}, :bf16),
        Nx.template({e, h}, :bf16),
        Nx.to_template(g_qw),
        Nx.to_template(u_qw),
        Nx.to_template(d_qw),
        Nx.to_template(sgu_qw),
        Nx.to_template(sdw_qw),
        Nx.to_template(sgw_qw)
      ]

      # Co-schedules 204 directly after 136 and fuses 130+151+181 into combine_shared
      assert compile_plan_kids(moe_hc, tmpls) == [
               139,
               136,
               204,
               149,
               ABI.k_gather_qmm_w4g64_combine_shared_bf16()
             ]
    end
  end

  describe "GPU execution: W4 g64 MoE decode differential parity and OOB safety" do
    @tag :gpu
    test "single gather_matmul decode matches Nx.BinaryBackend across dtypes, modes, odd N, and index widths" do
      opts = decode_compile_opts()

      for {m, k_top, e, n, k, dtype, mode, idx_type, scale} <- [
            {1, 4, 8, 67, 128, {:bf, 16}, :affine, {:s, 32}, 0.3},
            {2, 4, 8, 13, 512, {:bf, 16}, :symmetric, {:s, 64}, 0.3},
            {1, 8, 16, 128, 1024, {:f, 16}, :affine, {:s, 32}, 0.15},
            {4, 2, 6, 37, 256, {:f, 16}, :symmetric, {:s, 64}, 0.2},
            {1, 4, 8, 32, 64, {:bf, 16}, :affine, {:s, 32}, 15.0}
          ] do
        x = aperiodic_tensor({m, k}, dtype, m * 19 + n, 0.35)
        qw = make_qw({e, n, k}, dtype, e * 31 + k, scale, mode)

        ri =
          Nx.tensor(for(i <- 0..(m * k_top - 1), do: rem(i * 5 + 3, e)),
            type: idx_type,
            backend: Nx.BinaryBackend
          )
          |> Nx.reshape({m, k_top})

        fun = fn xv, qwv, r -> Quantization.gather_matmul(xv, qwv, r) end

        c =
          DarkFlameMaster.compile(
            fun,
            [Nx.to_template(x), Nx.to_template(qw), Nx.to_template(ri)],
            opts
          )

        assert_allclose(c.(to_gpu(x), transfer_qw(qw), to_gpu(ri)), fun.(x, qw, ri), dtype)
      end

      # :lhs_indexed x_mode for :s32 and :s64 (including :s64 OOB 2^32 + 1)
      x = aperiodic_tensor({5, 128}, {:bf, 16}, 401, 0.45)
      qw = make_qw({6, 35, 128}, {:bf, 16}, 402, 0.4)
      ri = Nx.tensor([5, 1, 0, 4, 2, 3], type: :s64, backend: Nx.BinaryBackend)
      fun_lhs = fn xv, qwv, li, r -> Quantization.gather_matmul(xv, qwv, r, lhs_indices: li) end

      for {li_type, li_vals} <- [
            {{:s, 32}, [4, 0, 2, 1, 3, 2]},
            {{:s, 64}, [4, 4_294_967_297, 2, -1, 3, -4_294_967_296]}
          ] do
        li = Nx.tensor(li_vals, type: li_type, backend: Nx.BinaryBackend)
        c = DarkFlameMaster.compile(fun_lhs, Enum.map([x, qw, li, ri], &Nx.to_template/1), opts)
        prefill_dirty_pool!(6 * 35 * 2)
        got = c.(to_gpu(x), transfer_qw(qw), to_gpu(li), to_gpu(ri))
        assert_allclose(got, fun_lhs.(x, qw, li, ri), {:bf, 16})

        if li_type == {:s, 64} do
          got_h = Nx.backend_copy(got, Nx.BinaryBackend)

          for row <- [1, 3, 5],
              do:
                assert(
                  Enum.all?(Nx.slice(got_h, [row, 0], [1, 35]) |> to_host_f32(), &(&1 == 0.0))
                )
        end
      end
    end

    @tag :gpu
    test "fused 2-dispatch MoE decode (paired & stacked, residual & donation) matches Nx.BinaryBackend" do
      opts = decode_compile_opts()

      for {m, k_top, e, h, h_out, inter, dtype, mode} <- [
            {1, 8, 16, 256, 256, 128, {:bf, 16}, :affine},
            {1, 4, 10, 128, 131, 64, {:bf, 16}, :symmetric},
            {4, 4, 12, 192, 192, 64, {:f, 16}, :affine},
            {1, 4, 8, 384, 128, 64, {:bf, 16}, :affine},
            {1, 4, 8, 640, 128, 64, {:f, 16}, :affine},
            {1, 4, 8, 256, 128, 320, {:bf, 16}, :affine}
          ] do
        x = aperiodic_tensor({m, h}, dtype, m * 41 + h, 0.35)
        rw = aperiodic_tensor({e, h}, dtype, e * 13 + h, 0.25)
        gq = make_qw({e, inter, h}, dtype, 100 + h, 0.2, mode)
        uq = make_qw({e, inter, h}, dtype, 200 + h, 0.2, mode)
        dq = make_qw({e, h_out, inter}, dtype, 300 + h_out, 0.2, mode)
        res = aperiodic_tensor({m, h_out}, dtype, 400 + m, 0.3)
        fun = fn xv, rwv, g, u, d, rv -> paired_moe_ffn(xv, rwv, g, u, d, k_top, dtype, rv) end
        ref = fun.(x, rw, gq, uq, dq, res)

        tmpls =
          Enum.map([x, rw, gq, uq, dq], &Nx.to_template/1) ++ [Nx.donatable(Nx.to_template(res))]

        c = DarkFlameMaster.compile(fun, tmpls, opts)

        res_don = Nx.donatable(to_gpu(res))
        m4? = metal4_enabled?()

        res_addr =
          if m4? do
            {:ok, addr, _} = GPU.to_pointer(res_don.data.ref, sync: false)
            addr
          end

        got_don =
          c.(to_gpu(x), to_gpu(rw), transfer_qw(gq), transfer_qw(uq), transfer_qw(dq), res_don)

        if m4? do
          {:ok, got_addr, _} = GPU.to_pointer(got_don.data.ref, sync: false)
          assert got_addr == res_addr
        end

        assert_allclose(got_don, ref, dtype)

        res_g = to_gpu(res)
        res_alias = Nx.reshape(res_g, {m * h_out})

        assert_allclose(
          c.(
            to_gpu(x),
            to_gpu(rw),
            transfer_qw(gq),
            transfer_qw(uq),
            transfer_qw(dq),
            Nx.donatable(res_g)
          ),
          ref,
          dtype
        )

        assert_allclose(res_alias, res, dtype)
      end

      # Stacked gate_up + split_swiglu + down/combine
      x = aperiodic_tensor({1, 256}, {:bf, 16}, 501, 0.3)
      rw = aperiodic_tensor({12, 256}, {:bf, 16}, 502, 0.25)
      guq = make_qw({12, 256, 256}, {:bf, 16}, 503, 0.2)
      dq = make_qw({12, 256, 128}, {:bf, 16}, 504, 0.2)

      stacked = fn xv, rwv, gu_w, d_w ->
        {wts, idx} = route_top_k(xv, rwv, 4)
        gu = Quantization.gather_matmul(xv, gu_w, idx)
        g = Nx.slice_along_axis(gu, 0, 128, axis: -1)
        u = Nx.slice_along_axis(gu, 128, 128, axis: -1)
        d = Quantization.gather_matmul(Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u), d_w, idx)

        Nx.as_type(
          Nx.sum(Nx.multiply(Nx.as_type(d, :f32), Nx.new_axis(wts, -1)), axes: [1]),
          :bf16
        )
      end

      c_st = DarkFlameMaster.compile(stacked, Enum.map([x, rw, guq, dq], &Nx.to_template/1), opts)

      assert_allclose(
        c_st.(to_gpu(x), to_gpu(rw), transfer_qw(guq), transfer_qw(dq)),
        stacked.(x, rw, guq, dq),
        {:bf, 16},
        {5.0e-2, 5.0e-2}
      )
    end

    @tag :gpu
    test "adversarial OOB expert IDs (-1, E, INT_MAX, INT_MIN) safely produce zeros across DEC, GLU, and COMBINE" do
      opts = decode_compile_opts()
      {e, h, inter} = {6, 128, 64}
      x = aperiodic_tensor({2, h}, {:bf, 16}, 601, 0.45)
      gq = make_qw({e, inter, h}, {:bf, 16}, 602, 0.35)
      uq = make_qw({e, inter, h}, {:bf, 16}, 603, 0.35)
      dq = make_qw({e, h, inter}, {:bf, 16}, 604, 0.35)
      res = aperiodic_tensor({2, h}, {:bf, 16}, 605, 0.45)

      wts =
        Nx.tensor([[0.4, 0.3, 0.2, 0.1], [0.25, 0.25, 0.25, 0.25]],
          type: :f32,
          backend: Nx.BinaryBackend
        )

      for {idx_type, bad_rows} <- [
            {{:s, 32}, [[-1, 2, e, 2_147_483_647], [-2_147_483_648, e + 50, -99, e]]},
            {{:s, 64},
             [
               [-1, 3, 4_294_967_297, 9_223_372_036_854_775_807],
               [-9_223_372_036_854_775_808, e, 0xFFFF_FFFF, -7]
             ]}
          ] do
        idx = Nx.tensor(bad_rows, type: idx_type, backend: Nx.BinaryBackend)

        c_dec =
          DarkFlameMaster.compile(
            fn xv, qwv, r -> Quantization.gather_matmul(xv, qwv, r) end,
            Enum.map([x, gq, idx], &Nx.to_template/1),
            opts
          )

        prefill_dirty_pool!(2 * 4 * inter * 2)
        got_dec = c_dec.(to_gpu(x), transfer_qw(gq), to_gpu(idx))
        assert_allclose(got_dec, Quantization.gather_matmul(x, gq, idx), {:bf, 16})
        got_h = Nx.backend_copy(got_dec, Nx.BinaryBackend)

        for slot <- [0, 2, 3],
            do:
              assert(
                Enum.all?(
                  Nx.slice(got_h, [0, slot, 0], [1, 1, inter]) |> to_host_f32(),
                  &(&1 == 0.0)
                )
              )

        assert Enum.all?(Nx.slice(got_h, [1, 0, 0], [1, 4, inter]) |> to_host_f32(), &(&1 == 0.0))

        moe_fun = fn xv, g_w, u_w, d_w, ri, wv, rv ->
          g = Quantization.gather_matmul(xv, g_w, ri)
          u = Quantization.gather_matmul(xv, u_w, ri)
          d = Quantization.gather_matmul(Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u), d_w, ri)
          comb = Nx.sum(Nx.multiply(Nx.as_type(d, :f32), Nx.new_axis(wv, -1)), axes: [1])
          Nx.as_type(Nx.add(comb, Nx.as_type(rv, :f32)), :bf16)
        end

        c_moe =
          DarkFlameMaster.compile(
            moe_fun,
            Enum.map([x, gq, uq, dq, idx, wts, res], &Nx.to_template/1),
            opts
          )

        got_moe =
          c_moe.(
            to_gpu(x),
            transfer_qw(gq),
            transfer_qw(uq),
            transfer_qw(dq),
            to_gpu(idx),
            to_gpu(wts),
            to_gpu(res)
          )

        assert_allclose(got_moe, moe_fun.(x, gq, uq, dq, idx, wts, res), {:bf, 16})

        assert max_abs_diff(
                 got_moe |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.slice([1, 0], [1, h]),
                 Nx.slice(res, [1, 0], [1, h])
               ) == 0.0
      end
    end
  end

  describe "Metal 4 plan lowering for GPU-sorted adaptive W4 g64 MoE prefill" do
    test "shares ONE MOE_ROUTE_PLAN across gate, up, and down for M=16, 128, 512 and switches dynamically" do
      prev_glu_env = System.get_env("DFM_M4_MOE_EXPERT_GLU")
      System.put_env("DFM_M4_MOE_EXPERT_GLU", "1")

      try do
        moe = fn x, rw, gq, uq, dq, r -> paired_moe_ffn(x, rw, gq, uq, dq, 4, :bf16, r) end
        gq = make_qw({16, 64, 128}, :bf16, 11, 0.2)
        uq = make_qw({16, 64, 128}, :bf16, 12, 0.2)
        dq = make_qw({16, 128, 64}, :bf16, 13, 0.2)

        for m <- [16, 128, 512] do
          tmpls = [
            Nx.template({m, 128}, :bf16),
            Nx.template({16, 128}, :bf16),
            Nx.to_template(gq),
            Nx.to_template(uq),
            Nx.to_template(dq),
            Nx.donatable(Nx.template({m, 128}, :bf16))
          ]

          assert compile_plan_kids(moe, tmpls, staged_w4_ok: true, prefill_nax_ok: true) == [
                   140,
                   136,
                   155,
                   215,
                   156,
                   141
                 ]
        end

        dyn_tmpls = [
          DarkFlameMaster.dyn({:m, 128}, :bf16),
          Nx.template({16, 128}, :bf16),
          Nx.to_template(gq),
          Nx.to_template(uq),
          Nx.to_template(dq),
          DarkFlameMaster.dyn({:m, 128}, :bf16, donatable?: true)
        ]

        {dyn_graph, _} = Dynamic.build_graph(moe, dyn_tmpls, device: :gpu)
        {:ok, dyn_plan} = Metal4Plan.compile(dyn_graph, staged_w4_ok: true, prefill_nax_ok: true)
        {:ok, bin1, _} = Metal4Plan.encode(dyn_plan, {1})
        {:ok, bin24, _} = Metal4Plan.encode(dyn_plan, {24})

        assert Enum.count(plan_kernel_ids(bin1), &(&1 == 149)) == 1 and
                 Enum.count(plan_kernel_ids(bin1), &(&1 == 147)) == 1 and
                 155 not in plan_kernel_ids(bin1)

        assert Enum.count(plan_kernel_ids(bin24), &(&1 == 155)) == 1 and
                 Enum.count(plan_kernel_ids(bin24), &(&1 == 215)) == 1 and
                 Enum.count(plan_kernel_ids(bin24), &(&1 == 156)) == 1

        # Gated strictly on staged_w4_ok (independent of prefill_nax_ok)
        {:ok, no_staged} =
          Metal4Plan.compile(dyn_graph, staged_w4_ok: false, prefill_nax_ok: true)

        assert :unsupported = Metal4Plan.encode(no_staged, {24})

        {:ok, staged_only} =
          Metal4Plan.compile(dyn_graph, staged_w4_ok: true, prefill_nax_ok: false)

        {:ok, bin_so, _} = Metal4Plan.encode(staged_only, {24})

        assert 155 in plan_kernel_ids(bin_so) and 215 in plan_kernel_ids(bin_so) and
                 156 in plan_kernel_ids(bin_so)

        # Adaptive bm selection: sparse (pairs < 12 * E) -> bm=16, dense (pairs >= 12 * E) -> bm=32
        extract_route_and_expert = fn bin ->
          <<_::binary-size(8), ncmd::unsigned-little-32, _::binary-size(12), rest::binary>> = bin

          for idx <- 0..(ncmd - 1) do
            cmd = binary_part(rest, idx * 504, 504)

            <<kid::unsigned-little-16, _::binary-size(14), gx::unsigned-little-32,
              gy::unsigned-little-32, gz::unsigned-little-32, tg_x::unsigned-little-32,
              _::binary-size(8), _args::binary-size(336), params::binary-size(128)>> = cmd

            {kid, {gx, gy, gz}, tg_x, params}
          end
        end

        # M=16, K_top=4, E=16 -> pairs=64 < 192 -> bm=16, max_tiles=4+16+1=21
        {:ok, bin_sparse, _} = Metal4Plan.encode(dyn_plan, {16})
        cmds_sp = extract_route_and_expert.(bin_sparse)
        {155, {1, 1, 1}, 256, rp_sp} = Enum.find(cmds_sp, &(elem(&1, 0) == 155))

        <<64::unsigned-little-32, 16::unsigned-little-32, bm_sp::unsigned-little-32,
          mt_sp::unsigned-little-32, _::binary>> = rp_sp

        assert {bm_sp, mt_sp} == {16, 21}

        [{215, {egx_sp, egy_sp, 1}, 128, egp_sp}] = Enum.filter(cmds_sp, &(elem(&1, 0) == 215))

        <<16::unsigned-little-32, 4::unsigned-little-32, 16::unsigned-little-32,
          n_eg_sp::unsigned-little-32, _::binary-size(24), egfl_sp::unsigned-little-32,
          egbm_sp::unsigned-little-32, egmt_sp::unsigned-little-32, _::binary>> = egp_sp

        bn_sp = if Bitwise.band(egfl_sp, 8) != 0, do: 64, else: 32
        assert {egbm_sp, egmt_sp} == {16, 21}
        assert egx_sp == 21 and egy_sp == div(n_eg_sp + bn_sp - 1, bn_sp)

        # Wide-die policy: forced DFM_M4_MOE_EXPERT_GLU=1 sets skip_gemv+nax_1x4_bn64 at bm=16;
        # default auto policy splits bm=16 into [156, 156, 74] and fuses bm=32 into [215] (skip_gemv).
        {:ok, wide_plan} =
          Metal4Plan.compile(dyn_graph,
            staged_w4_ok: true,
            prefill_nax_ok: true,
            gpu_core_count: 40
          )

        {:ok, bin_w16_forced, _} = Metal4Plan.encode(wide_plan, {16})

        [{215, {21, 1, 1}, 128, egp_w16}] =
          Enum.filter(extract_route_and_expert.(bin_w16_forced), &(elem(&1, 0) == 215))

        <<_::binary-size(40), fl_w16::unsigned-little-32, 16::unsigned-little-32, _::binary>> =
          egp_w16

        assert Bitwise.band(fl_w16, 12) == 12

        {:ok, bin_w128, _} = Metal4Plan.encode(wide_plan, {128})

        [{215, {33, 2, 1}, 128, egp_w128}] =
          Enum.filter(extract_route_and_expert.(bin_w128), &(elem(&1, 0) == 215))

        <<_::binary-size(40), fl_w128::unsigned-little-32, 32::unsigned-little-32, _::binary>> =
          egp_w128

        assert Bitwise.band(fl_w128, 12) == 4

        System.delete_env("DFM_M4_MOE_EXPERT_GLU")
        {:ok, bin_w16_auto, _} = Metal4Plan.encode(wide_plan, {16})
        kids_w16_auto = plan_kernel_ids(bin_w16_auto)
        assert 215 not in kids_w16_auto and Enum.count(kids_w16_auto, &(&1 == 156)) == 3
        assert 74 in kids_w16_auto

        {:ok, bin_w128_auto, _} = Metal4Plan.encode(wide_plan, {128})
        kids_w128_auto = plan_kernel_ids(bin_w128_auto)
        assert 215 in kids_w128_auto and Enum.count(kids_w128_auto, &(&1 == 156)) == 1
        System.put_env("DFM_M4_MOE_EXPERT_GLU", "1")

        experts_sp = Enum.filter(cmds_sp, &(elem(&1, 0) == 156))
        assert length(experts_sp) == 1

        for {156, {gx, gy, 1}, 128, ep} <- experts_sp do
          <<_::binary-size(8), n_ep::unsigned-little-32, _::binary-size(24),
            ebm::unsigned-little-32, emt::unsigned-little-32, _::binary>> = ep

          assert {ebm, emt} == {16, 21}
          assert gx == 21 and gy == div(n_ep + 63, 64)
        end

        # M=128, K_top=4, E=16 -> pairs=512 >= 192 -> bm=32, max_tiles=16+16+1=33
        {:ok, bin_dense, _} = Metal4Plan.encode(dyn_plan, {128})
        cmds_dn = extract_route_and_expert.(bin_dense)
        {155, {1, 1, 1}, 256, rp_dn} = Enum.find(cmds_dn, &(elem(&1, 0) == 155))

        <<512::unsigned-little-32, 16::unsigned-little-32, bm_dn::unsigned-little-32,
          mt_dn::unsigned-little-32, _::binary>> = rp_dn

        assert {bm_dn, mt_dn} == {32, 33}

        [{215, {egx_dn, egy_dn, 1}, 128, egp_dn}] = Enum.filter(cmds_dn, &(elem(&1, 0) == 215))

        <<128::unsigned-little-32, 4::unsigned-little-32, 16::unsigned-little-32,
          n_eg_dn::unsigned-little-32, _::binary-size(28), egbm_dn::unsigned-little-32,
          egmt_dn::unsigned-little-32, _::binary>> = egp_dn

        assert {egbm_dn, egmt_dn} == {32, 33}
        assert egx_dn == 33 and egy_dn == div(n_eg_dn + 31, 32)

        for {156, {gx, gy, 1}, 128, ep} <- Enum.filter(cmds_dn, &(elem(&1, 0) == 156)) do
          <<_::binary-size(8), n_ep::unsigned-little-32, _::binary-size(24),
            ebm::unsigned-little-32, emt::unsigned-little-32, _::binary>> = ep

          assert {ebm, emt} == {32, 33}
          assert gx == 33 and gy == div(n_ep + 63, 64)
        end

        # Explicit opt-out restores split NAX (156, 156) without expert_glu (215) at M=16
        System.put_env("DFM_M4_MOE_EXPERT_GLU", "0")

        tmpls16 = [
          Nx.template({16, 128}, :bf16),
          Nx.template({16, 128}, :bf16),
          Nx.to_template(gq),
          Nx.to_template(uq),
          Nx.to_template(dq),
          Nx.donatable(Nx.template({16, 128}, :bf16))
        ]

        split_kids = compile_plan_kids(moe, tmpls16, staged_w4_ok: true, prefill_nax_ok: true)

        assert 155 in split_kids and 215 not in split_kids and
                 Enum.count(split_kids, &(&1 == 156)) == 3
      after
        case prev_glu_env do
          nil -> System.delete_env("DFM_M4_MOE_EXPERT_GLU")
          val -> System.put_env("DFM_M4_MOE_EXPERT_GLU", val)
        end
      end
    end
  end

  describe "GPU execution: GPU-sorted adaptive W4 g64 MoE prefill differential parity and safety" do
    @tag :gpu
    test "uniform prefill MoE matches Nx.BinaryBackend at M=16, 128, 512 across bf16/f16 and affine/symmetric" do
      opts = prefill_compile_opts()

      for {m, k_top, e, h, h_out, inter, dtype, mode} <- [
            {16, 4, 16, 192, 131, 64, {:bf, 16}, :affine},
            {32, 4, 10, 256, 128, 64, {:f, 16}, :symmetric},
            {128, 4, 32, 128, 128, 64, {:bf, 16}, :affine},
            {128, 2, 12, 128, 133, 64, {:f, 16}, :affine},
            {512, 4, 16, 64, 64, 64, {:bf, 16}, :symmetric}
          ] do
        x = aperiodic_tensor({m, h}, dtype, m * 7 + h, 0.35)
        rw = aperiodic_tensor({e, h}, dtype, e * 19 + h, 0.25)
        gq = make_qw({e, inter, h}, dtype, 701 + m, 0.25, mode)
        uq = make_qw({e, inter, h}, dtype, 702 + m, 0.25, mode)
        dq = make_qw({e, h_out, inter}, dtype, 703 + m, 0.25, mode)
        res = aperiodic_tensor({m, h_out}, dtype, 704 + m, 0.25)
        fun = fn xv, rwv, g, u, d, rv -> paired_moe_ffn(xv, rwv, g, u, d, k_top, dtype, rv) end

        tmpls =
          Enum.map([x, rw, gq, uq, dq], &Nx.to_template/1) ++ [Nx.donatable(Nx.to_template(res))]

        c = DarkFlameMaster.compile(fun, tmpls, opts)

        got =
          c.(
            to_gpu(x),
            to_gpu(rw),
            transfer_qw(gq),
            transfer_qw(uq),
            transfer_qw(dq),
            Nx.donatable(to_gpu(res))
          )

        tol = if dtype == {:bf, 16}, do: {5.0e-2, 5.0e-2}, else: {1.5e-2, 1.5e-2}
        assert_allclose(got, fun.(x, rw, gq, uq, dq, res), dtype, tol)
      end
    end

    @tag :gpu
    test "heavily skewed routing (all tokens -> 1 expert, multi-tile count > 64, empty experts, lhs_indexed)" do
      opts = prefill_compile_opts()
      {e, h, n_out, m, k_top} = {16, 128, 131, 48, 4}
      x = aperiodic_tensor({m, h}, {:bf, 16}, 801, 0.35)
      qw = make_qw({e, n_out, h}, {:bf, 16}, 802, 0.3)

      all_to_one = Nx.broadcast(Nx.tensor(5, type: :s32, backend: Nx.BinaryBackend), {m, k_top})

      mixed_list =
        List.duplicate(0, 3) ++
          List.duplicate(2, 19) ++ List.duplicate(7, 45) ++ List.duplicate(11, 125)

      mixed_s64 =
        Nx.tensor(mixed_list, type: :s64, backend: Nx.BinaryBackend) |> Nx.reshape({m, k_top})

      for idx <- [all_to_one, mixed_s64] do
        c =
          DarkFlameMaster.compile(
            fn xv, qwv, r -> Quantization.gather_matmul(xv, qwv, r) end,
            Enum.map([x, qw, idx], &Nx.to_template/1),
            opts
          )

        assert_allclose(
          c.(to_gpu(x), transfer_qw(qw), to_gpu(idx)),
          Quantization.gather_matmul(x, qw, idx),
          {:bf, 16}
        )
      end

      lhs_vals = for i <- 0..95, do: rem(i * 7 + 3, m)

      rhs_idx =
        Nx.tensor(for(i <- 0..95, do: if(i < 50, do: 3, else: rem(i, 4))),
          type: :s64,
          backend: Nx.BinaryBackend
        )

      fun_lhs = fn xv, qwv, li, ri -> Quantization.gather_matmul(xv, qwv, ri, lhs_indices: li) end

      for li_type <- [{:s, 32}, {:s, 64}] do
        li = Nx.tensor(lhs_vals, type: li_type, backend: Nx.BinaryBackend)
        tmpls = Enum.map([x, qw, li, rhs_idx], &Nx.to_template/1)

        if metal4_enabled?(),
          do: assert(compile_plan_kids(fun_lhs, tmpls, staged_w4_ok: true) == [155, 156])

        c = DarkFlameMaster.compile(fun_lhs, tmpls, opts)

        assert_allclose(
          c.(to_gpu(x), transfer_qw(qw), to_gpu(li), to_gpu(rhs_idx)),
          fun_lhs.(x, qw, li, rhs_idx),
          {:bf, 16}
        )
      end
    end

    @tag :gpu
    test "adversarial OOB expert IDs and OOB lhs_indices on prefill produce exact zeros safely" do
      opts = prefill_compile_opts()
      {e, h, inter, m, k_top} = {6, 128, 64, 20, 4}
      x = aperiodic_tensor({m, h}, {:bf, 16}, 901, 0.5)
      qw = make_qw({e, inter, h}, {:bf, 16}, 902, 0.4)

      for {idx_type, bad_vals} <- [
            {{:s, 32}, [-1, e, 2_147_483_647, -2_147_483_648]},
            {{:s, 64},
             [-1, e, 4_294_967_297, 9_223_372_036_854_775_807, -9_223_372_036_854_775_808]}
          ] do
        mixed_flat =
          for pos <- 0..79,
              do:
                if(rem(pos, 5) == 0,
                  do: Enum.at(bad_vals, rem(div(pos, 5), length(bad_vals))),
                  else: rem(pos, e)
                )

        ri =
          Nx.tensor(mixed_flat, type: idx_type, backend: Nx.BinaryBackend)
          |> Nx.reshape({m, k_top})

        c =
          DarkFlameMaster.compile(
            fn xv, qwv, r -> Quantization.gather_matmul(xv, qwv, r) end,
            Enum.map([x, qw, ri], &Nx.to_template/1),
            opts
          )

        prefill_dirty_pool!(m * k_top * inter * 2)
        got = c.(to_gpu(x), transfer_qw(qw), to_gpu(ri))
        assert_allclose(got, Quantization.gather_matmul(x, qw, ri), {:bf, 16})
        got_h = Nx.backend_copy(got, Nx.BinaryBackend)

        for {exp_id, pos} <- Enum.with_index(mixed_flat), exp_id < 0 or exp_id >= e do
          assert Enum.all?(
                   Nx.slice(got_h, [div(pos, k_top), rem(pos, k_top), 0], [1, 1, inter])
                   |> to_host_f32(),
                   &(&1 == 0.0)
                 )
        end
      end

      rhs_ok =
        Nx.tensor(List.duplicate(0, 4) ++ List.duplicate(1, 72),
          type: :s32,
          backend: Nx.BinaryBackend
        )

      fun_lhs = fn xv, qwv, li, ri -> Quantization.gather_matmul(xv, qwv, ri, lhs_indices: li) end

      for {li_type, oob_hi} <- [{{:s, 32}, 2_147_483_647}, {{:s, 64}, 4_294_967_297}] do
        lhs_vals =
          [-1, m, 0, oob_hi] ++ for(i <- 0..71, do: if(rem(i, 9) == 0, do: -5, else: rem(i, m)))

        li = Nx.tensor(lhs_vals, type: li_type, backend: Nx.BinaryBackend)

        c =
          DarkFlameMaster.compile(fun_lhs, Enum.map([x, qw, li, rhs_ok], &Nx.to_template/1), opts)

        prefill_dirty_pool!(length(lhs_vals) * inter * 2)
        got = c.(to_gpu(x), transfer_qw(qw), to_gpu(li), to_gpu(rhs_ok))
        assert_allclose(got, fun_lhs.(x, qw, li, rhs_ok), {:bf, 16})
        got_h = Nx.backend_copy(got, Nx.BinaryBackend)

        for {lv, row} <- Enum.with_index(lhs_vals), lv < 0 or lv >= m do
          assert Enum.all?(Nx.slice(got_h, [row, 0], [1, inter]) |> to_host_f32(), &(&1 == 0.0))
        end
      end
    end

    @tag :gpu
    test "dynamic M MoE graph executes accurately at both M=1 (decode) and M=24 (prefill)" do
      {e, h, inter} = {12, 128, 64}
      rw = aperiodic_tensor({e, h}, {:bf, 16}, 950, 0.45)
      gq = make_qw({e, inter, h}, {:bf, 16}, 951, 0.55)
      uq = make_qw({e, inter, h}, {:bf, 16}, 952, 0.55)
      dq = make_qw({e, h, inter}, {:bf, 16}, 953, 0.55)
      fun = fn xv, rwv, g, u, d -> paired_moe_ffn(xv, rwv, g, u, d, 4, {:bf, 16}) end

      c =
        DarkFlameMaster.compile(
          fun,
          [DarkFlameMaster.dyn({:m, h}, :bf16) | Enum.map([rw, gq, uq, dq], &Nx.to_template/1)],
          prefill_compile_opts()
        )

      {rw_g, g_g, u_g, d_g} = {to_gpu(rw), transfer_qw(gq), transfer_qw(uq), transfer_qw(dq)}

      for m <- [1, 24] do
        x = aperiodic_tensor({m, h}, {:bf, 16}, 960 + m, 0.75)

        assert_allclose(
          c.(to_gpu(x), rw_g, g_g, u_g, d_g),
          fun.(x, rw, gq, uq, dq),
          {:bf, 16},
          {5.0e-2, 5.0e-2}
        )
      end
    end

    @tag :gpu
    test "gated residual fusion fires on GATHER_QMM_W4G64_COMBINE (decode) and WEIGHTED_COMBINE (prefill)" do
      opts = prefill_compile_opts()
      staged_w4_ok? = staged_w4_enabled?()
      {e, h, inter} = {12, 128, 64}

      for {dtype, dec_kid, pre_kid} <- [
            {{:bf, 16}, ABI.k_gather_qmm_w4g64_combine_shared_bf16(), 141},
            {{:f, 16}, ABI.k_gather_qmm_w4g64_combine_shared_f16(), 143}
          ] do
        rw = aperiodic_tensor({e, h}, dtype, 1501, 0.25)
        gq = make_qw({e, inter, h}, dtype, 1502, 0.2)
        uq = make_qw({e, inter, h}, dtype, 1503, 0.2)
        dq = make_qw({e, h, inter}, dtype, 1504, 0.2)
        sguq = make_qw({2 * inter, h}, dtype, 1505, 0.45)
        sdwq = make_qw({h, inter}, dtype, 1506, 0.45)
        sgwq = make_qw({1, h}, dtype, 1507, 1.1)

        moe_shared = fn xv, rwv, g, u, d, sgu, sdw, sgw ->
          {b, t, dd} = Nx.shape(xv)
          x2d = Nx.reshape(xv, {b * t, dd})
          gu = Quantization.matmul(x2d, sgu)
          sg = Nx.slice_along_axis(gu, 0, inter, axis: -1)
          su = Nx.slice_along_axis(gu, inter, inter, axis: -1)
          sh_out = Quantization.matmul(Nx.multiply(Nx.multiply(sg, Nx.sigmoid(sg)), su), sdw)
          sh_gated = Nx.multiply(Nx.sigmoid(Quantization.matmul(x2d, sgw)), sh_out)
          Nx.reshape(paired_moe_ffn(x2d, rwv, g, u, d, 4, dtype, sh_gated), {b, t, dd})
        end

        for {m, exp_kid} <- [{1, dec_kid}, {4, dec_kid}, {19, pre_kid}] do
          x = aperiodic_tensor({1, m, h}, dtype, 1510 + m, 0.6)
          tmpls = Enum.map([x, rw, gq, uq, dq, sguq, sdwq, sgwq], &Nx.to_template/1)

          if metal4_enabled?() and (m <= 8 or staged_w4_ok?) do
            kids = compile_plan_kids(moe_shared, tmpls)
            assert exp_kid in kids and Enum.all?(kids, &(&1 < 32_768))
          end

          c =
            DarkFlameMaster.compile(
              moe_shared,
              tmpls,
              if(m <= 8, do: decode_compile_opts(), else: opts)
            )

          got =
            c.(
              to_gpu(x),
              to_gpu(rw),
              transfer_qw(gq),
              transfer_qw(uq),
              transfer_qw(dq),
              transfer_qw(sguq),
              transfer_qw(sdwq),
              transfer_qw(sgwq)
            )

          assert_allclose(
            got,
            moe_shared.(x, rw, gq, uq, dq, sguq, sdwq, sgwq),
            dtype,
            {5.0e-2, 5.0e-2}
          )
        end
      end

      # Self-aliased residual and gate (res * sigmoid(res)) must not donate unsafely
      x_sa = deterministic_tensor({2, 4, h}, {:bf, 16}, 1550, 0.3)
      w_sa = deterministic_tensor({2, 4}, {:f, 32}, 1551, 0.2) |> Nx.add(0.3)
      r_sa = deterministic_tensor({2, h}, {:bf, 16}, 1552, 0.4)

      sa_fun = fn xv, wv, rv ->
        comb = Nx.sum(Nx.multiply(Nx.as_type(xv, :f32), Nx.new_axis(wv, -1)), axes: [1])
        Nx.as_type(Nx.add(comb, Nx.as_type(Nx.multiply(rv, Nx.sigmoid(rv)), :f32)), :bf16)
      end

      c_sa =
        DarkFlameMaster.compile(
          sa_fun,
          [Nx.to_template(x_sa), Nx.to_template(w_sa), Nx.donatable(Nx.to_template(r_sa))],
          opts
        )

      assert_allclose(
        c_sa.(to_gpu(x_sa), to_gpu(w_sa), Nx.donatable(to_gpu(r_sa))),
        sa_fun.(x_sa, w_sa, r_sa),
        {:bf, 16}
      )
    end

    @tag :gpu
    test "narrow-N multi-SG W4 GEMV and fused SwiGLU sibling-gate GEMV lower and match reference" do
      opts = decode_compile_opts()

      for {dtype, narrow_kid, aux_kid} <- [{{:bf, 16}, 202, 204}, {{:f, 16}, 203, 205}],
          mode <- [:affine, :symmetric] do
        for {n, k} <- [{12, 2048}, {1, 1024}] do
          x = aperiodic_tensor({1, k}, dtype, 1600 + n, 0.25)
          qw = make_qw({n, k}, dtype, 1620 + n, 0.25, mode)
          fun = fn xv, w -> Quantization.matmul(xv, w) end
          tmpls = [Nx.to_template(x), Nx.to_template(qw)]
          assert compile_plan_kids(fun, tmpls) == [narrow_kid]
          c = DarkFlameMaster.compile(fun, tmpls, opts)
          assert_allclose(c.(to_gpu(x), transfer_qw(qw)), fun.(x, qw), dtype)
        end

        {inter, k, n_aux} = {64, 1024, 3}
        x = aperiodic_tensor({1, k}, dtype, 1650, 0.25)
        w_gu = make_qw({2 * inter, k}, dtype, 1651, 0.25, mode)
        w_dn = make_qw({k, inter}, dtype, 1652, 0.25, mode)
        w_aux = make_qw({n_aux, k}, dtype, 1653, 0.25, mode)

        # Intervening down-projection sits between SwiGLU and aux sibling GEMV
        sib_fun = fn xv, gu, dn, ax ->
          p = Quantization.matmul(xv, gu)
          g = Nx.slice_along_axis(p, 0, inter, axis: -1)
          u = Nx.slice_along_axis(p, inter, inter, axis: -1)
          mid = Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u)
          down = Quantization.matmul(mid, dn)
          aux = Quantization.matmul(xv, ax)
          {down, aux}
        end

        tmpls = Enum.map([x, w_gu, w_dn, w_aux], &Nx.to_template/1)
        kids = compile_plan_kids(sib_fun, tmpls)
        assert aux_kid in kids and length(kids) == 2

        c = DarkFlameMaster.compile(sib_fun, tmpls, opts)
        {gd, ga} = c.(to_gpu(x), transfer_qw(w_gu), transfer_qw(w_dn), transfer_qw(w_aux))
        {rd, ra} = sib_fun.(x, w_gu, w_dn, w_aux)
        assert_allclose(gd, rd, dtype)
        assert_allclose(ga, ra, dtype)
      end

      # Donation safety: aux donating an input read by an intervening op must not be hoisted above it
      x_d = aperiodic_tensor({1, 64}, {:bf, 16}, 1680, 0.3)
      d16 = aperiodic_tensor({1, 16}, {:bf, 16}, 1683, 0.4)
      w_gu_d = make_qw({128, 64}, {:bf, 16}, 1681, 0.3, :affine)
      w_aux_d = make_qw({16, 64}, {:bf, 16}, 1682, 0.3, :affine)

      don_fun = fn xv, d_in, gu, ax ->
        p = Quantization.matmul(xv, gu)
        g = Nx.slice_along_axis(p, 0, 64, axis: -1)
        u = Nx.slice_along_axis(p, 64, 64, axis: -1)
        mid = Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u)
        inter_d = Nx.add(d_in, Nx.tensor(1.0, type: :bf16))
        aux = Quantization.matmul(xv, ax)
        {mid, inter_d, aux}
      end

      don_tmpls = [
        Nx.to_template(x_d),
        Nx.donatable(Nx.to_template(d16)),
        Nx.to_template(w_gu_d),
        Nx.to_template(w_aux_d)
      ]

      c_don = DarkFlameMaster.compile(don_fun, don_tmpls, opts)

      {gm, gi, ga} =
        c_don.(to_gpu(x_d), Nx.donatable(to_gpu(d16)), transfer_qw(w_gu_d), transfer_qw(w_aux_d))

      {rm, ri, ra} = don_fun.(x_d, d16, w_gu_d, w_aux_d)
      assert_allclose(gm, rm, {:bf, 16})
      assert_allclose(gi, ri, {:bf, 16})
      assert_allclose(ga, ra, {:bf, 16})
    end

    @tag :gpu
    test "zero-SMEM W4 g64 expert prefill handles extreme scale/bias precision, f16 overflow fallback, and unaligned x/N on both <=16 and >16 tiles" do
      opts = prefill_compile_opts()

      # 1) BF16 exact-F32 dequant precision (scale=65536, bias=0.015625, nibbles=0 -> exact bias)
      # Exercises both sparse (count=12 <= 16) and dense (count=28 > 16) expert tiles.
      {e, n, k, m, k_top} = {4, 67, 64, 10, 4}
      x_bf = Nx.broadcast(Nx.tensor(1.0, type: :bf16, backend: Nx.BinaryBackend), {m, k})

      packed =
        Nx.broadcast(Nx.tensor(0, type: :u32, backend: Nx.BinaryBackend), {e, n, div(k, 8)})

      scales =
        Nx.broadcast(Nx.tensor(65_536.0, type: :bf16, backend: Nx.BinaryBackend), {e, n, 1})

      biases =
        Nx.broadcast(Nx.tensor(0.015625, type: :bf16, backend: Nx.BinaryBackend), {e, n, 1})

      qw_bf = Quantization.new(packed, scales, biases, bits: 4, group_size: 64, mode: :affine)

      # Route 28 pairs to expert 0 (>16 path), 12 pairs to expert 1 (<=16 path)
      idx_list = List.duplicate(0, 28) ++ List.duplicate(1, 12)
      ri = Nx.tensor(idx_list, type: :s32, backend: Nx.BinaryBackend) |> Nx.reshape({m, k_top})

      fun_g = fn xv, qwv, r -> Quantization.gather_matmul(xv, qwv, r) end
      c_bf = DarkFlameMaster.compile(fun_g, Enum.map([x_bf, qw_bf, ri], &Nx.to_template/1), opts)
      got_bf = c_bf.(to_gpu(x_bf), transfer_qw(qw_bf), to_gpu(ri))
      # Each row dot product = 64 * (1.0 * 0.015625) = 1.0
      expected_bf =
        Nx.broadcast(Nx.tensor(1.0, type: :f32, backend: Nx.BinaryBackend), {m, k_top, n})

      assert max_abs_diff(got_bf, expected_bf) <= 1.0e-3

      # 2) F16 weight-overflow fallback (scale=8192 -> 15*8192 > 65504) on both <=16 and >16 tiles
      # Nibble 1 -> weight = 8192.0, x = 0.0009765625 (2^-10) -> dot = 64 * 8.0 = 512.0 (finite in f16)
      x_f16 = Nx.broadcast(Nx.tensor(0.0009765625, type: :f16, backend: Nx.BinaryBackend), {m, k})

      packed_1 =
        Nx.broadcast(
          Nx.tensor(0x1111_1111, type: :u32, backend: Nx.BinaryBackend),
          {e, n, div(k, 8)}
        )

      scales_ovf =
        Nx.broadcast(Nx.tensor(8192.0, type: :f16, backend: Nx.BinaryBackend), {e, n, 1})

      biases_ovf = Nx.broadcast(Nx.tensor(0.0, type: :f16, backend: Nx.BinaryBackend), {e, n, 1})

      qw_f16 =
        Quantization.new(packed_1, scales_ovf, biases_ovf, bits: 4, group_size: 64, mode: :affine)

      c_f16 =
        DarkFlameMaster.compile(fun_g, Enum.map([x_f16, qw_f16, ri], &Nx.to_template/1), opts)

      got_f16 = c_f16.(to_gpu(x_f16), transfer_qw(qw_f16), to_gpu(ri))

      expected_f16 =
        Nx.broadcast(Nx.tensor(512.0, type: :f32, backend: Nx.BinaryBackend), {m, k_top, n})

      assert max_abs_diff(got_f16, expected_f16) <= 1.0e-2

      # 3) Unaligned x pointer (sliced at odd bf16 element offset) + odd N=13 + symmetric mode
      x_pad = aperiodic_tensor({m * k + 1}, {:bf, 16}, 1701, 0.35)
      qw_sym = make_qw({e, 13, k}, {:bf, 16}, 1702, 0.25, :symmetric)

      fun_unaligned = fn xp, qwv, r ->
        xv = Nx.slice(xp, [1], [m * k]) |> Nx.reshape({m, k})
        Quantization.gather_matmul(xv, qwv, r)
      end

      c_un =
        DarkFlameMaster.compile(
          fun_unaligned,
          Enum.map([x_pad, qw_sym, ri], &Nx.to_template/1),
          opts
        )

      got_un = c_un.(to_gpu(x_pad), transfer_qw(qw_sym), to_gpu(ri))
      assert_allclose(got_un, fun_unaligned.(x_pad, qw_sym, ri), {:bf, 16})
    end

    @tag :gpu
    test "fused expert_glu covers bf16/f16, paired/stacked, routing tile regimes, OOB zeros, overflow fallback, and unaligned x/N" do
      prev_glu_env = System.get_env("DFM_M4_MOE_EXPERT_GLU")
      System.put_env("DFM_M4_MOE_EXPERT_GLU", "1")

      try do
        opts = prefill_compile_opts()

        # 1) Paired (affine/symmetric) and stacked (silu_on_up false/true) across M=2,4,8 (decode 149/150)
        #    and M=12,16,32 (fused expert_glu 215/216), hitting count=1,2,3 (GEMV), 4..16 (NAX), 17..32 (2x2 NAX),
        #    empty experts, and duplicate tokens routed to the same expert.
        for {dtype, dec_kid, exp_kid} <- [{{:bf, 16}, 149, 215}, {{:f, 16}, 150, 216}],
            mode <- [:affine, :symmetric] do
          {e, h, inter, k_top} = {12, 128, 67, 4}
          gq = make_qw({e, inter, h}, dtype, 1801, 0.25, mode)
          uq = make_qw({e, inter, h}, dtype, 1802, 0.25, mode)
          guq = make_qw({e, 2 * inter, h}, dtype, 1803, 0.25, mode)

          paired_glu = fn xv, g, u, ri ->
            gv = Quantization.gather_matmul(xv, g, ri)
            uv = Quantization.gather_matmul(xv, u, ri)
            Nx.multiply(Nx.multiply(gv, Nx.sigmoid(gv)), uv)
          end

          stacked_glu_rev = fn xv, gu, ri ->
            p = Quantization.gather_matmul(xv, gu, ri)
            gv = Nx.slice_along_axis(p, 0, inter, axis: -1)
            uv = Nx.slice_along_axis(p, inter, inter, axis: -1)
            Nx.multiply(gv, Nx.multiply(uv, Nx.sigmoid(uv)))
          end

          for m <- [2, 8, 12, 32] do
            x = aperiodic_tensor({m, h}, dtype, 1810 + m, 0.45)

            # Craft routing with count=1 (exp 0), count=2 (exp 1), count=3 (exp 2), count=5 (exp 3),
            # remaining pairs (up to 28+ at M=32) concentrated on exp 4, and experts 5..11 left empty.
            # Also include duplicate expert assignment within a single token row.
            base_pairs = [0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3]
            total_p = m * k_top

            idx_flat =
              if total_p <= length(base_pairs) do
                Enum.take(base_pairs, total_p)
              else
                base_pairs ++ List.duplicate(4, total_p - length(base_pairs))
              end

            ri =
              Nx.tensor(idx_flat, type: :s32, backend: Nx.BinaryBackend)
              |> Nx.reshape({m, k_top})

            p_tmpls = Enum.map([x, gq, uq, ri], &Nx.to_template/1)
            s_tmpls = Enum.map([x, guq, ri], &Nx.to_template/1)

            if metal4_enabled?() and (m <= 8 or staged_w4_enabled?()) do
              expected_kids = if m <= 8, do: [dec_kid], else: [155, exp_kid]
              assert compile_plan_kids(paired_glu, p_tmpls) == expected_kids
              assert compile_plan_kids(stacked_glu_rev, s_tmpls) == expected_kids
            end

            run_opts = if m <= 8, do: decode_compile_opts(), else: opts
            cp = DarkFlameMaster.compile(paired_glu, p_tmpls, run_opts)
            cs = DarkFlameMaster.compile(stacked_glu_rev, s_tmpls, run_opts)

            assert_allclose(
              cp.(to_gpu(x), transfer_qw(gq), transfer_qw(uq), to_gpu(ri)),
              paired_glu.(x, gq, uq, ri),
              dtype
            )

            assert_allclose(
              cs.(to_gpu(x), transfer_qw(guq), to_gpu(ri)),
              stacked_glu_rev.(x, guq, ri),
              dtype
            )
          end
        end

        # 2) OOB expert IDs (s32 & s64) on dirty pool produce exact zeros; unaligned x + odd N works
        {e, n, k, m, k_top} = {6, 37, 64, 12, 4}
        x_pad = aperiodic_tensor({m * k + 1}, {:bf, 16}, 1850, 0.35)
        gq_o = make_qw({e, n, k}, {:bf, 16}, 1851, 0.3, :affine)
        uq_o = make_qw({e, n, k}, {:bf, 16}, 1852, 0.3, :affine)

        idx_oob =
          for pos <- 0..(m * k_top - 1),
              do: if(rem(pos, 6) == 0, do: -1, else: if(rem(pos, 6) == 3, do: e + 2, else: 0))

        ri_oob =
          Nx.tensor(idx_oob, type: :s32, backend: Nx.BinaryBackend) |> Nx.reshape({m, k_top})

        fun_un_oob = fn xp, g, u, r ->
          xv = Nx.slice(xp, [1], [m * k]) |> Nx.reshape({m, k})
          gv = Quantization.gather_matmul(xv, g, r)
          uv = Quantization.gather_matmul(xv, u, r)
          Nx.multiply(Nx.multiply(gv, Nx.sigmoid(gv)), uv)
        end

        c_oob =
          DarkFlameMaster.compile(
            fun_un_oob,
            Enum.map([x_pad, gq_o, uq_o, ri_oob], &Nx.to_template/1),
            opts
          )

        prefill_dirty_pool!(m * k_top * n * 2)
        got_oob = c_oob.(to_gpu(x_pad), transfer_qw(gq_o), transfer_qw(uq_o), to_gpu(ri_oob))
        assert_allclose(got_oob, fun_un_oob.(x_pad, gq_o, uq_o, ri_oob), {:bf, 16})
        got_oob_h = Nx.backend_copy(got_oob, Nx.BinaryBackend)

        for {exp_id, pos} <- Enum.with_index(idx_oob), exp_id < 0 or exp_id >= e do
          assert Enum.all?(
                   Nx.slice(got_oob_h, [div(pos, k_top), rem(pos, k_top), 0], [1, 1, n])
                   |> to_host_f32(),
                   &(&1 == 0.0)
                 )
        end

        # 3) F16 weight-overflow fallback on expert_glu (count=28 > 16 and count=12 <= 16):
        #    nibble 1, scale=8192 -> 15*8192 > 65504 triggers fallback; x=2^-15 -> dot=16 -> silu(16)*16 ~ 256
        {ef, nf, kf, mf, ktf} = {4, 35, 64, 10, 4}

        xf =
          Nx.broadcast(
            Nx.tensor(0.000030517578125, type: :f16, backend: Nx.BinaryBackend),
            {mf, kf}
          )

        pk1 =
          Nx.broadcast(
            Nx.tensor(0x1111_1111, type: :u32, backend: Nx.BinaryBackend),
            {ef, nf, div(kf, 8)}
          )

        scf = Nx.broadcast(Nx.tensor(8192.0, type: :f16, backend: Nx.BinaryBackend), {ef, nf, 1})
        bif = Nx.broadcast(Nx.tensor(0.0, type: :f16, backend: Nx.BinaryBackend), {ef, nf, 1})
        qwf = Quantization.new(pk1, scf, bif, bits: 4, group_size: 64, mode: :affine)

        rif =
          Nx.tensor(List.duplicate(0, 28) ++ List.duplicate(1, 12),
            type: :s32,
            backend: Nx.BinaryBackend
          )
          |> Nx.reshape({mf, ktf})

        fun_ovf = fn xv, g, u, r ->
          gv = Quantization.gather_matmul(xv, g, r)
          uv = Quantization.gather_matmul(xv, u, r)
          Nx.multiply(Nx.multiply(gv, Nx.sigmoid(gv)), uv)
        end

        c_ovf =
          DarkFlameMaster.compile(
            fun_ovf,
            Enum.map([xf, qwf, qwf, rif], &Nx.to_template/1),
            opts
          )

        xf_g = to_gpu(xf)
        qwf_g = transfer_qw(qwf)
        rif_g = to_gpu(rif)
        got_ovf = c_ovf.(xf_g, qwf_g, qwf_g, rif_g)
        assert_allclose(got_ovf, fun_ovf.(xf, qwf, qwf, rif), {:f, 16})

        if staged_w4_enabled?() do
          b0 = GPU.metal4_bridge_info()
          _ = c_ovf.(xf_g, qwf_g, qwf_g, rif_g)
          :ok = GPU.sync()
          b1 = GPU.metal4_bridge_info()
          assert b1.exec_count > b0.exec_count
          assert b1.fallback_count == b0.fallback_count

          # 4) Multi-tile split determinism (expert_total=18 = tile0(16) + tile1(2)):
          #    every run must produce bit-exact bf16 output regardless of atomic scatter order.
          {ed, nd, kd, md, ktd} = {8, 64, 128, 12, 4}
          xd = aperiodic_tensor({md, kd}, {:bf, 16}, 1890, 0.45)
          gqd = make_qw({ed, nd, kd}, {:bf, 16}, 1891, 0.25, :affine)
          uqd = make_qw({ed, nd, kd}, {:bf, 16}, 1892, 0.25, :affine)
          rid_flat = List.duplicate(0, 18) ++ List.duplicate(1, 18) ++ List.duplicate(2, 12)

          rid =
            Nx.tensor(rid_flat, type: :s32, backend: Nx.BinaryBackend) |> Nx.reshape({md, ktd})

          cd =
            DarkFlameMaster.compile(
              fun_ovf,
              Enum.map([xd, gqd, uqd, rid], &Nx.to_template/1),
              opts
            )

          xd_g = to_gpu(xd)
          gqd_g = transfer_qw(gqd)
          uqd_g = transfer_qw(uqd)
          rid_g = to_gpu(rid)

          bins =
            for _ <- 1..5 do
              cd.(xd_g, gqd_g, uqd_g, rid_g)
              |> Nx.backend_copy(Nx.BinaryBackend)
              |> Nx.to_binary()
            end

          assert length(Enum.uniq(bins)) == 1
        end
      after
        case prev_glu_env do
          nil -> System.delete_env("DFM_M4_MOE_EXPERT_GLU")
          val -> System.put_env("DFM_M4_MOE_EXPERT_GLU", val)
        end
      end
    end

    @tag :gpu
    test "fused combine_shared with broadcast_gated_add epilogue matches CPU across dtypes, modes, and donation" do
      opts = decode_compile_opts()
      {e, h, inter, g_hc} = {12, 128, 64, 4}

      for {dtype, mode, m, act, donate?} <- [
            {{:bf, 16}, :affine, 1, :sigmoid_scale, true},
            {{:bf, 16}, :symmetric, 1, :none, false},
            {{:f, 16}, :affine, 4, :sigmoid_scale, true},
            {{:f, 16}, :symmetric, 1, :none, true}
          ] do
        x = aperiodic_tensor({m, h}, dtype, 2101 + m, 0.45)
        hyper = aperiodic_tensor({1, m, g_hc * h}, dtype, 2102 + m, 0.35)
        inj = aperiodic_tensor({1, m, 8 + g_hc}, dtype, 2103 + m, 0.5)
        rw = aperiodic_tensor({e, h}, dtype, 2104, 0.25)
        gq = make_qw({e, inter, h}, dtype, 2105, 0.2, mode)
        uq = make_qw({e, inter, h}, dtype, 2106, 0.2, mode)
        dq = make_qw({e, h, inter}, dtype, 2107, 0.2, mode)
        sguq = make_qw({2 * inter, h}, dtype, 2108, 0.3, mode)
        sdwq = make_qw({h, inter}, dtype, 2109, 0.3, mode)
        sgwq = make_qw({1, h}, dtype, 2110, 0.7, mode)

        bga_opts =
          if act == :sigmoid_scale do
            [
              offset: 8,
              activation: :sigmoid_scale,
              scale_div: g_hc * 1.0,
              scale_mul: 2.0,
              round_act: true
            ]
          else
            [offset: 8, activation: :none, round_act: false]
          end

        fun = fn xv, hv, injv, rwv, g, u, d, sgu, sdw, sgw ->
          {wts, idx} = route_top_k(xv, rwv, 4)
          gu = Quantization.matmul(xv, sgu)
          sg = Nx.slice_along_axis(gu, 0, inter, axis: -1)
          su = Nx.slice_along_axis(gu, inter, inter, axis: -1)
          sh_mid = Nx.multiply(Nx.multiply(sg, Nx.sigmoid(sg)), su)
          sh_out = Quantization.matmul(sh_mid, sdw)
          sh_gate = Nx.sigmoid(Quantization.matmul(xv, sgw))
          sh_gated = Nx.multiply(sh_gate, sh_out)

          gv = Quantization.gather_matmul(xv, g, idx)
          uv = Quantization.gather_matmul(xv, u, idx)
          mid = Nx.multiply(Nx.multiply(gv, Nx.sigmoid(gv)), uv)
          down = Quantization.gather_matmul(mid, d, idx)

          comb =
            Nx.sum(Nx.multiply(Nx.as_type(down, :f32), Nx.new_axis(wts, -1)), axes: [1])
            |> Nx.as_type(dtype)

          mlp_out = Nx.add(comb, sh_gated) |> Nx.reshape({1, m, h})
          DarkFlameMaster.NN.broadcast_gated_add(hv, mlp_out, injv, g_hc, bga_opts)
        end

        ref = fun.(x, hyper, inj, rw, gq, uq, dq, sguq, sdwq, sgwq)

        h_tmpl =
          if donate?,
            do: Nx.donatable(Nx.to_template(hyper)),
            else: Nx.to_template(hyper)

        tmpls = [
          Nx.to_template(x),
          h_tmpl,
          Nx.to_template(inj),
          Nx.to_template(rw),
          Nx.to_template(gq),
          Nx.to_template(uq),
          Nx.to_template(dq),
          Nx.to_template(sguq),
          Nx.to_template(sdwq),
          Nx.to_template(sgwq)
        ]

        if metal4_enabled?() do
          kids = compile_plan_kids(fun, tmpls)

          exp_kid =
            if dtype == {:bf, 16},
              do: ABI.k_gather_qmm_w4g64_combine_shared_bf16(),
              else: ABI.k_gather_qmm_w4g64_combine_shared_f16()

          assert exp_kid in kids and Enum.all?(kids, &(&1 < 32_768))
        end

        c = DarkFlameMaster.compile(fun, tmpls, opts)
        h_g = to_gpu(hyper)
        h_arg = if donate?, do: Nx.donatable(h_g), else: h_g

        got =
          c.(
            to_gpu(x),
            h_arg,
            to_gpu(inj),
            to_gpu(rw),
            transfer_qw(gq),
            transfer_qw(uq),
            transfer_qw(dq),
            transfer_qw(sguq),
            transfer_qw(sdwq),
            transfer_qw(sgwq)
          )

        assert_allclose(got, ref, dtype)
      end
    end
  end
end
