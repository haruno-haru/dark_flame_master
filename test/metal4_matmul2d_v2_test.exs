defmodule DarkFlameMaster.Metal4Matmul2dV2Test do
  use ExUnit.Case, async: false

  import Bitwise

  alias DarkFlameMaster.{Backend, Dynamic, GPU, Metal4Plan, NIF}
  alias DarkFlameMaster.Metal4Plan.ABI
  require ABI

  defp metal41_available? do
    _ = GPU.context()
    info = GPU.metal4_bridge_info()

    Map.get(info, :enabled, false) == true and
      Map.get(info, :context_ready, false) == true and
      Map.get(info, :metal41_ok, false) == true
  end

  defp to_gpu(t), do: Nx.backend_transfer(t, {Backend, device: :gpu})
  defp to_host(t), do: Nx.backend_copy(t, Nx.BinaryBackend)

  defp rand_fp8(seed, shape, dtype, scale \\ 0.25) do
    {t, _} = Nx.Random.normal(Nx.Random.key(seed), 0.0, scale, shape: shape, type: :f32)
    Nx.as_type(t, dtype)
  end

  defp rand_s8(seed, shape) do
    {t, _} = Nx.Random.randint(Nx.Random.key(seed), -16, 16, shape: shape, type: {:s, 8})
    t
  end

  defp dot_fun(out_shape, out_type, trans_b?) do
    c2 = if trans_b?, do: [1], else: [0]
    out_tmpl = Nx.template(out_shape, out_type)
    fn a, b -> Nx.Defn.Expr.dot(out_tmpl, a, [1], [], b, c2, []) end
  end

  defp dot_res_fun(out_shape, out_type, trans_b?) do
    c2 = if trans_b?, do: [1], else: [0]
    out_tmpl = Nx.template(out_shape, out_type)
    fn a, b, res -> Nx.add(Nx.Defn.Expr.dot(out_tmpl, a, [1], [], b, c2, []), res) end
  end

  defp bmm_fun(out_shape, out_type, trans_b?) do
    c2 = if trans_b?, do: [2], else: [1]
    out_tmpl = Nx.template(out_shape, out_type)
    fn a, b -> Nx.Defn.Expr.dot(out_tmpl, a, [2], [0], b, c2, [0]) end
  end

  defp bmm_res_fun(out_shape, out_type, trans_b?) do
    c2 = if trans_b?, do: [2], else: [1]
    out_tmpl = Nx.template(out_shape, out_type)
    fn a, b, res -> Nx.add(Nx.Defn.Expr.dot(out_tmpl, a, [2], [0], b, c2, [0]), res) end
  end

  defp ref_fp8_dot(a, b, out_type, trans_b?) do
    af = a |> to_host() |> Nx.as_type(:f32)
    bf = b |> to_host() |> Nx.as_type(:f32)

    raw =
      case tuple_size(Nx.shape(af)) do
        2 ->
          c2 = if trans_b?, do: [1], else: [0]
          Nx.dot(af, [1], [], bf, c2, [])

        3 ->
          c2 = if trans_b?, do: [2], else: [1]
          Nx.dot(af, [2], [0], bf, c2, [0])
      end

    Nx.as_type(raw, out_type)
  end

  defp ref_int8_dot(a, b, trans_b?) do
    ai = a |> to_host() |> Nx.as_type(:s32)
    bi = b |> to_host() |> Nx.as_type(:s32)

    case tuple_size(Nx.shape(ai)) do
      2 ->
        c2 = if trans_b?, do: [1], else: [0]
        Nx.dot(ai, [1], [], bi, c2, [])

      3 ->
        c2 = if trans_b?, do: [2], else: [1]
        Nx.dot(ai, [2], [0], bi, c2, [0])
    end
  end

  defp assert_fp_close(actual, expected, atol, rtol) do
    a = actual |> to_host() |> Nx.as_type(:f32)
    e = expected |> to_host() |> Nx.as_type(:f32)
    assert Nx.shape(a) == Nx.shape(e)

    diff = Nx.abs(Nx.subtract(a, e))
    bound = Nx.max(atol, Nx.multiply(rtol, Nx.abs(e)))
    violations = Nx.greater(diff, bound) |> Nx.sum() |> Nx.to_number()

    if violations > 0 do
      max_d = diff |> Nx.reduce_max() |> Nx.to_number()

      flunk(
        "fp mismatch: #{violations} elements exceeded tol (atol=#{atol}, rtol=#{rtol}, max_diff=#{max_d})"
      )
    end
  end

  defp fp_tols(:f32), do: {1.0e-4, 1.0e-4}
  defp fp_tols(:f16), do: {5.0e-3, 5.0e-3}
  defp fp_tols(:bf16), do: {2.5e-2, 2.5e-2}

  defp plan_kernel_ids(
         <<_magic::unsigned-little-32, _abi::unsigned-little-32, ncmd::unsigned-little-32,
           _flags::unsigned-little-32, _scr::unsigned-little-64, rest::binary>>
       ) do
    for idx <- 0..(ncmd - 1)//1 do
      <<kid::unsigned-little-16, _::binary>> = binary_part(rest, idx * 504, 504)
      kid
    end
  end

  describe "Metal 4.1 matmul2d_v2 device policy & cutoffs" do
    test "FP8 Apple11 (M>=16) vs Apple10 (M>=128) and persistent-TG dispatch policy" do
      a_dyn = DarkFlameMaster.dyn({:m, 128}, :f8_e4m3fn)
      b_nt = Nx.template({128, 128}, :f8_e4m3fn)
      b_nn = Nx.template({128, 128}, :f8_e4m3fn)

      {g_nt, _} =
        Dynamic.build_graph(
          fn a, b ->
            out_tmpl = Nx.template({elem(Nx.shape(a), 0), 128}, :f32)
            Nx.Defn.Expr.dot(out_tmpl, a, [1], [], b, [1], [])
          end,
          [a_dyn, b_nt],
          device: :gpu
        )

      {g_nn, _} =
        Dynamic.build_graph(
          fn a, b ->
            out_tmpl = Nx.template({elem(Nx.shape(a), 0), 128}, :f32)
            Nx.Defn.Expr.dot(out_tmpl, a, [1], [], b, [0], [])
          end,
          [a_dyn, b_nn],
          device: :gpu
        )

      a11_opts = [
        staged_w4_ok: true,
        prefill_nax_ok: true,
        apple11: true,
        metal41_ok: true,
        persistent_tg_128: 96,
        gpu_core_count: 12
      ]

      a10_opts = [
        staged_w4_ok: true,
        prefill_nax_ok: true,
        apple11: false,
        metal41_ok: true,
        persistent_tg_128: 0,
        gpu_core_count: 40
      ]

      m40_opts = Keyword.put(a11_opts, :metal41_ok, false)

      {:ok, p_a11_nt} = Metal4Plan.compile(g_nt, a11_opts)
      {:ok, p_a10_nt} = Metal4Plan.compile(g_nt, a10_opts)
      {:ok, p_m40_nt} = Metal4Plan.compile(g_nt, m40_opts)
      {:ok, p_a11_nn} = Metal4Plan.compile(g_nn, a11_opts)

      # Apple11: M < 16 unsupported; M in 16..128 within 2 persistent waves -> 252 (persist);
      # M > 128 -> 238 (standard) to avoid persistent-kernel NAX throttling at large M
      prev_env = System.get_env("DFM_M4_PERSISTENT")

      try do
        System.delete_env("DFM_M4_PERSISTENT")
        assert :unsupported == Metal4Plan.encode(p_a11_nt, {15})
        {:ok, bin16, _} = Metal4Plan.encode(p_a11_nt, {16})
        assert plan_kernel_ids(bin16) == [252]
        {:ok, bin128, _} = Metal4Plan.encode(p_a11_nt, {128})
        assert plan_kernel_ids(bin128) == [252]
        {:ok, bin512, _} = Metal4Plan.encode(p_a11_nt, {512})
        assert plan_kernel_ids(bin512) == [238]

        # DFM_M4_PERSISTENT=0 forces standard kernel even at small M
        System.put_env("DFM_M4_PERSISTENT", "0")
        {:ok, bin_no_pers, _} = Metal4Plan.encode(p_a11_nt, {64})
        assert plan_kernel_ids(bin_no_pers) == [238]

        # DFM_M4_PERSISTENT=1 forces persistent kernel even at large M
        System.put_env("DFM_M4_PERSISTENT", "1")
        {:ok, bin_force_pers, _} = Metal4Plan.encode(p_a11_nt, {512})
        assert plan_kernel_ids(bin_force_pers) == [252]
      after
        if prev_env,
          do: System.put_env("DFM_M4_PERSISTENT", prev_env),
          else: System.delete_env("DFM_M4_PERSISTENT")
      end

      # NN uses 240
      {:ok, bin_nn, _} = Metal4Plan.encode(p_a11_nn, {16})
      assert plan_kernel_ids(bin_nn) == [240]

      # Apple10: M < 128 unsupported, M >= 128 -> 238 (never persistent since persistent_tg_128 == 0)
      assert :unsupported == Metal4Plan.encode(p_a10_nt, {16})
      assert :unsupported == Metal4Plan.encode(p_a10_nt, {127})
      {:ok, bin_a10, _} = Metal4Plan.encode(p_a10_nt, {128})
      assert plan_kernel_ids(bin_a10) == [238]
      {:ok, bin_a10_lg, _} = Metal4Plan.encode(p_a10_nt, {6144})
      assert plan_kernel_ids(bin_a10_lg) == [238]

      # Metal 4.0 host (metal41_ok: false): always unsupported
      assert :unsupported == Metal4Plan.encode(p_m40_nt, {128})
    end

    test "INT8 x INT8 -> INT32 enables at M>=16 on both Apple10 and Apple11" do
      a_dyn = DarkFlameMaster.dyn({:m, 64}, {:s, 8})
      b_nt = Nx.template({64, 64}, {:s, 8})

      {g_nt, _} =
        Dynamic.build_graph(
          fn a, b ->
            out_tmpl = Nx.template({elem(Nx.shape(a), 0), 64}, {:s, 32})
            Nx.Defn.Expr.dot(out_tmpl, a, [1], [], b, [1], [])
          end,
          [a_dyn, b_nt],
          device: :gpu
        )

      for apple11? <- [true, false] do
        {:ok, plan} =
          Metal4Plan.compile(g_nt,
            staged_w4_ok: true,
            prefill_nax_ok: true,
            apple11: apple11?,
            metal41_ok: true,
            persistent_tg_128: if(apple11?, do: 96, else: 0),
            gpu_core_count: if(apple11?, do: 12, else: 40)
          )

        assert :unsupported == Metal4Plan.encode(plan, {15})
        {:ok, bin16, _} = Metal4Plan.encode(plan, {16})
        assert plan_kernel_ids(bin16) == [246]
      end
    end
  end

  describe "FP8 E4M3 & E5M2 live GPU parity (NT/NN, f32/f16/bf16, batched, residual, inplace, persistent)" do
    @tag :gpu
    test "FP8 E4M3 and E5M2 2D NT/NN across f32, f16, bf16 outputs match exact f32 reference" do
      if metal41_available?() do
        for {in_dt, expected_nt, expected_nn} <- [
              {:f8_e4m3fn, 238, 240},
              {{:f, 8}, 242, 244}
            ],
            out_dt <- [:f32, :f16, :bf16] do
          {atol, rtol} = fp_tols(out_dt)
          m = 192
          n_nt = 70
          n_nn = 96
          k = 64

          a = rand_fp8(100 + expected_nt, {m, k}, in_dt)
          b_nt = rand_fp8(101 + expected_nt, {n_nt, k}, in_dt)
          b_nn = rand_fp8(102 + expected_nt, {k, n_nn}, in_dt)

          f_nt = dot_fun({m, n_nt}, out_dt, true)
          f_nn = dot_fun({m, n_nn}, out_dt, false)

          {g_nt, _} = Dynamic.build_graph(f_nt, [to_gpu(a), to_gpu(b_nt)], device: :gpu)
          {:ok, p_nt} = Metal4Plan.compile(g_nt)
          {:ok, bin_nt, _} = Metal4Plan.encode(p_nt, {})
          assert plan_kernel_ids(bin_nt) == [expected_nt]

          {g_nn, _} = Dynamic.build_graph(f_nn, [to_gpu(a), to_gpu(b_nn)], device: :gpu)
          {:ok, p_nn} = Metal4Plan.compile(g_nn)
          {:ok, bin_nn, _} = Metal4Plan.encode(p_nn, {})
          assert plan_kernel_ids(bin_nn) == [expected_nn]

          b0 = GPU.metal4_bridge_info().exec_count
          y_nt = Dynamic.jit_apply(f_nt, [to_gpu(a), to_gpu(b_nt)], device: :gpu)
          y_nn = Dynamic.jit_apply(f_nn, [to_gpu(a), to_gpu(b_nn)], device: :gpu)
          assert GPU.metal4_bridge_info().exec_count >= b0 + 2

          assert_fp_close(y_nt, ref_fp8_dot(a, b_nt, out_dt, true), atol, rtol)
          assert_fp_close(y_nn, ref_fp8_dot(a, b_nn, out_dt, false), atol, rtol)
        end
      end
    end

    @tag :gpu
    test "FP8 batched 3D, residual add, and donated in-place residual match reference" do
      if metal41_available?() do
        for in_dt <- [:f8_e4m3fn, {:f, 8}], trans_b? <- [true, false] do
          out_dt = :f32
          {atol, rtol} = fp_tols(out_dt)
          b_cnt = 3
          m = 128
          n = if trans_b?, do: 70, else: 96
          k = 64

          a = rand_fp8(200, {b_cnt, m, k}, in_dt)
          b = rand_fp8(201, if(trans_b?, do: {b_cnt, n, k}, else: {b_cnt, k, n}), in_dt)

          {res_f, _} =
            Nx.Random.normal(Nx.Random.key(202), 0.0, 0.5, shape: {b_cnt, m, n}, type: :f32)

          ref_base = ref_fp8_dot(a, b, out_dt, trans_b?)
          ref_res = Nx.add(ref_base, res_f)

          f_bmm = bmm_fun({b_cnt, m, n}, out_dt, trans_b?)
          f_res = bmm_res_fun({b_cnt, m, n}, out_dt, trans_b?)

          a_g = to_gpu(a)
          b_g = to_gpu(b)
          res_g = to_gpu(res_f)

          # Verify fused residual compiles to a single gemm_v2 command
          {g_res, _} = Dynamic.build_graph(f_res, [a_g, b_g, res_g], device: :gpu)
          {:ok, p_res} = Metal4Plan.compile(g_res)
          {:ok, bin_res, _} = Metal4Plan.encode(p_res, {})
          assert length(plan_kernel_ids(bin_res)) == 1

          y_bmm = Dynamic.jit_apply(f_bmm, [a_g, b_g], device: :gpu)
          assert_fp_close(y_bmm, ref_base, atol, rtol)

          y_res = Dynamic.jit_apply(f_res, [a_g, b_g, res_g], device: :gpu)
          assert_fp_close(y_res, ref_res, atol, rtol)

          f_inpl =
            DarkFlameMaster.compile(
              f_res,
              [a_g, b_g, Nx.donatable(res_g)],
              device: :gpu,
              metal4_native: true
            )

          y_inpl = f_inpl.(a_g, b_g, Nx.donatable(to_gpu(res_f)))
          assert_fp_close(y_inpl, ref_res, atol, rtol)
        end
      end
    end

    @tag :gpu
    test "FP8 E4M3 NT persistent-TG kernel matches standard kernel identically on Apple11" do
      if metal41_available?() and Map.get(GPU.metal4_bridge_info(), :persistent_tg_128, 0) > 0 do
        m = 1024
        n = 1024
        k = 128
        a = rand_fp8(300, {m, k}, :f8_e4m3fn)
        b = rand_fp8(301, {n, k}, :f8_e4m3fn)
        a_g = to_gpu(a)
        b_g = to_gpu(b)

        for out_dt <- [:f32, :bf16, :f16] do
          f = dot_fun({m, n}, out_dt, true)
          prev_env = System.get_env("DFM_M4_PERSISTENT")

          {y_std, y_pers} =
            try do
              System.put_env("DFM_M4_PERSISTENT", "0")
              {g_std, _} = Dynamic.build_graph(f, [a_g, b_g], device: :gpu)
              {:ok, p_std} = Metal4Plan.compile(g_std)
              {:ok, bin_std, _} = Metal4Plan.encode(p_std, {})
              assert plan_kernel_ids(bin_std) == [238]
              f_std = DarkFlameMaster.compile(f, [a_g, b_g], device: :gpu, metal4_native: true)
              out_std = f_std.(a_g, b_g)

              System.put_env("DFM_M4_PERSISTENT", "1")
              {g_pers, _} = Dynamic.build_graph(f, [a_g, b_g], device: :gpu)
              {:ok, p_pers} = Metal4Plan.compile(g_pers)
              {:ok, bin_pers, _} = Metal4Plan.encode(p_pers, {})
              assert plan_kernel_ids(bin_pers) == [252]
              f_pers = DarkFlameMaster.compile(f, [a_g, b_g], device: :gpu, metal4_native: true)
              out_pers = f_pers.(a_g, b_g)

              {out_std, out_pers}
            after
              if prev_env,
                do: System.put_env("DFM_M4_PERSISTENT", prev_env),
                else: System.delete_env("DFM_M4_PERSISTENT")
            end

          # Standard and persistent TG run identical matmul2d tile math: exact bit match
          assert Nx.to_binary(to_host(y_pers)) == Nx.to_binary(to_host(y_std))
          {atol, rtol} = fp_tols(out_dt)
          assert_fp_close(y_pers, ref_fp8_dot(a, b, out_dt, true), atol, rtol)
        end
      end
    end
  end

  describe "INT8 x INT8 -> INT32 live GPU exact parity" do
    @tag :gpu
    test "2D NT/NN, batched 3D, residual add, and donated in-place have max_diff == 0" do
      if metal41_available?() do
        # 2D NT & NN
        for {trans_b?, m, n, k, expected_kid} <- [
              {true, 16, 70, 32, 246},
              {true, 70, 96, 128, 246},
              {false, 16, 64, 32, 248},
              {false, 70, 96, 128, 248}
            ] do
          a = rand_s8(400 + m + n, {m, k})
          b = rand_s8(401 + m + n, if(trans_b?, do: {n, k}, else: {k, n}))

          {res, _} =
            Nx.Random.randint(Nx.Random.key(402 + m), -1000, 1000, shape: {m, n}, type: {:s, 32})

          ref = ref_int8_dot(a, b, trans_b?)
          ref_res = Nx.add(ref, res)

          f = dot_fun({m, n}, {:s, 32}, trans_b?)
          f_res = dot_res_fun({m, n}, {:s, 32}, trans_b?)

          a_g = to_gpu(a)
          b_g = to_gpu(b)
          res_g = to_gpu(res)

          {g, _} = Dynamic.build_graph(f, [a_g, b_g], device: :gpu)
          {:ok, p} = Metal4Plan.compile(g)
          {:ok, bin, _} = Metal4Plan.encode(p, {})
          assert plan_kernel_ids(bin) == [expected_kid]

          b0 = GPU.metal4_bridge_info().exec_count
          y = Dynamic.jit_apply(f, [a_g, b_g], device: :gpu)
          assert GPU.metal4_bridge_info().exec_count > b0
          assert Nx.reduce_max(Nx.abs(Nx.subtract(to_host(y), ref))) |> Nx.to_number() == 0

          {g_res, _} = Dynamic.build_graph(f_res, [a_g, b_g, res_g], device: :gpu)
          {:ok, p_res} = Metal4Plan.compile(g_res)
          {:ok, bin_res, _} = Metal4Plan.encode(p_res, {})
          assert plan_kernel_ids(bin_res) == [expected_kid]

          y_res = Dynamic.jit_apply(f_res, [a_g, b_g, res_g], device: :gpu)

          assert Nx.reduce_max(Nx.abs(Nx.subtract(to_host(y_res), ref_res))) |> Nx.to_number() ==
                   0

          f_inpl =
            DarkFlameMaster.compile(
              f_res,
              [a_g, b_g, Nx.donatable(res_g)],
              device: :gpu,
              metal4_native: true
            )

          y_inpl = f_inpl.(a_g, b_g, Nx.donatable(to_gpu(res)))

          assert Nx.reduce_max(Nx.abs(Nx.subtract(to_host(y_inpl), ref_res))) |> Nx.to_number() ==
                   0
        end

        # Batched 3D NT & NN
        for {trans_b?, expected_kid} <- [{true, 246}, {false, 248}] do
          b_cnt = 3
          m = 32
          n = if trans_b?, do: 70, else: 64
          k = 64
          a = rand_s8(450, {b_cnt, m, k})
          b = rand_s8(451, if(trans_b?, do: {b_cnt, n, k}, else: {b_cnt, k, n}))
          ref = ref_int8_dot(a, b, trans_b?)

          f = bmm_fun({b_cnt, m, n}, {:s, 32}, trans_b?)
          a_g = to_gpu(a)
          b_g = to_gpu(b)

          {g, _} = Dynamic.build_graph(f, [a_g, b_g], device: :gpu)
          {:ok, p} = Metal4Plan.compile(g)
          {:ok, bin, _} = Metal4Plan.encode(p, {})
          assert plan_kernel_ids(bin) == [expected_kid]

          y = Dynamic.jit_apply(f, [a_g, b_g], device: :gpu)
          assert Nx.reduce_max(Nx.abs(Nx.subtract(to_host(y), ref))) |> Nx.to_number() == 0
        end
      end
    end
  end

  describe "INT8 x {INT4, INT2} -> INT32 direct bridge execution" do
    @tag :gpu
    test "QMM_INT8_W4_NAX (250) and QMM_INT8_W2_NAX (251) execute cleanly with exact int32 parity" do
      if metal41_available?() do
        {:ok, gpu_ctx} = GPU.context()
        m = 64
        n = 64
        k = 64

        a = rand_s8(500, {m, k})
        a_bin = Nx.to_binary(a)
        a_list = Nx.to_list(a)

        # W4: signed 4-bit two's complement in [-8, 7], 2 elements/byte (lo nibble first)
        w4_vals =
          for r <- 0..(n - 1) do
            for c <- 0..(k - 1), do: rem(r * 7 + c * 5, 15) - 7
          end

        w4_bin =
          w4_vals
          |> List.flatten()
          |> Enum.chunk_every(2)
          |> Enum.map(fn [v0, v1] -> <<(v0 &&& 0xF) ||| (v1 &&& 0xF) <<< 4::unsigned-8>> end)
          |> IO.iodata_to_binary()

        # W2: signed 2-bit two's complement in [-2, 1], 4 elements/byte (LSB pair first)
        w2_vals =
          for r <- 0..(n - 1) do
            for c <- 0..(k - 1), do: rem(r * 3 + c * 5, 4) - 2
          end

        w2_bin =
          w2_vals
          |> List.flatten()
          |> Enum.chunk_every(4)
          |> Enum.map(fn [v0, v1, v2, v3] ->
            byte =
              (v0 &&& 0x3) |||
                (v1 &&& 0x3) <<< 2 |||
                (v2 &&& 0x3) <<< 4 |||
                (v3 &&& 0x3) <<< 6

            <<byte::unsigned-8>>
          end)
          |> IO.iodata_to_binary()

        for {kid, w_vals, w_bin} <- [
              {250, w4_vals, w4_bin},
              {251, w2_vals, w2_bin}
            ] do
          o_bytes = m * n * 4

          params =
            <<m::unsigned-little-32, n::unsigned-little-32, k::unsigned-little-32,
              3::unsigned-little-32, 0::unsigned-little-32, 1::unsigned-little-32,
              m * k::unsigned-little-32, byte_size(w_bin)::unsigned-little-32,
              m * n::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-32,
              0::unsigned-little-32>>

          args = [
            ABI.make_arg(ABI.space_in(), ABI.arg_read(), 0, 0, byte_size(a_bin)),
            ABI.make_arg(ABI.space_in(), ABI.arg_read(), 1, 0, byte_size(w_bin)),
            ABI.null_arg(),
            ABI.make_arg(ABI.space_out(), ABI.arg_write(), 0, 0, o_bytes)
          ]

          cmd =
            ABI.pack_cmd(
              kid,
              ABI.no_inplace(),
              ABI.no_alias(),
              ABI.no_alias(),
              0,
              {div(n + 63, 64), div(m + 63, 64), 1},
              {128, 1, 1},
              args,
              params
            )

          hdr =
            <<ABI.plan_magic()::unsigned-little-32, ABI.plan_abi()::unsigned-little-32,
              1::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-64>>

          plan_bin = IO.iodata_to_binary([hdr, cmd])

          {:ok, [out_bin]} =
            NIF.gpu_exec_metal4(gpu_ctx, plan_bin, [a_bin, w_bin], [o_bytes], 0, :host)

          got = Nx.from_binary(out_bin, {:s, 32}) |> Nx.reshape({m, n})

          ref =
            Nx.dot(Nx.tensor(a_list, type: {:s, 32}), [1], Nx.tensor(w_vals, type: {:s, 32}), [1])

          assert Nx.reduce_max(Nx.abs(Nx.subtract(got, ref))) |> Nx.to_number() == 0,
                 "subbyte kernel #{kid} mismatch"
        end
      end
    end
  end
end
