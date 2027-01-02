defmodule DarkFlameMaster.Metal4QsaAttentionTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.{Attention, Backend, Donation, Dynamic, GPU, Metal4Plan}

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

  defp prefill_nax_ok? do
    if metal4_enabled?() do
      {:ok, _} = GPU.context()
      Map.get(GPU.metal4_bridge_info(), :prefill_nax_ok, false) == true
    else
      false
    end
  end

  defp expected_prefill_d256_kid({:bf, 16}), do: 167
  defp expected_prefill_d256_kid({:f, 16}), do: 168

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
    |> Enum.reduce(0.0, fn {x, y}, acc ->
      assert is_number(x) and is_number(y),
             "non-finite value detected: #{inspect(x)} vs #{inspect(y)}"

      max(acc, abs(x - y))
    end)
  end

  defp assert_allclose(a, b, type, tol_override \\ nil) do
    al = to_host_f32(a)
    bl = to_host_f32(b)
    assert length(al) == length(bl)
    {atol, rtol} = tol_override || tol_pair(type)

    Enum.zip(al, bl)
    |> Enum.each(fn {x, y} ->
      assert is_number(x) and is_number(y),
             "non-finite mismatch #{inspect(x)} vs #{inspect(y)} (type=#{inspect(type)})"

      diff = abs(x - y)
      limit = atol + rtol * abs(y)

      assert diff <= limit,
             "mismatch #{x} vs #{y} (diff=#{diff}, limit=#{limit}, type=#{inspect(type)})"
    end)
  end

  defp tol_pair({:f, 32}), do: {2.0e-4, 2.0e-4}
  defp tol_pair({:f, 16}), do: {1.0e-2, 1.0e-2}
  defp tol_pair({:bf, 16}), do: {2.5e-2, 2.5e-2}

  defp deterministic_tensor(shape, type, seed, scale \\ 0.5) do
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

  defp compile_plan_kids(fun, templates, plan_opts \\ []) do
    {graph, _schema} = Dynamic.build_graph(fun, templates, device: :gpu)
    {:ok, plan} = Metal4Plan.compile(graph, plan_opts)
    {:ok, bin, _scr} = Metal4Plan.encode(plan, {})
    {Metal4Plan.Inspect.kernel_ids!(bin), graph}
  end

  defp mlx_python do
    case System.get_env("DFM_MLX_PYTHON") do
      nil -> nil
      "" -> nil
      path -> if File.exists?(path), do: path, else: nil
    end
  end

  defp run_mlx_python!(script, stdin_map) do
    py = mlx_python()
    assert py != nil, "DFM_MLX_PYTHON is not set"

    tmp_in =
      Path.join(
        System.tmp_dir!(),
        "dfm_mlx_in_#{System.unique_integer([:positive, :monotonic])}.bin"
      )

    tmp_out =
      Path.join(
        System.tmp_dir!(),
        "dfm_mlx_out_#{System.unique_integer([:positive, :monotonic])}.bin"
      )

    try do
      payload =
        for {k, bin} <- stdin_map, into: <<>> do
          kb = Atom.to_string(k)

          <<byte_size(kb)::unsigned-little-32, byte_size(bin)::unsigned-little-64, kb::binary,
            bin::binary>>
        end

      File.write!(tmp_in, payload)

      {out, status} =
        System.cmd(py, ["-c", script, tmp_in, tmp_out], stderr_to_stdout: true)

      assert status == 0, "MLX parity script failed (exit #{status}):\n#{out}"
      parse_kv_bin(File.read!(tmp_out), %{})
    after
      File.rm(tmp_in)
      File.rm(tmp_out)
    end
  end

  defp parse_kv_bin(<<>>, acc), do: acc

  defp parse_kv_bin(
         <<klen::unsigned-little-32, vlen::unsigned-little-64, rest::binary>>,
         acc
       ) do
    <<kb::binary-size(^klen), vb::binary-size(^vlen), tail::binary>> = rest
    parse_kv_bin(tail, Map.put(acc, String.to_atom(kb), vb))
  end

  defp tensor_to_raw_f32_bin(t) do
    t
    |> Nx.backend_copy(Nx.BinaryBackend)
    |> Nx.as_type(:f32)
    |> Nx.to_binary()
  end

  defp raw_f32_bin_to_tensor(bin, shape, type) do
    Nx.from_binary(bin, :f32, backend: Nx.BinaryBackend)
    |> Nx.reshape(shape)
    |> Nx.as_type(type)
  end

  defp raw_bf16_bin_to_tensor(bin, shape) do
    Nx.from_binary(bin, :bf16, backend: Nx.BinaryBackend) |> Nx.reshape(shape)
  end

  defp tensor_to_raw_u32_list(t) do
    t |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.as_type(:u32) |> Nx.to_flat_list()
  end

  defp extract_valid_tokens(u32_list) do
    u32_list |> Enum.reject(&(&1 == 0xFFFFFFFF)) |> Enum.sort()
  end

  defp mlx_kv_preamble do
    """
    import sys, struct, math
    import mlx.core as mx
    import mlx.nn as nn

    def read_kv(path):
        data = open(path, 'rb').read()
        pos = 0; out = {}
        while pos < len(data):
            klen, vlen = struct.unpack_from('<IQ', data, pos); pos += 12
            k = data[pos:pos+klen].decode(); pos += klen
            out[k] = data[pos:pos+vlen]; pos += vlen
        return out

    def write_kv(path, d):
        with open(path, 'wb') as f:
            for k, v in d.items():
                kb = k.encode()
                f.write(struct.pack('<IQ', len(kb), len(v)) + kb + v)
    """
  end

  defp tmpls(list), do: Enum.map(list, &Nx.to_template/1)
  defp gpu_list(list), do: Enum.map(list, &to_gpu/1)
  defp don_t(t), do: Nx.donatable(Nx.to_template(t))
  defp tpl(sh, dt), do: Nx.template(sh, dt)
  defp s64(v), do: Nx.tensor(v, type: :s64, backend: Nx.BinaryBackend)

  defp compile_m4(fun, ts, opts \\ []) do
    DarkFlameMaster.compile(fun, ts, Keyword.merge([device: :gpu, metal4_native: true], opts))
  end

  defp run_m4(fun, args, opts \\ []),
    do: apply(compile_m4(fun, tmpls(args), opts), gpu_list(args))

  defp host_const(val, type, shape) do
    Nx.broadcast(Nx.tensor(val, type: type, backend: Nx.BinaryBackend), shape)
  end

  describe "Attention.qkv_post_ex/6 and Attention.flash_gqa/6 lowering, validation, and CPU fallback" do
    test "validates arguments and lowers to expected Metal 4 kernel IDs with strict KV donation" do
      {h_q, h_kv, d} = {4, 2, 64}
      proj_dim = h_q * 2 * d + 2 * h_kv * d

      qkv_fun = fn proj, kc, vc, qg, kg, pos ->
        Attention.qkv_post_ex(proj, proj, proj, kc, vc,
          num_heads: h_q,
          rotary_dim: 32,
          rope_theta: 1.0e7,
          pos: pos,
          q_gamma: qg,
          k_gamma: kg,
          interleaved_gate: true,
          q_off: 0,
          k_off: h_q * 2 * d,
          v_off: h_q * 2 * d + h_kv * d
        )
      end

      qkv_tmpls = [
        tpl({1, 2, proj_dim}, :bf16),
        Nx.donatable(tpl({1, h_kv, 16, d}, :bf16)),
        Nx.donatable(tpl({1, h_kv, 16, d}, :bf16)),
        tpl({d}, :bf16),
        tpl({d}, :bf16),
        tpl({}, :s64)
      ]

      {qkv_kids, qkv_graph} = compile_plan_kids(qkv_fun, qkv_tmpls)
      assert qkv_kids == [69, 69, 158] and Donation.plan(qkv_graph) == [-1, -1, 1, 2]

      dec_fun = fn q, kc, vc, pos, g -> Attention.flash_gqa(q, kc, vc, pos, nil, gate: g) end

      dec_ts = [
        tpl({1, 16, 1, 256}, :bf16),
        tpl({1, 2, 256, 256}, :bf16),
        tpl({1, 2, 256, 256}, :bf16),
        tpl({}, :s64),
        tpl({1, 16, 1, 256}, :bf16)
      ]

      assert elem(compile_plan_kids(dec_fun, dec_ts), 0) == [161, 164]

      nax_opts = [staged_w4_ok: true, prefill_nax_ok: true]

      pf_d_ts = [
        tpl({1, 16, 32, 256}, :bf16),
        tpl({1, 2, 128, 256}, :bf16),
        tpl({1, 2, 128, 256}, :bf16),
        tpl({}, :s64),
        tpl({1, 16, 32, 256}, :bf16)
      ]

      assert elem(compile_plan_kids(dec_fun, pf_d_ts, nax_opts), 0) == [167]

      pf_s_ts = [
        tpl({1, 16, 32, 256}, :f16),
        tpl({1, 2, 128, 256}, :f16),
        tpl({1, 2, 128, 256}, :f16),
        tpl({}, :s64),
        tpl({1, 32, 64}, :u32)
      ]

      assert elem(
               compile_plan_kids(
                 fn q, kc, vc, pos, sel -> Attention.flash_gqa(q, kc, vc, pos, sel) end,
                 pf_s_ts,
                 nax_opts
               ),
               0
             ) == [168]

      assert_raise ArgumentError, ~r/rotary_dim/, fn ->
        p = host_const(0.0, :f32, {1, 1, 64})
        c = host_const(0.0, :f32, {1, 1, 8, 64})
        Attention.qkv_post_ex(p, p, p, c, c, num_heads: 1, rotary_dim: 31)
      end

      assert_raise ArgumentError, ~r/cannot specify both/, fn ->
        c = host_const(0.0, :f32, {1, 2, 8, 64})
        sel = Nx.tensor([[[0, 1]]], type: :u32, backend: Nx.BinaryBackend)

        Attention.flash_gqa(host_const(0.0, :f32, {1, 4, 1, 64}), c, c, 0, sel,
          mask: host_const(1, :u8, {8})
        )
      end

      assert_raise ArgumentError, ~r/:pos must be an integer in 0\.\.2/, fn ->
        p = host_const(0.0, :f32, {1, 2, 1, 32})
        c = host_const(0.0, :f32, {1, 1, 4, 32})
        Attention.qkv_post_ex(p, p, p, c, c, num_heads: 1, pos: 3, q_norm: false, k_norm: false)
      end

      cap_ts = [
        tpl({1, 2, 1, 64}, :bf16),
        DarkFlameMaster.dyn({1, 1, :cap, 64}, :bf16),
        DarkFlameMaster.dyn({1, 1, :cap, 64}, :bf16)
      ]

      {fg_cap_g, _} =
        Dynamic.build_graph(
          fn q, k, v -> Attention.flash_gqa(q, k, v, nil, nil, causal: false) end,
          cap_ts,
          device: :gpu
        )

      {:ok, fg_plan} = Metal4Plan.compile(fg_cap_g)
      assert :unsupported == Metal4Plan.encode(fg_plan, {2_147_483_648})
    end

    test "pure-Nx fallback matches compiled CPU backend for qkv_post_ex and flash_gqa (dense + sparse)" do
      {h_q, h_kv, d, cap} = {4, 2, 64, 12}
      proj = deterministic_tensor({1, 3, h_q * 2 * d + 2 * h_kv * d}, :f32, 101)
      kc = deterministic_tensor({1, h_kv, cap, d}, :f32, 102)
      vc = deterministic_tensor({1, h_kv, cap, d}, :f32, 103)
      qg = deterministic_tensor({d}, :f32, 104, 1.0)
      kg = deterministic_tensor({d}, :f32, 105, 1.0)
      pos = Nx.tensor(4, type: :s64, backend: Nx.BinaryBackend)

      qkv_fun = fn p, k_in, v_in, q_g, k_g, po ->
        Attention.qkv_post_ex(p, p, p, k_in, v_in,
          num_heads: h_q,
          rotary_dim: 32,
          rope_theta: 1.0e7,
          pos: po,
          q_gamma: q_g,
          k_gamma: k_g,
          interleaved_gate: true,
          q_off: 0,
          k_off: h_q * 2 * d,
          v_off: h_q * 2 * d + h_kv * d
        )
      end

      {q_bin, g_bin, kc_bin, vc_bin} = qkv_fun.(proj, kc, vc, qg, kg, pos)

      {q_cpu, g_cpu, kc_cpu, vc_cpu} =
        apply(
          DarkFlameMaster.compile(qkv_fun, tmpls([proj, kc, vc, qg, kg, pos]), device: :cpu),
          [proj, kc, vc, qg, kg, pos]
        )

      assert max_abs_diff(q_cpu, q_bin) <= 1.0e-5 and max_abs_diff(g_cpu, g_bin) <= 1.0e-5
      assert max_abs_diff(kc_cpu, kc_bin) <= 1.0e-5 and max_abs_diff(vc_cpu, vc_bin) <= 1.0e-5

      sel =
        Nx.tensor(
          [
            [
              [0, 2, 4, 0xFFFFFFFF, 99, 5],
              [1, 3, 5, 6, 0xFFFFFFFF, 12],
              [0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 99, 100, 0xFFFFFFFF]
            ]
          ],
          type: :u32,
          backend: Nx.BinaryBackend
        )

      attn_fun = fn qt, kt, vt, po, st, gt ->
        Attention.flash_gqa(qt, kt, vt, po, st, gate: gt)
      end

      args = [q_bin, kc_bin, vc_bin, pos, sel, g_bin]
      out_cpu = apply(DarkFlameMaster.compile(attn_fun, tmpls(args), device: :cpu), args)
      assert max_abs_diff(out_cpu, apply(attn_fun, args)) <= 1.0e-5

      assert Enum.all?(
               out_cpu |> Nx.slice([0, 0, 2, 0], [1, h_q, 1, d]) |> to_host_f32(),
               &(&1 == 0.0)
             )
    end

    test "flash_gqa fallback masks excluded NaN V entries in dense and sparse modes" do
      nan_f32 = Nx.Constants.nan(:f32, backend: Nx.BinaryBackend)
      q = host_const(1.0, :f32, {1, 2, 2, 4})
      k = host_const(0.5, :f32, {1, 1, 4, 4})
      v_nan = Nx.broadcast(nan_f32, {1, 1, 2, 4})
      v = Nx.concatenate([host_const(2.0, :f32, {1, 1, 2, 4}), v_nan], axis: 2)

      out_dense =
        Attention.flash_gqa(q, k, v, nil, nil,
          causal: false,
          mask: Nx.tensor([1, 1, 0, 0], type: :u8, backend: Nx.BinaryBackend)
        )

      assert Enum.all?(to_host_f32(out_dense), &(is_float(&1) and abs(&1 - 2.0) < 1.0e-5))

      out_empty =
        Attention.flash_gqa(q, k, Nx.broadcast(nan_f32, {1, 1, 4, 4}), nil, nil,
          causal: false,
          mask: Nx.tensor([0, 0, 0, 0], type: :u8, backend: Nx.BinaryBackend)
        )

      assert Enum.all?(to_host_f32(out_empty), &(&1 == 0.0))

      v_nan0 =
        Nx.concatenate(
          [Nx.broadcast(nan_f32, {1, 1, 1, 4}), host_const(-3.5, :f32, {1, 1, 1, 4}), v_nan],
          axis: 2
        )

      sel =
        Nx.tensor([[[1, 0xFFFFFFFF], [0xFFFFFFFF, 99]]], type: :u32, backend: Nx.BinaryBackend)

      out_sp = Attention.flash_gqa(q, k, v_nan0, nil, sel, causal: false)

      assert Enum.all?(
               out_sp |> Nx.slice([0, 0, 0, 0], [1, 2, 1, 4]) |> to_host_f32(),
               &(is_float(&1) and abs(&1 - -3.5) < 1.0e-5)
             )

      assert Enum.all?(
               out_sp |> Nx.slice([0, 0, 1, 0], [1, 2, 1, 4]) |> to_host_f32(),
               &(&1 == 0.0)
             )

      k_fut = Nx.concatenate([host_const(0.5, :f32, {1, 1, 2, 4}), v_nan], axis: 2)

      out_c =
        Attention.flash_gqa(
          q,
          k_fut,
          v_nan0,
          Nx.tensor(1, type: :s64, backend: Nx.BinaryBackend),
          Nx.tensor([[[1, 2], [3, 0xFFFFFFFF]]], type: :u32, backend: Nx.BinaryBackend),
          causal: true
        )

      assert Enum.all?(
               out_c |> Nx.slice([0, 0, 0, 0], [1, 2, 1, 4]) |> to_host_f32(),
               &(is_float(&1) and abs(&1 - -3.5) < 1.0e-5)
             )

      assert Enum.all?(
               out_c |> Nx.slice([0, 0, 1, 0], [1, 2, 1, 4]) |> to_host_f32(),
               &(&1 == 0.0)
             )
    end
  end

  describe "Metal 4 GPU QKV_POST_EX parity, per-channel impulse, and KV cache donation" do
    @tag :gpu
    test "per-channel impulse (0,31,32,63,64,255,256,511) verifies partial RoPE, norm, and interleaved gate" do
      if metal4_enabled?() do
        {h_q, h_kv, d, pos_val} = {16, 2, 256, 17}
        {k0_off, v0_off} = {h_q * 2 * d, h_q * 2 * d + h_kv * d}
        proj_dim = v0_off + h_kv * d

        imp = %{
          0 => 3.5,
          31 => -2.25,
          32 => 1.75,
          63 => -3.0,
          64 => 4.25,
          255 => -2.75,
          256 => 5.0,
          511 => -4.5
        }

        proj_vals =
          for i <- 0..(proj_dim - 1) do
            cond do
              Map.has_key?(imp, i) ->
                imp[i]

              i >= k0_off and i < k0_off + d and Map.has_key?(imp, i - k0_off) ->
                imp[i - k0_off] * 0.75

              i >= v0_off and i < v0_off + d and Map.has_key?(imp, i - v0_off) ->
                imp[i - v0_off] * -0.5

              true ->
                (rem(i * 97 + 13, 211) - 105) / 1000.0
            end
          end

        proj =
          Nx.tensor(proj_vals, type: :f32, backend: Nx.BinaryBackend)
          |> Nx.reshape({1, 1, proj_dim})
          |> Nx.as_type(:bf16)

        args = [
          proj,
          deterministic_tensor({1, h_kv, 32, d}, :bf16, 201, 0.25),
          deterministic_tensor({1, h_kv, 32, d}, :bf16, 202, 0.25),
          deterministic_tensor({d}, :bf16, 203, 1.2),
          deterministic_tensor({d}, :bf16, 204, 1.2),
          s64(pos_val)
        ]

        fun = fn p, ki, vi, qg, kg, po ->
          Attention.qkv_post_ex(p, p, p, ki, vi,
            num_heads: h_q,
            rotary_dim: 64,
            rope_theta: 1.0e7,
            traditional: false,
            pos: po,
            q_gamma: qg,
            k_gamma: kg,
            eps: 1.0e-6,
            cast_before_gamma: true,
            interleaved_gate: true,
            q_off: 0,
            k_off: k0_off,
            v_off: v0_off
          )
        end

        {q_ref, g_ref, kc_ref, vc_ref} = apply(fun, args)
        info0 = GPU.metal4_bridge_info()
        {q_gpu, g_gpu, kc_gpu, vc_gpu} = run_m4(fun, args)
        info1 = GPU.metal4_bridge_info()

        assert info1.dispatch_count > info0.dispatch_count and
                 Map.get(info1, :fallback_count, 0) == Map.get(info0, :fallback_count, 0)

        assert_allclose(q_gpu, q_ref, {:bf, 16}, {2.0e-2, 2.0e-2})
        assert max_abs_diff(g_gpu, g_ref) == 0.0 and max_abs_diff(vc_gpu, vc_ref) == 0.0
        assert_allclose(kc_gpu, kc_ref, {:bf, 16}, {2.0e-2, 2.0e-2})

        kc_orig = Enum.at(args, 1)

        kc_pre =
          kc_gpu
          |> Nx.backend_copy(Nx.BinaryBackend)
          |> Nx.slice([0, 0, 0, 0], [1, h_kv, pos_val, d])

        assert max_abs_diff(kc_pre, Nx.slice(kc_orig, [0, 0, 0, 0], [1, h_kv, pos_val, d])) == 0.0

        g_h0 =
          g_gpu
          |> Nx.backend_copy(Nx.BinaryBackend)
          |> Nx.slice([0, 0, 0, 0], [1, 1, 1, d])
          |> to_host_f32()

        assert Enum.at(g_h0, 0) == 5.0 and Enum.at(g_h0, 255) == -4.5

        if mlx_python() != nil do
          script =
            mlx_kv_preamble() <>
              """
              inp = read_kv(sys.argv[1])
              proj = mx.array(memoryview(inp['proj']).cast('f')).reshape(1, 1, -1).astype(mx.bfloat16)
              qg, kg = mx.array(memoryview(inp['qg']).cast('f')).astype(mx.bfloat16), mx.array(memoryview(inp['kg']).cast('f')).astype(mx.bfloat16)
              q_raw, gate = mx.split(proj[:, :, :8192].reshape(1, 1, 16, 512), 2, axis=-1)
              k_raw = proj[:, :, 8192:8704].reshape(1, 1, 2, 256)
              rope = nn.RoPE(64, traditional=False, base=1e7)
              q_r = rope(mx.fast.rms_norm(q_raw, qg, 1e-6).transpose(0, 2, 1, 3), offset=17)
              k_r = rope(mx.fast.rms_norm(k_raw, kg, 1e-6).transpose(0, 2, 1, 3), offset=17)
              g_o = gate.transpose(0, 2, 1, 3)
              mx.eval(q_r, k_r, g_o)
              write_kv(sys.argv[2], {'q': bytes(memoryview(q_r.astype(mx.float32))), 'k': bytes(memoryview(k_r.astype(mx.float32))), 'g': bytes(memoryview(g_o.astype(mx.float32)))})
              """

          res =
            run_mlx_python!(script, %{
              proj: tensor_to_raw_f32_bin(proj),
              qg: tensor_to_raw_f32_bin(Enum.at(args, 3)),
              kg: tensor_to_raw_f32_bin(Enum.at(args, 4))
            })

          assert_allclose(
            q_gpu,
            raw_f32_bin_to_tensor(res.q, {1, h_q, 1, d}, :bf16),
            {:bf, 16},
            {2.0e-2, 2.0e-2}
          )

          kc_pos =
            kc_gpu
            |> Nx.backend_copy(Nx.BinaryBackend)
            |> Nx.slice([0, 0, pos_val, 0], [1, h_kv, 1, d])

          assert_allclose(
            kc_pos,
            raw_f32_bin_to_tensor(res.k, {1, h_kv, 1, d}, :bf16),
            {:bf, 16},
            {2.0e-2, 2.0e-2}
          )

          assert max_abs_diff(g_gpu, raw_f32_bin_to_tensor(res.g, {1, h_q, 1, d}, :bf16)) == 0.0
        end
      end
    end

    @tag :gpu
    test "handles separate projections, bshd layout, traditional RoPE, f16/f32, and donated vs refused cache" do
      if metal4_enabled?() do
        for {dtype, trad?, q_lay, kv_lay, d, rot} <- [
              {{:f, 16}, true, :bshd, :bshd, 96, 48},
              {{:f, 32}, false, :bhsd, :bhsd, 96, 48},
              {{:bf, 16}, false, :bshd, :bhsd, 256, 64}
            ] do
          kc_sh = if kv_lay == :bshd, do: {2, 16, 2, d}, else: {2, 2, 16, d}
          q_in = aperiodic_tensor({2, 4, 4, d}, dtype, 301 + d, 0.5)
          k_in = aperiodic_tensor({2, 4, 2, d}, dtype, 302 + d, 0.5)
          v_in = aperiodic_tensor({2, 4, 2, d}, dtype, 303 + d, 0.5)
          kc = aperiodic_tensor(kc_sh, dtype, 304 + d, 0.5)
          vc = aperiodic_tensor(kc_sh, dtype, 305 + d, 0.5)
          qg = aperiodic_tensor({d}, dtype, 306 + d, 1.0)
          pos = Nx.tensor(5, type: :s32, backend: Nx.BinaryBackend)

          fun = fn qi, ki, vi, k_c, v_c, q_g, po ->
            Attention.qkv_post_ex(qi, ki, vi, k_c, v_c,
              rotary_dim: rot,
              rope_theta: 100_000.0,
              traditional: trad?,
              pos: po,
              q_gamma: q_g,
              k_norm: true,
              q_layout: q_lay,
              kv_layout: kv_lay
            )
          end

          {q_ref, kc_ref, vc_ref} = fun.(q_in, k_in, v_in, kc, vc, qg, pos)
          t_list = tmpls([q_in, k_in, v_in]) ++ [don_t(kc), don_t(vc) | tmpls([qg, pos])]
          gpu_fn = compile_m4(fun, t_list)
          [q_g, k_g, v_g, qg_g, pos_g] = gpu_list([q_in, k_in, v_in, qg, pos])

          i0 = GPU.metal4_bridge_info().dispatch_count

          {q_d, kc_d, vc_d} =
            gpu_fn.(
              q_g,
              k_g,
              v_g,
              Nx.donatable(to_gpu(kc)),
              Nx.donatable(to_gpu(vc)),
              qg_g,
              pos_g
            )

          assert GPU.metal4_bridge_info().dispatch_count - i0 == 1
          assert_allclose(q_d, q_ref, dtype)
          assert_allclose(kc_d, kc_ref, dtype)
          assert max_abs_diff(vc_d, vc_ref) == 0.0

          {kc_sh_g, vc_sh_g} = {to_gpu(kc), to_gpu(vc)}

          {kc_al, vc_al} =
            {Nx.reshape(kc_sh_g, {1, Nx.size(kc)}), Nx.reshape(vc_sh_g, {1, Nx.size(vc)})}

          i2 = GPU.metal4_bridge_info().dispatch_count

          {q_r, kc_r, vc_r} =
            gpu_fn.(q_g, k_g, v_g, Nx.donatable(kc_sh_g), Nx.donatable(vc_sh_g), qg_g, pos_g)

          assert GPU.metal4_bridge_info().dispatch_count - i2 == 3
          assert_allclose(q_r, q_ref, dtype)
          assert_allclose(kc_r, kc_ref, dtype)
          assert max_abs_diff(vc_r, vc_ref) == 0.0
          assert max_abs_diff(kc_al, kc) == 0.0 and max_abs_diff(vc_al, vc) == 0.0
        end
      end
    end
  end

  describe "Metal 4 GPU FLASH_DECODE_GQA and FLASH_PREFILL_D256 parity and safety" do
    @tag :gpu
    test "dense causal decode (T=1) and prefill (T=16, 128, 512) at H_q=16, H_kv=2, D=256 in bf16 & f16" do
      if metal4_enabled?() do
        nax_ok? = prefill_nax_ok?()
        fb0 = Map.get(Metal4Plan.bridge_info(), :fallback_count, 0)

        for {dtype, s_q, cap, pos_val, with_gate?} <- [
              {{:bf, 16}, 1, 256, 127, true},
              {{:bf, 16}, 1, 256, 0, false},
              {{:f, 16}, 1, 512, 311, true},
              {{:bf, 16}, 16, 128, 32, true},
              {{:f, 16}, 16, 128, 0, false},
              {{:bf, 16}, 128, 256, 64, true},
              {{:bf, 16}, 512, 512, 0, false}
            ] do
          q = aperiodic_tensor({1, 16, s_q, 256}, dtype, 400 + s_q, 0.65)
          kc = aperiodic_tensor({1, 2, cap, 256}, dtype, 410 + s_q, 0.65)
          vc = aperiodic_tensor({1, 2, cap, 256}, dtype, 420 + s_q, 0.65)
          pos_t = Nx.tensor(pos_val, type: :s64, backend: Nx.BinaryBackend)

          {fun, args} =
            if with_gate?,
              do:
                {fn qt, kt, vt, pt, gt -> Attention.flash_gqa(qt, kt, vt, pt, nil, gate: gt) end,
                 [q, kc, vc, pos_t, aperiodic_tensor({1, 16, s_q, 256}, dtype, 430 + s_q, 1.5)]},
              else:
                {fn qt, kt, vt, pt -> Attention.flash_gqa(qt, kt, vt, pt, nil) end,
                 [q, kc, vc, pos_t]}

          t_list = tmpls(args)

          if s_q > 8 do
            assert expected_prefill_d256_kid(dtype) in elem(
                     compile_plan_kids(fun, t_list, prefill_nax_ok: true),
                     0
                   )
          end

          if s_q <= 8 or nax_ok? do
            out_gpu = run_m4(fun, args)

            out_ref =
              if s_q >= 64,
                do: apply(DarkFlameMaster.compile(fun, t_list, device: :cpu), args),
                else: apply(fun, args)

            assert_allclose(out_gpu, out_ref, dtype)
          end
        end

        assert Map.get(Metal4Plan.bridge_info(), :fallback_count, 0) == fb0
      end
    end

    @tag :gpu
    test "sparse decode & prefill guard 0xFFFFFFFF, adversarial OOB, and all-invalid rows safely" do
      if metal4_enabled?() do
        {h_q, h_kv, d, cap} = {16, 2, 256, 160}
        nax_ok? = prefill_nax_ok?()
        fb0 = Map.get(GPU.metal4_bridge_info(), :fallback_count, 0)

        for {dtype, s_q, pos_val, m_sel} <- [
              {{:bf, 16}, 1, 140, 144},
              {{:f, 16}, 1, 10, 144},
              {{:bf, 16}, 16, 100, 96},
              {{:f, 16}, 128, 32, 64}
            ],
            s_q <= 8 or nax_ok? do
          q = aperiodic_tensor({1, h_q, s_q, d}, dtype, 500 + s_q, 0.6)
          kc_f = aperiodic_tensor({1, h_kv, cap, d}, dtype, 510 + s_q, 0.6)
          vc_f = aperiodic_tensor({1, h_kv, cap, d}, dtype, 520 + s_q, 0.6)
          gate = aperiodic_tensor({1, h_q, s_q, d}, dtype, 530 + s_q, 1.2)
          pos_t = Nx.tensor(pos_val, type: :s64, backend: Nx.BinaryBackend)
          fut = if s_q > 1, do: pos_val + s_q - 1, else: pos_val + s_q

          {kc, vc} =
            if fut < cap do
              nan_rows =
                Nx.broadcast(
                  Nx.Constants.nan(dtype, backend: Nx.BinaryBackend),
                  {1, h_kv, cap - fut, d}
                )

              {Nx.put_slice(kc_f, [0, 0, fut, 0], nan_rows),
               Nx.put_slice(vc_f, [0, 0, fut, 0], nan_rows)}
            else
              {kc_f, vc_f}
            end

          sel_vals =
            for sq <- 0..(s_q - 1), j <- 0..(m_sel - 1) do
              vis = min(pos_val + sq + 1, cap)

              cond do
                s_q > 1 and sq == s_q - 1 ->
                  Enum.at([0xFFFFFFFF, cap, cap + 999, 0x80000000], rem(j, 4))

                rem(j, 7) == 0 ->
                  0xFFFFFFFF

                rem(j, 11) == 0 ->
                  cap + 123

                rem(j, 13) == 0 ->
                  vis

                true ->
                  rem(j * 5 + sq, max(vis, 1))
              end
            end

          sel =
            Nx.tensor(sel_vals, type: :u32, backend: Nx.BinaryBackend)
            |> Nx.reshape({1, s_q, m_sel})

          fun = fn qt, kt, vt, pt, st, gt -> Attention.flash_gqa(qt, kt, vt, pt, st, gate: gt) end
          args = [q, kc, vc, pos_t, sel, gate]
          out_gpu = run_m4(fun, args)
          assert Enum.all?(to_host_f32(out_gpu), &is_float/1)
          assert_allclose(out_gpu, apply(fun, args), dtype)

          if s_q > 1 do
            last_row =
              out_gpu
              |> Nx.backend_copy(Nx.BinaryBackend)
              |> Nx.slice([0, 0, s_q - 1, 0], [1, h_q, 1, d])

            assert Enum.all?(to_host_f32(last_row), &(&1 == 0.0))
          end
        end

        # All-invalid sparse decode -> exact zero output
        args0 = [
          aperiodic_tensor({1, h_q, 1, d}, :bf16, 590, 0.3),
          aperiodic_tensor({1, h_kv, 256, d}, :bf16, 591, 0.3),
          aperiodic_tensor({1, h_kv, 256, d}, :bf16, 592, 0.3),
          s64(200),
          host_const(0xFFFFFFFF, :u32, {1, 1, 256})
        ]

        out_empty =
          run_m4(fn qt, kt, vt, pt, st -> Attention.flash_gqa(qt, kt, vt, pt, st) end, args0)

        assert Enum.all?(to_host_f32(out_empty), &(&1 == 0.0))
        assert Map.get(GPU.metal4_bridge_info(), :fallback_count, 0) == fb0
      end
    end

    @tag :gpu
    test "covers G=16, D=64/128, f32 decode, bshd layout, non-causal mask, dynamic :t, and D=256 prefill" do
      if metal4_enabled?() do
        nax_ok? = prefill_nax_ok?()

        args_b = [
          aperiodic_tensor({1, 2, 32, 128}, :f32, 601, 0.5),
          aperiodic_tensor({1, 160, 2, 128}, :f32, 602, 0.5),
          aperiodic_tensor({1, 160, 2, 128}, :f32, 603, 0.5),
          Nx.tensor(for(i <- 0..159, do: if(rem(i, 3) == 0, do: 0, else: 1)),
            type: :u8,
            backend: Nx.BinaryBackend
          )
        ]

        fun_b = fn qt, kt, vt, mt ->
          Attention.flash_gqa(qt, kt, vt, nil, nil,
            causal: false,
            q_layout: :bshd,
            kv_layout: :bshd,
            mask: mt
          )
        end

        assert_allclose(run_m4(fun_b, args_b), apply(fun_b, args_b), {:f, 32})

        for {dtype, causal?, pos_opt} <- [{{:bf, 16}, true, 32}, {{:f, 16}, false, nil}] do
          args_p = [
            aperiodic_tensor({1, 4, 32, 256}, dtype, 610, 0.45),
            aperiodic_tensor({1, 2, 64, 256}, dtype, 611, 0.45),
            aperiodic_tensor({1, 2, 64, 256}, dtype, 612, 0.45)
          ]

          pf_fun = fn qt, kt, vt ->
            Attention.flash_gqa(qt, kt, vt, pos_opt, nil, causal: causal?)
          end

          assert expected_prefill_d256_kid(dtype) in elem(
                   compile_plan_kids(pf_fun, tmpls(args_p), prefill_nax_ok: true),
                   0
                 )

          {no_nax, _} = compile_plan_kids(pf_fun, tmpls(args_p), prefill_nax_ok: false)
          refute 167 in no_nax
          refute 168 in no_nax
          if nax_ok?, do: assert_allclose(run_m4(pf_fun, args_p), apply(pf_fun, args_p), dtype)
        end

        # Dynamic-shape :gpu compile of qkv_post_ex + flash_gqa (D=64, symbolic :t)
        dyn_fun = fn p, kc_t, vc_t, po ->
          {q_o, kc_n, vc_n} =
            Attention.qkv_post_ex(p, p, p, kc_t, vc_t,
              num_heads: 4,
              rotary_dim: 32,
              pos: po,
              q_off: 0,
              k_off: 256,
              v_off: 384
            )

          {Attention.flash_gqa(q_o, kc_n, vc_n, po, nil, causal: true), kc_n, vc_n}
        end

        dyn_gpu =
          compile_m4(dyn_fun, [
            DarkFlameMaster.dyn({1, :t, 512}, :bf16),
            tpl({1, 2, 32, 64}, :bf16),
            tpl({1, 2, 32, 64}, :bf16),
            tpl({}, :s64)
          ])

        for {seq_t, pos_v} <- [{1, 7}, {4, 12}] do
          d_args = [
            aperiodic_tensor({1, seq_t, 512}, :bf16, 630 + seq_t, 0.3),
            aperiodic_tensor({1, 2, 32, 64}, :bf16, 631 + seq_t, 0.3),
            aperiodic_tensor({1, 2, 32, 64}, :bf16, 632 + seq_t, 0.3),
            s64(pos_v)
          ]

          assert_allclose(
            elem(apply(dyn_gpu, gpu_list(d_args)), 0),
            elem(apply(dyn_fun, d_args), 0),
            {:bf, 16}
          )
        end

        if nax_ok? do
          nan_bf =
            Nx.broadcast(Nx.Constants.nan(:bf16, backend: Nx.BinaryBackend), {1, 1, 48, 256})

          t_args = [
            aperiodic_tensor({1, 2, 16, 256}, :bf16, 640, 0.25),
            Nx.concatenate([aperiodic_tensor({1, 1, 16, 256}, :bf16, 641, 0.25), nan_bf],
              axis: 2
            ),
            Nx.concatenate([aperiodic_tensor({1, 1, 16, 256}, :bf16, 642, 0.25), nan_bf],
              axis: 2
            ),
            s64(0)
          ]

          t_fun = fn qt, kt, vt, po -> Attention.flash_gqa(qt, kt, vt, po, nil, causal: true) end
          out_t = run_m4(t_fun, t_args)
          assert Enum.all?(to_host_f32(out_t), &is_float/1)
          assert_allclose(out_t, apply(t_fun, t_args), {:bf, 16})
        end
      end
    end

    @tag :gpu
    test "end-to-end qkv_post_ex + flash_gqa matches live MLX Attention (decode T=1 and prefill T=32)" do
      if metal4_enabled?() and mlx_python() != nil do
        nax_ok? = prefill_nax_ok?()
        {h_q, h_kv, d, cap} = {16, 2, 256, 128}

        for {t, pos_val} <- [{1, 63}, {32, 32}], t == 1 or nax_ok? do
          proj_dim = h_q * 2 * d + 2 * h_kv * d

          args = [
            aperiodic_tensor({1, t, proj_dim}, :bf16, 700 + t, 0.35),
            aperiodic_tensor({1, h_kv, cap, d}, :bf16, 710 + t, 0.35),
            aperiodic_tensor({1, h_kv, cap, d}, :bf16, 720 + t, 0.35),
            aperiodic_tensor({d}, :bf16, 730 + t, 1.0),
            aperiodic_tensor({d}, :bf16, 740 + t, 1.0),
            Nx.tensor(pos_val, type: :s64, backend: Nx.BinaryBackend)
          ]

          layer_fun = fn p, k_c, v_c, q_g, k_g, po ->
            {q_o, g_o, kc_n, vc_n} =
              Attention.qkv_post_ex(p, p, p, k_c, v_c,
                num_heads: h_q,
                rotary_dim: 64,
                rope_theta: 1.0e7,
                traditional: false,
                pos: po,
                q_gamma: q_g,
                k_gamma: k_g,
                eps: 1.0e-6,
                cast_before_gamma: true,
                interleaved_gate: true,
                q_off: 0,
                k_off: h_q * 2 * d,
                v_off: h_q * 2 * d + h_kv * d
              )

            {Attention.flash_gqa(q_o, kc_n, vc_n, po, nil, gate: g_o), kc_n, vc_n}
          end

          {out_gpu, kc_out, vc_out} = run_m4(layer_fun, args)
          {_, kc_ref, vc_ref} = apply(layer_fun, args)
          assert_allclose(kc_out, kc_ref, {:bf, 16})
          assert max_abs_diff(vc_out, vc_ref) == 0.0

          script =
            mlx_kv_preamble() <>
              """
              inp = read_kv(sys.argv[1])
              T, pos_val, H_q, H_kv, D, cap = #{t}, #{pos_val}, 16, 2, 256, #{cap}
              proj = mx.array(memoryview(inp['proj']).cast('f')).reshape(1, T, -1).astype(mx.bfloat16)
              kc = mx.array(memoryview(inp['kc']).cast('f')).reshape(1, H_kv, cap, D).astype(mx.bfloat16)
              vc = mx.array(memoryview(inp['vc']).cast('f')).reshape(1, H_kv, cap, D).astype(mx.bfloat16)
              qg, kg = mx.array(memoryview(inp['qg']).cast('f')).astype(mx.bfloat16), mx.array(memoryview(inp['kg']).cast('f')).astype(mx.bfloat16)
              q_raw, gate = mx.split(proj[:, :, :H_q * 2 * D].reshape(1, T, H_q, 2 * D), 2, axis=-1)
              k_raw = proj[:, :, H_q * 2 * D : H_q * 2 * D + H_kv * D].reshape(1, T, H_kv, D)
              v_raw = proj[:, :, H_q * 2 * D + H_kv * D :].reshape(1, T, H_kv, D)
              rope = nn.RoPE(64, traditional=False, base=1e7)
              q = rope(mx.fast.rms_norm(q_raw, qg, 1e-6).transpose(0, 2, 1, 3), offset=pos_val)
              k = rope(mx.fast.rms_norm(k_raw, kg, 1e-6).transpose(0, 2, 1, 3), offset=pos_val)
              out = mx.fast.scaled_dot_product_attention(q, mx.concatenate([kc[:, :, :pos_val, :], k], axis=2), mx.concatenate([vc[:, :, :pos_val, :], v_raw.transpose(0, 2, 1, 3)], axis=2), scale=D ** -0.5, mask=('causal' if T > 1 else None)) * mx.sigmoid(gate.transpose(0, 2, 1, 3))
              mx.eval(out)
              write_kv(sys.argv[2], {'out': bytes(memoryview(out.astype(mx.float32)))})
              """

          [proj, kc, vc, qg, kg, _] = args

          res =
            run_mlx_python!(script, %{
              proj: tensor_to_raw_f32_bin(proj),
              kc: tensor_to_raw_f32_bin(kc),
              vc: tensor_to_raw_f32_bin(vc),
              qg: tensor_to_raw_f32_bin(qg),
              kg: tensor_to_raw_f32_bin(kg)
            })

          assert_allclose(
            out_gpu,
            raw_f32_bin_to_tensor(res.out, {1, h_q, t, d}, :bf16),
            {:bf, 16},
            {2.5e-2, 2.5e-2}
          )
        end
      end
    end

    @tag :gpu
    test "D=256 prefill preserves accuracy across monotone-rising block maxima and V=BF16_MAX/F16_MAX" do
      if prefill_nax_ok?() do
        {t, hq, hkv, d} = {256, 4, 2, 256}
        fun = fn qt, kt, vt, pt -> Attention.flash_gqa(qt, kt, vt, pt, nil, causal: true) end
        pos0 = s64(0)

        for {dtype, tol} <- [{{:f, 16}, 5.0e-3}, {{:bf, 16}, 2.0e-2}] do
          k_ramp =
            Nx.iota({1, hkv, t, 1}, axis: 2, type: :f32, backend: Nx.BinaryBackend)
            |> Nx.multiply(0.04 * :math.sqrt(d))

          k_noise = aperiodic_tensor({1, hkv, t, d - 1}, :f32, 910, 0.2)
          q_head = host_const(1.0, :f32, {1, hq, t, 1})
          q_noise = aperiodic_tensor({1, hq, t, d - 1}, :f32, 911, 0.2)

          q = Nx.concatenate([q_head, q_noise], axis: 3) |> Nx.as_type(dtype)
          k = Nx.concatenate([k_ramp, k_noise], axis: 3) |> Nx.as_type(dtype)
          v = aperiodic_tensor({1, hkv, t, d}, dtype, 912, 0.5)

          out_gpu = run_m4(fun, [q, k, v, pos0])

          ref_args = [Nx.as_type(q, :f32), Nx.as_type(k, :f32), Nx.as_type(v, :f32), pos0]
          out_ref = apply(DarkFlameMaster.compile(fun, tmpls(ref_args), device: :cpu), ref_args)
          assert max_abs_diff(out_gpu, out_ref) <= tol
        end

        for {dtype, vmax} <- [{{:bf, 16}, 3.3895313892515355e38}, {{:f, 16}, 65_504.0}] do
          q = host_const(0.0, dtype, {1, hq, 64, d})
          k = host_const(0.0, dtype, {1, hkv, 128, d})
          v = host_const(vmax, dtype, {1, hkv, 128, d})

          out =
            run_m4(fun, [q, k, v, s64(64)])
            |> Nx.backend_copy(Nx.BinaryBackend)
            |> Nx.as_type(:f32)

          assert Nx.all(Nx.logical_not(Nx.is_nan(out))) |> Nx.to_number() == 1
          assert Nx.all(Nx.logical_not(Nx.is_infinity(out))) |> Nx.to_number() == 1

          max_rel =
            Nx.divide(Nx.abs(Nx.subtract(out, vmax)), vmax)
            |> Nx.reduce_max()
            |> Nx.to_number()

          assert max_rel <= 1.0e-2
        end
      end
    end

    @tag :gpu
    test "qkv_post_ex and flash_gqa unify symbolic-derived integer :pos and enforce capacity guards" do
      if metal4_enabled?() do
        dyn_pos_fun = fn q, k, v, kc, vc ->
          pos = elem(q.shape, 1) - 1

          {qo, kcn, vcn} =
            Attention.qkv_post_ex(q, k, v, kc, vc,
              num_heads: 2,
              rotary_dim: 16,
              pos: pos,
              q_norm: false,
              k_norm: false
            )

          {Attention.flash_gqa(qo, kcn, vcn, pos, nil, causal: true), kcn, vcn}
        end

        compiled =
          compile_m4(dyn_pos_fun, [
            DarkFlameMaster.dyn({1, :t, 2, 32}, :f32),
            DarkFlameMaster.dyn({1, :t, 1, 32}, :f32),
            DarkFlameMaster.dyn({1, :t, 1, 32}, :f32),
            tpl({1, 1, 16, 32}, :f32),
            tpl({1, 1, 16, 32}, :f32)
          ])

        for seq_t <- [2, 5] do
          args = [
            deterministic_tensor({1, seq_t, 2, 32}, :f32, 1510 + seq_t, 0.4),
            deterministic_tensor({1, seq_t, 1, 32}, :f32, 1520 + seq_t, 0.4),
            deterministic_tensor({1, seq_t, 1, 32}, :f32, 1530 + seq_t, 0.4),
            deterministic_tensor({1, 1, 16, 32}, :f32, 1540 + seq_t, 0.2),
            deterministic_tensor({1, 1, 16, 32}, :f32, 1550 + seq_t, 0.2)
          ]

          {ra, rk, rv} = apply(dyn_pos_fun, args)
          {ga, gk, gv} = apply(compiled, gpu_list(args))
          assert_allclose(ga, ra, {:f, 32})
          assert_allclose(gk, rk, {:f, 32})
          assert_allclose(gv, rv, {:f, 32})
        end

        bad = [
          deterministic_tensor({1, 9, 2, 32}, :f32, 1560, 0.4),
          deterministic_tensor({1, 9, 1, 32}, :f32, 1561, 0.4),
          deterministic_tensor({1, 9, 1, 32}, :f32, 1562, 0.4),
          deterministic_tensor({1, 1, 16, 32}, :f32, 1563, 0.2),
          deterministic_tensor({1, 1, 16, 32}, :f32, 1564, 0.2)
        ]

        assert_raise ArgumentError, ~r/domain guard failed/, fn ->
          apply(compiled, gpu_list(bad))
        end
      end
    end
  end

  describe "key_compress_append and block_sparse_select lowering, validation, and CPU fallback" do
    test "lowers key_compress_append and block_sparse_select to native Metal 4 opcodes with strict donation" do
      pos_t = Nx.template({}, :s64)

      {kc_kids, kc_g} =
        compile_plan_kids(
          fn rk, rc, bc, kg, po ->
            Attention.key_compress_append(rk, rc, bc, po,
              compress_ratio: 4,
              rotary_dim: 64,
              rope_theta: 1.0e7,
              k_gamma: kg
            )
          end,
          [
            Nx.template({1, 4, 128}, :bf16),
            Nx.donatable(Nx.template({1, 64, 128}, :bf16)),
            Nx.donatable(Nx.template({1, 64, 128}, :bf16)),
            Nx.template({128}, :bf16),
            pos_t
          ]
        )

      assert kc_kids == [69, 69, 169] and Donation.plan(kc_g) == [1, 2]

      {bs_kids, _} =
        compile_plan_kids(
          fn q, qg, bc, po ->
            Attention.block_sparse_select(q, qg, bc, po,
              compress_ratio: 4,
              block_topk: 8,
              budget: 32,
              rotary_dim: 64,
              rope_theta: 1.0e7
            )
          end,
          [
            Nx.template({1, 4, 4, 128}, :bf16),
            Nx.template({128}, :bf16),
            Nx.template({1, 64, 128}, :bf16),
            pos_t
          ]
        )

      assert bs_kids == [172, 175]
    end

    test "validates key_compress_append and block_sparse_select arguments strictly" do
      rk = host_const(0.0, :bf16, {1, 2, 64})
      c = host_const(0.0, :bf16, {1, 16, 64})

      assert_raise ArgumentError, ~r/compress_ratio/, fn ->
        Attention.key_compress_append(rk, c, c, 0, compress_ratio: 0)
      end

      assert_raise ArgumentError, ~r/rotary_dim/, fn ->
        Attention.key_compress_append(rk, c, c, 0, rotary_dim: 31)
      end

      assert_raise ArgumentError, ~r/pos/, fn -> Attention.key_compress_append(rk, c, c, 15) end

      assert_raise ArgumentError, ~r/H_idx/, fn ->
        Attention.block_sparse_select(host_const(0.0, :bf16, {1, 2, 17, 64}), nil, c, 0,
          block_topk: 2
        )
      end

      assert_raise ArgumentError, ~r/block_topk/, fn ->
        Attention.block_sparse_select(host_const(0.0, :bf16, {1, 2, 4, 64}), nil, c, 0,
          block_topk: 0
        )
      end
    end

    test "pure-Nx CPU fallback matches step-by-step compression, tie-breaking, and T == 0" do
      rk_all = deterministic_tensor({1, 16, 64}, :f32, 801, 0.4)
      k_gam = deterministic_tensor({64}, :f32, 802, 1.0)
      z = host_const(0.0, :f32, {1, 32, 64})
      opts = [compress_ratio: 4, rotary_dim: 32, rope_theta: 10_000.0, k_gamma: k_gam]
      {rc_full, bc_full} = Attention.key_compress_append(rk_all, z, z, 0, opts)

      {rc_step, bc_step} =
        Enum.reduce(0..15, {z, z}, fn s, {rc_a, bc_a} ->
          Attention.key_compress_append(
            Nx.slice(rk_all, [0, s, 0], [1, 1, 64]),
            rc_a,
            bc_a,
            s,
            opts
          )
        end)

      assert_allclose(rc_step, rc_full, {:f, 32})
      assert_allclose(bc_step, bc_full, {:f, 32})

      sel_tie =
        Attention.block_sparse_select(
          host_const(0.5, :f32, {1, 1, 2, 64}),
          nil,
          host_const(0.5, :f32, {1, 32, 64}),
          25,
          compress_ratio: 4,
          block_topk: 3,
          budget: 12,
          rotary_dim: 0,
          q_norm: false
        )

      assert tensor_to_raw_u32_list(sel_tie) ==
               Enum.to_list(0..11) ++ [24, 25, 0xFFFFFFFF, 0xFFFFFFFF]

      rc8 = deterministic_tensor({1, 16, 8}, :f32, 810, 0.5)
      bc8 = deterministic_tensor({1, 16, 8}, :f32, 811, 0.5)

      {rc_o, bc_o} =
        Attention.key_compress_append(host_const(0.0, :f32, {1, 0, 8}), rc8, bc8, 0,
          compress_ratio: 4
        )

      assert max_abs_diff(rc_o, rc8) == 0.0 and max_abs_diff(bc_o, bc8) == 0.0

      sel0 =
        Attention.block_sparse_select(host_const(0.0, :f32, {1, 0, 2, 8}), nil, bc8, 0,
          compress_ratio: 4,
          block_topk: 2
        )

      assert sel0.shape == {1, 0, 12} and sel0.type == {:u, 32}
    end
  end

  describe "Metal 4 GPU KEY_COMPRESS_APPEND, BLOCK_SCORE_RELU, and TOPK_SELECT_LARGE_F32" do
    @tag :gpu
    test "KEY_COMPRESS_APPEND matches CPU fallback, step-by-step == prefill, and donates caches in 1 dispatch" do
      if metal4_enabled?() do
        for {dtype, b, d, rot, trad?, extra_pad} <- [
              {{:bf, 16}, 2, 128, 64, false, 32},
              {{:f, 16}, 1, 128, 64, false, 0},
              {{:f, 32}, 2, 96, 40, true, 16}
            ] do
          rp = aperiodic_tensor({b, 12, extra_pad + d}, dtype, 820 + d, 0.45)
          kg = aperiodic_tensor({d}, dtype, 821 + d, 1.0)
          rc0 = aperiodic_tensor({b, 32, d}, dtype, 822 + d, 0.2)
          bc0 = aperiodic_tensor({b, 32, d}, dtype, 823 + d, 0.2)
          pos_t = Nx.tensor(4, type: :s64, backend: Nx.BinaryBackend)

          fun = fn rk, rc, bc, k_g, po ->
            Attention.key_compress_append(rk, rc, bc, po,
              compress_ratio: 4,
              rotary_dim: rot,
              rope_theta: 1.0e7,
              traditional: trad?,
              k_gamma: k_g,
              raw_off: extra_pad
            )
          end

          t_list = [Nx.to_template(rp), don_t(rc0), don_t(bc0) | tmpls([kg, pos_t])]
          gpu_fn = compile_m4(fun, t_list)
          {rc_ref, bc_ref} = fun.(rp, rc0, bc0, kg, pos_t)
          [rp_g, kg_g, pos_g] = gpu_list([rp, kg, pos_t])

          i0 = GPU.metal4_bridge_info().dispatch_count

          {rc_d, bc_d} =
            gpu_fn.(rp_g, Nx.donatable(to_gpu(rc0)), Nx.donatable(to_gpu(bc0)), kg_g, pos_g)

          _ = Nx.backend_copy(bc_d, Nx.BinaryBackend)
          assert GPU.metal4_bridge_info().dispatch_count - i0 == 1
          assert_allclose(rc_d, rc_ref, dtype)
          assert_allclose(bc_d, bc_ref, dtype)

          {rc_g, bc_g} = {to_gpu(rc0), to_gpu(bc0)}

          {rc_al, bc_al} =
            {Nx.reshape(rc_g, {1, Nx.size(rc0)}), Nx.reshape(bc_g, {1, Nx.size(bc0)})}

          i2 = GPU.metal4_bridge_info().dispatch_count
          {rc_r, bc_r} = gpu_fn.(rp_g, Nx.donatable(rc_g), Nx.donatable(bc_g), kg_g, pos_g)
          _ = Nx.backend_copy(bc_r, Nx.BinaryBackend)
          assert GPU.metal4_bridge_info().dispatch_count - i2 == 3
          assert_allclose(rc_r, rc_ref, dtype)
          assert_allclose(bc_r, bc_ref, dtype)

          assert max_abs_diff(Nx.reshape(rc_al, rc0.shape), rc0) == 0.0 and
                   max_abs_diff(Nx.reshape(bc_al, bc0.shape), bc0) == 0.0
        end

        rk_all = deterministic_tensor({1, 16, 128}, :bf16, 850, 0.4)
        k_gam = deterministic_tensor({128}, :bf16, 851, 1.0)
        z0 = host_const(0.0, :bf16, {1, 32, 128})

        kca_fn = fn rk, rc, bc, kg, po ->
          Attention.key_compress_append(rk, rc, bc, po,
            compress_ratio: 4,
            rotary_dim: 64,
            rope_theta: 1.0e7,
            k_gamma: kg
          )
        end

        tail_ts = [don_t(z0), don_t(z0), Nx.to_template(k_gam), tpl({}, :s64)]
        pf_fn = compile_m4(kca_fn, [Nx.to_template(rk_all) | tail_ts])
        step_fn = compile_m4(kca_fn, [tpl({1, 1, 128}, :bf16) | tail_ts])
        kg_g = to_gpu(k_gam)

        {rc_pf, bc_pf} =
          pf_fn.(
            to_gpu(rk_all),
            Nx.donatable(to_gpu(z0)),
            Nx.donatable(to_gpu(z0)),
            kg_g,
            to_gpu(s64(0))
          )

        {rc_st, bc_st} =
          Enum.reduce(0..15, {to_gpu(z0), to_gpu(z0)}, fn s, {rc_a, bc_a} ->
            step_fn.(
              Nx.slice(rk_all, [0, s, 0], [1, 1, 128]) |> to_gpu(),
              Nx.donatable(rc_a),
              Nx.donatable(bc_a),
              kg_g,
              to_gpu(s64(s))
            )
          end)

        assert max_abs_diff(rc_st, rc_pf) == 0.0 and max_abs_diff(bc_st, bc_pf) == 0.0
      end
    end

    @tag :gpu
    test "BLOCK_SCORE_RELU + TOPK_SELECT_LARGE_F32 matches CPU fallback across tie-breaking, straddling prefill, and multi-batch" do
      if metal4_enabled?() do
        fb0 = Map.get(GPU.metal4_bridge_info(), :fallback_count, 0)

        for {dtype, b, t, h_idx, d_idx, cap, r, k, budget, pos_val} <- [
              {{:bf, 16}, 2, 8, 4, 128, 64, 4, 4, 16, 12},
              {{:f, 16}, 1, 1, 4, 256, 128, 4, 8, 32, 95},
              {{:f, 32}, 1, 4, 2, 96, 80, 4, 5, 0, 48}
            ] do
          args = [
            aperiodic_tensor({b, t, h_idx, d_idx}, dtype, 870 + d_idx, 1.0),
            aperiodic_tensor({d_idx}, dtype, 871 + d_idx, 1.4)
            |> Nx.add(Nx.tensor(0.8, type: dtype)),
            aperiodic_tensor({b, cap, d_idx}, dtype, 872 + d_idx, 1.0),
            Nx.tensor(pos_val, type: :s64, backend: Nx.BinaryBackend)
          ]

          fun = fn qt, qg, bct, pt ->
            Attention.block_sparse_select(qt, qg, bct, pt,
              compress_ratio: r,
              block_topk: k,
              budget: budget,
              rotary_dim: if(d_idx == 96, do: 40, else: 64),
              rope_theta: 1.0e7,
              traditional: d_idx == 96
            )
          end

          assert tensor_to_raw_u32_list(run_m4(fun, args)) ==
                   tensor_to_raw_u32_list(apply(fun, args))
        end

        tie_args = [
          host_const(0.5, :bf16, {1, 1, 4, 128}),
          host_const(0.25, :bf16, {1, 256, 128}),
          s64(201)
        ]

        tie_fun = fn qt, bct, pt ->
          Attention.block_sparse_select(qt, nil, bct, pt,
            compress_ratio: 4,
            block_topk: 6,
            budget: 24,
            rotary_dim: 0,
            q_norm: false
          )
        end

        assert tensor_to_raw_u32_list(run_m4(tie_fun, tie_args)) ==
                 Enum.to_list(0..23) ++ [200, 201, 0xFFFFFFFF, 0xFFFFFFFF]

        assert Map.get(GPU.metal4_bridge_info(), :fallback_count, 0) == fb0
      end
    end

    @tag :gpu
    test "live MLX QSAIndexer + Attention boundary parity across dense and sparse eviction thresholds" do
      if metal4_enabled?() and mlx_python() != nil do
        {cap_s, n_tot, h_q, h_kv, d, h_idx, d_idx, r, budget, topk} =
          {2064, 2056, 16, 2, 256, 4, 128, 4, 2048, 512}

        sweep_script =
          mlx_kv_preamble() <>
            """
            from mlx_lm.models.cache import KVCache
            from mlx_lm.models.qwen4_exp.layers import QSAIndexer, _key_mask
            bf16b = lambda a: bytes(memoryview(a.astype(mx.bfloat16).view(mx.uint16)))
            mx.random.seed(20261224)
            H_q, H_kv, D, H_idx, D_idx, rot, r, budget, K_top, n_tot = 16, 2, 256, 4, 128, 64, 4, 2048, 512, 2056
            blk_gain = (0.3 + 1.4 * ((mx.arange(n_tot) // r * 73 + 19) % 97) / 97.0).astype(mx.bfloat16)
            raw_k = mx.random.normal((1, n_tot, D_idx), dtype=mx.bfloat16) * 0.4 * blk_gain[None, :, None]
            q_idx = mx.random.normal((1, n_tot, H_idx, D_idx), dtype=mx.bfloat16) * 0.4
            k_gam = (mx.ones((D_idx,), dtype=mx.bfloat16) + 0.1 * mx.random.normal((D_idx,), dtype=mx.bfloat16)).astype(mx.bfloat16)
            q_gam = (mx.ones((D_idx,), dtype=mx.bfloat16) + 0.1 * mx.random.normal((D_idx,), dtype=mx.bfloat16)).astype(mx.bfloat16)
            kv_k = mx.random.normal((1, H_kv, n_tot, D), dtype=mx.bfloat16) * 0.35
            kv_v = mx.random.normal((1, H_kv, n_tot, D), dtype=mx.bfloat16) * 0.35
            q_a_all = mx.random.normal((1, H_q, n_tot, D), dtype=mx.bfloat16) * 0.35
            g_all = mx.random.normal((1, H_q, n_tot, D), dtype=mx.bfloat16) * 1.1
            class A:
                hidden_size=64; num_attention_heads=H_q; num_key_value_heads=H_kv; head_dim=D; partial_rotary_factor=0.25
                rope_theta=1e7; rms_norm_eps=1e-6; indexer_n_heads=H_idx; indexer_head_dim=D_idx; indexer_kv_heads=1
                indexer_budget=budget; indexer_compress_ratio=r
            idxr = QSAIndexer(A()); idxr.q_layernorm.weight = q_gam; idxr.k_layernorm.weight = k_gam; ic = KVCache()
            out = {k: bf16b(v) for k, v in [('rk', raw_k), ('qi', q_idx), ('kg', k_gam), ('qg', q_gam), ('kk', kv_k), ('kv', kv_v), ('qa', q_a_all), ('ga', g_all)]}
            cur = 0
            for kv_len in [128, 2048, 2049, 2052, 2056]:
                idxr._update_cache(raw_k[:, cur:kv_len, :], ic, None); cur = kv_len; pos = kv_len - 1
                qa, ga, kv_ks, kv_vs = q_a_all[:, :, pos:pos+1, :], g_all[:, :, pos:pos+1, :], kv_k[:, :, :kv_len, :], kv_v[:, :, :kv_len, :]
                if kv_len <= budget:
                    attn = mx.fast.scaled_dot_product_attention(qa, kv_ks, kv_vs, scale=D**-0.5) * mx.sigmoid(ga)
                    sel = mx.arange(kv_len, dtype=mx.uint32)
                else:
                    nb = kv_len // r; bk = ic.values[:, 0, r-1:nb*r:r]
                    qn = idxr.rope(idxr.q_layernorm(q_idx[:, pos:pos+1, :, :]).transpose(0, 2, 1, 3), offset=pos).astype(mx.float32)
                    sc = mx.maximum(qn @ bk[:, None].astype(mx.float32).swapaxes(-1, -2), 0).sum(axis=1) / math.sqrt(D_idx)
                    top = mx.argpartition(-sc, K_top - 1, axis=-1)[..., :K_top]
                    tok = (mx.concatenate([top, mx.array([[[nb]]], dtype=top.dtype)], axis=-1)[..., None] * r + mx.arange(r)).reshape(1, 1, -1)
                    val = tok <= pos
                    attn = mx.fast.scaled_dot_product_attention(qa, kv_ks, kv_vs, scale=D**-0.5, mask=_key_mask(mx.minimum(tok, kv_len-1), val, kv_len)) * mx.sigmoid(ga)
                    sel = mx.where(val, tok, mx.array(0xFFFFFFFF, dtype=mx.uint32)).reshape(-1)
                mx.eval(attn, sel); out[f'attn_{kv_len}'] = bf16b(attn); out[f'sel_{kv_len}'] = bytes(memoryview(sel.astype(mx.uint32)))
            write_kv(sys.argv[2], out)
            """

        sw = run_mlx_python!(sweep_script, %{})
        rk = raw_bf16_bin_to_tensor(sw.rk, {1, n_tot, d_idx})
        qi = raw_bf16_bin_to_tensor(sw.qi, {1, n_tot, h_idx, d_idx})
        kg = raw_bf16_bin_to_tensor(sw.kg, {d_idx})
        qg = raw_bf16_bin_to_tensor(sw.qg, {d_idx})
        pad_kv = host_const(0.0, :bf16, {1, h_kv, cap_s - n_tot, d})

        kv_k_g =
          Nx.concatenate([raw_bf16_bin_to_tensor(sw.kk, {1, h_kv, n_tot, d}), pad_kv], axis: 2)
          |> to_gpu()

        kv_v_g =
          Nx.concatenate([raw_bf16_bin_to_tensor(sw.kv, {1, h_kv, n_tot, d}), pad_kv], axis: 2)
          |> to_gpu()

        qa_all = raw_bf16_bin_to_tensor(sw.qa, {1, h_q, n_tot, d})
        ga_all = raw_bf16_bin_to_tensor(sw.ga, {1, h_q, n_tot, d})
        z_idx = host_const(0.0, :bf16, {1, cap_s, d_idx})

        pf_fn =
          compile_m4(
            fn xk, rc, bc, k_g ->
              Attention.key_compress_append(xk, rc, bc, 0,
                compress_ratio: r,
                rotary_dim: 64,
                rope_theta: 1.0e7,
                k_gamma: k_g,
                eps: 1.0e-6,
                cast_before_gamma: true
              )
            end,
            [Nx.to_template(rk), don_t(z_idx), don_t(z_idx), Nx.to_template(kg)]
          )

        {_, bc_g} =
          pf_fn.(to_gpu(rk), Nx.donatable(to_gpu(z_idx)), Nx.donatable(to_gpu(z_idx)), to_gpu(kg))

        qg_g = to_gpu(qg)

        dec_ts = [
          tpl({1, 1, h_idx, d_idx}, :bf16),
          Nx.to_template(qg),
          tpl({1, cap_s, d_idx}, :bf16),
          tpl({1, h_q, 1, d}, :bf16),
          tpl({1, h_kv, cap_s, d}, :bf16),
          tpl({1, h_kv, cap_s, d}, :bf16),
          tpl({1, h_q, 1, d}, :bf16),
          tpl({}, :s64)
        ]

        dec_fn =
          compile_m4(
            fn q_i, q_g, bc, qa, kc, vc, ga, po ->
              sel =
                Attention.block_sparse_select(q_i, q_g, bc, po,
                  compress_ratio: r,
                  block_topk: topk,
                  budget: budget,
                  rotary_dim: 64,
                  rope_theta: 1.0e7,
                  eps: 1.0e-6,
                  cast_before_gamma: true
                )

              {sel, Attention.flash_gqa(qa, kc, vc, po, sel, gate: ga)}
            end,
            dec_ts
          )

        for kv_len <- [128, 2048, 2049, 2052, 2056] do
          pos = kv_len - 1

          {sel_g, out_g} =
            dec_fn.(
              Nx.slice(qi, [0, pos, 0, 0], [1, 1, h_idx, d_idx]) |> to_gpu(),
              qg_g,
              bc_g,
              Nx.slice(qa_all, [0, 0, pos, 0], [1, h_q, 1, d]) |> to_gpu(),
              kv_k_g,
              kv_v_g,
              Nx.slice(ga_all, [0, 0, pos, 0], [1, h_q, 1, d]) |> to_gpu(),
              to_gpu(s64(pos))
            )

          gpu_v = extract_valid_tokens(tensor_to_raw_u32_list(sel_g))

          mlx_v =
            sw[String.to_atom("sel_#{kv_len}")]
            |> Nx.from_binary(:u32, backend: Nx.BinaryBackend)
            |> Nx.to_flat_list()
            |> extract_valid_tokens()

          assert MapSet.new(gpu_v) == MapSet.new(mlx_v)
          ref_attn = raw_bf16_bin_to_tensor(sw[String.to_atom("attn_#{kv_len}")], {1, h_q, 1, d})
          assert_allclose(out_g, ref_attn, {:bf, 16}, {3.0e-2, 3.0e-2})
        end
      end
    end

    @tag :gpu
    test "key_compress_append and block_sparse_select unify dynamic shapes on Metal 4 and run in Nx.Defn" do
      defmodule DefnCompressedKeyProbe do
        import Nx.Defn

        defn step(rk, rc, bc, qi, po) do
          {rc_n, bc_n} =
            DarkFlameMaster.Attention.key_compress_append(rk, rc, bc, po,
              compress_ratio: 4,
              rotary_dim: 16
            )

          {rc_n, bc_n,
           DarkFlameMaster.Attention.block_sparse_select(qi, nil, bc_n, po,
             compress_ratio: 4,
             block_topk: 2,
             budget: 16,
             rotary_dim: 16
           )}
        end
      end

      args = [
        deterministic_tensor({1, 4, 32}, :f32, 2701, 0.4),
        deterministic_tensor({1, 24, 32}, :f32, 2702, 0.4),
        deterministic_tensor({1, 24, 32}, :f32, 2703, 0.4),
        deterministic_tensor({1, 4, 2, 32}, :f32, 2704, 0.4),
        Nx.tensor(12, type: :s64, backend: Nx.BinaryBackend)
      ]

      [rk, rc, bc, qi, po] = args

      {ref_rc, ref_bc} =
        Attention.key_compress_append(rk, rc, bc, po, compress_ratio: 4, rotary_dim: 16)

      ref_sel =
        Attention.block_sparse_select(qi, nil, ref_bc, po,
          compress_ratio: 4,
          block_topk: 2,
          budget: 16,
          rotary_dim: 16
        )

      {c_rc, c_bc, c_sel} =
        Nx.Defn.jit_apply(&DefnCompressedKeyProbe.step/5, args,
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert_allclose(c_rc, ref_rc, {:f, 32})
      assert_allclose(c_bc, ref_bc, {:f, 32})
      assert tensor_to_raw_u32_list(c_sel) == tensor_to_raw_u32_list(ref_sel)

      if metal4_enabled?() do
        dyn_bs = fn qv, bcv, p ->
          Attention.block_sparse_select(qv, nil, bcv, p,
            compress_ratio: 4,
            block_topk: 8,
            budget: 32,
            rotary_dim: 0,
            q_norm: false
          )
        end

        c_bs =
          compile_m4(
            dyn_bs,
            [tpl({1, 1, 2, 64}, :bf16), DarkFlameMaster.dyn({1, :c, 64}, :bf16), tpl({}, :s64)],
            metal4_native: :auto
          )

        for {cap_c, pos_c} <- [{16, 11}, {64, 59}] do
          bs_args = [
            aperiodic_tensor({1, 1, 2, 64}, :bf16, 910 + cap_c, 0.6),
            aperiodic_tensor({1, cap_c, 64}, :bf16, 920 + cap_c, 0.6),
            s64(pos_c)
          ]

          i0 = GPU.metal4_bridge_info()
          got = apply(c_bs, gpu_list(bs_args))
          i1 = GPU.metal4_bridge_info()

          assert i1.dispatch_count > i0.dispatch_count and
                   Map.get(i1, :fallback_count, 0) == Map.get(i0, :fallback_count, 0)

          assert tensor_to_raw_u32_list(got) == tensor_to_raw_u32_list(apply(dyn_bs, bs_args))
        end

        dyn_t = fn rk_d, rc_d, bc_d, qi_d, p ->
          {rc_n, bc_n} =
            Attention.key_compress_append(rk_d, rc_d, bc_d, p, compress_ratio: 4, rotary_dim: 16)

          {rc_n, bc_n,
           Attention.block_sparse_select(qi_d, nil, bc_n, p,
             compress_ratio: 4,
             block_topk: 2,
             budget: 16,
             rotary_dim: 16
           )}
        end

        c_t =
          compile_m4(dyn_t, [
            DarkFlameMaster.dyn({1, :t, 32}, :bf16),
            tpl({1, 32, 32}, :bf16),
            tpl({1, 32, 32}, :bf16),
            DarkFlameMaster.dyn({1, :t, 2, 32}, :bf16),
            tpl({}, :s64)
          ])

        for seq_t <- [1, 4] do
          t_args = [
            deterministic_tensor({1, seq_t, 32}, :bf16, 820 + seq_t, 0.4),
            deterministic_tensor({1, 32, 32}, :bf16, 821 + seq_t, 0.4),
            deterministic_tensor({1, 32, 32}, :bf16, 822 + seq_t, 0.4),
            deterministic_tensor({1, seq_t, 2, 32}, :bf16, 823 + seq_t, 0.4),
            s64(20)
          ]

          {rc_g, bc_g, sel_g} = apply(c_t, gpu_list(t_args))
          {rc_r, bc_r, sel_r} = apply(dyn_t, t_args)
          assert max_abs_diff(rc_g, rc_r) == 0.0
          assert_allclose(bc_g, bc_r, {:bf, 16})
          assert tensor_to_raw_u32_list(sel_g) == tensor_to_raw_u32_list(sel_r)
        end
      end
    end
  end
end
