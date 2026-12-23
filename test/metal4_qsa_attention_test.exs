defmodule DarkFlameMaster.Metal4QsaAttentionTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.{Attention, Backend, Donation, Dynamic, GPU, Metal4Plan}

  defp metal4_enabled? do
    if System.get_env("DFM_REQUIRE_METAL4") == "1" do
      {:ok, _} = DarkFlameMaster.GPU.context()
      info = DarkFlameMaster.GPU.metal4_bridge_info()
      assert info.compiled == true and info.available == true and info.enabled == true
      assert info.context_ready == true
      true
    else
      Metal4Plan.bridge_enabled?()
    end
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

  defp plan_kernel_ids(
         <<_magic::unsigned-little-32, _abi::unsigned-little-32, ncmd::unsigned-little-32,
           _flags::unsigned-little-32, _scr::unsigned-little-64, rest::binary>>
       ) do
    for idx <- 0..(ncmd - 1)//1 do
      <<kid::unsigned-little-16, _::binary>> = binary_part(rest, idx * 504, 504)
      kid
    end
  end

  defp compile_plan_kids(fun, templates) do
    {graph, _schema} = Dynamic.build_graph(fun, templates, device: :gpu)
    {:ok, plan} = Metal4Plan.compile(graph, staged_w4_ok: true, prefill_nax_ok: true)
    {:ok, bin, _scr} = Metal4Plan.encode(plan, {})
    {plan_kernel_ids(bin), graph}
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

  describe "Attention.qkv_post_ex/6 and Attention.flash_gqa/6 lowering, validation, and CPU fallback" do
    test "validates arguments and lowers to expected Metal 4 kernel IDs with strict KV donation" do
      # QKV_POST_EX lowering (merged packed projection, interleaved gate, Q/K norm, partial RoPE)
      b = 1
      t = 2
      h_q = 4
      h_kv = 2
      d = 64
      cap = 16
      proj_dim = h_q * 2 * d + h_kv * d + h_kv * d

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
        Nx.template({b, t, proj_dim}, :bf16),
        Nx.donatable(Nx.template({b, h_kv, cap, d}, :bf16)),
        Nx.donatable(Nx.template({b, h_kv, cap, d}, :bf16)),
        Nx.template({d}, :bf16),
        Nx.template({d}, :bf16),
        Nx.template({}, :s64)
      ]

      {qkv_kids, qkv_graph} = compile_plan_kids(qkv_fun, qkv_tmpls)
      # Two SKIP_IF_SAME_BUF COPY_BYTES (69) + QKV_POST_EX_BF16 (158)
      assert qkv_kids == [69, 69, 158]

      # Outputs: {q_out, gate_out, k_cache_out, v_cache_out}; k_cache_out donates slot 1, v_cache_out donates slot 2
      assert Donation.plan(qkv_graph) == [-1, -1, 1, 2]

      # FLASH_DECODE_GQA lowering: decode S_q=1, C=256 -> split (161) + combine (164)
      dec_fun = fn q, kc, vc, pos, g ->
        Attention.flash_gqa(q, kc, vc, pos, nil, gate: g)
      end

      {dec_kids, _} =
        compile_plan_kids(dec_fun, [
          Nx.template({1, 16, 1, 256}, :bf16),
          Nx.template({1, 2, 256, 256}, :bf16),
          Nx.template({1, 2, 256, 256}, :bf16),
          Nx.template({}, :s64),
          Nx.template({1, 16, 1, 256}, :bf16)
        ])

      assert dec_kids == [161, 164]

      # FLASH_PREFILL_D256 lowering: dense S_q=32 -> 167; sparse S_q=32 -> 167
      {pf_dense_kids, _} =
        compile_plan_kids(dec_fun, [
          Nx.template({1, 16, 32, 256}, :bf16),
          Nx.template({1, 2, 128, 256}, :bf16),
          Nx.template({1, 2, 128, 256}, :bf16),
          Nx.template({}, :s64),
          Nx.template({1, 16, 32, 256}, :bf16)
        ])

      assert pf_dense_kids == [167]

      sparse_pf_fun = fn q, kc, vc, pos, sel ->
        Attention.flash_gqa(q, kc, vc, pos, sel)
      end

      {pf_sparse_kids, _} =
        compile_plan_kids(sparse_pf_fun, [
          Nx.template({1, 16, 32, 256}, :f16),
          Nx.template({1, 2, 128, 256}, :f16),
          Nx.template({1, 2, 128, 256}, :f16),
          Nx.template({}, :s64),
          Nx.template({1, 32, 64}, :u32)
        ])

      assert pf_sparse_kids == [168]

      # Standard :flash_attention stage at D=256 (bf16, S_q=32) lowers to FLASH_PREFILL_D256_BF16 (167)
      std_fa_fun = fn q, k, v ->
        scale = Nx.tensor(:math.pow(256.0, -0.5), type: :bf16)
        scores = Nx.dot(q, [3], [0, 1], k, [3], [0, 1]) |> Nx.multiply(scale)
        row_i = Nx.iota({1, 1, 32, 1}, axis: 2, type: :s64)
        col_i = Nx.iota({1, 1, 1, 32}, axis: 3, type: :s64)
        causal_mask = Nx.broadcast(Nx.less_equal(col_i, row_i), {1, 4, 32, 32})
        neg_inf = Nx.Constants.neg_infinity(:bf16) |> Nx.broadcast({1, 4, 32, 32})
        masked = Nx.select(causal_mask, scores, neg_inf)
        m = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
        e = Nx.exp(Nx.subtract(masked, m))
        p = Nx.divide(e, Nx.sum(e, axes: [-1], keep_axes: true))
        Nx.dot(p, [3], [0, 1], v, [2], [0, 1])
      end

      {std_fa_graph, _} =
        Dynamic.build_graph(
          std_fa_fun,
          [
            Nx.template({1, 4, 32, 256}, :bf16),
            Nx.template({1, 4, 32, 256}, :bf16),
            Nx.template({1, 4, 32, 256}, :bf16)
          ],
          device: :cpu
        )

      {:ok, std_fa_plan} =
        Metal4Plan.compile(std_fa_graph, staged_w4_ok: true, prefill_nax_ok: true)

      {:ok, std_fa_bin, _} = Metal4Plan.encode(std_fa_plan, {})
      assert 167 in plan_kernel_ids(std_fa_bin)

      # Invalid options raise ArgumentError
      assert_raise ArgumentError, ~r/rotary_dim/, fn ->
        Attention.qkv_post_ex(
          deterministic_tensor({1, 1, 64}, :f32, 1),
          deterministic_tensor({1, 1, 64}, :f32, 2),
          deterministic_tensor({1, 1, 64}, :f32, 3),
          deterministic_tensor({1, 1, 8, 64}, :f32, 4),
          deterministic_tensor({1, 1, 8, 64}, :f32, 5),
          num_heads: 1,
          rotary_dim: 31
        )
      end

      assert_raise ArgumentError, ~r/cannot specify both/, fn ->
        Attention.flash_gqa(
          deterministic_tensor({1, 4, 1, 64}, :f32, 1),
          deterministic_tensor({1, 2, 8, 64}, :f32, 2),
          deterministic_tensor({1, 2, 8, 64}, :f32, 3),
          0,
          Nx.tensor([[[0, 1]]], type: :u32, backend: Nx.BinaryBackend),
          mask: Nx.broadcast(Nx.tensor(1, type: :u8, backend: Nx.BinaryBackend), {8})
        )
      end

      # Out-of-capacity static integer :pos raises ArgumentError in BOTH eager and static compile/3
      p_oob = deterministic_tensor({1, 2, 1, 32}, :f32, 11)
      kc_oob = deterministic_tensor({1, 1, 4, 32}, :f32, 12)
      vc_oob = deterministic_tensor({1, 1, 4, 32}, :f32, 13)

      oob_qkv_fn = fn p, kc, vc ->
        Attention.qkv_post_ex(p, p, p, kc, vc,
          num_heads: 1,
          pos: 3,
          q_norm: false,
          k_norm: false
        )
      end

      assert_raise ArgumentError, ~r/:pos must be an integer in 0\.\.2/, fn ->
        oob_qkv_fn.(p_oob, kc_oob, vc_oob)
      end

      assert_raise ArgumentError, ~r/:pos must be an integer in 0\.\.2/, fn ->
        DarkFlameMaster.compile(
          oob_qkv_fn,
          Enum.map([p_oob, kc_oob, vc_oob], &Nx.to_template/1),
          device: :gpu
        )
      end

      assert_raise ArgumentError, ~r/:pos must be an integer in 0\.\.2/, fn ->
        DarkFlameMaster.compile(
          oob_qkv_fn,
          Enum.map([p_oob, kc_oob, vc_oob], &Nx.to_template/1),
          device: :cpu
        )
      end

      # Dynamic FLASH_DECODE_GQA capacity > INT32_MAX or sparse sel_len > INT32_MAX returns :unsupported
      over_i32 = 2_147_483_648

      {fg_cap_g, _} =
        Dynamic.build_graph(
          fn q, k, v -> Attention.flash_gqa(q, k, v, nil, nil, causal: false) end,
          [
            Nx.template({1, 2, 1, 64}, :bf16),
            DarkFlameMaster.dyn({1, 1, :cap, 64}, :bf16),
            DarkFlameMaster.dyn({1, 1, :cap, 64}, :bf16)
          ],
          device: :gpu
        )

      {:ok, fg_cap_plan} = Metal4Plan.compile(fg_cap_g)
      assert :unsupported == Metal4Plan.encode(fg_cap_plan, {over_i32})

      {fg_sel_g, _} =
        Dynamic.build_graph(
          fn q, k, v, si -> Attention.flash_gqa(q, k, v, nil, si, causal: false) end,
          [
            Nx.template({1, 2, 1, 64}, :bf16),
            Nx.template({1, 1, 32, 64}, :bf16),
            Nx.template({1, 1, 32, 64}, :bf16),
            DarkFlameMaster.dyn({1, 1, :sel}, :u32)
          ],
          device: :gpu
        )

      {:ok, fg_sel_plan} = Metal4Plan.compile(fg_sel_g)
      assert :unsupported == Metal4Plan.encode(fg_sel_plan, {over_i32})
    end

    test "pure-Nx fallback matches compiled CPU backend for qkv_post_ex and flash_gqa (dense + sparse)" do
      b = 1
      t = 3
      h_q = 4
      h_kv = 2
      d = 64
      cap = 12
      proj_dim = h_q * 2 * d + h_kv * d + h_kv * d

      proj = deterministic_tensor({b, t, proj_dim}, :f32, 101)
      kc = deterministic_tensor({b, h_kv, cap, d}, :f32, 102)
      vc = deterministic_tensor({b, h_kv, cap, d}, :f32, 103)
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

      cpu_qkv =
        DarkFlameMaster.compile(
          qkv_fun,
          Enum.map([proj, kc, vc, qg, kg, pos], &Nx.to_template/1),
          device: :cpu
        )

      {q_cpu, g_cpu, kc_cpu, vc_cpu} = cpu_qkv.(proj, kc, vc, qg, kg, pos)
      assert max_abs_diff(q_cpu, q_bin) <= 1.0e-5
      assert max_abs_diff(g_cpu, g_bin) <= 1.0e-5
      assert max_abs_diff(kc_cpu, kc_bin) <= 1.0e-5
      assert max_abs_diff(vc_cpu, vc_bin) <= 1.0e-5

      # Sparse flash_gqa with valid indices, 0xFFFFFFFF sentinel, and OOB index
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

      attn_fun = fn q_t, k_t, v_t, po, s_t, gt ->
        Attention.flash_gqa(q_t, k_t, v_t, po, s_t, gate: gt)
      end

      out_bin = attn_fun.(q_bin, kc_bin, vc_bin, pos, sel, g_bin)

      cpu_attn =
        DarkFlameMaster.compile(
          attn_fun,
          Enum.map([q_bin, kc_bin, vc_bin, pos, sel, g_bin], &Nx.to_template/1),
          device: :cpu
        )

      out_cpu = cpu_attn.(q_bin, kc_bin, vc_bin, pos, sel, g_bin)
      assert max_abs_diff(out_cpu, out_bin) <= 1.0e-5
      # Query row 2 had all invalid/OOB sparse indices -> exact 0.0 output
      row2 = out_cpu |> Nx.slice([0, 0, 2, 0], [1, h_q, 1, d]) |> to_host_f32()
      assert Enum.all?(row2, &(&1 == 0.0))
    end

    test "flash_gqa fallback masks excluded NaN V entries in dense and sparse modes" do
      nan_f32 = Nx.Constants.nan(:f32, backend: Nx.BinaryBackend)
      q = Nx.broadcast(Nx.tensor(1.0, type: :f32, backend: Nx.BinaryBackend), {1, 2, 2, 4})
      k = Nx.broadcast(Nx.tensor(0.5, type: :f32, backend: Nx.BinaryBackend), {1, 1, 4, 4})

      v_valid = Nx.broadcast(Nx.tensor(2.0, type: :f32, backend: Nx.BinaryBackend), {1, 1, 2, 4})
      v_nan = Nx.broadcast(nan_f32, {1, 1, 2, 4})
      v = Nx.concatenate([v_valid, v_nan], axis: 2)

      # Dense with mask hiding NaN rows [2, 3]
      mask = Nx.tensor([1, 1, 0, 0], type: :u8, backend: Nx.BinaryBackend)
      out_dense = Attention.flash_gqa(q, k, v, nil, nil, causal: false, mask: mask)
      assert Enum.all?(to_host_f32(out_dense), &(is_float(&1) and abs(&1 - 2.0) < 1.0e-5))

      # Dense all-masked with zero_on_empty: true and all-NaN V
      v_all_nan = Nx.broadcast(nan_f32, {1, 1, 4, 4})
      mask_zero = Nx.tensor([0, 0, 0, 0], type: :u8, backend: Nx.BinaryBackend)
      out_empty = Attention.flash_gqa(q, k, v_all_nan, nil, nil, causal: false, mask: mask_zero)
      assert Enum.all?(to_host_f32(out_empty), &(&1 == 0.0))

      # Sparse selecting valid row 0 and sentinel/OOB rows (V has NaN at rows 2, 3)
      sel =
        Nx.tensor([[[0, 0xFFFFFFFF], [0xFFFFFFFF, 99]]], type: :u32, backend: Nx.BinaryBackend)

      out_sparse = Attention.flash_gqa(q, k, v, nil, sel, causal: false)
      r0 = out_sparse |> Nx.slice([0, 0, 0, 0], [1, 2, 1, 4]) |> to_host_f32()
      r1 = out_sparse |> Nx.slice([0, 0, 1, 0], [1, 2, 1, 4]) |> to_host_f32()
      assert Enum.all?(r0, &(is_float(&1) and abs(&1 - 2.0) < 1.0e-5))
      assert Enum.all?(r1, &(&1 == 0.0))

      # Sparse causal explicitly referencing excluded future NaN rows [2, 3] in K and V
      # while valid rows [0, 1] carry distinct finite values [2.0, -3.5]
      k_nan_fut =
        Nx.concatenate(
          [
            Nx.broadcast(Nx.tensor(0.5, type: :f32, backend: Nx.BinaryBackend), {1, 1, 2, 4}),
            Nx.broadcast(nan_f32, {1, 1, 2, 4})
          ],
          axis: 2
        )

      v_distinct_nan =
        Nx.concatenate(
          [
            Nx.broadcast(Nx.tensor(2.0, type: :f32, backend: Nx.BinaryBackend), {1, 1, 1, 4}),
            Nx.broadcast(Nx.tensor(-3.5, type: :f32, backend: Nx.BinaryBackend), {1, 1, 1, 4}),
            v_nan
          ],
          axis: 2
        )

      sel_fut_nan = Nx.tensor([[[0, 2], [2, 3]]], type: :u32, backend: Nx.BinaryBackend)
      pos_causal = Nx.tensor(0, type: :s64, backend: Nx.BinaryBackend)

      out_sp_causal =
        Attention.flash_gqa(q, k_nan_fut, v_distinct_nan, pos_causal, sel_fut_nan, causal: true)

      rc0 = out_sp_causal |> Nx.slice([0, 0, 0, 0], [1, 2, 1, 4]) |> to_host_f32()
      rc1 = out_sp_causal |> Nx.slice([0, 0, 1, 0], [1, 2, 1, 4]) |> to_host_f32()
      assert Enum.all?(rc0, &(is_float(&1) and abs(&1 - 2.0) < 1.0e-5))
      assert Enum.all?(rc1, &(&1 == 0.0))
    end
  end

  describe "Metal 4 GPU QKV_POST_EX parity, per-channel impulse, and KV cache donation" do
    @tag :gpu
    test "per-channel impulse (0,31,32,63,64,255,256,511) verifies partial RoPE, norm, and interleaved gate" do
      if metal4_enabled?() do
        b = 1
        t = 1
        h_q = 16
        h_kv = 2
        d = 256
        rotary_dim = 64
        cap = 32
        pos_val = 17
        q_hs = 2 * d
        proj_dim = h_q * q_hs + h_kv * d + h_kv * d

        # Place distinct non-zero impulses at exact boundary channels for head 0 q/gate and k/v
        # plus structured background across all channels so RMSNorm inv_rms is well-conditioned.
        base_vals =
          for i <- 0..(proj_dim - 1) do
            base = (rem(i * 97 + 13, 211) - 105) / 1000.0
            base
          end

        impulses = %{
          0 => 3.5,
          31 => -2.25,
          32 => 1.75,
          63 => -3.0,
          64 => 4.25,
          255 => -2.75,
          256 => 5.0,
          511 => -4.5
        }

        k0_off = h_q * q_hs
        v0_off = k0_off + h_kv * d

        proj_vals =
          base_vals
          |> Enum.with_index()
          |> Enum.map(fn {v, idx} ->
            cond do
              Map.has_key?(impulses, idx) ->
                Map.fetch!(impulses, idx)

              idx >= k0_off and idx < k0_off + d and Map.has_key?(impulses, idx - k0_off) ->
                Map.fetch!(impulses, idx - k0_off) * 0.75

              idx >= v0_off and idx < v0_off + d and Map.has_key?(impulses, idx - v0_off) ->
                Map.fetch!(impulses, idx - v0_off) * -0.5

              true ->
                v
            end
          end)

        proj =
          Nx.tensor(proj_vals, type: :f32, backend: Nx.BinaryBackend)
          |> Nx.reshape({b, t, proj_dim})
          |> Nx.as_type(:bf16)

        kc = deterministic_tensor({b, h_kv, cap, d}, :bf16, 201, 0.25)
        vc = deterministic_tensor({b, h_kv, cap, d}, :bf16, 202, 0.25)
        qg = deterministic_tensor({d}, :bf16, 203, 1.2)
        kg = deterministic_tensor({d}, :bf16, 204, 1.2)
        pos_t = Nx.tensor(pos_val, type: :s64, backend: Nx.BinaryBackend)

        fun = fn p, k_in, v_in, q_g, k_g, po ->
          Attention.qkv_post_ex(p, p, p, k_in, v_in,
            num_heads: h_q,
            rotary_dim: rotary_dim,
            rope_theta: 1.0e7,
            traditional: false,
            pos: po,
            q_gamma: q_g,
            k_gamma: k_g,
            eps: 1.0e-6,
            cast_before_gamma: true,
            interleaved_gate: true,
            q_off: 0,
            k_off: k0_off,
            v_off: v0_off
          )
        end

        {q_ref, g_ref, kc_ref, vc_ref} = fun.(proj, kc, vc, qg, kg, pos_t)

        gpu_fn =
          DarkFlameMaster.compile(
            fun,
            Enum.map([proj, kc, vc, qg, kg, pos_t], &Nx.to_template/1),
            device: :gpu
          )

        # 1) Refused donation: keep extra reference to kc/vc on GPU (or pass fresh copies)
        {q_gpu, g_gpu, kc_gpu, vc_gpu} =
          gpu_fn.(to_gpu(proj), to_gpu(kc), to_gpu(vc), to_gpu(qg), to_gpu(kg), to_gpu(pos_t))

        assert_allclose(q_gpu, q_ref, {:bf, 16}, {2.0e-2, 2.0e-2})
        assert max_abs_diff(g_gpu, g_ref) == 0.0
        assert_allclose(kc_gpu, kc_ref, {:bf, 16}, {2.0e-2, 2.0e-2})
        assert max_abs_diff(vc_gpu, vc_ref) == 0.0

        # Verify untouched KV cache slots are bit-identical
        kc_before_slot0 = kc |> Nx.slice([0, 0, 0, 0], [1, h_kv, pos_val, d])

        kc_after_slot0 =
          kc_gpu
          |> Nx.backend_copy(Nx.BinaryBackend)
          |> Nx.slice([0, 0, 0, 0], [1, h_kv, pos_val, d])

        assert max_abs_diff(kc_after_slot0, kc_before_slot0) == 0.0

        # Verify pass-through channels [64..255] are NOT rotated (equal to normed-only q)
        q_h0 =
          q_gpu
          |> Nx.backend_copy(Nx.BinaryBackend)
          |> Nx.slice([0, 0, 0, 0], [1, 1, 1, d])
          |> to_host_f32()

        q_ref_h0 = q_ref |> Nx.slice([0, 0, 0, 0], [1, 1, 1, d]) |> to_host_f32()
        # Check boundary channels 0, 31, 32, 63 (rotated) and 64, 255 (unrotated pass-through)
        for ch <- [0, 31, 32, 63, 64, 255] do
          gv = Enum.at(q_h0, ch)
          rv = Enum.at(q_ref_h0, ch)
          limit = 0.02 + 0.02 * abs(rv)

          assert abs(gv - rv) <= limit,
                 "channel #{ch} mismatch: #{gv} vs #{rv} (limit=#{limit})"
        end

        # Verify gate head 0 channels 0 (orig 256) and 255 (orig 511) are exact
        g_h0 =
          g_gpu
          |> Nx.backend_copy(Nx.BinaryBackend)
          |> Nx.slice([0, 0, 0, 0], [1, 1, 1, d])
          |> to_host_f32()

        assert Enum.at(g_h0, 0) == 5.0
        assert Enum.at(g_h0, 255) == -4.5

        # Live MLX cross-check when DFM_MLX_PYTHON is set
        if mlx_python() != nil do
          script = """
          import sys, struct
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

          inp = read_kv(sys.argv[1])
          proj = mx.array(memoryview(inp['proj']).cast('f')).reshape(1, 1, -1).astype(mx.bfloat16)
          qg = mx.array(memoryview(inp['qg']).cast('f')).astype(mx.bfloat16)
          kg = mx.array(memoryview(inp['kg']).cast('f')).astype(mx.bfloat16)
          H_q, H_kv, D, rot, pos_val = 16, 2, 256, 64, 17
          q_gate = proj[:, :, :H_q * 2 * D].reshape(1, 1, H_q, 2 * D)
          q_raw, gate = mx.split(q_gate, 2, axis=-1)
          k_raw = proj[:, :, H_q * 2 * D : H_q * 2 * D + H_kv * D].reshape(1, 1, H_kv, D)
          v_raw = proj[:, :, H_q * 2 * D + H_kv * D :].reshape(1, 1, H_kv, D)
          q_n = mx.fast.rms_norm(q_raw, qg, 1e-6).transpose(0, 2, 1, 3)
          k_n = mx.fast.rms_norm(k_raw, kg, 1e-6).transpose(0, 2, 1, 3)
          rope = nn.RoPE(rot, traditional=False, base=1e7)
          q_r = rope(q_n, offset=pos_val)
          k_r = rope(k_n, offset=pos_val)
          g_out = gate.transpose(0, 2, 1, 3)
          mx.eval(q_r, k_r, g_out)
          write_kv(sys.argv[2], {
              'q': bytes(memoryview(q_r.astype(mx.float32))),
              'k': bytes(memoryview(k_r.astype(mx.float32))),
              'g': bytes(memoryview(g_out.astype(mx.float32)))
          })
          """

          res =
            run_mlx_python!(script, %{
              proj: tensor_to_raw_f32_bin(proj),
              qg: tensor_to_raw_f32_bin(qg),
              kg: tensor_to_raw_f32_bin(kg)
            })

          q_mlx = raw_f32_bin_to_tensor(res.q, {1, h_q, 1, d}, :bf16)
          k_mlx = raw_f32_bin_to_tensor(res.k, {1, h_kv, 1, d}, :bf16)
          g_mlx = raw_f32_bin_to_tensor(res.g, {1, h_q, 1, d}, :bf16)

          k_gpu_slice =
            kc_gpu
            |> Nx.backend_copy(Nx.BinaryBackend)
            |> Nx.slice([0, 0, pos_val, 0], [1, h_kv, 1, d])

          assert_allclose(q_gpu, q_mlx, {:bf, 16}, {2.0e-2, 2.0e-2})
          assert_allclose(k_gpu_slice, k_mlx, {:bf, 16}, {2.0e-2, 2.0e-2})
          assert max_abs_diff(g_gpu, g_mlx) == 0.0
        end
      end
    end

    @tag :gpu
    test "handles separate projections, bshd layout, traditional RoPE, f16/f32, and donated vs refused cache" do
      if metal4_enabled?() do
        for {dtype, traditional?, q_layout, kv_layout} <- [
              {{:f, 16}, true, :bshd, :bshd},
              {{:f, 32}, false, :bhsd, :bhsd}
            ] do
          b = 2
          t = 4
          h_q = 4
          h_kv = 2
          d = 96
          cap = 16
          q_in = deterministic_tensor({b, t, h_q, d}, dtype, 301)
          k_in = deterministic_tensor({b, t, h_kv, d}, dtype, 302)
          v_in = deterministic_tensor({b, t, h_kv, d}, dtype, 303)
          kc_shape = if kv_layout == :bshd, do: {b, cap, h_kv, d}, else: {b, h_kv, cap, d}
          kc = deterministic_tensor(kc_shape, dtype, 304)
          vc = deterministic_tensor(kc_shape, dtype, 305)
          qg = deterministic_tensor({d}, dtype, 306, 1.0)
          pos = Nx.tensor(5, type: :s32, backend: Nx.BinaryBackend)

          fun = fn qi, ki, vi, k_c, v_c, q_g, po ->
            Attention.qkv_post_ex(qi, ki, vi, k_c, v_c,
              rotary_dim: 48,
              rope_theta: 100_000.0,
              traditional: traditional?,
              pos: po,
              q_gamma: q_g,
              k_norm: true,
              q_layout: q_layout,
              kv_layout: kv_layout
            )
          end

          {q_ref, kc_ref, vc_ref} = fun.(q_in, k_in, v_in, kc, vc, qg, pos)

          gpu_fn =
            DarkFlameMaster.compile(
              fun,
              [
                Nx.to_template(q_in),
                Nx.to_template(k_in),
                Nx.to_template(v_in),
                Nx.donatable(Nx.to_template(kc)),
                Nx.donatable(Nx.to_template(vc)),
                Nx.to_template(qg),
                Nx.to_template(pos)
              ],
              device: :gpu
            )

          # Donated execution (unique GPU buffers -> 1 dispatch, 0 COPY_BYTES)
          info0 = GPU.metal4_bridge_info()

          {q_don, kc_don, vc_don} =
            gpu_fn.(
              to_gpu(q_in),
              to_gpu(k_in),
              to_gpu(v_in),
              Nx.donatable(to_gpu(kc)),
              Nx.donatable(to_gpu(vc)),
              to_gpu(qg),
              to_gpu(pos)
            )

          info1 = GPU.metal4_bridge_info()
          assert info1.dispatch_count - info0.dispatch_count == 1
          assert_allclose(q_don, q_ref, dtype)
          assert_allclose(kc_don, kc_ref, dtype)
          assert max_abs_diff(vc_don, vc_ref) == 0.0

          # Refused donation via live alias -> 3 dispatches (2 COPY_BYTES + QKV_POST_EX), originals untouched
          kc_shared = to_gpu(kc)
          vc_shared = to_gpu(vc)
          kc_alias = Nx.reshape(kc_shared, {1, Nx.size(kc)})
          vc_alias = Nx.reshape(vc_shared, {1, Nx.size(vc)})
          info2 = GPU.metal4_bridge_info()

          {q_refused, kc_refused, vc_refused} =
            gpu_fn.(
              to_gpu(q_in),
              to_gpu(k_in),
              to_gpu(v_in),
              Nx.donatable(kc_shared),
              Nx.donatable(vc_shared),
              to_gpu(qg),
              to_gpu(pos)
            )

          info3 = GPU.metal4_bridge_info()
          assert info3.dispatch_count - info2.dispatch_count == 3
          assert_allclose(q_refused, q_ref, dtype)
          assert_allclose(kc_refused, kc_ref, dtype)
          assert max_abs_diff(vc_refused, vc_ref) == 0.0
          assert max_abs_diff(kc_alias, kc) == 0.0
          assert max_abs_diff(vc_alias, vc) == 0.0
        end
      end
    end
  end

  describe "Metal 4 GPU FLASH_DECODE_GQA and FLASH_PREFILL_D256 parity and safety" do
    @tag :gpu
    test "dense causal decode (T=1) and prefill (T=16, 128, 512) at H_q=16, H_kv=2, D=256 in bf16 & f16" do
      if metal4_enabled?() do
        h_q = 16
        h_kv = 2
        d = 256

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
          q = deterministic_tensor({1, h_q, s_q, d}, dtype, 400 + s_q, 0.65)
          kc = deterministic_tensor({1, h_kv, cap, d}, dtype, 410 + s_q, 0.65)
          vc_base = deterministic_tensor({1, h_kv, cap, d}, dtype, 420 + s_q, 0.65)

          # Add strong +3.0 signal on causally-future V rows (>= pos_val + s_q) so leaking
          # future keys or running non-causal over all-cap keys exceeds BF16 tol by >10x.
          future_start = pos_val + s_q

          vc =
            if future_start < cap do
              fut_len = cap - future_start

              Nx.put_slice(
                vc_base,
                [0, 0, future_start, 0],
                Nx.add(
                  Nx.slice(vc_base, [0, 0, future_start, 0], [1, h_kv, fut_len, d]),
                  Nx.tensor(3.0, type: dtype, backend: Nx.BinaryBackend)
                )
              )
            else
              vc_base
            end

          pos_t = Nx.tensor(pos_val, type: :s64, backend: Nx.BinaryBackend)

          {out_ref, out_gpu} =
            if with_gate? do
              gate = deterministic_tensor({1, h_q, s_q, d}, dtype, 430 + s_q, 1.5)

              fun = fn qt, kt, vt, pt, gt ->
                Attention.flash_gqa(qt, kt, vt, pt, nil, gate: gt)
              end

              gpu_fn =
                DarkFlameMaster.compile(
                  fun,
                  Enum.map([q, kc, vc, pos_t, gate], &Nx.to_template/1),
                  device: :gpu,
                  metal4_native: true
                )

              res_gpu = gpu_fn.(to_gpu(q), to_gpu(kc), to_gpu(vc), to_gpu(pos_t), to_gpu(gate))

              res_ref =
                if s_q >= 64 do
                  cpu_fn =
                    DarkFlameMaster.compile(
                      fun,
                      Enum.map([q, kc, vc, pos_t, gate], &Nx.to_template/1),
                      device: :cpu
                    )

                  cpu_fn.(q, kc, vc, pos_t, gate)
                else
                  fun.(q, kc, vc, pos_t, gate)
                end

              {res_ref, res_gpu}
            else
              fun = fn qt, kt, vt, pt ->
                Attention.flash_gqa(qt, kt, vt, pt, nil)
              end

              gpu_fn =
                DarkFlameMaster.compile(
                  fun,
                  Enum.map([q, kc, vc, pos_t], &Nx.to_template/1),
                  device: :gpu,
                  metal4_native: true
                )

              res_gpu = gpu_fn.(to_gpu(q), to_gpu(kc), to_gpu(vc), to_gpu(pos_t))

              res_ref =
                if s_q >= 64 do
                  cpu_fn =
                    DarkFlameMaster.compile(
                      fun,
                      Enum.map([q, kc, vc, pos_t], &Nx.to_template/1),
                      device: :cpu
                    )

                  cpu_fn.(q, kc, vc, pos_t)
                else
                  fun.(q, kc, vc, pos_t)
                end

              {res_ref, res_gpu}
            end

          tol = if dtype == {:bf, 16}, do: {2.5e-2, 2.5e-2}, else: {1.0e-2, 1.0e-2}
          assert_allclose(out_gpu, out_ref, dtype, tol)

          if dtype == {:bf, 16} and s_q == 1 and pos_val == 127 do
            gate_nc = deterministic_tensor({1, h_q, s_q, d}, dtype, 430 + s_q, 1.5)
            noncausal_ref = Attention.flash_gqa(q, kc, vc, nil, nil, causal: false, gate: gate_nc)
            assert max_abs_diff(out_ref, noncausal_ref) > elem(tol, 0) * 10.0
          end
        end

        assert Map.get(Metal4Plan.bridge_info(), :fallback_count, 0) == fb0
      end
    end

    @tag :gpu
    test "sparse decode & prefill guard 0xFFFFFFFF, adversarial OOB, and all-invalid rows safely" do
      if metal4_enabled?() do
        h_q = 16
        h_kv = 2
        d = 256
        cap = 160

        for {dtype, s_q, pos_val, m_sel} <- [
              {{:bf, 16}, 1, 140, 144},
              {{:f, 16}, 1, 10, 144},
              {{:bf, 16}, 16, 100, 96},
              {{:f, 16}, 128, 32, 64}
            ] do
          q = deterministic_tensor({1, h_q, s_q, d}, dtype, 500 + s_q, 0.6)
          kc_fin = deterministic_tensor({1, h_kv, cap, d}, dtype, 510 + s_q, 0.6)
          vc_fin = deterministic_tensor({1, h_kv, cap, d}, dtype, 520 + s_q, 0.6)
          gate = deterministic_tensor({1, h_q, s_q, d}, dtype, 530 + s_q, 1.2)
          pos_t = Nx.tensor(pos_val, type: :s64, backend: Nx.BinaryBackend)

          # Poison causally-excluded future rows (>= pos_val + s_q) with real NaN in K and V
          # while keeping every visible row finite and distinct, so any leak of future sparse
          # indices (e.g. vis + 5 = 146) immediately produces NaN instead of hiding under tol.
          fut_start = pos_val + s_q
          nan_val = Nx.Constants.nan(dtype, backend: Nx.BinaryBackend)

          {kc, vc} =
            if fut_start < cap do
              nan_rows = Nx.broadcast(nan_val, {1, h_kv, cap - fut_start, d})
              {Nx.put_slice(kc_fin, [0, 0, fut_start, 0], nan_rows),
               Nx.put_slice(vc_fin, [0, 0, fut_start, 0], nan_rows)}
            else
              {kc_fin, vc_fin}
            end

          # Build adversarial sel_idx containing valid positions, 0xFFFFFFFF sentinels,
          # future causal violations (>= pos_val + sq + 1), OOB (>= cap), 0x80000000,
          # and an all-invalid query row when s_q > 1!
          sel_vals =
            for sq <- 0..(s_q - 1), j <- 0..(m_sel - 1) do
              vis = min(pos_val + sq + 1, cap)

              cond do
                s_q > 1 and sq == s_q - 1 ->
                  # Entire row invalid: mixes 0xFFFFFFFF, cap, cap+999, 0x80000000
                  case rem(j, 4) do
                    0 -> 0xFFFFFFFF
                    1 -> cap
                    2 -> cap + 999
                    3 -> 0x80000000
                  end

                rem(j, 7) == 0 ->
                  0xFFFFFFFF

                rem(j, 11) == 0 ->
                  cap + 123

                rem(j, 13) == 0 ->
                  min(vis + 5, cap + 5)

                true ->
                  rem(j * 3 + sq, max(vis, 1))
              end
            end

          sel =
            Nx.tensor(sel_vals, type: :u32, backend: Nx.BinaryBackend)
            |> Nx.reshape({1, s_q, m_sel})

          fun = fn qt, kt, vt, pt, st, gt ->
            Attention.flash_gqa(qt, kt, vt, pt, st, gate: gt)
          end

          gpu_fn =
            DarkFlameMaster.compile(
              fun,
              Enum.map([q, kc, vc, pos_t, sel, gate], &Nx.to_template/1),
              device: :gpu
            )

          out_gpu =
            gpu_fn.(to_gpu(q), to_gpu(kc), to_gpu(vc), to_gpu(pos_t), to_gpu(sel), to_gpu(gate))

          out_ref = fun.(q, kc, vc, pos_t, sel, gate)

          if fut_start < cap do
            # Confirm sel actually indexes at least one poisoned future NaN row (e.g. 146)
            assert Enum.any?(sel_vals, fn idx -> idx >= fut_start and idx < cap end)
          end

          assert Enum.all?(to_host_f32(out_gpu), &is_float/1)
          tol = if dtype == {:bf, 16}, do: {2.5e-2, 2.5e-2}, else: {1.0e-2, 1.0e-2}
          assert_allclose(out_gpu, out_ref, dtype, tol)

          if s_q > 1 do
            last_row =
              out_gpu
              |> Nx.backend_copy(Nx.BinaryBackend)
              |> Nx.slice([0, 0, s_q - 1, 0], [1, h_q, 1, d])
              |> to_host_f32()

            assert Enum.all?(last_row, &(&1 == 0.0))
          end
        end

        # Decode with ALL splits empty (every index 0xFFFFFFFF) -> zero-mass combine safety
        q1 = deterministic_tensor({1, h_q, 1, d}, :bf16, 590, 0.3)
        kc1 = deterministic_tensor({1, h_kv, 256, d}, :bf16, 591, 0.3)
        vc1 = deterministic_tensor({1, h_kv, 256, d}, :bf16, 592, 0.3)

        sel_empty =
          Nx.broadcast(Nx.tensor(0xFFFFFFFF, type: :u32, backend: Nx.BinaryBackend), {1, 1, 256})

        pos1 = Nx.tensor(200, type: :s64, backend: Nx.BinaryBackend)

        empty_fun = fn qt, kt, vt, pt, st -> Attention.flash_gqa(qt, kt, vt, pt, st) end

        gpu_empty =
          DarkFlameMaster.compile(
            empty_fun,
            Enum.map([q1, kc1, vc1, pos1, sel_empty], &Nx.to_template/1),
            device: :gpu
          )

        out_empty =
          gpu_empty.(to_gpu(q1), to_gpu(kc1), to_gpu(vc1), to_gpu(pos1), to_gpu(sel_empty))

        assert Enum.all?(to_host_f32(out_empty), &(&1 == 0.0))
      end
    end

    @tag :gpu
    test "covers G=16, D=64/128, f32 decode, bshd layout, non-causal mask, and standard D=256 prefill" do
      if metal4_enabled?() do
        # G=16 (H_q=16, H_kv=1), D=128, f32, bshd layout, KV validity mask
        q = deterministic_tensor({1, 2, 16, 128}, :f32, 601, 0.25)
        kc = deterministic_tensor({1, 160, 1, 128}, :f32, 602, 0.25)
        vc = deterministic_tensor({1, 160, 1, 128}, :f32, 603, 0.25)

        mask =
          Nx.tensor(
            for(i <- 0..159, do: if(rem(i, 3) == 0, do: 0, else: 1)),
            type: :u8,
            backend: Nx.BinaryBackend
          )

        fun = fn qt, kt, vt, mt ->
          Attention.flash_gqa(qt, kt, vt, nil, nil,
            causal: false,
            q_layout: :bshd,
            kv_layout: :bshd,
            mask: mt
          )
        end

        gpu_fn =
          DarkFlameMaster.compile(
            fun,
            Enum.map([q, kc, vc, mask], &Nx.to_template/1),
            device: :gpu
          )

        out_gpu = gpu_fn.(to_gpu(q), to_gpu(kc), to_gpu(vc), to_gpu(mask))
        out_ref = fun.(q, kc, vc, mask)
        assert_allclose(out_gpu, out_ref, {:f, 32})

        # Standard D=256 non-causal & shifted causal prefill via flash_gqa (S_q=32, C=64, bf16 & f16)
        for {dtype, causal?, pos_opt} <- [{{:bf, 16}, true, 32}, {{:f, 16}, false, nil}] do
          q256 = deterministic_tensor({1, 4, 32, 256}, dtype, 610, 0.25)
          k256 = deterministic_tensor({1, 2, 64, 256}, dtype, 611, 0.25)
          v256 = deterministic_tensor({1, 2, 64, 256}, dtype, 612, 0.25)

          pf_fun = fn qt, kt, vt ->
            Attention.flash_gqa(qt, kt, vt, pos_opt, nil, causal: causal?)
          end

          gpu_pf =
            DarkFlameMaster.compile(
              pf_fun,
              Enum.map([q256, k256, v256], &Nx.to_template/1),
              device: :gpu
            )

          out_pf_gpu = gpu_pf.(to_gpu(q256), to_gpu(k256), to_gpu(v256))
          out_pf_ref = pf_fun.(q256, k256, v256)
          assert_allclose(out_pf_gpu, out_pf_ref, dtype)
        end

        # Dynamic-shape :gpu compile of qkv_post_ex + flash_gqa (symbolic sequence length :t)
        dyn_h_q = 4
        dyn_h_kv = 2
        dyn_d = 64
        dyn_cap = 32
        dyn_proj_dim = dyn_h_q * dyn_d + dyn_h_kv * dyn_d + dyn_h_kv * dyn_d

        dyn_fun = fn p, kc_t, vc_t, po ->
          {q_o, kc_n, vc_n} =
            Attention.qkv_post_ex(p, p, p, kc_t, vc_t,
              num_heads: dyn_h_q,
              rotary_dim: 32,
              pos: po,
              q_off: 0,
              k_off: dyn_h_q * dyn_d,
              v_off: dyn_h_q * dyn_d + dyn_h_kv * dyn_d
            )

          {Attention.flash_gqa(q_o, kc_n, vc_n, po, nil, causal: true), kc_n, vc_n}
        end

        dyn_gpu =
          DarkFlameMaster.compile(
            dyn_fun,
            [
              DarkFlameMaster.dyn({1, :t, dyn_proj_dim}, :bf16),
              Nx.template({1, dyn_h_kv, dyn_cap, dyn_d}, :bf16),
              Nx.template({1, dyn_h_kv, dyn_cap, dyn_d}, :bf16),
              Nx.template({}, :s64)
            ],
            device: :gpu
          )

        for seq_t <- [1, 4] do
          p_in = deterministic_tensor({1, seq_t, dyn_proj_dim}, :bf16, 630 + seq_t, 0.3)
          kc_in = deterministic_tensor({1, dyn_h_kv, dyn_cap, dyn_d}, :bf16, 631 + seq_t, 0.3)
          vc_in = deterministic_tensor({1, dyn_h_kv, dyn_cap, dyn_d}, :bf16, 632 + seq_t, 0.3)
          po_in = Nx.tensor(seq_t, type: :s64, backend: Nx.BinaryBackend)

          {o_dyn_gpu, _, _} =
            dyn_gpu.(to_gpu(p_in), to_gpu(kc_in), to_gpu(vc_in), to_gpu(po_in))

          {o_dyn_ref, _, _} = dyn_fun.(p_in, kc_in, vc_in, po_in)
          assert_allclose(o_dyn_gpu, o_dyn_ref, {:bf, 16}, {2.5e-2, 2.5e-2})
        end

        # Dense FLASH_PREFILL_D256 must not poison output with NaN rows at k >= k_limit
        q_tail = deterministic_tensor({1, 2, 16, 256}, :bf16, 640, 0.25)
        k_head = deterministic_tensor({1, 1, 16, 256}, :bf16, 641, 0.25)
        v_head = deterministic_tensor({1, 1, 16, 256}, :bf16, 642, 0.25)
        nan_bf16 = Nx.Constants.nan(:bf16, backend: Nx.BinaryBackend)
        k_tail = Nx.concatenate([k_head, Nx.broadcast(nan_bf16, {1, 1, 48, 256})], axis: 2)
        v_tail = Nx.concatenate([v_head, Nx.broadcast(nan_bf16, {1, 1, 48, 256})], axis: 2)
        pos0 = Nx.tensor(0, type: :s64, backend: Nx.BinaryBackend)

        tail_fun = fn qt, kt, vt, po ->
          Attention.flash_gqa(qt, kt, vt, po, nil, causal: true)
        end

        gpu_tail =
          DarkFlameMaster.compile(
            tail_fun,
            Enum.map([q_tail, k_tail, v_tail, pos0], &Nx.to_template/1),
            device: :gpu
          )

        out_tail_gpu = gpu_tail.(to_gpu(q_tail), to_gpu(k_tail), to_gpu(v_tail), to_gpu(pos0))
        out_tail_ref = tail_fun.(q_tail, k_tail, v_tail, pos0)
        assert Enum.all?(to_host_f32(out_tail_gpu), &is_float/1)
        assert_allclose(out_tail_gpu, out_tail_ref, {:bf, 16})

        # FP16 FLASH_PREFILL_D256 preserves extreme tail softmax probability (score -17, V = 65504)
        q_f16 = Nx.broadcast(Nx.tensor(0.0, type: :f16, backend: Nx.BinaryBackend), {1, 2, 16, 256})
        q_f16 = Nx.put_slice(q_f16, [0, 0, 0, 0], Nx.broadcast(Nx.tensor(1.0, type: :f16, backend: Nx.BinaryBackend), {1, 2, 16, 1}))
        k_f16 = Nx.broadcast(Nx.tensor(0.0, type: :f16, backend: Nx.BinaryBackend), {1, 1, 32, 256})
        k_f16 =
          Nx.put_slice(
            k_f16,
            [0, 0, 1, 0],
            Nx.broadcast(Nx.tensor(-17.0, type: :f16, backend: Nx.BinaryBackend), {1, 1, 31, 1})
          )

        v_f16 = Nx.broadcast(Nx.tensor(0.0, type: :f16, backend: Nx.BinaryBackend), {1, 1, 32, 256})
        v_f16 =
          Nx.put_slice(
            v_f16,
            [0, 0, 1, 0],
            Nx.broadcast(Nx.tensor(65504.0, type: :f16, backend: Nx.BinaryBackend), {1, 1, 31, 1})
          )

        f16_tail_fun = fn qt, kt, vt ->
          Attention.flash_gqa(qt, kt, vt, nil, nil, causal: false, scale: 1.0)
        end

        gpu_f16_tail =
          DarkFlameMaster.compile(
            f16_tail_fun,
            Enum.map([q_f16, k_f16, v_f16], &Nx.to_template/1),
            device: :gpu
          )

        out_f16_gpu = gpu_f16_tail.(to_gpu(q_f16), to_gpu(k_f16), to_gpu(v_f16))
        out_f16_ref = f16_tail_fun.(q_f16, k_f16, v_f16)
        v0_gpu = out_f16_gpu |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.slice([0, 0, 0, 0], [1, 1, 1, 1]) |> to_host_f32() |> hd()
        v0_ref = out_f16_ref |> Nx.slice([0, 0, 0, 0], [1, 1, 1, 1]) |> to_host_f32() |> hd()
        assert v0_gpu > 0.05
        assert abs(v0_gpu - v0_ref) <= 5.0e-3
      end
    end

    @tag :gpu
    test "end-to-end qkv_post_ex + flash_gqa matches live MLX Attention (decode T=1 and prefill T=32)" do
      if metal4_enabled?() and mlx_python() != nil do
        h_q = 16
        h_kv = 2
        d = 256
        rot = 64
        cap = 128

        for {t, pos_val} <- [{1, 63}, {32, 32}] do
          q_hs = 2 * d
          proj_dim = h_q * q_hs + h_kv * d + h_kv * d
          proj = deterministic_tensor({1, t, proj_dim}, :bf16, 700 + t, 0.35)
          kc = deterministic_tensor({1, h_kv, cap, d}, :bf16, 710 + t, 0.35)
          vc = deterministic_tensor({1, h_kv, cap, d}, :bf16, 720 + t, 0.35)
          qg = deterministic_tensor({d}, :bf16, 730 + t, 1.0)
          kg = deterministic_tensor({d}, :bf16, 740 + t, 1.0)
          pos_t = Nx.tensor(pos_val, type: :s64, backend: Nx.BinaryBackend)

          layer_fun = fn p, k_c, v_c, q_g, k_g, po ->
            {q_out, gate_out, kc_new, vc_new} =
              Attention.qkv_post_ex(p, p, p, k_c, v_c,
                num_heads: h_q,
                rotary_dim: rot,
                rope_theta: 1.0e7,
                traditional: false,
                pos: po,
                q_gamma: q_g,
                k_gamma: k_g,
                eps: 1.0e-6,
                cast_before_gamma: true,
                interleaved_gate: true,
                q_off: 0,
                k_off: h_q * q_hs,
                v_off: h_q * q_hs + h_kv * d
              )

            attn_out = Attention.flash_gqa(q_out, kc_new, vc_new, po, nil, gate: gate_out)
            {attn_out, kc_new, vc_new}
          end

          gpu_fn =
            DarkFlameMaster.compile(
              layer_fun,
              Enum.map([proj, kc, vc, qg, kg, pos_t], &Nx.to_template/1),
              device: :gpu
            )

          {out_gpu, _kc_out, _vc_out} =
            gpu_fn.(to_gpu(proj), to_gpu(kc), to_gpu(vc), to_gpu(qg), to_gpu(kg), to_gpu(pos_t))

          script = """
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

          inp = read_kv(sys.argv[1])
          T = #{t}; pos_val = #{pos_val}; H_q = 16; H_kv = 2; D = 256; rot = 64; cap = #{cap}
          proj = mx.array(memoryview(inp['proj']).cast('f')).reshape(1, T, -1).astype(mx.bfloat16)
          kc = mx.array(memoryview(inp['kc']).cast('f')).reshape(1, H_kv, cap, D).astype(mx.bfloat16)
          vc = mx.array(memoryview(inp['vc']).cast('f')).reshape(1, H_kv, cap, D).astype(mx.bfloat16)
          qg = mx.array(memoryview(inp['qg']).cast('f')).astype(mx.bfloat16)
          kg = mx.array(memoryview(inp['kg']).cast('f')).astype(mx.bfloat16)

          q_gate = proj[:, :, :H_q * 2 * D].reshape(1, T, H_q, 2 * D)
          q_raw, gate = mx.split(q_gate, 2, axis=-1)
          k_raw = proj[:, :, H_q * 2 * D : H_q * 2 * D + H_kv * D].reshape(1, T, H_kv, D)
          v_raw = proj[:, :, H_q * 2 * D + H_kv * D :].reshape(1, T, H_kv, D)
          q = mx.fast.rms_norm(q_raw, qg, 1e-6).transpose(0, 2, 1, 3)
          k = mx.fast.rms_norm(k_raw, kg, 1e-6).transpose(0, 2, 1, 3)
          v = v_raw.transpose(0, 2, 1, 3)
          rope = nn.RoPE(rot, traditional=False, base=1e7)
          q = rope(q, offset=pos_val)
          k = rope(k, offset=pos_val)

          k_full = mx.concatenate([kc[:, :, :pos_val, :], k], axis=2)
          v_full = mx.concatenate([vc[:, :, :pos_val, :], v], axis=2)
          mask = 'causal' if T > 1 else None
          out = mx.fast.scaled_dot_product_attention(q, k_full, v_full, scale=D ** -0.5, mask=mask)
          out = out * mx.sigmoid(gate.transpose(0, 2, 1, 3))
          mx.eval(out)
          write_kv(sys.argv[2], {'out': bytes(memoryview(out.astype(mx.float32)))})
          """

          res =
            run_mlx_python!(script, %{
              proj: tensor_to_raw_f32_bin(proj),
              kc: tensor_to_raw_f32_bin(kc),
              vc: tensor_to_raw_f32_bin(vc),
              qg: tensor_to_raw_f32_bin(qg),
              kg: tensor_to_raw_f32_bin(kg)
            })

          out_mlx = raw_f32_bin_to_tensor(res.out, {1, h_q, t, d}, :bf16)
          assert_allclose(out_gpu, out_mlx, {:bf, 16}, {2.5e-2, 2.5e-2})
        end
      end
    end

    @tag :gpu
    test "D256 F16 non-finite V fallback uses exact F32 wsum on dense and sparse paths (no +Inf)" do
      if metal4_enabled?() do
        nan_f16 = Nx.Constants.nan(:f16, backend: Nx.BinaryBackend)

        # 1) Dense causal F16: Q=K=0, V[0..10]=65504.0h, V[11]=NaN -> row 10 is exact 65504.0h
        q_d = Nx.broadcast(Nx.tensor(0.0, type: :f16, backend: Nx.BinaryBackend), {1, 1, 16, 256})
        k_d = Nx.broadcast(Nx.tensor(0.0, type: :f16, backend: Nx.BinaryBackend), {1, 1, 16, 256})

        v_d =
          Nx.broadcast(
            Nx.tensor(65_504.0, type: :f16, backend: Nx.BinaryBackend),
            {1, 1, 16, 256}
          )
          |> Nx.put_slice([0, 0, 11, 0], Nx.broadcast(nan_f16, {1, 1, 1, 256}))

        dense_fn = fn qt, kt, vt ->
          Attention.flash_gqa(qt, kt, vt, 0, nil, causal: true, scale: 1.0)
        end

        c_dense =
          DarkFlameMaster.compile(
            dense_fn,
            Enum.map([q_d, k_d, v_d], &Nx.to_template/1),
            device: :gpu,
            metal4_native: true
          )

        got_d =
          c_dense.(to_gpu(q_d), to_gpu(k_d), to_gpu(v_d))
          |> Nx.backend_copy(Nx.BinaryBackend)

        row10 = got_d |> Nx.slice([0, 0, 10, 0], [1, 1, 1, 256]) |> to_host_f32()
        row11 = got_d |> Nx.slice([0, 0, 11, 0], [1, 1, 1, 256]) |> to_host_f32()
        assert Enum.all?(row10, &(&1 == 65_504.0))
        assert Enum.all?(row11, &(&1 == :nan))

        # 2) Sparse F16: 11 valid selected keys, V[0..10, 1..255]=65504.0h, V[0, 0]=NaN -> cols 1..255 exact 65504.0h
        q_s = Nx.broadcast(Nx.tensor(0.0, type: :f16, backend: Nx.BinaryBackend), {1, 2, 16, 256})
        k_s = Nx.broadcast(Nx.tensor(0.0, type: :f16, backend: Nx.BinaryBackend), {1, 1, 16, 256})

        v_s =
          Nx.broadcast(
            Nx.tensor(65_504.0, type: :f16, backend: Nx.BinaryBackend),
            {1, 1, 16, 256}
          )
          |> Nx.put_slice([0, 0, 0, 0], Nx.broadcast(nan_f16, {1, 1, 1, 1}))

        sel_row = Enum.to_list(0..10) ++ List.duplicate(0xFFFFFFFF, 5)

        sel_s =
          Nx.tensor(sel_row, type: :u32, backend: Nx.BinaryBackend)
          |> Nx.reshape({1, 1, 16})
          |> Nx.broadcast({1, 16, 16})

        sparse_fn = fn qt, kt, vt, st ->
          Attention.flash_gqa(qt, kt, vt, nil, st, causal: false, scale: 1.0)
        end

        c_sparse =
          DarkFlameMaster.compile(
            sparse_fn,
            Enum.map([q_s, k_s, v_s, sel_s], &Nx.to_template/1),
            device: :gpu,
            metal4_native: true
          )

        got_s =
          c_sparse.(to_gpu(q_s), to_gpu(k_s), to_gpu(v_s), to_gpu(sel_s))
          |> Nx.backend_copy(Nx.BinaryBackend)

        col0_s = got_s |> Nx.slice([0, 0, 0, 0], [1, 2, 16, 1]) |> to_host_f32()
        cols_rest_s = got_s |> Nx.slice([0, 0, 0, 1], [1, 2, 16, 255]) |> to_host_f32()
        assert Enum.all?(col0_s, &(&1 == :nan))
        assert Enum.all?(cols_rest_s, &(&1 == 65_504.0))
      end
    end

    test "dynamic compile enforces builtin :pos guards across cond, while, and probe-varying pos" do
      # 1) Probe-varying static pos = elem(q.shape, 0) under inlined CPU dynamic compile
      dyn_pos_fun = fn q, k, v, kc, vc ->
        pos = elem(q.shape, 0)

        Attention.qkv_post_ex(q, k, v, kc, vc,
          num_heads: 1,
          rotary_dim: 0,
          pos: pos,
          q_norm: false,
          k_norm: false
        )
      end

      c_dyn_pos =
        DarkFlameMaster.compile(
          dyn_pos_fun,
          [
            DarkFlameMaster.dyn({:b, 2, 1, 4}, :f32),
            DarkFlameMaster.dyn({:b, 2, 1, 4}, :f32),
            DarkFlameMaster.dyn({:b, 2, 1, 4}, :f32),
            DarkFlameMaster.dyn({:b, 1, 64, 4}, :f32),
            DarkFlameMaster.dyn({:b, 1, 64, 4}, :f32)
          ],
          device: :cpu
        )

      q62 = Nx.broadcast(Nx.tensor(1.0, type: :f32, backend: Nx.BinaryBackend), {62, 2, 1, 4})
      kc62 = Nx.broadcast(Nx.tensor(0.0, type: :f32, backend: Nx.BinaryBackend), {62, 1, 64, 4})
      {_qo, kco, _vco} = c_dyn_pos.(q62, q62, q62, kc62, kc62)
      assert kco.shape == {62, 1, 64, 4}

      q63 = Nx.broadcast(Nx.tensor(1.0, type: :f32, backend: Nx.BinaryBackend), {63, 2, 1, 4})
      kc63 = Nx.broadcast(Nx.tensor(0.0, type: :f32, backend: Nx.BinaryBackend), {63, 1, 64, 4})

      assert_raise ArgumentError, ~r/domain guard failed/, fn ->
        c_dyn_pos.(q63, q63, q63, kc63, kc63)
      end

      # 2) qkv_post_ex with static :pos inside cond under dynamic compile
      cond_pos_fun = fn flag, q, k, v, kc, vc ->
        {_qo, kcn, vcn} =
          Attention.qkv_post_ex(q, k, v, kc, vc,
            num_heads: 1,
            rotary_dim: 0,
            pos: 60,
            q_norm: false,
            k_norm: false
          )

        Nx.Defn.Expr.cond([{Nx.equal(flag, 1), {kcn, vcn}}], {kc, vc})
      end

      c_cond =
        DarkFlameMaster.compile(
          cond_pos_fun,
          [
            Nx.template({}, :s32),
            DarkFlameMaster.dyn({1, :t, 1, 4}, :f32),
            DarkFlameMaster.dyn({1, :t, 1, 4}, :f32),
            DarkFlameMaster.dyn({1, :t, 1, 4}, :f32),
            Nx.template({1, 1, 64, 4}, :f32),
            Nx.template({1, 1, 64, 4}, :f32)
          ],
          device: :cpu
        )

      f1 = Nx.tensor(1, type: :s32, backend: Nx.BinaryBackend)
      q4 = Nx.broadcast(Nx.tensor(1.0, type: :f32, backend: Nx.BinaryBackend), {1, 4, 1, 4})
      kc1 = Nx.broadcast(Nx.tensor(0.0, type: :f32, backend: Nx.BinaryBackend), {1, 1, 64, 4})
      {kc_ok, _vc_ok} = c_cond.(f1, q4, q4, q4, kc1, kc1)
      assert kc_ok.shape == {1, 1, 64, 4}

      q5 = Nx.broadcast(Nx.tensor(1.0, type: :f32, backend: Nx.BinaryBackend), {1, 5, 1, 4})

      assert_raise ArgumentError, ~r/domain guard failed/, fn ->
        c_cond.(f1, q5, q5, q5, kc1, kc1)
      end

      # 3) qkv_post_ex with static :pos inside while under dynamic compile
      while_pos_fun = fn q, k, v, kc, vc ->
        {_i, k_out, v_out, _qq, _kk, _vv} =
          Nx.Defn.Expr.defn_while(
            __ENV__.file,
            __ENV__.line,
            {Nx.tensor(0, type: :s32), kc, vc, q, k, v},
            :none,
            fn
              :condition, {i, _k, _v, _qq, _kk, _vv} ->
                Nx.less(i, 1)

              :body, {i, k_st, v_st, qq, kk, vv} ->
                {_qo, kcn, vcn} =
                  Attention.qkv_post_ex(qq, kk, vv, k_st, v_st,
                    num_heads: 1,
                    rotary_dim: 0,
                    pos: 60,
                    q_norm: false,
                    k_norm: false
                  )

                {Nx.add(i, 1), kcn, vcn, qq, kk, vv}
            end,
            []
          )

        {k_out, v_out}
      end

      c_while =
        DarkFlameMaster.compile(
          while_pos_fun,
          [
            DarkFlameMaster.dyn({1, :t, 1, 4}, :f32),
            DarkFlameMaster.dyn({1, :t, 1, 4}, :f32),
            DarkFlameMaster.dyn({1, :t, 1, 4}, :f32),
            Nx.template({1, 1, 64, 4}, :f32),
            Nx.template({1, 1, 64, 4}, :f32)
          ],
          device: :cpu
        )

      {kc_w_ok, _vc_w_ok} = c_while.(q4, q4, q4, kc1, kc1)
      assert kc_w_ok.shape == {1, 1, 64, 4}

      assert_raise ArgumentError, ~r/domain guard failed/, fn ->
        c_while.(q5, q5, q5, kc1, kc1)
      end
    end

    @tag :gpu
    test "qkv_post_ex and flash_gqa unify and execute symbolic-derived integer :pos natively on Metal 4" do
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

          attn = Attention.flash_gqa(qo, kcn, vcn, pos, nil, causal: true)
          {attn, kcn, vcn}
        end

        tmpls = [
          DarkFlameMaster.dyn({1, :t, 2, 32}, :f32),
          DarkFlameMaster.dyn({1, :t, 1, 32}, :f32),
          DarkFlameMaster.dyn({1, :t, 1, 32}, :f32),
          Nx.template({1, 1, 16, 32}, :f32),
          Nx.template({1, 1, 16, 32}, :f32)
        ]

        for m4_opt <- [true, :auto] do
          compiled =
            DarkFlameMaster.compile(dyn_pos_fun, tmpls, device: :gpu, metal4_native: m4_opt)

          m4_before = Metal4Plan.bridge_info()

          for seq_t <- [2, 5] do
            q = deterministic_tensor({1, seq_t, 2, 32}, :f32, 1510 + seq_t, 0.4)
            k = deterministic_tensor({1, seq_t, 1, 32}, :f32, 1520 + seq_t, 0.4)
            v = deterministic_tensor({1, seq_t, 1, 32}, :f32, 1530 + seq_t, 0.4)
            kc = deterministic_tensor({1, 1, 16, 32}, :f32, 1540 + seq_t, 0.2)
            vc = deterministic_tensor({1, 1, 16, 32}, :f32, 1550 + seq_t, 0.2)

            {ref_a, ref_k, ref_v} = dyn_pos_fun.(q, k, v, kc, vc)

            {got_a, got_k, got_v} =
              compiled.(to_gpu(q), to_gpu(k), to_gpu(v), to_gpu(kc), to_gpu(vc))

            assert_allclose(got_a, ref_a, {:f, 32})
            assert_allclose(got_k, ref_k, {:f, 32})
            assert_allclose(got_v, ref_v, {:f, 32})
          end

          m4_after = Metal4Plan.bridge_info()
          assert Map.get(m4_after, :fallback_count, 0) == Map.get(m4_before, :fallback_count, 0)

          # T = 9 -> pos = 8, pos + T = 17 > cap = 16 must be rejected by domain guard
          q9 = deterministic_tensor({1, 9, 2, 32}, :f32, 1560, 0.4)
          k9 = deterministic_tensor({1, 9, 1, 32}, :f32, 1561, 0.4)
          v9 = deterministic_tensor({1, 9, 1, 32}, :f32, 1562, 0.4)
          kc0 = deterministic_tensor({1, 1, 16, 32}, :f32, 1563, 0.2)
          vc0 = deterministic_tensor({1, 1, 16, 32}, :f32, 1564, 0.2)

          assert_raise ArgumentError, ~r/domain guard failed/, fn ->
            compiled.(to_gpu(q9), to_gpu(k9), to_gpu(v9), to_gpu(kc0), to_gpu(vc0))
          end
        end
      end
    end

    test "flash_gqa enforces symbolic non-negative :pos domain guard when lowered for :cpu or inline_builtins: true" do
      dyn_fgqa_fun = fn q, k, v ->
        pos = elem(q.shape, 2) - 5
        Attention.flash_gqa(q, k, v, pos, nil, causal: true)
      end

      tmpls = [
        DarkFlameMaster.dyn({1, 2, :t, 16}, :f32),
        Nx.template({1, 1, 32, 16}, :f32),
        Nx.template({1, 1, 32, 16}, :f32)
      ]

      # 1) inline_builtins: true on :gpu lowering retains the non-negative :pos domain guard
      inlined_opts =
        DarkFlameMaster.Dynamic.normalize_opts!(device: :gpu)
        |> Keyword.put(:inline_builtins, true)

      {inlined_graph, _schema} =
        DarkFlameMaster.Dynamic.build_graph_normalized(dyn_fgqa_fun, tmpls, inlined_opts)

      refute Enum.any?(Map.values(inlined_graph.nodes), &(&1.op == :custom_kernel))

      assert Enum.any?(inlined_graph.domain_guards, fn
               {:gte, _expr, 0, msg} -> msg =~ "flash_gqa :pos must be >= 0"
               _ -> false
             end)

      # 2) :cpu compile inlines the builtin and enforces the runtime domain guard
      compiled = DarkFlameMaster.compile(dyn_fgqa_fun, tmpls, device: :cpu)

      q5 = deterministic_tensor({1, 2, 5, 16}, :f32, 1611, 0.3)
      k32 = deterministic_tensor({1, 1, 32, 16}, :f32, 1612, 0.3)
      v32 = deterministic_tensor({1, 1, 32, 16}, :f32, 1613, 0.3)
      assert_allclose(compiled.(q5, k32, v32), dyn_fgqa_fun.(q5, k32, v32), {:f, 32})

      q4 = deterministic_tensor({1, 2, 4, 16}, :f32, 1614, 0.3)

      assert_raise ArgumentError, ~r/domain guard failed/, fn ->
        compiled.(q4, k32, v32)
      end
    end
  end
end
