defmodule DarkFlameMaster.Metal4TreeVerifyAttentionTest do
  use ExUnit.Case, async: false

  import Bitwise

  alias DarkFlameMaster.{Attention, Backend, Dynamic, GPU, Metal4Plan}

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

  defp to_gpu(t), do: Nx.backend_transfer(t, {Backend, device: :gpu})

  defp to_host_f32(t) do
    t
    |> Nx.backend_copy(Nx.BinaryBackend)
    |> Nx.as_type(:f32)
    |> Nx.to_flat_list()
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

  defp det_tensor(shape, type, seed, scale \\ 0.5) do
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
    {plan_kernel_ids(bin), graph}
  end

  defp compile_m4(fun, ts, opts \\ []) do
    DarkFlameMaster.compile(fun, ts, Keyword.merge([device: :gpu, metal4_native: true], opts))
  end

  # Builds a 16-node branching draft tree (depth 0..4) with parent list.
  # Node 0 is root (parent nil, depth 0).
  # Returns %{parents: [...], depths: [...], masks: [...], paths: [[...], ...]}.
  defp sample_tree_16 do
    parents = [nil, 0, 0, 0, 1, 1, 2, 2, 3, 4, 4, 5, 6, 7, 8, 9]

    depths =
      Enum.reduce(Enum.with_index(parents), %{}, fn {par, idx}, acc ->
        Map.put(acc, idx, if(par == nil, do: 0, else: Map.fetch!(acc, par) + 1))
      end)

    depth_list = for i <- 0..15, do: Map.fetch!(depths, i)

    paths =
      for i <- 0..15 do
        Stream.unfold(i, fn
          nil -> nil
          node -> {node, Enum.at(parents, node)}
        end)
        |> Enum.reverse()
      end

    masks =
      for path <- paths do
        Enum.reduce(path, 0, fn anc, acc -> acc ||| 1 <<< anc end)
      end

    %{parents: parents, depths: depth_list, masks: masks, paths: paths}
  end

  describe "tree RoPE depths and tree-mask attention lowering and validation" do
    test "qkv_post_ex, key_compress_append, and flash_gqa validate tree options and lower cleanly" do
      {b, t, h_q, h_kv, d, cap} = {1, 16, 8, 2, 256, 544}

      qkv_fun = fn q, k, v, kc, vc, pos_depths ->
        Attention.qkv_post_ex(q, k, v, kc, vc,
          num_heads: h_q,
          rotary_dim: 64,
          pos: pos_depths,
          q_layout: :bshd,
          kv_layout: :bhsd
        )
      end

      {qkv_kids, _} =
        compile_plan_kids(qkv_fun, [
          Nx.template({b, t, h_q, d}, :bf16),
          Nx.template({b, t, h_kv, d}, :bf16),
          Nx.template({b, t, h_kv, d}, :bf16),
          Nx.donatable(Nx.template({b, h_kv, cap, d}, :bf16)),
          Nx.donatable(Nx.template({b, h_kv, cap, d}, :bf16)),
          Nx.template({1 + t}, :s32)
        ])

      assert 158 in qkv_kids

      # tree_mask with S_q=16 and D=256 MUST stay on flash_decode_gqa (161), never flash_prefill_d256 (167)
      attn_fun = fn q, kc, vc, pos, tmask ->
        Attention.flash_gqa(q, kc, vc, pos, nil,
          tree_mask: tmask,
          q_layout: :bshd,
          kv_layout: :bhsd
        )
      end

      {attn_kids, _} =
        compile_plan_kids(
          attn_fun,
          [
            Nx.template({b, t, h_q, d}, :bf16),
            Nx.template({b, h_kv, cap, d}, :bf16),
            Nx.template({b, h_kv, cap, d}, :bf16),
            Nx.template({}, :s64),
            Nx.template({t}, :u32)
          ],
          prefill_nax_ok: true
        )

      assert 161 in attn_kids
      refute 167 in attn_kids

      # Reject invalid tree_mask combinations
      q_s = det_tensor({1, 4, 2, 64}, :f32, 1)
      k_s = det_tensor({1, 2, 16, 64}, :f32, 2)
      tm = Nx.tensor([1, 3, 5, 7], type: :u32, backend: Nx.BinaryBackend)

      assert_raise ArgumentError, fn ->
        Attention.flash_gqa(q_s, k_s, k_s, nil, nil, tree_mask: tm)
      end

      assert_raise ArgumentError, fn ->
        mask_u8 = Nx.broadcast(Nx.tensor(1, type: :u8), {16})
        Attention.flash_gqa(q_s, k_s, k_s, 4, nil, mask: mask_u8, tree_mask: tm)
      end

      assert_raise ArgumentError, fn ->
        bad_tm = Nx.tensor([1, 3, 5], type: :u32, backend: Nx.BinaryBackend)
        Attention.flash_gqa(q_s, k_s, k_s, 4, nil, tree_mask: bad_tm)
      end

      assert_raise ArgumentError, fn ->
        q33 = det_tensor({1, 33, 2, 64}, :f32, 3)
        tm33 = Nx.broadcast(Nx.tensor(1, type: :u32), {33})
        Attention.flash_gqa(q33, k_s, k_s, 0, nil, q_layout: :bshd, tree_mask: tm33)
      end
    end

    test "pure-Nx CPU fallback matches sequential single-token causal decode along every branch of a 16-node tree" do
      tree = sample_tree_16()
      {b, prefix_len, m, h_q, h_kv, d, cap} = {1, 12, 16, 4, 2, 64, 48}
      rot = 32

      q_pref = det_tensor({b, prefix_len, h_q, d}, :f32, 10)
      k_pref = det_tensor({b, prefix_len, h_kv, d}, :f32, 11)
      v_pref = det_tensor({b, prefix_len, h_kv, d}, :f32, 12)
      q_gam = det_tensor({d}, :f32, 13, 0.2) |> Nx.add(1.0)
      k_gam = det_tensor({d}, :f32, 14, 0.2) |> Nx.add(1.0)

      kc0 = Nx.broadcast(Nx.tensor(0.0, type: :f32, backend: Nx.BinaryBackend), {b, h_kv, cap, d})
      vc0 = kc0

      {_qp, kc_pref, vc_pref} =
        Attention.qkv_post_ex(q_pref, k_pref, v_pref, kc0, vc0,
          rotary_dim: rot,
          pos: 0,
          q_gamma: q_gam,
          k_gamma: k_gam,
          q_layout: :bshd,
          kv_layout: :bhsd
        )

      q_tree = det_tensor({b, m, h_q, d}, :f32, 20)
      k_tree = det_tensor({b, m, h_kv, d}, :f32, 21)
      v_tree = det_tensor({b, m, h_kv, d}, :f32, 22)

      pos_depths = Nx.tensor([prefix_len | tree.depths], type: :s32, backend: Nx.BinaryBackend)
      tmask = Nx.tensor(tree.masks, type: :u32, backend: Nx.BinaryBackend)

      {q_rot_tree, kc_tree, vc_tree} =
        Attention.qkv_post_ex(q_tree, k_tree, v_tree, kc_pref, vc_pref,
          rotary_dim: rot,
          pos: pos_depths,
          q_gamma: q_gam,
          k_gamma: k_gam,
          q_layout: :bshd,
          kv_layout: :bhsd
        )

      tree_out =
        Attention.flash_gqa(q_rot_tree, kc_tree, vc_tree, prefix_len, nil,
          tree_mask: tmask,
          q_layout: :bshd,
          kv_layout: :bhsd
        )

      # Verify EVERY root-to-leaf path against sequential 1-token causal decode
      leaf_paths = Enum.filter(tree.paths, fn p -> List.last(p) in [10, 11, 12, 13, 14, 15] end)

      for path <- leaf_paths do
        {_, _, _} =
          Enum.reduce(Enum.with_index(path), {kc_pref, vc_pref, nil}, fn {node_idx, depth},
                                                                         {kc_acc, vc_acc, _} ->
            q_tok = Nx.slice(q_tree, [0, node_idx, 0, 0], [b, 1, h_q, d])
            k_tok = Nx.slice(k_tree, [0, node_idx, 0, 0], [b, 1, h_kv, d])
            v_tok = Nx.slice(v_tree, [0, node_idx, 0, 0], [b, 1, h_kv, d])

            {q1, kc_next, vc_next} =
              Attention.qkv_post_ex(q_tok, k_tok, v_tok, kc_acc, vc_acc,
                rotary_dim: rot,
                pos: prefix_len + depth,
                q_gamma: q_gam,
                k_gamma: k_gam,
                q_layout: :bshd,
                kv_layout: :bhsd
              )

            seq_out =
              Attention.flash_gqa(q1, kc_next, vc_next, prefix_len + depth, nil,
                causal: true,
                q_layout: :bshd,
                kv_layout: :bhsd
              )

            got_node = Nx.slice(tree_out, [0, node_idx, 0, 0], [b, 1, h_q, d])
            assert_allclose(got_node, seq_out, {:f, 32})
            {kc_next, vc_next, seq_out}
          end)
      end
    end
  end

  describe "Metal 4 GPU tree RoPE depths and tree-mask attention verify" do
    @tag :gpu
    test "16-node branching tree verify matches sequential single-token causal decode across all paths, dtypes, dims, splits, layouts, and gating" do
      if metal4_enabled?() do
        tree = sample_tree_16()

        configs = [
          # {dtype, d, rot, h_q, h_kv, prefix_len, cap, q_lay, kv_lay, gated?, use_token_depths_opt?}
          {{:bf, 16}, 256, 64, 16, 2, 140, 256, :bshd, :bhsd, true, false},
          {{:f, 16}, 128, 64, 8, 2, 136, 256, :bhsd, :bshd, false, true},
          {{:f, 32}, 64, 32, 4, 2, 24, 96, :bshd, :bhsd, false, false},
          {{:bf, 16}, 128, 64, 4, 2, 0, 64, :bhsd, :bhsd, false, true}
        ]

        for {dtype, d, rot, h_q, h_kv, prefix_len, cap, q_lay, kv_lay, gated?, use_td_opt?} <-
              configs do
          b = 1
          m = 16
          q_hs = if gated?, do: 2 * d, else: d
          kc_shape = if kv_lay == :bshd, do: {b, cap, h_kv, d}, else: {b, h_kv, cap, d}

          q_gam = det_tensor({d}, dtype, 101 + d, 0.15) |> Nx.add(Nx.tensor(1.0, type: dtype))
          k_gam = det_tensor({d}, dtype, 201 + d, 0.15) |> Nx.add(Nx.tensor(1.0, type: dtype))
          kc0 = Nx.broadcast(Nx.tensor(0.0, type: dtype, backend: Nx.BinaryBackend), kc_shape)
          vc0 = kc0

          # Populate committed prefix on CPU reference (or empty if prefix_len == 0)
          {kc_pref, vc_pref} =
            if prefix_len > 0 do
              qp = det_tensor({b, prefix_len, h_q, q_hs}, dtype, 301 + d)
              kp = det_tensor({b, prefix_len, h_kv, d}, dtype, 302 + d)
              vp = det_tensor({b, prefix_len, h_kv, d}, dtype, 303 + d)

              res =
                Attention.qkv_post_ex(qp, kp, vp, kc0, vc0,
                  num_heads: h_q,
                  rotary_dim: rot,
                  pos: 0,
                  q_gamma: q_gam,
                  k_gamma: k_gam,
                  interleaved_gate: gated?,
                  q_layout: q_lay,
                  kv_layout: kv_lay
                )

              if gated?, do: {elem(res, 2), elem(res, 3)}, else: {elem(res, 1), elem(res, 2)}
            else
              {kc0, vc0}
            end

          q_tree = det_tensor({b, m, h_q, q_hs}, dtype, 401 + d)
          k_tree = det_tensor({b, m, h_kv, d}, dtype, 402 + d)
          v_tree = det_tensor({b, m, h_kv, d}, dtype, 403 + d)
          tmask = Nx.tensor(tree.masks, type: :u32, backend: Nx.BinaryBackend)
          pos_scalar = Nx.tensor(prefix_len, type: :s64, backend: Nx.BinaryBackend)
          depths_t = Nx.tensor(tree.depths, type: :s32, backend: Nx.BinaryBackend)

          pos_depths_t =
            Nx.tensor([prefix_len | tree.depths], type: :s64, backend: Nx.BinaryBackend)

          # Run tree verify on Metal 4 GPU (zero fallback, strict KV donation)
          info0 = GPU.metal4_bridge_info()

          {gpu_out, gpu_kc, gpu_vc} =
            if use_td_opt? do
              fn_m4 =
                compile_m4(
                  fn qt, kt, vt, kc, vc, qg, kg, pos_s, d_t, tm ->
                    res =
                      Attention.qkv_post_ex(qt, kt, vt, kc, vc,
                        num_heads: h_q,
                        rotary_dim: rot,
                        pos: pos_s,
                        token_depths: d_t,
                        q_gamma: qg,
                        k_gamma: kg,
                        interleaved_gate: gated?,
                        q_layout: q_lay,
                        kv_layout: kv_lay
                      )

                    if gated? do
                      {qr, gate, kco, vco} = res

                      out =
                        Attention.flash_gqa(qr, kco, vco, pos_s, nil,
                          tree_mask: tm,
                          gate: gate,
                          q_layout: q_lay,
                          kv_layout: kv_lay
                        )

                      {out, kco, vco}
                    else
                      {qr, kco, vco} = res

                      out =
                        Attention.flash_gqa(qr, kco, vco, pos_s, nil,
                          tree_mask: tm,
                          q_layout: q_lay,
                          kv_layout: kv_lay
                        )

                      {out, kco, vco}
                    end
                  end,
                  [
                    Nx.to_template(q_tree),
                    Nx.to_template(k_tree),
                    Nx.to_template(v_tree),
                    Nx.donatable(Nx.to_template(kc_pref)),
                    Nx.donatable(Nx.to_template(vc_pref)),
                    Nx.to_template(q_gam),
                    Nx.to_template(k_gam),
                    Nx.to_template(pos_scalar),
                    Nx.to_template(depths_t),
                    Nx.to_template(tmask)
                  ]
                )

              fn_m4.(
                to_gpu(q_tree),
                to_gpu(k_tree),
                to_gpu(v_tree),
                Nx.donatable(to_gpu(kc_pref)),
                Nx.donatable(to_gpu(vc_pref)),
                to_gpu(q_gam),
                to_gpu(k_gam),
                to_gpu(pos_scalar),
                to_gpu(depths_t),
                to_gpu(tmask)
              )
            else
              fn_m4 =
                compile_m4(
                  fn qt, kt, vt, kc, vc, qg, kg, pos_d, pos_s, tm ->
                    res =
                      Attention.qkv_post_ex(qt, kt, vt, kc, vc,
                        num_heads: h_q,
                        rotary_dim: rot,
                        pos: pos_d,
                        q_gamma: qg,
                        k_gamma: kg,
                        interleaved_gate: gated?,
                        q_layout: q_lay,
                        kv_layout: kv_lay
                      )

                    if gated? do
                      {qr, gate, kco, vco} = res

                      out =
                        Attention.flash_gqa(qr, kco, vco, pos_s, nil,
                          tree_mask: tm,
                          gate: gate,
                          q_layout: q_lay,
                          kv_layout: kv_lay
                        )

                      {out, kco, vco}
                    else
                      {qr, kco, vco} = res

                      out =
                        Attention.flash_gqa(qr, kco, vco, pos_s, nil,
                          tree_mask: tm,
                          q_layout: q_lay,
                          kv_layout: kv_lay
                        )

                      {out, kco, vco}
                    end
                  end,
                  [
                    Nx.to_template(q_tree),
                    Nx.to_template(k_tree),
                    Nx.to_template(v_tree),
                    Nx.donatable(Nx.to_template(kc_pref)),
                    Nx.donatable(Nx.to_template(vc_pref)),
                    Nx.to_template(q_gam),
                    Nx.to_template(k_gam),
                    Nx.to_template(pos_depths_t),
                    Nx.to_template(pos_scalar),
                    Nx.to_template(tmask)
                  ]
                )

              fn_m4.(
                to_gpu(q_tree),
                to_gpu(k_tree),
                to_gpu(v_tree),
                Nx.donatable(to_gpu(kc_pref)),
                Nx.donatable(to_gpu(vc_pref)),
                to_gpu(q_gam),
                to_gpu(k_gam),
                to_gpu(pos_depths_t),
                to_gpu(pos_scalar),
                to_gpu(tmask)
              )
            end

          info1 = GPU.metal4_bridge_info()
          assert info1.exec_count > info0.exec_count
          assert info1.fallback_count == info0.fallback_count

          # Compare GPU output against pure-Nx reference AND sequential single-token causal decode along every root-to-leaf path!
          gpu_out_h = Nx.backend_copy(gpu_out, Nx.BinaryBackend)
          gpu_kc_h = Nx.backend_copy(gpu_kc, Nx.BinaryBackend)
          gpu_vc_h = Nx.backend_copy(gpu_vc, Nx.BinaryBackend)

          leaf_paths =
            Enum.filter(tree.paths, fn p -> List.last(p) in [10, 11, 12, 13, 14, 15] end)

          for path <- leaf_paths do
            Enum.reduce(Enum.with_index(path), {kc_pref, vc_pref}, fn {node_idx, depth},
                                                                      {kc_acc, vc_acc} ->
              q_tok = Nx.slice(q_tree, [0, node_idx, 0, 0], [b, 1, h_q, q_hs])
              k_tok = Nx.slice(k_tree, [0, node_idx, 0, 0], [b, 1, h_kv, d])
              v_tok = Nx.slice(v_tree, [0, node_idx, 0, 0], [b, 1, h_kv, d])

              res1 =
                Attention.qkv_post_ex(q_tok, k_tok, v_tok, kc_acc, vc_acc,
                  num_heads: h_q,
                  rotary_dim: rot,
                  pos: prefix_len + depth,
                  q_gamma: q_gam,
                  k_gamma: k_gam,
                  interleaved_gate: gated?,
                  q_layout: q_lay,
                  kv_layout: kv_lay
                )

              {seq_out, kc_next, vc_next} =
                if gated? do
                  {q1, g1, kcn, vcn} = res1

                  so =
                    Attention.flash_gqa(q1, kcn, vcn, prefix_len + depth, nil,
                      causal: true,
                      gate: g1,
                      q_layout: q_lay,
                      kv_layout: kv_lay
                    )

                  {so, kcn, vcn}
                else
                  {q1, kcn, vcn} = res1

                  so =
                    Attention.flash_gqa(q1, kcn, vcn, prefix_len + depth, nil,
                      causal: true,
                      q_layout: q_lay,
                      kv_layout: kv_lay
                    )

                  {so, kcn, vcn}
                end

              got_node =
                if q_lay == :bshd do
                  Nx.slice(gpu_out_h, [0, node_idx, 0, 0], [b, 1, h_q, d])
                else
                  Nx.slice(gpu_out_h, [0, 0, node_idx, 0], [b, h_q, 1, d])
                end

              assert_allclose(got_node, seq_out, dtype)

              # Also verify the K/V stored at temporary tree slot prefix_len + node_idx matches sequential K/V at prefix_len + depth
              {got_k_slot, ref_k_slot, got_v_slot, ref_v_slot} =
                if kv_lay == :bshd do
                  {
                    Nx.slice(gpu_kc_h, [0, prefix_len + node_idx, 0, 0], [b, 1, h_kv, d]),
                    Nx.slice(kc_next, [0, prefix_len + depth, 0, 0], [b, 1, h_kv, d]),
                    Nx.slice(gpu_vc_h, [0, prefix_len + node_idx, 0, 0], [b, 1, h_kv, d]),
                    Nx.slice(vc_next, [0, prefix_len + depth, 0, 0], [b, 1, h_kv, d])
                  }
                else
                  {
                    Nx.slice(gpu_kc_h, [0, 0, prefix_len + node_idx, 0], [b, h_kv, 1, d]),
                    Nx.slice(kc_next, [0, 0, prefix_len + depth, 0], [b, h_kv, 1, d]),
                    Nx.slice(gpu_vc_h, [0, 0, prefix_len + node_idx, 0], [b, h_kv, 1, d]),
                    Nx.slice(vc_next, [0, 0, prefix_len + depth, 0], [b, h_kv, 1, d])
                  }
                end

              assert_allclose(got_k_slot, ref_k_slot, dtype)
              assert_allclose(got_v_slot, ref_v_slot, dtype)
              {kc_next, vc_next}
            end)
          end
        end
      end
    end

    @tag :gpu
    test "tree_mask_u32 works with multi-split (> 1 split), isolates sibling NaNs, and handles empty masks" do
      if metal4_enabled?() do
        # S_q = 8 with pos = 256 triggers splits > 1 on flash_decode_gqa!
        {b, prefix_len, m, h_q, h_kv, d, cap} = {1, 256, 8, 8, 2, 128, 320}
        q = det_tensor({b, m, h_q, d}, :bf16, 501)
        kc = det_tensor({b, h_kv, cap, d}, :bf16, 502)
        vc = det_tensor({b, h_kv, cap, d}, :bf16, 503)

        # Inject NaN into draft slot 3 (index prefix_len + 3) and verify nodes not seeing bit 3 have zero NaN!
        nan_slice = Nx.broadcast(Nx.Constants.nan(:bf16), {b, h_kv, 1, d})
        vc_nan = Nx.put_slice(vc, [0, 0, prefix_len + 3, 0], nan_slice)

        # Tree masks: node 0 sees {0}, node 1 sees {0,1}, node 2 sees {0,2}, node 4 sees {0,1,4}, etc. None of {0,1,2,4,5,6,7} see bit 3!
        tmask =
          Nx.tensor([0x01, 0x03, 0x05, 0x09, 0x13, 0x25, 0x41, 0x83],
            type: :u32,
            backend: Nx.BinaryBackend
          )

        pos_t = Nx.tensor(prefix_len, type: :s64, backend: Nx.BinaryBackend)

        # Confirm multi-split plan (both 161 and 164 emitted)
        {kids, _} =
          compile_plan_kids(
            fn q_, k_, v_, p_, tm_ ->
              Attention.flash_gqa(q_, k_, v_, p_, nil,
                tree_mask: tm_,
                q_layout: :bshd,
                kv_layout: :bhsd
              )
            end,
            [
              Nx.to_template(q),
              Nx.to_template(kc),
              Nx.to_template(vc_nan),
              Nx.to_template(pos_t),
              Nx.to_template(tmask)
            ]
          )

        assert 161 in kids
        assert 164 in kids

        fn_m4 =
          compile_m4(
            fn q_, k_, v_, p_, tm_ ->
              Attention.flash_gqa(q_, k_, v_, p_, nil,
                tree_mask: tm_,
                q_layout: :bshd,
                kv_layout: :bhsd
              )
            end,
            [
              Nx.to_template(q),
              Nx.to_template(kc),
              Nx.to_template(vc_nan),
              Nx.to_template(pos_t),
              Nx.to_template(tmask)
            ]
          )

        gpu_out =
          fn_m4.(to_gpu(q), to_gpu(kc), to_gpu(vc_nan), to_gpu(pos_t), to_gpu(tmask))
          |> Nx.backend_copy(Nx.BinaryBackend)

        ref_out =
          Attention.flash_gqa(q, kc, vc_nan, pos_t, nil,
            tree_mask: tmask,
            q_layout: :bshd,
            kv_layout: :bhsd
          )

        # Check all non-node-3 queries are finite and match reference
        for sq <- [0, 1, 2, 4, 5, 6, 7] do
          assert_allclose(
            Nx.slice(gpu_out, [0, sq, 0, 0], [b, 1, h_q, d]),
            Nx.slice(ref_out, [0, sq, 0, 0], [b, 1, h_q, d]),
            {:bf, 16}
          )
        end

        # Also test zero_on_empty when prefix_len == 0 and tree_mask[sq] == 0
        tmask_zero = Nx.tensor([0, 1, 0, 3], type: :u32, backend: Nx.BinaryBackend)
        q4 = det_tensor({1, 4, 4, 128}, :f16, 601)
        k4 = det_tensor({1, 2, 16, 128}, :f16, 602)
        v4 = det_tensor({1, 2, 16, 128}, :f16, 603)

        fn_empty =
          compile_m4(
            fn q_, k_, v_, tm_ ->
              Attention.flash_gqa(q_, k_, v_, 0, nil,
                tree_mask: tm_,
                zero_on_empty: true,
                q_layout: :bshd,
                kv_layout: :bhsd
              )
            end,
            [
              Nx.to_template(q4),
              Nx.to_template(k4),
              Nx.to_template(v4),
              Nx.to_template(tmask_zero)
            ]
          )

        out_empty =
          fn_empty.(to_gpu(q4), to_gpu(k4), to_gpu(v4), to_gpu(tmask_zero))
          |> Nx.backend_copy(Nx.BinaryBackend)

        ref_empty =
          Attention.flash_gqa(q4, k4, v4, 0, nil,
            tree_mask: tmask_zero,
            zero_on_empty: true,
            q_layout: :bshd,
            kv_layout: :bhsd
          )

        assert_allclose(out_empty, ref_empty, {:f, 16})

        assert Enum.all?(
                 to_host_f32(Nx.slice(out_empty, [0, 0, 0, 0], [1, 1, 4, 128])),
                 &(&1 == 0.0)
               )
      end
    end

    @tag :gpu
    test "key_compress_append supports per-token RoPE depths matching pure-Nx fallback" do
      if metal4_enabled?() do
        {b, t, d, cap, r, rot} = {1, 8, 128, 64, 4, 64}
        raw_k = det_tensor({b, t, d}, :bf16, 701)
        raw_c = det_tensor({b, cap, d}, :bf16, 702)
        blk_c = det_tensor({b, cap, d}, :bf16, 703)
        k_gam = det_tensor({d}, :bf16, 704, 0.2) |> Nx.add(Nx.tensor(1.0, type: :bf16))

        pos_depths =
          Nx.tensor([16, 0, 1, 1, 2, 2, 2, 3, 3], type: :s32, backend: Nx.BinaryBackend)

        {ref_raw, ref_blk} =
          Attention.key_compress_append(raw_k, raw_c, blk_c, pos_depths,
            compress_ratio: r,
            rotary_dim: rot,
            k_gamma: k_gam
          )

        fn_m4 =
          compile_m4(
            fn rk, rc, bc, kg, pd ->
              Attention.key_compress_append(rk, rc, bc, pd,
                compress_ratio: r,
                rotary_dim: rot,
                k_gamma: kg
              )
            end,
            [
              Nx.to_template(raw_k),
              Nx.donatable(Nx.to_template(raw_c)),
              Nx.donatable(Nx.to_template(blk_c)),
              Nx.to_template(k_gam),
              Nx.to_template(pos_depths)
            ]
          )

        {gpu_raw, gpu_blk} =
          fn_m4.(
            to_gpu(raw_k),
            Nx.donatable(to_gpu(raw_c)),
            Nx.donatable(to_gpu(blk_c)),
            to_gpu(k_gam),
            to_gpu(pos_depths)
          )

        assert_allclose(gpu_raw, ref_raw, {:bf, 16})
        assert_allclose(gpu_blk, ref_blk, {:bf, 16})
      end
    end
  end
end
