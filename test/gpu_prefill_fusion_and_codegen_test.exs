defmodule DarkFlameMaster.GpuPrefillFusionAndCodegenTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.{Codegen, Donation, Dynamic}

  @gpu_backend {DarkFlameMaster.Backend, device: :gpu}

  defmodule PrefillOps do
    import Nx.Defn

    defn rms_norm(x, weight) do
      sq_mean = Nx.sum(x * x, axes: [-1], keep_axes: true) / Nx.axis_size(x, -1)
      x * Nx.rsqrt(sq_mean + 1.0e-6) * weight
    end

    defn rms_norm_f16_cast_before_gamma(x, weight) do
      xf = Nx.as_type(x, :f32)
      sq_mean = Nx.sum(xf * xf, axes: [-1], keep_axes: true) / Nx.axis_size(xf, -1)
      norm = Nx.as_type(xf * Nx.rsqrt(sq_mean + 1.0e-5), :f16)
      norm * weight
    end

    defn prefill_qkv_post_f16_cast_before_gamma(
           q_in,
           k_in,
           v_in,
           k_cache,
           v_cache,
           q_norm,
           k_norm,
           cos,
           sin
         ) do
      q = q_in |> rms_norm_f16_cast_before_gamma(q_norm) |> rope_half_split(cos, sin)
      k = k_in |> rms_norm_f16_cast_before_gamma(k_norm) |> rope_half_split(cos, sin)

      kc_out = Nx.put_slice(k_cache, [0, 0, 0, 0], k)
      vc_out = Nx.put_slice(v_cache, [0, 0, 0, 0], v_in)
      {q, kc_out, vc_out}
    end

    defn split_swiglu(x) do
      half = div(Nx.axis_size(x, -1), 2)
      g = Nx.slice_along_axis(x, 0, half, axis: -1)
      u = Nx.slice_along_axis(x, half, half, axis: -1)
      Nx.multiply(Nx.multiply(g, Nx.sigmoid(g)), u)
    end

    defn rope_half_split(x, cos, sin) do
      half = div(Nx.axis_size(x, -1), 2)
      x1 = Nx.slice_along_axis(x, 0, half, axis: -1)
      x2 = Nx.slice_along_axis(x, half, half, axis: -1)
      o1 = x1 * cos - x2 * sin
      o2 = x2 * cos + x1 * sin
      Nx.concatenate([o1, o2], axis: -1)
    end

    defn prefill_qkv_post_with_norm_attn(qkv, k_cache, v_cache, q_norm, k_norm, cos, sin) do
      {_b, seq, _c} = Nx.shape(qkv)
      q = Nx.slice_along_axis(qkv, 0, 512, axis: -1) |> Nx.reshape({1, seq, 8, 64})
      k = Nx.slice_along_axis(qkv, 512, 128, axis: -1) |> Nx.reshape({1, seq, 2, 64})
      v = Nx.slice_along_axis(qkv, 640, 128, axis: -1) |> Nx.reshape({1, seq, 2, 64})

      q = q |> rms_norm(q_norm) |> rope_half_split(cos, sin)
      k = k |> rms_norm(k_norm) |> rope_half_split(cos, sin)

      kc_out = Nx.put_slice(k_cache, [0, 0, 0, 0], k)
      vc_out = Nx.put_slice(v_cache, [0, 0, 0, 0], v)

      # Dual consumer on k and v: both cache put_slice and causal GQA FlashAttention
      qb = Nx.transpose(q, axes: [0, 2, 1, 3]) |> Nx.reshape({1, 2, 4, seq, 64})
      kb = Nx.transpose(k, axes: [0, 2, 1, 3])
      vb = Nx.transpose(v, axes: [0, 2, 1, 3])
      scores = Nx.multiply(Nx.dot(qb, [4], [0, 1], kb, [3], [0, 1]), 0.125)
      rows = Nx.iota({seq, seq}, axis: 0)
      cols = Nx.iota({seq, seq}, axis: 1)
      causal = Nx.less_equal(cols, rows)
      fill = Nx.Constants.neg_infinity(Nx.type(scores))
      masked = Nx.select(Nx.broadcast(causal, Nx.shape(scores), axes: [3, 4]), scores, fill)
      m = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
      e = Nx.exp(Nx.subtract(masked, m))
      probs = Nx.divide(e, Nx.sum(e, axes: [-1], keep_axes: true))

      attn =
        Nx.dot(probs, [4], [0, 1], vb, [2], [0, 1])
        |> Nx.reshape({1, 8, seq, 64})
        |> Nx.transpose(axes: [0, 2, 1, 3])

      {attn, kc_out, vc_out}
    end

    defn prefill_qkv_post_no_norm_dyn_offset(qkv, k_cache, v_cache, pos, cos, sin) do
      {_b, seq, _c} = Nx.shape(qkv)
      q = Nx.slice_along_axis(qkv, 0, 256, axis: -1) |> Nx.reshape({1, seq, 4, 64})
      k = Nx.slice_along_axis(qkv, 256, 128, axis: -1) |> Nx.reshape({1, seq, 2, 64})
      v = Nx.slice_along_axis(qkv, 384, 128, axis: -1) |> Nx.reshape({1, seq, 2, 64})

      q = rope_half_split(q, cos, sin)
      k = rope_half_split(k, cos, sin)

      kc_out = Nx.put_slice(k_cache, [0, pos, 0, 0], k)
      vc_out = Nx.put_slice(v_cache, [0, pos, 0, 0], v)

      # Non-zero dynamic offset with second consumer on k and v triggers dual-write output
      kv_sum = Nx.add(k, v)
      {q, kv_sum, kc_out, vc_out}
    end

    defn bshd_flash_causal(q, k, v) do
      {b, sq, hq, d} = Nx.shape(q)
      {_, skv, hkv, _} = Nx.shape(k)
      g = div(hq, hkv)
      qb = Nx.transpose(q, axes: [0, 2, 1, 3]) |> Nx.reshape({b, hkv, g, sq, d})
      kb = Nx.transpose(k, axes: [0, 2, 1, 3])
      vb = Nx.transpose(v, axes: [0, 2, 1, 3])
      scale = if d == 128, do: 0.08838834764831845, else: 0.125
      scores = Nx.multiply(Nx.dot(qb, [4], [0, 1], kb, [3], [0, 1]), scale)
      rows = Nx.iota({sq, skv}, axis: 0)
      cols = Nx.iota({sq, skv}, axis: 1)
      causal = Nx.less_equal(cols, Nx.add(rows, skv - sq))
      fill = Nx.Constants.neg_infinity(Nx.type(scores))
      masked = Nx.select(Nx.broadcast(causal, Nx.shape(scores), axes: [3, 4]), scores, fill)
      m = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
      e = Nx.exp(Nx.subtract(masked, m))
      probs = Nx.divide(e, Nx.sum(e, axes: [-1], keep_axes: true))

      Nx.dot(probs, [4], [0, 1], vb, [2], [0, 1])
      |> Nx.reshape({b, hq, sq, d})
      |> Nx.transpose(axes: [0, 2, 1, 3])
    end

    defn bshd_flash_unmasked(q, k, v) do
      {b, sq, hq, d} = Nx.shape(q)
      {_, _skv, hkv, _} = Nx.shape(k)
      g = div(hq, hkv)
      qb = Nx.transpose(q, axes: [0, 2, 1, 3]) |> Nx.reshape({b, hkv, g, sq, d})
      kb = Nx.transpose(k, axes: [0, 2, 1, 3])
      vb = Nx.transpose(v, axes: [0, 2, 1, 3])
      scale = if d == 128, do: 0.08838834764831845, else: 0.125
      scores = Nx.multiply(Nx.dot(qb, [4], [0, 1], kb, [3], [0, 1]), scale)
      m = Nx.reduce_max(scores, axes: [-1], keep_axes: true)
      e = Nx.exp(Nx.subtract(scores, m))
      probs = Nx.divide(e, Nx.sum(e, axes: [-1], keep_axes: true))

      Nx.dot(probs, [4], [0, 1], vb, [2], [0, 1])
      |> Nx.reshape({b, hq, sq, d})
      |> Nx.transpose(axes: [0, 2, 1, 3])
    end

    defn bhsd_flash_causal(q, k, v) do
      {b, hq, sq, d} = Nx.shape(q)
      {_, hkv, skv, _} = Nx.shape(k)
      g = div(hq, hkv)
      q5 = Nx.reshape(q, {b, hkv, g, sq, d})
      scale = if d == 128, do: 0.08838834764831845, else: 0.125
      scores = Nx.multiply(Nx.dot(q5, [4], [0, 1], k, [3], [0, 1]), scale)
      rows = Nx.iota({sq, skv}, axis: 0)
      cols = Nx.iota({sq, skv}, axis: 1)
      causal = Nx.less_equal(cols, Nx.add(rows, skv - sq))
      fill = Nx.Constants.neg_infinity(Nx.type(scores))
      masked = Nx.select(Nx.broadcast(causal, Nx.shape(scores), axes: [3, 4]), scores, fill)
      m = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
      e = Nx.exp(Nx.subtract(masked, m))
      probs = Nx.divide(e, Nx.sum(e, axes: [-1], keep_axes: true))
      Nx.dot(probs, [4], [0, 1], v, [2], [0, 1]) |> Nx.reshape({b, hq, sq, d})
    end

    defn bhsd_put_slice_dyn(cache, slice, pos) do
      Nx.put_slice(cache, [0, 0, pos, 0], slice)
    end

    defn last_axis_slice_dyn(x) do
      Nx.slice_along_axis(x, 64, 128, axis: -1)
    end
  end

  defp ref_eval_f32(fun, args) do
    f32_args =
      Enum.map(args, fn t ->
        if Nx.type(t) in [{:bf, 16}, {:f, 16}], do: Nx.as_type(t, :f32), else: t
      end)

    Nx.Defn.jit_apply(fun, f32_args, compiler: Nx.Defn.Evaluator)
  end

  defp ref_cpu_f32(fun, args) do
    f32_args =
      Enum.map(args, fn t ->
        if Nx.type(t) in [{:bf, 16}, {:f, 16}], do: Nx.as_type(t, :f32), else: t
      end)

    Nx.Defn.jit_apply(fun, f32_args, compiler: DarkFlameMaster, device: :cpu)
  end

  defp max_abs_err(got, ref) do
    got_cpu = Nx.backend_transfer(got, Nx.BinaryBackend) |> Nx.as_type(:f32)
    ref_cpu = Nx.backend_transfer(ref, Nx.BinaryBackend) |> Nx.as_type(:f32)
    Nx.reduce_max(Nx.abs(Nx.subtract(got_cpu, ref_cpu))) |> Nx.to_number()
  end

  defp rand_tensor(seed, shape, dtype, scale) do
    key = Nx.Random.key(seed)
    {t, _} = Nx.Random.normal(key, 0.0, scale, shape: shape, type: :f32)
    Nx.as_type(t, dtype)
  end

  describe "2D division-free split_elem codegen and execution" do
    test "emits 2D grid-stride indexing without runtime division or modulo" do
      {g, _} =
        Dynamic.build_graph(
          &PrefillOps.split_swiglu/1,
          [DarkFlameMaster.dyn({1, :seq, 24_576}, :bf16)],
          device: :gpu
        )

      assert [{:split_elem, _}] = g.stages
      code = Codegen.GPU.generate(g, target_accelerator: "apple-m5-metal4")

      assert code =~ "var _srow = Int(block_idx.y)"
      assert code =~ "min(Int(_dim_0), 65535)"
      refute code =~ "// UInt("
      refute code =~ "% UInt("
    end

    @tag :gpu
    test "matches evaluator parity on odd widths, vectorized widths, and >65535 rows grid-stride" do
      for {shape, dt, tol} <- [
            {{13, 14}, :f32, 1.0e-5},
            {{13, 14}, :bf16, 0.03},
            {{2, 37, 134}, :bf16, 0.03},
            {{70_000, 16}, :f16, 0.01},
            {{70_000, 14}, :f32, 1.0e-5}
          ] do
        x = rand_tensor(elem(shape, 0) + elem(shape, tuple_size(shape) - 1), shape, dt, 0.6)
        ref = ref_eval_f32(&PrefillOps.split_swiglu/1, [x])

        f =
          DarkFlameMaster.compile(&PrefillOps.split_swiglu/1, [Nx.template(shape, dt)],
            device: :gpu
          )

        got = f.(Nx.backend_transfer(x, @gpu_backend))

        err = max_abs_err(got, ref)
        assert err <= tol, "split_swiglu #{inspect(shape)} #{dt} err=#{err}"
      end
    end
  end

  describe "prefill horizontal :qkv_post fusion and buffer donation" do
    test "fuses symbolic-seq prefill QKV split + QK-norm + RoPE + KV put_slice with dual consumers and donates caches" do
      kc_t = Nx.template({1, 256, 2, 64}, :bf16) |> Nx.donatable()
      vc_t = Nx.template({1, 256, 2, 64}, :bf16) |> Nx.donatable()

      {g, _} =
        Dynamic.build_graph(
          &PrefillOps.prefill_qkv_post_with_norm_attn/7,
          [
            DarkFlameMaster.dyn({1, :seq, 768}, :bf16),
            kc_t,
            vc_t,
            Nx.template({64}, :bf16),
            Nx.template({64}, :bf16),
            DarkFlameMaster.dyn({1, :seq, 1, 32}, :bf16),
            DarkFlameMaster.dyn({1, :seq, 1, 32}, :bf16)
          ],
          device: :gpu
        )

      kinds = Enum.map(g.stages, &elem(&1, 0))
      assert :qkv_post in kinds
      assert :flash_attention in kinds
      refute :slice in kinds
      refute :rope in kinds
      refute :put_slice in kinds

      plan = Donation.plan(g)
      assert Enum.at(plan, 1) >= 0
      assert Enum.at(plan, 2) >= 0
    end

    test "fuses non-zero dynamic-offset prefill :qkv_post without QK-norm using dual-write" do
      kc_t = Nx.template({1, 256, 2, 64}, :f32) |> Nx.donatable()
      vc_t = Nx.template({1, 256, 2, 64}, :f32) |> Nx.donatable()

      {g, _} =
        Dynamic.build_graph(
          &PrefillOps.prefill_qkv_post_no_norm_dyn_offset/6,
          [
            DarkFlameMaster.dyn({1, :seq, 512}, :f32),
            kc_t,
            vc_t,
            Nx.template({}, :s64),
            DarkFlameMaster.dyn({1, :seq, 1, 32}, :f32),
            DarkFlameMaster.dyn({1, :seq, 1, 32}, :f32)
          ],
          device: :gpu
        )

      assert [{:qkv_post, st} | _] = g.stages
      assert st.k_slice_out != nil
      assert st.v_slice_out != nil
      assert st.q_norm_denom == nil
      assert st.k_norm_denom == nil

      plan = Donation.plan(g)
      assert Enum.at(plan, 2) >= 0
      assert Enum.at(plan, 3) >= 0
    end

    @tag :gpu
    test "executes fused prefill :qkv_post with exact numerical parity (both zero-start view_alias and dynamic-offset dual-write)" do
      kc_t = Nx.template({1, 128, 2, 64}, :bf16) |> Nx.donatable()
      vc_t = Nx.template({1, 128, 2, 64}, :bf16) |> Nx.donatable()

      f_norm =
        DarkFlameMaster.compile(
          &PrefillOps.prefill_qkv_post_with_norm_attn/7,
          [
            DarkFlameMaster.dyn({1, :seq, 768}, :bf16),
            kc_t,
            vc_t,
            Nx.template({64}, :bf16),
            Nx.template({64}, :bf16),
            DarkFlameMaster.dyn({1, :seq, 1, 32}, :bf16),
            DarkFlameMaster.dyn({1, :seq, 1, 32}, :bf16)
          ],
          device: :gpu
        )

      qn = rand_tensor(101, {64}, :bf16, 0.5) |> Nx.add(Nx.tensor(1.0, type: :bf16))
      kn = rand_tensor(102, {64}, :bf16, 0.5) |> Nx.add(Nx.tensor(1.0, type: :bf16))

      for seq <- [1, 17, 64] do
        qkv = rand_tensor(200 + seq, {1, seq, 768}, :bf16, 0.4)
        kc = Nx.broadcast(Nx.tensor(0.0, type: :bf16), {1, 128, 2, 64})
        vc = Nx.broadcast(Nx.tensor(0.0, type: :bf16), {1, 128, 2, 64})
        angles = Nx.multiply(Nx.iota({1, seq, 1, 32}, axis: 1, type: :f32), 0.05)
        cos = Nx.cos(angles) |> Nx.as_type(:bf16)
        sin = Nx.sin(angles) |> Nx.as_type(:bf16)

        {ref_attn, ref_kc, ref_vc} =
          ref_eval_f32(&PrefillOps.prefill_qkv_post_with_norm_attn/7, [
            qkv,
            kc,
            vc,
            qn,
            kn,
            cos,
            sin
          ])

        {got_attn, got_kc, got_vc} =
          f_norm.(
            Nx.backend_transfer(qkv, @gpu_backend),
            Nx.backend_transfer(kc, @gpu_backend) |> Nx.donatable(),
            Nx.backend_transfer(vc, @gpu_backend) |> Nx.donatable(),
            Nx.backend_transfer(qn, @gpu_backend),
            Nx.backend_transfer(kn, @gpu_backend),
            Nx.backend_transfer(cos, @gpu_backend),
            Nx.backend_transfer(sin, @gpu_backend)
          )

        assert max_abs_err(got_attn, ref_attn) <= 0.05
        assert max_abs_err(got_kc, ref_kc) <= 0.05
        assert max_abs_err(got_vc, ref_vc) <= 0.01
      end

      # Dynamic non-zero offset dual-write without QK-norm
      kc_f32_t = Nx.template({1, 128, 2, 64}, :f32) |> Nx.donatable()
      vc_f32_t = Nx.template({1, 128, 2, 64}, :f32) |> Nx.donatable()

      f_dyn =
        DarkFlameMaster.compile(
          &PrefillOps.prefill_qkv_post_no_norm_dyn_offset/6,
          [
            DarkFlameMaster.dyn({1, :seq, 512}, :f32),
            kc_f32_t,
            vc_f32_t,
            Nx.template({}, :s64),
            DarkFlameMaster.dyn({1, :seq, 1, 32}, :f32),
            DarkFlameMaster.dyn({1, :seq, 1, 32}, :f32)
          ],
          device: :gpu
        )

      seq = 19
      pos = Nx.tensor(23, type: :s64)
      qkv = rand_tensor(301, {1, seq, 512}, :f32, 0.4)
      kc = rand_tensor(302, {1, 128, 2, 64}, :f32, 0.1)
      vc = rand_tensor(303, {1, 128, 2, 64}, :f32, 0.1)
      angles = Nx.multiply(Nx.iota({1, seq, 1, 32}, axis: 1, type: :f32), 0.07)
      cos = Nx.cos(angles)
      sin = Nx.sin(angles)

      {ref_q, ref_sum, ref_kc, ref_vc} =
        ref_eval_f32(&PrefillOps.prefill_qkv_post_no_norm_dyn_offset/6, [
          qkv,
          kc,
          vc,
          pos,
          cos,
          sin
        ])

      {got_q, got_sum, got_kc, got_vc} =
        f_dyn.(
          Nx.backend_transfer(qkv, @gpu_backend),
          Nx.backend_transfer(kc, @gpu_backend) |> Nx.donatable(),
          Nx.backend_transfer(vc, @gpu_backend) |> Nx.donatable(),
          Nx.backend_transfer(pos, @gpu_backend),
          Nx.backend_transfer(cos, @gpu_backend),
          Nx.backend_transfer(sin, @gpu_backend)
        )

      assert max_abs_err(got_q, ref_q) <= 1.0e-5
      assert max_abs_err(got_sum, ref_sum) <= 1.0e-5
      assert max_abs_err(got_kc, ref_kc) <= 1.0e-5
      assert max_abs_err(got_vc, ref_vc) <= 1.0e-5
    end
  end

  describe "warp_sum + single-barrier rms_norm and slab slice/put_slice" do
    test "rms_norm emits warp_sum and single-barrier reduction; slab slice/put_slice avoid 64-bit dynamic divisions" do
      {g_rms, _} =
        Dynamic.build_graph(
          &PrefillOps.rms_norm/2,
          [DarkFlameMaster.dyn({1, :seq, 4096}, :bf16), Nx.template({4096}, :bf16)],
          device: :gpu
        )

      assert [{:rms_norm, _}] = g_rms.stages
      rms_code = Codegen.GPU.generate(g_rms, target_accelerator: "apple-m5-metal4")
      assert rms_code =~ "warp_sum("
      refute rms_code =~ "while _s > 0:"

      {g_ps, _} =
        Dynamic.build_graph(
          &PrefillOps.bhsd_put_slice_dyn/3,
          [
            Nx.template({1, 8, 2048, 128}, :bf16) |> Nx.donatable(),
            DarkFlameMaster.dyn({1, 8, :seq, 128}, :bf16),
            Nx.template({}, :s64)
          ],
          device: :gpu
        )

      ps_code = Codegen.GPU.generate(g_ps, target_accelerator: "apple-m5-metal4")
      assert ps_code =~ "unsafe_load[width=4]"
      assert ps_code =~ "unsafe_store[width=4]"
      refute ps_code =~ "% Int(_dim_0)"

      {g_sl, _} =
        Dynamic.build_graph(
          &PrefillOps.last_axis_slice_dyn/1,
          [DarkFlameMaster.dyn({1, :seq, 256}, :bf16)],
          device: :gpu
        )

      sl_code = Codegen.GPU.generate(g_sl, target_accelerator: "apple-m5-metal4")
      assert sl_code =~ "var _row = Int(block_idx.y)"
      refute sl_code =~ "% Int(_dim_0)"
    end

    @tag :gpu
    test "warp_sum rms_norm matches evaluator across widths (odd, <=1024, 2048, 4096, 5120, >8192) and slab put_slice/slice match parity" do
      for {rows, cols, dt, tol} <- [
            {7, 13, :f32, 1.0e-5},
            {17, 128, :bf16, 0.05},
            {19, 1024, :bf16, 0.05},
            {13, 2048, :f16, 0.015},
            {32, 4096, :bf16, 0.05},
            {9, 5120, :bf16, 0.05},
            {5, 10_240, :f32, 1.0e-5}
          ] do
        x = rand_tensor(rows * 31 + cols, {rows, cols}, dt, 0.5)
        w = rand_tensor(cols + 17, {cols}, dt, 0.4) |> Nx.add(Nx.tensor(1.0, type: dt))
        ref = ref_eval_f32(&PrefillOps.rms_norm/2, [x, w])

        f =
          DarkFlameMaster.compile(
            &PrefillOps.rms_norm/2,
            [Nx.template({rows, cols}, dt), Nx.template({cols}, dt)],
            device: :gpu
          )

        got = f.(Nx.backend_transfer(x, @gpu_backend), Nx.backend_transfer(w, @gpu_backend))
        err = max_abs_err(got, ref)
        assert err <= tol, "rms_norm #{rows}x#{cols} #{dt} err=#{err}"
      end

      # BHSD slab put_slice with dynamic seq and dynamic pos
      f_ps =
        DarkFlameMaster.compile(
          &PrefillOps.bhsd_put_slice_dyn/3,
          [
            Nx.template({1, 8, 128, 128}, :bf16) |> Nx.donatable(),
            DarkFlameMaster.dyn({1, 8, :seq, 128}, :bf16),
            Nx.template({}, :s64)
          ],
          device: :gpu
        )

      cache = rand_tensor(401, {1, 8, 128, 128}, :bf16, 0.2)
      sl = rand_tensor(402, {1, 8, 19, 128}, :bf16, 0.5)
      pos = Nx.tensor(37, type: :s64)

      ref_ps = ref_eval_f32(&PrefillOps.bhsd_put_slice_dyn/3, [cache, sl, pos])

      got_ps =
        f_ps.(
          Nx.backend_transfer(cache, @gpu_backend) |> Nx.donatable(),
          Nx.backend_transfer(sl, @gpu_backend),
          Nx.backend_transfer(pos, @gpu_backend)
        )

      assert max_abs_err(got_ps, ref_ps) == 0.0

      # Contiguous inner-slab last-axis slice with dynamic seq
      f_sl =
        DarkFlameMaster.compile(
          &PrefillOps.last_axis_slice_dyn/1,
          [DarkFlameMaster.dyn({1, :seq, 256}, :bf16)],
          device: :gpu
        )

      x_sl = rand_tensor(403, {1, 29, 256}, :bf16, 0.4)
      ref_sl = ref_eval_f32(&PrefillOps.last_axis_slice_dyn/1, [x_sl])
      got_sl = f_sl.(Nx.backend_transfer(x_sl, @gpu_backend))
      assert max_abs_err(got_sl, ref_sl) == 0.0
    end
  end

  describe "Metal 4 SMEM-tiled FlashAttention prefill" do
    test "emits cached _dfm_gpu_flash_prefill_apple_m5 on apple-m5-metal4 with zero scratch while preserving other targets" do
      {g_bshd, _} =
        Dynamic.build_graph(
          &PrefillOps.bshd_flash_causal/3,
          [
            DarkFlameMaster.dyn({1, :seq, 32, 128}, :bf16),
            DarkFlameMaster.dyn({1, :seq, 8, 128}, :bf16),
            DarkFlameMaster.dyn({1, :seq, 8, 128}, :bf16)
          ],
          device: :gpu
        )

      m5_code = Codegen.GPU.generate(g_bshd, target_accelerator: "apple-m5-metal4")
      assert m5_code =~ "def _dfm_gpu_flash_prefill_apple_m5["
      assert m5_code =~ "compile_function[_dfm_gpu_flash_prefill_apple_m5["
      refute m5_code =~ "flash_attention("

      # BHSD also requires zero scratch on apple-m5-metal4
      {g_bhsd, _} =
        Dynamic.build_graph(
          &PrefillOps.bhsd_flash_causal/3,
          [
            DarkFlameMaster.dyn({1, 8, :seq, 64}, :f16),
            DarkFlameMaster.dyn({1, 2, :seq, 64}, :f16),
            DarkFlameMaster.dyn({1, 2, :seq, 64}, :f16)
          ],
          device: :gpu
        )

      assert Codegen.GPU.scratch_layout(g_bhsd, target_accelerator: "apple-m5-metal4").total_bytes ==
               0

      # Non-M5 targets remain untouched
      for target <- ["sm_80", "sm_90a", "sm_120a", "gfx942", "gfx1100", "apple-m1"] do
        code = Codegen.GPU.generate(g_bshd, target_accelerator: target)
        refute code =~ "_dfm_gpu_flash_prefill_apple_m5"
      end
    end

    @tag :gpu
    test "matches evaluator across causal/non-causal, GQA groups, ragged S, rectangular chunked prefill, D=64/128, BSHD/BHSD, and f16/bf16/f32" do
      # Dynamic symbolic :seq BSHD causal across ragged and large sequence lengths
      f_dyn =
        DarkFlameMaster.compile(
          &PrefillOps.bshd_flash_causal/3,
          [
            DarkFlameMaster.dyn({1, :seq, 16, 128}, :bf16),
            DarkFlameMaster.dyn({1, :seq, 4, 128}, :bf16),
            DarkFlameMaster.dyn({1, :seq, 4, 128}, :bf16)
          ],
          device: :gpu
        )

      for seq <- [17, 63, 128, 130, 512] do
        q = rand_tensor(500 + seq, {1, seq, 16, 128}, :bf16, 0.35)
        k = rand_tensor(600 + seq, {1, seq, 4, 128}, :bf16, 0.35)
        v = rand_tensor(700 + seq, {1, seq, 4, 128}, :bf16, 0.35)

        ref =
          if seq <= 130 do
            ref_eval_f32(&PrefillOps.bshd_flash_causal/3, [q, k, v])
          else
            ref_cpu_f32(&PrefillOps.bshd_flash_causal/3, [q, k, v])
          end

        got =
          f_dyn.(
            Nx.backend_transfer(q, @gpu_backend),
            Nx.backend_transfer(k, @gpu_backend),
            Nx.backend_transfer(v, @gpu_backend)
          )

        err = max_abs_err(got, ref)
        assert err <= 0.02, "BSHD causal bf16 D=128 S=#{seq} err=#{err}"
      end

      # Diverse matrix: layouts, masking, GQA groups (1, 2, 4, 5), rectangular Sq < Skv, D=64/128, f16/bf16/f32
      cases = [
        {:bshd, :causal, 2, 63, 63, 8, 8, 64, :f16, 0.01},
        {:bshd, :causal, 1, 37, 89, 10, 2, 128, :f16, 0.01},
        {:bshd, :none, 2, 45, 73, 6, 3, 64, :bf16, 0.02},
        {:bshd, :none, 1, 65, 65, 8, 2, 128, :f32, 5.0e-4},
        {:bhsd, :causal, 2, 33, 67, 8, 4, 64, :f32, 5.0e-4},
        {:bhsd, :causal, 1, 129, 129, 8, 2, 128, :bf16, 0.02}
      ]

      for {layout, mask, b, sq, skv, hq, hkv, d, dt, tol} <- cases do
        {q_shape, kv_shape, fun} =
          case {layout, mask} do
            {:bshd, :causal} ->
              {{b, sq, hq, d}, {b, skv, hkv, d}, &PrefillOps.bshd_flash_causal/3}

            {:bshd, :none} ->
              {{b, sq, hq, d}, {b, skv, hkv, d}, &PrefillOps.bshd_flash_unmasked/3}

            {:bhsd, :causal} ->
              {{b, hq, sq, d}, {b, hkv, skv, d}, &PrefillOps.bhsd_flash_causal/3}
          end

        seed = b * 1000 + sq * 17 + skv * 7 + hq * 3 + d
        q = rand_tensor(seed, q_shape, dt, 0.35)
        k = rand_tensor(seed + 1, kv_shape, dt, 0.35)
        v = rand_tensor(seed + 2, kv_shape, dt, 0.35)

        ref = ref_eval_f32(fun, [q, k, v])

        f =
          DarkFlameMaster.compile(
            fun,
            [Nx.template(q_shape, dt), Nx.template(kv_shape, dt), Nx.template(kv_shape, dt)],
            device: :gpu
          )

        got =
          f.(
            Nx.backend_transfer(q, @gpu_backend),
            Nx.backend_transfer(k, @gpu_backend),
            Nx.backend_transfer(v, @gpu_backend)
          )

        err = max_abs_err(got, ref)

        assert err <= tol,
               "FA #{layout} #{mask} B=#{b} Sq=#{sq} Skv=#{skv} H=#{hq}/#{hkv} D=#{d} #{dt} err=#{err}"
      end

      # Large finite scores near 2.56e38 where s * LOG2E overflows Float32 must not produce NaN
      unscaled_causal = fn q, k, v ->
        qt = Nx.transpose(q, axes: [0, 2, 1, 3])
        kt = Nx.transpose(k, axes: [0, 2, 1, 3])
        vt = Nx.transpose(v, axes: [0, 2, 1, 3])
        scores = Nx.dot(qt, [3], [0, 1], kt, [3], [0, 1])
        mask = Nx.less_equal(Nx.iota({32, 32}, axis: 1), Nx.iota({32, 32}, axis: 0))
        fill = Nx.Constants.neg_infinity(:f32)
        masked = Nx.select(Nx.broadcast(mask, {1, 4, 32, 32}, axes: [2, 3]), scores, fill)
        mx = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
        ex = Nx.exp(Nx.subtract(masked, mx))
        probs = Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
        Nx.dot(probs, [3], [0, 1], vt, [2], [0, 1]) |> Nx.transpose(axes: [0, 2, 1, 3])
      end

      q_hi = Nx.broadcast(Nx.tensor(2.0e18, type: :f32), {1, 32, 4, 64})
      k_hi = Nx.broadcast(Nx.tensor(2.0e18, type: :f32), {1, 32, 4, 64})
      v_hi = rand_tensor(777, {1, 32, 4, 64}, :f32, 0.35)

      f_hi =
        DarkFlameMaster.compile(
          unscaled_causal,
          [
            Nx.template({1, 32, 4, 64}, :f32),
            Nx.template({1, 32, 4, 64}, :f32),
            Nx.template({1, 32, 4, 64}, :f32)
          ],
          device: :gpu
        )

      got_hi =
        f_hi.(
          Nx.backend_transfer(q_hi, @gpu_backend),
          Nx.backend_transfer(k_hi, @gpu_backend),
          Nx.backend_transfer(v_hi, @gpu_backend)
        )
        |> Nx.backend_copy(Nx.BinaryBackend)

      assert Nx.to_number(Nx.any(Nx.is_nan(got_hi))) == 0
      assert Nx.to_number(Nx.any(Nx.is_infinity(got_hi))) == 0
      ref_hi = ref_eval_f32(unscaled_causal, [q_hi, k_hi, v_hi])
      assert max_abs_err(got_hi, ref_hi) <= 1.0e-3
    end

    @tag :gpu
    test "caps grid_dim.y/z <= 65535 with grid-stride loops across transpose, small-N, fallback GEMM, quant GEMV, and top_k" do
      batched_dot_fn = fn a, b -> Nx.dot(a, [1], [0], b, [1], [0]) end
      small_n_dot_fn = fn a, b -> Nx.dot(a, [1], b, [1]) end
      fallback_2d_fn = fn a, b -> Nx.dot(a, b) end
      fallback_batched_fn = fn a, b -> Nx.dot(a, [2], [0], b, [1], [0]) end
      qmm_fn = fn x, qw -> DarkFlameMaster.Quantization.matmul(x, qw) end
      topk_fn = fn x -> Nx.top_k(x, k: 2) end

      batched_src =
        DarkFlameMaster.to_mojo(
          batched_dot_fn,
          [Nx.template({65_536, 9, 9}, :f32), Nx.template({65_536, 9, 1}, :f32)],
          device: :gpu
        )

      small_n_src =
        DarkFlameMaster.to_mojo(
          small_n_dot_fn,
          [Nx.template({1_048_561, 2}, :f32), Nx.template({3, 2}, :f32)],
          device: :gpu
        )

      fb_2d_src =
        DarkFlameMaster.to_mojo(
          fallback_2d_fn,
          [Nx.template({1_048_561, 2}, :s32), Nx.template({2, 1}, :s32)],
          device: :gpu
        )

      fb_batched_src =
        DarkFlameMaster.to_mojo(
          fallback_batched_fn,
          [Nx.template({65_536, 4, 2}, :s32), Nx.template({65_536, 2, 4}, :s32)],
          device: :gpu
        )

      qw_small =
        DarkFlameMaster.Quantization.quantize(
          Nx.broadcast(Nx.tensor(0.25, type: :f32), {8, 64}),
          bits: 4,
          group_size: 64,
          mode: :affine
        )

      qw_small_w8 =
        DarkFlameMaster.Quantization.quantize(
          Nx.broadcast(Nx.tensor(0.25, type: :f32), {8, 64}),
          bits: 8,
          group_size: 64,
          mode: :affine
        )

      qmm_gemv_src =
        DarkFlameMaster.to_mojo(
          qmm_fn,
          [Nx.template({262_141, 64}, :f16), qw_small],
          device: :gpu
        )

      qmm_gemv_w8_src =
        DarkFlameMaster.to_mojo(
          qmm_fn,
          [Nx.template({262_141, 64}, :f16), qw_small_w8],
          device: :gpu
        )

      topk_src =
        DarkFlameMaster.to_mojo(
          topk_fn,
          [Nx.template({65_536, 8}, :f32)],
          device: :gpu
        )

      assert batched_src =~ "_dfm_gpu_transpose_tiled["
      assert small_n_src =~ "_dfm_gpu_small_n_gemm["
      assert fb_2d_src =~ "var row_stride = Int(grid_dim.y * block_dim.y)"
      assert fb_batched_src =~ "var batch = Int(block_idx.z)"
      assert qmm_gemv_src =~ "_dfm_gpu_qmm_gemv_w4["
      assert qmm_gemv_w8_src =~ "_dfm_gpu_qmm_gemv_w8["
      assert topk_src =~ "_dfm_gpu_topk_"

      # Balanced top-level comma splitter so nested min((...) + ..., 65535) expressions stay intact
      split_top_level = fn str ->
        {parts, cur, _depth} =
          str
          |> String.graphemes()
          |> Enum.reduce({[], [], 0}, fn
            ",", {acc, buf, 0} ->
              {[buf |> Enum.reverse() |> Enum.join() | acc], [], 0}

            "(", {acc, buf, d} ->
              {acc, ["(" | buf], d + 1}

            ")", {acc, buf, d} ->
              {acc, [")" | buf], max(d - 1, 0)}

            ch, {acc, buf, d} ->
              {acc, [ch | buf], d}
          end)

        [cur |> Enum.reverse() |> Enum.join() | parts] |> Enum.reverse()
      end

      # Validate every multi-dim grid_dim=(x, y[, z]) launch has y and z capped <= 65535
      assert_capped = fn expr ->
        trimmed = String.trim(expr)

        case Integer.parse(trimmed) do
          {n, ""} -> assert n <= 65_535, "uncapped grid_dim literal #{n} > 65535"
          _ -> assert trimmed =~ "65535", "uncapped dynamic grid_dim expression: #{trimmed}"
        end
      end

      for src <- [
            batched_src,
            small_n_src,
            fb_2d_src,
            fb_batched_src,
            qmm_gemv_src,
            qmm_gemv_w8_src
          ] do
        matches = Regex.scan(~r/grid_dim=\(([^\n]+)\),\s+block_dim=/, src)
        assert matches != [], "expected at least one multi-dim grid_dim=(...) launch"

        for [_, inner] <- matches do
          parts = split_top_level.(inner)
          if length(parts) >= 2, do: assert_capped.(Enum.at(parts, 1))
          if length(parts) >= 3, do: assert_capped.(Enum.at(parts, 2))
        end
      end

      topk_matches = Regex.scan(~r/grid_dim=([^\n]+),\s+block_dim=/, topk_src)
      assert topk_matches != []
      for [_, gx] <- topk_matches, do: assert_capped.(gx)

      # W4/W8 GPU GEMV grid-stride loops must pass m_total as Int64 and track m_base/m_stride in Int
      for qsrc <- [qmm_gemv_src, qmm_gemv_w8_src] do
        assert qsrc =~ "m_total: Int64,"
        assert qsrc =~ "Int64(262141)"
        assert qsrc =~ "var m_base = Int(block_idx.y) * 4"
        assert qsrc =~ "var m_stride = Int(grid_dim.y) * 4"
        assert qsrc =~ "var m_limit = Int(m_total)"
      end

      assert small_n_src =~ "min("

      a_b = rand_tensor(801, {65_536, 9, 9}, :f32, 0.2)
      b_b = rand_tensor(802, {65_536, 9, 1}, :f32, 0.2)
      got_b = DarkFlameMaster.jit(batched_dot_fn, device: :gpu).(a_b, b_b)
      ref_b = Nx.Defn.jit_apply(batched_dot_fn, [a_b, b_b], compiler: Nx.Defn.Evaluator)
      assert max_abs_err(got_b, ref_b) <= 1.0e-4

      a_s = rand_tensor(803, {1_048_561, 2}, :f32, 0.2)
      b_s = rand_tensor(804, {3, 2}, :f32, 0.2)
      got_s = DarkFlameMaster.jit(small_n_dot_fn, device: :gpu).(a_s, b_s)
      ref_s = Nx.Defn.jit_apply(small_n_dot_fn, [a_s, b_s], compiler: Nx.Defn.Evaluator)
      assert max_abs_err(got_s, ref_s) <= 1.0e-4

      # Live GPU execution for fallback 2D GEMM (grid_dim.y > 65535), fallback batched GEMM (grid_dim.z > 65535), and top_k
      a_fb = Nx.broadcast(Nx.tensor(1, type: :s32), {1_048_561, 2})
      b_fb = Nx.tensor([[3], [4]], type: :s32)
      got_fb = DarkFlameMaster.jit(fallback_2d_fn, device: :gpu).(a_fb, b_fb)
      assert Nx.to_number(got_fb[0][0]) == 7
      assert Nx.to_number(got_fb[1_048_560][0]) == 7

      a_bb = Nx.broadcast(Nx.tensor(2, type: :s32), {65_536, 4, 2})
      b_bb = Nx.broadcast(Nx.tensor(3, type: :s32), {65_536, 2, 4})
      got_bb = DarkFlameMaster.jit(fallback_batched_fn, device: :gpu).(a_bb, b_bb)
      assert Nx.to_number(got_bb[0][0][0]) == 12
      assert Nx.to_number(got_bb[65_535][3][3]) == 12

      x_tk = Nx.iota({65_536, 8}, axis: 1, type: :f32)
      {tk_v, tk_i} = DarkFlameMaster.jit(topk_fn, device: :gpu).(x_tk)
      assert Nx.to_flat_list(tk_v[65_535]) == [7.0, 6.0]
      assert Nx.to_flat_list(tk_i[65_535]) == [7, 6]

      # Live GPU execution for mixed-precision W4 and W8 quant GEMV with M > 65535 * 4
      x_qm = Nx.broadcast(Nx.tensor(1.0, type: :f16), {262_141, 64})
      got_qm = DarkFlameMaster.jit(qmm_fn, device: :gpu).(x_qm, qw_small)
      assert abs(Nx.to_number(got_qm[0][0]) - 16.0) < 0.5
      assert abs(Nx.to_number(got_qm[262_140][7]) - 16.0) < 0.5

      got_qm_w8 = DarkFlameMaster.jit(qmm_fn, device: :gpu).(x_qm, qw_small_w8)
      assert abs(Nx.to_number(got_qm_w8[0][0]) - 16.0) < 0.5
      assert abs(Nx.to_number(got_qm_w8[262_140][7]) - 16.0) < 0.5
    end

    @tag :gpu
    test "qkv_post preserves RMSNorm cast_before_gamma? without f16 overflow" do
      base_vec = Nx.tensor(List.duplicate([1.0, 2.0], 32) |> List.flatten(), type: :f16)
      q_in = Nx.broadcast(base_vec, {1, 2, 8, 64})
      k_in = Nx.broadcast(base_vec, {1, 2, 2, 64})
      v_in = Nx.broadcast(base_vec, {1, 2, 2, 64})
      k_cache = Nx.broadcast(Nx.tensor(0.0, type: :f16), {1, 4, 2, 64})
      v_cache = Nx.broadcast(Nx.tensor(0.0, type: :f16), {1, 4, 2, 64})
      q_norm = Nx.broadcast(Nx.tensor(51_808.0, type: :f16), {64})
      k_norm = Nx.broadcast(Nx.tensor(51_808.0, type: :f16), {64})
      cos_t = Nx.broadcast(Nx.tensor(1.0, type: :f16), {1, 2, 1, 32})
      sin_t = Nx.broadcast(Nx.tensor(0.0, type: :f16), {1, 2, 1, 32})

      args = [q_in, k_in, v_in, k_cache, v_cache, q_norm, k_norm, cos_t, sin_t]

      g =
        DarkFlameMaster.to_graph(&PrefillOps.prefill_qkv_post_f16_cast_before_gamma/9, args,
          device: :gpu
        )

      assert Enum.any?(
               g.stages,
               &match?(
                 {:qkv_post, %{q_norm_cast_before_gamma?: true, k_norm_cast_before_gamma?: true}},
                 &1
               )
             )

      {gq, gkc, gvc} =
        DarkFlameMaster.jit(&PrefillOps.prefill_qkv_post_f16_cast_before_gamma/9, device: :gpu)
        |> apply(args)

      {rq, rkc, rvc} =
        Nx.Defn.jit_apply(&PrefillOps.prefill_qkv_post_f16_cast_before_gamma/9, args,
          compiler: Nx.Defn.Evaluator
        )

      assert Nx.to_number(Nx.any(Nx.is_infinity(gq))) == 0
      assert Nx.to_number(Nx.any(Nx.is_infinity(gkc))) == 0
      assert max_abs_err(gq, rq) <= 64.0
      assert max_abs_err(gkc, rkc) <= 64.0
      assert max_abs_err(gvc, rvc) <= 1.0e-3
    end

    @tag :gpu
    test "qkv_post stage preceding a weighted combine and small GEMM lowers cleanly without KeyError" do
      key = Nx.Random.key(850)
      {qkv, key} = Nx.Random.normal(key, 0.0, 0.4, shape: {1, 8, 768}, type: :bf16)
      {k_cache, key} = Nx.Random.normal(key, 0.0, 0.1, shape: {1, 16, 2, 64}, type: :bf16)
      {v_cache, key} = Nx.Random.normal(key, 0.0, 0.1, shape: {1, 16, 2, 64}, type: :bf16)
      {q_norm, key} = Nx.Random.normal(key, 1.0, 0.1, shape: {64}, type: :bf16)
      {k_norm, key} = Nx.Random.normal(key, 1.0, 0.1, shape: {64}, type: :bf16)
      {ang, key} = Nx.Random.normal(key, 0.0, 1.0, shape: {1, 8, 1, 32}, type: :f32)
      cos_t = Nx.as_type(Nx.cos(ang), :bf16)
      sin_t = Nx.as_type(Nx.sin(ang), :bf16)
      {x_c, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {4, 2, 16}, type: :f32)
      {w_c, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {4, 2}, type: :f32)
      {a_sm, key} = Nx.Random.normal(key, 0.0, 0.5, shape: {4, 16}, type: :f32)
      {b_sm, _} = Nx.Random.normal(key, 0.0, 0.5, shape: {3, 16}, type: :f32)

      fun = fn qkv_, kc, vc, qn, kn, c, s, xc, wc, asm, bsm ->
        {attn, kc_out, vc_out} =
          PrefillOps.prefill_qkv_post_with_norm_attn(qkv_, kc, vc, qn, kn, c, s)

        comb = Nx.sum(Nx.multiply(xc, Nx.new_axis(wc, -1)), axes: [1])
        small = Nx.dot(asm, [1], bsm, [1])
        {attn, kc_out, vc_out, comb, small}
      end

      args = [qkv, k_cache, v_cache, q_norm, k_norm, cos_t, sin_t, x_c, w_c, a_sm, b_sm]
      g = DarkFlameMaster.to_graph(fun, args, device: :gpu)
      assert Enum.any?(g.stages, &match?({:qkv_post, _}, &1))
      assert Enum.any?(g.stages, &match?({:weighted_combine, _}, &1))

      {ga, gkc, gvc, gcomb, gsmall} = DarkFlameMaster.jit(fun, device: :gpu) |> apply(args)
      {ra, rkc, rvc, rcomb, rsmall} = Nx.Defn.jit_apply(fun, args, compiler: Nx.Defn.Evaluator)
      assert max_abs_err(ga, ra) <= 5.0e-2
      assert max_abs_err(gkc, rkc) <= 5.0e-2
      assert max_abs_err(gvc, rvc) <= 5.0e-2
      assert max_abs_err(gcomb, rcomb) <= 1.0e-4
      assert max_abs_err(gsmall, rsmall) <= 1.0e-4
    end
  end
end
