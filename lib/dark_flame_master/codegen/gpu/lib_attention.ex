defmodule DarkFlameMaster.Codegen.GPU.LibAttention do
  @moduledoc false

  def emit_gpu_flash_decode_split_helper do
    """
    def _dfm_gpu_flash_decode_split[
        dtype: DType,
        D: Int,
        q_bshd: Bool,
        k_bshd: Bool,
        v_bshd: Bool,
        o_bshd: Bool,
        k_transposed: Bool,
        has_mask: Bool,
        mask_batched: Bool,
        causal: Bool,
        BLOCK: Int,
        has_bias: Bool = False,
        bias_dt: DType = DType.float32,
    ](
        q_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        k_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        v_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        mask_ptr: Pointer[UInt8, MutAnyOrigin],
        bias_ptr: Pointer[Scalar[bias_dt], MutAnyOrigin],
        part_o: Pointer[Float32, MutAnyOrigin],
        part_ml: Pointer[Float32, MutAnyOrigin],
        out_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        h_q: Int32,
        h_kv: Int32,
        s_q: Int32,
        s_kv: Int32,
        num_splits: Int32,
        scale: Float32,
        mb_s: Int32,
        mh_s: Int32,
        mq_s: Int32,
    ):
        comptime NWARPS = BLOCK // WARP_SIZE
        comptime VEC = 8 if (D % 8 == 0 and D > 128) else (4 if (D % 4 == 0 and D > 64) else (2 if (D % 2 == 0 and D > 32) else 1))
        comptime ELEM_B = 8 if dtype == DType.float64 else (4 if dtype == DType.float32 else (2 if (dtype == DType.float16 or dtype == DType.bfloat16) else 1))
        comptime KV_ALN = 16 if (VEC * ELEM_B >= 16) else (8 if (VEC * ELEM_B >= 8) else (4 if (VEC * ELEM_B >= 4) else 1))
        comptime LOG2E = Float32(1.4426950408889634)

        var row_id = Int(block_idx.x)
        var split_id = Int(block_idx.y)
        var sq = row_id % Int(s_q)
        var bh = row_id // Int(s_q)
        var b = bh // Int(h_q)
        var hq = bh % Int(h_q)
        var group = Int(h_q) // Int(h_kv)
        var hkv = hq // group

        var tid = Int(thread_idx.x)
        var wid = tid // WARP_SIZE
        var lane = tid % WARP_SIZE
        var d_off = lane * VEC

        var q_base: Int
        comptime if q_bshd:
            q_base = ((b * Int(s_q) + sq) * Int(h_q) + hq) * D
        else:
            q_base = row_id * D

        var o_base: Int
        comptime if o_bshd:
            o_base = ((b * Int(s_q) + sq) * Int(h_q) + hq) * D
        else:
            o_base = row_id * D

        var q_vec = SIMD[DType.float32, VEC](0.0)
        if lane < 32 and d_off < D:
            q_vec = _dfm_load_vec[dtype, VEC, KV_ALN](q_ptr, q_base + d_off).cast[DType.float32]() * scale

        var k_stride: Int
        var k_base: Int
        comptime if k_bshd:
            k_stride = Int(h_kv) * D
            k_base = (b * Int(s_kv) * Int(h_kv) + hkv) * D
        else:
            k_stride = D
            k_base = (b * Int(h_kv) + hkv) * Int(s_kv) * D

        var v_stride: Int
        var v_base: Int
        comptime if v_bshd:
            v_stride = Int(h_kv) * D
            v_base = (b * Int(s_kv) * Int(h_kv) + hkv) * D
        else:
            v_stride = D
            v_base = (b * Int(h_kv) + hkv) * Int(s_kv) * D

        var m_base = b * Int(s_kv) if mask_batched else 0
        var max_k = Int(s_kv)
        comptime if causal:
            var c_lim = sq + (Int(s_kv) - Int(s_q)) + 1
            if c_lim < max_k:
                max_k = c_lim

        var sm_maxw = stack_allocation[NWARPS, Int32, address_space=AddressSpace.shared]()
        comptime if has_mask:
            if Int(num_splits) > 1 and max_k >= 256 and (Int(mask_ptr) & 7) == 0 and (m_base & 7) == 0:
                var mask64_scan = mask_ptr.unsafe_bitcast[UInt64]()
                var n_words = max_k >> 3
                var max_w = Int32(-1)
                var w_idx = tid
                while w_idx < n_words:
                    if mask64_scan[unsafe_offset=(m_base >> 3) + w_idx] != UInt64(0):
                        max_w = Int32(w_idx)
                    w_idx += BLOCK
                if tid == 0:
                    var kt_s = n_words << 3
                    while kt_s < max_k:
                        if mask_ptr[unsafe_offset=m_base + kt_s] != UInt8(0):
                            max_w = Int32(n_words)
                        kt_s += 1
                max_w = warp_max(max_w)
                if lane == 0:
                    sm_maxw[unsafe_offset=wid] = max_w
                barrier()
                var blk_max_w = Int32(-1)
                for ww in range(NWARPS):
                    var vw = sm_maxw[unsafe_offset=ww]
                    if vw > blk_max_w:
                        blk_max_w = vw
                if blk_max_w < Int32(0):
                    max_k = 0
                else:
                    var eff_k = (Int(blk_max_w) + 1) << 3
                    if eff_k < max_k:
                        max_k = eff_k

        var chunk = (max_k + Int(num_splits) - 1) // Int(num_splits)
        comptime if has_mask:
            if Int(num_splits) > 1 and max_k >= 8:
                chunk = (chunk + 7) & (~7)
        var k_start = split_id * chunk
        var k_end = k_start + chunk
        if k_end > max_k:
            k_end = max_k

        var m_i = Float32(-3.4028234e38)
        var l_i = Float32(0.0)
        var acc = SIMD[DType.float32, VEC](0.0)
        var any_valid = Int32(0)

        comptime if has_mask:
            if k_start < k_end and (Int(mask_ptr) & 7) == 0 and (m_base & 7) == 0 and (k_start & 7) == 0:
                var k_aligned_end = k_end & (~7)
                if k_aligned_end < k_start:
                    k_aligned_end = k_start
                var mask64 = mask_ptr.unsafe_bitcast[UInt64]()
                var base = k_start + wid * 8
                var step = NWARPS * 8
                while base < k_aligned_end:
                    var m8 = mask64[unsafe_offset=(m_base + base) >> 3]
                    if m8 != UInt64(0):
                        any_valid = Int32(1)
                        for j in range(8):
                            if ((m8 >> UInt64(j * 8)) & UInt64(0xFF)) != UInt64(0):
                                var k_pos = base + j
                                var dot = Float32(0.0)
                                if lane < 32 and d_off < D:
                                    var kv = SIMD[DType.float32, VEC](0.0)
                                    comptime if k_transposed:
                                        comptime for vi in range(VEC):
                                            kv[vi] = Float32(k_ptr[unsafe_offset=k_base + (d_off + vi) * Int(s_kv) + k_pos])
                                    else:
                                        kv = _dfm_load_vec[dtype, VEC, KV_ALN](k_ptr, k_base + k_pos * k_stride + d_off).cast[DType.float32]()
                                    dot = (q_vec * kv).reduce_add()
                                var score = warp_sum(dot)
                                var neg_inf = Float32(-1.0) / Float32(0.0)
                                if score != neg_inf:
                                    if (score - score) != Float32(0.0):
                                        var nan_f = Float32(0.0) / Float32(0.0)
                                        m_i = nan_f
                                        l_i = nan_f
                                        acc = SIMD[DType.float32, VEC](nan_f)
                                    elif l_i == l_i:
                                        var m_new = score if l_i == Float32(0.0) else max(m_i, score)
                                        var alpha = exp2((m_i - m_new) * LOG2E) if l_i > Float32(0.0) else Float32(0.0)
                                        var p = Float32(1.0) if l_i == Float32(0.0) else exp2((score - m_new) * LOG2E)
                                        var l_old = l_i * alpha
                                        var l_new = l_old + p
                                        if lane < 32 and d_off < D:
                                            var vv = _dfm_load_vec[dtype, VEC, KV_ALN](v_ptr, v_base + k_pos * v_stride + d_off).cast[DType.float32]()
                                            comptime if dtype == DType.float32:
                                                var p_le = p <= l_old
                                                var ws = (p if p_le else l_old) / l_new
                                                var w_old = (Float32(1.0) - ws) if p_le else ws
                                                var w_new = ws if p_le else (Float32(1.0) - ws)
                                                acc = acc * w_old + vv * w_new
                                            else:
                                                acc = acc * alpha + vv * p
                                        l_i = l_new
                                        m_i = m_new
                    base += step
                var kt = k_aligned_end + wid
                while kt < k_end:
                    if mask_ptr[unsafe_offset=m_base + kt] != UInt8(0):
                        any_valid = Int32(1)
                        var dot = Float32(0.0)
                        if lane < 32 and d_off < D:
                            var kv = SIMD[DType.float32, VEC](0.0)
                            comptime if k_transposed:
                                comptime for vi in range(VEC):
                                    kv[vi] = Float32(k_ptr[unsafe_offset=k_base + (d_off + vi) * Int(s_kv) + kt])
                            else:
                                kv = _dfm_load_vec[dtype, VEC, KV_ALN](k_ptr, k_base + kt * k_stride + d_off).cast[DType.float32]()
                            dot = (q_vec * kv).reduce_add()
                        var score = warp_sum(dot)
                        var neg_inf = Float32(-1.0) / Float32(0.0)
                        if score != neg_inf:
                            if (score - score) != Float32(0.0):
                                var nan_f = Float32(0.0) / Float32(0.0)
                                m_i = nan_f
                                l_i = nan_f
                                acc = SIMD[DType.float32, VEC](nan_f)
                            elif l_i == l_i:
                                var m_new = score if l_i == Float32(0.0) else max(m_i, score)
                                var alpha = exp2((m_i - m_new) * LOG2E) if l_i > Float32(0.0) else Float32(0.0)
                                var p = Float32(1.0) if l_i == Float32(0.0) else exp2((score - m_new) * LOG2E)
                                var l_old = l_i * alpha
                                var l_new = l_old + p
                                if lane < 32 and d_off < D:
                                    var vv = _dfm_load_vec[dtype, VEC, KV_ALN](v_ptr, v_base + kt * v_stride + d_off).cast[DType.float32]()
                                    comptime if dtype == DType.float32:
                                        var p_le = p <= l_old
                                        var ws = (p if p_le else l_old) / l_new
                                        var w_old = (Float32(1.0) - ws) if p_le else ws
                                        var w_new = ws if p_le else (Float32(1.0) - ws)
                                        acc = acc * w_old + vv * w_new
                                    else:
                                        acc = acc * alpha + vv * p
                                l_i = l_new
                                m_i = m_new
                    kt += NWARPS
            else:
                var k_pos = k_start + wid
                while k_pos < k_end:
                    if mask_ptr[unsafe_offset=m_base + k_pos] != UInt8(0):
                        any_valid = Int32(1)
                        var dot = Float32(0.0)
                        if lane < 32 and d_off < D:
                            var kv = SIMD[DType.float32, VEC](0.0)
                            comptime if k_transposed:
                                comptime for vi in range(VEC):
                                    kv[vi] = Float32(k_ptr[unsafe_offset=k_base + (d_off + vi) * Int(s_kv) + k_pos])
                            else:
                                kv = _dfm_load_vec[dtype, VEC, KV_ALN](k_ptr, k_base + k_pos * k_stride + d_off).cast[DType.float32]()
                            dot = (q_vec * kv).reduce_add()
                        var score = warp_sum(dot)
                        var neg_inf = Float32(-1.0) / Float32(0.0)
                        if score != neg_inf:
                            if (score - score) != Float32(0.0):
                                var nan_f = Float32(0.0) / Float32(0.0)
                                m_i = nan_f
                                l_i = nan_f
                                acc = SIMD[DType.float32, VEC](nan_f)
                            elif l_i == l_i:
                                var m_new = score if l_i == Float32(0.0) else max(m_i, score)
                                var alpha = exp2((m_i - m_new) * LOG2E) if l_i > Float32(0.0) else Float32(0.0)
                                var p = Float32(1.0) if l_i == Float32(0.0) else exp2((score - m_new) * LOG2E)
                                var l_old = l_i * alpha
                                var l_new = l_old + p
                                if lane < 32 and d_off < D:
                                    var vv = _dfm_load_vec[dtype, VEC, KV_ALN](v_ptr, v_base + k_pos * v_stride + d_off).cast[DType.float32]()
                                    comptime if dtype == DType.float32:
                                        var p_le = p <= l_old
                                        var ws = (p if p_le else l_old) / l_new
                                        var w_old = (Float32(1.0) - ws) if p_le else ws
                                        var w_new = ws if p_le else (Float32(1.0) - ws)
                                        acc = acc * w_old + vv * w_new
                                    else:
                                        acc = acc * alpha + vv * p
                                l_i = l_new
                                m_i = m_new
                    k_pos += NWARPS
        else:
            var bias_base = b * Int(mb_s) + hq * Int(mh_s) + sq * Int(mq_s)
            var k_pos = k_start + wid
            while k_pos < k_end:
                any_valid = Int32(1)
                var dot = Float32(0.0)
                if lane < 32 and d_off < D:
                    var kv = SIMD[DType.float32, VEC](0.0)
                    comptime if k_transposed:
                        comptime for vi in range(VEC):
                            kv[vi] = Float32(k_ptr[unsafe_offset=k_base + (d_off + vi) * Int(s_kv) + k_pos])
                    else:
                        kv = _dfm_load_vec[dtype, VEC, KV_ALN](k_ptr, k_base + k_pos * k_stride + d_off).cast[DType.float32]()
                    dot = (q_vec * kv).reduce_add()
                var score = warp_sum(dot)
                var neg_inf = Float32(-1.0) / Float32(0.0)
                comptime if has_bias:
                    score += Float32(bias_ptr[unsafe_offset=bias_base + k_pos])
                if score != neg_inf:
                    if (score - score) != Float32(0.0):
                        var nan_f = Float32(0.0) / Float32(0.0)
                        m_i = nan_f
                        l_i = nan_f
                        acc = SIMD[DType.float32, VEC](nan_f)
                    elif l_i == l_i:
                        var m_new = score if l_i == Float32(0.0) else max(m_i, score)
                        var alpha = exp2((m_i - m_new) * LOG2E) if l_i > Float32(0.0) else Float32(0.0)
                        var p = Float32(1.0) if l_i == Float32(0.0) else exp2((score - m_new) * LOG2E)
                        var l_old = l_i * alpha
                        var l_new = l_old + p
                        if lane < 32 and d_off < D:
                            var vv = _dfm_load_vec[dtype, VEC, KV_ALN](v_ptr, v_base + k_pos * v_stride + d_off).cast[DType.float32]()
                            comptime if dtype == DType.float32:
                                var p_le = p <= l_old
                                var ws = (p if p_le else l_old) / l_new
                                var w_old = (Float32(1.0) - ws) if p_le else ws
                                var w_new = ws if p_le else (Float32(1.0) - ws)
                                acc = acc * w_old + vv * w_new
                            else:
                                acc = acc * alpha + vv * p
                        l_i = l_new
                        m_i = m_new
                k_pos += NWARPS

        var sm_any = stack_allocation[NWARPS, Int32, address_space=AddressSpace.shared]()
        if lane == 0:
            sm_any[unsafe_offset=wid] = any_valid
        barrier()
        var blk_any = Int32(0)
        for w in range(NWARPS):
            blk_any |= sm_any[unsafe_offset=w]
        if blk_any == Int32(0):
            if Int(num_splits) == 1:
                if wid == 0 and lane < 32 and d_off < D:
                    var nan_v = SIMD[DType.float32, VEC](Float32(0.0) / Float32(0.0)).cast[dtype]()
                    _dfm_store_vec[dtype, VEC, KV_ALN](out_ptr, o_base + d_off, nan_v)
            else:
                if wid == 0 and lane == 0:
                    var slot = row_id * Int(num_splits) + split_id
                    part_ml[unsafe_offset=slot * 2] = Float32(0.0)
                    part_ml[unsafe_offset=slot * 2 + 1] = Float32(0.0)
            return

        var sm_m = stack_allocation[NWARPS, Float32, address_space=AddressSpace.shared]()
        var sm_l = stack_allocation[NWARPS, Float32, address_space=AddressSpace.shared]()
        var sm_o = stack_allocation[NWARPS * D, Float32, address_space=AddressSpace.shared]()
        if lane == 0:
            sm_m[unsafe_offset=wid] = m_i
            sm_l[unsafe_offset=wid] = l_i
        if lane < 32 and d_off < D:
            sm_o.unsafe_store[width=VEC](wid * D + d_off, acc)
        barrier()

        if wid == 0:
            comptime if dtype == DType.float32:
                var has_gm = False
                var has_nan = False
                var gm = Float32(0.0)
                for w in range(NWARPS):
                    var wl = sm_l[unsafe_offset=w]
                    if wl > Float32(0.0) or wl != wl:
                        var wm_w = sm_m[unsafe_offset=w]
                        if wl != wl or (wm_w - wm_w) != Float32(0.0):
                            has_nan = True
                        elif not has_gm:
                            gm = wm_w
                            has_gm = True
                        else:
                            gm = max(gm, wm_w)
                var has_g = False
                var gl = Float32(0.0)
                var vsum = SIMD[DType.float32, VEC](0.0)
                var zero_nan = SIMD[DType.float32, VEC](-0.0)
                if not has_nan and has_gm:
                    for w in range(NWARPS):
                        var wl = sm_l[unsafe_offset=w]
                        if wl > Float32(0.0):
                            var wm_w = sm_m[unsafe_offset=w]
                            var sc = exp2((wm_w - gm) * LOG2E)
                            var l_cur = wl * sc
                            if lane < 32 and d_off < D:
                                var wo = sm_o.unsafe_load[width=VEC](w * D + d_off)
                                if l_cur == Float32(0.0):
                                    zero_nan = zero_nan + (-abs(wo)) * Float32(0.0)
                                elif not has_g:
                                    vsum = wo
                                else:
                                    var l_new = gl + l_cur
                                    var cur_le = l_cur <= gl
                                    var ws = (l_cur if cur_le else gl) / l_new
                                    var w_old = (Float32(1.0) - ws) if cur_le else ws
                                    var w_cur = ws if cur_le else (Float32(1.0) - ws)
                                    vsum = vsum * w_old + wo * w_cur
                            if l_cur > Float32(0.0):
                                if not has_g:
                                    gl = l_cur
                                    has_g = True
                                else:
                                    gl = gl + l_cur
                if has_nan or (gl - gl) != Float32(0.0):
                    var nan_f = Float32(0.0) / Float32(0.0)
                    gm = nan_f
                    gl = nan_f
                    vsum = SIMD[DType.float32, VEC](nan_f)
                elif not (gl > Float32(0.0)):
                    gm = Float32(0.0)
                    gl = Float32(0.0)
                    vsum = SIMD[DType.float32, VEC](Float32(0.0) / Float32(0.0))
                else:
                    vsum = vsum + zero_nan
                if Int(num_splits) == 1:
                    if lane < 32 and d_off < D:
                        _dfm_store_vec[dtype, VEC, KV_ALN](out_ptr, o_base + d_off, vsum.cast[dtype]())
                else:
                    var slot = row_id * Int(num_splits) + split_id
                    if lane == 0:
                        part_ml[unsafe_offset=slot * 2] = gm
                        part_ml[unsafe_offset=slot * 2 + 1] = gl
                    if lane < 32 and d_off < D:
                        part_o.unsafe_store[width=VEC](slot * D + d_off, vsum)
            else:
                var has_gm = False
                var gm = Float32(0.0)
                for w in range(NWARPS):
                    var wl = sm_l[unsafe_offset=w]
                    if wl > Float32(0.0) or wl != wl:
                        if not has_gm:
                            gm = sm_m[unsafe_offset=w]
                            has_gm = True
                        else:
                            gm = max(gm, sm_m[unsafe_offset=w])
                var gl = Float32(0.0)
                var vsum = SIMD[DType.float32, VEC](0.0)
                for w in range(NWARPS):
                    var wl = sm_l[unsafe_offset=w]
                    if wl > Float32(0.0) or wl != wl:
                        var sc = exp2((sm_m[unsafe_offset=w] - gm) * LOG2E)
                        gl += wl * sc
                        if lane < 32 and d_off < D:
                            vsum += sm_o.unsafe_load[width=VEC](w * D + d_off) * sc

                if Int(num_splits) == 1:
                    var out_v = (vsum * (Float32(1.0) / gl)) if (gl > Float32(0.0) and (gl - gl) == Float32(0.0)) else SIMD[DType.float32, VEC](Float32(0.0) / Float32(0.0))
                    if lane < 32 and d_off < D:
                        _dfm_store_vec[dtype, VEC, KV_ALN](out_ptr, o_base + d_off, out_v.cast[dtype]())
                else:
                    var slot = row_id * Int(num_splits) + split_id
                    if lane == 0:
                        part_ml[unsafe_offset=slot * 2] = gm
                        part_ml[unsafe_offset=slot * 2 + 1] = gl
                    if lane < 32 and d_off < D:
                        part_o.unsafe_store[width=VEC](slot * D + d_off, vsum)
    """
    |> String.trim_trailing()
  end

  def emit_gpu_flash_decode_gqa_split_helper do
    """
    @inline(.always)
    def _dfm_flash_gqa_accum[dtype: DType, VEC: Int](
        q_vec: SIMD[DType.float32, VEC],
        kv: SIMD[DType.float32, VEC],
        vv: SIMD[DType.float32, VEC],
        active_lane: Bool,
        mut m_i: Float32,
        mut l_i: Float32,
        mut acc: SIMD[DType.float32, VEC],
    ):
        var dot = (q_vec * kv).reduce_add() if active_lane else Float32(0.0)
        var score = warp_sum(dot)
        if (score - score) == Float32(0.0):
            var m_new = max(m_i, score)
            var alpha = exp2((m_i - m_new) * Float32(1.4426950408889634))
            var p = exp2((score - m_new) * Float32(1.4426950408889634))
            var l_old = l_i * alpha
            var l_new = l_old + p
            if active_lane:
                comptime if dtype == DType.float32:
                    var p_le = p <= l_old
                    var ws = (p if p_le else l_old) / l_new
                    var w_old = (Float32(1.0) - ws) if p_le else ws
                    var w_new = ws if p_le else (Float32(1.0) - ws)
                    acc = acc * w_old + vv * w_new
                else:
                    acc = acc * alpha + vv * p
            l_i = l_new
            m_i = m_new
        elif score != (Float32(-1.0) / Float32(0.0)):
            var nan_f = Float32(0.0) / Float32(0.0)
            m_i = nan_f
            l_i = nan_f
            acc = SIMD[DType.float32, VEC](nan_f)

    @inline(.always)
    def _dfm_flash_gqa_reduce_store[
        dtype: DType,
        D: Int,
        NWARPS: Int,
        VEC: Int,
        KV_ALN: Int,
        O: MutOrigin,
    ](
        sm_m: Pointer[Float32, O, address_space=AddressSpace.shared],
        sm_l: Pointer[Float32, O, address_space=AddressSpace.shared],
        sm_o: Pointer[Float32, O, address_space=AddressSpace.shared],
        part_o: Pointer[Float32, MutAnyOrigin],
        part_ml: Pointer[Float32, MutAnyOrigin],
        out_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        row_id: Int,
        split_id: Int,
        num_splits: Int32,
        wid: Int,
        lane: Int,
        d_off: Int,
        active_lane: Bool,
        m_i: Float32,
        l_i: Float32,
        acc: SIMD[DType.float32, VEC],
        need_post_barrier: Bool,
    ):
        comptime LOG2E = Float32(1.4426950408889634)
        if lane == 0:
            sm_m[unsafe_offset=wid] = m_i
            sm_l[unsafe_offset=wid] = l_i
        if active_lane:
            sm_o.unsafe_store[width=VEC](wid * D + d_off, acc)
        barrier()

        if wid == 0:
            comptime if dtype == DType.float32:
                var has_gm = False
                var has_nan = False
                var gm = Float32(0.0)
                for w in range(NWARPS):
                    var wl = sm_l[unsafe_offset=w]
                    if wl > Float32(0.0) or wl != wl:
                        var wm_w = sm_m[unsafe_offset=w]
                        if wl != wl or (wm_w - wm_w) != Float32(0.0):
                            has_nan = True
                        elif not has_gm:
                            gm = wm_w
                            has_gm = True
                        else:
                            gm = max(gm, wm_w)
                var has_g = False
                var gl = Float32(0.0)
                var vsum = SIMD[DType.float32, VEC](0.0)
                var zero_nan = SIMD[DType.float32, VEC](-0.0)
                if not has_nan and has_gm:
                    for w in range(NWARPS):
                        var wl = sm_l[unsafe_offset=w]
                        if wl > Float32(0.0):
                            var wm_w = sm_m[unsafe_offset=w]
                            var sc = exp2((wm_w - gm) * LOG2E)
                            var l_cur = wl * sc
                            if active_lane:
                                var wo = sm_o.unsafe_load[width=VEC](w * D + d_off)
                                if l_cur == Float32(0.0):
                                    zero_nan = zero_nan + (-abs(wo)) * Float32(0.0)
                                elif not has_g:
                                    vsum = wo
                                else:
                                    var l_new = gl + l_cur
                                    var cur_le = l_cur <= gl
                                    var ws = (l_cur if cur_le else gl) / l_new
                                    var w_old = (Float32(1.0) - ws) if cur_le else ws
                                    var w_cur = ws if cur_le else (Float32(1.0) - ws)
                                    vsum = vsum * w_old + wo * w_cur
                            if l_cur > Float32(0.0):
                                if not has_g:
                                    gl = l_cur
                                    has_g = True
                                else:
                                    gl = gl + l_cur
                if has_nan or (gl - gl) != Float32(0.0):
                    var nan_f = Float32(0.0) / Float32(0.0)
                    gm = nan_f
                    gl = nan_f
                    vsum = SIMD[DType.float32, VEC](nan_f)
                elif not (gl > Float32(0.0)):
                    gm = Float32(0.0)
                    gl = Float32(0.0)
                    vsum = SIMD[DType.float32, VEC](Float32(0.0) / Float32(0.0))
                else:
                    vsum = vsum + zero_nan
                if Int(num_splits) == 1:
                    if active_lane:
                        _dfm_store_vec[dtype, VEC, KV_ALN](out_ptr, row_id * D + d_off, vsum.cast[dtype]())
                else:
                    var slot = row_id * Int(num_splits) + split_id
                    if lane == 0:
                        part_ml[unsafe_offset=slot * 2] = gm
                        part_ml[unsafe_offset=slot * 2 + 1] = gl
                    if active_lane:
                        part_o.unsafe_store[width=VEC](slot * D + d_off, vsum)
            else:
                var has_gm = False
                var gm = Float32(0.0)
                for w in range(NWARPS):
                    var wl = sm_l[unsafe_offset=w]
                    if wl > Float32(0.0) or wl != wl:
                        if not has_gm:
                            gm = sm_m[unsafe_offset=w]
                            has_gm = True
                        else:
                            gm = max(gm, sm_m[unsafe_offset=w])
                var gl = Float32(0.0)
                var vsum = SIMD[DType.float32, VEC](0.0)
                for w in range(NWARPS):
                    var wl = sm_l[unsafe_offset=w]
                    if wl > Float32(0.0) or wl != wl:
                        var sc = exp2((sm_m[unsafe_offset=w] - gm) * LOG2E)
                        gl += wl * sc
                        if active_lane:
                            vsum += sm_o.unsafe_load[width=VEC](w * D + d_off) * sc

                if Int(num_splits) == 1:
                    var out_v = (vsum * (Float32(1.0) / gl)) if (gl > Float32(0.0) and (gl - gl) == Float32(0.0)) else SIMD[DType.float32, VEC](Float32(0.0) / Float32(0.0))
                    if active_lane:
                        _dfm_store_vec[dtype, VEC, KV_ALN](out_ptr, row_id * D + d_off, out_v.cast[dtype]())
                else:
                    var slot = row_id * Int(num_splits) + split_id
                    if lane == 0:
                        part_ml[unsafe_offset=slot * 2] = gm
                        part_ml[unsafe_offset=slot * 2 + 1] = gl
                    if active_lane:
                        part_o.unsafe_store[width=VEC](slot * D + d_off, vsum)

        if need_post_barrier:
            barrier()

    @inline(.always)
    def _dfm_flash_gqa_par_finish[
        dtype: DType,
        D: Int,
        G: Int,
        NWARPS: Int,
        VEC: Int,
        KV_ALN: Int,
        O: MutOrigin,
    ](
        sm_m: Pointer[Float32, O, address_space=AddressSpace.shared],
        sm_l: Pointer[Float32, O, address_space=AddressSpace.shared],
        sm_o: Pointer[Float32, O, address_space=AddressSpace.shared],
        part_o: Pointer[Float32, MutAnyOrigin],
        part_ml: Pointer[Float32, MutAnyOrigin],
        out_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        row_base: Int,
        split_id: Int,
        num_splits: Int32,
        wid: Int,
        lane: Int,
        d_off: Int,
        active_lane: Bool,
    ):
        comptime LOG2E = Float32(1.4426950408889634)
        var g_idx = wid
        while g_idx < G:
            var g_off = g_idx * NWARPS
            var row_id = row_base + g_idx
            comptime if dtype == DType.float32:
                var has_gm = False
                var has_nan = False
                var gm = Float32(0.0)
                for w in range(NWARPS):
                    var wl = sm_l[unsafe_offset=g_off + w]
                    if wl > Float32(0.0) or wl != wl:
                        var wm_w = sm_m[unsafe_offset=g_off + w]
                        if wl != wl or (wm_w - wm_w) != Float32(0.0):
                            has_nan = True
                        elif not has_gm:
                            gm = wm_w
                            has_gm = True
                        else:
                            gm = max(gm, wm_w)
                var has_g = False
                var gl = Float32(0.0)
                var vsum = SIMD[DType.float32, VEC](0.0)
                var zero_nan = SIMD[DType.float32, VEC](-0.0)
                if not has_nan and has_gm:
                    for w in range(NWARPS):
                        var wl = sm_l[unsafe_offset=g_off + w]
                        if wl > Float32(0.0):
                            var wm_w = sm_m[unsafe_offset=g_off + w]
                            var sc = exp2((wm_w - gm) * LOG2E)
                            var l_cur = wl * sc
                            if active_lane:
                                var wo = sm_o.unsafe_load[width=VEC]((g_off + w) * D + d_off)
                                if l_cur == Float32(0.0):
                                    zero_nan = zero_nan + (-abs(wo)) * Float32(0.0)
                                elif not has_g:
                                    vsum = wo
                                else:
                                    var l_new = gl + l_cur
                                    var cur_le = l_cur <= gl
                                    var ws = (l_cur if cur_le else gl) / l_new
                                    var w_old = (Float32(1.0) - ws) if cur_le else ws
                                    var w_cur = ws if cur_le else (Float32(1.0) - ws)
                                    vsum = vsum * w_old + wo * w_cur
                            if l_cur > Float32(0.0):
                                if not has_g:
                                    gl = l_cur
                                    has_g = True
                                else:
                                    gl = gl + l_cur
                if has_nan or (gl - gl) != Float32(0.0):
                    var nan_f = Float32(0.0) / Float32(0.0)
                    gm = nan_f
                    gl = nan_f
                    vsum = SIMD[DType.float32, VEC](nan_f)
                elif not (gl > Float32(0.0)):
                    gm = Float32(0.0)
                    gl = Float32(0.0)
                    vsum = SIMD[DType.float32, VEC](Float32(0.0) / Float32(0.0))
                else:
                    vsum = vsum + zero_nan
                if Int(num_splits) == 1:
                    if active_lane:
                        _dfm_store_vec[dtype, VEC, KV_ALN](out_ptr, row_id * D + d_off, vsum.cast[dtype]())
                else:
                    var slot = row_id * Int(num_splits) + split_id
                    if lane == 0:
                        part_ml[unsafe_offset=slot * 2] = gm
                        part_ml[unsafe_offset=slot * 2 + 1] = gl
                    if active_lane:
                        part_o.unsafe_store[width=VEC](slot * D + d_off, vsum)
            else:
                var has_gm = False
                var gm = Float32(0.0)
                for w in range(NWARPS):
                    var wl = sm_l[unsafe_offset=g_off + w]
                    if wl > Float32(0.0) or wl != wl:
                        if not has_gm:
                            gm = sm_m[unsafe_offset=g_off + w]
                            has_gm = True
                        else:
                            gm = max(gm, sm_m[unsafe_offset=g_off + w])
                var gl = Float32(0.0)
                var vsum = SIMD[DType.float32, VEC](0.0)
                for w in range(NWARPS):
                    var wl = sm_l[unsafe_offset=g_off + w]
                    if wl > Float32(0.0) or wl != wl:
                        var sc = exp2((sm_m[unsafe_offset=g_off + w] - gm) * LOG2E)
                        gl += wl * sc
                        if active_lane:
                            vsum += sm_o.unsafe_load[width=VEC]((g_off + w) * D + d_off) * sc

                if Int(num_splits) == 1:
                    var out_v = (vsum * (Float32(1.0) / gl)) if (gl > Float32(0.0) and (gl - gl) == Float32(0.0)) else SIMD[DType.float32, VEC](Float32(0.0) / Float32(0.0))
                    if active_lane:
                        _dfm_store_vec[dtype, VEC, KV_ALN](out_ptr, row_id * D + d_off, out_v.cast[dtype]())
                else:
                    var slot = row_id * Int(num_splits) + split_id
                    if lane == 0:
                        part_ml[unsafe_offset=slot * 2] = gm
                        part_ml[unsafe_offset=slot * 2 + 1] = gl
                    if active_lane:
                        part_o.unsafe_store[width=VEC](slot * D + d_off, vsum)
            g_idx += NWARPS

    def _dfm_gpu_flash_decode_gqa_split[
        dtype: DType,
        D: Int,
        G: Int,
        k_bshd: Bool,
        v_bshd: Bool,
        has_mask: Bool,
        mask_batched: Bool,
        causal: Bool,
        BLOCK: Int,
    ](
        q_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        k_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        v_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        mask_ptr: Pointer[UInt8, MutAnyOrigin],
        part_o: Pointer[Float32, MutAnyOrigin],
        part_ml: Pointer[Float32, MutAnyOrigin],
        out_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        h_q: Int32,
        h_kv: Int32,
        s_kv: Int32,
        num_splits: Int32,
        scale: Float32,
    ):
        comptime NWARPS = BLOCK // WARP_SIZE
        comptime VEC = 8 if (D % 8 == 0 and D > 128) else (4 if (D % 4 == 0 and D > 64) else (2 if (D % 2 == 0 and D > 32) else 1))
        comptime ELEM_B = 8 if dtype == DType.float64 else (4 if dtype == DType.float32 else (2 if (dtype == DType.float16 or dtype == DType.bfloat16) else 1))
        comptime KV_ALN = 16 if (VEC * ELEM_B >= 16) else (8 if (VEC * ELEM_B >= 8) else (4 if (VEC * ELEM_B >= 4) else 1))
        comptime USE_PAR_EPILOGUE = (NWARPS * G * D) <= 4096

        var b_hkv = Int(block_idx.x)
        var split_id = Int(block_idx.y)
        var b = b_hkv // Int(h_kv)
        var hkv = b_hkv % Int(h_kv)
        var row_base = b * Int(h_q) + hkv * G

        var tid = Int(thread_idx.x)
        var wid = tid // WARP_SIZE
        var lane = tid % WARP_SIZE
        var d_off = lane * VEC
        var active_lane = lane < 32 and d_off < D

        var k_stride: Int
        var k_base: Int
        comptime if k_bshd:
            k_stride = Int(h_kv) * D
            k_base = (b * Int(s_kv) * Int(h_kv) + hkv) * D
        else:
            k_stride = D
            k_base = (b * Int(h_kv) + hkv) * Int(s_kv) * D

        var v_stride: Int
        var v_base: Int
        comptime if v_bshd:
            v_stride = Int(h_kv) * D
            v_base = (b * Int(s_kv) * Int(h_kv) + hkv) * D
        else:
            v_stride = D
            v_base = (b * Int(h_kv) + hkv) * Int(s_kv) * D

        var m_base = b * Int(s_kv) if mask_batched else 0
        var max_k = Int(s_kv)
        _ = causal

        var sm_maxw = stack_allocation[NWARPS, Int32, address_space=AddressSpace.shared]()
        comptime if has_mask:
            if Int(num_splits) > 1 and max_k >= 256 and (Int(mask_ptr) & 7) == 0 and (m_base & 7) == 0:
                var mask64_scan = mask_ptr.unsafe_bitcast[UInt64]()
                var n_words = max_k >> 3
                var max_w = Int32(-1)
                var w_idx = tid
                while w_idx < n_words:
                    if mask64_scan[unsafe_offset=(m_base >> 3) + w_idx] != UInt64(0):
                        max_w = Int32(w_idx)
                    w_idx += BLOCK
                if tid == 0:
                    var kt_s = n_words << 3
                    while kt_s < max_k:
                        if mask_ptr[unsafe_offset=m_base + kt_s] != UInt8(0):
                            max_w = Int32(n_words)
                        kt_s += 1
                max_w = warp_max(max_w)
                if lane == 0:
                    sm_maxw[unsafe_offset=wid] = max_w
                barrier()
                var blk_max_w = Int32(-1)
                for ww in range(NWARPS):
                    var vw = sm_maxw[unsafe_offset=ww]
                    if vw > blk_max_w:
                        blk_max_w = vw
                if blk_max_w < Int32(0):
                    max_k = 0
                else:
                    var eff_k = (Int(blk_max_w) + 1) << 3
                    if eff_k < max_k:
                        max_k = eff_k

        var chunk = (max_k + Int(num_splits) - 1) // Int(num_splits)
        comptime if has_mask:
            if Int(num_splits) > 1 and max_k >= 8:
                chunk = (chunk + 7) & (~7)
        var k_start = split_id * chunk
        var k_end = k_start + chunk
        if k_end > max_k:
            k_end = max_k

        var neg_inf = Float32(-1.0) / Float32(0.0)
        var any_valid = Int32(0)

        comptime if G <= 4:
            var q0 = SIMD[DType.float32, VEC](0.0)
            var q1 = SIMD[DType.float32, VEC](0.0)
            var q2 = SIMD[DType.float32, VEC](0.0)
            var q3 = SIMD[DType.float32, VEC](0.0)
            if active_lane:
                comptime if G > 0:
                    q0 = _dfm_load_vec[dtype, VEC, KV_ALN](q_ptr, (row_base + 0) * D + d_off).cast[DType.float32]() * scale
                comptime if G > 1:
                    q1 = _dfm_load_vec[dtype, VEC, KV_ALN](q_ptr, (row_base + 1) * D + d_off).cast[DType.float32]() * scale
                comptime if G > 2:
                    q2 = _dfm_load_vec[dtype, VEC, KV_ALN](q_ptr, (row_base + 2) * D + d_off).cast[DType.float32]() * scale
                comptime if G > 3:
                    q3 = _dfm_load_vec[dtype, VEC, KV_ALN](q_ptr, (row_base + 3) * D + d_off).cast[DType.float32]() * scale

            var m0 = neg_inf
            var m1 = neg_inf
            var m2 = neg_inf
            var m3 = neg_inf
            var l0 = Float32(0.0)
            var l1 = Float32(0.0)
            var l2 = Float32(0.0)
            var l3 = Float32(0.0)
            var acc0 = SIMD[DType.float32, VEC](0.0)
            var acc1 = SIMD[DType.float32, VEC](0.0)
            var acc2 = SIMD[DType.float32, VEC](0.0)
            var acc3 = SIMD[DType.float32, VEC](0.0)

            comptime if has_mask:
                if k_start < k_end and (Int(mask_ptr) & 7) == 0 and (m_base & 7) == 0 and (k_start & 7) == 0:
                    var k_aligned_end = k_end & (~7)
                    if k_aligned_end < k_start:
                        k_aligned_end = k_start
                    var mask64 = mask_ptr.unsafe_bitcast[UInt64]()
                    var base = k_start + wid * 8
                    var step = NWARPS * 8
                    while base < k_aligned_end:
                        var m8 = mask64[unsafe_offset=(m_base + base) >> 3]
                        if m8 != UInt64(0):
                            any_valid = Int32(1)
                            for j in range(8):
                                if ((m8 >> UInt64(j * 8)) & UInt64(0xFF)) != UInt64(0):
                                    var k_pos = base + j
                                    var kv = SIMD[DType.float32, VEC](0.0)
                                    var vv = SIMD[DType.float32, VEC](0.0)
                                    if active_lane:
                                        var k_off = k_base + k_pos * k_stride + d_off
                                        var v_off = v_base + k_pos * v_stride + d_off
                                        kv = _dfm_load_vec[dtype, VEC, KV_ALN](k_ptr, k_off).cast[DType.float32]()
                                        vv = _dfm_load_vec[dtype, VEC, KV_ALN](v_ptr, v_off).cast[DType.float32]()
                                    comptime if G > 0:
                                        _dfm_flash_gqa_accum[dtype, VEC](q0, kv, vv, active_lane, m0, l0, acc0)
                                    comptime if G > 1:
                                        _dfm_flash_gqa_accum[dtype, VEC](q1, kv, vv, active_lane, m1, l1, acc1)
                                    comptime if G > 2:
                                        _dfm_flash_gqa_accum[dtype, VEC](q2, kv, vv, active_lane, m2, l2, acc2)
                                    comptime if G > 3:
                                        _dfm_flash_gqa_accum[dtype, VEC](q3, kv, vv, active_lane, m3, l3, acc3)
                        base += step
                    var kt = k_aligned_end + wid
                    while kt < k_end:
                        if mask_ptr[unsafe_offset=m_base + kt] != UInt8(0):
                            any_valid = Int32(1)
                            var kv = SIMD[DType.float32, VEC](0.0)
                            var vv = SIMD[DType.float32, VEC](0.0)
                            if active_lane:
                                var k_off = k_base + kt * k_stride + d_off
                                var v_off = v_base + kt * v_stride + d_off
                                kv = _dfm_load_vec[dtype, VEC, KV_ALN](k_ptr, k_off).cast[DType.float32]()
                                vv = _dfm_load_vec[dtype, VEC, KV_ALN](v_ptr, v_off).cast[DType.float32]()
                            comptime if G > 0:
                                _dfm_flash_gqa_accum[dtype, VEC](q0, kv, vv, active_lane, m0, l0, acc0)
                            comptime if G > 1:
                                _dfm_flash_gqa_accum[dtype, VEC](q1, kv, vv, active_lane, m1, l1, acc1)
                            comptime if G > 2:
                                _dfm_flash_gqa_accum[dtype, VEC](q2, kv, vv, active_lane, m2, l2, acc2)
                            comptime if G > 3:
                                _dfm_flash_gqa_accum[dtype, VEC](q3, kv, vv, active_lane, m3, l3, acc3)
                        kt += NWARPS
                else:
                    var k_pos = k_start + wid
                    while k_pos < k_end:
                        if mask_ptr[unsafe_offset=m_base + k_pos] != UInt8(0):
                            any_valid = Int32(1)
                            var kv = SIMD[DType.float32, VEC](0.0)
                            var vv = SIMD[DType.float32, VEC](0.0)
                            if active_lane:
                                var k_off = k_base + k_pos * k_stride + d_off
                                var v_off = v_base + k_pos * v_stride + d_off
                                kv = _dfm_load_vec[dtype, VEC, KV_ALN](k_ptr, k_off).cast[DType.float32]()
                                vv = _dfm_load_vec[dtype, VEC, KV_ALN](v_ptr, v_off).cast[DType.float32]()
                            comptime if G > 0:
                                _dfm_flash_gqa_accum[dtype, VEC](q0, kv, vv, active_lane, m0, l0, acc0)
                            comptime if G > 1:
                                _dfm_flash_gqa_accum[dtype, VEC](q1, kv, vv, active_lane, m1, l1, acc1)
                            comptime if G > 2:
                                _dfm_flash_gqa_accum[dtype, VEC](q2, kv, vv, active_lane, m2, l2, acc2)
                            comptime if G > 3:
                                _dfm_flash_gqa_accum[dtype, VEC](q3, kv, vv, active_lane, m3, l3, acc3)
                        k_pos += NWARPS
            else:
                var k_pos = k_start + wid
                while k_pos < k_end:
                    any_valid = Int32(1)
                    var kv = SIMD[DType.float32, VEC](0.0)
                    var vv = SIMD[DType.float32, VEC](0.0)
                    if active_lane:
                        var k_off = k_base + k_pos * k_stride + d_off
                        var v_off = v_base + k_pos * v_stride + d_off
                        kv = _dfm_load_vec[dtype, VEC, KV_ALN](k_ptr, k_off).cast[DType.float32]()
                        vv = _dfm_load_vec[dtype, VEC, KV_ALN](v_ptr, v_off).cast[DType.float32]()
                    comptime if G > 0:
                        _dfm_flash_gqa_accum[dtype, VEC](q0, kv, vv, active_lane, m0, l0, acc0)
                    comptime if G > 1:
                        _dfm_flash_gqa_accum[dtype, VEC](q1, kv, vv, active_lane, m1, l1, acc1)
                    comptime if G > 2:
                        _dfm_flash_gqa_accum[dtype, VEC](q2, kv, vv, active_lane, m2, l2, acc2)
                    comptime if G > 3:
                        _dfm_flash_gqa_accum[dtype, VEC](q3, kv, vv, active_lane, m3, l3, acc3)
                    k_pos += NWARPS

            comptime if G < 4:
                _ = (q2, q3, m2, m3, l2, l3, acc2, acc3)

            var sm_any = stack_allocation[NWARPS, Int32, address_space=AddressSpace.shared]()
            if lane == 0:
                sm_any[unsafe_offset=wid] = any_valid
            barrier()
            var blk_any = Int32(0)
            for w in range(NWARPS):
                blk_any |= sm_any[unsafe_offset=w]
            if blk_any == Int32(0):
                if Int(num_splits) == 1:
                    if wid == 0 and active_lane:
                        var nan_v = SIMD[DType.float32, VEC](Float32(0.0) / Float32(0.0)).cast[dtype]()
                        comptime for g in range(G):
                            _dfm_store_vec[dtype, VEC, KV_ALN](out_ptr, (row_base + g) * D + d_off, nan_v)
                else:
                    if wid == 0 and lane == 0:
                        comptime for g in range(G):
                            var slot_g = (row_base + g) * Int(num_splits) + split_id
                            part_ml[unsafe_offset=slot_g * 2] = Float32(0.0)
                            part_ml[unsafe_offset=slot_g * 2 + 1] = Float32(0.0)
                return

            comptime if USE_PAR_EPILOGUE:
                var sm_m = stack_allocation[G * NWARPS, Float32, address_space=AddressSpace.shared]()
                var sm_l = stack_allocation[G * NWARPS, Float32, address_space=AddressSpace.shared]()
                var sm_o = stack_allocation[G * NWARPS * D, Float32, address_space=AddressSpace.shared]()
                if lane == 0:
                    comptime if G > 0:
                        sm_m[unsafe_offset=0 * NWARPS + wid] = m0
                        sm_l[unsafe_offset=0 * NWARPS + wid] = l0
                    comptime if G > 1:
                        sm_m[unsafe_offset=1 * NWARPS + wid] = m1
                        sm_l[unsafe_offset=1 * NWARPS + wid] = l1
                    comptime if G > 2:
                        sm_m[unsafe_offset=2 * NWARPS + wid] = m2
                        sm_l[unsafe_offset=2 * NWARPS + wid] = l2
                    comptime if G > 3:
                        sm_m[unsafe_offset=3 * NWARPS + wid] = m3
                        sm_l[unsafe_offset=3 * NWARPS + wid] = l3
                if active_lane:
                    comptime if G > 0:
                        sm_o.unsafe_store[width=VEC]((0 * NWARPS + wid) * D + d_off, acc0)
                    comptime if G > 1:
                        sm_o.unsafe_store[width=VEC]((1 * NWARPS + wid) * D + d_off, acc1)
                    comptime if G > 2:
                        sm_o.unsafe_store[width=VEC]((2 * NWARPS + wid) * D + d_off, acc2)
                    comptime if G > 3:
                        sm_o.unsafe_store[width=VEC]((3 * NWARPS + wid) * D + d_off, acc3)
                barrier()
                _dfm_flash_gqa_par_finish[dtype, D, G, NWARPS, VEC, KV_ALN](sm_m, sm_l, sm_o, part_o, part_ml, out_ptr, row_base, split_id, num_splits, wid, lane, d_off, active_lane)
            else:
                var sm_m = stack_allocation[NWARPS, Float32, address_space=AddressSpace.shared]()
                var sm_l = stack_allocation[NWARPS, Float32, address_space=AddressSpace.shared]()
                var sm_o = stack_allocation[NWARPS * D, Float32, address_space=AddressSpace.shared]()
                comptime if G > 0:
                    _dfm_flash_gqa_reduce_store[dtype, D, NWARPS, VEC, KV_ALN](sm_m, sm_l, sm_o, part_o, part_ml, out_ptr, row_base + 0, split_id, num_splits, wid, lane, d_off, active_lane, m0, l0, acc0, G > 1)
                comptime if G > 1:
                    _dfm_flash_gqa_reduce_store[dtype, D, NWARPS, VEC, KV_ALN](sm_m, sm_l, sm_o, part_o, part_ml, out_ptr, row_base + 1, split_id, num_splits, wid, lane, d_off, active_lane, m1, l1, acc1, G > 2)
                comptime if G > 2:
                    _dfm_flash_gqa_reduce_store[dtype, D, NWARPS, VEC, KV_ALN](sm_m, sm_l, sm_o, part_o, part_ml, out_ptr, row_base + 2, split_id, num_splits, wid, lane, d_off, active_lane, m2, l2, acc2, G > 3)
                comptime if G > 3:
                    _dfm_flash_gqa_reduce_store[dtype, D, NWARPS, VEC, KV_ALN](sm_m, sm_l, sm_o, part_o, part_ml, out_ptr, row_base + 3, split_id, num_splits, wid, lane, d_off, active_lane, m3, l3, acc3, False)
        else:
            var q0 = SIMD[DType.float32, VEC](0.0)
            var q1 = SIMD[DType.float32, VEC](0.0)
            var q2 = SIMD[DType.float32, VEC](0.0)
            var q3 = SIMD[DType.float32, VEC](0.0)
            var q4 = SIMD[DType.float32, VEC](0.0)
            var q5 = SIMD[DType.float32, VEC](0.0)
            var q6 = SIMD[DType.float32, VEC](0.0)
            var q7 = SIMD[DType.float32, VEC](0.0)
            if active_lane:
                q0 = _dfm_load_vec[dtype, VEC, KV_ALN](q_ptr, (row_base + 0) * D + d_off).cast[DType.float32]() * scale
                q1 = _dfm_load_vec[dtype, VEC, KV_ALN](q_ptr, (row_base + 1) * D + d_off).cast[DType.float32]() * scale
                q2 = _dfm_load_vec[dtype, VEC, KV_ALN](q_ptr, (row_base + 2) * D + d_off).cast[DType.float32]() * scale
                q3 = _dfm_load_vec[dtype, VEC, KV_ALN](q_ptr, (row_base + 3) * D + d_off).cast[DType.float32]() * scale
                q4 = _dfm_load_vec[dtype, VEC, KV_ALN](q_ptr, (row_base + 4) * D + d_off).cast[DType.float32]() * scale
                comptime if G > 5:
                    q5 = _dfm_load_vec[dtype, VEC, KV_ALN](q_ptr, (row_base + 5) * D + d_off).cast[DType.float32]() * scale
                comptime if G > 6:
                    q6 = _dfm_load_vec[dtype, VEC, KV_ALN](q_ptr, (row_base + 6) * D + d_off).cast[DType.float32]() * scale
                comptime if G > 7:
                    q7 = _dfm_load_vec[dtype, VEC, KV_ALN](q_ptr, (row_base + 7) * D + d_off).cast[DType.float32]() * scale

            var m0 = neg_inf
            var m1 = neg_inf
            var m2 = neg_inf
            var m3 = neg_inf
            var m4 = neg_inf
            var m5 = neg_inf
            var m6 = neg_inf
            var m7 = neg_inf
            var l0 = Float32(0.0)
            var l1 = Float32(0.0)
            var l2 = Float32(0.0)
            var l3 = Float32(0.0)
            var l4 = Float32(0.0)
            var l5 = Float32(0.0)
            var l6 = Float32(0.0)
            var l7 = Float32(0.0)
            var acc0 = SIMD[DType.float32, VEC](0.0)
            var acc1 = SIMD[DType.float32, VEC](0.0)
            var acc2 = SIMD[DType.float32, VEC](0.0)
            var acc3 = SIMD[DType.float32, VEC](0.0)
            var acc4 = SIMD[DType.float32, VEC](0.0)
            var acc5 = SIMD[DType.float32, VEC](0.0)
            var acc6 = SIMD[DType.float32, VEC](0.0)
            var acc7 = SIMD[DType.float32, VEC](0.0)

            comptime if has_mask:
                if k_start < k_end and (Int(mask_ptr) & 7) == 0 and (m_base & 7) == 0 and (k_start & 7) == 0:
                    var k_aligned_end = k_end & (~7)
                    if k_aligned_end < k_start:
                        k_aligned_end = k_start
                    var mask64 = mask_ptr.unsafe_bitcast[UInt64]()
                    var base = k_start + wid * 8
                    var step = NWARPS * 8
                    while base < k_aligned_end:
                        var m8 = mask64[unsafe_offset=(m_base + base) >> 3]
                        if m8 != UInt64(0):
                            any_valid = Int32(1)
                            for j in range(8):
                                if ((m8 >> UInt64(j * 8)) & UInt64(0xFF)) != UInt64(0):
                                    var k_pos = base + j
                                    var kv = SIMD[DType.float32, VEC](0.0)
                                    var vv = SIMD[DType.float32, VEC](0.0)
                                    if active_lane:
                                        var k_off = k_base + k_pos * k_stride + d_off
                                        var v_off = v_base + k_pos * v_stride + d_off
                                        kv = _dfm_load_vec[dtype, VEC, KV_ALN](k_ptr, k_off).cast[DType.float32]()
                                        vv = _dfm_load_vec[dtype, VEC, KV_ALN](v_ptr, v_off).cast[DType.float32]()
                                    _dfm_flash_gqa_accum[dtype, VEC](q0, kv, vv, active_lane, m0, l0, acc0)
                                    _dfm_flash_gqa_accum[dtype, VEC](q1, kv, vv, active_lane, m1, l1, acc1)
                                    _dfm_flash_gqa_accum[dtype, VEC](q2, kv, vv, active_lane, m2, l2, acc2)
                                    _dfm_flash_gqa_accum[dtype, VEC](q3, kv, vv, active_lane, m3, l3, acc3)
                                    _dfm_flash_gqa_accum[dtype, VEC](q4, kv, vv, active_lane, m4, l4, acc4)
                                    comptime if G > 5:
                                        _dfm_flash_gqa_accum[dtype, VEC](q5, kv, vv, active_lane, m5, l5, acc5)
                                    comptime if G > 6:
                                        _dfm_flash_gqa_accum[dtype, VEC](q6, kv, vv, active_lane, m6, l6, acc6)
                                    comptime if G > 7:
                                        _dfm_flash_gqa_accum[dtype, VEC](q7, kv, vv, active_lane, m7, l7, acc7)
                        base += step
                    var kt = k_aligned_end + wid
                    while kt < k_end:
                        if mask_ptr[unsafe_offset=m_base + kt] != UInt8(0):
                            any_valid = Int32(1)
                            var kv = SIMD[DType.float32, VEC](0.0)
                            var vv = SIMD[DType.float32, VEC](0.0)
                            if active_lane:
                                var k_off = k_base + kt * k_stride + d_off
                                var v_off = v_base + kt * v_stride + d_off
                                kv = _dfm_load_vec[dtype, VEC, KV_ALN](k_ptr, k_off).cast[DType.float32]()
                                vv = _dfm_load_vec[dtype, VEC, KV_ALN](v_ptr, v_off).cast[DType.float32]()
                            _dfm_flash_gqa_accum[dtype, VEC](q0, kv, vv, active_lane, m0, l0, acc0)
                            _dfm_flash_gqa_accum[dtype, VEC](q1, kv, vv, active_lane, m1, l1, acc1)
                            _dfm_flash_gqa_accum[dtype, VEC](q2, kv, vv, active_lane, m2, l2, acc2)
                            _dfm_flash_gqa_accum[dtype, VEC](q3, kv, vv, active_lane, m3, l3, acc3)
                            _dfm_flash_gqa_accum[dtype, VEC](q4, kv, vv, active_lane, m4, l4, acc4)
                            comptime if G > 5:
                                _dfm_flash_gqa_accum[dtype, VEC](q5, kv, vv, active_lane, m5, l5, acc5)
                            comptime if G > 6:
                                _dfm_flash_gqa_accum[dtype, VEC](q6, kv, vv, active_lane, m6, l6, acc6)
                            comptime if G > 7:
                                _dfm_flash_gqa_accum[dtype, VEC](q7, kv, vv, active_lane, m7, l7, acc7)
                        kt += NWARPS
                else:
                    var k_pos = k_start + wid
                    while k_pos < k_end:
                        if mask_ptr[unsafe_offset=m_base + k_pos] != UInt8(0):
                            any_valid = Int32(1)
                            var kv = SIMD[DType.float32, VEC](0.0)
                            var vv = SIMD[DType.float32, VEC](0.0)
                            if active_lane:
                                var k_off = k_base + k_pos * k_stride + d_off
                                var v_off = v_base + k_pos * v_stride + d_off
                                kv = _dfm_load_vec[dtype, VEC, KV_ALN](k_ptr, k_off).cast[DType.float32]()
                                vv = _dfm_load_vec[dtype, VEC, KV_ALN](v_ptr, v_off).cast[DType.float32]()
                            _dfm_flash_gqa_accum[dtype, VEC](q0, kv, vv, active_lane, m0, l0, acc0)
                            _dfm_flash_gqa_accum[dtype, VEC](q1, kv, vv, active_lane, m1, l1, acc1)
                            _dfm_flash_gqa_accum[dtype, VEC](q2, kv, vv, active_lane, m2, l2, acc2)
                            _dfm_flash_gqa_accum[dtype, VEC](q3, kv, vv, active_lane, m3, l3, acc3)
                            _dfm_flash_gqa_accum[dtype, VEC](q4, kv, vv, active_lane, m4, l4, acc4)
                            comptime if G > 5:
                                _dfm_flash_gqa_accum[dtype, VEC](q5, kv, vv, active_lane, m5, l5, acc5)
                            comptime if G > 6:
                                _dfm_flash_gqa_accum[dtype, VEC](q6, kv, vv, active_lane, m6, l6, acc6)
                            comptime if G > 7:
                                _dfm_flash_gqa_accum[dtype, VEC](q7, kv, vv, active_lane, m7, l7, acc7)
                        k_pos += NWARPS
            else:
                var k_pos = k_start + wid
                while k_pos < k_end:
                    any_valid = Int32(1)
                    var kv = SIMD[DType.float32, VEC](0.0)
                    var vv = SIMD[DType.float32, VEC](0.0)
                    if active_lane:
                        var k_off = k_base + k_pos * k_stride + d_off
                        var v_off = v_base + k_pos * v_stride + d_off
                        kv = _dfm_load_vec[dtype, VEC, KV_ALN](k_ptr, k_off).cast[DType.float32]()
                        vv = _dfm_load_vec[dtype, VEC, KV_ALN](v_ptr, v_off).cast[DType.float32]()
                    _dfm_flash_gqa_accum[dtype, VEC](q0, kv, vv, active_lane, m0, l0, acc0)
                    _dfm_flash_gqa_accum[dtype, VEC](q1, kv, vv, active_lane, m1, l1, acc1)
                    _dfm_flash_gqa_accum[dtype, VEC](q2, kv, vv, active_lane, m2, l2, acc2)
                    _dfm_flash_gqa_accum[dtype, VEC](q3, kv, vv, active_lane, m3, l3, acc3)
                    _dfm_flash_gqa_accum[dtype, VEC](q4, kv, vv, active_lane, m4, l4, acc4)
                    comptime if G > 5:
                        _dfm_flash_gqa_accum[dtype, VEC](q5, kv, vv, active_lane, m5, l5, acc5)
                    comptime if G > 6:
                        _dfm_flash_gqa_accum[dtype, VEC](q6, kv, vv, active_lane, m6, l6, acc6)
                    comptime if G > 7:
                        _dfm_flash_gqa_accum[dtype, VEC](q7, kv, vv, active_lane, m7, l7, acc7)
                    k_pos += NWARPS

            comptime if G < 8:
                _ = (q5, q6, q7, m5, m6, m7, l5, l6, l7, acc5, acc6, acc7)

            var sm_any = stack_allocation[NWARPS, Int32, address_space=AddressSpace.shared]()
            if lane == 0:
                sm_any[unsafe_offset=wid] = any_valid
            barrier()
            var blk_any = Int32(0)
            for w in range(NWARPS):
                blk_any |= sm_any[unsafe_offset=w]
            if blk_any == Int32(0):
                if Int(num_splits) == 1:
                    if wid == 0 and active_lane:
                        var nan_v = SIMD[DType.float32, VEC](Float32(0.0) / Float32(0.0)).cast[dtype]()
                        comptime for g in range(G):
                            _dfm_store_vec[dtype, VEC, KV_ALN](out_ptr, (row_base + g) * D + d_off, nan_v)
                else:
                    if wid == 0 and lane == 0:
                        comptime for g in range(G):
                            var slot_g = (row_base + g) * Int(num_splits) + split_id
                            part_ml[unsafe_offset=slot_g * 2] = Float32(0.0)
                            part_ml[unsafe_offset=slot_g * 2 + 1] = Float32(0.0)
                return

            comptime if USE_PAR_EPILOGUE:
                var sm_m = stack_allocation[G * NWARPS, Float32, address_space=AddressSpace.shared]()
                var sm_l = stack_allocation[G * NWARPS, Float32, address_space=AddressSpace.shared]()
                var sm_o = stack_allocation[G * NWARPS * D, Float32, address_space=AddressSpace.shared]()
                if lane == 0:
                    sm_m[unsafe_offset=0 * NWARPS + wid] = m0
                    sm_l[unsafe_offset=0 * NWARPS + wid] = l0
                    sm_m[unsafe_offset=1 * NWARPS + wid] = m1
                    sm_l[unsafe_offset=1 * NWARPS + wid] = l1
                    sm_m[unsafe_offset=2 * NWARPS + wid] = m2
                    sm_l[unsafe_offset=2 * NWARPS + wid] = l2
                    sm_m[unsafe_offset=3 * NWARPS + wid] = m3
                    sm_l[unsafe_offset=3 * NWARPS + wid] = l3
                    sm_m[unsafe_offset=4 * NWARPS + wid] = m4
                    sm_l[unsafe_offset=4 * NWARPS + wid] = l4
                    comptime if G > 5:
                        sm_m[unsafe_offset=5 * NWARPS + wid] = m5
                        sm_l[unsafe_offset=5 * NWARPS + wid] = l5
                    comptime if G > 6:
                        sm_m[unsafe_offset=6 * NWARPS + wid] = m6
                        sm_l[unsafe_offset=6 * NWARPS + wid] = l6
                    comptime if G > 7:
                        sm_m[unsafe_offset=7 * NWARPS + wid] = m7
                        sm_l[unsafe_offset=7 * NWARPS + wid] = l7
                if active_lane:
                    sm_o.unsafe_store[width=VEC]((0 * NWARPS + wid) * D + d_off, acc0)
                    sm_o.unsafe_store[width=VEC]((1 * NWARPS + wid) * D + d_off, acc1)
                    sm_o.unsafe_store[width=VEC]((2 * NWARPS + wid) * D + d_off, acc2)
                    sm_o.unsafe_store[width=VEC]((3 * NWARPS + wid) * D + d_off, acc3)
                    sm_o.unsafe_store[width=VEC]((4 * NWARPS + wid) * D + d_off, acc4)
                    comptime if G > 5:
                        sm_o.unsafe_store[width=VEC]((5 * NWARPS + wid) * D + d_off, acc5)
                    comptime if G > 6:
                        sm_o.unsafe_store[width=VEC]((6 * NWARPS + wid) * D + d_off, acc6)
                    comptime if G > 7:
                        sm_o.unsafe_store[width=VEC]((7 * NWARPS + wid) * D + d_off, acc7)
                barrier()
                _dfm_flash_gqa_par_finish[dtype, D, G, NWARPS, VEC, KV_ALN](sm_m, sm_l, sm_o, part_o, part_ml, out_ptr, row_base, split_id, num_splits, wid, lane, d_off, active_lane)
            else:
                var sm_m = stack_allocation[NWARPS, Float32, address_space=AddressSpace.shared]()
                var sm_l = stack_allocation[NWARPS, Float32, address_space=AddressSpace.shared]()
                var sm_o = stack_allocation[NWARPS * D, Float32, address_space=AddressSpace.shared]()
                _dfm_flash_gqa_reduce_store[dtype, D, NWARPS, VEC, KV_ALN](sm_m, sm_l, sm_o, part_o, part_ml, out_ptr, row_base + 0, split_id, num_splits, wid, lane, d_off, active_lane, m0, l0, acc0, True)
                _dfm_flash_gqa_reduce_store[dtype, D, NWARPS, VEC, KV_ALN](sm_m, sm_l, sm_o, part_o, part_ml, out_ptr, row_base + 1, split_id, num_splits, wid, lane, d_off, active_lane, m1, l1, acc1, True)
                _dfm_flash_gqa_reduce_store[dtype, D, NWARPS, VEC, KV_ALN](sm_m, sm_l, sm_o, part_o, part_ml, out_ptr, row_base + 2, split_id, num_splits, wid, lane, d_off, active_lane, m2, l2, acc2, True)
                _dfm_flash_gqa_reduce_store[dtype, D, NWARPS, VEC, KV_ALN](sm_m, sm_l, sm_o, part_o, part_ml, out_ptr, row_base + 3, split_id, num_splits, wid, lane, d_off, active_lane, m3, l3, acc3, True)
                _dfm_flash_gqa_reduce_store[dtype, D, NWARPS, VEC, KV_ALN](sm_m, sm_l, sm_o, part_o, part_ml, out_ptr, row_base + 4, split_id, num_splits, wid, lane, d_off, active_lane, m4, l4, acc4, G > 5)
                comptime if G > 5:
                    _dfm_flash_gqa_reduce_store[dtype, D, NWARPS, VEC, KV_ALN](sm_m, sm_l, sm_o, part_o, part_ml, out_ptr, row_base + 5, split_id, num_splits, wid, lane, d_off, active_lane, m5, l5, acc5, G > 6)
                comptime if G > 6:
                    _dfm_flash_gqa_reduce_store[dtype, D, NWARPS, VEC, KV_ALN](sm_m, sm_l, sm_o, part_o, part_ml, out_ptr, row_base + 6, split_id, num_splits, wid, lane, d_off, active_lane, m6, l6, acc6, G > 7)
                comptime if G > 7:
                    _dfm_flash_gqa_reduce_store[dtype, D, NWARPS, VEC, KV_ALN](sm_m, sm_l, sm_o, part_o, part_ml, out_ptr, row_base + 7, split_id, num_splits, wid, lane, d_off, active_lane, m7, l7, acc7, False)
    """
    |> String.trim_trailing()
  end

  def emit_gpu_flash_decode_combine_helper do
    """
    def _dfm_gpu_flash_decode_combine[dtype: DType, D: Int, bshd: Bool, BLOCK: Int = 256](
        part_o: Pointer[Float32, MutAnyOrigin],
        part_ml: Pointer[Float32, MutAnyOrigin],
        out_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        h_q: Int32,
        s_q: Int32,
        num_splits: Int32,
    ):
        comptime LOG2E = Float32(1.4426950408889634)
        comptime NWARPS = BLOCK // WARP_SIZE
        comptime VEC = 8 if (D % 8 == 0 and D > 128) else (4 if (D % 4 == 0 and D > 64) else (2 if (D % 2 == 0 and D > 32) else 1))
        comptime ELEM_B = 8 if dtype == DType.float64 else (4 if dtype == DType.float32 else (2 if (dtype == DType.float16 or dtype == DType.bfloat16) else 1))
        comptime KV_ALN = 16 if (VEC * ELEM_B >= 16) else (8 if (VEC * ELEM_B >= 8) else (4 if (VEC * ELEM_B >= 4) else 1))

        var row_id = Int(block_idx.x)
        var tid = Int(thread_idx.x)
        var base_slot = row_id * Int(num_splits)
        var out_base: Int
        comptime if bshd:
            var sq = row_id % Int(s_q)
            var bh = row_id // Int(s_q)
            var b = bh // Int(h_q)
            var hq = bh % Int(h_q)
            out_base = ((b * Int(s_q) + sq) * Int(h_q) + hq) * D
        else:
            out_base = row_id * D

        comptime if D <= 32 * VEC and D % VEC == 0:
            var wid = tid // WARP_SIZE
            var lane = tid % WARP_SIZE
            var d_off = lane * VEC
            var active_lane = lane < 32 and d_off < D

            comptime if dtype == DType.float32:
                var row_has_gm = False
                var row_has_nan = False
                var row_gm = Float32(0.0)
                for s_i in range(Int(num_splits)):
                    var sl_i = part_ml[unsafe_offset=(base_slot + s_i) * 2 + 1]
                    if sl_i > Float32(0.0) or sl_i != sl_i:
                        var sm_i = part_ml[unsafe_offset=(base_slot + s_i) * 2]
                        if (sl_i - sl_i) != Float32(0.0) or (sm_i - sm_i) != Float32(0.0):
                            row_has_nan = True
                        elif not row_has_gm:
                            row_gm = sm_i
                            row_has_gm = True
                        else:
                            row_gm = max(row_gm, sm_i)

                var has_w = False
                var wl = Float32(0.0)
                var wacc = SIMD[DType.float32, VEC](-0.0)
                var w_zero_nan = SIMD[DType.float32, VEC](-0.0)
                if not row_has_nan and row_has_gm:
                    var s = wid
                    while s < Int(num_splits):
                        var sl = part_ml[unsafe_offset=(base_slot + s) * 2 + 1]
                        if sl > Float32(0.0):
                            var sm_v = part_ml[unsafe_offset=(base_slot + s) * 2]
                            var sc = exp2((sm_v - row_gm) * LOG2E)
                            var sl_cur = sl * sc
                            if active_lane:
                                var po = part_o.unsafe_load[width=VEC]((base_slot + s) * D + d_off)
                                if sl_cur == Float32(0.0):
                                    w_zero_nan = w_zero_nan + (-abs(po)) * Float32(0.0)
                                elif not has_w:
                                    wacc = po
                                else:
                                    var wl_new = wl + sl_cur
                                    var sl_le = sl_cur <= wl
                                    var ws = (sl_cur if sl_le else wl) / wl_new
                                    var w_old = (Float32(1.0) - ws) if sl_le else ws
                                    var w_sl = ws if sl_le else (Float32(1.0) - ws)
                                    wacc = wacc * w_old + po * w_sl
                            if sl_cur > Float32(0.0):
                                if not has_w:
                                    wl = sl_cur
                                    has_w = True
                                else:
                                    wl = wl + sl_cur
                        s += NWARPS
                wacc = wacc + w_zero_nan

                var sm_l = stack_allocation[NWARPS, Float32, address_space=AddressSpace.shared]()
                var sm_o = stack_allocation[NWARPS * D, Float32, address_space=AddressSpace.shared]()
                if lane == 0:
                    sm_l[unsafe_offset=wid] = wl
                if active_lane:
                    sm_o.unsafe_store[width=VEC](wid * D + d_off, wacc)
                barrier()

                if wid == 0:
                    var has_g = False
                    var gl = Float32(0.0)
                    var vsum = SIMD[DType.float32, VEC](0.0)
                    var zero_nan = SIMD[DType.float32, VEC](-0.0)
                    if not row_has_nan and row_has_gm:
                        for w in range(NWARPS):
                            var lw = sm_l[unsafe_offset=w]
                            if active_lane:
                                var wo = sm_o.unsafe_load[width=VEC](w * D + d_off)
                                if lw == Float32(0.0):
                                    zero_nan = zero_nan + (-abs(wo)) * Float32(0.0)
                                elif not has_g:
                                    vsum = wo
                                else:
                                    var l_new = gl + lw
                                    var cur_le = lw <= gl
                                    var ws = (lw if cur_le else gl) / l_new
                                    var w_old = (Float32(1.0) - ws) if cur_le else ws
                                    var w_cur = ws if cur_le else (Float32(1.0) - ws)
                                    vsum = vsum * w_old + wo * w_cur
                            if lw > Float32(0.0):
                                if not has_g:
                                    gl = lw
                                    has_g = True
                                else:
                                    gl = gl + lw
                    if row_has_nan or not (gl > Float32(0.0) and (gl - gl) == Float32(0.0)):
                        vsum = SIMD[DType.float32, VEC](Float32(0.0) / Float32(0.0))
                    else:
                        vsum = vsum + zero_nan
                    if active_lane:
                        _dfm_store_vec[dtype, VEC, KV_ALN](out_ptr, out_base + d_off, vsum.cast[dtype]())
            else:
                var wm = Float32(-1.0) / Float32(0.0)
                var wl = Float32(0.0)
                var wacc = SIMD[DType.float32, VEC](0.0)
                var s = wid
                while s < Int(num_splits):
                    var sl = part_ml[unsafe_offset=(base_slot + s) * 2 + 1]
                    if sl > Float32(0.0) or sl != sl:
                        var sm_v = part_ml[unsafe_offset=(base_slot + s) * 2]
                        var po = part_o.unsafe_load[width=VEC]((base_slot + s) * D + d_off) if active_lane else SIMD[DType.float32, VEC](0.0)
                        if sl != sl or wl != wl or (sm_v - sm_v) != Float32(0.0):
                            var nan_f = Float32(0.0) / Float32(0.0)
                            wm = nan_f
                            wl = nan_f
                            wacc = SIMD[DType.float32, VEC](nan_f)
                        else:
                            var m_new = sm_v if wl == Float32(0.0) else max(wm, sm_v)
                            var alpha = exp2((wm - m_new) * LOG2E) if wl > Float32(0.0) else Float32(0.0)
                            var beta = exp2((sm_v - m_new) * LOG2E)
                            var wl_old = wl * alpha
                            var sl_new = sl * beta
                            var wl_new = wl_old + sl_new
                            if active_lane:
                                wacc = wacc * alpha + po * beta
                            wl = wl_new
                            wm = m_new
                    s += NWARPS

                var sm_m = stack_allocation[NWARPS, Float32, address_space=AddressSpace.shared]()
                var sm_l = stack_allocation[NWARPS, Float32, address_space=AddressSpace.shared]()
                var sm_o = stack_allocation[NWARPS * D, Float32, address_space=AddressSpace.shared]()
                if lane == 0:
                    sm_m[unsafe_offset=wid] = wm
                    sm_l[unsafe_offset=wid] = wl
                if active_lane:
                    sm_o.unsafe_store[width=VEC](wid * D + d_off, wacc)
                barrier()

                if wid == 0:
                    var has_gm = False
                    var gm = Float32(0.0)
                    for w in range(NWARPS):
                        var lw = sm_l[unsafe_offset=w]
                        if lw > Float32(0.0) or lw != lw:
                            if not has_gm:
                                gm = sm_m[unsafe_offset=w]
                                has_gm = True
                            else:
                                gm = max(gm, sm_m[unsafe_offset=w])
                    var gl = Float32(0.0)
                    var vsum = SIMD[DType.float32, VEC](0.0)
                    for w in range(NWARPS):
                        var lw = sm_l[unsafe_offset=w]
                        if lw > Float32(0.0) or lw != lw:
                            var sc = exp2((sm_m[unsafe_offset=w] - gm) * LOG2E)
                            gl += lw * sc
                            if active_lane:
                                vsum += sm_o.unsafe_load[width=VEC](w * D + d_off) * sc
                    var out_v = (vsum * (Float32(1.0) / gl)) if (gl > Float32(0.0) and (gl - gl) == Float32(0.0)) else SIMD[DType.float32, VEC](Float32(0.0) / Float32(0.0))
                    if active_lane:
                        _dfm_store_vec[dtype, VEC, KV_ALN](out_ptr, out_base + d_off, out_v.cast[dtype]())
        else:
            var d_idx = tid
            while d_idx < D:
                comptime if dtype == DType.float32:
                    var has_gm = False
                    var has_nan = False
                    var gm = Float32(0.0)
                    for s in range(Int(num_splits)):
                        var sl = part_ml[unsafe_offset=(base_slot + s) * 2 + 1]
                        if sl > Float32(0.0) or sl != sl:
                            var sm_v = part_ml[unsafe_offset=(base_slot + s) * 2]
                            if (sl - sl) != Float32(0.0) or (sm_v - sm_v) != Float32(0.0):
                                has_nan = True
                            elif not has_gm:
                                gm = sm_v
                                has_gm = True
                            else:
                                gm = max(gm, sm_v)
                    var has_g = False
                    var gl = Float32(0.0)
                    var acc = Float32(0.0)
                    var zero_nan = Float32(-0.0)
                    if not has_nan and has_gm:
                        for s in range(Int(num_splits)):
                            var sl = part_ml[unsafe_offset=(base_slot + s) * 2 + 1]
                            if sl > Float32(0.0):
                                var sm_v = part_ml[unsafe_offset=(base_slot + s) * 2]
                                var sc = exp2((sm_v - gm) * LOG2E)
                                var l_cur = sl * sc
                                var po = part_o[unsafe_offset=(base_slot + s) * D + d_idx]
                                if l_cur == Float32(0.0):
                                    zero_nan = zero_nan + (-abs(po)) * Float32(0.0)
                                elif not has_g:
                                    acc = po
                                    gl = l_cur
                                    has_g = True
                                else:
                                    var l_new = gl + l_cur
                                    var cur_le = l_cur <= gl
                                    var ws = (l_cur if cur_le else gl) / l_new
                                    var w_old = (Float32(1.0) - ws) if cur_le else ws
                                    var w_cur = ws if cur_le else (Float32(1.0) - ws)
                                    acc = acc * w_old + po * w_cur
                                    gl = l_new
                    if has_nan or not (gl > Float32(0.0) and (gl - gl) == Float32(0.0)):
                        acc = Float32(0.0) / Float32(0.0)
                    else:
                        acc = acc + zero_nan
                    out_ptr[unsafe_offset=out_base + d_idx] = Scalar[dtype](acc)
                else:
                    var has_gm = False
                    var gm = Float32(0.0)
                    for s in range(Int(num_splits)):
                        var sl = part_ml[unsafe_offset=(base_slot + s) * 2 + 1]
                        if sl > Float32(0.0) or sl != sl:
                            if not has_gm:
                                gm = part_ml[unsafe_offset=(base_slot + s) * 2]
                                has_gm = True
                            else:
                                gm = max(gm, part_ml[unsafe_offset=(base_slot + s) * 2])
                    var gl = Float32(0.0)
                    var acc = Float32(0.0)
                    for s in range(Int(num_splits)):
                        var sl = part_ml[unsafe_offset=(base_slot + s) * 2 + 1]
                        if sl > Float32(0.0) or sl != sl:
                            var sc = exp2((part_ml[unsafe_offset=(base_slot + s) * 2] - gm) * LOG2E)
                            gl += sl * sc
                            acc += part_o[unsafe_offset=(base_slot + s) * D + d_idx] * sc
                    var out_val = (acc * (Float32(1.0) / gl)) if (gl > Float32(0.0) and (gl - gl) == Float32(0.0)) else (Float32(0.0) / Float32(0.0))
                    out_ptr[unsafe_offset=out_base + d_idx] = Scalar[dtype](out_val)
                d_idx += BLOCK
    """
    |> String.trim_trailing()
  end

  def emit_gpu_flash_prefill_apple_m5_helper do
    """
    @always_inline
    def _dfm_m5_fa_row_max4(v: Float32) -> Float32:
        var m = max(v, shuffle_xor(v, UInt32(1)))
        return max(m, shuffle_xor(m, UInt32(8)))

    @always_inline
    def _dfm_m5_fa_row_sum4(v: Float32) -> Float32:
        var s = v + shuffle_xor(v, UInt32(1))
        return s + shuffle_xor(s, UInt32(8))

    def _dfm_gpu_flash_prefill_apple_m5[
        DT: DType,
        D: Int,
        G_WARPS: Int,
        Q_BSHD: Bool,
        K_BSHD: Bool,
        V_BSHD: Bool,
        O_BSHD: Bool,
        CAUSAL: Bool,
    ](
        q_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        k_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        v_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        o_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        b_total: Int32,
        h_q: Int32,
        h_kv: Int32,
        s_q: Int32,
        s_kv: Int32,
        scale: Float32,
    ):
        comptime QM_WARPS = 4 // G_WARPS
        comptime BM = QM_WARPS * 16
        comptime BN = 16
        comptime TPB = 128
        comptime STRIDE = D + 8
        comptime LOG2E = Float32(1.4426950408889634)
        var neg_inf = Float32(-1.0) / Float32(0.0)
        comptime ELEMS_PER_T = (BN * D) // TPB
        comptime V_W = 4 if DT == DType.float32 else 8
        comptime V_PER_T = ELEMS_PER_T // V_W
        comptime T_PER_ROW = D // ELEMS_PER_T
        comptime V_OFF = BN * STRIDE

        var smem = stack_allocation[(2 * BN) * STRIDE, DT, address_space=AddressSpace.shared]()

        var tid = Int(thread_idx.x)
        var wid = tid >> 5
        var lid = Int(lane_id())
        var rb = ((lid & 7) >> 1) + ((lid & 16) >> 2)
        var cb = ((lid & 1) << 2) + (lid & 8)

        var sq_i = Int(s_q)
        var skv_i = Int(s_kv)
        var hq_i = Int(h_q)
        var hkv_i = Int(h_kv)
        var num_q_tiles = (sq_i + BM - 1) // BM

        var q_tile = (num_q_tiles - 1 - Int(block_idx.x)) if CAUSAL else Int(block_idx.x)
        var q_blk = q_tile * BM
        if q_blk >= sq_i:
            return

        var gw = wid % G_WARPS
        var qw = wid // G_WARPS
        var q_row_lo = q_blk + qw * 16 + rb
        var q_row_hi = q_row_lo + 8
        var q_lo_ok = q_row_lo < sq_i
        var q_hi_ok = q_row_hi < sq_i
        var diag_shift = skv_i - sq_i

        var k_limit = skv_i
        var k_unmasked = (skv_i // BN) * BN
        comptime if CAUSAL:
            var max_q_cta = min(sq_i - 1, q_blk + BM - 1)
            k_limit = max(0, min(skv_i, max_q_cta + diag_shift + 1))
            k_unmasked = (max(0, min(skv_i, q_blk + diag_shift + 1)) // BN) * BN

        var group = hq_i // hkv_i
        var hq_groups = hq_i // G_WARPS
        var total_bh_g = Int(b_total) * hq_groups
        var q_row_stride = (hq_i * D) if Q_BSHD else D
        var k_row_stride = (hkv_i * D) if K_BSHD else D
        var v_row_stride = (hkv_i * D) if V_BSHD else D
        var o_row_stride = (hq_i * D) if O_BSHD else D

        var lr = tid // T_PER_ROW
        var lcol = (tid % T_PER_ROW) * ELEMS_PER_T
        var sm_w_k = lr * STRIDE + lcol
        var sm_w_v = (BN + lr) * STRIDE + lcol
        var sr0 = rb * STRIDE + cb
        var sr1 = (rb + 8) * STRIDE + cb

        var lim_lo = SIMD[DType.int32, 4](Int32(min(skv_i - 1, (q_row_lo + diag_shift) if CAUSAL else (skv_i - 1))))
        var lim_hi = SIMD[DType.int32, 4](Int32(min(skv_i - 1, (q_row_hi + diag_shift) if CAUSAL else (skv_i - 1))))
        var nv = SIMD[DType.float32, 4](neg_inf)

        var bh_g = Int(block_idx.y)
        var bh_g_stride = Int(grid_dim.y)
        while bh_g < total_bh_g:
            var b = bh_g // hq_groups
            var hg = bh_g % hq_groups
            var hq = hg * G_WARPS + gw
            var hkv = hq // group

            var q_base = ((b * sq_i) * q_row_stride + hq * D) if Q_BSHD else ((b * hq_i + hq) * (sq_i * D))
            var k_base = ((b * skv_i) * k_row_stride + hkv * D) if K_BSHD else ((b * hkv_i + hkv) * (skv_i * D))
            var v_base = ((b * skv_i) * v_row_stride + hkv * D) if V_BSHD else ((b * hkv_i + hkv) * (skv_i * D))
            var o_base = ((b * sq_i) * o_row_stride + hq * D) if O_BSHD else ((b * hq_i + hq) * (sq_i * D))
            var q_off_lo = q_base + q_row_lo * q_row_stride + cb
            var q_off_hi = q_base + q_row_hi * q_row_stride + cb
            var o_off_lo = o_base + q_row_lo * o_row_stride + cb
            var o_off_hi = o_base + q_row_hi * o_row_stride + cb

            var q0 = SIMD[DT, 8](0.0)
            var q1 = SIMD[DT, 8](0.0)
            var q2 = SIMD[DT, 8](0.0)
            var q3 = SIMD[DT, 8](0.0)
            var q4 = SIMD[DT, 8](0.0)
            var q5 = SIMD[DT, 8](0.0)
            var q6 = SIMD[DT, 8](0.0)
            var q7 = SIMD[DT, 8](0.0)
            if q_lo_ok and q_hi_ok:
                q0 = q_ptr.unsafe_load[width=4](q_off_lo + 0).join(q_ptr.unsafe_load[width=4](q_off_hi + 0))
                q1 = q_ptr.unsafe_load[width=4](q_off_lo + 16).join(q_ptr.unsafe_load[width=4](q_off_hi + 16))
                q2 = q_ptr.unsafe_load[width=4](q_off_lo + 32).join(q_ptr.unsafe_load[width=4](q_off_hi + 32))
                q3 = q_ptr.unsafe_load[width=4](q_off_lo + 48).join(q_ptr.unsafe_load[width=4](q_off_hi + 48))
                comptime if D == 128:
                    q4 = q_ptr.unsafe_load[width=4](q_off_lo + 64).join(q_ptr.unsafe_load[width=4](q_off_hi + 64))
                    q5 = q_ptr.unsafe_load[width=4](q_off_lo + 80).join(q_ptr.unsafe_load[width=4](q_off_hi + 80))
                    q6 = q_ptr.unsafe_load[width=4](q_off_lo + 96).join(q_ptr.unsafe_load[width=4](q_off_hi + 96))
                    q7 = q_ptr.unsafe_load[width=4](q_off_lo + 112).join(q_ptr.unsafe_load[width=4](q_off_hi + 112))
            else:
                q0 = (q_ptr.unsafe_load[width=4](q_off_lo + 0) if q_lo_ok else SIMD[DT, 4](0.0)).join(q_ptr.unsafe_load[width=4](q_off_hi + 0) if q_hi_ok else SIMD[DT, 4](0.0))
                q1 = (q_ptr.unsafe_load[width=4](q_off_lo + 16) if q_lo_ok else SIMD[DT, 4](0.0)).join(q_ptr.unsafe_load[width=4](q_off_hi + 16) if q_hi_ok else SIMD[DT, 4](0.0))
                q2 = (q_ptr.unsafe_load[width=4](q_off_lo + 32) if q_lo_ok else SIMD[DT, 4](0.0)).join(q_ptr.unsafe_load[width=4](q_off_hi + 32) if q_hi_ok else SIMD[DT, 4](0.0))
                q3 = (q_ptr.unsafe_load[width=4](q_off_lo + 48) if q_lo_ok else SIMD[DT, 4](0.0)).join(q_ptr.unsafe_load[width=4](q_off_hi + 48) if q_hi_ok else SIMD[DT, 4](0.0))
                comptime if D == 128:
                    q4 = (q_ptr.unsafe_load[width=4](q_off_lo + 64) if q_lo_ok else SIMD[DT, 4](0.0)).join(q_ptr.unsafe_load[width=4](q_off_hi + 64) if q_hi_ok else SIMD[DT, 4](0.0))
                    q5 = (q_ptr.unsafe_load[width=4](q_off_lo + 80) if q_lo_ok else SIMD[DT, 4](0.0)).join(q_ptr.unsafe_load[width=4](q_off_hi + 80) if q_hi_ok else SIMD[DT, 4](0.0))
                    q6 = (q_ptr.unsafe_load[width=4](q_off_lo + 96) if q_lo_ok else SIMD[DT, 4](0.0)).join(q_ptr.unsafe_load[width=4](q_off_hi + 96) if q_hi_ok else SIMD[DT, 4](0.0))
                    q7 = (q_ptr.unsafe_load[width=4](q_off_lo + 112) if q_lo_ok else SIMD[DT, 4](0.0)).join(q_ptr.unsafe_load[width=4](q_off_hi + 112) if q_hi_ok else SIMD[DT, 4](0.0))

            var o0 = SIMD[DType.float32, 8](0.0)
            var o1 = SIMD[DType.float32, 8](0.0)
            var o2 = SIMD[DType.float32, 8](0.0)
            var o3 = SIMD[DType.float32, 8](0.0)
            var o4 = SIMD[DType.float32, 8](0.0)
            var o5 = SIMD[DType.float32, 8](0.0)
            var o6 = SIMD[DType.float32, 8](0.0)
            var o7 = SIMD[DType.float32, 8](0.0)
            var m_lo = neg_inf
            var m_hi = neg_inf
            var l_lo = Float32(0.0)
            var l_hi = Float32(0.0)

            var k_blk = 0
            while k_blk < k_unmasked:
                var kg_off = k_base + (k_blk + lr) * k_row_stride + lcol
                var vg_off = v_base + (k_blk + lr) * v_row_stride + lcol
                comptime for ci in range(V_PER_T):
                    smem.unsafe_store[width=V_W](sm_w_k + ci * V_W, k_ptr.unsafe_load[width=V_W](kg_off + ci * V_W))
                comptime for ci in range(V_PER_T):
                    smem.unsafe_store[width=V_W](sm_w_v + ci * V_W, v_ptr.unsafe_load[width=V_W](vg_off + ci * V_W))
                barrier()

                var s0 = SIMD[DType.float32, 8](0.0)
                _mma_apple_transposable(s0, q0, smem.unsafe_load[width=4](sr0 + 0).join(smem.unsafe_load[width=4](sr1 + 0)), s0, False, True)
                _mma_apple_transposable(s0, q1, smem.unsafe_load[width=4](sr0 + 16).join(smem.unsafe_load[width=4](sr1 + 16)), s0, False, True)
                _mma_apple_transposable(s0, q2, smem.unsafe_load[width=4](sr0 + 32).join(smem.unsafe_load[width=4](sr1 + 32)), s0, False, True)
                _mma_apple_transposable(s0, q3, smem.unsafe_load[width=4](sr0 + 48).join(smem.unsafe_load[width=4](sr1 + 48)), s0, False, True)
                comptime if D == 128:
                    _mma_apple_transposable(s0, q4, smem.unsafe_load[width=4](sr0 + 64).join(smem.unsafe_load[width=4](sr1 + 64)), s0, False, True)
                    _mma_apple_transposable(s0, q5, smem.unsafe_load[width=4](sr0 + 80).join(smem.unsafe_load[width=4](sr1 + 80)), s0, False, True)
                    _mma_apple_transposable(s0, q6, smem.unsafe_load[width=4](sr0 + 96).join(smem.unsafe_load[width=4](sr1 + 96)), s0, False, True)
                    _mma_apple_transposable(s0, q7, smem.unsafe_load[width=4](sr0 + 112).join(smem.unsafe_load[width=4](sr1 + 112)), s0, False, True)

                s0 = s0 * scale
                var s0_lo = s0.slice[4, offset=0]()
                var s0_hi = s0.slice[4, offset=4]()
                var bmax_lo = _dfm_m5_fa_row_max4(s0_lo.reduce_max())
                var bmax_hi = _dfm_m5_fa_row_max4(s0_hi.reduce_max())
                var m_new_lo = max(m_lo, bmax_lo)
                var m_new_hi = max(m_hi, bmax_hi)
                var alpha_lo = exp2((m_lo - m_new_lo) * LOG2E) if (m_lo != neg_inf and m_new_lo != neg_inf) else Float32(0.0)
                var alpha_hi = exp2((m_hi - m_new_hi) * LOG2E) if (m_hi != neg_inf and m_new_hi != neg_inf) else Float32(0.0)
                var alpha_v = SIMD[DType.float32, 4](alpha_lo).join(SIMD[DType.float32, 4](alpha_hi))
                o0 = o0 * alpha_v
                o1 = o1 * alpha_v
                o2 = o2 * alpha_v
                o3 = o3 * alpha_v
                comptime if D == 128:
                    o4 = o4 * alpha_v
                    o5 = o5 * alpha_v
                    o6 = o6 * alpha_v
                    o7 = o7 * alpha_v
                var p_lo = exp2((s0_lo - m_new_lo) * LOG2E) if m_new_lo != neg_inf else s0_lo.eq(s0_lo).select(SIMD[DType.float32, 4](0.0), s0_lo)
                var p_hi = exp2((s0_hi - m_new_hi) * LOG2E) if m_new_hi != neg_inf else s0_hi.eq(s0_hi).select(SIMD[DType.float32, 4](0.0), s0_hi)
                l_lo = l_lo * alpha_lo + _dfm_m5_fa_row_sum4(p_lo.reduce_add())
                l_hi = l_hi * alpha_hi + _dfm_m5_fa_row_sum4(p_hi.reduce_add())
                m_lo = m_new_lo
                m_hi = m_new_hi
                var p0 = p_lo.join(p_hi).cast[DT]()

                _mma_apple_transposable(o0, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 0).join(smem.unsafe_load[width=4](V_OFF + sr1 + 0)), o0, False, False)
                _mma_apple_transposable(o1, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 16).join(smem.unsafe_load[width=4](V_OFF + sr1 + 16)), o1, False, False)
                _mma_apple_transposable(o2, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 32).join(smem.unsafe_load[width=4](V_OFF + sr1 + 32)), o2, False, False)
                _mma_apple_transposable(o3, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 48).join(smem.unsafe_load[width=4](V_OFF + sr1 + 48)), o3, False, False)
                comptime if D == 128:
                    _mma_apple_transposable(o4, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 64).join(smem.unsafe_load[width=4](V_OFF + sr1 + 64)), o4, False, False)
                    _mma_apple_transposable(o5, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 80).join(smem.unsafe_load[width=4](V_OFF + sr1 + 80)), o5, False, False)
                    _mma_apple_transposable(o6, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 96).join(smem.unsafe_load[width=4](V_OFF + sr1 + 96)), o6, False, False)
                    _mma_apple_transposable(o7, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 112).join(smem.unsafe_load[width=4](V_OFF + sr1 + 112)), o7, False, False)
                barrier()
                k_blk += BN

            while k_blk < k_limit:
                var kg = k_blk + lr
                var kg_off = k_base + kg * k_row_stride + lcol
                var vg_off = v_base + kg * v_row_stride + lcol
                if kg < skv_i:
                    comptime for ci in range(V_PER_T):
                        smem.unsafe_store[width=V_W](sm_w_k + ci * V_W, k_ptr.unsafe_load[width=V_W](kg_off + ci * V_W))
                    comptime for ci in range(V_PER_T):
                        smem.unsafe_store[width=V_W](sm_w_v + ci * V_W, v_ptr.unsafe_load[width=V_W](vg_off + ci * V_W))
                else:
                    comptime for ci in range(V_PER_T):
                        smem.unsafe_store[width=V_W](sm_w_k + ci * V_W, SIMD[DT, V_W](0.0))
                    comptime for ci in range(V_PER_T):
                        smem.unsafe_store[width=V_W](sm_w_v + ci * V_W, SIMD[DT, V_W](0.0))
                barrier()

                var s0 = SIMD[DType.float32, 8](0.0)
                _mma_apple_transposable(s0, q0, smem.unsafe_load[width=4](sr0 + 0).join(smem.unsafe_load[width=4](sr1 + 0)), s0, False, True)
                _mma_apple_transposable(s0, q1, smem.unsafe_load[width=4](sr0 + 16).join(smem.unsafe_load[width=4](sr1 + 16)), s0, False, True)
                _mma_apple_transposable(s0, q2, smem.unsafe_load[width=4](sr0 + 32).join(smem.unsafe_load[width=4](sr1 + 32)), s0, False, True)
                _mma_apple_transposable(s0, q3, smem.unsafe_load[width=4](sr0 + 48).join(smem.unsafe_load[width=4](sr1 + 48)), s0, False, True)
                comptime if D == 128:
                    _mma_apple_transposable(s0, q4, smem.unsafe_load[width=4](sr0 + 64).join(smem.unsafe_load[width=4](sr1 + 64)), s0, False, True)
                    _mma_apple_transposable(s0, q5, smem.unsafe_load[width=4](sr0 + 80).join(smem.unsafe_load[width=4](sr1 + 80)), s0, False, True)
                    _mma_apple_transposable(s0, q6, smem.unsafe_load[width=4](sr0 + 96).join(smem.unsafe_load[width=4](sr1 + 96)), s0, False, True)
                    _mma_apple_transposable(s0, q7, smem.unsafe_load[width=4](sr0 + 112).join(smem.unsafe_load[width=4](sr1 + 112)), s0, False, True)

                s0 = s0 * scale
                var kv = SIMD[DType.int32, 4](Int32(k_blk + cb), Int32(k_blk + cb + 1), Int32(k_blk + cb + 2), Int32(k_blk + cb + 3))
                s0 = kv.le(lim_lo).select(s0.slice[4, offset=0](), nv).join(kv.le(lim_hi).select(s0.slice[4, offset=4](), nv))

                var s0_lo = s0.slice[4, offset=0]()
                var s0_hi = s0.slice[4, offset=4]()
                var bmax_lo = _dfm_m5_fa_row_max4(s0_lo.reduce_max())
                var bmax_hi = _dfm_m5_fa_row_max4(s0_hi.reduce_max())
                var m_new_lo = max(m_lo, bmax_lo)
                var m_new_hi = max(m_hi, bmax_hi)
                var alpha_lo = exp2((m_lo - m_new_lo) * LOG2E) if (m_lo != neg_inf and m_new_lo != neg_inf) else Float32(0.0)
                var alpha_hi = exp2((m_hi - m_new_hi) * LOG2E) if (m_hi != neg_inf and m_new_hi != neg_inf) else Float32(0.0)
                var alpha_v = SIMD[DType.float32, 4](alpha_lo).join(SIMD[DType.float32, 4](alpha_hi))
                o0 = o0 * alpha_v
                o1 = o1 * alpha_v
                o2 = o2 * alpha_v
                o3 = o3 * alpha_v
                comptime if D == 128:
                    o4 = o4 * alpha_v
                    o5 = o5 * alpha_v
                    o6 = o6 * alpha_v
                    o7 = o7 * alpha_v
                var p_lo = exp2((s0_lo - m_new_lo) * LOG2E) if m_new_lo != neg_inf else s0_lo.eq(s0_lo).select(SIMD[DType.float32, 4](0.0), s0_lo)
                var p_hi = exp2((s0_hi - m_new_hi) * LOG2E) if m_new_hi != neg_inf else s0_hi.eq(s0_hi).select(SIMD[DType.float32, 4](0.0), s0_hi)
                l_lo = l_lo * alpha_lo + _dfm_m5_fa_row_sum4(p_lo.reduce_add())
                l_hi = l_hi * alpha_hi + _dfm_m5_fa_row_sum4(p_hi.reduce_add())
                m_lo = m_new_lo
                m_hi = m_new_hi
                var p0 = p_lo.join(p_hi).cast[DT]()

                _mma_apple_transposable(o0, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 0).join(smem.unsafe_load[width=4](V_OFF + sr1 + 0)), o0, False, False)
                _mma_apple_transposable(o1, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 16).join(smem.unsafe_load[width=4](V_OFF + sr1 + 16)), o1, False, False)
                _mma_apple_transposable(o2, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 32).join(smem.unsafe_load[width=4](V_OFF + sr1 + 32)), o2, False, False)
                _mma_apple_transposable(o3, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 48).join(smem.unsafe_load[width=4](V_OFF + sr1 + 48)), o3, False, False)
                comptime if D == 128:
                    _mma_apple_transposable(o4, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 64).join(smem.unsafe_load[width=4](V_OFF + sr1 + 64)), o4, False, False)
                    _mma_apple_transposable(o5, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 80).join(smem.unsafe_load[width=4](V_OFF + sr1 + 80)), o5, False, False)
                    _mma_apple_transposable(o6, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 96).join(smem.unsafe_load[width=4](V_OFF + sr1 + 96)), o6, False, False)
                    _mma_apple_transposable(o7, p0, smem.unsafe_load[width=4](V_OFF + sr0 + 112).join(smem.unsafe_load[width=4](V_OFF + sr1 + 112)), o7, False, False)
                barrier()
                k_blk += BN

            var inv_lo = (Float32(1.0) / l_lo) if (l_lo > Float32(0.0) and (l_lo - l_lo) == Float32(0.0)) else (Float32(0.0) / Float32(0.0))
            var inv_hi = (Float32(1.0) / l_hi) if (l_hi > Float32(0.0) and (l_hi - l_hi) == Float32(0.0)) else (Float32(0.0) / Float32(0.0))
            var inv_v = SIMD[DType.float32, 4](inv_lo).join(SIMD[DType.float32, 4](inv_hi))
            if q_lo_ok:
                o_ptr.unsafe_store[width=4](o_off_lo + 0, (o0 * inv_v).cast[DT]().slice[4, offset=0]())
                o_ptr.unsafe_store[width=4](o_off_lo + 16, (o1 * inv_v).cast[DT]().slice[4, offset=0]())
                o_ptr.unsafe_store[width=4](o_off_lo + 32, (o2 * inv_v).cast[DT]().slice[4, offset=0]())
                o_ptr.unsafe_store[width=4](o_off_lo + 48, (o3 * inv_v).cast[DT]().slice[4, offset=0]())
                comptime if D == 128:
                    o_ptr.unsafe_store[width=4](o_off_lo + 64, (o4 * inv_v).cast[DT]().slice[4, offset=0]())
                    o_ptr.unsafe_store[width=4](o_off_lo + 80, (o5 * inv_v).cast[DT]().slice[4, offset=0]())
                    o_ptr.unsafe_store[width=4](o_off_lo + 96, (o6 * inv_v).cast[DT]().slice[4, offset=0]())
                    o_ptr.unsafe_store[width=4](o_off_lo + 112, (o7 * inv_v).cast[DT]().slice[4, offset=0]())
            if q_hi_ok:
                o_ptr.unsafe_store[width=4](o_off_hi + 0, (o0 * inv_v).cast[DT]().slice[4, offset=4]())
                o_ptr.unsafe_store[width=4](o_off_hi + 16, (o1 * inv_v).cast[DT]().slice[4, offset=4]())
                o_ptr.unsafe_store[width=4](o_off_hi + 32, (o2 * inv_v).cast[DT]().slice[4, offset=4]())
                o_ptr.unsafe_store[width=4](o_off_hi + 48, (o3 * inv_v).cast[DT]().slice[4, offset=4]())
                comptime if D == 128:
                    o_ptr.unsafe_store[width=4](o_off_hi + 64, (o4 * inv_v).cast[DT]().slice[4, offset=4]())
                    o_ptr.unsafe_store[width=4](o_off_hi + 80, (o5 * inv_v).cast[DT]().slice[4, offset=4]())
                    o_ptr.unsafe_store[width=4](o_off_hi + 96, (o6 * inv_v).cast[DT]().slice[4, offset=4]())
                    o_ptr.unsafe_store[width=4](o_off_hi + 112, (o7 * inv_v).cast[DT]().slice[4, offset=4]())

            bh_g += bh_g_stride
    """
    |> String.trim_trailing()
  end
end
