defmodule DarkFlameMaster.Codegen.CPU.LibQuant do
  @moduledoc false

  def emit_cpu_quant_quantize_helper do
    """
    def _dfm_cpu_quant_quantize[
        T: DType,
        BITS: Int,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
    ](
        w_ptr: Pointer[Scalar[T], MutAnyOrigin],
        packed_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[T], MutAnyOrigin],
        b_ptr: Pointer[Scalar[T], MutAnyOrigin],
        rows: Int,
        k: Int,
        max_nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ):
        var nw = max(1, max_nw)
        var pa = stack_allocation[5, Int64]()
        pa[unsafe_offset=0] = Int64(Int(w_ptr))
        pa[unsafe_offset=1] = Int64(Int(packed_ptr))
        pa[unsafe_offset=2] = Int64(Int(s_ptr))
        pa[unsafe_offset=3] = Int64(Int(b_ptr))
        pa[unsafe_offset=4] = Int64(k)
        var pa_p = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(pa))

        def _q_cb(rs64: Int64, re64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
            comptime PACK_FACTOR = 32 // BITS
            comptime Q_MAX = (1 << BITS) - 1
            comptime HALF = 1 << (BITS - 1)
            comptime Q_POS_MAX = HALF - 1
            var wp = Pointer[Scalar[T], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
            var pp = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
            var sp = Pointer[Scalar[T], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
            var bp = Pointer[Scalar[T], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
            var kk = Int(ua[unsafe_offset=4])
            var num_groups = kk // GROUP_SIZE
            var k_words = kk // PACK_FACTOR
            var words_per_group = GROUP_SIZE // PACK_FACTOR
            for r in range(Int(rs64), Int(re64)):
                var row_w_base = r * kk
                var row_g_base = r * num_groups
                var row_p_base = r * k_words
                for g in range(num_groups):
                    var g_start = row_w_base + g * GROUP_SIZE
                    var g_off = row_g_base + g
                    var sc_eff = Float32(1.0)
                    var bi_eff = Float32(0.0)

                    comptime if HAS_BIAS:
                        var w_min = Float32(wp[unsafe_offset=g_start])
                        var w_max = w_min
                        for i in range(1, GROUP_SIZE):
                            var v = Float32(wp[unsafe_offset=g_start + i])
                            if v < w_min:
                                w_min = v
                            if v > w_max:
                                w_max = v
                        var raw_s = (w_max - w_min) / Float32(Q_MAX)
                        var sc_t = Scalar[T](Float32(1.0) if raw_s == Float32(0.0) else raw_s)
                        var bi_t = Scalar[T](w_min)
                        sp[unsafe_offset=g_off] = sc_t
                        bp[unsafe_offset=g_off] = bi_t
                        var sc_f = Float32(sc_t)
                        sc_eff = Float32(1.0) if sc_f == Float32(0.0) else sc_f
                        bi_eff = Float32(bi_t)
                    else:
                        var max_abs = Float32(0.0)
                        for i in range(GROUP_SIZE):
                            var av = abs(Float32(wp[unsafe_offset=g_start + i]))
                            if av > max_abs:
                                max_abs = av
                        var raw_s = max_abs / Float32(Q_POS_MAX)
                        var sc_t = Scalar[T](Float32(1.0) if raw_s == Float32(0.0) else raw_s)
                        sp[unsafe_offset=g_off] = sc_t
                        var sc_f = Float32(sc_t)
                        sc_eff = Float32(1.0) if sc_f == Float32(0.0) else sc_f

                    var p_base = row_p_base + g * words_per_group
                    for w_i in range(words_per_group):
                        var word = UInt32(0)
                        var elem_base = g_start + w_i * PACK_FACTOR
                        for j in range(PACK_FACTOR):
                            var fv = Float32(wp[unsafe_offset=elem_base + j])
                            var q_int: Int
                            comptime if HAS_BIAS:
                                var scaled = (fv - bi_eff) / sc_eff
                                q_int = Int(scaled + Float32(0.5)) if scaled >= Float32(0.0) else -Int(-scaled + Float32(0.5))
                            else:
                                var scaled = fv / sc_eff
                                var r_int = Int(scaled + Float32(0.5)) if scaled >= Float32(0.0) else -Int(-scaled + Float32(0.5))
                                q_int = r_int + HALF
                            if q_int < 0:
                                q_int = 0
                            elif q_int > Q_MAX:
                                q_int = Q_MAX
                            word |= UInt32(q_int) << UInt32(j * BITS)
                        pp[unsafe_offset=p_base + w_i] = word

        if rows >= 32 and nw > 1:
            var csize = max(4, (rows + nw * 4 - 1) // (nw * 4))
            _dfm_cpu_par_range(par_fn, par_ctx, rows, csize, min(nw, (rows + csize - 1) // csize), _q_cb, pa_p)
        else:
            _q_cb(0, Int64(rows), pa_p)
    """
    |> String.trim_trailing()
  end

  def emit_cpu_quant_dequantize_helper do
    """
    def _dfm_cpu_quant_dequantize[
        T: DType,
        BITS: Int,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
    ](
        packed_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[T], MutAnyOrigin],
        b_ptr: Pointer[Scalar[T], MutAnyOrigin],
        dst_ptr: Pointer[Scalar[T], MutAnyOrigin],
        rows: Int,
        k: Int,
        max_nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ):
        var nw = max(1, max_nw)
        var pa = stack_allocation[5, Int64]()
        pa[unsafe_offset=0] = Int64(Int(packed_ptr))
        pa[unsafe_offset=1] = Int64(Int(s_ptr))
        pa[unsafe_offset=2] = Int64(Int(b_ptr))
        pa[unsafe_offset=3] = Int64(Int(dst_ptr))
        pa[unsafe_offset=4] = Int64(k)
        var pa_p = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(pa))

        def _dq_cb(rs64: Int64, re64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
            comptime HALF = Float32(1 << (BITS - 1))
            var wb_ptr = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
            var sp = Pointer[Scalar[T], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
            var bp = Pointer[Scalar[T], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
            var dp = Pointer[Scalar[T], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
            var kk = Int(ua[unsafe_offset=4])
            var num_groups = kk // GROUP_SIZE
            for r in range(Int(rs64), Int(re64)):
                var row_g_base = r * num_groups
                var row_d_base = r * kk
                comptime if BITS == 4:
                    var row_b_base = r * (kk >> 1)
                    for g in range(num_groups):
                        var g_off = row_g_base + g
                        var sc = Float32(sp[unsafe_offset=g_off])
                        var bi = Float32(bp[unsafe_offset=g_off]) if HAS_BIAS else Float32(0.0)
                        var g_k = g * GROUP_SIZE
                        var i = 0
                        while i < GROUP_SIZE:
                            var b0 = wb_ptr.unsafe_load[width=8](row_b_base + ((g_k + i) >> 1))
                            var lo_f = (b0 & SIMD[DType.uint8, 8](0x0F)).cast[DType.float32]()
                            var hi_f = (b0 >> SIMD[DType.uint8, 8](4)).cast[DType.float32]()
                            var lo_t: SIMD[T, 8]
                            var hi_t: SIMD[T, 8]
                            comptime if HAS_BIAS:
                                lo_t = (lo_f * sc + bi).cast[T]()
                                hi_t = (hi_f * sc + bi).cast[T]()
                            else:
                                lo_t = ((lo_f - HALF) * sc).cast[T]()
                                hi_t = ((hi_f - HALF) * sc).cast[T]()
                            dp.unsafe_store[width=16](row_d_base + g_k + i, lo_t.interleave(hi_t))
                            i += 16
                else:
                    var row_b_base = r * kk
                    for g in range(num_groups):
                        var g_off = row_g_base + g
                        var sc = Float32(sp[unsafe_offset=g_off])
                        var bi = Float32(bp[unsafe_offset=g_off]) if HAS_BIAS else Float32(0.0)
                        var g_k = g * GROUP_SIZE
                        var i = 0
                        while i < GROUP_SIZE:
                            var qf = wb_ptr.unsafe_load[width=8](row_b_base + g_k + i).cast[DType.float32]()
                            var out_t: SIMD[T, 8]
                            comptime if HAS_BIAS:
                                out_t = (qf * sc + bi).cast[T]()
                            else:
                                out_t = ((qf - HALF) * sc).cast[T]()
                            dp.unsafe_store[width=8](row_d_base + g_k + i, out_t)
                            i += 8

        if rows >= 32 and nw > 1:
            var csize = max(4, (rows + nw * 4 - 1) // (nw * 4))
            _dfm_cpu_par_range(par_fn, par_ctx, rows, csize, min(nw, (rows + csize - 1) // csize), _dq_cb, pa_p)
        else:
            _dq_cb(0, Int64(rows), pa_p)
    """
    |> String.trim_trailing()
  end

  def emit_cpu_quant_matmul_helper do
    """
    @always_inline
    def _dfm_arm64_sdot(
        acc: SIMD[DType.int32, 4],
        a: SIMD[DType.int8, 16],
        b: SIMD[DType.int8, 16],
    ) -> SIMD[DType.int32, 4]:
        comptime if CompilationTarget.has_neon():
            comptime if CompilationTarget._has_feature["dotprod"]():
                return llvm_intrinsic["llvm.aarch64.neon.sdot.v4i32.v16i8", SIMD[DType.int32, 4]](acc, a, b)
            else:
                return acc
        else:
            return acc

    @always_inline
    def _dfm_arm64_smmla(
        acc: SIMD[DType.int32, 4],
        a: SIMD[DType.int8, 16],
        b: SIMD[DType.int8, 16],
    ) -> SIMD[DType.int32, 4]:
        comptime if CompilationTarget.has_neon():
            comptime if CompilationTarget._has_feature["i8mm"]():
                return llvm_intrinsic["llvm.aarch64.neon.smmla.v4i32.v16i8", SIMD[DType.int32, 4]](acc, a, b)
            else:
                return acc
        else:
            return acc

    @always_inline
    def _dfm_qmm_combine_q16_vec[
        BITS: Int, HAS_BIAS: Bool
    ](
        h: SIMD[DType.int32, 4],
        l: SIMD[DType.int32, 4],
        vs: SIMD[DType.int32, 4],
    ) -> SIMD[DType.float32, 4]:
        var qi = (h << SIMD[DType.int32, 4](8)) + l
        comptime if BITS == 4:
            comptime if not HAS_BIAS:
                qi -= vs << SIMD[DType.int32, 4](3)
        else:
            comptime if HAS_BIAS:
                qi += vs << SIMD[DType.int32, 4](7)
        return qi.cast[DType.float32]()

    @always_inline
    def _dfm_qmm_combine_q16_scalar[
        BITS: Int, HAS_BIAS: Bool
    ](
        h: SIMD[DType.int32, 4],
        l: SIMD[DType.int32, 4],
        vis: Int32,
    ) -> Float32:
        var qi = (h.reduce_add() << 8) + l.reduce_add()
        comptime if BITS == 4:
            comptime if not HAS_BIAS:
                qi -= vis << 3
        else:
            comptime if HAS_BIAS:
                qi += vis << 7
        return Float32(qi)

    @always_inline
    def _dfm_x86_vpdpbusd_512(
        acc: SIMD[DType.int32, 16],
        a: SIMD[DType.uint8, 64],
        b: SIMD[DType.int8, 64],
    ) -> SIMD[DType.int32, 16]:
        comptime if CompilationTarget.is_x86() and CompilationTarget.has_avx512f():
            comptime if CompilationTarget._has_feature["avx512vnni"]():
                return llvm_intrinsic["llvm.x86.avx512.vpdpbusd.512", SIMD[DType.int32, 16]](acc, a, b)
            else:
                return acc
        else:
            return acc

    @always_inline
    def _dfm_x86_vpdpbusd_256(
        acc: SIMD[DType.int32, 8],
        a: SIMD[DType.uint8, 32],
        b: SIMD[DType.int8, 32],
    ) -> SIMD[DType.int32, 8]:
        comptime if CompilationTarget.is_x86():
            comptime if CompilationTarget._has_feature["avxvnni"]() or (
                CompilationTarget._has_feature["avx512vnni"]()
                and CompilationTarget._has_feature["avx512vl"]()
            ):
                return llvm_intrinsic["llvm.x86.avx512.vpdpbusd.256", SIMD[DType.int32, 8]](acc, a, b)
            elif CompilationTarget.has_avx512f() and CompilationTarget._has_feature["avx512vnni"]():
                var a64 = a.join(SIMD[DType.uint8, 32](0))
                var b64 = b.join(SIMD[DType.int8, 32](0))
                var acc16 = acc.join(SIMD[DType.int32, 8](0))
                return llvm_intrinsic["llvm.x86.avx512.vpdpbusd.512", SIMD[DType.int32, 16]](acc16, a64, b64).slice[8, offset=0]()
            else:
                return acc
        else:
            return acc

    @always_inline
    def _dfm_x86_pmaddubsw_256(
        a: SIMD[DType.uint8, 32],
        b: SIMD[DType.int8, 32],
    ) -> SIMD[DType.int16, 16]:
        comptime if CompilationTarget.is_x86() and CompilationTarget.has_avx2():
            return llvm_intrinsic["llvm.x86.avx2.pmadd.ub.sw", SIMD[DType.int16, 16]](a, b)
        else:
            return SIMD[DType.int16, 16](0)

    @always_inline
    def _dfm_x86_pmaddwd_256(
        a: SIMD[DType.int16, 16],
        b: SIMD[DType.int16, 16],
    ) -> SIMD[DType.int32, 8]:
        comptime if CompilationTarget.is_x86() and CompilationTarget.has_avx2():
            return llvm_intrinsic["llvm.x86.avx2.pmadd.wd", SIMD[DType.int32, 8]](a, b)
        else:
            return SIMD[DType.int32, 8](0)

    @always_inline
    def _dfm_x86_phaddd_128(
        a: SIMD[DType.int32, 4],
        b: SIMD[DType.int32, 4],
    ) -> SIMD[DType.int32, 4]:
        comptime if CompilationTarget.is_x86() and CompilationTarget.has_avx2():
            return llvm_intrinsic["llvm.x86.ssse3.phadd.d.128", SIMD[DType.int32, 4]](a, b)
        else:
            return SIMD[DType.int32, 4](a[0] + a[1], a[2] + a[3], b[0] + b[1], b[2] + b[3])

    @always_inline
    def _dfm_x86_hsum4_i32_to_f32[
        BITS: Int, HAS_BIAS: Bool
    ](
        a0: SIMD[DType.int32, 8],
        a1: SIMD[DType.int32, 8],
        a2: SIMD[DType.int32, 8],
        a3: SIMD[DType.int32, 8],
        vis: Int32,
    ) -> SIMD[DType.float32, 4]:
        var s0 = a0.slice[4, offset=0]() + a0.slice[4, offset=4]()
        var s1 = a1.slice[4, offset=0]() + a1.slice[4, offset=4]()
        var s2 = a2.slice[4, offset=0]() + a2.slice[4, offset=4]()
        var s3 = a3.slice[4, offset=0]() + a3.slice[4, offset=4]()
        var p01 = _dfm_x86_phaddd_128(s0, s1)
        var p23 = _dfm_x86_phaddd_128(s2, s3)
        var q = _dfm_x86_phaddd_128(p01, p23)
        comptime if not HAS_BIAS:
            comptime if BITS == 4:
                q -= SIMD[DType.int32, 4](vis << 3)
            else:
                q -= SIMD[DType.int32, 4](vis << 7)
        return q.cast[DType.float32]()

    @always_inline
    def _dfm_x86_hsum4_i32_512_to_f32[
        BITS: Int, HAS_BIAS: Bool
    ](
        a0: SIMD[DType.int32, 16],
        a1: SIMD[DType.int32, 16],
        a2: SIMD[DType.int32, 16],
        a3: SIMD[DType.int32, 16],
        vis: Int32,
    ) -> SIMD[DType.float32, 4]:
        return _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](
            a0.slice[8, offset=0]() + a0.slice[8, offset=8](),
            a1.slice[8, offset=0]() + a1.slice[8, offset=8](),
            a2.slice[8, offset=0]() + a2.slice[8, offset=8](),
            a3.slice[8, offset=0]() + a3.slice[8, offset=8](),
            vis,
        )

    @always_inline
    def _dfm_x86_hsum1_i32_to_f32[
        BITS: Int, HAS_BIAS: Bool
    ](
        a: SIMD[DType.int32, 8],
        vis: Int32,
    ) -> Float32:
        var qi = a.reduce_add()
        comptime if not HAS_BIAS:
            comptime if BITS == 4:
                qi -= vis << 3
            else:
                qi -= vis << 7
        return Float32(qi)

    @always_inline
    def _dfm_qmm_pack_smmla_pair[BITS: Int, GROUP_SIZE: Int](
        wbp: Pointer[UInt8, MutAnyOrigin],
        r0: Int,
        r1: Int,
        wb_stride: Int,
        g_off: Int,
        wp: Pointer[Int8, MutAnyOrigin],
        base: Int,
    ):
        comptime if BITS == 4:
            comptime MASK0F = SIMD[DType.uint8, 16](0x0F)
            comptime SH4 = SIMD[DType.uint8, 16](4)
            comptime BLKS = GROUP_SIZE >> 5
            var row0_off = r0 * wb_stride + g_off
            var row1_off = r1 * wb_stride + g_off
            for c_blk in range(BLKS):
                var bo = c_blk << 4
                var dst_e = base + (c_blk << 5)
                var dst_o = base + GROUP_SIZE + (c_blk << 5)
                var b0 = wbp.unsafe_load[width=16](row0_off + bo)
                var b1 = wbp.unsafe_load[width=16](row1_off + bo)
                var e0 = (b0 & MASK0F).cast[DType.int8]()
                var o0 = (b0 >> SH4).cast[DType.int8]()
                var e1 = (b1 & MASK0F).cast[DType.int8]()
                var o1 = (b1 >> SH4).cast[DType.int8]()
                wp.unsafe_store[width=8](dst_e + 0, e0.slice[8, offset=0]())
                wp.unsafe_store[width=8](dst_e + 8, e1.slice[8, offset=0]())
                wp.unsafe_store[width=8](dst_e + 16, e0.slice[8, offset=8]())
                wp.unsafe_store[width=8](dst_e + 24, e1.slice[8, offset=8]())
                wp.unsafe_store[width=8](dst_o + 0, o0.slice[8, offset=0]())
                wp.unsafe_store[width=8](dst_o + 8, o1.slice[8, offset=0]())
                wp.unsafe_store[width=8](dst_o + 16, o0.slice[8, offset=8]())
                wp.unsafe_store[width=8](dst_o + 24, o1.slice[8, offset=8]())
        else:
            comptime X80 = SIMD[DType.uint8, 16](0x80)
            comptime BLKS = GROUP_SIZE >> 4
            var row0_off = r0 * wb_stride + g_off
            var row1_off = r1 * wb_stride + g_off
            for c_blk in range(BLKS):
                var bo = c_blk << 4
                var dst = base + (c_blk << 5)
                var q0 = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](row0_off + bo) ^ X80)
                var q1 = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](row1_off + bo) ^ X80)
                wp.unsafe_store[width=8](dst + 0, q0.slice[8, offset=0]())
                wp.unsafe_store[width=8](dst + 8, q1.slice[8, offset=0]())
                wp.unsafe_store[width=8](dst + 16, q0.slice[8, offset=8]())
                wp.unsafe_store[width=8](dst + 24, q1.slice[8, offset=8]())

    @no_inline
    def _dfm_cpu_qmm_q16_decode[
        XT: DType,
        ST: DType,
        OT: DType,
        BITS: Int,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_RES: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        wb_ptr: Pointer[UInt8, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        res_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        m_total: Int,
        n_out: Int,
        k_in: Int,
        num_groups: Int,
        nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ) -> Bool:
        comptime if CompilationTarget.has_neon():
            comptime if CompilationTarget._has_feature["dotprod"]() and (XT == DType.float16 or XT == DType.bfloat16) and (OT == DType.float16 or OT == DType.bfloat16) and (BITS == 4 or BITS == 8) and GROUP_SIZE >= 32 and (GROUP_SIZE % 32) == 0 and GROUP_SIZE <= 256:
                comptime Q16_MAX = Float32(32639.0)
                comptime Q16_LO = SIMD[DType.int32, 8](-32639)
                comptime Q16_HI = SIMD[DType.int32, 8](32639)
                comptime Q16_HALF = SIMD[DType.int32, 8](128)
                comptime Q16_SH = SIMD[DType.int32, 8](8)
                comptime DR_LIMIT = Float32(64.0) if (XT == DType.float16 or OT == DType.float16) else Float32(256.0)
                comptime NEED_VIS = (BITS == 4 and not HAS_BIAS) or (BITS == 8 and HAS_BIAS)
                var half_k = k_in >> 1
                var x_elems = m_total * k_in
                var total_grp = m_total * num_groups
                var q_stk = stack_allocation[8192, Int8]()
                var xs_stk = stack_allocation[256, Float32]()
                var vis_stk = stack_allocation[128, Int32]()
                var use_stk = (x_elems <= 4096) and (total_grp <= 128)
                var heap_q = _DfmCpuBuf[Int8]()
                var heap_xs = _DfmCpuBuf[Float32]()
                var heap_vis = _DfmCpuBuf[Int32]()
                var q_base = q_stk.unsafe_origin_cast[MutAnyOrigin]()
                var xs_base = xs_stk.unsafe_origin_cast[MutAnyOrigin]()
                var vis_ptr = vis_stk.unsafe_origin_cast[MutAnyOrigin]()
                if not use_stk:
                    heap_q = _DfmCpuBuf[Int8](2 * x_elems, False)
                    heap_xs = _DfmCpuBuf[Float32](2 * total_grp, False)
                    if heap_q.addr == 0 or heap_xs.addr == 0:
                        return False
                    q_base = heap_q.ptr()
                    xs_base = heap_xs.ptr()
                    comptime if NEED_VIS:
                        heap_vis = _DfmCpuBuf[Int32](total_grp, False)
                        if heap_vis.addr == 0:
                            return False
                        vis_ptr = heap_vis.ptr()

                var xeh_ptr = q_base
                var xoh_ptr = q_base.unsafe_offset(m_total * half_k) if BITS == 4 else q_base
                var xel_ptr = q_base.unsafe_offset(2 * m_total * half_k) if BITS == 4 else q_base.unsafe_offset(x_elems)
                var xol_ptr = q_base.unsafe_offset(3 * m_total * half_k) if BITS == 4 else q_base.unsafe_offset(x_elems)
                var xsc_ptr = xs_base
                var xsum_ptr = xs_base.unsafe_offset(total_grp)

                for m in range(m_total):
                    var x_base = m * k_in
                    var xm_half = m * half_k
                    var xm_grp = m * num_groups
                    for g in range(num_groups):
                        var g_k = g * GROUP_SIZE
                        var amax_v = SIMD[DType.float32, 8](0.0)
                        var xsum_v = SIMD[DType.float32, 8](0.0)
                        var asum_v = SIMD[DType.float32, 8](0.0)
                        var i = 0
                        while i < GROUP_SIZE:
                            var xv = x_ptr.unsafe_load[width=8](x_base + g_k + i).cast[DType.float32]()
                            xsum_v += xv
                            var axv = abs(xv)
                            asum_v += axv
                            amax_v = max(amax_v, axv)
                            i += 8
                        var amax = amax_v.reduce_max()
                        var x_sum = xsum_v.reduce_add()
                        var sum_abs = asum_v.reduce_add()
                        var sum_other = sum_abs - amax
                        var dr_bad = sum_other > Float32(0.0) and Float32(GROUP_SIZE - 1) * amax > DR_LIMIT * sum_other
                        if not dr_bad and amax > Float32(0.0):
                            var qtr_amax = Float32(0.25) * amax
                            var tiny_thresh = amax * Float32(6.103515625e-5)
                            var small_v = SIMD[DType.float32, 8](0.0)
                            var cnt_v = SIMD[DType.float32, 8](0.0)
                            var tiny_any = False
                            var si = 0
                            while si < GROUP_SIZE:
                                var axv = abs(x_ptr.unsafe_load[width=8](x_base + g_k + si).cast[DType.float32]())
                                var pos = axv.gt(SIMD[DType.float32, 8](0.0))
                                var is_sm = pos & axv.lt(qtr_amax)
                                small_v += is_sm.select(axv, SIMD[DType.float32, 8](0.0))
                                cnt_v += is_sm.select(SIMD[DType.float32, 8](1.0), SIMD[DType.float32, 8](0.0))
                                if (pos & axv.lt(tiny_thresh)).reduce_or():
                                    tiny_any = True
                                si += 8
                            var sum_small = small_v.reduce_add()
                            var cnt_small = cnt_v.reduce_add()
                            if tiny_any or (cnt_small > Float32(0.0) and cnt_small * amax > DR_LIMIT * sum_small):
                                dr_bad = True
                        if (
                            not (x_sum == x_sum)
                            or not (amax == amax)
                            or not (sum_abs == sum_abs)
                            or amax > Float32(32768.0)
                            or (amax > Float32(0.0) and amax < Float32(1.0e-30))
                            or dr_bad
                        ):
                            _ = heap_q^
                            _ = heap_xs^
                            _ = heap_vis^
                            return False
                        var x_sc = amax / Q16_MAX if amax > Float32(0.0) else Float32(0.0)
                        var inv = Q16_MAX / amax if amax > Float32(0.0) else Float32(0.0)
                        xsc_ptr[unsafe_offset=xm_grp + g] = x_sc
                        xsum_ptr[unsafe_offset=xm_grp + g] = x_sum

                        comptime if BITS == 4:
                            var vis_v = SIMD[DType.int32, 8](0)
                            var j = 0
                            while j < GROUP_SIZE:
                                var v0 = x_ptr.unsafe_load[width=8](x_base + g_k + j).cast[DType.float32]()
                                var v1 = x_ptr.unsafe_load[width=8](x_base + g_k + j + 8).cast[DType.float32]()
                                var dd0 = v0.deinterleave()
                                var dd1 = v1.deinterleave()
                                var ve = dd0[0].join(dd1[0]) * inv
                                var vo = dd0[1].join(dd1[1]) * inv
                                var ae = ve.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                var ao = vo.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                var vie = min(max((ve + ae).cast[DType.int32](), Q16_LO), Q16_HI)
                                var vio = min(max((vo + ao).cast[DType.int32](), Q16_LO), Q16_HI)
                                comptime if NEED_VIS:
                                    vis_v += vie + vio
                                var he = (vie + Q16_HALF) >> Q16_SH
                                var le = vie - (he << Q16_SH)
                                var ho = (vio + Q16_HALF) >> Q16_SH
                                var lo = vio - (ho << Q16_SH)
                                var boff = (g_k + j) >> 1
                                xeh_ptr.unsafe_store[width=8](xm_half + boff, he.cast[DType.int8]())
                                xel_ptr.unsafe_store[width=8](xm_half + boff, le.cast[DType.int8]())
                                xoh_ptr.unsafe_store[width=8](xm_half + boff, ho.cast[DType.int8]())
                                xol_ptr.unsafe_store[width=8](xm_half + boff, lo.cast[DType.int8]())
                                j += 16
                            comptime if NEED_VIS:
                                vis_ptr[unsafe_offset=xm_grp + g] = vis_v.reduce_add()
                        else:
                            var vis_v = SIMD[DType.int32, 8](0)
                            var j = 0
                            while j < GROUP_SIZE:
                                var vf = x_ptr.unsafe_load[width=8](x_base + g_k + j).cast[DType.float32]() * inv
                                var af = vf.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                var vi = min(max((vf + af).cast[DType.int32](), Q16_LO), Q16_HI)
                                comptime if NEED_VIS:
                                    vis_v += vi
                                var hi = (vi + Q16_HALF) >> Q16_SH
                                var lo = vi - (hi << Q16_SH)
                                xeh_ptr.unsafe_store[width=8](x_base + g_k + j, hi.cast[DType.int8]())
                                xel_ptr.unsafe_store[width=8](x_base + g_k + j, lo.cast[DType.int8]())
                                j += 8
                            comptime if NEED_VIS:
                                vis_ptr[unsafe_offset=xm_grp + g] = vis_v.reduce_add()

                var da = stack_allocation[16, Int64]()
                da[unsafe_offset=0] = Int64(Int(xeh_ptr))
                da[unsafe_offset=1] = Int64(Int(xoh_ptr))
                da[unsafe_offset=2] = Int64(Int(xel_ptr))
                da[unsafe_offset=3] = Int64(Int(xol_ptr))
                da[unsafe_offset=4] = Int64(Int(xsc_ptr))
                da[unsafe_offset=5] = Int64(Int(xsum_ptr))
                da[unsafe_offset=6] = Int64(Int(wb_ptr))
                da[unsafe_offset=7] = Int64(Int(s_ptr))
                da[unsafe_offset=8] = Int64(Int(b_ptr))
                da[unsafe_offset=9] = Int64(Int(res_ptr))
                da[unsafe_offset=10] = Int64(Int(out_ptr))
                da[unsafe_offset=11] = Int64(m_total)
                da[unsafe_offset=12] = Int64(n_out)
                da[unsafe_offset=13] = Int64(k_in)
                da[unsafe_offset=14] = Int64(num_groups)
                da[unsafe_offset=15] = Int64(Int(vis_ptr))
                var da_p = da.unsafe_origin_cast[MutAnyOrigin]()

                def _decode_q16_cb(ns64: Int64, ne64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                    comptime MASK0F = SIMD[DType.uint8, 16](0x0F)
                    comptime SH4 = SIMD[DType.uint8, 16](4)
                    comptime X80 = SIMD[DType.uint8, 16](0x80)
                    var xeh_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                    var xoh_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                    var xel_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
                    var xol_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
                    var xsc_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=4]))
                    var xs_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=5]))
                    var wbp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=6]))
                    var sp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=7]))
                    var bp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=8]))
                    var rp = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=9]))
                    var op = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=10]))
                    var mt = Int(ua[unsafe_offset=11])
                    var no = Int(ua[unsafe_offset=12])
                    var ki = Int(ua[unsafe_offset=13])
                    var ng = Int(ua[unsafe_offset=14])
                    var vis_p = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=15]))
                    var hk = ki >> 1
                    var n = Int(ns64)
                    var ne = Int(ne64)

                    while n + 4 <= ne:
                        var g0 = n * ng
                        var g1 = (n + 1) * ng
                        var g2 = (n + 2) * ng
                        var g3 = (n + 3) * ng
                        comptime if BITS == 4:
                            var wb0 = n * hk
                            var wb1 = (n + 1) * hk
                            var wb2 = (n + 2) * hk
                            var wb3 = (n + 3) * hk
                            for m in range(mt):
                                var xm_half = m * hk
                                var xm_grp = m * ng
                                var acc0 = Float32(0.0)
                                var acc1 = Float32(0.0)
                                var acc2 = Float32(0.0)
                                var acc3 = Float32(0.0)
                                for g in range(ng):
                                    var g_boff = g * (GROUP_SIZE >> 1)
                                    var h00 = SIMD[DType.int32, 4](0); var h01 = SIMD[DType.int32, 4](0)
                                    var l00 = SIMD[DType.int32, 4](0); var l01 = SIMD[DType.int32, 4](0)
                                    var h10 = SIMD[DType.int32, 4](0); var h11 = SIMD[DType.int32, 4](0)
                                    var l10 = SIMD[DType.int32, 4](0); var l11 = SIMD[DType.int32, 4](0)
                                    var h20 = SIMD[DType.int32, 4](0); var h21 = SIMD[DType.int32, 4](0)
                                    var l20 = SIMD[DType.int32, 4](0); var l21 = SIMD[DType.int32, 4](0)
                                    var h30 = SIMD[DType.int32, 4](0); var h31 = SIMD[DType.int32, 4](0)
                                    var l30 = SIMD[DType.int32, 4](0); var l31 = SIMD[DType.int32, 4](0)
                                    var i = 0
                                    while i < (GROUP_SIZE >> 1):
                                        var boff = g_boff + i
                                        var xeh = xeh_p.unsafe_load[width=16](xm_half + boff)
                                        var xoh = xoh_p.unsafe_load[width=16](xm_half + boff)
                                        var xel = xel_p.unsafe_load[width=16](xm_half + boff)
                                        var xol = xol_p.unsafe_load[width=16](xm_half + boff)

                                        var b0 = wbp.unsafe_load[width=16](wb0 + boff)
                                        var q0e = (b0 & MASK0F).cast[DType.int8]()
                                        var q0o = (b0 >> SH4).cast[DType.int8]()
                                        h00 = _dfm_arm64_sdot(h00, xeh, q0e); h01 = _dfm_arm64_sdot(h01, xoh, q0o)
                                        l00 = _dfm_arm64_sdot(l00, xel, q0e); l01 = _dfm_arm64_sdot(l01, xol, q0o)

                                        var b1 = wbp.unsafe_load[width=16](wb1 + boff)
                                        var q1e = (b1 & MASK0F).cast[DType.int8]()
                                        var q1o = (b1 >> SH4).cast[DType.int8]()
                                        h10 = _dfm_arm64_sdot(h10, xeh, q1e); h11 = _dfm_arm64_sdot(h11, xoh, q1o)
                                        l10 = _dfm_arm64_sdot(l10, xel, q1e); l11 = _dfm_arm64_sdot(l11, xol, q1o)

                                        var b2 = wbp.unsafe_load[width=16](wb2 + boff)
                                        var q2e = (b2 & MASK0F).cast[DType.int8]()
                                        var q2o = (b2 >> SH4).cast[DType.int8]()
                                        h20 = _dfm_arm64_sdot(h20, xeh, q2e); h21 = _dfm_arm64_sdot(h21, xoh, q2o)
                                        l20 = _dfm_arm64_sdot(l20, xel, q2e); l21 = _dfm_arm64_sdot(l21, xol, q2o)

                                        var b3 = wbp.unsafe_load[width=16](wb3 + boff)
                                        var q3e = (b3 & MASK0F).cast[DType.int8]()
                                        var q3o = (b3 >> SH4).cast[DType.int8]()
                                        h30 = _dfm_arm64_sdot(h30, xeh, q3e); h31 = _dfm_arm64_sdot(h31, xoh, q3o)
                                        l30 = _dfm_arm64_sdot(l30, xel, q3e); l31 = _dfm_arm64_sdot(l31, xol, q3o)
                                        i += 16

                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var q0 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h00 + h01, l00 + l01, vis)
                                    var q1 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h10 + h11, l10 + l11, vis)
                                    var q2 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h20 + h21, l20 + l21, vis)
                                    var q3 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h30 + h31, l30 + l31, vis)
                                    var x_sc = xsc_p[unsafe_offset=xm_grp + g]
                                    var sc0 = Float32(sp[unsafe_offset=g0 + g])
                                    var sc1 = Float32(sp[unsafe_offset=g1 + g])
                                    var sc2 = Float32(sp[unsafe_offset=g2 + g])
                                    var sc3 = Float32(sp[unsafe_offset=g3 + g])
                                    comptime if HAS_BIAS:
                                        var x_sum = xs_p[unsafe_offset=xm_grp + g]
                                        acc0 += sc0 * (x_sc * q0) + Float32(bp[unsafe_offset=g0 + g]) * x_sum
                                        acc1 += sc1 * (x_sc * q1) + Float32(bp[unsafe_offset=g1 + g]) * x_sum
                                        acc2 += sc2 * (x_sc * q2) + Float32(bp[unsafe_offset=g2 + g]) * x_sum
                                        acc3 += sc3 * (x_sc * q3) + Float32(bp[unsafe_offset=g3 + g]) * x_sum
                                    else:
                                        acc0 += sc0 * (x_sc * q0)
                                        acc1 += sc1 * (x_sc * q1)
                                        acc2 += sc2 * (x_sc * q2)
                                        acc3 += sc3 * (x_sc * q3)
                                var ob = m * no + n
                                comptime if HAS_RES:
                                    op[unsafe_offset=ob + 0] = Scalar[OT](acc0 + Float32(rp[unsafe_offset=ob + 0]))
                                    op[unsafe_offset=ob + 1] = Scalar[OT](acc1 + Float32(rp[unsafe_offset=ob + 1]))
                                    op[unsafe_offset=ob + 2] = Scalar[OT](acc2 + Float32(rp[unsafe_offset=ob + 2]))
                                    op[unsafe_offset=ob + 3] = Scalar[OT](acc3 + Float32(rp[unsafe_offset=ob + 3]))
                                else:
                                    op[unsafe_offset=ob + 0] = Scalar[OT](acc0)
                                    op[unsafe_offset=ob + 1] = Scalar[OT](acc1)
                                    op[unsafe_offset=ob + 2] = Scalar[OT](acc2)
                                    op[unsafe_offset=ob + 3] = Scalar[OT](acc3)
                        else:
                            var wb0 = n * ki
                            var wb1 = (n + 1) * ki
                            var wb2 = (n + 2) * ki
                            var wb3 = (n + 3) * ki
                            for m in range(mt):
                                var x_base = m * ki
                                var xm_grp = m * ng
                                var acc0 = Float32(0.0)
                                var acc1 = Float32(0.0)
                                var acc2 = Float32(0.0)
                                var acc3 = Float32(0.0)
                                for g in range(ng):
                                    var g_k = g * GROUP_SIZE
                                    var h00 = SIMD[DType.int32, 4](0); var h01 = SIMD[DType.int32, 4](0)
                                    var l00 = SIMD[DType.int32, 4](0); var l01 = SIMD[DType.int32, 4](0)
                                    var h10 = SIMD[DType.int32, 4](0); var h11 = SIMD[DType.int32, 4](0)
                                    var l10 = SIMD[DType.int32, 4](0); var l11 = SIMD[DType.int32, 4](0)
                                    var h20 = SIMD[DType.int32, 4](0); var h21 = SIMD[DType.int32, 4](0)
                                    var l20 = SIMD[DType.int32, 4](0); var l21 = SIMD[DType.int32, 4](0)
                                    var h30 = SIMD[DType.int32, 4](0); var h31 = SIMD[DType.int32, 4](0)
                                    var l30 = SIMD[DType.int32, 4](0); var l31 = SIMD[DType.int32, 4](0)
                                    var i = 0
                                    while i < GROUP_SIZE:
                                        var xh0 = xeh_p.unsafe_load[width=16](x_base + g_k + i)
                                        var xh1 = xeh_p.unsafe_load[width=16](x_base + g_k + i + 16)
                                        var xl0 = xel_p.unsafe_load[width=16](x_base + g_k + i)
                                        var xl1 = xel_p.unsafe_load[width=16](x_base + g_k + i + 16)

                                        var q0a = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb0 + g_k + i) ^ X80)
                                        var q0b = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb0 + g_k + i + 16) ^ X80)
                                        h00 = _dfm_arm64_sdot(h00, xh0, q0a); h01 = _dfm_arm64_sdot(h01, xh1, q0b)
                                        l00 = _dfm_arm64_sdot(l00, xl0, q0a); l01 = _dfm_arm64_sdot(l01, xl1, q0b)

                                        var q1a = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb1 + g_k + i) ^ X80)
                                        var q1b = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb1 + g_k + i + 16) ^ X80)
                                        h10 = _dfm_arm64_sdot(h10, xh0, q1a); h11 = _dfm_arm64_sdot(h11, xh1, q1b)
                                        l10 = _dfm_arm64_sdot(l10, xl0, q1a); l11 = _dfm_arm64_sdot(l11, xl1, q1b)

                                        var q2a = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb2 + g_k + i) ^ X80)
                                        var q2b = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb2 + g_k + i + 16) ^ X80)
                                        h20 = _dfm_arm64_sdot(h20, xh0, q2a); h21 = _dfm_arm64_sdot(h21, xh1, q2b)
                                        l20 = _dfm_arm64_sdot(l20, xl0, q2a); l21 = _dfm_arm64_sdot(l21, xl1, q2b)

                                        var q3a = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb3 + g_k + i) ^ X80)
                                        var q3b = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb3 + g_k + i + 16) ^ X80)
                                        h30 = _dfm_arm64_sdot(h30, xh0, q3a); h31 = _dfm_arm64_sdot(h31, xh1, q3b)
                                        l30 = _dfm_arm64_sdot(l30, xl0, q3a); l31 = _dfm_arm64_sdot(l31, xl1, q3b)
                                        i += 32

                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var q0 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h00 + h01, l00 + l01, vis)
                                    var q1 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h10 + h11, l10 + l11, vis)
                                    var q2 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h20 + h21, l20 + l21, vis)
                                    var q3 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h30 + h31, l30 + l31, vis)
                                    var x_sc = xsc_p[unsafe_offset=xm_grp + g]
                                    var sc0 = Float32(sp[unsafe_offset=g0 + g])
                                    var sc1 = Float32(sp[unsafe_offset=g1 + g])
                                    var sc2 = Float32(sp[unsafe_offset=g2 + g])
                                    var sc3 = Float32(sp[unsafe_offset=g3 + g])
                                    comptime if HAS_BIAS:
                                        var x_sum = xs_p[unsafe_offset=xm_grp + g]
                                        acc0 += sc0 * (x_sc * q0) + Float32(bp[unsafe_offset=g0 + g]) * x_sum
                                        acc1 += sc1 * (x_sc * q1) + Float32(bp[unsafe_offset=g1 + g]) * x_sum
                                        acc2 += sc2 * (x_sc * q2) + Float32(bp[unsafe_offset=g2 + g]) * x_sum
                                        acc3 += sc3 * (x_sc * q3) + Float32(bp[unsafe_offset=g3 + g]) * x_sum
                                    else:
                                        acc0 += sc0 * (x_sc * q0)
                                        acc1 += sc1 * (x_sc * q1)
                                        acc2 += sc2 * (x_sc * q2)
                                        acc3 += sc3 * (x_sc * q3)
                                var ob = m * no + n
                                comptime if HAS_RES:
                                    op[unsafe_offset=ob + 0] = Scalar[OT](acc0 + Float32(rp[unsafe_offset=ob + 0]))
                                    op[unsafe_offset=ob + 1] = Scalar[OT](acc1 + Float32(rp[unsafe_offset=ob + 1]))
                                    op[unsafe_offset=ob + 2] = Scalar[OT](acc2 + Float32(rp[unsafe_offset=ob + 2]))
                                    op[unsafe_offset=ob + 3] = Scalar[OT](acc3 + Float32(rp[unsafe_offset=ob + 3]))
                                else:
                                    op[unsafe_offset=ob + 0] = Scalar[OT](acc0)
                                    op[unsafe_offset=ob + 1] = Scalar[OT](acc1)
                                    op[unsafe_offset=ob + 2] = Scalar[OT](acc2)
                                    op[unsafe_offset=ob + 3] = Scalar[OT](acc3)
                        n += 4

                    while n < ne:
                        var w_g_base = n * ng
                        comptime if BITS == 4:
                            var w_b_base = n * hk
                            for m in range(mt):
                                var xm_half = m * hk
                                var xm_grp = m * ng
                                var acc = Float32(0.0)
                                for g in range(ng):
                                    var g_boff = g * (GROUP_SIZE >> 1)
                                    var h0 = SIMD[DType.int32, 4](0); var h1 = SIMD[DType.int32, 4](0)
                                    var l0 = SIMD[DType.int32, 4](0); var l1 = SIMD[DType.int32, 4](0)
                                    var i = 0
                                    while i < (GROUP_SIZE >> 1):
                                        var boff = g_boff + i
                                        var b = wbp.unsafe_load[width=16](w_b_base + boff)
                                        var qe = (b & MASK0F).cast[DType.int8]()
                                        var qo = (b >> SH4).cast[DType.int8]()
                                        h0 = _dfm_arm64_sdot(h0, xeh_p.unsafe_load[width=16](xm_half + boff), qe)
                                        h1 = _dfm_arm64_sdot(h1, xoh_p.unsafe_load[width=16](xm_half + boff), qo)
                                        l0 = _dfm_arm64_sdot(l0, xel_p.unsafe_load[width=16](xm_half + boff), qe)
                                        l1 = _dfm_arm64_sdot(l1, xol_p.unsafe_load[width=16](xm_half + boff), qo)
                                        i += 16
                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var qv = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h0 + h1, l0 + l1, vis)
                                    var x_sc = xsc_p[unsafe_offset=xm_grp + g]
                                    var sc = Float32(sp[unsafe_offset=w_g_base + g])
                                    comptime if HAS_BIAS:
                                        acc += sc * (x_sc * qv) + Float32(bp[unsafe_offset=w_g_base + g]) * xs_p[unsafe_offset=xm_grp + g]
                                    else:
                                        acc += sc * (x_sc * qv)
                                var ob = m * no + n
                                comptime if HAS_RES:
                                    op[unsafe_offset=ob] = Scalar[OT](acc + Float32(rp[unsafe_offset=ob]))
                                else:
                                    op[unsafe_offset=ob] = Scalar[OT](acc)
                        else:
                            var w_b_base = n * ki
                            for m in range(mt):
                                var x_base = m * ki
                                var xm_grp = m * ng
                                var acc = Float32(0.0)
                                for g in range(ng):
                                    var g_k = g * GROUP_SIZE
                                    var h0 = SIMD[DType.int32, 4](0); var h1 = SIMD[DType.int32, 4](0)
                                    var l0 = SIMD[DType.int32, 4](0); var l1 = SIMD[DType.int32, 4](0)
                                    var i = 0
                                    while i < GROUP_SIZE:
                                        var qa = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](w_b_base + g_k + i) ^ X80)
                                        var qb = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](w_b_base + g_k + i + 16) ^ X80)
                                        h0 = _dfm_arm64_sdot(h0, xeh_p.unsafe_load[width=16](x_base + g_k + i), qa)
                                        h1 = _dfm_arm64_sdot(h1, xeh_p.unsafe_load[width=16](x_base + g_k + i + 16), qb)
                                        l0 = _dfm_arm64_sdot(l0, xel_p.unsafe_load[width=16](x_base + g_k + i), qa)
                                        l1 = _dfm_arm64_sdot(l1, xel_p.unsafe_load[width=16](x_base + g_k + i + 16), qb)
                                        i += 32
                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var qv = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h0 + h1, l0 + l1, vis)
                                    var x_sc = xsc_p[unsafe_offset=xm_grp + g]
                                    var sc = Float32(sp[unsafe_offset=w_g_base + g])
                                    comptime if HAS_BIAS:
                                        acc += sc * (x_sc * qv) + Float32(bp[unsafe_offset=w_g_base + g]) * xs_p[unsafe_offset=xm_grp + g]
                                    else:
                                        acc += sc * (x_sc * qv)
                                var ob = m * no + n
                                comptime if HAS_RES:
                                    op[unsafe_offset=ob] = Scalar[OT](acc + Float32(rp[unsafe_offset=ob]))
                                else:
                                    op[unsafe_offset=ob] = Scalar[OT](acc)
                        n += 1

                if n_out >= 16 and nw > 1:
                    var chunk_rows = max(16, (((n_out // (nw * 4)) + 3) // 4) * 4)
                    _dfm_cpu_par_range(par_fn, par_ctx, n_out, chunk_rows, min(nw, max(1, (n_out + chunk_rows - 1) // chunk_rows)), _decode_q16_cb, da_p)
                else:
                    _decode_q16_cb(0, Int64(n_out), da_p)
                _ = heap_q^
                _ = heap_xs^
                _ = heap_vis^
                return True
            else:
                return False
        elif CompilationTarget.is_x86() and CompilationTarget.has_avx2():
            comptime if (XT == DType.float16 or XT == DType.bfloat16) and (OT == DType.float16 or OT == DType.bfloat16) and (BITS == 4 or BITS == 8) and (GROUP_SIZE == 32 or GROUP_SIZE == 64 or GROUP_SIZE == 128 or GROUP_SIZE == 256):
                comptime HAS_VNNI_512 = CompilationTarget.has_avx512f() and CompilationTarget._has_feature["avx512vnni"]()
                comptime HAS_VNNI_256 = CompilationTarget._has_feature["avxvnni"]() or (
                    CompilationTarget._has_feature["avx512vnni"]()
                    and CompilationTarget._has_feature["avx512vl"]()
                )
                comptime HAS_VNNI = HAS_VNNI_512 or HAS_VNNI_256
                comptime USE_VNNI_512 = HAS_VNNI_512 and (
                    (BITS == 8 and GROUP_SIZE >= 64)
                    or (BITS == 4 and GROUP_SIZE >= 128)
                )
                comptime USE_W8_I16_AVX2 = (BITS == 8) and (not HAS_VNNI)
                comptime Q16_MAX = Float32(32639.0)
                comptime Q16_LO = SIMD[DType.int32, 8](-32639)
                comptime Q16_HI = SIMD[DType.int32, 8](32639)
                comptime Q16_HALF = SIMD[DType.int32, 8](128)
                comptime Q16_SH = SIMD[DType.int32, 8](8)
                comptime DR_LIMIT = Float32(64.0) if (XT == DType.float16 or OT == DType.float16) else Float32(256.0)
                comptime NEED_VIS = not HAS_BIAS
                var half_k = k_in >> 1
                var x_elems = m_total * k_in
                var total_grp = m_total * num_groups
                var q_stk = stack_allocation[2048, Int32]()
                var xs_stk = stack_allocation[256, Float32]()
                var vis_stk = stack_allocation[128, Int32]()
                var use_stk = (x_elems <= 4096) and (total_grp <= 128)
                var heap_q = _DfmCpuBuf[Int8]()
                var heap_xs = _DfmCpuBuf[Float32]()
                var heap_vis = _DfmCpuBuf[Int32]()
                var q_base = q_stk.unsafe_origin_cast[MutAnyOrigin]().unsafe_bitcast[Int8]()
                var xs_base = xs_stk.unsafe_origin_cast[MutAnyOrigin]()
                var vis_ptr = vis_stk.unsafe_origin_cast[MutAnyOrigin]()
                if not use_stk:
                    heap_q = _DfmCpuBuf[Int8](2 * x_elems, False)
                    heap_xs = _DfmCpuBuf[Float32](2 * total_grp, False)
                    if heap_q.addr == 0 or heap_xs.addr == 0:
                        _ = heap_q^
                        _ = heap_xs^
                        _ = heap_vis^
                        return False
                    q_base = heap_q.ptr()
                    xs_base = heap_xs.ptr()
                    comptime if NEED_VIS:
                        heap_vis = _DfmCpuBuf[Int32](total_grp, False)
                        if heap_vis.addr == 0:
                            _ = heap_q^
                            _ = heap_xs^
                            _ = heap_vis^
                            return False
                        vis_ptr = heap_vis.ptr()

                var xeh_ptr = q_base
                var xoh_ptr = q_base.unsafe_offset(m_total * half_k) if BITS == 4 else q_base
                var xel_ptr = q_base.unsafe_offset(2 * m_total * half_k) if BITS == 4 else q_base.unsafe_offset(x_elems)
                var xol_ptr = q_base.unsafe_offset(3 * m_total * half_k) if BITS == 4 else q_base.unsafe_offset(x_elems)
                var x16_ptr = q_base.unsafe_bitcast[Int16]()
                var xsc_ptr = xs_base
                var xsum_ptr = xs_base.unsafe_offset(total_grp)

                for m in range(m_total):
                    var x_base = m * k_in
                    var xm_half = m * half_k
                    var xm_grp = m * num_groups
                    for g in range(num_groups):
                        var g_k = g * GROUP_SIZE
                        var amax_v = SIMD[DType.float32, 8](0.0)
                        var xsum_v = SIMD[DType.float32, 8](0.0)
                        var asum_v = SIMD[DType.float32, 8](0.0)
                        var i = 0
                        while i < GROUP_SIZE:
                            var xv = x_ptr.unsafe_load[width=8](x_base + g_k + i).cast[DType.float32]()
                            xsum_v += xv
                            var axv = abs(xv)
                            asum_v += axv
                            amax_v = max(amax_v, axv)
                            i += 8
                        var amax = amax_v.reduce_max()
                        var x_sum = xsum_v.reduce_add()
                        var sum_abs = asum_v.reduce_add()
                        var sum_other = sum_abs - amax
                        var dr_bad = sum_other > Float32(0.0) and Float32(GROUP_SIZE - 1) * amax > DR_LIMIT * sum_other
                        if not dr_bad and amax > Float32(0.0):
                            var qtr_amax = Float32(0.25) * amax
                            var tiny_thresh = amax * Float32(6.103515625e-5)
                            var small_v = SIMD[DType.float32, 8](0.0)
                            var cnt_v = SIMD[DType.float32, 8](0.0)
                            var tiny_any = False
                            var si = 0
                            while si < GROUP_SIZE:
                                var axv = abs(x_ptr.unsafe_load[width=8](x_base + g_k + si).cast[DType.float32]())
                                var pos = axv.gt(SIMD[DType.float32, 8](0.0))
                                var is_sm = pos & axv.lt(qtr_amax)
                                small_v += is_sm.select(axv, SIMD[DType.float32, 8](0.0))
                                cnt_v += is_sm.select(SIMD[DType.float32, 8](1.0), SIMD[DType.float32, 8](0.0))
                                if (pos & axv.lt(tiny_thresh)).reduce_or():
                                    tiny_any = True
                                si += 8
                            var sum_small = small_v.reduce_add()
                            var cnt_small = cnt_v.reduce_add()
                            if tiny_any or (cnt_small > Float32(0.0) and cnt_small * amax > DR_LIMIT * sum_small):
                                dr_bad = True
                        if (
                            not (x_sum == x_sum)
                            or not (amax == amax)
                            or not (sum_abs == sum_abs)
                            or amax > Float32(32768.0)
                            or (amax > Float32(0.0) and amax < Float32(1.0e-30))
                            or dr_bad
                        ):
                            _ = heap_q^
                            _ = heap_xs^
                            _ = heap_vis^
                            return False
                        var x_sc = amax / Q16_MAX if amax > Float32(0.0) else Float32(0.0)
                        var inv = Q16_MAX / amax if amax > Float32(0.0) else Float32(0.0)
                        xsc_ptr[unsafe_offset=xm_grp + g] = x_sc
                        xsum_ptr[unsafe_offset=xm_grp + g] = x_sum

                        comptime if BITS == 4:
                            var vis_v = SIMD[DType.int32, 8](0)
                            var j = 0
                            while j < GROUP_SIZE:
                                var v0 = x_ptr.unsafe_load[width=8](x_base + g_k + j).cast[DType.float32]()
                                var v1 = x_ptr.unsafe_load[width=8](x_base + g_k + j + 8).cast[DType.float32]()
                                var dd0 = v0.deinterleave()
                                var dd1 = v1.deinterleave()
                                var ve = dd0[0].join(dd1[0]) * inv
                                var vo = dd0[1].join(dd1[1]) * inv
                                var ae = ve.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                var ao = vo.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                var vie = min(max((ve + ae).cast[DType.int32](), Q16_LO), Q16_HI)
                                var vio = min(max((vo + ao).cast[DType.int32](), Q16_LO), Q16_HI)
                                comptime if NEED_VIS:
                                    vis_v += vie + vio
                                var he = (vie + Q16_HALF) >> Q16_SH
                                var le = vie - (he << Q16_SH)
                                var ho = (vio + Q16_HALF) >> Q16_SH
                                var lo = vio - (ho << Q16_SH)
                                var boff = (g_k + j) >> 1
                                xeh_ptr.unsafe_store[width=8](xm_half + boff, he.cast[DType.int8]())
                                xel_ptr.unsafe_store[width=8](xm_half + boff, le.cast[DType.int8]())
                                xoh_ptr.unsafe_store[width=8](xm_half + boff, ho.cast[DType.int8]())
                                xol_ptr.unsafe_store[width=8](xm_half + boff, lo.cast[DType.int8]())
                                j += 16
                            comptime if NEED_VIS:
                                vis_ptr[unsafe_offset=xm_grp + g] = vis_v.reduce_add()
                        elif USE_W8_I16_AVX2:
                            var vis_v = SIMD[DType.int32, 8](0)
                            var j = 0
                            while j < GROUP_SIZE:
                                var vf = x_ptr.unsafe_load[width=8](x_base + g_k + j).cast[DType.float32]() * inv
                                var af = vf.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                var vi = min(max((vf + af).cast[DType.int32](), Q16_LO), Q16_HI)
                                comptime if NEED_VIS:
                                    vis_v += vi
                                x16_ptr.unsafe_store[width=8](x_base + g_k + j, vi.cast[DType.int16]())
                                j += 8
                            comptime if NEED_VIS:
                                vis_ptr[unsafe_offset=xm_grp + g] = vis_v.reduce_add()
                        else:
                            var vis_v = SIMD[DType.int32, 8](0)
                            var j = 0
                            while j < GROUP_SIZE:
                                var vf = x_ptr.unsafe_load[width=8](x_base + g_k + j).cast[DType.float32]() * inv
                                var af = vf.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                var vi = min(max((vf + af).cast[DType.int32](), Q16_LO), Q16_HI)
                                comptime if NEED_VIS:
                                    vis_v += vi
                                var hi = (vi + Q16_HALF) >> Q16_SH
                                var lo = vi - (hi << Q16_SH)
                                xeh_ptr.unsafe_store[width=8](x_base + g_k + j, hi.cast[DType.int8]())
                                xel_ptr.unsafe_store[width=8](x_base + g_k + j, lo.cast[DType.int8]())
                                j += 8
                            comptime if NEED_VIS:
                                vis_ptr[unsafe_offset=xm_grp + g] = vis_v.reduce_add()

                var da = stack_allocation[16, Int64]()
                da[unsafe_offset=0] = Int64(Int(xeh_ptr))
                da[unsafe_offset=1] = Int64(Int(xoh_ptr))
                da[unsafe_offset=2] = Int64(Int(xel_ptr))
                da[unsafe_offset=3] = Int64(Int(xol_ptr))
                da[unsafe_offset=4] = Int64(Int(xsc_ptr))
                da[unsafe_offset=5] = Int64(Int(xsum_ptr))
                da[unsafe_offset=6] = Int64(Int(wb_ptr))
                da[unsafe_offset=7] = Int64(Int(s_ptr))
                da[unsafe_offset=8] = Int64(Int(b_ptr))
                da[unsafe_offset=9] = Int64(Int(res_ptr))
                da[unsafe_offset=10] = Int64(Int(out_ptr))
                da[unsafe_offset=11] = Int64(m_total)
                da[unsafe_offset=12] = Int64(n_out)
                da[unsafe_offset=13] = Int64(k_in)
                da[unsafe_offset=14] = Int64(num_groups)
                da[unsafe_offset=15] = Int64(Int(vis_ptr))
                var da_p = da.unsafe_origin_cast[MutAnyOrigin]()

                def _decode_q16_x86_cb(ns64: Int64, ne64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                    comptime MASK0F_16 = SIMD[DType.uint8, 16](0x0F)
                    comptime SH4_16 = SIMD[DType.uint8, 16](4)
                    comptime MASK0F_32 = SIMD[DType.uint8, 32](0x0F)
                    comptime SH4_32 = SIMD[DType.uint8, 32](4)
                    comptime MASK0F_64 = SIMD[DType.uint8, 64](0x0F)
                    comptime SH4_64 = SIMD[DType.uint8, 64](4)
                    comptime Z8 = SIMD[DType.int32, 8](0)
                    comptime Z16 = SIMD[DType.int32, 16](0)
                    comptime SH8 = SIMD[DType.int32, 8](8)
                    comptime SH8_16 = SIMD[DType.int32, 16](8)
                    comptime ONES16 = SIMD[DType.int16, 16](1)
                    var xeh_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                    var xoh_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                    var xel_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
                    var xol_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
                    var x16_p = xeh_p.unsafe_bitcast[Int16]()
                    var xsc_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=4]))
                    var xs_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=5]))
                    var wbp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=6]))
                    var sp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=7]))
                    var bp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=8]))
                    var rp = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=9]))
                    var op = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=10]))
                    var mt = Int(ua[unsafe_offset=11])
                    var no = Int(ua[unsafe_offset=12])
                    var ki = Int(ua[unsafe_offset=13])
                    var ng = Int(ua[unsafe_offset=14])
                    var vis_p = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=15]))
                    var hk = ki >> 1
                    var n = Int(ns64)
                    var ne = Int(ne64)

                    while n + 4 <= ne:
                        var g0 = n * ng
                        var g1 = (n + 1) * ng
                        var g2 = (n + 2) * ng
                        var g3 = (n + 3) * ng
                        comptime if BITS == 4:
                            var wb0 = n * hk
                            var wb1 = (n + 1) * hk
                            var wb2 = (n + 2) * hk
                            var wb3 = (n + 3) * hk
                            for m in range(mt):
                                var xm_half = m * hk
                                var xm_grp = m * ng
                                var acc_v = SIMD[DType.float32, 4](0.0)
                                for g in range(ng):
                                    var g_boff = g * (GROUP_SIZE >> 1)
                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var qv: SIMD[DType.float32, 4]
                                    comptime if GROUP_SIZE == 32:
                                        var xh32 = xeh_p.unsafe_load[width=16](xm_half + g_boff).join(xoh_p.unsafe_load[width=16](xm_half + g_boff))
                                        var xl32 = xel_p.unsafe_load[width=16](xm_half + g_boff).join(xol_p.unsafe_load[width=16](xm_half + g_boff))
                                        var b0 = wbp.unsafe_load[width=16](wb0 + g_boff)
                                        var b1 = wbp.unsafe_load[width=16](wb1 + g_boff)
                                        var b2 = wbp.unsafe_load[width=16](wb2 + g_boff)
                                        var b3 = wbp.unsafe_load[width=16](wb3 + g_boff)
                                        var q0 = (b0 & MASK0F_16).join(b0 >> SH4_16)
                                        var q1 = (b1 & MASK0F_16).join(b1 >> SH4_16)
                                        var q2 = (b2 & MASK0F_16).join(b2 >> SH4_16)
                                        var q3 = (b3 & MASK0F_16).join(b3 >> SH4_16)
                                        var a0: SIMD[DType.int32, 8]
                                        var a1: SIMD[DType.int32, 8]
                                        var a2: SIMD[DType.int32, 8]
                                        var a3: SIMD[DType.int32, 8]
                                        comptime if HAS_VNNI:
                                            a0 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q0, xh32) << SH8, q0, xl32)
                                            a1 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q1, xh32) << SH8, q1, xl32)
                                            a2 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q2, xh32) << SH8, q2, xl32)
                                            a3 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q3, xh32) << SH8, q3, xl32)
                                        else:
                                            a0 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q0, xh32), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q0, xl32), ONES16)
                                            a1 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q1, xh32), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q1, xl32), ONES16)
                                            a2 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q2, xh32), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q2, xl32), ONES16)
                                            a3 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q3, xh32), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q3, xl32), ONES16)
                                        qv = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a0, a1, a2, a3, vis)
                                    elif USE_VNNI_512:
                                        var h0 = Z16; var l0 = Z16
                                        var h1 = Z16; var l1 = Z16
                                        var h2 = Z16; var l2 = Z16
                                        var h3 = Z16; var l3 = Z16
                                        var i = 0
                                        while i < (GROUP_SIZE >> 1):
                                            var boff = g_boff + i
                                            var xeh = xeh_p.unsafe_load[width=64](xm_half + boff)
                                            var xoh = xoh_p.unsafe_load[width=64](xm_half + boff)
                                            var xel = xel_p.unsafe_load[width=64](xm_half + boff)
                                            var xol = xol_p.unsafe_load[width=64](xm_half + boff)
                                            var b0 = wbp.unsafe_load[width=64](wb0 + boff)
                                            var q0e = b0 & MASK0F_64; var q0o = b0 >> SH4_64
                                            h0 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(h0, q0e, xeh), q0o, xoh)
                                            l0 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(l0, q0e, xel), q0o, xol)
                                            var b1 = wbp.unsafe_load[width=64](wb1 + boff)
                                            var q1e = b1 & MASK0F_64; var q1o = b1 >> SH4_64
                                            h1 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(h1, q1e, xeh), q1o, xoh)
                                            l1 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(l1, q1e, xel), q1o, xol)
                                            var b2 = wbp.unsafe_load[width=64](wb2 + boff)
                                            var q2e = b2 & MASK0F_64; var q2o = b2 >> SH4_64
                                            h2 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(h2, q2e, xeh), q2o, xoh)
                                            l2 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(l2, q2e, xel), q2o, xol)
                                            var b3 = wbp.unsafe_load[width=64](wb3 + boff)
                                            var q3e = b3 & MASK0F_64; var q3o = b3 >> SH4_64
                                            h3 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(h3, q3e, xeh), q3o, xoh)
                                            l3 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(l3, q3e, xel), q3o, xol)
                                            i += 64
                                        qv = _dfm_x86_hsum4_i32_512_to_f32[BITS, HAS_BIAS](
                                            (h0 << SH8_16) + l0, (h1 << SH8_16) + l1, (h2 << SH8_16) + l2, (h3 << SH8_16) + l3, vis
                                        )
                                    else:
                                        var a0 = Z8; var a1 = Z8; var a2 = Z8; var a3 = Z8
                                        var i = 0
                                        while i < (GROUP_SIZE >> 1):
                                            var boff = g_boff + i
                                            var xeh = xeh_p.unsafe_load[width=32](xm_half + boff)
                                            var xoh = xoh_p.unsafe_load[width=32](xm_half + boff)
                                            var xel = xel_p.unsafe_load[width=32](xm_half + boff)
                                            var xol = xol_p.unsafe_load[width=32](xm_half + boff)
                                            comptime if HAS_VNNI:
                                                var b0 = wbp.unsafe_load[width=32](wb0 + boff)
                                                var q0e = b0 & MASK0F_32; var q0o = b0 >> SH4_32
                                                var t0 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q0e, xeh), q0o, xoh) << SH8
                                                t0 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(t0, q0e, xel), q0o, xol)
                                                a0 += t0
                                                var b1 = wbp.unsafe_load[width=32](wb1 + boff)
                                                var q1e = b1 & MASK0F_32; var q1o = b1 >> SH4_32
                                                var t1 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q1e, xeh), q1o, xoh) << SH8
                                                t1 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(t1, q1e, xel), q1o, xol)
                                                a1 += t1
                                                var b2 = wbp.unsafe_load[width=32](wb2 + boff)
                                                var q2e = b2 & MASK0F_32; var q2o = b2 >> SH4_32
                                                var t2 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q2e, xeh), q2o, xoh) << SH8
                                                t2 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(t2, q2e, xel), q2o, xol)
                                                a2 += t2
                                                var b3 = wbp.unsafe_load[width=32](wb3 + boff)
                                                var q3e = b3 & MASK0F_32; var q3o = b3 >> SH4_32
                                                var t3 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q3e, xeh), q3o, xoh) << SH8
                                                t3 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(t3, q3e, xel), q3o, xol)
                                                a3 += t3
                                            else:
                                                var b0 = wbp.unsafe_load[width=32](wb0 + boff)
                                                var q0e = b0 & MASK0F_32; var q0o = b0 >> SH4_32
                                                var ph0 = _dfm_x86_pmaddubsw_256(q0e, xeh) + _dfm_x86_pmaddubsw_256(q0o, xoh)
                                                var pl0 = _dfm_x86_pmaddubsw_256(q0e, xel) + _dfm_x86_pmaddubsw_256(q0o, xol)
                                                a0 += (_dfm_x86_pmaddwd_256(ph0, ONES16) << SH8) + _dfm_x86_pmaddwd_256(pl0, ONES16)
                                                var b1 = wbp.unsafe_load[width=32](wb1 + boff)
                                                var q1e = b1 & MASK0F_32; var q1o = b1 >> SH4_32
                                                var ph1 = _dfm_x86_pmaddubsw_256(q1e, xeh) + _dfm_x86_pmaddubsw_256(q1o, xoh)
                                                var pl1 = _dfm_x86_pmaddubsw_256(q1e, xel) + _dfm_x86_pmaddubsw_256(q1o, xol)
                                                a1 += (_dfm_x86_pmaddwd_256(ph1, ONES16) << SH8) + _dfm_x86_pmaddwd_256(pl1, ONES16)
                                                var b2 = wbp.unsafe_load[width=32](wb2 + boff)
                                                var q2e = b2 & MASK0F_32; var q2o = b2 >> SH4_32
                                                var ph2 = _dfm_x86_pmaddubsw_256(q2e, xeh) + _dfm_x86_pmaddubsw_256(q2o, xoh)
                                                var pl2 = _dfm_x86_pmaddubsw_256(q2e, xel) + _dfm_x86_pmaddubsw_256(q2o, xol)
                                                a2 += (_dfm_x86_pmaddwd_256(ph2, ONES16) << SH8) + _dfm_x86_pmaddwd_256(pl2, ONES16)
                                                var b3 = wbp.unsafe_load[width=32](wb3 + boff)
                                                var q3e = b3 & MASK0F_32; var q3o = b3 >> SH4_32
                                                var ph3 = _dfm_x86_pmaddubsw_256(q3e, xeh) + _dfm_x86_pmaddubsw_256(q3o, xoh)
                                                var pl3 = _dfm_x86_pmaddubsw_256(q3e, xel) + _dfm_x86_pmaddubsw_256(q3o, xol)
                                                a3 += (_dfm_x86_pmaddwd_256(ph3, ONES16) << SH8) + _dfm_x86_pmaddwd_256(pl3, ONES16)
                                            i += 32
                                        qv = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a0, a1, a2, a3, vis)
                                    var x_sc = SIMD[DType.float32, 4](xsc_p[unsafe_offset=xm_grp + g])
                                    var scv = SIMD[DType.float32, 4](
                                        Float32(sp[unsafe_offset=g0 + g]),
                                        Float32(sp[unsafe_offset=g1 + g]),
                                        Float32(sp[unsafe_offset=g2 + g]),
                                        Float32(sp[unsafe_offset=g3 + g]),
                                    )
                                    comptime if HAS_BIAS:
                                        var x_sum = SIMD[DType.float32, 4](xs_p[unsafe_offset=xm_grp + g])
                                        var biv = SIMD[DType.float32, 4](
                                            Float32(bp[unsafe_offset=g0 + g]),
                                            Float32(bp[unsafe_offset=g1 + g]),
                                            Float32(bp[unsafe_offset=g2 + g]),
                                            Float32(bp[unsafe_offset=g3 + g]),
                                        )
                                        acc_v += scv * (x_sc * qv) + biv * x_sum
                                    else:
                                        acc_v += scv * (x_sc * qv)
                                var ob = m * no + n
                                comptime if HAS_RES:
                                    op.unsafe_store[width=4](ob, (acc_v + rp.unsafe_load[width=4](ob).cast[DType.float32]()).cast[OT]())
                                else:
                                    op.unsafe_store[width=4](ob, acc_v.cast[OT]())
                        else:
                            var wb0 = n * ki
                            var wb1 = (n + 1) * ki
                            var wb2 = (n + 2) * ki
                            var wb3 = (n + 3) * ki
                            for m in range(mt):
                                var x_base = m * ki
                                var xm_grp = m * ng
                                var acc_v = SIMD[DType.float32, 4](0.0)
                                for g in range(ng):
                                    var g_k = g * GROUP_SIZE
                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var qv: SIMD[DType.float32, 4]
                                    comptime if USE_W8_I16_AVX2:
                                        var a0 = Z8; var a1 = Z8; var a2 = Z8; var a3 = Z8
                                        var i = 0
                                        while i < GROUP_SIZE:
                                            var xv = x16_p.unsafe_load[width=16](x_base + g_k + i)
                                            a0 += _dfm_x86_pmaddwd_256(wbp.unsafe_load[width=16](wb0 + g_k + i).cast[DType.int16](), xv)
                                            a1 += _dfm_x86_pmaddwd_256(wbp.unsafe_load[width=16](wb1 + g_k + i).cast[DType.int16](), xv)
                                            a2 += _dfm_x86_pmaddwd_256(wbp.unsafe_load[width=16](wb2 + g_k + i).cast[DType.int16](), xv)
                                            a3 += _dfm_x86_pmaddwd_256(wbp.unsafe_load[width=16](wb3 + g_k + i).cast[DType.int16](), xv)
                                            i += 16
                                        qv = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a0, a1, a2, a3, vis)
                                    elif USE_VNNI_512:
                                        var h0 = Z16; var l0 = Z16
                                        var h1 = Z16; var l1 = Z16
                                        var h2 = Z16; var l2 = Z16
                                        var h3 = Z16; var l3 = Z16
                                        var i = 0
                                        while i < GROUP_SIZE:
                                            var xh = xeh_p.unsafe_load[width=64](x_base + g_k + i)
                                            var xl = xel_p.unsafe_load[width=64](x_base + g_k + i)
                                            var q0 = wbp.unsafe_load[width=64](wb0 + g_k + i)
                                            h0 = _dfm_x86_vpdpbusd_512(h0, q0, xh); l0 = _dfm_x86_vpdpbusd_512(l0, q0, xl)
                                            var q1 = wbp.unsafe_load[width=64](wb1 + g_k + i)
                                            h1 = _dfm_x86_vpdpbusd_512(h1, q1, xh); l1 = _dfm_x86_vpdpbusd_512(l1, q1, xl)
                                            var q2 = wbp.unsafe_load[width=64](wb2 + g_k + i)
                                            h2 = _dfm_x86_vpdpbusd_512(h2, q2, xh); l2 = _dfm_x86_vpdpbusd_512(l2, q2, xl)
                                            var q3 = wbp.unsafe_load[width=64](wb3 + g_k + i)
                                            h3 = _dfm_x86_vpdpbusd_512(h3, q3, xh); l3 = _dfm_x86_vpdpbusd_512(l3, q3, xl)
                                            i += 64
                                        qv = _dfm_x86_hsum4_i32_512_to_f32[BITS, HAS_BIAS](
                                            (h0 << SH8_16) + l0, (h1 << SH8_16) + l1, (h2 << SH8_16) + l2, (h3 << SH8_16) + l3, vis
                                        )
                                    else:
                                        var h0 = Z8; var l0 = Z8
                                        var h1 = Z8; var l1 = Z8
                                        var h2 = Z8; var l2 = Z8
                                        var h3 = Z8; var l3 = Z8
                                        var i = 0
                                        while i < GROUP_SIZE:
                                            var xh = xeh_p.unsafe_load[width=32](x_base + g_k + i)
                                            var xl = xel_p.unsafe_load[width=32](x_base + g_k + i)
                                            var q0 = wbp.unsafe_load[width=32](wb0 + g_k + i)
                                            h0 = _dfm_x86_vpdpbusd_256(h0, q0, xh); l0 = _dfm_x86_vpdpbusd_256(l0, q0, xl)
                                            var q1 = wbp.unsafe_load[width=32](wb1 + g_k + i)
                                            h1 = _dfm_x86_vpdpbusd_256(h1, q1, xh); l1 = _dfm_x86_vpdpbusd_256(l1, q1, xl)
                                            var q2 = wbp.unsafe_load[width=32](wb2 + g_k + i)
                                            h2 = _dfm_x86_vpdpbusd_256(h2, q2, xh); l2 = _dfm_x86_vpdpbusd_256(l2, q2, xl)
                                            var q3 = wbp.unsafe_load[width=32](wb3 + g_k + i)
                                            h3 = _dfm_x86_vpdpbusd_256(h3, q3, xh); l3 = _dfm_x86_vpdpbusd_256(l3, q3, xl)
                                            i += 32
                                        qv = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](
                                            (h0 << SH8) + l0, (h1 << SH8) + l1, (h2 << SH8) + l2, (h3 << SH8) + l3, vis
                                        )
                                    var x_sc = SIMD[DType.float32, 4](xsc_p[unsafe_offset=xm_grp + g])
                                    var scv = SIMD[DType.float32, 4](
                                        Float32(sp[unsafe_offset=g0 + g]),
                                        Float32(sp[unsafe_offset=g1 + g]),
                                        Float32(sp[unsafe_offset=g2 + g]),
                                        Float32(sp[unsafe_offset=g3 + g]),
                                    )
                                    comptime if HAS_BIAS:
                                        var x_sum = SIMD[DType.float32, 4](xs_p[unsafe_offset=xm_grp + g])
                                        var biv = SIMD[DType.float32, 4](
                                            Float32(bp[unsafe_offset=g0 + g]),
                                            Float32(bp[unsafe_offset=g1 + g]),
                                            Float32(bp[unsafe_offset=g2 + g]),
                                            Float32(bp[unsafe_offset=g3 + g]),
                                        )
                                        acc_v += scv * (x_sc * qv) + biv * x_sum
                                    else:
                                        acc_v += scv * (x_sc * qv)
                                var ob = m * no + n
                                comptime if HAS_RES:
                                    op.unsafe_store[width=4](ob, (acc_v + rp.unsafe_load[width=4](ob).cast[DType.float32]()).cast[OT]())
                                else:
                                    op.unsafe_store[width=4](ob, acc_v.cast[OT]())
                        n += 4

                    while n < ne:
                        var w_g_base = n * ng
                        comptime if BITS == 4:
                            var w_b_base = n * hk
                            for m in range(mt):
                                var xm_half = m * hk
                                var xm_grp = m * ng
                                var acc = Float32(0.0)
                                for g in range(ng):
                                    var g_boff = g * (GROUP_SIZE >> 1)
                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var qv: Float32
                                    comptime if GROUP_SIZE == 32:
                                        var xh32 = xeh_p.unsafe_load[width=16](xm_half + g_boff).join(xoh_p.unsafe_load[width=16](xm_half + g_boff))
                                        var xl32 = xel_p.unsafe_load[width=16](xm_half + g_boff).join(xol_p.unsafe_load[width=16](xm_half + g_boff))
                                        var b = wbp.unsafe_load[width=16](w_b_base + g_boff)
                                        var q = (b & MASK0F_16).join(b >> SH4_16)
                                        var a: SIMD[DType.int32, 8]
                                        comptime if HAS_VNNI:
                                            a = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q, xh32) << SH8, q, xl32)
                                        else:
                                            a = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q, xh32), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q, xl32), ONES16)
                                        qv = _dfm_x86_hsum1_i32_to_f32[BITS, HAS_BIAS](a, vis)
                                    elif USE_VNNI_512:
                                        var h = Z16; var l = Z16
                                        var i = 0
                                        while i < (GROUP_SIZE >> 1):
                                            var boff = g_boff + i
                                            var b = wbp.unsafe_load[width=64](w_b_base + boff)
                                            var qe = b & MASK0F_64; var qo = b >> SH4_64
                                            h = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(h, qe, xeh_p.unsafe_load[width=64](xm_half + boff)), qo, xoh_p.unsafe_load[width=64](xm_half + boff))
                                            l = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(l, qe, xel_p.unsafe_load[width=64](xm_half + boff)), qo, xol_p.unsafe_load[width=64](xm_half + boff))
                                            i += 64
                                        var a16 = (h << SH8_16) + l
                                        qv = _dfm_x86_hsum1_i32_to_f32[BITS, HAS_BIAS](a16.slice[8, offset=0]() + a16.slice[8, offset=8](), vis)
                                    else:
                                        var a = Z8
                                        var i = 0
                                        while i < (GROUP_SIZE >> 1):
                                            var boff = g_boff + i
                                            var xeh = xeh_p.unsafe_load[width=32](xm_half + boff)
                                            var xoh = xoh_p.unsafe_load[width=32](xm_half + boff)
                                            var xel = xel_p.unsafe_load[width=32](xm_half + boff)
                                            var xol = xol_p.unsafe_load[width=32](xm_half + boff)
                                            var b = wbp.unsafe_load[width=32](w_b_base + boff)
                                            var qe = b & MASK0F_32; var qo = b >> SH4_32
                                            comptime if HAS_VNNI:
                                                var t = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, qe, xeh), qo, xoh) << SH8
                                                a += _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(t, qe, xel), qo, xol)
                                            else:
                                                var ph = _dfm_x86_pmaddubsw_256(qe, xeh) + _dfm_x86_pmaddubsw_256(qo, xoh)
                                                var pl = _dfm_x86_pmaddubsw_256(qe, xel) + _dfm_x86_pmaddubsw_256(qo, xol)
                                                a += (_dfm_x86_pmaddwd_256(ph, ONES16) << SH8) + _dfm_x86_pmaddwd_256(pl, ONES16)
                                            i += 32
                                        qv = _dfm_x86_hsum1_i32_to_f32[BITS, HAS_BIAS](a, vis)
                                    var x_sc = xsc_p[unsafe_offset=xm_grp + g]
                                    var sc = Float32(sp[unsafe_offset=w_g_base + g])
                                    comptime if HAS_BIAS:
                                        acc += sc * (x_sc * qv) + Float32(bp[unsafe_offset=w_g_base + g]) * xs_p[unsafe_offset=xm_grp + g]
                                    else:
                                        acc += sc * (x_sc * qv)
                                var ob = m * no + n
                                comptime if HAS_RES:
                                    op[unsafe_offset=ob] = Scalar[OT](acc + Float32(rp[unsafe_offset=ob]))
                                else:
                                    op[unsafe_offset=ob] = Scalar[OT](acc)
                        else:
                            var w_b_base = n * ki
                            for m in range(mt):
                                var x_base = m * ki
                                var xm_grp = m * ng
                                var acc = Float32(0.0)
                                for g in range(ng):
                                    var g_k = g * GROUP_SIZE
                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var qv: Float32
                                    comptime if USE_W8_I16_AVX2:
                                        var a = Z8
                                        var i = 0
                                        while i < GROUP_SIZE:
                                            a += _dfm_x86_pmaddwd_256(
                                                wbp.unsafe_load[width=16](w_b_base + g_k + i).cast[DType.int16](),
                                                x16_p.unsafe_load[width=16](x_base + g_k + i),
                                            )
                                            i += 16
                                        qv = _dfm_x86_hsum1_i32_to_f32[BITS, HAS_BIAS](a, vis)
                                    elif USE_VNNI_512:
                                        var h = Z16; var l = Z16
                                        var i = 0
                                        while i < GROUP_SIZE:
                                            var q = wbp.unsafe_load[width=64](w_b_base + g_k + i)
                                            h = _dfm_x86_vpdpbusd_512(h, q, xeh_p.unsafe_load[width=64](x_base + g_k + i))
                                            l = _dfm_x86_vpdpbusd_512(l, q, xel_p.unsafe_load[width=64](x_base + g_k + i))
                                            i += 64
                                        var a16 = (h << SH8_16) + l
                                        qv = _dfm_x86_hsum1_i32_to_f32[BITS, HAS_BIAS](a16.slice[8, offset=0]() + a16.slice[8, offset=8](), vis)
                                    else:
                                        var h = Z8; var l = Z8
                                        var i = 0
                                        while i < GROUP_SIZE:
                                            var q = wbp.unsafe_load[width=32](w_b_base + g_k + i)
                                            h = _dfm_x86_vpdpbusd_256(h, q, xeh_p.unsafe_load[width=32](x_base + g_k + i))
                                            l = _dfm_x86_vpdpbusd_256(l, q, xel_p.unsafe_load[width=32](x_base + g_k + i))
                                            i += 32
                                        qv = _dfm_x86_hsum1_i32_to_f32[BITS, HAS_BIAS]((h << SH8) + l, vis)
                                    var x_sc = xsc_p[unsafe_offset=xm_grp + g]
                                    var sc = Float32(sp[unsafe_offset=w_g_base + g])
                                    comptime if HAS_BIAS:
                                        acc += sc * (x_sc * qv) + Float32(bp[unsafe_offset=w_g_base + g]) * xs_p[unsafe_offset=xm_grp + g]
                                    else:
                                        acc += sc * (x_sc * qv)
                                var ob = m * no + n
                                comptime if HAS_RES:
                                    op[unsafe_offset=ob] = Scalar[OT](acc + Float32(rp[unsafe_offset=ob]))
                                else:
                                    op[unsafe_offset=ob] = Scalar[OT](acc)
                        n += 1

                if n_out >= 16 and nw > 1:
                    var chunk_rows = max(16, (((n_out // (nw * 4)) + 3) // 4) * 4)
                    _dfm_cpu_par_range(par_fn, par_ctx, n_out, chunk_rows, min(nw, max(1, (n_out + chunk_rows - 1) // chunk_rows)), _decode_q16_x86_cb, da_p)
                else:
                    _decode_q16_x86_cb(0, Int64(n_out), da_p)
                _ = heap_q^
                _ = heap_xs^
                _ = heap_vis^
                return True
            else:
                return False
        else:
            return False

    @no_inline
    def _dfm_cpu_qmm_q16_prefill[
        XT: DType,
        ST: DType,
        OT: DType,
        BITS: Int,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_RES: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        wb_ptr: Pointer[UInt8, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        res_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        m_total: Int,
        n_out: Int,
        k_in: Int,
        num_groups: Int,
        nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ) -> Bool:
        comptime if CompilationTarget.has_neon():
            comptime if CompilationTarget._has_feature["dotprod"]() and (XT == DType.float16 or XT == DType.bfloat16) and (OT == DType.float16 or OT == DType.bfloat16) and (BITS == 4 or BITS == 8) and GROUP_SIZE >= 32 and (GROUP_SIZE % 32) == 0 and GROUP_SIZE <= 256:
                comptime Q16_MAX = Float32(32639.0)
                comptime Q16_LO = SIMD[DType.int32, 8](-32639)
                comptime Q16_HI = SIMD[DType.int32, 8](32639)
                comptime Q16_HALF = SIMD[DType.int32, 8](128)
                comptime Q16_SH = SIMD[DType.int32, 8](8)
                comptime DR_LIMIT = Float32(64.0) if (XT == DType.float16 or OT == DType.float16) else Float32(256.0)
                comptime NEED_VIS = (BITS == 4 and not HAS_BIAS) or (BITS == 8 and HAS_BIAS)

                # Upfront per-group scale/sum and finiteness validation before writing any output
                # (guarantees exact fallback safety even when HAS_RES aliases out_ptr in-place).
                var total_grp = m_total * num_groups
                var xsc_buf = _DfmCpuBuf[Float32](total_grp, False)
                var xsum_buf = _DfmCpuBuf[Float32](total_grp, False)
                var xinv_buf = _DfmCpuBuf[Float32](total_grp, False)
                if xsc_buf.addr == 0 or xsum_buf.addr == 0 or xinv_buf.addr == 0:
                    return False
                var xsc_all = xsc_buf.ptr()
                var xsum_all = xsum_buf.ptr()
                var xinv_all = xinv_buf.ptr()

                for m in range(m_total):
                    var x_base = m * k_in
                    var xm_grp = m * num_groups
                    for g in range(num_groups):
                        var g_k = g * GROUP_SIZE
                        var amax_v = SIMD[DType.float32, 8](0.0)
                        var xsum_v = SIMD[DType.float32, 8](0.0)
                        var asum_v = SIMD[DType.float32, 8](0.0)
                        var i = 0
                        while i < GROUP_SIZE:
                            var xv = x_ptr.unsafe_load[width=8](x_base + g_k + i).cast[DType.float32]()
                            xsum_v += xv
                            var axv = abs(xv)
                            asum_v += axv
                            amax_v = max(amax_v, axv)
                            i += 8
                        var amax = amax_v.reduce_max()
                        var x_sum = xsum_v.reduce_add()
                        var sum_abs = asum_v.reduce_add()
                        var sum_other = sum_abs - amax
                        var dr_bad = sum_other > Float32(0.0) and Float32(GROUP_SIZE - 1) * amax > DR_LIMIT * sum_other
                        if not dr_bad and amax > Float32(0.0):
                            var qtr_amax = Float32(0.25) * amax
                            var tiny_thresh = amax * Float32(6.103515625e-5)
                            var small_v = SIMD[DType.float32, 8](0.0)
                            var cnt_v = SIMD[DType.float32, 8](0.0)
                            var tiny_any = False
                            var si = 0
                            while si < GROUP_SIZE:
                                var axv = abs(x_ptr.unsafe_load[width=8](x_base + g_k + si).cast[DType.float32]())
                                var pos = axv.gt(SIMD[DType.float32, 8](0.0))
                                var is_sm = pos & axv.lt(qtr_amax)
                                small_v += is_sm.select(axv, SIMD[DType.float32, 8](0.0))
                                cnt_v += is_sm.select(SIMD[DType.float32, 8](1.0), SIMD[DType.float32, 8](0.0))
                                if (pos & axv.lt(tiny_thresh)).reduce_or():
                                    tiny_any = True
                                si += 8
                            var sum_small = small_v.reduce_add()
                            var cnt_small = cnt_v.reduce_add()
                            if tiny_any or (cnt_small > Float32(0.0) and cnt_small * amax > DR_LIMIT * sum_small):
                                dr_bad = True
                        if (
                            not (x_sum == x_sum)
                            or not (amax == amax)
                            or not (sum_abs == sum_abs)
                            or amax > Float32(32768.0)
                            or (amax > Float32(0.0) and amax < Float32(1.0e-30))
                            or dr_bad
                        ):
                            _ = xsc_buf^
                            _ = xsum_buf^
                            _ = xinv_buf^
                            return False
                        xsc_all[unsafe_offset=xm_grp + g] = amax / Q16_MAX if amax > Float32(0.0) else Float32(0.0)
                        xinv_all[unsafe_offset=xm_grp + g] = Q16_MAX / amax if amax > Float32(0.0) else Float32(0.0)
                        xsum_all[unsafe_offset=xm_grp + g] = x_sum

                var m_blk = min(m_total, 64)
                var vis_buf = _DfmCpuBuf[Int32]()
                var vis_blk = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(xsc_all))
                comptime if NEED_VIS:
                    vis_buf = _DfmCpuBuf[Int32](m_blk * num_groups, False)
                    if vis_buf.addr == 0:
                        return False
                    vis_blk = vis_buf.ptr()

                comptime if CompilationTarget._has_feature["i8mm"]():
                    var m_pairs_max = (m_blk + 1) >> 1
                    var xp_len = m_pairs_max * num_groups * (GROUP_SIZE * 2)
                    var xp_hi_buf = _DfmCpuBuf[Int8](xp_len, True)
                    var xp_lo_buf = _DfmCpuBuf[Int8](xp_len, True)
                    if xp_hi_buf.addr == 0 or xp_lo_buf.addr == 0:
                        return False
                    var xp_hi_p = xp_hi_buf.ptr()
                    var xp_lo_p = xp_lo_buf.ptr()
                    var n_panels8 = n_out >> 3
                    var has_n4 = (n_out & 4) != 0
                    var total_panels = n_panels8 + (1 if has_n4 else 0)
                    var p_step = 2 if total_panels >= nw * 4 else 1

                    var pa = stack_allocation[16, Int64]()
                    pa[unsafe_offset=0] = Int64(Int(xp_hi_p))
                    pa[unsafe_offset=1] = Int64(Int(xp_lo_p))
                    pa[unsafe_offset=2] = Int64(Int(xsc_all))
                    pa[unsafe_offset=3] = Int64(Int(xsum_all))
                    pa[unsafe_offset=4] = Int64(Int(wb_ptr))
                    pa[unsafe_offset=5] = Int64(Int(s_ptr))
                    pa[unsafe_offset=6] = Int64(Int(b_ptr))
                    pa[unsafe_offset=7] = Int64(Int(res_ptr))
                    pa[unsafe_offset=8] = Int64(Int(out_ptr))
                    pa[unsafe_offset=11] = Int64(n_out)
                    pa[unsafe_offset=12] = Int64(k_in)
                    pa[unsafe_offset=13] = Int64(num_groups)
                    pa[unsafe_offset=14] = Int64(n_panels8)
                    pa[unsafe_offset=15] = Int64(Int(vis_blk))
                    var pa_p = pa.unsafe_origin_cast[MutAnyOrigin]()

                    def _prefill_smmla_cb(ps64: Int64, pe64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                        comptime SMMLA_CH = GROUP_SIZE >> 3
                        comptime PAIR_BYTES = GROUP_SIZE * 2
                        var xph = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                        var xpl = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                        var xsc_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
                        var xs_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
                        var wbp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=4]))
                        var sp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=5]))
                        var bp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=6]))
                        var rp = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=7]))
                        var op = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=8]))
                        var mb = Int(ua[unsafe_offset=9])
                        var mc = Int(ua[unsafe_offset=10])
                        var no = Int(ua[unsafe_offset=11])
                        var ki = Int(ua[unsafe_offset=12])
                        var ng = Int(ua[unsafe_offset=13])
                        var np8 = Int(ua[unsafe_offset=14])
                        var vis_p = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=15]))
                        var wb_stride = (ki >> 1) if BITS == 4 else ki
                        var acc = stack_allocation[64 * 8, Float32]()
                        var wp = stack_allocation[4 * PAIR_BYTES, Int8]().unsafe_origin_cast[MutAnyOrigin]()

                        for np in range(Int(ps64), Int(pe64)):
                            if np < np8:
                                var n = np << 3
                                for idx in range(mc * 8):
                                    acc[unsafe_offset=idx] = Float32(0.0)
                                for g in range(ng):
                                    var g_off = g * (GROUP_SIZE >> 1) if BITS == 4 else g * GROUP_SIZE
                                    var scv0 = SIMD[DType.float32, 4](
                                        Float32(sp[unsafe_offset=(n + 0) * ng + g]),
                                        Float32(sp[unsafe_offset=(n + 1) * ng + g]),
                                        Float32(sp[unsafe_offset=(n + 2) * ng + g]),
                                        Float32(sp[unsafe_offset=(n + 3) * ng + g]),
                                    )
                                    var scv1 = SIMD[DType.float32, 4](
                                        Float32(sp[unsafe_offset=(n + 4) * ng + g]),
                                        Float32(sp[unsafe_offset=(n + 5) * ng + g]),
                                        Float32(sp[unsafe_offset=(n + 6) * ng + g]),
                                        Float32(sp[unsafe_offset=(n + 7) * ng + g]),
                                    )
                                    var biv0 = SIMD[DType.float32, 4](0.0)
                                    var biv1 = SIMD[DType.float32, 4](0.0)
                                    comptime if HAS_BIAS:
                                        biv0 = SIMD[DType.float32, 4](
                                            Float32(bp[unsafe_offset=(n + 0) * ng + g]),
                                            Float32(bp[unsafe_offset=(n + 1) * ng + g]),
                                            Float32(bp[unsafe_offset=(n + 2) * ng + g]),
                                            Float32(bp[unsafe_offset=(n + 3) * ng + g]),
                                        )
                                        biv1 = SIMD[DType.float32, 4](
                                            Float32(bp[unsafe_offset=(n + 4) * ng + g]),
                                            Float32(bp[unsafe_offset=(n + 5) * ng + g]),
                                            Float32(bp[unsafe_offset=(n + 6) * ng + g]),
                                            Float32(bp[unsafe_offset=(n + 7) * ng + g]),
                                        )

                                    _dfm_qmm_pack_smmla_pair[BITS, GROUP_SIZE](wbp, n + 0, n + 1, wb_stride, g_off, wp, 0)
                                    _dfm_qmm_pack_smmla_pair[BITS, GROUP_SIZE](wbp, n + 2, n + 3, wb_stride, g_off, wp, PAIR_BYTES)
                                    _dfm_qmm_pack_smmla_pair[BITS, GROUP_SIZE](wbp, n + 4, n + 5, wb_stride, g_off, wp, 2 * PAIR_BYTES)
                                    _dfm_qmm_pack_smmla_pair[BITS, GROUP_SIZE](wbp, n + 6, n + 7, wb_stride, g_off, wp, 3 * PAIR_BYTES)

                                    var m = 0
                                    while m + 4 <= mc:
                                        var mp0 = ((m >> 1) * ng + g) * PAIR_BYTES
                                        var mp1 = (((m >> 1) + 1) * ng + g) * PAIR_BYTES
                                        var h00 = SIMD[DType.int32, 4](0); var h01 = SIMD[DType.int32, 4](0)
                                        var h02 = SIMD[DType.int32, 4](0); var h03 = SIMD[DType.int32, 4](0)
                                        var h10 = SIMD[DType.int32, 4](0); var h11 = SIMD[DType.int32, 4](0)
                                        var h12 = SIMD[DType.int32, 4](0); var h13 = SIMD[DType.int32, 4](0)
                                        var l00 = SIMD[DType.int32, 4](0); var l01 = SIMD[DType.int32, 4](0)
                                        var l02 = SIMD[DType.int32, 4](0); var l03 = SIMD[DType.int32, 4](0)
                                        var l10 = SIMD[DType.int32, 4](0); var l11 = SIMD[DType.int32, 4](0)
                                        var l12 = SIMD[DType.int32, 4](0); var l13 = SIMD[DType.int32, 4](0)
                                        for ch in range(SMMLA_CH):
                                            var off = ch << 4
                                            var b0 = wp.unsafe_load[width=16](off)
                                            var b1 = wp.unsafe_load[width=16](PAIR_BYTES + off)
                                            var b2 = wp.unsafe_load[width=16](2 * PAIR_BYTES + off)
                                            var b3 = wp.unsafe_load[width=16](3 * PAIR_BYTES + off)
                                            var ah0 = xph.unsafe_load[width=16](mp0 + off)
                                            var ah1 = xph.unsafe_load[width=16](mp1 + off)
                                            h00 = _dfm_arm64_smmla(h00, ah0, b0); h01 = _dfm_arm64_smmla(h01, ah0, b1)
                                            h02 = _dfm_arm64_smmla(h02, ah0, b2); h03 = _dfm_arm64_smmla(h03, ah0, b3)
                                            h10 = _dfm_arm64_smmla(h10, ah1, b0); h11 = _dfm_arm64_smmla(h11, ah1, b1)
                                            h12 = _dfm_arm64_smmla(h12, ah1, b2); h13 = _dfm_arm64_smmla(h13, ah1, b3)
                                            var al0 = xpl.unsafe_load[width=16](mp0 + off)
                                            var al1 = xpl.unsafe_load[width=16](mp1 + off)
                                            l00 = _dfm_arm64_smmla(l00, al0, b0); l01 = _dfm_arm64_smmla(l01, al0, b1)
                                            l02 = _dfm_arm64_smmla(l02, al0, b2); l03 = _dfm_arm64_smmla(l03, al0, b3)
                                            l10 = _dfm_arm64_smmla(l10, al1, b0); l11 = _dfm_arm64_smmla(l11, al1, b1)
                                            l12 = _dfm_arm64_smmla(l12, al1, b2); l13 = _dfm_arm64_smmla(l13, al1, b3)
                                        var vs0 = SIMD[DType.int32, 4](0)
                                        var vs1 = SIMD[DType.int32, 4](0)
                                        comptime if NEED_VIS:
                                            var v0 = vis_p[unsafe_offset=(m + 0) * ng + g]
                                            var v1 = vis_p[unsafe_offset=(m + 1) * ng + g]
                                            var v2 = vis_p[unsafe_offset=(m + 2) * ng + g]
                                            var v3 = vis_p[unsafe_offset=(m + 3) * ng + g]
                                            vs0 = SIMD[DType.int32, 4](v0, v0, v1, v1)
                                            vs1 = SIMD[DType.int32, 4](v2, v2, v3, v3)
                                        var c00 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h00, l00, vs0)
                                        var c01 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h01, l01, vs0)
                                        var c02 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h02, l02, vs0)
                                        var c03 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h03, l03, vs0)
                                        var c10 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h10, l10, vs1)
                                        var c11 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h11, l11, vs1)
                                        var c12 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h12, l12, vs1)
                                        var c13 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h13, l13, vs1)
                                        var xs0 = xsc_p[unsafe_offset=(mb + m + 0) * ng + g]
                                        var xs1 = xsc_p[unsafe_offset=(mb + m + 1) * ng + g]
                                        var xs2 = xsc_p[unsafe_offset=(mb + m + 2) * ng + g]
                                        var xs3 = xsc_p[unsafe_offset=(mb + m + 3) * ng + g]
                                        comptime if HAS_BIAS:
                                            var xm0 = xs_p[unsafe_offset=(mb + m + 0) * ng + g]
                                            var xm1 = xs_p[unsafe_offset=(mb + m + 1) * ng + g]
                                            var xm2 = xs_p[unsafe_offset=(mb + m + 2) * ng + g]
                                            var xm3 = xs_p[unsafe_offset=(mb + m + 3) * ng + g]
                                            acc.unsafe_store[width=4]((m + 0) * 8 + 0, acc.unsafe_load[width=4]((m + 0) * 8 + 0) + scv0 * (xs0 * SIMD[DType.float32, 4](c00[0], c00[1], c01[0], c01[1])) + biv0 * xm0)
                                            acc.unsafe_store[width=4]((m + 0) * 8 + 4, acc.unsafe_load[width=4]((m + 0) * 8 + 4) + scv1 * (xs0 * SIMD[DType.float32, 4](c02[0], c02[1], c03[0], c03[1])) + biv1 * xm0)
                                            acc.unsafe_store[width=4]((m + 1) * 8 + 0, acc.unsafe_load[width=4]((m + 1) * 8 + 0) + scv0 * (xs1 * SIMD[DType.float32, 4](c00[2], c00[3], c01[2], c01[3])) + biv0 * xm1)
                                            acc.unsafe_store[width=4]((m + 1) * 8 + 4, acc.unsafe_load[width=4]((m + 1) * 8 + 4) + scv1 * (xs1 * SIMD[DType.float32, 4](c02[2], c02[3], c03[2], c03[3])) + biv1 * xm1)
                                            acc.unsafe_store[width=4]((m + 2) * 8 + 0, acc.unsafe_load[width=4]((m + 2) * 8 + 0) + scv0 * (xs2 * SIMD[DType.float32, 4](c10[0], c10[1], c11[0], c11[1])) + biv0 * xm2)
                                            acc.unsafe_store[width=4]((m + 2) * 8 + 4, acc.unsafe_load[width=4]((m + 2) * 8 + 4) + scv1 * (xs2 * SIMD[DType.float32, 4](c12[0], c12[1], c13[0], c13[1])) + biv1 * xm2)
                                            acc.unsafe_store[width=4]((m + 3) * 8 + 0, acc.unsafe_load[width=4]((m + 3) * 8 + 0) + scv0 * (xs3 * SIMD[DType.float32, 4](c10[2], c10[3], c11[2], c11[3])) + biv0 * xm3)
                                            acc.unsafe_store[width=4]((m + 3) * 8 + 4, acc.unsafe_load[width=4]((m + 3) * 8 + 4) + scv1 * (xs3 * SIMD[DType.float32, 4](c12[2], c12[3], c13[2], c13[3])) + biv1 * xm3)
                                        else:
                                            acc.unsafe_store[width=4]((m + 0) * 8 + 0, acc.unsafe_load[width=4]((m + 0) * 8 + 0) + scv0 * (xs0 * SIMD[DType.float32, 4](c00[0], c00[1], c01[0], c01[1])))
                                            acc.unsafe_store[width=4]((m + 0) * 8 + 4, acc.unsafe_load[width=4]((m + 0) * 8 + 4) + scv1 * (xs0 * SIMD[DType.float32, 4](c02[0], c02[1], c03[0], c03[1])))
                                            acc.unsafe_store[width=4]((m + 1) * 8 + 0, acc.unsafe_load[width=4]((m + 1) * 8 + 0) + scv0 * (xs1 * SIMD[DType.float32, 4](c00[2], c00[3], c01[2], c01[3])))
                                            acc.unsafe_store[width=4]((m + 1) * 8 + 4, acc.unsafe_load[width=4]((m + 1) * 8 + 4) + scv1 * (xs1 * SIMD[DType.float32, 4](c02[2], c02[3], c03[2], c03[3])))
                                            acc.unsafe_store[width=4]((m + 2) * 8 + 0, acc.unsafe_load[width=4]((m + 2) * 8 + 0) + scv0 * (xs2 * SIMD[DType.float32, 4](c10[0], c10[1], c11[0], c11[1])))
                                            acc.unsafe_store[width=4]((m + 2) * 8 + 4, acc.unsafe_load[width=4]((m + 2) * 8 + 4) + scv1 * (xs2 * SIMD[DType.float32, 4](c12[0], c12[1], c13[0], c13[1])))
                                            acc.unsafe_store[width=4]((m + 3) * 8 + 0, acc.unsafe_load[width=4]((m + 3) * 8 + 0) + scv0 * (xs3 * SIMD[DType.float32, 4](c10[2], c10[3], c11[2], c11[3])))
                                            acc.unsafe_store[width=4]((m + 3) * 8 + 4, acc.unsafe_load[width=4]((m + 3) * 8 + 4) + scv1 * (xs3 * SIMD[DType.float32, 4](c12[2], c12[3], c13[2], c13[3])))
                                        m += 4
                                    while m < mc:
                                        var mp0 = ((m >> 1) * ng + g) * PAIR_BYTES
                                        var h00 = SIMD[DType.int32, 4](0); var h01 = SIMD[DType.int32, 4](0)
                                        var h02 = SIMD[DType.int32, 4](0); var h03 = SIMD[DType.int32, 4](0)
                                        var l00 = SIMD[DType.int32, 4](0); var l01 = SIMD[DType.int32, 4](0)
                                        var l02 = SIMD[DType.int32, 4](0); var l03 = SIMD[DType.int32, 4](0)
                                        for ch in range(SMMLA_CH):
                                            var off = ch << 4
                                            var b0 = wp.unsafe_load[width=16](off)
                                            var b1 = wp.unsafe_load[width=16](PAIR_BYTES + off)
                                            var b2 = wp.unsafe_load[width=16](2 * PAIR_BYTES + off)
                                            var b3 = wp.unsafe_load[width=16](3 * PAIR_BYTES + off)
                                            var ah0 = xph.unsafe_load[width=16](mp0 + off)
                                            h00 = _dfm_arm64_smmla(h00, ah0, b0); h01 = _dfm_arm64_smmla(h01, ah0, b1)
                                            h02 = _dfm_arm64_smmla(h02, ah0, b2); h03 = _dfm_arm64_smmla(h03, ah0, b3)
                                            var al0 = xpl.unsafe_load[width=16](mp0 + off)
                                            l00 = _dfm_arm64_smmla(l00, al0, b0); l01 = _dfm_arm64_smmla(l01, al0, b1)
                                            l02 = _dfm_arm64_smmla(l02, al0, b2); l03 = _dfm_arm64_smmla(l03, al0, b3)
                                        var vs0 = SIMD[DType.int32, 4](0)
                                        comptime if NEED_VIS:
                                            var v0 = vis_p[unsafe_offset=m * ng + g]
                                            var v1 = vis_p[unsafe_offset=(m + 1) * ng + g] if (m + 1 < mc) else Int32(0)
                                            vs0 = SIMD[DType.int32, 4](v0, v0, v1, v1)
                                        var c00 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h00, l00, vs0)
                                        var c01 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h01, l01, vs0)
                                        var c02 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h02, l02, vs0)
                                        var c03 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h03, l03, vs0)
                                        var xs0 = xsc_p[unsafe_offset=(mb + m) * ng + g]
                                        comptime if HAS_BIAS:
                                            var xm0 = xs_p[unsafe_offset=(mb + m) * ng + g]
                                            acc.unsafe_store[width=4](m * 8 + 0, acc.unsafe_load[width=4](m * 8 + 0) + scv0 * (xs0 * SIMD[DType.float32, 4](c00[0], c00[1], c01[0], c01[1])) + biv0 * xm0)
                                            acc.unsafe_store[width=4](m * 8 + 4, acc.unsafe_load[width=4](m * 8 + 4) + scv1 * (xs0 * SIMD[DType.float32, 4](c02[0], c02[1], c03[0], c03[1])) + biv1 * xm0)
                                            if m + 1 < mc:
                                                var xs1 = xsc_p[unsafe_offset=(mb + m + 1) * ng + g]
                                                var xm1 = xs_p[unsafe_offset=(mb + m + 1) * ng + g]
                                                acc.unsafe_store[width=4]((m + 1) * 8 + 0, acc.unsafe_load[width=4]((m + 1) * 8 + 0) + scv0 * (xs1 * SIMD[DType.float32, 4](c00[2], c00[3], c01[2], c01[3])) + biv0 * xm1)
                                                acc.unsafe_store[width=4]((m + 1) * 8 + 4, acc.unsafe_load[width=4]((m + 1) * 8 + 4) + scv1 * (xs1 * SIMD[DType.float32, 4](c02[2], c02[3], c03[2], c03[3])) + biv1 * xm1)
                                        else:
                                            acc.unsafe_store[width=4](m * 8 + 0, acc.unsafe_load[width=4](m * 8 + 0) + scv0 * (xs0 * SIMD[DType.float32, 4](c00[0], c00[1], c01[0], c01[1])))
                                            acc.unsafe_store[width=4](m * 8 + 4, acc.unsafe_load[width=4](m * 8 + 4) + scv1 * (xs0 * SIMD[DType.float32, 4](c02[0], c02[1], c03[0], c03[1])))
                                            if m + 1 < mc:
                                                var xs1 = xsc_p[unsafe_offset=(mb + m + 1) * ng + g]
                                                acc.unsafe_store[width=4]((m + 1) * 8 + 0, acc.unsafe_load[width=4]((m + 1) * 8 + 0) + scv0 * (xs1 * SIMD[DType.float32, 4](c00[2], c00[3], c01[2], c01[3])))
                                                acc.unsafe_store[width=4]((m + 1) * 8 + 4, acc.unsafe_load[width=4]((m + 1) * 8 + 4) + scv1 * (xs1 * SIMD[DType.float32, 4](c02[2], c02[3], c03[2], c03[3])))
                                        m += 2

                                for m in range(mc):
                                    var ob = (mb + m) * no + n
                                    comptime if HAS_RES:
                                        op.unsafe_store[width=8](ob, (acc.unsafe_load[width=8](m * 8) + rp.unsafe_load[width=8](ob).cast[DType.float32]()).cast[OT]())
                                    else:
                                        op.unsafe_store[width=8](ob, acc.unsafe_load[width=8](m * 8).cast[OT]())
                            else:
                                var n = np8 << 3
                                for idx in range(mc * 4):
                                    acc[unsafe_offset=idx] = Float32(0.0)
                                for g in range(ng):
                                    var g_off = g * (GROUP_SIZE >> 1) if BITS == 4 else g * GROUP_SIZE
                                    var scv0 = SIMD[DType.float32, 4](
                                        Float32(sp[unsafe_offset=(n + 0) * ng + g]),
                                        Float32(sp[unsafe_offset=(n + 1) * ng + g]),
                                        Float32(sp[unsafe_offset=(n + 2) * ng + g]),
                                        Float32(sp[unsafe_offset=(n + 3) * ng + g]),
                                    )
                                    var biv0 = SIMD[DType.float32, 4](0.0)
                                    comptime if HAS_BIAS:
                                        biv0 = SIMD[DType.float32, 4](
                                            Float32(bp[unsafe_offset=(n + 0) * ng + g]),
                                            Float32(bp[unsafe_offset=(n + 1) * ng + g]),
                                            Float32(bp[unsafe_offset=(n + 2) * ng + g]),
                                            Float32(bp[unsafe_offset=(n + 3) * ng + g]),
                                        )
                                    _dfm_qmm_pack_smmla_pair[BITS, GROUP_SIZE](wbp, n + 0, n + 1, wb_stride, g_off, wp, 0)
                                    _dfm_qmm_pack_smmla_pair[BITS, GROUP_SIZE](wbp, n + 2, n + 3, wb_stride, g_off, wp, PAIR_BYTES)
                                    var m = 0
                                    while m + 4 <= mc:
                                        var mp0 = ((m >> 1) * ng + g) * PAIR_BYTES
                                        var mp1 = (((m >> 1) + 1) * ng + g) * PAIR_BYTES
                                        var h00 = SIMD[DType.int32, 4](0); var h01 = SIMD[DType.int32, 4](0)
                                        var h10 = SIMD[DType.int32, 4](0); var h11 = SIMD[DType.int32, 4](0)
                                        var l00 = SIMD[DType.int32, 4](0); var l01 = SIMD[DType.int32, 4](0)
                                        var l10 = SIMD[DType.int32, 4](0); var l11 = SIMD[DType.int32, 4](0)
                                        for ch in range(SMMLA_CH):
                                            var off = ch << 4
                                            var b0 = wp.unsafe_load[width=16](off)
                                            var b1 = wp.unsafe_load[width=16](PAIR_BYTES + off)
                                            var ah0 = xph.unsafe_load[width=16](mp0 + off)
                                            var ah1 = xph.unsafe_load[width=16](mp1 + off)
                                            h00 = _dfm_arm64_smmla(h00, ah0, b0); h01 = _dfm_arm64_smmla(h01, ah0, b1)
                                            h10 = _dfm_arm64_smmla(h10, ah1, b0); h11 = _dfm_arm64_smmla(h11, ah1, b1)
                                            var al0 = xpl.unsafe_load[width=16](mp0 + off)
                                            var al1 = xpl.unsafe_load[width=16](mp1 + off)
                                            l00 = _dfm_arm64_smmla(l00, al0, b0); l01 = _dfm_arm64_smmla(l01, al0, b1)
                                            l10 = _dfm_arm64_smmla(l10, al1, b0); l11 = _dfm_arm64_smmla(l11, al1, b1)
                                        var vs0 = SIMD[DType.int32, 4](0)
                                        var vs1 = SIMD[DType.int32, 4](0)
                                        comptime if NEED_VIS:
                                            var v0 = vis_p[unsafe_offset=(m + 0) * ng + g]
                                            var v1 = vis_p[unsafe_offset=(m + 1) * ng + g]
                                            var v2 = vis_p[unsafe_offset=(m + 2) * ng + g]
                                            var v3 = vis_p[unsafe_offset=(m + 3) * ng + g]
                                            vs0 = SIMD[DType.int32, 4](v0, v0, v1, v1)
                                            vs1 = SIMD[DType.int32, 4](v2, v2, v3, v3)
                                        var c00 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h00, l00, vs0)
                                        var c01 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h01, l01, vs0)
                                        var c10 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h10, l10, vs1)
                                        var c11 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h11, l11, vs1)
                                        var xs0 = xsc_p[unsafe_offset=(mb + m + 0) * ng + g]
                                        var xs1 = xsc_p[unsafe_offset=(mb + m + 1) * ng + g]
                                        var xs2 = xsc_p[unsafe_offset=(mb + m + 2) * ng + g]
                                        var xs3 = xsc_p[unsafe_offset=(mb + m + 3) * ng + g]
                                        comptime if HAS_BIAS:
                                            var xm0 = xs_p[unsafe_offset=(mb + m + 0) * ng + g]
                                            var xm1 = xs_p[unsafe_offset=(mb + m + 1) * ng + g]
                                            var xm2 = xs_p[unsafe_offset=(mb + m + 2) * ng + g]
                                            var xm3 = xs_p[unsafe_offset=(mb + m + 3) * ng + g]
                                            acc.unsafe_store[width=4]((m + 0) * 4, acc.unsafe_load[width=4]((m + 0) * 4) + scv0 * (xs0 * SIMD[DType.float32, 4](c00[0], c00[1], c01[0], c01[1])) + biv0 * xm0)
                                            acc.unsafe_store[width=4]((m + 1) * 4, acc.unsafe_load[width=4]((m + 1) * 4) + scv0 * (xs1 * SIMD[DType.float32, 4](c00[2], c00[3], c01[2], c01[3])) + biv0 * xm1)
                                            acc.unsafe_store[width=4]((m + 2) * 4, acc.unsafe_load[width=4]((m + 2) * 4) + scv0 * (xs2 * SIMD[DType.float32, 4](c10[0], c10[1], c11[0], c11[1])) + biv0 * xm2)
                                            acc.unsafe_store[width=4]((m + 3) * 4, acc.unsafe_load[width=4]((m + 3) * 4) + scv0 * (xs3 * SIMD[DType.float32, 4](c10[2], c10[3], c11[2], c11[3])) + biv0 * xm3)
                                        else:
                                            acc.unsafe_store[width=4]((m + 0) * 4, acc.unsafe_load[width=4]((m + 0) * 4) + scv0 * (xs0 * SIMD[DType.float32, 4](c00[0], c00[1], c01[0], c01[1])))
                                            acc.unsafe_store[width=4]((m + 1) * 4, acc.unsafe_load[width=4]((m + 1) * 4) + scv0 * (xs1 * SIMD[DType.float32, 4](c00[2], c00[3], c01[2], c01[3])))
                                            acc.unsafe_store[width=4]((m + 2) * 4, acc.unsafe_load[width=4]((m + 2) * 4) + scv0 * (xs2 * SIMD[DType.float32, 4](c10[0], c10[1], c11[0], c11[1])))
                                            acc.unsafe_store[width=4]((m + 3) * 4, acc.unsafe_load[width=4]((m + 3) * 4) + scv0 * (xs3 * SIMD[DType.float32, 4](c10[2], c10[3], c11[2], c11[3])))
                                        m += 4
                                    while m < mc:
                                        var mp0 = ((m >> 1) * ng + g) * PAIR_BYTES
                                        var h00 = SIMD[DType.int32, 4](0); var h01 = SIMD[DType.int32, 4](0)
                                        var l00 = SIMD[DType.int32, 4](0); var l01 = SIMD[DType.int32, 4](0)
                                        for ch in range(SMMLA_CH):
                                            var off = ch << 4
                                            var b0 = wp.unsafe_load[width=16](off)
                                            var b1 = wp.unsafe_load[width=16](PAIR_BYTES + off)
                                            var ah0 = xph.unsafe_load[width=16](mp0 + off)
                                            h00 = _dfm_arm64_smmla(h00, ah0, b0); h01 = _dfm_arm64_smmla(h01, ah0, b1)
                                            var al0 = xpl.unsafe_load[width=16](mp0 + off)
                                            l00 = _dfm_arm64_smmla(l00, al0, b0); l01 = _dfm_arm64_smmla(l01, al0, b1)
                                        var vs0 = SIMD[DType.int32, 4](0)
                                        comptime if NEED_VIS:
                                            var v0 = vis_p[unsafe_offset=m * ng + g]
                                            var v1 = vis_p[unsafe_offset=(m + 1) * ng + g] if (m + 1 < mc) else Int32(0)
                                            vs0 = SIMD[DType.int32, 4](v0, v0, v1, v1)
                                        var c00 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h00, l00, vs0)
                                        var c01 = _dfm_qmm_combine_q16_vec[BITS, HAS_BIAS](h01, l01, vs0)
                                        var xs0 = xsc_p[unsafe_offset=(mb + m) * ng + g]
                                        comptime if HAS_BIAS:
                                            var xm0 = xs_p[unsafe_offset=(mb + m) * ng + g]
                                            acc.unsafe_store[width=4](m * 4, acc.unsafe_load[width=4](m * 4) + scv0 * (xs0 * SIMD[DType.float32, 4](c00[0], c00[1], c01[0], c01[1])) + biv0 * xm0)
                                            if m + 1 < mc:
                                                var xs1 = xsc_p[unsafe_offset=(mb + m + 1) * ng + g]
                                                var xm1 = xs_p[unsafe_offset=(mb + m + 1) * ng + g]
                                                acc.unsafe_store[width=4]((m + 1) * 4, acc.unsafe_load[width=4]((m + 1) * 4) + scv0 * (xs1 * SIMD[DType.float32, 4](c00[2], c00[3], c01[2], c01[3])) + biv0 * xm1)
                                        else:
                                            acc.unsafe_store[width=4](m * 4, acc.unsafe_load[width=4](m * 4) + scv0 * (xs0 * SIMD[DType.float32, 4](c00[0], c00[1], c01[0], c01[1])))
                                            if m + 1 < mc:
                                                var xs1 = xsc_p[unsafe_offset=(mb + m + 1) * ng + g]
                                                acc.unsafe_store[width=4]((m + 1) * 4, acc.unsafe_load[width=4]((m + 1) * 4) + scv0 * (xs1 * SIMD[DType.float32, 4](c00[2], c00[3], c01[2], c01[3])))
                                        m += 2
                                for m in range(mc):
                                    var ob = (mb + m) * no + n
                                    comptime if HAS_RES:
                                        op.unsafe_store[width=4](ob, (acc.unsafe_load[width=4](m * 4) + rp.unsafe_load[width=4](ob).cast[DType.float32]()).cast[OT]())
                                    else:
                                        op.unsafe_store[width=4](ob, acc.unsafe_load[width=4](m * 4).cast[OT]())

                    var m_base = 0
                    while m_base < m_total:
                        var m_cur = min(m_blk, m_total - m_base)
                        var m_pairs = (m_cur + 1) >> 1
                        comptime PAIR_BYTES = GROUP_SIZE * 2
                        for mp in range(m_pairs):
                            var m0_loc = mp << 1
                            var m1_loc = m0_loc + 1
                            var m0 = m_base + m0_loc
                            var m1 = m0 + 1
                            var has_m1 = m1_loc < m_cur
                            for g in range(num_groups):
                                var g_k = g * GROUP_SIZE
                                var inv0 = xinv_all[unsafe_offset=m0 * num_groups + g]
                                var inv1 = xinv_all[unsafe_offset=m1 * num_groups + g] if has_m1 else Float32(0.0)
                                var dst_base = (mp * num_groups + g) * PAIR_BYTES
                                var vis0_v = SIMD[DType.int32, 8](0)
                                var vis1_v = SIMD[DType.int32, 8](0)
                                comptime if BITS == 4:
                                    var c = 0
                                    while c < (GROUP_SIZE >> 4):
                                        var k0 = g_k + (c << 4)
                                        var a0 = x_ptr.unsafe_load[width=8](m0 * k_in + k0).cast[DType.float32]()
                                        var a1 = x_ptr.unsafe_load[width=8](m0 * k_in + k0 + 8).cast[DType.float32]()
                                        var d0 = a0.deinterleave(); var d1 = a1.deinterleave()
                                        var ve0 = d0[0].join(d1[0]) * inv0
                                        var vo0 = d0[1].join(d1[1]) * inv0
                                        var ae0 = ve0.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                        var ao0 = vo0.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                        var vie0 = min(max((ve0 + ae0).cast[DType.int32](), Q16_LO), Q16_HI)
                                        var vio0 = min(max((vo0 + ao0).cast[DType.int32](), Q16_LO), Q16_HI)
                                        vis0_v += vie0 + vio0
                                        var he0 = (vie0 + Q16_HALF) >> Q16_SH; var le0 = vie0 - (he0 << Q16_SH)
                                        var ho0 = (vio0 + Q16_HALF) >> Q16_SH; var lo0 = vio0 - (ho0 << Q16_SH)
                                        var eo = dst_base + (c << 4)
                                        var oo = dst_base + GROUP_SIZE + (c << 4)
                                        xp_hi_p.unsafe_store[width=8](eo, he0.cast[DType.int8]())
                                        xp_lo_p.unsafe_store[width=8](eo, le0.cast[DType.int8]())
                                        xp_hi_p.unsafe_store[width=8](oo, ho0.cast[DType.int8]())
                                        xp_lo_p.unsafe_store[width=8](oo, lo0.cast[DType.int8]())
                                        if has_m1:
                                            var b0 = x_ptr.unsafe_load[width=8](m1 * k_in + k0).cast[DType.float32]()
                                            var b1 = x_ptr.unsafe_load[width=8](m1 * k_in + k0 + 8).cast[DType.float32]()
                                            var bd0 = b0.deinterleave(); var bd1 = b1.deinterleave()
                                            var ve1 = bd0[0].join(bd1[0]) * inv1
                                            var vo1 = bd0[1].join(bd1[1]) * inv1
                                            var ae1 = ve1.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                            var ao1 = vo1.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                            var vie1 = min(max((ve1 + ae1).cast[DType.int32](), Q16_LO), Q16_HI)
                                            var vio1 = min(max((vo1 + ao1).cast[DType.int32](), Q16_LO), Q16_HI)
                                            vis1_v += vie1 + vio1
                                            var he1 = (vie1 + Q16_HALF) >> Q16_SH; var le1 = vie1 - (he1 << Q16_SH)
                                            var ho1 = (vio1 + Q16_HALF) >> Q16_SH; var lo1 = vio1 - (ho1 << Q16_SH)
                                            xp_hi_p.unsafe_store[width=8](eo + 8, he1.cast[DType.int8]())
                                            xp_lo_p.unsafe_store[width=8](eo + 8, le1.cast[DType.int8]())
                                            xp_hi_p.unsafe_store[width=8](oo + 8, ho1.cast[DType.int8]())
                                            xp_lo_p.unsafe_store[width=8](oo + 8, lo1.cast[DType.int8]())
                                        else:
                                            xp_hi_p.unsafe_store[width=8](eo + 8, SIMD[DType.int8, 8](0))
                                            xp_lo_p.unsafe_store[width=8](eo + 8, SIMD[DType.int8, 8](0))
                                            xp_hi_p.unsafe_store[width=8](oo + 8, SIMD[DType.int8, 8](0))
                                            xp_lo_p.unsafe_store[width=8](oo + 8, SIMD[DType.int8, 8](0))
                                        c += 1
                                else:
                                    var c = 0
                                    while c < (GROUP_SIZE >> 3):
                                        var k0 = g_k + (c << 3)
                                        var vf0 = x_ptr.unsafe_load[width=8](m0 * k_in + k0).cast[DType.float32]() * inv0
                                        var af0 = vf0.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                        var vi0 = min(max((vf0 + af0).cast[DType.int32](), Q16_LO), Q16_HI)
                                        vis0_v += vi0
                                        var h0 = (vi0 + Q16_HALF) >> Q16_SH; var l0 = vi0 - (h0 << Q16_SH)
                                        var dst = dst_base + (c << 4)
                                        xp_hi_p.unsafe_store[width=8](dst, h0.cast[DType.int8]())
                                        xp_lo_p.unsafe_store[width=8](dst, l0.cast[DType.int8]())
                                        if has_m1:
                                            var vf1 = x_ptr.unsafe_load[width=8](m1 * k_in + k0).cast[DType.float32]() * inv1
                                            var af1 = vf1.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                            var vi1 = min(max((vf1 + af1).cast[DType.int32](), Q16_LO), Q16_HI)
                                            vis1_v += vi1
                                            var h1 = (vi1 + Q16_HALF) >> Q16_SH; var l1 = vi1 - (h1 << Q16_SH)
                                            xp_hi_p.unsafe_store[width=8](dst + 8, h1.cast[DType.int8]())
                                            xp_lo_p.unsafe_store[width=8](dst + 8, l1.cast[DType.int8]())
                                        else:
                                            xp_hi_p.unsafe_store[width=8](dst + 8, SIMD[DType.int8, 8](0))
                                            xp_lo_p.unsafe_store[width=8](dst + 8, SIMD[DType.int8, 8](0))
                                        c += 1
                                comptime if NEED_VIS:
                                    vis_blk[unsafe_offset=m0_loc * num_groups + g] = vis0_v.reduce_add()
                                    if has_m1:
                                        vis_blk[unsafe_offset=m1_loc * num_groups + g] = vis1_v.reduce_add()

                        pa[unsafe_offset=9] = Int64(m_base)
                        pa[unsafe_offset=10] = Int64(m_cur)
                        if total_panels > 1 and nw > 1:
                            _dfm_cpu_par_range(par_fn, par_ctx, total_panels, p_step, min(nw, max(1, (total_panels + p_step - 1) // p_step)), _prefill_smmla_cb, pa_p)
                        else:
                            _prefill_smmla_cb(0, Int64(total_panels), pa_p)
                        m_base += m_cur

                    _ = xp_hi_buf^
                    _ = xp_lo_buf^
                else:
                    # ARMv8.2 dotprod (no i8mm): register-clean 2x4 Q16 sdot prefill
                    var x_blk_len = m_blk * k_in
                    var xh_buf = _DfmCpuBuf[Int8](x_blk_len, False)
                    var xl_buf = _DfmCpuBuf[Int8](x_blk_len, False)
                    if xh_buf.addr == 0 or xl_buf.addr == 0:
                        return False
                    var xh_p = xh_buf.ptr()
                    var xl_p = xl_buf.ptr()
                    var n_panels = n_out >> 2
                    var p_step = 2 if n_panels >= nw * 4 else 1

                    var pa = stack_allocation[15, Int64]()
                    pa[unsafe_offset=0] = Int64(Int(xh_p))
                    pa[unsafe_offset=1] = Int64(Int(xl_p))
                    pa[unsafe_offset=2] = Int64(Int(xsc_all))
                    pa[unsafe_offset=3] = Int64(Int(xsum_all))
                    pa[unsafe_offset=4] = Int64(Int(wb_ptr))
                    pa[unsafe_offset=5] = Int64(Int(s_ptr))
                    pa[unsafe_offset=6] = Int64(Int(b_ptr))
                    pa[unsafe_offset=7] = Int64(Int(res_ptr))
                    pa[unsafe_offset=8] = Int64(Int(out_ptr))
                    pa[unsafe_offset=11] = Int64(n_out)
                    pa[unsafe_offset=12] = Int64(k_in)
                    pa[unsafe_offset=13] = Int64(num_groups)
                    pa[unsafe_offset=14] = Int64(Int(vis_blk))
                    var pa_p = pa.unsafe_origin_cast[MutAnyOrigin]()

                    def _prefill_sdot_cb(ps64: Int64, pe64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                        comptime MASK0F = SIMD[DType.uint8, 16](0x0F)
                        comptime SH4 = SIMD[DType.uint8, 16](4)
                        comptime X80 = SIMD[DType.uint8, 16](0x80)
                        comptime STEPS16 = GROUP_SIZE >> 4
                        var xhp = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                        var xlp = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                        var xsc_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
                        var xs_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
                        var wbp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=4]))
                        var sp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=5]))
                        var bp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=6]))
                        var rp = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=7]))
                        var op = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=8]))
                        var mb = Int(ua[unsafe_offset=9])
                        var mc = Int(ua[unsafe_offset=10])
                        var no = Int(ua[unsafe_offset=11])
                        var ki = Int(ua[unsafe_offset=12])
                        var ng = Int(ua[unsafe_offset=13])
                        var vis_p = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=14]))
                        var wb_stride = (ki >> 1) if BITS == 4 else ki
                        var acc = stack_allocation[64 * 4, Float32]()
                        var wp = stack_allocation[4 * GROUP_SIZE, Int8]()

                        for np in range(Int(ps64), Int(pe64)):
                            var n = np << 2
                            for idx in range(mc * 4):
                                acc[unsafe_offset=idx] = Float32(0.0)
                            for g in range(ng):
                                var g_k = g * GROUP_SIZE
                                var g_off = (g_k >> 1) if BITS == 4 else g_k
                                var sc0 = Float32(sp[unsafe_offset=(n + 0) * ng + g])
                                var sc1 = Float32(sp[unsafe_offset=(n + 1) * ng + g])
                                var sc2 = Float32(sp[unsafe_offset=(n + 2) * ng + g])
                                var sc3 = Float32(sp[unsafe_offset=(n + 3) * ng + g])
                                var bi0 = Float32(0.0); var bi1 = Float32(0.0)
                                var bi2 = Float32(0.0); var bi3 = Float32(0.0)
                                comptime if HAS_BIAS:
                                    bi0 = Float32(bp[unsafe_offset=(n + 0) * ng + g])
                                    bi1 = Float32(bp[unsafe_offset=(n + 1) * ng + g])
                                    bi2 = Float32(bp[unsafe_offset=(n + 2) * ng + g])
                                    bi3 = Float32(bp[unsafe_offset=(n + 3) * ng + g])
                                for r in range(4):
                                    var r_base = (n + r) * wb_stride + g_off
                                    var d_base = r * GROUP_SIZE
                                    comptime if BITS == 4:
                                        var i = 0
                                        while i < (GROUP_SIZE >> 1):
                                            var b = wbp.unsafe_load[width=16](r_base + i)
                                            wp.unsafe_store[width=16](d_base + (i << 1), (b & MASK0F).cast[DType.int8]())
                                            wp.unsafe_store[width=16](d_base + (i << 1) + 16, (b >> SH4).cast[DType.int8]())
                                            i += 16
                                    else:
                                        var i = 0
                                        while i < GROUP_SIZE:
                                            wp.unsafe_store[width=16](d_base + i, bitcast[DType.int8, 16](wbp.unsafe_load[width=16](r_base + i) ^ X80))
                                            i += 16

                                var m = 0
                                while m + 2 <= mc:
                                    var m0 = m * ki + g_k
                                    var m1 = (m + 1) * ki + g_k
                                    var h00 = SIMD[DType.int32, 4](0); var h01 = SIMD[DType.int32, 4](0)
                                    var h02 = SIMD[DType.int32, 4](0); var h03 = SIMD[DType.int32, 4](0)
                                    var h10 = SIMD[DType.int32, 4](0); var h11 = SIMD[DType.int32, 4](0)
                                    var h12 = SIMD[DType.int32, 4](0); var h13 = SIMD[DType.int32, 4](0)
                                    var l00 = SIMD[DType.int32, 4](0); var l01 = SIMD[DType.int32, 4](0)
                                    var l02 = SIMD[DType.int32, 4](0); var l03 = SIMD[DType.int32, 4](0)
                                    var l10 = SIMD[DType.int32, 4](0); var l11 = SIMD[DType.int32, 4](0)
                                    var l12 = SIMD[DType.int32, 4](0); var l13 = SIMD[DType.int32, 4](0)
                                    for stp in range(STEPS16):
                                        var off = stp << 4
                                        var x0h = xhp.unsafe_load[width=16](m0 + off)
                                        var x1h = xhp.unsafe_load[width=16](m1 + off)
                                        var x0l = xlp.unsafe_load[width=16](m0 + off)
                                        var x1l = xlp.unsafe_load[width=16](m1 + off)
                                        var w0 = wp.unsafe_load[width=16](0 * GROUP_SIZE + off)
                                        var w1 = wp.unsafe_load[width=16](1 * GROUP_SIZE + off)
                                        var w2 = wp.unsafe_load[width=16](2 * GROUP_SIZE + off)
                                        var w3 = wp.unsafe_load[width=16](3 * GROUP_SIZE + off)
                                        h00 = _dfm_arm64_sdot(h00, x0h, w0); h01 = _dfm_arm64_sdot(h01, x0h, w1)
                                        h02 = _dfm_arm64_sdot(h02, x0h, w2); h03 = _dfm_arm64_sdot(h03, x0h, w3)
                                        h10 = _dfm_arm64_sdot(h10, x1h, w0); h11 = _dfm_arm64_sdot(h11, x1h, w1)
                                        h12 = _dfm_arm64_sdot(h12, x1h, w2); h13 = _dfm_arm64_sdot(h13, x1h, w3)
                                        l00 = _dfm_arm64_sdot(l00, x0l, w0); l01 = _dfm_arm64_sdot(l01, x0l, w1)
                                        l02 = _dfm_arm64_sdot(l02, x0l, w2); l03 = _dfm_arm64_sdot(l03, x0l, w3)
                                        l10 = _dfm_arm64_sdot(l10, x1l, w0); l11 = _dfm_arm64_sdot(l11, x1l, w1)
                                        l12 = _dfm_arm64_sdot(l12, x1l, w2); l13 = _dfm_arm64_sdot(l13, x1l, w3)
                                    var xs0 = xsc_p[unsafe_offset=(mb + m + 0) * ng + g]
                                    var xs1 = xsc_p[unsafe_offset=(mb + m + 1) * ng + g]
                                    var v0 = Int32(0); var v1 = Int32(0)
                                    comptime if NEED_VIS:
                                        v0 = vis_p[unsafe_offset=(m + 0) * ng + g]
                                        v1 = vis_p[unsafe_offset=(m + 1) * ng + g]
                                    comptime if HAS_BIAS:
                                        var xm0 = xs_p[unsafe_offset=(mb + m + 0) * ng + g]
                                        var xm1 = xs_p[unsafe_offset=(mb + m + 1) * ng + g]
                                        acc[unsafe_offset=(m + 0) * 4 + 0] += sc0 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h00, l00, v0)) + bi0 * xm0
                                        acc[unsafe_offset=(m + 0) * 4 + 1] += sc1 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h01, l01, v0)) + bi1 * xm0
                                        acc[unsafe_offset=(m + 0) * 4 + 2] += sc2 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h02, l02, v0)) + bi2 * xm0
                                        acc[unsafe_offset=(m + 0) * 4 + 3] += sc3 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h03, l03, v0)) + bi3 * xm0
                                        acc[unsafe_offset=(m + 1) * 4 + 0] += sc0 * (xs1 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h10, l10, v1)) + bi0 * xm1
                                        acc[unsafe_offset=(m + 1) * 4 + 1] += sc1 * (xs1 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h11, l11, v1)) + bi1 * xm1
                                        acc[unsafe_offset=(m + 1) * 4 + 2] += sc2 * (xs1 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h12, l12, v1)) + bi2 * xm1
                                        acc[unsafe_offset=(m + 1) * 4 + 3] += sc3 * (xs1 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h13, l13, v1)) + bi3 * xm1
                                    else:
                                        acc[unsafe_offset=(m + 0) * 4 + 0] += sc0 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h00, l00, v0))
                                        acc[unsafe_offset=(m + 0) * 4 + 1] += sc1 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h01, l01, v0))
                                        acc[unsafe_offset=(m + 0) * 4 + 2] += sc2 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h02, l02, v0))
                                        acc[unsafe_offset=(m + 0) * 4 + 3] += sc3 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h03, l03, v0))
                                        acc[unsafe_offset=(m + 1) * 4 + 0] += sc0 * (xs1 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h10, l10, v1))
                                        acc[unsafe_offset=(m + 1) * 4 + 1] += sc1 * (xs1 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h11, l11, v1))
                                        acc[unsafe_offset=(m + 1) * 4 + 2] += sc2 * (xs1 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h12, l12, v1))
                                        acc[unsafe_offset=(m + 1) * 4 + 3] += sc3 * (xs1 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h13, l13, v1))
                                    m += 2
                                if m < mc:
                                    var m0 = m * ki + g_k
                                    var h0 = SIMD[DType.int32, 4](0); var h1 = SIMD[DType.int32, 4](0)
                                    var h2 = SIMD[DType.int32, 4](0); var h3 = SIMD[DType.int32, 4](0)
                                    var l0 = SIMD[DType.int32, 4](0); var l1 = SIMD[DType.int32, 4](0)
                                    var l2 = SIMD[DType.int32, 4](0); var l3 = SIMD[DType.int32, 4](0)
                                    for stp in range(STEPS16):
                                        var off = stp << 4
                                        var x0h = xhp.unsafe_load[width=16](m0 + off)
                                        var x0l = xlp.unsafe_load[width=16](m0 + off)
                                        var w0 = wp.unsafe_load[width=16](0 * GROUP_SIZE + off)
                                        var w1 = wp.unsafe_load[width=16](1 * GROUP_SIZE + off)
                                        var w2 = wp.unsafe_load[width=16](2 * GROUP_SIZE + off)
                                        var w3 = wp.unsafe_load[width=16](3 * GROUP_SIZE + off)
                                        h0 = _dfm_arm64_sdot(h0, x0h, w0); h1 = _dfm_arm64_sdot(h1, x0h, w1)
                                        h2 = _dfm_arm64_sdot(h2, x0h, w2); h3 = _dfm_arm64_sdot(h3, x0h, w3)
                                        l0 = _dfm_arm64_sdot(l0, x0l, w0); l1 = _dfm_arm64_sdot(l1, x0l, w1)
                                        l2 = _dfm_arm64_sdot(l2, x0l, w2); l3 = _dfm_arm64_sdot(l3, x0l, w3)
                                    var xs0 = xsc_p[unsafe_offset=(mb + m) * ng + g]
                                    var v0 = Int32(0)
                                    comptime if NEED_VIS:
                                        v0 = vis_p[unsafe_offset=m * ng + g]
                                    comptime if HAS_BIAS:
                                        var xm0 = xs_p[unsafe_offset=(mb + m) * ng + g]
                                        acc[unsafe_offset=m * 4 + 0] += sc0 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h0, l0, v0)) + bi0 * xm0
                                        acc[unsafe_offset=m * 4 + 1] += sc1 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h1, l1, v0)) + bi1 * xm0
                                        acc[unsafe_offset=m * 4 + 2] += sc2 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h2, l2, v0)) + bi2 * xm0
                                        acc[unsafe_offset=m * 4 + 3] += sc3 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h3, l3, v0)) + bi3 * xm0
                                    else:
                                        acc[unsafe_offset=m * 4 + 0] += sc0 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h0, l0, v0))
                                        acc[unsafe_offset=m * 4 + 1] += sc1 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h1, l1, v0))
                                        acc[unsafe_offset=m * 4 + 2] += sc2 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h2, l2, v0))
                                        acc[unsafe_offset=m * 4 + 3] += sc3 * (xs0 * _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h3, l3, v0))
                            for m in range(mc):
                                var ob = (mb + m) * no + n
                                comptime if HAS_RES:
                                    op.unsafe_store[width=4](ob, (acc.unsafe_load[width=4](m * 4) + rp.unsafe_load[width=4](ob).cast[DType.float32]()).cast[OT]())
                                else:
                                    op.unsafe_store[width=4](ob, acc.unsafe_load[width=4](m * 4).cast[OT]())

                    var m_base = 0
                    while m_base < m_total:
                        var m_cur = min(m_blk, m_total - m_base)
                        for m in range(m_cur):
                            var m_abs = m_base + m
                            var x_src = m_abs * k_in
                            var x_dst = m * k_in
                            for g in range(num_groups):
                                var g_k = g * GROUP_SIZE
                                var inv = xinv_all[unsafe_offset=m_abs * num_groups + g]
                                var vis_v = SIMD[DType.int32, 8](0)
                                comptime if BITS == 4:
                                    var i = 0
                                    while i < GROUP_SIZE:
                                        var v0 = x_ptr.unsafe_load[width=8](x_src + g_k + i).cast[DType.float32]()
                                        var v1 = x_ptr.unsafe_load[width=8](x_src + g_k + i + 8).cast[DType.float32]()
                                        var v2 = x_ptr.unsafe_load[width=8](x_src + g_k + i + 16).cast[DType.float32]()
                                        var v3 = x_ptr.unsafe_load[width=8](x_src + g_k + i + 24).cast[DType.float32]()
                                        var d0 = v0.deinterleave(); var d1 = v1.deinterleave()
                                        var d2 = v2.deinterleave(); var d3 = v3.deinterleave()
                                        var ve0 = d0[0].join(d1[0]) * inv; var vo0 = d0[1].join(d1[1]) * inv
                                        var ve1 = d2[0].join(d3[0]) * inv; var vo1 = d2[1].join(d3[1]) * inv
                                        var ae0 = ve0.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                        var ao0 = vo0.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                        var ae1 = ve1.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                        var ao1 = vo1.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                        var ie0 = min(max((ve0 + ae0).cast[DType.int32](), Q16_LO), Q16_HI)
                                        var io0 = min(max((vo0 + ao0).cast[DType.int32](), Q16_LO), Q16_HI)
                                        var ie1 = min(max((ve1 + ae1).cast[DType.int32](), Q16_LO), Q16_HI)
                                        var io1 = min(max((vo1 + ao1).cast[DType.int32](), Q16_LO), Q16_HI)
                                        vis_v += ie0 + io0 + ie1 + io1
                                        var he0 = (ie0 + Q16_HALF) >> Q16_SH; var le0 = ie0 - (he0 << Q16_SH)
                                        var ho0 = (io0 + Q16_HALF) >> Q16_SH; var lo0 = io0 - (ho0 << Q16_SH)
                                        var he1 = (ie1 + Q16_HALF) >> Q16_SH; var le1 = ie1 - (he1 << Q16_SH)
                                        var ho1 = (io1 + Q16_HALF) >> Q16_SH; var lo1 = io1 - (ho1 << Q16_SH)
                                        # Layout matches wp: [even(16), odd(16)] per 32-element block
                                        xh_p.unsafe_store[width=8](x_dst + g_k + i + 0, he0.cast[DType.int8]())
                                        xh_p.unsafe_store[width=8](x_dst + g_k + i + 8, he1.cast[DType.int8]())
                                        xh_p.unsafe_store[width=8](x_dst + g_k + i + 16, ho0.cast[DType.int8]())
                                        xh_p.unsafe_store[width=8](x_dst + g_k + i + 24, ho1.cast[DType.int8]())
                                        xl_p.unsafe_store[width=8](x_dst + g_k + i + 0, le0.cast[DType.int8]())
                                        xl_p.unsafe_store[width=8](x_dst + g_k + i + 8, le1.cast[DType.int8]())
                                        xl_p.unsafe_store[width=8](x_dst + g_k + i + 16, lo0.cast[DType.int8]())
                                        xl_p.unsafe_store[width=8](x_dst + g_k + i + 24, lo1.cast[DType.int8]())
                                        i += 32
                                else:
                                    var i = 0
                                    while i < GROUP_SIZE:
                                        var vf = x_ptr.unsafe_load[width=8](x_src + g_k + i).cast[DType.float32]() * inv
                                        var af = vf.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                        var vi = min(max((vf + af).cast[DType.int32](), Q16_LO), Q16_HI)
                                        vis_v += vi
                                        var hi = (vi + Q16_HALF) >> Q16_SH; var lo = vi - (hi << Q16_SH)
                                        xh_p.unsafe_store[width=8](x_dst + g_k + i, hi.cast[DType.int8]())
                                        xl_p.unsafe_store[width=8](x_dst + g_k + i, lo.cast[DType.int8]())
                                        i += 8
                                comptime if NEED_VIS:
                                    vis_blk[unsafe_offset=m * num_groups + g] = vis_v.reduce_add()
                        pa[unsafe_offset=9] = Int64(m_base)
                        pa[unsafe_offset=10] = Int64(m_cur)
                        if n_panels > 1 and nw > 1:
                            _dfm_cpu_par_range(par_fn, par_ctx, n_panels, p_step, min(nw, max(1, (n_panels + p_step - 1) // p_step)), _prefill_sdot_cb, pa_p)
                        else:
                            _prefill_sdot_cb(0, Int64(n_panels), pa_p)
                        m_base += m_cur

                    _ = xh_buf^
                    _ = xl_buf^

                _ = vis_buf^
                _ = xsc_buf^
                _ = xsum_buf^
                _ = xinv_buf^
                return True
            else:
                return False
        elif CompilationTarget.is_x86() and CompilationTarget.has_avx2():
            comptime if (XT == DType.float16 or XT == DType.bfloat16) and (OT == DType.float16 or OT == DType.bfloat16) and (BITS == 4 or BITS == 8) and (GROUP_SIZE == 32 or GROUP_SIZE == 64 or GROUP_SIZE == 128 or GROUP_SIZE == 256):
                comptime HAS_VNNI_512 = CompilationTarget.has_avx512f() and CompilationTarget._has_feature["avx512vnni"]()
                comptime HAS_VNNI_256 = CompilationTarget._has_feature["avxvnni"]() or (
                    CompilationTarget._has_feature["avx512vnni"]()
                    and CompilationTarget._has_feature["avx512vl"]()
                )
                comptime HAS_VNNI = HAS_VNNI_512 or HAS_VNNI_256
                comptime USE_VNNI_512 = HAS_VNNI_512 and GROUP_SIZE >= 64
                comptime USE_W8_I16_AVX2 = (BITS == 8) and (not HAS_VNNI)
                comptime Q16_MAX = Float32(32639.0)
                comptime Q16_LO = SIMD[DType.int32, 8](-32639)
                comptime Q16_HI = SIMD[DType.int32, 8](32639)
                comptime Q16_HALF = SIMD[DType.int32, 8](128)
                comptime Q16_SH = SIMD[DType.int32, 8](8)
                comptime DR_LIMIT = Float32(64.0) if (XT == DType.float16 or OT == DType.float16) else Float32(256.0)
                comptime NEED_VIS = not HAS_BIAS

                # Upfront per-group scale/sum and finiteness validation before writing any output
                var total_grp = m_total * num_groups
                var xsc_buf = _DfmCpuBuf[Float32](total_grp, False)
                var xsum_buf = _DfmCpuBuf[Float32](total_grp, False)
                var xinv_buf = _DfmCpuBuf[Float32](total_grp, False)
                if xsc_buf.addr == 0 or xsum_buf.addr == 0 or xinv_buf.addr == 0:
                    _ = xsc_buf^
                    _ = xsum_buf^
                    _ = xinv_buf^
                    return False
                var xsc_all = xsc_buf.ptr()
                var xsum_all = xsum_buf.ptr()
                var xinv_all = xinv_buf.ptr()

                for m in range(m_total):
                    var x_base = m * k_in
                    var xm_grp = m * num_groups
                    for g in range(num_groups):
                        var g_k = g * GROUP_SIZE
                        var amax_v = SIMD[DType.float32, 8](0.0)
                        var xsum_v = SIMD[DType.float32, 8](0.0)
                        var asum_v = SIMD[DType.float32, 8](0.0)
                        var i = 0
                        while i < GROUP_SIZE:
                            var xv = x_ptr.unsafe_load[width=8](x_base + g_k + i).cast[DType.float32]()
                            xsum_v += xv
                            var axv = abs(xv)
                            asum_v += axv
                            amax_v = max(amax_v, axv)
                            i += 8
                        var amax = amax_v.reduce_max()
                        var x_sum = xsum_v.reduce_add()
                        var sum_abs = asum_v.reduce_add()
                        var sum_other = sum_abs - amax
                        var dr_bad = sum_other > Float32(0.0) and Float32(GROUP_SIZE - 1) * amax > DR_LIMIT * sum_other
                        if not dr_bad and amax > Float32(0.0):
                            var qtr_amax = Float32(0.25) * amax
                            var tiny_thresh = amax * Float32(6.103515625e-5)
                            var small_v = SIMD[DType.float32, 8](0.0)
                            var cnt_v = SIMD[DType.float32, 8](0.0)
                            var tiny_any = False
                            var si = 0
                            while si < GROUP_SIZE:
                                var axv = abs(x_ptr.unsafe_load[width=8](x_base + g_k + si).cast[DType.float32]())
                                var pos = axv.gt(SIMD[DType.float32, 8](0.0))
                                var is_sm = pos & axv.lt(qtr_amax)
                                small_v += is_sm.select(axv, SIMD[DType.float32, 8](0.0))
                                cnt_v += is_sm.select(SIMD[DType.float32, 8](1.0), SIMD[DType.float32, 8](0.0))
                                if (pos & axv.lt(tiny_thresh)).reduce_or():
                                    tiny_any = True
                                si += 8
                            var sum_small = small_v.reduce_add()
                            var cnt_small = cnt_v.reduce_add()
                            if tiny_any or (cnt_small > Float32(0.0) and cnt_small * amax > DR_LIMIT * sum_small):
                                dr_bad = True
                        if (
                            not (x_sum == x_sum)
                            or not (amax == amax)
                            or not (sum_abs == sum_abs)
                            or amax > Float32(32768.0)
                            or (amax > Float32(0.0) and amax < Float32(1.0e-30))
                            or dr_bad
                        ):
                            _ = xsc_buf^
                            _ = xsum_buf^
                            _ = xinv_buf^
                            return False
                        xsc_all[unsafe_offset=xm_grp + g] = amax / Q16_MAX if amax > Float32(0.0) else Float32(0.0)
                        xinv_all[unsafe_offset=xm_grp + g] = Q16_MAX / amax if amax > Float32(0.0) else Float32(0.0)
                        xsum_all[unsafe_offset=xm_grp + g] = x_sum

                var m_blk = min(m_total, 64)
                var vis_buf = _DfmCpuBuf[Int32]()
                var vis_blk = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(xsc_all))
                comptime if NEED_VIS:
                    vis_buf = _DfmCpuBuf[Int32](m_blk * num_groups, False)
                    if vis_buf.addr == 0:
                        _ = vis_buf^
                        _ = xsc_buf^
                        _ = xsum_buf^
                        _ = xinv_buf^
                        return False
                    vis_blk = vis_buf.ptr()

                var x_blk_len = m_blk * k_in
                var x_q_buf = _DfmCpuBuf[Int8](2 * x_blk_len, False)
                if x_q_buf.addr == 0:
                    _ = x_q_buf^
                    _ = vis_buf^
                    _ = xsc_buf^
                    _ = xsum_buf^
                    _ = xinv_buf^
                    return False
                var xh_p = x_q_buf.ptr()
                var xl_p = x_q_buf.ptr().unsafe_offset(x_blk_len)
                var x16_p = x_q_buf.ptr().unsafe_bitcast[Int16]()
                var n_panels = n_out >> 2
                var p_step = 2 if n_panels >= nw * 4 else 1

                var pa = stack_allocation[15, Int64]()
                pa[unsafe_offset=0] = Int64(Int(xh_p))
                pa[unsafe_offset=1] = Int64(Int(xl_p))
                pa[unsafe_offset=2] = Int64(Int(xsc_all))
                pa[unsafe_offset=3] = Int64(Int(xsum_all))
                pa[unsafe_offset=4] = Int64(Int(wb_ptr))
                pa[unsafe_offset=5] = Int64(Int(s_ptr))
                pa[unsafe_offset=6] = Int64(Int(b_ptr))
                pa[unsafe_offset=7] = Int64(Int(res_ptr))
                pa[unsafe_offset=8] = Int64(Int(out_ptr))
                pa[unsafe_offset=11] = Int64(n_out)
                pa[unsafe_offset=12] = Int64(k_in)
                pa[unsafe_offset=13] = Int64(num_groups)
                pa[unsafe_offset=14] = Int64(Int(vis_blk))
                var pa_p = pa.unsafe_origin_cast[MutAnyOrigin]()

                def _prefill_q16_x86_cb(ps64: Int64, pe64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                    comptime MASK0F_16 = SIMD[DType.uint8, 16](0x0F)
                    comptime SH4_16 = SIMD[DType.uint8, 16](4)
                    comptime MASK0F_32 = SIMD[DType.uint8, 32](0x0F)
                    comptime SH4_32 = SIMD[DType.uint8, 32](4)
                    comptime Z8 = SIMD[DType.int32, 8](0)
                    comptime Z16 = SIMD[DType.int32, 16](0)
                    comptime SH8 = SIMD[DType.int32, 8](8)
                    comptime SH8_16 = SIMD[DType.int32, 16](8)
                    comptime ONES16 = SIMD[DType.int16, 16](1)
                    comptime STEPS32 = GROUP_SIZE >> 5
                    comptime STEPS64 = GROUP_SIZE >> 6
                    var xhp = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                    var xlp = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                    var x16p = xhp.unsafe_bitcast[Int16]()
                    var xsc_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
                    var xs_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
                    var wbp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=4]))
                    var sp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=5]))
                    var bp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=6]))
                    var rp = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=7]))
                    var op = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=8]))
                    var mb = Int(ua[unsafe_offset=9])
                    var mc = Int(ua[unsafe_offset=10])
                    var no = Int(ua[unsafe_offset=11])
                    var ki = Int(ua[unsafe_offset=12])
                    var ng = Int(ua[unsafe_offset=13])
                    var vis_p = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=14]))
                    var wb_stride = (ki >> 1) if BITS == 4 else ki
                    var acc = stack_allocation[64 * 4, Float32]()
                    var wp_raw = stack_allocation[(4 * GROUP_SIZE) if USE_W8_I16_AVX2 else (2 * GROUP_SIZE), Int16]()
                    var wp = wp_raw.unsafe_origin_cast[MutAnyOrigin]().unsafe_bitcast[UInt8]()
                    var wp16 = wp_raw.unsafe_origin_cast[MutAnyOrigin]()

                    for np in range(Int(ps64), Int(pe64)):
                        var n = np << 2
                        for idx in range(mc * 4):
                            acc[unsafe_offset=idx] = Float32(0.0)
                        for g in range(ng):
                            var g_k = g * GROUP_SIZE
                            var g_off = (g_k >> 1) if BITS == 4 else g_k
                            var scv = SIMD[DType.float32, 4](
                                Float32(sp[unsafe_offset=(n + 0) * ng + g]),
                                Float32(sp[unsafe_offset=(n + 1) * ng + g]),
                                Float32(sp[unsafe_offset=(n + 2) * ng + g]),
                                Float32(sp[unsafe_offset=(n + 3) * ng + g]),
                            )
                            var biv = SIMD[DType.float32, 4](0.0)
                            comptime if HAS_BIAS:
                                biv = SIMD[DType.float32, 4](
                                    Float32(bp[unsafe_offset=(n + 0) * ng + g]),
                                    Float32(bp[unsafe_offset=(n + 1) * ng + g]),
                                    Float32(bp[unsafe_offset=(n + 2) * ng + g]),
                                    Float32(bp[unsafe_offset=(n + 3) * ng + g]),
                                )
                            # Unpack 4 rows of group g into L1-resident wp
                            for r in range(4):
                                var r_base = (n + r) * wb_stride + g_off
                                var d_base = r * GROUP_SIZE
                                comptime if BITS == 4:
                                    comptime if GROUP_SIZE == 32:
                                        var b = wbp.unsafe_load[width=16](r_base)
                                        wp.unsafe_store[width=16](d_base + 0, b & MASK0F_16)
                                        wp.unsafe_store[width=16](d_base + 16, b >> SH4_16)
                                    else:
                                        var bi = 0
                                        while bi < (GROUP_SIZE >> 1):
                                            var b = wbp.unsafe_load[width=32](r_base + bi)
                                            wp.unsafe_store[width=32](d_base + (bi << 1) + 0, b & MASK0F_32)
                                            wp.unsafe_store[width=32](d_base + (bi << 1) + 32, b >> SH4_32)
                                            bi += 32
                                elif USE_W8_I16_AVX2:
                                    var i = 0
                                    while i < GROUP_SIZE:
                                        wp16.unsafe_store[width=16](d_base + i, wbp.unsafe_load[width=16](r_base + i).cast[DType.int16]())
                                        i += 16
                                else:
                                    var i = 0
                                    while i < GROUP_SIZE:
                                        wp.unsafe_store[width=32](d_base + i, wbp.unsafe_load[width=32](r_base + i))
                                        i += 32

                            var m = 0
                            while m + 2 <= mc:
                                var m0 = m * ki + g_k
                                var m1 = (m + 1) * ki + g_k
                                var v0 = Int32(0); var v1 = Int32(0)
                                comptime if NEED_VIS:
                                    v0 = vis_p[unsafe_offset=(m + 0) * ng + g]
                                    v1 = vis_p[unsafe_offset=(m + 1) * ng + g]
                                var q0v: SIMD[DType.float32, 4]
                                var q1v: SIMD[DType.float32, 4]
                                comptime if USE_W8_I16_AVX2:
                                    var a00 = Z8; var a01 = Z8; var a02 = Z8; var a03 = Z8
                                    var a10 = Z8; var a11 = Z8; var a12 = Z8; var a13 = Z8
                                    var kk = 0
                                    while kk < GROUP_SIZE:
                                        var x0 = x16p.unsafe_load[width=16](m0 + kk)
                                        var x1 = x16p.unsafe_load[width=16](m1 + kk)
                                        var w0 = wp16.unsafe_load[width=16](0 * GROUP_SIZE + kk)
                                        a00 += _dfm_x86_pmaddwd_256(w0, x0); a10 += _dfm_x86_pmaddwd_256(w0, x1)
                                        var w1 = wp16.unsafe_load[width=16](1 * GROUP_SIZE + kk)
                                        a01 += _dfm_x86_pmaddwd_256(w1, x0); a11 += _dfm_x86_pmaddwd_256(w1, x1)
                                        var w2 = wp16.unsafe_load[width=16](2 * GROUP_SIZE + kk)
                                        a02 += _dfm_x86_pmaddwd_256(w2, x0); a12 += _dfm_x86_pmaddwd_256(w2, x1)
                                        var w3 = wp16.unsafe_load[width=16](3 * GROUP_SIZE + kk)
                                        a03 += _dfm_x86_pmaddwd_256(w3, x0); a13 += _dfm_x86_pmaddwd_256(w3, x1)
                                        kk += 16
                                    q0v = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a00, a01, a02, a03, v0)
                                    q1v = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a10, a11, a12, a13, v1)
                                elif USE_VNNI_512:
                                    var a00 = Z16; var a01 = Z16; var a02 = Z16; var a03 = Z16
                                    var a10 = Z16; var a11 = Z16; var a12 = Z16; var a13 = Z16
                                    for c in range(STEPS64):
                                        var off = c << 6
                                        var x0h = xhp.unsafe_load[width=64](m0 + off)
                                        var x1h = xhp.unsafe_load[width=64](m1 + off)
                                        var w0 = wp.unsafe_load[width=64](0 * GROUP_SIZE + off)
                                        a00 = _dfm_x86_vpdpbusd_512(a00, w0, x0h); a10 = _dfm_x86_vpdpbusd_512(a10, w0, x1h)
                                        var w1 = wp.unsafe_load[width=64](1 * GROUP_SIZE + off)
                                        a01 = _dfm_x86_vpdpbusd_512(a01, w1, x0h); a11 = _dfm_x86_vpdpbusd_512(a11, w1, x1h)
                                        var w2 = wp.unsafe_load[width=64](2 * GROUP_SIZE + off)
                                        a02 = _dfm_x86_vpdpbusd_512(a02, w2, x0h); a12 = _dfm_x86_vpdpbusd_512(a12, w2, x1h)
                                        var w3 = wp.unsafe_load[width=64](3 * GROUP_SIZE + off)
                                        a03 = _dfm_x86_vpdpbusd_512(a03, w3, x0h); a13 = _dfm_x86_vpdpbusd_512(a13, w3, x1h)
                                    a00 <<= SH8_16; a01 <<= SH8_16; a02 <<= SH8_16; a03 <<= SH8_16
                                    a10 <<= SH8_16; a11 <<= SH8_16; a12 <<= SH8_16; a13 <<= SH8_16
                                    for c in range(STEPS64):
                                        var off = c << 6
                                        var x0l = xlp.unsafe_load[width=64](m0 + off)
                                        var x1l = xlp.unsafe_load[width=64](m1 + off)
                                        var w0 = wp.unsafe_load[width=64](0 * GROUP_SIZE + off)
                                        a00 = _dfm_x86_vpdpbusd_512(a00, w0, x0l); a10 = _dfm_x86_vpdpbusd_512(a10, w0, x1l)
                                        var w1 = wp.unsafe_load[width=64](1 * GROUP_SIZE + off)
                                        a01 = _dfm_x86_vpdpbusd_512(a01, w1, x0l); a11 = _dfm_x86_vpdpbusd_512(a11, w1, x1l)
                                        var w2 = wp.unsafe_load[width=64](2 * GROUP_SIZE + off)
                                        a02 = _dfm_x86_vpdpbusd_512(a02, w2, x0l); a12 = _dfm_x86_vpdpbusd_512(a12, w2, x1l)
                                        var w3 = wp.unsafe_load[width=64](3 * GROUP_SIZE + off)
                                        a03 = _dfm_x86_vpdpbusd_512(a03, w3, x0l); a13 = _dfm_x86_vpdpbusd_512(a13, w3, x1l)
                                    q0v = _dfm_x86_hsum4_i32_512_to_f32[BITS, HAS_BIAS](a00, a01, a02, a03, v0)
                                    q1v = _dfm_x86_hsum4_i32_512_to_f32[BITS, HAS_BIAS](a10, a11, a12, a13, v1)
                                elif HAS_VNNI:
                                    var a00 = Z8; var a01 = Z8; var a02 = Z8; var a03 = Z8
                                    var a10 = Z8; var a11 = Z8; var a12 = Z8; var a13 = Z8
                                    for c in range(STEPS32):
                                        var off = c << 5
                                        var x0h = xhp.unsafe_load[width=32](m0 + off)
                                        var x1h = xhp.unsafe_load[width=32](m1 + off)
                                        var w0 = wp.unsafe_load[width=32](0 * GROUP_SIZE + off)
                                        a00 = _dfm_x86_vpdpbusd_256(a00, w0, x0h); a10 = _dfm_x86_vpdpbusd_256(a10, w0, x1h)
                                        var w1 = wp.unsafe_load[width=32](1 * GROUP_SIZE + off)
                                        a01 = _dfm_x86_vpdpbusd_256(a01, w1, x0h); a11 = _dfm_x86_vpdpbusd_256(a11, w1, x1h)
                                        var w2 = wp.unsafe_load[width=32](2 * GROUP_SIZE + off)
                                        a02 = _dfm_x86_vpdpbusd_256(a02, w2, x0h); a12 = _dfm_x86_vpdpbusd_256(a12, w2, x1h)
                                        var w3 = wp.unsafe_load[width=32](3 * GROUP_SIZE + off)
                                        a03 = _dfm_x86_vpdpbusd_256(a03, w3, x0h); a13 = _dfm_x86_vpdpbusd_256(a13, w3, x1h)
                                    a00 <<= SH8; a01 <<= SH8; a02 <<= SH8; a03 <<= SH8
                                    a10 <<= SH8; a11 <<= SH8; a12 <<= SH8; a13 <<= SH8
                                    for c in range(STEPS32):
                                        var off = c << 5
                                        var x0l = xlp.unsafe_load[width=32](m0 + off)
                                        var x1l = xlp.unsafe_load[width=32](m1 + off)
                                        var w0 = wp.unsafe_load[width=32](0 * GROUP_SIZE + off)
                                        a00 = _dfm_x86_vpdpbusd_256(a00, w0, x0l); a10 = _dfm_x86_vpdpbusd_256(a10, w0, x1l)
                                        var w1 = wp.unsafe_load[width=32](1 * GROUP_SIZE + off)
                                        a01 = _dfm_x86_vpdpbusd_256(a01, w1, x0l); a11 = _dfm_x86_vpdpbusd_256(a11, w1, x1l)
                                        var w2 = wp.unsafe_load[width=32](2 * GROUP_SIZE + off)
                                        a02 = _dfm_x86_vpdpbusd_256(a02, w2, x0l); a12 = _dfm_x86_vpdpbusd_256(a12, w2, x1l)
                                        var w3 = wp.unsafe_load[width=32](3 * GROUP_SIZE + off)
                                        a03 = _dfm_x86_vpdpbusd_256(a03, w3, x0l); a13 = _dfm_x86_vpdpbusd_256(a13, w3, x1l)
                                    q0v = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a00, a01, a02, a03, v0)
                                    q1v = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a10, a11, a12, a13, v1)
                                else:
                                    # AVX2 W4 (no VNNI): saturation-free pmadd.ub.sw + vpaddw + pmadd.wd
                                    var a00 = Z8; var a01 = Z8; var a02 = Z8; var a03 = Z8
                                    var a10 = Z8; var a11 = Z8; var a12 = Z8; var a13 = Z8
                                    comptime if GROUP_SIZE == 32:
                                        var x0h = xhp.unsafe_load[width=32](m0)
                                        var x1h = xhp.unsafe_load[width=32](m1)
                                        var x0l = xlp.unsafe_load[width=32](m0)
                                        var x1l = xlp.unsafe_load[width=32](m1)
                                        var w0 = wp.unsafe_load[width=32](0 * GROUP_SIZE)
                                        a00 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w0, x0h), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w0, x0l), ONES16)
                                        a10 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w0, x1h), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w0, x1l), ONES16)
                                        var w1 = wp.unsafe_load[width=32](1 * GROUP_SIZE)
                                        a01 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w1, x0h), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w1, x0l), ONES16)
                                        a11 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w1, x1h), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w1, x1l), ONES16)
                                        var w2 = wp.unsafe_load[width=32](2 * GROUP_SIZE)
                                        a02 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w2, x0h), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w2, x0l), ONES16)
                                        a12 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w2, x1h), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w2, x1l), ONES16)
                                        var w3 = wp.unsafe_load[width=32](3 * GROUP_SIZE)
                                        a03 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w3, x0h), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w3, x0l), ONES16)
                                        a13 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w3, x1h), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w3, x1l), ONES16)
                                    else:
                                        for cp in range(STEPS64):
                                            var off_a = cp << 6
                                            var off_b = off_a + 32
                                            var x0a = xhp.unsafe_load[width=32](m0 + off_a)
                                            var x0b = xhp.unsafe_load[width=32](m0 + off_b)
                                            var x1a = xhp.unsafe_load[width=32](m1 + off_a)
                                            var x1b = xhp.unsafe_load[width=32](m1 + off_b)
                                            var wa0 = wp.unsafe_load[width=32](0 * GROUP_SIZE + off_a)
                                            var p0 = _dfm_x86_pmaddubsw_256(wa0, x0a); var p1 = _dfm_x86_pmaddubsw_256(wa0, x1a)
                                            var wb0_v = wp.unsafe_load[width=32](0 * GROUP_SIZE + off_b)
                                            a00 += _dfm_x86_pmaddwd_256(p0 + _dfm_x86_pmaddubsw_256(wb0_v, x0b), ONES16)
                                            a10 += _dfm_x86_pmaddwd_256(p1 + _dfm_x86_pmaddubsw_256(wb0_v, x1b), ONES16)
                                            var wa1 = wp.unsafe_load[width=32](1 * GROUP_SIZE + off_a)
                                            p0 = _dfm_x86_pmaddubsw_256(wa1, x0a); p1 = _dfm_x86_pmaddubsw_256(wa1, x1a)
                                            var wb1_v = wp.unsafe_load[width=32](1 * GROUP_SIZE + off_b)
                                            a01 += _dfm_x86_pmaddwd_256(p0 + _dfm_x86_pmaddubsw_256(wb1_v, x0b), ONES16)
                                            a11 += _dfm_x86_pmaddwd_256(p1 + _dfm_x86_pmaddubsw_256(wb1_v, x1b), ONES16)
                                            var wa2 = wp.unsafe_load[width=32](2 * GROUP_SIZE + off_a)
                                            p0 = _dfm_x86_pmaddubsw_256(wa2, x0a); p1 = _dfm_x86_pmaddubsw_256(wa2, x1a)
                                            var wb2_v = wp.unsafe_load[width=32](2 * GROUP_SIZE + off_b)
                                            a02 += _dfm_x86_pmaddwd_256(p0 + _dfm_x86_pmaddubsw_256(wb2_v, x0b), ONES16)
                                            a12 += _dfm_x86_pmaddwd_256(p1 + _dfm_x86_pmaddubsw_256(wb2_v, x1b), ONES16)
                                            var wa3 = wp.unsafe_load[width=32](3 * GROUP_SIZE + off_a)
                                            p0 = _dfm_x86_pmaddubsw_256(wa3, x0a); p1 = _dfm_x86_pmaddubsw_256(wa3, x1a)
                                            var wb3_v = wp.unsafe_load[width=32](3 * GROUP_SIZE + off_b)
                                            a03 += _dfm_x86_pmaddwd_256(p0 + _dfm_x86_pmaddubsw_256(wb3_v, x0b), ONES16)
                                            a13 += _dfm_x86_pmaddwd_256(p1 + _dfm_x86_pmaddubsw_256(wb3_v, x1b), ONES16)
                                        a00 <<= SH8; a01 <<= SH8; a02 <<= SH8; a03 <<= SH8
                                        a10 <<= SH8; a11 <<= SH8; a12 <<= SH8; a13 <<= SH8
                                        for cp in range(STEPS64):
                                            var off_a = cp << 6
                                            var off_b = off_a + 32
                                            var x0a = xlp.unsafe_load[width=32](m0 + off_a)
                                            var x0b = xlp.unsafe_load[width=32](m0 + off_b)
                                            var x1a = xlp.unsafe_load[width=32](m1 + off_a)
                                            var x1b = xlp.unsafe_load[width=32](m1 + off_b)
                                            var wa0 = wp.unsafe_load[width=32](0 * GROUP_SIZE + off_a)
                                            var p0 = _dfm_x86_pmaddubsw_256(wa0, x0a); var p1 = _dfm_x86_pmaddubsw_256(wa0, x1a)
                                            var wb0_v = wp.unsafe_load[width=32](0 * GROUP_SIZE + off_b)
                                            a00 += _dfm_x86_pmaddwd_256(p0 + _dfm_x86_pmaddubsw_256(wb0_v, x0b), ONES16)
                                            a10 += _dfm_x86_pmaddwd_256(p1 + _dfm_x86_pmaddubsw_256(wb0_v, x1b), ONES16)
                                            var wa1 = wp.unsafe_load[width=32](1 * GROUP_SIZE + off_a)
                                            p0 = _dfm_x86_pmaddubsw_256(wa1, x0a); p1 = _dfm_x86_pmaddubsw_256(wa1, x1a)
                                            var wb1_v = wp.unsafe_load[width=32](1 * GROUP_SIZE + off_b)
                                            a01 += _dfm_x86_pmaddwd_256(p0 + _dfm_x86_pmaddubsw_256(wb1_v, x0b), ONES16)
                                            a11 += _dfm_x86_pmaddwd_256(p1 + _dfm_x86_pmaddubsw_256(wb1_v, x1b), ONES16)
                                            var wa2 = wp.unsafe_load[width=32](2 * GROUP_SIZE + off_a)
                                            p0 = _dfm_x86_pmaddubsw_256(wa2, x0a); p1 = _dfm_x86_pmaddubsw_256(wa2, x1a)
                                            var wb2_v = wp.unsafe_load[width=32](2 * GROUP_SIZE + off_b)
                                            a02 += _dfm_x86_pmaddwd_256(p0 + _dfm_x86_pmaddubsw_256(wb2_v, x0b), ONES16)
                                            a12 += _dfm_x86_pmaddwd_256(p1 + _dfm_x86_pmaddubsw_256(wb2_v, x1b), ONES16)
                                            var wa3 = wp.unsafe_load[width=32](3 * GROUP_SIZE + off_a)
                                            p0 = _dfm_x86_pmaddubsw_256(wa3, x0a); p1 = _dfm_x86_pmaddubsw_256(wa3, x1a)
                                            var wb3_v = wp.unsafe_load[width=32](3 * GROUP_SIZE + off_b)
                                            a03 += _dfm_x86_pmaddwd_256(p0 + _dfm_x86_pmaddubsw_256(wb3_v, x0b), ONES16)
                                            a13 += _dfm_x86_pmaddwd_256(p1 + _dfm_x86_pmaddubsw_256(wb3_v, x1b), ONES16)
                                    q0v = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a00, a01, a02, a03, v0)
                                    q1v = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a10, a11, a12, a13, v1)

                                var xs0 = SIMD[DType.float32, 4](xsc_p[unsafe_offset=(mb + m + 0) * ng + g])
                                var xs1 = SIMD[DType.float32, 4](xsc_p[unsafe_offset=(mb + m + 1) * ng + g])
                                comptime if HAS_BIAS:
                                    var xm0 = SIMD[DType.float32, 4](xs_p[unsafe_offset=(mb + m + 0) * ng + g])
                                    var xm1 = SIMD[DType.float32, 4](xs_p[unsafe_offset=(mb + m + 1) * ng + g])
                                    acc.unsafe_store[width=4]((m + 0) * 4, acc.unsafe_load[width=4]((m + 0) * 4) + scv * (xs0 * q0v) + biv * xm0)
                                    acc.unsafe_store[width=4]((m + 1) * 4, acc.unsafe_load[width=4]((m + 1) * 4) + scv * (xs1 * q1v) + biv * xm1)
                                else:
                                    acc.unsafe_store[width=4]((m + 0) * 4, acc.unsafe_load[width=4]((m + 0) * 4) + scv * (xs0 * q0v))
                                    acc.unsafe_store[width=4]((m + 1) * 4, acc.unsafe_load[width=4]((m + 1) * 4) + scv * (xs1 * q1v))
                                m += 2

                            if m < mc:
                                var m0 = m * ki + g_k
                                var v0 = Int32(0)
                                comptime if NEED_VIS:
                                    v0 = vis_p[unsafe_offset=m * ng + g]
                                var q0v: SIMD[DType.float32, 4]
                                comptime if USE_W8_I16_AVX2:
                                    var a0 = Z8; var a1 = Z8; var a2 = Z8; var a3 = Z8
                                    var kk = 0
                                    while kk < GROUP_SIZE:
                                        var x0 = x16p.unsafe_load[width=16](m0 + kk)
                                        a0 += _dfm_x86_pmaddwd_256(wp16.unsafe_load[width=16](0 * GROUP_SIZE + kk), x0)
                                        a1 += _dfm_x86_pmaddwd_256(wp16.unsafe_load[width=16](1 * GROUP_SIZE + kk), x0)
                                        a2 += _dfm_x86_pmaddwd_256(wp16.unsafe_load[width=16](2 * GROUP_SIZE + kk), x0)
                                        a3 += _dfm_x86_pmaddwd_256(wp16.unsafe_load[width=16](3 * GROUP_SIZE + kk), x0)
                                        kk += 16
                                    q0v = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a0, a1, a2, a3, v0)
                                elif USE_VNNI_512:
                                    var a0 = Z16; var a1 = Z16; var a2 = Z16; var a3 = Z16
                                    for c in range(STEPS64):
                                        var off = c << 6
                                        var x0h = xhp.unsafe_load[width=64](m0 + off)
                                        a0 = _dfm_x86_vpdpbusd_512(a0, wp.unsafe_load[width=64](0 * GROUP_SIZE + off), x0h)
                                        a1 = _dfm_x86_vpdpbusd_512(a1, wp.unsafe_load[width=64](1 * GROUP_SIZE + off), x0h)
                                        a2 = _dfm_x86_vpdpbusd_512(a2, wp.unsafe_load[width=64](2 * GROUP_SIZE + off), x0h)
                                        a3 = _dfm_x86_vpdpbusd_512(a3, wp.unsafe_load[width=64](3 * GROUP_SIZE + off), x0h)
                                    a0 <<= SH8_16; a1 <<= SH8_16; a2 <<= SH8_16; a3 <<= SH8_16
                                    for c in range(STEPS64):
                                        var off = c << 6
                                        var x0l = xlp.unsafe_load[width=64](m0 + off)
                                        a0 = _dfm_x86_vpdpbusd_512(a0, wp.unsafe_load[width=64](0 * GROUP_SIZE + off), x0l)
                                        a1 = _dfm_x86_vpdpbusd_512(a1, wp.unsafe_load[width=64](1 * GROUP_SIZE + off), x0l)
                                        a2 = _dfm_x86_vpdpbusd_512(a2, wp.unsafe_load[width=64](2 * GROUP_SIZE + off), x0l)
                                        a3 = _dfm_x86_vpdpbusd_512(a3, wp.unsafe_load[width=64](3 * GROUP_SIZE + off), x0l)
                                    q0v = _dfm_x86_hsum4_i32_512_to_f32[BITS, HAS_BIAS](a0, a1, a2, a3, v0)
                                elif HAS_VNNI:
                                    var a0 = Z8; var a1 = Z8; var a2 = Z8; var a3 = Z8
                                    for c in range(STEPS32):
                                        var off = c << 5
                                        var x0h = xhp.unsafe_load[width=32](m0 + off)
                                        a0 = _dfm_x86_vpdpbusd_256(a0, wp.unsafe_load[width=32](0 * GROUP_SIZE + off), x0h)
                                        a1 = _dfm_x86_vpdpbusd_256(a1, wp.unsafe_load[width=32](1 * GROUP_SIZE + off), x0h)
                                        a2 = _dfm_x86_vpdpbusd_256(a2, wp.unsafe_load[width=32](2 * GROUP_SIZE + off), x0h)
                                        a3 = _dfm_x86_vpdpbusd_256(a3, wp.unsafe_load[width=32](3 * GROUP_SIZE + off), x0h)
                                    a0 <<= SH8; a1 <<= SH8; a2 <<= SH8; a3 <<= SH8
                                    for c in range(STEPS32):
                                        var off = c << 5
                                        var x0l = xlp.unsafe_load[width=32](m0 + off)
                                        a0 = _dfm_x86_vpdpbusd_256(a0, wp.unsafe_load[width=32](0 * GROUP_SIZE + off), x0l)
                                        a1 = _dfm_x86_vpdpbusd_256(a1, wp.unsafe_load[width=32](1 * GROUP_SIZE + off), x0l)
                                        a2 = _dfm_x86_vpdpbusd_256(a2, wp.unsafe_load[width=32](2 * GROUP_SIZE + off), x0l)
                                        a3 = _dfm_x86_vpdpbusd_256(a3, wp.unsafe_load[width=32](3 * GROUP_SIZE + off), x0l)
                                    q0v = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a0, a1, a2, a3, v0)
                                else:
                                    var a0 = Z8; var a1 = Z8; var a2 = Z8; var a3 = Z8
                                    comptime if GROUP_SIZE == 32:
                                        var x0h = xhp.unsafe_load[width=32](m0)
                                        var x0l = xlp.unsafe_load[width=32](m0)
                                        var w0 = wp.unsafe_load[width=32](0 * GROUP_SIZE)
                                        var w1 = wp.unsafe_load[width=32](1 * GROUP_SIZE)
                                        var w2 = wp.unsafe_load[width=32](2 * GROUP_SIZE)
                                        var w3 = wp.unsafe_load[width=32](3 * GROUP_SIZE)
                                        a0 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w0, x0h), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w0, x0l), ONES16)
                                        a1 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w1, x0h), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w1, x0l), ONES16)
                                        a2 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w2, x0h), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w2, x0l), ONES16)
                                        a3 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w3, x0h), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(w3, x0l), ONES16)
                                    else:
                                        for cp in range(STEPS64):
                                            var off_a = cp << 6
                                            var off_b = off_a + 32
                                            var x0a = xhp.unsafe_load[width=32](m0 + off_a)
                                            var x0b = xhp.unsafe_load[width=32](m0 + off_b)
                                            a0 += _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](0 * GROUP_SIZE + off_a), x0a) + _dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](0 * GROUP_SIZE + off_b), x0b), ONES16)
                                            a1 += _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](1 * GROUP_SIZE + off_a), x0a) + _dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](1 * GROUP_SIZE + off_b), x0b), ONES16)
                                            a2 += _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](2 * GROUP_SIZE + off_a), x0a) + _dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](2 * GROUP_SIZE + off_b), x0b), ONES16)
                                            a3 += _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](3 * GROUP_SIZE + off_a), x0a) + _dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](3 * GROUP_SIZE + off_b), x0b), ONES16)
                                        a0 <<= SH8; a1 <<= SH8; a2 <<= SH8; a3 <<= SH8
                                        for cp in range(STEPS64):
                                            var off_a = cp << 6
                                            var off_b = off_a + 32
                                            var x0a = xlp.unsafe_load[width=32](m0 + off_a)
                                            var x0b = xlp.unsafe_load[width=32](m0 + off_b)
                                            a0 += _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](0 * GROUP_SIZE + off_a), x0a) + _dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](0 * GROUP_SIZE + off_b), x0b), ONES16)
                                            a1 += _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](1 * GROUP_SIZE + off_a), x0a) + _dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](1 * GROUP_SIZE + off_b), x0b), ONES16)
                                            a2 += _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](2 * GROUP_SIZE + off_a), x0a) + _dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](2 * GROUP_SIZE + off_b), x0b), ONES16)
                                            a3 += _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](3 * GROUP_SIZE + off_a), x0a) + _dfm_x86_pmaddubsw_256(wp.unsafe_load[width=32](3 * GROUP_SIZE + off_b), x0b), ONES16)
                                    q0v = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a0, a1, a2, a3, v0)
                                var xs0 = SIMD[DType.float32, 4](xsc_p[unsafe_offset=(mb + m) * ng + g])
                                comptime if HAS_BIAS:
                                    var xm0 = SIMD[DType.float32, 4](xs_p[unsafe_offset=(mb + m) * ng + g])
                                    acc.unsafe_store[width=4](m * 4, acc.unsafe_load[width=4](m * 4) + scv * (xs0 * q0v) + biv * xm0)
                                else:
                                    acc.unsafe_store[width=4](m * 4, acc.unsafe_load[width=4](m * 4) + scv * (xs0 * q0v))
                        for m in range(mc):
                            var ob = (mb + m) * no + n
                            comptime if HAS_RES:
                                op.unsafe_store[width=4](ob, (acc.unsafe_load[width=4](m * 4) + rp.unsafe_load[width=4](ob).cast[DType.float32]()).cast[OT]())
                            else:
                                op.unsafe_store[width=4](ob, acc.unsafe_load[width=4](m * 4).cast[OT]())

                var m_base = 0
                while m_base < m_total:
                    var m_cur = min(m_blk, m_total - m_base)
                    for m in range(m_cur):
                        var m_abs = m_base + m
                        var x_src = m_abs * k_in
                        var x_dst = m * k_in
                        for g in range(num_groups):
                            var g_k = g * GROUP_SIZE
                            var inv = xinv_all[unsafe_offset=m_abs * num_groups + g]
                            var vis_v = SIMD[DType.int32, 8](0)
                            comptime if BITS == 4:
                                comptime BLK = 32 if GROUP_SIZE == 32 else 64
                                comptime HALF_BLK = BLK >> 1
                                comptime SUB = BLK >> 4
                                var i = 0
                                while i < GROUP_SIZE:
                                    for s in range(SUB):
                                        var k0 = g_k + i + (s << 4)
                                        var v0 = x_ptr.unsafe_load[width=8](x_src + k0).cast[DType.float32]()
                                        var v1 = x_ptr.unsafe_load[width=8](x_src + k0 + 8).cast[DType.float32]()
                                        var d0 = v0.deinterleave(); var d1 = v1.deinterleave()
                                        var ve = d0[0].join(d1[0]) * inv
                                        var vo = d0[1].join(d1[1]) * inv
                                        var ae = ve.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                        var ao = vo.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                        var ie = min(max((ve + ae).cast[DType.int32](), Q16_LO), Q16_HI)
                                        var io = min(max((vo + ao).cast[DType.int32](), Q16_LO), Q16_HI)
                                        comptime if NEED_VIS:
                                            vis_v += ie + io
                                        var he = (ie + Q16_HALF) >> Q16_SH; var le = ie - (he << Q16_SH)
                                        var ho = (io + Q16_HALF) >> Q16_SH; var lo = io - (ho << Q16_SH)
                                        var eo = x_dst + g_k + i + (s << 3)
                                        var oo = eo + HALF_BLK
                                        xh_p.unsafe_store[width=8](eo, he.cast[DType.int8]())
                                        xl_p.unsafe_store[width=8](eo, le.cast[DType.int8]())
                                        xh_p.unsafe_store[width=8](oo, ho.cast[DType.int8]())
                                        xl_p.unsafe_store[width=8](oo, lo.cast[DType.int8]())
                                    i += BLK
                            elif USE_W8_I16_AVX2:
                                var i = 0
                                while i < GROUP_SIZE:
                                    var vf = x_ptr.unsafe_load[width=8](x_src + g_k + i).cast[DType.float32]() * inv
                                    var af = vf.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                    var vi = min(max((vf + af).cast[DType.int32](), Q16_LO), Q16_HI)
                                    comptime if NEED_VIS:
                                        vis_v += vi
                                    x16_p.unsafe_store[width=8](x_dst + g_k + i, vi.cast[DType.int16]())
                                    i += 8
                            else:
                                var i = 0
                                while i < GROUP_SIZE:
                                    var vf = x_ptr.unsafe_load[width=8](x_src + g_k + i).cast[DType.float32]() * inv
                                    var af = vf.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                    var vi = min(max((vf + af).cast[DType.int32](), Q16_LO), Q16_HI)
                                    comptime if NEED_VIS:
                                        vis_v += vi
                                    var hi = (vi + Q16_HALF) >> Q16_SH; var lo = vi - (hi << Q16_SH)
                                    xh_p.unsafe_store[width=8](x_dst + g_k + i, hi.cast[DType.int8]())
                                    xl_p.unsafe_store[width=8](x_dst + g_k + i, lo.cast[DType.int8]())
                                    i += 8
                            comptime if NEED_VIS:
                                vis_blk[unsafe_offset=m * num_groups + g] = vis_v.reduce_add()
                    pa[unsafe_offset=9] = Int64(m_base)
                    pa[unsafe_offset=10] = Int64(m_cur)
                    if n_panels > 1 and nw > 1:
                        _dfm_cpu_par_range(par_fn, par_ctx, n_panels, p_step, min(nw, max(1, (n_panels + p_step - 1) // p_step)), _prefill_q16_x86_cb, pa_p)
                    else:
                        _prefill_q16_x86_cb(0, Int64(n_panels), pa_p)
                    m_base += m_cur

                _ = x_q_buf^
                _ = vis_buf^
                _ = xsc_buf^
                _ = xsum_buf^
                _ = xinv_buf^
                return True
            else:
                return False
        else:
            return False

    @no_inline
    def _dfm_cpu_quant_matmul[
        XT: DType,
        ST: DType,
        OT: DType,
        BITS: Int,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_RES: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        packed_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        res_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        m_total: Int,
        n_out: Int,
        k_in: Int,
        max_nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ) -> c_int:
        if m_total <= 0 or n_out <= 0:
            return 0
        if k_in <= 0:
            for idx in range(m_total * n_out):
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=idx] = res_ptr[unsafe_offset=idx]
                else:
                    out_ptr[unsafe_offset=idx] = Scalar[OT](0)
            return 0
        comptime HALF = Float32(1 << (BITS - 1))
        comptime MASK0F = SIMD[DType.uint8, 8](0x0F)
        comptime SH4 = SIMD[DType.uint8, 8](4)
        var num_groups = k_in // GROUP_SIZE
        var wb_ptr = packed_ptr.unsafe_bitcast[UInt8]()
        var nw = max(1, max_nw)

        # Prefill / batched fast path (M >= 4, N >= 4)
        if m_total >= 4 and n_out >= 4:
            var n_panels = n_out >> 2
            var n_full = n_panels << 2
            var handled_q16 = False
            comptime if CompilationTarget.has_neon():
                comptime if CompilationTarget._has_feature["dotprod"]() and (XT == DType.float16 or XT == DType.bfloat16) and (OT == DType.float16 or OT == DType.bfloat16) and (BITS == 4 or BITS == 8) and GROUP_SIZE >= 32 and (GROUP_SIZE % 32) == 0 and GROUP_SIZE <= 256:
                    handled_q16 = _dfm_cpu_qmm_q16_prefill[XT, ST, OT, BITS, GROUP_SIZE, HAS_BIAS, HAS_RES](
                        x_ptr, wb_ptr, s_ptr, b_ptr, res_ptr, out_ptr, m_total, n_out, k_in, num_groups, nw, par_fn, par_ctx
                    )
            elif CompilationTarget.is_x86() and CompilationTarget.has_avx2():
                comptime if (XT == DType.float16 or XT == DType.bfloat16) and (OT == DType.float16 or OT == DType.bfloat16) and (BITS == 4 or BITS == 8) and (GROUP_SIZE == 32 or GROUP_SIZE == 64 or GROUP_SIZE == 128 or GROUP_SIZE == 256):
                    handled_q16 = _dfm_cpu_qmm_q16_prefill[XT, ST, OT, BITS, GROUP_SIZE, HAS_BIAS, HAS_RES](
                        x_ptr, wb_ptr, s_ptr, b_ptr, res_ptr, out_ptr, m_total, n_out, k_in, num_groups, nw, par_fn, par_ctx
                    )
            if not handled_q16:
                var m_blk = min(m_total, 256)
                var p_step = 2 if n_panels >= nw * 4 else 1

                var x_buf = _DfmCpuBuf[Float32]()
                comptime if XT != DType.float32:
                    x_buf = _DfmCpuBuf[Float32](m_blk * k_in, False)
                    if x_buf.addr == 0:
                        return -1

                var pa = stack_allocation[12, Int64]()
                pa[unsafe_offset=1] = Int64(Int(wb_ptr))
                pa[unsafe_offset=2] = Int64(Int(s_ptr))
                pa[unsafe_offset=3] = Int64(Int(b_ptr))
                pa[unsafe_offset=4] = Int64(Int(res_ptr))
                pa[unsafe_offset=5] = Int64(Int(out_ptr))
                pa[unsafe_offset=9] = Int64(n_out)
                pa[unsafe_offset=10] = Int64(k_in)
                pa[unsafe_offset=11] = Int64(num_groups)
                var pa_p = pa.unsafe_origin_cast[MutAnyOrigin]()

                def _prefill_cb(ps64: Int64, pe64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                    var x_f32 = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                    var wbp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                    var sp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
                    var bp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
                    var rp = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=4]))
                    var op = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=5]))
                    var mb = Int(ua[unsafe_offset=6])
                    var mc = Int(ua[unsafe_offset=7])
                    var xro = Int(ua[unsafe_offset=8])
                    var no = Int(ua[unsafe_offset=9])
                    var ki = Int(ua[unsafe_offset=10])
                    var ng = Int(ua[unsafe_offset=11])
                    var wtmp = stack_allocation[4 * GROUP_SIZE, Float32]()
                    var acc = stack_allocation[256 * 4, Float32]()
                    var wb_stride = (ki >> 1) if BITS == 4 else ki
                    for np in range(Int(ps64), Int(pe64)):
                        var n = np << 2
                        var g0 = n * ng
                        var g1 = (n + 1) * ng
                        var g2 = (n + 2) * ng
                        var g3 = (n + 3) * ng
                        var wb0 = n * wb_stride
                        var wb1 = (n + 1) * wb_stride
                        var wb2 = (n + 2) * wb_stride
                        var wb3 = (n + 3) * wb_stride

                        for idx in range(mc * 4):
                            acc[unsafe_offset=idx] = Float32(0.0)

                        for g in range(ng):
                            var g_k = g * GROUP_SIZE
                            var sc0 = Float32(sp[unsafe_offset=g0 + g])
                            var sc1 = Float32(sp[unsafe_offset=g1 + g])
                            var sc2 = Float32(sp[unsafe_offset=g2 + g])
                            var sc3 = Float32(sp[unsafe_offset=g3 + g])
                            var bi0 = Float32(bp[unsafe_offset=g0 + g]) if HAS_BIAS else Float32(0.0)
                            var bi1 = Float32(bp[unsafe_offset=g1 + g]) if HAS_BIAS else Float32(0.0)
                            var bi2 = Float32(bp[unsafe_offset=g2 + g]) if HAS_BIAS else Float32(0.0)
                            var bi3 = Float32(bp[unsafe_offset=g3 + g]) if HAS_BIAS else Float32(0.0)

                            comptime if BITS == 4:
                                var i = 0
                                while i < GROUP_SIZE:
                                    var boff = (g_k + i) >> 1
                                    var b0 = wbp.unsafe_load[width=8](wb0 + boff)
                                    var b1 = wbp.unsafe_load[width=8](wb1 + boff)
                                    var b2 = wbp.unsafe_load[width=8](wb2 + boff)
                                    var b3 = wbp.unsafe_load[width=8](wb3 + boff)
                                    comptime if HAS_BIAS:
                                        wtmp.unsafe_store[width=16](0 * GROUP_SIZE + i, ((b0 & MASK0F).cast[DType.float32]() * sc0 + bi0).interleave((b0 >> SH4).cast[DType.float32]() * sc0 + bi0))
                                        wtmp.unsafe_store[width=16](1 * GROUP_SIZE + i, ((b1 & MASK0F).cast[DType.float32]() * sc1 + bi1).interleave((b1 >> SH4).cast[DType.float32]() * sc1 + bi1))
                                        wtmp.unsafe_store[width=16](2 * GROUP_SIZE + i, ((b2 & MASK0F).cast[DType.float32]() * sc2 + bi2).interleave((b2 >> SH4).cast[DType.float32]() * sc2 + bi2))
                                        wtmp.unsafe_store[width=16](3 * GROUP_SIZE + i, ((b3 & MASK0F).cast[DType.float32]() * sc3 + bi3).interleave((b3 >> SH4).cast[DType.float32]() * sc3 + bi3))
                                    else:
                                        wtmp.unsafe_store[width=16](0 * GROUP_SIZE + i, (((b0 & MASK0F).cast[DType.float32]() - HALF) * sc0).interleave(((b0 >> SH4).cast[DType.float32]() - HALF) * sc0))
                                        wtmp.unsafe_store[width=16](1 * GROUP_SIZE + i, (((b1 & MASK0F).cast[DType.float32]() - HALF) * sc1).interleave(((b1 >> SH4).cast[DType.float32]() - HALF) * sc1))
                                        wtmp.unsafe_store[width=16](2 * GROUP_SIZE + i, (((b2 & MASK0F).cast[DType.float32]() - HALF) * sc2).interleave(((b2 >> SH4).cast[DType.float32]() - HALF) * sc2))
                                        wtmp.unsafe_store[width=16](3 * GROUP_SIZE + i, (((b3 & MASK0F).cast[DType.float32]() - HALF) * sc3).interleave(((b3 >> SH4).cast[DType.float32]() - HALF) * sc3))
                                    i += 16
                            else:
                                var i = 0
                                while i < GROUP_SIZE:
                                    var q0 = wbp.unsafe_load[width=8](wb0 + g_k + i).cast[DType.float32]()
                                    var q1 = wbp.unsafe_load[width=8](wb1 + g_k + i).cast[DType.float32]()
                                    var q2 = wbp.unsafe_load[width=8](wb2 + g_k + i).cast[DType.float32]()
                                    var q3 = wbp.unsafe_load[width=8](wb3 + g_k + i).cast[DType.float32]()
                                    comptime if HAS_BIAS:
                                        wtmp.unsafe_store[width=8](0 * GROUP_SIZE + i, q0 * sc0 + bi0)
                                        wtmp.unsafe_store[width=8](1 * GROUP_SIZE + i, q1 * sc1 + bi1)
                                        wtmp.unsafe_store[width=8](2 * GROUP_SIZE + i, q2 * sc2 + bi2)
                                        wtmp.unsafe_store[width=8](3 * GROUP_SIZE + i, q3 * sc3 + bi3)
                                    else:
                                        wtmp.unsafe_store[width=8](0 * GROUP_SIZE + i, (q0 - HALF) * sc0)
                                        wtmp.unsafe_store[width=8](1 * GROUP_SIZE + i, (q1 - HALF) * sc1)
                                        wtmp.unsafe_store[width=8](2 * GROUP_SIZE + i, (q2 - HALF) * sc2)
                                        wtmp.unsafe_store[width=8](3 * GROUP_SIZE + i, (q3 - HALF) * sc3)
                                    i += 8

                            comptime F32_W = 16 if (CompilationTarget.is_x86() and CompilationTarget.has_avx512f() and (GROUP_SIZE % 16) == 0) else (8 if (CompilationTarget.is_x86() and CompilationTarget.has_avx2() and (GROUP_SIZE % 8) == 0) else 4)
                            var m = 0
                            comptime if F32_W == 8:
                                while m + 2 <= mc:
                                    var a00 = SIMD[DType.float32, 8](0.0)
                                    var a01 = SIMD[DType.float32, 8](0.0)
                                    var a02 = SIMD[DType.float32, 8](0.0)
                                    var a03 = SIMD[DType.float32, 8](0.0)
                                    var a10 = SIMD[DType.float32, 8](0.0)
                                    var a11 = SIMD[DType.float32, 8](0.0)
                                    var a12 = SIMD[DType.float32, 8](0.0)
                                    var a13 = SIMD[DType.float32, 8](0.0)
                                    var xb0 = (xro + m + 0) * ki + g_k
                                    var xb1 = (xro + m + 1) * ki + g_k
                                    var kk = 0
                                    while kk < GROUP_SIZE:
                                        var x0 = x_f32.unsafe_load[width=8](xb0 + kk)
                                        var x1 = x_f32.unsafe_load[width=8](xb1 + kk)
                                        var w0 = wtmp.unsafe_load[width=8](0 * GROUP_SIZE + kk)
                                        a00 += x0 * w0; a10 += x1 * w0
                                        var w1 = wtmp.unsafe_load[width=8](1 * GROUP_SIZE + kk)
                                        a01 += x0 * w1; a11 += x1 * w1
                                        var w2 = wtmp.unsafe_load[width=8](2 * GROUP_SIZE + kk)
                                        a02 += x0 * w2; a12 += x1 * w2
                                        var w3 = wtmp.unsafe_load[width=8](3 * GROUP_SIZE + kk)
                                        a03 += x0 * w3; a13 += x1 * w3
                                        kk += 8
                                    acc[unsafe_offset=(m + 0) * 4 + 0] += a00.reduce_add()
                                    acc[unsafe_offset=(m + 0) * 4 + 1] += a01.reduce_add()
                                    acc[unsafe_offset=(m + 0) * 4 + 2] += a02.reduce_add()
                                    acc[unsafe_offset=(m + 0) * 4 + 3] += a03.reduce_add()
                                    acc[unsafe_offset=(m + 1) * 4 + 0] += a10.reduce_add()
                                    acc[unsafe_offset=(m + 1) * 4 + 1] += a11.reduce_add()
                                    acc[unsafe_offset=(m + 1) * 4 + 2] += a12.reduce_add()
                                    acc[unsafe_offset=(m + 1) * 4 + 3] += a13.reduce_add()
                                    m += 2
                            else:
                                while m + 4 <= mc:
                                    var a00 = SIMD[DType.float32, F32_W](0.0)
                                    var a01 = SIMD[DType.float32, F32_W](0.0)
                                    var a02 = SIMD[DType.float32, F32_W](0.0)
                                    var a03 = SIMD[DType.float32, F32_W](0.0)
                                    var a10 = SIMD[DType.float32, F32_W](0.0)
                                    var a11 = SIMD[DType.float32, F32_W](0.0)
                                    var a12 = SIMD[DType.float32, F32_W](0.0)
                                    var a13 = SIMD[DType.float32, F32_W](0.0)
                                    var a20 = SIMD[DType.float32, F32_W](0.0)
                                    var a21 = SIMD[DType.float32, F32_W](0.0)
                                    var a22 = SIMD[DType.float32, F32_W](0.0)
                                    var a23 = SIMD[DType.float32, F32_W](0.0)
                                    var a30 = SIMD[DType.float32, F32_W](0.0)
                                    var a31 = SIMD[DType.float32, F32_W](0.0)
                                    var a32 = SIMD[DType.float32, F32_W](0.0)
                                    var a33 = SIMD[DType.float32, F32_W](0.0)
                                    var xb0 = (xro + m + 0) * ki + g_k
                                    var xb1 = (xro + m + 1) * ki + g_k
                                    var xb2 = (xro + m + 2) * ki + g_k
                                    var xb3 = (xro + m + 3) * ki + g_k
                                    var kk = 0
                                    while kk < GROUP_SIZE:
                                        var w0 = wtmp.unsafe_load[width=F32_W](0 * GROUP_SIZE + kk)
                                        var w1 = wtmp.unsafe_load[width=F32_W](1 * GROUP_SIZE + kk)
                                        var w2 = wtmp.unsafe_load[width=F32_W](2 * GROUP_SIZE + kk)
                                        var w3 = wtmp.unsafe_load[width=F32_W](3 * GROUP_SIZE + kk)
                                        var x0 = x_f32.unsafe_load[width=F32_W](xb0 + kk)
                                        var x1 = x_f32.unsafe_load[width=F32_W](xb1 + kk)
                                        var x2 = x_f32.unsafe_load[width=F32_W](xb2 + kk)
                                        var x3 = x_f32.unsafe_load[width=F32_W](xb3 + kk)
                                        a00 += x0 * w0
                                        a01 += x0 * w1
                                        a02 += x0 * w2
                                        a03 += x0 * w3
                                        a10 += x1 * w0
                                        a11 += x1 * w1
                                        a12 += x1 * w2
                                        a13 += x1 * w3
                                        a20 += x2 * w0
                                        a21 += x2 * w1
                                        a22 += x2 * w2
                                        a23 += x2 * w3
                                        a30 += x3 * w0
                                        a31 += x3 * w1
                                        a32 += x3 * w2
                                        a33 += x3 * w3
                                        kk += F32_W
                                    acc[unsafe_offset=(m + 0) * 4 + 0] += a00.reduce_add()
                                    acc[unsafe_offset=(m + 0) * 4 + 1] += a01.reduce_add()
                                    acc[unsafe_offset=(m + 0) * 4 + 2] += a02.reduce_add()
                                    acc[unsafe_offset=(m + 0) * 4 + 3] += a03.reduce_add()
                                    acc[unsafe_offset=(m + 1) * 4 + 0] += a10.reduce_add()
                                    acc[unsafe_offset=(m + 1) * 4 + 1] += a11.reduce_add()
                                    acc[unsafe_offset=(m + 1) * 4 + 2] += a12.reduce_add()
                                    acc[unsafe_offset=(m + 1) * 4 + 3] += a13.reduce_add()
                                    acc[unsafe_offset=(m + 2) * 4 + 0] += a20.reduce_add()
                                    acc[unsafe_offset=(m + 2) * 4 + 1] += a21.reduce_add()
                                    acc[unsafe_offset=(m + 2) * 4 + 2] += a22.reduce_add()
                                    acc[unsafe_offset=(m + 2) * 4 + 3] += a23.reduce_add()
                                    acc[unsafe_offset=(m + 3) * 4 + 0] += a30.reduce_add()
                                    acc[unsafe_offset=(m + 3) * 4 + 1] += a31.reduce_add()
                                    acc[unsafe_offset=(m + 3) * 4 + 2] += a32.reduce_add()
                                    acc[unsafe_offset=(m + 3) * 4 + 3] += a33.reduce_add()
                                    m += 4
                            while m < mc:
                                var a0 = SIMD[DType.float32, F32_W](0.0)
                                var a1 = SIMD[DType.float32, F32_W](0.0)
                                var a2 = SIMD[DType.float32, F32_W](0.0)
                                var a3 = SIMD[DType.float32, F32_W](0.0)
                                var xb = (xro + m) * ki + g_k
                                var kk = 0
                                while kk < GROUP_SIZE:
                                    var xv = x_f32.unsafe_load[width=F32_W](xb + kk)
                                    a0 += xv * wtmp.unsafe_load[width=F32_W](0 * GROUP_SIZE + kk)
                                    a1 += xv * wtmp.unsafe_load[width=F32_W](1 * GROUP_SIZE + kk)
                                    a2 += xv * wtmp.unsafe_load[width=F32_W](2 * GROUP_SIZE + kk)
                                    a3 += xv * wtmp.unsafe_load[width=F32_W](3 * GROUP_SIZE + kk)
                                    kk += F32_W
                                acc[unsafe_offset=m * 4 + 0] += a0.reduce_add()
                                acc[unsafe_offset=m * 4 + 1] += a1.reduce_add()
                                acc[unsafe_offset=m * 4 + 2] += a2.reduce_add()
                                acc[unsafe_offset=m * 4 + 3] += a3.reduce_add()
                                m += 1

                        for m in range(mc):
                            var ob = (mb + m) * no + n
                            comptime if HAS_RES:
                                op.unsafe_store[width=4](ob, (acc.unsafe_load[width=4](m * 4) + rp.unsafe_load[width=4](ob).cast[DType.float32]()).cast[OT]())
                            else:
                                op.unsafe_store[width=4](ob, acc.unsafe_load[width=4](m * 4).cast[OT]())

                var m_base = 0
                while m_base < m_total:
                    var m_cur = min(m_blk, m_total - m_base)
                    var x_f32_addr: Int
                    var x_row_off = 0
                    comptime if XT == DType.float32:
                        x_f32_addr = Int(x_ptr)
                        x_row_off = m_base
                    else:
                        var xf_p = x_buf.ptr()
                        x_f32_addr = Int(xf_p)
                        var src_off = m_base * k_in
                        var total_x = m_cur * k_in
                        var xi = 0
                        while xi + 8 <= total_x:
                            xf_p.unsafe_store[width=8](xi, x_ptr.unsafe_load[width=8](src_off + xi).cast[DType.float32]())
                            xi += 8
                        while xi < total_x:
                            xf_p[unsafe_offset=xi] = Float32(x_ptr[unsafe_offset=src_off + xi])
                            xi += 1

                    pa[unsafe_offset=0] = Int64(x_f32_addr)
                    pa[unsafe_offset=6] = Int64(m_base)
                    pa[unsafe_offset=7] = Int64(m_cur)
                    pa[unsafe_offset=8] = Int64(x_row_off)
                    _dfm_cpu_par_range(par_fn, par_ctx, n_panels, p_step, min(nw, max(1, (n_panels + p_step - 1) // p_step)), _prefill_cb, pa_p)
                    m_base += m_cur

                _ = x_buf^

            # Handle residual 1..3 tail columns when n_out is not divisible by 4
            var nt = n_full
            while nt < n_out:
                var w_g_base = nt * num_groups
                comptime if BITS == 4:
                    var w_b_base = nt * (k_in >> 1)
                    for m in range(m_total):
                        var x_base = m * k_in
                        var acc = Float32(0.0)
                        for g in range(num_groups):
                            var g_off = w_g_base + g
                            var sc = Float32(s_ptr[unsafe_offset=g_off])
                            var bi = Float32(b_ptr[unsafe_offset=g_off]) if HAS_BIAS else Float32(0.0)
                            var g_k = g * GROUP_SIZE
                            var de = SIMD[DType.float32, 8](0.0)
                            var do_ = SIMD[DType.float32, 8](0.0)
                            var i = 0
                            while i < GROUP_SIZE:
                                var v0 = x_ptr.unsafe_load[width=8](x_base + g_k + i).cast[DType.float32]()
                                var v1 = x_ptr.unsafe_load[width=8](x_base + g_k + i + 8).cast[DType.float32]()
                                var dd0 = v0.deinterleave()
                                var dd1 = v1.deinterleave()
                                var xe = dd0[0].join(dd1[0])
                                var xo = dd0[1].join(dd1[1])
                                var bw = wb_ptr.unsafe_load[width=8](w_b_base + ((g_k + i) >> 1))
                                comptime if HAS_BIAS:
                                    de += xe * ((bw & MASK0F).cast[DType.float32]() * sc + bi)
                                    do_ += xo * ((bw >> SH4).cast[DType.float32]() * sc + bi)
                                else:
                                    de += xe * (((bw & MASK0F).cast[DType.float32]() - HALF) * sc)
                                    do_ += xo * (((bw >> SH4).cast[DType.float32]() - HALF) * sc)
                                i += 16
                            acc += (de + do_).reduce_add()
                        var ob = m * n_out + nt
                        comptime if HAS_RES:
                            out_ptr[unsafe_offset=ob] = Scalar[OT](acc + Float32(res_ptr[unsafe_offset=ob]))
                        else:
                            out_ptr[unsafe_offset=ob] = Scalar[OT](acc)
                else:
                    var w_b_base = nt * k_in
                    for m in range(m_total):
                        var x_base = m * k_in
                        var acc = Float32(0.0)
                        for g in range(num_groups):
                            var g_off = w_g_base + g
                            var sc = Float32(s_ptr[unsafe_offset=g_off])
                            var bi = Float32(b_ptr[unsafe_offset=g_off]) if HAS_BIAS else Float32(0.0)
                            var g_k = g * GROUP_SIZE
                            var dv = SIMD[DType.float32, 8](0.0)
                            var i = 0
                            while i < GROUP_SIZE:
                                var xv = x_ptr.unsafe_load[width=8](x_base + g_k + i).cast[DType.float32]()
                                var qw = wb_ptr.unsafe_load[width=8](w_b_base + g_k + i).cast[DType.float32]()
                                comptime if HAS_BIAS:
                                    dv += xv * (qw * sc + bi)
                                else:
                                    dv += xv * ((qw - HALF) * sc)
                                i += 8
                            acc += dv.reduce_add()
                        var ob = m * n_out + nt
                        comptime if HAS_RES:
                            out_ptr[unsafe_offset=ob] = Scalar[OT](acc + Float32(res_ptr[unsafe_offset=ob]))
                        else:
                            out_ptr[unsafe_offset=ob] = Scalar[OT](acc)
                nt += 1
            return 0

        # Decode / small-M path: ARM64 dotprod or x86_64 VNNI/AVX2 Q16 fast path for f16/bf16, with exact FP32 fallback
        comptime if CompilationTarget.has_neon():
            comptime if CompilationTarget._has_feature["dotprod"]() and (XT == DType.float16 or XT == DType.bfloat16) and (OT == DType.float16 or OT == DType.bfloat16) and (BITS == 4 or BITS == 8) and GROUP_SIZE >= 32 and (GROUP_SIZE % 32) == 0 and GROUP_SIZE <= 256:
                if _dfm_cpu_qmm_q16_decode[XT, ST, OT, BITS, GROUP_SIZE, HAS_BIAS, HAS_RES](
                    x_ptr, wb_ptr, s_ptr, b_ptr, res_ptr, out_ptr, m_total, n_out, k_in, num_groups, nw, par_fn, par_ctx
                ):
                    return 0
        elif CompilationTarget.is_x86() and CompilationTarget.has_avx2():
            comptime if (XT == DType.float16 or XT == DType.bfloat16) and (OT == DType.float16 or OT == DType.bfloat16) and (BITS == 4 or BITS == 8) and (GROUP_SIZE == 32 or GROUP_SIZE == 64 or GROUP_SIZE == 128 or GROUP_SIZE == 256):
                if _dfm_cpu_qmm_q16_decode[XT, ST, OT, BITS, GROUP_SIZE, HAS_BIAS, HAS_RES](
                    x_ptr, wb_ptr, s_ptr, b_ptr, res_ptr, out_ptr, m_total, n_out, k_in, num_groups, nw, par_fn, par_ctx
                ):
                    return 0

        var half_k = k_in >> 1
        var x_elems = m_total * k_in
        var x_stk = stack_allocation[4096, Float32]()
        var use_stk = x_elems <= 4096
        var heap_x = _DfmCpuBuf[Float32]()
        var x0_ptr = x_stk.unsafe_origin_cast[MutAnyOrigin]()
        var x1_ptr = x0_ptr.unsafe_offset(m_total * half_k)
        if not use_stk:
            heap_x = _DfmCpuBuf[Float32](x_elems, False)
            if heap_x.addr == 0:
                return -1
            var base_addr = heap_x.addr
            x0_ptr = Pointer[Float32, MutAnyOrigin](unsafe_from_address=base_addr)
            x1_ptr = Pointer[Float32, MutAnyOrigin](unsafe_from_address=base_addr + (m_total * half_k) * 4)

        for m in range(m_total):
            var x_base = m * k_in
            var xm_half = m * half_k
            for g in range(num_groups):
                var g_k = g * GROUP_SIZE
                comptime if BITS == 4:
                    var i = 0
                    while i < GROUP_SIZE:
                        var v0 = x_ptr.unsafe_load[width=8](x_base + g_k + i).cast[DType.float32]()
                        var v1 = x_ptr.unsafe_load[width=8](x_base + g_k + i + 8).cast[DType.float32]()
                        var dd0 = v0.deinterleave()
                        var dd1 = v1.deinterleave()
                        var boff = (g_k + i) >> 1
                        x0_ptr.unsafe_store[width=8](xm_half + boff, dd0[0].join(dd1[0]))
                        x1_ptr.unsafe_store[width=8](xm_half + boff, dd0[1].join(dd1[1]))
                        i += 16
                else:
                    var i = 0
                    while i < GROUP_SIZE:
                        var xv = x_ptr.unsafe_load[width=8](x_base + g_k + i).cast[DType.float32]()
                        x0_ptr.unsafe_store[width=8](x_base + g_k + i, xv)
                        i += 8

        var da = stack_allocation[11, Int64]()
        da[unsafe_offset=0] = Int64(Int(x0_ptr))
        da[unsafe_offset=1] = Int64(Int(x1_ptr))
        da[unsafe_offset=2] = Int64(Int(wb_ptr))
        da[unsafe_offset=3] = Int64(Int(s_ptr))
        da[unsafe_offset=4] = Int64(Int(b_ptr))
        da[unsafe_offset=5] = Int64(Int(res_ptr))
        da[unsafe_offset=6] = Int64(Int(out_ptr))
        da[unsafe_offset=7] = Int64(m_total)
        da[unsafe_offset=8] = Int64(n_out)
        da[unsafe_offset=9] = Int64(k_in)
        da[unsafe_offset=10] = Int64(num_groups)
        var da_p = da.unsafe_origin_cast[MutAnyOrigin]()

        def _decode_cb(ns64: Int64, ne64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
            var xe_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
            var xo_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
            var wbp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
            var sp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
            var bp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=4]))
            var rp = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=5]))
            var op = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=6]))
            var mt = Int(ua[unsafe_offset=7])
            var no = Int(ua[unsafe_offset=8])
            var ki = Int(ua[unsafe_offset=9])
            var ng = Int(ua[unsafe_offset=10])
            var hk = ki >> 1
            var n = Int(ns64)
            var ne = Int(ne64)

            while n + 4 <= ne:
                var g0 = n * ng
                var g1 = (n + 1) * ng
                var g2 = (n + 2) * ng
                var g3 = (n + 3) * ng
                comptime if BITS == 4:
                    var wb0 = n * hk
                    var wb1 = (n + 1) * hk
                    var wb2 = (n + 2) * hk
                    var wb3 = (n + 3) * hk
                    for m in range(mt):
                        var xm_half = m * hk
                        var acc0 = Float32(0.0)
                        var acc1 = Float32(0.0)
                        var acc2 = Float32(0.0)
                        var acc3 = Float32(0.0)
                        for g in range(ng):
                            var g_k = g * GROUP_SIZE
                            var sc0 = Float32(sp[unsafe_offset=g0 + g])
                            var sc1 = Float32(sp[unsafe_offset=g1 + g])
                            var sc2 = Float32(sp[unsafe_offset=g2 + g])
                            var sc3 = Float32(sp[unsafe_offset=g3 + g])
                            var bi0 = Float32(bp[unsafe_offset=g0 + g]) if HAS_BIAS else Float32(0.0)
                            var bi1 = Float32(bp[unsafe_offset=g1 + g]) if HAS_BIAS else Float32(0.0)
                            var bi2 = Float32(bp[unsafe_offset=g2 + g]) if HAS_BIAS else Float32(0.0)
                            var bi3 = Float32(bp[unsafe_offset=g3 + g]) if HAS_BIAS else Float32(0.0)
                            var d0e = SIMD[DType.float32, 8](0.0)
                            var d0o = SIMD[DType.float32, 8](0.0)
                            var d1e = SIMD[DType.float32, 8](0.0)
                            var d1o = SIMD[DType.float32, 8](0.0)
                            var d2e = SIMD[DType.float32, 8](0.0)
                            var d2o = SIMD[DType.float32, 8](0.0)
                            var d3e = SIMD[DType.float32, 8](0.0)
                            var d3o = SIMD[DType.float32, 8](0.0)
                            var i = 0
                            while i < GROUP_SIZE:
                                var boff = (g_k + i) >> 1
                                var xe = xe_p.unsafe_load[width=8](xm_half + boff)
                                var xo = xo_p.unsafe_load[width=8](xm_half + boff)
                                var b0 = wbp.unsafe_load[width=8](wb0 + boff)
                                var b1 = wbp.unsafe_load[width=8](wb1 + boff)
                                var b2 = wbp.unsafe_load[width=8](wb2 + boff)
                                var b3 = wbp.unsafe_load[width=8](wb3 + boff)
                                comptime if HAS_BIAS:
                                    d0e += xe * ((b0 & MASK0F).cast[DType.float32]() * sc0 + bi0)
                                    d0o += xo * ((b0 >> SH4).cast[DType.float32]() * sc0 + bi0)
                                    d1e += xe * ((b1 & MASK0F).cast[DType.float32]() * sc1 + bi1)
                                    d1o += xo * ((b1 >> SH4).cast[DType.float32]() * sc1 + bi1)
                                    d2e += xe * ((b2 & MASK0F).cast[DType.float32]() * sc2 + bi2)
                                    d2o += xo * ((b2 >> SH4).cast[DType.float32]() * sc2 + bi2)
                                    d3e += xe * ((b3 & MASK0F).cast[DType.float32]() * sc3 + bi3)
                                    d3o += xo * ((b3 >> SH4).cast[DType.float32]() * sc3 + bi3)
                                else:
                                    d0e += xe * (((b0 & MASK0F).cast[DType.float32]() - HALF) * sc0)
                                    d0o += xo * (((b0 >> SH4).cast[DType.float32]() - HALF) * sc0)
                                    d1e += xe * (((b1 & MASK0F).cast[DType.float32]() - HALF) * sc1)
                                    d1o += xo * (((b1 >> SH4).cast[DType.float32]() - HALF) * sc1)
                                    d2e += xe * (((b2 & MASK0F).cast[DType.float32]() - HALF) * sc2)
                                    d2o += xo * (((b2 >> SH4).cast[DType.float32]() - HALF) * sc2)
                                    d3e += xe * (((b3 & MASK0F).cast[DType.float32]() - HALF) * sc3)
                                    d3o += xo * (((b3 >> SH4).cast[DType.float32]() - HALF) * sc3)
                                i += 16
                            acc0 += (d0e + d0o).reduce_add()
                            acc1 += (d1e + d1o).reduce_add()
                            acc2 += (d2e + d2o).reduce_add()
                            acc3 += (d3e + d3o).reduce_add()
                        var ob = m * no + n
                        comptime if HAS_RES:
                            op[unsafe_offset=ob + 0] = Scalar[OT](acc0 + Float32(rp[unsafe_offset=ob + 0]))
                            op[unsafe_offset=ob + 1] = Scalar[OT](acc1 + Float32(rp[unsafe_offset=ob + 1]))
                            op[unsafe_offset=ob + 2] = Scalar[OT](acc2 + Float32(rp[unsafe_offset=ob + 2]))
                            op[unsafe_offset=ob + 3] = Scalar[OT](acc3 + Float32(rp[unsafe_offset=ob + 3]))
                        else:
                            op[unsafe_offset=ob + 0] = Scalar[OT](acc0)
                            op[unsafe_offset=ob + 1] = Scalar[OT](acc1)
                            op[unsafe_offset=ob + 2] = Scalar[OT](acc2)
                            op[unsafe_offset=ob + 3] = Scalar[OT](acc3)
                else:
                    var wb0 = n * ki
                    var wb1 = (n + 1) * ki
                    var wb2 = (n + 2) * ki
                    var wb3 = (n + 3) * ki
                    for m in range(mt):
                        var x_base = m * ki
                        var acc0 = Float32(0.0)
                        var acc1 = Float32(0.0)
                        var acc2 = Float32(0.0)
                        var acc3 = Float32(0.0)
                        for g in range(ng):
                            var g_k = g * GROUP_SIZE
                            var sc0 = Float32(sp[unsafe_offset=g0 + g])
                            var sc1 = Float32(sp[unsafe_offset=g1 + g])
                            var sc2 = Float32(sp[unsafe_offset=g2 + g])
                            var sc3 = Float32(sp[unsafe_offset=g3 + g])
                            var bi0 = Float32(bp[unsafe_offset=g0 + g]) if HAS_BIAS else Float32(0.0)
                            var bi1 = Float32(bp[unsafe_offset=g1 + g]) if HAS_BIAS else Float32(0.0)
                            var bi2 = Float32(bp[unsafe_offset=g2 + g]) if HAS_BIAS else Float32(0.0)
                            var bi3 = Float32(bp[unsafe_offset=g3 + g]) if HAS_BIAS else Float32(0.0)
                            var d0v = SIMD[DType.float32, 8](0.0)
                            var d1v = SIMD[DType.float32, 8](0.0)
                            var d2v = SIMD[DType.float32, 8](0.0)
                            var d3v = SIMD[DType.float32, 8](0.0)
                            var i = 0
                            while i < GROUP_SIZE:
                                var xv = xe_p.unsafe_load[width=8](x_base + g_k + i)
                                var q0 = wbp.unsafe_load[width=8](wb0 + g_k + i).cast[DType.float32]()
                                var q1 = wbp.unsafe_load[width=8](wb1 + g_k + i).cast[DType.float32]()
                                var q2 = wbp.unsafe_load[width=8](wb2 + g_k + i).cast[DType.float32]()
                                var q3 = wbp.unsafe_load[width=8](wb3 + g_k + i).cast[DType.float32]()
                                comptime if HAS_BIAS:
                                    d0v += xv * (q0 * sc0 + bi0)
                                    d1v += xv * (q1 * sc1 + bi1)
                                    d2v += xv * (q2 * sc2 + bi2)
                                    d3v += xv * (q3 * sc3 + bi3)
                                else:
                                    d0v += xv * ((q0 - HALF) * sc0)
                                    d1v += xv * ((q1 - HALF) * sc1)
                                    d2v += xv * ((q2 - HALF) * sc2)
                                    d3v += xv * ((q3 - HALF) * sc3)
                                i += 8
                            acc0 += d0v.reduce_add()
                            acc1 += d1v.reduce_add()
                            acc2 += d2v.reduce_add()
                            acc3 += d3v.reduce_add()
                        var ob = m * no + n
                        comptime if HAS_RES:
                            op[unsafe_offset=ob + 0] = Scalar[OT](acc0 + Float32(rp[unsafe_offset=ob + 0]))
                            op[unsafe_offset=ob + 1] = Scalar[OT](acc1 + Float32(rp[unsafe_offset=ob + 1]))
                            op[unsafe_offset=ob + 2] = Scalar[OT](acc2 + Float32(rp[unsafe_offset=ob + 2]))
                            op[unsafe_offset=ob + 3] = Scalar[OT](acc3 + Float32(rp[unsafe_offset=ob + 3]))
                        else:
                            op[unsafe_offset=ob + 0] = Scalar[OT](acc0)
                            op[unsafe_offset=ob + 1] = Scalar[OT](acc1)
                            op[unsafe_offset=ob + 2] = Scalar[OT](acc2)
                            op[unsafe_offset=ob + 3] = Scalar[OT](acc3)
                n += 4

            while n < ne:
                var w_g_base = n * ng
                comptime if BITS == 4:
                    var w_b_base = n * hk
                    for m in range(mt):
                        var xm_half = m * hk
                        var acc = Float32(0.0)
                        for g in range(ng):
                            var g_off = w_g_base + g
                            var sc = Float32(sp[unsafe_offset=g_off])
                            var bi = Float32(bp[unsafe_offset=g_off]) if HAS_BIAS else Float32(0.0)
                            var g_k = g * GROUP_SIZE
                            var de = SIMD[DType.float32, 8](0.0)
                            var do_ = SIMD[DType.float32, 8](0.0)
                            var i = 0
                            while i < GROUP_SIZE:
                                var boff = (g_k + i) >> 1
                                var xe = xe_p.unsafe_load[width=8](xm_half + boff)
                                var xo = xo_p.unsafe_load[width=8](xm_half + boff)
                                var bw = wbp.unsafe_load[width=8](w_b_base + boff)
                                comptime if HAS_BIAS:
                                    de += xe * ((bw & MASK0F).cast[DType.float32]() * sc + bi)
                                    do_ += xo * ((bw >> SH4).cast[DType.float32]() * sc + bi)
                                else:
                                    de += xe * (((bw & MASK0F).cast[DType.float32]() - HALF) * sc)
                                    do_ += xo * (((bw >> SH4).cast[DType.float32]() - HALF) * sc)
                                i += 16
                            acc += (de + do_).reduce_add()
                        var ob = m * no + n
                        comptime if HAS_RES:
                            op[unsafe_offset=ob] = Scalar[OT](acc + Float32(rp[unsafe_offset=ob]))
                        else:
                            op[unsafe_offset=ob] = Scalar[OT](acc)
                else:
                    var w_b_base = n * ki
                    for m in range(mt):
                        var x_base = m * ki
                        var acc = Float32(0.0)
                        for g in range(ng):
                            var g_off = w_g_base + g
                            var sc = Float32(sp[unsafe_offset=g_off])
                            var bi = Float32(bp[unsafe_offset=g_off]) if HAS_BIAS else Float32(0.0)
                            var g_k = g * GROUP_SIZE
                            var dv = SIMD[DType.float32, 8](0.0)
                            var i = 0
                            while i < GROUP_SIZE:
                                var xv = xe_p.unsafe_load[width=8](x_base + g_k + i)
                                var qw = wbp.unsafe_load[width=8](w_b_base + g_k + i).cast[DType.float32]()
                                comptime if HAS_BIAS:
                                    dv += xv * (qw * sc + bi)
                                else:
                                    dv += xv * ((qw - HALF) * sc)
                                i += 8
                            acc += dv.reduce_add()
                        var ob = m * no + n
                        comptime if HAS_RES:
                            op[unsafe_offset=ob] = Scalar[OT](acc + Float32(rp[unsafe_offset=ob]))
                        else:
                            op[unsafe_offset=ob] = Scalar[OT](acc)
                n += 1

        if n_out >= 16 and nw > 1:
            var chunk_rows = max(8, (((n_out // (nw * 8)) + 3) // 4) * 4)
            _dfm_cpu_par_range(par_fn, par_ctx, n_out, chunk_rows, min(nw, max(1, (n_out + chunk_rows - 1) // chunk_rows)), _decode_cb, da_p)
        else:
            _decode_cb(0, Int64(n_out), da_p)
        _ = heap_x^
        return 0
    """
    |> String.trim_trailing()
  end

  def emit_cpu_gather_quant_matmul_helper do
    """
    @always_inline
    def _dfm_cpu_moe_idx_valid[IT: DType](raw: Scalar[IT], limit: Int) -> Int:
        comptime if IT == DType.uint64:
            if limit <= 0 or UInt64(raw) >= UInt64(limit):
                return -1
            return Int(UInt64(raw))
        else:
            var v = Int64(raw)
            if v < Int64(0) or v >= Int64(limit):
                return -1
            return Int(v)

    @always_inline
    def _dfm_cpu_moe_x_row[
        LIT: DType,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
    ](
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        p: Int,
        t_dim: Int,
        m_lhs: Int,
    ) -> Int:
        comptime if HAS_LHS_IDX:
            return _dfm_cpu_moe_idx_valid[LIT](lhs_idx_ptr[unsafe_offset=p], m_lhs)
        elif X_DIV_ONE:
            return p if (p >= 0 and p < m_lhs) else -1
        else:
            var r = p // t_dim
            return r if (r >= 0 and r < m_lhs) else -1

    @always_inline
    def _dfm_cpu_zero_row[OT: DType](out_ptr: Pointer[Scalar[OT], MutAnyOrigin], p: Int, n_out: Int):
        var ob = p * n_out
        var j = 0
        while j + 8 <= n_out:
            out_ptr.unsafe_store[width=8](ob + j, SIMD[OT, 8](0))
            j += 8
        while j < n_out:
            out_ptr[unsafe_offset=ob + j] = Scalar[OT](0)
            j += 1

    @no_inline
    def _dfm_cpu_moe_q16_decode[
        XT: DType,
        ST: DType,
        OT: DType,
        BITS: Int,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        wb_ptr: Pointer[UInt8, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        meta_ptr: Pointer[Int64, MutAnyOrigin],
        nv: Int,
        nu: Int,
        n_out: Int,
        k_in: Int,
        num_groups: Int,
        nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ) -> Bool:
        comptime if CompilationTarget.has_neon():
            comptime if CompilationTarget._has_feature["dotprod"]() and (XT == DType.float16 or XT == DType.bfloat16) and (OT == DType.float16 or OT == DType.bfloat16) and (BITS == 4 or BITS == 8) and GROUP_SIZE >= 32 and (GROUP_SIZE % 32) == 0 and GROUP_SIZE <= 256:
                comptime Q16_MAX = Float32(32639.0)
                comptime Q16_LO = SIMD[DType.int32, 8](-32639)
                comptime Q16_HI = SIMD[DType.int32, 8](32639)
                comptime Q16_HALF = SIMD[DType.int32, 8](128)
                comptime Q16_SH = SIMD[DType.int32, 8](8)
                comptime DR_LIMIT = Float32(64.0) if (XT == DType.float16 or OT == DType.float16) else Float32(256.0)
                comptime NEED_VIS = (BITS == 4 and not HAS_BIAS) or (BITS == 8 and HAS_BIAS)
                var half_k = k_in >> 1
                var x_elems = nu * k_in
                var total_grp = nu * num_groups

                var heap_q = _DfmCpuBuf[Int8](2 * x_elems, False)
                var heap_xs = _DfmCpuBuf[Float32](2 * total_grp, False)
                var heap_vis = _DfmCpuBuf[Int32]()
                if heap_q.addr == 0 or heap_xs.addr == 0:
                    _ = heap_q^
                    _ = heap_xs^
                    _ = heap_vis^
                    return False
                var q_base = heap_q.ptr()
                var xs_base = heap_xs.ptr()
                var vis_ptr = xs_base.unsafe_bitcast[Int32]()
                comptime if NEED_VIS:
                    heap_vis = _DfmCpuBuf[Int32](total_grp, False)
                    if heap_vis.addr == 0:
                        _ = heap_q^
                        _ = heap_xs^
                        _ = heap_vis^
                        return False
                    vis_ptr = heap_vis.ptr()

                var xeh_ptr = q_base
                var xoh_ptr = q_base.unsafe_offset(nu * half_k) if BITS == 4 else q_base
                var xel_ptr = q_base.unsafe_offset(2 * nu * half_k) if BITS == 4 else q_base.unsafe_offset(x_elems)
                var xol_ptr = q_base.unsafe_offset(3 * nu * half_k) if BITS == 4 else q_base.unsafe_offset(x_elems)
                var xsc_ptr = xs_base
                var xsum_ptr = xs_base.unsafe_offset(total_grp)

                # meta_ptr layout: [0..31]=valid_p, [32..63]=valid_e, [64..95]=valid_ux, [96..127]=unique_xr
                for u in range(nu):
                    var xr = Int(meta_ptr[unsafe_offset=96 + u])
                    var x_base = xr * k_in
                    var xm_half = u * half_k
                    var xm_grp = u * num_groups
                    for g in range(num_groups):
                        var g_k = g * GROUP_SIZE
                        var amax_v = SIMD[DType.float32, 8](0.0)
                        var xsum_v = SIMD[DType.float32, 8](0.0)
                        var asum_v = SIMD[DType.float32, 8](0.0)
                        var i = 0
                        while i < GROUP_SIZE:
                            var xv = x_ptr.unsafe_load[width=8](x_base + g_k + i).cast[DType.float32]()
                            xsum_v += xv
                            var axv = abs(xv)
                            asum_v += axv
                            amax_v = max(amax_v, axv)
                            i += 8
                        var amax = amax_v.reduce_max()
                        var x_sum = xsum_v.reduce_add()
                        var sum_abs = asum_v.reduce_add()
                        var sum_other = sum_abs - amax
                        var dr_bad = sum_other > Float32(0.0) and Float32(GROUP_SIZE - 1) * amax > DR_LIMIT * sum_other
                        if not dr_bad and amax > Float32(0.0):
                            var qtr_amax = Float32(0.25) * amax
                            var tiny_thresh = amax * Float32(6.103515625e-5)
                            var small_v = SIMD[DType.float32, 8](0.0)
                            var cnt_v = SIMD[DType.float32, 8](0.0)
                            var tiny_any = False
                            var si = 0
                            while si < GROUP_SIZE:
                                var axv = abs(x_ptr.unsafe_load[width=8](x_base + g_k + si).cast[DType.float32]())
                                var pos = axv.gt(SIMD[DType.float32, 8](0.0))
                                var is_sm = pos & axv.lt(qtr_amax)
                                small_v += is_sm.select(axv, SIMD[DType.float32, 8](0.0))
                                cnt_v += is_sm.select(SIMD[DType.float32, 8](1.0), SIMD[DType.float32, 8](0.0))
                                if (pos & axv.lt(tiny_thresh)).reduce_or():
                                    tiny_any = True
                                si += 8
                            var sum_small = small_v.reduce_add()
                            var cnt_small = cnt_v.reduce_add()
                            if tiny_any or (cnt_small > Float32(0.0) and cnt_small * amax > DR_LIMIT * sum_small):
                                dr_bad = True
                        if (
                            not (x_sum == x_sum)
                            or not (amax == amax)
                            or not (sum_abs == sum_abs)
                            or amax > Float32(32768.0)
                            or (amax > Float32(0.0) and amax < Float32(1.0e-30))
                            or dr_bad
                        ):
                            _ = heap_q^
                            _ = heap_xs^
                            _ = heap_vis^
                            return False
                        var x_sc = amax / Q16_MAX if amax > Float32(0.0) else Float32(0.0)
                        var inv = Q16_MAX / amax if amax > Float32(0.0) else Float32(0.0)
                        xsc_ptr[unsafe_offset=xm_grp + g] = x_sc
                        xsum_ptr[unsafe_offset=xm_grp + g] = x_sum

                        comptime if BITS == 4:
                            var vis_v = SIMD[DType.int32, 8](0)
                            var j = 0
                            while j < GROUP_SIZE:
                                var v0 = x_ptr.unsafe_load[width=8](x_base + g_k + j).cast[DType.float32]()
                                var v1 = x_ptr.unsafe_load[width=8](x_base + g_k + j + 8).cast[DType.float32]()
                                var dd0 = v0.deinterleave()
                                var dd1 = v1.deinterleave()
                                var ve = dd0[0].join(dd1[0]) * inv
                                var vo = dd0[1].join(dd1[1]) * inv
                                var ae = ve.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                var ao = vo.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                var vie = min(max((ve + ae).cast[DType.int32](), Q16_LO), Q16_HI)
                                var vio = min(max((vo + ao).cast[DType.int32](), Q16_LO), Q16_HI)
                                comptime if NEED_VIS:
                                    vis_v += vie + vio
                                var he = (vie + Q16_HALF) >> Q16_SH
                                var le = vie - (he << Q16_SH)
                                var ho = (vio + Q16_HALF) >> Q16_SH
                                var lo = vio - (ho << Q16_SH)
                                var boff = (g_k + j) >> 1
                                xeh_ptr.unsafe_store[width=8](xm_half + boff, he.cast[DType.int8]())
                                xel_ptr.unsafe_store[width=8](xm_half + boff, le.cast[DType.int8]())
                                xoh_ptr.unsafe_store[width=8](xm_half + boff, ho.cast[DType.int8]())
                                xol_ptr.unsafe_store[width=8](xm_half + boff, lo.cast[DType.int8]())
                                j += 16
                            comptime if NEED_VIS:
                                vis_ptr[unsafe_offset=xm_grp + g] = vis_v.reduce_add()
                        else:
                            var vis_v = SIMD[DType.int32, 8](0)
                            var j = 0
                            while j < GROUP_SIZE:
                                var vf = x_ptr.unsafe_load[width=8](x_base + g_k + j).cast[DType.float32]() * inv
                                var af = vf.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                var vi = min(max((vf + af).cast[DType.int32](), Q16_LO), Q16_HI)
                                comptime if NEED_VIS:
                                    vis_v += vi
                                var hi = (vi + Q16_HALF) >> Q16_SH
                                var lo = vi - (hi << Q16_SH)
                                xeh_ptr.unsafe_store[width=8](u * k_in + g_k + j, hi.cast[DType.int8]())
                                xel_ptr.unsafe_store[width=8](u * k_in + g_k + j, lo.cast[DType.int8]())
                                j += 8
                            comptime if NEED_VIS:
                                vis_ptr[unsafe_offset=xm_grp + g] = vis_v.reduce_add()

                var n_blks = (n_out + 15) >> 4
                var total_tasks = nv * n_blks
                var da = stack_allocation[17, Int64]()
                da[unsafe_offset=0] = Int64(Int(xeh_ptr))
                da[unsafe_offset=1] = Int64(Int(xoh_ptr))
                da[unsafe_offset=2] = Int64(Int(xel_ptr))
                da[unsafe_offset=3] = Int64(Int(xol_ptr))
                da[unsafe_offset=4] = Int64(Int(xsc_ptr))
                da[unsafe_offset=5] = Int64(Int(xsum_ptr))
                da[unsafe_offset=6] = Int64(Int(wb_ptr))
                da[unsafe_offset=7] = Int64(Int(s_ptr))
                da[unsafe_offset=8] = Int64(Int(b_ptr))
                da[unsafe_offset=9] = Int64(Int(out_ptr))
                da[unsafe_offset=10] = Int64(Int(meta_ptr))
                da[unsafe_offset=11] = Int64(n_out)
                da[unsafe_offset=12] = Int64(k_in)
                da[unsafe_offset=13] = Int64(num_groups)
                da[unsafe_offset=14] = Int64(n_blks)
                da[unsafe_offset=15] = Int64(Int(vis_ptr))
                da[unsafe_offset=16] = Int64(0)
                var da_p = da.unsafe_origin_cast[MutAnyOrigin]()

                def _moe_q16_dec_cb(ts64: Int64, te64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                    comptime MASK0F = SIMD[DType.uint8, 16](0x0F)
                    comptime SH4 = SIMD[DType.uint8, 16](4)
                    comptime X80 = SIMD[DType.uint8, 16](0x80)
                    var xeh_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                    var xoh_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                    var xel_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
                    var xol_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
                    var xsc_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=4]))
                    var xs_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=5]))
                    var wbp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=6]))
                    var sp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=7]))
                    var bp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=8]))
                    var op = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=9]))
                    var mp = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=10]))
                    var no = Int(ua[unsafe_offset=11])
                    var ki = Int(ua[unsafe_offset=12])
                    var ng = Int(ua[unsafe_offset=13])
                    var nb = Int(ua[unsafe_offset=14])
                    var vis_p = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=15]))
                    var hk = ki >> 1
                    var wb_exp_stride = no * (hk if BITS == 4 else ki)
                    var s_exp_stride = no * ng

                    for task in range(Int(ts64), Int(te64)):
                        var vi = task // nb
                        var blk = task - vi * nb
                        var n_start = blk << 4
                        var n_end = min(no, n_start + 16)
                        var p_id = Int(mp[unsafe_offset=vi])
                        var e_id = Int(mp[unsafe_offset=32 + vi])
                        var u_id = Int(mp[unsafe_offset=64 + vi])
                        var wb_e = e_id * wb_exp_stride
                        var s_e = e_id * s_exp_stride
                        var xm_half = u_id * hk
                        var xm_k = u_id * ki
                        var xm_grp = u_id * ng
                        var n = n_start

                        while n + 4 <= n_end:
                            var g0 = s_e + n * ng
                            var g1 = s_e + (n + 1) * ng
                            var g2 = s_e + (n + 2) * ng
                            var g3 = s_e + (n + 3) * ng
                            var acc0 = Float32(0.0)
                            var acc1 = Float32(0.0)
                            var acc2 = Float32(0.0)
                            var acc3 = Float32(0.0)
                            comptime if BITS == 4:
                                var wb0 = wb_e + n * hk
                                var wb1 = wb_e + (n + 1) * hk
                                var wb2 = wb_e + (n + 2) * hk
                                var wb3 = wb_e + (n + 3) * hk
                                for g in range(ng):
                                    var g_boff = g * (GROUP_SIZE >> 1)
                                    var h00 = SIMD[DType.int32, 4](0); var h01 = SIMD[DType.int32, 4](0)
                                    var l00 = SIMD[DType.int32, 4](0); var l01 = SIMD[DType.int32, 4](0)
                                    var h10 = SIMD[DType.int32, 4](0); var h11 = SIMD[DType.int32, 4](0)
                                    var l10 = SIMD[DType.int32, 4](0); var l11 = SIMD[DType.int32, 4](0)
                                    var h20 = SIMD[DType.int32, 4](0); var h21 = SIMD[DType.int32, 4](0)
                                    var l20 = SIMD[DType.int32, 4](0); var l21 = SIMD[DType.int32, 4](0)
                                    var h30 = SIMD[DType.int32, 4](0); var h31 = SIMD[DType.int32, 4](0)
                                    var l30 = SIMD[DType.int32, 4](0); var l31 = SIMD[DType.int32, 4](0)
                                    var i = 0
                                    while i < (GROUP_SIZE >> 1):
                                        var boff = g_boff + i
                                        var xeh = xeh_p.unsafe_load[width=16](xm_half + boff)
                                        var xoh = xoh_p.unsafe_load[width=16](xm_half + boff)
                                        var xel = xel_p.unsafe_load[width=16](xm_half + boff)
                                        var xol = xol_p.unsafe_load[width=16](xm_half + boff)

                                        var b0 = wbp.unsafe_load[width=16](wb0 + boff)
                                        var q0e = (b0 & MASK0F).cast[DType.int8]()
                                        var q0o = (b0 >> SH4).cast[DType.int8]()
                                        h00 = _dfm_arm64_sdot(h00, xeh, q0e); h01 = _dfm_arm64_sdot(h01, xoh, q0o)
                                        l00 = _dfm_arm64_sdot(l00, xel, q0e); l01 = _dfm_arm64_sdot(l01, xol, q0o)

                                        var b1 = wbp.unsafe_load[width=16](wb1 + boff)
                                        var q1e = (b1 & MASK0F).cast[DType.int8]()
                                        var q1o = (b1 >> SH4).cast[DType.int8]()
                                        h10 = _dfm_arm64_sdot(h10, xeh, q1e); h11 = _dfm_arm64_sdot(h11, xoh, q1o)
                                        l10 = _dfm_arm64_sdot(l10, xel, q1e); l11 = _dfm_arm64_sdot(l11, xol, q1o)

                                        var b2 = wbp.unsafe_load[width=16](wb2 + boff)
                                        var q2e = (b2 & MASK0F).cast[DType.int8]()
                                        var q2o = (b2 >> SH4).cast[DType.int8]()
                                        h20 = _dfm_arm64_sdot(h20, xeh, q2e); h21 = _dfm_arm64_sdot(h21, xoh, q2o)
                                        l20 = _dfm_arm64_sdot(l20, xel, q2e); l21 = _dfm_arm64_sdot(l21, xol, q2o)

                                        var b3 = wbp.unsafe_load[width=16](wb3 + boff)
                                        var q3e = (b3 & MASK0F).cast[DType.int8]()
                                        var q3o = (b3 >> SH4).cast[DType.int8]()
                                        h30 = _dfm_arm64_sdot(h30, xeh, q3e); h31 = _dfm_arm64_sdot(h31, xoh, q3o)
                                        l30 = _dfm_arm64_sdot(l30, xel, q3e); l31 = _dfm_arm64_sdot(l31, xol, q3o)
                                        i += 16

                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var q0 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h00 + h01, l00 + l01, vis)
                                    var q1 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h10 + h11, l10 + l11, vis)
                                    var q2 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h20 + h21, l20 + l21, vis)
                                    var q3 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h30 + h31, l30 + l31, vis)
                                    var x_sc = xsc_p[unsafe_offset=xm_grp + g]
                                    var sc0 = Float32(sp[unsafe_offset=g0 + g])
                                    var sc1 = Float32(sp[unsafe_offset=g1 + g])
                                    var sc2 = Float32(sp[unsafe_offset=g2 + g])
                                    var sc3 = Float32(sp[unsafe_offset=g3 + g])
                                    comptime if HAS_BIAS:
                                        var x_sum = xs_p[unsafe_offset=xm_grp + g]
                                        acc0 += sc0 * (x_sc * q0) + Float32(bp[unsafe_offset=g0 + g]) * x_sum
                                        acc1 += sc1 * (x_sc * q1) + Float32(bp[unsafe_offset=g1 + g]) * x_sum
                                        acc2 += sc2 * (x_sc * q2) + Float32(bp[unsafe_offset=g2 + g]) * x_sum
                                        acc3 += sc3 * (x_sc * q3) + Float32(bp[unsafe_offset=g3 + g]) * x_sum
                                    else:
                                        acc0 += sc0 * (x_sc * q0)
                                        acc1 += sc1 * (x_sc * q1)
                                        acc2 += sc2 * (x_sc * q2)
                                        acc3 += sc3 * (x_sc * q3)
                            else:
                                var wb0 = wb_e + n * ki
                                var wb1 = wb_e + (n + 1) * ki
                                var wb2 = wb_e + (n + 2) * ki
                                var wb3 = wb_e + (n + 3) * ki
                                for g in range(ng):
                                    var g_k = g * GROUP_SIZE
                                    var h00 = SIMD[DType.int32, 4](0); var h01 = SIMD[DType.int32, 4](0)
                                    var l00 = SIMD[DType.int32, 4](0); var l01 = SIMD[DType.int32, 4](0)
                                    var h10 = SIMD[DType.int32, 4](0); var h11 = SIMD[DType.int32, 4](0)
                                    var l10 = SIMD[DType.int32, 4](0); var l11 = SIMD[DType.int32, 4](0)
                                    var h20 = SIMD[DType.int32, 4](0); var h21 = SIMD[DType.int32, 4](0)
                                    var l20 = SIMD[DType.int32, 4](0); var l21 = SIMD[DType.int32, 4](0)
                                    var h30 = SIMD[DType.int32, 4](0); var h31 = SIMD[DType.int32, 4](0)
                                    var l30 = SIMD[DType.int32, 4](0); var l31 = SIMD[DType.int32, 4](0)
                                    var i = 0
                                    while i < GROUP_SIZE:
                                        var xh0 = xeh_p.unsafe_load[width=16](xm_k + g_k + i)
                                        var xh1 = xeh_p.unsafe_load[width=16](xm_k + g_k + i + 16)
                                        var xl0 = xel_p.unsafe_load[width=16](xm_k + g_k + i)
                                        var xl1 = xel_p.unsafe_load[width=16](xm_k + g_k + i + 16)

                                        var q0a = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb0 + g_k + i) ^ X80)
                                        var q0b = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb0 + g_k + i + 16) ^ X80)
                                        h00 = _dfm_arm64_sdot(h00, xh0, q0a); h01 = _dfm_arm64_sdot(h01, xh1, q0b)
                                        l00 = _dfm_arm64_sdot(l00, xl0, q0a); l01 = _dfm_arm64_sdot(l01, xl1, q0b)

                                        var q1a = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb1 + g_k + i) ^ X80)
                                        var q1b = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb1 + g_k + i + 16) ^ X80)
                                        h10 = _dfm_arm64_sdot(h10, xh0, q1a); h11 = _dfm_arm64_sdot(h11, xh1, q1b)
                                        l10 = _dfm_arm64_sdot(l10, xl0, q1a); l11 = _dfm_arm64_sdot(l11, xl1, q1b)

                                        var q2a = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb2 + g_k + i) ^ X80)
                                        var q2b = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb2 + g_k + i + 16) ^ X80)
                                        h20 = _dfm_arm64_sdot(h20, xh0, q2a); h21 = _dfm_arm64_sdot(h21, xh1, q2b)
                                        l20 = _dfm_arm64_sdot(l20, xl0, q2a); l21 = _dfm_arm64_sdot(l21, xl1, q2b)

                                        var q3a = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb3 + g_k + i) ^ X80)
                                        var q3b = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](wb3 + g_k + i + 16) ^ X80)
                                        h30 = _dfm_arm64_sdot(h30, xh0, q3a); h31 = _dfm_arm64_sdot(h31, xh1, q3b)
                                        l30 = _dfm_arm64_sdot(l30, xl0, q3a); l31 = _dfm_arm64_sdot(l31, xl1, q3b)
                                        i += 32

                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var q0 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h00 + h01, l00 + l01, vis)
                                    var q1 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h10 + h11, l10 + l11, vis)
                                    var q2 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h20 + h21, l20 + l21, vis)
                                    var q3 = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h30 + h31, l30 + l31, vis)
                                    var x_sc = xsc_p[unsafe_offset=xm_grp + g]
                                    var sc0 = Float32(sp[unsafe_offset=g0 + g])
                                    var sc1 = Float32(sp[unsafe_offset=g1 + g])
                                    var sc2 = Float32(sp[unsafe_offset=g2 + g])
                                    var sc3 = Float32(sp[unsafe_offset=g3 + g])
                                    comptime if HAS_BIAS:
                                        var x_sum = xs_p[unsafe_offset=xm_grp + g]
                                        acc0 += sc0 * (x_sc * q0) + Float32(bp[unsafe_offset=g0 + g]) * x_sum
                                        acc1 += sc1 * (x_sc * q1) + Float32(bp[unsafe_offset=g1 + g]) * x_sum
                                        acc2 += sc2 * (x_sc * q2) + Float32(bp[unsafe_offset=g2 + g]) * x_sum
                                        acc3 += sc3 * (x_sc * q3) + Float32(bp[unsafe_offset=g3 + g]) * x_sum
                                    else:
                                        acc0 += sc0 * (x_sc * q0)
                                        acc1 += sc1 * (x_sc * q1)
                                        acc2 += sc2 * (x_sc * q2)
                                        acc3 += sc3 * (x_sc * q3)
                            var ob = p_id * no + n
                            op[unsafe_offset=ob + 0] = Scalar[OT](acc0)
                            op[unsafe_offset=ob + 1] = Scalar[OT](acc1)
                            op[unsafe_offset=ob + 2] = Scalar[OT](acc2)
                            op[unsafe_offset=ob + 3] = Scalar[OT](acc3)
                            n += 4

                        while n < n_end:
                            var w_g_base = s_e + n * ng
                            var acc = Float32(0.0)
                            comptime if BITS == 4:
                                var w_b_base = wb_e + n * hk
                                for g in range(ng):
                                    var g_boff = g * (GROUP_SIZE >> 1)
                                    var h0 = SIMD[DType.int32, 4](0); var h1 = SIMD[DType.int32, 4](0)
                                    var l0 = SIMD[DType.int32, 4](0); var l1 = SIMD[DType.int32, 4](0)
                                    var i = 0
                                    while i < (GROUP_SIZE >> 1):
                                        var boff = g_boff + i
                                        var b = wbp.unsafe_load[width=16](w_b_base + boff)
                                        var qe = (b & MASK0F).cast[DType.int8]()
                                        var qo = (b >> SH4).cast[DType.int8]()
                                        h0 = _dfm_arm64_sdot(h0, xeh_p.unsafe_load[width=16](xm_half + boff), qe)
                                        h1 = _dfm_arm64_sdot(h1, xoh_p.unsafe_load[width=16](xm_half + boff), qo)
                                        l0 = _dfm_arm64_sdot(l0, xel_p.unsafe_load[width=16](xm_half + boff), qe)
                                        l1 = _dfm_arm64_sdot(l1, xol_p.unsafe_load[width=16](xm_half + boff), qo)
                                        i += 16
                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var qv = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h0 + h1, l0 + l1, vis)
                                    var x_sc = xsc_p[unsafe_offset=xm_grp + g]
                                    var sc = Float32(sp[unsafe_offset=w_g_base + g])
                                    comptime if HAS_BIAS:
                                        acc += sc * (x_sc * qv) + Float32(bp[unsafe_offset=w_g_base + g]) * xs_p[unsafe_offset=xm_grp + g]
                                    else:
                                        acc += sc * (x_sc * qv)
                            else:
                                var w_b_base = wb_e + n * ki
                                for g in range(ng):
                                    var g_k = g * GROUP_SIZE
                                    var h0 = SIMD[DType.int32, 4](0); var h1 = SIMD[DType.int32, 4](0)
                                    var l0 = SIMD[DType.int32, 4](0); var l1 = SIMD[DType.int32, 4](0)
                                    var i = 0
                                    while i < GROUP_SIZE:
                                        var qa = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](w_b_base + g_k + i) ^ X80)
                                        var qb = bitcast[DType.int8, 16](wbp.unsafe_load[width=16](w_b_base + g_k + i + 16) ^ X80)
                                        h0 = _dfm_arm64_sdot(h0, xeh_p.unsafe_load[width=16](xm_k + g_k + i), qa)
                                        h1 = _dfm_arm64_sdot(h1, xeh_p.unsafe_load[width=16](xm_k + g_k + i + 16), qb)
                                        l0 = _dfm_arm64_sdot(l0, xel_p.unsafe_load[width=16](xm_k + g_k + i), qa)
                                        l1 = _dfm_arm64_sdot(l1, xel_p.unsafe_load[width=16](xm_k + g_k + i + 16), qb)
                                        i += 32
                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var qv = _dfm_qmm_combine_q16_scalar[BITS, HAS_BIAS](h0 + h1, l0 + l1, vis)
                                    var x_sc = xsc_p[unsafe_offset=xm_grp + g]
                                    var sc = Float32(sp[unsafe_offset=w_g_base + g])
                                    comptime if HAS_BIAS:
                                        acc += sc * (x_sc * qv) + Float32(bp[unsafe_offset=w_g_base + g]) * xs_p[unsafe_offset=xm_grp + g]
                                    else:
                                        acc += sc * (x_sc * qv)
                            op[unsafe_offset=p_id * no + n] = Scalar[OT](acc)
                            n += 1

                if total_tasks >= 2 and nw > 1:
                    var chunk = max(1, total_tasks // (nw * 4))
                    _dfm_cpu_par_range(par_fn, par_ctx, total_tasks, chunk, min(nw, max(1, (total_tasks + chunk - 1) // chunk)), _moe_q16_dec_cb, da_p)
                else:
                    _moe_q16_dec_cb(0, Int64(total_tasks), da_p)

                _ = heap_q^
                _ = heap_xs^
                _ = heap_vis^
                return True
            else:
                return False
        elif CompilationTarget.is_x86() and CompilationTarget.has_avx2():
            comptime if (XT == DType.float16 or XT == DType.bfloat16) and (OT == DType.float16 or OT == DType.bfloat16) and (BITS == 4 or BITS == 8) and (GROUP_SIZE == 32 or GROUP_SIZE == 64 or GROUP_SIZE == 128 or GROUP_SIZE == 256):
                comptime HAS_VNNI_512 = CompilationTarget.has_avx512f() and CompilationTarget._has_feature["avx512vnni"]()
                comptime HAS_VNNI_256 = CompilationTarget._has_feature["avxvnni"]() or (
                    CompilationTarget._has_feature["avx512vnni"]()
                    and CompilationTarget._has_feature["avx512vl"]()
                )
                comptime HAS_VNNI = HAS_VNNI_512 or HAS_VNNI_256
                comptime USE_VNNI_512 = HAS_VNNI_512 and (
                    (BITS == 8 and GROUP_SIZE >= 64)
                    or (BITS == 4 and GROUP_SIZE >= 128)
                )
                comptime USE_W8_I16_AVX2 = (BITS == 8) and (not HAS_VNNI)
                comptime Q16_MAX = Float32(32639.0)
                comptime Q16_LO = SIMD[DType.int32, 8](-32639)
                comptime Q16_HI = SIMD[DType.int32, 8](32639)
                comptime Q16_HALF = SIMD[DType.int32, 8](128)
                comptime Q16_SH = SIMD[DType.int32, 8](8)
                comptime DR_LIMIT = Float32(64.0) if (XT == DType.float16 or OT == DType.float16) else Float32(256.0)
                comptime NEED_VIS = not HAS_BIAS
                var half_k = k_in >> 1
                var x_elems = nu * k_in
                var total_grp = nu * num_groups

                var heap_q = _DfmCpuBuf[Int8](2 * x_elems, False)
                var heap_xs = _DfmCpuBuf[Float32](2 * total_grp, False)
                var heap_vis = _DfmCpuBuf[Int32]()
                if heap_q.addr == 0 or heap_xs.addr == 0:
                    _ = heap_q^
                    _ = heap_xs^
                    _ = heap_vis^
                    return False
                var q_base = heap_q.ptr()
                var xs_base = heap_xs.ptr()
                var vis_ptr = xs_base.unsafe_bitcast[Int32]()
                comptime if NEED_VIS:
                    heap_vis = _DfmCpuBuf[Int32](total_grp, False)
                    if heap_vis.addr == 0:
                        _ = heap_q^
                        _ = heap_xs^
                        _ = heap_vis^
                        return False
                    vis_ptr = heap_vis.ptr()

                var xeh_ptr = q_base
                var xoh_ptr = q_base.unsafe_offset(nu * half_k) if BITS == 4 else q_base
                var xel_ptr = q_base.unsafe_offset(2 * nu * half_k) if BITS == 4 else q_base.unsafe_offset(x_elems)
                var xol_ptr = q_base.unsafe_offset(3 * nu * half_k) if BITS == 4 else q_base.unsafe_offset(x_elems)
                var x16_ptr = q_base.unsafe_bitcast[Int16]()
                var xsc_ptr = xs_base
                var xsum_ptr = xs_base.unsafe_offset(total_grp)

                # meta_ptr layout: [0..31]=valid_p, [32..63]=valid_e, [64..95]=valid_ux, [96..127]=unique_xr
                for u in range(nu):
                    var xr = Int(meta_ptr[unsafe_offset=96 + u])
                    var x_base = xr * k_in
                    var xm_half = u * half_k
                    var xm_grp = u * num_groups
                    for g in range(num_groups):
                        var g_k = g * GROUP_SIZE
                        var amax_v = SIMD[DType.float32, 8](0.0)
                        var xsum_v = SIMD[DType.float32, 8](0.0)
                        var asum_v = SIMD[DType.float32, 8](0.0)
                        var i = 0
                        while i < GROUP_SIZE:
                            var xv = x_ptr.unsafe_load[width=8](x_base + g_k + i).cast[DType.float32]()
                            xsum_v += xv
                            var axv = abs(xv)
                            asum_v += axv
                            amax_v = max(amax_v, axv)
                            i += 8
                        var amax = amax_v.reduce_max()
                        var x_sum = xsum_v.reduce_add()
                        var sum_abs = asum_v.reduce_add()
                        var sum_other = sum_abs - amax
                        var dr_bad = sum_other > Float32(0.0) and Float32(GROUP_SIZE - 1) * amax > DR_LIMIT * sum_other
                        if not dr_bad and amax > Float32(0.0):
                            var qtr_amax = Float32(0.25) * amax
                            var tiny_thresh = amax * Float32(6.103515625e-5)
                            var small_v = SIMD[DType.float32, 8](0.0)
                            var cnt_v = SIMD[DType.float32, 8](0.0)
                            var tiny_any = False
                            var si = 0
                            while si < GROUP_SIZE:
                                var axv = abs(x_ptr.unsafe_load[width=8](x_base + g_k + si).cast[DType.float32]())
                                var pos = axv.gt(SIMD[DType.float32, 8](0.0))
                                var is_sm = pos & axv.lt(qtr_amax)
                                small_v += is_sm.select(axv, SIMD[DType.float32, 8](0.0))
                                cnt_v += is_sm.select(SIMD[DType.float32, 8](1.0), SIMD[DType.float32, 8](0.0))
                                if (pos & axv.lt(tiny_thresh)).reduce_or():
                                    tiny_any = True
                                si += 8
                            var sum_small = small_v.reduce_add()
                            var cnt_small = cnt_v.reduce_add()
                            if tiny_any or (cnt_small > Float32(0.0) and cnt_small * amax > DR_LIMIT * sum_small):
                                dr_bad = True
                        if (
                            not (x_sum == x_sum)
                            or not (amax == amax)
                            or not (sum_abs == sum_abs)
                            or amax > Float32(32768.0)
                            or (amax > Float32(0.0) and amax < Float32(1.0e-30))
                            or dr_bad
                        ):
                            _ = heap_q^
                            _ = heap_xs^
                            _ = heap_vis^
                            return False
                        var x_sc = amax / Q16_MAX if amax > Float32(0.0) else Float32(0.0)
                        var inv = Q16_MAX / amax if amax > Float32(0.0) else Float32(0.0)
                        xsc_ptr[unsafe_offset=xm_grp + g] = x_sc
                        xsum_ptr[unsafe_offset=xm_grp + g] = x_sum

                        comptime if BITS == 4:
                            var vis_v = SIMD[DType.int32, 8](0)
                            var j = 0
                            while j < GROUP_SIZE:
                                var v0 = x_ptr.unsafe_load[width=8](x_base + g_k + j).cast[DType.float32]()
                                var v1 = x_ptr.unsafe_load[width=8](x_base + g_k + j + 8).cast[DType.float32]()
                                var dd0 = v0.deinterleave()
                                var dd1 = v1.deinterleave()
                                var ve = dd0[0].join(dd1[0]) * inv
                                var vo = dd0[1].join(dd1[1]) * inv
                                var ae = ve.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                var ao = vo.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                var vie = min(max((ve + ae).cast[DType.int32](), Q16_LO), Q16_HI)
                                var vio = min(max((vo + ao).cast[DType.int32](), Q16_LO), Q16_HI)
                                comptime if NEED_VIS:
                                    vis_v += vie + vio
                                var he = (vie + Q16_HALF) >> Q16_SH
                                var le = vie - (he << Q16_SH)
                                var ho = (vio + Q16_HALF) >> Q16_SH
                                var lo = vio - (ho << Q16_SH)
                                var boff = (g_k + j) >> 1
                                xeh_ptr.unsafe_store[width=8](xm_half + boff, he.cast[DType.int8]())
                                xel_ptr.unsafe_store[width=8](xm_half + boff, le.cast[DType.int8]())
                                xoh_ptr.unsafe_store[width=8](xm_half + boff, ho.cast[DType.int8]())
                                xol_ptr.unsafe_store[width=8](xm_half + boff, lo.cast[DType.int8]())
                                j += 16
                            comptime if NEED_VIS:
                                vis_ptr[unsafe_offset=xm_grp + g] = vis_v.reduce_add()
                        elif USE_W8_I16_AVX2:
                            var vis_v = SIMD[DType.int32, 8](0)
                            var j = 0
                            while j < GROUP_SIZE:
                                var vf = x_ptr.unsafe_load[width=8](x_base + g_k + j).cast[DType.float32]() * inv
                                var af = vf.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                var vi = min(max((vf + af).cast[DType.int32](), Q16_LO), Q16_HI)
                                comptime if NEED_VIS:
                                    vis_v += vi
                                x16_ptr.unsafe_store[width=8](u * k_in + g_k + j, vi.cast[DType.int16]())
                                j += 8
                            comptime if NEED_VIS:
                                vis_ptr[unsafe_offset=xm_grp + g] = vis_v.reduce_add()
                        else:
                            var vis_v = SIMD[DType.int32, 8](0)
                            var j = 0
                            while j < GROUP_SIZE:
                                var vf = x_ptr.unsafe_load[width=8](x_base + g_k + j).cast[DType.float32]() * inv
                                var af = vf.ge(Float32(0.0)).select(SIMD[DType.float32, 8](0.5), SIMD[DType.float32, 8](-0.5))
                                var vi = min(max((vf + af).cast[DType.int32](), Q16_LO), Q16_HI)
                                comptime if NEED_VIS:
                                    vis_v += vi
                                var hi = (vi + Q16_HALF) >> Q16_SH
                                var lo = vi - (hi << Q16_SH)
                                xeh_ptr.unsafe_store[width=8](u * k_in + g_k + j, hi.cast[DType.int8]())
                                xel_ptr.unsafe_store[width=8](u * k_in + g_k + j, lo.cast[DType.int8]())
                                j += 8
                            comptime if NEED_VIS:
                                vis_ptr[unsafe_offset=xm_grp + g] = vis_v.reduce_add()

                var n_blks = (n_out + 15) >> 4
                var total_tasks = nv * n_blks
                var da = stack_allocation[17, Int64]()
                da[unsafe_offset=0] = Int64(Int(xeh_ptr))
                da[unsafe_offset=1] = Int64(Int(xoh_ptr))
                da[unsafe_offset=2] = Int64(Int(xel_ptr))
                da[unsafe_offset=3] = Int64(Int(xol_ptr))
                da[unsafe_offset=4] = Int64(Int(xsc_ptr))
                da[unsafe_offset=5] = Int64(Int(xsum_ptr))
                da[unsafe_offset=6] = Int64(Int(wb_ptr))
                da[unsafe_offset=7] = Int64(Int(s_ptr))
                da[unsafe_offset=8] = Int64(Int(b_ptr))
                da[unsafe_offset=9] = Int64(Int(out_ptr))
                da[unsafe_offset=10] = Int64(Int(meta_ptr))
                da[unsafe_offset=11] = Int64(n_out)
                da[unsafe_offset=12] = Int64(k_in)
                da[unsafe_offset=13] = Int64(num_groups)
                da[unsafe_offset=14] = Int64(n_blks)
                da[unsafe_offset=15] = Int64(Int(vis_ptr))
                da[unsafe_offset=16] = Int64(0)
                var da_p = da.unsafe_origin_cast[MutAnyOrigin]()

                def _moe_q16_x86_dec_cb(ts64: Int64, te64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                    comptime MASK0F_16 = SIMD[DType.uint8, 16](0x0F)
                    comptime SH4_16 = SIMD[DType.uint8, 16](4)
                    comptime MASK0F_32 = SIMD[DType.uint8, 32](0x0F)
                    comptime SH4_32 = SIMD[DType.uint8, 32](4)
                    comptime MASK0F_64 = SIMD[DType.uint8, 64](0x0F)
                    comptime SH4_64 = SIMD[DType.uint8, 64](4)
                    comptime Z8 = SIMD[DType.int32, 8](0)
                    comptime Z16 = SIMD[DType.int32, 16](0)
                    comptime SH8 = SIMD[DType.int32, 8](8)
                    comptime SH8_16 = SIMD[DType.int32, 16](8)
                    comptime ONES16 = SIMD[DType.int16, 16](1)
                    var xeh_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                    var xoh_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                    var xel_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
                    var xol_p = Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
                    var x16_p = xeh_p.unsafe_bitcast[Int16]()
                    var xsc_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=4]))
                    var xs_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=5]))
                    var wbp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=6]))
                    var sp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=7]))
                    var bp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=8]))
                    var op = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=9]))
                    var mp = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=10]))
                    var no = Int(ua[unsafe_offset=11])
                    var ki = Int(ua[unsafe_offset=12])
                    var ng = Int(ua[unsafe_offset=13])
                    var nb = Int(ua[unsafe_offset=14])
                    var vis_p = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=15]))
                    var hk = ki >> 1
                    var wb_exp_stride = no * (hk if BITS == 4 else ki)
                    var s_exp_stride = no * ng

                    for task in range(Int(ts64), Int(te64)):
                        var vi = task // nb
                        var blk = task - vi * nb
                        var n_start = blk << 4
                        var n_end = min(no, n_start + 16)
                        var p_id = Int(mp[unsafe_offset=vi])
                        var e_id = Int(mp[unsafe_offset=32 + vi])
                        var u_id = Int(mp[unsafe_offset=64 + vi])
                        var wb_e = e_id * wb_exp_stride
                        var s_e = e_id * s_exp_stride
                        var xm_half = u_id * hk
                        var xm_k = u_id * ki
                        var xm_grp = u_id * ng
                        var n = n_start

                        while n + 4 <= n_end:
                            var g0 = s_e + n * ng
                            var g1 = s_e + (n + 1) * ng
                            var g2 = s_e + (n + 2) * ng
                            var g3 = s_e + (n + 3) * ng
                            var acc_v = SIMD[DType.float32, 4](0.0)
                            comptime if BITS == 4:
                                var wb0 = wb_e + n * hk
                                var wb1 = wb_e + (n + 1) * hk
                                var wb2 = wb_e + (n + 2) * hk
                                var wb3 = wb_e + (n + 3) * hk
                                for g in range(ng):
                                    var g_boff = g * (GROUP_SIZE >> 1)
                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var qv: SIMD[DType.float32, 4]
                                    comptime if GROUP_SIZE == 32:
                                        var xh32 = xeh_p.unsafe_load[width=16](xm_half + g_boff).join(xoh_p.unsafe_load[width=16](xm_half + g_boff))
                                        var xl32 = xel_p.unsafe_load[width=16](xm_half + g_boff).join(xol_p.unsafe_load[width=16](xm_half + g_boff))
                                        var b0 = wbp.unsafe_load[width=16](wb0 + g_boff)
                                        var b1 = wbp.unsafe_load[width=16](wb1 + g_boff)
                                        var b2 = wbp.unsafe_load[width=16](wb2 + g_boff)
                                        var b3 = wbp.unsafe_load[width=16](wb3 + g_boff)
                                        var q0 = (b0 & MASK0F_16).join(b0 >> SH4_16)
                                        var q1 = (b1 & MASK0F_16).join(b1 >> SH4_16)
                                        var q2 = (b2 & MASK0F_16).join(b2 >> SH4_16)
                                        var q3 = (b3 & MASK0F_16).join(b3 >> SH4_16)
                                        var a0: SIMD[DType.int32, 8]
                                        var a1: SIMD[DType.int32, 8]
                                        var a2: SIMD[DType.int32, 8]
                                        var a3: SIMD[DType.int32, 8]
                                        comptime if HAS_VNNI:
                                            a0 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q0, xh32) << SH8, q0, xl32)
                                            a1 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q1, xh32) << SH8, q1, xl32)
                                            a2 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q2, xh32) << SH8, q2, xl32)
                                            a3 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q3, xh32) << SH8, q3, xl32)
                                        else:
                                            a0 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q0, xh32), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q0, xl32), ONES16)
                                            a1 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q1, xh32), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q1, xl32), ONES16)
                                            a2 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q2, xh32), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q2, xl32), ONES16)
                                            a3 = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q3, xh32), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q3, xl32), ONES16)
                                        qv = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a0, a1, a2, a3, vis)
                                    elif USE_VNNI_512:
                                        var h0 = Z16; var l0 = Z16
                                        var h1 = Z16; var l1 = Z16
                                        var h2 = Z16; var l2 = Z16
                                        var h3 = Z16; var l3 = Z16
                                        var i = 0
                                        while i < (GROUP_SIZE >> 1):
                                            var boff = g_boff + i
                                            var xeh = xeh_p.unsafe_load[width=64](xm_half + boff)
                                            var xoh = xoh_p.unsafe_load[width=64](xm_half + boff)
                                            var xel = xel_p.unsafe_load[width=64](xm_half + boff)
                                            var xol = xol_p.unsafe_load[width=64](xm_half + boff)
                                            var b0 = wbp.unsafe_load[width=64](wb0 + boff)
                                            var q0e = b0 & MASK0F_64; var q0o = b0 >> SH4_64
                                            h0 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(h0, q0e, xeh), q0o, xoh)
                                            l0 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(l0, q0e, xel), q0o, xol)
                                            var b1 = wbp.unsafe_load[width=64](wb1 + boff)
                                            var q1e = b1 & MASK0F_64; var q1o = b1 >> SH4_64
                                            h1 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(h1, q1e, xeh), q1o, xoh)
                                            l1 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(l1, q1e, xel), q1o, xol)
                                            var b2 = wbp.unsafe_load[width=64](wb2 + boff)
                                            var q2e = b2 & MASK0F_64; var q2o = b2 >> SH4_64
                                            h2 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(h2, q2e, xeh), q2o, xoh)
                                            l2 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(l2, q2e, xel), q2o, xol)
                                            var b3 = wbp.unsafe_load[width=64](wb3 + boff)
                                            var q3e = b3 & MASK0F_64; var q3o = b3 >> SH4_64
                                            h3 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(h3, q3e, xeh), q3o, xoh)
                                            l3 = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(l3, q3e, xel), q3o, xol)
                                            i += 64
                                        qv = _dfm_x86_hsum4_i32_512_to_f32[BITS, HAS_BIAS](
                                            (h0 << SH8_16) + l0, (h1 << SH8_16) + l1, (h2 << SH8_16) + l2, (h3 << SH8_16) + l3, vis
                                        )
                                    else:
                                        var a0 = Z8; var a1 = Z8; var a2 = Z8; var a3 = Z8
                                        var i = 0
                                        while i < (GROUP_SIZE >> 1):
                                            var boff = g_boff + i
                                            var xeh = xeh_p.unsafe_load[width=32](xm_half + boff)
                                            var xoh = xoh_p.unsafe_load[width=32](xm_half + boff)
                                            var xel = xel_p.unsafe_load[width=32](xm_half + boff)
                                            var xol = xol_p.unsafe_load[width=32](xm_half + boff)
                                            comptime if HAS_VNNI:
                                                var b0 = wbp.unsafe_load[width=32](wb0 + boff)
                                                var q0e = b0 & MASK0F_32; var q0o = b0 >> SH4_32
                                                var t0 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q0e, xeh), q0o, xoh) << SH8
                                                a0 += _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(t0, q0e, xel), q0o, xol)
                                                var b1 = wbp.unsafe_load[width=32](wb1 + boff)
                                                var q1e = b1 & MASK0F_32; var q1o = b1 >> SH4_32
                                                var t1 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q1e, xeh), q1o, xoh) << SH8
                                                a1 += _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(t1, q1e, xel), q1o, xol)
                                                var b2 = wbp.unsafe_load[width=32](wb2 + boff)
                                                var q2e = b2 & MASK0F_32; var q2o = b2 >> SH4_32
                                                var t2 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q2e, xeh), q2o, xoh) << SH8
                                                a2 += _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(t2, q2e, xel), q2o, xol)
                                                var b3 = wbp.unsafe_load[width=32](wb3 + boff)
                                                var q3e = b3 & MASK0F_32; var q3o = b3 >> SH4_32
                                                var t3 = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q3e, xeh), q3o, xoh) << SH8
                                                a3 += _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(t3, q3e, xel), q3o, xol)
                                            else:
                                                var b0 = wbp.unsafe_load[width=32](wb0 + boff)
                                                var q0e = b0 & MASK0F_32; var q0o = b0 >> SH4_32
                                                var ph0 = _dfm_x86_pmaddubsw_256(q0e, xeh) + _dfm_x86_pmaddubsw_256(q0o, xoh)
                                                var pl0 = _dfm_x86_pmaddubsw_256(q0e, xel) + _dfm_x86_pmaddubsw_256(q0o, xol)
                                                a0 += (_dfm_x86_pmaddwd_256(ph0, ONES16) << SH8) + _dfm_x86_pmaddwd_256(pl0, ONES16)
                                                var b1 = wbp.unsafe_load[width=32](wb1 + boff)
                                                var q1e = b1 & MASK0F_32; var q1o = b1 >> SH4_32
                                                var ph1 = _dfm_x86_pmaddubsw_256(q1e, xeh) + _dfm_x86_pmaddubsw_256(q1o, xoh)
                                                var pl1 = _dfm_x86_pmaddubsw_256(q1e, xel) + _dfm_x86_pmaddubsw_256(q1o, xol)
                                                a1 += (_dfm_x86_pmaddwd_256(ph1, ONES16) << SH8) + _dfm_x86_pmaddwd_256(pl1, ONES16)
                                                var b2 = wbp.unsafe_load[width=32](wb2 + boff)
                                                var q2e = b2 & MASK0F_32; var q2o = b2 >> SH4_32
                                                var ph2 = _dfm_x86_pmaddubsw_256(q2e, xeh) + _dfm_x86_pmaddubsw_256(q2o, xoh)
                                                var pl2 = _dfm_x86_pmaddubsw_256(q2e, xel) + _dfm_x86_pmaddubsw_256(q2o, xol)
                                                a2 += (_dfm_x86_pmaddwd_256(ph2, ONES16) << SH8) + _dfm_x86_pmaddwd_256(pl2, ONES16)
                                                var b3 = wbp.unsafe_load[width=32](wb3 + boff)
                                                var q3e = b3 & MASK0F_32; var q3o = b3 >> SH4_32
                                                var ph3 = _dfm_x86_pmaddubsw_256(q3e, xeh) + _dfm_x86_pmaddubsw_256(q3o, xoh)
                                                var pl3 = _dfm_x86_pmaddubsw_256(q3e, xel) + _dfm_x86_pmaddubsw_256(q3o, xol)
                                                a3 += (_dfm_x86_pmaddwd_256(ph3, ONES16) << SH8) + _dfm_x86_pmaddwd_256(pl3, ONES16)
                                            i += 32
                                        qv = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a0, a1, a2, a3, vis)
                                    var x_sc = SIMD[DType.float32, 4](xsc_p[unsafe_offset=xm_grp + g])
                                    var scv = SIMD[DType.float32, 4](
                                        Float32(sp[unsafe_offset=g0 + g]),
                                        Float32(sp[unsafe_offset=g1 + g]),
                                        Float32(sp[unsafe_offset=g2 + g]),
                                        Float32(sp[unsafe_offset=g3 + g]),
                                    )
                                    comptime if HAS_BIAS:
                                        var x_sum = SIMD[DType.float32, 4](xs_p[unsafe_offset=xm_grp + g])
                                        var biv = SIMD[DType.float32, 4](
                                            Float32(bp[unsafe_offset=g0 + g]),
                                            Float32(bp[unsafe_offset=g1 + g]),
                                            Float32(bp[unsafe_offset=g2 + g]),
                                            Float32(bp[unsafe_offset=g3 + g]),
                                        )
                                        acc_v += scv * (x_sc * qv) + biv * x_sum
                                    else:
                                        acc_v += scv * (x_sc * qv)
                            else:
                                var wb0 = wb_e + n * ki
                                var wb1 = wb_e + (n + 1) * ki
                                var wb2 = wb_e + (n + 2) * ki
                                var wb3 = wb_e + (n + 3) * ki
                                for g in range(ng):
                                    var g_k = g * GROUP_SIZE
                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var qv: SIMD[DType.float32, 4]
                                    comptime if USE_W8_I16_AVX2:
                                        var a0 = Z8; var a1 = Z8; var a2 = Z8; var a3 = Z8
                                        var i = 0
                                        while i < GROUP_SIZE:
                                            var xv = x16_p.unsafe_load[width=16](xm_k + g_k + i)
                                            a0 += _dfm_x86_pmaddwd_256(wbp.unsafe_load[width=16](wb0 + g_k + i).cast[DType.int16](), xv)
                                            a1 += _dfm_x86_pmaddwd_256(wbp.unsafe_load[width=16](wb1 + g_k + i).cast[DType.int16](), xv)
                                            a2 += _dfm_x86_pmaddwd_256(wbp.unsafe_load[width=16](wb2 + g_k + i).cast[DType.int16](), xv)
                                            a3 += _dfm_x86_pmaddwd_256(wbp.unsafe_load[width=16](wb3 + g_k + i).cast[DType.int16](), xv)
                                            i += 16
                                        qv = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](a0, a1, a2, a3, vis)
                                    elif USE_VNNI_512:
                                        var h0 = Z16; var l0 = Z16
                                        var h1 = Z16; var l1 = Z16
                                        var h2 = Z16; var l2 = Z16
                                        var h3 = Z16; var l3 = Z16
                                        var i = 0
                                        while i < GROUP_SIZE:
                                            var xh = xeh_p.unsafe_load[width=64](xm_k + g_k + i)
                                            var xl = xel_p.unsafe_load[width=64](xm_k + g_k + i)
                                            var q0 = wbp.unsafe_load[width=64](wb0 + g_k + i)
                                            h0 = _dfm_x86_vpdpbusd_512(h0, q0, xh); l0 = _dfm_x86_vpdpbusd_512(l0, q0, xl)
                                            var q1 = wbp.unsafe_load[width=64](wb1 + g_k + i)
                                            h1 = _dfm_x86_vpdpbusd_512(h1, q1, xh); l1 = _dfm_x86_vpdpbusd_512(l1, q1, xl)
                                            var q2 = wbp.unsafe_load[width=64](wb2 + g_k + i)
                                            h2 = _dfm_x86_vpdpbusd_512(h2, q2, xh); l2 = _dfm_x86_vpdpbusd_512(l2, q2, xl)
                                            var q3 = wbp.unsafe_load[width=64](wb3 + g_k + i)
                                            h3 = _dfm_x86_vpdpbusd_512(h3, q3, xh); l3 = _dfm_x86_vpdpbusd_512(l3, q3, xl)
                                            i += 64
                                        qv = _dfm_x86_hsum4_i32_512_to_f32[BITS, HAS_BIAS](
                                            (h0 << SH8_16) + l0, (h1 << SH8_16) + l1, (h2 << SH8_16) + l2, (h3 << SH8_16) + l3, vis
                                        )
                                    else:
                                        var h0 = Z8; var l0 = Z8
                                        var h1 = Z8; var l1 = Z8
                                        var h2 = Z8; var l2 = Z8
                                        var h3 = Z8; var l3 = Z8
                                        var i = 0
                                        while i < GROUP_SIZE:
                                            var xh = xeh_p.unsafe_load[width=32](xm_k + g_k + i)
                                            var xl = xel_p.unsafe_load[width=32](xm_k + g_k + i)
                                            var q0 = wbp.unsafe_load[width=32](wb0 + g_k + i)
                                            h0 = _dfm_x86_vpdpbusd_256(h0, q0, xh); l0 = _dfm_x86_vpdpbusd_256(l0, q0, xl)
                                            var q1 = wbp.unsafe_load[width=32](wb1 + g_k + i)
                                            h1 = _dfm_x86_vpdpbusd_256(h1, q1, xh); l1 = _dfm_x86_vpdpbusd_256(l1, q1, xl)
                                            var q2 = wbp.unsafe_load[width=32](wb2 + g_k + i)
                                            h2 = _dfm_x86_vpdpbusd_256(h2, q2, xh); l2 = _dfm_x86_vpdpbusd_256(l2, q2, xl)
                                            var q3 = wbp.unsafe_load[width=32](wb3 + g_k + i)
                                            h3 = _dfm_x86_vpdpbusd_256(h3, q3, xh); l3 = _dfm_x86_vpdpbusd_256(l3, q3, xl)
                                            i += 32
                                        qv = _dfm_x86_hsum4_i32_to_f32[BITS, HAS_BIAS](
                                            (h0 << SH8) + l0, (h1 << SH8) + l1, (h2 << SH8) + l2, (h3 << SH8) + l3, vis
                                        )
                                    var x_sc = SIMD[DType.float32, 4](xsc_p[unsafe_offset=xm_grp + g])
                                    var scv = SIMD[DType.float32, 4](
                                        Float32(sp[unsafe_offset=g0 + g]),
                                        Float32(sp[unsafe_offset=g1 + g]),
                                        Float32(sp[unsafe_offset=g2 + g]),
                                        Float32(sp[unsafe_offset=g3 + g]),
                                    )
                                    comptime if HAS_BIAS:
                                        var x_sum = SIMD[DType.float32, 4](xs_p[unsafe_offset=xm_grp + g])
                                        var biv = SIMD[DType.float32, 4](
                                            Float32(bp[unsafe_offset=g0 + g]),
                                            Float32(bp[unsafe_offset=g1 + g]),
                                            Float32(bp[unsafe_offset=g2 + g]),
                                            Float32(bp[unsafe_offset=g3 + g]),
                                        )
                                        acc_v += scv * (x_sc * qv) + biv * x_sum
                                    else:
                                        acc_v += scv * (x_sc * qv)
                            op.unsafe_store[width=4](p_id * no + n, acc_v.cast[OT]())
                            n += 4

                        while n < n_end:
                            var w_g_base = s_e + n * ng
                            var acc = Float32(0.0)
                            comptime if BITS == 4:
                                var w_b_base = wb_e + n * hk
                                for g in range(ng):
                                    var g_boff = g * (GROUP_SIZE >> 1)
                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var qv: Float32
                                    comptime if GROUP_SIZE == 32:
                                        var xh32 = xeh_p.unsafe_load[width=16](xm_half + g_boff).join(xoh_p.unsafe_load[width=16](xm_half + g_boff))
                                        var xl32 = xel_p.unsafe_load[width=16](xm_half + g_boff).join(xol_p.unsafe_load[width=16](xm_half + g_boff))
                                        var b = wbp.unsafe_load[width=16](w_b_base + g_boff)
                                        var q = (b & MASK0F_16).join(b >> SH4_16)
                                        var a: SIMD[DType.int32, 8]
                                        comptime if HAS_VNNI:
                                            a = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, q, xh32) << SH8, q, xl32)
                                        else:
                                            a = (_dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q, xh32), ONES16) << SH8) + _dfm_x86_pmaddwd_256(_dfm_x86_pmaddubsw_256(q, xl32), ONES16)
                                        qv = _dfm_x86_hsum1_i32_to_f32[BITS, HAS_BIAS](a, vis)
                                    elif USE_VNNI_512:
                                        var h = Z16; var l = Z16
                                        var i = 0
                                        while i < (GROUP_SIZE >> 1):
                                            var boff = g_boff + i
                                            var b = wbp.unsafe_load[width=64](w_b_base + boff)
                                            var qe = b & MASK0F_64; var qo = b >> SH4_64
                                            h = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(h, qe, xeh_p.unsafe_load[width=64](xm_half + boff)), qo, xoh_p.unsafe_load[width=64](xm_half + boff))
                                            l = _dfm_x86_vpdpbusd_512(_dfm_x86_vpdpbusd_512(l, qe, xel_p.unsafe_load[width=64](xm_half + boff)), qo, xol_p.unsafe_load[width=64](xm_half + boff))
                                            i += 64
                                        var a16 = (h << SH8_16) + l
                                        qv = _dfm_x86_hsum1_i32_to_f32[BITS, HAS_BIAS](a16.slice[8, offset=0]() + a16.slice[8, offset=8](), vis)
                                    else:
                                        var a = Z8
                                        var i = 0
                                        while i < (GROUP_SIZE >> 1):
                                            var boff = g_boff + i
                                            var xeh = xeh_p.unsafe_load[width=32](xm_half + boff)
                                            var xoh = xoh_p.unsafe_load[width=32](xm_half + boff)
                                            var xel = xel_p.unsafe_load[width=32](xm_half + boff)
                                            var xol = xol_p.unsafe_load[width=32](xm_half + boff)
                                            var b = wbp.unsafe_load[width=32](w_b_base + boff)
                                            var qe = b & MASK0F_32; var qo = b >> SH4_32
                                            comptime if HAS_VNNI:
                                                var t = _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(Z8, qe, xeh), qo, xoh) << SH8
                                                a += _dfm_x86_vpdpbusd_256(_dfm_x86_vpdpbusd_256(t, qe, xel), qo, xol)
                                            else:
                                                var ph = _dfm_x86_pmaddubsw_256(qe, xeh) + _dfm_x86_pmaddubsw_256(qo, xoh)
                                                var pl = _dfm_x86_pmaddubsw_256(qe, xel) + _dfm_x86_pmaddubsw_256(qo, xol)
                                                a += (_dfm_x86_pmaddwd_256(ph, ONES16) << SH8) + _dfm_x86_pmaddwd_256(pl, ONES16)
                                            i += 32
                                        qv = _dfm_x86_hsum1_i32_to_f32[BITS, HAS_BIAS](a, vis)
                                    var x_sc = xsc_p[unsafe_offset=xm_grp + g]
                                    var sc = Float32(sp[unsafe_offset=w_g_base + g])
                                    comptime if HAS_BIAS:
                                        acc += sc * (x_sc * qv) + Float32(bp[unsafe_offset=w_g_base + g]) * xs_p[unsafe_offset=xm_grp + g]
                                    else:
                                        acc += sc * (x_sc * qv)
                            else:
                                var w_b_base = wb_e + n * ki
                                for g in range(ng):
                                    var g_k = g * GROUP_SIZE
                                    var vis = Int32(0)
                                    comptime if NEED_VIS:
                                        vis = vis_p[unsafe_offset=xm_grp + g]
                                    var qv: Float32
                                    comptime if USE_W8_I16_AVX2:
                                        var a = Z8
                                        var i = 0
                                        while i < GROUP_SIZE:
                                            a += _dfm_x86_pmaddwd_256(
                                                wbp.unsafe_load[width=16](w_b_base + g_k + i).cast[DType.int16](),
                                                x16_p.unsafe_load[width=16](xm_k + g_k + i),
                                            )
                                            i += 16
                                        qv = _dfm_x86_hsum1_i32_to_f32[BITS, HAS_BIAS](a, vis)
                                    elif USE_VNNI_512:
                                        var h = Z16; var l = Z16
                                        var i = 0
                                        while i < GROUP_SIZE:
                                            var q = wbp.unsafe_load[width=64](w_b_base + g_k + i)
                                            h = _dfm_x86_vpdpbusd_512(h, q, xeh_p.unsafe_load[width=64](xm_k + g_k + i))
                                            l = _dfm_x86_vpdpbusd_512(l, q, xel_p.unsafe_load[width=64](xm_k + g_k + i))
                                            i += 64
                                        var a16 = (h << SH8_16) + l
                                        qv = _dfm_x86_hsum1_i32_to_f32[BITS, HAS_BIAS](a16.slice[8, offset=0]() + a16.slice[8, offset=8](), vis)
                                    else:
                                        var h = Z8; var l = Z8
                                        var i = 0
                                        while i < GROUP_SIZE:
                                            var q = wbp.unsafe_load[width=32](w_b_base + g_k + i)
                                            h = _dfm_x86_vpdpbusd_256(h, q, xeh_p.unsafe_load[width=32](xm_k + g_k + i))
                                            l = _dfm_x86_vpdpbusd_256(l, q, xel_p.unsafe_load[width=32](xm_k + g_k + i))
                                            i += 32
                                        qv = _dfm_x86_hsum1_i32_to_f32[BITS, HAS_BIAS]((h << SH8) + l, vis)
                                    var x_sc = xsc_p[unsafe_offset=xm_grp + g]
                                    var sc = Float32(sp[unsafe_offset=w_g_base + g])
                                    comptime if HAS_BIAS:
                                        acc += sc * (x_sc * qv) + Float32(bp[unsafe_offset=w_g_base + g]) * xs_p[unsafe_offset=xm_grp + g]
                                    else:
                                        acc += sc * (x_sc * qv)
                            op[unsafe_offset=p_id * no + n] = Scalar[OT](acc)
                            n += 1

                if total_tasks >= 2 and nw > 1:
                    var chunk = max(1, total_tasks // (nw * 4))
                    _dfm_cpu_par_range(par_fn, par_ctx, total_tasks, chunk, min(nw, max(1, (total_tasks + chunk - 1) // chunk)), _moe_q16_x86_dec_cb, da_p)
                else:
                    _moe_q16_x86_dec_cb(0, Int64(total_tasks), da_p)

                _ = heap_q^
                _ = heap_xs^
                _ = heap_vis^
                return True
            else:
                return False
        else:
            return False

    @no_inline
    def _dfm_cpu_moe_fp32_decode[
        XT: DType,
        ST: DType,
        OT: DType,
        BITS: Int,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        wb_ptr: Pointer[UInt8, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        meta_ptr: Pointer[Int64, MutAnyOrigin],
        nv: Int,
        nu: Int,
        n_out: Int,
        k_in: Int,
        num_groups: Int,
        nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ) -> c_int:
        var half_k = k_in >> 1
        var x_elems = nu * k_in
        var heap_x = _DfmCpuBuf[Float32](x_elems, False)
        if heap_x.addr == 0:
            _ = heap_x^
            return -1
        var x0_ptr = heap_x.ptr()
        var x1_ptr = x0_ptr.unsafe_offset(nu * half_k)

        for u in range(nu):
            var xr = Int(meta_ptr[unsafe_offset=96 + u])
            var x_base = xr * k_in
            var xm_half = u * half_k
            for g in range(num_groups):
                var g_k = g * GROUP_SIZE
                comptime if BITS == 4:
                    var i = 0
                    while i < GROUP_SIZE:
                        var v0 = x_ptr.unsafe_load[width=8](x_base + g_k + i).cast[DType.float32]()
                        var v1 = x_ptr.unsafe_load[width=8](x_base + g_k + i + 8).cast[DType.float32]()
                        var dd0 = v0.deinterleave()
                        var dd1 = v1.deinterleave()
                        var boff = (g_k + i) >> 1
                        x0_ptr.unsafe_store[width=8](xm_half + boff, dd0[0].join(dd1[0]))
                        x1_ptr.unsafe_store[width=8](xm_half + boff, dd0[1].join(dd1[1]))
                        i += 16
                else:
                    var i = 0
                    while i < GROUP_SIZE:
                        var xv = x_ptr.unsafe_load[width=8](x_base + g_k + i).cast[DType.float32]()
                        x0_ptr.unsafe_store[width=8](u * k_in + g_k + i, xv)
                        i += 8

        var n_blks = (n_out + 15) >> 4
        var total_tasks = nv * n_blks
        var da = stack_allocation[12, Int64]()
        da[unsafe_offset=0] = Int64(Int(x0_ptr))
        da[unsafe_offset=1] = Int64(Int(x1_ptr))
        da[unsafe_offset=2] = Int64(Int(wb_ptr))
        da[unsafe_offset=3] = Int64(Int(s_ptr))
        da[unsafe_offset=4] = Int64(Int(b_ptr))
        da[unsafe_offset=5] = Int64(Int(out_ptr))
        da[unsafe_offset=6] = Int64(Int(meta_ptr))
        da[unsafe_offset=7] = Int64(n_out)
        da[unsafe_offset=8] = Int64(k_in)
        da[unsafe_offset=9] = Int64(num_groups)
        da[unsafe_offset=10] = Int64(n_blks)
        da[unsafe_offset=11] = Int64(0)
        var da_p = da.unsafe_origin_cast[MutAnyOrigin]()

        def _moe_fp32_dec_cb(ts64: Int64, te64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
            comptime HALF = Float32(1 << (BITS - 1))
            comptime MASK0F = SIMD[DType.uint8, 8](0x0F)
            comptime SH4 = SIMD[DType.uint8, 8](4)
            var xe_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
            var xo_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
            var wbp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
            var sp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
            var bp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=4]))
            var op = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=5]))
            var mp = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=6]))
            var no = Int(ua[unsafe_offset=7])
            var ki = Int(ua[unsafe_offset=8])
            var ng = Int(ua[unsafe_offset=9])
            var nb = Int(ua[unsafe_offset=10])
            var hk = ki >> 1
            var wb_exp_stride = no * (hk if BITS == 4 else ki)
            var s_exp_stride = no * ng

            for task in range(Int(ts64), Int(te64)):
                var vi = task // nb
                var blk = task - vi * nb
                var n_start = blk << 4
                var n_end = min(no, n_start + 16)
                var p_id = Int(mp[unsafe_offset=vi])
                var e_id = Int(mp[unsafe_offset=32 + vi])
                var u_id = Int(mp[unsafe_offset=64 + vi])
                var wb_e = e_id * wb_exp_stride
                var s_e = e_id * s_exp_stride
                var xm_half = u_id * hk
                var xm_k = u_id * ki
                var n = n_start

                while n + 4 <= n_end:
                    var g0 = s_e + n * ng
                    var g1 = s_e + (n + 1) * ng
                    var g2 = s_e + (n + 2) * ng
                    var g3 = s_e + (n + 3) * ng
                    var acc0 = Float32(0.0)
                    var acc1 = Float32(0.0)
                    var acc2 = Float32(0.0)
                    var acc3 = Float32(0.0)
                    comptime if BITS == 4:
                        var wb0 = wb_e + n * hk
                        var wb1 = wb_e + (n + 1) * hk
                        var wb2 = wb_e + (n + 2) * hk
                        var wb3 = wb_e + (n + 3) * hk
                        for g in range(ng):
                            var g_k = g * GROUP_SIZE
                            var sc0 = Float32(sp[unsafe_offset=g0 + g])
                            var sc1 = Float32(sp[unsafe_offset=g1 + g])
                            var sc2 = Float32(sp[unsafe_offset=g2 + g])
                            var sc3 = Float32(sp[unsafe_offset=g3 + g])
                            var bi0 = Float32(bp[unsafe_offset=g0 + g]) if HAS_BIAS else Float32(0.0)
                            var bi1 = Float32(bp[unsafe_offset=g1 + g]) if HAS_BIAS else Float32(0.0)
                            var bi2 = Float32(bp[unsafe_offset=g2 + g]) if HAS_BIAS else Float32(0.0)
                            var bi3 = Float32(bp[unsafe_offset=g3 + g]) if HAS_BIAS else Float32(0.0)
                            var d0e = SIMD[DType.float32, 8](0.0); var d0o = SIMD[DType.float32, 8](0.0)
                            var d1e = SIMD[DType.float32, 8](0.0); var d1o = SIMD[DType.float32, 8](0.0)
                            var d2e = SIMD[DType.float32, 8](0.0); var d2o = SIMD[DType.float32, 8](0.0)
                            var d3e = SIMD[DType.float32, 8](0.0); var d3o = SIMD[DType.float32, 8](0.0)
                            var i = 0
                            while i < GROUP_SIZE:
                                var boff = (g_k + i) >> 1
                                var xe = xe_p.unsafe_load[width=8](xm_half + boff)
                                var xo = xo_p.unsafe_load[width=8](xm_half + boff)
                                var b0 = wbp.unsafe_load[width=8](wb0 + boff)
                                var b1 = wbp.unsafe_load[width=8](wb1 + boff)
                                var b2 = wbp.unsafe_load[width=8](wb2 + boff)
                                var b3 = wbp.unsafe_load[width=8](wb3 + boff)
                                comptime if HAS_BIAS:
                                    d0e += xe * ((b0 & MASK0F).cast[DType.float32]() * sc0 + bi0)
                                    d0o += xo * ((b0 >> SH4).cast[DType.float32]() * sc0 + bi0)
                                    d1e += xe * ((b1 & MASK0F).cast[DType.float32]() * sc1 + bi1)
                                    d1o += xo * ((b1 >> SH4).cast[DType.float32]() * sc1 + bi1)
                                    d2e += xe * ((b2 & MASK0F).cast[DType.float32]() * sc2 + bi2)
                                    d2o += xo * ((b2 >> SH4).cast[DType.float32]() * sc2 + bi2)
                                    d3e += xe * ((b3 & MASK0F).cast[DType.float32]() * sc3 + bi3)
                                    d3o += xo * ((b3 >> SH4).cast[DType.float32]() * sc3 + bi3)
                                else:
                                    d0e += xe * (((b0 & MASK0F).cast[DType.float32]() - HALF) * sc0)
                                    d0o += xo * (((b0 >> SH4).cast[DType.float32]() - HALF) * sc0)
                                    d1e += xe * (((b1 & MASK0F).cast[DType.float32]() - HALF) * sc1)
                                    d1o += xo * (((b1 >> SH4).cast[DType.float32]() - HALF) * sc1)
                                    d2e += xe * (((b2 & MASK0F).cast[DType.float32]() - HALF) * sc2)
                                    d2o += xo * (((b2 >> SH4).cast[DType.float32]() - HALF) * sc2)
                                    d3e += xe * (((b3 & MASK0F).cast[DType.float32]() - HALF) * sc3)
                                    d3o += xo * (((b3 >> SH4).cast[DType.float32]() - HALF) * sc3)
                                i += 16
                            acc0 += (d0e + d0o).reduce_add()
                            acc1 += (d1e + d1o).reduce_add()
                            acc2 += (d2e + d2o).reduce_add()
                            acc3 += (d3e + d3o).reduce_add()
                    else:
                        var wb0 = wb_e + n * ki
                        var wb1 = wb_e + (n + 1) * ki
                        var wb2 = wb_e + (n + 2) * ki
                        var wb3 = wb_e + (n + 3) * ki
                        for g in range(ng):
                            var g_k = g * GROUP_SIZE
                            var sc0 = Float32(sp[unsafe_offset=g0 + g])
                            var sc1 = Float32(sp[unsafe_offset=g1 + g])
                            var sc2 = Float32(sp[unsafe_offset=g2 + g])
                            var sc3 = Float32(sp[unsafe_offset=g3 + g])
                            var bi0 = Float32(bp[unsafe_offset=g0 + g]) if HAS_BIAS else Float32(0.0)
                            var bi1 = Float32(bp[unsafe_offset=g1 + g]) if HAS_BIAS else Float32(0.0)
                            var bi2 = Float32(bp[unsafe_offset=g2 + g]) if HAS_BIAS else Float32(0.0)
                            var bi3 = Float32(bp[unsafe_offset=g3 + g]) if HAS_BIAS else Float32(0.0)
                            var d0v = SIMD[DType.float32, 8](0.0)
                            var d1v = SIMD[DType.float32, 8](0.0)
                            var d2v = SIMD[DType.float32, 8](0.0)
                            var d3v = SIMD[DType.float32, 8](0.0)
                            var i = 0
                            while i < GROUP_SIZE:
                                var xv = xe_p.unsafe_load[width=8](xm_k + g_k + i)
                                var q0 = wbp.unsafe_load[width=8](wb0 + g_k + i).cast[DType.float32]()
                                var q1 = wbp.unsafe_load[width=8](wb1 + g_k + i).cast[DType.float32]()
                                var q2 = wbp.unsafe_load[width=8](wb2 + g_k + i).cast[DType.float32]()
                                var q3 = wbp.unsafe_load[width=8](wb3 + g_k + i).cast[DType.float32]()
                                comptime if HAS_BIAS:
                                    d0v += xv * (q0 * sc0 + bi0)
                                    d1v += xv * (q1 * sc1 + bi1)
                                    d2v += xv * (q2 * sc2 + bi2)
                                    d3v += xv * (q3 * sc3 + bi3)
                                else:
                                    d0v += xv * ((q0 - HALF) * sc0)
                                    d1v += xv * ((q1 - HALF) * sc1)
                                    d2v += xv * ((q2 - HALF) * sc2)
                                    d3v += xv * ((q3 - HALF) * sc3)
                                i += 8
                            acc0 += d0v.reduce_add()
                            acc1 += d1v.reduce_add()
                            acc2 += d2v.reduce_add()
                            acc3 += d3v.reduce_add()
                    var ob = p_id * no + n
                    op[unsafe_offset=ob + 0] = Scalar[OT](acc0)
                    op[unsafe_offset=ob + 1] = Scalar[OT](acc1)
                    op[unsafe_offset=ob + 2] = Scalar[OT](acc2)
                    op[unsafe_offset=ob + 3] = Scalar[OT](acc3)
                    n += 4

                while n < n_end:
                    var w_g_base = s_e + n * ng
                    var acc = Float32(0.0)
                    comptime if BITS == 4:
                        var w_b_base = wb_e + n * hk
                        for g in range(ng):
                            var g_k = g * GROUP_SIZE
                            var sc = Float32(sp[unsafe_offset=w_g_base + g])
                            var bi = Float32(bp[unsafe_offset=w_g_base + g]) if HAS_BIAS else Float32(0.0)
                            var de = SIMD[DType.float32, 8](0.0)
                            var do_ = SIMD[DType.float32, 8](0.0)
                            var i = 0
                            while i < GROUP_SIZE:
                                var boff = (g_k + i) >> 1
                                var xe = xe_p.unsafe_load[width=8](xm_half + boff)
                                var xo = xo_p.unsafe_load[width=8](xm_half + boff)
                                var bw = wbp.unsafe_load[width=8](w_b_base + boff)
                                comptime if HAS_BIAS:
                                    de += xe * ((bw & MASK0F).cast[DType.float32]() * sc + bi)
                                    do_ += xo * ((bw >> SH4).cast[DType.float32]() * sc + bi)
                                else:
                                    de += xe * (((bw & MASK0F).cast[DType.float32]() - HALF) * sc)
                                    do_ += xo * (((bw >> SH4).cast[DType.float32]() - HALF) * sc)
                                i += 16
                            acc += (de + do_).reduce_add()
                    else:
                        var w_b_base = wb_e + n * ki
                        for g in range(ng):
                            var g_k = g * GROUP_SIZE
                            var sc = Float32(sp[unsafe_offset=w_g_base + g])
                            var bi = Float32(bp[unsafe_offset=w_g_base + g]) if HAS_BIAS else Float32(0.0)
                            var dv = SIMD[DType.float32, 8](0.0)
                            var i = 0
                            while i < GROUP_SIZE:
                                var xv = xe_p.unsafe_load[width=8](xm_k + g_k + i)
                                var qw = wbp.unsafe_load[width=8](w_b_base + g_k + i).cast[DType.float32]()
                                comptime if HAS_BIAS:
                                    dv += xv * (qw * sc + bi)
                                else:
                                    dv += xv * ((qw - HALF) * sc)
                                i += 8
                            acc += dv.reduce_add()
                    op[unsafe_offset=p_id * no + n] = Scalar[OT](acc)
                    n += 1

        if total_tasks >= 2 and nw > 1:
            var chunk = max(1, total_tasks // (nw * 4))
            _dfm_cpu_par_range(par_fn, par_ctx, total_tasks, chunk, min(nw, max(1, (total_tasks + chunk - 1) // chunk)), _moe_fp32_dec_cb, da_p)
        else:
            _moe_fp32_dec_cb(0, Int64(total_tasks), da_p)

        _ = heap_x^
        return 0

    @no_inline
    def _dfm_cpu_gather_quant_matmul[
        XT: DType,
        ST: DType,
        OT: DType,
        RIT: DType,
        LIT: DType,
        BITS: Int,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        packed_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        rhs_idx_ptr: Pointer[Scalar[RIT], MutAnyOrigin],
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        pairs: Int,
        e_total: Int,
        n_out: Int,
        k_in: Int,
        m_lhs: Int,
        t_dim: Int,
        max_nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ) -> c_int:
        if pairs <= 0 or n_out <= 0:
            return 0
        if e_total <= 0 or k_in <= 0 or m_lhs <= 0 or ((not HAS_LHS_IDX) and (not X_DIV_ONE) and t_dim <= 0):
            for p in range(pairs):
                _dfm_cpu_zero_row[OT](out_ptr, p, n_out)
            return 0

        var num_groups = k_in // GROUP_SIZE
        var k_words = k_in // (32 // BITS)
        var wb_ptr = packed_ptr.unsafe_bitcast[UInt8]()
        var nw = max(1, max_nw)

        # Decode / small-batch fast path (pairs <= 32): single-barrier parallel decode with X deduplication
        if pairs <= 32:
            var meta_buf = _DfmCpuBuf[Int64](128, False)
            if meta_buf.addr == 0:
                _ = meta_buf^
                return -1
            var mp = meta_buf.ptr()
            var nv = 0
            var nu = 0
            var max_per_e = 0
            for p in range(pairs):
                var e_idx = _dfm_cpu_moe_idx_valid[RIT](rhs_idx_ptr[unsafe_offset=p], e_total)
                var x_row = _dfm_cpu_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p, t_dim, m_lhs)
                if e_idx < 0 or x_row < 0:
                    _dfm_cpu_zero_row[OT](out_ptr, p, n_out)
                else:
                    var u_idx = -1
                    for u in range(nu):
                        if Int(mp[unsafe_offset=96 + u]) == x_row:
                            u_idx = u
                            break
                    if u_idx < 0:
                        u_idx = nu
                        mp[unsafe_offset=96 + nu] = Int64(x_row)
                        nu += 1
                    mp[unsafe_offset=nv] = Int64(p)
                    mp[unsafe_offset=32 + nv] = Int64(e_idx)
                    mp[unsafe_offset=64 + nv] = Int64(u_idx)
                    nv += 1
                    var same_c = 0
                    for j in range(nv):
                        if Int(mp[unsafe_offset=32 + j]) == e_idx:
                            same_c += 1
                    if same_c > max_per_e:
                        max_per_e = same_c

            if nv == 0:
                _ = meta_buf^
                return 0

            if max_per_e < 4 or n_out < 4:
                var handled_q16 = False
                comptime if CompilationTarget.has_neon():
                    comptime if CompilationTarget._has_feature["dotprod"]() and (XT == DType.float16 or XT == DType.bfloat16) and (OT == DType.float16 or OT == DType.bfloat16) and (BITS == 4 or BITS == 8) and GROUP_SIZE >= 32 and (GROUP_SIZE % 32) == 0 and GROUP_SIZE <= 256:
                        handled_q16 = _dfm_cpu_moe_q16_decode[XT, ST, OT, BITS, GROUP_SIZE, HAS_BIAS](
                            x_ptr, wb_ptr, s_ptr, b_ptr, out_ptr, mp, nv, nu, n_out, k_in, num_groups, nw, par_fn, par_ctx
                        )
                elif CompilationTarget.is_x86() and CompilationTarget.has_avx2():
                    comptime if (XT == DType.float16 or XT == DType.bfloat16) and (OT == DType.float16 or OT == DType.bfloat16) and (BITS == 4 or BITS == 8) and (GROUP_SIZE == 32 or GROUP_SIZE == 64 or GROUP_SIZE == 128 or GROUP_SIZE == 256):
                        handled_q16 = _dfm_cpu_moe_q16_decode[XT, ST, OT, BITS, GROUP_SIZE, HAS_BIAS](
                            x_ptr, wb_ptr, s_ptr, b_ptr, out_ptr, mp, nv, nu, n_out, k_in, num_groups, nw, par_fn, par_ctx
                        )
                if handled_q16:
                    _ = meta_buf^
                    return 0
                var rc = _dfm_cpu_moe_fp32_decode[XT, ST, OT, BITS, GROUP_SIZE, HAS_BIAS](
                    x_ptr, wb_ptr, s_ptr, b_ptr, out_ptr, mp, nv, nu, n_out, k_in, num_groups, nw, par_fn, par_ctx
                )
                _ = meta_buf^
                return rc
            _ = meta_buf^

        # Prefill / grouped path: group pairs by expert, reuse quantized _dfm_cpu_quant_matmul
        var off_buf = _DfmCpuBuf[Int32](e_total + 2, True)
        var cur_buf = _DfmCpuBuf[Int32](e_total + 1, False)
        var sp_buf = _DfmCpuBuf[Int32](pairs, False)
        var sx_buf = _DfmCpuBuf[Int64](pairs, False)
        var act_buf = _DfmCpuBuf[Int32](e_total, False)
        if off_buf.addr == 0 or cur_buf.addr == 0 or sp_buf.addr == 0 or sx_buf.addr == 0 or act_buf.addr == 0:
            _ = off_buf^
            _ = cur_buf^
            _ = sp_buf^
            _ = sx_buf^
            _ = act_buf^
            return -1

        var off_p = off_buf.ptr()
        var cur_p = cur_buf.ptr()
        var sp_p = sp_buf.ptr()
        var sx_p = sx_buf.ptr()
        var act_p = act_buf.ptr()
        var err_p = off_p.unsafe_offset(e_total + 1)
        err_p[unsafe_offset=0] = Int32(0)

        var valid_cnt = 0
        for p in range(pairs):
            var e_idx = _dfm_cpu_moe_idx_valid[RIT](rhs_idx_ptr[unsafe_offset=p], e_total)
            var x_row = _dfm_cpu_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p, t_dim, m_lhs)
            if e_idx < 0 or x_row < 0:
                _dfm_cpu_zero_row[OT](out_ptr, p, n_out)
            else:
                off_p[unsafe_offset=e_idx] = off_p[unsafe_offset=e_idx] + Int32(1)
                valid_cnt += 1

        if valid_cnt == 0:
            _ = off_buf^
            _ = cur_buf^
            _ = sp_buf^
            _ = sx_buf^
            _ = act_buf^
            return 0

        var acc = Int32(0)
        var num_active = 0
        for e in range(e_total):
            var c = off_p[unsafe_offset=e]
            off_p[unsafe_offset=e] = acc
            cur_p[unsafe_offset=e] = acc
            if c > Int32(0):
                act_p[unsafe_offset=num_active] = Int32(e)
                num_active += 1
            acc += c
        off_p[unsafe_offset=e_total] = acc

        for p in range(pairs):
            var e_idx = _dfm_cpu_moe_idx_valid[RIT](rhs_idx_ptr[unsafe_offset=p], e_total)
            var x_row = _dfm_cpu_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p, t_dim, m_lhs)
            if e_idx >= 0 and x_row >= 0:
                var pos = Int(cur_p[unsafe_offset=e_idx])
                cur_p[unsafe_offset=e_idx] = Int32(pos + 1)
                sp_p[unsafe_offset=pos] = Int32(p)
                sx_p[unsafe_offset=pos] = Int64(x_row)

        var xg_buf = _DfmCpuBuf[Scalar[XT]](valid_cnt * k_in, False)
        var yg_buf = _DfmCpuBuf[Scalar[OT]](valid_cnt * n_out, False)
        if xg_buf.addr == 0 or yg_buf.addr == 0:
            _ = xg_buf^
            _ = yg_buf^
            _ = off_buf^
            _ = cur_buf^
            _ = sp_buf^
            _ = sx_buf^
            _ = act_buf^
            return -1

        var xg_p = xg_buf.ptr()
        var yg_p = yg_buf.ptr()
        var p_exp_stride = n_out * k_words
        var s_exp_stride = n_out * num_groups

        if num_active >= nw and nw > 1:
            var pa = stack_allocation[16, Int64]()
            pa[unsafe_offset=0] = Int64(Int(x_ptr))
            pa[unsafe_offset=1] = Int64(Int(packed_ptr))
            pa[unsafe_offset=2] = Int64(Int(s_ptr))
            pa[unsafe_offset=3] = Int64(Int(b_ptr))
            pa[unsafe_offset=4] = Int64(Int(out_ptr))
            pa[unsafe_offset=5] = Int64(Int(off_p))
            pa[unsafe_offset=6] = Int64(Int(sp_p))
            pa[unsafe_offset=7] = Int64(Int(sx_p))
            pa[unsafe_offset=8] = Int64(Int(act_p))
            pa[unsafe_offset=9] = Int64(Int(xg_p))
            pa[unsafe_offset=10] = Int64(Int(yg_p))
            pa[unsafe_offset=11] = Int64(Int(err_p))
            pa[unsafe_offset=12] = Int64(n_out)
            pa[unsafe_offset=13] = Int64(k_in)
            pa[unsafe_offset=14] = Int64(p_exp_stride)
            pa[unsafe_offset=15] = Int64(s_exp_stride)
            var pa_p = pa.unsafe_origin_cast[MutAnyOrigin]()

            def _moe_exp_cb(as64: Int64, ae64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                var xp = Pointer[Scalar[XT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                var pp = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                var sp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
                var bp = Pointer[Scalar[ST], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
                var op = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=4]))
                var ofp = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=5]))
                var spp = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=6]))
                var sxp = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=7]))
                var acp = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=8]))
                var xgp = Pointer[Scalar[XT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=9]))
                var ygp = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=10]))
                var erp = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=11]))
                var no = Int(ua[unsafe_offset=12])
                var ki = Int(ua[unsafe_offset=13])
                var pes = Int(ua[unsafe_offset=14])
                var ses = Int(ua[unsafe_offset=15])

                for ai in range(Int(as64), Int(ae64)):
                    var e_id = Int(acp[unsafe_offset=ai])
                    var start = Int(ofp[unsafe_offset=e_id])
                    var end = Int(ofp[unsafe_offset=e_id + 1])
                    var cnt = end - start
                    var xe = xgp.unsafe_offset(start * ki)
                    var ye = ygp.unsafe_offset(start * no)
                    for r in range(cnt):
                        var src_off = Int(sxp[unsafe_offset=start + r]) * ki
                        var dst_off = r * ki
                        var j = 0
                        while j + 8 <= ki:
                            xe.unsafe_store[width=8](dst_off + j, xp.unsafe_load[width=8](src_off + j))
                            j += 8
                        while j < ki:
                            xe[unsafe_offset=dst_off + j] = xp[unsafe_offset=src_off + j]
                            j += 1
                    var pe = pp.unsafe_offset(e_id * pes)
                    var se = sp.unsafe_offset(e_id * ses)
                    var be = bp.unsafe_offset(e_id * ses)
                    if _dfm_cpu_quant_matmul[XT, ST, OT, BITS, GROUP_SIZE, HAS_BIAS, False](
                        xe, pe, se, be, ye, ye, cnt, no, ki, 1, 0, 0
                    ) != 0:
                        _ = Atomic.fetch_add(erp, Int32(1))
                        continue
                    for r in range(cnt):
                        var dst_off = Int(spp[unsafe_offset=start + r]) * no
                        var src_off = r * no
                        var j = 0
                        while j + 8 <= no:
                            op.unsafe_store[width=8](dst_off + j, ye.unsafe_load[width=8](src_off + j))
                            j += 8
                        while j < no:
                            op[unsafe_offset=dst_off + j] = ye[unsafe_offset=src_off + j]
                            j += 1

            _dfm_cpu_par_range(par_fn, par_ctx, num_active, 1, min(nw, num_active), _moe_exp_cb, pa_p)
            var rc = Int32(-1) if err_p[unsafe_offset=0] != Int32(0) else Int32(0)
            _ = xg_buf^
            _ = yg_buf^
            _ = off_buf^
            _ = cur_buf^
            _ = sp_buf^
            _ = sx_buf^
            _ = act_buf^
            return c_int(rc)

        for ai in range(num_active):
            var e_id = Int(act_p[unsafe_offset=ai])
            var start = Int(off_p[unsafe_offset=e_id])
            var end = Int(off_p[unsafe_offset=e_id + 1])
            var cnt = end - start
            var xe = xg_p.unsafe_offset(start * k_in)
            var ye = yg_p.unsafe_offset(start * n_out)
            for r in range(cnt):
                var src_off = Int(sx_p[unsafe_offset=start + r]) * k_in
                var dst_off = r * k_in
                var j = 0
                while j + 8 <= k_in:
                    xe.unsafe_store[width=8](dst_off + j, x_ptr.unsafe_load[width=8](src_off + j))
                    j += 8
                while j < k_in:
                    xe[unsafe_offset=dst_off + j] = x_ptr[unsafe_offset=src_off + j]
                    j += 1
            var pe = packed_ptr.unsafe_offset(e_id * p_exp_stride)
            var se = s_ptr.unsafe_offset(e_id * s_exp_stride)
            var be = b_ptr.unsafe_offset(e_id * s_exp_stride)
            if _dfm_cpu_quant_matmul[XT, ST, OT, BITS, GROUP_SIZE, HAS_BIAS, False](
                xe, pe, se, be, ye, ye, cnt, n_out, k_in, nw, par_fn, par_ctx
            ) != 0:
                _ = xg_buf^
                _ = yg_buf^
                _ = off_buf^
                _ = cur_buf^
                _ = sp_buf^
                _ = sx_buf^
                _ = act_buf^
                return -1
            for r in range(cnt):
                var dst_off = Int(sp_p[unsafe_offset=start + r]) * n_out
                var src_off = r * n_out
                var j = 0
                while j + 8 <= n_out:
                    out_ptr.unsafe_store[width=8](dst_off + j, ye.unsafe_load[width=8](src_off + j))
                    j += 8
                while j < n_out:
                    out_ptr[unsafe_offset=dst_off + j] = ye[unsafe_offset=src_off + j]
                    j += 1

        _ = xg_buf^
        _ = yg_buf^
        _ = off_buf^
        _ = cur_buf^
        _ = sp_buf^
        _ = sx_buf^
        _ = act_buf^
        return 0
    """
    |> String.trim_trailing()
  end

  def emit_cpu_mxfp4_common_helpers do
    """
    @always_inline
    def _dfm_cpu_mxfp4_s1(sc: UInt8) -> Float32:
        var u = UInt32(sc)
        var e1 = (u >> UInt32(1)) + UInt32(64)
        var bits = UInt32(0x7FC00000) if u == UInt32(255) else (e1 << UInt32(23))
        return bitcast[DType.float32, 1](bits)

    @always_inline
    def _dfm_cpu_mxfp4_s2(sc: UInt8) -> Float32:
        var u = UInt32(sc)
        var half_u = u >> UInt32(1)
        var e2 = (u - half_u) + UInt32(63)
        return bitcast[DType.float32, 1](e2 << UInt32(23))

    @always_inline
    def _dfm_cpu_mxfp4_s_normal(sc: UInt8) -> Float32:
        return bitcast[DType.float32, 1](UInt32(sc) << UInt32(23))

    @always_inline
    def _dfm_cpu_mxfp4_nibble_to_f32[W: Int](q: SIMD[DType.uint32, W]) -> SIMD[DType.float32, W]:
        var sign = (q & SIMD[DType.uint32, W](8)) << SIMD[DType.uint32, W](28)
        var mag = q & SIMD[DType.uint32, W](7)
        var exp_bits = (SIMD[DType.uint32, W](126) + (mag >> SIMD[DType.uint32, W](1))) << SIMD[DType.uint32, W](23)
        var mant_bits = mag.gt(SIMD[DType.uint32, W](1)).select(
            (mag & SIMD[DType.uint32, W](1)) << SIMD[DType.uint32, W](22),
            SIMD[DType.uint32, W](0),
        )
        var val_bits = mag.eq(SIMD[DType.uint32, W](0)).select(
            SIMD[DType.uint32, W](0),
            exp_bits | mant_bits,
        )
        return bitcast[DType.float32, W](sign | val_bits)

    @always_inline
    def _dfm_x86_mxfp4_permps_512(
        lut: SIMD[DType.float32, 16],
        idx: SIMD[DType.int32, 16],
    ) -> SIMD[DType.float32, 16]:
        comptime if CompilationTarget.is_x86() and CompilationTarget.has_avx512f():
            return llvm_intrinsic["llvm.x86.avx512.permvar.sf.512", SIMD[DType.float32, 16]](lut, idx)
        else:
            return lut

    @always_inline
    def _dfm_x86_mxfp4_permw_512(
        lut: SIMD[DType.int16, 32],
        idx: SIMD[DType.int16, 32],
    ) -> SIMD[DType.int16, 32]:
        comptime if CompilationTarget.is_x86() and CompilationTarget.has_avx512f() and CompilationTarget._has_feature["avx512bw"]():
            return llvm_intrinsic["llvm.x86.avx512.permvar.hi.512", SIMD[DType.int16, 32]](lut, idx)
        else:
            return lut

    @always_inline
    def _dfm_x86_mxfp4_dpbf16ps_512(
        acc: SIMD[DType.float32, 16],
        a: SIMD[DType.bfloat16, 32],
        b: SIMD[DType.bfloat16, 32],
    ) -> SIMD[DType.float32, 16]:
        comptime if CompilationTarget.is_x86() and CompilationTarget.has_avx512f() and CompilationTarget._has_feature["avx512bf16"]():
            return llvm_intrinsic["llvm.x86.avx512bf16.dpbf16ps.512", SIMD[DType.float32, 16]](acc, a, b)
        else:
            return acc

    @always_inline
    def _dfm_x86_mxfp4_dec_bf16_32(
        wp: Pointer[UInt8, MutAnyOrigin],
        off: Int,
        lut: SIMD[DType.int16, 32],
    ) -> SIMD[DType.bfloat16, 32]:
        comptime MASK0F_16 = SIMD[DType.uint8, 16](0x0F)
        comptime SH4_16 = SIMD[DType.uint8, 16](4)
        var b = wp.unsafe_load[width=16](off)
        var idx = (b & MASK0F_16).join(b >> SH4_16).cast[DType.int16]()
        return bitcast[DType.bfloat16, 32](_dfm_x86_mxfp4_permw_512(lut, idx))

    @always_inline
    def _dfm_x86_mxfp4_haddps_128(
        a: SIMD[DType.float32, 4],
        b: SIMD[DType.float32, 4],
    ) -> SIMD[DType.float32, 4]:
        comptime if CompilationTarget.is_x86() and CompilationTarget.has_avx512f():
            return llvm_intrinsic["llvm.x86.sse3.hadd.ps", SIMD[DType.float32, 4]](a, b)
        else:
            return SIMD[DType.float32, 4](a[0] + a[1], a[2] + a[3], b[0] + b[1], b[2] + b[3])

    @always_inline
    def _dfm_x86_mxfp4_hsum4_512(
        a0: SIMD[DType.float32, 16],
        a1: SIMD[DType.float32, 16],
        a2: SIMD[DType.float32, 16],
        a3: SIMD[DType.float32, 16],
    ) -> SIMD[DType.float32, 4]:
        var y0 = a0.slice[8, offset=0]() + a0.slice[8, offset=8]()
        var y1 = a1.slice[8, offset=0]() + a1.slice[8, offset=8]()
        var y2 = a2.slice[8, offset=0]() + a2.slice[8, offset=8]()
        var y3 = a3.slice[8, offset=0]() + a3.slice[8, offset=8]()
        var x0 = y0.slice[4, offset=0]() + y0.slice[4, offset=4]()
        var x1 = y1.slice[4, offset=0]() + y1.slice[4, offset=4]()
        var x2 = y2.slice[4, offset=0]() + y2.slice[4, offset=4]()
        var x3 = y3.slice[4, offset=0]() + y3.slice[4, offset=4]()
        var p01 = _dfm_x86_mxfp4_haddps_128(x0, x1)
        var p23 = _dfm_x86_mxfp4_haddps_128(x2, x3)
        return _dfm_x86_mxfp4_haddps_128(p01, p23)

    @always_inline
    def _dfm_cpu_mxfp4_f32_to_out[T: DType, W: Int](x: SIMD[DType.float32, W]) -> SIMD[T, W]:
        comptime if T == DType.bfloat16:
            # Exact IEEE-754 RNE bit conversion avoids x86 AVX512_BF16
            # vcvtneps2bf16 unconditional DAZ/FTZ flushing of f32 subnormals.
            var u = bitcast[DType.uint32, W](x)
            var is_nan = (u & SIMD[DType.uint32, W](0x7FFFFFFF)).gt(SIMD[DType.uint32, W](0x7F800000))
            var rne = (
                u
                + SIMD[DType.uint32, W](0x7FFF)
                + ((u >> SIMD[DType.uint32, W](16)) & SIMD[DType.uint32, W](1))
            ) >> SIMD[DType.uint32, W](16)
            var qnan = (u >> SIMD[DType.uint32, W](16)) | SIMD[DType.uint32, W](0x0040)
            return bitcast[T, W](is_nan.select(qnan, rne).cast[DType.uint16]())
        else:
            return x.cast[T]()
    """
    |> String.trim_trailing()
  end

  def emit_cpu_quant_quantize_mxfp4_helper do
    """
    def _dfm_cpu_quant_quantize_mxfp4[
        T: DType,
    ](
        w_ptr: Pointer[Scalar[T], MutAnyOrigin],
        packed_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[UInt8, MutAnyOrigin],
        rows: Int,
        k: Int,
        max_nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ):
        var nw = max(1, max_nw)
        var pa = stack_allocation[4, Int64]()
        pa[unsafe_offset=0] = Int64(Int(w_ptr))
        pa[unsafe_offset=1] = Int64(Int(packed_ptr))
        pa[unsafe_offset=2] = Int64(Int(s_ptr))
        pa[unsafe_offset=3] = Int64(k)
        var pa_p = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(pa))

        def _q_mxfp4_cb(rs64: Int64, re64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
            var wp = Pointer[Scalar[T], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
            var pp = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
            var sp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
            var kk = Int(ua[unsafe_offset=3])
            var num_groups = kk >> 5
            var k_words = kk >> 3
            for r in range(Int(rs64), Int(re64)):
                var row_w_base = r * kk
                var row_g_base = r * num_groups
                var row_p_base = r * k_words
                for g in range(num_groups):
                    var g_start = row_w_base + (g << 5)
                    var max_abs = Float32(0.0)
                    var has_nan = False
                    for i in range(32):
                        var fv = Float32(wp[unsafe_offset=g_start + i])
                        if fv != fv:
                            has_nan = True
                        else:
                            var av = abs(fv)
                            if av > max_abs:
                                max_abs = av
                    var sc: UInt8
                    if has_nan:
                        sc = UInt8(255)
                    else:
                        var mb = bitcast[DType.uint32, 1](max_abs)
                        var bexp = (mb >> UInt32(23)) & UInt32(0xFF)
                        if bexp == UInt32(255):
                            sc = UInt8(254)
                        elif bexp <= UInt32(2):
                            sc = UInt8(0)
                        else:
                            sc = UInt8(bexp - UInt32(2))
                    sp[unsafe_offset=row_g_base + g] = sc
                    var u_fin = UInt32(254) if sc == UInt8(255) else UInt32(sc)
                    var sum_e = UInt32(381) - u_fin
                    var ie1 = sum_e >> UInt32(1)
                    var ie2 = sum_e - ie1
                    var inv_s1 = bitcast[DType.float32, 1](ie1 << UInt32(23))
                    var inv_s2 = bitcast[DType.float32, 1](ie2 << UInt32(23))
                    var p_base = row_p_base + (g << 2)
                    for w_i in range(4):
                        var word = UInt32(0)
                        var elem_base = g_start + (w_i << 3)
                        for j in range(8):
                            var fv = Float32(wp[unsafe_offset=elem_base + j])
                            var sign = (bitcast[DType.uint32, 1](fv) >> UInt32(31)) << UInt32(3)
                            var a = (abs(fv) * inv_s1) * inv_s2
                            var mag = UInt32(0)
                            if a > Float32(0.25):
                                mag += UInt32(1)
                            if a >= Float32(0.75):
                                mag += UInt32(1)
                            if a > Float32(1.25):
                                mag += UInt32(1)
                            if a >= Float32(1.75):
                                mag += UInt32(1)
                            if a > Float32(2.5):
                                mag += UInt32(1)
                            if a >= Float32(3.5):
                                mag += UInt32(1)
                            if a > Float32(5.0):
                                mag += UInt32(1)
                            word |= (sign | mag) << UInt32(j << 2)
                        pp[unsafe_offset=p_base + w_i] = word

        if rows >= 32 and nw > 1:
            var csize = max(4, (rows + nw * 4 - 1) // (nw * 4))
            _dfm_cpu_par_range(par_fn, par_ctx, rows, csize, min(nw, (rows + csize - 1) // csize), _q_mxfp4_cb, pa_p)
        else:
            _q_mxfp4_cb(0, Int64(rows), pa_p)
    """
    |> String.trim_trailing()
  end

  def emit_cpu_quant_dequantize_mxfp4_helper do
    """
    def _dfm_cpu_quant_dequantize_mxfp4[
        T: DType,
    ](
        packed_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[UInt8, MutAnyOrigin],
        dst_ptr: Pointer[Scalar[T], MutAnyOrigin],
        rows: Int,
        k: Int,
        max_nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ):
        var nw = max(1, max_nw)
        var pa = stack_allocation[4, Int64]()
        pa[unsafe_offset=0] = Int64(Int(packed_ptr))
        pa[unsafe_offset=1] = Int64(Int(s_ptr))
        pa[unsafe_offset=2] = Int64(Int(dst_ptr))
        pa[unsafe_offset=3] = Int64(k)
        var pa_p = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(pa))

        def _dq_mxfp4_cb(rs64: Int64, re64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
            var wb_ptr = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
            var sp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
            var dp = Pointer[Scalar[T], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
            var kk = Int(ua[unsafe_offset=3])
            var num_groups = kk >> 5
            var half_k = kk >> 1
            comptime if CompilationTarget.is_x86() and CompilationTarget.has_avx512f():
                comptime MASK0F_16 = SIMD[DType.uint8, 16](0x0F)
                comptime SH4_16 = SIMD[DType.uint8, 16](4)
                var lut_f32 = bitcast[DType.float32, 16](
                    SIMD[DType.uint32, 16](
                        0x00000000, 0x3F000000, 0x3F800000, 0x3FC00000,
                        0x40000000, 0x40400000, 0x40800000, 0x40C00000,
                        0x80000000, 0xBF000000, 0xBF800000, 0xBFC00000,
                        0xC0000000, 0xC0400000, 0xC0800000, 0xC0C00000,
                    )
                )
                for r in range(Int(rs64), Int(re64)):
                    var row_g_base = r * num_groups
                    var row_b_base = r * half_k
                    var row_d_base = r * kk
                    for g in range(num_groups):
                        var sc = sp[unsafe_offset=row_g_base + g]
                        var s1 = _dfm_cpu_mxfp4_s1(sc)
                        var s2 = _dfm_cpu_mxfp4_s2(sc)
                        var b16 = wb_ptr.unsafe_load[width=16](row_b_base + (g << 4))
                        var lo_f = (_dfm_x86_mxfp4_permps_512(lut_f32, (b16 & MASK0F_16).cast[DType.int32]()) * s1) * s2
                        var hi_f = (_dfm_x86_mxfp4_permps_512(lut_f32, (b16 >> SH4_16).cast[DType.int32]()) * s1) * s2
                        dp.unsafe_store[width=32](
                            row_d_base + (g << 5),
                            _dfm_cpu_mxfp4_f32_to_out[T, 16](lo_f).interleave(
                                _dfm_cpu_mxfp4_f32_to_out[T, 16](hi_f)
                            ),
                        )
            else:
                comptime MASK0F = SIMD[DType.uint8, 8](0x0F)
                comptime SH4 = SIMD[DType.uint8, 8](4)
                for r in range(Int(rs64), Int(re64)):
                    var row_g_base = r * num_groups
                    var row_b_base = r * half_k
                    var row_d_base = r * kk
                    for g in range(num_groups):
                        var sc = sp[unsafe_offset=row_g_base + g]
                        var s1 = _dfm_cpu_mxfp4_s1(sc)
                        var s2 = _dfm_cpu_mxfp4_s2(sc)
                        var g_k = g << 5
                        var g_b = g << 4
                        comptime for blk in range(2):
                            var b0 = wb_ptr.unsafe_load[width=8](row_b_base + g_b + (blk << 3))
                            var lo_f = (_dfm_cpu_mxfp4_nibble_to_f32[8]((b0 & MASK0F).cast[DType.uint32]()) * s1) * s2
                            var hi_f = (_dfm_cpu_mxfp4_nibble_to_f32[8]((b0 >> SH4).cast[DType.uint32]()) * s1) * s2
                            dp.unsafe_store[width=16](
                                row_d_base + g_k + (blk << 4),
                                _dfm_cpu_mxfp4_f32_to_out[T, 8](lo_f).interleave(
                                    _dfm_cpu_mxfp4_f32_to_out[T, 8](hi_f)
                                ),
                            )

        if rows >= 32 and nw > 1:
            var csize = max(4, (rows + nw * 4 - 1) // (nw * 4))
            _dfm_cpu_par_range(par_fn, par_ctx, rows, csize, min(nw, (rows + csize - 1) // csize), _dq_mxfp4_cb, pa_p)
        else:
            _dq_mxfp4_cb(0, Int64(rows), pa_p)
    """
    |> String.trim_trailing()
  end

  def emit_cpu_quant_matmul_mxfp4_helper do
    """
    @no_inline
    def _dfm_cpu_quant_matmul_mxfp4[
        XT: DType,
        OT: DType,
        HAS_RES: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        packed_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[UInt8, MutAnyOrigin],
        res_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        m_total: Int,
        n_out: Int,
        k_in: Int,
        max_nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ) -> c_int:
        if m_total <= 0 or n_out <= 0:
            return 0
        if k_in <= 0:
            for idx in range(m_total * n_out):
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=idx] = res_ptr[unsafe_offset=idx]
                else:
                    out_ptr[unsafe_offset=idx] = Scalar[OT](0)
            return 0

        var num_groups = k_in >> 5
        var half_k = k_in >> 1
        var wb_ptr = packed_ptr.unsafe_bitcast[UInt8]()
        var nw = max(1, max_nw)

        comptime if CompilationTarget.is_x86() and CompilationTarget.has_avx512f():
            comptime HAS_BF16_DP = (
                XT == DType.bfloat16
                and CompilationTarget._has_feature["avx512bw"]()
                and CompilationTarget._has_feature["avx512bf16"]()
            )
            var x_elems = m_total * k_in
            var x_stk = stack_allocation[4096, Float32]()

            comptime if HAS_BF16_DP:
                var use_bf16_stk = x_elems <= 8192
                var heap_xb = _DfmCpuBuf[UInt16]()
                var xb_ptr = x_stk.unsafe_origin_cast[MutAnyOrigin]().unsafe_bitcast[UInt16]()
                if not use_bf16_stk:
                    heap_xb = _DfmCpuBuf[UInt16](x_elems, False)
                    if heap_xb.addr == 0:
                        return -1
                    xb_ptr = heap_xb.ptr()
                var x_raw = x_ptr.unsafe_bitcast[UInt16]()
                var x_bf16_ok = True
                for m in range(m_total):
                    var x_base = m * k_in
                    var i = 0
                    while i < k_in:
                        var v = x_raw.unsafe_load[width=32](x_base + i)
                        var abs_u = v & SIMD[DType.uint16, 32](0x7FFF)
                        var is_sub = (v & SIMD[DType.uint16, 32](0x7F80)).eq(SIMD[DType.uint16, 32](0)) & (v & SIMD[DType.uint16, 32](0x007F)).ne(SIMD[DType.uint16, 32](0))
                        if abs_u.gt(SIMD[DType.uint16, 32](0x477F)).reduce_or() or is_sub.reduce_or():
                            x_bf16_ok = False
                        var dd = v.deinterleave()
                        xb_ptr.unsafe_store[width=32](x_base + i, dd[0].join(dd[1]))
                        i += 32

                if x_bf16_ok:
                    var da_b = stack_allocation[9, Int64]()
                    da_b[unsafe_offset=0] = Int64(Int(xb_ptr))
                    da_b[unsafe_offset=1] = Int64(Int(wb_ptr))
                    da_b[unsafe_offset=2] = Int64(Int(s_ptr))
                    da_b[unsafe_offset=3] = Int64(Int(res_ptr))
                    da_b[unsafe_offset=4] = Int64(Int(out_ptr))
                    da_b[unsafe_offset=5] = Int64(m_total)
                    da_b[unsafe_offset=6] = Int64(n_out)
                    da_b[unsafe_offset=7] = Int64(k_in)
                    da_b[unsafe_offset=8] = Int64(num_groups)
                    var da_bp = da_b.unsafe_origin_cast[MutAnyOrigin]()

                    def _mxfp4_avx512_bf16_cb(ns64: Int64, ne64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                        comptime MASK0F_16 = SIMD[DType.uint8, 16](0x0F)
                        comptime SH4_16 = SIMD[DType.uint8, 16](4)
                        comptime Z16 = SIMD[DType.float32, 16](0.0)
                        comptime Z4 = SIMD[DType.float32, 4](0.0)
                        var lut_bf16 = SIMD[DType.int16, 32](
                            0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0,
                            Int16(-32768), Int16(-16640), Int16(-16512), Int16(-16448),
                            Int16(-16384), Int16(-16320), Int16(-16256), Int16(-16192),
                            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                        )
                        var xbp = Pointer[UInt16, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                        var wbp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                        var sp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
                        var rp = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
                        var op = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=4]))
                        var mt = Int(ua[unsafe_offset=5])
                        var no = Int(ua[unsafe_offset=6])
                        var ki = Int(ua[unsafe_offset=7])
                        var ng = Int(ua[unsafe_offset=8])
                        var hk = ki >> 1
                        var ns = Int(ns64)
                        var ne = Int(ne64)

                        var m = 0
                        while m + 4 <= mt:
                            var x0_off = (m + 0) * ki
                            var x1_off = (m + 1) * ki
                            var x2_off = (m + 2) * ki
                            var x3_off = (m + 3) * ki
                            var n = ns
                            while n + 4 <= ne:
                                var wb0 = (n + 0) * hk; var wb1 = (n + 1) * hk
                                var wb2 = (n + 2) * hk; var wb3 = (n + 3) * hk
                                var g0 = (n + 0) * ng; var g1 = (n + 1) * ng
                                var g2 = (n + 2) * ng; var g3 = (n + 3) * ng
                                var c00 = Z16; var c01 = Z16; var c02 = Z16; var c03 = Z16
                                var c10 = Z16; var c11 = Z16; var c12 = Z16; var c13 = Z16
                                var c20 = Z16; var c21 = Z16; var c22 = Z16; var c23 = Z16
                                var c30 = Z16; var c31 = Z16; var c32 = Z16; var c33 = Z16
                                var e0 = Z4; var e1 = Z4; var e2 = Z4; var e3 = Z4
                                for g in range(ng):
                                    var gb = g << 4
                                    var gk = g << 5
                                    var sc0 = sp[unsafe_offset=g0 + g]; var sc1 = sp[unsafe_offset=g1 + g]
                                    var sc2 = sp[unsafe_offset=g2 + g]; var sc3 = sp[unsafe_offset=g3 + g]
                                    var xv0 = bitcast[DType.bfloat16, 32](xbp.unsafe_load[width=32](x0_off + gk))
                                    var xv1 = bitcast[DType.bfloat16, 32](xbp.unsafe_load[width=32](x1_off + gk))
                                    var xv2 = bitcast[DType.bfloat16, 32](xbp.unsafe_load[width=32](x2_off + gk))
                                    var xv3 = bitcast[DType.bfloat16, 32](xbp.unsafe_load[width=32](x3_off + gk))
                                    var wv0 = _dfm_x86_mxfp4_dec_bf16_32(wbp, wb0 + gb, lut_bf16)
                                    var wv1 = _dfm_x86_mxfp4_dec_bf16_32(wbp, wb1 + gb, lut_bf16)
                                    var wv2 = _dfm_x86_mxfp4_dec_bf16_32(wbp, wb2 + gb, lut_bf16)
                                    var wv3 = _dfm_x86_mxfp4_dec_bf16_32(wbp, wb3 + gb, lut_bf16)
                                    var sc_ok = (
                                        (UInt32(sc0) - UInt32(64))
                                        | (UInt32(sc1) - UInt32(64))
                                        | (UInt32(sc2) - UInt32(64))
                                        | (UInt32(sc3) - UInt32(64))
                                    ) <= UInt32(127)
                                    if sc_ok:
                                        var sf0 = SIMD[DType.float32, 16](_dfm_cpu_mxfp4_s_normal(sc0))
                                        var sf1 = SIMD[DType.float32, 16](_dfm_cpu_mxfp4_s_normal(sc1))
                                        var sf2 = SIMD[DType.float32, 16](_dfm_cpu_mxfp4_s_normal(sc2))
                                        var sf3 = SIMD[DType.float32, 16](_dfm_cpu_mxfp4_s_normal(sc3))
                                        c00 = _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv0, wv0).fma(sf0, c00)
                                        c10 = _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv1, wv0).fma(sf0, c10)
                                        c20 = _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv2, wv0).fma(sf0, c20)
                                        c30 = _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv3, wv0).fma(sf0, c30)
                                        c01 = _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv0, wv1).fma(sf1, c01)
                                        c11 = _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv1, wv1).fma(sf1, c11)
                                        c21 = _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv2, wv1).fma(sf1, c21)
                                        c31 = _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv3, wv1).fma(sf1, c31)
                                        c02 = _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv0, wv2).fma(sf2, c02)
                                        c12 = _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv1, wv2).fma(sf2, c12)
                                        c22 = _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv2, wv2).fma(sf2, c22)
                                        c32 = _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv3, wv2).fma(sf2, c32)
                                        c03 = _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv0, wv3).fma(sf3, c03)
                                        c13 = _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv1, wv3).fma(sf3, c13)
                                        c23 = _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv2, wv3).fma(sf3, c23)
                                        c33 = _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv3, wv3).fma(sf3, c33)
                                    else:
                                        var sv1 = SIMD[DType.float32, 4](_dfm_cpu_mxfp4_s1(sc0), _dfm_cpu_mxfp4_s1(sc1), _dfm_cpu_mxfp4_s1(sc2), _dfm_cpu_mxfp4_s1(sc3))
                                        var sv2 = SIMD[DType.float32, 4](_dfm_cpu_mxfp4_s2(sc0), _dfm_cpu_mxfp4_s2(sc1), _dfm_cpu_mxfp4_s2(sc2), _dfm_cpu_mxfp4_s2(sc3))
                                        var d0 = _dfm_x86_mxfp4_hsum4_512(_dfm_x86_mxfp4_dpbf16ps_512(Z16, xv0, wv0), _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv0, wv1), _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv0, wv2), _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv0, wv3))
                                        var d1 = _dfm_x86_mxfp4_hsum4_512(_dfm_x86_mxfp4_dpbf16ps_512(Z16, xv1, wv0), _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv1, wv1), _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv1, wv2), _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv1, wv3))
                                        var d2 = _dfm_x86_mxfp4_hsum4_512(_dfm_x86_mxfp4_dpbf16ps_512(Z16, xv2, wv0), _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv2, wv1), _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv2, wv2), _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv2, wv3))
                                        var d3 = _dfm_x86_mxfp4_hsum4_512(_dfm_x86_mxfp4_dpbf16ps_512(Z16, xv3, wv0), _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv3, wv1), _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv3, wv2), _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv3, wv3))
                                        e0 += (d0 * sv1) * sv2
                                        e1 += (d1 * sv1) * sv2
                                        e2 += (d2 * sv1) * sv2
                                        e3 += (d3 * sv1) * sv2
                                var r0 = _dfm_x86_mxfp4_hsum4_512(c00, c01, c02, c03) + e0
                                var r1 = _dfm_x86_mxfp4_hsum4_512(c10, c11, c12, c13) + e1
                                var r2 = _dfm_x86_mxfp4_hsum4_512(c20, c21, c22, c23) + e2
                                var r3 = _dfm_x86_mxfp4_hsum4_512(c30, c31, c32, c33) + e3
                                var ob0 = (m + 0) * no + n; var ob1 = (m + 1) * no + n
                                var ob2 = (m + 2) * no + n; var ob3 = (m + 3) * no + n
                                comptime if HAS_RES:
                                    r0 += rp.unsafe_load[width=4](ob0).cast[DType.float32]()
                                    r1 += rp.unsafe_load[width=4](ob1).cast[DType.float32]()
                                    r2 += rp.unsafe_load[width=4](ob2).cast[DType.float32]()
                                    r3 += rp.unsafe_load[width=4](ob3).cast[DType.float32]()
                                op.unsafe_store[width=4](ob0, _dfm_cpu_mxfp4_f32_to_out[OT, 4](r0))
                                op.unsafe_store[width=4](ob1, _dfm_cpu_mxfp4_f32_to_out[OT, 4](r1))
                                op.unsafe_store[width=4](ob2, _dfm_cpu_mxfp4_f32_to_out[OT, 4](r2))
                                op.unsafe_store[width=4](ob3, _dfm_cpu_mxfp4_f32_to_out[OT, 4](r3))
                                n += 4
                            while n < ne:
                                var wb_b = n * hk; var g_b = n * ng
                                var a0 = Z16; var a1 = Z16; var a2 = Z16; var a3 = Z16
                                var ex0 = Float32(0.0); var ex1 = Float32(0.0); var ex2 = Float32(0.0); var ex3 = Float32(0.0)
                                for g in range(ng):
                                    var gk = g << 5
                                    var sc = sp[unsafe_offset=g_b + g]
                                    var wv = _dfm_x86_mxfp4_dec_bf16_32(wbp, wb_b + (g << 4), lut_bf16)
                                    var xv0 = bitcast[DType.bfloat16, 32](xbp.unsafe_load[width=32](x0_off + gk))
                                    var xv1 = bitcast[DType.bfloat16, 32](xbp.unsafe_load[width=32](x1_off + gk))
                                    var xv2 = bitcast[DType.bfloat16, 32](xbp.unsafe_load[width=32](x2_off + gk))
                                    var xv3 = bitcast[DType.bfloat16, 32](xbp.unsafe_load[width=32](x3_off + gk))
                                    if (UInt32(sc) - UInt32(64)) <= UInt32(127):
                                        var sf = SIMD[DType.float32, 16](_dfm_cpu_mxfp4_s_normal(sc))
                                        a0 = _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv0, wv).fma(sf, a0)
                                        a1 = _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv1, wv).fma(sf, a1)
                                        a2 = _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv2, wv).fma(sf, a2)
                                        a3 = _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv3, wv).fma(sf, a3)
                                    else:
                                        var s1 = _dfm_cpu_mxfp4_s1(sc); var s2 = _dfm_cpu_mxfp4_s2(sc)
                                        ex0 += (_dfm_x86_mxfp4_dpbf16ps_512(Z16, xv0, wv).reduce_add() * s1) * s2
                                        ex1 += (_dfm_x86_mxfp4_dpbf16ps_512(Z16, xv1, wv).reduce_add() * s1) * s2
                                        ex2 += (_dfm_x86_mxfp4_dpbf16ps_512(Z16, xv2, wv).reduce_add() * s1) * s2
                                        ex3 += (_dfm_x86_mxfp4_dpbf16ps_512(Z16, xv3, wv).reduce_add() * s1) * s2
                                var vals = _dfm_x86_mxfp4_hsum4_512(a0, a1, a2, a3) + SIMD[DType.float32, 4](ex0, ex1, ex2, ex3)
                                comptime for mi in range(4):
                                    var ob = (m + mi) * no + n
                                    var v = vals[mi]
                                    comptime if HAS_RES:
                                        v += Float32(rp[unsafe_offset=ob])
                                    op[unsafe_offset=ob] = _dfm_cpu_mxfp4_f32_to_out[OT, 1](SIMD[DType.float32, 1](v))[0]
                                n += 1
                            m += 4

                        while m < mt:
                            var xm_off = m * ki
                            var n = ns
                            while n + 4 <= ne:
                                var wb0 = (n + 0) * hk; var wb1 = (n + 1) * hk
                                var wb2 = (n + 2) * hk; var wb3 = (n + 3) * hk
                                var g0 = (n + 0) * ng; var g1 = (n + 1) * ng
                                var g2 = (n + 2) * ng; var g3 = (n + 3) * ng
                                var a0 = Z16; var a1 = Z16; var a2 = Z16; var a3 = Z16
                                var ex = Z4
                                for g in range(ng):
                                    var gb = g << 4
                                    var xv = bitcast[DType.bfloat16, 32](xbp.unsafe_load[width=32](xm_off + (g << 5)))
                                    var sc0 = sp[unsafe_offset=g0 + g]; var sc1 = sp[unsafe_offset=g1 + g]
                                    var sc2 = sp[unsafe_offset=g2 + g]; var sc3 = sp[unsafe_offset=g3 + g]
                                    var d0 = _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv, _dfm_x86_mxfp4_dec_bf16_32(wbp, wb0 + gb, lut_bf16))
                                    var d1 = _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv, _dfm_x86_mxfp4_dec_bf16_32(wbp, wb1 + gb, lut_bf16))
                                    var d2 = _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv, _dfm_x86_mxfp4_dec_bf16_32(wbp, wb2 + gb, lut_bf16))
                                    var d3 = _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv, _dfm_x86_mxfp4_dec_bf16_32(wbp, wb3 + gb, lut_bf16))
                                    var sc_ok = (
                                        (UInt32(sc0) - UInt32(64))
                                        | (UInt32(sc1) - UInt32(64))
                                        | (UInt32(sc2) - UInt32(64))
                                        | (UInt32(sc3) - UInt32(64))
                                    ) <= UInt32(127)
                                    if sc_ok:
                                        a0 = d0.fma(SIMD[DType.float32, 16](_dfm_cpu_mxfp4_s_normal(sc0)), a0)
                                        a1 = d1.fma(SIMD[DType.float32, 16](_dfm_cpu_mxfp4_s_normal(sc1)), a1)
                                        a2 = d2.fma(SIMD[DType.float32, 16](_dfm_cpu_mxfp4_s_normal(sc2)), a2)
                                        a3 = d3.fma(SIMD[DType.float32, 16](_dfm_cpu_mxfp4_s_normal(sc3)), a3)
                                    else:
                                        var sv1 = SIMD[DType.float32, 4](_dfm_cpu_mxfp4_s1(sc0), _dfm_cpu_mxfp4_s1(sc1), _dfm_cpu_mxfp4_s1(sc2), _dfm_cpu_mxfp4_s1(sc3))
                                        var sv2 = SIMD[DType.float32, 4](_dfm_cpu_mxfp4_s2(sc0), _dfm_cpu_mxfp4_s2(sc1), _dfm_cpu_mxfp4_s2(sc2), _dfm_cpu_mxfp4_s2(sc3))
                                        ex += (_dfm_x86_mxfp4_hsum4_512(d0, d1, d2, d3) * sv1) * sv2
                                var rv = _dfm_x86_mxfp4_hsum4_512(a0, a1, a2, a3) + ex
                                var ob = m * no + n
                                comptime if HAS_RES:
                                    rv += rp.unsafe_load[width=4](ob).cast[DType.float32]()
                                op.unsafe_store[width=4](ob, _dfm_cpu_mxfp4_f32_to_out[OT, 4](rv))
                                n += 4
                            while n < ne:
                                var wb_b = n * hk; var g_b = n * ng
                                var acc = Z16
                                var ex = Float32(0.0)
                                for g in range(ng):
                                    var xv = bitcast[DType.bfloat16, 32](xbp.unsafe_load[width=32](xm_off + (g << 5)))
                                    var d = _dfm_x86_mxfp4_dpbf16ps_512(Z16, xv, _dfm_x86_mxfp4_dec_bf16_32(wbp, wb_b + (g << 4), lut_bf16))
                                    var sc = sp[unsafe_offset=g_b + g]
                                    if (UInt32(sc) - UInt32(64)) <= UInt32(127):
                                        acc = d.fma(SIMD[DType.float32, 16](_dfm_cpu_mxfp4_s_normal(sc)), acc)
                                    else:
                                        ex += (d.reduce_add() * _dfm_cpu_mxfp4_s1(sc)) * _dfm_cpu_mxfp4_s2(sc)
                                var v = acc.reduce_add() + ex
                                var ob = m * no + n
                                comptime if HAS_RES:
                                    v += Float32(rp[unsafe_offset=ob])
                                op[unsafe_offset=ob] = _dfm_cpu_mxfp4_f32_to_out[OT, 1](SIMD[DType.float32, 1](v))[0]
                                n += 1
                            m += 1

                    if n_out >= 16 and nw > 1:
                        var chunk_rows = max(8, (((n_out // (nw * 8)) + 3) // 4) * 4)
                        _dfm_cpu_par_range(par_fn, par_ctx, n_out, chunk_rows, min(nw, max(1, (n_out + chunk_rows - 1) // chunk_rows)), _mxfp4_avx512_bf16_cb, da_bp)
                    else:
                        _mxfp4_avx512_bf16_cb(0, Int64(n_out), da_bp)
                    _ = heap_xb^
                    return 0
                _ = heap_xb^

            # Universal AVX-512F vpermps + 512-bit FP32 FMA path (exact for f32, f16, and bf16)
            var use_stk = x_elems <= 4096
            var heap_x = _DfmCpuBuf[Float32]()
            var x0_ptr = x_stk.unsafe_origin_cast[MutAnyOrigin]()
            var x1_ptr = x0_ptr.unsafe_offset(m_total * half_k)
            if not use_stk:
                heap_x = _DfmCpuBuf[Float32](x_elems, False)
                if heap_x.addr == 0:
                    return -1
                var base_addr = heap_x.addr
                x0_ptr = Pointer[Float32, MutAnyOrigin](unsafe_from_address=base_addr)
                x1_ptr = Pointer[Float32, MutAnyOrigin](unsafe_from_address=base_addr + (m_total * half_k) * 4)

            var x_safe = True
            for m in range(m_total):
                var x_base = m * k_in
                var xm_half = m * half_k
                var i = 0
                while i < k_in:
                    var v = x_ptr.unsafe_load[width=32](x_base + i)
                    var dd = v.deinterleave()
                    var fe = dd[0].cast[DType.float32]()
                    var fo = dd[1].cast[DType.float32]()
                    if not (abs(fe).le(SIMD[DType.float32, 16](65504.0)).reduce_and() and abs(fo).le(SIMD[DType.float32, 16](65504.0)).reduce_and()):
                        x_safe = False
                    var boff = i >> 1
                    x0_ptr.unsafe_store[width=16](xm_half + boff, fe)
                    x1_ptr.unsafe_store[width=16](xm_half + boff, fo)
                    i += 32

            var da = stack_allocation[11, Int64]()
            da[unsafe_offset=0] = Int64(Int(x0_ptr))
            da[unsafe_offset=1] = Int64(Int(x1_ptr))
            da[unsafe_offset=2] = Int64(Int(wb_ptr))
            da[unsafe_offset=3] = Int64(Int(s_ptr))
            da[unsafe_offset=4] = Int64(Int(res_ptr))
            da[unsafe_offset=5] = Int64(Int(out_ptr))
            da[unsafe_offset=6] = Int64(m_total)
            da[unsafe_offset=7] = Int64(n_out)
            da[unsafe_offset=8] = Int64(k_in)
            da[unsafe_offset=9] = Int64(num_groups)
            da[unsafe_offset=10] = Int64(1) if x_safe else Int64(0)
            var da_p = da.unsafe_origin_cast[MutAnyOrigin]()

            def _mxfp4_avx512_f32_cb(ns64: Int64, ne64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                comptime MASK0F_16 = SIMD[DType.uint8, 16](0x0F)
                comptime SH4_16 = SIMD[DType.uint8, 16](4)
                comptime Z16 = SIMD[DType.float32, 16](0.0)
                comptime Z4 = SIMD[DType.float32, 4](0.0)
                var lut_f32 = bitcast[DType.float32, 16](
                    SIMD[DType.uint32, 16](
                        0x00000000, 0x3F000000, 0x3F800000, 0x3FC00000,
                        0x40000000, 0x40400000, 0x40800000, 0x40C00000,
                        0x80000000, 0xBF000000, 0xBF800000, 0xBFC00000,
                        0xC0000000, 0xC0400000, 0xC0800000, 0xC0C00000,
                    )
                )
                var xe_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                var xo_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                var wbp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
                var sp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
                var rp = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=4]))
                var op = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=5]))
                var mt = Int(ua[unsafe_offset=6])
                var no = Int(ua[unsafe_offset=7])
                var ki = Int(ua[unsafe_offset=8])
                var ng = Int(ua[unsafe_offset=9])
                var xs_ok = ua[unsafe_offset=10] != Int64(0)
                var hk = ki >> 1
                var ns = Int(ns64)
                var ne = Int(ne64)

                var m = 0
                while m + 4 <= mt:
                    var x0_h = (m + 0) * hk; var x1_h = (m + 1) * hk
                    var x2_h = (m + 2) * hk; var x3_h = (m + 3) * hk
                    var n = ns
                    while n + 4 <= ne:
                        var wb0 = (n + 0) * hk; var wb1 = (n + 1) * hk
                        var wb2 = (n + 2) * hk; var wb3 = (n + 3) * hk
                        var g0 = (n + 0) * ng; var g1 = (n + 1) * ng
                        var g2 = (n + 2) * ng; var g3 = (n + 3) * ng
                        var c00 = Z16; var c01 = Z16; var c02 = Z16; var c03 = Z16
                        var c10 = Z16; var c11 = Z16; var c12 = Z16; var c13 = Z16
                        var c20 = Z16; var c21 = Z16; var c22 = Z16; var c23 = Z16
                        var c30 = Z16; var c31 = Z16; var c32 = Z16; var c33 = Z16
                        var e0 = Z4; var e1 = Z4; var e2 = Z4; var e3 = Z4
                        for g in range(ng):
                            var gb = g << 4
                            var xe0 = xe_p.unsafe_load[width=16](x0_h + gb); var xo0 = xo_p.unsafe_load[width=16](x0_h + gb)
                            var xe1 = xe_p.unsafe_load[width=16](x1_h + gb); var xo1 = xo_p.unsafe_load[width=16](x1_h + gb)
                            var xe2 = xe_p.unsafe_load[width=16](x2_h + gb); var xo2 = xo_p.unsafe_load[width=16](x2_h + gb)
                            var xe3 = xe_p.unsafe_load[width=16](x3_h + gb); var xo3 = xo_p.unsafe_load[width=16](x3_h + gb)
                            var sc0 = sp[unsafe_offset=g0 + g]; var sc1 = sp[unsafe_offset=g1 + g]
                            var sc2 = sp[unsafe_offset=g2 + g]; var sc3 = sp[unsafe_offset=g3 + g]
                            var sc_ok = xs_ok and (
                                (
                                    (UInt32(sc0) - UInt32(64))
                                    | (UInt32(sc1) - UInt32(64))
                                    | (UInt32(sc2) - UInt32(64))
                                    | (UInt32(sc3) - UInt32(64))
                                ) <= UInt32(127)
                            )
                            if sc_ok:
                                var b0 = wbp.unsafe_load[width=16](wb0 + gb)
                                var sf0 = SIMD[DType.float32, 16](_dfm_cpu_mxfp4_s_normal(sc0))
                                var wl0 = _dfm_x86_mxfp4_permps_512(lut_f32, (b0 & MASK0F_16).cast[DType.int32]()) * sf0
                                var wh0 = _dfm_x86_mxfp4_permps_512(lut_f32, (b0 >> SH4_16).cast[DType.int32]()) * sf0
                                c00 = xo0.fma(wh0, xe0.fma(wl0, c00)); c10 = xo1.fma(wh0, xe1.fma(wl0, c10))
                                c20 = xo2.fma(wh0, xe2.fma(wl0, c20)); c30 = xo3.fma(wh0, xe3.fma(wl0, c30))

                                var b1 = wbp.unsafe_load[width=16](wb1 + gb)
                                var sf1 = SIMD[DType.float32, 16](_dfm_cpu_mxfp4_s_normal(sc1))
                                var wl1 = _dfm_x86_mxfp4_permps_512(lut_f32, (b1 & MASK0F_16).cast[DType.int32]()) * sf1
                                var wh1 = _dfm_x86_mxfp4_permps_512(lut_f32, (b1 >> SH4_16).cast[DType.int32]()) * sf1
                                c01 = xo0.fma(wh1, xe0.fma(wl1, c01)); c11 = xo1.fma(wh1, xe1.fma(wl1, c11))
                                c21 = xo2.fma(wh1, xe2.fma(wl1, c21)); c31 = xo3.fma(wh1, xe3.fma(wl1, c31))

                                var b2 = wbp.unsafe_load[width=16](wb2 + gb)
                                var sf2 = SIMD[DType.float32, 16](_dfm_cpu_mxfp4_s_normal(sc2))
                                var wl2 = _dfm_x86_mxfp4_permps_512(lut_f32, (b2 & MASK0F_16).cast[DType.int32]()) * sf2
                                var wh2 = _dfm_x86_mxfp4_permps_512(lut_f32, (b2 >> SH4_16).cast[DType.int32]()) * sf2
                                c02 = xo0.fma(wh2, xe0.fma(wl2, c02)); c12 = xo1.fma(wh2, xe1.fma(wl2, c12))
                                c22 = xo2.fma(wh2, xe2.fma(wl2, c22)); c32 = xo3.fma(wh2, xe3.fma(wl2, c32))

                                var b3 = wbp.unsafe_load[width=16](wb3 + gb)
                                var sf3 = SIMD[DType.float32, 16](_dfm_cpu_mxfp4_s_normal(sc3))
                                var wl3 = _dfm_x86_mxfp4_permps_512(lut_f32, (b3 & MASK0F_16).cast[DType.int32]()) * sf3
                                var wh3 = _dfm_x86_mxfp4_permps_512(lut_f32, (b3 >> SH4_16).cast[DType.int32]()) * sf3
                                c03 = xo0.fma(wh3, xe0.fma(wl3, c03)); c13 = xo1.fma(wh3, xe1.fma(wl3, c13))
                                c23 = xo2.fma(wh3, xe2.fma(wl3, c23)); c33 = xo3.fma(wh3, xe3.fma(wl3, c33))
                            else:
                                var b0 = wbp.unsafe_load[width=16](wb0 + gb)
                                var wl0 = _dfm_x86_mxfp4_permps_512(lut_f32, (b0 & MASK0F_16).cast[DType.int32]())
                                var wh0 = _dfm_x86_mxfp4_permps_512(lut_f32, (b0 >> SH4_16).cast[DType.int32]())
                                var b1 = wbp.unsafe_load[width=16](wb1 + gb)
                                var wl1 = _dfm_x86_mxfp4_permps_512(lut_f32, (b1 & MASK0F_16).cast[DType.int32]())
                                var wh1 = _dfm_x86_mxfp4_permps_512(lut_f32, (b1 >> SH4_16).cast[DType.int32]())
                                var b2 = wbp.unsafe_load[width=16](wb2 + gb)
                                var wl2 = _dfm_x86_mxfp4_permps_512(lut_f32, (b2 & MASK0F_16).cast[DType.int32]())
                                var wh2 = _dfm_x86_mxfp4_permps_512(lut_f32, (b2 >> SH4_16).cast[DType.int32]())
                                var b3 = wbp.unsafe_load[width=16](wb3 + gb)
                                var wl3 = _dfm_x86_mxfp4_permps_512(lut_f32, (b3 & MASK0F_16).cast[DType.int32]())
                                var wh3 = _dfm_x86_mxfp4_permps_512(lut_f32, (b3 >> SH4_16).cast[DType.int32]())
                                var sv1 = SIMD[DType.float32, 4](_dfm_cpu_mxfp4_s1(sc0), _dfm_cpu_mxfp4_s1(sc1), _dfm_cpu_mxfp4_s1(sc2), _dfm_cpu_mxfp4_s1(sc3))
                                var sv2 = SIMD[DType.float32, 4](_dfm_cpu_mxfp4_s2(sc0), _dfm_cpu_mxfp4_s2(sc1), _dfm_cpu_mxfp4_s2(sc2), _dfm_cpu_mxfp4_s2(sc3))
                                e0 += (_dfm_x86_mxfp4_hsum4_512(xo0.fma(wh0, xe0 * wl0), xo0.fma(wh1, xe0 * wl1), xo0.fma(wh2, xe0 * wl2), xo0.fma(wh3, xe0 * wl3)) * sv1) * sv2
                                e1 += (_dfm_x86_mxfp4_hsum4_512(xo1.fma(wh0, xe1 * wl0), xo1.fma(wh1, xe1 * wl1), xo1.fma(wh2, xe1 * wl2), xo1.fma(wh3, xe1 * wl3)) * sv1) * sv2
                                e2 += (_dfm_x86_mxfp4_hsum4_512(xo2.fma(wh0, xe2 * wl0), xo2.fma(wh1, xe2 * wl1), xo2.fma(wh2, xe2 * wl2), xo2.fma(wh3, xe2 * wl3)) * sv1) * sv2
                                e3 += (_dfm_x86_mxfp4_hsum4_512(xo3.fma(wh0, xe3 * wl0), xo3.fma(wh1, xe3 * wl1), xo3.fma(wh2, xe3 * wl2), xo3.fma(wh3, xe3 * wl3)) * sv1) * sv2
                        var r0 = _dfm_x86_mxfp4_hsum4_512(c00, c01, c02, c03) + e0
                        var r1 = _dfm_x86_mxfp4_hsum4_512(c10, c11, c12, c13) + e1
                        var r2 = _dfm_x86_mxfp4_hsum4_512(c20, c21, c22, c23) + e2
                        var r3 = _dfm_x86_mxfp4_hsum4_512(c30, c31, c32, c33) + e3
                        var ob0 = (m + 0) * no + n; var ob1 = (m + 1) * no + n
                        var ob2 = (m + 2) * no + n; var ob3 = (m + 3) * no + n
                        comptime if HAS_RES:
                            r0 += rp.unsafe_load[width=4](ob0).cast[DType.float32]()
                            r1 += rp.unsafe_load[width=4](ob1).cast[DType.float32]()
                            r2 += rp.unsafe_load[width=4](ob2).cast[DType.float32]()
                            r3 += rp.unsafe_load[width=4](ob3).cast[DType.float32]()
                        op.unsafe_store[width=4](ob0, _dfm_cpu_mxfp4_f32_to_out[OT, 4](r0))
                        op.unsafe_store[width=4](ob1, _dfm_cpu_mxfp4_f32_to_out[OT, 4](r1))
                        op.unsafe_store[width=4](ob2, _dfm_cpu_mxfp4_f32_to_out[OT, 4](r2))
                        op.unsafe_store[width=4](ob3, _dfm_cpu_mxfp4_f32_to_out[OT, 4](r3))
                        n += 4
                    while n < ne:
                        var wb_b = n * hk; var g_b = n * ng
                        var a0 = Z16; var a1 = Z16; var a2 = Z16; var a3 = Z16
                        var ex0 = Float32(0.0); var ex1 = Float32(0.0); var ex2 = Float32(0.0); var ex3 = Float32(0.0)
                        for g in range(ng):
                            var gb = g << 4
                            var b = wbp.unsafe_load[width=16](wb_b + gb)
                            var wl = _dfm_x86_mxfp4_permps_512(lut_f32, (b & MASK0F_16).cast[DType.int32]())
                            var wh = _dfm_x86_mxfp4_permps_512(lut_f32, (b >> SH4_16).cast[DType.int32]())
                            var xe0 = xe_p.unsafe_load[width=16](x0_h + gb); var xo0 = xo_p.unsafe_load[width=16](x0_h + gb)
                            var xe1 = xe_p.unsafe_load[width=16](x1_h + gb); var xo1 = xo_p.unsafe_load[width=16](x1_h + gb)
                            var xe2 = xe_p.unsafe_load[width=16](x2_h + gb); var xo2 = xo_p.unsafe_load[width=16](x2_h + gb)
                            var xe3 = xe_p.unsafe_load[width=16](x3_h + gb); var xo3 = xo_p.unsafe_load[width=16](x3_h + gb)
                            var sc = sp[unsafe_offset=g_b + g]
                            if xs_ok and (UInt32(sc) - UInt32(64)) <= UInt32(127):
                                var sf = SIMD[DType.float32, 16](_dfm_cpu_mxfp4_s_normal(sc))
                                wl *= sf; wh *= sf
                                a0 = xo0.fma(wh, xe0.fma(wl, a0)); a1 = xo1.fma(wh, xe1.fma(wl, a1))
                                a2 = xo2.fma(wh, xe2.fma(wl, a2)); a3 = xo3.fma(wh, xe3.fma(wl, a3))
                            else:
                                var s1 = _dfm_cpu_mxfp4_s1(sc); var s2 = _dfm_cpu_mxfp4_s2(sc)
                                ex0 += (xo0.fma(wh, xe0 * wl).reduce_add() * s1) * s2
                                ex1 += (xo1.fma(wh, xe1 * wl).reduce_add() * s1) * s2
                                ex2 += (xo2.fma(wh, xe2 * wl).reduce_add() * s1) * s2
                                ex3 += (xo3.fma(wh, xe3 * wl).reduce_add() * s1) * s2
                        var vals = _dfm_x86_mxfp4_hsum4_512(a0, a1, a2, a3) + SIMD[DType.float32, 4](ex0, ex1, ex2, ex3)
                        comptime for mi in range(4):
                            var ob = (m + mi) * no + n
                            var v = vals[mi]
                            comptime if HAS_RES:
                                v += Float32(rp[unsafe_offset=ob])
                            op[unsafe_offset=ob] = _dfm_cpu_mxfp4_f32_to_out[OT, 1](SIMD[DType.float32, 1](v))[0]
                        n += 1
                    m += 4

                while m < mt:
                    var xm_half = m * hk
                    var n = ns
                    while n + 4 <= ne:
                        var wb0 = (n + 0) * hk; var wb1 = (n + 1) * hk
                        var wb2 = (n + 2) * hk; var wb3 = (n + 3) * hk
                        var g0 = (n + 0) * ng; var g1 = (n + 1) * ng
                        var g2 = (n + 2) * ng; var g3 = (n + 3) * ng
                        var a0 = Z16; var a1 = Z16; var a2 = Z16; var a3 = Z16
                        var ex = Z4
                        for g in range(ng):
                            var gb = g << 4
                            var xe = xe_p.unsafe_load[width=16](xm_half + gb)
                            var xo = xo_p.unsafe_load[width=16](xm_half + gb)
                            var b0 = wbp.unsafe_load[width=16](wb0 + gb)
                            var b1 = wbp.unsafe_load[width=16](wb1 + gb)
                            var b2 = wbp.unsafe_load[width=16](wb2 + gb)
                            var b3 = wbp.unsafe_load[width=16](wb3 + gb)
                            var d0 = xo.fma(_dfm_x86_mxfp4_permps_512(lut_f32, (b0 >> SH4_16).cast[DType.int32]()), xe * _dfm_x86_mxfp4_permps_512(lut_f32, (b0 & MASK0F_16).cast[DType.int32]()))
                            var d1 = xo.fma(_dfm_x86_mxfp4_permps_512(lut_f32, (b1 >> SH4_16).cast[DType.int32]()), xe * _dfm_x86_mxfp4_permps_512(lut_f32, (b1 & MASK0F_16).cast[DType.int32]()))
                            var d2 = xo.fma(_dfm_x86_mxfp4_permps_512(lut_f32, (b2 >> SH4_16).cast[DType.int32]()), xe * _dfm_x86_mxfp4_permps_512(lut_f32, (b2 & MASK0F_16).cast[DType.int32]()))
                            var d3 = xo.fma(_dfm_x86_mxfp4_permps_512(lut_f32, (b3 >> SH4_16).cast[DType.int32]()), xe * _dfm_x86_mxfp4_permps_512(lut_f32, (b3 & MASK0F_16).cast[DType.int32]()))
                            var sc0 = sp[unsafe_offset=g0 + g]; var sc1 = sp[unsafe_offset=g1 + g]
                            var sc2 = sp[unsafe_offset=g2 + g]; var sc3 = sp[unsafe_offset=g3 + g]
                            var sc_ok = xs_ok and (
                                (
                                    (UInt32(sc0) - UInt32(64))
                                    | (UInt32(sc1) - UInt32(64))
                                    | (UInt32(sc2) - UInt32(64))
                                    | (UInt32(sc3) - UInt32(64))
                                ) <= UInt32(127)
                            )
                            if sc_ok:
                                a0 = d0.fma(SIMD[DType.float32, 16](_dfm_cpu_mxfp4_s_normal(sc0)), a0)
                                a1 = d1.fma(SIMD[DType.float32, 16](_dfm_cpu_mxfp4_s_normal(sc1)), a1)
                                a2 = d2.fma(SIMD[DType.float32, 16](_dfm_cpu_mxfp4_s_normal(sc2)), a2)
                                a3 = d3.fma(SIMD[DType.float32, 16](_dfm_cpu_mxfp4_s_normal(sc3)), a3)
                            else:
                                var sv1 = SIMD[DType.float32, 4](_dfm_cpu_mxfp4_s1(sc0), _dfm_cpu_mxfp4_s1(sc1), _dfm_cpu_mxfp4_s1(sc2), _dfm_cpu_mxfp4_s1(sc3))
                                var sv2 = SIMD[DType.float32, 4](_dfm_cpu_mxfp4_s2(sc0), _dfm_cpu_mxfp4_s2(sc1), _dfm_cpu_mxfp4_s2(sc2), _dfm_cpu_mxfp4_s2(sc3))
                                ex += (_dfm_x86_mxfp4_hsum4_512(d0, d1, d2, d3) * sv1) * sv2
                        var rv = _dfm_x86_mxfp4_hsum4_512(a0, a1, a2, a3) + ex
                        var ob = m * no + n
                        comptime if HAS_RES:
                            rv += rp.unsafe_load[width=4](ob).cast[DType.float32]()
                        op.unsafe_store[width=4](ob, _dfm_cpu_mxfp4_f32_to_out[OT, 4](rv))
                        n += 4
                    while n < ne:
                        var wb_b = n * hk; var g_b = n * ng
                        var acc = Z16
                        var ex = Float32(0.0)
                        for g in range(ng):
                            var gb = g << 4
                            var xe = xe_p.unsafe_load[width=16](xm_half + gb)
                            var xo = xo_p.unsafe_load[width=16](xm_half + gb)
                            var b = wbp.unsafe_load[width=16](wb_b + gb)
                            var d = xo.fma(_dfm_x86_mxfp4_permps_512(lut_f32, (b >> SH4_16).cast[DType.int32]()), xe * _dfm_x86_mxfp4_permps_512(lut_f32, (b & MASK0F_16).cast[DType.int32]()))
                            var sc = sp[unsafe_offset=g_b + g]
                            if xs_ok and (UInt32(sc) - UInt32(64)) <= UInt32(127):
                                acc = d.fma(SIMD[DType.float32, 16](_dfm_cpu_mxfp4_s_normal(sc)), acc)
                            else:
                                ex += (d.reduce_add() * _dfm_cpu_mxfp4_s1(sc)) * _dfm_cpu_mxfp4_s2(sc)
                        var v = acc.reduce_add() + ex
                        var ob = m * no + n
                        comptime if HAS_RES:
                            v += Float32(rp[unsafe_offset=ob])
                        op[unsafe_offset=ob] = _dfm_cpu_mxfp4_f32_to_out[OT, 1](SIMD[DType.float32, 1](v))[0]
                        n += 1
                    m += 1

            if n_out >= 16 and nw > 1:
                var chunk_rows = max(8, (((n_out // (nw * 8)) + 3) // 4) * 4)
                _dfm_cpu_par_range(par_fn, par_ctx, n_out, chunk_rows, min(nw, max(1, (n_out + chunk_rows - 1) // chunk_rows)), _mxfp4_avx512_f32_cb, da_p)
            else:
                _mxfp4_avx512_f32_cb(0, Int64(n_out), da_p)
            _ = heap_x^
            return 0

        var x_elems = m_total * k_in
        var x_stk = stack_allocation[4096, Float32]()
        var use_stk = x_elems <= 4096
        var heap_x = _DfmCpuBuf[Float32]()
        var x0_ptr = x_stk.unsafe_origin_cast[MutAnyOrigin]()
        var x1_ptr = x0_ptr.unsafe_offset(m_total * half_k)
        if not use_stk:
            heap_x = _DfmCpuBuf[Float32](x_elems, False)
            if heap_x.addr == 0:
                return -1
            var base_addr = heap_x.addr
            x0_ptr = Pointer[Float32, MutAnyOrigin](unsafe_from_address=base_addr)
            x1_ptr = Pointer[Float32, MutAnyOrigin](unsafe_from_address=base_addr + (m_total * half_k) * 4)

        for m in range(m_total):
            var x_base = m * k_in
            var xm_half = m * half_k
            var i = 0
            while i < k_in:
                var v0 = x_ptr.unsafe_load[width=8](x_base + i).cast[DType.float32]()
                var v1 = x_ptr.unsafe_load[width=8](x_base + i + 8).cast[DType.float32]()
                var dd0 = v0.deinterleave()
                var dd1 = v1.deinterleave()
                var boff = i >> 1
                x0_ptr.unsafe_store[width=8](xm_half + boff, dd0[0].join(dd1[0]))
                x1_ptr.unsafe_store[width=8](xm_half + boff, dd0[1].join(dd1[1]))
                i += 16

        var da = stack_allocation[10, Int64]()
        da[unsafe_offset=0] = Int64(Int(x0_ptr))
        da[unsafe_offset=1] = Int64(Int(x1_ptr))
        da[unsafe_offset=2] = Int64(Int(wb_ptr))
        da[unsafe_offset=3] = Int64(Int(s_ptr))
        da[unsafe_offset=4] = Int64(Int(res_ptr))
        da[unsafe_offset=5] = Int64(Int(out_ptr))
        da[unsafe_offset=6] = Int64(m_total)
        da[unsafe_offset=7] = Int64(n_out)
        da[unsafe_offset=8] = Int64(k_in)
        da[unsafe_offset=9] = Int64(num_groups)
        var da_p = da.unsafe_origin_cast[MutAnyOrigin]()

        def _mxfp4_cb(ns64: Int64, ne64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
            comptime MASK0F = SIMD[DType.uint8, 8](0x0F)
            comptime SH4 = SIMD[DType.uint8, 8](4)
            var xe_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
            var xo_p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
            var wbp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
            var sp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
            var rp = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=4]))
            var op = Pointer[Scalar[OT], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=5]))
            var mt = Int(ua[unsafe_offset=6])
            var no = Int(ua[unsafe_offset=7])
            var ki = Int(ua[unsafe_offset=8])
            var ng = Int(ua[unsafe_offset=9])
            var hk = ki >> 1
            var n = Int(ns64)
            var ne = Int(ne64)

            while n + 4 <= ne:
                var g0 = n * ng
                var g1 = (n + 1) * ng
                var g2 = (n + 2) * ng
                var g3 = (n + 3) * ng
                var wb0 = n * hk
                var wb1 = (n + 1) * hk
                var wb2 = (n + 2) * hk
                var wb3 = (n + 3) * hk
                for m in range(mt):
                    var xm_half = m * hk
                    var acc0 = Float32(0.0)
                    var acc1 = Float32(0.0)
                    var acc2 = Float32(0.0)
                    var acc3 = Float32(0.0)
                    for g in range(ng):
                        var gb = g << 4
                        var sc0 = sp[unsafe_offset=g0 + g]
                        var sc1 = sp[unsafe_offset=g1 + g]
                        var sc2 = sp[unsafe_offset=g2 + g]
                        var sc3 = sp[unsafe_offset=g3 + g]
                        var s10 = _dfm_cpu_mxfp4_s1(sc0); var s20 = _dfm_cpu_mxfp4_s2(sc0)
                        var s11 = _dfm_cpu_mxfp4_s1(sc1); var s21 = _dfm_cpu_mxfp4_s2(sc1)
                        var s12 = _dfm_cpu_mxfp4_s1(sc2); var s22 = _dfm_cpu_mxfp4_s2(sc2)
                        var s13 = _dfm_cpu_mxfp4_s1(sc3); var s23 = _dfm_cpu_mxfp4_s2(sc3)
                        var d0 = SIMD[DType.float32, 8](0.0)
                        var d1 = SIMD[DType.float32, 8](0.0)
                        var d2 = SIMD[DType.float32, 8](0.0)
                        var d3 = SIMD[DType.float32, 8](0.0)
                        comptime for blk in range(2):
                            var boff = gb + (blk << 3)
                            var xe = xe_p.unsafe_load[width=8](xm_half + boff)
                            var xo = xo_p.unsafe_load[width=8](xm_half + boff)
                            var b0 = wbp.unsafe_load[width=8](wb0 + boff)
                            var b1 = wbp.unsafe_load[width=8](wb1 + boff)
                            var b2 = wbp.unsafe_load[width=8](wb2 + boff)
                            var b3 = wbp.unsafe_load[width=8](wb3 + boff)
                            d0 += xe * _dfm_cpu_mxfp4_nibble_to_f32[8]((b0 & MASK0F).cast[DType.uint32]()) + xo * _dfm_cpu_mxfp4_nibble_to_f32[8]((b0 >> SH4).cast[DType.uint32]())
                            d1 += xe * _dfm_cpu_mxfp4_nibble_to_f32[8]((b1 & MASK0F).cast[DType.uint32]()) + xo * _dfm_cpu_mxfp4_nibble_to_f32[8]((b1 >> SH4).cast[DType.uint32]())
                            d2 += xe * _dfm_cpu_mxfp4_nibble_to_f32[8]((b2 & MASK0F).cast[DType.uint32]()) + xo * _dfm_cpu_mxfp4_nibble_to_f32[8]((b2 >> SH4).cast[DType.uint32]())
                            d3 += xe * _dfm_cpu_mxfp4_nibble_to_f32[8]((b3 & MASK0F).cast[DType.uint32]()) + xo * _dfm_cpu_mxfp4_nibble_to_f32[8]((b3 >> SH4).cast[DType.uint32]())
                        acc0 += (d0.reduce_add() * s10) * s20
                        acc1 += (d1.reduce_add() * s11) * s21
                        acc2 += (d2.reduce_add() * s12) * s22
                        acc3 += (d3.reduce_add() * s13) * s23
                    var ob = m * no + n
                    comptime if HAS_RES:
                        op[unsafe_offset=ob + 0] = Scalar[OT](acc0 + Float32(rp[unsafe_offset=ob + 0]))
                        op[unsafe_offset=ob + 1] = Scalar[OT](acc1 + Float32(rp[unsafe_offset=ob + 1]))
                        op[unsafe_offset=ob + 2] = Scalar[OT](acc2 + Float32(rp[unsafe_offset=ob + 2]))
                        op[unsafe_offset=ob + 3] = Scalar[OT](acc3 + Float32(rp[unsafe_offset=ob + 3]))
                    else:
                        op[unsafe_offset=ob + 0] = Scalar[OT](acc0)
                        op[unsafe_offset=ob + 1] = Scalar[OT](acc1)
                        op[unsafe_offset=ob + 2] = Scalar[OT](acc2)
                        op[unsafe_offset=ob + 3] = Scalar[OT](acc3)
                n += 4

            while n < ne:
                var g_base = n * ng
                var wb_base = n * hk
                for m in range(mt):
                    var xm_half = m * hk
                    var acc = Float32(0.0)
                    for g in range(ng):
                        var gb = g << 4
                        var sc = sp[unsafe_offset=g_base + g]
                        var s1 = _dfm_cpu_mxfp4_s1(sc)
                        var s2 = _dfm_cpu_mxfp4_s2(sc)
                        var dv = SIMD[DType.float32, 8](0.0)
                        comptime for blk in range(2):
                            var boff = gb + (blk << 3)
                            var xe = xe_p.unsafe_load[width=8](xm_half + boff)
                            var xo = xo_p.unsafe_load[width=8](xm_half + boff)
                            var bw = wbp.unsafe_load[width=8](wb_base + boff)
                            dv += xe * _dfm_cpu_mxfp4_nibble_to_f32[8]((bw & MASK0F).cast[DType.uint32]()) + xo * _dfm_cpu_mxfp4_nibble_to_f32[8]((bw >> SH4).cast[DType.uint32]())
                        acc += (dv.reduce_add() * s1) * s2
                    var ob = m * no + n
                    comptime if HAS_RES:
                        op[unsafe_offset=ob] = Scalar[OT](acc + Float32(rp[unsafe_offset=ob]))
                    else:
                        op[unsafe_offset=ob] = Scalar[OT](acc)
                n += 1

        if n_out >= 16 and nw > 1:
            var chunk_rows = max(8, (((n_out // (nw * 8)) + 3) // 4) * 4)
            _dfm_cpu_par_range(par_fn, par_ctx, n_out, chunk_rows, min(nw, max(1, (n_out + chunk_rows - 1) // chunk_rows)), _mxfp4_cb, da_p)
        else:
            _mxfp4_cb(0, Int64(n_out), da_p)
        _ = heap_x^
        return 0
    """
    |> String.trim_trailing()
  end

  def emit_cpu_gather_quant_matmul_mxfp4_helper do
    """
    @always_inline
    def _dfm_cpu_mxfp4_moe_idx_valid[IT: DType](raw: Scalar[IT], limit: Int) -> Int:
        comptime if IT == DType.uint64:
            if limit <= 0 or UInt64(raw) >= UInt64(limit):
                return -1
            return Int(UInt64(raw))
        else:
            var v = Int64(raw)
            if v < Int64(0) or v >= Int64(limit):
                return -1
            return Int(v)

    @always_inline
    def _dfm_cpu_mxfp4_moe_x_row[
        LIT: DType,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
    ](
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        p: Int,
        t_dim: Int,
        m_lhs: Int,
    ) -> Int:
        comptime if HAS_LHS_IDX:
            return _dfm_cpu_mxfp4_moe_idx_valid[LIT](lhs_idx_ptr[unsafe_offset=p], m_lhs)
        elif X_DIV_ONE:
            return p if (p >= 0 and p < m_lhs) else -1
        else:
            var r = p // t_dim
            return r if (r >= 0 and r < m_lhs) else -1

    @no_inline
    def _dfm_cpu_gather_quant_matmul_mxfp4[
        XT: DType,
        OT: DType,
        RIT: DType,
        LIT: DType,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        packed_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[UInt8, MutAnyOrigin],
        rhs_idx_ptr: Pointer[Scalar[RIT], MutAnyOrigin],
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        pairs: Int,
        e_total: Int,
        n_out: Int,
        k_in: Int,
        m_lhs: Int,
        t_dim: Int,
        max_nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ) -> c_int:
        if pairs <= 0 or n_out <= 0:
            return 0
        if e_total <= 0 or k_in <= 0 or m_lhs <= 0 or ((not HAS_LHS_IDX) and (not X_DIV_ONE) and t_dim <= 0):
            for idx in range(pairs * n_out):
                out_ptr[unsafe_offset=idx] = Scalar[OT](0)
            return 0

        var num_groups = k_in >> 5
        var k_words = k_in >> 3
        var p_exp_stride = n_out * k_words
        var s_exp_stride = n_out * num_groups
        var nw = max(1, max_nw)

        for p in range(pairs):
            var e_idx = _dfm_cpu_mxfp4_moe_idx_valid[RIT](rhs_idx_ptr[unsafe_offset=p], e_total)
            var x_row = _dfm_cpu_mxfp4_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p, t_dim, m_lhs)
            var dst = out_ptr.unsafe_offset(p * n_out)
            if e_idx < 0 or x_row < 0:
                for col in range(n_out):
                    dst[unsafe_offset=col] = Scalar[OT](0)
            else:
                var xr = x_ptr.unsafe_offset(x_row * k_in)
                var pe = packed_ptr.unsafe_offset(e_idx * p_exp_stride)
                var se = s_ptr.unsafe_offset(e_idx * s_exp_stride)
                if _dfm_cpu_quant_matmul_mxfp4[XT, OT, False](
                    xr, pe, se, dst, dst, 1, n_out, k_in, nw, par_fn, par_ctx
                ) != 0:
                    return -1
        return 0
    """
    |> String.trim_trailing()
  end
end
