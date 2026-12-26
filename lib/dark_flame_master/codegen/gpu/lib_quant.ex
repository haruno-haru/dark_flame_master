defmodule DarkFlameMaster.Codegen.GPU.LibQuant do
  @moduledoc false

  import DarkFlameMaster.Codegen.GPU.LibCore,
    only: [arch_is_apple_expr: 0, arch_is_nvidia_expr: 0]

  def emit_gpu_quant_quantize_helper do
    """
    def _dfm_gpu_quant_quantize[
        T: DType,
        BITS: Int,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
    ](
        w_ptr: Pointer[Scalar[T], MutAnyOrigin],
        packed_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[T], MutAnyOrigin],
        b_ptr: Pointer[Scalar[T], MutAnyOrigin],
        rows: Int32,
        k: Int32,
    ):
        comptime PACK_FACTOR = 32 // BITS
        comptime Q_MAX = (1 << BITS) - 1
        comptime HALF = 1 << (BITS - 1)
        comptime Q_POS_MAX = HALF - 1
        comptime WORDS_PER_GROUP = GROUP_SIZE // PACK_FACTOR
        var g_global = Int32(block_idx.x * block_dim.x + thread_idx.x)
        var num_groups = k // Int32(GROUP_SIZE)
        if g_global >= rows * num_groups:
            return
        var row = g_global // num_groups
        var g = g_global - row * num_groups
        var g_start = Int(row * k + g * Int32(GROUP_SIZE))
        var g_off = Int(g_global)

        var sc_eff = Float32(1.0)
        var bi_eff = Float32(0.0)
        comptime if HAS_BIAS:
            var w_min = Float32(w_ptr[unsafe_offset=g_start])
            var w_max = w_min
            for i in range(1, GROUP_SIZE):
                var v = Float32(w_ptr[unsafe_offset=g_start + i])
                if v < w_min:
                    w_min = v
                if v > w_max:
                    w_max = v
            var raw_s = (w_max - w_min) / Float32(Q_MAX)
            var sc_t = Scalar[T](Float32(1.0) if raw_s == Float32(0.0) else raw_s)
            var bi_t = Scalar[T](w_min)
            s_ptr[unsafe_offset=g_off] = sc_t
            b_ptr[unsafe_offset=g_off] = bi_t
            var sc_f = Float32(sc_t)
            sc_eff = Float32(1.0) if sc_f == Float32(0.0) else sc_f
            bi_eff = Float32(bi_t)
        else:
            var max_abs = Float32(0.0)
            for i in range(GROUP_SIZE):
                var av = abs(Float32(w_ptr[unsafe_offset=g_start + i]))
                if av > max_abs:
                    max_abs = av
            var raw_s = max_abs / Float32(Q_POS_MAX)
            var sc_t = Scalar[T](Float32(1.0) if raw_s == Float32(0.0) else raw_s)
            s_ptr[unsafe_offset=g_off] = sc_t
            var sc_f = Float32(sc_t)
            sc_eff = Float32(1.0) if sc_f == Float32(0.0) else sc_f

        var p_base = Int(g_global * Int32(WORDS_PER_GROUP))
        for w_i in range(WORDS_PER_GROUP):
            var word = UInt32(0)
            var elem_base = g_start + w_i * PACK_FACTOR
            for j in range(PACK_FACTOR):
                var fv = Float32(w_ptr[unsafe_offset=elem_base + j])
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
            packed_ptr[unsafe_offset=p_base + w_i] = word
    """
    |> String.trim_trailing()
  end

  def emit_gpu_quant_dequantize_helper do
    """
    @always_inline
    def _dfm_gpu_deq_store16[
        OT: DType,
    ](
        dst_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        dst_off: Int,
        dst_aln16: Bool,
        o0: SIMD[OT, 4],
        o1: SIMD[OT, 4],
        o2: SIMD[OT, 4],
        o3: SIMD[OT, 4],
    ):
        comptime if #{arch_is_apple_expr()}:
            dst_ptr.unsafe_store[width=4](dst_off, o0)
            dst_ptr.unsafe_store[width=4](dst_off + 4, o1)
            dst_ptr.unsafe_store[width=4](dst_off + 8, o2)
            dst_ptr.unsafe_store[width=4](dst_off + 12, o3)
        else:
            if dst_aln16:
                comptime if OT == DType.float32 or OT == DType.float64:
                    dst_ptr.unsafe_store[width=4, alignment=16](dst_off, o0)
                    dst_ptr.unsafe_store[width=4, alignment=16](dst_off + 4, o1)
                    dst_ptr.unsafe_store[width=4, alignment=16](dst_off + 8, o2)
                    dst_ptr.unsafe_store[width=4, alignment=16](dst_off + 12, o3)
                elif OT == DType.float16 or OT == DType.bfloat16:
                    dst_ptr.unsafe_store[width=8, alignment=16](dst_off, o0.join(o1))
                    dst_ptr.unsafe_store[width=8, alignment=16](dst_off + 8, o2.join(o3))
                else:
                    dst_ptr.unsafe_store[width=8, alignment=8](dst_off, o0.join(o1))
                    dst_ptr.unsafe_store[width=8, alignment=8](dst_off + 8, o2.join(o3))
            else:
                dst_ptr.unsafe_store[width=4](dst_off, o0)
                dst_ptr.unsafe_store[width=4](dst_off + 4, o1)
                dst_ptr.unsafe_store[width=4](dst_off + 8, o2)
                dst_ptr.unsafe_store[width=4](dst_off + 12, o3)

    def _dfm_gpu_quant_dequantize[
        ST: DType,
        OT: DType,
        BITS: Int,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
    ](
        packed_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        dst_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        row_offset: Int32,
        chunk_rows: Int32,
        k_in: Int32,
    ):
        comptime HALF = Float32(1 << (BITS - 1))
        comptime C_SHIFT = Int32(1) if GROUP_SIZE == 32 else (Int32(2) if GROUP_SIZE == 64 else Int32(3))
        comptime G_SHIFT = Int32(5) if GROUP_SIZE == 32 else (Int32(6) if GROUP_SIZE == 64 else Int32(7))
        comptime SH4_0 = SIMD[DType.uint32, 4](0, 4, 8, 12)
        comptime SH4_1 = SIMD[DType.uint32, 4](16, 20, 24, 28)
        comptime M4 = SIMD[DType.uint32, 4](0xF)
        comptime SH8 = SIMD[DType.uint32, 4](0, 8, 16, 24)
        comptime M8 = SIMD[DType.uint32, 4](0xFF)
        var idx = Int32(block_idx.x * block_dim.x + thread_idx.x)
        var k_chunks = k_in >> Int32(4)
        if idx >= chunk_rows * k_chunks:
            return
        var local_row = idx // k_chunks
        var c_idx = idx - local_row * k_chunks
        var src_row = row_offset + local_row
        var num_groups = k_in >> G_SHIFT
        var g_idx = c_idx >> C_SHIFT
        var g_off = Int(src_row) * Int(num_groups) + Int(g_idx)
        var sc = Float32(s_ptr[unsafe_offset=g_off])
        var bi = Float32(0.0)
        comptime if HAS_BIAS:
            bi = Float32(b_ptr[unsafe_offset=g_off])
        var dst_off = Int(local_row) * Int(k_in) + Int(c_idx << Int32(4))
        var dst_aln16 = ((Int(dst_ptr) & 15) == 0) and ((Int(k_in) & 15) == 0)

        comptime if BITS == 4:
            var k_words = k_in >> Int32(3)
            var w_off = Int(src_row) * Int(k_words) + Int(c_idx << Int32(1))
            var w0: UInt32
            var w1: UInt32
            comptime if #{arch_is_apple_expr()}:
                w0 = packed_ptr[unsafe_offset=w_off]
                w1 = packed_ptr[unsafe_offset=w_off + 1]
            else:
                if ((Int(packed_ptr) & 7) == 0) and ((Int(k_words) & 1) == 0):
                    var wp = packed_ptr.unsafe_load[width=2, alignment=8](w_off)
                    w0 = wp[0]
                    w1 = wp[1]
                else:
                    w0 = packed_ptr[unsafe_offset=w_off]
                    w1 = packed_ptr[unsafe_offset=w_off + 1]
            var q0 = ((SIMD[DType.uint32, 4](w0) >> SH4_0) & M4).cast[DType.float32]()
            var q1 = ((SIMD[DType.uint32, 4](w0) >> SH4_1) & M4).cast[DType.float32]()
            var q2 = ((SIMD[DType.uint32, 4](w1) >> SH4_0) & M4).cast[DType.float32]()
            var q3 = ((SIMD[DType.uint32, 4](w1) >> SH4_1) & M4).cast[DType.float32]()
            var o0: SIMD[OT, 4]
            var o1: SIMD[OT, 4]
            var o2: SIMD[OT, 4]
            var o3: SIMD[OT, 4]
            comptime if HAS_BIAS:
                o0 = (q0 * sc + bi).cast[OT]()
                o1 = (q1 * sc + bi).cast[OT]()
                o2 = (q2 * sc + bi).cast[OT]()
                o3 = (q3 * sc + bi).cast[OT]()
            else:
                o0 = ((q0 - HALF) * sc).cast[OT]()
                o1 = ((q1 - HALF) * sc).cast[OT]()
                o2 = ((q2 - HALF) * sc).cast[OT]()
                o3 = ((q3 - HALF) * sc).cast[OT]()
            _dfm_gpu_deq_store16[OT](dst_ptr, dst_off, dst_aln16, o0, o1, o2, o3)
        else:
            var k_words = k_in >> Int32(2)
            var w_off = Int(src_row) * Int(k_words) + Int(c_idx << Int32(2))
            var w0: UInt32
            var w1: UInt32
            var w2: UInt32
            var w3: UInt32
            comptime if #{arch_is_apple_expr()}:
                w0 = packed_ptr[unsafe_offset=w_off]
                w1 = packed_ptr[unsafe_offset=w_off + 1]
                w2 = packed_ptr[unsafe_offset=w_off + 2]
                w3 = packed_ptr[unsafe_offset=w_off + 3]
            else:
                if ((Int(packed_ptr) & 15) == 0) and ((Int(k_words) & 3) == 0):
                    var wq = packed_ptr.unsafe_load[width=4, alignment=16](w_off)
                    w0 = wq[0]
                    w1 = wq[1]
                    w2 = wq[2]
                    w3 = wq[3]
                else:
                    w0 = packed_ptr[unsafe_offset=w_off]
                    w1 = packed_ptr[unsafe_offset=w_off + 1]
                    w2 = packed_ptr[unsafe_offset=w_off + 2]
                    w3 = packed_ptr[unsafe_offset=w_off + 3]
            var q0 = ((SIMD[DType.uint32, 4](w0) >> SH8) & M8).cast[DType.float32]()
            var q1 = ((SIMD[DType.uint32, 4](w1) >> SH8) & M8).cast[DType.float32]()
            var q2 = ((SIMD[DType.uint32, 4](w2) >> SH8) & M8).cast[DType.float32]()
            var q3 = ((SIMD[DType.uint32, 4](w3) >> SH8) & M8).cast[DType.float32]()
            var o0: SIMD[OT, 4]
            var o1: SIMD[OT, 4]
            var o2: SIMD[OT, 4]
            var o3: SIMD[OT, 4]
            comptime if HAS_BIAS:
                o0 = (q0 * sc + bi).cast[OT]()
                o1 = (q1 * sc + bi).cast[OT]()
                o2 = (q2 * sc + bi).cast[OT]()
                o3 = (q3 * sc + bi).cast[OT]()
            else:
                o0 = ((q0 - HALF) * sc).cast[OT]()
                o1 = ((q1 - HALF) * sc).cast[OT]()
                o2 = ((q2 - HALF) * sc).cast[OT]()
                o3 = ((q3 - HALF) * sc).cast[OT]()
            _dfm_gpu_deq_store16[OT](dst_ptr, dst_off, dst_aln16, o0, o1, o2, o3)
    """
    |> String.trim_trailing()
  end

  def emit_gpu_unpack_w4_helper do
    """
    @always_inline
    def _dfm_unpack_w4_one8[CENTERED: Bool = False](word: UInt32) -> SIMD[DType.float32, 8]:
        comptime BIAS = SIMD[DType.float16, 2](1032.0) if CENTERED else SIMD[DType.float16, 2](1024.0)
        var p04 = bitcast[DType.float16, 2]((word & UInt32(0x000F000F)) | UInt32(0x64006400)) - BIAS
        var p15 = bitcast[DType.float16, 2](((word >> UInt32(4)) & UInt32(0x000F000F)) | UInt32(0x64006400)) - BIAS
        var p26 = bitcast[DType.float16, 2](((word >> UInt32(8)) & UInt32(0x000F000F)) | UInt32(0x64006400)) - BIAS
        var p37 = bitcast[DType.float16, 2](((word >> UInt32(12)) & UInt32(0x000F000F)) | UInt32(0x64006400)) - BIAS
        return SIMD[DType.float16, 8](p04[0], p15[0], p26[0], p37[0], p04[1], p15[1], p26[1], p37[1]).cast[DType.float32]()
    """
    |> String.trim_trailing()
  end

  def emit_gpu_unpack_w4_mma_helper do
    """
    @always_inline
    def _dfm_unpack_w4_mma_pair[
        DT: DType,
        HAS_BIAS: Bool,
    ](
        word: UInt32,
        sh: UInt32,
        sc2: SIMD[DT, 2],
        bi2: SIMD[DT, 2],
    ) -> SIMD[DT, 2]:
        var u = word >> sh
        comptime if DT == DType.float16:
            var lo = (u & UInt32(0x0000000F)) | UInt32(0x64006400)
            var p = ((u << UInt32(12)) & UInt32(0x000F0000)) | lo
            comptime if HAS_BIAS:
                var q = bitcast[DType.float16, 2](p) - SIMD[DType.float16, 2](1024.0)
                return rebind[SIMD[DT, 2]](q * rebind[SIMD[DType.float16, 2]](sc2) + rebind[SIMD[DType.float16, 2]](bi2))
            else:
                var q = bitcast[DType.float16, 2](p) - SIMD[DType.float16, 2](1032.0)
                return rebind[SIMD[DT, 2]](q * rebind[SIMD[DType.float16, 2]](sc2))
        else:
            var lo = (u & UInt32(0x0000000F)) | UInt32(0x43004300)
            var p = ((u << UInt32(12)) & UInt32(0x000F0000)) | lo
            comptime if HAS_BIAS:
                var q = bitcast[DType.bfloat16, 2](p) - SIMD[DType.bfloat16, 2](128.0)
                return rebind[SIMD[DT, 2]](q * rebind[SIMD[DType.bfloat16, 2]](sc2) + rebind[SIMD[DType.bfloat16, 2]](bi2))
            else:
                var q = bitcast[DType.bfloat16, 2](p) - SIMD[DType.bfloat16, 2](136.0)
                return rebind[SIMD[DT, 2]](q * rebind[SIMD[DType.bfloat16, 2]](sc2))
    """
    |> String.trim_trailing()
  end

  def emit_gpu_qmm_gemv_w4_helper do
    """
    @always_inline
    def _dfm_w4_gemv_bm1_nv_w4[
        XT: DType,
        ST: DType,
        OT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_RES: Bool,
        NR: Int,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        res_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        row_base: Int32,
        lane: Int32,
        n_out: Int32,
        k_words: Int32,
        k_quads: Int32,
        num_groups: Int32,
    ):
        comptime QG_SHIFT = Int32(0) if GROUP_SIZE == 32 else (Int32(1) if GROUP_SIZE == 64 else Int32(2))
        comptime X_ALN = 8 if (XT == DType.int8 or XT == DType.uint8 or XT == DType.float8_e4m3fn or XT == DType.float8_e5m2) else 16
        var a0 = Float32(0.0)
        var a1 = Float32(0.0)
        var a2 = Float32(0.0)
        var a3 = Float32(0.0)
        var q_idx = lane
        while q_idx < k_quads:
            var w_off = q_idx << Int32(2)
            var k_off = Int(q_idx << Int32(5))
            var g_idx = q_idx >> QG_SHIFT
            comptime if NR == 1:
                var w_base = Int(row_base) * Int(k_words) + Int(w_off)
                var wd = w_ptr.unsafe_load[width=4, alignment=16](w_base)
                var x0 = x_ptr.unsafe_load[width=8, alignment=X_ALN](k_off).cast[DType.float32]()
                var qv = x0 * _dfm_unpack_w4_one8[not HAS_BIAS](wd[0])
                var xv = x0
                var x1 = x_ptr.unsafe_load[width=8, alignment=X_ALN](k_off + 8).cast[DType.float32]()
                qv += x1 * _dfm_unpack_w4_one8[not HAS_BIAS](wd[1])
                comptime if HAS_BIAS:
                    xv += x1
                var x2 = x_ptr.unsafe_load[width=8, alignment=X_ALN](k_off + 16).cast[DType.float32]()
                qv += x2 * _dfm_unpack_w4_one8[not HAS_BIAS](wd[2])
                comptime if HAS_BIAS:
                    xv += x2
                var x3 = x_ptr.unsafe_load[width=8, alignment=X_ALN](k_off + 24).cast[DType.float32]()
                qv += x3 * _dfm_unpack_w4_one8[not HAS_BIAS](wd[3])
                comptime if HAS_BIAS:
                    xv += x3
                var qdot = qv.reduce_add()
                var g = Int(row_base) * Int(num_groups) + Int(g_idx)
                var s = Float32(s_ptr[unsafe_offset=g])
                comptime if HAS_BIAS:
                    var xsum = xv.reduce_add()
                    a0 += s * qdot + Float32(b_ptr[unsafe_offset=g]) * xsum
                else:
                    _ = xv
                    a0 += s * qdot
            else:
                var x0 = x_ptr.unsafe_load[width=8, alignment=X_ALN](k_off).cast[DType.float32]()
                var x1 = x_ptr.unsafe_load[width=8, alignment=X_ALN](k_off + 8).cast[DType.float32]()
                var x2 = x_ptr.unsafe_load[width=8, alignment=X_ALN](k_off + 16).cast[DType.float32]()
                var x3 = x_ptr.unsafe_load[width=8, alignment=X_ALN](k_off + 24).cast[DType.float32]()
                var xsum = ((x0 + x1) + (x2 + x3)).reduce_add() if HAS_BIAS else Float32(0.0)

                comptime for r in range(NR):
                    var row = row_base + Int32(r)
                    if row < n_out:
                        var w_base = Int(row) * Int(k_words) + Int(w_off)
                        var wd = w_ptr.unsafe_load[width=4, alignment=16](w_base)
                        var d01 = x0 * _dfm_unpack_w4_one8[not HAS_BIAS](wd[0]) + x1 * _dfm_unpack_w4_one8[not HAS_BIAS](wd[1])
                        var d23 = x2 * _dfm_unpack_w4_one8[not HAS_BIAS](wd[2]) + x3 * _dfm_unpack_w4_one8[not HAS_BIAS](wd[3])
                        var qdot = (d01 + d23).reduce_add()
                        var g = Int(row) * Int(num_groups) + Int(g_idx)
                        var s = Float32(s_ptr[unsafe_offset=g])
                        var contrib: Float32
                        comptime if HAS_BIAS:
                            contrib = s * qdot + Float32(b_ptr[unsafe_offset=g]) * xsum
                        else:
                            contrib = s * qdot
                        comptime if r == 0:
                            a0 += contrib
                        elif r == 1:
                            a1 += contrib
                        elif r == 2:
                            a2 += contrib
                        else:
                            a3 += contrib

            q_idx += Int32(WARP_SIZE)

        var t0 = warp_sum(a0)
        if lane == 0:
            var o0 = Int(row_base)
            comptime if HAS_RES:
                out_ptr[unsafe_offset=o0] = Scalar[OT](t0 + Float32(res_ptr[unsafe_offset=o0]))
            else:
                out_ptr[unsafe_offset=o0] = Scalar[OT](t0)
        comptime if NR >= 2:
            var t1 = warp_sum(a1)
            if lane == 0 and row_base + Int32(1) < n_out:
                var o1 = Int(row_base + Int32(1))
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=o1] = Scalar[OT](t1 + Float32(res_ptr[unsafe_offset=o1]))
                else:
                    out_ptr[unsafe_offset=o1] = Scalar[OT](t1)
        comptime if NR >= 4:
            var t2 = warp_sum(a2)
            var t3 = warp_sum(a3)
            if lane == 0 and row_base + Int32(2) < n_out:
                var o2 = Int(row_base + Int32(2))
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=o2] = Scalar[OT](t2 + Float32(res_ptr[unsafe_offset=o2]))
                else:
                    out_ptr[unsafe_offset=o2] = Scalar[OT](t2)
            if lane == 0 and row_base + Int32(3) < n_out:
                var o3 = Int(row_base + Int32(3))
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=o3] = Scalar[OT](t3 + Float32(res_ptr[unsafe_offset=o3]))
                else:
                    out_ptr[unsafe_offset=o3] = Scalar[OT](t3)

    @always_inline
    def _dfm_w4_gemv_bm1_nv[
        XT: DType,
        ST: DType,
        OT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_RES: Bool,
        NR: Int,
        ALIGNED: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        res_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        row_base: Int32,
        lane: Int32,
        n_out: Int32,
        k_words: Int32,
        k_pairs: Int32,
        num_groups: Int32,
    ):
        comptime PG_SHIFT = Int32(1) if GROUP_SIZE == 32 else (Int32(2) if GROUP_SIZE == 64 else Int32(3))
        comptime X_ALN = 8 if (XT == DType.int8 or XT == DType.uint8 or XT == DType.float8_e4m3fn or XT == DType.float8_e5m2) else 16
        var a0 = Float32(0.0)
        var a1 = Float32(0.0)
        var a2 = Float32(0.0)
        var a3 = Float32(0.0)
        var p_idx = lane
        while p_idx < k_pairs:
            var w_off = p_idx << Int32(1)
            var k_off = Int(p_idx << Int32(4))
            var g_idx = p_idx >> PG_SHIFT
            var x0: SIMD[DType.float32, 8]
            var x1: SIMD[DType.float32, 8]
            comptime if ALIGNED:
                x0 = x_ptr.unsafe_load[width=8, alignment=X_ALN](k_off).cast[DType.float32]()
                x1 = x_ptr.unsafe_load[width=8, alignment=X_ALN](k_off + 8).cast[DType.float32]()
            else:
                x0 = x_ptr.unsafe_load[width=8](k_off).cast[DType.float32]()
                x1 = x_ptr.unsafe_load[width=8](k_off + 8).cast[DType.float32]()
            var xsum = (x0 + x1).reduce_add() if HAS_BIAS else Float32(0.0)

            comptime for r in range(NR):
                var row = row_base + Int32(r)
                if row < n_out:
                    var w_base = Int(row) * Int(k_words) + Int(w_off)
                    var w0: UInt32
                    var w1: UInt32
                    comptime if ALIGNED:
                        var wd = w_ptr.unsafe_load[width=2, alignment=8](w_base)
                        w0 = wd[0]
                        w1 = wd[1]
                    else:
                        w0 = w_ptr[unsafe_offset=w_base]
                        w1 = w_ptr[unsafe_offset=w_base + 1]
                    var d0 = x0 * _dfm_unpack_w4_one8[not HAS_BIAS](w0) + x1 * _dfm_unpack_w4_one8[not HAS_BIAS](w1)
                    var qdot = d0.reduce_add()
                    var g = Int(row) * Int(num_groups) + Int(g_idx)
                    var s = Float32(s_ptr[unsafe_offset=g])
                    var contrib: Float32
                    comptime if HAS_BIAS:
                        contrib = s * qdot + Float32(b_ptr[unsafe_offset=g]) * xsum
                    else:
                        contrib = s * qdot
                    comptime if r == 0:
                        a0 += contrib
                    elif r == 1:
                        a1 += contrib
                    elif r == 2:
                        a2 += contrib
                    else:
                        a3 += contrib

            p_idx += Int32(WARP_SIZE)

        var t0 = warp_sum(a0)
        if lane == 0:
            var o0 = Int(row_base)
            comptime if HAS_RES:
                out_ptr[unsafe_offset=o0] = Scalar[OT](t0 + Float32(res_ptr[unsafe_offset=o0]))
            else:
                out_ptr[unsafe_offset=o0] = Scalar[OT](t0)
        comptime if NR >= 2:
            var t1 = warp_sum(a1)
            if lane == 0 and row_base + Int32(1) < n_out:
                var o1 = Int(row_base + Int32(1))
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=o1] = Scalar[OT](t1 + Float32(res_ptr[unsafe_offset=o1]))
                else:
                    out_ptr[unsafe_offset=o1] = Scalar[OT](t1)
        comptime if NR >= 4:
            var t2 = warp_sum(a2)
            var t3 = warp_sum(a3)
            if lane == 0 and row_base + Int32(2) < n_out:
                var o2 = Int(row_base + Int32(2))
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=o2] = Scalar[OT](t2 + Float32(res_ptr[unsafe_offset=o2]))
                else:
                    out_ptr[unsafe_offset=o2] = Scalar[OT](t2)
            if lane == 0 and row_base + Int32(3) < n_out:
                var o3 = Int(row_base + Int32(3))
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=o3] = Scalar[OT](t3 + Float32(res_ptr[unsafe_offset=o3]))
                else:
                    out_ptr[unsafe_offset=o3] = Scalar[OT](t3)

    @always_inline
    def _dfm_w4_gemv_bm1_w4[
        XT: DType,
        ST: DType,
        OT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_RES: Bool,
        NR: Int,
        ALIGNED: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        res_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        row_base: Int32,
        lane: Int32,
        n_out: Int32,
        k_words: Int32,
        k_quads: Int32,
        num_groups: Int32,
    ):
        comptime QG_SHIFT = Int32(0) if GROUP_SIZE == 32 else (Int32(1) if GROUP_SIZE == 64 else Int32(2))
        comptime X_ALN = 8 if (XT == DType.int8 or XT == DType.uint8 or XT == DType.float8_e4m3fn or XT == DType.float8_e5m2) else 16
        comptime SH0 = SIMD[DType.uint32, 4](0, 4, 8, 12)
        comptime SH1 = SIMD[DType.uint32, 4](16, 20, 24, 28)
        comptime M4 = SIMD[DType.uint32, 4](0xF)
        var a0 = Float32(0.0)
        var a1 = Float32(0.0)
        var a2 = Float32(0.0)
        var a3 = Float32(0.0)
        var q_idx = lane
        while q_idx < k_quads:
            var w_off = q_idx << Int32(2)
            var k_off = Int(q_idx << Int32(5))
            var g_idx = q_idx >> QG_SHIFT
            var x0: SIMD[DType.float32, 8]
            var x1: SIMD[DType.float32, 8]
            var x2: SIMD[DType.float32, 8]
            var x3: SIMD[DType.float32, 8]
            comptime if ALIGNED:
                x0 = x_ptr.unsafe_load[width=8, alignment=X_ALN](k_off).cast[DType.float32]()
                x1 = x_ptr.unsafe_load[width=8, alignment=X_ALN](k_off + 8).cast[DType.float32]()
                x2 = x_ptr.unsafe_load[width=8, alignment=X_ALN](k_off + 16).cast[DType.float32]()
                x3 = x_ptr.unsafe_load[width=8, alignment=X_ALN](k_off + 24).cast[DType.float32]()
            else:
                x0 = x_ptr.unsafe_load[width=8](k_off).cast[DType.float32]()
                x1 = x_ptr.unsafe_load[width=8](k_off + 8).cast[DType.float32]()
                x2 = x_ptr.unsafe_load[width=8](k_off + 16).cast[DType.float32]()
                x3 = x_ptr.unsafe_load[width=8](k_off + 24).cast[DType.float32]()
            var xsum = ((x0 + x1) + (x2 + x3)).reduce_add() if HAS_BIAS else Float32(0.0)
            var x0a = x0.slice[4, offset=0]()
            var x0b = x0.slice[4, offset=4]()
            var x1a = x1.slice[4, offset=0]()
            var x1b = x1.slice[4, offset=4]()
            var x2a = x2.slice[4, offset=0]()
            var x2b = x2.slice[4, offset=4]()
            var x3a = x3.slice[4, offset=0]()
            var x3b = x3.slice[4, offset=4]()

            comptime for r in range(NR):
                var row = row_base + Int32(r)
                if row < n_out:
                    var w_base = Int(row) * Int(k_words) + Int(w_off)
                    var wd: SIMD[DType.uint32, 4]
                    comptime if ALIGNED:
                        wd = w_ptr.unsafe_load[width=4, alignment=16](w_base)
                    else:
                        wd = w_ptr.unsafe_load[width=4](w_base)
                    var d0: SIMD[DType.float32, 4]
                    comptime if HAS_BIAS:
                        d0 = x0a * ((SIMD[DType.uint32, 4](wd[0]) >> SH0) & M4).cast[DType.float32]()
                        d0 += x0b * ((SIMD[DType.uint32, 4](wd[0]) >> SH1) & M4).cast[DType.float32]()
                        d0 += x1a * ((SIMD[DType.uint32, 4](wd[1]) >> SH0) & M4).cast[DType.float32]()
                        d0 += x1b * ((SIMD[DType.uint32, 4](wd[1]) >> SH1) & M4).cast[DType.float32]()
                        d0 += x2a * ((SIMD[DType.uint32, 4](wd[2]) >> SH0) & M4).cast[DType.float32]()
                        d0 += x2b * ((SIMD[DType.uint32, 4](wd[2]) >> SH1) & M4).cast[DType.float32]()
                        d0 += x3a * ((SIMD[DType.uint32, 4](wd[3]) >> SH0) & M4).cast[DType.float32]()
                        d0 += x3b * ((SIMD[DType.uint32, 4](wd[3]) >> SH1) & M4).cast[DType.float32]()
                    else:
                        comptime Q_HALF = SIMD[DType.float32, 4](8.0)
                        d0 = x0a * (((SIMD[DType.uint32, 4](wd[0]) >> SH0) & M4).cast[DType.float32]() - Q_HALF)
                        d0 += x0b * (((SIMD[DType.uint32, 4](wd[0]) >> SH1) & M4).cast[DType.float32]() - Q_HALF)
                        d0 += x1a * (((SIMD[DType.uint32, 4](wd[1]) >> SH0) & M4).cast[DType.float32]() - Q_HALF)
                        d0 += x1b * (((SIMD[DType.uint32, 4](wd[1]) >> SH1) & M4).cast[DType.float32]() - Q_HALF)
                        d0 += x2a * (((SIMD[DType.uint32, 4](wd[2]) >> SH0) & M4).cast[DType.float32]() - Q_HALF)
                        d0 += x2b * (((SIMD[DType.uint32, 4](wd[2]) >> SH1) & M4).cast[DType.float32]() - Q_HALF)
                        d0 += x3a * (((SIMD[DType.uint32, 4](wd[3]) >> SH0) & M4).cast[DType.float32]() - Q_HALF)
                        d0 += x3b * (((SIMD[DType.uint32, 4](wd[3]) >> SH1) & M4).cast[DType.float32]() - Q_HALF)
                    var g = Int(row) * Int(num_groups) + Int(g_idx)
                    var s = Float32(s_ptr[unsafe_offset=g])
                    var contrib: Float32
                    comptime if HAS_BIAS:
                        contrib = s * d0.reduce_add() + Float32(b_ptr[unsafe_offset=g]) * xsum
                    else:
                        contrib = s * d0.reduce_add()
                    comptime if r == 0:
                        a0 += contrib
                    elif r == 1:
                        a1 += contrib
                    elif r == 2:
                        a2 += contrib
                    else:
                        a3 += contrib

            q_idx += Int32(WARP_SIZE)

        var t0 = warp_sum(a0)
        if lane == 0:
            var o0 = Int(row_base)
            comptime if HAS_RES:
                out_ptr[unsafe_offset=o0] = Scalar[OT](t0 + Float32(res_ptr[unsafe_offset=o0]))
            else:
                out_ptr[unsafe_offset=o0] = Scalar[OT](t0)
        comptime if NR >= 2:
            var t1 = warp_sum(a1)
            if lane == 0 and row_base + Int32(1) < n_out:
                var o1 = Int(row_base + Int32(1))
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=o1] = Scalar[OT](t1 + Float32(res_ptr[unsafe_offset=o1]))
                else:
                    out_ptr[unsafe_offset=o1] = Scalar[OT](t1)
        comptime if NR >= 4:
            var t2 = warp_sum(a2)
            var t3 = warp_sum(a3)
            if lane == 0 and row_base + Int32(2) < n_out:
                var o2 = Int(row_base + Int32(2))
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=o2] = Scalar[OT](t2 + Float32(res_ptr[unsafe_offset=o2]))
                else:
                    out_ptr[unsafe_offset=o2] = Scalar[OT](t2)
            if lane == 0 and row_base + Int32(3) < n_out:
                var o3 = Int(row_base + Int32(3))
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=o3] = Scalar[OT](t3 + Float32(res_ptr[unsafe_offset=o3]))
                else:
                    out_ptr[unsafe_offset=o3] = Scalar[OT](t3)

    @always_inline
    def _dfm_w4_gemv_bm4_warp[
        XT: DType,
        ST: DType,
        OT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_RES: Bool,
        ALIGNED: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        res_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        m_base: Int,
        m_total: Int,
        row: Int32,
        lane: Int32,
        n_out: Int32,
        k_in: Int32,
        k_words: Int32,
        k_pairs: Int32,
        num_groups: Int32,
    ):
        comptime PG_SHIFT = Int32(1) if GROUP_SIZE == 32 else (Int32(2) if GROUP_SIZE == 64 else Int32(3))
        comptime X_ALN = 8 if (XT == DType.int8 or XT == DType.uint8 or XT == DType.float8_e4m3fn or XT == DType.float8_e5m2) else 16
        comptime SH0 = SIMD[DType.uint32, 4](0, 4, 8, 12)
        comptime SH1 = SIMD[DType.uint32, 4](16, 20, 24, 28)
        comptime M4 = SIMD[DType.uint32, 4](0xF)
        var a0 = Float32(0.0)
        var a1 = Float32(0.0)
        var a2 = Float32(0.0)
        var a3 = Float32(0.0)
        var p_idx = lane
        while p_idx < k_pairs:
            var w_off = p_idx << Int32(1)
            var k_off = p_idx << Int32(4)
            var g_idx = p_idx >> PG_SHIFT
            var w_base = Int(row) * Int(k_words) + Int(w_off)
            var wda: UInt32
            var wdb: UInt32
            comptime if ALIGNED:
                var wd = w_ptr.unsafe_load[width=2, alignment=8](w_base)
                wda = wd[0]
                wdb = wd[1]
            else:
                wda = w_ptr[unsafe_offset=w_base]
                wdb = w_ptr[unsafe_offset=w_base + 1]
            var g_off = Int(row) * Int(num_groups) + Int(g_idx)
            var sc = Float32(s_ptr[unsafe_offset=g_off])
            var q0 = ((SIMD[DType.uint32, 4](wda) >> SH0) & M4).cast[DType.float32]()
            var q1 = ((SIMD[DType.uint32, 4](wda) >> SH1) & M4).cast[DType.float32]()
            var q2 = ((SIMD[DType.uint32, 4](wdb) >> SH0) & M4).cast[DType.float32]()
            var q3 = ((SIMD[DType.uint32, 4](wdb) >> SH1) & M4).cast[DType.float32]()
            var w0: SIMD[DType.float32, 8]
            var w1: SIMD[DType.float32, 8]
            comptime if HAS_BIAS:
                var bi = Float32(b_ptr[unsafe_offset=g_off])
                w0 = q0.join(q1) * sc + bi
                w1 = q2.join(q3) * sc + bi
            else:
                w0 = (q0.join(q1) - Float32(8.0)) * sc
                w1 = (q2.join(q3) - Float32(8.0)) * sc

            comptime for mi in range(4):
                if m_base + mi < m_total:
                    var bx = (m_base + mi) * Int(k_in) + Int(k_off)
                    var xv0: SIMD[DType.float32, 8]
                    var xv1: SIMD[DType.float32, 8]
                    comptime if ALIGNED:
                        xv0 = x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]()
                        xv1 = x_ptr.unsafe_load[width=8, alignment=X_ALN](bx + 8).cast[DType.float32]()
                    else:
                        xv0 = x_ptr.unsafe_load[width=8](bx).cast[DType.float32]()
                        xv1 = x_ptr.unsafe_load[width=8](bx + 8).cast[DType.float32]()
                    var dot_m = (xv0 * w0 + xv1 * w1).reduce_add()
                    comptime if mi == 0:
                        a0 += dot_m
                    elif mi == 1:
                        a1 += dot_m
                    elif mi == 2:
                        a2 += dot_m
                    else:
                        a3 += dot_m
            p_idx += Int32(WARP_SIZE)

        var t0 = warp_sum(a0)
        var t1 = warp_sum(a1)
        var t2 = warp_sum(a2)
        var t3 = warp_sum(a3)
        if lane == 0:
            if m_base < m_total:
                var om0 = m_base * Int(n_out) + Int(row)
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=om0] = Scalar[OT](t0 + Float32(res_ptr[unsafe_offset=om0]))
                else:
                    out_ptr[unsafe_offset=om0] = Scalar[OT](t0)
            if m_base + 1 < m_total:
                var om1 = (m_base + 1) * Int(n_out) + Int(row)
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=om1] = Scalar[OT](t1 + Float32(res_ptr[unsafe_offset=om1]))
                else:
                    out_ptr[unsafe_offset=om1] = Scalar[OT](t1)
            if m_base + 2 < m_total:
                var om2 = (m_base + 2) * Int(n_out) + Int(row)
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=om2] = Scalar[OT](t2 + Float32(res_ptr[unsafe_offset=om2]))
                else:
                    out_ptr[unsafe_offset=om2] = Scalar[OT](t2)
            if m_base + 3 < m_total:
                var om3 = (m_base + 3) * Int(n_out) + Int(row)
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=om3] = Scalar[OT](t3 + Float32(res_ptr[unsafe_offset=om3]))
                else:
                    out_ptr[unsafe_offset=om3] = Scalar[OT](t3)

    def _dfm_gpu_qmm_gemv_w4[
        XT: DType,
        ST: DType,
        OT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_RES: Bool,
        NR: Int,
        BM: Int,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        res_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        m_total: Int64,
        n_out: Int32,
        k_in: Int32,
    ):
        comptime BLOCK = 128
        comptime NWARPS = BLOCK // WARP_SIZE
        comptime WARP_ITERS = 4 // NWARPS
        comptime G_SHIFT = Int32(5) if GROUP_SIZE == 32 else (Int32(6) if GROUP_SIZE == 64 else Int32(7))
        comptime X_ALN = 8 if (XT == DType.int8 or XT == DType.uint8 or XT == DType.float8_e4m3fn or XT == DType.float8_e5m2) else 16

        var tid = Int32(thread_idx.x)
        var lane = tid % Int32(WARP_SIZE)
        var warp_id = tid // Int32(WARP_SIZE)
        var k_words = k_in >> Int32(3)
        var k_pairs = k_words >> Int32(1)
        var k_quads = k_words >> Int32(2)
        var num_groups = k_in >> G_SHIFT

        comptime if BM == 1:
            comptime if #{arch_is_nvidia_expr()}:
                var aln16 = ((Int(x_ptr) & (X_ALN - 1)) == 0) and ((Int(w_ptr) & 15) == 0) and ((Int(k_words) & 3) == 0)
                if aln16:
                    comptime for w_iter in range(WARP_ITERS):
                        var warp_slot = warp_id + Int32(w_iter * NWARPS)
                        var row_base = (Int32(block_idx.x) * Int32(4) + warp_slot) * Int32(NR)
                        if row_base < n_out:
                            _dfm_w4_gemv_bm1_nv_w4[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, NR](
                                x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, row_base, lane, n_out, k_words, k_quads, num_groups
                            )
                else:
                    comptime for w_iter in range(WARP_ITERS):
                        var warp_slot = warp_id + Int32(w_iter * NWARPS)
                        var row_base = (Int32(block_idx.x) * Int32(4) + warp_slot) * Int32(NR)
                        if row_base < n_out:
                            _dfm_w4_gemv_bm1_nv[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, NR, False](
                                x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, row_base, lane, n_out, k_words, k_pairs, num_groups
                            )
            elif #{arch_is_apple_expr()}:
                comptime for w_iter in range(WARP_ITERS):
                    var warp_slot = warp_id + Int32(w_iter * NWARPS)
                    var row_base = (Int32(block_idx.x) * Int32(4) + warp_slot) * Int32(NR)
                    if row_base < n_out:
                        _dfm_w4_gemv_bm1_w4[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, NR, False](
                            x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, row_base, lane, n_out, k_words, k_quads, num_groups
                        )
            else:
                var aln = ((Int(x_ptr) & (X_ALN - 1)) == 0) and ((Int(w_ptr) & 15) == 0) and ((Int(k_words) & 3) == 0)
                if aln:
                    comptime for w_iter in range(WARP_ITERS):
                        var warp_slot = warp_id + Int32(w_iter * NWARPS)
                        var row_base = (Int32(block_idx.x) * Int32(4) + warp_slot) * Int32(NR)
                        if row_base < n_out:
                            _dfm_w4_gemv_bm1_w4[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, NR, True](
                                x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, row_base, lane, n_out, k_words, k_quads, num_groups
                            )
                else:
                    comptime for w_iter in range(WARP_ITERS):
                        var warp_slot = warp_id + Int32(w_iter * NWARPS)
                        var row_base = (Int32(block_idx.x) * Int32(4) + warp_slot) * Int32(NR)
                        if row_base < n_out:
                            _dfm_w4_gemv_bm1_w4[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, NR, False](
                                x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, row_base, lane, n_out, k_words, k_quads, num_groups
                            )
        else:
            var m_base = Int(block_idx.y) * 4
            var m_stride = Int(grid_dim.y) * 4
            var m_limit = Int(m_total)
            comptime if #{arch_is_apple_expr()}:
                while m_base < m_limit:
                    comptime for w_iter in range(WARP_ITERS):
                        var warp_slot = warp_id + Int32(w_iter * NWARPS)
                        var row = Int32(block_idx.x) * Int32(4) + warp_slot
                        if row < n_out:
                            _dfm_w4_gemv_bm4_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, False](
                                x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, m_base, m_limit, row, lane, n_out, k_in, k_words, k_pairs, num_groups
                            )
                    m_base += m_stride
            else:
                var aln = ((Int(x_ptr) & (X_ALN - 1)) == 0) and ((Int(w_ptr) & 7) == 0) and ((Int(k_words) & 1) == 0) and ((Int(k_in) & 15) == 0)
                while m_base < m_limit:
                    if aln:
                        comptime for w_iter in range(WARP_ITERS):
                            var warp_slot = warp_id + Int32(w_iter * NWARPS)
                            var row = Int32(block_idx.x) * Int32(4) + warp_slot
                            if row < n_out:
                                _dfm_w4_gemv_bm4_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, True](
                                    x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, m_base, m_limit, row, lane, n_out, k_in, k_words, k_pairs, num_groups
                                )
                    else:
                        comptime for w_iter in range(WARP_ITERS):
                            var warp_slot = warp_id + Int32(w_iter * NWARPS)
                            var row = Int32(block_idx.x) * Int32(4) + warp_slot
                            if row < n_out:
                                _dfm_w4_gemv_bm4_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, False](
                                    x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, m_base, m_limit, row, lane, n_out, k_in, k_words, k_pairs, num_groups
                                )
                    m_base += m_stride
    """
    |> String.trim_trailing()
  end

  def emit_gpu_qmm_gemv_w8_helper do
    """
    @always_inline
    def _dfm_w8_gemv_bm1_warp[
        XT: DType,
        ST: DType,
        OT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_RES: Bool,
        NR: Int,
        ALIGNED: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        res_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        row_base: Int32,
        lane: Int32,
        n_out: Int32,
        k_words: Int32,
        k_pairs: Int32,
        num_groups: Int32,
    ):
        comptime PG_SHIFT = Int32(2) if GROUP_SIZE == 32 else (Int32(3) if GROUP_SIZE == 64 else Int32(4))
        comptime X_ALN = 8 if (XT == DType.int8 or XT == DType.uint8 or XT == DType.float8_e4m3fn or XT == DType.float8_e5m2) else 16
        comptime SH8 = SIMD[DType.uint32, 4](0, 8, 16, 24)
        comptime M8 = SIMD[DType.uint32, 4](0xFF)
        var a0 = Float32(0.0)
        var a1 = Float32(0.0)
        var p_idx = lane
        while p_idx < k_pairs:
            var w_off = p_idx << Int32(1)
            var k_off = Int(p_idx << Int32(3))
            var g_idx = p_idx >> PG_SHIFT
            var xv: SIMD[DType.float32, 8]
            comptime if ALIGNED:
                xv = x_ptr.unsafe_load[width=8, alignment=X_ALN](k_off).cast[DType.float32]()
            else:
                xv = x_ptr.unsafe_load[width=8](k_off).cast[DType.float32]()
            var xsum = xv.reduce_add()
            var x0 = xv.slice[4, offset=0]()
            var x1 = xv.slice[4, offset=4]()

            comptime for r in range(NR):
                var row = row_base + Int32(r)
                if row < n_out:
                    var w_base = Int(row) * Int(k_words) + Int(w_off)
                    var w0: UInt32
                    var w1: UInt32
                    comptime if ALIGNED:
                        var wd = w_ptr.unsafe_load[width=2, alignment=8](w_base)
                        w0 = wd[0]
                        w1 = wd[1]
                    else:
                        w0 = w_ptr[unsafe_offset=w_base]
                        w1 = w_ptr[unsafe_offset=w_base + 1]
                    var q0 = ((SIMD[DType.uint32, 4](w0) >> SH8) & M8).cast[DType.float32]()
                    var q1 = ((SIMD[DType.uint32, 4](w1) >> SH8) & M8).cast[DType.float32]()
                    var g = Int(row) * Int(num_groups) + Int(g_idx)
                    var s = Float32(s_ptr[unsafe_offset=g])
                    var dot = (x0 * q0 + x1 * q1).reduce_add()
                    var contrib: Float32
                    comptime if HAS_BIAS:
                        contrib = s * dot + Float32(b_ptr[unsafe_offset=g]) * xsum
                    else:
                        contrib = s * (dot - Float32(128.0) * xsum)
                    comptime if r == 0:
                        a0 += contrib
                    else:
                        a1 += contrib

            p_idx += Int32(WARP_SIZE)

        var t0 = warp_sum(a0)
        if lane == 0:
            var o0 = Int(row_base)
            comptime if HAS_RES:
                out_ptr[unsafe_offset=o0] = Scalar[OT](t0 + Float32(res_ptr[unsafe_offset=o0]))
            else:
                out_ptr[unsafe_offset=o0] = Scalar[OT](t0)
        comptime if NR >= 2:
            var t1 = warp_sum(a1)
            if lane == 0 and row_base + Int32(1) < n_out:
                var o1 = Int(row_base + Int32(1))
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=o1] = Scalar[OT](t1 + Float32(res_ptr[unsafe_offset=o1]))
                else:
                    out_ptr[unsafe_offset=o1] = Scalar[OT](t1)

    @always_inline
    def _dfm_w8_gemv_bm4_warp[
        XT: DType,
        ST: DType,
        OT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_RES: Bool,
        ALIGNED: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        res_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        m_base: Int,
        m_total: Int,
        row: Int32,
        lane: Int32,
        n_out: Int32,
        k_in: Int32,
        k_words: Int32,
        k_pairs: Int32,
        num_groups: Int32,
    ):
        comptime PG_SHIFT = Int32(2) if GROUP_SIZE == 32 else (Int32(3) if GROUP_SIZE == 64 else Int32(4))
        comptime X_ALN = 8 if (XT == DType.int8 or XT == DType.uint8 or XT == DType.float8_e4m3fn or XT == DType.float8_e5m2) else 16
        comptime SH8 = SIMD[DType.uint32, 4](0, 8, 16, 24)
        comptime M8 = SIMD[DType.uint32, 4](0xFF)
        var a0 = Float32(0.0)
        var a1 = Float32(0.0)
        var a2 = Float32(0.0)
        var a3 = Float32(0.0)
        var p_idx = lane
        while p_idx < k_pairs:
            var w_off = p_idx << Int32(1)
            var k_off = p_idx << Int32(3)
            var g_idx = p_idx >> PG_SHIFT
            var g_off = Int(row) * Int(num_groups) + Int(g_idx)
            var sc = Float32(s_ptr[unsafe_offset=g_off])
            var w_base = Int(row) * Int(k_words) + Int(w_off)
            var wda: UInt32
            var wdb: UInt32
            comptime if ALIGNED:
                var wd = w_ptr.unsafe_load[width=2, alignment=8](w_base)
                wda = wd[0]
                wdb = wd[1]
            else:
                wda = w_ptr[unsafe_offset=w_base]
                wdb = w_ptr[unsafe_offset=w_base + 1]
            var q0 = ((SIMD[DType.uint32, 4](wda) >> SH8) & M8).cast[DType.float32]()
            var q1 = ((SIMD[DType.uint32, 4](wdb) >> SH8) & M8).cast[DType.float32]()
            var wv: SIMD[DType.float32, 8]
            comptime if HAS_BIAS:
                var bi = Float32(b_ptr[unsafe_offset=g_off])
                wv = q0.join(q1) * sc + bi
            else:
                wv = (q0.join(q1) - Float32(128.0)) * sc

            comptime for mi in range(4):
                if m_base + mi < m_total:
                    var bx = (m_base + mi) * Int(k_in) + Int(k_off)
                    var xv: SIMD[DType.float32, 8]
                    comptime if ALIGNED:
                        xv = x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]()
                    else:
                        xv = x_ptr.unsafe_load[width=8](bx).cast[DType.float32]()
                    var dot_m = (xv * wv).reduce_add()
                    comptime if mi == 0:
                        a0 += dot_m
                    elif mi == 1:
                        a1 += dot_m
                    elif mi == 2:
                        a2 += dot_m
                    else:
                        a3 += dot_m
            p_idx += Int32(WARP_SIZE)

        var t0 = warp_sum(a0)
        var t1 = warp_sum(a1)
        var t2 = warp_sum(a2)
        var t3 = warp_sum(a3)
        if lane == 0:
            if m_base < m_total:
                var om0 = m_base * Int(n_out) + Int(row)
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=om0] = Scalar[OT](t0 + Float32(res_ptr[unsafe_offset=om0]))
                else:
                    out_ptr[unsafe_offset=om0] = Scalar[OT](t0)
            if m_base + 1 < m_total:
                var om1 = (m_base + 1) * Int(n_out) + Int(row)
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=om1] = Scalar[OT](t1 + Float32(res_ptr[unsafe_offset=om1]))
                else:
                    out_ptr[unsafe_offset=om1] = Scalar[OT](t1)
            if m_base + 2 < m_total:
                var om2 = (m_base + 2) * Int(n_out) + Int(row)
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=om2] = Scalar[OT](t2 + Float32(res_ptr[unsafe_offset=om2]))
                else:
                    out_ptr[unsafe_offset=om2] = Scalar[OT](t2)
            if m_base + 3 < m_total:
                var om3 = (m_base + 3) * Int(n_out) + Int(row)
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=om3] = Scalar[OT](t3 + Float32(res_ptr[unsafe_offset=om3]))
                else:
                    out_ptr[unsafe_offset=om3] = Scalar[OT](t3)

    def _dfm_gpu_qmm_gemv_w8[
        XT: DType,
        ST: DType,
        OT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_RES: Bool,
        NR: Int,
        BM: Int,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        res_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        m_total: Int64,
        n_out: Int32,
        k_in: Int32,
    ):
        comptime BLOCK = 128
        comptime NWARPS = BLOCK // WARP_SIZE
        comptime WARP_ITERS = 4 // NWARPS
        comptime G_SHIFT = Int32(5) if GROUP_SIZE == 32 else (Int32(6) if GROUP_SIZE == 64 else Int32(7))
        comptime X_ALN = 8 if (XT == DType.int8 or XT == DType.uint8 or XT == DType.float8_e4m3fn or XT == DType.float8_e5m2) else 16
        var tid = Int32(thread_idx.x)
        var lane = tid % Int32(WARP_SIZE)
        var warp_id = tid // Int32(WARP_SIZE)
        var k_words = k_in >> Int32(2)
        var k_pairs = k_words >> Int32(1)
        var num_groups = k_in >> G_SHIFT

        comptime if BM == 1:
            comptime if #{arch_is_apple_expr()}:
                comptime for w_iter in range(WARP_ITERS):
                    var warp_slot = warp_id + Int32(w_iter * NWARPS)
                    var row_base = (Int32(block_idx.x) * Int32(4) + warp_slot) * Int32(NR)
                    if row_base < n_out:
                        _dfm_w8_gemv_bm1_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, NR, False](
                            x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, row_base, lane, n_out, k_words, k_pairs, num_groups
                        )
            else:
                var aln = ((Int(x_ptr) & (X_ALN - 1)) == 0) and ((Int(w_ptr) & 7) == 0) and ((Int(k_words) & 1) == 0)
                if aln:
                    comptime for w_iter in range(WARP_ITERS):
                        var warp_slot = warp_id + Int32(w_iter * NWARPS)
                        var row_base = (Int32(block_idx.x) * Int32(4) + warp_slot) * Int32(NR)
                        if row_base < n_out:
                            _dfm_w8_gemv_bm1_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, NR, True](
                                x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, row_base, lane, n_out, k_words, k_pairs, num_groups
                            )
                else:
                    comptime for w_iter in range(WARP_ITERS):
                        var warp_slot = warp_id + Int32(w_iter * NWARPS)
                        var row_base = (Int32(block_idx.x) * Int32(4) + warp_slot) * Int32(NR)
                        if row_base < n_out:
                            _dfm_w8_gemv_bm1_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, NR, False](
                                x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, row_base, lane, n_out, k_words, k_pairs, num_groups
                            )
        else:
            var m_base = Int(block_idx.y) * 4
            var m_stride = Int(grid_dim.y) * 4
            var m_limit = Int(m_total)
            comptime if #{arch_is_apple_expr()}:
                while m_base < m_limit:
                    comptime for w_iter in range(WARP_ITERS):
                        var warp_slot = warp_id + Int32(w_iter * NWARPS)
                        var row = Int32(block_idx.x) * Int32(4) + warp_slot
                        if row < n_out:
                            _dfm_w8_gemv_bm4_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, False](
                                x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, m_base, m_limit, row, lane, n_out, k_in, k_words, k_pairs, num_groups
                            )
                    m_base += m_stride
            else:
                var aln = ((Int(x_ptr) & (X_ALN - 1)) == 0) and ((Int(w_ptr) & 7) == 0) and ((Int(k_words) & 1) == 0) and ((Int(k_in) & 7) == 0)
                while m_base < m_limit:
                    if aln:
                        comptime for w_iter in range(WARP_ITERS):
                            var warp_slot = warp_id + Int32(w_iter * NWARPS)
                            var row = Int32(block_idx.x) * Int32(4) + warp_slot
                            if row < n_out:
                                _dfm_w8_gemv_bm4_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, True](
                                    x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, m_base, m_limit, row, lane, n_out, k_in, k_words, k_pairs, num_groups
                                )
                    else:
                        comptime for w_iter in range(WARP_ITERS):
                            var warp_slot = warp_id + Int32(w_iter * NWARPS)
                            var row = Int32(block_idx.x) * Int32(4) + warp_slot
                            if row < n_out:
                                _dfm_w8_gemv_bm4_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, False](
                                    x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, m_base, m_limit, row, lane, n_out, k_in, k_words, k_pairs, num_groups
                                )
                    m_base += m_stride
    """
    |> String.trim_trailing()
  end

  def emit_gpu_copy_cols_2d_helper do
    """
    def _dfm_gpu_copy_cols_2d[
        T: DType,
        HAS_RES: Bool,
    ](
        src: Pointer[Scalar[T], MutAnyOrigin],
        res: Pointer[Scalar[T], MutAnyOrigin],
        dst: Pointer[Scalar[T], MutAnyOrigin],
        m_total: Int32,
        cur_n: Int32,
        n_total: Int32,
        n_offset: Int32,
    ):
        var idx = Int32(block_idx.x * block_dim.x + thread_idx.x)
        if idx >= m_total * cur_n:
            return
        var row = idx // cur_n
        var col = idx - row * cur_n
        var out_off = Int(row) * Int(n_total) + Int(n_offset) + Int(col)
        comptime if HAS_RES:
            dst[unsafe_offset=out_off] = Scalar[T](Float32(src[unsafe_offset=Int(idx)]) + Float32(res[unsafe_offset=out_off]))
        else:
            dst[unsafe_offset=out_off] = src[unsafe_offset=Int(idx)]
    """
    |> String.trim_trailing()
  end

  def emit_gpu_add_buffers_helper do
    """
    def _dfm_gpu_add_buffers[
        T: DType,
    ](
        a: Pointer[Scalar[T], MutAnyOrigin],
        b: Pointer[Scalar[T], MutAnyOrigin],
        dst: Pointer[Scalar[T], MutAnyOrigin],
        total: Int64,
    ):
        comptime ALN = 16 if (T == DType.float32 or T == DType.float64) else (8 if (T == DType.float16 or T == DType.bfloat16) else 4)
        var idx = Int64(block_idx.x * block_dim.x + thread_idx.x)
        var base = idx * Int64(4)
        if base + Int64(4) <= total:
            var off = Int(base)
            var va = _dfm_load_vec[T, 4, ALN](a, off).cast[DType.float32]()
            var vb = _dfm_load_vec[T, 4, ALN](b, off).cast[DType.float32]()
            _dfm_store_vec[T, 4, ALN](dst, off, (va + vb).cast[T]())
        elif base < total:
            var rem = Int(total - base)
            var off = Int(base)
            for j in range(rem):
                dst[unsafe_offset=off + j] = Scalar[T](Float32(a[unsafe_offset=off + j]) + Float32(b[unsafe_offset=off + j]))
    """
    |> String.trim_trailing()
  end

  def emit_gpu_qmm_gemm_w4_apple_m5_helper do
    """
    @always_inline
    def _dfm_qmm_m5_store_sub[DT: DType, HAS_RES: Bool](
        res_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        m_i: Int,
        n_i: Int,
        cb: Int,
        r_lo: Int,
        r_hi: Int,
        c_base: Int,
        frag: SIMD[DType.float32, 8],
    ):
        var col = c_base + cb
        if r_lo < m_i:
            var off = r_lo * n_i + col
            if (off & 3) == 0 and col + 3 < n_i:
                var v = frag.slice[4, offset=0]()
                comptime if HAS_RES:
                    v = v + res_ptr.unsafe_load[width=4](off).cast[DType.float32]()
                out_ptr.unsafe_store[width=4](off, v.cast[DT]())
            else:
                for j in range(4):
                    if col + j < n_i:
                        var v = frag[j]
                        comptime if HAS_RES:
                            v = v + Float32(res_ptr[unsafe_offset=off + j])
                        out_ptr[unsafe_offset=off + j] = Scalar[DT](v)
        if r_hi < m_i:
            var off = r_hi * n_i + col
            if (off & 3) == 0 and col + 3 < n_i:
                var v = frag.slice[4, offset=4]()
                comptime if HAS_RES:
                    v = v + res_ptr.unsafe_load[width=4](off).cast[DType.float32]()
                out_ptr.unsafe_store[width=4](off, v.cast[DT]())
            else:
                for j in range(4):
                    if col + j < n_i:
                        var v = frag[4 + j]
                        comptime if HAS_RES:
                            v = v + Float32(res_ptr[unsafe_offset=off + j])
                        out_ptr[unsafe_offset=off + j] = Scalar[DT](v)

    def _dfm_gpu_qmm_gemm_w4_apple_m5[
        DT: DType,
        ST: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_RES: Bool,
    ](
        x_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        res_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        m_total: Int32,
        n_out: Int32,
        k_in: Int32,
    ):
        comptime SH0 = SIMD[DType.uint32, 4](0, 4, 8, 12)
        comptime SH1 = SIMD[DType.uint32, 4](16, 20, 24, 28)
        comptime M4 = SIMD[DType.uint32, 4](0xF)
        comptime BK = 32 if GROUP_SIZE == 32 else 64
        comptime STRIDE = BK + 8
        comptime SUB_GROUPS = 2 if GROUP_SIZE == 128 else 1
        comptime STEPS_PER_SUB = 2 if GROUP_SIZE == 32 else 4
        comptime WORDS_PER_GROUP = GROUP_SIZE // 8
        comptime HALF_BK = BK // 2
        comptime HALF_WORDS = BK // 16

        var b_smem = stack_allocation[
            64 * STRIDE, DT, address_space=AddressSpace.shared
        ]()

        var tid = Int(thread_idx.x)
        var wid = tid >> 5
        var lid = Int(lane_id())
        var rb = ((lid & 7) >> 1) + ((lid & 16) >> 2)
        var cb = ((lid & 1) << 2) + (lid & 8)

        var m_blk = Int(block_idx.y) * 64
        var n_blk = Int(block_idx.x) * 64
        var m_i = Int(m_total)
        var n_i = Int(n_out)
        var k_i = Int(k_in)
        if m_blk >= m_i or n_blk >= n_i:
            return

        var m_base = m_blk + wid * 16
        var k_words = k_i >> 3
        var num_groups = k_i // GROUP_SIZE

        var c0 = SIMD[DType.float32, 8](0.0)
        var c1 = SIMD[DType.float32, 8](0.0)
        var c2 = SIMD[DType.float32, 8](0.0)
        var c3 = SIMD[DType.float32, 8](0.0)

        var mr0 = m_base + rb
        var mr1 = mr0 + 8

        var dn_loc = tid >> 1
        var dwp = tid & 1
        var dn_glob = n_blk + dn_loc
        var dsm_base = dn_loc * STRIDE + dwp * HALF_BK
        var d_word_off = dwp * HALF_WORDS

        var sn0 = rb * STRIDE + cb
        var sn1 = (rb + 8) * STRIDE + cb
        var sn2 = (rb + 16) * STRIDE + cb
        var sn3 = (rb + 24) * STRIDE + cb
        var sn4 = (rb + 32) * STRIDE + cb
        var sn5 = (rb + 40) * STRIDE + cb
        var sn6 = (rb + 48) * STRIDE + cb
        var sn7 = (rb + 56) * STRIDE + cb

        if (m_blk + 64 <= m_i) and (n_blk + 64 <= n_i):
            var g = 0
            while g < num_groups:
                var go = dn_glob * num_groups + g
                var s = Float32(s_ptr[unsafe_offset=go])
                var b: Float32
                comptime if HAS_BIAS:
                    b = Float32(b_ptr[unsafe_offset=go])
                else:
                    b = Float32(-8.0) * s

                comptime for sb in range(SUB_GROUPS):
                    var wg = g * WORDS_PER_GROUP + sb * 8
                    comptime if GROUP_SIZE == 32:
                        var w2 = w_ptr.unsafe_load[width=2](dn_glob * k_words + wg + d_word_off)
                        comptime for wi in range(2):
                            var d0 = (((SIMD[DType.uint32, 4](w2[wi]) >> SH0) & M4).cast[DType.float32]() * s + b).cast[DT]()
                            var d1 = (((SIMD[DType.uint32, 4](w2[wi]) >> SH1) & M4).cast[DType.float32]() * s + b).cast[DT]()
                            b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 0, d0)
                            b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 4, d1)
                    else:
                        var w4 = w_ptr.unsafe_load[width=4](dn_glob * k_words + wg + d_word_off)
                        comptime for wi in range(4):
                            var d0 = (((SIMD[DType.uint32, 4](w4[wi]) >> SH0) & M4).cast[DType.float32]() * s + b).cast[DT]()
                            var d1 = (((SIMD[DType.uint32, 4](w4[wi]) >> SH1) & M4).cast[DType.float32]() * s + b).cast[DT]()
                            b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 0, d0)
                            b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 4, d1)
                    barrier()

                    var k_sub = g * GROUP_SIZE + sb * 64
                    comptime for ks in range(STEPS_PER_SUB):
                        var k = k_sub + ks * 16
                        var ko = ks * 16
                        var af = x_ptr.unsafe_load[width=4](mr0 * k_i + k + cb).join(
                                 x_ptr.unsafe_load[width=4](mr1 * k_i + k + cb))
                        var bf0 = b_smem.unsafe_load[width=4](sn0 + ko).join(
                                  b_smem.unsafe_load[width=4](sn1 + ko))
                        var bf1 = b_smem.unsafe_load[width=4](sn2 + ko).join(
                                  b_smem.unsafe_load[width=4](sn3 + ko))
                        _mma_apple_transposable(c0, af, bf0, c0, False, True)
                        _mma_apple_transposable(c1, af, bf1, c1, False, True)
                        var bf2 = b_smem.unsafe_load[width=4](sn4 + ko).join(
                                  b_smem.unsafe_load[width=4](sn5 + ko))
                        var bf3 = b_smem.unsafe_load[width=4](sn6 + ko).join(
                                  b_smem.unsafe_load[width=4](sn7 + ko))
                        _mma_apple_transposable(c2, af, bf2, c2, False, True)
                        _mma_apple_transposable(c3, af, bf3, c3, False, True)
                    barrier()
                g += 1
        else:
            var g = 0
            while g < num_groups:
                var s = Float32(0.0)
                var b = Float32(0.0)
                if dn_glob < n_i:
                    var go = dn_glob * num_groups + g
                    s = Float32(s_ptr[unsafe_offset=go])
                    comptime if HAS_BIAS:
                        b = Float32(b_ptr[unsafe_offset=go])
                    else:
                        b = Float32(-8.0) * s

                comptime for sb in range(SUB_GROUPS):
                    var wg = g * WORDS_PER_GROUP + sb * 8
                    comptime if GROUP_SIZE == 32:
                        if dn_glob < n_i:
                            var w2 = w_ptr.unsafe_load[width=2](dn_glob * k_words + wg + d_word_off)
                            comptime for wi in range(2):
                                var d0 = (((SIMD[DType.uint32, 4](w2[wi]) >> SH0) & M4).cast[DType.float32]() * s + b).cast[DT]()
                                var d1 = (((SIMD[DType.uint32, 4](w2[wi]) >> SH1) & M4).cast[DType.float32]() * s + b).cast[DT]()
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 0, d0)
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 4, d1)
                        else:
                            comptime for wi in range(2):
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 0, SIMD[DT, 4](0.0))
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 4, SIMD[DT, 4](0.0))
                    else:
                        if dn_glob < n_i:
                            var w4 = w_ptr.unsafe_load[width=4](dn_glob * k_words + wg + d_word_off)
                            comptime for wi in range(4):
                                var d0 = (((SIMD[DType.uint32, 4](w4[wi]) >> SH0) & M4).cast[DType.float32]() * s + b).cast[DT]()
                                var d1 = (((SIMD[DType.uint32, 4](w4[wi]) >> SH1) & M4).cast[DType.float32]() * s + b).cast[DT]()
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 0, d0)
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 4, d1)
                        else:
                            comptime for wi in range(4):
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 0, SIMD[DT, 4](0.0))
                                b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 4, SIMD[DT, 4](0.0))
                    barrier()

                    var k_sub = g * GROUP_SIZE + sb * 64
                    comptime for ks in range(STEPS_PER_SUB):
                        var k = k_sub + ks * 16
                        var ko = ks * 16
                        var al0 = x_ptr.unsafe_load[width=4](mr0 * k_i + k + cb) if mr0 < m_i else SIMD[DT, 4](0.0)
                        var al1 = x_ptr.unsafe_load[width=4](mr1 * k_i + k + cb) if mr1 < m_i else SIMD[DT, 4](0.0)
                        var af = al0.join(al1)
                        var bf0 = b_smem.unsafe_load[width=4](sn0 + ko).join(
                                  b_smem.unsafe_load[width=4](sn1 + ko))
                        var bf1 = b_smem.unsafe_load[width=4](sn2 + ko).join(
                                  b_smem.unsafe_load[width=4](sn3 + ko))
                        _mma_apple_transposable(c0, af, bf0, c0, False, True)
                        _mma_apple_transposable(c1, af, bf1, c1, False, True)
                        var bf2 = b_smem.unsafe_load[width=4](sn4 + ko).join(
                                  b_smem.unsafe_load[width=4](sn5 + ko))
                        var bf3 = b_smem.unsafe_load[width=4](sn6 + ko).join(
                                  b_smem.unsafe_load[width=4](sn7 + ko))
                        _mma_apple_transposable(c2, af, bf2, c2, False, True)
                        _mma_apple_transposable(c3, af, bf3, c3, False, True)
                    barrier()
                g += 1

        _dfm_qmm_m5_store_sub[DT, HAS_RES](res_ptr, out_ptr, m_i, n_i, cb, mr0, mr1, n_blk, c0)
        _dfm_qmm_m5_store_sub[DT, HAS_RES](res_ptr, out_ptr, m_i, n_i, cb, mr0, mr1, n_blk + 16, c1)
        _dfm_qmm_m5_store_sub[DT, HAS_RES](res_ptr, out_ptr, m_i, n_i, cb, mr0, mr1, n_blk + 32, c2)
        _dfm_qmm_m5_store_sub[DT, HAS_RES](res_ptr, out_ptr, m_i, n_i, cb, mr0, mr1, n_blk + 48, c3)
    """
    |> String.trim_trailing()
  end

  def emit_gpu_qmm_gemm_w4_cuda_mma_helper do
    """
    @no_inline
    def _dfm_qmm_cuda_overflow_fallback[
        DT: DType,
        ST: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_RES: Bool,
        SPLIT_K: Bool,
    ](
        x_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        res_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        part_u32_ptr: Pointer[UInt32, MutAnyOrigin],
        m_blk: Int,
        n_blk: Int,
        bm: Int,
        bn: Int,
        m_i: Int,
        n_i: Int,
        k_i: Int,
        k_start: Int,
        k_end: Int,
        split_id: Int,
        nthreads: Int,
    ):
        comptime G_SHIFT = 5 if GROUP_SIZE == 32 else (6 if GROUP_SIZE == 64 else 7)
        var tid = Int(thread_idx.x)
        var tile_m = min(bm, m_i - m_blk)
        var tile_n = min(bn, n_i - n_blk)
        var total = tile_m * tile_n
        var k_words = k_i >> 3
        var num_groups = k_i >> G_SHIFT
        var w_start = k_start >> 3
        var w_end = k_end >> 3
        var part_f32 = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(part_u32_ptr))
        var split_base = split_id * m_i * n_i
        var idx = tid
        while idx < total:
            var r_loc = idx // tile_n
            var c_loc = idx - r_loc * tile_n
            var row = m_blk + r_loc
            var col = n_blk + c_loc
            var acc = Float32(0.0)
            var x_row_base = row * k_i
            var w_row_base = col * k_words
            var s_row_base = col * num_groups
            for wi in range(w_start, w_end):
                var g_idx = (wi << 3) >> G_SHIFT
                var sc = Float32(s_ptr[unsafe_offset=s_row_base + g_idx])
                var bi = Float32(b_ptr[unsafe_offset=s_row_base + g_idx]) if HAS_BIAS else Float32(0.0)
                var big_sb = abs(sc) > Float32(1.0e36) or abs(bi) > Float32(1.0e36)
                var sc_s = sc * Float32(0.0625)
                var bi_s = bi * Float32(0.0625)
                var word = w_ptr[unsafe_offset=w_row_base + wi]
                var kb = wi << 3
                comptime for j in range(8):
                    var q = Float32((word >> UInt32(j * 4)) & UInt32(0xF))
                    var xf = Float32(x_ptr[unsafe_offset=x_row_base + kb + j])
                    comptime if HAS_BIAS:
                        if big_sb:
                            var wf_s = q * sc_s + bi_s
                            acc += (xf * wf_s) * Float32(16.0)
                        else:
                            acc += xf * (q * sc + bi)
                    else:
                        var qc = q - Float32(8.0)
                        if big_sb:
                            var wf_s = qc * sc_s
                            acc += (xf * wf_s) * Float32(16.0)
                        else:
                            acc += xf * (qc * sc)
            var out_off = row * n_i + col
            comptime if SPLIT_K:
                part_f32[unsafe_offset=split_base + out_off] = acc
            else:
                comptime if HAS_RES:
                    acc += Float32(res_ptr[unsafe_offset=out_off])
                out_ptr[unsafe_offset=out_off] = Scalar[DT](acc)
            idx += nthreads

    def _dfm_gpu_qmm_gemm_w4_cuda_mma[
        DT: DType,
        ST: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_RES: Bool,
        BM: Int,
        BN: Int,
        BK: Int,
        STAGES: Int,
        SPLIT_K: Bool,
    ](
        x_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        res_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        part_u32_ptr: Pointer[UInt32, MutAnyOrigin],
        m_total: Int32,
        n_out: Int32,
        k_in: Int32,
        num_splits: Int32,
    ):
        comptime NTHREADS = (BN // 16) * 32
        comptime MT = BM // 16
        comptime NT = 2
        comptime K_STEPS = BK // 16
        comptime STRIDE_A = BK + 8
        comptime BK_WORDS = BK // 8
        comptime STRIDE_W = BK_WORDS
        comptime A_STAGE_ELEMS = BM * STRIDE_A
        comptime W_STAGE_ELEMS = BN * STRIDE_W
        comptime A_VECS_PER_ROW = BK // 8
        comptime A_TOTAL_VECS = BM * A_VECS_PER_ROW
        comptime W_VECS_PER_ROW = BK_WORDS // 4
        comptime W_TOTAL_VECS = BN * W_VECS_PER_ROW
        comptime G_SHIFT = 5 if GROUP_SIZE == 32 else (6 if GROUP_SIZE == 64 else 7)

        var n_blk = Int(block_idx.x) * BN
        var m_i = Int(m_total)
        var n_i = Int(n_out)
        var m_blk = Int(block_idx.y) * BM
        var m_stride = Int(grid_dim.y) * BM
        if m_blk >= m_i or n_blk >= n_i:
            return

        var k_i = Int(k_in)
        var k_words = k_i >> 3
        var num_groups = k_i >> G_SHIFT
        var total_k_tiles = k_i // BK

        var split_id = 0
        var kt_start = 0
        var kt_end = total_k_tiles
        comptime if SPLIT_K:
            split_id = Int(block_idx.z)
            var ns = Int(num_splits)
            var base_kt = total_k_tiles // ns
            var rem_kt = total_k_tiles - base_kt * ns
            kt_start = split_id * base_kt + min(split_id, rem_kt)
            kt_end = kt_start + base_kt + (1 if split_id < rem_kt else 0)
        var my_k_tiles = kt_end - kt_start

        var aln16 = ((Int(x_ptr) & 15) == 0) and ((Int(w_ptr) & 15) == 0)
        if not aln16:
            while m_blk < m_i:
                _dfm_qmm_cuda_overflow_fallback[DT, ST, GROUP_SIZE, HAS_BIAS, HAS_RES, SPLIT_K](
                    x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, part_u32_ptr,
                    m_blk, n_blk, BM, BN, m_i, n_i, k_i, kt_start * BK, kt_end * BK, split_id, NTHREADS
                )
                m_blk += m_stride
            return

        var a_smem = stack_allocation[STAGES * A_STAGE_ELEMS, Scalar[DT], alignment=16, address_space=AddressSpace.shared]()
        var w_smem = stack_allocation[STAGES * W_STAGE_ELEMS, UInt32, alignment=16, address_space=AddressSpace.shared]()
        var ovf_flag = stack_allocation[1, Int32, address_space=AddressSpace.shared]()

        var tid = Int(thread_idx.x)
        var wid = tid >> 5
        var lid = Int(lane_id())
        var g = lid >> 2
        var t = lid & 3
        var sh = UInt32(t << 3)
        var ldm_row = lid & 15
        var ldm_col = (lid >> 4) * 8

        var wn_local = wid * 16 + g
        var wn_glob = n_blk + wn_local

        var x_g = Pointer[Scalar[DT], MutAnyOrigin, address_space=AddressSpace.global](unsafe_from_address=Int(x_ptr))
        var w_g = Pointer[UInt32, MutAnyOrigin, address_space=AddressSpace.global](unsafe_from_address=Int(w_ptr))

        var pad_n = n_blk + BN > n_i
        if pad_n:
            comptime for stg in range(STAGES):
                var w_off = stg * W_STAGE_ELEMS
                comptime for it in range(0, W_TOTAL_VECS, NTHREADS):
                    var v_idx = it + tid
                    if v_idx < W_TOTAL_VECS:
                        var r = v_idx // W_VECS_PER_ROW
                        if n_blk + r >= n_i:
                            var c = (v_idx - r * W_VECS_PER_ROW) * 4
                            w_smem.unsafe_store[width=4, alignment=16](w_off + r * STRIDE_W + c, SIMD[DType.uint32, 4](0))

        while m_blk < m_i:
            if tid == 0:
                ovf_flag[unsafe_offset=0] = Int32(0)

            var pad_m = m_blk + BM > m_i
            if pad_m:
                comptime for stg in range(STAGES):
                    var a_off = stg * A_STAGE_ELEMS
                    comptime for it in range(0, A_TOTAL_VECS, NTHREADS):
                        var v_idx = it + tid
                        if v_idx < A_TOTAL_VECS:
                            var r = v_idx // A_VECS_PER_ROW
                            if m_blk + r >= m_i:
                                var c = (v_idx - r * A_VECS_PER_ROW) * 8
                                a_smem.unsafe_store[width=8, alignment=16](a_off + r * STRIDE_A + c, SIMD[DT, 8](0.0))
            barrier()

            var acc = StaticTuple[SIMD[DType.float32, 4], MT * NT](SIMD[DType.float32, 4](0.0))
            var sc_cur = StaticTuple[SIMD[DT, 2], NT](SIMD[DT, 2](0.0))
            var bi_cur = StaticTuple[SIMD[DT, 2], NT](SIMD[DT, 2](0.0))
            var prev_g = -1
            var local_ovf = False

            comptime for s_i in range(STAGES - 1):
                if s_i < my_k_tiles:
                    var k0 = (kt_start + s_i) * BK
                    var kw0 = k0 >> 3
                    var a_off = s_i * A_STAGE_ELEMS
                    var w_off = s_i * W_STAGE_ELEMS
                    comptime for it in range(0, A_TOTAL_VECS, NTHREADS):
                        var v_idx = it + tid
                        if v_idx < A_TOTAL_VECS:
                            var r = v_idx // A_VECS_PER_ROW
                            var gr = m_blk + r
                            if gr < m_i:
                                var c = (v_idx - r * A_VECS_PER_ROW) * 8
                                async_copy[16](x_g.unsafe_offset(gr * k_i + k0 + c), a_smem.unsafe_offset(a_off + r * STRIDE_A + c))
                    comptime for it in range(0, W_TOTAL_VECS, NTHREADS):
                        var v_idx = it + tid
                        if v_idx < W_TOTAL_VECS:
                            var r = v_idx // W_VECS_PER_ROW
                            var gn = n_blk + r
                            if gn < n_i:
                                var c = (v_idx - r * W_VECS_PER_ROW) * 4
                                async_copy[16](w_g.unsafe_offset(gn * k_words + kw0 + c), w_smem.unsafe_offset(w_off + r * STRIDE_W + c))
                async_copy_commit_group()

            for k_step in range(my_k_tiles):
                comptime if STAGES >= 3:
                    async_copy_wait_group(Int32(STAGES - 2))
                    barrier()
                    var fetch_step = k_step + (STAGES - 1)
                    if fetch_step < my_k_tiles:
                        var k0 = (kt_start + fetch_step) * BK
                        var kw0 = k0 >> 3
                        var stg = fetch_step % STAGES
                        var a_off = stg * A_STAGE_ELEMS
                        var w_off = stg * W_STAGE_ELEMS
                        comptime for it in range(0, A_TOTAL_VECS, NTHREADS):
                            var v_idx = it + tid
                            if v_idx < A_TOTAL_VECS:
                                var r = v_idx // A_VECS_PER_ROW
                                var gr = m_blk + r
                                if gr < m_i:
                                    var c = (v_idx - r * A_VECS_PER_ROW) * 8
                                    async_copy[16](x_g.unsafe_offset(gr * k_i + k0 + c), a_smem.unsafe_offset(a_off + r * STRIDE_A + c))
                        comptime for it in range(0, W_TOTAL_VECS, NTHREADS):
                            var v_idx = it + tid
                            if v_idx < W_TOTAL_VECS:
                                var r = v_idx // W_VECS_PER_ROW
                                var gn = n_blk + r
                                if gn < n_i:
                                    var c = (v_idx - r * W_VECS_PER_ROW) * 4
                                    async_copy[16](w_g.unsafe_offset(gn * k_words + kw0 + c), w_smem.unsafe_offset(w_off + r * STRIDE_W + c))
                    async_copy_commit_group()
                else:
                    var fetch_step = k_step + 1
                    if fetch_step < my_k_tiles:
                        var k0 = (kt_start + fetch_step) * BK
                        var kw0 = k0 >> 3
                        var stg = fetch_step & 1
                        var a_off = stg * A_STAGE_ELEMS
                        var w_off = stg * W_STAGE_ELEMS
                        comptime for it in range(0, A_TOTAL_VECS, NTHREADS):
                            var v_idx = it + tid
                            if v_idx < A_TOTAL_VECS:
                                var r = v_idx // A_VECS_PER_ROW
                                var gr = m_blk + r
                                if gr < m_i:
                                    var c = (v_idx - r * A_VECS_PER_ROW) * 8
                                    async_copy[16](x_g.unsafe_offset(gr * k_i + k0 + c), a_smem.unsafe_offset(a_off + r * STRIDE_A + c))
                        comptime for it in range(0, W_TOTAL_VECS, NTHREADS):
                            var v_idx = it + tid
                            if v_idx < W_TOTAL_VECS:
                                var r = v_idx // W_VECS_PER_ROW
                                var gn = n_blk + r
                                if gn < n_i:
                                    var c = (v_idx - r * W_VECS_PER_ROW) * 4
                                    async_copy[16](w_g.unsafe_offset(gn * k_words + kw0 + c), w_smem.unsafe_offset(w_off + r * STRIDE_W + c))
                    async_copy_commit_group()
                    async_copy_wait_group(Int32(1))
                    barrier()

                var cur_stg = k_step % STAGES
                var a_off = cur_stg * A_STAGE_ELEMS
                var w_off = cur_stg * W_STAGE_ELEMS
                var k_cur = (kt_start + k_step) * BK

                comptime for ks in range(K_STEPS):
                    var ko = ks * 16
                    comptime if (ks * 16) % GROUP_SIZE == 0:
                        var g_cur = (k_cur + ko) >> G_SHIFT
                        if g_cur != prev_g:
                            prev_g = g_cur
                            comptime for ni in range(NT):
                                var nr = wn_glob + ni * 8
                                if nr < n_i:
                                    var go = nr * num_groups + g_cur
                                    var s_raw = s_ptr[unsafe_offset=go]
                                    sc_cur[ni] = SIMD[DT, 2](Scalar[DT](s_raw))
                                    var sf = Float32(s_raw)
                                    comptime if HAS_BIAS:
                                        var b_raw = b_ptr[unsafe_offset=go]
                                        bi_cur[ni] = SIMD[DT, 2](Scalar[DT](b_raw))
                                        var bf = Float32(b_raw)
                                        comptime if DT == DType.float16:
                                            if abs(sf) > Float32(4366.0) or abs(bf) > Float32(65504.0) or abs(Float32(15.0) * sf + bf) > Float32(65488.0):
                                                local_ovf = True
                                        else:
                                            if abs(sf) > Float32(2.25e37) or abs(bf) > Float32(3.38e38) or abs(Float32(15.0) * sf + bf) > Float32(3.38e38):
                                                local_ovf = True
                                    else:
                                        comptime if DT == DType.float16:
                                            if abs(sf) > Float32(8188.0):
                                                local_ovf = True
                                        else:
                                            if abs(sf) > Float32(4.23e37):
                                                local_ovf = True

                    var af = StaticTuple[SIMD[DT, 8], MT](SIMD[DT, 8](0.0))
                    comptime for mi in range(MT):
                        var p = a_smem.unsafe_offset(a_off + (mi * 16 + ldm_row) * STRIDE_A + ko + ldm_col)
                        af[mi] = ld_matrix[8](p)

                    comptime for ni in range(NT):
                        var w_row = wn_local + ni * 8
                        var wd = w_smem.unsafe_load[width=2, alignment=8](w_off + w_row * STRIDE_W + ks * 2)
                        var b0 = _dfm_unpack_w4_mma_pair[DT, HAS_BIAS](wd[0], sh, sc_cur[ni], bi_cur[ni])
                        var b1 = _dfm_unpack_w4_mma_pair[DT, HAS_BIAS](wd[1], sh, sc_cur[ni], bi_cur[ni])
                        var bf = b0.join(b1)
                        comptime for mi in range(MT):
                            var c_val = acc[mi * NT + ni]
                            mma(c_val, af[mi], bf, c_val)
                            acc[mi * NT + ni] = c_val

                comptime if STAGES == 2:
                    barrier()

            async_copy_wait_group(Int32(0))

            if local_ovf:
                _ = Atomic.fetch_add(ovf_flag, Int32(1))
            barrier()
            if ovf_flag[unsafe_offset=0] != Int32(0):
                _dfm_qmm_cuda_overflow_fallback[DT, ST, GROUP_SIZE, HAS_BIAS, HAS_RES, SPLIT_K](
                    x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, part_u32_ptr,
                    m_blk, n_blk, BM, BN, m_i, n_i, k_i, kt_start * BK, kt_end * BK, split_id, NTHREADS
                )
            else:
                comptime if SPLIT_K:
                    var part_f32 = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(part_u32_ptr))
                    var mn_i = m_i * n_i
                    var split_base = split_id * mn_i
                    var part_aln8 = ((Int(part_f32) & 7) == 0) and ((n_i & 1) == 0) and ((mn_i & 1) == 0)
                    comptime for mi in range(MT):
                        var r0 = m_blk + mi * 16 + g
                        var r1 = r0 + 8
                        comptime for ni in range(NT):
                            var c0 = n_blk + wid * 16 + ni * 8 + 2 * t
                            var d = acc[mi * NT + ni]
                            if part_aln8 and c0 + 1 < n_i:
                                if r0 < m_i:
                                    part_f32.unsafe_store[width=2, alignment=8](split_base + r0 * n_i + c0, d.slice[2, offset=0]())
                                if r1 < m_i:
                                    part_f32.unsafe_store[width=2, alignment=8](split_base + r1 * n_i + c0, d.slice[2, offset=2]())
                            else:
                                if c0 < n_i:
                                    if r0 < m_i:
                                        part_f32[unsafe_offset=split_base + r0 * n_i + c0] = d[0]
                                    if r1 < m_i:
                                        part_f32[unsafe_offset=split_base + r1 * n_i + c0] = d[2]
                                if c0 + 1 < n_i:
                                    if r0 < m_i:
                                        part_f32[unsafe_offset=split_base + r0 * n_i + c0 + 1] = d[1]
                                    if r1 < m_i:
                                        part_f32[unsafe_offset=split_base + r1 * n_i + c0 + 1] = d[3]
                else:
                    var out_aln4 = ((Int(out_ptr) & 3) == 0) and ((n_i & 1) == 0)
                    var vec_ok = out_aln4
                    comptime if HAS_RES:
                        vec_ok = out_aln4 and ((Int(res_ptr) & 3) == 0)
                    comptime for mi in range(MT):
                        var r0 = m_blk + mi * 16 + g
                        var r1 = r0 + 8
                        comptime for ni in range(NT):
                            var c0 = n_blk + wid * 16 + ni * 8 + 2 * t
                            var d = acc[mi * NT + ni]
                            if vec_ok and c0 + 1 < n_i:
                                if r0 < m_i:
                                    var off0 = r0 * n_i + c0
                                    var v0 = d.slice[2, offset=0]()
                                    comptime if HAS_RES:
                                        v0 = v0 + res_ptr.unsafe_load[width=2, alignment=4](off0).cast[DType.float32]()
                                    out_ptr.unsafe_store[width=2, alignment=4](off0, v0.cast[DT]())
                                if r1 < m_i:
                                    var off1 = r1 * n_i + c0
                                    var v1 = d.slice[2, offset=2]()
                                    comptime if HAS_RES:
                                        v1 = v1 + res_ptr.unsafe_load[width=2, alignment=4](off1).cast[DType.float32]()
                                    out_ptr.unsafe_store[width=2, alignment=4](off1, v1.cast[DT]())
                            else:
                                if c0 < n_i:
                                    if r0 < m_i:
                                        var off = r0 * n_i + c0
                                        var v = d[0]
                                        comptime if HAS_RES:
                                            v = v + Float32(res_ptr[unsafe_offset=off])
                                        out_ptr[unsafe_offset=off] = Scalar[DT](v)
                                    if r1 < m_i:
                                        var off = r1 * n_i + c0
                                        var v = d[2]
                                        comptime if HAS_RES:
                                            v = v + Float32(res_ptr[unsafe_offset=off])
                                        out_ptr[unsafe_offset=off] = Scalar[DT](v)
                                if c0 + 1 < n_i:
                                    if r0 < m_i:
                                        var off = r0 * n_i + c0 + 1
                                        var v = d[1]
                                        comptime if HAS_RES:
                                            v = v + Float32(res_ptr[unsafe_offset=off])
                                        out_ptr[unsafe_offset=off] = Scalar[DT](v)
                                    if r1 < m_i:
                                        var off = r1 * n_i + c0 + 1
                                        var v = d[3]
                                        comptime if HAS_RES:
                                            v = v + Float32(res_ptr[unsafe_offset=off])
                                        out_ptr[unsafe_offset=off] = Scalar[DT](v)

            m_blk += m_stride
            if m_blk < m_i:
                barrier()
    """
    |> String.trim_trailing()
  end

  def emit_gpu_qmm_splitk_reduce_helper do
    """
    def _dfm_gpu_qmm_splitk_reduce[
        DT: DType,
        HAS_RES: Bool,
    ](
        part_u32_ptr: Pointer[UInt32, MutAnyOrigin],
        res_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        mn_total: Int64,
        num_splits: Int32,
    ):
        var part_f32 = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(part_u32_ptr))
        var idx = Int64(block_idx.x * block_dim.x + thread_idx.x)
        var base = idx * Int64(4)
        var ns = Int(num_splits)
        var mn_i = Int(mn_total)
        if base + Int64(4) <= mn_total:
            var off = Int(base)
            var s_acc = SIMD[DType.float32, 4](0.0)
            var part_aln16 = ((Int(part_f32) & 15) == 0) and ((mn_i & 3) == 0)
            if part_aln16:
                for s in range(ns):
                    s_acc += part_f32.unsafe_load[width=4, alignment=16](s * mn_i + off)
            else:
                for s in range(ns):
                    s_acc += part_f32.unsafe_load[width=4](s * mn_i + off)
            comptime if HAS_RES:
                s_acc += _dfm_load_vec[DT, 4, 8](res_ptr, off).cast[DType.float32]()
            _dfm_store_vec[DT, 4, 8](out_ptr, off, s_acc.cast[DT]())
        elif base < mn_total:
            var rem = Int(mn_total - base)
            var off = Int(base)
            for j in range(rem):
                var v = Float32(0.0)
                for s in range(ns):
                    v += part_f32[unsafe_offset=s * mn_i + off + j]
                comptime if HAS_RES:
                    v += Float32(res_ptr[unsafe_offset=off + j])
                out_ptr[unsafe_offset=off + j] = Scalar[DT](v)
    """
    |> String.trim_trailing()
  end

  def emit_gpu_mxfp4_common_helpers do
    """
    @always_inline
    def _dfm_gpu_mxfp4_s1(sc: UInt8) -> Float32:
        var u = UInt32(sc)
        var e1 = (u >> UInt32(1)) + UInt32(64)
        var bits = UInt32(0x7FC00000) if u == UInt32(255) else (e1 << UInt32(23))
        return bitcast[DType.float32, 1](bits)

    @always_inline
    def _dfm_gpu_mxfp4_s2(sc: UInt8) -> Float32:
        var u = UInt32(sc)
        var half_u = u >> UInt32(1)
        var e2 = (u - half_u) + UInt32(63)
        return bitcast[DType.float32, 1](e2 << UInt32(23))

    @always_inline
    def _dfm_gpu_mxfp4_nibble_to_f32[W: Int](q: SIMD[DType.uint32, W]) -> SIMD[DType.float32, W]:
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
    """
    |> String.trim_trailing()
  end

  def emit_gpu_quant_quantize_mxfp4_helper do
    """
    def _dfm_gpu_quant_quantize_mxfp4[
        T: DType,
    ](
        w_ptr: Pointer[Scalar[T], MutAnyOrigin],
        packed_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[UInt8, MutAnyOrigin],
        rows: Int32,
        k: Int32,
    ):
        var g_global = Int32(block_idx.x * block_dim.x + thread_idx.x)
        var num_groups = k >> Int32(5)
        if g_global >= rows * num_groups:
            return
        var row = g_global // num_groups
        var g = g_global - row * num_groups
        var g_start = Int(row) * Int(k) + Int(g << Int32(5))
        var max_abs = Float32(0.0)
        var has_nan = False
        for i in range(32):
            var fv = Float32(w_ptr[unsafe_offset=g_start + i])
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
        s_ptr[unsafe_offset=Int(g_global)] = sc
        var u_fin = UInt32(254) if sc == UInt8(255) else UInt32(sc)
        var sum_e = UInt32(381) - u_fin
        var ie1 = sum_e >> UInt32(1)
        var ie2 = sum_e - ie1
        var inv_s1 = bitcast[DType.float32, 1](ie1 << UInt32(23))
        var inv_s2 = bitcast[DType.float32, 1](ie2 << UInt32(23))
        var p_base = Int(g_global) << 2
        for w_i in range(4):
            var word = UInt32(0)
            var elem_base = g_start + (w_i << 3)
            for j in range(8):
                var fv = Float32(w_ptr[unsafe_offset=elem_base + j])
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
            packed_ptr[unsafe_offset=p_base + w_i] = word
    """
    |> String.trim_trailing()
  end

  def emit_gpu_quant_dequantize_mxfp4_helper do
    """
    def _dfm_gpu_quant_dequantize_mxfp4[
        OT: DType,
    ](
        packed_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[UInt8, MutAnyOrigin],
        dst_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        row_offset: Int32,
        chunk_rows: Int32,
        k_in: Int32,
    ):
        comptime SH4_0 = SIMD[DType.uint32, 4](0, 4, 8, 12)
        comptime SH4_1 = SIMD[DType.uint32, 4](16, 20, 24, 28)
        comptime M4 = SIMD[DType.uint32, 4](0xF)
        var idx = Int32(block_idx.x * block_dim.x + thread_idx.x)
        var k_chunks = k_in >> Int32(4)
        if idx >= chunk_rows * k_chunks:
            return
        var local_row = idx // k_chunks
        var c_idx = idx - local_row * k_chunks
        var src_row = row_offset + local_row
        var num_groups = k_in >> Int32(5)
        var g_idx = c_idx >> Int32(1)
        var sc = s_ptr[unsafe_offset=Int(src_row) * Int(num_groups) + Int(g_idx)]
        var s1 = _dfm_gpu_mxfp4_s1(sc)
        var s2 = _dfm_gpu_mxfp4_s2(sc)
        var k_words = k_in >> Int32(3)
        var w_off = Int(src_row) * Int(k_words) + Int(c_idx << Int32(1))
        var w0 = packed_ptr[unsafe_offset=w_off]
        var w1 = packed_ptr[unsafe_offset=w_off + 1]
        var o0 = ((_dfm_gpu_mxfp4_nibble_to_f32[4]((SIMD[DType.uint32, 4](w0) >> SH4_0) & M4) * s1) * s2).cast[OT]()
        var o1 = ((_dfm_gpu_mxfp4_nibble_to_f32[4]((SIMD[DType.uint32, 4](w0) >> SH4_1) & M4) * s1) * s2).cast[OT]()
        var o2 = ((_dfm_gpu_mxfp4_nibble_to_f32[4]((SIMD[DType.uint32, 4](w1) >> SH4_0) & M4) * s1) * s2).cast[OT]()
        var o3 = ((_dfm_gpu_mxfp4_nibble_to_f32[4]((SIMD[DType.uint32, 4](w1) >> SH4_1) & M4) * s1) * s2).cast[OT]()
        var dst_off = Int(local_row) * Int(k_in) + Int(c_idx << Int32(4))
        dst_ptr.unsafe_store[width=4](dst_off, o0)
        dst_ptr.unsafe_store[width=4](dst_off + 4, o1)
        dst_ptr.unsafe_store[width=4](dst_off + 8, o2)
        dst_ptr.unsafe_store[width=4](dst_off + 12, o3)
    """
    |> String.trim_trailing()
  end

  def emit_gpu_qmm_gemv_mxfp4_helper do
    """
    def _dfm_gpu_qmm_gemv_mxfp4[
        XT: DType,
        OT: DType,
        HAS_RES: Bool,
        BM: Int,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[UInt8, MutAnyOrigin],
        res_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        m_total: Int64,
        n_out: Int32,
        k_in: Int32,
    ):
        comptime BLOCK = 128
        comptime NWARPS = BLOCK // WARP_SIZE
        comptime WARP_ITERS = 4 // NWARPS
        comptime SH0 = SIMD[DType.uint32, 4](0, 4, 8, 12)
        comptime SH1 = SIMD[DType.uint32, 4](16, 20, 24, 28)
        comptime M4 = SIMD[DType.uint32, 4](0xF)

        var tid = Int32(thread_idx.x)
        var lane = tid % Int32(WARP_SIZE)
        var warp_id = tid // Int32(WARP_SIZE)
        var k_words = k_in >> Int32(3)
        var num_groups = k_in >> Int32(5)
        var m_limit = Int(m_total)

        comptime if BM == 1:
            comptime for w_iter in range(WARP_ITERS):
                var row = Int32(block_idx.x) * Int32(4) + warp_id + Int32(w_iter * NWARPS)
                if row < n_out:
                    var acc = Float32(0.0)
                    var g_idx = lane
                    while g_idx < num_groups:
                        var w_off = Int(row) * Int(k_words) + Int(g_idx << Int32(2))
                        var k_off = Int(g_idx << Int32(5))
                        var sc = s_ptr[unsafe_offset=Int(row) * Int(num_groups) + Int(g_idx)]
                        var s1 = _dfm_gpu_mxfp4_s1(sc)
                        var s2 = _dfm_gpu_mxfp4_s2(sc)
                        var d = SIMD[DType.float32, 4](0.0)
                        comptime for wi in range(4):
                            var wd = w_ptr[unsafe_offset=w_off + wi]
                            var x0 = x_ptr.unsafe_load[width=4](k_off + wi * 8 + 0).cast[DType.float32]()
                            var x1 = x_ptr.unsafe_load[width=4](k_off + wi * 8 + 4).cast[DType.float32]()
                            d += x0 * _dfm_gpu_mxfp4_nibble_to_f32[4]((SIMD[DType.uint32, 4](wd) >> SH0) & M4)
                            d += x1 * _dfm_gpu_mxfp4_nibble_to_f32[4]((SIMD[DType.uint32, 4](wd) >> SH1) & M4)
                        acc += (d.reduce_add() * s1) * s2
                        g_idx += Int32(WARP_SIZE)
                    var tot = warp_sum(acc)
                    if lane == 0:
                        var o0 = Int(row)
                        comptime if HAS_RES:
                            out_ptr[unsafe_offset=o0] = Scalar[OT](tot + Float32(res_ptr[unsafe_offset=o0]))
                        else:
                            out_ptr[unsafe_offset=o0] = Scalar[OT](tot)
        else:
            var m_base = Int(block_idx.y) * 4
            var m_stride = Int(grid_dim.y) * 4
            while m_base < m_limit:
                comptime for w_iter in range(WARP_ITERS):
                    var row = Int32(block_idx.x) * Int32(4) + warp_id + Int32(w_iter * NWARPS)
                    if row < n_out:
                        var a0 = Float32(0.0)
                        var a1 = Float32(0.0)
                        var a2 = Float32(0.0)
                        var a3 = Float32(0.0)
                        var g_idx = lane
                        while g_idx < num_groups:
                            var w_off = Int(row) * Int(k_words) + Int(g_idx << Int32(2))
                            var k_off = Int(g_idx << Int32(5))
                            var sc = s_ptr[unsafe_offset=Int(row) * Int(num_groups) + Int(g_idx)]
                            var s1 = _dfm_gpu_mxfp4_s1(sc)
                            var s2 = _dfm_gpu_mxfp4_s2(sc)
                            var d0 = SIMD[DType.float32, 4](0.0)
                            var d1 = SIMD[DType.float32, 4](0.0)
                            var d2 = SIMD[DType.float32, 4](0.0)
                            var d3 = SIMD[DType.float32, 4](0.0)
                            comptime for wi in range(4):
                                var wd = w_ptr[unsafe_offset=w_off + wi]
                                var w0 = _dfm_gpu_mxfp4_nibble_to_f32[4]((SIMD[DType.uint32, 4](wd) >> SH0) & M4)
                                var w1 = _dfm_gpu_mxfp4_nibble_to_f32[4]((SIMD[DType.uint32, 4](wd) >> SH1) & M4)
                                var ko = k_off + wi * 8
                                if m_base < m_limit:
                                    var b0 = m_base * Int(k_in) + ko
                                    d0 += x_ptr.unsafe_load[width=4](b0).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=4](b0 + 4).cast[DType.float32]() * w1
                                if m_base + 1 < m_limit:
                                    var b1 = (m_base + 1) * Int(k_in) + ko
                                    d1 += x_ptr.unsafe_load[width=4](b1).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=4](b1 + 4).cast[DType.float32]() * w1
                                if m_base + 2 < m_limit:
                                    var b2 = (m_base + 2) * Int(k_in) + ko
                                    d2 += x_ptr.unsafe_load[width=4](b2).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=4](b2 + 4).cast[DType.float32]() * w1
                                if m_base + 3 < m_limit:
                                    var b3 = (m_base + 3) * Int(k_in) + ko
                                    d3 += x_ptr.unsafe_load[width=4](b3).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=4](b3 + 4).cast[DType.float32]() * w1
                            a0 += (d0.reduce_add() * s1) * s2
                            a1 += (d1.reduce_add() * s1) * s2
                            a2 += (d2.reduce_add() * s1) * s2
                            a3 += (d3.reduce_add() * s1) * s2
                            g_idx += Int32(WARP_SIZE)
                        var t0 = warp_sum(a0)
                        var t1 = warp_sum(a1)
                        var t2 = warp_sum(a2)
                        var t3 = warp_sum(a3)
                        if lane == 0:
                            if m_base < m_limit:
                                var om0 = m_base * Int(n_out) + Int(row)
                                comptime if HAS_RES:
                                    out_ptr[unsafe_offset=om0] = Scalar[OT](t0 + Float32(res_ptr[unsafe_offset=om0]))
                                else:
                                    out_ptr[unsafe_offset=om0] = Scalar[OT](t0)
                            if m_base + 1 < m_limit:
                                var om1 = (m_base + 1) * Int(n_out) + Int(row)
                                comptime if HAS_RES:
                                    out_ptr[unsafe_offset=om1] = Scalar[OT](t1 + Float32(res_ptr[unsafe_offset=om1]))
                                else:
                                    out_ptr[unsafe_offset=om1] = Scalar[OT](t1)
                            if m_base + 2 < m_limit:
                                var om2 = (m_base + 2) * Int(n_out) + Int(row)
                                comptime if HAS_RES:
                                    out_ptr[unsafe_offset=om2] = Scalar[OT](t2 + Float32(res_ptr[unsafe_offset=om2]))
                                else:
                                    out_ptr[unsafe_offset=om2] = Scalar[OT](t2)
                            if m_base + 3 < m_limit:
                                var om3 = (m_base + 3) * Int(n_out) + Int(row)
                                comptime if HAS_RES:
                                    out_ptr[unsafe_offset=om3] = Scalar[OT](t3 + Float32(res_ptr[unsafe_offset=om3]))
                                else:
                                    out_ptr[unsafe_offset=om3] = Scalar[OT](t3)
                m_base += m_stride
    """
    |> String.trim_trailing()
  end

  def emit_gpu_moe_gemv_mxfp4_helper do
    """
    def _dfm_gpu_moe_gemv_mxfp4[
        XT: DType,
        OT: DType,
        RIT: DType,
        LIT: DType,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[UInt8, MutAnyOrigin],
        rhs_idx_ptr: Pointer[Scalar[RIT], MutAnyOrigin],
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        pairs: Int32,
        e_total: Int32,
        n_out: Int32,
        k_in: Int32,
        m_lhs: Int64,
        t_dim: Int32,
    ):
        comptime BLOCK = 128
        comptime NWARPS = BLOCK // WARP_SIZE
        comptime WARP_ITERS = 4 // NWARPS
        comptime SH0 = SIMD[DType.uint32, 4](0, 4, 8, 12)
        comptime SH1 = SIMD[DType.uint32, 4](16, 20, 24, 28)
        comptime M4 = SIMD[DType.uint32, 4](0xF)

        var tid = Int32(thread_idx.x)
        var lane = tid % Int32(WARP_SIZE)
        var warp_id = tid // Int32(WARP_SIZE)
        var k_words = k_in >> Int32(3)
        var num_groups = k_in >> Int32(5)
        var w_exp_stride = Int(n_out) * Int(k_words)
        var s_exp_stride = Int(n_out) * Int(num_groups)

        var p = Int32(block_idx.y)
        while p < pairs:
            var e_idx = _dfm_moe_idx_valid[RIT](rhs_idx_ptr[unsafe_offset=Int(p)], Int64(e_total))
            var x_row = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p, t_dim, m_lhs)
            var out_row_ptr = out_ptr.unsafe_offset(Int(p) * Int(n_out))
            if e_idx < Int64(0) or x_row < Int64(0):
                comptime for w_iter in range(WARP_ITERS):
                    var row = Int32(block_idx.x) * Int32(4) + warp_id + Int32(w_iter * NWARPS)
                    if lane == 0 and row < n_out:
                        out_row_ptr[unsafe_offset=Int(row)] = Scalar[OT](0.0)
            else:
                var x_row_ptr = x_ptr.unsafe_offset(Int(x_row) * Int(k_in))
                var w_exp_ptr = w_ptr.unsafe_offset(Int(e_idx) * w_exp_stride)
                var s_exp_ptr = s_ptr.unsafe_offset(Int(e_idx) * s_exp_stride)
                comptime for w_iter in range(WARP_ITERS):
                    var row = Int32(block_idx.x) * Int32(4) + warp_id + Int32(w_iter * NWARPS)
                    if row < n_out:
                        var acc = Float32(0.0)
                        var g_idx = lane
                        while g_idx < num_groups:
                            var w_off = Int(row) * Int(k_words) + Int(g_idx << Int32(2))
                            var k_off = Int(g_idx << Int32(5))
                            var sc = s_exp_ptr[unsafe_offset=Int(row) * Int(num_groups) + Int(g_idx)]
                            var s1 = _dfm_gpu_mxfp4_s1(sc)
                            var s2 = _dfm_gpu_mxfp4_s2(sc)
                            var d = SIMD[DType.float32, 4](0.0)
                            comptime for wi in range(4):
                                var wd = w_exp_ptr[unsafe_offset=w_off + wi]
                                var x0 = x_row_ptr.unsafe_load[width=4](k_off + wi * 8 + 0).cast[DType.float32]()
                                var x1 = x_row_ptr.unsafe_load[width=4](k_off + wi * 8 + 4).cast[DType.float32]()
                                d += x0 * _dfm_gpu_mxfp4_nibble_to_f32[4]((SIMD[DType.uint32, 4](wd) >> SH0) & M4)
                                d += x1 * _dfm_gpu_mxfp4_nibble_to_f32[4]((SIMD[DType.uint32, 4](wd) >> SH1) & M4)
                            acc += (d.reduce_add() * s1) * s2
                            g_idx += Int32(WARP_SIZE)
                        var tot = warp_sum(acc)
                        if lane == 0:
                            out_row_ptr[unsafe_offset=Int(row)] = Scalar[OT](tot)
            p += Int32(grid_dim.y)
    """
    |> String.trim_trailing()
  end
end
