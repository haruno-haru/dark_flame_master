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
    def _dfm_unpack_w4_one8(word: UInt32) -> SIMD[DType.float32, 8]:
        var p04 = bitcast[DType.float16, 2]((word & UInt32(0x000F000F)) | UInt32(0x64006400)) - SIMD[DType.float16, 2](1024.0)
        var p15 = bitcast[DType.float16, 2](((word >> UInt32(4)) & UInt32(0x000F000F)) | UInt32(0x64006400)) - SIMD[DType.float16, 2](1024.0)
        var p26 = bitcast[DType.float16, 2](((word >> UInt32(8)) & UInt32(0x000F000F)) | UInt32(0x64006400)) - SIMD[DType.float16, 2](1024.0)
        var p37 = bitcast[DType.float16, 2](((word >> UInt32(12)) & UInt32(0x000F000F)) | UInt32(0x64006400)) - SIMD[DType.float16, 2](1024.0)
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
        var p = (u & UInt32(0x0000000F)) | ((u & UInt32(0x000000F0)) << UInt32(12))
        comptime if DT == DType.float16:
            comptime if HAS_BIAS:
                var q = bitcast[DType.float16, 2](p | UInt32(0x64006400)) - SIMD[DType.float16, 2](1024.0)
                return rebind[SIMD[DT, 2]](q * rebind[SIMD[DType.float16, 2]](sc2) + rebind[SIMD[DType.float16, 2]](bi2))
            else:
                var q = bitcast[DType.float16, 2](p | UInt32(0x64006400)) - SIMD[DType.float16, 2](1032.0)
                return rebind[SIMD[DT, 2]](q * rebind[SIMD[DType.float16, 2]](sc2))
        else:
            comptime if HAS_BIAS:
                var q = bitcast[DType.bfloat16, 2](p | UInt32(0x43004300)) - SIMD[DType.bfloat16, 2](128.0)
                return rebind[SIMD[DT, 2]](q * rebind[SIMD[DType.bfloat16, 2]](sc2) + rebind[SIMD[DType.bfloat16, 2]](bi2))
            else:
                var q = bitcast[DType.bfloat16, 2](p | UInt32(0x43004300)) - SIMD[DType.bfloat16, 2](136.0)
                return rebind[SIMD[DT, 2]](q * rebind[SIMD[DType.bfloat16, 2]](sc2))
    """
    |> String.trim_trailing()
  end

  def emit_gpu_qmm_gemv_w4_helper do
    """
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
            var xsum = (x0 + x1).reduce_add()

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
                    var d0 = x0 * _dfm_unpack_w4_one8(w0) + x1 * _dfm_unpack_w4_one8(w1)
                    var qdot = d0.reduce_add()
                    var g = Int(row) * Int(num_groups) + Int(g_idx)
                    var s = Float32(s_ptr[unsafe_offset=g])
                    var contrib: Float32
                    comptime if HAS_BIAS:
                        contrib = s * qdot + Float32(b_ptr[unsafe_offset=g]) * xsum
                    else:
                        contrib = s * (qdot - Float32(8.0) * xsum)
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
            var xsum = ((x0 + x1) + (x2 + x3)).reduce_add()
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
                    var d0 = x0a * ((SIMD[DType.uint32, 4](wd[0]) >> SH0) & M4).cast[DType.float32]()
                    d0 += x0b * ((SIMD[DType.uint32, 4](wd[0]) >> SH1) & M4).cast[DType.float32]()
                    d0 += x1a * ((SIMD[DType.uint32, 4](wd[1]) >> SH0) & M4).cast[DType.float32]()
                    d0 += x1b * ((SIMD[DType.uint32, 4](wd[1]) >> SH1) & M4).cast[DType.float32]()
                    d0 += x2a * ((SIMD[DType.uint32, 4](wd[2]) >> SH0) & M4).cast[DType.float32]()
                    d0 += x2b * ((SIMD[DType.uint32, 4](wd[2]) >> SH1) & M4).cast[DType.float32]()
                    d0 += x3a * ((SIMD[DType.uint32, 4](wd[3]) >> SH0) & M4).cast[DType.float32]()
                    d0 += x3b * ((SIMD[DType.uint32, 4](wd[3]) >> SH1) & M4).cast[DType.float32]()
                    var g = Int(row) * Int(num_groups) + Int(g_idx)
                    var s = Float32(s_ptr[unsafe_offset=g])
                    var contrib: Float32
                    comptime if HAS_BIAS:
                        contrib = s * d0.reduce_add() + Float32(b_ptr[unsafe_offset=g]) * xsum
                    else:
                        contrib = s * (d0.reduce_add() - Float32(8.0) * xsum)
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
                var aln = ((Int(x_ptr) & (X_ALN - 1)) == 0) and ((Int(w_ptr) & 7) == 0) and ((Int(k_words) & 1) == 0)
                if aln:
                    comptime for w_iter in range(WARP_ITERS):
                        var warp_slot = warp_id + Int32(w_iter * NWARPS)
                        var row_base = (Int32(block_idx.x) * Int32(4) + warp_slot) * Int32(NR)
                        if row_base < n_out:
                            _dfm_w4_gemv_bm1_nv[XT, ST, OT, GROUP_SIZE, HAS_BIAS, HAS_RES, NR, True](
                                x_ptr, w_ptr, s_ptr, b_ptr, res_ptr, out_ptr, row_base, lane, n_out, k_words, k_pairs, num_groups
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
end
