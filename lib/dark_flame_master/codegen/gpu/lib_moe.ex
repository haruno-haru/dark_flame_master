defmodule DarkFlameMaster.Codegen.GPU.LibMoE do
  @moduledoc false

  import DarkFlameMaster.Codegen.GPU.LibCore,
    only: [arch_is_apple_expr: 0, arch_is_nvidia_expr: 0]

  def emit_gpu_moe_idx_helpers do
    """
    @always_inline
    def _dfm_moe_idx_valid[IT: DType](raw: Scalar[IT], limit: Int64) -> Int64:
        comptime if IT == DType.uint64:
            if limit <= Int64(0) or UInt64(raw) >= UInt64(limit):
                return Int64(-1)
            return Int64(UInt64(raw))
        else:
            var v = Int64(raw)
            if v < Int64(0) or v >= limit:
                return Int64(-1)
            return v

    @always_inline
    def _dfm_moe_sort_key[IT: DType](raw: Scalar[IT], e_total: Int64) -> Int32:
        comptime if IT == DType.uint64:
            if e_total <= Int64(0) or UInt64(raw) >= UInt64(e_total):
                return Int32(e_total)
            return Int32(UInt64(raw))
        else:
            var v = Int64(raw)
            if v < Int64(0):
                return Int32(-1)
            if v >= e_total:
                return Int32(e_total)
            return Int32(v)

    @always_inline
    def _dfm_moe_x_row[
        LIT: DType,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
    ](
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        p: Int32,
        t_dim: Int32,
        m_lhs: Int64,
    ) -> Int64:
        comptime if HAS_LHS_IDX:
            return _dfm_moe_idx_valid[LIT](lhs_idx_ptr[unsafe_offset=Int(p)], m_lhs)
        elif X_DIV_ONE:
            var r = Int64(p)
            return r if (r >= Int64(0) and r < m_lhs) else Int64(-1)
        else:
            var r = Int64(p // t_dim)
            return r if (r >= Int64(0) and r < m_lhs) else Int64(-1)
    """
    |> String.trim_trailing()
  end

  def emit_gpu_moe_gemv_w4_helper do
    """
    def _dfm_gpu_moe_gemv_w4[
        XT: DType,
        ST: DType,
        OT: DType,
        RIT: DType,
        LIT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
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
        comptime G_SHIFT = Int32(5) if GROUP_SIZE == 32 else (Int32(6) if GROUP_SIZE == 64 else Int32(7))
        comptime X_ALN = 16

        var tid = Int32(thread_idx.x)
        var lane = tid % Int32(WARP_SIZE)
        var warp_id = tid // Int32(WARP_SIZE)
        var k_words = k_in >> Int32(3)
        var k_pairs = k_words >> Int32(1)
        var k_quads = k_words >> Int32(2)
        var num_groups = k_in >> G_SHIFT
        var w_exp_stride = Int(n_out) * Int(k_words)
        var s_exp_stride = Int(n_out) * Int(num_groups)

        var p = Int32(block_idx.y)
        while p < pairs:
            var e_idx = _dfm_moe_idx_valid[RIT](rhs_idx_ptr[unsafe_offset=Int(p)], Int64(e_total))
            var x_row = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p, t_dim, m_lhs)
            var out_row_ptr = out_ptr.unsafe_offset(Int(p) * Int(n_out))
            if e_idx < Int64(0) or x_row < Int64(0):
                comptime for w_iter in range(WARP_ITERS):
                    var warp_slot = warp_id + Int32(w_iter * NWARPS)
                    var row = Int32(block_idx.x) * Int32(4) + warp_slot
                    if lane == 0 and row < n_out:
                        out_row_ptr[unsafe_offset=Int(row)] = Scalar[OT](0.0)
            else:
                var x_row_ptr = x_ptr.unsafe_offset(Int(x_row) * Int(k_in))
                var w_exp_ptr = w_ptr.unsafe_offset(Int(e_idx) * w_exp_stride)
                var s_exp_ptr = s_ptr.unsafe_offset(Int(e_idx) * s_exp_stride)
                var b_exp_ptr = b_ptr.unsafe_offset(Int(e_idx) * s_exp_stride)
                comptime if #{arch_is_nvidia_expr()}:
                    var aln = ((Int(x_row_ptr) & (X_ALN - 1)) == 0) and ((Int(w_exp_ptr) & 7) == 0) and ((Int(k_words) & 1) == 0)
                    if aln:
                        comptime for w_iter in range(WARP_ITERS):
                            var warp_slot = warp_id + Int32(w_iter * NWARPS)
                            var row = Int32(block_idx.x) * Int32(4) + warp_slot
                            if row < n_out:
                                _dfm_w4_gemv_bm1_nv[XT, ST, OT, GROUP_SIZE, HAS_BIAS, False, 1, True](
                                    x_row_ptr, w_exp_ptr, s_exp_ptr, b_exp_ptr, out_row_ptr, out_row_ptr, row, lane, n_out, k_words, k_pairs, num_groups
                                )
                    else:
                        comptime for w_iter in range(WARP_ITERS):
                            var warp_slot = warp_id + Int32(w_iter * NWARPS)
                            var row = Int32(block_idx.x) * Int32(4) + warp_slot
                            if row < n_out:
                                _dfm_w4_gemv_bm1_nv[XT, ST, OT, GROUP_SIZE, HAS_BIAS, False, 1, False](
                                    x_row_ptr, w_exp_ptr, s_exp_ptr, b_exp_ptr, out_row_ptr, out_row_ptr, row, lane, n_out, k_words, k_pairs, num_groups
                                )
                elif #{arch_is_apple_expr()}:
                    comptime for w_iter in range(WARP_ITERS):
                        var warp_slot = warp_id + Int32(w_iter * NWARPS)
                        var row = Int32(block_idx.x) * Int32(4) + warp_slot
                        if row < n_out:
                            _dfm_w4_gemv_bm1_w4[XT, ST, OT, GROUP_SIZE, HAS_BIAS, False, 1, False](
                                x_row_ptr, w_exp_ptr, s_exp_ptr, b_exp_ptr, out_row_ptr, out_row_ptr, row, lane, n_out, k_words, k_quads, num_groups
                            )
                else:
                    var aln = ((Int(x_row_ptr) & (X_ALN - 1)) == 0) and ((Int(w_exp_ptr) & 15) == 0) and ((Int(k_words) & 3) == 0)
                    if aln:
                        comptime for w_iter in range(WARP_ITERS):
                            var warp_slot = warp_id + Int32(w_iter * NWARPS)
                            var row = Int32(block_idx.x) * Int32(4) + warp_slot
                            if row < n_out:
                                _dfm_w4_gemv_bm1_w4[XT, ST, OT, GROUP_SIZE, HAS_BIAS, False, 1, True](
                                    x_row_ptr, w_exp_ptr, s_exp_ptr, b_exp_ptr, out_row_ptr, out_row_ptr, row, lane, n_out, k_words, k_quads, num_groups
                                )
                    else:
                        comptime for w_iter in range(WARP_ITERS):
                            var warp_slot = warp_id + Int32(w_iter * NWARPS)
                            var row = Int32(block_idx.x) * Int32(4) + warp_slot
                            if row < n_out:
                                _dfm_w4_gemv_bm1_w4[XT, ST, OT, GROUP_SIZE, HAS_BIAS, False, 1, False](
                                    x_row_ptr, w_exp_ptr, s_exp_ptr, b_exp_ptr, out_row_ptr, out_row_ptr, row, lane, n_out, k_words, k_quads, num_groups
                                )
            p += Int32(grid_dim.y)
    """
    |> String.trim_trailing()
  end

  def emit_gpu_moe_gemv_w8_helper do
    """
    def _dfm_gpu_moe_gemv_w8[
        XT: DType,
        ST: DType,
        OT: DType,
        RIT: DType,
        LIT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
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
        comptime G_SHIFT = Int32(5) if GROUP_SIZE == 32 else (Int32(6) if GROUP_SIZE == 64 else Int32(7))
        comptime X_ALN = 16

        var tid = Int32(thread_idx.x)
        var lane = tid % Int32(WARP_SIZE)
        var warp_id = tid // Int32(WARP_SIZE)
        var k_words = k_in >> Int32(2)
        var k_pairs = k_words >> Int32(1)
        var num_groups = k_in >> G_SHIFT
        var w_exp_stride = Int(n_out) * Int(k_words)
        var s_exp_stride = Int(n_out) * Int(num_groups)

        var p = Int32(block_idx.y)
        while p < pairs:
            var e_idx = _dfm_moe_idx_valid[RIT](rhs_idx_ptr[unsafe_offset=Int(p)], Int64(e_total))
            var x_row = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p, t_dim, m_lhs)
            var out_row_ptr = out_ptr.unsafe_offset(Int(p) * Int(n_out))
            if e_idx < Int64(0) or x_row < Int64(0):
                comptime for w_iter in range(WARP_ITERS):
                    var warp_slot = warp_id + Int32(w_iter * NWARPS)
                    var row = Int32(block_idx.x) * Int32(4) + warp_slot
                    if lane == 0 and row < n_out:
                        out_row_ptr[unsafe_offset=Int(row)] = Scalar[OT](0.0)
            else:
                var x_row_ptr = x_ptr.unsafe_offset(Int(x_row) * Int(k_in))
                var w_exp_ptr = w_ptr.unsafe_offset(Int(e_idx) * w_exp_stride)
                var s_exp_ptr = s_ptr.unsafe_offset(Int(e_idx) * s_exp_stride)
                var b_exp_ptr = b_ptr.unsafe_offset(Int(e_idx) * s_exp_stride)
                comptime if #{arch_is_apple_expr()}:
                    comptime for w_iter in range(WARP_ITERS):
                        var warp_slot = warp_id + Int32(w_iter * NWARPS)
                        var row = Int32(block_idx.x) * Int32(4) + warp_slot
                        if row < n_out:
                            _dfm_w8_gemv_bm1_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, False, 1, False](
                                x_row_ptr, w_exp_ptr, s_exp_ptr, b_exp_ptr, out_row_ptr, out_row_ptr, row, lane, n_out, k_words, k_pairs, num_groups
                            )
                else:
                    var aln = ((Int(x_row_ptr) & (X_ALN - 1)) == 0) and ((Int(w_exp_ptr) & 7) == 0) and ((Int(k_words) & 1) == 0)
                    if aln:
                        comptime for w_iter in range(WARP_ITERS):
                            var warp_slot = warp_id + Int32(w_iter * NWARPS)
                            var row = Int32(block_idx.x) * Int32(4) + warp_slot
                            if row < n_out:
                                _dfm_w8_gemv_bm1_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, False, 1, True](
                                    x_row_ptr, w_exp_ptr, s_exp_ptr, b_exp_ptr, out_row_ptr, out_row_ptr, row, lane, n_out, k_words, k_pairs, num_groups
                                )
                    else:
                        comptime for w_iter in range(WARP_ITERS):
                            var warp_slot = warp_id + Int32(w_iter * NWARPS)
                            var row = Int32(block_idx.x) * Int32(4) + warp_slot
                            if row < n_out:
                                _dfm_w8_gemv_bm1_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, False, 1, False](
                                    x_row_ptr, w_exp_ptr, s_exp_ptr, b_exp_ptr, out_row_ptr, out_row_ptr, row, lane, n_out, k_words, k_pairs, num_groups
                                )
            p += Int32(grid_dim.y)
    """
    |> String.trim_trailing()
  end

  def emit_gpu_moe_partition_helpers do
    """
    @always_inline
    def _dfm_moe_append_tiles(
        tile_sched_ptr: Pointer[Int32, MutAnyOrigin],
        nt_in: Int32,
        exp_id: Int32,
        start: Int32,
        count: Int32,
        bm: Int32,
    ) -> Int32:
        var nt = nt_in
        var off = Int32(0)
        while off < count:
            var c = min(bm, count - off)
            var base = Int(nt) * 3 + 1
            tile_sched_ptr[unsafe_offset=base] = exp_id
            tile_sched_ptr[unsafe_offset=base + 1] = start + off
            tile_sched_ptr[unsafe_offset=base + 2] = c
            nt += Int32(1)
            off += c
        return nt

    def _dfm_gpu_moe_sort_1cta[
        RIT: DType,
        LIT: DType,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
        BUILD_TILES: Bool,
    ](
        rhs_idx_ptr: Pointer[Scalar[RIT], MutAnyOrigin],
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        off_ptr: Pointer[Int32, MutAnyOrigin],
        sorted_pairs_ptr: Pointer[Int32, MutAnyOrigin],
        tile_sched_ptr: Pointer[Int32, MutAnyOrigin],
        pairs: Int32,
        e_total: Int32,
        m_lhs: Int64,
        t_dim: Int32,
        bm: Int32,
    ):
        var smem = stack_allocation[513, Int32, address_space=AddressSpace.shared]()
        var tid = Int(thread_idx.x)
        var ei = Int(e_total)
        var pi = Int(pairs)

        var b = tid
        while b <= ei:
            smem[unsafe_offset=b] = Int32(0)
            b += 256
        barrier()

        var p = tid
        while p < pi:
            var e_idx = _dfm_moe_idx_valid[RIT](rhs_idx_ptr[unsafe_offset=p], Int64(e_total))
            var x_row = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, Int32(p), t_dim, m_lhs)
            var bin = Int(e_idx) if (e_idx >= Int64(0) and x_row >= Int64(0)) else ei
            _ = Atomic.fetch_add(smem.unsafe_offset(bin), Int32(1))
            p += 256
        barrier()

        comptime if #{arch_is_nvidia_expr()}:
            var w_c_sum = stack_allocation[16, Int32, address_space=AddressSpace.shared]()
            var w_t_sum = stack_allocation[16, Int32, address_space=AddressSpace.shared]()
            var lid = tid & 31
            var wid = tid >> 5
            var n_bins = ei + 1

            var c0 = smem[unsafe_offset=tid] if tid < n_bins else Int32(0)
            var t0 = Int32(0)
            comptime if BUILD_TILES:
                if c0 > Int32(0):
                    t0 = (c0 + bm - Int32(1)) // bm
            var sc0 = c0
            var st0 = t0
            comptime for d in [1, 2, 4, 8, 16]:
                var vc = shuffle_up(sc0, UInt32(d))
                var vt = shuffle_up(st0, UInt32(d))
                if lid >= d:
                    sc0 += vc
                    st0 += vt
            if lid == 31:
                w_c_sum[unsafe_offset=wid] = sc0
                w_t_sum[unsafe_offset=wid] = st0

            var c1 = Int32(0)
            var t1 = Int32(0)
            var sc1 = Int32(0)
            var st1 = Int32(0)
            if n_bins > 256:
                var b1 = tid + 256
                c1 = smem[unsafe_offset=b1] if b1 < min(n_bins, 512) else Int32(0)
                comptime if BUILD_TILES:
                    if c1 > Int32(0):
                        t1 = (c1 + bm - Int32(1)) // bm
                sc1 = c1
                st1 = t1
                comptime for d in [1, 2, 4, 8, 16]:
                    var vc = shuffle_up(sc1, UInt32(d))
                    var vt = shuffle_up(st1, UInt32(d))
                    if lid >= d:
                        sc1 += vc
                        st1 += vt
            if lid == 31:
                w_c_sum[unsafe_offset=wid + 8] = sc1
                w_t_sum[unsafe_offset=wid + 8] = st1
            barrier()

            if wid == 0:
                var wc = w_c_sum[unsafe_offset=lid] if lid < 16 else Int32(0)
                var wt = w_t_sum[unsafe_offset=lid] if lid < 16 else Int32(0)
                var swc = wc
                var swt = wt
                comptime for d in [1, 2, 4, 8]:
                    var vc = shuffle_up(swc, UInt32(d))
                    var vt = shuffle_up(swt, UInt32(d))
                    if lid >= d:
                        swc += vc
                        swt += vt
                if lid < 16:
                    w_c_sum[unsafe_offset=lid] = swc - wc
                    w_t_sum[unsafe_offset=lid] = swt - wt
                if lid == 15:
                    var extra_c = smem[unsafe_offset=512] if ei == 512 else Int32(0)
                    var extra_t = Int32(0)
                    comptime if BUILD_TILES:
                        if extra_c > Int32(0):
                            extra_t = (extra_c + bm - Int32(1)) // bm
                    if ei == 512:
                        off_ptr[unsafe_offset=512] = swc
                        smem[unsafe_offset=512] = swc
                        comptime if BUILD_TILES:
                            if extra_c > Int32(0):
                                _ = _dfm_moe_append_tiles(tile_sched_ptr, swt, Int32(-1), swc, extra_c, bm)
                    off_ptr[unsafe_offset=ei + 1] = swc + extra_c
                    off_ptr[unsafe_offset=ei + 2] = Int32(0)
                    comptime if BUILD_TILES:
                        tile_sched_ptr[unsafe_offset=0] = swt + extra_t
            barrier()

            if tid < n_bins:
                var exc_c = (sc0 - c0) + w_c_sum[unsafe_offset=wid]
                off_ptr[unsafe_offset=tid] = exc_c
                smem[unsafe_offset=tid] = exc_c
                comptime if BUILD_TILES:
                    if c0 > Int32(0):
                        var eid = Int32(tid) if tid < ei else Int32(-1)
                        _ = _dfm_moe_append_tiles(tile_sched_ptr, (st0 - t0) + w_t_sum[unsafe_offset=wid], eid, exc_c, c0, bm)
            if n_bins > 256 and tid + 256 < min(n_bins, 512):
                var b1 = tid + 256
                var exc_c = (sc1 - c1) + w_c_sum[unsafe_offset=wid + 8]
                off_ptr[unsafe_offset=b1] = exc_c
                smem[unsafe_offset=b1] = exc_c
                comptime if BUILD_TILES:
                    if c1 > Int32(0):
                        var eid = Int32(b1) if b1 < ei else Int32(-1)
                        _ = _dfm_moe_append_tiles(tile_sched_ptr, (st1 - t1) + w_t_sum[unsafe_offset=wid + 8], eid, exc_c, c1, bm)
            barrier()
        else:
            if tid == 0:
                var acc = Int32(0)
                var nt = Int32(0)
                for k in range(ei + 1):
                    var c = smem[unsafe_offset=k]
                    off_ptr[unsafe_offset=k] = acc
                    smem[unsafe_offset=k] = acc
                    comptime if BUILD_TILES:
                        if c > Int32(0):
                            var eid = Int32(k) if k < ei else Int32(-1)
                            nt = _dfm_moe_append_tiles(tile_sched_ptr, nt, eid, acc, c, bm)
                    acc += c
                off_ptr[unsafe_offset=ei + 1] = acc
                off_ptr[unsafe_offset=ei + 2] = Int32(0)
                comptime if BUILD_TILES:
                    tile_sched_ptr[unsafe_offset=0] = nt
            barrier()

        p = tid
        while p < pi:
            var e_idx = _dfm_moe_idx_valid[RIT](rhs_idx_ptr[unsafe_offset=p], Int64(e_total))
            var x_row = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, Int32(p), t_dim, m_lhs)
            var bin = Int(e_idx) if (e_idx >= Int64(0) and x_row >= Int64(0)) else ei
            var pos = Atomic.fetch_add(smem.unsafe_offset(bin), Int32(1))
            sorted_pairs_ptr[unsafe_offset=Int(pos)] = Int32(p)
            p += 256

    def _dfm_gpu_moe_hist[
        RIT: DType,
        LIT: DType,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
    ](
        rhs_idx_ptr: Pointer[Scalar[RIT], MutAnyOrigin],
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        counts_ptr: Pointer[Int32, MutAnyOrigin],
        pairs: Int32,
        e_total: Int32,
        m_lhs: Int64,
        t_dim: Int32,
    ):
        var ei = Int(e_total)
        var pi = Int(pairs)
        var stride = Int(grid_dim.x) * Int(block_dim.x)
        var p = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
        while p < pi:
            var e_idx = _dfm_moe_idx_valid[RIT](rhs_idx_ptr[unsafe_offset=p], Int64(e_total))
            var x_row = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, Int32(p), t_dim, m_lhs)
            var bin = Int(e_idx) if (e_idx >= Int64(0) and x_row >= Int64(0)) else ei
            _ = Atomic.fetch_add(counts_ptr.unsafe_offset(bin), Int32(1))
            p += stride

    def _dfm_gpu_moe_scan[BUILD_TILES: Bool](
        counts_ptr: Pointer[Int32, MutAnyOrigin],
        off_ptr: Pointer[Int32, MutAnyOrigin],
        tile_sched_ptr: Pointer[Int32, MutAnyOrigin],
        e_total: Int32,
        bm: Int32,
    ):
        if Int(block_idx.x) == 0 and Int(thread_idx.x) == 0:
            var ei = Int(e_total)
            var acc = Int32(0)
            var nt = Int32(0)
            for k in range(ei + 1):
                var c = counts_ptr[unsafe_offset=k]
                off_ptr[unsafe_offset=k] = acc
                counts_ptr[unsafe_offset=k] = acc
                comptime if BUILD_TILES:
                    if c > Int32(0):
                        var eid = Int32(k) if k < ei else Int32(-1)
                        nt = _dfm_moe_append_tiles(tile_sched_ptr, nt, eid, acc, c, bm)
                acc += c
            off_ptr[unsafe_offset=ei + 1] = acc
            off_ptr[unsafe_offset=ei + 2] = Int32(0)
            comptime if BUILD_TILES:
                tile_sched_ptr[unsafe_offset=0] = nt

    def _dfm_gpu_moe_scatter[
        RIT: DType,
        LIT: DType,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
    ](
        rhs_idx_ptr: Pointer[Scalar[RIT], MutAnyOrigin],
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        cursor_ptr: Pointer[Int32, MutAnyOrigin],
        sorted_pairs_ptr: Pointer[Int32, MutAnyOrigin],
        pairs: Int32,
        e_total: Int32,
        m_lhs: Int64,
        t_dim: Int32,
    ):
        var ei = Int(e_total)
        var pi = Int(pairs)
        var stride = Int(grid_dim.x) * Int(block_dim.x)
        var p = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
        while p < pi:
            var e_idx = _dfm_moe_idx_valid[RIT](rhs_idx_ptr[unsafe_offset=p], Int64(e_total))
            var x_row = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, Int32(p), t_dim, m_lhs)
            var bin = Int(e_idx) if (e_idx >= Int64(0) and x_row >= Int64(0)) else ei
            var pos = Atomic.fetch_add(cursor_ptr.unsafe_offset(bin), Int32(1))
            sorted_pairs_ptr[unsafe_offset=Int(pos)] = Int32(p)
            p += stride

    def _dfm_gpu_moe_sorted_scan[
        RIT: DType,
        LIT: DType,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
        BUILD_TILES: Bool,
    ](
        rhs_idx_ptr: Pointer[Scalar[RIT], MutAnyOrigin],
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        off_ptr: Pointer[Int32, MutAnyOrigin],
        sorted_pairs_ptr: Pointer[Int32, MutAnyOrigin],
        counts_ptr: Pointer[Int32, MutAnyOrigin],
        tile_sched_ptr: Pointer[Int32, MutAnyOrigin],
        pairs: Int32,
        e_total: Int32,
        m_lhs: Int64,
        t_dim: Int32,
        bm: Int32,
    ):
        var unsorted = stack_allocation[1, Int32, address_space=AddressSpace.shared]()
        var s_off = stack_allocation[513, Int32, address_space=AddressSpace.shared]()
        var tid = Int(thread_idx.x)
        var ei = Int(e_total)
        var pi = Int(pairs)

        if tid == 0:
            unsorted[unsafe_offset=0] = Int32(0)
        barrier()

        var p = tid + 1
        while p < pi:
            var kp = _dfm_moe_sort_key[RIT](rhs_idx_ptr[unsafe_offset=p - 1], Int64(e_total))
            var kc = _dfm_moe_sort_key[RIT](rhs_idx_ptr[unsafe_offset=p], Int64(e_total))
            if kp > kc:
                _ = Atomic.fetch_add(unsorted, Int32(1))
                break
            p += 256
        comptime if HAS_LHS_IDX and BUILD_TILES:
            var q = tid
            while q < pi:
                var xr = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, Int32(q), t_dim, m_lhs)
                if xr < Int64(0):
                    _ = Atomic.fetch_add(unsorted, Int32(1))
                    break
                q += 256
        barrier()

        if unsorted[unsafe_offset=0] == Int32(0):
            if ei <= 512:
                var e = tid
                while e <= ei:
                    var lo = 0
                    var hi = pi
                    while lo < hi:
                        var mid = (lo + hi) >> 1
                        var km = _dfm_moe_sort_key[RIT](rhs_idx_ptr[unsafe_offset=mid], Int64(e_total))
                        if km < Int32(e):
                            lo = mid + 1
                        else:
                            hi = mid
                    var lo_i32 = Int32(lo)
                    off_ptr[unsafe_offset=e] = lo_i32
                    s_off[unsafe_offset=e] = lo_i32
                    e += 256
                comptime if BUILD_TILES:
                    var sp = tid
                    while sp < pi:
                        sorted_pairs_ptr[unsafe_offset=sp] = Int32(sp)
                        sp += 256
                barrier()
                if tid == 0:
                    off_ptr[unsafe_offset=ei + 1] = pairs
                    off_ptr[unsafe_offset=ei + 2] = Int32(1)
                    comptime if BUILD_TILES:
                        var nt = Int32(0)
                        for k in range(ei):
                            var s = s_off[unsafe_offset=k]
                            var c = s_off[unsafe_offset=k + 1] - s
                            if c > Int32(0):
                                nt = _dfm_moe_append_tiles(tile_sched_ptr, nt, Int32(k), s, c, bm)
                        var neg_end = s_off[unsafe_offset=0]
                        if neg_end > Int32(0):
                            nt = _dfm_moe_append_tiles(tile_sched_ptr, nt, Int32(-1), Int32(0), neg_end, bm)
                        var hi_s = s_off[unsafe_offset=ei]
                        var hi_c = pairs - hi_s
                        if hi_c > Int32(0):
                            nt = _dfm_moe_append_tiles(tile_sched_ptr, nt, Int32(-1), hi_s, hi_c, bm)
                        tile_sched_ptr[unsafe_offset=0] = nt
            else:
                var e = tid
                while e <= ei:
                    var lo = 0
                    var hi = pi
                    while lo < hi:
                        var mid = (lo + hi) >> 1
                        var km = _dfm_moe_sort_key[RIT](rhs_idx_ptr[unsafe_offset=mid], Int64(e_total))
                        if km < Int32(e):
                            lo = mid + 1
                        else:
                            hi = mid
                    off_ptr[unsafe_offset=e] = Int32(lo)
                    e += 256
                comptime if BUILD_TILES:
                    var sp = tid
                    while sp < pi:
                        sorted_pairs_ptr[unsafe_offset=sp] = Int32(sp)
                        sp += 256
                _dfm_gpu_device_barrier()
                if tid == 0:
                    off_ptr[unsafe_offset=ei + 1] = pairs
                    off_ptr[unsafe_offset=ei + 2] = Int32(1)
                    comptime if BUILD_TILES:
                        var nt = Int32(0)
                        for k in range(ei):
                            var s = off_ptr[unsafe_offset=k]
                            var c = off_ptr[unsafe_offset=k + 1] - s
                            if c > Int32(0):
                                nt = _dfm_moe_append_tiles(tile_sched_ptr, nt, Int32(k), s, c, bm)
                        var neg_end = off_ptr[unsafe_offset=0]
                        if neg_end > Int32(0):
                            nt = _dfm_moe_append_tiles(tile_sched_ptr, nt, Int32(-1), Int32(0), neg_end, bm)
                        var hi_s = off_ptr[unsafe_offset=ei]
                        var hi_c = pairs - hi_s
                        if hi_c > Int32(0):
                            nt = _dfm_moe_append_tiles(tile_sched_ptr, nt, Int32(-1), hi_s, hi_c, bm)
                        tile_sched_ptr[unsafe_offset=0] = nt
        else:
            if tid == 0:
                for k in range(ei + 1):
                    counts_ptr[unsafe_offset=k] = Int32(0)
                for j in range(pi):
                    var e_idx = _dfm_moe_idx_valid[RIT](rhs_idx_ptr[unsafe_offset=j], Int64(e_total))
                    var x_row = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, Int32(j), t_dim, m_lhs)
                    var bin = Int(e_idx) if (e_idx >= Int64(0) and x_row >= Int64(0)) else ei
                    counts_ptr[unsafe_offset=bin] = counts_ptr[unsafe_offset=bin] + Int32(1)
                var acc = Int32(0)
                var nt = Int32(0)
                for k in range(ei + 1):
                    var c = counts_ptr[unsafe_offset=k]
                    off_ptr[unsafe_offset=k] = acc
                    counts_ptr[unsafe_offset=k] = acc
                    comptime if BUILD_TILES:
                        if c > Int32(0):
                            var eid = Int32(k) if k < ei else Int32(-1)
                            nt = _dfm_moe_append_tiles(tile_sched_ptr, nt, eid, acc, c, bm)
                    acc += c
                off_ptr[unsafe_offset=ei + 1] = acc
                off_ptr[unsafe_offset=ei + 2] = Int32(0)
                comptime if BUILD_TILES:
                    tile_sched_ptr[unsafe_offset=0] = nt
                for j in range(pi):
                    var e_idx = _dfm_moe_idx_valid[RIT](rhs_idx_ptr[unsafe_offset=j], Int64(e_total))
                    var x_row = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, Int32(j), t_dim, m_lhs)
                    var bin = Int(e_idx) if (e_idx >= Int64(0) and x_row >= Int64(0)) else ei
                    var pos = counts_ptr[unsafe_offset=bin]
                    counts_ptr[unsafe_offset=bin] = pos + Int32(1)
                    sorted_pairs_ptr[unsafe_offset=Int(pos)] = Int32(j)
    """
    |> String.trim_trailing()
  end

  def emit_gpu_moe_gemm_w4_helper do
    """
    @always_inline
    def _dfm_moe_gemm_w4_warp[
        XT: DType,
        ST: DType,
        OT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        ALIGNED: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        row: Int32,
        lane: Int32,
        n_out: Int32,
        k_in: Int32,
        k_words: Int32,
        k_pairs: Int32,
        num_groups: Int32,
        p0: Int32, p1: Int32, p2: Int32, p3: Int32, p4: Int32, p5: Int32, p6: Int32, p7: Int32,
        xr0: Int64, xr1: Int64, xr2: Int64, xr3: Int64, xr4: Int64, xr5: Int64, xr6: Int64, xr7: Int64,
    ):
        comptime PG_SHIFT = Int32(1) if GROUP_SIZE == 32 else (Int32(2) if GROUP_SIZE == 64 else Int32(3))
        comptime X_ALN = 16
        comptime SH0 = SIMD[DType.uint32, 4](0, 4, 8, 12)
        comptime SH1 = SIMD[DType.uint32, 4](16, 20, 24, 28)
        comptime M4 = SIMD[DType.uint32, 4](0xF)

        var a0 = Float32(0.0)
        var a1 = Float32(0.0)
        var a2 = Float32(0.0)
        var a3 = Float32(0.0)
        var a4 = Float32(0.0)
        var a5 = Float32(0.0)
        var a6 = Float32(0.0)
        var a7 = Float32(0.0)

        var k_i = Int(k_in)
        var p_idx = lane
        while p_idx < k_pairs:
            var w_off = p_idx << Int32(1)
            var k_off = Int(p_idx << Int32(4))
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
            var q01: SIMD[DType.float32, 8]
            var q23: SIMD[DType.float32, 8]
            comptime if #{arch_is_nvidia_expr()}:
                q01 = _dfm_unpack_w4_one8(wda)
                q23 = _dfm_unpack_w4_one8(wdb)
            else:
                var q0 = ((SIMD[DType.uint32, 4](wda) >> SH0) & M4).cast[DType.float32]()
                var q1 = ((SIMD[DType.uint32, 4](wda) >> SH1) & M4).cast[DType.float32]()
                var q2 = ((SIMD[DType.uint32, 4](wdb) >> SH0) & M4).cast[DType.float32]()
                var q3 = ((SIMD[DType.uint32, 4](wdb) >> SH1) & M4).cast[DType.float32]()
                q01 = q0.join(q1)
                q23 = q2.join(q3)
            var w0: SIMD[DType.float32, 8]
            var w1: SIMD[DType.float32, 8]
            comptime if HAS_BIAS:
                var bi = Float32(b_ptr[unsafe_offset=g_off])
                w0 = q01 * sc + bi
                w1 = q23 * sc + bi
            else:
                w0 = (q01 - Float32(8.0)) * sc
                w1 = (q23 - Float32(8.0)) * sc

            if xr0 >= Int64(0):
                var bx = Int(xr0) * k_i + k_off
                comptime if ALIGNED:
                    a0 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8, alignment=X_ALN](bx + 8).cast[DType.float32]() * w1).reduce_add()
                else:
                    a0 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8](bx + 8).cast[DType.float32]() * w1).reduce_add()
            if xr1 >= Int64(0):
                var bx = Int(xr1) * k_i + k_off
                comptime if ALIGNED:
                    a1 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8, alignment=X_ALN](bx + 8).cast[DType.float32]() * w1).reduce_add()
                else:
                    a1 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8](bx + 8).cast[DType.float32]() * w1).reduce_add()
            if xr2 >= Int64(0):
                var bx = Int(xr2) * k_i + k_off
                comptime if ALIGNED:
                    a2 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8, alignment=X_ALN](bx + 8).cast[DType.float32]() * w1).reduce_add()
                else:
                    a2 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8](bx + 8).cast[DType.float32]() * w1).reduce_add()
            if xr3 >= Int64(0):
                var bx = Int(xr3) * k_i + k_off
                comptime if ALIGNED:
                    a3 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8, alignment=X_ALN](bx + 8).cast[DType.float32]() * w1).reduce_add()
                else:
                    a3 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8](bx + 8).cast[DType.float32]() * w1).reduce_add()
            if xr4 >= Int64(0):
                var bx = Int(xr4) * k_i + k_off
                comptime if ALIGNED:
                    a4 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8, alignment=X_ALN](bx + 8).cast[DType.float32]() * w1).reduce_add()
                else:
                    a4 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8](bx + 8).cast[DType.float32]() * w1).reduce_add()
            if xr5 >= Int64(0):
                var bx = Int(xr5) * k_i + k_off
                comptime if ALIGNED:
                    a5 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8, alignment=X_ALN](bx + 8).cast[DType.float32]() * w1).reduce_add()
                else:
                    a5 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8](bx + 8).cast[DType.float32]() * w1).reduce_add()
            if xr6 >= Int64(0):
                var bx = Int(xr6) * k_i + k_off
                comptime if ALIGNED:
                    a6 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8, alignment=X_ALN](bx + 8).cast[DType.float32]() * w1).reduce_add()
                else:
                    a6 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8](bx + 8).cast[DType.float32]() * w1).reduce_add()
            if xr7 >= Int64(0):
                var bx = Int(xr7) * k_i + k_off
                comptime if ALIGNED:
                    a7 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8, alignment=X_ALN](bx + 8).cast[DType.float32]() * w1).reduce_add()
                else:
                    a7 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * w0 + x_ptr.unsafe_load[width=8](bx + 8).cast[DType.float32]() * w1).reduce_add()
            p_idx += Int32(WARP_SIZE)

        var t0 = warp_sum(a0)
        var t1 = warp_sum(a1)
        var t2 = warp_sum(a2)
        var t3 = warp_sum(a3)
        var t4 = warp_sum(a4)
        var t5 = warp_sum(a5)
        var t6 = warp_sum(a6)
        var t7 = warp_sum(a7)
        if lane == 0:
            var n_i = Int(n_out)
            var r_i = Int(row)
            if p0 >= Int32(0):
                out_ptr[unsafe_offset=Int(p0) * n_i + r_i] = Scalar[OT](t0) if xr0 >= Int64(0) else Scalar[OT](0.0)
            if p1 >= Int32(0):
                out_ptr[unsafe_offset=Int(p1) * n_i + r_i] = Scalar[OT](t1) if xr1 >= Int64(0) else Scalar[OT](0.0)
            if p2 >= Int32(0):
                out_ptr[unsafe_offset=Int(p2) * n_i + r_i] = Scalar[OT](t2) if xr2 >= Int64(0) else Scalar[OT](0.0)
            if p3 >= Int32(0):
                out_ptr[unsafe_offset=Int(p3) * n_i + r_i] = Scalar[OT](t3) if xr3 >= Int64(0) else Scalar[OT](0.0)
            if p4 >= Int32(0):
                out_ptr[unsafe_offset=Int(p4) * n_i + r_i] = Scalar[OT](t4) if xr4 >= Int64(0) else Scalar[OT](0.0)
            if p5 >= Int32(0):
                out_ptr[unsafe_offset=Int(p5) * n_i + r_i] = Scalar[OT](t5) if xr5 >= Int64(0) else Scalar[OT](0.0)
            if p6 >= Int32(0):
                out_ptr[unsafe_offset=Int(p6) * n_i + r_i] = Scalar[OT](t6) if xr6 >= Int64(0) else Scalar[OT](0.0)
            if p7 >= Int32(0):
                out_ptr[unsafe_offset=Int(p7) * n_i + r_i] = Scalar[OT](t7) if xr7 >= Int64(0) else Scalar[OT](0.0)

    def _dfm_gpu_moe_gemm_w4[
        XT: DType,
        ST: DType,
        OT: DType,
        LIT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        off_ptr: Pointer[Int32, MutAnyOrigin],
        sorted_pairs_ptr: Pointer[Int32, MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        pairs: Int32,
        e_total: Int32,
        n_out: Int32,
        k_in: Int32,
        m_lhs: Int64,
        t_dim: Int32,
        m_splits: Int32,
    ):
        comptime BLOCK = 128
        comptime NWARPS = BLOCK // WARP_SIZE
        comptime WARP_ITERS = 4 // NWARPS
        comptime G_SHIFT = Int32(5) if GROUP_SIZE == 32 else (Int32(6) if GROUP_SIZE == 64 else Int32(7))

        var tid = Int32(thread_idx.x)
        var lane = tid % Int32(WARP_SIZE)
        var warp_id = tid // Int32(WARP_SIZE)
        var n_tile = Int32(block_idx.x) // m_splits
        var m_split = Int32(block_idx.x) - n_tile * m_splits
        var k_words = k_in >> Int32(3)
        var k_pairs = k_words >> Int32(1)
        var num_groups = k_in >> G_SHIFT
        var w_exp_stride = Int(n_out) * Int(k_words)
        var s_exp_stride = Int(n_out) * Int(num_groups)
        var mode_flag = off_ptr[unsafe_offset=Int(e_total) + 2]

        var e_cur = Int32(block_idx.y)
        while e_cur <= e_total:
            if e_cur == e_total:
                if m_split == Int32(0) and lane == Int32(0):
                    var n_i = Int(n_out)
                    if mode_flag == Int32(0):
                        var s0 = Int(off_ptr[unsafe_offset=Int(e_total)])
                        var s1 = Int(off_ptr[unsafe_offset=Int(e_total) + 1])
                        for sl in range(s0, s1):
                            var pid = Int(sorted_pairs_ptr[unsafe_offset=sl])
                            comptime for w_iter in range(WARP_ITERS):
                                var row = n_tile * Int32(4) + warp_id + Int32(w_iter * NWARPS)
                                if row < n_out:
                                    out_ptr[unsafe_offset=pid * n_i + Int(row)] = Scalar[OT](0.0)
                    else:
                        var neg_end = Int(off_ptr[unsafe_offset=0])
                        for sl in range(0, neg_end):
                            comptime for w_iter in range(WARP_ITERS):
                                var row = n_tile * Int32(4) + warp_id + Int32(w_iter * NWARPS)
                                if row < n_out:
                                    out_ptr[unsafe_offset=sl * n_i + Int(row)] = Scalar[OT](0.0)
                        var hi_start = Int(off_ptr[unsafe_offset=Int(e_total)])
                        for sl in range(hi_start, Int(pairs)):
                            comptime for w_iter in range(WARP_ITERS):
                                var row = n_tile * Int32(4) + warp_id + Int32(w_iter * NWARPS)
                                if row < n_out:
                                    out_ptr[unsafe_offset=sl * n_i + Int(row)] = Scalar[OT](0.0)
            else:
                var start = off_ptr[unsafe_offset=Int(e_cur)]
                var end = off_ptr[unsafe_offset=Int(e_cur) + 1]
                var count = end - start
                if count > Int32(0):
                    var w_exp_ptr = w_ptr.unsafe_offset(Int(e_cur) * w_exp_stride)
                    var s_exp_ptr = s_ptr.unsafe_offset(Int(e_cur) * s_exp_stride)
                    var b_exp_ptr = b_ptr.unsafe_offset(Int(e_cur) * s_exp_stride)
                    var aln = ((Int(x_ptr) & 15) == 0) and ((Int(w_exp_ptr) & 7) == 0) and ((Int(k_words) & 1) == 0) and ((Int(k_in) & 15) == 0)
                    var m_off = m_split * Int32(8)
                    while m_off < count:
                        var p0 = Int32(-1)
                        var p1 = Int32(-1)
                        var p2 = Int32(-1)
                        var p3 = Int32(-1)
                        var p4 = Int32(-1)
                        var p5 = Int32(-1)
                        var p6 = Int32(-1)
                        var p7 = Int32(-1)
                        var xr0 = Int64(-1)
                        var xr1 = Int64(-1)
                        var xr2 = Int64(-1)
                        var xr3 = Int64(-1)
                        var xr4 = Int64(-1)
                        var xr5 = Int64(-1)
                        var xr6 = Int64(-1)
                        var xr7 = Int64(-1)
                        if m_off < count:
                            p0 = (start + m_off) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off)]
                            xr0 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p0, t_dim, m_lhs)
                        if m_off + Int32(1) < count:
                            p1 = (start + m_off + Int32(1)) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off + Int32(1))]
                            xr1 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p1, t_dim, m_lhs)
                        if m_off + Int32(2) < count:
                            p2 = (start + m_off + Int32(2)) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off + Int32(2))]
                            xr2 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p2, t_dim, m_lhs)
                        if m_off + Int32(3) < count:
                            p3 = (start + m_off + Int32(3)) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off + Int32(3))]
                            xr3 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p3, t_dim, m_lhs)
                        if m_off + Int32(4) < count:
                            p4 = (start + m_off + Int32(4)) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off + Int32(4))]
                            xr4 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p4, t_dim, m_lhs)
                        if m_off + Int32(5) < count:
                            p5 = (start + m_off + Int32(5)) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off + Int32(5))]
                            xr5 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p5, t_dim, m_lhs)
                        if m_off + Int32(6) < count:
                            p6 = (start + m_off + Int32(6)) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off + Int32(6))]
                            xr6 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p6, t_dim, m_lhs)
                        if m_off + Int32(7) < count:
                            p7 = (start + m_off + Int32(7)) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off + Int32(7))]
                            xr7 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p7, t_dim, m_lhs)

                        comptime if #{arch_is_apple_expr()}:
                            comptime for w_iter in range(WARP_ITERS):
                                var row = n_tile * Int32(4) + warp_id + Int32(w_iter * NWARPS)
                                if row < n_out:
                                    _dfm_moe_gemm_w4_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, False](
                                        x_ptr, w_exp_ptr, s_exp_ptr, b_exp_ptr, out_ptr, row, lane, n_out, k_in, k_words, k_pairs, num_groups,
                                        p0, p1, p2, p3, p4, p5, p6, p7, xr0, xr1, xr2, xr3, xr4, xr5, xr6, xr7
                                    )
                        else:
                            if aln:
                                comptime for w_iter in range(WARP_ITERS):
                                    var row = n_tile * Int32(4) + warp_id + Int32(w_iter * NWARPS)
                                    if row < n_out:
                                        _dfm_moe_gemm_w4_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, True](
                                            x_ptr, w_exp_ptr, s_exp_ptr, b_exp_ptr, out_ptr, row, lane, n_out, k_in, k_words, k_pairs, num_groups,
                                            p0, p1, p2, p3, p4, p5, p6, p7, xr0, xr1, xr2, xr3, xr4, xr5, xr6, xr7
                                        )
                            else:
                                comptime for w_iter in range(WARP_ITERS):
                                    var row = n_tile * Int32(4) + warp_id + Int32(w_iter * NWARPS)
                                    if row < n_out:
                                        _dfm_moe_gemm_w4_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, False](
                                            x_ptr, w_exp_ptr, s_exp_ptr, b_exp_ptr, out_ptr, row, lane, n_out, k_in, k_words, k_pairs, num_groups,
                                            p0, p1, p2, p3, p4, p5, p6, p7, xr0, xr1, xr2, xr3, xr4, xr5, xr6, xr7
                                        )
                        m_off += m_splits * Int32(8)
            e_cur += Int32(grid_dim.y)
    """
    |> String.trim_trailing()
  end

  def emit_gpu_moe_gemm_w8_helper do
    """
    @always_inline
    def _dfm_moe_gemm_w8_warp[
        XT: DType,
        ST: DType,
        OT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        ALIGNED: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        row: Int32,
        lane: Int32,
        n_out: Int32,
        k_in: Int32,
        k_words: Int32,
        k_pairs: Int32,
        num_groups: Int32,
        p0: Int32, p1: Int32, p2: Int32, p3: Int32, p4: Int32, p5: Int32, p6: Int32, p7: Int32,
        xr0: Int64, xr1: Int64, xr2: Int64, xr3: Int64, xr4: Int64, xr5: Int64, xr6: Int64, xr7: Int64,
    ):
        comptime PG_SHIFT = Int32(2) if GROUP_SIZE == 32 else (Int32(3) if GROUP_SIZE == 64 else Int32(4))
        comptime X_ALN = 16
        comptime SH8 = SIMD[DType.uint32, 4](0, 8, 16, 24)
        comptime M8 = SIMD[DType.uint32, 4](0xFF)

        var a0 = Float32(0.0)
        var a1 = Float32(0.0)
        var a2 = Float32(0.0)
        var a3 = Float32(0.0)
        var a4 = Float32(0.0)
        var a5 = Float32(0.0)
        var a6 = Float32(0.0)
        var a7 = Float32(0.0)

        var k_i = Int(k_in)
        var p_idx = lane
        while p_idx < k_pairs:
            var w_off = p_idx << Int32(1)
            var k_off = Int(p_idx << Int32(3))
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

            if xr0 >= Int64(0):
                var bx = Int(xr0) * k_i + k_off
                comptime if ALIGNED:
                    a0 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * wv).reduce_add()
                else:
                    a0 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * wv).reduce_add()
            if xr1 >= Int64(0):
                var bx = Int(xr1) * k_i + k_off
                comptime if ALIGNED:
                    a1 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * wv).reduce_add()
                else:
                    a1 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * wv).reduce_add()
            if xr2 >= Int64(0):
                var bx = Int(xr2) * k_i + k_off
                comptime if ALIGNED:
                    a2 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * wv).reduce_add()
                else:
                    a2 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * wv).reduce_add()
            if xr3 >= Int64(0):
                var bx = Int(xr3) * k_i + k_off
                comptime if ALIGNED:
                    a3 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * wv).reduce_add()
                else:
                    a3 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * wv).reduce_add()
            if xr4 >= Int64(0):
                var bx = Int(xr4) * k_i + k_off
                comptime if ALIGNED:
                    a4 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * wv).reduce_add()
                else:
                    a4 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * wv).reduce_add()
            if xr5 >= Int64(0):
                var bx = Int(xr5) * k_i + k_off
                comptime if ALIGNED:
                    a5 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * wv).reduce_add()
                else:
                    a5 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * wv).reduce_add()
            if xr6 >= Int64(0):
                var bx = Int(xr6) * k_i + k_off
                comptime if ALIGNED:
                    a6 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * wv).reduce_add()
                else:
                    a6 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * wv).reduce_add()
            if xr7 >= Int64(0):
                var bx = Int(xr7) * k_i + k_off
                comptime if ALIGNED:
                    a7 += (x_ptr.unsafe_load[width=8, alignment=X_ALN](bx).cast[DType.float32]() * wv).reduce_add()
                else:
                    a7 += (x_ptr.unsafe_load[width=8](bx).cast[DType.float32]() * wv).reduce_add()
            p_idx += Int32(WARP_SIZE)

        var t0 = warp_sum(a0)
        var t1 = warp_sum(a1)
        var t2 = warp_sum(a2)
        var t3 = warp_sum(a3)
        var t4 = warp_sum(a4)
        var t5 = warp_sum(a5)
        var t6 = warp_sum(a6)
        var t7 = warp_sum(a7)
        if lane == 0:
            var n_i = Int(n_out)
            var r_i = Int(row)
            if p0 >= Int32(0):
                out_ptr[unsafe_offset=Int(p0) * n_i + r_i] = Scalar[OT](t0) if xr0 >= Int64(0) else Scalar[OT](0.0)
            if p1 >= Int32(0):
                out_ptr[unsafe_offset=Int(p1) * n_i + r_i] = Scalar[OT](t1) if xr1 >= Int64(0) else Scalar[OT](0.0)
            if p2 >= Int32(0):
                out_ptr[unsafe_offset=Int(p2) * n_i + r_i] = Scalar[OT](t2) if xr2 >= Int64(0) else Scalar[OT](0.0)
            if p3 >= Int32(0):
                out_ptr[unsafe_offset=Int(p3) * n_i + r_i] = Scalar[OT](t3) if xr3 >= Int64(0) else Scalar[OT](0.0)
            if p4 >= Int32(0):
                out_ptr[unsafe_offset=Int(p4) * n_i + r_i] = Scalar[OT](t4) if xr4 >= Int64(0) else Scalar[OT](0.0)
            if p5 >= Int32(0):
                out_ptr[unsafe_offset=Int(p5) * n_i + r_i] = Scalar[OT](t5) if xr5 >= Int64(0) else Scalar[OT](0.0)
            if p6 >= Int32(0):
                out_ptr[unsafe_offset=Int(p6) * n_i + r_i] = Scalar[OT](t6) if xr6 >= Int64(0) else Scalar[OT](0.0)
            if p7 >= Int32(0):
                out_ptr[unsafe_offset=Int(p7) * n_i + r_i] = Scalar[OT](t7) if xr7 >= Int64(0) else Scalar[OT](0.0)

    def _dfm_gpu_moe_gemm_w8[
        XT: DType,
        ST: DType,
        OT: DType,
        LIT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        off_ptr: Pointer[Int32, MutAnyOrigin],
        sorted_pairs_ptr: Pointer[Int32, MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        pairs: Int32,
        e_total: Int32,
        n_out: Int32,
        k_in: Int32,
        m_lhs: Int64,
        t_dim: Int32,
        m_splits: Int32,
    ):
        comptime BLOCK = 128
        comptime NWARPS = BLOCK // WARP_SIZE
        comptime WARP_ITERS = 4 // NWARPS
        comptime G_SHIFT = Int32(5) if GROUP_SIZE == 32 else (Int32(6) if GROUP_SIZE == 64 else Int32(7))

        var tid = Int32(thread_idx.x)
        var lane = tid % Int32(WARP_SIZE)
        var warp_id = tid // Int32(WARP_SIZE)
        var n_tile = Int32(block_idx.x) // m_splits
        var m_split = Int32(block_idx.x) - n_tile * m_splits
        var k_words = k_in >> Int32(2)
        var k_pairs = k_words >> Int32(1)
        var num_groups = k_in >> G_SHIFT
        var w_exp_stride = Int(n_out) * Int(k_words)
        var s_exp_stride = Int(n_out) * Int(num_groups)
        var mode_flag = off_ptr[unsafe_offset=Int(e_total) + 2]

        var e_cur = Int32(block_idx.y)
        while e_cur <= e_total:
            if e_cur == e_total:
                if m_split == Int32(0) and lane == Int32(0):
                    var n_i = Int(n_out)
                    if mode_flag == Int32(0):
                        var s0 = Int(off_ptr[unsafe_offset=Int(e_total)])
                        var s1 = Int(off_ptr[unsafe_offset=Int(e_total) + 1])
                        for sl in range(s0, s1):
                            var pid = Int(sorted_pairs_ptr[unsafe_offset=sl])
                            comptime for w_iter in range(WARP_ITERS):
                                var row = n_tile * Int32(4) + warp_id + Int32(w_iter * NWARPS)
                                if row < n_out:
                                    out_ptr[unsafe_offset=pid * n_i + Int(row)] = Scalar[OT](0.0)
                    else:
                        var neg_end = Int(off_ptr[unsafe_offset=0])
                        for sl in range(0, neg_end):
                            comptime for w_iter in range(WARP_ITERS):
                                var row = n_tile * Int32(4) + warp_id + Int32(w_iter * NWARPS)
                                if row < n_out:
                                    out_ptr[unsafe_offset=sl * n_i + Int(row)] = Scalar[OT](0.0)
                        var hi_start = Int(off_ptr[unsafe_offset=Int(e_total)])
                        for sl in range(hi_start, Int(pairs)):
                            comptime for w_iter in range(WARP_ITERS):
                                var row = n_tile * Int32(4) + warp_id + Int32(w_iter * NWARPS)
                                if row < n_out:
                                    out_ptr[unsafe_offset=sl * n_i + Int(row)] = Scalar[OT](0.0)
            else:
                var start = off_ptr[unsafe_offset=Int(e_cur)]
                var end = off_ptr[unsafe_offset=Int(e_cur) + 1]
                var count = end - start
                if count > Int32(0):
                    var w_exp_ptr = w_ptr.unsafe_offset(Int(e_cur) * w_exp_stride)
                    var s_exp_ptr = s_ptr.unsafe_offset(Int(e_cur) * s_exp_stride)
                    var b_exp_ptr = b_ptr.unsafe_offset(Int(e_cur) * s_exp_stride)
                    var aln = ((Int(x_ptr) & 15) == 0) and ((Int(w_exp_ptr) & 7) == 0) and ((Int(k_words) & 1) == 0) and ((Int(k_in) & 7) == 0)
                    var m_off = m_split * Int32(8)
                    while m_off < count:
                        var p0 = Int32(-1)
                        var p1 = Int32(-1)
                        var p2 = Int32(-1)
                        var p3 = Int32(-1)
                        var p4 = Int32(-1)
                        var p5 = Int32(-1)
                        var p6 = Int32(-1)
                        var p7 = Int32(-1)
                        var xr0 = Int64(-1)
                        var xr1 = Int64(-1)
                        var xr2 = Int64(-1)
                        var xr3 = Int64(-1)
                        var xr4 = Int64(-1)
                        var xr5 = Int64(-1)
                        var xr6 = Int64(-1)
                        var xr7 = Int64(-1)
                        if m_off < count:
                            p0 = (start + m_off) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off)]
                            xr0 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p0, t_dim, m_lhs)
                        if m_off + Int32(1) < count:
                            p1 = (start + m_off + Int32(1)) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off + Int32(1))]
                            xr1 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p1, t_dim, m_lhs)
                        if m_off + Int32(2) < count:
                            p2 = (start + m_off + Int32(2)) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off + Int32(2))]
                            xr2 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p2, t_dim, m_lhs)
                        if m_off + Int32(3) < count:
                            p3 = (start + m_off + Int32(3)) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off + Int32(3))]
                            xr3 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p3, t_dim, m_lhs)
                        if m_off + Int32(4) < count:
                            p4 = (start + m_off + Int32(4)) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off + Int32(4))]
                            xr4 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p4, t_dim, m_lhs)
                        if m_off + Int32(5) < count:
                            p5 = (start + m_off + Int32(5)) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off + Int32(5))]
                            xr5 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p5, t_dim, m_lhs)
                        if m_off + Int32(6) < count:
                            p6 = (start + m_off + Int32(6)) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off + Int32(6))]
                            xr6 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p6, t_dim, m_lhs)
                        if m_off + Int32(7) < count:
                            p7 = (start + m_off + Int32(7)) if mode_flag == Int32(1) else sorted_pairs_ptr[unsafe_offset=Int(start + m_off + Int32(7))]
                            xr7 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p7, t_dim, m_lhs)

                        comptime if #{arch_is_apple_expr()}:
                            comptime for w_iter in range(WARP_ITERS):
                                var row = n_tile * Int32(4) + warp_id + Int32(w_iter * NWARPS)
                                if row < n_out:
                                    _dfm_moe_gemm_w8_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, False](
                                        x_ptr, w_exp_ptr, s_exp_ptr, b_exp_ptr, out_ptr, row, lane, n_out, k_in, k_words, k_pairs, num_groups,
                                        p0, p1, p2, p3, p4, p5, p6, p7, xr0, xr1, xr2, xr3, xr4, xr5, xr6, xr7
                                    )
                        else:
                            if aln:
                                comptime for w_iter in range(WARP_ITERS):
                                    var row = n_tile * Int32(4) + warp_id + Int32(w_iter * NWARPS)
                                    if row < n_out:
                                        _dfm_moe_gemm_w8_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, True](
                                            x_ptr, w_exp_ptr, s_exp_ptr, b_exp_ptr, out_ptr, row, lane, n_out, k_in, k_words, k_pairs, num_groups,
                                            p0, p1, p2, p3, p4, p5, p6, p7, xr0, xr1, xr2, xr3, xr4, xr5, xr6, xr7
                                        )
                            else:
                                comptime for w_iter in range(WARP_ITERS):
                                    var row = n_tile * Int32(4) + warp_id + Int32(w_iter * NWARPS)
                                    if row < n_out:
                                        _dfm_moe_gemm_w8_warp[XT, ST, OT, GROUP_SIZE, HAS_BIAS, False](
                                            x_ptr, w_exp_ptr, s_exp_ptr, b_exp_ptr, out_ptr, row, lane, n_out, k_in, k_words, k_pairs, num_groups,
                                            p0, p1, p2, p3, p4, p5, p6, p7, xr0, xr1, xr2, xr3, xr4, xr5, xr6, xr7
                                        )
                        m_off += m_splits * Int32(8)
            e_cur += Int32(grid_dim.y)
    """
    |> String.trim_trailing()
  end

  def emit_gpu_moe_m5_store_helper do
    """
    @always_inline
    def _dfm_moe_m5_store_sub[DT: DType, N_ALIGNED: Bool](
        out_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        n_i: Int,
        cb: Int,
        p0: Int,
        p1: Int,
        c_base: Int,
        frag: SIMD[DType.float32, 8],
    ):
        var col = c_base + cb
        if p0 >= 0:
            var off = p0 * n_i + col
            var v = frag.slice[4, offset=0]()
            comptime if N_ALIGNED:
                out_ptr.unsafe_store[width=4](off, v.cast[DT]())
            else:
                if (off & 3) == 0 and col + 3 < n_i:
                    out_ptr.unsafe_store[width=4](off, v.cast[DT]())
                else:
                    for j in range(4):
                        if col + j < n_i:
                            out_ptr[unsafe_offset=off + j] = Scalar[DT](v[j])
        if p1 >= 0:
            var off = p1 * n_i + col
            var v = frag.slice[4, offset=4]()
            comptime if N_ALIGNED:
                out_ptr.unsafe_store[width=4](off, v.cast[DT]())
            else:
                if (off & 3) == 0 and col + 3 < n_i:
                    out_ptr.unsafe_store[width=4](off, v.cast[DT]())
                else:
                    for j in range(4):
                        if col + j < n_i:
                            out_ptr[unsafe_offset=off + j] = Scalar[DT](v[j])

    @no_inline
    def _dfm_moe_w4_overflow_fallback[
        DT: DType,
        ST: DType,
        LIT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
        N_ALIGNED: Bool,
    ](
        x_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        sorted_pairs_ptr: Pointer[Int32, MutAnyOrigin],
        out_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        e_cur: Int,
        start: Int,
        count: Int,
        n_blk: Int,
        n_i: Int,
        k_i: Int,
        m_lhs: Int64,
        t_dim: Int32,
    ):
        comptime WORDS_PER_GROUP = GROUP_SIZE // 8
        var tid = Int(thread_idx.x)
        var col = n_blk + (tid & 63)
        if not N_ALIGNED and col >= n_i:
            return
        var k_words = k_i >> 3
        var num_groups = k_i // GROUP_SIZE
        var w_row = e_cur * n_i + col
        var r = tid >> 6
        while r < count:
            var pid = Int(sorted_pairs_ptr[unsafe_offset=start + r])
            var xr = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, Int32(pid), t_dim, m_lhs)
            if xr < Int64(0):
                out_ptr[unsafe_offset=pid * n_i + col] = Scalar[DT](0.0)
                r += 2
                continue
            var x_row_off = Int(xr) * k_i
            var acc = Float32(0.0)
            for gg in range(num_groups):
                var go = w_row * num_groups + gg
                var sg = Float32(s_ptr[unsafe_offset=go])
                var bg = Float32(b_ptr[unsafe_offset=go]) if HAS_BIAS else Float32(0.0)
                var big_sb = abs(sg) > Float32(1.0e36) or abs(bg) > Float32(1.0e36)
                var sg_s = sg * Float32(0.0625)
                var bg_s = bg * Float32(0.0625)
                var w_base = w_row * k_words + gg * WORDS_PER_GROUP
                var x_gbase = x_row_off + gg * GROUP_SIZE
                for wi in range(WORDS_PER_GROUP):
                    var word = w_ptr[unsafe_offset=w_base + wi]
                    comptime for ni in range(8):
                        var qv = Float32((word >> UInt32(ni * 4)) & UInt32(0xF))
                        var xv = Float32(x_ptr[unsafe_offset=x_gbase + wi * 8 + ni])
                        comptime if HAS_BIAS:
                            if big_sb:
                                var wf_s = qv * sg_s + bg_s
                                acc += (xv * wf_s) * Float32(16.0)
                            else:
                                acc += xv * (qv * sg + bg)
                        else:
                            var qc = qv - Float32(8.0)
                            if big_sb:
                                var wf_s = qc * sg_s
                                acc += (xv * wf_s) * Float32(16.0)
                            else:
                                acc += xv * (qc * sg)
            out_ptr[unsafe_offset=pid * n_i + col] = Scalar[DT](acc)
            r += 2
    """
    |> String.trim_trailing()
  end

  def emit_gpu_moe_gemm_w4_apple_m5_helper do
    """
    def _dfm_gpu_moe_gemm_w4_apple_m5[
        DT: DType,
        ST: DType,
        LIT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
        N_ALIGNED: Bool,
    ](
        x_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        tile_sched_ptr: Pointer[Int32, MutAnyOrigin],
        sorted_pairs_ptr: Pointer[Int32, MutAnyOrigin],
        out_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        n_out: Int32,
        k_in: Int32,
        m_lhs: Int64,
        t_dim: Int32,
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

        var n_blk = Int(block_idx.x) * 64
        var n_i = Int(n_out)
        comptime if not N_ALIGNED:
            if n_blk >= n_i:
                return

        var t_id = Int(block_idx.y)
        var num_tiles = Int(tile_sched_ptr[unsafe_offset=0])
        if t_id >= num_tiles:
            return

        var t_base = t_id * 3 + 1
        var e_cur = Int(tile_sched_ptr[unsafe_offset=t_base])
        var start = Int(tile_sched_ptr[unsafe_offset=t_base + 1])
        var count = Int(tile_sched_ptr[unsafe_offset=t_base + 2])
        var tid = Int(thread_idx.x)

        if e_cur < 0:
            if tid < 64:
                var col = n_blk + tid
                comptime if N_ALIGNED:
                    for r in range(count):
                        var pid = Int(sorted_pairs_ptr[unsafe_offset=start + r])
                        out_ptr[unsafe_offset=pid * n_i + col] = Scalar[DT](0.0)
                else:
                    if col < n_i:
                        for r in range(count):
                            var pid = Int(sorted_pairs_ptr[unsafe_offset=start + r])
                            out_ptr[unsafe_offset=pid * n_i + col] = Scalar[DT](0.0)
            return

        var b_smem = stack_allocation[
            64 * STRIDE, DT, address_space=AddressSpace.shared
        ]()
        var ovf_flag = stack_allocation[1, Int32, address_space=AddressSpace.shared]()
        comptime if DT == DType.float16:
            if tid == 0:
                ovf_flag[unsafe_offset=0] = Int32(0)
            barrier()

        var wid = tid >> 5
        var lid = Int(lane_id())
        var rb = ((lid & 7) >> 1) + ((lid & 16) >> 2)
        var cb = ((lid & 1) << 2) + (lid & 8)

        var k_i = Int(k_in)
        var k_words = k_i >> 3
        var num_groups = k_i // GROUP_SIZE

        var m_base = wid * 16
        var mr0 = m_base + rb
        var mr1 = mr0 + 8
        var xb0 = -1
        var xb1 = -1
        if mr0 < count:
            var p0_init = Int32(sorted_pairs_ptr[unsafe_offset=start + mr0])
            var xr0 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p0_init, t_dim, m_lhs)
            xb0 = Int(xr0) * k_i + cb
        if mr1 < count:
            var p1_init = Int32(sorted_pairs_ptr[unsafe_offset=start + mr1])
            var xr1 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p1_init, t_dim, m_lhs)
            xb1 = Int(xr1) * k_i + cb

        var warp_full = m_base + 16 <= count
        var warp_active = m_base < count

        var dn_loc = tid >> 1
        var dwp = tid & 1
        var dn_glob = n_blk + dn_loc
        var dn_row = e_cur * n_i + dn_glob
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

        var c0 = SIMD[DType.float32, 8](0.0)
        var c1 = SIMD[DType.float32, 8](0.0)
        var c2 = SIMD[DType.float32, 8](0.0)
        var c3 = SIMD[DType.float32, 8](0.0)
        var local_ovf = False

        var g = 0
        while g < num_groups:
            var s = Float32(0.0)
            var b = Float32(0.0)
            comptime if N_ALIGNED:
                var go = dn_row * num_groups + g
                s = Float32(s_ptr[unsafe_offset=go])
                comptime if HAS_BIAS:
                    b = Float32(b_ptr[unsafe_offset=go])
                else:
                    b = Float32(-8.0) * s
            else:
                if dn_glob < n_i:
                    var go = dn_row * num_groups + g
                    s = Float32(s_ptr[unsafe_offset=go])
                    comptime if HAS_BIAS:
                        b = Float32(b_ptr[unsafe_offset=go])
                    else:
                        b = Float32(-8.0) * s
            comptime if DT == DType.float16:
                if abs(b) > Float32(65504.0) or abs(Float32(15.0) * s + b) > Float32(65504.0):
                    local_ovf = True

            comptime for sb in range(SUB_GROUPS):
                var wg = g * WORDS_PER_GROUP + sb * 8
                comptime if GROUP_SIZE == 32:
                    comptime if N_ALIGNED:
                        var w2 = w_ptr.unsafe_load[width=2](dn_row * k_words + wg + d_word_off)
                        comptime for wi in range(2):
                            var d0 = (((SIMD[DType.uint32, 4](w2[wi]) >> SH0) & M4).cast[DType.float32]() * s + b).cast[DT]()
                            var d1 = (((SIMD[DType.uint32, 4](w2[wi]) >> SH1) & M4).cast[DType.float32]() * s + b).cast[DT]()
                            b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 0, d0)
                            b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 4, d1)
                    else:
                        if dn_glob < n_i:
                            var w2 = w_ptr.unsafe_load[width=2](dn_row * k_words + wg + d_word_off)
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
                    comptime if N_ALIGNED:
                        var w4 = w_ptr.unsafe_load[width=4](dn_row * k_words + wg + d_word_off)
                        comptime for wi in range(4):
                            var d0 = (((SIMD[DType.uint32, 4](w4[wi]) >> SH0) & M4).cast[DType.float32]() * s + b).cast[DT]()
                            var d1 = (((SIMD[DType.uint32, 4](w4[wi]) >> SH1) & M4).cast[DType.float32]() * s + b).cast[DT]()
                            b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 0, d0)
                            b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 4, d1)
                    else:
                        if dn_glob < n_i:
                            var w4 = w_ptr.unsafe_load[width=4](dn_row * k_words + wg + d_word_off)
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
                if warp_full:
                    comptime for ks in range(STEPS_PER_SUB):
                        var k = k_sub + ks * 16
                        var ko = ks * 16
                        var af = x_ptr.unsafe_load[width=4](xb0 + k).join(
                                 x_ptr.unsafe_load[width=4](xb1 + k))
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
                elif warp_active:
                    comptime for ks in range(STEPS_PER_SUB):
                        var k = k_sub + ks * 16
                        var ko = ks * 16
                        var al0 = x_ptr.unsafe_load[width=4](xb0 + k) if xb0 >= 0 else SIMD[DT, 4](0.0)
                        var al1 = x_ptr.unsafe_load[width=4](xb1 + k) if xb1 >= 0 else SIMD[DT, 4](0.0)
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

        comptime if DT == DType.float16:
            if local_ovf:
                _ = Atomic.fetch_add(ovf_flag, Int32(1))
            barrier()
            if ovf_flag[unsafe_offset=0] != Int32(0):
                _dfm_moe_w4_overflow_fallback[DT, ST, LIT, GROUP_SIZE, HAS_BIAS, HAS_LHS_IDX, X_DIV_ONE, N_ALIGNED](
                    x_ptr, w_ptr, s_ptr, b_ptr, lhs_idx_ptr, sorted_pairs_ptr, out_ptr,
                    e_cur, start, count, n_blk, n_i, k_i, m_lhs, t_dim
                )
                return

        if warp_active:
            var st_s = Int(tile_sched_ptr[unsafe_offset=t_id * 3 + 2])
            var st_c = Int(tile_sched_ptr[unsafe_offset=t_id * 3 + 3])
            var p0 = Int(sorted_pairs_ptr[unsafe_offset=st_s + mr0]) if mr0 < st_c else -1
            var p1 = Int(sorted_pairs_ptr[unsafe_offset=st_s + mr1]) if mr1 < st_c else -1
            _dfm_moe_m5_store_sub[DT, N_ALIGNED](out_ptr, n_i, cb, p0, p1, n_blk, c0)
            _dfm_moe_m5_store_sub[DT, N_ALIGNED](out_ptr, n_i, cb, p0, p1, n_blk + 16, c1)
            _dfm_moe_m5_store_sub[DT, N_ALIGNED](out_ptr, n_i, cb, p0, p1, n_blk + 32, c2)
            _dfm_moe_m5_store_sub[DT, N_ALIGNED](out_ptr, n_i, cb, p0, p1, n_blk + 48, c3)
    """
    |> String.trim_trailing()
  end

  def emit_gpu_moe_gemm_w4_apple_m5_bm32_helper do
    """
    def _dfm_gpu_moe_gemm_w4_apple_m5_bm32[
        DT: DType,
        ST: DType,
        LIT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
        N_ALIGNED: Bool,
    ](
        x_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        tile_sched_ptr: Pointer[Int32, MutAnyOrigin],
        sorted_pairs_ptr: Pointer[Int32, MutAnyOrigin],
        out_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        n_out: Int32,
        k_in: Int32,
        m_lhs: Int64,
        t_dim: Int32,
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

        var n_blk = Int(block_idx.x) * 64
        var n_i = Int(n_out)
        comptime if not N_ALIGNED:
            if n_blk >= n_i:
                return

        var t_id = Int(block_idx.y)
        var num_tiles = Int(tile_sched_ptr[unsafe_offset=0])
        if t_id >= num_tiles:
            return

        var t_base = t_id * 3 + 1
        var e_cur = Int(tile_sched_ptr[unsafe_offset=t_base])
        var start = Int(tile_sched_ptr[unsafe_offset=t_base + 1])
        var count = Int(tile_sched_ptr[unsafe_offset=t_base + 2])
        var tid = Int(thread_idx.x)

        if e_cur < 0:
            if tid < 64:
                var col = n_blk + tid
                comptime if N_ALIGNED:
                    for r in range(count):
                        var pid = Int(sorted_pairs_ptr[unsafe_offset=start + r])
                        out_ptr[unsafe_offset=pid * n_i + col] = Scalar[DT](0.0)
                else:
                    if col < n_i:
                        for r in range(count):
                            var pid = Int(sorted_pairs_ptr[unsafe_offset=start + r])
                            out_ptr[unsafe_offset=pid * n_i + col] = Scalar[DT](0.0)
            return

        var b_smem = stack_allocation[
            64 * STRIDE, DT, address_space=AddressSpace.shared
        ]()
        var ovf_flag = stack_allocation[1, Int32, address_space=AddressSpace.shared]()
        comptime if DT == DType.float16:
            if tid == 0:
                ovf_flag[unsafe_offset=0] = Int32(0)
            barrier()

        var wid = tid >> 5
        var wm = wid >> 1
        var wn = wid & 1
        var lid = Int(lane_id())
        var rb = ((lid & 7) >> 1) + ((lid & 16) >> 2)
        var cb = ((lid & 1) << 2) + (lid & 8)

        var k_i = Int(k_in)
        var k_words = k_i >> 3
        var num_groups = k_i // GROUP_SIZE

        var m_base = wm * 16
        var n_sub = wn * 32
        var mr0 = m_base + rb
        var mr1 = mr0 + 8
        var xb0 = -1
        var xb1 = -1
        if mr0 < count:
            var p0_init = Int32(sorted_pairs_ptr[unsafe_offset=start + mr0])
            var xr0 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p0_init, t_dim, m_lhs)
            xb0 = Int(xr0) * k_i + cb
        if mr1 < count:
            var p1_init = Int32(sorted_pairs_ptr[unsafe_offset=start + mr1])
            var xr1 = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, p1_init, t_dim, m_lhs)
            xb1 = Int(xr1) * k_i + cb

        var warp_full = m_base + 16 <= count
        var warp_active = m_base < count

        var dn_loc = tid >> 1
        var dwp = tid & 1
        var dn_glob = n_blk + dn_loc
        var dn_row = e_cur * n_i + dn_glob
        var dsm_base = dn_loc * STRIDE + dwp * HALF_BK
        var d_word_off = dwp * HALF_WORDS

        var sn0 = (n_sub + rb) * STRIDE + cb
        var sn1 = (n_sub + rb + 8) * STRIDE + cb
        var sn2 = (n_sub + rb + 16) * STRIDE + cb
        var sn3 = (n_sub + rb + 24) * STRIDE + cb

        var c0 = SIMD[DType.float32, 8](0.0)
        var c1 = SIMD[DType.float32, 8](0.0)
        var local_ovf = False

        var g = 0
        while g < num_groups:
            var s = Float32(0.0)
            var b = Float32(0.0)
            comptime if N_ALIGNED:
                var go = dn_row * num_groups + g
                s = Float32(s_ptr[unsafe_offset=go])
                comptime if HAS_BIAS:
                    b = Float32(b_ptr[unsafe_offset=go])
                else:
                    b = Float32(-8.0) * s
            else:
                if dn_glob < n_i:
                    var go = dn_row * num_groups + g
                    s = Float32(s_ptr[unsafe_offset=go])
                    comptime if HAS_BIAS:
                        b = Float32(b_ptr[unsafe_offset=go])
                    else:
                        b = Float32(-8.0) * s
            comptime if DT == DType.float16:
                if abs(b) > Float32(65504.0) or abs(Float32(15.0) * s + b) > Float32(65504.0):
                    local_ovf = True

            comptime for sb in range(SUB_GROUPS):
                var wg = g * WORDS_PER_GROUP + sb * 8
                comptime if GROUP_SIZE == 32:
                    comptime if N_ALIGNED:
                        var w2 = w_ptr.unsafe_load[width=2](dn_row * k_words + wg + d_word_off)
                        comptime for wi in range(2):
                            var d0 = (((SIMD[DType.uint32, 4](w2[wi]) >> SH0) & M4).cast[DType.float32]() * s + b).cast[DT]()
                            var d1 = (((SIMD[DType.uint32, 4](w2[wi]) >> SH1) & M4).cast[DType.float32]() * s + b).cast[DT]()
                            b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 0, d0)
                            b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 4, d1)
                    else:
                        if dn_glob < n_i:
                            var w2 = w_ptr.unsafe_load[width=2](dn_row * k_words + wg + d_word_off)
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
                    comptime if N_ALIGNED:
                        var w4 = w_ptr.unsafe_load[width=4](dn_row * k_words + wg + d_word_off)
                        comptime for wi in range(4):
                            var d0 = (((SIMD[DType.uint32, 4](w4[wi]) >> SH0) & M4).cast[DType.float32]() * s + b).cast[DT]()
                            var d1 = (((SIMD[DType.uint32, 4](w4[wi]) >> SH1) & M4).cast[DType.float32]() * s + b).cast[DT]()
                            b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 0, d0)
                            b_smem.unsafe_store[width=4](dsm_base + wi * 8 + 4, d1)
                    else:
                        if dn_glob < n_i:
                            var w4 = w_ptr.unsafe_load[width=4](dn_row * k_words + wg + d_word_off)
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
                if warp_full:
                    comptime for ks in range(STEPS_PER_SUB):
                        var k = k_sub + ks * 16
                        var ko = ks * 16
                        var af = x_ptr.unsafe_load[width=4](xb0 + k).join(
                                 x_ptr.unsafe_load[width=4](xb1 + k))
                        var bf0 = b_smem.unsafe_load[width=4](sn0 + ko).join(
                                  b_smem.unsafe_load[width=4](sn1 + ko))
                        var bf1 = b_smem.unsafe_load[width=4](sn2 + ko).join(
                                  b_smem.unsafe_load[width=4](sn3 + ko))
                        _mma_apple_transposable(c0, af, bf0, c0, False, True)
                        _mma_apple_transposable(c1, af, bf1, c1, False, True)
                elif warp_active:
                    comptime for ks in range(STEPS_PER_SUB):
                        var k = k_sub + ks * 16
                        var ko = ks * 16
                        var al0 = x_ptr.unsafe_load[width=4](xb0 + k) if xb0 >= 0 else SIMD[DT, 4](0.0)
                        var al1 = x_ptr.unsafe_load[width=4](xb1 + k) if xb1 >= 0 else SIMD[DT, 4](0.0)
                        var af = al0.join(al1)
                        var bf0 = b_smem.unsafe_load[width=4](sn0 + ko).join(
                                  b_smem.unsafe_load[width=4](sn1 + ko))
                        var bf1 = b_smem.unsafe_load[width=4](sn2 + ko).join(
                                  b_smem.unsafe_load[width=4](sn3 + ko))
                        _mma_apple_transposable(c0, af, bf0, c0, False, True)
                        _mma_apple_transposable(c1, af, bf1, c1, False, True)
                barrier()
            g += 1

        comptime if DT == DType.float16:
            if local_ovf:
                _ = Atomic.fetch_add(ovf_flag, Int32(1))
            barrier()
            if ovf_flag[unsafe_offset=0] != Int32(0):
                _dfm_moe_w4_overflow_fallback[DT, ST, LIT, GROUP_SIZE, HAS_BIAS, HAS_LHS_IDX, X_DIV_ONE, N_ALIGNED](
                    x_ptr, w_ptr, s_ptr, b_ptr, lhs_idx_ptr, sorted_pairs_ptr, out_ptr,
                    e_cur, start, count, n_blk, n_i, k_i, m_lhs, t_dim
                )
                return

        if warp_active:
            var st_s = Int(tile_sched_ptr[unsafe_offset=t_id * 3 + 2])
            var st_c = Int(tile_sched_ptr[unsafe_offset=t_id * 3 + 3])
            var p0 = Int(sorted_pairs_ptr[unsafe_offset=st_s + mr0]) if mr0 < st_c else -1
            var p1 = Int(sorted_pairs_ptr[unsafe_offset=st_s + mr1]) if mr1 < st_c else -1
            _dfm_moe_m5_store_sub[DT, N_ALIGNED](out_ptr, n_i, cb, p0, p1, n_blk + n_sub, c0)
            _dfm_moe_m5_store_sub[DT, N_ALIGNED](out_ptr, n_i, cb, p0, p1, n_blk + n_sub + 16, c1)
    """
    |> String.trim_trailing()
  end

  def emit_gpu_moe_gemm_w4_cuda_mma_helper do
    """
    def _dfm_gpu_moe_gemm_w4_cuda_mma[
        DT: DType,
        ST: DType,
        LIT: DType,
        GROUP_SIZE: Int,
        HAS_BIAS: Bool,
        HAS_LHS_IDX: Bool,
        X_DIV_ONE: Bool,
        BM: Int,
        BK: Int,
        STAGES: Int,
    ](
        x_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        w_ptr: Pointer[UInt32, MutAnyOrigin],
        s_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        b_ptr: Pointer[Scalar[ST], MutAnyOrigin],
        lhs_idx_ptr: Pointer[Scalar[LIT], MutAnyOrigin],
        tile_sched_ptr: Pointer[Int32, MutAnyOrigin],
        sorted_pairs_ptr: Pointer[Int32, MutAnyOrigin],
        out_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        n_out: Int32,
        k_in: Int32,
        m_lhs: Int64,
        t_dim: Int32,
    ):
        comptime BN = 64
        comptime NTHREADS = 128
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
        comptime A_ITERS = (A_TOTAL_VECS + NTHREADS - 1) // NTHREADS
        comptime W_VECS_PER_ROW = BK_WORDS // 4
        comptime W_TOTAL_VECS = BN * W_VECS_PER_ROW
        comptime G_SHIFT = 5 if GROUP_SIZE == 32 else (6 if GROUP_SIZE == 64 else 7)

        var n_blk = Int(block_idx.x) * BN
        var n_i = Int(n_out)
        if n_blk >= n_i:
            return
        var num_tiles = Int(tile_sched_ptr[unsafe_offset=0])
        var t_id = Int(block_idx.y)
        var t_stride = Int(grid_dim.y)
        if t_id >= num_tiles:
            return

        var tid = Int(thread_idx.x)
        var k_i = Int(k_in)
        var k_words = k_i >> 3
        var num_groups = k_i >> G_SHIFT
        var num_k_tiles = k_i // BK

        var a_smem = stack_allocation[STAGES * A_STAGE_ELEMS, Scalar[DT], alignment=16, address_space=AddressSpace.shared]()
        var w_smem = stack_allocation[STAGES * W_STAGE_ELEMS, UInt32, alignment=16, address_space=AddressSpace.shared]()
        var xr_smem = stack_allocation[BM, Int64, address_space=AddressSpace.shared]()
        var pid_smem = stack_allocation[BM, Int32, address_space=AddressSpace.shared]()
        var ovf_flag = stack_allocation[1, Int32, address_space=AddressSpace.shared]()

        var wid = tid >> 5
        var lid = Int(lane_id())
        var g = lid >> 2
        var t = lid & 3
        var sh = UInt32(t << 3)
        var ldm_row = lid & 15
        var ldm_col = (lid >> 4) * 8

        var wn_local = wid * 16 + g
        var wn_glob = n_blk + wn_local
        var ldm_warp_off = ldm_row * STRIDE_A + ldm_col
        var w_warp_off = wn_local * STRIDE_W

        var x_g = Pointer[Scalar[DT], MutAnyOrigin, address_space=AddressSpace.global](unsafe_from_address=Int(x_ptr))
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

        var out_aln4 = ((Int(out_ptr) & 3) == 0) and ((n_i & 1) == 0)

        while t_id < num_tiles:
            var t_base = t_id * 3 + 1
            var e_cur = Int(tile_sched_ptr[unsafe_offset=t_base])
            var start = Int(tile_sched_ptr[unsafe_offset=t_base + 1])
            var count = Int(tile_sched_ptr[unsafe_offset=t_base + 2])

            if e_cur < 0:
                if tid < BN:
                    var col = n_blk + tid
                    if col < n_i:
                        for r in range(count):
                            var pid = Int(sorted_pairs_ptr[unsafe_offset=start + r])
                            out_ptr[unsafe_offset=pid * n_i + col] = Scalar[DT](0.0)
                t_id += t_stride
                continue

            var w_exp_off = e_cur * n_i * k_words
            var s_exp_off = e_cur * n_i * num_groups
            var w_exp_ptr = w_ptr.unsafe_offset(w_exp_off)

            var aln16 = ((Int(x_ptr) & 15) == 0) and ((Int(w_exp_ptr) & 15) == 0)
            if not aln16:
                _dfm_moe_w4_overflow_fallback[DT, ST, LIT, GROUP_SIZE, HAS_BIAS, HAS_LHS_IDX, X_DIV_ONE, False](
                    x_ptr, w_ptr, s_ptr, b_ptr, lhs_idx_ptr, sorted_pairs_ptr, out_ptr,
                    e_cur, start, count, n_blk, n_i, k_i, m_lhs, t_dim
                )
                t_id += t_stride
                continue

            if tid < BM:
                if tid < count:
                    var pid = sorted_pairs_ptr[unsafe_offset=start + tid]
                    pid_smem[unsafe_offset=tid] = pid
                    xr_smem[unsafe_offset=tid] = _dfm_moe_x_row[LIT, HAS_LHS_IDX, X_DIV_ONE](lhs_idx_ptr, pid, t_dim, m_lhs)
                else:
                    pid_smem[unsafe_offset=tid] = Int32(-1)
                    xr_smem[unsafe_offset=tid] = Int64(-1)
            if tid == 0:
                ovf_flag[unsafe_offset=0] = Int32(0)
            barrier()

            if count < BM or HAS_LHS_IDX:
                comptime for stg in range(STAGES):
                    var a_off = stg * A_STAGE_ELEMS
                    comptime for it in range(0, A_TOTAL_VECS, NTHREADS):
                        var v_idx = it + tid
                        if v_idx < A_TOTAL_VECS:
                            var r = v_idx // A_VECS_PER_ROW
                            if xr_smem[unsafe_offset=r] < Int64(0):
                                var c = (v_idx - r * A_VECS_PER_ROW) * 8
                                a_smem.unsafe_store[width=8, alignment=16](a_off + r * STRIDE_A + c, SIMD[DT, 8](0.0))
                barrier()

            var xr_reg = StaticTuple[Int, A_ITERS](-1)
            comptime for ii in range(A_ITERS):
                var v_idx = ii * NTHREADS + tid
                if v_idx < A_TOTAL_VECS:
                    var r = v_idx // A_VECS_PER_ROW
                    var xr = Int(xr_smem[unsafe_offset=r])
                    xr_reg[ii] = xr * k_i if xr >= 0 else -1

            var acc = StaticTuple[SIMD[DType.float32, 4], MT * NT](SIMD[DType.float32, 4](0.0))
            var sc_cur = StaticTuple[SIMD[DT, 2], NT](SIMD[DT, 2](0.0))
            var bi_cur = StaticTuple[SIMD[DT, 2], NT](SIMD[DT, 2](0.0))
            var prev_g = -1
            var local_ovf = False

            var w_g = Pointer[UInt32, MutAnyOrigin, address_space=AddressSpace.global](unsafe_from_address=Int(w_exp_ptr))

            comptime for s_i in range(STAGES - 1):
                if s_i < num_k_tiles:
                    var k0 = s_i * BK
                    var kw0 = k0 >> 3
                    var a_off = s_i * A_STAGE_ELEMS
                    var w_off = s_i * W_STAGE_ELEMS
                    comptime for ii in range(A_ITERS):
                        var v_idx = ii * NTHREADS + tid
                        if v_idx < A_TOTAL_VECS:
                            var xo = xr_reg[ii]
                            if xo >= 0:
                                var r = v_idx // A_VECS_PER_ROW
                                var c = (v_idx - r * A_VECS_PER_ROW) * 8
                                async_copy[16](x_g.unsafe_offset(xo + k0 + c), a_smem.unsafe_offset(a_off + r * STRIDE_A + c))
                    comptime for it in range(0, W_TOTAL_VECS, NTHREADS):
                        var v_idx = it + tid
                        if v_idx < W_TOTAL_VECS:
                            var r = v_idx // W_VECS_PER_ROW
                            var gn = n_blk + r
                            if gn < n_i:
                                var c = (v_idx - r * W_VECS_PER_ROW) * 4
                                async_copy[16](w_g.unsafe_offset(gn * k_words + kw0 + c), w_smem.unsafe_offset(w_off + r * STRIDE_W + c))
                async_copy_commit_group()

            for kt in range(num_k_tiles):
                comptime if STAGES >= 3:
                    async_copy_wait_group(Int32(STAGES - 2))
                    barrier()
                    var fetch_kt = kt + (STAGES - 1)
                    if fetch_kt < num_k_tiles:
                        var k0 = fetch_kt * BK
                        var kw0 = k0 >> 3
                        var stg = fetch_kt % STAGES
                        var a_off = stg * A_STAGE_ELEMS
                        var w_off = stg * W_STAGE_ELEMS
                        comptime for ii in range(A_ITERS):
                            var v_idx = ii * NTHREADS + tid
                            if v_idx < A_TOTAL_VECS:
                                var xo = xr_reg[ii]
                                if xo >= 0:
                                    var r = v_idx // A_VECS_PER_ROW
                                    var c = (v_idx - r * A_VECS_PER_ROW) * 8
                                    async_copy[16](x_g.unsafe_offset(xo + k0 + c), a_smem.unsafe_offset(a_off + r * STRIDE_A + c))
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
                    var fetch_kt = kt + 1
                    if fetch_kt < num_k_tiles:
                        var k0 = fetch_kt * BK
                        var kw0 = k0 >> 3
                        var stg = fetch_kt & 1
                        var a_off = stg * A_STAGE_ELEMS
                        var w_off = stg * W_STAGE_ELEMS
                        comptime for ii in range(A_ITERS):
                            var v_idx = ii * NTHREADS + tid
                            if v_idx < A_TOTAL_VECS:
                                var xo = xr_reg[ii]
                                if xo >= 0:
                                    var r = v_idx // A_VECS_PER_ROW
                                    var c = (v_idx - r * A_VECS_PER_ROW) * 8
                                    async_copy[16](x_g.unsafe_offset(xo + k0 + c), a_smem.unsafe_offset(a_off + r * STRIDE_A + c))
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

                var cur_stg = kt % STAGES
                var a_off = cur_stg * A_STAGE_ELEMS
                var w_off = cur_stg * W_STAGE_ELEMS

                comptime for ks in range(K_STEPS):
                    var ko = ks * 16
                    comptime if (ks * 16) % GROUP_SIZE == 0:
                        var g_cur = (kt * BK + ko) >> G_SHIFT
                        if g_cur != prev_g:
                            prev_g = g_cur
                            comptime for ni in range(NT):
                                var nr = wn_glob + ni * 8
                                if nr < n_i:
                                    var go = s_exp_off + nr * num_groups + g_cur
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

                    comptime if MT == 1 or BK <= 64:
                        var a_base = a_smem.unsafe_offset(a_off + ldm_warp_off)
                        var w_base = w_off + w_warp_off
                        var bfs = StaticTuple[SIMD[DT, 4], NT](SIMD[DT, 4](0.0))
                        comptime for ni in range(NT):
                            var wd = w_smem.unsafe_load[width=2, alignment=8](w_base + ni * (8 * STRIDE_W) + ks * 2)
                            var b0 = _dfm_unpack_w4_mma_pair[DT, HAS_BIAS](wd[0], sh, sc_cur[ni], bi_cur[ni])
                            var b1 = _dfm_unpack_w4_mma_pair[DT, HAS_BIAS](wd[1], sh, sc_cur[ni], bi_cur[ni])
                            bfs[ni] = b0.join(b1)

                        comptime for mi in range(MT):
                            var af_i = ld_matrix[8](a_base.unsafe_offset(mi * (16 * STRIDE_A) + ko))
                            comptime for ni in range(NT):
                                var c_val = acc[mi * NT + ni]
                                mma(c_val, af_i, bfs[ni], c_val)
                                acc[mi * NT + ni] = c_val
                    else:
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
                _dfm_moe_w4_overflow_fallback[DT, ST, LIT, GROUP_SIZE, HAS_BIAS, HAS_LHS_IDX, X_DIV_ONE, False](
                    x_ptr, w_ptr, s_ptr, b_ptr, lhs_idx_ptr, sorted_pairs_ptr, out_ptr,
                    e_cur, start, count, n_blk, n_i, k_i, m_lhs, t_dim
                )
            else:
                comptime for mi in range(MT):
                    var lr0 = mi * 16 + g
                    var lr1 = lr0 + 8
                    var p0 = Int(pid_smem[unsafe_offset=lr0])
                    var p1 = Int(pid_smem[unsafe_offset=lr1])
                    comptime for ni in range(NT):
                        var c0 = n_blk + wid * 16 + ni * 8 + 2 * t
                        var d = acc[mi * NT + ni]
                        if out_aln4 and c0 + 1 < n_i:
                            if p0 >= 0:
                                out_ptr.unsafe_store[width=2, alignment=4](p0 * n_i + c0, d.slice[2, offset=0]().cast[DT]())
                            if p1 >= 0:
                                out_ptr.unsafe_store[width=2, alignment=4](p1 * n_i + c0, d.slice[2, offset=2]().cast[DT]())
                        else:
                            if c0 < n_i:
                                if p0 >= 0:
                                    out_ptr[unsafe_offset=p0 * n_i + c0] = Scalar[DT](d[0])
                                if p1 >= 0:
                                    out_ptr[unsafe_offset=p1 * n_i + c0] = Scalar[DT](d[2])
                            if c0 + 1 < n_i:
                                if p0 >= 0:
                                    out_ptr[unsafe_offset=p0 * n_i + c0 + 1] = Scalar[DT](d[1])
                                if p1 >= 0:
                                    out_ptr[unsafe_offset=p1 * n_i + c0 + 1] = Scalar[DT](d[3])

            t_id += t_stride
            if t_id < num_tiles:
                barrier()
    """
    |> String.trim_trailing()
  end
end
