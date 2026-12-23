defmodule DarkFlameMaster.Codegen.GPU.LibCore do
  @moduledoc false

  def arch_is_apple_expr do
    ~s|_accelerator_arch().startswith("metal") or _accelerator_arch().startswith("apple")|
  end

  def arch_is_nvidia_expr do
    ~s|_accelerator_arch().startswith("nvidia:") or _accelerator_arch().startswith("sm_")|
  end

  def emit_apple_gemm_fb_kernel do
    """
    def _dfm_apple_gemm_fb[dtype: DType, transpose_b: Bool = False](
        a: Pointer[Scalar[dtype], MutAnyOrigin],
        b: Pointer[Scalar[dtype], MutAnyOrigin],
        c: Pointer[Scalar[dtype], MutAnyOrigin],
        m: Int64,
        n: Int64,
        k: Int64,
    ):
        var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
        var total = Int(m) * Int(n)
        if idx < total:
            var row = idx // Int(n)
            var col = idx % Int(n)
            comptime acc_dt = DType.float32 if (dtype == DType.float16 or dtype == DType.bfloat16) else dtype
            var acc = Scalar[acc_dt](0)
            var a_base = row * Int(k)
            comptime if transpose_b:
                var b_base = col * Int(k)
                for kk in range(Int(k)):
                    acc += a[unsafe_offset=a_base + kk].cast[acc_dt]() * b[unsafe_offset=b_base + kk].cast[acc_dt]()
            else:
                for kk in range(Int(k)):
                    acc += a[unsafe_offset=a_base + kk].cast[acc_dt]() * b[unsafe_offset=kk * Int(n) + col].cast[acc_dt]()
            c[unsafe_offset=idx] = acc.cast[dtype]()
    """
    |> String.trim_trailing()
  end

  def emit_gpu_cumscan_helpers do
    """
    @inline(.always)
    def _dfm_gpu_scan_comb[dt: DType, out_dt: DType, scan_op: Int, step_round: Bool = True](a: Scalar[dt], b: Scalar[dt]) -> Scalar[dt]:
        comptime if scan_op == 0:
            var r = a + b
            comptime if dt != out_dt and step_round and (out_dt == DType.float16 or out_dt == DType.bfloat16):
                return r.cast[out_dt]().cast[dt]()
            elif dt != out_dt and out_dt.is_floating_point():
                var ov = r.cast[out_dt]()
                if (ov - ov) != Scalar[out_dt](0):
                    return ov.cast[dt]()
            return r
        elif scan_op == 1:
            var r = a * b
            comptime if dt != out_dt and step_round and (out_dt == DType.float16 or out_dt == DType.bfloat16):
                return r.cast[out_dt]().cast[dt]()
            elif dt != out_dt and out_dt.is_floating_point():
                var ov = r.cast[out_dt]()
                if (ov - ov) != Scalar[out_dt](0) or ov == Scalar[out_dt](0):
                    return ov.cast[dt]()
            return r
        elif scan_op == 2:
            comptime if dt.is_floating_point():
                return (isnan(a) | isnan(b)).select(a + b, min(a, b))
            else:
                return min(a, b)
        else:
            comptime if dt.is_floating_point():
                return (isnan(a) | isnan(b)).select(a + b, max(a, b))
            else:
                return max(a, b)

    def _dfm_gpu_cumscan_serial[dtype: DType, scan_op: Int, reverse: Bool](
        in_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        out_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        outer: Int64,
        scan_len: Int64,
        inner: Int64,
    ):
        var slice_id = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
        var inn = Int(inner)
        var sl = Int(scan_len)
        var total_slices = Int(outer) * inn
        if slice_id >= total_slices or sl <= 0:
            return
        comptime acc_dt = DType.float32 if (dtype == DType.float16 or dtype == DType.bfloat16) else dtype
        var o = slice_id // inn
        var j = slice_id % inn
        var base = o * sl * inn + j
        comptime if reverse:
            var first = base + (sl - 1) * inn
            var acc = in_ptr[unsafe_offset=first].cast[acc_dt]()
            out_ptr[unsafe_offset=first] = acc.cast[dtype]()
            for step in range(1, sl):
                var pos = base + (sl - 1 - step) * inn
                var v = in_ptr[unsafe_offset=pos].cast[acc_dt]()
                acc = _dfm_gpu_scan_comb[acc_dt, dtype, scan_op](acc, v)
                out_ptr[unsafe_offset=pos] = acc.cast[dtype]()
        else:
            var acc = in_ptr[unsafe_offset=base].cast[acc_dt]()
            out_ptr[unsafe_offset=base] = acc.cast[dtype]()
            for step in range(1, sl):
                var pos = base + step * inn
                var v = in_ptr[unsafe_offset=pos].cast[acc_dt]()
                acc = _dfm_gpu_scan_comb[acc_dt, dtype, scan_op](acc, v)
                out_ptr[unsafe_offset=pos] = acc.cast[dtype]()

    def _dfm_gpu_cumscan_block[dtype: DType, scan_op: Int, reverse: Bool](
        in_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        out_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        outer: Int64,
        scan_len: Int64,
        inner: Int64,
    ):
        var slice_id = Int(block_idx.x)
        var inn = Int(inner)
        var sl = Int(scan_len)
        if slice_id >= Int(outer) * inn or sl <= 0:
            return
        comptime acc_dt = DType.float32 if (dtype == DType.float16 or dtype == DType.bfloat16) else dtype
        comptime need_check = dtype.is_floating_point() and (scan_op == 0 or scan_op == 1)
        comptime bad_smem_n = 256 if need_check else 1
        var tid = Int(thread_idx.x)
        var o = slice_id // inn
        var j = slice_id % inn
        var base = o * sl * inn + j
        var smem_a = stack_allocation[256, Scalar[acc_dt], address_space=AddressSpace.shared]()
        var smem_b = stack_allocation[256, Scalar[acc_dt], address_space=AddressSpace.shared]()
        var smem_bad = stack_allocation[bad_smem_n, Int32, address_space=AddressSpace.shared]()
        var has_carry = False
        var carry = Scalar[acc_dt](0)
        var tile_start = 0
        while tile_start < sl:
            var rem = sl - tile_start
            var tile_n = 1024 if rem >= 1024 else rem
            var active = (tile_n + 3) // 4
            var p0 = tile_start + tid * 4
            var cnt = 0
            if p0 < sl:
                var r = sl - p0
                cnt = 4 if r >= 4 else r
            var v0 = Scalar[acc_dt](0)
            var v1 = Scalar[acc_dt](0)
            var v2 = Scalar[acc_dt](0)
            var v3 = Scalar[acc_dt](0)
            var s0 = Scalar[acc_dt](0)
            var s1 = Scalar[acc_dt](0)
            var s2 = Scalar[acc_dt](0)
            var s3 = Scalar[acc_dt](0)
            var local_bad = False
            if cnt > 0:
                comptime if reverse:
                    v0 = in_ptr[unsafe_offset=base + (sl - 1 - p0) * inn].cast[acc_dt]()
                else:
                    v0 = in_ptr[unsafe_offset=base + p0 * inn].cast[acc_dt]()
                s0 = v0
                var tot = s0
                if cnt > 1:
                    comptime if reverse:
                        v1 = in_ptr[unsafe_offset=base + (sl - 2 - p0) * inn].cast[acc_dt]()
                    else:
                        v1 = in_ptr[unsafe_offset=base + (p0 + 1) * inn].cast[acc_dt]()
                    s1 = _dfm_gpu_scan_comb[acc_dt, dtype, scan_op, False](s0, v1)
                    tot = s1
                if cnt > 2:
                    comptime if reverse:
                        v2 = in_ptr[unsafe_offset=base + (sl - 3 - p0) * inn].cast[acc_dt]()
                    else:
                        v2 = in_ptr[unsafe_offset=base + (p0 + 2) * inn].cast[acc_dt]()
                    s2 = _dfm_gpu_scan_comb[acc_dt, dtype, scan_op, False](s1, v2)
                    tot = s2
                if cnt > 3:
                    comptime if reverse:
                        v3 = in_ptr[unsafe_offset=base + (sl - 4 - p0) * inn].cast[acc_dt]()
                    else:
                        v3 = in_ptr[unsafe_offset=base + (p0 + 3) * inn].cast[acc_dt]()
                    s3 = _dfm_gpu_scan_comb[acc_dt, dtype, scan_op, False](s2, v3)
                    tot = s3
                comptime if need_check:
                    if (s0 - s0) != Scalar[acc_dt](0):
                        local_bad = True
                    if cnt > 1 and (s1 - s1) != Scalar[acc_dt](0):
                        local_bad = True
                    if cnt > 2 and (s2 - s2) != Scalar[acc_dt](0):
                        local_bad = True
                    if cnt > 3 and (s3 - s3) != Scalar[acc_dt](0):
                        local_bad = True
                    comptime if scan_op == 1:
                        if cnt > 1 and s1 == Scalar[acc_dt](0) and v1 != Scalar[acc_dt](0) and s0 != Scalar[acc_dt](0):
                            local_bad = True
                        if cnt > 2 and s2 == Scalar[acc_dt](0) and v2 != Scalar[acc_dt](0) and s1 != Scalar[acc_dt](0):
                            local_bad = True
                        if cnt > 3 and s3 == Scalar[acc_dt](0) and v3 != Scalar[acc_dt](0) and s2 != Scalar[acc_dt](0):
                            local_bad = True
                smem_a[unsafe_offset=tid] = tot
            barrier()
            var src_a = True
            var off = 1
            while off < active:
                if tid < active:
                    if src_a:
                        var prev_cur = smem_a[unsafe_offset=tid]
                        var cur = prev_cur
                        if tid >= off:
                            var left = smem_a[unsafe_offset=tid - off]
                            cur = _dfm_gpu_scan_comb[acc_dt, dtype, scan_op, False](left, prev_cur)
                            comptime if need_check:
                                if (cur - cur) != Scalar[acc_dt](0):
                                    local_bad = True
                                comptime if scan_op == 1:
                                    if cur == Scalar[acc_dt](0) and left != Scalar[acc_dt](0) and prev_cur != Scalar[acc_dt](0):
                                        local_bad = True
                        smem_b[unsafe_offset=tid] = cur
                    else:
                        var prev_cur = smem_b[unsafe_offset=tid]
                        var cur = prev_cur
                        if tid >= off:
                            var left = smem_b[unsafe_offset=tid - off]
                            cur = _dfm_gpu_scan_comb[acc_dt, dtype, scan_op, False](left, prev_cur)
                            comptime if need_check:
                                if (cur - cur) != Scalar[acc_dt](0):
                                    local_bad = True
                                comptime if scan_op == 1:
                                    if cur == Scalar[acc_dt](0) and left != Scalar[acc_dt](0) and prev_cur != Scalar[acc_dt](0):
                                        local_bad = True
                        smem_a[unsafe_offset=tid] = cur
                barrier()
                src_a = not src_a
                off <<= 1
            var bad_tile = local_bad
            if cnt > 0:
                var has_pref = has_carry or tid > 0
                var pref = carry
                if tid > 0:
                    var prev = smem_a[unsafe_offset=tid - 1] if src_a else smem_b[unsafe_offset=tid - 1]
                    if has_carry:
                        pref = _dfm_gpu_scan_comb[acc_dt, dtype, scan_op, False](carry, prev)
                        comptime if need_check:
                            if (pref - pref) != Scalar[acc_dt](0):
                                bad_tile = True
                            comptime if scan_op == 1:
                                if pref == Scalar[acc_dt](0) and carry != Scalar[acc_dt](0) and prev != Scalar[acc_dt](0):
                                    bad_tile = True
                    else:
                        pref = prev
                if has_pref:
                    s0 = _dfm_gpu_scan_comb[acc_dt, dtype, scan_op, False](pref, v0)
                    if cnt > 1:
                        s1 = _dfm_gpu_scan_comb[acc_dt, dtype, scan_op, False](s0, v1)
                    if cnt > 2:
                        s2 = _dfm_gpu_scan_comb[acc_dt, dtype, scan_op, False](s1, v2)
                    if cnt > 3:
                        s3 = _dfm_gpu_scan_comb[acc_dt, dtype, scan_op, False](s2, v3)
                comptime if need_check:
                    var inc_tot = smem_a[unsafe_offset=tid] if src_a else smem_b[unsafe_offset=tid]
                    if (inc_tot - inc_tot) != Scalar[acc_dt](0):
                        bad_tile = True
                    if has_carry and tid == active - 1:
                        var next_c = _dfm_gpu_scan_comb[acc_dt, dtype, scan_op, False](carry, inc_tot)
                        if (next_c - next_c) != Scalar[acc_dt](0):
                            bad_tile = True
                        comptime if scan_op == 1:
                            if next_c == Scalar[acc_dt](0) and carry != Scalar[acc_dt](0) and inc_tot != Scalar[acc_dt](0):
                                bad_tile = True
                    if has_pref and (pref - pref) != Scalar[acc_dt](0):
                        bad_tile = True
                    if (s0 - s0) != Scalar[acc_dt](0):
                        bad_tile = True
                    if cnt > 1 and (s1 - s1) != Scalar[acc_dt](0):
                        bad_tile = True
                    if cnt > 2 and (s2 - s2) != Scalar[acc_dt](0):
                        bad_tile = True
                    if cnt > 3 and (s3 - s3) != Scalar[acc_dt](0):
                        bad_tile = True
                    comptime if scan_op == 1:
                        if s0 == Scalar[acc_dt](0) and v0 != Scalar[acc_dt](0) and (not has_pref or pref != Scalar[acc_dt](0)):
                            bad_tile = True
                        if cnt > 1 and s1 == Scalar[acc_dt](0) and v1 != Scalar[acc_dt](0) and s0 != Scalar[acc_dt](0):
                            bad_tile = True
                        if cnt > 2 and s2 == Scalar[acc_dt](0) and v2 != Scalar[acc_dt](0) and s1 != Scalar[acc_dt](0):
                            bad_tile = True
                        if cnt > 3 and s3 == Scalar[acc_dt](0) and v3 != Scalar[acc_dt](0) and s2 != Scalar[acc_dt](0):
                            bad_tile = True
            comptime if need_check:
                smem_bad[unsafe_offset=tid] = Int32(1) if bad_tile else Int32(0)
                barrier()
                var bs = 128
                while bs > 0:
                    if tid < bs:
                        smem_bad[unsafe_offset=tid] = smem_bad[unsafe_offset=tid] | smem_bad[unsafe_offset=tid + bs]
                    barrier()
                    bs //= 2
                var do_serial = smem_bad[unsafe_offset=0] != Int32(0)
                if do_serial:
                    if tid == 0:
                        var sacc = carry.cast[dtype]().cast[acc_dt]()
                        var s_has = has_carry
                        for tp in range(tile_n):
                            var pos_i = (sl - 1 - (tile_start + tp)) if reverse else (tile_start + tp)
                            var tv = in_ptr[unsafe_offset=base + pos_i * inn].cast[acc_dt]()
                            sacc = _dfm_gpu_scan_comb[acc_dt, dtype, scan_op, True](sacc, tv) if s_has else tv
                            s_has = True
                            out_ptr[unsafe_offset=base + pos_i * inn] = sacc.cast[dtype]()
                        smem_a[unsafe_offset=0] = sacc
                    barrier()
                    carry = smem_a[unsafe_offset=0]
                    has_carry = True
                    barrier()
                else:
                    if cnt > 0:
                        comptime if reverse:
                            out_ptr[unsafe_offset=base + (sl - 1 - p0) * inn] = s0.cast[dtype]()
                            if cnt > 1:
                                out_ptr[unsafe_offset=base + (sl - 2 - p0) * inn] = s1.cast[dtype]()
                            if cnt > 2:
                                out_ptr[unsafe_offset=base + (sl - 3 - p0) * inn] = s2.cast[dtype]()
                            if cnt > 3:
                                out_ptr[unsafe_offset=base + (sl - 4 - p0) * inn] = s3.cast[dtype]()
                        else:
                            out_ptr[unsafe_offset=base + p0 * inn] = s0.cast[dtype]()
                            if cnt > 1:
                                out_ptr[unsafe_offset=base + (p0 + 1) * inn] = s1.cast[dtype]()
                            if cnt > 2:
                                out_ptr[unsafe_offset=base + (p0 + 2) * inn] = s2.cast[dtype]()
                            if cnt > 3:
                                out_ptr[unsafe_offset=base + (p0 + 3) * inn] = s3.cast[dtype]()
                    barrier()
                    if tid == active - 1:
                        var last_s = s0
                        if cnt > 1:
                            last_s = s1
                        if cnt > 2:
                            last_s = s2
                        if cnt > 3:
                            last_s = s3
                        smem_a[unsafe_offset=0] = last_s
                    barrier()
                    carry = smem_a[unsafe_offset=0]
                    has_carry = True
                    barrier()
            else:
                if cnt > 0:
                    comptime if reverse:
                        out_ptr[unsafe_offset=base + (sl - 1 - p0) * inn] = s0.cast[dtype]()
                        if cnt > 1:
                            out_ptr[unsafe_offset=base + (sl - 2 - p0) * inn] = s1.cast[dtype]()
                        if cnt > 2:
                            out_ptr[unsafe_offset=base + (sl - 3 - p0) * inn] = s2.cast[dtype]()
                        if cnt > 3:
                            out_ptr[unsafe_offset=base + (sl - 4 - p0) * inn] = s3.cast[dtype]()
                    else:
                        out_ptr[unsafe_offset=base + p0 * inn] = s0.cast[dtype]()
                        if cnt > 1:
                            out_ptr[unsafe_offset=base + (p0 + 1) * inn] = s1.cast[dtype]()
                        if cnt > 2:
                            out_ptr[unsafe_offset=base + (p0 + 2) * inn] = s2.cast[dtype]()
                        if cnt > 3:
                            out_ptr[unsafe_offset=base + (p0 + 3) * inn] = s3.cast[dtype]()
                barrier()
                if tid == active - 1:
                    var last_s = s0
                    if cnt > 1:
                        last_s = s1
                    if cnt > 2:
                        last_s = s2
                    if cnt > 3:
                        last_s = s3
                    smem_a[unsafe_offset=0] = last_s
                barrier()
                carry = smem_a[unsafe_offset=0]
                has_carry = True
                barrier()
            tile_start += 1024
    """
    |> String.trim_trailing()
  end

  def emit_gpu_conv_nhwc_im2col_helper do
    """
    def _dfm_gpu_conv_nhwc_im2col[dtype: DType, vec_w: Int, aln: Int](
        inp: Pointer[Scalar[dtype], MutAnyOrigin],
        col: Pointer[Scalar[dtype], MutAnyOrigin],
        n_start: Int32,
        n_cnt: Int32,
        h_in: Int32,
        w_in: Int32,
        ci: Int32,
        r_k: Int32,
        s_k: Int32,
        oh: Int32,
        ow: Int32,
        sh: Int32,
        sw: Int32,
        ph: Int32,
        pw: Int32,
        dh: Int32,
        dw: Int32,
    ):
        var c_vec = (Int32(block_idx.x) * Int32(block_dim.x) + Int32(thread_idx.x)) * Int32(vec_w)
        if c_vec >= ci:
            return
        var cw0 = Int32(block_idx.y) * Int32(block_dim.y) + Int32(thread_idx.y)
        var cw_stride = Int32(grid_dim.y) * Int32(block_dim.y)
        var total_nh = n_cnt * oh
        var nh_stride = Int32(grid_dim.z)
        var rs_ci = Int(r_k * s_k * ci)
        var zvec = SIMD[dtype, vec_w](0)

        var nh = Int32(block_idx.z)
        while nh < total_nh:
            var o_h = nh % oh
            var n = n_start + nh // oh
            var in_n_base = Int(n) * Int(h_in) * Int(w_in)
            var col_nh_base = Int(nh) * Int(ow)

            var cw = cw0
            while cw < ow:
                var col_row = (col_nh_base + Int(cw)) * rs_ci + Int(c_vec)
                var k_off = 0
                for kr in range(Int(r_k)):
                    var ih = o_h * sh - ph + Int32(kr) * dh
                    var valid_h = ih >= 0 and ih < h_in
                    var in_row = in_n_base + Int(ih) * Int(w_in)
                    for ks in range(Int(s_k)):
                        var iw = cw * sw - pw + Int32(ks) * dw
                        if valid_h and iw >= 0 and iw < w_in:
                            var v = _dfm_load_vec[dtype, vec_w, aln](inp, (in_row + Int(iw)) * Int(ci) + Int(c_vec))
                            _dfm_store_vec[dtype, vec_w, aln](col, col_row + k_off, v)
                        else:
                            _dfm_store_vec[dtype, vec_w, aln](col, col_row + k_off, zvec)
                        k_off += Int(ci)
                cw += cw_stride
            nh += nh_stride
    """
    |> String.trim_trailing()
  end

  def emit_gpu_ker_permute_helper do
    """
    def _dfm_gpu_ker_permute[dtype: DType](
        src: Pointer[Scalar[dtype], MutAnyOrigin],
        dst: Pointer[Scalar[dtype], MutAnyOrigin],
        co: Int32,
        ci: Int32,
        r_k: Int32,
        s_k: Int32,
        mode: Int32,
    ):
        var total = Int(co) * Int(ci) * Int(r_k) * Int(s_k)
        var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
        var stride = Int(grid_dim.x * block_dim.x)
        var co_i = Int(co)
        var ci_i = Int(ci)
        var r_i = Int(r_k)
        var s_i = Int(s_k)
        while idx < total:
            if mode == 0 or mode == 1:
                # Target OHWI: [CO, R, S, CI]
                var c_in = idx % ci_i
                var t1 = idx // ci_i
                var ks = t1 % s_i
                var t2 = t1 // s_i
                var kr = t2 % r_i
                var c_out = t2 // r_i
                var s_off = 0
                if mode == 0:
                    # HWOI: [R, S, CO, CI]
                    s_off = ((kr * s_i + ks) * co_i + c_out) * ci_i + c_in
                else:
                    # IHWO: [CI, R, S, CO]
                    s_off = ((c_in * r_i + kr) * s_i + ks) * co_i + c_out
                dst[unsafe_offset=idx] = src[unsafe_offset=s_off]
            elif mode == 6:
                # OIHW [CO, CI, R, S] -> HWIO [R, S, CI, CO]
                var c_out = idx % co_i
                var t1 = idx // co_i
                var c_in = t1 % ci_i
                var t2 = t1 // ci_i
                var ks = t2 % s_i
                var kr = t2 // s_i
                dst[unsafe_offset=idx] = src[unsafe_offset=((c_out * ci_i + c_in) * r_i + kr) * s_i + ks]
            else:
                # Target OIHW: [CO, CI, R, S]
                var ks = idx % s_i
                var t1 = idx // s_i
                var kr = t1 % r_i
                var t2 = t1 // r_i
                var c_in = t2 % ci_i
                var c_out = t2 // ci_i
                var s_off = 0
                if mode == 2:
                    # IOHW: [CI, CO, R, S]
                    s_off = ((c_in * co_i + c_out) * r_i + kr) * s_i + ks
                elif mode == 3:
                    # HWIO: [R, S, CI, CO]
                    s_off = ((kr * s_i + ks) * ci_i + c_in) * co_i + c_out
                elif mode == 4:
                    # HWOI: [R, S, CO, CI]
                    s_off = ((kr * s_i + ks) * co_i + c_out) * ci_i + c_in
                else:
                    # IHWO: [CI, R, S, CO]
                    s_off = ((c_in * r_i + kr) * s_i + ks) * co_i + c_out
                dst[unsafe_offset=idx] = src[unsafe_offset=s_off]
            idx += stride
    """
    |> String.trim_trailing()
  end

  def emit_gpu_conv_dw_im2col_helper do
    """
    def _dfm_gpu_conv_dw_im2col[dtype: DType](
        inp: Pointer[Scalar[dtype], MutAnyOrigin],
        col: Pointer[Scalar[dtype], MutAnyOrigin],
        n_start: Int64,
        n_cnt: Int64,
        ci_tot: Int64,
        h_in: Int32,
        w_in: Int32,
        r_k: Int32,
        s_k: Int32,
        h_g: Int32,
        w_g: Int32,
        sh: Int32,
        sw: Int32,
        ph: Int32,
        pw: Int32,
        dh: Int32,
        dw: Int32,
    ):
        var gw = Int(block_idx.x) * 32 + Int(thread_idx.x)
        var wg_i = Int(w_g)
        if gw >= wg_i:
            return
        var hg_i = Int(h_g)
        var hin_i = Int(h_in)
        var win_i = Int(w_in)
        var in_hw = hin_i * win_i
        var p_hw = hg_i * wg_i
        var rs = Int(r_k) * Int(s_k)
        var ci_i = Int(ci_tot)
        var total_nci = Int(n_cnt) * ci_i
        var n_start_ci = Int(n_start) * ci_i
        var zval = Scalar[dtype](0)
        var gw_dw = gw * Int(dw) - Int(pw)
        var dh_i = Int(dh)
        var ph_i = Int(ph)
        var sh_i = Int(sh)
        var sw_i = Int(sw)
        var z_stride = Int(grid_dim.z)
        var y_stride = Int(grid_dim.y) * 8
        var gh0 = Int(block_idx.y) * 8 + Int(thread_idx.y)
        var nci = Int(block_idx.z)
        while nci < total_nci:
            var in_base = (n_start_ci + nci) * in_hw
            var col_nci_base = nci * rs * p_hw
            var gh = gh0
            while gh < hg_i:
                var col_base = col_nci_base + gh * wg_i + gw
                var gh_dh = gh * dh_i - ph_i
                var k_idx = 0
                for kr in range(Int(r_k)):
                    var ih = gh_dh + kr * sh_i
                    var valid_h = ih >= 0 and ih < hin_i
                    var in_row = in_base + ih * win_i
                    for ks in range(Int(s_k)):
                        var iw = gw_dw + ks * sw_i
                        if valid_h and iw >= 0 and iw < win_i:
                            col[unsafe_offset=col_base + k_idx * p_hw] = inp[unsafe_offset=in_row + iw]
                        else:
                            col[unsafe_offset=col_base + k_idx * p_hw] = zval
                        k_idx += 1
                gh += y_stride
            nci += z_stride
    """
    |> String.trim_trailing()
  end

  def emit_gpu_conv_grp_im2col_helper do
    """
    def _dfm_gpu_conv_grp_im2col[dtype: DType](
        inp: Pointer[Scalar[dtype], MutAnyOrigin],
        col: Pointer[Scalar[dtype], MutAnyOrigin],
        n_start: Int64,
        n_cnt: Int64,
        ci_tot: Int64,
        h_in: Int32,
        w_in: Int32,
        r_k: Int32,
        s_k: Int32,
        oh: Int32,
        ow: Int32,
        sh: Int32,
        sw: Int32,
        ph: Int32,
        pw: Int32,
        dh: Int32,
        dw: Int32,
    ):
        var ox = Int(block_idx.x) * 32 + Int(thread_idx.x)
        var ow_i = Int(ow)
        if ox >= ow_i:
            return
        var oh_i = Int(oh)
        var hin_i = Int(h_in)
        var win_i = Int(w_in)
        var in_hw = hin_i * win_i
        var p_hw = oh_i * ow_i
        var np = Int(n_cnt) * p_hw
        var rs = Int(r_k) * Int(s_k)
        var ci_i = Int(ci_tot)
        var total_nci = Int(n_cnt) * ci_i
        var zval = Scalar[dtype](0)
        var ox_sw = ox * Int(sw) - Int(pw)
        var sh_i = Int(sh)
        var ph_i = Int(ph)
        var dh_i = Int(dh)
        var dw_i = Int(dw)
        var z_stride = Int(grid_dim.z)
        var y_stride = Int(grid_dim.y) * 8
        var oy0 = Int(block_idx.y) * 8 + Int(thread_idx.y)
        var nci = Int(block_idx.z)
        while nci < total_nci:
            var n_rel: Int
            var ci: Int
            if total_nci <= 2147483647:
                n_rel = Int(Int32(nci) // Int32(ci_i))
                ci = Int(Int32(nci) % Int32(ci_i))
            else:
                n_rel = nci // ci_i
                ci = nci % ci_i
            var in_base = ((Int(n_start) + n_rel) * ci_i + ci) * in_hw
            var col_nci_base = ci * rs * np + n_rel * p_hw
            var oy = oy0
            while oy < oh_i:
                var col_base = col_nci_base + oy * ow_i + ox
                var oy_sh = oy * sh_i - ph_i
                var k_idx = 0
                for kr in range(Int(r_k)):
                    var ih = oy_sh + kr * dh_i
                    var valid_h = ih >= 0 and ih < hin_i
                    var in_row = in_base + ih * win_i
                    for ks in range(Int(s_k)):
                        var iw = ox_sw + ks * dw_i
                        if valid_h and iw >= 0 and iw < win_i:
                            col[unsafe_offset=col_base + k_idx * np] = inp[unsafe_offset=in_row + iw]
                        else:
                            col[unsafe_offset=col_base + k_idx * np] = zval
                        k_idx += 1
                oy += y_stride
            nci += z_stride
    """
    |> String.trim_trailing()
  end

  def emit_gpu_conv_grp_scatter_helper do
    """
    def _dfm_gpu_conv_grp_scatter[dtype: DType](
        src: Pointer[Scalar[dtype], MutAnyOrigin],
        dst: Pointer[Scalar[dtype], MutAnyOrigin],
        n_start: Int64,
        n_cnt: Int64,
        co: Int64,
        p_hw: Int64,
    ):
        var p_i = Int(p_hw)
        var co_i = Int(co)
        var n_i = Int(n_cnt)
        var p = Int(block_idx.x * block_dim.x + thread_idx.x)
        if p >= p_i:
            return
        var nc = Int(block_idx.y)
        var nc_stride = Int(grid_dim.y)
        var total_nc = n_i * co_i
        while nc < total_nc:
            var n_rel: Int
            var c: Int
            if total_nc <= 2147483647:
                n_rel = Int(Int32(nc) // Int32(co_i))
                c = Int(Int32(nc) % Int32(co_i))
            else:
                n_rel = nc // co_i
                c = nc % co_i
            var dst_off = ((Int(n_start) + n_rel) * co_i + c) * p_i + p
            var src_off = (c * n_i + n_rel) * p_i + p
            dst[unsafe_offset=dst_off] = src[unsafe_offset=src_off]
            nc += nc_stride
    """
    |> String.trim_trailing()
  end

  def emit_gpu_dw_reduce_n_helper do
    """
    def _dfm_gpu_dw_reduce_n[dtype: DType](
        part: Pointer[Scalar[dtype], MutAnyOrigin],
        dst: Pointer[Scalar[dtype], MutAnyOrigin],
        n_cnt: Int32,
        elems: Int32,
    ):
        var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
        var e_i = Int(elems)
        var stride = Int(grid_dim.x * block_dim.x)
        while idx < e_i:
            var acc = Float32(0.0)
            for n in range(Int(n_cnt)):
                acc += Float32(part[unsafe_offset=n * e_i + idx])
            dst[unsafe_offset=idx] = Scalar[dtype](acc)
            idx += stride
    """
    |> String.trim_trailing()
  end

  def emit_gpu_dw_accum_f32_helper do
    """
    def _dfm_gpu_dw_accum_f32[dtype: DType](
        part: Pointer[Scalar[dtype], MutAnyOrigin],
        acc: Pointer[Float32, MutAnyOrigin],
        elems: Int32,
        first_iter: Int32,
    ):
        var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
        var e_i = Int(elems)
        var stride = Int(grid_dim.x * block_dim.x)
        while idx < e_i:
            var v = Float32(part[unsafe_offset=idx])
            if first_iter != 0:
                acc[unsafe_offset=idx] = v
            else:
                acc[unsafe_offset=idx] = acc[unsafe_offset=idx] + v
            idx += stride
    """
    |> String.trim_trailing()
  end

  def emit_gpu_cast_f32_to_helper do
    """
    def _dfm_gpu_cast_f32_to[dtype: DType](
        src: Pointer[Float32, MutAnyOrigin],
        dst: Pointer[Scalar[dtype], MutAnyOrigin],
        elems: Int32,
    ):
        var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
        var e_i = Int(elems)
        var stride = Int(grid_dim.x * block_dim.x)
        while idx < e_i:
            dst[unsafe_offset=idx] = Scalar[dtype](src[unsafe_offset=idx])
            idx += stride
    """
    |> String.trim_trailing()
  end

  def emit_gpu_conv_dx_col2im_nchw_helper do
    """
    def _dfm_gpu_conv_dx_col2im_nchw[dtype: DType](
        col: Pointer[Scalar[dtype], MutAnyOrigin],
        dst: Pointer[Scalar[dtype], MutAnyOrigin],
        n_start: Int64,
        n_cnt: Int64,
        co: Int64,
        r_k: Int32,
        s_k: Int32,
        h_g: Int32,
        w_g: Int32,
        oh: Int32,
        ow: Int32,
        ph: Int32,
        pw: Int32,
        dh: Int32,
        dw: Int32,
        id_h: Int32,
        id_w: Int32,
    ):
        var ox = Int(block_idx.x) * 32 + Int(thread_idx.x)
        var ow_i = Int(ow)
        if ox >= ow_i:
            return
        var oh_i = Int(oh)
        var hg_i = Int(h_g)
        var wg_i = Int(w_g)
        var p_g = hg_i * wg_i
        var rs = Int(r_k) * Int(s_k)
        var co_i = Int(co)
        var total_nco = Int(n_cnt) * co_i
        var n_start_co = Int(n_start) * co_i
        var out_hw = oh_i * ow_i
        var ox32 = Int32(ox)
        var z_stride = Int(grid_dim.z)
        var y_stride = Int(grid_dim.y) * 8
        var oy0 = Int(block_idx.y) * 8 + Int(thread_idx.y)
        var nco = Int(block_idx.z)
        while nco < total_nco:
            var col_nco_base = nco * rs * p_g
            var dst_nco_base = (n_start_co + nco) * out_hw
            var oy = oy0
            while oy < oh_i:
                var oy32 = Int32(oy)
                var acc = Float32(0.0)
                for kr in range(Int(r_k)):
                    var pos_h = oy32 - ph + Int32(kr) * dh
                    if pos_h >= 0 and (pos_h % id_h) == 0:
                        var ih = Int(pos_h // id_h)
                        if ih < hg_i:
                            var row_base = col_nco_base + ih * wg_i
                            var kr_s = kr * Int(s_k)
                            for ks in range(Int(s_k)):
                                var pos_w = ox32 - pw + Int32(ks) * dw
                                if pos_w >= 0 and (pos_w % id_w) == 0:
                                    var iw = Int(pos_w // id_w)
                                    if iw < wg_i:
                                        acc += Float32(col[unsafe_offset=row_base + (kr_s + ks) * p_g + iw])
                dst[unsafe_offset=dst_nco_base + oy * ow_i + ox] = Scalar[dtype](acc)
                oy += y_stride
            nco += z_stride
    """
    |> String.trim_trailing()
  end

  def emit_gpu_conv_dx_col2im_nhwc_helper do
    """
    def _dfm_gpu_conv_dx_col2im_nhwc[dtype: DType](
        col: Pointer[Scalar[dtype], MutAnyOrigin],
        dst: Pointer[Scalar[dtype], MutAnyOrigin],
        n_start: Int32,
        n_cnt: Int32,
        co: Int32,
        r_k: Int32,
        s_k: Int32,
        h_g: Int32,
        w_g: Int32,
        oh: Int32,
        ow: Int32,
        ph: Int32,
        pw: Int32,
        dh: Int32,
        dw: Int32,
        id_h: Int32,
        id_w: Int32,
    ):
        var co_i = Int(co)
        var oh_i = Int(oh)
        var ow_i = Int(ow)
        var hg_i = Int(h_g)
        var wg_i = Int(w_g)
        var rs = Int(r_k) * Int(s_k)
        var co_rs = co_i * rs
        var total = Int(n_cnt) * oh_i * ow_i * co_i
        var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
        var stride = Int(grid_dim.x * block_dim.x)
        var dst_base = Int(n_start) * oh_i * ow_i * co_i
        while idx < total:
            var c = idx % co_i
            var t1 = idx // co_i
            var ox = Int32(t1 % ow_i)
            var t2 = t1 // ow_i
            var oy = Int32(t2 % oh_i)
            var n_rel = t2 // oh_i
            var n_g_base = n_rel * hg_i * wg_i
            var acc = Float32(0.0)
            for kr in range(Int(r_k)):
                var pos_h = oy - ph + Int32(kr) * dh
                if pos_h >= 0 and (pos_h % id_h) == 0:
                    var ih = Int(pos_h // id_h)
                    if ih < hg_i:
                        for ks in range(Int(s_k)):
                            var pos_w = ox - pw + Int32(ks) * dw
                            if pos_w >= 0 and (pos_w % id_w) == 0:
                                var iw = Int(pos_w // id_w)
                                if iw < wg_i:
                                    var col_off = (n_g_base + ih * wg_i + iw) * co_rs + c * rs + kr * Int(s_k) + ks
                                    acc += Float32(col[unsafe_offset=col_off])
            dst[unsafe_offset=dst_base + idx] = Scalar[dtype](acc)
            idx += stride
    """
    |> String.trim_trailing()
  end

  def emit_gpu_transpose_tiled_helper do
    """
    def _dfm_gpu_transpose_tiled[dtype: DType](
        src: Pointer[Scalar[dtype], MutAnyOrigin],
        dst: Pointer[Scalar[dtype], MutAnyOrigin],
        rows: Int64,
        cols: Int64,
        gy_fold: Int64,
        total_by: Int64,
    ):
        comptime TILE = 32
        comptime BLOCK_ROWS = 8
        var smem = stack_allocation[TILE * (TILE + 1), Scalar[dtype], address_space=AddressSpace.shared]()
        var bx = Int(block_idx.x) * TILE
        var tx = Int(thread_idx.x)
        var ty = Int(thread_idx.y)
        var r_lim = Int(rows)
        var c_lim = Int(cols)
        var x = bx + tx
        var by_lim = Int(total_by)
        var by_stride = Int(grid_dim.y)
        var by_cur = Int(block_idx.y)
        while by_cur < by_lim:
            var b: Int
            var by: Int
            if gy_fold > 0:
                b = by_cur // Int(gy_fold)
                by = (by_cur % Int(gy_fold)) * TILE
            else:
                b = Int(block_idx.z)
                by = by_cur * TILE
            var base = b * r_lim * c_lim
            for j in range(0, TILE, BLOCK_ROWS):
                var y = by + ty + j
                if x < c_lim and y < r_lim:
                    smem[unsafe_offset=(ty + j) * (TILE + 1) + tx] = src[unsafe_offset=base + y * c_lim + x]
            barrier()
            var ox = by + tx
            for j in range(0, TILE, BLOCK_ROWS):
                var oy = bx + ty + j
                if ox < r_lim and oy < c_lim:
                    dst[unsafe_offset=base + oy * r_lim + ox] = smem[unsafe_offset=tx * (TILE + 1) + (ty + j)]
            barrier()
            by_cur += by_stride
    """
    |> String.trim_trailing()
  end

  def emit_gpu_transpose_skinny_helper do
    """
    def _dfm_gpu_transpose_skinny[dtype: DType](
        src: Pointer[Scalar[dtype], MutAnyOrigin],
        dst: Pointer[Scalar[dtype], MutAnyOrigin],
        b_sz: Int64,
        rows: Int64,
        cols: Int64,
    ):
        var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
        var r_lim = Int(rows)
        var c_lim = Int(cols)
        var mn = r_lim * c_lim
        var total = Int(b_sz) * mn
        if idx < total:
            var b = idx // mn
            var rem = idx % mn
            var r = rem // c_lim
            var c = rem % c_lim
            dst[unsafe_offset=b * mn + c * r_lim + r] = src[unsafe_offset=idx]
    """
    |> String.trim_trailing()
  end

  def emit_gpu_device_barrier_helper do
    """
    @always_inline
    def _dfm_gpu_device_barrier():
        comptime if is_apple_gpu():
            fence()
            barrier()
            fence()
        else:
            barrier()
    """
    |> String.trim_trailing()
  end

  def emit_gpu_aligned_vec_io_helpers do
    """
    @always_inline
    def _dfm_load_vec[
        T: DType,
        W: Int,
        ALN: Int,
    ](p: Pointer[Scalar[T], MutAnyOrigin], off: Int) -> SIMD[T, W]:
        comptime if (#{arch_is_apple_expr()}) or W <= 1 or ALN <= 1 or (ALN & (ALN - 1)) != 0:
            return p.unsafe_load[width=W](off)
        else:
            if (Int(p.unsafe_offset(off)) & (ALN - 1)) == 0:
                return p.unsafe_load[width=W, alignment=ALN](off)
            return p.unsafe_load[width=W](off)

    @always_inline
    def _dfm_store_vec[
        T: DType,
        W: Int,
        ALN: Int,
    ](p: Pointer[Scalar[T], MutAnyOrigin], off: Int, val: SIMD[T, W]):
        comptime if (#{arch_is_apple_expr()}) or W <= 1 or ALN <= 1 or (ALN & (ALN - 1)) != 0:
            p.unsafe_store[width=W](off, val)
        else:
            if (Int(p.unsafe_offset(off)) & (ALN - 1)) == 0:
                p.unsafe_store[width=W, alignment=ALN](off, val)
            else:
                p.unsafe_store[width=W](off, val)
    """
    |> String.trim_trailing()
  end

  def emit_gpu_bhsd_to_bshd_helper do
    """
    def _dfm_gpu_bhsd_to_bshd[dtype: DType, vec_w: Int](
        src: Pointer[Scalar[dtype], MutAnyOrigin],
        dst: Pointer[Scalar[dtype], MutAnyOrigin],
        b_cnt: Int32,
        h_cnt: Int32,
        s_cnt: Int32,
        d_cnt: Int32,
    ):
        var _vid = Int32(block_idx.x) * Int32(block_dim.x) + Int32(thread_idx.x)
        var _dv = d_cnt // Int32(vec_w)
        var _total_v = b_cnt * h_cnt * s_cnt * _dv
        if _vid < _total_v:
            var _di = (_vid % _dv) * Int32(vec_w)
            var _t1 = _vid // _dv
            var _hi = _t1 % h_cnt
            var _t2 = _t1 // h_cnt
            var _si = _t2 % s_cnt
            var _bi = _t2 // s_cnt
            var _o = Int(_vid) * vec_w
            var _src_off = ((Int(_bi) * Int(h_cnt) + Int(_hi)) * Int(s_cnt) + Int(_si)) * Int(d_cnt) + Int(_di)
            dst.unsafe_store[width=vec_w](_o, src.unsafe_load[width=vec_w](_src_off))
    """
    |> String.trim_trailing()
  end

  def emit_gpu_bshd_to_bhsd_helper do
    """
    def _dfm_gpu_bshd_to_bhsd[dtype: DType, vec_w: Int](
        src: Pointer[Scalar[dtype], MutAnyOrigin],
        dst: Pointer[Scalar[dtype], MutAnyOrigin],
        b_cnt: Int32,
        h_cnt: Int32,
        s_cnt: Int32,
        d_cnt: Int32,
    ):
        var _vid = Int32(block_idx.x) * Int32(block_dim.x) + Int32(thread_idx.x)
        var _dv = d_cnt // Int32(vec_w)
        var _total_v = b_cnt * h_cnt * s_cnt * _dv
        if _vid < _total_v:
            var _di = (_vid % _dv) * Int32(vec_w)
            var _t1 = _vid // _dv
            var _si = _t1 % s_cnt
            var _t2 = _t1 // s_cnt
            var _hi = _t2 % h_cnt
            var _bi = _t2 // h_cnt
            var _o = Int(_vid) * vec_w
            var _src_off = ((Int(_bi) * Int(s_cnt) + Int(_si)) * Int(h_cnt) + Int(_hi)) * Int(d_cnt) + Int(_di)
            dst.unsafe_store[width=vec_w](_o, src.unsafe_load[width=vec_w](_src_off))
    """
    |> String.trim_trailing()
  end

  def emit_gpu_bhds_to_bshd_helper do
    """
    def _dfm_gpu_bhds_to_bshd[dtype: DType](
        src: Pointer[Scalar[dtype], MutAnyOrigin],
        dst: Pointer[Scalar[dtype], MutAnyOrigin],
        b_cnt: Int32,
        h_cnt: Int32,
        s_cnt: Int32,
        d_cnt: Int32,
    ):
        var _o32 = Int32(block_idx.x) * Int32(block_dim.x) + Int32(thread_idx.x)
        var _total = b_cnt * h_cnt * s_cnt * d_cnt
        if _o32 < _total:
            var _di = _o32 % d_cnt
            var _t1 = _o32 // d_cnt
            var _hi = _t1 % h_cnt
            var _t2 = _t1 // h_cnt
            var _si = _t2 % s_cnt
            var _bi = _t2 // s_cnt
            var _src_off = ((Int(_bi) * Int(h_cnt) + Int(_hi)) * Int(d_cnt) + Int(_di)) * Int(s_cnt) + Int(_si)
            dst[unsafe_offset=Int(_o32)] = src[unsafe_offset=_src_off]
    """
    |> String.trim_trailing()
  end

  def emit_gpu_fp8_to_f16_helper do
    """
    def _dfm_gpu_fp8_to_f16[in_dt: DType](
        src: Pointer[Scalar[in_dt], MutAnyOrigin],
        dst: Pointer[Float16, MutAnyOrigin],
        n: Int64,
    ):
        var idx = Int(block_idx.x * block_dim.x + thread_idx.x) * 4
        var lim = Int(n)
        if idx + 4 <= lim:
            dst.unsafe_store[width=4](idx, _dfm_fp8_to_f32(src.unsafe_load[width=4](idx)).cast[DType.float16]())
        else:
            var i = idx
            while i < lim:
                dst[unsafe_offset=i] = _dfm_fp8_to_f32(src[unsafe_offset=i]).cast[DType.float16]()
                i += 1
    """
    |> String.trim_trailing()
  end

  def emit_gpu_fp8_to_f32_helper do
    """
    def _dfm_gpu_fp8_to_f32[in_dt: DType](
        src: Pointer[Scalar[in_dt], MutAnyOrigin],
        dst: Pointer[Float32, MutAnyOrigin],
        n: Int64,
    ):
        var idx = Int(block_idx.x * block_dim.x + thread_idx.x) * 4
        var lim = Int(n)
        if idx + 4 <= lim:
            dst.unsafe_store[width=4](idx, _dfm_fp8_to_f32(src.unsafe_load[width=4](idx)))
        else:
            var i = idx
            while i < lim:
                dst[unsafe_offset=i] = _dfm_fp8_to_f32(src[unsafe_offset=i])
                i += 1
    """
    |> String.trim_trailing()
  end

  def emit_gpu_f16_to_out_helper do
    """
    def _dfm_gpu_f16_to_out[out_dt: DType](
        src: Pointer[Float16, MutAnyOrigin],
        dst: Pointer[Scalar[out_dt], MutAnyOrigin],
        n: Int64,
    ):
        var idx = Int(block_idx.x * block_dim.x + thread_idx.x) * 4
        var lim = Int(n)
        if idx + 4 <= lim:
            var vf = src.unsafe_load[width=4](idx).cast[DType.float32]()
            comptime if out_dt == DType.float8_e4m3fn:
                dst.unsafe_store[width=4](idx, bitcast[out_dt, 4](_dfm_f32_to_e4m3(vf)))
            elif out_dt == DType.float8_e5m2:
                dst.unsafe_store[width=4](idx, bitcast[out_dt, 4](_dfm_f32_to_e5m2(vf)))
            else:
                dst.unsafe_store[width=4](idx, vf.cast[out_dt]())
        else:
            var i = idx
            while i < lim:
                var sf = src[unsafe_offset=i].cast[DType.float32]()
                comptime if out_dt == DType.float8_e4m3fn:
                    dst[unsafe_offset=i] = bitcast[out_dt, 1](_dfm_f32_to_e4m3(sf))
                elif out_dt == DType.float8_e5m2:
                    dst[unsafe_offset=i] = bitcast[out_dt, 1](_dfm_f32_to_e5m2(sf))
                else:
                    dst[unsafe_offset=i] = sf.cast[out_dt]()
                i += 1
    """
    |> String.trim_trailing()
  end

  def emit_gpu_f16_to_e5m2_helper do
    """
    def _dfm_gpu_f16_to_e5m2(
        src: Pointer[Float16, MutAnyOrigin],
        dst: Pointer[Float8_e5m2, MutAnyOrigin],
        n: Int64,
    ):
        var idx = Int(block_idx.x * block_dim.x + thread_idx.x) * 4
        var lim = Int(n)
        if idx + 4 <= lim:
            dst.unsafe_store[width=4](idx, _dfm_f32_to_e5m2(src.unsafe_load[width=4](idx).cast[DType.float32]()))
        else:
            var i = idx
            while i < lim:
                dst[unsafe_offset=i] = _dfm_f32_to_e5m2(SIMD[DType.float32, 1](src[unsafe_offset=i].cast[DType.float32]()))[0]
                i += 1
    """
    |> String.trim_trailing()
  end

  def emit_gpu_bf16_to_out_helper do
    """
    def _dfm_gpu_bf16_to_out[out_dt: DType](
        src: Pointer[BFloat16, MutAnyOrigin],
        dst: Pointer[Scalar[out_dt], MutAnyOrigin],
        n: Int64,
    ):
        var idx = Int(block_idx.x * block_dim.x + thread_idx.x) * 4
        var lim = Int(n)
        if idx + 4 <= lim:
            var vf = src.unsafe_load[width=4](idx).cast[DType.float32]()
            comptime if out_dt == DType.float8_e4m3fn:
                dst.unsafe_store[width=4](idx, bitcast[out_dt, 4](_dfm_f32_to_e4m3(vf)))
            elif out_dt == DType.float8_e5m2:
                dst.unsafe_store[width=4](idx, bitcast[out_dt, 4](_dfm_f32_to_e5m2(vf)))
            else:
                dst.unsafe_store[width=4](idx, vf.cast[out_dt]())
        else:
            var i = idx
            while i < lim:
                var sf = src[unsafe_offset=i].cast[DType.float32]()
                comptime if out_dt == DType.float8_e4m3fn:
                    dst[unsafe_offset=i] = bitcast[out_dt, 1](_dfm_f32_to_e4m3(sf))
                elif out_dt == DType.float8_e5m2:
                    dst[unsafe_offset=i] = bitcast[out_dt, 1](_dfm_f32_to_e5m2(sf))
                else:
                    dst[unsafe_offset=i] = sf.cast[out_dt]()
                i += 1
    """
    |> String.trim_trailing()
  end

  def emit_gpu_bf16_to_e5m2_helper do
    """
    def _dfm_gpu_bf16_to_e5m2(
        src: Pointer[BFloat16, MutAnyOrigin],
        dst: Pointer[Float8_e5m2, MutAnyOrigin],
        n: Int64,
    ):
        var idx = Int(block_idx.x * block_dim.x + thread_idx.x) * 4
        var lim = Int(n)
        if idx + 4 <= lim:
            dst.unsafe_store[width=4](idx, _dfm_f32_to_e5m2(src.unsafe_load[width=4](idx).cast[DType.float32]()))
        else:
            var i = idx
            while i < lim:
                dst[unsafe_offset=i] = _dfm_f32_to_e5m2(SIMD[DType.float32, 1](src[unsafe_offset=i].cast[DType.float32]()))[0]
                i += 1
    """
    |> String.trim_trailing()
  end

  def emit_gpu_small_n_gemv_nt_helper do
    """
    def _dfm_gpu_small_n_gemv_nt[LT: DType, RT: DType](
        x_ptr: Pointer[Scalar[LT], MutAnyOrigin],
        w_ptr: Pointer[Scalar[RT], MutAnyOrigin],
        out_ptr: Pointer[Float32, MutAnyOrigin],
        m_total: Int64,
        n_out: Int32,
        k_in: Int64,
    ):
        comptime NWARPS = 128 // WARP_SIZE
        var tid = Int(thread_idx.x)
        var wid = tid // WARP_SIZE
        var lid = Int(lane_id())
        var n_idx = Int(block_idx.x) * NWARPS + wid
        var m_i = Int(m_total)
        var n_i = Int(n_out)
        if n_idx >= n_i:
            return
        var k_i = Int(k_in)
        var w_base = n_idx * k_i
        var m_base = Int(block_idx.y) * 4
        var m_stride = Int(grid_dim.y) * 4
        while m_base < m_i:
            var r1 = m_base + 1 < m_i
            var r2 = m_base + 2 < m_i
            var r3 = m_base + 3 < m_i
            var x0_base = m_base * k_i
            var x1_base = (m_base + 1) * k_i
            var x2_base = (m_base + 2) * k_i
            var x3_base = (m_base + 3) * k_i
            var a0 = Float32(0.0)
            var a1 = Float32(0.0)
            var a2 = Float32(0.0)
            var a3 = Float32(0.0)
            if (k_i & 3) == 0:
                var k = lid * 4
                while k < k_i:
                    var wv = w_ptr.unsafe_load[width=4](w_base + k).cast[DType.float32]()
                    a0 += (x_ptr.unsafe_load[width=4](x0_base + k).cast[DType.float32]() * wv).reduce_add()
                    if r1:
                        a1 += (x_ptr.unsafe_load[width=4](x1_base + k).cast[DType.float32]() * wv).reduce_add()
                    if r2:
                        a2 += (x_ptr.unsafe_load[width=4](x2_base + k).cast[DType.float32]() * wv).reduce_add()
                    if r3:
                        a3 += (x_ptr.unsafe_load[width=4](x3_base + k).cast[DType.float32]() * wv).reduce_add()
                    k += WARP_SIZE * 4
            else:
                var k = lid
                while k < k_i:
                    var wv = Float32(w_ptr[unsafe_offset=w_base + k])
                    a0 += Float32(x_ptr[unsafe_offset=x0_base + k]) * wv
                    if r1:
                        a1 += Float32(x_ptr[unsafe_offset=x1_base + k]) * wv
                    if r2:
                        a2 += Float32(x_ptr[unsafe_offset=x2_base + k]) * wv
                    if r3:
                        a3 += Float32(x_ptr[unsafe_offset=x3_base + k]) * wv
                    k += WARP_SIZE
            var s0 = warp_sum(a0)
            if lid == 0:
                out_ptr[unsafe_offset=m_base * n_i + n_idx] = s0
            if r1:
                var s1 = warp_sum(a1)
                if lid == 0:
                    out_ptr[unsafe_offset=(m_base + 1) * n_i + n_idx] = s1
            if r2:
                var s2 = warp_sum(a2)
                if lid == 0:
                    out_ptr[unsafe_offset=(m_base + 2) * n_i + n_idx] = s2
            if r3:
                var s3 = warp_sum(a3)
                if lid == 0:
                    out_ptr[unsafe_offset=(m_base + 3) * n_i + n_idx] = s3
            m_base += m_stride
    """
    |> String.trim_trailing()
  end

  def emit_gpu_small_n_gemm_helper do
    """
    def _dfm_gpu_small_n_gemm[LT: DType, RT: DType, TB: Bool](
        x_ptr: Pointer[Scalar[LT], MutAnyOrigin],
        w_ptr: Pointer[Scalar[RT], MutAnyOrigin],
        out_ptr: Pointer[Float32, MutAnyOrigin],
        m_total: Int64,
        n_out: Int32,
        k_in: Int64,
    ):
        comptime BM = 16
        comptime BN = 32
        comptime BK = 32
        comptime S_STRIDE = 33
        var sa = stack_allocation[BM * S_STRIDE, Float32, address_space=AddressSpace.shared]()
        var sb = stack_allocation[BN * S_STRIDE, Float32, address_space=AddressSpace.shared]()

        var tid = Int(thread_idx.x)
        var n_blk = Int(block_idx.x) * BN
        var m_i = Int(m_total)
        var n_i = Int(n_out)
        var k_i = Int(k_in)
        if n_blk >= n_i:
            return

        var ar = tid >> 3
        var ac = (tid & 7) * 4
        var tm = tid >> 4
        var tn = tid & 15
        var k_vec_ok = (k_i & 3) == 0

        var m_blk = Int(block_idx.y) * BM
        var m_stride = Int(grid_dim.y) * BM
        while m_blk < m_i:
            var c00 = Float32(0.0)
            var c01 = Float32(0.0)
            var c10 = Float32(0.0)
            var c11 = Float32(0.0)

            var k0 = 0
            while k0 < k_i:
                var gm = m_blk + ar
                var sa_off = ar * S_STRIDE + ac
                if gm < m_i and k_vec_ok and k0 + ac + 4 <= k_i:
                    var av = x_ptr.unsafe_load[width=4](gm * k_i + k0 + ac).cast[DType.float32]()
                    comptime for j in range(4):
                        sa[unsafe_offset=sa_off + j] = av[j]
                else:
                    comptime for j in range(4):
                        var gk = k0 + ac + j
                        sa[unsafe_offset=sa_off + j] = Float32(x_ptr[unsafe_offset=gm * k_i + gk]) if (gm < m_i and gk < k_i) else Float32(0.0)

                comptime for bi in range(2):
                    var br = ar + bi * 16
                    var gn = n_blk + br
                    var sb_off = br * S_STRIDE + ac
                    comptime if TB:
                        if gn < n_i and k_vec_ok and k0 + ac + 4 <= k_i:
                            var bv = w_ptr.unsafe_load[width=4](gn * k_i + k0 + ac).cast[DType.float32]()
                            comptime for j in range(4):
                                sb[unsafe_offset=sb_off + j] = bv[j]
                        else:
                            comptime for j in range(4):
                                var gk = k0 + ac + j
                                sb[unsafe_offset=sb_off + j] = Float32(w_ptr[unsafe_offset=gn * k_i + gk]) if (gn < n_i and gk < k_i) else Float32(0.0)
                    else:
                        comptime for j in range(4):
                            var gk = k0 + ac + j
                            sb[unsafe_offset=sb_off + j] = Float32(w_ptr[unsafe_offset=gk * n_i + gn]) if (gn < n_i and gk < k_i) else Float32(0.0)

                barrier()

                var a0_row = tm * S_STRIDE
                var a1_row = (tm + 8) * S_STRIDE
                var b0_row = tn * S_STRIDE
                var b1_row = (tn + 16) * S_STRIDE
                for kk in range(BK):
                    var a0 = sa[unsafe_offset=a0_row + kk]
                    var a1 = sa[unsafe_offset=a1_row + kk]
                    var b0 = sb[unsafe_offset=b0_row + kk]
                    var b1 = sb[unsafe_offset=b1_row + kk]
                    c00 += a0 * b0
                    c01 += a0 * b1
                    c10 += a1 * b0
                    c11 += a1 * b1
                barrier()
                k0 += BK

            var r0 = m_blk + tm
            var r1 = r0 + 8
            var col0 = n_blk + tn
            var col1 = col0 + 16
            if r0 < m_i:
                if col0 < n_i:
                    out_ptr[unsafe_offset=r0 * n_i + col0] = c00
                if col1 < n_i:
                    out_ptr[unsafe_offset=r0 * n_i + col1] = c01
            if r1 < m_i:
                if col0 < n_i:
                    out_ptr[unsafe_offset=r1 * n_i + col0] = c10
                if col1 < n_i:
                    out_ptr[unsafe_offset=r1 * n_i + col1] = c11
            m_blk += m_stride
    """
    |> String.trim_trailing()
  end

  def emit_gpu_small_n_gemm_apple_m5_helper do
    """
    def _dfm_gpu_small_n_gemm_apple_m5[DT: DType, TB: Bool](
        x_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        w_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        out_ptr: Pointer[Float32, MutAnyOrigin],
        m_total: Int64,
        n_out: Int32,
        k_in: Int64,
    ):
        comptime STRIDE = 40
        var sa = stack_allocation[32 * STRIDE, DT, address_space=AddressSpace.shared]()
        var sb = stack_allocation[32 * STRIDE, DT, address_space=AddressSpace.shared]()

        var tid = Int(thread_idx.x)
        var wid = tid >> 5
        var wm = wid >> 1
        var wn = wid & 1
        var lid = Int(lane_id())
        var rb = ((lid & 7) >> 1) + ((lid & 16) >> 2)
        var cb = ((lid & 1) << 2) + (lid & 8)

        var n_blk = Int(block_idx.x) * 32
        var m_i = Int(m_total)
        var n_i = Int(n_out)
        var k_i = Int(k_in)
        if n_blk >= n_i:
            return

        var ar = tid >> 2
        var ac = (tid & 3) * 8
        var gn = n_blk + ar
        var sm_off = ar * STRIDE + ac
        var k_vec_ok = (k_i & 3) == 0

        var sa_r0 = (wm * 16 + rb) * STRIDE + cb
        var sa_r1 = (wm * 16 + rb + 8) * STRIDE + cb
        var sb_r0 = (wn * 16 + rb) * STRIDE + cb
        var sb_r1 = (wn * 16 + rb + 8) * STRIDE + cb

        var m_blk = Int(block_idx.y) * 32
        var m_stride = Int(grid_dim.y) * 32
        while m_blk < m_i:
            var gm = m_blk + ar
            var c0 = SIMD[DType.float32, 8](0.0)
            var k0 = 0
            while k0 < k_i:
                if gm < m_i and k_vec_ok and k0 + ac + 8 <= k_i:
                    var a_base = gm * k_i + k0 + ac
                    sa.unsafe_store[width=4](sm_off, x_ptr.unsafe_load[width=4](a_base))
                    sa.unsafe_store[width=4](sm_off + 4, x_ptr.unsafe_load[width=4](a_base + 4))
                else:
                    comptime for j in range(8):
                        var gk = k0 + ac + j
                        sa[unsafe_offset=sm_off + j] = x_ptr[unsafe_offset=gm * k_i + gk] if (gm < m_i and gk < k_i) else Scalar[DT](0.0)

                comptime if TB:
                    if gn < n_i and k_vec_ok and k0 + ac + 8 <= k_i:
                        var b_base = gn * k_i + k0 + ac
                        sb.unsafe_store[width=4](sm_off, w_ptr.unsafe_load[width=4](b_base))
                        sb.unsafe_store[width=4](sm_off + 4, w_ptr.unsafe_load[width=4](b_base + 4))
                    else:
                        comptime for j in range(8):
                            var gk = k0 + ac + j
                            sb[unsafe_offset=sm_off + j] = w_ptr[unsafe_offset=gn * k_i + gk] if (gn < n_i and gk < k_i) else Scalar[DT](0.0)
                else:
                    comptime for j in range(8):
                        var gk = k0 + ac + j
                        sb[unsafe_offset=sm_off + j] = w_ptr[unsafe_offset=gk * n_i + gn] if (gn < n_i and gk < k_i) else Scalar[DT](0.0)

                barrier()

                comptime for ks in range(2):
                    var ko = ks * 16
                    var af = sa.unsafe_load[width=4](sa_r0 + ko).join(
                             sa.unsafe_load[width=4](sa_r1 + ko))
                    var bf = sb.unsafe_load[width=4](sb_r0 + ko).join(
                             sb.unsafe_load[width=4](sb_r1 + ko))
                    _mma_apple_transposable(c0, af, bf, c0, False, True)
                barrier()
                k0 += 32

            var r0 = m_blk + wm * 16 + rb
            var r1 = r0 + 8
            var col = n_blk + wn * 16 + cb
            if r0 < m_i:
                var off = r0 * n_i + col
                if (off & 3) == 0 and col + 3 < n_i:
                    out_ptr.unsafe_store[width=4](off, c0.slice[4, offset=0]())
                else:
                    for j in range(4):
                        if col + j < n_i:
                            out_ptr[unsafe_offset=off + j] = c0[j]
            if r1 < m_i:
                var off = r1 * n_i + col
                if (off & 3) == 0 and col + 3 < n_i:
                    out_ptr.unsafe_store[width=4](off, c0.slice[4, offset=4]())
                else:
                    for j in range(4):
                        if col + j < n_i:
                            out_ptr[unsafe_offset=off + j] = c0[4 + j]
            m_blk += m_stride
    """
    |> String.trim_trailing()
  end

  def emit_gpu_topk_helpers do
    """
    @always_inline
    def _dfm_topk_better[CT: DType, IS_FLOAT: Bool](
        va: Scalar[CT], ia: Int32, vb: Scalar[CT], ib: Int32
    ) -> Bool:
        if ib < Int32(0):
            return ia >= Int32(0)
        if ia < Int32(0):
            return False
        comptime if IS_FLOAT:
            var an = isnan(va)
            var bn = isnan(vb)
            if an != bn:
                return an
            if an:
                return ia < ib
        if va != vb:
            return va > vb
        return ia < ib

    def _dfm_gpu_topk_warp[
        IT: DType,
        CT: DType,
        VT: DType,
        IS_FLOAT: Bool,
        K_VAL: Int,
        NORM_MODE: Int,
        MAX_PER_LANE: Int,
    ](
        in_ptr: Pointer[Scalar[IT], MutAnyOrigin],
        out_v_ptr: Pointer[Scalar[VT], MutAnyOrigin],
        out_i_ptr: Pointer[Int32, MutAnyOrigin],
        rows: Int64,
        cols: Int32,
    ):
        comptime NWARPS = 128 // WARP_SIZE
        var tid = Int(thread_idx.x)
        var wid = tid // WARP_SIZE
        var lid = Int(lane_id())
        var rows_i = Int(rows)
        var cols_i = Int(cols)
        var row = Int(block_idx.x) * NWARPS + wid
        var row_stride = Int(grid_dim.x) * NWARPS
        while row < rows_i:
            var base = row * cols_i

            var v0 = Scalar[CT](0)
            var v1 = Scalar[CT](0)
            var v2 = Scalar[CT](0)
            var v3 = Scalar[CT](0)
            var v4 = Scalar[CT](0)
            var v5 = Scalar[CT](0)
            var v6 = Scalar[CT](0)
            var v7 = Scalar[CT](0)
            var mask = UInt32(0)

            if lid < cols_i:
                v0 = Scalar[CT](in_ptr[unsafe_offset=base + lid])
                mask |= UInt32(1)
            comptime if MAX_PER_LANE >= 2:
                if lid + WARP_SIZE < cols_i:
                    v1 = Scalar[CT](in_ptr[unsafe_offset=base + lid + WARP_SIZE])
                    mask |= UInt32(2)
            comptime if MAX_PER_LANE >= 3:
                if lid + 2 * WARP_SIZE < cols_i:
                    v2 = Scalar[CT](in_ptr[unsafe_offset=base + lid + 2 * WARP_SIZE])
                    mask |= UInt32(4)
            comptime if MAX_PER_LANE >= 4:
                if lid + 3 * WARP_SIZE < cols_i:
                    v3 = Scalar[CT](in_ptr[unsafe_offset=base + lid + 3 * WARP_SIZE])
                    mask |= UInt32(8)
            comptime if MAX_PER_LANE >= 5:
                if lid + 4 * WARP_SIZE < cols_i:
                    v4 = Scalar[CT](in_ptr[unsafe_offset=base + lid + 4 * WARP_SIZE])
                    mask |= UInt32(16)
            comptime if MAX_PER_LANE >= 6:
                if lid + 5 * WARP_SIZE < cols_i:
                    v5 = Scalar[CT](in_ptr[unsafe_offset=base + lid + 5 * WARP_SIZE])
                    mask |= UInt32(32)
            comptime if MAX_PER_LANE >= 7:
                if lid + 6 * WARP_SIZE < cols_i:
                    v6 = Scalar[CT](in_ptr[unsafe_offset=base + lid + 6 * WARP_SIZE])
                    mask |= UInt32(64)
            comptime if MAX_PER_LANE >= 8:
                if lid + 7 * WARP_SIZE < cols_i:
                    v7 = Scalar[CT](in_ptr[unsafe_offset=base + lid + 7 * WARP_SIZE])
                    mask |= UInt32(128)

            var my_val = Scalar[CT](0)
            var my_idx = Int32(0)

            for r in range(K_VAL):
                var bv = Scalar[CT](0)
                var bi = Int32(-1)
                if (mask & UInt32(1)) != UInt32(0):
                    bv = v0
                    bi = Int32(lid)
                comptime if MAX_PER_LANE >= 2:
                    if (mask & UInt32(2)) != UInt32(0):
                        var c1 = Int32(lid + WARP_SIZE)
                        if _dfm_topk_better[CT, IS_FLOAT](v1, c1, bv, bi):
                            bv = v1
                            bi = c1
                comptime if MAX_PER_LANE >= 3:
                    if (mask & UInt32(4)) != UInt32(0):
                        var c2 = Int32(lid + 2 * WARP_SIZE)
                        if _dfm_topk_better[CT, IS_FLOAT](v2, c2, bv, bi):
                            bv = v2
                            bi = c2
                comptime if MAX_PER_LANE >= 4:
                    if (mask & UInt32(8)) != UInt32(0):
                        var c3 = Int32(lid + 3 * WARP_SIZE)
                        if _dfm_topk_better[CT, IS_FLOAT](v3, c3, bv, bi):
                            bv = v3
                            bi = c3
                comptime if MAX_PER_LANE >= 5:
                    if (mask & UInt32(16)) != UInt32(0):
                        var c4 = Int32(lid + 4 * WARP_SIZE)
                        if _dfm_topk_better[CT, IS_FLOAT](v4, c4, bv, bi):
                            bv = v4
                            bi = c4
                comptime if MAX_PER_LANE >= 6:
                    if (mask & UInt32(32)) != UInt32(0):
                        var c5 = Int32(lid + 5 * WARP_SIZE)
                        if _dfm_topk_better[CT, IS_FLOAT](v5, c5, bv, bi):
                            bv = v5
                            bi = c5
                comptime if MAX_PER_LANE >= 7:
                    if (mask & UInt32(64)) != UInt32(0):
                        var c6 = Int32(lid + 6 * WARP_SIZE)
                        if _dfm_topk_better[CT, IS_FLOAT](v6, c6, bv, bi):
                            bv = v6
                            bi = c6
                comptime if MAX_PER_LANE >= 8:
                    if (mask & UInt32(128)) != UInt32(0):
                        var c7 = Int32(lid + 7 * WARP_SIZE)
                        if _dfm_topk_better[CT, IS_FLOAT](v7, c7, bv, bi):
                            bv = v7
                            bi = c7

                comptime if WARP_SIZE >= 64:
                    var ov32 = shuffle_down(bv, UInt32(32))
                    var oi32 = shuffle_down(bi, UInt32(32))
                    if _dfm_topk_better[CT, IS_FLOAT](ov32, oi32, bv, bi):
                        bv = ov32
                        bi = oi32
                var ov16 = shuffle_down(bv, UInt32(16))
                var oi16 = shuffle_down(bi, UInt32(16))
                if _dfm_topk_better[CT, IS_FLOAT](ov16, oi16, bv, bi):
                    bv = ov16
                    bi = oi16
                var ov8 = shuffle_down(bv, UInt32(8))
                var oi8 = shuffle_down(bi, UInt32(8))
                if _dfm_topk_better[CT, IS_FLOAT](ov8, oi8, bv, bi):
                    bv = ov8
                    bi = oi8
                var ov4 = shuffle_down(bv, UInt32(4))
                var oi4 = shuffle_down(bi, UInt32(4))
                if _dfm_topk_better[CT, IS_FLOAT](ov4, oi4, bv, bi):
                    bv = ov4
                    bi = oi4
                var ov2 = shuffle_down(bv, UInt32(2))
                var oi2 = shuffle_down(bi, UInt32(2))
                if _dfm_topk_better[CT, IS_FLOAT](ov2, oi2, bv, bi):
                    bv = ov2
                    bi = oi2
                var ov1 = shuffle_down(bv, UInt32(1))
                var oi1 = shuffle_down(bi, UInt32(1))
                if _dfm_topk_better[CT, IS_FLOAT](ov1, oi1, bv, bi):
                    bv = ov1
                    bi = oi1

                var win_v = warp_broadcast(bv)
                var win_i = warp_broadcast(bi)
                if lid == r:
                    my_val = win_v
                    my_idx = win_i
                var diff = win_i - Int32(lid)
                if diff >= Int32(0) and (diff & Int32(WARP_SIZE - 1)) == Int32(0):
                    var slot = UInt32(diff // Int32(WARP_SIZE))
                    mask &= ~(UInt32(1) << slot)

            var out_base = row * K_VAL
            comptime if NORM_MODE == 0:
                if lid < K_VAL:
                    out_v_ptr[unsafe_offset=out_base + lid] = Scalar[VT](my_val)
                    out_i_ptr[unsafe_offset=out_base + lid] = my_idx
            elif NORM_MODE == 1:
                var row_max = Float32(warp_broadcast(my_val))
                var ev = exp(Float32(my_val) - row_max) if lid < K_VAL else Float32(0.0)
                var sum_e = warp_sum(ev)
                if lid < K_VAL:
                    out_v_ptr[unsafe_offset=out_base + lid] = Scalar[VT](ev / sum_e)
                    out_i_ptr[unsafe_offset=out_base + lid] = my_idx
            else:
                var fv = Float32(my_val) if lid < K_VAL else Float32(0.0)
                var sum_v = warp_sum(fv)
                if lid < K_VAL:
                    out_v_ptr[unsafe_offset=out_base + lid] = Scalar[VT](fv / sum_v)
                    out_i_ptr[unsafe_offset=out_base + lid] = my_idx
            row += row_stride

    def _dfm_gpu_topk_block[
        IT: DType,
        CT: DType,
        VT: DType,
        IS_FLOAT: Bool,
        K_VAL: Int,
        NORM_MODE: Int,
    ](
        in_ptr: Pointer[Scalar[IT], MutAnyOrigin],
        out_v_ptr: Pointer[Scalar[VT], MutAnyOrigin],
        out_i_ptr: Pointer[Int32, MutAnyOrigin],
        rows: Int64,
        cols: Int32,
    ):
        var s_val = stack_allocation[256, CT, address_space=AddressSpace.shared]()
        var s_idx = stack_allocation[256, Int32, address_space=AddressSpace.shared]()
        var s_ov = stack_allocation[32, CT, address_space=AddressSpace.shared]()
        var s_oi = stack_allocation[32, Int32, address_space=AddressSpace.shared]()

        var rows_i = Int(rows)
        var tid = Int(thread_idx.x)
        var cols_i = Int(cols)
        var row = Int(block_idx.x)
        var row_stride = Int(grid_dim.x)
        while row < rows_i:
            var base = row * cols_i

            var prev_v = Scalar[CT](0)
            var prev_i = Int32(-1)

            for r in range(K_VAL):
                var bv = Scalar[CT](0)
                var bi = Int32(-1)
                var c = tid
                while c < cols_i:
                    var v = Scalar[CT](in_ptr[unsafe_offset=base + c])
                    var ci = Int32(c)
                    if r == 0 or _dfm_topk_better[CT, IS_FLOAT](prev_v, prev_i, v, ci):
                        if _dfm_topk_better[CT, IS_FLOAT](v, ci, bv, bi):
                            bv = v
                            bi = ci
                    c += 256
                s_val[unsafe_offset=tid] = bv
                s_idx[unsafe_offset=tid] = bi
                barrier()

                var step = 128
                while step > 0:
                    if tid < step:
                        var ov = s_val[unsafe_offset=tid + step]
                        var oi = s_idx[unsafe_offset=tid + step]
                        if _dfm_topk_better[CT, IS_FLOAT](ov, oi, s_val[unsafe_offset=tid], s_idx[unsafe_offset=tid]):
                            s_val[unsafe_offset=tid] = ov
                            s_idx[unsafe_offset=tid] = oi
                    barrier()
                    step >>= 1

                prev_v = s_val[unsafe_offset=0]
                prev_i = s_idx[unsafe_offset=0]
                if tid == 0:
                    s_ov[unsafe_offset=r] = prev_v
                    s_oi[unsafe_offset=r] = prev_i
                barrier()

            var out_base = row * K_VAL
            comptime if NORM_MODE == 0:
                if tid < K_VAL:
                    out_v_ptr[unsafe_offset=out_base + tid] = Scalar[VT](s_ov[unsafe_offset=tid])
                    out_i_ptr[unsafe_offset=out_base + tid] = s_oi[unsafe_offset=tid]
            elif NORM_MODE == 1:
                if tid == 0:
                    var row_max = Float32(s_ov[unsafe_offset=0])
                    var sum_e = Float32(0.0)
                    for r in range(K_VAL):
                        var ev = exp(Float32(s_ov[unsafe_offset=r]) - row_max)
                        s_val[unsafe_offset=r] = Scalar[CT](ev)
                        sum_e += ev
                    for r in range(K_VAL):
                        out_v_ptr[unsafe_offset=out_base + r] = Scalar[VT](Float32(s_val[unsafe_offset=r]) / sum_e)
                        out_i_ptr[unsafe_offset=out_base + r] = s_oi[unsafe_offset=r]
            else:
                if tid == 0:
                    var sum_v = Float32(0.0)
                    for r in range(K_VAL):
                        sum_v += Float32(s_ov[unsafe_offset=r])
                    for r in range(K_VAL):
                        out_v_ptr[unsafe_offset=out_base + r] = Scalar[VT](Float32(s_ov[unsafe_offset=r]) / sum_v)
                        out_i_ptr[unsafe_offset=out_base + r] = s_oi[unsafe_offset=r]
            barrier()
            row += row_stride
    """
    |> String.trim_trailing()
  end

  def emit_gpu_weighted_combine_helper do
    """
    def _dfm_gpu_weighted_combine[
        XT: DType,
        WT: DType,
        RT: DType,
        OT: DType,
        GT: DType,
        HAS_RES: Bool,
        RG_MODE: Int,
        RG_BCAST: Bool,
        RG_ROUND: Bool,
        ROUND_ACC: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[Scalar[WT], MutAnyOrigin],
        res_ptr: Pointer[Scalar[RT], MutAnyOrigin],
        rg_ptr: Pointer[Scalar[GT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[OT], MutAnyOrigin],
        m_outer: Int32,
        k_dim: Int32,
        d_dim: Int32,
    ):
        var col = (Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)) * 4
        var d_i = Int(d_dim)
        if col >= d_i:
            return
        var m_i = Int(m_outer)
        var k_i = Int(k_dim)
        var m = Int(block_idx.y)
        var vec_ok = (d_i & 3) == 0 and col + 4 <= d_i
        while m < m_i:
            var w_base = m * k_i
            var x_base = w_base * d_i + col
            var o_off = m * d_i + col
            var gb_s = Float32(1.0)
            comptime if HAS_RES and RG_MODE != 0 and RG_BCAST:
                gb_s = Float32(rg_ptr[unsafe_offset=m])
                comptime if RG_MODE == 2:
                    gb_s = Float32(1.0) / (Float32(1.0) + exp(-gb_s))
                    comptime if RG_ROUND:
                        gb_s = Float32(Scalar[GT](gb_s))
            if vec_ok:
                var acc = SIMD[DType.float32, 4](0.0)
                for k in range(k_i):
                    var wv = Float32(w_ptr[unsafe_offset=w_base + k])
                    acc += x_ptr.unsafe_load[width=4](x_base + k * d_i).cast[DType.float32]() * wv
                comptime if HAS_RES:
                    var rv = res_ptr.unsafe_load[width=4](o_off).cast[DType.float32]()
                    comptime if RG_MODE != 0:
                        var gv = SIMD[DType.float32, 4](gb_s)
                        comptime if not RG_BCAST:
                            gv = rg_ptr.unsafe_load[width=4](o_off).cast[DType.float32]()
                            comptime if RG_MODE == 2:
                                gv = SIMD[DType.float32, 4](1.0) / (SIMD[DType.float32, 4](1.0) + exp(-gv))
                                comptime if RG_ROUND:
                                    gv = gv.cast[GT]().cast[DType.float32]()
                        rv = rv * gv
                        comptime if RG_ROUND:
                            rv = rv.cast[RT]().cast[DType.float32]()
                    comptime if ROUND_ACC:
                        acc = acc.cast[OT]().cast[DType.float32]()
                    acc += rv
                out_ptr.unsafe_store[width=4](o_off, acc.cast[OT]())
            else:
                for j in range(4):
                    var c = col + j
                    if c < d_i:
                        var acc = Float32(0.0)
                        for k in range(k_i):
                            var wv = Float32(w_ptr[unsafe_offset=w_base + k])
                            acc += Float32(x_ptr[unsafe_offset=x_base + k * d_i + j]) * wv
                        comptime if HAS_RES:
                            var rv = Float32(res_ptr[unsafe_offset=o_off + j])
                            comptime if RG_MODE != 0:
                                var gv = gb_s
                                comptime if not RG_BCAST:
                                    gv = Float32(rg_ptr[unsafe_offset=o_off + j])
                                    comptime if RG_MODE == 2:
                                        gv = Float32(1.0) / (Float32(1.0) + exp(-gv))
                                        comptime if RG_ROUND:
                                            gv = Float32(Scalar[GT](gv))
                                rv = rv * gv
                                comptime if RG_ROUND:
                                    rv = Float32(Scalar[RT](rv))
                            comptime if ROUND_ACC:
                                acc = Float32(Scalar[OT](acc))
                            acc += rv
                        out_ptr[unsafe_offset=o_off + j] = Scalar[OT](acc)
            m += Int(grid_dim.y)
    """
    |> String.trim_trailing()
  end

  defdelegate emit_gpu_flash_decode_split_helper(), to: DarkFlameMaster.Codegen.GPU.LibAttention

  defdelegate emit_gpu_flash_decode_gqa_split_helper(),
    to: DarkFlameMaster.Codegen.GPU.LibAttention

  defdelegate emit_gpu_flash_decode_combine_helper(), to: DarkFlameMaster.Codegen.GPU.LibAttention

  defdelegate emit_gpu_flash_prefill_apple_m5_helper(),
    to: DarkFlameMaster.Codegen.GPU.LibAttention
end
