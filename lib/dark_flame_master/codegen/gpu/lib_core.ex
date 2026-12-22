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
        var s_ov = stack_allocation[16, CT, address_space=AddressSpace.shared]()
        var s_oi = stack_allocation[16, Int32, address_space=AddressSpace.shared]()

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
        HAS_RES: Bool,
    ](
        x_ptr: Pointer[Scalar[XT], MutAnyOrigin],
        w_ptr: Pointer[Scalar[WT], MutAnyOrigin],
        res_ptr: Pointer[Scalar[RT], MutAnyOrigin],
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
            if vec_ok:
                var acc = SIMD[DType.float32, 4](0.0)
                for k in range(k_i):
                    var wv = Float32(w_ptr[unsafe_offset=w_base + k])
                    acc += x_ptr.unsafe_load[width=4](x_base + k * d_i).cast[DType.float32]() * wv
                comptime if HAS_RES:
                    acc += res_ptr.unsafe_load[width=4](o_off).cast[DType.float32]()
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
                            acc += Float32(res_ptr[unsafe_offset=o_off + j])
                        out_ptr[unsafe_offset=o_off + j] = Scalar[OT](acc)
            m += Int(grid_dim.y)
    """
    |> String.trim_trailing()
  end
end
