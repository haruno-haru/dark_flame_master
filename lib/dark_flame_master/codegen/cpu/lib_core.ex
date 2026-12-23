defmodule DarkFlameMaster.Codegen.CPU.LibCore do
  @moduledoc false

  alias DarkFlameMaster.Graph

  @doc false
  def emit_cpu_buf_helper do
    """
    def _dfm_cpu_alloc_addr(nbytes: Int, zero_init: Bool = False) -> Int:
        if nbytes < 0:
            return 0
        var sz = nbytes if nbytes > 0 else 1
        var out_ptr = stack_allocation[1, Int]()
        out_ptr[unsafe_offset=0] = 0
        var rc = external_call["posix_memalign", c_int](out_ptr, Int(64), sz)
        if rc != 0:
            return 0
        var addr = out_ptr[unsafe_offset=0]
        if addr == 0:
            return 0
        if zero_init:
            _ = external_call["memset", Pointer[UInt8, MutAnyOrigin]](Pointer[UInt8, MutAnyOrigin](unsafe_from_address=addr), c_int(0), sz)
        return addr

    def _dfm_cpu_alloc_elems[T: AnyType](count: Int, zero_init: Bool = False) -> Int:
        if count < 0:
            return 0
        var n = count if count > 0 else 1
        comptime elem_bytes = size_of[T]()
        if elem_bytes > 0 and n > Int.max // elem_bytes:
            return 0
        return _dfm_cpu_alloc_addr(n * elem_bytes, zero_init)

    def _dfm_cpu_free_addr(addr: Int):
        if addr != 0:
            external_call["free", NoneType](Pointer[UInt8, MutAnyOrigin](unsafe_from_address=addr))

    struct _DfmCpuBuf[T: AnyType](Movable):
        var addr: Int

        def __init__(out self):
            self.addr = 0

        def __init__(out self, count: Int, zero_init: Bool = False):
            self.addr = _dfm_cpu_alloc_elems[Self.T](count, zero_init)

        def __init__(out self, *, deinit move: Self):
            self.addr = move.addr

        def __deinit__(deinit self):
            _dfm_cpu_free_addr(self.addr)

        def ptr(self) -> Pointer[Self.T, MutAnyOrigin]:
            return Pointer[Self.T, MutAnyOrigin](unsafe_from_address=self.addr)
    """
    |> String.trim_trailing()
  end

  @doc false
  def pick_chk_prefix(graph) do
    custom_sources =
      Graph.all_stages(graph)
      |> Enum.flat_map(fn
        {:custom_kernel, %{spec: %{cpu: cpu_src}}} when is_binary(cpu_src) -> [cpu_src]
        _ -> []
      end)

    pick_free_prefix("_dfm_ws_chk_", custom_sources, 0)
  end

  defp pick_free_prefix(base, custom_sources, idx) do
    cand = if idx == 0, do: base, else: "#{base}#{idx}_"

    if Enum.any?(custom_sources, &String.contains?(&1, cand)) do
      pick_free_prefix(base, custom_sources, idx + 1)
    else
      cand
    end
  end

  @doc false
  def emit_cpu_checked_math_helpers(p) do
    """
    @always_inline
    def #{p}add(a: Int, b: Int) -> Int:
        if a == Int.min or b == Int.min:
            return Int.min
        if b > 0 and a > Int.max - b:
            return Int.min
        if b < 0 and a <= Int.min - b:
            return Int.min
        return a + b

    @always_inline
    def #{p}mul(a: Int, b: Int) -> Int:
        if a == Int.min or b == Int.min:
            return Int.min
        if a == 0 or b == 0:
            return 0
        var aa = -a if a < 0 else a
        var ab = -b if b < 0 else b
        if aa > Int.max // ab:
            return Int.min
        var prod = aa * ab
        return -prod if ((a < 0) != (b < 0)) else prod

    @always_inline
    def #{p}prod(*dims: Int) -> Int:
        var has_zero = False
        for i in range(len(dims)):
            var d = dims[i]
            if d == Int.min or d < 0:
                return Int.min
            if d == 0:
                has_zero = True
        if has_zero:
            return 0
        var acc = 1
        for i in range(len(dims)):
            acc = #{p}mul(acc, dims[i])
        return acc

    @always_inline
    def #{p}div(n: Int, den: Int) -> Int:
        if n == Int.min or den <= 0:
            return Int.min
        return n // den

    @always_inline
    def #{p}cdiv(n: Int, den: Int) -> Int:
        if n == Int.min or den <= 0:
            return Int.min
        var q = n // den
        return q + 1 if (n % den) != 0 else q

    @always_inline
    def #{p}align(n: Int, align: Int) -> Int:
        if n == Int.min or align <= 0:
            return Int.min
        if n <= 0:
            return 0
        var q = n // align
        var c = q + 1 if (n % align) != 0 else q
        if c > Int.max // align:
            return Int.min
        return c * align

    @always_inline
    def #{p}max(a: Int, b: Int) -> Int:
        if a == Int.min or b == Int.min:
            return Int.min
        return max(a, b)

    @always_inline
    def #{p}size(x: Int) -> Int:
        if x == Int.min or x < 0:
            return -1
        return x
    """
    |> String.trim_trailing()
  end

  @doc false
  def emit_cpu_par_range_helper do
    """
    comptime _DfmParCb = def(Int64, Int64, Pointer[Int64, MutAnyOrigin]) thin -> None
    comptime _DfmParRangeFn = def(Int64, Int64, Int64, Int64, Int64, Pointer[Int64, MutAnyOrigin]) thin -> None

    def _dfm_cpu_par_range(
        par_fn_addr: Int,
        par_ctx_addr: Int,
        total_items: Int,
        chunk_size: Int,
        nthreads: Int,
        cb: _DfmParCb,
        arg: Pointer[Int64, MutAnyOrigin],
    ):
        if total_items <= 0:
            return
        if nthreads <= 1 or total_items <= chunk_size or par_fn_addr == 0:
            cb(0, Int64(total_items), arg)
            return
        var slot = par_fn_addr
        var pf = Pointer(to=slot).unsafe_bitcast[_DfmParRangeFn]()[]
        var cb_slot = cb
        var cb_addr = Pointer(to=cb_slot).unsafe_bitcast[Int]()[]
        pf(Int64(par_ctx_addr), Int64(total_items), Int64(chunk_size), Int64(nthreads), Int64(cb_addr), arg)
        _ = slot
        _ = cb_slot
    """
    |> String.trim_trailing()
  end

  @doc false
  def emit_cpu_par_copy_helper do
    """
    @no_inline
    def _dfm_cpu_par_copy(
        dst: Pointer[UInt8, MutAnyOrigin],
        src: Pointer[UInt8, MutAnyOrigin],
        nbytes: Int,
        max_nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ):
        var dst_addr = Int(dst)
        var src_addr = Int(src)
        if nbytes <= 0 or dst_addr == src_addr:
            return
        var du = UInt64(dst_addr)
        var su = UInt64(src_addr)
        var nu = UInt64(nbytes)
        var disjoint = (du - su >= nu) if du > su else (su - du >= nu)
        if disjoint and nbytes >= 131072 and max_nw > 1 and par_fn != 0:
            var active_nw = min(max_nw, max(1, nbytes // 32768))
            var chunk = max(32768, ((nbytes // active_nw) + 63) & ~63)
            var ca = stack_allocation[2, Int64]()
            ca[unsafe_offset=0] = Int64(dst_addr)
            ca[unsafe_offset=1] = Int64(src_addr)
            var ca_p = ca.unsafe_origin_cast[MutAnyOrigin]()

            def _copy_cb(s64: Int64, e64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                var d = Int(ua[unsafe_offset=0])
                var s = Int(ua[unsafe_offset=1])
                var off = Int(s64)
                var len_b = Int(e64 - s64)
                if len_b > 0:
                    _ = external_call["memmove", Int](d + off, s + off, len_b)

            _dfm_cpu_par_range(par_fn, par_ctx, nbytes, chunk, active_nw, _copy_cb, ca_p)
        else:
            _ = external_call["memmove", Int](dst_addr, src_addr, nbytes)
    """
    |> String.trim_trailing()
  end

  @doc false
  def emit_cpu_cumulative_scan_helper do
    """
    @inline(.always)
    def _dfm_cpu_scan_comb[dt: DType, out_dt: DType, W: SIMDLength, scan_op: Int](
        a: SIMD[dt, W],
        b: SIMD[dt, W],
    ) -> SIMD[dt, W]:
        comptime if scan_op == 0:
            var r = a + b
            comptime if dt != out_dt and (out_dt == DType.float16 or out_dt == DType.bfloat16):
                return r.cast[out_dt]().cast[dt]()
            elif dt != out_dt and out_dt.is_floating_point():
                var ov = r.cast[out_dt]()
                return (ov - ov).ne(SIMD[out_dt, W](0)).select(ov.cast[dt](), r)
            return r
        elif scan_op == 1:
            var r = a * b
            comptime if dt != out_dt and (out_dt == DType.float16 or out_dt == DType.bfloat16):
                return r.cast[out_dt]().cast[dt]()
            elif dt != out_dt and out_dt.is_floating_point():
                var ov = r.cast[out_dt]()
                var snap = (ov - ov).ne(SIMD[out_dt, W](0)) | ov.eq(SIMD[out_dt, W](0))
                return snap.select(ov.cast[dt](), r)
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

    @no_inline
    def _dfm_cpu_cumulative_scan[dtype: DType, scan_op: Int, reverse: Bool](
        in_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        out_ptr: Pointer[Scalar[dtype], MutAnyOrigin],
        outer: Int,
        scan_len: Int,
        inner: Int,
        max_nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ):
        if outer <= 0 or scan_len <= 0 or inner <= 0:
            return
        comptime acc_dt = DType.float64 if (dtype == DType.float32 and scan_op == 0) else (DType.float32 if (dtype == DType.float16 or dtype == DType.bfloat16) else dtype)
        comptime W = simd_width_of[acc_dt]() * 2
        var total_elems = outer * scan_len * inner
        if inner == 1:
            def _scan_outer_cb(s64: Int64, e64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                var inp = Pointer[Scalar[dtype], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                var outp = Pointer[Scalar[dtype], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                var sl = Int(ua[unsafe_offset=2])
                for o in range(Int(s64), Int(e64)):
                    var base = o * sl
                    comptime if reverse:
                        var idx = base + sl - 1
                        var acc = inp[unsafe_offset=idx].cast[acc_dt]()
                        outp[unsafe_offset=idx] = acc.cast[dtype]()
                        for step in range(1, sl):
                            idx = base + sl - 1 - step
                            var v = inp[unsafe_offset=idx].cast[acc_dt]()
                            acc = _dfm_cpu_scan_comb[acc_dt, dtype, 1, scan_op](acc, v)
                            outp[unsafe_offset=idx] = acc.cast[dtype]()
                    else:
                        var acc = inp[unsafe_offset=base].cast[acc_dt]()
                        outp[unsafe_offset=base] = acc.cast[dtype]()
                        for step in range(1, sl):
                            var v = inp[unsafe_offset=base + step].cast[acc_dt]()
                            acc = _dfm_cpu_scan_comb[acc_dt, dtype, 1, scan_op](acc, v)
                            outp[unsafe_offset=base + step] = acc.cast[dtype]()

            var ca = stack_allocation[3, Int64]()
            ca[unsafe_offset=0] = Int64(Int(in_ptr))
            ca[unsafe_offset=1] = Int64(Int(out_ptr))
            ca[unsafe_offset=2] = Int64(scan_len)
            var ca_p = ca.unsafe_origin_cast[MutAnyOrigin]()
            if outer >= 4 and total_elems >= 4096 and max_nw > 1 and par_fn != 0:
                var nw = min(max_nw, outer)
                var chunk = max(1, outer // (nw * 4))
                _dfm_cpu_par_range(par_fn, par_ctx, outer, chunk, nw, _scan_outer_cb, ca_p)
            else:
                _scan_outer_cb(0, Int64(outer), ca_p)
        else:
            def _scan_strided_cb(s64: Int64, e64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                var inp = Pointer[Scalar[dtype], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                var outp = Pointer[Scalar[dtype], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                var sl = Int(ua[unsafe_offset=2])
                var inn = Int(ua[unsafe_offset=3])
                var n_chunks = (inn + W - 1) // W
                for task_id in range(Int(s64), Int(e64)):
                    var o = task_id // n_chunks
                    var ch = task_id % n_chunks
                    var j = ch * W
                    var obase = o * sl * inn
                    if j + W <= inn:
                        comptime if reverse:
                            var first = obase + (sl - 1) * inn + j
                            var acc_v = inp.unsafe_load[width=W](first).cast[acc_dt]()
                            outp.unsafe_store[width=W](first, acc_v.cast[dtype]())
                            for step in range(1, sl):
                                var pos = obase + (sl - 1 - step) * inn + j
                                var vv = inp.unsafe_load[width=W](pos).cast[acc_dt]()
                                acc_v = _dfm_cpu_scan_comb[acc_dt, dtype, W, scan_op](acc_v, vv)
                                outp.unsafe_store[width=W](pos, acc_v.cast[dtype]())
                        else:
                            var first = obase + j
                            var acc_v = inp.unsafe_load[width=W](first).cast[acc_dt]()
                            outp.unsafe_store[width=W](first, acc_v.cast[dtype]())
                            for step in range(1, sl):
                                var pos = obase + step * inn + j
                                var vv = inp.unsafe_load[width=W](pos).cast[acc_dt]()
                                acc_v = _dfm_cpu_scan_comb[acc_dt, dtype, W, scan_op](acc_v, vv)
                                outp.unsafe_store[width=W](pos, acc_v.cast[dtype]())
                    else:
                        for jj in range(j, inn):
                            comptime if reverse:
                                var first = obase + (sl - 1) * inn + jj
                                var acc = inp[unsafe_offset=first].cast[acc_dt]()
                                outp[unsafe_offset=first] = acc.cast[dtype]()
                                for step in range(1, sl):
                                    var pos = obase + (sl - 1 - step) * inn + jj
                                    var v = inp[unsafe_offset=pos].cast[acc_dt]()
                                    acc = _dfm_cpu_scan_comb[acc_dt, dtype, 1, scan_op](acc, v)
                                    outp[unsafe_offset=pos] = acc.cast[dtype]()
                            else:
                                var first = obase + jj
                                var acc = inp[unsafe_offset=first].cast[acc_dt]()
                                outp[unsafe_offset=first] = acc.cast[dtype]()
                                for step in range(1, sl):
                                    var pos = obase + step * inn + jj
                                    var v = inp[unsafe_offset=pos].cast[acc_dt]()
                                    acc = _dfm_cpu_scan_comb[acc_dt, dtype, 1, scan_op](acc, v)
                                    outp[unsafe_offset=pos] = acc.cast[dtype]()

            var n_chunks = (inner + W - 1) // W
            var total_tasks = outer * n_chunks
            var ca = stack_allocation[4, Int64]()
            ca[unsafe_offset=0] = Int64(Int(in_ptr))
            ca[unsafe_offset=1] = Int64(Int(out_ptr))
            ca[unsafe_offset=2] = Int64(scan_len)
            ca[unsafe_offset=3] = Int64(inner)
            var ca_p = ca.unsafe_origin_cast[MutAnyOrigin]()
            if total_tasks >= 4 and total_elems >= 4096 and max_nw > 1 and par_fn != 0:
                var nw = min(max_nw, total_tasks)
                var chunk = max(1, total_tasks // (nw * 4))
                _dfm_cpu_par_range(par_fn, par_ctx, total_tasks, chunk, nw, _scan_strided_cb, ca_p)
            else:
                _scan_strided_cb(0, Int64(total_tasks), ca_p)
    """
    |> String.trim_trailing()
  end

  @doc false
  def emit_cpu_flash_attention_helper do
    """
    def _dfm_cpu_flash_attention[
        DT: DType,
        Q_BSHD: Bool,
        K_BSHD: Bool,
        V_BSHD: Bool,
        O_BSHD: Bool,
        K_TR: Bool,
        CAUSAL: Bool,
        HAS_MASK: Bool,
        MASK_BATCHED: Bool,
        HAS_BIAS: Bool = False,
        BIAS_DT: DType = DType.float32,
    ](
        q_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        k_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        v_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        mask_ptr: Pointer[UInt8, MutAnyOrigin],
        bias_ptr: Pointer[Scalar[BIAS_DT], MutAnyOrigin],
        out_ptr: Pointer[Scalar[DT], MutAnyOrigin],
        b_sz: Int,
        h_q: Int,
        h_kv: Int,
        s_q: Int,
        s_kv: Int,
        d_dim: Int,
        scale: Float32,
        mb_s: Int,
        mh_s: Int,
        mq_s: Int,
        nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ) -> c_int:
        var total_rows = b_sz * h_q * s_q
        if total_rows <= 0 or d_dim <= 0:
            return 0
        if s_kv <= 0:
            var total_out = total_rows * d_dim
            for idx in range(total_out):
                out_ptr[unsafe_offset=idx] = Scalar[DT](0)
            return 0

        var err_flag = stack_allocation[1, Atomic[Int64]]()
        err_flag.unsafe_write(Atomic[Int64](0))
        var args = stack_allocation[17, Int64]()
        args[unsafe_offset=0] = Int64(Int(q_ptr))
        args[unsafe_offset=1] = Int64(Int(k_ptr))
        args[unsafe_offset=2] = Int64(Int(v_ptr))
        args[unsafe_offset=3] = Int64(Int(mask_ptr))
        args[unsafe_offset=4] = Int64(Int(out_ptr))
        args[unsafe_offset=5] = Int64(h_q)
        args[unsafe_offset=6] = Int64(h_kv)
        args[unsafe_offset=7] = Int64(s_q)
        args[unsafe_offset=8] = Int64(s_kv)
        args[unsafe_offset=9] = Int64(d_dim)
        var sc_bits = Float32(scale)
        args[unsafe_offset=10] = Int64(Pointer(to=sc_bits).unsafe_bitcast[Int32]()[])
        args[unsafe_offset=11] = Int64(h_q // max(1, h_kv))
        args[unsafe_offset=12] = Int64(Int(err_flag))
        args[unsafe_offset=13] = Int64(Int(bias_ptr))
        args[unsafe_offset=14] = Int64(mb_s)
        args[unsafe_offset=15] = Int64(mh_s)
        args[unsafe_offset=16] = Int64(mq_s)
        var args_p = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(args))

        def _fa_worker(rs64: Int64, re64: Int64, a: Pointer[Int64, MutAnyOrigin]):
            comptime W = 8
            comptime LOG2E = Float32(1.4426950408889634)
            var qp = Pointer[Scalar[DT], MutAnyOrigin](unsafe_from_address=Int(a[unsafe_offset=0]))
            var kp = Pointer[Scalar[DT], MutAnyOrigin](unsafe_from_address=Int(a[unsafe_offset=1]))
            var vp = Pointer[Scalar[DT], MutAnyOrigin](unsafe_from_address=Int(a[unsafe_offset=2]))
            var mp = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(a[unsafe_offset=3]))
            var op = Pointer[Scalar[DT], MutAnyOrigin](unsafe_from_address=Int(a[unsafe_offset=4]))
            var l_hq = Int(a[unsafe_offset=5])
            var l_hkv = Int(a[unsafe_offset=6])
            var l_sq = Int(a[unsafe_offset=7])
            var l_skv = Int(a[unsafe_offset=8])
            var l_d = Int(a[unsafe_offset=9])
            var sc_i32 = Int32(a[unsafe_offset=10])
            var l_scale = Pointer(to=sc_i32).unsafe_bitcast[Float32]()[]
            var l_group = Int(a[unsafe_offset=11])
            var err_p = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(a[unsafe_offset=12]))
            var bp = Pointer[Scalar[BIAS_DT], MutAnyOrigin](unsafe_from_address=Int(a[unsafe_offset=13]))
            var l_mbs = Int(a[unsafe_offset=14])
            var l_mhs = Int(a[unsafe_offset=15])
            var l_mqs = Int(a[unsafe_offset=16])

            var q_stk = stack_allocation[256, Float32]()
            var o_stk = stack_allocation[256, Float32]()
            var heap_qo = _DfmCpuBuf[Float32]()
            var q_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(q_stk))
            var o_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(o_stk))
            if l_d > 256:
                heap_qo = _DfmCpuBuf[Float32](l_d * 2, True)
                if heap_qo.addr == 0:
                    err_p[].store(Int64(1))
                    return
                q_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=heap_qo.addr)
                o_buf = Pointer[Float32, MutAnyOrigin](unsafe_from_address=heap_qo.addr + l_d * 4)

            for row_id in range(Int(rs64), Int(re64)):
                var bi = row_id // (l_hq * l_sq)
                var rem = row_id % (l_hq * l_sq)
                var hi = rem // l_sq
                var qi = rem % l_sq
                var kv_hi = hi // l_group

                var q_off: Int
                comptime if Q_BSHD:
                    q_off = ((bi * l_sq + qi) * l_hq + hi) * l_d
                else:
                    q_off = ((bi * l_hq + hi) * l_sq + qi) * l_d

                var o_off: Int
                comptime if O_BSHD:
                    o_off = ((bi * l_sq + qi) * l_hq + hi) * l_d
                else:
                    o_off = ((bi * l_hq + hi) * l_sq + qi) * l_d

                # Pre-load & scale Q row into L1 Float32 buffer and zero output accumulator
                var j = 0
                while j + W <= l_d:
                    q_buf.unsafe_store[width=W](j, qp.unsafe_load[width=W](q_off + j).cast[DType.float32]() * l_scale)
                    o_buf.unsafe_store[width=W](j, SIMD[DType.float32, W](0.0))
                    j += W
                while j < l_d:
                    q_buf[unsafe_offset=j] = Float32(qp[unsafe_offset=q_off + j]) * l_scale
                    o_buf[unsafe_offset=j] = Float32(0.0)
                    j += 1

                var kv_end = l_skv
                comptime if CAUSAL:
                    var lim = qi + (l_skv - l_sq) + 1
                    if lim < kv_end:
                        kv_end = lim

                var has_valid = False
                var has_nan = False
                var nan_val = Float32(0.0)
                var m_val = Float32(0.0)
                var l_sum = Float32(0.0)
                var mask_base = bi * l_skv if MASK_BATCHED else 0
                var bias_base = bi * l_mbs + hi * l_mhs + qi * l_mqs
                var bh_kv_base = (bi * l_hkv + kv_hi) * l_skv * l_d

                for ki in range(kv_end):
                    comptime if HAS_MASK:
                        if mp[unsafe_offset=mask_base + ki] == 0:
                            continue

                    var k_off: Int
                    comptime if K_BSHD:
                        k_off = ((bi * l_skv + ki) * l_hkv + kv_hi) * l_d
                    else:
                        k_off = bh_kv_base + ki * l_d

                    var v_off: Int
                    comptime if V_BSHD:
                        v_off = ((bi * l_skv + ki) * l_hkv + kv_hi) * l_d
                    else:
                        v_off = bh_kv_base + ki * l_d

                    var score = Float32(0.0)
                    comptime if K_TR and not K_BSHD:
                        var k_head_base = bh_kv_base + ki
                        for dj in range(l_d):
                            score += q_buf[unsafe_offset=dj] * Float32(kp[unsafe_offset=k_head_base + dj * l_skv])
                    else:
                        var dv = SIMD[DType.float32, W](0.0)
                        var dj = 0
                        while dj + W <= l_d:
                            dv += q_buf.unsafe_load[width=W](dj) * kp.unsafe_load[width=W](k_off + dj).cast[DType.float32]()
                            dj += W
                        score = dv.reduce_add()
                        while dj < l_d:
                            score += q_buf[unsafe_offset=dj] * Float32(kp[unsafe_offset=k_off + dj])
                            dj += 1

                    comptime if HAS_BIAS:
                        score += Float32(bp[unsafe_offset=bias_base + ki])

                    if score == Float32(-1.0) / Float32(0.0):
                        continue

                    if (score - score) != Float32(0.0):
                        has_nan = True
                        nan_val = Float32(0.0) / Float32(0.0)
                        break

                    var m_new: Float32
                    var alpha: Float32
                    var p_w: Float32
                    if not has_valid:
                        m_new = score
                        alpha = Float32(0.0)
                        p_w = Float32(1.0)
                        has_valid = True
                    else:
                        m_new = score if score > m_val else m_val
                        alpha = exp2((m_val - m_new) * LOG2E)
                        p_w = exp2((score - m_new) * LOG2E)
                    l_sum = l_sum * alpha + p_w
                    m_val = m_new

                    var vj = 0
                    while vj + W <= l_d:
                        var ov = o_buf.unsafe_load[width=W](vj) * alpha + vp.unsafe_load[width=W](v_off + vj).cast[DType.float32]() * p_w
                        o_buf.unsafe_store[width=W](vj, ov)
                        vj += W
                    while vj < l_d:
                        o_buf[unsafe_offset=vj] = o_buf[unsafe_offset=vj] * alpha + Float32(vp[unsafe_offset=v_off + vj]) * p_w
                        vj += 1

                if has_nan or not has_valid:
                    var nan_dt = Scalar[DT](nan_val if has_nan else (Float32(0.0) / Float32(0.0)))
                    for oj in range(l_d):
                        op[unsafe_offset=o_off + oj] = nan_dt
                else:
                    var inv_l = Float32(1.0) / l_sum
                    var oj = 0
                    while oj + W <= l_d:
                        op.unsafe_store[width=W](o_off + oj, (o_buf.unsafe_load[width=W](oj) * inv_l).cast[DT]())
                        oj += W
                    while oj < l_d:
                        op[unsafe_offset=o_off + oj] = Scalar[DT](o_buf[unsafe_offset=oj] * inv_l)
                        oj += 1

            _ = heap_qo^

        if total_rows >= 2 and total_rows * s_kv * d_dim >= 32768 and nw > 1:
            var chunk = max(1, total_rows // (nw * 4))
            _dfm_cpu_par_range(par_fn, par_ctx, total_rows, chunk, min(nw, total_rows), _fa_worker, args_p)
        else:
            _fa_worker(0, Int64(total_rows), args_p)
        if err_flag[].load() != 0:
            return -1
        return 0
    """
    |> String.trim_trailing()
  end

  @doc false
  def emit_cpu_f16_cast_helpers do
    """
    def _dfm_cpu_cast_pair_to_f32[dt: DType](
        src_a: Pointer[Scalar[dt], MutAnyOrigin],
        dst_a: Pointer[Float32, MutAnyOrigin],
        na: Int,
        src_b: Pointer[Scalar[dt], MutAnyOrigin],
        dst_b: Pointer[Float32, MutAnyOrigin],
        nb: Int,
        max_nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ):
        comptime W = simd_width_of[DType.float32]() * 2
        var total = na + nb
        var nw = min(max(1, max_nw), max(1, total // 8192))
        if nw > 1:
            var raw_csz = max(4096, total // (nw * 8))
            var csz = ((raw_csz + W - 1) // W) * W
            var args = stack_allocation[6, Int64]()
            args[unsafe_offset=0] = Int64(Int(src_a))
            args[unsafe_offset=1] = Int64(Int(dst_a))
            args[unsafe_offset=2] = Int64(na)
            args[unsafe_offset=3] = Int64(Int(src_b))
            args[unsafe_offset=4] = Int64(Int(dst_b))
            args[unsafe_offset=5] = Int64(nb)
            var args_p = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(args))
            def worker(s64: Int64, e64: Int64, a: Pointer[Int64, MutAnyOrigin]):
                var sa = Pointer[Scalar[dt], MutAnyOrigin](unsafe_from_address=Int(a[unsafe_offset=0]))
                var da = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(a[unsafe_offset=1]))
                var l_na = Int(a[unsafe_offset=2])
                var sb = Pointer[Scalar[dt], MutAnyOrigin](unsafe_from_address=Int(a[unsafe_offset=3]))
                var db = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(a[unsafe_offset=4]))
                var s = Int(s64)
                var e = Int(e64)
                if s < l_na:
                    var ae = min(l_na, e)
                    var i = s
                    while i + W <= ae:
                        da.unsafe_store[width=W](i, sa.unsafe_load[width=W](i).cast[DType.float32]())
                        i += W
                    while i < ae:
                        da[unsafe_offset=i] = sa[unsafe_offset=i].cast[DType.float32]()
                        i += 1
                if e > l_na:
                    var bs = max(0, s - l_na)
                    var be = e - l_na
                    var i = bs
                    while i + W <= be:
                        db.unsafe_store[width=W](i, sb.unsafe_load[width=W](i).cast[DType.float32]())
                        i += W
                    while i < be:
                        db[unsafe_offset=i] = sb[unsafe_offset=i].cast[DType.float32]()
                        i += 1
            _dfm_cpu_par_range(par_fn, par_ctx, total, csz, nw, worker, args_p)
        else:
            var i = 0
            while i + W <= na:
                dst_a.unsafe_store[width=W](i, src_a.unsafe_load[width=W](i).cast[DType.float32]())
                i += W
            while i < na:
                dst_a[unsafe_offset=i] = src_a[unsafe_offset=i].cast[DType.float32]()
                i += 1
            var j = 0
            while j + W <= nb:
                dst_b.unsafe_store[width=W](j, src_b.unsafe_load[width=W](j).cast[DType.float32]())
                j += W
            while j < nb:
                dst_b[unsafe_offset=j] = src_b[unsafe_offset=j].cast[DType.float32]()
                j += 1

    def _dfm_cpu_cast_from_f32[dt: DType](
        src: Pointer[Float32, MutAnyOrigin],
        dst: Pointer[Scalar[dt], MutAnyOrigin],
        n: Int,
        max_nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ):
        comptime W = simd_width_of[DType.float32]() * 2
        var nw = min(max(1, max_nw), max(1, n // 8192))
        if nw > 1:
            var raw_csz = max(4096, n // (nw * 8))
            var csz = ((raw_csz + W - 1) // W) * W
            var args = stack_allocation[2, Int64]()
            args[unsafe_offset=0] = Int64(Int(src))
            args[unsafe_offset=1] = Int64(Int(dst))
            var args_p = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(args))
            def worker(s64: Int64, e64: Int64, a: Pointer[Int64, MutAnyOrigin]):
                var sp = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(a[unsafe_offset=0]))
                var dp = Pointer[Scalar[dt], MutAnyOrigin](unsafe_from_address=Int(a[unsafe_offset=1]))
                var i = Int(s64)
                var e = Int(e64)
                while i + W <= e:
                    dp.unsafe_store[width=W](i, sp.unsafe_load[width=W](i).cast[dt]())
                    i += W
                while i < e:
                    dp[unsafe_offset=i] = sp[unsafe_offset=i].cast[dt]()
                    i += 1
            _dfm_cpu_par_range(par_fn, par_ctx, n, csz, nw, worker, args_p)
        else:
            var i = 0
            while i + W <= n:
                dst.unsafe_store[width=W](i, src.unsafe_load[width=W](i).cast[dt]())
                i += W
            while i < n:
                dst[unsafe_offset=i] = src[unsafe_offset=i].cast[dt]()
                i += 1

    def _dfm_cpu_cast_to_f32_serial[dt: DType](
        src: Pointer[Scalar[dt], MutAnyOrigin],
        dst: Pointer[Float32, MutAnyOrigin],
        n: Int,
    ):
        comptime W = simd_width_of[DType.float32]() * 2
        var i = 0
        while i + W <= n:
            dst.unsafe_store[width=W](i, src.unsafe_load[width=W](i).cast[DType.float32]())
            i += W
        while i < n:
            dst[unsafe_offset=i] = src[unsafe_offset=i].cast[DType.float32]()
            i += 1

    def _dfm_cpu_cast_from_f32_serial[dt: DType](
        src: Pointer[Float32, MutAnyOrigin],
        dst: Pointer[Scalar[dt], MutAnyOrigin],
        n: Int,
    ):
        comptime W = simd_width_of[DType.float32]() * 2
        var i = 0
        while i + W <= n:
            dst.unsafe_store[width=W](i, src.unsafe_load[width=W](i).cast[dt]())
            i += W
        while i < n:
            dst[unsafe_offset=i] = src[unsafe_offset=i].cast[dt]()
            i += 1
    """
    |> String.trim_trailing()
  end

  @doc false
  def emit_cpu_transpose_3d_helper do
    """
    def _dfm_cpu_transpose_3d[dt: DType](
        src: Pointer[Scalar[dt], MutAnyOrigin],
        dst: Pointer[Scalar[dt], MutAnyOrigin],
        b_sz: Int,
        rows: Int,
        cols: Int,
        nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ):
        var mn = rows * cols
        var total_elems = b_sz * mn
        if total_elems <= 0:
            return
        var mt = (rows + 15) // 16
        var nt = (cols + 15) // 16
        var bt = mt * nt
        var tot_tiles = b_sz * bt
        if total_elems >= 16384 and tot_tiles >= 4 and nw > 1 and par_fn != 0:
            var pa = stack_allocation[7, Int64]()
            pa[unsafe_offset=0] = Int64(Int(src))
            pa[unsafe_offset=1] = Int64(Int(dst))
            pa[unsafe_offset=2] = Int64(rows)
            pa[unsafe_offset=3] = Int64(cols)
            pa[unsafe_offset=4] = Int64(mn)
            pa[unsafe_offset=5] = Int64(nt)
            pa[unsafe_offset=6] = Int64(bt)
            var pap = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(pa))

            def _tr_cb(rs64: Int64, re64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                var sp = Pointer[Scalar[dt], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                var dp = Pointer[Scalar[dt], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                var r_lim = Int(ua[unsafe_offset=2])
                var c_lim = Int(ua[unsafe_offset=3])
                var l_mn = Int(ua[unsafe_offset=4])
                var l_nt = Int(ua[unsafe_offset=5])
                var l_bt = Int(ua[unsafe_offset=6])
                for ti in range(Int(rs64), Int(re64)):
                    var b = ti // l_bt
                    var rem = ti % l_bt
                    var i0 = (rem // l_nt) * 16
                    var j0 = (rem % l_nt) * 16
                    var ie = min(i0 + 16, r_lim)
                    var je = min(j0 + 16, c_lim)
                    var base = b * l_mn
                    for ii in range(i0, ie):
                        var srow = base + ii * c_lim
                        for jj in range(j0, je):
                            dp[unsafe_offset=base + jj * r_lim + ii] = sp[unsafe_offset=srow + jj]

            var active_nw = min(nw, tot_tiles)
            var chunk = max(1, tot_tiles // (active_nw * 4))
            _dfm_cpu_par_range(par_fn, par_ctx, tot_tiles, chunk, active_nw, _tr_cb, pap)
        else:
            for b in range(b_sz):
                var base = b * mn
                for i0 in range(0, rows, 16):
                    var ie = min(i0 + 16, rows)
                    for j0 in range(0, cols, 16):
                        var je = min(j0 + 16, cols)
                        for ii in range(i0, ie):
                            var srow = base + ii * cols
                            for jj in range(j0, je):
                                dst[unsafe_offset=base + jj * rows + ii] = src[unsafe_offset=srow + jj]
    """
    |> String.trim_trailing()
  end

  @doc false
  def emit_cpu_standalone_gemm_helper do
    """
    @no_inline
    def _dfm_cpu_standalone_gemm_tile[dtype: DType, transpose_b: Bool](
        a: Pointer[Scalar[dtype], MutAnyOrigin],
        b: Pointer[Scalar[dtype], MutAnyOrigin],
        c: Pointer[Scalar[dtype], MutAnyOrigin],
        m: Int,
        n: Int,
        k: Int,
        i0: Int,
        j0: Int,
    ):
        comptime ACC_DT = DType.float64 if dtype == DType.float64 else DType.float32
        comptime ACC_SC = Scalar[ACC_DT]
        comptime W = simd_width_of[ACC_DT]()
        comptime NV = 2 if W <= 2 else 1
        comptime NR = NV * W
        comptime MC = 32
        comptime NC_BASE = 32 if ACC_DT == DType.float64 else 64
        comptime NC_CAP = NC_BASE if NC_BASE >= NR else NR
        comptime KC = 32 if ACC_DT == DType.float64 else 64

        var mc = min(MC, m - i0)
        var nc = min(NC_CAP, n - j0)
        if mc <= 0 or nc <= 0:
            return
        var nc_pad = ((nc + NR - 1) // NR) * NR

        var bp = stack_allocation[KC * NC_CAP, ACC_SC]()
        var ap = stack_allocation[4 * KC, ACC_SC]()
        var ct = stack_allocation[MC * NC_CAP, ACC_SC]()

        var ct_len = mc * nc_pad
        var z0 = 0
        while z0 + W <= ct_len:
            ct.unsafe_store[width=W](z0, SIMD[ACC_DT, W](0.0))
            z0 += W
        while z0 < ct_len:
            ct[unsafe_offset=z0] = ACC_SC(0.0)
            z0 += 1

        var k0 = 0
        while k0 < k:
            var kc = min(KC, k - k0)
            comptime if transpose_b:
                for jj in range(nc):
                    var b_row = (j0 + jj) * k + k0
                    for kk in range(kc):
                        bp[unsafe_offset=kk * nc_pad + jj] = ACC_SC(b[unsafe_offset=b_row + kk])
                if nc < nc_pad:
                    for kk in range(kc):
                        var dst_row = kk * nc_pad
                        for jj in range(nc, nc_pad):
                            bp[unsafe_offset=dst_row + jj] = ACC_SC(0.0)
            else:
                for kk in range(kc):
                    var b_row = (k0 + kk) * n + j0
                    var dst_row = kk * nc_pad
                    var jj = 0
                    while jj + W <= nc:
                        bp.unsafe_store[width=W](dst_row + jj, b.unsafe_load[width=W](b_row + jj).cast[ACC_DT]())
                        jj += W
                    while jj < nc:
                        bp[unsafe_offset=dst_row + jj] = ACC_SC(b[unsafe_offset=b_row + jj])
                        jj += 1
                    while jj < nc_pad:
                        bp[unsafe_offset=dst_row + jj] = ACC_SC(0.0)
                        jj += 1

            var ii = 0
            while ii + 4 <= mc:
                for r in range(4):
                    var a_row = (i0 + ii + r) * k + k0
                    var dst_a = r * kc
                    var kk = 0
                    while kk + W <= kc:
                        ap.unsafe_store[width=W](dst_a + kk, a.unsafe_load[width=W](a_row + kk).cast[ACC_DT]())
                        kk += W
                    while kk < kc:
                        ap[unsafe_offset=dst_a + kk] = ACC_SC(a[unsafe_offset=a_row + kk])
                        kk += 1

                var j = 0
                while j < nc_pad:
                    var ct0_off = (ii + 0) * nc_pad + j
                    var ct1_off = (ii + 1) * nc_pad + j
                    var ct2_off = (ii + 2) * nc_pad + j
                    var ct3_off = (ii + 3) * nc_pad + j
                    comptime if NV == 2:
                        var c00 = ct.unsafe_load[width=W](ct0_off)
                        var c01 = ct.unsafe_load[width=W](ct0_off + W)
                        var c10 = ct.unsafe_load[width=W](ct1_off)
                        var c11 = ct.unsafe_load[width=W](ct1_off + W)
                        var c20 = ct.unsafe_load[width=W](ct2_off)
                        var c21 = ct.unsafe_load[width=W](ct2_off + W)
                        var c30 = ct.unsafe_load[width=W](ct3_off)
                        var c31 = ct.unsafe_load[width=W](ct3_off + W)
                        for kk in range(kc):
                            var b_off = kk * nc_pad + j
                            var bv0 = bp.unsafe_load[width=W](b_off)
                            var bv1 = bp.unsafe_load[width=W](b_off + W)
                            var a0 = SIMD[ACC_DT, W](ap[unsafe_offset=kk])
                            var a1 = SIMD[ACC_DT, W](ap[unsafe_offset=kc + kk])
                            var a2 = SIMD[ACC_DT, W](ap[unsafe_offset=2 * kc + kk])
                            var a3 = SIMD[ACC_DT, W](ap[unsafe_offset=3 * kc + kk])
                            c00 = a0.fma(bv0, c00)
                            c01 = a0.fma(bv1, c01)
                            c10 = a1.fma(bv0, c10)
                            c11 = a1.fma(bv1, c11)
                            c20 = a2.fma(bv0, c20)
                            c21 = a2.fma(bv1, c21)
                            c30 = a3.fma(bv0, c30)
                            c31 = a3.fma(bv1, c31)
                        ct.unsafe_store[width=W](ct0_off, c00)
                        ct.unsafe_store[width=W](ct0_off + W, c01)
                        ct.unsafe_store[width=W](ct1_off, c10)
                        ct.unsafe_store[width=W](ct1_off + W, c11)
                        ct.unsafe_store[width=W](ct2_off, c20)
                        ct.unsafe_store[width=W](ct2_off + W, c21)
                        ct.unsafe_store[width=W](ct3_off, c30)
                        ct.unsafe_store[width=W](ct3_off + W, c31)
                    else:
                        var c0 = ct.unsafe_load[width=W](ct0_off)
                        var c1 = ct.unsafe_load[width=W](ct1_off)
                        var c2 = ct.unsafe_load[width=W](ct2_off)
                        var c3 = ct.unsafe_load[width=W](ct3_off)
                        for kk in range(kc):
                            var bv = bp.unsafe_load[width=W](kk * nc_pad + j)
                            var a0 = SIMD[ACC_DT, W](ap[unsafe_offset=kk])
                            var a1 = SIMD[ACC_DT, W](ap[unsafe_offset=kc + kk])
                            var a2 = SIMD[ACC_DT, W](ap[unsafe_offset=2 * kc + kk])
                            var a3 = SIMD[ACC_DT, W](ap[unsafe_offset=3 * kc + kk])
                            c0 = a0.fma(bv, c0)
                            c1 = a1.fma(bv, c1)
                            c2 = a2.fma(bv, c2)
                            c3 = a3.fma(bv, c3)
                        ct.unsafe_store[width=W](ct0_off, c0)
                        ct.unsafe_store[width=W](ct1_off, c1)
                        ct.unsafe_store[width=W](ct2_off, c2)
                        ct.unsafe_store[width=W](ct3_off, c3)
                    j += NR
                ii += 4

            while ii < mc:
                var a_row = (i0 + ii) * k + k0
                var kk0 = 0
                while kk0 + W <= kc:
                    ap.unsafe_store[width=W](kk0, a.unsafe_load[width=W](a_row + kk0).cast[ACC_DT]())
                    kk0 += W
                while kk0 < kc:
                    ap[unsafe_offset=kk0] = ACC_SC(a[unsafe_offset=a_row + kk0])
                    kk0 += 1

                var j = 0
                while j < nc_pad:
                    var ct_off = ii * nc_pad + j
                    comptime if NV == 2:
                        var c0 = ct.unsafe_load[width=W](ct_off)
                        var c1 = ct.unsafe_load[width=W](ct_off + W)
                        for kk in range(kc):
                            var b_off = kk * nc_pad + j
                            var bv0 = bp.unsafe_load[width=W](b_off)
                            var bv1 = bp.unsafe_load[width=W](b_off + W)
                            var av = SIMD[ACC_DT, W](ap[unsafe_offset=kk])
                            c0 = av.fma(bv0, c0)
                            c1 = av.fma(bv1, c1)
                        ct.unsafe_store[width=W](ct_off, c0)
                        ct.unsafe_store[width=W](ct_off + W, c1)
                    else:
                        var c0 = ct.unsafe_load[width=W](ct_off)
                        for kk in range(kc):
                            var bv = bp.unsafe_load[width=W](kk * nc_pad + j)
                            var av = SIMD[ACC_DT, W](ap[unsafe_offset=kk])
                            c0 = av.fma(bv, c0)
                        ct.unsafe_store[width=W](ct_off, c0)
                    j += NR
                ii += 1

            k0 += KC

        for r in range(mc):
            var src_row = r * nc_pad
            var dst_row = (i0 + r) * n + j0
            var jj = 0
            while jj + W <= nc:
                c.unsafe_store[width=W](dst_row + jj, ct.unsafe_load[width=W](src_row + jj).cast[dtype]())
                jj += W
            while jj < nc:
                c[unsafe_offset=dst_row + jj] = Scalar[dtype](ct[unsafe_offset=src_row + jj])
                jj += 1

    @no_inline
    def _dfm_cpu_standalone_gemm[dtype: DType, transpose_b: Bool](
        a: Pointer[Scalar[dtype], MutAnyOrigin],
        b: Pointer[Scalar[dtype], MutAnyOrigin],
        c: Pointer[Scalar[dtype], MutAnyOrigin],
        m: Int,
        n: Int,
        k: Int,
        max_nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ):
        if m <= 0 or n <= 0:
            return
        if k <= 0:
            var mn = m * n
            for z in range(mn):
                c[unsafe_offset=z] = Scalar[dtype](0.0)
            return
        comptime ACC_DT = DType.float64 if dtype == DType.float64 else DType.float32
        comptime W = simd_width_of[ACC_DT]()
        comptime NV = 2 if W <= 2 else 1
        comptime NR = NV * W
        comptime MC = 32
        comptime NC_BASE = 32 if ACC_DT == DType.float64 else 64
        comptime NC_CAP = NC_BASE if NC_BASE >= NR else NR

        var m_tiles = (m + MC - 1) // MC
        var n_tiles = (n + NC_CAP - 1) // NC_CAP
        var total_tiles = m_tiles * n_tiles

        if max_nw <= 1 or par_fn == 0 or total_tiles <= 1 or (m <= 8192 and n <= 8192 and k <= 8192 and m * n * k < 8192):
            for mt in range(m_tiles):
                for nt in range(n_tiles):
                    _dfm_cpu_standalone_gemm_tile[dtype, transpose_b](a, b, c, m, n, k, mt * MC, nt * NC_CAP)
            return

        var ca = stack_allocation[7, Int64]()
        ca[unsafe_offset=0] = Int64(Int(a))
        ca[unsafe_offset=1] = Int64(Int(b))
        ca[unsafe_offset=2] = Int64(Int(c))
        ca[unsafe_offset=3] = Int64(m)
        ca[unsafe_offset=4] = Int64(n)
        ca[unsafe_offset=5] = Int64(k)
        ca[unsafe_offset=6] = Int64(n_tiles)
        var ca_p = ca.unsafe_origin_cast[MutAnyOrigin]()

        def _gemm_cb(s64: Int64, e64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
            var ap = Pointer[Scalar[dtype], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
            var bp = Pointer[Scalar[dtype], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
            var cp = Pointer[Scalar[dtype], MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
            var mm = Int(ua[unsafe_offset=3])
            var nn = Int(ua[unsafe_offset=4])
            var kk = Int(ua[unsafe_offset=5])
            var nt_cnt = Int(ua[unsafe_offset=6])
            for tidx in range(Int(s64), Int(e64)):
                var mt = tidx // nt_cnt
                var nt = tidx % nt_cnt
                _dfm_cpu_standalone_gemm_tile[dtype, transpose_b](ap, bp, cp, mm, nn, kk, mt * MC, nt * NC_CAP)

        var nw = min(max_nw, total_tiles)
        _dfm_cpu_par_range(par_fn, par_ctx, total_tiles, 1, nw, _gemm_cb, ca_p)

    @no_inline
    def _dfm_cpu_standalone_bmm[dtype: DType, transpose_b: Bool](
        a: Pointer[Scalar[dtype], MutAnyOrigin],
        b: Pointer[Scalar[dtype], MutAnyOrigin],
        c: Pointer[Scalar[dtype], MutAnyOrigin],
        batch: Int,
        m: Int,
        n: Int,
        k: Int,
        max_nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ):
        if batch <= 0 or m <= 0 or n <= 0:
            return
        if k <= 0:
            var bmn = batch * m * n
            for z in range(bmn):
                c[unsafe_offset=z] = Scalar[dtype](0.0)
            return
        comptime ACC_DT = DType.float64 if dtype == DType.float64 else DType.float32
        comptime W = simd_width_of[ACC_DT]()
        comptime NV = 2 if W <= 2 else 1
        comptime NR = NV * W
        comptime MC = 32
        comptime NC_BASE = 32 if ACC_DT == DType.float64 else 64
        comptime NC_CAP = NC_BASE if NC_BASE >= NR else NR
        comptime EB = size_of[Scalar[dtype]]()

        var m_tiles = (m + MC - 1) // MC
        var n_tiles = (n + NC_CAP - 1) // NC_CAP
        var mn_tiles = m_tiles * n_tiles
        var total_tiles = batch * mn_tiles

        if max_nw <= 1 or par_fn == 0 or total_tiles <= 1 or (batch <= 64 and m <= 8192 and n <= 8192 and k <= 8192 and batch * m * n * k < 8192):
            var a_base = Int(a)
            var b_base = Int(b)
            var c_base = Int(c)
            var a_stride = m * k * EB
            var b_stride = k * n * EB
            var c_stride = m * n * EB
            for bi in range(batch):
                var ap = Pointer[Scalar[dtype], MutAnyOrigin](unsafe_from_address=a_base + bi * a_stride)
                var bp = Pointer[Scalar[dtype], MutAnyOrigin](unsafe_from_address=b_base + bi * b_stride)
                var cp = Pointer[Scalar[dtype], MutAnyOrigin](unsafe_from_address=c_base + bi * c_stride)
                for mt in range(m_tiles):
                    for nt in range(n_tiles):
                        _dfm_cpu_standalone_gemm_tile[dtype, transpose_b](ap, bp, cp, m, n, k, mt * MC, nt * NC_CAP)
            return

        var ca = stack_allocation[8, Int64]()
        ca[unsafe_offset=0] = Int64(Int(a))
        ca[unsafe_offset=1] = Int64(Int(b))
        ca[unsafe_offset=2] = Int64(Int(c))
        ca[unsafe_offset=3] = Int64(m)
        ca[unsafe_offset=4] = Int64(n)
        ca[unsafe_offset=5] = Int64(k)
        ca[unsafe_offset=6] = Int64(n_tiles)
        ca[unsafe_offset=7] = Int64(mn_tiles)
        var ca_p = ca.unsafe_origin_cast[MutAnyOrigin]()

        def _bmm_cb(s64: Int64, e64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
            var a_base = Int(ua[unsafe_offset=0])
            var b_base = Int(ua[unsafe_offset=1])
            var c_base = Int(ua[unsafe_offset=2])
            var mm = Int(ua[unsafe_offset=3])
            var nn = Int(ua[unsafe_offset=4])
            var kk = Int(ua[unsafe_offset=5])
            var nt_cnt = Int(ua[unsafe_offset=6])
            var mn_cnt = Int(ua[unsafe_offset=7])
            var a_stride = mm * kk * EB
            var b_stride = kk * nn * EB
            var c_stride = mm * nn * EB
            for tidx in range(Int(s64), Int(e64)):
                var bi = tidx // mn_cnt
                var rem = tidx % mn_cnt
                var mt = rem // nt_cnt
                var nt = rem % nt_cnt
                var ap = Pointer[Scalar[dtype], MutAnyOrigin](unsafe_from_address=a_base + bi * a_stride)
                var bp = Pointer[Scalar[dtype], MutAnyOrigin](unsafe_from_address=b_base + bi * b_stride)
                var cp = Pointer[Scalar[dtype], MutAnyOrigin](unsafe_from_address=c_base + bi * c_stride)
                _dfm_cpu_standalone_gemm_tile[dtype, transpose_b](ap, bp, cp, mm, nn, kk, mt * MC, nt * NC_CAP)

        var nw = min(max_nw, total_tiles)
        _dfm_cpu_par_range(par_fn, par_ctx, total_tiles, 1, nw, _bmm_cb, ca_p)
    """
    |> String.trim_trailing()
  end
end
