defmodule DarkFlameMaster.Codegen.CPU.LibLinalg do
  @moduledoc false

  def emit_cpu_eigh_real_helper do
    """
    def _dfm_cpu_eigh_real(
        a: Pointer[Float64, MutAnyOrigin],
        w: Pointer[Float64, MutAnyOrigin],
        v: Pointer[Float64, MutAnyOrigin],
        n: Int,
        max_sweeps: Int,
    ):
        for i in range(n):
            for j in range(n):
                v[unsafe_offset=i * n + j] = Float64(1.0) if i == j else Float64(0.0)
        comptime _TINY = Float64(1.0e-15)
        for _sweep in range(max_sweeps):
            var changed = False
            for p in range(n):
                for q in range(p + 1, n):
                    var apq = a[unsafe_offset=p * n + q]
                    var abs_apq = abs(apq)
                    var app = a[unsafe_offset=p * n + p]
                    var aqq = a[unsafe_offset=q * n + q]
                    var abs_app = abs(app)
                    var abs_aqq = abs(aqq)
                    var thresh: Float64
                    if abs_app != abs_app or abs_aqq != abs_aqq:
                        thresh = abs_app + abs_aqq
                    else:
                        var diag_max = max(abs_app, abs_aqq)
                        if diag_max == Float64(0.0):
                            thresh = _TINY
                        elif (diag_max - diag_max) != Float64(0.0):
                            thresh = diag_max
                        else:
                            var diag_min = min(abs_app, abs_aqq)
                            var scaled = (_TINY * diag_max) * (Float64(1.0) + diag_min / diag_max)
                            thresh = scaled if scaled > _TINY else _TINY
                    if abs_apq == Float64(0.0) or abs_apq <= thresh:
                        continue
                    changed = True
                    var tau = Float64(0.5) * (aqq / apq - app / apq)
                    var t = (
                        Float64(1.0) / (tau + sqrt(Float64(1.0) + tau * tau))
                        if tau >= Float64(0.0)
                        else Float64(-1.0) / (-tau + sqrt(Float64(1.0) + tau * tau))
                    )
                    var c = Float64(1.0) / sqrt(Float64(1.0) + t * t)
                    var s = t * c
                    for k in range(n):
                        if k != p and k != q:
                            var akp = a[unsafe_offset=k * n + p]
                            var akq = a[unsafe_offset=k * n + q]
                            var nkp = c * akp - s * akq
                            var nkq = s * akp + c * akq
                            a[unsafe_offset=k * n + p] = nkp
                            a[unsafe_offset=p * n + k] = nkp
                            a[unsafe_offset=k * n + q] = nkq
                            a[unsafe_offset=q * n + k] = nkq
                        var vkp = v[unsafe_offset=k * n + p]
                        var vkq = v[unsafe_offset=k * n + q]
                        v[unsafe_offset=k * n + p] = c * vkp - s * vkq
                        v[unsafe_offset=k * n + q] = s * vkp + c * vkq
                    a[unsafe_offset=p * n + p] = app - t * apq
                    a[unsafe_offset=q * n + q] = aqq + t * apq
                    a[unsafe_offset=p * n + q] = Float64(0.0)
                    a[unsafe_offset=q * n + p] = Float64(0.0)
            if not changed:
                break
        for i in range(n):
            w[unsafe_offset=i] = a[unsafe_offset=i * n + i]
        for i in range(n):
            var best = i
            var best_abs = abs(w[unsafe_offset=i])
            var best_val = w[unsafe_offset=i]
            for j in range(i + 1, n):
                var cur_abs = abs(w[unsafe_offset=j])
                var cur_val = w[unsafe_offset=j]
                if cur_abs > best_abs or (cur_abs == best_abs and cur_val > best_val):
                    best = j
                    best_abs = cur_abs
                    best_val = cur_val
            if best != i:
                var tw = w[unsafe_offset=i]
                w[unsafe_offset=i] = w[unsafe_offset=best]
                w[unsafe_offset=best] = tw
                for k in range(n):
                    var tv = v[unsafe_offset=k * n + i]
                    v[unsafe_offset=k * n + i] = v[unsafe_offset=k * n + best]
                    v[unsafe_offset=k * n + best] = tv
    """
    |> String.trim_trailing()
  end

  def emit_cpu_eigh_complex_helper do
    """
    def _dfm_cpu_eigh_complex(
        a: Pointer[ComplexFloat64, MutAnyOrigin],
        w: Pointer[Float64, MutAnyOrigin],
        v: Pointer[ComplexFloat64, MutAnyOrigin],
        n: Int,
        max_sweeps: Int,
    ):
        for i in range(n):
            for j in range(n):
                v[unsafe_offset=i * n + j] = (
                    ComplexFloat64(Float64(1.0), Float64(0.0))
                    if i == j
                    else ComplexFloat64(Float64(0.0), Float64(0.0))
                )
        comptime _TINY = Float64(1.0e-15)
        for _sweep in range(max_sweeps):
            var changed = False
            for p in range(n):
                for q in range(p + 1, n):
                    var apq = a[unsafe_offset=p * n + q]
                    # Workaround for Mojo ComplexSIMD.norm() overflowing on |z| > sqrt(DBL_MAX):
                    # https://github.com/modular/modular/issues/7939
                    var apq_a = abs(apq.re)
                    var apq_b = abs(apq.im)
                    var r: Float64
                    if apq_a != apq_a or apq_b != apq_b:
                        r = apq_a + apq_b
                    else:
                        var apq_hi = max(apq_a, apq_b)
                        var apq_lo = min(apq_a, apq_b)
                        r = (
                            Float64(0.0)
                            if apq_hi == Float64(0.0)
                            else (
                                apq_hi
                                if (apq_hi - apq_hi) != Float64(0.0)
                                else apq_hi * sqrt(Float64(1.0) + (apq_lo / apq_hi) * (apq_lo / apq_hi))
                            )
                        )
                    var app = a[unsafe_offset=p * n + p].re
                    var aqq = a[unsafe_offset=q * n + q].re
                    var abs_app = abs(app)
                    var abs_aqq = abs(aqq)
                    var thresh: Float64
                    if abs_app != abs_app or abs_aqq != abs_aqq:
                        thresh = abs_app + abs_aqq
                    else:
                        var diag_max = max(abs_app, abs_aqq)
                        if diag_max == Float64(0.0):
                            thresh = _TINY
                        elif (diag_max - diag_max) != Float64(0.0):
                            thresh = diag_max
                        else:
                            var diag_min = min(abs_app, abs_aqq)
                            var scaled = (_TINY * diag_max) * (Float64(1.0) + diag_min / diag_max)
                            thresh = scaled if scaled > _TINY else _TINY
                    if r == Float64(0.0) or r <= thresh:
                        continue
                    changed = True
                    var u_re = apq.re / r
                    var u_im = apq.im / r
                    var tau = Float64(0.5) * (aqq / r - app / r)
                    var t = (
                        Float64(1.0) / (tau + sqrt(Float64(1.0) + tau * tau))
                        if tau >= Float64(0.0)
                        else Float64(-1.0) / (-tau + sqrt(Float64(1.0) + tau * tau))
                    )
                    var c = Float64(1.0) / sqrt(Float64(1.0) + t * t)
                    var s = t * c
                    var cc = ComplexFloat64(c, Float64(0.0))
                    var su = ComplexFloat64(s * u_re, s * u_im)
                    var suc = ComplexFloat64(s * u_re, -s * u_im)
                    for k in range(n):
                        if k != p and k != q:
                            var akp = a[unsafe_offset=k * n + p]
                            var akq = a[unsafe_offset=k * n + q]
                            var nkp = cc * akp - suc * akq
                            var nkq = su * akp + cc * akq
                            a[unsafe_offset=k * n + p] = nkp
                            a[unsafe_offset=p * n + k] = nkp.conj()
                            a[unsafe_offset=k * n + q] = nkq
                            a[unsafe_offset=q * n + k] = nkq.conj()
                        var vkp = v[unsafe_offset=k * n + p]
                        var vkq = v[unsafe_offset=k * n + q]
                        v[unsafe_offset=k * n + p] = cc * vkp - suc * vkq
                        v[unsafe_offset=k * n + q] = su * vkp + cc * vkq
                    a[unsafe_offset=p * n + p] = ComplexFloat64(app - t * r, Float64(0.0))
                    a[unsafe_offset=q * n + q] = ComplexFloat64(aqq + t * r, Float64(0.0))
                    a[unsafe_offset=p * n + q] = ComplexFloat64(Float64(0.0), Float64(0.0))
                    a[unsafe_offset=q * n + p] = ComplexFloat64(Float64(0.0), Float64(0.0))
            if not changed:
                break
        for i in range(n):
            w[unsafe_offset=i] = a[unsafe_offset=i * n + i].re
        for i in range(n):
            var best = i
            var best_abs = abs(w[unsafe_offset=i])
            var best_val = w[unsafe_offset=i]
            for j in range(i + 1, n):
                var cur_abs = abs(w[unsafe_offset=j])
                var cur_val = w[unsafe_offset=j]
                if cur_abs > best_abs or (cur_abs == best_abs and cur_val > best_val):
                    best = j
                    best_abs = cur_abs
                    best_val = cur_val
            if best != i:
                var tw = w[unsafe_offset=i]
                w[unsafe_offset=i] = w[unsafe_offset=best]
                w[unsafe_offset=best] = tw
                for k in range(n):
                    var tv = v[unsafe_offset=k * n + i]
                    v[unsafe_offset=k * n + i] = v[unsafe_offset=k * n + best]
                    v[unsafe_offset=k * n + best] = tv
    """
    |> String.trim_trailing()
  end

  def emit_cpu_svd_real_helper do
    """
    def _dfm_cpu_svd_real(
        u_work: Pointer[Float64, MutAnyOrigin],
        s_out: Pointer[Float64, MutAnyOrigin],
        v_work: Pointer[Float64, MutAnyOrigin],
        h_w: Pointer[Float64, MutAnyOrigin],
        h_tau: Pointer[Float64, MutAnyOrigin],
        h_dots: Pointer[Float64, MutAnyOrigin],
        rows: Int,
        cols: Int,
        u_cols: Int,
        max_sweeps: Int,
        rel_eps: Float64,
    ):
        for i in range(cols):
            for j in range(cols):
                v_work[unsafe_offset=i * cols + j] = Float64(1.0) if i == j else Float64(0.0)
        comptime _TOL = Float64(1.0e-14)
        for _sweep in range(max_sweeps):
            var changed = False
            for p in range(cols):
                for q in range(p + 1, cols):
                    var alpha = Float64(0.0)
                    var beta = Float64(0.0)
                    var gamma = Float64(0.0)
                    for r in range(rows):
                        var wp = u_work[unsafe_offset=r * u_cols + p]
                        var wq = u_work[unsafe_offset=r * u_cols + q]
                        alpha += wp * wp
                        beta += wq * wq
                        gamma += wp * wq
                    if alpha == Float64(0.0) or beta == Float64(0.0):
                        continue
                    if abs(gamma) <= _TOL * sqrt(alpha * beta):
                        continue
                    changed = True
                    var zeta = (beta - alpha) / (Float64(2.0) * gamma)
                    var t = (
                        Float64(1.0) / (zeta + sqrt(Float64(1.0) + zeta * zeta))
                        if zeta >= Float64(0.0)
                        else Float64(-1.0) / (-zeta + sqrt(Float64(1.0) + zeta * zeta))
                    )
                    var c = Float64(1.0) / sqrt(Float64(1.0) + t * t)
                    var s = t * c
                    for r in range(rows):
                        var wp = u_work[unsafe_offset=r * u_cols + p]
                        var wq = u_work[unsafe_offset=r * u_cols + q]
                        u_work[unsafe_offset=r * u_cols + p] = c * wp - s * wq
                        u_work[unsafe_offset=r * u_cols + q] = s * wp + c * wq
                    for r in range(cols):
                        var vp = v_work[unsafe_offset=r * cols + p]
                        var vq = v_work[unsafe_offset=r * cols + q]
                        v_work[unsafe_offset=r * cols + p] = c * vp - s * vq
                        v_work[unsafe_offset=r * cols + q] = s * vp + c * vq
            if not changed:
                break
        for c in range(cols):
            var sq = Float64(0.0)
            for r in range(rows):
                var v = u_work[unsafe_offset=r * u_cols + c]
                sq += v * v
            s_out[unsafe_offset=c] = sqrt(sq)
        for i in range(cols):
            var best = i
            var best_s = s_out[unsafe_offset=i]
            for j in range(i + 1, cols):
                if s_out[unsafe_offset=j] > best_s:
                    best = j
                    best_s = s_out[unsafe_offset=j]
            if best != i:
                var ts = s_out[unsafe_offset=i]
                s_out[unsafe_offset=i] = s_out[unsafe_offset=best]
                s_out[unsafe_offset=best] = ts
                for r in range(rows):
                    var tu = u_work[unsafe_offset=r * u_cols + i]
                    u_work[unsafe_offset=r * u_cols + i] = u_work[unsafe_offset=r * u_cols + best]
                    u_work[unsafe_offset=r * u_cols + best] = tu
                for r in range(cols):
                    var tv = v_work[unsafe_offset=r * cols + i]
                    v_work[unsafe_offset=r * cols + i] = v_work[unsafe_offset=r * cols + best]
                    v_work[unsafe_offset=r * cols + best] = tv
        var s_thresh = Float64(1.0e-30)
        if cols > 0 and rel_eps > Float64(0.0):
            var rel_cut = Float64(rows) * rel_eps * s_out[unsafe_offset=0]
            if rel_cut > s_thresh:
                s_thresh = rel_cut
        var r_rank = 0
        for c in range(cols):
            if s_out[unsafe_offset=c] > s_thresh:
                var inv_s = Float64(1.0) / s_out[unsafe_offset=c]
                for r in range(rows):
                    u_work[unsafe_offset=r * u_cols + c] = u_work[unsafe_offset=r * u_cols + c] * inv_s
                r_rank += 1
            else:
                s_out[unsafe_offset=c] = Float64(0.0)
        if r_rank < u_cols:
            if r_rank == 0:
                for r in range(rows):
                    var ru = r * u_cols
                    for c in range(u_cols):
                        u_work[unsafe_offset=ru + c] = Float64(1.0) if r == c else Float64(0.0)
            else:
                for r in range(rows):
                    var ru = r * u_cols
                    var rw = r * r_rank
                    for c in range(r_rank):
                        h_w[unsafe_offset=rw + c] = u_work[unsafe_offset=ru + c]
                for k in range(r_rank):
                    var x0 = h_w[unsafe_offset=k * r_rank + k]
                    var sigma = Float64(0.0)
                    for r in range(k + 1, rows):
                        var vr = h_w[unsafe_offset=r * r_rank + k]
                        sigma += vr * vr
                    if sigma <= Float64(1.0e-30):
                        h_tau[unsafe_offset=k] = Float64(0.0)
                    else:
                        var norm_x = sqrt(x0 * x0 + sigma)
                        var beta = -norm_x if x0 >= Float64(0.0) else norm_x
                        var v0 = x0 - beta
                        var tau = -v0 / beta
                        h_tau[unsafe_offset=k] = tau
                        h_w[unsafe_offset=k * r_rank + k] = beta
                        var inv_v0 = Float64(1.0) / v0
                        for r in range(k + 1, rows):
                            h_w[unsafe_offset=r * r_rank + k] = h_w[unsafe_offset=r * r_rank + k] * inv_v0
                        if k + 1 < r_rank:
                            var rk = k * r_rank
                            for c in range(k + 1, r_rank):
                                h_dots[unsafe_offset=c] = h_w[unsafe_offset=rk + c]
                            for r in range(k + 1, rows):
                                var vr = h_w[unsafe_offset=r * r_rank + k]
                                var rr = r * r_rank
                                for c in range(k + 1, r_rank):
                                    h_dots[unsafe_offset=c] = h_dots[unsafe_offset=c] + vr * h_w[unsafe_offset=rr + c]
                            for c in range(k + 1, r_rank):
                                var sc = tau * h_dots[unsafe_offset=c]
                                h_dots[unsafe_offset=c] = sc
                                h_w[unsafe_offset=rk + c] = h_w[unsafe_offset=rk + c] - sc
                            for r in range(k + 1, rows):
                                var vr = h_w[unsafe_offset=r * r_rank + k]
                                var rr = r * r_rank
                                for c in range(k + 1, r_rank):
                                    h_w[unsafe_offset=rr + c] = h_w[unsafe_offset=rr + c] - h_dots[unsafe_offset=c] * vr
                for r in range(rows):
                    var ru = r * u_cols
                    for c in range(r_rank, u_cols):
                        u_work[unsafe_offset=ru + c] = Float64(1.0) if r == c else Float64(0.0)
                var k = r_rank - 1
                while k >= 0:
                    var tau = h_tau[unsafe_offset=k]
                    if tau != Float64(0.0):
                        var uk = k * u_cols
                        for c in range(r_rank, u_cols):
                            h_dots[unsafe_offset=c] = u_work[unsafe_offset=uk + c]
                        for r in range(k + 1, rows):
                            var vr = h_w[unsafe_offset=r * r_rank + k]
                            var ur = r * u_cols
                            for c in range(r_rank, u_cols):
                                h_dots[unsafe_offset=c] = h_dots[unsafe_offset=c] + vr * u_work[unsafe_offset=ur + c]
                        for c in range(r_rank, u_cols):
                            var sc = tau * h_dots[unsafe_offset=c]
                            h_dots[unsafe_offset=c] = sc
                            u_work[unsafe_offset=uk + c] = u_work[unsafe_offset=uk + c] - sc
                        for r in range(k + 1, rows):
                            var vr = h_w[unsafe_offset=r * r_rank + k]
                            var ur = r * u_cols
                            for c in range(r_rank, u_cols):
                                u_work[unsafe_offset=ur + c] = u_work[unsafe_offset=ur + c] - h_dots[unsafe_offset=c] * vr
                    k -= 1
    """
    |> String.trim_trailing()
  end

  def emit_cpu_cholesky_helper do
    """
    def _dfm_cpu_cholesky_matrix(l_ptr: Pointer[Float64, MutAnyOrigin], n: Int):
        for i in range(n):
            var ri = i * n
            for j in range(i):
                var rj = j * n
                var acc = Float64(0.0)
                for k in range(j):
                    acc += l_ptr[unsafe_offset=ri + k] * l_ptr[unsafe_offset=rj + k]
                var num = l_ptr[unsafe_offset=ri + j] - acc
                var ljj = l_ptr[unsafe_offset=rj + j]
                if ljj == Float64(0.0) and num == Float64(0.0):
                    l_ptr[unsafe_offset=ri + j] = Float64(0.0)
                else:
                    l_ptr[unsafe_offset=ri + j] = num / ljj
            var dsum = Float64(0.0)
            for k in range(i):
                var lik = l_ptr[unsafe_offset=ri + k]
                dsum += lik * lik
            l_ptr[unsafe_offset=ri + i] = sqrt(l_ptr[unsafe_offset=ri + i] - dsum)
            for j in range(i + 1, n):
                l_ptr[unsafe_offset=ri + j] = Float64(0.0)
    """
    |> String.trim_trailing()
  end

  def emit_cpu_lu_factor_helper do
    """
    def _dfm_cpu_lu_factor(
        w: Pointer[Float64, MutAnyOrigin],
        perm: Pointer[Int32, MutAnyOrigin],
        n: Int,
    ) -> Float64:
        for i in range(n):
            perm[unsafe_offset=i] = Int32(i)
        var sign = Float64(1.0)
        for k in range(n):
            var piv = k
            var max_v = Float64(-1.0)
            for r in range(k, n):
                var av = abs(w[unsafe_offset=r * n + k])
                if av > max_v:
                    max_v = av
                    piv = r
            if piv != k:
                sign = -sign
                var tp = perm[unsafe_offset=k]
                perm[unsafe_offset=k] = perm[unsafe_offset=piv]
                perm[unsafe_offset=piv] = tp
                var rk = k * n
                var rp = piv * n
                for c in range(n):
                    var tv = w[unsafe_offset=rk + c]
                    w[unsafe_offset=rk + c] = w[unsafe_offset=rp + c]
                    w[unsafe_offset=rp + c] = tv
            var diag = w[unsafe_offset=k * n + k]
            if diag != Float64(0.0):
                var rk = k * n
                for r in range(k + 1, n):
                    var rr = r * n
                    var mult = w[unsafe_offset=rr + k] / diag
                    w[unsafe_offset=rr + k] = mult
                    for c in range(k + 1, n):
                        w[unsafe_offset=rr + c] = w[unsafe_offset=rr + c] - mult * w[unsafe_offset=rk + c]
        return sign
    """
    |> String.trim_trailing()
  end

  def emit_cpu_solve_lu_helper do
    """
    def _dfm_cpu_solve_lu(
        w: Pointer[Float64, MutAnyOrigin],
        x_work: Pointer[Float64, MutAnyOrigin],
        n: Int,
        k_cols: Int,
    ):
        for k in range(n):
            var ud = w[unsafe_offset=k * n + k]
            if ud == Float64(0.0) or ud != ud:
                var nan_v = Float64(0.0) / Float64(0.0)
                for idx in range(n * k_cols):
                    x_work[unsafe_offset=idx] = nan_v
                return
        for i in range(n):
            var ri = i * n
            var xi = i * k_cols
            for j in range(i):
                var lij = w[unsafe_offset=ri + j]
                var xj = j * k_cols
                for col in range(k_cols):
                    x_work[unsafe_offset=xi + col] = x_work[unsafe_offset=xi + col] - lij * x_work[unsafe_offset=xj + col]
        var i = n - 1
        while i >= 0:
            var ri = i * n
            var xi = i * k_cols
            for j in range(i + 1, n):
                var uij = w[unsafe_offset=ri + j]
                var xj = j * k_cols
                for col in range(k_cols):
                    x_work[unsafe_offset=xi + col] = x_work[unsafe_offset=xi + col] - uij * x_work[unsafe_offset=xj + col]
            var uii = w[unsafe_offset=ri + i]
            for col in range(k_cols):
                x_work[unsafe_offset=xi + col] = x_work[unsafe_offset=xi + col] / uii
            i -= 1
    """
    |> String.trim_trailing()
  end

  def emit_cpu_det_helper do
    """
    def _dfm_cpu_det_matrix(
        w: Pointer[Float64, MutAnyOrigin],
        perm: Pointer[Int32, MutAnyOrigin],
        n: Int,
    ) -> Float64:
        if n == 0:
            return Float64(1.0)
        if n == 1:
            return w[unsafe_offset=0]
        if n == 2:
            return w[unsafe_offset=0] * w[unsafe_offset=3] - w[unsafe_offset=1] * w[unsafe_offset=2]
        var sign = _dfm_cpu_lu_factor(w, perm, n)
        var s2 = Float64(4294967296.0)
        var s64 = s2 * s2
        var s128 = s64 * s64
        var big = s128 * s128
        var inv_big = Float64(1.0) / big
        var mant = sign
        var exp_2 = 0
        var has_zero = False
        var has_nan = False
        var has_inf = False
        for i in range(n):
            var d = w[unsafe_offset=i * n + i]
            if d != d:
                has_nan = True
            elif d == Float64(0.0):
                has_zero = True
            elif (d - d) != Float64(0.0):
                has_inf = True
                if d < Float64(0.0):
                    mant = -mant
            else:
                while abs(d) >= big:
                    d = d * inv_big
                    exp_2 += 256
                while abs(d) < inv_big:
                    d = d * big
                    exp_2 -= 256
                mant = mant * d
                while abs(mant) >= big:
                    mant = mant * inv_big
                    exp_2 += 256
                while abs(mant) < inv_big and mant != Float64(0.0):
                    mant = mant * big
                    exp_2 -= 256
        if has_nan or (has_inf and has_zero):
            return Float64(0.0) / Float64(0.0)
        if has_zero:
            return Float64(0.0)
        if has_inf:
            return mant * (Float64(1.0) / Float64(0.0))
        var prod = mant
        while exp_2 >= 256 and prod != Float64(0.0) and (prod - prod) == Float64(0.0):
            prod = prod * big
            exp_2 -= 256
        while exp_2 <= -256 and prod != Float64(0.0):
            prod = prod * inv_big
            exp_2 += 256
        return prod
    """
    |> String.trim_trailing()
  end

  def emit_cpu_qr_helper do
    """
    def _dfm_cpu_qr_matrix(
        r_ptr: Pointer[Float64, MutAnyOrigin],
        q_ptr: Pointer[Float64, MutAnyOrigin],
        tau_ptr: Pointer[Float64, MutAnyOrigin],
        dots_ptr: Pointer[Float64, MutAnyOrigin],
        m: Int,
        n: Int,
        q_cols: Int,
        eps: Float64,
        explicit_eps: Bool,
    ):
        var a_max = Float64(0.0)
        for idx in range(m * n):
            var av = abs(r_ptr[unsafe_offset=idx])
            if av > a_max:
                a_max = av
        var steps = n if m > n else (m - 1 if m > 1 else 0)
        var has_skipped = False
        for k in range(steps):
            var sub_max = Float64(0.0)
            for r in range(k + 1, m):
                var av = abs(r_ptr[unsafe_offset=r * n + k])
                if av > sub_max:
                    sub_max = av
            if sub_max < Float64(2.2250738585072014e-308):
                tau_ptr[unsafe_offset=k] = Float64(0.0)
                has_skipped = True
                continue
            var inv_sub = Float64(1.0) / sub_max
            var sub_sigma = Float64(0.0)
            for r in range(k + 1, m):
                var xs = r_ptr[unsafe_offset=r * n + k] * inv_sub
                sub_sigma += xs * xs
            var sqrt_sub_sig = sqrt(sub_sigma)
            var x0 = r_ptr[unsafe_offset=k * n + k]
            var ax0 = abs(x0)
            var s_max = ax0 if ax0 > sub_max else sub_max
            var ref_gate = eps if explicit_eps else (eps * (s_max if s_max < Float64(1.0) else Float64(1.0)))
            if sub_max <= ref_gate and sub_max * sqrt_sub_sig <= ref_gate:
                tau_ptr[unsafe_offset=k] = Float64(0.0)
                has_skipped = True
                continue
            var inv_smax = Float64(1.0) / s_max
            var x0_s = x0 * inv_smax
            var sub_s = (sub_max * inv_smax) * sqrt_sub_sig
            var norm_s = sqrt(x0_s * x0_s + sub_s * sub_s)
            var u0 = Float64(0.0)
            var u_scale = Float64(0.0)
            if x0_s <= Float64(0.0):
                var v0_s = x0_s - norm_s
                var t = sub_s / (-v0_s)
                var inv_vn = Float64(1.0) / sqrt(Float64(1.0) + t * t)
                u0 = -inv_vn
                u_scale = (t * inv_vn) / sqrt_sub_sig
            else:
                var ratio = -sub_s / (x0_s + norm_s)
                var inv_vn = Float64(1.0) / sqrt(ratio * ratio + Float64(1.0))
                u0 = ratio * inv_vn
                u_scale = inv_vn / sqrt_sub_sig
            if u0 == Float64(0.0):
                tau_ptr[unsafe_offset=k] = Float64(0.0)
                has_skipped = True
                continue
            tau_ptr[unsafe_offset=k] = u0
            r_ptr[unsafe_offset=k * n + k] = norm_s * s_max
            for r in range(k + 1, m):
                r_ptr[unsafe_offset=r * n + k] = (r_ptr[unsafe_offset=r * n + k] * inv_sub) * u_scale
            var rk = k * n
            if has_skipped:
                for c in range(k):
                    if tau_ptr[unsafe_offset=c] == Float64(0.0):
                        if a_max > Float64(1.0e140):
                            var c_max = abs(u0) * abs(r_ptr[unsafe_offset=rk + c])
                            for r in range(k + 1, m):
                                var avc = abs(r_ptr[unsafe_offset=r * n + k]) * abs(r_ptr[unsafe_offset=r * n + c])
                                if avc > c_max:
                                    c_max = avc
                            if c_max > Float64(1.0e140) and (c_max - c_max) == Float64(0.0):
                                var inv_cm = Float64(1.0) / c_max
                                var dot_s = u0 * (r_ptr[unsafe_offset=rk + c] * inv_cm)
                                for r in range(k + 1, m):
                                    dot_s += r_ptr[unsafe_offset=r * n + k] * (r_ptr[unsafe_offset=r * n + c] * inv_cm)
                                var du0 = (dot_s * u0) * c_max
                                r_ptr[unsafe_offset=rk + c] = (r_ptr[unsafe_offset=rk + c] - du0) - du0
                                for r in range(k + 1, m):
                                    var dur = (dot_s * r_ptr[unsafe_offset=r * n + k]) * c_max
                                    r_ptr[unsafe_offset=r * n + c] = (r_ptr[unsafe_offset=r * n + c] - dur) - dur
                            else:
                                var dot_c = u0 * r_ptr[unsafe_offset=rk + c]
                                for r in range(k + 1, m):
                                    dot_c += r_ptr[unsafe_offset=r * n + k] * r_ptr[unsafe_offset=r * n + c]
                                var du0_c = dot_c * u0
                                r_ptr[unsafe_offset=rk + c] = (r_ptr[unsafe_offset=rk + c] - du0_c) - du0_c
                                for r in range(k + 1, m):
                                    var dur_c = dot_c * r_ptr[unsafe_offset=r * n + k]
                                    r_ptr[unsafe_offset=r * n + c] = (r_ptr[unsafe_offset=r * n + c] - dur_c) - dur_c
                        else:
                            var dot_c = u0 * r_ptr[unsafe_offset=rk + c]
                            for r in range(k + 1, m):
                                dot_c += r_ptr[unsafe_offset=r * n + k] * r_ptr[unsafe_offset=r * n + c]
                            var du0_c = dot_c * u0
                            r_ptr[unsafe_offset=rk + c] = (r_ptr[unsafe_offset=rk + c] - du0_c) - du0_c
                            for r in range(k + 1, m):
                                var dur_c = dot_c * r_ptr[unsafe_offset=r * n + k]
                                r_ptr[unsafe_offset=r * n + c] = (r_ptr[unsafe_offset=r * n + c] - dur_c) - dur_c
            if k + 1 < n:
                if a_max > Float64(1.0e140):
                    for c in range(k + 1, n):
                        var c_max = abs(u0) * abs(r_ptr[unsafe_offset=rk + c])
                        for r in range(k + 1, m):
                            var avc = abs(r_ptr[unsafe_offset=r * n + k]) * abs(r_ptr[unsafe_offset=r * n + c])
                            if avc > c_max:
                                c_max = avc
                        if c_max > Float64(1.0e140) and (c_max - c_max) == Float64(0.0):
                            var inv_cm = Float64(1.0) / c_max
                            var dot_s = u0 * (r_ptr[unsafe_offset=rk + c] * inv_cm)
                            for r in range(k + 1, m):
                                dot_s += r_ptr[unsafe_offset=r * n + k] * (r_ptr[unsafe_offset=r * n + c] * inv_cm)
                            var du0 = (dot_s * u0) * c_max
                            r_ptr[unsafe_offset=rk + c] = (r_ptr[unsafe_offset=rk + c] - du0) - du0
                            for r in range(k + 1, m):
                                var dur = (dot_s * r_ptr[unsafe_offset=r * n + k]) * c_max
                                r_ptr[unsafe_offset=r * n + c] = (r_ptr[unsafe_offset=r * n + c] - dur) - dur
                        else:
                            var dot_c = u0 * r_ptr[unsafe_offset=rk + c]
                            for r in range(k + 1, m):
                                dot_c += r_ptr[unsafe_offset=r * n + k] * r_ptr[unsafe_offset=r * n + c]
                            var du0_c = dot_c * u0
                            r_ptr[unsafe_offset=rk + c] = (r_ptr[unsafe_offset=rk + c] - du0_c) - du0_c
                            for r in range(k + 1, m):
                                var dur_c = dot_c * r_ptr[unsafe_offset=r * n + k]
                                r_ptr[unsafe_offset=r * n + c] = (r_ptr[unsafe_offset=r * n + c] - dur_c) - dur_c
                else:
                    for c in range(k + 1, n):
                        dots_ptr[unsafe_offset=c] = u0 * r_ptr[unsafe_offset=rk + c]
                    for r in range(k + 1, m):
                        var ur = r_ptr[unsafe_offset=r * n + k]
                        var rr = r * n
                        for c in range(k + 1, n):
                            dots_ptr[unsafe_offset=c] = dots_ptr[unsafe_offset=c] + ur * r_ptr[unsafe_offset=rr + c]
                    for c in range(k + 1, n):
                        var du0 = dots_ptr[unsafe_offset=c] * u0
                        r_ptr[unsafe_offset=rk + c] = (r_ptr[unsafe_offset=rk + c] - du0) - du0
                    for r in range(k + 1, m):
                        var ur = r_ptr[unsafe_offset=r * n + k]
                        var rr = r * n
                        for c in range(k + 1, n):
                            var dur = dots_ptr[unsafe_offset=c] * ur
                            r_ptr[unsafe_offset=rr + c] = (r_ptr[unsafe_offset=rr + c] - dur) - dur
        for r in range(m):
            var qr = r * q_cols
            for c in range(q_cols):
                q_ptr[unsafe_offset=qr + c] = Float64(1.0) if r == c else Float64(0.0)
        var k = steps - 1
        while k >= 0:
            var u0 = tau_ptr[unsafe_offset=k]
            if u0 != Float64(0.0) and k < q_cols:
                var qk = k * q_cols
                for c in range(k, q_cols):
                    dots_ptr[unsafe_offset=c] = u0 * q_ptr[unsafe_offset=qk + c]
                for r in range(k + 1, m):
                    var ur = r_ptr[unsafe_offset=r * n + k]
                    var qr = r * q_cols
                    for c in range(k, q_cols):
                        dots_ptr[unsafe_offset=c] = dots_ptr[unsafe_offset=c] + ur * q_ptr[unsafe_offset=qr + c]
                for c in range(k, q_cols):
                    var du0 = dots_ptr[unsafe_offset=c] * u0
                    q_ptr[unsafe_offset=qk + c] = (q_ptr[unsafe_offset=qk + c] - du0) - du0
                for r in range(k + 1, m):
                    var ur = r_ptr[unsafe_offset=r * n + k]
                    var qr = r * q_cols
                    for c in range(k, q_cols):
                        var dur = dots_ptr[unsafe_offset=c] * ur
                        q_ptr[unsafe_offset=qr + c] = (q_ptr[unsafe_offset=qr + c] - dur) - dur
            k -= 1
        var r_eps = eps if explicit_eps else (eps * a_max if a_max < Float64(1.0) else eps)
        for idx in range(m * q_cols):
            if abs(q_ptr[unsafe_offset=idx]) <= eps:
                q_ptr[unsafe_offset=idx] = Float64(0.0)
        for r in range(m):
            var ro = r * n
            for c in range(n):
                if r > c:
                    if c < steps and tau_ptr[unsafe_offset=c] != Float64(0.0):
                        r_ptr[unsafe_offset=ro + c] = Float64(0.0)
                    elif abs(r_ptr[unsafe_offset=ro + c]) <= r_eps:
                        r_ptr[unsafe_offset=ro + c] = Float64(0.0)
                else:
                    if abs(r_ptr[unsafe_offset=ro + c]) <= r_eps:
                        r_ptr[unsafe_offset=ro + c] = Float64(0.0)
    """
    |> String.trim_trailing()
  end

  def emit_cpu_fft_helpers do
    """
    def _dfm_cpu_fft_radix2(buf: Pointer[ComplexFloat64, MutAnyOrigin], n: Int, sign: Float64):
        comptime _TWO_PI = Float64(6.283185307179586476925286766559)
        var j = 0
        for i in range(1, n):
            var bit = n >> 1
            while (j & bit) != 0:
                j ^= bit
                bit >>= 1
            j ^= bit
            if i < j:
                var tmp = buf[unsafe_offset=i]
                buf[unsafe_offset=i] = buf[unsafe_offset=j]
                buf[unsafe_offset=j] = tmp
        var half = 1
        while half < n:
            var step = half << 1
            var ang_step = (sign * _TWO_PI) / Float64(step)
            for k in range(half):
                var w = ComplexFloat64(Float64(1.0), Float64(0.0))
                if half == 2 and k == 1:
                    w = ComplexFloat64(Float64(0.0), sign)
                elif k != 0:
                    var a = ang_step * Float64(k)
                    w = ComplexFloat64(cos(a), sin(a))
                var blk = 0
                while blk < n:
                    var u = buf[unsafe_offset=blk + k]
                    var v = w * buf[unsafe_offset=blk + k + half]
                    buf[unsafe_offset=blk + k] = u + v
                    buf[unsafe_offset=blk + k + half] = u - v
                    blk += step
            half = step

    def _dfm_cpu_fft_bluestein_m(n: Int) -> Int:
        if n <= 64 or (n & (n - 1)) == 0:
            return 0
        var m = 1
        while m < 2 * n - 1:
            m <<= 1
        return m

    def _dfm_cpu_fft_bluestein_prep(
        w_buf: Pointer[ComplexFloat64, MutAnyOrigin],
        b_buf: Pointer[ComplexFloat64, MutAnyOrigin],
        n: Int,
        m: Int,
        is_inv: Bool,
    ):
        comptime _PI = Float64(3.1415926535897932384626433832795)
        var sign = Float64(1.0) if is_inv else Float64(-1.0)
        for i in range(m):
            b_buf[unsafe_offset=i] = ComplexFloat64(Float64(0.0), Float64(0.0))
        var two_n = 2 * n
        for k in range(n):
            var k2 = (k * k) % two_n
            var ang = (sign * _PI * Float64(k2)) / Float64(n)
            var wk = ComplexFloat64(cos(ang), sin(ang))
            w_buf[unsafe_offset=k] = wk
            var wkc = wk.conj()
            b_buf[unsafe_offset=k] = wkc
            if k > 0:
                b_buf[unsafe_offset=m - k] = wkc
        _dfm_cpu_fft_radix2(b_buf, m, Float64(-1.0))

    def _dfm_cpu_fft_1d(
        in_buf: Pointer[ComplexFloat64, MutAnyOrigin],
        out_buf: Pointer[ComplexFloat64, MutAnyOrigin],
        n: Int,
        is_inv: Bool,
        eps: Float64,
        bl_m: Int,
        bl_w_addr: Int,
        bl_b_addr: Int,
        bl_a_addr: Int,
    ):
        comptime _TWO_PI = Float64(6.283185307179586476925286766559)
        var sign = Float64(1.0) if is_inv else Float64(-1.0)
        if n <= 1:
            if n == 1:
                out_buf[unsafe_offset=0] = in_buf[unsafe_offset=0]
        elif (n & (n - 1)) == 0:
            for i in range(n):
                out_buf[unsafe_offset=i] = in_buf[unsafe_offset=i]
            _dfm_cpu_fft_radix2(out_buf, n, sign)
        elif n <= 64:
            var ang_base = (sign * _TWO_PI) / Float64(n)
            for k in range(n):
                var acc = ComplexFloat64(Float64(0.0), Float64(0.0))
                for j in range(n):
                    var jk = (j * k) % n
                    if jk == 0:
                        acc = acc + in_buf[unsafe_offset=j]
                    else:
                        var a = ang_base * Float64(jk)
                        acc = acc + in_buf[unsafe_offset=j] * ComplexFloat64(cos(a), sin(a))
                out_buf[unsafe_offset=k] = acc
        else:
            var bl_w = Pointer[ComplexFloat64, MutAnyOrigin](unsafe_from_address=bl_w_addr)
            var bl_b = Pointer[ComplexFloat64, MutAnyOrigin](unsafe_from_address=bl_b_addr)
            var bl_a = Pointer[ComplexFloat64, MutAnyOrigin](unsafe_from_address=bl_a_addr)
            for k in range(n):
                bl_a[unsafe_offset=k] = in_buf[unsafe_offset=k] * bl_w[unsafe_offset=k]
            for k in range(n, bl_m):
                bl_a[unsafe_offset=k] = ComplexFloat64(Float64(0.0), Float64(0.0))
            _dfm_cpu_fft_radix2(bl_a, bl_m, Float64(-1.0))
            for i in range(bl_m):
                bl_a[unsafe_offset=i] = bl_a[unsafe_offset=i] * bl_b[unsafe_offset=i]
            _dfm_cpu_fft_radix2(bl_a, bl_m, Float64(1.0))
            var inv_m = Float64(1.0) / Float64(bl_m)
            for k in range(n):
                var c = bl_a[unsafe_offset=k] * bl_w[unsafe_offset=k]
                out_buf[unsafe_offset=k] = ComplexFloat64(c.re * inv_m, c.im * inv_m)
        if is_inv and n > 0:
            var inv_n = Float64(1.0) / Float64(n)
            for k in range(n):
                var cur = out_buf[unsafe_offset=k]
                out_buf[unsafe_offset=k] = ComplexFloat64(cur.re * inv_n, cur.im * inv_n)
        for k in range(n):
            var v = out_buf[unsafe_offset=k]
            if abs(v.re) <= eps:
                v.re = Float64(0.0)
            if abs(v.im) <= eps:
                v.im = Float64(0.0)
            out_buf[unsafe_offset=k] = v
    """
    |> String.trim_trailing()
  end

  def emit_cpu_bf16_mmla_helper do
    """
    def _dfm_cpu_bf16_mmla_matmul[transpose_b: Bool](
        a: Pointer[BFloat16, MutAnyOrigin],
        b: Pointer[BFloat16, MutAnyOrigin],
        c: Pointer[BFloat16, MutAnyOrigin],
        m: Int,
        n: Int,
        k: Int,
        max_nw: Int,
        par_fn: Int,
        par_ctx: Int,
    ) raises:
        comptime if CompilationTarget.has_neon() and not CompilationTarget.is_macos():
            comptime if CompilationTarget._has_feature["bf16"]():
                if m <= 0 or n <= 0 or k <= 0:
                    return
                var k_pad = (k + 3) & ~3
                var k_steps = k_pad >> 2
                var n_blocks = (n + 7) >> 3
                var m_blocks = (m + 3) >> 2
                var nw = max(1, max_nw)

                var bp_raw = alloc(Layout[BFloat16](length=n_blocks * k_steps * 32)).unsafe_leak()
                var bp = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=Int(bp_raw))
                var ap_raw = alloc(Layout[BFloat16](length=m_blocks * k_steps * 16)).unsafe_leak()
                var ap = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=Int(ap_raw))

                var total_pack = n_blocks + m_blocks
                var pack_args = stack_allocation[9, Int64]()
                pack_args[unsafe_offset=0] = Int64(Int(a))
                pack_args[unsafe_offset=1] = Int64(Int(b))
                pack_args[unsafe_offset=2] = Int64(Int(ap))
                pack_args[unsafe_offset=3] = Int64(Int(bp))
                pack_args[unsafe_offset=4] = Int64(m)
                pack_args[unsafe_offset=5] = Int64(n)
                pack_args[unsafe_offset=6] = Int64(k)
                pack_args[unsafe_offset=7] = Int64(k_steps)
                pack_args[unsafe_offset=8] = Int64(n_blocks)
                var pack_args_p = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(pack_args))

                def _pack_cb(ps64: Int64, pe64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                    var a_p = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                    var b_p = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                    var ap_p = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
                    var bp_p = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=3]))
                    var mm = Int(ua[unsafe_offset=4])
                    var nn = Int(ua[unsafe_offset=5])
                    var kk_tot = Int(ua[unsafe_offset=6])
                    var ks_tot = Int(ua[unsafe_offset=7])
                    var nb_tot = Int(ua[unsafe_offset=8])
                    for idx in range(Int(ps64), Int(pe64)):
                        if idx < nb_tot:
                            var nb = idx
                            var n0 = nb * 8
                            var dst_block = nb * ks_tot * 32
                            for ks in range(ks_tot):
                                var k0 = ks * 4
                                var dst = dst_block + ks * 32
                                comptime if transpose_b:
                                    for p in range(4):
                                        var c0 = n0 + p * 2
                                        var c1 = c0 + 1
                                        var d = dst + p * 8
                                        if c1 < nn and k0 + 3 < kk_tot:
                                            bp_p.unsafe_store[width=4](d, b_p.unsafe_load[width=4](c0 * kk_tot + k0))
                                            bp_p.unsafe_store[width=4](d + 4, b_p.unsafe_load[width=4](c1 * kk_tot + k0))
                                        else:
                                            for t in range(4):
                                                var kk = k0 + t
                                                bp_p[unsafe_offset=d + t] = b_p[unsafe_offset=c0 * kk_tot + kk] if (c0 < nn and kk < kk_tot) else BFloat16(0.0)
                                                bp_p[unsafe_offset=d + 4 + t] = b_p[unsafe_offset=c1 * kk_tot + kk] if (c1 < nn and kk < kk_tot) else BFloat16(0.0)
                                else:
                                    if n0 + 7 < nn and k0 + 3 < kk_tot:
                                        var r0 = b_p.unsafe_load[width=8]((k0 + 0) * nn + n0)
                                        var r1 = b_p.unsafe_load[width=8]((k0 + 1) * nn + n0)
                                        var r2 = b_p.unsafe_load[width=8]((k0 + 2) * nn + n0)
                                        var r3 = b_p.unsafe_load[width=8]((k0 + 3) * nn + n0)
                                        for p in range(4):
                                            var d = dst + p * 8
                                            var j0 = p * 2
                                            var j1 = j0 + 1
                                            bp_p.unsafe_store[width=8](
                                                d,
                                                SIMD[DType.bfloat16, 8](
                                                    r0[j0], r1[j0], r2[j0], r3[j0],
                                                    r0[j1], r1[j1], r2[j1], r3[j1],
                                                ),
                                            )
                                    else:
                                        for p in range(4):
                                            var c0 = n0 + p * 2
                                            var c1 = c0 + 1
                                            var d = dst + p * 8
                                            for t in range(4):
                                                var kk = k0 + t
                                                var row = kk * nn
                                                bp_p[unsafe_offset=d + t] = b_p[unsafe_offset=row + c0] if (c0 < nn and kk < kk_tot) else BFloat16(0.0)
                                                bp_p[unsafe_offset=d + 4 + t] = b_p[unsafe_offset=row + c1] if (c1 < nn and kk < kk_tot) else BFloat16(0.0)
                        else:
                            var mb = idx - nb_tot
                            var r0 = mb * 4
                            var dst_block = mb * ks_tot * 16
                            for ks in range(ks_tot):
                                var k0 = ks * 4
                                var d = dst_block + ks * 16
                                if r0 + 3 < mm and k0 + 3 < kk_tot:
                                    ap_p.unsafe_store[width=4](d, a_p.unsafe_load[width=4](r0 * kk_tot + k0))
                                    ap_p.unsafe_store[width=4](d + 4, a_p.unsafe_load[width=4]((r0 + 1) * kk_tot + k0))
                                    ap_p.unsafe_store[width=4](d + 8, a_p.unsafe_load[width=4]((r0 + 2) * kk_tot + k0))
                                    ap_p.unsafe_store[width=4](d + 12, a_p.unsafe_load[width=4]((r0 + 3) * kk_tot + k0))
                                else:
                                    for rr in range(4):
                                        var r = r0 + rr
                                        for t in range(4):
                                            var kk = k0 + t
                                            ap_p[unsafe_offset=d + rr * 4 + t] = a_p[unsafe_offset=r * kk_tot + kk] if (r < mm and kk < kk_tot) else BFloat16(0.0)

                _dfm_cpu_par_range(par_fn, par_ctx, total_pack, 1, min(nw, total_pack), _pack_cb, pack_args_p)

                var m_tiles = (m_blocks + 1) >> 1
                var n_tiles = (n_blocks + 3) >> 2
                var total_tiles = m_tiles * n_tiles

                var gemm_args = stack_allocation[9, Int64]()
                gemm_args[unsafe_offset=0] = Int64(Int(ap))
                gemm_args[unsafe_offset=1] = Int64(Int(bp))
                gemm_args[unsafe_offset=2] = Int64(Int(c))
                gemm_args[unsafe_offset=3] = Int64(m)
                gemm_args[unsafe_offset=4] = Int64(n)
                gemm_args[unsafe_offset=5] = Int64(k_steps)
                gemm_args[unsafe_offset=6] = Int64(m_blocks)
                gemm_args[unsafe_offset=7] = Int64(n_blocks)
                gemm_args[unsafe_offset=8] = Int64(n_tiles)
                var gemm_args_p = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(gemm_args))

                def _gemm_cb(ts64: Int64, te64: Int64, ua: Pointer[Int64, MutAnyOrigin]):
                    var ap_p = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=0]))
                    var bp_p = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=1]))
                    var c_p = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=Int(ua[unsafe_offset=2]))
                    var mm = Int(ua[unsafe_offset=3])
                    var nn = Int(ua[unsafe_offset=4])
                    var ks_tot = Int(ua[unsafe_offset=5])
                    var mb_tot = Int(ua[unsafe_offset=6])
                    var nb_tot = Int(ua[unsafe_offset=7])
                    var nt_tot = Int(ua[unsafe_offset=8])
                    for tid in range(Int(ts64), Int(te64)):
                        var mt = tid // nt_tot
                        var nt = tid % nt_tot
                        var mb_s = mt * 2
                        var mb_e = min(mb_tot, mb_s + 2)
                        var nb_s = nt * 4
                        var nb_e = min(nb_tot, nb_s + 4)

                        for mb in range(mb_s, mb_e):
                            var a_base = mb * ks_tot * 16
                            var r0 = mb * 4
                            for nb in range(nb_s, nb_e):
                                var b_base = nb * ks_tot * 32
                                var c0 = nb * 8
                                var c00 = SIMD[DType.float32, 4](0.0)
                                var c01 = SIMD[DType.float32, 4](0.0)
                                var c02 = SIMD[DType.float32, 4](0.0)
                                var c03 = SIMD[DType.float32, 4](0.0)
                                var c10 = SIMD[DType.float32, 4](0.0)
                                var c11 = SIMD[DType.float32, 4](0.0)
                                var c12 = SIMD[DType.float32, 4](0.0)
                                var c13 = SIMD[DType.float32, 4](0.0)

                                var ao = a_base
                                var bo = b_base
                                for _ in range(ks_tot):
                                    var a0 = ap_p.unsafe_load[width=8](ao)
                                    var a1 = ap_p.unsafe_load[width=8](ao + 8)
                                    var b0 = bp_p.unsafe_load[width=8](bo)
                                    var b1 = bp_p.unsafe_load[width=8](bo + 8)
                                    var b2 = bp_p.unsafe_load[width=8](bo + 16)
                                    var b3 = bp_p.unsafe_load[width=8](bo + 24)
                                    c00 = llvm_intrinsic["llvm.aarch64.neon.bfmmla", SIMD[DType.float32, 4]](c00, a0, b0)
                                    c01 = llvm_intrinsic["llvm.aarch64.neon.bfmmla", SIMD[DType.float32, 4]](c01, a0, b1)
                                    c02 = llvm_intrinsic["llvm.aarch64.neon.bfmmla", SIMD[DType.float32, 4]](c02, a0, b2)
                                    c03 = llvm_intrinsic["llvm.aarch64.neon.bfmmla", SIMD[DType.float32, 4]](c03, a0, b3)
                                    c10 = llvm_intrinsic["llvm.aarch64.neon.bfmmla", SIMD[DType.float32, 4]](c10, a1, b0)
                                    c11 = llvm_intrinsic["llvm.aarch64.neon.bfmmla", SIMD[DType.float32, 4]](c11, a1, b1)
                                    c12 = llvm_intrinsic["llvm.aarch64.neon.bfmmla", SIMD[DType.float32, 4]](c12, a1, b2)
                                    c13 = llvm_intrinsic["llvm.aarch64.neon.bfmmla", SIMD[DType.float32, 4]](c13, a1, b3)
                                    ao += 16
                                    bo += 32

                                if r0 + 3 < mm and c0 + 7 < nn:
                                    var row0 = r0 * nn + c0
                                    c_p.unsafe_store[width=8](row0, SIMD[DType.float32, 8](c00[0], c00[1], c01[0], c01[1], c02[0], c02[1], c03[0], c03[1]).cast[DType.bfloat16]())
                                    c_p.unsafe_store[width=8](row0 + nn, SIMD[DType.float32, 8](c00[2], c00[3], c01[2], c01[3], c02[2], c02[3], c03[2], c03[3]).cast[DType.bfloat16]())
                                    c_p.unsafe_store[width=8](row0 + 2 * nn, SIMD[DType.float32, 8](c10[0], c10[1], c11[0], c11[1], c12[0], c12[1], c13[0], c13[1]).cast[DType.bfloat16]())
                                    c_p.unsafe_store[width=8](row0 + 3 * nn, SIMD[DType.float32, 8](c10[2], c10[3], c11[2], c11[3], c12[2], c12[3], c13[2], c13[3]).cast[DType.bfloat16]())
                                else:
                                    for rr in range(4):
                                        var r = r0 + rr
                                        if r < mm:
                                            var top = rr < 2
                                            var lo_idx = (rr & 1) * 2
                                            var v0 = c00 if top else c10
                                            var v1 = c01 if top else c11
                                            var v2 = c02 if top else c12
                                            var v3 = c03 if top else c13
                                            var rbase = r * nn + c0
                                            if c0 + 0 < nn: c_p[unsafe_offset=rbase + 0] = BFloat16(v0[lo_idx])
                                            if c0 + 1 < nn: c_p[unsafe_offset=rbase + 1] = BFloat16(v0[lo_idx + 1])
                                            if c0 + 2 < nn: c_p[unsafe_offset=rbase + 2] = BFloat16(v1[lo_idx])
                                            if c0 + 3 < nn: c_p[unsafe_offset=rbase + 3] = BFloat16(v1[lo_idx + 1])
                                            if c0 + 4 < nn: c_p[unsafe_offset=rbase + 4] = BFloat16(v2[lo_idx])
                                            if c0 + 5 < nn: c_p[unsafe_offset=rbase + 5] = BFloat16(v2[lo_idx + 1])
                                            if c0 + 6 < nn: c_p[unsafe_offset=rbase + 6] = BFloat16(v3[lo_idx])
                                            if c0 + 7 < nn: c_p[unsafe_offset=rbase + 7] = BFloat16(v3[lo_idx + 1])

                _dfm_cpu_par_range(par_fn, par_ctx, total_tiles, 1, min(nw, total_tiles), _gemm_cb, gemm_args_p)
                bp_raw.unsafe_free()
                ap_raw.unsafe_free()
            else:
                raise Error("_dfm_cpu_bf16_mmla_matmul requires ARM64 bf16 feature")
        else:
            raise Error("_dfm_cpu_bf16_mmla_matmul requires non-macOS ARM64 NEON target")
    """
    |> String.trim_trailing()
  end
end
