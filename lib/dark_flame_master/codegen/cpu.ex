defmodule DarkFlameMaster.Codegen.CPU do
  @moduledoc false

  alias DarkFlameMaster.{Graph, SymDim, Types}
  alias DarkFlameMaster.Codegen.Ops

  @spec generate(Graph.t(), keyword()) :: String.t()
  def generate(%Graph{} = graph, opts \\ []) do
    math_imports = Ops.required_math_imports(graph)
    bit_imports = Ops.required_bit_imports(graph)
    complex_imports = Ops.required_complex_imports(graph)
    uses_bitcast? = Ops.uses_bitcast?(graph)
    helper_defs = Ops.helper_definitions(graph)
    needs_vectorize? = needs_vectorize?(graph)
    uses_matmul? = uses_linalg_matmul?(graph)
    uses_fused_matmul? = uses_fused_matmul?(graph)
    uses_bmm? = uses_linalg_bmm?(graph)
    uses_tile_tensor? = uses_matmul? or uses_bmm?
    v14? = DarkFlameMaster.Toolchain.mojo_v14?(opts)

    body_code =
      if graph.parallel_range_eligible? do
        emit_parallel_range_body(graph)
      else
        emit_multistage_body(graph, v14?)
      end

    uses_cast_helpers? =
      String.contains?(body_code, "_dfm_cpu_cast_pair_to_f32[") or
        String.contains?(body_code, "_dfm_cpu_cast_from_f32[") or
        String.contains?(body_code, "_dfm_cpu_cast_to_f32_serial[") or
        String.contains?(body_code, "_dfm_cpu_cast_from_f32_serial[")

    cast_helpers = if uses_cast_helpers?, do: emit_cpu_f16_cast_helpers(), else: ""

    bfmmla_helper =
      if String.contains?(body_code, "_dfm_cpu_bf16_mmla_matmul["),
        do: emit_cpu_bf16_mmla_helper(),
        else: ""

    quant_helpers = emit_cpu_quant_helpers(graph)

    all_cpu_code =
      cast_helpers <> "\n" <> bfmmla_helper <> "\n" <> quant_helpers <> "\n" <> body_code

    needs_cpu_ctx? = needs_cpu_ctx?(graph)
    uses_coord? = uses_fused_matmul? or String.contains?(all_cpu_code, "Coord(")
    uses_idx? = String.contains?(all_cpu_code, "Idx[")
    uses_parallelize? = String.contains?(all_cpu_code, "parallelize(")
    uses_atomic? = String.contains?(all_cpu_code, "Atomic[")
    uses_num_cores? = String.contains?(all_cpu_code, "num_physical_cores()")
    uses_llvm_intrinsic? = String.contains?(all_cpu_code, "llvm_intrinsic[")

    uses_compilation_target? =
      (needs_cpu_ctx? and v14?) or String.contains?(all_cpu_code, "CompilationTarget.")

    needs_vectorize? = needs_vectorize? or String.contains?(all_cpu_code, "vectorize[")
    needs_simd_width? = needs_vectorize? or String.contains?(all_cpu_code, "simd_width_of[")

    layout_import =
      cond do
        uses_tile_tensor? and uses_coord? and uses_idx? ->
          "from layout import TileTensor, row_major, Coord, Idx"

        uses_tile_tensor? and uses_coord? ->
          "from layout import TileTensor, row_major, Coord"

        uses_tile_tensor? ->
          "from layout import TileTensor, row_major"

        true ->
          nil
      end

    custom_imports =
      Graph.all_stages(graph)
      |> Enum.flat_map(fn
        {:custom_kernel, %{spec: spec}} -> spec.imports
        _ -> []
      end)

    uses_alloc? = String.contains?(all_cpu_code, "alloc(Layout[")

    imports =
      Ops.merge_mojo_imports(
        [
          "from std.ffi import c_int",
          if(needs_cpu_ctx?, do: "from max.gpu.host import DeviceContext"),
          if(uses_alloc?, do: "from std.memory import alloc, Layout"),
          if(uses_atomic?, do: "from std.atomic import Atomic"),
          if(uses_compilation_target?, do: "from std.sys import CompilationTarget"),
          if(uses_llvm_intrinsic?, do: "from std.sys import llvm_intrinsic"),
          if(needs_cpu_ctx? and v14?, do: "from std.sys.info import _current_target"),
          if(needs_simd_width?, do: "from std.sys.info import simd_width_of"),
          if(uses_num_cores?, do: "from std.sys.info import num_physical_cores"),
          if(needs_vectorize?, do: "from std.algorithm import vectorize"),
          if(uses_parallelize?, do: "from max.algorithm import parallelize"),
          layout_import,
          if(uses_matmul?, do: "from linalg.matmul import matmul"),
          if(uses_bmm?, do: "from linalg.bmm import batched_matmul"),
          if(uses_bitcast?, do: "from std.memory import bitcast"),
          if(bit_imports != [], do: "from std.bit import #{Enum.join(bit_imports, ", ")}"),
          if(complex_imports != [],
            do: "from std.complex import #{Enum.join(complex_imports, ", ")}"
          ),
          if(math_imports != [], do: "from std.math import #{Enum.join(math_imports, ", ")}")
        ] ++ custom_imports
      )

    cpu_ctx_alias =
      if needs_cpu_ctx? do
        if v14? do
          "comptime _DfmCpuCtx = DeviceContext[CompilationTarget[_mlir_value=_current_target()]()]"
        else
          "comptime _DfmCpuCtx = DeviceContext[]"
        end
      else
        ""
      end

    fft_helpers = if uses_fft?(graph), do: emit_cpu_fft_helpers(), else: ""
    linalg_helpers = emit_cpu_linalg_helpers(graph)

    [
      imports,
      cpu_ctx_alias,
      helper_defs,
      cast_helpers,
      bfmmla_helper,
      quant_helpers,
      fft_helpers,
      linalg_helpers,
      body_code
    ]
    |> Enum.reject(&(&1 == ""))
    |> Enum.join("\n\n")
  end

  defp needs_vectorize?(graph) do
    Enum.any?(Graph.all_stages(graph), fn
      {:fused_elem, st} ->
        st.simd?

      {:split_elem, st} ->
        st.simd?

      {:dot, st} ->
        (simple_gemm?(st) and not simple_float_gemm?(st)) or
          (batched_gemm?(st) and not batched_float_gemm?(st))

      _ ->
        false
    end)
  end

  @doc """
  Returns true when the compiled CPU module requires a persistent `DeviceContext(api="cpu")`
  handle (used by `linalg.matmul`, `linalg.bmm.batched_matmul`, and `max.algorithm.parallelize`).
  """
  @spec needs_cpu_ctx?(Graph.t()) :: boolean()
  def needs_cpu_ctx?(%Graph{} = graph) do
    uses_linalg_matmul?(graph) or uses_linalg_bmm?(graph) or uses_fused_cpu_parallel?(graph)
  end

  defp uses_fused_cpu_parallel?(graph) do
    Enum.any?(Graph.all_stages(graph), fn
      {:rms_norm, _} ->
        true

      {:layer_norm, _} ->
        true

      {:cross_entropy_soft, _} ->
        true

      {:cross_entropy_idx, _} ->
        true

      {:rope, _} ->
        true

      {:split_elem, _} ->
        true

      {:softmax, _} ->
        true

      {:quant_quantize, _} ->
        true

      {:quant_dequantize, _} ->
        true

      {:quant_matmul, _} ->
        true

      {:conv, st} ->
        cpu_conv_im2col_matmul?(st) or not SymDim.static_int?(st.size) or st.size >= 1024

      {:transpose, st} ->
        not SymDim.static_int?(st.size) or st.size >= 16_384

      {:reduce, st} ->
        cpu_reduce_parallel_eligible?(st)

      {:fused_elem, st} ->
        not graph.parallel_range_eligible? and
          (not SymDim.static_int?(st.size) or st.size >= 32_768)

      _ ->
        false
    end)
  end

  defp uses_linalg_matmul?(graph) do
    Enum.any?(Graph.all_stages(graph), fn
      {:dot, st} ->
        simple_float_gemm?(st) or
          (batched_float_gemm?(st) and st.type in [{:f, 16}, {:bf, 16}])

      {:dot_fused, _} ->
        true

      {:conv, st} ->
        cpu_conv_im2col_matmul?(st)

      _ ->
        false
    end)
  end

  defp cpu_conv_im2col_matmul?(st) do
    st.type in [{:f, 32}, {:f, 16}, {:bf, 16}] and
      st.input_type == st.type and
      st.kernel_type == st.type and
      tuple_size(st.out_shape) == 4 and
      st.feature_group_size == 1 and
      st.batch_group_size == 1 and
      st.input_dilation == [1, 1] and
      st.input_permutation == [0, 1, 2, 3] and
      st.kernel_permutation == [0, 1, 2, 3] and
      st.output_permutation == [0, 1, 2, 3]
  end

  defp cpu_reduce_parallel_eligible?(st) do
    in_dims = Tuple.to_list(st.input_shape)
    red_dims = Enum.map(st.axes, &Enum.at(in_dims, &1))
    red_size = Enum.reduce(red_dims, 1, &SymDim.mul(&2, &1))
    total = SymDim.mul(st.size, red_size)

    not SymDim.static_eq?(red_size, 0) and
      st.op in [:sum, :product, :reduce_max, :reduce_min] and
      not Types.complex_type?(st.input_type) and
      not Types.complex_type?(st.type) and
      (not SymDim.static_int?(total) or total >= 32_768)
  end

  defp uses_fused_matmul?(graph) do
    Enum.any?(Graph.all_stages(graph), fn
      {:dot_fused, _} -> true
      _ -> false
    end)
  end

  defp uses_linalg_bmm?(graph) do
    Enum.any?(Graph.all_stages(graph), fn
      {:dot, st} -> batched_float_gemm?(st)
      _ -> false
    end)
  end

  defp uses_fft?(graph) do
    Enum.any?(Graph.all_stages(graph), &match?({:fft, _}, &1))
  end

  defp emit_cpu_linalg_helpers(graph) do
    stages = Graph.all_stages(graph)

    uses_eigh_real? =
      Enum.any?(stages, fn
        {:eigh, st} -> not Types.complex_type?(st.evecs_type)
        _ -> false
      end)

    uses_eigh_complex? =
      Enum.any?(stages, fn
        {:eigh, st} -> Types.complex_type?(st.evecs_type)
        _ -> false
      end)

    uses_svd? = Enum.any?(stages, &match?({:svd, _}, &1))

    [
      if(uses_eigh_real?, do: emit_cpu_eigh_real_helper()),
      if(uses_eigh_complex?, do: emit_cpu_eigh_complex_helper()),
      if(uses_svd?, do: emit_cpu_svd_real_helper())
    ]
    |> Enum.reject(&is_nil/1)
    |> Enum.join("\n\n")
  end

  defp emit_cpu_eigh_real_helper do
    """
    def _dfm_cpu_eigh_real(
        mut a: List[Float64],
        mut w: List[Float64],
        mut v: List[Float64],
        n: Int,
        max_sweeps: Int,
    ):
        for i in range(n):
            for j in range(n):
                v[i * n + j] = Float64(1.0) if i == j else Float64(0.0)
        comptime _TINY = Float64(1.0e-15)
        for _sweep in range(max_sweeps):
            var changed = False
            for p in range(n):
                for q in range(p + 1, n):
                    var apq = a[p * n + q]
                    var abs_apq = abs(apq)
                    var app = a[p * n + p]
                    var aqq = a[q * n + q]
                    var scale = abs(app) + abs(aqq)
                    if abs_apq <= _TINY * (scale if scale > Float64(1.0) else Float64(1.0)):
                        continue
                    changed = True
                    var tau = (aqq - app) / (Float64(2.0) * apq)
                    var t = (
                        Float64(1.0) / (tau + sqrt(Float64(1.0) + tau * tau))
                        if tau >= Float64(0.0)
                        else Float64(-1.0) / (-tau + sqrt(Float64(1.0) + tau * tau))
                    )
                    var c = Float64(1.0) / sqrt(Float64(1.0) + t * t)
                    var s = t * c
                    for k in range(n):
                        if k != p and k != q:
                            var akp = a[k * n + p]
                            var akq = a[k * n + q]
                            var nkp = c * akp - s * akq
                            var nkq = s * akp + c * akq
                            a[k * n + p] = nkp
                            a[p * n + k] = nkp
                            a[k * n + q] = nkq
                            a[q * n + k] = nkq
                        var vkp = v[k * n + p]
                        var vkq = v[k * n + q]
                        v[k * n + p] = c * vkp - s * vkq
                        v[k * n + q] = s * vkp + c * vkq
                    a[p * n + p] = app - t * apq
                    a[q * n + q] = aqq + t * apq
                    a[p * n + q] = Float64(0.0)
                    a[q * n + p] = Float64(0.0)
            if not changed:
                break
        for i in range(n):
            w[i] = a[i * n + i]
        for i in range(n):
            var best = i
            var best_abs = abs(w[i])
            var best_val = w[i]
            for j in range(i + 1, n):
                var cur_abs = abs(w[j])
                var cur_val = w[j]
                if cur_abs > best_abs or (cur_abs == best_abs and cur_val > best_val):
                    best = j
                    best_abs = cur_abs
                    best_val = cur_val
            if best != i:
                var tw = w[i]
                w[i] = w[best]
                w[best] = tw
                for k in range(n):
                    var tv = v[k * n + i]
                    v[k * n + i] = v[k * n + best]
                    v[k * n + best] = tv
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_eigh_complex_helper do
    """
    def _dfm_cpu_eigh_complex(
        mut a: List[ComplexFloat64],
        mut w: List[Float64],
        mut v: List[ComplexFloat64],
        n: Int,
        max_sweeps: Int,
    ):
        for i in range(n):
            for j in range(n):
                v[i * n + j] = (
                    ComplexFloat64(Float64(1.0), Float64(0.0))
                    if i == j
                    else ComplexFloat64(Float64(0.0), Float64(0.0))
                )
        comptime _TINY = Float64(1.0e-15)
        for _sweep in range(max_sweeps):
            var changed = False
            for p in range(n):
                for q in range(p + 1, n):
                    var apq = a[p * n + q]
                    var r = apq.norm()
                    var app = a[p * n + p].re
                    var aqq = a[q * n + q].re
                    var scale = abs(app) + abs(aqq)
                    if r <= _TINY * (scale if scale > Float64(1.0) else Float64(1.0)):
                        continue
                    changed = True
                    var u_re = apq.re / r
                    var u_im = apq.im / r
                    var tau = (aqq - app) / (Float64(2.0) * r)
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
                            var akp = a[k * n + p]
                            var akq = a[k * n + q]
                            var nkp = cc * akp - suc * akq
                            var nkq = su * akp + cc * akq
                            a[k * n + p] = nkp
                            a[p * n + k] = nkp.conj()
                            a[k * n + q] = nkq
                            a[q * n + k] = nkq.conj()
                        var vkp = v[k * n + p]
                        var vkq = v[k * n + q]
                        v[k * n + p] = cc * vkp - suc * vkq
                        v[k * n + q] = su * vkp + cc * vkq
                    a[p * n + p] = ComplexFloat64(app - t * r, Float64(0.0))
                    a[q * n + q] = ComplexFloat64(aqq + t * r, Float64(0.0))
                    a[p * n + q] = ComplexFloat64(Float64(0.0), Float64(0.0))
                    a[q * n + p] = ComplexFloat64(Float64(0.0), Float64(0.0))
            if not changed:
                break
        for i in range(n):
            w[i] = a[i * n + i].re
        for i in range(n):
            var best = i
            var best_abs = abs(w[i])
            var best_val = w[i]
            for j in range(i + 1, n):
                var cur_abs = abs(w[j])
                var cur_val = w[j]
                if cur_abs > best_abs or (cur_abs == best_abs and cur_val > best_val):
                    best = j
                    best_abs = cur_abs
                    best_val = cur_val
            if best != i:
                var tw = w[i]
                w[i] = w[best]
                w[best] = tw
                for k in range(n):
                    var tv = v[k * n + i]
                    v[k * n + i] = v[k * n + best]
                    v[k * n + best] = tv
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_svd_real_helper do
    """
    def _dfm_cpu_svd_real(
        mut u_work: List[Float64],
        mut s_out: List[Float64],
        mut v_work: List[Float64],
        rows: Int,
        cols: Int,
        u_cols: Int,
        max_sweeps: Int,
    ):
        for i in range(cols):
            for j in range(cols):
                v_work[i * cols + j] = Float64(1.0) if i == j else Float64(0.0)
        comptime _TOL = Float64(1.0e-14)
        for _sweep in range(max_sweeps):
            var changed = False
            for p in range(cols):
                for q in range(p + 1, cols):
                    var alpha = Float64(0.0)
                    var beta = Float64(0.0)
                    var gamma = Float64(0.0)
                    for r in range(rows):
                        var wp = u_work[r * u_cols + p]
                        var wq = u_work[r * u_cols + q]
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
                        var wp = u_work[r * u_cols + p]
                        var wq = u_work[r * u_cols + q]
                        u_work[r * u_cols + p] = c * wp - s * wq
                        u_work[r * u_cols + q] = s * wp + c * wq
                    for r in range(cols):
                        var vp = v_work[r * cols + p]
                        var vq = v_work[r * cols + q]
                        v_work[r * cols + p] = c * vp - s * vq
                        v_work[r * cols + q] = s * vp + c * vq
            if not changed:
                break
        for c in range(cols):
            var sq = Float64(0.0)
            for r in range(rows):
                var v = u_work[r * u_cols + c]
                sq += v * v
            s_out[c] = sqrt(sq)
        for i in range(cols):
            var best = i
            var best_s = s_out[i]
            for j in range(i + 1, cols):
                if s_out[j] > best_s:
                    best = j
                    best_s = s_out[j]
            if best != i:
                var ts = s_out[i]
                s_out[i] = s_out[best]
                s_out[best] = ts
                for r in range(rows):
                    var tu = u_work[r * u_cols + i]
                    u_work[r * u_cols + i] = u_work[r * u_cols + best]
                    u_work[r * u_cols + best] = tu
                for r in range(cols):
                    var tv = v_work[r * cols + i]
                    v_work[r * cols + i] = v_work[r * cols + best]
                    v_work[r * cols + best] = tv
        var r_rank = 0
        for c in range(cols):
            if s_out[c] > Float64(1.0e-30):
                var inv_s = Float64(1.0) / s_out[c]
                for r in range(rows):
                    u_work[r * u_cols + c] = u_work[r * u_cols + c] * inv_s
                r_rank += 1
            else:
                s_out[c] = Float64(0.0)
        for c in range(r_rank, u_cols):
            var best_b = 0
            var best_sq = Float64(1.0e300)
            for b in range(rows):
                var rsq = Float64(0.0)
                for j in range(c):
                    var u_bj = u_work[b * u_cols + j]
                    rsq += u_bj * u_bj
                if rsq < best_sq:
                    best_sq = rsq
                    best_b = b
            for r in range(rows):
                u_work[r * u_cols + c] = Float64(1.0) if r == best_b else Float64(0.0)
            for _pass in range(2):
                for j in range(c):
                    var proj = Float64(0.0)
                    for r in range(rows):
                        proj += u_work[r * u_cols + j] * u_work[r * u_cols + c]
                    for r in range(rows):
                        u_work[r * u_cols + c] = u_work[r * u_cols + c] - proj * u_work[r * u_cols + j]
            var nrm_sq = Float64(0.0)
            for r in range(rows):
                var val = u_work[r * u_cols + c]
                nrm_sq += val * val
            var inv_n = Float64(1.0) / sqrt(nrm_sq)
            for r in range(rows):
                u_work[r * u_cols + c] = u_work[r * u_cols + c] * inv_n
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_fft_helpers do
    """
    def _dfm_cpu_fft_radix2(mut buf: List[ComplexFloat64], n: Int, sign: Float64):
        comptime _TWO_PI = Float64(6.283185307179586476925286766559)
        var j = 0
        for i in range(1, n):
            var bit = n >> 1
            while (j & bit) != 0:
                j ^= bit
                bit >>= 1
            j ^= bit
            if i < j:
                var tmp = buf[i]
                buf[i] = buf[j]
                buf[j] = tmp
        var half = 1
        while half < n:
            var step = half << 1
            var ang_step = (sign * _TWO_PI) / Float64(step)
            for blk in range(0, n, step):
                for k in range(half):
                    var w = ComplexFloat64(Float64(1.0), Float64(0.0))
                    if half == 2 and k == 1:
                        w = ComplexFloat64(Float64(0.0), sign)
                    elif k != 0:
                        var a = ang_step * Float64(k)
                        w = ComplexFloat64(cos(a), sin(a))
                    var u = buf[blk + k]
                    var v = w * buf[blk + k + half]
                    buf[blk + k] = u + v
                    buf[blk + k + half] = u - v
            half = step

    def _dfm_cpu_fft_1d(
        in_buf: List[ComplexFloat64],
        mut out_buf: List[ComplexFloat64],
        n: Int,
        is_inv: Bool,
        eps: Float64,
    ):
        comptime _PI = Float64(3.1415926535897932384626433832795)
        comptime _TWO_PI = Float64(6.283185307179586476925286766559)
        var sign = Float64(1.0) if is_inv else Float64(-1.0)
        if n <= 1:
            if n == 1:
                out_buf[0] = in_buf[0]
        elif (n & (n - 1)) == 0:
            for i in range(n):
                out_buf[i] = in_buf[i]
            _dfm_cpu_fft_radix2(out_buf, n, sign)
        elif n <= 64:
            var ang_base = (sign * _TWO_PI) / Float64(n)
            for k in range(n):
                var acc = ComplexFloat64(Float64(0.0), Float64(0.0))
                for j in range(n):
                    var jk = (j * k) % n
                    if jk == 0:
                        acc = acc + in_buf[j]
                    else:
                        var a = ang_base * Float64(jk)
                        acc = acc + in_buf[j] * ComplexFloat64(cos(a), sin(a))
                out_buf[k] = acc
        else:
            var m = 1
            while m < 2 * n - 1:
                m <<= 1
            var w = List[ComplexFloat64](length=n, fill=ComplexFloat64(Float64(0.0), Float64(0.0)))
            var a = List[ComplexFloat64](length=m, fill=ComplexFloat64(Float64(0.0), Float64(0.0)))
            var b = List[ComplexFloat64](length=m, fill=ComplexFloat64(Float64(0.0), Float64(0.0)))
            var two_n = 2 * n
            for k in range(n):
                var k2 = (k * k) % two_n
                var ang = (sign * _PI * Float64(k2)) / Float64(n)
                var wk = ComplexFloat64(cos(ang), sin(ang))
                w[k] = wk
                a[k] = in_buf[k] * wk
                var wkc = wk.conj()
                b[k] = wkc
                if k > 0:
                    b[m - k] = wkc
            _dfm_cpu_fft_radix2(a, m, Float64(-1.0))
            _dfm_cpu_fft_radix2(b, m, Float64(-1.0))
            for i in range(m):
                a[i] = a[i] * b[i]
            _dfm_cpu_fft_radix2(a, m, Float64(1.0))
            var inv_m = Float64(1.0) / Float64(m)
            for k in range(n):
                var c = a[k] * w[k]
                out_buf[k] = ComplexFloat64(c.re * inv_m, c.im * inv_m)
        if is_inv and n > 0:
            var inv_n = Float64(1.0) / Float64(n)
            for k in range(n):
                out_buf[k] = ComplexFloat64(out_buf[k].re * inv_n, out_buf[k].im * inv_n)
        for k in range(n):
            var v = out_buf[k]
            if abs(v.re) <= eps:
                v.re = Float64(0.0)
            if abs(v.im) <= eps:
                v.im = Float64(0.0)
            out_buf[k] = v
    """
    |> String.trim_trailing()
  end

  ## Single-stage parallel range fast path (multi-core pthread fan-out + per-core SIMD)

  defp emit_parallel_range_body(graph) do
    [{:fused_elem, st}] = graph.stages
    [out] = graph.outputs
    out_scalar = Types.mojo_scalar(st.type)

    input_bindings =
      Enum.map_join(graph.inputs, "\n", fn inp ->
        sc = Types.mojo_scalar(inp.type)

        "    var b_#{inp.node_id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(inputs[unsafe_offset=#{inp.slot}]))"
      end)

    out_binding =
      "    var b_#{out.node_id} = Pointer[#{out_scalar}, MutAnyOrigin](unsafe_from_address=Int(outputs[unsafe_offset=#{out.slot}]))"

    body =
      if st.simd? do
        emit_fused_simd_range(st, graph.nodes, Types.mojo_dtype(st.type), "start_idx", "end_idx")
      else
        emit_fused_scalar_range(st, graph.nodes, "start_idx", "end_idx")
      end

    range_dim_header =
      case Ops.used_dim_indices(body) do
        [] ->
          "    _ = dims_ptr\n    _ = num_dims"

        idxs ->
          "    _ = num_dims\n" <>
            Enum.map_join(idxs, "\n", fn i ->
              "    var _dim_#{i} = dims_ptr[unsafe_offset=#{i}]"
            end)
      end

    size_expr = SymDim.to_mojo_int(st.size)

    entry_dim_header =
      case Ops.used_dim_indices(size_expr) do
        [] ->
          ""

        idxs ->
          Enum.map_join(idxs, "\n", fn i ->
            "    var _dim_#{i} = dims_ptr[unsafe_offset=#{i}]"
          end) <> "\n"
      end

    """
    @export("dfm_entry_range")
    def dfm_entry_range(
        inputs: Pointer[UInt64, MutAnyOrigin],
        outputs: Pointer[UInt64, MutAnyOrigin],
        start_idx: Int64,
        end_idx: Int64,
        cpu_ctx_addr: UInt64,
        dims_ptr: Pointer[Int64, MutAnyOrigin],
        num_dims: Int64,
    ) abi("C") -> c_int:
        _ = cpu_ctx_addr
    #{range_dim_header}
    #{input_bindings}
    #{out_binding}
        var s = Int(start_idx)
        var e = Int(end_idx)
    #{body}
        return 0

    @export("dfm_entry")
    def dfm_entry(
        inputs: Pointer[UInt64, MutAnyOrigin],
        outputs: Pointer[UInt64, MutAnyOrigin],
        cpu_ctx_addr: UInt64,
        dims_ptr: Pointer[Int64, MutAnyOrigin],
        num_dims: Int64,
    ) abi("C") -> c_int:
    #{entry_dim_header}    return dfm_entry_range(inputs, outputs, Int64(0), Int64(#{size_expr}), cpu_ctx_addr, dims_ptr, num_dims)
    """
  end

  ## General multi-stage CPU module

  defp emit_multistage_body(graph, v14?) do
    buf_map = build_buffer_map(graph)

    input_bindings =
      Enum.map_join(graph.inputs, "\n", fn inp ->
        sc = Types.mojo_scalar(inp.type)

        "    var b_#{inp.node_id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(inputs[unsafe_offset=#{inp.slot}]))"
      end)

    output_bindings =
      Enum.map_join(graph.outputs, "\n", fn out ->
        sc = Types.mojo_scalar(out.type)

        "    var out_#{out.slot} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(outputs[unsafe_offset=#{out.slot}]))"
      end)

    # Map primary output node_id to its output slot pointer directly to avoid extra copy
    primary_out_aliases =
      graph.outputs
      |> Enum.uniq_by(& &1.node_id)
      |> Enum.reject(fn out -> Enum.any?(graph.inputs, &(&1.node_id == out.node_id)) end)
      |> Enum.map_join("\n", fn out ->
        "    var b_#{out.node_id} = out_#{out.slot}"
      end)

    temp_allocs =
      Enum.map_join(graph.temp_buffers, "\n", fn tmp ->
        sc = Types.mojo_scalar(tmp.type)
        fill = Types.format_literal(0, tmp.type)
        cnt = SymDim.to_mojo_int(SymDim.max_one(tmp.size))

        """
            var _tmp_list_#{tmp.node_id} = List[#{sc}](length=#{cnt}, fill=#{fill})
            var b_#{tmp.node_id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(_tmp_list_#{tmp.node_id}.unsafe_ptr()))
        """
        |> String.trim_trailing()
      end)

    stage_blocks =
      Enum.map_join(graph.stages, "\n\n", fn stage ->
        emit_stage(stage, graph.nodes, buf_map, v14?)
      end)

    # Copy any output that directly aliases an input or duplicates an earlier output
    extra_copies =
      graph.outputs
      |> Enum.with_index()
      |> Enum.flat_map(fn {out, idx} ->
        is_input? = Enum.any?(graph.inputs, &(&1.node_id == out.node_id))
        earlier_same? = Enum.any?(Enum.take(graph.outputs, idx), &(&1.node_id == out.node_id))

        if is_input? or earlier_same? do
          [
            """
                for _i in range(#{SymDim.to_mojo_int(out.size)}):
                    out_#{out.slot}[unsafe_offset=_i] = b_#{out.node_id}[unsafe_offset=_i]
            """
            |> String.trim_trailing()
          ]
        else
          []
        end
      end)
      |> Enum.join("\n")

    # Keep owning temp Lists alive past all stages so ASAP destruction never frees a live unsafe_ptr.
    temp_keepalives =
      Enum.map_join(graph.temp_buffers, "\n", fn tmp ->
        "    _ = _tmp_list_#{tmp.node_id}^"
      end)

    cpu_ctx_binding =
      if needs_cpu_ctx?(graph) do
        "    var _cpu_ctx = Pointer[_DfmCpuCtx, MutAnyOrigin](unsafe_from_address=Int(cpu_ctx_addr))"
      else
        "    _ = cpu_ctx_addr"
      end

    body_sections =
      [
        input_bindings,
        output_bindings,
        primary_out_aliases,
        temp_allocs,
        stage_blocks,
        extra_copies,
        temp_keepalives
      ]
      |> Enum.reject(&(&1 == ""))

    dim_header =
      case body_sections |> Enum.join("\n") |> Ops.used_dim_indices() do
        [] ->
          ["    _ = dims_ptr", "    _ = num_dims"]

        idxs ->
          ["    _ = num_dims"] ++
            Enum.map(idxs, fn i -> "    var _dim_#{i} = dims_ptr[unsafe_offset=#{i}]" end)
      end

    sections =
      ([cpu_ctx_binding] ++ dim_header ++ body_sections)
      |> Enum.join("\n")

    custom_defs =
      Graph.all_stages(graph)
      |> Enum.flat_map(fn
        {:custom_kernel, %{id: id, spec: %{cpu: cpu_src, cpu_symbol: sym}}}
        when is_binary(cpu_src) ->
          kname = "_dfm_custom_cpu_#{id}_#{sym}"
          [Ops.rename_mojo_def(cpu_src, sym, kname)]

        _ ->
          []
      end)
      |> Enum.join("\n\n")

    uses_raising? =
      uses_linalg_matmul?(graph) or uses_linalg_bmm?(graph) or
        Enum.any?(Graph.all_stages(graph), fn
          {:custom_kernel, %{spec: %{cpu_raises?: true}}} -> true
          _ -> false
        end)

    entry_fn =
      if uses_raising? do
        indented =
          sections
          |> String.split("\n")
          |> Enum.map_join("\n", &("    " <> &1))

        """
        @export("dfm_entry")
        def dfm_entry(
            inputs: Pointer[UInt64, MutAnyOrigin],
            outputs: Pointer[UInt64, MutAnyOrigin],
            cpu_ctx_addr: UInt64,
            dims_ptr: Pointer[Int64, MutAnyOrigin],
            num_dims: Int64,
        ) abi("C") -> c_int:
            try:
        #{indented}
                return 0
            except:
                return -1
        """
      else
        """
        @export("dfm_entry")
        def dfm_entry(
            inputs: Pointer[UInt64, MutAnyOrigin],
            outputs: Pointer[UInt64, MutAnyOrigin],
            cpu_ctx_addr: UInt64,
            dims_ptr: Pointer[Int64, MutAnyOrigin],
            num_dims: Int64,
        ) abi("C") -> c_int:
        #{sections}
            return 0
        """
      end

    [custom_defs, entry_fn]
    |> Enum.reject(&(&1 == ""))
    |> Enum.join("\n\n")
  end

  defp build_buffer_map(graph) do
    ids =
      Enum.map(graph.inputs, & &1.node_id) ++
        Enum.map(graph.temp_buffers, & &1.node_id) ++
        Enum.map(graph.outputs, & &1.node_id)

    Map.new(ids, fn id -> {id, "b_#{id}"} end)
  end

  ## Stage Emitters

  defp emit_stage({:fused_elem, st}, all_nodes, _buf_map, _v14?) do
    if SymDim.static_eq?(st.size, 0) do
      "    # stage #{st.id}: empty fused elementwise"
    else
      header = "    # stage #{st.id}: fused elementwise (simd=#{st.simd?})"

      body =
        if st.simd? do
          emit_fused_simd_fixed(st, all_nodes, Types.mojo_dtype(st.type))
        else
          emit_fused_scalar_fixed(st, all_nodes)
        end

      header <> "\n" <> body
    end
  end

  defp emit_stage({:view_alias, st}, _all_nodes, _buf_map, _v14?) do
    elem_off = Map.get(st, :elem_offset, 0)

    if SymDim.static_eq?(elem_off, 0) do
      "    # stage #{st.id}: zero-copy view alias -> b_#{st.src}\n    var b_#{st.out_node} = b_#{st.src}"
    else
      # CPU complex buffers are already typed Pointer[ComplexFloat32/64], so elem_off
      # indexes directly in logical tensor elements.
      ptr_off = SymDim.to_mojo_int(elem_off)

      "    # stage #{st.id}: zero-copy offset view alias -> b_#{st.src} + #{ptr_off}\n    var b_#{st.out_node} = b_#{st.src}.unsafe_offset(#{ptr_off})"
    end
  end

  defp emit_stage({:reduce, st}, _all_nodes, _buf_map, _v14?) do
    emit_reduce(st)
  end

  defp emit_stage({:arg_reduce, st}, _all_nodes, _buf_map, _v14?) do
    emit_arg_reduce(st)
  end

  defp emit_stage({:custom_reduce, st}, _all_nodes, _buf_map, _v14?) do
    emit_custom_reduce(st)
  end

  defp emit_stage({:window_reduce, st}, _all_nodes, _buf_map, _v14?) do
    emit_window_reduce(st)
  end

  defp emit_stage({:custom_window_reduce, st}, _all_nodes, _buf_map, _v14?) do
    emit_custom_window_reduce(st)
  end

  defp emit_stage({:window_scatter, st}, _all_nodes, _buf_map, _v14?) do
    emit_window_scatter(st)
  end

  defp emit_stage({:sort, st}, _all_nodes, _buf_map, _v14?) do
    emit_sort(st)
  end

  defp emit_stage({:conv, st}, _all_nodes, _buf_map, v14?) do
    emit_conv(st, v14?)
  end

  defp emit_stage({:triangular_solve, st}, _all_nodes, _buf_map, _v14?) do
    emit_triangular_solve(st)
  end

  defp emit_stage({:fft, st}, _all_nodes, _buf_map, _v14?) do
    emit_fft(st)
  end

  defp emit_stage({:eigh, st}, _all_nodes, _buf_map, _v14?) do
    emit_eigh(st)
  end

  defp emit_stage({:svd, st}, _all_nodes, _buf_map, _v14?) do
    emit_svd(st)
  end

  defp emit_stage({:quant_quantize, st}, _all_nodes, _buf_map, _v14?) do
    emit_cpu_quant_quantize(st)
  end

  defp emit_stage({:quant_dequantize, st}, _all_nodes, _buf_map, _v14?) do
    emit_cpu_quant_dequantize(st)
  end

  defp emit_stage({:quant_matmul, st}, _all_nodes, _buf_map, _v14?) do
    emit_cpu_quant_matmul(st)
  end

  defp emit_stage({:dot, st}, _all_nodes, _buf_map, v14?) do
    cond do
      simple_float_gemm?(st) -> emit_linalg_gemm_2d(st, v14?)
      batched_float_gemm?(st) -> emit_linalg_batched_gemm(st, v14?)
      simple_gemm?(st) -> emit_gemm_2d(st)
      batched_gemm?(st) -> emit_batched_gemm(st)
      true -> emit_general_dot(st)
    end
  end

  defp emit_stage({:dot_fused, st}, all_nodes, _buf_map, v14?) do
    emit_linalg_gemm_2d_fused(st, all_nodes, v14?)
  end

  defp emit_stage({:rms_norm, st}, _all_nodes, _buf_map, _v14?) do
    emit_cpu_rms_norm(st)
  end

  defp emit_stage({:layer_norm, st}, all_nodes, _buf_map, _v14?) do
    emit_cpu_layer_norm(st, all_nodes)
  end

  defp emit_stage({:cross_entropy_soft, st}, _all_nodes, _buf_map, _v14?) do
    emit_cpu_cross_entropy_soft(st)
  end

  defp emit_stage({:cross_entropy_idx, st}, _all_nodes, _buf_map, _v14?) do
    emit_cpu_cross_entropy_idx(st)
  end

  defp emit_stage({:rope, st}, _all_nodes, _buf_map, _v14?) do
    emit_cpu_rope(st)
  end

  defp emit_stage({:split_elem, st}, all_nodes, _buf_map, _v14?) do
    emit_cpu_split_elem(st, all_nodes)
  end

  defp emit_stage({:softmax, st}, _all_nodes, _buf_map, _v14?) do
    emit_cpu_softmax(st)
  end

  defp emit_stage({:transpose, st}, _all_nodes, _buf_map, _v14?) do
    emit_transpose(st)
  end

  defp emit_stage({:slice, st}, _all_nodes, _buf_map, _v14?) do
    emit_slice(st)
  end

  defp emit_stage({:put_slice, st}, _all_nodes, _buf_map, _v14?) do
    emit_put_slice(st)
  end

  defp emit_stage({:reverse, st}, _all_nodes, _buf_map, _v14?) do
    emit_reverse(st)
  end

  defp emit_stage({:pad, st}, _all_nodes, _buf_map, _v14?) do
    emit_pad(st)
  end

  defp emit_stage({:gather, st}, _all_nodes, _buf_map, _v14?) do
    emit_gather(st)
  end

  defp emit_stage({:indexed_scatter, st}, _all_nodes, _buf_map, _v14?) do
    emit_indexed_scatter(st)
  end

  defp emit_stage({:concatenate, st}, _all_nodes, _buf_map, _v14?) do
    emit_concatenate(st)
  end

  defp emit_stage({:cond, st}, all_nodes, buf_map, v14?) do
    emit_cond(st, all_nodes, buf_map, v14?)
  end

  defp emit_stage({:while, st}, all_nodes, buf_map, v14?) do
    emit_while(st, all_nodes, buf_map, v14?)
  end

  defp emit_stage({:custom_kernel, st}, _all_nodes, _buf_map, _v14?) do
    kname = "_dfm_custom_cpu_#{st.id}_#{st.spec.cpu_symbol}"
    dyn_args = Enum.map(st.spec.dynamic_args, &SymDim.to_mojo_i64/1)
    call_args = Enum.join(Enum.map(st.inputs ++ st.outputs, &"b_#{&1}") ++ dyn_args, ", ")
    label = st.spec.name || st.spec.cpu_symbol
    "    # stage #{st.id}: custom Mojo CPU kernel (#{label})\n    #{kname}(#{call_args})"
  end

  ## Fused Elementwise (SIMD & Scalar)

  defp emit_fused_simd_range(st, all_nodes, _out_dtype, _start_var, _end_var) do
    {stmts, _out_var} = emit_fused_body_stmts(st, all_nodes, "width", "idx", "        ")
    simd_dtype = Types.mojo_dtype(Types.compute_type(st.type))

    stores =
      st
      |> Map.get(:out_nodes, [st.out_node])
      |> Enum.map_join("\n", fn oid ->
        "        b_#{oid}.unsafe_store[width=width](idx, v_#{oid})"
      end)

    """
        comptime nelts_#{st.id} = simd_width_of[#{simd_dtype}]()
        var count_#{st.id} = e - s
        def _stage_#{st.id}[width: Int](_off: Int) {imm}:
            var idx = s + _off
    #{stmts}
    #{stores}
        vectorize[nelts_#{st.id}](count_#{st.id}, _stage_#{st.id})
    """
    |> String.trim_trailing()
  end

  defp emit_fused_scalar_range(st, all_nodes, _start_var, _end_var) do
    {stmts, _out_var} = emit_fused_body_stmts(st, all_nodes, nil, "idx", "        ")

    stores =
      st
      |> Map.get(:out_nodes, [st.out_node])
      |> Enum.map_join("\n", fn oid ->
        "        b_#{oid}[unsafe_offset=idx] = v_#{oid}"
      end)

    """
        for idx in range(s, e):
    #{stmts}
    #{stores}
    """
    |> String.trim_trailing()
  end

  defp emit_fused_simd_fixed(st, all_nodes, _out_dtype) do
    {stmts, _out_var} = emit_fused_body_stmts(st, all_nodes, "width", "idx", "                ")
    size_e = SymDim.to_mojo_int(st.size)
    simd_dtype = Types.mojo_dtype(Types.compute_type(st.type))

    stores =
      st
      |> Map.get(:out_nodes, [st.out_node])
      |> Enum.map_join("\n", fn oid ->
        "                b_#{oid}.unsafe_store[width=width](idx, v_#{oid})"
      end)

    if SymDim.static_int?(st.size) and st.size < 32_768 do
      {stmts_s, _} = emit_fused_body_stmts(st, all_nodes, "width", "idx", "        ")

      stores_s =
        st
        |> Map.get(:out_nodes, [st.out_node])
        |> Enum.map_join("\n", fn oid ->
          "        b_#{oid}.unsafe_store[width=width](idx, v_#{oid})"
        end)

      """
          comptime nelts_#{st.id} = simd_width_of[#{simd_dtype}]()
          def _stage_#{st.id}[width: Int](idx: Int) {imm}:
      #{stmts_s}
      #{stores_s}
          if #{size_e} > 0:
              vectorize[nelts_#{st.id}](#{size_e}, _stage_#{st.id})
      """
      |> String.trim_trailing()
    else
      """
          var _fsz_#{st.id} = #{size_e}
          if _fsz_#{st.id} > 0:
              comptime nelts_#{st.id} = simd_width_of[#{simd_dtype}]()
              def _stage_#{st.id}_range(_rs: Int, _re: Int) {imm}:
                  def _stage_#{st.id}[width: Int](_off: Int) {imm}:
                      var idx = _rs + _off
      #{stmts}
      #{stores}
                  vectorize[nelts_#{st.id}](_re - _rs, _stage_#{st.id})
              if _fsz_#{st.id} >= 32768:
                  var _nw_#{st.id} = min(max(1, num_physical_cores()), _fsz_#{st.id} // 4096)
                  var _csize_#{st.id} = max(4096, _fsz_#{st.id} // (_nw_#{st.id} * 8))
                  var _cur_raw_#{st.id} = alloc(Layout[Atomic[Int64]](count=1)).unsafe_leak()
                  _cur_raw_#{st.id}.unsafe_write(Atomic[Int64](0))
                  var _cur_#{st.id} = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(_cur_raw_#{st.id}))
                  def _stage_#{st.id}_w(_t: Int) {imm}:
                      while True:
                          var _rs = Int(_cur_#{st.id}[].fetch_add(Int64(_csize_#{st.id})))
                          if _rs >= _fsz_#{st.id}:
                              break
                          _stage_#{st.id}_range(_rs, min(_fsz_#{st.id}, _rs + _csize_#{st.id}))
                  parallelize(_stage_#{st.id}_w, _nw_#{st.id})
                  _cur_raw_#{st.id}.unsafe_free()
              else:
                  _stage_#{st.id}_range(0, _fsz_#{st.id})
      """
      |> String.trim_trailing()
    end
  end

  defp emit_fused_scalar_fixed(st, all_nodes) do
    size_e = SymDim.to_mojo_int(st.size)

    if SymDim.static_int?(st.size) and st.size < 32_768 do
      {stmts, _out_var} = emit_fused_body_stmts(st, all_nodes, nil, "idx", "        ")

      stores =
        st
        |> Map.get(:out_nodes, [st.out_node])
        |> Enum.map_join("\n", fn oid ->
          "        b_#{oid}[unsafe_offset=idx] = v_#{oid}"
        end)

      """
          for idx in range(#{size_e}):
      #{stmts}
      #{stores}
      """
      |> String.trim_trailing()
    else
      {stmts, _out_var} = emit_fused_body_stmts(st, all_nodes, nil, "idx", "                ")

      stores =
        st
        |> Map.get(:out_nodes, [st.out_node])
        |> Enum.map_join("\n", fn oid ->
          "                b_#{oid}[unsafe_offset=idx] = v_#{oid}"
        end)

      """
          var _fsz_#{st.id} = #{size_e}
          if _fsz_#{st.id} > 0:
              def _stage_#{st.id}_range(_rs: Int, _re: Int) {imm}:
                  for idx in range(_rs, _re):
      #{stmts}
      #{stores}
              if _fsz_#{st.id} >= 32768:
                  var _nw_#{st.id} = min(max(1, num_physical_cores()), _fsz_#{st.id} // 4096)
                  var _csize_#{st.id} = max(4096, _fsz_#{st.id} // (_nw_#{st.id} * 8))
                  var _cur_raw_#{st.id} = alloc(Layout[Atomic[Int64]](count=1)).unsafe_leak()
                  _cur_raw_#{st.id}.unsafe_write(Atomic[Int64](0))
                  var _cur_#{st.id} = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(_cur_raw_#{st.id}))
                  def _stage_#{st.id}_w(_t: Int) {imm}:
                      while True:
                          var _rs = Int(_cur_#{st.id}[].fetch_add(Int64(_csize_#{st.id})))
                          if _rs >= _fsz_#{st.id}:
                              break
                          _stage_#{st.id}_range(_rs, min(_fsz_#{st.id}, _rs + _csize_#{st.id}))
                  parallelize(_stage_#{st.id}_w, _nw_#{st.id})
                  _cur_raw_#{st.id}.unsafe_free()
              else:
                  _stage_#{st.id}_range(0, _fsz_#{st.id})
      """
      |> String.trim_trailing()
    end
  end

  defp emit_fused_body_stmts(st, all_nodes, width, idx_var, indent) do
    scope_ids = MapSet.new(st.nodes, & &1.id)
    buf_fn = fn id -> "b_#{id}" end

    # Pre-load any external materialized inputs used directly (not solely via :broadcast)
    direct_ext =
      st.nodes
      |> Enum.flat_map(fn node ->
        if node.op == :broadcast, do: [], else: node.args
      end)
      |> Enum.filter(&(not MapSet.member?(scope_ids, &1)))
      |> Enum.uniq()
      |> Enum.sort()

    ext_loads =
      Enum.map(direct_ext, fn eid ->
        node = Map.fetch!(all_nodes, eid)

        expr =
          cond do
            SymDim.static_eq?(Types.shape_size(node.shape), 1) ->
              v = "b_#{eid}[unsafe_offset=0]"
              if width, do: "SIMD[#{Types.mojo_dtype(node.type)}, #{width}](#{v})", else: v

            width != nil ->
              "b_#{eid}.unsafe_load[width=#{width}](#{idx_var})"

            true ->
              "b_#{eid}[unsafe_offset=#{idx_var}]"
          end

        "#{indent}var v_#{eid} = #{expr}"
      end)

    ref_fn = fn id -> "v_#{id}" end

    node_stmts =
      Enum.map(st.nodes, fn node ->
        expr = Ops.emit_node_expr(node, all_nodes, width, idx_var, ref_fn, buf_fn)
        "#{indent}var v_#{node.id} = #{expr}"
      end)

    {Enum.join(ext_loads ++ node_stmts, "\n"), "v_#{st.out_node}"}
  end

  ## Reductions

  defp emit_reduce(st) do
    in_dims = Tuple.to_list(st.input_shape)
    rank = length(in_dims)
    in_strides = Types.row_major_strides(st.input_shape)
    red_axes = st.axes
    kept_axes = Enum.to_list(0..(rank - 1)//1) -- red_axes

    kept_dims = Enum.map(kept_axes, &Enum.at(in_dims, &1))
    kept_strides = Types.row_major_strides(List.to_tuple(kept_dims))
    red_dims = Enum.map(red_axes, &Enum.at(in_dims, &1))
    red_strides = Types.row_major_strides(List.to_tuple(red_dims))
    red_size = Enum.reduce(red_dims, 1, &SymDim.mul(&2, &1))

    acc_type =
      if st.op in [:sum, :product] and st.type in [{:f, 16}, {:bf, 16}],
        do: {:f, 32},
        else: Types.compute_type(st.type)

    in_ct = Types.compute_type(st.input_type)

    cast_elem = fn expr ->
      cond do
        st.op in [:all, :any] and Types.complex_type?(st.input_type) ->
          z = Types.format_literal(0.0, Types.complex_component_type(st.input_type))
          "(UInt8(1) if ((#{expr}).re != #{z} or (#{expr}).im != #{z}) else UInt8(0))"

        st.op in [:all, :any] ->
          zero_in = Types.format_literal(0, in_ct)
          "(UInt8(1) if (#{Types.to_compute(expr, st.input_type)}) != #{zero_in} else UInt8(0))"

        true ->
          Types.cast_expr(expr, st.input_type, acc_type)
      end
    end

    contiguous_suffix? =
      red_axes == Enum.to_list((rank - length(red_axes))..(rank - 1)//1)

    header = "    # stage #{st.id}: reduce #{st.op} axes=#{inspect(red_axes)}"

    if SymDim.static_eq?(red_size, 0) do
      init = reduce_identity(st.op, st.type)

      """
      #{header}
          for _o in range(#{SymDim.to_mojo_int(st.size)}):
              b_#{st.out_node}[unsafe_offset=_o] = #{init}
      """
      |> String.trim_trailing()
    else
      {base_expr, elem_idx_expr} =
        if contiguous_suffix? do
          {"_o * #{SymDim.to_mojo_int(red_size)}", "_base + _r"}
        else
          base_terms =
            kept_axes
            |> Enum.with_index()
            |> Enum.map(fn {ax, k_pos} ->
              c = Ops.coord_expr("_o", k_pos, kept_dims, kept_strides)
              s = Enum.at(in_strides, ax)
              if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(s)}"
            end)

          base = if base_terms == [], do: "0", else: Enum.join(base_terms, " + ")

          red_terms =
            red_axes
            |> Enum.with_index()
            |> Enum.map(fn {ax, r_pos} ->
              c = Ops.coord_expr("_r", r_pos, red_dims, red_strides)
              s = Enum.at(in_strides, ax)
              if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(s)}"
            end)

          red_off = if red_terms == [], do: "0", else: Enum.join(red_terms, " + ")
          {base, "_base + #{red_off}"}
        end

      first_val = cast_elem.("b_#{st.input}[unsafe_offset=_base]")
      next_val = cast_elem.("b_#{st.input}[unsafe_offset=#{elem_idx_expr}]")
      update = reduce_update(st.op, "_acc", next_val, acc_type)
      out_val = Types.cast_expr("_acc", acc_type, st.type)
      out_sz_e = SymDim.to_mojo_int(st.size)
      red_sz_e = SymDim.to_mojo_int(red_size)

      cond do
        cpu_reduce_parallel_eligible?(st) and contiguous_suffix? and SymDim.static_eq?(st.size, 1) ->
          acc_sc = Types.mojo_scalar(acc_type)
          acc_dt = Types.mojo_dtype(acc_type)

          combine_up =
            reduce_update(st.op, "_acc", "_parts_#{st.id}[unsafe_offset=_pi]", acc_type)

          simd_sum_fast? =
            st.op == :sum and st.input_type == acc_type and acc_type in [{:f, 32}, {:f, 64}]

          worker_inner =
            if simd_sum_fast? do
              """
                      comptime _RW_#{st.id} = simd_width_of[#{acc_dt}]() * 2
                      var _vsum = SIMD[#{acc_dt}, _RW_#{st.id}](0)
                      var _ri = _rs
                      while _ri + _RW_#{st.id} <= _re:
                          _vsum = _vsum + b_#{st.input}.unsafe_load[width=_RW_#{st.id}](_ri)
                          _ri += _RW_#{st.id}
                      var _acc = _vsum.reduce_add()
                      while _ri < _re:
                          _acc = _acc + b_#{st.input}[unsafe_offset=_ri]
                          _ri += 1
              """
              |> String.trim_trailing()
            else
              first_w = cast_elem.("b_#{st.input}[unsafe_offset=_rs]")
              next_w = cast_elem.("b_#{st.input}[unsafe_offset=_ri]")
              up_w = reduce_update(st.op, "_acc", next_w, acc_type)

              """
                      var _acc = #{first_w}
                      for _ri in range(_rs + 1, _re):
                          #{up_w}
              """
              |> String.trim_trailing()
            end

          init_val = reduce_identity(st.op, st.type)

          """
          #{header}
              var _rtot_#{st.id} = #{red_sz_e}
              if _rtot_#{st.id} >= 32768:
                  var _nw_#{st.id} = min(max(1, num_physical_cores()), _rtot_#{st.id} // 8192)
                  var _parts_raw_#{st.id} = alloc(Layout[#{acc_sc}](count=_nw_#{st.id})).unsafe_leak()
                  var _parts_#{st.id} = Pointer[#{acc_sc}, MutAnyOrigin](unsafe_from_address=Int(_parts_raw_#{st.id}))
                  try:
                      def _red_w_#{st.id}(_t: Int) {imm}:
                          var _rs = (_t * _rtot_#{st.id}) // _nw_#{st.id}
                          var _re = ((_t + 1) * _rtot_#{st.id}) // _nw_#{st.id}
          #{indent_cpu_lines(worker_inner, "        ")}
                          _parts_#{st.id}[unsafe_offset=_t] = _acc
                      parallelize(_red_w_#{st.id}, _nw_#{st.id})
                      var _acc = _parts_#{st.id}[unsafe_offset=0]
                      for _pi in range(1, _nw_#{st.id}):
                          #{combine_up}
                      b_#{st.out_node}[unsafe_offset=0] = #{out_val}
                  finally:
                      _parts_raw_#{st.id}.unsafe_free()
              elif _rtot_#{st.id} > 0:
                  var _base = 0
                  var _acc = #{first_val}
                  for _r in range(1, _rtot_#{st.id}):
                      #{update}
                  b_#{st.out_node}[unsafe_offset=0] = #{out_val}
              else:
                  b_#{st.out_node}[unsafe_offset=0] = #{init_val}
          """
          |> String.trim_trailing()

        cpu_reduce_parallel_eligible?(st) ->
          simd_row_sum? =
            contiguous_suffix? and st.op == :sum and st.input_type == acc_type and
              acc_type in [{:f, 32}, {:f, 64}]

          acc_dt = Types.mojo_dtype(acc_type)

          row_reduce_body =
            if simd_row_sum? do
              """
                      var _base = _o * _rtot_#{st.id}
                      comptime _RW_#{st.id} = simd_width_of[#{acc_dt}]() * 2
                      var _vsum = SIMD[#{acc_dt}, _RW_#{st.id}](0)
                      var _ri = 0
                      while _ri + _RW_#{st.id} <= _rtot_#{st.id}:
                          _vsum = _vsum + b_#{st.input}.unsafe_load[width=_RW_#{st.id}](_base + _ri)
                          _ri += _RW_#{st.id}
                      var _acc = _vsum.reduce_add()
                      while _ri < _rtot_#{st.id}:
                          _acc = _acc + b_#{st.input}[unsafe_offset=_base + _ri]
                          _ri += 1
                      b_#{st.out_node}[unsafe_offset=_o] = #{out_val}
              """
              |> String.trim_trailing()
            else
              """
                      var _base = #{base_expr}
                      var _acc = #{first_val}
                      for _r in range(1, _rtot_#{st.id}):
                          #{update}
                      b_#{st.out_node}[unsafe_offset=_o] = #{out_val}
              """
              |> String.trim_trailing()
            end

          init_val = reduce_identity(st.op, st.type)

          """
          #{header}
              var _osz_#{st.id} = #{out_sz_e}
              var _rtot_#{st.id} = #{red_sz_e}
              if _osz_#{st.id} > 0 and _rtot_#{st.id} > 0:
                  def _red_range_#{st.id}(_os: Int, _oe: Int) {imm}:
                      for _o in range(_os, _oe):
          #{indent_cpu_lines(row_reduce_body, "        ")}
                  if _osz_#{st.id} >= 64 and _osz_#{st.id} * _rtot_#{st.id} >= 32768:
                      var _nw_#{st.id} = min(max(1, num_physical_cores()), _osz_#{st.id} // 4)
                      var _csize_#{st.id} = max(4, _osz_#{st.id} // (_nw_#{st.id} * 8))
                      var _cur_raw_#{st.id} = alloc(Layout[Atomic[Int64]](count=1)).unsafe_leak()
                      _cur_raw_#{st.id}.unsafe_write(Atomic[Int64](0))
                      var _cur_#{st.id} = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(_cur_raw_#{st.id}))
                      def _red_w_#{st.id}(_t: Int) {imm}:
                          while True:
                              var _os = Int(_cur_#{st.id}[].fetch_add(Int64(_csize_#{st.id})))
                              if _os >= _osz_#{st.id}:
                                  break
                              _red_range_#{st.id}(_os, min(_osz_#{st.id}, _os + _csize_#{st.id}))
                      parallelize(_red_w_#{st.id}, _nw_#{st.id})
                      _cur_raw_#{st.id}.unsafe_free()
                  else:
                      _red_range_#{st.id}(0, _osz_#{st.id})
              elif _osz_#{st.id} > 0:
                  for _o in range(_osz_#{st.id}):
                      b_#{st.out_node}[unsafe_offset=_o] = #{init_val}
          """
          |> String.trim_trailing()

        true ->
          """
          #{header}
              for _o in range(#{out_sz_e}):
                  var _base = #{base_expr}
                  var _acc = #{first_val}
                  for _r in range(1, #{red_sz_e}):
                      #{update}
                  b_#{st.out_node}[unsafe_offset=_o] = #{out_val}
          """
          |> String.trim_trailing()
      end
    end
  end

  defp reduce_identity(:sum, type), do: Types.format_literal(0, type)
  defp reduce_identity(:product, type), do: Types.format_literal(1, type)
  defp reduce_identity(:all, _type), do: "UInt8(1)"
  defp reduce_identity(:any, _type), do: "UInt8(0)"

  defp reduce_identity(:reduce_max, {kind, _} = type) when kind in [:f, :bf, :f8_e4m3fn],
    do: Types.format_literal(:neg_infinity, type)

  defp reduce_identity(:reduce_max, {:u, bits}), do: Types.format_literal(0, {:u, bits})
  defp reduce_identity(:reduce_max, {:s, 8}), do: "Int8(-128)"
  defp reduce_identity(:reduce_max, {:s, 16}), do: "Int16(-32768)"
  defp reduce_identity(:reduce_max, {:s, 32}), do: "Int32(-2147483648)"
  defp reduce_identity(:reduce_max, {:s, 64}), do: "Int64(-9223372036854775807)"

  defp reduce_identity(:reduce_min, {kind, _} = type) when kind in [:f, :bf, :f8_e4m3fn],
    do: Types.format_literal(:infinity, type)

  defp reduce_identity(:reduce_min, {:u, 8}), do: "UInt8(255)"
  defp reduce_identity(:reduce_min, {:u, 16}), do: "UInt16(65535)"
  defp reduce_identity(:reduce_min, {:u, 32}), do: "UInt32(4294967295)"
  defp reduce_identity(:reduce_min, {:u, 64}), do: "UInt64(18446744073709551615)"
  defp reduce_identity(:reduce_min, {:s, 8}), do: "Int8(127)"
  defp reduce_identity(:reduce_min, {:s, 16}), do: "Int16(32767)"
  defp reduce_identity(:reduce_min, {:s, 32}), do: "Int32(2147483647)"
  defp reduce_identity(:reduce_min, {:s, 64}), do: "Int64(9223372036854775807)"

  defp reduce_update(:sum, acc, v, _type), do: "#{acc} = #{acc} + #{v}"
  defp reduce_update(:product, acc, v, _type), do: "#{acc} = #{acc} * #{v}"
  defp reduce_update(:all, acc, v, _type), do: "#{acc} = #{acc} & #{v}"
  defp reduce_update(:any, acc, v, _type), do: "#{acc} = #{acc} | #{v}"

  defp reduce_update(:reduce_max, acc, v, type) do
    if Types.float_type?(type),
      do: "#{acc} = _dfm_fmax(#{acc}, #{v})",
      else: "#{acc} = max(#{acc}, #{v})"
  end

  defp reduce_update(:reduce_min, acc, v, type) do
    if Types.float_type?(type),
      do: "#{acc} = _dfm_fmin(#{acc}, #{v})",
      else: "#{acc} = min(#{acc}, #{v})"
  end

  defp emit_arg_reduce(st) do
    in_dims = Tuple.to_list(st.input_shape)
    rank = length(in_dims)
    in_strides = Types.row_major_strides(st.input_shape)
    red_axes = st.axes
    kept_axes = Enum.to_list(0..(rank - 1)//1) -- red_axes

    kept_dims = Enum.map(kept_axes, &Enum.at(in_dims, &1))
    kept_strides = Types.row_major_strides(List.to_tuple(kept_dims))
    red_dims = Enum.map(red_axes, &Enum.at(in_dims, &1))
    red_strides = Types.row_major_strides(List.to_tuple(red_dims))
    red_size = Enum.reduce(red_dims, 1, &SymDim.mul(&2, &1))
    out_sc = Types.mojo_scalar(st.type)

    header = "    # stage #{st.id}: #{st.op} axes=#{inspect(red_axes)} tie_break=#{st.tie_break}"

    if SymDim.static_eq?(red_size, 0) do
      """
      #{header}
          for _o in range(#{SymDim.to_mojo_int(st.size)}):
              b_#{st.out_node}[unsafe_offset=_o] = #{out_sc}(0)
      """
      |> String.trim_trailing()
    else
      contiguous_suffix? =
        red_axes == Enum.to_list((rank - length(red_axes))..(rank - 1)//1)

      {base_expr, elem_idx_expr} =
        if contiguous_suffix? do
          {"_o * #{SymDim.to_mojo_int(red_size)}", "_base + _r"}
        else
          base_terms =
            kept_axes
            |> Enum.with_index()
            |> Enum.map(fn {ax, k_pos} ->
              c = Ops.coord_expr("_o", k_pos, kept_dims, kept_strides)
              s = Enum.at(in_strides, ax)
              if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(s)}"
            end)

          base = if base_terms == [], do: "0", else: Enum.join(base_terms, " + ")

          red_terms =
            red_axes
            |> Enum.with_index()
            |> Enum.map(fn {ax, r_pos} ->
              c = Ops.coord_expr("_r", r_pos, red_dims, red_strides)
              s = Enum.at(in_strides, ax)
              if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(s)}"
            end)

          red_off = if red_terms == [], do: "0", else: Enum.join(red_terms, " + ")
          {base, "_base + #{red_off}"}
        end

      cmp_cond = arg_reduce_cmp(st.op, st.tie_break, st.input_type, "_v", "_best_val")
      first_arg = Types.to_compute("b_#{st.input}[unsafe_offset=_base]", st.input_type)
      next_arg = Types.to_compute("b_#{st.input}[unsafe_offset=#{elem_idx_expr}]", st.input_type)

      """
      #{header}
          for _o in range(#{SymDim.to_mojo_int(st.size)}):
              var _base = #{base_expr}
              var _best_val = #{first_arg}
              var _best_idx = 0
              for _r in range(1, #{SymDim.to_mojo_int(red_size)}):
                  var _v = #{next_arg}
                  if #{cmp_cond}:
                      _best_val = _v
                      _best_idx = _r
              b_#{st.out_node}[unsafe_offset=_o] = #{out_sc}(_best_idx)
      """
      |> String.trim_trailing()
    end
  end

  defp arg_reduce_cmp(op, tie_break, input_type, v, best) do
    rel =
      case {op, tie_break} do
        {:argmax, :low} -> "#{v} > #{best}"
        {:argmax, :high} -> "#{v} >= #{best}"
        {:argmin, :low} -> "#{v} < #{best}"
        {:argmin, :high} -> "#{v} <= #{best}"
      end

    if Types.float_type?(input_type) do
      "isnan(#{v}) or (not isnan(#{best}) and #{rel})"
    else
      rel
    end
  end

  defp emit_custom_reduce(st) do
    in_dims = Tuple.to_list(st.input_shape)
    rank = length(in_dims)
    in_strides = Types.row_major_strides(st.input_shape)
    red_axes = st.axes
    kept_axes = Enum.to_list(0..(rank - 1)//1) -- red_axes

    kept_dims = Enum.map(kept_axes, &Enum.at(in_dims, &1))
    kept_strides = Types.row_major_strides(List.to_tuple(kept_dims))
    red_dims = Enum.map(red_axes, &Enum.at(in_dims, &1))
    red_strides = Types.row_major_strides(List.to_tuple(red_dims))
    red_size = Enum.reduce(red_dims, 1, &SymDim.mul(&2, &1))

    contiguous_suffix? =
      red_axes == Enum.to_list((rank - length(red_axes))..(rank - 1)//1)

    {base_expr, elem_idx_expr} =
      if contiguous_suffix? do
        {"_o * #{SymDim.to_mojo_int(red_size)}", "_base + _r"}
      else
        base_terms =
          kept_axes
          |> Enum.with_index()
          |> Enum.map(fn {ax, k_pos} ->
            c = Ops.coord_expr("_o", k_pos, kept_dims, kept_strides)
            s = Enum.at(in_strides, ax)
            if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(s)}"
          end)

        base = if base_terms == [], do: "0", else: Enum.join(base_terms, " + ")

        red_terms =
          red_axes
          |> Enum.with_index()
          |> Enum.map(fn {ax, r_pos} ->
            c = Ops.coord_expr("_r", r_pos, red_dims, red_strides)
            s = Enum.at(in_strides, ax)
            if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(s)}"
          end)

        red_off = if red_terms == [], do: "0", else: Enum.join(red_terms, " + ")
        {base, "_base + #{red_off}"}
      end

    {red_stmts, out_var} = Ops.emit_reducer_stmts(st.reducer, "_elem", "_acc", "            ")

    """
        # stage #{st.id}: custom reduce axes=#{inspect(red_axes)}
        var _init_#{st.id} = b_#{st.acc}[unsafe_offset=0]
        for _o in range(#{SymDim.to_mojo_int(st.size)}):
            var _base = #{base_expr}
            var _acc = _init_#{st.id}
            for _r in range(#{SymDim.to_mojo_int(red_size)}):
                var _elem = b_#{st.input}[unsafe_offset=#{elem_idx_expr}]
    #{red_stmts}
                _acc = #{out_var}
            b_#{st.out_node}[unsafe_offset=_o] = _acc
    """
    |> String.trim_trailing()
  end

  defp emit_window_reduce(st) do
    in_dims = Tuple.to_list(st.input_shape)
    out_dims = Tuple.to_list(st.out_shape)
    in_strides = Types.row_major_strides(st.input_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    win_dims = st.window_dims
    win_strides = Types.row_major_strides(List.to_tuple(win_dims))
    win_size = Enum.reduce(win_dims, 1, &(&1 * &2))
    rank = length(out_dims)
    acc_type = Types.compute_type(st.type)

    base_op =
      case st.op do
        :window_sum -> :sum
        :window_product -> :product
        :window_max -> :reduce_max
        :window_min -> :reduce_min
      end

    init = reduce_identity(base_op, acc_type)

    coord_decls =
      Enum.map(0..(rank - 1)//1, fn ax ->
        c = Ops.coord_expr("_o", ax, out_dims, out_strides)
        stride = Enum.at(st.strides, ax)
        {pad_lo, _pad_hi} = Enum.at(st.padding, ax)
        "        var _wb_#{ax} = (#{c}) * #{stride} - (#{pad_lo})"
      end)

    win_lines =
      Enum.flat_map(0..(rank - 1)//1, fn ax ->
        wc = Ops.coord_expr("_w", ax, win_dims, win_strides)
        dil = Enum.at(st.window_dilations, ax)
        in_d = SymDim.to_mojo_int(Enum.at(in_dims, ax))
        in_s = SymDim.to_mojo_int(Enum.at(in_strides, ax))
        pos_expr = if dil == 1, do: "_wb_#{ax} + (#{wc})", else: "_wb_#{ax} + (#{wc}) * #{dil}"

        [
          "            var _ip_#{ax} = #{pos_expr}",
          "            if _ip_#{ax} < 0 or _ip_#{ax} >= #{in_d}:",
          "                _in_b = False",
          "            else:",
          "                _src += _ip_#{ax} * #{in_s}"
        ]
      end)

    val_expr = Types.cast_expr("b_#{st.input}[unsafe_offset=_src]", st.input_type, acc_type)
    update_stmt = reduce_update(base_op, "_acc", "_wval", acc_type)
    out_val = Types.from_compute("_acc", st.type)

    ([
       "    # stage #{st.id}: #{st.op}",
       "    for _o in range(#{SymDim.to_mojo_int(st.size)}):"
     ] ++
       coord_decls ++
       [
         "        var _acc = #{init}",
         "        for _w in range(#{win_size}):",
         "            var _in_b = True",
         "            var _src = 0"
       ] ++
       win_lines ++
       [
         "            var _wval = #{val_expr} if _in_b else #{init}",
         "            #{update_stmt}",
         "        b_#{st.out_node}[unsafe_offset=_o] = #{out_val}"
       ])
    |> Enum.join("\n")
  end

  defp emit_custom_window_reduce(st) do
    in_dims = Tuple.to_list(st.input_shape)
    out_dims = Tuple.to_list(st.out_shape)
    in_strides = Types.row_major_strides(st.input_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    win_dims = st.window_dims
    win_strides = Types.row_major_strides(List.to_tuple(win_dims))
    win_size = Enum.reduce(win_dims, 1, &(&1 * &2))
    rank = length(out_dims)

    coord_decls =
      Enum.map(0..(rank - 1)//1, fn ax ->
        c = Ops.coord_expr("_o", ax, out_dims, out_strides)
        stride = Enum.at(st.strides, ax)
        {pad_lo, _pad_hi} = Enum.at(st.padding, ax)
        "        var _wb_#{ax} = (#{c}) * #{stride} - (#{pad_lo})"
      end)

    win_lines =
      Enum.flat_map(0..(rank - 1)//1, fn ax ->
        wc = Ops.coord_expr("_w", ax, win_dims, win_strides)
        dil = Enum.at(st.window_dilations, ax)
        in_d = SymDim.to_mojo_int(Enum.at(in_dims, ax))
        in_s = SymDim.to_mojo_int(Enum.at(in_strides, ax))
        pos_expr = if dil == 1, do: "_wb_#{ax} + (#{wc})", else: "_wb_#{ax} + (#{wc}) * #{dil}"

        [
          "            var _ip_#{ax} = #{pos_expr}",
          "            if _ip_#{ax} < 0 or _ip_#{ax} >= #{in_d}:",
          "                _in_b = False",
          "            else:",
          "                _src += _ip_#{ax} * #{in_s}"
        ]
      end)

    {red_stmts, out_var} = Ops.emit_reducer_stmts(st.reducer, "_elem", "_acc", "            ")

    ([
       "    # stage #{st.id}: custom window_reduce",
       "    var _init_#{st.id} = b_#{st.acc}[unsafe_offset=0]",
       "    for _o in range(#{SymDim.to_mojo_int(st.size)}):"
     ] ++
       coord_decls ++
       [
         "        var _acc = _init_#{st.id}",
         "        for _w in range(#{win_size}):",
         "            var _in_b = True",
         "            var _src = 0"
       ] ++
       win_lines ++
       [
         "            var _elem = b_#{st.input}[unsafe_offset=_src] if _in_b else _init_#{st.id}",
         red_stmts,
         "            _acc = #{out_var}",
         "        b_#{st.out_node}[unsafe_offset=_o] = _acc"
       ])
    |> Enum.join("\n")
  end

  defp emit_window_scatter(st) do
    out_dims = Tuple.to_list(st.out_shape)
    src_dims = Tuple.to_list(st.source_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    src_strides = Types.row_major_strides(st.source_shape)
    src_size = Types.shape_size(st.source_shape)
    win_dims = st.window_dims
    win_strides = Types.row_major_strides(List.to_tuple(win_dims))
    win_size = Enum.reduce(win_dims, 1, &(&1 * &2))
    rank = length(out_dims)
    in_ct = Types.compute_type(st.input_type)
    init_as_in = Types.cast_expr("_init_#{st.id}", st.type, in_ct)
    in_elem = Types.to_compute("b_#{st.input}[unsafe_offset=_flat]", st.input_type)

    wscat_add =
      if Types.fp8_type?(st.type) do
        sum_e =
          "(#{Types.to_compute("b_#{st.out_node}[unsafe_offset=_best_flat]", st.type)} + #{Types.to_compute("b_#{st.source}[unsafe_offset=_s]", st.type)})"

        "            b_#{st.out_node}[unsafe_offset=_best_flat] = #{Types.from_compute(sum_e, st.type)}"
      else
        "            b_#{st.out_node}[unsafe_offset=_best_flat] += b_#{st.source}[unsafe_offset=_s]"
      end

    anchor_decls =
      Enum.map(0..(rank - 1)//1, fn ax ->
        c = Ops.coord_expr("_s", ax, src_dims, src_strides)
        stride = Enum.at(st.strides, ax)
        {pad_lo, _pad_hi} = Enum.at(st.padding, ax)
        "        var _wb_#{ax} = (#{c}) * #{stride} - (#{pad_lo})"
      end)

    win_lines =
      Enum.flat_map(0..(rank - 1)//1, fn ax ->
        wc = Ops.coord_expr("_w", ax, win_dims, win_strides)
        out_d = SymDim.to_mojo_int(Enum.at(out_dims, ax))
        out_s = SymDim.to_mojo_int(Enum.at(out_strides, ax))

        [
          "            var _ip_#{ax} = _wb_#{ax} + (#{wc})",
          "            if _ip_#{ax} < 0 or _ip_#{ax} >= #{out_d}:",
          "                _in_b = False",
          "            else:",
          "                _flat += _ip_#{ax} * #{out_s}"
        ]
      end)

    cmp_op = if st.op == :window_scatter_max, do: ">=", else: "<="

    ([
       "    # stage #{st.id}: #{st.op}",
       "    var _init_#{st.id} = b_#{st.init_value}[unsafe_offset=0]",
       "    var _init_in_#{st.id} = #{init_as_in}",
       "    for _i in range(#{SymDim.to_mojo_int(st.size)}):",
       "        b_#{st.out_node}[unsafe_offset=_i] = _init_#{st.id}",
       "    for _s in range(#{SymDim.to_mojo_int(src_size)}):"
     ] ++
       anchor_decls ++
       [
         "        var _best_val = _init_in_#{st.id}",
         "        var _best_flat = 0",
         "        var _best_in_b = False",
         "        for _w in range(#{win_size}):",
         "            var _in_b = True",
         "            var _flat = 0"
       ] ++
       win_lines ++
       [
         "            var _v = #{in_elem} if _in_b else _init_in_#{st.id}",
         "            if _w == 0 or _v #{cmp_op} _best_val:",
         "                _best_val = _v",
         "                _best_flat = _flat",
         "                _best_in_b = _in_b",
         "        if _best_in_b:",
         wscat_add
       ])
    |> Enum.join("\n")
  end

  defp emit_sort(st) do
    dims = Tuple.to_list(st.input_shape)
    strides = Types.row_major_strides(st.input_shape)
    rank = length(dims)
    axis = st.axis
    axis_len = Enum.at(dims, axis)
    axis_stride = Enum.at(strides, axis)

    other_axes = Enum.to_list(0..(rank - 1)//1) -- [axis]
    other_dims = Enum.map(other_axes, &Enum.at(dims, &1))
    other_strides = Types.row_major_strides(List.to_tuple(other_dims))
    outer_size = Types.shape_size(List.to_tuple(other_dims))

    base_terms =
      other_axes
      |> Enum.with_index()
      |> Enum.map(fn {ax, pos} ->
        c = Ops.coord_expr("_s", pos, other_dims, other_strides)
        s = Enum.at(strides, ax)
        if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(s)}"
      end)

    base_expr = if base_terms == [], do: "0", else: Enum.join(base_terms, " + ")

    body =
      Ops.emit_heapsort_body(
        st,
        "b_#{st.input}",
        "b_#{st.out_node}",
        base_expr,
        axis_stride,
        axis_len,
        "        "
      )

    """
        # stage #{st.id}: #{st.op} axis=#{axis} dir=#{st.direction}
        for _s in range(#{SymDim.to_mojo_int(outer_size)}):
    #{body}
    """
    |> String.trim_trailing()
  end

  defp emit_conv(st, v14?) do
    in_dims = Tuple.to_list(st.input_shape)
    ker_dims = Tuple.to_list(st.kernel_shape)
    out_dims = Tuple.to_list(st.out_shape)
    in_strides = Types.row_major_strides(st.input_shape)
    ker_strides = Types.row_major_strides(st.kernel_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    rank = length(out_dims)
    spatial = rank - 2
    acc_type = Types.compute_type(st.type)
    zero = Types.format_literal(0, acc_type)

    [in_n_ax, in_c_ax | in_sp_axes] = st.input_permutation
    [ker_o_ax, ker_i_ax | ker_sp_axes] = st.kernel_permutation
    [out_n_ax, out_c_ax | out_sp_axes] = st.output_permutation

    c_out = Enum.at(ker_dims, ker_o_ax)
    c_in_g = Enum.at(ker_dims, ker_i_ax)
    n_out = Enum.at(out_dims, out_n_ax)
    ker_sp_dims = Enum.map(ker_sp_axes, &Enum.at(ker_dims, &1))
    ker_sp_strides = Types.row_major_strides(List.to_tuple(ker_sp_dims))
    ker_sp_size = Enum.reduce(ker_sp_dims, 1, &SymDim.mul(&2, &1))

    fg = st.feature_group_size
    bg = st.batch_group_size

    n_out_coord = Ops.coord_expr("_o", out_n_ax, out_dims, out_strides)
    co_coord = Ops.coord_expr("_o", out_c_ax, out_dims, out_strides)

    group_lines =
      cond do
        bg > 1 ->
          [
            "        var _co_per_bg = #{SymDim.to_mojo_int(c_out)} // #{bg}",
            "        var _bg_idx = _co // _co_per_bg",
            "        var _n_in = _bg_idx * #{SymDim.to_mojo_int(n_out)} + _n_out",
            "        var _ci_base = 0"
          ]

        fg > 1 ->
          [
            "        var _co_per_fg = #{SymDim.to_mojo_int(c_out)} // #{fg}",
            "        var _fg_idx = _co // _co_per_fg",
            "        var _n_in = _n_out",
            "        var _ci_base = _fg_idx * #{SymDim.to_mojo_int(c_in_g)}"
          ]

        true ->
          [
            "        var _n_in = _n_out",
            "        var _ci_base = 0"
          ]
      end

    out_sp_decls =
      Enum.map(0..(spatial - 1)//1, fn d ->
        c = Ops.coord_expr("_o", Enum.at(out_sp_axes, d), out_dims, out_strides)
        stride = Enum.at(st.strides, d)
        {pad_lo, _pad_hi} = Enum.at(st.padding, d)
        "        var _ob_#{d} = (#{c}) * #{stride} - (#{pad_lo})"
      end)

    in_n_s = SymDim.to_mojo_int(Enum.at(in_strides, in_n_ax))
    in_c_s = SymDim.to_mojo_int(Enum.at(in_strides, in_c_ax))
    ker_o_s = SymDim.to_mojo_int(Enum.at(ker_strides, ker_o_ax))
    ker_i_s = SymDim.to_mojo_int(Enum.at(ker_strides, ker_i_ax))

    sp_loop_lines =
      Enum.flat_map(0..(spatial - 1)//1, fn d ->
        kc = Ops.coord_expr("_ks", d, ker_sp_dims, ker_sp_strides)
        kdil = Enum.at(st.kernel_dilation, d)
        idil = Enum.at(st.input_dilation, d)
        in_ax = Enum.at(in_sp_axes, d)
        ker_ax = Enum.at(ker_sp_axes, d)
        in_d = SymDim.to_mojo_int(Enum.at(in_dims, in_ax))
        in_s = SymDim.to_mojo_int(Enum.at(in_strides, in_ax))
        ker_s = SymDim.to_mojo_int(Enum.at(ker_strides, ker_ax))
        pos = if kdil == 1, do: "_ob_#{d} + _kc_#{d}", else: "_ob_#{d} + _kc_#{d} * #{kdil}"

        k_line = "            var _kc_#{d} = #{kc}"
        k_off = "            _k_sp += _kc_#{d} * #{ker_s}"

        if idil == 1 do
          [
            k_line,
            k_off,
            "            var _ip_#{d} = #{pos}",
            "            if _ip_#{d} < 0 or _ip_#{d} >= #{in_d}:",
            "                _in_b = False",
            "            else:",
            "                _i_sp += _ip_#{d} * #{in_s}"
          ]
        else
          [
            k_line,
            k_off,
            "            var _ip_#{d} = #{pos}",
            "            if _ip_#{d} < 0 or (_ip_#{d} % #{idil}) != 0 or (_ip_#{d} // #{idil}) >= #{in_d}:",
            "                _in_b = False",
            "            else:",
            "                _i_sp += (_ip_#{d} // #{idil}) * #{in_s}"
          ]
        end
      end)

    in_val =
      Types.cast_expr(
        "b_#{st.input}[unsafe_offset=_i_base + _i_sp + _ci * #{in_c_s}]",
        st.input_type,
        acc_type
      )

    ker_val =
      Types.cast_expr(
        "b_#{st.kernel}[unsafe_offset=_k_base + _k_sp + _ci_g * #{ker_i_s}]",
        st.kernel_type,
        acc_type
      )

    out_val = Types.from_compute("_acc", st.type)

    elem_body =
      ([
         "        var _n_out = #{n_out_coord}",
         "        var _co = #{co_coord}"
       ] ++
         group_lines ++
         out_sp_decls ++
         [
           "        var _i_base = _n_in * #{in_n_s} + _ci_base * #{in_c_s}",
           "        var _k_base = _co * #{ker_o_s}",
           "        var _acc = #{zero}",
           "        for _ks in range(#{SymDim.to_mojo_int(ker_sp_size)}):",
           "            var _in_b = True",
           "            var _i_sp = 0",
           "            var _k_sp = 0"
         ] ++
         sp_loop_lines ++
         [
           "            if _in_b:",
           "                for _ci_g in range(#{SymDim.to_mojo_int(c_in_g)}):",
           "                    var _ci = _ci_g",
           "                    _acc = _acc + #{in_val} * #{ker_val}",
           "        b_#{st.out_node}[unsafe_offset=_o] = #{out_val}"
         ])
      |> Enum.join("\n")

    size_e = SymDim.to_mojo_int(st.size)

    general_conv =
      if SymDim.static_int?(st.size) and st.size < 1024 do
        """
            for _o in range(#{size_e}):
        #{elem_body}
        """
        |> String.trim_trailing()
      else
        """
            var _csz_#{st.id} = #{size_e}
            if _csz_#{st.id} > 0:
                def _conv_range_#{st.id}(_os: Int, _oe: Int) {imm}:
                    for _o in range(_os, _oe):
        #{indent_cpu_lines(elem_body, "        ")}
                if _csz_#{st.id} >= 1024:
                    var _nw_#{st.id} = min(max(1, num_physical_cores()), _csz_#{st.id} // 64)
                    var _csize_#{st.id} = max(64, _csz_#{st.id} // (_nw_#{st.id} * 8))
                    var _cur_raw_#{st.id} = alloc(Layout[Atomic[Int64]](count=1)).unsafe_leak()
                    _cur_raw_#{st.id}.unsafe_write(Atomic[Int64](0))
                    var _cur_#{st.id} = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(_cur_raw_#{st.id}))
                    def _conv_w_#{st.id}(_t: Int) {imm}:
                        while True:
                            var _os = Int(_cur_#{st.id}[].fetch_add(Int64(_csize_#{st.id})))
                            if _os >= _csz_#{st.id}:
                                break
                            _conv_range_#{st.id}(_os, min(_csz_#{st.id}, _os + _csize_#{st.id}))
                    parallelize(_conv_w_#{st.id}, _nw_#{st.id})
                    _cur_raw_#{st.id}.unsafe_free()
                else:
                    _conv_range_#{st.id}(0, _csz_#{st.id})
        """
        |> String.trim_trailing()
      end

    if cpu_conv_im2col_matmul?(st) do
      [n_dim, ci_dim, h_in_dim, w_in_dim] = in_dims
      [co_dim, _ci_k, kh_dim, kw_dim] = ker_dims
      [_n_o, _co_o, oh_dim, ow_dim] = out_dims
      [sh, sw] = st.strides
      [{ph, _ph_hi}, {pw, _pw_hi}] = st.padding
      [dh, dw] = st.kernel_dilation

      k_dim = SymDim.mul(ci_dim, SymDim.mul(kh_dim, kw_dim))
      p_dim = SymDim.mul(oh_dim, ow_dim)
      sc = Types.mojo_scalar(st.type)
      dt = Types.mojo_dtype(st.type)
      bw = Types.byte_width(st.type)
      zero_sc = Types.format_literal(0, st.type)

      n_e = SymDim.to_mojo_int(n_dim)
      ci_e = SymDim.to_mojo_int(ci_dim)
      co_e = SymDim.to_mojo_int(co_dim)
      hin_e = SymDim.to_mojo_int(h_in_dim)
      win_e = SymDim.to_mojo_int(w_in_dim)
      kh_e = SymDim.to_mojo_int(kh_dim)
      kw_e = SymDim.to_mojo_int(kw_dim)
      oh_e = SymDim.to_mojo_int(oh_dim)
      ow_e = SymDim.to_mojo_int(ow_dim)
      kd_e = SymDim.to_mojo_int(k_dim)
      p_e = SymDim.to_mojo_int(p_dim)

      mm_direct =
        cpu_matmul_call(v14?, false, "_ctc_#{st.id}", "_cta_#{st.id}", "_ctb_#{st.id}")

      direct_mm_lines = fn ind ->
        """
        #{ind}var _cta_#{st.id} = TileTensor(b_#{st.kernel}, #{SymDim.to_mojo_row_major([co_dim, k_dim])})
        #{ind}var _ctb_#{st.id} = TileTensor(_col_#{st.id}, #{SymDim.to_mojo_row_major([k_dim, p_dim])})
        #{ind}var _ctc_#{st.id} = TileTensor(_out_bn_#{st.id}, #{SymDim.to_mojo_row_major([co_dim, p_dim])})
        #{ind}#{mm_direct}
        """
        |> String.trim_trailing()
      end

      mm_block =
        case st.type do
          {:bf, 16} ->
            f32_call =
              cpu_matmul_call(v14?, false, "_ctcf_#{st.id}", "_ctaf_#{st.id}", "_ctbf_#{st.id}")

            """
                            comptime if CompilationTarget.is_macos() and CompilationTarget.is_apple_silicon():
                                var _caf_#{st.id} = alloc(Layout[Float32](count=_co_#{st.id} * _kd_#{st.id})).unsafe_leak()
                                var _cbf_#{st.id} = alloc(Layout[Float32](count=_kd_#{st.id} * _p_#{st.id})).unsafe_leak()
                                var _ccf_#{st.id} = alloc(Layout[Float32](count=_co_#{st.id} * _p_#{st.id})).unsafe_leak()
                                try:
                                    var _cap_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_caf_#{st.id}))
                                    var _cbp_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_cbf_#{st.id}))
                                    var _ccp_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_ccf_#{st.id}))
                                    _dfm_cpu_cast_pair_to_f32[#{dt}](b_#{st.kernel}, _cap_#{st.id}, _co_#{st.id} * _kd_#{st.id}, _col_#{st.id}, _cbp_#{st.id}, _kd_#{st.id} * _p_#{st.id})
                                    var _ctaf_#{st.id} = TileTensor(_cap_#{st.id}, #{SymDim.to_mojo_row_major([co_dim, k_dim])})
                                    var _ctbf_#{st.id} = TileTensor(_cbp_#{st.id}, #{SymDim.to_mojo_row_major([k_dim, p_dim])})
                                    var _ctcf_#{st.id} = TileTensor(_ccp_#{st.id}, #{SymDim.to_mojo_row_major([co_dim, p_dim])})
                                    #{f32_call}
                                    _dfm_cpu_cast_from_f32[#{dt}](_ccp_#{st.id}, _out_bn_#{st.id}, _co_#{st.id} * _p_#{st.id})
                                finally:
                                    _caf_#{st.id}.unsafe_free()
                                    _cbf_#{st.id}.unsafe_free()
                                    _ccf_#{st.id}.unsafe_free()
                            elif CompilationTarget.has_neon() and not CompilationTarget.is_macos():
                                comptime if CompilationTarget._has_feature["bf16"]():
                                    if _co_#{st.id} >= 4:
                                        _dfm_cpu_bf16_mmla_matmul[False](b_#{st.kernel}, _col_#{st.id}, _out_bn_#{st.id}, _co_#{st.id}, _p_#{st.id}, _kd_#{st.id})
                                    else:
            #{direct_mm_lines.("                            ")}
                                else:
            #{direct_mm_lines.("                        ")}
                            else:
            #{direct_mm_lines.("                    ")}
            """
            |> String.trim_trailing()

          {:f, 16} ->
            f32_call =
              cpu_matmul_call(v14?, false, "_ctcf_#{st.id}", "_ctaf_#{st.id}", "_ctbf_#{st.id}")

            """
                            comptime if CompilationTarget.is_macos() and CompilationTarget.is_apple_silicon():
                                var _caf_#{st.id} = alloc(Layout[Float32](count=_co_#{st.id} * _kd_#{st.id})).unsafe_leak()
                                var _cbf_#{st.id} = alloc(Layout[Float32](count=_kd_#{st.id} * _p_#{st.id})).unsafe_leak()
                                var _ccf_#{st.id} = alloc(Layout[Float32](count=_co_#{st.id} * _p_#{st.id})).unsafe_leak()
                                try:
                                    var _cap_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_caf_#{st.id}))
                                    var _cbp_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_cbf_#{st.id}))
                                    var _ccp_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_ccf_#{st.id}))
                                    _dfm_cpu_cast_pair_to_f32[#{dt}](b_#{st.kernel}, _cap_#{st.id}, _co_#{st.id} * _kd_#{st.id}, _col_#{st.id}, _cbp_#{st.id}, _kd_#{st.id} * _p_#{st.id})
                                    var _ctaf_#{st.id} = TileTensor(_cap_#{st.id}, #{SymDim.to_mojo_row_major([co_dim, k_dim])})
                                    var _ctbf_#{st.id} = TileTensor(_cbp_#{st.id}, #{SymDim.to_mojo_row_major([k_dim, p_dim])})
                                    var _ctcf_#{st.id} = TileTensor(_ccp_#{st.id}, #{SymDim.to_mojo_row_major([co_dim, p_dim])})
                                    #{f32_call}
                                    _dfm_cpu_cast_from_f32[#{dt}](_ccp_#{st.id}, _out_bn_#{st.id}, _co_#{st.id} * _p_#{st.id})
                                finally:
                                    _caf_#{st.id}.unsafe_free()
                                    _cbf_#{st.id}.unsafe_free()
                                    _ccf_#{st.id}.unsafe_free()
                            else:
            #{direct_mm_lines.("                    ")}
            """
            |> String.trim_trailing()

          {:f, 32} ->
            direct_mm_lines.("                ")
        end

      im2col_ow_loop =
        if sw == 1 do
          """
                                              var _iw0 = _kw_i * #{dw} - #{pw}
                                              var _ow_lo = max(0, -_iw0)
                                              var _ow_hi = min(_ow_#{st.id}, _win_#{st.id} - _iw0)
                                              if _ow_lo > _ow_#{st.id}:
                                                  _ow_lo = _ow_#{st.id}
                                              if _ow_hi < _ow_lo:
                                                  _ow_hi = _ow_lo
                                              for _ow_i in range(0, _ow_lo):
                                                  _col_#{st.id}[unsafe_offset=_cdst + _ow_i] = #{zero_sc}
                                              var _src_base = _in_ch_base + _ih * _win_#{st.id} + _iw0
                                              var _cnt_mid = _ow_hi - _ow_lo
                                              var _j = 0
                                              while _j + _VW_#{st.id} <= _cnt_mid:
                                                  var _vv = b_#{st.input}.unsafe_load[width=_VW_#{st.id}](_src_base + _ow_lo + _j)
                                                  _col_#{st.id}.unsafe_store[width=_VW_#{st.id}](_cdst + _ow_lo + _j, _vv)
                                                  _j += _VW_#{st.id}
                                              while _j < _cnt_mid:
                                                  _col_#{st.id}[unsafe_offset=_cdst + _ow_lo + _j] = b_#{st.input}[unsafe_offset=_src_base + _ow_lo + _j]
                                                  _j += 1
                                              for _ow_i in range(_ow_hi, _ow_#{st.id}):
                                                  _col_#{st.id}[unsafe_offset=_cdst + _ow_i] = #{zero_sc}
          """
          |> String.trim_trailing()
        else
          """
                                              var _in_row = _in_ch_base + _ih * _win_#{st.id}
                                              for _ow_i in range(_ow_#{st.id}):
                                                  var _iw = _ow_i * #{sw} - #{pw} + _kw_i * #{dw}
                                                  if _iw >= 0 and _iw < _win_#{st.id}:
                                                      _col_#{st.id}[unsafe_offset=_cdst + _ow_i] = b_#{st.input}[unsafe_offset=_in_row + _iw]
                                                  else:
                                                      _col_#{st.id}[unsafe_offset=_cdst + _ow_i] = #{zero_sc}
          """
          |> String.trim_trailing()
        end

      """
          # stage #{st.id}: conv2d (parallel im2col + matmul with general fallback)
          var _n_#{st.id} = #{n_e}
          var _ci_#{st.id} = #{ci_e}
          var _co_#{st.id} = #{co_e}
          var _hin_#{st.id} = #{hin_e}
          var _win_#{st.id} = #{win_e}
          var _kh_#{st.id} = #{kh_e}
          var _kw_#{st.id} = #{kw_e}
          var _oh_#{st.id} = #{oh_e}
          var _ow_#{st.id} = #{ow_e}
          var _kd_#{st.id} = #{kd_e}
          var _p_#{st.id} = #{p_e}
          if _n_#{st.id} > 0 and _co_#{st.id} > 0 and _p_#{st.id} > 0 and _kd_#{st.id} > 0 and _kd_#{st.id} * _p_#{st.id} <= 4194304 and _co_#{st.id} * _kd_#{st.id} * _p_#{st.id} >= 32768:
              comptime _VW_#{st.id} = simd_width_of[#{dt}]()
              var _khw_#{st.id} = _kh_#{st.id} * _kw_#{st.id}
              var _in_hw_#{st.id} = _hin_#{st.id} * _win_#{st.id}
              var _in_chw_#{st.id} = _ci_#{st.id} * _in_hw_#{st.id}
              var _out_cp_#{st.id} = _co_#{st.id} * _p_#{st.id}
              var _col_raw_#{st.id} = alloc(Layout[#{sc}](count=_kd_#{st.id} * _p_#{st.id})).unsafe_leak()
              var _col_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(_col_raw_#{st.id}))
              try:
                  for _bn_#{st.id} in range(_n_#{st.id}):
                      var _bn_in_#{st.id} = _bn_#{st.id} * _in_chw_#{st.id}
                      def _im2col_range_#{st.id}(_ks: Int, _ke: Int) {imm}:
                          for _kr in range(_ks, _ke):
                              var _ci_i = _kr // _khw_#{st.id}
                              var _krem = _kr % _khw_#{st.id}
                              var _kh_i = _krem // _kw_#{st.id}
                              var _kw_i = _krem % _kw_#{st.id}
                              var _in_ch_base = _bn_in_#{st.id} + _ci_i * _in_hw_#{st.id}
                              var _col_row_base = _kr * _p_#{st.id}
                              for _oh_i in range(_oh_#{st.id}):
                                  var _ih = _oh_i * #{sh} - #{ph} + _kh_i * #{dh}
                                  var _cdst = _col_row_base + _oh_i * _ow_#{st.id}
                                  if _ih < 0 or _ih >= _hin_#{st.id}:
                                      for _ow_i in range(_ow_#{st.id}):
                                          _col_#{st.id}[unsafe_offset=_cdst + _ow_i] = #{zero_sc}
                                  else:
      #{im2col_ow_loop}
                      if _kd_#{st.id} >= 8 and _kd_#{st.id} * _p_#{st.id} >= 16384:
                          var _nw_#{st.id} = min(max(1, num_physical_cores()), _kd_#{st.id} // 2)
                          var _csize_#{st.id} = max(2, _kd_#{st.id} // (_nw_#{st.id} * 4))
                          var _cur_raw_#{st.id} = alloc(Layout[Atomic[Int64]](count=1)).unsafe_leak()
                          _cur_raw_#{st.id}.unsafe_write(Atomic[Int64](0))
                          var _cur_#{st.id} = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(_cur_raw_#{st.id}))
                          def _im2col_w_#{st.id}(_t: Int) {imm}:
                              while True:
                                  var _ks = Int(_cur_#{st.id}[].fetch_add(Int64(_csize_#{st.id})))
                                  if _ks >= _kd_#{st.id}:
                                      break
                                  _im2col_range_#{st.id}(_ks, min(_kd_#{st.id}, _ks + _csize_#{st.id}))
                          parallelize(_im2col_w_#{st.id}, _nw_#{st.id})
                          _cur_raw_#{st.id}.unsafe_free()
                      else:
                          _im2col_range_#{st.id}(0, _kd_#{st.id})
                      var _out_bn_#{st.id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(b_#{st.out_node}) + _bn_#{st.id} * _out_cp_#{st.id} * #{bw})
      #{mm_block}
              finally:
                  _col_raw_#{st.id}.unsafe_free()
          else:
      #{indent_cpu_lines(general_conv, "    ")}
      """
      |> String.trim_trailing()
    else
      "    # stage #{st.id}: conv\n" <> general_conv
    end
  end

  defp emit_triangular_solve(st) do
    a_dims = Tuple.to_list(st.a_shape)
    b_dims = Tuple.to_list(st.b_shape)
    a_rank = length(a_dims)
    b_rank = length(b_dims)
    m = List.last(a_dims)
    batch_dims = Enum.take(a_dims, a_rank - 2)
    num_batches = Types.shape_size(List.to_tuple(batch_dims))
    b_is_2d? = b_rank == a_rank

    opt_left = st.left_side
    opt_lower = st.lower
    opt_trans_a = st.transform_a == :transpose

    transpose_a? = opt_left == opt_trans_a
    reverse_a? = opt_left == (opt_lower == opt_trans_a)
    transpose_b? = not opt_left and b_is_2d?
    reverse_b? = reverse_a?

    n_cols =
      cond do
        not b_is_2d? -> 1
        opt_left -> List.last(b_dims)
        true -> Enum.at(b_dims, b_rank - 2)
      end

    total_cols = SymDim.mul(num_batches, n_cols)
    m_s = SymDim.to_mojo_int(m)
    n_s = SymDim.to_mojo_int(n_cols)

    ri = fn var -> if reverse_a?, do: "(#{m_s} - 1 - #{var})", else: var end

    a_off = fn i_var, j_var ->
      if transpose_a?,
        do: "_a_base + #{ri.(j_var)} * #{m_s} + #{ri.(i_var)}",
        else: "_a_base + #{ri.(i_var)} * #{m_s} + #{ri.(j_var)}"
    end

    ri_b = fn var -> if reverse_b?, do: "(#{m_s} - 1 - #{var})", else: var end

    bx_off = fn i_var ->
      cond do
        not b_is_2d? -> "_b_base + #{ri_b.(i_var)}"
        transpose_b? -> "_b_base + _col * #{m_s} + #{ri_b.(i_var)}"
        true -> "_b_base + #{ri_b.(i_var)} * #{n_s} + _col"
      end
    end

    b_batch_stride =
      if b_is_2d?, do: SymDim.to_mojo_int(SymDim.mul(m, n_cols)), else: m_s

    b_load = Types.to_compute("b_#{st.b}[unsafe_offset=#{bx_off.("_i")}]", st.type)
    a_ij = Types.to_compute("b_#{st.a}[unsafe_offset=#{a_off.("_i", "_j")}]", st.type)
    x_j = Types.to_compute("b_#{st.out_node}[unsafe_offset=#{bx_off.("_j")}]", st.type)
    a_ii = Types.to_compute("b_#{st.a}[unsafe_offset=#{a_off.("_i", "_i")}]", st.type)
    x_i = Types.from_compute("_sum / #{a_ii}", st.type)

    """
        # stage #{st.id}: triangular_solve
        for _bc in range(#{SymDim.to_mojo_int(total_cols)}):
            var _batch = _bc // #{n_s}
            var _col = _bc % #{n_s}
            var _a_base = _batch * #{m_s} * #{m_s}
            var _b_base = _batch * #{b_batch_stride}
            for _i in range(#{m_s}):
                var _sum = #{b_load}
                for _j in range(_i):
                    _sum = _sum - #{a_ij} * #{x_j}
                b_#{st.out_node}[unsafe_offset=#{bx_off.("_i")}] = #{x_i}
    """
    |> String.trim_trailing()
  end

  defp emit_fft(st) do
    if SymDim.static_eq?(st.size, 0) do
      "    # stage #{st.id}: #{st.op} (empty)"
    else
      in_dims = Tuple.to_list(st.input_shape)
      out_dims = Tuple.to_list(st.out_shape)
      in_strides = Types.row_major_strides(st.input_shape)
      out_strides = Types.row_major_strides(st.out_shape)
      rank = length(in_dims)
      axis = st.axis

      in_axis_len = Enum.at(in_dims, axis)
      in_axis_stride = Enum.at(in_strides, axis)
      out_axis_stride = Enum.at(out_strides, axis)

      other_axes = Enum.to_list(0..(rank - 1)//1) -- [axis]
      other_dims = Enum.map(other_axes, &Enum.at(out_dims, &1))
      other_strides = Types.row_major_strides(List.to_tuple(other_dims))
      outer_size = Types.shape_size(List.to_tuple(other_dims))

      in_base_terms =
        other_axes
        |> Enum.with_index()
        |> Enum.map(fn {ax, pos} ->
          c = Ops.coord_expr("_s", pos, other_dims, other_strides)
          s = Enum.at(in_strides, ax)
          if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(s)}"
        end)

      out_base_terms =
        other_axes
        |> Enum.with_index()
        |> Enum.map(fn {ax, pos} ->
          c = Ops.coord_expr("_s", pos, other_dims, other_strides)
          s = Enum.at(out_strides, ax)
          if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(s)}"
        end)

      in_base_expr = if in_base_terms == [], do: "0", else: Enum.join(in_base_terms, " + ")
      out_base_expr = if out_base_terms == [], do: "0", else: Enum.join(out_base_terms, " + ")

      n_e = SymDim.to_mojo_int(st.fft_length)
      in_len_e = SymDim.to_mojo_int(in_axis_len)
      in_stride_e = SymDim.to_mojo_int(in_axis_stride)
      out_stride_e = SymDim.to_mojo_int(out_axis_stride)
      outer_e = SymDim.to_mojo_int(outer_size)

      in_elem =
        Types.cast_expr(
          "b_#{st.input}[unsafe_offset=_in_base + _k * #{in_stride_e}]",
          st.input_type,
          {:c, 128}
        )

      out_elem = Types.cast_expr("_fft_out_#{st.id}[_k]", {:c, 128}, st.type)
      is_inv = if st.op == :ifft, do: "True", else: "False"
      eps_lit = Types.format_literal(st.eps, {:f, 64})

      """
          # stage #{st.id}: #{st.op}
          var _fft_n_#{st.id} = #{n_e}
          if _fft_n_#{st.id} > 0:
              var _fft_in_#{st.id} = List[ComplexFloat64](length=_fft_n_#{st.id}, fill=ComplexFloat64(Float64(0.0), Float64(0.0)))
              var _fft_out_#{st.id} = List[ComplexFloat64](length=_fft_n_#{st.id}, fill=ComplexFloat64(Float64(0.0), Float64(0.0)))
              var _copy_len_#{st.id} = min(_fft_n_#{st.id}, #{in_len_e})
              for _s in range(#{outer_e}):
                  var _in_base = #{in_base_expr}
                  var _out_base = #{out_base_expr}
                  for _k in range(_copy_len_#{st.id}):
                      _fft_in_#{st.id}[_k] = #{in_elem}
                  for _k in range(_copy_len_#{st.id}, _fft_n_#{st.id}):
                      _fft_in_#{st.id}[_k] = ComplexFloat64(Float64(0.0), Float64(0.0))
                  _dfm_cpu_fft_1d(_fft_in_#{st.id}, _fft_out_#{st.id}, _fft_n_#{st.id}, #{is_inv}, #{eps_lit})
                  for _k in range(_fft_n_#{st.id}):
                      b_#{st.out_node}[unsafe_offset=_out_base + _k * #{out_stride_e}] = #{out_elem}
      """
      |> String.trim_trailing()
    end
  end

  defp emit_eigh(st) do
    if SymDim.static_eq?(st.size, 0) do
      "    # stage #{st.id}: eigh (empty)"
    else
      dims = Tuple.to_list(st.input_shape)
      rank = length(dims)
      n = List.last(dims)
      batch_dims = Enum.take(dims, rank - 2)
      num_batches = Types.shape_size(List.to_tuple(batch_dims))
      n_e = SymDim.to_mojo_int(n)
      batches_e = SymDim.to_mojo_int(num_batches)
      max_sweeps = min(max(st.max_iter, 1), 64)
      complex? = Types.complex_type?(st.evecs_type)
      work_type = if complex?, do: {:c, 128}, else: {:f, 64}
      work_sc = Types.mojo_scalar(work_type)
      work_zero = Types.format_literal(0, work_type)
      helper = if complex?, do: "_dfm_cpu_eigh_complex", else: "_dfm_cpu_eigh_real"

      in_elem =
        Types.cast_expr("b_#{st.input}[unsafe_offset=_a_base + _idx]", st.input_type, work_type)

      w_store = Types.cast_expr("_ew_#{st.id}[_i]", {:f, 64}, st.evals_type)
      v_store = Types.cast_expr("_ev_#{st.id}[_idx]", work_type, st.evecs_type)

      """
          # stage #{st.id}: eigh
          var _en_#{st.id} = #{n_e}
          if _en_#{st.id} > 0:
              var _enn_#{st.id} = _en_#{st.id} * _en_#{st.id}
              var _ea_#{st.id} = List[#{work_sc}](length=_enn_#{st.id}, fill=#{work_zero})
              var _ew_#{st.id} = List[Float64](length=_en_#{st.id}, fill=Float64(0.0))
              var _ev_#{st.id} = List[#{work_sc}](length=_enn_#{st.id}, fill=#{work_zero})
              for _b in range(#{batches_e}):
                  var _a_base = _b * _enn_#{st.id}
                  var _w_base = _b * _en_#{st.id}
                  for _idx in range(_enn_#{st.id}):
                      _ea_#{st.id}[_idx] = #{in_elem}
                  #{helper}(_ea_#{st.id}, _ew_#{st.id}, _ev_#{st.id}, _en_#{st.id}, #{max_sweeps})
                  for _i in range(_en_#{st.id}):
                      b_#{st.evals_node}[unsafe_offset=_w_base + _i] = #{w_store}
                  for _idx in range(_enn_#{st.id}):
                      b_#{st.evecs_node}[unsafe_offset=_a_base + _idx] = #{v_store}
      """
      |> String.trim_trailing()
    end
  end

  defp emit_svd(st) do
    if SymDim.static_eq?(st.size, 0) do
      "    # stage #{st.id}: svd (empty)"
    else
      dims = Tuple.to_list(st.input_shape)
      rank = length(dims)
      m = Enum.at(dims, rank - 2)
      n = Enum.at(dims, rank - 1)
      batch_dims = Enum.take(dims, rank - 2)
      num_batches = Types.shape_size(List.to_tuple(batch_dims))

      m_e = SymDim.to_mojo_int(m)
      n_e = SymDim.to_mojo_int(n)
      batches_e = SymDim.to_mojo_int(num_batches)
      max_sweeps = min(max(st.max_iter, 1), 64)
      full_str = if st.full_matrices?, do: "True", else: "False"

      in_elem =
        Types.cast_expr(
          "b_#{st.input}[unsafe_offset=_a_base + _r * _sn_#{st.id} + _c]",
          st.input_type,
          {:f, 64}
        )

      in_elem_t =
        Types.cast_expr(
          "b_#{st.input}[unsafe_offset=_a_base + _c * _sn_#{st.id} + _r]",
          st.input_type,
          {:f, 64}
        )

      s_store = Types.cast_expr("_ss_#{st.id}[_i]", {:f, 64}, st.type)
      u_store_nt = Types.cast_expr("_su_#{st.id}[_r * _uc_#{st.id} + _c]", {:f, 64}, st.type)
      vt_store_nt = Types.cast_expr("_sv_#{st.id}[_c * _cols_#{st.id} + _r]", {:f, 64}, st.type)
      u_store_t = Types.cast_expr("_sv_#{st.id}[_r * _cols_#{st.id} + _c]", {:f, 64}, st.type)
      vt_store_t = Types.cast_expr("_su_#{st.id}[_c * _uc_#{st.id} + _r]", {:f, 64}, st.type)

      """
          # stage #{st.id}: svd
          var _sm_#{st.id} = #{m_e}
          var _sn_#{st.id} = #{n_e}
          if _sm_#{st.id} > 0 and _sn_#{st.id} > 0:
              var _trans_#{st.id} = _sm_#{st.id} < _sn_#{st.id}
              var _rows_#{st.id} = _sn_#{st.id} if _trans_#{st.id} else _sm_#{st.id}
              var _cols_#{st.id} = _sm_#{st.id} if _trans_#{st.id} else _sn_#{st.id}
              var _uc_#{st.id} = _rows_#{st.id} if #{full_str} else _cols_#{st.id}
              var _u_out_cols_#{st.id} = _sm_#{st.id} if #{full_str} else _cols_#{st.id}
              var _vt_out_rows_#{st.id} = _sn_#{st.id} if #{full_str} else _cols_#{st.id}
              var _su_#{st.id} = List[Float64](length=_rows_#{st.id} * _uc_#{st.id}, fill=Float64(0.0))
              var _ss_#{st.id} = List[Float64](length=_cols_#{st.id}, fill=Float64(0.0))
              var _sv_#{st.id} = List[Float64](length=_cols_#{st.id} * _cols_#{st.id}, fill=Float64(0.0))
              for _b in range(#{batches_e}):
                  var _a_base = _b * _sm_#{st.id} * _sn_#{st.id}
                  var _u_base = _b * _sm_#{st.id} * _u_out_cols_#{st.id}
                  var _s_base = _b * _cols_#{st.id}
                  var _vt_base = _b * _vt_out_rows_#{st.id} * _sn_#{st.id}
                  if not _trans_#{st.id}:
                      for _r in range(_rows_#{st.id}):
                          for _c in range(_cols_#{st.id}):
                              _su_#{st.id}[_r * _uc_#{st.id} + _c] = #{in_elem}
                  else:
                      for _r in range(_rows_#{st.id}):
                          for _c in range(_cols_#{st.id}):
                              _su_#{st.id}[_r * _uc_#{st.id} + _c] = #{in_elem_t}
                  _dfm_cpu_svd_real(_su_#{st.id}, _ss_#{st.id}, _sv_#{st.id}, _rows_#{st.id}, _cols_#{st.id}, _uc_#{st.id}, #{max_sweeps})
                  for _i in range(_cols_#{st.id}):
                      b_#{st.s_node}[unsafe_offset=_s_base + _i] = #{s_store}
                  if not _trans_#{st.id}:
                      for _r in range(_sm_#{st.id}):
                          for _c in range(_u_out_cols_#{st.id}):
                              b_#{st.u_node}[unsafe_offset=_u_base + _r * _u_out_cols_#{st.id} + _c] = #{u_store_nt}
                      for _r in range(_vt_out_rows_#{st.id}):
                          for _c in range(_sn_#{st.id}):
                              b_#{st.vt_node}[unsafe_offset=_vt_base + _r * _sn_#{st.id} + _c] = #{vt_store_nt}
                  else:
                      for _r in range(_sm_#{st.id}):
                          for _c in range(_u_out_cols_#{st.id}):
                              b_#{st.u_node}[unsafe_offset=_u_base + _r * _u_out_cols_#{st.id} + _c] = #{u_store_t}
                      for _r in range(_vt_out_rows_#{st.id}):
                          for _c in range(_sn_#{st.id}):
                              b_#{st.vt_node}[unsafe_offset=_vt_base + _r * _sn_#{st.id} + _c] = #{vt_store_t}
      """
      |> String.trim_trailing()
    end
  end

  ## Fused Multi-Core SIMD CPU RMSNorm & Softmax

  defp cpu_f32_load_vec(ptr, off, w_expr, {:f, 32}),
    do: "#{ptr}.unsafe_load[width=#{w_expr}](#{off})"

  defp cpu_f32_load_vec(ptr, off, w_expr, _type),
    do: "#{ptr}.unsafe_load[width=#{w_expr}](#{off}).cast[DType.float32]()"

  defp cpu_f32_load_scalar(ptr, off, {:f, 32}),
    do: "#{ptr}[unsafe_offset=#{off}]"

  defp cpu_f32_load_scalar(ptr, off, _type),
    do: "#{ptr}[unsafe_offset=#{off}].cast[DType.float32]()"

  defp cpu_f32_to_out(expr, {:f, 32}), do: expr
  defp cpu_f32_to_out(expr, type), do: "(#{expr}).cast[#{Types.mojo_dtype(type)}]()"

  defp emit_cpu_rms_norm(st) do
    rows_e = SymDim.to_mojo_int(st.rows)
    cols_e = SymDim.to_mojo_int(st.cols)
    denom_lit = Types.format_literal(st.denom, {:f, 32})
    eps_lit = Types.format_literal(st.eps, {:f, 32})
    t = st.type

    scale_vec =
      if st.gamma do
        cpu_f32_to_out(
          "_v * _inv * #{cpu_f32_load_vec("b_#{st.gamma}", "_c", "_W_#{st.id}", t)}",
          t
        )
      else
        cpu_f32_to_out("_v * _inv", t)
      end

    scale_scalar =
      if st.gamma do
        cpu_f32_to_out("_v * _inv * #{cpu_f32_load_scalar("b_#{st.gamma}", "_c", t)}", t)
      else
        cpu_f32_to_out("_v * _inv", t)
      end

    row_body =
      """
              var _base = _r * _cols_#{st.id}
              var _sq_v = SIMD[DType.float32, _W_#{st.id}](0.0)
              var _c = 0
              while _c + _W_#{st.id} <= _cols_#{st.id}:
                  var _v = #{cpu_f32_load_vec("b_#{st.input}", "_base + _c", "_W_#{st.id}", t)}
                  _sq_v += _v * _v
                  _c += _W_#{st.id}
              var _sq = _sq_v.reduce_add()
              while _c < _cols_#{st.id}:
                  var _v = #{cpu_f32_load_scalar("b_#{st.input}", "_base + _c", t)}
                  _sq += _v * _v
                  _c += 1
              var _inv = rsqrt(_sq / #{denom_lit} + #{eps_lit})
              _c = 0
              while _c + _W_#{st.id} <= _cols_#{st.id}:
                  var _v = #{cpu_f32_load_vec("b_#{st.input}", "_base + _c", "_W_#{st.id}", t)}
                  b_#{st.out_node}.unsafe_store[width=_W_#{st.id}](_base + _c, #{scale_vec})
                  _c += _W_#{st.id}
              while _c < _cols_#{st.id}:
                  var _v = #{cpu_f32_load_scalar("b_#{st.input}", "_base + _c", t)}
                  b_#{st.out_node}[unsafe_offset=_base + _c] = #{scale_scalar}
                  _c += 1
      """
      |> String.trim_trailing()

    """
        # stage #{st.id}: fused CPU RMSNorm
        var _rows_#{st.id} = #{rows_e}
        var _cols_#{st.id} = #{cols_e}
        if _rows_#{st.id} > 0 and _cols_#{st.id} > 0:
            comptime _W_#{st.id} = simd_width_of[DType.float32]() * 2
            def _rms_range_#{st.id}(_rs: Int, _re: Int) {imm}:
                for _r in range(_rs, _re):
    #{indent_cpu_lines(row_body, "        ")}
            if _rows_#{st.id} >= 32:
                var _nw_#{st.id} = min(max(1, num_physical_cores()), _rows_#{st.id} // 4)
                var _csize_#{st.id} = max(4, _rows_#{st.id} // (_nw_#{st.id} * 8))
                var _cur_raw_#{st.id} = alloc(Layout[Atomic[Int64]](count=1)).unsafe_leak()
                _cur_raw_#{st.id}.unsafe_write(Atomic[Int64](0))
                var _cur_#{st.id} = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(_cur_raw_#{st.id}))
                def _rms_w_#{st.id}(_t: Int) {imm}:
                    while True:
                        var _rs = Int(_cur_#{st.id}[].fetch_add(Int64(_csize_#{st.id})))
                        if _rs >= _rows_#{st.id}:
                            break
                        _rms_range_#{st.id}(_rs, min(_rows_#{st.id}, _rs + _csize_#{st.id}))
                parallelize(_rms_w_#{st.id}, _nw_#{st.id})
                _cur_raw_#{st.id}.unsafe_free()
            else:
                _rms_range_#{st.id}(0, _rows_#{st.id})
    """
    |> String.trim_trailing()
  end

  defp cpu_ln_denom_f32_expr({:static, v}), do: Types.format_literal(v, {:f, 32})
  defp cpu_ln_denom_f32_expr({:sym, expr}), do: "Float32(#{SymDim.to_mojo_int(expr)})"

  defp emit_cpu_layer_norm(st, all_nodes) do
    rows_e = SymDim.to_mojo_int(st.rows)
    cols_e = SymDim.to_mojo_int(st.cols)
    denom_mean_e = cpu_ln_denom_f32_expr(st.denom_mean)
    denom_var_e = cpu_ln_denom_f32_expr(st.denom_var)
    eps_lit = Types.format_literal(st.eps, {:f, 32})
    in_t = Map.get(st, :input_type, st.type)
    t = st.type
    gamma_t = if st.gamma, do: Map.fetch!(all_nodes, st.gamma).type, else: nil
    beta_t = if st.beta, do: Map.fetch!(all_nodes, st.beta).type, else: nil

    affine_vec =
      "_d * _inv"
      |> then(fn expr ->
        if st.gamma,
          do: "(#{expr}) * #{cpu_f32_load_vec("b_#{st.gamma}", "_c", "_W_#{st.id}", gamma_t)}",
          else: expr
      end)
      |> then(fn expr ->
        if st.beta,
          do: "(#{expr}) + #{cpu_f32_load_vec("b_#{st.beta}", "_c", "_W_#{st.id}", beta_t)}",
          else: expr
      end)
      |> cpu_f32_to_out(t)

    affine_scalar =
      "_d * _inv"
      |> then(fn expr ->
        if st.gamma,
          do: "(#{expr}) * #{cpu_f32_load_scalar("b_#{st.gamma}", "_c", gamma_t)}",
          else: expr
      end)
      |> then(fn expr ->
        if st.beta,
          do: "(#{expr}) + #{cpu_f32_load_scalar("b_#{st.beta}", "_c", beta_t)}",
          else: expr
      end)
      |> cpu_f32_to_out(t)

    row_body =
      """
              var _base = _r * _cols_#{st.id}
              var _sum_v = SIMD[DType.float32, _W_#{st.id}](0.0)
              var _c = 0
              while _c + _W_#{st.id} <= _cols_#{st.id}:
                  _sum_v += #{cpu_f32_load_vec("b_#{st.input}", "_base + _c", "_W_#{st.id}", in_t)}
                  _c += _W_#{st.id}
              var _sum = _sum_v.reduce_add()
              while _c < _cols_#{st.id}:
                  _sum += #{cpu_f32_load_scalar("b_#{st.input}", "_base + _c", in_t)}
                  _c += 1
              var _mean = _sum / #{denom_mean_e}
              var _sq_v = SIMD[DType.float32, _W_#{st.id}](0.0)
              _c = 0
              while _c + _W_#{st.id} <= _cols_#{st.id}:
                  var _d = #{cpu_f32_load_vec("b_#{st.input}", "_base + _c", "_W_#{st.id}", in_t)} - _mean
                  _sq_v += _d * _d
                  _c += _W_#{st.id}
              var _sq = _sq_v.reduce_add()
              while _c < _cols_#{st.id}:
                  var _d = #{cpu_f32_load_scalar("b_#{st.input}", "_base + _c", in_t)} - _mean
                  _sq += _d * _d
                  _c += 1
              var _inv = rsqrt(_sq / #{denom_var_e} + #{eps_lit})
              _c = 0
              while _c + _W_#{st.id} <= _cols_#{st.id}:
                  var _d = #{cpu_f32_load_vec("b_#{st.input}", "_base + _c", "_W_#{st.id}", in_t)} - _mean
                  b_#{st.out_node}.unsafe_store[width=_W_#{st.id}](_base + _c, #{affine_vec})
                  _c += _W_#{st.id}
              while _c < _cols_#{st.id}:
                  var _d = #{cpu_f32_load_scalar("b_#{st.input}", "_base + _c", in_t)} - _mean
                  b_#{st.out_node}[unsafe_offset=_base + _c] = #{affine_scalar}
                  _c += 1
      """
      |> String.trim_trailing()

    """
        # stage #{st.id}: fused CPU LayerNorm
        var _rows_#{st.id} = #{rows_e}
        var _cols_#{st.id} = #{cols_e}
        if _rows_#{st.id} > 0 and _cols_#{st.id} > 0:
            comptime _W_#{st.id} = simd_width_of[DType.float32]() * 2
            def _ln_range_#{st.id}(_rs: Int, _re: Int) {imm}:
                for _r in range(_rs, _re):
    #{indent_cpu_lines(row_body, "        ")}
            if _rows_#{st.id} >= 32:
                var _nw_#{st.id} = min(max(1, num_physical_cores()), _rows_#{st.id} // 4)
                var _csize_#{st.id} = max(4, _rows_#{st.id} // (_nw_#{st.id} * 8))
                var _cur_raw_#{st.id} = alloc(Layout[Atomic[Int64]](count=1)).unsafe_leak()
                _cur_raw_#{st.id}.unsafe_write(Atomic[Int64](0))
                var _cur_#{st.id} = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(_cur_raw_#{st.id}))
                def _ln_w_#{st.id}(_t: Int) {imm}:
                    while True:
                        var _rs = Int(_cur_#{st.id}[].fetch_add(Int64(_csize_#{st.id})))
                        if _rs >= _rows_#{st.id}:
                            break
                        _ln_range_#{st.id}(_rs, min(_rows_#{st.id}, _rs + _csize_#{st.id}))
                parallelize(_ln_w_#{st.id}, _nw_#{st.id})
                _cur_raw_#{st.id}.unsafe_free()
            else:
                _ln_range_#{st.id}(0, _rows_#{st.id})
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_cross_entropy_soft(st) do
    rows_e = SymDim.to_mojo_int(st.rows)
    cols_e = SymDim.to_mojo_int(st.cols)
    in_t = st.input_type
    tgt_t = st.target_type
    t = st.type

    final_expr =
      if st.negate? do
        "(_st * log(_s) - _dot) if not (_st == Float32(0.0)) else (-_dot)"
      else
        "(_dot - _st * log(_s)) if not (_st == Float32(0.0)) else _dot"
      end

    row_body =
      """
              var _base = _r * _cols_#{st.id}
              var _neginf = Float32(-1.0) / Float32(0.0)
              var _posinf = Float32(1.0) / Float32(0.0)
              var _m = Float32(-3.4028234e38)
              var _s = Float32(0.0)
              var _st = Float32(0.0)
              var _dot = Float32(0.0)
              var _has = False
              var _all_ord = SIMD[DType.bool, _W_#{st.id}](fill=True)
              var _all_ord_s = True
              var _c = 0
              while _c + _W_#{st.id} <= _cols_#{st.id}:
                  var _x = #{cpu_f32_load_vec("b_#{st.logits}", "_base + _c", "_W_#{st.id}", in_t)}
                  var _t = #{cpu_f32_load_vec("b_#{st.targets}", "_base + _c", "_W_#{st.id}", tgt_t)}
                  _all_ord &= _x.lt(_posinf)
                  if not _x.eq(_neginf).reduce_and():
                      var _cm = _x.reduce_max()
                      if not _has:
                          _m = _cm
                          _has = True
                      elif _cm > _m:
                          _s = _s * exp(_m - _cm)
                          if not (_st == Float32(0.0)):
                              _dot = _dot + _st * (_m - _cm)
                          _m = _cm
                      var _dx = _x - _m
                      _s = _s + exp(_dx).reduce_add()
                      _st = _st + _t.reduce_add()
                      _dot = _dot + (~_t.eq(Float32(0.0))).select(_t * _dx, SIMD[DType.float32, _W_#{st.id}](0.0)).reduce_add()
                  else:
                      _st = _st + _t.reduce_add()
                      _dot = _dot + (~_t.eq(Float32(0.0))).select(_t * _x, SIMD[DType.float32, _W_#{st.id}](0.0)).reduce_add()
                  _c += _W_#{st.id}
              while _c < _cols_#{st.id}:
                  var _x = #{cpu_f32_load_scalar("b_#{st.logits}", "_base + _c", in_t)}
                  var _t = #{cpu_f32_load_scalar("b_#{st.targets}", "_base + _c", tgt_t)}
                  _all_ord_s = _all_ord_s and (_x < _posinf)
                  if not (_x == _neginf):
                      if not _has:
                          _m = _x
                          _has = True
                      elif _x > _m:
                          _s = _s * exp(_m - _x)
                          if not (_st == Float32(0.0)):
                              _dot = _dot + _st * (_m - _x)
                          _m = _x
                      var _dx = _x - _m
                      _s = _s + exp(_dx)
                      _st = _st + _t
                      if not (_t == Float32(0.0)):
                          _dot = _dot + _t * _dx
                  else:
                      _st = _st + _t
                      if not (_t == Float32(0.0)):
                          _dot = _dot + _t * _x
                  _c += 1
              var _res = Float32(0.0) / Float32(0.0)
              if _has and _all_ord.reduce_and() and _all_ord_s:
                  _res = #{final_expr}
              b_#{st.out_node}[unsafe_offset=_r] = #{cpu_f32_to_out("_res", t)}
      """
      |> String.trim_trailing()

    """
        # stage #{st.id}: fused CPU online soft Cross-Entropy
        var _rows_#{st.id} = #{rows_e}
        var _cols_#{st.id} = #{cols_e}
        if _rows_#{st.id} > 0 and _cols_#{st.id} > 0:
            comptime _W_#{st.id} = simd_width_of[DType.float32]() * 2
            def _ces_range_#{st.id}(_rs: Int, _re: Int) {imm}:
                for _r in range(_rs, _re):
    #{indent_cpu_lines(row_body, "        ")}
            if _rows_#{st.id} >= 8:
                var _nw_#{st.id} = min(max(1, num_physical_cores()), _rows_#{st.id} // 2)
                var _csize_#{st.id} = max(1, _rows_#{st.id} // (_nw_#{st.id} * 4))
                var _cur_raw_#{st.id} = alloc(Layout[Atomic[Int64]](count=1)).unsafe_leak()
                _cur_raw_#{st.id}.unsafe_write(Atomic[Int64](0))
                var _cur_#{st.id} = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(_cur_raw_#{st.id}))
                def _ces_w_#{st.id}(_t: Int) {imm}:
                    while True:
                        var _rs = Int(_cur_#{st.id}[].fetch_add(Int64(_csize_#{st.id})))
                        if _rs >= _rows_#{st.id}:
                            break
                        _ces_range_#{st.id}(_rs, min(_rows_#{st.id}, _rs + _csize_#{st.id}))
                parallelize(_ces_w_#{st.id}, _nw_#{st.id})
                _cur_raw_#{st.id}.unsafe_free()
            else:
                _ces_range_#{st.id}(0, _rows_#{st.id})
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_cross_entropy_idx(st) do
    rows_e = SymDim.to_mojo_int(st.rows)
    cols_e = SymDim.to_mojo_int(st.cols)
    in_t = st.input_type
    t = st.type

    clamped_idx =
      Ops.emit_clamped_index(
        "b_#{st.indices}[unsafe_offset=_r]",
        st.indices_type,
        "max(0, _cols_#{st.id} - 1)"
      )

    final_expr = if st.negate?, do: "_lse - _tl", else: "_tl - _lse"

    row_body =
      """
              var _base = _r * _cols_#{st.id}
              var _neginf = Float32(-1.0) / Float32(0.0)
              var _posinf = Float32(1.0) / Float32(0.0)
              var _m = Float32(-3.4028234e38)
              var _s = Float32(0.0)
              var _has = False
              var _all_ord = SIMD[DType.bool, _W_#{st.id}](fill=True)
              var _all_ord_s = True
              var _c = 0
              while _c + _W_#{st.id} <= _cols_#{st.id}:
                  var _x = #{cpu_f32_load_vec("b_#{st.logits}", "_base + _c", "_W_#{st.id}", in_t)}
                  _all_ord &= _x.lt(_posinf)
                  if not _x.eq(_neginf).reduce_and():
                      var _cm = _x.reduce_max()
                      if not _has:
                          _m = _cm
                          _has = True
                      elif _cm > _m:
                          _s = _s * exp(_m - _cm)
                          _m = _cm
                      _s = _s + exp(_x - _m).reduce_add()
                  _c += _W_#{st.id}
              while _c < _cols_#{st.id}:
                  var _x = #{cpu_f32_load_scalar("b_#{st.logits}", "_base + _c", in_t)}
                  _all_ord_s = _all_ord_s and (_x < _posinf)
                  if not (_x == _neginf):
                      if not _has:
                          _m = _x
                          _has = True
                      elif _x > _m:
                          _s = _s * exp(_m - _x)
                          _m = _x
                      _s = _s + exp(_x - _m)
                  _c += 1
              var _res = Float32(0.0) / Float32(0.0)
              if _has and _all_ord.reduce_and() and _all_ord_s:
                  var _ti = #{clamped_idx}
                  var _tl = #{cpu_f32_load_scalar("b_#{st.logits}", "_base + _ti", in_t)}
                  var _lse = _m + log(_s)
                  _res = #{final_expr}
              b_#{st.out_node}[unsafe_offset=_r] = #{cpu_f32_to_out("_res", t)}
      """
      |> String.trim_trailing()

    """
        # stage #{st.id}: fused CPU online index Cross-Entropy
        var _rows_#{st.id} = #{rows_e}
        var _cols_#{st.id} = #{cols_e}
        if _rows_#{st.id} > 0 and _cols_#{st.id} > 0:
            comptime _W_#{st.id} = simd_width_of[DType.float32]() * 2
            def _cei_range_#{st.id}(_rs: Int, _re: Int) {imm}:
                for _r in range(_rs, _re):
    #{indent_cpu_lines(row_body, "        ")}
            if _rows_#{st.id} >= 8:
                var _nw_#{st.id} = min(max(1, num_physical_cores()), _rows_#{st.id} // 2)
                var _csize_#{st.id} = max(1, _rows_#{st.id} // (_nw_#{st.id} * 4))
                var _cur_raw_#{st.id} = alloc(Layout[Atomic[Int64]](count=1)).unsafe_leak()
                _cur_raw_#{st.id}.unsafe_write(Atomic[Int64](0))
                var _cur_#{st.id} = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(_cur_raw_#{st.id}))
                def _cei_w_#{st.id}(_t: Int) {imm}:
                    while True:
                        var _rs = Int(_cur_#{st.id}[].fetch_add(Int64(_csize_#{st.id})))
                        if _rs >= _rows_#{st.id}:
                            break
                        _cei_range_#{st.id}(_rs, min(_rows_#{st.id}, _rs + _csize_#{st.id}))
                parallelize(_cei_w_#{st.id}, _nw_#{st.id})
                _cur_raw_#{st.id}.unsafe_free()
            else:
                _cei_range_#{st.id}(0, _rows_#{st.id})
    """
    |> String.trim_trailing()
  end

  defp cpu_rope_cs_index_spec(outer_dims, cs_shape, cs_axes, row_var) do
    rank = length(outer_dims) + 1
    last_ax = rank - 1
    outer_strides = Types.row_major_strides(List.to_tuple(outer_dims))
    cs_dims = Tuple.to_list(cs_shape)
    cs_strides = Types.row_major_strides(cs_shape)
    axis_to_src = cs_axes |> Enum.with_index() |> Map.new()

    base_terms =
      outer_dims
      |> Enum.with_index()
      |> Enum.flat_map(fn {_od, ax} ->
        case Map.get(axis_to_src, ax) do
          nil ->
            []

          src_ax ->
            cd = Enum.at(cs_dims, src_ax)

            if SymDim.static_eq?(cd, 1) do
              []
            else
              coord = Ops.coord_expr(row_var, ax, outer_dims, outer_strides)
              cs_st = Enum.at(cs_strides, src_ax)

              if SymDim.static_eq?(cs_st, 1),
                do: ["(#{coord})"],
                else: ["((#{coord}) * #{SymDim.to_mojo_int(cs_st)})"]
            end
        end
      end)

    base_expr = if base_terms == [], do: "0", else: Enum.join(base_terms, " + ")

    last_unit? =
      case Map.get(axis_to_src, last_ax) do
        nil -> true
        src_ax -> SymDim.static_eq?(Enum.at(cs_dims, src_ax), 1)
      end

    {base_expr, last_unit?}
  end

  defp emit_cpu_rope(st) do
    rows_e = SymDim.to_mojo_int(st.rows)
    half_e = SymDim.to_mojo_int(st.half)
    t = st.type

    {cos_base_e, cos_last_unit?} =
      cpu_rope_cs_index_spec(st.outer_dims, st.cos_shape, st.cos_axes, "_r")

    {sin_base_e, sin_last_unit?} =
      cpu_rope_cs_index_spec(st.outer_dims, st.sin_shape, st.sin_axes, "_r")

    row_body =
      if st.mode == :half_split do
        c1_v =
          if cos_last_unit?,
            do:
              "SIMD[DType.float32, _W_#{st.id}](#{cpu_f32_load_scalar("b_#{st.cos}", "_cbase", t)})",
            else: cpu_f32_load_vec("b_#{st.cos}", "_cbase + _c", "_W_#{st.id}", t)

        s1_v =
          if sin_last_unit?,
            do:
              "SIMD[DType.float32, _W_#{st.id}](#{cpu_f32_load_scalar("b_#{st.sin}", "_sbase", t)})",
            else: cpu_f32_load_vec("b_#{st.sin}", "_sbase + _c", "_W_#{st.id}", t)

        c2_v =
          if st.cs_full? and not cos_last_unit?,
            do: cpu_f32_load_vec("b_#{st.cos}", "_cbase + _half_#{st.id} + _c", "_W_#{st.id}", t),
            else: "_c1"

        s2_v =
          if st.cs_full? and not sin_last_unit?,
            do: cpu_f32_load_vec("b_#{st.sin}", "_sbase + _half_#{st.id} + _c", "_W_#{st.id}", t),
            else: "_s1"

        c1_s =
          if cos_last_unit?,
            do: cpu_f32_load_scalar("b_#{st.cos}", "_cbase", t),
            else: cpu_f32_load_scalar("b_#{st.cos}", "_cbase + _c", t)

        s1_s =
          if sin_last_unit?,
            do: cpu_f32_load_scalar("b_#{st.sin}", "_sbase", t),
            else: cpu_f32_load_scalar("b_#{st.sin}", "_sbase + _c", t)

        c2_s =
          if st.cs_full? and not cos_last_unit?,
            do: cpu_f32_load_scalar("b_#{st.cos}", "_cbase + _half_#{st.id} + _c", t),
            else: "_c1"

        s2_s =
          if st.cs_full? and not sin_last_unit?,
            do: cpu_f32_load_scalar("b_#{st.sin}", "_sbase + _half_#{st.id} + _c", t),
            else: "_s1"

        """
                var _xbase = _r * (_half_#{st.id} * 2)
                var _cbase = #{cos_base_e}
                var _sbase = #{sin_base_e}
                var _c = 0
                while _c + _W_#{st.id} <= _half_#{st.id}:
                    var _x1 = #{cpu_f32_load_vec("b_#{st.input}", "_xbase + _c", "_W_#{st.id}", t)}
                    var _x2 = #{cpu_f32_load_vec("b_#{st.input}", "_xbase + _half_#{st.id} + _c", "_W_#{st.id}", t)}
                    var _c1 = #{c1_v}
                    var _s1 = #{s1_v}
                    var _c2 = #{c2_v}
                    var _s2 = #{s2_v}
                    b_#{st.out_node}.unsafe_store[width=_W_#{st.id}](_xbase + _c, #{cpu_f32_to_out("_x1 * _c1 - _x2 * _s1", t)})
                    b_#{st.out_node}.unsafe_store[width=_W_#{st.id}](_xbase + _half_#{st.id} + _c, #{cpu_f32_to_out("_x2 * _c2 + _x1 * _s2", t)})
                    _c += _W_#{st.id}
                while _c < _half_#{st.id}:
                    var _x1 = #{cpu_f32_load_scalar("b_#{st.input}", "_xbase + _c", t)}
                    var _x2 = #{cpu_f32_load_scalar("b_#{st.input}", "_xbase + _half_#{st.id} + _c", t)}
                    var _c1 = #{c1_s}
                    var _s1 = #{s1_s}
                    var _c2 = #{c2_s}
                    var _s2 = #{s2_s}
                    b_#{st.out_node}[unsafe_offset=_xbase + _c] = #{cpu_f32_to_out("_x1 * _c1 - _x2 * _s1", t)}
                    b_#{st.out_node}[unsafe_offset=_xbase + _half_#{st.id} + _c] = #{cpu_f32_to_out("_x2 * _c2 + _x1 * _s2", t)}
                    _c += 1
        """
        |> String.trim_trailing()
      else
        c1_s =
          if cos_last_unit?,
            do: cpu_f32_load_scalar("b_#{st.cos}", "_cbase", t),
            else: cpu_f32_load_scalar("b_#{st.cos}", "_cbase + _c", t)

        s1_s =
          if sin_last_unit?,
            do: cpu_f32_load_scalar("b_#{st.sin}", "_sbase", t),
            else: cpu_f32_load_scalar("b_#{st.sin}", "_sbase + _c", t)

        """
                var _xbase = _r * (_half_#{st.id} * 2)
                var _cbase = #{cos_base_e}
                var _sbase = #{sin_base_e}
                var _c = 0
                while _c < _half_#{st.id}:
                    var _x1 = #{cpu_f32_load_scalar("b_#{st.input}", "_xbase + _c * 2", t)}
                    var _x2 = #{cpu_f32_load_scalar("b_#{st.input}", "_xbase + _c * 2 + 1", t)}
                    var _c1 = #{c1_s}
                    var _s1 = #{s1_s}
                    b_#{st.out_node}[unsafe_offset=_xbase + _c * 2] = #{cpu_f32_to_out("_x1 * _c1 - _x2 * _s1", t)}
                    b_#{st.out_node}[unsafe_offset=_xbase + _c * 2 + 1] = #{cpu_f32_to_out("_x2 * _c1 + _x1 * _s1", t)}
                    _c += 1
        """
        |> String.trim_trailing()
      end

    w_decl =
      if st.mode == :half_split do
        "        comptime _W_#{st.id} = simd_width_of[DType.float32]()\n"
      else
        ""
      end

    """
        # stage #{st.id}: fused CPU RoPE (#{st.mode})
        var _rows_#{st.id} = #{rows_e}
        var _half_#{st.id} = #{half_e}
        if _rows_#{st.id} > 0 and _half_#{st.id} > 0:
    #{w_decl}        def _rope_range_#{st.id}(_rs: Int, _re: Int) {imm}:
                for _r in range(_rs, _re):
    #{indent_cpu_lines(row_body, "        ")}
            if _rows_#{st.id} >= 64:
                var _nw_#{st.id} = min(max(1, num_physical_cores()), _rows_#{st.id} // 8)
                var _csize_#{st.id} = max(8, _rows_#{st.id} // (_nw_#{st.id} * 8))
                var _cur_raw_#{st.id} = alloc(Layout[Atomic[Int64]](count=1)).unsafe_leak()
                _cur_raw_#{st.id}.unsafe_write(Atomic[Int64](0))
                var _cur_#{st.id} = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(_cur_raw_#{st.id}))
                def _rope_w_#{st.id}(_t: Int) {imm}:
                    while True:
                        var _rs = Int(_cur_#{st.id}[].fetch_add(Int64(_csize_#{st.id})))
                        if _rs >= _rows_#{st.id}:
                            break
                        _rope_range_#{st.id}(_rs, min(_rows_#{st.id}, _rs + _csize_#{st.id}))
                parallelize(_rope_w_#{st.id}, _nw_#{st.id})
                _cur_raw_#{st.id}.unsafe_free()
            else:
                _rope_range_#{st.id}(0, _rows_#{st.id})
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_split_elem(st, all_nodes) do
    dst_last_e = SymDim.to_mojo_int(st.dst_last)
    src_last_e = SymDim.to_mojo_int(st.src_last)

    rows =
      st.shape
      |> Tuple.to_list()
      |> List.delete_at(tuple_size(st.shape) - 1)
      |> Enum.reduce(1, &SymDim.mul(&2, &1))

    rows_e = SymDim.to_mojo_int(rows)
    out_nodes = Map.get(st, :out_nodes, [st.out_node])
    scope_ids = MapSet.new(st.nodes, & &1.id)
    buf_fn = fn id -> "b_#{id}" end
    ref_fn = fn id -> "v_#{id}" end

    direct_ext =
      st.nodes
      |> Enum.flat_map(fn node ->
        if node.op == :broadcast, do: [], else: node.args
      end)
      |> Enum.filter(&(not MapSet.member?(scope_ids, &1)))
      |> Enum.uniq()
      |> Enum.sort()

    emit_body = fn width, indent ->
      ext_loads =
        Enum.map(direct_ext, fn eid ->
          case Map.fetch(st.slice_inputs, eid) do
            {:ok, off} ->
              off_e =
                if SymDim.static_eq?(off, 0),
                  do: "_sbase + _c",
                  else: "_sbase + #{SymDim.to_mojo_int(off)} + _c"

              if width do
                "#{indent}var v_#{eid} = b_#{st.src}.unsafe_load[width=#{width}](#{off_e})"
              else
                "#{indent}var v_#{eid} = b_#{st.src}[unsafe_offset=#{off_e}]"
              end

            :error ->
              node = Map.fetch!(all_nodes, eid)

              expr =
                cond do
                  width != nil and SymDim.static_eq?(Types.shape_size(node.shape), 1) ->
                    "SIMD[#{Types.mojo_dtype(node.type)}, #{width}](b_#{eid}[unsafe_offset=0])"

                  width != nil ->
                    "b_#{eid}.unsafe_load[width=#{width}](idx)"

                  SymDim.static_eq?(Types.shape_size(node.shape), 1) ->
                    "b_#{eid}[unsafe_offset=0]"

                  true ->
                    "b_#{eid}[unsafe_offset=idx]"
                end

              "#{indent}var v_#{eid} = #{expr}"
          end
        end)

      node_stmts =
        Enum.map(st.nodes, fn node ->
          expr = Ops.emit_node_expr(node, all_nodes, width, "idx", ref_fn, buf_fn)
          "#{indent}var v_#{node.id} = #{expr}"
        end)

      stores =
        Enum.map(out_nodes, fn oid ->
          if width do
            "#{indent}b_#{oid}.unsafe_store[width=#{width}](idx, v_#{oid})"
          else
            "#{indent}b_#{oid}[unsafe_offset=idx] = v_#{oid}"
          end
        end)

      Enum.join(ext_loads ++ node_stmts ++ stores, "\n")
    end

    inner_row =
      if st.simd? do
        simd_dtype = Types.mojo_dtype(Types.compute_type(st.type))
        stmts = emit_body.("width", "        ")

        """
        comptime nelts_#{st.id} = simd_width_of[#{simd_dtype}]()
        for _r in range(_rs, _re):
            var _sbase = _r * _src_last_#{st.id}
            var _dbase = _r * _dst_last_#{st.id}
            def _sp_row_#{st.id}[width: Int](_c: Int) {imm}:
                var idx = _dbase + _c
        #{stmts}
            vectorize[nelts_#{st.id}](_dst_last_#{st.id}, _sp_row_#{st.id})
        """
        |> String.trim_trailing()
      else
        stmts = emit_body.(nil, "        ")

        """
        for _r in range(_rs, _re):
            var _sbase = _r * _src_last_#{st.id}
            var _dbase = _r * _dst_last_#{st.id}
            for _c in range(_dst_last_#{st.id}):
                var idx = _dbase + _c
        #{stmts}
        """
        |> String.trim_trailing()
      end

    """
        # stage #{st.id}: fused CPU split-slice elementwise (simd=#{st.simd?})
        var _rows_#{st.id} = #{rows_e}
        var _dst_last_#{st.id} = #{dst_last_e}
        var _src_last_#{st.id} = #{src_last_e}
        if _rows_#{st.id} > 0 and _dst_last_#{st.id} > 0:
            def _sp_range_#{st.id}(_rs: Int, _re: Int) {imm}:
    #{indent_cpu_lines(inner_row, "            ")}
            if _rows_#{st.id} >= 32:
                var _nw_#{st.id} = min(max(1, num_physical_cores()), _rows_#{st.id} // 4)
                var _csize_#{st.id} = max(4, _rows_#{st.id} // (_nw_#{st.id} * 8))
                var _cur_raw_#{st.id} = alloc(Layout[Atomic[Int64]](count=1)).unsafe_leak()
                _cur_raw_#{st.id}.unsafe_write(Atomic[Int64](0))
                var _cur_#{st.id} = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(_cur_raw_#{st.id}))
                def _sp_w_#{st.id}(_t: Int) {imm}:
                    while True:
                        var _rs = Int(_cur_#{st.id}[].fetch_add(Int64(_csize_#{st.id})))
                        if _rs >= _rows_#{st.id}:
                            break
                        _sp_range_#{st.id}(_rs, min(_rows_#{st.id}, _rs + _csize_#{st.id}))
                parallelize(_sp_w_#{st.id}, _nw_#{st.id})
                _cur_raw_#{st.id}.unsafe_free()
            else:
                _sp_range_#{st.id}(0, _rows_#{st.id})
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_softmax(st) do
    rows_e = SymDim.to_mojo_int(st.rows)
    cols_e = SymDim.to_mojo_int(st.cols)
    in_t = Map.get(st, :input_type, st.type)
    t = st.type
    fill_num = if st.mask_fill == :neg_infinity, do: -3.4028234e38, else: st.mask_fill

    mask_base_line =
      if st.mask do
        case Map.get(st, :mask_mode) do
          :full ->
            "        var _mbase = _base"

          :col ->
            "        var _mbase = 0"

          :batch_col ->
            b = elem(st.out_shape, 0)
            {:ok, per_batch} = SymDim.div_exact(st.rows, b)
            "        var _mbase = (_r // #{SymDim.to_mojo_int(per_batch)}) * _cols_#{st.id}"

          :batch_seq_col ->
            b = elem(st.out_shape, 0)
            seq_rows = elem(st.out_shape, tuple_size(st.out_shape) - 2)
            {:ok, per_batch} = SymDim.div_exact(st.rows, b)

            "        var _mbase = ((_r // #{SymDim.to_mojo_int(per_batch)}) * #{SymDim.to_mojo_int(seq_rows)} + (_r % #{SymDim.to_mojo_int(seq_rows)})) * _cols_#{st.id}"

          _ ->
            if st.mask_shape == st.out_shape do
              "        var _mbase = _base"
            else
              seq_rows = elem(st.out_shape, tuple_size(st.out_shape) - 2)
              "        var _mbase = (_r % #{SymDim.to_mojo_int(seq_rows)}) * _cols_#{st.id}"
            end
        end
      else
        nil
      end

    load_vec = fn off_expr ->
      loaded = cpu_f32_load_vec("b_#{st.input}", "_base + #{off_expr}", "_W_#{st.id}", in_t)

      raw =
        if st.scale do
          "(#{loaded} * #{Types.format_literal(st.scale, {:f, 32})})"
        else
          loaded
        end

      if st.mask do
        fill = Types.format_simd_literal(fill_num, {:f, 32}, "_W_#{st.id}")

        "b_#{st.mask}.unsafe_load[width=_W_#{st.id}](_mbase + #{off_expr}).ne(UInt8(0)).select(#{raw}, #{fill})"
      else
        raw
      end
    end

    load_scalar = fn off_expr ->
      loaded = cpu_f32_load_scalar("b_#{st.input}", "_base + #{off_expr}", in_t)

      raw =
        if st.scale do
          "(#{loaded} * #{Types.format_literal(st.scale, {:f, 32})})"
        else
          loaded
        end

      if st.mask do
        fill = Types.format_literal(fill_num, {:f, 32})
        "(#{raw} if b_#{st.mask}[unsafe_offset=_mbase + #{off_expr}] != UInt8(0) else #{fill})"
      else
        raw
      end
    end

    row_lines =
      [
        "        var _base = _r * _cols_#{st.id}",
        mask_base_line,
        "        var _mx_v = SIMD[DType.float32, _W_#{st.id}](-3.4028234e38)",
        "        var _c = 0",
        "        while _c + _W_#{st.id} <= _cols_#{st.id}:",
        "            _mx_v = max(_mx_v, #{load_vec.("_c")})",
        "            _c += _W_#{st.id}",
        "        var _mx = _mx_v.reduce_max()",
        "        while _c < _cols_#{st.id}:",
        "            _mx = max(_mx, #{load_scalar.("_c")})",
        "            _c += 1",
        "        var _s_v = SIMD[DType.float32, _W_#{st.id}](0.0)",
        "        _c = 0",
        "        while _c + _W_#{st.id} <= _cols_#{st.id}:",
        "            var _e = exp2((#{load_vec.("_c")} - _mx) * _LOG2E_#{st.id})",
        "            _s_v += _e",
        "            b_#{st.out_node}.unsafe_store[width=_W_#{st.id}](_base + _c, #{cpu_f32_to_out("_e", t)})",
        "            _c += _W_#{st.id}",
        "        var _s = _s_v.reduce_add()",
        "        while _c < _cols_#{st.id}:",
        "            var _e = exp2((#{load_scalar.("_c")} - _mx) * _LOG2E_#{st.id})",
        "            _s += _e",
        "            b_#{st.out_node}[unsafe_offset=_base + _c] = #{cpu_f32_to_out("_e", t)}",
        "            _c += 1",
        "        var _inv = Float32(1.0) / _s",
        "        _c = 0",
        "        while _c + _W_#{st.id} <= _cols_#{st.id}:",
        "            var _e = #{cpu_f32_load_vec("b_#{st.out_node}", "_base + _c", "_W_#{st.id}", t)}",
        "            b_#{st.out_node}.unsafe_store[width=_W_#{st.id}](_base + _c, #{cpu_f32_to_out("_e * _inv", t)})",
        "            _c += _W_#{st.id}",
        "        while _c < _cols_#{st.id}:",
        "            var _e = #{cpu_f32_load_scalar("b_#{st.out_node}", "_base + _c", t)}",
        "            b_#{st.out_node}[unsafe_offset=_base + _c] = #{cpu_f32_to_out("_e * _inv", t)}",
        "            _c += 1"
      ]
      |> Enum.reject(&is_nil/1)
      |> Enum.join("\n")

    """
        # stage #{st.id}: fused CPU Softmax
        var _rows_#{st.id} = #{rows_e}
        var _cols_#{st.id} = #{cols_e}
        if _rows_#{st.id} > 0 and _cols_#{st.id} > 0:
            comptime _W_#{st.id} = simd_width_of[DType.float32]() * 2
            comptime _LOG2E_#{st.id} = Float32(1.4426950408889634)
            def _sm_range_#{st.id}(_rs: Int, _re: Int) {imm}:
                for _r in range(_rs, _re):
    #{indent_cpu_lines(row_lines, "        ")}
            if _rows_#{st.id} >= 32:
                var _nw_#{st.id} = min(max(1, num_physical_cores()), _rows_#{st.id} // 4)
                var _csize_#{st.id} = max(4, _rows_#{st.id} // (_nw_#{st.id} * 8))
                var _cur_raw_#{st.id} = alloc(Layout[Atomic[Int64]](count=1)).unsafe_leak()
                _cur_raw_#{st.id}.unsafe_write(Atomic[Int64](0))
                var _cur_#{st.id} = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(_cur_raw_#{st.id}))
                def _sm_w_#{st.id}(_t: Int) {imm}:
                    while True:
                        var _rs = Int(_cur_#{st.id}[].fetch_add(Int64(_csize_#{st.id})))
                        if _rs >= _rows_#{st.id}:
                            break
                        _sm_range_#{st.id}(_rs, min(_rows_#{st.id}, _rs + _csize_#{st.id}))
                parallelize(_sm_w_#{st.id}, _nw_#{st.id})
                _cur_raw_#{st.id}.unsafe_free()
            else:
                _sm_range_#{st.id}(0, _rows_#{st.id})
    """
    |> String.trim_trailing()
  end

  defp indent_cpu_lines(block, prefix) do
    block
    |> String.split("\n")
    |> Enum.map_join("\n", fn
      "" -> ""
      line -> prefix <> line
    end)
  end

  defp emit_cpu_f16_cast_helpers do
    """
    def _dfm_cpu_cast_pair_to_f32[dt: DType](
        src_a: Pointer[Scalar[dt], MutAnyOrigin],
        dst_a: Pointer[Float32, MutAnyOrigin],
        na: Int,
        src_b: Pointer[Scalar[dt], MutAnyOrigin],
        dst_b: Pointer[Float32, MutAnyOrigin],
        nb: Int,
    ):
        comptime W = simd_width_of[DType.float32]() * 2
        var total = na + nb
        var nw = min(max(1, num_physical_cores()), max(1, total // 8192))
        if nw > 1:
            var raw_csz = max(4096, total // (nw * 8))
            var csz = ((raw_csz + W - 1) // W) * W
            var cur_raw = alloc(Layout[Atomic[Int64]](count=1)).unsafe_leak()
            cur_raw.unsafe_write(Atomic[Int64](0))
            var cur = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(cur_raw))
            def worker(_t: Int) {imm}:
                while True:
                    var s = Int(cur[].fetch_add(Int64(csz)))
                    if s >= total:
                        break
                    var e = min(total, s + csz)
                    if s < na:
                        var ae = min(na, e)
                        var i = s
                        while i + W <= ae:
                            dst_a.unsafe_store[width=W](i, src_a.unsafe_load[width=W](i).cast[DType.float32]())
                            i += W
                        while i < ae:
                            dst_a[unsafe_offset=i] = src_a[unsafe_offset=i].cast[DType.float32]()
                            i += 1
                    if e > na:
                        var bs = max(0, s - na)
                        var be = e - na
                        var i = bs
                        while i + W <= be:
                            dst_b.unsafe_store[width=W](i, src_b.unsafe_load[width=W](i).cast[DType.float32]())
                            i += W
                        while i < be:
                            dst_b[unsafe_offset=i] = src_b[unsafe_offset=i].cast[DType.float32]()
                            i += 1
            parallelize(worker, nw)
            cur_raw.unsafe_free()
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
    ):
        comptime W = simd_width_of[DType.float32]() * 2
        var nw = min(max(1, num_physical_cores()), max(1, n // 8192))
        if nw > 1:
            var raw_csz = max(4096, n // (nw * 8))
            var csz = ((raw_csz + W - 1) // W) * W
            var cur_raw = alloc(Layout[Atomic[Int64]](count=1)).unsafe_leak()
            cur_raw.unsafe_write(Atomic[Int64](0))
            var cur = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(cur_raw))
            def worker(_t: Int) {imm}:
                while True:
                    var s = Int(cur[].fetch_add(Int64(csz)))
                    if s >= n:
                        break
                    var e = min(n, s + csz)
                    var i = s
                    while i + W <= e:
                        dst.unsafe_store[width=W](i, src.unsafe_load[width=W](i).cast[dt]())
                        i += W
                    while i < e:
                        dst[unsafe_offset=i] = src[unsafe_offset=i].cast[dt]()
                        i += 1
            parallelize(worker, nw)
            cur_raw.unsafe_free()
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

  ## Dot / MatMul

  defp simple_gemm?(st) do
    tuple_size(st.lhs_shape) == 2 and tuple_size(st.rhs_shape) == 2 and
      st.c1 == [1] and st.b1 == [] and st.c2 == [0] and st.b2 == [] and
      st.lhs_type == st.type and st.rhs_type == st.type and
      not Types.fp8_type?(st.type) and not Types.complex_type?(st.type)
  end

  defp simple_transpose_b?(st), do: st.c2 == [1]

  defp simple_float_gemm?(st) do
    tuple_size(st.lhs_shape) == 2 and tuple_size(st.rhs_shape) == 2 and
      st.c1 == [1] and st.b1 == [] and st.c2 in [[0], [1]] and st.b2 == [] and
      st.lhs_type == st.type and st.rhs_type == st.type and
      st.type in [{:f, 32}, {:f, 64}, {:f, 16}, {:bf, 16}]
  end

  defp batched_gemm?(st) do
    r1 = tuple_size(st.lhs_shape)
    r2 = tuple_size(st.rhs_shape)
    nb = length(st.b1)

    r1 >= 3 and r1 == r2 and nb == r1 - 2 and
      st.b1 == Enum.to_list(0..(nb - 1)//1) and
      st.b2 == st.b1 and
      st.c1 == [r1 - 1] and st.c2 == [r2 - 2] and
      st.lhs_type == st.type and st.rhs_type == st.type and
      not Types.fp8_type?(st.type) and not Types.complex_type?(st.type)
  end

  defp batched_transpose_b?(st), do: st.c2 == [tuple_size(st.rhs_shape) - 1]

  defp batched_float_gemm?(st) do
    r1 = tuple_size(st.lhs_shape)
    r2 = tuple_size(st.rhs_shape)
    nb = length(st.b1)

    r1 >= 3 and r1 == r2 and nb == r1 - 2 and
      st.b1 == Enum.to_list(0..(nb - 1)//1) and
      st.b2 == st.b1 and
      st.c1 == [r1 - 1] and st.c2 in [[r2 - 2], [r2 - 1]] and
      st.lhs_type == st.type and st.rhs_type == st.type and
      st.type in [{:f, 32}, {:f, 64}, {:f, 16}, {:bf, 16}]
  end

  defp guard_cpu_block(block, exprs) do
    needed =
      exprs
      |> Enum.reject(&SymDim.always_positive?/1)
      |> Enum.uniq()

    case needed do
      [] ->
        block

      list ->
        cond_str = Enum.map_join(list, " and ", fn e -> "#{SymDim.to_mojo_int(e)} > 0" end)

        indented =
          block
          |> String.split("\n")
          |> Enum.map_join("\n", &("    " <> &1))

        "    if #{cond_str}:\n#{indented}"
    end
  end

  defp cpu_matmul_call(v14?, transpose_b?, tc, ta, tb, ep_fn \\ nil) do
    cond do
      v14? and transpose_b? and ep_fn ->
        "matmul[transpose_b=True](#{tc}, #{ta}, #{tb}, #{ep_fn}, _cpu_ctx[])"

      v14? and ep_fn ->
        "matmul(#{tc}, #{ta}, #{tb}, #{ep_fn}, _cpu_ctx[])"

      v14? and transpose_b? ->
        "matmul[transpose_b=True](#{tc}, #{ta}, #{tb}, _cpu_ctx[])"

      v14? ->
        "matmul(#{tc}, #{ta}, #{tb}, _cpu_ctx[])"

      transpose_b? and ep_fn ->
        "matmul[transpose_b=True, target=\"cpu\", elementwise_compute_lambda_fn=#{ep_fn}](#{tc}, #{ta}, #{tb}, _cpu_ctx[])"

      ep_fn ->
        "matmul[target=\"cpu\", elementwise_compute_lambda_fn=#{ep_fn}](#{tc}, #{ta}, #{tb}, _cpu_ctx[])"

      transpose_b? ->
        "matmul[transpose_b=True, target=\"cpu\"](#{tc}, #{ta}, #{tb}, _cpu_ctx[])"

      true ->
        "matmul[target=\"cpu\"](#{tc}, #{ta}, #{tb}, _cpu_ctx[])"
    end
  end

  defp static_apple_amx_choice(dims) do
    if Enum.all?(dims, &is_integer/1) do
      macs = Enum.reduce(dims, 1, &(&1 * &2))
      if macs >= 262_144, do: :amx_only, else: :direct_only
    else
      :runtime_dispatch
    end
  end

  defp emit_linalg_gemm_2d(st, v14?) do
    {m, k} = st.lhs_shape
    transpose_b? = simple_transpose_b?(st)
    n = if transpose_b?, do: elem(st.rhs_shape, 0), else: elem(st.rhs_shape, 1)
    b_dims = if transpose_b?, do: [n, k], else: [k, n]

    direct_call =
      cpu_matmul_call(v14?, transpose_b?, "_tc_#{st.id}", "_ta_#{st.id}", "_tb_#{st.id}")

    direct_body = fn ind ->
      """
      #{ind}var _ta_#{st.id} = TileTensor(b_#{st.lhs}, #{SymDim.to_mojo_row_major([m, k])})
      #{ind}var _tb_#{st.id} = TileTensor(b_#{st.rhs}, #{SymDim.to_mojo_row_major(b_dims)})
      #{ind}var _tc_#{st.id} = TileTensor(b_#{st.out_node}, #{SymDim.to_mojo_row_major([m, n])})
      #{ind}#{direct_call}
      """
      |> String.trim_trailing()
    end

    block =
      if st.type in [{:f, 16}, {:bf, 16}] do
        dt = Types.mojo_dtype(st.type)
        m_e = SymDim.to_mojo_int(m)
        n_e = SymDim.to_mojo_int(n)
        k_e = SymDim.to_mojo_int(k)
        mk_e = SymDim.to_mojo_int(SymDim.mul(m, k))
        kn_e = SymDim.to_mojo_int(SymDim.mul(k, n))
        mn_e = SymDim.to_mojo_int(SymDim.mul(m, n))

        f32_call =
          cpu_matmul_call(v14?, transpose_b?, "_tcf_#{st.id}", "_taf_#{st.id}", "_tbf_#{st.id}")

        amx_body = fn ind ->
          """
          #{ind}var _af_#{st.id} = alloc(Layout[Float32](count=#{mk_e})).unsafe_leak()
          #{ind}var _bf_#{st.id} = alloc(Layout[Float32](count=#{kn_e})).unsafe_leak()
          #{ind}var _cf_#{st.id} = alloc(Layout[Float32](count=#{mn_e})).unsafe_leak()
          #{ind}try:
          #{ind}    var _ap_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_af_#{st.id}))
          #{ind}    var _bp_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_bf_#{st.id}))
          #{ind}    var _cp_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_cf_#{st.id}))
          #{ind}    _dfm_cpu_cast_pair_to_f32[#{dt}](b_#{st.lhs}, _ap_#{st.id}, #{mk_e}, b_#{st.rhs}, _bp_#{st.id}, #{kn_e})
          #{ind}    var _taf_#{st.id} = TileTensor(_ap_#{st.id}, #{SymDim.to_mojo_row_major([m, k])})
          #{ind}    var _tbf_#{st.id} = TileTensor(_bp_#{st.id}, #{SymDim.to_mojo_row_major(b_dims)})
          #{ind}    var _tcf_#{st.id} = TileTensor(_cp_#{st.id}, #{SymDim.to_mojo_row_major([m, n])})
          #{ind}    #{f32_call}
          #{ind}    _dfm_cpu_cast_from_f32[#{dt}](_cp_#{st.id}, b_#{st.out_node}, #{mn_e})
          #{ind}finally:
          #{ind}    _af_#{st.id}.unsafe_free()
          #{ind}    _bf_#{st.id}.unsafe_free()
          #{ind}    _cf_#{st.id}.unsafe_free()
          """
          |> String.trim_trailing()
        end

        tb_flag = if transpose_b?, do: "True", else: "False"

        bf16_dispatch = fn ind ->
          """
          #{ind}comptime if CompilationTarget.is_macos() and CompilationTarget.is_apple_silicon():
          #{amx_body.(ind <> "    ")}
          #{ind}elif CompilationTarget.has_neon() and not CompilationTarget.is_macos():
          #{ind}    comptime if CompilationTarget._has_feature["bf16"]():
          #{ind}        if (#{m_e}) >= 4:
          #{ind}            _dfm_cpu_bf16_mmla_matmul[#{tb_flag}](b_#{st.lhs}, b_#{st.rhs}, b_#{st.out_node}, #{m_e}, #{n_e}, #{k_e})
          #{ind}        else:
          #{direct_body.(ind <> "            ")}
          #{ind}    else:
          #{direct_body.(ind <> "        ")}
          #{ind}else:
          #{direct_body.(ind <> "    ")}
          """
          |> String.trim_trailing()
        end

        f16_dispatch = fn ind ->
          """
          #{ind}comptime if CompilationTarget.is_macos() and CompilationTarget.is_apple_silicon():
          #{amx_body.(ind <> "    ")}
          #{ind}else:
          #{direct_body.(ind <> "    ")}
          """
          |> String.trim_trailing()
        end

        dispatch_body = if st.type == {:bf, 16}, do: bf16_dispatch, else: f16_dispatch

        case static_apple_amx_choice([m, n, k]) do
          :direct_only ->
            direct_body.("    ")

          :amx_only ->
            dispatch_body.("    ")

          :runtime_dispatch ->
            """
                if (#{m_e}) * (#{n_e}) * (#{k_e}) >= 262144:
            #{dispatch_body.("        ")}
                else:
            #{direct_body.("        ")}
            """
            |> String.trim_trailing()
        end
        |> guard_cpu_block([m, k, n])
      else
        direct_body.("    ")
        |> guard_cpu_block([m, k, n])
      end

    "    # stage #{st.id}: MAX linalg.matmul CPU\n" <> block
  end

  defp emit_linalg_gemm_2d_fused(st, all_nodes, v14?) do
    dot = st.dot
    {m, k} = dot.lhs_shape
    transpose_b? = simple_transpose_b?(dot)
    n = if transpose_b?, do: elem(dot.rhs_shape, 0), else: elem(dot.rhs_shape, 1)
    b_dims = if transpose_b?, do: [n, k], else: [k, n]

    ptr_fn = fn id -> "b_#{id}" end
    {_captured_ids, ep_fn_code} = Ops.emit_matmul_epilogue_fn(st, all_nodes, ptr_fn, "    ", v14?)

    direct_call =
      cpu_matmul_call(
        v14?,
        transpose_b?,
        "_tc_#{st.id}",
        "_ta_#{st.id}",
        "_tb_#{st.id}",
        "_ep_#{st.id}"
      )

    direct_body = fn ind ->
      """
      #{ind}var _ta_#{st.id} = TileTensor(b_#{dot.lhs}, #{SymDim.to_mojo_row_major([m, k])})
      #{ind}var _tb_#{st.id} = TileTensor(b_#{dot.rhs}, #{SymDim.to_mojo_row_major(b_dims)})
      #{ind}var _tc_#{st.id} = TileTensor(b_#{st.out_node}, #{SymDim.to_mojo_row_major([m, n])})
      #{ind}#{direct_call}
      """
      |> String.trim_trailing()
    end

    header = "    # stage #{st.id}: MAX linalg.matmul + fused epilogue CPU"

    call_block =
      if dot.type in [{:f, 16}, {:bf, 16}] do
        dt = Types.mojo_dtype(dot.type)
        m_e = SymDim.to_mojo_int(m)
        n_e = SymDim.to_mojo_int(n)
        k_e = SymDim.to_mojo_int(k)
        mk_e = SymDim.to_mojo_int(SymDim.mul(m, k))
        kn_e = SymDim.to_mojo_int(SymDim.mul(k, n))
        mn_e = SymDim.to_mojo_int(SymDim.mul(m, n))

        f32_call =
          cpu_matmul_call(
            v14?,
            transpose_b?,
            "_tcf_#{st.id}",
            "_taf_#{st.id}",
            "_tbf_#{st.id}",
            "_ep_#{st.id}"
          )

        amx_body = fn ind ->
          """
          #{ind}var _af_#{st.id} = alloc(Layout[Float32](count=#{mk_e})).unsafe_leak()
          #{ind}var _bf_#{st.id} = alloc(Layout[Float32](count=#{kn_e})).unsafe_leak()
          #{ind}var _cf_#{st.id} = alloc(Layout[Float32](count=#{mn_e})).unsafe_leak()
          #{ind}try:
          #{ind}    var _ap_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_af_#{st.id}))
          #{ind}    var _bp_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_bf_#{st.id}))
          #{ind}    var _cp_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_cf_#{st.id}))
          #{ind}    _dfm_cpu_cast_pair_to_f32[#{dt}](b_#{dot.lhs}, _ap_#{st.id}, #{mk_e}, b_#{dot.rhs}, _bp_#{st.id}, #{kn_e})
          #{ind}    var _taf_#{st.id} = TileTensor(_ap_#{st.id}, #{SymDim.to_mojo_row_major([m, k])})
          #{ind}    var _tbf_#{st.id} = TileTensor(_bp_#{st.id}, #{SymDim.to_mojo_row_major(b_dims)})
          #{ind}    var _tcf_#{st.id} = TileTensor(_cp_#{st.id}, #{SymDim.to_mojo_row_major([m, n])})
          #{ind}    #{f32_call}
          #{ind}    _dfm_cpu_cast_from_f32[#{dt}](_cp_#{st.id}, b_#{st.out_node}, #{mn_e})
          #{ind}finally:
          #{ind}    _af_#{st.id}.unsafe_free()
          #{ind}    _bf_#{st.id}.unsafe_free()
          #{ind}    _cf_#{st.id}.unsafe_free()
          """
          |> String.trim_trailing()
        end

        fused_cond = "CompilationTarget.is_macos() and CompilationTarget.is_apple_silicon()"

        case static_apple_amx_choice([m, n, k]) do
          :direct_only ->
            direct_body.("    ")

          :amx_only ->
            """
                comptime if #{fused_cond}:
            #{amx_body.("        ")}
                else:
            #{direct_body.("        ")}
            """
            |> String.trim_trailing()

          :runtime_dispatch ->
            """
                comptime if #{fused_cond}:
                    if (#{m_e}) * (#{n_e}) * (#{k_e}) >= 262144:
            #{amx_body.("            ")}
                    else:
            #{direct_body.("            ")}
                else:
            #{direct_body.("        ")}
            """
            |> String.trim_trailing()
        end
        |> guard_cpu_block([m, k, n])
      else
        direct_body.("    ")
        |> guard_cpu_block([m, k, n])
      end

    Enum.join([header, ep_fn_code, call_block], "\n")
  end

  defp emit_linalg_batched_gemm(st, v14?) do
    dims1 = Tuple.to_list(st.lhs_shape)
    dims2 = Tuple.to_list(st.rhs_shape)
    nb = length(st.b1)
    transpose_b? = batched_transpose_b?(st)
    batch_total = dims1 |> Enum.take(nb) |> Enum.reduce(1, &SymDim.mul(&2, &1))
    m = Enum.at(dims1, nb)
    k = Enum.at(dims1, nb + 1)
    n = if transpose_b?, do: Enum.at(dims2, nb), else: Enum.at(dims2, nb + 1)
    b_dims = if transpose_b?, do: [batch_total, n, k], else: [batch_total, k, n]

    bmm_call =
      cond do
        v14? and transpose_b? ->
          "batched_matmul[transpose_b=True](_tc_#{st.id}, _ta_#{st.id}, _tb_#{st.id}, context=_cpu_ctx[])"

        v14? ->
          "batched_matmul(_tc_#{st.id}, _ta_#{st.id}, _tb_#{st.id}, context=_cpu_ctx[])"

        transpose_b? ->
          "batched_matmul[transpose_b=True, target=\"cpu\"](_tc_#{st.id}, _ta_#{st.id}, _tb_#{st.id}, context=_cpu_ctx[])"

        true ->
          "batched_matmul[target=\"cpu\"](_tc_#{st.id}, _ta_#{st.id}, _tb_#{st.id}, context=_cpu_ctx[])"
      end

    direct_body = fn ind ->
      """
      #{ind}var _ta_#{st.id} = TileTensor(b_#{st.lhs}, #{SymDim.to_mojo_row_major([batch_total, m, k])})
      #{ind}var _tb_#{st.id} = TileTensor(b_#{st.rhs}, #{SymDim.to_mojo_row_major(b_dims)})
      #{ind}var _tc_#{st.id} = TileTensor(b_#{st.out_node}, #{SymDim.to_mojo_row_major([batch_total, m, n])})
      #{ind}#{bmm_call}
      """
      |> String.trim_trailing()
    end

    block =
      if st.type in [{:f, 16}, {:bf, 16}] do
        dt = Types.mojo_dtype(st.type)
        sc = Types.mojo_scalar(st.type)
        b_e = SymDim.to_mojo_int(batch_total)
        m_e = SymDim.to_mojo_int(m)
        n_e = SymDim.to_mojo_int(n)
        k_e = SymDim.to_mojo_int(k)
        mk_e = SymDim.to_mojo_int(SymDim.mul(m, k))
        kn_e = SymDim.to_mojo_int(SymDim.mul(k, n))
        mn_e = SymDim.to_mojo_int(SymDim.mul(m, n))
        b_dims_2d = if transpose_b?, do: [n, k], else: [k, n]

        mm_no_ctx =
          cond do
            v14? and transpose_b? ->
              "matmul[transpose_b=True](_tcf, _taf, _tbf)"

            v14? ->
              "matmul(_tcf, _taf, _tbf)"

            transpose_b? ->
              "matmul[transpose_b=True, target=\"cpu\"](_tcf, _taf, _tbf)"

            true ->
              "matmul[target=\"cpu\"](_tcf, _taf, _tbf)"
          end

        mm_with_ctx =
          cpu_matmul_call(v14?, transpose_b?, "_tcf_#{st.id}", "_taf_#{st.id}", "_tbf_#{st.id}")

        amx_par_body = fn ind ->
          """
          #{ind}var _pa_#{st.id} = Int(b_#{st.lhs})
          #{ind}var _pb_#{st.id} = Int(b_#{st.rhs})
          #{ind}var _pc_#{st.id} = Int(b_#{st.out_node})
          #{ind}var _nw_#{st.id} = min(#{b_e}, 8)
          #{ind}var _err_#{st.id} = alloc(Layout[Int32](count=1)).unsafe_leak()
          #{ind}_err_#{st.id}[0] = 0
          #{ind}def _bmm_w_#{st.id}(_w: Int) {imm}:
          #{ind}    var _af = alloc(Layout[Float32](count=#{mk_e})).unsafe_leak()
          #{ind}    var _bf = alloc(Layout[Float32](count=#{kn_e})).unsafe_leak()
          #{ind}    var _cf = alloc(Layout[Float32](count=#{mn_e})).unsafe_leak()
          #{ind}    var _ap = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_af))
          #{ind}    var _bp = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_bf))
          #{ind}    var _cp = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_cf))
          #{ind}    var _s = (_w * (#{b_e})) // _nw_#{st.id}
          #{ind}    var _e = ((_w + 1) * (#{b_e})) // _nw_#{st.id}
          #{ind}    for _bi in range(_s, _e):
          #{ind}        _dfm_cpu_cast_to_f32_serial[#{dt}](Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_pa_#{st.id} + _bi * (#{mk_e}) * 2), _ap, #{mk_e})
          #{ind}        _dfm_cpu_cast_to_f32_serial[#{dt}](Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_pb_#{st.id} + _bi * (#{kn_e}) * 2), _bp, #{kn_e})
          #{ind}        var _taf = TileTensor(_ap, #{SymDim.to_mojo_row_major([m, k])})
          #{ind}        var _tbf = TileTensor(_bp, #{SymDim.to_mojo_row_major(b_dims_2d)})
          #{ind}        var _tcf = TileTensor(_cp, #{SymDim.to_mojo_row_major([m, n])})
          #{ind}        try:
          #{ind}            #{mm_no_ctx}
          #{ind}        except:
          #{ind}            _err_#{st.id}[0] = 1
          #{ind}        _dfm_cpu_cast_from_f32_serial[#{dt}](_cp, Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_pc_#{st.id} + _bi * (#{mn_e}) * 2), #{mn_e})
          #{ind}    _af.unsafe_free()
          #{ind}    _bf.unsafe_free()
          #{ind}    _cf.unsafe_free()
          #{ind}parallelize(_bmm_w_#{st.id}, _nw_#{st.id})
          #{ind}var _failed_#{st.id} = _err_#{st.id}[0]
          #{ind}_err_#{st.id}.unsafe_free()
          #{ind}if _failed_#{st.id} != 0:
          #{ind}    raise Error("CPU batched matmul failed")
          """
          |> String.trim_trailing()
        end

        amx_seq_body = fn ind ->
          """
          #{ind}var _pa_#{st.id} = Int(b_#{st.lhs})
          #{ind}var _pb_#{st.id} = Int(b_#{st.rhs})
          #{ind}var _pc_#{st.id} = Int(b_#{st.out_node})
          #{ind}var _af_#{st.id} = alloc(Layout[Float32](count=#{mk_e})).unsafe_leak()
          #{ind}var _bf_#{st.id} = alloc(Layout[Float32](count=#{kn_e})).unsafe_leak()
          #{ind}var _cf_#{st.id} = alloc(Layout[Float32](count=#{mn_e})).unsafe_leak()
          #{ind}var _ap_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_af_#{st.id}))
          #{ind}var _bp_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_bf_#{st.id}))
          #{ind}var _cp_#{st.id} = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(_cf_#{st.id}))
          #{ind}var _taf_#{st.id} = TileTensor(_ap_#{st.id}, #{SymDim.to_mojo_row_major([m, k])})
          #{ind}var _tbf_#{st.id} = TileTensor(_bp_#{st.id}, #{SymDim.to_mojo_row_major(b_dims_2d)})
          #{ind}var _tcf_#{st.id} = TileTensor(_cp_#{st.id}, #{SymDim.to_mojo_row_major([m, n])})
          #{ind}for _bi_#{st.id} in range(#{b_e}):
          #{ind}    _dfm_cpu_cast_pair_to_f32[#{dt}](Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_pa_#{st.id} + _bi_#{st.id} * (#{mk_e}) * 2), _ap_#{st.id}, #{mk_e}, Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_pb_#{st.id} + _bi_#{st.id} * (#{kn_e}) * 2), _bp_#{st.id}, #{kn_e})
          #{ind}    #{mm_with_ctx}
          #{ind}    _dfm_cpu_cast_from_f32[#{dt}](_cp_#{st.id}, Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_pc_#{st.id} + _bi_#{st.id} * (#{mn_e}) * 2), #{mn_e})
          #{ind}_af_#{st.id}.unsafe_free()
          #{ind}_bf_#{st.id}.unsafe_free()
          #{ind}_cf_#{st.id}.unsafe_free()
          """
          |> String.trim_trailing()
        end

        amx_body = fn ind ->
          cond do
            is_integer(batch_total) and batch_total >= 4 ->
              amx_par_body.(ind)

            is_integer(batch_total) ->
              amx_seq_body.(ind)

            true ->
              """
              #{ind}if (#{b_e}) >= 4:
              #{amx_par_body.(ind <> "    ")}
              #{ind}else:
              #{amx_seq_body.(ind <> "    ")}
              """
              |> String.trim_trailing()
          end
        end

        case static_apple_amx_choice([batch_total, m, n, k]) do
          :direct_only ->
            direct_body.("    ")

          :amx_only ->
            """
                comptime if CompilationTarget.is_macos() and CompilationTarget.is_apple_silicon():
            #{amx_body.("        ")}
                else:
            #{direct_body.("        ")}
            """
            |> String.trim_trailing()

          :runtime_dispatch ->
            """
                comptime if CompilationTarget.is_macos() and CompilationTarget.is_apple_silicon():
                    if (#{b_e}) * (#{m_e}) * (#{n_e}) * (#{k_e}) >= 262144:
            #{amx_body.("            ")}
                    else:
            #{direct_body.("            ")}
                else:
            #{direct_body.("        ")}
            """
            |> String.trim_trailing()
        end
        |> guard_cpu_block([batch_total, m, k, n])
      else
        direct_body.("    ")
        |> guard_cpu_block([batch_total, m, k, n])
      end

    "    # stage #{st.id}: MAX linalg.bmm CPU\n" <> block
  end

  defp emit_gemm_2d(st) do
    {m, k} = st.lhs_shape
    {_k, n} = st.rhs_shape
    dtype = Types.mojo_dtype(st.type)
    zero = Types.format_literal(0, st.type)
    m_e = SymDim.to_mojo_int(m)
    k_e = SymDim.to_mojo_int(k)
    n_e = SymDim.to_mojo_int(n)
    mn_e = SymDim.to_mojo_int(SymDim.mul(m, n))

    """
        # stage #{st.id}: 2D SIMD GEMM
        comptime nelts_#{st.id} = simd_width_of[#{dtype}]()
        for _idx in range(#{mn_e}):
            b_#{st.out_node}[unsafe_offset=_idx] = #{zero}
        if #{n_e} > 0:
            for _i in range(#{m_e}):
                var _c_row = _i * #{n_e}
                var _a_row = _i * #{k_e}
                for _k in range(#{k_e}):
                    var _a_ik = b_#{st.lhs}[unsafe_offset=_a_row + _k]
                    var _b_row = _k * #{n_e}
                    def _gemm_#{st.id}[width: Int](_j: Int) {imm}:
                        var _c = b_#{st.out_node}.unsafe_load[width=width](_c_row + _j)
                        var _b = b_#{st.rhs}.unsafe_load[width=width](_b_row + _j)
                        b_#{st.out_node}.unsafe_store[width=width](_c_row + _j, _c + _a_ik * _b)
                    vectorize[nelts_#{st.id}](#{n_e}, _gemm_#{st.id})
    """
    |> String.trim_trailing()
  end

  defp emit_batched_gemm(st) do
    dims1 = Tuple.to_list(st.lhs_shape)
    dims2 = Tuple.to_list(st.rhs_shape)
    nb = length(st.b1)
    batch_total = dims1 |> Enum.take(nb) |> Enum.reduce(1, &SymDim.mul(&2, &1))
    m = Enum.at(dims1, nb)
    k = Enum.at(dims1, nb + 1)
    n = Enum.at(dims2, nb + 1)
    dtype = Types.mojo_dtype(st.type)
    zero = Types.format_literal(0, st.type)
    b_e = SymDim.to_mojo_int(batch_total)
    m_e = SymDim.to_mojo_int(m)
    k_e = SymDim.to_mojo_int(k)
    n_e = SymDim.to_mojo_int(n)
    mk_e = SymDim.to_mojo_int(SymDim.mul(m, k))
    kn_e = SymDim.to_mojo_int(SymDim.mul(k, n))
    mn_e = SymDim.to_mojo_int(SymDim.mul(m, n))
    bmn_e = SymDim.to_mojo_int(SymDim.mul(batch_total, SymDim.mul(m, n)))

    """
        # stage #{st.id}: Batched SIMD GEMM
        comptime nelts_#{st.id} = simd_width_of[#{dtype}]()
        for _idx in range(#{bmn_e}):
            b_#{st.out_node}[unsafe_offset=_idx] = #{zero}
        if #{n_e} > 0:
            for _b in range(#{b_e}):
                var _a_base = _b * #{mk_e}
                var _b_base = _b * #{kn_e}
                var _c_base = _b * #{mn_e}
                for _i in range(#{m_e}):
                    var _c_row = _c_base + _i * #{n_e}
                    var _a_row = _a_base + _i * #{k_e}
                    for _k in range(#{k_e}):
                        var _a_ik = b_#{st.lhs}[unsafe_offset=_a_row + _k]
                        var _b_row = _b_base + _k * #{n_e}
                        def _bgemm_#{st.id}[width: Int](_j: Int) {imm}:
                            var _c = b_#{st.out_node}.unsafe_load[width=width](_c_row + _j)
                            var _bv = b_#{st.rhs}.unsafe_load[width=width](_b_row + _j)
                            b_#{st.out_node}.unsafe_store[width=width](_c_row + _j, _c + _a_ik * _bv)
                        vectorize[nelts_#{st.id}](#{n_e}, _bgemm_#{st.id})
    """
    |> String.trim_trailing()
  end

  defp emit_general_dot(st) do
    dims1 = Tuple.to_list(st.lhs_shape)
    dims2 = Tuple.to_list(st.rhs_shape)
    strides1 = Types.row_major_strides(st.lhs_shape)
    strides2 = Types.row_major_strides(st.rhs_shape)
    out_dims = Tuple.to_list(st.out_shape)
    out_strides = Types.row_major_strides(st.out_shape)

    free1 = Enum.to_list(0..(length(dims1) - 1)//1) -- (st.b1 ++ st.c1)
    free2 = Enum.to_list(0..(length(dims2) - 1)//1) -- (st.b2 ++ st.c2)

    nb = length(st.b1)
    nf1 = length(free1)

    c_dims = Enum.map(st.c1, &Enum.at(dims1, &1))
    c_strides = Types.row_major_strides(List.to_tuple(c_dims))
    c_size = Enum.reduce(c_dims, 1, &SymDim.mul(&2, &1))

    lhs_base_terms =
      Enum.with_index(st.b1, fn ax, out_ax ->
        term_for_coord("_o", out_ax, out_dims, out_strides, Enum.at(strides1, ax))
      end) ++
        Enum.with_index(free1, fn ax, idx ->
          term_for_coord("_o", nb + idx, out_dims, out_strides, Enum.at(strides1, ax))
        end)

    rhs_base_terms =
      Enum.with_index(st.b2, fn ax, out_ax ->
        term_for_coord("_o", out_ax, out_dims, out_strides, Enum.at(strides2, ax))
      end) ++
        Enum.with_index(free2, fn ax, idx ->
          term_for_coord("_o", nb + nf1 + idx, out_dims, out_strides, Enum.at(strides2, ax))
        end)

    lhs_k_terms =
      Enum.with_index(st.c1, fn ax, k_pos ->
        term_for_coord("_k", k_pos, c_dims, c_strides, Enum.at(strides1, ax))
      end)

    rhs_k_terms =
      Enum.with_index(st.c2, fn ax, k_pos ->
        term_for_coord("_k", k_pos, c_dims, c_strides, Enum.at(strides2, ax))
      end)

    join_terms = fn
      [] -> "0"
      list -> Enum.join(list, " + ")
    end

    acc_type = Types.compute_type(st.type)
    zero = Types.format_literal(0, acc_type)

    lhs_val =
      Types.cast_expr(
        "b_#{st.lhs}[unsafe_offset=_l_base + #{join_terms.(lhs_k_terms)}]",
        st.lhs_type,
        acc_type
      )

    rhs_val =
      Types.cast_expr(
        "b_#{st.rhs}[unsafe_offset=_r_base + #{join_terms.(rhs_k_terms)}]",
        st.rhs_type,
        acc_type
      )

    out_val = Types.from_compute("_acc", st.type)

    """
        # stage #{st.id}: General dot contraction
        for _o in range(#{SymDim.to_mojo_int(st.size)}):
            var _l_base = #{join_terms.(lhs_base_terms)}
            var _r_base = #{join_terms.(rhs_base_terms)}
            var _acc = #{zero}
            for _k in range(#{SymDim.to_mojo_int(c_size)}):
                _acc = _acc + #{lhs_val} * #{rhs_val}
            b_#{st.out_node}[unsafe_offset=_o] = #{out_val}
    """
    |> String.trim_trailing()
  end

  ## Transpose, Slice, Concatenate

  defp emit_transpose(st) do
    in_dims = Tuple.to_list(st.input_shape)
    out_dims = Tuple.to_list(st.out_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    in_strides = Types.row_major_strides(st.input_shape)
    rank = length(out_dims)
    size_e = SymDim.to_mojo_int(st.size)

    last_two_swap? =
      rank >= 2 and st.axes == Enum.to_list(0..(rank - 3)//1) ++ [rank - 1, rank - 2]

    cond do
      last_two_swap? ->
        batch = in_dims |> Enum.take(rank - 2) |> Enum.reduce(1, &SymDim.mul(&2, &1))
        m = Enum.at(in_dims, rank - 2)
        n = Enum.at(in_dims, rank - 1)
        b_e = SymDim.to_mojo_int(batch)
        m_e = SymDim.to_mojo_int(m)
        n_e = SymDim.to_mojo_int(n)

        dispatch_tail =
          if SymDim.static_int?(st.size) and st.size < 16_384 do
            "        _tr_range_#{st.id}(0, _tot_t_#{st.id})"
          else
            """
                    if _tb_#{st.id} * _tmn_#{st.id} >= 16384 and _tot_t_#{st.id} >= 4:
                        var _nw_#{st.id} = min(max(1, num_physical_cores()), _tot_t_#{st.id} // 2)
                        var _csize_#{st.id} = max(2, _tot_t_#{st.id} // (_nw_#{st.id} * 8))
                        var _cur_raw_#{st.id} = alloc(Layout[Atomic[Int64]](count=1)).unsafe_leak()
                        _cur_raw_#{st.id}.unsafe_write(Atomic[Int64](0))
                        var _cur_#{st.id} = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(_cur_raw_#{st.id}))
                        def _tr_w_#{st.id}(_t: Int) {imm}:
                            while True:
                                var _ts = Int(_cur_#{st.id}[].fetch_add(Int64(_csize_#{st.id})))
                                if _ts >= _tot_t_#{st.id}:
                                    break
                                _tr_range_#{st.id}(_ts, min(_tot_t_#{st.id}, _ts + _csize_#{st.id}))
                        parallelize(_tr_w_#{st.id}, _nw_#{st.id})
                        _cur_raw_#{st.id}.unsafe_free()
                    else:
                        _tr_range_#{st.id}(0, _tot_t_#{st.id})
            """
            |> String.trim_trailing()
          end

        """
            # stage #{st.id}: tiled CPU transpose axes=#{inspect(st.axes)}
            var _tb_#{st.id} = #{b_e}
            var _tm_#{st.id} = #{m_e}
            var _tn_#{st.id} = #{n_e}
            var _tmn_#{st.id} = _tm_#{st.id} * _tn_#{st.id}
            if _tb_#{st.id} > 0 and _tmn_#{st.id} > 0:
                var _mt_#{st.id} = (_tm_#{st.id} + 15) // 16
                var _nt_#{st.id} = (_tn_#{st.id} + 15) // 16
                var _bt_#{st.id} = _mt_#{st.id} * _nt_#{st.id}
                var _tot_t_#{st.id} = _tb_#{st.id} * _bt_#{st.id}
                def _tr_range_#{st.id}(_ts: Int, _te: Int) {imm}:
                    for _ti in range(_ts, _te):
                        var _b = _ti // _bt_#{st.id}
                        var _rem = _ti % _bt_#{st.id}
                        var _i0 = (_rem // _nt_#{st.id}) * 16
                        var _j0 = (_rem % _nt_#{st.id}) * 16
                        var _ie = min(_i0 + 16, _tm_#{st.id})
                        var _je = min(_j0 + 16, _tn_#{st.id})
                        var _base = _b * _tmn_#{st.id}
                        for _ii in range(_i0, _ie):
                            var _src_row = _base + _ii * _tn_#{st.id}
                            for _jj in range(_j0, _je):
                                b_#{st.out_node}[unsafe_offset=_base + _jj * _tm_#{st.id} + _ii] = b_#{st.input}[unsafe_offset=_src_row + _jj]
        #{dispatch_tail}
        """
        |> String.trim_trailing()

      SymDim.static_int?(st.size) and st.size < 16_384 ->
        src_terms =
          st.axes
          |> Enum.with_index()
          |> Enum.map(fn {in_ax, out_ax} ->
            term_for_coord("_o", out_ax, out_dims, out_strides, Enum.at(in_strides, in_ax))
          end)

        src_expr = if src_terms == [], do: "0", else: Enum.join(src_terms, " + ")

        """
            # stage #{st.id}: transpose axes=#{inspect(st.axes)}
            for _o in range(#{size_e}):
                b_#{st.out_node}[unsafe_offset=_o] = b_#{st.input}[unsafe_offset=#{src_expr}]
        """
        |> String.trim_trailing()

      true ->
        src_terms =
          st.axes
          |> Enum.with_index()
          |> Enum.map(fn {in_ax, out_ax} ->
            term_for_coord("_o", out_ax, out_dims, out_strides, Enum.at(in_strides, in_ax))
          end)

        src_expr = if src_terms == [], do: "0", else: Enum.join(src_terms, " + ")

        """
            # stage #{st.id}: parallel CPU transpose axes=#{inspect(st.axes)}
            var _tsz_#{st.id} = #{size_e}
            if _tsz_#{st.id} > 0:
                def _tr_range_#{st.id}(_os: Int, _oe: Int) {imm}:
                    for _o in range(_os, _oe):
                        b_#{st.out_node}[unsafe_offset=_o] = b_#{st.input}[unsafe_offset=#{src_expr}]
                if _tsz_#{st.id} >= 16384:
                    var _nw_#{st.id} = min(max(1, num_physical_cores()), _tsz_#{st.id} // 4096)
                    var _csize_#{st.id} = max(4096, _tsz_#{st.id} // (_nw_#{st.id} * 8))
                    var _cur_raw_#{st.id} = alloc(Layout[Atomic[Int64]](count=1)).unsafe_leak()
                    _cur_raw_#{st.id}.unsafe_write(Atomic[Int64](0))
                    var _cur_#{st.id} = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(_cur_raw_#{st.id}))
                    def _tr_w_#{st.id}(_t: Int) {imm}:
                        while True:
                            var _os = Int(_cur_#{st.id}[].fetch_add(Int64(_csize_#{st.id})))
                            if _os >= _tsz_#{st.id}:
                                break
                            _tr_range_#{st.id}(_os, min(_tsz_#{st.id}, _os + _csize_#{st.id}))
                    parallelize(_tr_w_#{st.id}, _nw_#{st.id})
                    _cur_raw_#{st.id}.unsafe_free()
                else:
                    _tr_range_#{st.id}(0, _tsz_#{st.id})
        """
        |> String.trim_trailing()
    end
  end

  defp emit_slice(st) do
    out_dims = Tuple.to_list(st.out_shape)
    in_dims = Tuple.to_list(st.input_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    in_strides = Types.row_major_strides(st.input_shape)

    {start_preambles, start_exprs} =
      st.starts
      |> Enum.with_index()
      |> Enum.map(fn {spec, ax} ->
        in_d = SymDim.to_mojo_int(Enum.at(in_dims, ax))
        len = SymDim.to_mojo_int(Enum.at(st.lengths, ax))
        max_s = "max(0, #{in_d} - #{len})"

        case spec do
          {:static, s} ->
            {nil, {:static, s}}

          {:clamped_static, v} ->
            var = "_sl_#{st.id}_#{ax}"
            {"    var #{var} = min(max(#{SymDim.to_mojo_int(v)}, 0), #{max_s})", {:var, var}}

          {:dynamic, sid} ->
            var = "_sl_#{st.id}_#{ax}"
            st_type = Map.fetch!(st.dyn_start_types, sid)
            clamped = Ops.emit_clamped_index("b_#{sid}[unsafe_offset=0]", st_type, max_s)
            {"    var #{var} = #{clamped}", {:var, var}}
        end
      end)
      |> Enum.unzip()

    src_terms =
      Enum.with_index(out_dims, fn _dim, ax ->
        c = Ops.coord_expr("_o", ax, out_dims, out_strides)
        step = Enum.at(st.strides, ax)
        in_stride = Enum.at(in_strides, ax)

        coord =
          case Enum.at(start_exprs, ax) do
            {:static, s} ->
              cond do
                SymDim.static_eq?(s, 0) and SymDim.static_eq?(step, 1) -> c
                SymDim.static_eq?(s, 0) -> "(#{c}) * #{SymDim.to_mojo_int(step)}"
                SymDim.static_eq?(step, 1) -> "(#{SymDim.to_mojo_int(s)} + (#{c}))"
                true -> "(#{SymDim.to_mojo_int(s)} + (#{c}) * #{SymDim.to_mojo_int(step)})"
              end

            {:var, var} ->
              if SymDim.static_eq?(step, 1),
                do: "(#{var} + (#{c}))",
                else: "(#{var} + (#{c}) * #{SymDim.to_mojo_int(step)})"
          end

        if SymDim.static_eq?(in_stride, 1),
          do: coord,
          else: "(#{coord}) * #{SymDim.to_mojo_int(in_stride)}"
      end)

    src_expr = if src_terms == [], do: "0", else: Enum.join(src_terms, " + ")
    preamble = start_preambles |> Enum.reject(&is_nil/1) |> Enum.join("\n")

    lines =
      [
        "    # stage #{st.id}: slice",
        if(preamble != "", do: preamble),
        "    for _o in range(#{SymDim.to_mojo_int(st.size)}):",
        "        b_#{st.out_node}[unsafe_offset=_o] = b_#{st.input}[unsafe_offset=#{src_expr}]"
      ]
      |> Enum.reject(&is_nil/1)

    Enum.join(lines, "\n")
  end

  defp emit_put_slice(st) do
    out_dims = Tuple.to_list(st.out_shape)
    slice_dims = Tuple.to_list(st.slice_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    slice_strides = Types.row_major_strides(st.slice_shape)
    rank = length(out_dims)

    if rank == 0 do
      """
          # stage #{st.id}: put_slice (scalar)
          b_#{st.out_node}[unsafe_offset=0] = b_#{st.slice}[unsafe_offset=0]
      """
      |> String.trim_trailing()
    else
      start_decls =
        st.starts
        |> Enum.with_index()
        |> Enum.map(fn {spec, ax} ->
          td = SymDim.to_mojo_int(Enum.at(out_dims, ax))
          sd = SymDim.to_mojo_int(Enum.at(slice_dims, ax))
          max_s = "max(0, #{td} - #{sd})"

          case spec do
            {:static, v} ->
              "    var _ps_#{st.id}_#{ax} = min(max(#{SymDim.to_mojo_int(v)}, 0), #{max_s})"

            {:dynamic, sid} ->
              st_type = Map.fetch!(st.dyn_start_types, sid)
              clamped = Ops.emit_clamped_index("b_#{sid}[unsafe_offset=0]", st_type, max_s)
              "    var _ps_#{st.id}_#{ax} = #{clamped}"
          end
        end)

      coord_decls =
        Enum.map(0..(rank - 1)//1, fn ax ->
          c = Ops.coord_expr("_o", ax, out_dims, out_strides)
          "        var _c_#{ax} = #{c}"
        end)

      in_cond =
        Enum.map_join(0..(rank - 1)//1, " and ", fn ax ->
          sd = SymDim.to_mojo_int(Enum.at(slice_dims, ax))
          "(_c_#{ax} >= _ps_#{st.id}_#{ax} and _c_#{ax} < _ps_#{st.id}_#{ax} + #{sd})"
        end)

      sl_terms =
        Enum.map(0..(rank - 1)//1, fn ax ->
          ss = Enum.at(slice_strides, ax)
          diff = "(_c_#{ax} - _ps_#{st.id}_#{ax})"
          if SymDim.static_eq?(ss, 1), do: diff, else: "#{diff} * #{SymDim.to_mojo_int(ss)}"
        end)

      sl_expr = Enum.join(sl_terms, " + ")

      (["    # stage #{st.id}: put_slice"] ++
         start_decls ++
         [
           "    for _o in range(#{SymDim.to_mojo_int(st.size)}):"
         ] ++
         coord_decls ++
         [
           "        if #{in_cond}:",
           "            b_#{st.out_node}[unsafe_offset=_o] = b_#{st.slice}[unsafe_offset=#{sl_expr}]",
           "        else:",
           "            b_#{st.out_node}[unsafe_offset=_o] = b_#{st.target}[unsafe_offset=_o]"
         ])
      |> Enum.join("\n")
    end
  end

  defp emit_reverse(st) do
    dims = Tuple.to_list(st.out_shape)
    strides = Types.row_major_strides(st.out_shape)
    rev_set = MapSet.new(st.axes)

    src_terms =
      dims
      |> Enum.with_index()
      |> Enum.map(fn {d, ax} ->
        c = Ops.coord_expr("_o", ax, dims, strides)

        coord =
          if MapSet.member?(rev_set, ax), do: "(#{SymDim.to_mojo_int(d)} - 1 - (#{c}))", else: c

        s = Enum.at(strides, ax)
        if SymDim.static_eq?(s, 1), do: coord, else: "(#{coord}) * #{SymDim.to_mojo_int(s)}"
      end)

    src_expr = if src_terms == [], do: "0", else: Enum.join(src_terms, " + ")

    """
        # stage #{st.id}: reverse axes=#{inspect(st.axes)}
        for _o in range(#{SymDim.to_mojo_int(st.size)}):
            b_#{st.out_node}[unsafe_offset=_o] = b_#{st.input}[unsafe_offset=#{src_expr}]
    """
    |> String.trim_trailing()
  end

  defp emit_pad(st) do
    out_dims = Tuple.to_list(st.out_shape)
    in_dims = Tuple.to_list(st.input_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    in_strides = Types.row_major_strides(st.input_shape)
    rank = length(out_dims)

    if rank == 0 do
      """
          # stage #{st.id}: pad (scalar)
          b_#{st.out_node}[unsafe_offset=0] = b_#{st.input}[unsafe_offset=0]
      """
      |> String.trim_trailing()
    else
      axis_lines =
        st.padding_config
        |> Enum.with_index()
        |> Enum.flat_map(fn {{low, _high, interior}, ax} ->
          c = Ops.coord_expr("_o", ax, out_dims, out_strides)
          in_d = SymDim.to_mojo_int(Enum.at(in_dims, ax))
          in_s = SymDim.to_mojo_int(Enum.at(in_strides, ax))

          if interior == 0 do
            [
              "        var _pd_#{ax} = (#{c}) - (#{low})",
              "        if _pd_#{ax} < 0 or _pd_#{ax} >= #{in_d}:",
              "            _in_bounds = False",
              "        else:",
              "            _src_flat += _pd_#{ax} * #{in_s}"
            ]
          else
            step = interior + 1

            [
              "        var _pd_#{ax} = (#{c}) - (#{low})",
              "        if _pd_#{ax} < 0 or (_pd_#{ax} % #{step}) != 0 or (_pd_#{ax} // #{step}) >= #{in_d}:",
              "            _in_bounds = False",
              "        else:",
              "            _src_flat += (_pd_#{ax} // #{step}) * #{in_s}"
            ]
          end
        end)

      ([
         "    # stage #{st.id}: pad",
         "    var _pv_#{st.id} = b_#{st.pad_value}[unsafe_offset=0]",
         "    for _o in range(#{SymDim.to_mojo_int(st.size)}):",
         "        var _in_bounds = True",
         "        var _src_flat = 0"
       ] ++
         axis_lines ++
         [
           "        if _in_bounds:",
           "            b_#{st.out_node}[unsafe_offset=_o] = b_#{st.input}[unsafe_offset=_src_flat]",
           "        else:",
           "            b_#{st.out_node}[unsafe_offset=_o] = _pv_#{st.id}"
         ])
      |> Enum.join("\n")
    end
  end

  defp emit_gather(st) do
    in_dims = Tuple.to_list(st.input_shape)
    in_strides = Types.row_major_strides(st.input_shape)
    k = length(st.axes)
    rem_axes = Enum.to_list(0..(length(in_dims) - 1)//1) -- st.axes
    rem_dims = Enum.map(rem_axes, &Enum.at(in_dims, &1))
    rem_strides = Types.row_major_strides(List.to_tuple(rem_dims))
    slice_elems = Types.shape_size(List.to_tuple(rem_dims))

    batch_expr =
      if SymDim.static_eq?(slice_elems, 1),
        do: "_o",
        else: "_o // #{SymDim.to_mojo_int(slice_elems)}"

    rem_expr =
      if rem_axes == [],
        do: nil,
        else: "_o % #{SymDim.to_mojo_int(slice_elems)}"

    idx_lines =
      st.axes
      |> Enum.with_index()
      |> Enum.map(fn {ax, j} ->
        in_d = SymDim.to_mojo_int(Enum.at(in_dims, ax))
        in_s = SymDim.to_mojo_int(Enum.at(in_strides, ax))

        clamped =
          Ops.emit_clamped_index(
            "b_#{st.indices}[unsafe_offset=_batch * #{k} + #{j}]",
            st.indices_type,
            "max(0, #{in_d} - 1)"
          )

        "        var _gi_#{j} = #{clamped}\n        _src_flat += _gi_#{j} * #{in_s}"
      end)

    rem_lines =
      rem_axes
      |> Enum.with_index()
      |> Enum.map(fn {ax, r_pos} ->
        c = Ops.coord_expr("_rem", r_pos, rem_dims, rem_strides)
        in_s = Enum.at(in_strides, ax)

        if SymDim.static_eq?(in_s, 1),
          do: "        _src_flat += #{c}",
          else: "        _src_flat += (#{c}) * #{SymDim.to_mojo_int(in_s)}"
      end)

    ([
       "    # stage #{st.id}: gather axes=#{inspect(st.axes)}",
       "    for _o in range(#{SymDim.to_mojo_int(st.size)}):",
       "        var _batch = #{batch_expr}",
       if(rem_expr, do: "        var _rem = #{rem_expr}"),
       "        var _src_flat = 0"
     ] ++
       idx_lines ++
       rem_lines ++
       [
         "        b_#{st.out_node}[unsafe_offset=_o] = b_#{st.input}[unsafe_offset=_src_flat]"
       ])
    |> Enum.reject(&is_nil/1)
    |> Enum.join("\n")
  end

  defp emit_indexed_scatter(st) do
    out_dims = Tuple.to_list(st.out_shape)
    out_strides = Types.row_major_strides(st.out_shape)
    k = length(st.axes)
    n_updates = elem(st.indices_shape, 0)
    rem_axes = Enum.to_list(0..(length(out_dims) - 1)//1) -- st.axes
    rem_dims = Enum.map(rem_axes, &Enum.at(out_dims, &1))
    rem_strides = Types.row_major_strides(List.to_tuple(rem_dims))
    slice_elems = Types.shape_size(List.to_tuple(rem_dims))

    idx_lines =
      st.axes
      |> Enum.with_index()
      |> Enum.flat_map(fn {ax, j} ->
        out_d = SymDim.to_mojo_int(Enum.at(out_dims, ax))
        out_s = SymDim.to_mojo_int(Enum.at(out_strides, ax))

        {decl, oob_cond} =
          Ops.emit_scatter_index_guard(
            "b_#{st.indices}[unsafe_offset=_u * #{k} + #{j}]",
            st.indices_type,
            out_d,
            "_si_#{j}",
            "        "
          )

        [
          "        #{decl}",
          "        if #{oob_cond}:",
          "            _ok = False",
          "        else:",
          "            _base += _si_#{j} * #{out_s}"
        ]
      end)

    rem_terms =
      rem_axes
      |> Enum.with_index()
      |> Enum.map(fn {ax, r_pos} ->
        c = Ops.coord_expr("_r", r_pos, rem_dims, rem_strides)
        s = Enum.at(out_strides, ax)
        if SymDim.static_eq?(s, 1), do: c, else: "(#{c}) * #{SymDim.to_mojo_int(s)}"
      end)

    rem_off = if rem_terms == [], do: "0", else: Enum.join(rem_terms, " + ")

    upd_idx =
      if SymDim.static_eq?(slice_elems, 1),
        do: "_u",
        else: "_u * #{SymDim.to_mojo_int(slice_elems)} + _r"

    write_stmt =
      case st.op do
        :indexed_add ->
          if Types.fp8_type?(st.type) do
            sum_e =
              "(#{Types.to_compute("b_#{st.out_node}[unsafe_offset=_base + #{rem_off}]", st.type)} + #{Types.to_compute("b_#{st.updates}[unsafe_offset=#{upd_idx}]", st.type)})"

            "                b_#{st.out_node}[unsafe_offset=_base + #{rem_off}] = #{Types.from_compute(sum_e, st.type)}"
          else
            "                b_#{st.out_node}[unsafe_offset=_base + #{rem_off}] = b_#{st.out_node}[unsafe_offset=_base + #{rem_off}] + b_#{st.updates}[unsafe_offset=#{upd_idx}]"
          end

        :indexed_put ->
          "                b_#{st.out_node}[unsafe_offset=_base + #{rem_off}] = b_#{st.updates}[unsafe_offset=#{upd_idx}]"
      end

    ([
       "    # stage #{st.id}: #{st.op} axes=#{inspect(st.axes)}",
       "    for _i in range(#{SymDim.to_mojo_int(st.size)}):",
       "        b_#{st.out_node}[unsafe_offset=_i] = b_#{st.target}[unsafe_offset=_i]",
       "    for _u in range(#{SymDim.to_mojo_int(n_updates)}):",
       "        var _ok = True",
       "        var _base = 0"
     ] ++
       idx_lines ++
       [
         "        if _ok:",
         "            for _r in range(#{SymDim.to_mojo_int(slice_elems)}):",
         write_stmt
       ])
    |> Enum.join("\n")
  end

  defp emit_concatenate(st) do
    out_strides = Types.row_major_strides(st.out_shape)
    axis = st.axis

    {blocks, _offset} =
      Enum.map_reduce(st.inputs, 0, fn inp, axis_offset ->
        in_dims = Tuple.to_list(inp.shape)
        in_strides = Types.row_major_strides(inp.shape)
        in_size = Types.shape_size(inp.shape)
        axis_len = Enum.at(in_dims, axis)

        dst_terms =
          Enum.with_index(in_dims, fn _d, ax ->
            c = Ops.coord_expr("_i", ax, in_dims, in_strides)

            shifted =
              if ax == axis and not SymDim.static_eq?(axis_offset, 0),
                do: "(#{c} + #{SymDim.to_mojo_int(axis_offset)})",
                else: c

            os = Enum.at(out_strides, ax)

            if SymDim.static_eq?(os, 1),
              do: shifted,
              else: "(#{shifted}) * #{SymDim.to_mojo_int(os)}"
          end)

        dst_expr = if dst_terms == [], do: "0", else: Enum.join(dst_terms, " + ")
        val_expr = Types.cast_expr("b_#{inp.id}[unsafe_offset=_i]", inp.type, st.type)

        block =
          """
              for _i in range(#{SymDim.to_mojo_int(in_size)}):
                  b_#{st.out_node}[unsafe_offset=#{dst_expr}] = #{val_expr}
          """
          |> String.trim_trailing()

        {block, SymDim.add(axis_offset, axis_len)}
      end)

    "    # stage #{st.id}: concatenate axis=#{axis}\n" <> Enum.join(blocks, "\n")
  end

  ## Control Flow (:cond and :while)

  defp emit_cond(st, all_nodes, buf_map, v14?) do
    header = "    # stage #{st.id}: cond (#{length(st.clauses)} clause(s))"
    body = emit_cond_chain(st.clauses, st.else_sub, st.outputs, all_nodes, buf_map, v14?, 0)
    header <> "\n" <> body
  end

  defp emit_cond_chain([], else_sub, out_ids, all_nodes, buf_map, v14?, depth) do
    pad = String.duplicate("    ", depth)
    branch_code = emit_cpu_subgraph(else_sub, out_ids, all_nodes, buf_map, v14?)
    indent_block(branch_code, pad)
  end

  defp emit_cond_chain([clause | rest], else_sub, out_ids, all_nodes, buf_map, v14?, depth) do
    pad = String.duplicate("    ", depth)
    [pred_id] = clause.pred_sub.output_ids
    pred_node = Map.fetch!(all_nodes, pred_id)

    pred_expr =
      if Types.complex_type?(pred_node.type) do
        z = Types.format_literal(0.0, Types.complex_component_type(pred_node.type))
        "(b_#{pred_id}[unsafe_offset=0].re != #{z} or b_#{pred_id}[unsafe_offset=0].im != #{z})"
      else
        pred_ct = Types.compute_type(pred_node.type)
        pred_zero = Types.format_literal(0, pred_ct)
        pred_val = Types.to_compute("b_#{pred_id}[unsafe_offset=0]", pred_node.type)
        "#{pred_val} != #{pred_zero}"
      end

    pred_allocs = emit_cpu_local_allocs(clause.pred_sub.local_buffers)
    pred_stages = emit_cpu_stage_list(clause.pred_sub.stages, all_nodes, buf_map, v14?)
    pred_keepalives = emit_cpu_local_keepalives(clause.pred_sub.local_buffers)

    pred_code =
      [
        pred_allocs,
        pred_stages,
        "    var _cpred_#{pred_id} = #{pred_expr}",
        pred_keepalives
      ]
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")

    then_code = emit_cpu_subgraph(clause.branch_sub, out_ids, all_nodes, buf_map, v14?)
    else_code = emit_cond_chain(rest, else_sub, out_ids, all_nodes, buf_map, v14?, depth + 1)

    [
      indent_block(pred_code, pad),
      "#{pad}    if _cpred_#{pred_id}:",
      indent_block(then_code, pad <> "    "),
      "#{pad}    else:",
      else_code
    ]
    |> Enum.reject(&(&1 == ""))
    |> Enum.join("\n")
  end

  defp emit_while(st, all_nodes, buf_map, v14?) do
    [cond_out_id] = st.cond_sub.output_ids
    cond_node = Map.fetch!(all_nodes, cond_out_id)

    cond_break_expr =
      if Types.complex_type?(cond_node.type) do
        z = Types.format_literal(0.0, Types.complex_component_type(cond_node.type))

        "(b_#{cond_out_id}[unsafe_offset=0].re == #{z} and b_#{cond_out_id}[unsafe_offset=0].im == #{z})"
      else
        cond_ct = Types.compute_type(cond_node.type)
        cond_zero = Types.format_literal(0, cond_ct)
        cond_val = Types.to_compute("b_#{cond_out_id}[unsafe_offset=0]", cond_node.type)
        "#{cond_val} == #{cond_zero}"
      end

    all_bufs =
      (st.state_buffers ++ st.cond_sub.local_buffers ++ st.body_sub.local_buffers)
      |> Enum.uniq_by(& &1.node_id)

    allocs = emit_cpu_local_allocs(all_bufs)
    keepalives = emit_cpu_local_keepalives(all_bufs)

    init_copies =
      Enum.zip(st.init_ids, st.state_ids)
      |> Enum.map(fn {init_id, sid} ->
        node = Map.fetch!(all_nodes, sid)
        emit_cpu_buf_copy(init_id, sid, Types.shape_size(node.shape))
      end)
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")

    cond_stages = emit_cpu_stage_list(st.cond_sub.stages, all_nodes, buf_map, v14?)
    body_stages = emit_cpu_stage_list(st.body_sub.stages, all_nodes, buf_map, v14?)

    step_copies =
      Enum.zip(st.body_sub.output_ids, st.state_ids)
      |> Enum.map(fn {bout_id, sid} ->
        node = Map.fetch!(all_nodes, sid)
        emit_cpu_buf_copy(bout_id, sid, Types.shape_size(node.shape))
      end)
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")

    out_copies =
      Enum.zip(st.state_ids, st.outputs)
      |> Enum.map(fn {sid, oid} ->
        node = Map.fetch!(all_nodes, oid)
        emit_cpu_buf_copy(sid, oid, Types.shape_size(node.shape))
      end)
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")

    loop_body =
      [
        indent_block(cond_stages, "    "),
        "        if #{cond_break_expr}:",
        "            break",
        indent_block(body_stages, "    "),
        indent_block(step_copies, "    ")
      ]
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")

    [
      "    # stage #{st.id}: while (#{length(st.state_ids)} state tensor(s))",
      allocs,
      init_copies,
      "    while True:",
      loop_body,
      out_copies,
      keepalives
    ]
    |> Enum.reject(&(&1 == ""))
    |> Enum.join("\n")
  end

  defp emit_cpu_subgraph(sub, target_out_ids, all_nodes, buf_map, v14?) do
    allocs = emit_cpu_local_allocs(sub.local_buffers)
    stages = emit_cpu_stage_list(sub.stages, all_nodes, buf_map, v14?)

    copies =
      Enum.zip(sub.output_ids, target_out_ids)
      |> Enum.map(fn {src_id, dst_id} ->
        node = Map.fetch!(all_nodes, dst_id)
        emit_cpu_buf_copy(src_id, dst_id, Types.shape_size(node.shape))
      end)
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")

    keepalives = emit_cpu_local_keepalives(sub.local_buffers)

    [allocs, stages, copies, keepalives]
    |> Enum.reject(&(&1 == ""))
    |> Enum.join("\n")
    |> case do
      "" -> "    pass"
      code -> code
    end
  end

  defp emit_cpu_stage_list(stages, all_nodes, buf_map, v14?) do
    Enum.map_join(stages, "\n", &emit_stage(&1, all_nodes, buf_map, v14?))
  end

  defp emit_cpu_local_allocs(buffers) do
    Enum.map_join(buffers, "\n", fn tmp ->
      sc = Types.mojo_scalar(tmp.type)
      fill = Types.format_literal(0, tmp.type)
      cnt = SymDim.to_mojo_int(SymDim.max_one(tmp.size))

      """
          var _tmp_list_#{tmp.node_id} = List[#{sc}](length=#{cnt}, fill=#{fill})
          var b_#{tmp.node_id} = Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(_tmp_list_#{tmp.node_id}.unsafe_ptr()))
      """
      |> String.trim_trailing()
    end)
  end

  defp emit_cpu_local_keepalives(buffers) do
    Enum.map_join(buffers, "\n", fn tmp ->
      "    _ = _tmp_list_#{tmp.node_id}^"
    end)
  end

  defp emit_cpu_buf_copy(same_id, same_id, _size), do: ""

  defp emit_cpu_buf_copy(src_id, dst_id, size) do
    if SymDim.static_eq?(size, 0) do
      ""
    else
      """
          for _cp in range(#{SymDim.to_mojo_int(size)}):
              b_#{dst_id}[unsafe_offset=_cp] = b_#{src_id}[unsafe_offset=_cp]
      """
      |> String.trim_trailing()
    end
  end

  defp indent_block("", _prefix), do: ""

  defp indent_block(code, ""), do: code

  defp indent_block(code, prefix) do
    code
    |> String.split("\n")
    |> Enum.map_join("\n", fn
      "" -> ""
      line -> prefix <> line
    end)
  end

  defp term_for_coord(idx_var, ax, dims, strides, target_stride) do
    c = Ops.coord_expr(idx_var, ax, dims, strides)

    if SymDim.static_eq?(target_stride, 1),
      do: c,
      else: "(#{c}) * #{SymDim.to_mojo_int(target_stride)}"
  end

  defp emit_cpu_bf16_mmla_helper do
    """
    def _dfm_cpu_bf16_mmla_matmul[transpose_b: Bool](
        a: Pointer[BFloat16, MutAnyOrigin],
        b: Pointer[BFloat16, MutAnyOrigin],
        c: Pointer[BFloat16, MutAnyOrigin],
        m: Int,
        n: Int,
        k: Int,
    ) raises:
        comptime if CompilationTarget.has_neon() and not CompilationTarget.is_macos():
            comptime if CompilationTarget._has_feature["bf16"]():
                if m <= 0 or n <= 0 or k <= 0:
                    return
                var k_pad = (k + 3) & ~3
                var k_steps = k_pad >> 2
                var n_blocks = (n + 7) >> 3
                var m_blocks = (m + 3) >> 2
                var nw = max(1, num_physical_cores())

                var bp_raw = alloc(Layout[BFloat16](count=n_blocks * k_steps * 32)).unsafe_leak()
                var bp = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=Int(bp_raw))
                var ap_raw = alloc(Layout[BFloat16](count=m_blocks * k_steps * 16)).unsafe_leak()
                var ap = Pointer[BFloat16, MutAnyOrigin](unsafe_from_address=Int(ap_raw))

                var total_pack = n_blocks + m_blocks
                var cur_raw = alloc(Layout[Atomic[Int64]](count=2)).unsafe_leak()
                cur_raw.unsafe_write(Atomic[Int64](0))
                (cur_raw + 1).unsafe_write(Atomic[Int64](0))
                var p_pack = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(cur_raw))
                var p_gemm = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(cur_raw + 1))

                def _pack_ws(_w: Int) {imm}:
                    while True:
                        var idx = Int(p_pack[].fetch_add(1))
                        if idx >= total_pack:
                            break
                        if idx < n_blocks:
                            var nb = idx
                            var n0 = nb * 8
                            var dst_block = nb * k_steps * 32
                            for ks in range(k_steps):
                                var k0 = ks * 4
                                var dst = dst_block + ks * 32
                                comptime if transpose_b:
                                    for p in range(4):
                                        var c0 = n0 + p * 2
                                        var c1 = c0 + 1
                                        var d = dst + p * 8
                                        if c1 < n and k0 + 3 < k:
                                            bp.unsafe_store[width=4](d, b.unsafe_load[width=4](c0 * k + k0))
                                            bp.unsafe_store[width=4](d + 4, b.unsafe_load[width=4](c1 * k + k0))
                                        else:
                                            for t in range(4):
                                                var kk = k0 + t
                                                bp[unsafe_offset=d + t] = b[unsafe_offset=c0 * k + kk] if (c0 < n and kk < k) else BFloat16(0.0)
                                                bp[unsafe_offset=d + 4 + t] = b[unsafe_offset=c1 * k + kk] if (c1 < n and kk < k) else BFloat16(0.0)
                                else:
                                    if n0 + 7 < n and k0 + 3 < k:
                                        var r0 = b.unsafe_load[width=8]((k0 + 0) * n + n0)
                                        var r1 = b.unsafe_load[width=8]((k0 + 1) * n + n0)
                                        var r2 = b.unsafe_load[width=8]((k0 + 2) * n + n0)
                                        var r3 = b.unsafe_load[width=8]((k0 + 3) * n + n0)
                                        for p in range(4):
                                            var d = dst + p * 8
                                            var j0 = p * 2
                                            var j1 = j0 + 1
                                            bp.unsafe_store[width=8](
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
                                                var row = kk * n
                                                bp[unsafe_offset=d + t] = b[unsafe_offset=row + c0] if (c0 < n and kk < k) else BFloat16(0.0)
                                                bp[unsafe_offset=d + 4 + t] = b[unsafe_offset=row + c1] if (c1 < n and kk < k) else BFloat16(0.0)
                        else:
                            var mb = idx - n_blocks
                            var r0 = mb * 4
                            var dst_block = mb * k_steps * 16
                            for ks in range(k_steps):
                                var k0 = ks * 4
                                var d = dst_block + ks * 16
                                if r0 + 3 < m and k0 + 3 < k:
                                    ap.unsafe_store[width=4](d, a.unsafe_load[width=4](r0 * k + k0))
                                    ap.unsafe_store[width=4](d + 4, a.unsafe_load[width=4]((r0 + 1) * k + k0))
                                    ap.unsafe_store[width=4](d + 8, a.unsafe_load[width=4]((r0 + 2) * k + k0))
                                    ap.unsafe_store[width=4](d + 12, a.unsafe_load[width=4]((r0 + 3) * k + k0))
                                else:
                                    for rr in range(4):
                                        var r = r0 + rr
                                        for t in range(4):
                                            var kk = k0 + t
                                            ap[unsafe_offset=d + rr * 4 + t] = a[unsafe_offset=r * k + kk] if (r < m and kk < k) else BFloat16(0.0)

                parallelize(_pack_ws, min(nw, total_pack))

                var m_tiles = (m_blocks + 1) >> 1
                var n_tiles = (n_blocks + 3) >> 2
                var total_tiles = m_tiles * n_tiles

                def _gemm_ws(_w: Int) {imm}:
                    while True:
                        var tid = Int(p_gemm[].fetch_add(1))
                        if tid >= total_tiles:
                            break
                        var mt = tid // n_tiles
                        var nt = tid % n_tiles
                        var mb_s = mt * 2
                        var mb_e = min(m_blocks, mb_s + 2)
                        var nb_s = nt * 4
                        var nb_e = min(n_blocks, nb_s + 4)

                        for mb in range(mb_s, mb_e):
                            var a_base = mb * k_steps * 16
                            var r0 = mb * 4
                            for nb in range(nb_s, nb_e):
                                var b_base = nb * k_steps * 32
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
                                for _ in range(k_steps):
                                    var a0 = ap.unsafe_load[width=8](ao)
                                    var a1 = ap.unsafe_load[width=8](ao + 8)
                                    var b0 = bp.unsafe_load[width=8](bo)
                                    var b1 = bp.unsafe_load[width=8](bo + 8)
                                    var b2 = bp.unsafe_load[width=8](bo + 16)
                                    var b3 = bp.unsafe_load[width=8](bo + 24)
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

                                if r0 + 3 < m and c0 + 7 < n:
                                    var row0 = r0 * n + c0
                                    c.unsafe_store[width=8](row0, SIMD[DType.float32, 8](c00[0], c00[1], c01[0], c01[1], c02[0], c02[1], c03[0], c03[1]).cast[DType.bfloat16]())
                                    c.unsafe_store[width=8](row0 + n, SIMD[DType.float32, 8](c00[2], c00[3], c01[2], c01[3], c02[2], c02[3], c03[2], c03[3]).cast[DType.bfloat16]())
                                    c.unsafe_store[width=8](row0 + 2 * n, SIMD[DType.float32, 8](c10[0], c10[1], c11[0], c11[1], c12[0], c12[1], c13[0], c13[1]).cast[DType.bfloat16]())
                                    c.unsafe_store[width=8](row0 + 3 * n, SIMD[DType.float32, 8](c10[2], c10[3], c11[2], c11[3], c12[2], c12[3], c13[2], c13[3]).cast[DType.bfloat16]())
                                else:
                                    for rr in range(4):
                                        var r = r0 + rr
                                        if r < m:
                                            var top = rr < 2
                                            var lo_idx = (rr & 1) * 2
                                            var v0 = c00 if top else c10
                                            var v1 = c01 if top else c11
                                            var v2 = c02 if top else c12
                                            var v3 = c03 if top else c13
                                            var rbase = r * n + c0
                                            if c0 + 0 < n: c[unsafe_offset=rbase + 0] = BFloat16(v0[lo_idx])
                                            if c0 + 1 < n: c[unsafe_offset=rbase + 1] = BFloat16(v0[lo_idx + 1])
                                            if c0 + 2 < n: c[unsafe_offset=rbase + 2] = BFloat16(v1[lo_idx])
                                            if c0 + 3 < n: c[unsafe_offset=rbase + 3] = BFloat16(v1[lo_idx + 1])
                                            if c0 + 4 < n: c[unsafe_offset=rbase + 4] = BFloat16(v2[lo_idx])
                                            if c0 + 5 < n: c[unsafe_offset=rbase + 5] = BFloat16(v2[lo_idx + 1])
                                            if c0 + 6 < n: c[unsafe_offset=rbase + 6] = BFloat16(v3[lo_idx])
                                            if c0 + 7 < n: c[unsafe_offset=rbase + 7] = BFloat16(v3[lo_idx + 1])

                parallelize(_gemm_ws, min(nw, total_tiles))
                cur_raw.unsafe_free()
                bp_raw.unsafe_free()
                ap_raw.unsafe_free()
            else:
                raise Error("_dfm_cpu_bf16_mmla_matmul requires ARM64 bf16 feature")
        else:
            raise Error("_dfm_cpu_bf16_mmla_matmul requires non-macOS ARM64 NEON target")
    """
    |> String.trim_trailing()
  end

  ## Group-Wise W4A16 / W8A16 Quantization Helpers & Stages

  defp emit_cpu_quant_helpers(graph) do
    stages = Graph.all_stages(graph)
    uses_q? = Enum.any?(stages, &match?({:quant_quantize, _}, &1))
    uses_dq? = Enum.any?(stages, &match?({:quant_dequantize, _}, &1))
    uses_qmm? = Enum.any?(stages, &match?({:quant_matmul, _}, &1))

    [
      if(uses_q?, do: emit_cpu_quant_quantize_helper()),
      if(uses_dq?, do: emit_cpu_quant_dequantize_helper()),
      if(uses_qmm?, do: emit_cpu_quant_matmul_helper())
    ]
    |> Enum.reject(&is_nil/1)
    |> Enum.join("\n\n")
  end

  defp emit_cpu_quant_quantize_helper do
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
    ):
        comptime PACK_FACTOR = 32 // BITS
        comptime Q_MAX = (1 << BITS) - 1
        comptime HALF = 1 << (BITS - 1)
        comptime Q_POS_MAX = HALF - 1
        var num_groups = k // GROUP_SIZE
        var k_words = k // PACK_FACTOR
        var words_per_group = GROUP_SIZE // PACK_FACTOR

        def _do_rows(rs: Int, re: Int) {imm}:
            for r in range(rs, re):
                var row_w_base = r * k
                var row_g_base = r * num_groups
                var row_p_base = r * k_words
                for g in range(num_groups):
                    var g_start = row_w_base + g * GROUP_SIZE
                    var g_off = row_g_base + g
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

                    var p_base = row_p_base + g * words_per_group
                    for w_i in range(words_per_group):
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

        if rows >= 32:
            var chunks = min(16, max(1, rows // 8))
            var csize = (rows + chunks - 1) // chunks
            def _worker(t: Int) {imm}:
                var rs = t * csize
                var re = min(rows, rs + csize)
                if rs < re:
                    _do_rows(rs, re)
            parallelize(_worker, chunks)
        else:
            _do_rows(0, rows)
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_quant_dequantize_helper do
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
    ):
        comptime HALF = Float32(1 << (BITS - 1))
        var num_groups = k // GROUP_SIZE
        var wb_ptr = packed_ptr.unsafe_bitcast[UInt8]()

        def _do_rows(rs: Int, re: Int) {imm}:
            for r in range(rs, re):
                var row_g_base = r * num_groups
                var row_d_base = r * k
                comptime if BITS == 4:
                    var row_b_base = r * (k >> 1)
                    for g in range(num_groups):
                        var g_off = row_g_base + g
                        var sc = Float32(s_ptr[unsafe_offset=g_off])
                        var bi = Float32(b_ptr[unsafe_offset=g_off]) if HAS_BIAS else Float32(0.0)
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
                            dst_ptr.unsafe_store[width=16](row_d_base + g_k + i, lo_t.interleave(hi_t))
                            i += 16
                else:
                    var row_b_base = r * k
                    for g in range(num_groups):
                        var g_off = row_g_base + g
                        var sc = Float32(s_ptr[unsafe_offset=g_off])
                        var bi = Float32(b_ptr[unsafe_offset=g_off]) if HAS_BIAS else Float32(0.0)
                        var g_k = g * GROUP_SIZE
                        var i = 0
                        while i < GROUP_SIZE:
                            var qf = wb_ptr.unsafe_load[width=8](row_b_base + g_k + i).cast[DType.float32]()
                            var out_t: SIMD[T, 8]
                            comptime if HAS_BIAS:
                                out_t = (qf * sc + bi).cast[T]()
                            else:
                                out_t = ((qf - HALF) * sc).cast[T]()
                            dst_ptr.unsafe_store[width=8](row_d_base + g_k + i, out_t)
                            i += 8

        if rows >= 32:
            var chunks = min(16, max(1, rows // 8))
            var csize = (rows + chunks - 1) // chunks
            def _worker(t: Int) {imm}:
                var rs = t * csize
                var re = min(rows, rs + csize)
                if rs < re:
                    _do_rows(rs, re)
            parallelize(_worker, chunks)
        else:
            _do_rows(0, rows)
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_quant_matmul_helper do
    """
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
    ):
        if m_total <= 0 or n_out <= 0:
            return
        if k_in <= 0:
            for idx in range(m_total * n_out):
                comptime if HAS_RES:
                    out_ptr[unsafe_offset=idx] = res_ptr[unsafe_offset=idx]
                else:
                    out_ptr[unsafe_offset=idx] = Scalar[OT](0)
            return
        comptime HALF = Float32(1 << (BITS - 1))
        comptime MASK0F = SIMD[DType.uint8, 8](0x0F)
        comptime SH4 = SIMD[DType.uint8, 8](4)
        var num_groups = k_in // GROUP_SIZE
        var wb_ptr = packed_ptr.unsafe_bitcast[UInt8]()
        var nw = max(1, num_physical_cores())

        # Decode / small-batch / N-tail path: 4-row N-tiled SIMD vector accumulators
        def _do_n_rows(ns: Int, ne: Int) {imm}:
            var n = ns
            while n + 4 <= ne:
                var g0 = n * num_groups
                var g1 = (n + 1) * num_groups
                var g2 = (n + 2) * num_groups
                var g3 = (n + 3) * num_groups
                comptime if BITS == 4:
                    var wb0 = n * (k_in >> 1)
                    var wb1 = (n + 1) * (k_in >> 1)
                    var wb2 = (n + 2) * (k_in >> 1)
                    var wb3 = (n + 3) * (k_in >> 1)
                    for m in range(m_total):
                        var x_base = m * k_in
                        var acc0 = Float32(0.0)
                        var acc1 = Float32(0.0)
                        var acc2 = Float32(0.0)
                        var acc3 = Float32(0.0)
                        for g in range(num_groups):
                            var g_k = g * GROUP_SIZE
                            var xsum_v = SIMD[DType.float32, 8](0.0)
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
                                var v0 = x_ptr.unsafe_load[width=8](x_base + g_k + i).cast[DType.float32]()
                                var v1 = x_ptr.unsafe_load[width=8](x_base + g_k + i + 8).cast[DType.float32]()
                                xsum_v += v0 + v1
                                var dd0 = v0.deinterleave()
                                var dd1 = v1.deinterleave()
                                var xe = dd0[0].join(dd1[0])
                                var xo = dd0[1].join(dd1[1])
                                var boff = (g_k + i) >> 1
                                var b0 = wb_ptr.unsafe_load[width=8](wb0 + boff)
                                d0e += xe * (b0 & MASK0F).cast[DType.float32]()
                                d0o += xo * (b0 >> SH4).cast[DType.float32]()
                                var b1 = wb_ptr.unsafe_load[width=8](wb1 + boff)
                                d1e += xe * (b1 & MASK0F).cast[DType.float32]()
                                d1o += xo * (b1 >> SH4).cast[DType.float32]()
                                var b2 = wb_ptr.unsafe_load[width=8](wb2 + boff)
                                d2e += xe * (b2 & MASK0F).cast[DType.float32]()
                                d2o += xo * (b2 >> SH4).cast[DType.float32]()
                                var b3 = wb_ptr.unsafe_load[width=8](wb3 + boff)
                                d3e += xe * (b3 & MASK0F).cast[DType.float32]()
                                d3o += xo * (b3 >> SH4).cast[DType.float32]()
                                i += 16
                            var x_sum = xsum_v.reduce_add()
                            var q0 = (d0e + d0o).reduce_add()
                            var q1 = (d1e + d1o).reduce_add()
                            var q2 = (d2e + d2o).reduce_add()
                            var q3 = (d3e + d3o).reduce_add()
                            var sc0 = Float32(s_ptr[unsafe_offset=g0 + g])
                            var sc1 = Float32(s_ptr[unsafe_offset=g1 + g])
                            var sc2 = Float32(s_ptr[unsafe_offset=g2 + g])
                            var sc3 = Float32(s_ptr[unsafe_offset=g3 + g])
                            comptime if HAS_BIAS:
                                acc0 += sc0 * q0 + Float32(b_ptr[unsafe_offset=g0 + g]) * x_sum
                                acc1 += sc1 * q1 + Float32(b_ptr[unsafe_offset=g1 + g]) * x_sum
                                acc2 += sc2 * q2 + Float32(b_ptr[unsafe_offset=g2 + g]) * x_sum
                                acc3 += sc3 * q3 + Float32(b_ptr[unsafe_offset=g3 + g]) * x_sum
                            else:
                                var hx = HALF * x_sum
                                acc0 += sc0 * (q0 - hx)
                                acc1 += sc1 * (q1 - hx)
                                acc2 += sc2 * (q2 - hx)
                                acc3 += sc3 * (q3 - hx)
                        var ob = m * n_out + n
                        comptime if HAS_RES:
                            out_ptr[unsafe_offset=ob + 0] = Scalar[OT](acc0 + Float32(res_ptr[unsafe_offset=ob + 0]))
                            out_ptr[unsafe_offset=ob + 1] = Scalar[OT](acc1 + Float32(res_ptr[unsafe_offset=ob + 1]))
                            out_ptr[unsafe_offset=ob + 2] = Scalar[OT](acc2 + Float32(res_ptr[unsafe_offset=ob + 2]))
                            out_ptr[unsafe_offset=ob + 3] = Scalar[OT](acc3 + Float32(res_ptr[unsafe_offset=ob + 3]))
                        else:
                            out_ptr[unsafe_offset=ob + 0] = Scalar[OT](acc0)
                            out_ptr[unsafe_offset=ob + 1] = Scalar[OT](acc1)
                            out_ptr[unsafe_offset=ob + 2] = Scalar[OT](acc2)
                            out_ptr[unsafe_offset=ob + 3] = Scalar[OT](acc3)
                else:
                    var wb0 = n * k_in
                    var wb1 = (n + 1) * k_in
                    var wb2 = (n + 2) * k_in
                    var wb3 = (n + 3) * k_in
                    for m in range(m_total):
                        var x_base = m * k_in
                        var acc0 = Float32(0.0)
                        var acc1 = Float32(0.0)
                        var acc2 = Float32(0.0)
                        var acc3 = Float32(0.0)
                        for g in range(num_groups):
                            var g_k = g * GROUP_SIZE
                            var xsum_v = SIMD[DType.float32, 8](0.0)
                            var d0v = SIMD[DType.float32, 8](0.0)
                            var d1v = SIMD[DType.float32, 8](0.0)
                            var d2v = SIMD[DType.float32, 8](0.0)
                            var d3v = SIMD[DType.float32, 8](0.0)
                            var i = 0
                            while i < GROUP_SIZE:
                                var xv = x_ptr.unsafe_load[width=8](x_base + g_k + i).cast[DType.float32]()
                                xsum_v += xv
                                d0v += xv * wb_ptr.unsafe_load[width=8](wb0 + g_k + i).cast[DType.float32]()
                                d1v += xv * wb_ptr.unsafe_load[width=8](wb1 + g_k + i).cast[DType.float32]()
                                d2v += xv * wb_ptr.unsafe_load[width=8](wb2 + g_k + i).cast[DType.float32]()
                                d3v += xv * wb_ptr.unsafe_load[width=8](wb3 + g_k + i).cast[DType.float32]()
                                i += 8
                            var x_sum = xsum_v.reduce_add()
                            var sc0 = Float32(s_ptr[unsafe_offset=g0 + g])
                            var sc1 = Float32(s_ptr[unsafe_offset=g1 + g])
                            var sc2 = Float32(s_ptr[unsafe_offset=g2 + g])
                            var sc3 = Float32(s_ptr[unsafe_offset=g3 + g])
                            comptime if HAS_BIAS:
                                acc0 += sc0 * d0v.reduce_add() + Float32(b_ptr[unsafe_offset=g0 + g]) * x_sum
                                acc1 += sc1 * d1v.reduce_add() + Float32(b_ptr[unsafe_offset=g1 + g]) * x_sum
                                acc2 += sc2 * d2v.reduce_add() + Float32(b_ptr[unsafe_offset=g2 + g]) * x_sum
                                acc3 += sc3 * d3v.reduce_add() + Float32(b_ptr[unsafe_offset=g3 + g]) * x_sum
                            else:
                                var hx = HALF * x_sum
                                acc0 += sc0 * (d0v.reduce_add() - hx)
                                acc1 += sc1 * (d1v.reduce_add() - hx)
                                acc2 += sc2 * (d2v.reduce_add() - hx)
                                acc3 += sc3 * (d3v.reduce_add() - hx)
                        var ob = m * n_out + n
                        comptime if HAS_RES:
                            out_ptr[unsafe_offset=ob + 0] = Scalar[OT](acc0 + Float32(res_ptr[unsafe_offset=ob + 0]))
                            out_ptr[unsafe_offset=ob + 1] = Scalar[OT](acc1 + Float32(res_ptr[unsafe_offset=ob + 1]))
                            out_ptr[unsafe_offset=ob + 2] = Scalar[OT](acc2 + Float32(res_ptr[unsafe_offset=ob + 2]))
                            out_ptr[unsafe_offset=ob + 3] = Scalar[OT](acc3 + Float32(res_ptr[unsafe_offset=ob + 3]))
                        else:
                            out_ptr[unsafe_offset=ob + 0] = Scalar[OT](acc0)
                            out_ptr[unsafe_offset=ob + 1] = Scalar[OT](acc1)
                            out_ptr[unsafe_offset=ob + 2] = Scalar[OT](acc2)
                            out_ptr[unsafe_offset=ob + 3] = Scalar[OT](acc3)
                n += 4

            while n < ne:
                var w_g_base = n * num_groups
                comptime if BITS == 4:
                    var w_b_base = n * (k_in >> 1)
                    for m in range(m_total):
                        var x_base = m * k_in
                        var acc = Float32(0.0)
                        for g in range(num_groups):
                            var g_off = w_g_base + g
                            var sc = Float32(s_ptr[unsafe_offset=g_off])
                            var bi = Float32(b_ptr[unsafe_offset=g_off]) if HAS_BIAS else Float32(0.0)
                            var g_k = g * GROUP_SIZE
                            var xsum_v = SIMD[DType.float32, 8](0.0)
                            var de = SIMD[DType.float32, 8](0.0)
                            var do_ = SIMD[DType.float32, 8](0.0)
                            var i = 0
                            while i < GROUP_SIZE:
                                var v0 = x_ptr.unsafe_load[width=8](x_base + g_k + i).cast[DType.float32]()
                                var v1 = x_ptr.unsafe_load[width=8](x_base + g_k + i + 8).cast[DType.float32]()
                                xsum_v += v0 + v1
                                var dd0 = v0.deinterleave()
                                var dd1 = v1.deinterleave()
                                var xe = dd0[0].join(dd1[0])
                                var xo = dd0[1].join(dd1[1])
                                var bw = wb_ptr.unsafe_load[width=8](w_b_base + ((g_k + i) >> 1))
                                de += xe * (bw & MASK0F).cast[DType.float32]()
                                do_ += xo * (bw >> SH4).cast[DType.float32]()
                                i += 16
                            var dot_q = (de + do_).reduce_add()
                            var x_sum = xsum_v.reduce_add()
                            comptime if HAS_BIAS:
                                acc += sc * dot_q + bi * x_sum
                            else:
                                acc += sc * (dot_q - HALF * x_sum)
                        var ob = m * n_out + n
                        comptime if HAS_RES:
                            out_ptr[unsafe_offset=ob] = Scalar[OT](acc + Float32(res_ptr[unsafe_offset=ob]))
                        else:
                            out_ptr[unsafe_offset=ob] = Scalar[OT](acc)
                else:
                    var w_b_base = n * k_in
                    for m in range(m_total):
                        var x_base = m * k_in
                        var acc = Float32(0.0)
                        for g in range(num_groups):
                            var g_off = w_g_base + g
                            var sc = Float32(s_ptr[unsafe_offset=g_off])
                            var bi = Float32(b_ptr[unsafe_offset=g_off]) if HAS_BIAS else Float32(0.0)
                            var g_k = g * GROUP_SIZE
                            var xsum_v = SIMD[DType.float32, 8](0.0)
                            var dv = SIMD[DType.float32, 8](0.0)
                            var i = 0
                            while i < GROUP_SIZE:
                                var xv = x_ptr.unsafe_load[width=8](x_base + g_k + i).cast[DType.float32]()
                                xsum_v += xv
                                dv += xv * wb_ptr.unsafe_load[width=8](w_b_base + g_k + i).cast[DType.float32]()
                                i += 8
                            var dot_q = dv.reduce_add()
                            var x_sum = xsum_v.reduce_add()
                            comptime if HAS_BIAS:
                                acc += sc * dot_q + bi * x_sum
                            else:
                                acc += sc * (dot_q - HALF * x_sum)
                        var ob = m * n_out + n
                        comptime if HAS_RES:
                            out_ptr[unsafe_offset=ob] = Scalar[OT](acc + Float32(res_ptr[unsafe_offset=ob]))
                        else:
                            out_ptr[unsafe_offset=ob] = Scalar[OT](acc)
                n += 1

        # Prefill / batched fast path (M >= 4, N >= 4): L1 group dequantize + 4x4 FMA + work-stealing
        if m_total >= 4 and n_out >= 4:
            var n_panels = n_out >> 2
            var n_full = n_panels << 2
            var m_blk = min(m_total, 256)
            var cur_raw = alloc(Layout[Atomic[Int64]](count=1)).unsafe_leak()
            var cur = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(cur_raw))

            var x_need_alloc = XT != DType.float32
            var x_raw = alloc(Layout[Float32](count=m_blk * k_in if x_need_alloc else 1)).unsafe_leak()
            var p_step = 2 if n_panels >= nw * 4 else 1

            var m_base = 0
            while m_base < m_total:
                var m_cur = min(m_blk, m_total - m_base)
                var x_f32: Pointer[Float32, MutAnyOrigin]
                var x_row_off = 0
                comptime if XT == DType.float32:
                    x_f32 = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(x_ptr))
                    x_row_off = m_base
                else:
                    x_f32 = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(x_raw))
                    var src_off = m_base * k_in
                    var total_x = m_cur * k_in
                    var xi = 0
                    while xi + 8 <= total_x:
                        x_f32.unsafe_store[width=8](xi, x_ptr.unsafe_load[width=8](src_off + xi).cast[DType.float32]())
                        xi += 8
                    while xi < total_x:
                        x_f32[unsafe_offset=xi] = Float32(x_ptr[unsafe_offset=src_off + xi])
                        xi += 1

                cur_raw.unsafe_write(Atomic[Int64](0))

                def _prefill_ws(_w: Int) {imm}:
                    var wtmp_raw = alloc(Layout[Float32](count=4 * GROUP_SIZE)).unsafe_leak()
                    var wtmp = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(wtmp_raw))
                    var acc_raw = alloc(Layout[Float32](count=m_cur * 4)).unsafe_leak()
                    var acc = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(acc_raw))
                    while True:
                        var ps = Int(cur[].fetch_add(Int64(p_step)))
                        if ps >= n_panels:
                            break
                        var pe = min(n_panels, ps + p_step)
                        for np in range(ps, pe):
                            var n = np << 2
                            var g0 = n * num_groups
                            var g1 = (n + 1) * num_groups
                            var g2 = (n + 2) * num_groups
                            var g3 = (n + 3) * num_groups
                            var wb_stride = (k_in >> 1) if BITS == 4 else k_in
                            var wb0 = n * wb_stride
                            var wb1 = (n + 1) * wb_stride
                            var wb2 = (n + 2) * wb_stride
                            var wb3 = (n + 3) * wb_stride

                            for idx in range(m_cur * 4):
                                acc[unsafe_offset=idx] = Float32(0.0)

                            for g in range(num_groups):
                                var g_k = g * GROUP_SIZE
                                var sc0 = Float32(s_ptr[unsafe_offset=g0 + g])
                                var sc1 = Float32(s_ptr[unsafe_offset=g1 + g])
                                var sc2 = Float32(s_ptr[unsafe_offset=g2 + g])
                                var sc3 = Float32(s_ptr[unsafe_offset=g3 + g])
                                var bi0 = Float32(b_ptr[unsafe_offset=g0 + g]) if HAS_BIAS else Float32(0.0)
                                var bi1 = Float32(b_ptr[unsafe_offset=g1 + g]) if HAS_BIAS else Float32(0.0)
                                var bi2 = Float32(b_ptr[unsafe_offset=g2 + g]) if HAS_BIAS else Float32(0.0)
                                var bi3 = Float32(b_ptr[unsafe_offset=g3 + g]) if HAS_BIAS else Float32(0.0)

                                comptime if BITS == 4:
                                    var i = 0
                                    while i < GROUP_SIZE:
                                        var boff = (g_k + i) >> 1
                                        var b0 = wb_ptr.unsafe_load[width=8](wb0 + boff)
                                        var b1 = wb_ptr.unsafe_load[width=8](wb1 + boff)
                                        var b2 = wb_ptr.unsafe_load[width=8](wb2 + boff)
                                        var b3 = wb_ptr.unsafe_load[width=8](wb3 + boff)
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
                                        var q0 = wb_ptr.unsafe_load[width=8](wb0 + g_k + i).cast[DType.float32]()
                                        var q1 = wb_ptr.unsafe_load[width=8](wb1 + g_k + i).cast[DType.float32]()
                                        var q2 = wb_ptr.unsafe_load[width=8](wb2 + g_k + i).cast[DType.float32]()
                                        var q3 = wb_ptr.unsafe_load[width=8](wb3 + g_k + i).cast[DType.float32]()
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

                                var m = 0
                                while m + 4 <= m_cur:
                                    var a00 = SIMD[DType.float32, 4](0.0)
                                    var a01 = SIMD[DType.float32, 4](0.0)
                                    var a02 = SIMD[DType.float32, 4](0.0)
                                    var a03 = SIMD[DType.float32, 4](0.0)
                                    var a10 = SIMD[DType.float32, 4](0.0)
                                    var a11 = SIMD[DType.float32, 4](0.0)
                                    var a12 = SIMD[DType.float32, 4](0.0)
                                    var a13 = SIMD[DType.float32, 4](0.0)
                                    var a20 = SIMD[DType.float32, 4](0.0)
                                    var a21 = SIMD[DType.float32, 4](0.0)
                                    var a22 = SIMD[DType.float32, 4](0.0)
                                    var a23 = SIMD[DType.float32, 4](0.0)
                                    var a30 = SIMD[DType.float32, 4](0.0)
                                    var a31 = SIMD[DType.float32, 4](0.0)
                                    var a32 = SIMD[DType.float32, 4](0.0)
                                    var a33 = SIMD[DType.float32, 4](0.0)
                                    var xb0 = (x_row_off + m + 0) * k_in + g_k
                                    var xb1 = (x_row_off + m + 1) * k_in + g_k
                                    var xb2 = (x_row_off + m + 2) * k_in + g_k
                                    var xb3 = (x_row_off + m + 3) * k_in + g_k
                                    var kk = 0
                                    while kk < GROUP_SIZE:
                                        var w0 = wtmp.unsafe_load[width=4](0 * GROUP_SIZE + kk)
                                        var w1 = wtmp.unsafe_load[width=4](1 * GROUP_SIZE + kk)
                                        var w2 = wtmp.unsafe_load[width=4](2 * GROUP_SIZE + kk)
                                        var w3 = wtmp.unsafe_load[width=4](3 * GROUP_SIZE + kk)
                                        var x0 = x_f32.unsafe_load[width=4](xb0 + kk)
                                        var x1 = x_f32.unsafe_load[width=4](xb1 + kk)
                                        var x2 = x_f32.unsafe_load[width=4](xb2 + kk)
                                        var x3 = x_f32.unsafe_load[width=4](xb3 + kk)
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
                                        kk += 4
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
                                while m < m_cur:
                                    var a0 = SIMD[DType.float32, 4](0.0)
                                    var a1 = SIMD[DType.float32, 4](0.0)
                                    var a2 = SIMD[DType.float32, 4](0.0)
                                    var a3 = SIMD[DType.float32, 4](0.0)
                                    var xb = (x_row_off + m) * k_in + g_k
                                    var kk = 0
                                    while kk < GROUP_SIZE:
                                        var xv = x_f32.unsafe_load[width=4](xb + kk)
                                        a0 += xv * wtmp.unsafe_load[width=4](0 * GROUP_SIZE + kk)
                                        a1 += xv * wtmp.unsafe_load[width=4](1 * GROUP_SIZE + kk)
                                        a2 += xv * wtmp.unsafe_load[width=4](2 * GROUP_SIZE + kk)
                                        a3 += xv * wtmp.unsafe_load[width=4](3 * GROUP_SIZE + kk)
                                        kk += 4
                                    acc[unsafe_offset=m * 4 + 0] += a0.reduce_add()
                                    acc[unsafe_offset=m * 4 + 1] += a1.reduce_add()
                                    acc[unsafe_offset=m * 4 + 2] += a2.reduce_add()
                                    acc[unsafe_offset=m * 4 + 3] += a3.reduce_add()
                                    m += 1

                            for m in range(m_cur):
                                var ob = (m_base + m) * n_out + n
                                comptime if HAS_RES:
                                    out_ptr.unsafe_store[width=4](ob, (acc.unsafe_load[width=4](m * 4) + res_ptr.unsafe_load[width=4](ob).cast[DType.float32]()).cast[OT]())
                                else:
                                    out_ptr.unsafe_store[width=4](ob, acc.unsafe_load[width=4](m * 4).cast[OT]())
                    acc_raw.unsafe_free()
                    wtmp_raw.unsafe_free()

                parallelize(_prefill_ws, min(nw, max(1, (n_panels + p_step - 1) // p_step)))
                m_base += m_cur

            x_raw.unsafe_free()
            cur_raw.unsafe_free()

            if n_full < n_out:
                _do_n_rows(n_full, n_out)
            return

        if n_out >= 16:
            var chunk_rows = max(8, (((n_out // (nw * 8)) + 3) // 4) * 4)
            var cur_raw = alloc(Layout[Atomic[Int64]](count=1)).unsafe_leak()
            cur_raw.unsafe_write(Atomic[Int64](0))
            var cur = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(cur_raw))
            def _worker(_t: Int) {imm}:
                while True:
                    var ns = Int(cur[].fetch_add(Int64(chunk_rows)))
                    if ns >= n_out:
                        break
                    _do_n_rows(ns, min(n_out, ns + chunk_rows))
            parallelize(_worker, min(nw, max(1, (n_out + chunk_rows - 1) // chunk_rows)))
            cur_raw.unsafe_free()
        else:
            _do_n_rows(0, n_out)
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_quant_quantize(st) do
    dt = Types.mojo_dtype(st.type)
    has_bias = if st.mode == :affine, do: "True", else: "False"
    b_buf = if st.biases_node, do: "b_#{st.biases_node}", else: "b_#{st.scales_node}"
    rows_e = SymDim.to_mojo_int(st.rows)
    k_e = SymDim.to_mojo_int(st.k)

    """
        # stage #{st.id}: quant_quantize W#{st.bits} g#{st.group_size} #{st.mode}
        _dfm_cpu_quant_quantize[#{dt}, #{st.bits}, #{st.group_size}, #{has_bias}](b_#{st.input}, b_#{st.packed_node}, b_#{st.scales_node}, #{b_buf}, #{rows_e}, #{k_e})
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_quant_dequantize(st) do
    dt = Types.mojo_dtype(st.type)
    has_bias = if st.mode == :affine, do: "True", else: "False"
    b_buf = if st.biases, do: "b_#{st.biases}", else: "b_#{st.scales}"
    rows_e = SymDim.to_mojo_int(st.rows)
    k_e = SymDim.to_mojo_int(st.k)

    """
        # stage #{st.id}: quant_dequantize W#{st.bits} g#{st.group_size} #{st.mode}
        _dfm_cpu_quant_dequantize[#{dt}, #{st.bits}, #{st.group_size}, #{has_bias}](b_#{st.packed}, b_#{st.scales}, #{b_buf}, b_#{st.out_node}, #{rows_e}, #{k_e})
    """
    |> String.trim_trailing()
  end

  defp emit_cpu_quant_matmul(st) do
    xt = Types.mojo_dtype(st.x_type)
    sct = Types.mojo_dtype(st.scale_type)
    ot = Types.mojo_dtype(st.type)
    has_bias = if st.mode == :affine, do: "True", else: "False"
    b_buf = if st.biases, do: "b_#{st.biases}", else: "b_#{st.scales}"
    res_id = Map.get(st, :residual)
    has_res = if res_id, do: "True", else: "False"
    res_buf = if res_id, do: "b_#{res_id}", else: "b_#{st.out_node}"
    m_e = SymDim.to_mojo_int(st.m)
    n_e = SymDim.to_mojo_int(st.n)
    k_e = SymDim.to_mojo_int(st.k)

    """
        # stage #{st.id}: quant_matmul W#{st.bits} g#{st.group_size} #{st.mode}
        _dfm_cpu_quant_matmul[#{xt}, #{sct}, #{ot}, #{st.bits}, #{st.group_size}, #{has_bias}, #{has_res}](b_#{st.x}, b_#{st.packed}, b_#{st.scales}, #{b_buf}, #{res_buf}, b_#{st.out_node}, #{m_e}, #{n_e}, #{k_e})
    """
    |> String.trim_trailing()
  end
end
