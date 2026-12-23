defmodule DarkFlameMaster.Codegen.GPU.Common do
  @moduledoc false

  alias DarkFlameMaster.{BufferPlan, HardwarePolicy, SymDim, Types}
  alias DarkFlameMaster.Codegen.Ops

  import DarkFlameMaster.Codegen.GPU.LibCore,
    only: [arch_is_apple_expr: 0, arch_is_nvidia_expr: 0]

  @block_1d 256

  @doc false
  def scatter_f32_atomic?(type), do: type in [{:f, 16}, {:bf, 16}]

  @doc false
  def strip_comptime_if_blocks(blob) do
    {kept_rev, _skip} =
      blob
      |> String.split("\n")
      |> Enum.reduce({[], nil}, fn line, {acc, skip_indent} ->
        trimmed = String.trim_leading(line)

        if trimmed == "" or String.starts_with?(trimmed, "#") do
          {acc, skip_indent}
        else
          indent = byte_size(line) - byte_size(trimmed)

          cond do
            skip_indent != nil and indent > skip_indent ->
              {acc, skip_indent}

            skip_indent != nil and indent == skip_indent and
                (String.starts_with?(trimmed, "elif ") or String.starts_with?(trimmed, "else:") or
                   String.starts_with?(trimmed, "comptime elif ") or
                   String.starts_with?(trimmed, "comptime else:")) ->
              {acc, skip_indent}

            String.starts_with?(trimmed, "comptime if ") ->
              {acc, indent}

            true ->
              {[line | acc], nil}
          end
        end
      end)

    kept_rev |> Enum.reverse() |> Enum.join("\n")
  end

  @doc false
  def strip_mojo_comments(src) do
    src
    |> String.split("\n")
    |> Enum.map_join("\n", fn line ->
      Regex.replace(~r/"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|#.*$/, line, fn
        <<"#", _::binary>> -> ""
        str -> str
      end)
    end)
  end

  @doc false
  def order_inputs_by_appearance(nodes, input_ids) do
    input_set = MapSet.new(input_ids)

    seen_in_order =
      nodes
      |> Enum.flat_map(& &1.args)
      |> Enum.filter(&MapSet.member?(input_set, &1))
      |> Enum.uniq()

    seen_set = MapSet.new(seen_in_order)
    remaining = Enum.reject(input_ids, &MapSet.member?(seen_set, &1))
    seen_in_order ++ remaining
  end

  @doc false
  def launch_chunks(""), do: []
  def launch_chunks(str) when is_binary(str), do: [{:compiler, str}]
  def launch_chunks(chunks) when is_list(chunks), do: chunks

  defp launch_doc_empty?(""), do: true
  defp launch_doc_empty?([]), do: true
  defp launch_doc_empty?(_), do: false

  @doc false
  def has_user_launch?(chunks) when is_list(chunks),
    do: Enum.any?(chunks, &match?({:user_launch, _}, &1))

  def has_user_launch?(_), do: false

  @doc false
  def render_launch_doc(str) when is_binary(str), do: str

  def render_launch_doc(chunks) when is_list(chunks) do
    chunks
    |> Enum.map(fn {_tag, text} -> text end)
    |> IO.iodata_to_binary()
  end

  @doc false
  def render_compiler_launch_doc(str) when is_binary(str), do: str

  def render_compiler_launch_doc(chunks) when is_list(chunks) do
    chunks
    |> Enum.flat_map(fn
      {:compiler, text} -> [text]
      {:user_launch, _} -> []
    end)
    |> IO.iodata_to_binary()
  end

  @doc false
  def map_compiler_chunks(str, fun) when is_binary(str), do: fun.(str)

  def map_compiler_chunks(chunks, fun) when is_list(chunks) do
    Enum.map(chunks, fn
      {:compiler, text} -> {:compiler, fun.(text)}
      {:user_launch, raw} -> {:user_launch, raw}
    end)
  end

  @doc false
  def join_launch_docs(docs, sep) do
    non_empty = Enum.reject(docs, &launch_doc_empty?/1)

    if Enum.any?(non_empty, &has_user_launch?/1) do
      non_empty
      |> Enum.map(&launch_chunks/1)
      |> Enum.intersperse([{:compiler, sep}])
      |> List.flatten()
      |> coalesce_launch_chunks()
    else
      Enum.map_join(non_empty, sep, &render_launch_doc/1)
    end
  end

  defp coalesce_launch_chunks(chunks) do
    chunks
    |> Enum.reject(fn {_tag, text} -> text == "" end)
    |> Enum.reduce([], fn
      {:compiler, b}, [{:compiler, a} | rest] -> [{:compiler, a <> b} | rest]
      chunk, acc -> [chunk | acc]
    end)
    |> Enum.reverse()
  end

  @doc false
  def dev_arg(id, type) do
    if Types.complex_type?(type) do
      sc = Types.mojo_scalar(type)
      "Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(d_#{id}.unsafe_ptr()))"
    else
      "d_#{id}"
    end
  end

  @doc false
  def with_dim_params(base_params, base_args, body_code) do
    dims = Ops.used_dim_indices(body_code)
    dim_params = Enum.map(dims, fn i -> "    _dim_#{i}: Int64," end)
    dim_args = Enum.map(dims, fn i -> "_dim_#{i}" end)
    {base_params ++ dim_params, base_args ++ dim_args}
  end

  @doc false
  def guard_launch(launch, exprs) when is_list(exprs) do
    needed =
      exprs
      |> Enum.reject(&SymDim.always_positive?/1)
      |> Enum.uniq()

    case needed do
      [] ->
        launch

      list ->
        cond_str = Enum.map_join(list, " and ", fn e -> "#{BufferPlan.to_mojo_int(e)} > 0" end)

        indented =
          launch
          |> String.split("\n")
          |> Enum.map_join("\n", &("    " <> &1))

        "        if #{cond_str}:\n#{indented}"
    end
  end

  @doc false
  def guard_launch_or_zero(launch, out_dims, red_dims, out_node, out_size, out_type)
      when is_list(out_dims) and is_list(red_dims) do
    if Enum.any?(out_dims, &(&1 == 0)) do
      "        pass"
    else
      red_needed =
        red_dims
        |> Enum.reject(&SymDim.always_positive?/1)
        |> Enum.uniq()

      nbytes = SymDim.mul(out_size, Types.byte_width(out_type))

      memset_line =
        "ctx[].enqueue_memset(DeviceBuffer[DType.uint8](ctx[], d_#{out_node}.unsafe_ptr().unsafe_bitcast[UInt8](), #{BufferPlan.to_mojo_int(nbytes)}, owning=False), UInt8(0))"

      inner =
        cond do
          Enum.any?(red_needed, &(&1 == 0)) ->
            "        " <> memset_line

          red_needed == [] ->
            launch

          true ->
            cond_str =
              Enum.map_join(red_needed, " and ", fn e -> "#{BufferPlan.to_mojo_int(e)} > 0" end)

            indented =
              launch
              |> String.split("\n")
              |> Enum.map_join("\n", &("    " <> &1))

            "        if #{cond_str}:\n#{indented}\n        else:\n            #{memset_line}"
        end

      guard_launch(inner, out_dims)
    end
  end

  @doc false
  def emit_gpu_scatter_f32_cast_back(stage_id, size, out_sc, acc_buf, out_buf) do
    cast_kname = "_gpu_stage_#{stage_id}_cast"

    cast_body =
      """
          var _o = Int(block_idx.x * block_dim.x + thread_idx.x)
          if _o < #{BufferPlan.to_mojo_int(size)}:
              b_out[unsafe_offset=_o] = #{out_sc}(b_acc[unsafe_offset=_o])
      """
      |> String.trim_trailing()

    {cast_params, cast_args} =
      with_dim_params(
        [
          "    b_acc: Pointer[Float32, MutAnyOrigin],",
          "    b_out: Pointer[#{out_sc}, MutAnyOrigin],"
        ],
        [acc_buf, out_buf],
        cast_body
      )

    cast_kernel =
      """
      def #{cast_kname}(
      #{Enum.join(cast_params, "\n")}
      ):
      #{cast_body}
      """
      |> String.trim_trailing()

    cast_grid = BufferPlan.to_mojo_int(SymDim.ceil_div(size, @block_1d))

    cast_launch =
      "        ctx[].enqueue_function[#{cast_kname}](#{Enum.join(cast_args, ", ")}, grid_dim=#{cast_grid}, block_dim=#{@block_1d})"
      |> guard_launch([size])

    {cast_kernel, cast_launch}
  end

  @doc false
  def emit_tiled_transpose_launch(
        type,
        src_buf,
        dst_buf,
        b_dim,
        r_dim,
        c_dim,
        indent \\ "        "
      ) do
    dt = Types.mojo_dtype(type)
    r_e = BufferPlan.to_mojo_int(r_dim)
    c_e = BufferPlan.to_mojo_int(c_dim)
    b_e = BufferPlan.to_mojo_int(b_dim)

    skinny? =
      (SymDim.static_int?(r_dim) and r_dim <= 8) or (SymDim.static_int?(c_dim) and c_dim <= 8)

    if skinny? do
      tot = SymDim.mul(b_dim, SymDim.mul(r_dim, c_dim))
      grid = BufferPlan.to_mojo_int(SymDim.ceil_div(tot, @block_1d))

      "#{indent}ctx[].enqueue_function[_dfm_gpu_transpose_skinny[#{dt}]](#{src_buf}, #{dst_buf}, Int64(#{b_e}), Int64(#{r_e}), Int64(#{c_e}), grid_dim=#{grid}, block_dim=#{@block_1d})"
    else
      gx = BufferPlan.to_mojo_int(SymDim.ceil_div(c_dim, 32))
      gy_sym = SymDim.ceil_div(r_dim, 32)
      gy = BufferPlan.to_mojo_int(gy_sym)

      if SymDim.static_int?(b_dim) and b_dim <= 65_535 do
        gy_grid =
          if SymDim.static_int?(gy_sym),
            do: Integer.to_string(min(gy_sym, 65_535)),
            else: "min(#{gy}, 65535)"

        "#{indent}ctx[].enqueue_function[_dfm_gpu_transpose_tiled[#{dt}]](#{src_buf}, #{dst_buf}, Int64(#{r_e}), Int64(#{c_e}), Int64(0), Int64(#{gy}), grid_dim=(#{gx}, #{gy_grid}, #{b_e}), block_dim=(32, 8))"
      else
        total_by_sym = SymDim.mul(gy_sym, b_dim)

        gy_grid =
          if SymDim.static_int?(total_by_sym),
            do: Integer.to_string(min(total_by_sym, 65_535)),
            else: "min((#{gy}) * (#{b_e}), 65535)"

        "#{indent}ctx[].enqueue_function[_dfm_gpu_transpose_tiled[#{dt}]](#{src_buf}, #{dst_buf}, Int64(#{r_e}), Int64(#{c_e}), Int64(#{gy}), Int64((#{gy}) * (#{b_e})), grid_dim=(#{gx}, #{gy_grid}), block_dim=(32, 8))"
      end
    end
  end

  @doc false
  def vec_align(type, width) do
    min(16, width * Types.byte_width(type))
  end

  @doc false
  def emit_vec_load(ptr, offset_expr, type, width) do
    "_dfm_load_vec[#{Types.mojo_dtype(type)}, #{width}, #{vec_align(type, width)}](#{ptr}, #{offset_expr})"
  end

  @doc false
  def emit_vec_store(ptr, offset_expr, val_expr, type, width) do
    "_dfm_store_vec[#{Types.mojo_dtype(type)}, #{width}, #{vec_align(type, width)}](#{ptr}, #{offset_expr}, #{val_expr})"
  end

  @doc false
  def f32_load_vec4(ptr, offset_expr, {:f, 32}),
    do: emit_vec_load(ptr, offset_expr, {:f, 32}, 4)

  def f32_load_vec4(ptr, offset_expr, type),
    do: Types.cast_expr(emit_vec_load(ptr, offset_expr, type, 4), type, {:f, 32})

  @doc false
  def f32_load_scalar(ptr, offset_expr, {:f, 32}),
    do: "#{ptr}[unsafe_offset=#{offset_expr}]"

  def f32_load_scalar(ptr, offset_expr, type),
    do: Types.cast_expr("#{ptr}[unsafe_offset=#{offset_expr}]", type, {:f, 32})

  @doc false
  def f32_to_out(expr, {:f, 32}), do: expr
  def f32_to_out(expr, type), do: Types.cast_expr(expr, {:f, 32}, type)

  @doc false
  def format_gpu_dim({:ceil_div, n, d}) do
    expr = SymDim.ceil_div(n, d)
    {BufferPlan.to_mojo_int(expr), [expr]}
  end

  def format_gpu_dim({x, y}) do
    ex = normalize_gpu_dim_elem(x)
    ey = normalize_gpu_dim_elem(y)
    {"(#{BufferPlan.to_mojo_int(ex)}, #{BufferPlan.to_mojo_int(ey)})", [ex, ey]}
  end

  def format_gpu_dim({x, y, z}) do
    ex = normalize_gpu_dim_elem(x)
    ey = normalize_gpu_dim_elem(y)
    ez = normalize_gpu_dim_elem(z)

    {"(#{BufferPlan.to_mojo_int(ex)}, #{BufferPlan.to_mojo_int(ey)}, #{BufferPlan.to_mojo_int(ez)})",
     [ex, ey, ez]}
  end

  def format_gpu_dim(elem) do
    ex = normalize_gpu_dim_elem(elem)
    {BufferPlan.to_mojo_int(ex), [ex]}
  end

  defp normalize_gpu_dim_elem({:ceil_div, n, d}), do: SymDim.ceil_div(n, d)
  defp normalize_gpu_dim_elem(other), do: other

  @doc false
  def next_pow2(n) when n <= 1, do: 1
  def next_pow2(n), do: do_next_pow2(1, n)
  defp do_next_pow2(p, n) when p >= n, do: p
  defp do_next_pow2(p, n), do: do_next_pow2(p * 2, n)

  @doc false
  def prev_pow2(n) when n <= 1, do: 1
  def prev_pow2(n), do: do_prev_pow2(1, n)
  defp do_prev_pow2(p, n) when p * 2 > n, do: p
  defp do_prev_pow2(p, n), do: do_prev_pow2(p * 2, n)

  @doc false
  def emit_apple_fallback_matmul_call(
        id,
        dt,
        sc,
        a_buf,
        b_buf,
        c_buf,
        m,
        n,
        k,
        transpose_b?,
        indent
      ) do
    m_e = BufferPlan.to_mojo_int(m)
    n_e = BufferPlan.to_mojo_int(n)
    k_e = BufferPlan.to_mojo_int(k)
    tb_str = if transpose_b?, do: "True", else: "False"
    b_dims = if transpose_b?, do: [n, k], else: [k, n]

    call_8x8 = fn ind ->
      """
      #{ind}var _ta_#{id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{a_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, k])})
      #{ind}var _tb_#{id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major(b_dims)})
      #{ind}var _tc_#{id} = TileTensor(Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(#{c_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, n])})
      #{ind}enqueue_apple_matmul_8x8[transpose_b=#{tb_str}](_tc_#{id}, _ta_#{id}, _tb_#{id}, #{m_e}, #{n_e}, #{k_e}, ctx[])
      """
      |> String.trim_trailing()
    end

    call_fb = fn ind ->
      "#{ind}ctx[].enqueue_function[_dfm_apple_gemm_fb[#{dt}, #{tb_str}]](#{a_buf}, #{b_buf}, #{c_buf}, Int64(#{m_e}), Int64(#{n_e}), Int64(#{k_e}), grid_dim=((#{m_e}) * (#{n_e}) + 255) // 256, block_dim=256)"
    end

    cond do
      is_integer(m) and is_integer(n) and is_integer(k) ->
        if m > 1 and n > 1 and k >= 16 and rem(k, 16) == 0 do
          call_8x8.(indent)
        else
          call_fb.(indent)
        end

      true ->
        """
        #{indent}if (#{m_e}) > 1 and (#{n_e}) > 1 and (#{k_e}) >= 16 and ((#{k_e}) % 16 == 0):
        #{call_8x8.(indent <> "    ")}
        #{indent}else:
        #{call_fb.(indent <> "    ")}
        """
        |> String.trim_trailing()
    end
  end

  @doc false
  def emit_strict_f32_matmul_call(
        id,
        a_buf,
        b_buf,
        c_buf,
        m,
        n,
        k,
        transpose_b?,
        apple_fb?,
        indent
      ) do
    if apple_fb? do
      emit_apple_fallback_matmul_call(
        id,
        "DType.float32",
        "Float32",
        a_buf,
        b_buf,
        c_buf,
        m,
        n,
        k,
        transpose_b?,
        indent
      )
    else
      m_e = BufferPlan.to_mojo_int(m)
      n_e = BufferPlan.to_mojo_int(n)
      k_e = BufferPlan.to_mojo_int(k)
      tb_str = if transpose_b?, do: "True", else: "False"
      b_dims = if transpose_b?, do: [n, k], else: [k, n]

      apple_8x8_body =
        emit_apple_fallback_matmul_call(
          id,
          "DType.float32",
          "Float32",
          a_buf,
          b_buf,
          c_buf,
          m,
          n,
          k,
          transpose_b?,
          indent <> "    "
        )

      # Workaround for AMD RDNA4 stock f32 matmul 10-20x slowdown vs rocBLAS:
      # https://github.com/modular/modular/issues/7331
      """
      #{indent}comptime if #{arch_is_apple_expr()}:
      #{apple_8x8_body}
      #{indent}elif #{arch_is_nvidia_expr()}:
      #{indent}    var _ta_#{id} = TileTensor(Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(#{a_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, k])})
      #{indent}    var _tb_#{id} = TileTensor(Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major(b_dims)})
      #{indent}    var _tc_#{id} = TileTensor(Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(#{c_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, n])})
      #{indent}    vendor_blas.matmul[use_tf32=False](ctx[], _tc_#{id}, _ta_#{id}, _tb_#{id}, c_row_major=True, transpose_b=#{tb_str})
      #{indent}elif #{arch_is_amd_expr()}:
      #{indent}    var _ta_#{id} = TileTensor(Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(#{a_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, k])})
      #{indent}    var _tb_#{id} = TileTensor(Pointer[Float32, ImmAnyOrigin](unsafe_from_address=Int(#{b_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major(b_dims)})
      #{indent}    var _tc_#{id} = TileTensor(Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(#{c_buf}.unsafe_ptr())), #{BufferPlan.to_mojo_row_major([m, n])})
      #{indent}    ctx[].synchronize()
      #{indent}    vendor_blas.matmul[use_tf32=False](ctx[], _tc_#{id}, _ta_#{id}, _tb_#{id}, c_row_major=True, transpose_b=#{tb_str})
      #{indent}else:
      #{indent}    ctx[].enqueue_function[_dfm_apple_gemm_fb[DType.float32, #{tb_str}]](#{a_buf}.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), #{b_buf}.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), #{c_buf}.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), Int64(#{m_e}), Int64(#{n_e}), Int64(#{k_e}), grid_dim=((#{m_e}) * (#{n_e}) + 255) // 256, block_dim=256)
      """
      |> String.trim_trailing()
    end
  end

  @doc false
  def arch_is_amd_expr, do: HardwarePolicy.mojo_cond(:amd_gpu)

  @doc false
  def arch_is_gfx10_expr, do: HardwarePolicy.mojo_cond(:amd_gfx10)

  @doc false
  def arch_eq_expr(vendor, short),
    do: HardwarePolicy.mojo_cond(:arch_eq, vendor: vendor, arch: short)

  @doc false
  def indent_gpu_block("", _prefix), do: ""
  def indent_gpu_block([], _prefix), do: []
  def indent_gpu_block(code, ""), do: code

  def indent_gpu_block(chunks, prefix) when is_list(chunks) do
    Enum.map(chunks, fn
      {:compiler, text} -> {:compiler, indent_gpu_block_compiler(text, prefix)}
      {:user_launch, text} -> {:user_launch, indent_mojo_block(text, prefix)}
    end)
  end

  def indent_gpu_block(code, prefix) when is_binary(code) do
    indent_gpu_block_compiler(code, prefix)
  end

  defp indent_gpu_block_compiler(code, prefix) do
    code
    |> String.split("\n")
    |> Enum.map_join("\n", fn
      "" -> ""
      line -> prefix <> line
    end)
  end

  @doc false
  def indent_mojo_block("", _indent), do: ""
  def indent_mojo_block(code, ""), do: code

  def indent_mojo_block(code, indent) when is_binary(code) and is_binary(indent) do
    do_indent_mojo(code, :code, indent, true, [])
  end

  defp do_indent_mojo(<<>>, _state, _indent, _line_start?, acc) do
    acc |> Enum.reverse() |> IO.iodata_to_binary()
  end

  defp do_indent_mojo(<<"\r\n", rest::binary>>, :code, indent, true, acc) do
    do_indent_mojo(rest, :code, indent, true, ["\r\n" | acc])
  end

  defp do_indent_mojo(<<"\n", rest::binary>>, :code, indent, true, acc) do
    do_indent_mojo(rest, :code, indent, true, ["\n" | acc])
  end

  defp do_indent_mojo(<<"\r", rest::binary>>, :code, indent, true, acc) do
    do_indent_mojo(rest, :code, indent, true, ["\r" | acc])
  end

  defp do_indent_mojo(bin, :code, indent, true, acc) do
    do_indent_mojo(bin, :code, indent, false, [indent | acc])
  end

  defp do_indent_mojo(<<"\r\n", rest::binary>>, :code, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, true, ["\r\n" | acc])
  end

  defp do_indent_mojo(<<"\n", rest::binary>>, :code, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, true, ["\n" | acc])
  end

  defp do_indent_mojo(<<"\r", rest::binary>>, :code, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, true, ["\r" | acc])
  end

  defp do_indent_mojo(<<"#", rest::binary>>, :code, indent, false, acc) do
    do_indent_mojo(rest, :comment, indent, false, ["#" | acc])
  end

  defp do_indent_mojo(<<"`", rest::binary>>, :code, indent, false, acc) do
    do_indent_mojo(rest, :backtick, indent, false, ["`" | acc])
  end

  defp do_indent_mojo(<<"\"\"\"", rest::binary>>, :code, indent, false, acc) do
    do_indent_mojo(rest, :triple_double, indent, false, ["\"\"\"" | acc])
  end

  defp do_indent_mojo(<<"'''", rest::binary>>, :code, indent, false, acc) do
    do_indent_mojo(rest, :triple_single, indent, false, ["'''" | acc])
  end

  defp do_indent_mojo(<<"\"", rest::binary>>, :code, indent, false, acc) do
    do_indent_mojo(rest, :double_quote, indent, false, ["\"" | acc])
  end

  defp do_indent_mojo(<<"'", rest::binary>>, :code, indent, false, acc) do
    do_indent_mojo(rest, :single_quote, indent, false, ["'" | acc])
  end

  defp do_indent_mojo(<<ch, rest::binary>>, :code, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, false, [<<ch>> | acc])
  end

  defp do_indent_mojo(<<"\r\n", rest::binary>>, :comment, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, true, ["\r\n" | acc])
  end

  defp do_indent_mojo(<<"\n", rest::binary>>, :comment, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, true, ["\n" | acc])
  end

  defp do_indent_mojo(<<"\r", rest::binary>>, :comment, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, true, ["\r" | acc])
  end

  defp do_indent_mojo(<<ch, rest::binary>>, :comment, indent, false, acc) do
    do_indent_mojo(rest, :comment, indent, false, [<<ch>> | acc])
  end

  defp do_indent_mojo(<<"`", rest::binary>>, :backtick, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, false, ["`" | acc])
  end

  defp do_indent_mojo(<<"\r\n", rest::binary>>, :backtick, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, true, ["\r\n" | acc])
  end

  defp do_indent_mojo(<<"\n", rest::binary>>, :backtick, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, true, ["\n" | acc])
  end

  defp do_indent_mojo(<<"\r", rest::binary>>, :backtick, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, true, ["\r" | acc])
  end

  defp do_indent_mojo(<<ch, rest::binary>>, :backtick, indent, false, acc) do
    do_indent_mojo(rest, :backtick, indent, false, [<<ch>> | acc])
  end

  defp do_indent_mojo(<<"\\\r\n", rest::binary>>, :double_quote, indent, false, acc) do
    do_indent_mojo(rest, :double_quote, indent, false, ["\\\r\n" | acc])
  end

  defp do_indent_mojo(<<"\\\n", rest::binary>>, :double_quote, indent, false, acc) do
    do_indent_mojo(rest, :double_quote, indent, false, ["\\\n" | acc])
  end

  defp do_indent_mojo(<<"\\", ch, rest::binary>>, :double_quote, indent, false, acc) do
    do_indent_mojo(rest, :double_quote, indent, false, [<<"\\", ch>> | acc])
  end

  defp do_indent_mojo(<<"\"", rest::binary>>, :double_quote, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, false, ["\"" | acc])
  end

  defp do_indent_mojo(<<ch, rest::binary>>, :double_quote, indent, false, acc) do
    do_indent_mojo(rest, :double_quote, indent, false, [<<ch>> | acc])
  end

  defp do_indent_mojo(<<"\\\r\n", rest::binary>>, :single_quote, indent, false, acc) do
    do_indent_mojo(rest, :single_quote, indent, false, ["\\\r\n" | acc])
  end

  defp do_indent_mojo(<<"\\\n", rest::binary>>, :single_quote, indent, false, acc) do
    do_indent_mojo(rest, :single_quote, indent, false, ["\\\n" | acc])
  end

  defp do_indent_mojo(<<"\\", ch, rest::binary>>, :single_quote, indent, false, acc) do
    do_indent_mojo(rest, :single_quote, indent, false, [<<"\\", ch>> | acc])
  end

  defp do_indent_mojo(<<"'", rest::binary>>, :single_quote, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, false, ["'" | acc])
  end

  defp do_indent_mojo(<<ch, rest::binary>>, :single_quote, indent, false, acc) do
    do_indent_mojo(rest, :single_quote, indent, false, [<<ch>> | acc])
  end

  defp do_indent_mojo(<<"\\\r\n", rest::binary>>, :triple_double, indent, false, acc) do
    do_indent_mojo(rest, :triple_double, indent, false, ["\\\r\n" | acc])
  end

  defp do_indent_mojo(<<"\\\n", rest::binary>>, :triple_double, indent, false, acc) do
    do_indent_mojo(rest, :triple_double, indent, false, ["\\\n" | acc])
  end

  defp do_indent_mojo(<<"\\", ch, rest::binary>>, :triple_double, indent, false, acc) do
    do_indent_mojo(rest, :triple_double, indent, false, [<<"\\", ch>> | acc])
  end

  defp do_indent_mojo(<<"\"\"\"", rest::binary>>, :triple_double, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, false, ["\"\"\"" | acc])
  end

  defp do_indent_mojo(<<ch, rest::binary>>, :triple_double, indent, false, acc) do
    do_indent_mojo(rest, :triple_double, indent, false, [<<ch>> | acc])
  end

  defp do_indent_mojo(<<"\\\r\n", rest::binary>>, :triple_single, indent, false, acc) do
    do_indent_mojo(rest, :triple_single, indent, false, ["\\\r\n" | acc])
  end

  defp do_indent_mojo(<<"\\\n", rest::binary>>, :triple_single, indent, false, acc) do
    do_indent_mojo(rest, :triple_single, indent, false, ["\\\n" | acc])
  end

  defp do_indent_mojo(<<"\\", ch, rest::binary>>, :triple_single, indent, false, acc) do
    do_indent_mojo(rest, :triple_single, indent, false, [<<"\\", ch>> | acc])
  end

  defp do_indent_mojo(<<"'''", rest::binary>>, :triple_single, indent, false, acc) do
    do_indent_mojo(rest, :code, indent, false, ["'''" | acc])
  end

  defp do_indent_mojo(<<ch, rest::binary>>, :triple_single, indent, false, acc) do
    do_indent_mojo(rest, :triple_single, indent, false, [<<ch>> | acc])
  end
end
