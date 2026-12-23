defmodule DarkFlameMaster.Codegen.MSL.Movement do
  @moduledoc false

  alias DarkFlameMaster.Codegen.MSL.{Ops, Prelude}
  alias DarkFlameMaster.GPU.JIT.{IR, KernelSig}
  alias DarkFlameMaster.GPU.JIT.KernelSig.Arg
  alias DarkFlameMaster.{SymDim, Types}

  @max_args 14
  @max_cat_inputs @max_args - 1
  @max_param_words 32
  @max_transpose_rank 8
  @tg_size 256

  @doc """
  Partitions a `:transpose` or `:concatenate` IR into Metal-compatible sub-IRs.
  Returns `{:ok, []}` for statically empty outputs, and chains `> 13`-input
  `:concatenate` stages through intermediate scratch buffers so every dispatch
  obeys `MAX_ARGS = 14` with exact `full_write` descriptors.
  """
  @spec partition_ir(IR.t()) :: {:ok, [IR.t()]} | {:unsupported, term()}
  def partition_ir(%IR{kind: :transpose, size: size} = ir) do
    if SymDim.static_eq?(size, 0) do
      {:ok, []}
    else
      {:ok, [ir]}
    end
  end

  def partition_ir(%IR{kind: :concatenate, size: size, attrs: st} = ir) do
    if SymDim.static_eq?(size, 0) do
      {:ok, []}
    else
      partition_concatenate(ir, st)
    end
  end

  def partition_ir(%IR{kind: kind}), do: {:unsupported, {:not_movement, kind}}

  @doc """
  Lowers a partitioned `:transpose` or `:concatenate` IR into a Metal MSL kernel specification.
  """
  @spec emit(IR.t()) :: {:ok, map()} | {:unsupported, term()}
  def emit(%IR{kind: :transpose, attrs: st} = ir) when is_map(st), do: emit_transpose(ir, st)
  def emit(%IR{kind: :concatenate, attrs: st} = ir) when is_map(st), do: emit_concatenate(ir, st)
  def emit(%IR{kind: kind}), do: {:unsupported, {:not_movement, kind}}

  ## Transpose Lowering

  defp emit_transpose(%IR{} = ir, st) do
    rank = tuple_size(st.input_shape)

    with :ok <- check_transpose_valid(ir, st, rank) do
      {c_in_dims, c_axes} = collapse_transpose(st.input_shape, st.axes)

      cond do
        c_axes == [] or c_axes == [0] ->
          emit_transpose_copy(st)

        c_axes in [[1, 0], [0, 2, 1]] ->
          {b_dim, r_dim, c_dim} =
            case c_axes do
              [1, 0] -> {1, Enum.at(c_in_dims, 0), Enum.at(c_in_dims, 1)}
              [0, 2, 1] -> {Enum.at(c_in_dims, 0), Enum.at(c_in_dims, 1), Enum.at(c_in_dims, 2)}
            end

          emit_transpose_tiled_2d(st, b_dim, r_dim, c_dim)

        true ->
          emit_transpose_nd(st, c_in_dims, c_axes)
      end
    end
  end

  defp emit_transpose_copy(st) do
    t = Ops.msl_type!(st.type)
    eb = Types.byte_width(st.type)

    with {:ok, w_tot, pst} <- alloc_fresh_word({:dim, st.size}, new_param_state()) do
      sig = %KernelSig{
        args: [
          %Arg{
            access: :read,
            full_write: false,
            elem_bytes: eb,
            const_elems: 1,
            align: eb,
            dyn_words: [w_tot]
          },
          %Arg{
            access: :write,
            full_write: true,
            elem_bytes: eb,
            const_elems: 1,
            align: eb,
            dyn_words: [w_tot]
          }
        ],
        params_len: length(pst.words) * 4,
        tg_multiple: 32,
        tg_max: @tg_size,
        grid_stride: true,
        idx32: false
      }

      prelude = Prelude.emit(MapSet.new())
      params_struct = emit_params_struct(pst.words)

      body = """
      kernel void dfm_jit_transpose_copy(
          const device #{t} *arg0 [[buffer(0)]],
          device #{t} *out0 [[buffer(1)]],
          constant JitParams &p [[buffer(2)]],
          uint gid [[thread_position_in_grid]],
          uint gsz [[threads_per_grid]]
      ) {
          const ulong n = ulong(p.w#{w_tot});
          for (ulong i = ulong(gid); i < n; i += ulong(gsz)) {
              out0[i] = arg0[i];
          }
      }
      """

      source = IO.iodata_to_binary([prelude, "\n", params_struct, "\n", body])

      {:ok,
       %{
         source: source,
         entry: "dfm_jit_transpose_copy",
         entry_inplace: nil,
         sig: sig,
         tg: {@tg_size, 1, 1},
         params_layout: pst.words,
         grid_spec: {:grid_1d, st.size},
         meta: %{
           in_ids: [st.input],
           out_ids: [st.out_node],
           alias_a: nil,
           alias_b: nil
         }
       }}
    end
  end

  defp emit_transpose_tiled_2d(st, b_dim, r_dim, c_dim) do
    t = Ops.msl_type!(st.type)
    eb = Types.byte_width(st.type)

    with {:ok, w_b, pst} <- alloc_fresh_word({:dim, b_dim}, new_param_state()),
         {:ok, w_r, pst} <- alloc_fresh_word({:dim, r_dim}, pst),
         {:ok, w_c, pst} <- alloc_fresh_word({:dim, c_dim}, pst) do
      sig = %KernelSig{
        args: [
          %Arg{
            access: :read,
            full_write: false,
            elem_bytes: eb,
            const_elems: 1,
            align: eb,
            dyn_words: [w_b, w_r, w_c]
          },
          %Arg{
            access: :write,
            full_write: true,
            elem_bytes: eb,
            const_elems: 1,
            align: eb,
            dyn_words: [w_b, w_r, w_c]
          }
        ],
        params_len: length(pst.words) * 4,
        tg_multiple: 32,
        tg_max: @tg_size,
        grid_stride: true,
        idx32: false
      }

      prelude = Prelude.emit(MapSet.new())
      params_struct = emit_params_struct(pst.words)

      body = """
      kernel void dfm_jit_transpose_tiled_2d(
          const device #{t} *arg0 [[buffer(0)]],
          device #{t} *out0 [[buffer(1)]],
          constant JitParams &p [[buffer(2)]],
          uint tgpig [[threadgroup_position_in_grid]],
          uint ntg [[threadgroups_per_grid]],
          uint tid [[thread_index_in_threadgroup]],
          uint tgs [[threads_per_threadgroup]]
      ) {
          const ulong B = ulong(p.w#{w_b});
          const ulong R = ulong(p.w#{w_r});
          const ulong C = ulong(p.w#{w_c});
          if (B == 0ul || R == 0ul || C == 0ul) return;
          const ulong tr = (R + 15ul) >> 4u;
          const ulong tc = (C + 15ul) >> 4u;
          const ulong tiles_per_b = tr * tc;
          const ulong total_tiles = B * tiles_per_b;
          threadgroup #{t} tile[16][17];
          for (ulong tile_idx = ulong(tgpig); tile_idx < total_tiles; tile_idx += ulong(ntg)) {
              const ulong b = tile_idx / tiles_per_b;
              const ulong rem_t = tile_idx - b * tiles_per_b;
              const ulong tile_r = rem_t / tc;
              const ulong tile_c = rem_t - tile_r * tc;
              for (uint pos = tid; pos < 256u; pos += tgs) {
                  const uint lx = pos & 15u;
                  const uint ly = pos >> 4u;
                  const ulong in_r = tile_r * 16ul + ulong(ly);
                  const ulong in_c = tile_c * 16ul + ulong(lx);
                  if (in_r < R && in_c < C) {
                      tile[ly][lx] = arg0[(b * R + in_r) * C + in_c];
                  }
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              for (uint pos = tid; pos < 256u; pos += tgs) {
                  const uint lx = pos & 15u;
                  const uint ly = pos >> 4u;
                  const ulong out_r = tile_c * 16ul + ulong(ly);
                  const ulong out_c = tile_r * 16ul + ulong(lx);
                  if (out_r < C && out_c < R) {
                      out0[(b * C + out_r) * R + out_c] = tile[lx][ly];
                  }
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
          }
      }
      """

      source = IO.iodata_to_binary([prelude, "\n", params_struct, "\n", body])

      {:ok,
       %{
         source: source,
         entry: "dfm_jit_transpose_tiled_2d",
         entry_inplace: nil,
         sig: sig,
         tg: {@tg_size, 1, 1},
         params_layout: pst.words,
         grid_spec: {:tiled_transpose_2d, b_dim, r_dim, c_dim},
         meta: %{
           in_ids: [st.input],
           out_ids: [st.out_node],
           alias_a: nil,
           alias_b: nil
         }
       }}
    end
  end

  defp emit_transpose_nd(st, c_in_dims, c_axes) do
    k = length(c_in_dims)
    t = Ops.msl_type!(st.type)
    eb = Types.byte_width(st.type)

    with {:ok, dim_words, pst} <- alloc_dim_words(c_in_dims, new_param_state()),
         {:ok, fp_dyn_words, pst} <-
           if(k <= 4,
             do: {:ok, dim_words, pst},
             else:
               case alloc_fresh_word({:dim, st.size}, pst) do
                 {:ok, w_tot, pst2} -> {:ok, [w_tot], pst2}
                 err -> err
               end
           ) do
      sig = %KernelSig{
        args: [
          %Arg{
            access: :read,
            full_write: false,
            elem_bytes: eb,
            const_elems: 1,
            align: eb,
            dyn_words: fp_dyn_words
          },
          %Arg{
            access: :write,
            full_write: true,
            elem_bytes: eb,
            const_elems: 1,
            align: eb,
            dyn_words: fp_dyn_words
          }
        ],
        params_len: length(pst.words) * 4,
        tg_multiple: 32,
        tg_max: @tg_size,
        grid_stride: true,
        idx32: false
      }

      dim_decls =
        dim_words
        |> Enum.with_index()
        |> Enum.map(fn {w_idx, i} -> "    const ulong d#{i} = ulong(p.w#{w_idx});" end)

      zero_dim_guard =
        "    if (" <> Enum.map_join(0..(k - 1)//1, " || ", &"d#{&1} == 0ul") <> ") return;"

      total_decls =
        if k <= 4 do
          ["    const ulong total = " <> Enum.map_join(0..(k - 1)//1, " * ", &"d#{&1}") <> ";"]
        else
          [w_tot] = fp_dyn_words

          mul_checks =
            Enum.flat_map(0..(k - 1)//1, fn i ->
              [
                "    if (d#{i} > lim / total) return;",
                "    total *= d#{i};"
              ]
            end)

          [
            "    const ulong lim = ulong(p.w#{w_tot});",
            "    if (lim == 0ul) return;",
            "    ulong total = 1ul;"
            | mul_checks
          ]
        end

      # Row-major input strides: in_s(k-1) = 1, in_s(i) = in_s(i+1) * d(i+1)
      in_stride_decls =
        (k - 1)..0//-1
        |> Enum.map(fn i ->
          if i == k - 1 do
            "    const ulong is#{i} = 1ul;"
          else
            "    const ulong is#{i} = is#{i + 1} * d#{i + 1};"
          end
        end)

      # Row-major output strides for out_d[j] = d[c_axes[j]]
      out_stride_decls =
        (k - 1)..0//-1
        |> Enum.map(fn j ->
          if j == k - 1 do
            "    const ulong os#{j} = 1ul;"
          else
            next_in_ax = Enum.at(c_axes, j + 1)
            "    const ulong os#{j} = os#{j + 1} * d#{next_in_ax};"
          end
        end)

      loop_lines =
        c_axes
        |> Enum.with_index()
        |> Enum.flat_map(fn {in_ax, out_ax} ->
          cond do
            out_ax == k - 1 ->
              if in_ax == k - 1 do
                ["        src += rem;"]
              else
                ["        src += rem * is#{in_ax};"]
              end

            true ->
              step =
                if in_ax == k - 1 do
                  "        src += c#{out_ax};"
                else
                  "        src += c#{out_ax} * is#{in_ax};"
                end

              [
                "        ulong c#{out_ax} = rem / os#{out_ax};",
                "        rem -= c#{out_ax} * os#{out_ax};",
                step
              ]
          end
        end)

      prelude = Prelude.emit(MapSet.new())
      params_struct = emit_params_struct(pst.words)

      body = """
      kernel void dfm_jit_transpose_nd(
          const device #{t} *arg0 [[buffer(0)]],
          device #{t} *out0 [[buffer(1)]],
          constant JitParams &p [[buffer(2)]],
          uint gid [[thread_position_in_grid]],
          uint gsz [[threads_per_grid]]
      ) {
      #{Enum.join(dim_decls, "\n")}
      #{zero_dim_guard}
      #{Enum.join(total_decls, "\n")}
      #{Enum.join(in_stride_decls, "\n")}
      #{Enum.join(out_stride_decls, "\n")}
          for (ulong o = ulong(gid); o < total; o += ulong(gsz)) {
              ulong rem = o;
              ulong src = 0ul;
      #{Enum.join(loop_lines, "\n")}
              out0[o] = arg0[src];
          }
      }
      """

      source = IO.iodata_to_binary([prelude, "\n", params_struct, "\n", body])

      {:ok,
       %{
         source: source,
         entry: "dfm_jit_transpose_nd",
         entry_inplace: nil,
         sig: sig,
         tg: {@tg_size, 1, 1},
         params_layout: pst.words,
         grid_spec: {:grid_1d, st.size},
         meta: %{
           in_ids: [st.input],
           out_ids: [st.out_node],
           alias_a: nil,
           alias_b: nil
         }
       }}
    end
  end

  defp collapse_transpose(input_shape, axes) do
    in_dims = Tuple.to_list(input_shape)

    non_one =
      in_dims
      |> Enum.with_index()
      |> Enum.reject(fn {d, _i} -> SymDim.static_eq?(d, 1) end)

    old_to_new =
      non_one
      |> Enum.with_index()
      |> Map.new(fn {{_d, old_i}, new_i} -> {old_i, new_i} end)

    dims1 = Enum.map(non_one, &elem(&1, 0))
    axes1 = for a <- axes, Map.has_key?(old_to_new, a), do: Map.fetch!(old_to_new, a)

    runs =
      Enum.reduce(axes1, [], fn ax, acc ->
        case acc do
          [[prev | _] = run | rest] when ax == prev + 1 -> [[ax | run] | rest]
          _ -> [[ax] | acc]
        end
      end)
      |> Enum.map(&Enum.reverse/1)
      |> Enum.reverse()

    sorted_runs = Enum.sort_by(runs, &hd/1)
    run_to_id = sorted_runs |> Enum.with_index() |> Map.new()

    merged_dims =
      Enum.map(sorted_runs, fn run ->
        Enum.reduce(run, 1, fn ax, prod -> SymDim.mul(prod, Enum.at(dims1, ax)) end)
      end)

    merged_axes = Enum.map(runs, &Map.fetch!(run_to_id, &1))
    {merged_dims, merged_axes}
  end

  defp check_transpose_valid(%IR{} = ir, st, rank) do
    in_root = alias_root(st.input, ir.aliases)

    don_conflict? =
      Enum.any?(ir.donations, fn {don_root, oid} ->
        oid == st.out_node and don_root == in_root
      end)

    valid_perm? =
      is_list(st.axes) and length(st.axes) == rank and
        Enum.sort(st.axes) == Enum.to_list(0..(rank - 1)//1)

    cond do
      not Ops.supported_type?(st.type) ->
        {:unsupported, {:unsupported_transpose_dtype, st.type}}

      rank > @max_transpose_rank ->
        {:unsupported, {:unsupported_transpose_rank, rank}}

      not valid_perm? ->
        {:unsupported, {:invalid_transpose_axes, st.axes, rank}}

      don_conflict? ->
        {:unsupported, :transpose_donation_unsupported}

      true ->
        :ok
    end
  end

  ## Concatenate Partitioning & Lowering

  defp partition_concatenate(%IR{} = ir, st) do
    axis = st.axis
    rank = tuple_size(st.out_shape)

    cond do
      not Ops.supported_type?(st.type) ->
        {:unsupported, {:unsupported_concat_dtype, st.type}}

      not is_integer(axis) or axis < 0 or axis >= rank ->
        {:unsupported, {:invalid_concat_axis, axis, rank}}

      not is_list(st.inputs) or st.inputs == [] ->
        {:unsupported, :empty_concat_inputs}

      not Enum.all?(st.inputs, &(is_tuple(&1.shape) and tuple_size(&1.shape) == rank)) ->
        {:unsupported, {:invalid_concat_input_rank, rank}}

      not Enum.all?(st.inputs, &Ops.supported_type?(&1.type)) ->
        {:unsupported, :unsupported_concat_input_dtype}

      has_concat_donation?(ir, st) ->
        {:unsupported, :concat_donation_unsupported}

      true ->
        # Drop inputs whose concat axis dimension is statically 0.
        nonempty_inputs =
          Enum.reject(st.inputs, fn inp ->
            SymDim.static_eq?(elem(inp.shape, axis), 0)
          end)

        if nonempty_inputs == [] do
          {:ok, []}
        else
          build_concat_chain(ir, st, nonempty_inputs, 0, [])
        end
    end
  end

  defp build_concat_chain(ir, st, inputs, _tmp_idx, acc) when length(inputs) <= @max_cat_inputs do
    sub_st = %{st | inputs: inputs}
    sub_ir = %{ir | inputs: Enum.map(inputs, & &1.id), attrs: sub_st}
    {:ok, Enum.reverse([sub_ir | acc])}
  end

  defp build_concat_chain(ir, st, inputs, tmp_idx, acc) do
    {chunk, rest} = Enum.split(inputs, @max_cat_inputs)
    axis = st.axis

    chunk_axis_len =
      chunk
      |> Enum.map(&elem(&1.shape, axis))
      |> Enum.reduce(0, &SymDim.add(&2, &1))

    chunk_shape = put_elem(st.out_shape, axis, chunk_axis_len)
    chunk_size = Types.shape_size(chunk_shape)
    tmp_id = {:cat_tmp, Map.get(st, :id, 0), tmp_idx}
    eb = Types.byte_width(st.type)

    sub_st =
      %{
        st
        | inputs: chunk,
          out_node: tmp_id,
          out_shape: chunk_shape,
          size: chunk_size
      }
      |> Map.put(:extra_node_bytes, %{tmp_id => SymDim.mul(chunk_size, eb)})

    sub_ir = %{
      ir
      | inputs: Enum.map(chunk, & &1.id),
        outputs: [tmp_id],
        shape: chunk_shape,
        size: chunk_size,
        attrs: sub_st,
        donations: []
    }

    tmp_inp = %{id: tmp_id, shape: chunk_shape, type: st.type}
    build_concat_chain(ir, st, [tmp_inp | rest], tmp_idx + 1, [sub_ir | acc])
  end

  defp emit_concatenate(%IR{} = ir, st) do
    axis = st.axis
    rank = tuple_size(st.out_shape)

    cond do
      not Ops.supported_type?(st.type) ->
        {:unsupported, {:unsupported_concat_dtype, st.type}}

      not is_integer(axis) or axis < 0 or axis >= rank ->
        {:unsupported, {:invalid_concat_axis, axis, rank}}

      not is_list(st.inputs) ->
        {:unsupported, :empty_concat_inputs}

      not Enum.all?(st.inputs, &(is_tuple(&1.shape) and tuple_size(&1.shape) == rank)) ->
        {:unsupported, {:invalid_concat_input_rank, rank}}

      true ->
        inputs = Enum.reject(st.inputs, fn inp -> SymDim.static_eq?(elem(inp.shape, axis), 0) end)
        do_emit_concatenate(ir, st, axis, Tuple.to_list(st.out_shape), inputs)
    end
  end

  defp do_emit_concatenate(%IR{} = ir, st, axis, out_dims, inputs) do
    m = length(inputs)

    cond do
      m == 0 ->
        {:unsupported, :empty_concat_inputs}

      m > @max_cat_inputs ->
        {:unsupported, {:concat_too_many_inputs, m}}

      not Enum.all?(inputs, &Ops.supported_type?(&1.type)) ->
        {:unsupported, :unsupported_concat_input_dtype}

      has_concat_donation?(ir, st) ->
        {:unsupported, :concat_donation_unsupported}

      true ->
        outer = out_dims |> Enum.take(axis) |> Enum.reduce(1, &SymDim.mul(&2, &1))
        inner = out_dims |> Enum.drop(axis + 1) |> Enum.reduce(1, &SymDim.mul(&2, &1))
        total_axis = Enum.at(out_dims, axis)
        axis_lens = Enum.map(inputs, &elem(&1.shape, axis))

        with {:ok, w_outer, pst} <- alloc_fresh_word({:dim, outer}, new_param_state()),
             {:ok, w_inner, pst} <- alloc_fresh_word({:dim, inner}, pst),
             {:ok, w_total_ax, pst} <- alloc_fresh_word({:dim, total_axis}, pst),
             {:ok, axis_words, pst} <- alloc_dim_words(axis_lens, pst),
             {:ok, cast_exprs, helper_state} <- build_concat_casts(inputs, st.type) do
          out_t = Ops.msl_type!(st.type)
          out_eb = Types.byte_width(st.type)

          in_args =
            inputs
            |> Enum.zip(axis_words)
            |> Enum.map(fn {inp, w_ax} ->
              eb = Types.byte_width(inp.type)

              %Arg{
                access: :read,
                full_write: false,
                elem_bytes: eb,
                const_elems: 1,
                align: eb,
                dyn_words: [w_outer, w_inner, w_ax]
              }
            end)

          out_arg = %Arg{
            access: :write,
            full_write: true,
            elem_bytes: out_eb,
            const_elems: 1,
            align: out_eb,
            dyn_words: [w_outer, w_inner, w_total_ax]
          }

          sig = %KernelSig{
            args: in_args ++ [out_arg],
            params_len: length(pst.words) * 4,
            tg_multiple: 32,
            tg_max: @tg_size,
            grid_stride: true,
            idx32: false
          }

          in_params =
            inputs
            |> Enum.with_index()
            |> Enum.map(fn {inp, idx} ->
              in_t = Ops.msl_type!(inp.type)
              "    const device #{in_t} *arg#{idx} [[buffer(#{idx})]]"
            end)

          header_params =
            Enum.join(
              in_params ++
                [
                  "    device #{out_t} *out0 [[buffer(#{m})]]",
                  "    constant JitParams &p [[buffer(#{m + 1})]]",
                  "    uint gid [[thread_position_in_grid]]",
                  "    uint gsz [[threads_per_grid]]"
                ],
              ",\n"
            )

          len_decls =
            axis_words
            |> Enum.with_index()
            |> Enum.map(fn {w_ax, idx} -> "    const ulong c#{idx} = ulong(p.w#{w_ax});" end)

          off_decls =
            if m > 1 do
              1..(m - 1)//1
              |> Enum.map(fn idx ->
                if idx == 1 do
                  "    const ulong off1 = c0;"
                else
                  "    const ulong off#{idx} = off#{idx - 1} + c#{idx - 1};"
                end
              end)
            else
              []
            end

          branches =
            cast_exprs
            |> Enum.with_index()
            |> Enum.map(fn {cast_fn, idx} ->
              local_a = if idx == 0, do: "a_idx", else: "(a_idx - off#{idx})"
              load_val = cast_fn.("arg#{idx}[(o_idx * c#{idx} + #{local_a}) * inner + i_idx]")

              cond do
                m == 1 ->
                  """
                          if (a_idx < c0) {
                              out0[o] = #{load_val};
                          }
                  """
                  |> String.trim_trailing()

                idx == 0 ->
                  """
                          if (a_idx < off1) {
                              out0[o] = #{load_val};
                          }
                  """
                  |> String.trim_trailing()

                idx < m - 1 ->
                  """
                          else if (a_idx < off#{idx + 1}) {
                              out0[o] = #{load_val};
                          }
                  """
                  |> String.trim_trailing()

                true ->
                  """
                          else if (a_idx < off#{idx} + c#{idx}) {
                              out0[o] = #{load_val};
                          }
                  """
                  |> String.trim_trailing()
              end
            end)

          sum_axis_expr = if m == 1, do: "c0", else: "off#{m - 1} + c#{m - 1}"

          prelude = Prelude.emit(helper_state.helpers)
          params_struct = emit_params_struct(pst.words)

          body = """
          kernel void dfm_jit_concatenate(
          #{header_params}
          ) {
              const ulong outer = ulong(p.w#{w_outer});
              const ulong inner = ulong(p.w#{w_inner});
              const ulong total_axis = ulong(p.w#{w_total_ax});
          #{Enum.join(len_decls ++ off_decls, "\n")}
              const ulong sum_axis = #{sum_axis_expr};
              if (outer == 0ul || inner == 0ul || total_axis == 0ul || sum_axis != total_axis) return;
              const ulong stride_outer = total_axis * inner;
              const ulong total_elems = outer * stride_outer;
              for (ulong o = ulong(gid); o < total_elems; o += ulong(gsz)) {
                  const ulong o_idx = o / stride_outer;
                  const ulong rem0 = o - o_idx * stride_outer;
                  const ulong a_idx = rem0 / inner;
                  const ulong i_idx = rem0 - a_idx * inner;
          #{Enum.join(branches, "\n")}
              }
          }
          """

          source = IO.iodata_to_binary([prelude, "\n", params_struct, "\n", body])

          {:ok,
           %{
             source: source,
             entry: "dfm_jit_concatenate",
             entry_inplace: nil,
             sig: sig,
             tg: {@tg_size, 1, 1},
             params_layout: pst.words,
             grid_spec: {:grid_1d, st.size},
             meta: %{
               in_ids: Enum.map(inputs, & &1.id),
               out_ids: [st.out_node],
               alias_a: nil,
               alias_b: nil,
               extra_node_bytes: Map.get(st, :extra_node_bytes, %{})
             }
           }}
        end
    end
  end

  defp build_concat_casts(inputs, dst_type) do
    Enum.reduce_while(inputs, {:ok, [], %{helpers: MapSet.new()}}, fn inp, {:ok, fns, state} ->
      case Ops.emit_cast("__V__", inp.type, dst_type, state) do
        {:ok, template, state2} ->
          cast_fn = fn expr -> String.replace(template, "__V__", expr) end
          {:cont, {:ok, [cast_fn | fns], state2}}

        {:unsupported, reason} ->
          {:halt, {:unsupported, reason}}
      end
    end)
    |> case do
      {:ok, fns_rev, state} -> {:ok, Enum.reverse(fns_rev), state}
      err -> err
    end
  end

  defp has_concat_donation?(%IR{} = ir, st) do
    in_roots = MapSet.new(st.inputs, &alias_root(&1.id, ir.aliases))

    Enum.any?(ir.donations, fn {don_root, oid} ->
      oid == st.out_node and MapSet.member?(in_roots, don_root)
    end)
  end

  ## Shared Helpers

  defp alias_root(nid, aliases) do
    case Map.fetch(aliases, nid) do
      {:ok, {root, _off}} -> root
      :error -> nid
    end
  end

  defp new_param_state, do: %{words: []}

  defp alloc_fresh_word(spec, %{words: words} = pst) do
    idx = length(words)

    if idx >= @max_param_words do
      {:unsupported, :params_overflow}
    else
      {:ok, idx, %{pst | words: words ++ [spec]}}
    end
  end

  defp alloc_dim_words(exprs, pst) do
    Enum.reduce_while(exprs, {:ok, [], pst}, fn expr, {:ok, idxs, acc} ->
      case alloc_fresh_word({:dim, expr}, acc) do
        {:ok, idx, acc2} -> {:cont, {:ok, [idx | idxs], acc2}}
        {:unsupported, reason} -> {:halt, {:unsupported, reason}}
      end
    end)
    |> case do
      {:ok, idxs_rev, pst2} -> {:ok, Enum.reverse(idxs_rev), pst2}
      err -> err
    end
  end

  defp emit_params_struct(words) do
    fields =
      words
      |> Enum.with_index()
      |> Enum.map(fn {_w, idx} -> "    uint w#{idx};" end)

    """
    struct JitParams {
    #{Enum.join(fields, "\n")}
    };
    """
  end
end
