defmodule DarkFlameMaster.Codegen.MSL.Reduce do
  @moduledoc false

  alias DarkFlameMaster.Codegen.MSL.{Ops, Prelude}
  alias DarkFlameMaster.GPU.JIT.{IR, KernelSig}
  alias DarkFlameMaster.GPU.JIT.KernelSig.Arg
  alias DarkFlameMaster.{SymDim, Types}

  @supported_ops [:sum, :product, :reduce_max, :reduce_min, :all, :any]
  @max_param_words 32
  @tg_size 256

  @doc """
  Partitions a `:reduce` IR, returning `{:ok, []}` for statically empty outputs.
  """
  @spec partition_ir(IR.t()) :: {:ok, [IR.t()]} | {:unsupported, term()}
  def partition_ir(%IR{kind: :reduce, size: size} = ir) do
    if SymDim.static_eq?(size, 0) do
      {:ok, []}
    else
      {:ok, [ir]}
    end
  end

  def partition_ir(%IR{kind: kind}), do: {:unsupported, {:not_reduce, kind}}

  @doc """
  Lowers a `:reduce` IR into a Metal MSL kernel specification map covering all 6
  reduction ops (`:sum`, `:product`, `:reduce_max`, `:reduce_min`, `:all`, `:any`),
  optional fused unary prologue/epilogue chains, contiguous-suffix threadgroup-parallel
  reductions, general strided ND reductions, and empty-axis identity outputs.
  """
  @spec emit(IR.t()) :: {:ok, map()} | {:unsupported, term()}
  def emit(%IR{kind: :reduce, attrs: st} = ir) when is_map(st) do
    if SymDim.static_eq?(st.size, 0) do
      {:unsupported, :empty_reduce_output}
    else
      do_emit(ir, st)
    end
  end

  def emit(%IR{kind: kind}), do: {:unsupported, {:not_reduce, kind}}

  defp do_emit(%IR{} = ir, st) do
    op = st.op
    prologue = Map.get(st, :prologue)
    epilogue = Map.get(st, :epilogue)
    red_type = Map.get(st, :reduce_type, st.type)
    in_type = st.input_type
    out_type = st.type
    red_in_type = if(prologue, do: prologue.out_type, else: in_type)

    with :ok <- check_op_and_types(op, in_type, red_in_type, red_type, out_type),
         :ok <- check_no_active_donation(ir, st) do
      in_dims = Tuple.to_list(st.input_shape)
      rank = length(in_dims)
      red_axes = Enum.sort(st.axes)

      if not valid_axes?(red_axes, rank) do
        {:unsupported, {:invalid_reduce_axes, st.axes, rank}}
      else
        red_dims = Enum.map(red_axes, &Enum.at(in_dims, &1))
        red_size = Enum.reduce(red_dims, 1, &SymDim.mul(&2, &1))
        out_size = st.size

        if SymDim.static_eq?(red_size, 0) do
          emit_empty_reduce(ir, st, red_type, epilogue, out_size)
        else
          kept_axes = Enum.to_list(0..(rank - 1)//1) -- red_axes

          contiguous_suffix? =
            red_axes != [] and
              red_axes == Enum.to_list((rank - length(red_axes))..(rank - 1)//1)

          use_tg_parallel? =
            contiguous_suffix? and
              not (SymDim.static_int?(red_size) and red_size < 16 and
                     SymDim.static_int?(out_size) and out_size >= 64)

          if use_tg_parallel? do
            emit_tg_parallel(
              ir,
              st,
              in_type,
              red_in_type,
              red_type,
              out_type,
              prologue,
              epilogue,
              out_size,
              red_size
            )
          else
            emit_strided_nd(
              ir,
              st,
              in_dims,
              kept_axes,
              red_axes,
              contiguous_suffix?,
              in_type,
              red_in_type,
              red_type,
              out_type,
              prologue,
              epilogue,
              out_size,
              red_size
            )
          end
        end
      end
    end
  end

  ## Path 1: Statically Empty Reduction (`red_size == 0`)

  defp emit_empty_reduce(ir, st, red_type, epilogue, out_size) do
    state = %{helpers: MapSet.new()}

    with {:ok, empty_lit} <- reduce_empty_identity(st.op, red_type),
         {:ok, epi_fn, state} <-
           maybe_emit_unary_fn("dfm_reduce_epi", epilogue, st.out_shape, ir.all_nodes, state),
         {:ok, w_out, pst} <- alloc_dim_word(out_size, new_param_state()) do
      out_t = Ops.msl_type!(st.type)
      out_eb = Types.byte_width(st.type)
      out_expr = if epilogue, do: "dfm_reduce_epi(#{empty_lit})", else: empty_lit

      sig = %KernelSig{
        args: [
          %Arg{
            access: :write,
            full_write: true,
            elem_bytes: out_eb,
            const_elems: 1,
            align: out_eb,
            dyn_words: [w_out]
          }
        ],
        params_len: length(pst.words) * 4,
        tg_multiple: 32,
        tg_max: @tg_size,
        grid_stride: true,
        idx32: false
      }

      prelude = Prelude.emit(state.helpers)
      params_struct = emit_params_struct(pst.words)

      body = """
      kernel void dfm_jit_reduce_empty(
          device #{out_t} *out0 [[buffer(0)]],
          constant JitParams &p [[buffer(1)]],
          uint gid [[thread_position_in_grid]],
          uint gsz [[threads_per_grid]]
      ) {
          const ulong out_n = ulong(p.w#{w_out});
          const #{out_t} val = #{out_expr};
          for (ulong o = ulong(gid); o < out_n; o += ulong(gsz)) {
              out0[o] = val;
          }
      }
      """

      source = IO.iodata_to_binary([prelude, "\n", params_struct, "\n", epi_fn, body])

      {:ok,
       %{
         source: source,
         entry: "dfm_jit_reduce_empty",
         entry_inplace: nil,
         sig: sig,
         tg: {@tg_size, 1, 1},
         params_layout: pst.words,
         grid_spec: {:grid_1d, out_size},
         meta: %{
           in_ids: [],
           out_ids: [st.out_node],
           alias_a: nil,
           alias_b: nil
         }
       }}
    end
  end

  ## Path 2: Contiguous-Suffix Threadgroup-Parallel Reduction

  defp emit_tg_parallel(
         ir,
         st,
         in_type,
         red_in_type,
         red_type,
         out_type,
         prologue,
         epilogue,
         out_size,
         red_size
       ) do
    acc_type = reduce_acc_type(st.op, red_type)
    state = %{helpers: MapSet.new()}

    with {:ok, pro_fn, state} <-
           maybe_emit_unary_fn("dfm_reduce_pro", prologue, st.input_shape, ir.all_nodes, state),
         {:ok, epi_fn, state} <-
           maybe_emit_unary_fn("dfm_reduce_epi", epilogue, st.out_shape, ir.all_nodes, state),
         {:ok, empty_lit} <- reduce_empty_identity(st.op, red_type),
         {:ok, lane_id_lit} <- reduce_acc_identity(st.op, red_type, acc_type),
         {:ok, load_acc_expr, state} <-
           emit_elem_to_acc("raw_v", st.op, red_in_type, red_type, acc_type, state),
         {:ok, acc_to_red_expr} <- emit_acc_to_red("total_acc", st.op, acc_type, red_type),
         {:ok, simd_reduce_fn, state} <- emit_simd_reduce_helper(st.op, acc_type, state),
         {:ok, w_out, pst} <- alloc_fresh_word({:dim, out_size}, new_param_state()),
         {:ok, w_red, pst} <- alloc_fresh_word({:dim, red_size}, pst) do
      in_t = Ops.msl_type!(in_type)
      out_t = Ops.msl_type!(out_type)
      red_t = Ops.msl_type!(red_type)
      acc_t = Ops.msl_type!(acc_type)
      in_eb = Types.byte_width(in_type)
      out_eb = Types.byte_width(out_type)

      tx = choose_tg_size(red_size)
      combine_stmt = combine_expr(st.op, acc_type, "acc", "v")
      pro_call = if prologue, do: "dfm_reduce_pro(arg0[base + r])", else: "arg0[base + r]"
      epi_empty = if epilogue, do: "dfm_reduce_epi(#{empty_lit})", else: empty_lit
      epi_final = if epilogue, do: "dfm_reduce_epi(raw_out)", else: "raw_out"
      red_in_t = Ops.msl_type!(red_in_type)

      sig = %KernelSig{
        args: [
          %Arg{
            access: :read,
            full_write: false,
            elem_bytes: in_eb,
            const_elems: 1,
            align: in_eb,
            dyn_words: [w_out, w_red]
          },
          %Arg{
            access: :write,
            full_write: true,
            elem_bytes: out_eb,
            const_elems: 1,
            align: out_eb,
            dyn_words: [w_out]
          }
        ],
        params_len: length(pst.words) * 4,
        tg_multiple: 32,
        tg_max: tx,
        grid_stride: true,
        idx32: false
      }

      prelude = Prelude.emit(state.helpers)
      params_struct = emit_params_struct(pst.words)

      body = """
      kernel void dfm_jit_reduce_tg(
          const device #{in_t} *arg0 [[buffer(0)]],
          device #{out_t} *out0 [[buffer(1)]],
          constant JitParams &p [[buffer(2)]],
          uint tgpig [[threadgroup_position_in_grid]],
          uint ntg [[threadgroups_per_grid]],
          uint tid [[thread_index_in_threadgroup]],
          uint tg_sz [[threads_per_threadgroup]],
          uint lane [[thread_index_in_simdgroup]],
          uint sg_id [[simdgroup_index_in_threadgroup]],
          uint num_sg [[simdgroups_per_threadgroup]]
      ) {
          const ulong out_n = ulong(p.w#{w_out});
          const ulong red_n = ulong(p.w#{w_red});
          threadgroup #{acc_t} smem[32];
          for (ulong row = ulong(tgpig); row < out_n; row += ulong(ntg)) {
              if (red_n == 0ul) {
                  if (tid == 0u) {
                      out0[row] = #{epi_empty};
                  }
                  continue;
              }
              const ulong base = row * red_n;
              #{acc_t} acc = #{lane_id_lit};
              for (ulong r = ulong(tid); r < red_n; r += ulong(tg_sz)) {
                  #{red_in_t} raw_v = #{pro_call};
                  #{acc_t} v = #{load_acc_expr};
                  acc = #{combine_stmt};
              }
              acc = dfm_simd_reduce(acc);
              if (lane == 0u) {
                  smem[sg_id] = acc;
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              if (sg_id == 0u) {
                  #{acc_t} sg_val = (lane < num_sg) ? smem[lane] : (#{lane_id_lit});
                  #{acc_t} total_acc = dfm_simd_reduce(sg_val);
                  if (lane == 0u) {
                      #{red_t} raw_out = #{acc_to_red_expr};
                      out0[row] = #{epi_final};
                  }
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
          }
      }
      """

      source =
        IO.iodata_to_binary([
          prelude,
          "\n",
          params_struct,
          "\n",
          simd_reduce_fn,
          pro_fn,
          epi_fn,
          body
        ])

      {:ok,
       %{
         source: source,
         entry: "dfm_jit_reduce_tg",
         entry_inplace: nil,
         sig: sig,
         tg: {tx, 1, 1},
         params_layout: pst.words,
         grid_spec: {:rows, out_size},
         meta: %{
           in_ids: [st.input],
           out_ids: [st.out_node],
           alias_a: nil,
           alias_b: nil
         }
       }}
    end
  end

  ## Path 3: General Strided ND Reduction (and Small Static Contiguous)

  defp emit_strided_nd(
         ir,
         st,
         in_dims,
         kept_axes,
         red_axes,
         contiguous_suffix?,
         in_type,
         red_in_type,
         red_type,
         out_type,
         prologue,
         epilogue,
         out_size,
         red_size
       ) do
    acc_type = reduce_acc_type(st.op, red_type)
    in_strides = Types.row_major_strides(st.input_shape)
    kept_dims = Enum.map(kept_axes, &Enum.at(in_dims, &1))
    kept_strides = Types.row_major_strides(List.to_tuple(kept_dims))
    red_dims = Enum.map(red_axes, &Enum.at(in_dims, &1))
    red_strides = Types.row_major_strides(List.to_tuple(red_dims))

    init_state = %{helpers: MapSet.new(), pst: new_param_state()}

    with {:ok, w_out, pst} <- alloc_fresh_word({:dim, out_size}, init_state.pst),
         {:ok, w_red, pst} <- alloc_fresh_word({:dim, red_size}, pst) do
      state = %{init_state | pst: pst}

      with {:ok, pro_fn, state} <-
             maybe_emit_unary_fn("dfm_reduce_pro", prologue, st.input_shape, ir.all_nodes, state),
           {:ok, epi_fn, state} <-
             maybe_emit_unary_fn("dfm_reduce_epi", epilogue, st.out_shape, ir.all_nodes, state),
           {:ok, empty_lit} <- reduce_empty_identity(st.op, red_type),
           {:ok, lane_id_lit} <- reduce_acc_identity(st.op, red_type, acc_type),
           {:ok, load_acc_expr, state} <-
             emit_elem_to_acc("raw_v", st.op, red_in_type, red_type, acc_type, state),
           {:ok, acc_to_red_expr} <- emit_acc_to_red("acc", st.op, acc_type, red_type),
           {:ok, base_expr, elem_idx_expr, state} <-
             emit_nd_index_exprs(
               contiguous_suffix?,
               kept_axes,
               kept_dims,
               kept_strides,
               red_axes,
               red_dims,
               red_strides,
               in_strides,
               w_red,
               state
             ) do
        state =
          if st.op in [:reduce_max, :reduce_min] and Ops.float_type?(red_type) do
            %{state | helpers: MapSet.put(state.helpers, :fmax_fmin)}
          else
            state
          end

        in_t = Ops.msl_type!(in_type)
        out_t = Ops.msl_type!(out_type)
        red_t = Ops.msl_type!(red_type)
        acc_t = Ops.msl_type!(acc_type)
        red_in_t = Ops.msl_type!(red_in_type)
        in_eb = Types.byte_width(in_type)
        out_eb = Types.byte_width(out_type)
        combine_stmt = combine_expr(st.op, acc_type, "acc", "v")
        pro_call = if prologue, do: "dfm_reduce_pro(arg0[idx])", else: "arg0[idx]"
        epi_empty = if epilogue, do: "dfm_reduce_epi(#{empty_lit})", else: empty_lit
        epi_final = if epilogue, do: "dfm_reduce_epi(raw_out)", else: "raw_out"

        sig = %KernelSig{
          args: [
            %Arg{
              access: :read,
              full_write: false,
              elem_bytes: in_eb,
              const_elems: 1,
              align: in_eb,
              dyn_words: [w_out, w_red]
            },
            %Arg{
              access: :write,
              full_write: true,
              elem_bytes: out_eb,
              const_elems: 1,
              align: out_eb,
              dyn_words: [w_out]
            }
          ],
          params_len: length(state.pst.words) * 4,
          tg_multiple: 32,
          tg_max: @tg_size,
          grid_stride: true,
          idx32: false
        }

        prelude = Prelude.emit(state.helpers)
        params_struct = emit_params_struct(state.pst.words)

        body = """
        kernel void dfm_jit_reduce_nd(
            const device #{in_t} *arg0 [[buffer(0)]],
            device #{out_t} *out0 [[buffer(1)]],
            constant JitParams &p [[buffer(2)]],
            uint gid [[thread_position_in_grid]],
            uint gsz [[threads_per_grid]]
        ) {
            const ulong out_n = ulong(p.w#{w_out});
            const ulong red_n = ulong(p.w#{w_red});
            if (red_n == 0ul) {
                const #{out_t} empty_val = #{epi_empty};
                for (ulong o = ulong(gid); o < out_n; o += ulong(gsz)) {
                    out0[o] = empty_val;
                }
                return;
            }
        #{emit_nonzero_guard(state.pst.nonzero_words)}    const ulong in_n = out_n * red_n;
            for (ulong o = ulong(gid); o < out_n; o += ulong(gsz)) {
                const ulong base = #{base_expr};
                #{acc_t} acc = #{lane_id_lit};
                for (ulong r = 0ul; r < red_n; r++) {
                    const ulong idx = #{elem_idx_expr};
                    if (idx >= in_n) return;
                    #{red_in_t} raw_v = #{pro_call};
                    #{acc_t} v = #{load_acc_expr};
                    acc = #{combine_stmt};
                }
                #{red_t} raw_out = #{acc_to_red_expr};
                out0[o] = #{epi_final};
            }
        }
        """

        source = IO.iodata_to_binary([prelude, "\n", params_struct, "\n", pro_fn, epi_fn, body])

        {:ok,
         %{
           source: source,
           entry: "dfm_jit_reduce_nd",
           entry_inplace: nil,
           sig: sig,
           tg: {@tg_size, 1, 1},
           params_layout: state.pst.words,
           grid_spec: {:grid_1d, out_size},
           meta: %{
             in_ids: [st.input],
             out_ids: [st.out_node],
             alias_a: nil,
             alias_b: nil
           }
         }}
      end
    end
  end

  defp emit_nd_index_exprs(
         true,
         _kept_axes,
         _kept_dims,
         _kept_strides,
         _red_axes,
         _red_dims,
         _red_strides,
         _in_strides,
         w_red,
         state
       ) do
    {:ok, "o * ulong(p.w#{w_red})", "base + r", state}
  end

  defp emit_nd_index_exprs(
         false,
         kept_axes,
         kept_dims,
         kept_strides,
         red_axes,
         red_dims,
         red_strides,
         in_strides,
         _w_red,
         state
       ) do
    dim_ctx = %{
      dim_u64: fn expr, st ->
        with {:ok, expr_str, pst} <- dim_u64_expr(expr, st.pst) do
          {:ok, expr_str, %{st | pst: pst}}
        end
      end,
      div_dim_u64: fn expr, st ->
        with {:ok, expr_str, pst} <- div_dim_u64_expr(expr, st.pst) do
          {:ok, expr_str, %{st | pst: pst}}
        end
      end
    }

    with {:ok, base_expr, state} <-
           emit_axes_offset("o", kept_axes, kept_dims, kept_strides, in_strides, dim_ctx, state),
         {:ok, red_off_expr, state} <-
           emit_red_offset(red_axes, red_dims, red_strides, in_strides, dim_ctx, state) do
      elem_idx =
        case red_off_expr do
          "0ul" -> "base"
          expr -> "base + (#{expr})"
        end

      {:ok, base_expr, elem_idx, state}
    end
  end

  defp emit_red_offset([], _red_dims, _red_strides, _in_strides, _ctx, state) do
    {:ok, "0ul", state}
  end

  defp emit_red_offset([ax], _red_dims, _red_strides, in_strides, ctx, state) do
    s = Enum.at(in_strides, ax)

    if SymDim.static_eq?(s, 1) do
      {:ok, "r", state}
    else
      with {:ok, s_e, state} <- ctx.dim_u64.(s, state) do
        {:ok, "(r * (#{s_e}))", state}
      end
    end
  end

  defp emit_red_offset(red_axes, red_dims, red_strides, in_strides, ctx, state) do
    emit_axes_offset("r", red_axes, red_dims, red_strides, in_strides, ctx, state)
  end

  defp emit_axes_offset(idx_var, axes, dims, strides, in_strides, ctx, state) do
    axes
    |> Enum.with_index()
    |> Enum.reduce_while({:ok, [], state}, fn {ax, pos}, {:ok, terms, st} ->
      case Ops.emit_coord_u64(idx_var, pos, dims, strides, ctx, st) do
        {:ok, "0ul", st} ->
          {:cont, {:ok, terms, st}}

        {:ok, coord, st} ->
          s = Enum.at(in_strides, ax)

          if SymDim.static_eq?(s, 1) do
            {:cont, {:ok, [coord | terms], st}}
          else
            case ctx.dim_u64.(s, st) do
              {:ok, s_e, st} ->
                {:cont, {:ok, ["((#{coord}) * (#{s_e}))" | terms], st}}

              {:unsupported, reason} ->
                {:halt, {:unsupported, reason}}
            end
          end

        {:unsupported, reason} ->
          {:halt, {:unsupported, reason}}
      end
    end)
    |> case do
      {:ok, [], st} -> {:ok, "0ul", st}
      {:ok, terms, st} -> {:ok, terms |> Enum.reverse() |> Enum.join(" + "), st}
      {:unsupported, reason} -> {:unsupported, reason}
    end
  end

  ## Unary Prologue / Epilogue Chain Emission

  defp maybe_emit_unary_fn(_name, nil, _in_shape, _all_nodes, state), do: {:ok, "", state}

  defp maybe_emit_unary_fn(fn_name, chain, in_shape, all_nodes, state) when is_map(chain) do
    if not Ops.supported_type?(chain.in_type) or not Ops.supported_type?(chain.out_type) do
      {:unsupported, {:unsupported_unary_chain_type, chain.in_type, chain.out_type}}
    else
      in_id = chain.in_node
      out_id = chain.out_node
      nodes = chain.nodes
      scope_ids = MapSet.new(nodes, & &1.id)

      chain_all_nodes =
        all_nodes
        |> Map.merge(Map.new(nodes, &{&1.id, &1}))
        |> Map.put_new(in_id, %{id: in_id, op: :arg, type: chain.in_type, shape: in_shape})

      in_t = Ops.msl_type!(chain.in_type)
      out_t = Ops.msl_type!(chain.out_type)

      nodes
      |> Enum.with_index()
      |> Enum.reduce_while({:ok, [], %{}, state}, fn {node, idx}, {:ok, stmts, vmap, st} ->
        ctx = %{
          scope_ids: scope_ids,
          ref_fn: fn cid ->
            cond do
              cid == in_id -> "x"
              Map.has_key?(vmap, cid) -> Map.fetch!(vmap, cid)
              true -> throw({:reduce_chain_err, {:missing_chain_ref, cid}})
            end
          end,
          bcast_ref_fn: fn _nid -> "x" end,
          dim_u64: fn _expr, _s -> {:unsupported, :dim_in_reduce_chain} end,
          alloc_sym_i64: fn _expr, _s -> {:unsupported, :sym_const_in_reduce_chain} end,
          idx_var: "0ul"
        }

        try do
          case Ops.emit_node_expr(node, chain_all_nodes, ctx, st) do
            {:ok, expr, st2} ->
              vname = "u#{idx}"
              nt = Ops.msl_type!(node.type)
              stmt = "    #{nt} #{vname} = #{expr};"
              {:cont, {:ok, [stmt | stmts], Map.put(vmap, node.id, vname), st2}}

            {:unsupported, reason} ->
              {:halt, {:unsupported, reason}}
          end
        catch
          :throw, {:reduce_chain_err, reason} ->
            {:halt, {:unsupported, reason}}
        end
      end)
      |> case do
        {:ok, stmts_rev, vmap, st} ->
          ret_var = if out_id == in_id, do: "x", else: Map.get(vmap, out_id)

          if is_nil(ret_var) do
            {:unsupported, {:missing_chain_out, out_id}}
          else
            fn_src = """
            static inline #{out_t} #{fn_name}(#{in_t} x) {
            #{stmts_rev |> Enum.reverse() |> Enum.join("\n")}
                return #{ret_var};
            }

            """

            {:ok, fn_src, st}
          end

        {:unsupported, reason} ->
          {:unsupported, reason}
      end
    end
  end

  ## Accumulator, Conversion, Identity & SIMD Helpers

  defp reduce_acc_type(op, _red_type) when op in [:all, :any], do: {:u, 32}

  defp reduce_acc_type(op, type) when op in [:sum, :product] do
    cond do
      Ops.float_type?(type) -> {:f, 32}
      type in [{:s, 64}, {:u, 64}] -> {:u, 64}
      true -> {:u, 32}
    end
  end

  defp reduce_acc_type(op, type) when op in [:reduce_max, :reduce_min] do
    cond do
      Ops.float_type?(type) -> {:f, 32}
      type == {:s, 64} -> {:s, 64}
      type == {:u, 64} -> {:u, 64}
      Ops.signed_int?(type) -> {:s, 32}
      true -> {:u, 32}
    end
  end

  defp emit_elem_to_acc(expr, op, red_in_type, _red_type, _acc_type, state)
       when op in [:all, :any] do
    if Ops.float_type?(red_in_type) do
      f = if red_in_type == {:f, 32}, do: expr, else: "float(#{expr})"
      {:ok, "((#{f} != 0.0f) ? 1u : 0u)", state}
    else
      t = Ops.msl_type!(red_in_type)
      {:ok, "((#{expr} != #{t}(0)) ? 1u : 0u)", state}
    end
  end

  defp emit_elem_to_acc(expr, op, red_in_type, red_type, acc_type, state) do
    with {:ok, red_expr, state} <- Ops.emit_cast(expr, red_in_type, red_type, state) do
      acc_expr =
        cond do
          red_type == acc_type ->
            red_expr

          Ops.float_type?(red_type) and acc_type == {:f, 32} ->
            "float(#{red_expr})"

          op in [:sum, :product] and Ops.signed_int?(red_type) and acc_type == {:u, 32} ->
            "as_type<uint32_t>(int32_t(#{red_expr}))"

          op in [:sum, :product] and Ops.unsigned_int?(red_type) and acc_type == {:u, 32} ->
            "uint32_t(#{red_expr})"

          op in [:sum, :product] and red_type == {:s, 64} and acc_type == {:u, 64} ->
            "as_type<uint64_t>(#{red_expr})"

          Ops.signed_int?(red_type) and acc_type == {:s, 32} ->
            "int32_t(#{red_expr})"

          Ops.unsigned_int?(red_type) and acc_type == {:u, 32} ->
            "uint32_t(#{red_expr})"
        end

      {:ok, acc_expr, state}
    end
  end

  defp emit_acc_to_red(var, op, _acc_type, _red_type) when op in [:all, :any] do
    {:ok, "uint8_t(#{var} != 0u ? 1u : 0u)"}
  end

  defp emit_acc_to_red(var, _op, acc_type, acc_type), do: {:ok, var}

  defp emit_acc_to_red(var, _op, {:f, 32}, {:f, 16}), do: {:ok, "half(#{var})"}
  defp emit_acc_to_red(var, _op, {:f, 32}, {:bf, 16}), do: {:ok, "bfloat(#{var})"}
  defp emit_acc_to_red(var, _op, {:u, 32}, {:s, 8}), do: {:ok, "as_type<int8_t>(uint8_t(#{var}))"}

  defp emit_acc_to_red(var, _op, {:u, 32}, {:s, 16}),
    do: {:ok, "as_type<int16_t>(uint16_t(#{var}))"}

  defp emit_acc_to_red(var, _op, {:u, 32}, {:s, 32}), do: {:ok, "as_type<int32_t>(#{var})"}
  defp emit_acc_to_red(var, _op, {:u, 64}, {:s, 64}), do: {:ok, "as_type<int64_t>(#{var})"}
  defp emit_acc_to_red(var, _op, {:u, 32}, {:u, 8}), do: {:ok, "uint8_t(#{var})"}
  defp emit_acc_to_red(var, _op, {:u, 32}, {:u, 16}), do: {:ok, "uint16_t(#{var})"}
  defp emit_acc_to_red(var, _op, {:s, 32}, {:s, 8}), do: {:ok, "int8_t(#{var})"}
  defp emit_acc_to_red(var, _op, {:s, 32}, {:s, 16}), do: {:ok, "int16_t(#{var})"}

  defp emit_acc_to_red(_var, op, acc_type, red_type) do
    {:unsupported, {:acc_to_red_mismatch, op, acc_type, red_type}}
  end

  defp reduce_acc_identity(:sum, _red_type, {:f, 32}), do: {:ok, "(-0.0f)"}
  defp reduce_acc_identity(:sum, _red_type, {:u, 32}), do: {:ok, "0u"}
  defp reduce_acc_identity(:sum, _red_type, {:u, 64}), do: {:ok, "0ul"}
  defp reduce_acc_identity(:product, _red_type, {:f, 32}), do: {:ok, "1.0f"}
  defp reduce_acc_identity(:product, _red_type, {:u, 32}), do: {:ok, "1u"}
  defp reduce_acc_identity(:product, _red_type, {:u, 64}), do: {:ok, "1ul"}
  defp reduce_acc_identity(:all, _red_type, {:u, 32}), do: {:ok, "1u"}
  defp reduce_acc_identity(:any, _red_type, {:u, 32}), do: {:ok, "0u"}
  defp reduce_acc_identity(:reduce_max, _red_type, {:f, 32}), do: {:ok, "(-INFINITY)"}
  defp reduce_acc_identity(:reduce_min, _red_type, {:f, 32}), do: {:ok, "INFINITY"}
  defp reduce_acc_identity(:reduce_max, {:s, 8}, {:s, 32}), do: {:ok, "int32_t(-128)"}
  defp reduce_acc_identity(:reduce_max, {:s, 16}, {:s, 32}), do: {:ok, "int32_t(-32768)"}

  defp reduce_acc_identity(:reduce_max, {:s, 32}, {:s, 32}),
    do: {:ok, "as_type<int32_t>(0x80000000u)"}

  defp reduce_acc_identity(:reduce_max, {:s, 64}, {:s, 64}),
    do: {:ok, "as_type<int64_t>(0x8000000000000000ul)"}

  defp reduce_acc_identity(:reduce_max, {:u, _}, {:u, 32}), do: {:ok, "0u"}
  defp reduce_acc_identity(:reduce_max, {:u, 64}, {:u, 64}), do: {:ok, "0ul"}
  defp reduce_acc_identity(:reduce_min, {:s, 8}, {:s, 32}), do: {:ok, "int32_t(127)"}
  defp reduce_acc_identity(:reduce_min, {:s, 16}, {:s, 32}), do: {:ok, "int32_t(32767)"}
  defp reduce_acc_identity(:reduce_min, {:s, 32}, {:s, 32}), do: {:ok, "int32_t(2147483647)"}

  defp reduce_acc_identity(:reduce_min, {:s, 64}, {:s, 64}),
    do: {:ok, "as_type<int64_t>(0x7ffffffffffffffful)"}

  defp reduce_acc_identity(:reduce_min, {:u, 8}, {:u, 32}), do: {:ok, "255u"}
  defp reduce_acc_identity(:reduce_min, {:u, 16}, {:u, 32}), do: {:ok, "65535u"}
  defp reduce_acc_identity(:reduce_min, {:u, 32}, {:u, 32}), do: {:ok, "0xFFFFFFFFu"}
  defp reduce_acc_identity(:reduce_min, {:u, 64}, {:u, 64}), do: {:ok, "0xFFFFFFFFFFFFFFFFul"}

  defp reduce_empty_identity(op, type) do
    res =
      case op do
        :sum -> Ops.format_literal(0, type)
        :product -> Ops.format_literal(1, type)
        :all -> {:ok, "uint8_t(1u)"}
        :any -> {:ok, "uint8_t(0u)"}
        :reduce_max -> reduce_max_identity_lit(type)
        :reduce_min -> reduce_min_identity_lit(type)
      end

    case res do
      {:ok, lit} -> {:ok, lit}
      :unsupported -> {:unsupported, {:reduce_identity, op, type}}
    end
  end

  defp reduce_max_identity_lit(type) do
    cond do
      Ops.float_type?(type) -> Ops.format_literal(:neg_infinity, type)
      Ops.unsigned_int?(type) -> Ops.format_literal(0, type)
      type == {:s, 8} -> Ops.format_literal(-128, type)
      type == {:s, 16} -> Ops.format_literal(-32_768, type)
      type == {:s, 32} -> Ops.format_literal(-2_147_483_648, type)
      type == {:s, 64} -> Ops.format_literal(-9_223_372_036_854_775_808, type)
      true -> :unsupported
    end
  end

  defp reduce_min_identity_lit(type) do
    cond do
      Ops.float_type?(type) -> Ops.format_literal(:infinity, type)
      type == {:u, 8} -> Ops.format_literal(255, type)
      type == {:u, 16} -> Ops.format_literal(65_535, type)
      type == {:u, 32} -> Ops.format_literal(4_294_967_295, type)
      type == {:u, 64} -> Ops.format_literal(18_446_744_073_709_551_615, type)
      type == {:s, 8} -> Ops.format_literal(127, type)
      type == {:s, 16} -> Ops.format_literal(32_767, type)
      type == {:s, 32} -> Ops.format_literal(2_147_483_647, type)
      type == {:s, 64} -> Ops.format_literal(9_223_372_036_854_775_807, type)
      true -> :unsupported
    end
  end

  defp combine_expr(:sum, _acc_type, a, b), do: "(#{a} + #{b})"
  defp combine_expr(:product, _acc_type, a, b), do: "(#{a} * #{b})"
  defp combine_expr(:all, _acc_type, a, b), do: "(#{a} & #{b})"
  defp combine_expr(:any, _acc_type, a, b), do: "(#{a} | #{b})"
  defp combine_expr(:reduce_max, {:f, 32}, a, b), do: "dfm_fmax_f32(#{a}, #{b})"
  defp combine_expr(:reduce_min, {:f, 32}, a, b), do: "dfm_fmin_f32(#{a}, #{b})"
  defp combine_expr(:reduce_max, _acc_type, a, b), do: "max(#{a}, #{b})"
  defp combine_expr(:reduce_min, _acc_type, a, b), do: "min(#{a}, #{b})"

  defp emit_simd_reduce_helper(:sum, acc_type, state) when acc_type in [{:f, 32}, {:u, 32}] do
    t = Ops.msl_type!(acc_type)

    src = """
    static inline #{t} dfm_simd_reduce(#{t} v) {
        return simd_sum(v);
    }

    """

    {:ok, src, state}
  end

  defp emit_simd_reduce_helper(op, acc_type, state) do
    t = Ops.msl_type!(acc_type)

    state =
      if op in [:reduce_max, :reduce_min] and acc_type == {:f, 32} do
        %{state | helpers: MapSet.put(state.helpers, :fmax_fmin)}
      else
        state
      end

    {shfl_call, state} =
      case acc_type do
        {:u, 64} ->
          {"dfm_shfl_down_u64(v, offset)", %{state | helpers: MapSet.put(state.helpers, :shfl64)}}

        {:s, 64} ->
          {"dfm_shfl_down_s64(v, offset)", %{state | helpers: MapSet.put(state.helpers, :shfl64)}}

        _ ->
          {"simd_shuffle_down(v, offset)", state}
      end

    comb = combine_expr(op, acc_type, "v", "other")

    src = """
    static inline #{t} dfm_simd_reduce(#{t} v) {
        for (uint offset = 16u; offset > 0u; offset >>= 1u) {
            #{t} other = #{shfl_call};
            v = #{comb};
        }
        return v;
    }

    """

    {:ok, src, state}
  end

  defp choose_tg_size(red_size) do
    if SymDim.static_int?(red_size) do
      cond do
        red_size <= 32 -> 32
        red_size <= 64 -> 64
        red_size <= 128 -> 128
        true -> @tg_size
      end
    else
      @tg_size
    end
  end

  ## Validation & Param Helpers

  defp check_op_and_types(op, in_type, red_in_type, red_type, out_type) do
    cond do
      op not in @supported_ops ->
        {:unsupported, {:unsupported_reduce_op, op}}

      not (Ops.supported_type?(in_type) and Ops.supported_type?(red_in_type) and
             Ops.supported_type?(red_type) and Ops.supported_type?(out_type)) ->
        {:unsupported, {:unsupported_reduce_dtype, {in_type, red_in_type, red_type, out_type}}}

      op in [:all, :any] and red_type != {:u, 8} ->
        {:unsupported, {:invalid_logical_reduce_type, op, red_type}}

      true ->
        :ok
    end
  end

  defp check_no_active_donation(%IR{} = ir, st) do
    in_root = alias_root(st.input, ir.aliases)

    conflict? =
      Enum.any?(ir.donations, fn {don_root, oid} ->
        oid == st.out_node and don_root == in_root
      end)

    if conflict?, do: {:unsupported, :reduce_donation_unsupported}, else: :ok
  end

  defp valid_axes?(axes, rank) do
    is_list(axes) and length(axes) == length(Enum.uniq(axes)) and
      Enum.all?(axes, &(is_integer(&1) and &1 >= 0 and &1 < rank))
  end

  defp alias_root(nid, aliases) do
    case Map.fetch(aliases, nid) do
      {:ok, {root, _off}} -> root
      :error -> nid
    end
  end

  defp new_param_state, do: %{words: [], index: %{}, nonzero_words: MapSet.new()}

  defp alloc_dim_word(expr, pst), do: alloc_word({:dim, expr}, pst)

  defp alloc_fresh_word(spec, %{words: words, index: index} = pst) do
    idx = length(words)

    if idx >= @max_param_words do
      {:unsupported, :params_overflow}
    else
      {:ok, idx, %{pst | words: words ++ [spec], index: Map.put_new(index, spec, idx)}}
    end
  end

  defp alloc_word(spec, %{words: words, index: index} = pst) do
    case Map.fetch(index, spec) do
      {:ok, idx} ->
        {:ok, idx, pst}

      :error ->
        idx = length(words)

        if idx >= @max_param_words do
          {:unsupported, :params_overflow}
        else
          {:ok, idx, %{pst | words: words ++ [spec], index: Map.put(index, spec, idx)}}
        end
    end
  end

  defp dim_u64_expr(expr, pst) do
    if SymDim.static_int?(expr) do
      if expr >= 0 do
        {:ok, "#{expr}ul", pst}
      else
        {:unsupported, {:negative_static_dim, expr}}
      end
    else
      with {:ok, idx, pst} <- alloc_dim_word(expr, pst) do
        {:ok, "ulong(p.w#{idx})", pst}
      end
    end
  end

  defp div_dim_u64_expr(expr, pst) do
    if SymDim.static_int?(expr) do
      if expr > 0 do
        {:ok, "#{expr}ul", pst}
      else
        {:unsupported, {:non_positive_static_divisor, expr}}
      end
    else
      with {:ok, idx, pst} <- alloc_dim_word(expr, pst) do
        pst = %{pst | nonzero_words: MapSet.put(pst.nonzero_words, idx)}
        {:ok, "ulong(p.w#{idx})", pst}
      end
    end
  end

  defp emit_nonzero_guard(word_set) do
    case word_set |> MapSet.to_list() |> Enum.sort() do
      [] ->
        ""

      idxs ->
        cond_str = Enum.map_join(idxs, " || ", &"p.w#{&1} == 0u")
        "    if (#{cond_str}) return;\n"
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
