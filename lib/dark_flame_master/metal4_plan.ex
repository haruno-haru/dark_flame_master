defmodule DarkFlameMaster.Metal4Plan do
  @moduledoc false

  alias DarkFlameMaster.{Donation, GPU, Graph, NIF, SymDim}
  alias DarkFlameMaster.GPU.JIT
  alias DarkFlameMaster.GPU.JIT.Kernel, as: JitKernel
  alias DarkFlameMaster.Metal4Plan.{ABI, DecodePeephole, Liveness, Lower, MoePeephole, Peephole}

  defstruct [
    :ops,
    :node_bytes,
    :input_slots,
    :output_primary,
    :output_bytes,
    :output_copies,
    :aliases,
    :scratch_intervals,
    :fast_nax_ok?,
    :staged_w4_ok?,
    :prefill_nax_ok?,
    :apple11?,
    :metal41_ok?,
    :persistent_tg_128,
    :gpu_core_count,
    :static_encoded,
    jit_kernels: [],
    jit_metas: [],
    jit_refs: []
  ]

  @type t :: %__MODULE__{}

  @spec bridge_info() :: map()
  def bridge_info do
    try do
      case NIF.gpu_metal4_bridge_info() do
        info when is_map(info) -> info
        _ -> %{}
      end
    rescue
      _ -> %{}
    catch
      _, _ -> %{}
    end
  end

  @spec bridge_enabled?() :: boolean()
  def bridge_enabled? do
    Map.get(bridge_info(), :enabled, false) == true
  end

  @spec compile(Graph.t(), keyword()) ::
          {:ok, t()} | :unsupported | {:transient_error, term()}
  def compile(%Graph{} = graph, opts \\ []) do
    input_slots =
      Map.new(graph.inputs, fn inp -> {inp.node_id, inp.slot} end)

    {output_primary, output_dups} =
      graph.outputs
      |> Enum.with_index()
      |> Enum.reduce({%{}, []}, fn {out, slot}, {prim, dups} ->
        case Map.fetch(prim, out.node_id) do
          :error -> {Map.put(prim, out.node_id, slot), dups}
          {:ok, first_slot} -> {prim, [{first_slot, slot, out.bytes} | dups]}
        end
      end)

    node_bytes =
      Map.new(graph.nodes, fn {nid, node} ->
        {nid, ABI.node_byte_size_expr(node)}
      end)

    gpu_jit = Keyword.get(opts, :gpu_jit, :auto)
    donated_by_out = build_donated_by_out(graph)

    lower_opts = [
      gpu_jit: gpu_jit,
      donated_by_out: donated_by_out,
      output_ids: MapSet.new(Map.keys(output_primary))
    ]

    with {:ok, aliases, ops} <-
           Lower.lower_stages(graph.stages, graph.nodes, input_slots, lower_opts) do
      node_bytes =
        Enum.reduce(ops, node_bytes, fn
          {:jit, %{extra_node_bytes: extra}}, acc when is_map(extra) and map_size(extra) > 0 ->
            Map.merge(acc, extra)

          _, acc ->
            acc
        end)

      # Outputs that are directly inputs or view_aliases need a copy (skipped if donated)
      producer_set =
        ops
        |> Enum.flat_map(&Liveness.op_defs/1)
        |> MapSet.new()

      output_copies =
        graph.outputs
        |> Enum.with_index()
        |> Enum.flat_map(fn {out, out_slot} ->
          nid = out.node_id

          cond do
            Map.fetch!(output_primary, nid) != out_slot ->
              []

            MapSet.member?(producer_set, nid) ->
              []

            Map.has_key?(aliases, nid) or Map.has_key?(input_slots, nid) ->
              [{nid, out_slot, out.bytes}]

            true ->
              []
          end
        end)

      all_ops =
        ops ++
          Enum.map(output_copies, fn {src_nid, out_slot, bytes_expr} ->
            {:copy_to_out, src_nid, out_slot, bytes_expr}
          end) ++
          Enum.map(Enum.reverse(output_dups), fn {src_out_slot, dst_out_slot, bytes_expr} ->
            {:copy_out_to_out, src_out_slot, dst_out_slot, bytes_expr}
          end)

      # Verify every nonempty graph output is either produced or copied
      covered_outs =
        MapSet.union(
          producer_set,
          MapSet.new(output_copies, &elem(&1, 0))
        )

      all_outs_covered? =
        Enum.all?(Map.keys(output_primary), fn nid ->
          MapSet.member?(covered_outs, nid) or
            SymDim.static_eq?(Map.fetch!(node_bytes, nid), 0)
        end)

      if not all_outs_covered? do
        :unsupported
      else
        info =
          if Keyword.has_key?(opts, :staged_w4_ok) and Keyword.has_key?(opts, :prefill_nax_ok) and
               Keyword.has_key?(opts, :apple11) and Keyword.has_key?(opts, :metal41_ok) and
               Keyword.has_key?(opts, :persistent_tg_128) and
               Keyword.has_key?(opts, :gpu_core_count) do
            nil
          else
            bridge_info()
          end

        default_cap = fn key ->
          if is_map(info) and Map.get(info, :context_ready, false) do
            Map.get(info, key, Map.get(info, :fast_nax_ok, false)) == true
          else
            true
          end
        end

        staged_w4_ok? =
          cond do
            Keyword.has_key?(opts, :staged_w4_ok) -> Keyword.get(opts, :staged_w4_ok) == true
            Keyword.has_key?(opts, :fast_nax_ok) -> Keyword.get(opts, :fast_nax_ok) == true
            true -> default_cap.(:staged_w4_ok)
          end

        fused_ops =
          all_ops
          |> Peephole.fuse_cast_gemm_ops(input_slots, output_primary, aliases, donated_by_out)
          |> Peephole.fuse_gemv_ops(input_slots, output_primary, aliases, donated_by_out)
          |> then(fn cur_ops ->
            if staged_w4_ok? do
              Peephole.fuse_qmm_nax_gmix_ops(
                cur_ops,
                input_slots,
                output_primary,
                aliases,
                donated_by_out
              )
            else
              cur_ops
            end
          end)
          |> DecodePeephole.fuse_swiglu_aux_ops(
            input_slots,
            output_primary,
            aliases,
            donated_by_out
          )
          |> MoePeephole.fuse_moe_decode_ops(input_slots, output_primary, aliases, donated_by_out)
          |> Peephole.fuse_bcast_gated_add_rms_norm_ops(
            input_slots,
            output_primary,
            aliases,
            donated_by_out
          )
          |> MoePeephole.fuse_moe_combine_shared_hc_ops(
            input_slots,
            output_primary,
            aliases,
            donated_by_out
          )
          |> MoePeephole.co_schedule_topk_siblings(aliases, donated_by_out)
          |> Peephole.fuse_gated_delta_norm_ops(
            input_slots,
            output_primary,
            aliases,
            donated_by_out
          )
          |> MoePeephole.attach_moe_route_plans(
            input_slots,
            output_primary,
            aliases,
            donated_by_out
          )

        {indexed_ops, jit_kernels} = index_jit_ops(fused_ops)

        with {:ok, jit_refs, jit_metas} <- compile_jit_kernels(jit_kernels, opts, gpu_jit) do
          scratch_intervals =
            Liveness.compute_scratch_intervals(indexed_ops, input_slots, output_primary, aliases)

          prefill_nax_ok? =
            cond do
              Keyword.has_key?(opts, :prefill_nax_ok) ->
                Keyword.get(opts, :prefill_nax_ok) == true

              Keyword.has_key?(opts, :fast_nax_ok) ->
                Keyword.get(opts, :fast_nax_ok) == true

              true ->
                default_cap.(:prefill_nax_ok)
            end

          apple11? =
            if Keyword.has_key?(opts, :apple11) do
              Keyword.get(opts, :apple11) == true
            else
              is_map(info) and Map.get(info, :apple11, false) == true
            end

          metal41_ok? =
            if Keyword.has_key?(opts, :metal41_ok) do
              Keyword.get(opts, :metal41_ok) == true
            else
              is_map(info) and Map.get(info, :metal41_ok, false) == true
            end

          persistent_tg_128 =
            if Keyword.has_key?(opts, :persistent_tg_128) do
              case Keyword.get(opts, :persistent_tg_128) do
                v when is_integer(v) and v >= 0 -> v
                _ -> 0
              end
            else
              if is_map(info), do: Map.get(info, :persistent_tg_128, 0), else: 0
            end

          gpu_core_count =
            if Keyword.has_key?(opts, :gpu_core_count) do
              case Keyword.get(opts, :gpu_core_count) do
                v when is_integer(v) and v >= 0 -> v
                _ -> 0
              end
            else
              if is_map(info), do: Map.get(info, :gpu_core_count, 0), else: 0
            end

          plan = %__MODULE__{
            ops: indexed_ops,
            node_bytes: node_bytes,
            input_slots: input_slots,
            output_primary: output_primary,
            output_bytes: Enum.map(graph.outputs, & &1.bytes),
            output_copies: output_copies,
            aliases: aliases,
            scratch_intervals: scratch_intervals,
            fast_nax_ok?: staged_w4_ok? and prefill_nax_ok?,
            staged_w4_ok?: staged_w4_ok?,
            prefill_nax_ok?: prefill_nax_ok?,
            apple11?: apple11?,
            metal41_ok?: metal41_ok?,
            persistent_tg_128: persistent_tg_128,
            gpu_core_count: gpu_core_count,
            static_encoded: nil,
            jit_kernels: jit_kernels,
            jit_metas: jit_metas,
            jit_refs: jit_refs
          }

          if graph.dynamic_dims == [] do
            case Liveness.do_encode(plan, {}) do
              {:ok, bin, scr_bytes} ->
                # Slim static plan: drop symbolic IR/maps while keeping strong jit_refs alive.
                {:ok,
                 %__MODULE__{
                   static_encoded: {bin, scr_bytes},
                   jit_kernels: jit_kernels,
                   jit_refs: jit_refs
                 }}

              :unsupported ->
                :unsupported
            end
          else
            {:ok, plan}
          end
        end
      end
    end
  end

  defp build_donated_by_out(%Graph{} = graph) do
    donations = Donation.plan(graph)
    input_node_by_slot = Map.new(graph.inputs, fn inp -> {inp.slot, inp.node_id} end)

    graph.outputs
    |> Enum.zip(donations)
    |> Enum.reduce(%{}, fn {out, slot}, acc ->
      if slot >= 0 do
        Map.put(acc, out.node_id, Map.fetch!(input_node_by_slot, slot))
      else
        acc
      end
    end)
  end

  defp index_jit_ops(ops) do
    {ops_rev, kernels_rev, _key_to_idx} =
      Enum.reduce(ops, {[], [], %{}}, fn
        {:jit, %{kernel: %JitKernel{} = k} = s}, {ops_acc, k_acc, idx_map} ->
          k_id = {k.backend, k.key}

          case Map.fetch(idx_map, k_id) do
            {:ok, idx} ->
              {[{:jit, Map.put(s, :jit_idx, idx)} | ops_acc], k_acc, idx_map}

            :error ->
              idx = map_size(idx_map)

              {[{:jit, Map.put(s, :jit_idx, idx)} | ops_acc], [k | k_acc],
               Map.put(idx_map, k_id, idx)}
          end

        op, {ops_acc, k_acc, idx_map} ->
          {[op | ops_acc], k_acc, idx_map}
      end)

    {Enum.reverse(ops_rev), Enum.reverse(kernels_rev)}
  end

  defp compile_jit_kernels([], _opts, _gpu_jit), do: {:ok, [], []}

  defp compile_jit_kernels(kernels, opts, gpu_jit) do
    if Keyword.get(opts, :compile_jit, true) == false do
      {:ok, [], []}
    else
      case resolve_jit_gpu_ctx(opts) do
        {:ok, gpu_ctx} ->
          load_opts =
            opts
            |> Keyword.take([
              :device_id,
              :device_info,
              :cache_dir,
              :force,
              :disk_cache,
              :backend_module
            ])
            |> Keyword.put(:gpu_jit, gpu_jit)

          case JIT.load_all(kernels, gpu_ctx, load_opts) do
            {:ok, refs, metas} ->
              {:ok, refs, metas}

            {:error, reason} ->
              if JIT.cacheable_error?(reason) do
                :unsupported
              else
                {:transient_error, reason}
              end
          end

        :unavailable ->
          if gpu_jit == true do
            raise RuntimeError, "gpu_jit: true requested but GPU context is unavailable"
          else
            :unsupported
          end
      end
    end
  end

  defp resolve_jit_gpu_ctx(opts) do
    case Keyword.get(opts, :gpu_ctx) do
      ctx when is_reference(ctx) ->
        {:ok, ctx}

      _ ->
        info = bridge_info()

        if Map.get(info, :enabled, false) == true and Map.get(info, :available, false) == true do
          case GPU.context(opts) do
            {:ok, ctx} -> {:ok, ctx}
            _ -> :unavailable
          end
        else
          :unavailable
        end
    end
  end

  @spec encode(t(), tuple()) :: {:ok, binary(), non_neg_integer()} | :unsupported
  def encode(%__MODULE__{static_encoded: {bin, scr}}, _dims_tuple), do: {:ok, bin, scr}

  def encode(%__MODULE__{} = plan, dims_tuple) do
    Liveness.do_encode(plan, dims_tuple)
  end

  @doc false
  defdelegate elem_bytes(type), to: ABI
  @doc false
  defdelegate cast_type_code(type), to: ABI
  @doc false
  defdelegate arg_reduce_in_code(type), to: ABI
  @doc false
  defdelegate arg_reduce_out_code(type), to: ABI
  @doc false
  defdelegate binary_op_code(op), to: ABI
  @doc false
  defdelegate unary_op_code(op), to: ABI
  @doc false
  defdelegate quantize_const_f32_bits(val, dtype), to: ABI
end
