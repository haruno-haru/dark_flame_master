defmodule DarkFlameMaster.StageSpecTest do
  use ExUnit.Case, async: true

  alias DarkFlameMaster.{BufferPlan, Graph}
  alias DarkFlameMaster.Graph.StageSpec
  alias DarkFlameMaster.TestSupport.CodegenGolden

  @root Path.expand("..", __DIR__)
  @spec_path Path.join(@root, "lib/dark_flame_master/graph/stage_spec.ex")
  @donation_path Path.join(@root, "lib/dark_flame_master/donation.ex")

  describe "StageSpec exhaustiveness and fail-closed dispatch" do
    test "tags/0, host_only_tags/0, control_flow_tags/0, and zero-catch-all clauses" do
      tags = StageSpec.tags()
      assert length(tags) == 50
      assert length(Enum.uniq(tags)) == 50
      assert StageSpec.host_only_tags() == [:io_call, :runtime_call]
      assert StageSpec.control_flow_tags() == [:cond, :while]

      {:ok, ast} = Code.string_to_quoted(File.read!(@spec_path))

      for fun <- [:reads, :writes, :defs] do
        clauses = extract_all_clauses(ast, fun, 1)
        assert length(clauses) == 50, "expected 50 explicit clauses for #{fun}/1"

        for {args, _guards} <- clauses do
          assert match?([{tag, _}] when is_atom(tag), args),
                 "unexpected catch-all or non-tagged head in StageSpec.#{fun}/1: #{Macro.to_string(args)}"
        end
      end
    end

    test "unknown stage tags raise FunctionClauseError in reads/deep_reads/writes/defs and fail check/2" do
      bogus = Function.identity({:unknown_stage_tag, %{input: 0, out_node: 1}})

      assert_raise FunctionClauseError, fn -> StageSpec.reads(bogus) end
      assert_raise FunctionClauseError, fn -> StageSpec.deep_reads(bogus) end
      assert_raise FunctionClauseError, fn -> StageSpec.writes(bogus) end
      assert_raise FunctionClauseError, fn -> StageSpec.defs(bogus) end
      assert StageSpec.alias(bogus) == nil
      assert StageSpec.subgraphs(bogus) == []
      assert StageSpec.check(bogus, %{}) == {:error, {:unknown_stage, :unknown_stage_tag}}
      assert StageSpec.check(:not_a_stage, %{}) == {:error, {:invalid_stage, :not_a_stage}}
    end

    test "Donation.direct_inplace_target?/3 stage kinds stay a subset of in_place_safe_stage?/5" do
      direct =
        CodegenGolden.extract_stage_clauses(@donation_path, :direct_inplace_target?, 3)
        |> Enum.map(&elem(&1, 0))
        |> MapSet.new()

      safe =
        CodegenGolden.extract_stage_clauses(@donation_path, :in_place_safe_stage?, 5)
        |> Enum.map(&elem(&1, 0))
        |> MapSet.new()

      assert MapSet.size(direct) > 0
      assert MapSet.subset?(direct, safe)
    end
  end

  describe "StageSpec IO semantics" do
    test "preserves read multiplicity and order" do
      assert StageSpec.reads({:fused_elem, %{inputs: [3, 1, 3]}}) == [3, 1, 3]
      assert StageSpec.reads({:dot, %{lhs: 7, rhs: 7}}) == [7, 7]

      assert StageSpec.reads(
               {:dot_fused,
                %{dot: %{lhs: 2, rhs: 2, out_node: 5}, epilogue: %{inputs: [5, 9, 2]}}}
             ) ==
               [2, 2, 9, 2]
    end

    test ":view_alias distinguishes writes/1 from defs/1 and exposes alias/1" do
      va_default = {:view_alias, %{src: 4, out_node: 9, size: 16, type: {:f, 32}}}
      va_offset = {:view_alias, %{src: 4, out_node: 10, elem_offset: 8, size: 8, type: {:f, 32}}}

      assert StageSpec.reads(va_default) == [4]
      assert StageSpec.writes(va_default) == []
      assert StageSpec.defs(va_default) == [9]
      assert StageSpec.alias(va_default) == %{out: 9, src: 4, elem_offset: 0}
      assert StageSpec.alias(va_offset) == %{out: 10, src: 4, elem_offset: 8}
      assert StageSpec.alias({:transpose, %{input: 4, out_node: 9}}) == nil
    end

    test ":split_elem handles both single-output and multi-output out_nodes" do
      single = {:split_elem, %{src: 1, extra_inputs: [2], out_node: 3}}
      multi = {:split_elem, %{src: 1, extra_inputs: [2, 3], out_node: 5, out_nodes: [4, 5]}}

      assert StageSpec.reads(single) == [1, 2]
      assert StageSpec.writes(single) == [3]
      assert StageSpec.defs(single) == [3]

      assert StageSpec.reads(multi) == [1, 2, 3]
      assert StageSpec.writes(multi) == [4, 5]
      assert StageSpec.defs(multi) == [4, 5]
    end

    test ":cond and :while keep shallow reads/1 distinct from recursive deep_reads/1 and subgraphs/1" do
      cond_stage =
        {:cond,
         %{
           inputs: [1, 2],
           outputs: [20],
           clauses: [
             %{
               pred_sub: %{
                 stages: [{:fused_elem, %{inputs: [1], out_node: 11}}],
                 output_ids: [11],
                 local_buffers: []
               },
               branch_sub: %{
                 stages: [
                   {:view_alias, %{src: 2, out_node: 12}},
                   {:dot, %{lhs: 12, rhs: 2, out_node: 13}}
                 ],
                 output_ids: [13],
                 local_buffers: []
               }
             }
           ],
           else_sub: %{
             stages: [{:transpose, %{input: 2, out_node: 14}}],
             output_ids: [14],
             local_buffers: []
           }
         }}

      assert StageSpec.reads(cond_stage) == [1, 2]
      assert StageSpec.writes(cond_stage) == [20]
      assert StageSpec.defs(cond_stage) == [20]
      assert StageSpec.deep_reads(cond_stage) == [1, 2, 11, 1, 13, 2, 12, 2, 14, 2]
      assert Enum.map(StageSpec.subgraphs(cond_stage), & &1.role) == [:pred, :branch, :else]
      assert StageSpec.collect_alias_map([cond_stage]) == %{12 => 2}

      while_stage =
        {:while,
         %{
           inputs: [1],
           init_ids: [2],
           state_ids: [3],
           outputs: [30],
           cond_sub: %{
             stages: [{:fused_elem, %{inputs: [3], out_node: 21}}],
             output_ids: [21],
             local_buffers: []
           },
           body_sub: %{
             stages: [{:view_alias, %{src: 3, out_node: 22}}],
             output_ids: [22],
             local_buffers: []
           }
         }}

      assert StageSpec.reads(while_stage) == [1]
      assert StageSpec.writes(while_stage) == [30]
      assert StageSpec.defs(while_stage) == [30]
      assert StageSpec.deep_reads(while_stage) == [1, 2, 21, 3, 22, 3]
      assert Enum.map(StageSpec.subgraphs(while_stage), & &1.role) == [:cond, :body]
      assert StageSpec.collect_alias_map([while_stage]) == %{22 => 3}
    end

    test "all 50 stage tags work end-to-end across reads/writes/defs/check and delegates" do
      nodes = build_synthetic_nodes()

      for tag <- StageSpec.tags() do
        stage = synthetic_stage(tag)
        r = StageSpec.reads(stage)
        w = StageSpec.writes(stage)
        d = StageSpec.defs(stage)

        assert is_list(r)
        assert is_list(w)
        assert is_list(d)

        assert :ok == StageSpec.check(stage, nodes),
               "StageSpec.check/2 failed for #{inspect(tag)}"

        assert Graph.stage_reads_list(stage) == r
        assert Graph.stage_writes_list(stage) == d
        assert BufferPlan.stage_writes(stage) == w

        if tag in [:cond, :while] do
          assert BufferPlan.stage_reads(stage) == Enum.uniq(StageSpec.deep_reads(stage))
        else
          assert BufferPlan.stage_reads(stage) == r
        end
      end
    end
  end

  describe "StageSpec.check/2 negative and corpus validation" do
    test "rejects missing keys, missing nodes, type/size mismatches, alias bounds, and malformed sub-maps" do
      nodes = %{
        0 => %{id: 0, shape: {4}, type: {:f, 32}},
        1 => %{id: 1, shape: {4}, type: {:f, 32}},
        2 => %{id: 2, shape: {4}, type: {:s, 32}},
        3 => %{id: 3, shape: {8}, type: {:f, 32}},
        4 => %{id: 4, shape: {}, type: {:u, 8}}
      }

      assert {:error, {:missing_key, {:transpose, :axes}}} ==
               StageSpec.check(
                 {:transpose, %{input: 0, out_node: 1, size: 4, type: {:f, 32}}},
                 nodes
               )

      assert {:error, {:missing_node, {:transpose, :read, 99}}} ==
               StageSpec.check(
                 {:transpose, %{input: 99, out_node: 1, axes: [0], size: 4, type: {:f, 32}}},
                 nodes
               )

      assert {:error, {:stage_type_mismatch, {:transpose, 2, {:f, 32}, {:s, 32}}}} ==
               StageSpec.check(
                 {:transpose, %{input: 0, out_node: 2, axes: [0], size: 4, type: {:f, 32}}},
                 nodes
               )

      assert {:error, {:stage_size_mismatch, {:transpose, 1, 8, 4}}} ==
               StageSpec.check(
                 {:transpose, %{input: 0, out_node: 1, axes: [0], size: 8, type: {:f, 32}}},
                 nodes
               )

      assert {:error, {:view_alias_type_mismatch, {2, {:s, 32}, 0, {:f, 32}}}} ==
               StageSpec.check(
                 {:view_alias, %{src: 0, out_node: 2, size: 4, type: {:s, 32}}},
                 nodes
               )

      assert {:error, {:view_alias_out_of_bounds, {1, 2, 4, 4}}} ==
               StageSpec.check(
                 {:view_alias, %{src: 0, out_node: 1, elem_offset: 2, size: 4, type: {:f, 32}}},
                 nodes
               )

      assert {:error, {:reduce_prologue_input_mismatch, {1, 0}}} ==
               StageSpec.check(
                 {:reduce,
                  %{
                    input: 0,
                    input_type: {:f, 32},
                    out_node: 1,
                    op: :sum,
                    size: 4,
                    type: {:f, 32},
                    prologue: %{
                      in_node: 1,
                      in_type: {:f, 32},
                      out_node: 0,
                      out_type: {:f, 32},
                      nodes: [%{id: 0}]
                    }
                  }},
                 nodes
               )

      assert {:error, {:while_state_type_mismatch, {{:f, 32}, {:s, 32}, {:f, 32}, {:f, 32}}}} ==
               StageSpec.check(
                 {:while,
                  %{
                    inputs: [],
                    init_ids: [0],
                    state_ids: [2],
                    outputs: [1],
                    cond_sub: %{stages: [], output_ids: [4], local_buffers: []},
                    body_sub: %{stages: [], output_ids: [1], local_buffers: []}
                  }},
                 nodes
               )

      # :cond branch shape mismatch, dtype mismatch, and non-scalar predicate
      assert {:error, {:cond_output_shape_mismatch, {:branch, 3, {8}, {4}}}} ==
               StageSpec.check(
                 {:cond,
                  %{
                    inputs: [0, 3, 4],
                    outputs: [1],
                    clauses: [
                      %{
                        pred_sub: %{stages: [], output_ids: [4], local_buffers: []},
                        branch_sub: %{stages: [], output_ids: [3], local_buffers: []}
                      }
                    ],
                    else_sub: %{stages: [], output_ids: [0], local_buffers: []}
                  }},
                 nodes
               )

      assert {:error, {:cond_output_type_mismatch, {:else, 2, {:s, 32}, {:f, 32}}}} ==
               StageSpec.check(
                 {:cond,
                  %{
                    inputs: [0, 2, 4],
                    outputs: [1],
                    clauses: [
                      %{
                        pred_sub: %{stages: [], output_ids: [4], local_buffers: []},
                        branch_sub: %{stages: [], output_ids: [0], local_buffers: []}
                      }
                    ],
                    else_sub: %{stages: [], output_ids: [2], local_buffers: []}
                  }},
                 nodes
               )

      assert {:error, {:non_scalar_predicate, {:cond, 0, {4}}}} ==
               StageSpec.check(
                 {:cond,
                  %{
                    inputs: [0],
                    outputs: [1],
                    clauses: [
                      %{
                        pred_sub: %{stages: [], output_ids: [0], local_buffers: []},
                        branch_sub: %{stages: [], output_ids: [0], local_buffers: []}
                      }
                    ],
                    else_sub: %{stages: [], output_ids: [0], local_buffers: []}
                  }},
                 nodes
               )

      assert {:error, {:non_scalar_predicate, {:while, 0, {4}}}} ==
               StageSpec.check(
                 {:while,
                  %{
                    inputs: [0],
                    init_ids: [0],
                    state_ids: [1],
                    outputs: [1],
                    cond_sub: %{stages: [], output_ids: [0], local_buffers: []},
                    body_sub: %{stages: [], output_ids: [1], local_buffers: []}
                  }},
                 nodes
               )

      assert {:error, {:while_duplicate_state_ids, [1, 1]}} ==
               StageSpec.check(
                 {:while,
                  %{
                    inputs: [0, 4],
                    init_ids: [0, 0],
                    state_ids: [1, 1],
                    outputs: [0, 1],
                    cond_sub: %{stages: [], output_ids: [4], local_buffers: []},
                    body_sub: %{stages: [], output_ids: [0, 1], local_buffers: []}
                  }},
                 nodes
               )

      # :fused_elem undeclared external operand and local out-of-order SSA
      assert {:error, {:elem_undeclared_or_out_of_order_arg, {:fused_elem, 1, 3}}} ==
               StageSpec.check(
                 {:fused_elem,
                  %{
                    inputs: [0],
                    out_node: 1,
                    out_nodes: [1],
                    nodes: [%{id: 1, op: :add, args: [0, 3], shape: {4}, type: {:f, 32}}],
                    size: 4,
                    type: {:f, 32}
                  }},
                 nodes
               )

      assert {:error, {:elem_undeclared_or_out_of_order_arg, {:fused_elem, 1, 2}}} ==
               StageSpec.check(
                 {:fused_elem,
                  %{
                    inputs: [0],
                    out_node: 1,
                    out_nodes: [1],
                    nodes: [
                      %{id: 1, op: :add, args: [0, 2], shape: {4}, type: {:f, 32}},
                      %{id: 2, op: :negate, args: [0], shape: {4}, type: {:f, 32}}
                    ],
                    size: 4,
                    type: {:f, 32}
                  }},
                 nodes
               )

      # Malformed non-list scatter_dyn_start_ids, nil size, invalid view offset, duplicate axes, bad named outputs
      assert {:error, {:invalid_dyn_starts, {:rope, :bad}}} ==
               StageSpec.check(
                 {:rope,
                  %{
                    input: 0,
                    cos: 0,
                    sin: 0,
                    scatter_dyn_start_ids: :bad,
                    out_node: 1,
                    size: 4,
                    type: {:f, 32}
                  }},
                 nodes
               )

      assert {:error, {:stage_size_mismatch, {:transpose, 1, nil, 4}}} ==
               StageSpec.check(
                 {:transpose, %{input: 0, out_node: 1, axes: [0], size: nil, type: {:f, 32}}},
                 nodes
               )

      assert {:error, {:invalid_axes, {:transpose, [0, 0]}}} ==
               StageSpec.check(
                 {:transpose, %{input: 0, out_node: 1, axes: [0, 0], size: 4, type: {:f, 32}}},
                 nodes
               )

      assert {:error, {:view_alias_invalid_offset, {1, 0.5}}} ==
               StageSpec.check(
                 {:view_alias, %{src: 0, out_node: 1, elem_offset: 0.5, size: 4, type: {:f, 32}}},
                 nodes
               )

      assert {:error, {:named_outputs_mismatch, {:top_k, [1, 2], [1, 3]}}} ==
               StageSpec.check(
                 {:top_k,
                  %{
                    input: 0,
                    outputs: [1, 2],
                    val_node: 1,
                    idx_node: 3,
                    val_type: {:f, 32},
                    idx_type: {:s, 32}
                  }},
                 nodes
               )

      # Empty :fused_elem / :split_elem / :dot_fused expression lists and nil args must fail
      assert {:error, {:invalid_elem_nodes, {:fused_elem, []}}} ==
               StageSpec.check(
                 {:fused_elem,
                  %{inputs: [0], out_node: 1, out_nodes: [1], nodes: [], size: 4, type: {:f, 32}}},
                 nodes
               )

      assert {:error, {:elem_undeclared_or_out_of_order_arg, {:fused_elem, 1, nil}}} ==
               StageSpec.check(
                 {:fused_elem,
                  %{
                    inputs: [0],
                    out_node: 1,
                    out_nodes: [1],
                    nodes: [%{id: 1, op: :add, args: [0, nil], shape: {4}, type: {:f, 32}}],
                    size: 4,
                    type: {:f, 32}
                  }},
                 nodes
               )

      assert {:error, {:invalid_dot_fused_epilogue, %{inputs: [0], nodes: []}}} ==
               StageSpec.check(
                 {:dot_fused,
                  %{
                    dot: %{lhs: 0, rhs: 0, out_node: 0},
                    epilogue: %{inputs: [0], nodes: []},
                    out_node: 1,
                    size: 4,
                    type: {:f, 32}
                  }},
                 nodes
               )

      # :qkv_post named outputs must match st.outputs including optional slice outputs
      qkv_base = %{
        q_input: 0,
        k_input: 0,
        v_input: 0,
        q_out: 1,
        k_out: 2,
        v_out: 3,
        cos: 0,
        sin: 0,
        k_target: 0,
        v_target: 0,
        q_norm_gamma: nil,
        k_norm_gamma: nil,
        scatter_dyn_start_ids: [],
        outputs: [1, 2, 3],
        type: {:f, 32}
      }

      assert :ok == StageSpec.check({:qkv_post, qkv_base}, nodes)

      assert {:error, {:named_outputs_mismatch, {:qkv_post, [1, 2, 3], [0, 2, 3]}}} ==
               StageSpec.check({:qkv_post, %{qkv_base | q_out: 0}}, nodes)

      assert {:error, {:named_outputs_mismatch, {:qkv_post, [1, 2, 3], [1, 2, 3, 4]}}} ==
               StageSpec.check({:qkv_post, Map.put(qkv_base, :k_slice_out, 4)}, nodes)

      # :quant_quantize :affine requires biases_node != nil and :symmetric requires biases_node == nil
      assert {:error, {:quant_missing_biases, {:quant_quantize, :affine}}} ==
               StageSpec.check(
                 {:quant_quantize,
                  %{
                    input: 0,
                    outputs: [1, 2],
                    packed_node: 1,
                    scales_node: 2,
                    biases_node: nil,
                    mode: :affine
                  }},
                 nodes
               )

      assert {:error, {:quant_unexpected_biases, {:quant_quantize, :symmetric, 3}}} ==
               StageSpec.check(
                 {:quant_quantize,
                  %{
                    input: 0,
                    outputs: [1, 2, 3],
                    packed_node: 1,
                    scales_node: 2,
                    biases_node: 3,
                    mode: :symmetric
                  }},
                 nodes
               )
    end

    test "optional dependencies are reported accurately when populated, absent, repeated, or node ID 0" do
      assert StageSpec.reads({:rms_norm, %{input: 1, gamma: nil}}) == [1]
      assert StageSpec.reads({:rms_norm, %{input: 1, gamma: 0}}) == [1, 0]

      assert StageSpec.reads({:layer_norm, %{input: 2, gamma: nil, beta: 0}}) == [2, 0]
      assert StageSpec.reads({:layer_norm, %{input: 2, gamma: 0, beta: 0}}) == [2, 0, 0]

      assert StageSpec.reads(
               {:rope,
                %{
                  input: 1,
                  cos: 2,
                  sin: 3,
                  norm_gamma: 0,
                  scatter_target: 4,
                  scatter_dyn_start_ids: [0, 5]
                }}
             ) == [1, 2, 3, 0, 4, 0, 5]

      assert StageSpec.reads(
               {:gather_quant_matmul,
                %{x: 0, packed: 1, scales: 2, biases: 0, rhs_indices: 3, lhs_indices: 0}}
             ) == [0, 1, 2, 3, 0, 0]

      assert StageSpec.reads({:custom_kernel, %{inputs: [0, 1], scalar_inputs: [0, 2]}}) ==
               [0, 1, 0, 2]

      assert StageSpec.reads(
               {:quant_matmul, %{x: 1, packed: 2, scales: 3, biases: nil, residual: 0}}
             ) ==
               [1, 2, 3, 0]
    end

    test "check/2 passes on every stage produced across all golden defn graphs" do
      defn_cases = Enum.filter(CodegenGolden.all_case_descriptors(), &(&1.kind == :defn))
      assert length(defn_cases) >= 50

      for desc <- defn_cases do
        norm_opts = DarkFlameMaster.Dynamic.normalize_opts!(desc.opts)
        {graph, _schema} = DarkFlameMaster.Dynamic.build_graph(desc.fun, desc.args, norm_opts)

        for stage <- Graph.all_stages(graph) do
          assert :ok == StageSpec.check(stage, graph.nodes),
                 "StageSpec.check/2 failed on #{desc.id} stage #{inspect(elem(stage, 0))}"

          assert Graph.stage_reads_list(stage) == StageSpec.reads(stage)
          assert Graph.stage_writes_list(stage) == StageSpec.defs(stage)
          assert BufferPlan.stage_writes(stage) == StageSpec.writes(stage)
        end
      end
    end
  end

  defp extract_all_clauses(ast, fun_name, arity) do
    {_ast, acc} =
      Macro.prewalk(ast, [], fn
        {def_kw, _meta, [{:when, _, [{^fun_name, _, args}, guards]} | _]} = node, acc
        when def_kw in [:def, :defp] and is_list(args) and length(args) == arity ->
          {node, [{args, guards} | acc]}

        {def_kw, _meta, [{^fun_name, _, args} | _]} = node, acc
        when def_kw in [:def, :defp] and is_list(args) and length(args) == arity ->
          {node, [{args, nil} | acc]}

        node, acc ->
          {node, acc}
      end)

    Enum.reverse(acc)
  end

  defp build_synthetic_nodes do
    base =
      for i <- 0..19, into: %{} do
        {i, %{id: i, shape: {4}, type: {:f, 32}}}
      end

    base
    |> Map.put(20, %{id: 20, shape: {4}, type: {:s, 64}})
    |> Map.put(21, %{id: 21, shape: {}, type: {:u, 8}})
  end

  defp synthetic_stage(:fused_elem),
    do:
      {:fused_elem,
       %{
         inputs: [0],
         out_node: 1,
         out_nodes: [1],
         nodes: [%{id: 1, op: :negate, args: [0], shape: {4}, type: {:f, 32}}],
         size: 4,
         type: {:f, 32}
       }}

  defp synthetic_stage(:view_alias),
    do: {:view_alias, %{src: 0, out_node: 1, elem_offset: 0, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:rms_norm),
    do: {:rms_norm, %{input: 0, gamma: 2, out_node: 1, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:layer_norm),
    do: {:layer_norm, %{input: 0, gamma: 2, beta: 3, out_node: 1, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:cross_entropy_soft),
    do: {:cross_entropy_soft, %{logits: 0, targets: 2, out_node: 1, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:cross_entropy_idx),
    do: {:cross_entropy_idx, %{logits: 0, indices: 20, out_node: 1, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:rope),
    do: {:rope, %{input: 0, cos: 2, sin: 3, out_node: 1, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:qkv_post) do
    {:qkv_post,
     %{
       q_input: 0,
       k_input: 1,
       v_input: 2,
       q_out: 7,
       k_out: 8,
       v_out: 9,
       cos: 3,
       sin: 4,
       k_target: 5,
       v_target: 6,
       q_norm_gamma: nil,
       k_norm_gamma: nil,
       scatter_dyn_start_ids: [],
       outputs: [7, 8, 9],
       type: {:f, 32}
     }}
  end

  defp synthetic_stage(:split_elem),
    do:
      {:split_elem,
       %{
         src: 0,
         slice_inputs: %{0 => 0},
         extra_inputs: [2],
         out_node: 1,
         out_nodes: [1],
         nodes: [%{id: 1, op: :add, args: [0, 2], shape: {4}, type: {:f, 32}}],
         size: 4,
         type: {:f, 32}
       }}

  defp synthetic_stage(:softmax),
    do: {:softmax, %{input: 0, mask: nil, out_node: 1, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:flash_attention),
    do: {:flash_attention, %{q: 0, k: 2, v: 3, mask: nil, out_node: 1, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:reduce),
    do: {:reduce, %{input: 0, out_node: 1, op: :sum, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:arg_reduce),
    do: {:arg_reduce, %{input: 0, out_node: 20, op: :argmax, size: 4, type: {:s, 64}}}

  defp synthetic_stage(:custom_reduce),
    do: {:custom_reduce, %{input: 0, acc: 2, out_node: 1, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:window_reduce),
    do: {:window_reduce, %{input: 0, out_node: 1, op: :sum, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:custom_window_reduce),
    do: {:custom_window_reduce, %{input: 0, acc: 2, out_node: 1, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:window_scatter),
    do:
      {:window_scatter,
       %{input: 0, source: 2, init_value: 3, out_node: 1, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:sort),
    do: {:sort, %{input: 0, out_node: 1, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:cumulative_scan),
    do: {:cumulative_scan, %{input: 0, out_node: 1, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:conv),
    do: {:conv, %{input: 0, kernel: 2, out_node: 1, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:triangular_solve),
    do: {:triangular_solve, %{a: 0, b: 2, out_node: 1, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:fft),
    do: {:fft, %{input: 0, out_node: 1, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:eigh),
    do:
      {:eigh,
       %{
         input: 0,
         outputs: [1, 2],
         evals_node: 1,
         evecs_node: 2,
         evals_type: {:f, 32},
         evecs_type: {:f, 32}
       }}

  defp synthetic_stage(:svd),
    do: {:svd, %{input: 0, outputs: [1, 2, 3], u_node: 1, s_node: 2, vt_node: 3}}

  defp synthetic_stage(:cholesky),
    do: {:cholesky, %{input: 0, out_node: 1, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:lu),
    do:
      {:lu,
       %{
         input: 0,
         outputs: [20, 1, 2],
         p_node: 20,
         l_node: 1,
         u_node: 2,
         p_type: {:s, 64},
         type: {:f, 32}
       }}

  defp synthetic_stage(:solve),
    do: {:solve, %{a: 0, b: 2, out_node: 1, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:determinant),
    do: {:determinant, %{input: 0, out_node: 1, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:qr),
    do: {:qr, %{input: 0, outputs: [1, 2], q_node: 1, r_node: 2, type: {:f, 32}}}

  defp synthetic_stage(:top_k),
    do:
      {:top_k,
       %{
         input: 0,
         outputs: [1, 20],
         val_node: 1,
         idx_node: 20,
         val_type: {:f, 32},
         idx_type: {:s, 64}
       }}

  defp synthetic_stage(:weighted_combine),
    do:
      {:weighted_combine,
       %{x: 0, weights: 2, residual: nil, out_node: 1, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:quant_quantize),
    do:
      {:quant_quantize,
       %{input: 0, outputs: [1, 2], packed_node: 1, scales_node: 2, mode: :symmetric}}

  defp synthetic_stage(:quant_dequantize),
    do:
      {:quant_dequantize,
       %{packed: 0, scales: 2, biases: nil, out_node: 1, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:quant_matmul),
    do:
      {:quant_matmul,
       %{
         x: 0,
         packed: 2,
         scales: 3,
         biases: nil,
         residual: nil,
         out_node: 1,
         size: 4,
         type: {:f, 32}
       }}

  defp synthetic_stage(:gather_quant_matmul) do
    {:gather_quant_matmul,
     %{
       x: 0,
       packed: 2,
       scales: 3,
       biases: nil,
       rhs_indices: 20,
       lhs_indices: nil,
       out_node: 1,
       size: 4,
       type: {:f, 32}
     }}
  end

  defp synthetic_stage(:dot),
    do: {:dot, %{lhs: 0, rhs: 2, out_node: 1, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:dot_fused) do
    {:dot_fused,
     %{
       dot: %{lhs: 0, rhs: 2, out_node: 5},
       epilogue: %{
         inputs: [5, 3],
         nodes: [%{id: 1, op: :add, args: [5, 3], shape: {4}, type: {:f, 32}}]
       },
       out_node: 1,
       size: 4,
       type: {:f, 32}
     }}
  end

  defp synthetic_stage(:transpose),
    do: {:transpose, %{input: 0, out_node: 1, axes: [0], size: 4, type: {:f, 32}}}

  defp synthetic_stage(:slice),
    do: {:slice, %{input: 0, dyn_start_ids: [], out_node: 1, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:put_slice),
    do:
      {:put_slice,
       %{target: 0, slice: 2, dyn_start_ids: [], out_node: 1, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:reverse),
    do: {:reverse, %{input: 0, out_node: 1, axes: [0], size: 4, type: {:f, 32}}}

  defp synthetic_stage(:pad),
    do: {:pad, %{input: 0, pad_value: 2, out_node: 1, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:gather),
    do: {:gather, %{input: 0, indices: 20, out_node: 1, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:indexed_scatter),
    do:
      {:indexed_scatter,
       %{target: 0, indices: 20, updates: 2, out_node: 1, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:concatenate),
    do:
      {:concatenate,
       %{inputs: [%{id: 0}, %{id: 2}], axis: 0, out_node: 1, size: 4, type: {:f, 32}}}

  defp synthetic_stage(:cond) do
    {:cond,
     %{
       inputs: [0],
       outputs: [1],
       clauses: [
         %{
           pred_sub: %{stages: [], output_ids: [21], local_buffers: []},
           branch_sub: %{stages: [], output_ids: [0], local_buffers: []}
         }
       ],
       else_sub: %{stages: [], output_ids: [0], local_buffers: []}
     }}
  end

  defp synthetic_stage(:while) do
    {:while,
     %{
       inputs: [0],
       init_ids: [0],
       state_ids: [2],
       outputs: [1],
       cond_sub: %{stages: [], output_ids: [21], local_buffers: []},
       body_sub: %{stages: [], output_ids: [2], local_buffers: []}
     }}
  end

  defp synthetic_stage(:custom_kernel),
    do: {:custom_kernel, %{inputs: [0], scalar_inputs: [], outputs: [1], spec: %{}}}

  defp synthetic_stage(:io_call),
    do: {:io_call, %{inputs: [0], outputs: [1], callback_spec: {:named, :cb, nil}}}

  defp synthetic_stage(:runtime_call),
    do: {:runtime_call, %{inputs: [0], outputs: [1], callback: &Function.identity/1}}
end
