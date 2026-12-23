defmodule DarkFlameMaster.GraphVerifyTest do
  use ExUnit.Case, async: true

  alias DarkFlameMaster.Graph
  alias DarkFlameMaster.Graph.Verify

  defp base_nodes do
    %{
      0 => %{id: 0, op: :param, args: [], shape: {16}, type: {:f, 32}},
      1 => %{id: 1, op: :negate, args: [0], shape: {16}, type: {:f, 32}},
      2 => %{id: 2, op: :exp, args: [1], shape: {16}, type: {:f, 32}},
      3 => %{id: 3, op: :slice, args: [0], shape: {8}, type: {:f, 32}},
      4 => %{id: 4, op: :negate, args: [3], shape: {8}, type: {:f, 32}},
      5 => %{id: 5, op: :constant, args: [], shape: {}, type: {:u, 8}},
      6 => %{id: 6, op: :loop_state, args: [], shape: {16}, type: {:f, 32}},
      7 => %{id: 7, op: :loop_state, args: [], shape: {16}, type: {:s, 32}},
      8 => %{id: 8, op: :negate, args: [6], shape: {16}, type: {:f, 32}},
      9 => %{id: 9, op: :while, args: [0], shape: {16}, type: {:f, 32}},
      10 => %{id: 10, op: :cond, args: [0], shape: {16}, type: {:f, 32}},
      11 => %{id: 11, op: :reduce, args: [1], shape: {}, type: {:f, 32}},
      12 => %{id: 12, op: :negate, args: [11], shape: {}, type: {:f, 32}}
    }
  end

  defp base_graph do
    nodes = base_nodes()

    %Graph{
      target: :cpu,
      inputs: [
        %{
          slot: 0,
          node_id: 0,
          kind: :param,
          param_idx: 0,
          donatable?: false,
          binary: nil,
          shape: {16},
          type: {:f, 32},
          size: 16,
          bytes: 64
        }
      ],
      outputs: [
        %{
          slot: 0,
          node_id: 2,
          shape: {16},
          type: {:f, 32},
          size: 16,
          bytes: 64
        }
      ],
      output_template: Nx.template({16}, {:f, 32}),
      nodes: nodes,
      stages: [
        {:fused_elem,
         %{
           id: 0,
           out_node: 1,
           out_nodes: [1],
           inputs: [0],
           nodes: [nodes[1]],
           shape: {16},
           type: {:f, 32},
           size: 16,
           simd?: true
         }},
        {:fused_elem,
         %{
           id: 1,
           out_node: 2,
           out_nodes: [2],
           inputs: [1],
           nodes: [nodes[2]],
           shape: {16},
           type: {:f, 32},
           size: 16,
           simd?: true
         }}
      ],
      temp_buffers: [
        %{node_id: 1, shape: {16}, type: {:f, 32}, size: 16, bytes: 64}
      ],
      dynamic_dims: [],
      domain_guards: [],
      parallel_range_eligible?: false
    }
  end

  describe "Verify.enabled?/0 and Level D (dag!/2)" do
    test "enabled?/0 is active under :test configuration" do
      assert Verify.enabled?() == true
    end

    test "dag!/2 accepts well-formed DAG and rejects duplicate order, use-before-def, missing nodes, and bad outputs" do
      nodes = base_nodes()

      valid_dag = %{
        target: :cpu,
        inputs: [%{node_id: 0, shape: {16}, type: {:f, 32}}],
        outputs: [%{node_id: 2, shape: {16}, type: {:f, 32}}],
        nodes: nodes,
        order: [0, 1, 2]
      }

      assert :ok == Verify.dag!(valid_dag, :test_valid)

      assert_raise ArgumentError, ~r/dag_duplicate_order_id/, fn ->
        Verify.dag!(%{valid_dag | order: [0, 1, 1, 2]}, :test_dup_order)
      end

      assert_raise ArgumentError, ~r/dag_use_before_def/, fn ->
        Verify.dag!(%{valid_dag | order: [0, 2, 1]}, :test_out_of_order)
      end

      assert_raise ArgumentError, ~r/dag_missing_node/, fn ->
        Verify.dag!(%{valid_dag | order: [0, 99, 2]}, :test_missing_node)
      end

      assert_raise ArgumentError, ~r/dag_undefined_output/, fn ->
        Verify.dag!(
          %{valid_dag | outputs: [%{node_id: 4, shape: {8}, type: {:f, 32}}]},
          :test_out
        )
      end

      bad_id_nodes = Map.put(nodes, 1, %{nodes[1] | id: 42})

      assert_raise ArgumentError, ~r/dag_node_id_mismatch/, fn ->
        Verify.dag!(%{valid_dag | nodes: bad_id_nodes}, :test_id_mismatch)
      end

      # Input node with non-empty args must fail
      bad_input_nodes = Map.put(nodes, 0, %{nodes[0] | args: [0]})

      assert_raise ArgumentError, ~r/dag_input_has_args/, fn ->
        Verify.dag!(%{valid_dag | nodes: bad_input_nodes}, :test_input_args)
      end

      # Cyclic DAG subgraph reentry must terminate and raise dag_cyclic_subgraph
      cyclic_cond = %{
        id: 0,
        op: :cond,
        output_ids: [0],
        args: [],
        shape: {16},
        type: {:f, 32},
        clauses: [],
        else_sub: %{order: [0], external_ids: [], output_ids: [0]}
      }

      cyclic_dag = %{
        target: :cpu,
        inputs: [],
        outputs: [%{node_id: 0, shape: {16}, type: {:f, 32}}],
        nodes: %{0 => cyclic_cond},
        order: [0]
      }

      assert_raise ArgumentError, ~r/dag_cyclic_subgraph/, fn ->
        Verify.dag!(cyclic_dag, :test_cyclic_dag)
      end

      # Distinct :cond node sharing hd(output_ids) with an earlier valid :cond must not skip verification
      valid_cond10 = %{
        id: 10,
        op: :cond,
        output_ids: [10],
        args: [0],
        shape: {16},
        type: {:f, 32},
        clauses: [],
        else_sub: %{order: [], external_ids: [0], output_ids: [0]}
      }

      cyclic_cond11 = %{
        id: 11,
        op: :cond,
        output_ids: [10, 11],
        args: [0],
        shape: {16},
        type: {:f, 32},
        clauses: [],
        else_sub: %{order: [11], external_ids: [0], output_ids: [11]}
      }

      alias_group_dag = %{
        target: :cpu,
        inputs: [%{node_id: 0, shape: {16}, type: {:f, 32}}],
        outputs: [%{node_id: 11, shape: {16}, type: {:f, 32}}],
        nodes: %{0 => nodes[0], 10 => valid_cond10, 11 => cyclic_cond11},
        order: [0, 10, 11]
      }

      assert_raise ArgumentError, ~r/dag_cyclic_subgraph/, fn ->
        Verify.dag!(alias_group_dag, :test_group_key_collision)
      end

      # Malformed :cond missing :clauses and :while missing :body_sub must not fall through
      malformed_cond_dag = %{
        target: :cpu,
        inputs: [%{node_id: 0, shape: {16}, type: {:f, 32}}],
        outputs: [%{node_id: 10, shape: {16}, type: {:f, 32}}],
        nodes: %{
          0 => nodes[0],
          10 => %{id: 10, op: :cond, output_ids: [10], args: [0], shape: {16}, type: {:f, 32}}
        },
        order: [0, 10]
      }

      assert_raise ArgumentError, ~r/dag_malformed_cond_node/, fn ->
        Verify.dag!(malformed_cond_dag, :test_malformed_cond)
      end

      malformed_while_dag = %{
        target: :cpu,
        inputs: [%{node_id: 0, shape: {16}, type: {:f, 32}}],
        outputs: [%{node_id: 9, shape: {16}, type: {:f, 32}}],
        nodes: %{
          0 => nodes[0],
          9 => %{
            id: 9,
            op: :while,
            output_ids: [9],
            init_ids: [0],
            state_ids: [6],
            args: [0],
            shape: {16},
            type: {:f, 32}
          }
        },
        order: [0, 9]
      }

      assert_raise ArgumentError, ~r/dag_malformed_while_node/, fn ->
        Verify.dag!(malformed_while_dag, :test_malformed_while)
      end
    end
  end

  describe "Level S (stages!/3) SSA, aliasing, control flow, and fusion invariants" do
    test "catches dangling refs, out-of-order stages, duplicate defs, and unknown stage tags" do
      g = base_graph()
      ctx = %{nodes: g.nodes, inputs: g.inputs, outputs: g.outputs, target: :cpu}

      assert :ok == Verify.stages!(g.stages, ctx, :valid)

      # Out-of-order stages (consumer before producer)
      assert_raise ArgumentError, ~r/use_before_def/, fn ->
        Verify.stages!(Enum.reverse(g.stages), ctx, :swapped)
      end

      # Dangling reference to a node that exists in nodes map but is never defined
      dangling_stage =
        {:fused_elem,
         %{
           id: 0,
           out_node: 2,
           out_nodes: [2],
           inputs: [4],
           nodes: [%{id: 2, op: :exp, args: [4], shape: {16}, type: {:f, 32}}],
           shape: {16},
           type: {:f, 32},
           size: 16,
           simd?: true
         }}

      assert_raise ArgumentError, ~r/use_before_def/, fn ->
        Verify.stages!([dangling_stage], ctx, :dangling)
      end

      # :fused_elem referencing an undeclared operand inside embedded expression nodes
      hidden_arg_stage =
        {:fused_elem,
         %{
           id: 0,
           out_node: 2,
           out_nodes: [2],
           inputs: [0],
           nodes: [%{id: 2, op: :add, args: [0, 1], shape: {16}, type: {:f, 32}}],
           shape: {16},
           type: {:f, 32},
           size: 16,
           simd?: true
         }}

      assert_raise ArgumentError, ~r/elem_undeclared_or_out_of_order_arg/, fn ->
        Verify.stages!([hidden_arg_stage], ctx, :hidden_elem_arg)
      end

      # Duplicate def across two stages
      [s0, s1] = g.stages

      dup_def_s1 =
        put_in(s1, [Access.elem(1), :inputs], [0])
        |> put_in([Access.elem(1), :out_node], 1)
        |> put_in([Access.elem(1), :out_nodes], [1])
        |> put_in([Access.elem(1), :nodes], [g.nodes[1]])

      assert_raise ArgumentError, ~r/duplicate_def/, fn ->
        Verify.stages!([s0, dup_def_s1], ctx, :dup_def)
      end

      # Redefining an input node
      redef_input =
        {:transpose, %{id: 0, input: 0, out_node: 0, axes: [0], size: 16, type: {:f, 32}}}

      assert_raise ArgumentError, ~r/duplicate_def/, fn ->
        Verify.stages!([redef_input], ctx, :redef_input)
      end

      # Unknown stage tag
      assert_raise ArgumentError, ~r/unknown_stage/, fn ->
        Verify.stages!([{:mystery_stage, %{id: 0, input: 0, out_node: 2}}], ctx, :unknown)
      end
    end

    test "enforces :view_alias bounds, GPU 32-byte alignment, non-output target, and acyclicity" do
      nodes = base_nodes()
      inputs = [%{node_id: 0, shape: {16}, type: {:f, 32}}]
      outputs = [%{node_id: 4, shape: {8}, type: {:f, 32}}]

      aligned_alias =
        {:view_alias, %{id: 0, src: 0, out_node: 3, elem_offset: 8, size: 8, type: {:f, 32}}}

      unaligned_alias =
        {:view_alias, %{id: 0, src: 0, out_node: 3, elem_offset: 1, size: 8, type: {:f, 32}}}

      oob_alias =
        {:view_alias, %{id: 0, src: 0, out_node: 3, elem_offset: 12, size: 8, type: {:f, 32}}}

      consumer =
        {:fused_elem,
         %{
           id: 1,
           out_node: 4,
           out_nodes: [4],
           inputs: [3],
           nodes: [nodes[4]],
           shape: {8},
           type: {:f, 32},
           size: 8,
           simd?: true
         }}

      gpu_ctx = %{nodes: nodes, inputs: inputs, outputs: outputs, target: :gpu}
      cpu_ctx = %{nodes: nodes, inputs: inputs, outputs: outputs, target: :cpu}

      # 8 * 4 = 32 bytes -> valid on both GPU and CPU
      assert :ok == Verify.stages!([aligned_alias, consumer], gpu_ctx, :aligned_gpu)
      # 1 * 4 = 4 bytes -> allowed on CPU, rejected on GPU
      assert :ok == Verify.stages!([unaligned_alias, consumer], cpu_ctx, :unaligned_cpu)

      assert_raise ArgumentError, ~r/view_alias_gpu_unaligned/, fn ->
        Verify.stages!([unaligned_alias, consumer], gpu_ctx, :unaligned_gpu)
      end

      # Out-of-bounds static slice (12 + 8 > 16)
      assert_raise ArgumentError, ~r/view_alias_out_of_bounds/, fn ->
        Verify.stages!([oob_alias, consumer], cpu_ctx, :oob_alias)
      end

      # Alias targeting a graph output directly
      out_alias_ctx = %{
        nodes: nodes,
        inputs: inputs,
        outputs: [%{node_id: 3, shape: {8}, type: {:f, 32}}],
        target: :cpu
      }

      assert_raise ArgumentError, ~r/view_alias_targets_output/, fn ->
        Verify.stages!([aligned_alias], out_alias_ctx, :alias_output)
      end

      # Self-cycle / mutual cycle rejected
      self_cycle =
        {:view_alias, %{id: 0, src: 3, out_node: 3, elem_offset: 0, size: 8, type: {:f, 32}}}

      assert_raise ArgumentError, ~r/use_before_def|view_alias_cycle/, fn ->
        Verify.stages!([self_cycle, consumer], cpu_ctx, :self_cycle)
      end
    end

    test "checks :cond and :while scoping, externals, and state type equality" do
      nodes = base_nodes()

      inputs = [
        %{node_id: 0, shape: {16}, type: {:f, 32}},
        %{node_id: 5, shape: {}, type: {:u, 8}}
      ]

      valid_while =
        {:while,
         %{
           id: 0,
           inputs: [0, 5],
           init_ids: [0],
           state_ids: [6],
           outputs: [9],
           cond_sub: %{stages: [], output_ids: [5], local_buffers: [], external_ids: [5, 6]},
           body_sub: %{
             stages: [
               {:fused_elem,
                %{
                  id: 1,
                  out_node: 8,
                  out_nodes: [8],
                  inputs: [6],
                  nodes: [nodes[8]],
                  shape: {16},
                  type: {:f, 32},
                  size: 16,
                  simd?: true
                }}
             ],
             output_ids: [8],
             local_buffers: [],
             external_ids: [6]
           }
         }}

      while_ctx = %{
        nodes: nodes,
        inputs: inputs,
        outputs: [%{node_id: 9, shape: {16}, type: {:f, 32}}],
        target: :cpu
      }

      assert :ok == Verify.stages!([valid_while], while_ctx, :valid_while)

      # Mismatched loop state type (node 7 is :s32 while init 0 is :f32)
      bad_state_while = put_in(valid_while, [Access.elem(1), :state_ids], [7])

      assert_raise ArgumentError, ~r/while_state_type_mismatch/, fn ->
        Verify.stages!([bad_state_while], while_ctx, :bad_while_state)
      end

      # Subgraph leaking an undefined external (node 2 has matching {16} shape but is never defined in parent)
      bad_ext_cond =
        {:cond,
         %{
           id: 0,
           inputs: [0, 5],
           outputs: [10],
           clauses: [
             %{
               pred_sub: %{stages: [], output_ids: [5], local_buffers: [], external_ids: [5]},
               branch_sub: %{stages: [], output_ids: [2], local_buffers: [], external_ids: [2]}
             }
           ],
           else_sub: %{stages: [], output_ids: [0], local_buffers: [], external_ids: [0]}
         }}

      cond_ctx = %{
        nodes: nodes,
        inputs: inputs,
        outputs: [%{node_id: 10, shape: {16}, type: {:f, 32}}],
        target: :cpu
      }

      assert_raise ArgumentError, ~r/cond_inputs_mismatch|subgraph_undefined_external/, fn ->
        Verify.stages!([bad_ext_cond], cond_ctx, :bad_cond_ext)
      end

      # Missing external_ids metadata must be rejected instead of bypassing capture checks
      missing_ext_cond =
        {:cond,
         %{
           id: 0,
           inputs: [0, 5],
           outputs: [10],
           clauses: [
             %{
               pred_sub: %{stages: [], output_ids: [5], local_buffers: [], external_ids: [5]},
               branch_sub: %{stages: [], output_ids: [0], local_buffers: [], external_ids: [0]}
             }
           ],
           else_sub: %{stages: [], output_ids: [0], local_buffers: []}
         }}

      assert_raise ArgumentError, ~r/subgraph_missing_external_ids/, fn ->
        Verify.stages!([missing_ext_cond], cond_ctx, :missing_ext_ids)
      end

      # Conflicting sibling branch aliases for the same node ID must fail
      nodes_conflict =
        nodes
        |> Map.put(13, %{id: 13, op: :param, args: [], shape: {16}, type: {:f, 32}})
        |> Map.put(14, %{id: 14, op: :negate, args: [3], shape: {8}, type: {:f, 32}})

      conflict_cond =
        {:cond,
         %{
           id: 0,
           inputs: [0, 5, 13],
           outputs: [10],
           clauses: [
             %{
               pred_sub: %{stages: [], output_ids: [5], local_buffers: [], external_ids: [5]},
               branch_sub: %{
                 stages: [
                   {:view_alias,
                    %{id: 1, src: 0, out_node: 3, elem_offset: 0, size: 8, type: {:f, 32}}}
                 ],
                 output_ids: [0],
                 local_buffers: [],
                 external_ids: [0]
               }
             }
           ],
           else_sub: %{
             stages: [
               {:view_alias,
                %{id: 2, src: 13, out_node: 3, elem_offset: 0, size: 8, type: {:f, 32}}}
             ],
             output_ids: [13],
             local_buffers: [],
             external_ids: [13]
           }
         }}

      conflict_ctx = %{
        nodes: nodes_conflict,
        inputs: inputs ++ [%{node_id: 13, shape: {16}, type: {:f, 32}}],
        outputs: [%{node_id: 10, shape: {16}, type: {:f, 32}}],
        target: :cpu
      }

      assert_raise ArgumentError, ~r/conflicting_alias/, fn ->
        Verify.stages!([conflict_cond], conflict_ctx, :conflicting_alias)
      end
    end

    test "validates :reduce prologue and epilogue chaining" do
      nodes = base_nodes()
      inputs = [%{node_id: 0, shape: {16}, type: {:f, 32}}]
      outputs = [%{node_id: 12, shape: {}, type: {:f, 32}}]
      ctx = %{nodes: nodes, inputs: inputs, outputs: outputs, target: :cpu}

      good_reduce =
        {:reduce,
         %{
           id: 0,
           input: 0,
           input_type: {:f, 32},
           out_node: 12,
           op: :sum,
           size: 1,
           type: {:f, 32},
           reduce_type: {:f, 32},
           prologue: %{
             in_node: 0,
             in_type: {:f, 32},
             out_node: 1,
             out_type: {:f, 32},
             nodes: [nodes[1]]
           },
           epilogue: %{
             in_node: 11,
             in_type: {:f, 32},
             out_node: 12,
             out_type: {:f, 32},
             nodes: [nodes[12]]
           }
         }}

      assert :ok == Verify.stages!([good_reduce], ctx, :good_reduce)

      bad_epi = put_in(good_reduce, [Access.elem(1), :reduce_type], {:f, 16})

      assert_raise ArgumentError, ~r/reduce_epilogue_type_mismatch/, fn ->
        Verify.stages!([bad_epi], ctx, :bad_reduce_epi)
      end
    end
  end

  describe "Level G (Graph.verify!/1) final graph invariants" do
    test "returns valid graph unchanged and catches duplicate stage IDs, bad outputs, and temp buffer drift" do
      g = base_graph()
      assert Graph.verify!(g) == g

      # Duplicate stage ID
      [s0, s1] = g.stages
      dup_id_s1 = put_in(s1, [Access.elem(1), :id], 0)

      assert_raise ArgumentError, ~r/duplicate_stage_id/, fn ->
        Graph.verify!(%{g | stages: [s0, dup_id_s1]})
      end

      # Output template leaf count mismatch
      assert_raise ArgumentError, ~r/output_template_count_mismatch/, fn ->
        Graph.verify!(%{
          g
          | output_template: {Nx.template({16}, {:f, 32}), Nx.template({16}, {:f, 32})}
        })
      end

      # Output type mismatch against nodes map
      assert_raise ArgumentError, ~r/output_type_mismatch/, fn ->
        Graph.verify!(%{g | outputs: [%{hd(g.outputs) | type: {:f, 16}}]})
      end

      # Missing temp buffer
      assert_raise ArgumentError, ~r/missing_temp_buffers/, fn ->
        Graph.verify!(%{g | temp_buffers: []})
      end

      # Unexpected / stale temp buffer
      stale_tmp = %{node_id: 3, shape: {8}, type: {:f, 32}, size: 8, bytes: 32}

      assert_raise ArgumentError, ~r/unexpected_temp_buffers/, fn ->
        Graph.verify!(%{g | temp_buffers: g.temp_buffers ++ [stale_tmp]})
      end

      # Duplicate temp buffer entry
      assert_raise ArgumentError, ~r/duplicate_temp_buffers/, fn ->
        Graph.verify!(%{g | temp_buffers: g.temp_buffers ++ g.temp_buffers})
      end

      # Undersized temp buffer bytes/size/type/shape must be rejected
      assert_raise ArgumentError, ~r/buffer_bytes_mismatch/, fn ->
        Graph.verify!(%{g | temp_buffers: [%{hd(g.temp_buffers) | bytes: 4}]})
      end

      assert_raise ArgumentError, ~r/buffer_size_mismatch/, fn ->
        Graph.verify!(%{g | temp_buffers: [%{hd(g.temp_buffers) | size: 1}]})
      end

      assert_raise ArgumentError, ~r/buffer_type_mismatch/, fn ->
        Graph.verify!(%{g | temp_buffers: [%{hd(g.temp_buffers) | type: {:f, 16}}]})
      end

      assert_raise ArgumentError, ~r/buffer_shape_mismatch/, fn ->
        Graph.verify!(%{g | temp_buffers: [%{hd(g.temp_buffers) | shape: {8}}]})
      end

      # Undersized output bytes must be rejected
      assert_raise ArgumentError, ~r/output_bytes_mismatch/, fn ->
        Graph.verify!(%{g | outputs: [%{hd(g.outputs) | bytes: 4}]})
      end

      # Missing required :size on temp buffer or :bytes on output must be rejected
      assert_raise ArgumentError, ~r/buffer_size_mismatch/, fn ->
        Graph.verify!(%{g | temp_buffers: [Map.delete(hd(g.temp_buffers), :size)]})
      end

      assert_raise ArgumentError, ~r/output_bytes_mismatch/, fn ->
        Graph.verify!(%{g | outputs: [Map.delete(hd(g.outputs), :bytes)]})
      end

      # Embedded input binary byte length mismatch must be rejected
      bad_embedded = %{
        hd(g.inputs)
        | kind: :embedded,
          param_idx: nil,
          binary: <<0>>
      }

      assert_raise ArgumentError, ~r/embedded_input_bytes_mismatch/, fn ->
        Graph.verify!(%{g | inputs: [bad_embedded]})
      end

      # Invalid/duplicate input & output ABI slots and duplicate input node_id must be rejected
      assert_raise ArgumentError, ~r/invalid_output_slot/, fn ->
        Graph.verify!(%{g | outputs: [%{hd(g.outputs) | slot: 99}]})
      end

      assert_raise ArgumentError, ~r/invalid_input_slot/, fn ->
        Graph.verify!(%{g | inputs: [%{hd(g.inputs) | slot: 5}]})
      end

      dup_inp = %{hd(g.inputs) | slot: 1}

      assert_raise ArgumentError, ~r/duplicate_input_node_id/, fn ->
        Graph.verify!(%{g | inputs: [hd(g.inputs), dup_inp]})
      end

      # Output template leaf dtype and shape mismatches must be rejected
      assert_raise ArgumentError, ~r/output_template_type_mismatch/, fn ->
        Graph.verify!(%{g | output_template: Nx.template({16}, {:s, 64})})
      end

      assert_raise ArgumentError, ~r/output_template_shape_mismatch/, fn ->
        Graph.verify!(%{g | output_template: Nx.template({8}, {:f, 32})})
      end
    end

    test "validates subgraph local_buffers and :while state_buffers descriptors and coverage" do
      nodes = base_nodes()

      while_graph = %Graph{
        target: :cpu,
        inputs: [
          %{
            slot: 0,
            node_id: 0,
            kind: :param,
            param_idx: 0,
            donatable?: false,
            binary: nil,
            shape: {16},
            type: {:f, 32},
            size: 16,
            bytes: 64
          },
          %{
            slot: 1,
            node_id: 5,
            kind: :param,
            param_idx: 1,
            donatable?: false,
            binary: nil,
            shape: {},
            type: {:u, 8},
            size: 1,
            bytes: 1
          }
        ],
        outputs: [
          %{slot: 0, node_id: 9, shape: {16}, type: {:f, 32}, size: 16, bytes: 64}
        ],
        output_template: Nx.template({16}, {:f, 32}),
        nodes: nodes,
        stages: [
          {:while,
           %{
             id: 0,
             inputs: [0, 5],
             init_ids: [0],
             state_ids: [6],
             state_buffers: [%{node_id: 6, shape: {16}, type: {:f, 32}, size: 16, bytes: 64}],
             outputs: [9],
             cond_sub: %{stages: [], output_ids: [5], local_buffers: [], external_ids: [5, 6]},
             body_sub: %{
               stages: [
                 {:fused_elem,
                  %{
                    id: 1,
                    out_node: 8,
                    out_nodes: [8],
                    inputs: [6],
                    nodes: [nodes[8]],
                    shape: {16},
                    type: {:f, 32},
                    size: 16,
                    simd?: true
                  }}
               ],
               output_ids: [8],
               local_buffers: [%{node_id: 8, shape: {16}, type: {:f, 32}, size: 16, bytes: 64}],
               external_ids: [6]
             }
           }}
        ],
        temp_buffers: [],
        dynamic_dims: [],
        domain_guards: [],
        parallel_range_eligible?: false
      }

      assert Graph.verify!(while_graph) == while_graph

      # Missing subgraph local_buffer for node 8 written inside body_sub
      no_locals =
        put_in(
          while_graph.stages,
          [put_in(hd(while_graph.stages), [Access.elem(1), :body_sub, :local_buffers], [])]
        )

      assert_raise ArgumentError, ~r/missing_local_buffers/, fn ->
        Graph.verify!(no_locals)
      end

      # Undersized subgraph local_buffer
      small_local =
        put_in(
          while_graph.stages,
          [
            put_in(
              hd(while_graph.stages),
              [Access.elem(1), :body_sub, :local_buffers],
              [%{node_id: 8, shape: {16}, type: {:f, 32}, size: 16, bytes: 4}]
            )
          ]
        )

      assert_raise ArgumentError, ~r/buffer_bytes_mismatch/, fn ->
        Graph.verify!(small_local)
      end

      # Missing :while state_buffers
      no_state_bufs =
        put_in(
          while_graph.stages,
          [put_in(hd(while_graph.stages), [Access.elem(1), :state_buffers], [])]
        )

      assert_raise ArgumentError, ~r/while_state_buffers_mismatch/, fn ->
        Graph.verify!(no_state_bufs)
      end

      # :while state_id colliding with parent input 0 must be rejected
      colliding_state_while =
        put_in(
          while_graph.stages,
          [
            hd(while_graph.stages)
            |> put_in([Access.elem(1), :state_ids], [0])
            |> put_in([Access.elem(1), :state_buffers], [
              %{node_id: 0, shape: {16}, type: {:f, 32}, size: 16, bytes: 64}
            ])
            |> put_in([Access.elem(1), :cond_sub, :external_ids], [5, 0])
            |> put_in([Access.elem(1), :body_sub, :external_ids], [0])
            |> put_in(
              [Access.elem(1), :body_sub, :stages],
              [
                {:fused_elem,
                 %{
                   id: 1,
                   out_node: 8,
                   out_nodes: [8],
                   inputs: [0],
                   nodes: [%{id: 8, op: :negate, args: [0], shape: {16}, type: {:f, 32}}],
                   shape: {16},
                   type: {:f, 32},
                   size: 16,
                   simd?: true
                 }}
              ]
            )
          ]
        )

      assert_raise ArgumentError, ~r/while_state_collides_with_parent/, fn ->
        Graph.verify!(colliding_state_while)
      end

      # Subgraph local_buffer shadowing captured external / loop state must be rejected
      shadowing_local =
        put_in(
          while_graph.stages,
          [
            put_in(
              hd(while_graph.stages),
              [Access.elem(1), :body_sub, :local_buffers],
              [
                %{node_id: 6, shape: {16}, type: {:f, 32}, size: 16, bytes: 64},
                %{node_id: 8, shape: {16}, type: {:f, 32}, size: 16, bytes: 64}
              ]
            )
          ]
        )

      assert_raise ArgumentError, ~r/local_buffer_shadows_external/, fn ->
        Graph.verify!(shadowing_local)
      end

      # Extra unwritten local_buffer in subgraph must be rejected
      extra_local =
        put_in(
          while_graph.stages,
          [
            put_in(
              hd(while_graph.stages),
              [Access.elem(1), :body_sub, :local_buffers],
              [
                %{node_id: 8, shape: {16}, type: {:f, 32}, size: 16, bytes: 64},
                %{node_id: 3, shape: {8}, type: {:f, 32}, size: 8, bytes: 32}
              ]
            )
          ]
        )

      assert_raise ArgumentError, ~r/unexpected_local_buffers/, fn ->
        Graph.verify!(extra_local)
      end
    end
  end
end
