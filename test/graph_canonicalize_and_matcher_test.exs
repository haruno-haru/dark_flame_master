defmodule DarkFlameMaster.GraphCanonicalizeAndMatcherTest do
  use ExUnit.Case, async: false

  import Nx.Defn

  alias DarkFlameMaster.Dynamic
  alias DarkFlameMaster.Graph.Canonicalize

  defp assert_strict_order!(dag) do
    assert dag.order == Enum.uniq(dag.order)
    assert dag.order == Enum.sort(dag.order)

    Enum.each(dag.order, fn nid ->
      node = Map.fetch!(dag.nodes, nid)

      Enum.each(node.args, fn arg ->
        assert Map.has_key?(dag.nodes, arg)
        assert arg < nid, "expected arg #{arg} < node #{nid} for op #{inspect(node.op)}"
      end)

      case node.op do
        :cond ->
          Enum.each(node.clauses, fn c ->
            assert_strict_sub_order!(c.pred_sub, dag.nodes)
            assert_strict_sub_order!(c.branch_sub, dag.nodes)
          end)

          assert_strict_sub_order!(node.else_sub, dag.nodes)

        :while ->
          assert_strict_sub_order!(node.cond_sub, dag.nodes)
          assert_strict_sub_order!(node.body_sub, dag.nodes)

        _ ->
          :ok
      end
    end)
  end

  defp assert_strict_sub_order!(sub, nodes) do
    assert sub.order == Enum.uniq(sub.order)
    assert sub.order == Enum.sort(sub.order)

    Enum.each(sub.order, fn nid ->
      node = Map.fetch!(nodes, nid)

      Enum.each(node.args, fn arg ->
        assert Map.has_key?(nodes, arg)
        assert arg < nid
      end)
    end)
  end

  defp assert_bit_equal!(actual, expected) do
    assert Nx.type(actual) == Nx.type(expected)
    assert Nx.shape(actual) == Nx.shape(expected)

    assert Nx.to_binary(Nx.backend_copy(actual, Nx.BinaryBackend)) ==
             Nx.to_binary(Nx.backend_copy(expected, Nx.BinaryBackend))
  end

  defp assert_close!(actual, expected, tol) do
    a = Nx.to_flat_list(Nx.as_type(actual, :f32))
    e = Nx.to_flat_list(Nx.as_type(expected, :f32))
    assert length(a) == length(e)

    Enum.zip(a, e)
    |> Enum.each(fn {av, ev} ->
      assert abs(av - ev) <= tol, "mismatch: actual=#{av}, expected=#{ev}, tol=#{tol}"
    end)
  end

  defp raw_expr(out_t, op, args) do
    %{
      out_t
      | data: %Nx.Defn.Expr{id: make_ref(), op: op, args: args, context: out_t.data.context}
    }
  end

  defp raw_const(ref_t, val) do
    %{
      ref_t
      | shape: {},
        names: [],
        data: %Nx.Defn.Expr{
          id: make_ref(),
          op: :constant,
          args: [val],
          context: ref_t.data.context
        }
    }
  end

  defp raw_typed_const(ref_t, val, type) do
    %{
      ref_t
      | type: type,
        shape: {},
        names: [],
        data: %Nx.Defn.Expr{
          id: make_ref(),
          op: :constant,
          args: [val],
          context: ref_t.data.context
        }
    }
  end

  defp raw_as_type(in_t, dst_type) do
    %{
      in_t
      | type: dst_type,
        data: %Nx.Defn.Expr{
          id: make_ref(),
          op: :as_type,
          args: [in_t],
          context: in_t.data.context
        }
    }
  end

  defp raw_bcast(in_t, shape) do
    %{
      in_t
      | shape: shape,
        names: List.duplicate(nil, tuple_size(shape)),
        data: %Nx.Defn.Expr{
          id: make_ref(),
          op: :broadcast,
          args: [in_t, shape, []],
          context: in_t.data.context
        }
    }
  end

  defn canonical_loop_fn(x) do
    {_i, res} =
      while {i = Nx.tensor(0, type: :s32), acc = x}, Nx.less(i, 3) do
        y =
          acc
          |> Nx.reshape({8})
          |> Nx.reshape({2, 4})
          |> Nx.transpose(axes: [1, 0])
          |> Nx.transpose(axes: [1, 0])

        z =
          cond do
            Nx.greater(i, 0) -> Nx.negate(Nx.negate(Nx.add(y, 1.0)))
            true -> Nx.add(y, 2.0)
          end

        {Nx.add(i, 1), z}
      end

    res
  end

  describe "Canonicalize direct DAG invariants and bit-safety" do
    test "distinguishes +0.0 and -0.0 constant keys and preserves zero fresh node IDs" do
      pos0 = Canonicalize.float_const_key({:f, 32}, 0.0)
      neg0 = Canonicalize.float_const_key({:f, 32}, -0.0)
      assert pos0 != neg0
      assert Canonicalize.float_const_key({:f, 32}, :nan) == :non_finite

      # Synthetic DAG with view chains, signed-zero float ops, and unsafe ops
      dag = %{
        target: :cpu,
        inputs: [%{slot: 0, node_id: 0, kind: :param, shape: {2, 4}, type: {:f, 32}}],
        outputs: [
          %{slot: 0, node_id: 4, shape: {2, 4}, type: {:f, 32}},
          %{slot: 1, node_id: 6, shape: {2, 4}, type: {:f, 32}},
          %{slot: 2, node_id: 8, shape: {2, 4}, type: {:f, 32}},
          %{slot: 3, node_id: 10, shape: {2, 4}, type: {:f, 32}},
          %{slot: 4, node_id: 12, shape: {2, 4}, type: {:f, 32}},
          %{slot: 5, node_id: 14, shape: {2, 4}, type: {:f, 32}},
          %{slot: 6, node_id: 16, shape: {2, 4}, type: {:f, 32}}
        ],
        output_ids: [4, 6, 8, 10, 12, 14, 16],
        output_template: nil,
        nodes: %{
          0 => %{id: 0, op: :parameter, slot: 0, args: [], shape: {2, 4}, type: {:f, 32}},
          # reshape(reshape(x, {8}), {2, 4}) -> x (id 0)
          1 => %{id: 1, op: :reshape, args: [0], shape: {8}, type: {:f, 32}},
          2 => %{id: 2, op: :reshape, args: [1], shape: {2, 4}, type: {:f, 32}},
          # transpose(transpose(x, [1, 0]), [1, 0]) -> x (id 0)
          3 => %{id: 3, op: :transpose, axes: [1, 0], args: [2], shape: {4, 2}, type: {:f, 32}},
          4 => %{id: 4, op: :transpose, axes: [1, 0], args: [3], shape: {2, 4}, type: {:f, 32}},
          # x + (+0.0) MUST NOT fold (breaks -0.0)
          5 => %{id: 5, op: :constant, value: 0.0, args: [], shape: {2, 4}, type: {:f, 32}},
          6 => %{id: 6, op: :add, args: [0, 5], shape: {2, 4}, type: {:f, 32}},
          # x + (-0.0) MUST NOT fold (arithmetic quiets signaling NaNs)
          7 => %{id: 7, op: :constant, value: -0.0, args: [], shape: {2, 4}, type: {:f, 32}},
          8 => %{id: 8, op: :add, args: [0, 7], shape: {2, 4}, type: {:f, 32}},
          # x - (+0.0) MUST NOT fold (arithmetic quiets signaling NaNs)
          9 => %{id: 9, op: :constant, value: 0.0, args: [], shape: {2, 4}, type: {:f, 32}},
          10 => %{id: 10, op: :subtract, args: [0, 9], shape: {2, 4}, type: {:f, 32}},
          # x - (-0.0) MUST NOT fold
          11 => %{id: 11, op: :constant, value: -0.0, args: [], shape: {2, 4}, type: {:f, 32}},
          12 => %{id: 12, op: :subtract, args: [0, 11], shape: {2, 4}, type: {:f, 32}},
          # pow(x, 0.0) MUST NOT fold (NaN^0 = NaN)
          13 => %{id: 13, op: :constant, value: 0.0, args: [], shape: {2, 4}, type: {:f, 32}},
          14 => %{id: 14, op: :pow, args: [0, 13], shape: {2, 4}, type: {:f, 32}},
          # x * 0.0 MUST NOT fold (NaN * 0 = NaN)
          15 => %{id: 15, op: :constant, value: 0.0, args: [], shape: {2, 4}, type: {:f, 32}},
          16 => %{id: 16, op: :multiply, args: [0, 15], shape: {2, 4}, type: {:f, 32}},
          # Dead unreferenced node -> eliminated by DCE
          17 => %{id: 17, op: :exp, args: [0], shape: {2, 4}, type: {:f, 32}}
        },
        order: Enum.to_list(0..17)
      }

      orig_ids = MapSet.new(Map.keys(dag.nodes))
      canon = Canonicalize.run(dag)
      assert_strict_order!(canon)

      # Zero fresh node IDs created
      assert MapSet.subset?(MapSet.new(Map.keys(canon.nodes)), orig_ids)

      # Outputs: view chain 4->0; float arithmetic ops 6, 8, 10, 12, 14, 16 stay intact
      assert canon.output_ids == [0, 6, 8, 10, 12, 14, 16]
      assert Enum.map(canon.outputs, & &1.node_id) == [0, 6, 8, 10, 12, 14, 16]

      # Dead node 17 and folded view chain nodes pruned by DCE
      refute Map.has_key?(canon.nodes, 17)
      refute Map.has_key?(canon.nodes, 1)
      refute Map.has_key?(canon.nodes, 3)

      # Running again on canonicalized DAG is an exact no-op
      assert Canonicalize.run(canon) == canon
    end

    test "normalizes 1D param broadcast and extent-1 reductions without touching extent-1 sum or non-bool u8" do
      dag = %{
        target: :cpu,
        inputs: [
          %{slot: 0, node_id: 0, kind: :param, shape: {4}, type: {:f, 32}},
          %{slot: 1, node_id: 1, kind: :param, shape: {2, 1, 4}, type: {:f, 32}},
          %{slot: 2, node_id: 2, kind: :param, shape: {2, 1}, type: {:u, 8}}
        ],
        outputs: [
          %{slot: 0, node_id: 4, shape: {2, 3, 4}, type: {:f, 32}},
          %{slot: 1, node_id: 5, shape: {2, 4}, type: {:f, 32}},
          %{slot: 2, node_id: 6, shape: {2, 4}, type: {:f, 32}},
          %{slot: 3, node_id: 7, shape: {2, 4}, type: {:f, 32}},
          %{slot: 4, node_id: 8, shape: {2, 4}, type: {:f, 32}},
          %{slot: 5, node_id: 9, shape: {2}, type: {:u, 8}},
          %{slot: 6, node_id: 11, shape: {2}, type: {:u, 8}}
        ],
        output_ids: [4, 5, 6, 7, 8, 9, 11],
        output_template: nil,
        nodes: %{
          0 => %{id: 0, op: :parameter, slot: 0, args: [], shape: {4}, type: {:f, 32}},
          1 => %{id: 1, op: :parameter, slot: 1, args: [], shape: {2, 1, 4}, type: {:f, 32}},
          2 => %{id: 2, op: :parameter, slot: 2, args: [], shape: {2, 1}, type: {:u, 8}},
          # reshape({4} -> {1, 1, 4}) |> broadcast([0, 1, 2], {2, 3, 4}) -> broadcast(0, [2])
          3 => %{id: 3, op: :reshape, args: [0], shape: {1, 1, 4}, type: {:f, 32}},
          4 => %{
            id: 4,
            op: :broadcast,
            axes: [0, 1, 2],
            args: [3],
            shape: {2, 3, 4},
            type: {:f, 32}
          },
          # extent-1 reduce_max, reduce_min, product -> reshape
          5 => %{
            id: 5,
            op: :reduce_max,
            axes: [1],
            keep_axes: false,
            args: [1],
            shape: {2, 4},
            type: {:f, 32}
          },
          6 => %{
            id: 6,
            op: :reduce_min,
            axes: [1],
            keep_axes: false,
            args: [1],
            shape: {2, 4},
            type: {:f, 32}
          },
          7 => %{
            id: 7,
            op: :product,
            axes: [1],
            keep_axes: false,
            args: [1],
            shape: {2, 4},
            type: {:f, 32}
          },
          # extent-1 sum MUST NOT rewrite (CPU sum([-0.0]) == +0.0)
          8 => %{
            id: 8,
            op: :sum,
            axes: [1],
            keep_axes: false,
            args: [1],
            shape: {2, 4},
            type: {:f, 32}
          },
          # extent-1 any on raw u8 param MUST NOT rewrite (any([2]) == 1)
          9 => %{
            id: 9,
            op: :any,
            axes: [1],
            keep_axes: false,
            args: [2],
            shape: {2},
            type: {:u, 8}
          },
          # extent-1 any on compare result IS boolean {0,1} -> reshape
          10 => %{id: 10, op: :equal, args: [2, 2], shape: {2, 1}, type: {:u, 8}},
          11 => %{
            id: 11,
            op: :any,
            axes: [1],
            keep_axes: false,
            args: [10],
            shape: {2},
            type: {:u, 8}
          }
        },
        order: Enum.to_list(0..11)
      }

      canon = Canonicalize.run(dag)
      assert_strict_order!(canon)

      assert %{op: :broadcast, args: [0], axes: [2]} = canon.nodes[4]
      refute Map.has_key?(canon.nodes, 3)

      assert %{op: :reshape, args: [1], shape: {2, 4}} = canon.nodes[5]
      assert %{op: :reshape, args: [1], shape: {2, 4}} = canon.nodes[6]
      assert %{op: :reshape, args: [1], shape: {2, 4}} = canon.nodes[7]
      assert %{op: :sum, args: [1]} = canon.nodes[8]
      assert %{op: :any, args: [2]} = canon.nodes[9]
      assert %{op: :reshape, args: [10], shape: {2}} = canon.nodes[11]

      # Single-column softmax must still fuse to [:softmax]
      sm_fn = fn x ->
        m = Nx.reduce_max(x, axes: [-1], keep_axes: true)
        e = Nx.exp(Nx.subtract(x, m))
        Nx.divide(e, Nx.sum(e, axes: [-1], keep_axes: true))
      end

      {g_sm, _} = Dynamic.build_graph(sm_fn, [Nx.template({4, 1}, :f32)], device: :cpu)
      assert Enum.map(g_sm.stages, &elem(&1, 0)) == [:softmax]
    end

    test "DCE preserves effectful io_call and all siblings of live multi-output ops" do
      dag = %{
        target: :cpu,
        inputs: [%{slot: 0, node_id: 0, kind: :param, shape: {4, 4}, type: {:f, 32}}],
        outputs: [%{slot: 0, node_id: 2, shape: {4}, type: {:f, 32}}],
        output_ids: [2],
        output_template: nil,
        nodes: %{
          0 => %{id: 0, op: :parameter, slot: 0, args: [], shape: {4, 4}, type: {:f, 32}},
          # Effectful io_call whose output is not returned must stay live
          1 => %{
            id: 1,
            op: :io_call,
            group_id: :io1,
            output_index: 0,
            output_ids: [1],
            args: [0],
            shape: {4, 4},
            type: {:f, 32}
          },
          # Multi-output eigh where only output 0 (id 2) is returned; sibling id 3 MUST stay live
          2 => %{
            id: 2,
            op: :eigh,
            group_id: :eigh1,
            output_index: 0,
            output_ids: [2, 3],
            args: [0],
            shape: {4},
            type: {:f, 32}
          },
          3 => %{
            id: 3,
            op: :eigh,
            group_id: :eigh1,
            output_index: 1,
            output_ids: [2, 3],
            args: [0],
            shape: {4, 4},
            type: {:f, 32}
          },
          # Dead computation reading sibling 3 -> pruned, while sibling 3 stays
          4 => %{id: 4, op: :negate, args: [3], shape: {4, 4}, type: {:f, 32}}
        },
        order: [0, 1, 2, 3, 4]
      }

      canon = Canonicalize.run(dag)
      assert_strict_order!(canon)
      # Dead computation reading sibling 3 -> pruned, while sibling 3 stays
      assert canon.order == [0, 1, 2, 3]
      assert Map.has_key?(canon.nodes, 1)
      assert Map.has_key?(canon.nodes, 2)
      assert Map.has_key?(canon.nodes, 3)
      refute Map.has_key?(canon.nodes, 4)

      # DCE must also preserve :custom_kernel even when multiplied by integer 0
      ck_dag = %{
        target: :cpu,
        inputs: [%{slot: 0, node_id: 0, kind: :param, shape: {4}, type: {:s, 32}}],
        outputs: [%{slot: 0, node_id: 3, shape: {4}, type: {:s, 32}}],
        output_ids: [3],
        output_template: nil,
        nodes: %{
          0 => %{id: 0, op: :parameter, slot: 0, args: [], shape: {4}, type: {:s, 32}},
          1 => %{id: 1, op: :custom_kernel, args: [0], shape: {4}, type: {:s, 32}},
          2 => %{id: 2, op: :constant, value: 0, args: [], shape: {}, type: {:s, 32}},
          3 => %{id: 3, op: :multiply, args: [1, 2], shape: {4}, type: {:s, 32}}
        },
        order: [0, 1, 2, 3]
      }

      ck_canon = Canonicalize.run(ck_dag)
      assert_strict_order!(ck_canon)
      assert Map.has_key?(ck_canon.nodes, 1)
      assert 1 in ck_canon.order
      assert %{op: :constant, value: 0} = ck_canon.nodes[3]

      # Deeply nested multi-output :cond canonicalizes in O(V+E), never exponential 8^10
      base_nodes = %{0 => %{id: 0, op: :parameter, slot: 0, args: [], shape: {}, type: {:u, 8}}}

      {nested_nodes, top_oids, _next_id} =
        Enum.reduce(1..10, {base_nodes, [0], 1}, fn _depth, {nmap, inner_outs, nid} ->
          cond_oids = Enum.to_list(nid..(nid + 7))

          branch_sub = %{
            order: if(inner_outs == [0], do: [], else: inner_outs),
            output_ids:
              Enum.map(0..7, fn i -> Enum.at(inner_outs, rem(i, length(inner_outs))) end),
            external_ids: [0]
          }

          else_sub = %{order: [], output_ids: List.duplicate(0, 8), external_ids: [0]}
          pred_sub = %{order: [], output_ids: [0], external_ids: [0]}

          nmap =
            Enum.with_index(cond_oids)
            |> Enum.reduce(nmap, fn {oid, oidx}, acc ->
              Map.put(acc, oid, %{
                id: oid,
                op: :cond,
                output_index: oidx,
                output_ids: cond_oids,
                clauses: [%{pred_sub: pred_sub, branch_sub: branch_sub}],
                else_sub: else_sub,
                args: [0],
                shape: {},
                type: {:u, 8}
              })
            end)

          {nmap, cond_oids, nid + 8}
        end)

      nested_dag = %{
        target: :cpu,
        inputs: [%{slot: 0, node_id: 0, kind: :param, shape: {}, type: {:u, 8}}],
        outputs: [%{slot: 0, node_id: hd(top_oids), shape: {}, type: {:u, 8}}],
        output_ids: [hd(top_oids)],
        output_template: nil,
        nodes: nested_nodes,
        order: [0 | top_oids]
      }

      {us, nested_canon} = :timer.tc(fn -> Canonicalize.run(nested_dag) end)
      assert us < 250_000, "expected O(V+E) canonicalization (<250ms), took #{us}us"
      assert nested_canon.output_ids == [hd(top_oids)]
    end

    test "scalar {} constant identities fire for exact ops while retaining sNaN-quieting float ops and FP8 conversions" do
      # 1. Direct scalar pow(x, 2.0) and integer identities fire; sNaN-quieting float binops
      #    (x * 1.0, x + -0.0, x * -1.0, pow(x, 1.0), broadcast pow(x, 2.0)) stay intact.
      dag = %{
        target: :cpu,
        inputs: [
          %{slot: 0, node_id: 0, kind: :param, shape: {2, 4}, type: {:f, 32}},
          %{slot: 1, node_id: 1, kind: :param, shape: {2, 4}, type: {:s, 32}}
        ],
        outputs: [
          %{slot: 0, node_id: 3, shape: {2, 4}, type: {:f, 32}},
          %{slot: 1, node_id: 5, shape: {2, 4}, type: {:f, 32}},
          %{slot: 2, node_id: 7, shape: {2, 4}, type: {:f, 32}},
          %{slot: 3, node_id: 9, shape: {2, 4}, type: {:f, 32}},
          %{slot: 4, node_id: 11, shape: {2, 4}, type: {:s, 32}},
          %{slot: 5, node_id: 13, shape: {2, 4}, type: {:s, 32}},
          %{slot: 6, node_id: 15, shape: {2, 4}, type: {:s, 32}},
          %{slot: 7, node_id: 17, shape: {2, 4}, type: {:f, 32}}
        ],
        output_ids: [3, 5, 7, 9, 11, 13, 15, 17],
        output_template: nil,
        nodes: %{
          0 => %{id: 0, op: :parameter, slot: 0, args: [], shape: {2, 4}, type: {:f, 32}},
          1 => %{id: 1, op: :parameter, slot: 1, args: [], shape: {2, 4}, type: {:s, 32}},
          # float pow(x, 2.0) -> stays :pow (preserves _dfm_pow qNaN payload after exponent redirection)
          2 => %{id: 2, op: :constant, value: 2.0, args: [], shape: {}, type: {:f, 32}},
          3 => %{id: 3, op: :pow, args: [0, 2], shape: {2, 4}, type: {:f, 32}},
          # x * scalar 1.0 -> stays :multiply (preserves sNaN quieting)
          4 => %{id: 4, op: :constant, value: 1.0, args: [], shape: {}, type: {:f, 32}},
          5 => %{id: 5, op: :multiply, args: [0, 4], shape: {2, 4}, type: {:f, 32}},
          # x + scalar -0.0 -> stays :add (preserves sNaN quieting)
          6 => %{id: 6, op: :constant, value: -0.0, args: [], shape: {}, type: {:f, 32}},
          7 => %{id: 7, op: :add, args: [0, 6], shape: {2, 4}, type: {:f, 32}},
          # x * scalar -1.0 -> stays :multiply (preserves NaN sign bit)
          8 => %{id: 8, op: :constant, value: -1.0, args: [], shape: {}, type: {:f, 32}},
          9 => %{id: 9, op: :multiply, args: [0, 8], shape: {2, 4}, type: {:f, 32}},
          # signed int x * scalar -1 -> negate(x)
          10 => %{id: 10, op: :constant, value: -1, args: [], shape: {}, type: {:s, 32}},
          11 => %{id: 11, op: :multiply, args: [1, 10], shape: {2, 4}, type: {:s, 32}},
          # int pow(x, scalar 0) -> constant(1)
          12 => %{id: 12, op: :constant, value: 0, args: [], shape: {}, type: {:s, 32}},
          13 => %{id: 13, op: :pow, args: [1, 12], shape: {2, 4}, type: {:s, 32}},
          # int pow(x, scalar 2) -> multiply(x, x)
          14 => %{id: 14, op: :constant, value: 2, args: [], shape: {}, type: {:s, 32}},
          15 => %{id: 15, op: :pow, args: [1, 14], shape: {2, 4}, type: {:s, 32}},
          # broadcast pow(x, broadcast(2.0)) -> stays :pow (matches _dfm_pow NaN payload)
          16 => %{id: 16, op: :broadcast, axes: [], args: [2], shape: {2, 4}, type: {:f, 32}},
          17 => %{id: 17, op: :pow, args: [0, 16], shape: {2, 4}, type: {:f, 32}}
        },
        order: Enum.to_list(0..17)
      }

      canon = Canonicalize.run(dag)
      assert_strict_order!(canon)
      assert %{op: :pow, args: [0, 2]} = canon.nodes[3]
      assert %{op: :multiply, args: [0, 4]} = canon.nodes[5]
      assert %{op: :add, args: [0, 6]} = canon.nodes[7]
      assert %{op: :multiply, args: [0, 8]} = canon.nodes[9]
      assert %{op: :negate, args: [1]} = canon.nodes[11]
      assert %{op: :constant, value: 1, shape: {2, 4}} = canon.nodes[13]
      assert %{op: :multiply, args: [1, 1]} = canon.nodes[15]
      assert %{op: :pow, args: [0, 16]} = canon.nodes[17]

      # 2. FP8 conversion-eliminating identities MUST NOT fire (preserves E5M2 NaN canonicalization)
      for fp8_t <- [{:f, 8}, {:f8_e4m3fn, 8}] do
        fp8_dag = %{
          target: :cpu,
          inputs: [
            %{slot: 0, node_id: 0, kind: :param, shape: {2, 1}, type: fp8_t},
            %{slot: 1, node_id: 1, kind: :param, shape: {2, 1}, type: {:u, 8}}
          ],
          outputs: [
            %{slot: 0, node_id: 3, shape: {2, 1}, type: fp8_t},
            %{slot: 1, node_id: 5, shape: {2, 1}, type: fp8_t},
            %{slot: 2, node_id: 6, shape: {2, 1}, type: fp8_t},
            %{slot: 3, node_id: 7, shape: {2, 1}, type: fp8_t},
            %{slot: 4, node_id: 8, shape: {2}, type: fp8_t}
          ],
          output_ids: [3, 5, 6, 7, 8],
          output_template: nil,
          nodes: %{
            0 => %{id: 0, op: :parameter, slot: 0, args: [], shape: {2, 1}, type: fp8_t},
            1 => %{id: 1, op: :parameter, slot: 1, args: [], shape: {2, 1}, type: {:u, 8}},
            2 => %{id: 2, op: :negate, args: [0], shape: {2, 1}, type: fp8_t},
            3 => %{id: 3, op: :negate, args: [2], shape: {2, 1}, type: fp8_t},
            4 => %{id: 4, op: :abs, args: [0], shape: {2, 1}, type: fp8_t},
            5 => %{id: 5, op: :abs, args: [4], shape: {2, 1}, type: fp8_t},
            6 => %{id: 6, op: :select, args: [1, 0, 0], shape: {2, 1}, type: fp8_t},
            7 => %{id: 7, op: :max, args: [0, 0], shape: {2, 1}, type: fp8_t},
            8 => %{
              id: 8,
              op: :reduce_max,
              axes: [1],
              keep_axes: false,
              args: [0],
              shape: {2},
              type: fp8_t
            }
          },
          order: Enum.to_list(0..8)
        }

        fp8_canon = Canonicalize.run(fp8_dag)
        assert fp8_canon.output_ids == [3, 5, 6, 7, 8]
        assert %{op: :negate, args: [2]} = fp8_canon.nodes[3]
        assert %{op: :abs, args: [4]} = fp8_canon.nodes[5]
        assert %{op: :select, args: [1, 0, 0]} = fp8_canon.nodes[6]
        assert %{op: :max, args: [0, 0]} = fp8_canon.nodes[7]
        assert %{op: :reduce_max, args: [0]} = fp8_canon.nodes[8]
      end
    end
  end

  describe "end-to-end bit-exact canonicalization on CPU" do
    test "preserves signed zeros, NaN, Inf, and wraparound integers through compiled execution" do
      # Floats with -0.0, +0.0, NaN, +Inf, -Inf, finite values
      f_in =
        Nx.from_binary(
          <<0x80000000::unsigned-little-32, 0x00000000::unsigned-little-32,
            0x7FC00000::unsigned-little-32, 0x7F800000::unsigned-little-32,
            0xFF800000::unsigned-little-32, 0xBF800000::unsigned-little-32,
            0x40400000::unsigned-little-32, 0x00000001::unsigned-little-32>>,
          :f32
        )
        |> Nx.reshape({2, 4})

      float_fn = fn x ->
        x1 = x |> Nx.reshape({8}) |> Nx.reshape({2, 4})
        x2 = x1 |> Nx.transpose(axes: [1, 0]) |> Nx.transpose(axes: [1, 0])
        x3 = Nx.negate(Nx.negate(x2))
        x4 = Nx.multiply(x3, Nx.as_type(Nx.tensor(1.0), :f32))
        x5 = Nx.select(Nx.greater(x4, 0.0), x4, x4)
        p2 = Nx.pow(x5, 2.0)
        p1 = Nx.pow(x5, 1.0)
        neg_mul = Nx.multiply(x5, Nx.as_type(Nx.tensor(-1.0), :f32))
        {p1, p2, neg_mul}
      end

      compiled = DarkFlameMaster.compile(float_fn, [Nx.template({2, 4}, :f32)], device: :cpu)
      {p1, p2, neg_mul} = compiled.(f_in)

      ref_neg_mul =
        DarkFlameMaster.compile(
          fn x -> Nx.multiply(x, Nx.tensor(-1.0, type: :f32)) end,
          [Nx.template({2, 4}, :f32)],
          device: :cpu
        ).(f_in)

      assert_bit_equal!(p1, f_in)
      assert_bit_equal!(p2, Nx.multiply(f_in, f_in))
      assert_bit_equal!(neg_mul, ref_neg_mul)

      # Signaling-NaN (0x7F800001) quieting and _dfm_pow quiet-NaN payload canonicalization
      # (Raw Expr nodes bypass Nx.Defn.Expr eager folding so every op reaches Graph.Canonicalize.)
      snan_f32 = Nx.from_binary(<<0x7F800001::unsigned-little-32>>, :f32)

      snan_arith_fn = fn x ->
        one = raw_expr(x, :broadcast, [raw_const(x, 1.0), {1}, []])
        pos0 = raw_expr(x, :broadcast, [raw_const(x, 0.0), {1}, []])
        neg0 = raw_expr(x, :broadcast, [raw_const(x, -0.0), {1}, []])

        {
          Nx.bitcast(raw_expr(x, :multiply, [x, one]), :u32),
          Nx.bitcast(raw_expr(x, :add, [x, neg0]), :u32),
          Nx.bitcast(raw_expr(x, :subtract, [x, pos0]), :u32),
          Nx.bitcast(raw_expr(x, :divide, [x, one]), :u32),
          Nx.bitcast(Nx.max(x, x), :u32),
          Nx.bitcast(Nx.min(x, x), :u32),
          Nx.bitcast(Nx.negate(Nx.negate(x)), :u32),
          Nx.bitcast(Nx.abs(Nx.abs(x)), :u32),
          Nx.bitcast(Nx.select(Nx.greater(x, 0.0), x, x), :u32)
        }
      end

      snan_src = DarkFlameMaster.to_mojo(snan_arith_fn, [Nx.template({1}, :f32)], device: :cpu)
      assert snan_src =~ ") * ("
      assert snan_src =~ ") + ("
      assert snan_src =~ ") - ("
      assert snan_src =~ ") / ("
      assert snan_src =~ "_dfm_fmax("
      assert snan_src =~ "_dfm_fmin("

      snan_comp = DarkFlameMaster.compile(snan_arith_fn, [Nx.template({1}, :f32)], device: :cpu)
      {_m1, _a0, _s0, _d1, mx, mn, nn, aa, sel} = snan_comp.(snan_f32)

      for quieted <- [mx, mn] do
        [w] = Nx.to_flat_list(quieted)

        assert Bitwise.band(w, 0x7FC00000) == 0x7FC00000,
               "expected quieted NaN, got 0x#{Integer.to_string(w, 16)}"
      end

      assert Nx.to_flat_list(nn) == [0x7F800001]
      assert Nx.to_flat_list(aa) == [0x7F800001]
      assert Nx.to_flat_list(sel) == [0x7F800001]

      # Unit-extent f16 product must NOT be eliminated to a view (preserves f16 -> f32 -> f16 cast)
      snan_f16 = Nx.from_binary(<<0x7C01::unsigned-little-16>>, :f16) |> Nx.reshape({1, 1})
      f16_prod_fn = fn x -> Nx.bitcast(Nx.product(x, axes: [1]), :u16) end

      g_f16_prod =
        DarkFlameMaster.to_graph(f16_prod_fn, [Nx.template({1, 1}, :f16)], device: :cpu)

      assert [{:reduce, %{op: :product}}] = g_f16_prod.stages

      src_f16_prod =
        DarkFlameMaster.to_mojo(f16_prod_fn, [Nx.template({1, 1}, :f16)], device: :cpu)

      assert src_f16_prod =~ ".cast[DType.float32]()"

      f16_prod_comp =
        DarkFlameMaster.compile(f16_prod_fn, [Nx.template({1, 1}, :f16)], device: :cpu)

      [f16_w] = Nx.to_flat_list(f16_prod_comp.(snan_f16))
      assert Bitwise.band(f16_w, 0x7C00) == 0x7C00 and Bitwise.band(f16_w, 0x03FF) != 0

      # Distinct quiet-NaN payloads in pow(x, 1.0), broadcast pow(x, 2.0), and redirected
      # pow(x, negate(negate(2.0))) stay on _dfm_pow (preserving canonical NaN payload).
      qnan_pair =
        Nx.from_binary(<<0x7FC00001::unsigned-little-32, 0x7FC00002::unsigned-little-32>>, :f32)

      qnan_pow_fn = fn x ->
        one_s = raw_const(x, 1.0)
        two_s = raw_const(x, 2.0)
        two_b = raw_expr(x, :broadcast, [two_s, {2}, []])
        two_nn = raw_expr(two_s, :negate, [raw_expr(two_s, :negate, [two_s])])

        {
          Nx.bitcast(raw_expr(x, :pow, [x, one_s]), :u32),
          Nx.bitcast(raw_expr(x, :pow, [x, two_b]), :u32),
          Nx.bitcast(raw_expr(x, :pow, [x, two_nn]), :u32)
        }
      end

      qnan_src = DarkFlameMaster.to_mojo(qnan_pow_fn, [Nx.template({2}, :f32)], device: :cpu)
      assert qnan_src =~ "_dfm_pow("

      qnan_comp = DarkFlameMaster.compile(qnan_pow_fn, [Nx.template({2}, :f32)], device: :cpu)
      {qp1, qp2, qp3} = qnan_comp.(qnan_pair)
      [p1a, p1b] = Nx.to_flat_list(qp1)
      [p2a, p2b] = Nx.to_flat_list(qp2)
      [p3a, p3b] = Nx.to_flat_list(qp3)
      assert p1a == p1b
      assert p2a == p2b
      assert p3a == p3b

      # Rank-0 ({}) scalar float pow must never redirect non-constant exponents onto constant 2 or 3
      qnan_scalar = Nx.from_binary(<<0x7FC00001::unsigned-little-32>>, :f32) |> Nx.reshape({})
      pred_true = Nx.tensor(1, type: :u8)

      scalar_pow_select_fn = fn x, p ->
        c2 = raw_const(x, 2.0)
        e_sel = raw_expr(c2, :select, [p, c2, c2])
        Nx.bitcast(raw_expr(x, :pow, [x, e_sel]), :u32)
      end

      scalar_pow_nn2_fn = fn x ->
        c2 = raw_const(x, 2.0)
        e_nn2 = raw_expr(c2, :negate, [raw_expr(c2, :negate, [c2])])
        Nx.bitcast(raw_expr(x, :pow, [x, e_nn2]), :u32)
      end

      scalar_pow_nn3_fn = fn x ->
        c3 = raw_const(x, 3.0)
        e_nn3 = raw_expr(c3, :negate, [raw_expr(c3, :negate, [c3])])
        Nx.bitcast(raw_expr(x, :pow, [x, e_nn3]), :u32)
      end

      scalar_pow_ref_fn = fn x, exp_val ->
        Nx.bitcast(Nx.pow(x, exp_val), :u32)
      end

      ref_pow2_bits =
        DarkFlameMaster.compile(scalar_pow_ref_fn, [Nx.template({}, :f32), Nx.template({}, :f32)],
          device: :cpu
        ).(qnan_scalar, Nx.tensor(2.0, type: :f32))

      ref_pow3_bits =
        DarkFlameMaster.compile(scalar_pow_ref_fn, [Nx.template({}, :f32), Nx.template({}, :f32)],
          device: :cpu
        ).(qnan_scalar, Nx.tensor(3.0, type: :f32))

      src_sel =
        DarkFlameMaster.to_mojo(
          scalar_pow_select_fn,
          [Nx.template({}, :f32), Nx.template({}, :u8)],
          device: :cpu
        )

      assert src_sel =~ "_dfm_pow("

      got_sel =
        DarkFlameMaster.compile(
          scalar_pow_select_fn,
          [Nx.template({}, :f32), Nx.template({}, :u8)],
          device: :cpu
        ).(qnan_scalar, pred_true)

      assert_bit_equal!(got_sel, ref_pow2_bits)

      src_nn2 =
        DarkFlameMaster.to_mojo(scalar_pow_nn2_fn, [Nx.template({}, :f32)], device: :cpu)

      assert src_nn2 =~ "_dfm_pow("

      got_nn2 =
        DarkFlameMaster.compile(scalar_pow_nn2_fn, [Nx.template({}, :f32)], device: :cpu).(
          qnan_scalar
        )

      assert_bit_equal!(got_nn2, ref_pow2_bits)

      src_nn3 =
        DarkFlameMaster.to_mojo(scalar_pow_nn3_fn, [Nx.template({}, :f32)], device: :cpu)

      assert src_nn3 =~ "_dfm_pow("

      got_nn3 =
        DarkFlameMaster.compile(scalar_pow_nn3_fn, [Nx.template({}, :f32)], device: :cpu).(
          qnan_scalar
        )

      assert_bit_equal!(got_nn3, ref_pow3_bits)

      # Integer wraparound identities (including s32 INT_MIN = -2147483648)
      i_in = Nx.tensor([-2_147_483_648, -7, 0, 1, 42, 2_147_483_647], type: :s32)

      int_fn = fn x ->
        a = Nx.negate(Nx.negate(x))
        b = Nx.multiply(a, Nx.as_type(Nx.tensor(-1), :s32))
        c = Nx.subtract(x, x)
        d = Nx.bitwise_xor(x, x)
        e = Nx.pow(x, 2)
        f = Nx.pow(x, 0)
        {a, b, c, d, e, f}
      end

      icomp = DarkFlameMaster.compile(int_fn, [Nx.template({6}, :s32)], device: :cpu)
      {a, b, c, d, e, f} = icomp.(i_in)

      assert_bit_equal!(a, i_in)
      assert_bit_equal!(b, Nx.negate(i_in))
      assert_bit_equal!(c, Nx.broadcast(Nx.tensor(0, type: :s32), {6}))
      assert_bit_equal!(d, Nx.broadcast(Nx.tensor(0, type: :s32), {6}))
      assert_bit_equal!(e, Nx.multiply(i_in, i_in))
      assert_bit_equal!(f, Nx.broadcast(Nx.tensor(1, type: :s32), {6}))

      # Live CPU E5M2 0x7F NaN payload canonicalization: negate(negate(0x7F)) |> bitcast(:u8)
      # MUST preserve the f32 round-trip canonicalization to 0x7E (NOT elide to raw 0x7F).
      fp8_nn_fn = fn x -> x |> Nx.negate() |> Nx.negate() |> Nx.bitcast(:u8) end
      fp8_in = Nx.from_binary(<<0x7F, 0x3C>>, :f8)
      fp8_comp = DarkFlameMaster.compile(fp8_nn_fn, [Nx.template({2}, :f8)], device: :cpu)
      assert Nx.to_binary(fp8_comp.(fp8_in)) == <<0x7E, 0x3C>>
    end

    test "canonicalizes inside :cond and :while subgraphs cleanly" do
      x = Nx.iota({2, 4}, type: :f32)

      compiled =
        DarkFlameMaster.compile(&canonical_loop_fn/1, [Nx.template({2, 4}, :f32)], device: :cpu)

      actual = compiled.(x)
      expected = Nx.add(x, 4.0)
      assert_close!(actual, expected, 1.0e-5)
    end
  end

  describe "RMSNorm / LayerNorm pow(..., -0.5) and RoPE Form C matcher cleanups" do
    defp rms_norm_pow_expr(x, gamma, eps) do
      mean_sq = Nx.mean(Nx.pow(x, 2), axes: [-1], keep_axes: true)
      inv = Nx.pow(Nx.add(mean_sq, eps), -0.5)
      Nx.multiply(Nx.multiply(x, inv), gamma)
    end

    defp layer_norm_pow_expr(x, gamma, beta, eps) do
      mean = Nx.mean(x, axes: [-1], keep_axes: true)
      centered = Nx.subtract(x, mean)
      var = Nx.mean(Nx.multiply(centered, centered), axes: [-1], keep_axes: true)
      inv = Nx.pow(Nx.add(var, eps), -0.5)
      Nx.add(Nx.multiply(Nx.multiply(centered, inv), gamma), beta)
    end

    defp rope_interleaved_expr(x, cos, sin) do
      {b, h, s, d} = Nx.shape(x)
      half = div(d, 2)
      xr = Nx.reshape(x, {b, h, s, half, 2})
      xe = xr |> Nx.slice_along_axis(0, 1, axis: -1) |> Nx.squeeze(axes: [-1])
      xo = xr |> Nx.slice_along_axis(1, 1, axis: -1) |> Nx.squeeze(axes: [-1])
      oe = Nx.subtract(Nx.multiply(xe, cos), Nx.multiply(xo, sin))
      oo = Nx.add(Nx.multiply(xo, cos), Nx.multiply(xe, sin))
      Nx.stack([oe, oo], axis: -1) |> Nx.reshape({b, h, s, d})
    end

    test "fuses pow(mean + eps, -0.5) RMSNorm and LayerNorm when eps > 0, rejects eps == 0.0" do
      x_t = Nx.template({4, 32}, :f32)
      g_t = Nx.template({32}, :f32)
      b_t = Nx.template({32}, :f32)

      # Positive eps fuses cleanly
      {rms_g, _} =
        Dynamic.build_graph(
          fn x, g -> rms_norm_pow_expr(x, g, 1.0e-5) end,
          [x_t, g_t],
          device: :cpu
        )

      assert Enum.any?(rms_g.stages, &match?({:rms_norm, _}, &1))

      {ln_g, _} =
        Dynamic.build_graph(
          fn x, g, b -> layer_norm_pow_expr(x, g, b, 1.0e-5) end,
          [x_t, g_t, b_t],
          device: :cpu
        )

      assert Enum.any?(ln_g.stages, &match?({:layer_norm, _}, &1))

      # Zero and negative eps MUST NOT fuse pow(..., -0.5) into rsqrt (while rsqrt(var + 0.0) still fuses;
      # raw :add Expr nodes bypass Nx.Defn.Expr's x + 0.0 folding so the exact matcher guard is tested)
      {ln_rsqrt_zero_g, _} =
        Dynamic.build_graph(
          fn x, g, b ->
            mean = Nx.mean(x, axes: [-1], keep_axes: true)
            centered = Nx.subtract(x, mean)
            var = Nx.mean(Nx.multiply(centered, centered), axes: [-1], keep_axes: true)
            zero_eps = raw_expr(var, :broadcast, [raw_const(var, 0.0), Nx.shape(var), []])
            inv = Nx.rsqrt(raw_expr(var, :add, [var, zero_eps]))
            Nx.add(Nx.multiply(Nx.multiply(centered, inv), g), b)
          end,
          [x_t, g_t, b_t],
          device: :cpu
        )

      assert Enum.any?(ln_rsqrt_zero_g.stages, &match?({:layer_norm, _}, &1))

      for bad_eps <- [0.0, -1.0e-5] do
        {rms_bad_g, _} =
          Dynamic.build_graph(
            fn x, g ->
              mean_sq = Nx.mean(Nx.pow(x, 2), axes: [-1], keep_axes: true)

              eps_b =
                raw_expr(mean_sq, :broadcast, [raw_const(mean_sq, bad_eps), Nx.shape(mean_sq), []])

              inv = Nx.pow(raw_expr(mean_sq, :add, [mean_sq, eps_b]), -0.5)
              Nx.multiply(Nx.multiply(x, inv), g)
            end,
            [x_t, g_t],
            device: :cpu
          )

        refute Enum.any?(rms_bad_g.stages, &match?({:rms_norm, _}, &1))

        {ln_bad_g, _} =
          Dynamic.build_graph(
            fn x, g, b ->
              mean = Nx.mean(x, axes: [-1], keep_axes: true)
              centered = Nx.subtract(x, mean)
              var = Nx.mean(Nx.multiply(centered, centered), axes: [-1], keep_axes: true)
              eps_b = raw_expr(var, :broadcast, [raw_const(var, bad_eps), Nx.shape(var), []])
              inv = Nx.pow(raw_expr(var, :add, [var, eps_b]), -0.5)
              Nx.add(Nx.multiply(Nx.multiply(centered, inv), g), b)
            end,
            [x_t, g_t, b_t],
            device: :cpu
          )

        refute Enum.any?(ln_bad_g.stages, &match?({:layer_norm, _}, &1))
      end

      # Typed constant narrowing constructed directly in IR (never pre-folded by Nx):
      # broadcast(-0.5) |> as_type(:s32) |> as_type(:f32) truncates to 0.0 -> must NOT fuse RMSNorm
      trunc_exp_rms = fn x ->
        m = Nx.divide(Nx.sum(Nx.multiply(x, x), axes: [1], keep_axes: true), 16.0)
        c_neg_half = raw_const(m, -0.5)
        b_neg_half = raw_expr(m, :broadcast, [c_neg_half, {2, 1}, []])
        e = b_neg_half |> raw_as_type({:s, 32}) |> raw_as_type({:f, 32})
        Nx.multiply(x, raw_expr(m, :pow, [Nx.add(m, 3.0), e]))
      end

      x_ones = Nx.broadcast(Nx.tensor(1.0, type: :f32), {2, 16})

      {g_trunc, _} =
        Dynamic.build_graph(trunc_exp_rms, [Nx.template({2, 16}, :f32)], device: :cpu)

      assert Enum.any?(Map.values(g_trunc.nodes), &(&1.op == :as_type))
      refute Enum.any?(g_trunc.stages, &match?({:rms_norm, _}, &1))

      trunc_comp =
        DarkFlameMaster.compile(trunc_exp_rms, [Nx.template({2, 16}, :f32)], device: :cpu)

      assert_close!(trunc_comp.(x_ones), x_ones, 1.0e-6)

      # f32 intermediate rounding in eval_const_node/2 (broadcast first so ops stay in {2, 1} stage):
      # a = 16777216.0; a - (a + 0.5) == 0.0 in f32 (NOT -0.5 as in f64)
      f32_round_rms = fn x ->
        m = Nx.divide(Nx.sum(Nx.multiply(x, x), axes: [1], keep_axes: true), 16.0)
        a = raw_bcast(raw_const(m, 16_777_216.0), {2, 1})
        half = raw_bcast(raw_const(m, 0.5), {2, 1})
        ap = raw_expr(a, :add, [a, half])
        e = raw_expr(a, :subtract, [a, ap])
        Nx.multiply(x, raw_expr(m, :pow, [Nx.add(m, 3.0), e]))
      end

      {g_f32_r, _} =
        Dynamic.build_graph(f32_round_rms, [Nx.template({2, 16}, :f32)], device: :cpu)

      refute Enum.any?(g_f32_r.stages, &match?({:rms_norm, _}, &1))

      # Companion proving eval_const_node evaluated (a - (a + 0.5)) == 0.0: subtracting 0.5 yields -0.5 -> fuses
      f32_round_pos_rms = fn x ->
        m = Nx.divide(Nx.sum(Nx.multiply(x, x), axes: [1], keep_axes: true), 16.0)
        a = raw_bcast(raw_const(m, 16_777_216.0), {2, 1})
        half = raw_bcast(raw_const(m, 0.5), {2, 1})
        ap = raw_expr(a, :add, [a, half])
        zero_f32 = raw_expr(a, :subtract, [a, ap])
        e = raw_expr(a, :subtract, [zero_f32, half])
        Nx.multiply(x, raw_expr(m, :pow, [Nx.add(m, 3.0), e]))
      end

      {g_f32_pos, _} =
        Dynamic.build_graph(f32_round_pos_rms, [Nx.template({2, 16}, :f32)], device: :cpu)

      assert Enum.any?(g_f32_pos.stages, &match?({:rms_norm, _}, &1))

      f32_r_comp =
        DarkFlameMaster.compile(f32_round_rms, [Nx.template({2, 16}, :f32)], device: :cpu)

      assert_close!(f32_r_comp.(x_ones), x_ones, 1.0e-6)

      # Exact s64 arithmetic (> 2^53) in eval_const_node/2 (broadcast first so ops stay in {2, 1} stage):
      # (2^53+1) - 2^53 == 1, NOT 0
      s64_prec_rms = fn x ->
        m = Nx.divide(Nx.sum(Nx.multiply(x, x), axes: [1], keep_axes: true), 16.0)
        big1 = raw_bcast(raw_typed_const(m, 9_007_199_254_740_993, {:s, 64}), {2, 1})
        big0 = raw_bcast(raw_typed_const(m, 9_007_199_254_740_992, {:s, 64}), {2, 1})
        diff_i = raw_expr(big1, :subtract, [big1, big0])
        diff_f = raw_as_type(diff_i, {:f, 32})
        half = raw_bcast(raw_const(m, 0.5), {2, 1})
        e = raw_expr(diff_f, :subtract, [diff_f, half])
        # e = 1.0 - 0.5 = +0.5 (sqrt), NOT -0.5 (rsqrt)!
        Nx.multiply(x, raw_expr(m, :pow, [Nx.add(m, 3.0), e]))
      end

      {g_s64, _} = Dynamic.build_graph(s64_prec_rms, [Nx.template({2, 16}, :f32)], device: :cpu)
      refute Enum.any?(g_s64.stages, &match?({:rms_norm, _}, &1))

      # Companion proving eval_const_node evaluated exact s64 diff == 1: 0.5 - 1.0 == -0.5 -> fuses
      s64_prec_pos_rms = fn x ->
        m = Nx.divide(Nx.sum(Nx.multiply(x, x), axes: [1], keep_axes: true), 16.0)
        big1 = raw_bcast(raw_typed_const(m, 9_007_199_254_740_993, {:s, 64}), {2, 1})
        big0 = raw_bcast(raw_typed_const(m, 9_007_199_254_740_992, {:s, 64}), {2, 1})
        diff_i = raw_expr(big1, :subtract, [big1, big0])
        diff_f = raw_as_type(diff_i, {:f, 32})
        half = raw_bcast(raw_const(m, 0.5), {2, 1})
        e = raw_expr(diff_f, :subtract, [half, diff_f])
        Nx.multiply(x, raw_expr(m, :pow, [Nx.add(m, 3.0), e]))
      end

      {g_s64_pos, _} =
        Dynamic.build_graph(s64_prec_pos_rms, [Nx.template({2, 16}, :f32)], device: :cpu)

      assert Enum.any?(g_s64_pos.stages, &match?({:rms_norm, _}, &1))

      s64_comp =
        DarkFlameMaster.compile(s64_prec_rms, [Nx.template({2, 16}, :f32)], device: :cpu)

      assert_close!(s64_comp.(x_ones), Nx.broadcast(Nx.tensor(2.0, type: :f32), {2, 16}), 1.0e-5)

      # Float overflow in eval_binary_typed/4 (1.0e200 * 1.0e200) must return :error, never crash
      f64_ovf_rms = fn x ->
        m = Nx.divide(Nx.sum(Nx.multiply(x, x), axes: [1], keep_axes: true), 16.0)
        big = raw_bcast(raw_typed_const(m, 1.0e200, {:f, 64}), {2, 1})
        eps = raw_expr(big, :multiply, [big, big])
        Nx.multiply(x, Nx.pow(raw_expr(m, :add, [m, eps]), -0.5))
      end

      {g_ovf_c, _} = Dynamic.build_graph(f64_ovf_rms, [Nx.template({2, 16}, :f64)], device: :cpu)
      refute Enum.any?(g_ovf_c.stages, &match?({:rms_norm, _}, &1))

      ovf_c_comp =
        DarkFlameMaster.compile(f64_ovf_rms, [Nx.template({2, 16}, :f64)], device: :cpu)

      assert_close!(
        ovf_c_comp.(Nx.broadcast(Nx.tensor(1.0, type: :f64), {2, 16})),
        Nx.broadcast(Nx.tensor(0.0, type: :f64), {2, 16}),
        1.0e-6
      )

      # 40-deep shared constant DAG z_i = z_{i-1} + z_{i-1} must be O(V) via eval_const_node memoization
      deep_dag_rms = fn x ->
        m = Nx.divide(Nx.sum(Nx.multiply(x, x), axes: [1], keep_axes: true), 16.0)
        z0 = raw_expr(m, :broadcast, [raw_const(m, 0.0), {2, 1}, []])

        z40 =
          Enum.reduce(1..40, z0, fn _i, acc ->
            raw_expr(m, :add, [acc, acc])
          end)

        neg_half = raw_expr(m, :broadcast, [raw_const(m, -0.5), {2, 1}, []])
        e = raw_expr(m, :add, [z40, neg_half])
        Nx.multiply(x, raw_expr(m, :pow, [Nx.add(m, 3.0), e]))
      end

      {elapsed_us, {g_deep, _}} =
        :timer.tc(fn ->
          Dynamic.build_graph(deep_dag_rms, [Nx.template({2, 16}, :f32)], device: :cpu)
        end)

      assert elapsed_us < 1_000_000, "eval_const_node took #{elapsed_us} us on 40-deep DAG"
      assert Enum.any?(g_deep.stages, &match?({:rms_norm, _}, &1))

      # Pure-f16 pow norm preserves narrow f16 overflow (256^2 -> +Inf -> 0.0), while widened f16->f32 fuses
      pure_f16_rms = fn x ->
        m =
          Nx.divide(
            Nx.sum(Nx.multiply(x, x), axes: [1], keep_axes: true),
            Nx.tensor(16.0, type: :f16)
          )

        Nx.multiply(x, Nx.pow(Nx.add(m, Nx.tensor(1.0, type: :f16)), Nx.tensor(-0.5, type: :f16)))
      end

      x_f16_256 = Nx.broadcast(Nx.tensor(256.0, type: :f16), {2, 16})

      {g_f16_pure, _} =
        Dynamic.build_graph(pure_f16_rms, [Nx.template({2, 16}, :f16)], device: :cpu)

      refute Enum.any?(g_f16_pure.stages, &match?({:rms_norm, _}, &1))

      pure_f16_comp =
        DarkFlameMaster.compile(pure_f16_rms, [Nx.template({2, 16}, :f16)], device: :cpu)

      assert Nx.to_binary(pure_f16_comp.(x_f16_256)) == :binary.copy(<<0, 0>>, 32)

      pure_f16_ln = fn x ->
        mean = Nx.divide(Nx.sum(x, axes: [1], keep_axes: true), Nx.tensor(16.0, type: :f16))
        c = Nx.subtract(x, mean)

        var =
          Nx.divide(
            Nx.sum(Nx.multiply(c, c), axes: [1], keep_axes: true),
            Nx.tensor(16.0, type: :f16)
          )

        Nx.multiply(
          c,
          Nx.pow(Nx.add(var, Nx.tensor(1.0, type: :f16)), Nx.tensor(-0.5, type: :f16))
        )
      end

      {g_f16_ln, _} = Dynamic.build_graph(pure_f16_ln, [Nx.template({2, 16}, :f16)], device: :cpu)
      refute Enum.any?(g_f16_ln.stages, &match?({:layer_norm, _}, &1))

      underflow_eps_rms = fn x ->
        m = Nx.mean(Nx.multiply(x, x), axes: [1], keep_axes: true)

        eps =
          raw_bcast(raw_const(m, 1.0e-10), {2, 1})
          |> raw_as_type({:f, 16})
          |> raw_as_type({:f, 32})

        Nx.multiply(x, Nx.pow(raw_expr(m, :add, [m, eps]), -0.5))
      end

      {g_uf_eps, _} =
        Dynamic.build_graph(underflow_eps_rms, [Nx.template({2, 16}, :f32)], device: :cpu)

      assert Enum.any?(Map.values(g_uf_eps.nodes), &(&1.op == :as_type))
      refute Enum.any?(g_uf_eps.stages, &match?({:rms_norm, _}, &1))

      # Companion proving f16->f32 cast in eval_const_node fuses when eps stays > 0 in f16
      ok_f16_eps_rms = fn x ->
        m = Nx.mean(Nx.multiply(x, x), axes: [1], keep_axes: true)

        eps =
          raw_bcast(raw_const(m, 1.0e-3), {2, 1})
          |> raw_as_type({:f, 16})
          |> raw_as_type({:f, 32})

        Nx.multiply(x, Nx.pow(raw_expr(m, :add, [m, eps]), -0.5))
      end

      {g_ok_f16_eps, _} =
        Dynamic.build_graph(ok_f16_eps_rms, [Nx.template({2, 16}, :f32)], device: :cpu)

      assert Enum.any?(g_ok_f16_eps.stages, &match?({:rms_norm, _}, &1))

      widened_f16_rms = fn x ->
        xf = Nx.as_type(x, :f32)
        m = Nx.mean(Nx.multiply(xf, xf), axes: [-1], keep_axes: true)
        Nx.as_type(Nx.multiply(xf, Nx.pow(Nx.add(m, 1.0e-5), -0.5)), :f16)
      end

      {g_f16_wide, _} =
        Dynamic.build_graph(widened_f16_rms, [Nx.template({2, 16}, :f16)], device: :cpu)

      assert Enum.any?(g_f16_wide.stages, &match?({:rms_norm, _}, &1))

      # Permuted inverse broadcast (axes: [1, 0, 2]) must NOT fuse RMSNorm
      perm_rms = fn x ->
        m = Nx.mean(Nx.multiply(x, x), axes: [2], keep_axes: true)
        inv = Nx.pow(Nx.add(m, 3.0), -0.5)
        inv_b = Nx.Defn.Expr.broadcast(x, inv, {2, 2, 16}, [1, 0, 2])
        Nx.multiply(x, inv_b)
      end

      {g_perm, _} = Dynamic.build_graph(perm_rms, [Nx.template({2, 2, 16}, :f32)], device: :cpu)
      refute Enum.any?(g_perm.stages, &match?({:rms_norm, _}, &1))

      x_perm =
        Nx.broadcast(Nx.tensor(0.0, type: :f32), {2, 2, 16})
        |> Nx.put_slice([0, 1, 0], Nx.broadcast(Nx.tensor(1.0, type: :f32), {1, 1, 16}))
        |> Nx.put_slice([1, 0, 0], Nx.broadcast(Nx.tensor(2.0, type: :f32), {1, 1, 16}))

      perm_comp = DarkFlameMaster.compile(perm_rms, [Nx.template({2, 2, 16}, :f32)], device: :cpu)
      perm_out = perm_comp.(x_perm)
      assert_in_delta Nx.to_number(perm_out[0][1][0]), 1.0 / :math.sqrt(7.0), 1.0e-5

      # Verify CPU numerical parity
      x = Nx.sin(Nx.iota({4, 32}, type: :f32))
      g = Nx.add(Nx.cos(Nx.iota({32}, type: :f32)), 1.5)
      b = Nx.multiply(Nx.sin(Nx.iota({32}, type: :f32)), 0.25)

      rms_cpu =
        DarkFlameMaster.compile(
          fn a, w -> rms_norm_pow_expr(a, w, 1.0e-5) end,
          [x_t, g_t],
          device: :cpu
        )

      assert_close!(rms_cpu.(x, g), rms_norm_pow_expr(x, g, 1.0e-5), 1.0e-5)

      ln_cpu =
        DarkFlameMaster.compile(
          fn a, w, bias -> layer_norm_pow_expr(a, w, bias, 1.0e-5) end,
          [x_t, g_t, b_t],
          device: :cpu
        )

      assert_close!(ln_cpu.(x, g, b), layer_norm_pow_expr(x, g, b, 1.0e-5), 1.0e-5)
    end

    test "fuses RoPE Form C interleaved when feeding downstream ops (view_alias and fused_elem tail) on CPU" do
      x_t = Nx.template({2, 4, 8, 16}, :f32)
      cs_t = Nx.template({1, 1, 8, 8}, :f32)
      w_t = Nx.template({16, 16}, :f32)

      # Case 1: RoPE Form C feeds a dot stage (its trailing reshape becomes a :view_alias)
      downstream_dot_fn = fn x, cos, sin, w ->
        r = rope_interleaved_expr(x, cos, sin)
        Nx.dot(r, [3], w, [0])
      end

      {g_dot, _} = Dynamic.build_graph(downstream_dot_fn, [x_t, cs_t, cs_t, w_t], device: :cpu)
      assert Enum.any?(g_dot.stages, &match?({:rope, %{mode: :interleaved}}, &1))

      # Case 2: RoPE Form C followed by trailing elementwise op in the same fused_elem stage
      downstream_elem_fn = fn x, cos, sin ->
        r = rope_interleaved_expr(x, cos, sin)
        Nx.add(Nx.multiply(r, 0.5), 1.0)
      end

      {g_elem, _} = Dynamic.build_graph(downstream_elem_fn, [x_t, cs_t, cs_t], device: :cpu)
      assert Enum.any?(g_elem.stages, &match?({:rope, %{mode: :interleaved}}, &1))

      # Case 3: RoPE Form C |> reshape({2, 4, 128}) |> exp collapses consecutive reshapes in
      # Canonicalize yet STILL fuses cleanly into exactly 2 stages ([:rope, :fused_elem]).
      downstream_reshape_exp_fn = fn x, cos, sin ->
        x |> rope_interleaved_expr(cos, sin) |> Nx.reshape({2, 4, 128}) |> Nx.exp()
      end

      {g_re, _} =
        Dynamic.build_graph(downstream_reshape_exp_fn, [x_t, cs_t, cs_t], device: :cpu)

      assert Enum.map(g_re.stages, &elem(&1, 0)) == [:rope, :fused_elem]

      x = Nx.sin(Nx.iota({2, 4, 8, 16}, type: :f32))
      angles = Nx.multiply(Nx.iota({1, 1, 8, 8}, type: :f32), 0.1)
      cos = Nx.cos(angles)
      sin = Nx.sin(angles)
      w = Nx.multiply(Nx.cos(Nx.iota({16, 16}, type: :f32)), 0.1)

      c_dot = DarkFlameMaster.compile(downstream_dot_fn, [x_t, cs_t, cs_t, w_t], device: :cpu)
      assert_close!(c_dot.(x, cos, sin, w), downstream_dot_fn.(x, cos, sin, w), 1.0e-4)

      c_elem = DarkFlameMaster.compile(downstream_elem_fn, [x_t, cs_t, cs_t], device: :cpu)
      assert_close!(c_elem.(x, cos, sin), downstream_elem_fn.(x, cos, sin), 1.0e-5)

      c_re =
        DarkFlameMaster.compile(downstream_reshape_exp_fn, [x_t, cs_t, cs_t], device: :cpu)

      assert_close!(c_re.(x, cos, sin), downstream_reshape_exp_fn.(x, cos, sin), 1.0e-5)

      # Multi-use / returned RoPE Form C retains :rope fusion when feeding downstream reshape
      for {fun, templates, args} <- [
            {fn inp, c, s ->
               r = rope_interleaved_expr(inp, c, s)
               {r, Nx.reshape(r, {2, 4, 128})}
             end, [x_t, cs_t, cs_t], [x, cos, sin]},
            {fn inp, c, s ->
               r = rope_interleaved_expr(inp, c, s)
               {r, Nx.exp(Nx.reshape(r, {2, 4, 128}))}
             end, [x_t, cs_t, cs_t], [x, cos, sin]},
            {fn inp, c, s, wt ->
               r = rope_interleaved_expr(inp, c, s)
               {r, Nx.dot(Nx.reshape(r, {64, 16}), [1], wt, [0])}
             end, [x_t, cs_t, cs_t, w_t], [x, cos, sin, w]}
          ] do
        {g_multi, _} = Dynamic.build_graph(fun, templates, device: :cpu)
        assert Enum.any?(g_multi.stages, &match?({:rope, %{mode: :interleaved}}, &1))
        comp = DarkFlameMaster.compile(fun, templates, device: :cpu)
        {ga, gb} = apply(comp, args)
        {ea, eb} = apply(fun, args)
        assert_close!(ga, ea, 1.0e-4)
        assert_close!(gb, eb, 1.0e-4)
      end

      # Interleaved RoPE with cos = xe (aliasing dropped slice) must NOT delete xe
      rope_self_cos = fn inp, s ->
        xr = Nx.reshape(inp, {1, 2, 2})
        xe = xr |> Nx.slice_along_axis(0, 1, axis: -1) |> Nx.squeeze(axes: [-1])
        xo = xr |> Nx.slice_along_axis(1, 1, axis: -1) |> Nx.squeeze(axes: [-1])
        oe = Nx.subtract(Nx.multiply(xe, xe), Nx.multiply(xo, s))
        oo = Nx.add(Nx.multiply(xo, xe), Nx.multiply(xe, s))
        Nx.stack([oe, oo], axis: -1) |> Nx.reshape({1, 4})
      end

      rx_self = Nx.tensor([[1.0, 2.0, 3.0, 4.0]], type: :f32)
      rs_self = Nx.tensor([[1.0, 1.0]], type: :f32)
      self_ts = [Nx.template({1, 4}, :f32), Nx.template({1, 2}, :f32)]

      {g_self_cos, _} = Dynamic.build_graph(rope_self_cos, self_ts, device: :cpu)
      refute Enum.any?(g_self_cos.stages, &match?({:rope, _}, &1))

      comp_self_cos = DarkFlameMaster.compile(rope_self_cos, self_ts, device: :cpu)

      assert_close!(
        comp_self_cos.(rx_self, rs_self),
        Nx.tensor([[-1.0, 3.0, 5.0, 15.0]], type: :f32),
        1.0e-5
      )

      # Softmax non-identity composed broadcast (axes: [1, 0, 2]) MUST NOT fuse on direct-div or mul-inv
      neg_inf = Nx.Constants.neg_infinity(:f32)

      x_sm =
        Nx.tensor(
          [[[0.0, 0.0], [0.0, 0.0]], [[0.0, -1.0e30], [0.0, 0.0]]],
          type: :f32
        )
        |> Nx.put_slice([1, 0, 1], Nx.reshape(neg_inf, {1, 1, 1}))

      sm_div_perm = fn x ->
        e = Nx.exp(Nx.subtract(x, Nx.reduce_max(x, axes: [2], keep_axes: true)))
        s = Nx.sum(e, axes: [2], keep_axes: true)
        p = Nx.Defn.Expr.broadcast(s, s, {2, 2, 1}, [1, 0, 2])
        b = Nx.Defn.Expr.broadcast(x, p, {2, 2, 2}, [0, 1, 2])
        Nx.divide(e, b)
      end

      sm_inv_perm = fn x ->
        e = Nx.exp(Nx.subtract(x, Nx.reduce_max(x, axes: [2], keep_axes: true)))
        s = Nx.sum(e, axes: [2], keep_axes: true)
        inv = Nx.divide(1.0, s)
        p = Nx.Defn.Expr.broadcast(inv, inv, {2, 2, 1}, [1, 0, 2])
        b = Nx.Defn.Expr.broadcast(x, p, {2, 2, 2}, [0, 1, 2])
        Nx.multiply(e, b)
      end

      for sm_fn <- [sm_div_perm, sm_inv_perm] do
        {g_sm, _} = Dynamic.build_graph(sm_fn, [Nx.template({2, 2, 2}, :f32)], device: :cpu)
        refute Enum.any?(g_sm.stages, &match?({:softmax, _}, &1))
        comp_sm = DarkFlameMaster.compile(sm_fn, [Nx.template({2, 2, 2}, :f32)], device: :cpu)
        got_sm = comp_sm.(x_sm)
        assert_close!(got_sm[[0, 1]], Nx.tensor([1.0, 1.0], type: :f32), 1.0e-5)
        assert_close!(got_sm[[1, 0]], Nx.tensor([0.5, 0.0], type: :f32), 1.0e-5)
      end

      # GPU RMSNorm + RoPE fusion must NOT delete RMSNorm output z when rp.cos == z or rp.sin == z
      rms_rope_self_cos = fn x, s ->
        m = Nx.divide(Nx.sum(Nx.multiply(x, x), axes: [1], keep_axes: true), 16.0)
        z = Nx.multiply(x, Nx.pow(Nx.add(m, 3.0), -0.5))

        r =
          Nx.concatenate([Nx.negate(Nx.slice(z, [0, 8], [2, 8])), Nx.slice(z, [0, 0], [2, 8])],
            axis: 1
          )

        Nx.add(Nx.multiply(z, z), Nx.multiply(r, s))
      end

      {g_rr_self, _} =
        Dynamic.build_graph(
          rms_rope_self_cos,
          [Nx.template({2, 16}, :f32), Nx.template({2, 16}, :f32)],
          device: :gpu
        )

      # RMSNorm must remain separate (not fused into :rope with norm_denom) so z stays defined
      refute Enum.any?(g_rr_self.stages, fn
               {:rope, %{norm_denom: nd}} when not is_nil(nd) -> true
               _ -> false
             end)

      assert Enum.any?(g_rr_self.stages, &match?({:rms_norm, _}, &1))

      # Expanded Form C interleaved RoPE on pure f16 must NOT fuse (preserves narrow f16 boundaries:
      # e.g. f16(512 * 256) = +Inf -> (+Inf) - (+Inf) = NaN rather than f32-widened 0.0, and
      # [65504, 65472] * 0.70703125 stays bit-identical to unfused Float16 arithmetic rather than 22.625).
      f16_rope_tail = fn x, c, s ->
        rope_interleaved_expr(x, c, s) |> Nx.add(Nx.tensor(1.0, type: :f16))
      end

      f16_rope_reshaped = fn x, c, s ->
        rope_interleaved_expr(x, c, s) |> Nx.reshape({1, 4})
      end

      f16_x = Nx.tensor([[[[65_504.0, 65_472.0, 65_504.0, 65_472.0]]]], type: :f16)
      f16_cs = Nx.broadcast(Nx.tensor(0.70703125, type: :f16), {1, 1, 1, 2})
      f16_ovf_x = Nx.broadcast(Nx.tensor(512.0, type: :f16), {1, 1, 1, 4})
      f16_ovf_cs = Nx.broadcast(Nx.tensor(256.0, type: :f16), {1, 1, 1, 2})

      f16_tmpls = [
        Nx.template({1, 1, 1, 4}, :f16),
        Nx.template({1, 1, 1, 2}, :f16),
        Nx.template({1, 1, 1, 2}, :f16)
      ]

      {g_f16_rope, _} = Dynamic.build_graph(f16_rope_tail, f16_tmpls, device: :cpu)
      refute Enum.any?(g_f16_rope.stages, &match?({:rope, _}, &1))

      comp_f16_rope = DarkFlameMaster.compile(f16_rope_tail, f16_tmpls, device: :cpu)
      got_f16_rope = comp_f16_rope.(f16_x, f16_cs, f16_cs)
      refute Nx.to_number(got_f16_rope[[0, 0, 0, 0]]) == 23.625

      ovf_tail_0 = comp_f16_rope.(f16_ovf_x, f16_ovf_cs, f16_ovf_cs)[[0, 0, 0, 0]]

      assert Nx.to_number(Nx.is_nan(ovf_tail_0)) == 1 or
               Nx.to_number(Nx.is_infinity(ovf_tail_0)) == 1

      {g_f16_resh, _} = Dynamic.build_graph(f16_rope_reshaped, f16_tmpls, device: :cpu)
      refute Enum.any?(g_f16_resh.stages, &match?({:rope, _}, &1))

      comp_f16_resh = DarkFlameMaster.compile(f16_rope_reshaped, f16_tmpls, device: :cpu)
      got_f16_resh = comp_f16_resh.(f16_x, f16_cs, f16_cs)
      refute Nx.to_number(got_f16_resh[[0, 0]]) == 22.625

      ovf_resh_0 = comp_f16_resh.(f16_ovf_x, f16_ovf_cs, f16_ovf_cs)[[0, 0]]

      assert Nx.to_number(Nx.is_nan(ovf_resh_0)) == 1 or
               Nx.to_number(Nx.is_infinity(ovf_resh_0)) == 1

      # Pure-f16 interleaved RoPE with a 2-reshape tail collapsed by Canonicalize must STILL not fuse
      f16_rope_two_reshape = fn x, c, s ->
        xr = Nx.reshape(x, {1, 1, 1, 2, 2})
        xe = xr |> Nx.slice_along_axis(0, 1, axis: -1) |> Nx.squeeze(axes: [-1])
        xo = xr |> Nx.slice_along_axis(1, 1, axis: -1) |> Nx.squeeze(axes: [-1])
        oe = Nx.subtract(Nx.multiply(xe, c), Nx.multiply(xo, s))
        oo = Nx.add(Nx.multiply(xo, c), Nx.multiply(xe, s))
        Nx.stack([oe, oo], axis: -1) |> Nx.reshape({1, 4}) |> Nx.reshape({1, 1, 1, 4})
      end

      {g_f16_2r, _} = Dynamic.build_graph(f16_rope_two_reshape, f16_tmpls, device: :cpu)
      refute Enum.any?(g_f16_2r.stages, &match?({:rope, _}, &1))

      comp_f16_2r = DarkFlameMaster.compile(f16_rope_two_reshape, f16_tmpls, device: :cpu)
      ovf_2r_0 = comp_f16_2r.(f16_ovf_x, f16_ovf_cs, f16_ovf_cs)[[0, 0, 0, 0]]

      assert Nx.to_number(Nx.is_nan(ovf_2r_0)) == 1 or
               Nx.to_number(Nx.is_infinity(ovf_2r_0)) == 1

      # Same 2-reshape tail on f32 still fuses cleanly into :rope
      f32_tmpls_2r = [
        Nx.template({1, 1, 1, 4}, :f32),
        Nx.template({1, 1, 1, 2}, :f32),
        Nx.template({1, 1, 1, 2}, :f32)
      ]

      {g_f32_2r, _} = Dynamic.build_graph(f16_rope_two_reshape, f32_tmpls_2r, device: :cpu)
      assert Enum.any?(g_f32_2r.stages, &match?({:rope, %{mode: :interleaved}}, &1))

      # Softmax with bitwise_xor(m, m)-folded unmaterialized constant mask compiles and runs cleanly
      xor_mask_softmax = fn logits, mask ->
        zm = Nx.bitwise_xor(mask, mask)
        m_b = Nx.broadcast(zm, {2, 4})
        masked = Nx.select(m_b, logits, Nx.tensor(-1.0e9, type: :f32))
        mx = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
        ex = Nx.exp(Nx.subtract(masked, mx))
        Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
      end

      xor_comp =
        DarkFlameMaster.compile(
          xor_mask_softmax,
          [Nx.template({2, 4}, :f32), Nx.template({1, 4}, :u8)],
          device: :cpu
        )

      got_xor =
        xor_comp.(
          Nx.iota({2, 4}, type: :f32),
          Nx.tensor([[1, 0, 1, 0]], type: :u8)
        )

      assert_close!(got_xor, Nx.broadcast(Nx.tensor(0.25, type: :f32), {2, 4}), 1.0e-5)

      # Softmax with permuted [1, 0] mask broadcast must NOT mis-classify as :full identity mask
      perm_mask_softmax = fn logits, mask ->
        m_t = Nx.Defn.Expr.broadcast(mask, mask, {4, 4}, [1, 0])
        masked = Nx.select(m_t, logits, Nx.tensor(-1.0e9, type: :f32))
        mx = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
        ex = Nx.exp(Nx.subtract(masked, mx))
        Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
      end

      {g_pm, _} =
        Dynamic.build_graph(
          perm_mask_softmax,
          [Nx.template({4, 4}, :f32), Nx.template({4, 4}, :u8)],
          device: :cpu
        )

      refute Enum.any?(g_pm.stages, &match?({:softmax, %{mask: m}} when not is_nil(m), &1))

      pm_logits = Nx.iota({4, 4}, type: :f32) |> Nx.multiply(0.25)

      pm_mask =
        Nx.tensor(
          [
            [1, 0, 0, 0],
            [1, 1, 0, 0],
            [1, 0, 1, 0],
            [0, 1, 1, 1]
          ],
          type: :u8
        )

      pm_ref =
        Nx.Defn.jit_apply(
          fn l, m ->
            mt = Nx.transpose(m, axes: [1, 0])
            masked = Nx.select(mt, l, Nx.tensor(-1.0e9, type: :f32))
            mx = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
            ex = Nx.exp(Nx.subtract(masked, mx))
            Nx.divide(ex, Nx.sum(ex, axes: [-1], keep_axes: true))
          end,
          [pm_logits, pm_mask],
          compiler: Nx.Defn.Evaluator
        )

      pm_comp =
        DarkFlameMaster.compile(
          perm_mask_softmax,
          [Nx.template({4, 4}, :f32), Nx.template({4, 4}, :u8)],
          device: :cpu
        )

      assert_close!(pm_comp.(pm_logits, pm_mask), pm_ref, 1.0e-5)

      # Matmul epilogue with permuted [1, 0] broadcast of dot output must NOT fuse into :dot_fused
      perm_dot_epilogue = fn a, b ->
        y = Nx.dot(a, b)
        Nx.Defn.Expr.broadcast(y, y, {4, 4}, [1, 0]) |> Nx.add(1.0)
      end

      {g_pde, _} =
        Dynamic.build_graph(
          perm_dot_epilogue,
          [Nx.template({4, 4}, :f32), Nx.template({4, 4}, :f32)],
          device: :cpu
        )

      refute Enum.any?(g_pde.stages, &match?({:dot_fused, _}, &1))

      da = Nx.iota({4, 4}, type: :f32) |> Nx.multiply(0.1)
      db = Nx.iota({4, 4}, type: :f32) |> Nx.add(1.0) |> Nx.multiply(0.2)
      pde_ref = Nx.add(Nx.transpose(Nx.dot(da, db), axes: [1, 0]), 1.0)

      pde_comp =
        DarkFlameMaster.compile(
          perm_dot_epilogue,
          [Nx.template({4, 4}, :f32), Nx.template({4, 4}, :f32)],
          device: :cpu
        )

      assert_close!(pde_comp.(da, db), pde_ref, 1.0e-4)
    end

    @tag :gpu
    test "RMSNorm/LayerNorm pow(-0.5) and downstream RoPE Form C match reference on live GPU" do
      x_t = Nx.template({4, 32}, :f32)
      g_t = Nx.template({32}, :f32)
      b_t = Nx.template({32}, :f32)

      x = Nx.sin(Nx.iota({4, 32}, type: :f32))
      g = Nx.add(Nx.cos(Nx.iota({32}, type: :f32)), 1.5)
      b = Nx.multiply(Nx.sin(Nx.iota({32}, type: :f32)), 0.25)

      rms_gpu =
        DarkFlameMaster.compile(
          fn a, w -> rms_norm_pow_expr(a, w, 1.0e-5) end,
          [x_t, g_t],
          device: :gpu
        )

      assert_close!(rms_gpu.(x, g), rms_norm_pow_expr(x, g, 1.0e-5), 1.0e-4)

      ln_gpu =
        DarkFlameMaster.compile(
          fn a, w, bias -> layer_norm_pow_expr(a, w, bias, 1.0e-5) end,
          [x_t, g_t, b_t],
          device: :gpu
        )

      assert_close!(ln_gpu.(x, g, b), layer_norm_pow_expr(x, g, b, 1.0e-5), 1.0e-4)

      # Downstream RoPE Form C feeding matmul + elementwise on live GPU
      rx_t = Nx.template({2, 4, 8, 16}, :f32)
      cs_t = Nx.template({1, 1, 8, 8}, :f32)
      w_t = Nx.template({16, 16}, :f32)

      rx = Nx.sin(Nx.iota({2, 4, 8, 16}, type: :f32))
      angles = Nx.multiply(Nx.iota({1, 1, 8, 8}, type: :f32), 0.1)
      cos = Nx.cos(angles)
      sin = Nx.sin(angles)
      w = Nx.multiply(Nx.cos(Nx.iota({16, 16}, type: :f32)), 0.1)

      downstream_dot_fn = fn inp, c, s, wt ->
        r = rope_interleaved_expr(inp, c, s)
        Nx.dot(r, [3], wt, [0])
      end

      c_dot = DarkFlameMaster.compile(downstream_dot_fn, [rx_t, cs_t, cs_t, w_t], device: :gpu)
      assert_close!(c_dot.(rx, cos, sin, w), downstream_dot_fn.(rx, cos, sin, w), 1.0e-4)

      downstream_reshape_exp_fn = fn inp, c, s ->
        inp |> rope_interleaved_expr(c, s) |> Nx.reshape({2, 4, 128}) |> Nx.exp()
      end

      c_re = DarkFlameMaster.compile(downstream_reshape_exp_fn, [rx_t, cs_t, cs_t], device: :gpu)
      assert_close!(c_re.(rx, cos, sin), downstream_reshape_exp_fn.(rx, cos, sin), 1.0e-4)

      # Interleaved RoPE with cos = xe also executes accurately on live GPU
      rope_self_cos = fn inp, s ->
        xr = Nx.reshape(inp, {1, 2, 2})
        xe = xr |> Nx.slice_along_axis(0, 1, axis: -1) |> Nx.squeeze(axes: [-1])
        xo = xr |> Nx.slice_along_axis(1, 1, axis: -1) |> Nx.squeeze(axes: [-1])
        oe = Nx.subtract(Nx.multiply(xe, xe), Nx.multiply(xo, s))
        oo = Nx.add(Nx.multiply(xo, xe), Nx.multiply(xe, s))
        Nx.stack([oe, oo], axis: -1) |> Nx.reshape({1, 4})
      end

      rx_self = Nx.tensor([[1.0, 2.0, 3.0, 4.0]], type: :f32)
      rs_self = Nx.tensor([[1.0, 1.0]], type: :f32)
      self_ts = [Nx.template({1, 4}, :f32), Nx.template({1, 2}, :f32)]

      comp_self_gpu = DarkFlameMaster.compile(rope_self_cos, self_ts, device: :gpu)

      assert_close!(
        comp_self_gpu.(rx_self, rs_self),
        Nx.tensor([[-1.0, 3.0, 5.0, 15.0]], type: :f32),
        1.0e-4
      )

      # Live GPU RMSNorm + RoPE with cos == z executes accurately (z not deleted)
      rms_rope_self_cos = fn inp, s ->
        m = Nx.divide(Nx.sum(Nx.multiply(inp, inp), axes: [1], keep_axes: true), 16.0)
        z = Nx.multiply(inp, Nx.pow(Nx.add(m, 3.0), -0.5))

        r =
          Nx.concatenate(
            [Nx.negate(Nx.slice(z, [0, 8], [2, 8])), Nx.slice(z, [0, 0], [2, 8])],
            axis: 1
          )

        Nx.add(Nx.multiply(z, z), Nx.multiply(r, s))
      end

      comp_rr_self_gpu =
        DarkFlameMaster.compile(
          rms_rope_self_cos,
          [Nx.template({2, 16}, :f32), Nx.template({2, 16}, :f32)],
          device: :gpu
        )

      assert_close!(
        comp_rr_self_gpu.(
          Nx.broadcast(Nx.tensor(1.0, type: :f32), {2, 16}),
          Nx.broadcast(Nx.tensor(0.0, type: :f32), {2, 16})
        ),
        Nx.broadcast(Nx.tensor(0.25, type: :f32), {2, 16}),
        1.0e-4
      )
    end
  end
end
