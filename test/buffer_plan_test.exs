defmodule DarkFlameMaster.BufferPlanTest do
  use ExUnit.Case, async: true

  alias DarkFlameMaster.{BufferPlan, SymDim}
  alias DarkFlameMaster.TestSupport.CodegenGolden

  @root Path.expand("..", __DIR__)

  describe "BufferPlan static coloring, hierarchical regions, and symbolic slots" do
    test "3-candidate static coloring beats gap fragmentation and never regresses vs first-fit" do
      # Classic gap-fragmented layout where size-descending best-fit beats first-fit: 320B vs 384B
      intervals = [
        {:a, 0, 0, 64},
        {:b, 1, 2, 64},
        {:c, 2, 3, 128},
        {:d, 3, 3, 192}
      ]

      assert baseline_first_fit_total(intervals, 64) == 384
      {offsets, total, placed} = BufferPlan.plan_static(intervals, 64)
      assert total == 320
      assert BufferPlan.valid_plan?(placed, 64)
      assert Map.keys(offsets) |> Enum.sort() == [:a, :b, :c, :d]

      # Randomized fuzz across 500 workloads: always valid_plan? and strictly <= stable {b, -sz} first-fit
      :rand.seed(:exsss, {101, 202, 303})

      for trial <- 1..500 do
        n = :rand.uniform(18) + 2

        ivs =
          for i <- 1..n do
            b = :rand.uniform(12) - 1
            d = b + :rand.uniform(8) - 1
            sz = (:rand.uniform(16) - 1) * 64 + :rand.uniform(64)
            {{:k, trial, i}, b, d, sz}
          end

        {_offs, bp_total, bp_placed} = BufferPlan.plan_static(ivs, 64)
        assert BufferPlan.valid_plan?(bp_placed, 64)

        baseline_total = baseline_first_fit_total(ivs, 64)
        assert bp_total <= baseline_total, "trial #{trial}: #{bp_total} > #{baseline_total}"
      end
    end

    test "hierarchical colored region reuses dead parent slot below a live parent and validates all sub-spans" do
      # Two 64B parents live [0,0] and [0,1] occupy offsets 0 and 64.
      # A stage-1 child region reuses offset 0 while staying strictly disjoint from parent_live at 64.
      spec = %{
        intervals: [{:parent_dead, 0, 0, 64}, {:parent_live, 0, 1, 64}],
        regions: [
          {:cond_region, 1,
           [
             %{intervals: [{:child_a, 0, 0, 64}], regions: []},
             %{intervals: [{:child_b, 0, 0, 64}], regions: []}
           ]}
        ]
      }

      {offsets, total} = BufferPlan.plan_hierarchical(spec, 64)
      assert total == 128
      assert offsets[:parent_dead] == 0
      assert offsets[:parent_live] == 64
      assert offsets[:child_a] == 0
      assert offsets[:child_b] == 0

      # Nested :while region with concurrent states and overlaid cond/body locals
      while_spec = %{
        intervals: [{:outer, 0, 2, 64}],
        regions: [
          {:while_region, 1, [{:st0, 0, 0, 128}, {:st1, 0, 0, 64}],
           %{intervals: [{:cond_tmp, 0, 0, 64}], regions: []},
           %{intervals: [{:body_a, 0, 0, 256}, {:body_b, 1, 1, 256}], regions: []}}
        ]
      }

      {w_off, w_tot} = BufferPlan.plan_hierarchical(while_spec, 64)
      assert w_off[:outer] == 0
      assert w_off[:st0] >= 64 and w_off[:st0] < 256
      assert w_off[:st1] >= 64 and w_off[:st1] < 256
      assert w_off[:st0] != w_off[:st1]
      assert w_off[:cond_tmp] == 256
      assert w_off[:body_a] == 256
      assert w_off[:body_b] == 256
      assert w_tot == 512
    end

    test "symbolic runtime-max slots and eval_size enforce bounds and dominance" do
      s0 = SymDim.sym(0)
      s1 = SymDim.sym(1)
      al0 = SymDim.align_up(SymDim.mul(SymDim.max_one(s0), 4), 256)
      al1 = SymDim.align_up(SymDim.mul(SymDim.max_one(s1), 4), 256)

      intervals = [
        {:st1, 0, 1, 100},
        {:st2, 2, 3, 200},
        {:sym1, 0, 0, al0},
        {:sym2, 2, 2, al1}
      ]

      {offsets, total} = BufferPlan.plan_mixed(intervals, 256)
      assert offsets[:st1] == 0
      assert offsets[:st2] == 0
      assert offsets[:sym1] == 256
      assert offsets[:sym2] == 256
      assert BufferPlan.eval_size(total, {10, 100}) == 256 + 512
      assert BufferPlan.eval_size(total, {200, 10}) == 256 + 1024

      assert_raise ArithmeticError, fn ->
        BufferPlan.eval_size(9_223_372_036_854_775_808, {})
      end

      # Aligned symbolic result exceeding Int64 max must raise ArithmeticError
      assert_raise ArithmeticError, fn ->
        BufferPlan.eval_size(SymDim.align_up(SymDim.sym(0), 256), {9_223_372_036_854_775_807})
      end

      # Repeated monomials in noncanonical SymDim accumulate rather than overwrite in dominates?/2,
      # and mutually-dominating distinct terms retain a deterministic representative in size_max/2.
      dup_128n = %SymDim{terms: [{64, [{0, 1}]}, {64, [{0, 1}]}]}
      single_128n = SymDim.mul(s0, 128)
      assert BufferPlan.dominates?(dup_128n, single_128n)
      assert BufferPlan.dominates?(single_128n, dup_128n)

      # Mutually-dominating terms in a hierarchical :cond_region must never both disappear
      s2 = SymDim.sym(2)

      mut_spec = %{
        intervals: [],
        regions: [
          {:cond_region, 0,
           [
             %{intervals: [{:a, 0, 0, dup_128n}, {:b, 1, 1, SymDim.mul(s1, 64)}], regions: []},
             %{intervals: [{:c, 0, 0, single_128n}, {:d, 1, 1, SymDim.mul(s2, 64)}], regions: []}
           ]}
        ]
      }

      {_mut_offs, mut_total} = BufferPlan.plan_hierarchical(mut_spec, 64)
      assert BufferPlan.eval_size(mut_total, {1, 1, 1}) == 128

      # Nested SymDim.Align overflow inside Div must still raise in eval_size/2
      max_i64 = 9_223_372_036_854_775_807

      assert_raise ArithmeticError, fn ->
        nested_align =
          SymDim.max_one(
            SymDim.floor_div(
              SymDim.align_up(SymDim.affine(1, 0, max_i64 - 1), 256),
              18_014_398_509_481_984
            )
          )

        BufferPlan.eval_size(nested_align, {1})
      end

      # Out-of-range integer literals inside {:max1, ...} and %SymDim{} raise uniformly
      assert_raise ArithmeticError, fn ->
        BufferPlan.eval_size({:max1, -9_223_372_036_854_775_809}, {})
      end

      assert_raise ArithmeticError, fn ->
        BufferPlan.eval_size(SymDim.affine(max_i64 + 1, 0, -max_i64), {1})
      end

      assert_raise ArithmeticError, fn ->
        BufferPlan.to_mojo_int(SymDim.affine(max_i64 + 1, 0, -max_i64))
      end

      # Signed factors hidden under {:max1, {:prod, ...}} are rejected as not provably non-negative
      assert_raise ArgumentError, ~r/provably non-negative/, fn ->
        signed_f = SymDim.sub(s0, 18)

        BufferPlan.plan_mixed(
          [{:a, 0, 0, {:max1, {:prod, [signed_f, signed_f]}}}, {:b, 0, 0, s0}],
          256
        )
      end

      # Single-symbolic-axis domain-guarded slice shape {4, s - 4, 16} plans cleanly via SymDim.Max1
      slice_bytes = BufferPlan.factored_raw_bytes({4, SymDim.sub(s0, 4), 16}, {:f, 16})
      {sl_offs, sl_tot} = BufferPlan.plan_mixed([{:sl, 0, 0, slice_bytes}], 256)
      assert sl_offs[:sl] == 0
      assert BufferPlan.eval_size(sl_tot, {4}) == 256
      assert BufferPlan.eval_size(sl_tot, {6}) == 256

      # Strided dynamic slice shapes {ceil_div(n - 2, 2), 4} and {m - 2, ceil_div(n, 2)} plan cleanly
      strided_a =
        BufferPlan.factored_raw_bytes({SymDim.ceil_div(SymDim.sub(s0, 2), 2), 4}, {:f, 32})

      strided_b =
        BufferPlan.factored_raw_bytes({SymDim.sub(s0, 2), SymDim.ceil_div(s1, 2)}, {:f, 32})

      {st_offs, st_tot} =
        BufferPlan.plan_mixed([{:sa, 0, 0, strided_a}, {:sb, 1, 1, strided_b}], 64)

      assert st_offs[:sa] == 0
      assert BufferPlan.eval_size(st_tot, {8, 7}) >= 64
      assert BufferPlan.eval_size(st_tot, {2, 5}) == 64

      # dominates?/2 requires non-negative factors on {:prod, ...} so max1(x)*max1(x) never dominates x*x
      signed_d = SymDim.sub(s0, 10)

      refute BufferPlan.dominates?(
               {:prod, [{:max1, signed_d}, {:max1, signed_d}]},
               {:prod, [signed_d, signed_d]}
             )

      refute BufferPlan.dominates?(
               {:prod, [%SymDim.Max1{expr: signed_d}, %SymDim.Max1{expr: signed_d}]},
               {:prod, [signed_d, signed_d]}
             )

      assert BufferPlan.dominates?({:prod, [{:max1, s0}, 4]}, {:prod, [s0, 4]})

      # eval_size/2 short-circuits {:prod, ...} on zero before evaluating later overflowing factors
      big_quartic = SymDim.mul(SymDim.mul(s1, s1), SymDim.mul(s1, s1))
      assert BufferPlan.eval_size({:prod, [SymDim.sub(s0, 1), big_quartic]}, {1, 65_536}) == 0

      # factored_raw_bytes/2 keeps single-symbolic-axis large static products factored for zero-volume safety
      huge_static_zv =
        BufferPlan.factored_raw_bytes(
          {65_536, 65_536, 65_536, 65_536, SymDim.sub(s0, 1)},
          {:f, 32}
        )

      assert BufferPlan.eval_size(huge_static_zv, {1}) == 4
      assert BufferPlan.to_mojo_checked_i64(huge_static_zv) =~ "_dfm_ws_chk_prod("

      # size_align/2 on {:add, terms} aligns the sum as a whole rather than rounding each summand
      assert BufferPlan.size_align({:add, [1, 63]}, 64) == 64
      assert BufferPlan.size_align({:add, [1, max_i64 - 64]}, 64) == max_i64 - 63

      assert BufferPlan.eval_size(BufferPlan.size_align({:add, [1, max_i64 - 64]}, 64), {}) ==
               max_i64 - 63

      sym_add_al = BufferPlan.size_align({:add, [s0, 63]}, 64)
      assert BufferPlan.eval_size(sym_add_al, {1}) == 64

      # Unit alignment (align = 1) accepts symbolic ceil_div expressions
      q_cdiv = SymDim.ceil_div(s0, 2)
      assert BufferPlan.size_divisible_by?(q_cdiv, 1)
      {u_offs, u_tot} = BufferPlan.plan_mixed([{:q, 0, 0, q_cdiv}], 1)
      assert u_offs[:q] == 0
      assert BufferPlan.eval_size(u_tot, {5}) == 3

      # Potentially negative symbolic capacities and duplicate logical keys are rejected
      assert_raise ArgumentError, ~r/provably non-negative/, fn ->
        BufferPlan.plan_mixed(
          [{:parent, 0, 0, 64}, {:bad, 0, 0, SymDim.affine(64, 0, -128)}],
          64
        )
      end

      assert_raise ArgumentError, ~r/duplicate buffer key/, fn ->
        BufferPlan.plan_static([{:x, 0, 0, 64}, {:b, 1, 1, 64}, {:x, 1, 1, 64}], 64)
      end

      assert_raise ArgumentError, ~r/duplicate buffer key/, fn ->
        BufferPlan.plan_hierarchical(
          %{
            intervals: [{:x, 0, 0, 64}],
            regions: [{:cond_region, 1, [%{intervals: [{:x, 0, 0, 64}], regions: []}]}]
          },
          64
        )
      end
    end
  end

  describe "checked i64 codegen, alias cycle detection, and stage table parity" do
    test "to_mojo_checked_i64 and to_mojo_int emit overflow-safe division/alignment and validate literals" do
      n = SymDim.sym(0)
      m = SymDim.sym(1)
      nm1 = SymDim.sub(n, 1)
      quartic = SymDim.mul(SymDim.mul(nm1, nm1), SymDim.mul(nm1, nm1))
      expr_q = BufferPlan.to_mojo_checked_i64(quartic)

      assert expr_q =~ "_dfm_ws_chk_size("
      assert expr_q =~ "_dfm_ws_chk_mul("
      assert expr_q =~ "_dfm_ws_chk_add("
      refute expr_q =~ " * "
      refute expr_q =~ " + "
      refute expr_q =~ " - "

      fdiv = %SymDim.Div{num: quartic, den: 8, mode: :floor}
      cdiv = %SymDim.Div{num: quartic, den: 8, mode: :ceil}
      expr_f = BufferPlan.to_mojo_checked_i64(fdiv)
      expr_c = BufferPlan.to_mojo_checked_i64(cdiv)

      assert expr_f =~ "_dfm_ws_chk_div("
      assert expr_c =~ "_dfm_ws_chk_cdiv("
      refute expr_f =~ "//"
      refute expr_c =~ "//"

      # GPU/general to_mojo_int guards ceil_div and align against INT64_MIN underflow and overflow
      big_den = 9_223_372_036_854_775_807
      big_cdiv = SymDim.ceil_div(n, big_den)
      gpu_cdiv = BufferPlan.to_mojo_int(big_cdiv)

      assert gpu_cdiv ==
               "(0 if (Int(_dim_0)) <= 0 else (((Int(_dim_0) - 1) // 9223372036854775807) + 1))"

      refute gpu_cdiv =~ "+ 9223372036854775806"

      gpu_align = BufferPlan.to_mojo_int(SymDim.align_up(n, 256))
      assert gpu_align == "(0 if (Int(_dim_0)) <= 0 else (((Int(_dim_0) - 1) // 256) + 1) * 256)"

      # Valid INT64_MIN coordinates are accepted by general to_mojo_int/to_mojo_i64,
      # while checked workspace sizing still reserves INT64_MIN as its overflow sentinel.
      assert BufferPlan.to_mojo_int(-9_223_372_036_854_775_808) == "-9223372036854775808"
      assert BufferPlan.to_mojo_i64(-9_223_372_036_854_775_808) == "Int64(-9223372036854775808)"

      assert BufferPlan.to_mojo_row_major([3, big_cdiv]) ==
               "row_major(Coord(Idx[3], (0 if (Int(_dim_0)) <= 0 else (((Int(_dim_0) - 1) // 9223372036854775807) + 1))))"

      assert_raise ArithmeticError, fn ->
        BufferPlan.to_mojo_checked_i64(SymDim.add(n, -9_223_372_036_854_775_808))
      end

      # INT64_MIN numerator in ceil_div evaluates safely to 0 (and max_one to 1)
      min_x = SymDim.affine(-1, 0, -big_den)
      assert BufferPlan.eval_size(SymDim.max_one(SymDim.ceil_div(min_x, 2)), {1}) == 1
      assert BufferPlan.to_mojo_int(SymDim.ceil_div(min_x, 2)) =~ "(0 if ("

      # Nested %SymDim.Prod{} flattens and emits zero-volume short-circuiting on both CPU and GPU
      q_half = SymDim.ceil_div(m, 2)
      z_half = SymDim.floor_div(n, 2)
      nested_prod = %SymDim.Prod{factors: [q_half, q_half, q_half, q_half, z_half]}
      nested_bytes = BufferPlan.factored_raw_bytes({nested_prod}, {:f, 32})
      assert BufferPlan.eval_size(nested_bytes, {1, 131_072}) == 4
      assert BufferPlan.to_mojo_checked_i64(nested_bytes) =~ "_dfm_ws_chk_prod("
      assert BufferPlan.to_mojo_int(nested_bytes) =~ "(0 if ("

      # Out-of-range denominator/alignment literals are rejected in both checked and GPU codegen
      assert_raise ArgumentError, ~r/denominator/, fn ->
        BufferPlan.to_mojo_checked_i64(%SymDim.Div{
          num: n,
          den: 9_223_372_036_854_775_808,
          mode: :ceil
        })
      end

      assert_raise ArgumentError, ~r/alignment/, fn ->
        BufferPlan.to_mojo_checked_i64(%SymDim.Align{expr: n, align: 0})
      end

      assert_raise ArgumentError, ~r/denominator/, fn ->
        BufferPlan.to_mojo_int(%SymDim.Div{num: n, den: 0, mode: :ceil})
      end

      # Factored zero-volume tensor has 0 elements (4-byte min allocation) at {1, 65536},
      # while {2, 65536} has 2^64 elements and raises Int64 overflow.
      factored = BufferPlan.factored_raw_bytes({m, m, m, m, nm1}, {:f, 32})
      assert BufferPlan.eval_size(factored, {1, 65_536}) == 4

      assert_raise ArithmeticError, fn ->
        BufferPlan.eval_size(factored, {2, 65_536})
      end

      assert BufferPlan.to_mojo_checked_i64(factored) =~ "_dfm_ws_chk_prod("

      assert BufferPlan.to_mojo_checked_i64(0) == "0"
      assert BufferPlan.to_mojo_checked_i64(256) == "256"
      assert BufferPlan.to_mojo_checked_i64(-1) == "-1"

      assert_raise ArithmeticError, fn ->
        BufferPlan.to_mojo_checked_i64(9_223_372_036_854_775_808)
      end
    end

    test "resolve_alias_root/2 raises ArgumentError on cyclic and self-aliased maps" do
      cyclic = %{1 => 2, 2 => 3, 3 => 1}

      assert_raise ArgumentError, ~r/cyclic view_alias/, fn ->
        BufferPlan.resolve_alias_root(1, cyclic)
      end

      assert_raise ArgumentError, ~r/cyclic view_alias/, fn ->
        BufferPlan.resolve_alias_root(7, %{7 => 7})
      end

      assert_raise ArgumentError, ~r/cyclic view_alias/, fn ->
        BufferPlan.resolve_alias_root(0, %{0 => 1, 1 => 1})
      end

      assert BufferPlan.resolve_alias_root(4, cyclic) == 4
      assert BufferPlan.resolve_alias_root(10, %{10 => 20, 20 => 30}) == 30
    end

    test "BufferPlan.stage_writes/1 and stage_reads/1 stay AST-identical to Donation across all stage tags" do
      bp_path = Path.join(@root, "lib/dark_flame_master/buffer_plan.ex")
      donation_path = Path.join(@root, "lib/dark_flame_master/donation.ex")

      bp_w = Map.new(CodegenGolden.extract_stage_clauses(bp_path, :stage_writes, 1))
      don_w = Map.new(CodegenGolden.extract_stage_clauses(donation_path, :stage_writes, 1))

      assert map_size(bp_w) == 48

      for {tag, bp_clause} <- bp_w do
        don_clause = Map.fetch!(don_w, tag)

        assert bp_clause === don_clause,
               "stage_writes/1 AST drift between buffer_plan.ex and donation.ex for #{inspect(tag)}"
      end

      bp_r = Map.new(CodegenGolden.extract_stage_clauses(bp_path, :stage_reads, 1))
      don_r = Map.new(CodegenGolden.extract_stage_clauses(donation_path, :stage_reads, 1))

      shared_read_tags =
        MapSet.intersection(MapSet.new(Map.keys(bp_r)), MapSet.new(Map.keys(don_r)))

      assert map_size(bp_r) == 48
      assert MapSet.size(shared_read_tags) == 46

      for tag <- shared_read_tags do
        bp_clause = Map.fetch!(bp_r, tag)
        don_clause = Map.fetch!(don_r, tag)

        assert bp_clause === don_clause,
               "stage_reads/1 AST drift between buffer_plan.ex and donation.ex for #{inspect(tag)}"
      end

      # Verify recursive control-flow reads include inputs, init_ids, subgraph outputs, and nested stage reads
      cond_stage =
        {:cond,
         %{
           inputs: [1],
           outputs: [9],
           clauses: [
             %{
               pred_sub: %{stages: [{:fused_elem, %{inputs: [2]}}], output_ids: [3]},
               branch_sub: %{stages: [{:dot, %{lhs: 4, rhs: 5}}], output_ids: [6]}
             }
           ],
           else_sub: %{stages: [{:transpose, %{input: 7}}], output_ids: [8]}
         }}

      assert Enum.sort(BufferPlan.stage_reads(cond_stage)) == [1, 2, 3, 4, 5, 6, 7, 8]

      lazy_cond_stub =
        {:cond,
         %{
           inputs: [1],
           outputs: [9],
           clauses: [],
           else_sub: %{stages: [], local_buffers: [], output_ids: []},
           lazy_reads: [1, 42, 99]
         }}

      assert Enum.sort(BufferPlan.stage_reads(lazy_cond_stub)) == [1, 42, 99]

      while_stage =
        {:while,
         %{
           inputs: [1],
           init_ids: [2],
           outputs: [9],
           cond_sub: %{stages: [{:fused_elem, %{inputs: [3]}}], output_ids: [4]},
           body_sub: %{stages: [{:reduce, %{input: 5}}], output_ids: [6]}
         }}

      assert Enum.sort(BufferPlan.stage_reads(while_stage)) == [1, 2, 3, 4, 5, 6]

      # build_region_spec/5 passes custom :stage_reads_fn recursively into nested :cond/:while subgraphs
      nested_stages = [
        {:fused_elem, %{inputs: [0], out_node: 10, out_nodes: [10]}},
        {:while,
         %{
           inputs: [0],
           init_ids: [0],
           outputs: [20],
           state_buffers: [],
           cond_sub: %{stages: [], local_buffers: [], output_ids: [0]},
           body_sub: %{
             stages: [
               {:cond,
                %{
                  inputs: [0],
                  outputs: [15],
                  clauses: [
                    %{
                      pred_sub: %{stages: [], local_buffers: [], output_ids: [0]},
                      branch_sub: %{
                        stages: [
                          {:fused_elem,
                           %{inputs: [0], out_node: 15, out_nodes: [15], extra_read: 10}}
                        ],
                        local_buffers: [],
                        output_ids: [15]
                      }
                    }
                  ],
                  else_sub: %{stages: [], local_buffers: [], output_ids: [0]}
                }}
             ],
             local_buffers: [],
             output_ids: [15]
           }
         }},
        {:fused_elem, %{inputs: [20], out_node: 30, out_nodes: [30]}}
      ]

      nested_bufs = [
        %{node_id: 10, size: 1, type: {:f, 32}, shape: {}},
        %{node_id: 20, size: 1, type: {:f, 32}, shape: {}}
      ]

      custom_reads_fn = fn
        {:fused_elem, %{extra_read: extra} = st} -> [extra | st.inputs]
        other -> BufferPlan.stage_reads(other)
      end

      nested_spec =
        BufferPlan.build_region_spec(nested_stages, nested_bufs, [30], 64,
          stage_reads_fn: custom_reads_fn
        )

      {nested_offs, _nested_tot} = BufferPlan.plan_hierarchical(nested_spec, 64)
      assert nested_offs[{:temp, 10}] != nested_offs[{:temp, 20}]
    end

    test "dominates?/2 decomposes RHS max before LHS max and validates mixed static+symbolic cond/while slot sharing" do
      n = SymDim.sym(0)
      al = SymDim.align_up(SymDim.mul(n, 16), 64)
      sum_sz = BufferPlan.size_add(128, BufferPlan.size_add(al, al))

      assert BufferPlan.dominates?({:max, [64, al, sum_sz]}, {:max, [64, al]})
      refute BufferPlan.dominates?({:max, [64, al]}, {:max, [64, al, sum_sz]})

      spec = %{
        intervals: [
          {{:temp, 8}, 0, 2, al},
          {{:temp, 9}, 1, 2, 64},
          {{:temp, 19}, 2, 2, 64}
        ],
        regions: [
          {:cond_region, 0,
           [
             %{regions: [], intervals: [{{:temp, 2}, 0, 1, 64}]},
             %{regions: [], intervals: [{{:temp, 5}, 0, 1, al}]},
             %{regions: [], intervals: [{{:temp, 7}, 0, 1, al}]}
           ]},
          {:while_region, 2, [{{:temp, 10}, 0, 0, al}, {{:temp, 11}, 0, 0, 64}],
           %{regions: [], intervals: [{{:temp, 13}, 0, 1, 64}]},
           %{regions: [], intervals: [{{:temp, 15}, 0, 2, al}, {{:temp, 17}, 1, 2, 64}]}}
        ]
      }

      {offsets, total} = BufferPlan.plan_hierarchical(spec, 64)

      for k <- [2, 5, 7, 8, 9, 10, 11, 13, 15, 17, 19] do
        assert Map.has_key?(offsets, {:temp, k})
      end

      assert BufferPlan.eval_size(total, {5}) >= 640
    end
  end

  defp baseline_first_fit_total(intervals, align) do
    sorted =
      intervals
      |> Enum.map(fn {k, b, d, sz} ->
        {k, b, max(b, d), BufferPlan.align_up(max(sz, 0), align)}
      end)
      |> Enum.sort_by(fn {_k, b, _d, sz} -> {b, -sz} end)

    {_placed, peak} =
      Enum.reduce(sorted, {[], 0}, fn {key, b, d, bytes}, {acc, peak} ->
        active =
          for({_k, ob, od, off, sz} <- acc, sz > 0 and ob <= d and od >= b, do: {off, off + sz})
          |> Enum.sort()

        off = first_fit_offset(active, 0, bytes)
        {[{key, b, d, off, bytes} | acc], max(peak, off + bytes)}
      end)

    peak
  end

  defp first_fit_offset([], cursor, _bytes), do: cursor

  defp first_fit_offset([{s, e} | rest], cursor, bytes) do
    if cursor + bytes <= s do
      cursor
    else
      first_fit_offset(rest, max(cursor, e), bytes)
    end
  end
end
