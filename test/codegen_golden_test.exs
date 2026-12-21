defmodule DarkFlameMaster.CodegenGoldenTest do
  use ExUnit.Case, async: false

  @moduletag :golden

  alias DarkFlameMaster.TestSupport.CodegenGolden

  @root Path.expand("..", __DIR__)

  describe "L1 / L2 / L3 golden corpus determinism and structural invariants" do
    test "covers all executable CPU and GPU stage tags across the golden corpus" do
      results = CodegenGolden.snapshot_all()
      assert length(results) >= 100

      gpu_tags =
        results
        |> Enum.filter(&(&1.target == :gpu))
        |> Enum.flat_map(& &1.stage_tags)
        |> MapSet.new()

      cpu_tags =
        results
        |> Enum.filter(&(&1.target == :cpu))
        |> Enum.flat_map(& &1.stage_tags)
        |> MapSet.new()

      all = MapSet.new(CodegenGolden.all_stage_tags())
      expected_gpu = MapSet.difference(all, MapSet.new([:io_call, :runtime_call]))

      expected_cpu =
        MapSet.difference(
          all,
          MapSet.new([:io_call, :runtime_call, :qkv_post, :top_k, :weighted_combine])
        )

      missing_gpu = MapSet.difference(expected_gpu, gpu_tags) |> MapSet.to_list() |> Enum.sort()
      missing_cpu = MapSet.difference(expected_cpu, cpu_tags) |> MapSet.to_list() |> Enum.sort()

      assert missing_gpu == [], "Missing GPU stage tags in golden corpus: #{inspect(missing_gpu)}"
      assert missing_cpu == [], "Missing CPU stage tags in golden corpus: #{inspect(missing_cpu)}"
    end

    test "emits byte-identical L1/L2/L3 artifacts across repeated evaluations and holds structural invariants" do
      run1 = CodegenGolden.snapshot_all()
      run2 = CodegenGolden.snapshot_all()

      assert CodegenGolden.diff_snapshots(run1, run2) == []

      {:ok, host_charlist} = :inet.gethostname()
      hostname = List.to_string(host_charlist)

      for entry <- run1 do
        mojo = entry.mojo
        assert is_binary(mojo) and byte_size(mojo) > 0, "Empty Mojo output for #{entry.id}"

        # Zero host paths or host leakage in emitted Mojo
        refute String.contains?(mojo, "/Users/"), "Host path leaked in #{entry.id}"
        refute String.contains?(mojo, "/home/"), "Host path leaked in #{entry.id}"
        refute String.contains?(mojo, "/var/folders/"), "Temp path leaked in #{entry.id}"
        refute String.contains?(mojo, "/tmp/"), "Temp path leaked in #{entry.id}"

        if byte_size(hostname) >= 6 do
          refute String.contains?(mojo, hostname), "Hostname leaked in #{entry.id}"
        end

        if entry.target == :cpu do
          refute String.contains?(mojo, "List["),
                 "CPU Mojo output for #{entry.id} contains List[ (breaks zero-runtime standalone AOT)"
        end

        if entry.target == :gpu do
          assert_gpu_structural_invariants!(entry.id, mojo)
        end
      end
    end
  end

  describe "AST stage-table census across graph.ex, codegen/gpu.ex, codegen/cpu.ex, and donation.ex" do
    test "stage tag sets match the declared universe with explicit exclusions" do
      universe = MapSet.new(CodegenGolden.all_stage_tags())
      assert MapSet.size(universe) == 50

      graph_path = Path.join(@root, "lib/dark_flame_master/graph.ex")
      gpu_path = Path.join(@root, "lib/dark_flame_master/codegen/gpu.ex")
      cpu_path = Path.join(@root, "lib/dark_flame_master/codegen/cpu.ex")
      donation_path = Path.join(@root, "lib/dark_flame_master/donation.ex")

      graph_in = CodegenGolden.extract_stage_clauses(graph_path, :stage_input_ids, 1)
      donation_w = CodegenGolden.extract_stage_clauses(donation_path, :stage_writes, 1)
      donation_r = CodegenGolden.extract_stage_clauses(donation_path, :stage_reads, 1)
      donation_all_r = CodegenGolden.extract_stage_clauses(donation_path, :stage_all_reads, 1)
      gpu_w = CodegenGolden.extract_stage_clauses(gpu_path, :stage_writes, 1)
      gpu_r = CodegenGolden.extract_stage_clauses(gpu_path, :stage_reads, 1)
      gpu_emit = CodegenGolden.extract_stage_clauses(gpu_path, :emit_stage_kernel, 4)
      cpu_tree = CodegenGolden.extract_stage_clauses(cpu_path, :emit_stage_tree, 3)
      cpu_emit = CodegenGolden.extract_stage_clauses(cpu_path, :emit_stage, 3)

      assert_no_duplicate_tags!(graph_in, "graph.ex stage_input_ids/1")
      assert_no_duplicate_tags!(donation_w, "donation.ex stage_writes/1")
      assert_no_duplicate_tags!(donation_r, "donation.ex stage_reads/1")
      assert_no_duplicate_tags!(gpu_w, "gpu.ex stage_writes/1")
      assert_no_duplicate_tags!(gpu_r, "gpu.ex stage_reads/1")
      assert_no_duplicate_tags!(gpu_emit, "gpu.ex emit_stage_kernel/4")

      host_only = MapSet.new([:io_call, :runtime_call])
      gpu_only = MapSet.new([:qkv_post, :top_k, :weighted_combine])
      control_flow = MapSet.new([:cond, :while])

      assert tag_set(graph_in) == universe
      assert tag_set(donation_w) == universe
      assert tag_set(donation_all_r) == control_flow
      assert tag_set(donation_r) == MapSet.difference(universe, control_flow)

      expected_gpu = MapSet.difference(universe, host_only)
      assert tag_set(gpu_w) == expected_gpu
      assert tag_set(gpu_r) == expected_gpu
      assert tag_set(gpu_emit) == expected_gpu

      expected_cpu = MapSet.difference(universe, MapSet.union(host_only, gpu_only))
      assert tag_set(cpu_tree) == control_flow
      assert MapSet.disjoint?(tag_set(cpu_tree), tag_set(cpu_emit))
      assert MapSet.union(tag_set(cpu_tree), tag_set(cpu_emit)) == expected_cpu
    end

    test "gpu.ex and donation.ex shared stage_writes/1 and stage_reads/1 bodies are AST-equal" do
      gpu_path = Path.join(@root, "lib/dark_flame_master/codegen/gpu.ex")
      donation_path = Path.join(@root, "lib/dark_flame_master/donation.ex")

      gpu_w = Map.new(CodegenGolden.extract_stage_clauses(gpu_path, :stage_writes, 1))
      don_w = Map.new(CodegenGolden.extract_stage_clauses(donation_path, :stage_writes, 1))

      for {tag, gpu_body} <- gpu_w do
        don_body = Map.fetch!(don_w, tag)

        assert gpu_body == don_body,
               "stage_writes/1 AST drift between gpu.ex and donation.ex for #{inspect(tag)}:\n" <>
                 "gpu.ex:      #{Macro.to_string(gpu_body)}\n" <>
                 "donation.ex: #{Macro.to_string(don_body)}"
      end

      gpu_r = Map.new(CodegenGolden.extract_stage_clauses(gpu_path, :stage_reads, 1))
      don_r = Map.new(CodegenGolden.extract_stage_clauses(donation_path, :stage_reads, 1))

      shared_read_tags =
        MapSet.intersection(MapSet.new(Map.keys(gpu_r)), MapSet.new(Map.keys(don_r)))

      assert MapSet.size(shared_read_tags) == 46

      for tag <- shared_read_tags do
        gpu_body = Map.fetch!(gpu_r, tag)
        don_body = Map.fetch!(don_r, tag)

        assert gpu_body == don_body,
               "stage_reads/1 AST drift between gpu.ex and donation.ex for #{inspect(tag)}:\n" <>
                 "gpu.ex:      #{Macro.to_string(gpu_body)}\n" <>
                 "donation.ex: #{Macro.to_string(don_body)}"
      end
    end
  end

  defp tag_set(clauses), do: clauses |> Enum.map(&elem(&1, 0)) |> MapSet.new()

  defp assert_no_duplicate_tags!(clauses, label) do
    tags = Enum.map(clauses, &elem(&1, 0))
    dups = tags -- Enum.uniq(tags)
    assert dups == [], "Duplicate stage tags in #{label}: #{inspect(dups)}"
  end

  defp assert_gpu_structural_invariants!(case_id, mojo) do
    defined_fns =
      Regex.scan(~r/^def ([A-Za-z0-9_]+)\s*[\(\[]/m, mojo)
      |> Enum.map(fn [_, name] -> name end)
      |> MapSet.new()

    # Every compiled or directly enqueued kernel symbol must have a top-level `def`.
    compiled_refs =
      Regex.scan(
        ~r/(?:compile_function|enqueue_function)\[([A-Za-z0-9_]+)(?:\[|,|\])/,
        mojo
      )
      |> Enum.map(fn [_, name] -> name end)
      |> Enum.uniq()

    for sym <- compiled_refs do
      assert MapSet.member?(defined_fns, sym),
             "Undefined GPU kernel symbol #{sym} referenced in #{case_id}"
    end

    # Cached function pointer struct fields `_fn_0.._fn_{k-1}` must be contiguous from 0.
    fn_indices =
      Regex.scan(~r/^\s+var _fn_(\d+): UInt64$/m, mojo)
      |> Enum.map(fn [_, idx] -> String.to_integer(idx) end)

    if fn_indices != [] do
      assert fn_indices == Enum.to_list(0..(length(fn_indices) - 1)),
             "Non-contiguous cached GPU function indices in #{case_id}: #{inspect(fn_indices)}"
    end
  end
end
