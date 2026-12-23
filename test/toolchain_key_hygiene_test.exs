defmodule DarkFlameMaster.ToolchainKeyHygieneTest do
  use ExUnit.Case, async: true

  alias DarkFlameMaster.Codegen.GPU.{LibAttention, LibCore}
  alias DarkFlameMaster.{Hardware, Toolchain}

  @root Path.expand("..", __DIR__)
  @submodule_dirs [
    "lib/dark_flame_master/codegen/gpu",
    "lib/dark_flame_master/codegen/cpu",
    "lib/dark_flame_master/graph",
    "lib/dark_flame_master/toolchain",
    "lib/dark_flame_master/dynamic",
    "lib/dark_flame_master/metal4_plan",
    "lib/dark_flame_master/hardware"
  ]
  @forbidden_ns_prefixes [
    "Elixir.DarkFlameMaster.Codegen.GPU.",
    "Elixir.DarkFlameMaster.Codegen.CPU.",
    "Elixir.DarkFlameMaster.Graph.",
    "Elixir.DarkFlameMaster.Toolchain.",
    "Elixir.DarkFlameMaster.Dynamic.",
    "Elixir.DarkFlameMaster.Metal4Plan.",
    "Elixir.DarkFlameMaster.Hardware."
  ]
  @rv64_builtins_sha256 "23106821b7faf22c78d4428b83b4cc4be366ff0c85d847f934d6ab40475d17c5"

  describe "extracted submodule key, ETS, facade, and cold-BEAM hygiene" do
    test "all 7 extracted submodule families never reference __MODULE__ or create ETS tables and declare @moduledoc false" do
      files =
        @submodule_dirs
        |> Enum.flat_map(fn rel -> Path.wildcard(Path.join([@root, rel, "**/*.ex"])) end)
        |> Enum.sort()

      assert length(files) >= 60

      for path <- files do
        src = File.read!(path)
        assert src =~ "@moduledoc false", "Missing @moduledoc false in #{path}"

        {:ok, ast} = Code.string_to_quoted(src)

        {_, violations} =
          Macro.prewalk(ast, [], fn
            {:__MODULE__, meta, ctx} = node, acc when is_atom(ctx) ->
              {node, [{:module_macro, meta[:line]} | acc]}

            {{:., meta, [:ets, :new]}, _, _} = node, acc ->
              {node, [{:ets_new, meta[:line]} | acc]}

            node, acc ->
              {node, acc}
          end)

        assert violations == [],
               "Forbidden __MODULE__ or :ets.new usage in #{Path.relative_to(path, @root)}: #{inspect(Enum.reverse(violations))}"
      end
    end

    test "Coordinator runtime table keys stay under exact parent facade modules" do
      # Exercise cross-linker and hardware scheduling paths that write Coordinator keys.
      # Using an unknown target arch skips target-GCC and zig shortcuts so :ld_lld is always probed
      # regardless of host PATH contents.
      _ = Toolchain.resolve_cross_linker("unknown-unknown-linux-gnu", :unknown_arch, nil, nil)
      _ = Hardware.cpu_execution_plan([])

      rt_table = :dark_flame_master_runtime_state
      assert :ets.whereis(rt_table) != :undefined

      rt_keys = rt_table |> :ets.tab2list() |> Enum.map(&elem(&1, 0))

      assert Enum.any?(rt_keys, fn
               tup when is_tuple(tup) and tuple_size(tup) >= 2 ->
                 elem(tup, 0) == DarkFlameMaster.Hardware and elem(tup, 1) == :cpu_execution_plan

               _ ->
                 false
             end)

      assert Enum.any?(rt_keys, fn
               tup when is_tuple(tup) and tuple_size(tup) >= 2 ->
                 elem(tup, 0) == DarkFlameMaster.Toolchain and elem(tup, 1) == :ld_lld

               _ ->
                 false
             end)

      for table <- [rt_table, :dark_flame_master_kernel_cache] do
        if :ets.whereis(table) != :undefined do
          for {key, _val} <- :ets.tab2list(table) do
            case key do
              {mod, _} when is_atom(mod) ->
                assert_canonical_namespace!(mod, key, table)

              tup when is_tuple(tup) and tuple_size(tup) >= 2 and is_atom(elem(tup, 0)) ->
                assert_canonical_namespace!(elem(tup, 0), key, table)

              _ ->
                :ok
            end
          end
        end
      end
    end

    test "Codegen.GPU.LibCore preserves all 4 delegated flash-attention helper exports" do
      assert LibCore.emit_gpu_flash_decode_split_helper() ==
               LibAttention.emit_gpu_flash_decode_split_helper()

      assert LibCore.emit_gpu_flash_decode_gqa_split_helper() ==
               LibAttention.emit_gpu_flash_decode_gqa_split_helper()

      assert LibCore.emit_gpu_flash_decode_combine_helper() ==
               LibAttention.emit_gpu_flash_decode_combine_helper()

      assert LibCore.emit_gpu_flash_prefill_apple_m5_helper() ==
               LibAttention.emit_gpu_flash_prefill_apple_m5_helper()
    end

    test "cold BEAM decodes manifest.etf containing every Hardware ISA feature atom via [:safe]" do
      feature_atoms =
        [
          Hardware.LlvmFeatures,
          Hardware.Riscv64
        ]
        |> Enum.flat_map(&extract_beam_feature_atoms/1)
        |> Enum.uniq()
        |> Enum.sort()

      assert length(feature_atoms) >= 50

      tmp_dir =
        Path.join(
          System.tmp_dir!(),
          "dfm_cold_manifest_#{System.unique_integer([:positive, :monotonic])}"
        )

      File.mkdir_p!(tmp_dir)

      on_exit(fn -> File.rm_rf(tmp_dir) end)

      manifest = %{
        version: 2,
        entries: %{
          "cold_entry" => %{
            device: :cpu,
            standalone: true,
            required_features: feature_atoms
          }
        }
      }

      manifest_path = Path.join(tmp_dir, "manifest.etf")
      File.write!(manifest_path, :erlang.term_to_binary(manifest))

      ebin_dirs =
        :code.get_path()
        |> Enum.map(&List.to_string/1)
        |> Enum.filter(&File.dir?/1)

      pa_args = Enum.flat_map(ebin_dirs, fn dir -> ["-pa", dir] end)
      elixir_bin = System.find_executable("elixir")
      assert is_binary(elixir_bin)

      script = """
      refute Code.loaded?(DarkFlameMaster.Hardware.LlvmFeatures)
      refute Code.loaded?(DarkFlameMaster.Hardware.Riscv64)
      m = DarkFlameMaster.Toolchain.read_manifest(#{inspect(tmp_dir)})
      true = is_map(m)
      feats = m.entries["cold_entry"].required_features
      true = length(feats) == #{length(feature_atoms)}
      IO.puts("COLD_MANIFEST_OK:" <> Integer.to_string(length(feats)))
      """

      {out, status} =
        System.cmd(elixir_bin, pa_args ++ ["-e", "import ExUnit.Assertions\n" <> script],
          stderr_to_stdout: true
        )

      assert status == 0, "Cold BEAM manifest decode failed (status #{status}):\n#{out}"
      assert out =~ "COLD_MANIFEST_OK:#{length(feature_atoms)}"
    end

    test "rv64 half-float builtins Mojo source stays byte-identical" do
      sha =
        :crypto.hash(:sha256, Toolchain.rv64_half_builtins_mojo_source())
        |> Base.encode16(case: :lower)

      assert sha == @rv64_builtins_sha256
    end
  end

  defp extract_beam_feature_atoms(mod) do
    beam = :code.which(mod)
    {:ok, {^mod, [atoms: atoms]}} = :beam_lib.chunks(beam, [:atoms])

    atoms
    |> Enum.map(&elem(&1, 1))
    |> Enum.filter(fn atom ->
      s = Atom.to_string(atom)
      Regex.match?(~r/^[a-z][a-z0-9_]*$/, s) and byte_size(s) <= 32
    end)
  end

  defp assert_canonical_namespace!(mod, key, table) do
    name = Atom.to_string(mod)

    if Enum.any?(@forbidden_ns_prefixes, &String.starts_with?(name, &1)) do
      flunk(
        "Submodule-scoped Coordinator key #{inspect(key)} found in #{inspect(table)}; " <>
          "use the parent facade namespace instead"
      )
    end
  end
end
