defmodule DarkFlameMaster.ToolchainKeyHygieneTest do
  use ExUnit.Case, async: true

  alias DarkFlameMaster.Toolchain

  @root Path.expand("..", __DIR__)
  @toolchain_dir Path.join(@root, "lib/dark_flame_master/toolchain")
  @dynamic_dir Path.join(@root, "lib/dark_flame_master/dynamic")
  @rv64_builtins_sha256 "23106821b7faf22c78d4428b83b4cc4be366ff0c85d847f934d6ab40475d17c5"

  describe "extracted toolchain submodule key and ETS hygiene" do
    test "submodules never reference __MODULE__ or create ETS tables and declare @moduledoc false" do
      files =
        (Path.wildcard(Path.join(@toolchain_dir, "**/*.ex")) ++
           Path.wildcard(Path.join(@dynamic_dir, "**/*.ex")))
        |> Enum.sort()

      assert length(files) >= 10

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

    test "Coordinator runtime table keys for Toolchain submodules stay namespaced under DarkFlameMaster.Toolchain" do
      # Exercise cross-linker resolution paths that touch Coordinator keys in Toolchain.CrossLink.
      _ = Toolchain.resolve_cross_linker("unknown-unknown-linux-gnu", :unknown_arch, nil, nil)

      for table <- [:dark_flame_master_runtime_state, :dark_flame_master_kernel_cache] do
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

    test "rv64 half-float builtins Mojo source stays byte-identical" do
      sha =
        :crypto.hash(:sha256, Toolchain.rv64_half_builtins_mojo_source())
        |> Base.encode16(case: :lower)

      assert sha == @rv64_builtins_sha256
    end
  end

  defp assert_canonical_namespace!(mod, key, table) do
    name = Atom.to_string(mod)

    if String.starts_with?(name, "Elixir.DarkFlameMaster.Toolchain.") do
      flunk(
        "Submodule-scoped Coordinator key #{inspect(key)} found in #{inspect(table)}; " <>
          "use DarkFlameMaster.Toolchain namespace instead"
      )
    end
  end
end
