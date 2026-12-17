defmodule Mix.Tasks.Dfm.Cache.Prune do
  @shortdoc "Offline pruning of DarkFlameMaster on-disk Mojo kernel caches"

  @moduledoc """
  Safely prunes DarkFlameMaster on-disk compiled Mojo kernel caches **offline** (when no BEAM
  nodes are actively `mmap`ing shared libraries from the target cache directory).

  ## Command-Line Options

    * `--cache-dir PATH` - override the cache root directory (defaults to the user-private cache directory)
    * `--private-cache-dir PATH` - also prune an explicit node-private fallback cache root (defaults to `DFM_PRIVATE_CACHE_DIR` / `:private_cache_dir` when set)
    * `--all` - remove all cached environment subdirectories and node-private fallback caches
    * `--older-than-days N` - remove cached files and `.tmp` entries older than `N` days (default: `30`)
    * `--tmp-only` - only remove leftover `.tmp` build staging directories
    * `--dry-run` - list paths that would be removed without deleting them

  ## Examples

      mix dfm.cache.prune --dry-run
      mix dfm.cache.prune --tmp-only
      mix dfm.cache.prune --older-than-days 14
      mix dfm.cache.prune --all
  """

  use Mix.Task

  alias DarkFlameMaster.Toolchain

  @switches [
    cache_dir: :string,
    private_cache_dir: :string,
    all: :boolean,
    older_than_days: :integer,
    tmp_only: :boolean,
    dry_run: :boolean
  ]

  @impl Mix.Task
  def run(argv) do
    {parsed, rest, invalid} = OptionParser.parse(argv, strict: @switches)

    if invalid != [] do
      Mix.raise("invalid options for mix dfm.cache.prune: #{inspect(invalid)}")
    end

    if rest != [] do
      Mix.raise("unexpected positional arguments for mix dfm.cache.prune: #{inspect(rest)}")
    end

    root =
      case Keyword.fetch(parsed, :cache_dir) do
        {:ok, dir} ->
          trimmed = String.trim(dir)
          if trimmed == "", do: Mix.raise("--cache-dir requires a non-empty directory path")
          Path.expand(trimmed)

        :error ->
          Path.expand(Toolchain.cache_root())
      end

    reject_dangerous_prune_dir!(root, "--cache-dir")

    priv_subdir =
      case Toolchain.config_value(parsed, :private_cache_dir, "DFM_PRIVATE_CACHE_DIR") do
        dir when is_binary(dir) ->
          expanded = Path.expand(dir)
          reject_dangerous_prune_dir!(expanded, "--private-cache-dir")

          if Path.basename(expanded) == "node_private",
            do: expanded,
            else: Path.join(expanded, "node_private")

        _ ->
          nil
      end

    dry_run? = Keyword.get(parsed, :dry_run, false)
    all? = Keyword.get(parsed, :all, false)
    tmp_only? = Keyword.get(parsed, :tmp_only, false)
    has_days? = Keyword.has_key?(parsed, :older_than_days)
    days = Keyword.get(parsed, :older_than_days, 30)

    if (all? and tmp_only?) or (all? and has_days?) or (tmp_only? and has_days?) do
      Mix.raise("--all, --tmp-only, and --older-than-days are mutually exclusive")
    end

    if days < 0 do
      Mix.raise("--older-than-days must be a non-negative integer, got: #{days}")
    end

    prune_dir(root, :root, "cache", dry_run?, all?, tmp_only?, days)

    if is_binary(priv_subdir) and priv_subdir != Path.join(root, "node_private") and
         not String.starts_with?(priv_subdir, root <> "/") do
      prune_dir(priv_subdir, :private, "private cache", dry_run?, all?, tmp_only?, days)
    end
  end

  defp prune_dir(dir, mode, label, dry_run?, all?, tmp_only?, days) do
    if not File.dir?(dir) do
      Mix.shell().info("DarkFlameMaster #{label} directory does not exist: #{dir}")
    else
      targets =
        cond do
          all? ->
            case mode do
              :root -> list_dfm_cache_entries(dir)
              :private -> list_top_entries(dir)
            end

          tmp_only? ->
            case mode do
              :root -> find_root_tmp_entries(dir)
              :private -> Path.wildcard(Path.join([dir, "**", ".tmp", "*"]), match_dot: true)
            end

          true ->
            cutoff = System.os_time(:second) - days * 86_400

            case mode do
              :root -> find_stale_entries(dir, cutoff)
              :private -> dir |> list_top_entries() |> Enum.filter(&older_than?(&1, cutoff))
            end
        end

      Enum.each(targets, fn path ->
        if dry_run? do
          Mix.shell().info("[dry-run] would remove #{path}")
        else
          File.rm_rf!(path)
        end
      end)

      verb = if dry_run?, do: "Would remove", else: "Removed"

      Mix.shell().info(
        "#{verb} #{length(targets)} DarkFlameMaster #{label} entry(s) under #{dir}"
      )
    end
  end

  defp list_top_entries(root) do
    case File.ls(root) do
      {:ok, entries} -> Enum.map(entries, &Path.join(root, &1))
      {:error, _} -> []
    end
  end

  # Restrict `--all` on cache roots strictly to DarkFlameMaster cache-layout entries so a
  # misconfigured DFM_CACHE_DIR / --cache-dir never deletes unrelated files.
  defp list_dfm_cache_entries(root) do
    case File.ls(root) do
      {:ok, entries} ->
        entries
        |> Enum.filter(&dfm_cache_layout_entry?/1)
        |> Enum.map(&Path.join(root, &1))

      {:error, _} ->
        []
    end
  end

  defp dfm_cache_layout_entry?("node_private"), do: true
  defp dfm_cache_layout_entry?("sigil_checks"), do: true
  defp dfm_cache_layout_entry?(".tmp"), do: true
  defp dfm_cache_layout_entry?(name), do: Regex.match?(~r/\Av\d+\z/, name)

  defp reject_dangerous_prune_dir!(expanded, flag) do
    real_target = Toolchain.resolve_real_path(expanded)
    cwd = Toolchain.resolve_real_path(File.cwd!())
    home = System.user_home() && Toolchain.resolve_real_path(System.user_home())

    cond do
      real_target == "/" ->
        Mix.raise("refusing to prune filesystem root \"/\" via #{flag}")

      home != nil and real_target == home ->
        Mix.raise("refusing to prune user home directory #{inspect(expanded)} via #{flag}")

      real_target == cwd or String.starts_with?(cwd, real_target <> "/") ->
        Mix.raise(
          "refusing to prune current directory or ancestor #{inspect(expanded)} via #{flag}"
        )

      true ->
        :ok
    end
  end

  defp find_root_tmp_entries(root) do
    root_tmp = Path.wildcard(Path.join([root, ".tmp", "*"]), match_dot: true)

    schema_tmp =
      list_schema_dirs(root)
      |> Enum.flat_map(fn vdir ->
        Path.wildcard(Path.join([vdir, "**", ".tmp", "*"]), match_dot: true)
      end)

    node_priv_tmp =
      Path.wildcard(Path.join([root, "node_private", "**", ".tmp", "*"]), match_dot: true)

    Enum.uniq(root_tmp ++ schema_tmp ++ node_priv_tmp)
  end

  defp list_schema_dirs(root) do
    case File.ls(root) do
      {:ok, entries} ->
        entries
        |> Enum.filter(&Regex.match?(~r/\Av\d+\z/, &1))
        |> Enum.map(&Path.join(root, &1))
        |> Enum.filter(&File.dir?/1)

      {:error, _} ->
        []
    end
  end

  defp find_stale_entries(root, cutoff) do
    node_priv_stale =
      Path.wildcard(Path.join([root, "node_private", "*"]))
      |> Enum.filter(&older_than?(&1, cutoff))

    tmp_stale =
      find_root_tmp_entries(root)
      |> Enum.filter(&older_than?(&1, cutoff))
      |> Enum.reject(&under_any?(&1, node_priv_stale))

    artifact_stale =
      list_schema_dirs(root)
      |> Enum.flat_map(fn vdir ->
        Path.wildcard(Path.join([vdir, "**", "libdfm_*.{dylib,so}"]))
      end)
      |> Enum.filter(&older_than?(&1, cutoff))
      |> Enum.reject(&under_any?(&1, node_priv_stale))

    Enum.uniq(node_priv_stale ++ tmp_stale ++ artifact_stale)
  end

  defp under_any?(path, dirs) do
    Enum.any?(dirs, fn dir -> String.starts_with?(path, dir <> "/") end)
  end

  defp older_than?(path, cutoff) do
    case File.stat(path, time: :posix) do
      {:ok, %File.Stat{mtime: mtime}} -> mtime < cutoff
      _ -> false
    end
  end
end
