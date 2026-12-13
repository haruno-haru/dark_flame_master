defmodule DarkFlameMaster.Toolchain do
  @moduledoc """
  Manages discovery, AOT compilation, caching, and rpath normalization for the Mojo toolchain.
  """

  alias DarkFlameMaster.{Coordinator, Mojo}

  @default_cache_subdir "dfm_cache"
  @manifest_filename "manifest.etf"
  @runtime_lib_basenames [
    "libKGENCompilerRTShared",
    "libAsyncRTMojoBindings",
    "libAsyncRTRuntimeGlobals",
    "libMSupportGlobals"
  ]
  @gpu_check_prelude """
  from std.ffi import c_int
  from std.memory import alloc, Layout, stack_allocation
  from max.gpu import block_idx, block_dim, thread_idx, barrier
  from max.gpu.memory import AddressSpace
  """

  @doc """
  Locates the `mojo` executable.
  """
  @spec find_mojo(keyword()) :: {:ok, String.t()} | {:error, String.t()}
  def find_mojo(opts \\ []) do
    configured =
      case Keyword.fetch(opts, :mojo_path) do
        {:ok, val} -> val
        :error -> Application.get_env(:dark_flame_master, :mojo_path)
      end

    case configured do
      :disabled ->
        {:error, "mojo toolchain disabled via :mojo_path"}

      explicit when is_binary(explicit) and explicit != "" ->
        if File.regular?(explicit) do
          {:ok, explicit}
        else
          {:error, "configured :mojo_path does not exist: #{explicit}"}
        end

      _ ->
        case System.get_env("DFM_MOJO_PATH") do
          env_path when is_binary(env_path) and env_path != "" ->
            if File.regular?(env_path) do
              {:ok, env_path}
            else
              {:error, "DFM_MOJO_PATH does not exist: #{env_path}"}
            end

          _ ->
            candidates =
              [
                System.find_executable("mojo"),
                Path.expand("~/.local/bin/mojo"),
                Path.expand("~/.local/share/mojo-venv/bin/mojo")
              ]
              |> Enum.reject(&is_nil/1)

            case Enum.find(candidates, &File.regular?/1) do
              nil ->
                {:error,
                 "mojo executable not found; install mojo (>= 1.2.0) or set :dark_flame_master, :mojo_path"}

              path ->
                {:ok, path}
            end
        end
    end
  end

  @doc """
  Returns the Mojo version string, cached in `DarkFlameMaster.Coordinator`.
  """
  @spec mojo_version(keyword()) :: {:ok, String.t()} | {:error, String.t()}
  def mojo_version(opts \\ []) do
    with {:ok, mojo} <- find_mojo(opts) do
      Coordinator.fetch_or_store({__MODULE__, :mojo_version, mojo}, fn ->
        {out, status} = System.cmd(mojo, ["--version"], stderr_to_stdout: true)

        if status == 0 do
          version =
            out
            |> String.split("\n", trim: true)
            |> List.last()
            |> String.trim()

          {:store, {:ok, version}}
        else
          {:skip, {:error, "failed to query mojo version: #{out}"}}
        end
      end)
    end
  end

  @doc """
  Returns the `{major, minor}` version tuple parsed from `mojo_version/1`.

  When the `mojo` executable is not installed (for example in a precompiled production release),
  falls back to the `mojo_semver` recorded in `precompiled_dir/1`'s `manifest.etf`, or `{1, 2}`.
  """
  @spec mojo_semver(keyword()) :: {non_neg_integer(), non_neg_integer()}
  def mojo_semver(opts \\ []) do
    case mojo_version(opts) do
      {:ok, ver} ->
        parse_semver(ver)

      {:error, _} ->
        case precompiled_manifest(opts) do
          %{mojo_semver: {maj, min}} when is_integer(maj) and is_integer(min) ->
            {maj, min}

          _ ->
            {1, 2}
        end
    end
  end

  defp parse_semver(ver) when is_binary(ver) do
    case Regex.run(~r/\b(\d+)\.(\d+)/, ver) do
      [_, maj, min] -> {String.to_integer(maj), String.to_integer(min)}
      _ -> {1, 2}
    end
  end

  @doc """
  Returns `true` when the active Mojo toolchain (or precompiled manifest) is 1.4 or newer.
  """
  @spec mojo_v14?(keyword()) :: boolean()
  def mojo_v14?(opts \\ []) do
    {maj, min} = mojo_semver(opts)
    maj >= 1 and maj < 20 and {maj, min} >= {1, 4}
  end

  @doc """
  Validates that a `mojo --version` string satisfies `>= 1.2.0` and is not a legacy
  calendar-versioned release (such as Mojo `25.x`, which pip falls back to under Python 3.9).
  """
  @spec validate_mojo_version(String.t(), String.t() | nil) :: :ok | {:error, String.t()}
  def validate_mojo_version(version, mojo_path \\ nil) when is_binary(version) do
    {maj, min} = parse_semver(version)

    if maj >= 1 and maj < 20 and {maj, min} >= {1, 2} do
      :ok
    else
      at = if is_binary(mojo_path), do: " at #{mojo_path}", else: ""

      {:error,
       "unsupported Mojo version #{inspect(version)}#{at}; DarkFlameMaster requires Mojo >= 1.2.0 " <>
         "and MAX >= 26.7.0 (Python 3.10-3.14; macOS default /usr/bin/python3 is 3.9 and falls back to legacy Mojo 25.x). " <>
         ~s(Reinstall with Python 3.12: `pip install "mojo>=1.2.0" "max>=26.7.0"`)}
    end
  end

  @doc """
  Returns the configured precompiled kernel artifact directory, if any.

  Resolved in order from:
    1. `opts[:precompiled_dir]`
    2. `Application.get_env(:dark_flame_master, :precompiled_dir)`
    3. `System.get_env("DFM_PRECOMPILED_DIR")`

  Accepts either a directory path string or `{otp_app, relative_path}` (for example
  `{:my_app, "priv/dfm_kernels"}`).
  """
  @spec precompiled_dir(keyword()) :: String.t() | nil
  def precompiled_dir(opts \\ []) do
    raw =
      Keyword.get(opts, :precompiled_dir) ||
        Application.get_env(:dark_flame_master, :precompiled_dir) ||
        System.get_env("DFM_PRECOMPILED_DIR")

    resolve_dir_spec(raw)
  end

  defp resolve_dir_spec(nil), do: nil
  defp resolve_dir_spec(""), do: nil
  defp resolve_dir_spec(path) when is_binary(path), do: Path.expand(path)

  defp resolve_dir_spec({app, rel}) when is_atom(app) and is_binary(rel) do
    try do
      Application.app_dir(app, rel)
    rescue
      _ -> nil
    end
  end

  @doc """
  Computes the toolchain-independent SHA-256 lookup key for a `(target, source)` pair.
  """
  @spec source_key(:cpu | :gpu, String.t()) :: String.t()
  def source_key(target, source) when target in [:cpu, :gpu] and is_binary(source) do
    :crypto.hash(:sha256, [Atom.to_string(target), "|", source])
    |> Base.encode16(case: :lower)
    |> binary_part(0, 24)
  end

  @doc """
  Reads the precompiled kernel manifest from `dir/manifest.etf`, returning `nil` if absent.
  """
  @spec read_manifest(String.t()) :: map() | nil
  def read_manifest(dir) when is_binary(dir) do
    path = Path.join(dir, @manifest_filename)

    case File.read(path) do
      {:ok, bin} ->
        try do
          case :erlang.binary_to_term(bin, [:safe]) do
            %{version: 1, entries: entries} = manifest when is_map(entries) -> manifest
            _ -> nil
          end
        rescue
          _ -> nil
        end

      {:error, _} ->
        nil
    end
  end

  @doc """
  Atomically records a compiled shared library entry into `dir/manifest.etf`.
  """
  @spec record_manifest_entry(
          String.t(),
          :cpu | :gpu,
          String.t(),
          String.t(),
          {non_neg_integer(), non_neg_integer()},
          boolean()
        ) :: :ok
  def record_manifest_entry(dir, target, source, lib_path, semver, apple_fallback_gpu? \\ false)
      when is_binary(dir) and target in [:cpu, :gpu] and is_binary(source) and is_binary(lib_path) and
             is_boolean(apple_fallback_gpu?) do
    File.mkdir_p!(dir)
    key = source_key(target, source)
    filename = Path.basename(lib_path)
    manifest_file = Path.join(dir, @manifest_filename)

    run = fn ->
      existing =
        read_manifest(dir) ||
          %{
            version: 1,
            mojo_semver: semver,
            apple_fallback_gpu: apple_fallback_gpu?,
            entries: %{}
          }

      updated =
        existing
        |> Map.put(:mojo_semver, semver)
        |> Map.put(:apple_fallback_gpu, apple_fallback_gpu?)
        |> Map.put(:entries, Map.put(existing.entries, key, filename))

      tmp = Path.join(dir, ".#{@manifest_filename}.#{:erlang.unique_integer([:positive])}.tmp")
      File.write!(tmp, :erlang.term_to_binary(updated))
      File.rename!(tmp, manifest_file)
      :ok
    end

    if Process.whereis(Coordinator) != nil do
      Coordinator.single_flight({:manifest_write, manifest_file}, run)
    else
      run.()
    end
  end

  defp precompiled_manifest(opts) do
    case precompiled_dir(opts) do
      nil -> nil
      dir -> read_manifest(dir)
    end
  end

  defp lookup_precompiled(target, source, opts) do
    with dir when is_binary(dir) <- precompiled_dir(opts),
         %{entries: entries} <- read_manifest(dir),
         key = source_key(target, source),
         filename when is_binary(filename) <- Map.get(entries, key),
         lib_path = Path.join(dir, filename),
         true <- File.regular?(lib_path) do
      {:ok, %{path: lib_path, cached: true, precompiled: true, hash: key, source_path: nil}}
    else
      _ -> :miss
    end
  end

  @doc """
  Returns the on-disk cache directory for compiled Mojo shared libraries.
  """
  @spec cache_dir(keyword()) :: String.t()
  def cache_dir(opts \\ []) do
    dir =
      Keyword.get(opts, :cache_dir) ||
        Application.get_env(:dark_flame_master, :cache_dir) ||
        System.get_env("DFM_CACHE_DIR") ||
        Path.join(System.tmp_dir!(), @default_cache_subdir)

    File.mkdir_p!(dir)
    dir
  end

  @doc """
  Returns the platform shared library file extension (`.dylib` on macOS, `.so` on Linux).
  """
  @spec shared_lib_ext() :: String.t()
  def shared_lib_ext do
    case :os.type() do
      {:unix, :darwin} -> ".dylib"
      _ -> ".so"
    end
  end

  @doc """
  Compiles Mojo source code AOT into a portable native shared library using a content-addressed
  disk cache.

  Every built shared library embeds a relative rpath (`@loader_path` on macOS, `$ORIGIN` on Linux)
  at link time and stages the required Mojo runtime libraries alongside it so the output directory
  is always self-contained and relocatable.

  When `precompiled_dir/1` contains a matching entry in `manifest.etf` (produced by
  `mix dfm.compile`), the precompiled library is returned directly without invoking `mojo`.

  Options:
    * `:target` - `:cpu` (default) or `:gpu`
    * `:target_accelerator` - explicit `--target-accelerator` string passed to `mojo build`
    * `:cache_dir` - override output/cache directory
    * `:precompiled_dir` - override precompiled artifact lookup directory
    * `:force` - bypass cache and recompile (default `false`)
    * `:source_origins` - optional list of `%DarkFlameMaster.Mojo{}` structs (or `{mojo, start_line}` mappings)
      used to remap `mojo build` error lines back to their originating Elixir `file:line`
  """
  @spec compile_shared_lib(String.t() | Mojo.t(), keyword()) ::
          {:ok,
           %{
             path: String.t(),
             cached: boolean(),
             hash: String.t(),
             source_path: String.t() | nil
           }}
          | {:error, String.t()}
  def compile_shared_lib(source, opts \\ [])

  def compile_shared_lib(%Mojo{} = mojo, opts) do
    opts = Keyword.update(opts, :source_origins, [mojo], &[mojo | &1])
    compile_shared_lib(mojo.code, opts)
  end

  def compile_shared_lib(source, opts) when is_binary(source) do
    aot_ctx = Keyword.get(opts, :aot_build)
    target = Keyword.get(opts, :target, :cpu)

    force? =
      Keyword.get(opts, :force, false) or (is_map(aot_ctx) and Map.get(aot_ctx, :force, false))

    source_origins = Keyword.get(opts, :source_origins, [])

    opts =
      if is_map(aot_ctx) do
        opts
        |> Keyword.put(:cache_dir, aot_ctx.output_dir)
        |> then(fn o ->
          if aot_ctx.target_accelerator do
            Keyword.put_new(o, :target_accelerator, aot_ctx.target_accelerator)
          else
            o
          end
        end)
      else
        opts
      end

    if is_nil(aot_ctx) and not force? do
      case lookup_precompiled(target, source, opts) do
        {:ok, prebuilt} ->
          {:ok, prebuilt}

        :miss ->
          do_compile_shared_lib(source, target, force?, source_origins, aot_ctx, opts)
      end
    else
      do_compile_shared_lib(source, target, force?, source_origins, aot_ctx, opts)
    end
  end

  defp do_compile_shared_lib(source, target, force?, source_origins, aot_ctx, opts) do
    dir = cache_dir(opts)

    with {:ok, mojo} <- find_mojo(opts),
         {:ok, version} <- mojo_version(opts),
         :ok <- validate_mojo_version(version, mojo) do
      accel = target_accelerator(target, mojo, opts)
      semver = parse_semver(version)

      hash_input =
        case accel do
          nil -> [version, "|", Atom.to_string(target), "|", source]
          a -> [version, "|", Atom.to_string(target), "|", a, "|", source]
        end

      hash =
        :crypto.hash(:sha256, hash_input)
        |> Base.encode16(case: :lower)
        |> binary_part(0, 24)

      src_path = Path.join(dir, "dfm_#{hash}.mojo")
      lib_path = Path.join(dir, "libdfm_#{hash}#{shared_lib_ext()}")

      build_result =
        if not force? and File.regular?(lib_path) do
          stage_runtime_libs!(dir, mojo)
          {:ok, %{path: lib_path, cached: true, hash: hash, source_path: src_path}}
        else
          build_fn = fn ->
            if not force? and File.regular?(lib_path) do
              stage_runtime_libs!(dir, mojo)
              {:ok, %{path: lib_path, cached: true, hash: hash, source_path: src_path}}
            else
              tmp_src =
                Path.join(
                  dir,
                  "dfm_#{hash}_#{:erlang.unique_integer([:positive])}.mojo"
                )

              tmp_lib =
                Path.join(
                  dir,
                  "libdfm_#{hash}_#{:erlang.unique_integer([:positive])}#{shared_lib_ext()}"
                )

              File.write!(tmp_src, source)
              File.rename!(tmp_src, src_path)

              env = build_env(target)
              accel_args = if accel, do: ["--target-accelerator", accel], else: []

              args =
                ["build", src_path, "--emit", "shared-lib"] ++
                  accel_args ++ rpath_linker_args() ++ ["-o", tmp_lib]

              {output, status} = System.cmd(mojo, args, env: env, stderr_to_stdout: true)

              if status == 0 do
                stage_runtime_libs!(dir, mojo)
                File.rename!(tmp_lib, lib_path)

                if is_map(aot_ctx) do
                  File.rm(src_path)
                end

                {:ok, %{path: lib_path, cached: false, hash: hash, source_path: src_path}}
              else
                File.rm(tmp_lib)

                if is_map(aot_ctx) do
                  File.rm(src_path)
                end

                hint =
                  cond do
                    String.contains?(output, "unable to find suitable c compiler") ->
                      "\nHint: install gcc or clang so `mojo build --emit shared-lib` can link."

                    String.contains?(output, "missing Metal Toolchain") ->
                      "\nHint: run `xcodebuild -downloadComponent MetalToolchain` to install the Metal compiler."

                    true ->
                      ""
                  end

                mapped_output =
                  case source_origins do
                    [] ->
                      output

                    origins ->
                      mappings = Mojo.locate_mappings(source, origins)
                      Mojo.map_error_lines(output, source, src_path, mappings)
                  end

                {:error, "mojo build failed (status #{status}):\n#{mapped_output}#{hint}"}
              end
            end
          end

          if Process.whereis(Coordinator) != nil do
            Coordinator.single_flight({:compile_shared_lib, lib_path}, build_fn)
          else
            build_fn.()
          end
        end

      with {:ok, result} <- build_result do
        if is_map(aot_ctx) do
          record_manifest_entry(
            dir,
            target,
            source,
            result.path,
            semver,
            apple_fallback_gpu?(opts)
          )
        end

        {:ok, result}
      end
    end
  end

  @doc """
  Performs a fast native build-host syntax and static type check on a `%DarkFlameMaster.Mojo{}`
  block using `mojo build -O0 --emit llvm` (no linker, no GPU hardware required, SHA-256 cached).

  Modes:
    * `:standalone` (`:cpu` target) - checks `mojo.code` verbatim (used by `~MOJO\"\"\"...\"\"\"c`)
    * `:gpu_kernel` (`:gpu` target) - prepends the standard inline GPU kernel prelude imports
      before checking (used by `~MOJO\"\"\"...\"\"\"g` and `~MOJO\"\"\"...\"\"\"cg`)

  Controlled via `config :dark_flame_master, mojo_sigils: [...]`:
    * `:check` - `true | :all | [:cpu, :gpu]` (default), `[:cpu]`, `[:gpu]`, or `false | []`
    * `:on_error` - `:raise` (default) or `:warn`
    * `:on_missing_mojo` - `:raise` (default), `:warn`, or `:ignore`
    * `:prelude` - extra Mojo import lines (`[String.t()]` or `[cpu: [...], gpu: [...]]`)
    * `:cache` - whether to cache SHA-256 pass stamps (`true` default, or `false`)

  `DFM_CHECK_MOJO` (`0`/`false`, `cpu`, `gpu`, `all`) overrides `:check`.
  """
  @spec check_source(Mojo.t(), :standalone | :gpu_kernel, keyword()) ::
          :ok | {:warn, String.t()} | {:error, String.t()}
  def check_source(%Mojo{} = mojo, mode, opts \\ [])
      when mode in [:standalone, :gpu_kernel] do
    cfg = mojo_sigils_config(opts)
    target = if mode == :gpu_kernel, do: :gpu, else: :cpu

    if target in cfg.check do
      case find_mojo(opts) do
        {:error, reason} ->
          handle_missing_mojo(reason, cfg.on_missing_mojo)

        {:ok, mojo_bin} ->
          with {:ok, version} <- mojo_version(opts),
               :ok <- validate_mojo_version(version, mojo_bin) do
            run_frontend_check(mojo, mojo_bin, version, mode, target, cfg, opts)
          else
            {:error, reason} -> handle_check_failure(reason, cfg.on_error)
          end
      end
    else
      :ok
    end
  end

  @mojo_sigils_keys [:check, :on_error, :on_missing_mojo, :prelude, :cache]

  @doc """
  Returns the normalized `:mojo_sigils` compile-time checking configuration.
  """
  @spec mojo_sigils_config(keyword()) :: %{
          check: [:cpu | :gpu],
          on_error: :raise | :warn,
          on_missing_mojo: :raise | :warn | :ignore,
          prelude: %{cpu: [String.t()], gpu: [String.t()]},
          cache: boolean()
        }
  def mojo_sigils_config(opts \\ []) do
    app_cfg = Application.get_env(:dark_flame_master, :mojo_sigils, [])
    opt_cfg = Keyword.get(opts, :mojo_sigils, [])

    unless Keyword.keyword?(app_cfg) do
      raise ArgumentError,
            "invalid :dark_flame_master, :mojo_sigils config #{inspect(app_cfg)}; expected a keyword list"
    end

    unless Keyword.keyword?(opt_cfg) do
      raise ArgumentError,
            "invalid :mojo_sigils option #{inspect(opt_cfg)}; expected a keyword list"
    end

    merged = Keyword.merge(app_cfg, opt_cfg)

    case Keyword.keys(merged) -- @mojo_sigils_keys do
      [] ->
        :ok

      unknown ->
        raise ArgumentError,
              "unknown :mojo_sigils option(s): #{inspect(Enum.uniq(unknown))}; " <>
                "supported keys are #{inspect(@mojo_sigils_keys)}"
    end

    check_opt =
      case env_check_override(opts) do
        :unset -> Keyword.get(merged, :check, [:cpu, :gpu])
        override -> override
      end

    %{
      check: normalize_check_targets(check_opt),
      on_error: normalize_on_error(Keyword.get(merged, :on_error, :raise)),
      on_missing_mojo: normalize_on_missing_mojo(Keyword.get(merged, :on_missing_mojo, :raise)),
      prelude: normalize_prelude(Keyword.get(merged, :prelude, [])),
      cache: normalize_cache(Keyword.get(merged, :cache, true))
    }
  end

  defp run_frontend_check(mojo, mojo_bin, version, mode, target, cfg, opts) do
    base_prelude = if mode == :gpu_kernel, do: @gpu_check_prelude, else: ""
    extra_lines = Map.fetch!(cfg.prelude, target)

    extra_prelude =
      case extra_lines do
        [] -> ""
        lines -> Enum.join(lines, "\n") <> "\n"
      end

    full_prelude = base_prelude <> extra_prelude

    prelude_line_count =
      if full_prelude == "", do: 0, else: length(String.split(full_prelude, "\n")) - 1

    check_src = full_prelude <> mojo.code
    start_line = prelude_line_count + 1

    checks_dir = Path.join(cache_dir(opts), "checks")
    File.mkdir_p!(checks_dir)

    hash =
      :crypto.hash(:sha256, [version, "|", Atom.to_string(mode), "|", check_src])
      |> Base.encode16(case: :lower)
      |> binary_part(0, 24)

    stamp_path = Path.join(checks_dir, "ok_#{hash}")

    if cfg.cache and File.regular?(stamp_path) do
      :ok
    else
      uid = :erlang.unique_integer([:positive])
      tmp_src = Path.join(checks_dir, "chk_#{hash}_#{uid}.mojo")
      tmp_ll = Path.join(checks_dir, "chk_#{hash}_#{uid}.ll")

      try do
        File.write!(tmp_src, check_src)

        {output, status} =
          System.cmd(mojo_bin, ["build", "-O0", "--emit", "llvm", tmp_src, "-o", tmp_ll],
            stderr_to_stdout: true
          )

        if status == 0 do
          if cfg.cache do
            tmp_stamp = Path.join(checks_dir, ".ok_#{hash}_#{uid}.tmp")
            File.write!(tmp_stamp, "")
            File.rename!(tmp_stamp, stamp_path)
          end

          :ok
        else
          mapped = Mojo.map_error_lines(output, check_src, tmp_src, [{mojo, start_line}])
          handle_check_failure(mapped, cfg.on_error)
        end
      after
        File.rm(tmp_src)
        File.rm(tmp_ll)
      end
    end
  end

  defp handle_check_failure(reason, :warn), do: {:warn, reason}
  defp handle_check_failure(reason, :raise), do: {:error, reason}

  defp handle_missing_mojo(_reason, :ignore), do: :ok
  defp handle_missing_mojo(reason, :warn), do: {:warn, reason}
  defp handle_missing_mojo(reason, :raise), do: {:error, reason}

  defp env_check_override(opts) do
    raw =
      case Keyword.fetch(opts, :env_check) do
        {:ok, val} -> val
        :error -> System.get_env("DFM_CHECK_MOJO")
      end

    parse_check_env(raw)
  end

  defp parse_check_env(nil), do: :unset
  defp parse_check_env(""), do: :unset

  defp parse_check_env(val) when is_binary(val) do
    case String.downcase(String.trim(val)) do
      v when v in ["0", "false", "no", "none"] ->
        []

      v when v in ["1", "true", "yes", "all"] ->
        [:cpu, :gpu]

      other ->
        other
        |> String.split(",", trim: true)
        |> Enum.map(&String.trim/1)
        |> Enum.map(fn
          "cpu" -> :cpu
          "gpu" -> :gpu
          bad -> raise ArgumentError, "invalid DFM_CHECK_MOJO target: #{inspect(bad)}"
        end)
        |> Enum.uniq()
    end
  end

  defp normalize_check_targets(val) when val in [true, :all], do: [:cpu, :gpu]
  defp normalize_check_targets(val) when val in [false, nil, []], do: []
  defp normalize_check_targets(:cpu), do: [:cpu]
  defp normalize_check_targets(:gpu), do: [:gpu]

  defp normalize_check_targets(list) when is_list(list) do
    Enum.each(list, fn
      t when t in [:cpu, :gpu] ->
        :ok

      other ->
        raise ArgumentError,
              "invalid :mojo_sigils :check target #{inspect(other)}; expected :cpu or :gpu"
    end)

    Enum.uniq(list)
  end

  defp normalize_check_targets(other) do
    raise ArgumentError,
          "invalid :mojo_sigils :check value #{inspect(other)}; expected true, false, :all, or a list of :cpu/:gpu"
  end

  defp normalize_on_error(v) when v in [:raise, :warn], do: v

  defp normalize_on_error(other) do
    raise ArgumentError,
          "invalid :mojo_sigils :on_error value #{inspect(other)}; expected :raise or :warn"
  end

  defp normalize_on_missing_mojo(v) when v in [:raise, :warn, :ignore], do: v

  defp normalize_on_missing_mojo(other) do
    raise ArgumentError,
          "invalid :mojo_sigils :on_missing_mojo value #{inspect(other)}; expected :raise, :warn, or :ignore"
  end

  defp normalize_cache(v) when is_boolean(v), do: v

  defp normalize_cache(other) do
    raise ArgumentError,
          "invalid :mojo_sigils :cache value #{inspect(other)}; expected a boolean"
  end

  defp normalize_prelude([]), do: %{cpu: [], gpu: []}

  defp normalize_prelude(str) when is_binary(str) do
    lines = normalize_prelude_lines(str)
    %{cpu: lines, gpu: lines}
  end

  defp normalize_prelude(list) when is_list(list) do
    if Keyword.keyword?(list) do
      case Keyword.keys(list) -- [:cpu, :gpu] do
        [] ->
          %{
            cpu: list |> Keyword.get(:cpu, []) |> normalize_prelude_lines(),
            gpu: list |> Keyword.get(:gpu, []) |> normalize_prelude_lines()
          }

        unknown ->
          raise ArgumentError,
                "invalid :mojo_sigils :prelude key(s) #{inspect(Enum.uniq(unknown))}; expected :cpu and/or :gpu"
      end
    else
      lines = normalize_prelude_lines(list)
      %{cpu: lines, gpu: lines}
    end
  end

  defp normalize_prelude(other) do
    raise ArgumentError,
          "invalid :mojo_sigils :prelude value #{inspect(other)}; expected a string, list of strings, or [cpu: [...], gpu: [...]]"
  end

  defp normalize_prelude_lines(str) when is_binary(str), do: [String.trim_trailing(str)]

  defp normalize_prelude_lines(list) when is_list(list) do
    Enum.map(list, fn
      s when is_binary(s) -> String.trim_trailing(s)
      other -> raise ArgumentError, "invalid :mojo_sigils :prelude entry: #{inspect(other)}"
    end)
  end

  defp normalize_prelude_lines(other) do
    raise ArgumentError, "invalid :mojo_sigils :prelude entry: #{inspect(other)}"
  end

  @doc """
  Resolves an explicit or fallback `--target-accelerator` flag for GPU builds.

  Returns `nil` when Mojo's native host accelerator detection should be used directly.
  On macOS, if the host Apple Silicon generation is newer than the newest generation in
  `mojo build --print-supported-accelerators`, falls back to the highest supported
  Apple Silicon accelerator target (preferring `-metal4` on macOS 26+).
  """
  @spec target_accelerator(:cpu | :gpu, String.t(), keyword()) :: String.t() | nil
  def target_accelerator(:cpu, _mojo, _opts), do: nil

  def target_accelerator(:gpu, mojo, opts) do
    explicit =
      Keyword.get(opts, :target_accelerator) ||
        Application.get_env(:dark_flame_master, :target_accelerator) ||
        System.get_env("DFM_TARGET_ACCELERATOR")

    case explicit do
      val when is_binary(val) and val != "" ->
        val

      _ ->
        case :os.type() do
          {:unix, :darwin} -> resolve_darwin_fallback_accelerator(mojo)
          _ -> nil
        end
    end
  end

  @doc """
  Returns `true` on macOS when the host Apple Silicon GPU is not natively listed in Mojo's
  accelerator table and therefore uses a fallback `--target-accelerator` target.
  """
  @spec apple_fallback_gpu?(keyword()) :: boolean()
  def apple_fallback_gpu?(opts \\ []) do
    case :os.type() do
      {:unix, :darwin} ->
        case find_mojo(opts) do
          {:ok, mojo} ->
            resolve_darwin_fallback_accelerator(mojo) != nil

          _ ->
            case precompiled_manifest(opts) do
              %{apple_fallback_gpu: fb} when is_boolean(fb) -> fb
              _ -> false
            end
        end

      _ ->
        false
    end
  end

  @doc false
  def resolve_apple_silicon_fallback(brand_string, supported_output, macos_major) do
    supported =
      Regex.scan(~r/\b(apple-m(\d+)(?:-metal4)?)\b/, supported_output)
      |> Enum.map(fn [_, name, n_str] -> {String.to_integer(n_str), name} end)

    if supported == [] do
      nil
    else
      supported_gens = supported |> Enum.map(&elem(&1, 0)) |> MapSet.new()
      names = supported |> Enum.map(&elem(&1, 1)) |> MapSet.new()
      max_gen = supported |> Enum.map(&elem(&1, 0)) |> Enum.max()

      cond do
        match = Regex.run(~r/Apple\s+M(\d+)/i, brand_string) ->
          [_, gen_str] = match
          {gen, ""} = Integer.parse(gen_str)

          if not MapSet.member?(supported_gens, gen) and gen > max_gen do
            pick_apple_target(max_gen, names, macos_major)
          else
            nil
          end

        match = Regex.run(~r/Apple\s+A(\d+)/i, brand_string) ->
          [_, gen_str] = match
          {a_gen, ""} = Integer.parse(gen_str)

          if Regex.match?(~r/\bapple-a#{a_gen}(?:-metal4)?\b/, supported_output) do
            nil
          else
            # Map Apple A-series GPU generations to their M-series equivalent (A14->M1, A18->M4, A19->M5).
            desired = max(1, min(max_gen, a_gen - 14))

            chosen =
              supported_gens
              |> Enum.filter(&(&1 <= desired))
              |> Enum.max(fn -> Enum.min(supported_gens) end)

            pick_apple_target(chosen, names, macos_major)
          end

        true ->
          nil
      end
    end
  end

  defp pick_apple_target(gen, names, macos_major) do
    metal4 = "apple-m#{gen}-metal4"
    base = "apple-m#{gen}"

    cond do
      macos_major >= 26 and MapSet.member?(names, metal4) -> metal4
      MapSet.member?(names, base) -> base
      true -> nil
    end
  end

  defp resolve_darwin_fallback_accelerator(mojo) do
    Coordinator.fetch_or_store({__MODULE__, :darwin_fallback_accel, mojo}, fn ->
      {:store, compute_darwin_fallback_accelerator(mojo)}
    end)
  end

  defp compute_darwin_fallback_accelerator(mojo) do
    with {brand, 0} <- System.cmd("sysctl", ["-n", "machdep.cpu.brand_string"]),
         {supported_out, 0} <-
           System.cmd(mojo, ["build", "--print-supported-accelerators"], stderr_to_stdout: true) do
      macos_major =
        case System.cmd("sw_vers", ["-productVersion"]) do
          {ver, 0} ->
            case ver |> String.trim() |> String.split(".") |> hd() |> Integer.parse() do
              {major, _} -> major
              _ -> 0
            end

          _ ->
            0
        end

      resolve_apple_silicon_fallback(String.trim(brand), supported_out, macos_major)
    else
      _ -> nil
    end
  rescue
    _ -> nil
  end

  @doc """
  Builds the OS environment required by `mojo build`, automatically pointing `DEVELOPER_DIR`
  at `/Applications/Xcode.app/Contents/Developer` on macOS for Metal GPU compilation when available.
  """
  @spec build_env(:cpu | :gpu) :: [{String.t(), String.t()}]
  def build_env(target) do
    case {:os.type(), target} do
      {{:unix, :darwin}, :gpu} ->
        cond do
          System.get_env("DEVELOPER_DIR") not in [nil, ""] ->
            []

          File.dir?("/Applications/Xcode.app/Contents/Developer") ->
            [{"DEVELOPER_DIR", "/Applications/Xcode.app/Contents/Developer"}]

          true ->
            []
        end

      _ ->
        []
    end
  end

  defp rpath_linker_args do
    case :os.type() do
      {:unix, :darwin} -> ["-Xlinker", "-rpath", "-Xlinker", "@loader_path"]
      {:unix, :linux} -> ["-Xlinker", "-rpath", "-Xlinker", "$ORIGIN"]
      _ -> []
    end
  end

  defp stage_runtime_libs!(target_dir, mojo_path) do
    run = fn ->
      with {:ok, rt_dir} <- locate_runtime_lib_dir(mojo_path) do
        case :os.type() do
          {:unix, :darwin} ->
            for base <- @runtime_lib_basenames do
              copy_lib_if_missing!(Path.join(rt_dir, "#{base}.dylib"), target_dir)
            end

          {:unix, :linux} ->
            for base <- @runtime_lib_basenames,
                src <- Path.wildcard(Path.join(rt_dir, "#{base}.so*")) do
              copy_lib_if_missing!(src, target_dir)
            end

          _ ->
            :ok
        end
      end

      :ok
    end

    if Process.whereis(Coordinator) != nil do
      Coordinator.single_flight({:stage_runtime_libs, target_dir}, run)
    else
      run.()
    end
  end

  defp copy_lib_if_missing!(src, target_dir) do
    dst = Path.join(target_dir, Path.basename(src))

    if File.exists?(src) and not File.exists?(dst) do
      case File.read_link(src) do
        {:ok, link_target} ->
          tmp =
            Path.join(
              target_dir,
              ".#{Path.basename(src)}.#{:erlang.unique_integer([:positive])}.tmp"
            )

          case File.ln_s(link_target, tmp) do
            :ok ->
              File.rename(tmp, dst)

            _ ->
              File.rm(tmp)
          end

        {:error, _} ->
          if File.regular?(src) do
            tmp =
              Path.join(
                target_dir,
                ".#{Path.basename(src)}.#{:erlang.unique_integer([:positive])}.tmp"
              )

            File.cp!(src, tmp)
            File.rename!(tmp, dst)
          end
      end
    end
  end

  defp locate_runtime_lib_dir(mojo_path) do
    real_mojo = resolve_symlink(mojo_path)
    venv_root = real_mojo |> Path.dirname() |> Path.dirname()

    candidates =
      Path.wildcard(Path.join(venv_root, "lib/python*/site-packages/modular/lib")) ++
        [Path.join(venv_root, "lib")]

    case Enum.find(candidates, fn dir ->
           File.dir?(dir) and
             Enum.any?(@runtime_lib_basenames, fn base ->
               Path.wildcard(Path.join(dir, "#{base}#{shared_lib_ext()}*")) != []
             end)
         end) do
      nil -> :error
      dir -> {:ok, dir}
    end
  end

  defp resolve_symlink(path) do
    case File.read_link(path) do
      {:ok, target} ->
        resolved =
          if Path.type(target) == :absolute do
            target
          else
            Path.expand(target, Path.dirname(path))
          end

        resolve_symlink(resolved)

      {:error, _} ->
        path
    end
  end
end
