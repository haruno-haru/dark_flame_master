defmodule DarkFlameMaster.Toolchain do
  @moduledoc """
  Manages discovery, AOT compilation, caching, and rpath normalization for the Mojo toolchain.
  """

  alias DarkFlameMaster.Coordinator

  @default_cache_subdir "dfm_cache"

  @doc """
  Locates the `mojo` executable.
  """
  @spec find_mojo() :: {:ok, String.t()} | {:error, String.t()}
  def find_mojo do
    candidates =
      [
        Application.get_env(:dark_flame_master, :mojo_path),
        System.get_env("DFM_MOJO_PATH"),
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

  @doc """
  Returns the Mojo version string, cached in `:persistent_term`.
  """
  @spec mojo_version() :: {:ok, String.t()} | {:error, String.t()}
  def mojo_version do
    key = {__MODULE__, :mojo_version}

    case :persistent_term.get(key, nil) do
      nil ->
        with {:ok, mojo} <- find_mojo() do
          {out, status} = System.cmd(mojo, ["--version"], stderr_to_stdout: true)

          if status == 0 do
            version =
              out
              |> String.split("\n", trim: true)
              |> List.last()
              |> String.trim()

            :persistent_term.put(key, version)
            {:ok, version}
          else
            {:error, "failed to query mojo version: #{out}"}
          end
        end

      version ->
        {:ok, version}
    end
  end

  @doc """
  Returns the `{major, minor}` version tuple parsed from `mojo_version/0`, defaulting to `{1, 2}`.
  """
  @spec mojo_semver() :: {non_neg_integer(), non_neg_integer()}
  def mojo_semver do
    key = {__MODULE__, :mojo_semver}

    case :persistent_term.get(key, nil) do
      {maj, min} ->
        {maj, min}

      nil ->
        parsed =
          case mojo_version() do
            {:ok, ver} ->
              case Regex.run(~r/\b(\d+)\.(\d+)/, ver) do
                [_, maj, min] -> {String.to_integer(maj), String.to_integer(min)}
                _ -> {1, 2}
              end

            _ ->
              {1, 2}
          end

        :persistent_term.put(key, parsed)
        parsed
    end
  end

  @doc """
  Returns `true` when the active Mojo toolchain is 1.4 or newer (MAX 27.x APIs).
  """
  @spec mojo_v14?() :: boolean()
  def mojo_v14? do
    mojo_semver() >= {1, 4}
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
  Compiles Mojo source code AOT into a shared library, using a content-addressed disk cache.

  Options:
    * `:target` - `:cpu` (default) or `:gpu`
    * `:target_accelerator` - explicit `--target-accelerator` string passed to `mojo build`
    * `:cache_dir` - override cache directory
    * `:force` - bypass cache and recompile (default `false`)
    * `:portable_rpath` - rewrite rpath to `@loader_path` / `$ORIGIN` and copy Mojo runtime libs (default `false`)
  """
  @spec compile_shared_lib(String.t(), keyword()) ::
          {:ok, %{path: String.t(), cached: boolean(), hash: String.t(), source_path: String.t()}}
          | {:error, String.t()}
  def compile_shared_lib(source, opts \\ []) when is_binary(source) do
    target = Keyword.get(opts, :target, :cpu)
    force? = Keyword.get(opts, :force, false)
    portable? = Keyword.get(opts, :portable_rpath, false)
    dir = cache_dir(opts)

    with {:ok, mojo} <- find_mojo(),
         {:ok, version} <- mojo_version() do
      accel = target_accelerator(target, mojo, opts)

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

      if not force? and File.regular?(lib_path) do
        {:ok, %{path: lib_path, cached: true, hash: hash, source_path: src_path}}
      else
        Coordinator.single_flight({:compile_shared_lib, lib_path}, fn ->
          if not force? and File.regular?(lib_path) do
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
            args = ["build", src_path, "--emit", "shared-lib"] ++ accel_args ++ ["-o", tmp_lib]

            {output, status} = System.cmd(mojo, args, env: env, stderr_to_stdout: true)

            if status == 0 do
              if portable? do
                normalize_rpath!(tmp_lib, mojo)
              end

              File.rename!(tmp_lib, lib_path)
              {:ok, %{path: lib_path, cached: false, hash: hash, source_path: src_path}}
            else
              File.rm(tmp_lib)

              hint =
                cond do
                  String.contains?(output, "unable to find suitable c compiler") ->
                    "\nHint: install gcc or clang so `mojo build --emit shared-lib` can link."

                  String.contains?(output, "missing Metal Toolchain") ->
                    "\nHint: run `xcodebuild -downloadComponent MetalToolchain` to install the Metal compiler."

                  true ->
                    ""
                end

              {:error, "mojo build failed (status #{status}):\n#{output}#{hint}"}
            end
          end
        end)
      end
    end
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

  @doc false
  def resolve_apple_silicon_fallback(brand_string, supported_output, macos_major) do
    with [_, gen_str] <- Regex.run(~r/Apple\s+M(\d+)/i, brand_string),
         {gen, ""} <- Integer.parse(gen_str) do
      supported =
        Regex.scan(~r/\b(apple-m(\d+)(?:-metal4)?)\b/, supported_output)
        |> Enum.map(fn [_, name, n_str] -> {String.to_integer(n_str), name} end)

      supported_gens = supported |> Enum.map(&elem(&1, 0)) |> MapSet.new()

      cond do
        MapSet.member?(supported_gens, gen) ->
          nil

        supported == [] ->
          nil

        true ->
          max_gen = supported |> Enum.map(&elem(&1, 0)) |> Enum.max()

          if gen > max_gen do
            names = supported |> Enum.map(&elem(&1, 1)) |> MapSet.new()
            metal4 = "apple-m#{max_gen}-metal4"
            base = "apple-m#{max_gen}"

            cond do
              macos_major >= 26 and MapSet.member?(names, metal4) -> metal4
              MapSet.member?(names, base) -> base
              true -> nil
            end
          else
            nil
          end
      end
    else
      _ -> nil
    end
  end

  defp resolve_darwin_fallback_accelerator(mojo) do
    key = {__MODULE__, :darwin_fallback_accel, mojo}

    case :persistent_term.get(key, :not_cached) do
      :not_cached ->
        result = compute_darwin_fallback_accelerator(mojo)
        :persistent_term.put(key, result)
        result

      cached ->
        cached
    end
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

  defp normalize_rpath!(lib_path, mojo_path) do
    case :os.type() do
      {:unix, :darwin} ->
        with {:ok, rt_dir} <- locate_runtime_lib_dir(mojo_path) do
          target_dir = Path.dirname(lib_path)

          for rt_lib <- ["libKGENCompilerRTShared.dylib", "libAsyncRTMojoBindings.dylib"] do
            src = Path.join(rt_dir, rt_lib)
            dst = Path.join(target_dir, rt_lib)

            if File.regular?(src) and not File.regular?(dst) do
              File.cp!(src, dst)
            end
          end

          System.cmd("install_name_tool", ["-add_rpath", "@loader_path", lib_path],
            stderr_to_stdout: true
          )
        end

      {:unix, :linux} ->
        if patchelf = System.find_executable("patchelf") do
          System.cmd(patchelf, ["--set-rpath", "$ORIGIN", lib_path], stderr_to_stdout: true)
        end

      _ ->
        :ok
    end
  end

  defp locate_runtime_lib_dir(mojo_path) do
    real_mojo = resolve_symlink(mojo_path)
    venv_root = real_mojo |> Path.dirname() |> Path.dirname()

    case Path.wildcard(Path.join(venv_root, "lib/python*/site-packages/modular/lib")) do
      [dir | _] -> {:ok, dir}
      [] -> :error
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
