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
      hash =
        :crypto.hash(:sha256, [version, "|", Atom.to_string(target), "|", source])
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
            args = ["build", src_path, "--emit", "shared-lib", "-o", tmp_lib]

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
                if String.contains?(output, "unable to find suitable c compiler"),
                  do: "\nHint: install gcc or clang so `mojo build --emit shared-lib` can link.",
                  else: ""

              {:error, "mojo build failed (status #{status}):\n#{output}#{hint}"}
            end
          end
        end)
      end
    end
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
