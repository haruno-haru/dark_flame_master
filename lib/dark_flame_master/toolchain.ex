defmodule DarkFlameMaster.Toolchain do
  @moduledoc false

  import Bitwise
  require Logger

  alias DarkFlameMaster.{Coordinator, Hardware, Mojo, NIF, Sigil}
  alias DarkFlameMaster.Toolchain.{CrossLink, Elf}

  @cache_schema 2
  @nif_abi 5
  @rv64_half_builtins_rev 2
  @min_mojo_semver {1, 3}
  # Mojo legacy CalVer releases were 24.x-26.x before switching to SemVer 1.0+.
  @legacy_calver_min_major 24
  @manifest_filename "manifest.etf"
  @orphan_tmp_max_age_sec 86_400
  @max_symlink_depth 40

  # Core Mojo runtime libraries required whenever a compiled artifact links Modular runtime.
  @core_runtime_lib_stems [
    "libMSupportGlobals",
    "libAsyncRTRuntimeGlobals",
    "libKGENCompilerRTShared",
    "libAsyncRTMojoBindings"
  ]

  # Bottom-up topological order so leaf runtime libraries are loaded first.
  # Mojo 1.3+ splits libLLVMSupport, libMDriverCompilation, and libMDriver out
  # of the core runtime libraries; all present libraries in this list are staged
  # and preloaded in dependency order.
  @runtime_lib_load_order [
    "libLLVMSupport",
    "libMSupportGlobals",
    "libAsyncRTRuntimeGlobals",
    "libKGENCompilerRTShared",
    "libMDriverCompilation",
    "libMDriver",
    "libAsyncRTMojoBindings"
  ]

  @gpu_check_prelude """
  from std.ffi import c_int
  from std.memory import alloc, Layout, stack_allocation, bitcast
  from std.atomic import Atomic
  from max.gpu import block_idx, block_dim, grid_dim, thread_idx, lane_id, barrier
  from max.gpu.globals import WARP_SIZE
  from max.gpu.primitives.warp import sum as warp_sum
  from max.gpu.memory import AddressSpace, external_memory
  """

  @spec cache_schema() :: pos_integer()
  def cache_schema, do: @cache_schema

  @spec nif_abi() :: pos_integer()
  def nif_abi, do: @nif_abi

  @doc false
  @spec runtime_lib_stems() :: [String.t()]
  def runtime_lib_stems, do: @runtime_lib_load_order

  @doc false
  @spec config_value(keyword(), atom(), String.t() | nil, term()) :: term()
  def config_value(opts, key, env_var \\ nil, default \\ nil) do
    opt_val =
      case Keyword.fetch(opts, key) do
        {:ok, v} when v not in [nil, ""] -> {:ok, v}
        _ -> :miss
      end

    with :miss <- opt_val,
         :miss <- app_env_value(key),
         :miss <- os_env_value(env_var) do
      default
    else
      {:ok, val} -> val
    end
  end

  defp app_env_value(key) do
    case Application.get_env(:dark_flame_master, key) do
      v when v not in [nil, ""] -> {:ok, v}
      _ -> :miss
    end
  end

  defp os_env_value(nil), do: :miss

  defp os_env_value(env_var) when is_binary(env_var) do
    case System.get_env(env_var) do
      v when is_binary(v) and v != "" -> {:ok, v}
      _ -> :miss
    end
  end

  @doc false
  @spec compile_opts_key(keyword()) :: tuple()
  def compile_opts_key(opts \\ []) do
    env_defaults = env_compile_opts_snapshot()
    app_env = Application.get_all_env(:dark_flame_master)

    mojo_path = resolve_opt_val(opts, app_env, :mojo_path, env_defaults.mojo_path)
    cache_dir = resolve_opt_val(opts, app_env, :cache_dir, env_defaults.cache_dir)

    raw_precompiled =
      resolve_opt_val(opts, app_env, :precompiled_dir, env_defaults.precompiled_dir)

    precompiled = resolve_dir_spec_cached(raw_precompiled)

    aot_ctx = Keyword.get(opts, :aot_build)
    resolved_aot? = is_map(aot_ctx) and Map.get(aot_ctx, :resolved_targets?, false) == true

    raw_triple =
      if resolved_aot? do
        Map.get(aot_ctx, :target_triple)
      else
        resolve_opt_val(opts, app_env, :target_triple, raw_env_or_nil("DFM_TARGET_TRIPLE"))
      end

    t_triple = validate_target_triple!(raw_triple)

    raw_cpu =
      if resolved_aot? do
        Map.get(aot_ctx, :target_cpu)
      else
        resolve_opt_val(opts, app_env, :target_cpu, raw_env_or_nil("DFM_TARGET_CPU"))
      end

    cpu_class = classify_target_cpu_strict!(raw_cpu)

    if cpu_class == :native and is_binary(t_triple) and cross_target?(target_triple: t_triple) do
      raise ArgumentError,
            ":target_cpu \"native\" cannot be used when cross-compiling for #{t_triple}"
    end

    t_cpu =
      case cpu_class do
        {:explicit, cpu} -> cpu
        _ -> nil
      end

    raw_feats =
      if resolved_aot? do
        Map.get(aot_ctx, :target_features)
      else
        resolve_opt_val(opts, app_env, :target_features, raw_env_or_nil("DFM_TARGET_FEATURES"))
      end

    t_feats = validate_target_features!(raw_feats)

    raw_abi =
      if resolved_aot? do
        Map.get(aot_ctx, :target_abi)
      else
        resolve_opt_val(opts, app_env, :target_abi, raw_env_or_nil("DFM_TARGET_ABI"))
      end

    t_abi = validate_target_abi!(raw_abi, t_triple)

    raw_cross_cc =
      if resolved_aot? do
        Map.get(aot_ctx, :cross_cc)
      else
        resolve_opt_val(opts, app_env, :cross_cc, raw_env_or_nil("DFM_CROSS_CC"))
      end

    t_cross_cc = validate_optional_string!(raw_cross_cc, :cross_cc)

    linker_key =
      if is_binary(t_triple) and cross_target?(target_triple: t_triple) do
        mojo_for_key =
          if is_binary(mojo_path) and executable_file?(mojo_path) do
            mojo_path
          else
            case find_mojo(opts) do
              {:ok, m} -> m
              _ -> nil
            end
          end

        case resolve_cross_linker(
               t_triple,
               target_triple_arch(t_triple),
               t_cross_cc,
               mojo_for_key
             ) do
          {:ok, linker} -> cross_linker_cache_identity(linker)
          _ -> {:unresolved, t_cross_cc}
        end
      else
        t_cross_cc
      end

    accel = explicit_target_accelerator(opts)

    allow_native =
      case Keyword.fetch(opts, :allow_native_precompiled) do
        {:ok, v} when not is_nil(v) ->
          truthy?(v)

        _ ->
          truthy?(Keyword.get(app_env, :allow_native_precompiled)) or
            env_defaults.allow_native_precompiled
      end

    apple_metal4_mma = Keyword.get(opts, :apple_metal4_mma)
    apple_fallback_gpu = Keyword.get(opts, :apple_fallback_gpu)
    cuda_w4_mma = cuda_sm80_mma_gpu?(opts) and not apple_metal4_mma_gpu?(opts)
    standalone_gemm = Keyword.get(opts, :standalone_gemm)
    geometry_facts = Keyword.get(opts, :device_geometry_facts)

    policy_key =
      case Keyword.get(opts, :hardware_policy) do
        %{__struct__: DarkFlameMaster.HardwarePolicy} ->
          opts
          |> DarkFlameMaster.HardwarePolicy.resolve()
          |> DarkFlameMaster.HardwarePolicy.cache_key()

        _ ->
          nil
      end

    {mojo_path, cache_dir, precompiled, t_triple, t_cpu, t_feats, t_abi, linker_key, accel,
     allow_native, apple_metal4_mma, apple_fallback_gpu, cuda_w4_mma, standalone_gemm,
     geometry_facts, policy_key}
  end

  defp raw_env_or_nil(env_var) when is_binary(env_var) do
    case System.get_env(env_var) do
      v when is_binary(v) and v != "" -> v
      _ -> nil
    end
  end

  defp resolve_opt_val(opts, app_env, key, env_default) do
    case Keyword.fetch(opts, key) do
      {:ok, v} when v not in [nil, ""] ->
        v

      _ ->
        case Keyword.fetch(app_env, key) do
          {:ok, v} when v not in [nil, ""] -> v
          _ -> env_default
        end
    end
  end

  defp resolve_dir_spec_cached(nil), do: nil
  defp resolve_dir_spec_cached(""), do: nil

  defp resolve_dir_spec_cached({app, rel} = spec) when is_atom(app) and is_binary(rel) do
    Coordinator.fetch_or_store({__MODULE__, :app_dir_spec, spec}, fn ->
      case resolve_dir_spec(spec) do
        nil -> {:skip, nil}
        dir -> {:store, dir}
      end
    end)
  end

  defp resolve_dir_spec_cached(other), do: resolve_dir_spec(other)

  defp env_compile_opts_snapshot do
    Coordinator.fetch_or_store({__MODULE__, :env_compile_opts}, fn ->
      snap = %{
        mojo_path: blank_to_nil(System.get_env("DFM_MOJO_PATH")),
        cache_dir: blank_to_nil(System.get_env("DFM_CACHE_DIR")),
        precompiled_dir: blank_to_nil(System.get_env("DFM_PRECOMPILED_DIR")),
        target_accelerator: blank_to_nil(System.get_env("DFM_TARGET_ACCELERATOR")),
        allow_native_precompiled: truthy?(System.get_env("DFM_ALLOW_NATIVE_PRECOMPILED"))
      }

      {:store, snap}
    end)
  end

  defp blank_to_nil(val) when is_binary(val) do
    trimmed = String.trim(val)
    if trimmed == "", do: nil, else: trimmed
  end

  defp blank_to_nil(_), do: nil

  defp truthy?(true), do: true
  defp truthy?(1), do: true

  defp truthy?(val) when is_binary(val),
    do: String.downcase(String.trim(val)) in ["1", "true", "yes"]

  defp truthy?(_), do: false

  @spec find_mojo(keyword()) :: {:ok, String.t()} | {:error, String.t()}
  def find_mojo(opts \\ []) do
    case config_value(opts, :mojo_path, "DFM_MOJO_PATH") do
      :disabled ->
        {:error, "mojo toolchain disabled via :mojo_path"}

      explicit when is_binary(explicit) ->
        if executable_file?(explicit) do
          {:ok, explicit}
        else
          {:error, "configured mojo path does not exist or is not executable: #{explicit}"}
        end

      _ ->
        path_env = System.get_env("PATH") || ""

        Coordinator.fetch_or_store({__MODULE__, :auto_mojo_path, path_env}, fn ->
          candidates =
            [
              System.find_executable("mojo"),
              Path.expand("~/.local/bin/mojo"),
              Path.expand("~/.local/share/mojo-venv/bin/mojo")
            ]
            |> Enum.reject(&is_nil/1)

          case Enum.find(candidates, &executable_file?/1) do
            nil ->
              {:store,
               {:error,
                "mojo executable not found; install mojo (>= 1.3.0) or set :dark_flame_master, :mojo_path"}}

            path ->
              {:store, {:ok, path}}
          end
        end)
    end
  end

  @doc false
  def executable_file?(path) when is_binary(path) do
    case File.stat(path) do
      {:ok, %File.Stat{type: :regular, mode: mode}} -> band(mode, 0o111) != 0
      _ -> false
    end
  end

  @spec mojo_version(keyword()) :: {:ok, String.t()} | {:error, String.t()}
  def mojo_version(opts \\ []) do
    with {:ok, mojo} <- find_mojo(opts) do
      Coordinator.fetch_or_store({__MODULE__, :mojo_version, mojo}, fn ->
        {out, status} = System.cmd(mojo, ["--version"], stderr_to_stdout: true)

        if status == 0 do
          lines = String.split(out, "\n", trim: true)

          version =
            lines
            |> Enum.reverse()
            |> Enum.map(&String.trim/1)
            |> Enum.find(&Regex.match?(~r/^mojo\s+\d+\.\d+/i, &1))

          case version do
            v when is_binary(v) and v != "" ->
              {:store, {:ok, v}}

            _ ->
              {:skip, {:error, "unexpected mojo --version output: #{inspect(String.trim(out))}"}}
          end
        else
          {:skip, {:error, "failed to query mojo version: #{out}"}}
        end
      end)
    end
  end

  @spec mojo_semver(keyword()) :: {:ok, {non_neg_integer(), non_neg_integer()}} | :error
  def mojo_semver(opts \\ []) do
    case mojo_version(opts) do
      {:ok, ver} ->
        parse_semver(ver)

      {:error, _} ->
        case precompiled_manifest(opts) do
          %{mojo_semver: {maj, min}} when is_integer(maj) and is_integer(min) ->
            {:ok, {maj, min}}

          _ ->
            :error
        end
    end
  end

  @doc false
  @spec parse_semver(String.t()) :: {:ok, {non_neg_integer(), non_neg_integer()}} | :error
  def parse_semver(ver) when is_binary(ver) do
    case Regex.run(~r/^\s*(?:mojo\s+)?(\d+)\.(\d+)/i, ver) do
      [_, maj, min] -> {:ok, {String.to_integer(maj), String.to_integer(min)}}
      _ -> :error
    end
  end

  @spec validate_mojo_version(String.t(), String.t() | nil) :: :ok | {:error, String.t()}
  def validate_mojo_version(version, mojo_path \\ nil) when is_binary(version) do
    case parse_semver(version) do
      {:ok, {maj, min}}
      when maj >= 1 and maj < @legacy_calver_min_major and {maj, min} >= @min_mojo_semver ->
        :ok

      _ ->
        at = if is_binary(mojo_path), do: " at #{mojo_path}", else: ""

        {:error,
         "unsupported Mojo version #{inspect(version)}#{at}; DarkFlameMaster requires Mojo >= 1.3.0 " <>
           "and MAX >= 26.8.0 (Python 3.10-3.14; macOS default /usr/bin/python3 is 3.9 and falls back to legacy Mojo 25.x). " <>
           ~s(Reinstall with Python 3.12: `pip install "mojo>=1.3.0" "max>=26.8.0"`)}
    end
  end

  @spec host_os_arch_abi() :: String.t()
  def host_os_arch_abi do
    case fetch_host_os_arch_abi() do
      {:ok, abi} ->
        abi

      {:error, :nif_not_loaded} ->
        raise RuntimeError, "NIF not loaded; cannot determine Linux libc ABI"
    end
  end

  @doc false
  def fetch_host_os_arch_abi(opts \\ []) when is_list(opts) do
    if Keyword.has_key?(opts, :os_type) or Keyword.has_key?(opts, :libc_abi) do
      compute_host_os_arch_abi(opts)
    else
      case Coordinator.fetch_or_store({__MODULE__, :host_os_arch_abi}, fn ->
             case compute_host_os_arch_abi([]) do
               {:ok, abi} -> {:store, abi}
               {:error, _} = err -> {:skip, err}
             end
           end) do
        abi when is_binary(abi) -> {:ok, abi}
        {:error, _} = err -> err
      end
    end
  end

  defp compute_host_os_arch_abi(opts) do
    os_type = Keyword.get(opts, :os_type, :os.type())

    os =
      case os_type do
        {:unix, :darwin} -> "darwin"
        {:unix, :linux} -> "linux"
        {:unix, other} -> Atom.to_string(other)
        {family, _} -> Atom.to_string(family)
      end

    arch =
      case host_arch_atom() do
        :aarch64 -> "aarch64"
        :x86_64 -> "x86_64"
        :riscv64 -> "riscv64"
        {:other, raw} -> raw
      end

    abi_res =
      case os_type do
        {:unix, :darwin} ->
          case darwin_major_version() do
            {:ok, major} -> {:ok, "macos#{major}"}
            :error -> {:ok, "macos"}
          end

        {:unix, :linux} ->
          libc_fun = Keyword.get(opts, :libc_abi, &NIF.libc_abi/0)
          safe_libc_abi_with(libc_fun)

        _ ->
          {:ok, "unknown"}
      end

    case abi_res do
      {:ok, abi} -> {:ok, "#{os}-#{arch}-#{abi}"}
      {:error, _} = err -> err
    end
  end

  @doc false
  def safe_libc_abi_with(fun) when is_function(fun, 0) do
    case fun.() do
      abi when is_binary(abi) and abi != "" -> {:ok, abi}
      _ -> {:error, :nif_not_loaded}
    end
  rescue
    e ->
      case e do
        %UndefinedFunctionError{} -> {:error, :nif_not_loaded}
        %ErlangError{original: :nif_not_loaded} -> {:error, :nif_not_loaded}
        _ -> reraise e, __STACKTRACE__
      end
  end

  defp host_os_atom do
    case :os.type() do
      {:unix, :darwin} -> :darwin
      {:unix, :linux} -> :linux
      _ -> :other
    end
  end

  @doc false
  def host_arch_atom do
    sys_arch = :erlang.system_info(:system_architecture) |> List.to_string()

    cond do
      String.contains?(sys_arch, "aarch64") or String.contains?(sys_arch, "arm64") ->
        :aarch64

      String.contains?(sys_arch, "x86_64") or String.contains?(sys_arch, "amd64") ->
        :x86_64

      String.contains?(sys_arch, "riscv64") ->
        :riscv64

      true ->
        {:other, sys_arch |> String.split("-") |> hd() |> sanitize_path_segment()}
    end
  end

  @spec default_aot_target_cpu() :: String.t() | nil
  def default_aot_target_cpu do
    case {:os.type(), host_arch_atom()} do
      {_, :x86_64} -> "x86-64-v2"
      {{:unix, :darwin}, :aarch64} -> "apple-m1"
      {{:unix, :linux}, :aarch64} -> "generic"
      {{:unix, :linux}, :riscv64} -> "generic-rv64"
      _ -> nil
    end
  end

  @doc false
  @spec default_aot_target_cpu(String.t() | nil) :: String.t() | nil
  def default_aot_target_cpu(nil), do: default_aot_target_cpu()

  def default_aot_target_cpu(triple) when is_binary(triple) do
    case {target_triple_os(triple), target_triple_arch(triple)} do
      {_, :riscv64} -> "generic-rv64"
      {_, :x86_64} -> "x86-64-v2"
      {:darwin, :aarch64} -> "apple-m1"
      {:linux, :aarch64} -> "generic"
      _ -> nil
    end
  end

  @spec abi_compatible?(String.t(), String.t()) :: boolean()
  def abi_compatible?(built_abi, host_abi) when is_binary(built_abi) and is_binary(host_abi) do
    with {:ok, {os1, arch1, fam1, ver1}} <- parse_os_arch_abi(built_abi),
         {:ok, {os2, arch2, fam2, ver2}} <- parse_os_arch_abi(host_abi) do
      cond do
        os1 != os2 or arch1 != arch2 or fam1 != fam2 ->
          false

        fam1 in [:gnu, :macos] and not is_nil(ver1) and not is_nil(ver2) ->
          ver1 <= ver2

        fam1 in [:gnu, :macos] ->
          ver1 == ver2

        true ->
          true
      end
    else
      _ -> false
    end
  end

  def abi_compatible?(_, _), do: false

  defp parse_os_arch_abi(abi_str) when is_binary(abi_str) do
    case String.split(abi_str, "-", parts: 3) do
      [os, arch, abi] ->
        {:ok, {fam, ver}} = parse_abi_tag(abi)
        {:ok, {os, arch, fam, ver}}

      _ ->
        :error
    end
  end

  defp parse_os_arch_abi(_), do: :error

  defp parse_abi_tag("musl"), do: {:ok, {:musl, nil}}
  defp parse_abi_tag("gnu"), do: {:ok, {:gnu, nil}}
  defp parse_abi_tag("macos"), do: {:ok, {:macos, nil}}

  defp parse_abi_tag(abi) do
    cond do
      match = Regex.run(~r/\Agnu(\d+)\.(\d+)\z/, abi) ->
        [_, maj, min] = match
        {:ok, {:gnu, {String.to_integer(maj), String.to_integer(min)}}}

      match = Regex.run(~r/\Amacos(\d+)\z/, abi) ->
        [_, maj] = match
        {:ok, {:macos, {String.to_integer(maj), 0}}}

      true ->
        {:ok, {abi, nil}}
    end
  end

  defp same_abi_family?(abi1, abi2) when is_binary(abi1) and is_binary(abi2) do
    with {:ok, {os1, arch1, fam1, _}} <- parse_os_arch_abi(abi1),
         {:ok, {os2, arch2, fam2, _}} <- parse_os_arch_abi(abi2) do
      os1 == os2 and arch1 == arch2 and fam1 == fam2
    else
      _ -> false
    end
  end

  defp same_abi_family?(_, _), do: false

  defp aggregate_compatible_os_arch_abi!([first | _] = abis) when is_binary(first) do
    parsed =
      Enum.map(abis, fn abi ->
        case parse_os_arch_abi(abi) do
          {:ok, tuple} ->
            tuple

          :error ->
            raise ArgumentError, "invalid manifest os_arch_abi #{inspect(abi)}"
        end
      end)

    {os0, arch0, fam0, _} = hd(parsed)

    unless Enum.all?(parsed, fn {os, arch, fam, _} ->
             os == os0 and arch == arch0 and fam == fam0
           end) do
      raise ArgumentError,
            "cannot mix incompatible target ABIs in one AOT manifest: #{inspect(Enum.uniq(abis))}"
    end

    vers = Enum.flat_map(parsed, fn {_, _, _, ver} -> if is_nil(ver), do: [], else: [ver] end)

    case {fam0, vers} do
      {:gnu, [_ | _]} ->
        {maj, min} = Enum.max(vers)
        "#{os0}-#{arch0}-gnu#{maj}.#{min}"

      {:gnu, []} ->
        "#{os0}-#{arch0}-gnu"

      {:macos, [_ | _]} ->
        {maj, _} = Enum.max(vers)
        "#{os0}-#{arch0}-macos#{maj}"

      {:macos, []} ->
        "#{os0}-#{arch0}-macos"

      {:musl, _} ->
        "#{os0}-#{arch0}-musl"

      {other, _} ->
        "#{os0}-#{arch0}-#{other}"
    end
  end

  defp any_runtime_lib_file?(dir) when is_binary(dir) do
    case File.ls(dir) do
      {:ok, entries} ->
        Enum.any?(entries, fn name ->
          Enum.any?(@runtime_lib_load_order, fn stem ->
            String.starts_with?(name, stem <> ".")
          end)
        end)

      _ ->
        false
    end
  end

  defp darwin_major_version do
    case System.cmd("sw_vers", ["-productVersion"]) do
      {ver, 0} ->
        case ver |> String.trim() |> String.split(".") |> hd() |> Integer.parse() do
          {major, _} when major > 0 -> {:ok, major}
          _ -> :error
        end

      _ ->
        :error
    end
  rescue
    ErlangError -> :error
  end

  @spec precompiled_dir(keyword()) :: String.t() | nil
  def precompiled_dir(opts \\ []) do
    opts
    |> config_value(:precompiled_dir, "DFM_PRECOMPILED_DIR")
    |> resolve_dir_spec()
  end

  defp resolve_dir_spec(nil), do: nil
  defp resolve_dir_spec(""), do: nil
  defp resolve_dir_spec(path) when is_binary(path), do: Path.expand(path)

  defp resolve_dir_spec({app, rel}) when is_atom(app) and is_binary(rel) do
    try do
      Application.app_dir(app, rel)
    rescue
      ArgumentError -> nil
    end
  end

  defp resolve_dir_spec(_), do: nil

  @spec source_key(:cpu | :gpu, String.t()) :: String.t()
  def source_key(device, source) when device in [:cpu, :gpu] and is_binary(source) do
    :crypto.hash(:sha256, [Atom.to_string(device), "|", source])
    |> Base.encode16(case: :lower)
    |> binary_part(0, 24)
  end

  @spec read_manifest(String.t()) :: map() | nil
  def read_manifest(dir) when is_binary(dir) do
    path = Path.join(dir, @manifest_filename)

    case File.stat(path, time: :posix) do
      {:ok, %File.Stat{type: :regular, size: size, mtime: mtime, inode: inode}} ->
        Coordinator.cache_fetch_or_store({:manifest_cache, path, inode, size, mtime}, fn ->
          case File.read(path) do
            {:ok, bin} ->
              case decode_manifest(bin) do
                nil -> {:skip, nil}
                manifest -> {:store, manifest}
              end

            {:error, _} ->
              {:skip, nil}
          end
        end)

      _ ->
        nil
    end
  end

  defp decode_manifest(bin) do
    # Ensure CPU feature atoms defined in Hardware submodules are loaded into the
    # BEAM atom table before decoding manifest.etf with [:safe] on a cold release boot.
    _ = Hardware.ensure_feature_atoms_loaded()

    try do
      case :erlang.binary_to_term(bin, [:safe]) do
        %{version: v, entries: entries} = manifest
        when is_integer(v) and not is_struct(manifest) and is_map(entries) and
               not is_struct(entries) ->
          manifest

        _ ->
          nil
      end
    rescue
      ArgumentError -> nil
    end
  end

  defp read_manifest_disk(path) do
    case File.read(path) do
      {:ok, bin} -> decode_manifest(bin)
      {:error, _} -> nil
    end
  end

  @doc false
  @spec write_manifest_batch!(String.t(), [map()]) :: :ok
  def write_manifest_batch!(_dir, []), do: :ok

  def write_manifest_batch!(dir, entries) when is_binary(dir) and is_list(entries) do
    File.mkdir_p!(dir)
    manifest_file = Path.join(dir, @manifest_filename)

    run = fn ->
      sorted_entries = Enum.sort_by(entries, & &1.key)

      entry_abis =
        Enum.map(sorted_entries, fn e ->
          Map.get_lazy(e.meta, :os_arch_abi, &host_os_arch_abi/0)
        end)

      incoming_os_arch_abi = aggregate_compatible_os_arch_abi!(entry_abis)
      incoming_cross? = not same_abi_family?(incoming_os_arch_abi, host_os_arch_abi())

      incoming_float_abis =
        sorted_entries
        |> Enum.map(fn entry ->
          case entry_riscv_float_abi_checked(entry.meta, incoming_os_arch_abi) do
            {:ok, abi} ->
              abi

            {:error, reason} ->
              raise ArgumentError,
                    "invalid RISC-V float ABI metadata for kernel #{entry.key} in #{dir}: #{reason}"
          end
        end)
        |> Enum.uniq()

      if length(incoming_float_abis) > 1 do
        raise ArgumentError,
              "cannot mix incompatible RISC-V float ABIs in one AOT manifest: #{inspect(incoming_float_abis)}"
      end

      incoming_float_abi = hd(incoming_float_abis)

      check_duplicate_batch_keys!(sorted_entries, dir, incoming_os_arch_abi)

      if incoming_cross? and any_runtime_lib_file?(dir) do
        raise ArgumentError,
              "cross-AOT output directory #{dir} contains unexpected host Mojo runtime libraries; " <>
                "re-run with `mix dfm.compile --clean` or use a dedicated output directory"
      end

      incoming_meta = %{
        os_arch_abi: incoming_os_arch_abi,
        float_abi: incoming_float_abi,
        cross?: incoming_cross?,
        runtime_sha256: Enum.find_value(sorted_entries, &Map.get(&1.meta, :runtime_sha256)),
        standalone_only:
          Enum.all?(sorted_entries, fn e ->
            e.device == :cpu and Map.get(e.meta, :standalone, false) == true
          end)
      }

      existing = read_manifest_disk(manifest_file)

      base =
        case classify_existing_manifest_for_merge(existing, incoming_meta, dir) do
          :merge ->
            check_existing_key_conflicts!(
              existing,
              sorted_entries,
              dir,
              incoming_float_abi
            )

            merged_abi =
              aggregate_compatible_os_arch_abi!([existing.os_arch_abi | entry_abis])

            Map.put(existing, :os_arch_abi, merged_abi)

          :reset ->
            base_manifest(incoming_os_arch_abi)

          {:conflict, reason} ->
            raise ArgumentError, reason
        end

      updated = Enum.reduce(sorted_entries, base, &merge_manifest_entry/2)

      updated =
        if not incoming_cross? and Map.get(updated, :runtime_required, false) == false do
          case runtime_dir_sha256(dir) do
            {:ok, sha256} ->
              updated
              |> Map.put(:runtime_required, true)
              |> Map.put(:runtime_sha256, sha256)
              |> Map.put(:runtime_sha8, binary_part(sha256, 0, 8))

            _ ->
              updated
          end
        else
          updated
        end

      tmp = Path.join(dir, ".#{@manifest_filename}.#{random_hex(16)}.tmp")

      try do
        write_and_sync!(tmp, :erlang.term_to_binary(updated))
        File.rename!(tmp, manifest_file)
      rescue
        e ->
          File.rm(tmp)
          reraise e, __STACKTRACE__
      end

      Coordinator.clear_cache_tag(:manifest_cache)
      Coordinator.clear_cache_tag(:precompiled_manifest_valid)
      :ok
    end

    Coordinator.serialized({:manifest_write, manifest_file}, run)
  end

  defp classify_existing_manifest_for_merge(nil, _meta, _dir), do: :reset

  defp classify_existing_manifest_for_merge(existing, meta, dir) when is_map(existing) do
    if valid_current_manifest_structure?(existing) do
      expected_abi = Map.get_lazy(meta, :os_arch_abi, &host_os_arch_abi/0)
      expected_float_abi = Map.get(meta, :float_abi)
      expected_rt = Map.get(meta, :runtime_sha256)
      incoming_cross? = Map.get(meta, :cross?, false)
      existing_abi = Map.get(existing, :os_arch_abi)
      existing_rt_req? = Map.get(existing, :runtime_required, true)
      existing_rt = Map.get(existing, :runtime_sha256)

      existing_float_abi_res =
        existing
        |> Map.get(:target_meta, %{})
        |> Map.values()
        |> Enum.reduce_while({:ok, []}, fn entry_meta, {:ok, acc} ->
          case entry_riscv_float_abi_checked(entry_meta, existing_abi) do
            {:ok, nil} -> {:cont, {:ok, acc}}
            {:ok, abi} -> {:cont, {:ok, [abi | acc]}}
            {:error, reason} -> {:halt, {:error, reason}}
          end
        end)

      existing_float_abis =
        case existing_float_abi_res do
          {:ok, abis} -> Enum.uniq(abis)
          {:error, _} -> :invalid
        end

      cond do
        not is_binary(expected_abi) or not is_binary(existing_abi) ->
          :reset

        existing_float_abis == :invalid ->
          {:conflict,
           "existing AOT manifest in #{dir} has inconsistent RISC-V float ABI metadata; " <>
             "re-run with `clean: true` or use a dedicated output directory"}

        not same_abi_family?(existing_abi, expected_abi) ->
          {:conflict,
           "cannot mix incompatible target platforms in existing AOT output directory #{dir} " <>
             "(existing: #{existing_abi}, incoming: #{expected_abi}); " <>
             "re-run with `clean: true` or use a dedicated output directory"}

        not is_nil(expected_float_abi) and existing_float_abis != [] and
            existing_float_abis != [expected_float_abi] ->
          {:conflict,
           "cannot mix incompatible RISC-V float ABIs in existing AOT output directory #{dir} " <>
             "(existing: #{inspect(existing_float_abis)}, incoming: #{inspect(expected_float_abi)}); " <>
             "re-run with `clean: true` or use a dedicated output directory"}

        incoming_cross? and existing_rt_req? ->
          {:conflict,
           "cross-AOT output directory #{dir} contains a runtime-dependent manifest; " <>
             "re-run with `clean: true` or use a dedicated output directory"}

        existing_rt_req? and is_binary(expected_rt) and existing_rt == expected_rt ->
          :merge

        existing_rt_req? and is_nil(expected_rt) and
            runtime_dir_sha256(dir) == {:ok, existing_rt} ->
          :merge

        existing_rt_req? ->
          :reset

        true ->
          :merge
      end
    else
      :reset
    end
  end

  defp valid_current_manifest_structure?(existing) when is_map(existing) do
    if plain_map?(existing) and
         Map.get(existing, :version) == 2 and
         Map.get(existing, :cache_schema) == @cache_schema and
         Map.get(existing, :nif_abi) == @nif_abi do
      entries = Map.get(existing, :entries)
      target_meta = Map.get(existing, :target_meta, %{})
      existing_rt_req? = Map.get(existing, :runtime_required, true)
      existing_rt = Map.get(existing, :runtime_sha256)
      existing_rt8 = Map.get(existing, :runtime_sha8)

      entries_valid? =
        plain_map?(entries) and
          Enum.all?(entries, fn {k, v} ->
            is_binary(k) and valid_entry_filename?(v)
          end)

      target_meta_valid? =
        entries_valid? and plain_map?(target_meta) and
          Enum.all?(target_meta, fn {k, v} ->
            is_binary(k) and valid_manifest_entry_target_meta?(v)
          end) and
          Enum.all?(Map.keys(entries), fn k ->
            case Map.get(target_meta, k) do
              entry_meta when is_map(entry_meta) and not is_struct(entry_meta) ->
                existing_rt_req? != false or
                  (Map.get(entry_meta, :device) == :cpu and
                     Map.get(entry_meta, :standalone) == true)

              _ ->
                false
            end
          end)

      rt_valid? =
        case existing_rt_req? do
          true ->
            is_binary(existing_rt) and byte_size(existing_rt) == 64 and
              is_binary(existing_rt8) and byte_size(existing_rt8) == 8 and
              binary_part(existing_rt, 0, 8) == existing_rt8

          false ->
            is_nil(existing_rt) and is_nil(existing_rt8)

          _ ->
            false
        end

      is_boolean(existing_rt_req?) and
        is_boolean(Map.get(existing, :native_host_cpu, false)) and
        is_boolean(Map.get(existing, :apple_metal4_mma, false)) and
        target_meta_valid? and
        rt_valid?
    else
      false
    end
  end

  defp entry_riscv_float_abi(entry_meta, os_arch_abi) do
    case entry_riscv_float_abi_checked(entry_meta, os_arch_abi) do
      {:ok, abi} -> abi
      {:error, _} -> :invalid
    end
  end

  defp entry_riscv_float_abi_checked(entry_meta, os_arch_abi) when is_map(entry_meta) do
    raw_flags = Map.get(entry_meta, :target_flags, [])
    eff = Map.get(entry_meta, :effective_target, "")

    cond do
      not proper_list?(raw_flags) or not Enum.all?(raw_flags, &is_binary/1) ->
        {:error, "invalid target_flags metadata"}

      not is_nil(eff) and not is_binary(eff) ->
        {:error, "invalid effective_target metadata"}

      true ->
        flags = raw_flags

        is_rv64? =
          case parse_os_arch_abi(os_arch_abi) do
            {:ok, {_, "riscv64", _, _}} ->
              true

            _ ->
              flag_triples =
                case extract_flag_values_strict(flags, "--target-triple") do
                  {:ok, vals} -> vals
                  {:error, _} -> []
                end

              eff_triples =
                case Hardware.extract_effective_target_flag_values_strict(eff, "--target-triple") do
                  {:ok, vals} -> vals
                  {:error, _} -> []
                end

              Enum.any?(flag_triples ++ eff_triples, &(target_triple_arch(&1) == :riscv64))
          end

        with {:ok, flag_abis} <- extract_flag_values_strict(flags, "--target-abi"),
             {:ok, eff_abis} <-
               Hardware.extract_effective_target_flag_values_strict(eff, "--target-abi") do
          all_abis = flag_abis ++ eff_abis

          bad_rv64_abi =
            if is_rv64? do
              Enum.find(all_abis, &(not Map.has_key?(Elf.riscv64_float_abi_flags(), &1)))
            else
              nil
            end

          case bad_rv64_abi do
            bad when is_binary(bad) ->
              {:error, "unsupported RISC-V --target-abi metadata #{inspect(bad)}"}

            nil ->
              uniq_flag_abis = Enum.uniq(flag_abis)
              uniq_eff_abis = Enum.uniq(eff_abis)

              cond do
                length(uniq_flag_abis) > 1 ->
                  {:error,
                   "conflicting --target-abi entries in target_flags (#{inspect(uniq_flag_abis)})"}

                length(uniq_eff_abis) > 1 ->
                  {:error,
                   "conflicting --target-abi entries in effective_target (#{inspect(uniq_eff_abis)})"}

                true ->
                  flag_abi = List.first(uniq_flag_abis)
                  eff_abi = List.first(uniq_eff_abis)

                  if is_binary(flag_abi) and is_binary(eff_abi) and flag_abi != eff_abi do
                    prefix = if is_rv64?, do: "inconsistent RISC-V ", else: "inconsistent "

                    {:error,
                     "#{prefix}--target-abi metadata (target_flags=#{inspect(flag_abi)} vs effective_target=#{inspect(eff_abi)})"}
                  else
                    {:ok, if(is_rv64?, do: flag_abi || eff_abi || "lp64d", else: nil)}
                  end
              end
          end
        end
    end
  end

  defp entry_riscv_float_abi_checked(_, _), do: {:ok, nil}

  defp validate_effective_target_metadata_checked(eff, flags, manifest_os_arch_abi, native_cpu?)
       when is_binary(eff) and is_list(flags) and is_boolean(native_cpu?) do
    with {:ok, eff_triples} <-
           Hardware.extract_effective_target_flag_values_strict(eff, "--target-triple"),
         {:ok, flag_triples} <- extract_flag_values_strict(flags, "--target-triple"),
         :ok <- validate_triple_consistency(eff_triples, flag_triples),
         {:ok, eff_cpus} <-
           Hardware.extract_effective_target_flag_values_strict(eff, "--target-cpu"),
         {:ok, flag_cpus} <- extract_flag_values_strict(flags, "--target-cpu"),
         :ok <- validate_cpu_consistency(eff_cpus, flag_cpus, native_cpu?),
         {:ok, eff_feats} <-
           Hardware.extract_effective_target_flag_values_strict(eff, "--target-features"),
         {:ok, flag_feats} <- extract_flag_values_strict(flags, "--target-features"),
         resolved_arch =
           resolve_manifest_entry_arch(eff_triples, flag_triples, manifest_os_arch_abi),
         :ok <- validate_features_consistency(eff_feats, flag_feats, resolved_arch) do
      :ok
    end
  end

  defp validate_cpu_consistency(eff_cpus, flag_cpus, native_cpu?)
       when is_list(eff_cpus) and is_list(flag_cpus) and is_boolean(native_cpu?) do
    uniq_eff = Enum.uniq(eff_cpus)
    uniq_flags = Enum.uniq(flag_cpus)
    native_val = Enum.find(uniq_flags ++ uniq_eff, &(String.downcase(&1) == "native"))

    cond do
      length(uniq_flags) > 1 ->
        {:error, "conflicting --target-cpu entries in target_flags (#{inspect(uniq_flags)})"}

      length(uniq_eff) > 1 ->
        {:error, "conflicting --target-cpu entries in effective_target (#{inspect(uniq_eff)})"}

      uniq_flags != [] and uniq_eff != [] and hd(uniq_flags) != hd(uniq_eff) ->
        {:error,
         "inconsistent --target-cpu metadata (target_flags=#{inspect(hd(uniq_flags))} vs effective_target=#{inspect(hd(uniq_eff))})"}

      not native_cpu? and is_binary(native_val) ->
        {:error,
         "inconsistent native_host_cpu metadata (native_host_cpu=false with --target-cpu #{inspect(native_val)})"}

      true ->
        :ok
    end
  end

  defp resolve_manifest_entry_arch(eff_triples, flag_triples, manifest_os_arch_abi) do
    case eff_triples ++ flag_triples do
      [triple | _] ->
        case target_triple_arch(triple) do
          arch when arch in [:riscv64, :aarch64, :x86_64] -> arch
          _ -> nil
        end

      [] ->
        case parse_os_arch_abi(manifest_os_arch_abi) do
          {:ok, {_, "riscv64", _, _}} -> :riscv64
          {:ok, {_, "aarch64", _, _}} -> :aarch64
          {:ok, {_, "x86_64", _, _}} -> :x86_64
          _ -> nil
        end
    end
  end

  defp triple_platform_family(triple) when is_binary(triple) do
    low = String.downcase(String.trim(triple))
    segs = String.split(low, "-")

    valid_syntax? =
      length(segs) in 2..4 and
        Enum.all?(segs, fn s -> s != "" and Regex.match?(~r/\A[a-z0-9_.]+\z/, s) end)

    arch =
      case target_triple_arch(low) do
        :riscv64 -> "riscv64"
        :aarch64 -> "aarch64"
        :x86_64 -> "x86_64"
        _ -> nil
      end

    os = target_triple_os(low)

    if valid_syntax? and is_binary(arch) do
      case {os, tl(segs)} do
        {:linux, rest} ->
          linux_indices =
            rest
            |> Enum.with_index()
            |> Enum.filter(fn {s, _} -> s == "linux" end)
            |> Enum.map(&elem(&1, 1))

          case linux_indices do
            [idx] when idx <= 1 ->
              before_linux = Enum.take(rest, idx)
              after_linux = Enum.drop(rest, idx + 1)

              case parse_linux_triple_env(before_linux, after_linux) do
                {:ok, fam} -> {:ok, {"linux", arch, fam}}
                :error -> :error
              end

            _ ->
              :error
          end

        {:darwin, rest} ->
          darwin_indices =
            rest
            |> Enum.with_index()
            |> Enum.filter(fn {s, _} ->
              Regex.match?(~r/\A(?:darwin|macosx?)(?:\d+(?:\.\d+)*)?\z/, s)
            end)
            |> Enum.map(&elem(&1, 1))

          case darwin_indices do
            [idx] when idx <= 1 ->
              before_darwin = Enum.take(rest, idx)
              after_darwin = Enum.drop(rest, idx + 1)

              valid_vendor? =
                case before_darwin do
                  [] -> true
                  [vendor] -> valid_vendor_token?(vendor, false)
                end

              if valid_vendor? and after_darwin == [] do
                {:ok, {"darwin", arch, :macos}}
              else
                :error
              end

            _ ->
              :error
          end

        _ ->
          :error
      end
    else
      :error
    end
  end

  defp triple_platform_family(_), do: :error

  # LLVM 23 TripleName.def OS prefixes (plus legacy Windows aliases), Triple.h
  # ObjectFormatType suffixes, and TripleName.def environment names used to reject
  # misplaced OS, format, or environment tokens in vendor position while preserving
  # valid real vendors.
  @llvm_os_prefix_regex ~r/\A(?:darwin|dragonfly|freebsd|fuchsia|ios|kfreebsd|linux|lv2|macosx|macos|managarm|netbsd|openbsd|solaris|uefi|windows|win32|zos|haiku|rtems|aix|cuda|nvcl|amdhsa|ps4|ps5|elfiamcu|tvos|watchos|bridgeos|driverkit|xros|visionos|mesa3d|amdpal|hermit|hurd|wasip1|wasip2|wasip3|wasi|emscripten|shadermodel|liteos|serenity|vulkan|cheriotrtos|opencl|chipstar|firmware|qurt|h2|mingw32|cygwin|msys)/

  @llvm_format_suffix_regex ~r/(?:elf|coff|macho|wasm|xcoff|dxcontainer|goff|spirv)\z/

  @llvm_env_prefix_regex ~r/\A(?:eabihf|eabi|gnuabin32|gnuabi64|gnueabihft64|gnueabihf|gnueabit64|gnueabi|gnuf32|gnuf64|gnusf|gnux32|gnu_ilp32|code16|gnut64|gnu|android|muslabin32|muslabi64|musleabihf|musleabi|muslf32|muslsf|muslx32|muslwali|musl|msvc|itanium|cygnus|coreclr|simulator|macabi|pixel|vertex|geometry|hull|domain|compute|library|raygeneration|intersection|anyhit|closesthit|miss|callable|mesh|amplification|rootsignature|ohos|openhos|pauthtest|llvm|mlibc|mtia|uclibc|dietlibc)/

  @llvm_env_exact_regex ~r/\A(?:eabihf|eabi|gnuabin32|gnuabi64|gnueabihft64|gnueabihf|gnueabit64|gnueabi|gnuf32|gnuf64|gnusf|gnux32|gnu_ilp32|code16|gnut64|gnu|android|muslabin32|muslabi64|musleabihf|musleabi|muslf32|muslsf|muslx32|muslwali|musl|msvc|itanium|cygnus|coreclr|simulator|macabi|pixel|vertex|geometry|hull|domain|compute|library|raygeneration|intersection|anyhit|closesthit|miss|callable|mesh|amplification|rootsignature|ohos|openhos|pauthtest|llvm|mlibc|mtia|uclibc|dietlibc|shader|root|ampl)(?:\.?\d+(?:\.\d+)*)?\z/

  defp parse_linux_triple_env(before_linux, after_linux)
       when length(before_linux) <= 1 and length(after_linux) <= 1 do
    has_after_env? = after_linux != []

    before_env =
      case before_linux do
        [] -> nil
        [seg] -> linux_vendor_or_env_token(seg, has_after_env?)
      end

    after_env =
      case after_linux do
        [] ->
          nil

        [env_seg] ->
          cond do
            Regex.match?(~r/\Amusl(?:\.?\d+(?:\.\d+)*)?\z/, env_seg) -> :musl
            Regex.match?(~r/\Agnu(?:\.?\d+(?:\.\d+)*)?\z/, env_seg) -> :gnu
            true -> :unsupported
          end
      end

    cond do
      before_env == :unsupported or after_env == :unsupported ->
        :error

      not is_nil(before_env) and not is_nil(after_env) ->
        :error

      true ->
        {:ok, after_env || before_env || :gnu}
    end
  end

  defp parse_linux_triple_env(_, _), do: :error

  defp valid_vendor_token?(seg, has_explicit_env?) when is_binary(seg) do
    cond do
      Regex.match?(@llvm_os_prefix_regex, seg) ->
        false

      Regex.match?(@llvm_format_suffix_regex, seg) ->
        false

      has_explicit_env? ->
        not Regex.match?(@llvm_env_exact_regex, seg)

      true ->
        not Regex.match?(@llvm_env_prefix_regex, seg) and
          not Regex.match?(@llvm_env_exact_regex, seg)
    end
  end

  defp linux_vendor_or_env_token(seg, has_explicit_env? \\ false) do
    cond do
      not has_explicit_env? and Regex.match?(~r/\Amusl(?:\.?\d+(?:\.\d+)*)?\z/, seg) ->
        :musl

      not has_explicit_env? and Regex.match?(~r/\Agnu(?:\.?\d+(?:\.\d+)*)?\z/, seg) ->
        :gnu

      not valid_vendor_token?(seg, has_explicit_env?) ->
        :unsupported

      true ->
        nil
    end
  end

  defp triple_explicit_version(triple) when is_binary(triple) do
    segs = triple |> String.trim() |> String.downcase() |> String.split("-") |> Enum.drop(1)

    case target_triple_os(triple) do
      :darwin ->
        Enum.find_value(segs, fn seg ->
          cond do
            match = Regex.run(~r/\Adarwin(\d+(?:\.\d+)*)\z/, seg) ->
              [_, ver] = match
              darwin_version_to_canonical(ver)

            match = Regex.run(~r/\Amacosx?(\d+(?:\.\d+)*)\z/, seg) ->
              [_, ver] = match
              {:macos, normalize_apple_version_components(ver)}

            true ->
              nil
          end
        end)

      :linux ->
        case Enum.find_index(segs, &(&1 == "linux")) do
          nil ->
            nil

          idx ->
            before_linux = Enum.take(segs, idx)
            after_linux = Enum.drop(segs, idx + 1)

            env_seg =
              case {before_linux, after_linux} do
                {_, [seg]} ->
                  seg

                {[seg], []} ->
                  if linux_vendor_or_env_token(seg, false) in [:gnu, :musl], do: seg, else: nil

                _ ->
                  nil
              end

            if is_binary(env_seg) do
              case Regex.run(~r/\A(gnu|musl)\.?(\d+(?:\.\d+)*)\z/, env_seg) do
                [_, kind, ver] -> {String.to_atom(kind), normalize_version_components(ver)}
                _ -> nil
              end
            else
              nil
            end
        end

      _ ->
        nil
    end
  end

  # LLVM Triple::parseVersionFromName parses at most 3 components (major.minor.micro)
  # for Apple OS deployment versions and discards any 4th build component.
  defp normalize_apple_version_components(ver) when is_binary(ver) do
    ver
    |> String.split(".")
    |> Enum.take(3)
    |> Enum.map(&String.to_integer/1)
    |> strip_trailing_zero_components()
  end

  defp normalize_version_components(ver) when is_binary(ver) do
    ver
    |> String.split(".")
    |> Enum.map(&String.to_integer/1)
    |> strip_trailing_zero_components()
  end

  defp strip_trailing_zero_components(parts) do
    parts
    |> Enum.reverse()
    |> Enum.drop_while(&(&1 == 0))
    |> case do
      [] -> [0]
      rev -> Enum.reverse(rev)
    end
  end

  defp darwin_version_to_canonical(ver) when is_binary(ver) do
    case normalize_apple_version_components(ver) do
      [n | _] when n in 4..19 ->
        {:macos, normalize_apple_version_components("10.#{n - 4}")}

      [n | _] when n in 20..24 ->
        {:macos, [n - 9]}

      [n | _] when n in 25..26 ->
        {:macos, [n + 1]}

      [n | rest] when n >= 27 ->
        {:macos, [n | rest]}

      other ->
        {:darwin, other}
    end
  end

  defp triple_dedup_key(triple) do
    case triple_platform_family(triple) do
      {:ok, fam} -> {:family, fam, triple_explicit_version(triple)}
      :error -> {:raw, String.downcase(triple)}
    end
  end

  defp triple_versions_consistent?(v1, v2) do
    case {v1, v2} do
      {nil, _} -> true
      {_, nil} -> true
      {{kind, ver1}, {kind, ver2}} -> ver1 == ver2
      _ -> false
    end
  end

  defp validate_triple_consistency(eff_triples, flag_triples) do
    uniq_eff = Enum.uniq_by(eff_triples, &triple_dedup_key/1)
    uniq_flags = Enum.uniq_by(flag_triples, &triple_dedup_key/1)

    cond do
      length(uniq_eff) > 1 ->
        {:error, "conflicting --target-triple entries in effective_target (#{inspect(uniq_eff)})"}

      length(uniq_flags) > 1 ->
        {:error, "conflicting --target-triple entries in target_flags (#{inspect(uniq_flags)})"}

      uniq_eff != [] and uniq_flags != [] ->
        eff_t = hd(uniq_eff)
        flag_t = hd(uniq_flags)

        consistent? =
          case {triple_platform_family(eff_t), triple_platform_family(flag_t)} do
            {{:ok, fam}, {:ok, fam}} ->
              triple_versions_consistent?(
                triple_explicit_version(eff_t),
                triple_explicit_version(flag_t)
              )

            {:error, :error} ->
              String.downcase(eff_t) == String.downcase(flag_t)

            _ ->
              false
          end

        if consistent? do
          :ok
        else
          {:error,
           "inconsistent --target-triple metadata (target_flags=#{inspect(flag_t)} vs effective_target=#{inspect(eff_t)})"}
        end

      true ->
        :ok
    end
  end

  defp validate_manifest_os_arch_abi_triples(manifest_os_arch_abi, eff, flags)
       when is_binary(eff) and is_list(flags) do
    case parse_os_arch_abi(manifest_os_arch_abi) do
      {:ok, {m_os, m_arch, m_fam, _}} ->
        expected = {:ok, {m_os, m_arch, m_fam}}

        eff_check =
          case Hardware.extract_effective_target_flag_values_strict(eff, "--target-triple") do
            {:ok, [eff_triple | _]} ->
              if triple_platform_family(eff_triple) == expected do
                :ok
              else
                {:error,
                 "inconsistent --target-triple metadata (manifest os_arch_abi=#{inspect(manifest_os_arch_abi)} vs effective_target=#{inspect(eff_triple)})"}
              end

            _ ->
              :ok
          end

        with :ok <- eff_check do
          case extract_flag_values_strict(flags, "--target-triple") do
            {:ok, [flag_triple | _]} ->
              if triple_platform_family(flag_triple) == expected do
                :ok
              else
                {:error,
                 "inconsistent --target-triple metadata (manifest os_arch_abi=#{inspect(manifest_os_arch_abi)} vs target_flags=#{inspect(flag_triple)})"}
              end

            _ ->
              :ok
          end
        end

      :error ->
        :ok
    end
  end

  defp validate_manifest_os_arch_abi_triples(_, _, _), do: :ok

  defp validate_features_consistency(eff_feats, flag_feats, resolved_arch) do
    norm_eff =
      eff_feats
      |> Enum.map(&normalize_feature_list_tokens/1)
      |> Enum.uniq()

    norm_flags =
      flag_feats
      |> Enum.map(&normalize_feature_list_tokens/1)
      |> Enum.uniq()

    cond do
      length(norm_eff) > 1 ->
        {:error,
         "conflicting --target-features entries in effective_target (#{inspect(eff_feats)})"}

      length(norm_flags) > 1 ->
        {:error, "conflicting --target-features entries in target_flags (#{inspect(flag_feats)})"}

      flag_feats != [] ->
        flag_str = hd(flag_feats)
        eff_str = List.first(eff_feats)

        if Hardware.feature_lists_consistent?(resolved_arch, flag_str, eff_str) do
          :ok
        else
          {:error,
           "inconsistent --target-features metadata (target_flags=#{inspect(flag_str)} vs effective_target=#{inspect(eff_str)})"}
        end

      true ->
        :ok
    end
  end

  defp normalize_feature_list_tokens(val) when is_binary(val) do
    val |> String.split(",") |> Enum.map(&String.trim/1)
  end

  @non_target_value_flags MapSet.new([
                            "-I",
                            "-L",
                            "-D",
                            "-O",
                            "-j",
                            "-o",
                            "--output",
                            "-emit",
                            "--emit",
                            "-Xlinker",
                            "-rpath",
                            "--rpath",
                            "-isysroot",
                            "--sysroot",
                            "-include",
                            "-optimization-level",
                            "--optimization-level",
                            "-debug-level",
                            "--debug-level",
                            "-num-threads",
                            "--num-threads",
                            "-loop-unrolling-warn-threshold",
                            "--loop-unrolling-warn-threshold",
                            "-elaboration-error-limit",
                            "--elaboration-error-limit",
                            "-elaboration-error-verbose",
                            "--elaboration-error-verbose",
                            "-elaboration-max-depth",
                            "--elaboration-max-depth",
                            "-fp-mode",
                            "--fp-mode",
                            "-mlir-timing-display",
                            "--mlir-timing-display",
                            "-timing-file",
                            "--timing-file",
                            "-experimental-incr-parsing",
                            "--experimental-incr-parsing",
                            "-bitcode-libs",
                            "--bitcode-libs",
                            "-march",
                            "--march",
                            "-mcpu",
                            "--mcpu",
                            "-mtune",
                            "--mtune",
                            "-target-accelerator",
                            "--target-accelerator",
                            "-mcmodel",
                            "--mcmodel",
                            "-large-data-threshold",
                            "--large-data-threshold",
                            "-relocation-model",
                            "--relocation-model",
                            "-max-notes-per-diagnostic",
                            "--max-notes-per-diagnostic",
                            "-max-expr-nesting-depth",
                            "--max-expr-nesting-depth",
                            "-strip-file-prefix",
                            "-mojo-search-paths",
                            "-ignore-deprecated",
                            "--ignore-deprecated",
                            "-experimental-export-fixit",
                            "--experimental-export-fixit",
                            "-lld-path",
                            "--lld-path",
                            "-sanitize",
                            "--sanitize",
                            "-external-libasan",
                            "--external-libasan",
                            "-debug-info-language",
                            "--debug-info-language",
                            "-interpreter-libs",
                            "--interpreter-libs",
                            "-diagnostic-format",
                            "--diagnostic-format"
                          ])

  @target_value_flags MapSet.new([
                        "--target-triple",
                        "-target-triple",
                        "--target-cpu",
                        "-target-cpu",
                        "--target-features",
                        "-target-features",
                        "--target-abi",
                        "-target-abi",
                        "--target-accelerator",
                        "-target-accelerator"
                      ])

  defp target_flag_aliases("--target-" <> rest = flag), do: [flag, "-target-" <> rest]
  defp target_flag_aliases(flag), do: [flag]

  defp extract_flag_values_strict(flags, flag) when is_list(flags) and is_binary(flag) do
    flag_names = target_flag_aliases(flag)
    flag_eqs = Enum.map(flag_names, &(&1 <> "="))

    do_extract_flag_values_strict(
      flags,
      flag,
      flag_names,
      flag_eqs,
      flag == "--target-features",
      []
    )
  end

  defp extract_flag_values_strict(_, _), do: {:ok, []}

  defp do_extract_flag_values_strict([], _flag, _flag_names, _flag_eqs, _features?, acc),
    do: {:ok, Enum.reverse(acc)}

  defp do_extract_flag_values_strict(
         [item | rest],
         flag,
         flag_names,
         flag_eqs,
         features?,
         acc
       )
       when is_binary(item) do
    cond do
      item in flag_names ->
        case rest do
          [] ->
            {:error, "dangling #{flag} flag without value in target_flags"}

          [val | tail] ->
            if valid_target_flag_value?(val, features?) do
              do_extract_flag_values_strict(
                tail,
                flag,
                flag_names,
                flag_eqs,
                features?,
                [val | acc]
              )
            else
              {:error, "empty or malformed #{flag} value #{inspect(val)} in target_flags"}
            end
        end

      matched_eq = Enum.find(flag_eqs, &String.starts_with?(item, &1)) ->
        val =
          binary_part(item, byte_size(matched_eq), byte_size(item) - byte_size(matched_eq))

        if valid_target_flag_value?(val, features?) do
          do_extract_flag_values_strict(rest, flag, flag_names, flag_eqs, features?, [val | acc])
        else
          {:error, "empty or malformed #{flag} value in target_flags (#{inspect(item)})"}
        end

      MapSet.member?(@non_target_value_flags, item) or MapSet.member?(@target_value_flags, item) ->
        next_rest =
          case rest do
            [_arg | tail] -> tail
            [] -> []
          end

        do_extract_flag_values_strict(next_rest, flag, flag_names, flag_eqs, features?, acc)

      malformed_quoted_target_flag_token?(item) ->
        {:error, "malformed quoted flag token #{inspect(item)} in target_flags"}

      true ->
        do_extract_flag_values_strict(rest, flag, flag_names, flag_eqs, features?, acc)
    end
  end

  defp do_extract_flag_values_strict([_ | rest], flag, flag_names, flag_eqs, features?, acc) do
    do_extract_flag_values_strict(rest, flag, flag_names, flag_eqs, features?, acc)
  end

  defp malformed_quoted_target_flag_token?(item) when is_binary(item) do
    trimmed = String.trim(item)
    trimmed_left = String.trim_leading(item)
    unquoted = item |> String.replace(["\"", "'"], "") |> String.trim_leading()
    stripped = item |> String.replace(["\"", "'", "\\"], "") |> String.trim()

    cond do
      trimmed != item and
          (String.starts_with?(trimmed, "--target-") or String.starts_with?(trimmed, "-target-")) ->
        true

      String.contains?(item, ["\"", "'", "\\"]) and
          (String.starts_with?(stripped, "--target-") or
             String.starts_with?(stripped, "-target-")) ->
        true

      Regex.match?(~r/\A--?target-(?:triple|features|abi|cpu)[\s]/, item) ->
        true

      (String.starts_with?(trimmed_left, "\"") or String.starts_with?(trimmed_left, "'")) and
          (String.starts_with?(unquoted, "--target-") or String.starts_with?(unquoted, "-target-")) ->
        true

      true ->
        false
    end
  end

  defp valid_target_flag_value?(val, true) when is_binary(val) do
    not String.starts_with?(val, "--") and
      not String.starts_with?(val, "-target-") and
      Hardware.valid_feature_list_string?(val)
  end

  defp valid_target_flag_value?(val, false) when is_binary(val) do
    Hardware.valid_target_scalar_value?(val)
  end

  defp valid_target_flag_value?(_, _), do: false

  defp check_duplicate_batch_keys!(entries, dir, os_arch_abi) do
    Enum.reduce(entries, %{}, fn entry, seen ->
      case Map.fetch(seen, entry.key) do
        :error ->
          Map.put(seen, entry.key, entry)

        {:ok, prev} ->
          same? =
            prev.filename == entry.filename and
              Map.get(prev.meta, :target_flags, []) == Map.get(entry.meta, :target_flags, []) and
              Map.get(prev.meta, :effective_target) == Map.get(entry.meta, :effective_target) and
              entry_riscv_float_abi(prev.meta, os_arch_abi) ==
                entry_riscv_float_abi(entry.meta, os_arch_abi)

          unless same? do
            raise ArgumentError,
                  "conflicting AOT entries for kernel #{entry.key} in #{dir}: " <>
                    "target_flags #{inspect(Map.get(prev.meta, :target_flags, []))} vs #{inspect(Map.get(entry.meta, :target_flags, []))}"
          end

          seen
      end
    end)

    :ok
  end

  defp check_existing_key_conflicts!(existing, entries, dir, incoming_float_abi) do
    existing_entries = Map.get(existing, :entries, %{})
    existing_tmeta = Map.get(existing, :target_meta, %{})
    existing_abi = Map.get(existing, :os_arch_abi)

    Enum.each(entries, fn entry ->
      case Map.fetch(existing_entries, entry.key) do
        {:ok, prev_file} ->
          prev_meta = Map.get(existing_tmeta, entry.key, %{})
          prev_flags = Map.get(prev_meta, :target_flags, [])
          new_flags = Map.get(entry.meta, :target_flags, [])
          prev_eff = Map.get(prev_meta, :effective_target)
          new_eff = Map.get(entry.meta, :effective_target)
          prev_float_abi = entry_riscv_float_abi(prev_meta, existing_abi)

          same? =
            prev_file == entry.filename and
              prev_flags == new_flags and
              prev_eff == new_eff and
              prev_float_abi == incoming_float_abi

          unless same? do
            raise ArgumentError,
                  "conflicting incremental AOT entry for kernel #{entry.key} in #{dir}: " <>
                    "existing target_flags #{inspect(prev_flags)} vs incoming #{inspect(new_flags)}; " <>
                    "re-run with `clean: true` or use a dedicated output directory"
          end

        :error ->
          :ok
      end
    end)

    :ok
  end

  defp valid_entry_filename?(filename) do
    is_binary(filename) and filename != "" and filename not in [".", ".."] and
      Path.basename(filename) == filename and
      not String.contains?(filename, "\\") and
      not String.contains?(filename, <<0>>)
  end

  defp valid_manifest_entry_target_meta?(entry_meta) do
    case entry_meta do
      %{
        device: device,
        effective_target: eff,
        target_flags: flags,
        native_host_cpu: native_cpu?
      }
      when not is_struct(entry_meta) and device in [:cpu, :gpu] and is_binary(eff) and
             eff != "" and is_list(flags) and is_boolean(native_cpu?) ->
        flags_valid? = proper_list?(flags) and Enum.all?(flags, &is_binary/1)
        standalone_valid? = is_boolean(Map.get(entry_meta, :standalone, false))
        apple_m4_valid? = is_boolean(Map.get(entry_meta, :apple_metal4_mma, false))

        req_feats_valid? =
          case Map.fetch(entry_meta, :required_cpu_features) do
            {:ok, feats} ->
              proper_list?(feats) and Enum.all?(feats, &Hardware.valid_feature_atom?/1)

            :error ->
              true
          end

        req_constraints_valid? =
          case Map.fetch(entry_meta, :required_cpu_constraints) do
            {:ok, cs} ->
              proper_list?(cs) and Enum.all?(cs, &(is_binary(&1) and String.trim(&1) != ""))

            :error ->
              true
          end

        flags_valid? and standalone_valid? and apple_m4_valid? and req_feats_valid? and
          req_constraints_valid?

      _ ->
        false
    end
  end

  defp build_manifest_entry(device, source, lib_path, semver, apple_fallback_gpu?, meta) do
    %{
      key: source_key(device, source),
      filename: Path.basename(lib_path),
      device: device,
      semver: semver,
      apple_fallback_gpu: apple_fallback_gpu?,
      meta: meta
    }
  end

  defp base_manifest(os_arch_abi) do
    %{
      version: 2,
      cache_schema: @cache_schema,
      nif_abi: @nif_abi,
      os_arch_abi: os_arch_abi,
      mojo_semver: @min_mojo_semver,
      runtime_required: false,
      apple_fallback_gpu: false,
      apple_metal4_mma: false,
      entries: %{},
      target_meta: %{}
    }
  end

  defp merge_manifest_entry(entry, existing) do
    meta = entry.meta
    native_cpu? = Map.get(meta, :native_host_cpu, false)
    entry_standalone? = entry.device == :cpu and Map.get(meta, :standalone, false)
    runtime_required? = Map.get(existing, :runtime_required, false) or not entry_standalone?

    entry_abi = Map.get_lazy(meta, :os_arch_abi, &host_os_arch_abi/0)
    entry_flags = Map.get(meta, :target_flags, [])
    entry_eff = Map.get(meta, :effective_target)

    entry_fallback_arch =
      resolve_manifest_entry_arch(
        case Hardware.extract_effective_target_flag_values_strict(entry_eff, "--target-triple") do
          {:ok, vals} -> vals
          {:error, _} -> []
        end,
        case extract_flag_values_strict(entry_flags, "--target-triple") do
          {:ok, vals} -> vals
          {:error, _} -> []
        end,
        entry_abi
      )

    target_meta =
      existing
      |> Map.get(:target_meta, %{})
      |> Map.put(entry.key, %{
        device: entry.device,
        standalone: entry_standalone?,
        effective_target: entry_eff,
        target_flags: entry_flags,
        native_host_cpu: native_cpu?,
        apple_metal4_mma: Map.get(meta, :apple_metal4_mma, false),
        required_cpu_features:
          Map.get(meta, :required_cpu_features) ||
            Hardware.extract_required_cpu_features(entry_eff, entry_fallback_arch),
        required_cpu_constraints:
          Map.get(meta, :required_cpu_constraints) ||
            Hardware.extract_required_cpu_constraints(entry_eff, entry_fallback_arch)
      })

    merged_abi =
      case Map.get(existing, :os_arch_abi) do
        prev when is_binary(prev) -> aggregate_compatible_os_arch_abi!([prev, entry_abi])
        _ -> entry_abi
      end

    existing
    |> Map.put(:version, 2)
    |> Map.put(:cache_schema, @cache_schema)
    |> Map.put(:nif_abi, @nif_abi)
    |> Map.put(:os_arch_abi, merged_abi)
    |> Map.put(:native_host_cpu, Map.get(existing, :native_host_cpu, false) or native_cpu?)
    |> Map.put(:runtime_required, runtime_required?)
    |> maybe_put(:env_key, Map.get(meta, :env_key))
    |> maybe_put(:runtime_sha8, Map.get(meta, :runtime_sha8))
    |> maybe_put(:runtime_sha256, Map.get(meta, :runtime_sha256))
    |> Map.put(:mojo_semver, entry.semver)
    |> Map.put(:apple_fallback_gpu, entry.apple_fallback_gpu)
    |> Map.put(
      :apple_metal4_mma,
      Map.get(existing, :apple_metal4_mma, false) or Map.get(meta, :apple_metal4_mma, false)
    )
    |> Map.put(:entries, Map.put(existing.entries, entry.key, entry.filename))
    |> Map.put(:target_meta, target_meta)
  end

  defp maybe_put(map, _key, nil), do: map
  defp maybe_put(map, key, val), do: Map.put(map, key, val)

  defp precompiled_manifest(opts) do
    case precompiled_dir(opts) do
      nil -> nil
      dir -> read_manifest(dir)
    end
  end

  @doc false
  @spec has_precompiled_key?(:cpu | :gpu, String.t(), keyword()) :: boolean()
  def has_precompiled_key?(device, source, opts)
      when device in [:cpu, :gpu] and is_binary(source) do
    case precompiled_manifest(opts) do
      %{entries: entries} when is_map(entries) ->
        Map.has_key?(entries, source_key(device, source))

      _ ->
        false
    end
  end

  @doc false
  def lookup_precompiled(device, source, opts) do
    case precompiled_dir(opts) do
      nil ->
        :miss

      dir ->
        case read_manifest(dir) do
          %{entries: entries} = manifest ->
            key = source_key(device, source)

            case Map.get(entries, key) do
              filename when is_binary(filename) ->
                if not valid_entry_filename?(filename) do
                  {:error,
                   "precompiled manifest in #{dir} contains invalid entry filename #{inspect(filename)}"}
                else
                  with :ok <- validate_precompiled_manifest_cached(manifest, dir, opts),
                       :ok <- validate_precompiled_entry_target(manifest, key, device, opts, dir) do
                    lib_path = Path.join(dir, filename)
                    runtime_required? = Map.get(manifest, :runtime_required, true)

                    entry_standalone? =
                      device == :cpu and
                        entry_meta_field(Map.get(manifest, :target_meta), key, :standalone) ==
                          true

                    cond do
                      runtime_required? == false and not entry_standalone? ->
                        {:error,
                         "precompiled standalone manifest in #{dir} cannot serve non-standalone or non-CPU kernel #{key}"}

                      not (File.regular?(lib_path) and valid_shared_lib_binary?(lib_path)) ->
                        :miss

                      entry_standalone? ->
                        case check_standalone_shared_lib(lib_path, opts) do
                          :ok ->
                            {:ok,
                             %{
                               path: lib_path,
                               cached: true,
                               precompiled: true,
                               standalone: true,
                               hash: key,
                               env_key: Map.get(manifest, :env_key),
                               runtime_dir: dir,
                               source_path: nil
                             }}

                          :non_standalone ->
                            {:error,
                             "precompiled standalone kernel #{key} in #{dir} has unexpected non-system dynamic library dependencies"}

                          :nif_not_loaded ->
                            {:error,
                             "NIF not loaded; cannot verify precompiled standalone kernel #{key} in #{dir}"}
                        end

                      true ->
                        {:ok,
                         %{
                           path: lib_path,
                           cached: true,
                           precompiled: true,
                           standalone: false,
                           hash: key,
                           env_key: Map.get(manifest, :env_key),
                           runtime_dir: dir,
                           source_path: nil
                         }}
                    end
                  end
                end

              _ ->
                :miss
            end

          _ ->
            :miss
        end
    end
  end

  defp validate_precompiled_manifest_cached(manifest, dir, opts) do
    runtime_required? = Map.get(manifest, :runtime_required, true)

    res =
      if Keyword.has_key?(opts, :os_type) or Keyword.has_key?(opts, :libc_abi) do
        validate_precompiled_manifest(manifest, dir, opts)
      else
        stat_sig =
          case File.stat(Path.join(dir, @manifest_filename)) do
            {:ok, st} -> {st.inode, st.size, st.mtime}
            _ -> nil
          end

        content_sig =
          :erlang.phash2({Map.get(manifest, :entries), Map.get(manifest, :target_meta)})

        cache_key =
          {:precompiled_manifest_valid, dir, stat_sig, content_sig, Map.get(manifest, :version),
           Map.get(manifest, :cache_schema), Map.get(manifest, :nif_abi),
           Map.get(manifest, :os_arch_abi), runtime_required?, Map.get(manifest, :runtime_sha8),
           Map.get(manifest, :runtime_sha256)}

        Coordinator.cache_fetch_or_store(cache_key, fn ->
          case validate_precompiled_manifest(manifest, dir, opts) do
            :ok -> {:store, :ok}
            {:error, _} = err -> {:skip, err}
          end
        end)
      end

    if res == :ok and runtime_required? == false and runtime_dir_sha256(dir) != :miss do
      {:error,
       "precompiled standalone directory #{dir} contains unexpected Mojo runtime libraries; rebuild with `mix dfm.compile --clean`"}
    else
      res
    end
  end

  defp validate_precompiled_manifest(manifest, dir, opts) do
    case fetch_host_os_arch_abi(opts) do
      {:error, :nif_not_loaded} ->
        {:error,
         "NIF not loaded; cannot determine host libc ABI for precompiled manifest in #{dir}"}

      {:ok, host_abi} ->
        version = Map.get(manifest, :version)
        manifest_schema = Map.get(manifest, :cache_schema)
        manifest_abi = Map.get(manifest, :os_arch_abi)
        manifest_nif_abi = Map.get(manifest, :nif_abi)
        runtime_required? = Map.get(manifest, :runtime_required, true)
        manifest_rt_sha8 = Map.get(manifest, :runtime_sha8)
        manifest_rt_sha256 = Map.get(manifest, :runtime_sha256)

        cond do
          not plain_map?(manifest) ->
            {:error,
             "precompiled manifest in #{dir} is malformed; rebuild with `mix dfm.compile --clean`"}

          version != 2 ->
            {:error,
             "precompiled manifest in #{dir} uses unsupported version v#{inspect(version)} (expected v2); rebuild with `mix dfm.compile --clean`"}

          manifest_schema != @cache_schema ->
            {:error,
             "precompiled manifest in #{dir} uses cache schema v#{inspect(manifest_schema)}, expected v#{@cache_schema}; rebuild with `mix dfm.compile --clean`"}

          manifest_nif_abi != @nif_abi ->
            {:error,
             "precompiled manifest in #{dir} uses NIF ABI v#{inspect(manifest_nif_abi)}, expected v#{@nif_abi}; rebuild with `mix dfm.compile --clean`"}

          not is_binary(manifest_abi) or not abi_compatible?(manifest_abi, host_abi) ->
            {:error,
             "precompiled manifest in #{dir} targets #{inspect(manifest_abi)}, which is incompatible with host #{host_abi}"}

          not is_boolean(runtime_required?) ->
            {:error,
             "precompiled manifest in #{dir} has invalid runtime_required metadata; rebuild with `mix dfm.compile --clean`"}

          runtime_required? == false ->
            with :ok <-
                   validate_standalone_precompiled_manifest(
                     manifest,
                     dir,
                     manifest_rt_sha8,
                     manifest_rt_sha256
                   ) do
              validate_manifest_riscv_float_abi_coherence(manifest, dir)
            end

          not is_binary(manifest_rt_sha256) or byte_size(manifest_rt_sha256) != 64 or
            not is_binary(manifest_rt_sha8) or byte_size(manifest_rt_sha8) != 8 ->
            {:error,
             "precompiled manifest in #{dir} is missing runtime_sha256/runtime_sha8 metadata; rebuild with `mix dfm.compile --clean`"}

          true ->
            case runtime_dir_sha256(dir) do
              {:ok, ^manifest_rt_sha256} ->
                if binary_part(manifest_rt_sha256, 0, 8) == manifest_rt_sha8 do
                  validate_manifest_riscv_float_abi_coherence(manifest, dir)
                else
                  {:error,
                   "precompiled manifest in #{dir} has inconsistent runtime_sha8=#{manifest_rt_sha8} vs runtime_sha256=#{manifest_rt_sha256}; rebuild with `mix dfm.compile --clean`"}
                end

              {:ok, actual_sha256} ->
                {:error,
                 "precompiled directory #{dir} has staged Mojo runtime sha8=#{binary_part(actual_sha256, 0, 8)} (#{actual_sha256}), " <>
                   "which does not match manifest runtime_sha8=#{manifest_rt_sha8}; rebuild with `mix dfm.compile --clean`"}

              other ->
                {:error,
                 "precompiled directory #{dir} is missing required Mojo runtime libraries (#{inspect(other)}); rebuild with `mix dfm.compile --clean`"}
            end
        end
    end
  end

  defp validate_standalone_precompiled_manifest(
         manifest,
         dir,
         manifest_rt_sha8,
         manifest_rt_sha256
       ) do
    entries = Map.get(manifest, :entries, %{})
    target_meta = Map.get(manifest, :target_meta, %{})

    all_entries_standalone? =
      plain_map?(entries) and map_size(entries) > 0 and plain_map?(target_meta) and
        Enum.all?(Map.keys(entries), fn key ->
          meta = Map.get(target_meta, key)

          plain_map?(meta) and Map.get(meta, :device) == :cpu and
            Map.get(meta, :standalone) == true
        end)

    cond do
      not is_nil(manifest_rt_sha8) or not is_nil(manifest_rt_sha256) ->
        {:error,
         "precompiled standalone manifest in #{dir} has unexpected runtime_sha metadata; rebuild with `mix dfm.compile --clean`"}

      not all_entries_standalone? ->
        {:error,
         "precompiled standalone manifest in #{dir} contains non-standalone entries; rebuild with `mix dfm.compile --clean`"}

      runtime_dir_sha256(dir) != :miss ->
        {:error,
         "precompiled standalone directory #{dir} contains unexpected Mojo runtime libraries; rebuild with `mix dfm.compile --clean`"}

      true ->
        :ok
    end
  end

  @doc false
  def validate_precompiled_entries(manifest, dir, opts \\ [])
      when is_map(manifest) and is_binary(dir) and is_list(opts) do
    entries = Map.get(manifest, :entries)
    target_meta = Map.get(manifest, :target_meta, %{})
    runtime_required? = Map.get(manifest, :runtime_required, true)
    check_standalone? = Keyword.get(opts, :check_standalone?, true)

    cond do
      not plain_map?(manifest) ->
        {:error, "invalid manifest metadata"}

      not plain_map?(entries) ->
        {:error, "invalid entries metadata"}

      not plain_map?(target_meta) ->
        {:error, "invalid target_meta metadata"}

      not is_boolean(runtime_required?) ->
        {:error, "invalid runtime_required metadata"}

      not runtime_required? and map_size(entries) == 0 ->
        {:error, "standalone manifest has 0 entries"}

      true ->
        entries
        |> Enum.sort_by(&elem(&1, 0))
        |> Enum.reduce_while(:ok, fn {key, filename}, :ok ->
          meta = Map.get(target_meta, key)

          standalone_opt =
            if plain_map?(meta), do: Map.fetch(meta, :standalone), else: :error

          invalid_standalone? =
            match?({:ok, val} when not is_boolean(val), standalone_opt)

          entry_standalone? =
            plain_map?(meta) and Map.get(meta, :device) == :cpu and
              standalone_opt == {:ok, true}

          cond do
            not valid_entry_filename?(filename) ->
              {:halt, {:error, "invalid entry filename #{inspect(filename)} for #{inspect(key)}"}}

            invalid_standalone? ->
              {:halt, {:error, "invalid standalone metadata for #{inspect(key)}"}}

            not runtime_required? and not entry_standalone? ->
              {:halt,
               {:error,
                "standalone manifest entry #{inspect(key)} is missing standalone metadata"}}

            true ->
              lib_path = Path.join(dir, filename)

              cond do
                not File.regular?(lib_path) ->
                  {:halt, {:error, "missing precompiled kernel artifact #{filename}"}}

                not valid_shared_lib_binary?(lib_path) ->
                  {:halt, {:error, "invalid shared library artifact #{filename}"}}

                entry_standalone? and check_standalone? ->
                  case check_standalone_shared_lib(lib_path) do
                    :ok ->
                      {:cont, :ok}

                    :non_standalone ->
                      {:halt,
                       {:error,
                        "standalone kernel artifact #{filename} has unexpected non-system dynamic library dependencies"}}

                    :nif_not_loaded ->
                      {:halt,
                       {:error,
                        "NIF not loaded; cannot verify standalone kernel artifact #{filename}"}}
                  end

                true ->
                  {:cont, :ok}
              end
          end
        end)
    end
  end

  defp check_standalone_shared_lib(lib_path, opts \\ []) do
    checker = Keyword.get(opts, :standalone_checker, &standalone_shared_lib?/1)
    check_standalone_with(fn -> checker.(lib_path) end)
  end

  @doc false
  def check_standalone_with(fun) when is_function(fun, 0) do
    if fun.(), do: :ok, else: :non_standalone
  rescue
    e ->
      case e do
        %UndefinedFunctionError{} ->
          :nif_not_loaded

        %ErlangError{original: :nif_not_loaded} ->
          :nif_not_loaded

        _ ->
          reraise e, __STACKTRACE__
      end
  end

  @doc false
  def validate_precompiled_runtime(manifest, dir) when is_map(manifest) and is_binary(dir) do
    runtime_required? = Map.get(manifest, :runtime_required, true)
    manifest_rt_sha8 = Map.get(manifest, :runtime_sha8)
    manifest_rt_sha256 = Map.get(manifest, :runtime_sha256)

    cond do
      not plain_map?(manifest) ->
        {:error, "invalid manifest metadata"}

      not is_boolean(runtime_required?) ->
        {:error, "invalid runtime_required metadata"}

      runtime_required? == false ->
        cond do
          not is_nil(manifest_rt_sha8) or not is_nil(manifest_rt_sha256) ->
            {:error, "standalone manifest has unexpected runtime_sha metadata"}

          runtime_dir_sha256(dir) != :miss ->
            {:error, "standalone manifest directory contains unexpected Mojo runtime libraries"}

          true ->
            :ok
        end

      not runtime_libs_present?(dir) ->
        {:error, "missing required staged Mojo runtime libraries"}

      not is_binary(manifest_rt_sha256) or byte_size(manifest_rt_sha256) != 64 or
        not is_binary(manifest_rt_sha8) or byte_size(manifest_rt_sha8) != 8 ->
        {:error, "missing runtime_sha256/runtime_sha8 metadata"}

      true ->
        case runtime_dir_sha256(dir) do
          {:ok, ^manifest_rt_sha256} ->
            if binary_part(manifest_rt_sha256, 0, 8) == manifest_rt_sha8 do
              :ok
            else
              {:error,
               "inconsistent runtime_sha8=#{manifest_rt_sha8} vs runtime_sha256=#{manifest_rt_sha256}"}
            end

          {:ok, actual_sha256} ->
            {:error,
             "staged Mojo runtime sha8=#{binary_part(actual_sha256, 0, 8)} does not match manifest runtime_sha8=#{manifest_rt_sha8}"}

          other ->
            {:error, "missing required staged Mojo runtime libraries (#{inspect(other)})"}
        end
    end
  end

  defp validate_manifest_riscv_float_abi_coherence(manifest, dir) do
    entries = Map.get(manifest, :entries)
    target_meta = Map.get(manifest, :target_meta)
    manifest_abi = Map.get(manifest, :os_arch_abi)

    if plain_map?(entries) and plain_map?(target_meta) do
      res =
        entries
        |> Map.keys()
        |> Enum.sort()
        |> Enum.reduce_while({:ok, []}, fn key, {:ok, abis} ->
          case Map.get(target_meta, key) do
            meta when is_map(meta) and not is_struct(meta) ->
              case entry_riscv_float_abi_checked(meta, manifest_abi) do
                {:ok, nil} ->
                  {:cont, {:ok, abis}}

                {:ok, abi} ->
                  {:cont, {:ok, [abi | abis]}}

                {:error, reason} ->
                  {:halt,
                   {:error,
                    "precompiled manifest in #{dir} has #{reason} for #{inspect(key)}; rebuild with `mix dfm.compile --clean`"}}
              end

            _ ->
              {:cont, {:ok, abis}}
          end
        end)

      case res do
        {:ok, abis} ->
          case abis |> Enum.uniq() |> Enum.sort() do
            [] ->
              :ok

            [_single] ->
              :ok

            mixed ->
              {:error,
               "precompiled manifest in #{dir} mixes incompatible RISC-V float ABIs #{inspect(mixed)}; rebuild with `mix dfm.compile --clean`"}
          end

        {:error, _} = err ->
          err
      end
    else
      :ok
    end
  end

  @doc false
  def validate_precompiled_entries_target(manifest, dir, opts \\ [])
      when is_map(manifest) and is_binary(dir) and is_list(opts) do
    entries = Map.get(manifest, :entries)
    target_meta = Map.get(manifest, :target_meta)

    cond do
      not plain_map?(manifest) ->
        {:error, "invalid manifest metadata"}

      not plain_map?(entries) ->
        {:error, "invalid entries metadata"}

      not plain_map?(target_meta) ->
        {:error, "invalid target_meta metadata"}

      true ->
        entry_res =
          entries
          |> Map.keys()
          |> Enum.sort()
          |> Enum.reduce_while(:ok, fn key, :ok ->
            case Map.get(target_meta, key) do
              %{device: device} = meta when not is_struct(meta) and device in [:cpu, :gpu] ->
                case validate_precompiled_entry_target(manifest, key, device, opts, dir) do
                  :ok -> {:cont, :ok}
                  {:error, _} = err -> {:halt, err}
                end

              _ ->
                {:halt,
                 {:error,
                  "precompiled manifest in #{dir} is missing valid target metadata for #{inspect(key)}; rebuild with `mix dfm.compile --clean`"}}
            end
          end)

        with :ok <- entry_res do
          validate_manifest_riscv_float_abi_coherence(manifest, dir)
        end
    end
  end

  defp validate_precompiled_entry_target(manifest, key, device, opts, dir) do
    entry_meta =
      case Map.get(manifest, :target_meta) do
        meta_map when is_map(meta_map) and not is_struct(meta_map) -> Map.get(meta_map, key)
        _ -> nil
      end

    req_triple = target_triple(opts)
    req_cpu = target_cpu(opts)
    req_feats = target_features(opts)

    abi_triple_or_arch =
      req_triple ||
        case parse_os_arch_abi(Map.get(manifest, :os_arch_abi)) do
          {:ok, {_os, "riscv64", _fam, _ver}} -> "riscv64-unknown-linux-gnu"
          {:ok, {_os, "x86_64", _fam, _ver}} -> "x86_64-unknown-linux-gnu"
          {:ok, {_os, "aarch64", _fam, _ver}} -> "aarch64-unknown-linux-gnu"
          _ -> nil
        end

    req_abi =
      opts
      |> config_value(:target_abi, "DFM_TARGET_ABI")
      |> validate_target_abi!(abi_triple_or_arch)

    case entry_meta do
      %{
        device: ^device,
        effective_target: eff,
        target_flags: flags,
        native_host_cpu: native_cpu?
      }
      when not is_struct(entry_meta) and is_binary(eff) and eff != "" and is_list(flags) and
             is_boolean(native_cpu?) ->
        flags_valid? = proper_list?(flags) and Enum.all?(flags, &is_binary/1)
        manifest_os_arch_abi = Map.get(manifest, :os_arch_abi)

        fallback_arch =
          if flags_valid? do
            flag_triples =
              case extract_flag_values_strict(flags, "--target-triple") do
                {:ok, vals} -> vals
                {:error, _} -> []
              end

            eff_triples =
              case Hardware.extract_effective_target_flag_values_strict(eff, "--target-triple") do
                {:ok, vals} -> vals
                {:error, _} -> []
              end

            resolve_manifest_entry_arch(eff_triples, flag_triples, manifest_os_arch_abi)
          else
            resolve_manifest_entry_arch([], [], manifest_os_arch_abi)
          end

        derived_isa = Hardware.extract_required_cpu_features(eff, fallback_arch)
        derived_constraints = Hardware.extract_required_cpu_constraints(eff, fallback_arch)

        required_isa =
          case Map.fetch(entry_meta, :required_cpu_features) do
            {:ok, feats} ->
              if proper_list?(feats) and Enum.all?(feats, &Hardware.valid_feature_atom?/1) do
                {:ok, Enum.uniq(feats ++ derived_isa)}
              else
                :invalid
              end

            :error ->
              {:ok, derived_isa}
          end

        required_constraints =
          case Map.fetch(entry_meta, :required_cpu_constraints) do
            {:ok, cs} ->
              if proper_list?(cs) and Enum.all?(cs, &(is_binary(&1) and String.trim(&1) != "")) do
                {:ok, Enum.uniq(cs ++ derived_constraints)}
              else
                :invalid
              end

            :error ->
              {:ok, derived_constraints}
          end

        isa_check =
          case required_isa do
            {:ok, feats} -> Hardware.check_cpu_features(feats)
            :invalid -> :invalid
          end

        rvv_compat_check =
          case required_isa do
            {:ok, feats} -> Hardware.check_riscv64_rvv_compatibility(feats)
            :invalid -> :invalid
          end

        constraints_check =
          case required_constraints do
            {:ok, cs} -> Hardware.check_cpu_constraints(cs)
            :invalid -> :invalid
          end

        apple_m4_mma = Map.get(entry_meta, :apple_metal4_mma, false)
        standalone_val = Map.get(entry_meta, :standalone, false)

        eff_meta_check =
          if flags_valid? do
            validate_effective_target_metadata_checked(
              eff,
              flags,
              manifest_os_arch_abi,
              native_cpu?
            )
          else
            :ok
          end

        rv_abi_check = entry_riscv_float_abi_checked(entry_meta, manifest_os_arch_abi)

        manifest_triple_check =
          if flags_valid? do
            validate_manifest_os_arch_abi_triples(manifest_os_arch_abi, eff, flags)
          else
            :ok
          end

        cond do
          not flags_valid? ->
            {:error,
             "precompiled manifest in #{dir} has invalid target_flags metadata for #{inspect(key)}; rebuild with `mix dfm.compile --clean`"}

          match?({:error, _}, eff_meta_check) ->
            {:error, eff_reason} = eff_meta_check

            {:error,
             "precompiled manifest in #{dir} has #{eff_reason} for #{inspect(key)}; rebuild with `mix dfm.compile --clean`"}

          match?({:error, _}, rv_abi_check) ->
            {:error, abi_reason} = rv_abi_check

            {:error,
             "precompiled manifest in #{dir} has #{abi_reason} for #{inspect(key)}; rebuild with `mix dfm.compile --clean`"}

          not is_boolean(standalone_val) ->
            {:error,
             "precompiled manifest in #{dir} has invalid standalone metadata for #{inspect(key)}; rebuild with `mix dfm.compile --clean`"}

          isa_check == :invalid ->
            {:error,
             "precompiled manifest in #{dir} has invalid required_cpu_features metadata for #{inspect(key)}; rebuild with `mix dfm.compile --clean`"}

          constraints_check == :invalid ->
            {:error,
             "precompiled manifest in #{dir} has invalid required_cpu_constraints metadata for #{inspect(key)}; rebuild with `mix dfm.compile --clean`"}

          not is_boolean(apple_m4_mma) ->
            {:error,
             "precompiled manifest in #{dir} has invalid apple_metal4_mma metadata for #{inspect(key)}; rebuild with `mix dfm.compile --clean`"}

          match?({:error, _}, isa_check) ->
            {:error, missing} = isa_check

            {:error,
             "precompiled kernel #{inspect(key)} in #{dir} requires CPU ISA features #{inspect(missing)} not supported by this host"}

          match?({:error, _}, rvv_compat_check) ->
            {:error,
             "precompiled kernel #{inspect(key)} in #{dir} requires RVV 1.0 (:v1_0), which is incompatible with this host's T-Head vector 0.7.1 hardware"}

          match?({:error, _}, constraints_check) ->
            {:error, missing} = constraints_check

            {:error,
             "precompiled kernel #{inspect(key)} in #{dir} requires CPU ISA/VLEN constraints #{inspect(missing)} not supported by this host"}

          match?({:error, _}, manifest_triple_check) ->
            {:error, triple_reason} = manifest_triple_check

            {:error,
             "precompiled manifest in #{dir} has #{triple_reason} for #{inspect(key)}; rebuild with `mix dfm.compile --clean`"}

          native_cpu? and not allow_native_precompiled?(eff, device, opts) ->
            {:error,
             "precompiled kernel #{inspect(key)} in #{dir} was built for native host CPU and may SIGILL on heterogeneous hosts; " <>
               "rebuild with a portable --target-cpu (default) or set allow_native_precompiled: true / DFM_ALLOW_NATIVE_PRECOMPILED=1 on homogeneous fleets"}

          is_binary(req_triple) and not flag_pair_present?(flags, "--target-triple", req_triple) ->
            {:error,
             "precompiled kernel #{inspect(key)} in #{dir} was not built with requested --target-triple #{req_triple} (built flags: #{inspect(flags)})"}

          is_binary(req_cpu) and not flag_pair_present?(flags, "--target-cpu", req_cpu) ->
            {:error,
             "precompiled kernel #{inspect(key)} in #{dir} was not built with requested --target-cpu #{req_cpu} (built flags: #{inspect(flags)})"}

          is_binary(req_feats) and
              not (flag_pair_present?(flags, "--target-features", req_feats) or
                       flag_pair_present?(
                         flags,
                         "--target-features",
                         append_disable_avxneconvert(req_feats)
                       )) ->
            {:error,
             "precompiled kernel #{inspect(key)} in #{dir} was not built with requested --target-features #{req_feats} (built flags: #{inspect(flags)})"}

          is_binary(req_abi) and not flag_pair_present?(flags, "--target-abi", req_abi) ->
            {:error,
             "precompiled kernel #{inspect(key)} in #{dir} was not built with requested --target-abi #{req_abi} (built flags: #{inspect(flags)})"}

          device == :gpu and apple_m4_mma and
              not host_supports_apple_metal4_mma?() ->
            {:error,
             "precompiled GPU kernel #{inspect(key)} in #{dir} requires Apple M5+ Metal 4 hardware (macOS 26+) not supported by this host"}

          true ->
            :ok
        end

      _ ->
        {:error,
         "precompiled manifest in #{dir} is missing valid target metadata for #{inspect(key)}; rebuild with `mix dfm.compile --clean`"}
    end
  end

  defp allow_native_precompiled?(built_eff, device, opts) do
    explicit_allow =
      truthy?(Keyword.get(opts, :allow_native_precompiled)) or
        truthy?(Application.get_env(:dark_flame_master, :allow_native_precompiled)) or
        truthy?(System.get_env("DFM_ALLOW_NATIVE_PRECOMPILED"))

    if explicit_allow do
      true
    else
      with {:ok, mojo} <- find_mojo(opts),
           {:ok, host_eff} <- effective_target(mojo, [], device) do
        effective_target_for_hash(device, built_eff) ==
          effective_target_for_hash(device, host_eff)
      else
        _ -> false
      end
    end
  end

  defp flag_pair_present?(flags, flag, value)
       when is_list(flags) and is_binary(flag) and is_binary(value) do
    case extract_flag_values_strict(flags, flag) do
      {:ok, values} -> value in values
      {:error, _} -> false
    end
  end

  defp flag_pair_present?(_, _, _), do: false

  @spec cache_root(keyword()) :: String.t()
  def cache_root(opts \\ []) do
    {dir, _kind} = resolve_cache_root(opts)
    dir
  end

  @spec env_dir(keyword()) :: String.t()
  def env_dir(opts \\ []) do
    root = cache_root(opts)

    case compute_env_key(opts) do
      {:ok, env_key} -> Path.join(root, env_key)
      {:error, _} -> Path.join([root, "v#{@cache_schema}", host_os_arch_abi()])
    end
  end

  @spec node_private_cache_dir() :: String.t()
  def node_private_cache_dir do
    Coordinator.fetch_or_store({__MODULE__, :node_private_cache_dir}, fn ->
      explicit = config_value([], :private_cache_dir, "DFM_PRIVATE_CACHE_DIR")

      dir =
        case explicit do
          val when is_binary(val) ->
            create_node_private_dir!(Path.expand(val))

          _ ->
            candidates =
              [
                default_user_cache_root([]),
                Path.join(System.tmp_dir!(), "dfm_cache_uid_#{current_uid_tag([])}")
              ]
              |> Enum.uniq()

            create_node_private_dir_from_candidates!(candidates)
        end

      {:store, dir}
    end)
  end

  @spec in_node_private_dir?(String.t()) :: boolean()
  def in_node_private_dir?(path) when is_binary(path) do
    case Coordinator.runtime_get({__MODULE__, :node_private_cache_dir}) do
      {:ok, priv_dir} when is_binary(priv_dir) ->
        path == priv_dir or String.starts_with?(path, priv_dir <> "/")

      _ ->
        false
    end
  end

  defp create_node_private_dir!(base) do
    priv_parent = Path.join(base, "node_private")
    dir = Path.join(priv_parent, random_hex(16))
    ensure_private_dir!(base)
    ensure_private_dir!(priv_parent)
    ensure_private_dir!(dir)
    dir
  end

  defp create_node_private_dir_from_candidates!([last]), do: create_node_private_dir!(last)

  defp create_node_private_dir_from_candidates!([head | rest]) do
    try do
      create_node_private_dir!(head)
    rescue
      e in File.Error ->
        if e.reason in [:eacces, :erofs, :eperm] do
          create_node_private_dir_from_candidates!(rest)
        else
          reraise e, __STACKTRACE__
        end

      e in RuntimeError ->
        Logger.warning(
          "DarkFlameMaster: default private cache base #{head} is unusable (#{Exception.message(e)}); trying fallback base"
        )

        create_node_private_dir_from_candidates!(rest)
    end
  end

  @doc false
  def resolve_cache_root(opts) do
    case config_value(opts, :cache_dir, "DFM_CACHE_DIR") do
      val when is_binary(val) -> {Path.expand(val), :explicit}
      _ -> {default_user_cache_root(opts), :default_private}
    end
  end

  defp default_user_cache_root(opts) do
    case :os.type() do
      {:unix, :darwin} ->
        case System.get_env("HOME") do
          home when is_binary(home) and home != "" ->
            Path.join([home, "Library", "Caches", "dark_flame_master"])

          _ ->
            Path.join(System.tmp_dir!(), "dfm_cache_uid_#{current_uid_tag(opts)}")
        end

      _ ->
        xdg = System.get_env("XDG_CACHE_HOME")
        home = System.get_env("HOME")

        cond do
          is_binary(xdg) and String.starts_with?(xdg, "/") ->
            Path.join(xdg, "dark_flame_master")

          is_binary(home) and home != "" ->
            Path.join([home, ".cache", "dark_flame_master"])

          true ->
            Path.join(System.tmp_dir!(), "dfm_cache_uid_#{current_uid_tag(opts)}")
        end
    end
  end

  defp current_uid, do: NIF.geteuid()

  defp current_uid_tag(opts) do
    uid_fun = Keyword.get(opts, :geteuid, &NIF.geteuid/0)

    case safe_current_uid_with(uid_fun) do
      {:ok, uid} -> Integer.to_string(uid)
      :error -> "unknown"
    end
  end

  @doc false
  def safe_current_uid_with(fun) when is_function(fun, 0) do
    case fun.() do
      uid when is_integer(uid) and uid >= 0 -> {:ok, uid}
      _ -> :error
    end
  rescue
    e ->
      case e do
        %UndefinedFunctionError{} -> :error
        %ErlangError{original: :nif_not_loaded} -> :error
        _ -> reraise e, __STACKTRACE__
      end
  end

  defp plain_map?(x), do: is_map(x) and not is_struct(x)

  defp proper_list?([]), do: true
  defp proper_list?([_ | rest]), do: proper_list?(rest)
  defp proper_list?(_), do: false

  defp entry_meta_field(target_meta, key, field) do
    with true <- plain_map?(target_meta),
         meta when is_map(meta) <- Map.get(target_meta, key),
         true <- plain_map?(meta) do
      Map.get(meta, field)
    else
      _ -> nil
    end
  end

  @spec validate_private_dir!(String.t()) :: :ok
  def validate_private_dir!(dir) when is_binary(dir) do
    uid = current_uid()

    case File.lstat(dir) do
      {:ok, %File.Stat{type: type, mode: mode, uid: owner}} ->
        cond do
          type != :directory ->
            raise RuntimeError,
                  "refusing to use unsafe DarkFlameMaster cache path #{dir}: expected directory, got #{type} (possible symlink hijack)"

          owner != uid ->
            raise RuntimeError,
                  "refusing to use unsafe DarkFlameMaster cache directory #{dir}: owned by uid #{owner}, expected uid #{uid}"

          band(mode, 0o022) != 0 ->
            raise RuntimeError,
                  "refusing to use unsafe DarkFlameMaster cache directory #{dir}: group/other write bits set (mode #{Integer.to_string(band(mode, 0o777), 8)}); fix with `chmod 700 #{dir}` or set DFM_CACHE_DIR explicitly"

          true ->
            :ok
        end

      {:error, :enoent} ->
        :ok

      {:error, reason} ->
        raise RuntimeError, "failed to inspect cache directory #{dir}: #{inspect(reason)}"
    end
  end

  defp ensure_private_dir!(dir) do
    parent = Path.dirname(dir)

    if parent != dir and not File.dir?(parent) do
      File.mkdir_p!(parent)
    end

    case NIF.mkdir_private(dir) do
      :ok ->
        validate_private_dir!(dir)

      {:error, :eexist} ->
        validate_private_dir!(dir)

      {:error, reason} when is_atom(reason) ->
        raise File.Error,
          reason: reason,
          action: "make private cache directory",
          path: dir

      {:error, reason} ->
        raise RuntimeError, "failed to create private cache directory #{dir}: #{inspect(reason)}"
    end
  end

  defp validate_private_tree!(root_dir, target_dir) do
    validate_private_dir!(root_dir)

    if target_dir != root_dir do
      rel = Path.relative_to(target_dir, root_dir)

      if rel != target_dir do
        rel
        |> Path.split()
        |> Enum.reduce(root_dir, fn seg, acc ->
          cur = Path.join(acc, seg)
          validate_private_dir!(cur)
          cur
        end)
      else
        validate_private_dir!(target_dir)
      end
    end

    :ok
  end

  @doc false
  def ensure_writable_dir!(dir, :explicit), do: File.mkdir_p!(dir)

  @spec valid_shared_lib_binary?(String.t()) :: boolean()
  def valid_shared_lib_binary?(path) when is_binary(path) do
    inspect_shared_lib_binary(path) == :valid
  end

  @doc false
  @spec standalone_shared_lib?(String.t()) :: boolean()
  def standalone_shared_lib?(path) when is_binary(path) and path != "" do
    NIF.standalone_shared_lib(path)
  end

  def standalone_shared_lib?(_), do: false

  @doc false
  @spec inspect_shared_lib_binary(String.t()) :: :valid | :missing | :invalid
  def inspect_shared_lib_binary(path) when is_binary(path) do
    case File.stat(path) do
      {:ok, %File.Stat{type: :regular, size: size}} when size >= 4 ->
        case :file.open(path, [:read, :binary, :raw]) do
          {:ok, fd} ->
            header =
              try do
                :file.pread(fd, 0, 4)
              after
                :file.close(fd)
              end

            case header do
              # ELF, 64-bit little-endian Mach-O, or universal (fat 32/64) Mach-O.
              {:ok, <<0x7F, ?E, ?L, ?F>>} -> :valid
              {:ok, <<0xCF, 0xFA, 0xED, 0xFE>>} -> :valid
              {:ok, <<0xCA, 0xFE, 0xBA, 0xBE>>} -> :valid
              {:ok, <<0xCA, 0xFE, 0xBA, 0xBF>>} -> :valid
              _ -> :invalid
            end

          {:error, :enoent} ->
            :missing

          {:error, _} ->
            :invalid
        end

      {:error, :enoent} ->
        case File.lstat(path) do
          {:ok, %File.Stat{type: :symlink}} -> :invalid
          _ -> :missing
        end

      _ ->
        :invalid
    end
  end

  defp path_present?(path), do: match?({:ok, _}, File.lstat(path))

  defp runtime_lib_exts do
    case :os.type() do
      # Mojo 1.3+ on macOS ships libAsyncRTRuntimeGlobals.so (Mach-O with .so suffix)
      # alongside .dylib runtime libraries.
      {:unix, :darwin} -> [".dylib", ".so"]
      _ -> [".so"]
    end
  end

  defp runtime_lib_paths_for_stem(dir, base) do
    for ext <- runtime_lib_exts(),
        path = Path.join(dir, "#{base}#{ext}"),
        path_present?(path),
        do: path
  end

  defp find_runtime_lib_path(dir, base) do
    Enum.find_value(runtime_lib_exts(), fn ext ->
      path = Path.join(dir, "#{base}#{ext}")
      if path_present?(path), do: path, else: nil
    end)
  end

  @spec runtime_libs_present?(String.t()) :: boolean()
  def runtime_libs_present?(dir) when is_binary(dir) do
    Enum.all?(@runtime_lib_load_order, fn base ->
      present = runtime_lib_paths_for_stem(dir, base)

      if base in @core_runtime_lib_stems do
        present != [] and Enum.all?(present, &valid_shared_lib_binary?/1)
      else
        Enum.all?(present, &valid_shared_lib_binary?/1)
      end
    end)
  end

  defp runtime_libs_present?(dir, mojo_path) when is_binary(dir) and is_binary(mojo_path) do
    expected = expected_runtime_lib_filenames(mojo_path)

    expected_ok? =
      Enum.all?(expected, fn
        {:exact, filename} ->
          valid_shared_lib_binary?(Path.join(dir, filename))

        {:stem, base} ->
          present = runtime_lib_paths_for_stem(dir, base)
          present != [] and Enum.all?(present, &valid_shared_lib_binary?/1)
      end)

    expected_ok? and
      Enum.all?(@runtime_lib_load_order, fn base ->
        dir
        |> runtime_lib_paths_for_stem(base)
        |> Enum.all?(&valid_shared_lib_binary?/1)
      end)
  end

  defp expected_runtime_lib_filenames(mojo_path) do
    case locate_runtime_lib_dir(mojo_path) do
      {:ok, rt_dir} ->
        Enum.flat_map(@runtime_lib_load_order, fn base ->
          case find_runtime_lib_path(rt_dir, base) do
            path when is_binary(path) ->
              [{:exact, Path.basename(path)}]

            nil ->
              if base in @core_runtime_lib_stems, do: [{:stem, base}], else: []
          end
        end)

      :error ->
        Enum.map(@core_runtime_lib_stems, &{:stem, &1})
    end
  end

  @spec prepare_load(String.t()) :: :ok | {:error, String.t()}
  def prepare_load(runtime_dir) when is_binary(runtime_dir) do
    case prepare_load_tagged(runtime_dir) do
      :ok -> :ok
      {:error, _tag, reason} -> {:error, reason}
    end
  end

  @spec prepare_load_tagged(String.t()) ::
          :ok | {:error, :runtime_mismatch | :load_failed, String.t()}
  def prepare_load_tagged(runtime_dir) when is_binary(runtime_dir) do
    case resolve_complete_runtime_libs(runtime_dir) do
      {:ok, rt_sha256, full_paths} ->
        case Coordinator.runtime_get({__MODULE__, :locked_runtime_sha}) do
          {:ok, ^rt_sha256} ->
            :ok

          _ ->
            case NIF.lock_and_preload_runtime(rt_sha256, full_paths) do
              :ok ->
                Coordinator.runtime_put({__MODULE__, :locked_runtime_sha}, rt_sha256)
                :ok

              {:error, {:runtime_mismatch, active_sha}} ->
                {:error, :runtime_mismatch,
                 "refusing to mix two different Mojo runtimes in one BEAM process: " <>
                   "active runtime sha=#{active_sha}, attempted runtime sha=#{rt_sha256} (#{runtime_dir}). " <>
                   "Restart the BEAM node before switching Mojo installations or environments."}

              {:error, {:foreign_runtime, loaded_path}} ->
                {:error, :runtime_mismatch, format_foreign_runtime_error(loaded_path)}

              {:error, {:dlopen_failed, {failed_path, reason}}} ->
                {:error, :load_failed, format_dlopen_error(failed_path, reason)}

              {:error, reason} when is_binary(reason) ->
                {:error, :load_failed, reason}
            end
        end

      {:error, reason} ->
        {:error, :load_failed, reason}
    end
  end

  @doc false
  @spec load_with_private_fallback(map(), String.t(), keyword(), (String.t() ->
                                                                    {:ok, term()}
                                                                    | {:error, term()})) ::
          {:ok, term(), map()} | {:error, String.t()}
  def load_with_private_fallback(build, source, opts, load_fun) when is_function(load_fun, 1) do
    prep =
      if Map.get(build, :standalone, false) do
        :ok
      else
        runtime_dir = Map.get(build, :runtime_dir) || Path.dirname(build.path)
        prepare_load_tagged(runtime_dir)
      end

    with :ok <- prep,
         {:ok, val} <- load_fun.(build.path) do
      {:ok, val, build}
    else
      {:error, :runtime_mismatch, reason} ->
        {:error, reason}

      {:error, {:foreign_runtime, loaded_path}} ->
        {:error, format_foreign_runtime_error(loaded_path)}

      {:error, :runtime_not_locked} ->
        {:error, "Mojo runtime was not locked before loading #{build.path}"}

      {:error, :load_failed, reason} ->
        maybe_private_fallback(build, source, opts, load_fun, reason)

      {:error, {:dlopen_failed, reason}} ->
        maybe_private_fallback(build, source, opts, load_fun, reason)

      {:error, reason} when is_binary(reason) ->
        {:error, reason}

      {:error, other} ->
        {:error, inspect(other)}
    end
  end

  defp maybe_private_fallback(build, source, opts, load_fun, reason) do
    if fallback_eligible?(build) do
      fallback_reason = "failed to load shared library #{build.path} (#{reason})"

      with {:ok, fresh} <- compile_private_fallback(source, opts, fallback_reason),
           :ok <- maybe_prepare_load(fresh),
           {:ok, val} <- unwrap_load_result(load_fun.(fresh.path)) do
        {:ok, val, fresh}
      else
        {:error, fallback_err} when is_binary(fallback_err) ->
          {:error, format_dlopen_error(build.path, fallback_err)}

        {:error, other} ->
          {:error, format_dlopen_error(build.path, inspect(other))}
      end
    else
      {:error, format_dlopen_error(build.path, reason)}
    end
  end

  defp maybe_prepare_load(%{standalone: true}), do: :ok

  defp maybe_prepare_load(build) do
    runtime_dir = Map.get(build, :runtime_dir) || Path.dirname(build.path)
    prepare_load(runtime_dir)
  end

  defp unwrap_load_result({:ok, val}), do: {:ok, val}
  defp unwrap_load_result({:error, {:dlopen_failed, reason}}), do: {:error, reason}

  defp unwrap_load_result({:error, {:foreign_runtime, p}}),
    do: {:error, format_foreign_runtime_error(p)}

  defp unwrap_load_result({:error, reason}), do: {:error, reason}

  defp fallback_eligible?(build) do
    not Map.get(build, :precompiled, false) and
      not Map.get(build, :private_fallback, false) and
      not in_node_private_dir?(build.path)
  end

  defp format_foreign_runtime_error(loaded_path) do
    "refusing to mix two different Mojo runtimes in one BEAM process: " <>
      "a foreign Mojo runtime library is mapped from #{loaded_path}. " <>
      "Restart the BEAM node before switching Mojo installations or environments."
  end

  @spec format_dlopen_error(String.t(), String.t()) :: String.t()
  def format_dlopen_error(path, reason) when is_binary(path) and is_binary(reason) do
    lower = String.downcase(reason)

    noexec_hint =
      if String.contains?(lower, "operation not permitted") or
           String.contains?(lower, "permission denied") or
           String.contains?(lower, "failed to map segment") or
           String.contains?(lower, "noexec") do
        " (Hint: #{Path.dirname(path)} may be mounted with `noexec`; set DFM_CACHE_DIR to an executable directory)"
      else
        ""
      end

    "failed to load shared library #{path}: #{reason}#{noexec_hint}"
  end

  @spec shared_lib_ext() :: String.t()
  def shared_lib_ext do
    case :os.type() do
      {:unix, :darwin} -> ".dylib"
      _ -> ".so"
    end
  end

  @doc false
  @spec shared_lib_ext_for_target(String.t() | nil) :: String.t()
  def shared_lib_ext_for_target(nil), do: shared_lib_ext()

  def shared_lib_ext_for_target(triple) when is_binary(triple) do
    case target_triple_os(triple) do
      :darwin -> ".dylib"
      _ -> ".so"
    end
  end

  @doc false
  @spec normalize_non_empty_string(term()) :: String.t() | nil
  def normalize_non_empty_string(val) when is_binary(val) do
    trimmed = String.trim(val)
    if trimmed == "", do: nil, else: trimmed
  end

  def normalize_non_empty_string(_), do: nil

  @doc false
  @spec validate_optional_string!(term(), atom()) :: String.t() | nil
  def validate_optional_string!(nil, _opt_name), do: nil
  def validate_optional_string!("", _opt_name), do: nil

  def validate_optional_string!(val, opt_name) when is_binary(val) do
    cond do
      not String.valid?(val) or Regex.match?(~r/[\x00-\x1f\x7f\x{80}-\x{9f}]/u, val) ->
        raise ArgumentError,
              "invalid :#{opt_name} option #{inspect(val)}; expected a valid string without control characters"

      Regex.match?(~r/\A +\z/, val) ->
        nil

      val != String.trim(val) ->
        raise ArgumentError,
              "invalid :#{opt_name} option #{inspect(val)}; leading or trailing whitespace is not allowed"

      opt_name == :cross_cc ->
        case CrossLink.parse_cross_cc_command(val) do
          {:ok, _cmd, _extra} -> val
          {:error, reason} -> raise ArgumentError, reason
        end

      true ->
        val
    end
  end

  def validate_optional_string!(other, opt_name) do
    raise ArgumentError, "invalid :#{opt_name} option #{inspect(other)}; expected a string"
  end

  @doc false
  @spec validate_target_triple!(term()) :: String.t() | nil
  def validate_target_triple!(nil), do: nil
  def validate_target_triple!(""), do: nil

  def validate_target_triple!(val) when is_binary(val) do
    cond do
      not String.valid?(val) or Regex.match?(~r/[\x00-\x1f\x7f\x{80}-\x{9f}]/u, val) ->
        raise ArgumentError,
              "invalid or unsupported :target_triple #{inspect(val)}; expected a target triple such as \"riscv64-unknown-linux-gnu\""

      Regex.match?(~r/\A +\z/, val) ->
        nil

      val != String.trim(val) ->
        raise ArgumentError,
              "invalid or unsupported :target_triple #{inspect(val)}; expected a target triple such as \"riscv64-unknown-linux-gnu\""

      true ->
        low = String.downcase(val)
        segs = String.split(low, "-")

        valid_syntax? =
          length(segs) in 2..4 and
            Enum.all?(segs, fn s -> s != "" and Regex.match?(~r/\A[a-z0-9_.]+\z/, s) end)

        arch = target_triple_arch(low)
        os = target_triple_os(low)

        valid_env? =
          case {os, tl(segs)} do
            {:linux, rest} ->
              linux_indices =
                rest
                |> Enum.with_index()
                |> Enum.filter(fn {s, _} -> s == "linux" end)
                |> Enum.map(&elem(&1, 1))

              case linux_indices do
                [idx] ->
                  before_linux = Enum.take(rest, idx)
                  after_linux = Enum.drop(rest, idx + 1)

                  match?({:ok, _}, parse_linux_triple_env(before_linux, after_linux))

                _ ->
                  false
              end

            {:darwin, rest} ->
              darwin_indices =
                rest
                |> Enum.with_index()
                |> Enum.filter(fn {s, _} ->
                  Regex.match?(~r/\A(?:darwin|macosx?)(?:\d+(?:\.\d+)*)?\z/, s)
                end)
                |> Enum.map(&elem(&1, 1))

              case darwin_indices do
                [idx] when idx <= 1 ->
                  before_darwin = Enum.take(rest, idx)
                  after_darwin = Enum.drop(rest, idx + 1)

                  valid_vendor? =
                    case before_darwin do
                      [] -> true
                      [vendor] -> valid_vendor_token?(vendor, false)
                    end

                  valid_vendor? and after_darwin == []

                _ ->
                  false
              end

            _ ->
              false
          end

        unless valid_syntax? and arch in [:riscv64, :aarch64, :x86_64] and os in [:linux, :darwin] and
                 valid_env? do
          raise ArgumentError,
                "invalid or unsupported :target_triple #{inspect(val)}; expected a target triple such as \"riscv64-unknown-linux-gnu\""
        end

        low
    end
  end

  def validate_target_triple!(other) do
    raise ArgumentError, "invalid :target_triple option #{inspect(other)}; expected a string"
  end

  @doc false
  @spec validate_target_abi!(term(), String.t() | nil) :: String.t() | nil
  def validate_target_abi!(val, triple) do
    case val do
      nil ->
        nil

      "" ->
        nil

      raw when is_binary(raw) ->
        if Regex.match?(~r/\A +\z/, raw) do
          nil
        else
          arch = if is_binary(triple), do: target_triple_arch(triple), else: host_arch_atom()

          cond do
            arch == :riscv64 and not Map.has_key?(Elf.riscv64_float_abi_flags(), raw) ->
              raise ArgumentError,
                    "unsupported RISC-V :target_abi #{inspect(raw)}; supported values are \"lp64\", \"lp64f\", \"lp64d\""

            not Hardware.valid_target_scalar_value?(raw) ->
              raise ArgumentError,
                    "invalid :target_abi #{inspect(raw)}; expected an ASCII identifier such as \"lp64d\" or \"sysv\""

            true ->
              raw
          end
        end

      other ->
        raise ArgumentError, "invalid :target_abi option #{inspect(other)}; expected a string"
    end
  end

  @doc false
  @spec classify_target_cpu_strict!(term()) :: :default | :native | {:explicit, String.t()}
  def classify_target_cpu_strict!(nil), do: :default

  def classify_target_cpu_strict!(val) when is_binary(val) do
    if not String.valid?(val) or Regex.match?(~r/[\x00-\x1f\x7f\x{80}-\x{9f}]/u, val) do
      raise ArgumentError,
            "invalid :target_cpu #{inspect(val)}; expected an ASCII CPU name such as \"generic-rv64\" or \"x86-64-v2\""
    end

    case classify_target_cpu(val) do
      {:explicit, cpu} ->
        if Hardware.valid_target_scalar_value?(cpu) do
          {:explicit, cpu}
        else
          raise ArgumentError,
                "invalid :target_cpu #{inspect(val)}; expected an ASCII CPU name such as \"generic-rv64\" or \"x86-64-v2\""
        end

      other ->
        other
    end
  end

  def classify_target_cpu_strict!(other) do
    raise ArgumentError, "invalid :target_cpu option #{inspect(other)}; expected a string"
  end

  @spec target_triple(keyword()) :: String.t() | nil
  def target_triple(opts \\ []) do
    opts
    |> config_value(:target_triple, "DFM_TARGET_TRIPLE")
    |> validate_target_triple!()
  end

  @doc false
  @spec default_target_abi(String.t() | nil) :: String.t() | nil
  def default_target_abi(nil), do: nil

  def default_target_abi(triple) when is_binary(triple) do
    if target_triple_arch(triple) == :riscv64 do
      "lp64d"
    else
      nil
    end
  end

  @spec target_abi(keyword(), String.t() | nil) :: String.t() | nil
  def target_abi(opts \\ [], triple \\ nil) do
    resolved_triple = triple || target_triple(opts)

    raw =
      opts
      |> config_value(:target_abi, "DFM_TARGET_ABI")
      |> validate_target_abi!(resolved_triple)

    raw || default_target_abi(resolved_triple)
  end

  @doc false
  @spec default_target_features_for_cpu(String.t() | nil, String.t() | nil, String.t() | nil) ::
          String.t() | nil
  def default_target_features_for_cpu(triple, t_cpu, t_abi \\ nil) do
    arch = if is_binary(triple), do: target_triple_arch(triple), else: host_arch_atom()

    if arch == :riscv64 and t_cpu in [nil, "generic-rv64", "generic"] do
      case t_abi do
        "lp64" -> "+m,+a,+c"
        "lp64f" -> "+m,+a,+f,+c"
        _ -> "+m,+a,+f,+d,+c"
      end
    else
      nil
    end
  end

  @doc false
  @spec effective_target_features(
          keyword(),
          String.t() | nil,
          String.t() | nil,
          String.t() | nil
        ) ::
          String.t() | nil
  def effective_target_features(opts, t_triple, t_cpu, t_abi \\ nil) do
    case target_features(opts) do
      feats when is_binary(feats) and feats != "" ->
        feats

      _ ->
        resolved_abi = t_abi || target_abi(opts, t_triple)
        default_target_features_for_cpu(t_triple, t_cpu, resolved_abi)
    end
  end

  @doc false
  @spec target_triple_arch(String.t() | nil) :: atom() | {:other, String.t()}
  def target_triple_arch(nil), do: host_arch_atom()

  def target_triple_arch(triple) when is_binary(triple) do
    arch_seg = triple |> String.trim() |> String.downcase() |> String.split("-") |> hd()

    case arch_seg do
      "riscv64" -> :riscv64
      seg when seg in ["aarch64", "arm64"] -> :aarch64
      seg when seg in ["x86_64", "amd64"] -> :x86_64
      other -> {:other, sanitize_path_segment(other)}
    end
  end

  @doc false
  @spec target_triple_os(String.t() | nil) :: :darwin | :linux | :other
  def target_triple_os(nil), do: host_os_atom()

  def target_triple_os(triple) when is_binary(triple) do
    segs =
      triple
      |> String.trim()
      |> String.downcase()
      |> String.split("-")
      |> Enum.drop(1)

    cond do
      Enum.any?(segs, &Regex.match?(~r/\A(?:darwin|macosx?)(?:\d+(?:\.\d+)*)?\z/, &1)) -> :darwin
      Enum.any?(segs, &(&1 == "linux")) -> :linux
      true -> :other
    end
  end

  @doc false
  @spec target_triple_env(String.t() | nil) :: :gnu | :musl | nil
  def target_triple_env(nil), do: nil

  def target_triple_env(triple) when is_binary(triple) do
    rest =
      triple
      |> String.trim()
      |> String.downcase()
      |> String.split("-")
      |> Enum.drop(1)

    case Enum.find_index(rest, &(&1 == "linux")) do
      nil ->
        nil

      idx ->
        before_linux = Enum.take(rest, idx)
        after_linux = Enum.drop(rest, idx + 1)

        has_explicit_env? =
          after_linux != [] or
            (match?([seg] when seg != "", before_linux) and
               not is_nil(linux_vendor_or_env_token(hd(before_linux))))

        if has_explicit_env? do
          case parse_linux_triple_env(before_linux, after_linux) do
            {:ok, env} -> env
            :error -> nil
          end
        else
          nil
        end
    end
  end

  @doc false
  def expected_linux_libc_env(triple) when is_binary(triple) do
    if target_triple_os(triple) == :linux do
      case target_triple_env(triple) do
        :musl -> :musl
        _ -> :gnu
      end
    else
      nil
    end
  end

  def expected_linux_libc_env(_), do: nil

  @doc false
  @spec target_bundle_family(String.t() | nil) :: {String.t(), String.t(), atom() | String.t()}
  def target_bundle_family(nil) do
    case parse_os_arch_abi(host_os_arch_abi()) do
      {:ok, {os, arch, fam, _}} -> {os, arch, fam}
      _ -> {"unknown", "unknown", :unknown}
    end
  end

  def target_bundle_family(triple) when is_binary(triple) do
    if cross_target?(target_triple: triple) do
      os =
        case target_triple_os(triple) do
          :darwin -> "darwin"
          :linux -> "linux"
          _ -> "unknown"
        end

      arch =
        case target_triple_arch(triple) do
          :riscv64 -> "riscv64"
          :aarch64 -> "aarch64"
          :x86_64 -> "x86_64"
          {:other, raw} -> raw
        end

      fam =
        cond do
          os == "darwin" -> :macos
          os == "linux" and target_triple_env(triple) == :musl -> :musl
          os == "linux" -> :gnu
          true -> :unknown
        end

      {os, arch, fam}
    else
      target_bundle_family(nil)
    end
  end

  @doc false
  @spec target_bundle_identity(String.t() | nil, String.t() | nil) ::
          {String.t(), String.t(), atom() | String.t(), String.t() | nil}
  def target_bundle_identity(triple, abi) do
    {os, arch, fam} = target_bundle_family(triple)
    float_abi = if arch == "riscv64", do: abi || "lp64d", else: nil
    {os, arch, fam, float_abi}
  end

  @doc false
  @spec target_arch_for_opts(keyword()) :: atom() | {:other, String.t()}
  def target_arch_for_opts(opts \\ []) when is_list(opts) do
    target_triple_arch(target_triple(opts))
  end

  @doc false
  @spec cross_target?(keyword()) :: boolean()
  def cross_target?(opts \\ []) when is_list(opts) do
    case target_triple(opts) do
      nil ->
        false

      triple ->
        t_os = target_triple_os(triple)
        t_arch = target_triple_arch(triple)

        cond do
          t_os != host_os_atom() ->
            true

          t_arch != host_arch_atom() ->
            true

          t_os == :linux ->
            t_env = target_triple_env(triple)
            h_env = host_linux_libc_family()
            not is_nil(t_env) and not is_nil(h_env) and t_env != h_env

          true ->
            false
        end
    end
  end

  defp host_linux_libc_family do
    case parse_os_arch_abi(host_os_arch_abi()) do
      {:ok, {"linux", _arch, fam, _ver}} when fam in [:gnu, :musl] -> fam
      _ -> nil
    end
  end

  @doc false
  @spec cross_cc(keyword()) :: String.t() | nil
  def cross_cc(opts \\ []) when is_list(opts) do
    opts
    |> config_value(:cross_cc, "DFM_CROSS_CC")
    |> validate_optional_string!(:cross_cc)
  end

  defp cross_os_arch_abi_checked(triple, linked_lib_path) do
    os =
      case target_triple_os(triple) do
        :darwin -> "darwin"
        :linux -> "linux"
        _ -> "unknown"
      end

    arch =
      case target_triple_arch(triple) do
        :riscv64 -> "riscv64"
        :aarch64 -> "aarch64"
        :x86_64 -> "x86_64"
        {:other, raw} -> raw
      end

    cond do
      os == "darwin" ->
        {:ok, "#{os}-#{arch}-macos"}

      os == "linux" and target_triple_env(triple) == :musl ->
        {:ok, "#{os}-#{arch}-musl"}

      os == "linux" ->
        case extract_elf64_min_glibc_version(linked_lib_path) do
          {:ok, {maj, min}} ->
            {:ok, "#{os}-#{arch}-gnu#{maj}.#{min}"}

          :none ->
            {:ok, "#{os}-#{arch}-#{default_linux_glibc_tag(target_triple_arch(triple))}"}

          {:error, reason} ->
            {:error, "failed to extract ELF64 glibc version for #{triple}: #{reason}"}
        end

      true ->
        {:ok, "#{os}-#{arch}-unknown"}
    end
  end

  defp default_linux_glibc_tag(:riscv64), do: "gnu2.27"
  defp default_linux_glibc_tag(:aarch64), do: "gnu2.17"
  defp default_linux_glibc_tag(:x86_64), do: "gnu2.17"
  defp default_linux_glibc_tag(_), do: "gnu"

  defp target_env_os_arch_tag(nil), do: host_os_arch_abi()

  defp target_env_os_arch_tag(triple) when is_binary(triple) do
    if cross_target?(target_triple: triple) do
      {:ok, abi} = cross_os_arch_abi_checked(triple, nil)
      abi
    else
      host_os_arch_abi()
    end
  end

  @doc false
  @spec classify_target_cpu(term()) :: :default | :native | {:explicit, String.t()}
  def classify_target_cpu(val) when is_binary(val) do
    trimmed = String.trim(val)

    cond do
      trimmed == "" -> :default
      String.downcase(trimmed) == "native" -> :native
      true -> {:explicit, trimmed}
    end
  end

  def classify_target_cpu(_), do: :default

  @spec target_cpu(keyword()) :: String.t() | nil
  def target_cpu(opts \\ []) do
    raw = config_value(opts, :target_cpu, "DFM_TARGET_CPU")

    case classify_target_cpu_strict!(raw) do
      :native ->
        if cross_target?(opts) do
          raise ArgumentError,
                ":target_cpu \"native\" cannot be used when cross-compiling for #{target_triple(opts)}"
        end

        nil

      {:explicit, cpu} ->
        cpu

      :default ->
        nil
    end
  end

  @doc false
  @spec validate_target_features!(term()) :: String.t() | nil
  def validate_target_features!(nil), do: nil
  def validate_target_features!(""), do: nil

  def validate_target_features!(raw) when is_binary(raw) do
    cond do
      Regex.match?(~r/\A +\z/, raw) ->
        nil

      valid_target_flag_value?(raw, true) ->
        raw

      true ->
        raise ArgumentError,
              "invalid :target_features #{inspect(raw)}; expected comma-separated +/- lowercase feature tokens such as \"+m,+a,+f,+d,+c\""
    end
  end

  def validate_target_features!(other) do
    raise ArgumentError, "invalid :target_features option #{inspect(other)}; expected a string"
  end

  @spec target_features(keyword()) :: String.t() | nil
  def target_features(opts \\ []) do
    opts
    |> config_value(:target_features, "DFM_TARGET_FEATURES")
    |> validate_target_features!()
  end

  @spec effective_target(String.t(), [String.t()], :cpu | :gpu) ::
          {:ok, String.t()} | {:error, String.t()}
  def effective_target(mojo, target_flags, device \\ :cpu)
      when is_binary(mojo) and is_list(target_flags) and device in [:cpu, :gpu] do
    Coordinator.fetch_or_store({__MODULE__, :effective_target, device, mojo, target_flags}, fn ->
      args = ["build"] ++ target_flags ++ ["--print-effective-target"]

      env =
        if device == :gpu or
             Enum.any?(target_flags, &String.starts_with?(&1, "--target-accelerator")),
           do: build_env(:gpu),
           else: build_env(:cpu)

      {out, status} = System.cmd(mojo, args, stderr_to_stdout: true, env: env)

      if status == 0 do
        canonical =
          out
          |> String.split("\n", trim: true)
          |> Enum.map(&String.trim/1)
          |> Enum.filter(&String.starts_with?(&1, "--target-"))
          |> Enum.join("\n")

        if canonical == "" do
          {:skip,
           {:error,
            "mojo build --print-effective-target returned no --target-* lines: #{String.trim(out)}"}}
        else
          {:store, {:ok, canonical}}
        end
      else
        {:skip, {:error, "failed to query effective Mojo target: #{out}"}}
      end
    end)
  end

  @spec compile_shared_lib(String.t() | Mojo.t(), keyword()) ::
          {:ok,
           %{
             path: String.t(),
             cached: boolean(),
             hash: String.t(),
             env_key: String.t() | nil,
             runtime_dir: String.t(),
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
    device = Keyword.get(opts, :device, :cpu)

    force? =
      Keyword.get(opts, :force, false) or (is_map(aot_ctx) and Map.get(aot_ctx, :force, false))

    source_origins = Keyword.get(opts, :source_origins, [])

    opts =
      if is_map(aot_ctx) do
        opts
        |> maybe_put_new_opt(:target_accelerator, Map.get(aot_ctx, :target_accelerator))
        |> maybe_put_new_opt(:target_triple, Map.get(aot_ctx, :target_triple))
        |> maybe_put_new_opt(:target_cpu, Map.get(aot_ctx, :target_cpu))
        |> maybe_put_new_opt(:target_features, Map.get(aot_ctx, :target_features))
        |> maybe_put_new_opt(:target_abi, Map.get(aot_ctx, :target_abi))
        |> maybe_put_new_opt(:cross_cc, Map.get(aot_ctx, :cross_cc))
      else
        opts
      end

    if is_nil(aot_ctx) and not force? do
      case lookup_precompiled(device, source, opts) do
        {:ok, prebuilt} ->
          {:ok, prebuilt}

        {:error, reason} ->
          {:error, reason}

        :miss ->
          do_compile_shared_lib(source, device, force?, source_origins, aot_ctx, opts)
      end
    else
      do_compile_shared_lib(source, device, force?, source_origins, aot_ctx, opts)
    end
  end

  @spec compile_private_fallback(String.t() | Mojo.t(), keyword(), String.t()) ::
          {:ok, map()} | {:error, String.t()}
  def compile_private_fallback(source, opts \\ [], reason \\ "shared library load failed")

  def compile_private_fallback(%Mojo{} = mojo, opts, reason) do
    opts = Keyword.update(opts, :source_origins, [mojo], &[mojo | &1])
    compile_private_fallback(mojo.code, opts, reason)
  end

  def compile_private_fallback(source, opts, reason) when is_binary(source) do
    device = Keyword.get(opts, :device, :cpu)
    source_origins = Keyword.get(opts, :source_origins, [])
    t_triple = target_triple(opts)

    if cross_target?(target_triple: t_triple) do
      {:error,
       "cross-compilation target #{t_triple} cannot use host private fallback; " <>
         "use DarkFlameMaster.AOT.precompile/2 or `mix dfm.compile --target-triple #{t_triple}`"}
    else
      with {:ok, mojo} <- find_mojo(opts),
           {:ok, version} <- mojo_version(opts),
           :ok <- validate_mojo_version(version, mojo),
           {:ok, env_key, _rt_sha} <- compute_env_key_with_sha(mojo, version, t_triple) do
        {:ok, semver} = parse_semver(version)
        accel = target_accelerator(device, mojo, opts)
        raw_cpu = config_value(opts, :target_cpu, "DFM_TARGET_CPU")
        t_cpu_base = target_cpu(opts)

        t_cpu =
          if is_nil(t_cpu_base) and is_nil(t_triple) and host_arch_atom() == :riscv64 and
               classify_target_cpu_strict!(raw_cpu) == :default do
            Hardware.riscv64_host_target_cpu()
          else
            t_cpu_base
          end

        t_abi = target_abi(opts, t_triple)
        t_feats = effective_target_features(opts, t_triple, t_cpu, t_abi)

        with {:ok, target_flags, eff_target} <-
               resolve_target_flags_and_effective_target(
                 mojo,
                 device,
                 t_triple,
                 t_cpu,
                 t_feats,
                 t_abi,
                 accel,
                 semver
               ) do
          hash = compute_artifact_hash(env_key, device, eff_target, target_flags, source)

          fallback_compile_private(
            hash,
            env_key,
            mojo,
            source,
            device,
            target_flags,
            source_origins,
            reason
          )
        end
      end
    end
  end

  defp maybe_put_new_opt(opts, _key, nil), do: opts
  defp maybe_put_new_opt(opts, _key, ""), do: opts
  defp maybe_put_new_opt(opts, key, val), do: Keyword.put_new(opts, key, val)

  defp compute_artifact_hash(
         env_key,
         device,
         eff_target,
         target_flags,
         source,
         cross_linker_cache_id \\ nil
       ) do
    eff_for_hash = effective_target_for_hash(device, eff_target)
    normalized_flags = target_flags ++ base_rpath_flags()

    payload =
      if is_nil(cross_linker_cache_id) do
        {@cache_schema, @nif_abi, env_key, device, eff_for_hash, normalized_flags, source}
      else
        {@cache_schema, @nif_abi, env_key, device, eff_for_hash, normalized_flags, source,
         cross_linker_cache_id}
      end

    :crypto.hash(:sha256, :erlang.term_to_binary(payload))
    |> Base.encode16(case: :lower)
    |> binary_part(0, 24)
  end

  defp effective_target_for_hash(:cpu, eff_target) do
    eff_target
    |> String.split("\n", trim: true)
    |> Enum.reject(&String.starts_with?(&1, "--target-accelerator"))
    |> Enum.join("\n")
  end

  defp effective_target_for_hash(:gpu, eff_target), do: eff_target

  defp do_compile_shared_lib(source, device, force?, source_origins, aot_ctx, opts) do
    resolved_aot? = is_map(aot_ctx) and Map.get(aot_ctx, :resolved_targets?, false) == true

    t_triple =
      if resolved_aot? do
        Map.get(aot_ctx, :target_triple)
      else
        target_triple(opts)
      end

    cross? = cross_target?(target_triple: t_triple)
    target_arch = target_triple_arch(t_triple)

    cond do
      cross? and is_nil(aot_ctx) ->
        {:error,
         "cross-compilation target #{t_triple} cannot be loaded on host #{host_os_arch_abi()}; " <>
           "use DarkFlameMaster.AOT.precompile/2 or `mix dfm.compile --target-triple #{t_triple}`"}

      cross? and device != :cpu ->
        {:error,
         "cross-AOT target #{t_triple} only supports standalone CPU kernels (got device: #{inspect(device)})"}

      cross? and target_triple_os(t_triple) != :linux ->
        {:error,
         "cross-AOT standalone linking is currently supported only for Linux ELF targets (got #{t_triple})"}

      true ->
        {t_cpu, t_abi, t_feats, t_cross_cc} =
          if resolved_aot? do
            {
              Map.get(aot_ctx, :target_cpu),
              Map.get(aot_ctx, :target_abi),
              Map.get(aot_ctx, :target_features),
              Map.get(aot_ctx, :cross_cc)
            }
          else
            raw_cpu = config_value(opts, :target_cpu, "DFM_TARGET_CPU")
            t_cpu_base = target_cpu(opts)

            cpu =
              if is_nil(t_cpu_base) and is_nil(aot_ctx) and not cross? and is_nil(t_triple) and
                   host_arch_atom() == :riscv64 and
                   classify_target_cpu_strict!(raw_cpu) == :default do
                Hardware.riscv64_host_target_cpu()
              else
                t_cpu_base
              end

            abi = target_abi(opts, t_triple)

            {
              cpu,
              abi,
              effective_target_features(opts, t_triple, cpu, abi),
              cross_cc(opts)
            }
          end

        with {:ok, mojo} <- find_mojo(opts),
             {:ok, version} <- mojo_version(opts),
             :ok <- validate_mojo_version(version, mojo),
             {:ok, cross_linker} <-
               if(cross?,
                 do: resolve_cross_linker(t_triple, target_arch, t_cross_cc, mojo),
                 else: {:ok, nil}
               ),
             {:ok, env_key, rt_sha256} <- compute_env_key_with_sha(mojo, version, t_triple) do
          {:ok, semver} = parse_semver(version)
          accel = target_accelerator(device, mojo, opts)

          with {:ok, target_flags, eff_target} <-
                 resolve_target_flags_and_effective_target(
                   mojo,
                   device,
                   t_triple,
                   t_cpu,
                   t_feats,
                   t_abi,
                   accel,
                   semver
                 ) do
            {root_dir, root_kind} = resolve_cache_root(opts)

            dest_dir =
              cond do
                is_map(aot_ctx) -> Path.expand(aot_ctx.output_dir)
                force? -> Path.join(node_private_cache_dir(), env_key)
                true -> Path.join(root_dir, env_key)
              end

            with :ok <- maybe_check_aot_runtime_freshness(aot_ctx, dest_dir, rt_sha256, cross?) do
              if root_kind == :default_private and is_nil(aot_ctx) and not force? do
                validate_private_tree!(root_dir, dest_dir)
              end

              dest_kind =
                cond do
                  is_map(aot_ctx) -> :explicit
                  force? -> :default_private
                  true -> root_kind
                end

              effective_root =
                cond do
                  is_map(aot_ctx) -> dest_dir
                  force? -> node_private_cache_dir()
                  true -> root_dir
                end

              cross_linker_cache_id = cross_linker_cache_identity(cross_linker)

              hash =
                compute_artifact_hash(
                  env_key,
                  device,
                  eff_target,
                  target_flags,
                  source,
                  cross_linker_cache_id
                )

              ext = shared_lib_ext_for_target(t_triple)

              lib_filename =
                if is_nil(aot_ctx) and force? do
                  "libdfm_#{hash}_#{random_hex(8)}#{ext}"
                else
                  "libdfm_#{hash}#{ext}"
                end

              src_path = Path.join(dest_dir, "dfm_#{hash}.mojo")
              lib_path = Path.join(dest_dir, lib_filename)

              job = %{
                dest_dir: dest_dir,
                dest_kind: dest_kind,
                root_dir: effective_root,
                lib_path: lib_path,
                lib_filename: lib_filename,
                src_path: src_path,
                hash: hash,
                env_key: env_key,
                mojo: mojo,
                mojo_version: version,
                source: source,
                device: device,
                target_flags: target_flags,
                target_triple: t_triple,
                target_abi: t_abi,
                target_arch: target_arch,
                cross?: cross?,
                cross_cc: t_cross_cc,
                cross_linker: cross_linker,
                strict_undef_allowlist?: match?({:lld, _, _, _}, cross_linker),
                cache_opts: Keyword.take(opts, [:cache_dir]),
                source_origins: source_origins,
                aot_ctx: aot_ctx,
                force?: force?,
                allow_private_fallback?: is_nil(aot_ctx) and not force? and not cross?
              }

              build_result =
                if not force? and File.regular?(lib_path) do
                  handle_existing_cache_entry(job)
                else
                  compile_and_publish(job)
                end

              with {:ok, result} <- build_result do
                if is_map(aot_ctx) do
                  standalone? = Map.get(result, :standalone, false)

                  rt_meta_res =
                    if standalone? do
                      {:ok, nil, nil}
                    else
                      with {:ok, staged_sha256, _paths} <- resolve_complete_runtime_libs(dest_dir) do
                        {:ok, binary_part(staged_sha256, 0, 8), staged_sha256}
                      end
                    end

                  abi_res =
                    if cross? do
                      cross_os_arch_abi_checked(t_triple, result.path)
                    else
                      {:ok, host_os_arch_abi()}
                    end

                  with {:ok, rt_sha8, staged_sha256} <- rt_meta_res,
                       {:ok, manifest_os_arch_abi} <- abi_res do
                    eff_feats = Hardware.extract_required_cpu_features(eff_target, target_arch)

                    eff_constraints =
                      Hardware.extract_required_cpu_constraints(eff_target, target_arch)

                    attr_req_res =
                      if target_arch == :riscv64 do
                        case extract_elf64_riscv_arch_requirements(result.path) do
                          {:ok, {attr_feats, attr_constraints}} ->
                            {:ok,
                             {
                               Enum.uniq(eff_feats ++ attr_feats) |> Enum.sort(),
                               Hardware.merge_riscv64_constraints(
                                 eff_constraints,
                                 attr_constraints
                               )
                             }}

                          :none ->
                            {:error,
                             "RISC-V AOT binary #{result.path} is missing required .riscv.attributes / PT_RISCV_ATTRIBUTES Tag_RISCV_arch metadata"}

                          {:error, reason} ->
                            {:error,
                             "invalid .riscv.attributes metadata in RISC-V AOT binary #{result.path}: #{reason}"}
                        end
                      else
                        {:ok, {eff_feats, eff_constraints}}
                      end

                    with {:ok, {req_feats, req_constraints}} <- attr_req_res do
                      entry =
                        build_manifest_entry(
                          device,
                          source,
                          result.path,
                          semver,
                          apple_fallback_gpu?(opts),
                          %{
                            env_key: env_key,
                            os_arch_abi: manifest_os_arch_abi,
                            standalone: standalone?,
                            runtime_sha8: rt_sha8,
                            runtime_sha256: staged_sha256,
                            effective_target: eff_target,
                            target_flags: target_flags,
                            native_host_cpu: Map.get(aot_ctx, :native_host_cpu, false),
                            apple_metal4_mma:
                              device == :gpu and
                                String.contains?(source, "_mma_apple_transposable("),
                            required_cpu_features: req_feats,
                            required_cpu_constraints: req_constraints
                          }
                        )

                      case record_aot_manifest_entry(aot_ctx, dest_dir, entry) do
                        :ok -> {:ok, result}
                        {:error, _} = err -> err
                      end
                    end
                  end
                else
                  {:ok, result}
                end
              end
            end
          end
        end
    end
  end

  defp record_aot_manifest_entry(aot_ctx, dest_dir, entry) do
    case Map.get(aot_ctx, :manifest_bag) do
      bag when not is_nil(bag) ->
        case :ets.lookup(bag, entry.key) do
          [{_, prev}] ->
            same_target? =
              prev.filename == entry.filename and
                prev.meta.target_flags == entry.meta.target_flags and
                prev.meta.effective_target == entry.meta.effective_target and
                prev.meta.os_arch_abi == entry.meta.os_arch_abi

            if same_target? do
              :ok
            else
              {:error,
               "conflicting AOT entries for kernel #{entry.key} in #{dest_dir}: " <>
                 "target_flags #{inspect(prev.meta.target_flags)} vs #{inspect(entry.meta.target_flags)}"}
            end

          [] ->
            :ets.insert(bag, {entry.key, entry})
            :ok
        end

      nil ->
        write_manifest_batch!(dest_dir, [entry])
        :ok
    end
  end

  defp cross_linker_cache_identity(nil), do: nil

  defp cross_linker_cache_identity({:cc, cmd, base_args}),
    do: {:cc, cmd, file_stat_fingerprint(cmd), base_args}

  defp cross_linker_cache_identity({:lld, cmd, prefix, extra}),
    do: {:lld, cmd, file_stat_fingerprint(cmd), prefix, extra, @rv64_half_builtins_rev}

  defp file_stat_fingerprint(path) when is_binary(path) do
    case File.stat(path, time: :posix) do
      {:ok, %File.Stat{size: size, mtime: mtime}} -> {size, mtime}
      _ -> nil
    end
  end

  defp maybe_check_aot_runtime_freshness(nil, _dest_dir, _expected_sha256, _cross?), do: :ok

  defp maybe_check_aot_runtime_freshness(%{}, dest_dir, _expected_sha256, true) do
    if runtime_dir_sha256(dest_dir) != :miss or any_runtime_lib_file?(dest_dir) do
      {:error,
       "cross-AOT output directory #{dest_dir} contains existing host Mojo runtime libraries; " <>
         "re-run with `mix dfm.compile --clean` or use a dedicated output directory"}
    else
      :ok
    end
  end

  defp maybe_check_aot_runtime_freshness(%{}, dest_dir, expected_sha256, false) do
    case runtime_dir_sha256(dest_dir) do
      :miss ->
        :ok

      {:ok, ^expected_sha256} ->
        :ok

      {:ok, existing_sha256} ->
        {:error,
         "AOT output directory #{dest_dir} contains stale Mojo runtime libraries " <>
           "(staged sha8=#{String.slice(existing_sha256, 0, 8)}, active toolchain sha8=#{String.slice(expected_sha256, 0, 8)}); " <>
           "re-run with `mix dfm.compile --clean`"}

      {:incomplete, missing} ->
        {:error,
         "AOT output directory #{dest_dir} contains incomplete Mojo runtime libraries " <>
           "(missing #{Enum.join(missing, ", ")}); re-run with `mix dfm.compile --clean`"}
    end
  end

  defp handle_existing_cache_entry(job) do
    valid? = valid_shared_lib_binary?(job.lib_path)
    standalone? = job.device == :cpu and valid? and verify_built_standalone?(job.lib_path, job)

    cond do
      standalone? ->
        {:ok,
         %{
           path: job.lib_path,
           cached: true,
           standalone: true,
           hash: job.hash,
           env_key: job.env_key,
           runtime_dir: job.dest_dir,
           source_path: if(File.regular?(job.src_path), do: job.src_path, else: nil)
         }}

      Map.get(job, :cross?, false) ->
        compile_and_publish(%{
          job
          | dest_kind: :explicit,
            root_dir: job.dest_dir,
            lib_filename: Path.basename(job.lib_path),
            force?: true,
            allow_private_fallback?: false
        })

      valid? and runtime_libs_present?(job.dest_dir, job.mojo) ->
        {:ok,
         %{
           path: job.lib_path,
           cached: true,
           standalone: false,
           hash: job.hash,
           env_key: job.env_key,
           runtime_dir: job.dest_dir,
           source_path: if(File.regular?(job.src_path), do: job.src_path, else: nil)
         }}

      valid? ->
        case safe_stage_runtime_libs(job.dest_dir, job.mojo) do
          :ok ->
            if runtime_libs_present?(job.dest_dir, job.mojo) do
              {:ok,
               %{
                 path: job.lib_path,
                 cached: true,
                 standalone: false,
                 hash: job.hash,
                 env_key: job.env_key,
                 runtime_dir: job.dest_dir,
                 source_path: if(File.regular?(job.src_path), do: job.src_path, else: nil)
               }}
            else
              fallback_or_aot_error(
                job,
                "staged Mojo runtime libraries remain invalid in #{job.dest_dir}"
              )
            end

          {:error, reason} ->
            fallback_or_aot_error(
              job,
              "staged Mojo runtime libraries unavailable in #{job.dest_dir} (#{reason})"
            )
        end

      true ->
        if is_map(job.aot_ctx) do
          compile_and_publish(%{
            job
            | dest_kind: :explicit,
              root_dir: job.dest_dir,
              lib_filename: Path.basename(job.lib_path),
              force?: true,
              allow_private_fallback?: false
          })
        else
          fallback_compile_private(
            job.hash,
            job.env_key,
            job.mojo,
            job.source,
            job.device,
            job.target_flags,
            job.source_origins,
            "corrupt or truncated cached library #{job.lib_path}"
          )
        end
    end
  end

  defp fallback_or_aot_error(%{aot_ctx: %{}, dest_dir: dest_dir}, reason) do
    {:error, "failed to stage Mojo runtime libraries into AOT output_dir #{dest_dir}: #{reason}"}
  end

  defp fallback_or_aot_error(job, reason) do
    fallback_compile_private(
      job.hash,
      job.env_key,
      job.mojo,
      job.source,
      job.device,
      job.target_flags,
      job.source_origins,
      reason
    )
  end

  defp fallback_compile_private(
         hash,
         env_key,
         mojo,
         source,
         device,
         target_flags,
         source_origins,
         reason
       ) do
    Coordinator.cache_fetch_or_store({__MODULE__, :private_fallback, hash, device}, fn ->
      priv_root = node_private_cache_dir()
      priv_dir = Path.join(priv_root, env_key)
      lib_filename = "libdfm_#{hash}#{shared_lib_ext()}"
      lib_path = Path.join(priv_dir, lib_filename)
      src_path = Path.join(priv_dir, "dfm_#{hash}.mojo")

      priv_valid? = File.regular?(lib_path) and valid_shared_lib_binary?(lib_path)
      priv_standalone? = device == :cpu and priv_valid? and standalone_shared_lib?(lib_path)

      if priv_standalone? or (priv_valid? and runtime_libs_present?(priv_dir, mojo)) do
        {:store,
         {:ok,
          %{
            path: lib_path,
            cached: true,
            standalone: priv_standalone?,
            hash: hash,
            env_key: env_key,
            runtime_dir: priv_dir,
            source_path: if(File.regular?(src_path), do: src_path, else: nil),
            private_fallback: true
          }}}
      else
        Logger.warning(
          "DarkFlameMaster: #{reason}; recompiling into node-local private cache without modifying shared cache"
        )

        priv_job = %{
          dest_dir: priv_dir,
          dest_kind: :default_private,
          root_dir: priv_root,
          lib_path: lib_path,
          lib_filename: lib_filename,
          src_path: src_path,
          hash: hash,
          env_key: env_key,
          mojo: mojo,
          source: source,
          device: device,
          target_flags: target_flags,
          source_origins: source_origins,
          aot_ctx: nil,
          force?: false,
          allow_private_fallback?: false
        }

        case compile_and_publish(priv_job) do
          {:ok, res} ->
            {:store, {:ok, Map.put(res, :private_fallback, true)}}

          {:error, err} ->
            {:skip, {:error, err}}
        end
      end
    end)
  end

  defp compile_and_publish(job) do
    build_fn = fn ->
      existing_valid? =
        not job.force? and File.regular?(job.lib_path) and valid_shared_lib_binary?(job.lib_path)

      existing_standalone? =
        job.device == :cpu and existing_valid? and verify_built_standalone?(job.lib_path, job)

      if existing_standalone? or
           (not Map.get(job, :cross?, false) and existing_valid? and
              runtime_libs_present?(job.dest_dir, job.mojo)) do
        {:ok,
         %{
           path: job.lib_path,
           cached: true,
           standalone: existing_standalone?,
           hash: job.hash,
           env_key: job.env_key,
           runtime_dir: job.dest_dir,
           source_path: if(File.regular?(job.src_path), do: job.src_path, else: nil)
         }}
      else
        try do
          prepare_dest_and_build(job)
        rescue
          e in File.Error ->
            if job.allow_private_fallback? and e.reason in [:eacces, :erofs, :eperm] do
              try do
                fallback_compile_private(
                  job.hash,
                  job.env_key,
                  job.mojo,
                  job.source,
                  job.device,
                  job.target_flags,
                  job.source_origins,
                  "cache directory #{job.dest_dir} is not writable (#{inspect(e.reason)})"
                )
              rescue
                e2 in File.Error -> {:error, Exception.message(e2)}
              end
            else
              {:error, Exception.message(e)}
            end
        end
      end
    end

    Coordinator.single_flight({:compile_shared_lib, job.lib_path}, build_fn)
  end

  defp prepare_dest_and_build(job) do
    if job.dest_kind == :default_private do
      ensure_private_tree!(job.root_dir, job.dest_dir)
    else
      ensure_writable_dir!(job.dest_dir, job.dest_kind)
    end

    tmp_root = Path.join(job.dest_dir, ".tmp")
    File.mkdir_p!(tmp_root)
    maybe_sweep_orphan_tmp(tmp_root)

    work_dir = Path.join(tmp_root, random_hex(16))
    File.mkdir_p!(work_dir)
    work_src = Path.join(work_dir, "kernel.mojo")
    work_lib = Path.join(work_dir, job.lib_filename)

    try do
      File.write!(work_src, job.source)
      env = build_env(job.device, work_dir)

      case CrossLink.maybe_build_standalone_cpu_shared_lib(job, work_src, work_lib, work_dir, env) do
        {:ok, :standalone} ->
          publish_built_library(job, work_src, work_lib, true)

        {:mojo_error, output, status} ->
          {:error, format_mojo_build_error(job, work_src, output, status)}

        {:cross_error, reason} ->
          {:error, reason}

        :fallback ->
          linker_args = rpath_and_install_name_args(job.lib_filename)

          args =
            ["build", work_src, "--emit", "shared-lib"] ++
              job.target_flags ++ linker_args ++ ["-o", work_lib]

          {output, status} = System.cmd(job.mojo, args, env: env, stderr_to_stdout: true)

          if status == 0 do
            case safe_stage_runtime_libs(job.dest_dir, job.mojo) do
              :ok ->
                publish_built_library(job, work_src, work_lib, false)

              {:error, rt_reason} ->
                if job.allow_private_fallback? do
                  fallback_compile_private(
                    job.hash,
                    job.env_key,
                    job.mojo,
                    job.source,
                    job.device,
                    job.target_flags,
                    job.source_origins,
                    "failed to stage Mojo runtime libraries in #{job.dest_dir} (#{rt_reason})"
                  )
                else
                  {:error,
                   "failed to stage Mojo runtime libraries in #{job.dest_dir}: #{rt_reason}"}
                end
            end
          else
            {:error, format_mojo_build_error(job, work_src, output, status)}
          end
      end
    after
      File.rm_rf(work_dir)
    end
  end

  defp publish_built_library(job, work_src, work_lib, standalone?) do
    {published_path, pub_status} =
      if is_map(job.aot_ctx) and job.force? do
        sync_and_chmod_readonly!(work_lib)
        File.rename!(work_lib, job.lib_path)
        {job.lib_path, :published}
      else
        sync_and_chmod_readonly!(work_lib)
        status_atom = publish_immutable!(work_lib, job.lib_path)
        {job.lib_path, status_atom}
      end

    if is_nil(job.aot_ctx) and not job.force? do
      publish_immutable_best_effort(work_src, job.src_path)
    end

    if pub_status == :existing and not valid_shared_lib_binary?(published_path) do
      if job.allow_private_fallback? do
        fallback_compile_private(
          job.hash,
          job.env_key,
          job.mojo,
          job.source,
          job.device,
          job.target_flags,
          job.source_origins,
          "concurrently published shared library #{published_path} failed integrity check"
        )
      else
        {:error, "published shared library #{published_path} failed integrity check"}
      end
    else
      effective_standalone? =
        job.device == :cpu and
          if(pub_status == :existing,
            do: verify_built_standalone?(published_path, job),
            else: standalone?
          )

      if Map.get(job, :cross?, false) and not effective_standalone? do
        {:error,
         "concurrently published cross-AOT shared library #{published_path} failed standalone verification"}
      else
        rt_ok =
          if standalone? and not effective_standalone? and
               not runtime_libs_present?(job.dest_dir, job.mojo) do
            safe_stage_runtime_libs(job.dest_dir, job.mojo)
          else
            :ok
          end

        case rt_ok do
          :ok ->
            {:ok,
             %{
               path: published_path,
               cached: pub_status == :existing,
               standalone: effective_standalone?,
               hash: job.hash,
               env_key: job.env_key,
               runtime_dir: job.dest_dir,
               source_path:
                 if(is_nil(job.aot_ctx) and File.regular?(job.src_path),
                   do: job.src_path,
                   else: nil
                 )
             }}

          {:error, rt_reason} ->
            fallback_or_aot_error(
              job,
              "staged Mojo runtime libraries unavailable in #{job.dest_dir} (#{rt_reason})"
            )
        end
      end
    end
  end

  defp format_mojo_build_error(job, work_src, output, status) do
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
      case job.source_origins do
        [] ->
          output

        origins ->
          mappings = Mojo.locate_mappings(job.source, origins)
          Mojo.map_error_lines(output, job.source, work_src, mappings)
      end

    "mojo build failed (status #{status}):\n#{mapped_output}#{hint}"
  end

  defp verify_built_standalone?(path, %{cross?: true} = job) do
    match?(
      :ok,
      verify_elf64_standalone_binary(path,
        expected_arch: Map.get(job, :target_arch),
        expected_abi: Map.get(job, :target_abi),
        expected_libc_env: expected_linux_libc_env(Map.get(job, :target_triple)),
        strict_undef_allowlist: Map.get(job, :strict_undef_allowlist?, false),
        require_riscv_attributes: Map.get(job, :target_arch) == :riscv64
      )
    )
  end

  defp verify_built_standalone?(path, _job), do: standalone_shared_lib?(path)

  @doc false
  defdelegate validate_cross_cc_for_preflight!(triple, explicit_cross_cc), to: CrossLink

  @doc false
  defdelegate resolve_cross_linker(triple, arch, explicit_cross_cc, mojo \\ nil),
    to: CrossLink

  @doc false
  defdelegate find_mojo_bundled_lld(mojo), to: CrossLink

  @doc false
  defdelegate rv64_half_builtins_mojo_source(), to: CrossLink

  @doc false
  defdelegate valid_rv64_builtins_obj?(obj_path, expected_abi_flag), to: Elf

  @doc false
  @spec verify_elf64_standalone_binary(String.t(), keyword()) :: :ok | {:error, String.t()}
  defdelegate verify_elf64_standalone_binary(path, opts \\ []), to: Elf

  @doc false
  @spec extract_elf64_min_glibc_version(String.t() | nil) ::
          {:ok, {non_neg_integer(), non_neg_integer()}} | :none | {:error, String.t()}
  defdelegate extract_elf64_min_glibc_version(path), to: Elf

  @doc false
  @spec extract_elf64_riscv_arch_string(String.t()) ::
          {:ok, String.t()} | :none | {:error, String.t()}
  defdelegate extract_elf64_riscv_arch_string(path), to: Elf

  @doc false
  @spec extract_elf64_riscv_arch_requirements(String.t()) ::
          {:ok, [atom()]} | :none | {:error, String.t()}
  defdelegate extract_elf64_riscv_arch_requirements(path), to: Elf

  @doc false
  def ensure_private_tree!(root_dir, target_dir) do
    ensure_private_dir!(root_dir)

    if target_dir != root_dir do
      rel = Path.relative_to(target_dir, root_dir)

      if rel != target_dir do
        rel
        |> Path.split()
        |> Enum.reduce(root_dir, fn seg, acc ->
          cur = Path.join(acc, seg)
          ensure_private_dir!(cur)
          cur
        end)
      else
        ensure_private_dir!(target_dir)
      end
    end

    :ok
  end

  # Workaround for Mojo 1.3.x LLVM ISel crash on x86_64 CPUs with avxneconvert without avx512vl
  # (Intel Arrow Lake / Lunar Lake / Sierra Forest): https://github.com/modular/modular/issues/7964
  @avxneconvert_without_avx512vl_cpus MapSet.new([
                                        "arrowlake",
                                        "arrowlake-s",
                                        "lunarlake",
                                        "sierraforest",
                                        "grandridge",
                                        "clearwaterforest",
                                        "pantherlake"
                                      ])

  @doc false
  @spec guard_avxneconvert_features(
          String.t() | nil,
          String.t() | nil,
          {non_neg_integer(), non_neg_integer()},
          {:ok, map()} | :error
        ) :: String.t() | nil
  def guard_avxneconvert_features(t_cpu, t_feats, {1, 3}, host_topo) do
    if features_disable_avxneconvert?(t_feats) do
      t_feats
    else
      known_cpu? =
        is_binary(t_cpu) and
          MapSet.member?(@avxneconvert_without_avx512vl_cpus, String.downcase(String.trim(t_cpu)))

      host_needs_guard? =
        is_nil(t_cpu) and host_topology_avxneconvert_without_avx512vl?(host_topo)

      explicit_needs_guard? = features_enable_avxneconvert_without_avx512vl?(t_feats)

      if known_cpu? or host_needs_guard? or explicit_needs_guard? do
        append_disable_avxneconvert(t_feats)
      else
        t_feats
      end
    end
  end

  def guard_avxneconvert_features(_t_cpu, t_feats, _semver, _host_topo), do: t_feats

  @doc false
  def resolve_target_flags_and_effective_target(
        mojo,
        device,
        t_triple,
        t_cpu,
        t_feats,
        t_abi,
        accel,
        semver
      ) do
    guarded_feats =
      if device == :cpu and target_triple_arch(t_triple) == :x86_64 do
        host_topo =
          if cross_target?(target_triple: t_triple), do: :error, else: Hardware.cpu_topology()

        guard_avxneconvert_features(t_cpu, t_feats, semver, host_topo)
      else
        t_feats
      end

    initial_flags = build_target_flags(t_triple, t_cpu, guarded_feats, t_abi, accel)

    with {:ok, eff_target} <- effective_target(mojo, initial_flags, device) do
      if device == :cpu and match?({1, 3}, semver) and
           not features_disable_avxneconvert?(guarded_feats) and
           effective_target_needs_avxneconvert_guard?(eff_target) do
        retry_feats = append_disable_avxneconvert(guarded_feats)
        retry_flags = build_target_flags(t_triple, t_cpu, retry_feats, t_abi, accel)

        with {:ok, retry_eff} <- effective_target(mojo, retry_flags, device) do
          {:ok, retry_flags, retry_eff}
        end
      else
        {:ok, initial_flags, eff_target}
      end
    end
  end

  defp append_disable_avxneconvert(nil), do: "-avxneconvert"
  defp append_disable_avxneconvert(""), do: "-avxneconvert"

  defp append_disable_avxneconvert(feats) when is_binary(feats) do
    if features_disable_avxneconvert?(feats), do: feats, else: feats <> ",-avxneconvert"
  end

  defp parse_avxneconvert_tokens(feats) when is_binary(feats) do
    feats
    |> String.split(",", trim: true)
    |> Enum.map(&String.downcase(String.trim(&1)))
  end

  defp parse_avxneconvert_tokens(_), do: []

  defp last_feature_state(tokens, feat_name) when is_list(tokens) and is_binary(feat_name) do
    enable_tok = "+" <> feat_name
    disable_tok = "-" <> feat_name

    Enum.reduce(tokens, :unset, fn
      ^enable_tok, _acc -> :enabled
      ^disable_tok, _acc -> :disabled
      _, acc -> acc
    end)
  end

  defp features_disable_avxneconvert?(feats) when is_binary(feats) do
    last_feature_state(parse_avxneconvert_tokens(feats), "avxneconvert") == :disabled
  end

  defp features_disable_avxneconvert?(_), do: false

  defp features_enable_avxneconvert_without_avx512vl?(feats) when is_binary(feats) do
    tokens = parse_avxneconvert_tokens(feats)

    last_feature_state(tokens, "avxneconvert") == :enabled and
      last_feature_state(tokens, "avx512vl") != :enabled
  end

  defp features_enable_avxneconvert_without_avx512vl?(_), do: false

  defp host_topology_avxneconvert_without_avx512vl?(
         {:ok, %{host: %{arch: arch}, isa: %{features: feats}}}
       )
       when arch in [:x86_64, "x86_64"] and is_list(feats) do
    :avx_ne_convert in feats and :avx512vl not in feats
  end

  defp host_topology_avxneconvert_without_avx512vl?(_), do: false

  defp effective_target_needs_avxneconvert_guard?(eff_target) when is_binary(eff_target) do
    lines = eff_target |> String.split("\n", trim: true) |> Enum.map(&String.trim/1)

    x86_64? =
      Enum.any?(lines, fn line ->
        String.starts_with?(line, "--target-triple") and String.contains?(line, "x86_64")
      end)

    if x86_64? do
      tokens =
        lines
        |> Enum.filter(&String.starts_with?(&1, "--target-features"))
        |> Enum.flat_map(fn line ->
          line
          |> String.replace_prefix("--target-features", "")
          |> String.trim()
          |> String.trim_leading("=")
          |> parse_avxneconvert_tokens()
        end)

      last_feature_state(tokens, "avxneconvert") == :enabled and
        last_feature_state(tokens, "avx512vl") != :enabled
    else
      false
    end
  end

  defp effective_target_needs_avxneconvert_guard?(_), do: false

  defp build_target_flags(t_triple, t_cpu, t_feats, t_abi, accel) do
    []
    |> then(&if(t_triple, do: &1 ++ ["--target-triple", t_triple], else: &1))
    |> then(&if(t_cpu, do: &1 ++ ["--target-cpu", t_cpu], else: &1))
    |> then(&if(t_feats, do: &1 ++ ["--target-features", t_feats], else: &1))
    |> then(&if(t_abi, do: &1 ++ ["--target-abi", t_abi], else: &1))
    |> then(&if(accel, do: &1 ++ ["--target-accelerator", accel], else: &1))
  end

  defp compute_env_key(opts) do
    with {:ok, mojo} <- find_mojo(opts),
         {:ok, version} <- mojo_version(opts),
         {:ok, env_key, _rt_sha} <- compute_env_key_with_sha(mojo, version, target_triple(opts)) do
      {:ok, env_key}
    end
  end

  defp compute_env_key_with_sha(mojo, version, t_triple \\ nil) do
    cache_key =
      if is_nil(t_triple),
        do: {__MODULE__, :env_key, mojo, version},
        else: {__MODULE__, :env_key, mojo, version, t_triple}

    Coordinator.fetch_or_store(cache_key, fn ->
      {rt_sha256, rt_tag} =
        case locate_runtime_lib_dir(mojo) do
          {:ok, rt_dir} ->
            case runtime_dir_sha256(rt_dir) do
              {:ok, sha256} -> {sha256, binary_part(sha256, 0, 8)}
              _ -> {"nort", "nort"}
            end

          :error ->
            {"nort", "nort"}
        end

      mojo_tag = format_mojo_tag(version)
      os_arch_tag = target_env_os_arch_tag(t_triple)
      key = Path.join(["v#{@cache_schema}", os_arch_tag, "#{mojo_tag}-#{rt_tag}"])
      {:store, {:ok, key, rt_sha256}}
    end)
  end

  defp format_mojo_tag(version) do
    cleaned =
      version
      |> String.downcase()
      |> String.replace(~r/^mojo\s+/, "")
      |> String.replace(~r/[^a-z0-9._-]+/, "-")
      |> String.trim("-")

    "mojo-#{cleaned}"
  end

  defp resolve_complete_runtime_libs(dir) when is_binary(dir) do
    ext = shared_lib_ext()

    entries =
      Enum.flat_map(@runtime_lib_load_order, fn base ->
        required? = base in @core_runtime_lib_stems

        case runtime_lib_paths_for_stem(dir, base) do
          [] ->
            if required?, do: [{base, Path.join(dir, "#{base}#{ext}"), false}], else: []

          paths ->
            Enum.map(paths, fn path -> {base, path, valid_shared_lib_binary?(path)} end)
        end
      end)

    missing = for {_base, path, valid?} <- entries, not valid?, do: Path.basename(path)

    if missing != [] do
      {:error,
       "incomplete or invalid Mojo runtime libraries in #{dir}: missing #{Enum.join(missing, ", ")}"}
    else
      stat_results =
        Enum.map(entries, fn {_base, path, true} ->
          case File.stat(path, time: :posix) do
            {:ok, %File.Stat{size: size, mtime: mtime, inode: inode}} ->
              {:ok, {Path.basename(path), size, mtime, inode}}

            {:error, reason} ->
              {:error, "failed to stat Mojo runtime library #{path}: #{inspect(reason)}"}
          end
        end)

      case Enum.find(stat_results, &match?({:error, _}, &1)) do
        {:error, msg} ->
          {:error, msg}

        nil ->
          stat_sig = Enum.map(stat_results, fn {:ok, sig} -> sig end)

          result =
            Coordinator.fetch_or_store({__MODULE__, :rt_dir_sha256, dir, stat_sig}, fn ->
              read_res =
                Enum.reduce_while(entries, {:ok, :crypto.hash_init(:sha256)}, fn {_base, path,
                                                                                  true},
                                                                                 {:ok, acc} ->
                  case File.read(path) do
                    {:ok, bin} ->
                      next =
                        acc
                        |> :crypto.hash_update(Path.basename(path))
                        |> :crypto.hash_update(<<0>>)
                        |> :crypto.hash_update(bin)

                      {:cont, {:ok, next}}

                    {:error, reason} ->
                      {:halt,
                       {:error, "failed to read Mojo runtime library #{path}: #{inspect(reason)}"}}
                  end
                end)

              case read_res do
                {:ok, ctx} ->
                  digest = ctx |> :crypto.hash_final() |> Base.encode16(case: :lower)
                  {:store, {:ok, digest}}

                {:error, _} = err ->
                  {:skip, err}
              end
            end)

          case result do
            {:ok, hash} -> {:ok, hash, Enum.map(entries, &elem(&1, 1))}
            {:error, msg} -> {:error, msg}
          end
      end
    end
  end

  defp runtime_dir_sha256(dir) when is_binary(dir) do
    ext = shared_lib_ext()

    present_any? =
      Enum.any?(@runtime_lib_load_order, fn base ->
        runtime_lib_paths_for_stem(dir, base) != []
      end)

    if not present_any? do
      :miss
    else
      case resolve_complete_runtime_libs(dir) do
        {:ok, sha256, _paths} ->
          {:ok, sha256}

        {:error, _} ->
          missing =
            Enum.flat_map(@runtime_lib_load_order, fn base ->
              case runtime_lib_paths_for_stem(dir, base) do
                [] ->
                  if base in @core_runtime_lib_stems, do: ["#{base}#{ext}"], else: []

                paths ->
                  for path <- paths, not valid_shared_lib_binary?(path), do: Path.basename(path)
              end
            end)

          {:incomplete, missing}
      end
    end
  end

  @spec check_source(Mojo.t(), :standalone | :gpu_kernel, keyword()) ::
          :ok | {:warn, String.t()} | {:error, String.t()}
  def check_source(%Mojo{} = mojo, mode, opts \\ [])
      when mode in [:standalone, :gpu_kernel] do
    cfg = Sigil.config(opts)
    device = if mode == :gpu_kernel, do: :gpu, else: :cpu

    if device in cfg.check do
      case find_mojo(opts) do
        {:error, reason} ->
          handle_missing_mojo(reason, cfg.on_missing_mojo)

        {:ok, mojo_bin} ->
          with {:ok, version} <- mojo_version(opts),
               :ok <- validate_mojo_version(version, mojo_bin) do
            run_frontend_check(mojo, mojo_bin, version, mode, device, cfg, opts)
          else
            {:error, reason} -> handle_check_failure(reason, cfg.on_error)
          end
      end
    else
      :ok
    end
  end

  defp run_frontend_check(mojo, mojo_bin, version, mode, device, cfg, opts) do
    base_prelude = if mode == :gpu_kernel, do: @gpu_check_prelude, else: ""
    extra_lines = Map.fetch!(cfg.prelude, device)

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

    {root_dir, root_kind} = resolve_cache_root(opts)

    env_path =
      case compute_env_key_with_sha(mojo_bin, version) do
        {:ok, env_key, _} -> Path.join(root_dir, env_key)
        _ -> Path.join([root_dir, "v#{@cache_schema}", host_os_arch_abi()])
      end

    checks_dir = Path.join(env_path, "checks")

    if root_kind == :default_private do
      validate_private_tree!(root_dir, checks_dir)
    end

    hash =
      :crypto.hash(:sha256, :erlang.term_to_binary({@cache_schema, version, mode, check_src}))
      |> Base.encode16(case: :lower)
      |> binary_part(0, 24)

    stamp_path = Path.join(checks_dir, "ok_#{hash}")

    if cfg.cache and File.regular?(stamp_path) do
      :ok
    else
      {work_base, can_cache?} = prepare_check_workspace(root_dir, root_kind, checks_dir)
      work_dir = Path.join(work_base, random_hex(16))
      File.mkdir_p!(work_dir)
      tmp_src = Path.join(work_dir, "chk.mojo")
      tmp_ll = Path.join(work_dir, "chk.ll")

      try do
        File.write!(tmp_src, check_src)
        env = build_env(device, work_dir)

        {output, status} =
          System.cmd(mojo_bin, ["build", "-O0", "--emit", "llvm", tmp_src, "-o", tmp_ll],
            env: env,
            stderr_to_stdout: true
          )

        if status == 0 do
          if cfg.cache and can_cache? do
            tmp_stamp = Path.join(work_dir, "ok_#{hash}")
            write_and_sync!(tmp_stamp, "")
            File.chmod!(tmp_stamp, 0o444)
            publish_immutable!(tmp_stamp, stamp_path)
          end

          :ok
        else
          mapped = Mojo.map_error_lines(output, check_src, tmp_src, [{mojo, start_line}])
          handle_check_failure(mapped, cfg.on_error)
        end
      after
        File.rm_rf(work_dir)
      end
    end
  end

  defp prepare_check_workspace(root_dir, root_kind, checks_dir) do
    try do
      if root_kind == :default_private do
        ensure_private_tree!(root_dir, checks_dir)
      end

      tmp_root = Path.join(checks_dir, ".tmp")
      File.mkdir_p!(tmp_root)
      {tmp_root, true}
    rescue
      File.Error ->
        fallback = Path.join(node_private_cache_dir(), "checks_tmp")
        File.mkdir_p!(fallback)
        {fallback, false}
    end
  end

  defp handle_check_failure(reason, :warn), do: {:warn, reason}
  defp handle_check_failure(reason, :raise), do: {:error, reason}

  defp handle_missing_mojo(_reason, :ignore), do: :ok
  defp handle_missing_mojo(reason, :warn), do: {:warn, reason}
  defp handle_missing_mojo(reason, :raise), do: {:error, reason}

  @doc false
  @spec explicit_target_accelerator(keyword()) :: String.t() | nil
  def explicit_target_accelerator(opts \\ []) do
    with :miss <- trimmed_nonblank(Keyword.get(opts, :target_accelerator)),
         :miss <- trimmed_nonblank(Application.get_env(:dark_flame_master, :target_accelerator)),
         :miss <- trimmed_nonblank(System.get_env("DFM_TARGET_ACCELERATOR")) do
      nil
    else
      {:ok, val} -> val
    end
  end

  defp trimmed_nonblank(val) when is_binary(val) do
    case String.trim(val) do
      "" -> :miss
      trimmed -> {:ok, trimmed}
    end
  end

  defp trimmed_nonblank(_), do: :miss

  @spec target_accelerator(:cpu | :gpu, String.t(), keyword()) :: String.t() | nil
  def target_accelerator(:cpu, _mojo, _opts), do: nil

  def target_accelerator(:gpu, mojo, opts) do
    case explicit_target_accelerator(opts) do
      val when is_binary(val) ->
        val

      nil ->
        case :os.type() do
          {:unix, :darwin} -> resolve_darwin_fallback_accelerator(mojo)
          _ -> nil
        end
    end
  end

  @spec apple_fallback_gpu?(keyword()) :: boolean()
  def apple_fallback_gpu?(opts \\ []) do
    cond do
      Keyword.has_key?(opts, :apple_fallback_gpu) and
          not is_nil(Keyword.get(opts, :apple_fallback_gpu)) ->
        Keyword.get(opts, :apple_fallback_gpu) == true

      is_binary(explicit_target_accelerator(opts)) ->
        false

      :os.type() == {:unix, :darwin} ->
        case find_mojo(opts) do
          {:ok, mojo} ->
            resolve_darwin_fallback_accelerator(mojo) != nil

          _ ->
            case precompiled_manifest(opts) do
              %{apple_fallback_gpu: fb} when is_boolean(fb) -> fb
              _ -> false
            end
        end

      true ->
        false
    end
  end

  @doc false
  @spec apple_metal4_mma_gpu?(keyword()) :: boolean()
  def apple_metal4_mma_gpu?(opts \\ []) do
    accel = explicit_target_accelerator(opts)

    cond do
      Keyword.has_key?(opts, :apple_metal4_mma) and
          not is_nil(Keyword.get(opts, :apple_metal4_mma)) ->
        Keyword.get(opts, :apple_metal4_mma) == true

      is_binary(accel) ->
        apple_metal4_mma_accel?(accel)

      :os.type() == {:unix, :darwin} ->
        if apple_fallback_gpu?(opts) do
          false
        else
          case find_mojo(opts) do
            {:ok, mojo} ->
              resolve_darwin_metal4_mma_gpu(mojo)

            _ ->
              case precompiled_manifest(opts) do
                %{apple_metal4_mma: mma} when is_boolean(mma) -> mma
                _ -> false
              end
          end
        end

      true ->
        false
    end
  end

  defp apple_metal4_mma_accel?(accel) when is_binary(accel) do
    Regex.match?(~r/\bapple[-:]m([5-9]|\d{2,})-metal4\b|\bapplegpu_g17s\b/i, accel)
  end

  defp env_disables_cuda_w4_mma? do
    case System.get_env("DFM_CUDA_W4_MMA") do
      val when is_binary(val) ->
        String.downcase(String.trim(val)) in ["0", "false", "off", "no"]

      _ ->
        false
    end
  end

  @doc false
  @spec cuda_sm80_mma_gpu?(keyword()) :: boolean()
  def cuda_sm80_mma_gpu?(opts \\ []) do
    accel = explicit_target_accelerator(opts)

    cond do
      Keyword.has_key?(opts, :cuda_w4_mma) and not is_nil(Keyword.get(opts, :cuda_w4_mma)) ->
        Keyword.get(opts, :cuda_w4_mma) == true

      Keyword.get(opts, :apple_metal4_mma) == true ->
        false

      is_binary(accel) ->
        not env_disables_cuda_w4_mma?() and nvidia_sm80_plus_accel?(accel)

      apple_metal4_mma_gpu?(opts) or apple_fallback_gpu?(opts) ->
        false

      env_disables_cuda_w4_mma?() ->
        false

      :os.type() == {:unix, :linux} ->
        host_supports_cuda_sm80_mma?()

      true ->
        false
    end
  end

  @doc false
  @spec cuda_sm90_gpu?(keyword()) :: boolean()
  def cuda_sm90_gpu?(opts \\ []) do
    case explicit_target_accelerator(opts) do
      accel when is_binary(accel) ->
        nvidia_sm90_accel?(accel)

      nil ->
        cond do
          apple_metal4_mma_gpu?(opts) or apple_fallback_gpu?(opts) ->
            false

          :os.type() == {:unix, :linux} ->
            host_is_cuda_sm90?()

          true ->
            false
        end
    end
  end

  @doc false
  @spec parse_nvidia_sm_version(String.t() | nil) :: integer() | nil
  def parse_nvidia_sm_version(accel) when is_binary(accel) do
    case Regex.run(
           ~r/^(?:nvidia:(?:sm_)?)?sm_([1-9]\d{1,2})[af]?$|^nvidia:([1-9]\d{1,2})[af]?$/i,
           String.trim(accel)
         ) do
      [_, sm_str] when sm_str != "" -> String.to_integer(sm_str)
      [_, "", num_str] when num_str != "" -> String.to_integer(num_str)
      _ -> nil
    end
  end

  def parse_nvidia_sm_version(_), do: nil

  defp nvidia_sm90_accel?(accel) when is_binary(accel) do
    parse_nvidia_sm_version(accel) == 90
  end

  @doc false
  @spec host_cuda_compute_caps() :: [{non_neg_integer(), non_neg_integer()}]
  def host_cuda_compute_caps do
    Coordinator.fetch_or_store({__MODULE__, :host_cuda_compute_caps}, fn ->
      caps =
        try do
          cvd = System.get_env("CUDA_VISIBLE_DEVICES")

          if cvd in ["", "-1"] do
            []
          else
            case System.find_executable("nvidia-smi") do
              nil ->
                []

              smi ->
                case System.cmd(smi, ["--query-gpu=compute_cap", "--format=csv,noheader"],
                       stderr_to_stdout: true
                     ) do
                  {out, 0} ->
                    out
                    |> String.split("\n", trim: true)
                    |> Enum.flat_map(fn line ->
                      case Regex.run(~r/^\s*(\d+)\.(\d+)\s*$/, line) do
                        [_, maj, min] -> [{String.to_integer(maj), String.to_integer(min)}]
                        _ -> []
                      end
                    end)

                  _ ->
                    []
                end
            end
          end
        rescue
          ErlangError -> []
        end

      {:store, caps}
    end)
  end

  defp host_is_cuda_sm90? do
    caps = host_cuda_compute_caps()
    caps != [] and Enum.all?(caps, fn {maj, min} -> maj == 9 and min == 0 end)
  end

  @doc false
  @spec host_cuda_uniform_sm_arch() :: String.t() | nil
  def host_cuda_uniform_sm_arch do
    case host_cuda_compute_caps() do
      [{maj, min} | rest] ->
        if Enum.all?(rest, &(&1 == {maj, min})) do
          "sm_#{maj * 10 + min}"
        else
          nil
        end

      [] ->
        nil
    end
  end

  defp nvidia_sm80_plus_accel?(accel) when is_binary(accel) do
    case parse_nvidia_sm_version(accel) do
      sm when is_integer(sm) -> sm >= 80
      nil -> false
    end
  end

  defp host_supports_cuda_sm80_mma? do
    caps = host_cuda_compute_caps()
    caps != [] and Enum.all?(caps, fn {maj, _min} -> maj >= 8 end)
  end

  defp host_supports_apple_metal4_mma? do
    Coordinator.fetch_or_store({__MODULE__, :host_apple_metal4_mma}, fn ->
      supported =
        try do
          case :os.type() do
            {:unix, :darwin} ->
              with {:ok, brand} <- darwin_cpu_brand(),
                   [_, gen_str] <- Regex.run(~r/Apple\s+M(\d+)/i, brand),
                   {gen, ""} when gen >= 5 <- Integer.parse(gen_str),
                   {:ok, macos_major} when macos_major >= 26 <- darwin_major_version() do
                true
              else
                _ -> false
              end

            _ ->
              false
          end
        rescue
          ErlangError -> false
        end

      {:store, supported}
    end)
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

  defp resolve_darwin_metal4_mma_gpu(mojo) do
    Coordinator.fetch_or_store({__MODULE__, :darwin_metal4_mma_gpu, mojo}, fn ->
      {:store, compute_darwin_metal4_mma_gpu(mojo)}
    end)
  end

  defp compute_darwin_metal4_mma_gpu(mojo) do
    with {:ok, brand} <- darwin_cpu_brand(),
         [_, gen_str] <- Regex.run(~r/Apple\s+M(\d+)/i, brand),
         {gen, ""} when gen >= 5 <- Integer.parse(gen_str),
         {:ok, macos_major} when macos_major >= 26 <- darwin_major_version(),
         {supported_out, 0} <-
           System.cmd(mojo, ["build", "--print-supported-accelerators"], stderr_to_stdout: true) do
      Regex.match?(~r/\bapple-m#{gen}-metal4\b/, supported_out)
    else
      _ -> false
    end
  rescue
    ErlangError -> false
  end

  defp compute_darwin_fallback_accelerator(mojo) do
    with {:ok, brand} <- darwin_cpu_brand(),
         {supported_out, 0} <-
           System.cmd(mojo, ["build", "--print-supported-accelerators"], stderr_to_stdout: true) do
      macos_major =
        case darwin_major_version() do
          {:ok, major} -> major
          :error -> 0
        end

      resolve_apple_silicon_fallback(brand, supported_out, macos_major)
    else
      _ -> nil
    end
  rescue
    ErlangError -> nil
  end

  defp darwin_cpu_brand do
    case Hardware.cpu_brand() do
      brand when is_binary(brand) and brand != "" ->
        {:ok, brand}

      _ ->
        case System.cmd("sysctl", ["-n", "machdep.cpu.brand_string"]) do
          {brand, 0} -> {:ok, String.trim(brand)}
          _ -> :error
        end
    end
  rescue
    ErlangError -> :error
  end

  @spec build_env(:cpu | :gpu, String.t() | nil) :: [{String.t(), String.t()}]
  def build_env(device, work_dir \\ nil) do
    dev_env =
      case {:os.type(), device} do
        {{:unix, :darwin}, :gpu} ->
          if System.get_env("DEVELOPER_DIR") not in [nil, ""] do
            []
          else
            case discover_xcode_developer_dir() do
              nil -> []
              dir -> [{"DEVELOPER_DIR", dir}]
            end
          end

        {{:unix, :linux}, :cpu} ->
          [
            {"ROCR_VISIBLE_DEVICES", ""},
            {"HIP_VISIBLE_DEVICES", ""},
            {"CUDA_VISIBLE_DEVICES", ""}
          ]

        _ ->
          []
      end

    home_env =
      if is_binary(work_dir) and not home_writable?() do
        mod_home = Path.join(work_dir, "modular_home")
        xdg_cache = Path.join(work_dir, "xdg_cache")
        File.mkdir_p!(mod_home)
        File.mkdir_p!(xdg_cache)

        []
        |> then(
          &if(System.get_env("MODULAR_HOME") in [nil, ""],
            do: [{"MODULAR_HOME", mod_home} | &1],
            else: &1
          )
        )
        |> then(
          &if(System.get_env("XDG_CACHE_HOME") in [nil, ""],
            do: [{"XDG_CACHE_HOME", xdg_cache} | &1],
            else: &1
          )
        )
      else
        []
      end

    dev_env ++ home_env
  end

  defp discover_xcode_developer_dir do
    Coordinator.fetch_or_store({__MODULE__, :xcode_developer_dir}, fn ->
      selected =
        try do
          case System.cmd("xcode-select", ["-p"], stderr_to_stdout: true) do
            {out, 0} -> String.trim(out)
            _ -> nil
          end
        rescue
          ErlangError -> nil
        end

      resolved =
        cond do
          is_binary(selected) and File.dir?(Path.join(selected, "Platforms/MacOSX.platform")) ->
            nil

          true ->
            Path.wildcard("/Applications/Xcode*.app/Contents/Developer")
            |> Enum.find(&File.dir?(Path.join(&1, "Platforms/MacOSX.platform")))
        end

      {:store, resolved}
    end)
  end

  defp home_writable? do
    case System.get_env("HOME") do
      home when is_binary(home) and home != "" ->
        case File.stat(home) do
          {:ok, %File.Stat{access: access}} when access in [:read_write, :write] -> true
          _ -> false
        end

      _ ->
        false
    end
  end

  ## Linker Args, Immutable Publish & Runtime Staging

  defp base_rpath_flags, do: rpath_and_install_name_args("<artifact>")

  defp rpath_and_install_name_args(lib_filename) do
    case :os.type() do
      {:unix, :darwin} ->
        [
          "-Xlinker",
          "-rpath",
          "-Xlinker",
          "@loader_path",
          "-Xlinker",
          "-install_name",
          "-Xlinker",
          "@loader_path/#{lib_filename}"
        ]

      {:unix, :linux} ->
        base = ["-Xlinker", "-rpath", "-Xlinker", "$ORIGIN"]

        if host_arch_atom() in [:aarch64, :riscv64] do
          base ++ ["-Xlinker", "-z", "-Xlinker", "max-page-size=65536"]
        else
          base
        end

      _ ->
        []
    end
  end

  defp safe_stage_runtime_libs(target_dir, mojo_path) do
    try do
      stage_runtime_libs!(target_dir, mojo_path)
      :ok
    rescue
      e in [File.Error, RuntimeError] -> {:error, Exception.message(e)}
    end
  end

  defp stage_runtime_libs!(target_dir, mojo_path) do
    run = fn ->
      case locate_runtime_lib_dir(mojo_path) do
        {:ok, rt_dir} ->
          ext = shared_lib_ext()

          for base <- @runtime_lib_load_order do
            required? = base in @core_runtime_lib_stems
            found = find_runtime_lib_path(rt_dir, base)

            cond do
              is_binary(found) ->
                real_src = resolve_symlink(found)
                staged_name = Path.basename(found)

                if is_binary(real_src) and valid_shared_lib_binary?(real_src) do
                  dst = Path.join(target_dir, staged_name)
                  copy_runtime_lib_immutable!(real_src, dst, target_dir)

                  real_base = Path.basename(real_src)

                  if ext == ".so" and real_base != staged_name do
                    alias_dst = Path.join(target_dir, real_base)
                    link_existing_immutable(dst, alias_dst)
                  end
                else
                  raise RuntimeError,
                        "invalid Mojo runtime library #{staged_name} under #{rt_dir}"
                end

              required? ->
                raise RuntimeError,
                      "required Mojo runtime library #{base}#{ext} not found under #{rt_dir}"

              true ->
                :ok
            end
          end

          :ok

        :error ->
          raise RuntimeError,
                "failed to locate Mojo runtime library directory for #{mojo_path}"
      end
    end

    Coordinator.single_flight({:stage_runtime_libs, target_dir}, run)
  end

  defp copy_runtime_lib_immutable!(src, dst, target_dir) do
    case inspect_shared_lib_binary(dst) do
      :valid ->
        :ok

      :invalid ->
        raise RuntimeError, "corrupt runtime library present at #{dst}"

      :missing ->
        tmp_root = Path.join(target_dir, ".tmp")
        File.mkdir_p!(tmp_root)
        tmp = Path.join(tmp_root, ".rt_#{Path.basename(dst)}_#{random_hex(16)}.tmp")

        try do
          File.cp!(src, tmp)
          File.chmod!(tmp, 0o600)
          sync_and_chmod_readonly!(tmp)
          publish_immutable!(tmp, dst)
        after
          File.rm(tmp)
        end

        unless valid_shared_lib_binary?(dst) do
          raise RuntimeError, "staged runtime library failed integrity check at #{dst}"
        end

        :ok
    end
  end

  defp link_existing_immutable(existing, alias_dst) do
    unless File.regular?(alias_dst) do
      _ = :file.make_link(existing, alias_dst)
      :ok
    end
  end

  defp sync_and_chmod_readonly!(path), do: sync_and_chmod_readonly_file!(path, 0o555)

  @doc false
  def sync_and_chmod_readonly_file!(path, mode) do
    case :file.open(path, [:read, :write, :raw]) do
      {:ok, fd} ->
        try do
          case :file.sync(fd) do
            :ok ->
              :ok

            {:error, reason} ->
              raise File.Error, reason: reason, action: "sync cache file", path: path
          end
        after
          :file.close(fd)
        end

      {:error, reason} ->
        raise File.Error, reason: reason, action: "open cache file for sync", path: path
    end

    File.chmod!(path, mode)
    :ok
  end

  defp write_and_sync!(path, content) do
    case :file.open(path, [:write, :binary, :raw]) do
      {:ok, fd} ->
        try do
          with :ok <- :file.write(fd, content),
               :ok <- :file.sync(fd) do
            :ok
          else
            {:error, reason} ->
              raise File.Error, reason: reason, action: "write and sync file", path: path
          end
        after
          :file.close(fd)
        end

      {:error, reason} ->
        raise File.Error, reason: reason, action: "open file for writing", path: path
    end
  end

  @doc false
  def publish_immutable!(tmp, dst) do
    case :file.make_link(tmp, dst) do
      :ok ->
        File.rm(tmp)
        :published

      {:error, :eexist} ->
        File.rm(tmp)
        :existing

      {:error, _other} ->
        if File.regular?(dst) do
          File.rm(tmp)
          :existing
        else
          case File.rename(tmp, dst) do
            :ok ->
              :published

            {:error, reason} ->
              File.rm(tmp)

              if File.regular?(dst) do
                :existing
              else
                raise File.Error,
                  reason: reason,
                  action: "publish immutable cache file",
                  path: dst
              end
          end
        end
    end
  end

  defp publish_immutable_best_effort(tmp, dst) do
    try do
      unless File.regular?(dst) do
        File.chmod(tmp, 0o444)
        publish_immutable!(tmp, dst)
      end
    rescue
      File.Error -> :ok
    end
  end

  defp maybe_sweep_orphan_tmp(tmp_root) do
    now = System.os_time(:second)

    case File.ls(tmp_root) do
      {:ok, entries} ->
        Enum.each(entries, fn entry ->
          path = Path.join(tmp_root, entry)

          case File.stat(path, time: :posix) do
            {:ok, %File.Stat{mtime: mtime}} when now - mtime > @orphan_tmp_max_age_sec ->
              File.rm_rf(path)

            _ ->
              :ok
          end
        end)

      {:error, _} ->
        :ok
    end
  end

  @doc false
  def random_hex(bytes) do
    :crypto.strong_rand_bytes(bytes) |> Base.encode16(case: :lower)
  end

  defp sanitize_path_segment(str) do
    str
    |> String.downcase()
    |> String.replace(~r/[^a-z0-9._-]+/, "_")
    |> String.trim("_")
  end

  defp locate_runtime_lib_dir(mojo_path) do
    real_mojo = resolve_symlink(mojo_path)
    venv_root = real_mojo |> Path.dirname() |> Path.dirname()

    candidates =
      Path.wildcard(Path.join(venv_root, "{lib,lib64}/python*/{site,dist}-packages/modular/lib")) ++
        [Path.join(venv_root, "lib"), Path.join(venv_root, "lib64")]

    case Enum.find(candidates, fn dir ->
           File.dir?(dir) and
             Enum.any?(@runtime_lib_load_order, fn base ->
               Enum.any?(runtime_lib_exts(), fn ext ->
                 Path.wildcard(Path.join(dir, "#{base}#{ext}*")) != []
               end)
             end)
         end) do
      nil -> :error
      dir -> {:ok, dir}
    end
  end

  @doc false
  @spec resolve_real_path(String.t()) :: String.t()
  def resolve_real_path(path) when is_binary(path) do
    path
    |> Path.expand()
    |> Path.split()
    |> resolve_real_path_segments("/", @max_symlink_depth)
  end

  defp resolve_real_path_segments(["/" | rest], _acc, links_left),
    do: resolve_real_path_segments(rest, "/", links_left)

  defp resolve_real_path_segments([], acc, _links_left), do: acc

  defp resolve_real_path_segments([seg | rest], acc, links_left) when links_left <= 0 do
    Enum.reduce([seg | rest], acc, &Path.join(&2, &1))
  end

  defp resolve_real_path_segments([seg | rest], acc, links_left) do
    candidate = Path.join(acc, seg)

    case File.read_link(candidate) do
      {:ok, target} ->
        resolved =
          if Path.type(target) == :absolute,
            do: Path.expand(target),
            else: Path.expand(target, acc)

        resolve_real_path_segments(Path.split(resolved) ++ rest, "/", links_left - 1)

      {:error, _} ->
        resolve_real_path_segments(rest, candidate, links_left)
    end
  end

  @doc false
  def resolve_symlink(path, depth \\ 0)
  def resolve_symlink(path, depth) when depth >= @max_symlink_depth, do: path

  def resolve_symlink(path, depth) do
    case File.read_link(path) do
      {:ok, target} ->
        resolved =
          if Path.type(target) == :absolute do
            target
          else
            Path.expand(target, Path.dirname(path))
          end

        resolve_symlink(resolved, depth + 1)

      {:error, _} ->
        path
    end
  end
end
