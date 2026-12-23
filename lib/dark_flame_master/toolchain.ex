defmodule DarkFlameMaster.Toolchain do
  @moduledoc false

  import Bitwise
  require Logger

  alias DarkFlameMaster.{Coordinator, Hardware, Mojo, NIF, Sigil}

  @cache_schema 2
  @nif_abi 5
  @rv64_half_builtins_rev 2
  @min_mojo_semver {1, 3}
  # Mojo legacy CalVer releases were 24.x-26.x before switching to SemVer 1.0+.
  @legacy_calver_min_major 24
  @manifest_filename "manifest.etf"
  @orphan_tmp_max_age_sec 86_400
  @max_symlink_depth 40
  @max_elf64_meta_bytes 4 * 1024 * 1024
  @max_elf64_strtab_bytes 16 * 1024 * 1024

  @riscv64_float_abi_flags %{
    "lp64" => 0x0,
    "lp64f" => 0x2,
    "lp64d" => 0x4
  }

  @rv64_half_builtin_symbols MapSet.new([
                               "__extendhfsf2",
                               "__extendhfdf2",
                               "__truncsfhf2",
                               "__truncsfbf2",
                               "__truncdfhf2",
                               "__truncdfbf2"
                             ])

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

  defp executable_file?(path) when is_binary(path) do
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

  defp host_arch_atom do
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
    # Ensure CPU feature atoms defined in Hardware are loaded into the BEAM atom
    # table before decoding manifest.etf with [:safe] on a cold release boot.
    _ = Code.ensure_loaded(Hardware)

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
              Enum.find(all_abis, &(not Map.has_key?(@riscv64_float_abi_flags, &1)))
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

  defp resolve_cache_root(opts) do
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

  defp ensure_writable_dir!(dir, :explicit), do: File.mkdir_p!(dir)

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
        case parse_cross_cc_command(val) do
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
            arch == :riscv64 and not Map.has_key?(@riscv64_float_abi_flags, raw) ->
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

  defp expected_linux_libc_env(triple) when is_binary(triple) do
    if target_triple_os(triple) == :linux do
      case target_triple_env(triple) do
        :musl -> :musl
        _ -> :gnu
      end
    else
      nil
    end
  end

  defp expected_linux_libc_env(_), do: nil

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

      case maybe_build_standalone_cpu_shared_lib(job, work_src, work_lib, work_dir, env) do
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

  defp maybe_build_standalone_cpu_shared_lib(
         %{cross?: true} = job,
         work_src,
         work_lib,
         work_dir,
         env
       ) do
    triple = job.target_triple || "cross target"

    cond do
      job.device != :cpu ->
        {:cross_error,
         "cross-AOT target #{triple} only supports standalone CPU kernels (got device: #{inspect(job.device)})"}

      not standalone_cpu_candidate?(job.device, job.source) ->
        {:cross_error,
         "cross-AOT target #{triple} requires standalone zero-Modular-runtime CPU codegen; " <>
           "generated Mojo source references Modular runtime or linalg symbols"}

      target_triple_os(triple) != :linux ->
        {:cross_error,
         "cross-AOT standalone linking is currently supported only for Linux ELF targets (got #{triple})"}

      true ->
        work_obj = Path.join(work_dir, "kernel.o")

        obj_args =
          ["build", work_src, "--emit", "object"] ++ job.target_flags ++ ["-o", work_obj]

        case System.cmd(job.mojo, obj_args, env: env, stderr_to_stdout: true) do
          {_out, 0} ->
            if File.regular?(work_obj) do
              case link_cross_standalone_shared_lib(job, work_obj, work_lib, work_dir, env) do
                {:ok, used_lld_stubs?} ->
                  case verify_elf64_standalone_binary(work_lib,
                         expected_arch: job.target_arch,
                         expected_abi: job.target_abi,
                         expected_libc_env: expected_linux_libc_env(job.target_triple),
                         strict_undef_allowlist: used_lld_stubs?,
                         require_riscv_attributes: job.target_arch == :riscv64
                       ) do
                    :ok ->
                      {:ok, :standalone}

                    {:error, reason} ->
                      File.rm(work_lib)

                      {:cross_error,
                       "cross-AOT standalone verification failed for #{triple}: #{reason}"}
                  end

                {:error, reason} ->
                  File.rm(work_lib)
                  {:cross_error, reason}
              end
            else
              {:cross_error, "mojo build --emit object did not produce #{work_obj}"}
            end

          {obj_out, status} ->
            {:mojo_error, obj_out, status}
        end
    end
  end

  defp maybe_build_standalone_cpu_shared_lib(job, work_src, work_lib, work_dir, env) do
    if standalone_cpu_candidate?(job.device, job.source) do
      case find_c_compiler() do
        nil ->
          :fallback

        cc ->
          work_obj = Path.join(work_dir, "kernel.o")

          obj_args =
            ["build", work_src, "--emit", "object"] ++ job.target_flags ++ ["-o", work_obj]

          case System.cmd(job.mojo, obj_args, env: env, stderr_to_stdout: true) do
            {_out, 0} ->
              if File.regular?(work_obj) do
                link_args = standalone_cc_link_args(work_obj, work_lib, job.lib_filename)

                cc_res =
                  try do
                    System.cmd(cc, link_args, env: env, stderr_to_stdout: true)
                  rescue
                    ErlangError -> :cc_error
                  end

                case cc_res do
                  {_cc_out, 0} ->
                    if valid_shared_lib_binary?(work_lib) and standalone_shared_lib?(work_lib) do
                      {:ok, :standalone}
                    else
                      File.rm(work_lib)
                      :fallback
                    end

                  _ ->
                    File.rm(work_lib)
                    :fallback
                end
              else
                :fallback
              end

            {obj_out, status} ->
              {:mojo_error, obj_out, status}
          end
      end
    else
      :fallback
    end
  end

  defp link_cross_standalone_shared_lib(job, work_obj, work_lib, work_dir, env) do
    triple = job.target_triple || ""
    arch = job.target_arch

    linker_res =
      case Map.get(job, :cross_linker) do
        nil -> resolve_cross_linker(triple, arch, job.cross_cc, job.mojo)
        linker -> {:ok, linker}
      end

    case linker_res do
      {:ok, {:cc, cmd, base_args}} ->
        page_args =
          if arch in [:aarch64, :riscv64, :x86_64] do
            ["-Wl,-z,max-page-size=65536"]
          else
            []
          end

        abi_args_res =
          if arch == :riscv64 do
            abi_name = job.target_abi || "lp64d"

            if Map.has_key?(@riscv64_float_abi_flags, abi_name) do
              {:ok, ["-mabi=#{abi_name}"]}
            else
              {:error,
               "unsupported RISC-V ELF64 ABI #{inspect(abi_name)} (supported: lp64, lp64f, lp64d)"}
            end
          else
            {:ok, []}
          end

        with {:ok, abi_args} <- abi_args_res do
          link_args =
            base_args ++
              abi_args ++
              [
                "-shared",
                work_obj,
                "-o",
                work_lib,
                "-lm",
                "-Wl,--no-undefined",
                "-Wl,-z,noexecstack"
              ] ++ page_args

          run_cross_link_cmd(cmd, link_args, env, false)
        end

      {:ok, {:lld, lld_path, prefix_args, extra_args}} ->
        link_cross_with_lld(
          lld_path,
          prefix_args,
          extra_args,
          job,
          work_obj,
          work_lib,
          work_dir,
          env
        )

      {:error, reason} ->
        {:error, reason}
    end
  end

  defp run_cross_link_cmd(cmd, args, env, used_lld_stubs?) do
    try do
      case System.cmd(cmd, args, env: env, stderr_to_stdout: true) do
        {_out, 0} ->
          {:ok, used_lld_stubs?}

        {out, status} ->
          {:error, "cross-linker #{cmd} failed (status #{status}):\n#{String.trim(out)}"}
      end
    rescue
      e in ErlangError ->
        {:error, "failed to invoke cross-linker #{cmd}: #{inspect(e.original)}"}
    end
  end

  @doc false
  def validate_cross_cc_for_preflight!(triple, explicit_cross_cc)
      when is_binary(explicit_cross_cc) do
    case resolve_cross_linker(triple || "", target_triple_arch(triple), explicit_cross_cc, nil) do
      {:ok, _} -> :ok
      {:error, reason} -> raise ArgumentError, reason
    end
  end

  @doc false
  def resolve_cross_linker(triple, arch, explicit_cross_cc, mojo \\ nil) do
    musl? = target_triple_env(triple) == :musl

    cond do
      is_binary(explicit_cross_cc) and String.trim(explicit_cross_cc) != "" ->
        with {:ok, cmd, extra} <- parse_cross_cc_command(explicit_cross_cc) do
          resolved =
            if String.contains?(cmd, "/") do
              if executable_file?(cmd), do: cmd, else: nil
            else
              System.find_executable(cmd)
            end

          if is_nil(resolved) do
            {:error,
             "configured cross-linker #{inspect(cmd)} (from :cross_cc / DFM_CROSS_CC) was not found or is not executable"}
          else
            classify_cross_linker_executable(resolved, extra)
          end
        end

      cc = find_target_cross_gcc(arch, musl?) ->
        {:ok, {:cc, cc, []}}

      zig = System.find_executable("zig") ->
        zig_target = zig_linux_target(arch, musl?)

        if zig_target,
          do: {:ok, {:cc, zig, ["cc", "-target", zig_target]}},
          else: find_lld_or_error(triple, mojo)

      true ->
        find_lld_or_error(triple, mojo)
    end
  end

  defp parse_cross_cc_command(raw) when is_binary(raw) do
    cond do
      not String.valid?(raw) or Regex.match?(~r/[\x00-\x1f\x7f\x{80}-\x{9f}]/u, raw) ->
        {:error, "invalid :cross_cc / DFM_CROSS_CC command #{inspect(raw)}"}

      true ->
        trimmed = String.trim(raw)

        cond do
          trimmed == "" ->
            {:error, "empty :cross_cc / DFM_CROSS_CC configuration"}

          String.contains?(trimmed, "/") and executable_file?(trimmed) ->
            {:ok, trimmed, []}

          true ->
            try do
              case OptionParser.split(trimmed) do
                [cmd | extra] when cmd != "" -> {:ok, cmd, extra}
                _ -> {:error, "empty :cross_cc / DFM_CROSS_CC configuration"}
              end
            rescue
              e in RuntimeError ->
                {:error,
                 "invalid :cross_cc / DFM_CROSS_CC command #{inspect(trimmed)}: #{Exception.message(e)}"}
            end
        end
    end
  end

  defp classify_cross_linker_executable(resolved, extra) do
    base = resolved |> Path.basename() |> String.downcase()

    cond do
      Regex.match?(~r/\Alld(?:-\d+(?:\.\d+)*)?\z/, base) ->
        case extra do
          ["-flavor", "gnu" | rest] ->
            if has_flavor_token?(rest) do
              {:error,
               "invalid :cross_cc / DFM_CROSS_CC: duplicate or misplaced -flavor argument"}
            else
              {:ok, {:lld, resolved, ["-flavor", "gnu"], rest}}
            end

          ["-flavor", other | _] ->
            {:error,
             "unsupported lld -flavor #{inspect(other)} for Linux ELF64 cross-linking (expected \"gnu\")"}

          ["-flavor"] ->
            {:error, "invalid :cross_cc / DFM_CROSS_CC: missing value after -flavor"}

          _ ->
            if has_flavor_token?(extra) do
              {:error,
               "invalid :cross_cc / DFM_CROSS_CC: -flavor must appear only once as leading \"-flavor gnu\""}
            else
              {:ok, {:lld, resolved, ["-flavor", "gnu"], extra}}
            end
        end

      Regex.match?(~r/\A(?:.*-)?ld\.lld(?:-\d+(?:\.\d+)*)?\z/, base) ->
        if has_flavor_token?(extra) do
          {:error,
           "invalid :cross_cc / DFM_CROSS_CC: -flavor is only supported as leading \"-flavor gnu\" on bare lld"}
        else
          {:ok, {:lld, resolved, [], extra}}
        end

      base == "mold" or
          Regex.match?(~r/\A(?:.*-)?ld(?:\.(?:bfd|gold|mold))?(?:-\d+(?:\.\d+)*)?\z/, base) ->
        if has_flavor_token?(extra) do
          {:error,
           "invalid :cross_cc / DFM_CROSS_CC: -flavor is only supported as leading \"-flavor gnu\" on bare lld"}
        else
          {:ok, {:lld, resolved, [], extra}}
        end

      true ->
        if has_flavor_token?(extra) do
          {:error,
           "invalid :cross_cc / DFM_CROSS_CC: -flavor is only supported as leading \"-flavor gnu\" on bare lld"}
        else
          {:ok, {:cc, resolved, extra}}
        end
    end
  end

  defp has_flavor_token?(args) when is_list(args) do
    Enum.any?(args, fn arg ->
      is_binary(arg) and (arg == "-flavor" or String.starts_with?(arg, "-flavor="))
    end)
  end

  defp find_target_cross_gcc(:riscv64, true) do
    Enum.find_value(
      ["riscv64-linux-musl-gcc", "riscv64-unknown-linux-musl-gcc"],
      &System.find_executable/1
    )
  end

  defp find_target_cross_gcc(:riscv64, false) do
    Enum.find_value(
      ["riscv64-linux-gnu-gcc", "riscv64-unknown-linux-gnu-gcc"],
      &System.find_executable/1
    )
  end

  defp find_target_cross_gcc(:aarch64, true) do
    Enum.find_value(
      ["aarch64-linux-musl-gcc", "aarch64-unknown-linux-musl-gcc"],
      &System.find_executable/1
    )
  end

  defp find_target_cross_gcc(:aarch64, false) do
    Enum.find_value(
      ["aarch64-linux-gnu-gcc", "aarch64-unknown-linux-gnu-gcc"],
      &System.find_executable/1
    )
  end

  defp find_target_cross_gcc(:x86_64, true) do
    Enum.find_value(
      ["x86_64-linux-musl-gcc", "x86_64-unknown-linux-musl-gcc"],
      &System.find_executable/1
    )
  end

  defp find_target_cross_gcc(:x86_64, false) do
    Enum.find_value(
      ["x86_64-linux-gnu-gcc", "x86_64-unknown-linux-gnu-gcc"],
      &System.find_executable/1
    )
  end

  defp find_target_cross_gcc(_, _), do: nil

  defp zig_linux_target(:riscv64, true), do: "riscv64-linux-musl"
  defp zig_linux_target(:riscv64, false), do: "riscv64-linux-gnu.2.27"
  defp zig_linux_target(:aarch64, true), do: "aarch64-linux-musl"
  defp zig_linux_target(:aarch64, false), do: "aarch64-linux-gnu.2.17"
  defp zig_linux_target(:x86_64, true), do: "x86_64-linux-musl"
  defp zig_linux_target(:x86_64, false), do: "x86_64-linux-gnu.2.17"
  defp zig_linux_target(_, _), do: nil

  defp find_lld_or_error(triple, mojo) do
    cond do
      lld = find_ld_lld() ->
        {:ok, {:lld, lld, [], []}}

      bundled = find_mojo_bundled_lld(mojo) ->
        {:ok, {:lld, bundled, ["-flavor", "gnu"], []}}

      generic = System.find_executable("lld") ->
        {:ok, {:lld, generic, ["-flavor", "gnu"], []}}

      true ->
        {:error,
         "no cross-linker found for #{triple}; install `ld.lld` (e.g. `brew install lld` or `apt install lld`), " <>
           "`zig`, or a target cross-GCC (e.g. `riscv64-linux-gnu-gcc`), or set `DFM_CROSS_CC` / `:cross_cc`"}
    end
  end

  @doc false
  def find_mojo_bundled_lld(mojo) when is_binary(mojo) do
    real_mojo = resolve_symlink(mojo)
    venv_root = real_mojo |> Path.dirname() |> Path.dirname()

    candidates =
      [
        Path.join(Path.dirname(mojo), "lld"),
        Path.join(Path.dirname(real_mojo), "lld")
      ] ++
        Path.wildcard(
          Path.join(venv_root, "{lib,lib64}/python*/{site,dist}-packages/modular/bin/lld")
        )

    Enum.find(candidates, &executable_file?/1)
  end

  def find_mojo_bundled_lld(_), do: nil

  defp find_ld_lld do
    path_env = System.get_env("PATH") || ""

    Coordinator.fetch_or_store({__MODULE__, :ld_lld, path_env}, fn ->
      candidates =
        [
          System.find_executable("ld.lld"),
          "/opt/homebrew/bin/ld.lld",
          "/opt/homebrew/opt/lld/bin/ld.lld",
          "/opt/homebrew/opt/llvm/bin/ld.lld",
          "/usr/local/bin/ld.lld",
          "/usr/local/opt/lld/bin/ld.lld",
          "/usr/bin/ld.lld"
        ]
        |> Enum.reject(&is_nil/1)

      {:store, Enum.find(candidates, &executable_file?/1)}
    end)
  end

  defp link_cross_with_lld(
         lld_path,
         prefix_args,
         extra_args,
         job,
         work_obj,
         work_lib,
         work_dir,
         env
       ) do
    arch = job.target_arch
    musl? = target_triple_env(job.target_triple) == :musl

    with {:ok, emul, e_machine, e_flags} <- lld_elf_arch_spec(arch, job.target_abi),
         {:ok, stub_paths} <-
           build_lld_soname_stubs(
             lld_path,
             prefix_args,
             emul,
             e_machine,
             e_flags,
             arch,
             musl?,
             work_dir,
             env
           ),
         {:ok, extra_lib_args} <-
           maybe_build_rv64_builtins_args(job, lld_path, work_obj, work_dir, env) do
      link_args =
        prefix_args ++
          extra_args ++
          [
            "-shared",
            "-m",
            emul,
            "-z",
            "noexecstack",
            "-z",
            "max-page-size=65536",
            "--eh-frame-hdr",
            "--hash-style=gnu",
            work_obj
          ] ++
          extra_lib_args ++
          ["--no-as-needed"] ++
          stub_paths ++
          ["-o", work_lib]

      run_cross_link_cmd(lld_path, link_args, env, true)
    end
  end

  defp lld_elf_arch_spec(:riscv64, abi) do
    abi_name = abi || "lp64d"

    case Map.fetch(@riscv64_float_abi_flags, abi_name) do
      {:ok, flags} ->
        {:ok, "elf64lriscv", 243, flags}

      :error ->
        {:error,
         "unsupported RISC-V ELF64 ABI #{inspect(abi_name)} (supported: lp64, lp64f, lp64d)"}
    end
  end

  defp lld_elf_arch_spec(:aarch64, _abi), do: {:ok, "aarch64linux", 183, 0}
  defp lld_elf_arch_spec(:x86_64, _abi), do: {:ok, "elf_x86_64", 62, 0}

  defp lld_elf_arch_spec(other, _abi),
    do: {:error, "unsupported ELF64 cross-link architecture: #{inspect(other)}"}

  defp build_lld_soname_stubs(
         lld_path,
         prefix_args,
         emul,
         e_machine,
         e_flags,
         arch,
         musl?,
         work_dir,
         env
       ) do
    empty_obj = Path.join(work_dir, "_dfm_empty_stub.o")
    File.write!(empty_obj, minimal_elf64_relocatable_bytes(e_machine, e_flags))

    sonames =
      cond do
        musl? and arch == :riscv64 -> ["libc.musl-riscv64.so.1"]
        musl? and arch == :aarch64 -> ["libc.musl-aarch64.so.1"]
        musl? and arch == :x86_64 -> ["libc.musl-x86_64.so.1"]
        true -> ["libc.so.6", "libm.so.6"]
      end

    Enum.reduce_while(sonames, {:ok, []}, fn soname, {:ok, acc} ->
      stub_path = Path.join(work_dir, "_stub_#{soname}")

      stub_args =
        prefix_args ++
          ["-shared", "-m", emul, "--soname=#{soname}", empty_obj, "-o", stub_path]

      cmd_res =
        try do
          System.cmd(lld_path, stub_args, env: env, stderr_to_stdout: true)
        rescue
          e in ErlangError -> {:erlang_error, e.original}
        end

      case cmd_res do
        {_out, 0} ->
          {:cont, {:ok, acc ++ [stub_path]}}

        {:erlang_error, reason} ->
          {:halt,
           {:error,
            "failed to invoke cross-linker #{lld_path} for SONAME stub #{soname}: #{inspect(reason)}"}}

        {out, status} ->
          {:halt,
           {:error, "failed to create ELF64 SONAME stub #{soname} (status #{status}): #{out}"}}
      end
    end)
  end

  defp minimal_elf64_relocatable_bytes(e_machine, e_flags) do
    shstrtab = <<0, ".shstrtab", 0>>
    ehdr_sz = 64
    shoff = band(ehdr_sz + byte_size(shstrtab) + 7, bnot(7))
    pad = :binary.copy(<<0>>, shoff - (ehdr_sz + byte_size(shstrtab)))

    e_ident = <<0x7F, ?E, ?L, ?F, 2, 1, 1, 0, 0::64>>

    ehdr =
      <<e_ident::binary-size(16), 1::little-16, e_machine::little-16, 1::little-32, 0::little-64,
        0::little-64, shoff::little-64, e_flags::little-32, 64::little-16, 0::little-16,
        0::little-16, 64::little-16, 2::little-16, 1::little-16>>

    sh0 = :binary.copy(<<0>>, 64)

    sh1 =
      <<1::little-32, 3::little-32, 0::little-64, 0::little-64, ehdr_sz::little-64,
        byte_size(shstrtab)::little-64, 0::little-32, 0::little-32, 1::little-64, 0::little-64>>

    ehdr <> shstrtab <> pad <> sh0 <> sh1
  end

  # When linking riscv64 objects directly with a raw ELF linker (without static
  # libgcc.a), LLVM emits soft-half conversion libcalls (__extendhfsf2,
  # __truncsfhf2, __truncsfbf2, __truncdfhf2, __truncdfbf2, __extendhfdf2) on
  # cores lacking Zfh/Zfbfmin (such as SiFive U74 or generic-rv64) that are not
  # exported by Linux libc.so.6 / libm.so.6 / libgcc_s.so.1. Inspect work_obj's
  # ELF64 symbol table lazily and only compile/link the hidden IEEE-754 RNE
  # builtins when the object actually references one of those 6 symbols.
  defp maybe_build_rv64_builtins_args(
         %{target_arch: :riscv64, target_abi: abi} = job,
         lld_path,
         work_obj,
         work_dir,
         env
       )
       when abi in [nil, "lp64", "lp64f", "lp64d"] do
    with {:ok, needed?} <- elf64_rel_needs_rv64_half_builtins?(work_obj) do
      if not needed? do
        {:ok, []}
      else
        with {:ok, builtins_obj} <-
               ensure_rv64_half_builtins_obj(
                 job.mojo,
                 Map.get(job, :mojo_version, ""),
                 job.target_triple,
                 abi || "lp64d",
                 Map.get(job, :cache_opts, []),
                 env
               ) do
          ver_script = Path.join(work_dir, "_dfm_rv64_builtins.map")

          File.write!(
            ver_script,
            """
            {
              local:
                __extendhfsf2;
                __extendhfdf2;
                __truncsfhf2;
                __truncsfbf2;
                __truncdfhf2;
                __truncdfbf2;
            };
            """
          )

          base = lld_path |> Path.basename() |> String.downcase()

          if String.contains?(base, "lld") or String.contains?(base, "mold") or
               String.contains?(base, "gold") do
            {:ok, ["--start-lib", builtins_obj, "--end-lib", "--version-script", ver_script]}
          else
            {:ok, [builtins_obj, "--version-script", ver_script]}
          end
        end
      end
    end
  end

  defp maybe_build_rv64_builtins_args(_job, _lld_path, _work_obj, _work_dir, _env), do: {:ok, []}

  defp elf64_rel_needs_rv64_half_builtins?(obj_path) when is_binary(obj_path) do
    with_elf64_fd(obj_path, fn fd, fsize ->
      with {:ok, hdr} <- parse_elf64_header_fd(fd, fsize, 1),
           {:ok, sections} <- parse_elf64_sections_fd(fd, fsize, hdr) do
        case Enum.find(sections, &(&1.sh_type == 2)) do
          nil ->
            {:ok, false}

          symtab_sec ->
            with {:ok, str_sec} <- fetch_section(sections, symtab_sec.sh_link),
                 true <-
                   symtab_sec.sh_entsize == 24 and symtab_sec.sh_size <= @max_elf64_meta_bytes and
                     rem(symtab_sec.sh_size, 24) == 0 and
                     symtab_sec.sh_offset + symtab_sec.sh_size <= fsize,
                 true <-
                   str_sec.sh_type == 3 and str_sec.sh_size > 0 and
                     str_sec.sh_size <= @max_elf64_strtab_bytes and
                     str_sec.sh_offset + str_sec.sh_size <= fsize,
                 {:ok, sym_bin} <- pread_exact(fd, symtab_sec.sh_offset, symtab_sec.sh_size),
                 {:ok, strtab} <- pread_exact(fd, str_sec.sh_offset, str_sec.sh_size) do
              count = div(symtab_sec.sh_size, 24)

              needed? =
                Enum.any?(1..(count - 1)//1, fn i ->
                  <<st_name::little-32, _st_info::8, _st_other::8, st_shndx::little-16,
                    _st_value::little-64, _st_size::little-64>> =
                    binary_part(sym_bin, i * 24, 24)

                  if st_shndx == 0 and st_name != 0 do
                    case read_cstr(strtab, st_name) do
                      {:ok, name} -> MapSet.member?(@rv64_half_builtin_symbols, name)
                      :error -> false
                    end
                  else
                    false
                  end
                end)

              {:ok, needed?}
            else
              _ -> {:error, "malformed ELF64 .symtab in #{obj_path}"}
            end
        end
      else
        {:error, reason} when is_binary(reason) ->
          {:error, reason}

        {:error, reason} ->
          {:error, "malformed ELF64 object #{obj_path} (#{inspect(reason)})"}
      end
    end)
  end

  defp ensure_rv64_half_builtins_dir!(cache_opts) do
    {root_dir, root_kind} = resolve_cache_root(cache_opts)
    target_dir = Path.join([root_dir, "v#{@cache_schema}", "rv64_builtins"])

    try do
      if root_kind == :default_private do
        ensure_private_tree!(root_dir, target_dir)
      else
        ensure_writable_dir!(target_dir, root_kind)
      end

      target_dir
    rescue
      e in File.Error ->
        if e.reason in [:eacces, :erofs, :eperm] do
          fallback = Path.join(node_private_cache_dir(), "rv64_builtins")
          File.mkdir_p!(fallback)
          fallback
        else
          reraise e, __STACKTRACE__
        end
    end
  end

  @doc false
  def valid_rv64_builtins_obj?(obj_path, expected_abi_flag) when is_binary(obj_path) do
    case with_elf64_fd(obj_path, fn fd, fsize ->
           with {:ok, hdr} <- parse_elf64_header_fd(fd, fsize, 1),
                true <-
                  hdr.e_machine == 243 and band(hdr.e_flags, bnot(0x7)) == 0 and
                    band(hdr.e_flags, 0x6) == expected_abi_flag,
                {:ok, sections} <- parse_elf64_sections_fd(fd, fsize, hdr),
                symtab_sec when is_map(symtab_sec) <- Enum.find(sections, &(&1.sh_type == 2)),
                {:ok, str_sec} <- fetch_section(sections, symtab_sec.sh_link),
                true <-
                  symtab_sec.sh_entsize == 24 and symtab_sec.sh_size > 0 and
                    symtab_sec.sh_size <= @max_elf64_meta_bytes and
                    rem(symtab_sec.sh_size, 24) == 0 and
                    symtab_sec.sh_offset + symtab_sec.sh_size <= fsize,
                true <-
                  str_sec.sh_type == 3 and str_sec.sh_size > 0 and
                    str_sec.sh_size <= @max_elf64_strtab_bytes and
                    str_sec.sh_offset + str_sec.sh_size <= fsize,
                {:ok, sym_bin} <- pread_exact(fd, symtab_sec.sh_offset, symtab_sec.sh_size),
                {:ok, strtab} <- pread_exact(fd, str_sec.sh_offset, str_sec.sh_size) do
             count = div(symtab_sec.sh_size, 24)

             defined =
               Enum.reduce(1..(count - 1)//1, MapSet.new(), fn i, acc ->
                 <<st_name::little-32, st_info::8, _st_other::8, st_shndx::little-16,
                   st_value::little-64, st_size::little-64>> = binary_part(sym_bin, i * 24, 24)

                 st_bind = bsr(st_info, 4)
                 st_type = band(st_info, 0xF)

                 if st_name != 0 and st_bind in [1, 2] and st_type == 2 and
                      st_shndx > 0 and st_shndx < 0xFF00 and st_size > 0 do
                   with {:ok, target_sec} <- fetch_section(sections, st_shndx),
                        true <-
                          target_sec.sh_type == 1 and
                            band(target_sec.sh_flags, 0x6) == 0x6 and
                            st_value <= target_sec.sh_size and
                            st_size <= target_sec.sh_size - st_value,
                        {:ok, name} <- read_cstr(strtab, st_name) do
                     MapSet.put(acc, name)
                   else
                     _ -> acc
                   end
                 else
                   acc
                 end
               end)

             if MapSet.subset?(@rv64_half_builtin_symbols, defined),
               do: :ok,
               else: {:error, :missing_builtin_symbols}
           else
             _ -> {:error, :invalid}
           end
         end) do
      :ok -> true
      _ -> false
    end
  end

  defp rv64_builtins_target_features("lp64"), do: "+m,+a,+c"
  defp rv64_builtins_target_features("lp64f"), do: "+m,+a,+f,+c"
  defp rv64_builtins_target_features("lp64d"), do: "+m,+a,+f,+d,+c"

  defp ensure_rv64_half_builtins_obj(
         mojo,
         mojo_version,
         target_triple,
         target_abi,
         cache_opts,
         env
       ) do
    src = rv64_half_builtins_mojo_source()
    expected_flag = Map.fetch!(@riscv64_float_abi_flags, target_abi)
    builtin_features = rv64_builtins_target_features(target_abi)

    key =
      :crypto.hash(
        :sha256,
        :erlang.term_to_binary(
          {@cache_schema, mojo_version, target_triple, target_abi, builtin_features, src}
        )
      )
      |> Base.encode16(case: :lower)
      |> binary_part(0, 16)

    cache_dir = ensure_rv64_half_builtins_dir!(cache_opts)
    obj_path = Path.join(cache_dir, "rv64_half_builtins_#{key}.o")

    if File.regular?(obj_path) and valid_rv64_builtins_obj?(obj_path, expected_flag) do
      {:ok, obj_path}
    else
      Coordinator.single_flight({:rv64_half_builtins, obj_path}, fn ->
        if File.regular?(obj_path) and valid_rv64_builtins_obj?(obj_path, expected_flag) do
          {:ok, obj_path}
        else
          tmp_dir = Path.join(cache_dir, ".tmp_#{random_hex(8)}")
          File.mkdir_p!(tmp_dir)
          tmp_src = Path.join(tmp_dir, "builtins.mojo")
          tmp_obj = Path.join(tmp_dir, "builtins.o")

          try do
            File.write!(tmp_src, src)

            args = [
              "build",
              tmp_src,
              "--emit",
              "object",
              "--target-triple",
              target_triple,
              "--target-cpu",
              "generic-rv64",
              "--target-features",
              builtin_features,
              "--target-abi",
              target_abi,
              "-o",
              tmp_obj
            ]

            case System.cmd(mojo, args, env: env, stderr_to_stdout: true) do
              {_out, 0} ->
                if File.regular?(tmp_obj) and valid_rv64_builtins_obj?(tmp_obj, expected_flag) do
                  sync_and_chmod_readonly_file!(tmp_obj, 0o444)

                  if File.regular?(obj_path) do
                    # Replace corrupt cached object atomically.
                    File.rename!(tmp_obj, obj_path)
                    {:ok, obj_path}
                  else
                    case publish_immutable!(tmp_obj, obj_path) do
                      :published ->
                        {:ok, obj_path}

                      :existing ->
                        if valid_rv64_builtins_obj?(obj_path, expected_flag) do
                          {:ok, obj_path}
                        else
                          {:error,
                           "concurrently cached riscv64 half-float builtins object is invalid"}
                        end
                    end
                  end
                else
                  {:error, "failed to produce valid riscv64 half-float builtins object"}
                end

              {out, status} ->
                {:error,
                 "failed to compile riscv64 half-float builtins (status #{status}):\n#{out}"}
            end
          after
            File.rm_rf(tmp_dir)
          end
        end
      end)
    end
  end

  @doc false
  def rv64_half_builtins_mojo_source do
    """
    from std.memory import bitcast

    @export("__extendhfsf2")
    def __extendhfsf2(x: Float32) abi("C") -> Float32:
        var h = bitcast[DType.uint32](x) & UInt32(0xFFFF)
        var sign = (h & UInt32(0x8000)) << UInt32(16)
        var exp = (h >> UInt32(10)) & UInt32(0x1F)
        var frac = h & UInt32(0x3FF)
        var bits: UInt32
        if exp == UInt32(0):
            if frac == UInt32(0):
                bits = sign
            else:
                var e = UInt32(113)
                while (frac & UInt32(0x400)) == UInt32(0):
                    frac <<= UInt32(1)
                    e -= UInt32(1)
                frac &= UInt32(0x3FF)
                bits = sign | (e << UInt32(23)) | (frac << UInt32(13))
        elif exp == UInt32(31):
            if frac == UInt32(0):
                bits = sign | UInt32(0x7F800000)
            else:
                bits = sign | UInt32(0x7FC00000) | (frac << UInt32(13))
        else:
            bits = sign | ((exp + UInt32(112)) << UInt32(23)) | (frac << UInt32(13))
        return bitcast[DType.float32](bits)

    @export("__extendhfdf2")
    def __extendhfdf2(x: Float32) abi("C") -> Float64:
        var h = UInt64(bitcast[DType.uint32](x) & UInt32(0xFFFF))
        var sign = (h & UInt64(0x8000)) << UInt64(48)
        var exp = (h >> UInt64(10)) & UInt64(0x1F)
        var frac = h & UInt64(0x3FF)
        var bits: UInt64
        if exp == UInt64(0):
            if frac == UInt64(0):
                bits = sign
            else:
                var e = UInt64(1009)
                while (frac & UInt64(0x400)) == UInt64(0):
                    frac <<= UInt64(1)
                    e -= UInt64(1)
                frac &= UInt64(0x3FF)
                bits = sign | (e << UInt64(52)) | (frac << UInt64(42))
        elif exp == UInt64(31):
            if frac == UInt64(0):
                bits = sign | UInt64(0x7FF0000000000000)
            else:
                bits = sign | UInt64(0x7FF8000000000000) | (frac << UInt64(42))
        else:
            bits = sign | ((exp + UInt64(1008)) << UInt64(52)) | (frac << UInt64(42))
        return bitcast[DType.float64](bits)

    @export("__truncsfhf2")
    def __truncsfhf2(x: Float32) abi("C") -> Float32:
        var f = bitcast[DType.uint32](x)
        var sign = (f >> UInt32(16)) & UInt32(0x8000)
        var exp = Int((f >> UInt32(23)) & UInt32(0xFF))
        var frac = f & UInt32(0x7FFFFF)
        var h: UInt32
        if exp == 255:
            if frac == UInt32(0):
                h = sign | UInt32(0x7C00)
            else:
                h = sign | UInt32(0x7E00) | ((frac >> UInt32(13)) & UInt32(0x3FF))
        else:
            var new_exp = exp - 112
            if new_exp >= 31:
                h = sign | UInt32(0x7C00)
            elif new_exp <= 0:
                if new_exp < -10:
                    h = sign
                else:
                    var mant = frac | UInt32(0x800000)
                    var shift = UInt32(14 - new_exp)
                    var half_bit = UInt32(1) << (shift - UInt32(1))
                    var mask = (UInt32(1) << shift) - UInt32(1)
                    var rem = mant & mask
                    var res = mant >> shift
                    if rem > half_bit or (rem == half_bit and (res & UInt32(1)) != UInt32(0)):
                        res += UInt32(1)
                    h = sign | res
            else:
                var rem = frac & UInt32(0x1FFF)
                var res = (UInt32(new_exp) << UInt32(10)) | (frac >> UInt32(13))
                if rem > UInt32(0x1000) or (rem == UInt32(0x1000) and (res & UInt32(1)) != UInt32(0)):
                    res += UInt32(1)
                h = sign | res
        return bitcast[DType.float32](UInt32(0xFFFF0000) | (h & UInt32(0xFFFF)))

    @export("__truncsfbf2")
    def __truncsfbf2(x: Float32) abi("C") -> Float32:
        var f = bitcast[DType.uint32](x)
        var abs_f = f & UInt32(0x7FFFFFFF)
        var b: UInt32
        if abs_f > UInt32(0x7F800000):
            b = (f >> UInt32(16)) | UInt32(0x0040)
        else:
            var lsb = (f >> UInt32(16)) & UInt32(1)
            b = (f + UInt32(0x7FFF) + lsb) >> UInt32(16)
        return bitcast[DType.float32](UInt32(0xFFFF0000) | (b & UInt32(0xFFFF)))

    @export("__truncdfhf2")
    def __truncdfhf2(x: Float64) abi("C") -> Float32:
        var d = bitcast[DType.uint64](x)
        var sign = UInt32((d >> UInt64(48)) & UInt64(0x8000))
        var exp = Int((d >> UInt64(52)) & UInt64(0x7FF))
        var frac = d & UInt64(0x000FFFFFFFFFFFFF)
        var h: UInt32
        if exp == 2047:
            if frac == UInt64(0):
                h = sign | UInt32(0x7C00)
            else:
                h = sign | UInt32(0x7E00) | UInt32((frac >> UInt64(42)) & UInt64(0x3FF))
        else:
            var new_exp = exp - 1008
            if new_exp >= 31:
                h = sign | UInt32(0x7C00)
            elif new_exp <= 0:
                if new_exp < -10:
                    h = sign
                else:
                    var mant = frac | UInt64(0x0010000000000000)
                    var shift = UInt64(43 - new_exp)
                    var half_bit = UInt64(1) << (shift - UInt64(1))
                    var mask = (UInt64(1) << shift) - UInt64(1)
                    var rem = mant & mask
                    var res = UInt32(mant >> shift)
                    if rem > half_bit or (rem == half_bit and (res & UInt32(1)) != UInt32(0)):
                        res += UInt32(1)
                    h = sign | res
            else:
                var rem = frac & UInt64(0x000003FFFFFFFFFF)
                var half_bit = UInt64(0x0000020000000000)
                var res = (UInt32(new_exp) << UInt32(10)) | UInt32(frac >> UInt64(42))
                if rem > half_bit or (rem == half_bit and (res & UInt32(1)) != UInt32(0)):
                    res += UInt32(1)
                h = sign | res
        return bitcast[DType.float32](UInt32(0xFFFF0000) | (h & UInt32(0xFFFF)))

    @export("__truncdfbf2")
    def __truncdfbf2(x: Float64) abi("C") -> Float32:
        var d = bitcast[DType.uint64](x)
        var sign = UInt32((d >> UInt64(48)) & UInt64(0x8000))
        var exp = Int((d >> UInt64(52)) & UInt64(0x7FF))
        var frac = d & UInt64(0x000FFFFFFFFFFFFF)
        var b: UInt32
        if exp == 2047:
            if frac == UInt64(0):
                b = sign | UInt32(0x7F80)
            else:
                b = sign | UInt32(0x7FC0) | UInt32((frac >> UInt64(45)) & UInt64(0x7F))
        else:
            var new_exp = exp - 896
            if new_exp >= 255:
                b = sign | UInt32(0x7F80)
            elif new_exp <= 0:
                if new_exp < -7:
                    b = sign
                else:
                    var mant = frac | UInt64(0x0010000000000000)
                    var shift = UInt64(46 - new_exp)
                    var half_bit = UInt64(1) << (shift - UInt64(1))
                    var mask = (UInt64(1) << shift) - UInt64(1)
                    var rem = mant & mask
                    var res = UInt32(mant >> shift)
                    if rem > half_bit or (rem == half_bit and (res & UInt32(1)) != UInt32(0)):
                        res += UInt32(1)
                    b = sign | res
            else:
                var rem = frac & UInt64(0x00001FFFFFFFFFFF)
                var half_bit = UInt64(0x0000100000000000)
                var res = (UInt32(new_exp) << UInt32(7)) | UInt32(frac >> UInt64(45))
                if rem > half_bit or (rem == half_bit and (res & UInt32(1)) != UInt32(0)):
                    res += UInt32(1)
                b = sign | res
        return bitcast[DType.float32](UInt32(0xFFFF0000) | (b & UInt32(0xFFFF)))
    """
  end

  @elf_allowed_undef_symbols MapSet.new([
                               # libc / POSIX memory, I/O, process helpers
                               "posix_memalign",
                               "free",
                               "malloc",
                               "calloc",
                               "realloc",
                               "aligned_alloc",
                               "memcpy",
                               "memmove",
                               "memset",
                               "memcmp",
                               "bcmp",
                               "memchr",
                               "memrchr",
                               "strlen",
                               "strcmp",
                               "strncmp",
                               "strchr",
                               "strrchr",
                               "strstr",
                               "snprintf",
                               "puts",
                               "fputs",
                               "putchar",
                               "write",
                               "close",
                               "dup",
                               "fdopen",
                               "fclose",
                               "fflush",
                               "fprintf",
                               "fwrite",
                               "abort",
                               "exit",
                               "_exit",
                               "raise",
                               "__stack_chk_fail",
                               "__errno_location",
                               # libm IEEE-754 scalar math
                               "sin",
                               "sinf",
                               "cos",
                               "cosf",
                               "sincos",
                               "sincosf",
                               "tan",
                               "tanf",
                               "asin",
                               "asinf",
                               "acos",
                               "acosf",
                               "atan",
                               "atanf",
                               "atan2",
                               "atan2f",
                               "sinh",
                               "sinhf",
                               "cosh",
                               "coshf",
                               "tanh",
                               "tanhf",
                               "asinh",
                               "asinhf",
                               "acosh",
                               "acoshf",
                               "atanh",
                               "atanhf",
                               "exp",
                               "expf",
                               "exp2",
                               "exp2f",
                               "expm1",
                               "expm1f",
                               "log",
                               "logf",
                               "log2",
                               "log2f",
                               "log10",
                               "log10f",
                               "log1p",
                               "log1pf",
                               "pow",
                               "powf",
                               "sqrt",
                               "sqrtf",
                               "cbrt",
                               "cbrtf",
                               "hypot",
                               "hypotf",
                               "erf",
                               "erff",
                               "erfc",
                               "erfcf",
                               "lgamma",
                               "lgammaf",
                               "tgamma",
                               "tgammaf",
                               "floor",
                               "floorf",
                               "ceil",
                               "ceilf",
                               "round",
                               "roundf",
                               "trunc",
                               "truncf",
                               "rint",
                               "rintf",
                               "nearbyint",
                               "nearbyintf",
                               "fma",
                               "fmaf",
                               "fmod",
                               "fmodf",
                               "remainder",
                               "remainderf",
                               "fmax",
                               "fmaxf",
                               "fmin",
                               "fminf",
                               "fabs",
                               "fabsf",
                               "copysign",
                               "copysignf",
                               "ldexp",
                               "ldexpf",
                               "frexp",
                               "frexpf",
                               "modf",
                               "modff",
                               "scalbn",
                               "scalbnf",
                               "nextafter",
                               "nextafterf"
                             ])

  @doc false
  @spec verify_elf64_standalone_binary(String.t(), keyword()) :: :ok | {:error, String.t()}
  def verify_elf64_standalone_binary(path, opts \\ [])
      when is_binary(path) and is_list(opts) do
    expected_arch = Keyword.get(opts, :expected_arch)
    expected_abi = Keyword.get(opts, :expected_abi)
    expected_libc_env = Keyword.get(opts, :expected_libc_env)
    strict_undef? = Keyword.get(opts, :strict_undef_allowlist, false)
    require_riscv_attrs? = Keyword.get(opts, :require_riscv_attributes, false)

    with_elf64_fd(path, fn fd, fsize ->
      with {:ok, hdr} <- parse_elf64_header_fd(fd, fsize, 3),
           :ok <- check_elf64_machine_and_abi(hdr, expected_arch, expected_abi),
           {:ok, phdrs} <- parse_elf64_phdrs_fd(fd, fsize, hdr),
           :ok <- validate_elf64_loads(phdrs, fsize),
           {:ok, dyn_info} <- validate_elf64_dynamic_fd(fd, fsize, phdrs, expected_libc_env),
           :ok <- validate_elf64_dynsym_fd(fd, fsize, hdr, phdrs, dyn_info, strict_undef?),
           {:ok, _vers} <-
             parse_elf64_verneed_glibc_versions_fd(
               fd,
               fsize,
               hdr,
               phdrs,
               dyn_info,
               expected_libc_env
             ),
           :ok <-
             validate_elf64_riscv_attributes_fd(fd, fsize, hdr, phdrs, require_riscv_attrs?) do
        :ok
      end
    end)
  end

  defp with_elf64_fd(path, fun) when is_binary(path) and is_function(fun, 2) do
    with {:ok, %File.Stat{type: :regular, size: fsize}} <- File.stat(path),
         true <- fsize >= 64,
         {:ok, fd} <- :file.open(path, [:read, :binary, :raw]) do
      try do
        fun.(fd, fsize)
      after
        :file.close(fd)
      end
    else
      false ->
        {:error, "file #{path} is smaller than an ELF64 header"}

      {:ok, %File.Stat{type: other}} ->
        {:error, "ELF64 path #{path} is not a regular file (type: #{inspect(other)})"}

      {:error, reason} when is_binary(reason) ->
        {:error, reason}

      {:error, reason} ->
        {:error, "failed to open #{path}: #{inspect(reason)}"}
    end
  end

  defp pread_exact(_fd, _off, 0), do: {:ok, <<>>}

  defp pread_exact(fd, off, len)
       when is_integer(off) and off >= 0 and is_integer(len) and len > 0 do
    case :file.pread(fd, off, len) do
      {:ok, bin} when byte_size(bin) == len -> {:ok, bin}
      _ -> {:error, "truncated ELF64 read at offset #{off} (len #{len})"}
    end
  end

  defp pread_exact(_fd, off, len),
    do: {:error, "invalid ELF64 read range offset=#{inspect(off)} len=#{inspect(len)}"}

  defp parse_elf64_header_fd(fd, fsize, expected_type) do
    if fsize < 64 do
      {:error, "truncated ELF64 header"}
    else
      with {:ok, hdr_bin} <- pread_exact(fd, 0, 64) do
        case hdr_bin do
          <<0x7F, ?E, ?L, ?F, 2, 1, 1, _osabi, _pad::binary-size(8), e_type::little-16,
            e_machine::little-16, e_version::little-32, _e_entry::little-64, e_phoff::little-64,
            e_shoff::little-64, e_flags::little-32, e_ehsize::little-16, e_phentsize::little-16,
            e_phnum::little-16, e_shentsize::little-16, e_shnum::little-16,
            _e_shstrndx::little-16>>
          when e_type == expected_type and e_version == 1 and e_ehsize == 64 ->
            if expected_type == 3 and (e_phentsize != 56 or e_phnum == 0 or e_phnum > 256) do
              {:error, "invalid ELF64 program header metadata"}
            else
              {:ok,
               %{
                 e_type: e_type,
                 e_machine: e_machine,
                 e_flags: e_flags,
                 e_phoff: e_phoff,
                 e_phnum: e_phnum,
                 e_shoff: e_shoff,
                 e_shentsize: e_shentsize,
                 e_shnum: e_shnum
               }}
            end

          _ ->
            {:error, "invalid ELF64 little-endian header (expected e_type=#{expected_type})"}
        end
      end
    end
  end

  defp check_elf64_machine_and_abi(hdr, expected_arch, expected_abi) do
    expected_machine =
      case expected_arch do
        :riscv64 -> 243
        :aarch64 -> 183
        :x86_64 -> 62
        _ -> nil
      end

    cond do
      not is_nil(expected_machine) and hdr.e_machine != expected_machine ->
        {:error,
         "ELF64 e_machine mismatch: got #{hdr.e_machine}, expected #{expected_machine} (#{expected_arch})"}

      expected_arch == :riscv64 or hdr.e_machine == 243 ->
        abi_name = expected_abi || "lp64d"

        case Map.fetch(@riscv64_float_abi_flags, abi_name) do
          {:ok, expected_flag} ->
            cond do
              band(hdr.e_flags, bnot(0x7)) != 0 ->
                {:error,
                 "unsupported ELF64 RISC-V e_flags bits outside EF_RISCV_RVC|EF_RISCV_FLOAT_ABI: " <>
                   "got e_flags=0x#{Integer.to_string(hdr.e_flags, 16)}"}

              band(hdr.e_flags, 0x6) != expected_flag ->
                {:error,
                 "ELF64 RISC-V float ABI mismatch: expected #{abi_name} (0x#{Integer.to_string(expected_flag, 16)}), " <>
                   "got e_flags=0x#{Integer.to_string(hdr.e_flags, 16)}"}

              true ->
                :ok
            end

          :error ->
            {:error,
             "unsupported RISC-V ELF64 ABI #{inspect(abi_name)} (supported: lp64, lp64f, lp64d)"}
        end

      true ->
        :ok
    end
  end

  defp parse_elf64_phdrs_fd(fd, fsize, %{e_phoff: phoff, e_phnum: phnum}) do
    total = phnum * 56

    if phoff + total > fsize do
      {:error, "ELF64 program header table out of bounds"}
    else
      with {:ok, ph_bin} <- pread_exact(fd, phoff, total) do
        phdrs =
          for i <- 0..(phnum - 1) do
            <<p_type::little-32, _p_flags::little-32, p_offset::little-64, p_vaddr::little-64,
              _p_paddr::little-64, p_filesz::little-64, p_memsz::little-64, p_align::little-64>> =
              binary_part(ph_bin, i * 56, 56)

            %{
              p_type: p_type,
              p_offset: p_offset,
              p_vaddr: p_vaddr,
              p_filesz: p_filesz,
              p_memsz: p_memsz,
              p_align: p_align
            }
          end

        {:ok, phdrs}
      end
    end
  end

  defp valid_elf64_align?(0), do: true
  defp valid_elf64_align?(1), do: true
  defp valid_elf64_align?(a) when is_integer(a) and a > 1, do: band(a, a - 1) == 0
  defp valid_elf64_align?(_), do: false

  defp validate_elf64_loads(phdrs, fsize) do
    loads = Enum.filter(phdrs, &(&1.p_type == 1))

    cond do
      loads == [] ->
        {:error, "ELF64 shared object has no PT_LOAD segments"}

      not Enum.all?(loads, fn ph ->
        ph.p_filesz <= ph.p_memsz and
          ph.p_offset <= fsize and
          ph.p_filesz <= fsize - ph.p_offset and
          ph.p_vaddr + ph.p_memsz <= 0xFFFFFFFFFFFFFFFF and
          valid_elf64_align?(ph.p_align) and
            (ph.p_align <= 1 or rem(ph.p_offset, ph.p_align) == rem(ph.p_vaddr, ph.p_align))
      end) ->
        {:error, "invalid ELF64 PT_LOAD segment bounds or alignment"}

      true ->
        non_empty = Enum.filter(loads, &(&1.p_memsz > 0)) |> Enum.sort_by(& &1.p_vaddr)

        overlap? =
          non_empty
          |> Enum.chunk_every(2, 1, :discard)
          |> Enum.any?(fn [a, b] -> a.p_vaddr + a.p_memsz > b.p_vaddr end)

        if overlap?, do: {:error, "overlapping ELF64 PT_LOAD segments"}, else: :ok
    end
  end

  defp elf64_vaddr_to_offset(phdrs, fsize, vaddr, len) when len > 0 do
    if vaddr + len > 0xFFFFFFFFFFFFFFFF do
      :error
    else
      Enum.find_value(phdrs, :error, fn ph ->
        if ph.p_type == 1 and vaddr >= ph.p_vaddr and vaddr - ph.p_vaddr <= ph.p_filesz and
             len <= ph.p_filesz - (vaddr - ph.p_vaddr) do
          off = ph.p_offset + (vaddr - ph.p_vaddr)
          if off + len <= fsize, do: {:ok, off}, else: :error
        else
          nil
        end
      end)
    end
  end

  defp elf64_vaddr_to_offset(_phdrs, _fsize, _vaddr, _len), do: :error

  defp elf64_vaddr_to_offset_and_avail(phdrs, fsize, vaddr) do
    Enum.find_value(phdrs, :error, fn ph ->
      if ph.p_type == 1 and vaddr >= ph.p_vaddr and vaddr - ph.p_vaddr < ph.p_filesz do
        off_in_seg = vaddr - ph.p_vaddr
        off = ph.p_offset + off_in_seg
        avail = min(ph.p_filesz - off_in_seg, fsize - off)
        if avail > 0, do: {:ok, off, avail}, else: :error
      else
        nil
      end
    end)
  end

  defp validate_elf64_dynamic_fd(fd, fsize, phdrs, expected_libc_env) do
    case Enum.filter(phdrs, &(&1.p_type == 2)) do
      [dyn_ph] ->
        if dyn_ph.p_filesz == 0 or dyn_ph.p_filesz > @max_elf64_meta_bytes or
             rem(dyn_ph.p_filesz, 16) != 0 or
             dyn_ph.p_filesz != dyn_ph.p_memsz or
             elf64_vaddr_to_offset(phdrs, fsize, dyn_ph.p_vaddr, dyn_ph.p_filesz) !=
               {:ok, dyn_ph.p_offset} do
          {:error, "invalid ELF64 PT_DYNAMIC segment"}
        else
          with {:ok, dyn_bin} <- pread_exact(fd, dyn_ph.p_offset, dyn_ph.p_filesz) do
            ndyns = div(dyn_ph.p_filesz, 16)

            entries =
              for i <- 0..(ndyns - 1) do
                <<tag::little-signed-64, val::little-64>> = binary_part(dyn_bin, i * 16, 16)
                {tag, val}
              end

            validate_elf64_dynamic_entries_fd(fd, fsize, phdrs, entries, expected_libc_env)
          end
        end

      _ ->
        {:error, "ELF64 shared object must contain exactly one PT_DYNAMIC segment"}
    end
  end

  defp validate_elf64_dynamic_entries_fd(fd, fsize, phdrs, entries, expected_libc_env) do
    # Disallowed tags: DT_RPATH (15), DT_RUNPATH (29), DT_AUXILIARY (0x7ffffffd),
    # DT_FILTER (0x7fffffff), DT_DEPAUDIT (0x6ffffefb), DT_AUDIT (0x6ffffefc).
    disallowed = MapSet.new([15, 29, 0x7FFFFFFD, 0x7FFFFFFF, 0x6FFFFEFB, 0x6FFFFEFC])

    acc0 = %{
      saw_null: false,
      non_null_count: 0,
      strtab_count: 0,
      strsz_count: 0,
      strtab_vaddr: 0,
      strsz: 0,
      symtab_count: 0,
      symtab_vaddr: 0,
      syment_count: 0,
      syment: 0,
      hash_count: 0,
      hash_vaddr: 0,
      gnu_hash_count: 0,
      gnu_hash_vaddr: 0,
      rela_count: 0,
      rela_vaddr: 0,
      relasz_count: 0,
      relasz: 0,
      relaent_count: 0,
      relaent: 0,
      rel_count: 0,
      rel_vaddr: 0,
      relsz_count: 0,
      relsz: 0,
      relent_count: 0,
      relent: 0,
      jmprel_count: 0,
      jmprel_vaddr: 0,
      pltrelsz_count: 0,
      pltrelsz: 0,
      pltrel_count: 0,
      pltrel: 0,
      verneed_count: 0,
      verneed_vaddr: 0,
      verneednum_count: 0,
      verneednum: 0,
      needed: [],
      disallowed_tag: nil
    }

    st =
      Enum.reduce_while(entries, acc0, fn {tag, val}, acc ->
        cond do
          tag == 0 ->
            {:halt, %{acc | saw_null: true}}

          MapSet.member?(disallowed, tag) ->
            {:halt, %{acc | disallowed_tag: tag}}

          true ->
            acc = %{acc | non_null_count: acc.non_null_count + 1}

            case tag do
              1 ->
                {:cont, %{acc | needed: [val | acc.needed]}}

              2 ->
                {:cont, %{acc | pltrelsz_count: acc.pltrelsz_count + 1, pltrelsz: val}}

              4 ->
                {:cont, %{acc | hash_count: acc.hash_count + 1, hash_vaddr: val}}

              5 ->
                {:cont, %{acc | strtab_count: acc.strtab_count + 1, strtab_vaddr: val}}

              6 ->
                {:cont, %{acc | symtab_count: acc.symtab_count + 1, symtab_vaddr: val}}

              7 ->
                {:cont, %{acc | rela_count: acc.rela_count + 1, rela_vaddr: val}}

              8 ->
                {:cont, %{acc | relasz_count: acc.relasz_count + 1, relasz: val}}

              9 ->
                {:cont, %{acc | relaent_count: acc.relaent_count + 1, relaent: val}}

              10 ->
                {:cont, %{acc | strsz_count: acc.strsz_count + 1, strsz: val}}

              11 ->
                {:cont, %{acc | syment_count: acc.syment_count + 1, syment: val}}

              17 ->
                {:cont, %{acc | rel_count: acc.rel_count + 1, rel_vaddr: val}}

              18 ->
                {:cont, %{acc | relsz_count: acc.relsz_count + 1, relsz: val}}

              19 ->
                {:cont, %{acc | relent_count: acc.relent_count + 1, relent: val}}

              20 ->
                {:cont, %{acc | pltrel_count: acc.pltrel_count + 1, pltrel: val}}

              23 ->
                {:cont, %{acc | jmprel_count: acc.jmprel_count + 1, jmprel_vaddr: val}}

              0x6FFFFEF5 ->
                {:cont, %{acc | gnu_hash_count: acc.gnu_hash_count + 1, gnu_hash_vaddr: val}}

              0x6FFFFFFE ->
                {:cont, %{acc | verneed_count: acc.verneed_count + 1, verneed_vaddr: val}}

              0x6FFFFFFF ->
                {:cont, %{acc | verneednum_count: acc.verneednum_count + 1, verneednum: val}}

              _ ->
                {:cont, acc}
            end
        end
      end)

    cond do
      not is_nil(st.disallowed_tag) ->
        {:error, "disallowed ELF64 dynamic tag #{st.disallowed_tag}"}

      not st.saw_null ->
        {:error, "ELF64 PT_DYNAMIC missing DT_NULL terminator"}

      st.non_null_count == 0 ->
        {:error, "ELF64 PT_DYNAMIC contains only DT_NULL"}

      st.strtab_count != 1 or st.strsz_count != 1 or st.strsz == 0 or
          st.strsz > @max_elf64_strtab_bytes ->
        {:error, "invalid or duplicate ELF64 DT_STRTAB / DT_STRSZ"}

      st.symtab_count != 1 or st.syment_count != 1 or st.syment != 24 ->
        {:error, "invalid or missing ELF64 DT_SYMTAB / DT_SYMENT"}

      st.hash_count > 1 or st.gnu_hash_count > 1 ->
        {:error, "duplicate ELF64 DT_HASH / DT_GNU_HASH"}

      st.rela_count > 1 or st.relasz_count > 1 or st.relaent_count > 1 or
        (st.rela_count == 1 and
           (st.relasz_count != 1 or st.relaent_count != 1 or st.relaent != 24)) or
        (st.rela_count == 0 and st.relasz_count == 1 and st.relasz > 0) or
          (st.relaent_count == 1 and st.relaent != 24) ->
        {:error, "invalid or inconsistent ELF64 DT_RELA / DT_RELASZ / DT_RELAENT"}

      st.rel_count > 1 or st.relsz_count > 1 or st.relent_count > 1 or
        (st.rel_count == 1 and
           (st.relsz_count != 1 or st.relent_count != 1 or st.relent != 16)) or
        (st.rel_count == 0 and st.relsz_count == 1 and st.relsz > 0) or
          (st.relent_count == 1 and st.relent != 16) ->
        {:error, "invalid or inconsistent ELF64 DT_REL / DT_RELSZ / DT_RELENT"}

      st.jmprel_count > 1 or st.pltrelsz_count > 1 or st.pltrel_count > 1 or
        (st.jmprel_count == 1 and
           (st.pltrelsz_count != 1 or st.pltrel_count != 1 or st.pltrel not in [7, 17])) or
        (st.jmprel_count == 0 and st.pltrelsz_count == 1 and st.pltrelsz > 0) or
          (st.pltrel_count == 1 and st.pltrel not in [7, 17]) ->
        {:error, "invalid or inconsistent ELF64 DT_JMPREL / DT_PLTRELSZ / DT_PLTREL"}

      st.verneed_count > 1 or st.verneednum_count > 1 or st.verneed_count != st.verneednum_count ->
        {:error, "invalid or mismatched ELF64 DT_VERNEED / DT_VERNEEDNUM"}

      true ->
        with {:ok, strtab_off} <-
               elf64_vaddr_to_offset(phdrs, fsize, st.strtab_vaddr, st.strsz),
             {:ok, strtab} <- pread_exact(fd, strtab_off, st.strsz),
             {:ok, needed_names, libc_family} <-
               validate_elf64_needed_deps(
                 Enum.reverse(st.needed),
                 strtab,
                 expected_libc_env
               ) do
          {:ok,
           st
           |> Map.put(:strtab, strtab)
           |> Map.put(:strtab_off, strtab_off)
           |> Map.put(:needed_names, needed_names)
           |> Map.put(:libc_family, libc_family)}
        else
          :error -> {:error, "ELF64 DT_STRTAB outside PT_LOAD"}
          {:error, _} = err -> err
        end
    end
  end

  defp validate_elf64_needed_deps(indices, strtab, expected_libc_env) do
    res =
      Enum.reduce_while(indices, {:ok, [], false, false}, fn idx,
                                                             {:ok, acc, saw_gnu?, saw_musl?} ->
        case read_cstr(strtab, idx) do
          {:ok, dep} ->
            case classify_linux_standalone_dep(dep) do
              :disallowed ->
                {:halt, {:error, "disallowed ELF64 DT_NEEDED dependency #{inspect(dep)}"}}

              :gnu ->
                if expected_libc_env == :musl do
                  {:halt,
                   {:error,
                    "ELF64 musl target binary links contradictory glibc dependency #{inspect(dep)}"}}
                else
                  {:cont, {:ok, [dep | acc], true, saw_musl?}}
                end

              :musl ->
                if expected_libc_env == :gnu do
                  {:halt,
                   {:error,
                    "ELF64 glibc target binary links contradictory musl dependency #{inspect(dep)}"}}
                else
                  {:cont, {:ok, [dep | acc], saw_gnu?, true}}
                end

              :shared ->
                {:cont, {:ok, [dep | acc], saw_gnu?, saw_musl?}}
            end

          :error ->
            {:halt, {:error, "invalid ELF64 DT_NEEDED string offset #{idx}"}}
        end
      end)

    case res do
      {:ok, _deps, true, true} ->
        {:error, "ELF64 binary mixes contradictory glibc and musl DT_NEEDED dependencies"}

      {:ok, deps, saw_gnu?, saw_musl?} ->
        libc_family =
          cond do
            saw_musl? -> :musl
            saw_gnu? -> :gnu
            true -> nil
          end

        {:ok, Enum.reverse(deps), libc_family}

      {:error, _} = err ->
        err
    end
  end

  defp classify_linux_standalone_dep(dep) when is_binary(dep) do
    if String.contains?(dep, "/") or String.contains?(dep, "..") do
      :disallowed
    else
      cond do
        dep == "libc.so" ->
          :musl

        strictly_versioned_so_dep?(dep, "libc.so") or
          strictly_versioned_so_dep?(dep, "libm.so") or
          strictly_versioned_so_dep?(dep, "libpthread.so") or
          strictly_versioned_so_dep?(dep, "libdl.so") or
          strictly_versioned_so_dep?(dep, "librt.so") or
          strictly_versioned_so_dep?(dep, "ld-linux.so") or
            safe_prefixed_so_dep?(dep, "ld-linux-") ->
          :gnu

        safe_prefixed_so_dep?(dep, "libc.musl-") or safe_prefixed_so_dep?(dep, "ld-musl-") ->
          :musl

        versioned_so_dep?(dep, "libgcc_s.so") or versioned_so_dep?(dep, "libatomic.so") ->
          :shared

        true ->
          :disallowed
      end
    end
  end

  defp allowed_linux_standalone_dep?(dep, expected_libc_env) when is_binary(dep) do
    case {classify_linux_standalone_dep(dep), expected_libc_env} do
      {:disallowed, _} -> false
      {:gnu, :musl} -> false
      {:musl, :gnu} -> false
      _ -> true
    end
  end

  defp strictly_versioned_so_dep?(dep, stem) do
    String.starts_with?(dep, stem <> ".") and
      Regex.match?(
        ~r/\A[0-9]+\z/,
        binary_part(dep, byte_size(stem) + 1, byte_size(dep) - byte_size(stem) - 1)
      )
  end

  defp versioned_so_dep?(dep, stem) do
    dep == stem or
      (String.starts_with?(dep, stem <> ".") and
         Regex.match?(
           ~r/\A\d+(?:\.\d+)*\z/,
           binary_part(dep, byte_size(stem) + 1, byte_size(dep) - byte_size(stem) - 1)
         ))
  end

  defp safe_prefixed_so_dep?(dep, prefix) do
    if String.starts_with?(dep, prefix) do
      rest = binary_part(dep, byte_size(prefix), byte_size(dep) - byte_size(prefix))
      Regex.match?(~r/\A[a-z0-9][a-z0-9_-]*\.so(?:\.[12])?\z/, rest)
    else
      false
    end
  end

  defp resolve_elf64_dynsym_counts_from_dynamic(fd, fsize, phdrs, dyn_info) do
    sysv_res =
      if dyn_info.hash_count == 1 do
        with {:ok, off} <- elf64_vaddr_to_offset(phdrs, fsize, dyn_info.hash_vaddr, 8),
             {:ok, <<nbucket::little-32, nchain::little-32>>} <- pread_exact(fd, off, 8),
             true <- nbucket > 0 and nchain > 0,
             total_bytes = (2 + nbucket + nchain) * 4,
             true <- total_bytes <= @max_elf64_meta_bytes,
             {:ok, ^off} <-
               elf64_vaddr_to_offset(phdrs, fsize, dyn_info.hash_vaddr, total_bytes),
             {:ok, hash_bin} <- pread_exact(fd, off + 8, (nbucket + nchain) * 4),
             :ok <- validate_sysv_hash_tables(hash_bin, nbucket, nchain) do
          {:ok, nchain}
        else
          {:error, reason} when is_binary(reason) -> {:error, reason}
          _ -> {:error, "malformed ELF64 DT_HASH table"}
        end
      else
        {:ok, nil}
      end

    gnu_res =
      if dyn_info.gnu_hash_count == 1 do
        resolve_elf64_gnu_hash_dynsym_count(fd, fsize, phdrs, dyn_info.gnu_hash_vaddr)
      else
        {:ok, nil}
      end

    with {:ok, sysv_nchain} <- sysv_res,
         {:ok, gnu_info} <- gnu_res do
      gnu_min_count =
        case gnu_info do
          {:bounded, n} -> n
          {:empty, symoffset} -> symoffset
          nil -> nil
        end

      if is_integer(sysv_nchain) and is_integer(gnu_min_count) and gnu_min_count > sysv_nchain do
        {:error, "inconsistent ELF64 DT_HASH (#{sysv_nchain}) and DT_GNU_HASH (#{gnu_min_count})"}
      else
        {:ok, %{sysv: sysv_nchain, gnu: gnu_info}}
      end
    end
  end

  defp validate_sysv_hash_tables(hash_bin, nbucket, nchain) do
    buckets_bytes = nbucket * 4
    buckets_bin = binary_part(hash_bin, 0, buckets_bytes)
    chains_bin = binary_part(hash_bin, buckets_bytes, nchain * 4)

    buckets_ok? =
      Enum.all?(0..(nbucket - 1), fn i ->
        <<b::little-32>> = binary_part(buckets_bin, i * 4, 4)
        b < nchain
      end)

    cond do
      not buckets_ok? ->
        {:error, "ELF64 DT_HASH bucket entry out of bounds (nchain=#{nchain})"}

      not Enum.all?(0..(nchain - 1), fn j ->
        <<c::little-32>> = binary_part(chains_bin, j * 4, 4)
        c < nchain
      end) ->
        {:error, "ELF64 DT_HASH chain entry out of bounds (nchain=#{nchain})"}

      nchain <= 1 ->
        :ok

      true ->
        Enum.reduce_while(1..(nchain - 1)//1, MapSet.new(), fn start, verified ->
          if MapSet.member?(verified, start) do
            {:cont, verified}
          else
            case walk_sysv_hash_chain(chains_bin, start, MapSet.new(), verified) do
              {:ok, next_verified} -> {:cont, next_verified}
              {:error, _} = err -> {:halt, err}
            end
          end
        end)
        |> case do
          {:error, _} = err -> err
          _ -> :ok
        end
    end
  end

  defp walk_sysv_hash_chain(_chains_bin, 0, path, verified),
    do: {:ok, MapSet.union(verified, path)}

  defp walk_sysv_hash_chain(chains_bin, curr, path, verified) do
    cond do
      MapSet.member?(verified, curr) ->
        {:ok, MapSet.union(verified, path)}

      MapSet.member?(path, curr) ->
        {:error, "cyclic ELF64 DT_HASH chain at symbol index #{curr}"}

      true ->
        <<next::little-32>> = binary_part(chains_bin, curr * 4, 4)
        walk_sysv_hash_chain(chains_bin, next, MapSet.put(path, curr), verified)
    end
  end

  defp resolve_elf64_gnu_hash_dynsym_count(fd, fsize, phdrs, gnu_hash_vaddr) do
    with {:ok, base_off, avail} <- elf64_vaddr_to_offset_and_avail(phdrs, fsize, gnu_hash_vaddr),
         true <- avail >= 16,
         {:ok,
          <<nbuckets::little-32, symoffset::little-32, bloom_size::little-32,
            bloom_shift::little-32>>} <- pread_exact(fd, base_off, 16),
         true <-
           nbuckets > 0 and symoffset > 0 and bloom_size > 0 and
             band(bloom_size, bloom_size - 1) == 0 and bloom_shift < 64,
         buckets_rel = 16 + bloom_size * 8,
         chains_rel = buckets_rel + nbuckets * 4,
         true <- chains_rel <= min(avail, @max_elf64_meta_bytes),
         {:ok, buckets_bin} <- pread_exact(fd, base_off + buckets_rel, nbuckets * 4) do
      bucket_scan =
        Enum.reduce_while(0..(nbuckets - 1), {:ok, 0}, fn i, {:ok, acc} ->
          <<b::little-32>> = binary_part(buckets_bin, i * 4, 4)

          cond do
            b == 0 -> {:cont, {:ok, acc}}
            b < symoffset -> {:halt, {:error, "malformed ELF64 DT_GNU_HASH bucket < symoffset"}}
            true -> {:cont, {:ok, max(acc, b)}}
          end
        end)

      case bucket_scan do
        {:error, _} = err ->
          err

        {:ok, 0} ->
          {:ok, {:empty, symoffset}}

        {:ok, max_bucket} ->
          chain_start = base_off + chains_rel + (max_bucket - symoffset) * 4
          chain_limit = base_off + min(avail, @max_elf64_meta_bytes)

          if chain_start + 4 > chain_limit do
            {:error, "unterminated or out-of-bounds ELF64 DT_GNU_HASH chain"}
          else
            max_words = div(chain_limit - chain_start, 4)

            with {:ok, chain_bin} <- pread_exact(fd, chain_start, max_words * 4) do
              walk_gnu_hash_chain_bin(chain_bin, 0, max_words, max_bucket)
            end
          end
      end
    else
      _ -> {:error, "malformed ELF64 DT_GNU_HASH table"}
    end
  end

  defp walk_gnu_hash_chain_bin(_bin, idx, max_words, _sym_idx) when idx >= max_words do
    {:error, "unterminated or out-of-bounds ELF64 DT_GNU_HASH chain"}
  end

  defp walk_gnu_hash_chain_bin(bin, idx, max_words, sym_idx) do
    <<word::little-32>> = binary_part(bin, idx * 4, 4)

    if band(word, 1) == 1 do
      {:ok, {:bounded, sym_idx + 1}}
    else
      walk_gnu_hash_chain_bin(bin, idx + 1, max_words, sym_idx + 1)
    end
  end

  defp validate_elf64_dynsym_fd(fd, fsize, hdr, phdrs, dyn_info, strict_undef?) do
    with {:ok, hash_counts} <-
           resolve_elf64_dynsym_counts_from_dynamic(fd, fsize, phdrs, dyn_info) do
      if hdr.e_shoff == 0 and hdr.e_shnum == 0 do
        # Stripped section headers: require bounded DT_SYMTAB coverage via DT_HASH
        # or non-empty DT_GNU_HASH (empty DT_GNU_HASH without DT_HASH fails closed).
        count_res =
          cond do
            is_integer(hash_counts.sysv) and hash_counts.sysv > 0 ->
              {:ok, hash_counts.sysv}

            match?({:bounded, n} when is_integer(n) and n > 0, hash_counts.gnu) ->
              {:bounded, n} = hash_counts.gnu
              {:ok, n}

            match?({:empty, _}, hash_counts.gnu) ->
              {:error,
               "ELF64 shared library has stripped section headers and an empty DT_GNU_HASH without DT_HASH to bound DT_SYMTAB"}

            true ->
              {:error,
               "ELF64 shared library has stripped section headers and no valid DT_HASH/DT_GNU_HASH to bound DT_SYMTAB"}
          end

        with {:ok, count} <- count_res do
          if count * 24 <= @max_elf64_meta_bytes do
            bytes = count * 24

            with {:ok, sym_off} <-
                   elf64_vaddr_to_offset(phdrs, fsize, dyn_info.symtab_vaddr, bytes),
                 {:ok, sym_bin} <- pread_exact(fd, sym_off, bytes),
                 :ok <- validate_elf64_dynamic_relocs_fd(fd, fsize, phdrs, dyn_info, count) do
              scan_elf64_dynsym_entries(sym_bin, count, dyn_info.strtab, strict_undef?)
            else
              :error -> {:error, "ELF64 DT_SYMTAB outside PT_LOAD"}
              {:error, _} = err -> err
            end
          else
            {:error, "ELF64 DT_SYMTAB exceeds maximum metadata size"}
          end
        end
      else
        # Section headers present: fail closed if malformed, missing SHT_DYNSYM,
        # or if SHT_DYNSYM.sh_link disagrees with DT_STRTAB / DT_STRSZ.
        with {:ok, sections} <- parse_elf64_sections_fd(fd, fsize, hdr) do
          case Enum.find(sections, &(&1.sh_type == 11)) do
            nil ->
              {:error, "ELF64 shared library is missing SHT_DYNSYM section"}

            dynsym_sec ->
              with {:ok, str_sec} <- fetch_section(sections, dynsym_sec.sh_link),
                   true <-
                     dynsym_sec.sh_entsize == 24 and dynsym_sec.sh_size > 0 and
                       dynsym_sec.sh_size <= @max_elf64_meta_bytes and
                       rem(dynsym_sec.sh_size, 24) == 0 and
                       dynsym_sec.sh_offset + dynsym_sec.sh_size <= fsize,
                   :ok <- check_linked_dynstr_section(str_sec, dyn_info, "SHT_DYNSYM"),
                   {:ok, dyn_sym_off} <-
                     elf64_vaddr_to_offset(
                       phdrs,
                       fsize,
                       dyn_info.symtab_vaddr,
                       dynsym_sec.sh_size
                     ),
                   true <- dyn_sym_off == dynsym_sec.sh_offset,
                   count = div(dynsym_sec.sh_size, 24),
                   true <- hash_counts_compatible?(count, hash_counts),
                   :ok <- validate_elf64_dynamic_relocs_fd(fd, fsize, phdrs, dyn_info, count),
                   {:ok, sym_bin} <- pread_exact(fd, dynsym_sec.sh_offset, dynsym_sec.sh_size) do
                scan_elf64_dynsym_entries(sym_bin, count, dyn_info.strtab, strict_undef?)
              else
                {:error, reason} when is_binary(reason) -> {:error, reason}
                _ -> {:error, "malformed ELF64 .dynsym or linked SHT_STRTAB section"}
              end
          end
        else
          {:error, reason} ->
            {:error, "malformed ELF64 section header table: #{inspect(reason)}"}
        end
      end
    end
  end

  defp check_linked_dynstr_section(str_sec, dyn_info, label) do
    cond do
      str_sec.sh_type != 3 ->
        {:error, "ELF64 #{label} sh_link does not reference an SHT_STRTAB section"}

      str_sec.sh_offset != dyn_info.strtab_off or str_sec.sh_size != dyn_info.strsz ->
        {:error, "ELF64 #{label} linked SHT_STRTAB disagrees with DT_STRTAB / DT_STRSZ"}

      true ->
        :ok
    end
  end

  defp validate_elf64_dynamic_relocs_fd(fd, fsize, phdrs, dyn_info, sym_count) do
    tables =
      []
      |> then(fn acc ->
        if dyn_info.rela_count == 1 and dyn_info.relasz > 0,
          do: [{dyn_info.rela_vaddr, dyn_info.relasz, 24, "DT_RELA"} | acc],
          else: acc
      end)
      |> then(fn acc ->
        if dyn_info.rel_count == 1 and dyn_info.relsz > 0,
          do: [{dyn_info.rel_vaddr, dyn_info.relsz, 16, "DT_REL"} | acc],
          else: acc
      end)
      |> then(fn acc ->
        if dyn_info.jmprel_count == 1 and dyn_info.pltrelsz > 0 do
          entsize = if dyn_info.pltrel == 7, do: 24, else: 16
          [{dyn_info.jmprel_vaddr, dyn_info.pltrelsz, entsize, "DT_JMPREL"} | acc]
        else
          acc
        end
      end)

    Enum.reduce_while(tables, :ok, fn {vaddr, sz, entsize, label}, :ok ->
      with true <- sz <= @max_elf64_meta_bytes and rem(sz, entsize) == 0,
           {:ok, off} <- elf64_vaddr_to_offset(phdrs, fsize, vaddr, sz),
           {:ok, rel_bin} <- pread_exact(fd, off, sz) do
        n = div(sz, entsize)

        case Enum.reduce_while(0..(n - 1)//1, :ok, fn i, :ok ->
               <<_r_offset::little-64, r_info::little-64>> = binary_part(rel_bin, i * entsize, 16)
               r_sym = bsr(r_info, 32)

               if r_sym >= sym_count do
                 {:halt,
                  {:error,
                   "ELF64 #{label} relocation references out-of-bounds .dynsym index #{r_sym} (count=#{sym_count})"}}
               else
                 {:cont, :ok}
               end
             end) do
          :ok -> {:cont, :ok}
          {:error, _} = err -> {:halt, err}
        end
      else
        {:error, reason} when is_binary(reason) -> {:halt, {:error, reason}}
        _ -> {:halt, {:error, "malformed or out-of-bounds ELF64 #{label} relocation table"}}
      end
    end)
  end

  defp hash_counts_compatible?(count, %{sysv: sysv, gnu: gnu}) do
    sysv_ok? = is_nil(sysv) or count == sysv

    gnu_ok? =
      case gnu do
        nil -> true
        {:empty, symoffset} -> count >= symoffset
        {:bounded, gnu_count} -> count >= gnu_count
      end

    sysv_ok? and gnu_ok?
  end

  defp scan_elf64_dynsym_entries(_sym_bin, count, _strtab, _strict_undef?) when count <= 1,
    do: :ok

  defp scan_elf64_dynsym_entries(sym_bin, count, strtab, strict_undef?) do
    Enum.reduce_while(1..(count - 1)//1, :ok, fn i, :ok ->
      <<st_name::little-32, _st_info::8, _st_other::8, st_shndx::little-16, _st_value::little-64,
        _st_size::little-64>> = binary_part(sym_bin, i * 24, 24)

      if st_shndx == 0 and st_name != 0 do
        case read_cstr(strtab, st_name) do
          {:ok, name} ->
            cond do
              modular_runtime_symbol?(name) ->
                {:halt,
                 {:error,
                  "ELF64 shared library has forbidden Modular runtime undefined symbol #{inspect(name)}"}}

              strict_undef? and not MapSet.member?(@elf_allowed_undef_symbols, name) ->
                hint =
                  if String.starts_with?(name, "__") do
                    " (raw ELF linker does not supply libgcc/compiler-rt builtins for this target; " <>
                      "pass a target cross-CC/zig via :cross_cc or target a CPU with native instruction support)"
                  else
                    ""
                  end

                {:halt,
                 {:error,
                  "ELF64 standalone shared library has unexpected undefined symbol #{inspect(name)}#{hint}"}}

              true ->
                {:cont, :ok}
            end

          :error ->
            {:halt, {:error, "invalid ELF64 .dynsym symbol name offset"}}
        end
      else
        {:cont, :ok}
      end
    end)
  end

  defp modular_runtime_symbol?(name) when is_binary(name) do
    Enum.any?(
      ["KGEN_", "_AsyncRT", "AsyncRT", "MGPRT", "M_Async", "max_"],
      &String.starts_with?(name, &1)
    )
  end

  @doc false
  @spec extract_elf64_min_glibc_version(String.t() | nil) ::
          {:ok, {non_neg_integer(), non_neg_integer()}} | :none | {:error, String.t()}
  def extract_elf64_min_glibc_version(nil), do: :none

  def extract_elf64_min_glibc_version(path) when is_binary(path) do
    with_elf64_fd(path, fn fd, fsize ->
      with {:ok, hdr} <- parse_elf64_header_fd(fd, fsize, 3),
           {:ok, phdrs} <- parse_elf64_phdrs_fd(fd, fsize, hdr),
           :ok <- validate_elf64_loads(phdrs, fsize),
           {:ok, dyn_info} <- validate_elf64_dynamic_fd(fd, fsize, phdrs, nil),
           {:ok, versions} <-
             parse_elf64_verneed_glibc_versions_fd(fd, fsize, hdr, phdrs, dyn_info, nil) do
        case versions do
          [_ | _] -> {:ok, Enum.max(versions)}
          [] -> :none
        end
      end
    end)
  end

  defp parse_elf64_verneed_glibc_versions_fd(fd, fsize, hdr, phdrs, dyn_info, expected_libc_env) do
    effective_libc_env = expected_libc_env || Map.get(dyn_info, :libc_family)

    sec_check =
      if hdr.e_shoff == 0 and hdr.e_shnum == 0 do
        {:ok, nil}
      else
        case parse_elf64_sections_fd(fd, fsize, hdr) do
          {:ok, sections} ->
            case Enum.filter(sections, &(&1.sh_type == 0x6FFFFFFE)) do
              [] ->
                {:ok, nil}

              [ver_sec] ->
                with {:ok, str_sec} <- fetch_section(sections, ver_sec.sh_link),
                     true <-
                       str_sec.sh_type == 3 and
                         str_sec.sh_offset == dyn_info.strtab_off and
                         str_sec.sh_size == dyn_info.strsz,
                     true <-
                       ver_sec.sh_size <= @max_elf64_meta_bytes and
                         ver_sec.sh_offset + ver_sec.sh_size <= fsize do
                  cond do
                    dyn_info.verneed_count == 0 ->
                      {:error, "ELF64 SHT_GNU_verneed present without DT_VERNEED"}

                    ver_sec.sh_addr != dyn_info.verneed_vaddr ->
                      {:error,
                       "ELF64 SHT_GNU_verneed sh_addr (#{ver_sec.sh_addr}) disagrees with DT_VERNEED (#{dyn_info.verneed_vaddr})"}

                    ver_sec.sh_info != dyn_info.verneednum ->
                      {:error,
                       "ELF64 SHT_GNU_verneed sh_info (#{ver_sec.sh_info}) disagrees with DT_VERNEEDNUM (#{dyn_info.verneednum})"}

                    true ->
                      {:ok, ver_sec}
                  end
                else
                  _ -> {:error, "malformed ELF64 SHT_GNU_verneed or linked SHT_STRTAB section"}
                end

              [_ | _] ->
                {:error, "duplicate ELF64 SHT_GNU_verneed sections"}
            end

          {:error, reason} ->
            {:error, "malformed ELF64 section header table: #{inspect(reason)}"}
        end
      end

    with {:ok, ver_sec} <- sec_check do
      if dyn_info.verneed_count == 0 do
        {:ok, []}
      else
        cond do
          dyn_info.verneednum == 0 or dyn_info.verneednum > 4096 ->
            {:error, "invalid ELF64 DT_VERNEEDNUM #{dyn_info.verneednum}"}

          true ->
            with {:ok, off, avail} <-
                   elf64_vaddr_to_offset_and_avail(phdrs, fsize, dyn_info.verneed_vaddr),
                 true <- is_nil(ver_sec) or ver_sec.sh_offset == off,
                 sec_cap = if(is_nil(ver_sec), do: avail, else: min(avail, ver_sec.sh_size)),
                 read_len = min(sec_cap, @max_elf64_meta_bytes),
                 {:ok, ver_bin} <- pread_exact(fd, off, read_len),
                 needed_set = MapSet.new(Map.get(dyn_info, :needed_names, [])),
                 {:ok, versions, _spans, _aux_total} <-
                   parse_verneed_chain_strict(
                     ver_bin,
                     0,
                     dyn_info.verneednum,
                     dyn_info.strtab,
                     needed_set,
                     effective_libc_env,
                     [],
                     [],
                     0
                   ) do
              if effective_libc_env == :musl and versions != [] do
                {:error, "ELF64 musl target binary contains contradictory GLIBC DT_VERNEED tags"}
              else
                {:ok, versions}
              end
            else
              false -> {:error, "ELF64 SHT_GNU_verneed offset disagrees with DT_VERNEED"}
              :error -> {:error, "ELF64 DT_VERNEED outside PT_LOAD"}
              {:error, _} = err -> err
            end
        end
      end
    end
  end

  defp record_non_overlapping_span(spans, pos, len) do
    end_pos = pos + len

    if Enum.any?(spans, fn {s, e} -> pos < e and s < end_pos end) do
      {:error, "overlapping ELF64 DT_VERNEED / Vernaux records at offset #{pos}"}
    else
      {:ok, [{pos, end_pos} | spans]}
    end
  end

  defp parse_verneed_chain_strict(
         _bin,
         _pos,
         0,
         _strtab,
         _needed_set,
         _libc_env,
         acc,
         spans,
         aux_total
       ),
       do: {:ok, acc, spans, aux_total}

  defp parse_verneed_chain_strict(
         bin,
         pos,
         rem_cnt,
         _strtab,
         _needed_set,
         _libc_env,
         _acc,
         _spans,
         _aux_total
       )
       when pos + 16 > byte_size(bin) and rem_cnt > 0 do
    {:error, "truncated ELF64 DT_VERNEED entry"}
  end

  defp parse_verneed_chain_strict(
         bin,
         pos,
         rem_cnt,
         strtab,
         needed_set,
         libc_env,
         acc,
         spans,
         aux_total
       ) do
    <<vn_version::little-16, vn_cnt::little-16, vn_file::little-32, vn_aux::little-32,
      vn_next::little-32>> = binary_part(bin, pos, 16)

    with {:ok, spans} <- record_non_overlapping_span(spans, pos, 16),
         {:ok, file_name} <-
           (case read_cstr(strtab, vn_file) do
              {:ok, name} -> {:ok, name}
              :error -> {:error, "invalid ELF64 Verneed vn_file string offset"}
            end) do
      cond do
        vn_version != 1 ->
          {:error, "unsupported ELF64 Verneed vn_version=#{vn_version} (expected 1)"}

        not allowed_linux_standalone_dep?(file_name, libc_env) ->
          {:error, "disallowed or incompatible ELF64 Verneed library #{inspect(file_name)}"}

        not MapSet.member?(needed_set, file_name) ->
          {:error, "ELF64 Verneed library #{inspect(file_name)} is not declared in DT_NEEDED"}

        vn_cnt == 0 ->
          {:error, "invalid ELF64 Verneed entry with vn_cnt=0"}

        vn_aux < 16 ->
          {:error, "invalid ELF64 Verneed vn_aux offset #{vn_aux}"}

        rem_cnt > 1 and vn_next < 16 ->
          {:error, "truncated ELF64 Verneed chain (vn_next=#{vn_next} with #{rem_cnt} remaining)"}

        rem_cnt == 1 and vn_next != 0 ->
          {:error, "malformed ELF64 Verneed terminator (expected vn_next=0, got #{vn_next})"}

        true ->
          with {:ok, next_acc, spans, aux_total} <-
                 parse_vernaux_chain_strict(
                   bin,
                   pos + vn_aux,
                   vn_cnt,
                   strtab,
                   libc_env,
                   acc,
                   spans,
                   aux_total
                 ) do
            if rem_cnt == 1 do
              {:ok, next_acc, spans, aux_total}
            else
              parse_verneed_chain_strict(
                bin,
                pos + vn_next,
                rem_cnt - 1,
                strtab,
                needed_set,
                libc_env,
                next_acc,
                spans,
                aux_total
              )
            end
          end
      end
    end
  end

  defp parse_vernaux_chain_strict(_bin, _pos, 0, _strtab, _libc_env, acc, spans, aux_total),
    do: {:ok, acc, spans, aux_total}

  defp parse_vernaux_chain_strict(_bin, _pos, _cnt, _strtab, _libc_env, _acc, _spans, aux_total)
       when aux_total >= 4096 do
    {:error, "excessive ELF64 Vernaux entry count"}
  end

  defp parse_vernaux_chain_strict(bin, pos, cnt, _strtab, _libc_env, _acc, _spans, _aux_total)
       when pos + 16 > byte_size(bin) and cnt > 0 do
    {:error, "truncated ELF64 Vernaux entry"}
  end

  defp parse_vernaux_chain_strict(bin, pos, cnt, strtab, libc_env, acc, spans, aux_total) do
    <<_vna_hash::little-32, _vna_flags::little-16, _vna_other::little-16, vna_name::little-32,
      vna_next::little-32>> = binary_part(bin, pos, 16)

    with {:ok, spans} <- record_non_overlapping_span(spans, pos, 16) do
      case read_cstr(strtab, vna_name) do
        :error ->
          {:error, "invalid ELF64 Vernaux vna_name string offset"}

        {:ok, ""} ->
          {:error, "empty ELF64 Vernaux version name"}

        {:ok, ver_name} ->
          ver_res =
            case ver_name do
              "GLIBC_ABI_DT_RELR" ->
                {:ok, [{2, 36} | acc]}

              "GLIBC_" <> ver_str ->
                case Regex.run(~r/\A(\d{1,6})\.(\d{1,6})(?:\.(\d{1,6}))?\z/, ver_str) do
                  [_, maj, min | _] ->
                    {:ok, [{String.to_integer(maj), String.to_integer(min)} | acc]}

                  _ ->
                    {:error, "unrecognized or malformed ELF64 GLIBC version #{inspect(ver_name)}"}
                end

              _ ->
                {:ok, acc}
            end

          with {:ok, next_acc} <- ver_res do
            cond do
              cnt > 1 and vna_next < 16 ->
                {:error,
                 "truncated ELF64 Vernaux chain (vna_next=#{vna_next} with #{cnt} remaining)"}

              cnt == 1 and vna_next != 0 ->
                {:error,
                 "malformed ELF64 Vernaux terminator (expected vna_next=0, got #{vna_next})"}

              cnt == 1 ->
                {:ok, next_acc, spans, aux_total + 1}

              true ->
                parse_vernaux_chain_strict(
                  bin,
                  pos + vna_next,
                  cnt - 1,
                  strtab,
                  libc_env,
                  next_acc,
                  spans,
                  aux_total + 1
                )
            end
          end
      end
    end
  end

  @doc false
  @spec extract_elf64_riscv_arch_string(String.t()) ::
          {:ok, String.t()} | :none | {:error, String.t()}
  def extract_elf64_riscv_arch_string(path) when is_binary(path) do
    with_elf64_fd(path, fn fd, fsize ->
      case parse_elf64_header_any_type_fd(fd, fsize) do
        {:ok, hdr} ->
          extract_elf64_riscv_arch_string_fd(fd, fsize, hdr, nil)

        {:error, reason} when is_binary(reason) ->
          {:error, reason}

        {:error, reason} ->
          {:error, "invalid ELF64 header (#{inspect(reason)})"}
      end
    end)
  end

  @doc false
  @spec extract_elf64_riscv_arch_requirements(String.t()) ::
          {:ok, {[atom()], [String.t()]}} | :none | {:error, String.t()}
  def extract_elf64_riscv_arch_requirements(path) when is_binary(path) do
    case extract_elf64_riscv_arch_string(path) do
      {:ok, arch} -> Hardware.extract_riscv64_arch_string_requirements_checked(arch)
      :none -> :none
      {:error, _} = err -> err
    end
  end

  defp validate_elf64_riscv_attributes_fd(_fd, _fsize, %{e_machine: m}, _phdrs, _req?)
       when m != 243,
       do: :ok

  defp validate_elf64_riscv_attributes_fd(fd, fsize, hdr, phdrs, require_attrs?) do
    case extract_elf64_riscv_arch_string_fd(fd, fsize, hdr, phdrs) do
      {:ok, _arch} ->
        :ok

      :none ->
        if require_attrs? do
          {:error,
           "ELF64 RISC-V binary is missing required .riscv.attributes / PT_RISCV_ATTRIBUTES Tag_RISCV_arch metadata"}
        else
          :ok
        end

      {:error, _} = err ->
        err
    end
  end

  defp extract_elf64_riscv_arch_string_fd(_fd, _fsize, %{e_machine: m}, _phdrs) when m != 243,
    do: :none

  defp extract_elf64_riscv_arch_string_fd(fd, fsize, hdr, phdrs_opt) do
    sec_spans_res =
      if hdr.e_shoff == 0 and hdr.e_shnum == 0 do
        {:ok, []}
      else
        case parse_elf64_sections_fd(fd, fsize, hdr) do
          {:ok, sections} ->
            spans =
              sections
              |> Enum.filter(&(&1.sh_type == 0x70000003))
              |> Enum.map(&{&1.sh_offset, &1.sh_size})

            {:ok, spans}

          {:error, reason} ->
            {:error, "malformed ELF64 section header table: #{inspect(reason)}"}
        end
      end

    phdr_spans_res =
      cond do
        is_list(phdrs_opt) ->
          spans =
            phdrs_opt
            |> Enum.filter(&(&1.p_type == 0x70000003))
            |> Enum.map(&{&1.p_offset, &1.p_filesz})

          {:ok, spans}

        hdr.e_type == 3 and hdr.e_phnum > 0 ->
          if hdr.e_phentsize != 56 or hdr.e_phnum > 256 do
            {:error, "invalid ELF64 program header metadata"}
          else
            with {:ok, phdrs} <- parse_elf64_phdrs_fd(fd, fsize, hdr) do
              spans =
                phdrs
                |> Enum.filter(&(&1.p_type == 0x70000003))
                |> Enum.map(&{&1.p_offset, &1.p_filesz})

              {:ok, spans}
            end
          end

        true ->
          {:ok, []}
      end

    with {:ok, sec_spans} <- sec_spans_res,
         {:ok, phdr_spans} <- phdr_spans_res do
      all_spans = sec_spans ++ phdr_spans

      cond do
        all_spans == [] ->
          :none

        not Enum.all?(all_spans, fn {off, sz} ->
          sz > 0 and sz <= @max_elf64_meta_bytes and off <= fsize and sz <= fsize - off
        end) ->
          {:error, "invalid or out-of-bounds ELF64 .riscv.attributes section or segment"}

        true ->
          all_spans
          |> Enum.uniq()
          |> Enum.reduce_while({:ok, {[], [], {%{}, %{}}}}, fn {off, sz},
                                                               {:ok,
                                                                {file_acc, scoped_acc, num_acc}} ->
            with {:ok, bin} <- pread_exact(fd, off, sz),
                 {:ok, {file_arches, scoped_arches, next_num_acc}} <-
                   parse_riscv_attributes_arch_strict(bin, num_acc) do
              {:cont,
               {:ok,
                {Enum.reverse(file_arches, file_acc), Enum.reverse(scoped_arches, scoped_acc),
                 next_num_acc}}}
            else
              {:error, _} = err -> {:halt, err}
            end
          end)
          |> case do
            {:error, _} = err ->
              err

            {:ok, {rev_file_arches, rev_scoped_arches, _num_tags}} ->
              file_arches = Enum.reverse(rev_file_arches)
              scoped_arches = Enum.reverse(rev_scoped_arches)

              case Enum.uniq_by(file_arches, &String.downcase/1) do
                [] ->
                  :none

                [single] ->
                  single_low = String.downcase(single)

                  conflicting_scoped =
                    scoped_arches
                    |> Enum.reject(fn {_scope, arch} -> String.downcase(arch) == single_low end)
                    |> Enum.uniq_by(fn {scope, arch} -> {scope, String.downcase(arch)} end)

                  if conflicting_scoped == [] do
                    {:ok, single}
                  else
                    scoped_desc =
                      Enum.map_join(conflicting_scoped, ", ", fn {scope, arch} ->
                        "#{scope}=#{inspect(arch)}"
                      end)

                    {:error,
                     "conflicting scoped Tag_RISCV_arch attributes in .riscv.attributes " <>
                       "(Tag_file=#{inspect(single)}, #{scoped_desc})"}
                  end

                conflicting ->
                  {:error,
                   "conflicting Tag_RISCV_arch attributes in .riscv.attributes: #{inspect(conflicting)}"}
              end
          end
      end
    end
  end

  defp parse_elf64_header_any_type_fd(fd, fsize) do
    if fsize < 64 do
      {:error, :truncated}
    else
      with {:ok, hdr_bin} <- pread_exact(fd, 0, 64) do
        case hdr_bin do
          <<0x7F, ?E, ?L, ?F, 2, 1, 1, _osabi, _pad::binary-size(8), e_type::little-16,
            e_machine::little-16, 1::little-32, _e_entry::little-64, e_phoff::little-64,
            e_shoff::little-64, e_flags::little-32, 64::little-16, e_phentsize::little-16,
            e_phnum::little-16, e_shentsize::little-16, e_shnum::little-16,
            _e_shstrndx::little-16>>
          when e_type in [1, 3] ->
            {:ok,
             %{
               e_type: e_type,
               e_machine: e_machine,
               e_flags: e_flags,
               e_phoff: e_phoff,
               e_phentsize: e_phentsize,
               e_phnum: e_phnum,
               e_shoff: e_shoff,
               e_shentsize: e_shentsize,
               e_shnum: e_shnum
             }}

          _ ->
            {:error, :invalid}
        end
      end
    end
  end

  defp parse_riscv_attributes_arch_strict(<<"A", rest::binary>>, num_tags_state)
       when byte_size(rest) > 0 do
    with {:ok, {file_acc, scoped_acc, next_num_tags_state}} <-
           parse_riscv_attr_vendor_subsections(rest, {[], [], num_tags_state}) do
      {:ok, {Enum.reverse(file_acc), Enum.reverse(scoped_acc), next_num_tags_state}}
    end
  end

  defp parse_riscv_attributes_arch_strict(<<"A">>, _num_tags_state),
    do: {:error, "empty .riscv.attributes section (missing vendor subsections)"}

  defp parse_riscv_attributes_arch_strict(_, _num_tags_state),
    do: {:error, "malformed .riscv.attributes format version (expected 'A')"}

  defp parse_riscv_attr_vendor_subsections(<<>>, acc), do: {:ok, acc}

  defp parse_riscv_attr_vendor_subsections(<<len::little-32, _::binary>> = bin, acc)
       when len >= 5 and len <= byte_size(bin) do
    payload = binary_part(bin, 4, len - 4)
    tail = binary_part(bin, len, byte_size(bin) - len)

    case read_cstr(payload, 0) do
      {:ok, ""} ->
        {:error, "empty vendor name in .riscv.attributes"}

      {:ok, "riscv"} ->
        name_len = byte_size("riscv") + 1
        sub_bin = binary_part(payload, name_len, byte_size(payload) - name_len)

        if byte_size(sub_bin) == 0 do
          {:error, "empty \"riscv\" vendor subsection in .riscv.attributes"}
        else
          with {:ok, next_acc} <- parse_riscv_attr_sub_subsections(sub_bin, acc) do
            parse_riscv_attr_vendor_subsections(tail, next_acc)
          end
        end

      {:ok, other} ->
        {:error, "unknown vendor subsection #{inspect(other)} in .riscv.attributes"}

      :error ->
        {:error, "unterminated vendor name in .riscv.attributes"}
    end
  end

  defp parse_riscv_attr_vendor_subsections(_, _acc),
    do: {:error, "truncated or out-of-bounds .riscv.attributes vendor subsection"}

  defp parse_riscv_attr_sub_subsections(<<>>, acc), do: {:ok, acc}

  defp parse_riscv_attr_sub_subsections(
         bin,
         {file_acc, scoped_acc, {file_num_tags, scoped_num_tags}}
       )
       when byte_size(bin) >= 5 do
    with {:ok, sub_tag, rest1} <- read_uleb128(bin),
         <<sub_len::little-32, _::binary>> <- rest1 do
      tag_bytes = byte_size(bin) - byte_size(rest1)

      if sub_len >= tag_bytes + 4 and sub_len <= byte_size(bin) do
        body_off = tag_bytes + 4
        body = binary_part(bin, body_off, sub_len - body_off)
        tail = binary_part(bin, sub_len, byte_size(bin) - sub_len)

        cond do
          sub_tag == 1 ->
            if byte_size(body) == 0 do
              {:error, "empty .riscv.attributes Tag_file subsection"}
            else
              with {:ok, {next_file_acc, next_file_num_tags}} <-
                     parse_riscv_attr_tags(body, file_acc, file_num_tags, "Tag_file subsection") do
                parse_riscv_attr_sub_subsections(
                  tail,
                  {next_file_acc, scoped_acc, {next_file_num_tags, scoped_num_tags}}
                )
              end
            end

          sub_tag in [2, 3] ->
            scope_tag_name = if sub_tag == 2, do: "Tag_section", else: "Tag_symbol"
            scope_label = "#{scope_tag_name} subsection"

            with {:ok, target_indices, attr_body} <-
                   parse_riscv_attr_scope_targets(body, scope_label) do
              if byte_size(attr_body) == 0 do
                {:error, "empty .riscv.attributes #{scope_label}"}
              else
                with {:ok, {rev_sub_arches, sub_num_tags}} <-
                       parse_riscv_attr_tags(attr_body, [], %{}, scope_label),
                     {:ok, next_scoped_num_tags} <-
                       merge_riscv_scoped_num_tags(
                         scoped_num_tags,
                         sub_tag,
                         scope_tag_name,
                         scope_label,
                         target_indices,
                         sub_num_tags
                       ) do
                  sub_arches = Enum.reverse(rev_sub_arches)

                  case Enum.uniq_by(sub_arches, &String.downcase/1) do
                    [_, _ | _] = conflicting ->
                      {:error,
                       "conflicting Tag_RISCV_arch attributes in .riscv.attributes #{scope_label}: #{inspect(conflicting)}"}

                    _ ->
                      tagged_arches = Enum.map(sub_arches, &{scope_tag_name, &1})

                      parse_riscv_attr_sub_subsections(
                        tail,
                        {file_acc, Enum.reverse(tagged_arches, scoped_acc),
                         {file_num_tags, next_scoped_num_tags}}
                      )
                  end
                end
              end
            end

          true ->
            {:error, "invalid .riscv.attributes sub-subsection scope tag #{sub_tag}"}
        end
      else
        {:error, "out-of-bounds .riscv.attributes sub-subsection length #{sub_len}"}
      end
    else
      _ -> {:error, "malformed .riscv.attributes sub-subsection header"}
    end
  end

  defp parse_riscv_attr_sub_subsections(_, _acc),
    do: {:error, "truncated .riscv.attributes sub-subsection"}

  defp parse_riscv_attr_scope_targets(bin, scope_label) do
    do_parse_riscv_attr_scope_targets(bin, scope_label, [])
  end

  defp do_parse_riscv_attr_scope_targets(<<>>, scope_label, _acc) do
    {:error, "unterminated target index list in .riscv.attributes #{scope_label}"}
  end

  defp do_parse_riscv_attr_scope_targets(bin, scope_label, acc) do
    case read_uleb128(bin) do
      {:ok, 0, rest} ->
        if acc != [] do
          {:ok, acc |> Enum.reverse() |> Enum.uniq(), rest}
        else
          {:error, "empty target index list in .riscv.attributes #{scope_label}"}
        end

      {:ok, idx, rest} ->
        do_parse_riscv_attr_scope_targets(rest, scope_label, [idx | acc])

      :error ->
        {:error, "malformed ULEB128 target index in .riscv.attributes #{scope_label}"}
    end
  end

  defp merge_riscv_scoped_num_tags(
         scoped_num_tags,
         sub_tag,
         scope_tag_name,
         scope_label,
         target_indices,
         sub_num_tags
       ) do
    Enum.reduce_while(target_indices, {:ok, scoped_num_tags}, fn idx, {:ok, acc_map} ->
      Enum.reduce_while(sub_num_tags, {:ok, acc_map}, fn {tag, val}, {:ok, m} ->
        key = {sub_tag, idx, tag}

        case Map.fetch(m, key) do
          {:ok, ^val} ->
            {:cont, {:ok, m}}

          {:ok, prev_val} ->
            {:halt,
             {:error,
              "conflicting #{riscv_attr_tag_name(tag)} attributes for #{scope_tag_name} index #{idx} in .riscv.attributes #{scope_label} (#{prev_val} vs #{val})"}}

          :error ->
            {:cont, {:ok, Map.put(m, key, val)}}
        end
      end)
      |> case do
        {:ok, next_m} -> {:cont, {:ok, next_m}}
        {:error, _} = err -> {:halt, err}
      end
    end)
  end

  defp parse_riscv_attr_tags(<<>>, found, seen_num_tags, _scope_label),
    do: {:ok, {found, seen_num_tags}}

  defp parse_riscv_attr_tags(bin, found, seen_num_tags, scope_label) do
    case read_uleb128(bin) do
      {:ok, 0, _rest} ->
        {:error, "invalid tag 0 in .riscv.attributes #{scope_label}"}

      {:ok, tag, _rest} when tag in [1, 2, 3] ->
        {:error, "invalid reserved scope tag #{tag} in .riscv.attributes #{scope_label}"}

      {:ok, 5, rest} ->
        case read_cstr(rest, 0) do
          {:ok, str} ->
            skip = byte_size(str) + 1
            next_rest = binary_part(rest, skip, byte_size(rest) - skip)

            case Hardware.parse_riscv64_elf_arch_string(str) do
              {:ok, _tokens} ->
                parse_riscv_attr_tags(next_rest, [str | found], seen_num_tags, scope_label)

              {:error, reason} ->
                {:error,
                 "empty or malformed Tag_RISCV_arch #{inspect(str)} in .riscv.attributes #{scope_label} (#{reason})"}
            end

          :error ->
            {:error, "unterminated string attribute in .riscv.attributes #{scope_label}"}
        end

      {:ok, tag, rest} when tag in [4, 6, 8, 10, 12, 14, 16] ->
        case read_uleb128(rest) do
          {:ok, val, next_rest} ->
            if not valid_riscv_numeric_attr_value?(tag, val) do
              {:error,
               "invalid #{riscv_attr_tag_name(tag)} value #{val} in .riscv.attributes #{scope_label}"}
            else
              case Map.fetch(seen_num_tags, tag) do
                {:ok, ^val} ->
                  parse_riscv_attr_tags(next_rest, found, seen_num_tags, scope_label)

                {:ok, prev_val} ->
                  {:error,
                   "conflicting #{riscv_attr_tag_name(tag)} attributes in .riscv.attributes #{scope_label} (#{prev_val} vs #{val})"}

                :error ->
                  parse_riscv_attr_tags(
                    next_rest,
                    found,
                    Map.put(seen_num_tags, tag, val),
                    scope_label
                  )
              end
            end

          :error ->
            {:error, "malformed ULEB128 attribute value in .riscv.attributes #{scope_label}"}
        end

      {:ok, tag, rest} when rem(tag, 128) >= 64 ->
        if band(tag, 1) == 1 do
          case read_cstr(rest, 0) do
            {:ok, str} ->
              skip = byte_size(str) + 1
              next_rest = binary_part(rest, skip, byte_size(rest) - skip)
              parse_riscv_attr_tags(next_rest, found, seen_num_tags, scope_label)

            :error ->
              {:error, "unterminated string attribute in .riscv.attributes #{scope_label}"}
          end
        else
          case read_uleb128(rest) do
            {:ok, _val, next_rest} ->
              parse_riscv_attr_tags(next_rest, found, seen_num_tags, scope_label)

            :error ->
              {:error, "malformed ULEB128 attribute value in .riscv.attributes #{scope_label}"}
          end
        end

      {:ok, tag, _rest} ->
        {:error, "unsupported mandatory attribute tag #{tag} in .riscv.attributes #{scope_label}"}

      :error ->
        {:error, "malformed ULEB128 attribute tag in .riscv.attributes #{scope_label}"}
    end
  end

  defp valid_riscv_numeric_attr_value?(4, val),
    do: val == 0 or (val >= 4 and band(val, val - 1) == 0)

  defp valid_riscv_numeric_attr_value?(6, val), do: val in [0, 1]
  defp valid_riscv_numeric_attr_value?(tag, val) when tag in [8, 10, 12], do: val >= 0
  defp valid_riscv_numeric_attr_value?(14, val), do: val in [0, 1, 2, 3]
  defp valid_riscv_numeric_attr_value?(16, val), do: val in [0, 1, 2, 3]

  defp riscv_attr_tag_name(4), do: "Tag_RISCV_stack_align"
  defp riscv_attr_tag_name(6), do: "Tag_RISCV_unaligned_access"
  defp riscv_attr_tag_name(8), do: "Tag_RISCV_priv_spec"
  defp riscv_attr_tag_name(10), do: "Tag_RISCV_priv_spec_minor"
  defp riscv_attr_tag_name(12), do: "Tag_RISCV_priv_spec_revision"
  defp riscv_attr_tag_name(14), do: "Tag_RISCV_atomic_abi"
  defp riscv_attr_tag_name(16), do: "Tag_RISCV_x3_reg_usage"

  defp read_uleb128(bin), do: do_read_uleb128(bin, 0, 0)

  defp do_read_uleb128(<<byte, rest::binary>>, shift, acc)
       when shift < 63 or (shift == 63 and byte <= 1) do
    val = bor(acc, bsl(band(byte, 0x7F), shift))

    if band(byte, 0x80) == 0 do
      {:ok, val, rest}
    else
      do_read_uleb128(rest, shift + 7, val)
    end
  end

  defp do_read_uleb128(_, _, _), do: :error

  defp parse_elf64_sections_fd(_fd, _fsize, %{e_shoff: 0}), do: {:error, :no_sections}
  defp parse_elf64_sections_fd(_fd, _fsize, %{e_shnum: 0}), do: {:error, :no_sections}

  defp parse_elf64_sections_fd(fd, fsize, %{e_shoff: shoff, e_shentsize: 64, e_shnum: shnum})
       when shnum <= 4096 do
    total = shnum * 64

    if shoff + total > fsize do
      {:error, :out_of_bounds}
    else
      with {:ok, sec_bin} <- pread_exact(fd, shoff, total) do
        secs =
          for i <- 0..(shnum - 1) do
            <<_sh_name::little-32, sh_type::little-32, sh_flags::little-64, sh_addr::little-64,
              sh_offset::little-64, sh_size::little-64, sh_link::little-32, sh_info::little-32,
              _sh_addralign::little-64, sh_entsize::little-64>> = binary_part(sec_bin, i * 64, 64)

            %{
              sh_type: sh_type,
              sh_flags: sh_flags,
              sh_addr: sh_addr,
              sh_offset: sh_offset,
              sh_size: sh_size,
              sh_link: sh_link,
              sh_info: sh_info,
              sh_entsize: sh_entsize
            }
          end

        if Enum.all?(secs, fn s -> s.sh_type == 8 or s.sh_offset + s.sh_size <= fsize end) do
          {:ok, secs}
        else
          {:error, :section_oob}
        end
      end
    end
  end

  defp parse_elf64_sections_fd(_, _, _), do: {:error, :invalid_sections}

  defp fetch_section(sections, idx) when idx >= 0 and idx < length(sections) do
    {:ok, Enum.at(sections, idx)}
  end

  defp fetch_section(_, _), do: :error

  defp read_cstr(bin, off) when off >= 0 and off < byte_size(bin) do
    rest_len = byte_size(bin) - off

    case :binary.match(bin, <<0>>, scope: {off, rest_len}) do
      {nul_pos, 1} -> {:ok, binary_part(bin, off, nul_pos - off)}
      :nomatch -> :error
    end
  end

  defp read_cstr(_, _), do: :error

  defp standalone_cpu_candidate?(:cpu, source) when is_binary(source) do
    not String.contains?(source, "DeviceContext") and
      not String.contains?(source, "from linalg.") and
      not String.contains?(source, "from max.gpu.")
  end

  defp standalone_cpu_candidate?(_device, _source), do: false

  defp find_c_compiler do
    Coordinator.fetch_or_store({__MODULE__, :c_compiler, System.get_env("PATH") || ""}, fn ->
      cc =
        Enum.find_value(["cc", "clang", "gcc"], fn name ->
          System.find_executable(name)
        end)

      {:store, cc}
    end)
  end

  defp standalone_cc_link_args(work_obj, work_lib, lib_filename) do
    case :os.type() do
      {:unix, :darwin} ->
        [
          "-shared",
          work_obj,
          "-o",
          work_lib,
          "-Wl,-undefined,error",
          "-Wl,-install_name,@loader_path/#{lib_filename}"
        ]

      {:unix, :linux} ->
        base = [
          "-shared",
          work_obj,
          "-o",
          work_lib,
          "-lm",
          "-Wl,--no-undefined",
          "-Wl,-z,noexecstack"
        ]

        if host_arch_atom() in [:aarch64, :riscv64, :x86_64] do
          base ++ ["-Wl,-z,max-page-size=65536"]
        else
          base
        end

      _ ->
        ["-shared", work_obj, "-o", work_lib, "-Wl,--no-undefined"]
    end
  end

  defp ensure_private_tree!(root_dir, target_dir) do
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

  defp sync_and_chmod_readonly_file!(path, mode) do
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

  defp publish_immutable!(tmp, dst) do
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

  defp random_hex(bytes) do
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

  defp resolve_symlink(path, depth \\ 0)
  defp resolve_symlink(path, depth) when depth >= @max_symlink_depth, do: path

  defp resolve_symlink(path, depth) do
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
