defmodule Mix.Tasks.Dfm.Doctor do
  @shortdoc "Checks DarkFlameMaster toolchain, hardware, and runtime readiness"

  @moduledoc """
  Inspects the local Elixir/OTP runtime, C NIF, Mojo/MAX toolchain, CPU topology
  and ISA capabilities, GPU discovery, and cache/precompiled AOT configuration.

  ## Command-Line Options

    * `--strict` - exit with a non-zero status if any required check fails
      (for example, a missing NIF or a missing/outdated Mojo toolchain when no
      compatible precompiled AOT directory is configured)
    * `--no-gpu` - skip the live GPU runtime and context probe (useful on
      headless build machines; read-only hardware discovery still runs)

  ## Examples

      mix dfm.doctor
      mix dfm.doctor --no-gpu
      mix dfm.doctor --strict
      mix dfm.doctor --no-gpu --strict
  """

  use Mix.Task

  alias DarkFlameMaster.{GPU, Hardware, NIF, Toolchain}

  @requirements ["app.config"]

  @switches [
    strict: :boolean,
    gpu: :boolean
  ]

  @compute_isa_features [
    :neon,
    :fp16,
    :fhm,
    :dotprod,
    :bf16,
    :ebf16,
    :i8mm,
    :sve,
    :sve2,
    :sve_bf16,
    :sve_i8mm,
    :f32mm,
    :f64mm,
    :sme,
    :sme2,
    :sme2p1,
    :sme_f16f16,
    :sme_b16b16,
    :sme_f64f64,
    :sme_i16i64,
    :sse4_1,
    :sse4_2,
    :avx,
    :avx2,
    :fma,
    :f16c,
    :avx_vnni,
    :avx512f,
    :avx512dq,
    :avx512cd,
    :avx512bw,
    :avx512vl,
    :avx512_vnni,
    :avx512_bf16,
    :avx512_fp16,
    :avx10,
    :amx_tile,
    :amx_bf16,
    :amx_int8,
    :rvv,
    :zfh,
    :zvfh,
    :zvbb
  ]

  @impl Mix.Task
  def run(argv), do: run(argv, [])

  @doc false
  def run(argv, opts) when is_list(argv) and is_list(opts) do
    {parsed, rest, invalid} = OptionParser.parse(argv, strict: @switches)

    if invalid != [] do
      Mix.raise("invalid options for mix dfm.doctor: #{inspect(invalid)}")
    end

    if rest != [] do
      Mix.raise("unexpected positional arguments for mix dfm.doctor: #{inspect(rest)}")
    end

    strict? = Keyword.get(parsed, :strict, false)
    gpu_enabled? = Keyword.get(parsed, :gpu, true)

    _ = Application.ensure_all_started(:dark_flame_master)

    app = Mix.Project.config()[:app]

    if is_atom(app) and not is_nil(app) do
      _ = :application.load(app)
    end

    report = diagnose(gpu_enabled?, opts)
    render_report(report)

    if strict? and report.counts.fail > 0 do
      Mix.raise("mix dfm.doctor --strict failed (#{report.counts.fail} check(s) failed)")
    end

    :ok
  end

  defp diagnose(gpu_enabled?, opts) do
    probe_opts = Keyword.get(opts, :probe_opts, [])

    {nif_ok?, elixir_items, host_abi} = check_runtime_and_nif(opts)
    precompiled_info = inspect_precompiled(probe_opts, nif_ok?, host_abi)
    {mojo_ok?, toolchain_items} = check_toolchain(probe_opts, precompiled_info.ready?, opts)
    cpu_items = check_cpu(probe_opts, opts)

    gpu_items =
      check_gpu(
        gpu_enabled?,
        nif_ok?,
        mojo_ok?,
        precompiled_info,
        probe_opts,
        opts
      )

    cache_items = check_cache_and_precompiled(probe_opts, nif_ok?, mojo_ok?, precompiled_info)

    sections = [
      {"Elixir / OTP & NIF", elixir_items},
      {"Mojo / MAX Toolchain", toolchain_items},
      {"CPU Topology & ISA", cpu_items},
      {"GPU Discovery", gpu_items},
      {"Cache & Precompiled AOT", cache_items}
    ]

    counts =
      sections
      |> Enum.flat_map(&elem(&1, 1))
      |> Enum.reduce(%{ok: 0, warn: 0, fail: 0}, fn item, acc ->
        Map.update!(acc, item.status, &(&1 + 1))
      end)

    %{
      version: app_version(),
      sections: sections,
      counts: counts
    }
  end

  ## 1. Elixir / OTP & NIF

  defp check_runtime_and_nif(opts) do
    elixir_vsn = System.version()
    otp_rel = System.otp_release()

    nif_check_fun = Keyword.get(opts, :nif_check, &default_nif_check/0)

    {nif_ok?, nif_item, host_abi} =
      case nif_check_fun.() do
        {:ok, libc_abi} ->
          abi =
            try do
              Toolchain.host_os_arch_abi()
            rescue
              _ -> fallback_arch_string()
            end

          {true, item(:ok, "NIF loaded (ABI v#{Toolchain.nif_abi()}, libc: #{libc_abi})"), abi}

        {:error, reason} ->
          {false,
           item(
             :fail,
             "NIF not loaded (#{format_reason(reason)})",
             "rebuild the NIF with DFM_BUILD=1 mix deps.compile dark_flame_master --force (requires a C11 compiler)"
           ), nil}
      end

    platform_label = host_abi || fallback_arch_string()

    elixir_item =
      if Version.match?(elixir_vsn, ">= 1.17.0") do
        item(:ok, "Elixir #{elixir_vsn} / Erlang/OTP #{otp_rel} (#{platform_label})")
      else
        item(
          :fail,
          "Elixir #{elixir_vsn} / Erlang/OTP #{otp_rel} (requires Elixir ~> 1.17)",
          "upgrade Elixir to >= 1.17"
        )
      end

    {nif_ok?, [elixir_item, nif_item], host_abi}
  end

  defp default_nif_check do
    safe_nif_check(&NIF.libc_abi/0)
  end

  @doc false
  def safe_nif_check(fun) when is_function(fun, 0) do
    {:ok, fun.()}
  rescue
    e ->
      case e do
        %UndefinedFunctionError{} -> {:error, :nif_not_loaded}
        %ErlangError{original: orig} -> {:error, orig}
        _ -> {:error, Exception.message(e)}
      end
  end

  defp fallback_arch_string do
    :erlang.system_info(:system_architecture) |> List.to_string()
  end

  ## 2. Mojo / MAX Toolchain

  defp check_toolchain(probe_opts, precompiled_ready?, opts) do
    find_mojo_fun = Keyword.get(opts, :find_mojo, fn -> Toolchain.find_mojo(probe_opts) end)

    mojo_version_fun =
      Keyword.get(opts, :mojo_version, fn _path -> Toolchain.mojo_version(probe_opts) end)

    find_cc_fun = Keyword.get(opts, :find_cc, &default_find_cc/0)

    {mojo_ok?, mojo_item} =
      case find_mojo_fun.() do
        {:ok, mojo_path} ->
          case safe_mojo_version(mojo_version_fun, mojo_path) do
            {:ok, version} ->
              case Toolchain.validate_mojo_version(version, mojo_path) do
                :ok ->
                  {true, item(:ok, "Mojo: #{version} (#{mojo_path}) [>= 1.3.0]")}

                {:error, _reason} ->
                  if precompiled_ready? do
                    {false,
                     item(
                       :warn,
                       "Mojo: #{version} (#{mojo_path}) does not meet >= 1.3.0 requirement; using precompiled AOT artifacts"
                     )}
                  else
                    {false,
                     item(
                       :fail,
                       "Mojo: #{version} (#{mojo_path}) does not meet >= 1.3.0 requirement",
                       ~s|upgrade Mojo/MAX with Python 3.10-3.14: pip install -U "mojo>=1.3.0" "max>=26.8.0"|
                     )}
                  end
              end

            {:error, reason} ->
              if precompiled_ready? do
                {false,
                 item(
                   :warn,
                   "Mojo: found at #{mojo_path} but version check failed (#{format_reason(reason)}); using precompiled AOT artifacts"
                 )}
              else
                {false,
                 item(
                   :fail,
                   "Mojo: found at #{mojo_path} but version check failed (#{format_reason(reason)})",
                   ~s|verify "#{mojo_path} --version" works or reinstall: pip install -U "mojo>=1.3.0" "max>=26.8.0"|
                 )}
              end
          end

        {:error, reason} ->
          if precompiled_ready? do
            {false,
             item(
               :warn,
               "Mojo: not available (#{format_reason(reason)}); using precompiled AOT artifacts"
             )}
          else
            {false,
             item(
               :fail,
               "Mojo: #{format_reason(reason)}",
               ~s|install Mojo >= 1.3.0 and MAX >= 26.8.0 (pip install "mojo>=1.3.0" "max>=26.8.0"), set :mojo_path / DFM_MOJO_PATH, or configure :precompiled_dir|
             )}
          end
      end

    cc_item =
      case find_cc_fun.() do
        cc_path when is_binary(cc_path) and cc_path != "" ->
          item(:ok, "Standalone CPU AOT linker: #{cc_path} (zero-runtime CPU AOT available)")

        _ ->
          item(
            :warn,
            "Standalone CPU AOT linker: no C compiler (cc/clang/gcc) found on PATH (CPU AOT falls back to Modular runtime)"
          )
      end

    {mojo_ok?, [mojo_item, cc_item]}
  end

  defp safe_mojo_version(mojo_version_fun, mojo_path) do
    mojo_version_fun.(mojo_path)
  rescue
    e ->
      case e do
        %ErlangError{original: orig} -> {:error, inspect(orig)}
        _ -> {:error, Exception.message(e)}
      end
  end

  defp default_find_cc do
    Enum.find_value(["cc", "clang", "gcc"], &System.find_executable/1)
  end

  ## 3. CPU Topology & ISA

  defp check_cpu(probe_opts, opts) do
    topo_fun = Keyword.get(opts, :cpu_topology, &Hardware.cpu_topology/0)

    {host_item, isa_item} =
      case topo_fun.() do
        {:ok, topo} when is_map(topo) ->
          {format_cpu_host_item(topo), format_cpu_isa_item(topo)}

        _ ->
          {item(
             :warn,
             "Host CPU: topology probe unavailable (fallback: #{System.schedulers_online()} BEAM scheduler(s))"
           ), item(:warn, "Compute ISA: unavailable (topology probe failed)")}
      end

    plan_item = format_cpu_plan_item(probe_opts)
    [host_item, plan_item, isa_item]
  end

  defp format_cpu_host_item(topo) do
    host = Map.get(topo, :host) || %{}
    isa = Map.get(topo, :isa) || %{}
    probe = Map.get(topo, :probe) || %{}

    brand = non_empty_string(Map.get(host, :brand))
    arch = Map.get(host, :arch)
    profile = non_empty_string(Map.get(isa, :profile))
    phys = Map.get(topo, :physical_cores)
    logical = Map.get(topo, :logical_cpus)
    method = Map.get(probe, :method, :unknown)
    levels = Map.get(topo, :perf_levels, [])

    details =
      [
        if(arch, do: to_string(arch)),
        profile,
        if(is_integer(phys) and is_integer(logical),
          do: "#{phys} physical / #{logical} logical cores"
        ),
        if(Map.get(topo, :is_hybrid, false) and length(levels) > 1,
          do: format_perf_levels(levels)
        ),
        "probe: #{method}"
      ]
      |> Enum.reject(&is_nil/1)
      |> Enum.join(", ")

    label = if brand, do: "#{brand} (#{details})", else: details
    item(:ok, "Host CPU: #{label}")
  end

  defp format_perf_levels(levels) do
    levels
    |> Enum.map(fn lvl ->
      cores = Map.get(lvl, :physical_cores) || Map.get(lvl, :logical_cpus) || 0
      role = Map.get(lvl, :role, :core)
      "#{cores} #{role}"
    end)
    |> Enum.join(" + ")
  end

  defp format_cpu_plan_item(probe_opts) do
    mode = Hardware.cpu_scheduling_mode(probe_opts)
    override = Hardware.cpu_threads_override(probe_opts)
    plan = Hardware.cpu_execution_plan(probe_opts)

    affinity_desc =
      case plan.cpu_ids_bin do
        bin when is_binary(bin) and byte_size(bin) >= 4 ->
          "pinned to #{div(byte_size(bin), 4)} CPU(s)"

        _ ->
          "unrestricted"
      end

    override_desc = if is_integer(override), do: ", override: #{override}", else: ""

    item(
      :ok,
      "CPU thread plan: #{plan.threads} thread(s) (scheduling: #{mode}, affinity: #{affinity_desc}#{override_desc})"
    )
  rescue
    e in ArgumentError ->
      item(:fail, "CPU thread plan: #{Exception.message(e)}")
  end

  defp format_cpu_isa_item(topo) do
    probe = Map.get(topo, :probe) || %{}
    isa = Map.get(topo, :isa) || %{}
    probe_method = Map.get(probe, :method)
    raw_features = Map.get(isa, :features) || []
    vlen_bits = Map.get(isa, :vlen_bits)
    sme_svl_bits = Map.get(isa, :sme_svl_bits)

    cond do
      probe_method == :beam or raw_features == [] ->
        item(:warn, "Compute ISA: feature details unavailable (probe: #{probe_method})")

      true ->
        feat_set = MapSet.new(raw_features)

        selected =
          case Enum.filter(@compute_isa_features, &MapSet.member?(feat_set, &1)) do
            [] -> Enum.sort(raw_features)
            matched -> matched
          end

        widths =
          [
            if(is_integer(vlen_bits) and vlen_bits > 0, do: "vlen=#{vlen_bits}b"),
            if(is_integer(sme_svl_bits) and sme_svl_bits > 0, do: "sme_svl=#{sme_svl_bits}b")
          ]
          |> Enum.reject(&is_nil/1)

        suffix = if widths == [], do: "", else: " (#{Enum.join(widths, ", ")})"
        item(:ok, "Compute ISA: #{Enum.map_join(selected, ", ", &Atom.to_string/1)}#{suffix}")
    end
  end

  ## 4. GPU Discovery

  defp check_gpu(gpu_enabled?, nif_ok?, mojo_ok?, precompiled_info, probe_opts, opts) do
    silico_probe_fun = Keyword.get(opts, :silico_gpu_probe, &default_silico_gpu_probe/0)
    hw_item = format_silico_gpu_item(silico_probe_fun.())

    runtime_items =
      cond do
        not gpu_enabled? ->
          [item(:ok, "GPU runtime: skipped (--no-gpu)")]

        not nif_ok? ->
          [item(:warn, "GPU runtime: skipped (NIF not loaded)")]

        not mojo_ok? and precompiled_info.ready? and precompiled_info.standalone_only? ->
          [item(:ok, "GPU runtime: not bundled (standalone CPU-only precompiled AOT)")]

        not mojo_ok? and not precompiled_info.ready? ->
          [item(:warn, "GPU runtime: skipped (requires Mojo >= 1.3.0 or precompiled runtime)")]

        true ->
          probe_live_gpu_runtime(probe_opts, opts)
      end

    [hw_item | runtime_items]
  end

  defp default_silico_gpu_probe do
    Silico.GPU.probe()
  rescue
    e -> {:error, Exception.message(e)}
  end

  defp format_silico_gpu_item({:ok, %{devices: []} = snap}) do
    complete? = snap |> Map.get(:probe, %{}) |> Map.get(:complete, true)

    if complete? do
      item(:ok, "Hardware GPUs (Silico.GPU): none detected")
    else
      item(:warn, "Hardware GPUs (Silico.GPU): none detected (probe incomplete)")
    end
  end

  defp format_silico_gpu_item({:ok, %{devices: devices} = snap}) when is_list(devices) do
    complete? = snap |> Map.get(:probe, %{}) |> Map.get(:complete, true)

    summary =
      Enum.map_join(devices, "; ", fn dev ->
        label =
          non_empty_string(Map.get(dev, :model)) || non_empty_string(Map.get(dev, :name)) ||
            "unknown"

        kind = Map.get(dev, :kind, :unknown)
        mem = Map.get(dev, :memory_model, :unknown)
        state = Map.get(dev, :state, :unknown)
        vram = Map.get(dev, :vram_bytes)

        meta =
          [
            to_string(kind),
            to_string(mem),
            to_string(state),
            if(is_integer(vram) and vram > 0, do: "VRAM: #{format_bytes(vram)}")
          ]
          |> Enum.reject(&is_nil/1)
          |> Enum.join(", ")

        "#{label} (#{meta})"
      end)

    if complete? do
      item(:ok, "Hardware GPUs (Silico.GPU): #{length(devices)} device(s) - #{summary}")
    else
      item(
        :warn,
        "Hardware GPUs (Silico.GPU): #{length(devices)} device(s) - #{summary} (probe incomplete)"
      )
    end
  end

  defp format_silico_gpu_item({:error, reason}) do
    item(:warn, "Hardware GPUs (Silico.GPU): probe unavailable (#{format_reason(reason)})")
  end

  defp format_silico_gpu_item(other) do
    item(:warn, "Hardware GPUs (Silico.GPU): probe unavailable (#{inspect(other)})")
  end

  defp probe_live_gpu_runtime(probe_opts, opts) do
    count_fun = Keyword.get(opts, :gpu_device_count, fn -> GPU.device_count(probe_opts) end)

    info_fun =
      Keyword.get(opts, :gpu_device_info, fn id ->
        GPU.device_info(Keyword.put(probe_opts, :device_id, id))
      end)

    streams_fun =
      Keyword.get(opts, :gpu_max_streams, fn id ->
        GPU.max_streams(Keyword.put(probe_opts, :device_id, id))
      end)

    count_res =
      try do
        count_fun.()
      rescue
        e -> {:error, Exception.message(e)}
      catch
        kind, reason -> {:error, {kind, reason}}
      end

    case count_res do
      {:ok, 0} ->
        [item(:ok, "GPU runtime: 0 device(s) available (running CPU-only)")]

      {:ok, count} when is_integer(count) and count > 0 ->
        count_item = item(:ok, "GPU runtime: #{count} device(s) available")

        info_res =
          try do
            info_fun.(0)
          rescue
            e -> {:error, Exception.message(e)}
          catch
            kind, reason -> {:error, {kind, reason}}
          end

        {dev0_item, dev0_api} =
          case info_res do
            {:ok, info} when is_map(info) ->
              name = Map.get(info, :name, "unknown")
              api = Map.get(info, :api, "unknown")
              mem_mode = if Map.get(info, :unified_memory), do: "unified", else: "discrete"

              host_wrap_part =
                case Map.fetch(info, :host_wrap) do
                  {:ok, hw} when is_boolean(hw) -> ", host_wrap: #{hw}"
                  _ -> ""
                end

              vram_str = format_bytes(Map.get(info, :total_vram))

              streams_res =
                try do
                  streams_fun.(0)
                rescue
                  e -> {:error, Exception.message(e)}
                catch
                  kind, reason -> {:error, {kind, reason}}
                end

              streams_str =
                case streams_res do
                  {:ok, max_s} -> to_string(max_s)
                  {:error, err} -> "unavailable (#{format_reason(err)})"
                  other -> "unavailable (#{format_reason(other)})"
                end

              {item(
                 :ok,
                 "GPU 0: #{name} (api: #{api}, memory: #{mem_mode}#{host_wrap_part}, VRAM: #{vram_str}, max_streams: #{streams_str})"
               ), api}

            {:ok, other} ->
              {item(:warn, "GPU 0: unexpected device info (#{inspect(other)})"), nil}

            {:error, reason} ->
              {item(:warn, "GPU 0: failed to inspect device 0 (#{format_reason(reason)})"), nil}
          end

        [count_item, dev0_item] ++ metal4_bridge_doctor_items(opts, dev0_api)

      {:error, reason} ->
        [
          item(
            :warn,
            "GPU runtime: probe failed (#{format_reason(reason)}); CPU execution remains available"
          )
        ]

      other ->
        [
          item(
            :warn,
            "GPU runtime: unexpected probe result (#{inspect(other)}); CPU execution remains available"
          )
        ]
    end
  end

  defp metal4_bridge_doctor_items(_opts, dev0_api) when dev0_api != "metal", do: []

  defp metal4_bridge_doctor_items(opts, "metal") do
    info_fun = Keyword.get(opts, :metal4_bridge_info, &NIF.gpu_metal4_bridge_info/0)

    info =
      try do
        {:ok, info_fun.()}
      rescue
        e -> {:error, Exception.message(e)}
      catch
        kind, reason -> {:error, "#{kind}: #{inspect(reason)}"}
      end

    case info do
      {:error, err} ->
        [item(:warn, "Metal 4 native bridge: probe failed (#{err})")]

      {:ok, %{compiled: true, enabled: true, context_ready: true} = m} ->
        kb = Float.round(Map.get(m, :metallib_bytes, 0) / 1024.0, 1)
        nax = if Map.get(m, :apple10_nax), do: "Apple10 NAX", else: "Metal 4"
        kcnt = Map.get(m, :kernel_count, 0)
        staged_ok? = Map.get(m, :staged_w4_ok, Map.get(m, :fast_nax_ok, true)) != false
        prefill_ok? = Map.get(m, :prefill_nax_ok, Map.get(m, :fast_nax_ok, true)) != false

        mode_note =
          case {staged_ok?, prefill_ok?} do
            {true, true} -> ""
            {false, false} -> ", generic NAX + FlashDecode fallback"
            {false, true} -> ", generic NAX fallback (staged64 disabled)"
            {true, false} -> ", FlashDecode fallback (prefill NAX disabled)"
          end

        [
          item(
            :ok,
            "Metal 4 native bridge: enabled (#{nax}, #{kcnt} kernels, #{kb} KiB embedded metallib#{mode_note})"
          )
        ]

      {:ok, %{compiled: true, enabled: true} = m} ->
        kb = Float.round(Map.get(m, :metallib_bytes, 0) / 1024.0, 1)
        nax = if Map.get(m, :apple10_nax), do: "Apple10 NAX", else: "Metal 4"
        kcnt = Map.get(m, :kernel_count, 0)

        [
          item(
            :warn,
            "Metal 4 native bridge: available (context not initialized; #{nax}, #{kcnt} kernels, #{kb} KiB embedded metallib)"
          )
        ]

      {:ok, %{compiled: true, enabled: false} = m} ->
        reason = Map.get(m, :reason, "disabled")

        if reason == "disabled via DFM_METAL4=0" do
          [item(:ok, "Metal 4 native bridge: inactive (#{reason})")]
        else
          [item(:warn, "Metal 4 native bridge: inactive (#{reason})")]
        end

      {:ok, %{compiled: false} = m} ->
        reason = Map.get(m, :reason, "")

        if reason in ["", "not compiled"] do
          [item(:ok, "Metal 4 native bridge: not compiled")]
        else
          [item(:ok, "Metal 4 native bridge: not compiled (#{reason})")]
        end

      {:ok, other} ->
        [item(:warn, "Metal 4 native bridge: unexpected probe result (#{inspect(other)})")]
    end
  end

  ## 5. Cache & Precompiled AOT

  defp check_cache_and_precompiled(probe_opts, nif_ok?, mojo_ok?, precompiled_info) do
    cache_item = check_cache_dir(probe_opts, nif_ok?, precompiled_info.ready?)
    precompiled_item = format_precompiled_item(precompiled_info, mojo_ok?)
    [cache_item, precompiled_item]
  end

  defp check_cache_dir(probe_opts, nif_ok?, precompiled_ready?) do
    cache_dir = Toolchain.cache_root(probe_opts)
    explicit? = Toolchain.config_value(probe_opts, :cache_dir, "DFM_CACHE_DIR") != nil
    err_status = if precompiled_ready?, do: :warn, else: :fail
    stat_res = if explicit?, do: File.stat(cache_dir), else: File.lstat(cache_dir)

    case stat_res do
      {:ok, %File.Stat{type: :directory} = stat} ->
        private_check =
          if not explicit? and nif_ok? do
            try do
              Toolchain.validate_private_dir!(cache_dir)
              :ok
            rescue
              e -> {:error, Exception.message(e)}
            end
          else
            :ok
          end

        cond do
          private_check != :ok ->
            {:error, msg} = private_check
            item(err_status, "Cache directory: #{cache_dir} (#{msg})")

          stat.access in [:write, :read_write] and dir_writable_probe?(cache_dir) ->
            item(:ok, "Cache directory: #{cache_dir} (exists, writable)")

          true ->
            item(
              err_status,
              "Cache directory: #{cache_dir} (exists, not writable)",
              "make #{cache_dir} writable or set :cache_dir / DFM_CACHE_DIR"
            )
        end

      {:ok, %File.Stat{type: other_type}} ->
        item(
          err_status,
          "Cache directory: #{cache_dir} (expected directory, got #{other_type})",
          "remove the conflicting path or set :cache_dir / DFM_CACHE_DIR"
        )

      {:error, :enoent} ->
        case find_nearest_existing_ancestor(Path.dirname(cache_dir)) do
          {:ok, ancestor, %File.Stat{type: :directory, access: access}}
          when access in [:write, :read_write] ->
            if dir_writable_probe?(ancestor) do
              item(
                :ok,
                "Cache directory: #{cache_dir} (does not exist yet; parent #{ancestor} is writable)"
              )
            else
              item(
                err_status,
                "Cache directory: #{cache_dir} (does not exist; parent #{ancestor} is not writable)",
                "create a writable cache directory or set :cache_dir / DFM_CACHE_DIR"
              )
            end

          {:ok, ancestor, _stat} ->
            item(
              err_status,
              "Cache directory: #{cache_dir} (does not exist; parent #{ancestor} is not writable)",
              "create a writable cache directory or set :cache_dir / DFM_CACHE_DIR"
            )

          :error ->
            item(
              err_status,
              "Cache directory: #{cache_dir} (does not exist and no writable parent found)",
              "set :cache_dir / DFM_CACHE_DIR to a writable path"
            )
        end

      {:error, reason} ->
        item(
          err_status,
          "Cache directory: #{cache_dir} (failed to inspect: #{inspect(reason)})"
        )
    end
  end

  defp dir_writable_probe?(dir) when is_binary(dir) do
    probe =
      Path.join(
        dir,
        ".dfm_doctor_probe_#{System.unique_integer([:positive, :monotonic])}_#{:erlang.phash2(self())}"
      )

    case :file.open(probe, [:write, :exclusive, :binary, :raw]) do
      {:ok, fd} ->
        write_res = :file.write(fd, "dfm_doctor_probe\n")
        close_res = :file.close(fd)
        _ = File.rm(probe)
        write_res == :ok and close_res == :ok

      {:error, _} ->
        false
    end
  end

  defp find_nearest_existing_ancestor(dir) do
    case File.stat(dir) do
      {:ok, stat} ->
        {:ok, dir, stat}

      {:error, :enoent} ->
        parent = Path.dirname(dir)
        if parent == dir, do: :error, else: find_nearest_existing_ancestor(parent)

      _ ->
        :error
    end
  end

  defp inspect_precompiled(probe_opts, nif_ok?, host_abi) do
    raw = Toolchain.config_value(probe_opts, :precompiled_dir, "DFM_PRECOMPILED_DIR")
    resolved = Toolchain.precompiled_dir(probe_opts)

    cond do
      is_nil(raw) ->
        %{state: :unconfigured, ready?: false, standalone_only?: false}

      is_nil(resolved) ->
        %{state: :unresolved, raw: raw, ready?: false, standalone_only?: false}

      not File.dir?(resolved) ->
        %{state: :missing_dir, dir: resolved, ready?: false, standalone_only?: false}

      not File.regular?(Path.join(resolved, "manifest.etf")) ->
        %{state: :missing_manifest, dir: resolved, ready?: false, standalone_only?: false}

      true ->
        case Toolchain.read_manifest(resolved) do
          nil ->
            %{state: :invalid_manifest, dir: resolved, ready?: false, standalone_only?: false}

          manifest ->
            validate_precompiled_manifest_info(manifest, resolved, probe_opts, nif_ok?, host_abi)
        end
    end
  end

  defp validate_precompiled_manifest_info(manifest, dir, probe_opts, nif_ok?, host_abi) do
    version = Map.get(manifest, :version)
    schema = Map.get(manifest, :cache_schema)
    manifest_nif_abi = Map.get(manifest, :nif_abi)
    manifest_abi = Map.get(manifest, :os_arch_abi)
    runtime_required? = Map.get(manifest, :runtime_required, true)
    entries = Map.get(manifest, :entries, %{})
    entries_valid? = is_map(entries) and not is_struct(entries)
    entry_count = if entries_valid?, do: map_size(entries), else: 0
    target_meta = Map.get(manifest, :target_meta, %{})
    target_meta_valid? = is_map(target_meta) and not is_struct(target_meta)

    basic_ok? =
      version == 2 and schema == Toolchain.cache_schema() and
        manifest_nif_abi == Toolchain.nif_abi() and is_boolean(runtime_required?) and
        entries_valid? and target_meta_valid?

    runtime_check =
      if basic_ok?, do: Toolchain.validate_precompiled_runtime(manifest, dir), else: :ok

    entries_check =
      if basic_ok? and runtime_check == :ok do
        Toolchain.validate_precompiled_entries(manifest, dir, check_standalone?: nif_ok?)
      else
        :ok
      end

    target_check =
      if basic_ok? and runtime_check == :ok and entries_check == :ok do
        try do
          Toolchain.validate_precompiled_entries_target(manifest, dir, probe_opts)
        rescue
          e in ArgumentError ->
            {:error, Exception.message(e)}
        end
      else
        :ok
      end

    error_reason =
      cond do
        version != 2 ->
          "unsupported manifest version v#{inspect(version)} (expected v2)"

        schema != Toolchain.cache_schema() ->
          "cache schema v#{inspect(schema)} does not match expected v#{Toolchain.cache_schema()}"

        manifest_nif_abi != Toolchain.nif_abi() ->
          "NIF ABI v#{inspect(manifest_nif_abi)} does not match expected v#{Toolchain.nif_abi()}"

        nif_ok? and is_binary(host_abi) and
            (not is_binary(manifest_abi) or not Toolchain.abi_compatible?(manifest_abi, host_abi)) ->
          "targets #{inspect(manifest_abi)}, incompatible with host #{host_abi}"

        not is_boolean(runtime_required?) ->
          "invalid runtime_required metadata"

        not entries_valid? ->
          "invalid entries metadata"

        not target_meta_valid? ->
          "invalid target_meta metadata"

        match?({:error, _}, runtime_check) ->
          {:error, reason} = runtime_check
          reason

        not runtime_required? and entry_count == 0 ->
          "standalone manifest has 0 entries"

        match?({:error, _}, entries_check) ->
          {:error, reason} = entries_check
          reason

        match?({:error, _}, target_check) ->
          {:error, reason} = target_check
          reason

        true ->
          nil
      end

    cond do
      not is_nil(error_reason) ->
        %{
          state: :incompatible,
          dir: dir,
          reason: error_reason,
          ready?: false,
          standalone_only?: false
        }

      not nif_ok? ->
        %{
          state: :unverified_nif,
          dir: dir,
          version: version,
          entry_count: entry_count,
          os_arch_abi: manifest_abi,
          runtime_required?: runtime_required?,
          ready?: false,
          standalone_only?: false
        }

      true ->
        %{
          state: :ready,
          dir: dir,
          version: version,
          entry_count: entry_count,
          os_arch_abi: manifest_abi,
          runtime_required?: runtime_required?,
          ready?: true,
          standalone_only?: not runtime_required?
        }
    end
  end

  defp format_precompiled_item(%{state: :unconfigured}, _mojo_ok?) do
    item(:ok, "Precompiled AOT: not configured (JIT compile on demand)")
  end

  defp format_precompiled_item(%{state: :unresolved, raw: raw}, _mojo_ok?) do
    item(
      :fail,
      "Precompiled AOT: configured as #{inspect(raw)} but directory could not be resolved"
    )
  end

  defp format_precompiled_item(%{state: :missing_dir, dir: dir}, mojo_ok?) do
    status = if mojo_ok?, do: :warn, else: :fail

    item(
      status,
      "Precompiled AOT: #{dir} (directory does not exist)",
      "run mix dfm.compile to populate #{dir}"
    )
  end

  defp format_precompiled_item(%{state: :missing_manifest, dir: dir}, mojo_ok?) do
    status = if mojo_ok?, do: :warn, else: :fail

    item(
      status,
      "Precompiled AOT: #{dir} (manifest.etf missing)",
      "run mix dfm.compile to generate manifest.etf"
    )
  end

  defp format_precompiled_item(%{state: :invalid_manifest, dir: dir}, _mojo_ok?) do
    item(
      :fail,
      "Precompiled AOT: #{dir} (manifest.etf unreadable or corrupted)",
      "rebuild with mix dfm.compile --clean"
    )
  end

  defp format_precompiled_item(%{state: :incompatible, dir: dir, reason: reason}, _mojo_ok?) do
    item(
      :fail,
      "Precompiled AOT: #{dir} (#{reason})",
      "rebuild with mix dfm.compile --clean"
    )
  end

  defp format_precompiled_item(
         %{
           state: :unverified_nif,
           dir: dir,
           version: version,
           entry_count: entry_count
         },
         _mojo_ok?
       ) do
    item(
      :warn,
      "Precompiled AOT: #{dir} (manifest.etf v#{version}, #{entry_count} kernel(s); host ABI and standalone verification skipped because NIF is not loaded)"
    )
  end

  defp format_precompiled_item(
         %{
           state: :ready,
           dir: dir,
           version: version,
           entry_count: entry_count,
           os_arch_abi: abi,
           runtime_required?: rt_req?
         },
         _mojo_ok?
       ) do
    mode = if rt_req?, do: "bundled Mojo runtime", else: "standalone zero-runtime CPU"

    item(
      :ok,
      "Precompiled AOT: #{dir} (manifest.etf v#{version}, #{entry_count} kernel(s), #{abi}, #{mode})"
    )
  end

  ## Rendering & Formatting Helpers

  defp render_report(%{version: vsn, sections: sections, counts: counts}) do
    shell = Mix.shell()
    shell.info("DarkFlameMaster Doctor (v#{vsn})")

    Enum.each(sections, fn {title, items} ->
      shell.info("")
      shell.info(title)

      Enum.each(items, fn %{status: status, message: msg, hint: hint} ->
        shell.info("  [#{status}] #{msg}")

        if is_binary(hint) and hint != "" do
          shell.info("         Hint: #{hint}")
        end
      end)
    end)

    shell.info("")
    shell.info("Summary: #{counts.ok} ok, #{counts.warn} warn, #{counts.fail} fail")
  end

  defp item(status, message, hint \\ nil) do
    %{status: status, message: message, hint: hint}
  end

  defp app_version do
    case Application.spec(:dark_flame_master, :vsn) do
      vsn when is_list(vsn) -> List.to_string(vsn)
      _ -> "dev"
    end
  end

  defp non_empty_string(val) when is_binary(val) do
    trimmed = String.trim(val)
    if trimmed == "", do: nil, else: trimmed
  end

  defp non_empty_string(_), do: nil

  defp format_reason(reason) when is_binary(reason), do: String.trim(reason)
  defp format_reason(reason), do: inspect(reason)

  defp format_bytes(bytes) when is_integer(bytes) and bytes >= 1_073_741_824 do
    "#{:erlang.float_to_binary(bytes / 1_073_741_824, decimals: 1)} GiB"
  end

  defp format_bytes(bytes) when is_integer(bytes) and bytes >= 1_048_576 do
    "#{:erlang.float_to_binary(bytes / 1_048_576, decimals: 1)} MiB"
  end

  defp format_bytes(bytes) when is_integer(bytes) and bytes >= 1_024 do
    "#{:erlang.float_to_binary(bytes / 1_024, decimals: 1)} KiB"
  end

  defp format_bytes(bytes) when is_integer(bytes) and bytes >= 0 do
    "#{bytes} B"
  end

  defp format_bytes(_), do: "unknown"
end
