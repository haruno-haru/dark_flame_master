defmodule DarkFlameMaster.AOT do
  @moduledoc false

  alias DarkFlameMaster.{Codegen, CustomKernel, Dynamic, DynamicTemplate, GPU, Mojo, Toolchain}

  @doc false
  defmacro __before_compile__(env) do
    raw = env.module |> Module.get_attribute(:dfm_aot) |> List.wrap() |> Enum.reverse()

    specs =
      raw
      |> Enum.flat_map(fn
        list when is_list(list) -> list
        item -> [item]
      end)
      |> Enum.map(&normalize_module_spec(env.module, &1))

    if specs == [] or Module.defines?(env.module, {:__dfm_aot__, 0}) do
      quote do
      end
    else
      quote do
        @doc false
        def __dfm_aot__, do: unquote(Macro.escape(specs))
      end
    end
  end

  @spec precompile([term()], keyword()) ::
          {:ok,
           %{
             output_dir: String.t(),
             compiled: non_neg_integer(),
             cached: non_neg_integer(),
             artifacts: [map()]
           }}
          | {:error, term()}
  def precompile(specs, opts \\ []) when is_list(specs) and is_list(opts) do
    raw_output_dir =
      case Keyword.fetch(opts, :output_dir) do
        {:ok, dir} when is_binary(dir) ->
          trimmed = String.trim(dir)

          if trimmed == "" do
            raise ArgumentError, "precompile/2 :output_dir must be a non-empty path"
          end

          trimmed

        {:ok, nil} ->
          Toolchain.precompiled_dir(opts) ||
            raise ArgumentError,
                  "precompile/2 requires :output_dir or :precompiled_dir configuration"

        {:ok, other} ->
          raise ArgumentError,
                "precompile/2 :output_dir must be a non-empty path string, got: #{inspect(other)}"

        :error ->
          Toolchain.precompiled_dir(opts) ||
            raise ArgumentError,
                  "precompile/2 requires :output_dir or :precompiled_dir configuration"
      end

    output_dir = Path.expand(raw_output_dir)
    force? = Keyword.get(opts, :force, false)
    clean? = Keyword.get(opts, :clean, false)

    target_accel =
      opts
      |> Toolchain.config_value(:target_accelerator, "DFM_TARGET_ACCELERATOR")
      |> Toolchain.validate_optional_string!(:target_accelerator)

    target_triple = Toolchain.target_triple(opts)
    cross? = Toolchain.cross_target?(target_triple: target_triple)
    raw_target_cpu = Toolchain.config_value(opts, :target_cpu, "DFM_TARGET_CPU")
    top_cpu_class = Toolchain.classify_target_cpu_strict!(raw_target_cpu)

    if top_cpu_class == :native and cross? do
      raise ArgumentError,
            "precompile/2 :target_cpu \"native\" cannot be used when cross-compiling for #{target_triple}"
    end

    if cross? and Toolchain.target_triple_os(target_triple) != :linux do
      raise ArgumentError,
            "cross-AOT standalone linking is currently supported only for Linux ELF targets (got #{target_triple})"
    end

    raw_target_abi =
      Toolchain.validate_target_abi!(
        Toolchain.config_value(opts, :target_abi, "DFM_TARGET_ABI"),
        target_triple
      )

    raw_target_features = Toolchain.target_features(opts)

    cross_cc = Toolchain.cross_cc(opts)

    if cross? and is_binary(cross_cc) do
      Toolchain.validate_cross_cc_for_preflight!(target_triple, cross_cc)
    end

    standalone_gemm =
      case Keyword.fetch(opts, :standalone_gemm) do
        {:ok, v} when is_boolean(v) ->
          v

        {:ok, other} ->
          raise ArgumentError,
                "invalid :standalone_gemm option #{inspect(other)}; expected a boolean"

        :error ->
          nil
      end

    apple_metal4_mma =
      case Keyword.fetch(opts, :apple_metal4_mma) do
        {:ok, v} when is_boolean(v) ->
          v

        {:ok, other} ->
          raise ArgumentError,
                "invalid :apple_metal4_mma option #{inspect(other)}; expected a boolean"

        :error ->
          nil
      end

    {target_cpu, native_host_cpu?} =
      case top_cpu_class do
        :default ->
          default_cpu = Toolchain.default_aot_target_cpu(target_triple)
          {default_cpu, not cross? and is_nil(default_cpu)}

        :native ->
          {nil, true}

        {:explicit, explicit} ->
          {explicit, false}
      end

    target_abi = raw_target_abi || Toolchain.default_target_abi(target_triple)

    target_features =
      raw_target_features ||
        Toolchain.default_target_features_for_cpu(target_triple, target_cpu, target_abi)

    base_aot_ctx = %{
      output_dir: output_dir,
      force: force?,
      target_accelerator: target_accel,
      apple_metal4_mma: apple_metal4_mma,
      raw_target_triple: target_triple,
      raw_target_cpu: raw_target_cpu,
      raw_target_abi: raw_target_abi,
      raw_target_features: raw_target_features,
      raw_cross_cc: cross_cc,
      target_triple: target_triple,
      target_cpu: target_cpu,
      target_features: target_features,
      target_abi: target_abi,
      cross_cc: cross_cc,
      standalone_gemm: standalone_gemm,
      native_host_cpu: native_host_cpu?,
      resolved_targets?: true
    }

    # Expand and validate all specs (including per-spec target options, explicit
    # :cross_cc commands, and bundle platform/ABI coherence) BEFORE cleaning output_dir.
    normalized = expand_specs(specs)

    bundle_identities =
      normalized
      |> Enum.map(&validate_spec_before_compile!(&1, base_aot_ctx))
      |> Enum.uniq()

    if length(bundle_identities) > 1 do
      raise ArgumentError,
            "cannot mix incompatible target platforms or ABIs in one AOT.precompile/2 output_dir: #{inspect(bundle_identities)}"
    end

    if clean? do
      expanded_out = Path.expand(output_dir)
      reject_dangerous_clean_dir!(expanded_out)

      if File.dir?(expanded_out) do
        clean_aot_output_dir!(expanded_out)
      end
    end

    File.mkdir_p!(output_dir)

    manifest_bag = :ets.new(:dfm_aot_manifest_bag, [:set, :public])
    aot_ctx = Map.put(base_aot_ctx, :manifest_bag, manifest_bag)

    try do
      with {:ok, summary} <- do_precompile_all(normalized, aot_ctx) do
        entries =
          manifest_bag
          |> :ets.tab2list()
          |> Enum.map(&elem(&1, 1))

        Toolchain.write_manifest_batch!(output_dir, entries)
        {:ok, summary}
      end
    after
      :ets.delete(manifest_bag)
    end
  end

  @spec discover_specs(atom() | nil, keyword()) :: [term()]
  def discover_specs(otp_app \\ nil, opts \\ []) do
    app_modules =
      case otp_app do
        app when is_atom(app) and not is_nil(app) ->
          case :application.get_key(app, :modules) do
            {:ok, mods} -> mods
            _ -> []
          end

        _ ->
          []
      end

    module_specs =
      app_modules
      |> Enum.flat_map(fn mod ->
        if Code.ensure_loaded?(mod) and function_exported?(mod, :__dfm_aot__, 0) do
          List.wrap(mod.__dfm_aot__())
        else
          []
        end
      end)

    config_specs =
      case Keyword.fetch(opts, :aot) do
        {:ok, explicit} -> List.wrap(explicit)
        :error -> Application.get_env(:dark_flame_master, :aot, []) |> List.wrap()
      end

    expand_specs(module_specs ++ config_specs)
  end

  defp do_precompile_all(specs, aot_ctx) do
    result =
      Enum.reduce_while(specs, {:ok, [], false, false}, fn spec,
                                                           {:ok, acc, needs_cpu_rt?,
                                                            needs_gpu_rt?} ->
        case compile_spec(spec, aot_ctx) do
          {:ok, artifact, spec_needs_rt?} ->
            gpu_rt? = needs_gpu_rt? or (spec_needs_rt? and artifact.device == :gpu)
            cpu_rt? = needs_cpu_rt? or (spec_needs_rt? and artifact.device == :cpu)
            {:cont, {:ok, [artifact | acc], cpu_rt?, gpu_rt?}}

          {:error, reason} ->
            {:halt, {:error, reason}}
        end
      end)

    with {:ok, artifacts_rev, needs_cpu_rt?, needs_gpu_rt?} <- result,
         {:ok, artifacts_rev} <-
           maybe_precompile_runtime(needs_cpu_rt?, needs_gpu_rt?, artifacts_rev, aot_ctx) do
      artifacts = Enum.reverse(artifacts_rev)
      compiled_count = Enum.count(artifacts, &(not &1.cached))
      cached_count = Enum.count(artifacts, & &1.cached)

      {:ok,
       %{
         output_dir: aot_ctx.output_dir,
         compiled: compiled_count,
         cached: cached_count,
         artifacts: artifacts
       }}
    end
  end

  defp maybe_precompile_runtime(false, false, artifacts_rev, _aot_ctx), do: {:ok, artifacts_rev}

  defp maybe_precompile_runtime(_needs_cpu_rt?, true, artifacts_rev, aot_ctx) do
    with {:ok, rt_build} <- GPU.precompile_runtime(aot_build: aot_ctx) do
      entry = %{
        kind: :runtime,
        label: "DarkFlameMaster.GPU runtime",
        device: :gpu,
        path: rt_build.path,
        cached: rt_build.cached,
        hash: rt_build.hash
      }

      {:ok, [entry | artifacts_rev]}
    end
  end

  defp maybe_precompile_runtime(true, false, artifacts_rev, aot_ctx) do
    with {:ok, rt_build} <- GPU.precompile_cpu_runtime(aot_build: aot_ctx) do
      entry = %{
        kind: :runtime,
        label: "DarkFlameMaster.GPU CPU runtime",
        device: :cpu,
        path: rt_build.path,
        cached: rt_build.cached,
        hash: rt_build.hash
      }

      {:ok, [entry | artifacts_rev]}
    end
  end

  defp compile_spec({:mojo, source, spec_opts}, aot_ctx) do
    DarkFlameMaster.validate_compile_mojo_opts!(
      spec_opts,
      "AOT {:mojo, ...} spec",
      default_target_triple: aot_ctx.raw_target_triple
    )

    code = Mojo.to_code(source)
    origins = if match?(%Mojo{}, source), do: [source], else: []
    label = Keyword.fetch!(spec_opts, :symbol)

    {compile_opts, spec_aot_ctx} =
      spec_opts
      |> Keyword.put(:device, :cpu)
      |> apply_aot_target_opts(aot_ctx)

    compile_opts =
      compile_opts
      |> Keyword.put(:aot_build, spec_aot_ctx)
      |> then(fn o -> if origins == [], do: o, else: Keyword.put(o, :source_origins, origins) end)

    with {:ok, build} <- Toolchain.compile_shared_lib(code, compile_opts) do
      {:ok,
       %{
         kind: :mojo,
         label: to_string(label),
         device: :cpu,
         path: build.path,
         cached: build.cached,
         hash: build.hash
       }, false}
    end
  end

  defp compile_spec({fun, template_args, spec_opts}, aot_ctx) when is_function(fun) do
    norm_opts =
      Dynamic.normalize_opts!(spec_opts,
        default_target_triple: aot_ctx.raw_target_triple,
        freeze_cuda_w4_mma?: false
      )

    device = Keyword.fetch!(norm_opts, :device)
    {compile_opts, spec_aot_ctx} = apply_aot_target_opts(norm_opts, aot_ctx)

    compile_opts =
      if device == :gpu do
        compile_opts
        |> Dynamic.normalize_opts!(default_target_triple: aot_ctx.raw_target_triple)
        |> Keyword.put(:inline_builtins, true)
      else
        Dynamic.normalize_opts!(compile_opts, default_target_triple: aot_ctx.raw_target_triple)
      end

    {graph, _schema} = Dynamic.build_graph_normalized(fun, template_args, compile_opts)
    source = Codegen.generate(graph, compile_opts)
    origins = CustomKernel.source_origins(graph)

    compile_opts =
      compile_opts
      |> Keyword.put(:aot_build, spec_aot_ctx)
      |> then(fn o -> if origins == [], do: o, else: Keyword.put(o, :source_origins, origins) end)

    needs_rt? = device == :gpu or Codegen.CPU.needs_cpu_ctx?(graph, compile_opts)
    label = format_fun_label(fun)

    with {:ok, build} <- Toolchain.compile_shared_lib(source, compile_opts) do
      {:ok,
       %{
         kind: :defn,
         label: label,
         device: device,
         path: build.path,
         cached: build.cached,
         hash: build.hash
       }, needs_rt?}
    end
  end

  defp compile_spec({mod, fun_name, template_args, spec_opts}, aot_ctx)
       when is_atom(mod) and is_atom(fun_name) and is_list(template_args) do
    fun = Function.capture(mod, fun_name, length(template_args))
    compile_spec({fun, template_args, spec_opts}, aot_ctx)
  end

  defp compile_spec(other, _aot_ctx) do
    {:error, "unsupported AOT spec: #{inspect(other)}"}
  end

  defp validate_spec_before_compile!({:mojo, _source, spec_opts}, aot_ctx) do
    DarkFlameMaster.validate_compile_mojo_opts!(
      spec_opts,
      "AOT {:mojo, ...} spec",
      default_target_triple: aot_ctx.raw_target_triple
    )

    {_compile_opts, spec_aot_ctx} =
      spec_opts
      |> Keyword.put(:device, :cpu)
      |> apply_aot_target_opts(aot_ctx)

    validate_spec_cross_linker_for_preflight!(spec_aot_ctx)
    Toolchain.target_bundle_identity(spec_aot_ctx.target_triple, spec_aot_ctx.target_abi)
  end

  defp validate_spec_before_compile!({fun, _template_args, spec_opts}, aot_ctx)
       when is_function(fun) do
    norm_opts =
      Dynamic.normalize_opts!(spec_opts, default_target_triple: aot_ctx.raw_target_triple)

    {_compile_opts, spec_aot_ctx} = apply_aot_target_opts(norm_opts, aot_ctx)
    validate_spec_cross_linker_for_preflight!(spec_aot_ctx)
    Toolchain.target_bundle_identity(spec_aot_ctx.target_triple, spec_aot_ctx.target_abi)
  end

  defp validate_spec_before_compile!({mod, fun_name, template_args, spec_opts}, aot_ctx)
       when is_atom(mod) and is_atom(fun_name) and is_list(template_args) do
    norm_opts =
      Dynamic.normalize_opts!(spec_opts, default_target_triple: aot_ctx.raw_target_triple)

    {_compile_opts, spec_aot_ctx} = apply_aot_target_opts(norm_opts, aot_ctx)
    validate_spec_cross_linker_for_preflight!(spec_aot_ctx)
    Toolchain.target_bundle_identity(spec_aot_ctx.target_triple, spec_aot_ctx.target_abi)
  end

  defp validate_spec_before_compile!(other, _aot_ctx) do
    raise ArgumentError, "unsupported AOT spec: #{inspect(other)}"
  end

  defp validate_spec_cross_linker_for_preflight!(spec_aot_ctx) do
    if Toolchain.cross_target?(target_triple: spec_aot_ctx.target_triple) and
         is_binary(spec_aot_ctx.cross_cc) do
      Toolchain.validate_cross_cc_for_preflight!(
        spec_aot_ctx.target_triple,
        spec_aot_ctx.cross_cc
      )
    end

    :ok
  end

  # Cleans ONLY DarkFlameMaster AOT artifacts inside `output_dir` (never `File.rm_rf!(output_dir)`
  # itself) and refuses dangerous roots (`/`, `$HOME`, project root/ancestors, bare `priv/`).
  defp clean_aot_output_dir!(output_dir) do
    expanded = Path.expand(output_dir)
    reject_dangerous_clean_dir!(expanded)

    entries =
      case File.ls(expanded) do
        {:ok, list} ->
          list

        {:error, reason} ->
          raise ArgumentError,
                "refusing to clean #{inspect(expanded)}: cannot read directory (#{inspect(reason)})"
      end

    if entries != [] do
      manifest_path = Path.join(expanded, "manifest.etf")
      has_manifest? = File.regular?(manifest_path)
      has_dfm_libs? = Enum.any?(entries, &String.starts_with?(&1, "libdfm_"))

      unless has_manifest? or has_dfm_libs? do
        raise ArgumentError,
              "refusing to clean #{inspect(expanded)}: directory is non-empty and does not contain manifest.etf or DarkFlameMaster libraries"
      end

      manifest_files =
        case Toolchain.read_manifest(expanded) do
          %{entries: map} when is_map(map) ->
            map
            |> Map.values()
            |> Enum.filter(fn name ->
              is_binary(name) and name not in ["", ".", ".."] and Path.basename(name) == name and
                dfm_artifact_entry?(name)
            end)

          _ ->
            []
        end

      owned_entries =
        (entries |> Enum.filter(&dfm_artifact_entry?/1)) ++
          ["manifest.etf" | manifest_files]

      owned_entries
      |> Enum.uniq()
      |> Enum.each(fn name ->
        target = Path.join(expanded, name)
        if File.exists?(target), do: File.rm_rf!(target)
      end)
    end

    :ok
  end

  defp dfm_library_entry?(name) when is_binary(name) do
    String.starts_with?(name, "libdfm_") or
      Enum.any?(Toolchain.runtime_lib_stems(), fn stem ->
        String.starts_with?(name, stem <> ".")
      end)
  end

  defp dfm_artifact_entry?("manifest.etf"), do: true
  defp dfm_artifact_entry?(".tmp"), do: true

  defp dfm_artifact_entry?(name) when is_binary(name) do
    String.starts_with?(name, ".manifest.etf.") or dfm_library_entry?(name)
  end

  defp reject_dangerous_clean_dir!(expanded) do
    real_target = Toolchain.resolve_real_path(expanded)
    cwd = Toolchain.resolve_real_path(File.cwd!())
    home = System.user_home() && Toolchain.resolve_real_path(System.user_home())
    bare_priv = Toolchain.resolve_real_path(Path.join(cwd, "priv"))

    cond do
      real_target == "/" ->
        raise ArgumentError, "refusing to clean filesystem root \"/\""

      home != nil and real_target == home ->
        raise ArgumentError, "refusing to clean user home directory #{inspect(expanded)}"

      real_target == cwd or String.starts_with?(cwd, real_target <> "/") ->
        raise ArgumentError,
              "refusing to clean project directory or ancestor #{inspect(expanded)}"

      real_target == bare_priv ->
        raise ArgumentError,
              "refusing to clean bare priv directory #{inspect(expanded)}; use a dedicated subdirectory such as priv/dfm_kernels"

      true ->
        :ok
    end
  end

  defp apply_aot_target_opts(opts, aot_ctx) do
    spec_triple = Toolchain.validate_target_triple!(Keyword.get(opts, :target_triple))
    raw_top_triple = Map.get(aot_ctx, :raw_target_triple, aot_ctx[:target_triple])
    resolved_triple = spec_triple || raw_top_triple
    triple_overridden? = not is_nil(spec_triple) and spec_triple != raw_top_triple
    spec_cross? = Toolchain.cross_target?(target_triple: resolved_triple)
    device = Keyword.get(opts, :device, :cpu)

    if spec_cross? and device != :cpu do
      raise ArgumentError,
            "cross-AOT target #{resolved_triple} only supports :cpu kernels (got device: #{inspect(device)})"
    end

    if spec_cross? and Toolchain.target_triple_os(resolved_triple) != :linux do
      raise ArgumentError,
            "cross-AOT standalone linking is currently supported only for Linux ELF targets (got #{resolved_triple})"
    end

    spec_cpu_class = Toolchain.classify_target_cpu_strict!(Keyword.get(opts, :target_cpu))
    top_cpu_class = Toolchain.classify_target_cpu_strict!(Map.get(aot_ctx, :raw_target_cpu))

    {resolved_cpu, native_cpu?} =
      case spec_cpu_class do
        :native ->
          if spec_cross? do
            raise ArgumentError,
                  "AOT spec :target_cpu \"native\" cannot be used when cross-compiling for #{resolved_triple}"
          end

          {nil, true}

        {:explicit, explicit} ->
          {explicit, false}

        :default ->
          case top_cpu_class do
            :native ->
              if spec_cross? do
                raise ArgumentError,
                      "AOT :target_cpu \"native\" cannot be used when cross-compiling for #{resolved_triple}"
              end

              {nil, true}

            {:explicit, explicit} when not triple_overridden? ->
              {explicit, false}

            _ ->
              default_cpu = Toolchain.default_aot_target_cpu(resolved_triple)
              {default_cpu, not spec_cross? and is_nil(default_cpu)}
          end
      end

    spec_abi = Toolchain.validate_target_abi!(Keyword.get(opts, :target_abi), resolved_triple)
    inherited_abi = if triple_overridden?, do: nil, else: Map.get(aot_ctx, :raw_target_abi)
    resolved_abi = spec_abi || inherited_abi || Toolchain.default_target_abi(resolved_triple)

    spec_feats =
      Toolchain.validate_target_features!(Keyword.get(opts, :target_features))

    inherited_feats = if triple_overridden?, do: nil, else: Map.get(aot_ctx, :raw_target_features)

    resolved_feats =
      spec_feats ||
        inherited_feats ||
        Toolchain.default_target_features_for_cpu(resolved_triple, resolved_cpu, resolved_abi)

    spec_cross_cc = Toolchain.validate_optional_string!(Keyword.get(opts, :cross_cc), :cross_cc)
    resolved_cross_cc = spec_cross_cc || Map.get(aot_ctx, :raw_cross_cc, aot_ctx[:cross_cc])

    spec_aot_ctx = %{
      aot_ctx
      | target_triple: resolved_triple,
        target_cpu: resolved_cpu,
        target_features: resolved_feats,
        target_abi: resolved_abi,
        cross_cc: resolved_cross_cc,
        native_host_cpu: native_cpu?,
        resolved_targets?: true
    }

    updated_opts =
      opts
      |> Keyword.delete(:target_triple)
      |> Keyword.delete(:target_cpu)
      |> Keyword.delete(:target_features)
      |> Keyword.delete(:target_abi)
      |> Keyword.delete(:cross_cc)
      |> then(fn o ->
        if resolved_triple, do: Keyword.put(o, :target_triple, resolved_triple), else: o
      end)
      |> then(fn o ->
        if resolved_cpu, do: Keyword.put(o, :target_cpu, resolved_cpu), else: o
      end)
      |> then(fn o ->
        if resolved_feats, do: Keyword.put(o, :target_features, resolved_feats), else: o
      end)
      |> then(fn o ->
        if resolved_abi, do: Keyword.put(o, :target_abi, resolved_abi), else: o
      end)
      |> then(fn o ->
        if resolved_cross_cc, do: Keyword.put(o, :cross_cc, resolved_cross_cc), else: o
      end)
      |> then(fn o ->
        if is_boolean(aot_ctx[:standalone_gemm]),
          do: Keyword.put_new(o, :standalone_gemm, aot_ctx.standalone_gemm),
          else: o
      end)
      |> then(fn o ->
        if is_binary(aot_ctx[:target_accelerator]) and aot_ctx[:target_accelerator] != "",
          do: Keyword.put_new(o, :target_accelerator, aot_ctx.target_accelerator),
          else: o
      end)
      |> then(fn o ->
        if is_boolean(aot_ctx[:apple_metal4_mma]),
          do: Keyword.put_new(o, :apple_metal4_mma, aot_ctx.apple_metal4_mma),
          else: o
      end)

    {updated_opts, spec_aot_ctx}
  end

  defp expand_specs(specs) do
    Enum.flat_map(specs, fn
      {mod, :__dfm_aot__, []} when is_atom(mod) ->
        if Code.ensure_loaded?(mod) and function_exported?(mod, :__dfm_aot__, 0) do
          expand_specs(List.wrap(mod.__dfm_aot__()))
        else
          []
        end

      {mod, fun_name, template_args}
      when is_atom(mod) and is_atom(fun_name) and is_list(template_args) ->
        [{mod, fun_name, normalize_template_specs(template_args), []}]

      {mod, fun_name, template_args, opts}
      when is_atom(mod) and is_atom(fun_name) and is_list(template_args) and is_list(opts) ->
        [{mod, fun_name, normalize_template_specs(template_args), opts}]

      {fun, template_args} when is_function(fun) and is_list(template_args) ->
        [{fun, normalize_template_specs(template_args), []}]

      {fun, template_args, opts}
      when is_function(fun) and is_list(template_args) and is_list(opts) ->
        [{fun, normalize_template_specs(template_args), opts}]

      {:mojo, source} ->
        [{:mojo, source, []}]

      {:mojo, source, opts} when is_list(opts) ->
        [{:mojo, source, opts}]

      other ->
        [other]
    end)
  end

  # Supports plain-data template specs in config/config.exs (evaluated before deps compile):
  # `{:dyn, shape, type}`, `{:dyn, shape, type, opts}`, `{:template, shape, type}`, and
  # `{:template, shape, type, opts}`.
  defp normalize_template_specs(args) when is_list(args) do
    Enum.map(args, &normalize_template_node/1)
  end

  defp normalize_template_node({:dyn, shape, type}) when is_tuple(shape) do
    DynamicTemplate.new(shape, type, [])
  end

  defp normalize_template_node({:dyn, shape, type, opts})
       when is_tuple(shape) and is_list(opts) do
    DynamicTemplate.new(shape, type, opts)
  end

  defp normalize_template_node(tuple) when is_tuple(tuple) and elem(tuple, 0) == :dyn do
    raise ArgumentError,
          "invalid plain-data :dyn AOT spec #{inspect(tuple)}; expected {:dyn, shape_tuple, type} or {:dyn, shape_tuple, type, opts}"
  end

  defp normalize_template_node({:template, shape, type}) when is_tuple(shape) do
    Nx.template(shape, type)
  end

  defp normalize_template_node({:template, shape, type, opts})
       when is_tuple(shape) and is_list(opts) do
    Nx.template(shape, type, opts)
  end

  defp normalize_template_node(tuple) when is_tuple(tuple) and elem(tuple, 0) == :template do
    raise ArgumentError,
          "invalid plain-data :template AOT spec #{inspect(tuple)}; expected {:template, shape_tuple, type} or {:template, shape_tuple, type, opts}"
  end

  defp normalize_template_node(tuple) when is_tuple(tuple) do
    tuple |> Tuple.to_list() |> Enum.map(&normalize_template_node/1) |> List.to_tuple()
  end

  defp normalize_template_node(map) when is_map(map) and not is_struct(map) do
    Map.new(map, fn {k, v} -> {k, normalize_template_node(v)} end)
  end

  defp normalize_template_node(other), do: other

  defp normalize_module_spec(_mod, {:mojo, source}), do: {:mojo, source, []}
  defp normalize_module_spec(_mod, {:mojo, source, opts}), do: {:mojo, source, opts}

  defp normalize_module_spec(mod, {fun_name, template_args})
       when is_atom(fun_name) and is_list(template_args) do
    {mod, fun_name, template_args, []}
  end

  defp normalize_module_spec(mod, {fun_name, template_args, opts})
       when is_atom(fun_name) and is_list(template_args) and is_list(opts) do
    {mod, fun_name, template_args, opts}
  end

  defp normalize_module_spec(_mod, other), do: other

  defp format_fun_label(fun) do
    info = Function.info(fun)

    case {info[:module], info[:name], info[:arity]} do
      {m, f, a} when is_atom(m) and is_atom(f) and is_integer(a) ->
        "#{inspect(m)}.#{f}/#{a}"

      _ ->
        inspect(fun)
    end
  end
end
