defmodule DarkFlameMaster.AOT do
  @moduledoc """
  Ahead-of-time kernel precompilation support for `mix dfm.compile` and `mix release`.

  Modules that `use DarkFlameMaster` may declare `@dfm_aot` entries to be precompiled into a
  self-contained, portable artifact directory (by default `priv/dfm_kernels`) alongside a
  `manifest.etf` lookup table and the Mojo runtime libraries. At runtime, setting
  `config :dark_flame_master, precompiled_dir: {:my_app, "priv/dfm_kernels"}` (or
  `DFM_PRECOMPILED_DIR`) allows `DarkFlameMaster` to load and execute precompiled CPU and GPU
  kernels without requiring the `mojo` compiler to be installed.

  ## Declaring AOT Targets

      defmodule MyModel do
        use DarkFlameMaster
        import Nx.Defn

        @dfm_aot {:forward, [DarkFlameMaster.dyn({{:dyn, :seq}, 2048}, :f32)], target: :gpu}

        defn forward(x), do: Nx.sigmoid(x)
      end

  Standalone `~MOJO` kernels can also be declared:

      @dfm_aot {:mojo, @scale_add_source, symbol: "scale_add"}

  Global targets can also be configured in `config/config.exs`:

      config :dark_flame_master,
        precompiled_dir: {:my_app, "priv/dfm_kernels"},
        aot: [
          {MyModel, :forward, [DarkFlameMaster.dyn({{:dyn, :seq}, 2048}, :f32)], target: :gpu},
          {:mojo, MyKernels.scale_add_source(), symbol: "scale_add"}
        ]
  """

  alias DarkFlameMaster.{Codegen, CustomKernel, Dynamic, GPU, Mojo, Toolchain}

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

  @doc """
  Precompiles a list of AOT kernel specifications into `output_dir`, writing portable shared
  libraries, Mojo runtime libraries, and `manifest.etf`.

  Does not open a live GPU context during compilation, so GPU targets can be precompiled on
  headless build hosts when `:target_accelerator` is specified (or natively on GPU hosts).

  Options:
    * `:output_dir` - destination directory (required if `:precompiled_dir` is not configured)
    * `:force` - recompile even if already cached in `output_dir` (default `false`)
    * `:clean` - remove `output_dir` before compiling (default `false`)
    * `:target_accelerator` - explicit `--target-accelerator` string passed to `mojo build`
  """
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
    output_dir =
      Keyword.get(opts, :output_dir) ||
        Toolchain.precompiled_dir(opts) ||
        raise ArgumentError, "precompile/2 requires :output_dir or :precompiled_dir configuration"

    output_dir = Path.expand(output_dir)
    force? = Keyword.get(opts, :force, false)
    clean? = Keyword.get(opts, :clean, false)
    target_accel = Keyword.get(opts, :target_accelerator)

    if clean? and File.dir?(output_dir) do
      File.rm_rf!(output_dir)
    end

    File.mkdir_p!(output_dir)

    aot_ctx = %{
      output_dir: output_dir,
      force: force?,
      target_accelerator: target_accel
    }

    normalized = expand_specs(specs)
    do_precompile_all(normalized, aot_ctx)
  end

  @doc """
  Discovers all `__dfm_aot__/0` specifications exported by loaded modules of `otp_app` plus
  any configured `:aot` entries (from `opts[:aot]` or `Application.get_env(:dark_flame_master, :aot, [])`).
  """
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
      Enum.reduce_while(specs, {:ok, [], false}, fn spec, {:ok, acc, needs_rt?} ->
        case compile_spec(spec, aot_ctx) do
          {:ok, artifact, spec_needs_rt?} ->
            {:cont, {:ok, [artifact | acc], needs_rt? or spec_needs_rt?}}

          {:error, reason} ->
            {:halt, {:error, reason}}
        end
      end)

    with {:ok, artifacts_rev, needs_rt?} <- result do
      artifacts_rev =
        if needs_rt? do
          case GPU.precompile_runtime(aot_build: aot_ctx) do
            {:ok, rt_build} ->
              [
                %{
                  kind: :runtime,
                  label: "DarkFlameMaster.GPU runtime",
                  target: :gpu,
                  path: rt_build.path,
                  cached: rt_build.cached,
                  hash: rt_build.hash
                }
                | artifacts_rev
              ]

            {:error, reason} ->
              throw({:aot_runtime_error, reason})
          end
        else
          artifacts_rev
        end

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
  catch
    {:aot_runtime_error, reason} -> {:error, reason}
  end

  defp compile_spec({:mojo, source, spec_opts}, aot_ctx) do
    target = Keyword.get(spec_opts, :target, :cpu)
    code = Mojo.to_code(source)
    origins = if match?(%Mojo{}, source), do: [source], else: []
    label = Keyword.get(spec_opts, :symbol) || "raw_mojo"

    compile_opts =
      spec_opts
      |> Keyword.put(:target, target)
      |> Keyword.put(:aot_build, aot_ctx)
      |> then(fn o -> if origins == [], do: o, else: Keyword.put(o, :source_origins, origins) end)

    with {:ok, build} <- Toolchain.compile_shared_lib(code, compile_opts) do
      {:ok,
       %{
         kind: :mojo,
         label: to_string(label),
         target: target,
         path: build.path,
         cached: build.cached,
         hash: build.hash
       }, target == :gpu}
    end
  end

  defp compile_spec({fun, template_args, spec_opts}, aot_ctx) when is_function(fun) do
    target = Keyword.get(spec_opts, :target, :cpu)
    opts = Keyword.put(spec_opts, :target, target)
    {graph, _schema} = Dynamic.build_graph(fun, template_args, opts)
    source = Codegen.generate(graph, opts)
    origins = CustomKernel.source_origins(graph)

    compile_opts =
      opts
      |> Keyword.put(:aot_build, aot_ctx)
      |> then(fn o -> if origins == [], do: o, else: Keyword.put(o, :source_origins, origins) end)

    needs_rt? = target == :gpu or Codegen.CPU.needs_cpu_ctx?(graph)
    label = format_fun_label(fun)

    with {:ok, build} <- Toolchain.compile_shared_lib(source, compile_opts) do
      {:ok,
       %{
         kind: :defn,
         label: label,
         target: target,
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
        [{mod, fun_name, template_args, []}]

      {mod, fun_name, template_args, opts}
      when is_atom(mod) and is_atom(fun_name) and is_list(template_args) and is_list(opts) ->
        [{mod, fun_name, template_args, opts}]

      {fun, template_args} when is_function(fun) and is_list(template_args) ->
        [{fun, template_args, []}]

      {fun, template_args, opts}
      when is_function(fun) and is_list(template_args) and is_list(opts) ->
        [{fun, template_args, opts}]

      {:mojo, source} ->
        [{:mojo, source, []}]

      {:mojo, source, opts} when is_list(opts) ->
        [{:mojo, source, opts}]

      other ->
        [other]
    end)
  end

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
