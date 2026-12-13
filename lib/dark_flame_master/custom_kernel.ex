defmodule DarkFlameMaster.CustomKernel do
  @moduledoc """
  Escape hatch for embedding hand-written Mojo 1.2 CPU/GPU kernels directly inside `Nx.defn`
  computation graphs via `Nx.block/4`.

  Custom Mojo kernels compile into the exact same AOT shared library and execute on the same
  persistent GPU `DeviceContext` / stream as surrounding `Nx.defn` operations, with zero
  intermediate host transfers.

  Providing an optional `:fallback` function allows the exact same `Nx.defn` to execute
  portably on other compilers (`EMLX`, `Nx.Defn.Evaluator`) or on a target (`:cpu` / `:gpu`)
  for which no hand-written Mojo implementation was supplied.

  ## Example

      defmodule MyOps do
        import Nx.Defn
        import DarkFlameMaster.CustomKernel

        defn fast_scale_bias(x, bias) do
          n = Nx.size(x)
          cols = Nx.axis_size(x, -1)

          mojo_kernel([x, bias],
            output: Nx.template(Nx.shape(x), :f32),
            grid_dim: div(n + 255, 256),
            block_dim: 256,
            gpu: \"\"\"
            def scale_bias_gpu(
                x: Pointer[Float32, MutAnyOrigin],
                b: Pointer[Float32, MutAnyOrigin],
                dst: Pointer[Float32, MutAnyOrigin],
            ):
                var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
                if idx < \#{n}:
                    dst[unsafe_offset=idx] = x[unsafe_offset=idx] * Float32(2.0) + b[unsafe_offset=idx % \#{cols}]
            \"\"\",
            fallback: fn x_in, b_in -> Nx.add(Nx.multiply(x_in, 2.0), b_in) end
          )
        end
      end
  """

  import Nx.Defn, only: [deftransform: 2]

  alias DarkFlameMaster.{Graph, Mojo}

  @enforce_keys [:output_template]
  defstruct [
    :name,
    :output_template,
    :gpu,
    :gpu_origin,
    :gpu_symbol,
    :gpu_launch,
    :gpu_launch_origin,
    :grid_dim,
    :block_dim,
    :shared_mem_bytes,
    :cpu,
    :cpu_origin,
    :cpu_symbol,
    :cpu_raises?,
    dynamic_args: [],
    imports: [],
    has_fallback?: false
  ]

  @type dim_elem ::
          pos_integer()
          | {:ceil_div, integer() | DarkFlameMaster.SymDim.t(), pos_integer()}
          | DarkFlameMaster.SymDim.t()

  @type dim ::
          dim_elem()
          | {dim_elem(), dim_elem()}
          | {dim_elem(), dim_elem(), dim_elem()}

  @type t :: %__MODULE__{
          name: String.t() | nil,
          output_template: Nx.Container.t(),
          gpu: String.t() | nil,
          gpu_origin: Mojo.t() | nil,
          gpu_symbol: String.t() | nil,
          gpu_launch: String.t() | nil,
          gpu_launch_origin: Mojo.t() | nil,
          grid_dim: dim() | nil,
          block_dim: dim() | nil,
          shared_mem_bytes: non_neg_integer() | nil,
          cpu: String.t() | nil,
          cpu_origin: Mojo.t() | nil,
          cpu_symbol: String.t() | nil,
          cpu_raises?: boolean(),
          dynamic_args: [integer() | DarkFlameMaster.SymDim.t()],
          imports: [String.t()],
          has_fallback?: boolean()
        }

  @doc """
  Embeds a hand-written Mojo 1.2 kernel directly inside an `Nx.defn` function.

  ## Arguments

    * `inputs` - A non-empty list of input tensors passed to the Mojo kernel in positional order.
    * `opts` - Keyword list of kernel configuration:
      * `:output` (required) - Output `Nx.template/2` or tuple of templates (for multi-output kernels).
      * `:gpu` - Mojo 1.2 GPU kernel function source. Inputs are passed first as `Pointer[T, MutAnyOrigin]`,
        followed by outputs as `Pointer[U, MutAnyOrigin]`.
      * `:gpu_symbol` - Name of the GPU kernel function (auto-detected from the first `def <name>(` in `:gpu` if omitted).
      * `:grid_dim` - GPU launch grid dimensions (`int`, `{x, y}`, or `{x, y, z}`). Required when `:gpu` is set and `:gpu_launch` is omitted.
      * `:block_dim` - GPU launch block dimensions (`int`, `{x, y}`, or `{x, y, z}`). Required when `:gpu` is set and `:gpu_launch` is omitted.
      * `:shared_mem_bytes` - Optional dynamic shared memory size in bytes for GPU launch.
      * `:gpu_launch` - Optional raw Mojo statements emitted directly inside `dfm_gpu_exec` instead of a single
        `enqueue_function` call. Input `DeviceBuffer`s are bound to `in_0, in_1, ...`, output `DeviceBuffer`s to
        `out_0, out_1, ...`, and the `DeviceContext` reference is `ctx`.
      * `:cpu` - Mojo 1.2 CPU function source receiving input pointers followed by output pointers.
      * `:cpu_symbol` - Name of the CPU function (auto-detected from the first `def <name>(` in `:cpu` if omitted).
      * `:imports` - Optional list of extra Mojo import lines (e.g., `["from max.gpu import barrier"]`).
      * `:dynamic_args` - Optional list of integer runtime dimension arguments passed as trailing `Int64`
        parameters to both `:gpu` and `:cpu` custom kernels (enabling symbolic dynamic shapes with
        `DarkFlameMaster.compile/3`). `:grid_dim` also accepts `{:ceil_div, count, block_size}`.
      * `:fallback` - Optional Elixir/Nx function with arity `length(inputs)` used by non-DFM compilers
        (`EMLX`, `Nx.Defn.Evaluator`) or when compiling for a target without custom Mojo code.
      * `:name` - Optional human-readable label for IR inspection and generated Mojo comments.
  """
  deftransform mojo_kernel(inputs, opts) do
    do_mojo_kernel(inputs, opts)
  end

  @doc false
  def do_mojo_kernel(inputs, opts) when is_list(inputs) and is_list(opts) do
    if inputs == [] do
      raise ArgumentError, "mojo_kernel/2 requires at least one input tensor"
    end

    output =
      Keyword.get(opts, :output) ||
        raise ArgumentError,
              "mojo_kernel/2 requires an :output Nx.template (or tuple of templates)"

    {gpu_src, gpu_origin} = validate_source_opt(opts, :gpu)
    {gpu_launch, gpu_launch_origin} = validate_source_opt(opts, :gpu_launch)
    {cpu_src, cpu_origin} = validate_source_opt(opts, :cpu)
    fallback = Keyword.get(opts, :fallback)

    if is_nil(gpu_src) and is_nil(gpu_launch) and is_nil(cpu_src) do
      raise ArgumentError,
            "mojo_kernel/2 requires at least one of :gpu, :gpu_launch, or :cpu Mojo source"
    end

    gpu_symbol =
      if is_binary(gpu_src) do
        Keyword.get(opts, :gpu_symbol) || extract_first_def_name!(gpu_src, :gpu)
      end

    if is_binary(gpu_src) and is_nil(gpu_launch) do
      unless Keyword.has_key?(opts, :grid_dim) and Keyword.has_key?(opts, :block_dim) do
        raise ArgumentError,
              "mojo_kernel/2 with :gpu requires :grid_dim and :block_dim (or provide :gpu_launch)"
      end
    end

    {cpu_symbol, cpu_raises?} =
      if is_binary(cpu_src) do
        sym = Keyword.get(opts, :cpu_symbol) || extract_first_def_name!(cpu_src, :cpu)
        {sym, detect_raises?(cpu_src, sym)}
      else
        {nil, false}
      end

    imports =
      opts
      |> Keyword.get(:imports, [])
      |> List.wrap()
      |> Enum.map(&String.trim/1)
      |> Enum.reject(&(&1 == ""))

    dynamic_args = Keyword.get(opts, :dynamic_args, [])

    unless is_list(dynamic_args) and Enum.all?(dynamic_args, &is_integer/1) do
      raise ArgumentError,
            "mojo_kernel/2 :dynamic_args must be a list of integers, got: #{inspect(dynamic_args)}"
    end

    spec = %__MODULE__{
      name: Keyword.get(opts, :name),
      output_template: output,
      gpu: gpu_src,
      gpu_origin: gpu_origin,
      gpu_symbol: gpu_symbol,
      gpu_launch: gpu_launch,
      gpu_launch_origin: gpu_launch_origin,
      grid_dim: Keyword.get(opts, :grid_dim),
      block_dim: Keyword.get(opts, :block_dim),
      shared_mem_bytes: Keyword.get(opts, :shared_mem_bytes),
      cpu: cpu_src,
      cpu_origin: cpu_origin,
      cpu_symbol: cpu_symbol,
      cpu_raises?: cpu_raises?,
      dynamic_args: dynamic_args,
      imports: imports,
      has_fallback?: is_function(fallback)
    }

    arity = length(inputs)

    block_fun =
      if is_function(fallback) do
        unless is_function(fallback, arity) do
          raise ArgumentError,
                "mojo_kernel/2 :fallback must have arity #{arity} matching inputs, got: #{inspect(fallback)}"
        end

        wrap_block_fun(arity, fn _spec, args -> apply(fallback, args) end)
      else
        # Placeholder expression used solely for shape/type tracing when no :fallback is given.
        wrap_block_fun(arity, fn spec_arg, [arg0 | _] ->
          case arg0 do
            %Nx.Tensor{data: %Nx.Defn.Expr{}} ->
              template_placeholder(output)

            _ ->
              label = spec_arg.name || spec_arg.gpu_symbol || spec_arg.cpu_symbol || "anonymous"

              raise RuntimeError,
                    "DarkFlameMaster custom Mojo kernel #{inspect(label)} has no :fallback implementation for non-DarkFlameMaster execution"
          end
        end)
      end

    Nx.block(spec, inputs, output, block_fun)
  end

  @doc false
  def supports_target?(%__MODULE__{gpu: g, gpu_launch: gl}, :gpu),
    do: is_binary(g) or is_binary(gl)

  def supports_target?(%__MODULE__{cpu: c}, :cpu),
    do: is_binary(c)

  @doc false
  @spec source_origins(Graph.t()) :: [Mojo.t()]
  def source_origins(%Graph{target: :gpu} = graph) do
    specs =
      graph
      |> Graph.all_stages()
      |> Enum.flat_map(fn
        {:custom_kernel, %{spec: %__MODULE__{} = spec}} -> [spec]
        _ -> []
      end)

    gpu_origins =
      Enum.flat_map(specs, fn
        %{gpu_origin: %Mojo{} = origin} -> [origin]
        _ -> []
      end)

    launch_origins =
      Enum.flat_map(specs, fn
        %{gpu_launch_origin: %Mojo{} = origin} -> [origin]
        _ -> []
      end)

    gpu_origins ++ launch_origins
  end

  def source_origins(%Graph{target: :cpu} = graph) do
    graph
    |> Graph.all_stages()
    |> Enum.flat_map(fn
      {:custom_kernel, %{spec: %__MODULE__{cpu_origin: %Mojo{} = origin}}} -> [origin]
      _ -> []
    end)
  end

  defp validate_source_opt(opts, key) do
    case Keyword.get(opts, key) do
      nil ->
        {nil, nil}

      %Mojo{code: code} = mojo when is_binary(code) ->
        {code, mojo}

      src when is_binary(src) ->
        {src, nil}

      other ->
        raise ArgumentError,
              "mojo_kernel/2 #{inspect(key)} must be a String or %DarkFlameMaster.Mojo{}, got: #{inspect(other)}"
    end
  end

  defp extract_first_def_name!(source, key) do
    case Regex.run(~r/^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*[\(\[]/m, source) do
      [_, name] ->
        name

      nil ->
        raise ArgumentError,
              "could not detect Mojo function name in #{inspect(key)} source; pass :#{key}_symbol explicitly"
    end
  end

  defp detect_raises?(source, sym) do
    Regex.match?(~r/^\s*def\s+#{Regex.escape(sym)}\b[^\n]*\braises\b/m, source) or
      Regex.match?(~r/\)\s*(?:->\s*[^\n:]+)?\s*raises\s*:/m, source)
  end

  defp template_placeholder(%Nx.Tensor{} = tmpl) do
    Nx.Defn.Expr.constant(tmpl, 0, [])
  end

  defp template_placeholder(tuple) when is_tuple(tuple) do
    tuple
    |> Tuple.to_list()
    |> Enum.map(&template_placeholder/1)
    |> List.to_tuple()
  end

  defp template_placeholder(other) do
    raise ArgumentError,
          "mojo_kernel/2 :output must be an Nx.template or tuple of Nx.templates, got: #{inspect(other)}"
  end

  # Generate exact-arity wrapper closures expected by Nx.block/4 (arity = length(inputs) + 1)
  defp wrap_block_fun(1, f), do: fn s, a -> f.(s, [a]) end
  defp wrap_block_fun(2, f), do: fn s, a, b -> f.(s, [a, b]) end
  defp wrap_block_fun(3, f), do: fn s, a, b, c -> f.(s, [a, b, c]) end
  defp wrap_block_fun(4, f), do: fn s, a, b, c, d -> f.(s, [a, b, c, d]) end
  defp wrap_block_fun(5, f), do: fn s, a, b, c, d, e -> f.(s, [a, b, c, d, e]) end
  defp wrap_block_fun(6, f), do: fn s, a, b, c, d, e, g -> f.(s, [a, b, c, d, e, g]) end
  defp wrap_block_fun(7, f), do: fn s, a, b, c, d, e, g, h -> f.(s, [a, b, c, d, e, g, h]) end

  defp wrap_block_fun(8, f),
    do: fn s, a, b, c, d, e, g, h, i -> f.(s, [a, b, c, d, e, g, h, i]) end

  defp wrap_block_fun(n, _f) do
    raise ArgumentError, "mojo_kernel/2 currently supports up to 8 input tensors, got #{n}"
  end
end
