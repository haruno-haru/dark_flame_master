defmodule DarkFlameMaster.CustomKernel do
  @moduledoc false

  alias DarkFlameMaster.{Graph, Mojo}

  @allowed_opt_keys [
    :name,
    :output,
    :gpu,
    :gpu_symbol,
    :gpu_launch,
    :grid_dim,
    :block_dim,
    :shared_mem_bytes,
    :cpu,
    :cpu_symbol,
    :dynamic_args,
    :imports,
    :fallback
  ]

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

  @doc false
  def do_mojo_kernel(inputs, opts) when is_list(inputs) and is_list(opts) do
    unless Keyword.keyword?(opts) do
      raise ArgumentError, "mojo_kernel/2 expected keyword list options, got: #{inspect(opts)}"
    end

    case Keyword.keys(opts) -- @allowed_opt_keys do
      [] ->
        :ok

      unknown ->
        raise ArgumentError, "unknown mojo_kernel/2 option(s): #{inspect(Enum.uniq(unknown))}"
    end

    if inputs == [] do
      raise ArgumentError, "mojo_kernel/2 requires at least one input tensor"
    end

    output =
      Keyword.get(opts, :output) ||
        raise ArgumentError,
              "mojo_kernel/2 requires an :output Nx.template (or tuple of templates)"

    validate_output_template!(output)

    {gpu_src, gpu_origin} = validate_source_opt(opts, :gpu)
    {gpu_launch, gpu_launch_origin} = validate_source_opt(opts, :gpu_launch)
    {cpu_src, cpu_origin} = validate_source_opt(opts, :cpu)
    fallback = Keyword.get(opts, :fallback)

    if fallback != nil and not is_function(fallback) do
      raise ArgumentError,
            "mojo_kernel/2 :fallback must be a function or nil, got: #{inspect(fallback)}"
    end

    if is_nil(gpu_src) and is_nil(gpu_launch) and is_nil(cpu_src) do
      raise ArgumentError,
            "mojo_kernel/2 requires at least one of :gpu, :gpu_launch, or :cpu Mojo source"
    end

    name = Keyword.get(opts, :name)

    if name != nil and not is_binary(name) do
      raise ArgumentError,
            "mojo_kernel/2 :name must be a string or nil, got: #{inspect(name)}"
    end

    raw_gpu_symbol = Keyword.get(opts, :gpu_symbol)

    if raw_gpu_symbol != nil and not (is_binary(raw_gpu_symbol) and raw_gpu_symbol != "") do
      raise ArgumentError,
            "mojo_kernel/2 :gpu_symbol must be a non-empty string or nil, got: #{inspect(raw_gpu_symbol)}"
    end

    gpu_symbol =
      if is_binary(gpu_src) do
        raw_gpu_symbol || extract_first_def_name!(gpu_src, :gpu)
      end

    grid_dim = Keyword.get(opts, :grid_dim)
    block_dim = Keyword.get(opts, :block_dim)
    shared_mem_bytes = Keyword.get(opts, :shared_mem_bytes)

    if is_binary(gpu_src) and is_nil(gpu_launch) do
      unless Keyword.has_key?(opts, :grid_dim) and Keyword.has_key?(opts, :block_dim) do
        raise ArgumentError,
              "mojo_kernel/2 with :gpu requires :grid_dim and :block_dim (or provide :gpu_launch)"
      end
    end

    if grid_dim != nil, do: validate_launch_dim!(grid_dim, :grid_dim)
    if block_dim != nil, do: validate_launch_dim!(block_dim, :block_dim)

    if shared_mem_bytes != nil and not (is_integer(shared_mem_bytes) and shared_mem_bytes >= 0) do
      raise ArgumentError,
            "mojo_kernel/2 :shared_mem_bytes must be a non-negative integer, got: #{inspect(shared_mem_bytes)}"
    end

    raw_cpu_symbol = Keyword.get(opts, :cpu_symbol)

    if raw_cpu_symbol != nil and not (is_binary(raw_cpu_symbol) and raw_cpu_symbol != "") do
      raise ArgumentError,
            "mojo_kernel/2 :cpu_symbol must be a non-empty string or nil, got: #{inspect(raw_cpu_symbol)}"
    end

    {cpu_symbol, cpu_raises?} =
      if is_binary(cpu_src) do
        sym = raw_cpu_symbol || extract_first_def_name!(cpu_src, :cpu)
        {sym, detect_raises?(cpu_src, sym)}
      else
        {nil, false}
      end

    raw_imports = Keyword.get(opts, :imports, [])

    imports =
      case raw_imports do
        s when is_binary(s) ->
          [String.trim(s)]

        list when is_list(list) ->
          Enum.map(list, fn
            s when is_binary(s) ->
              String.trim(s)

            other ->
              raise ArgumentError,
                    "mojo_kernel/2 :imports entries must be strings, got: #{inspect(other)}"
          end)

        other ->
          raise ArgumentError,
                "mojo_kernel/2 :imports must be a string or list of strings, got: #{inspect(other)}"
      end
      |> Enum.reject(&(&1 == ""))

    dynamic_args = Keyword.get(opts, :dynamic_args, [])

    unless is_list(dynamic_args) and Enum.all?(dynamic_args, &is_integer/1) do
      raise ArgumentError,
            "mojo_kernel/2 :dynamic_args must be a list of integers, got: #{inspect(dynamic_args)}"
    end

    spec = %__MODULE__{
      name: name,
      output_template: output,
      gpu: gpu_src,
      gpu_origin: gpu_origin,
      gpu_symbol: gpu_symbol,
      gpu_launch: gpu_launch,
      gpu_launch_origin: gpu_launch_origin,
      grid_dim: grid_dim,
      block_dim: block_dim,
      shared_mem_bytes: shared_mem_bytes,
      cpu: cpu_src,
      cpu_origin: cpu_origin,
      cpu_symbol: cpu_symbol,
      cpu_raises?: cpu_raises?,
      dynamic_args: dynamic_args,
      imports: imports,
      has_fallback?: is_function(fallback)
    }

    arity = length(inputs)

    # Pack arbitrary-length inputs into a single tuple argument for Nx.block/4 so there is no
    # fixed upper bound on the number of input tensors.
    block_fun =
      if is_function(fallback) do
        unless is_function(fallback, arity) do
          raise ArgumentError,
                "mojo_kernel/2 :fallback must have arity #{arity} matching inputs, got: #{inspect(fallback)}"
        end

        fn _spec, input_tuple ->
          res = apply(fallback, Tuple.to_list(input_tuple))

          unless Nx.compatible?(res, output) do
            raise ArgumentError,
                  "mojo_kernel/2 :fallback returned #{inspect(res)}, which is incompatible with :output template #{inspect(output)}"
          end

          res
        end
      else
        fn spec_arg, input_tuple ->
          label = spec_arg.name || spec_arg.gpu_symbol || spec_arg.cpu_symbol || "anonymous"

          res =
            Nx.runtime_call(output, input_tuple, [], fn _args, _opts ->
              raise RuntimeError,
                    "DarkFlameMaster custom Mojo kernel #{inspect(label)} has no :fallback implementation for non-DarkFlameMaster execution"
            end)

          if match?(%Nx.Tensor{data: %Nx.Defn.Expr{}}, elem(input_tuple, 0)) do
            Nx.Defn.Kernel.custom_grad(res, Tuple.to_list(input_tuple), fn _g ->
              raise ArgumentError,
                    "DarkFlameMaster custom Mojo kernel #{inspect(label)} is not differentiable without a :fallback implementation"
            end)
          else
            res
          end
        end
      end

    Nx.block(spec, [List.to_tuple(inputs)], output, block_fun)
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
    stripped = strip_triple_quoted_strings(source)

    case Regex.run(~r/^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*[\(\[]/m, stripped) do
      [_, name] ->
        name

      nil ->
        raise ArgumentError,
              "could not detect Mojo `def` function name in #{inspect(key)} source; pass :#{key}_symbol explicitly"
    end
  end

  # Scopes `raises` detection strictly to `def <sym>`'s own signature (handles multi-line
  # parameter lists, docstrings, and `#` line comments without falsely matching helper functions).
  defp detect_raises?(source, sym) do
    stripped = strip_triple_quoted_strings(source)

    case Regex.run(~r/^\s*def\s+#{Regex.escape(sym)}\b/m, stripped, return: :index) do
      [{start, len}] ->
        tail = binary_part(stripped, start + len, byte_size(stripped) - (start + len))
        header_after_params = extract_def_trailer(tail)
        Regex.match?(~r/\braises\b/, header_after_params)

      nil ->
        false
    end
  end

  defp strip_triple_quoted_strings(source) do
    source
    |> then(&Regex.replace(~r/\"\"\"[\s\S]*?\"\"\"/, &1, "\"\"\"\"\"\""))
    |> then(&Regex.replace(~r/'''[\s\S]*?'''/, &1, "''''''"))
  end

  defp extract_def_trailer(tail) do
    # Walk from `def`/`fn <sym>` until the top-level `:` that ends the function header,
    # capturing only text outside nested `(...)`, `[...]`, and `#...\n` comments.
    scan_def_header(tail, 0, 0, [])
  end

  defp scan_def_header(<<>>, _paren, _bracket, acc),
    do: acc |> Enum.reverse() |> IO.iodata_to_binary()

  defp scan_def_header(<<?#, rest::binary>>, p, b, acc),
    do: scan_def_header(skip_line_comment(rest), p, b, acc)

  defp scan_def_header(<<?(, rest::binary>>, p, b, acc), do: scan_def_header(rest, p + 1, b, acc)

  defp scan_def_header(<<?), rest::binary>>, p, b, acc) when p > 0,
    do: scan_def_header(rest, p - 1, b, acc)

  defp scan_def_header(<<?[, rest::binary>>, p, b, acc), do: scan_def_header(rest, p, b + 1, acc)

  defp scan_def_header(<<?], rest::binary>>, p, b, acc) when b > 0,
    do: scan_def_header(rest, p, b - 1, acc)

  defp scan_def_header(<<?:, _rest::binary>>, 0, 0, acc),
    do: acc |> Enum.reverse() |> IO.iodata_to_binary()

  defp scan_def_header(<<ch, rest::binary>>, 0, 0, acc),
    do: scan_def_header(rest, 0, 0, [ch | acc])

  defp scan_def_header(<<_ch, rest::binary>>, p, b, acc), do: scan_def_header(rest, p, b, acc)

  defp skip_line_comment(<<>>), do: <<>>
  defp skip_line_comment(<<?\n, rest::binary>>), do: rest
  defp skip_line_comment(<<_ch, rest::binary>>), do: skip_line_comment(rest)

  defp validate_output_template!(%Nx.Tensor{}), do: :ok

  defp validate_output_template!(tuple) when is_tuple(tuple) and tuple_size(tuple) > 0 do
    tuple |> Tuple.to_list() |> Enum.each(&validate_output_template!/1)
  end

  defp validate_output_template!(other) do
    raise ArgumentError,
          "mojo_kernel/2 :output must be an Nx.template or non-empty tuple of Nx.templates, got: #{inspect(other)}"
  end

  defp validate_launch_dim!({:ceil_div, _, _} = elem, key) do
    validate_dim_elem!(elem, key)
  end

  defp validate_launch_dim!({x, y, z}, key) do
    validate_dim_elem!(x, key)
    validate_dim_elem!(y, key)
    validate_dim_elem!(z, key)
  end

  defp validate_launch_dim!({x, y}, key) do
    validate_dim_elem!(x, key)
    validate_dim_elem!(y, key)
  end

  defp validate_launch_dim!(elem, key) do
    validate_dim_elem!(elem, key)
  end

  defp validate_dim_elem!(n, _key) when is_integer(n) and n > 0, do: :ok

  defp validate_dim_elem!({:ceil_div, count, block}, _key)
       when is_integer(count) and count >= 0 and is_integer(block) and block > 0,
       do: :ok

  defp validate_dim_elem!(other, key) do
    raise ArgumentError,
          "mojo_kernel/2 #{inspect(key)} element must be a positive integer or {:ceil_div, non_neg_int, pos_int}, got: #{inspect(other)}"
  end
end
