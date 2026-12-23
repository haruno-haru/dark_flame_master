defmodule DarkFlameMaster.CustomKernel do
  @moduledoc false

  alias DarkFlameMaster.{Graph, Mojo, Types}

  @supported_scalar_types [
    {:f, 32},
    {:f, 64},
    {:f, 16},
    {:bf, 16},
    {:s, 8},
    {:s, 16},
    {:s, 32},
    {:s, 64},
    {:u, 8},
    {:u, 16},
    {:u, 32},
    {:u, 64}
  ]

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
    :scalars,
    :in_place,
    :custom_grad,
    :zero_outputs,
    :imports,
    :fallback
  ]

  @enforce_keys [:output_template]
  defstruct [
    :name,
    :output_template,
    :builtin,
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
    scalar_count: 0,
    scalar_types: [],
    in_place: [],
    zero_outputs: [],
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

  @type in_place_entry :: {non_neg_integer(), non_neg_integer(), :strict | :bitcast}

  @type t :: %__MODULE__{
          name: String.t() | nil,
          output_template: Nx.Container.t(),
          builtin: {atom(), map()} | nil,
          gpu: String.t() | nil,
          gpu_origin: Mojo.t() | nil,
          gpu_symbol: String.t() | nil,
          gpu_launch: String.t() | nil,
          gpu_launch_origin: Mojo.t() | nil,
          grid_dim: dim() | nil,
          block_dim: dim() | nil,
          shared_mem_bytes: non_neg_integer() | DarkFlameMaster.SymDim.t() | nil,
          cpu: String.t() | nil,
          cpu_origin: Mojo.t() | nil,
          cpu_symbol: String.t() | nil,
          cpu_raises?: boolean(),
          dynamic_args: [integer() | DarkFlameMaster.SymDim.t()],
          scalar_count: non_neg_integer(),
          scalar_types: [Nx.Type.t()],
          in_place: [in_place_entry()],
          zero_outputs: [non_neg_integer()],
          imports: [String.t()],
          has_fallback?: boolean()
        }

  @doc false
  def supported_scalar_types, do: @supported_scalar_types

  @doc false
  def flatten_output_templates(%Nx.Tensor{} = t), do: [t]
  def flatten_output_templates(tuple) when is_tuple(tuple), do: Tuple.to_list(tuple)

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

    Enum.with_index(inputs)
    |> Enum.each(fn
      {%Nx.Tensor{}, _idx} ->
        :ok

      {other, idx} ->
        raise ArgumentError,
              "mojo_kernel/2 input[#{idx}] must be an %Nx.Tensor{}, got: #{inspect(other)}"
    end)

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

    name =
      case Keyword.get(opts, :name) do
        nil ->
          nil

        s when is_binary(s) ->
          s |> String.replace(~r/[\x00-\x1f\x7f]+/, " ") |> String.trim()

        other ->
          raise ArgumentError,
                "mojo_kernel/2 :name must be a string or nil, got: #{inspect(other)}"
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
      unless grid_dim != nil and block_dim != nil do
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

    out_templates = flatten_output_templates(output)
    scalars = validate_scalars!(Keyword.get(opts, :scalars, []))
    in_place = validate_in_place!(Keyword.get(opts, :in_place, []), inputs, out_templates)

    zero_outputs =
      validate_zero_outputs!(Keyword.get(opts, :zero_outputs, []), out_templates, in_place)

    all_args = inputs ++ scalars
    custom_grad = validate_custom_grad!(Keyword.get(opts, :custom_grad), inputs, all_args)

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
      scalar_count: length(scalars),
      scalar_types: Enum.map(scalars, & &1.type),
      in_place: in_place,
      zero_outputs: zero_outputs,
      imports: imports,
      has_fallback?: is_function(fallback)
    }

    arity = length(all_args)

    # Pack arbitrary-length inputs (and trailing scalar tensors) into a single tuple argument
    # for Nx.block/4 so there is no fixed upper bound on the number of input tensors.
    block_fun =
      if is_function(fallback) do
        unless is_function(fallback, arity) do
          expected_desc =
            if scalars == [],
              do: "arity #{arity} matching inputs",
              else: "arity #{arity} matching inputs + scalars"

          raise ArgumentError,
                "mojo_kernel/2 :fallback must have #{expected_desc}, got: #{inspect(fallback)}"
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
        attach_default_grad? = is_nil(custom_grad)

        fn spec_arg, input_tuple ->
          label = spec_arg.name || spec_arg.gpu_symbol || spec_arg.cpu_symbol || "anonymous"

          res =
            Nx.runtime_call(output, input_tuple, [], fn _args, _opts ->
              raise RuntimeError,
                    "DarkFlameMaster custom Mojo kernel #{inspect(label)} has no :fallback implementation for non-DarkFlameMaster execution"
            end)

          tuple_elems = Tuple.to_list(input_tuple)

          if attach_default_grad? and
               Enum.any?(tuple_elems, &match?(%Nx.Tensor{data: %Nx.Defn.Expr{}}, &1)) do
            Nx.Defn.Kernel.custom_grad(res, tuple_elems, fn _g ->
              raise ArgumentError,
                    "DarkFlameMaster custom Mojo kernel #{inspect(label)} is not differentiable without a :fallback or :custom_grad implementation"
            end)
          else
            res
          end
        end
      end

    block_res = Nx.block(spec, [List.to_tuple(all_args)], output, block_fun)
    wrap_block_custom_grad(block_res, custom_grad, all_args, "mojo_kernel/2")
  end

  @doc false
  def builtin?(%__MODULE__{builtin: {kind, attrs}}) when is_atom(kind) and is_map(attrs), do: true
  def builtin?(_), do: false

  @doc false
  def supports_target?(%__MODULE__{gpu: g, gpu_launch: gl, builtin: builtin}, :gpu),
    do:
      is_binary(g) or is_binary(gl) or
        match?({kind, attrs} when is_atom(kind) and is_map(attrs), builtin)

  def supports_target?(%__MODULE__{cpu: c}, :cpu),
    do: is_binary(c)

  @doc false
  def wrap_block_custom_grad(block_res, nil, _all_args, _label), do: block_res

  def wrap_block_custom_grad(block_res, {grad_inputs, grad_fun}, all_args, label) do
    has_expr? = Enum.any?(all_args, &match?(%Nx.Tensor{data: %Nx.Defn.Expr{}}, &1))

    if has_expr? do
      expected_len = length(grad_inputs)
      expr_grad_inputs = Enum.map(grad_inputs, &to_grad_expr/1)

      wrapped_fun = fn g ->
        grads =
          if is_function(grad_fun, 2) do
            grad_fun.(block_res, g)
          else
            grad_fun.(g)
          end

        unless is_list(grads) and length(grads) == expected_len and
                 Enum.all?(grads, &match?(%Nx.Tensor{}, &1)) do
          raise ArgumentError,
                "#{label} :custom_grad must return a list of #{expected_len} %Nx.Tensor{}(s) matching grad_inputs, got: #{inspect(grads)}"
        end

        grads
      end

      Nx.Defn.Kernel.custom_grad(block_res, expr_grad_inputs, wrapped_fun)
    else
      block_res
    end
  end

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

  @doc false
  def validate_output_template!(output, label \\ "mojo_kernel/2")
  def validate_output_template!(%Nx.Tensor{}, _label), do: :ok

  def validate_output_template!(tuple, label) when is_tuple(tuple) and tuple_size(tuple) > 0 do
    tuple
    |> Tuple.to_list()
    |> Enum.each(fn
      %Nx.Tensor{} ->
        :ok

      other ->
        raise ArgumentError,
              "#{label} :output must be an Nx.template or flat non-empty tuple of Nx.templates, got element: #{inspect(other)}"
    end)
  end

  def validate_output_template!(other, label) do
    raise ArgumentError,
          "#{label} :output must be an Nx.template or flat non-empty tuple of Nx.templates, got: #{inspect(other)}"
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

  defp validate_dim_elem!({:ceil_div, count, block}, :grid_dim)
       when is_integer(count) and count >= 0 and is_integer(block) and block > 0,
       do: :ok

  defp validate_dim_elem!({:ceil_div, count, block}, :block_dim)
       when is_integer(count) and count > 0 and is_integer(block) and block > 0,
       do: :ok

  defp validate_dim_elem!(other, :block_dim) do
    raise ArgumentError,
          "mojo_kernel/2 :block_dim element must be a positive integer or {:ceil_div, pos_int, pos_int}, got: #{inspect(other)}"
  end

  defp validate_dim_elem!(other, key) do
    raise ArgumentError,
          "mojo_kernel/2 #{inspect(key)} element must be a positive integer or {:ceil_div, non_neg_int, pos_int}, got: #{inspect(other)}"
  end

  defp validate_scalars!(raw) when is_list(raw) do
    if length(raw) > 64 do
      raise ArgumentError,
            "mojo_kernel/2 :scalars supports at most 64 scalar arguments, got #{length(raw)}"
    end

    Enum.with_index(raw)
    |> Enum.map(fn
      {%Nx.Tensor{shape: {}, type: type} = t, _idx} ->
        unless type in @supported_scalar_types do
          raise ArgumentError,
                "mojo_kernel/2 :scalars type #{inspect(type)} is not supported; expected one of #{inspect(@supported_scalar_types)}"
        end

        t

      {%Nx.Tensor{shape: shape}, idx} ->
        raise ArgumentError,
              "mojo_kernel/2 :scalars[#{idx}] must be a 0-D scalar tensor (shape {}), got shape #{inspect(shape)}"

      {n, _idx} when is_number(n) ->
        Nx.tensor(n, backend: Nx.BinaryBackend)

      {other, idx} ->
        raise ArgumentError,
              "mojo_kernel/2 :scalars[#{idx}] must be a 0-D %Nx.Tensor{} or number, got: #{inspect(other)}"
    end)
  end

  defp validate_scalars!(other) do
    raise ArgumentError,
          "mojo_kernel/2 :scalars must be a list of 0-D tensors or numbers, got: #{inspect(other)}"
  end

  @doc false
  def validate_in_place!(raw, inputs, out_templates, label \\ "mojo_kernel/2")

  def validate_in_place!(raw, _inputs, _out_templates, _label) when raw in [nil, false, []],
    do: []

  def validate_in_place!(true, inputs, out_templates, label) do
    if length(out_templates) != 1 do
      raise ArgumentError,
            "#{label} `in_place: true` is only valid for single-output kernels (got #{length(out_templates)} outputs); pass explicit `[{out_idx, in_idx}, ...]` pairs"
    end

    validate_in_place!([{0, 0, :strict}], inputs, out_templates, label)
  end

  def validate_in_place!(entries, inputs, out_templates, label) when is_list(entries) do
    n_in = length(inputs)
    n_out = length(out_templates)

    normalized =
      Enum.map(entries, fn
        {out_idx, in_idx} ->
          {out_idx, in_idx, :strict}

        {out_idx, in_idx, mode} when mode in [:strict, :bitcast] ->
          {out_idx, in_idx, mode}

        other ->
          raise ArgumentError,
                "#{label} :in_place entries must be `{out_idx, in_idx}` or `{out_idx, in_idx, :bitcast}`, got: #{inspect(other)}"
      end)

    {_, _} =
      Enum.reduce(normalized, {MapSet.new(), MapSet.new()}, fn {out_idx, in_idx, mode},
                                                               {seen_out, seen_in} ->
        unless is_integer(out_idx) and out_idx >= 0 and out_idx < n_out do
          raise ArgumentError,
                "#{label} :in_place out_idx #{inspect(out_idx)} is out of bounds for #{n_out} output(s)"
        end

        unless is_integer(in_idx) and in_idx >= 0 and in_idx < n_in do
          raise ArgumentError,
                "#{label} :in_place in_idx #{inspect(in_idx)} is out of bounds for #{n_in} input(s)"
        end

        if MapSet.member?(seen_out, out_idx) do
          raise ArgumentError,
                "#{label} :in_place output index #{out_idx} is declared more than once"
        end

        if MapSet.member?(seen_in, in_idx) do
          raise ArgumentError,
                "#{label} :in_place input index #{in_idx} is donated to more than one output"
        end

        in_t = Enum.at(inputs, in_idx)
        out_t = Enum.at(out_templates, out_idx)
        in_bytes = Types.byte_size(in_t.shape, in_t.type)
        out_bytes = Types.byte_size(out_t.shape, out_t.type)

        case mode do
          :strict ->
            unless in_t.shape == out_t.shape and in_t.type == out_t.type do
              raise ArgumentError,
                    "#{label} :in_place pair {#{out_idx}, #{in_idx}} requires matching shape and type " <>
                      "(got input #{inspect(in_t.shape)} #{inspect(in_t.type)}, output #{inspect(out_t.shape)} #{inspect(out_t.type)}); " <>
                      "for byte-level reinterpretation with equal byte size, pass {#{out_idx}, #{in_idx}, :bitcast}"
            end

          :bitcast ->
            unless in_bytes == out_bytes do
              raise ArgumentError,
                    "#{label} :in_place pair {#{out_idx}, #{in_idx}, :bitcast} requires equal byte sizes " <>
                      "(got input #{in_bytes} bytes, output #{out_bytes} bytes)"
            end
        end

        {MapSet.put(seen_out, out_idx), MapSet.put(seen_in, in_idx)}
      end)

    Enum.sort_by(normalized, &elem(&1, 0))
  end

  def validate_in_place!(other, _inputs, _out_templates, label) do
    raise ArgumentError,
          "#{label} :in_place must be a boolean or list of `{out_idx, in_idx}` / `{out_idx, in_idx, :bitcast}` pairs, got: #{inspect(other)}"
  end

  @doc false
  def validate_zero_outputs!(raw, out_templates, in_place, label \\ "mojo_kernel/2")

  def validate_zero_outputs!(raw, _out_templates, _in_place, _label) when raw in [nil, false, []],
    do: []

  def validate_zero_outputs!(true, out_templates, in_place, label) do
    validate_zero_outputs!(
      Enum.to_list(0..(length(out_templates) - 1)),
      out_templates,
      in_place,
      label
    )
  end

  def validate_zero_outputs!(indices, out_templates, in_place, label) when is_list(indices) do
    n_out = length(out_templates)

    Enum.each(indices, fn idx ->
      unless is_integer(idx) and idx >= 0 and idx < n_out do
        raise ArgumentError,
              "#{label} :zero_outputs index #{inspect(idx)} is out of bounds for #{n_out} output(s)"
      end
    end)

    canonical = indices |> Enum.uniq() |> Enum.sort()
    in_place_outs = MapSet.new(in_place, &elem(&1, 0))
    overlap = Enum.filter(canonical, &MapSet.member?(in_place_outs, &1))

    if overlap != [] do
      raise ArgumentError,
            "#{label} :zero_outputs and :in_place cannot share output index(es): #{inspect(overlap)}"
    end

    canonical
  end

  def validate_zero_outputs!(other, _out_templates, _in_place, label) do
    raise ArgumentError,
          "#{label} :zero_outputs must be a boolean or list of output indices, got: #{inspect(other)}"
  end

  @doc false
  def validate_custom_grad!(raw, inputs, all_args, label \\ "mojo_kernel/2")

  def validate_custom_grad!(nil, _inputs, _all_args, _label), do: nil

  def validate_custom_grad!(fun, inputs, _all_args, _label)
      when is_function(fun, 1) or is_function(fun, 2) do
    {inputs, fun}
  end

  def validate_custom_grad!({grad_inputs, fun}, _inputs, all_args, label)
      when is_list(grad_inputs) and (is_function(fun, 1) or is_function(fun, 2)) do
    Enum.reduce(grad_inputs, [], fn gi, seen ->
      unless match?(%Nx.Tensor{}, gi) and Enum.any?(all_args, &same_arg_tensor?(&1, gi)) do
        raise ArgumentError,
              "#{label} :custom_grad grad_inputs element #{inspect(gi)} must belong to inputs ++ scalars"
      end

      if Enum.any?(seen, &same_arg_tensor?(&1, gi)) do
        raise ArgumentError,
              "#{label} :custom_grad grad_inputs contains duplicate tensor #{inspect(gi)}"
      end

      [gi | seen]
    end)

    {grad_inputs, fun}
  end

  def validate_custom_grad!(other, _inputs, _all_args, label) do
    raise ArgumentError,
          "#{label} :custom_grad must be a fun/1, fun/2, or `{grad_inputs, fun}` tuple, got: #{inspect(other)}"
  end

  defp same_arg_tensor?(
         %Nx.Tensor{data: %Nx.Defn.Expr{id: id1}},
         %Nx.Tensor{data: %Nx.Defn.Expr{id: id2}}
       ),
       do: id1 == id2

  defp same_arg_tensor?(%Nx.Tensor{} = a, %Nx.Tensor{} = b), do: a == b
  defp same_arg_tensor?(_, _), do: false

  defp to_grad_expr(%Nx.Tensor{data: %Nx.Defn.Expr{}} = t), do: t
  defp to_grad_expr(%Nx.Tensor{} = t), do: Nx.Defn.Expr.tensor(t)
end
