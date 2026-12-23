defmodule DarkFlameMaster.CustomKernel.Builtin do
  @moduledoc false

  alias DarkFlameMaster.CustomKernel

  @allowed_opts [:fallback, :in_place, :zero_outputs, :name, :custom_grad]
  @binary_ops [:add, :subtract, :multiply, :divide, :max, :min]

  @doc false
  @spec invoke(atom(), [Nx.Tensor.t()], Nx.Container.t(), map(), keyword()) :: Nx.Container.t()
  def invoke(kind, args, output_template, attrs \\ %{}, opts \\ []) do
    unless is_atom(kind) and kind not in [nil, true, false] do
      raise ArgumentError,
            "builtin kernel kind must be a non-boolean atom, got: #{inspect(kind)}"
    end

    unless is_list(args) and args != [] do
      raise ArgumentError,
            "builtin kernel #{inspect(kind)} requires a non-empty list of input tensors"
    end

    Enum.with_index(args)
    |> Enum.each(fn
      {%Nx.Tensor{}, _idx} ->
        :ok

      {other, idx} ->
        raise ArgumentError,
              "builtin kernel #{inspect(kind)} input[#{idx}] must be an %Nx.Tensor{}, got: #{inspect(other)}"
    end)

    CustomKernel.validate_output_template!(output_template, "builtin kernel")

    unless is_map(attrs) do
      raise ArgumentError,
            "builtin kernel #{inspect(kind)} attrs must be a map, got: #{inspect(attrs)}"
    end

    validate_static_term!(attrs, kind)

    unless Keyword.keyword?(opts) do
      raise ArgumentError,
            "builtin kernel #{inspect(kind)} opts must be a keyword list, got: #{inspect(opts)}"
    end

    case Keyword.keys(opts) -- @allowed_opts do
      [] ->
        :ok

      unknown ->
        raise ArgumentError,
              "unknown builtin kernel #{inspect(kind)} option(s): #{inspect(Enum.uniq(unknown))}"
    end

    arity = length(args)
    fallback = Keyword.get(opts, :fallback)

    unless is_function(fallback, arity) do
      raise ArgumentError,
            "builtin kernel #{inspect(kind)} requires a :fallback function of arity #{arity}, got: #{inspect(fallback)}"
    end

    out_templates = CustomKernel.flatten_output_templates(output_template)

    in_place =
      CustomKernel.validate_in_place!(
        Keyword.get(opts, :in_place, []),
        args,
        out_templates,
        "builtin kernel"
      )

    zero_outputs =
      CustomKernel.validate_zero_outputs!(
        Keyword.get(opts, :zero_outputs, []),
        out_templates,
        in_place,
        "builtin kernel"
      )

    custom_grad =
      CustomKernel.validate_custom_grad!(
        Keyword.get(opts, :custom_grad),
        args,
        args,
        "builtin kernel"
      )

    name =
      case Keyword.get(opts, :name) do
        nil ->
          "builtin:#{kind}"

        s when is_binary(s) ->
          s |> String.replace(~r/[\x00-\x1f\x7f]+/, " ") |> String.trim()

        other ->
          raise ArgumentError,
                "builtin kernel #{inspect(kind)} :name must be a string or nil, got: #{inspect(other)}"
      end

    spec = %CustomKernel{
      name: name,
      output_template: output_template,
      builtin: {kind, attrs},
      in_place: in_place,
      zero_outputs: zero_outputs,
      has_fallback?: true
    }

    block_fun = fn _spec, input_tuple ->
      res = apply(fallback, Tuple.to_list(input_tuple))

      unless Nx.compatible?(res, output_template) do
        raise ArgumentError,
              "builtin kernel #{inspect(kind)} :fallback returned #{inspect(res)}, " <>
                "which is incompatible with output template #{inspect(output_template)}"
      end

      res
    end

    block_res = Nx.block(spec, [List.to_tuple(args)], output_template, block_fun)
    CustomKernel.wrap_block_custom_grad(block_res, custom_grad, args, "builtin kernel")
  end

  @doc false
  @spec inplace_elem_binary_group([Nx.Tensor.t()], [Nx.Tensor.t()], keyword()) ::
          Nx.Container.t()
  def inplace_elem_binary_group(states, operands, opts \\ [])
      when is_list(states) and is_list(operands) and is_list(opts) do
    if states == [] or length(states) != length(operands) do
      raise ArgumentError,
            "inplace_elem_binary_group/3 requires non-empty equal-length states and operands lists"
    end

    k = length(states)

    op_list =
      case {Keyword.get(opts, :op), Keyword.get(opts, :ops)} do
        {nil, nil} ->
          List.duplicate(:add, k)

        {op, nil} when op in @binary_ops ->
          List.duplicate(op, k)

        {nil, ops} when is_list(ops) and length(ops) == k ->
          unless Enum.all?(ops, &(&1 in @binary_ops)) do
            raise ArgumentError,
                  "inplace_elem_binary_group/3 :ops entries must be in #{inspect(@binary_ops)}, got: #{inspect(ops)}"
          end

          ops

        _ ->
          raise ArgumentError,
                "inplace_elem_binary_group/3 expects :op in #{inspect(@binary_ops)} or :ops list of length #{k}"
      end

    Enum.zip(states, operands)
    |> Enum.with_index()
    |> Enum.each(fn {{s, r}, idx} ->
      unless match?(%Nx.Tensor{}, s) and match?(%Nx.Tensor{}, r) do
        raise ArgumentError,
              "inplace_elem_binary_group/3 entry #{idx} must be %Nx.Tensor{} arguments"
      end

      unless s.type == r.type do
        raise ArgumentError,
              "inplace_elem_binary_group/3 entry #{idx} requires matching dtypes, got #{inspect(s.type)} vs #{inspect(r.type)}"
      end

      unless s.shape == r.shape or Nx.size(r) == 1 do
        raise ArgumentError,
              "inplace_elem_binary_group/3 entry #{idx} requires matching shapes or scalar operand, got #{inspect(s.shape)} vs #{inspect(r.shape)}"
      end
    end)

    out_templates = Enum.map(states, &Nx.to_template/1)

    output_template =
      case out_templates do
        [single] -> single
        many -> List.to_tuple(many)
      end

    in_place = Enum.map(0..(k - 1), fn i -> {i, i, :strict} end)

    fallback = build_elem_binary_fallback(k, op_list)

    invoke(
      :inplace_elem_binary_group,
      states ++ operands,
      output_template,
      %{ops: op_list},
      fallback: fallback,
      in_place: in_place
    )
  end

  defp build_elem_binary_fallback(k, op_list) do
    run = fn all_args ->
      {st_args, rhs_args} = Enum.split(all_args, k)

      results =
        Enum.zip([st_args, rhs_args, op_list])
        |> Enum.map(fn {s, r, op} ->
          r_aligned = if r.shape != s.shape and Nx.size(r) == 1, do: Nx.reshape(r, {}), else: r
          apply_binary_op(op, s, r_aligned)
        end)

      case results do
        [single] -> single
        many -> List.to_tuple(many)
      end
    end

    case 2 * k do
      2 ->
        fn a, b -> run.([a, b]) end

      4 ->
        fn a, b, c, d -> run.([a, b, c, d]) end

      6 ->
        fn a, b, c, d, e, f -> run.([a, b, c, d, e, f]) end

      8 ->
        fn a, b, c, d, e, f, g, h -> run.([a, b, c, d, e, f, g, h]) end

      n ->
        raise ArgumentError,
              "inplace_elem_binary_group/3 supports up to 4 state tensors, got #{div(n, 2)}"
    end
  end

  defp apply_binary_op(:add, a, b), do: Nx.add(a, b)
  defp apply_binary_op(:subtract, a, b), do: Nx.subtract(a, b)
  defp apply_binary_op(:multiply, a, b), do: Nx.multiply(a, b)
  defp apply_binary_op(:divide, a, b), do: Nx.divide(a, b)
  defp apply_binary_op(:max, a, b), do: Nx.max(a, b)
  defp apply_binary_op(:min, a, b), do: Nx.min(a, b)

  defp validate_static_term!(term, kind) do
    cond do
      is_atom(term) or is_integer(term) or is_float(term) or is_binary(term) ->
        :ok

      is_list(term) ->
        Enum.each(term, &validate_static_term!(&1, kind))

      is_tuple(term) ->
        term |> Tuple.to_list() |> Enum.each(&validate_static_term!(&1, kind))

      is_struct(term) ->
        raise ArgumentError,
              "builtin kernel #{inspect(kind)} attrs must contain only plain shape-independent values, got struct: #{inspect(term.__struct__)}"

      is_map(term) ->
        Enum.each(term, fn {k, v} ->
          validate_static_term!(k, kind)
          validate_static_term!(v, kind)
        end)

      true ->
        raise ArgumentError,
              "builtin kernel #{inspect(kind)} attrs must contain only plain shape-independent values, got: #{inspect(term)}"
    end
  end
end
