defmodule DarkFlameMaster.Dynamic.Schema do
  @moduledoc false

  alias DarkFlameMaster.{DynamicTemplate, QuantizedWeight, SymDim}

  @doc false
  def build_jit_template_args(runtime_args, dyn_map) do
    runtime_args
    |> Enum.with_index()
    |> Enum.map(fn {arg, idx} ->
      if non_container_arg?(arg) do
        arg
      else
        build_template_node(arg, idx, [], dyn_map)
      end
    end)
  end

  defp build_template_node(%Nx.Tensor{} = t, arg_idx, path, dyn_map) do
    reject_vectorized!(t)

    case Map.get(dyn_map, {arg_idx, path}) do
      nil ->
        Nx.to_template(t)

      axis_specs ->
        sym_shape = apply_dyn_axes!(t.shape, axis_specs, arg_idx, path)

        opts =
          if(Enum.any?(t.names, &(&1 != nil)), do: [names: t.names], else: []) ++
            if(t.donatable?, do: [donatable?: true], else: [])

        DynamicTemplate.new(sym_shape, t.type, opts)
    end
  end

  defp build_template_node(num, _arg_idx, _path, _dyn_map)
       when is_number(num) or is_struct(num, Complex) do
    num |> Nx.to_tensor() |> Nx.to_template()
  end

  defp build_template_node(tuple, arg_idx, path, dyn_map) when is_tuple(tuple) do
    tuple
    |> Tuple.to_list()
    |> Enum.with_index()
    |> Enum.map(fn {el, i} -> build_template_node(el, arg_idx, path ++ [i], dyn_map) end)
    |> List.to_tuple()
  end

  defp build_template_node(map, arg_idx, path, dyn_map) when is_map(map) and not is_struct(map) do
    Map.new(map, fn {k, v} -> {k, build_template_node(v, arg_idx, path ++ [k], dyn_map)} end)
  end

  defp build_template_node(%_mod{} = struct, arg_idx, path, dyn_map) do
    reject_lazy_only_container!(struct)

    case Nx.Container.impl_for(struct) do
      nil ->
        struct

      _impl ->
        {res, _} =
          Nx.Container.traverse(struct, 0, fn el, i ->
            {build_template_node(el, arg_idx, path ++ [i], dyn_map), i + 1}
          end)

        res
    end
  end

  defp build_template_node(other, _arg_idx, _path, _dyn_map), do: other

  @doc false
  def apply_dyn_axes!(shape, axis_specs, arg_idx, path) do
    rank = tuple_size(shape)

    Enum.reduce(axis_specs, shape, fn {raw_ax, sym_name}, acc ->
      ax = if raw_ax < 0, do: rank + raw_ax, else: raw_ax

      if ax < 0 or ax >= rank do
        raise ArgumentError,
              "invalid :dynamic axis #{raw_ax} for rank-#{rank} tensor at arg #{arg_idx} path #{inspect(path)}"
      end

      put_elem(acc, ax, sym_name)
    end)
  end

  ## Schema Analysis & Runtime Argument Extraction

  @doc false
  def analyze_template_args(template_args) do
    init = %{
      sym_names_rev: [],
      sym_index: %{},
      static_dims: MapSet.new(),
      param_specs_rev: [],
      next_param_idx: 0
    }

    state =
      Enum.reduce(template_args, init, fn arg, acc ->
        if non_container_arg?(arg) do
          acc
        else
          traverse_template_leaf(arg, acc, &record_leaf_spec/2)
        end
      end)

    sym_names = Enum.reverse(state.sym_names_rev)
    param_specs = Enum.reverse(state.param_specs_rev)

    param_sym_shapes =
      Map.new(param_specs, fn spec ->
        sym_shape =
          spec.axes
          |> Enum.map(fn
            name when is_atom(name) -> SymDim.sym(Map.fetch!(state.sym_index, name))
            d when is_integer(d) -> d
          end)
          |> List.to_tuple()

        {spec.param_idx, sym_shape}
      end)

    stripped_template_args = Enum.map(template_args, &strip_template_payloads/1)

    %{
      template_args: stripped_template_args,
      input_skeleton: Enum.map(stripped_template_args, &compile_arg_skeleton/1),
      sym_names: sym_names,
      sym_index: state.sym_index,
      static_dims: state.static_dims,
      param_specs: param_specs,
      param_count: length(param_specs),
      param_sym_shapes: param_sym_shapes
    }
  end

  defp compile_arg_skeleton(tmpl) do
    if non_container_arg?(tmpl) do
      {:static_arg, tmpl}
    else
      compile_container_skeleton(tmpl)
    end
  end

  defp compile_container_skeleton(%DynamicTemplate{} = dt), do: {:dyn_leaf, dt}
  defp compile_container_skeleton(%Nx.Tensor{} = t), do: {:tensor_leaf, t}

  defp compile_container_skeleton(t_tuple) when is_tuple(t_tuple) do
    child_skels = t_tuple |> Tuple.to_list() |> Enum.map(&compile_container_skeleton/1)
    {:tuple, tuple_size(t_tuple), child_skels, t_tuple}
  end

  defp compile_container_skeleton(t_map) when is_map(t_map) and not is_struct(t_map) do
    entries =
      t_map
      |> Map.keys()
      |> Enum.sort()
      |> Enum.map(fn k -> {k, compile_container_skeleton(Map.fetch!(t_map, k))} end)

    {:map, map_size(t_map), entries, t_map}
  end

  defp compile_container_skeleton(
         %QuantizedWeight{
           packed: p,
           scales: s,
           biases: nil,
           shape: sh,
           bits: bits,
           group_size: gs,
           mode: mode,
           type: type
         } = t_qw
       ) do
    t_skel = %{t_qw | packed: {:__dfm_leaf__, 0}, scales: {:__dfm_leaf__, 1}}

    {:quantized_weight_sym, sh, bits, gs, mode, type, compile_container_skeleton(p),
     compile_container_skeleton(s), t_skel, t_qw}
  end

  defp compile_container_skeleton(
         %QuantizedWeight{
           packed: p,
           scales: s,
           biases: b,
           shape: sh,
           bits: bits,
           group_size: gs,
           mode: mode,
           type: type
         } = t_qw
       ) do
    t_skel = %{
      t_qw
      | packed: {:__dfm_leaf__, 0},
        scales: {:__dfm_leaf__, 1},
        biases: {:__dfm_leaf__, 2}
    }

    {:quantized_weight_aff, sh, bits, gs, mode, type, compile_container_skeleton(p),
     compile_container_skeleton(s), compile_container_skeleton(b), t_skel, t_qw}
  end

  defp compile_container_skeleton(%mod{} = t_struct) do
    reject_lazy_only_container!(t_struct)

    case Nx.Container.impl_for(t_struct) do
      nil ->
        {:static_struct, mod, t_struct}

      _impl ->
        {t_skel, {_, t_leaves_rev}} =
          Nx.Container.traverse(t_struct, {0, []}, fn el, {i, list} ->
            {{:__dfm_leaf__, i}, {i + 1, [el | list]}}
          end)

        child_skels =
          t_leaves_rev
          |> Enum.reverse()
          |> Enum.map(&compile_container_skeleton/1)

        {:container_struct, mod, t_skel, child_skels, t_struct}
    end
  end

  defp compile_container_skeleton(tmpl) when is_atom(tmpl) or is_binary(tmpl),
    do: {:static_literal, tmpl}

  defp compile_container_skeleton(other), do: {:other, other}

  defp strip_template_payloads(%DynamicTemplate{} = dt), do: dt

  defp strip_template_payloads(%Nx.Tensor{} = t) do
    t |> reject_vectorized!() |> Nx.to_template()
  end

  defp strip_template_payloads(num) when is_number(num) or is_struct(num, Complex) do
    num |> Nx.to_tensor() |> Nx.to_template()
  end

  defp strip_template_payloads(arg) when is_list(arg) or is_function(arg), do: arg

  defp strip_template_payloads(tuple) when is_tuple(tuple) do
    if tuple_size(tuple) > 0 and is_function(elem(tuple, 0)) do
      tuple
    else
      tuple |> Tuple.to_list() |> Enum.map(&strip_template_payloads/1) |> List.to_tuple()
    end
  end

  defp strip_template_payloads(map) when is_map(map) and not is_struct(map) do
    Map.new(map, fn {k, v} -> {k, strip_template_payloads(v)} end)
  end

  defp strip_template_payloads(%_mod{} = struct) do
    reject_lazy_only_container!(struct)

    case Nx.Container.impl_for(struct) do
      nil ->
        struct

      _impl ->
        {stripped, :ok} =
          Nx.Container.traverse(struct, :ok, fn el, :ok ->
            {strip_template_payloads(el), :ok}
          end)

        stripped
    end
  end

  defp strip_template_payloads(other), do: other

  @doc false
  def reject_vectorized!(%Nx.Tensor{vectorized_axes: []} = t), do: t

  def reject_vectorized!(%Nx.Tensor{vectorized_axes: axes}) do
    raise ArgumentError,
          "DarkFlameMaster does not support vectorized tensors (got vectorized_axes: #{inspect(axes)}); " <>
            "call Nx.devectorize/1 first"
  end

  @doc false
  def reject_vectorized_in_vars!(vars) when is_list(vars) do
    Enum.each(vars, &reject_vectorized_node!/1)
  end

  defp reject_vectorized_node!(%Nx.Tensor{} = t), do: reject_vectorized!(t)

  defp reject_vectorized_node!(tuple) when is_tuple(tuple) do
    tuple |> Tuple.to_list() |> Enum.each(&reject_vectorized_node!/1)
  end

  defp reject_vectorized_node!(map) when is_map(map) and not is_struct(map) do
    Enum.each(map, fn {_k, v} -> reject_vectorized_node!(v) end)
  end

  defp reject_vectorized_node!(%_mod{} = struct) do
    case Nx.Container.impl_for(struct) do
      nil ->
        :ok

      _impl ->
        Nx.Container.reduce(struct, :ok, fn el, :ok ->
          reject_vectorized_node!(el)
          :ok
        end)
    end
  end

  defp reject_vectorized_node!(_other), do: :ok

  @doc false
  def reject_lazy_only_container!(%mod{} = struct) do
    if Nx.Container.impl_for(struct) == nil do
      case Nx.LazyContainer.impl_for(struct) do
        Nx.LazyContainer.Any ->
          :ok

        _custom_lazy_impl ->
          raise ArgumentError,
                "struct #{inspect(mod)} implements Nx.LazyContainer without Nx.Container; " <>
                  "materialize it before passing to DarkFlameMaster.compile/3 or DarkFlameMaster.jit/2"
      end
    end

    :ok
  end

  @doc false
  def validate_closure_arity!(arity) when is_integer(arity) and arity >= 0 and arity <= 254,
    do: :ok

  def validate_closure_arity!(arity) do
    raise ArgumentError,
          "DarkFlameMaster supports functions up to arity 254 (BEAM closure limit), got arity #{arity}"
  end

  @doc false
  def non_container_arg?(arg) do
    is_list(arg) or is_function(arg) or
      (is_tuple(arg) and tuple_size(arg) > 0 and is_function(elem(arg, 0)))
  end

  defp traverse_template_leaf(%DynamicTemplate{} = dt, acc, fun), do: fun.(dt, acc)
  defp traverse_template_leaf(%Nx.Tensor{} = t, acc, fun), do: fun.(t, acc)
  defp traverse_template_leaf(num, acc, fun) when is_number(num), do: fun.(num, acc)
  defp traverse_template_leaf(%Complex{} = c, acc, fun), do: fun.(c, acc)

  defp traverse_template_leaf(container, acc, fun) do
    if is_struct(container), do: reject_lazy_only_container!(container)

    case Nx.Container.impl_for(container) do
      nil ->
        acc

      _impl ->
        Nx.Container.reduce(container, acc, fn elem, a ->
          traverse_template_leaf(elem, a, fun)
        end)
    end
  end

  defp record_leaf_spec(
         %DynamicTemplate{shape: shape, type: type, names: names, donatable?: donatable?},
         st
       ) do
    axes = Tuple.to_list(shape)
    expected_names = names || List.duplicate(nil, tuple_size(shape))

    {sym_names_rev, sym_index, static_dims} =
      Enum.reduce(axes, {st.sym_names_rev, st.sym_index, st.static_dims}, fn
        name, {names_acc, idx_map, sdims} when is_atom(name) ->
          if Map.has_key?(idx_map, name) do
            {names_acc, idx_map, sdims}
          else
            idx = map_size(idx_map)
            {[name | names_acc], Map.put(idx_map, name, idx), sdims}
          end

        d, {names_acc, idx_map, sdims} when is_integer(d) ->
          {names_acc, idx_map, MapSet.put(sdims, d)}
      end)

    spec = %{
      param_idx: st.next_param_idx,
      axes: axes,
      rank: tuple_size(shape),
      static_shape: if(Enum.all?(axes, &is_integer/1), do: shape, else: nil),
      type: type,
      names: expected_names,
      donatable?: donatable?
    }

    %{
      st
      | sym_names_rev: sym_names_rev,
        sym_index: sym_index,
        static_dims: static_dims,
        param_specs_rev: [spec | st.param_specs_rev],
        next_param_idx: st.next_param_idx + 1
    }
  end

  defp record_leaf_spec(%Nx.Tensor{} = t, st) do
    reject_vectorized!(t)
    axes = Tuple.to_list(t.shape)
    static_dims = Enum.reduce(axes, st.static_dims, &MapSet.put(&2, &1))

    spec = %{
      param_idx: st.next_param_idx,
      axes: axes,
      rank: tuple_size(t.shape),
      static_shape: t.shape,
      type: t.type,
      names: t.names,
      donatable?: Map.get(t, :donatable?, false)
    }

    %{
      st
      | static_dims: static_dims,
        param_specs_rev: [spec | st.param_specs_rev],
        next_param_idx: st.next_param_idx + 1
    }
  end

  defp record_leaf_spec(num, st) when is_number(num) or is_struct(num, Complex) do
    record_leaf_spec(Nx.to_tensor(num), st)
  end

  @doc false
  def instantiate_template_args(template_args, bindings) do
    Enum.map(template_args, fn arg ->
      if non_container_arg?(arg), do: arg, else: instantiate_container(arg, bindings)
    end)
  end

  defp instantiate_container(%DynamicTemplate{} = dt, bindings),
    do: DynamicTemplate.instantiate(dt, bindings)

  defp instantiate_container(%Nx.Tensor{} = t, _bindings),
    do: t |> reject_vectorized!() |> Nx.to_template()

  defp instantiate_container(num, _bindings) when is_number(num) or is_struct(num, Complex),
    do: num |> Nx.to_tensor() |> Nx.to_template()

  defp instantiate_container(container, bindings) do
    if is_struct(container), do: reject_lazy_only_container!(container)

    case Nx.Container.impl_for(container) do
      nil ->
        container

      _impl ->
        {inst, :ok} =
          Nx.Container.traverse(container, :ok, fn elem, :ok ->
            {instantiate_container(elem, bindings), :ok}
          end)

        inst
    end
  end

  @doc false
  def extract_and_validate_runtime_args!(schema, runtime_args) do
    flat_tensors = flatten_runtime_args_skeleton(schema.input_skeleton, runtime_args)

    expected_count = schema.param_count

    if length(flat_tensors) != expected_count do
      raise ArgumentError,
            "argument container structure mismatch: expected #{expected_count} tensor leaf(s), " <>
              "got #{length(flat_tensors)}"
    end

    bindings = validate_and_bind_leaves(schema.param_specs, flat_tensors, %{})

    dims_tuple =
      case schema.sym_names do
        [] ->
          {}

        sym_names ->
          sym_names
          |> Enum.map(&Map.fetch!(bindings, &1))
          |> List.to_tuple()
      end

    {List.to_tuple(flat_tensors), dims_tuple}
  end

  defp validate_and_bind_leaves([], [], bindings), do: bindings

  defp validate_and_bind_leaves([spec | rest_specs], [%Nx.Tensor{} = t | rest_tensors], bindings) do
    reject_vectorized!(t)

    if t.type != spec.type do
      raise ArgumentError,
            "argument tensor type mismatch at leaf #{spec.param_idx}: " <>
              "expected #{inspect(spec.type)}, got #{inspect(t.type)}"
    end

    if t.names != spec.names do
      if tuple_size(t.shape) != Map.get(spec, :rank, length(spec.axes)) do
        raise ArgumentError,
              "argument tensor rank mismatch at leaf #{spec.param_idx}: " <>
                "expected rank #{Map.get(spec, :rank, length(spec.axes))}, got shape #{inspect(t.shape)}"
      end

      raise ArgumentError,
            "argument tensor names mismatch at leaf #{spec.param_idx}: " <>
              "expected #{inspect(spec.names)}, got #{inspect(t.names)}"
    end

    expected_donatable? = Map.get(spec, :donatable?, false)
    actual_donatable? = Map.get(t, :donatable?, false)

    if actual_donatable? != expected_donatable? do
      if tuple_size(t.shape) != Map.get(spec, :rank, length(spec.axes)) do
        raise ArgumentError,
              "argument tensor rank mismatch at leaf #{spec.param_idx}: " <>
                "expected rank #{Map.get(spec, :rank, length(spec.axes))}, got shape #{inspect(t.shape)}"
      end

      raise ArgumentError,
            "argument tensor donatable? mismatch at leaf #{spec.param_idx}: " <>
              "compiled with donatable?: #{expected_donatable?}, got #{actual_donatable?}"
    end

    next_bindings =
      case Map.get(spec, :static_shape) do
        static_shape when not is_nil(static_shape) and t.shape == static_shape ->
          bindings

        _ ->
          expected_rank = Map.get(spec, :rank, length(spec.axes))

          if tuple_size(t.shape) != expected_rank do
            raise ArgumentError,
                  "argument tensor rank mismatch at leaf #{spec.param_idx}: " <>
                    "expected rank #{expected_rank}, got shape #{inspect(t.shape)}"
          end

          bind_spec_axes(spec.axes, 0, t.shape, spec.param_idx, bindings)
      end

    validate_and_bind_leaves(rest_specs, rest_tensors, next_bindings)
  end

  defp bind_spec_axes([], _ax, _shape, _param_idx, bindings), do: bindings

  defp bind_spec_axes([name | rest], ax, shape, param_idx, bindings) when is_atom(name) do
    actual = elem(shape, ax)

    if actual < 1 do
      raise ArgumentError,
            "dynamic dimension #{inspect(name)} must be >= 1, got #{actual}"
    end

    next_bindings =
      case Map.fetch(bindings, name) do
        :error ->
          Map.put(bindings, name, actual)

        {:ok, ^actual} ->
          bindings

        {:ok, prev} ->
          raise ArgumentError,
                "shared dynamic dimension #{inspect(name)} mismatch: got #{prev} and #{actual}"
      end

    bind_spec_axes(rest, ax + 1, shape, param_idx, next_bindings)
  end

  defp bind_spec_axes([expected_dim | rest], ax, shape, param_idx, bindings) do
    actual = elem(shape, ax)

    if actual != expected_dim do
      raise ArgumentError,
            "static axis #{ax} mismatch at leaf #{param_idx}: " <>
              "expected #{expected_dim}, got #{actual} (shape #{inspect(shape)})"
    end

    bind_spec_axes(rest, ax + 1, shape, param_idx, bindings)
  end

  defp flatten_runtime_args_skeleton(skeleton, runtime_args) do
    flatten_skeleton_list(skeleton, runtime_args, []) |> Enum.reverse()
  end

  defp flatten_skeleton_list([], [], acc), do: acc
  defp flatten_skeleton_list([], _args, acc), do: acc
  defp flatten_skeleton_list(_skels, [], acc), do: acc

  defp flatten_skeleton_list([{:static_arg, tmpl} | s_rest], [arg | a_rest], acc) do
    if arg !== tmpl do
      raise ArgumentError,
            "static compile-time argument mismatch: compiled with #{inspect(tmpl)}, got #{inspect(arg)}"
    end

    flatten_skeleton_list(s_rest, a_rest, acc)
  end

  defp flatten_skeleton_list([sk | s_rest], [arg | a_rest], acc) do
    flatten_skeleton_list(s_rest, a_rest, extract_skeleton_leaves(sk, arg, acc))
  end

  defp extract_skeleton_leaves({:dyn_leaf, _}, %Nx.Tensor{} = t, acc), do: [t | acc]

  defp extract_skeleton_leaves({:dyn_leaf, _}, other, _acc) do
    raise ArgumentError,
          "expected %Nx.Tensor{} for dynamic template argument, got #{inspect(other)}"
  end

  defp extract_skeleton_leaves({:tensor_leaf, _}, %Nx.Tensor{} = t, acc), do: [t | acc]

  defp extract_skeleton_leaves({:tensor_leaf, _}, num, acc)
       when is_number(num) or is_struct(num, Complex) do
    [Nx.to_tensor(num) | acc]
  end

  defp extract_skeleton_leaves({:tuple, size, child_skels, _tmpl}, a_tuple, acc)
       when is_tuple(a_tuple) do
    if tuple_size(a_tuple) != size do
      raise ArgumentError,
            "tuple arity mismatch: expected #{size}, got #{tuple_size(a_tuple)}"
    end

    extract_tuple_skeleton(child_skels, a_tuple, 0, acc)
  end

  defp extract_skeleton_leaves({:map, size, entries, _tmpl}, a_map, acc)
       when is_map(a_map) and not is_struct(a_map) do
    if map_size(a_map) != size or not all_map_keys_present?(entries, a_map) do
      raise_map_keys_mismatch!(entries, a_map)
    end

    extract_map_skeleton(entries, a_map, acc)
  end

  defp extract_skeleton_leaves(
         {:quantized_weight_aff, sh, bits, gs, mode, type, p_sk, s_sk, b_sk, _t_skel, _tmpl},
         %QuantizedWeight{
           packed: ap,
           scales: as,
           biases: ab,
           shape: sh,
           bits: bits,
           group_size: gs,
           mode: mode,
           type: type
         },
         acc
       )
       when not is_nil(ab) do
    acc = extract_skeleton_leaves(p_sk, ap, acc)
    acc = extract_skeleton_leaves(s_sk, as, acc)
    extract_skeleton_leaves(b_sk, ab, acc)
  end

  defp extract_skeleton_leaves(
         {:quantized_weight_sym, sh, bits, gs, mode, type, p_sk, s_sk, _t_skel, _tmpl},
         %QuantizedWeight{
           packed: ap,
           scales: as,
           biases: nil,
           shape: sh,
           bits: bits,
           group_size: gs,
           mode: mode,
           type: type
         },
         acc
       ) do
    acc = extract_skeleton_leaves(p_sk, ap, acc)
    extract_skeleton_leaves(s_sk, as, acc)
  end

  defp extract_skeleton_leaves(
         {kind, _sh, _bits, _gs, _mode, _type, _p_sk, _s_sk, t_skel, _tmpl},
         %QuantizedWeight{} = a_qw,
         _acc
       )
       when kind == :quantized_weight_sym do
    raise_struct_metadata_mismatch!(QuantizedWeight, t_skel, a_qw)
  end

  defp extract_skeleton_leaves(
         {kind, _sh, _bits, _gs, _mode, _type, _p_sk, _s_sk, _b_sk, t_skel, _tmpl},
         %QuantizedWeight{} = a_qw,
         _acc
       )
       when kind == :quantized_weight_aff do
    raise_struct_metadata_mismatch!(QuantizedWeight, t_skel, a_qw)
  end

  defp extract_skeleton_leaves({:static_struct, mod, t_struct}, %mod{} = a_struct, acc) do
    if t_struct !== a_struct do
      raise ArgumentError,
            "static struct argument mismatch for #{inspect(mod)}: " <>
              "compiled with #{inspect(t_struct)}, got #{inspect(a_struct)}"
    end

    acc
  end

  defp extract_skeleton_leaves(
         {:container_struct, mod, t_skel, child_skels, _tmpl},
         %mod{} = a_struct,
         acc
       ) do
    {a_skel, {_, a_leaves_rev}} =
      Nx.Container.traverse(a_struct, {0, []}, fn el, {i, list} ->
        {{:__dfm_leaf__, i}, {i + 1, [el | list]}}
      end)

    if t_skel !== a_skel do
      raise ArgumentError,
            "struct container metadata mismatch for #{inspect(mod)}: " <>
              "compiled with #{inspect(t_skel)}, got #{inspect(a_skel)}"
    end

    extract_list_skeleton(child_skels, Enum.reverse(a_leaves_rev), acc)
  end

  defp extract_skeleton_leaves({:static_literal, tmpl}, arg, acc) do
    if arg !== tmpl do
      raise ArgumentError,
            "static compile-time argument mismatch: compiled with #{inspect(tmpl)}, got #{inspect(arg)}"
    end

    acc
  end

  defp extract_skeleton_leaves(skel, arg, _acc) do
    raise ArgumentError,
          "argument container mismatch: expected structure compatible with #{inspect(skeleton_template(skel))}, got #{inspect(arg)}"
  end

  defp extract_tuple_skeleton([], _a_tuple, _idx, acc), do: acc

  defp extract_tuple_skeleton([sk | rest], a_tuple, idx, acc) do
    extract_tuple_skeleton(
      rest,
      a_tuple,
      idx + 1,
      extract_skeleton_leaves(sk, elem(a_tuple, idx), acc)
    )
  end

  defp all_map_keys_present?([], _a_map), do: true

  defp all_map_keys_present?([{k, _sk} | rest], a_map) do
    if is_map_key(a_map, k) do
      all_map_keys_present?(rest, a_map)
    else
      false
    end
  end

  defp extract_map_skeleton([], _a_map, acc), do: acc

  defp extract_map_skeleton([{k, sk} | rest], a_map, acc) do
    extract_map_skeleton(rest, a_map, extract_skeleton_leaves(sk, Map.fetch!(a_map, k), acc))
  end

  defp extract_list_skeleton([], [], acc), do: acc

  defp extract_list_skeleton([sk | s_rest], [a | a_rest], acc) do
    extract_list_skeleton(s_rest, a_rest, extract_skeleton_leaves(sk, a, acc))
  end

  defp extract_list_skeleton(_skels, _args, acc), do: acc

  defp raise_map_keys_mismatch!(entries, a_map) do
    t_keys = Enum.map(entries, &elem(&1, 0))
    a_keys = a_map |> Map.keys() |> Enum.sort()

    raise ArgumentError,
          "map container keys mismatch: expected #{inspect(t_keys)}, got #{inspect(a_keys)}"
  end

  defp raise_struct_metadata_mismatch!(mod, t_skel, a_struct) do
    {a_skel, _} =
      Nx.Container.traverse(a_struct, {0, []}, fn el, {i, list} ->
        {{:__dfm_leaf__, i}, {i + 1, [el | list]}}
      end)

    raise ArgumentError,
          "struct container metadata mismatch for #{inspect(mod)}: " <>
            "compiled with #{inspect(t_skel)}, got #{inspect(a_skel)}"
  end

  defp skeleton_template({:tensor_leaf, t}), do: t
  defp skeleton_template({:tuple, _sz, _cs, t}), do: t
  defp skeleton_template({:map, _sz, _es, t}), do: t
  defp skeleton_template({:quantized_weight_sym, _, _, _, _, _, _, _, _, t}), do: t
  defp skeleton_template({:quantized_weight_aff, _, _, _, _, _, _, _, _, _, t}), do: t
  defp skeleton_template({:static_struct, _mod, t}), do: t
  defp skeleton_template({:container_struct, _mod, _sk, _cs, t}), do: t
  defp skeleton_template({:other, t}), do: t
end
