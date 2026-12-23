defmodule DarkFlameMaster.Codegen.CPU.Dedup do
  @moduledoc false

  alias DarkFlameMaster.Types
  import DarkFlameMaster.Codegen.CPU.Emit, only: [indent_block: 2]

  @doc false
  def cpu_dedup_eligible_stage?({tag, _st})
      when tag in [
             :view_alias,
             :cond,
             :while,
             :custom_kernel,
             :flash_attention,
             :cumulative_scan
           ],
      do: false

  def cpu_dedup_eligible_stage?(_), do: true

  @doc false
  def analyze_cpu_stage_dedup(raw, all_nodes) do
    stripped =
      raw
      |> String.replace(~r/^\s*#.*$/m, "")
      |> String.split("\n")
      |> Enum.reject(&(String.trim(&1) == ""))
      |> Enum.join("\n")

    line_count = if stripped == "", do: 0, else: length(String.split(stripped, "\n"))

    unsafe_ref? =
      Regex.match?(
        ~r/(?<![A-Za-z0-9_.])(?:inputs|outputs|dims_ptr|num_dims|cpu_ctx_addr|out_\d+|_tmp_buf_\d+|_dfm_ws_buf(?:_[A-Za-z0-9_]+)?|_dfm_ws_bytes(?:_[A-Za-z0-9_]+)?|_dfm_arena(?:_\d+)?)(?![A-Za-z0-9_])/,
        stripped
      ) or Regex.match?(~r/^    var\s+b_\d+\b/m, stripped)

    if line_count < 4 or unsafe_ref? do
      :skip
    else
      buf_ids =
        Regex.scan(~r/(?<![A-Za-z0-9_.])b_(\d+)(?![A-Za-z0-9_])/, stripped)
        |> Enum.map(fn [_, id_str] -> String.to_integer(id_str) end)
        |> Enum.uniq()

      if Enum.all?(buf_ids, &Map.has_key?(all_nodes, &1)) do
        dim_ids =
          Regex.scan(~r/(?<![A-Za-z0-9_.])_dim_(\d+)(?![A-Za-z0-9_])/, stripped)
          |> Enum.map(fn [_, id_str] -> String.to_integer(id_str) end)
          |> Enum.uniq()

        uses_par? =
          String.contains?(stripped, "_dfm_nw") or
            String.contains?(stripped, "_dfm_par_fn") or
            String.contains?(stripped, "_dfm_par_ctx")

        uses_ctx? = String.contains?(stripped, "_cpu_ctx")
        returns_err? = Regex.match?(~r/^\s+return\s+(?:-1|c_int\(-1\))\s*$/m, stripped)

        raises? =
          Regex.match?(~r/(?<![A-Za-z0-9_.])(?:matmul|batched_matmul)[\[(]|\braise\b/, stripped)

        buf_map_ren =
          buf_ids
          |> Enum.with_index()
          |> Map.new(fn {id, idx} -> {"b_#{id}", "_p#{idx}"} end)

        dim_map_ren =
          dim_ids
          |> Enum.with_index()
          |> Map.new(fn {id, idx} -> {"_dim_#{id}", "_d#{idx}"} end)

        ext_map = Map.merge(buf_map_ren, dim_map_ren)

        kwarg_names =
          Regex.scan(~r/[(\[,]\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)/, stripped)
          |> MapSet.new(fn [_, k] -> k end)

        decl_locals =
          Regex.scan(
            ~r/\b(?:var|comptime|def|for)\s+(?!if\b|for\b)([A-Za-z_][A-Za-z0-9_]*)\b/,
            stripped
          )
          |> Enum.map(fn [_, lname] -> lname end)

        reserved =
          MapSet.new(["_", "_dfm_nw", "_dfm_par_fn", "_dfm_par_ctx", "_cpu_ctx", "width"])

        local_names =
          decl_locals
          |> Enum.uniq()
          |> Enum.reject(fn name ->
            Map.has_key?(ext_map, name) or
              MapSet.member?(kwarg_names, name) or
              MapSet.member?(reserved, name)
          end)

        local_map =
          local_names
          |> Enum.with_index()
          |> Map.new(fn {lname, idx} -> {lname, "_l#{idx}"} end)

        outer_map = Map.merge(local_map, ext_map)

        {canon_lines, _scopes} =
          stripped
          |> String.split("\n")
          |> Enum.map_reduce([], fn line, scopes ->
            indent = byte_size(line) - byte_size(String.trim_leading(line))
            scopes = Enum.drop_while(scopes, fn {def_ind, _pmap} -> indent <= def_ind end)

            scopes =
              case Regex.run(
                     ~r/^\s*def\s+[A-Za-z_][A-Za-z0-9_]*(?:\[[^\]]*\])?\(([^)]*)\)/,
                     line
                   ) do
                [_, pstr] ->
                  pmap =
                    Regex.scan(
                      ~r/(?:^|,)\s*(?:mut\s+|read\s+|var\s+|deinit\s+|out\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*:/,
                      pstr
                    )
                    |> Enum.map(fn [_, pname] -> pname end)
                    |> Enum.uniq()
                    |> Enum.reject(fn name ->
                      Map.has_key?(ext_map, name) or
                        MapSet.member?(kwarg_names, name) or
                        MapSet.member?(reserved, name)
                    end)
                    |> Enum.with_index()
                    |> Map.new(fn {pname, pidx} -> {pname, "_np#{pidx}"} end)

                  if map_size(pmap) > 0, do: [{indent, pmap} | scopes], else: scopes

                _ ->
                  scopes
              end

            line_map =
              scopes
              |> Enum.reverse()
              |> Enum.reduce(outer_map, fn {_ind, pmap}, acc -> Map.merge(acc, pmap) end)

            replaced =
              Regex.replace(
                ~r/"(?:\\.|[^"\\])*"|(?<![A-Za-z0-9_.])([A-Za-z_][A-Za-z0-9_]*)(?![A-Za-z0-9_])/,
                line,
                fn
                  full, "" -> full
                  full, ident -> Map.get(line_map, ident, full)
                end
              )

            {replaced, scopes}
          end)

        canon_body = Enum.join(canon_lines, "\n")

        buf_params =
          buf_ids
          |> Enum.with_index()
          |> Enum.map(fn {id, idx} ->
            sc = Types.mojo_scalar(Map.fetch!(all_nodes, id).type)
            "    _p#{idx}: Pointer[#{sc}, MutAnyOrigin],"
          end)

        dim_params =
          dim_ids
          |> Enum.with_index()
          |> Enum.map(fn {_id, idx} -> "    _d#{idx}: Int64," end)

        par_params =
          if uses_par? do
            [
              "    _dfm_nw: Int,",
              "    _dfm_par_fn: Int,",
              "    _dfm_par_ctx: Int,"
            ]
          else
            []
          end

        ctx_params =
          if uses_ctx?, do: ["    _cpu_ctx: Pointer[_DfmCpuCtx, MutAnyOrigin],"], else: []

        params = buf_params ++ dim_params ++ par_params ++ ctx_params

        call_args =
          Enum.map(buf_ids, &"b_#{&1}") ++
            Enum.map(dim_ids, &"_dim_#{&1}") ++
            if(uses_par?, do: ["_dfm_nw", "_dfm_par_fn", "_dfm_par_ctx"], else: []) ++
            if(uses_ctx?, do: ["_cpu_ctx"], else: [])

        sig =
          Enum.join(params, "\n") <>
            "\n--err:#{returns_err?}--raises:#{raises?}--\n" <> canon_body

        {:ok,
         %{
           hash: :crypto.hash(:sha256, sig),
           params: params,
           call_args: call_args,
           canon_body: canon_body,
           returns_err?: returns_err?,
           raises?: raises?
         }}
      else
        :skip
      end
    end
  end

  @doc false
  def deduplicate_cpu_stage_trees(stage_trees, _all_nodes) do
    counts = count_cpu_dedup_hashes(stage_trees, %{})

    {rendered_list, {helpers_rev, _assigned}} =
      Enum.map_reduce(stage_trees, {[], %{}}, fn tree, acc ->
        render_cpu_dedup_node(tree, counts, acc)
      end)

    dedup_defs =
      helpers_rev
      |> Enum.reverse()
      |> Enum.join("\n\n")

    {rendered_list, dedup_defs}
  end

  defp count_cpu_dedup_hashes(nodes, acc) when is_list(nodes) do
    Enum.reduce(nodes, acc, &count_cpu_dedup_hashes/2)
  end

  defp count_cpu_dedup_hashes({:cand, _raw, %{hash: h}}, acc) do
    Map.update(acc, h, 1, &(&1 + 1))
  end

  defp count_cpu_dedup_hashes({:indent, _pad, sub}, acc) do
    count_cpu_dedup_hashes(sub, acc)
  end

  defp count_cpu_dedup_hashes({:join, _sep, subs}, acc) do
    count_cpu_dedup_hashes(subs, acc)
  end

  defp count_cpu_dedup_hashes(_, acc), do: acc

  defp render_cpu_dedup_node({:raw, text}, _counts, acc), do: {text, acc}

  defp render_cpu_dedup_node({:indent, pad, sub}, counts, acc) do
    {rendered, acc} = render_cpu_dedup_node(sub, counts, acc)
    {indent_block(rendered, pad), acc}
  end

  defp render_cpu_dedup_node({:join, sep, subs}, counts, acc) do
    {parts, acc} =
      Enum.map_reduce(subs, acc, fn sub, a -> render_cpu_dedup_node(sub, counts, a) end)

    joined =
      parts
      |> Enum.reject(&(&1 == ""))
      |> Enum.join(sep)

    {joined, acc}
  end

  defp render_cpu_dedup_node({:cand, raw, info}, counts, {helpers, assigned} = acc) do
    if Map.get(counts, info.hash, 0) < 2 do
      {raw, acc}
    else
      {fn_name, new_acc} =
        case Map.fetch(assigned, info.hash) do
          {:ok, existing} ->
            {existing, acc}

          :error ->
            idx = map_size(assigned)
            name = "_cpu_stage_dedup_#{idx}"
            helper = emit_cpu_dedup_helper(name, info)
            {name, {[helper | helpers], Map.put(assigned, info.hash, name)}}
        end

      call = "#{fn_name}(#{Enum.join(info.call_args, ", ")})"

      stmt =
        if info.returns_err? do
          "    if #{call} != 0:\n        return -1"
        else
          "    #{call}"
        end

      {stmt, new_acc}
    end
  end

  defp emit_cpu_dedup_helper(name, info) do
    raises_str = if info.raises?, do: " raises", else: ""
    ret_str = if info.returns_err?, do: " -> c_int", else: ""
    tail = if info.returns_err?, do: "\n    return 0", else: ""

    """
    @__allow_legacy_any_origin_fields
    @no_inline
    def #{name}(
    #{Enum.join(info.params, "\n")}
    )#{raises_str}#{ret_str}:
    #{info.canon_body}#{tail}
    """
    |> String.trim_trailing()
  end
end
