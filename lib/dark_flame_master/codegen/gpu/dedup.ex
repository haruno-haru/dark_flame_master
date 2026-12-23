defmodule DarkFlameMaster.Codegen.GPU.Dedup do
  @moduledoc false

  alias DarkFlameMaster.Types

  import DarkFlameMaster.Codegen.GPU.Common,
    only: [map_compiler_chunks: 2, strip_comptime_if_blocks: 1, strip_mojo_comments: 1]

  @doc false
  def deduplicate_gpu_kernels(kernel_defs, launch_stmts) do
    blocks =
      kernel_defs
      |> flatten_gpu_kernel_defs()
      |> Enum.flat_map(fn
        {:custom_def, raw} -> [{:custom_def, raw}]
        src -> split_top_level_gpu_defs(src)
      end)

    {kept_rev, _seen, rename_map} =
      Enum.reduce(blocks, {[], %{}, %{}}, fn
        {:custom_def, raw}, {kept, seen, renames} ->
          {[{:custom_def, raw} | kept], seen, renames}

        block, {kept, seen, renames} ->
          case canonicalize_gpu_kernel_def(block) do
            {:ok, kname, hash} ->
              case Map.fetch(seen, hash) do
                {:ok, canon_kname} ->
                  {kept, seen, Map.put(renames, kname, canon_kname)}

                :error ->
                  {[block | kept], Map.put(seen, hash, kname), renames}
              end

            :skip ->
              {[block | kept], seen, renames}
          end
      end)

    kept_defs = Enum.reverse(kept_rev)

    if map_size(rename_map) == 0 do
      {kept_defs, launch_stmts}
    else
      rewritten_launches =
        Enum.map(
          launch_stmts,
          &map_compiler_chunks(&1, fn s -> rewrite_gpu_kernel_names(s, rename_map) end)
        )

      {kept_defs, rewritten_launches}
    end
  end

  @doc false
  def flatten_gpu_kernel_defs(defs) when is_list(defs) do
    Enum.flat_map(defs, &flatten_gpu_kernel_defs/1)
  end

  def flatten_gpu_kernel_defs(""), do: []
  def flatten_gpu_kernel_defs({:custom_def, ""}), do: []
  def flatten_gpu_kernel_defs({:custom_def, raw}) when is_binary(raw), do: [{:custom_def, raw}]
  def flatten_gpu_kernel_defs(src) when is_binary(src), do: [src]

  defp split_top_level_gpu_defs(""), do: []

  defp split_top_level_gpu_defs(src) do
    src
    |> String.trim()
    |> case do
      "" ->
        []

      trimmed ->
        Regex.split(~r/\n\n(?=(?:def |struct |@|comptime ))/, trimmed)
        |> Enum.map(&String.trim/1)
        |> Enum.reject(&(&1 == ""))
    end
  end

  defp canonicalize_gpu_kernel_def(block) do
    case Regex.run(
           ~r/\Adef\s+((?:_gpu_stage_|_gpu_fa_sm_)[A-Za-z0-9_]+)\((.*?)\):\n(.*)\z/s,
           block
         ) do
      [_, kname, params_str, body_str] ->
        param_lines =
          params_str
          |> String.split("\n")
          |> Enum.map(&String.trim/1)
          |> Enum.reject(&(&1 == ""))

        parsed_params =
          Enum.reduce_while(param_lines, [], fn line, acc ->
            case Regex.run(~r/\A([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.+?)\s*,?\z/, line) do
              [_, pname, ptype] -> {:cont, [{pname, ptype} | acc]}
              _ -> {:halt, :error}
            end
          end)

        case parsed_params do
          :error ->
            :skip

          rev_params ->
            params = Enum.reverse(rev_params)
            stripped_body = strip_mojo_comments(body_str)

            kwarg_names =
              Regex.scan(~r/[(\[,]\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)/, stripped_body)
              |> MapSet.new(fn [_, k] -> k end)

            param_map =
              params
              |> Enum.with_index()
              |> Enum.reduce(%{}, fn {{pname, _ptype}, idx}, acc ->
                if pname == "_" or MapSet.member?(kwarg_names, pname),
                  do: acc,
                  else: Map.put(acc, pname, "_p#{idx}")
              end)

            canon_params =
              Enum.map_join(params, "\n", fn {pname, ptype} ->
                "    #{Map.get(param_map, pname, pname)}: #{ptype},"
              end)

            local_names =
              Regex.scan(
                ~r/\b(?:var|comptime|def|for)\s+(?!if\b|for\b)([A-Za-z_][A-Za-z0-9_]*)\b/,
                stripped_body
              )
              |> Enum.map(fn [_, lname] -> lname end)
              |> Enum.uniq()
              |> Enum.reject(
                &(&1 == "_" or Map.has_key?(param_map, &1) or MapSet.member?(kwarg_names, &1))
              )

            local_map =
              local_names
              |> Enum.with_index()
              |> Map.new(fn {lname, idx} -> {lname, "_l#{idx}"} end)

            rename_map = Map.merge(local_map, param_map)

            canon_body =
              Regex.replace(
                ~r/"(?:\\.|[^"\\])*"|(?<![A-Za-z0-9_.])([A-Za-z_][A-Za-z0-9_]*)(?![A-Za-z0-9_])/,
                stripped_body,
                fn
                  full, "" -> full
                  full, ident -> Map.get(rename_map, ident, full)
                end
              )

            hash = :crypto.hash(:sha256, canon_params <> "\n---\n" <> canon_body)
            {:ok, kname, hash}
        end

      _ ->
        :skip
    end
  end

  defp rewrite_gpu_kernel_names(stmt, rename_map) do
    Regex.replace(
      ~r/(?<![A-Za-z0-9_])((?:_gpu_stage_|_gpu_fa_sm_)[A-Za-z0-9_]+)(?![A-Za-z0-9_])/,
      stmt,
      fn full, name -> Map.get(rename_map, name, full) end
    )
  end

  @doc false
  def deduplicate_gpu_host_launches(launch_stmts, all_nodes) do
    analyzed =
      Enum.map(launch_stmts, fn stmt ->
        case analyze_gpu_host_launch(stmt, all_nodes) do
          {:ok, info} -> {:cand, stmt, info}
          :skip -> {:raw, stmt}
        end
      end)

    counts =
      Enum.reduce(analyzed, %{}, fn
        {:cand, _stmt, %{hash: h}}, acc -> Map.update(acc, h, 1, &(&1 + 1))
        _, acc -> acc
      end)

    {rewritten_stmts, {helpers_rev, _assigned}} =
      Enum.map_reduce(analyzed, {[], %{}}, fn
        {:raw, stmt}, acc ->
          {stmt, acc}

        {:cand, stmt, info}, {helpers, assigned} = acc ->
          if Map.get(counts, info.hash, 0) < 2 do
            {stmt, acc}
          else
            {fn_name, new_acc} =
              case Map.fetch(assigned, info.hash) do
                {:ok, existing} ->
                  {existing, acc}

                :error ->
                  idx = map_size(assigned)
                  name = "_gpu_dispatch_dedup_#{idx}"
                  helper = emit_gpu_dispatch_dedup_helper(name, info)
                  {name, {[helper | helpers], Map.put(assigned, info.hash, name)}}
              end

            call = "        #{fn_name}(#{Enum.join(info.call_args, ", ")})"
            {call, new_acc}
          end
      end)

    dispatch_defs =
      helpers_rev
      |> Enum.reverse()
      |> Enum.join("\n\n")

    {rewritten_stmts, dispatch_defs}
  end

  defp analyze_gpu_host_launch(stmt, _all_nodes) when is_list(stmt), do: :skip

  defp analyze_gpu_host_launch(stmt, all_nodes) do
    heavy? =
      String.contains?(stmt, "flash_attention(") or
        String.contains?(stmt, "mha_gpu_naive(") or
        String.contains?(stmt, "matmul[") or
        String.contains?(stmt, "matmul(") or
        String.contains?(stmt, "batched_matmul(") or
        String.contains?(stmt, "enqueue_apple_matmul_8x8[") or
        String.contains?(stmt, "vendor_blas.") or
        String.contains?(stmt, "vendor_matmul[")

    unsafe? =
      String.contains?(strip_comptime_if_blocks(stmt), "enqueue_function") or
        String.contains?(stmt, "DeviceBuffer") or
        String.contains?(stmt, "while ") or
        String.contains?(stmt, "if _gpred_") or
        String.contains?(stmt, "if _cpred_") or
        String.contains?(stmt, "_sc_on_dev_") or
        String.contains?(stmt, "_sptr") or
        Regex.match?(~r/\bvar\s+d_\d+\b/, stmt)

    if not heavy? or unsafe? do
      :skip
    else
      # Ensure every d_<id> is only used via d_<id>.unsafe_ptr()
      bare_d? = Regex.match?(~r/(?<![A-Za-z0-9_.])d_\d+\b(?!\.unsafe_ptr\(\))/, stmt)

      buf_ids =
        Regex.scan(~r/(?<![A-Za-z0-9_.])d_(\d+)\.unsafe_ptr\(\)/, stmt)
        |> Enum.map(fn [_, id_str] -> String.to_integer(id_str) end)
        |> Enum.uniq()

      if bare_d? or buf_ids == [] or not Enum.all?(buf_ids, &Map.has_key?(all_nodes, &1)) do
        :skip
      else
        dim_ids =
          Regex.scan(~r/(?<![A-Za-z0-9_.])_dim_(\d+)(?![A-Za-z0-9_])/, stmt)
          |> Enum.map(fn [_, id_str] -> String.to_integer(id_str) end)
          |> Enum.uniq()

        warmed_ids =
          Regex.scan(~r/\bst\[\]\._fa_warmed_(\d+)\b/, stmt)
          |> Enum.map(fn [_, id_str] -> String.to_integer(id_str) end)
          |> Enum.uniq()

        uses_st? = length(warmed_ids) == 1
        first_warmed = List.first(warmed_ids)

        stmt_without_warmed =
          if uses_st?,
            do: String.replace(stmt, "st[]._fa_warmed_#{first_warmed}", "_fa_w"),
            else: stmt

        if length(warmed_ids) > 1 or
             Regex.match?(~r/(?<![A-Za-z0-9_.])st\b/, stmt_without_warmed) do
          :skip
        else
          # Dedent 4 spaces (8 -> 4)
          lines = String.split(stmt, "\n")

          if Enum.all?(lines, fn l -> l == "" or String.starts_with?(l, "        ") end) do
            dedented =
              Enum.map_join(lines, "\n", fn
                "" -> ""
                <<"    ", rest::binary>> -> rest
              end)
              |> then(fn s ->
                if uses_st?,
                  do: String.replace(s, "st[]._fa_warmed_#{first_warmed}", "_fa_w"),
                  else: s
              end)
              |> strip_mojo_comments()

            buf_ren =
              buf_ids
              |> Enum.with_index()
              |> Map.new(fn {id, idx} -> {id, "_p#{idx}"} end)

            dim_ren =
              dim_ids
              |> Enum.with_index()
              |> Map.new(fn {id, idx} -> {"_dim_#{id}", "_d#{idx}"} end)

            kwarg_names =
              Regex.scan(~r/[(\[,]\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)/, dedented)
              |> MapSet.new(fn [_, k] -> k end)

            local_names =
              Regex.scan(
                ~r/\b(?:var|comptime|for)\s+(?!if\b|for\b)([A-Za-z_][A-Za-z0-9_]*)\b/,
                dedented
              )
              |> Enum.map(fn [_, lname] -> lname end)
              |> Enum.uniq()
              |> Enum.reject(&(&1 in ["_", "_fa_w"] or MapSet.member?(kwarg_names, &1)))

            local_ren =
              local_names
              |> Enum.with_index()
              |> Map.new(fn {lname, idx} -> {lname, "_l#{idx}"} end)

            body_bufs =
              Regex.replace(
                ~r/(?<![A-Za-z0-9_.])d_(\d+)\.unsafe_ptr\(\)/,
                dedented,
                fn _full, id_str -> Map.fetch!(buf_ren, String.to_integer(id_str)) end
              )

            id_ren = Map.merge(local_ren, dim_ren)

            body_canon =
              Regex.replace(
                ~r/"(?:\\.|[^"\\])*"|(?<![A-Za-z0-9_.])([A-Za-z_][A-Za-z0-9_]*)(?![A-Za-z0-9_])/,
                body_bufs,
                fn
                  full, "" -> full
                  full, ident -> Map.get(id_ren, ident, full)
                end
              )

            params =
              ["    ctx: Pointer[DeviceContext[], MutAnyOrigin],"] ++
                if(uses_st?, do: ["    mut _fa_w: Atomic[Int32],"], else: []) ++
                Enum.with_index(buf_ids, fn id, idx ->
                  sc = Types.buffer_scalar(Map.fetch!(all_nodes, id).type)
                  "    _p#{idx}: Pointer[#{sc}, MutAnyOrigin],"
                end) ++
                Enum.with_index(dim_ids, fn _id, idx ->
                  "    _d#{idx}: Int64,"
                end)

            call_args =
              ["ctx"] ++
                if(uses_st?, do: ["st[]._fa_warmed_#{first_warmed}"], else: []) ++
                Enum.map(buf_ids, &"d_#{&1}.unsafe_ptr()") ++
                Enum.map(dim_ids, &"_dim_#{&1}")

            sig = Enum.join(params, "\n") <> "\n---\n" <> body_canon

            {:ok,
             %{
               hash: :crypto.hash(:sha256, sig),
               params: params,
               call_args: call_args,
               body: body_canon
             }}
          else
            :skip
          end
        end
      end
    end
  end

  defp emit_gpu_dispatch_dedup_helper(name, info) do
    """
    @no_inline
    def #{name}(
    #{Enum.join(info.params, "\n")}
    ) raises:
    #{info.body}
    """
    |> String.trim_trailing()
  end

  @doc false
  def extract_launch_kernels(launches_blob, kernels_code) do
    defined_names =
      Regex.scan(~r/^def\s+([A-Za-z_][A-Za-z0-9_]*)\s*[\[(]/m, kernels_code)
      |> MapSet.new(fn [_, name] -> name end)

    unconditional_blob = strip_comptime_if_blocks(launches_blob)

    all_kernels =
      Regex.scan(
        ~r/enqueue_function\[([A-Za-z_][A-Za-z0-9_]*(?:\[[^\]]+\])?)\]\(/,
        unconditional_blob
      )
      |> Enum.map(fn [_, expr] -> expr end)
      |> Enum.uniq()
      |> Enum.filter(fn expr ->
        base = expr |> String.split("[", parts: 2) |> hd()
        MapSet.member?(defined_names, base)
      end)

    {cached, hip_custom} =
      Enum.split_with(all_kernels, fn expr ->
        base = expr |> String.split("[", parts: 2) |> hd()

        String.starts_with?(base, "_gpu_stage_") or
          String.starts_with?(base, "_gpu_fa_sm_") or
          String.starts_with?(base, "_dfm_gpu_") or
          String.starts_with?(base, "_dfm_apple_")
      end)

    {cached, hip_custom}
  end
end
