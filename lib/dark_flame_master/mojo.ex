defmodule DarkFlameMaster.Mojo do
  @moduledoc """
  Represents a raw Mojo source block along with its originating Elixir source file and line.

  Created by the `~MOJO` sigil in `DarkFlameMaster.Sigil` and accepted by
  `DarkFlameMaster.compile_mojo/2` and `DarkFlameMaster.CustomKernel.mojo_kernel/2` so Mojo
  compiler diagnostics map back to the originating Elixir `file:line`.
  """

  @enforce_keys [:code]
  defstruct [:code, :file, :line]

  @type t :: %__MODULE__{
          code: String.t(),
          file: String.t() | nil,
          line: pos_integer() | nil
        }

  @type mapping :: {t(), pos_integer()}

  @doc """
  Extracts raw Mojo source code from a binary or `%DarkFlameMaster.Mojo{}` struct.
  """
  @spec to_code(String.t() | t()) :: String.t()
  def to_code(%__MODULE__{code: code}) when is_binary(code), do: code
  def to_code(code) when is_binary(code), do: code

  @doc """
  Locates each `%DarkFlameMaster.Mojo{}` origin snippet inside `generated_source` and returns
  `{mojo, start_line}` mappings (1-based line numbers in `generated_source`).

  Handles verbatim direct compilation, renamed custom kernel `def` headers, and indented
  `:gpu_launch` blocks. Existing `{mojo, start_line}` tuples are preserved as-is.
  """
  @spec locate_mappings(String.t(), [t() | mapping()]) :: [mapping()]
  def locate_mappings(generated_source, origins)
      when is_binary(generated_source) and is_list(origins) do
    gen_lines = split_lines(generated_source)
    gen_raw = List.to_tuple(gen_lines)
    gen_unmangled = gen_lines |> Enum.map(&unmangle_custom_symbol/1) |> List.to_tuple()

    gen_trimmed =
      gen_lines
      |> Enum.map(&(&1 |> unmangle_custom_symbol() |> String.trim()))
      |> List.to_tuple()

    total = tuple_size(gen_raw)

    {mappings_rev, _claimed} =
      Enum.reduce(origins, {[], MapSet.new()}, fn
        {%__MODULE__{file: file, line: line} = mojo, start_line}, {acc, claimed}
        when is_binary(file) and is_integer(line) and is_integer(start_line) and start_line >= 1 ->
          count = snippet_line_count(mojo.code, generated_source)
          {[{mojo, start_line} | acc], claim_range(claimed, start_line, count)}

        %__MODULE__{code: code, file: file, line: line} = mojo, {acc, claimed}
        when is_binary(code) and is_binary(file) and is_integer(line) ->
          if generated_source == code do
            count = snippet_line_count(code, generated_source)
            {[{mojo, 1} | acc], claim_range(claimed, 1, count)}
          else
            case locate_embedded(mojo, gen_raw, gen_unmangled, gen_trimmed, total, claimed) do
              {adjusted_mojo, start_line, count} ->
                {[{adjusted_mojo, start_line} | acc], claim_range(claimed, start_line, count)}

              nil ->
                {acc, claimed}
            end
          end

        _, acc ->
          acc
      end)

    Enum.reverse(mappings_rev)
  end

  @doc """
  Rewrites Mojo compiler diagnostic locations matching `src_path:<mojo_line>:` (with optional
  column) to include the originating Elixir `file:line` whenever `<mojo_line>` falls within a
  mapped `%DarkFlameMaster.Mojo{}` range.
  """
  @spec map_error_lines(String.t(), String.t(), String.t(), [mapping() | t()]) :: String.t()
  def map_error_lines(error_msg, generated_source, src_path, mappings)
      when is_binary(error_msg) and is_binary(generated_source) and is_binary(src_path) and
             is_list(mappings) do
    resolved = resolve_mappings(generated_source, mappings)

    if resolved == [] or src_path == "" do
      error_msg
    else
      ranges =
        Enum.flat_map(resolved, fn
          {%__MODULE__{code: code, file: file, line: line}, start_line}
          when is_binary(code) and is_binary(file) and is_integer(line) and
                 is_integer(start_line) and start_line >= 1 ->
            count = snippet_line_count(code, generated_source)

            if count > 0 do
              [{start_line, start_line + count - 1, file, line}]
            else
              []
            end

          _ ->
            []
        end)

      if ranges == [] do
        error_msg
      else
        escaped_paths =
          src_path
          |> path_candidates()
          |> Enum.map_join("|", &Regex.escape/1)

        pattern = ~r/(?:#{escaped_paths}):(\d+)(?::(\d+))?:/

        Regex.replace(pattern, error_msg, fn full_match, line_str, col_str ->
          mojo_line = String.to_integer(line_str)

          case find_range(ranges, mojo_line) do
            {start_line, _end_line, file, elixir_start} ->
              elixir_line = elixir_start + (mojo_line - start_line)

              mojo_loc =
                if col_str == "", do: "mojo:#{mojo_line}", else: "mojo:#{mojo_line}:#{col_str}"

              "#{file}:#{elixir_line} (#{mojo_loc}):"

            nil ->
              full_match
          end
        end)
      end
    end
  end

  defp resolve_mappings(generated_source, mappings) do
    if Enum.any?(mappings, &match?(%__MODULE__{}, &1)) do
      locate_mappings(generated_source, mappings)
    else
      mappings
    end
  end

  defp locate_embedded(
         %__MODULE__{code: code, line: line} = mojo,
         gen_raw,
         gen_unmangled,
         gen_trimmed,
         total,
         claimed
       ) do
    trimmed = String.trim(code)

    if trimmed == "" do
      nil
    else
      leading_newlines = count_leading_newlines(code)
      adjusted = %{mojo | code: trimmed, line: line + leading_newlines}
      target_lines = split_lines(trimmed)
      count = length(target_lines)

      start_line =
        find_line_sequence(gen_raw, total, target_lines, count, claimed) ||
          find_line_sequence(gen_unmangled, total, target_lines, count, claimed) ||
          find_line_sequence(
            gen_trimmed,
            total,
            Enum.map(target_lines, &String.trim/1),
            count,
            claimed
          )

      if start_line do
        {adjusted, start_line, count}
      else
        nil
      end
    end
  end

  defp find_line_sequence(_haystack, total, _needle, count, _claimed)
       when count <= 0 or count > total do
    nil
  end

  defp find_line_sequence(haystack, total, needle, count, claimed) do
    Enum.find_value(0..(total - count), fn idx ->
      start_line = idx + 1

      if not range_claimed?(claimed, start_line, count) and
           lines_match?(haystack, idx, needle) do
        start_line
      else
        nil
      end
    end)
  end

  defp lines_match?(_haystack, _idx, []), do: true

  defp lines_match?(haystack, idx, [line | rest]) do
    if elem(haystack, idx) == line do
      lines_match?(haystack, idx + 1, rest)
    else
      false
    end
  end

  defp range_claimed?(_claimed, _start_line, count) when count <= 0, do: false

  defp range_claimed?(claimed, start_line, count) do
    Enum.any?(start_line..(start_line + count - 1), &MapSet.member?(claimed, &1))
  end

  defp claim_range(claimed, _start_line, count) when count <= 0, do: claimed

  defp claim_range(claimed, start_line, count) do
    Enum.reduce(start_line..(start_line + count - 1), claimed, &MapSet.put(&2, &1))
  end

  defp snippet_line_count("", _generated_source), do: 0

  defp snippet_line_count(code, generated_source) when code == generated_source do
    length(split_lines(code))
  end

  defp snippet_line_count(code, _generated_source) do
    code
    |> String.trim_trailing("\n")
    |> String.trim_trailing("\r")
    |> case do
      "" -> 0
      trimmed -> length(split_lines(trimmed))
    end
  end

  defp split_lines(str) do
    str
    |> String.split("\n")
    |> Enum.map(&String.trim_trailing(&1, "\r"))
  end

  defp count_leading_newlines(code) do
    case Regex.run(~r/\A\s*/, code) do
      [ws] -> length(String.split(ws, "\n")) - 1
      _ -> 0
    end
  end

  defp unmangle_custom_symbol(line) do
    Regex.replace(~r/_dfm_custom_(?:cpu|gpu)_\d+_/, line, "")
  end

  defp path_candidates(src_path) do
    expanded = Path.expand(src_path)

    darwin_alias =
      cond do
        String.starts_with?(expanded, "/private/tmp/") or
            String.starts_with?(expanded, "/private/var/") ->
          String.replace_prefix(expanded, "/private", "")

        String.starts_with?(expanded, "/tmp/") or String.starts_with?(expanded, "/var/") ->
          "/private" <> expanded

        true ->
          nil
      end

    [src_path, expanded, darwin_alias]
    |> Enum.reject(&is_nil/1)
    |> Enum.uniq()
  end

  defp find_range(ranges, mojo_line) do
    Enum.find(ranges, fn {start_line, end_line, _file, _elixir_start} ->
      mojo_line >= start_line and mojo_line <= end_line
    end)
  end
end

defimpl String.Chars, for: DarkFlameMaster.Mojo do
  def to_string(%DarkFlameMaster.Mojo{code: code}), do: code
end
