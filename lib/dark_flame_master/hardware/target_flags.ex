defmodule DarkFlameMaster.Hardware.TargetFlags do
  @moduledoc false

  @doc false
  @spec extract_effective_target_flag_values_strict(term(), String.t()) ::
          {:ok, [String.t()]} | {:error, String.t()}
  def extract_effective_target_flag_values_strict(eff, flag)
      when is_binary(eff) and is_binary(flag) do
    flag_names = target_flag_aliases(flag)
    flag_eqs = Enum.map(flag_names, &(&1 <> "="))
    features_flag? = flag == "--target-features"

    eff
    |> String.split("\n", trim: true)
    |> Enum.reduce_while({:ok, []}, fn line, {:ok, acc} ->
      with {:ok, tokens} <- tokenize_effective_target_line(line),
           :ok <- validate_effective_target_line_start(line, tokens),
           {:ok, next_acc} <-
             do_extract_effective_line_flag_values_strict(
               tokens,
               flag,
               flag_names,
               flag_eqs,
               features_flag?,
               acc
             ) do
        {:cont, {:ok, next_acc}}
      else
        {:error, _} = err -> {:halt, err}
      end
    end)
    |> case do
      {:ok, vals} -> {:ok, Enum.reverse(vals)}
      {:error, _} = err -> err
    end
  end

  def extract_effective_target_flag_values_strict(_, _), do: {:ok, []}

  defp target_flag_aliases("--target-" <> rest = flag), do: [flag, "-target-" <> rest]
  defp target_flag_aliases(flag), do: [flag]

  defp validate_effective_target_line_start(_line, []), do: :ok

  defp validate_effective_target_line_start(line, [first | _]) do
    trimmed = String.trim(line)

    if trimmed == "Effective target configuration:" or raw_long_flag_token?(first) do
      :ok
    else
      {:error, "malformed non-flag line #{inspect(trimmed)} in effective_target"}
    end
  end

  @doc false
  @spec valid_feature_list_string?(term()) :: boolean()
  def valid_feature_list_string?(val) when is_binary(val) do
    cond do
      not String.valid?(val) ->
        false

      # Reject non-tab C0 controls, DEL, and C1 controls (\t is allowed only as
      # comma-continuation whitespace before a + enable token).
      Regex.match?(~r/[\x00-\x08\x0a-\x1f\x7f\x{80}-\x{9f}]/u, val) ->
        false

      val == "" or val != String.trim(val) ->
        false

      true ->
        val
        |> String.split(",")
        |> Enum.all?(fn part ->
          tok = String.trim_leading(part)

          part == String.trim_trailing(part) and
            not (String.starts_with?(tok, "-") and part != tok) and
            valid_feature_token?(tok)
        end)
    end
  end

  def valid_feature_list_string?(_), do: false

  defp valid_feature_token?(<<sign, name::binary>>) when sign in [?+, ?-] do
    cond do
      sign == ?- and String.starts_with?(name, "target-") ->
        false

      String.starts_with?(name, "experimental-") ->
        rest = binary_part(name, 13, byte_size(name) - 13)
        Regex.match?(~r/\A[a-z0-9][a-z0-9._-]*\z/, rest)

      true ->
        Regex.match?(~r/\A[a-z0-9][a-z0-9._-]*\z/, name)
    end
  end

  defp valid_feature_token?(_), do: false

  @doc false
  @spec valid_target_scalar_value?(term()) :: boolean()
  def valid_target_scalar_value?(val) when is_binary(val) do
    Regex.match?(~r/\A[A-Za-z0-9][A-Za-z0-9._-]*\z/, val)
  end

  def valid_target_scalar_value?(_), do: false

  @doc false
  def extract_flag_value(line, flag) when is_binary(line) and is_binary(flag) do
    flag_names = target_flag_aliases(flag)
    flag_eqs = Enum.map(flag_names, &(&1 <> "="))
    features_flag? = flag == "--target-features"

    case tokenize_effective_target_line(line) do
      {:ok, tokens} ->
        do_extract_flag_tokens(tokens, flag_names, flag_eqs, features_flag?, [])

      {:error, _} ->
        []
    end
  end

  defp tokenize_effective_target_line(line) when is_binary(line) do
    do_tokenize_effective_line(line, [])
  end

  defp do_tokenize_effective_line(<<ch, rest::binary>>, acc) when ch in [?\s, ?\t, ?\r] do
    do_tokenize_effective_line(rest, acc)
  end

  defp do_tokenize_effective_line(<<>>, acc), do: {:ok, Enum.reverse(acc)}

  defp do_tokenize_effective_line(<<quote_ch, rest::binary>>, acc)
       when quote_ch in [?", ?'] do
    with {:ok, inner, after_quote} <- take_quoted_token(rest, quote_ch, <<>>),
         :ok <- require_token_boundary(after_quote) do
      trimmed_inner = String.trim_leading(inner)

      if String.starts_with?(trimmed_inner, "--") or
           String.starts_with?(trimmed_inner, "-target-") do
        {:error, "malformed quoted flag token #{inspect(inner)} in effective_target"}
      else
        do_tokenize_effective_line(after_quote, [{:quoted, inner} | acc])
      end
    end
  end

  defp do_tokenize_effective_line(bin, acc) do
    {word, rest} = take_unquoted_segment(bin, <<>>)

    case rest do
      <<quote_ch, after_open::binary>> when quote_ch in [?", ?'] ->
        if String.ends_with?(word, "=") do
          with {:ok, inner, after_quote} <- take_quoted_token(after_open, quote_ch, <<>>),
               :ok <- require_token_boundary(after_quote) do
            do_tokenize_effective_line(after_quote, [{:eq_quoted, word, inner} | acc])
          end
        else
          {:error, "malformed quoted token in effective_target"}
        end

      _ ->
        if trailing_padded_disable_at_eol?(word, rest) do
          {:ok, Enum.reverse([{:raw, word <> String.trim_trailing(rest, "\r")} | acc])}
        else
          do_tokenize_effective_line(rest, [{:raw, word} | acc])
        end
    end
  end

  defp trailing_padded_disable_at_eol?(word, rest) do
    trimmed_rest = String.trim_trailing(rest, "\r")

    feature_part =
      cond do
        String.starts_with?(word, "--target-features=") ->
          binary_part(word, 18, byte_size(word) - 18)

        String.starts_with?(word, "-target-features=") ->
          binary_part(word, 17, byte_size(word) - 17)

        String.starts_with?(word, "+") or
            (String.starts_with?(word, "-") and not String.starts_with?(word, "--") and
               not String.starts_with?(word, "-target-")) ->
          word

        true ->
          nil
      end

    trimmed_rest != "" and Regex.match?(~r/\A[ \t]+\z/, trimmed_rest) and
      is_binary(feature_part) and feature_part != "" and
      feature_part |> String.split(",") |> List.last() |> String.starts_with?("-")
  end

  defp take_quoted_token(<<>>, _quote_ch, _acc),
    do: {:error, "unclosed quote in effective_target"}

  defp take_quoted_token(<<quote_ch, rest::binary>>, quote_ch, acc),
    do: {:ok, acc, rest}

  defp take_quoted_token(<<ch, rest::binary>>, quote_ch, acc),
    do: take_quoted_token(rest, quote_ch, <<acc::binary, ch>>)

  defp require_token_boundary(<<>>), do: :ok
  defp require_token_boundary(<<ch, _::binary>>) when ch in [?\s, ?\t, ?\r], do: :ok
  defp require_token_boundary(_), do: {:error, "malformed quoted token in effective_target"}

  defp take_unquoted_segment(<<>>, acc), do: {acc, <<>>}

  defp take_unquoted_segment(<<ch, _::binary>> = rest, acc)
       when ch in [?\s, ?\t, ?\r, ?", ?'] do
    {acc, rest}
  end

  defp take_unquoted_segment(<<ch, rest::binary>>, acc) do
    take_unquoted_segment(rest, <<acc::binary, ch>>)
  end

  defp do_extract_effective_line_flag_values_strict(
         [],
         _flag,
         _flag_names,
         _flag_eqs,
         _features?,
         acc
       ),
       do: {:ok, acc}

  defp do_extract_effective_line_flag_values_strict(
         [{:raw, item} | rest],
         flag,
         flag_names,
         flag_eqs,
         features?,
         acc
       ) do
    cond do
      item in flag_names ->
        case rest do
          [] ->
            {:error, "dangling #{flag} flag without value in effective_target"}

          [{:raw, "="}] ->
            {:error, "dangling #{flag} flag without value in effective_target"}

          [{:raw, "="}, val_tok | tail] ->
            with {:ok, val, next_rest} <-
                   consume_flag_value_strict(val_tok, tail, flag, features?) do
              do_extract_effective_line_flag_values_strict(
                next_rest,
                flag,
                flag_names,
                flag_eqs,
                features?,
                [val | acc]
              )
            end

          [{:eq_quoted, "=", val} | tail] ->
            with {:ok, parsed, next_rest} <-
                   consume_flag_value_strict({:quoted, val}, tail, flag, features?) do
              do_extract_effective_line_flag_values_strict(
                next_rest,
                flag,
                flag_names,
                flag_eqs,
                features?,
                [parsed | acc]
              )
            end

          [val_tok | tail] ->
            eff_tok =
              case val_tok do
                {:raw, "=" <> rhs} when rhs != "" -> {:raw, rhs}
                other -> other
              end

            with {:ok, val, next_rest} <-
                   consume_flag_value_strict(eff_tok, tail, flag, features?) do
              do_extract_effective_line_flag_values_strict(
                next_rest,
                flag,
                flag_names,
                flag_eqs,
                features?,
                [val | acc]
              )
            end
        end

      item in flag_eqs ->
        case rest do
          [] ->
            {:error, "empty or malformed #{flag} value in effective_target (#{inspect(item)})"}

          [val_tok | tail] ->
            if raw_long_flag_token?(val_tok) do
              {:error, "empty or malformed #{flag} value in effective_target (#{inspect(item)})"}
            else
              with {:ok, val, next_rest} <-
                     consume_flag_value_strict(val_tok, tail, flag, features?) do
                do_extract_effective_line_flag_values_strict(
                  next_rest,
                  flag,
                  flag_names,
                  flag_eqs,
                  features?,
                  [val | acc]
                )
              end
            end
        end

      matched_eq = Enum.find(flag_eqs, &String.starts_with?(item, &1)) ->
        val =
          binary_part(item, byte_size(matched_eq), byte_size(item) - byte_size(matched_eq))

        with {:ok, parsed, next_rest} <-
               consume_flag_value_strict({:raw, val}, rest, flag, features?) do
          do_extract_effective_line_flag_values_strict(
            next_rest,
            flag,
            flag_names,
            flag_eqs,
            features?,
            [parsed | acc]
          )
        end

      escaped_target_flag_prefix?(item) ->
        {:error, "malformed escaped flag token #{inspect(item)} in effective_target"}

      true ->
        do_extract_effective_line_flag_values_strict(
          rest,
          flag,
          flag_names,
          flag_eqs,
          features?,
          acc
        )
    end
  end

  defp do_extract_effective_line_flag_values_strict(
         [{:eq_quoted, prefix, val} = tok | rest],
         flag,
         flag_names,
         flag_eqs,
         features?,
         acc
       ) do
    cond do
      prefix in flag_eqs ->
        with {:ok, parsed, next_rest} <-
               consume_flag_value_strict({:quoted, val}, rest, flag, features?) do
          do_extract_effective_line_flag_values_strict(
            next_rest,
            flag,
            flag_names,
            flag_eqs,
            features?,
            [parsed | acc]
          )
        end

      Enum.any?(flag_eqs, &String.starts_with?(prefix, &1)) ->
        {:error,
         "empty or malformed #{flag} value in effective_target (#{inspect(token_text(tok))})"}

      escaped_target_flag_prefix?(prefix) ->
        {:error, "malformed escaped flag token #{inspect(token_text(tok))} in effective_target"}

      true ->
        do_extract_effective_line_flag_values_strict(
          rest,
          flag,
          flag_names,
          flag_eqs,
          features?,
          acc
        )
    end
  end

  defp do_extract_effective_line_flag_values_strict(
         [_other | rest],
         flag,
         flag_names,
         flag_eqs,
         features?,
         acc
       ) do
    do_extract_effective_line_flag_values_strict(
      rest,
      flag,
      flag_names,
      flag_eqs,
      features?,
      acc
    )
  end

  defp escaped_target_flag_prefix?(str) when is_binary(str) do
    if String.contains?(str, "\\") do
      stripped = String.replace(str, "\\", "")
      String.starts_with?(stripped, "--target-") or String.starts_with?(stripped, "-target-")
    else
      false
    end
  end

  defp consume_flag_value_strict({:raw, "--" <> _}, _rest, flag, _features?) do
    {:error, "dangling #{flag} flag without value in effective_target"}
  end

  defp consume_flag_value_strict({:raw, "-target-" <> _}, _rest, flag, _features?) do
    {:error, "dangling #{flag} flag without value in effective_target"}
  end

  defp consume_flag_value_strict({:eq_quoted, "--" <> _, _}, _rest, flag, _features?) do
    {:error, "dangling #{flag} flag without value in effective_target"}
  end

  defp consume_flag_value_strict({:eq_quoted, "-target-" <> _, _}, _rest, flag, _features?) do
    {:error, "dangling #{flag} flag without value in effective_target"}
  end

  defp consume_flag_value_strict({:eq_quoted, _, _} = tok, _rest, flag, _features?) do
    {:error, "empty or malformed #{flag} value #{inspect(token_text(tok))} in effective_target"}
  end

  defp consume_flag_value_strict({tag, raw_val}, rest, flag, false)
       when tag in [:raw, :quoted] do
    cond do
      not valid_target_scalar_value?(raw_val) ->
        {:error, "empty or malformed #{flag} value #{inspect(raw_val)} in effective_target"}

      rest != [] and not raw_long_flag_token?(hd(rest)) ->
        {:error,
         "malformed trailing token #{inspect(token_text(hd(rest)))} after #{flag} in effective_target"}

      true ->
        {:ok, raw_val, rest}
    end
  end

  defp consume_flag_value_strict({tag, raw_val}, rest, flag, true)
       when tag in [:raw, :quoted] do
    if String.trim(raw_val) == "" do
      {:error, "empty or malformed #{flag} value #{inspect(raw_val)} in effective_target"}
    else
      {joined, next_rest} = consume_comma_continuations(raw_val, rest)

      cond do
        next_rest != [] and not raw_long_flag_token?(hd(next_rest)) ->
          {:error,
           "malformed trailing token #{inspect(token_text(hd(next_rest)))} after #{flag} in effective_target"}

        not valid_feature_list_string?(joined) ->
          {:error, "empty or malformed #{flag} value #{inspect(joined)} in effective_target"}

        true ->
          {:ok, joined, next_rest}
      end
    end
  end

  defp do_extract_flag_tokens([], _flag_names, _flag_eqs, _features?, acc),
    do: Enum.reverse(acc)

  defp do_extract_flag_tokens([{:raw, item} | rest], flag_names, flag_eqs, features?, acc) do
    cond do
      item in flag_names ->
        case rest do
          [] ->
            Enum.reverse(acc)

          [{:raw, "="}] ->
            Enum.reverse(acc)

          [{:raw, "="}, val_tok | tail] ->
            case consume_flag_value_lenient(val_tok, tail, features?) do
              {:ok, val, next_rest} ->
                do_extract_flag_tokens(next_rest, flag_names, flag_eqs, features?, [val | acc])

              :skip ->
                do_extract_flag_tokens([val_tok | tail], flag_names, flag_eqs, features?, acc)
            end

          [{:eq_quoted, "=", val} | tail] ->
            case consume_flag_value_lenient({:quoted, val}, tail, features?) do
              {:ok, parsed, next_rest} ->
                do_extract_flag_tokens(next_rest, flag_names, flag_eqs, features?, [parsed | acc])

              :skip ->
                do_extract_flag_tokens(tail, flag_names, flag_eqs, features?, acc)
            end

          [val_tok | tail] ->
            eff_tok =
              case val_tok do
                {:raw, "=" <> rhs} when rhs != "" -> {:raw, rhs}
                other -> other
              end

            case consume_flag_value_lenient(eff_tok, tail, features?) do
              {:ok, val, next_rest} ->
                do_extract_flag_tokens(next_rest, flag_names, flag_eqs, features?, [val | acc])

              :skip ->
                do_extract_flag_tokens([val_tok | tail], flag_names, flag_eqs, features?, acc)
            end
        end

      item in flag_eqs ->
        case rest do
          [] ->
            Enum.reverse(acc)

          [val_tok | tail] ->
            case consume_flag_value_lenient(val_tok, tail, features?) do
              {:ok, val, next_rest} ->
                do_extract_flag_tokens(next_rest, flag_names, flag_eqs, features?, [val | acc])

              :skip ->
                do_extract_flag_tokens([val_tok | tail], flag_names, flag_eqs, features?, acc)
            end
        end

      matched_eq = Enum.find(flag_eqs, &String.starts_with?(item, &1)) ->
        val =
          binary_part(item, byte_size(matched_eq), byte_size(item) - byte_size(matched_eq))

        case consume_flag_value_lenient({:raw, val}, rest, features?) do
          {:ok, parsed, next_rest} ->
            do_extract_flag_tokens(next_rest, flag_names, flag_eqs, features?, [parsed | acc])

          :skip ->
            do_extract_flag_tokens(rest, flag_names, flag_eqs, features?, acc)
        end

      true ->
        do_extract_flag_tokens(rest, flag_names, flag_eqs, features?, acc)
    end
  end

  defp do_extract_flag_tokens(
         [{:eq_quoted, prefix, val} | rest],
         flag_names,
         flag_eqs,
         features?,
         acc
       ) do
    if prefix in flag_eqs do
      case consume_flag_value_lenient({:quoted, val}, rest, features?) do
        {:ok, parsed, next_rest} ->
          do_extract_flag_tokens(next_rest, flag_names, flag_eqs, features?, [parsed | acc])

        :skip ->
          do_extract_flag_tokens(rest, flag_names, flag_eqs, features?, acc)
      end
    else
      do_extract_flag_tokens(rest, flag_names, flag_eqs, features?, acc)
    end
  end

  defp do_extract_flag_tokens([_other | rest], flag_names, flag_eqs, features?, acc) do
    do_extract_flag_tokens(rest, flag_names, flag_eqs, features?, acc)
  end

  defp consume_flag_value_lenient({:raw, "--" <> _}, _rest, _features?), do: :skip
  defp consume_flag_value_lenient({:raw, "-target-" <> _}, _rest, _features?), do: :skip
  defp consume_flag_value_lenient({:eq_quoted, _, _}, _rest, _features?), do: :skip

  defp consume_flag_value_lenient({tag, raw_val}, rest, false) when tag in [:raw, :quoted] do
    if raw_val != "" and not String.starts_with?(raw_val, "--") and
         not String.starts_with?(raw_val, "-target-") do
      {:ok, raw_val, rest}
    else
      :skip
    end
  end

  defp consume_flag_value_lenient({tag, raw_val}, rest, true) when tag in [:raw, :quoted] do
    if String.trim(raw_val) != "" and not String.starts_with?(raw_val, "--") and
         not String.starts_with?(raw_val, "-target-") do
      {joined, next_rest} = consume_comma_continuations(raw_val, rest)
      {:ok, joined, next_rest}
    else
      :skip
    end
  end

  defp consume_comma_continuations(acc, []), do: {acc, []}

  defp consume_comma_continuations(acc, [next_tok | tail] = rest) do
    if raw_long_flag_token?(next_tok) do
      {acc, rest}
    else
      case next_tok do
        {tag, next_str} when tag in [:raw, :quoted] ->
          cond do
            String.starts_with?(String.trim_leading(next_str), ",") ->
              # Preserve the separating space before ',' so padded tokens like
              # "+zba,-zba ,+i" never collapse into an active "-zba" disable.
              consume_comma_continuations(acc <> " " <> next_str, tail)

            String.ends_with?(String.trim_trailing(acc), ",") ->
              if String.starts_with?(String.trim_leading(next_str), "-") do
                consume_comma_continuations(acc <> " " <> next_str, tail)
              else
                consume_comma_continuations(acc <> next_str, tail)
              end

            true ->
              {acc, rest}
          end

        _ ->
          {acc, rest}
      end
    end
  end

  defp raw_long_flag_token?({:raw, "--" <> _}), do: true
  defp raw_long_flag_token?({:raw, "-target-" <> _}), do: true
  defp raw_long_flag_token?({:eq_quoted, "--" <> _, _}), do: true
  defp raw_long_flag_token?({:eq_quoted, "-target-" <> _, _}), do: true
  defp raw_long_flag_token?(_), do: false

  defp token_text({:raw, s}), do: s
  defp token_text({:quoted, s}), do: s
  defp token_text({:eq_quoted, prefix, s}), do: prefix <> s
end
