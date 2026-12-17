defmodule DarkFlameMaster.Sigil do
  @moduledoc """
  Provides the `~MOJO` uppercase raw sigil for embedding Mojo source code in Elixir modules.

  Because `~MOJO` is an uppercase sigil, Elixir disables string interpolation and escape
  processing so Mojo comments (`# ...`), `\#{...}` sequences, and backslashes are preserved
  verbatim. At compile time it expands to a `%DarkFlameMaster.Mojo{}` struct carrying the
  originating Elixir file and starting line number for compiler error remapping.

  ## Optional Compile-Time Check Modifiers

    * no modifier (`~MOJO\"\"\"...\"\"\"`) - pure raw source with zero compile-time overhead
    * `c` (`~MOJO\"\"\"...\"\"\"c`) - runs a fast native build-host syntax and static type check
      via `mojo build -O0 --emit llvm` (no linker or GPU hardware required, SHA-256 cached)
      for standalone/CPU Mojo blocks
    * `g` (`~MOJO\"\"\"...\"\"\"g`) - same native build-host compile-time check with the
      standard inline `mojo_kernel/2` GPU prelude imports (`block_idx`, `block_dim`,
      `thread_idx`, `barrier`, `AddressSpace`, `stack_allocation`) prepended automatically

  ## Configuration

      config :dark_flame_master,
        mojo_sigils: [
          check: [:cpu, :gpu],       # true | :all | [:cpu] | [:gpu] | false | []
          on_error: :raise,          # :raise | :warn
          on_missing_mojo: :raise,   # :raise | :warn | :ignore
          prelude: [],               # ["from std.math import exp"] or [cpu: [...], gpu: [...]]
          cache: true                # SHA-256 stamp cache
        ]

  `DFM_CHECK_MOJO` (`0`, `cpu`, `gpu`, `all`) overrides `:check`.
  """

  alias DarkFlameMaster.{Mojo, Toolchain}

  @mojo_sigils_keys [:check, :on_error, :on_missing_mojo, :prelude, :cache]

  @doc """
  Captures a raw Mojo source block and its originating Elixir file and line number into a
  `%DarkFlameMaster.Mojo{}` struct, optionally running a native compile-time syntax and type
  check when modified with `c` (standalone/CPU) or `g` (inline GPU kernel).
  """
  defmacro sigil_MOJO({:<<>>, meta, [code]}, modifiers) when is_binary(code) do
    expand_mojo(code, meta, modifiers, __CALLER__, [])
  end

  @doc false
  def expand_mojo(code, meta, modifiers, caller, opts \\ []) when is_binary(code) do
    check_mode = parse_modifiers!(modifiers)

    heredoc? =
      Keyword.has_key?(meta, :indentation) or
        Keyword.get(meta, :delimiter) in ["\"\"\"", "'''"]

    start_line = if heredoc?, do: caller.line + 1, else: caller.line

    mojo = %Mojo{
      code: code,
      file: caller.file,
      line: start_line
    }

    if check_mode != nil do
      case Toolchain.check_source(mojo, check_mode, opts) do
        :ok ->
          :ok

        {:warn, reason} ->
          err_line = extract_error_line(reason, mojo.file, start_line)

          IO.warn(
            "Mojo compile-time check warning:\n#{reason}",
            Macro.Env.stacktrace(%{caller | line: err_line})
          )

        {:error, reason} ->
          err_line = extract_error_line(reason, mojo.file, start_line)

          raise CompileError,
            file: mojo.file,
            line: err_line,
            description: "Mojo compile-time check failed:\n#{reason}"
      end
    end

    Macro.escape(mojo)
  end

  @doc false
  @spec config(keyword()) :: %{
          check: [:cpu | :gpu],
          on_error: :raise | :warn,
          on_missing_mojo: :raise | :warn | :ignore,
          prelude: %{cpu: [String.t()], gpu: [String.t()]},
          cache: boolean()
        }
  def config(opts \\ []) do
    app_cfg = Application.get_env(:dark_flame_master, :mojo_sigils, [])
    opt_cfg = Keyword.get(opts, :mojo_sigils, [])

    unless Keyword.keyword?(app_cfg) do
      raise ArgumentError,
            "invalid :dark_flame_master, :mojo_sigils config #{inspect(app_cfg)}; expected a keyword list"
    end

    unless Keyword.keyword?(opt_cfg) do
      raise ArgumentError,
            "invalid :mojo_sigils option #{inspect(opt_cfg)}; expected a keyword list"
    end

    merged = Keyword.merge(app_cfg, opt_cfg)

    case Keyword.keys(merged) -- @mojo_sigils_keys do
      [] ->
        :ok

      unknown ->
        raise ArgumentError,
              "unknown :mojo_sigils option(s): #{inspect(Enum.uniq(unknown))}; " <>
                "supported keys are #{inspect(@mojo_sigils_keys)}"
    end

    check_opt =
      case env_check_override(opts) do
        :unset -> Keyword.get(merged, :check, [:cpu, :gpu])
        override -> override
      end

    %{
      check: normalize_check_targets(check_opt),
      on_error: normalize_on_error(Keyword.get(merged, :on_error, :raise)),
      on_missing_mojo: normalize_on_missing_mojo(Keyword.get(merged, :on_missing_mojo, :raise)),
      prelude: normalize_prelude(Keyword.get(merged, :prelude, [])),
      cache: normalize_cache(Keyword.get(merged, :cache, true))
    }
  end

  defp parse_modifiers!([]), do: nil
  defp parse_modifiers!(~c"c"), do: :standalone
  defp parse_modifiers!(~c"g"), do: :gpu_kernel

  defp parse_modifiers!(modifiers) do
    raise ArgumentError,
          "invalid ~MOJO modifier(s): #{inspect(List.to_string(modifiers))}; " <>
            "expected none, 'c' (standalone/CPU check), or 'g' (GPU kernel check)"
  end

  defp extract_error_line(reason, file, fallback_line) do
    pattern = ~r/#{Regex.escape(file)}:(\d+)\s+\(mojo:/

    case Regex.run(pattern, reason) do
      [_, line_str] -> String.to_integer(line_str)
      _ -> fallback_line
    end
  end

  defp env_check_override(opts) do
    raw =
      case Keyword.fetch(opts, :env_check) do
        {:ok, val} -> val
        :error -> System.get_env("DFM_CHECK_MOJO")
      end

    parse_check_env(raw)
  end

  defp parse_check_env(nil), do: :unset
  defp parse_check_env(""), do: :unset

  defp parse_check_env(val) when is_binary(val) do
    case String.downcase(String.trim(val)) do
      v when v in ["0", "false", "no", "none"] ->
        []

      v when v in ["1", "true", "yes", "all"] ->
        [:cpu, :gpu]

      other ->
        other
        |> String.split(",", trim: true)
        |> Enum.map(&String.trim/1)
        |> Enum.map(fn
          "cpu" -> :cpu
          "gpu" -> :gpu
          bad -> raise ArgumentError, "invalid DFM_CHECK_MOJO target: #{inspect(bad)}"
        end)
        |> Enum.uniq()
    end
  end

  defp normalize_check_targets(val) when val in [true, :all], do: [:cpu, :gpu]
  defp normalize_check_targets(val) when val in [false, nil, []], do: []
  defp normalize_check_targets(:cpu), do: [:cpu]
  defp normalize_check_targets(:gpu), do: [:gpu]

  defp normalize_check_targets(list) when is_list(list) do
    Enum.each(list, fn
      t when t in [:cpu, :gpu] ->
        :ok

      other ->
        raise ArgumentError,
              "invalid :mojo_sigils :check target #{inspect(other)}; expected :cpu or :gpu"
    end)

    Enum.uniq(list)
  end

  defp normalize_check_targets(other) do
    raise ArgumentError,
          "invalid :mojo_sigils :check value #{inspect(other)}; expected true, false, :all, or a list of :cpu/:gpu"
  end

  defp normalize_on_error(v) when v in [:raise, :warn], do: v

  defp normalize_on_error(other) do
    raise ArgumentError,
          "invalid :mojo_sigils :on_error value #{inspect(other)}; expected :raise or :warn"
  end

  defp normalize_on_missing_mojo(v) when v in [:raise, :warn, :ignore], do: v

  defp normalize_on_missing_mojo(other) do
    raise ArgumentError,
          "invalid :mojo_sigils :on_missing_mojo value #{inspect(other)}; expected :raise, :warn, or :ignore"
  end

  defp normalize_cache(v) when is_boolean(v), do: v

  defp normalize_cache(other) do
    raise ArgumentError,
          "invalid :mojo_sigils :cache value #{inspect(other)}; expected a boolean"
  end

  defp normalize_prelude([]), do: %{cpu: [], gpu: []}

  defp normalize_prelude(str) when is_binary(str) do
    lines = normalize_prelude_lines(str)
    %{cpu: lines, gpu: lines}
  end

  defp normalize_prelude(list) when is_list(list) do
    if Keyword.keyword?(list) do
      case Keyword.keys(list) -- [:cpu, :gpu] do
        [] ->
          %{
            cpu: list |> Keyword.get(:cpu, []) |> normalize_prelude_lines(),
            gpu: list |> Keyword.get(:gpu, []) |> normalize_prelude_lines()
          }

        unknown ->
          raise ArgumentError,
                "invalid :mojo_sigils :prelude key(s) #{inspect(Enum.uniq(unknown))}; expected :cpu and/or :gpu"
      end
    else
      lines = normalize_prelude_lines(list)
      %{cpu: lines, gpu: lines}
    end
  end

  defp normalize_prelude(other) do
    raise ArgumentError,
          "invalid :mojo_sigils :prelude value #{inspect(other)}; expected a string, list of strings, or [cpu: [...], gpu: [...]]"
  end

  defp normalize_prelude_lines(str) when is_binary(str), do: [String.trim_trailing(str)]

  defp normalize_prelude_lines(list) when is_list(list) do
    Enum.map(list, fn
      s when is_binary(s) -> String.trim_trailing(s)
      other -> raise ArgumentError, "invalid :mojo_sigils :prelude entry: #{inspect(other)}"
    end)
  end

  defp normalize_prelude_lines(other) do
    raise ArgumentError, "invalid :mojo_sigils :prelude entry: #{inspect(other)}"
  end
end
