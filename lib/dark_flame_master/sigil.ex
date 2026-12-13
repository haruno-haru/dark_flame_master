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
    * `g` or `cg` (`~MOJO\"\"\"...\"\"\"g`) - same native build-host compile-time check with the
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

  @doc """
  Captures a raw Mojo source block and its originating Elixir file and line number into a
  `%DarkFlameMaster.Mojo{}` struct, optionally running a native compile-time syntax and type
  check when modified with `c` (standalone/CPU) or `g` / `cg` (inline GPU kernel).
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

  defp parse_modifiers!([]), do: nil
  defp parse_modifiers!(~c"c"), do: :standalone
  defp parse_modifiers!(~c"g"), do: :gpu_kernel
  defp parse_modifiers!(~c"cg"), do: :gpu_kernel
  defp parse_modifiers!(~c"gc"), do: :gpu_kernel

  defp parse_modifiers!(modifiers) do
    raise ArgumentError,
          "invalid ~MOJO modifier(s): #{inspect(List.to_string(modifiers))}; " <>
            "expected none, 'c' (standalone check), or 'g' / 'cg' (GPU kernel check)"
  end

  defp extract_error_line(reason, file, fallback_line) do
    pattern = ~r/#{Regex.escape(file)}:(\d+)\s+\(mojo:/

    case Regex.run(pattern, reason) do
      [_, line_str] -> String.to_integer(line_str)
      _ -> fallback_line
    end
  end
end
