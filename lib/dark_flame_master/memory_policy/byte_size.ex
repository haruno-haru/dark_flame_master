defmodule DarkFlameMaster.MemoryPolicy.ByteSize do
  @moduledoc false

  @mib 1_048_576
  @gib 1_073_741_824
  @int64_max 0x7FFF_FFFF_FFFF_FFFF

  @unit_mult %{
    b: 1,
    kb: 1_000,
    kib: 1_024,
    mb: 1_000_000,
    mib: 1_048_576,
    gb: 1_000_000_000,
    gib: 1_073_741_824,
    tb: 1_000_000_000_000,
    tib: 1_099_511_627_776
  }

  @str_mult Map.new(@unit_mult, fn {k, v} -> {Atom.to_string(k), v} end) |> Map.put("", 1)

  @spec parse(term(), keyword()) ::
          {:ok, non_neg_integer() | :auto | :unlimited} | {:error, String.t()}
  def parse(value, opts \\ []) when is_list(opts) do
    z? = Keyword.get(opts, :allow_zero, false)
    a? = Keyword.get(opts, :allow_auto, true)
    u? = Keyword.get(opts, :allow_unlimited, true)

    case value do
      :auto -> if a?, do: {:ok, :auto}, else: {:error, ":auto is not allowed here"}
      :unlimited -> if u?, do: {:ok, :unlimited}, else: {:error, ":unlimited is not allowed here"}
      n when is_integer(n) -> check_bytes(n, z?)
      {u, n} when is_atom(u) and is_number(n) -> scale_unit(@unit_mult, u, n, z?)
      s when is_binary(s) -> parse_str(String.trim(s), z?, a?, u?)
      other -> {:error, "invalid byte size #{inspect(other)}"}
    end
  end

  @spec parse!(term(), keyword()) :: non_neg_integer() | :auto | :unlimited
  def parse!(value, opts \\ []) do
    case parse(value, opts) do
      {:ok, parsed} -> parsed
      {:error, msg} -> raise ArgumentError, msg
    end
  end

  @spec format(non_neg_integer()) :: String.t()
  def format(0), do: "0 B"
  def format(n) when n >= @gib, do: "#{:erlang.float_to_binary(n / @gib, decimals: 2)} GiB"
  def format(n) when n >= @mib, do: "#{:erlang.float_to_binary(n / @mib, decimals: 1)} MiB"
  def format(n) when n >= 1024, do: "#{:erlang.float_to_binary(n / 1024.0, decimals: 1)} KiB"
  def format(n), do: "#{n} B"

  defp parse_str("", _, _, _), do: {:error, "byte size string must not be empty"}

  defp parse_str(s, z?, a?, u?) do
    case String.downcase(s) do
      "auto" ->
        if a?, do: {:ok, :auto}, else: {:error, "\"auto\" is not allowed here"}

      "unlimited" ->
        if u?, do: {:ok, :unlimited}, else: {:error, "\"unlimited\" is not allowed here"}

      _ ->
        with [_, num_s, unit_s] <- Regex.run(~r/^(\d+(?:\.\d+)?)\s*([a-zA-Z]*)$/, s) do
          num =
            if String.contains?(num_s, "."),
              do: String.to_float(num_s),
              else: String.to_integer(num_s)

          scale_unit(@str_mult, String.downcase(unit_s), num, z?)
        else
          _ -> {:error, "invalid byte size string #{inspect(s)}"}
        end
    end
  end

  defp scale_unit(table, key, n, z?) do
    case Map.fetch(table, key) do
      {:ok, _} when n < 0 -> {:error, "byte size must not be negative, got #{inspect(n)}"}
      {:ok, mult} when is_integer(n) -> check_bytes(n * mult, z?)
      {:ok, mult} when is_float(n) -> check_bytes(round(n * mult), z?)
      :error -> {:error, "unsupported byte unit #{inspect(key)}"}
    end
  end

  defp check_bytes(n, _z?) when n < 0, do: {:error, "byte size must not be negative, got #{n}"}
  defp check_bytes(0, false), do: {:error, "byte size must be > 0 (use :unlimited to disable)"}
  defp check_bytes(n, _z?) when n > @int64_max, do: {:error, "byte size #{n} exceeds int64 max"}
  defp check_bytes(n, _z?), do: {:ok, n}
end
