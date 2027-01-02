defmodule DarkFlameMaster.Metal4Plan.Inspect do
  @moduledoc false
  # Checked binary parser and inspector for encoded `Metal4Plan` (ABI v2) binaries.
  # Validates the `DFM4` magic, ABI version, header bounds, and 504-byte
  # `DfmM4Cmd` command stride before extracting command metadata, kernel IDs,
  # and hazard-separated concurrent batches.

  import Bitwise

  @plan_magic 0x344D4644
  @plan_abi 2
  @plan_flag_flush 1
  @plan_flag_concurrent 2
  @plan_hdr_bytes 24
  @plan_cmd_bytes 504
  @plan_max_args 14
  @plan_jit_base 0x8000

  @noop_plan_binary <<@plan_magic::unsigned-little-32, @plan_abi::unsigned-little-32,
                      0::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-64>>

  @doc """
  Returns a valid 0-command ABI v2 `Metal4Plan` binary for lightweight runtime
  validation checks (such as GPU buffer residency/ownership probes).
  """
  @spec noop_plan_binary() :: binary()
  def noop_plan_binary, do: @noop_plan_binary

  @doc """
  Decodes and validates header, commands, and hazard-separated concurrent
  batches from an encoded `Metal4Plan` binary.
  """
  @spec inspect_plan(binary()) :: {:ok, map()} | {:error, term()}
  def inspect_plan(
        <<@plan_magic::unsigned-little-32, abi::unsigned-little-32, ncmd::unsigned-little-32,
          flags::unsigned-little-32, scratch_bytes::unsigned-little-64, rest::binary>>
      ) do
    expected_bytes = ncmd * @plan_cmd_bytes

    cond do
      abi != @plan_abi ->
        {:error, {:unsupported_plan_abi, abi}}

      byte_size(rest) != expected_bytes ->
        {:error, {:invalid_plan_size, byte_size(rest), expected_bytes}}

      true ->
        concurrent? = (flags &&& @plan_flag_concurrent) != 0
        raw_cmds = decode_plan_cmds(rest, ncmd, [])
        {commands, batch_count} = assign_hazard_batches(raw_cmds, concurrent?)

        {:ok,
         %{
           abi: abi,
           command_count: ncmd,
           concurrent?: concurrent?,
           flush?: (flags &&& @plan_flag_flush) != 0,
           scratch_bytes: scratch_bytes,
           batch_count: batch_count,
           commands: commands
         }}
    end
  end

  def inspect_plan(bin) when is_binary(bin) do
    if byte_size(bin) < @plan_hdr_bytes,
      do: {:error, :truncated_plan_header},
      else: {:error, :invalid_plan_magic}
  end

  @doc """
  Extracts the ordered list of kernel IDs from a validated `Metal4Plan` binary.
  """
  @spec kernel_ids(binary()) :: {:ok, [non_neg_integer()]} | {:error, term()}
  def kernel_ids(bin) when is_binary(bin) do
    case inspect_plan(bin) do
      {:ok, %{commands: commands}} -> {:ok, Enum.map(commands, & &1.kernel_id)}
      {:error, _} = err -> err
    end
  end

  @doc """
  Same as `kernel_ids/1`, raising `ArgumentError` if `bin` is not a valid ABI v2 plan.
  """
  @spec kernel_ids!(binary()) :: [non_neg_integer()]
  def kernel_ids!(bin) when is_binary(bin) do
    case kernel_ids(bin) do
      {:ok, kids} ->
        kids

      {:error, reason} ->
        raise ArgumentError, "invalid Metal4Plan binary: #{inspect(reason)}"
    end
  end

  defp decode_plan_cmds(<<>>, 0, acc), do: Enum.reverse(acc)

  defp decode_plan_cmds(
         <<kid::unsigned-little-16, _kip::unsigned-little-16, nargs::unsigned-8,
           _plen::unsigned-8, _aa::unsigned-8, _ab::unsigned-8, _cf::unsigned-little-32,
           _res::unsigned-little-32, gx::unsigned-little-32, gy::unsigned-little-32,
           gz::unsigned-little-32, tx::unsigned-little-32, ty::unsigned-little-32,
           tz::unsigned-little-32, args_bin::binary-size(336), _params::binary-size(128),
           rest::binary>>,
         rem_cmds,
         acc
       )
       when rem_cmds > 0 do
    clamped = min(nargs, @plan_max_args)

    cmd = %{
      kernel_id: kid,
      jit?: kid >= @plan_jit_base,
      nargs: clamped,
      grid: {gx, gy, gz},
      tg: {tx, ty, tz},
      args: decode_plan_args(args_bin, clamped, [])
    }

    decode_plan_cmds(rest, rem_cmds - 1, [cmd | acc])
  end

  defp decode_plan_args(_bin, 0, acc), do: Enum.reverse(acc)

  defp decode_plan_args(
         <<space::unsigned-8, flags::unsigned-8, slot::unsigned-little-16,
           _pad::unsigned-little-32, offset::unsigned-little-64, length::unsigned-little-64,
           rest::binary>>,
         rem_args,
         acc
       ) do
    decode_plan_args(rest, rem_args - 1, [
      %{space: space, flags: flags, slot: slot, offset: offset, length: length} | acc
    ])
  end

  defp assign_hazard_batches([], _concurrent?), do: {[], 0}

  defp assign_hazard_batches(cmds, false) do
    annotated =
      cmds
      |> Enum.with_index()
      |> Enum.map(fn {cmd, idx} -> cmd |> Map.delete(:args) |> Map.put(:batch_index, idx) end)

    {annotated, length(annotated)}
  end

  defp assign_hazard_batches(cmds, true) do
    {rev_cmds, batch_idx, _reads, _writes} =
      Enum.reduce(cmds, {[], 0, [], []}, fn cmd, {acc, cur_batch, reads, writes} ->
        {cmd_r, cmd_w} = split_cmd_ranges(cmd.args)

        hazard? =
          ranges_conflict?(cmd_r, writes) or
            ranges_conflict?(cmd_w, writes) or
            ranges_conflict?(cmd_w, reads)

        {next_batch, next_r, next_w} =
          if hazard?,
            do: {cur_batch + 1, cmd_r, cmd_w},
            else: {cur_batch, cmd_r ++ reads, cmd_w ++ writes}

        entry = cmd |> Map.delete(:args) |> Map.put(:batch_index, next_batch)
        {[entry | acc], next_batch, next_r, next_w}
      end)

    {Enum.reverse(rev_cmds), batch_idx + 1}
  end

  defp split_cmd_ranges(args) do
    Enum.reduce(args, {[], []}, fn arg, {reads, writes} ->
      if arg.space == 0 or arg.length == 0 do
        {reads, writes}
      else
        range = {arg.space, arg.slot, arg.offset, arg.offset + arg.length}
        reads = if (arg.flags &&& 1) != 0, do: [range | reads], else: reads
        writes = if (arg.flags &&& 2) != 0, do: [range | writes], else: writes
        {reads, writes}
      end
    end)
  end

  defp ranges_conflict?([], _rhs), do: false
  defp ranges_conflict?(_lhs, []), do: false

  defp ranges_conflict?(lhs, rhs) do
    Enum.any?(lhs, fn {sp1, sl1, s1, e1} ->
      Enum.any?(rhs, fn {sp2, sl2, s2, e2} ->
        sp1 == sp2 and sl1 == sl2 and s1 < e2 and s2 < e1
      end)
    end)
  end
end
