defmodule DarkFlameMaster.TieredTable.ExpertSelection do
  @moduledoc """
  Single-pass prepared Mixture-of-Experts selection, deduplication, SLRU
  residency classification, and local index remapping for `TieredTable`.

  Preparing a selection once via `prepare/3` avoids repeating host-side
  deduplication, sorting, binary packing, and local index tensor allocation
  across `classify_experts`, resident gathers, and asynchronous cold gathers.
  """

  alias DarkFlameMaster.{NIF, TieredTable}

  @enforce_keys [
    :table_indices,
    :tbl_bin,
    :rows_bin,
    :shape,
    :num_experts,
    :unique_ids,
    :resident_ids,
    :missing_ids,
    :eid_bin,
    :resident_eid_bin,
    :missing_eid_bin,
    :all_local_indices,
    :resident_local_indices,
    :missing_local_indices
  ]
  defstruct @enforce_keys

  @type subset :: :all | :resident | :missing

  @type t :: %__MODULE__{
          table_indices: [non_neg_integer()],
          tbl_bin: binary(),
          rows_bin: binary(),
          shape: tuple(),
          num_experts: pos_integer(),
          unique_ids: [non_neg_integer()],
          resident_ids: [non_neg_integer()],
          missing_ids: [non_neg_integer()],
          eid_bin: binary(),
          resident_eid_bin: binary(),
          missing_eid_bin: binary(),
          all_local_indices: Nx.Tensor.t(),
          resident_local_indices: Nx.Tensor.t(),
          missing_local_indices: Nx.Tensor.t()
        }

  @doc """
  Deduplicates, sorts, bounds-checks, and classifies `expert_indices` against
  `handle`'s SLRU cache in a single pass, returning reusable packed binaries
  and remapped `:s32` local index tensors.

  ## Options

    * `:table` - `:all` (default), `:auto`, or an integer table index
    * `:backend` - target `Nx` backend for local index tensors (default `Nx.BinaryBackend`)
  """
  @spec prepare(TieredTable.t(), Nx.Tensor.t() | [integer()], keyword()) ::
          {:ok, t()} | {:error, term()}
  def prepare(handle, expert_indices, opts \\ [])

  def prepare(%TieredTable{expert_specs: nil}, _expert_indices, _opts) do
    raise ArgumentError,
          "ExpertSelection.prepare/3 requires a handle opened with TieredTable.open_experts/2"
  end

  def prepare(%TieredTable{expert_specs: metas} = handle, expert_indices, opts)
      when is_list(opts) do
    opts = Keyword.validate!(opts, table: :all, backend: Nx.BinaryBackend)
    table_opt = Keyword.fetch!(opts, :table)
    backend = Keyword.fetch!(opts, :backend)

    {table_indices, _single?} = resolve_tables!(table_opt, handle.num_tables)
    {raw_ids, idx_shape} = extract_indices!(expert_indices, :prepare)
    num_experts = hd(metas).experts

    unique_ids = unique_valid_sorted(raw_ids, num_experts)
    {tbl_bin, rows_bin} = pack_table_specs(table_indices, metas)
    eid_bin = pack_eids(unique_ids)

    case NIF.tiered_table_classify_slabs(handle.ref, tbl_bin, eid_bin, rows_bin) do
      {:ok, mask_bin} ->
        {resident_ids, missing_ids} = partition_by_mask(unique_ids, mask_bin)

        {resident_eid_bin, missing_eid_bin} =
          cond do
            unique_ids == [] -> {<<>>, <<>>}
            missing_ids == [] -> {eid_bin, <<>>}
            resident_ids == [] -> {<<>>, eid_bin}
            true -> {pack_eids(resident_ids), pack_eids(missing_ids)}
          end

        {all_local, res_local, miss_local} =
          build_local_tensors(raw_ids, unique_ids, resident_ids, missing_ids, idx_shape, backend)

        {:ok,
         %__MODULE__{
           table_indices: table_indices,
           tbl_bin: tbl_bin,
           rows_bin: rows_bin,
           shape: idx_shape,
           num_experts: num_experts,
           unique_ids: unique_ids,
           resident_ids: resident_ids,
           missing_ids: missing_ids,
           eid_bin: eid_bin,
           resident_eid_bin: resident_eid_bin,
           missing_eid_bin: missing_eid_bin,
           all_local_indices: all_local,
           resident_local_indices: res_local,
           missing_local_indices: miss_local
         }}

      {:error, _reason} = err ->
        err
    end
  end

  @doc """
  Same as `prepare/3`, raising on failure.
  """
  @spec prepare!(TieredTable.t(), Nx.Tensor.t() | [integer()], keyword()) :: t()
  def prepare!(handle, expert_indices, opts \\ []) do
    case prepare(handle, expert_indices, opts) do
      {:ok, selection} ->
        selection

      {:error, reason} ->
        raise RuntimeError, "ExpertSelection.prepare!/3 failed: #{inspect(reason)}"
    end
  end

  @doc """
  Returns the sorted expert ID list for `:all`, `:resident`, or `:missing`.
  """
  @spec subset_ids(t(), subset()) :: [non_neg_integer()]
  def subset_ids(%__MODULE__{unique_ids: ids}, :all), do: ids
  def subset_ids(%__MODULE__{resident_ids: ids}, :resident), do: ids
  def subset_ids(%__MODULE__{missing_ids: ids}, :missing), do: ids

  @doc """
  Returns the pre-packed little-endian `:s64` expert ID binary for `:all`,
  `:resident`, or `:missing`.
  """
  @spec subset_eid_bin(t(), subset()) :: binary()
  def subset_eid_bin(%__MODULE__{eid_bin: bin}, :all), do: bin
  def subset_eid_bin(%__MODULE__{resident_eid_bin: bin}, :resident), do: bin
  def subset_eid_bin(%__MODULE__{missing_eid_bin: bin}, :missing), do: bin

  @doc """
  Returns the remapped `:s32` local index tensor for `:all`, `:resident`,
  or `:missing`.
  """
  @spec local_indices(t(), subset()) :: Nx.Tensor.t()
  def local_indices(%__MODULE__{all_local_indices: t}, :all), do: t
  def local_indices(%__MODULE__{resident_local_indices: t}, :resident), do: t
  def local_indices(%__MODULE__{missing_local_indices: t}, :missing), do: t

  @doc """
  Returns `true` when no active expert requires cold storage I/O.
  """
  @spec all_resident?(t()) :: boolean()
  def all_resident?(%__MODULE__{missing_ids: []}), do: true
  def all_resident?(%__MODULE__{}), do: false

  @doc """
  Returns `true` when every valid active expert requires cold storage I/O.
  """
  @spec all_missing?(t()) :: boolean()
  def all_missing?(%__MODULE__{resident_ids: [], missing_ids: [_ | _]}), do: true
  def all_missing?(%__MODULE__{}), do: false

  @doc """
  Returns `true` when the selection contains no valid in-bounds expert IDs.
  """
  @spec empty?(t()) :: boolean()
  def empty?(%__MODULE__{unique_ids: []}), do: true
  def empty?(%__MODULE__{}), do: false

  ## Shared Helpers (Internal)

  @doc false
  def resolve_tables!(:auto, 1), do: {[0], true}
  def resolve_tables!(:auto, n), do: {Enum.to_list(0..(n - 1)), false}
  def resolve_tables!(:all, n), do: {Enum.to_list(0..(n - 1)), false}

  def resolve_tables!(idx, n) when is_integer(idx) and idx >= 0 and idx < n do
    {[idx], true}
  end

  def resolve_tables!(other, n) do
    raise ArgumentError,
          "TieredTable expert :table must be :auto, :all, or an integer in 0..#{n - 1}, got #{inspect(other)}"
  end

  @doc false
  def extract_indices!(%Nx.Tensor{} = tensor, fun_name) do
    case tensor.type do
      {kind, _bits} when kind in [:s, :u] ->
        bin =
          tensor
          |> Nx.backend_copy(Nx.BinaryBackend)
          |> Nx.as_type(:s64)
          |> Nx.to_binary()

        ids = for <<v::little-signed-64 <- bin>>, do: v
        {ids, tensor.shape}

      other ->
        raise ArgumentError,
              "TieredTable.#{fun_name}/3 requires integer expert_indices, got type #{inspect(other)}"
    end
  end

  def extract_indices!(list, fun_name) when is_list(list) do
    unless Enum.all?(list, &is_integer/1) do
      raise ArgumentError,
            "TieredTable.#{fun_name}/3 list expert_indices must contain only integers"
    end

    {list, {length(list)}}
  end

  def extract_indices!(other, fun_name) do
    raise ArgumentError,
          "TieredTable.#{fun_name}/3 expects an Nx.Tensor or list of integers, got #{inspect(other)}"
  end

  @doc false
  def unique_valid_sorted(raw_ids, num_experts) do
    raw_ids
    |> Enum.reduce(%{}, fn eid, acc ->
      if eid >= 0 and eid < num_experts, do: Map.put(acc, eid, true), else: acc
    end)
    |> Map.keys()
    |> Enum.sort()
  end

  @doc false
  def dedup_and_remap(raw_ids, num_experts, true) do
    unique_ids = unique_valid_sorted(raw_ids, num_experts)
    id_to_local = unique_ids |> Enum.with_index() |> Map.new()

    remapped =
      for eid <- raw_ids, into: <<>> do
        <<Map.get(id_to_local, eid, -1)::little-signed-32>>
      end

    {unique_ids, remapped}
  end

  def dedup_and_remap(raw_ids, num_experts, false) do
    remapped =
      raw_ids
      |> Enum.with_index()
      |> Enum.into(<<>>, fn {eid, pos} ->
        mapped = if eid >= 0 and eid < num_experts, do: pos, else: -1
        <<mapped::little-signed-32>>
      end)

    {raw_ids, remapped}
  end

  @doc false
  def pack_table_specs(table_indices, metas) do
    tbl_bin = for t_idx <- table_indices, into: <<>>, do: <<t_idx::little-unsigned-32>>

    rows_bin =
      for t_idx <- table_indices, into: <<>> do
        <<Enum.at(metas, t_idx).out_features::little-unsigned-64>>
      end

    {tbl_bin, rows_bin}
  end

  @doc false
  def pack_eids(ids) do
    for eid <- ids, into: <<>>, do: <<eid::little-signed-64>>
  end

  defp partition_by_mask(unique_ids, mask_bin) do
    {res_rev, miss_rev} =
      unique_ids
      |> Enum.with_index()
      |> Enum.reduce({[], []}, fn {eid, i}, {r_acc, m_acc} ->
        if :binary.at(mask_bin, i) == 1 do
          {[eid | r_acc], m_acc}
        else
          {r_acc, [eid | m_acc]}
        end
      end)

    {Enum.reverse(res_rev), Enum.reverse(miss_rev)}
  end

  defp build_local_tensors(raw_ids, unique_ids, resident_ids, missing_ids, idx_shape, backend) do
    cond do
      unique_ids == [] ->
        empty_t = build_oob_tensor(length(raw_ids), idx_shape, backend)
        {empty_t, empty_t, empty_t}

      missing_ids == [] ->
        all_t = remap_to_tensor(raw_ids, unique_ids, idx_shape, backend)
        empty_t = build_oob_tensor(length(raw_ids), idx_shape, backend)
        {all_t, all_t, empty_t}

      resident_ids == [] ->
        all_t = remap_to_tensor(raw_ids, unique_ids, idx_shape, backend)
        empty_t = build_oob_tensor(length(raw_ids), idx_shape, backend)
        {all_t, empty_t, all_t}

      true ->
        all_t = remap_to_tensor(raw_ids, unique_ids, idx_shape, backend)
        res_t = remap_to_tensor(raw_ids, resident_ids, idx_shape, backend)
        miss_t = remap_to_tensor(raw_ids, missing_ids, idx_shape, backend)
        {all_t, res_t, miss_t}
    end
  end

  defp remap_to_tensor(raw_ids, subset_ids, idx_shape, backend) do
    id_to_local = subset_ids |> Enum.with_index() |> Map.new()

    bin =
      for eid <- raw_ids, into: <<>> do
        <<Map.get(id_to_local, eid, -1)::little-signed-32>>
      end

    bin
    |> Nx.from_binary({:s, 32}, backend: backend)
    |> Nx.reshape(idx_shape)
  end

  defp build_oob_tensor(0, idx_shape, backend) do
    <<>>
    |> Nx.from_binary({:s, 32}, backend: backend)
    |> Nx.reshape(idx_shape)
  end

  defp build_oob_tensor(count, idx_shape, backend) do
    :binary.copy(<<-1::little-signed-32>>, count)
    |> Nx.from_binary({:s, 32}, backend: backend)
    |> Nx.reshape(idx_shape)
  end
end
