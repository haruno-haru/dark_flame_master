defmodule DarkFlameMaster.TieredTable do
  @moduledoc """
  Storage-backed multi-table quantized embedding row store with an optional
  bounded host-RAM page-aligned cache (`:slru` scan-resistant 2-segment SLRU
  by default, or `:lru`) and non-blocking background prefetch.

  Reads quantized rows (`4`-bit or `8`-bit, `:affine` or `:symmetric`,
  group size `32`, `64`, or `128`, output `:bf16` or `:f16`) directly from
  on-disk files using `16 KiB` page-aligned `pread` calls on dirty I/O
  schedulers. On macOS, `nocache: true` (default) enables `F_NOCACHE` with
  page-aligned buffers so reads do not pollute the Unified Buffer Cache.

  Dequantization matches `DarkFlameMaster.Quantization` bit-for-bit using
  IEEE-754 float32 FMA and round-to-nearest-even conversion to `:bf16` / `:f16`.
  """

  alias DarkFlameMaster.{Backend, NIF, Quantization, QuantizedWeight}

  @enforce_keys [:ref, :num_tables, :dims, :total_dim, :type, :cache_mib, :nocache]
  defstruct [
    :ref,
    :num_tables,
    :dims,
    :total_dim,
    :type,
    :cache_mib,
    :nocache,
    io_threads: 0,
    eviction_policy: :slru,
    expert_specs: nil
  ]

  @type quant_mode :: :affine | :symmetric
  @type eviction_policy :: :lru | :slru
  @type output_type :: :bf16 | :f16 | {:bf, 16} | {:f, 16}
  @type expert_type :: :bf16 | :f16 | :f32 | {:bf, 16} | {:f, 16} | {:f, 32}
  @type index_type :: :s32 | :u32 | :s64 | {:s, 32} | {:u, 32} | {:s, 64}
  @type page_spec ::
          non_neg_integer()
          | {non_neg_integer(), non_neg_integer()}
          | {non_neg_integer(), non_neg_integer(), non_neg_integer()}

  @type table_spec :: %{
          required(:w_offset) => non_neg_integer(),
          required(:s_offset) => non_neg_integer(),
          required(:rows) => non_neg_integer(),
          required(:dim) => pos_integer(),
          required(:bits) => 4 | 8,
          required(:group_size) => 32 | 64 | 128,
          required(:mode) => quant_mode(),
          required(:type) => output_type(),
          optional(:path) => binary(),
          optional(:w_path) => binary(),
          optional(:s_path) => binary(),
          optional(:b_path) => binary() | nil,
          optional(:b_offset) => non_neg_integer() | nil
        }

  @type expert_spec :: %{
          required(:w_offset) => non_neg_integer(),
          required(:s_offset) => non_neg_integer(),
          required(:experts) => pos_integer(),
          required(:out_features) => pos_integer(),
          required(:in_features) => pos_integer(),
          required(:bits) => 4 | 8,
          required(:group_size) => 32 | 64 | 128,
          required(:mode) => quant_mode(),
          required(:type) => expert_type(),
          optional(:path) => binary(),
          optional(:w_path) => binary(),
          optional(:s_path) => binary(),
          optional(:b_path) => binary() | nil,
          optional(:b_offset) => non_neg_integer() | nil
        }

  @type expert_meta :: %{
          experts: pos_integer(),
          out_features: pos_integer(),
          in_features: pos_integer(),
          bits: 4 | 8,
          group_size: 32 | 64 | 128,
          mode: quant_mode(),
          type: {:bf, 16} | {:f, 16} | {:f, 32}
        }

  @type stats :: %{
          cache_bytes: non_neg_integer(),
          capacity_bytes: non_neg_integer(),
          hits: non_neg_integer(),
          misses: non_neg_integer(),
          disk_read_bytes: non_neg_integer(),
          open_fds: non_neg_integer(),
          prefetches: non_neg_integer(),
          protected_bytes: non_neg_integer(),
          probationary_bytes: non_neg_integer(),
          io_uring_enabled: boolean(),
          io_uring_reads: non_neg_integer()
        }

  @type t :: %__MODULE__{
          ref: reference(),
          num_tables: pos_integer(),
          dims: [pos_integer()],
          total_dim: pos_integer(),
          type: {:bf, 16} | {:f, 16} | {:f, 32},
          cache_mib: non_neg_integer(),
          nocache: boolean(),
          io_threads: non_neg_integer(),
          eviction_policy: eviction_policy(),
          expert_specs: [expert_meta()] | nil
        }

  @valid_bits [4, 8]
  @valid_group_sizes [32, 64, 128]
  @valid_modes [:affine, :symmetric]
  @valid_policies [:lru, :slru]
  @max_io_threads 16

  @doc """
  Opens one or more quantized tables backed by files on disk.

  Each entry in `tables` is a map containing:

    * `:path` - backing file path (or per-tensor `:w_path`, `:s_path`, `:b_path`
      for multi-shard checkpoints)
    * `:w_offset` - byte offset of packed `:u32` weights
    * `:s_offset` - byte offset of group scales
    * `:b_offset` - byte offset of group biases (required for `:affine`, `nil` for `:symmetric`)
    * `:rows` - number of rows in the table (`>= 0`)
    * `:dim` - logical embedding dimension per row (`> 0`, divisible by `:group_size`)
    * `:bits` - `4` or `8`
    * `:group_size` - `32`, `64`, or `128`
    * `:mode` - `:affine` or `:symmetric`
    * `:type` - `:bf16` / `{:bf, 16}` or `:f16` / `{:f, 16}` (must be identical across all tables)

  ## Options

    * `:cache_mib` - host-RAM page-aligned LRU cache capacity in MiB (default `256`;
      `0` disables host caching)
    * `:nocache` - enable `F_NOCACHE` on macOS for direct storage reads (default `true`)
    * `:io_threads` - maximum concurrent threads used for cold-miss `pread` batches
      (default `0` = auto `min(8, max(1, nproc))`, `1` = single-threaded serial, capped
      at `16`)
    * `:eviction_policy` - page-cache replacement policy: `:slru` (scan-resistant
      2-segment SLRU with 75% Protected and 25% Probationary segments, default) or
      `:lru` (single-segment LRU)
  """
  @spec open([table_spec()], keyword()) :: {:ok, t()} | {:error, term()}
  def open(tables, opts \\ []) when is_list(tables) and is_list(opts) do
    opts =
      Keyword.validate!(opts,
        cache_mib: 256,
        nocache: true,
        io_threads: 0,
        eviction_policy: :slru
      )

    cache_mib = Keyword.fetch!(opts, :cache_mib)
    nocache? = Keyword.fetch!(opts, :nocache)
    io_threads_raw = Keyword.fetch!(opts, :io_threads)
    eviction_policy = Keyword.fetch!(opts, :eviction_policy)

    if tables == [] do
      raise ArgumentError, "TieredTable.open/2 requires a non-empty list of table specs"
    end

    unless is_integer(cache_mib) and cache_mib >= 0 do
      raise ArgumentError,
            "TieredTable.open/2 :cache_mib must be a non-negative integer, got #{inspect(cache_mib)}"
    end

    unless is_boolean(nocache?) do
      raise ArgumentError,
            "TieredTable.open/2 :nocache must be a boolean, got #{inspect(nocache?)}"
    end

    unless is_integer(io_threads_raw) and io_threads_raw >= 0 do
      raise ArgumentError,
            "TieredTable.open/2 :io_threads must be a non-negative integer, got #{inspect(io_threads_raw)}"
    end

    unless eviction_policy in @valid_policies do
      raise ArgumentError,
            "TieredTable.open/2 :eviction_policy must be :lru or :slru, got #{inspect(eviction_policy)}"
    end

    io_threads = min(io_threads_raw, @max_io_threads)
    policy_code = if eviction_policy == :slru, do: 1, else: 0

    {tuples_rev, dims_rev, common_type} =
      tables
      |> Enum.with_index()
      |> Enum.reduce({[], [], nil}, fn {spec, idx}, {t_acc, d_acc, type_acc} ->
        {tuple, dim, norm_type} = validate_table_spec!(spec, idx)

        if type_acc != nil and type_acc != norm_type do
          raise ArgumentError,
                "TieredTable.open/2 table #{idx} type #{inspect(norm_type)} does not match prior table type #{inspect(type_acc)}"
        end

        {[tuple | t_acc], [dim | d_acc], norm_type}
      end)

    tuples = Enum.reverse(tuples_rev)
    dims = Enum.reverse(dims_rev)

    case NIF.tiered_table_open(tuples, cache_mib, {nocache?, io_threads, policy_code}) do
      {:ok, ref} ->
        {:ok,
         %__MODULE__{
           ref: ref,
           num_tables: length(dims),
           dims: dims,
           total_dim: Enum.sum(dims),
           type: common_type,
           cache_mib: cache_mib,
           nocache: nocache?,
           io_threads: io_threads,
           eviction_policy: eviction_policy
         }}

      {:error, _reason} = err ->
        err
    end
  end

  @doc """
  Same as `open/2`, raising on failure.
  """
  @spec open!([table_spec()], keyword()) :: t()
  def open!(tables, opts \\ []) do
    case open(tables, opts) do
      {:ok, handle} -> handle
      {:error, reason} -> raise RuntimeError, "TieredTable.open!/2 failed: #{inspect(reason)}"
    end
  end

  @doc """
  Gathers and dequantizes rows for `row_indices` across all tables in `handle`.

  `row_indices` may be either:

    * an `%Nx.Tensor{}` of type `:s64`, `:s32`, or `:u32` and shape `{..., H}` where
      `H == handle.num_tables` (for example `{B, T, H}`), returning `{:ok, tensor}` of
      shape `{..., total_dim}` (or `{:ok, binary}` when `format: :binary`)
    * a little-endian `binary()` packing `N * H` integer indices of `:index_type`
      (default `:s64`), returning `{:ok, binary}` of `N * total_dim * 2` bytes
      (or `{:ok, tensor}` when `format: :tensor`)

  ## Options

    * `:zero_oob` - when `true` (default), out-of-bounds indices produce zero rows without
      reading storage; when `false`, out-of-bounds indices clamp to `[0, rows - 1]`
    * `:index_type` - index integer type for binary inputs (`:s64`, `:s32`, or `:u32`,
      default `:s64`)
    * `:format` - `:tensor` or `:binary` (defaults to `:tensor` for tensor inputs and
      `:binary` for binary inputs)
    * `:shape` - index shape `{..., H}` used when converting a binary input result with
      `format: :tensor` (defaults to `{N, H}`)
    * `:backend` - target `Nx` backend when returning a tensor (default `Nx.BinaryBackend`)
  """
  @spec gather_rows(t(), Nx.Tensor.t() | binary(), keyword()) ::
          {:ok, Nx.Tensor.t() | binary()} | {:error, term()}
  def gather_rows(handle, row_indices, opts \\ [])

  def gather_rows(%__MODULE__{} = handle, %Nx.Tensor{} = row_indices, opts)
      when is_list(opts) do
    opts =
      Keyword.validate!(opts,
        zero_oob: true,
        index_type: nil,
        format: :tensor,
        shape: nil,
        backend: Nx.BinaryBackend
      )

    zero_oob? = validate_bool!(Keyword.fetch!(opts, :zero_oob), :zero_oob)
    format = validate_format!(Keyword.fetch!(opts, :format))
    backend = Keyword.fetch!(opts, :backend)
    idx_atom = normalize_index_type!(row_indices.type)

    if opts[:index_type] != nil and normalize_index_type!(opts[:index_type]) != idx_atom do
      raise ArgumentError,
            "TieredTable.gather_rows/3 :index_type #{inspect(opts[:index_type])} does not match tensor type #{inspect(row_indices.type)}"
    end

    rank = tuple_size(row_indices.shape)

    if rank < 1 or elem(row_indices.shape, rank - 1) != handle.num_tables do
      raise ArgumentError,
            "TieredTable.gather_rows/3 requires row_indices shape {..., #{handle.num_tables}}, got #{inspect(row_indices.shape)}"
    end

    idx_bin = Nx.to_binary(row_indices)

    case NIF.tiered_table_gather_rows(handle.ref, idx_bin, idx_atom, zero_oob?) do
      {:ok, out_bin} ->
        case format do
          :binary ->
            {:ok, out_bin}

          :tensor ->
            lead_dims = row_indices.shape |> Tuple.to_list() |> Enum.drop(-1)
            out_shape = List.to_tuple(lead_dims ++ [handle.total_dim])
            {:ok, build_output_tensor(out_bin, handle.type, out_shape, backend)}
        end

      {:error, _reason} = err ->
        err
    end
  end

  def gather_rows(%__MODULE__{} = handle, row_indices, opts)
      when is_binary(row_indices) and is_list(opts) do
    opts =
      Keyword.validate!(opts,
        zero_oob: true,
        index_type: :s64,
        format: :binary,
        shape: nil,
        backend: Nx.BinaryBackend
      )

    zero_oob? = validate_bool!(Keyword.fetch!(opts, :zero_oob), :zero_oob)
    idx_atom = normalize_index_type!(Keyword.fetch!(opts, :index_type))
    format = validate_format!(Keyword.fetch!(opts, :format))
    shape_opt = Keyword.fetch!(opts, :shape)
    backend = Keyword.fetch!(opts, :backend)

    elem_bytes = if idx_atom == :s64, do: 8, else: 4
    row_stride = handle.num_tables * elem_bytes

    if rem(byte_size(row_indices), row_stride) != 0 do
      raise ArgumentError,
            "TieredTable.gather_rows/3 binary byte_size (#{byte_size(row_indices)}) is not divisible by num_tables * #{elem_bytes} (#{row_stride})"
    end

    n_tok = div(byte_size(row_indices), row_stride)

    out_shape =
      if format == :tensor do
        resolve_binary_output_shape!(shape_opt, n_tok, handle.num_tables, handle.total_dim)
      else
        nil
      end

    case NIF.tiered_table_gather_rows(handle.ref, row_indices, idx_atom, zero_oob?) do
      {:ok, out_bin} ->
        case format do
          :binary -> {:ok, out_bin}
          :tensor -> {:ok, build_output_tensor(out_bin, handle.type, out_shape, backend)}
        end

      {:error, _reason} = err ->
        err
    end
  end

  @doc """
  Same as `gather_rows/3`, raising on failure.
  """
  @spec gather_rows!(t(), Nx.Tensor.t() | binary(), keyword()) :: Nx.Tensor.t() | binary()
  def gather_rows!(handle, row_indices, opts \\ []) do
    case gather_rows(handle, row_indices, opts) do
      {:ok, result} ->
        result

      {:error, reason} ->
        raise RuntimeError, "TieredTable.gather_rows!/3 failed: #{inspect(reason)}"
    end
  end

  @doc """
  Enqueues missing storage pages for `row_indices` onto the handle's bounded
  background I/O pool without blocking on disk reads.

  Accepts the same `%Nx.Tensor{}` or packed index `binary()` formats as
  `gather_rows/3`. Returns `{:ok, enqueued_pages}` immediately (`0` when
  `cache_mib: 0`, empty indices, or all pages are already resident/queued).

  ## Options

    * `:zero_oob` - when `true` (default), out-of-bounds indices are skipped; when
      `false`, they clamp to `[0, rows - 1]`
    * `:index_type` - index integer type for binary inputs (`:s64`, `:s32`, or `:u32`,
      default `:s64`)
  """
  @spec prefetch_rows(t(), Nx.Tensor.t() | binary(), keyword()) ::
          {:ok, non_neg_integer()} | {:error, term()}
  def prefetch_rows(handle, row_indices, opts \\ [])

  def prefetch_rows(%__MODULE__{} = handle, %Nx.Tensor{} = row_indices, opts)
      when is_list(opts) do
    opts = Keyword.validate!(opts, zero_oob: true, index_type: nil)
    zero_oob? = validate_bool!(Keyword.fetch!(opts, :zero_oob), :zero_oob)
    idx_atom = normalize_index_type!(row_indices.type)

    if opts[:index_type] != nil and normalize_index_type!(opts[:index_type]) != idx_atom do
      raise ArgumentError,
            "TieredTable.prefetch_rows/3 :index_type #{inspect(opts[:index_type])} does not match tensor type #{inspect(row_indices.type)}"
    end

    rank = tuple_size(row_indices.shape)

    if rank < 1 or elem(row_indices.shape, rank - 1) != handle.num_tables do
      raise ArgumentError,
            "TieredTable.prefetch_rows/3 requires row_indices shape {..., #{handle.num_tables}}, got #{inspect(row_indices.shape)}"
    end

    NIF.tiered_table_prefetch_rows(handle.ref, Nx.to_binary(row_indices), idx_atom, zero_oob?)
  end

  def prefetch_rows(%__MODULE__{} = handle, row_indices, opts)
      when is_binary(row_indices) and is_list(opts) do
    opts = Keyword.validate!(opts, zero_oob: true, index_type: :s64)
    zero_oob? = validate_bool!(Keyword.fetch!(opts, :zero_oob), :zero_oob)
    idx_atom = normalize_index_type!(Keyword.fetch!(opts, :index_type))

    elem_bytes = if idx_atom == :s64, do: 8, else: 4
    row_stride = handle.num_tables * elem_bytes

    if rem(byte_size(row_indices), row_stride) != 0 do
      raise ArgumentError,
            "TieredTable.prefetch_rows/3 binary byte_size (#{byte_size(row_indices)}) is not divisible by num_tables * #{elem_bytes} (#{row_stride})"
    end

    NIF.tiered_table_prefetch_rows(handle.ref, row_indices, idx_atom, zero_oob?)
  end

  @doc """
  Enqueues raw `16 KiB` backing-file pages onto the handle's bounded background
  I/O pool without blocking on disk reads.

  Each element in `pages` may be:

    * `page_idx` - shorthand for `{0, page_idx}`
    * `{table_idx, page_idx}` - `16 KiB` page index in table `table_idx`'s weight file
    * `{table_idx, start_page, count}` - `count` consecutive pages starting at `start_page`

  Returns `{:ok, enqueued_pages}` immediately.
  """
  @spec prefetch_pages(t(), [page_spec()], keyword()) ::
          {:ok, non_neg_integer()} | {:error, term()}
  def prefetch_pages(%__MODULE__{} = handle, pages, opts \\ [])
      when is_list(pages) and is_list(opts) do
    _ = Keyword.validate!(opts, [])
    pairs_bin = encode_page_specs!(pages, handle.num_tables)
    NIF.tiered_table_prefetch_pages(handle.ref, pairs_bin)
  end

  @doc """
  Opens one or more 3D stacked Mixture-of-Experts quantized weight tables
  (`{E, N, K}`) backed by files on disk for SLRU-cached cold-expert tiering.

  `expert_specs` may be a single `expert_spec` map or a non-empty list of
  `expert_spec` maps (for example `[gate_proj, up_proj, down_proj]`) sharing
  the same `:experts` count `E`, scale/bias `:type`, host SLRU cache, and
  deduplicated backing file descriptors.

  Each spec map contains:

    * `:path` - backing file path (or per-tensor `:w_path`, `:s_path`, `:b_path`)
    * `:w_offset` - byte offset of packed `:u32` weights (`{E, N, K_w}`)
    * `:s_offset` - byte offset of group scales (`{E, N, K_g}`)
    * `:b_offset` - byte offset of group biases (required for `:affine`, `nil` for `:symmetric`)
    * `:experts` - number of experts `E` (`>= 1`)
    * `:out_features` - output rows per expert `N` (`>= 1`)
    * `:in_features` - input features per expert `K` (`>= 1`, divisible by `:group_size`)
    * `:bits` - `4` or `8`
    * `:group_size` - `32`, `64`, or `128`
    * `:mode` - `:affine` or `:symmetric`
    * `:type` - scale/bias float dtype: `:bf16`, `:f16`, or `:f32`

  Accepts the same options as `open/2` (`:cache_mib`, `:nocache`, `:io_threads`,
  `:eviction_policy`).
  """
  @spec open_experts(expert_spec() | [expert_spec()], keyword()) ::
          {:ok, t()} | {:error, term()}
  def open_experts(expert_specs, opts \\ [])

  def open_experts(%{} = spec, opts) when is_list(opts) do
    open_experts([spec], opts)
  end

  def open_experts(expert_specs, opts) when is_list(expert_specs) and is_list(opts) do
    opts =
      Keyword.validate!(opts,
        cache_mib: 256,
        nocache: true,
        io_threads: 0,
        eviction_policy: :slru
      )

    cache_mib = Keyword.fetch!(opts, :cache_mib)
    nocache? = Keyword.fetch!(opts, :nocache)
    io_threads_raw = Keyword.fetch!(opts, :io_threads)
    eviction_policy = Keyword.fetch!(opts, :eviction_policy)

    if expert_specs == [] do
      raise ArgumentError, "TieredTable.open_experts/2 requires a non-empty list of expert specs"
    end

    unless is_integer(cache_mib) and cache_mib >= 0 do
      raise ArgumentError,
            "TieredTable.open_experts/2 :cache_mib must be a non-negative integer, got #{inspect(cache_mib)}"
    end

    unless is_boolean(nocache?) do
      raise ArgumentError,
            "TieredTable.open_experts/2 :nocache must be a boolean, got #{inspect(nocache?)}"
    end

    unless is_integer(io_threads_raw) and io_threads_raw >= 0 do
      raise ArgumentError,
            "TieredTable.open_experts/2 :io_threads must be a non-negative integer, got #{inspect(io_threads_raw)}"
    end

    unless eviction_policy in @valid_policies do
      raise ArgumentError,
            "TieredTable.open_experts/2 :eviction_policy must be :lru or :slru, got #{inspect(eviction_policy)}"
    end

    io_threads = min(io_threads_raw, @max_io_threads)
    policy_code = if eviction_policy == :slru, do: 1, else: 0

    {tuples_rev, dims_rev, metas_rev, common_type, common_experts} =
      expert_specs
      |> Enum.with_index()
      |> Enum.reduce({[], [], [], nil, nil}, fn {spec, idx},
                                                {t_acc, d_acc, m_acc, type_acc, exp_acc} ->
        {tuple, meta} = validate_expert_spec!(spec, idx)

        if type_acc != nil and type_acc != meta.type do
          raise ArgumentError,
                "TieredTable.open_experts/2 table #{idx} type #{inspect(meta.type)} does not match prior table type #{inspect(type_acc)}"
        end

        if exp_acc != nil and exp_acc != meta.experts do
          raise ArgumentError,
                "TieredTable.open_experts/2 table #{idx} experts #{meta.experts} does not match prior table experts #{exp_acc}"
        end

        {[tuple | t_acc], [meta.in_features | d_acc], [meta | m_acc], meta.type, meta.experts}
      end)

    _ = common_experts
    tuples = Enum.reverse(tuples_rev)
    dims = Enum.reverse(dims_rev)
    metas = Enum.reverse(metas_rev)

    case NIF.tiered_table_open(tuples, cache_mib, {nocache?, io_threads, policy_code}) do
      {:ok, ref} ->
        {:ok,
         %__MODULE__{
           ref: ref,
           num_tables: length(dims),
           dims: dims,
           total_dim: Enum.sum(dims),
           type: common_type,
           cache_mib: cache_mib,
           nocache: nocache?,
           io_threads: io_threads,
           eviction_policy: eviction_policy,
           expert_specs: metas
         }}

      {:error, _reason} = err ->
        err
    end
  end

  @doc """
  Same as `open_experts/2`, raising on failure.
  """
  @spec open_experts!(expert_spec() | [expert_spec()], keyword()) :: t()
  def open_experts!(expert_specs, opts \\ []) do
    case open_experts(expert_specs, opts) do
      {:ok, handle} ->
        handle

      {:error, reason} ->
        raise RuntimeError, "TieredTable.open_experts!/2 failed: #{inspect(reason)}"
    end
  end

  @doc """
  Gathers quantized MoE expert slabs for `expert_indices` without CPU
  dequantization, returning `{:ok, weights, local_indices}` ready for
  `DarkFlameMaster.Quantization.gather_matmul/4`.

  With `deduplicate: true` (default), unique valid expert IDs across all
  tokens in `expert_indices` (for example `{M, top_k}`) are sorted ascending,
  fetched once via SLRU + coalesced reads (`pread` on macOS, `io_uring` on
  Linux), and `local_indices` (`:s32` tensor of the same shape as
  `expert_indices`) remaps each active expert to `0..U-1` and out-of-bounds
  entries (`< 0` or `>= E`) to `-1`.

  ## Options

    * `:table` - `:auto` (default: single weight when `num_tables == 1`, list
      when `num_tables > 1`), `:all` (always list), or an integer table index
    * `:backend` - target `Nx` backend for returned weights and `local_indices`
      (default `Nx.BinaryBackend`)
    * `:format` - `:quantized_weight` (default, `%QuantizedWeight{}`) or
      `:tensors` (`{packed, scales, biases}`)
    * `:deduplicate` - deduplicate unique active experts across the batch
      (default `true`)
  """
  @spec gather_experts(t(), Nx.Tensor.t() | [integer()], keyword()) ::
          {:ok, QuantizedWeight.t() | [QuantizedWeight.t()] | tuple() | [tuple()], Nx.Tensor.t()}
          | {:error, term()}
  def gather_experts(handle, expert_indices, opts \\ [])

  def gather_experts(%__MODULE__{expert_specs: nil}, _expert_indices, _opts) do
    raise ArgumentError,
          "TieredTable.gather_experts/3 requires a handle opened with TieredTable.open_experts/2"
  end

  def gather_experts(%__MODULE__{expert_specs: metas} = handle, expert_indices, opts)
      when is_list(opts) do
    opts =
      Keyword.validate!(opts,
        table: :auto,
        backend: Nx.BinaryBackend,
        format: :quantized_weight,
        deduplicate: true
      )

    table_opt = Keyword.fetch!(opts, :table)
    backend = Keyword.fetch!(opts, :backend)
    format = validate_expert_format!(Keyword.fetch!(opts, :format))
    deduplicate? = validate_bool!(Keyword.fetch!(opts, :deduplicate), :deduplicate)

    {table_indices, single?} = resolve_expert_tables!(table_opt, handle.num_tables)
    {raw_ids, idx_shape} = extract_expert_indices!(expert_indices, :gather_experts)
    num_experts = hd(metas).experts

    {fetch_ids, local_bin} =
      if deduplicate? do
        unique_ids =
          raw_ids
          |> Enum.reduce(%{}, fn eid, acc ->
            if eid >= 0 and eid < num_experts, do: Map.put(acc, eid, true), else: acc
          end)
          |> Map.keys()
          |> Enum.sort()

        id_to_local =
          unique_ids
          |> Enum.with_index()
          |> Map.new()

        remapped =
          for eid <- raw_ids, into: <<>> do
            <<Map.get(id_to_local, eid, -1)::little-signed-32>>
          end

        {unique_ids, remapped}
      else
        remapped =
          raw_ids
          |> Enum.with_index()
          |> Enum.into(<<>>, fn {eid, pos} ->
            mapped = if eid >= 0 and eid < num_experts, do: pos, else: -1
            <<mapped::little-signed-32>>
          end)

        {raw_ids, remapped}
      end

    fetch_count = length(fetch_ids)
    fetch_bin = for eid <- fetch_ids, into: <<>>, do: <<eid::little-signed-64>>

    gathered =
      Enum.reduce_while(table_indices, {:ok, []}, fn t_idx, {:ok, acc} ->
        meta = Enum.at(metas, t_idx)

        case NIF.tiered_table_gather_slabs(
               handle.ref,
               t_idx,
               fetch_bin,
               :s64,
               meta.out_features,
               true
             ) do
          {:ok, {w_bin, s_bin, b_bin}} ->
            item = build_expert_output(w_bin, s_bin, b_bin, fetch_count, meta, format, backend)
            {:cont, {:ok, [item | acc]}}

          {:error, _reason} = err ->
            {:halt, err}
        end
      end)

    case gathered do
      {:ok, items_rev} ->
        items = Enum.reverse(items_rev)
        weights = if single?, do: hd(items), else: items

        local_indices =
          local_bin
          |> Nx.from_binary({:s, 32}, backend: backend)
          |> Nx.reshape(idx_shape)

        {:ok, weights, local_indices}

      {:error, _reason} = err ->
        err
    end
  end

  @doc """
  Same as `gather_experts/3`, raising on failure.
  """
  @spec gather_experts!(t(), Nx.Tensor.t() | [integer()], keyword()) ::
          {QuantizedWeight.t() | [QuantizedWeight.t()] | tuple() | [tuple()], Nx.Tensor.t()}
  def gather_experts!(handle, expert_indices, opts \\ []) do
    case gather_experts(handle, expert_indices, opts) do
      {:ok, weights, local_indices} ->
        {weights, local_indices}

      {:error, reason} ->
        raise RuntimeError, "TieredTable.gather_experts!/3 failed: #{inspect(reason)}"
    end
  end

  @doc """
  Non-blocking background prefetch for quantized MoE expert slabs.

  Deduplicates unique valid expert IDs from `expert_indices`, sorts them
  ascending, and enqueues missing weight/scale/bias pages onto the handle's
  bounded background I/O pool (coalesced `pread` on macOS, batched `io_uring`
  on Linux). Returns `{:ok, enqueued_pages}` immediately.

  ## Options

    * `:table` - `:all` (default) or an integer table index `0..num_tables-1`
  """
  @spec prefetch_experts(t(), Nx.Tensor.t() | [integer()], keyword()) ::
          {:ok, non_neg_integer()} | {:error, term()}
  def prefetch_experts(handle, expert_indices, opts \\ [])

  def prefetch_experts(%__MODULE__{expert_specs: nil}, _expert_indices, _opts) do
    raise ArgumentError,
          "TieredTable.prefetch_experts/3 requires a handle opened with TieredTable.open_experts/2"
  end

  def prefetch_experts(%__MODULE__{expert_specs: metas} = handle, expert_indices, opts)
      when is_list(opts) do
    opts = Keyword.validate!(opts, table: :all)
    table_opt = Keyword.fetch!(opts, :table)
    {table_indices, _single?} = resolve_expert_tables!(table_opt, handle.num_tables)
    {raw_ids, _idx_shape} = extract_expert_indices!(expert_indices, :prefetch_experts)
    num_experts = hd(metas).experts

    unique_ids =
      raw_ids
      |> Enum.reduce(%{}, fn eid, acc ->
        if eid >= 0 and eid < num_experts, do: Map.put(acc, eid, true), else: acc
      end)
      |> Map.keys()
      |> Enum.sort()

    fetch_bin = for eid <- unique_ids, into: <<>>, do: <<eid::little-signed-64>>

    Enum.reduce_while(table_indices, {:ok, 0}, fn t_idx, {:ok, total} ->
      meta = Enum.at(metas, t_idx)

      case NIF.tiered_table_prefetch_slabs(
             handle.ref,
             t_idx,
             fetch_bin,
             :s64,
             meta.out_features,
             true
           ) do
        {:ok, enq} -> {:cont, {:ok, total + enq}}
        {:error, _reason} = err -> {:halt, err}
      end
    end)
  end

  @doc """
  Allocates reusable zero-copy GPU `QuantizedWeight` slot buffers sized for
  `max_experts` experts per table, for direct-to-GPU slab gathering and
  asynchronous GPU/NVMe overlap.

  ## Options

    * `:table` - `:auto` (default), `:all`, or an integer table index
    * `:device_id` - GPU device index (default `0`)
  """
  @spec allocate_expert_slots(t(), pos_integer(), keyword()) ::
          {:ok, QuantizedWeight.t() | [QuantizedWeight.t()]}
  def allocate_expert_slots(handle, max_experts, opts \\ [])

  def allocate_expert_slots(%__MODULE__{expert_specs: nil}, _max_experts, _opts) do
    raise ArgumentError,
          "TieredTable.allocate_expert_slots/3 requires a handle opened with TieredTable.open_experts/2"
  end

  def allocate_expert_slots(%__MODULE__{expert_specs: metas} = handle, max_experts, opts)
      when is_integer(max_experts) and max_experts > 0 and is_list(opts) do
    opts = Keyword.validate!(opts, table: :auto, device_id: 0)
    table_opt = Keyword.fetch!(opts, :table)
    device_id = Keyword.fetch!(opts, :device_id)
    {table_indices, single?} = resolve_expert_tables!(table_opt, handle.num_tables)
    backend = {Backend, device: :gpu, device_id: device_id}

    items =
      Enum.map(table_indices, fn t_idx ->
        meta = Enum.at(metas, t_idx)
        pack_factor = div(32, meta.bits)
        k_words = div(meta.in_features, pack_factor)
        k_groups = div(meta.in_features, meta.group_size)
        elem_bytes = if meta.type == {:f, 32}, do: 4, else: 2

        w_bytes = max_experts * meta.out_features * k_words * 4
        sb_bytes = max_experts * meta.out_features * k_groups * elem_bytes

        packed =
          :binary.copy(<<0>>, w_bytes)
          |> Nx.from_binary({:u, 32}, backend: backend)
          |> Nx.reshape({max_experts, meta.out_features, k_words})

        scales =
          :binary.copy(<<0>>, sb_bytes)
          |> Nx.from_binary(meta.type, backend: backend)
          |> Nx.reshape({max_experts, meta.out_features, k_groups})

        biases =
          if meta.mode == :affine do
            :binary.copy(<<0>>, sb_bytes)
            |> Nx.from_binary(meta.type, backend: backend)
            |> Nx.reshape({max_experts, meta.out_features, k_groups})
          else
            nil
          end

        Quantization.new(packed, scales, biases,
          bits: meta.bits,
          group_size: meta.group_size,
          mode: meta.mode
        )
      end)

    {:ok, if(single?, do: hd(items), else: items)}
  end

  @doc """
  Same as `allocate_expert_slots/3`, raising on failure.
  """
  @spec allocate_expert_slots!(t(), pos_integer(), keyword()) ::
          QuantizedWeight.t() | [QuantizedWeight.t()]
  def allocate_expert_slots!(handle, max_experts, opts \\ []) do
    {:ok, slots} = allocate_expert_slots(handle, max_experts, opts)
    slots
  end

  @doc """
  Classifies active experts in `expert_indices` into SLRU-resident (`:resident`)
  and cold-on-storage (`:missing`) subsets without issuing any disk I/O.

  Returns `{:ok, split}` with:

    * `:unique_ids` - sorted unique valid expert IDs across `expert_indices`
    * `:resident_ids` - sorted unique expert IDs fully cached in SLRU
    * `:missing_ids` - sorted unique expert IDs with at least one cold page
    * `:resident_local_indices` - `:s32` tensor mapping resident slots to `0..U_res-1`
      and missing/OOB slots to `-1`
    * `:missing_local_indices` - `:s32` tensor mapping missing slots to `0..U_miss-1`
      and resident/OOB slots to `-1`

  ## Options

    * `:table` - `:all` (default), `:auto`, or an integer table index
    * `:backend` - target `Nx` backend for local index tensors (default `Nx.BinaryBackend`)
  """
  @spec classify_experts(t(), Nx.Tensor.t() | [integer()], keyword()) ::
          {:ok,
           %{
             unique_ids: [non_neg_integer()],
             resident_ids: [non_neg_integer()],
             missing_ids: [non_neg_integer()],
             resident_local_indices: Nx.Tensor.t(),
             missing_local_indices: Nx.Tensor.t()
           }}
          | {:error, term()}
  def classify_experts(handle, expert_indices, opts \\ [])

  def classify_experts(%__MODULE__{expert_specs: nil}, _expert_indices, _opts) do
    raise ArgumentError,
          "TieredTable.classify_experts/3 requires a handle opened with TieredTable.open_experts/2"
  end

  def classify_experts(%__MODULE__{expert_specs: metas} = handle, expert_indices, opts)
      when is_list(opts) do
    opts = Keyword.validate!(opts, table: :all, backend: Nx.BinaryBackend)
    table_opt = Keyword.fetch!(opts, :table)
    backend = Keyword.fetch!(opts, :backend)
    {table_indices, _single?} = resolve_expert_tables!(table_opt, handle.num_tables)
    {raw_ids, idx_shape} = extract_expert_indices!(expert_indices, :classify_experts)
    num_experts = hd(metas).experts

    unique_ids =
      raw_ids
      |> Enum.reduce(%{}, fn eid, acc ->
        if eid >= 0 and eid < num_experts, do: Map.put(acc, eid, true), else: acc
      end)
      |> Map.keys()
      |> Enum.sort()

    {tbl_bin, rows_bin} = pack_table_specs(table_indices, metas)
    eid_bin = for eid <- unique_ids, into: <<>>, do: <<eid::little-signed-64>>

    case NIF.tiered_table_classify_slabs(handle.ref, tbl_bin, eid_bin, rows_bin) do
      {:ok, mask_bin} ->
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

        resident_ids = Enum.reverse(res_rev)
        missing_ids = Enum.reverse(miss_rev)

        res_map = resident_ids |> Enum.with_index() |> Map.new()
        miss_map = missing_ids |> Enum.with_index() |> Map.new()

        res_local_bin =
          for eid <- raw_ids, into: <<>>, do: <<Map.get(res_map, eid, -1)::little-signed-32>>

        miss_local_bin =
          for eid <- raw_ids, into: <<>>, do: <<Map.get(miss_map, eid, -1)::little-signed-32>>

        res_local =
          res_local_bin |> Nx.from_binary({:s, 32}, backend: backend) |> Nx.reshape(idx_shape)

        miss_local =
          miss_local_bin |> Nx.from_binary({:s, 32}, backend: backend) |> Nx.reshape(idx_shape)

        {:ok,
         %{
           unique_ids: unique_ids,
           resident_ids: resident_ids,
           missing_ids: missing_ids,
           resident_local_indices: res_local,
           missing_local_indices: miss_local
         }}

      {:error, _reason} = err ->
        err
    end
  end

  @doc """
  Asynchronously gathers quantized expert slabs for `expert_indices` directly
  into pre-allocated unified-memory GPU `QuantizedWeight` slot buffers
  `dst_weights`, signaling `event` to `signal_val` upon completion of the last
  cold storage read.

  Already SLRU-resident pages are copied immediately; missing pages are fetched
  in parallel via `16 KiB`-aligned `F_NOCACHE` / `O_DIRECT` coalesced reads on
  the handle's I/O threadpool without blocking the caller.

  Returns `{:ok, ticket, local_indices}` where `ticket` can be polled with
  `async_done?/1` or synchronized with `await_async/1`.

  ## Options

    * `:table` - `:auto` (default), `:all`, or an integer table index
    * `:backend` - target `Nx` backend for `local_indices` (default `Nx.BinaryBackend`)
    * `:deduplicate` - deduplicate unique active experts (default `true`)
  """
  @spec gather_experts_async(
          t(),
          Nx.Tensor.t() | [integer()],
          QuantizedWeight.t() | [QuantizedWeight.t()],
          reference() | nil,
          non_neg_integer(),
          keyword()
        ) :: {:ok, reference(), Nx.Tensor.t()} | {:error, term()}
  def gather_experts_async(
        handle,
        expert_indices,
        dst_weights,
        event \\ nil,
        signal_val \\ 0,
        opts \\ []
      )

  def gather_experts_async(
        %__MODULE__{expert_specs: nil},
        _expert_indices,
        _dst_weights,
        _event,
        _signal_val,
        _opts
      ) do
    raise ArgumentError,
          "TieredTable.gather_experts_async/6 requires a handle opened with TieredTable.open_experts/2"
  end

  def gather_experts_async(
        %__MODULE__{expert_specs: metas} = handle,
        expert_indices,
        dst_weights,
        event,
        signal_val,
        opts
      )
      when (is_nil(event) or is_reference(event)) and is_integer(signal_val) and signal_val >= 0 and
             is_list(opts) do
    opts =
      Keyword.validate!(opts,
        table: :auto,
        backend: Nx.BinaryBackend,
        deduplicate: true
      )

    table_opt = Keyword.fetch!(opts, :table)
    backend = Keyword.fetch!(opts, :backend)
    deduplicate? = validate_bool!(Keyword.fetch!(opts, :deduplicate), :deduplicate)

    {table_indices, single?} = resolve_expert_tables!(table_opt, handle.num_tables)

    dst_list =
      if single? and match?(%QuantizedWeight{}, dst_weights) do
        [dst_weights]
      else
        List.wrap(dst_weights)
      end

    if length(dst_list) != length(table_indices) do
      raise ArgumentError,
            "TieredTable.gather_experts_async/6 expected #{length(table_indices)} destination QuantizedWeight(s), got #{length(dst_list)}"
    end

    {raw_ids, idx_shape} = extract_expert_indices!(expert_indices, :gather_experts_async)
    num_experts = hd(metas).experts

    {fetch_ids, local_bin} =
      if deduplicate? do
        unique_ids =
          raw_ids
          |> Enum.reduce(%{}, fn eid, acc ->
            if eid >= 0 and eid < num_experts, do: Map.put(acc, eid, true), else: acc
          end)
          |> Map.keys()
          |> Enum.sort()

        id_to_local = unique_ids |> Enum.with_index() |> Map.new()

        remapped =
          for eid <- raw_ids, into: <<>>, do: <<Map.get(id_to_local, eid, -1)::little-signed-32>>

        {unique_ids, remapped}
      else
        remapped =
          raw_ids
          |> Enum.with_index()
          |> Enum.into(<<>>, fn {eid, pos} ->
            mapped = if eid >= 0 and eid < num_experts, do: pos, else: -1
            <<mapped::little-signed-32>>
          end)

        {raw_ids, remapped}
      end

    {tbl_bin, rows_bin} = pack_table_specs(table_indices, metas)
    eid_bin = for eid <- fetch_ids, into: <<>>, do: <<eid::little-signed-64>>
    dst_bufs = extract_dst_gpu_bufs!(dst_list, table_indices, metas)

    case NIF.tiered_table_gather_slabs_gpu_async(
           handle.ref,
           tbl_bin,
           eid_bin,
           rows_bin,
           dst_bufs,
           event,
           signal_val
         ) do
      {:ok, ticket} ->
        local_indices =
          local_bin
          |> Nx.from_binary({:s, 32}, backend: backend)
          |> Nx.reshape(idx_shape)

        {:ok, ticket, local_indices}

      {:error, _reason} = err ->
        err
    end
  end

  @doc """
  Synchronously gathers quantized expert slabs directly into pre-allocated
  unified-memory GPU `QuantizedWeight` slot buffers `dst_weights`.
  """
  @spec gather_experts_into_gpu(
          t(),
          Nx.Tensor.t() | [integer()],
          QuantizedWeight.t() | [QuantizedWeight.t()],
          keyword()
        ) :: {:ok, Nx.Tensor.t()} | {:error, term()}
  def gather_experts_into_gpu(handle, expert_indices, dst_weights, opts \\ []) do
    with {:ok, ticket, local_indices} <-
           gather_experts_async(handle, expert_indices, dst_weights, nil, 0, opts),
         :ok <- await_async(ticket) do
      {:ok, local_indices}
    end
  end

  @doc """
  Lock-free check returning `true` once an asynchronous gather `ticket` has
  completed all storage reads and cache commits.
  """
  @spec async_done?(reference()) :: boolean()
  def async_done?(ticket) when is_reference(ticket) do
    NIF.tiered_table_async_done(ticket)
  end

  @doc """
  Waits for an asynchronous gather `ticket` to complete and surfaces any I/O
  error encountered by the background workers.
  """
  @spec await_async(reference()) :: :ok | {:error, term()}
  def await_async(ticket) when is_reference(ticket) do
    NIF.tiered_table_async_wait(ticket)
  end

  @doc """
  Returns live host-cache and I/O statistics for `handle`:
  `%{cache_bytes, capacity_bytes, hits, misses, disk_read_bytes, open_fds,
  prefetches, protected_bytes, probationary_bytes, io_uring_enabled, io_uring_reads}`.
  """
  @spec stats(t()) :: stats()
  def stats(%__MODULE__{ref: ref}) do
    NIF.tiered_table_stats(ref)
  end

  @doc """
  Closes all backing file descriptors and releases the host LRU cache pool.
  Idempotent; safe to call multiple times.
  """
  @spec close(t()) :: :ok
  def close(%__MODULE__{ref: ref}) do
    NIF.tiered_table_close(ref)
  end

  ## Validation & Helpers

  defp validate_table_spec!(spec, idx) when is_map(spec) do
    default_path = Map.get(spec, :path)
    w_path = Map.get(spec, :w_path, default_path)
    s_path = Map.get(spec, :s_path, default_path)
    mode = Map.get(spec, :mode)

    unless mode in @valid_modes do
      raise ArgumentError,
            "TieredTable.open/2 table #{idx} :mode must be :affine or :symmetric, got #{inspect(mode)}"
    end

    validate_path!(w_path, idx, :w_path)
    validate_path!(s_path, idx, :s_path)

    w_offset = validate_non_neg_int!(Map.get(spec, :w_offset), idx, :w_offset)
    s_offset = validate_non_neg_int!(Map.get(spec, :s_offset), idx, :s_offset)

    {b_path, b_offset} =
      case mode do
        :affine ->
          bp = Map.get(spec, :b_path, default_path)
          validate_path!(bp, idx, :b_path)
          bo = validate_non_neg_int!(Map.get(spec, :b_offset), idx, :b_offset)
          {bp, bo}

        :symmetric ->
          raw_bo = Map.get(spec, :b_offset)
          raw_bp = Map.get(spec, :b_path)

          if raw_bo != nil do
            raise ArgumentError,
                  "TieredTable.open/2 table #{idx} :b_offset must be nil for :symmetric mode, got #{inspect(raw_bo)}"
          end

          if raw_bp != nil do
            raise ArgumentError,
                  "TieredTable.open/2 table #{idx} :b_path must be nil for :symmetric mode, got #{inspect(raw_bp)}"
          end

          {nil, nil}
      end

    rows = validate_non_neg_int!(Map.get(spec, :rows), idx, :rows)
    dim = Map.get(spec, :dim)
    bits = Map.get(spec, :bits)
    group_size = Map.get(spec, :group_size)

    unless bits in @valid_bits do
      raise ArgumentError,
            "TieredTable.open/2 table #{idx} :bits must be 4 or 8, got #{inspect(bits)}"
    end

    unless group_size in @valid_group_sizes do
      raise ArgumentError,
            "TieredTable.open/2 table #{idx} :group_size must be 32, 64, or 128, got #{inspect(group_size)}"
    end

    unless is_integer(dim) and dim > 0 and rem(dim, group_size) == 0 do
      raise ArgumentError,
            "TieredTable.open/2 table #{idx} :dim must be a positive multiple of group_size (#{group_size}), got #{inspect(dim)}"
    end

    {norm_type, type_atom} = normalize_output_type!(Map.get(spec, :type), idx)

    tuple =
      {w_path, w_offset, s_path, s_offset, b_path, b_offset, rows, dim, bits, group_size, mode,
       type_atom}

    {tuple, dim, norm_type}
  end

  defp validate_table_spec!(other, idx) do
    raise ArgumentError,
          "TieredTable.open/2 table #{idx} must be a map, got #{inspect(other)}"
  end

  defp validate_path!(path, idx, field) do
    unless is_binary(path) and byte_size(path) > 0 and not String.contains?(path, <<0>>) do
      raise ArgumentError,
            "TieredTable.open/2 table #{idx} #{field} must be a non-empty path binary without NUL bytes, got #{inspect(path)}"
    end
  end

  defp validate_non_neg_int!(val, idx, field) do
    unless is_integer(val) and val >= 0 do
      raise ArgumentError,
            "TieredTable.open/2 table #{idx} #{field} must be a non-negative integer, got #{inspect(val)}"
    end

    val
  end

  defp normalize_output_type!(type, idx) do
    case type do
      t when t in [:bf16, {:bf, 16}] ->
        {{:bf, 16}, :bf16}

      t when t in [:f16, {:f, 16}] ->
        {{:f, 16}, :f16}

      other ->
        raise ArgumentError,
              "TieredTable.open/2 table #{idx} :type must be :bf16 or :f16, got #{inspect(other)}"
    end
  end

  defp normalize_index_type!(type) do
    case type do
      t when t in [:s32, {:s, 32}] ->
        :s32

      t when t in [:u32, {:u, 32}] ->
        :u32

      t when t in [:s64, {:s, 64}] ->
        :s64

      other ->
        raise ArgumentError,
              "TieredTable.gather_rows/3 requires :s32, :u32, or :s64 indices, got #{inspect(other)}"
    end
  end

  defp validate_bool!(val, _opt) when is_boolean(val), do: val

  defp validate_bool!(val, opt) do
    raise ArgumentError,
          "TieredTable.gather_rows/3 :#{opt} must be a boolean, got #{inspect(val)}"
  end

  defp validate_format!(fmt) when fmt in [:tensor, :binary], do: fmt

  defp validate_format!(other) do
    raise ArgumentError,
          "TieredTable.gather_rows/3 :format must be :tensor or :binary, got #{inspect(other)}"
  end

  defp resolve_binary_output_shape!(nil, n_tok, _num_tables, total_dim) do
    {n_tok, total_dim}
  end

  defp resolve_binary_output_shape!(shape, n_tok, num_tables, total_dim) when is_tuple(shape) do
    rank = tuple_size(shape)

    if rank < 1 or elem(shape, rank - 1) != num_tables do
      raise ArgumentError,
            "TieredTable.gather_rows/3 :shape must end with num_tables (#{num_tables}), got #{inspect(shape)}"
    end

    lead_dims = shape |> Tuple.to_list() |> Enum.drop(-1)

    if not Enum.all?(lead_dims, &(is_integer(&1) and &1 >= 0)) or
         Enum.reduce(lead_dims, 1, &(&1 * &2)) != n_tok do
      raise ArgumentError,
            "TieredTable.gather_rows/3 :shape #{inspect(shape)} does not match #{n_tok} token row(s)"
    end

    List.to_tuple(lead_dims ++ [total_dim])
  end

  defp resolve_binary_output_shape!(other, _n_tok, _num_tables, _total_dim) do
    raise ArgumentError,
          "TieredTable.gather_rows/3 :shape must be nil or a tuple, got #{inspect(other)}"
  end

  defp encode_page_specs!(pages, num_tables) do
    pages
    |> Enum.reduce([], fn
      page_idx, acc when is_integer(page_idx) and page_idx >= 0 ->
        [<<0::little-unsigned-32, page_idx::little-unsigned-64>> | acc]

      {table_idx, page_idx}, acc
      when is_integer(table_idx) and table_idx >= 0 and table_idx < num_tables and
             is_integer(page_idx) and page_idx >= 0 ->
        [<<table_idx::little-unsigned-32, page_idx::little-unsigned-64>> | acc]

      {table_idx, start_page, count}, acc
      when is_integer(table_idx) and table_idx >= 0 and table_idx < num_tables and
             is_integer(start_page) and start_page >= 0 and is_integer(count) and count >= 0 ->
        if count == 0 do
          acc
        else
          # Cap expansion to the NIF batch limit to avoid unbounded allocations on huge ranges.
          capped = min(count, 256)

          chunk =
            for off <- 0..(capped - 1), into: <<>> do
              <<table_idx::little-unsigned-32, start_page + off::little-unsigned-64>>
            end

          [chunk | acc]
        end

      other, _acc ->
        raise ArgumentError,
              "TieredTable.prefetch_pages/3 invalid page spec #{inspect(other)} for num_tables=#{num_tables}"
    end)
    |> Enum.reverse()
    |> IO.iodata_to_binary()
  end

  defp build_output_tensor(out_bin, type, out_shape, Nx.BinaryBackend) do
    out_bin
    |> Nx.from_binary(type, backend: Nx.BinaryBackend)
    |> Nx.reshape(out_shape)
  end

  defp build_output_tensor(out_bin, type, out_shape, backend) do
    out_bin
    |> Nx.from_binary(type, backend: backend)
    |> Nx.reshape(out_shape)
  end

  defp validate_expert_spec!(spec, idx) when is_map(spec) do
    default_path = Map.get(spec, :path)
    w_path = Map.get(spec, :w_path, default_path)
    s_path = Map.get(spec, :s_path, default_path)
    mode = Map.get(spec, :mode)

    unless mode in @valid_modes do
      raise ArgumentError,
            "TieredTable.open_experts/2 table #{idx} :mode must be :affine or :symmetric, got #{inspect(mode)}"
    end

    validate_path!(w_path, idx, :w_path)
    validate_path!(s_path, idx, :s_path)

    w_offset = validate_non_neg_int!(Map.get(spec, :w_offset), idx, :w_offset)
    s_offset = validate_non_neg_int!(Map.get(spec, :s_offset), idx, :s_offset)

    {b_path, b_offset} =
      case mode do
        :affine ->
          bp = Map.get(spec, :b_path, default_path)
          validate_path!(bp, idx, :b_path)
          bo = validate_non_neg_int!(Map.get(spec, :b_offset), idx, :b_offset)
          {bp, bo}

        :symmetric ->
          raw_bo = Map.get(spec, :b_offset)
          raw_bp = Map.get(spec, :b_path)

          if raw_bo != nil do
            raise ArgumentError,
                  "TieredTable.open_experts/2 table #{idx} :b_offset must be nil for :symmetric mode, got #{inspect(raw_bo)}"
          end

          if raw_bp != nil do
            raise ArgumentError,
                  "TieredTable.open_experts/2 table #{idx} :b_path must be nil for :symmetric mode, got #{inspect(raw_bp)}"
          end

          {nil, nil}
      end

    experts = Map.get(spec, :experts)
    out_features = Map.get(spec, :out_features)
    in_features = Map.get(spec, :in_features)
    bits = Map.get(spec, :bits)
    group_size = Map.get(spec, :group_size)

    unless is_integer(experts) and experts > 0 do
      raise ArgumentError,
            "TieredTable.open_experts/2 table #{idx} :experts must be a positive integer, got #{inspect(experts)}"
    end

    unless is_integer(out_features) and out_features > 0 do
      raise ArgumentError,
            "TieredTable.open_experts/2 table #{idx} :out_features must be a positive integer, got #{inspect(out_features)}"
    end

    unless bits in @valid_bits do
      raise ArgumentError,
            "TieredTable.open_experts/2 table #{idx} :bits must be 4 or 8, got #{inspect(bits)}"
    end

    unless group_size in @valid_group_sizes do
      raise ArgumentError,
            "TieredTable.open_experts/2 table #{idx} :group_size must be 32, 64, or 128, got #{inspect(group_size)}"
    end

    unless is_integer(in_features) and in_features > 0 and rem(in_features, group_size) == 0 do
      raise ArgumentError,
            "TieredTable.open_experts/2 table #{idx} :in_features must be a positive multiple of group_size (#{group_size}), got #{inspect(in_features)}"
    end

    {norm_type, type_atom} = normalize_expert_type!(Map.get(spec, :type), idx)
    total_rows = experts * out_features

    tuple =
      {w_path, w_offset, s_path, s_offset, b_path, b_offset, total_rows, in_features, bits,
       group_size, mode, type_atom}

    meta = %{
      experts: experts,
      out_features: out_features,
      in_features: in_features,
      bits: bits,
      group_size: group_size,
      mode: mode,
      type: norm_type
    }

    {tuple, meta}
  end

  defp validate_expert_spec!(other, idx) do
    raise ArgumentError,
          "TieredTable.open_experts/2 table #{idx} must be a map, got #{inspect(other)}"
  end

  defp normalize_expert_type!(type, idx) do
    case type do
      t when t in [:bf16, {:bf, 16}] ->
        {{:bf, 16}, :bf16}

      t when t in [:f16, {:f, 16}] ->
        {{:f, 16}, :f16}

      t when t in [:f32, {:f, 32}] ->
        {{:f, 32}, :f32}

      other ->
        raise ArgumentError,
              "TieredTable.open_experts/2 table #{idx} :type must be :bf16, :f16, or :f32, got #{inspect(other)}"
    end
  end

  defp validate_expert_format!(fmt) when fmt in [:quantized_weight, :tensors], do: fmt

  defp validate_expert_format!(other) do
    raise ArgumentError,
          "TieredTable.gather_experts/3 :format must be :quantized_weight or :tensors, got #{inspect(other)}"
  end

  defp resolve_expert_tables!(:auto, 1), do: {[0], true}
  defp resolve_expert_tables!(:auto, n), do: {Enum.to_list(0..(n - 1)), false}
  defp resolve_expert_tables!(:all, n), do: {Enum.to_list(0..(n - 1)), false}

  defp resolve_expert_tables!(idx, n) when is_integer(idx) and idx >= 0 and idx < n do
    {[idx], true}
  end

  defp resolve_expert_tables!(other, n) do
    raise ArgumentError,
          "TieredTable expert :table must be :auto, :all, or an integer in 0..#{n - 1}, got #{inspect(other)}"
  end

  defp extract_expert_indices!(%Nx.Tensor{} = tensor, fun_name) do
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

  defp extract_expert_indices!(list, fun_name) when is_list(list) do
    unless Enum.all?(list, &is_integer/1) do
      raise ArgumentError,
            "TieredTable.#{fun_name}/3 list expert_indices must contain only integers"
    end

    {list, {length(list)}}
  end

  defp extract_expert_indices!(other, fun_name) do
    raise ArgumentError,
          "TieredTable.#{fun_name}/3 expects an Nx.Tensor or list of integers, got #{inspect(other)}"
  end

  defp pack_table_specs(table_indices, metas) do
    tbl_bin = for t_idx <- table_indices, into: <<>>, do: <<t_idx::little-unsigned-32>>

    rows_bin =
      for t_idx <- table_indices, into: <<>> do
        <<Enum.at(metas, t_idx).out_features::little-unsigned-64>>
      end

    {tbl_bin, rows_bin}
  end

  defp extract_dst_gpu_bufs!(dst_list, table_indices, metas) do
    Enum.zip(dst_list, table_indices)
    |> Enum.map(fn {%QuantizedWeight{} = qw, t_idx} ->
      meta = Enum.at(metas, t_idx)
      w_ref = extract_gpu_ref!(qw.packed, :packed)
      s_ref = extract_gpu_ref!(qw.scales, :scales)

      b_ref =
        if meta.mode == :affine do
          extract_gpu_ref!(qw.biases, :biases)
        else
          if qw.biases != nil do
            raise ArgumentError,
                  "TieredTable.gather_experts_async/6 table #{t_idx} is :symmetric and requires nil biases"
          end

          nil
        end

      {w_ref, s_ref, b_ref}
    end)
  end

  defp extract_gpu_ref!(%Nx.Tensor{data: %Backend{device: :gpu, ref: ref}}, _field)
       when is_reference(ref) do
    ref
  end

  defp extract_gpu_ref!(other, field) do
    raise ArgumentError,
          "TieredTable.gather_experts_async/6 destination :#{field} must be a GPU tensor on DarkFlameMaster.Backend, got #{inspect(other)}"
  end

  defp build_expert_output(w_bin, s_bin, b_bin, fetch_count, meta, format, backend) do
    pack_factor = div(32, meta.bits)
    k_words = div(meta.in_features, pack_factor)
    k_groups = div(meta.in_features, meta.group_size)
    elem_bytes = if meta.type == {:f, 32}, do: 4, else: 2

    {eff_count, eff_w, eff_s, eff_b} =
      if fetch_count == 0 do
        z_w = :binary.copy(<<0>>, meta.out_features * k_words * 4)
        z_sb = :binary.copy(<<0>>, meta.out_features * k_groups * elem_bytes)
        z_b = if meta.mode == :affine, do: z_sb, else: nil
        {1, z_w, z_sb, z_b}
      else
        {fetch_count, w_bin, s_bin, b_bin}
      end

    packed =
      eff_w
      |> Nx.from_binary({:u, 32}, backend: backend)
      |> Nx.reshape({eff_count, meta.out_features, k_words})

    scales =
      eff_s
      |> Nx.from_binary(meta.type, backend: backend)
      |> Nx.reshape({eff_count, meta.out_features, k_groups})

    biases =
      if eff_b != nil do
        eff_b
        |> Nx.from_binary(meta.type, backend: backend)
        |> Nx.reshape({eff_count, meta.out_features, k_groups})
      else
        nil
      end

    case format do
      :tensors ->
        {packed, scales, biases}

      :quantized_weight ->
        Quantization.new(packed, scales, biases,
          bits: meta.bits,
          group_size: meta.group_size,
          mode: meta.mode
        )
    end
  end
end
