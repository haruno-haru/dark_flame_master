defmodule DarkFlameMaster.MemoryPolicy.ModelFootprint do
  @moduledoc """
  Model-agnostic, header-only memory footprint description consumed by
  `DarkFlameMaster.MemoryPolicy.FitPlanner`.
  """

  @type t :: %__MODULE__{
          model_name: String.t(),
          num_layers: non_neg_integer(),
          non_expert_weight_bytes: non_neg_integer(),
          ple_weight_bytes: non_neg_integer(),
          ple_requires_offload?: boolean(),
          moe_layer_bytes: %{optional(non_neg_integer()) => non_neg_integer()},
          superblock_groups: [[non_neg_integer()]],
          moe_slot_overhead_fn: (pos_integer() -> non_neg_integer()),
          shortlist_bytes: non_neg_integer(),
          shortlist_supported?: boolean(),
          fixed_state_bytes: non_neg_integer(),
          kv_bytes_per_token_fn: (:bf16 | :f16 -> non_neg_integer()),
          speculative_tape_bytes: non_neg_integer(),
          prefill_scratch_fn: (pos_integer() -> non_neg_integer()),
          default_max_seq: pos_integer(),
          default_kv_dtype: :bf16 | :f16,
          min_max_seq: pos_integer()
        }

  defstruct model_name: "model",
            num_layers: 0,
            non_expert_weight_bytes: 0,
            ple_weight_bytes: 0,
            ple_requires_offload?: false,
            moe_layer_bytes: %{},
            superblock_groups: [],
            moe_slot_overhead_fn: nil,
            shortlist_bytes: 0,
            shortlist_supported?: false,
            fixed_state_bytes: 0,
            kv_bytes_per_token_fn: nil,
            speculative_tape_bytes: 0,
            prefill_scratch_fn: nil,
            default_max_seq: 2048,
            default_kv_dtype: :bf16,
            min_max_seq: 128

  @spec new(keyword() | map()) :: t()
  def new(attrs \\ [])
  def new(attrs) when is_list(attrs), do: attrs |> Map.new() |> new()

  def new(attrs) when is_map(attrs) do
    base = struct!(__MODULE__, attrs)

    moe_map =
      case base.moe_layer_bytes do
        m when is_map(m) -> m
        list when is_list(list) -> list |> Enum.with_index() |> Map.new(fn {b, i} -> {i, b} end)
        other -> raise ArgumentError, "invalid :moe_layer_bytes #{inspect(other)}"
      end

    sorted_ids = moe_map |> Map.keys() |> Enum.sort()

    groups =
      case base.superblock_groups do
        [] -> Enum.map(sorted_ids, &[&1])
        gs when is_list(gs) -> gs
        other -> raise ArgumentError, "invalid :superblock_groups #{inspect(other)}"
      end

    num_layers =
      cond do
        base.num_layers > 0 -> base.num_layers
        sorted_ids == [] -> 0
        true -> List.last(sorted_ids) + 1
      end

    %{
      base
      | num_layers: num_layers,
        moe_layer_bytes: moe_map,
        superblock_groups: groups,
        moe_slot_overhead_fn: base.moe_slot_overhead_fn || fn _ -> 0 end,
        kv_bytes_per_token_fn: base.kv_bytes_per_token_fn || fn _ -> 0 end,
        prefill_scratch_fn: base.prefill_scratch_fn || fn _ -> 0 end
    }
  end

  @spec total_weight_bytes(t()) :: non_neg_integer()
  def total_weight_bytes(%__MODULE__{} = fp) do
    fp.non_expert_weight_bytes + fp.ple_weight_bytes + Enum.sum(Map.values(fp.moe_layer_bytes))
  end
end

defmodule DarkFlameMaster.MemoryPolicy.ExecutionPlan do
  @moduledoc """
  Validated pre-flight execution plan produced by
  `DarkFlameMaster.MemoryPolicy.FitPlanner.plan/2` before allocating GPU buffers.
  """

  alias DarkFlameMaster.MemoryPolicy
  alias DarkFlameMaster.MemoryPolicy.ModelFootprint

  @type placement :: :resident | :ple_offload | :partial_moe_offload | :full_moe_offload

  @type t :: %__MODULE__{
          policy: MemoryPolicy.t(),
          footprint: ModelFootprint.t(),
          placement: placement(),
          ple_offload?: boolean(),
          ple_cache_mib: non_neg_integer(),
          expert_offload_layers: [non_neg_integer()],
          expert_cache_mib: non_neg_integer(),
          expert_io_threads: non_neg_integer(),
          lm_head_shortlist: :off | :q2_top64 | :q2_top32,
          prefill_chunk_size: pos_integer(),
          max_seq: pos_integer(),
          kv_dtype: :bf16 | :f16,
          prefault_weights?: boolean(),
          gpu_memory_limit_bytes: non_neg_integer(),
          gpu_cache_limit_bytes: non_neg_integer(),
          residency_cap_bytes: non_neg_integer() | nil,
          scratch_cap_bytes: non_neg_integer() | nil,
          headroom_bytes: non_neg_integer(),
          gpu_weights_bytes: non_neg_integer(),
          gpu_shortlist_bytes: non_neg_integer(),
          gpu_kv_bytes: non_neg_integer(),
          gpu_state_bytes: non_neg_integer(),
          gpu_speculative_bytes: non_neg_integer(),
          gpu_expert_slots_bytes: non_neg_integer(),
          gpu_scratch_bytes: non_neg_integer(),
          gpu_pool_bytes: non_neg_integer(),
          total_gpu_bytes: non_neg_integer(),
          host_ple_cache_bytes: non_neg_integer(),
          host_expert_cache_bytes: non_neg_integer(),
          total_host_cache_bytes: non_neg_integer(),
          total_committed_bytes: non_neg_integer(),
          effective_vram_budget_bytes: non_neg_integer() | :unlimited,
          effective_host_budget_bytes: non_neg_integer() | :unlimited,
          effective_total_budget_bytes: non_neg_integer() | :unlimited | nil,
          surplus_vram_bytes: integer() | :unlimited,
          surplus_host_bytes: integer() | :unlimited,
          surplus_total_bytes: integer() | :unlimited,
          relaxations: [String.t()],
          warnings: [String.t()]
        }

  defstruct [
    :policy,
    :footprint,
    placement: :resident,
    ple_offload?: false,
    ple_cache_mib: 0,
    expert_offload_layers: [],
    expert_cache_mib: 0,
    expert_io_threads: 2,
    lm_head_shortlist: :off,
    prefill_chunk_size: 1024,
    max_seq: 2048,
    kv_dtype: :bf16,
    prefault_weights?: true,
    gpu_memory_limit_bytes: 0,
    gpu_cache_limit_bytes: 0,
    residency_cap_bytes: nil,
    scratch_cap_bytes: nil,
    headroom_bytes: 0,
    gpu_weights_bytes: 0,
    gpu_shortlist_bytes: 0,
    gpu_kv_bytes: 0,
    gpu_state_bytes: 0,
    gpu_speculative_bytes: 0,
    gpu_expert_slots_bytes: 0,
    gpu_scratch_bytes: 0,
    gpu_pool_bytes: 0,
    total_gpu_bytes: 0,
    host_ple_cache_bytes: 0,
    host_expert_cache_bytes: 0,
    total_host_cache_bytes: 0,
    total_committed_bytes: 0,
    effective_vram_budget_bytes: :unlimited,
    effective_host_budget_bytes: :unlimited,
    effective_total_budget_bytes: nil,
    surplus_vram_bytes: :unlimited,
    surplus_host_bytes: :unlimited,
    surplus_total_bytes: :unlimited,
    relaxations: [],
    warnings: []
  ]
end

defmodule DarkFlameMaster.MemoryPolicy.FitError do
  @moduledoc """
  Fail-closed pre-flight error returned or raised when a model cannot fit within
  the resolved `%MemoryPolicy{}` envelope even after allowed relaxations.
  """

  defexception [
    :reason,
    :budget_bytes,
    :required_bytes,
    :deficit_bytes,
    :breakdown,
    :suggestions,
    :message
  ]

  @type t :: %__MODULE__{
          reason:
            :exceeds_total_budget
            | :exceeds_vram_budget
            | :exceeds_host_ram_budget
            | :ple_requires_offload
            | :pinned_overrides_exceed_budget,
          budget_bytes: non_neg_integer() | :unlimited | nil,
          required_bytes: non_neg_integer(),
          deficit_bytes: non_neg_integer(),
          breakdown: map(),
          suggestions: [String.t()],
          message: String.t()
        }
end
