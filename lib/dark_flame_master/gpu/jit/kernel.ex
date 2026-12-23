defmodule DarkFlameMaster.GPU.JIT.Kernel do
  @moduledoc false

  alias DarkFlameMaster.GPU.JIT.KernelSig

  @enforce_keys [:backend, :key, :key_tag, :source, :entry, :sig]
  defstruct [
    :backend,
    :key,
    :key_tag,
    :source,
    :entry,
    :entry_inplace,
    :sig,
    :desc_bin,
    :params_layout,
    :grid_spec,
    tg: {256, 1, 1},
    meta: %{}
  ]

  @type t :: %__MODULE__{
          backend: atom(),
          key: binary(),
          key_tag: pos_integer(),
          source: binary(),
          entry: binary(),
          entry_inplace: binary() | nil,
          sig: KernelSig.t(),
          desc_bin: binary() | nil,
          params_layout: term(),
          grid_spec: term(),
          tg: {pos_integer(), pos_integer(), pos_integer()},
          meta: map()
        }

  @doc """
  Derives a non-zero 32-bit unsigned key tag from a SHA-256 digest.
  Matches the `key_tag != 0` contract enforced by `dfm_m4_jit_desc_audit`.
  """
  @spec key_tag_from_digest(binary()) :: pos_integer()
  def key_tag_from_digest(<<tag::unsigned-little-32, _rest::binary>>) do
    if tag == 0, do: 1, else: tag
  end

  @spec has_inplace?(t()) :: boolean()
  def has_inplace?(%__MODULE__{entry_inplace: entry}) when is_binary(entry) and entry != "",
    do: true

  def has_inplace?(_), do: false
end
