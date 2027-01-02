defmodule DarkFlameMaster.Quantization.Q2Shortlist do
  @moduledoc """
  Container holding the load-time `Q2_g64_mse` coarse shortlist projection weights
  paired with an affine `4-bit` or `6-bit` (`group_size: 64`) `lm_head`.

  Stores packed 2-bit weights (`w2`, `{V, (K / 64) * 4}` `:u32`, 16 bytes per 64 weights)
  and per-group `half2` `(scale, bias)` pairs (`sb2`, `{V, (K / 64) * 2}` `:f16`, 4 bytes
  per 64 weights), totaling 20 bytes per 64 weights (`~151.56 MiB` for `248,320 x 2048`).

  Implements `Nx.Container` for seamless passing into `Nx.defn` and `DarkFlameMaster.compile/3`.
  """

  @enforce_keys [:w2, :sb2, :vocab_size, :hidden_size, :source_bits, :source_type, :group_size]
  defstruct [:w2, :sb2, :vocab_size, :hidden_size, :source_bits, :source_type, :group_size]

  @type t :: %__MODULE__{
          w2: Nx.Tensor.t(),
          sb2: Nx.Tensor.t(),
          vocab_size: pos_integer(),
          hidden_size: pos_integer(),
          source_bits: 4 | 6,
          source_type: {:bf, 16} | {:f, 16},
          group_size: 64
        }
end

defimpl Nx.Container, for: DarkFlameMaster.Quantization.Q2Shortlist do
  alias DarkFlameMaster.Quantization.Q2Shortlist

  def traverse(%Q2Shortlist{w2: w2, sb2: sb2} = q2, acc, fun) do
    {w2, acc} = fun.(w2, acc)
    {sb2, acc} = fun.(sb2, acc)
    {%{q2 | w2: w2, sb2: sb2}, acc}
  end

  def reduce(%Q2Shortlist{w2: w2, sb2: sb2}, acc, fun) do
    acc = fun.(w2, acc)
    fun.(sb2, acc)
  end

  def serialize(%Q2Shortlist{} = q2) do
    meta = %{
      vocab_size: q2.vocab_size,
      hidden_size: q2.hidden_size,
      source_bits: q2.source_bits,
      source_type: q2.source_type,
      group_size: q2.group_size
    }

    {__MODULE__, [{:w2, q2.w2}, {:sb2, q2.sb2}], meta}
  end

  def deserialize(pairs, meta) do
    map = Map.new(pairs)

    %Q2Shortlist{
      w2: Map.fetch!(map, :w2),
      sb2: Map.fetch!(map, :sb2),
      vocab_size: meta.vocab_size,
      hidden_size: meta.hidden_size,
      source_bits: meta.source_bits,
      source_type: meta.source_type,
      group_size: meta.group_size
    }
  end
end
