defmodule DarkFlameMaster.QuantizedWeight do
  @moduledoc """
  Container representing a group-wise quantized weight tensor (`W3`, `W4`, `W6`, or `W8`).

  Stores packed `u32` quantized weights along the last (`in_features`) dimension in LSB-first
  bitstream order (3-bit: 8 weights per 3 bytes / 3 words per 32 weights; 4-bit: 8 nibbles
  per word; 6-bit: 4 weights per 3 bytes / 6 words per 32 weights; 8-bit: 4 bytes per word),
  paired with per-group `scales` and optional `biases` (`nil` for `:symmetric` / `:mxfp4`).

  This layout matches MLX / EMLX affine group-wise quantization (`w = q * scale + bias`)
  directly, allowing zero-conversion interoperability with pre-packed checkpoints while
  implementing `Nx.Container` for full support across `Nx.Defn.jit`, `DarkFlameMaster.compile/3`,
  `DarkFlameMaster.jit/2`, `Nx.backend_copy/2`, and `mix dfm.compile` AOT precompilation.
  """

  @enforce_keys [:packed, :scales, :shape, :bits, :group_size, :mode, :type]
  defstruct [:packed, :scales, :biases, :shape, :bits, :group_size, :mode, :type, rotation: :none]

  @type bits :: 3 | 4 | 6 | 8
  @type group_size :: 32 | 64 | 128
  @type mode :: :affine | :symmetric | :mxfp4
  @type rotation :: :none | :hadamard32

  @type t :: %__MODULE__{
          packed: Nx.Tensor.t(),
          scales: Nx.Tensor.t(),
          biases: Nx.Tensor.t() | nil,
          shape: tuple(),
          bits: bits(),
          group_size: group_size(),
          mode: mode(),
          type: Nx.Type.t(),
          rotation: rotation()
        }
end

defimpl Nx.Container, for: DarkFlameMaster.QuantizedWeight do
  alias DarkFlameMaster.QuantizedWeight

  def traverse(%QuantizedWeight{packed: p, scales: s, biases: nil} = qw, acc, fun) do
    {p, acc} = fun.(p, acc)
    {s, acc} = fun.(s, acc)
    {%{qw | packed: p, scales: s}, acc}
  end

  def traverse(%QuantizedWeight{packed: p, scales: s, biases: b} = qw, acc, fun) do
    {p, acc} = fun.(p, acc)
    {s, acc} = fun.(s, acc)
    {b, acc} = fun.(b, acc)
    {%{qw | packed: p, scales: s, biases: b}, acc}
  end

  def reduce(%QuantizedWeight{packed: p, scales: s, biases: nil}, acc, fun) do
    acc = fun.(p, acc)
    fun.(s, acc)
  end

  def reduce(%QuantizedWeight{packed: p, scales: s, biases: b}, acc, fun) do
    acc = fun.(p, acc)
    acc = fun.(s, acc)
    fun.(b, acc)
  end

  def serialize(%QuantizedWeight{} = qw) do
    meta = %{
      shape: qw.shape,
      bits: qw.bits,
      group_size: qw.group_size,
      mode: qw.mode,
      type: qw.type,
      rotation: qw.rotation
    }

    pairs =
      case qw.biases do
        nil -> [{:packed, qw.packed}, {:scales, qw.scales}]
        b -> [{:packed, qw.packed}, {:scales, qw.scales}, {:biases, b}]
      end

    {__MODULE__, pairs, meta}
  end

  def deserialize(pairs, meta) do
    map = Map.new(pairs)

    %QuantizedWeight{
      packed: Map.fetch!(map, :packed),
      scales: Map.fetch!(map, :scales),
      biases: Map.get(map, :biases),
      shape: meta.shape,
      bits: meta.bits,
      group_size: meta.group_size,
      mode: meta.mode,
      type: meta.type,
      rotation: Map.get(meta, :rotation, :none)
    }
  end
end
