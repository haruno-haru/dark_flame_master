defmodule DarkFlameMaster.GPU.JIT.KernelSig do
  @moduledoc false

  import Bitwise

  @max_args 14
  @max_params 128
  @max_dyn_words 4
  @max_tg 1024

  @access_read 1
  @access_write 2
  @access_read_write 3

  defmodule Arg do
    @moduledoc false

    @enforce_keys [:access, :elem_bytes]
    defstruct [
      :access,
      :elem_bytes,
      const_elems: 1,
      full_write: false,
      align: nil,
      dyn_words: []
    ]

    @type access :: :read | :write | :read_write

    @type t :: %__MODULE__{
            access: access(),
            elem_bytes: 1 | 2 | 4 | 8,
            const_elems: pos_integer(),
            full_write: boolean(),
            align: nil | 1 | 2 | 4 | 8 | 16,
            dyn_words: [non_neg_integer()]
          }
  end

  @enforce_keys [:args, :params_len]
  defstruct [
    :args,
    :params_len,
    alias_a: nil,
    alias_b: nil,
    tg_multiple: 32,
    tg_max: 256,
    grid_stride: true,
    idx32: true
  ]

  @type t :: %__MODULE__{
          args: [Arg.t()],
          params_len: pos_integer(),
          alias_a: nil | non_neg_integer(),
          alias_b: nil | non_neg_integer(),
          tg_multiple: 1 | 32,
          tg_max: pos_integer(),
          grid_stride: boolean(),
          idx32: boolean()
        }

  @spec max_args() :: pos_integer()
  def max_args, do: @max_args

  @spec max_params() :: pos_integer()
  def max_params, do: @max_params

  @spec max_dyn_words() :: pos_integer()
  def max_dyn_words, do: @max_dyn_words

  @spec access_bits(Arg.access()) :: 1 | 2 | 3
  def access_bits(:read), do: @access_read
  def access_bits(:write), do: @access_write
  def access_bits(:read_write), do: @access_read_write

  @spec effective_align(Arg.t()) :: pos_integer()
  def effective_align(%Arg{align: nil, elem_bytes: eb}), do: eb
  def effective_align(%Arg{align: align}), do: align

  @spec has_alias?(t()) :: boolean()
  def has_alias?(%__MODULE__{alias_a: a, alias_b: b}), do: is_integer(a) and is_integer(b)

  @spec masks(t()) :: {non_neg_integer(), non_neg_integer(), non_neg_integer()}
  def masks(%__MODULE__{args: args}) do
    args
    |> Enum.with_index()
    |> Enum.reduce({0, 0, 0}, fn {%Arg{access: acc, full_write: fw}, idx}, {rm, wm, fm} ->
      bit = 1 <<< idx
      bits = access_bits(acc)
      rm = if (bits &&& @access_read) != 0, do: rm ||| bit, else: rm
      wm = if (bits &&& @access_write) != 0, do: wm ||| bit, else: wm
      fm = if fw, do: fm ||| bit, else: fm
      {rm, wm, fm}
    end)
  end

  @spec validate(t()) :: :ok | {:error, term()}
  def validate(%__MODULE__{} = sig) do
    cond do
      not is_list(sig.args) or sig.args == [] or length(sig.args) > @max_args ->
        {:error, :invalid_arg_count}

      not is_integer(sig.params_len) or sig.params_len < 4 or sig.params_len > @max_params or
          rem(sig.params_len, 4) != 0 ->
        {:error, :invalid_params_len}

      sig.grid_stride != true ->
        {:error, :grid_stride_required}

      not is_boolean(sig.idx32) ->
        {:error, :invalid_idx32_flag}

      sig.tg_multiple not in [1, 32] ->
        {:error, :invalid_tg_multiple}

      not is_integer(sig.tg_max) or sig.tg_max < sig.tg_multiple or sig.tg_max > @max_tg or
          rem(sig.tg_max, sig.tg_multiple) != 0 ->
        {:error, :invalid_tg_max}

      true ->
        nwords = div(sig.params_len, 4)

        with :ok <- validate_args(sig.args, nwords, false),
             :ok <- validate_alias(sig) do
          :ok
        end
    end
  end

  def validate(_), do: {:error, :invalid_signature}

  defp validate_args([], _nwords, true), do: :ok
  defp validate_args([], _nwords, false), do: {:error, :no_writable_args}

  defp validate_args([%Arg{} = arg | rest], nwords, has_write?) do
    align = effective_align(arg)

    cond do
      not is_integer(arg.const_elems) or arg.const_elems < 1 or
          arg.const_elems > 0xFFFFFFFFFFFFFFFF ->
        {:error, :invalid_const_elems}

      arg.access not in [:read, :write, :read_write] ->
        {:error, :invalid_access}

      not is_boolean(arg.full_write) ->
        {:error, :invalid_full_write}

      arg.full_write and arg.access == :read ->
        {:error, :full_write_on_read_only}

      arg.elem_bytes not in [1, 2, 4, 8] ->
        {:error, :invalid_elem_bytes}

      align not in [1, 2, 4, 8, 16] or align < arg.elem_bytes ->
        {:error, :invalid_align}

      not is_list(arg.dyn_words) or length(arg.dyn_words) > @max_dyn_words ->
        {:error, :invalid_dyn_words}

      not Enum.all?(arg.dyn_words, fn w -> is_integer(w) and w >= 0 and w < nwords end) ->
        {:error, :dyn_word_out_of_range}

      true ->
        writes? = has_write? or arg.access in [:write, :read_write]
        validate_args(rest, nwords, writes?)
    end
  end

  defp validate_args([_ | _], _nwords, _has_write?), do: {:error, :invalid_arg_struct}

  defp validate_alias(%__MODULE__{alias_a: nil, alias_b: nil}), do: :ok

  defp validate_alias(%__MODULE__{alias_a: a, alias_b: b, args: args})
       when is_integer(a) and is_integer(b) do
    nargs = length(args)

    cond do
      a < 0 or b < 0 or a >= nargs or b >= nargs or a == b ->
        {:error, :invalid_alias_indices}

      true ->
        aa = Enum.at(args, a)
        ab = Enum.at(args, b)

        cond do
          aa.access != :read ->
            {:error, :alias_a_must_be_read_only}

          not ab.full_write ->
            {:error, :alias_b_must_be_full_write}

          aa.elem_bytes != ab.elem_bytes or aa.const_elems != ab.const_elems or
              aa.dyn_words != ab.dyn_words ->
            {:error, :alias_footprint_mismatch}

          true ->
            :ok
        end
    end
  end

  defp validate_alias(_), do: {:error, :invalid_alias_pair}
end
