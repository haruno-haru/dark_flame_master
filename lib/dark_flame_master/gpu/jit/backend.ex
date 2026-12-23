defmodule DarkFlameMaster.GPU.JIT.Backend do
  @moduledoc false

  alias DarkFlameMaster.GPU.JIT.{IR, Kernel}

  @callback name() :: atom()
  @callback toolchain_id(device_info :: map()) :: binary()
  @callback emit(IR.t()) :: {:ok, Kernel.t()} | {:unsupported, term()}
  @callback compile(
              gpu_ctx :: reference(),
              Kernel.t(),
              archive :: {Path.t(), Path.t()} | {Path.t() | nil, Path.t(), Path.t()} | nil
            ) :: {:ok, reference(), map()} | {:error, term()}
end
