defmodule DarkFlameMaster do
  @moduledoc """
  AOT Mojo 1.2 compiler and `Nx.Defn.Compiler` for Elixir.

  Lowers `Nx.defn` expression graphs into fused Mojo 1.2 source code, compiles it AOT into
  content-cached native shared libraries, and executes them zero-copy through a minimal C NIF
  across multi-core CPU SIMD and GPU accelerators (Apple Silicon Metal, NVIDIA CUDA, AMD ROCm).

  ## Usage with `Nx.defn`

      Nx.Defn.jit_apply(&MyModule.my_fn/1, [x], compiler: DarkFlameMaster)
      Nx.Defn.jit_apply(&MyModule.my_fn/1, [x], compiler: DarkFlameMaster, target: :gpu)

  ## Inspecting Generated Mojo Code

      IO.puts(DarkFlameMaster.to_mojo(&MyModule.my_fn/1, [Nx.template({1024}, :f32)]))

  ## Direct Custom Mojo AOT Kernels

      {:ok, kernel} = DarkFlameMaster.compile_mojo(mojo_source, symbol: "my_kernel")
      {:ok, [out_tensor]} = DarkFlameMaster.run_mojo(kernel, [x_tensor], [{{1024}, :f32}])
  """

  @behaviour Nx.Defn.Compiler

  import Nx.Defn, only: [deftransform: 2]

  alias DarkFlameMaster.{
    Codegen,
    Compiler,
    Coordinator,
    CustomKernel,
    Dynamic,
    DynamicTemplate,
    GPU,
    Graph,
    Kernel,
    Mojo,
    Toolchain,
    Types
  }

  @doc """
  Imports `DarkFlameMaster.Sigil` (`~MOJO`) and `DarkFlameMaster.CustomKernel` (`mojo_kernel/2`),
  and registers the accumulating `@dfm_aot` module attribute discovered by `mix dfm.compile`.
  """
  defmacro __using__(_opts) do
    quote do
      import DarkFlameMaster.Sigil, only: [sigil_MOJO: 2]
      import DarkFlameMaster.CustomKernel, only: [mojo_kernel: 2]
      Module.register_attribute(__MODULE__, :dfm_aot, accumulate: true)
      @before_compile DarkFlameMaster.AOT
    end
  end

  ## Nx.Defn.Compiler delegation so `compiler: DarkFlameMaster` works directly

  @impl true
  defdelegate __partitions_options__(opts), to: Compiler

  @impl true
  defdelegate __to_backend__(opts), to: Compiler

  @impl true
  defdelegate __jit__(key, vars, fun, args_list, opts), to: Compiler

  @impl true
  defdelegate __compile__(key, vars, fun, opts), to: Compiler

  ## Public Inspection & Direct Mojo AOT APIs

  @doc """
  Creates a dynamic tensor template for semi-dynamic compilation via `DarkFlameMaster.compile/3`.

  ## Examples

      x_tmpl = DarkFlameMaster.dyn({{:dyn, :seq}, 2048}, :f32)
      compiled = DarkFlameMaster.compile(&MyModel.forward/2, [x_tmpl, weights], target: :gpu)
      out_17 = compiled.(x_17, weights)
      out_512 = compiled.(x_512, weights)
  """
  @spec dyn(tuple(), term(), keyword()) :: DynamicTemplate.t()
  def dyn(shape, type, opts \\ []) do
    DynamicTemplate.new(shape, type, opts)
  end

  @doc """
  Compiles `fun` once for the static and dynamic shapes described in `template_args` and returns
  a direct-NIF closure of matching arity that executes arbitrary runtime dynamic dimensions
  without `Nx.Defn` re-tracing or Mojo recompilation.

  Options:
    * `:target` - `:cpu` (default) or `:gpu`
    * `:device_id` - GPU device index when `target: :gpu` (default `0`)
    * `:sync` - whether GPU invocations synchronize before returning (default `true`)
    * `:output_backend` - `:auto` (default), `DarkFlameMaster.Backend`, or `Nx.BinaryBackend`
    * `:threads` - CPU worker thread count for parallel range kernels (default `0`, auto)
    * `:allow_tf32` - whether `f32` GPU matmul and convolution may use hardware TF32 tensor cores when available (default `true`; set `false` for strict 23-bit IEEE `f32` precision)
  """
  @spec compile(function(), list(), keyword()) :: function()
  def compile(fun, template_args, opts \\ []) when is_function(fun) and is_list(template_args) do
    Dynamic.compile(fun, template_args, opts)
  end

  @doc """
  Returns a cached, zero-macro JIT wrapper around `fun` backed by `compile/3`.

  Caches compiled kernels in ETS keyed strictly by static argument shapes and dtypes,
  erasing any axes declared in `:dynamic` into symbolic dimensions so varying dynamic sizes
  reuse the same compiled Mojo kernel with zero recompilation.

  ## Examples

      forward = DarkFlameMaster.jit(&MyModel.llama_block/2, target: :gpu, dynamic: [{0, 0, :seq}])
      out_17 = forward.(x_17, weights)
      out_512 = forward.(x_512, weights)

  Options:
    * `:dynamic` - list of `{arg_idx, axis, sym_name}` or `{arg_idx, path, axis, sym_name}` entries
    * All options accepted by `compile/3` (`:target`, `:device_id`, `:sync`, `:output_backend`, `:threads`, `:allow_tf32`)
  """
  @spec jit(function(), keyword()) :: function()
  def jit(fun, opts \\ []) when is_function(fun) and is_list(opts) do
    Dynamic.jit(fun, opts)
  end

  @doc """
  Compiles (or retrieves from the static-shape ETS cache) `fun` for `args` and invokes it
  immediately. See `jit/2` for options.
  """
  @spec jit_apply(function(), list(), keyword()) :: Nx.Container.t()
  def jit_apply(fun, args, opts \\ [])
      when is_function(fun) and is_list(args) and is_list(opts) do
    Dynamic.jit_apply(fun, args, opts)
  end

  @doc """
  Traces `fun` with `args` (tensors, `Nx.template/2`, or `DarkFlameMaster.dyn/2`) and returns
  the generated Mojo 1.2 source code without compiling it.

  Options:
    * `:target` - `:cpu` (default) or `:gpu`
  """
  @spec to_mojo(function(), list(), keyword()) :: String.t()
  def to_mojo(fun, args, opts \\ []) when is_function(fun) and is_list(args) do
    fun |> to_graph(args, opts) |> Codegen.generate(opts)
  end

  @doc """
  Traces `fun` with `args` (tensors, `Nx.template/2`, or `DarkFlameMaster.dyn/2`) and returns
  the lowered fused `%DarkFlameMaster.Graph{}` IR.
  """
  @spec to_graph(function(), list(), keyword()) :: Graph.t()
  def to_graph(fun, args, opts \\ []) when is_function(fun) and is_list(args) do
    if Dynamic.has_dynamic_templates?(args) do
      {graph, _schema} = Dynamic.build_graph(fun, args, opts)
      graph
    else
      expr = Nx.Defn.debug_expr_apply(fun, args)
      Graph.from_expr(expr, opts)
    end
  end

  @doc """
  Compiles arbitrary Mojo 1.2 source code (a raw binary or `%DarkFlameMaster.Mojo{}` from
  `~MOJO`) AOT into a cached native shared library and loads the exported C-ABI symbol.
  """
  @spec compile_mojo(String.t() | Mojo.t(), keyword()) :: {:ok, Kernel.t()} | {:error, String.t()}
  defdelegate compile_mojo(source, opts \\ []), to: Kernel, as: :compile

  @doc """
  Invokes a compiled `%DarkFlameMaster.Kernel{}` with `%Nx.Tensor{}` or raw binary inputs.

  Each entry in `output_specs` may be:
    * `{shape, nx_type}` (e.g. `{{1024}, :f32}` or `{{32, 64}, {:f, 32}}`) - wraps the zero-copy
      output binary as an `%Nx.Tensor{}`
    * `byte_size` (non-negative integer) - returns the raw output binary directly
  """
  @spec run_mojo(Kernel.t(), [Nx.Tensor.t() | binary()], [{tuple(), term()} | non_neg_integer()]) ::
          {:ok, [Nx.Tensor.t() | binary()]} | {:error, integer() | binary()}
  def run_mojo(%Kernel{} = kernel, inputs, output_specs)
      when is_list(inputs) and is_list(output_specs) do
    in_bins =
      Enum.map(inputs, fn
        bin when is_binary(bin) ->
          bin

        %Nx.Tensor{vectorized_axes: [], data: %Nx.BinaryBackend{state: bin}} ->
          bin

        %Nx.Tensor{} = t ->
          t |> Nx.devectorize() |> Nx.to_binary()
      end)

    parsed_specs =
      Enum.map(output_specs, fn
        size when is_integer(size) and size >= 0 ->
          {:binary, size}

        {shape, type} when is_tuple(shape) ->
          nx_type = Nx.Type.normalize!(type)
          {:tensor, shape, nx_type, Types.byte_size(shape, nx_type)}
      end)

    out_sizes =
      Enum.map(parsed_specs, fn
        {:binary, size} -> size
        {:tensor, _shape, _type, bytes} -> bytes
      end)

    with {:ok, raw_outs} <- Kernel.invoke(kernel, in_bins, out_sizes) do
      wrapped =
        Enum.zip_with(parsed_specs, raw_outs, fn
          {:binary, _size}, bin ->
            bin

          {:tensor, shape, nx_type, _bytes}, bin ->
            %Nx.Tensor{
              type: nx_type,
              shape: shape,
              names: List.duplicate(nil, tuple_size(shape)),
              data: %Nx.BinaryBackend{state: bin}
            }
        end)

      {:ok, wrapped}
    end
  end

  @doc """
  Embeds a hand-written Mojo 1.2 CPU/GPU kernel directly inside an `Nx.defn` computation graph.

  See `DarkFlameMaster.CustomKernel.mojo_kernel/2` for full options and examples.
  """
  deftransform mojo_kernel(inputs, opts) do
    CustomKernel.do_mojo_kernel(inputs, opts)
  end

  @doc """
  Returns the installed Mojo toolchain version.
  """
  @spec mojo_version() :: {:ok, String.t()} | {:error, String.t()}
  defdelegate mojo_version(), to: Toolchain

  @doc """
  Returns the number of GPU devices exposed by the Mojo runtime on the host accelerator API.
  """
  @spec gpu_device_count(keyword()) :: {:ok, non_neg_integer()} | {:error, String.t()}
  defdelegate gpu_device_count(opts \\ []), to: GPU, as: :device_count

  @doc """
  Returns metadata (`%{id, name, api, unified_memory, total_vram}`) for all available GPU devices.
  """
  @spec gpu_devices(keyword()) :: {:ok, [map()]} | {:error, term()}
  defdelegate gpu_devices(opts \\ []), to: GPU, as: :devices

  @doc """
  Synchronizes all pending asynchronous work on the persistent GPU stream for `:device_id`
  (default `0`).
  """
  @spec sync(keyword()) :: :ok | {:error, term()}
  defdelegate sync(opts \\ []), to: GPU

  @doc """
  Clears the in-memory ETS cache of compiled kernels and JIT closures.
  """
  @spec clear_cache() :: :ok
  defdelegate clear_cache(), to: Coordinator
end
