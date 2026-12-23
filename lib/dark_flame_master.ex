defmodule DarkFlameMaster do
  @moduledoc """
  Native multi-backend GPU/CPU tensor compiler and `Nx.Defn.Compiler` for Elixir.

  Lowers `Nx.defn` expression graphs through fusion, verified `BufferPlan` memory planning,
  and zero-allocation buffer donation into native execution across Apple Silicon Metal 4,
  NVIDIA CUDA, AMD ROCm, and multi-core CPU SIMD through a minimal C NIF.

  ## Usage with `Nx.defn`

      Nx.Defn.jit_apply(&MyModule.my_fn/1, [x], compiler: DarkFlameMaster)
      Nx.Defn.jit_apply(&MyModule.my_fn/1, [x], compiler: DarkFlameMaster, device: :gpu)

  ## Optional Mojo Lowering & Custom Kernels

  DarkFlameMaster also supports inspecting generated Mojo lowering code and compiling
  inline or standalone Mojo AOT kernels when using the Mojo lowering backend:

      IO.puts(DarkFlameMaster.to_mojo(&MyModule.my_fn/1, [Nx.template({1024}, :f32)]))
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
    Graph,
    Kernel,
    Mojo,
    Toolchain,
    Types
  }

  @opaque dynamic_template :: DynamicTemplate.t()
  @opaque mojo_kernel :: Kernel.t()

  @compile_mojo_opt_keys [
    :symbol,
    :force,
    :cache_dir,
    :precompiled_dir,
    :mojo_path,
    :target_triple,
    :target_cpu,
    :target_features,
    :target_abi,
    :cross_cc,
    :allow_native_precompiled
  ]

  @doc """
  Imports `DarkFlameMaster.Sigil` (`~MOJO`) and `DarkFlameMaster.mojo_kernel/2`,
  and registers the accumulating `@dfm_aot` module attribute discovered by `mix dfm.compile`.
  """
  defmacro __using__(_opts) do
    quote do
      import DarkFlameMaster.Sigil, only: [sigil_MOJO: 2]
      import DarkFlameMaster, only: [mojo_kernel: 2]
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

  ## Public Compilation, Inspection & Optional Mojo AOT APIs

  @doc """
  Creates a dynamic tensor template for semi-dynamic compilation via `DarkFlameMaster.compile/3`.

  Static axes are positive integers (`>= 1`) and symbolic runtime axes are atoms (for example
  `:seq` or `:batch`). Zero-size axes are not supported in dynamic templates or runtime dynamic
  dimensions.

  Because dynamic graphs are inferred by tracing `fun` across multiple probe shapes, host Elixir
  control flow (`if`, `case`, `min`, etc.) inside `fun` must not branch on dynamic dimension sizes
  (use `Nx` ops or `Nx.Defn` `cond`/`while` instead). For fixed slice start indices on a dynamic
  axis, pass a scalar tensor (`Nx.tensor(start)`) rather than a raw Elixir integer because
  `Nx.slice/4` clamps raw integer starts against the trace-time probe dimension.

  ## Options

    * `:names` - optional list of axis names matching `tuple_size(shape)`
    * `:donatable?` - mark the template parameter as eligible for GPU buffer donation
      (default `false`; matching runtime arguments must be marked with `Nx.donatable/1`)

  ## Examples

      x_tmpl = DarkFlameMaster.dyn({:seq, 2048}, :f32)
      compiled = DarkFlameMaster.compile(&MyModel.forward/2, [x_tmpl, weights], device: :gpu)
      out_17 = compiled.(x_17, weights)
      out_512 = compiled.(x_512, weights)
  """
  @spec dyn(tuple(), term(), keyword()) :: dynamic_template()
  def dyn(shape, type, opts \\ []) do
    DynamicTemplate.new(shape, type, opts)
  end

  @doc """
  Compiles `fun` once for the static and dynamic shapes described in `template_args` and returns
  a direct-NIF closure of matching arity that executes arbitrary runtime dynamic dimensions
  (each dynamic axis `>= 1`) without `Nx.Defn` re-tracing or kernel recompilation.

  Host Elixir control flow (`if`, `case`, `min`, etc.) inside `fun` must not depend on dynamic
  dimension values; structural divergence across probe shapes raises `ArgumentError`.

  Pass donatable templates via `Nx.donatable/1` (or `DarkFlameMaster.dyn/3` with
  `donatable?: true`) to enable zero-allocation in-place GPU buffer reuse. Runtime arguments must
  match the compiled `donatable?` flags (mismatches raise `ArgumentError`); returned outputs are
  never marked donatable.

  ## Options

    * `:device` - `:cpu` (default) or `:gpu`
    * `:device_id` - GPU device index when `device: :gpu` (default `0`)
    * `:sync` - whether GPU invocations synchronize before returning (default `true`)
    * `:output_backend` - `:auto` (default), `DarkFlameMaster.Backend`, or `Nx.BinaryBackend`
    * `:threads` - CPU worker thread count for parallel range kernels (default `0`, auto)
    * `:allow_tf32` - whether `f32` GPU matmul and convolution may use hardware TF32 tensor cores
      when available (default `true`; set `false` for strict 23-bit IEEE `f32` precision)
    * `:force` - bypass cache and recompile (default `false`)
    * `:allow_native_precompiled` - permit loading precompiled artifacts built with `--target-cpu native`
  """
  @spec compile(function(), list(), keyword()) :: function()
  def compile(fun, template_args, opts \\ []) when is_function(fun) and is_list(template_args) do
    Dynamic.compile(fun, template_args, opts)
  end

  @doc """
  Returns a cached JIT wrapper around `fun` backed by `compile/3`.

  Caches compiled execution plans in ETS keyed by function identity, static argument shapes,
  dtypes, axis names, `donatable?` marks, and container metadata, erasing any axes declared in
  `:dynamic` into symbolic dimensions (runtime dynamic axes must be `>= 1`; host Elixir control
  flow must not branch on dynamic dimensions). Arguments marked with `Nx.donatable/1` enable
  safe GPU buffer donation while sharing the same compiled GPU library hash as non-donatable
  calls.

  Note that ETS plan entries persist until `clear_cache/0` is called: pass varying tensors or
  scalars (such as per-step weights or learning rates) as explicit function arguments rather than
  capturing new values in fresh closures on every call, and call `clear_cache/0` after hot-reloading
  callee modules. Closures capturing non-cacheable terms (such as PIDs, ports, or arbitrary
  references) bypass the plan cache. Integer `Nx.quotient/2` and `Nx.remainder/2` return `0`
  for zero divisors rather than trapping with `SIGFPE`.

  ## Examples

      forward = DarkFlameMaster.jit(&MyModel.llama_block/2, device: :gpu, dynamic: [{0, 0, :seq}])
      out_17 = forward.(x_17, weights)
      out_512 = forward.(x_512, weights)

  ## Options

    * `:dynamic` - list of `{arg_idx, axis, sym_name}` or `{arg_idx, path, axis, sym_name}` entries
    * `:hooks` - map of named `io_call` overrides (`%{name => fun/1 | nil}`); plans are cached by
      sorted active hook names so swapping hook callbacks reuses the compiled plan without recompiling
    * All options accepted by `compile/3` (`:device`, `:device_id`, `:sync`, `:output_backend`,
      `:threads`, `:allow_tf32`, `:force`, `:allow_native_precompiled`)
  """
  @spec jit(function(), keyword()) :: function()
  def jit(fun, opts \\ []) when is_function(fun) and is_list(opts) do
    Dynamic.jit(fun, opts)
  end

  @doc """
  Compiles (or retrieves from the ETS plan cache) `fun` for `args` and invokes it immediately.

  Unlike `Nx.Defn.jit_apply/3`, this calls `DarkFlameMaster`'s direct `compile/3` / `:dynamic`
  pipeline directly (supporting `:dynamic` symbolic axes, `:hooks` overrides, and direct NIF
  dispatch without `Nx.Defn` wrapper overhead).
  See `jit/2` for options.
  """
  @spec jit_apply(function(), list(), keyword()) :: Nx.Container.t()
  def jit_apply(fun, args, opts \\ [])
      when is_function(fun) and is_list(args) and is_list(opts) do
    Dynamic.jit_apply(fun, args, opts)
  end

  @doc """
  Traces `fun` with `args` (tensors, `Nx.template/2`, or `DarkFlameMaster.dyn/3`) and returns
  the generated Mojo source code without compiling it.

  ## Options

    * `:device` - `:cpu` (default) or `:gpu`
  """
  @spec to_mojo(function(), list(), keyword()) :: String.t()
  def to_mojo(fun, args, opts \\ []) when is_function(fun) and is_list(args) do
    norm_opts = Dynamic.normalize_opts!(opts)
    {graph, _schema} = Dynamic.build_graph(fun, args, norm_opts)
    Codegen.generate(graph, norm_opts)
  end

  @doc false
  @spec to_graph(function(), list(), keyword()) :: Graph.t()
  def to_graph(fun, args, opts \\ []) when is_function(fun) and is_list(args) do
    {graph, _schema} = Dynamic.build_graph(fun, args, opts)
    graph
  end

  @doc """
  Compiles standalone CPU Mojo source code (a raw binary or `%DarkFlameMaster.Mojo{}` from
  `~MOJO`) AOT into a cached native shared library and loads the exported C-ABI symbol.

  For custom GPU kernels, embed them inside `Nx.defn` using `mojo_kernel/2`.

  ## Options

    * `:symbol` (required) - exported C-ABI symbol name (e.g. `"scale_add"`)
    * `:force` - bypass cache and recompile (default `false`)
    * `:cache_dir`, `:precompiled_dir`, `:mojo_path`, `:target_triple`, `:target_cpu`,
      `:target_features`, `:target_abi`, `:cross_cc`, `:allow_native_precompiled` -
      optional toolchain overrides (cross-compilation triples are supported via AOT precompilation)
  """
  @spec compile_mojo(String.t() | Mojo.t(), keyword()) ::
          {:ok, mojo_kernel()} | {:error, String.t()}
  def compile_mojo(source, opts \\ []) when is_list(opts) do
    validate_compile_mojo_opts!(opts, "compile_mojo/2")
    Kernel.compile(source, opts)
  end

  @doc false
  @spec validate_compile_mojo_opts!(keyword(), String.t(), keyword()) :: :ok
  def validate_compile_mojo_opts!(opts, context \\ "compile_mojo/2", cfg \\ []) do
    unless Keyword.keyword?(opts) do
      raise ArgumentError,
            "expected keyword list options for #{context}, got: #{inspect(opts)}"
    end

    if Keyword.has_key?(opts, :device) or Keyword.has_key?(opts, :target) do
      raise ArgumentError,
            "#{context} only compiles standalone CPU Mojo kernels and does not accept :device or :target; " <>
              "use mojo_kernel/2 inside Nx.defn for GPU kernels"
    end

    case Keyword.keys(opts) -- @compile_mojo_opt_keys do
      [] ->
        :ok

      unknown ->
        raise ArgumentError, "unknown #{context} option(s): #{inspect(Enum.uniq(unknown))}"
    end

    case Keyword.fetch(opts, :symbol) do
      {:ok, sym} when is_binary(sym) and sym != "" ->
        :ok

      {:ok, other} ->
        raise ArgumentError,
              "#{context} :symbol must be a non-empty string, got: #{inspect(other)}"

      :error ->
        raise ArgumentError,
              "#{context} requires the :symbol option (exported C-ABI function name)"
    end

    norm_triple = Toolchain.validate_target_triple!(Keyword.get(opts, :target_triple))
    _ = Toolchain.classify_target_cpu_strict!(Keyword.get(opts, :target_cpu))
    _ = Toolchain.validate_target_features!(Keyword.get(opts, :target_features))

    effective_triple =
      case Keyword.fetch(cfg, :default_target_triple) do
        {:ok, fallback_triple} -> norm_triple || fallback_triple
        :error -> norm_triple || Toolchain.target_triple([])
      end

    _ = Toolchain.validate_target_abi!(Keyword.get(opts, :target_abi), effective_triple)
    _ = Toolchain.validate_optional_string!(Keyword.get(opts, :cross_cc), :cross_cc)
    :ok
  end

  @doc """
  Invokes a compiled CPU Mojo kernel handle returned by `compile_mojo/2` with `%Nx.Tensor{}`
  or raw binary inputs.

  Each entry in `output_specs` may be:
    * `{shape, nx_type}` (e.g. `{{1024}, :f32}` or `{{32, 64}, {:f, 32}}`) - wraps the zero-copy
      output binary as an `%Nx.Tensor{}` (sub-byte integer types are rejected)
    * `byte_size` (non-negative integer) - returns the raw output binary directly

  Returns `{:ok, outputs}` on success, or `{:error, {:invalid_input, reason}}`,
  `{:error, {:invalid_output_spec, reason}}`, or `{:error, {:kernel_error, code} | binary()}`
  on validation or kernel failure.

  > #### Safety {: .warning}
  >
  > Because standalone Mojo kernels write directly to raw C output buffer pointers, the caller
  > must ensure every entry in `output_specs` allocates at least as many bytes as the Mojo
  > function writes. An undersized output buffer will corrupt host memory.
  """
  @spec run_mojo(mojo_kernel(), [Nx.Tensor.t() | binary()], [
          {tuple(), term()} | non_neg_integer()
        ]) ::
          {:ok, [Nx.Tensor.t() | binary()]} | {:error, term()}
  def run_mojo(%Kernel{} = kernel, inputs, output_specs)
      when is_list(inputs) and is_list(output_specs) do
    with {:ok, in_bins} <- prepare_mojo_inputs(inputs),
         {:ok, parsed_specs} <- parse_mojo_output_specs(output_specs),
         out_sizes =
           Enum.map(parsed_specs, fn
             {:binary, size} -> size
             {:tensor, _shape, _type, bytes} -> bytes
           end),
         {:ok, raw_outs} <- Kernel.invoke(kernel, in_bins, out_sizes) do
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

  defp prepare_mojo_inputs(inputs) do
    Enum.reduce_while(inputs, {:ok, []}, fn
      bin, {:ok, acc} when is_binary(bin) ->
        {:cont, {:ok, [bin | acc]}}

      %Nx.Tensor{type: type} = t, {:ok, acc} ->
        try do
          Types.validate_target_type!(type, :cpu)

          bin =
            case t do
              %Nx.Tensor{vectorized_axes: [], data: %Nx.BinaryBackend{state: b}} -> b
              other -> other |> Nx.devectorize() |> Nx.to_binary()
            end

          {:cont, {:ok, [bin | acc]}}
        rescue
          e in ArgumentError ->
            {:halt, {:error, {:invalid_input, Exception.message(e)}}}
        end

      other, _acc ->
        {:halt, {:error, {:invalid_input, other}}}
    end)
    |> case do
      {:ok, rev} -> {:ok, Enum.reverse(rev)}
      error -> error
    end
  end

  defp parse_mojo_output_specs(output_specs) do
    Enum.reduce_while(output_specs, {:ok, []}, fn
      size, {:ok, acc} when is_integer(size) and size >= 0 ->
        {:cont, {:ok, [{:binary, size} | acc]}}

      {shape, type}, {:ok, acc} when is_tuple(shape) ->
        dims = Tuple.to_list(shape)

        if Enum.all?(dims, &(is_integer(&1) and &1 >= 0)) do
          try do
            nx_type = Nx.Type.normalize!(type)
            Types.validate_target_type!(nx_type, :cpu)
            bytes = Types.byte_size(shape, nx_type)
            {:cont, {:ok, [{:tensor, shape, nx_type, bytes} | acc]}}
          rescue
            e in ArgumentError ->
              {:halt, {:error, {:invalid_output_spec, Exception.message(e)}}}
          end
        else
          {:halt, {:error, {:invalid_output_spec, {shape, type}}}}
        end

      other, _acc ->
        {:halt, {:error, {:invalid_output_spec, other}}}
    end)
    |> case do
      {:ok, rev} -> {:ok, Enum.reverse(rev)}
      error -> error
    end
  end

  @doc """
  Embeds a hand-written Mojo CPU/GPU kernel directly inside an `Nx.defn` computation graph
  via `Nx.block/4`.

  Custom Mojo kernels compile into the exact same AOT shared library and execute on the same
  persistent GPU `DeviceContext` / stream as surrounding `Nx.defn` operations, with zero
  intermediate host transfers. Providing an optional `:fallback` function allows the same
  `Nx.defn` to execute portably on other compilers (`EMLX`, `Nx.Defn.Evaluator`) or on a
  device (`:cpu` / `:gpu`) for which no custom Mojo implementation was supplied.

  ## Arguments

    * `inputs` - A non-empty list of input tensors passed to the Mojo kernel in positional order.
    * `opts` - Keyword list of kernel configuration:
      * `:output` (required) - Output `Nx.template/2` or tuple of templates (for multi-output kernels).
      * `:gpu` - Mojo GPU kernel function source (binary or `%DarkFlameMaster.Mojo{}` from `~MOJO`).
        Inputs are passed first as `Pointer[T, MutAnyOrigin]`, followed by outputs as `Pointer[U, MutAnyOrigin]`.
      * `:gpu_symbol` - Name of the GPU kernel function (auto-detected from the first `def <name>(` in `:gpu` if omitted).
      * `:grid_dim` - GPU launch grid dimensions (`int`, `{x, y}`, `{x, y, z}`, or `{:ceil_div, count, block_size}`).
        Required when `:gpu` is set and `:gpu_launch` is omitted.
      * `:block_dim` - GPU launch block dimensions (`int`, `{x, y}`, or `{x, y, z}`).
        Required when `:gpu` is set and `:gpu_launch` is omitted.
      * `:shared_mem_bytes` - Optional dynamic shared memory size in bytes for GPU launch.
      * `:gpu_launch` - Optional raw Mojo statements emitted directly inside `dfm_gpu_exec` instead of a single
        `enqueue_function` call. Input `DeviceBuffer`s are bound to `in_0, in_1, ...`, output `DeviceBuffer`s to
        `out_0, out_1, ...`, and the `DeviceContext` reference is `ctx`.
      * `:cpu` - Mojo CPU function source receiving input pointers followed by output pointers.
      * `:cpu_symbol` - Name of the CPU function (auto-detected from the first `def <name>(` in `:cpu` if omitted).
      * `:imports` - Optional list of extra Mojo import lines (e.g. `["from max.gpu import barrier"]`).
      * `:dynamic_args` - Optional list of integer runtime dimension arguments passed as trailing `Int64`
        parameters to both `:gpu` and `:cpu` custom kernels (enabling symbolic dynamic shapes with `compile/3`).
      * `:scalars` - Optional list of up to 64 0-D scalar tensors (or numbers, auto-wrapped on host) passed by value
        after output pointers and before `:dynamic_args`: `[inputs..., outputs..., scalars..., dynamic_args...]`.
        Supports `f32`, `f64`, `f16`, `bf16`, `s8`, `s16`, `s32`, `s64`, `u8`, `u16`, `u32`, `u64` with zero
        recompilation. GPU kernel bodies (`:gpu`) read both host and device-resident scalars with zero GPU->CPU sync;
        inside custom host `:gpu_launch` blocks, scalars are bound as `scalar_0`, `scalar_1`, ... (reading a
        device-resident scalar on the host synchronizes the stream).
      * `:in_place` - Opt-in in-place buffer donation declaration for outputs reusing donated inputs:
        `true` (shorthand for `[{0, 0}]` on single-output kernels), `[{out_idx, in_idx}, ...]` (strict
        shape and type match), or `[{out_idx, in_idx, :bitcast}]` (equal byte size reinterpretation).
      * `:zero_outputs` - Zero-initialize output buffer(s) before kernel launch (`true` or `[out_idx, ...]`).
        Mutually exclusive with `:in_place` output indices.
      * `:custom_grad` - First-class reverse-mode gradient rule: `fun` (shorthand for `{inputs, fun}`) or
        `{grad_inputs, fun}` where `fun` has arity 1 (`fn g -> grads end`) or arity 2 (`fn ans, g -> grads end`).
        Takes precedence over `:fallback` for differentiation.
      * `:fallback` - Optional Elixir/Nx function with arity `length(inputs) + length(scalars)` used by
        non-DFM compilers or when compiling for a device without custom Mojo code (its return value must match `:output`).
        When omitted, non-DFM compilers raise `RuntimeError` at execution time and `Nx.Defn.grad/1`
        raises `ArgumentError` unless `:custom_grad` is provided.
      * `:name` - Optional human-readable label for IR inspection and generated Mojo comments.

  ## Example

      defmodule MyOps do
        import Nx.Defn
        use DarkFlameMaster

        defn fast_scale_bias(x, bias) do
          n = Nx.size(x)
          cols = Nx.axis_size(x, -1)

          mojo_kernel([x, bias],
            output: Nx.template(Nx.shape(x), :f32),
            grid_dim: {:ceil_div, n, 256},
            block_dim: 256,
            dynamic_args: [n, cols],
            gpu: ~MOJO\"\"\"
            def scale_bias_gpu(
                x: Pointer[Float32, MutAnyOrigin],
                b: Pointer[Float32, MutAnyOrigin],
                dst: Pointer[Float32, MutAnyOrigin],
                n: Int64,
                cols: Int64,
            ):
                var idx = Int(block_idx.x * block_dim.x + thread_idx.x)
                if idx < Int(n):
                    dst[unsafe_offset=idx] = x[unsafe_offset=idx] * Float32(2.0) + b[unsafe_offset=idx % Int(cols)]
            \"\"\"g,
            fallback: fn x_in, b_in -> Nx.add(Nx.multiply(x_in, 2.0), b_in) end
          )
        end
      end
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
  Clears the in-memory ETS cache of compiled kernels and JIT execution plans.
  """
  @spec clear_cache() :: :ok
  def clear_cache do
    DarkFlameMaster.GPU.JIT.bump_epoch()
    Coordinator.clear_cache()
  end
end
