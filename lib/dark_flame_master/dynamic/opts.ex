defmodule DarkFlameMaster.Dynamic.Opts do
  @moduledoc false

  alias DarkFlameMaster.{Backend, GPU, Toolchain}

  @compile_opt_keys [
    :device,
    :device_id,
    :sync,
    :output_backend,
    :threads,
    :fuse_matmul_epilogue,
    :allow_tf32,
    :apple_metal4_mma,
    :metal4_native,
    :gpu_jit,
    :cuda_w4_mma,
    :cuda_graph,
    :force,
    :hooks,
    # Forwarded toolchain / GPU policy options
    :mojo_path,
    :cache_dir,
    :precompiled_dir,
    :target_triple,
    :target_cpu,
    :target_features,
    :target_abi,
    :target_accelerator,
    :cross_cc,
    :standalone_gemm,
    :allow_native_precompiled,
    :gpu_memory_mode,
    :gpu_memory_limit,
    :gpu_cache_limit
  ]

  @internal_opt_keys [
    :aot_build,
    :compile_jit,
    :inline_builtins,
    :top_k_max_k,
    :source_origins,
    :__poison_cpu_workspace__,
    :hardware_policy,
    :device_geometry_facts,
    :apple_fallback_gpu
  ]

  ## Shared Option Validation & Normalization

  @spec normalize_opts!(keyword(), keyword()) :: keyword()
  def normalize_opts!(opts, cfg \\ []) when is_list(opts) and is_list(cfg) do
    unless Keyword.keyword?(opts) do
      raise ArgumentError, "expected keyword list options, got: #{inspect(opts)}"
    end

    if Keyword.has_key?(opts, :target) do
      raise ArgumentError,
            "unknown option :target; use :device (:cpu or :gpu) instead"
    end

    allow_nx_opts? = Keyword.get(cfg, :allow_nx_opts?, false)
    allow_internal? = Keyword.get(cfg, :allow_internal?, false)

    if allow_nx_opts? do
      if Keyword.has_key?(opts, :dynamic) do
        raise ArgumentError,
              "option :dynamic is not supported on Nx.Defn callbacks; use DarkFlameMaster.jit/2 or DarkFlameMaster.compile/3 with DarkFlameMaster.dyn/3"
      end

      unless allow_internal? do
        for k <- @internal_opt_keys do
          if Keyword.has_key?(opts, k) do
            raise ArgumentError, "unknown DarkFlameMaster option(s): #{inspect([k])}"
          end
        end
      end
    else
      allowed =
        @compile_opt_keys ++
          if(Keyword.get(cfg, :allow_dynamic?, false), do: [:dynamic], else: []) ++
          if(allow_internal?, do: @internal_opt_keys, else: [])

      case Keyword.keys(opts) -- allowed do
        [] ->
          :ok

        unknown ->
          raise ArgumentError, "unknown DarkFlameMaster option(s): #{inspect(Enum.uniq(unknown))}"
      end
    end

    device = Keyword.get(opts, :device, :cpu)

    unless device in [:cpu, :gpu] do
      raise ArgumentError,
            "invalid :device option #{inspect(device)}; expected :cpu or :gpu"
    end

    device_id = Keyword.get(opts, :device_id, 0)

    unless is_integer(device_id) and device_id >= 0 do
      raise ArgumentError,
            "invalid :device_id option #{inspect(device_id)}; expected a non-negative integer"
    end

    sync? = Keyword.get(opts, :sync, true)

    unless is_boolean(sync?) do
      raise ArgumentError, "invalid :sync option #{inspect(sync?)}; expected a boolean"
    end

    output_backend = Keyword.get(opts, :output_backend, :auto)

    unless output_backend in [:auto, Backend, Nx.BinaryBackend] do
      raise ArgumentError,
            "invalid :output_backend option #{inspect(output_backend)}; expected :auto, DarkFlameMaster.Backend, or Nx.BinaryBackend"
    end

    threads = Keyword.get(opts, :threads, 0)

    unless is_integer(threads) and threads >= 0 do
      raise ArgumentError,
            "invalid :threads option #{inspect(threads)}; expected a non-negative integer"
    end

    fuse_matmul? = Keyword.get(opts, :fuse_matmul_epilogue, device == :gpu)

    unless is_boolean(fuse_matmul?) do
      raise ArgumentError,
            "invalid :fuse_matmul_epilogue option #{inspect(fuse_matmul?)}; expected a boolean"
    end

    allow_tf32? = Keyword.get(opts, :allow_tf32, true)

    unless is_boolean(allow_tf32?) do
      raise ArgumentError,
            "invalid :allow_tf32 option #{inspect(allow_tf32?)}; expected a boolean"
    end

    if Keyword.has_key?(opts, :apple_metal4_mma) and
         not is_boolean(Keyword.get(opts, :apple_metal4_mma)) do
      raise ArgumentError,
            "invalid :apple_metal4_mma option #{inspect(Keyword.get(opts, :apple_metal4_mma))}; expected a boolean"
    end

    metal4_native = Keyword.get(opts, :metal4_native, :auto)

    unless metal4_native in [:auto, true, false] do
      raise ArgumentError,
            "invalid :metal4_native option #{inspect(metal4_native)}; expected :auto, true, or false"
    end

    if metal4_native == true and device != :gpu do
      raise ArgumentError,
            "metal4_native: true requires device: :gpu, got device: #{inspect(device)}"
    end

    gpu_jit = Keyword.get(opts, :gpu_jit, :auto)

    unless gpu_jit in [:auto, true, false] do
      raise ArgumentError,
            "invalid :gpu_jit option #{inspect(gpu_jit)}; expected :auto, true, or false"
    end

    if gpu_jit == true and device != :gpu do
      raise ArgumentError,
            "gpu_jit: true requires device: :gpu, got device: #{inspect(device)}"
    end

    if gpu_jit == true and metal4_native == false do
      raise ArgumentError,
            "gpu_jit: true cannot be combined with metal4_native: false"
    end

    if Keyword.has_key?(opts, :cuda_w4_mma) and
         not is_boolean(Keyword.get(opts, :cuda_w4_mma)) do
      raise ArgumentError,
            "invalid :cuda_w4_mma option #{inspect(Keyword.get(opts, :cuda_w4_mma))}; expected a boolean"
    end

    if Keyword.has_key?(opts, :cuda_graph) and
         not is_boolean(Keyword.get(opts, :cuda_graph)) do
      raise ArgumentError,
            "invalid :cuda_graph option #{inspect(Keyword.get(opts, :cuda_graph))}; expected a boolean"
    end

    if Keyword.has_key?(opts, :standalone_gemm) and
         not is_boolean(Keyword.get(opts, :standalone_gemm)) do
      raise ArgumentError,
            "invalid :standalone_gemm option #{inspect(Keyword.get(opts, :standalone_gemm))}; expected a boolean"
    end

    if Keyword.has_key?(opts, :__poison_cpu_workspace__) and
         not is_boolean(Keyword.get(opts, :__poison_cpu_workspace__)) do
      raise ArgumentError,
            "invalid :__poison_cpu_workspace__ option #{inspect(Keyword.get(opts, :__poison_cpu_workspace__))}; expected a boolean"
    end

    if Keyword.has_key?(opts, :inline_builtins) and
         not is_boolean(Keyword.get(opts, :inline_builtins)) do
      raise ArgumentError,
            "invalid :inline_builtins option #{inspect(Keyword.get(opts, :inline_builtins))}; expected a boolean"
    end

    if Keyword.has_key?(opts, :top_k_max_k) do
      top_k_max_k = Keyword.get(opts, :top_k_max_k)

      unless is_integer(top_k_max_k) and top_k_max_k >= 0 and top_k_max_k <= 32 do
        raise ArgumentError,
              "invalid :top_k_max_k option #{inspect(top_k_max_k)}; expected an integer in 0..32"
      end
    end

    if Keyword.has_key?(opts, :alloc_mode) and
         Keyword.get(opts, :alloc_mode) not in [:default, :persistent_weight] do
      raise ArgumentError,
            "invalid :alloc_mode option #{inspect(Keyword.get(opts, :alloc_mode))}; expected :default or :persistent_weight"
    end

    gpu_memory_mode = GPU.validate_memory_opts!(opts, device == :gpu)

    norm_triple = Toolchain.validate_target_triple!(Keyword.get(opts, :target_triple))
    spec_cpu_class = Toolchain.classify_target_cpu_strict!(Keyword.get(opts, :target_cpu))
    _ = Toolchain.validate_target_features!(Keyword.get(opts, :target_features))

    effective_triple =
      case Keyword.fetch(cfg, :default_target_triple) do
        {:ok, fallback_triple} -> norm_triple || fallback_triple
        :error -> norm_triple || Toolchain.target_triple([])
      end

    _ = Toolchain.validate_target_abi!(Keyword.get(opts, :target_abi), effective_triple)
    _ = Toolchain.validate_optional_string!(Keyword.get(opts, :cross_cc), :cross_cc)

    if spec_cpu_class == :native and Toolchain.cross_target?(target_triple: effective_triple) do
      raise ArgumentError,
            ":target_cpu \"native\" cannot be used when cross-compiling for #{effective_triple}"
    end

    force? = Keyword.get(opts, :force, false)

    unless is_boolean(force?) do
      raise ArgumentError, "invalid :force option #{inspect(force?)}; expected a boolean"
    end

    hooks = Keyword.get(opts, :hooks, %{})

    unless is_map(hooks) do
      raise ArgumentError, ":hooks option must be a map, got: #{inspect(hooks)}"
    end

    Enum.each(hooks, fn {k, v} ->
      unless is_atom(k) and (is_nil(v) or is_function(v, 1)) do
        raise ArgumentError,
              "invalid :hooks entry #{inspect({k, v})}; expected atom keys and 1-arity functions (or nil)"
      end
    end)

    norm =
      opts
      |> Keyword.put(:device, device)
      |> Keyword.put(:device_id, device_id)
      |> Keyword.put(:sync, sync?)
      |> Keyword.put(:output_backend, output_backend)
      |> Keyword.put(:threads, threads)
      |> Keyword.put(:fuse_matmul_epilogue, fuse_matmul?)
      |> Keyword.put(:allow_tf32, allow_tf32?)
      |> Keyword.put(:metal4_native, metal4_native)
      |> Keyword.put(:gpu_jit, gpu_jit)
      |> Keyword.put(:gpu_memory_mode, gpu_memory_mode)
      |> Keyword.put(:force, force?)
      |> Keyword.put(:hooks, hooks)

    if device == :gpu and Keyword.get(cfg, :freeze_cuda_w4_mma?, true) do
      resolved_cuda_w4_mma =
        Toolchain.cuda_sm80_mma_gpu?(norm) and not Toolchain.apple_metal4_mma_gpu?(norm)

      Keyword.put(norm, :cuda_w4_mma, resolved_cuda_w4_mma)
    else
      norm
    end
  end

  @doc false
  def active_hook_names(hooks) when is_map(hooks) do
    for({name, fun} <- hooks, is_function(fun, 1) or fun == true, do: name)
    |> Enum.sort()
  end

  @doc false
  def active_hook_markers(hooks) when is_map(hooks) do
    Map.new(active_hook_names(hooks), &{&1, true})
  end

  @doc false
  def cache_opts_key(norm_opts) do
    {
      Keyword.fetch!(norm_opts, :device),
      Keyword.fetch!(norm_opts, :device_id),
      Keyword.fetch!(norm_opts, :sync),
      Keyword.fetch!(norm_opts, :output_backend),
      Keyword.fetch!(norm_opts, :threads),
      Keyword.fetch!(norm_opts, :fuse_matmul_epilogue),
      Keyword.fetch!(norm_opts, :allow_tf32),
      Keyword.get(norm_opts, :metal4_native, :auto),
      Keyword.get(norm_opts, :gpu_jit, :auto),
      if(Keyword.fetch!(norm_opts, :device) == :gpu,
        do: Keyword.get(norm_opts, :gpu_memory_mode, :auto),
        else: :auto
      ),
      if(Keyword.fetch!(norm_opts, :device) == :gpu,
        do: Keyword.get(norm_opts, :alloc_mode, :default),
        else: :default
      ),
      Keyword.get(norm_opts, :cuda_graph, true),
      Keyword.get(norm_opts, :inline_builtins, false),
      if(Keyword.fetch!(norm_opts, :device) == :gpu,
        do: Keyword.get(norm_opts, :top_k_max_k, 32),
        else: 32
      ),
      Keyword.get(norm_opts, :__poison_cpu_workspace__, false),
      active_hook_names(Keyword.get(norm_opts, :hooks, %{})),
      Toolchain.compile_opts_key(norm_opts)
    }
  end
end
