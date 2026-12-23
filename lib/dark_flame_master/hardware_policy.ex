defmodule DarkFlameMaster.HardwarePolicy do
  @moduledoc false

  alias DarkFlameMaster.{DeviceGeometry, Toolchain}

  @type w4_mma_caps :: %{
          bf16_small: pos_integer(),
          bf16_large: pos_integer(),
          f16_small: pos_integer(),
          f16_large: pos_integer()
        }

  @type t :: %__MODULE__{
          target_accelerator: String.t() | nil,
          arch: String.t() | nil,
          arch_variant: String.t() | nil,
          geometry: DeviceGeometry.t(),
          apple_fb?: boolean(),
          apple_m5_mma?: boolean(),
          apple_gpu?: boolean(),
          cuda_sm80_mma?: boolean(),
          cuda_sm90?: boolean(),
          cuda_sm103?: boolean(),
          allow_tf32?: boolean(),
          cuda_graph_opt?: boolean(),
          cuda_graph_supported?: boolean(),
          w4_dense_mma_caps: w4_mma_caps(),
          w4_gemv_nr_no_res: 1 | 2
        }

  defstruct target_accelerator: nil,
            arch: nil,
            arch_variant: nil,
            geometry: %DeviceGeometry{},
            apple_fb?: false,
            apple_m5_mma?: false,
            apple_gpu?: false,
            cuda_sm80_mma?: false,
            cuda_sm90?: false,
            cuda_sm103?: false,
            allow_tf32?: true,
            cuda_graph_opt?: true,
            cuda_graph_supported?: true,
            w4_dense_mma_caps: %{
              bf16_small: 384,
              bf16_large: 512,
              f16_small: 96,
              f16_large: 192
            },
            w4_gemv_nr_no_res: 1

  @default_w4_mma_caps %{
    bf16_small: 384,
    bf16_large: 512,
    f16_small: 96,
    f16_large: 192
  }

  # Centralized declarative architecture override table keyed by {arch_family, op}.
  # Measured hardware overrides take precedence over analytical defaults.
  @overrides %{
    # FP8 E4M3FN routing (NT vs NN vs F32 output)
    {"sm_89", :fp8_e4m3_nt} => :vendor_cublaslt,
    {"sm_89", :fp8_e4m3_nn} => :vendor_cublaslt,
    {"sm_89", :fp8_e4m3_f32} => :vendor_cublaslt,
    {"sm_90", :fp8_e4m3_nt} => :native_bf16,
    {"sm_90", :fp8_e4m3_nn} => :vendor_cublaslt,
    {"sm_90", :fp8_e4m3_f32} => :vendor_cublaslt,
    {"sm_100", :fp8_e4m3_nt} => :native_f16,
    {"sm_100", :fp8_e4m3_nn} => :native_f16,
    {"sm_103", :fp8_e4m3_nt} => :native_bf16,
    {"sm_103", :fp8_e4m3_nn} => :vendor_cublaslt,
    {"sm_103", :fp8_e4m3_f32} => :vendor_cublaslt,
    {"sm_120", :fp8_e4m3_nt} => :vendor_cublaslt,
    {"sm_120", :fp8_e4m3_nn} => :vendor_cublaslt,
    {"sm_120", :fp8_e4m3_f32} => :vendor_cublaslt,
    {"sm_121", :fp8_e4m3_nt} => :vendor_cublaslt,
    {"sm_121", :fp8_e4m3_nn} => :vendor_cublaslt,
    {"sm_121", :fp8_e4m3_f32} => :vendor_cublaslt,
    {"mi355x", :fp8_e4m3_nt} => :native_f16,
    {"mi355x", :fp8_e4m3_nn} => :native_f16,
    # FP8 E5M2 routing
    {"sm_90", :fp8_e5m2} => :native_f16,
    {"mi355x", :fp8_e5m2} => :native_f16,
    # Dense W4A16 MMA prefill M thresholds
    {"sm_103", :w4_dense_mma_m_cap} => %{
      bf16_small: 64,
      bf16_large: 64,
      f16_small: 64,
      f16_large: 64
    },
    {"sm_90", :w4_dense_mma_m_cap} => %{
      bf16_small: 128,
      bf16_large: 128,
      f16_small: 96,
      f16_large: 128
    },
    {"sm_120", :w4_dense_mma_m_cap} => %{
      bf16_small: 384,
      bf16_large: 512,
      f16_small: 96,
      f16_large: 192
    },
    {"sm_121", :w4_dense_mma_m_cap} => %{
      bf16_small: 384,
      bf16_large: 512,
      f16_small: 96,
      f16_large: 192
    },
    # W4 GEMV rows-per-pass (bm == 1, no residual)
    {"sm_103", :w4_gemv_nr} => 2,
    {"sm_90", :w4_gemv_nr} => 2,
    {"sm_120", :w4_gemv_nr} => 1,
    {"sm_121", :w4_gemv_nr} => 1,
    # Dense BF16 / F32 GEMM routing notes (GB10 f32 TF32 stays unchanged pending A/B)
    {"sm_121", :f32_gemm_tf32} => :linalg_matmul,
    {"gfx942", :bf16_gemm} => :vendor_blas,
    {"gfx942", :f32_gemm_tf32} => :vendor_blas,
    {"gfx1100", :bf16_gemm} => :vendor_blas,
    {"gfx1100", :f32_gemm_tf32} => :vendor_blas,
    {"apple-m5-metal4", :w4_prefill} => :apple_m5_mma
  }

  # Deterministic arch order for Mojo `comptime if` predicates derived directly from @overrides.
  @arch_sort_key fn
    {"nvidia", "sm_" <> rest} -> {0, String.to_integer(rest), rest}
    {"amdgpu", arch} -> {1, 0, arch}
    {vendor, arch} -> {2, 0, "#{vendor}:#{arch}"}
  end

  @vendor_for_arch fn
    "sm_" <> _ -> "nvidia"
    "mi" <> _ -> "amdgpu"
    "gfx" <> _ -> "amdgpu"
    _ -> "unknown"
  end

  @fp8_vendor_cublaslt_all_arches (for {{arch, :fp8_e4m3_f32}, :vendor_cublaslt} <- @overrides do
                                     {@vendor_for_arch.(arch), arch}
                                   end)
                                  |> Enum.uniq()
                                  |> Enum.sort_by(@arch_sort_key)

  @fp8_vendor_cublaslt_non_native_nt_arches (for {{arch, :fp8_e4m3_nt}, :vendor_cublaslt} <-
                                                   @overrides do
                                               {@vendor_for_arch.(arch), arch}
                                             end)
                                            |> Enum.uniq()
                                            |> Enum.sort_by(@arch_sort_key)

  @fp8_native_bf16_nt_arches (for {{arch, :fp8_e4m3_nt}, :native_bf16} <- @overrides do
                                {@vendor_for_arch.(arch), arch}
                              end)
                             |> Enum.uniq()
                             |> Enum.sort_by(@arch_sort_key)

  @fp8_native_e4m3_f16_arches (for {{arch, :fp8_e4m3_nt}, :native_f16} <- @overrides do
                                 {@vendor_for_arch.(arch), arch}
                               end)
                              |> Enum.uniq()
                              |> Enum.sort_by(@arch_sort_key)

  @fp8_native_e5m2_arches (for {{arch, :fp8_e5m2}, :native_f16} <- @overrides do
                             {@vendor_for_arch.(arch), arch}
                           end)
                          |> Enum.uniq()
                          |> Enum.sort_by(@arch_sort_key)

  @doc false
  @spec overrides() :: %{{String.t(), atom()} => term()}
  def overrides, do: @overrides

  @doc false
  @spec override(String.t() | nil, atom()) :: term()
  def override(arch, op) when is_binary(arch) and is_atom(op) do
    Map.get(@overrides, {arch, op})
  end

  def override(_, _), do: nil

  @doc false
  @spec cache_key(t()) :: tuple()
  def cache_key(%__MODULE__{} = p) do
    {
      p.target_accelerator,
      p.arch,
      p.arch_variant,
      p.apple_fb?,
      p.apple_m5_mma?,
      p.apple_gpu?,
      p.cuda_sm80_mma?,
      p.cuda_sm90?,
      p.cuda_sm103?,
      p.allow_tf32?,
      p.cuda_graph_opt?,
      p.cuda_graph_supported?,
      p.w4_dense_mma_caps,
      p.w4_gemv_nr_no_res
    }
  end

  @doc false
  @spec resolve(keyword()) :: t()
  def resolve(opts \\ []) when is_list(opts) do
    case Keyword.get(opts, :hardware_policy) do
      %__MODULE__{} = existing ->
        resolve_with_injected(existing, Keyword.delete(opts, :hardware_policy))

      _ ->
        do_resolve(opts)
    end
  end

  defp resolve_with_injected(%__MODULE__{} = existing, opts) do
    explicit_accel = Toolchain.explicit_target_accelerator(opts)

    if injected_target_matches?(existing, explicit_accel, opts) do
      merge_explicit_overrides(existing, explicit_accel, opts)
    else
      do_resolve(opts)
    end
  end

  defp injected_target_matches?(
         %__MODULE__{target_accelerator: existing_accel},
         explicit_accel,
         _opts
       )
       when is_binary(explicit_accel) do
    is_binary(existing_accel) and
      DeviceGeometry.normalize_arch(existing_accel) ==
        DeviceGeometry.normalize_arch(explicit_accel)
  end

  defp injected_target_matches?(%__MODULE__{target_accelerator: nil} = existing, nil, opts) do
    host_baseline = resolve_host_target_baseline(opts)

    existing.apple_gpu? == host_baseline.apple_gpu? and
      (existing.arch == host_baseline.arch or
         (existing.apple_gpu? and
            (Keyword.has_key?(opts, :apple_metal4_mma) or
               Keyword.has_key?(opts, :apple_fallback_gpu))))
  end

  defp injected_target_matches?(%__MODULE__{}, nil, _opts), do: false

  defp resolve_host_target_baseline(opts) do
    apple_fb? = Toolchain.apple_fallback_gpu?(opts)
    apple_m5_mma? = Toolchain.apple_metal4_mma_gpu?(opts)
    apple_gpu? = apple_fb? or apple_m5_mma? or :os.type() == {:unix, :darwin}

    resolved_accel =
      cond do
        apple_m5_mma? -> "apple-m5-metal4"
        apple_gpu? -> nil
        :os.type() == {:unix, :linux} -> Toolchain.host_cuda_uniform_sm_arch()
        true -> nil
      end

    arch =
      case resolved_accel do
        nil -> nil
        other -> DeviceGeometry.reference(other).arch
      end

    %{apple_gpu?: apple_gpu?, arch: arch}
  end

  defp merge_explicit_overrides(%__MODULE__{} = existing, explicit_accel, opts) do
    allow_tf32? =
      case Keyword.fetch(opts, :allow_tf32) do
        {:ok, v} when is_boolean(v) -> v
        _ -> existing.allow_tf32?
      end

    cuda_graph_opt? =
      case Keyword.fetch(opts, :cuda_graph) do
        {:ok, v} when is_boolean(v) -> v
        _ -> existing.cuda_graph_opt?
      end

    apple_fb? =
      case Keyword.fetch(opts, :apple_fallback_gpu) do
        {:ok, v} when is_boolean(v) -> v
        _ -> existing.apple_fb?
      end

    apple_m5_mma? =
      case Keyword.fetch(opts, :apple_metal4_mma) do
        {:ok, v} when is_boolean(v) -> v
        _ -> existing.apple_m5_mma?
      end

    cuda_sm80_mma? =
      case Keyword.fetch(opts, :cuda_w4_mma) do
        {:ok, v} when is_boolean(v) -> v and not apple_m5_mma?
        _ -> if(apple_m5_mma?, do: false, else: existing.cuda_sm80_mma?)
      end

    {arch, arch_variant, base_geom} =
      if is_nil(explicit_accel) and apple_m5_mma? != existing.apple_m5_mma? do
        if apple_m5_mma? do
          g = DeviceGeometry.reference("apple-m5-metal4")
          {g.arch, g.arch_variant, g}
        else
          g = %DeviceGeometry{
            api: :metal,
            vendor: :apple,
            arch: nil,
            arch_variant: nil,
            simd_width: 32,
            unified_mem: true,
            supports_host_wrap: true,
            source: :fallback
          }

          {nil, nil, g}
        end
      else
        {existing.arch, existing.arch_variant, existing.geometry}
      end

    geom =
      case Keyword.get(opts, :device_geometry_facts) do
        %{} = facts -> DeviceGeometry.refine(base_geom, facts)
        _ -> base_geom
      end

    apple_gpu? =
      case explicit_accel do
        accel when is_binary(accel) -> Regex.match?(~r/\b(?:apple|metal)/i, accel)
        nil -> apple_fb? or apple_m5_mma? or :os.type() == {:unix, :darwin}
      end

    cuda_graph_supported? =
      not apple_gpu? and not apple_fb? and not apple_m5_mma? and geom.vendor != :amd

    {w4_caps, w4_nr} =
      if geom == existing.geometry and arch == existing.arch do
        {existing.w4_dense_mma_caps, existing.w4_gemv_nr_no_res}
      else
        {resolve_w4_dense_mma_caps(arch, geom), resolve_w4_gemv_nr_no_res(arch, geom)}
      end

    %{
      existing
      | target_accelerator: explicit_accel,
        arch: arch,
        arch_variant: arch_variant,
        geometry: geom,
        apple_fb?: apple_fb?,
        apple_m5_mma?: apple_m5_mma?,
        apple_gpu?: apple_gpu?,
        cuda_sm80_mma?: cuda_sm80_mma?,
        allow_tf32?: allow_tf32?,
        cuda_graph_opt?: cuda_graph_opt?,
        cuda_graph_supported?: cuda_graph_supported?,
        w4_dense_mma_caps: w4_caps,
        w4_gemv_nr_no_res: w4_nr
    }
  end

  defp do_resolve(opts) do
    explicit_accel = Toolchain.explicit_target_accelerator(opts)
    apple_fb? = Toolchain.apple_fallback_gpu?(opts)
    apple_m5_mma? = Toolchain.apple_metal4_mma_gpu?(opts)
    cuda_sm80_mma? = Toolchain.cuda_sm80_mma_gpu?(opts) and not apple_m5_mma?
    allow_tf32? = Keyword.get(opts, :allow_tf32, true)
    cuda_graph_opt? = Keyword.get(opts, :cuda_graph, true)

    apple_gpu? =
      case explicit_accel do
        accel when is_binary(accel) ->
          Regex.match?(~r/\b(?:apple|metal)/i, accel)

        nil ->
          apple_fb? or apple_m5_mma? or :os.type() == {:unix, :darwin}
      end

    resolved_accel =
      cond do
        is_binary(explicit_accel) ->
          explicit_accel

        apple_m5_mma? ->
          "apple-m5-metal4"

        apple_gpu? ->
          nil

        :os.type() == {:unix, :linux} ->
          Toolchain.host_cuda_uniform_sm_arch()

        true ->
          nil
      end

    base_geom =
      case resolved_accel do
        nil when apple_gpu? ->
          %DeviceGeometry{
            api: :metal,
            vendor: :apple,
            arch: nil,
            arch_variant: nil,
            simd_width: 32,
            unified_mem: true,
            supports_host_wrap: true,
            source: :fallback
          }

        other ->
          DeviceGeometry.reference(other)
      end

    geom =
      case Keyword.get(opts, :device_geometry_facts) do
        %{} = facts -> DeviceGeometry.refine(base_geom, facts)
        _ -> base_geom
      end

    arch = geom.arch
    cuda_sm90? = arch == "sm_90" or (is_nil(explicit_accel) and Toolchain.cuda_sm90_gpu?(opts))
    cuda_sm103? = arch == "sm_103"

    cuda_graph_supported? =
      not apple_gpu? and not apple_fb? and not apple_m5_mma? and geom.vendor != :amd

    %__MODULE__{
      target_accelerator: explicit_accel,
      arch: arch,
      arch_variant: geom.arch_variant,
      geometry: geom,
      apple_fb?: apple_fb?,
      apple_m5_mma?: apple_m5_mma?,
      apple_gpu?: apple_gpu?,
      cuda_sm80_mma?: cuda_sm80_mma?,
      cuda_sm90?: cuda_sm90?,
      cuda_sm103?: cuda_sm103?,
      allow_tf32?: allow_tf32?,
      cuda_graph_opt?: cuda_graph_opt?,
      cuda_graph_supported?: cuda_graph_supported?,
      w4_dense_mma_caps: resolve_w4_dense_mma_caps(arch, geom),
      w4_gemv_nr_no_res: resolve_w4_gemv_nr_no_res(arch, geom)
    }
  end

  defp resolve_w4_dense_mma_caps(arch, geom) do
    case override(arch, :w4_dense_mma_m_cap) do
      %{} = caps ->
        caps

      nil ->
        case DeviceGeometry.analytical_w4_mma_m_cap(geom) do
          cap when is_integer(cap) ->
            %{
              bf16_small: cap,
              bf16_large: cap,
              f16_small: min(96, cap),
              f16_large: min(192, cap)
            }

          nil ->
            @default_w4_mma_caps
        end
    end
  end

  defp resolve_w4_gemv_nr_no_res(arch, geom) do
    case override(arch, :w4_gemv_nr) do
      nr when nr in [1, 2] ->
        nr

      nil ->
        case DeviceGeometry.analytical_w4_gemv_nr(geom) do
          nr when nr in [1, 2] -> nr
          nil -> 1
        end
    end
  end

  @doc false
  @spec w4_dense_mma_m_cap(t(), tuple(), boolean()) :: pos_integer()
  def w4_dense_mma_m_cap(%__MODULE__{w4_dense_mma_caps: caps}, {:f, 16}, nk_small?) do
    if nk_small?, do: caps.f16_small, else: caps.f16_large
  end

  def w4_dense_mma_m_cap(%__MODULE__{w4_dense_mma_caps: caps}, _dtype, nk_small?) do
    if nk_small?, do: caps.bf16_small, else: caps.bf16_large
  end

  @doc false
  @spec w4_gemv_nr(t(), keyword()) :: 1 | 2
  def w4_gemv_nr(%__MODULE__{w4_gemv_nr_no_res: nr_no_res}, opts) when is_list(opts) do
    bits = Keyword.fetch!(opts, :bits)
    bm = Keyword.fetch!(opts, :bm)
    has_residual? = Keyword.get(opts, :has_residual?, false)

    cond do
      bm > 1 -> 1
      bits == 4 and not has_residual? -> nr_no_res
      bits == 4 -> 1
      true -> 2
    end
  end

  @doc false
  @spec cuda_graph_enabled?(t()) :: boolean()
  def cuda_graph_enabled?(%__MODULE__{
        cuda_graph_opt?: opt?,
        cuda_graph_supported?: supported?
      }) do
    opt? and supported?
  end

  @doc false
  @spec fp8_route(t(), map()) ::
          :apple_fallback | :native_bf16 | :native_f16 | :vendor_cublaslt | :upcast_fallback
  def fp8_route(%__MODULE__{apple_fb?: true}, _ctx), do: :apple_fallback

  def fp8_route(
        %__MODULE__{arch: arch},
        %{
          lhs_type: lhs_type,
          out_type: out_type,
          transpose_b?: transpose_b?
        } = ctx
      ) do
    aligned? = Map.get(ctx, :aligned?, true)

    cond do
      lhs_type == {:f8_e4m3fn, 8} and out_type == {:f, 32} ->
        if aligned? and override(arch, :fp8_e4m3_f32) == :vendor_cublaslt,
          do: :vendor_cublaslt,
          else: :upcast_fallback

      lhs_type == {:f8_e4m3fn, 8} and transpose_b? and out_type != {:f, 16} ->
        case override(arch, :fp8_e4m3_nt) do
          :native_bf16 -> :native_bf16
          :native_f16 -> :native_f16
          :vendor_cublaslt when aligned? -> :vendor_cublaslt
          _ -> :upcast_fallback
        end

      lhs_type == {:f8_e4m3fn, 8} ->
        case override(arch, :fp8_e4m3_nn) do
          :native_f16 -> :native_f16
          :vendor_cublaslt when aligned? -> :vendor_cublaslt
          _ -> :upcast_fallback
        end

      lhs_type == {:f, 8} and out_type == {:f, 32} ->
        :upcast_fallback

      lhs_type == {:f, 8} ->
        case override(arch, :fp8_e5m2) do
          :native_f16 -> :native_f16
          _ -> :upcast_fallback
        end

      true ->
        :upcast_fallback
    end
  end

  @doc false
  @spec decide(t(), atom(), map()) :: term()
  def decide(%__MODULE__{} = policy, :w4_dense_mma_m_cap, ctx) when is_map(ctx) do
    w4_dense_mma_m_cap(policy, Map.get(ctx, :type, {:bf, 16}), Map.get(ctx, :nk_small?, false))
  end

  def decide(%__MODULE__{} = policy, :w4_gemv_nr, ctx) when is_map(ctx) do
    w4_gemv_nr(policy,
      bits: Map.get(ctx, :bits, 4),
      bm: Map.get(ctx, :bm, 1),
      has_residual?: Map.get(ctx, :has_residual?, false)
    )
  end

  def decide(%__MODULE__{} = policy, :fp8_gemm, ctx) when is_map(ctx) do
    fp8_route(policy, ctx)
  end

  def decide(%__MODULE__{} = policy, :cuda_graph, _ctx) do
    cuda_graph_enabled?(policy)
  end

  def decide(%__MODULE__{apple_m5_mma?: true}, :w4_prefill, _ctx), do: :apple_m5_mma

  def decide(%__MODULE__{apple_m5_mma?: false, geometry: %{vendor: :apple}}, :w4_prefill, _ctx),
    do: nil

  def decide(%__MODULE__{arch: arch}, op, _ctx) when is_atom(op) do
    override(arch, op)
  end

  @doc false
  @spec mojo_cond(atom(), keyword()) :: String.t()
  def mojo_cond(kind, opts \\ [])

  def mojo_cond(:amd_gpu, _opts) do
    ~s|_accelerator_arch().startswith("amdgpu:") or _accelerator_arch().startswith("amd:") or _accelerator_arch().startswith("gfx") or _accelerator_arch().startswith("mi")|
  end

  def mojo_cond(:amd_gfx10, _opts) do
    ~s|_accelerator_arch().startswith("amdgpu:gfx10") or _accelerator_arch().startswith("amd:gfx10") or _accelerator_arch().startswith("gfx10")|
  end

  def mojo_cond(:nvidia_gpu, _opts) do
    ~s|_accelerator_arch().startswith("nvidia:") or _accelerator_arch().startswith("sm_")|
  end

  def mojo_cond(:apple_gpu, _opts) do
    ~s|_accelerator_arch().startswith("metal") or _accelerator_arch().startswith("apple")|
  end

  def mojo_cond(:arch_eq, opts) do
    arch_eq_expr(Keyword.fetch!(opts, :vendor), Keyword.fetch!(opts, :arch))
  end

  def mojo_cond(:fp8_e4m3_vendor_cublaslt, opts) do
    include_native_nt_archs? = Keyword.get(opts, :include_native_nt_archs?, true)

    arches =
      if include_native_nt_archs?,
        do: @fp8_vendor_cublaslt_all_arches,
        else: @fp8_vendor_cublaslt_non_native_nt_arches

    join_arch_conds(arches)
  end

  def mojo_cond(:fp8_e4m3_native_bf16_nt, _opts) do
    join_arch_conds(@fp8_native_bf16_nt_arches)
  end

  def mojo_cond(:fp8_e4m3_native_f16, opts) do
    arches =
      if Keyword.get(opts, :include_sm90?, false),
        do: [{"nvidia", "sm_90"} | @fp8_native_e4m3_f16_arches],
        else: @fp8_native_e4m3_f16_arches

    join_arch_conds(arches)
  end

  def mojo_cond(:fp8_e5m2_native, _opts) do
    join_arch_conds(@fp8_native_e5m2_arches)
  end

  defp join_arch_conds(arches) do
    arches
    |> Enum.map(fn {vendor, short} -> arch_eq_expr(vendor, short) end)
    |> Enum.join(" or ")
  end

  defp arch_eq_expr("nvidia", "sm_" <> num = short) do
    ~s|(_accelerator_arch() == "nvidia:#{short}" or _accelerator_arch() == "nvidia:#{short}a" or _accelerator_arch() == "nvidia:#{short}f" or _accelerator_arch() == "nvidia:#{num}" or _accelerator_arch() == "nvidia:#{num}a" or _accelerator_arch() == "nvidia:#{num}f" or _accelerator_arch() == "#{short}" or _accelerator_arch() == "#{short}a" or _accelerator_arch() == "#{short}f")|
  end

  defp arch_eq_expr("amdgpu", short) do
    ~s|(_accelerator_arch() == "amdgpu:#{short}" or _accelerator_arch() == "amd:#{short}" or _accelerator_arch() == "#{short}")|
  end

  defp arch_eq_expr(vendor, short) do
    ~s|(_accelerator_arch() == "#{vendor}:#{short}" or _accelerator_arch() == "#{short}")|
  end
end
