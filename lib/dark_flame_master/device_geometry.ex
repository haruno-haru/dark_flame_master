defmodule DarkFlameMaster.DeviceGeometry do
  @moduledoc false

  @type api :: :cuda | :hip | :metal | nil
  @type vendor :: :nvidia | :amd | :apple | nil
  @type source :: :reference | :refined | :fallback

  @type t :: %__MODULE__{
          api: api(),
          vendor: vendor(),
          arch: String.t() | nil,
          arch_variant: String.t() | nil,
          compute_units: pos_integer() | nil,
          cu_clock_mhz: number() | nil,
          mem_bw_gbps: float() | nil,
          smem_per_cu_bytes: pos_integer() | nil,
          l2_bytes: pos_integer() | nil,
          simd_width: pos_integer(),
          unified_mem: boolean(),
          supports_host_wrap: boolean(),
          mma_gen: atom() | nil,
          source: source()
        }

  defstruct api: nil,
            vendor: nil,
            arch: nil,
            arch_variant: nil,
            compute_units: nil,
            cu_clock_mhz: nil,
            mem_bw_gbps: nil,
            smem_per_cu_bytes: nil,
            l2_bytes: nil,
            simd_width: 32,
            unified_mem: false,
            supports_host_wrap: false,
            mma_gen: nil,
            source: :fallback

  # Analytical roofline constant K_M calibrated against measured CUDA devices
  # (max_m = pow2_round(K_M / B) clamped to [64, 512], where B = bytes per CU-cycle).
  @w4_mma_km 1640.0
  @w4_mma_b_cap_64 @w4_mma_km / (64.0 * :math.sqrt(2.0))
  @w4_mma_b_cap_128 @w4_mma_km / (128.0 * :math.sqrt(2.0))
  @w4_mma_b_cap_256 @w4_mma_km / (256.0 * :math.sqrt(2.0))

  # Reference geometry profiles populated from measured hardware dumps.
  # Unmeasured numeric fields remain nil rather than guessed.
  @reference_profiles %{
    "sm_90" => %{
      api: :cuda,
      vendor: :nvidia,
      arch: "sm_90",
      compute_units: 132,
      cu_clock_mhz: 1980,
      mem_bw_gbps: 3350.0,
      smem_per_cu_bytes: 233_472,
      l2_bytes: 52_428_800,
      simd_width: 32,
      unified_mem: false,
      supports_host_wrap: false,
      mma_gen: :hopper_wgmma,
      source: :reference
    },
    "sm_103" => %{
      api: :cuda,
      vendor: :nvidia,
      arch: "sm_103",
      compute_units: 148,
      cu_clock_mhz: 2032,
      mem_bw_gbps: 7672.0,
      smem_per_cu_bytes: 233_472,
      l2_bytes: 132_644_864,
      simd_width: 32,
      unified_mem: false,
      supports_host_wrap: false,
      mma_gen: :blackwell_tcgen05,
      source: :reference
    },
    "sm_120" => %{
      api: :cuda,
      vendor: :nvidia,
      arch: "sm_120",
      compute_units: 170,
      cu_clock_mhz: 3150,
      mem_bw_gbps: 1792.0,
      smem_per_cu_bytes: 102_400,
      l2_bytes: 100_663_296,
      simd_width: 32,
      unified_mem: false,
      supports_host_wrap: false,
      mma_gen: :blackwell_mma,
      source: :reference
    },
    "sm_121" => %{
      api: :cuda,
      vendor: :nvidia,
      arch: "sm_121",
      compute_units: 48,
      cu_clock_mhz: 3003,
      mem_bw_gbps: 273.0,
      smem_per_cu_bytes: 102_400,
      l2_bytes: 25_165_824,
      simd_width: 32,
      unified_mem: true,
      supports_host_wrap: false,
      mma_gen: :blackwell_mma,
      source: :reference
    },
    "gfx942" => %{
      api: :hip,
      vendor: :amd,
      arch: "gfx942",
      compute_units: nil,
      cu_clock_mhz: nil,
      mem_bw_gbps: nil,
      smem_per_cu_bytes: 65_536,
      l2_bytes: nil,
      simd_width: 64,
      unified_mem: false,
      supports_host_wrap: false,
      mma_gen: :amd_mfma,
      source: :reference
    },
    "gfx1100" => %{
      api: :hip,
      vendor: :amd,
      arch: "gfx1100",
      compute_units: nil,
      cu_clock_mhz: nil,
      mem_bw_gbps: nil,
      smem_per_cu_bytes: nil,
      l2_bytes: nil,
      simd_width: 32,
      unified_mem: false,
      supports_host_wrap: false,
      mma_gen: :amd_wmma,
      source: :reference
    },
    "apple-m5-metal4" => %{
      api: :metal,
      vendor: :apple,
      arch: "apple-m5-metal4",
      compute_units: 40,
      cu_clock_mhz: nil,
      mem_bw_gbps: 614.0,
      smem_per_cu_bytes: 16_384,
      l2_bytes: nil,
      simd_width: 32,
      unified_mem: true,
      supports_host_wrap: true,
      mma_gen: :apple_metal4_nax,
      source: :reference
    }
  }

  @doc false
  @spec w4_mma_km() :: float()
  def w4_mma_km, do: @w4_mma_km

  @doc false
  @spec reference_arches() :: [String.t()]
  def reference_arches, do: Map.keys(@reference_profiles) |> Enum.sort()

  @doc false
  @spec normalize_arch(String.t() | nil) :: {vendor(), String.t() | nil, String.t() | nil}
  def normalize_arch(nil), do: {nil, nil, nil}

  def normalize_arch(accel) when is_binary(accel) do
    raw = accel |> String.trim() |> String.downcase()

    cond do
      raw == "" ->
        {nil, nil, nil}

      match =
          Regex.run(
            ~r/^(?:nvidia:(?:sm_)?)?sm_([1-9]\d{1,2})([af]?)$|^nvidia:([1-9]\d{1,2})([af]?)$/,
            raw
          ) ->
        {sm_str, suffix} =
          case match do
            [_, s, suf] when s != "" -> {s, suf}
            [_, "", "", s, suf] when s != "" -> {s, suf}
          end

        base = "sm_#{sm_str}"
        variant = if suffix in ["a", "f"], do: base <> suffix, else: base
        {:nvidia, base, variant}

      raw == "cuda" ->
        {:nvidia, "cuda", "cuda"}

      match = Regex.run(~r/^(?:amdgpu:|amd:)?(gfx\d+[a-z0-9]*|mi\d+[a-z0-9]*)$/, raw) ->
        [_, token] = match
        base = if token == "mi300x", do: "gfx942", else: token
        {:amd, base, token}

      match = Regex.run(~r/^apple[-:]([am]\d+)(-metal4)?$/, raw) ->
        [_, chip | rest] = match
        m4 = if rest == ["-metal4"], do: "-metal4", else: ""
        base = "apple-#{chip}#{m4}"
        {:apple, base, base}

      raw == "applegpu_g17s" ->
        {:apple, "apple-m5-metal4", "applegpu_g17s"}

      String.starts_with?(raw, "apple") or String.starts_with?(raw, "metal") ->
        {:apple, raw, raw}

      true ->
        {nil, raw, raw}
    end
  end

  @doc false
  @spec reference(String.t() | nil) :: t()
  def reference(accel) do
    {vendor, arch, variant} = normalize_arch(accel)

    case Map.get(@reference_profiles, arch) do
      %{} = profile ->
        struct(__MODULE__, Map.put(profile, :arch_variant, variant))

      nil ->
        fallback_profile(vendor, arch, variant)
    end
  end

  @doc false
  @spec refine(t(), map()) :: t()
  def refine(%__MODULE__{} = geom, facts) when is_map(facts) do
    clock_mhz =
      cond do
        is_number(facts[:cu_clock_mhz]) and facts[:cu_clock_mhz] > 0 ->
          facts[:cu_clock_mhz]

        is_number(facts[:max_freq_khz]) and facts[:max_freq_khz] > 0 ->
          facts[:max_freq_khz] / 1000.0

        true ->
          nil
      end

    unified =
      cond do
        is_boolean(facts[:unified_mem]) -> facts[:unified_mem]
        is_boolean(facts[:unified_memory]) -> facts[:unified_memory]
        facts[:memory_model] == :unified -> true
        facts[:memory_model] == :discrete -> false
        true -> nil
      end

    updates =
      [
        {:compute_units, positive_int(facts[:compute_units])},
        {:cu_clock_mhz, clock_mhz},
        {:mem_bw_gbps, positive_float(facts[:mem_bw_gbps])},
        {:smem_per_cu_bytes, positive_int(facts[:smem_per_cu_bytes])},
        {:l2_bytes, positive_int(facts[:l2_bytes])},
        {:unified_mem, unified},
        {:supports_host_wrap, bool_or_nil(Map.get(facts, :supports_host_wrap, facts[:host_wrap]))}
      ]
      |> Enum.reject(fn {_k, v} -> is_nil(v) end)

    case updates do
      [] ->
        geom

      _ ->
        updated = struct(geom, updates)
        if updated == geom, do: geom, else: %{updated | source: :refined}
    end
  end

  @doc false
  @spec bytes_per_cu_cycle(t()) :: float() | nil
  def bytes_per_cu_cycle(%__MODULE__{
        mem_bw_gbps: bw,
        compute_units: cus,
        cu_clock_mhz: clk
      })
      when is_number(bw) and bw > 0 and is_integer(cus) and cus > 0 and is_number(clk) and
             clk > 0 do
    bw * 1000.0 / (cus * clk)
  end

  def bytes_per_cu_cycle(%__MODULE__{}), do: nil

  @doc false
  @spec analytical_w4_mma_m_cap(t()) :: 64 | 128 | 256 | 512 | nil
  def analytical_w4_mma_m_cap(%__MODULE__{} = geom) do
    case bytes_per_cu_cycle(geom) do
      nil ->
        nil

      b when b >= @w4_mma_b_cap_64 ->
        64

      b when b >= @w4_mma_b_cap_128 ->
        128

      b when b >= @w4_mma_b_cap_256 ->
        256

      _b ->
        512
    end
  end

  @doc false
  @spec analytical_w4_gemv_nr(t()) :: 1 | 2 | nil
  def analytical_w4_gemv_nr(%__MODULE__{} = geom) do
    case bytes_per_cu_cycle(geom) do
      nil -> nil
      b when b >= 6.5 -> 2
      _b -> 1
    end
  end

  defp fallback_profile(:nvidia, arch, variant) do
    sm =
      case arch do
        "sm_" <> rest ->
          case Integer.parse(rest) do
            {n, ""} -> n
            _ -> nil
          end

        _ ->
          nil
      end

    mma_gen =
      cond do
        is_integer(sm) and sm >= 120 -> :blackwell_mma
        is_integer(sm) and sm >= 100 -> :blackwell_tcgen05
        is_integer(sm) and sm >= 90 -> :hopper_wgmma
        is_integer(sm) and sm >= 80 -> :ampere_mma
        true -> nil
      end

    %__MODULE__{
      api: :cuda,
      vendor: :nvidia,
      arch: arch,
      arch_variant: variant,
      simd_width: 32,
      unified_mem: false,
      supports_host_wrap: false,
      mma_gen: mma_gen,
      source: :fallback
    }
  end

  defp fallback_profile(:amd, arch, variant) do
    cdna? =
      is_binary(arch) and
        (String.starts_with?(arch, "gfx9") or String.starts_with?(arch, "mi"))

    %__MODULE__{
      api: :hip,
      vendor: :amd,
      arch: arch,
      arch_variant: variant,
      simd_width: if(cdna?, do: 64, else: 32),
      unified_mem: false,
      supports_host_wrap: false,
      mma_gen: if(cdna?, do: :amd_mfma, else: nil),
      source: :fallback
    }
  end

  defp fallback_profile(:apple, arch, variant) do
    m5_metal4? = is_binary(arch) and Regex.match?(~r/^apple-m([5-9]|\d{2,})-metal4$/, arch)

    %__MODULE__{
      api: :metal,
      vendor: :apple,
      arch: arch,
      arch_variant: variant,
      simd_width: 32,
      unified_mem: true,
      supports_host_wrap: true,
      mma_gen: if(m5_metal4?, do: :apple_metal4_nax, else: nil),
      source: :fallback
    }
  end

  defp fallback_profile(vendor, arch, variant) do
    %__MODULE__{
      api: nil,
      vendor: vendor,
      arch: arch,
      arch_variant: variant,
      simd_width: 32,
      unified_mem: false,
      supports_host_wrap: false,
      mma_gen: nil,
      source: :fallback
    }
  end

  defp positive_int(v) when is_integer(v) and v > 0, do: v
  defp positive_int(_), do: nil

  defp positive_float(v) when is_number(v) and v > 0, do: v * 1.0
  defp positive_float(_), do: nil

  defp bool_or_nil(v) when is_boolean(v), do: v
  defp bool_or_nil(_), do: nil
end
