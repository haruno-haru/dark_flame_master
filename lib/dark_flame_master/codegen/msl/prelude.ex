defmodule DarkFlameMaster.Codegen.MSL.Prelude do
  @moduledoc false

  @header """
  #pragma METAL fp contract(off)
  #include <metal_stdlib>
  using namespace metal;
  """

  @helper_order [
    :fmax_fmin,
    :shfl64,
    :int_wrap,
    :int_divrem,
    :int_shift,
    :int_pow,
    :frem_f32,
    :ftoi,
    :i2bf16,
    :special_math,
    :pow,
    :erf,
    :erf_inv
  ]

  @doc """
  Emits the MSL header plus only the helper definitions requested in `helpers`.
  """
  @spec emit(MapSet.t(atom()) | [atom()]) :: binary()
  def emit(helpers) do
    set =
      helpers
      |> MapSet.new()
      |> expand_dependencies()

    parts =
      for tag <- @helper_order, MapSet.member?(set, tag) do
        helper_def(tag)
      end

    IO.iodata_to_binary([@header, Enum.map(parts, &["\n", &1, "\n"])])
  end

  defp expand_dependencies(set) do
    set =
      if MapSet.member?(set, :erf_inv) do
        set |> MapSet.put(:erf) |> MapSet.put(:special_math)
      else
        set
      end

    set
  end

  defp helper_def(:fmax_fmin) do
    """
    static inline float dfm_fmax_f32(float a, float b) {
        return (isnan(a) || isnan(b)) ? (a + b) : fmax(a, b);
    }
    static inline float dfm_fmin_f32(float a, float b) {
        return (isnan(a) || isnan(b)) ? (a + b) : fmin(a, b);
    }
    static inline half dfm_fmax_f16(half a, half b) {
        return (isnan(a) || isnan(b)) ? (a + b) : fmax(a, b);
    }
    static inline half dfm_fmin_f16(half a, half b) {
        return (isnan(a) || isnan(b)) ? (a + b) : fmin(a, b);
    }
    """
    |> String.trim_trailing()
  end

  defp helper_def(:shfl64) do
    """
    static inline uint64_t dfm_shfl_down_u64(uint64_t v, uint delta) {
        uint32_t lo = simd_shuffle_down(uint32_t(v), delta);
        uint32_t hi = simd_shuffle_down(uint32_t(v >> 32u), delta);
        return (uint64_t(hi) << 32u) | uint64_t(lo);
    }
    static inline int64_t dfm_shfl_down_s64(int64_t v, uint delta) {
        return as_type<int64_t>(dfm_shfl_down_u64(as_type<uint64_t>(v), delta));
    }
    """
    |> String.trim_trailing()
  end

  defp helper_def(:int_wrap) do
    """
    static inline int8_t dfm_add_s8(int8_t a, int8_t b) { return as_type<int8_t>(uint8_t(uint32_t(as_type<uint8_t>(a)) + uint32_t(as_type<uint8_t>(b)))); }
    static inline int8_t dfm_sub_s8(int8_t a, int8_t b) { return as_type<int8_t>(uint8_t(uint32_t(as_type<uint8_t>(a)) - uint32_t(as_type<uint8_t>(b)))); }
    static inline int8_t dfm_mul_s8(int8_t a, int8_t b) { return as_type<int8_t>(uint8_t(uint32_t(as_type<uint8_t>(a)) * uint32_t(as_type<uint8_t>(b)))); }
    static inline int8_t dfm_neg_s8(int8_t a) { return as_type<int8_t>(uint8_t(0u - uint32_t(as_type<uint8_t>(a)))); }
    static inline int8_t dfm_abs_s8(int8_t a) { return (a < int8_t(0)) ? dfm_neg_s8(a) : a; }

    static inline int16_t dfm_add_s16(int16_t a, int16_t b) { return as_type<int16_t>(uint16_t(uint32_t(as_type<uint16_t>(a)) + uint32_t(as_type<uint16_t>(b)))); }
    static inline int16_t dfm_sub_s16(int16_t a, int16_t b) { return as_type<int16_t>(uint16_t(uint32_t(as_type<uint16_t>(a)) - uint32_t(as_type<uint16_t>(b)))); }
    static inline int16_t dfm_mul_s16(int16_t a, int16_t b) { return as_type<int16_t>(uint16_t(uint32_t(as_type<uint16_t>(a)) * uint32_t(as_type<uint16_t>(b)))); }
    static inline int16_t dfm_neg_s16(int16_t a) { return as_type<int16_t>(uint16_t(0u - uint32_t(as_type<uint16_t>(a)))); }
    static inline int16_t dfm_abs_s16(int16_t a) { return (a < int16_t(0)) ? dfm_neg_s16(a) : a; }

    static inline int32_t dfm_add_s32(int32_t a, int32_t b) { return as_type<int32_t>(as_type<uint32_t>(a) + as_type<uint32_t>(b)); }
    static inline int32_t dfm_sub_s32(int32_t a, int32_t b) { return as_type<int32_t>(as_type<uint32_t>(a) - as_type<uint32_t>(b)); }
    static inline int32_t dfm_mul_s32(int32_t a, int32_t b) { return as_type<int32_t>(as_type<uint32_t>(a) * as_type<uint32_t>(b)); }
    static inline int32_t dfm_neg_s32(int32_t a) { return as_type<int32_t>(0u - as_type<uint32_t>(a)); }
    static inline int32_t dfm_abs_s32(int32_t a) { return (a < 0) ? dfm_neg_s32(a) : a; }

    static inline int64_t dfm_add_s64(int64_t a, int64_t b) { return as_type<int64_t>(as_type<uint64_t>(a) + as_type<uint64_t>(b)); }
    static inline int64_t dfm_sub_s64(int64_t a, int64_t b) { return as_type<int64_t>(as_type<uint64_t>(a) - as_type<uint64_t>(b)); }
    static inline int64_t dfm_mul_s64(int64_t a, int64_t b) { return as_type<int64_t>(as_type<uint64_t>(a) * as_type<uint64_t>(b)); }
    static inline int64_t dfm_neg_s64(int64_t a) { return as_type<int64_t>(0ul - as_type<uint64_t>(a)); }
    static inline int64_t dfm_abs_s64(int64_t a) { return (a < 0L) ? dfm_neg_s64(a) : a; }

    static inline uint8_t dfm_add_u8(uint8_t a, uint8_t b) { return uint8_t(uint32_t(a) + uint32_t(b)); }
    static inline uint8_t dfm_sub_u8(uint8_t a, uint8_t b) { return uint8_t(uint32_t(a) - uint32_t(b)); }
    static inline uint8_t dfm_mul_u8(uint8_t a, uint8_t b) { return uint8_t(uint32_t(a) * uint32_t(b)); }
    static inline uint8_t dfm_neg_u8(uint8_t a) { return uint8_t(0u - uint32_t(a)); }

    static inline uint16_t dfm_add_u16(uint16_t a, uint16_t b) { return uint16_t(uint32_t(a) + uint32_t(b)); }
    static inline uint16_t dfm_sub_u16(uint16_t a, uint16_t b) { return uint16_t(uint32_t(a) - uint32_t(b)); }
    static inline uint16_t dfm_mul_u16(uint16_t a, uint16_t b) { return uint16_t(uint32_t(a) * uint32_t(b)); }
    static inline uint16_t dfm_neg_u16(uint16_t a) { return uint16_t(0u - uint32_t(a)); }

    static inline uint32_t dfm_add_u32(uint32_t a, uint32_t b) { return a + b; }
    static inline uint32_t dfm_sub_u32(uint32_t a, uint32_t b) { return a - b; }
    static inline uint32_t dfm_mul_u32(uint32_t a, uint32_t b) { return a * b; }
    static inline uint32_t dfm_neg_u32(uint32_t a) { return 0u - a; }

    static inline uint64_t dfm_add_u64(uint64_t a, uint64_t b) { return a + b; }
    static inline uint64_t dfm_sub_u64(uint64_t a, uint64_t b) { return a - b; }
    static inline uint64_t dfm_mul_u64(uint64_t a, uint64_t b) { return a * b; }
    static inline uint64_t dfm_neg_u64(uint64_t a) { return 0ul - a; }
    """
    |> String.trim_trailing()
  end

  defp helper_def(:int_divrem) do
    """
    template <typename S, typename U>
    static inline S dfm_sdiv_t(S a, S b) {
        const S kmin = as_type<S>(U(uint64_t(1ul) << (sizeof(U) * 8u - 1u)));
        bool is_zero = (b == S(0));
        bool is_ovf = (a == kmin && b == S(-1));
        S safe_b = (is_zero || is_ovf) ? S(1) : b;
        S q = S(a / safe_b);
        return is_zero ? S(0) : (is_ovf ? a : q);
    }
    template <typename S, typename U>
    static inline S dfm_srem_t(S a, S b) {
        const S kmin = as_type<S>(U(uint64_t(1ul) << (sizeof(U) * 8u - 1u)));
        bool is_zero = (b == S(0));
        bool is_ovf = (a == kmin && b == S(-1));
        S safe_b = (is_zero || is_ovf) ? S(1) : b;
        S r = S(a % safe_b);
        return (is_zero || is_ovf) ? S(0) : r;
    }
    template <typename U>
    static inline U dfm_udiv_t(U a, U b) {
        bool is_zero = (b == U(0));
        U safe_b = is_zero ? U(1) : b;
        return is_zero ? U(0) : U(a / safe_b);
    }
    template <typename U>
    static inline U dfm_urem_t(U a, U b) {
        bool is_zero = (b == U(0));
        U safe_b = is_zero ? U(1) : b;
        return is_zero ? U(0) : U(a % safe_b);
    }
    """
    |> String.trim_trailing()
  end

  defp helper_def(:int_shift) do
    """
    template <typename S, typename U>
    static inline S dfm_sshl_t(S a, S b) {
        constexpr uint64_t W = sizeof(U) * 8ul;
        uint64_t s = uint64_t(as_type<U>(b));
        if (s >= W) return S(0);
        return as_type<S>(U(uint64_t(as_type<U>(a)) << uint32_t(s)));
    }
    template <typename S, typename U>
    static inline S dfm_sashr_t(S a, S b) {
        constexpr uint64_t W = sizeof(U) * 8ul;
        uint64_t s = uint64_t(as_type<U>(b));
        if (s >= W) return (a < S(0)) ? S(-1) : S(0);
        U ua = as_type<U>(a);
        uint32_t sh = uint32_t(s);
        if (a >= S(0)) {
            return as_type<S>(U(uint64_t(ua) >> sh));
        }
        U inv = U(~ua);
        U shifted = U(uint64_t(inv) >> sh);
        return as_type<S>(U(~shifted));
    }
    template <typename U>
    static inline U dfm_ushl_t(U a, U b) {
        constexpr uint64_t W = sizeof(U) * 8ul;
        uint64_t s = uint64_t(b);
        if (s >= W) return U(0);
        return U(uint64_t(a) << uint32_t(s));
    }
    template <typename U>
    static inline U dfm_ushr_t(U a, U b) {
        constexpr uint64_t W = sizeof(U) * 8ul;
        uint64_t s = uint64_t(b);
        if (s >= W) return U(0);
        return U(uint64_t(a) >> uint32_t(s));
    }
    """
    |> String.trim_trailing()
  end

  defp helper_def(:int_pow) do
    """
    template <typename U>
    static inline U dfm_upow_t(U base, U exp) {
        uint64_t acc = 1ul;
        uint64_t b = uint64_t(base);
        uint64_t e = uint64_t(exp);
        while (e > 0ul) {
            if ((e & 1ul) != 0ul) {
                acc *= b;
            }
            e >>= 1u;
            if (e > 0ul) {
                b *= b;
            }
        }
        return U(acc);
    }
    template <typename S, typename U>
    static inline S dfm_spow_t(S base, S exp) {
        if (exp < S(0)) return S(0);
        return as_type<S>(dfm_upow_t<U>(as_type<U>(base), as_type<U>(exp)));
    }
    """
    |> String.trim_trailing()
  end

  defp helper_def(:frem_f32) do
    """
    static inline float dfm_frem_f32(float a, float b) {
        if (isnan(a) || isnan(b) || isinf(a) || b == 0.0f) {
            return NAN;
        }
        if (isinf(b)) {
            return a;
        }
        uint32_t ua = as_type<uint32_t>(a);
        uint32_t ub = as_type<uint32_t>(b);
        uint32_t sign = ua & 0x80000000u;
        ua &= 0x7FFFFFFFu;
        ub &= 0x7FFFFFFFu;
        if (ua < ub) {
            return a;
        }
        if (ua == ub) {
            return as_type<float>(sign);
        }
        int32_t ea = int32_t(ua >> 23u);
        int32_t eb = int32_t(ub >> 23u);
        uint32_t ma;
        uint32_t mb;
        if (ea == 0) {
            ma = ua;
            ea = 1;
            while ((ma & 0x00800000u) == 0u) {
                ma <<= 1u;
                ea -= 1;
            }
        } else {
            ma = (ua & 0x007FFFFFu) | 0x00800000u;
        }
        if (eb == 0) {
            mb = ub;
            eb = 1;
            while ((mb & 0x00800000u) == 0u) {
                mb <<= 1u;
                eb -= 1;
            }
        } else {
            mb = (ub & 0x007FFFFFu) | 0x00800000u;
        }
        int32_t n = ea - eb;
        while (n > 0) {
            if (ma >= mb) {
                ma -= mb;
                if (ma == 0u) {
                    return as_type<float>(sign);
                }
            }
            ma <<= 1u;
            n -= 1;
        }
        if (ma >= mb) {
            ma -= mb;
            if (ma == 0u) {
                return as_type<float>(sign);
            }
        }
        int32_t e = eb;
        while ((ma & 0x00800000u) == 0u) {
            ma <<= 1u;
            e -= 1;
        }
        if (e <= 0) {
            ma >>= uint32_t(1 - e);
            e = 0;
        } else {
            ma &= 0x007FFFFFu;
        }
        return as_type<float>(sign | (uint32_t(e) << 23u) | ma);
    }
    """
    |> String.trim_trailing()
  end

  defp helper_def(:ftoi) do
    """
    static inline int8_t dfm_ftoi_s8(float x) {
        if (isnan(x)) return int8_t(0);
        if (x <= -128.0f) return int8_t(-128);
        if (x >= 128.0f) return int8_t(127);
        return int8_t(x);
    }
    static inline int16_t dfm_ftoi_s16(float x) {
        if (isnan(x)) return int16_t(0);
        if (x <= -32768.0f) return int16_t(-32768);
        if (x >= 32768.0f) return int16_t(32767);
        return int16_t(x);
    }
    static inline int32_t dfm_ftoi_s32(float x) {
        if (isnan(x)) return 0;
        if (x <= -2147483648.0f) return (-2147483647 - 1);
        if (x >= 2147483648.0f) return 2147483647;
        return int32_t(x);
    }
    static inline int64_t dfm_ftoi_s64(float x) {
        if (isnan(x)) return 0L;
        if (x <= -9223372036854775808.0f) return (-9223372036854775807L - 1L);
        if (x >= 9223372036854775808.0f) return 9223372036854775807L;
        return int64_t(x);
    }
    static inline uint8_t dfm_ftoi_u8(float x) {
        if (isnan(x) || x <= 0.0f) return uint8_t(0);
        if (x >= 256.0f) return uint8_t(255);
        return uint8_t(x);
    }
    static inline uint16_t dfm_ftoi_u16(float x) {
        if (isnan(x) || x <= 0.0f) return uint16_t(0);
        if (x >= 65536.0f) return uint16_t(65535);
        return uint16_t(x);
    }
    static inline uint32_t dfm_ftoi_u32(float x) {
        if (isnan(x) || x <= 0.0f) return 0u;
        if (x >= 4294967296.0f) return 0xFFFFFFFFu;
        return uint32_t(x);
    }
    static inline uint64_t dfm_ftoi_u64(float x) {
        if (isnan(x) || x <= 0.0f) return 0ul;
        if (x >= 18446744073709551616.0f) return 0xFFFFFFFFFFFFFFFFul;
        return uint64_t(x);
    }
    """
    |> String.trim_trailing()
  end

  defp helper_def(:i2bf16) do
    """
    static inline bfloat dfm_mag_to_bf16(uint64_t mag, bool neg) {
        if (mag == 0ul) return bfloat(0.0f);
        uint32_t msb = 63u - uint32_t(clz(mag));
        uint32_t exp_b = 127u + msb;
        uint32_t frac;
        if (msb <= 7u) {
            frac = uint32_t((mag << (7u - msb)) & 0x7Ful);
        } else {
            uint32_t shift = msb - 7u;
            uint64_t mant = mag >> shift;
            uint64_t rem = mag & ((1ul << shift) - 1ul);
            uint64_t half_ulp = 1ul << (shift - 1u);
            if (rem > half_ulp || (rem == half_ulp && ((mant & 1ul) != 0ul))) {
                mant += 1ul;
                if (mant >= 256ul) {
                    mant >>= 1u;
                    exp_b += 1u;
                }
            }
            frac = uint32_t(mant & 0x7Ful);
        }
        uint16_t bits = uint16_t((neg ? 0x8000u : 0u) | (exp_b << 7u) | frac);
        return as_type<bfloat>(bits);
    }
    static inline bfloat dfm_i2bf16(int64_t v) {
        if (v == 0L) return bfloat(0.0f);
        bool neg = (v < 0L);
        uint64_t mag = neg ? (0ul - as_type<uint64_t>(v)) : as_type<uint64_t>(v);
        return dfm_mag_to_bf16(mag, neg);
    }
    static inline bfloat dfm_u2bf16(uint64_t v) {
        return dfm_mag_to_bf16(v, false);
    }
    """
    |> String.trim_trailing()
  end

  defp helper_def(:special_math) do
    """
    static inline float dfm_exp(float x) {
        return isnan(x) ? x : exp(x);
    }
    static inline float dfm_sigmoid(float x) {
        return 1.0f / (1.0f + dfm_exp(-x));
    }
    static inline float dfm_cosh(float x) {
        return isnan(x) ? x : cosh(x);
    }
    static inline float dfm_sinh(float x) {
        return isnan(x) ? x : sinh(x);
    }
    static inline float dfm_tanh(float x) {
        if (isnan(x)) return x;
        if (fabs(x) < 1.0e-4f) return x;
        return clamp(tanh(x), -1.0f, 1.0f);
    }
    static inline float dfm_acos(float x) {
        if (isnan(x) || fabs(x) > 1.0f) return NAN;
        return acos(x);
    }
    static inline float dfm_asin(float x) {
        if (isnan(x) || fabs(x) > 1.0f) return NAN;
        return asin(x);
    }
    static inline float dfm_fsign(float x) {
        if (isnan(x) || x == 0.0f) return x;
        return (x > 0.0f) ? 1.0f : -1.0f;
    }
    static inline float dfm_expm1(float x) {
        if (isnan(x) || x == 0.0f) return x;
        if (x == -INFINITY) return -1.0f;
        if (x == INFINITY) return INFINITY;
        if (x < -18.0f) return -1.0f;
        if (fabs(x) <= 0.5f) {
            float p = 2.7557319e-7f;
            p = fma(p, x, 2.7557319e-6f);
            p = fma(p, x, 2.4801587e-5f);
            p = fma(p, x, 1.9841270e-4f);
            p = fma(p, x, 1.3888889e-3f);
            p = fma(p, x, 8.3333338e-3f);
            p = fma(p, x, 4.1666668e-2f);
            p = fma(p, x, 1.6666667e-1f);
            p = fma(p, x, 5.0e-1f);
            return fma(x * x, p, x);
        }
        return exp(x) - 1.0f;
    }
    static inline float dfm_log1p(float x) {
        if (isnan(x) || x == 0.0f) return x;
        if (x < -1.0f) return NAN;
        if (x == -1.0f) return -INFINITY;
        if (isinf(x)) return INFINITY;
        if (x > 1.0e6f) return log(x);
        float u = 1.0f + x;
        if (u == 1.0f) return x;
        return log(u) * (x / (u - 1.0f));
    }
    static inline float dfm_cbrt(float x) {
        if (isnan(x) || isinf(x) || x == 0.0f) return x;
        float ax = fabs(x);
        float y = exp2(log2(ax) * (1.0f / 3.0f));
        y = (2.0f * y + ax / (y * y)) * (1.0f / 3.0f);
        y = (2.0f * y + ax / (y * y)) * (1.0f / 3.0f);
        return copysign(y, x);
    }
    """
    |> String.trim_trailing()
  end

  defp helper_def(:pow) do
    """
    static inline float dfm_pow_f32(float a, float b) {
        if (isnan(a) || isnan(b)) return NAN;
        if (b == 0.0f) return 1.0f;
        if (a == 1.0f) return 1.0f;
        if (isinf(b)) {
            float aa = fabs(a);
            if (aa == 1.0f) return 1.0f;
            if (b > 0.0f) return (aa > 1.0f) ? INFINITY : 0.0f;
            return (aa < 1.0f) ? INFINITY : 0.0f;
        }
        bool b_is_int = (trunc(b) == b);
        bool b_is_odd = false;
        if (b_is_int && fabs(b) < 16777216.0f) {
            int32_t bi = int32_t(b);
            b_is_odd = ((bi & 1) != 0);
        }
        if (a == 0.0f) {
            bool neg_zero = signbit(a);
            if (b < 0.0f) {
                return (neg_zero && b_is_odd) ? -INFINITY : INFINITY;
            }
            return (neg_zero && b_is_odd) ? -0.0f : 0.0f;
        }
        if (isinf(a)) {
            if (a > 0.0f) return (b > 0.0f) ? INFINITY : 0.0f;
            if (b > 0.0f) return b_is_odd ? -INFINITY : INFINITY;
            return b_is_odd ? -0.0f : 0.0f;
        }
        if (a < 0.0f) {
            if (!b_is_int) return NAN;
            float r = pow(-a, b);
            return b_is_odd ? -r : r;
        }
        return pow(a, b);
    }
    """
    |> String.trim_trailing()
  end

  defp helper_def(:erf) do
    # Rational minimax approximations matching IEEE-754 single-precision erff/erfcf
    # (exact-square split z = trunc12(x) prevents exp(-x^2) catastrophic amplification).
    """
    static inline float dfm_erf_r(float ax) {
        if (ax < 0.84375f) {
            float z = ax * ax;
            float p = 1.2837916613e-01f + z * (-3.2504209876e-01f + z * (-2.8481749818e-02f + z * (-5.7702702470e-03f + z * (-2.3763016658e-05f))));
            float q = 1.0f + z * (3.9791721106e-01f + z * (6.5022252500e-02f + z * (5.0813062117e-03f + z * (1.3249473704e-04f + z * (-3.9602282413e-06f)))));
            return ax + ax * (p / q);
        }
        if (ax < 1.25f) {
            float s = ax - 1.0f;
            float p = -2.3621185683e-03f + s * (4.1485610604e-01f + s * (-3.7220788002e-01f + s * (3.1834661961e-01f + s * (-1.1089469492e-01f + s * (3.5478305072e-02f + s * (-2.1663755178e-03f))))));
            float q = 1.0f + s * (1.0642088205e-01f + s * (5.4039794207e-01f + s * (7.1828655899e-02f + s * (1.2617121637e-01f + s * (1.3637083583e-02f + s * (1.1984500103e-02f))))));
            return 8.4506291151e-01f + (p / q);
        }
        if (ax >= 6.0f) {
            return 1.0f;
        }
        float inv_x = 1.0f / ax;
        float s = inv_x * inv_x;
        float r;
        if (ax < 2.8571429f) {
            float p = -9.8649440333e-03f + s * (-6.9385856390e-01f + s * (-1.0558626175e+01f + s * (-6.2375331879e+01f + s * (-1.6239666748e+02f + s * (-1.8460508728e+02f + s * (-8.1287437439e+01f + s * (-9.8143291473e+00f)))))));
            float q = 1.0f + s * (1.9651271820e+01f + s * (1.3765776062e+02f + s * (4.3456588745e+02f + s * (6.4538726807e+02f + s * (4.2900814819e+02f + s * (1.0863500214e+02f + s * (6.5702495575e+00f + s * (-6.0424413532e-02f))))))));
            r = p / q;
        } else {
            float p = -9.8649431020e-03f + s * (-7.9928326607e-01f + s * (-1.7757955551e+01f + s * (-1.6063638306e+02f + s * (-6.3756646729e+02f + s * (-1.0250950928e+03f + s * (-4.8351919556e+02f))))));
            float q = 1.0f + s * (3.0338060379e+01f + s * (3.2579251099e+02f + s * (1.5367296143e+03f + s * (3.1998581543e+03f + s * (2.5530502930e+03f + s * (4.7452853394e+02f + s * (-2.2440952301e+01f)))))));
            r = p / q;
        }
        float z = as_type<float>(as_type<uint32_t>(ax) & 0xFFFFF000u);
        float c = exp(-z * z - 0.5625f) * exp((z - ax) * (z + ax) + r);
        return 1.0f - c / ax;
    }

    static inline float dfm_erf(float x) {
        if (isnan(x) || x == 0.0f) return x;
        if (isinf(x)) return copysign(1.0f, x);
        float ax = fabs(x);
        if (ax < 1.0e-5f) {
            return x * 1.1283791671f;
        }
        float r = dfm_erf_r(ax);
        return copysign(r, x);
    }

    static inline float dfm_erfc(float x) {
        if (isnan(x)) return x;
        if (x == 0.0f) return 1.0f;
        if (isinf(x)) return (x > 0.0f) ? 0.0f : 2.0f;
        float ax = fabs(x);
        if (ax < 0.84375f) {
            if (ax < 1.0e-5f) {
                return 1.0f - x * 1.1283791671f;
            }
            float z = ax * ax;
            float p = 1.2837916613e-01f + z * (-3.2504209876e-01f + z * (-2.8481749818e-02f + z * (-5.7702702470e-03f + z * (-2.3763016658e-05f))));
            float q = 1.0f + z * (3.9791721106e-01f + z * (6.5022252500e-02f + z * (5.0813062117e-03f + z * (1.3249473704e-04f + z * (-3.9602282413e-06f)))));
            float r = x * (p / q);
            return (x > 0.0f) ? ((1.0f - x) - r) : (1.0f - (x + r));
        }
        if (ax < 1.25f) {
            float s = ax - 1.0f;
            float p = -2.3621185683e-03f + s * (4.1485610604e-01f + s * (-3.7220788002e-01f + s * (3.1834661961e-01f + s * (-1.1089469492e-01f + s * (3.5478305072e-02f + s * (-2.1663755178e-03f))))));
            float q = 1.0f + s * (1.0642088205e-01f + s * (5.4039794207e-01f + s * (7.1828655899e-02f + s * (1.2617121637e-01f + s * (1.3637083583e-02f + s * (1.1984500103e-02f))))));
            float r = p / q;
            if (x > 0.0f) {
                return (1.0f - 8.4506291151e-01f) - r;
            }
            return 1.0f + (8.4506291151e-01f + r);
        }
        if (ax >= 10.1f) {
            return (x > 0.0f) ? 0.0f : 2.0f;
        }
        float inv_x = 1.0f / ax;
        float s = inv_x * inv_x;
        float r;
        if (ax < 2.8571429f) {
            float p = -9.8649440333e-03f + s * (-6.9385856390e-01f + s * (-1.0558626175e+01f + s * (-6.2375331879e+01f + s * (-1.6239666748e+02f + s * (-1.8460508728e+02f + s * (-8.1287437439e+01f + s * (-9.8143291473e+00f)))))));
            float q = 1.0f + s * (1.9651271820e+01f + s * (1.3765776062e+02f + s * (4.3456588745e+02f + s * (6.4538726807e+02f + s * (4.2900814819e+02f + s * (1.0863500214e+02f + s * (6.5702495575e+00f + s * (-6.0424413532e-02f))))))));
            r = p / q;
        } else {
            float p = -9.8649431020e-03f + s * (-7.9928326607e-01f + s * (-1.7757955551e+01f + s * (-1.6063638306e+02f + s * (-6.3756646729e+02f + s * (-1.0250950928e+03f + s * (-4.8351919556e+02f))))));
            float q = 1.0f + s * (3.0338060379e+01f + s * (3.2579251099e+02f + s * (1.5367296143e+03f + s * (3.1998581543e+03f + s * (2.5530502930e+03f + s * (4.7452853394e+02f + s * (-2.2440952301e+01f)))))));
            r = p / q;
        }
        float z = as_type<float>(as_type<uint32_t>(ax) & 0xFFFFF000u);
        float c = exp(-z * z - 0.5625f) * exp((z - ax) * (z + ax) + r);
        return (x > 0.0f) ? (c / ax) : (2.0f - c / ax);
    }
    """
    |> String.trim_trailing()
  end

  defp helper_def(:erf_inv) do
    """
    static inline float dfm_erf_inv(float xf) {
        if (isnan(xf)) return NAN;
        float ax = fabs(xf);
        if (ax > 1.0f) return NAN;
        if (ax == 1.0f) return copysign(INFINITY, xf);
        if (xf == 0.0f) return xf;
        float safe_one_minus = fmax((1.0f - xf) * (1.0f + xf), 1.0e-37f);
        float w = -log(safe_one_minus);
        float p;
        if (w < 5.0f) {
            float ws = w - 2.5f;
            p = 2.81022636e-08f;
            p = p * ws + 3.43273939e-07f;
            p = p * ws - 3.5233877e-06f;
            p = p * ws - 4.39150654e-06f;
            p = p * ws + 0.00021858087f;
            p = p * ws - 0.00125372503f;
            p = p * ws - 0.00417768164f;
            p = p * ws + 0.246640727f;
            p = p * ws + 1.50140941f;
        } else {
            float wl = sqrt(fmax(w, 1.0f)) - 3.0f;
            p = -0.000200214257f;
            p = p * wl + 0.000100950558f;
            p = p * wl + 0.00134934322f;
            p = p * wl - 0.00367342844f;
            p = p * wl + 0.00573950773f;
            p = p * wl - 0.0076224613f;
            p = p * wl + 0.00943887047f;
            p = p * wl + 1.00167406f;
            p = p * wl + 2.83297682f;
        }
        float y = xf * p;
        float err = dfm_erf(y) - xf;
        y = y - err * 0.886226925452758013649f * exp(y * y);
        return y;
    }
    """
    |> String.trim_trailing()
  end
end
