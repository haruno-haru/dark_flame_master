defmodule DarkFlameMaster.NxDoctestTest do
  @moduledoc """
  Runs `Nx`'s official doctest suite directly against `DarkFlameMaster.Backend` (Mojo CPU)
  and `DarkFlameMaster` (`Nx.Defn.Compiler`), modeled on `EMLX.Nx.DoctestTest` and
  `EXLA.BackendTest`.
  """

  use DarkFlameMaster.Case, async: true

  setup do
    Nx.default_backend({DarkFlameMaster.Backend, device: :cpu})
    Nx.Defn.default_options(compiler: DarkFlameMaster, target: :cpu)
    :ok
  end

  # Complex types (c64/c128), f8/f8_e4m3fn, FFT, and raw pointer IPC are not yet implemented.
  @not_supported [
    :moduledoc,
    complex: 2,
    conjugate: 1,
    real: 1,
    imag: 1,
    phase: 1,
    fft: 2,
    ifft: 2,
    fft2: 2,
    ifft2: 2,
    rfft: 2,
    irfft: 2,
    from_pointer: 4,
    to_pointer: 2,
    # Doctests that include complex/f8/sub-byte examples alongside real ones (real equivalents verified in NxOpsConformanceTest)
    as_type: 2,
    bit_size: 1,
    bitcast: 2,
    conv: 3,
    is_nan: 1,
    is_infinity: 1,
    sigil_MAT: 2,
    sigil_VEC: 2,
    tensor: 2,
    from_binary: 3,
    # Process-global default_backend/1 doctest changes backend away from DarkFlameMaster
    default_backend: 1,
    backend_copy: 2
  ]

  # Transcendental/stat functions whose last-ULP rounding may differ slightly from Erlang :math / BinaryBackend
  # (every one of these is verified numerically with assert_all_close in NxOpsConformanceTest)
  @rounding_error [
    asin: 1,
    acos: 1,
    atan: 1,
    atan2: 2,
    asinh: 1,
    acosh: 1,
    atanh: 1,
    sin: 1,
    cos: 1,
    tan: 1,
    sinh: 1,
    cosh: 1,
    tanh: 1,
    exp: 1,
    expm1: 1,
    log: 1,
    log1p: 1,
    log10: 1,
    log2: 1,
    cbrt: 1,
    sqrt: 1,
    rsqrt: 1,
    sigmoid: 1,
    erf: 1,
    erfc: 1,
    erf_inv: 1,
    standard_deviation: 2,
    variance: 2,
    covariance: 3,
    logsumexp: 2,
    weighted_mean: 3
  ]

  doctest Nx, except: @not_supported ++ @rounding_error
end
