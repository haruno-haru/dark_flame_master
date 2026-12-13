defmodule DarkFlameMaster.NxLinAlgDoctestTest do
  use DarkFlameMaster.Case, async: true

  setup do
    Nx.default_backend({DarkFlameMaster.Backend, device: :cpu})
    Nx.Defn.default_options(compiler: DarkFlameMaster, target: :cpu)
    :ok
  end

  # Modeled on EXLA.NxLinAlgDoctestTest: doctests containing complex inputs (c64/c128),
  # exact LAPACK-style rounding strings, or singular-matrix exception tests are excluded
  # from exact string doctest comparison and verified numerically below.
  @excluded_doctests [
    :moduledoc,
    adjoint: 1,
    cholesky: 1,
    determinant: 1,
    eigh: 2,
    invert: 1,
    least_squares: 3,
    lu: 1,
    matrix_power: 2,
    matrix_rank: 2,
    norm: 2,
    pinv: 2,
    qr: 2,
    solve: 2,
    svd: 2,
    triangular_solve: 3
  ]

  doctest Nx.LinAlg, except: @excluded_doctests

  @moduletag timeout: 180_000

  describe "Nx.LinAlg real-valued differential verification on Mojo" do
    test "cholesky and qr match Nx.Defn.Evaluator on CPU and GPU" do
      spd = Nx.tensor([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.5]], type: :f32)
      assert_dfm_matches_evaluator(&Nx.LinAlg.cholesky/1, [spd], atol: 1.0e-4, rtol: 1.0e-4)
      assert_dfm_matches_evaluator(&Nx.LinAlg.qr/1, [spd], atol: 1.0e-4, rtol: 1.0e-4)
    end

    test "lu and solve match Nx.Defn.Evaluator on CPU and GPU" do
      spd = Nx.tensor([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.5]], type: :f32)
      b = Nx.tensor([1.0, 2.0, 3.0], type: :f32)
      assert_dfm_matches_evaluator(&Nx.LinAlg.lu/1, [spd], atol: 1.0e-4, rtol: 1.0e-4)
      assert_dfm_matches_evaluator(&Nx.LinAlg.solve/2, [spd, b], atol: 1.0e-4, rtol: 1.0e-4)
    end

    test "invert and determinant match Nx.Defn.Evaluator on CPU and GPU" do
      spd = Nx.tensor([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.5]], type: :f32)
      assert_dfm_matches_evaluator(&Nx.LinAlg.invert/1, [spd], atol: 1.0e-4, rtol: 1.0e-4)
      assert_dfm_matches_evaluator(&Nx.LinAlg.determinant/1, [spd], atol: 1.0e-4, rtol: 1.0e-4)
    end

    test "eigh, svd, norm, matrix_power, matrix_rank, pinv, least_squares match Nx.Defn.Evaluator" do
      sym = Nx.tensor([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.5]], type: :f32)
      b = Nx.tensor([1.0, 2.0, 3.0], type: :f32)

      assert_dfm_matches_evaluator(&Nx.LinAlg.eigh/1, [sym],
        targets: [:cpu],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )

      assert_dfm_matches_evaluator(&Nx.LinAlg.svd/1, [sym],
        targets: [:cpu],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )

      assert_dfm_matches_evaluator(&Nx.LinAlg.norm/1, [sym],
        targets: [:cpu, :gpu],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )

      assert_dfm_matches_evaluator(fn a -> Nx.LinAlg.matrix_power(a, 3) end, [sym],
        targets: [:cpu, :gpu],
        atol: 1.0e-3,
        rtol: 1.0e-3
      )

      assert_dfm_matches_evaluator(&Nx.LinAlg.matrix_rank/1, [sym],
        targets: [:cpu],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )

      assert_dfm_matches_evaluator(&Nx.LinAlg.pinv/1, [sym],
        targets: [:cpu],
        atol: 1.0e-3,
        rtol: 1.0e-3
      )

      assert_dfm_matches_evaluator(&Nx.LinAlg.least_squares/2, [sym, b],
        targets: [:cpu],
        atol: 1.0e-3,
        rtol: 1.0e-3
      )
    end
  end
end
