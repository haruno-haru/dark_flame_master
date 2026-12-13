defmodule DarkFlameMaster.NxRandomDoctestTest do
  use DarkFlameMaster.Case, async: true

  setup do
    Nx.default_backend({DarkFlameMaster.Backend, device: :cpu})
    Nx.Defn.default_options(compiler: DarkFlameMaster, target: :cpu)
    :ok
  end

  @rounding_error_doctests [
    # Last-ULP f32/f64 differences in normal / erf_inv / log approximations
    gumbel: 2,
    multivariate_normal: 4,
    normal: 1,
    normal: 2,
    normal: 4,
    normal_split: 1,
    normal_split: 2,
    normal_split: 4
  ]

  @not_supported_doctests [
    :moduledoc,
    # Complex uniform/normal require c64/c128
    uniform: 2,
    uniform: 4,
    uniform_split: 2,
    uniform_split: 4
  ]

  doctest Nx.Random, except: @rounding_error_doctests ++ @not_supported_doctests

  @moduletag timeout: 180_000

  describe "Nx.Random differential checks with tolerance" do
    test "uniform matches Nx.BinaryBackend on CPU and GPU" do
      key = Nx.Random.key(12)

      assert_dfm_matches_evaluator(
        fn k -> Nx.Random.uniform(k, shape: {3, 4}, type: :f32) end,
        [key],
        targets: [:cpu, :gpu],
        atol: 1.0e-5,
        rtol: 1.0e-5
      )
    end

    test "normal matches Nx.BinaryBackend on CPU and GPU" do
      key = Nx.Random.key(12)

      assert_dfm_matches_evaluator(
        fn k -> Nx.Random.normal(k, 0.0, 1.0, shape: {3, 4}, type: :f32) end,
        [key],
        targets: [:cpu, :gpu],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )
    end

    test "randint, gumbel, and multivariate_normal match Nx.BinaryBackend on CPU" do
      key = Nx.Random.key(12)

      assert_dfm_matches_evaluator(
        fn k -> Nx.Random.randint(k, 0, 100, shape: {8}, type: :s32) end,
        [key],
        targets: [:cpu]
      )

      assert_dfm_matches_evaluator(
        fn k -> Nx.Random.gumbel(k, shape: {2, 3}) end,
        [key],
        targets: [:cpu],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )

      assert_dfm_matches_evaluator(
        fn k ->
          Nx.Random.multivariate_normal(
            k,
            Nx.tensor([0.0, 0.0]),
            Nx.tensor([[1.0, 0.0], [0.0, 1.0]]),
            shape: {3, 2}
          )
        end,
        [key],
        targets: [:cpu],
        atol: 1.0e-4,
        rtol: 1.0e-4
      )
    end
  end
end
