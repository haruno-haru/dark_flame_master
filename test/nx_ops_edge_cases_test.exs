defmodule DarkFlameMaster.NxOpsEdgeCasesTest do
  use DarkFlameMaster.Case, async: false

  alias DarkFlameMaster.Backend

  describe "window_scatter :same padding ignores out-of-bounds cells" do
    test "window_scatter_min and window_scatter_max scatter all windows on CPU and GPU" do
      pos = Nx.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15]], type: :s32)
      neg = Nx.negate(pos)
      src = Nx.tensor([[1, 2], [3, 4]], type: :s32)
      expected = Nx.tensor([[1, 0, 2, 0, 0], [0, 0, 0, 0, 0], [3, 0, 4, 0, 0]], type: :s32)

      min_fn = fn t, s ->
        Nx.window_scatter_min(t, s, 0, {2, 3}, padding: :same, strides: [2, 3])
      end

      max_fn = fn t, s ->
        Nx.window_scatter_max(t, s, 0, {2, 3}, padding: :same, strides: [2, 3])
      end

      for target <- default_targets() do
        got_min = Nx.Defn.jit_apply(min_fn, [pos, src], compiler: DarkFlameMaster, device: target)
        got_max = Nx.Defn.jit_apply(max_fn, [neg, src], compiler: DarkFlameMaster, device: target)
        assert Nx.to_flat_list(got_min) == Nx.to_flat_list(expected)
        assert Nx.to_flat_list(got_max) == Nx.to_flat_list(expected)
      end
    end
  end

  describe "float clip NaN propagation" do
    test "propagates NaN from input, min, or max on CPU and GPU" do
      nan = Nx.Constants.nan(:f32)
      vec = Nx.tensor([:nan, 1.0, 5.0], type: :f32)

      for target <- default_targets() do
        res =
          Nx.Defn.jit_apply(fn x -> Nx.clip(x, 0.0, 2.0) end, [vec],
            compiler: DarkFlameMaster,
            device: target
          )

        assert [n0, 1.0, 2.0] = Nx.to_flat_list(res)
        assert n0 == :nan

        for {lo, hi} <- [{nan, Nx.tensor(2.0, type: :f32)}, {Nx.tensor(0.0, type: :f32), nan}] do
          r =
            Nx.Defn.jit_apply(&Nx.clip/3, [Nx.tensor(1.0, type: :f32), lo, hi],
              compiler: DarkFlameMaster,
              device: target
            )

          assert Nx.to_number(r) == :nan
        end
      end
    end
  end

  describe "integer all_close without f64 on Metal GPU" do
    test "handles eager and defn integer edge cases and integer matrix_power on CPU and GPU" do
      exact_cases = [
        {Nx.tensor(-128, type: :s8), Nx.tensor(-128, type: :s8), [atol: 0, rtol: 0], 1},
        {Nx.tensor([1, 2, 3], type: :s32), Nx.tensor([1, 2, 4], type: :s32), [atol: 1.0], 1},
        {Nx.tensor(16_777_217, type: :s32), Nx.tensor(16_777_216, type: :s32),
         [atol: 0.5, rtol: 0], 0},
        {Nx.tensor(9_007_199_254_740_993, type: :s64),
         Nx.tensor(9_007_199_254_740_992, type: :s64), [atol: 0.5, rtol: 0], 0}
      ]

      for target <- default_targets() do
        for {a, b, opts, expected} <- exact_cases do
          a_dev = Nx.backend_copy(a, {Backend, device: target})
          b_dev = Nx.backend_copy(b, {Backend, device: target})

          eager = Nx.all_close(a_dev, b_dev, opts)
          assert %Backend{device: ^target} = eager.data
          assert Nx.to_number(eager) == expected

          jit_res =
            Nx.Defn.jit_apply(fn x, y -> Nx.all_close(x, y, opts) end, [a, b],
              compiler: DarkFlameMaster,
              device: target
            )

          assert Nx.to_number(jit_res) == expected
        end

        got =
          Nx.with_default_backend({Backend, device: target}, fn ->
            mat = Nx.tensor([[[5, 3], [1, 2]], [[9, 0], [4, 7]]], type: :s32)
            exp = Nx.tensor([[[161, 126], [42, 35]], [[729, 0], [772, 343]]], type: :s32)
            Nx.all_close(Nx.LinAlg.matrix_power(mat, 3), exp, atol: 1.0e-4, rtol: 1.0e-4)
          end)

        assert %Backend{device: ^target} = got.data
        assert Nx.to_number(got) == 1
      end
    end
  end
end
