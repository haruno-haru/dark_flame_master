defmodule DarkFlameMaster.NxOpsEdgeCasesTest do
  use DarkFlameMaster.Case, async: false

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
end
