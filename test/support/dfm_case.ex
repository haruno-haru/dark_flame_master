defmodule DarkFlameMaster.Case do
  @moduledoc """
  ExUnit test case template importing `Nx.Testing` and differential verification helpers
  comparing `DarkFlameMaster` (CPU and GPU Mojo kernels) against `Nx.Defn.Evaluator`
  (`Nx.BinaryBackend`).
  """

  use ExUnit.CaseTemplate

  using do
    quote do
      import DarkFlameMaster.Case
      import Nx.Testing
    end
  end

  @doc """
  Returns `true` unless `:gpu` tests are excluded from the current ExUnit run.
  """
  def gpu_tests_enabled? do
    :gpu not in List.wrap(ExUnit.configuration()[:exclude])
  end

  @doc """
  Returns `[:cpu, :gpu]` when GPU tests are enabled, or `[:cpu]` when `:gpu` is excluded.
  """
  def default_targets do
    if gpu_tests_enabled?(), do: [:cpu, :gpu], else: [:cpu]
  end

  @doc """
  Evaluates `fun` with `args` under `Nx.Defn.Evaluator` (`Nx.BinaryBackend`) and asserts that
  `DarkFlameMaster` matches on each target in `opts[:targets]` (default `default_targets/0`).
  """
  def assert_dfm_matches_evaluator(fun, args, opts \\ []) do
    requested = Keyword.get(opts, :targets, default_targets())
    targets = if gpu_tests_enabled?(), do: requested, else: Enum.reject(requested, &(&1 == :gpu))
    atol = Keyword.get(opts, :atol, 1.0e-5)
    rtol = Keyword.get(opts, :rtol, 1.0e-5)
    equal_nan = Keyword.get(opts, :equal_nan, true)

    ref = eval_reference(fun, args)

    for target <- targets do
      got = Nx.Defn.jit_apply(fun, args, compiler: DarkFlameMaster, device: target)
      assert_container_matches(got, ref, atol, rtol, equal_nan)
    end
  end

  @doc """
  Evaluates `fun` with `args` using `Nx.Defn.Evaluator` on `Nx.BinaryBackend`.
  """
  def eval_reference(fun, args) do
    prev = Nx.default_backend()
    Nx.default_backend(Nx.BinaryBackend)

    try do
      host_args =
        Enum.map(args, fn
          %Nx.Tensor{} = t -> Nx.backend_copy(t, Nx.BinaryBackend)
          other -> other
        end)

      Nx.Defn.jit_apply(fun, host_args, compiler: Nx.Defn.Evaluator)
    after
      Nx.default_backend(prev)
    end
  end

  defp assert_container_matches(got, ref, atol, rtol, equal_nan)
       when is_tuple(got) and is_tuple(ref) do
    ExUnit.Assertions.assert(tuple_size(got) == tuple_size(ref))

    Enum.zip(Tuple.to_list(got), Tuple.to_list(ref))
    |> Enum.each(fn {g, r} -> assert_container_matches(g, r, atol, rtol, equal_nan) end)
  end

  defp assert_container_matches(%Nx.Tensor{} = got, %Nx.Tensor{} = ref, atol, rtol, equal_nan) do
    ExUnit.Assertions.assert(
      got.type == ref.type,
      "type mismatch: #{inspect(got.type)} != #{inspect(ref.type)}"
    )

    ExUnit.Assertions.assert(
      got.shape == ref.shape,
      "shape mismatch: #{inspect(got.shape)} != #{inspect(ref.shape)}"
    )

    cond do
      ref.type in [{:f, 8}, {:f8_e4m3fn, 8}] ->
        eff_atol = max(atol, 0.25)
        eff_rtol = max(rtol, if(ref.type == {:f, 8}, do: 0.25, else: 0.15))

        Nx.Testing.assert_all_close(Nx.as_type(got, :f32), Nx.as_type(ref, :f32),
          atol: eff_atol,
          rtol: eff_rtol,
          equal_nan: equal_nan
        )

      elem(ref.type, 0) in [:f, :bf, :c] ->
        eff_tol = if elem(ref.type, 1) == 16, do: max(atol, 1.0e-2), else: atol

        Nx.Testing.assert_all_close(got, ref,
          atol: eff_tol,
          rtol: max(rtol, eff_tol),
          equal_nan: equal_nan
        )

      true ->
        Nx.Testing.assert_equal(got, ref)
    end
  end
end
