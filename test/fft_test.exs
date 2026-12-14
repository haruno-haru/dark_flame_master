defmodule DarkFlameMaster.FFTTest do
  use DarkFlameMaster.Case, async: false

  alias DarkFlameMaster.{Backend, Dynamic}

  @moduletag timeout: 180_000

  describe "1D fft and ifft across all algorithm regimes on CPU and GPU" do
    test "length 1, power-of-two (shared-memory GPU), and round-trip match evaluator" do
      for n <- [1, 2, 4, 8, 64, 256, 1024] do
        x =
          Nx.complex(
            Nx.sin(Nx.divide(Nx.iota({n}, type: :f32), 7.0)),
            Nx.cos(Nx.divide(Nx.iota({n}, type: :f32), 11.0))
          )

        assert_dfm_matches_evaluator(
          fn t ->
            f = Nx.fft(t)
            {f, Nx.ifft(f)}
          end,
          [x],
          targets: [:cpu, :gpu],
          atol: 1.0e-3,
          rtol: 1.0e-3
        )
      end
    end

    test "large power-of-two (N = 2048 global-memory GPU Radix-2) matches evaluator" do
      x =
        Nx.complex(
          Nx.sin(Nx.divide(Nx.iota({2, 2048}, type: :f32), 13.0)),
          Nx.cos(Nx.divide(Nx.iota({2, 2048}, type: :f32), 17.0))
        )

      assert_dfm_matches_evaluator(
        fn t ->
          f = Nx.fft(t)
          {f, Nx.ifft(f)}
        end,
        [x],
        targets: [:cpu, :gpu],
        atol: 5.0e-3,
        rtol: 1.0e-3
      )
    end

    test "non-power-of-two small primes and composites (direct DFT) match evaluator" do
      for n <- [3, 5, 6, 7, 12, 13, 127] do
        x =
          Nx.complex(
            Nx.sin(Nx.divide(Nx.iota({n}, type: :f32), 5.0)),
            Nx.cos(Nx.divide(Nx.iota({n}, type: :f32), 9.0))
          )

        assert_dfm_matches_evaluator(
          fn t ->
            f = Nx.fft(t)
            {f, Nx.ifft(f)}
          end,
          [x],
          targets: [:cpu, :gpu],
          atol: 2.0e-3,
          rtol: 1.0e-3
        )
      end
    end

    test "large non-power-of-two composite and prime (N = 300, 307 Bluestein Chirp-Z) match evaluator" do
      for n <- [300, 307] do
        x =
          Nx.complex(
            Nx.sin(Nx.divide(Nx.iota({2, n}, type: :f32), 19.0)),
            Nx.cos(Nx.divide(Nx.iota({2, n}, type: :f32), 23.0))
          )

        assert_dfm_matches_evaluator(
          fn t ->
            f = Nx.fft(t)
            {f, Nx.ifft(f)}
          end,
          [x],
          targets: [:cpu, :gpu],
          atol: 5.0e-3,
          rtol: 1.0e-3
        )
      end
    end

    test "padding, truncation, :power_of_two, real inputs, and arbitrary axis match evaluator" do
      x = Nx.tensor([[1.0, 2.0, -1.0, 0.5, 3.0], [-2.0, 0.0, 1.5, -0.5, 2.0]], type: :f32)
      x3d = Nx.iota({2, 7, 4}, type: :s32)

      assert_dfm_matches_evaluator(
        fn a, b ->
          {
            Nx.fft(a, length: 8),
            Nx.fft(a, length: 3),
            Nx.fft(a, length: :power_of_two),
            Nx.ifft(a, axis: 0, length: 4),
            Nx.fft(b, axis: 1)
          }
        end,
        [x, x3d],
        targets: [:cpu, :gpu],
        atol: 1.0e-3,
        rtol: 1.0e-3
      )

      # Verify 3D axis: 0 FFT against transpose -> last-axis FFT -> inverse transpose
      expected_ax0 =
        x3d
        |> Nx.transpose(axes: [1, 2, 0])
        |> Nx.fft(axis: 2, length: 5)
        |> Nx.transpose(axes: [2, 0, 1])

      for target <- default_targets() do
        got =
          Nx.Defn.jit(fn b -> Nx.fft(b, axis: 0, length: 5) end,
            compiler: DarkFlameMaster,
            target: target
          ).(x3d)

        assert_all_close(got, expected_ax0, atol: 1.0e-3, rtol: 1.0e-3)
      end
    end
  end

  describe "fft2, ifft2, rfft, irfft, eager backend, c128, and dynamic dimensions" do
    test "fft2, ifft2, rfft, and irfft match evaluator on CPU and GPU" do
      img =
        Nx.sin(Nx.divide(Nx.iota({6, 8}, type: :f32), 4.0))

      real_even = Nx.tensor([[1.0, -2.0, 3.0, 0.5, -1.5, 2.5, 0.0, 4.0]], type: :f32)
      real_odd = Nx.tensor([1.0, -2.0, 3.0, 0.5, -1.5, 2.5, 0.0], type: :f32)

      assert_dfm_matches_evaluator(
        fn m, re, ro ->
          f2 = Nx.fft2(m)
          rf_e = Nx.rfft(re)
          rf_o = Nx.rfft(ro)

          {
            f2,
            Nx.ifft2(f2),
            Nx.fft2(m, lengths: [8, 12]),
            rf_e,
            Nx.irfft(rf_e),
            rf_o,
            Nx.irfft(rf_o, length: 7)
          }
        end,
        [img, real_even, real_odd],
        targets: [:cpu, :gpu],
        atol: 1.0e-3,
        rtol: 1.0e-3
      )
    end

    test "eager DarkFlameMaster.Backend FFT works on CPU and GPU" do
      x = Nx.tensor([1.0, 1.0, 0.0, 0.0], type: :f32, backend: Nx.BinaryBackend)
      expected = Nx.fft(x)

      for dev <- default_targets() do
        bx = Nx.backend_copy(x, {Backend, device: dev})
        bf = Nx.fft(bx)
        assert %Backend{device: ^dev} = bf.data
        assert_all_close(bf, expected, atol: 1.0e-5, rtol: 1.0e-5)

        bi = Nx.ifft(bf)
        assert %Backend{device: ^dev} = bi.data
        assert_all_close(Nx.real(bi), x, atol: 1.0e-5, rtol: 1.0e-5)
      end
    end

    test "c128 and f64 FFT match evaluator to double precision on CPU" do
      x = Nx.sin(Nx.divide(Nx.iota({3, 15}, type: :f64), 3.0))

      assert_dfm_matches_evaluator(
        fn t ->
          f = Nx.fft(t)
          {f, Nx.ifft(f), Nx.rfft(t), Nx.irfft(Nx.rfft(t), length: 15)}
        end,
        [x],
        targets: [:cpu],
        atol: 1.0e-11,
        rtol: 1.0e-11
      )
    end

    test "symbolic dynamic batch and dynamic FFT length work on CPU and GPU" do
      for target <- default_targets() do
        compiled =
          Dynamic.compile(
            fn x -> Nx.ifft(Nx.fft(x)) end,
            [DarkFlameMaster.dyn({{:dyn, :b}, {:dyn, :n}}, :c64)],
            target: target
          )

        for {b, n} <- [{1, 4}, {2, 7}, {3, 16}] do
          x =
            Nx.complex(
              Nx.sin(Nx.divide(Nx.iota({b, n}, type: :f32), 3.0)),
              Nx.cos(Nx.divide(Nx.iota({b, n}, type: :f32), 5.0))
            )

          assert_all_close(compiled.(x), x, atol: 1.0e-4, rtol: 1.0e-4)
        end
      end
    end
  end
end
