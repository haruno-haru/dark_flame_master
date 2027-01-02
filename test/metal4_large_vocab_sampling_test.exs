defmodule DarkFlameMaster.Metal4LargeVocabSamplingTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.{Backend, GPU, Metal4Plan, Quantization}
  alias DarkFlameMaster.Speculative.{NeuralDrafter, Shortlist}
  alias DarkFlameMaster.Speculative.NeuralDrafter.Transformer

  @vocab_size 248_320
  @gpu_backend {Backend, device: :gpu}

  defp metal4_enabled? do
    _ = GPU.context()
    info = GPU.metal4_bridge_info()

    if System.get_env("DFM_REQUIRE_METAL4") == "1" do
      assert info.compiled == true and info.available == true and info.enabled == true
      assert info.context_ready == true
      true
    else
      Metal4Plan.bridge_enabled?() and Map.get(info, :context_ready, false) == true
    end
  end

  defp fallback_count do
    Map.get(Metal4Plan.bridge_info(), :fallback_count, 0)
  end

  defp make_planted_row_f32(vocab_size, peaks) do
    base = Nx.broadcast(Nx.tensor(-10.0, type: :f32, backend: Nx.BinaryBackend), {vocab_size})
    indices = peaks |> Enum.map(fn {idx, _val} -> [idx] end) |> Nx.tensor(type: :s32)
    updates = peaks |> Enum.map(fn {_idx, val} -> val end) |> Nx.tensor(type: :f32)
    Nx.indexed_put(base, indices, updates)
  end

  defp make_planted_batch_f32(rows_peaks, vocab_size) do
    rows_peaks
    |> Enum.map(&make_planted_row_f32(vocab_size, &1))
    |> Nx.stack()
  end

  defp to_host_list(t) do
    t
    |> Nx.backend_copy(Nx.BinaryBackend)
    |> Nx.to_flat_list()
  end

  @tag :gpu
  test "large-vocab (V=248,320) compiled and eager argmax stays 100% Metal 4 resident with exact >65536 indices" do
    if metal4_enabled?() do
      # Plant winners across 16-bit boundaries including ties (tie_break: :low)
      row_specs = [
        [{65_536, 9.5}, {200_000, 9.5}, {12, 3.0}],
        [{248_319, 12.25}, {65_535, 11.0}],
        [{131_072, 7.5}, {131_073, 7.5}],
        [{196_608, 15.0}, {0, 14.5}]
      ]

      expected = [65_536, 248_319, 131_072, 196_608]
      batch_cpu = make_planted_batch_f32(row_specs, @vocab_size)
      batch_gpu_f32 = Nx.backend_transfer(batch_cpu, @gpu_backend)
      batch_gpu_bf16 = Nx.backend_transfer(Nx.as_type(batch_cpu, :bf16), @gpu_backend)

      row1_gpu =
        Nx.backend_transfer(make_planted_row_f32(@vocab_size, [{248_319, 8.0}]), @gpu_backend)

      fb0 = fallback_count()

      for {dtype, x_gpu} <- [{:f32, batch_gpu_f32}, {:bf16, batch_gpu_bf16}] do
        compiled =
          DarkFlameMaster.compile(
            fn x -> Nx.argmax(x, axis: -1, type: :s64) end,
            [Nx.template({4, @vocab_size}, dtype)],
            device: :gpu,
            metal4_native: true
          )

        assert to_host_list(compiled.(x_gpu)) == expected
      end

      # Also verify eager GPU Nx.argmax on both 1D and 2D large-vocab tensors
      assert to_host_list(Nx.argmax(batch_gpu_f32, axis: -1)) == expected
      assert to_host_list(Nx.argmax(row1_gpu, axis: -1)) == [248_319]

      # Verify M=32 verify-tree batch size (single-pass arg_reduce path when outer > 16)
      rows32 =
        for r <- 0..31 do
          [{65_536 + r * 5_500, 10.0 + r * 0.25}, {r, 2.0}]
        end

      exp32 = for r <- 0..31, do: 65_536 + r * 5_500
      x32_gpu = make_planted_batch_f32(rows32, @vocab_size) |> Nx.backend_transfer(@gpu_backend)

      compiled32 =
        DarkFlameMaster.compile(
          fn x -> Nx.argmax(x, axis: -1, type: :s64) end,
          [Nx.template({32, @vocab_size}, :f32)],
          device: :gpu,
          metal4_native: true
        )

      assert to_host_list(compiled32.(x32_gpu)) == exp32
      assert fallback_count() == fb0
    end
  end

  @tag :gpu
  test "large-vocab (V=248,320) compiled and eager top_k (k=20, 32, 64) stays 100% Metal 4 radix resident" do
    if metal4_enabled?() do
      # Plant 64 distinct descending peaks spanning [65_536 .. 248_319], including an equal-value tie
      peaks =
        for rank <- 0..63 do
          idx = 65_536 + rank * 2_800
          val = if rank in [10, 11], do: 50.0, else: 100.0 - rank * 0.5
          {idx, val}
        end

      sorted_peaks = Enum.sort_by(peaks, fn {idx, val} -> {-val, idx} end)
      row_cpu_f32 = make_planted_row_f32(@vocab_size, peaks)
      row_gpu_f32 = Nx.backend_transfer(Nx.reshape(row_cpu_f32, {1, @vocab_size}), @gpu_backend)

      row_gpu_bf16 =
        Nx.backend_transfer(
          Nx.reshape(Nx.as_type(row_cpu_f32, :bf16), {1, @vocab_size}),
          @gpu_backend
        )

      row_1d_gpu = Nx.backend_transfer(row_cpu_f32, @gpu_backend)

      fb0 = fallback_count()

      for k <- [20, 32, 64] do
        exp_idx = sorted_peaks |> Enum.take(k) |> Enum.map(&elem(&1, 0))
        exp_val = sorted_peaks |> Enum.take(k) |> Enum.map(&elem(&1, 1))

        for {dtype, x_gpu} <- [{:f32, row_gpu_f32}, {:bf16, row_gpu_bf16}] do
          compiled =
            DarkFlameMaster.compile(
              fn x -> Nx.top_k(x, k: k) end,
              [Nx.template({1, @vocab_size}, dtype)],
              device: :gpu,
              metal4_native: true
            )

          {vals, idxs} = compiled.(x_gpu)
          assert to_host_list(idxs) == exp_idx
          assert to_host_list(Nx.as_type(vals, :f32)) == exp_val
        end

        # Verify eager GPU Nx.top_k (1D and 2D) uses the native Metal 4 radix plan with 0 fallbacks
        {e_vals_2d, e_idxs_2d} = Nx.top_k(row_gpu_f32, k: k)
        assert e_idxs_2d.shape == {1, k}
        assert to_host_list(e_idxs_2d) == exp_idx
        assert to_host_list(e_vals_2d) == exp_val

        {e_vals_1d, e_idxs_1d} = Nx.top_k(row_1d_gpu, k: k)
        assert e_idxs_1d.shape == {k}
        assert to_host_list(e_idxs_1d) == exp_idx
        assert to_host_list(e_vals_1d) == exp_val
      end

      assert fallback_count() == fb0
    end
  end

  @tag :gpu
  test "NeuralDrafter.Transformer supports quantized W3/W4 proposal-only lm_head with Shortlist and 0 fallbacks" do
    if metal4_enabled?() do
      cfg = %{
        vocab_size: 256,
        hidden_size: 128,
        intermediate_size: 128,
        num_layers: 1,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 32,
        rotary_dim: 16,
        max_seq: 32,
        max_delta: 8,
        top_k: 4,
        dtype: :bf16
      }

      shortlist = Shortlist.build(Enum.to_list(0..63), [128, 255], vocab_size: 256)
      dense_w = Transformer.init_weights(cfg, seed: 31)
      lm_host = Nx.backend_copy(dense_w.lm_head, Nx.BinaryBackend)

      fb0 = fallback_count()

      for {bits, group_size} <- [{4, 64}, {3, 32}] do
        lm_qw_host = Quantization.quantize(lm_host, bits: bits, group_size: group_size)
        lm_qw_gpu = Nx.backend_transfer(lm_qw_host, @gpu_backend)

        lm_dequant_gpu =
          lm_qw_host |> Quantization.dequantize() |> Nx.backend_transfer(@gpu_backend)

        # Verify Shortlist.gather_rows/2 preserves exact quantized rows
        gathered_qw = Shortlist.gather_rows(lm_qw_host, shortlist)
        assert gathered_qw.shape == {shortlist.size, cfg.hidden_size}

        assert Nx.to_binary(Quantization.dequantize(gathered_qw)) ==
                 Nx.to_binary(
                   Shortlist.gather_rows(Quantization.dequantize(lm_qw_host), shortlist)
                 )

        tr_quant =
          Transformer.compile(cfg,
            weights: %{dense_w | lm_head: lm_qw_gpu},
            shortlist: shortlist
          )
          |> Transformer.prefill([1, 7, 13])

        tr_ref =
          Transformer.compile(cfg,
            weights: %{dense_w | lm_head: lm_dequant_gpu},
            shortlist: shortlist
          )
          |> Transformer.prefill([1, 7, 13])

        {mod_q, m_q} = NeuralDrafter.from_transformer(tr_quant, max_nodes: 6, top_k: 3)
        {mod_r, m_r} = NeuralDrafter.from_transformer(tr_ref, max_nodes: 6, top_k: 3)

        {:ok, draft_q, _} = NeuralDrafter.draft(mod_q, m_q, 17)
        {:ok, draft_r, _} = NeuralDrafter.draft(mod_r, m_r, 17)

        assert draft_q.tree.size == 6
        assert draft_q.tree.tokens == draft_r.tree.tokens
        assert draft_q.tree.parents == draft_r.tree.parents
      end

      # Also verify NeuralDrafter.Model + Shortlist accepts a QuantizedWeight lm_head directly
      lm_qw4 = Quantization.quantize(lm_host, bits: 4, group_size: 64)

      hidden =
        Nx.broadcast(
          Nx.tensor(0.25, type: :bf16, backend: Nx.BinaryBackend),
          {1, cfg.hidden_size}
        )

      {mod_m, st_m} =
        NeuralDrafter.from_model(
          step_fn: fn st, _tok -> {hidden, st} end,
          lm_head: lm_qw4,
          shortlist: shortlist,
          max_nodes: 4,
          top_k: 2
        )

      {:ok, model_draft, _} = NeuralDrafter.draft(mod_m, st_m, 1)
      assert model_draft.tree.size == 4
      assert Enum.all?(model_draft.tree.tokens, &Shortlist.member?(shortlist, &1))

      assert fallback_count() == fb0
    end
  end
end
