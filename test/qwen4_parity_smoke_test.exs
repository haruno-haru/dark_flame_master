unless Code.ensure_loaded?(Benchmarks.LLM.Safetensors) do
  Code.require_file("../benchmarks/llm/safetensors.ex", __DIR__)
end

unless Code.ensure_loaded?(DarkFlameMaster.Benchmarks.LLM.Qwen4) do
  Code.require_file("../benchmarks/llm/qwen4.ex", __DIR__)
end

unless Code.ensure_loaded?(DarkFlameMaster.Benchmarks.LLM.Qwen4Bench) do
  Code.require_file("../benchmarks/llm/qwen4_bench.exs", __DIR__)
end

defmodule DarkFlameMaster.Qwen4ParitySmokeTest do
  use ExUnit.Case, async: false

  alias Benchmarks.LLM.Safetensors
  alias DarkFlameMaster.{Backend, GPU, Metal4Plan, Quantization}
  alias DarkFlameMaster.Benchmarks.LLM.{Qwen4, Qwen4Bench}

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

  @anchor_base_ids [
    814,
    20_139,
    1204,
    6278,
    21_966,
    4779,
    12_056,
    1077,
    536,
    11,
    44_776,
    36_602,
    11,
    321,
    9966,
    1452,
    5979,
    44_896,
    944,
    303,
    7472,
    13,
    220
  ]

  @pp128_anchor_prefix_10 [
    321,
    9966,
    1452,
    5979,
    44_896,
    944,
    303,
    7472,
    13,
    220
  ]

  @pp128_anchor_expected_32 [
    321,
    9966,
    1452,
    5979,
    44_896,
    944,
    303,
    7472,
    13,
    220,
    15,
    15,
    25,
    15,
    15,
    25,
    15,
    15,
    735,
    220,
    15,
    15,
    25,
    15,
    15,
    25,
    15,
    18,
    735,
    220,
    15,
    15
  ]

  describe "Qwen4 N-gram hash math and config invariants" do
    test "rebuilds exact splitmix64 multipliers, prime vocab sizes, and token 814 row indices" do
      cfg = %{
        vocab_size: 248_320,
        ngram_size: 3,
        heads_per_ngram: 8,
        ngram_heads: 16,
        ngram_vocab_size_base: 10_000_000,
        seed: 1234,
        eos_token_id: 248_044
      }

      mults = Qwen4.ngram_multipliers(cfg, 0)
      assert mults == [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]

      sizes = Qwen4.ngram_head_vocab_sizes(cfg, 0)

      assert sizes == [
               10_000_019,
               10_000_079,
               10_000_103,
               10_000_121,
               10_000_139,
               10_000_141,
               10_000_169,
               10_000_189,
               10_000_223,
               10_000_229,
               10_000_247,
               10_000_253,
               10_000_261,
               10_000_271,
               10_000_303,
               10_000_339
             ]

      # Verify signed 64-bit modulo invariant (max product stays strictly below 2^63 - 1)
      max_prod = (cfg.vocab_size - 1) * Enum.max(mults)
      assert max_prod < 0x7FFFFFFFFFFFFFFF

      # Golden first-token indices for token 814 with empty history [eos, eos] computed via production Qwen4.ple_ngram_rows/3
      eos = cfg.eos_token_id
      ids_814 = Nx.tensor([[814]], type: :s64, backend: Nx.BinaryBackend)
      hist_empty = Nx.tensor([[eos, eos]], type: :s64, backend: Nx.BinaryBackend)

      {rows_t, hist_next} =
        Qwen4.ple_ngram_rows(ids_814, hist_empty,
          ngram_size: 3,
          eos_token_id: eos,
          heads_per_ngram: cfg.heads_per_ngram,
          ple_table_rows: sizes,
          ple_multipliers: mults
        )

      assert Nx.to_flat_list(hist_next) == [eos, 814]

      assert Nx.to_flat_list(rows_t) == [
               4_633_667,
               2_203_793,
               6_169_757,
               6_995_532,
               264_995,
               408_753,
               4_477_809,
               4_019_877,
               4_124_544,
               7_575_170,
               7_424_604,
               540_143,
               5_675_417,
               9_385_088,
               1_025_128,
               8_771_260
             ]

      # EOS clamping: when t1 == eos, t2_raw (999) MUST be clamped to eos, yielding identical rows!
      hist_clamped = Nx.tensor([[999, eos]], type: :s64, backend: Nx.BinaryBackend)

      {rows_clamped, _} =
        Qwen4.ple_ngram_rows(ids_814, hist_clamped,
          ngram_size: 3,
          eos_token_id: eos,
          heads_per_ngram: cfg.heads_per_ngram,
          ple_table_rows: sizes,
          ple_multipliers: mults
        )

      assert Nx.to_flat_list(rows_clamped) == Nx.to_flat_list(rows_t)

      # Non-EOS t1 != eos does NOT clamp t2_raw, changing the 3-gram half (indices 8..15).
      hist_live = Nx.tensor([[999, 42]], type: :s64, backend: Nx.BinaryBackend)

      {rows_live, hist_live_next} =
        Qwen4.ple_ngram_rows(ids_814, hist_live,
          ngram_size: 3,
          eos_token_id: eos,
          heads_per_ngram: cfg.heads_per_ngram,
          ple_table_rows: sizes,
          ple_multipliers: mults
        )

      assert Nx.to_flat_list(hist_live_next) == [42, 814]

      refute Enum.slice(Nx.to_flat_list(rows_live), 8, 8) ==
               Enum.slice(Nx.to_flat_list(rows_t), 8, 8)
    end

    test "validates PLE table dtype, shape, and byte_len before arena packing" do
      base = "model.layers.1.ple.ple_embedding.ngram_embedding.0"
      rows = 100
      dim = 128
      gs = 64

      valid_entries = %{
        (base <> ".weight") => %{nx_type: {:u, 32}, shape: {rows, 16}, byte_len: rows * 16 * 4},
        (base <> ".scales") => %{nx_type: {:bf, 16}, shape: {rows, 2}, byte_len: rows * 2 * 2},
        (base <> ".biases") => %{nx_type: {:bf, 16}, shape: {rows, 2}, byte_len: rows * 2 * 2}
      }

      seg = %{w_len: rows * 16 * 4, s_len: rows * 2 * 2, b_len: rows * 2 * 2}

      assert {_, _, _} =
               Qwen4.validate_ple_table_meta!(valid_entries, base, rows, dim, gs, :affine, seg)

      # Reject F16 scales copied raw into BF16 arena
      bad_scales_type = put_in(valid_entries[base <> ".scales"].nx_type, {:f, 16})

      assert_raise ArgumentError, ~r/PLE scales/, fn ->
        Qwen4.validate_ple_table_meta!(bad_scales_type, base, rows, dim, gs, :affine, seg)
      end

      # Reject wrong weight column count (decoupled from byte_len)
      bad_w_shape = put_in(valid_entries[base <> ".weight"].shape, {rows, 15})

      assert_raise ArgumentError, ~r/PLE weight .* mismatch:.*\{#{rows}, 15\}/, fn ->
        Qwen4.validate_ple_table_meta!(bad_w_shape, base, rows, dim, gs, :affine, seg)
      end

      # Reject truncated weight byte_len even when shape matches
      bad_w_len = put_in(valid_entries[base <> ".weight"].byte_len, rows * 16 * 4 - 4)

      assert_raise ArgumentError,
                   ~r/PLE weight .* mismatch:.*byte_len=#{rows * 16 * 4 - 4}/,
                   fn ->
                     Qwen4.validate_ple_table_meta!(bad_w_len, base, rows, dim, gs, :affine, seg)
                   end

      # Reject mismatched bias byte_len
      bad_b_len = put_in(valid_entries[base <> ".biases"].byte_len, rows * 2 * 2 - 4)

      assert_raise ArgumentError, ~r/PLE biases/, fn ->
        Qwen4.validate_ple_table_meta!(bad_b_len, base, rows, dim, gs, :affine, seg)
      end
    end

    test "rejects negative or out-of-range prefill and decode positions" do
      fake_engine = %{max_seq: 64, model: %{config: %{}}}

      assert_raise ArgumentError, ~r/invalid prefill range/, fn ->
        Qwen4.run_prefill(fake_engine, [1, 2, 3], %{}, pos_offset: -1)
      end

      assert_raise ArgumentError, ~r/invalid prefill range/, fn ->
        Qwen4.run_prefill(fake_engine, [1, 2, 3], %{}, pos_offset: 62)
      end

      assert_raise ArgumentError, ~r/decode position/, fn ->
        Qwen4.run_decode_step(fake_engine, nil, nil, -1, %{})
      end

      assert_raise ArgumentError, ~r/decode position/, fn ->
        Qwen4.run_decode_step(fake_engine, nil, nil, 64, %{})
      end
    end

    test "accounts for tied lm_head weights in decode byte budget" do
      store = %{
        total_bytes: 1_000_000,
        entries: %{
          "model.embed_tokens.weight" => %{byte_len: 400_000},
          "model.layers.0.mlp.switch_mlp.down_proj.weight" => %{byte_len: 320_000},
          "model.layers.1.ple.ple_embedding.ngram_embedding.0.weight" => %{byte_len: 100_000},
          "model.layers.0.input_layernorm.weight" => %{byte_len: 180_000}
        }
      }

      base_cfg = %{
        vocab_size: 1000,
        num_experts: 8,
        num_experts_per_tok: 2,
        ngram_heads: 16,
        ple_head_dim: 128,
        group_size: 64,
        tie_word_embeddings: false
      }

      {untied_bytes, ple_bytes} = Qwen4.compute_active_decode_bytes(store, base_cfg)

      {tied_bytes, ^ple_bytes} =
        Qwen4.compute_active_decode_bytes(store, %{base_cfg | tie_word_embeddings: true})

      assert ple_bytes == 100_000
      assert tied_bytes - untied_bytes == 400_000

      # Symmetric PLE uses 2 metadata B/group vs 4 B/group for affine (16 * 2 * 2 = 64 B difference)
      {aff_bytes, _} =
        Qwen4.compute_active_decode_bytes(
          store,
          Map.merge(base_cfg, %{quant_mode: :affine, ple_layer_ids: [2]})
        )

      {sym_bytes, _} =
        Qwen4.compute_active_decode_bytes(
          store,
          Map.merge(base_cfg, %{quant_mode: :symmetric, ple_layer_ids: [2]})
        )

      assert aff_bytes - sym_bytes == 64
    end

    test "run_decode_block4 dispatches dynamic ple_layer_ids without hardcoding layer 1" do
      mk_model = fn ple_layer_ids ->
        layer_types = [
          :linear_attention,
          :linear_attention,
          :linear_attention,
          :full_attention,
          :linear_attention,
          :linear_attention,
          :linear_attention,
          :full_attention
        ]

        ple_map =
          ple_layer_ids
          |> Enum.with_index()
          |> Map.new(fn {one_based, pi} ->
            {one_based - 1, %{ple_idx: pi, weights: {:ple_w, one_based - 1}}}
          end)

        ple_layers =
          ple_layer_ids
          |> Enum.with_index()
          |> Map.new(fn {one_based, pi} -> {one_based - 1, pi} end)

        cfg = %{
          num_hidden_layers: 8,
          layer_types: layer_types,
          indexer_budget: 2048,
          eos_token_id: 0,
          hc_dim: 2,
          linear_num_key_heads: 1,
          linear_num_value_heads: 1,
          linear_key_head_dim: 2,
          linear_value_head_dim: 2,
          linear_conv_kernel_dim: 2,
          num_key_value_heads: 1,
          head_dim: 2,
          indexer_head_dim: 2,
          ple_short_conv_state_len: 1,
          ple_layers: ple_layers
        }

        %{
          config: cfg,
          layers: Enum.map(0..7, &{:lw, &1}),
          ple: ple_map
        }
      end

      t = fn v -> Nx.tensor([v], type: :f32, backend: Nx.BinaryBackend) end

      mk_caches = fn cfg ->
        base = Qwen4.init_caches(cfg, 4, backend: Nx.BinaryBackend)

        layers =
          base.layers
          |> Enum.with_index()
          |> Enum.map(fn
            {{:linear, cs, rs}, idx} ->
              base_v = (idx + 1) * 10.0

              {:linear,
               Nx.broadcast(
                 Nx.tensor(base_v + 1.0, type: :bf16, backend: Nx.BinaryBackend),
                 cs.shape
               ),
               Nx.broadcast(
                 Nx.tensor(base_v + 2.0, type: :f32, backend: Nx.BinaryBackend),
                 rs.shape
               )}

            {{:attn, kc, vc, rk, bk}, idx} ->
              base_v = (idx + 1) * 10.0

              {:attn,
               Nx.broadcast(
                 Nx.tensor(base_v + 1.0, type: :bf16, backend: Nx.BinaryBackend),
                 kc.shape
               ),
               Nx.broadcast(
                 Nx.tensor(base_v + 2.0, type: :bf16, backend: Nx.BinaryBackend),
                 vc.shape
               ),
               Nx.broadcast(
                 Nx.tensor(base_v + 3.0, type: :bf16, backend: Nx.BinaryBackend),
                 rk.shape
               ),
               Nx.broadcast(
                 Nx.tensor(base_v + 4.0, type: :bf16, backend: Nx.BinaryBackend),
                 bk.shape
               )}
          end)

        ple =
          Map.new(base.ple, fn {idx, {pc, _ph}} ->
            id = idx + 1

            pc_v =
              Nx.broadcast(Nx.tensor(id * 10.0, type: :bf16, backend: Nx.BinaryBackend), pc.shape)

            ph_v = Nx.tensor([[id * 10, id * 10 + 1]], type: :s64, backend: Nx.BinaryBackend)
            {idx, {pc_v, ph_v}}
          end)

        %{base | layers: layers, ple: ple}
      end

      r4_fn = fn h, {c0, r0, c1, r1, c2, r2, k3, v3, rk3, bk3}, _pos, _w ->
        {Nx.add(h, 1.0),
         {Nx.add(c0, 1.0), Nx.add(r0, 1.0), Nx.add(c1, 1.0), Nx.add(r1, 1.0), Nx.add(c2, 1.0),
          Nx.add(r2, 1.0), Nx.add(k3, 1.0), Nx.add(v3, 1.0), Nx.add(rk3, 1.0), Nx.add(bk3, 1.0)}}
      end

      f4_fn = fn ple_idx ->
        fn h, _ids, {c0, r0, pc, ph, c1, r1, c2, r2, k3, v3, rk3, bk3}, _pos, _w ->
          {Nx.add(h, 10.0 + ple_idx),
           {Nx.add(c0, 2.0), Nx.add(r0, 2.0), Nx.add(pc, 1.0), Nx.add(ph, 1), Nx.add(c1, 2.0),
            Nx.add(r1, 2.0), Nx.add(c2, 2.0), Nx.add(r2, 2.0), Nx.add(k3, 2.0), Nx.add(v3, 2.0),
            Nx.add(rk3, 2.0), Nx.add(bk3, 2.0)}}
        end
      end

      dn_fn = fn h, cs, rs, _w -> {Nx.add(h, 0.25), Nx.add(cs, 3.0), Nx.add(rs, 3.0)} end

      qsa_fn = fn h, kc, vc, rk, bk, _pos, _w ->
        {Nx.add(h, 0.25), Nx.add(kc, 4.0), Nx.add(vc, 4.0), Nx.add(rk, 4.0), Nx.add(bk, 4.0)}
      end

      ple_fn = fn ple_idx ->
        fn h, _ids, pc, ph, _w ->
          {Nx.add(h, 100.0 + ple_idx), Nx.add(pc, 2.0), Nx.add(ph, 2)}
        end
      end

      layer_first_vals = fn layers ->
        Enum.map(layers, fn
          {:linear, cs, rs} ->
            {:linear, hd(Nx.to_flat_list(Nx.as_type(cs, :f32))), hd(Nx.to_flat_list(rs))}

          {:attn, kc, vc, rk, bk} ->
            {:attn, hd(Nx.to_flat_list(Nx.as_type(kc, :f32))),
             hd(Nx.to_flat_list(Nx.as_type(vc, :f32))), hd(Nx.to_flat_list(Nx.as_type(rk, :f32))),
             hd(Nx.to_flat_list(Nx.as_type(bk, :f32)))}
        end)
      end

      # 1) Non-1 PLE at layer 5 (ple_layer_ids: [6]): chunk 0 regular4 (+1), chunk 1 ple1_4(5) (+2)
      m5 = mk_model.([6])
      sched5 = Qwen4.build_block4_schedule(m5)
      assert [{:regular4, _}, {:ple1_4, 5, _}] = sched5

      eng5 = %{
        model: m5,
        block4_schedule: sched5,
        regular4_dense_fn: r4_fn,
        regular4_sparse_fn: nil,
        ple1_block4_dense_fns: %{5 => f4_fn.(5)},
        ple1_block4_sparse_fns: %{},
        ple_dec_fns: %{5 => ple_fn.(5)},
        dn_dec_fn: dn_fn,
        qsa_dec_dense_fn: qsa_fn,
        qsa_dec_sparse_fn: nil
      }

      {h5, c5} =
        Qwen4.run_decode_block4(eng5, t.(0.0), t.(0), t.(0), false, mk_caches.(m5.config))

      assert Nx.to_flat_list(h5) == [16.0]
      assert Map.keys(c5.ple) == [5]
      assert Nx.to_flat_list(elem(c5.ple[5], 0)) == [61.0, 61.0]
      assert Nx.type(elem(c5.ple[5], 1)) == {:s, 64}
      assert Nx.to_flat_list(elem(c5.ple[5], 1)) == [61, 62]

      assert layer_first_vals.(c5.layers) == [
               {:linear, 12.0, 13.0},
               {:linear, 22.0, 23.0},
               {:linear, 32.0, 33.0},
               {:attn, 42.0, 43.0, 44.0, 45.0},
               {:linear, 53.0, 54.0},
               {:linear, 63.0, 64.0},
               {:linear, 73.0, 74.0},
               {:attn, 83.0, 84.0, 85.0, 86.0}
             ]

      # 2) Multi-PLE at layers 0 and 5 (ple_layer_ids: [1, 6]): chunk 0 per_layer (+3/+4), chunk 1 ple1_4(5) (+2)
      m05 = mk_model.([1, 6])
      sched05 = Qwen4.build_block4_schedule(m05)
      assert [{:per_layer, _}, {:ple1_4, 5, _}] = sched05

      eng05 = %{
        model: m05,
        block4_schedule: sched05,
        regular4_dense_fn: r4_fn,
        regular4_sparse_fn: nil,
        ple1_block4_dense_fns: %{5 => f4_fn.(5)},
        ple1_block4_sparse_fns: %{},
        ple_dec_fns: %{0 => ple_fn.(0), 5 => ple_fn.(5)},
        dn_dec_fn: dn_fn,
        qsa_dec_dense_fn: qsa_fn,
        qsa_dec_sparse_fn: nil
      }

      {h05, c05} =
        Qwen4.run_decode_block4(eng05, t.(0.0), t.(0), t.(0), false, mk_caches.(m05.config))

      assert Nx.to_flat_list(h05) == [116.0]
      assert Enum.sort(Map.keys(c05.ple)) == [0, 5]
      assert Nx.to_flat_list(elem(c05.ple[0], 0)) == [12.0, 12.0]
      assert Nx.to_flat_list(elem(c05.ple[0], 1)) == [12, 13]
      assert Nx.to_flat_list(elem(c05.ple[5], 0)) == [61.0, 61.0]
      assert Nx.to_flat_list(elem(c05.ple[5], 1)) == [61, 62]

      assert layer_first_vals.(c05.layers) == [
               {:linear, 14.0, 15.0},
               {:linear, 24.0, 25.0},
               {:linear, 34.0, 35.0},
               {:attn, 45.0, 46.0, 47.0, 48.0},
               {:linear, 53.0, 54.0},
               {:linear, 63.0, 64.0},
               {:linear, 73.0, 74.0},
               {:attn, 83.0, 84.0, 85.0, 86.0}
             ]

      # 3) Zero PLE layers (ple_layer_ids: []): both chunks regular4 (+1)
      m0 = mk_model.([])
      sched0 = Qwen4.build_block4_schedule(m0)
      assert [{:regular4, _}, {:regular4, _}] = sched0

      eng0 = %{
        model: m0,
        block4_schedule: sched0,
        regular4_dense_fn: r4_fn,
        regular4_sparse_fn: nil,
        ple1_block4_dense_fns: %{},
        ple1_block4_sparse_fns: %{},
        ple_dec_fns: %{},
        dn_dec_fn: dn_fn,
        qsa_dec_dense_fn: qsa_fn,
        qsa_dec_sparse_fn: nil
      }

      {h0, c0} =
        Qwen4.run_decode_block4(eng0, t.(0.0), t.(0), t.(0), false, mk_caches.(m0.config))

      assert Nx.to_flat_list(h0) == [2.0]
      assert c0.ple == %{}

      assert layer_first_vals.(c0.layers) == [
               {:linear, 12.0, 13.0},
               {:linear, 22.0, 23.0},
               {:linear, 32.0, 33.0},
               {:attn, 42.0, 43.0, 44.0, 45.0},
               {:linear, 52.0, 53.0},
               {:linear, 62.0, 63.0},
               {:linear, 72.0, 73.0},
               {:attn, 82.0, 83.0, 84.0, 85.0}
             ]

      # 4) Missing sparse template with leading :per_layer chunk must fail UP FRONT
      # before invoking or donating ANY earlier PLE / DeltaNet chunk function.
      parent = self()

      spy_eng05 = %{
        eng05
        | ple_dec_fns: %{
            0 => fn h, ids, pc, ph, w ->
              send(parent, {:called, :ple, 0})
              ple_fn.(0).(h, ids, pc, ph, w)
            end,
            5 => fn h, ids, pc, ph, w ->
              send(parent, {:called, :ple, 5})
              ple_fn.(5).(h, ids, pc, ph, w)
            end
          },
          dn_dec_fn: fn h, cs, rs, lw ->
            send(parent, {:called, :dn})
            dn_fn.(h, cs, rs, lw)
          end
      }

      assert_raise ArgumentError, ~r/compile_sparse: false/, fn ->
        Qwen4.run_decode_block4(spy_eng05, t.(0.0), t.(0), t.(0), true, mk_caches.(m05.config))
      end

      refute_received {:called, _}
      refute_received {:called, _, _}

      # 4b) Even when chunk 0's QSA sparse template IS present, missing chunk 1 ple1_block4_sparse
      #     must fail UP FRONT before invoking any chunk-0 PLE/DeltaNet function (not shadowed by QSA!).
      spy_eng05_ple_missing = %{spy_eng05 | qsa_dec_sparse_fn: qsa_fn}

      assert_raise ArgumentError, ~r/compile_sparse: false/, fn ->
        Qwen4.run_decode_block4(
          spy_eng05_ple_missing,
          t.(0.0),
          t.(0),
          t.(0),
          true,
          mk_caches.(m05.config)
        )
      end

      refute_received {:called, _}
      refute_received {:called, _, _}

      # 4c) Missing chunk-1 dense ple1_block4 template also fails UP FRONT with its PLE-specific error.
      spy_eng05_dense_ple_missing = %{spy_eng05 | ple1_block4_dense_fns: %{}}

      assert_raise ArgumentError,
                   ~r/missing compiled ple1_block4 decode template for layer 5/,
                   fn ->
                     Qwen4.run_decode_block4(
                       spy_eng05_dense_ple_missing,
                       t.(0.0),
                       t.(0),
                       t.(0),
                       false,
                       mk_caches.(m05.config)
                     )
                   end

      refute_received {:called, _}
      refute_received {:called, _, _}
    end

    test "read_config! rejects indexer_kv_heads != 1" do
      dir =
        Path.join(
          System.tmp_dir!(),
          "dfm_qwen4_cfg_test_#{System.unique_integer([:positive, :monotonic])}"
        )

      File.mkdir_p!(dir)
      on_exit(fn -> File.rm_rf!(dir) end)

      cfg_json = %{
        "model_type" => "qwen4_moe",
        "hidden_size" => 64,
        "num_hidden_layers" => 4,
        "hc_count" => 2,
        "hc_lowrank" => 64,
        "head_dim" => 64,
        "vocab_size" => 128,
        "eos_token_id" => 0,
        "linear_num_key_heads" => 1,
        "linear_num_value_heads" => 2,
        "linear_key_head_dim" => 64,
        "linear_value_head_dim" => 64,
        "linear_conv_kernel_dim" => 4,
        "num_attention_heads" => 2,
        "num_key_value_heads" => 1,
        "indexer_n_heads" => 1,
        "indexer_kv_heads" => 2,
        "indexer_head_dim" => 64,
        "indexer_budget" => 32,
        "indexer_compress_ratio" => 4,
        "num_experts" => 4,
        "num_experts_per_tok" => 2,
        "moe_intermediate_size" => 64,
        "shared_expert_intermediate_size" => 64,
        "ngram_size" => 3,
        "heads_per_ngram" => 1,
        "ple_embed_dim" => 128,
        "ngram_vocab_size_base" => 16
      }

      File.write!(Path.join(dir, "config.json"), :json.encode(cfg_json) |> IO.iodata_to_binary())

      assert_raise ArgumentError, ~r/indexer_kv_heads/, fn ->
        Qwen4.read_config!(dir)
      end
    end

    test "check_teacher_forced_probes! enforces numeric max_d tolerance against sign flips" do
      ref = %{
        "embed" => %{"last_first16" => List.duplicate(1.0, 16), "last_l2" => 4.0},
        "layer_39" => %{"last_first16" => List.duplicate(2.0, 16), "last_l2" => 8.0}
      }

      good = %{
        "embed" => %{last_first16: List.duplicate(1.001, 16), last_l2: 4.004},
        "layer_39" => %{last_first16: List.duplicate(2.05, 16), last_l2: 8.1}
      }

      assert :ok == Qwen4Bench.check_teacher_forced_probes!(good, ref, ["embed", "layer_39"])

      # Negated first-16 activations keep identical L2 norm (l2_rel == 0.0) but must fail max_d bound
      negated = %{
        "embed" => %{last_first16: List.duplicate(-1.0, 16), last_l2: 4.0},
        "layer_39" => %{last_first16: List.duplicate(2.0, 16), last_l2: 8.0}
      }

      assert_raise RuntimeError, ~r/teacher-forced probe divergence/, fn ->
        Qwen4Bench.check_teacher_forced_probes!(negated, ref, ["embed", "layer_39"])
      end

      negated_deep = %{
        "embed" => %{last_first16: List.duplicate(1.0, 16), last_l2: 4.0},
        "layer_39" => %{last_first16: List.duplicate(-2.0, 16), last_l2: 8.0}
      }

      assert_raise RuntimeError, ~r/teacher-forced probe divergence/, fn ->
        Qwen4Bench.check_teacher_forced_probes!(negated_deep, ref, ["embed", "layer_39"])
      end

      # Truncated last_first16 (< 16 elements) must fail even if values match
      trunc_ref = put_in(ref["embed"]["last_first16"], [1.0, 1.0])
      trunc_got = put_in(good["embed"][:last_first16], [1.0, 1.0])

      assert_raise RuntimeError, ~r/truncated_probe/, fn ->
        Qwen4Bench.check_teacher_forced_probes!(trunc_got, trunc_ref, ["embed"])
      end
    end

    test "parity CLI enforces sparse_2048 max_seq, rejects truncated refs, and checks final top-5 logit values" do
      mk_probe = fn v -> %{"last_first16" => List.duplicate(v, 16), "last_l2" => 4.0} end

      top5_ref = %{
        "ids" => [321, 9966, 1452, 5979, 44_896],
        "vals" => [18.5, 16.0, 14.2, 13.1, 12.4],
        "margin" => 2.5
      }

      probes_ref = %{
        "embed" => mk_probe.(1.0),
        "layer_0" => mk_probe.(1.0),
        "after_ple" => mk_probe.(1.0),
        "layer_1" => mk_probe.(1.0),
        "layer_2" => mk_probe.(1.0),
        "layer_3" => mk_probe.(1.0),
        "layer_39" => mk_probe.(1.0),
        "final_mixed" => mk_probe.(1.0),
        "final_logits_top5" => top5_ref
      }

      tok32 = Enum.to_list(1..32)
      tok12 = Enum.to_list(1..12)

      full_ref = %{
        "eng" => %{
          "prompt_ids" => [10, 20, 30],
          "probes" => probes_ref,
          "greedy_32_oneshot" => tok32,
          "greedy_32_genstep" => tok32
        },
        "code" => %{"prompt_ids" => [10, 20], "greedy_32_oneshot" => tok32},
        "pp128_anchor" => %{
          "prompt_ids" => List.duplicate(10, 128),
          "greedy_32_oneshot" => tok32,
          "greedy_32_genstep" => tok32
        },
        "pp128_nonper" => %{
          "prompt_ids" => List.duplicate(11, 128),
          "greedy_32_oneshot" => tok32,
          "greedy_32_genstep" => tok32
        },
        "pp512_nonper" => %{
          "prompt_ids" => List.duplicate(12, 512),
          "greedy_32_oneshot" => tok32
        },
        "sparse_2048" => %{
          "prompt_ids" => List.duplicate(13, 2048),
          "greedy_12_oneshot" => tok12
        }
      }

      # resolve_sync_modes!/1 normalizes CLI strings and atom forms and rejects unknown modes.
      assert Qwen4Bench.resolve_sync_modes!("streaming") == [:streaming]
      assert Qwen4Bench.resolve_sync_modes!("pipelined") == [:pipelined]
      assert Qwen4Bench.resolve_sync_modes!("both") == [:streaming, :pipelined]
      assert Qwen4Bench.resolve_sync_modes!(:streaming) == [:streaming]
      assert Qwen4Bench.resolve_sync_modes!([:pipelined, :streaming]) == [:pipelined, :streaming]

      assert_raise ArgumentError, ~r/--sync-mode must be/, fn ->
        Qwen4Bench.resolve_sync_modes!("invalid_mode")
      end

      # Never silently skip sparse_2048 when max_seq is too small (2048 < 2059)
      assert_raise ArgumentError, ~r/sparse_2048.*max_seq >= 2059/, fn ->
        Qwen4Bench.build_parity_cases!(full_ref, 2048, 32)
      end

      # Reject sparse_2048 prompt shorter than indexer_budget
      short_sparse_ref = put_in(full_ref["sparse_2048"]["prompt_ids"], List.duplicate(13, 2047))

      assert_raise ArgumentError, ~r/requires prompt_ids length >= indexer_budget/, fn ->
        Qwen4Bench.build_parity_cases!(short_sparse_ref, 2059, 32, 2048)
      end

      cases = Qwen4Bench.build_parity_cases!(full_ref, 2059, 32, 2048)
      assert length(cases) == 9

      assert Enum.map(cases, fn {label, _pids, _exp, len, pmode} -> {label, len, pmode} end) == [
               {"eng (oneshot)", 32, :oneshot},
               {"eng (split_last)", 32, :split_last},
               {"code (oneshot)", 32, :oneshot},
               {"pp128_anchor (oneshot)", 32, :oneshot},
               {"pp128_anchor (127+1)", 32, :split_last},
               {"pp128_nonper (oneshot)", 32, :oneshot},
               {"pp128_nonper (127+1)", 32, :split_last},
               {"pp512_nonper (oneshot)", 32, :oneshot},
               {"sparse_2048 (2048->2059)", 12, :oneshot}
             ]

      # Reject truncated prompt/tok32 when gen_tokens differs from 32 or sparse_2048 lacks tokens
      assert Enum.all?(cases, fn {_label, pids, exp, len, _pmode} ->
               is_list(pids) and length(pids) > 0 and length(exp) == len
             end)

      # Truncated greedy token arrays must be rejected loudly
      trunc_greedy = put_in(full_ref["eng"]["greedy_32_oneshot"], [1])

      assert_raise ArgumentError, ~r/requires exactly 32 integer tokens/, fn ->
        Qwen4Bench.build_parity_cases!(trunc_greedy, 2059, 32)
      end

      trunc_sparse = put_in(full_ref["sparse_2048"]["greedy_12_oneshot"], Enum.to_list(1..11))

      assert_raise ArgumentError, ~r/requires exactly 12 integer tokens/, fn ->
        Qwen4Bench.build_parity_cases!(trunc_sparse, 2059, 32)
      end

      trunc_probe = put_in(full_ref["eng"]["probes"]["layer_0"]["last_first16"], [1.0, 2.0])

      assert_raise ArgumentError, ~r/16-element numeric last_first16/, fn ->
        Qwen4Bench.build_parity_cases!(trunc_probe, 2059, 32)
      end

      # Final top-5 logits check verifies ALL 5 IDs, rank consistency, numeric values/margin,
      # and integer-valued JSON logits (coerced cleanly without Float.round FunctionClauseError).
      good_top5 = %{
        ids: [321, 9966, 1452, 5979, 44_896],
        vals: [18.4, 15.9, 14.1, 13.0, 12.3],
        margin: 2.5
      }

      assert :ok == Qwen4Bench.check_final_logits_top5!(good_top5, top5_ref)

      int_top5_ref = %{
        "ids" => [321, 9966, 1452, 5979, 44_896],
        "vals" => [18, 16, 14, 13, 12],
        "margin" => 2
      }

      assert :ok == Qwen4Bench.check_final_logits_top5!(good_top5, int_top5_ref)

      assert Qwen4Bench.format_top5_line("top5 ref", int_top5_ref) =~
               "[18.0, 16.0, 14.0, 13.0, 12.0]"

      bad_val_top5 = %{good_top5 | vals: [18.4, 15.9, 14.1, 13.0, 2.0]}

      assert_raise RuntimeError, ~r/final_logits_top5 value divergence/, fn ->
        Qwen4Bench.check_final_logits_top5!(bad_val_top5, top5_ref)
      end

      bad_id_top5 = %{good_top5 | ids: [999, 9966, 1452, 5979, 44_896]}

      assert_raise RuntimeError, ~r/top-1 logit mismatch/, fn ->
        Qwen4Bench.check_final_logits_top5!(bad_id_top5, top5_ref)
      end

      # Rank 2..5 wrong token ID MUST be rejected (not silently ignored).
      bad_rank2_top5 = %{good_top5 | ids: [321, 99_999, 1452, 5979, 44_896]}

      assert_raise RuntimeError, ~r/token ID set mismatch/, fn ->
        Qwen4Bench.check_final_logits_top5!(bad_rank2_top5, top5_ref)
      end

      # Swapped well-separated ranks (rank 2=15.9 vs rank 5=12.3, diff 3.6 > val_tol) MUST fail.
      swapped_rank_top5 = %{good_top5 | ids: [321, 44_896, 1452, 5979, 9966]}

      assert_raise RuntimeError, ~r/rank mismatch/, fn ->
        Qwen4Bench.check_final_logits_top5!(swapped_rank_top5, top5_ref)
      end

      # Duplicate token IDs in top-5 MUST be rejected.
      dup_id_top5 = %{good_top5 | ids: [321, 9966, 9966, 5979, 44_896]}

      assert_raise ArgumentError, ~r/5 distinct integer ids/, fn ->
        Qwen4Bench.check_final_logits_top5!(dup_id_top5, top5_ref)
      end

      trunc_top5 = %{ids: [321], vals: [18.5], margin: 2.5}

      assert_raise ArgumentError, ~r/exactly 5 integer ids/, fn ->
        Qwen4Bench.check_final_logits_top5!(trunc_top5, top5_ref)
      end

      # Rank-swapped token-ID logit drift (1.5 > val_tol=1.0) MUST fail even when rank-zipped diff
      # (0.7 <= 1.0) and margin_diff (0.0 <= 0.5) would both falsely pass.
      id_drift_ref = %{
        "ids" => [10, 20, 30, 40, 50],
        "vals" => [10.0, 9.0, 8.0, 7.2, 6.0],
        "margin" => 1.0
      }

      id_drift_got = %{
        ids: [10, 20, 40, 30, 50],
        vals: [10.0, 9.0, 8.7, 6.5, 6.0],
        margin: 1.0
      }

      assert_raise RuntimeError,
                   ~r/final_logits_top5 value divergence: max_val_diff=1\.5e\+0.*margin_diff=0\.0e\+0/,
                   fn ->
                     Qwen4Bench.check_final_logits_top5!(id_drift_got, id_drift_ref)
                   end

      # Non-descending vals and inconsistent margin MUST be rejected by validate_top5_entry!.
      non_desc_top5 = %{good_top5 | vals: [18.4, 15.9, 13.0, 14.1, 12.3]}

      assert_raise ArgumentError, ~r/non-increasing order/, fn ->
        Qwen4Bench.check_final_logits_top5!(non_desc_top5, top5_ref)
      end

      bad_margin_top5 = %{good_top5 | margin: 5.0}

      assert_raise ArgumentError, ~r/margin.*does not match/, fn ->
        Qwen4Bench.check_final_logits_top5!(bad_margin_top5, top5_ref)
      end

      # Pure margin-divergence branch: max_val_diff (0.4 <= val_tol=1.0) passes while
      # margin_diff (0.8 > margin_tol=0.5) MUST fail!
      margin_div_got = %{
        ids: [10, 20, 30, 40, 50],
        vals: [10.4, 8.6, 8.0, 7.0, 6.0],
        margin: 1.8
      }

      assert_raise RuntimeError,
                   ~r/final_logits_top5 value divergence: max_val_diff=4\.0e-1.*margin_diff=8\.0e-1/,
                   fn ->
                     Qwen4Bench.check_final_logits_top5!(margin_div_got, id_drift_ref)
                   end
    end

    test "Qwen4 runner validates prompt token IDs, sync_mode, and full caches structure" do
      cfg = %{
        vocab_size: 128,
        num_hidden_layers: 4,
        layer_types: [:linear_attention, :linear_attention, :linear_attention, :full_attention],
        indexer_budget: 16,
        eos_token_id: 0,
        hc_dim: 4,
        linear_num_key_heads: 1,
        linear_num_value_heads: 1,
        linear_key_head_dim: 2,
        linear_value_head_dim: 2,
        linear_conv_kernel_dim: 2,
        num_key_value_heads: 1,
        head_dim: 2,
        indexer_head_dim: 2,
        ple_short_conv_state_len: 1,
        ple_layers: %{1 => 0}
      }

      fake_engine = %{
        max_seq: 32,
        block_layers: 1,
        model: %{config: cfg, ple: %{1 => %{}}}
      }

      valid_caches = Qwen4.init_caches(cfg, 32, backend: Nx.BinaryBackend)
      valid_layers = valid_caches.layers

      # Invalid :sync_mode and :prefill_mode must raise ArgumentError up front
      assert_raise ArgumentError, ~r/invalid :sync_mode/, fn ->
        Qwen4.generate(fake_engine, [1, 2], 1, caches: valid_caches, sync_mode: :bogus)
      end

      assert_raise ArgumentError, ~r/invalid :prefill_mode/, fn ->
        Qwen4.generate(fake_engine, [1, 2], 1, caches: valid_caches, prefill_mode: :bogus)
      end

      # OOB or negative prompt token IDs must be rejected before embed/PLE
      for bad_ids <- [[-1], [128], [0, 999], [1.5]] do
        assert_raise ArgumentError, ~r/out of bounds/, fn ->
          Qwen4.run_prefill(fake_engine, bad_ids, valid_caches)
        end

        assert_raise ArgumentError, ~r/out of bounds/, fn ->
          Qwen4.generate(fake_engine, bad_ids, 2, caches: valid_caches)
        end

        assert_raise ArgumentError, ~r/out of bounds/, fn ->
          Qwen4.run_teacher_forced_probes(fake_engine, bad_ids)
        end
      end

      # Undersized caches.layers must be rejected instead of silently skipping layers via Enum.zip
      short_caches = %{valid_caches | layers: Enum.take(valid_layers, 2)}

      assert_raise ArgumentError, ~r/caches\.layers length mismatch/, fn ->
        Qwen4.run_prefill(fake_engine, [1, 2], short_caches)
      end

      assert_raise ArgumentError, ~r/caches\.layers length mismatch/, fn ->
        Qwen4.generate(fake_engine, [1, 2], 2, caches: short_caches)
      end

      assert_raise ArgumentError, ~r/caches\.layers length mismatch/, fn ->
        Qwen4.run_decode_step(fake_engine, nil, nil, 0, short_caches)
      end

      # Stale populated caches (pos > 0) must be rejected at pos == 0
      stale_caches = %{valid_caches | pos: 5}

      assert_raise ArgumentError, ~r/caches position mismatch/, fn ->
        Qwen4.run_prefill(fake_engine, [1, 2], stale_caches, pos_offset: 0)
      end

      assert_raise ArgumentError, ~r/caches position mismatch/, fn ->
        Qwen4.generate(fake_engine, [1, 2], 2, caches: stale_caches)
      end

      assert_raise ArgumentError, ~r/caches position mismatch/, fn ->
        Qwen4.run_decode_step(fake_engine, nil, nil, 0, stale_caches)
      end

      # Missing :pos or missing PLE state must also be rejected
      assert_raise ArgumentError, ~r/must track non-negative integer :pos/, fn ->
        Qwen4.run_prefill(fake_engine, [1, 2], Map.delete(valid_caches, :pos))
      end

      assert_raise ArgumentError, ~r/caches\.ple is missing/, fn ->
        Qwen4.run_prefill(fake_engine, [1, 2], %{valid_caches | ple: %{}})
      end

      # Wrong shape/type on vc, rk, bk, linear conv/rec, and PLE conv/hist MUST be rejected.
      [l0, l1, l2, {:attn, kc, vc, rk, bk}] = valid_layers
      {:linear, cs0, rs0} = l0
      {pc1, ph1} = valid_caches.ple[1]

      bad_shape_cases = [
        %{valid_caches | layers: [l0, l1, l2, {:attn, kc, Nx.as_type(vc, :f32), rk, bk}]},
        %{
          valid_caches
          | layers: [l0, l1, l2, {:attn, kc, vc, Nx.slice(rk, [0, 0, 0], [1, 16, 2]), bk}]
        },
        %{valid_caches | layers: [l0, l1, l2, {:attn, kc, vc, rk, Nx.as_type(bk, :f32)}]},
        %{
          valid_caches
          | layers: [{:linear, Nx.as_type(cs0, :f32), rs0}, l1, l2, {:attn, kc, vc, rk, bk}]
        },
        %{
          valid_caches
          | layers: [{:linear, cs0, Nx.as_type(rs0, :bf16)}, l1, l2, {:attn, kc, vc, rk, bk}]
        },
        %{
          valid_caches
          | layers: [
              {:linear, Nx.rename(cs0, [:b, :s, :c]), rs0},
              l1,
              l2,
              {:attn, kc, vc, rk, bk}
            ]
        },
        %{
          valid_caches
          | layers: [l0, l1, l2, {:attn, Nx.rename(kc, [:b, :h, :t, :d]), vc, rk, bk}]
        },
        %{valid_caches | ple: %{1 => {Nx.as_type(pc1, :f32), ph1}}},
        %{valid_caches | ple: %{1 => {pc1, Nx.as_type(ph1, :s32)}}}
      ]

      for bad_c <- bad_shape_cases do
        assert_raise ArgumentError, ~r/spec mismatch/, fn ->
          Qwen4.run_prefill(fake_engine, [1, 2], bad_c)
        end
      end

      # TemplateBackend, wrong GPU device_id, CPU Backend, and unexpected extra caches.ple keys
      # MUST all be rejected up front.
      tmpl_cs0 = Nx.to_template(cs0)

      wrong_dev_cs0 = %{
        cs0
        | data: %DarkFlameMaster.Backend{device: :gpu, device_id: 1, ref: make_ref()}
      }

      cpu_backend_cs0 = %{
        cs0
        | data: %DarkFlameMaster.Backend{device: :cpu, device_id: nil, ref: <<>>}
      }

      assert_raise ArgumentError, ~r/TemplateBackend/, fn ->
        Qwen4.run_prefill(
          fake_engine,
          [1, 2],
          %{valid_caches | layers: [{:linear, tmpl_cs0, rs0}, l1, l2, {:attn, kc, vc, rk, bk}]}
        )
      end

      assert_raise ArgumentError, ~r/GPU device 1/, fn ->
        Qwen4.run_prefill(
          fake_engine,
          [1, 2],
          %{
            valid_caches
            | layers: [{:linear, wrong_dev_cs0, rs0}, l1, l2, {:attn, kc, vc, rk, bk}]
          }
        )
      end

      assert_raise ArgumentError, ~r/must reside on GPU device 0/, fn ->
        Qwen4.run_prefill(
          fake_engine,
          [1, 2],
          %{
            valid_caches
            | layers: [{:linear, cpu_backend_cs0, rs0}, l1, l2, {:attn, kc, vc, rk, bk}]
          }
        )
      end

      assert_raise ArgumentError, ~r/unexpected layer keys/, fn ->
        Qwen4.run_prefill(
          fake_engine,
          [1, 2],
          %{valid_caches | ple: Map.put(valid_caches.ple, 99, {pc1, ph1})}
        )
      end

      # Invalid pos_gpu (non-scalar, wrong type, TemplateBackend, donatable?: true/nil) MUST raise up front.
      for bad_pos <- [
            Nx.tensor([0], type: :s64, backend: Nx.BinaryBackend),
            Nx.tensor(0, type: :s32, backend: Nx.BinaryBackend),
            Nx.template({}, :s64),
            Nx.tensor(0, type: :s64, backend: Nx.BinaryBackend) |> Nx.donatable(),
            %{Nx.tensor(0, type: :s64, backend: Nx.BinaryBackend) | donatable?: nil}
          ] do
        assert_raise ArgumentError, ~r/pos_gpu/, fn ->
          Qwen4.run_decode_step(
            fake_engine,
            Nx.tensor(1, type: :s64, backend: Nx.BinaryBackend),
            bad_pos,
            0,
            valid_caches
          )
        end
      end

      # Wrong-device GPU pos_gpu MUST raise specifically with the device-id mismatch message
      # (using a real live GPU handle when GPU is available; never deallocate synthetic make_ref() on CPU hosts).
      {wrong_dev_ref, wrong_dev_gpu_alloc?} =
        case GPU.from_binary(<<0::little-signed-64>>) do
          {:ok, ref} -> {ref, true}
          _ -> {make_ref(), false}
        end

      try do
        wrong_dev_pos = %{
          Nx.tensor(0, type: :s64, backend: Nx.BinaryBackend)
          | data: %DarkFlameMaster.Backend{device: :gpu, device_id: 1, ref: wrong_dev_ref}
        }

        assert_raise ArgumentError, ~r/pos_gpu is on GPU device 1, expected GPU device 0/, fn ->
          Qwen4.run_decode_step(
            fake_engine,
            Nx.tensor(1, type: :s64, backend: Nx.BinaryBackend),
            wrong_dev_pos,
            0,
            valid_caches
          )
        end
      after
        if wrong_dev_gpu_alloc?, do: _ = GPU.deallocate(wrong_dev_ref)
      end

      # pos_gpu value != pos_int MUST raise ArgumentError up front on run_decode_step/5
      assert_raise ArgumentError, ~r/pos_gpu value mismatch: expected 0, got 3/, fn ->
        Qwen4.run_decode_step(
          fake_engine,
          Nx.tensor(1, type: :s64, backend: Nx.BinaryBackend),
          Nx.tensor(3, type: :s64, backend: Nx.BinaryBackend),
          0,
          valid_caches
        )
      end

      # Out-of-bounds PLE history token ID in caches.ple MUST raise ArgumentError up front
      {pc_ok, _ph_ok} = valid_caches.ple[1]

      for bad_hist <- [[-1, 0], [0, 128]] do
        bad_ple_caches = %{
          valid_caches
          | ple: %{1 => {pc_ok, Nx.tensor([bad_hist], type: :s64, backend: Nx.BinaryBackend)}}
        }

        assert_raise ArgumentError, ~r/caches\.ple layer 1 hist token id/, fn ->
          Qwen4.run_decode_step(
            fake_engine,
            Nx.tensor(1, type: :s64, backend: Nx.BinaryBackend),
            Nx.tensor(0, type: :s64, backend: Nx.BinaryBackend),
            0,
            bad_ple_caches
          )
        end
      end

      # Out-of-bounds or malformed token_gpu in run_decode_step MUST raise ArgumentError
      for bad_tok <- [
            Nx.tensor(-1, type: :s64, backend: Nx.BinaryBackend),
            Nx.tensor(fake_engine.model.config.vocab_size, type: :s64, backend: Nx.BinaryBackend),
            Nx.tensor([1, 2], type: :s64, backend: Nx.BinaryBackend),
            Nx.tensor(1, type: :s32, backend: Nx.BinaryBackend),
            Nx.template({}, :s64)
          ] do
        assert_raise ArgumentError, ~r/decode token id|token_gpu/, fn ->
          Qwen4.run_decode_step(
            fake_engine,
            bad_tok,
            Nx.tensor(0, type: :s64, backend: Nx.BinaryBackend),
            0,
            valid_caches
          )
        end
      end

      # validate_fused_qw_metas! MUST reject per-projection .weight/.scales/.biases row or dtype
      # mismatches AND expected per-projection axis-0 row mismatches (e.g. swapped 8191 + 4097).
      q_cfg = %{
        bits: 4,
        group_size: 64,
        quant_mode: :affine,
        linear_num_key_heads: 16,
        linear_key_head_dim: 128,
        linear_num_value_heads: 32,
        linear_value_head_dim: 128,
        num_attention_heads: 16,
        num_key_value_heads: 2,
        head_dim: 256,
        indexer_n_heads: 4,
        indexer_kv_heads: 1,
        indexer_head_dim: 128
      }

      # Swapped QKV (8191 instead of 8192) + Z (4097 instead of 4096) sums to the same total
      # 12288 rows, yet MUST fail per-projection axis-0 row check!
      swapped_qkv_z = %{
        "m.in_proj_qkv.weight" => %{shape: {8191, 8}, nx_type: {:u, 32}},
        "m.in_proj_qkv.scales" => %{shape: {8191, 1}, nx_type: {:bf, 16}},
        "m.in_proj_qkv.biases" => %{shape: {8191, 1}, nx_type: {:bf, 16}},
        "m.in_proj_z.weight" => %{shape: {4097, 8}, nx_type: {:u, 32}},
        "m.in_proj_z.scales" => %{shape: {4097, 1}, nx_type: {:bf, 16}},
        "m.in_proj_z.biases" => %{shape: {4097, 1}, nx_type: {:bf, 16}}
      }

      assert_raise ArgumentError, ~r/axis-0 row mismatch: got 8191, expected 8192/, fn ->
        Qwen4.validate_fused_qw_metas!(swapped_qkv_z, ["m.in_proj_qkv", "m.in_proj_z"], q_cfg)
      end

      # Explicit expected_rows also catches swapped rows on arbitrary prefixes
      assert_raise ArgumentError, ~r/axis-0 row mismatch: got 8191, expected 8192/, fn ->
        Qwen4.validate_fused_qw_metas!(
          swapped_qkv_z,
          ["m.in_proj_qkv", "m.in_proj_z"],
          q_cfg,
          [8192, 4096]
        )
      end

      # fetch_fallback_count!/1 MUST raise when :fallback_count is missing or non-integer
      assert_raise RuntimeError, ~r/missing valid integer :fallback_count/, fn ->
        Qwen4Bench.fetch_fallback_count!(%{enabled: true})
      end

      assert Qwen4Bench.fetch_fallback_count!(%{fallback_count: 3}) == 3

      # read_config!/1 MUST reject invalid vocab_size, num_experts, and ngram_size != 3 with PLE
      cfg_dir =
        Path.join(System.tmp_dir!(), "qwen4_cfg_val_#{System.unique_integer([:positive])}")

      File.mkdir_p!(cfg_dir)
      on_exit(fn -> File.rm_rf!(cfg_dir) end)

      base_cfg = %{
        "model_type" => "qwen4_moe",
        "quantization" => %{"bits" => 4, "group_size" => 64, "mode" => "affine"},
        "text_config" => %{
          "hidden_size" => 64,
          "num_hidden_layers" => 4,
          "layer_types" => [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention"
          ],
          "hc_count" => 4,
          "hc_lowrank" => 16,
          "vocab_size" => 128,
          "eos_token_id" => 1,
          "output_gate_type" => "sigmoid",
          "linear_num_key_heads" => 2,
          "linear_num_value_heads" => 4,
          "linear_key_head_dim" => 16,
          "linear_value_head_dim" => 16,
          "linear_conv_kernel_dim" => 4,
          "num_attention_heads" => 4,
          "num_key_value_heads" => 2,
          "head_dim" => 16,
          "partial_rotary_factor" => 0.25,
          "rope_parameters" => %{"rope_theta" => 10_000.0},
          "indexer_n_heads" => 2,
          "indexer_kv_heads" => 1,
          "indexer_head_dim" => 16,
          "indexer_budget" => 32,
          "indexer_compress_ratio" => 4,
          "num_experts" => 4,
          "num_experts_per_tok" => 2,
          "moe_intermediate_size" => 32,
          "shared_expert_intermediate_size" => 32,
          "ple_layer_ids" => [2],
          "ple_embed_dim" => 256,
          "ple_conv_kernel_size" => 4,
          "ngram_size" => 3,
          "heads_per_ngram" => 2,
          "ngram_vocab_size_base" => 17
        }
      }

      # Valid baseline config parses cleanly
      File.write!(
        Path.join(cfg_dir, "config.json"),
        base_cfg |> :json.encode() |> IO.iodata_to_binary()
      )

      parsed_base = Qwen4.read_config!(cfg_dir)
      assert parsed_base.ple_head_dim == 64

      for {path, bad_val, pat} <- [
            {["text_config", "vocab_size"], 0, ~r/invalid vocab_size/},
            {["text_config", "num_experts"], 0, ~r/invalid num_experts/},
            {["text_config", "num_experts_per_tok"], 5, ~r/invalid num_experts_per_tok/},
            {["text_config", "ngram_size"], 4, ~r/unsupported ngram_size/},
            {["text_config", "heads_per_ngram"], -1, ~r/invalid heads_per_ngram/},
            {["text_config", "heads_per_ngram"], 0, ~r/invalid heads_per_ngram/},
            {["text_config", "heads_per_ngram"], 17, ~r/invalid heads_per_ngram/},
            {["text_config", "heads_per_ngram"], 9, ~r/invalid ngram_heads/},
            {["text_config", "layer_types"], ["linear_attention"], ~r/invalid layer_types/},
            {["text_config", "indexer_compress_ratio"], 0, ~r/invalid indexer_compress_ratio/},
            {["text_config", "indexer_budget"], 30, ~r/invalid indexer_budget/},
            {["text_config", "ple_embed_dim"], 250, ~r/invalid ple_embed_dim/},
            {["text_config", "ple_layer_ids"], [0], ~r/invalid ple_layer_ids/},
            {["text_config", "ple_layer_ids"], [2, 2], ~r/invalid ple_layer_ids/},
            {["text_config", "ple_layer_ids"], [5], ~r/invalid ple_layer_ids/},
            {["text_config", "eos_token_id"], -1, ~r/invalid eos_token_id/},
            {["text_config", "eos_token_id"], 128, ~r/invalid eos_token_id/},
            {["text_config", "head_dim"], 0, ~r/invalid head_dim/},
            {["text_config", "hc_count"], 0, ~r/invalid hc_count/},
            {["text_config", "linear_conv_kernel_dim"], 1, ~r/invalid linear_conv_kernel_dim/},
            {["text_config", "ple_conv_kernel_size"], 1, ~r/invalid ple_conv_kernel_size/},
            {["quantization", "group_size"], 0, ~r/unsupported quantization group_size/},
            {["quantization", "group_size"], 32, ~r/unsupported quantization group_size/},
            {["quantization", "bits"], 3, ~r/unsupported quantization bits/},
            {["quantization", "bits"], 8, ~r/unsupported quantization bits/}
          ] do
        bad_cfg = put_in(base_cfg, path, bad_val)

        File.write!(
          Path.join(cfg_dir, "config.json"),
          bad_cfg |> :json.encode() |> IO.iodata_to_binary()
        )

        assert_raise ArgumentError, pat, fn -> Qwen4.read_config!(cfg_dir) end
      end

      # full_attention_interval <= 0 when layer_types is omitted MUST raise ArgumentError
      bad_interval_cfg =
        base_cfg
        |> update_in(["text_config"], &Map.delete(&1, "layer_types"))
        |> put_in(["text_config", "full_attention_interval"], 0)

      File.write!(
        Path.join(cfg_dir, "config.json"),
        bad_interval_cfg |> :json.encode() |> IO.iodata_to_binary()
      )

      assert_raise ArgumentError, ~r/invalid full_attention_interval/, fn ->
        Qwen4.read_config!(cfg_dir)
      end

      # init_caches rejects out-of-range eos_token_id when PLE layers are present
      assert_raise ArgumentError, ~r/eos_token_id/, fn ->
        Qwen4.init_caches(%{parsed_base | eos_token_id: 999}, 16, backend: Nx.BinaryBackend)
      end

      # validate_fused_qw_metas! rejects wrong input width K and non-rank-2 weights
      bad_k_entries = %{
        "a.weight" => %{shape: {10, 16}, nx_type: {:u, 32}},
        "a.scales" => %{shape: {10, 2}, nx_type: {:bf, 16}},
        "a.biases" => %{shape: {10, 2}, nx_type: {:bf, 16}}
      }

      assert_raise ArgumentError, ~r/input width K mismatch/, fn ->
        Qwen4.validate_fused_qw_metas!(bad_k_entries, ["a"], q_cfg, [10], 64)
      end

      rank3_entries = %{
        "a.weight" => %{shape: {1, 10, 8}, nx_type: {:u, 32}},
        "a.scales" => %{shape: {1, 10, 1}, nx_type: {:bf, 16}},
        "a.biases" => %{shape: {1, 10, 1}, nx_type: {:bf, 16}}
      }

      assert_raise ArgumentError, ~r/must be rank-2/, fn ->
        Qwen4.validate_fused_qw_metas!(rank3_entries, ["a"], q_cfg, [10], 64)
      end

      swapped_rows_entries = %{
        "a.weight" => %{shape: {10, 8}, nx_type: {:u, 32}},
        "a.scales" => %{shape: {12, 1}, nx_type: {:bf, 16}},
        "a.biases" => %{shape: {12, 1}, nx_type: {:bf, 16}},
        "b.weight" => %{shape: {12, 8}, nx_type: {:u, 32}},
        "b.scales" => %{shape: {10, 1}, nx_type: {:bf, 16}},
        "b.biases" => %{shape: {10, 1}, nx_type: {:bf, 16}}
      }

      assert_raise ArgumentError, ~r/shape mismatch between \.weight.*and \.scales/, fn ->
        Qwen4.validate_fused_qw_metas!(swapped_rows_entries, ["a", "b"], q_cfg)
      end

      bad_bias_dtype_entries = %{
        "a.weight" => %{shape: {10, 8}, nx_type: {:u, 32}},
        "a.scales" => %{shape: {10, 1}, nx_type: {:bf, 16}},
        "a.biases" => %{shape: {10, 1}, nx_type: {:f, 16}}
      }

      assert_raise ArgumentError, ~r/mismatch between \.biases.*and \.scales/, fn ->
        Qwen4.validate_fused_qw_metas!(bad_bias_dtype_entries, ["a"], q_cfg)
      end

      valid_fused_entries = %{
        "a.weight" => %{shape: {10, 8}, nx_type: {:u, 32}},
        "a.scales" => %{shape: {10, 1}, nx_type: {:bf, 16}},
        "a.biases" => %{shape: {10, 1}, nx_type: {:bf, 16}},
        "b.weight" => %{shape: {12, 8}, nx_type: {:u, 32}},
        "b.scales" => %{shape: {12, 1}, nx_type: {:bf, 16}},
        "b.biases" => %{shape: {12, 1}, nx_type: {:bf, 16}}
      }

      assert :ok == Qwen4.validate_fused_qw_metas!(valid_fused_entries, ["a", "b"], q_cfg)

      # Safetensors :other backend paths MUST reject dtype/rank mismatches identically to GPU paths
      # and reject conflicting :device_id overrides against backend device_id.
      tmp_st_dir =
        Path.join(
          System.tmp_dir!(),
          "dfm_st_val_#{System.unique_integer([:positive, :monotonic])}"
        )

      File.mkdir_p!(tmp_st_dir)
      tmp_st = Path.join(tmp_st_dir, "model.safetensors")

      try do
        u32_bin =
          Nx.tensor([[[16_777_217, 2]]], type: :u32, backend: Nx.BinaryBackend) |> Nx.to_binary()

        f32_bin =
          Nx.tensor([[[1.0, 2.0]]], type: :f32, backend: Nx.BinaryBackend) |> Nx.to_binary()

        mat2d_bin =
          Nx.tensor([[1.0, 2.0]], type: :f32, backend: Nx.BinaryBackend) |> Nx.to_binary()

        header_json =
          %{
            "a_u32" => %{
              "dtype" => "U32",
              "shape" => [1, 1, 2],
              "data_offsets" => [0, byte_size(u32_bin)]
            },
            "b_f32" => %{
              "dtype" => "F32",
              "shape" => [1, 1, 2],
              "data_offsets" => [byte_size(u32_bin), byte_size(u32_bin) + byte_size(f32_bin)]
            },
            "c_2d" => %{
              "dtype" => "F32",
              "shape" => [1, 2],
              "data_offsets" => [
                byte_size(u32_bin) + byte_size(f32_bin),
                byte_size(u32_bin) + byte_size(f32_bin) + byte_size(mat2d_bin)
              ]
            }
          }
          |> :json.encode()
          |> IO.iodata_to_binary()

        File.write!(
          tmp_st,
          <<byte_size(header_json)::little-unsigned-64>> <>
            header_json <> u32_bin <> f32_bin <> mat2d_bin
        )

        store = Safetensors.open!(tmp_st_dir)

        assert_raise ArgumentError, ~r/mismatched 3D axis-1 concat/, fn ->
          Safetensors.load_3d_axis1_concat!(store, "a_u32", "b_f32", Nx.BinaryBackend)
        end

        assert_raise ArgumentError, ~r/expected rank-3 tensor/, fn ->
          Safetensors.load_3d_axis1_concat!(store, "c_2d", "b_f32", Nx.BinaryBackend)
        end

        assert_raise ArgumentError, ~r/mismatched axis-0 concat/, fn ->
          Safetensors.load_paired_tables!(store, [{"a_u32", "b_f32"}], Nx.BinaryBackend)
        end

        assert_raise ArgumentError, ~r/conflicting :device_id/, fn ->
          Safetensors.load_3d_axis1_concat!(
            store,
            "b_f32",
            "b_f32",
            {DarkFlameMaster.Backend, device: :gpu, device_id: 0},
            device_id: 1
          )
        end

        assert_raise ArgumentError, ~r/conflicting :device_id/, fn ->
          Safetensors.load_paired_tables!(
            store,
            [{"b_f32", "b_f32"}],
            {DarkFlameMaster.Backend, device: :gpu, device_id: 0},
            device_id: 1
          )
        end
      after
        File.rm_rf(tmp_st_dir)
      end
    end

    @tag :gpu
    test "load_ple_gpu! rejects mutated PLE shards and tiny synthetic engine passes verify_zero_alloc_layers!" do
      if metal4_enabled?() do
        backend = {DarkFlameMaster.Backend, device: :gpu}

        bf16_zeros = fn shape ->
          :binary.copy(<<0, 0>>, Tuple.product(shape))
          |> Nx.from_binary(:bf16)
          |> Nx.reshape(shape)
          |> Nx.backend_transfer(backend)
        end

        bf16_ones = fn shape ->
          Nx.broadcast(Nx.tensor(1.0, type: :bf16, backend: Nx.BinaryBackend), shape)
          |> Nx.backend_transfer(backend)
        end

        mk_qw = fn out_shape ->
          case out_shape do
            {n, k} ->
              w =
                :binary.copy(<<0, 0, 0, 0>>, n * div(k, 8))
                |> Nx.from_binary(:u32)
                |> Nx.reshape({n, div(k, 8)})
                |> Nx.backend_transfer(backend)

              s = bf16_ones.({n, div(k, 64)})
              b = bf16_zeros.({n, div(k, 64)})
              Quantization.new(w, s, b, bits: 4, group_size: 64, mode: :affine)

            {e, n, k} ->
              w =
                :binary.copy(<<0, 0, 0, 0>>, e * n * div(k, 8))
                |> Nx.from_binary(:u32)
                |> Nx.reshape({e, n, div(k, 8)})
                |> Nx.backend_transfer(backend)

              s = bf16_ones.({e, n, div(k, 64)})
              b = bf16_zeros.({e, n, div(k, 64)})
              Quantization.new(w, s, b, bits: 4, group_size: 64, mode: :affine)
          end
        end

        # 1) Verify load_ple_gpu! enforces shard stat verification against disk replacement
        dir =
          Path.join(
            System.tmp_dir!(),
            "dfm_ple_stat_test_#{System.unique_integer([:positive, :monotonic])}"
          )

        File.mkdir_p!(dir)
        on_exit(fn -> File.rm_rf!(dir) end)

        ple_cfg = %{
          vocab_size: 128,
          ngram_size: 3,
          heads_per_ngram: 1,
          ngram_heads: 2,
          ngram_vocab_size_base: 10,
          seed: 1234,
          ple_head_dim: 64,
          group_size: 64,
          quant_mode: :affine
        }

        ple_rows = Qwen4.ngram_head_vocab_sizes(ple_cfg, 0)

        ple_tensors =
          ple_rows
          |> Enum.with_index()
          |> Enum.flat_map(fn {rows, h} ->
            base = "model.layers.1.ple.ple_embedding.ngram_embedding.#{h}"

            [
              {base <> ".weight", "U32", {rows, 8}, :binary.copy(<<0, 0, 0, 0>>, rows * 8)},
              {base <> ".scales", "BF16", {rows, 1}, :binary.copy(<<0, 0>>, rows)},
              {base <> ".biases", "BF16", {rows, 1}, :binary.copy(<<0, 0>>, rows)}
            ]
          end)

        write_st = fn path, items ->
          {entries, payload_rev, _off} =
            Enum.reduce(items, {%{}, [], 0}, fn {name, dtype, shape, bin}, {acc_h, acc_p, off} ->
              next_off = off + byte_size(bin)

              meta = %{
                "dtype" => dtype,
                "shape" => Tuple.to_list(shape),
                "data_offsets" => [off, next_off]
              }

              {Map.put(acc_h, name, meta), [bin | acc_p], next_off}
            end)

          hdr = entries |> :json.encode() |> IO.iodata_to_binary()
          payload = payload_rev |> Enum.reverse() |> IO.iodata_to_binary()
          File.write!(path, <<byte_size(hdr)::little-unsigned-64, hdr::binary, payload::binary>>)
        end

        ple_shard = Path.join(dir, "model.safetensors")
        write_st.(ple_shard, ple_tensors)
        ple_store = Safetensors.open!(dir)

        ple_repl = Path.join(dir, "repl.safetensors")
        write_st.(ple_repl, ple_tensors)
        File.rename!(ple_repl, ple_shard)

        assert_raise RuntimeError, ~r/changed on disk since header parse/, fn ->
          Qwen4.load_ple_gpu!(ple_store, 1, 0, ple_cfg, [], 1)
        end

        # 2) Tiny synthetic GPU Qwen4 models (< 2 MB VRAM) verify audit_plans!,
        #    compile_engine (block_layers: 4 & 1), and Qwen4Bench.verify_zero_alloc_layers!
        #    across ple_layer_ids: [], [2], and [6] (8 layers)
        mk_tiny_model = fn num_layers, ple_layer_ids ->
          layer_types =
            for i <- 0..(num_layers - 1) do
              if rem(i + 1, 4) == 0, do: :full_attention, else: :linear_attention
            end

          ple_layers =
            ple_layer_ids
            |> Enum.with_index()
            |> Map.new(fn {one_based, pi} -> {one_based - 1, pi} end)

          cfg = %{
            model_type: "qwen4_moe",
            hidden_size: 64,
            num_hidden_layers: num_layers,
            layer_types: layer_types,
            hc_count: 2,
            hc_lowrank: 64,
            hc_dim: 128,
            rms_norm_eps: 1.0e-6,
            vocab_size: 128,
            tie_word_embeddings: false,
            eos_token_id: 0,
            stop_token_ids: [0],
            output_gate_type: :sigmoid,
            linear_num_key_heads: 1,
            linear_num_value_heads: 2,
            linear_key_head_dim: 64,
            linear_value_head_dim: 64,
            linear_conv_kernel_dim: 4,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 64,
            partial_rotary_factor: 0.5,
            rotary_dim: 32,
            rope_theta: 1.0e7,
            indexer_n_heads: 1,
            indexer_kv_heads: 1,
            indexer_head_dim: 64,
            indexer_budget: 32,
            indexer_compress_ratio: 4,
            indexer_block_topk: 8,
            num_experts: 4,
            num_experts_per_tok: 2,
            moe_intermediate_size: 64,
            shared_expert_intermediate_size: 64,
            ple_layer_ids: ple_layer_ids,
            ple_layers: ple_layers,
            ple_embed_dim: 128,
            ple_head_dim: 64,
            ple_conv_kernel_size: 4,
            ple_short_conv_state_len: 9,
            ngram_size: 3,
            heads_per_ngram: 1,
            ngram_heads: 2,
            ngram_vocab_size_base: 10,
            seed: 1234,
            bits: 4,
            group_size: 64,
            quant_mode: :affine
          }

          mk_hc = fn ->
            {bf16_ones.({128}), mk_qw.({66, 128}), mk_qw.({128, 64})}
          end

          mk_moe = fn ->
            {
              bf16_zeros.({4, 64}),
              mk_qw.({4, 64, 64}),
              mk_qw.({4, 64, 64}),
              mk_qw.({4, 64, 64}),
              mk_qw.({128, 64}),
              mk_qw.({64, 64}),
              mk_qw.({1, 64})
            }
          end

          layers =
            Enum.map(layer_types, fn
              :linear_attention ->
                gdn_w = {
                  mk_qw.({388, 64}),
                  bf16_zeros.({256, 4, 1}),
                  Nx.broadcast(Nx.tensor(0.0, type: :f32, backend: Nx.BinaryBackend), {2})
                  |> Nx.backend_transfer(backend),
                  bf16_zeros.({2}),
                  bf16_ones.({64}),
                  mk_qw.({64, 128})
                }

                {mk_hc.(), gdn_w, mk_hc.(), mk_moe.()}

              :full_attention ->
                qsa_w = {
                  mk_qw.({512, 64}),
                  bf16_ones.({64}),
                  bf16_ones.({64}),
                  bf16_ones.({64}),
                  bf16_ones.({64}),
                  mk_qw.({64, 128})
                }

                {mk_hc.(), qsa_w, mk_hc.(), mk_moe.()}
            end)

          ple_map =
            Map.new(ple_layers, fn {layer_idx, ple_idx} ->
              rows = Qwen4.ngram_head_vocab_sizes(cfg, ple_idx)
              mults = Qwen4.ngram_multipliers(cfg, ple_idx)

              layout =
                Quantization.arena_layout(rows, 64,
                  type: :bf16,
                  group_size: 64,
                  mode: :affine
                )

              arena =
                :binary.copy(<<0>>, layout.total_bytes)
                |> Nx.from_binary(:u8)
                |> Nx.reshape({layout.total_bytes})
                |> Nx.backend_transfer(backend)

              weights = {
                {arena},
                mk_qw.({192, 128}),
                bf16_ones.({128}),
                bf16_ones.({128}),
                bf16_ones.({128}),
                bf16_zeros.({128, 4, 1})
              }

              {layer_idx,
               %{ple_idx: ple_idx, table_rows: rows, multipliers: mults, weights: weights}}
            end)

          %{
            config: cfg,
            embed: mk_qw.({128, 64}),
            layers: layers,
            ple: ple_map,
            final_hc: {bf16_ones.({128}), mk_qw.({64, 128}), mk_qw.({128, 64})},
            lm_head: mk_qw.({128, 64}),
            load_ms: 0.0,
            weight_bytes: 0,
            ple_bytes: 0,
            decode_weight_bytes: 0
          }
        end

        for {n_layers, ple_ids, bl} <- [
              {4, [], 4},
              {4, [2], 4},
              {4, [2], 1},
              {8, [6], 4}
            ] do
          tiny = mk_tiny_model.(n_layers, ple_ids)
          audit = Qwen4.audit_plans!(tiny, 32)
          assert audit.deltanet.cmds > 0
          assert audit.qsa.cmds > 0
          assert audit.ple == nil == (ple_ids == [])

          eng = Qwen4.compile_engine(tiny, 32, block_layers: bl, compile_sparse: false)
          m4_b = Metal4Plan.bridge_info()
          fb_b = Qwen4Bench.fetch_fallback_count!(m4_b)
          assert :ok == Qwen4Bench.verify_zero_alloc_layers!(eng)
          m4_a = Metal4Plan.bridge_info()
          assert m4_a.dispatch_count > m4_b.dispatch_count
          assert Qwen4Bench.fetch_fallback_count!(m4_a) == fb_b

          if n_layers == 4 and ple_ids == [2] and bl == 4 do
            c0 = Qwen4.init_caches(tiny.config, 32, backend: backend)
            assert c0.pos == 0
            {_tok, c1, eng} = Qwen4.run_prefill(eng, [1, 2, 3], c0)
            assert c1.pos == 3

            # Reusing populated cache c1 (pos=3) at pos=0 must raise ArgumentError
            assert_raise ArgumentError, ~r/caches position mismatch/, fn ->
              Qwen4.run_prefill(eng, [4, 5], c1, pos_offset: 0)
            end

            assert_raise ArgumentError, ~r/caches position mismatch/, fn ->
              Qwen4.generate(eng, [4, 5], 2, caches: c1)
            end

            # Continuing from matching pos_offset=3 succeeds and advances pos to 5
            {_tok2, c2, _eng} = Qwen4.run_prefill(eng, [4, 5], c1, pos_offset: 3)
            assert c2.pos == 5
          end
        end

        # block_layers: 4 with leading :per_layer chunk (ple_layer_ids: [1] -> layer 0) and
        # compile_sparse: false must reject pos >= indexer_budget BEFORE donating earlier caches.
        tiny_ple0 = mk_tiny_model.(4, [1])
        eng_ple0 = Qwen4.compile_engine(tiny_ple0, 32, block_layers: 4, compile_sparse: false)
        assert [{:per_layer, _}] = eng_ple0.block4_schedule
        c_init = Qwen4.init_caches(tiny_ple0.config, 32, backend: backend)
        {_tok, c_pre, eng_ple0} = Qwen4.run_prefill(eng_ple0, [1, 2, 3], c_init)

        {ple_c_before, ple_h_before} = c_pre.ple[0]
        {:linear, l0_cs_before, l0_rs_before} = Enum.at(c_pre.layers, 0)
        # Copy snapshot binaries so zero-copy Metal resource binaries do not pin bk->refcount == 3
        # and artificially block in-place donation if earlier layers erroneously executed.
        snapshot_bin = fn t -> :binary.copy(Nx.to_binary(t)) end
        ple_c_bin = snapshot_bin.(ple_c_before)
        ple_h_bin = snapshot_bin.(ple_h_before)
        l0_cs_bin = snapshot_bin.(l0_cs_before)
        l0_rs_bin = snapshot_bin.(l0_rs_before)
        :erlang.garbage_collect()

        c_at_sparse = %{c_pre | pos: tiny_ple0.config.indexer_budget}
        tok_gpu = Nx.tensor(1, type: :s64) |> Nx.backend_transfer(backend)
        pos_gpu = Nx.tensor(c_at_sparse.pos, type: :s64) |> Nx.backend_transfer(backend)
        ids_gpu = Nx.reshape(tok_gpu, {1, 1})
        h0 = eng_ple0.embed_dec_fn.(ids_gpu, eng_ple0.model.embed)

        assert_raise ArgumentError, ~r/compile_sparse: false/, fn ->
          Qwen4.run_decode_layers(eng_ple0, h0, ids_gpu, pos_gpu, true, c_at_sparse)
        end

        # Earlier PLE and DeltaNet caches must remain readable and bitwise identical (undonated).
        assert snapshot_bin.(ple_c_before) == ple_c_bin
        assert snapshot_bin.(ple_h_before) == ple_h_bin
        assert snapshot_bin.(l0_cs_before) == l0_cs_bin
        assert snapshot_bin.(l0_rs_before) == l0_rs_bin

        # Qwen4.generate/4 with compile_sparse: false, max_seq > indexer_budget, and caller caches:
        # must reject BEFORE run_prefill mutates or donates caller caches for both:
        #   (1) :oneshot with prompt_len + decode_steps > indexer_budget
        #   (2) :split_last with prompt_len > indexer_budget (gen_tokens: 1)
        snapshot_caches = fn caches ->
          layer_snaps =
            Enum.map(caches.layers, fn
              {:linear, cs, rs} ->
                {:linear, snapshot_bin.(cs), snapshot_bin.(rs)}

              {:attn, kc, vc, rk, bk} ->
                {:attn, snapshot_bin.(kc), snapshot_bin.(vc), snapshot_bin.(rk),
                 snapshot_bin.(bk)}
            end)

          ple_snaps =
            Map.new(caches.ple, fn {idx, {pc, ph}} ->
              {idx, {snapshot_bin.(pc), snapshot_bin.(ph)}}
            end)

          {caches.pos, layer_snaps, ple_snaps}
        end

        budget = tiny_ple0.config.indexer_budget
        max_seq_big = budget + 16
        prompt_oneshot = List.duplicate(1, budget - 2)
        prompt_split_last = List.duplicate(1, budget + 1)

        for bl <- [4, 1] do
          eng_big =
            Qwen4.compile_engine(tiny_ple0, max_seq_big,
              block_layers: bl,
              compile_sparse: false
            )

          c_gen = Qwen4.init_caches(tiny_ple0.config, max_seq_big, backend: backend)
          before_snap = snapshot_caches.(c_gen)
          :erlang.garbage_collect()

          assert_raise ArgumentError, ~r/compile_sparse: false/, fn ->
            Qwen4.generate(eng_big, prompt_oneshot, 4,
              caches: c_gen,
              prefill_mode: :oneshot
            )
          end

          assert snapshot_caches.(c_gen) == before_snap
          :erlang.garbage_collect()

          assert_raise ArgumentError, ~r/compile_sparse: false/, fn ->
            Qwen4.generate(eng_big, prompt_split_last, 1,
              caches: c_gen,
              prefill_mode: :split_last
            )
          end

          assert snapshot_caches.(c_gen) == before_snap
          :erlang.garbage_collect()

          # Invalid :sync_mode must raise ArgumentError BEFORE prefill mutates or donates caches.
          assert_raise ArgumentError, ~r/invalid :sync_mode/, fn ->
            Qwen4.generate(eng_big, [1, 2, 3], 3,
              caches: c_gen,
              sync_mode: :invalid_mode
            )
          end

          assert snapshot_caches.(c_gen) == before_snap
          :erlang.garbage_collect()

          # Duplicate GPU buffer handles across cache fields or layers MUST be rejected up front.
          [gl0, gl1, gl2, {:attn, gkc, gvc, grk, gbk}] = c_gen.layers
          {:linear, gcs0, _grs0} = gl0
          {:linear, _gcs1, grs1} = gl1

          for dup_caches <- [
                %{c_gen | layers: [gl0, gl1, gl2, {:attn, gkc, gkc, grk, gbk}]},
                %{c_gen | layers: [gl0, gl1, gl2, {:attn, gkc, gvc, grk, grk}]},
                %{c_gen | layers: [gl0, {:linear, gcs0, grs1}, gl2, {:attn, gkc, gvc, grk, gbk}]}
              ] do
            assert_raise ArgumentError, ~r/duplicate GPU buffer handle/, fn ->
              Qwen4.run_prefill(eng_big, [1, 2], dup_caches)
            end
          end

          assert snapshot_caches.(c_gen) == before_snap

          # Real GPU engine MUST reject BinaryBackend / TemplateBackend / renamed / extra-PLE /
          # deallocated cache tensors and invalid pos_gpu (including donatable?: nil and freed GPU
          # buffers) UP FRONT before layer 0 executes or donates caches (especially block_layers: 1).
          host_cs0 = Nx.backend_copy(gcs0, Nx.BinaryBackend)
          dead_cs0 = Nx.backend_transfer(host_cs0, backend)
          :ok = Nx.backend_deallocate(dead_cs0)

          for {bad_backend_caches, expected_re} <- [
                {%{
                   c_gen
                   | layers: [
                       {:linear, host_cs0, elem(gl0, 2)},
                       gl1,
                       gl2,
                       {:attn, gkc, gvc, grk, gbk}
                     ]
                 }, ~r/must reside on GPU device 0/},
                {%{
                   c_gen
                   | layers: [
                       {:linear, Nx.to_template(gcs0), elem(gl0, 2)},
                       gl1,
                       gl2,
                       {:attn, gkc, gvc, grk, gbk}
                     ]
                 }, ~r/TemplateBackend/},
                {%{
                   c_gen
                   | layers: [
                       gl0,
                       gl1,
                       gl2,
                       {:attn, Nx.rename(gkc, [:b, :h, :t, :d]), gvc, grk, gbk}
                     ]
                 }, ~r/spec mismatch/},
                {%{c_gen | ple: Map.put(c_gen.ple, 99, c_gen.ple[0])}, ~r/unexpected layer keys/},
                {%{
                   c_gen
                   | layers:
                       [
                         gl0,
                         gl1,
                         gl2,
                         {:attn, gkc, gvc, grk, gbk}
                       ]
                       |> List.replace_at(1, {:linear, dead_cs0, elem(gl1, 2)})
                 }, ~r/deallocated GPU buffer/}
              ] do
            assert_raise ArgumentError, expected_re, fn ->
              Qwen4.run_prefill(eng_big, [1, 2], bad_backend_caches)
            end
          end

          tok_gpu =
            Nx.tensor(1, type: :s64, backend: Nx.BinaryBackend) |> Nx.backend_transfer(backend)

          dead_pos_gpu =
            Nx.tensor(0, type: :s64, backend: Nx.BinaryBackend) |> Nx.backend_transfer(backend)

          :ok = Nx.backend_deallocate(dead_pos_gpu)

          for {bad_pos_gpu, expected_re} <- [
                {Nx.tensor(0, type: :s64, backend: Nx.BinaryBackend),
                 ~r/pos_gpu must reside on GPU device 0/},
                {Nx.tensor([0], type: :s64, backend: Nx.BinaryBackend)
                 |> Nx.backend_transfer(backend), ~r/pos_gpu must be a scalar/},
                {Nx.tensor(0, type: :s32, backend: Nx.BinaryBackend)
                 |> Nx.backend_transfer(backend), ~r/pos_gpu must be a scalar/},
                {Nx.tensor(0, type: :s64, backend: Nx.BinaryBackend)
                 |> Nx.backend_transfer(backend)
                 |> Nx.donatable(), ~r/pos_gpu must have donatable\?: false/},
                {%{
                   (Nx.tensor(0, type: :s64, backend: Nx.BinaryBackend)
                    |> Nx.backend_transfer(backend))
                   | donatable?: nil
                 }, ~r/pos_gpu must have donatable\?: false/},
                {dead_pos_gpu, ~r/pos_gpu references a deallocated GPU buffer/},
                {Nx.template({}, :s64),
                 ~r/pos_gpu cannot be an unmaterialized Nx\.TemplateBackend/}
              ] do
            assert_raise ArgumentError, expected_re, fn ->
              Qwen4.run_decode_step(eng_big, tok_gpu, bad_pos_gpu, 0, c_gen)
            end
          end

          assert snapshot_caches.(c_gen) == before_snap
        end

        # verify_zero_alloc_layers! MUST advance pos from caches1.pos (crossing into sparse at pos 17
        # when indexer_budget == 17 and max_seq == 32; also staying in-bounds at max_seq == 17).
        # First verify pos=16 (dense) succeeds on compile_sparse: false, then verify
        # verify_zero_alloc_layers! rejects when advancing to pos=17 (sparse crossing).
        tiny_sparse_cross = mk_tiny_model.(4, [2])
        tiny_sparse_cross = put_in(tiny_sparse_cross.config.indexer_budget, 17)

        eng_cross =
          Qwen4.compile_engine(tiny_sparse_cross, 32, block_layers: 4, compile_sparse: true)

        assert :ok == Qwen4Bench.verify_zero_alloc_layers!(eng_cross)

        eng_cross_no_sparse =
          Qwen4.compile_engine(tiny_sparse_cross, 32, block_layers: 4, compile_sparse: false)

        c_pos16 = Qwen4.init_caches(tiny_sparse_cross.config, 32, backend: backend)

        tok16 =
          Nx.tensor(1, type: :s64, backend: Nx.BinaryBackend) |> Nx.backend_transfer(backend)

        pos16 =
          Nx.tensor(16, type: :s64, backend: Nx.BinaryBackend) |> Nx.backend_transfer(backend)

        {_tok_next, c_pos17} =
          Qwen4.run_decode_step(eng_cross_no_sparse, tok16, pos16, 16, %{c_pos16 | pos: 16})

        assert c_pos17.pos == 17

        assert_raise ArgumentError, ~r/compile_sparse: false/, fn ->
          Qwen4Bench.verify_zero_alloc_layers!(eng_cross_no_sparse)
        end

        eng_max17 = Qwen4.compile_engine(tiny_ple0, 17, block_layers: 4, compile_sparse: false)
        assert :ok == Qwen4Bench.verify_zero_alloc_layers!(eng_max17)
      end
    end
  end

  describe "Live 40-layer Qwen4 Metal 4 native parity smoke" do
    @tag :gpu
    test "Qwen4.load_model!/2, run_decode_step/5 guards, and Qwen4Bench.run_parity/5 end-to-end on synthetic checkpoint" do
      if metal4_enabled?() do
        {:ok, orig_mem} = GPU.memory_info()
        orig_limits = {orig_mem.memory_limit, orig_mem.cache_limit}

        tmp_root =
          Path.join(
            System.tmp_dir!(),
            "dfm_qwen4_synth_ckpt_#{System.unique_integer([:positive, :monotonic])}"
          )

        File.mkdir_p!(tmp_root)

        write_st = fn path, tensors ->
          {hdr_map, bins_rev, _off} =
            Enum.reduce(tensors, {%{}, [], 0}, fn {name, dtype_str, shape, bin},
                                                  {hm, b_acc, off} ->
              sz = byte_size(bin)

              entry = %{
                "dtype" => dtype_str,
                "shape" => Tuple.to_list(shape),
                "data_offsets" => [off, off + sz]
              }

              {Map.put(hm, name, entry), [bin | b_acc], off + sz}
            end)

          hdr_json = hdr_map |> :json.encode() |> IO.iodata_to_binary()
          payload = bins_rev |> Enum.reverse() |> IO.iodata_to_binary()

          File.write!(
            path,
            <<byte_size(hdr_json)::little-unsigned-64, hdr_json::binary, payload::binary>>
          )
        end

        bf16_bin = fn shape, val ->
          Nx.broadcast(Nx.tensor(val, type: :bf16, backend: Nx.BinaryBackend), shape)
          |> Nx.to_binary()
        end

        f32_bin = fn shape, val ->
          Nx.broadcast(Nx.tensor(val, type: :f32, backend: Nx.BinaryBackend), shape)
          |> Nx.to_binary()
        end

        u32_bin = fn shape, val ->
          Nx.broadcast(Nx.tensor(val, type: :u32, backend: Nx.BinaryBackend), shape)
          |> Nx.to_binary()
        end

        qw_entries = fn prefix, shape, w_val ->
          case shape do
            {n, k} ->
              [
                {prefix <> ".weight", "U32", {n, div(k, 8)}, u32_bin.({n, div(k, 8)}, w_val)},
                {prefix <> ".scales", "BF16", {n, div(k, 64)}, bf16_bin.({n, div(k, 64)}, 0.125)},
                {prefix <> ".biases", "BF16", {n, div(k, 64)}, bf16_bin.({n, div(k, 64)}, 0.0)}
              ]

            {e, n, k} ->
              [
                {prefix <> ".weight", "U32", {e, n, div(k, 8)},
                 u32_bin.({e, n, div(k, 8)}, w_val)},
                {prefix <> ".scales", "BF16", {e, n, div(k, 64)},
                 bf16_bin.({e, n, div(k, 64)}, 0.125)},
                {prefix <> ".biases", "BF16", {e, n, div(k, 64)},
                 bf16_bin.({e, n, div(k, 64)}, 0.0)}
              ]
          end
        end

        hc_entries = fn prefix ->
          [
            {prefix <> ".hc_norm.weight", "BF16", {128}, bf16_bin.({128}, 1.0)}
          ] ++
            qw_entries.(prefix <> ".input_mix_weight_down", {66, 128}, 0) ++
            qw_entries.(prefix <> ".input_mix_weight_up", {128, 64}, 0)
        end

        moe_entries = fn prefix ->
          [
            {prefix <> ".gate.weight", "BF16", {4, 64}, bf16_bin.({4, 64}, 0.1)}
          ] ++
            qw_entries.(prefix <> ".switch_mlp.gate_proj", {4, 64, 64}, 0) ++
            qw_entries.(prefix <> ".switch_mlp.up_proj", {4, 64, 64}, 0) ++
            qw_entries.(prefix <> ".switch_mlp.down_proj", {4, 64, 64}, 0) ++
            qw_entries.(prefix <> ".shared_expert.gate_proj", {64, 64}, 0) ++
            qw_entries.(prefix <> ".shared_expert.up_proj", {64, 64}, 0) ++
            qw_entries.(prefix <> ".shared_expert.down_proj", {64, 64}, 0) ++
            qw_entries.(prefix <> ".shared_expert_gate", {1, 64}, 0)
        end

        cfg_json = %{
          "model_type" => "qwen4_moe",
          "quantization" => %{"bits" => 4, "group_size" => 64, "mode" => "affine"},
          "text_config" => %{
            "hidden_size" => 64,
            "num_hidden_layers" => 4,
            "layer_types" => [
              "linear_attention",
              "linear_attention",
              "linear_attention",
              "full_attention"
            ],
            "hc_count" => 2,
            "hc_lowrank" => 64,
            "vocab_size" => 128,
            "eos_token_id" => 2,
            "output_gate_type" => "sigmoid",
            "linear_num_key_heads" => 1,
            "linear_num_value_heads" => 2,
            "linear_key_head_dim" => 64,
            "linear_value_head_dim" => 64,
            "linear_conv_kernel_dim" => 4,
            "num_attention_heads" => 2,
            "num_key_value_heads" => 1,
            "head_dim" => 64,
            "partial_rotary_factor" => 0.25,
            "rope_parameters" => %{"rope_theta" => 10_000.0},
            "indexer_n_heads" => 1,
            "indexer_kv_heads" => 1,
            "indexer_head_dim" => 64,
            "indexer_budget" => 16,
            "indexer_compress_ratio" => 4,
            "num_experts" => 4,
            "num_experts_per_tok" => 2,
            "moe_intermediate_size" => 64,
            "shared_expert_intermediate_size" => 64,
            "ple_layer_ids" => [2],
            "ple_embed_dim" => 256,
            "ple_conv_kernel_size" => 4,
            "ngram_size" => 3,
            "heads_per_ngram" => 2,
            "ngram_vocab_size_base" => 17
          }
        }

        build_ckpt_dir = fn name, overrides ->
          dir = Path.join(tmp_root, name)
          File.mkdir_p!(dir)

          File.write!(
            Path.join(dir, "config.json"),
            cfg_json |> :json.encode() |> IO.iodata_to_binary()
          )

          parsed_cfg = Qwen4.read_config!(dir)
          ple_rows = Qwen4.ngram_head_vocab_sizes(parsed_cfg, 0)

          base_tensors =
            qw_entries.("model.embed_tokens", {128, 64}, 0x11111111) ++
              qw_entries.("lm_head", {128, 64}, 0x11111111) ++
              hc_entries.("model.hyper_connection_mixer") ++
              Enum.flat_map(0..2, fn idx ->
                p = "model.layers.#{idx}"
                lp = "#{p}.linear_attn"

                hc_entries.("#{p}.attn_hyper_connection") ++
                  hc_entries.("#{p}.mlp_hyper_connection") ++
                  moe_entries.("#{p}.mlp") ++
                  qw_entries.("#{lp}.in_proj_qkv", {256, 64}, 0) ++
                  qw_entries.("#{lp}.in_proj_z", {128, 64}, 0) ++
                  qw_entries.("#{lp}.in_proj_a", {2, 64}, 0) ++
                  qw_entries.("#{lp}.in_proj_b", {2, 64}, 0) ++
                  [
                    {"#{lp}.conv1d.weight", "BF16", {256, 4, 1}, bf16_bin.({256, 4, 1}, 0.1)},
                    {"#{lp}.A_log", "F32", {2}, f32_bin.({2}, -1.0)},
                    {"#{lp}.dt_bias", "BF16", {2}, bf16_bin.({2}, 0.0)},
                    {"#{lp}.norm.weight", "BF16", {64}, bf16_bin.({64}, 1.0)}
                  ] ++
                  qw_entries.("#{lp}.out_proj", {64, 128}, 0)
              end) ++
              (fn ->
                 p = "model.layers.3"
                 ap = "#{p}.self_attn"

                 hc_entries.("#{p}.attn_hyper_connection") ++
                   hc_entries.("#{p}.mlp_hyper_connection") ++
                   moe_entries.("#{p}.mlp") ++
                   qw_entries.("#{ap}.q_proj", {256, 64}, 0) ++
                   qw_entries.("#{ap}.k_proj", {64, 64}, 0) ++
                   qw_entries.("#{ap}.v_proj", {64, 64}, 0) ++
                   qw_entries.("#{ap}.indexer.index_qk_proj", {128, 64}, 0) ++
                   [
                     {"#{ap}.q_norm.weight", "BF16", {64}, bf16_bin.({64}, 1.0)},
                     {"#{ap}.k_norm.weight", "BF16", {64}, bf16_bin.({64}, 1.0)},
                     {"#{ap}.indexer.q_layernorm.weight", "BF16", {64}, bf16_bin.({64}, 1.0)},
                     {"#{ap}.indexer.k_layernorm.weight", "BF16", {64}, bf16_bin.({64}, 1.0)}
                   ] ++
                   qw_entries.("#{ap}.o_proj", {64, 128}, 0)
               end).() ++
              (fn ->
                 pp = "model.layers.1.ple"

                 Enum.flat_map(Enum.with_index(ple_rows), fn {nrows, h} ->
                   qw_entries.("#{pp}.ple_embedding.ngram_embedding.#{h}", {nrows, 64}, 0)
                 end) ++
                   qw_entries.("#{pp}.key_proj", {128, 256}, 0) ++
                   qw_entries.("#{pp}.value_proj", {64, 256}, 0) ++
                   [
                     {"#{pp}.norm_key.weight", "BF16", {128}, bf16_bin.({128}, 1.0)},
                     {"#{pp}.norm_query.weight", "BF16", {128}, bf16_bin.({128}, 1.0)},
                     {"#{pp}.norm_conv.weight", "BF16", {128}, bf16_bin.({128}, 1.0)},
                     {"#{pp}.conv1d.weight", "BF16", {128, 4, 1}, bf16_bin.({128, 4, 1}, 0.1)}
                   ]
               end).()

          override_map = Map.new(overrides, fn {k, _, _, _} = entry -> {k, entry} end)

          final_tensors =
            Enum.map(base_tensors, fn {k, _, _, _} = entry ->
              Map.get(override_map, k, entry)
            end)

          write_st.(Path.join(dir, "model.safetensors"), final_tensors)
          dir
        end

        try do
          good_dir = build_ckpt_dir.("good", [])
          model = Qwen4.load_model!(good_dir, io_concurrency: 2)
          assert model.config.num_hidden_layers == 4
          assert model.embed.shape == {128, 64}
          audit = Qwen4.audit_plans!(model, 64)
          assert audit.deltanet.cmds > 0 and audit.qsa.cmds > 0 and audit.ple.cmds > 0

          eng = Qwen4.compile_engine(model, 64, block_layers: 4, compile_sparse: true)
          assert :ok == Qwen4Bench.verify_zero_alloc_layers!(eng)

          # Verify run_decode_step rejects pos_gpu != pos_int AND from_pointer borrowed cache BEFORE L0 donates
          backend = {Backend, device: :gpu}
          c_init = Qwen4.init_caches(model.config, 64, backend: backend)
          {_tok0, c_pre, eng} = Qwen4.run_prefill(eng, [1, 3, 5], c_init)
          tok_g = Nx.tensor(7, type: :s64) |> Nx.backend_transfer(backend)
          pos_bad_g = Nx.tensor(9, type: :s64) |> Nx.backend_transfer(backend)

          assert_raise ArgumentError, ~r/pos_gpu value mismatch: expected 3, got 9/, fn ->
            Qwen4.run_decode_step(eng, tok_g, pos_bad_g, 3, c_pre)
          end

          {:linear, l0_cs, l0_rs} = Enum.at(c_pre.layers, 0)
          {:attn, l3_kc, l3_vc, l3_rk, l3_bk} = Enum.at(c_pre.layers, 3)
          l0_cs_snap = :binary.copy(Nx.to_binary(l0_cs))
          l0_rs_snap = :binary.copy(Nx.to_binary(l0_rs))
          :erlang.garbage_collect()

          borrowed_l3_kc =
            Nx.from_pointer(
              backend,
              Nx.to_pointer(l3_kc),
              l3_kc.type,
              l3_kc.shape
            )

          bad_borrowed_caches = %{
            c_pre
            | layers:
                List.replace_at(c_pre.layers, 3, {:attn, borrowed_l3_kc, l3_vc, l3_rk, l3_bk})
          }

          pos_ok_g = Nx.tensor(3, type: :s64) |> Nx.backend_transfer(backend)

          assert_raise ArgumentError, ~r/non-owned external storage/, fn ->
            Qwen4.run_decode_step(eng, tok_g, pos_ok_g, 3, bad_borrowed_caches)
          end

          # Layer 0 cache buffers MUST remain live and byte-identical (zero partial donation!)
          assert :binary.copy(Nx.to_binary(l0_cs)) == l0_cs_snap
          assert :binary.copy(Nx.to_binary(l0_rs)) == l0_rs_snap

          # End-to-end Qwen4Bench.run_parity/5 with CLI string sync_mode ("streaming" and "both")!
          {probes, eng} = Qwen4.run_teacher_forced_probes(eng, [1, 3, 5])

          {res_os, eng} =
            Qwen4.generate(eng, [1, 3, 5], 32, sync_mode: :streaming, prefill_mode: :oneshot)

          {res_sl, eng} =
            Qwen4.generate(eng, [1, 3, 5], 32, sync_mode: :streaming, prefill_mode: :split_last)

          staged_w4_ok? = Map.get(Metal4Plan.bridge_info(), :staged_w4_ok, true)

          {sparse_ref_map, eng} =
            if staged_w4_ok? do
              {res_sp, eng_sp} =
                Qwen4.generate(eng, List.duplicate(5, 16), 12,
                  sync_mode: :streaming,
                  prefill_mode: :oneshot
                )

              {%{
                 "sparse_2048" => %{
                   "prompt_ids" => List.duplicate(5, 16),
                   "greedy_12_oneshot" => res_sp.token_ids
                 }
               }, eng_sp}
            else
              {%{}, eng}
            end

          probes_json =
            Map.new(probes, fn
              {"final_logits_top5", m} ->
                {"final_logits_top5", %{"ids" => m.ids, "vals" => m.vals, "margin" => m.margin}}

              {k, m} ->
                {k, %{"last_first16" => m.last_first16, "last_l2" => m.last_l2}}
            end)

          ref_json =
            Map.merge(
              %{
                "eng" => %{
                  "prompt_ids" => [1, 3, 5],
                  "probes" => probes_json,
                  "greedy_32_oneshot" => res_os.token_ids,
                  "greedy_32_genstep" => res_sl.token_ids
                },
                "code" => %{"prompt_ids" => [1, 3, 5], "greedy_32_oneshot" => res_os.token_ids},
                "pp128_anchor" => %{
                  "prompt_ids" => [1, 3, 5],
                  "greedy_32_oneshot" => res_os.token_ids,
                  "greedy_32_genstep" => res_sl.token_ids
                },
                "pp128_nonper" => %{
                  "prompt_ids" => [1, 3, 5],
                  "greedy_32_oneshot" => res_os.token_ids,
                  "greedy_32_genstep" => res_sl.token_ids
                },
                "pp512_nonper" => %{
                  "prompt_ids" => [1, 3, 5],
                  "greedy_32_oneshot" => res_os.token_ids
                }
              },
              sparse_ref_map
            )

          ref_path = Path.join(tmp_root, "synth_parity_ref.json")
          File.write!(ref_path, ref_json |> :json.encode() |> IO.iodata_to_binary())
          tiny_decoder = Map.new(0..127, fn i -> {i, "t#{i}"} end)

          eng = Qwen4Bench.run_parity(eng, tiny_decoder, ref_path, 32, "streaming")
          assert is_map(eng)
          eng = Qwen4Bench.run_parity(eng, tiny_decoder, ref_path, 32, "both")
          assert is_map(eng)

          # Malformed MoE expert shape {E, 1, K}, malformed shared_down_qw, wrong embed K,
          # AND mid-load GPU rollback check on layer 3 failure!
          bad_moe_dir =
            build_ckpt_dir.(
              "bad_moe",
              qw_entries.("model.layers.3.mlp.switch_mlp.gate_proj", {4, 1, 64}, 0)
            )

          :ok = GPU.sync()
          :ok = GPU.free_pooled_memory()
          {:ok, mem_before_fail} = GPU.memory_info()

          assert_raise ArgumentError,
                       ~r/switch_mlp\.gate_proj shape mismatch.*expected \{4, 64, 64\}/,
                       fn ->
                         Qwen4.load_model!(bad_moe_dir, io_concurrency: 2)
                       end

          :erlang.garbage_collect()
          :ok = GPU.sync()
          :ok = GPU.free_pooled_memory()
          {:ok, mem_after_fail} = GPU.memory_info()
          assert mem_after_fail.live_bytes - mem_before_fail.live_bytes < 512 * 1024

          bad_shared_dir =
            build_ckpt_dir.(
              "bad_shared",
              qw_entries.("model.layers.0.mlp.shared_expert.down_proj", {1, 64}, 0)
            )

          assert_raise ArgumentError,
                       ~r/shared_expert\.down_proj shape mismatch.*expected \{64, 64\}/,
                       fn ->
                         Qwen4.load_model!(bad_shared_dir, io_concurrency: 2)
                       end

          bad_embed_k_dir =
            build_ckpt_dir.("bad_embed_k", qw_entries.("model.embed_tokens", {128, 128}, 0))

          {:ok, lim_before_err} = GPU.memory_info()

          assert_raise ArgumentError, ~r/input width K mismatch/, fn ->
            Qwen4.load_model!(bad_embed_k_dir,
              io_concurrency: 2,
              gpu_memory_limit: lim_before_err.memory_limit + 4096
            )
          end

          # Failed load_model! MUST NOT leave global GPU memory/cache limits mutated.
          {:ok, lim_after_err} = GPU.memory_info()
          assert lim_after_err.memory_limit == lim_before_err.memory_limit
          assert lim_after_err.cache_limit == lim_before_err.cache_limit

          # Layer-2 conv1d mismatch MUST be caught upfront by validate_converted_checkpoint!.
          bad_l2_conv_dir =
            build_ckpt_dir.("bad_l2_conv", [
              {"model.layers.2.linear_attn.conv1d.weight", "BF16", {128, 4, 1},
               bf16_bin.({128, 4, 1}, 0.1)}
            ])

          assert_raise ArgumentError, ~r/layers\.2\.linear_attn\.conv1d\.weight/, fn ->
            Qwen4.load_model!(bad_l2_conv_dir, io_concurrency: 2)
          end

          # :symmetric mode MUST reject checkpoints containing .biases tensors.
          bad_sym_dir = build_ckpt_dir.("bad_sym", [])

          File.write!(
            Path.join(bad_sym_dir, "config.json"),
            cfg_json
            |> put_in(["quantization", "mode"], "symmetric")
            |> :json.encode()
            |> IO.iodata_to_binary()
          )

          assert_raise ArgumentError, ~r/unexpected .*\.biases.*:symmetric/, fn ->
            Qwen4.load_model!(bad_sym_dir, io_concurrency: 2)
          end
        after
          File.rm_rf!(tmp_root)
          {orig_mem_lim, orig_cache_lim} = orig_limits
          _ = GPU.set_memory_limit(orig_mem_lim)
          _ = GPU.set_cache_limit(orig_cache_lim)
        end
      end
    end

    test "qwen4_bench.exs CLI executes main/1 under mix run and rejects unknown flags" do
      mix_bin = System.find_executable("mix")
      assert is_binary(mix_bin)

      {out, status} =
        System.cmd(
          mix_bin,
          ["run", "--no-compile", "benchmarks/llm/qwen4_bench.exs", "--", "--bogus-flag"],
          env: [{"MIX_ENV", "test"}],
          stderr_to_stdout: true
        )

      assert status != 0, "expected non-zero CLI exit for --bogus-flag, got 0:\n#{out}"
      assert out =~ "bogus-flag" or out =~ "unknown" or out =~ "invalid" or out =~ "OptionParser"
    end

    @tag :gpu
    @tag :llm_parity
    test "matches reference 32-token greedy anchor with zero fallbacks and bounded VRAM" do
      if System.get_env("DFM_RUN_LLM_PARITY") == "1" do
        assert metal4_enabled?(),
               "DFM_RUN_LLM_PARITY=1 requires an active Metal 4 bridge context"

        model_dir =
          Safetensors.resolve_hf_model_dir!(
            Qwen4.default_repo_id(),
            model_dir: System.get_env("DFM_QWEN4_MODEL_DIR")
          )

        {:ok, orig_info} = GPU.memory_info()
        orig_limits = {orig_info.memory_limit, orig_info.cache_limit}

        try do
          :ok = GPU.reset_peak_memory()
          model = Qwen4.load_model!(model_dir)
          _audit = Qwen4.audit_plans!(model, 2048)
          engine = Qwen4.compile_engine(model, 2048, block_layers: 4)

          m4_before = Metal4Plan.bridge_info()
          fb_before = Qwen4Bench.fetch_fallback_count!(m4_before)

          pp128_anchor =
            @anchor_base_ids
            |> List.duplicate(7)
            |> List.flatten()
            |> Enum.take(128)

          {res, engine} =
            Qwen4.generate(engine, pp128_anchor, 32,
              sync_mode: :streaming,
              prefill_mode: :split_last
            )

          assert length(res.token_ids) == 32

          assert Enum.all?(
                   res.token_ids,
                   &(is_integer(&1) and &1 >= 0 and &1 < model.config.vocab_size)
                 )

          # Exact 10-token anchor sentence completion plus full 32-token deterministic trajectory
          assert Enum.take(res.token_ids, 10) == @pp128_anchor_prefix_10
          assert res.token_ids == @pp128_anchor_expected_32

          {res2, _engine} =
            Qwen4.generate(engine, pp128_anchor, 32,
              sync_mode: :streaming,
              prefill_mode: :split_last
            )

          assert res2.token_ids == res.token_ids

          m4_after = Metal4Plan.bridge_info()
          assert m4_after.dispatch_count > m4_before.dispatch_count
          assert Qwen4Bench.fetch_fallback_count!(m4_after) == fb_before

          {:ok, mem} = GPU.memory_info()
          assert mem.peak_bytes <= 33_500_000_000
        after
          {orig_mem_lim, orig_cache_lim} = orig_limits
          _ = GPU.set_memory_limit(orig_mem_lim)
          _ = GPU.set_cache_limit(orig_cache_lim)
        end
      end
    end
  end
end
