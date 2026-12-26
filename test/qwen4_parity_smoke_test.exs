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
  alias DarkFlameMaster.{Backend, GPU, Metal4Plan, TieredTable}
  alias DarkFlameMaster.Benchmarks.LLM.{Qwen4, Qwen4Bench}
  alias DarkFlameMaster.Speculative.VerifyTree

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

      eos = cfg.eos_token_id
      ids_814 = Nx.tensor([[814]], type: :s64, backend: Nx.BinaryBackend)

      ple_opts = [
        ngram_size: 3,
        eos_token_id: eos,
        heads_per_ngram: cfg.heads_per_ngram,
        ple_table_rows: sizes,
        ple_multipliers: mults
      ]

      {rows_t, hist_next} =
        Qwen4.ple_ngram_rows(
          ids_814,
          Nx.tensor([[eos, eos]], type: :s64, backend: Nx.BinaryBackend),
          ple_opts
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

      # EOS clamping: when t1 == eos, t2_raw (999) MUST be clamped to eos, yielding identical rows
      {rows_clamped, _} =
        Qwen4.ple_ngram_rows(
          ids_814,
          Nx.tensor([[999, eos]], type: :s64, backend: Nx.BinaryBackend),
          ple_opts
        )

      assert Nx.to_flat_list(rows_clamped) == Nx.to_flat_list(rows_t)

      # Non-EOS t1 != eos does NOT clamp t2_raw, changing the 3-gram half (indices 8..15)
      {rows_live, hist_live_next} =
        Qwen4.ple_ngram_rows(
          ids_814,
          Nx.tensor([[999, 42]], type: :s64, backend: Nx.BinaryBackend),
          ple_opts
        )

      assert Nx.to_flat_list(hist_live_next) == [42, 814]

      refute Enum.slice(Nx.to_flat_list(rows_live), 8, 8) ==
               Enum.slice(Nx.to_flat_list(rows_t), 8, 8)

      # Verify CPU ple_ngram_rows_cpu matches GPU/Nx ple_ngram_rows bit-for-bit across multi-token & EOS clamping
      seq_tokens = [814, eos, 42, 999, 12345, eos, eos, 7]
      ids_seq = Nx.tensor([seq_tokens], type: :s64, backend: Nx.BinaryBackend)
      init_hist = Nx.tensor([[eos, eos]], type: :s64, backend: Nx.BinaryBackend)
      {gpu_rows, gpu_hist} = Qwen4.ple_ngram_rows(ids_seq, init_hist, ple_opts)
      {cpu_rows_bin, {cp2, cp1}} = Qwen4.ple_ngram_rows_cpu(seq_tokens, {eos, eos}, ple_opts)

      assert cpu_rows_bin == Nx.to_binary(gpu_rows)
      assert [cp2, cp1] == Nx.to_flat_list(gpu_hist)

      # Step-by-step T=1 rolling history matches batched multi-token rows identically
      {step_bins_rev, step_hist} =
        Enum.reduce(seq_tokens, {[], {eos, eos}}, fn tok, {acc, hist} ->
          {rb, h_next} = Qwen4.ple_ngram_rows_cpu([tok], hist, ple_opts)
          {[rb | acc], h_next}
        end)

      assert step_bins_rev |> Enum.reverse() |> IO.iodata_to_binary() == cpu_rows_bin
      assert step_hist == {cp2, cp1}
    end

    test "resolve_ple_offload_opts! validates offload and cache MiB combinations" do
      assert {false, 0} == Qwen4.resolve_ple_offload_opts!(nil, nil)
      assert {false, 0} == Qwen4.resolve_ple_offload_opts!(false, nil)
      assert {false, 0} == Qwen4.resolve_ple_offload_opts!(false, 0)
      assert {false, 0} == Qwen4.resolve_ple_offload_opts!(nil, 0)
      assert {true, 256} == Qwen4.resolve_ple_offload_opts!(true, nil)
      assert {true, 0} == Qwen4.resolve_ple_offload_opts!(true, 0)
      assert {true, 512} == Qwen4.resolve_ple_offload_opts!(true, 512)
      assert {true, 128} == Qwen4.resolve_ple_offload_opts!(nil, 128)

      assert_raise ArgumentError, ~r/ple_cache_mib/, fn ->
        Qwen4.resolve_ple_offload_opts!(false, 64)
      end

      assert_raise ArgumentError, ~r/invalid PLE offload/, fn ->
        Qwen4.resolve_ple_offload_opts!(true, -1)
      end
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
      lt = List.duplicate(:linear_attention, 3) ++ [:full_attention]

      mk_model = fn ple_ids ->
        ple_map =
          ple_ids
          |> Enum.with_index()
          |> Map.new(fn {i, pi} -> {i - 1, %{ple_idx: pi, weights: {:ple_w, i - 1}}} end)

        ple_layers = ple_ids |> Enum.with_index() |> Map.new(fn {i, pi} -> {i - 1, pi} end)

        cfg = %{
          num_hidden_layers: 8,
          layer_types: lt ++ lt,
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

        %{config: cfg, layers: Enum.map(0..7, &{:lw, &1}), ple: ple_map}
      end

      t = fn v -> Nx.tensor([v], type: :f32, backend: Nx.BinaryBackend) end

      bump = fn tup, d ->
        tup |> Tuple.to_list() |> Enum.map(&Nx.add(&1, d)) |> List.to_tuple()
      end

      r4_fn = fn h, tup, _pos, _w -> {Nx.add(h, 1.0), bump.(tup, 1.0)} end
      f4_fn = fn pi -> fn h, _ids, tup, _pos, _w -> {Nx.add(h, 10.0 + pi), bump.(tup, 1)} end end
      dn_fn = fn h, cs, rs, _w -> {Nx.add(h, 0.25), Nx.add(cs, 3.0), Nx.add(rs, 3.0)} end

      qsa_fn = fn h, kc, vc, rk, bk, _p, _w ->
        {Nx.add(h, 0.25), Nx.add(kc, 4.0), Nx.add(vc, 4.0), Nx.add(rk, 4.0), Nx.add(bk, 4.0)}
      end

      ple_fn = fn pi ->
        fn h, _ids, pc, ph, _w -> {Nx.add(h, 100.0 + pi), Nx.add(pc, 2.0), Nx.add(ph, 2)} end
      end

      mk_eng = fn model, sched, ple_idxs ->
        %{
          model: model,
          block4_schedule: sched,
          regular4_dense_fn: r4_fn,
          regular4_sparse_fn: nil,
          ple1_block4_dense_fns: Map.new(ple_idxs, &{&1, f4_fn.(&1)}),
          ple1_block4_sparse_fns: %{},
          ple_dec_fns: Map.new(ple_idxs, &{&1, ple_fn.(&1)}),
          dn_dec_fn: dn_fn,
          qsa_dec_dense_fn: qsa_fn,
          qsa_dec_sparse_fn: nil
        }
      end

      for {ple_ids, exp_sched, exp_h, exp_keys} <- [
            {[6], [:regular4, :ple1_4], [16.0], [5]},
            {[1, 6], [:per_layer, :ple1_4], [116.0], [0, 5]},
            {[], [:regular4, :regular4], [2.0], []}
          ] do
        m = mk_model.(ple_ids)
        sched = Qwen4.build_block4_schedule(m)
        assert Enum.map(sched, &elem(&1, 0)) == exp_sched
        eng = mk_eng.(m, sched, exp_keys)
        c_in = Qwen4.init_caches(m.config, 4, backend: Nx.BinaryBackend)
        {h_out, c_out} = Qwen4.run_decode_block4(eng, t.(0.0), t.(0), t.(0), false, c_in)
        assert Nx.to_flat_list(h_out) == exp_h
        assert Enum.sort(Map.keys(c_out.ple)) == exp_keys

        if ple_ids == [1, 6] do
          assert_raise ArgumentError, ~r/compile_sparse: false/, fn ->
            Qwen4.run_decode_block4(eng, t.(0.0), t.(0), t.(0), true, c_in)
          end
        end
      end
    end

    test "read_config! rejects indexer_kv_heads != 1" do
      dir =
        Path.join(
          System.tmp_dir!(),
          "dfm_qwen4_cfg_#{System.unique_integer([:positive, :monotonic])}"
        )

      File.mkdir_p!(dir)
      on_exit(fn -> File.rm_rf!(dir) end)

      cfg_json =
        Map.merge(synthetic_text_cfg(%{"indexer_kv_heads" => 2}), %{"model_type" => "qwen4_moe"})

      File.write!(
        Path.join(dir, "config.json"),
        cfg_json |> :json.encode() |> IO.iodata_to_binary()
      )

      assert_raise ArgumentError, ~r/indexer_kv_heads/, fn -> Qwen4.read_config!(dir) end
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
  end

  defp fill_bin(shape, type, val) do
    Nx.broadcast(Nx.tensor(val, type: type, backend: Nx.BinaryBackend), shape) |> Nx.to_binary()
  end

  defp qw_entries(prefix, shape, w_val) do
    {w_sh, sb_sh} =
      case shape do
        {n, k} -> {{n, div(k, 8)}, {n, div(k, 64)}}
        {e, n, k} -> {{e, n, div(k, 8)}, {e, n, div(k, 64)}}
      end

    [
      {prefix <> ".weight", "U32", w_sh, fill_bin(w_sh, :u32, w_val)},
      {prefix <> ".scales", "BF16", sb_sh, fill_bin(sb_sh, :bf16, 0.125)},
      {prefix <> ".biases", "BF16", sb_sh, fill_bin(sb_sh, :bf16, 0.0)}
    ]
  end

  defp synthetic_text_cfg(overrides) do
    Map.merge(
      %{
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
      },
      overrides
    )
  end

  defp varied_qw_entries(prefix, shape, seed) do
    {w_sh, sb_sh} =
      case shape do
        {n, k} -> {{n, div(k, 8)}, {n, div(k, 64)}}
        {e, n, k} -> {{e, n, div(k, 8)}, {e, n, div(k, 64)}}
      end

    key = Nx.Random.key(seed)
    {w_u32, key} = Nx.Random.randint(key, 0, 0x7FFFFFFF, shape: w_sh, type: :u32)
    {sc_f32, key} = Nx.Random.uniform(key, 0.02, 0.12, shape: sb_sh, type: :f32)
    {bi_f32, _key} = Nx.Random.uniform(key, -0.05, 0.05, shape: sb_sh, type: :f32)

    [
      {prefix <> ".weight", "U32", w_sh, Nx.to_binary(w_u32)},
      {prefix <> ".scales", "BF16", sb_sh, sc_f32 |> Nx.as_type(:bf16) |> Nx.to_binary()},
      {prefix <> ".biases", "BF16", sb_sh, bi_f32 |> Nx.as_type(:bf16) |> Nx.to_binary()}
    ]
  end

  defp build_synthetic_qwen4_checkpoint!(dir, opts \\ []) do
    File.mkdir_p!(dir)
    ple_layer_ids = Keyword.get(opts, :ple_layer_ids, [2])
    varied_ple? = Keyword.get(opts, :varied_ple, false)
    varied_all? = Keyword.get(opts, :varied_all, false)
    indexer_budget = Keyword.get(opts, :indexer_budget, 16)

    qw = fn prefix, shape, w_val, seed ->
      if varied_all?,
        do: varied_qw_entries(prefix, shape, seed),
        else: qw_entries(prefix, shape, w_val)
    end

    hc = fn p ->
      seed_base = :erlang.phash2(p, 10_000)

      [{p <> ".hc_norm.weight", "BF16", {128}, fill_bin({128}, :bf16, 1.0)}] ++
        qw.(p <> ".input_mix_weight_down", {66, 128}, 0, seed_base + 1) ++
        qw.(p <> ".input_mix_weight_up", {128, 64}, 0, seed_base + 2)
    end

    moe = fn p ->
      seed_base = :erlang.phash2(p, 10_000) + 100

      [{p <> ".gate.weight", "BF16", {4, 64}, fill_bin({4, 64}, :bf16, 0.1)}] ++
        Enum.flat_map(
          Enum.with_index(~w(gate_proj up_proj down_proj)),
          fn {nm, wi} ->
            qw.("#{p}.switch_mlp.#{nm}", {4, 64, 64}, 0, seed_base + wi + 1)
          end
        ) ++
        Enum.flat_map(
          Enum.with_index(~w(gate_proj up_proj down_proj)),
          fn {nm, wi} ->
            qw.("#{p}.shared_expert.#{nm}", {64, 64}, 0, seed_base + wi + 10)
          end
        ) ++
        qw.("#{p}.shared_expert_gate", {1, 64}, 0, seed_base + 20)
    end

    cfg_json = %{
      "model_type" => "qwen4_moe",
      "quantization" => %{"bits" => 4, "group_size" => 64, "mode" => "affine"},
      "text_config" =>
        synthetic_text_cfg(%{
          "ple_layer_ids" => ple_layer_ids,
          "indexer_budget" => indexer_budget
        })
    }

    File.write!(
      Path.join(dir, "config.json"),
      cfg_json |> :json.encode() |> IO.iodata_to_binary()
    )

    cfg = Qwen4.read_config!(dir)

    ple_tensors =
      cfg.ple_layers
      |> Enum.sort_by(&elem(&1, 0))
      |> Enum.flat_map(fn {layer_idx, ple_idx} ->
        ple_rows = Qwen4.ngram_head_vocab_sizes(cfg, ple_idx)
        pp = "model.layers.#{layer_idx}.ple"

        Enum.flat_map(Enum.with_index(ple_rows), fn {nr, h} ->
          if varied_ple? or varied_all? do
            varied_qw_entries(
              "#{pp}.ple_embedding.ngram_embedding.#{h}",
              {nr, 64},
              700 + ple_idx * 100 + h
            )
          else
            qw_entries("#{pp}.ple_embedding.ngram_embedding.#{h}", {nr, 64}, 0)
          end
        end) ++
          if varied_ple? or varied_all? do
            varied_qw_entries("#{pp}.key_proj", {128, 256}, 800 + ple_idx) ++
              varied_qw_entries("#{pp}.value_proj", {64, 256}, 900 + ple_idx)
          else
            qw_entries("#{pp}.key_proj", {128, 256}, 0) ++
              qw_entries("#{pp}.value_proj", {64, 256}, 0)
          end ++
          Enum.map(
            ~w(norm_key norm_query norm_conv),
            &{"#{pp}.#{&1}.weight", "BF16", {128}, fill_bin({128}, :bf16, 1.0)}
          ) ++
          [
            {"#{pp}.conv1d.weight", "BF16", {128, 4, 1}, fill_bin({128, 4, 1}, :bf16, 0.1)}
          ]
      end)

    embed_tensors =
      if varied_ple? or varied_all? do
        varied_qw_entries("model.embed_tokens", {128, 64}, 101) ++
          varied_qw_entries("lm_head", {128, 64}, 202)
      else
        qw_entries("model.embed_tokens", {128, 64}, 0x11111111) ++
          qw_entries("lm_head", {128, 64}, 0x11111111)
      end

    tensors =
      embed_tensors ++
        hc.("model.hyper_connection_mixer") ++
        Enum.flat_map(0..2, fn i ->
          p = "model.layers.#{i}"
          lp = "#{p}.linear_attn"
          sb = 1000 + i * 50

          hc.("#{p}.attn_hyper_connection") ++
            hc.("#{p}.mlp_hyper_connection") ++
            moe.("#{p}.mlp") ++
            qw.("#{lp}.in_proj_qkv", {256, 64}, 0, sb + 1) ++
            qw.("#{lp}.in_proj_z", {128, 64}, 0, sb + 2) ++
            qw.("#{lp}.in_proj_a", {2, 64}, 0, sb + 3) ++
            qw.("#{lp}.in_proj_b", {2, 64}, 0, sb + 4) ++
            [
              {"#{lp}.conv1d.weight", "BF16", {256, 4, 1}, fill_bin({256, 4, 1}, :bf16, 0.1)},
              {"#{lp}.A_log", "F32", {2}, fill_bin({2}, :f32, -1.0)},
              {"#{lp}.dt_bias", "BF16", {2}, fill_bin({2}, :bf16, 0.0)},
              {"#{lp}.norm.weight", "BF16", {64}, fill_bin({64}, :bf16, 1.0)}
            ] ++ qw.("#{lp}.out_proj", {64, 128}, 0, sb + 5)
        end) ++
        hc.("model.layers.3.attn_hyper_connection") ++
        hc.("model.layers.3.mlp_hyper_connection") ++
        moe.("model.layers.3.mlp") ++
        qw.("model.layers.3.self_attn.q_proj", {256, 64}, 0, 2001) ++
        qw.("model.layers.3.self_attn.k_proj", {64, 64}, 0, 2002) ++
        qw.("model.layers.3.self_attn.v_proj", {64, 64}, 0, 2003) ++
        qw.("model.layers.3.self_attn.indexer.index_qk_proj", {128, 64}, 0, 2004) ++
        Enum.map(
          ~w(q_norm k_norm indexer.q_layernorm indexer.k_layernorm),
          &{"model.layers.3.self_attn.#{&1}.weight", "BF16", {64}, fill_bin({64}, :bf16, 1.0)}
        ) ++
        qw.("model.layers.3.self_attn.o_proj", {64, 128}, 0, 2005) ++
        ple_tensors

    {hdr_map, bins_rev, _} =
      Enum.reduce(tensors, {%{}, [], 0}, fn {name, dt, shape, bin}, {hm, acc, off} ->
        sz = byte_size(bin)

        {Map.put(hm, name, %{
           "dtype" => dt,
           "shape" => Tuple.to_list(shape),
           "data_offsets" => [off, off + sz]
         }), [bin | acc], off + sz}
      end)

    hdr_json = hdr_map |> :json.encode() |> IO.iodata_to_binary()
    payload = bins_rev |> Enum.reverse() |> IO.iodata_to_binary()

    File.write!(
      Path.join(dir, "model.safetensors"),
      <<byte_size(hdr_json)::little-unsigned-64, hdr_json::binary, payload::binary>>
    )

    dir
  end

  describe "Live 40-layer Qwen4 Metal 4 native parity smoke" do
    @tag :gpu
    test "Qwen4.load_model!/2, run_decode_step/5 guards, and Qwen4Bench.run_parity/5 end-to-end on synthetic checkpoint" do
      if metal4_enabled?() do
        {:ok, orig_mem} = GPU.memory_info()

        tmp_root =
          Path.join(
            System.tmp_dir!(),
            "dfm_qwen4_synth_#{System.unique_integer([:positive, :monotonic])}"
          )

        try do
          model =
            Qwen4.load_model!(build_synthetic_qwen4_checkpoint!(Path.join(tmp_root, "good")),
              io_concurrency: 2
            )

          assert model.config.num_hidden_layers == 4 and model.embed.shape == {128, 64}
          audit = Qwen4.audit_plans!(model, 64)
          assert audit.deltanet.cmds > 0 and audit.qsa.cmds > 0 and audit.ple.cmds > 0

          eng = Qwen4.compile_engine(model, 64, block_layers: 4, compile_sparse: true)
          assert :ok == Qwen4Bench.verify_zero_alloc_layers!(eng)

          backend = {Backend, device: :gpu}

          {_tok0, c_pre, eng} =
            Qwen4.run_prefill(
              eng,
              [1, 3, 5],
              Qwen4.init_caches(model.config, 64, backend: backend)
            )

          tok_g = Nx.tensor(7, type: :s64) |> Nx.backend_transfer(backend)
          pos_bad_g = Nx.tensor(9, type: :s64) |> Nx.backend_transfer(backend)

          assert_raise ArgumentError, ~r/pos_gpu value mismatch: expected 3, got 9/, fn ->
            Qwen4.run_decode_step(eng, tok_g, pos_bad_g, 3, c_pre)
          end

          {probes, eng} = Qwen4.run_teacher_forced_probes(eng, [1, 3, 5])

          {res_os, eng} =
            Qwen4.generate(eng, [1, 3, 5], 32, sync_mode: :streaming, prefill_mode: :oneshot)

          {res_sl, eng} =
            Qwen4.generate(eng, [1, 3, 5], 32, sync_mode: :streaming, prefill_mode: :split_last)

          {sparse_ref_map, eng} =
            if Map.get(Metal4Plan.bridge_info(), :staged_w4_ok, true) do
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

          base_case = %{
            "prompt_ids" => [1, 3, 5],
            "greedy_32_oneshot" => res_os.token_ids,
            "greedy_32_genstep" => res_sl.token_ids
          }

          ref_json =
            Map.merge(
              %{
                "eng" => Map.put(base_case, "probes", probes_json),
                "code" => Map.delete(base_case, "greedy_32_genstep"),
                "pp128_anchor" => base_case,
                "pp128_nonper" => base_case,
                "pp512_nonper" => Map.delete(base_case, "greedy_32_genstep")
              },
              sparse_ref_map
            )

          ref_path = Path.join(tmp_root, "synth_parity_ref.json")
          File.write!(ref_path, ref_json |> :json.encode() |> IO.iodata_to_binary())
          tiny_decoder = Map.new(0..127, &{&1, "t#{&1}"})

          eng = Qwen4Bench.run_parity(eng, tiny_decoder, ref_path, 32, "streaming")
          assert is_map(Qwen4Bench.run_parity(eng, tiny_decoder, ref_path, 32, "both"))
        after
          File.rm_rf!(tmp_root)
          _ = GPU.set_memory_limit(orig_mem.memory_limit)
          _ = GPU.set_cache_limit(orig_mem.cache_limit)
        end
      end
    end

    @tag :gpu
    test "ple_offload matches GPU-resident PLE with 0.0 exact bitwise diff across single/multi-layer PLE and all sync/prefill modes" do
      if metal4_enabled?() do
        {:ok, orig_mem} = GPU.memory_info()

        tmp_root =
          Path.join(
            System.tmp_dir!(),
            "dfm_qwen4_ple_offload_#{System.unique_integer([:positive, :monotonic])}"
          )

        try do
          for {label, ple_ids, block_layers, cache_mib} <- [
                {"single_ple_b4_lru", [2], 4, 2},
                {"single_ple_b1_nocache", [2], 1, 0},
                {"multi_ple_b4_lru", [1, 2, 4], 4, 2}
              ] do
            ckpt_dir =
              build_synthetic_qwen4_checkpoint!(Path.join(tmp_root, label),
                ple_layer_ids: ple_ids,
                varied_ple: true
              )

            :ok = GPU.sync()
            {:ok, mem_before_gpu} = GPU.memory_info()
            m_gpu = Qwen4.load_model!(ckpt_dir, io_concurrency: 2, ple_offload: false)
            {:ok, mem_after_gpu} = GPU.memory_info()
            gpu_model_delta = mem_after_gpu.live_bytes - mem_before_gpu.live_bytes

            m_off =
              Qwen4.load_model!(ckpt_dir,
                io_concurrency: 2,
                ple_offload: true,
                ple_cache_mib: cache_mib
              )

            {:ok, mem_after_off} = GPU.memory_info()
            off_model_delta = mem_after_off.live_bytes - mem_after_gpu.live_bytes

            try do
              assert m_gpu.ple_offload == false
              assert m_off.ple_offload == true
              assert m_off.ple_cache_mib == cache_mib
              assert map_size(m_off.ple) == length(ple_ids)
              assert m_gpu.ple_bytes > 0
              assert off_model_delta < gpu_model_delta

              for {_idx, ple_entry} <- m_off.ple do
                assert ple_entry.offloaded? == true
                assert %TieredTable{} = ple_entry.tiered_table
                assert tuple_size(ple_entry.weights) == 5
              end

              audit_off = Qwen4.audit_plans!(m_off, 64)
              assert audit_off.ple.cmds > 0

              eng_gpu =
                Qwen4.compile_engine(m_gpu, 64,
                  block_layers: block_layers,
                  compile_sparse: true
                )

              eng_off =
                Qwen4.compile_engine(m_off, 64,
                  block_layers: block_layers,
                  compile_sparse: true
                )

              assert :ok == Qwen4Bench.verify_zero_alloc_layers!(eng_off)

              prompt = [1, 7, 2, 19, 3, 5]

              {probes_gpu, eng_gpu} = Qwen4.run_teacher_forced_probes(eng_gpu, prompt)
              {probes_off, eng_off} = Qwen4.run_teacher_forced_probes(eng_off, prompt)

              # Exact 0.0 bitwise parity across every activation probe and top-5 logits
              assert Map.keys(probes_off) == Map.keys(probes_gpu)

              for {k, ref_val} <- probes_gpu do
                got_val = Map.fetch!(probes_off, k)

                assert got_val == ref_val,
                       "#{label} probe #{k} diverged: got=#{inspect(got_val)} vs ref=#{inspect(ref_val)}"
              end

              for {pmode, smode} <- [
                    {:oneshot, :streaming},
                    {:oneshot, :pipelined},
                    {:oneshot, :batch},
                    {:split_last, :streaming},
                    {:split_last, :pipelined},
                    {:split_last, :batch}
                  ] do
                {r_gpu, _} =
                  Qwen4.generate(eng_gpu, prompt, 12, prefill_mode: pmode, sync_mode: smode)

                {r_off, _} =
                  Qwen4.generate(eng_off, prompt, 12, prefill_mode: pmode, sync_mode: smode)

                assert r_off.token_ids == r_gpu.token_ids,
                       "#{label} #{pmode}/#{smode} tokens diverged: got=#{inspect(r_off.token_ids)} vs ref=#{inspect(r_gpu.token_ids)}"
              end

              # Verify TieredTable stats and explicit close_model/1 fd cleanup
              for {_idx, ple_entry} <- m_off.ple do
                st = TieredTable.stats(ple_entry.tiered_table)
                assert st.open_fds == 1
                assert st.misses > 0
                assert st.disk_read_bytes > 0

                if cache_mib > 0 do
                  assert st.hits > 0
                  assert st.cache_bytes > 0 and st.cache_bytes <= st.capacity_bytes
                else
                  assert st.hits == 0 and st.cache_bytes == 0
                end
              end

              assert :ok == Qwen4.close_model(m_off)

              for {_idx, ple_entry} <- m_off.ple do
                assert TieredTable.stats(ple_entry.tiered_table).open_fds == 0
              end
            after
              Qwen4.close_model(m_off)
            end
          end
        after
          File.rm_rf!(tmp_root)
          _ = GPU.set_memory_limit(orig_mem.memory_limit)
          _ = GPU.set_cache_limit(orig_mem.cache_limit)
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
    test "speculative prompt_lookup and tree_lookup match T=1 autoregressive decode bit-for-bit across 24 tokens with 0 runtime GPU allocs" do
      if metal4_enabled?() do
        {:ok, orig_mem} = GPU.memory_info()

        tmp_root =
          Path.join(
            System.tmp_dir!(),
            "dfm_qwen4_spec_#{System.unique_integer([:positive, :monotonic])}"
          )

        try do
          for {label, ple_offload?, budget} <- [
                {"gpu_ple_dense", false, 64},
                {"offload_ple_dense", true, 64},
                {"gpu_ple_sparse_cross", false, 16}
              ] do
            ckpt_dir =
              build_synthetic_qwen4_checkpoint!(Path.join(tmp_root, label),
                ple_layer_ids: [2],
                varied_all: true,
                indexer_budget: budget
              )

            load_opts =
              if ple_offload?,
                do: [io_concurrency: 2, ple_offload: true, ple_cache_mib: 2],
                else: [io_concurrency: 2, ple_offload: false]

            model = Qwen4.load_model!(ckpt_dir, load_opts)

            try do
              eng =
                Qwen4.compile_engine(model, 96,
                  block_layers: 4,
                  compile_sparse: true
                )

              # Prove 0 runtime GPU allocations across embed + verify + lm_head + commit
              assert :ok == Qwen4Bench.verify_zero_alloc_speculative_layers!(eng, 8)
              assert :ok == Qwen4Bench.verify_zero_alloc_speculative_layers!(eng, 12)

              # Repetitive prompt ensures prompt_lookup & tree_lookup draft non-empty trees
              prompt = [1, 7, 3, 19, 5, 1, 7, 3, 19, 5, 1, 7]
              gen_n = 24

              fb_before = Qwen4Bench.fetch_fallback_count!(Metal4Plan.bridge_info())

              {ref_res, eng} =
                Qwen4.generate(eng, prompt, gen_n,
                  sync_mode: :streaming,
                  prefill_mode: :oneshot
                )

              ref_tokens = ref_res.token_ids
              assert length(ref_tokens) == gen_n

              # 1. Chain speculative decoding (prompt_lookup, K=7, M=8)
              {chain_res, eng} =
                Qwen4.generate(eng, prompt, gen_n,
                  speculative_mode: :prompt_lookup,
                  draft_len: 7
                )

              assert chain_res.token_ids == ref_tokens,
                     "#{label} prompt_lookup diverged: got=#{inspect(chain_res.token_ids)} vs ref=#{inspect(ref_tokens)}"

              assert chain_res.spec_layer_alloc_delta == 0

              # 2. Branching tree speculative decoding (tree_lookup, M=12)
              {tree_res, eng} =
                Qwen4.generate(eng, prompt, gen_n,
                  speculative_mode: :tree_lookup,
                  draft_len: 6,
                  tree_nodes: 12
                )

              assert tree_res.token_ids == ref_tokens,
                     "#{label} tree_lookup diverged: got=#{inspect(tree_res.token_ids)} vs ref=#{inspect(ref_tokens)}"

              assert tree_res.spec_layer_alloc_delta == 0

              # 2b. Three-part pipelined draft_ahead mode (M=12, 0 GPU allocs)
              {ahead_res, eng} =
                Qwen4.generate(eng, prompt, gen_n,
                  speculative_mode: :draft_ahead,
                  draft_len: 6,
                  tree_nodes: 12
                )

              assert ahead_res.token_ids == ref_tokens,
                     "#{label} draft_ahead diverged: got=#{inspect(ahead_res.token_ids)} vs ref=#{inspect(ref_tokens)}"

              assert ahead_res.spec_layer_alloc_delta == 0

              # 3. Adversarial branching tree drafter exercising multi-token partial accepts,
              # sibling rejections, and zero-copy rollback along non-contiguous node indices
              ref_tuple = List.to_tuple(ref_tokens)
              prompt_len = length(prompt)

              branching_drafter = fn ctx_tokens, root_tok ->
                gen_idx = length(ctx_tokens) - prompt_len

                if gen_idx + 3 < gen_n do
                  t1 = elem(ref_tuple, gen_idx)
                  t2 = elem(ref_tuple, gen_idx + 1)
                  t3 = elem(ref_tuple, gen_idx + 2)
                  wrong_a = rem(t1 + 17, 128)
                  wrong_b = rem(t2 + 23, 128)
                  wrong_c = rem(t3 + 31, 128)

                  # 12-node branching tree:
                  #   0 (root) -> 1 (wrong_a) -> 4 (wrong_b) -> 8 (wrong_c)
                  #            -> 2 (t1, ACCEPT) -> 5 (wrong_b) -> 9 (wrong_c)
                  #                              -> 6 (t2, ACCEPT) -> 10 (wrong_c, REJECT -> bonus=t3)
                  #                                                -> 11 (rem(t3+7,128), REJECT)
                  #            -> 3 (rem(t1+5,128)) -> 7 (wrong_b)
                  # Expected accepted path: [0, 2, 6] (non-contiguous indices! 2 accepted drafts + bonus t3)
                  tokens = [
                    root_tok,
                    wrong_a,
                    t1,
                    rem(t1 + 5, 128),
                    wrong_b,
                    wrong_b,
                    t2,
                    wrong_b,
                    wrong_c,
                    wrong_c,
                    wrong_c,
                    rem(t3 + 7, 128)
                  ]

                  parents = [-1, 0, 0, 0, 1, 2, 2, 3, 4, 5, 6, 6]
                  VerifyTree.new(tokens, parents)
                else
                  VerifyTree.from_chain(root_tok, [rem(root_tok + 1, 128)])
                end
              end

              {branch_res, _eng} =
                Qwen4.generate(eng, prompt, gen_n,
                  speculative_mode: :tree_lookup,
                  tree_nodes: 12,
                  speculative_drafter: branching_drafter
                )

              assert branch_res.token_ids == ref_tokens,
                     "#{label} branching tree diverged: got=#{inspect(branch_res.token_ids)} vs ref=#{inspect(ref_tokens)}"

              assert branch_res.spec_layer_alloc_delta == 0

              if budget >= 64 do
                assert branch_res.spec_steps >= 6
                assert branch_res.spec_avg_accepted >= 2.0
              else
                # Sparse crossing: initial dense positions verify speculatively, then sparse T=1 completes
                assert branch_res.fallback_decode_steps > 0
              end

              fb_after = Qwen4Bench.fetch_fallback_count!(Metal4Plan.bridge_info())
              assert fb_after == fb_before
            after
              Qwen4.close_model(model)
            end
          end
        after
          File.rm_rf!(tmp_root)
          _ = GPU.set_memory_limit(orig_mem.memory_limit)
          _ = GPU.set_cache_limit(orig_mem.cache_limit)
        end
      end
    end

    @tag :gpu
    test "last-layer prefill non-final token pruning matches unpruned prefill bit-for-bit across tokens and caches" do
      if metal4_enabled?() do
        {:ok, orig_mem} = GPU.memory_info()

        tmp_root =
          Path.join(
            System.tmp_dir!(),
            "dfm_qwen4_last_prune_#{System.unique_integer([:positive, :monotonic])}"
          )

        try do
          # Unit check reusable NN.slice_last_token/2 helper
          x3 = Nx.iota({1, 5, 4}, type: :f32)
          last3 = DarkFlameMaster.NN.slice_last_token(x3)
          assert last3.shape == {1, 1, 4}
          assert Nx.to_flat_list(last3) == [16.0, 17.0, 18.0, 19.0]
          assert DarkFlameMaster.NN.slice_last_token(last3) == last3

          ckpt_dir =
            build_synthetic_qwen4_checkpoint!(Path.join(tmp_root, "qsa_last"),
              ple_layer_ids: [2],
              varied_all: true,
              indexer_budget: 256
            )

          model = Qwen4.load_model!(ckpt_dir, io_concurrency: 2, ple_offload: false)

          try do
            eng = Qwen4.compile_engine(model, 256, block_layers: 4, compile_sparse: true)
            prompt = for i <- 0..127, do: rem(i * 13 + 7, 128)
            backend = {Backend, device: :gpu}

            fb_before = Qwen4Bench.fetch_fallback_count!(Metal4Plan.bridge_info())

            # 1. Compare full caches after run_prefill (pruned vs unpruned)
            {tok_unpruned, c_unpruned, eng} =
              Qwen4.run_prefill(
                eng,
                prompt,
                Qwen4.init_caches(model.config, 256, backend: backend),
                prune_last_layer?: false
              )

            {tok_pruned, c_pruned, eng} =
              Qwen4.run_prefill(
                eng,
                prompt,
                Qwen4.init_caches(model.config, 256, backend: backend),
                prune_last_layer?: true
              )

            assert Nx.to_number(tok_pruned) == Nx.to_number(tok_unpruned)
            assert c_pruned.pos == c_unpruned.pos

            # Every layer's KV / GDN recurrent / conv cache must be 100% bit-for-bit identical
            for {st_p, st_u} <- Enum.zip(c_pruned.layers, c_unpruned.layers) do
              case {st_p, st_u} do
                {{:linear, cp, rp}, {:linear, cu, ru}} ->
                  assert Nx.to_binary(Nx.backend_copy(cp, Nx.BinaryBackend)) ==
                           Nx.to_binary(Nx.backend_copy(cu, Nx.BinaryBackend))

                  assert Nx.to_binary(Nx.backend_copy(rp, Nx.BinaryBackend)) ==
                           Nx.to_binary(Nx.backend_copy(ru, Nx.BinaryBackend))

                {{:attn, kp, vp, rkp, bkp}, {:attn, ku, vu, rku, bku}} ->
                  assert Nx.to_binary(Nx.backend_copy(kp, Nx.BinaryBackend)) ==
                           Nx.to_binary(Nx.backend_copy(ku, Nx.BinaryBackend))

                  assert Nx.to_binary(Nx.backend_copy(vp, Nx.BinaryBackend)) ==
                           Nx.to_binary(Nx.backend_copy(vu, Nx.BinaryBackend))

                  assert Nx.to_binary(Nx.backend_copy(rkp, Nx.BinaryBackend)) ==
                           Nx.to_binary(Nx.backend_copy(rku, Nx.BinaryBackend))

                  assert Nx.to_binary(Nx.backend_copy(bkp, Nx.BinaryBackend)) ==
                           Nx.to_binary(Nx.backend_copy(bku, Nx.BinaryBackend))
              end
            end

            # 2. Exact 32-token generation parity across :oneshot and :split_last
            for pmode <- [:oneshot, :split_last] do
              {res_u, eng_u} =
                Qwen4.generate(eng, prompt, 32,
                  sync_mode: :streaming,
                  prefill_mode: pmode,
                  prune_last_layer?: false
                )

              {res_p, _eng_p} =
                Qwen4.generate(eng_u, prompt, 32,
                  sync_mode: :streaming,
                  prefill_mode: pmode,
                  prune_last_layer?: true
                )

              assert res_p.token_ids == res_u.token_ids,
                     "#{pmode} tokens diverged with last-layer prefill pruning: got=#{inspect(res_p.token_ids)} vs ref=#{inspect(res_u.token_ids)}"
            end

            fb_after = Qwen4Bench.fetch_fallback_count!(Metal4Plan.bridge_info())
            assert fb_after == fb_before
          after
            Qwen4.close_model(model)
          end
        after
          File.rm_rf!(tmp_root)
          _ = GPU.set_memory_limit(orig_mem.memory_limit)
          _ = GPU.set_cache_limit(orig_mem.cache_limit)
        end
      end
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
          assert Enum.take(res.token_ids, 10) == Enum.take(@pp128_anchor_expected_32, 10)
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
