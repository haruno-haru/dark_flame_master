unless Code.ensure_loaded?(Benchmarks.LLM.Safetensors) do
  Code.require_file("../benchmarks/llm/safetensors.ex", __DIR__)
end

unless Code.ensure_loaded?(DarkFlameMaster.Benchmarks.LLM.Qwen4) do
  Code.require_file("../benchmarks/llm/qwen4.ex", __DIR__)
end

unless Code.ensure_loaded?(DarkFlameMaster.Benchmarks.LLM.Qwen4Bench) do
  Code.require_file("../benchmarks/llm/qwen4_bench.exs", __DIR__)
end

defmodule DarkFlameMaster.Qwen4MixedQuantPleStoreTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.{GPU, Metal4Plan, Quantization}
  alias DarkFlameMaster.Benchmarks.LLM.{Qwen4, Qwen4Bench}

  import Bitwise

  defp pftrace_slice_durations_ns(bin) do
    {slices_rev, _open} =
      decode_pb_fields(bin)
      |> Enum.reduce({[], %{}}, fn
        {1, 2, pkt}, {acc, open} ->
          {ts, ev} =
            Enum.reduce(decode_pb_fields(pkt), {nil, nil}, fn
              {8, 0, t}, {_, e} -> {t, e}
              {11, 2, e}, {t, _} -> {t, e}
              _, pair -> pair
            end)

          if ev == nil do
            {acc, open}
          else
            {type, uuid, name} =
              Enum.reduce(decode_pb_fields(ev), {nil, nil, nil}, fn
                {9, 0, ty}, {_, u, n} -> {ty, u, n}
                {11, 0, u}, {ty, _, n} -> {ty, u, n}
                {23, 2, n}, {ty, u, _} -> {ty, u, n}
                _, tup -> tup
              end)

            case type do
              1 ->
                {acc, Map.update(open, uuid, [{name, ts}], &[{name, ts} | &1])}

              2 ->
                case Map.get(open, uuid, []) do
                  [{n, t0} | rest] -> {[{n, ts - t0} | acc], Map.put(open, uuid, rest)}
                  [] -> {acc, open}
                end

              _ ->
                {acc, open}
            end
          end

        _, state ->
          state
      end)

    Enum.reverse(slices_rev)
  end

  defp decode_pb_fields(bin), do: decode_pb_fields(bin, [])
  defp decode_pb_fields(<<>>, acc), do: Enum.reverse(acc)

  defp decode_pb_fields(bin, acc) do
    {tag, rest} = decode_pb_varint(bin, 0, 0)
    f = tag >>> 3
    w = tag &&& 7

    {v, rest2} =
      case w do
        0 ->
          decode_pb_varint(rest, 0, 0)

        1 ->
          <<bits::little-unsigned-64, tail::binary>> = rest
          {bits, tail}

        2 ->
          {len, tail} = decode_pb_varint(rest, 0, 0)
          <<payload::binary-size(^len), tail2::binary>> = tail
          {payload, tail2}
      end

    decode_pb_fields(rest2, [{f, w, v} | acc])
  end

  defp decode_pb_varint(<<b::unsigned-8, rest::binary>>, shift, acc) do
    v = acc ||| (b &&& 0x7F) <<< shift
    if (b &&& 0x80) == 0, do: {v, rest}, else: decode_pb_varint(rest, shift + 7, v)
  end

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

  defp fill_bin(shape, type, val) do
    Nx.broadcast(Nx.tensor(val, type: type, backend: Nx.BinaryBackend), shape) |> Nx.to_binary()
  end

  defp quant_entries(prefix, shape, bits, group_size, seed) do
    k = elem(shape, tuple_size(shape) - 1)
    lead = shape |> Tuple.to_list() |> Enum.drop(-1)
    w_sh = List.to_tuple(lead ++ [Quantization.packed_words!(k, bits)])
    sb_sh = List.to_tuple(lead ++ [div(k, group_size)])

    key = Nx.Random.key(seed)
    {w_u32, key} = Nx.Random.randint(key, 0, 0x7FFFFFFF, shape: w_sh, type: :u32)
    {sc_f32, key} = Nx.Random.uniform(key, 0.01, 0.08, shape: sb_sh, type: :f32)
    {bi_f32, _key} = Nx.Random.uniform(key, -0.04, 0.04, shape: sb_sh, type: :f32)

    [
      {prefix <> ".weight", "U32", w_sh, Nx.to_binary(w_u32)},
      {prefix <> ".scales", "BF16", sb_sh, sc_f32 |> Nx.as_type(:bf16) |> Nx.to_binary()},
      {prefix <> ".biases", "BF16", sb_sh, bi_f32 |> Nx.as_type(:bf16) |> Nx.to_binary()}
    ]
  end

  defp write_safetensors!(path, tensors) do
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
      path,
      <<byte_size(hdr_json)::little-unsigned-64, hdr_json::binary, payload::binary>>
    )

    {hdr_map, 8 + byte_size(hdr_json)}
  end

  defp build_mixed_vlm_ple_store_checkpoint!(dir, opts \\ []) do
    File.mkdir_p!(dir)
    h = 128
    per_layer_routed = Keyword.get(opts, :per_layer_routed, %{})
    routed_spec_for = fn i -> Map.get(per_layer_routed, i, {3, 128}) end

    text_cfg = %{
      "hidden_size" => h,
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
      "moe_intermediate_size" => 128,
      "shared_expert_intermediate_size" => 128,
      "ple_layer_ids" => [2],
      "ple_embed_dim" => 256,
      "ple_conv_kernel_size" => 4,
      "ngram_size" => 3,
      "heads_per_ngram" => 2,
      "ngram_vocab_size_base" => 17,
      "ple_storage" => %{"manifest" => "ple-store.json", "cache_rows" => 0}
    }

    q = fn bits, gs -> %{"bits" => bits, "group_size" => gs, "mode" => "affine"} end

    layer_overrides =
      Enum.reduce(0..3, %{}, fn i, acc ->
        p = "language_model.model.layers.#{i}"

        {r_bits, r_gs} = routed_spec_for.(i)

        base = %{
          "#{p}.attn_hyper_connection.input_mix_weight_down" => q.(8, 64),
          "#{p}.attn_hyper_connection.block_inject_weight" => q.(8, 64),
          "#{p}.attn_hyper_connection.input_mix_weight_up" => q.(8, 64),
          "#{p}.mlp_hyper_connection.input_mix_weight_down" => q.(8, 64),
          "#{p}.mlp_hyper_connection.block_inject_weight" => q.(8, 64),
          "#{p}.mlp_hyper_connection.input_mix_weight_up" => q.(8, 64),
          "#{p}.mlp.gate" => q.(8, 64),
          "#{p}.mlp.switch_mlp.gate_proj" => q.(r_bits, r_gs),
          "#{p}.mlp.switch_mlp.up_proj" => q.(r_bits, r_gs),
          "#{p}.mlp.switch_mlp.down_proj" => q.(r_bits, r_gs),
          "#{p}.mlp.shared_expert.gate_proj" => q.(6, 64),
          "#{p}.mlp.shared_expert.up_proj" => q.(6, 64),
          "#{p}.mlp.shared_expert.down_proj" => q.(6, 64),
          "#{p}.mlp.shared_expert_gate" => q.(8, 64)
        }

        extra =
          if i < 3 do
            %{
              "#{p}.linear_attn.in_proj_qkv" => q.(6, 128),
              "#{p}.linear_attn.in_proj_z" => q.(6, 128),
              "#{p}.linear_attn.in_proj_a" => q.(8, 64),
              "#{p}.linear_attn.in_proj_b" => q.(8, 64),
              "#{p}.linear_attn.out_proj" => q.(6, 128)
            }
          else
            %{
              "#{p}.self_attn.q_proj" => q.(6, 64),
              "#{p}.self_attn.k_proj" => q.(6, 64),
              "#{p}.self_attn.v_proj" => q.(6, 64),
              "#{p}.self_attn.o_proj" => q.(6, 64),
              "#{p}.self_attn.indexer.index_qk_proj" => q.(8, 64)
            }
          end

        acc |> Map.merge(base) |> Map.merge(extra)
      end)

    quant_cfg =
      Map.merge(
        %{
          "bits" => 3,
          "group_size" => 128,
          "mode" => "affine",
          "language_model.lm_head" => q.(6, 64),
          "language_model.model.embed_tokens" => q.(4, 64),
          "language_model.model.hyper_connection_mixer.input_mix_weight_down" => q.(8, 64),
          "language_model.model.hyper_connection_mixer.input_mix_weight_up" => q.(8, 64),
          "language_model.model.layers.1.ple.key_proj" => q.(6, 64),
          "language_model.model.layers.1.ple.value_proj" => q.(6, 64),
          "vision_tower.patch_embed" => q.(8, 64)
        },
        layer_overrides
      )

    cfg_json = %{
      "model_type" => "qwen4_moe",
      "quantization" => quant_cfg,
      "text_config" => text_cfg
    }

    File.write!(
      Path.join(dir, "config.json"),
      cfg_json |> :json.encode() |> IO.iodata_to_binary()
    )

    cfg = Qwen4.read_config!(dir)

    hc_fn = fn p, final? ->
      sb = :erlang.phash2(p, 10_000)

      base =
        [{p <> ".hc_norm.weight", "BF16", {256}, fill_bin({256}, :bf16, 0.0)}] ++
          quant_entries(p <> ".input_mix_weight_down", {64, 256}, 8, 64, sb + 1) ++
          quant_entries(p <> ".input_mix_weight_up", {256, 64}, 8, 64, sb + 2)

      if final? do
        base
      else
        base ++ quant_entries(p <> ".block_inject_weight", {2, 256}, 8, 64, sb + 3)
      end
    end

    moe_fn = fn p, layer_i ->
      sb = :erlang.phash2(p, 10_000) + 100
      {r_bits, r_gs} = routed_spec_for.(layer_i)

      quant_entries(p <> ".gate", {4, h}, 8, 64, sb) ++
        quant_entries(p <> ".switch_mlp.gate_proj", {4, 128, h}, r_bits, r_gs, sb + 1) ++
        quant_entries(p <> ".switch_mlp.up_proj", {4, 128, h}, r_bits, r_gs, sb + 2) ++
        quant_entries(p <> ".switch_mlp.down_proj", {4, h, 128}, r_bits, r_gs, sb + 3) ++
        quant_entries(p <> ".shared_expert.gate_proj", {128, h}, 6, 64, sb + 4) ++
        quant_entries(p <> ".shared_expert.up_proj", {128, h}, 6, 64, sb + 5) ++
        quant_entries(p <> ".shared_expert.down_proj", {h, 128}, 6, 64, sb + 6) ++
        quant_entries(p <> ".shared_expert_gate", {1, h}, 8, 64, sb + 7)
    end

    pp = "language_model.model.layers.1.ple"

    main_tensors =
      quant_entries("language_model.model.embed_tokens", {128, h}, 4, 64, 101) ++
        quant_entries("language_model.lm_head", {128, h}, 6, 64, 202) ++
        hc_fn.("language_model.model.hyper_connection_mixer", true) ++
        [{"vision_tower.dummy.weight", "BF16", {4}, fill_bin({4}, :bf16, 1.0)}] ++
        [{"mtp.dummy.weight", "BF16", {4}, fill_bin({4}, :bf16, 1.0)}] ++
        Enum.flat_map(0..2, fn i ->
          p = "language_model.model.layers.#{i}"
          lp = "#{p}.linear_attn"
          sb = 1000 + i * 50

          hc_fn.("#{p}.attn_hyper_connection", false) ++
            hc_fn.("#{p}.mlp_hyper_connection", false) ++
            moe_fn.("#{p}.mlp", i) ++
            quant_entries("#{lp}.in_proj_qkv", {256, h}, 6, 128, sb + 1) ++
            quant_entries("#{lp}.in_proj_z", {128, h}, 6, 128, sb + 2) ++
            quant_entries("#{lp}.in_proj_a", {2, h}, 8, 64, sb + 3) ++
            quant_entries("#{lp}.in_proj_b", {2, h}, 8, 64, sb + 4) ++
            [
              {"#{lp}.conv1d.weight", "BF16", {256, 4, 1}, fill_bin({256, 4, 1}, :bf16, 0.1)},
              {"#{lp}.A_log", "F32", {2}, fill_bin({2}, :f32, -1.0)},
              {"#{lp}.dt_bias", "BF16", {2}, fill_bin({2}, :bf16, 0.0)},
              {"#{lp}.norm.weight", "BF16", {64}, fill_bin({64}, :bf16, 1.0)}
            ] ++
            quant_entries("#{lp}.out_proj", {h, 128}, 6, 128, sb + 5)
        end) ++
        hc_fn.("language_model.model.layers.3.attn_hyper_connection", false) ++
        hc_fn.("language_model.model.layers.3.mlp_hyper_connection", false) ++
        moe_fn.("language_model.model.layers.3.mlp", 3) ++
        quant_entries("language_model.model.layers.3.self_attn.q_proj", {256, h}, 6, 64, 2001) ++
        quant_entries("language_model.model.layers.3.self_attn.k_proj", {64, h}, 6, 64, 2002) ++
        quant_entries("language_model.model.layers.3.self_attn.v_proj", {64, h}, 6, 64, 2003) ++
        quant_entries(
          "language_model.model.layers.3.self_attn.indexer.index_qk_proj",
          {128, h},
          8,
          64,
          2004
        ) ++
        Enum.map(
          ~w(q_norm k_norm indexer.q_layernorm indexer.k_layernorm),
          &{"language_model.model.layers.3.self_attn.#{&1}.weight", "BF16", {64},
           fill_bin({64}, :bf16, 0.0)}
        ) ++
        quant_entries("language_model.model.layers.3.self_attn.o_proj", {h, 128}, 6, 64, 2005) ++
        quant_entries("#{pp}.key_proj", {256, 256}, 6, 64, 3001) ++
        quant_entries("#{pp}.value_proj", {h, 256}, 6, 64, 3002) ++
        Enum.map(
          ~w(norm_key norm_query norm_conv),
          &{"#{pp}.#{&1}.weight", "BF16", {256}, fill_bin({256}, :bf16, 0.0)}
        ) ++
        [{"#{pp}.conv1d.weight", "BF16", {256, 4, 1}, fill_bin({256, 4, 1}, :bf16, 0.1)}]

    ple_rows = Qwen4.ngram_head_vocab_sizes(cfg, 0)
    total_ple_rows = Enum.sum(ple_rows) + 4
    # Split deliberately mid-head across 2 super-shards to exercise cross-shard head lookups
    split_a = hd(ple_rows) + 7
    split_b = total_ple_rows - split_a

    ple_s0 =
      quant_entries("#{pp}.ple_embedding.ngram_embedding.shards.0", {split_a, 64}, 4, 64, 4001)

    ple_s1 =
      quant_entries("#{pp}.ple_embedding.ngram_embedding.shards.1", {split_b, 64}, 4, 64, 4002)

    {hdr_main, _} =
      write_safetensors!(Path.join(dir, "model-00001-of-00003.safetensors"), main_tensors)

    {hdr_s0, base_s0} =
      write_safetensors!(Path.join(dir, "model-00002-of-00003.safetensors"), ple_s0)

    {hdr_s1, base_s1} =
      write_safetensors!(Path.join(dir, "model-00003-of-00003.safetensors"), ple_s1)

    weight_map =
      Map.new(Map.keys(hdr_main), &{&1, "model-00001-of-00003.safetensors"})
      |> Map.merge(Map.new(Map.keys(hdr_s0), &{&1, "model-00002-of-00003.safetensors"}))
      |> Map.merge(Map.new(Map.keys(hdr_s1), &{&1, "model-00003-of-00003.safetensors"}))

    File.write!(
      Path.join(dir, "model.safetensors.index.json"),
      %{"weight_map" => weight_map} |> :json.encode() |> IO.iodata_to_binary()
    )

    mk_shard_manifest = fn row_start, row_count, file, hdr, base, idx ->
      pref = "#{pp}.ple_embedding.ngram_embedding.shards.#{idx}"

      %{
        "row_start" => row_start,
        "row_count" => row_count,
        "weight" => %{
          "file" => file,
          "offset" => base + hd(hdr[pref <> ".weight"]["data_offsets"]),
          "dtype" => "U32",
          "shape" => [row_count, 8]
        },
        "scales" => %{
          "file" => file,
          "offset" => base + hd(hdr[pref <> ".scales"]["data_offsets"]),
          "dtype" => "BF16",
          "shape" => [row_count, 1]
        },
        "biases" => %{
          "file" => file,
          "offset" => base + hd(hdr[pref <> ".biases"]["data_offsets"]),
          "dtype" => "BF16",
          "shape" => [row_count, 1]
        }
      }
    end

    ple_manifest = %{
      "version" => 2,
      "source_root" => ".",
      "layout" => "safetensors_ranges",
      "row_width" => 64,
      "row_count" => total_ple_rows,
      "quantization" => %{"bits" => 4, "group_size" => 64, "mode" => "affine"},
      "cache_rows" => 0,
      "shards" => [
        mk_shard_manifest.(0, split_a, "model-00002-of-00003.safetensors", hdr_s0, base_s0, 0),
        mk_shard_manifest.(
          split_a,
          split_b,
          "model-00003-of-00003.safetensors",
          hdr_s1,
          base_s1,
          1
        )
      ]
    }

    File.write!(
      Path.join(dir, "ple-store.json"),
      ple_manifest |> :json.encode() |> IO.iodata_to_binary()
    )

    dir
  end

  test "normalizes language_model prefix and resolves per-tensor mixed-bit specs" do
    assert {:ok, "lm_head.weight"} ==
             Qwen4.normalize_checkpoint_key("language_model.lm_head.weight")

    assert {:ok, "model.layers.0.mlp.gate.weight"} ==
             Qwen4.normalize_checkpoint_key("language_model.model.layers.0.mlp.gate.weight")

    assert :ignore == Qwen4.normalize_checkpoint_key("vision_tower.blocks.0.weight")
    assert :ignore == Qwen4.normalize_checkpoint_key("mtp.layers.0.weight")

    tmp =
      Path.join(System.tmp_dir!(), "dfm_qwen4_mixed_cfg_#{System.unique_integer([:positive])}")

    on_exit(fn -> File.rm_rf!(tmp) end)
    build_mixed_vlm_ple_store_checkpoint!(tmp)

    cfg = Qwen4.read_config!(tmp)
    assert cfg.bits == 3 and cfg.group_size == 128
    assert %{bits: 6, group_size: 64, mode: :affine} == Qwen4.tensor_quant_spec(cfg, "lm_head")

    assert %{bits: 4, group_size: 64, mode: :affine} ==
             Qwen4.tensor_quant_spec(cfg, "model.embed_tokens")

    assert %{bits: 3, group_size: 128, mode: :affine} ==
             Qwen4.tensor_quant_spec(cfg, "model.layers.0.mlp.switch_mlp.gate_proj")

    assert %{bits: 8, group_size: 64, mode: :affine} ==
             Qwen4.tensor_quant_spec(cfg, "model.layers.0.linear_attn.in_proj_a")

    assert %{bits: 6, group_size: 128, mode: :affine} ==
             Qwen4.tensor_quant_spec(cfg, "model.layers.0.linear_attn.in_proj_qkv")

    refute Map.has_key?(cfg.quant_overrides, "vision_tower.patch_embed")
  end

  @tag :gpu
  test "loads mixed-bit VLM checkpoint with 2-shard ple-store.json, runs zero-fallback Metal 4, and writes pftrace" do
    if metal4_enabled?() do
      {:ok, orig_mem} = GPU.memory_info()

      tmp =
        Path.join(System.tmp_dir!(), "dfm_qwen4_mixed_gpu_#{System.unique_integer([:positive])}")

      pftrace_path = Path.join(tmp, "trace.pftrace")

      try do
        build_mixed_vlm_ple_store_checkpoint!(tmp)

        model = Qwen4.load_model!(tmp, io_concurrency: 2, ple_mode: :auto, ple_cache_mib: 2)

        try do
          assert model.ple_offload == true
          assert model.ple_cache_mib == 2
          ple_entry = Map.fetch!(model.ple, 1)
          assert ple_entry.ple_format == :ple_store
          assert length(ple_entry.tiered_tables) == 2

          audit = Qwen4.audit_plans!(model, 64)
          assert audit.deltanet.jit_count == 0 and audit.qsa.jit_count == 0
          assert audit.lm_head.jit_count == 0
          # Fused W3 routed GLU (274) and W3+mixed-shared+HC combine (280)
          assert 274 in audit.deltanet.kids and 280 in audit.deltanet.kids
          assert 274 in audit.qsa.kids and 280 in audit.qsa.kids

          eng = Qwen4.compile_engine(model, 64, block_layers: 4, compile_sparse: true)
          assert :ok == Qwen4Bench.verify_zero_alloc_layers!(eng)

          fb0 = Qwen4Bench.fetch_fallback_count!(Metal4Plan.bridge_info())
          prompt = [1, 7, 3, 19, 5, 11]

          {res_s, eng} = Qwen4.generate(eng, prompt, 12, sync_mode: :streaming)
          {res_p, _eng} = Qwen4.generate(eng, prompt, 12, sync_mode: :pipelined)

          assert res_s.token_ids == res_p.token_ids
          assert length(res_s.token_ids) == 12
          assert Qwen4Bench.fetch_fallback_count!(Metal4Plan.bridge_info()) == fb0

          st = Qwen4.ple_tiered_stats(ple_entry)
          assert st.open_fds == 2
          assert st.misses > 0 and st.disk_read_bytes > 0

          assert :ok == Qwen4.close_model(model)
          assert Qwen4.ple_tiered_stats(ple_entry).open_fds == 0
        after
          Qwen4.close_model(model)
        end

        # Verify --pftrace CLI wiring writes a valid non-empty Perfetto protobuf
        File.write!(
          Path.join(tmp, "tokenizer.json"),
          %{"model" => %{"vocab" => Map.new(0..127, &{"t#{&1}", &1})}, "added_tokens" => []}
          |> :json.encode()
          |> IO.iodata_to_binary()
        )

        Qwen4Bench.main([
          "--model-dir",
          tmp,
          "--ple-mode",
          "auto",
          "--ple-cache-mib",
          "2",
          "--prompt-len",
          "8",
          "--gen-tokens",
          "4",
          "--max-seq",
          "32",
          "--runs",
          "1",
          "--sync-mode",
          "streaming",
          "--pftrace",
          pftrace_path
        ])

        assert File.regular?(pftrace_path)
        pf_bin = File.read!(pftrace_path)
        assert byte_size(pf_bin) > 200
        # Top-level TracePacket field 1, wire type 2 -> 0x0A
        assert binary_part(pf_bin, 0, 1) == <<0x0A>>
        # Verify real PLE gather spans have non-zero duration (not a no-op wrapper)
        slices = pftrace_slice_durations_ns(pf_bin)
        pre_ple = for {"prefill_pp8_r1_ple", dur} <- slices, do: dur
        dec_ple = for {"decode_tg4_streaming_r1_ple", dur} <- slices, do: dur
        assert pre_ple != [] and Enum.all?(pre_ple, &(&1 > 0))
        assert dec_ple != [] and Enum.all?(dec_ple, &(&1 > 0))
      after
        File.rm_rf!(tmp)
        _ = GPU.set_memory_limit(orig_mem.memory_limit)
        _ = GPU.set_cache_limit(orig_mem.cache_limit)
      end
    end
  end

  @tag :gpu
  test "compiles and executes heterogeneous cross-layer mixed-bit models with exact parity and zero runtime GPU allocs" do
    if metal4_enabled?() do
      {:ok, orig_mem} = GPU.memory_info()

      tmp =
        Path.join(
          System.tmp_dir!(),
          "dfm_qwen4_hetero_gpu_#{System.unique_integer([:positive])}"
        )

      try do
        # Heterogeneous linear_attention layers: L0 routed W3g128, L1 routed W4g64, L2 routed W6g128, L3 full_attn W4g64
        build_mixed_vlm_ple_store_checkpoint!(tmp,
          per_layer_routed: %{0 => {3, 128}, 1 => {4, 64}, 2 => {6, 128}, 3 => {4, 64}}
        )

        model = Qwen4.load_model!(tmp, io_concurrency: 2, ple_mode: :auto, ple_cache_mib: 2)

        try do
          # Intra-block heterogeneous linear layers fall back cleanly to :per_layer schedule
          assert [{:per_layer, pairs}] = Qwen4.build_block4_schedule(model)
          assert length(pairs) == 4

          audit = Qwen4.audit_plans!(model, 64)
          assert length(audit.deltanet_variants) == 3
          assert length(audit.qsa_variants) == 1
          assert Enum.all?(audit.deltanet_variants, &(&1.jit_count == 0))
          assert Enum.all?(audit.qsa_variants, &(&1.jit_count == 0))

          eng4 = Qwen4.compile_engine(model, 64, block_layers: 4, compile_sparse: true)
          eng1 = Qwen4.compile_engine(model, 64, block_layers: 1, compile_sparse: true)

          assert :ok == Qwen4Bench.verify_zero_alloc_layers!(eng4)
          assert :ok == Qwen4Bench.verify_zero_alloc_layers!(eng1)

          fb0 = Qwen4Bench.fetch_fallback_count!(Metal4Plan.bridge_info())
          prompt = [1, 7, 3, 19, 5, 11]

          {res4, eng4} = Qwen4.generate(eng4, prompt, 8, sync_mode: :streaming)
          {res1, _eng1} = Qwen4.generate(eng1, prompt, 8, sync_mode: :streaming)

          {res_split, eng4} =
            Qwen4.generate(eng4, prompt, 8, sync_mode: :streaming, prefill_mode: :split_last)

          {res_spec, _eng4} =
            Qwen4.generate(eng4, prompt, 8,
              speculative_mode: :draft_ahead,
              draft_len: 3,
              tree_nodes: 4
            )

          assert res4.token_ids == res1.token_ids
          assert res4.token_ids == res_split.token_ids
          assert res4.token_ids == res_spec.token_ids
          assert res_spec.spec_layer_alloc_delta == 0
          assert Qwen4Bench.fetch_fallback_count!(Metal4Plan.bridge_info()) == fb0

          # Verify exact logits parity against unpruned teacher-forced prefill
          {probes_p, eng4} =
            Qwen4.run_teacher_forced_probes(eng4, prompt, prune_last_layer?: true)

          {probes_u, _eng4} =
            Qwen4.run_teacher_forced_probes(eng4, prompt, prune_last_layer?: false)

          assert probes_p["final_logits_top5"].ids == probes_u["final_logits_top5"].ids
          assert hd(probes_p["final_logits_top5"].ids) == hd(res4.token_ids)
        after
          Qwen4.close_model(model)
        end
      after
        File.rm_rf!(tmp)
        _ = GPU.set_memory_limit(orig_mem.memory_limit)
        _ = GPU.set_cache_limit(orig_mem.cache_limit)
      end
    end
  end
end
