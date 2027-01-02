defmodule DarkFlameMaster.TestSupport.Qwen4Fixture do
  @moduledoc false

  @doc """
  Builds a tiny 4-layer synthetic Qwen4 safetensors checkpoint (3 linear-attn +
  1 full-attn + 1 PLE layer, W4g64 affine) in `dir` for GPU parity tests.
  """
  def build_mini_checkpoint!(dir, qwen4_mod) when is_atom(qwen4_mod) do
    File.mkdir_p!(dir)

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
        "indexer_budget" => 64,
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

    File.write!(
      Path.join(dir, "config.json"),
      cfg_json |> :json.encode() |> IO.iodata_to_binary()
    )

    cfg = qwen4_mod.read_config!(dir)

    ple_tensors =
      cfg.ple_layers
      |> Enum.sort_by(&elem(&1, 0))
      |> Enum.flat_map(fn {layer_idx, ple_idx} ->
        ple_rows = qwen4_mod.ngram_head_vocab_sizes(cfg, ple_idx)
        pp = "model.layers.#{layer_idx}.ple"

        Enum.flat_map(Enum.with_index(ple_rows), fn {nr, h} ->
          varied_qw("#{pp}.ple_embedding.ngram_embedding.#{h}", {nr, 64}, 700 + ple_idx * 100 + h)
        end) ++
          varied_qw("#{pp}.key_proj", {128, 256}, 800 + ple_idx) ++
          varied_qw("#{pp}.value_proj", {64, 256}, 900 + ple_idx) ++
          Enum.map(
            ~w(norm_key norm_query norm_conv),
            &{"#{pp}.#{&1}.weight", "BF16", {128}, fill_bin({128}, :bf16, 1.0)}
          ) ++
          [{"#{pp}.conv1d.weight", "BF16", {128, 4, 1}, fill_bin({128, 4, 1}, :bf16, 0.1)}]
      end)

    tensors =
      varied_qw("model.embed_tokens", {128, 64}, 101) ++
        varied_qw("lm_head", {128, 64}, 202) ++
        hc_tensors("model.hyper_connection_mixer") ++
        Enum.flat_map(0..2, fn i ->
          p = "model.layers.#{i}"
          lp = "#{p}.linear_attn"
          sb = 1000 + i * 50

          hc_tensors("#{p}.attn_hyper_connection") ++
            hc_tensors("#{p}.mlp_hyper_connection") ++
            moe_tensors("#{p}.mlp") ++
            varied_qw("#{lp}.in_proj_qkv", {256, 64}, sb + 1) ++
            varied_qw("#{lp}.in_proj_z", {128, 64}, sb + 2) ++
            varied_qw("#{lp}.in_proj_a", {2, 64}, sb + 3) ++
            varied_qw("#{lp}.in_proj_b", {2, 64}, sb + 4) ++
            [
              {"#{lp}.conv1d.weight", "BF16", {256, 4, 1}, fill_bin({256, 4, 1}, :bf16, 0.1)},
              {"#{lp}.A_log", "F32", {2}, fill_bin({2}, :f32, -1.0)},
              {"#{lp}.dt_bias", "BF16", {2}, fill_bin({2}, :bf16, 0.0)},
              {"#{lp}.norm.weight", "BF16", {64}, fill_bin({64}, :bf16, 1.0)}
            ] ++ varied_qw("#{lp}.out_proj", {64, 128}, sb + 5)
        end) ++
        hc_tensors("model.layers.3.attn_hyper_connection") ++
        hc_tensors("model.layers.3.mlp_hyper_connection") ++
        moe_tensors("model.layers.3.mlp") ++
        varied_qw("model.layers.3.self_attn.q_proj", {256, 64}, 2001) ++
        varied_qw("model.layers.3.self_attn.k_proj", {64, 64}, 2002) ++
        varied_qw("model.layers.3.self_attn.v_proj", {64, 64}, 2003) ++
        varied_qw("model.layers.3.self_attn.indexer.index_qk_proj", {128, 64}, 2004) ++
        Enum.map(
          ~w(q_norm k_norm indexer.q_layernorm indexer.k_layernorm),
          &{"model.layers.3.self_attn.#{&1}.weight", "BF16", {64}, fill_bin({64}, :bf16, 1.0)}
        ) ++
        varied_qw("model.layers.3.self_attn.o_proj", {64, 128}, 2005) ++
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

  defp fill_bin(shape, type, val) do
    Nx.broadcast(Nx.tensor(val, type: type, backend: Nx.BinaryBackend), shape)
    |> Nx.to_binary()
  end

  defp varied_qw(prefix, shape, seed) do
    {w_sh, sb_sh} =
      case shape do
        {n, k} -> {{n, div(k, 8)}, {n, div(k, 64)}}
        {e, n, k} -> {{e, n, div(k, 8)}, {e, n, div(k, 64)}}
      end

    key = Nx.Random.key(seed)
    {w_u32, key} = Nx.Random.randint(key, 0, 0x7FFFFFFF, shape: w_sh, type: :u32)
    {sc_f32, key} = Nx.Random.uniform(key, 0.02, 0.12, shape: sb_sh, type: :f32)
    {bi_f32, _} = Nx.Random.uniform(key, -0.05, 0.05, shape: sb_sh, type: :f32)

    [
      {prefix <> ".weight", "U32", w_sh, Nx.to_binary(w_u32)},
      {prefix <> ".scales", "BF16", sb_sh, sc_f32 |> Nx.as_type(:bf16) |> Nx.to_binary()},
      {prefix <> ".biases", "BF16", sb_sh, bi_f32 |> Nx.as_type(:bf16) |> Nx.to_binary()}
    ]
  end

  defp hc_tensors(p) do
    sb = :erlang.phash2(p, 10_000)

    [{p <> ".hc_norm.weight", "BF16", {128}, fill_bin({128}, :bf16, 1.0)}] ++
      varied_qw(p <> ".input_mix_weight_down", {66, 128}, sb + 1) ++
      varied_qw(p <> ".input_mix_weight_up", {128, 64}, sb + 2)
  end

  defp moe_tensors(p) do
    sb = :erlang.phash2(p, 10_000) + 100

    [{p <> ".gate.weight", "BF16", {4, 64}, fill_bin({4, 64}, :bf16, 0.1)}] ++
      Enum.flat_map(Enum.with_index(~w(gate_proj up_proj down_proj)), fn {nm, wi} ->
        varied_qw("#{p}.switch_mlp.#{nm}", {4, 64, 64}, sb + wi + 1)
      end) ++
      Enum.flat_map(Enum.with_index(~w(gate_proj up_proj down_proj)), fn {nm, wi} ->
        varied_qw("#{p}.shared_expert.#{nm}", {64, 64}, sb + wi + 10)
      end) ++
      varied_qw("#{p}.shared_expert_gate", {1, 64}, sb + 20)
  end
end
