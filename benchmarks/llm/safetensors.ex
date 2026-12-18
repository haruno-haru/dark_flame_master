defmodule Benchmarks.LLM.Safetensors do
  @moduledoc """
  Zero-dependency Safetensors checkpoint loader and Qwen3 tokenizer decoder.

  Supports both single-shard (`model.safetensors`) and multi-shard
  (`model.safetensors.index.json`) checkpoints using OTP's built-in `:json`
  decoder, streaming tensor slices directly from disk with `:file.pread/3`
  and transferring straight to the target Nx backend with zero redundant
  dtype conversions.
  """

  @default_repos %{
    "8b" => "mlx-community/Qwen3-8B-4bit",
    "14b" => "mlx-community/Qwen3-14B-4bit",
    "32b" => "mlx-community/Qwen3-32B-4bit"
  }

  # Exact Qwen3 tokenizer.json token IDs for deterministic cross-engine prompts.
  @prompt_prefix_ids [151_644, 872, 198]
  @prompt_suffix_ids [151_645, 198, 151_644, 77_091, 198, 151_667, 271, 151_668, 271]

  @parity_question_ids ~w(
    840 20772 3170 42690 4938 33394 26569 444 10994 3950 9471 4628 304 220 18 17432 3501 13
  ) |> Enum.map(&String.to_integer/1)

  @bench_question_ids ~w(
    840 20772 3170 42690 4938 33394 26569 444 10994 3950 9471 4628 11 1246 220 19 15257 1874
    10272 2022 25271 14309 1402 9442 11 323 3170 855 7559 374 12564 49862 1393 3078 460 46719
    16895 374 4938 67675 3098 49862 13 39565 264 63594 5942 14667 16148 18202 6500 28922 11 6172
    65192 6165 6172 1448 2555 34784 20612 11 323 84648 36680 26943 13
  ) |> Enum.map(&String.to_integer/1)

  @bench_context_ids ~w(
    48452 42578 44378 40467 1119 1378 12460 60811 25 855 7559 323 16895 13 11954 855 7559 11 678
    9934 11211 525 15233 24303 438 6172 1448 2555 12557 10709 6693 34784 20612 28405 448 8500
    3084 11 10282 6172 8153 49485 13 11954 3078 460 46719 16895 11 23163 825 3950 817 3019 10577
    1449 13482 21615 1119 264 6172 65192 1985 429 23045 678 1614 14324 504 14309 1402 3055 817
    2550 3950 13 5737 44439 68809 220 19 15257 10272 2022 30306 8063 30285 38763 817 220 18 17
    15257 3409 448 817 4351 5452 323 15470 5029 11 14376 4680 42872 553 17267 220 18 13 20 87
    7707 311 220 16 21 15257 19057 1459 1393 46895 13403 13 5737 291 65489 6529 14035 15504 1376
    19083 6500 15804 3941 3239 14629 11 323 74654 77178 24993 11 11830 1740 11 4492 72 3825 52
    11 323 32147 4155 50773 1137 7949 28439 4938 4778 10188 3077 323 10001 7050 31015 13 220
  ) |> Enum.map(&String.to_integer/1)

  @doc """
  Returns the HuggingFace repo ID for a shorthand model size (`"8b"`, `"14b"`, `"32b"`).
  """
  def repo_id_for(size) do
    case Map.fetch(@default_repos, String.downcase(to_string(size))) do
      {:ok, repo} ->
        repo

      :error ->
        raise ArgumentError, "unsupported model size #{inspect(size)}; expected 8b, 14b, or 32b"
    end
  end

  @doc """
  Returns deterministic real Qwen3 token IDs for `:parity` (30 tokens) or
  an exact benchmark prompt length (e.g. `128`, `512`).
  """
  def prompt_token_ids(:parity) do
    @prompt_prefix_ids ++ @parity_question_ids ++ @prompt_suffix_ids
  end

  def prompt_token_ids(target_len) when is_integer(target_len) and target_len > 0 do
    fixed_len =
      length(@prompt_prefix_ids) + length(@bench_question_ids) + length(@prompt_suffix_ids)

    cond do
      target_len == length(prompt_token_ids(:parity)) ->
        prompt_token_ids(:parity)

      target_len >= fixed_len ->
        need = target_len - fixed_len
        ctx_len = length(@bench_context_ids)
        reps = div(need, ctx_len) + 2

        body =
          @bench_context_ids
          |> List.duplicate(reps)
          |> List.flatten()
          |> Enum.take(need)

        @prompt_prefix_ids ++ body ++ @bench_question_ids ++ @prompt_suffix_ids

      true ->
        base = prompt_token_ids(:parity)

        if target_len <= length(base) do
          Enum.take(base, target_len)
        else
          need =
            target_len - length(@prompt_prefix_ids) - length(@parity_question_ids) -
              length(@prompt_suffix_ids)

          body = Enum.take(@bench_context_ids, need)
          @prompt_prefix_ids ++ body ++ @parity_question_ids ++ @prompt_suffix_ids
        end
    end
  end

  def prompt_token_ids(other) do
    raise ArgumentError,
          "prompt_token_ids expects :parity or a positive integer, got #{inspect(other)}"
  end

  @doc """
  Resolves a cached HuggingFace snapshot directory via `--model-dir`, `HF_HUB_CACHE`,
  `HF_HOME`, or `~/.cache/huggingface/hub`.
  """
  def resolve_hf_model_dir!(repo_id, opts \\ []) do
    case Keyword.get(opts, :model_dir) do
      dir when is_binary(dir) and dir != "" ->
        expanded = Path.expand(dir)

        if File.dir?(expanded) do
          expanded
        else
          raise File.Error, reason: :enoent, action: "open model directory", path: expanded
        end

      _ ->
        hub_dir = hf_hub_cache_dir()
        repo_dir = Path.join(hub_dir, "models--" <> String.replace(repo_id, "/", "--"))
        ref_file = Path.join([repo_dir, "refs", "main"])
        snaps_dir = Path.join(repo_dir, "snapshots")

        cond do
          File.regular?(ref_file) ->
            rev = ref_file |> File.read!() |> String.trim()
            snap = Path.join(snaps_dir, rev)

            if File.dir?(snap),
              do: snap,
              else: latest_snapshot!(snaps_dir, repo_id)

          File.dir?(snaps_dir) ->
            latest_snapshot!(snaps_dir, repo_id)

          true ->
            raise "HF checkpoint #{repo_id} not found under #{hub_dir}; pass --model-dir or set HF_HOME"
        end
    end
  end

  defp hf_hub_cache_dir do
    cond do
      is_binary(System.get_env("HF_HUB_CACHE")) and System.get_env("HF_HUB_CACHE") != "" ->
        Path.expand(System.get_env("HF_HUB_CACHE"))

      is_binary(System.get_env("HF_HOME")) and System.get_env("HF_HOME") != "" ->
        Path.join(Path.expand(System.get_env("HF_HOME")), "hub")

      true ->
        Path.expand("~/.cache/huggingface/hub")
    end
  end

  defp latest_snapshot!(snaps_dir, repo_id) do
    case File.ls(snaps_dir) do
      {:ok, entries} ->
        entries
        |> Enum.map(&Path.join(snaps_dir, &1))
        |> Enum.filter(&File.dir?/1)
        |> Enum.sort()
        |> List.last()
        |> case do
          nil -> raise "No snapshot directories found for #{repo_id} under #{snaps_dir}"
          dir -> dir
        end

      {:error, reason} ->
        raise "Failed to list snapshots for #{repo_id} under #{snaps_dir}: #{inspect(reason)}"
    end
  end

  # OTP :json.decode/1 decodes JSON `null` as `:null` (truthy in Elixir).
  defp json_get(map, key, default \\ nil) when is_map(map) do
    case Map.get(map, key) do
      nil -> default
      :null -> default
      val -> val
    end
  end

  @doc """
  Reads and normalizes `config.json` from a Qwen3 safetensors checkpoint directory.
  """
  def read_config!(model_dir) do
    raw = model_dir |> Path.join("config.json") |> File.read!() |> :json.decode()

    hidden_size = Map.fetch!(raw, "hidden_size")
    num_attention_heads = Map.fetch!(raw, "num_attention_heads")
    num_key_value_heads = json_get(raw, "num_key_value_heads", num_attention_heads)
    head_dim = json_get(raw, "head_dim", div(hidden_size, num_attention_heads))

    rope_params =
      case json_get(raw, "rope_parameters") do
        m when is_map(m) -> m
        _ -> %{}
      end

    rope_theta =
      json_get(raw, "rope_theta") ||
        json_get(rope_params, "rope_theta") ||
        1_000_000.0

    quant =
      case json_get(raw, "quantization") || json_get(raw, "quantization_config") do
        m when is_map(m) -> m
        _ -> %{}
      end

    %{
      model_type: json_get(raw, "model_type", "qwen3"),
      hidden_size: hidden_size,
      intermediate_size: Map.fetch!(raw, "intermediate_size"),
      num_hidden_layers: Map.fetch!(raw, "num_hidden_layers"),
      num_attention_heads: num_attention_heads,
      num_key_value_heads: num_key_value_heads,
      head_dim: head_dim,
      q_dim: num_attention_heads * head_dim,
      kv_dim: num_key_value_heads * head_dim,
      rms_norm_eps: json_get(raw, "rms_norm_eps", 1.0e-6) * 1.0,
      rope_theta: rope_theta * 1.0,
      vocab_size: Map.fetch!(raw, "vocab_size"),
      tie_word_embeddings: json_get(raw, "tie_word_embeddings", false) == true,
      bits: json_get(quant, "bits", 4),
      group_size: json_get(quant, "group_size", 64)
    }
  end

  @doc """
  Opens and indexes all safetensors headers in `model_dir` without reading tensor payloads.
  """
  def open!(model_dir) do
    index_path = Path.join(model_dir, "model.safetensors.index.json")
    single_path = Path.join(model_dir, "model.safetensors")

    shard_paths =
      cond do
        File.regular?(index_path) ->
          index = index_path |> File.read!() |> :json.decode()

          index
          |> Map.fetch!("weight_map")
          |> Map.values()
          |> Enum.uniq()
          |> Enum.sort()
          |> Enum.map(&Path.join(model_dir, &1))

        File.regular?(single_path) ->
          [single_path]

        true ->
          raise "No model.safetensors or model.safetensors.index.json found in #{model_dir}"
      end

    {entries, total_bytes} =
      Enum.reduce(shard_paths, {%{}, 0}, fn shard_path, {acc_map, acc_bytes} ->
        {shard_entries, shard_bytes} = parse_shard_header!(shard_path)
        {Map.merge(acc_map, shard_entries), acc_bytes + shard_bytes}
      end)

    %{
      model_dir: model_dir,
      shard_paths: shard_paths,
      entries: entries,
      total_bytes: total_bytes
    }
  end

  defp parse_shard_header!(shard_path) do
    {:ok, fd} = :file.open(shard_path, [:read, :raw, :binary])

    try do
      {:ok, <<header_len::little-unsigned-64>>} = pread_exact!(fd, 0, 8, shard_path)
      {:ok, header_bin} = pread_exact!(fd, 8, header_len, shard_path)
      data_base = 8 + header_len
      header = :json.decode(header_bin)

      Enum.reduce(header, {%{}, 0}, fn
        {"__metadata__", _}, acc ->
          acc

        {key, %{"dtype" => dtype, "shape" => shape, "data_offsets" => [off_start, off_end]}},
        {acc_map, acc_bytes} ->
          if not is_integer(off_start) or not is_integer(off_end) or off_start < 0 or
               off_end < off_start do
            raise "invalid safetensors data_offsets #{inspect([off_start, off_end])} for #{key} in #{shard_path}"
          end

          byte_len = off_end - off_start

          meta = %{
            shard: shard_path,
            offset: data_base + off_start,
            byte_len: byte_len,
            dtype: dtype,
            nx_type: dtype_to_nx!(dtype),
            shape: List.to_tuple(shape)
          }

          {Map.put(acc_map, key, meta), acc_bytes + byte_len}
      end)
    after
      :file.close(fd)
    end
  end

  defp pread_exact!(fd, offset, len, label) do
    case :file.pread(fd, offset, len) do
      {:ok, bin} when byte_size(bin) == len ->
        {:ok, bin}

      {:ok, bin} ->
        raise "short read on #{label} at offset #{offset}: expected #{len} bytes, got #{byte_size(bin)}"

      :eof ->
        raise "unexpected EOF on #{label} at offset #{offset} (expected #{len} bytes)"

      {:error, reason} ->
        raise "failed to read #{label} at offset #{offset}: #{inspect(reason)}"
    end
  end

  @doc """
  Maps a safetensors dtype string directly to an Nx type tuple.
  """
  def dtype_to_nx!("U32"), do: {:u, 32}
  def dtype_to_nx!("BF16"), do: {:bf, 16}
  def dtype_to_nx!("F16"), do: {:f, 16}
  def dtype_to_nx!("F32"), do: {:f, 32}
  def dtype_to_nx!("U8"), do: {:u, 8}
  def dtype_to_nx!("I32"), do: {:s, 32}
  def dtype_to_nx!("I64"), do: {:s, 64}

  def dtype_to_nx!(other),
    do: raise(ArgumentError, "unsupported safetensors dtype #{inspect(other)}")

  @doc """
  Executes `fun.(reader)` with open raw file descriptors for all shards and closes them on exit.
  """
  def with_reader(%{shard_paths: paths, entries: entries} = store, fun)
      when is_function(fun, 1) do
    fds = open_shards_safe!(paths, %{})

    try do
      fun.(%{store: store, entries: entries, fds: fds})
    after
      Enum.each(fds, fn {_path, fd} -> :file.close(fd) end)
    end
  end

  defp open_shards_safe!([], acc), do: acc

  defp open_shards_safe!([path | rest], acc) do
    case :file.open(path, [:read, :raw, :binary]) do
      {:ok, fd} ->
        open_shards_safe!(rest, Map.put(acc, path, fd))

      {:error, reason} ->
        Enum.each(acc, fn {_p, open_fd} -> :file.close(open_fd) end)
        raise File.Error, reason: reason, action: "open safetensors shard", path: path
    end
  end

  @doc """
  Reads a tensor's raw binary, Nx type, and shape tuple from an open reader.
  """
  def read_raw!(%{entries: entries, fds: fds}, key) do
    meta = Map.fetch!(entries, key)
    fd = Map.fetch!(fds, meta.shard)
    {:ok, bin} = pread_exact!(fd, meta.offset, meta.byte_len, "#{meta.shard}:#{key}")
    {bin, meta.nx_type, meta.shape}
  end

  @doc """
  Loads a single tensor directly onto `backend` with zero intermediate dtype conversion.
  """
  def load_tensor!(reader, key, backend) do
    {bin, nx_type, shape} = read_raw!(reader, key)

    bin
    |> Nx.from_binary(nx_type)
    |> Nx.reshape(shape)
    |> Nx.backend_transfer(backend)
  end

  @doc """
  Loads a single tensor directly onto `backend` using `Nx.from_binary/3`.
  """
  def load_tensor_direct!(reader, key, backend) do
    {bin, nx_type, shape} = read_raw!(reader, key)

    bin
    |> Nx.from_binary(nx_type, backend: backend)
    |> Nx.reshape(shape)
  end

  @doc """
  Loads a group-wise affine quantized linear weight as a device-resident `%QuantizedWeight{}`.
  """
  def load_quantized_weight!(reader, prefix, cfg, backend) do
    packed = load_tensor!(reader, prefix <> ".weight", backend)
    scales = load_tensor!(reader, prefix <> ".scales", backend)
    biases = load_tensor!(reader, prefix <> ".biases", backend)

    quant_new(packed, scales, biases, cfg)
  end

  @doc """
  Loads multiple quantized projections concatenated along axis 0 at the binary level so
  the resulting `%QuantizedWeight{}` runs as a single matmul with zero extra GPU allocation.
  """
  def load_fused_projs!(reader, prefixes, cfg, backend) when is_list(prefixes) do
    packed = load_axis0_concat_many!(reader, Enum.map(prefixes, &(&1 <> ".weight")), backend)
    scales = load_axis0_concat_many!(reader, Enum.map(prefixes, &(&1 <> ".scales")), backend)
    biases = load_axis0_concat_many!(reader, Enum.map(prefixes, &(&1 <> ".biases")), backend)

    quant_new(packed, scales, biases, cfg)
  end

  defp quant_new(packed, scales, biases, cfg) do
    apply(DarkFlameMaster.Quantization, :new, [
      packed,
      scales,
      biases,
      [bits: cfg.bits, group_size: cfg.group_size, mode: :affine]
    ])
  end

  defp load_axis0_concat_many!(reader, [first | rest], backend) do
    {bin0, type0, {n0, cols0}} = read_raw!(reader, first)

    {bins_rev, total_n} =
      Enum.reduce(rest, {[bin0], n0}, fn key, {acc_bins, acc_n} ->
        {bin, type, {n, cols}} = read_raw!(reader, key)

        if type != type0 or cols != cols0 do
          raise ArgumentError,
                "mismatched fused projection tensor #{key} ({#{n}, #{cols}} #{inspect(type)}) " <>
                  "vs #{first} ({#{n0}, #{cols0}} #{inspect(type0)})"
        end

        {[bin | acc_bins], acc_n + n}
      end)

    bins_rev
    |> Enum.reverse()
    |> IO.iodata_to_binary()
    |> Nx.from_binary(type0)
    |> Nx.reshape({total_n, cols0})
    |> Nx.backend_transfer(backend)
  end

  @doc """
  Loads a full Qwen3 4-bit checkpoint into device-resident flat tuples ready for DFM execution.
  """
  def load_qwen3!(model_dir, opts \\ []) do
    backend = Keyword.get(opts, :backend, {DarkFlameMaster.Backend, device: :gpu})
    t0 = System.monotonic_time(:microsecond)

    cfg = read_config!(model_dir)
    store = open!(model_dir)

    embed_bytes =
      ["model.embed_tokens.weight", "model.embed_tokens.scales", "model.embed_tokens.biases"]
      |> Enum.reduce(0, fn k, acc ->
        case Map.get(store.entries, k) do
          nil -> acc
          meta -> acc + meta.byte_len
        end
      end)

    embed_row_bytes = div(embed_bytes, cfg.vocab_size)

    decode_weight_bytes =
      if cfg.tie_word_embeddings do
        store.total_bytes + embed_row_bytes
      else
        store.total_bytes - embed_bytes + embed_row_bytes
      end

    model =
      with_reader(store, fn reader ->
        embed_packed = load_tensor!(reader, "model.embed_tokens.weight", backend)
        embed_scales = load_tensor!(reader, "model.embed_tokens.scales", backend)
        embed_biases = load_tensor!(reader, "model.embed_tokens.biases", backend)

        layers =
          for idx <- 0..(cfg.num_hidden_layers - 1) do
            p = "model.layers.#{idx}"

            input_norm = load_tensor!(reader, "#{p}.input_layernorm.weight", backend)

            w_qkv =
              load_fused_projs!(
                reader,
                ["#{p}.self_attn.q_proj", "#{p}.self_attn.k_proj", "#{p}.self_attn.v_proj"],
                cfg,
                backend
              )

            q_norm = load_tensor!(reader, "#{p}.self_attn.q_norm.weight", backend)
            k_norm = load_tensor!(reader, "#{p}.self_attn.k_norm.weight", backend)
            w_o = load_quantized_weight!(reader, "#{p}.self_attn.o_proj", cfg, backend)
            post_norm = load_tensor!(reader, "#{p}.post_attention_layernorm.weight", backend)

            w_gate_up =
              load_fused_projs!(
                reader,
                ["#{p}.mlp.gate_proj", "#{p}.mlp.up_proj"],
                cfg,
                backend
              )

            w_down = load_quantized_weight!(reader, "#{p}.mlp.down_proj", cfg, backend)

            {input_norm, w_qkv, q_norm, k_norm, w_o, post_norm, w_gate_up, w_down}
          end

        final_norm = load_tensor!(reader, "model.norm.weight", backend)

        lm_head =
          if cfg.tie_word_embeddings do
            quant_new(embed_packed, embed_scales, embed_biases, cfg)
          else
            load_quantized_weight!(reader, "lm_head", cfg, backend)
          end

        %{
          config: cfg,
          embed: {embed_packed, embed_scales, embed_biases},
          layers: layers,
          final_norm: final_norm,
          lm_head: lm_head,
          weight_bytes: store.total_bytes,
          decode_weight_bytes: decode_weight_bytes
        }
      end)

    t1 = System.monotonic_time(:microsecond)
    Map.put(model, :load_ms, (t1 - t0) / 1000.0)
  end

  @doc """
  Loads an ID-to-token decoder table from `tokenizer.json` for pure-Elixir UTF-8 decoding.
  """
  def load_decoder!(model_dir) do
    tok = model_dir |> Path.join("tokenizer.json") |> File.read!() |> :json.decode()

    vocab =
      tok
      |> get_in(["model", "vocab"])
      |> Map.new(fn {piece, id} -> {id, piece} end)

    added =
      tok
      |> json_get("added_tokens", [])
      |> Map.new(fn %{"id" => id, "content" => content} -> {id, {:special, content}} end)

    %{id_to_token: Map.merge(vocab, added), byte_decoder: gpt2_byte_decoder()}
  end

  @doc """
  Decodes a list of Qwen3 token IDs into a valid UTF-8 string using `tokenizer.json`.
  """
  def decode_tokens(%{id_to_token: table, byte_decoder: bdec}, token_ids)
      when is_list(token_ids) do
    token_ids
    |> Enum.map(fn id ->
      case Map.get(table, id) do
        nil -> ""
        {:special, text} -> text
        piece -> decode_gpt2_bytes(piece, bdec)
      end
    end)
    |> IO.iodata_to_binary()
    |> sanitize_utf8()
  end

  defp decode_gpt2_bytes(piece, bdec) do
    for cp <- String.to_charlist(piece), into: <<>> do
      case Map.get(bdec, cp) do
        nil -> <<cp::utf8>>
        byte -> <<byte>>
      end
    end
  end

  defp sanitize_utf8(bin) when is_binary(bin) do
    if String.valid?(bin) do
      bin
    else
      do_sanitize_utf8(bin, [])
      |> Enum.reverse()
      |> IO.iodata_to_binary()
    end
  end

  defp do_sanitize_utf8(<<>>, acc), do: acc

  defp do_sanitize_utf8(<<cp::utf8, rest::binary>>, acc) do
    do_sanitize_utf8(rest, [<<cp::utf8>> | acc])
  end

  defp do_sanitize_utf8(<<_bad, rest::binary>>, acc) do
    do_sanitize_utf8(rest, [<<0xEF, 0xBF, 0xBD>> | acc])
  end

  # Standard GPT-2 / Qwen ByteLevel unicode-to-byte inverse map.
  defp gpt2_byte_decoder do
    direct =
      Enum.to_list(?!..?~) ++ Enum.to_list(0xA1..0xAC) ++ Enum.to_list(0xAE..0xFF)

    direct_set = MapSet.new(direct)

    {_, pairs} =
      Enum.reduce(0..255, {0, []}, fn b, {n, acc} ->
        if MapSet.member?(direct_set, b) do
          {n, [{b, b} | acc]}
        else
          {n + 1, [{256 + n, b} | acc]}
        end
      end)

    Map.new(pairs)
  end
end
