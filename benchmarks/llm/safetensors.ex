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
        real_dir = canonical_real_path!(dir)

        if File.dir?(real_dir) do
          real_dir
        else
          raise File.Error, reason: :enotdir, action: "open model directory", path: real_dir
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
              do: canonical_real_path!(snap),
              else: canonical_real_path!(latest_snapshot!(snaps_dir, repo_id))

          File.dir?(snaps_dir) ->
            canonical_real_path!(latest_snapshot!(snaps_dir, repo_id))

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

  @max_index_bytes 64 * 1024 * 1024

  @doc """
  Opens and indexes all safetensors headers in `model_dir` without reading tensor payloads.
  """
  def open!(model_dir) do
    real_model_dir = canonical_real_path!(model_dir)
    hf_blob_roots = hf_snapshot_blob_roots(real_model_dir)
    index_path = Path.join(real_model_dir, "model.safetensors.index.json")
    single_path = Path.join(real_model_dir, "model.safetensors")

    {shard_specs, weight_map_by_shard} =
      cond do
        match?({:ok, _}, :file.read_link_info(index_path)) ->
          {_idx_path, real_index} =
            validate_shard_location!(real_model_dir, hf_blob_roots, index_path, index_path)

          index =
            real_index
            |> read_bounded_file!(index_path, @max_index_bytes)
            |> decode_json_strict_unique!(index_path)

          if not is_map(index) do
            raise ArgumentError, "safetensors index in #{index_path} must be a JSON object"
          end

          weight_map =
            case Map.fetch(index, "weight_map") do
              {:ok, wm} when is_map(wm) and map_size(wm) > 0 ->
                wm

              _ ->
                raise ArgumentError,
                      "safetensors index in #{index_path} must contain a non-empty weight_map object"
            end

          {by_shard, shard_map} =
            Enum.reduce(weight_map, {%{}, %{}}, fn {tensor_key, shard_rel}, {by_s, s_map} ->
              unless is_binary(tensor_key) and byte_size(tensor_key) > 0 do
                raise ArgumentError,
                      "invalid weight_map tensor key #{inspect(tensor_key)} in #{index_path}"
              end

              {shard_path, real_shard} =
                case Map.fetch(s_map, shard_rel) do
                  {:ok, resolved} ->
                    resolved

                  :error ->
                    safe_index_shard_path!(real_model_dir, hf_blob_roots, shard_rel, index_path)
                end

              updated_by_s =
                Map.update(
                  by_s,
                  shard_path,
                  MapSet.new([tensor_key]),
                  &MapSet.put(&1, tensor_key)
                )

              {updated_by_s, Map.put(s_map, shard_rel, {shard_path, real_shard})}
            end)

          specs =
            shard_map
            |> Map.values()
            |> Enum.uniq_by(&elem(&1, 0))
            |> Enum.sort_by(&elem(&1, 0))

          {specs, by_shard}

        File.exists?(single_path) ->
          spec =
            validate_shard_location!(real_model_dir, hf_blob_roots, single_path, single_path)

          {[spec], nil}

        true ->
          raise "No model.safetensors or model.safetensors.index.json found in #{model_dir}"
      end

    {entries, total_bytes, shard_stats} =
      Enum.reduce(shard_specs, {%{}, 0, %{}}, fn {shard_path, real_shard},
                                                 {acc_map, acc_bytes, acc_stats} ->
        {shard_entries, shard_bytes, shard_stat} = parse_shard_header!(shard_path, real_shard)

        if weight_map_by_shard != nil do
          expected_keys = Map.fetch!(weight_map_by_shard, shard_path)
          actual_keys = shard_entries |> Map.keys() |> MapSet.new()

          if actual_keys != expected_keys do
            missing =
              MapSet.difference(expected_keys, actual_keys) |> MapSet.to_list() |> Enum.sort()

            extra =
              MapSet.difference(actual_keys, expected_keys) |> MapSet.to_list() |> Enum.sort()

            raise ArgumentError,
                  "safetensors weight_map mismatch for #{shard_path}: " <>
                    "missing=#{inspect(Enum.take(missing, 4))}, unexpected=#{inspect(Enum.take(extra, 4))}"
          end
        end

        merged =
          Enum.reduce(shard_entries, acc_map, fn {key, meta}, map ->
            if Map.has_key?(map, key) do
              raise "duplicate safetensors tensor key #{inspect(key)} across shards (#{meta.shard})"
            end

            Map.put(map, key, meta)
          end)

        {merged, acc_bytes + shard_bytes, Map.put(acc_stats, shard_path, shard_stat)}
      end)

    %{
      model_dir: model_dir,
      shard_paths: Enum.map(shard_specs, &elem(&1, 0)),
      real_shard_paths: Map.new(shard_specs),
      shard_stats: shard_stats,
      entries: entries,
      total_bytes: total_bytes
    }
  end

  @max_header_bytes 256 * 1024 * 1024
  @max_symlink_hops 32

  defp read_bounded_file!(real_path, display_path, max_bytes) do
    case File.stat(real_path) do
      {:ok, %File.Stat{type: :regular, size: size}} when size > max_bytes ->
        raise ArgumentError,
              "safetensors index #{display_path} size #{size} exceeds maximum allowed #{max_bytes} bytes"

      {:ok, %File.Stat{type: :regular}} ->
        :ok

      {:ok, %File.Stat{type: other}} ->
        raise ArgumentError,
              "safetensors index #{display_path} must be a regular file, got #{inspect(other)}"

      {:error, reason} ->
        raise File.Error, reason: reason, action: "stat safetensors index", path: real_path
    end

    case :file.open(real_path, [:read, :raw, :binary]) do
      {:ok, fd} ->
        try do
          case :file.read(fd, max_bytes + 1) do
            {:ok, bin} when byte_size(bin) > max_bytes ->
              raise ArgumentError,
                    "safetensors index #{display_path} exceeds maximum allowed #{max_bytes} bytes"

            {:ok, bin} ->
              bin

            :eof ->
              <<>>

            {:error, reason} ->
              raise File.Error, reason: reason, action: "read safetensors index", path: real_path
          end
        after
          :file.close(fd)
        end

      {:error, reason} ->
        raise File.Error, reason: reason, action: "open safetensors index", path: real_path
    end
  end

  defp canonical_real_path!(path) do
    {base_segs, tail_segs} =
      cond do
        path == "~" ->
          [_root | home_segs] = Path.split(System.user_home!())
          {home_segs, []}

        String.starts_with?(path, "~/") ->
          [_root | home_segs] = Path.split(System.user_home!())
          [_tilde | rest] = Path.split(path)
          {home_segs, rest}

        Path.type(path) == :absolute ->
          [_root | segs] = Path.split(path)
          {[], segs}

        true ->
          [_root | cwd_segs] = Path.split(File.cwd!())
          {cwd_segs, Path.split(path)}
      end

    resolve_components!("/", base_segs ++ tail_segs, @max_symlink_hops)
  end

  defp canonical_real_path_if_dir(path) do
    if File.dir?(path) do
      canonical_real_path!(path)
    else
      nil
    end
  end

  defp resolve_components!(acc, [], _hops_left), do: acc

  defp resolve_components!(acc, [seg | rest], hops_left) when seg in ["", "."] do
    resolve_components!(acc, rest, hops_left)
  end

  defp resolve_components!(acc, [".." | rest], hops_left) do
    resolve_components!(Path.dirname(acc), rest, hops_left)
  end

  defp resolve_components!(acc, [seg | rest], hops_left) do
    candidate = Path.join(acc, seg)

    case :file.read_link_info(candidate) do
      {:ok, elem_info} when elem(elem_info, 2) == :symlink ->
        if hops_left <= 0 do
          raise ArgumentError, "symlink loop resolving safetensors path #{candidate}"
        end

        case File.read_link(candidate) do
          {:ok, target} ->
            target_segs = Path.split(target)

            if Path.type(target) == :absolute do
              [_root | abs_segs] = target_segs
              resolve_components!("/", abs_segs ++ rest, hops_left - 1)
            else
              resolve_components!(acc, target_segs ++ rest, hops_left - 1)
            end

          {:error, reason} ->
            raise File.Error,
              reason: reason,
              action: "resolve safetensors symlink",
              path: candidate
        end

      {:ok, _info} ->
        resolve_components!(candidate, rest, hops_left)

      {:error, reason} ->
        raise File.Error, reason: reason, action: "resolve safetensors path", path: candidate
    end
  end

  defp path_within_dir?(path, dir) do
    prefix = if String.ends_with?(dir, "/"), do: dir, else: dir <> "/"
    String.starts_with?(path, prefix)
  end

  defp hf_snapshot_blob_roots(real_model_dir) do
    case find_hf_snapshot_repo_dir(real_model_dir) do
      nil ->
        []

      repo_dir ->
        repo_blobs =
          case canonical_real_path_if_dir(Path.join(repo_dir, "blobs")) do
            real_blobs when is_binary(real_blobs) ->
              if path_within_dir?(real_blobs, repo_dir), do: [real_blobs], else: []

            _ ->
              []
          end

        hub_dir = Path.dirname(repo_dir)

        hub_blobs =
          if hub_dir != "/" do
            case canonical_real_path_if_dir(Path.join(hub_dir, "blobs")) do
              real_hb when is_binary(real_hb) ->
                if path_within_dir?(real_hb, hub_dir), do: [real_hb], else: []

              _ ->
                []
            end
          else
            []
          end

        Enum.uniq(repo_blobs ++ hub_blobs)
    end
  end

  defp find_hf_snapshot_repo_dir(dir) do
    parent = Path.dirname(dir)

    cond do
      parent == dir ->
        nil

      Path.basename(parent) == "snapshots" ->
        repo_dir = Path.dirname(parent)

        if repo_dir != parent and String.starts_with?(Path.basename(repo_dir), "models--") do
          repo_dir
        else
          find_hf_snapshot_repo_dir(parent)
        end

      true ->
        find_hf_snapshot_repo_dir(parent)
    end
  end

  defp safe_index_shard_path!(real_model_dir, hf_blob_roots, shard_rel, index_path) do
    unless is_binary(shard_rel) and byte_size(shard_rel) > 0 do
      raise ArgumentError,
            "invalid weight_map shard entry #{inspect(shard_rel)} in #{index_path}"
    end

    if String.contains?(shard_rel, <<0>>) or String.contains?(shard_rel, "\\") or
         Path.type(shard_rel) != :relative do
      raise ArgumentError,
            "unsafe weight_map shard path #{inspect(shard_rel)} in #{index_path}"
    end

    segments = Path.split(shard_rel)

    if Enum.any?(segments, &(&1 in ["..", "."])) do
      raise ArgumentError,
            "weight_map shard path #{inspect(shard_rel)} escapes model directory in #{index_path}"
    end

    shard_path = Path.join(real_model_dir, shard_rel)
    validate_shard_location!(real_model_dir, hf_blob_roots, shard_path, index_path)
  end

  defp validate_shard_location!(real_model_dir, hf_blob_roots, shard_path, origin_label) do
    lstat_type =
      case :file.read_link_info(shard_path) do
        {:ok, info} ->
          elem(info, 2)

        {:error, reason} ->
          raise File.Error, reason: reason, action: "stat safetensors shard", path: shard_path
      end

    real_shard = canonical_real_path!(shard_path)

    case lstat_type do
      :regular ->
        unless path_within_dir?(real_shard, real_model_dir) do
          raise ArgumentError,
                "safetensors shard path #{inspect(shard_path)} escapes model directory in #{origin_label}"
        end

        {shard_path, real_shard}

      :symlink ->
        if hf_blob_roots == [] do
          raise ArgumentError,
                "symlink safetensors shard #{inspect(shard_path)} is not allowed in #{origin_label}"
        end

        unless Enum.any?(hf_blob_roots, &path_within_dir?(real_shard, &1)) do
          raise ArgumentError,
                "symlink safetensors shard #{inspect(shard_path)} escapes HF cache blobs in #{origin_label}"
        end

        {shard_path, real_shard}

      other ->
        raise ArgumentError,
              "invalid safetensors shard #{inspect(shard_path)} (type=#{inspect(other)})"
    end
  end

  defp decode_json_strict_unique!(bin, shard_path) do
    decoders = %{
      object_start: fn _ -> %{} end,
      object_push: fn k, v, acc ->
        if Map.has_key?(acc, k) do
          throw({:duplicate_key, k})
        else
          Map.put(acc, k, v)
        end
      end,
      object_finish: fn acc, old -> {acc, old} end
    }

    try do
      case :json.decode(bin, :ok, decoders) do
        {decoded, :ok, ""} ->
          decoded

        _ ->
          raise ArgumentError, "malformed JSON with trailing data in #{shard_path}"
      end
    catch
      :throw, {:duplicate_key, key} ->
        raise "duplicate safetensors header key #{inspect(key)} in #{shard_path}"

      :error, reason ->
        raise ArgumentError, "malformed JSON in #{shard_path}: #{inspect(reason)}"
    end
  end

  defp shard_fingerprint!(path, label) do
    case File.lstat(path, time: :posix) do
      {:ok,
       %File.Stat{
         type: :regular,
         major_device: dev,
         inode: ino,
         size: size,
         mtime: mtime,
         ctime: ctime
       }}
      when is_integer(size) and size >= 8 ->
        {dev, ino, size, mtime, ctime}

      {:ok, %File.Stat{type: type, size: size}} ->
        raise "invalid safetensors shard #{label} (type=#{inspect(type)}, size=#{inspect(size)})"

      {:error, reason} ->
        raise File.Error, reason: reason, action: "stat safetensors shard", path: path
    end
  end

  defp verify_shard_stat!(_path, nil, _label), do: :ok

  defp verify_shard_stat!(path, expected_stat, label) do
    actual = shard_fingerprint!(path, label)

    if actual != expected_stat do
      raise RuntimeError,
            "safetensors shard #{label} changed on disk since header parse " <>
              "(expected #{inspect(expected_stat)}, got #{inspect(actual)})"
    end

    :ok
  end

  defp verify_metas_stats!(metas) do
    metas
    |> Enum.uniq_by(fn meta -> {Map.get(meta, :real_path, meta.shard), Map.get(meta, :stat)} end)
    |> Enum.each(fn meta ->
      verify_shard_stat!(Map.get(meta, :real_path, meta.shard), Map.get(meta, :stat), meta.shard)
    end)
  end

  defp parse_shard_header!(shard_path, real_path) do
    {_dev, _ino, file_size, _mtime, _ctime} =
      shard_stat = shard_fingerprint!(real_path, shard_path)

    {:ok, fd} = :file.open(real_path, [:read, :raw, :binary])

    try do
      {:ok, <<header_len::little-unsigned-64>>} = pread_exact!(fd, 0, 8, shard_path)

      if header_len == 0 or header_len > @max_header_bytes or header_len > file_size - 8 do
        raise "invalid safetensors header length #{header_len} for #{shard_path} (file_size=#{file_size})"
      end

      {:ok, header_bin} = pread_exact!(fd, 8, header_len, shard_path)
      data_base = 8 + header_len
      header = decode_json_strict_unique!(header_bin, shard_path)

      if not is_map(header) do
        raise "safetensors header in #{shard_path} must be a JSON object"
      end

      {entries, total_bytes, intervals} =
        Enum.reduce(header, {%{}, 0, []}, fn
          {"__metadata__", meta_val}, acc ->
            unless is_map(meta_val) and
                     Enum.all?(meta_val, fn {k, v} -> is_binary(k) and is_binary(v) end) do
              raise ArgumentError,
                    "invalid safetensors __metadata__ object in #{shard_path}: #{inspect(meta_val)}"
            end

            acc

          {key, %{"dtype" => dtype, "shape" => shape, "data_offsets" => [off_start, off_end]}},
          {acc_map, acc_bytes, acc_intervals} ->
            if not is_integer(off_start) or not is_integer(off_end) or off_start < 0 or
                 off_end < off_start do
              raise "invalid safetensors data_offsets #{inspect([off_start, off_end])} for #{key} in #{shard_path}"
            end

            if not is_list(shape) or not Enum.all?(shape, &(is_integer(&1) and &1 >= 0)) do
              raise "invalid safetensors shape #{inspect(shape)} for #{key} in #{shard_path}"
            end

            if data_base + off_end > file_size do
              raise "safetensors tensor #{key} end offset #{data_base + off_end} exceeds file size #{file_size} in #{shard_path}"
            end

            nx_type = dtype_to_nx!(dtype)
            elem_bytes = dtype_byte_width!(dtype)
            elem_count = Enum.reduce(shape, 1, &*/2)
            expected_bytes = elem_count * elem_bytes
            byte_len = off_end - off_start

            if byte_len != expected_bytes do
              raise "safetensors byte length mismatch for #{key} in #{shard_path}: " <>
                      "offsets span #{byte_len} bytes, expected #{expected_bytes} for shape #{inspect(shape)} dtype #{dtype}"
            end

            meta = %{
              shard: shard_path,
              real_path: real_path,
              stat: shard_stat,
              offset: data_base + off_start,
              byte_len: byte_len,
              dtype: dtype,
              nx_type: nx_type,
              shape: List.to_tuple(shape)
            }

            {Map.put(acc_map, key, meta), acc_bytes + byte_len,
             [{off_start, off_end, key} | acc_intervals]}

          {key, other}, _acc ->
            raise "malformed safetensors header entry for #{inspect(key)} in #{shard_path}: #{inspect(other)}"
        end)

      validate_contiguous_coverage!(intervals, file_size - data_base, shard_path)
      verify_shard_stat!(real_path, shard_stat, shard_path)
      {entries, total_bytes, shard_stat}
    after
      :file.close(fd)
    end
  end

  defp validate_contiguous_coverage!(intervals, data_size, shard_path) do
    {end_cursor, last_key} =
      intervals
      |> Enum.sort()
      |> Enum.reduce({0, nil}, fn {cur_s, cur_e, cur_k}, {cursor, prev_k} ->
        cond do
          cur_s < cursor ->
            raise ArgumentError,
                  "overlapping safetensors data_offsets between #{inspect(prev_k)} and #{inspect(cur_k)} in #{shard_path}"

          cur_s > cursor ->
            raise ArgumentError,
                  "gap in safetensors data_offsets before #{inspect(cur_k)} (expected #{cursor}, got #{cur_s}) in #{shard_path}"

          true ->
            {cur_e, cur_k}
        end
      end)

    if end_cursor != data_size do
      raise ArgumentError,
            "trailing bytes in safetensors shard #{shard_path}: payload covered #{end_cursor} bytes (last=#{inspect(last_key)}), file data size is #{data_size}"
    end

    :ok
  end

  defp pread_exact!(_fd, _offset, 0, _label), do: {:ok, <<>>}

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
  def dtype_to_nx!("I8"), do: {:s, 8}
  def dtype_to_nx!("I16"), do: {:s, 16}
  def dtype_to_nx!("U16"), do: {:u, 16}
  def dtype_to_nx!("I32"), do: {:s, 32}
  def dtype_to_nx!("I64"), do: {:s, 64}
  def dtype_to_nx!("U64"), do: {:u, 64}
  def dtype_to_nx!("F64"), do: {:f, 64}

  def dtype_to_nx!(other),
    do: raise(ArgumentError, "unsupported safetensors dtype #{inspect(other)}")

  @doc """
  Returns the element byte width for a safetensors dtype string.
  """
  def dtype_byte_width!("U8"), do: 1
  def dtype_byte_width!("I8"), do: 1
  def dtype_byte_width!("BF16"), do: 2
  def dtype_byte_width!("F16"), do: 2
  def dtype_byte_width!("I16"), do: 2
  def dtype_byte_width!("U16"), do: 2
  def dtype_byte_width!("U32"), do: 4
  def dtype_byte_width!("I32"), do: 4
  def dtype_byte_width!("F32"), do: 4
  def dtype_byte_width!("I64"), do: 8
  def dtype_byte_width!("U64"), do: 8
  def dtype_byte_width!("F64"), do: 8

  def dtype_byte_width!(other),
    do: raise(ArgumentError, "unsupported safetensors dtype #{inspect(other)}")

  @reader_gpu_tracker_key :dfm_safetensors_reader_gpu_tensors

  @doc """
  Executes `fun.(reader)` with open raw file descriptors for all shards and closes them on exit.
  """
  def with_reader(%{shard_paths: paths, entries: entries} = store, fun)
      when is_function(fun, 1) do
    real_map = Map.get(store, :real_shard_paths, %{})
    stat_map = Map.get(store, :shard_stats, %{})
    fds = open_shards_safe!(paths, real_map, stat_map, %{})
    prev_tracked = Process.put(@reader_gpu_tracker_key, [])

    try do
      res = fun.(%{store: store, entries: entries, fds: fds})

      Enum.each(paths, fn path ->
        verify_shard_stat!(Map.get(real_map, path, path), Map.get(stat_map, path), path)
      end)

      loaded = Process.get(@reader_gpu_tracker_key, [])

      if is_list(prev_tracked) do
        Process.put(@reader_gpu_tracker_key, loaded ++ prev_tracked)
      else
        Process.delete(@reader_gpu_tracker_key)
      end

      res
    rescue
      e ->
        loaded = Process.get(@reader_gpu_tracker_key, [])
        restore_reader_gpu_tracker(prev_tracked)
        deallocate_gpu_tensors(loaded)
        reraise e, __STACKTRACE__
    catch
      kind, reason ->
        loaded = Process.get(@reader_gpu_tracker_key, [])
        restore_reader_gpu_tracker(prev_tracked)
        deallocate_gpu_tensors(loaded)
        :erlang.raise(kind, reason, __STACKTRACE__)
    after
      Enum.each(fds, fn {_path, fd} -> :file.close(fd) end)
    end
  end

  defp restore_reader_gpu_tracker(nil), do: Process.delete(@reader_gpu_tracker_key)
  defp restore_reader_gpu_tracker(prev), do: Process.put(@reader_gpu_tracker_key, prev)

  defp track_reader_gpu_tensor(
         %{__struct__: Nx.Tensor, data: %{__struct__: DarkFlameMaster.Backend, device: :gpu}} = t
       ) do
    case Process.get(@reader_gpu_tracker_key) do
      tracked when is_list(tracked) ->
        Process.put(@reader_gpu_tracker_key, [t | tracked])

      _ ->
        :ok
    end

    t
  end

  defp track_reader_gpu_tensor(other), do: other

  defp deallocate_gpu_tensors(
         %{__struct__: Nx.Tensor, data: %{__struct__: DarkFlameMaster.Backend, device: :gpu}} = t
       ) do
    _ = Nx.backend_deallocate(t)
    :ok
  end

  defp deallocate_gpu_tensors(%{__struct__: Nx.Tensor}), do: :ok

  defp deallocate_gpu_tensors(%{
         __struct__: DarkFlameMaster.QuantizedWeight,
         packed: packed,
         scales: scales,
         biases: biases
       }) do
    deallocate_gpu_tensors(packed)
    deallocate_gpu_tensors(scales)
    deallocate_gpu_tensors(biases)
  end

  defp deallocate_gpu_tensors(tuple) when is_tuple(tuple) do
    tuple |> Tuple.to_list() |> Enum.each(&deallocate_gpu_tensors/1)
  end

  defp deallocate_gpu_tensors(list) when is_list(list) do
    Enum.each(list, &deallocate_gpu_tensors/1)
  end

  defp deallocate_gpu_tensors(map) when is_map(map) and not is_struct(map) do
    Enum.each(map, fn {_k, v} -> deallocate_gpu_tensors(v) end)
  end

  defp deallocate_gpu_tensors(_), do: :ok

  defp open_shards_safe!([], _real_map, _stat_map, acc), do: acc

  defp open_shards_safe!([path | rest], real_map, stat_map, acc) do
    open_path = Map.get(real_map, path, path)
    expected_stat = Map.get(stat_map, path)

    try do
      verify_shard_stat!(open_path, expected_stat, path)
    rescue
      e ->
        Enum.each(acc, fn {_p, open_fd} -> :file.close(open_fd) end)
        reraise e, __STACKTRACE__
    end

    case :file.open(open_path, [:read, :raw, :binary]) do
      {:ok, fd} ->
        try do
          verify_shard_stat!(open_path, expected_stat, path)
        rescue
          e ->
            :file.close(fd)
            Enum.each(acc, fn {_p, open_fd} -> :file.close(open_fd) end)
            reraise e, __STACKTRACE__
        end

        open_shards_safe!(rest, real_map, stat_map, Map.put(acc, path, fd))

      {:error, reason} ->
        Enum.each(acc, fn {_p, open_fd} -> :file.close(open_fd) end)
        raise File.Error, reason: reason, action: "open safetensors shard", path: open_path
    end
  end

  @doc """
  Reads a tensor's raw binary, Nx type, and shape tuple from an open reader.
  """
  def read_raw!(%{entries: entries, fds: fds}, key) do
    meta = Map.fetch!(entries, key)
    fd = Map.fetch!(fds, meta.shard)
    {:ok, bin} = pread_exact!(fd, meta.offset, meta.byte_len, "#{meta.shard}:#{key}")
    verify_shard_stat!(Map.get(meta, :real_path, meta.shard), Map.get(meta, :stat), meta.shard)
    {bin, meta.nx_type, meta.shape}
  end

  @doc """
  Configures GPU memory/cache limits before bulk checkpoint loading (for example,
  setting a higher soft limit and `gpu_cache_limit: 0` on unified-memory machines).
  """
  def configure_gpu_memory_limits!(opts \\ []) when is_list(opts) do
    mem_limit = Keyword.get(opts, :gpu_memory_limit)
    cache_limit = Keyword.get(opts, :gpu_cache_limit)
    free_pooled? = Keyword.get(opts, :free_pooled_memory, false)

    unless is_nil(mem_limit) or
             (is_integer(mem_limit) and mem_limit >= 0 and mem_limit <= 0x7FFF_FFFF_FFFF_FFFF) do
      raise ArgumentError,
            "invalid :gpu_memory_limit: #{inspect(mem_limit)}, expected a non-negative integer or nil"
    end

    unless is_nil(cache_limit) or
             (is_integer(cache_limit) and cache_limit >= 0 and
                cache_limit <= 0x7FFF_FFFF_FFFF_FFFF) do
      raise ArgumentError,
            "invalid :gpu_cache_limit: #{inspect(cache_limit)}, expected a non-negative integer or nil"
    end

    unless is_boolean(free_pooled?) do
      raise ArgumentError,
            "invalid :free_pooled_memory: #{inspect(free_pooled?)}, expected a boolean"
    end

    gpu_ctx_opts =
      opts
      |> Keyword.put_new(:device_id, 0)
      |> Keyword.take([
        :device_id,
        :gpu_memory_mode,
        :gpu_memory_limit,
        :gpu_cache_limit,
        :pinned_staging_threshold,
        :pinned_staging_chunk_bytes
      ])

    prev_limits =
      if not is_nil(mem_limit) or not is_nil(cache_limit) do
        case DarkFlameMaster.GPU.memory_info(gpu_ctx_opts) do
          {:ok, info} ->
            {info.memory_limit, info.cache_limit}

          {:error, reason} ->
            raise RuntimeError,
                  "failed to query GPU memory info before updating limits: #{inspect(reason)}"
        end
      else
        nil
      end

    restore_prev = fn ->
      case prev_limits do
        {orig_mem, orig_cache} ->
          restore_opts = Keyword.take(gpu_ctx_opts, [:device_id, :gpu_memory_mode])

          if not is_nil(mem_limit) and is_integer(orig_mem) do
            try do
              _ = DarkFlameMaster.GPU.set_memory_limit(orig_mem, restore_opts)
            rescue
              _ -> :ok
            catch
              _, _ -> :ok
            end
          end

          if not is_nil(cache_limit) and is_integer(orig_cache) do
            try do
              _ = DarkFlameMaster.GPU.set_cache_limit(orig_cache, restore_opts)
            rescue
              _ -> :ok
            catch
              _, _ -> :ok
            end
          end

        nil ->
          :ok
      end
    end

    try do
      unless is_nil(mem_limit) do
        :ok = DarkFlameMaster.GPU.set_memory_limit(mem_limit, gpu_ctx_opts)
      end

      unless is_nil(cache_limit) do
        :ok = DarkFlameMaster.GPU.set_cache_limit(cache_limit, gpu_ctx_opts)
      end

      if free_pooled? do
        :ok = DarkFlameMaster.GPU.free_pooled_memory(gpu_ctx_opts)
      end

      :ok
    rescue
      e ->
        restore_prev.()
        reraise e, __STACKTRACE__
    catch
      kind, reason ->
        restore_prev.()
        :erlang.raise(kind, reason, __STACKTRACE__)
    end
  end

  @doc """
  Streams one or more file ranges directly into page-aligned GPU storage via
  `DarkFlameMaster.GPU.from_file_ranges!/4` without BEAM refc binary copies.
  """
  def load_ranges_to_gpu!(type, shape, ranges, opts \\ [])
      when is_tuple(shape) and is_list(ranges) and is_list(opts) do
    gpu_opts =
      opts
      |> Keyword.put_new(:alloc_mode, :persistent_weight)
      |> Keyword.take([
        :device_id,
        :alloc_mode,
        :names,
        :gpu_memory_mode,
        :gpu_memory_limit,
        :gpu_cache_limit,
        :pinned_staging_threshold,
        :pinned_staging_chunk_bytes
      ])

    type
    |> DarkFlameMaster.GPU.from_file_ranges!(shape, ranges, gpu_opts)
    |> track_reader_gpu_tensor()
  end

  @doc """
  Streams one or more file ranges directly into page-aligned GPU storage with
  pre- and post-read shard fingerprint checks against `metas`.
  """
  def load_ranges_verified_to_gpu!(type, shape, ranges, metas, opts \\ [])
      when is_tuple(shape) and is_list(ranges) and is_list(metas) and is_list(opts) do
    verify_metas_stats!(metas)
    tensor = load_ranges_to_gpu!(type, shape, ranges, opts)

    try do
      verify_metas_stats!(metas)
      tensor
    rescue
      e ->
        _ = Nx.backend_deallocate(tensor)
        reraise e, __STACKTRACE__
    end
  end

  @doc """
  Streams a single tensor directly from its shard file into page-aligned GPU storage.
  """
  def load_tensor_to_gpu!(%{entries: entries}, key, opts \\ []) when is_binary(key) do
    meta = Map.fetch!(entries, key)
    real_path = Map.get(meta, :real_path, meta.shard)
    range = {real_path, meta.offset, 0, meta.byte_len}
    load_ranges_verified_to_gpu!(meta.nx_type, meta.shape, [range], [meta], opts)
  end

  @doc """
  Streams multiple tensors concatenated along axis 0 directly into page-aligned GPU storage.
  """
  def load_axis0_concat_to_gpu!(store, keys, opts \\ [])

  def load_axis0_concat_to_gpu!(_store, [], _opts) do
    raise ArgumentError, "load_axis0_concat_to_gpu!/3 requires a non-empty list of tensor keys"
  end

  def load_axis0_concat_to_gpu!(%{entries: entries}, [_first | _] = keys, opts) do
    {type0, tail_dims0, validated_metas} = validate_axis0_concat_metas!(entries, keys)

    {ranges_rev, metas_rev, total_n, _dst_off} =
      Enum.reduce(validated_metas, {[], [], 0, 0}, fn {meta, n},
                                                      {acc_ranges, acc_metas, acc_n, dst_off} ->
        range = {Map.get(meta, :real_path, meta.shard), meta.offset, dst_off, meta.byte_len}
        {[range | acc_ranges], [meta | acc_metas], acc_n + n, dst_off + meta.byte_len}
      end)

    out_shape = List.to_tuple([total_n | tail_dims0])
    load_ranges_verified_to_gpu!(type0, out_shape, Enum.reverse(ranges_rev), metas_rev, opts)
  end

  defp validate_axis0_concat_metas!(entries, [first | _] = keys) do
    meta0 = Map.fetch!(entries, first)
    type0 = meta0.nx_type

    tail_dims0 =
      case Tuple.to_list(meta0.shape) do
        [_n0 | tail] ->
          tail

        [] ->
          raise ArgumentError,
                "expected rank >= 1 tensor for axis-0 concat #{first}, got scalar shape {}"
      end

    validated =
      Enum.map(keys, fn key ->
        meta = Map.fetch!(entries, key)

        case Tuple.to_list(meta.shape) do
          [n | tail_dims] when meta.nx_type == type0 and tail_dims == tail_dims0 ->
            {meta, n}

          _ ->
            raise ArgumentError,
                  "mismatched axis-0 concat tensor #{key} (#{inspect(meta.shape)} #{inspect(meta.nx_type)}) " <>
                    "vs #{first} (#{inspect(meta0.shape)} #{inspect(type0)})"
        end
      end)

    {type0, tail_dims0, validated}
  end

  @doc """
  Streams rank-3 `[E, N_i, K]` tensors concatenated along axis 1 into a single
  `[E, sum(N_i), K]` buffer using strided direct file reads (zero host RAM doubling).
  """
  def load_3d_axis1_concat!(store_or_reader, keys, opts \\ [])

  def load_3d_axis1_concat!(_store_or_reader, [], opts) when is_list(opts) do
    raise ArgumentError, "load_3d_axis1_concat!/3 requires a non-empty list of tensor keys"
  end

  def load_3d_axis1_concat!(%{entries: entries}, [_first | _] = keys, opts) when is_list(opts) do
    {e0, k0, type0, elem_bytes, metas} = validate_3d_axis1_metas!(entries, keys)

    total_n = Enum.reduce(metas, 0, fn {_meta, n}, acc -> acc + n end)
    dst_stride = total_n * k0 * elem_bytes

    ranges =
      if e0 == 0 or total_n == 0 or k0 == 0 do
        []
      else
        {ranges_rev, _row_off} =
          Enum.reduce(metas, {[], 0}, fn {meta, n}, {acc, row_off} ->
            row_bytes = n * k0 * elem_bytes

            acc_next =
              if row_bytes > 0 do
                range =
                  {Map.get(meta, :real_path, meta.shard), meta.offset, row_off, row_bytes,
                   dst_stride, e0}

                [range | acc]
              else
                acc
              end

            {acc_next, row_off + row_bytes}
          end)

        Enum.reverse(ranges_rev)
      end

    raw_metas = Enum.map(metas, &elem(&1, 0))
    load_ranges_verified_to_gpu!(type0, {e0, total_n, k0}, ranges, raw_metas, opts)
  end

  defp validate_3d_axis1_metas!(entries, [first | _] = keys) do
    meta0 = Map.fetch!(entries, first)

    {e0, _n0, k0} =
      case meta0.shape do
        {e, n, k} ->
          {e, n, k}

        other ->
          raise ArgumentError, "expected rank-3 tensor for #{first}, got shape #{inspect(other)}"
      end

    type0 = meta0.nx_type
    elem_bytes = dtype_byte_width!(meta0.dtype)

    metas =
      Enum.map(keys, fn key ->
        meta = Map.fetch!(entries, key)

        case meta.shape do
          {^e0, n, ^k0} when meta.nx_type == type0 ->
            {meta, n}

          other ->
            raise ArgumentError,
                  "mismatched 3D axis-1 concat tensor #{key} (#{inspect(other)} #{inspect(meta.nx_type)}) " <>
                    "vs #{first} ({#{e0}, _, #{k0}} #{inspect(type0)})"
        end
      end)

    {e0, k0, type0, elem_bytes, metas}
  end

  @doc """
  Streams two rank-3 `[E, N_a, K]` and `[E, N_b, K]` tensors concatenated along axis 1
  onto `backend` (using zero-copy streaming `GPU.from_file_ranges!/4` for GPU backends).
  """
  def load_3d_axis1_concat!(store_or_reader, key_a, key_b, backend, opts \\ [])
      when is_binary(key_a) and is_binary(key_b) and is_list(opts) do
    case gpu_backend_device_id(backend) do
      {:gpu, device_id} ->
        load_3d_axis1_concat!(
          store_or_reader,
          [key_a, key_b],
          merge_gpu_device_id!(opts, device_id)
        )

      :other ->
        entries = Map.fetch!(store_or_reader, :entries)
        _ = validate_3d_axis1_metas!(entries, [key_a, key_b])
        t_a = load_tensor_from_store!(store_or_reader, key_a, backend)
        t_b = load_tensor_from_store!(store_or_reader, key_b, backend)
        Nx.concatenate([t_a, t_b], axis: 1)
    end
  end

  @doc """
  Packs groups (e.g. pairs) of tables along axis 0 into contiguous buffers, returning
  `[{tensor, row_offsets}, ...]` where `row_offsets` records the starting row index of
  each source table within its packed buffer.
  """
  def load_paired_tables!(
        store_or_reader,
        key_groups,
        backend \\ {DarkFlameMaster.Backend, device: :gpu},
        opts \\ []
      )
      when is_list(key_groups) and is_list(opts) do
    entries = Map.fetch!(store_or_reader, :entries)
    backend_target = gpu_backend_device_id(backend)

    gpu_opts =
      case backend_target do
        {:gpu, device_id} -> merge_gpu_device_id!(opts, device_id)
        :other -> nil
      end

    # Validate every group upfront before allocating any GPU tensor.
    validated_groups =
      Enum.map(key_groups, fn group ->
        keys =
          case group do
            list when is_list(list) and list != [] -> list
            tuple when is_tuple(tuple) and tuple_size(tuple) > 0 -> Tuple.to_list(tuple)
            other -> raise ArgumentError, "invalid table group #{inspect(other)}"
          end

        {_type0, _tail_dims0, validated_metas} = validate_axis0_concat_metas!(entries, keys)

        {offsets_rev, _total_rows} =
          Enum.reduce(validated_metas, {[], 0}, fn {_meta, rows}, {offs, cur_row} ->
            {[cur_row | offs], cur_row + rows}
          end)

        {keys, Enum.reverse(offsets_rev)}
      end)

    validated_groups
    |> Enum.reduce([], fn {keys, offsets}, acc ->
      try do
        tensor =
          case backend_target do
            {:gpu, _device_id} ->
              load_axis0_concat_to_gpu!(store_or_reader, keys, gpu_opts)

            :other ->
              keys
              |> Enum.map(&load_tensor_from_store!(store_or_reader, &1, backend))
              |> Nx.concatenate(axis: 0)
          end

        [{tensor, offsets} | acc]
      rescue
        e ->
          deallocate_gpu_tensors(acc)
          reraise e, __STACKTRACE__
      catch
        kind, reason ->
          deallocate_gpu_tensors(acc)
          :erlang.raise(kind, reason, __STACKTRACE__)
      end
    end)
    |> Enum.reverse()
  end

  defp merge_gpu_device_id!(opts, device_id) do
    case Keyword.fetch(opts, :device_id) do
      :error ->
        Keyword.put(opts, :device_id, device_id)

      {:ok, ^device_id} ->
        opts

      {:ok, other_id} ->
        raise ArgumentError,
              "conflicting :device_id option (#{inspect(other_id)}) for GPU backend targeting device #{device_id}"
    end
  end

  defp gpu_backend_device_id({DarkFlameMaster.Backend, opts}) do
    norm = DarkFlameMaster.Backend.init(opts)

    case Keyword.fetch!(norm, :device) do
      :gpu -> {:gpu, Keyword.fetch!(norm, :device_id)}
      :cpu -> :other
    end
  end

  defp gpu_backend_device_id(DarkFlameMaster.Backend) do
    gpu_backend_device_id({DarkFlameMaster.Backend, []})
  end

  defp gpu_backend_device_id(_), do: :other

  defp load_tensor_from_store!(%{fds: _} = reader, key, backend) do
    load_tensor!(reader, key, backend)
  end

  defp load_tensor_from_store!(%{entries: entries}, key, backend) do
    meta = Map.fetch!(entries, key)
    real_path = Map.get(meta, :real_path, meta.shard)
    expected_stat = Map.get(meta, :stat)
    verify_shard_stat!(real_path, expected_stat, meta.shard)
    {:ok, fd} = :file.open(real_path, [:read, :raw, :binary])

    try do
      {:ok, bin} = pread_exact!(fd, meta.offset, meta.byte_len, "#{meta.shard}:#{key}")
      verify_shard_stat!(real_path, expected_stat, meta.shard)

      bin
      |> Nx.from_binary(meta.nx_type, backend: Nx.BinaryBackend)
      |> Nx.reshape(meta.shape)
      |> Nx.backend_transfer(backend)
      |> track_reader_gpu_tensor()
    after
      :file.close(fd)
    end
  end

  @doc """
  Loads a single tensor directly onto `backend` with zero intermediate dtype conversion.
  """
  def load_tensor!(reader, key, backend) do
    {bin, nx_type, shape} = read_raw!(reader, key)

    bin
    |> Nx.from_binary(nx_type, backend: Nx.BinaryBackend)
    |> Nx.reshape(shape)
    |> Nx.backend_transfer(backend)
    |> track_reader_gpu_tensor()
  end

  @doc """
  Loads a single tensor directly onto `backend` using `Nx.from_binary/3`.
  """
  def load_tensor_direct!(reader, key, backend) do
    {bin, nx_type, shape} = read_raw!(reader, key)

    bin
    |> Nx.from_binary(nx_type, backend: backend)
    |> Nx.reshape(shape)
    |> track_reader_gpu_tensor()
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
    |> track_reader_gpu_tensor()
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
