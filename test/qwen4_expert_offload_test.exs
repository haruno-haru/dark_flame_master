unless Code.ensure_loaded?(Benchmarks.LLM.Safetensors) do
  Code.require_file("../benchmarks/llm/safetensors.ex", __DIR__)
end

unless Code.ensure_loaded?(DarkFlameMaster.Benchmarks.LLM.Qwen4) do
  Code.require_file("../benchmarks/llm/qwen4.ex", __DIR__)
end

unless Code.ensure_loaded?(DarkFlameMaster.Benchmarks.LLM.Qwen4Bench) do
  Code.require_file("../benchmarks/llm/qwen4_bench.exs", __DIR__)
end

defmodule DarkFlameMaster.Qwen4ExpertOffloadTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.{Backend, GPU, Metal4Plan, Quantization, TieredTable}
  alias DarkFlameMaster.TieredTable.{ExpertSelection, ExpertSlots}
  alias DarkFlameMaster.Benchmarks.LLM.{Qwen4, Qwen4Bench}
  alias DarkFlameMaster.Benchmarks.LLM.Qwen4.ExpertOffload

  @gpu_backend {Backend, device: :gpu}
  @mixed_routed %{0 => {3, 128}, 1 => {4, 64}, 2 => {6, 128}, 3 => {4, 64}}
  @w4_routed %{0 => {4, 64}, 1 => {4, 64}, 2 => {4, 64}, 3 => {4, 64}}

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

  defp with_gpu_tmp(prefix, fun) do
    {:ok, orig_mem} = GPU.memory_info()
    tmp = Path.join(System.tmp_dir!(), "#{prefix}_#{System.unique_integer([:positive])}")

    try do
      fun.(tmp)
    after
      File.rm_rf!(tmp)
      _ = GPU.set_memory_limit(orig_mem.memory_limit)
      _ = GPU.set_cache_limit(orig_mem.cache_limit)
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

  defp write_safetensors!(path, tensors, align_header \\ 0) do
    {hdr_map, bins_rev, _} =
      Enum.reduce(tensors, {%{}, [], 0}, fn {name, dt, shape, bin}, {hm, acc, off} ->
        sz = byte_size(bin)

        meta = %{
          "dtype" => dt,
          "shape" => Tuple.to_list(shape),
          "data_offsets" => [off, off + sz]
        }

        {Map.put(hm, name, meta), [bin | acc], off + sz}
      end)

    raw_hdr = hdr_map |> :json.encode() |> IO.iodata_to_binary()

    hdr_json =
      if align_header > 0 do
        rem_b = rem(8 + byte_size(raw_hdr), align_header)
        pad = if rem_b == 0, do: 0, else: align_header - rem_b
        raw_hdr <> :binary.copy(" ", pad)
      else
        raw_hdr
      end

    payload = bins_rev |> Enum.reverse() |> IO.iodata_to_binary()

    File.write!(
      path,
      <<byte_size(hdr_json)::little-unsigned-64, hdr_json::binary, payload::binary>>
    )

    {hdr_map, 8 + byte_size(hdr_json)}
  end

  defp build_tiny_moe_checkpoint!(dir, per_layer_routed) do
    File.mkdir_p!(dir)
    {h, moe_inter, num_experts, top_k} = {128, 256, 8, 4}
    routed_spec = fn i -> Map.fetch!(per_layer_routed, i) end
    q = fn bits, gs -> %{"bits" => bits, "group_size" => gs, "mode" => "affine"} end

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
      "num_experts" => num_experts,
      "num_experts_per_tok" => top_k,
      "moe_intermediate_size" => moe_inter,
      "shared_expert_intermediate_size" => 128,
      "ple_layer_ids" => [2],
      "ple_embed_dim" => 256,
      "ple_conv_kernel_size" => 4,
      "ngram_size" => 3,
      "heads_per_ngram" => 2,
      "ngram_vocab_size_base" => 17
    }

    overrides =
      Enum.reduce(0..3, %{}, fn i, acc ->
        {rb, rgs} = routed_spec.(i)
        p = "model.layers.#{i}.mlp.switch_mlp"

        acc
        |> Map.put("#{p}.gate_proj", q.(rb, rgs))
        |> Map.put("#{p}.up_proj", q.(rb, rgs))
        |> Map.put("#{p}.down_proj", q.(rb, rgs))
      end)

    cfg_json = %{
      "model_type" => "qwen4_moe",
      "quantization" => Map.merge(q.(4, 64), overrides),
      "text_config" => text_cfg
    }

    File.write!(
      Path.join(dir, "config.json"),
      cfg_json |> :json.encode() |> IO.iodata_to_binary()
    )

    cfg = Qwen4.read_config!(dir)

    hc_fn = fn p, final? ->
      sb = :erlang.phash2(p, 10_000)
      rows = if final?, do: 64, else: 66

      [{p <> ".hc_norm.weight", "BF16", {256}, fill_bin({256}, :bf16, 1.0)}] ++
        quant_entries(p <> ".input_mix_weight_down", {rows, 256}, 4, 64, sb + 1) ++
        quant_entries(p <> ".input_mix_weight_up", {256, 64}, 4, 64, sb + 2)
    end

    pp = "model.layers.1.ple"

    ple_tables =
      Qwen4.ngram_head_vocab_sizes(cfg, 0)
      |> Enum.with_index()
      |> Enum.flat_map(fn {rows_n, hi} ->
        quant_entries("#{pp}.ple_embedding.ngram_embedding.#{hi}", {rows_n, 64}, 4, 64, 5000 + hi)
      end)

    {non_expert, experts} =
      Enum.reduce(0..3, {[], []}, fn i, {ne_acc, ex_acc} ->
        p = "model.layers.#{i}"
        mp = "#{p}.mlp"
        sb = 1000 + i * 70
        {rb, rgs} = routed_spec.(i)

        {r_f32, _} =
          Nx.Random.normal(Nx.Random.key(sb), 0.0, 0.35, shape: {num_experts, h}, type: :f32)

        shared =
          [
            {mp <> ".gate.weight", "BF16", {num_experts, h},
             r_f32 |> Nx.as_type(:bf16) |> Nx.to_binary()}
          ] ++
            quant_entries(mp <> ".shared_expert.gate_proj", {128, h}, 4, 64, sb + 4) ++
            quant_entries(mp <> ".shared_expert.up_proj", {128, h}, 4, 64, sb + 5) ++
            quant_entries(mp <> ".shared_expert.down_proj", {h, 128}, 4, 64, sb + 6) ++
            quant_entries(mp <> ".shared_expert_gate", {1, h}, 4, 64, sb + 7)

        routed =
          quant_entries(
            mp <> ".switch_mlp.gate_proj",
            {num_experts, moe_inter, h},
            rb,
            rgs,
            sb + 10
          ) ++
            quant_entries(
              mp <> ".switch_mlp.up_proj",
              {num_experts, moe_inter, h},
              rb,
              rgs,
              sb + 20
            ) ++
            quant_entries(
              mp <> ".switch_mlp.down_proj",
              {num_experts, h, moe_inter},
              rb,
              rgs,
              sb + 30
            )

        attn =
          if i < 3 do
            lp = "#{p}.linear_attn"

            quant_entries("#{lp}.in_proj_qkv", {256, h}, 4, 64, sb + 40) ++
              quant_entries("#{lp}.in_proj_z", {128, h}, 4, 64, sb + 41) ++
              quant_entries("#{lp}.in_proj_a", {2, h}, 4, 64, sb + 42) ++
              quant_entries("#{lp}.in_proj_b", {2, h}, 4, 64, sb + 43) ++
              [
                {"#{lp}.conv1d.weight", "BF16", {256, 4, 1}, fill_bin({256, 4, 1}, :bf16, 0.1)},
                {"#{lp}.A_log", "F32", {2}, fill_bin({2}, :f32, -1.0)},
                {"#{lp}.dt_bias", "BF16", {2}, fill_bin({2}, :bf16, 0.0)},
                {"#{lp}.norm.weight", "BF16", {64}, fill_bin({64}, :bf16, 1.0)}
              ] ++ quant_entries("#{lp}.out_proj", {h, 128}, 4, 64, sb + 44)
          else
            ap = "#{p}.self_attn"

            quant_entries("#{ap}.q_proj", {256, h}, 4, 64, sb + 50) ++
              quant_entries("#{ap}.k_proj", {64, h}, 4, 64, sb + 51) ++
              quant_entries("#{ap}.v_proj", {64, h}, 4, 64, sb + 52) ++
              quant_entries("#{ap}.indexer.index_qk_proj", {128, h}, 4, 64, sb + 53) ++
              Enum.map(
                ~w(q_norm k_norm indexer.q_layernorm indexer.k_layernorm),
                &{"#{ap}.#{&1}.weight", "BF16", {64}, fill_bin({64}, :bf16, 1.0)}
              ) ++ quant_entries("#{ap}.o_proj", {h, 128}, 4, 64, sb + 54)
          end

        {ne_acc ++
           hc_fn.("#{p}.attn_hyper_connection", false) ++
           hc_fn.("#{p}.mlp_hyper_connection", false) ++ shared ++ attn, ex_acc ++ routed}
      end)

    main_tensors =
      quant_entries("model.embed_tokens", {128, h}, 4, 64, 101) ++
        quant_entries("lm_head", {128, h}, 4, 64, 202) ++
        hc_fn.("model.hyper_connection_mixer", true) ++
        non_expert ++
        quant_entries("#{pp}.key_proj", {256, 256}, 4, 64, 3001) ++
        quant_entries("#{pp}.value_proj", {h, 256}, 4, 64, 3002) ++
        Enum.map(
          ~w(norm_key norm_query norm_conv),
          &{"#{pp}.#{&1}.weight", "BF16", {256}, fill_bin({256}, :bf16, 1.0)}
        ) ++
        [{"#{pp}.conv1d.weight", "BF16", {256, 4, 1}, fill_bin({256, 4, 1}, :bf16, 0.1)}] ++
        ple_tables

    {main_file, expert_file} =
      {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"}

    expert_path = Path.join(dir, expert_file)
    {hdr_main, _} = write_safetensors!(Path.join(dir, main_file), main_tensors)
    {hdr_exp, exp_base} = write_safetensors!(expert_path, experts, 16_384)

    weight_map =
      Map.new(Map.keys(hdr_main), &{&1, main_file})
      |> Map.merge(Map.new(Map.keys(hdr_exp), &{&1, expert_file}))

    File.write!(
      Path.join(dir, "model.safetensors.index.json"),
      %{"weight_map" => weight_map} |> :json.encode() |> IO.iodata_to_binary()
    )

    %{dir: dir, expert_shard_path: expert_path, expert_data_base: exp_base}
  end

  defp snapshot_caches(caches) do
    to_bin = fn t -> t |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_binary() end

    layers =
      Enum.map(caches.layers, fn
        {:linear, cs, rs} -> {:linear, to_bin.(cs), to_bin.(rs)}
        {:attn, kc, vc, rk, bk} -> {:attn, to_bin.(kc), to_bin.(vc), to_bin.(rk), to_bin.(bk)}
      end)

    ple = Map.new(caches.ple, fn {k, {pc, ph}} -> {k, {to_bin.(pc), to_bin.(ph)}} end)
    {layers, ple, caches.pos}
  end

  defp compile_mincore_helper!(dir) do
    {src, bin} = {Path.join(dir, "mincore_probe.c"), Path.join(dir, "mincore_probe")}

    c_code = """
    #include <fcntl.h>
    #include <stdint.h>
    #include <stdio.h>
    #include <stdlib.h>
    #include <string.h>
    #include <sys/mman.h>
    #include <sys/stat.h>
    #include <unistd.h>

    static int copy_nocache(const char *sp, const char *dp) {
      int sfd = open(sp, O_RDONLY), dfd = open(dp, O_CREAT | O_WRONLY | O_TRUNC, 0644);
      if (sfd < 0 || dfd < 0) return 2;
    #ifdef F_NOCACHE
      if (fcntl(dfd, F_NOCACHE, 1) < 0) return 3;
    #endif
      void *buf = NULL;
      if (posix_memalign(&buf, 16384, 262144) != 0) return 4;
      ssize_t n;
      while ((n = read(sfd, buf, 262144)) > 0) {
        for (ssize_t off = 0; off < n;) {
          ssize_t w = write(dfd, (char *)buf + off, (size_t)(n - off));
          if (w < 0) return 5;
          off += w;
        }
      }
      fsync(dfd); free(buf); close(sfd); close(dfd);
      return (n < 0) ? 6 : 0;
    }

    static int probe(const char *p, size_t start_off) {
      int fd = open(p, O_RDONLY);
      struct stat st;
      if (fd < 0 || fstat(fd, &st) < 0) return 2;
      size_t fsz = (size_t)st.st_size;
      long pgsz = sysconf(_SC_PAGESIZE);
      if (pgsz <= 0 || start_off >= fsz) return 3;
      void *addr = mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
      if (addr == MAP_FAILED) return 4;
      size_t total = (fsz + (size_t)pgsz - 1) / (size_t)pgsz, spg = start_off / (size_t)pgsz;
      char *vec = (char *)calloc(total, 1);
      if (!vec || mincore(addr, fsz, vec) != 0) return 5;
      size_t res = 0, chk = 0;
      for (size_t i = spg; i < total; i++) { chk++; if (vec[i] & 1) res++; }
      printf("%zu %zu %ld\\n", res, chk, pgsz);
      free(vec); munmap(addr, fsz); close(fd);
      return 0;
    }

    int main(int argc, char **argv) {
      if (argc == 4 && strcmp(argv[1], "copy_nocache") == 0) return copy_nocache(argv[2], argv[3]);
      if (argc == 4 && strcmp(argv[1], "probe") == 0) return probe(argv[2], (size_t)strtoull(argv[3], NULL, 10));
      return 1;
    }
    """

    File.write!(src, c_code)
    {out, status} = System.cmd("cc", ["-O2", "-Wall", "-Wextra", "-Werror", src, "-o", bin])
    assert status == 0, "failed to compile mincore helper: #{out}"
    bin
  end

  defp probe_mincore!(helper_bin, path, start_off) do
    {out, status} = System.cmd(helper_bin, ["probe", path, Integer.to_string(start_off)])
    assert status == 0, "mincore probe failed: #{out}"

    [res, total, pgsz] =
      out |> String.trim() |> String.split(" ") |> Enum.map(&String.to_integer/1)

    {res, total, pgsz}
  end

  test "resolves and validates expert offload options" do
    assert %{enabled?: false, layers: []} = ExpertOffload.resolve_offload_opts!([], 4)

    cfg_all = ExpertOffload.resolve_offload_opts!([expert_offload: :all, expert_cache_mib: 6], 4)
    assert cfg_all.enabled? and cfg_all.layers == [0, 1, 2, 3]
    assert cfg_all.layer_cache_mib == %{0 => 2, 1 => 2, 2 => 1, 3 => 1}
    assert cfg_all.nocache == true and cfg_all.eviction_policy == :slru

    cfg_part =
      ExpertOffload.resolve_offload_opts!([expert_offload: [3, 1], expert_cache_mib: 0], 4)

    assert cfg_part.layers == [1, 3] and cfg_part.layer_cache_mib == %{1 => 0, 3 => 0}

    assert_raise ArgumentError, ~r/cannot set :expert_cache_mib/, fn ->
      ExpertOffload.resolve_offload_opts!([expert_offload: false, expert_cache_mib: 16], 4)
    end

    assert_raise ArgumentError, ~r/out of bounds/, fn ->
      ExpertOffload.resolve_offload_opts!([expert_offload: [4]], 4)
    end

    assert_raise ArgumentError, ~r/unique/, fn ->
      ExpertOffload.resolve_offload_opts!([expert_offload: [1, 1]], 4)
    end
  end

  @tag :gpu
  test "matches resident Metal 4 execution across W3/W4/W6 slabs for prefill, probes, and generation" do
    if metal4_enabled?() do
      with_gpu_tmp("dfm_qwen4_eo_parity", fn tmp ->
        build_tiny_moe_checkpoint!(tmp, @mixed_routed)
        m_res = Qwen4.load_model!(tmp, io_concurrency: 2, ple_mode: :gpu)

        m_off =
          Qwen4.load_model!(tmp,
            io_concurrency: 2,
            ple_mode: :gpu,
            expert_offload: :all,
            expert_cache_mib: 8,
            expert_io_threads: 2
          )

        try do
          assert m_off.expert_offload == true and m_off.expert_offload_layers == [0, 1, 2, 3]
          audit = Qwen4.audit_plans!(m_off, 64)
          assert length(audit.deltanet_variants) == 3 and length(audit.qsa_variants) == 1

          expected_subplans =
            MapSet.new([
              :attn_router,
              :all_resident,
              :shared_only,
              :cold_from_shared_combine,
              :resident_and_shared,
              :cold_merge_combine,
              :shared_inject
            ])

          for variant <- audit.deltanet_variants ++ audit.qsa_variants do
            assert MapSet.new(Map.keys(variant.subplans)) == expected_subplans
            sub_vals = Map.values(variant.subplans)
            assert Enum.all?(sub_vals, &(&1.cmds > 0))
            assert variant.cmds == Enum.sum(Enum.map(sub_vals, & &1.cmds))
            assert length(variant.kids) == variant.cmds
            assert variant.jit_count == Enum.sum(Enum.map(sub_vals, & &1.jit_count))
            assert variant.scratch_bytes == Enum.max(Enum.map(sub_vals, & &1.scratch_bytes))

            for key <- [
                  :all_resident,
                  :shared_only,
                  :cold_from_shared_combine,
                  :resident_and_shared,
                  :shared_inject
                ] do
              assert variant.subplans[key].jit_count == 0
            end
          end

          eng_res = Qwen4.compile_engine(m_res, 64, block_layers: 1, compile_sparse: true)
          eng_off = Qwen4.compile_engine(m_off, 64, block_layers: 4, compile_sparse: true)
          fb0 = Qwen4Bench.fetch_fallback_count!(Metal4Plan.bridge_info())
          prompt = [1, 7, 3, 19, 5, 11]

          {probes_res, eng_res} = Qwen4.run_teacher_forced_probes(eng_res, prompt)
          {probes_off, eng_off} = Qwen4.run_teacher_forced_probes(eng_off, prompt)
          assert probes_off["final_logits_top5"].ids == probes_res["final_logits_top5"].ids

          for {a, b} <-
                Enum.zip(
                  probes_off["final_logits_top5"].vals,
                  probes_res["final_logits_top5"].vals
                ) do
            assert abs(a - b) <= 1.0e-4
          end

          for key <- ["layer_0", "layer_1", "layer_2", "layer_3", "final_mixed"] do
            l2_rel =
              abs(probes_off[key].last_l2 - probes_res[key].last_l2) /
                max(probes_res[key].last_l2, 1.0e-6)

            assert l2_rel <= 1.0e-3

            for {a, b} <- Enum.zip(probes_off[key].last_first16, probes_res[key].last_first16) do
              assert abs(a - b) <= max(1.0e-4, 0.01 * max(abs(a), abs(b)))
            end
          end

          {gen_res, _} = Qwen4.generate(eng_res, prompt, 8, sync_mode: :streaming)
          {gen_s, eng_off} = Qwen4.generate(eng_off, prompt, 8, sync_mode: :streaming)
          {gen_p, eng_off} = Qwen4.generate(eng_off, prompt, 8, sync_mode: :pipelined)

          {gen_sl, _} =
            Qwen4.generate(eng_off, prompt, 8, sync_mode: :streaming, prefill_mode: :split_last)

          assert gen_s.token_ids == gen_res.token_ids
          assert gen_p.token_ids == gen_res.token_ids
          assert gen_sl.token_ids == gen_res.token_ids
          assert Qwen4Bench.fetch_fallback_count!(Metal4Plan.bridge_info()) == fb0
        after
          Qwen4.close_model(m_res)
          Qwen4.close_model(m_off)
        end
      end)
    end
  end

  @tag :gpu
  test "matches resident decode across all-cold, mixed resident+cold, and all-resident expert selections" do
    if metal4_enabled?() do
      with_gpu_tmp("dfm_qwen4_eo_regimes", fn tmp ->
        build_tiny_moe_checkpoint!(tmp, @mixed_routed)
        m_res = Qwen4.load_model!(tmp, io_concurrency: 2, ple_mode: :gpu)

        off_opts = [
          io_concurrency: 2,
          ple_mode: :gpu,
          expert_offload: :all,
          expert_cache_mib: 8,
          expert_io_threads: 2
        ]

        m_ch = Qwen4.load_model!(tmp, off_opts)
        m_mix = Qwen4.load_model!(tmp, off_opts)

        try do
          eng_res = Qwen4.compile_engine(m_res, 64, block_layers: 1, compile_sparse: true)
          eng_ch = Qwen4.compile_engine(m_ch, 64, block_layers: 1, compile_sparse: true)
          eng_mix = Qwen4.compile_engine(m_mix, 64, block_layers: 1, compile_sparse: true)
          fb0 = Qwen4Bench.fetch_fallback_count!(Metal4Plan.bridge_info())

          tok = Nx.tensor(13, type: :s64) |> Nx.backend_transfer(@gpu_backend)
          pos = Nx.tensor(0, type: :s64) |> Nx.backend_transfer(@gpu_backend)

          {ref_tok, _} =
            Qwen4.run_decode_step(
              eng_res,
              tok,
              pos,
              0,
              Qwen4.init_caches(m_res.config, 64, backend: @gpu_backend)
            )

          :ok = GPU.sync()
          ref_id = Nx.to_number(ref_tok)

          # 1) All-cold decode (empty SLRU), then 2) all-resident decode (zero new misses)
          {:ok, tok_cold, _} =
            ExpertOffload.run_decode_step(
              eng_ch,
              tok,
              pos,
              0,
              Qwen4.init_caches(m_ch.config, 64, backend: @gpu_backend)
            )

          :ok = GPU.sync()
          assert Nx.to_number(tok_cold) == ref_id

          st_pre = Qwen4.expert_offload_stats(m_ch)

          {:ok, tok_hot, _} =
            ExpertOffload.run_decode_step(
              eng_ch,
              tok,
              pos,
              0,
              Qwen4.init_caches(m_ch.config, 64, backend: @gpu_backend)
            )

          :ok = GPU.sync()
          assert Nx.to_number(tok_hot) == ref_id
          st_post = Qwen4.expert_offload_stats(m_ch)
          assert st_post.misses == st_pre.misses and st_post.hits > st_pre.hits

          # 3) Mixed resident+cold split: pre-warm strictly 1 routed expert on layer 0
          h0 = eng_mix.embed_dec_fn.(Nx.reshape(tok, {1, 1}), m_mix.embed)
          c0 = Qwen4.init_caches(m_mix.config, 64, backend: @gpu_backend)
          {:linear, cs0, rs0} = hd(c0.layers)
          {ahc, gw, mhc, {:offloaded_moe, rw, %{table: t0}, _}} = hd(m_mix.layers)
          {:offloaded, fns0} = elem(eng_mix.expert_offload.dense_by_layer, 0)
          {_, _, _, idx0, _, _, _} = fns0.attn_router_fn.(h0, cs0, rs0, {ahc, gw, mhc, rw})

          {:ok, sel_cold} = ExpertSelection.prepare(t0, idx0, table: :all, backend: @gpu_backend)
          assert ExpertSelection.all_missing?(sel_cold)
          _ = TieredTable.gather_experts!(t0, [hd(sel_cold.unique_ids)])
          {:ok, sel_mix} = ExpertSelection.prepare(t0, idx0, table: :all, backend: @gpu_backend)
          assert sel_mix.resident_ids != [] and sel_mix.missing_ids != []

          {:ok, tok_mix, c_mix1} = ExpertOffload.run_decode_step(eng_mix, tok, pos, 0, c0)
          :ok = GPU.sync()
          assert Nx.to_number(tok_mix) == ref_id

          gens0 = ExpertOffload.slot_generations(Map.fetch!(c_mix1.expert_slots, fns0.spec_sig))
          assert gens0[0].gen >= 1 and gens0[1].gen >= 1
          assert gens0[0].state == :idle and gens0[1].state == :idle
          assert Qwen4Bench.fetch_fallback_count!(Metal4Plan.bridge_info()) == fb0
        after
          Qwen4.close_model(m_res)
          Qwen4.close_model(m_ch)
          Qwen4.close_model(m_mix)
        end
      end)
    end
  end

  @tag :gpu
  test "supports partial layer offload and multi-step slot reuse with monotonic generations and zero stale reads" do
    if metal4_enabled?() do
      with_gpu_tmp("dfm_qwen4_eo_reuse", fn tmp ->
        build_tiny_moe_checkpoint!(tmp, @w4_routed)
        m_res = Qwen4.load_model!(tmp, io_concurrency: 2, ple_mode: :gpu)

        m_part =
          Qwen4.load_model!(tmp,
            io_concurrency: 2,
            ple_mode: :gpu,
            expert_offload: [0, 2],
            expert_cache_mib: 0,
            expert_io_threads: 2
          )

        try do
          assert m_part.expert_offload_layers == [0, 2]

          assert ExpertOffload.layer_table(m_part, 0) != nil and
                   ExpertOffload.layer_table(m_part, 1) == nil

          assert ExpertOffload.layer_table(m_part, 2) != nil and
                   ExpertOffload.layer_table(m_part, 3) == nil

          eng_res = Qwen4.compile_engine(m_res, 64, block_layers: 4, compile_sparse: true)
          eng_part = Qwen4.compile_engine(m_part, 64, block_layers: 4, compile_sparse: true)
          [{sig, _}] = Map.to_list(eng_part.expert_offload.slots_by_sig)

          c_res = Qwen4.init_caches(m_res.config, 64, backend: @gpu_backend)
          c_part = Qwen4.init_caches(m_part.config, 64, backend: @gpu_backend)
          tok_ids = [5, 17, 29, 41, 63, 77]

          {_, _, prev_gen} =
            Enum.with_index(tok_ids)
            |> Enum.reduce({c_res, c_part, 0}, fn {tid, pos_i}, {cr, cp, last_g} ->
              tok_g = Nx.tensor(tid, type: :s64) |> Nx.backend_transfer(@gpu_backend)
              pos_g = Nx.tensor(pos_i, type: :s64) |> Nx.backend_transfer(@gpu_backend)
              {ref_next, cr_next} = Qwen4.run_decode_step(eng_res, tok_g, pos_g, pos_i, cr)

              {:ok, got_next, cp_next} =
                ExpertOffload.run_decode_step(eng_part, tok_g, pos_g, pos_i, cp)

              :ok = GPU.sync()

              assert Nx.to_number(got_next) == Nx.to_number(ref_next)
              gens = ExpertOffload.slot_generations(Map.fetch!(cp_next.expert_slots, sig))
              assert gens[0].state == :idle and gens[1].state == :idle
              assert gens[0].gen > last_g and gens[0].event_value == gens[0].gen
              {cr_next, cp_next, gens[0].gen}
            end)

          assert prev_gen >= length(tok_ids) * 2
        after
          Qwen4.close_model(m_res)
          Qwen4.close_model(m_part)
        end
      end)
    end
  end

  @tag :gpu
  test "maintains 0.0000% mincore page-cache leak on aligned F_NOCACHE slab reads across W3/W4/W6" do
    if metal4_enabled?() and match?({:unix, :darwin}, :os.type()) do
      with_gpu_tmp("dfm_qwen4_eo_ubc", fn tmp ->
        %{expert_shard_path: exp_path, expert_data_base: exp_base} =
          build_tiny_moe_checkpoint!(tmp, @mixed_routed)

        helper = compile_mincore_helper!(tmp)
        staged = exp_path <> ".tmp"
        File.rename!(exp_path, staged)
        assert {_, 0} = System.cmd(helper, ["copy_nocache", staged, exp_path])
        File.rm!(staged)

        {res_before, total_pages, _} = probe_mincore!(helper, exp_path, exp_base)
        assert total_pages >= 64 and res_before == 0

        m_nc =
          Qwen4.load_model!(tmp,
            io_concurrency: 2,
            ple_mode: :gpu,
            expert_offload: :all,
            expert_cache_mib: 0,
            expert_nocache: true,
            expert_io_threads: 2
          )

        try do
          eng_nc = Qwen4.compile_engine(m_nc, 64, block_layers: 1, compile_sparse: false)
          {_res, _} = Qwen4.generate(eng_nc, [1, 7, 3, 19], 6, sync_mode: :streaming)
          assert Qwen4.expert_offload_stats(m_nc).disk_read_bytes > 0
        after
          Qwen4.close_model(m_nc)
        end

        assert {0, ^total_pages, _} = probe_mincore!(helper, exp_path, exp_base)

        # Positive control: disabling F_NOCACHE populates UBC pages on the exact same reads
        m_cached =
          Qwen4.load_model!(tmp,
            io_concurrency: 2,
            ple_mode: :gpu,
            expert_offload: :all,
            expert_cache_mib: 0,
            expert_nocache: false,
            expert_io_threads: 2
          )

        try do
          eng_c = Qwen4.compile_engine(m_cached, 64, block_layers: 1, compile_sparse: false)
          {_res, _} = Qwen4.generate(eng_c, [1, 7, 3, 19], 4, sync_mode: :streaming)
        after
          Qwen4.close_model(m_cached)
        end

        {res_ctrl, _, _} = probe_mincore!(helper, exp_path, exp_base)
        assert res_ctrl > 0
      end)
    end
  end

  @tag :gpu
  test "enforces explicit I/O failure boundary on truncated shard and closed table without corrupting KV/GDN/PLE state" do
    if metal4_enabled?() do
      with_gpu_tmp("dfm_qwen4_eo_ioerr", fn tmp ->
        %{expert_shard_path: exp_path} = build_tiny_moe_checkpoint!(tmp, @w4_routed)

        m_err =
          Qwen4.load_model!(tmp,
            io_concurrency: 2,
            ple_mode: :gpu,
            expert_offload: :all,
            expert_cache_mib: 0,
            expert_io_threads: 2
          )

        try do
          eng_err = Qwen4.compile_engine(m_err, 64, block_layers: 1, compile_sparse: false)
          caches0 = Qwen4.init_caches(m_err.config, 64, backend: @gpu_backend)
          tok0 = Nx.tensor(9, type: :s64) |> Nx.backend_transfer(@gpu_backend)
          pos0 = Nx.tensor(0, type: :s64) |> Nx.backend_transfer(@gpu_backend)

          {:ok, _, caches_live} = ExpertOffload.run_decode_step(eng_err, tok0, pos0, 0, caches0)
          :ok = GPU.sync()
          snap_before = snapshot_caches(caches_live)

          tok1 = Nx.tensor(15, type: :s64) |> Nx.backend_transfer(@gpu_backend)
          pos1 = Nx.tensor(1, type: :s64) |> Nx.backend_transfer(@gpu_backend)

          # Close layer 2 so layers 0..1 (incl. PLE) run before layer 2 fails with :closed
          :ok = TieredTable.close(ExpertOffload.layer_table(m_err, 2))

          assert {:error, :closed} ==
                   ExpertOffload.run_decode_step(eng_err, tok1, pos1, 1, caches_live)

          assert_raise RuntimeError, ~r/storage I\/O failed.*closed/, fn ->
            Qwen4.run_decode_step(eng_err, tok1, pos1, 1, caches_live)
          end

          :ok = GPU.sync()
          assert snapshot_caches(caches_live) == snap_before

          for {_sig, pool} <- eng_err.expert_offload.slots_by_sig do
            assert ExpertSlots.idle_slot_ids(pool) == [0, 1]
          end

          # Truncate expert shard after open so layer 0 background pread hits EOF
          {:ok, fd} = :file.open(exp_path, [:read, :write, :raw, :binary])
          {:ok, 0} = :file.position(fd, 0)
          :ok = :file.truncate(fd)
          :ok = :file.close(fd)

          assert {:error, :unexpected_eof} ==
                   ExpertOffload.run_decode_step(eng_err, tok1, pos1, 1, caches_live)

          :ok = GPU.sync()
          assert snapshot_caches(caches_live) == snap_before

          for {_sig, pool} <- eng_err.expert_offload.slots_by_sig do
            assert ExpertSlots.idle_slot_ids(pool) == [0, 1]
          end
        after
          Qwen4.close_model(m_err)
        end
      end)
    end
  end
end
