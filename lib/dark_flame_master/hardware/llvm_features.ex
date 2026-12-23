defmodule DarkFlameMaster.Hardware.LlvmFeatures do
  @moduledoc false

  alias DarkFlameMaster.Hardware.{Riscv64, TargetFlags}

  @aarch64_aliases %{
    "fp16" => "fullfp16",
    "fhm" => "fp16fml",
    "svebf16" => "sve-bf16",
    "svei8mm" => "sve-i8mm",
    "crc32" => "crc",
    "fcma" => "complxnum",
    "jscvt" => "jsconv"
  }

  @aarch64_feature_map %{
    "neon" => :neon,
    "lse" => :lse,
    "fullfp16" => :fp16,
    "fp16fml" => :fhm,
    "dotprod" => :dotprod,
    "bf16" => :bf16,
    "ebf16" => :ebf16,
    "i8mm" => :i8mm,
    "sve" => :sve,
    "sve2" => :sve2,
    "sve-bf16" => :sve_bf16,
    "sve-i8mm" => :sve_i8mm,
    "f32mm" => :f32mm,
    "f64mm" => :f64mm,
    "sme" => :sme,
    "sme2" => :sme2,
    "sme2p1" => :sme2p1,
    "sme-f64f64" => :sme_f64f64,
    "sme-i16i64" => :sme_i16i64,
    "sme-f16f16" => :sme_f16f16,
    "sme-b16b16" => :sme_b16b16,
    "crc" => :crc32,
    "aes" => :aes,
    "sha2" => :sha2,
    "sha3" => :sha3,
    "sha512" => :sha512,
    "sm3" => :sm3,
    "sm4" => :sm4,
    "complxnum" => :fcma,
    "jsconv" => :jscvt,
    "rcpc" => :rcpc
  }

  @aarch64_disable_deps %{
    "neon" => [
      "dotprod",
      "fp16fml",
      "bf16",
      "ebf16",
      "i8mm",
      "sve-bf16",
      "sve-i8mm",
      "aes",
      "sha2",
      "sha3",
      "sha512",
      "sm3",
      "sm4",
      "complxnum"
    ],
    "fullfp16" => [
      "fp16fml",
      "sve",
      "sve2",
      "sve2p1",
      "sve-bf16",
      "sve-i8mm",
      "f32mm",
      "f64mm",
      "sme",
      "sme2",
      "sme2p1",
      "sme-f64f64",
      "sme-i16i64",
      "sme-f16f16",
      "sme-b16b16"
    ],
    "bf16" => [
      "ebf16",
      "sve-bf16",
      "sme",
      "sme2",
      "sme2p1",
      "sme-f64f64",
      "sme-i16i64",
      "sme-f16f16",
      "sme-b16b16"
    ],
    "sve" => ["sve2", "sve2p1", "sve-bf16", "sve-i8mm", "f32mm", "f64mm"],
    "sme" => ["sme2", "sme2p1", "sme-f64f64", "sme-i16i64", "sme-f16f16", "sme-b16b16"],
    "sme2" => ["sme2p1", "sme-f16f16", "sme-b16b16"]
  }

  # LLVM 23 AArch64 enable-implication DAG (MCSubtargetInfo / AArch64Features.td)
  # for cross-source --target-features consistency checking and unmapped feature extraction.
  @aarch64_enable_implies %{
    "aes" => ["neon"],
    "altnzcv" => ["flagm"],
    "amvs" => ["am"],
    "bf16" => ["neon"],
    "ccdp" => ["ccpp"],
    "complxnum" => ["neon"],
    "crypto" => ["aes", "neon", "sha2"],
    "d128" => ["lse128"],
    "dotprod" => ["neon"],
    "ebf16" => ["bf16"],
    "ete" => ["trbe"],
    "f16f32dot" => ["fullfp16", "neon"],
    "f16f32mm" => ["fullfp16", "neon"],
    "f16mm" => ["fullfp16", "neon"],
    "f32mm" => ["sve"],
    "f64mm" => ["sve"],
    "f8f16mm" => ["fp8", "neon"],
    "f8f32mm" => ["fp8", "neon"],
    "faminmax" => ["neon"],
    "fp16fml" => ["fullfp16", "neon"],
    "fp8" => ["neon"],
    "fp8dot2" => ["fp8"],
    "fp8dot4" => ["fp8"],
    "fp8fma" => ["fp8"],
    "fprcvt" => ["fp-armv8"],
    "fptoint" => ["fp-armv8"],
    "fullfp16" => ["fp-armv8"],
    "gcs" => ["chk"],
    "i8mm" => ["neon"],
    "ite" => ["ete", "trbe"],
    "jsconv" => ["fp-armv8"],
    "lse128" => ["lse"],
    "lsfe" => ["fp-armv8"],
    "lut" => ["neon"],
    "mec" => ["rme"],
    "mops-go" => ["mops", "mte"],
    "mtetc" => ["mte"],
    "neon" => ["fp-armv8"],
    "oryon-1" => [
      "aes",
      "fp-armv8",
      "fp16fml",
      "fullfp16",
      "neon",
      "perfmon",
      "sha2",
      "sha3",
      "sm4",
      "spe",
      "v8.6a"
    ],
    "pan-rwv" => ["pan"],
    "rasv2" => ["ras"],
    "rcpc-immo" => ["rcpc"],
    "rcpc3" => ["rcpc-immo"],
    "rdm" => ["neon"],
    "sha2" => ["neon"],
    "sha3" => ["neon", "sha2"],
    "sha512" => ["neon", "sha2"],
    "sm3" => ["neon"],
    "sm4" => ["neon"],
    "sme" => ["bf16", "fullfp16"],
    "sme-b16b16" => ["sme2", "sve-b16b16"],
    "sme-f16f16" => ["sme2"],
    "sme-f64f64" => ["sme"],
    "sme-f8f16" => ["fp8", "sme2"],
    "sme-f8f32" => ["fp8", "sme2"],
    "sme-fa64" => ["sme", "sve2"],
    "sme-i16i64" => ["sme"],
    "sme-lutv2" => ["sme2"],
    "sme-mop4" => ["sme2"],
    "sme-tmop" => ["sme2"],
    "sme2" => ["sme"],
    "sme2p1" => ["sme2"],
    "sme2p2" => ["sme2p1"],
    "sme2p3" => ["sme2p2"],
    "specres2" => ["predres"],
    "ssve-aes" => ["sme2", "sve-aes"],
    "ssve-bitperm" => ["sme2", "sve-bitperm"],
    "ssve-fexpa" => ["sme2"],
    "ssve-fp8dot2" => ["fp8", "sme2"],
    "ssve-fp8dot4" => ["fp8", "sme2"],
    "ssve-fp8fma" => ["fp8", "sme2"],
    "sve" => ["fullfp16"],
    "sve-aes" => ["aes"],
    "sve-b16mm" => ["sve"],
    "sve-f16f32mm" => ["sve"],
    "sve-sha3" => ["sha3"],
    "sve-sm4" => ["sm4"],
    "sve2" => ["sve"],
    "sve2-aes" => ["sve-aes", "sve2"],
    "sve2-bitperm" => ["sve-bitperm", "sve2"],
    "sve2-sha3" => ["sve-sha3", "sve2"],
    "sve2-sm4" => ["sve-sm4", "sve2"],
    "sve2p1" => ["sve2"],
    "sve2p2" => ["sve2p1"],
    "sve2p3" => ["sve2p2"],
    "v8a" => ["el2vmsa", "el3"],
    "v8.1a" => ["crc", "lor", "lse", "pan", "rdm", "v8a", "vh"],
    "v8.2a" => ["ccpp", "pan-rwv", "ras", "uaops", "v8.1a"],
    "v8.3a" => ["complxnum", "jsconv", "pauth", "rcpc", "v8.2a"],
    "v8.4a" => [
      "am",
      "dit",
      "dotprod",
      "flagm",
      "lse2",
      "mpam",
      "nv",
      "rcpc-immo",
      "sel2",
      "tlb-rmi",
      "tracev8.4",
      "v8.3a"
    ],
    "v8.5a" => [
      "altnzcv",
      "bti",
      "ccdp",
      "fptoint",
      "predres",
      "sb",
      "specrestrict",
      "v8.4a"
    ],
    "v8.6a" => ["amvs", "bf16", "ecv", "fgt", "i8mm", "v8.5a"],
    "v8.7a" => ["v8.6a", "wfxt", "xs"],
    "v8.8a" => ["hbc", "mops", "nmi", "v8.7a"],
    "v8.9a" => ["chk", "clrbhb", "cssc", "prfm-slc-target", "rasv2", "specres2", "v8.8a"],
    "v8r" => [
      "ccpp",
      "crc",
      "dit",
      "flagm",
      "lse",
      "pan",
      "pan-rwv",
      "pauth",
      "ras",
      "rcpc",
      "rcpc-immo",
      "sel2",
      "specrestrict",
      "tlb-rmi",
      "tracev8.4",
      "uaops"
    ],
    "v9a" => ["v8.5a"],
    "v9.1a" => ["v8.6a", "v9a"],
    "v9.2a" => ["v8.7a", "v9.1a"],
    "v9.3a" => ["v8.8a", "v9.2a"],
    "v9.4a" => ["v8.9a", "v9.3a"],
    "v9.5a" => ["cpa", "v9.4a"],
    "v9.6a" => ["cmpbr", "hinte", "lsui", "occmo", "v9.5a"],
    "v9.7a" => ["f16f32dot", "fprcvt", "sve2p3", "v9.6a"]
  }

  @x86_64_aliases %{
    "sse4_1" => "sse4.1",
    "sse4_2" => "sse4.2",
    "lahf_lm" => "sahf",
    "pclmulqdq" => "pclmul",
    "bmi1" => "bmi",
    "avx512_vnni" => "avx512vnni",
    "avx512_bf16" => "avx512bf16",
    "avx512_fp16" => "avx512fp16",
    "avx_vnni" => "avxvnni",
    "amx_tile" => "amx-tile",
    "amx_bf16" => "amx-bf16",
    "amx_int8" => "amx-int8"
  }

  @x86_64_feature_map %{
    "sse" => :sse,
    "sse2" => :sse2,
    "sse3" => :sse3,
    "ssse3" => :ssse3,
    "sse4.1" => :sse4_1,
    "sse4.2" => :sse4_2,
    "cx16" => :cx16,
    "sahf" => :lahf_lm,
    "popcnt" => :popcnt,
    "movbe" => :movbe,
    "xsave" => :xsave,
    "pclmul" => :pclmulqdq,
    "aes" => :aes,
    "avx" => :avx,
    "avx2" => :avx2,
    "fma" => :fma,
    "f16c" => :f16c,
    "bmi" => :bmi1,
    "bmi2" => :bmi2,
    "lzcnt" => :lzcnt,
    "adx" => :adx,
    "sha" => :sha,
    "avx512f" => :avx512f,
    "avx512dq" => :avx512dq,
    "avx512cd" => :avx512cd,
    "avx512bw" => :avx512bw,
    "avx512vl" => :avx512vl,
    "avx512vnni" => :avx512_vnni,
    "avx512bf16" => :avx512_bf16,
    "avx512fp16" => :avx512_fp16,
    "avxvnni" => :avx_vnni,
    "avx10" => :avx10,
    "avx10.1" => :avx10,
    "avx10.2" => :avx10,
    "avx10.1-256" => :avx10,
    "avx10.1-512" => :avx10,
    "avx10.2-256" => :avx10,
    "avx10.2-512" => :avx10,
    "amx-tile" => :amx_tile,
    "amx-bf16" => :amx_bf16,
    "amx-int8" => :amx_int8
  }

  @x86_avx10_tokens [
    "avx10",
    "avx10.1",
    "avx10.2",
    "avx10.1-256",
    "avx10.1-512",
    "avx10.2-256",
    "avx10.2-512"
  ]

  @x86_avx512_children [
                         "avx512dq",
                         "avx512cd",
                         "avx512bw",
                         "avx512vl",
                         "avx512vnni",
                         "avx512bf16",
                         "avx512fp16"
                       ] ++ @x86_avx10_tokens

  @x86_avx2_children ["avxvnni", "avx512f"] ++ @x86_avx512_children
  @x86_avx_children ["avx2", "fma", "f16c"] ++ @x86_avx2_children

  @x86_64_disable_deps %{
    "sse" => ["sse2", "sse3", "ssse3", "sse4.1", "sse4.2", "avx"] ++ @x86_avx_children,
    "sse2" => ["sse3", "ssse3", "sse4.1", "sse4.2", "avx"] ++ @x86_avx_children,
    "sse3" => ["ssse3", "sse4.1", "sse4.2", "avx"] ++ @x86_avx_children,
    "ssse3" => ["sse4.1", "sse4.2", "avx"] ++ @x86_avx_children,
    "sse4.1" => ["sse4.2", "avx"] ++ @x86_avx_children,
    "sse4.2" => ["avx"] ++ @x86_avx_children,
    "avx" => @x86_avx_children,
    "avx2" => @x86_avx2_children,
    "avx512f" => @x86_avx512_children,
    "avx512bw" => ["avx512fp16"] ++ @x86_avx10_tokens,
    "amx-tile" => ["amx-bf16", "amx-int8"]
  }

  # LLVM 23 x86_64 enable-implication DAG (MCSubtargetInfo / X86.td) for
  # cross-source --target-features consistency checking.
  @x86_64_enable_implies %{
    "aes" => ["sse2"],
    "amx-avx512" => ["amx-tile"],
    "amx-bf16" => ["amx-tile"],
    "amx-complex" => ["amx-tile"],
    "amx-fp16" => ["amx-tile"],
    "amx-fp8" => ["amx-tile"],
    "amx-int8" => ["amx-tile"],
    "amx-movrs" => ["amx-tile"],
    "avx" => ["sse4.2"],
    "avx10.1" => [
      "avx512bf16",
      "avx512bitalg",
      "avx512cd",
      "avx512dq",
      "avx512fp16",
      "avx512ifma",
      "avx512vbmi",
      "avx512vbmi2",
      "avx512vl",
      "avx512vnni",
      "avx512vpopcntdq"
    ],
    "avx10.1-256" => ["avx10.1"],
    "avx10.1-512" => ["avx10.1"],
    "avx10.2" => ["avx10.1"],
    "avx10.2-256" => ["avx10.2"],
    "avx10.2-512" => ["avx10.2"],
    "avx2" => ["avx"],
    "avx512bf16" => ["avx512bw"],
    "avx512bitalg" => ["avx512bw"],
    "avx512bmm" => ["avx512bw"],
    "avx512bw" => ["avx512f"],
    "avx512cd" => ["avx512f"],
    "avx512dq" => ["avx512f"],
    "avx512f" => ["avx2", "f16c", "fma"],
    "avx512fp16" => ["avx512bw"],
    "avx512ifma" => ["avx512f"],
    "avx512vbmi" => ["avx512bw"],
    "avx512vbmi2" => ["avx512bw"],
    "avx512vl" => ["avx512f"],
    "avx512vnni" => ["avx512f"],
    "avx512vp2intersect" => ["avx512f"],
    "avx512vpopcntdq" => ["avx512f"],
    "avxifma" => ["avx2"],
    "avxneconvert" => ["avx2"],
    "avxvnni" => ["avx2"],
    "avxvnniint16" => ["avx2"],
    "avxvnniint8" => ["avx2"],
    "cx16" => ["cx8"],
    "f16c" => ["avx"],
    "fma" => ["avx"],
    "fma4" => ["avx", "sse4a"],
    "gfni" => ["sse2"],
    "kl" => ["sse2"],
    "pclmul" => ["sse2"],
    "retpoline" => ["retpoline-indirect-branches", "retpoline-indirect-calls"],
    "retpoline-external-thunk" => ["retpoline-indirect-calls"],
    "seses" => ["lvi-cfi"],
    "sha" => ["sse2"],
    "sha512" => ["avx2"],
    "sm3" => ["avx"],
    "sm4" => ["avx2"],
    "sse2" => ["sse"],
    "sse3" => ["sse2"],
    "sse4.1" => ["ssse3"],
    "sse4.2" => ["sse4.1"],
    "sse4a" => ["sse3"],
    "ssse3" => ["sse3"],
    "vaes" => ["aes", "avx2"],
    "vpclmulqdq" => ["avx", "pclmul"],
    "widekl" => ["kl"],
    "xop" => ["fma4"],
    "xsavec" => ["xsave"],
    "xsaveopt" => ["xsave"],
    "xsaves" => ["xsave"]
  }

  @doc """
  Extracts canonical `Silico.CPU` ISA feature atoms required by a Mojo
  `--print-effective-target` string.

  Evaluates LLVM `+feat` / `-feat` tokens left-to-right on normalized LLVM
  tokens (applying LLVM transitive parent-feature disable dependencies before
  mapping to `Silico.CPU` atoms) and tracks only trapping compute, SIMD,
  crypto, and matrix extensions reliably reported across macOS and Linux.
  """
  @spec extract_required_cpu_features(String.t() | nil, atom() | nil) :: [atom()]
  def extract_required_cpu_features(eff_target, default_arch \\ nil)

  def extract_required_cpu_features(eff_target, default_arch) when is_binary(eff_target) do
    lines =
      eff_target
      |> String.split("\n", trim: true)
      |> Enum.map(&String.trim_trailing(&1, "\r"))

    arch = parse_triple_arch(lines, default_arch)

    if arch == :riscv64 do
      lines
      |> Riscv64.evaluate_riscv64_effective_tokens()
      |> Riscv64.classify_riscv64_tokens()
      |> elem(0)
    else
      {aliases, feature_map, disable_deps} = arch_feature_tables(arch)

      if map_size(feature_map) == 0 do
        []
      else
        implies_map = arch_enable_implies(arch)

        lines
        |> Enum.flat_map(&TargetFlags.extract_flag_value(&1, "--target-features"))
        |> Enum.flat_map(&parse_feature_tokens/1)
        |> Enum.reduce(MapSet.new(), fn
          {:enable, raw_name}, acc ->
            tok = Map.get(aliases, raw_name, raw_name)

            if Map.has_key?(feature_map, tok) or Map.has_key?(implies_map, tok) do
              tok
              |> enable_closure_with_map(implies_map, MapSet.new())
              |> Enum.filter(&Map.has_key?(feature_map, &1))
              |> Enum.reduce(acc, &MapSet.put(&2, &1))
            else
              acc
            end

          {:disable, raw_name}, acc ->
            # Do not alias non-LLVM spellings (such as -sse4_2 or -fp16) on disables:
            # LLVM ignores unrecognized feature names and keeps the real feature active.
            ancestors = implying_ancestors_with_map(raw_name, implies_map, MapSet.new([raw_name]))
            explicit_deps = MapSet.new(Map.get(disable_deps, raw_name, []))
            to_remove = MapSet.union(ancestors, explicit_deps)
            MapSet.difference(acc, to_remove)
        end)
        |> Enum.flat_map(&List.wrap(Map.fetch!(feature_map, &1)))
        |> Enum.uniq()
        |> Enum.sort()
      end
    end
  end

  def extract_required_cpu_features(_, _), do: []

  @doc """
  Extracts additional trapping CPU ISA constraints (such as RISC-V minimum VLEN >= 256
  `zvl256b`/`zvl512b`, FP16/BF16 vector extensions, vendor extensions, and any other
  non-baseline RISC-V extensions) that are not represented as standard `Silico.CPU`
  feature atoms.
  """
  @spec extract_required_cpu_constraints(String.t() | nil, atom() | nil) :: [String.t()]
  def extract_required_cpu_constraints(eff_target, default_arch \\ nil)

  def extract_required_cpu_constraints(eff_target, default_arch) when is_binary(eff_target) do
    lines =
      eff_target
      |> String.split("\n", trim: true)
      |> Enum.map(&String.trim_trailing(&1, "\r"))

    if parse_triple_arch(lines, default_arch) != :riscv64 do
      []
    else
      lines
      |> Riscv64.evaluate_riscv64_effective_tokens()
      |> Riscv64.classify_riscv64_tokens()
      |> elem(1)
    end
  end

  def extract_required_cpu_constraints(_, _), do: []

  @doc false
  @spec feature_lists_consistent?(atom() | nil, String.t(), String.t() | nil) :: boolean()
  def feature_lists_consistent?(arch, flag_feat_str, eff_feat_str)
      when is_binary(flag_feat_str) and (is_binary(eff_feat_str) or is_nil(eff_feat_str)) do
    if not TargetFlags.valid_feature_list_string?(flag_feat_str) or
         (is_binary(eff_feat_str) and not TargetFlags.valid_feature_list_string?(eff_feat_str)) do
      false
    else
      flag_tokens = parse_consistency_tokens(arch, flag_feat_str)

      eff_tokens =
        if is_binary(eff_feat_str), do: parse_consistency_tokens(arch, eff_feat_str), else: []

      if flag_tokens != [] and
           canonical_consistency_tokens(arch, flag_tokens) ==
             canonical_consistency_tokens(arch, eff_tokens) do
        true
      else
        {eff_enabled, eff_raw, eff_trailing_disables} =
          evaluate_effective_feature_tokens(arch, eff_tokens)

        # Evaluate exact left-to-right flag_tokens first without dropping intermediate
        # disables that invalidate dependent extensions (such as +d,-f,+f or +avx2,-avx,+avx).
        {raw_flag_enabled, raw_flag_disabled} = evaluate_flag_feature_tokens(arch, flag_tokens)

        cond do
          feature_sets_consistent?(
            raw_flag_enabled,
            raw_flag_disabled,
            eff_enabled,
            eff_raw,
            eff_trailing_disables
          ) ->
            true

          # When Mojo expands --target-cpu, it deduplicates user flags last-wins and
          # emits non-empty eff_tokens with all + tokens before all - tokens. Only
          # reconcile that canonical form when eff_tokens preserves every surviving
          # enable in its leading + prefix and carries every reordered disable in its
          # trailing - tail (never accepting omitted enables or disable-only eff_tokens).
          eff_tokens != [] and tokens_plus_before_minus?(eff_tokens) ->
            dedup_flag_tokens = dedup_tokens_last_wins_ordered(flag_tokens)

            {dedup_enables, dedup_disables} =
              Enum.split_with(dedup_flag_tokens, &(elem(&1, 0) == :enable))

            dedup_disable_names = extract_consistency_disable_names(arch, dedup_disables)
            eff_leading_enables = Enum.take_while(eff_tokens, &(elem(&1, 0) == :enable))
            {dedup_pos_enabled, _} = evaluate_flag_feature_tokens(arch, dedup_enables)
            {eff_pos_enabled, _, _} = evaluate_effective_feature_tokens(arch, eff_leading_enables)
            enables_covered? = MapSet.subset?(dedup_pos_enabled, eff_pos_enabled)

            dedup_ok? =
              if dedup_flag_tokens != flag_tokens and
                   eff_leading_enables != [] and
                   enables_covered? and
                   MapSet.subset?(dedup_disable_names, eff_trailing_disables) do
                {dedup_enabled, dedup_disabled} =
                  evaluate_flag_feature_tokens(arch, dedup_flag_tokens)

                feature_sets_consistent?(
                  dedup_enabled,
                  dedup_disabled,
                  eff_enabled,
                  eff_raw,
                  eff_trailing_disables
                )
              else
                false
              end

            reordered_ok? =
              if has_minus_before_plus?(dedup_flag_tokens) and
                   eff_leading_enables != [] and
                   enables_covered? and
                   MapSet.size(dedup_disable_names) > 0 and
                   MapSet.subset?(dedup_disable_names, eff_trailing_disables) do
                {reordered_enabled, reordered_disabled} =
                  evaluate_flag_feature_tokens(arch, dedup_enables ++ dedup_disables)

                feature_sets_consistent?(
                  reordered_enabled,
                  reordered_disabled,
                  eff_enabled,
                  eff_raw,
                  eff_trailing_disables
                )
              else
                false
              end

            dedup_ok? or reordered_ok?

          true ->
            false
        end
      end
    end
  end

  defp feature_sets_consistent?(
         flag_enabled,
         flag_disabled,
         eff_enabled,
         eff_raw,
         eff_trailing_disables
       ) do
    MapSet.subset?(flag_enabled, eff_enabled) and
      Enum.all?(flag_disabled, fn d ->
        not MapSet.member?(eff_enabled, d) or
          (not MapSet.member?(eff_raw, d) and MapSet.member?(eff_trailing_disables, d))
      end)
  end

  defp parse_consistency_tokens(:riscv64, feat_str),
    do: Riscv64.parse_riscv64_feature_tokens(feat_str)

  defp parse_consistency_tokens(_arch, feat_str), do: parse_feature_tokens(feat_str)

  defp canonical_consistency_tokens(:riscv64, tokens), do: tokens

  defp canonical_consistency_tokens(arch, tokens) do
    {aliases, _feature_map, _disable_deps} = arch_feature_tables(arch)

    Enum.map(tokens, fn
      {:enable, raw_name} -> {:enable, Map.get(aliases, raw_name, raw_name)}
      {:disable, raw_name} -> {:disable, raw_name}
    end)
  end

  defp dedup_tokens_last_wins_ordered(tokens) do
    {kept, _seen} =
      tokens
      |> Enum.reverse()
      |> Enum.reduce({[], MapSet.new()}, fn {op, raw_name}, {acc, seen} ->
        if MapSet.member?(seen, raw_name) do
          {acc, seen}
        else
          {[{op, raw_name} | acc], MapSet.put(seen, raw_name)}
        end
      end)

    kept
  end

  defp tokens_plus_before_minus?(tokens) do
    tokens
    |> Enum.drop_while(&(elem(&1, 0) == :enable))
    |> Enum.all?(&(elem(&1, 0) == :disable))
  end

  defp has_minus_before_plus?(tokens) do
    tokens
    |> Enum.drop_while(&(elem(&1, 0) == :enable))
    |> Enum.any?(&(elem(&1, 0) == :enable))
  end

  defp evaluate_flag_feature_tokens(:riscv64, tokens) do
    # Never run riscv64_synthesize_bundles/1 on partial target_flags overrides,
    # because CPU defaults (such as +d) are absent and premature Zca -> C
    # promotion would falsely reject valid -c,-zcd,+zce/+zcb/+zca builds.
    {raw_enabled, _exp_en, _bare_dual_en, expl_dis} =
      Riscv64.evaluate_riscv64_parsed_tokens_detailed(tokens)

    {raw_enabled, MapSet.difference(expl_dis, raw_enabled)}
  end

  defp evaluate_flag_feature_tokens(arch, tokens) do
    {enabled, expl_dis} = evaluate_non_riscv_tokens(arch, tokens)
    {enabled, MapSet.difference(expl_dis, enabled)}
  end

  defp evaluate_effective_feature_tokens(_arch, []),
    do: {MapSet.new(), MapSet.new(), MapSet.new()}

  defp evaluate_effective_feature_tokens(:riscv64, tokens) do
    {raw, _exp_en, _bare_dual_en, _expl_dis} =
      Riscv64.evaluate_riscv64_parsed_tokens_detailed(tokens)

    {Riscv64.riscv64_synthesize_bundles(raw), raw,
     trailing_consistency_disables(:riscv64, tokens)}
  end

  defp evaluate_effective_feature_tokens(arch, tokens) do
    {enabled, _expl_dis} = evaluate_non_riscv_tokens(arch, tokens)
    {enabled, enabled, trailing_consistency_disables(arch, tokens)}
  end

  defp trailing_consistency_disables(arch, tokens) do
    trailing =
      tokens
      |> Enum.reverse()
      |> Enum.take_while(&(elem(&1, 0) == :disable))

    extract_consistency_disable_names(arch, trailing)
  end

  defp extract_consistency_disable_names(:riscv64, disable_tokens) do
    Enum.reduce(disable_tokens, MapSet.new(), fn {:disable, raw_name}, acc ->
      case raw_name do
        "experimental-" <> rest when rest != "" ->
          if Riscv64.experimental_ext?(rest) or Riscv64.dual_spelling_ext?(rest) do
            MapSet.put(acc, rest)
          else
            MapSet.put(acc, raw_name)
          end

        name ->
          if Riscv64.experimental_ext?(name) do
            acc
          else
            MapSet.put(acc, name)
          end
      end
    end)
  end

  defp extract_consistency_disable_names(_arch, disable_tokens) do
    Enum.reduce(disable_tokens, MapSet.new(), fn {:disable, raw_name}, acc ->
      MapSet.put(acc, raw_name)
    end)
  end

  defp evaluate_non_riscv_tokens(arch, tokens) do
    {aliases, _feature_map, disable_deps} = arch_feature_tables(arch)
    implies_map = arch_enable_implies(arch)

    Enum.reduce(tokens, {MapSet.new(), MapSet.new()}, fn
      {:enable, raw_name}, {enabled, expl_dis} ->
        tok = Map.get(aliases, raw_name, raw_name)
        added = enable_closure_with_map(tok, implies_map, MapSet.new())
        {MapSet.union(enabled, added), MapSet.difference(expl_dis, MapSet.put(added, raw_name))}

      {:disable, raw_name}, {enabled, expl_dis} ->
        # Do not alias non-LLVM spellings (such as -sse4_2 or -fp16) on disables:
        # LLVM ignores unrecognized feature names and keeps the real feature active.
        ancestors = implying_ancestors_with_map(raw_name, implies_map, MapSet.new([raw_name]))
        explicit_deps = MapSet.new(Map.get(disable_deps, raw_name, []))
        to_remove = MapSet.union(ancestors, explicit_deps)
        {MapSet.difference(enabled, to_remove), MapSet.put(expl_dis, raw_name)}
    end)
  end

  defp arch_enable_implies(:x86_64), do: @x86_64_enable_implies
  defp arch_enable_implies(:aarch64), do: @aarch64_enable_implies
  defp arch_enable_implies(_), do: %{}

  defp enable_closure_with_map(tok, implies_map, acc) do
    if MapSet.member?(acc, tok) do
      acc
    else
      acc = MapSet.put(acc, tok)

      implies_map
      |> Map.get(tok, [])
      |> Enum.reduce(acc, &enable_closure_with_map(&1, implies_map, &2))
    end
  end

  defp implying_ancestors_with_map(target, implies_map, visited) do
    direct_parents =
      Enum.flat_map(implies_map, fn {parent, children} ->
        if target in children and not MapSet.member?(visited, parent), do: [parent], else: []
      end)

    Enum.reduce(direct_parents, visited, fn parent, acc ->
      implying_ancestors_with_map(parent, implies_map, MapSet.put(acc, parent))
    end)
  end

  defp parse_triple_arch(lines, default_arch) do
    case Enum.flat_map(lines, &TargetFlags.extract_flag_value(&1, "--target-triple")) do
      [raw | _] ->
        arch_seg = raw |> String.trim() |> String.downcase() |> String.split("-") |> hd()

        case arch_seg do
          seg when seg in ["aarch64", "arm64"] -> :aarch64
          seg when seg in ["x86_64", "amd64"] -> :x86_64
          "riscv64" -> :riscv64
          _ -> :unknown
        end

      [] ->
        if default_arch in [:riscv64, :aarch64, :x86_64] do
          default_arch
        else
          host_arch_fallback()
        end
    end
  end

  defp host_arch_fallback do
    sys_arch = :erlang.system_info(:system_architecture) |> List.to_string() |> String.downcase()

    cond do
      String.contains?(sys_arch, "aarch64") or String.contains?(sys_arch, "arm64") -> :aarch64
      String.contains?(sys_arch, "x86_64") or String.contains?(sys_arch, "amd64") -> :x86_64
      String.contains?(sys_arch, "riscv64") -> :riscv64
      true -> :unknown
    end
  end

  defp arch_feature_tables(:aarch64),
    do: {@aarch64_aliases, @aarch64_feature_map, @aarch64_disable_deps}

  defp arch_feature_tables(:x86_64),
    do: {@x86_64_aliases, @x86_64_feature_map, @x86_64_disable_deps}

  defp arch_feature_tables(_), do: {%{}, %{}, %{}}

  defp parse_feature_tokens(val) do
    val
    |> String.split(",", trim: true)
    |> Enum.flat_map(fn raw ->
      case raw do
        "-" <> name when name != "" ->
          # Preserve exact raw case and whitespace on disables so compiler-ignored
          # tokens (such as "-AVX2" or "-sve ") never erase active lowercase features.
          [{:disable, name}]

        _ ->
          case String.trim(raw) do
            "+" <> name when name != "" -> [{:enable, name}]
            "-" <> _ -> [{:disable, raw}]
            _ -> []
          end
      end
    end)
  end
end
