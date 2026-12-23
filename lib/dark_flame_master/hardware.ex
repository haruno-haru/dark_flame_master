defmodule DarkFlameMaster.Hardware do
  @moduledoc false

  alias DarkFlameMaster.{Coordinator, NIF, Toolchain}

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

  @riscv64_feature_map %{
    "m" => :rvm,
    "a" => :rva,
    "f" => :rvf,
    "d" => :rvd,
    "c" => :rvc,
    "zcd" => [:rvc, :rvd, :rvf],
    "v" => :v1_0,
    "zve32x" => :v1_0,
    "zve32f" => :v1_0,
    "zve64x" => :v1_0,
    "zve64f" => :v1_0,
    "zve64d" => :v1_0,
    "zba" => :zba,
    "zbb" => :zbb,
    "zbs" => :zbs,
    "zfh" => :zfh,
    "zfhmin" => :zfhmin,
    "zvbb" => :zvbb,
    "zvbc" => :zvbc,
    "zvkn" => :zvkn,
    "zvknha" => :zvknha,
    "zicbom" => :zicbom,
    "zicboz" => :zicboz,
    "zicond" => :zicond
  }

  # RISC-V sub-extensions strictly implied by a full Silico.CPU feature atom
  # (:rvm, :rva, :rvc). When the full extension is required, the sub-extension
  # is redundant and omitted from constraints; when only the sub-extension is
  # required (such as rv64imafd_zce or rv64imfc_zabha), it is tracked as an
  # explicit constraint instead of over-requiring full :rvc/:rva/:rvm.
  @riscv64_subsumed_by_full_atom %{
    "zmmul" => :rvm,
    "zaamo" => :rva,
    "zalrsc" => :rva,
    "zca" => :rvc
  }

  # LLVM RISC-V enable-implication DAG (RISCVFeatures.td).
  # Enabling X transitively enables every Y reachable from X; disabling Y
  # transitively disables Y and every X that implies Y, matching LLVM exactly.
  @riscv64_enable_implies %{
    "g" => ["i", "m", "a", "f", "d"],
    "m" => ["zmmul"],
    "a" => ["zaamo", "zalrsc"],
    "c" => ["zca"],
    "zcb" => ["zca"],
    "zcd" => ["zca", "d"],
    "zcmop" => ["zca"],
    "zcmp" => ["zca"],
    "zcmt" => ["zca", "zicsr"],
    "zce" => ["zca", "zcb", "zcmp", "zcmt"],
    "zabha" => ["zaamo"],
    "zacas" => ["zaamo"],
    "b" => ["zba", "zbb", "zbs"],
    "p" => ["zmmul", "zba", "zbb", "zicsr"],
    "zicfiss" => ["zimop", "zicsr"],
    "zbc" => ["zbkc"],
    "q" => ["d"],
    "d" => ["f"],
    "f" => ["zicsr"],
    "zfh" => ["zfhmin"],
    "zfhmin" => ["f"],
    "zfbfmin" => ["f"],
    "zfa" => ["f"],
    "zfinx" => ["zicsr"],
    "zdinx" => ["zfinx"],
    "zhinx" => ["zhinxmin"],
    "zhinxmin" => ["zfinx"],
    "v" => ["zve64d", "zvl128b"],
    "zve64d" => ["zve64f", "d"],
    "zve64f" => ["zve64x", "zve32f"],
    "zve64x" => ["zve32x", "zvl64b"],
    "zve32f" => ["zve32x", "f"],
    "zve32x" => ["zvl32b", "zicsr"],
    "zvfh" => ["zvfhmin", "zfhmin"],
    "zvfhmin" => ["zve32f"],
    "zvfbfwma" => ["zvfbfmin", "zfbfmin"],
    "zvfbfmin" => ["zve32f"],
    "zvfbfa" => ["zve32f", "zfbfmin"],
    "zvabd" => ["zve32x"],
    "zvbb" => ["zvkb"],
    "zvkb" => ["zve32x"],
    "zvbc" => ["zve64x"],
    "zvbc32e" => ["zve32x"],
    "zvdot4a8i" => ["zve32x"],
    "zvfbdota32f" => ["zve32f"],
    "zvfofp8min" => ["zve32f"],
    "zvfqwbdota8f" => ["zve32f"],
    "zvfqwdota8f" => ["zve32f"],
    "zvfwbdota16bf" => ["zve32f"],
    "zvfwdota16bf" => ["zve32f"],
    "zvkg" => ["zve32x"],
    "zvkgs" => ["zvkg"],
    "zvkned" => ["zve32x"],
    "zvknha" => ["zve32x"],
    "zvknhb" => ["zve64x", "zvknha"],
    "zvksed" => ["zve32x"],
    "zvksh" => ["zve32x"],
    "zvkn" => ["zvkned", "zvknhb", "zvkb", "zvkt"],
    "zvknc" => ["zvkn", "zvbc"],
    "zvkng" => ["zvkn", "zvkg"],
    "zvks" => ["zvksed", "zvksh", "zvkb", "zvkt"],
    "zvksc" => ["zvks", "zvbc"],
    "zvksg" => ["zvks", "zvkg"],
    "zvqdotq" => ["zve32x"],
    "zvqwbdota16i" => ["zve64x"],
    "zvqwbdota8i" => ["zve32x"],
    "zvqwdota16i" => ["zve64x"],
    "zvqwdota8i" => ["zve32x"],
    "zvvfmm" => ["zve32f"],
    "zvvmm" => ["zve32x"],
    "zvvmtls" => ["zve32x"],
    "zvvmttls" => ["zve32x"],
    "zvzip" => ["zve32x"],
    "xaifet" => ["f"],
    "xandesbfhcvt" => ["f"],
    "xandesvbfhcvt" => ["zve32f"],
    "xandesvdot" => ["zve32x"],
    "xandesvpackfph" => ["f"],
    "xandesvsinth" => ["zve32x"],
    "xandesvsintload" => ["zve32x"],
    "xqccmp" => ["zca"],
    "xqccmt" => ["zca", "zicsr"],
    "xsfmm128t" => ["xsfmmbase", "zvl512b"],
    "xsfmm16t" => ["xsfmmbase", "zvl64b"],
    "xsfmm32a" => ["xsfmm32a16f", "xsfmm32a32f", "xsfmm32a8i"],
    "xsfmm32a16f" => ["xsfmmbase", "zve32f"],
    "xsfmm32a32f" => ["xsfmmbase", "zve32f"],
    "xsfmm32a8f" => ["xsfmmbase", "zve32f"],
    "xsfmm32a8i" => ["xsfmmbase"],
    "xsfmm32t" => ["xsfmmbase", "zvl128b"],
    "xsfmm64a64f" => ["xsfmmbase", "zve64d"],
    "xsfmm64t" => ["xsfmmbase", "zvl256b"],
    "xsfmmbase" => ["zve32x"],
    "xsfvcp" => ["zve32x"],
    "xsfvfexp16e" => ["zvfh"],
    "xsfvfexp32e" => ["zve32f"],
    "xsfvfexpa" => ["zve32f"],
    "xsfvfexpa64e" => ["xsfvfexpa", "zve64d"],
    "xsfvfnrclipxfqf" => ["zve32f"],
    "xsfvfwmaccqqq" => ["zvfbfmin", "zvl128b"],
    "xsfvqmaccdod" => ["zve32x", "zvl128b"],
    "xsfvqmaccqoq" => ["zve32x", "zvl256b"],
    "xsmtvdot" => ["zve32f"],
    "xsmtvdotii" => ["zve32f"],
    "xtheadvdot" => ["v"],
    "zk" => ["zkn", "zkr", "zkt"],
    "zkn" => ["zbkb", "zbkc", "zbkx", "zknd", "zkne", "zknh"],
    "zks" => ["zbkb", "zbkc", "zbkx", "zksed", "zksh"],
    "smehv" => ["smijt"],
    "smidctrl" => ["smaia", "smcsrind"],
    "smnip" => ["smidctrl"],
    "sscsps" => ["smcsps"],
    "ssehv" => ["ssijt"],
    "ssidctrl" => ["ssaia", "sscsrind"],
    "ssnip" => ["ssidctrl"],
    "zvl65536b" => ["zvl32768b"],
    "zvl32768b" => ["zvl16384b"],
    "zvl16384b" => ["zvl8192b"],
    "zvl8192b" => ["zvl4096b"],
    "zvl4096b" => ["zvl2048b"],
    "zvl2048b" => ["zvl1024b"],
    "zvl1024b" => ["zvl512b"],
    "zvl512b" => ["zvl256b"],
    "zvl256b" => ["zvl128b"],
    "zvl128b" => ["zvl64b"],
    "zvl64b" => ["zvl32b"]
  }

  # Recognized LLVM 22/23/24 & Mojo 1.3.0 experimental RISC-V extensions
  # that use the "experimental-" feature prefix in -mattr/--target-features.
  # Only these names strip "experimental-"; unrecognized -experimental-<ratified>
  # and bare -<experimental> disables are ignored to match LLVM behavior.
  # Note: zicfiss is ratified in Mojo 1.3.0 (LLVM 24) and intentionally omitted.
  @riscv64_experimental_exts MapSet.new([
                               "p",
                               "rvm23u32",
                               "smcsps",
                               "smehv",
                               "smidctrl",
                               "smijt",
                               "smip",
                               "smnip",
                               "smpmpmt",
                               "sscsps",
                               "ssehv",
                               "ssidctrl",
                               "ssijt",
                               "ssip",
                               "ssnip",
                               "svukte",
                               "xqccmi",
                               "xqccmt",
                               "xrivosvisni",
                               "xrivosvizip",
                               "xsfmclic",
                               "xsfsclic",
                               "y",
                               "zibi",
                               "zicfilp",
                               "zilx",
                               "zvabd",
                               "zvbc32e",
                               "zvdot4a8i",
                               "zvfbdota32f",
                               "zvfbfa",
                               "zvfofp8min",
                               "zvfqwbdota8f",
                               "zvfqwdota8f",
                               "zvfwbdota16bf",
                               "zvfwdota16bf",
                               "zvkgs",
                               "zvqdotq",
                               "zvqwbdota16i",
                               "zvqwbdota8i",
                               "zvqwdota16i",
                               "zvqwdota8i",
                               "zvvfmm",
                               "zvvmm",
                               "zvvmtls",
                               "zvvmttls",
                               "zvzip",
                               "zyhybrid"
                             ])

  # Extensions that used the "experimental-" prefix in LLVM 23 and were ratified
  # without the prefix in Mojo 1.3.0 (LLVM 24). Both spellings expand their LLVM
  # implications, while disable matching tracks which spelling enabled them.
  @riscv64_dual_spelling_exts MapSet.new(["zicfiss"])

  # Explicit ratified 1.0 RISC-V supervisor/debug/hypervisor extensions
  # (verified against LLVM/Clang 23.1.6 RISCVISAInfo). Any unlisted, draft, or
  # experimental s* extension preserves its versioned token and fails closed.
  @riscv64_ratified_supervisor_exts MapSet.new([
                                      "sdext",
                                      "sdtrig",
                                      "sha",
                                      "shcounterenw",
                                      "shgatpa",
                                      "shlcofideleg",
                                      "shtvala",
                                      "shvsatpa",
                                      "shvstvala",
                                      "shvstvecd",
                                      "smaia",
                                      "smcdeleg",
                                      "smcntrpmf",
                                      "smcsrind",
                                      "smctr",
                                      "smdbltrp",
                                      "smepmp",
                                      "smmpm",
                                      "smnpm",
                                      "smrnmi",
                                      "smstateen",
                                      "ssaia",
                                      "ssccfg",
                                      "ssccptr",
                                      "sscofpmf",
                                      "sscounterenw",
                                      "sscsrind",
                                      "ssctr",
                                      "ssdbltrp",
                                      "ssnpm",
                                      "sspm",
                                      "ssqosid",
                                      "ssstateen",
                                      "ssstrict",
                                      "sstc",
                                      "sstvala",
                                      "sstvecd",
                                      "ssu64xl",
                                      "supm",
                                      "svade",
                                      "svadu",
                                      "svbare",
                                      "svinval",
                                      "svnapot",
                                      "svpbmt",
                                      "svrsw60t59b",
                                      "svvptc"
                                    ])

  @riscv64_vec_provider_exts MapSet.new([
                               "v",
                               "zve32x",
                               "zve32f",
                               "zve64x",
                               "zve64f",
                               "zve64d"
                             ])

  # Benign baseline, implied-subextension, architectural HINT, and informational
  # memory-model/timing tokens that never emit trapping user-mode instructions
  # beyond the tracked Silico.CPU feature atoms. Any other enabled lowercase
  # RISC-V extension token fails closed as an explicit required constraint.
  @riscv64_benign_tokens MapSet.new([
                           "64bit",
                           "i",
                           "g",
                           "b",
                           "h",
                           "zicsr",
                           "zifencei",
                           "zihintpause",
                           "zihintntl",
                           "zicbop",
                           "zicntr",
                           "zihpm",
                           "zic64b",
                           "ziccamoa",
                           "ziccif",
                           "zicclsm",
                           "ziccrse",
                           "za64rs",
                           "zama16b",
                           "zkt"
                         ])

  # Composite RISC-V bundle extensions satisfied on a host when all of their
  # constituent sub-extensions are reported (for example via Linux /proc/cpuinfo,
  # which typically lists individual extensions rather than bundles).
  @riscv64_bundle_constituents %{
    "zce" => ["zca", "zcb", "zcmp", "zcmt"],
    "xsfmm32a" => ["xsfmm32a16f", "xsfmm32a32f", "xsfmm32a8i"],
    "zk" => ["zbkb", "zbkc", "zbkx", "zknd", "zkne", "zknh", "zkr", "zkt"],
    "zkn" => ["zbkb", "zbkc", "zbkx", "zknd", "zkne", "zknh"],
    "zks" => ["zbkb", "zbkc", "zbkx", "zksed", "zksh"],
    "zvkn" => ["zvkned", "zvknhb", "zvkb", "zvkt"],
    "zvknc" => ["zvkned", "zvknhb", "zvkb", "zvkt", "zvbc"],
    "zvkng" => ["zvkned", "zvknhb", "zvkb", "zvkt", "zvkg"],
    "zvks" => ["zvksed", "zvksh", "zvkb", "zvkt"],
    "zvksc" => ["zvksed", "zvksh", "zvkb", "zvkt", "zvbc"],
    "zvksg" => ["zvksed", "zvksh", "zvkb", "zvkt", "zvkg"]
  }

  # Architectural host-evidence implications: a host reporting any parent key
  # strictly implements all listed sub-extensions (for example zvbb -> zvkb,
  # composite crypto bundles -> their constituent sub-extensions, and vendor
  # parent extensions -> their LLVM prerequisite sub-extensions).
  @riscv64_host_ext_implies %{
    "rvm" => ["zmmul"],
    "m" => ["zmmul"],
    "rva" => ["zaamo", "zalrsc"],
    "a" => ["zaamo", "zalrsc"],
    "rvc" => ["zca"],
    "c" => ["zca"],
    "g" => ["d"],
    "q" => ["d"],
    "v" => ["d"],
    "zve64d" => ["d"],
    "zabha" => ["zaamo"],
    "zacas" => ["zaamo"],
    "zcb" => ["zca"],
    "zcd" => ["zca", "d"],
    "zcmop" => ["zca"],
    "zcmp" => ["zca"],
    "zcmt" => ["zca"],
    "zce" => ["zca", "zcb", "zcmp", "zcmt"],
    "zicfiss" => ["zimop"],
    "zbc" => ["zbkc"],
    "zfh" => ["zfhmin"],
    "zvfh" => ["zvfhmin", "zfhmin"],
    "zvfbfwma" => ["zvfbfmin", "zfbfmin"],
    "zvfbfa" => ["zfbfmin"],
    "zvbb" => ["zvkb"],
    "zvkgs" => ["zvkg"],
    "zvknhb" => ["zvknha"],
    "zk" => ["zkn", "zkr", "zkt"],
    "zkn" => ["zbkb", "zbkc", "zbkx", "zknd", "zkne", "zknh"],
    "zks" => ["zbkb", "zbkc", "zbkx", "zksed", "zksh"],
    "zvkn" => ["zvkned", "zvknhb", "zvkb", "zvkt"],
    "zvknc" => ["zvkn", "zvbc", "zvkned", "zvknhb", "zvkb", "zvkt"],
    "zvkng" => ["zvkn", "zvkg", "zvkned", "zvknhb", "zvkb", "zvkt"],
    "zvks" => ["zvksed", "zvksh", "zvkb", "zvkt"],
    "zvksc" => ["zvks", "zvbc", "zvksed", "zvksh", "zvkb", "zvkt"],
    "zvksg" => ["zvks", "zvkg", "zvksed", "zvksh", "zvkb", "zvkt"],
    "xqccmp" => ["zca"],
    "xqccmt" => ["zca"],
    "xsfmm128t" => ["xsfmmbase"],
    "xsfmm64t" => ["xsfmmbase"],
    "xsfmm32t" => ["xsfmmbase"],
    "xsfmm16t" => ["xsfmmbase"],
    "xsfmm32a" => ["xsfmm32a16f", "xsfmm32a32f", "xsfmm32a8i", "xsfmmbase"],
    "xsfmm32a16f" => ["xsfmmbase"],
    "xsfmm32a32f" => ["xsfmmbase"],
    "xsfmm32a8f" => ["xsfmmbase"],
    "xsfmm32a8i" => ["xsfmmbase"],
    "xsfmm64a64f" => ["xsfmmbase", "zve64d"],
    "xsfvfexp16e" => ["zvfh", "zvfhmin", "zfhmin"],
    "xsfvfwmaccqqq" => ["zvfbfmin"],
    "xsfvfexpa64e" => ["xsfvfexpa", "zve64d"]
  }

  @riscv64_single_letter_exts MapSet.new([
                                "m",
                                "a",
                                "f",
                                "d",
                                "q",
                                "l",
                                "c",
                                "b",
                                "k",
                                "j",
                                "t",
                                "p",
                                "v",
                                "n",
                                "h",
                                "y"
                              ])

  # Ratified version pairs for standard RISC-V extensions whose ratified major
  # version is not 1.0 (or that accept historical 2.0 alongside 2.1/2.2 from GCC/LLVM).
  # All other standard z*/s* extensions have ratified version 1.0; any non-ratified
  # major/draft version is preserved as an explicit fail-closed versioned constraint.
  @riscv64_ratified_versions %{
    "m" => [{2, 0}],
    "a" => [{2, 0}, {2, 1}],
    "f" => [{2, 0}, {2, 2}],
    "d" => [{2, 0}, {2, 2}],
    "q" => [{2, 0}, {2, 2}],
    "c" => [{2, 0}],
    "b" => [{1, 0}],
    "v" => [{1, 0}],
    "h" => [{1, 0}],
    "zicsr" => [{2, 0}],
    "zifencei" => [{2, 0}],
    "zicntr" => [{2, 0}],
    "zihpm" => [{2, 0}],
    "zihintpause" => [{2, 0}]
  }

  # Canonical RISC-V ELF psABI / LLVM RISCVISAUtils extension ordering rank.
  @riscv64_std_ext_order %{
    "i" => 0,
    "e" => 1,
    "m" => 2,
    "a" => 3,
    "f" => 4,
    "d" => 5,
    "q" => 6,
    "l" => 7,
    "c" => 8,
    "b" => 9,
    "k" => 10,
    "j" => 11,
    "t" => 12,
    "p" => 13,
    "v" => 14,
    "n" => 15,
    "h" => 16,
    "y" => 17
  }

  @riscv64_rv32_only_exts [
    "zcf",
    "zilsd",
    "zclsd",
    "xwchc",
    "xqccmi",
    "xqci",
    "xqcia",
    "xqciac",
    "xqcibi",
    "xqcibm",
    "xqcicli",
    "xqcicm",
    "xqcics",
    "xqcicsr",
    "xqciint",
    "xqciio",
    "xqcilb",
    "xqcili",
    "xqcilia",
    "xqcilo",
    "xqcilsm",
    "xqcisim",
    "xqcisls",
    "xqcisync"
  ]

  @riscv64_fp_reg_exts MapSet.new([
                         "f",
                         "g",
                         "d",
                         "q",
                         "zfh",
                         "zfhmin",
                         "zfbfmin",
                         "zfa",
                         "zcd",
                         "v",
                         "zve32f",
                         "zve64f",
                         "zve64d",
                         "zvfh",
                         "zvfhmin",
                         "zvfbfmin",
                         "zvfbfwma",
                         "zvfbfa"
                       ])

  @riscv64_zfinx_exts MapSet.new(["zfinx", "zdinx", "zhinx", "zhinxmin"])

  @riscv64_d_implying_exts MapSet.new(["d", "g", "q", "v", "zve64d"])

  @riscv64_zcd_incompatible_exts MapSet.new(["zcmp", "zcmt", "zce", "xqccmp", "xqccmt"])

  @riscv64_y_incompatible_exts MapSet.new(["zcd", "zcmp", "zcmt", "zce", "xqccmp", "xqccmt"])

  @supported_riscv64_cpus [
    "generic-rv64",
    "sifive-u74",
    "sifive-p550",
    "sifive-p670",
    "sifive-p870-d",
    "sifive-x280",
    "spacemit-x60",
    "spacemit-x100",
    "tt-ascalon-x",
    "xiangshan-kunminghu",
    "xt-c920v2"
  ]

  # Conservative mapping from Silico.CPU microarchitecture/brand identifiers to
  # Mojo-supported riscv64 --target-cpu names paired with BOTH required Silico.CPU
  # ISA feature atoms AND required VLEN/trapping constraints matching Mojo's
  # --print-effective-target output for each CPU. Profiles requiring VLEN>=256
  # or trapping extensions fail closed on hosts lacking positive ISA/VLEN evidence
  # (falling back safely to "generic-rv64").
  @riscv64_cpu_profiles [
    {
      "sifive-p870-d",
      ["p870-d", "p870d", "p870_d"],
      [
        :rva,
        :rvc,
        :rvd,
        :rvf,
        :rvm,
        :v1_0,
        :zba,
        :zbb,
        :zbs,
        :zfh,
        :zfhmin,
        :zicbom,
        :zicboz,
        :zicond,
        :zvbb,
        :zvbc,
        :zvkn,
        :zvknha
      ],
      [
        "zawrs",
        "zcb",
        "zcd",
        "zcmop",
        "zfa",
        "zfbfmin",
        "zimop",
        "zkr",
        "zvfbfmin",
        "zvfbfwma",
        "zvfh",
        "zvfhmin",
        "zvkb",
        "zvkg",
        "zvknc",
        "zvkned",
        "zvkng",
        "zvknhb",
        "zvks",
        "zvksc",
        "zvksed",
        "zvksg",
        "zvksh",
        "zvkt",
        "zvl128b"
      ]
    },
    {
      "sifive-p670",
      ["p670"],
      [
        :rva,
        :rvc,
        :rvd,
        :rvf,
        :rvm,
        :v1_0,
        :zba,
        :zbb,
        :zbs,
        :zfhmin,
        :zicbom,
        :zicboz,
        :zvbb,
        :zvbc,
        :zvkn,
        :zvknha
      ],
      [
        "zcd",
        "zvkb",
        "zvkg",
        "zvknc",
        "zvkned",
        "zvkng",
        "zvknhb",
        "zvks",
        "zvksc",
        "zvksed",
        "zvksg",
        "zvksh",
        "zvkt",
        "zvl128b"
      ]
    },
    {
      "sifive-p550",
      ["p550"],
      [:rva, :rvc, :rvd, :rvf, :rvm, :zba, :zbb],
      ["zcd"]
    },
    {
      "sifive-u74",
      ["u74"],
      [:rva, :rvc, :rvd, :rvf, :rvm],
      ["zcd"]
    },
    {
      "sifive-x280",
      ["x280"],
      [:rva, :rvc, :rvd, :rvf, :rvm, :v1_0, :zba, :zbb, :zfh, :zfhmin],
      ["zcd", "zvfh", "zvfhmin", "zvl512b"]
    },
    {
      "spacemit-x100",
      ["spacemit,x100", "spacemit-x100", "spacemit x100"],
      [
        :rva,
        :rvc,
        :rvd,
        :rvf,
        :rvm,
        :v1_0,
        :zba,
        :zbb,
        :zbs,
        :zfh,
        :zfhmin,
        :zicbom,
        :zicboz,
        :zicond,
        :zvbb,
        :zvbc,
        :zvkn,
        :zvknha
      ],
      [
        "xsmtvdot",
        "zawrs",
        "zbc",
        "zbkc",
        "zcb",
        "zcd",
        "zcmop",
        "zfa",
        "zfbfmin",
        "zimop",
        "zvfbfmin",
        "zvfbfwma",
        "zvfh",
        "zvfhmin",
        "zvkb",
        "zvkg",
        "zvknc",
        "zvkned",
        "zvkng",
        "zvknhb",
        "zvks",
        "zvksc",
        "zvksed",
        "zvksg",
        "zvksh",
        "zvkt",
        "zvl256b"
      ]
    },
    {
      "spacemit-x60",
      ["spacemit,x60", "spacemit-x60", "spacemit x60", "k1-x60"],
      [
        :rva,
        :rvc,
        :rvd,
        :rvf,
        :rvm,
        :v1_0,
        :zba,
        :zbb,
        :zbs,
        :zfh,
        :zfhmin,
        :zicbom,
        :zicboz,
        :zicond
      ],
      ["xsmtvdot", "zbc", "zbkc", "zcd", "zvfh", "zvfhmin", "zvkt", "zvl256b"]
    },
    {
      "tt-ascalon-x",
      ["ascalon"],
      [
        :rva,
        :rvc,
        :rvd,
        :rvf,
        :rvm,
        :v1_0,
        :zba,
        :zbb,
        :zbs,
        :zfh,
        :zfhmin,
        :zicbom,
        :zicboz,
        :zicond,
        :zvbb,
        :zvbc,
        :zvkn,
        :zvknha
      ],
      [
        "zawrs",
        "zcb",
        "zcd",
        "zcmop",
        "zfa",
        "zfbfmin",
        "zimop",
        "zkr",
        "zvfbfmin",
        "zvfbfwma",
        "zvfh",
        "zvfhmin",
        "zvkb",
        "zvkg",
        "zvknc",
        "zvkned",
        "zvkng",
        "zvknhb",
        "zvkt",
        "zvl256b"
      ]
    },
    {
      "xiangshan-kunminghu",
      ["kunminghu"],
      [
        :rva,
        :rvc,
        :rvd,
        :rvf,
        :rvm,
        :v1_0,
        :zba,
        :zbb,
        :zbs,
        :zfh,
        :zfhmin,
        :zicbom,
        :zicboz,
        :zicond,
        :zvbb
      ],
      [
        "zacas",
        "zawrs",
        "zbc",
        "zbkb",
        "zbkc",
        "zbkx",
        "zcb",
        "zcd",
        "zcmop",
        "zfa",
        "zimop",
        "zkn",
        "zknd",
        "zkne",
        "zknh",
        "zks",
        "zksed",
        "zksh",
        "zvfh",
        "zvfhmin",
        "zvkb",
        "zvkt",
        "zvl128b"
      ]
    },
    {
      "xt-c920v2",
      ["c920v2", "c920-v2", "c920_v2"],
      [
        :rva,
        :rvc,
        :rvd,
        :rvf,
        :rvm,
        :v1_0,
        :zba,
        :zbb,
        :zbs,
        :zfh,
        :zfhmin,
        :zicbom,
        :zicboz,
        :zicond
      ],
      [
        "xtheadba",
        "xtheadbb",
        "xtheadbs",
        "xtheadcmo",
        "xtheadcondmov",
        "xtheadfmemidx",
        "xtheadmac",
        "xtheadmemidx",
        "xtheadmempair",
        "xtheadsync",
        "xtheadvdot",
        "zawrs",
        "zbc",
        "zbkc",
        "zcb",
        "zcd",
        "zcmop",
        "zfa",
        "zfbfmin",
        "zimop",
        "zvfbfmin",
        "zvfbfwma",
        "zvfh",
        "zvfhmin",
        "zvl128b"
      ]
    }
  ]

  @doc """
  Returns the host CPU topology snapshot from `Silico.CPU`, or `:error` on failure.
  """
  @spec cpu_topology() :: {:ok, Silico.CPU.Types.Topology.t()} | :error
  def cpu_topology do
    case Silico.CPU.topology() do
      {:ok, topo} -> {:ok, topo}
      _ -> :error
    end
  rescue
    _ -> :error
  end

  @doc """
  Returns the host CPU brand string from `Silico.CPU`, or `nil` when unavailable.
  """
  @spec cpu_brand() :: String.t() | nil
  def cpu_brand do
    case cpu_topology() do
      {:ok, %{host: %{brand: brand}}} when is_binary(brand) ->
        trimmed = String.trim(brand)
        if trimmed == "", do: nil, else: trimmed

      _ ->
        nil
    end
  end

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
      |> evaluate_riscv64_effective_tokens()
      |> classify_riscv64_tokens()
      |> elem(0)
    else
      {aliases, feature_map, disable_deps} = arch_feature_tables(arch)

      if map_size(feature_map) == 0 do
        []
      else
        implies_map = arch_enable_implies(arch)

        lines
        |> Enum.flat_map(&extract_flag_value(&1, "--target-features"))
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
      |> evaluate_riscv64_effective_tokens()
      |> classify_riscv64_tokens()
      |> elem(1)
    end
  end

  def extract_required_cpu_constraints(_, _), do: []

  @doc false
  @spec parse_riscv64_arch_string(term()) :: {:ok, [String.t()]} | {:error, String.t()}
  def parse_riscv64_arch_string(arch_str) when is_binary(arch_str) do
    cond do
      arch_str == "" or arch_str != String.trim(arch_str) ->
        {:error, "empty or whitespace-padded RISC-V arch string"}

      not Regex.match?(~r/\A[a-z0-9_]+\z/i, arch_str) ->
        {:error, "invalid characters in RISC-V arch string #{inspect(arch_str)}"}

      true ->
        case String.downcase(arch_str) do
          "rv64" <> rest when rest != "" ->
            segments = String.split(rest, "_")

            if Enum.any?(segments, &(&1 == "")) do
              {:error, "empty underscore segment in RISC-V arch string #{inspect(arch_str)}"}
            else
              [base_seg | ext_segs] = segments

              with {:ok, rev_base_tokens, seen} <- parse_riscv64_base_segment(base_seg),
                   {:ok, tokens, final_seen} <-
                     parse_riscv64_ext_segments(ext_segs, rev_base_tokens, seen),
                   :ok <- validate_riscv64_extension_compatibility(final_seen) do
                {:ok, tokens}
              end
            end

          _ ->
            {:error,
             "RISC-V arch string must start with rv64 base ISA (got #{inspect(arch_str)})"}
        end
    end
  end

  def parse_riscv64_arch_string(other) do
    {:error, "invalid RISC-V arch string #{inspect(other)}"}
  end

  @doc false
  @spec parse_riscv64_elf_arch_string(term()) :: {:ok, [String.t()]} | {:error, String.t()}
  def parse_riscv64_elf_arch_string(arch_str) when is_binary(arch_str) do
    cond do
      arch_str == "" or arch_str != String.trim(arch_str) ->
        {:error, "empty or whitespace-padded ELF Tag_RISCV_arch string"}

      not Regex.match?(~r/\A[a-z0-9_]+\z/, arch_str) ->
        {:error, "invalid or non-lowercase characters in ELF Tag_RISCV_arch #{inspect(arch_str)}"}

      true ->
        case arch_str do
          "rv64" <> rest when rest != "" ->
            segments = String.split(rest, "_")

            if Enum.any?(segments, &(&1 == "")) do
              {:error, "empty underscore segment in ELF Tag_RISCV_arch #{inspect(arch_str)}"}
            else
              [base_seg | ext_segs] = segments

              with {:ok, base_tok, seen} <- parse_riscv64_elf_base_segment(base_seg),
                   {:ok, tokens, final_seen} <-
                     parse_riscv64_elf_ext_segments(
                       ext_segs,
                       [base_tok],
                       seen,
                       riscv64_elf_ext_sort_key(base_tok)
                     ),
                   :ok <- validate_riscv64_extension_compatibility(final_seen) do
                {:ok, tokens}
              end
            end

          _ ->
            {:error,
             "ELF Tag_RISCV_arch must start with normalized rv64 base ISA (got #{inspect(arch_str)})"}
        end
    end
  end

  def parse_riscv64_elf_arch_string(other) do
    {:error, "invalid ELF Tag_RISCV_arch #{inspect(other)}"}
  end

  @doc false
  @spec extract_riscv64_arch_string_requirements_checked(String.t() | nil) ::
          {:ok, {[atom()], [String.t()]}} | {:error, String.t()}
  def extract_riscv64_arch_string_requirements_checked(arch_str) do
    with {:ok, tokens} <- parse_riscv64_arch_string(arch_str) do
      expanded =
        tokens
        |> Enum.reduce(MapSet.new(), fn tok, acc ->
          riscv64_enable_closure(tok, acc)
        end)
        |> riscv64_synthesize_bundles()

      {:ok, classify_riscv64_tokens(expanded)}
    end
  end

  @doc false
  @spec extract_riscv64_arch_string_requirements(String.t() | nil) :: {[atom()], [String.t()]}
  def extract_riscv64_arch_string_requirements(arch_str) do
    case extract_riscv64_arch_string_requirements_checked(arch_str) do
      {:ok, reqs} -> reqs
      {:error, _} -> {[], []}
    end
  end

  @doc false
  @spec merge_riscv64_constraints([String.t()], [String.t()]) :: [String.t()]
  def merge_riscv64_constraints(c1, c2) when is_list(c1) and is_list(c2) do
    all =
      (c1 ++ c2)
      |> Enum.filter(&(is_binary(&1) and String.trim(&1) != ""))
      |> Enum.map(&String.downcase(String.trim(&1)))

    {vlen_bits, others} =
      Enum.reduce(all, {0, []}, fn tok, {max_bits, acc} ->
        case riscv64_any_vlen_bits(tok) do
          bits when is_integer(bits) -> {max(max_bits, bits), acc}
          nil -> {max_bits, [tok | acc]}
        end
      end)

    final = if vlen_bits > 0, do: ["zvl#{vlen_bits}b" | others], else: others
    final |> Enum.uniq() |> Enum.sort()
  end

  @doc """
  Checks whether the current host CPU provides positive evidence for all additional
  trapping constraints returned by `extract_required_cpu_constraints/1`.

  Fails closed whenever `required_constraints` is non-empty and host topology
  evidence is unavailable or incomplete.
  """
  @spec check_cpu_constraints([String.t()]) :: :ok | {:error, [String.t()]}
  def check_cpu_constraints([]), do: :ok

  def check_cpu_constraints(required_constraints) when is_list(required_constraints) do
    if not proper_list?(required_constraints) do
      {:error, ["invalid_constraints"]}
    else
      normalized = normalize_constraint_list(required_constraints)

      if normalized == [] do
        :ok
      else
        case cpu_topology() do
          {:ok, topo} ->
            enriched = enrich_riscv64_host_topology(topo)
            check_cpu_constraints_against_topology(normalized, enriched)

          :error ->
            {:error, normalized}
        end
      end
    end
  end

  @doc """
  Pure variant of `check_cpu_constraints/1` against an explicit topology map.

  Fails closed for non-empty trapping constraints even when `probe.method == :beam`
  unless positive host ISA/VLEN evidence satisfies every constraint.
  """
  @spec check_cpu_constraints_against_topology([String.t()], map() | :error) ::
          :ok | {:error, [String.t()]}
  def check_cpu_constraints_against_topology([], _topo), do: :ok

  def check_cpu_constraints_against_topology(required_constraints, topo)
      when is_list(required_constraints) and is_map(topo) do
    if not proper_list?(required_constraints) do
      {:error, ["invalid_constraints"]}
    else
      normalized = normalize_constraint_list(required_constraints)

      if normalized == [] do
        :ok
      else
        {host_ext_set, host_vlen_bits} = extract_host_riscv64_constraint_evidence(topo)

        missing =
          normalized
          |> Enum.flat_map(fn constraint ->
            case riscv64_any_vlen_bits(constraint) do
              req_bits when is_integer(req_bits) and req_bits >= 256 ->
                if is_integer(host_vlen_bits) and host_vlen_bits >= req_bits,
                  do: [],
                  else: [constraint]

              req_bits when is_integer(req_bits) ->
                ok? =
                  if is_integer(host_vlen_bits) and host_vlen_bits > 0 do
                    host_vlen_bits >= req_bits
                  else
                    riscv64_host_satisfies_constraint?(host_ext_set, constraint) or
                      (req_bits <= 128 and MapSet.member?(host_ext_set, "v1_0"))
                  end

                if ok?, do: [], else: [constraint]

              nil ->
                ext_missing =
                  if riscv64_host_satisfies_constraint?(host_ext_set, constraint),
                    do: [],
                    else: [constraint]

                implied_vlen = riscv64_implied_min_vlen_bits(constraint)

                vlen_missing =
                  if implied_vlen > 0 and is_integer(host_vlen_bits) and host_vlen_bits > 0 and
                       host_vlen_bits < implied_vlen do
                    ["zvl#{implied_vlen}b"]
                  else
                    []
                  end

                ext_missing ++ vlen_missing
            end
          end)
          |> Enum.uniq()
          |> Enum.sort()

        if missing == [], do: :ok, else: {:error, missing}
      end
    end
  end

  def check_cpu_constraints_against_topology(required_constraints, _topo)
      when is_list(required_constraints) do
    if proper_list?(required_constraints) do
      case normalize_constraint_list(required_constraints) do
        [] -> :ok
        normalized -> {:error, normalized}
      end
    else
      {:error, ["invalid_constraints"]}
    end
  end

  @doc false
  @spec check_riscv64_rvv_compatibility([atom()]) :: :ok | {:error, [atom()]}
  def check_riscv64_rvv_compatibility(required_features) when is_list(required_features) do
    if proper_list?(required_features) and :v1_0 in required_features do
      case cpu_topology() do
        {:ok, topo} -> check_riscv64_rvv_compatibility_against_topology(required_features, topo)
        :error -> :ok
      end
    else
      :ok
    end
  end

  @doc false
  @spec check_riscv64_rvv_compatibility_against_topology([atom()], map()) ::
          :ok | {:error, [atom()]}
  def check_riscv64_rvv_compatibility_against_topology(required_features, topo)
      when is_list(required_features) and is_map(topo) do
    if proper_list?(required_features) and :v1_0 in required_features and
         topology_has_rvv071?(topo) do
      {:error, [:v1_0]}
    else
      :ok
    end
  end

  @doc """
  Checks whether the current host CPU supports all `required_features`.

  Returns `:ok` if all required features are present (or when the CPU probe
  degraded to `:beam` with empty ISA visibility), or `{:error, missing}` when
  one or more required ISA features are provably absent on the host.
  """
  @spec check_cpu_features([atom()]) :: :ok | {:error, [atom()]}
  def check_cpu_features([]), do: :ok

  def check_cpu_features(required_features) when is_list(required_features) do
    case cpu_topology() do
      {:ok, topo} ->
        check_cpu_features_against_topology(
          required_features,
          enrich_riscv64_host_topology(topo)
        )

      :error ->
        :ok
    end
  end

  @doc """
  Pure variant of `check_cpu_features/1` against an explicit topology struct.
  """
  @spec check_cpu_features_against_topology([atom()], map()) :: :ok | {:error, [atom()]}
  def check_cpu_features_against_topology([], _topo), do: :ok

  def check_cpu_features_against_topology(required_features, topo)
      when is_list(required_features) and is_map(topo) do
    method =
      case Map.get(topo, :probe) do
        %{} = probe -> Map.get(probe, :method)
        _ -> nil
      end

    host_features =
      case Map.get(topo, :isa) do
        %{} = isa -> Map.get(isa, :features) || []
        _ -> []
      end

    cond do
      method == :beam or host_features == [] ->
        :ok

      true ->
        host_set = MapSet.new(host_features)

        missing =
          required_features
          |> Enum.filter(&valid_feature_atom?/1)
          |> Enum.reject(&MapSet.member?(host_set, &1))
          |> Enum.uniq()
          |> Enum.sort()

        if missing == [], do: :ok, else: {:error, missing}
    end
  end

  @doc false
  @spec valid_feature_atom?(term()) :: boolean()
  def valid_feature_atom?(f), do: is_atom(f) and not is_nil(f) and not is_boolean(f)

  @doc """
  Resolves the CPU scheduling policy (`:auto`, `:performance`, or `:all`) from
  `opts`, application config `:cpu_scheduling`, or `DFM_CPU_SCHEDULING`
  (in that precedence order, matching `Toolchain.config_value/4`).
  """
  @spec cpu_scheduling_mode(keyword()) :: :auto | :performance | :all
  def cpu_scheduling_mode(opts \\ []) when is_list(opts) do
    raw = Toolchain.config_value(opts, :cpu_scheduling, "DFM_CPU_SCHEDULING", :auto)

    case raw do
      m when m in [:auto, :performance, :all] ->
        m

      s when is_binary(s) ->
        case String.downcase(String.trim(s)) do
          "auto" ->
            :auto

          "performance" ->
            :performance

          "all" ->
            :all

          _ ->
            raise ArgumentError,
                  "invalid :cpu_scheduling: #{inspect(raw)}, expected :auto, :performance, or :all"
        end

      other ->
        raise ArgumentError,
              "invalid :cpu_scheduling: #{inspect(other)}, expected :auto, :performance, or :all"
    end
  end

  @doc """
  Resolves an optional CPU worker thread override from `opts[:cpu_threads]`,
  application config `:cpu_threads`, or `DFM_CPU_THREADS`.
  """
  @spec cpu_threads_override(keyword()) :: pos_integer() | nil
  def cpu_threads_override(opts \\ []) when is_list(opts) do
    raw = Toolchain.config_value(opts, :cpu_threads, "DFM_CPU_THREADS", nil)

    case raw do
      nil ->
        nil

      n when is_integer(n) and n >= 1 ->
        n

      s when is_binary(s) ->
        trimmed = String.trim(s)

        if trimmed == "" do
          nil
        else
          case Integer.parse(trimmed) do
            {n, ""} when n >= 1 ->
              n

            _ ->
              raise ArgumentError,
                    "invalid :cpu_threads: #{inspect(raw)}, expected a positive integer"
          end
        end

      other ->
        raise ArgumentError,
              "invalid :cpu_threads: #{inspect(other)}, expected a positive integer"
    end
  end

  @doc """
  Returns the cached CPU execution plan `%{threads: pos_integer(), cpu_ids_bin: binary() | nil}`
  for the active `:cpu_scheduling` policy, optional `:cpu_threads` / `DFM_CPU_THREADS`
  override, and online BEAM scheduler count.
  """
  @spec cpu_execution_plan(keyword()) :: %{threads: pos_integer(), cpu_ids_bin: binary() | nil}
  def cpu_execution_plan(opts \\ []) when is_list(opts) do
    mode = cpu_scheduling_mode(opts)
    schedulers = max(1, System.schedulers_online())
    threads_override = cpu_threads_override(opts)

    Coordinator.fetch_or_store(
      {__MODULE__, :cpu_execution_plan, mode, schedulers, threads_override},
      fn ->
        base =
          case cpu_topology() do
            {:ok, topo} -> {:store, compute_cpu_execution_plan(topo, schedulers, mode)}
            :error -> {:skip, %{threads: schedulers, cpu_ids_bin: nil}}
          end

        case {base, threads_override} do
          {{tag, plan}, nil} ->
            {tag, plan}

          {{tag, plan}, n} ->
            cpu_ids_bin =
              if is_binary(plan.cpu_ids_bin) and n <= div(byte_size(plan.cpu_ids_bin), 4) do
                plan.cpu_ids_bin
              else
                nil
              end

            {tag, %{threads: n, cpu_ids_bin: cpu_ids_bin}}
        end
      end
    )
  end

  @doc """
  Returns the encoded little-endian `uint32` CPU ID binary for Linux affinity
  pinning under the active `:cpu_scheduling` policy, or `nil` when unrestricted.
  """
  @spec cpu_affinity_bin(keyword()) :: binary() | nil
  def cpu_affinity_bin(opts \\ []) when is_list(opts) do
    if :os.type() == {:unix, :linux} do
      cpu_execution_plan(opts).cpu_ids_bin
    else
      nil
    end
  end

  @doc """
  Returns the default worker thread count for parallel CPU kernels, cached per
  scheduling policy and online BEAM scheduler count.
  """
  @spec default_cpu_threads(keyword()) :: pos_integer()
  def default_cpu_threads(opts \\ []) when is_list(opts) do
    cpu_execution_plan(opts).threads
  end

  @doc """
  Pure computation of default parallel CPU threads from a `Silico.CPU` topology
  snapshot and online BEAM scheduler count (using `:all` scheduling semantics).
  """
  @spec compute_default_cpu_threads(map(), pos_integer()) :: pos_integer()
  def compute_default_cpu_threads(topo, schedulers_online)
      when is_map(topo) and is_integer(schedulers_online) and schedulers_online >= 1 do
    compute_cpu_execution_plan(topo, schedulers_online, :all).threads
  end

  @doc """
  Pure computation of `%{threads, cpu_ids_bin}` from a `Silico.CPU` topology
  snapshot, online BEAM scheduler count, and `:auto | :performance | :all` policy.
  """
  @spec compute_cpu_execution_plan(map(), pos_integer(), :auto | :performance | :all) ::
          %{threads: pos_integer(), cpu_ids_bin: binary() | nil}
  def compute_cpu_execution_plan(topo, schedulers_online, mode \\ :auto)
      when is_map(topo) and is_integer(schedulers_online) and schedulers_online >= 1 and
             mode in [:auto, :performance, :all] do
    host_os =
      case Map.get(topo, :host) do
        %{} = host -> Map.get(host, :os)
        _ -> nil
      end

    quota_cap = cgroup_quota_cap(topo)
    active_aff_ids = active_affinity_cpu_ids(topo)

    selected_perf_ids =
      case {host_os, mode} do
        {:linux, :auto} -> auto_performance_cpu_ids(topo)
        {:linux, :performance} -> performance_cpu_ids(topo)
        {:macos, :performance} -> performance_cpu_ids(topo)
        _ -> []
      end

    use_perf_subset? =
      selected_perf_ids != [] and
        ((host_os == :linux and
            (active_aff_ids == [] or length(selected_perf_ids) < length(active_aff_ids))) or
           host_os == :macos)

    if use_perf_subset? do
      phys_cap = physical_cores_in_ids(topo, selected_perf_ids)

      threads =
        [schedulers_online, phys_cap, quota_cap]
        |> Enum.filter(&(is_integer(&1) and &1 > 0))
        |> Enum.min(fn -> 1 end)
        |> max(1)

      cpu_ids_bin = if host_os == :linux, do: encode_cpu_ids(selected_perf_ids), else: nil
      %{threads: threads, cpu_ids_bin: cpu_ids_bin}
    else
      phys_cap = physical_cores_in_affinity(topo)

      threads =
        [schedulers_online, phys_cap, quota_cap]
        |> Enum.filter(&(is_integer(&1) and &1 > 0))
        |> Enum.min(fn -> 1 end)
        |> max(1)

      %{threads: threads, cpu_ids_bin: nil}
    end
  end

  @doc """
  Returns sorted performance-core CPU IDs that `:auto` should pin to on Linux.

  Excludes efficiency tiers only when kernel CPU capacity telemetry confirms
  they are a marginal low-compute tail (per-core capacity `< 35%` of peak AND
  aggregate excluded capacity `< 20%` of total active capacity), avoiding
  work-stealing stragglers without discarding substantial multi-core throughput
  on balanced big.LITTLE designs (such as 4+4 Cortex-A76/A78 + A55 SoCs).
  """
  @spec auto_performance_cpu_ids(map()) :: [non_neg_integer()]
  def auto_performance_cpu_ids(topo) when is_map(topo) do
    levels = Map.get(topo, :perf_levels) || []

    case levels do
      [top | _] when length(levels) >= 2 ->
        top_cap = Map.get(top, :capacity)

        if is_integer(top_cap) and top_cap > 0 and
             Enum.all?(levels, fn l ->
               cap = Map.get(l, :capacity)
               is_integer(cap) and cap > 0
             end) do
          active = active_affinity_cpu_ids(topo)
          active_set = if active != [], do: MapSet.new(active), else: nil

          filter_active = fn ids ->
            ids
            |> Enum.filter(&(is_integer(&1) and &1 >= 0))
            |> Enum.uniq()
            |> then(fn list ->
              if active_set, do: Enum.filter(list, &MapSet.member?(active_set, &1)), else: list
            end)
          end

          {marginal_cap, total_cap, keep_ids} =
            Enum.reduce(levels, {0, 0, []}, fn level, {m_acc, t_acc, k_acc} ->
              ids = filter_active.(Map.get(level, :cpu_ids) || [])
              cap = Map.get(level, :capacity)
              phys = if ids == [], do: 0, else: physical_cores_in_ids(topo, ids)
              tier_cap = cap * phys

              if Map.get(level, :role) == :efficiency and cap * 100 < top_cap * 35 do
                {m_acc + tier_cap, t_acc + tier_cap, k_acc}
              else
                {m_acc, t_acc + tier_cap, k_acc ++ ids}
              end
            end)

          if marginal_cap > 0 and total_cap > 0 and marginal_cap * 5 < total_cap and
               keep_ids != [] do
            keep_ids |> Enum.uniq() |> Enum.sort()
          else
            []
          end
        else
          []
        end

      _ ->
        []
    end
  end

  @doc """
  Returns `true` when `level` represents a genuinely lower-compute efficiency
  core tier relative to the fastest performance tier `top_level`.

  Distinguishes true asymmetric big.LITTLE / P+E cores from homogeneous
  multi-CCD designs (such as dual-CCD 3D V-Cache CPUs with identical core
  microarchitecture, L1 caches, and near-identical boost clocks).
  """
  @spec efficiency_tier?(map(), map(), atom() | nil, atom() | nil) :: boolean()
  def efficiency_tier?(level, top_level, host_os, host_arch \\ nil)
      when is_map(level) and is_map(top_level) do
    if Map.get(level, :role) != :efficiency do
      false
    else
      cap = Map.get(level, :capacity)
      top_cap = Map.get(top_level, :capacity)
      uarch = Map.get(level, :microarch)
      top_uarch = Map.get(top_level, :microarch)
      l1d = Map.get(level, :l1d_bytes)
      top_l1d = Map.get(top_level, :l1d_bytes)
      l1i = Map.get(level, :l1i_bytes)
      top_l1i = Map.get(top_level, :l1i_bytes)
      freq = Map.get(level, :max_freq_khz)
      top_freq = Map.get(top_level, :max_freq_khz)

      cond do
        host_os == :macos ->
          true

        host_arch != :x86_64 and is_integer(cap) and cap > 0 and is_integer(top_cap) and
            top_cap > 0 ->
          cap * 100 < top_cap * 75

        is_binary(uarch) and uarch != "" and is_binary(top_uarch) and top_uarch != "" ->
          uarch != top_uarch

        (is_integer(l1d) and l1d > 0 and is_integer(top_l1d) and top_l1d > 0 and l1d != top_l1d) or
            (is_integer(l1i) and l1i > 0 and is_integer(top_l1i) and top_l1i > 0 and
               l1i != top_l1i) ->
          true

        is_integer(freq) and freq > 0 and is_integer(top_freq) and top_freq > 0 ->
          freq * 100 < top_freq * 85

        true ->
          false
      end
    end
  end

  @doc """
  Returns sorted OS logical CPU IDs belonging to non-efficiency performance
  tiers, intersected with the current process CPU affinity mask (when present).

  Returns `[]` when the topology has no true efficiency tiers or when the
  current affinity mask excludes all performance cores.
  """
  @spec performance_cpu_ids(map()) :: [non_neg_integer()]
  def performance_cpu_ids(topo) when is_map(topo) do
    levels = Map.get(topo, :perf_levels) || []

    {host_os, host_arch} =
      case Map.get(topo, :host) do
        %{} = host -> {Map.get(host, :os), Map.get(host, :arch)}
        _ -> {nil, nil}
      end

    case levels do
      [top | _rest] when length(levels) >= 2 ->
        has_eff? = Enum.any?(levels, &efficiency_tier?(&1, top, host_os, host_arch))

        if has_eff? do
          perf_ids =
            levels
            |> Enum.reject(&efficiency_tier?(&1, top, host_os, host_arch))
            |> Enum.flat_map(&(Map.get(&1, :cpu_ids) || []))
            |> Enum.filter(&(is_integer(&1) and &1 >= 0))
            |> Enum.uniq()

          active = active_affinity_cpu_ids(topo)

          filtered =
            if active != [] do
              active_set = MapSet.new(active)
              Enum.filter(perf_ids, &MapSet.member?(active_set, &1))
            else
              perf_ids
            end

          Enum.sort(filtered)
        else
          []
        end

      _ ->
        []
    end
  end

  @doc false
  @spec encode_cpu_ids([non_neg_integer()]) :: binary() | nil
  def encode_cpu_ids([]), do: nil

  def encode_cpu_ids(ids) when is_list(ids) do
    ids
    |> Enum.filter(&(is_integer(&1) and &1 >= 0 and &1 <= 65_535))
    |> Enum.uniq()
    |> Enum.sort()
    |> case do
      [] -> nil
      valid -> for id <- valid, into: <<>>, do: <<id::unsigned-little-32>>
    end
  end

  @doc """
  Resolves the NIF memory mode for `gpu_memory_mode: :auto`.

  On macOS Metal, returns `:auto` (C NIF probes host-pointer wrapping directly).
  On Linux, performs a zero-wake `Silico.GPU` probe and returns `:auto_unified`
  only when `probe.complete` is true and the target Mojo GPU API unambiguously
  maps to a physically unified-memory CUDA compute accelerator (such as
  Grace/Jetson/GB10, where `unified_memory` is `true` while `host_wrap` stays
  `false` and native device allocation + pinned staging are used). AMD ROCm/HIP
  APUs keep `:auto` (`hipMalloc` already allocates from unified KFD GTT memory).
  Explicit `gpu_memory_mode: :unified` is supported only on host-wrapped Metal GPUs.
  """
  @spec resolve_auto_gpu_memory_mode(reference(), non_neg_integer()) :: :auto | :auto_unified
  def resolve_auto_gpu_memory_mode(rt, device_id)
      when is_reference(rt) and is_integer(device_id) and device_id >= 0 do
    case :os.type() do
      {:unix, :linux} ->
        case gpu_probe_snapshot() do
          {:ok, %{probe: %{complete: true}, devices: devices}} when is_list(devices) ->
            if has_auto_unified_linux_compute_gpu?(devices) do
              case resolve_device_api(rt, device_id) do
                {:ok, api} ->
                  if auto_unified_eligible_api?(api) and
                       linux_gpu_unambiguously_unified?(devices, api),
                     do: :auto_unified,
                     else: :auto

                :error ->
                  :auto
              end
            else
              :auto
            end

          _ ->
            :auto
        end

      _ ->
        :auto
    end
  end

  @doc """
  Returns `true` when Linux `Silico.GPU` telemetry (with `probe.complete == true`)
  unambiguously identifies the given Mojo `device_api` as a physically unified-memory
  accelerator under `gpu_memory_mode: :auto`.
  """
  @spec linux_device_unified?(String.t(), String.t()) :: boolean()
  def linux_device_unified?(device_api, _device_name \\ "")
      when is_binary(device_api) do
    case :os.type() do
      {:unix, :linux} ->
        if auto_unified_eligible_api?(device_api) do
          case gpu_probe_snapshot() do
            {:ok, %{probe: %{complete: true}, devices: devices}} when is_list(devices) ->
              linux_gpu_unambiguously_unified?(devices, device_api)

            _ ->
              false
          end
        else
          false
        end

      _ ->
        false
    end
  end

  @doc false
  @spec auto_unified_eligible_api?(String.t()) :: boolean()
  def auto_unified_eligible_api?(device_api) when is_binary(device_api) do
    String.downcase(String.trim(device_api)) == "cuda"
  end

  defp has_auto_unified_linux_compute_gpu?(devices) when is_list(devices) do
    Enum.any?(devices, fn dev ->
      normalize_gpu_vendor(Map.get(dev, :vendor)) == :nvidia and
        ready_compute_gpu?(dev) and
        Map.get(dev, :memory_model) == :unified
    end)
  end

  @doc false
  @spec has_unified_linux_compute_gpu?([map()]) :: boolean()
  def has_unified_linux_compute_gpu?(devices) when is_list(devices) do
    Enum.any?(devices, fn dev ->
      normalize_gpu_vendor(Map.get(dev, :vendor)) in [:amd, :nvidia] and
        ready_compute_gpu?(dev) and
        Map.get(dev, :memory_model) == :unified
    end)
  end

  @doc false
  @spec linux_gpu_unambiguously_unified?([map()], String.t()) :: boolean()
  def linux_gpu_unambiguously_unified?(devices, device_api)
      when is_list(devices) and is_binary(device_api) do
    vendor =
      case String.downcase(String.trim(device_api)) do
        "hip" -> :amd
        "rocm" -> :amd
        "cuda" -> :nvidia
        _ -> nil
      end

    if is_nil(vendor) do
      false
    else
      matching =
        Enum.filter(devices, fn dev ->
          normalize_gpu_vendor(Map.get(dev, :vendor)) == vendor and ready_compute_gpu?(dev)
        end)

      matching != [] and Enum.all?(matching, &(Map.get(&1, :memory_model) == :unified))
    end
  end

  @doc """
  Returns the curated list of Mojo-supported RISC-V 64-bit `--target-cpu` names.
  """
  @spec supported_riscv64_cpus() :: [String.t()]
  def supported_riscv64_cpus, do: @supported_riscv64_cpus

  @doc false
  @spec riscv64_cpu_profile_requirements(String.t()) :: {[atom()], [String.t()]} | nil
  def riscv64_cpu_profile_requirements(cpu_name) when is_binary(cpu_name) do
    Enum.find_value(@riscv64_cpu_profiles, fn {name, _patterns, req_feats, req_constraints} ->
      if name == cpu_name, do: {Enum.sort(req_feats), Enum.sort(req_constraints)}, else: nil
    end)
  end

  @doc """
  Safely maps a `Silico.CPU` topology map for a `riscv64` host to a Mojo
  `--target-cpu` string, falling back to `"generic-rv64"` whenever the CPU is
  unrecognized, heterogeneous across online cores, or lacks positive ISA/VLEN
  evidence for the profile's emitted extensions.
  """
  @spec riscv64_target_cpu_from_topology(map()) :: String.t()
  def riscv64_target_cpu_from_topology(topo) when is_map(topo) do
    with %{} = host <- Map.get(topo, :host),
         :riscv64 <- Map.get(host, :arch),
         {:ok, ident} <- extract_riscv64_homogeneous_ident(topo, host),
         enriched = expand_riscv64_topology_features(topo),
         {:ok, feat_set} <- extract_riscv64_profile_feature_set(enriched) do
      topo_for_constraints = Map.put(enriched, :probe, %{method: :nif})

      Enum.find_value(@riscv64_cpu_profiles, "generic-rv64", fn {cpu_name, patterns, req_feats,
                                                                 req_constraints} ->
        if Enum.any?(patterns, &String.contains?(ident, &1)) and
             Enum.all?(req_feats, &MapSet.member?(feat_set, &1)) and
             check_cpu_constraints_against_topology(req_constraints, topo_for_constraints) == :ok do
          cpu_name
        else
          nil
        end
      end)
    else
      _ -> "generic-rv64"
    end
  end

  def riscv64_target_cpu_from_topology(_), do: "generic-rv64"

  @doc false
  @spec riscv64_host_target_cpu() :: String.t()
  def riscv64_host_target_cpu do
    case cpu_topology() do
      {:ok, topo} -> topo |> enrich_riscv64_host_topology() |> riscv64_target_cpu_from_topology()
      :error -> "generic-rv64"
    end
  end

  defp extract_riscv64_profile_feature_set(topo) do
    case Map.get(topo, :isa) do
      %{} = isa ->
        raw_feats = Map.get(isa, :features, [])
        raw_vendors = Map.get(isa, :vendor_extensions, [])

        if proper_list?(raw_feats) and proper_list?(raw_vendors) do
          has_rvv071? = topology_has_rvv071?(topo)
          feat_set = MapSet.new(raw_feats)
          feat_set = if has_rvv071?, do: MapSet.delete(feat_set, :v1_0), else: feat_set
          {:ok, feat_set}
        else
          :error
        end

      nil ->
        {:ok, MapSet.new()}

      _ ->
        :error
    end
  end

  defp extract_riscv64_homogeneous_ident(topo, host) do
    raw_cpus = Map.get(topo, :cpus)
    raw_levels = Map.get(topo, :perf_levels)

    cond do
      not is_nil(raw_cpus) and not proper_list?(raw_cpus) ->
        :error

      not is_nil(raw_levels) and not proper_list?(raw_levels) ->
        :error

      proper_list?(raw_cpus) and raw_cpus != [] ->
        if not Enum.all?(raw_cpus, &is_map/1) do
          :error
        else
          online_cpus = Enum.filter(raw_cpus, &(Map.get(&1, :online, true) != false))

          if online_cpus == [] do
            :error
          else
            raw_micros =
              Enum.map(online_cpus, &normalize_non_empty_lower(Map.get(&1, :microarch)))

            present = Enum.reject(raw_micros, &is_nil/1)

            cond do
              present != [] and length(present) != length(online_cpus) ->
                :error

              present != [] ->
                case Enum.uniq(present) do
                  [single] -> {:ok, single}
                  _ -> :error
                end

              true ->
                extract_riscv64_level_or_brand_ident(raw_levels, host)
            end
          end
        end

      true ->
        extract_riscv64_level_or_brand_ident(raw_levels, host)
    end
  end

  defp extract_riscv64_level_or_brand_ident(raw_levels, host) do
    levels = raw_levels || []

    if not proper_list?(levels) or not Enum.all?(levels, &is_map/1) do
      :error
    else
      level_micros =
        levels
        |> Enum.map(&normalize_non_empty_lower(Map.get(&1, :microarch)))
        |> Enum.reject(&is_nil/1)
        |> Enum.uniq()

      cond do
        length(levels) > 1 ->
          :error

        length(level_micros) == 1 ->
          {:ok, hd(level_micros)}

        true ->
          case normalize_non_empty_lower(Map.get(host, :brand)) do
            nil -> :error
            brand -> {:ok, brand}
          end
      end
    end
  end

  defp normalize_non_empty_lower(val) when is_binary(val) do
    trimmed = String.trim(val)
    if trimmed == "", do: nil, else: String.downcase(trimmed)
  end

  defp normalize_non_empty_lower(_), do: nil

  defp proper_list?([]), do: true
  defp proper_list?([_ | tail]), do: proper_list?(tail)
  defp proper_list?(_), do: false

  defp topology_has_rvv071?(topo) when is_map(topo) do
    case Map.get(topo, :isa) do
      %{} = isa ->
        raw_vendors = Map.get(isa, :vendor_extensions, [])

        proper_list?(raw_vendors) and
          Enum.any?(raw_vendors, fn
            v when is_binary(v) -> String.downcase(String.trim(v)) == "thead.vector071"
            _ -> false
          end)

      _ ->
        false
    end
  end

  defp normalize_constraint_list(list) do
    if proper_list?(list) do
      list
      |> Enum.filter(&(is_binary(&1) and String.trim(&1) != ""))
      |> Enum.map(&String.downcase(String.trim(&1)))
      |> Enum.uniq()
      |> Enum.sort()
    else
      []
    end
  end

  defp riscv64_host_satisfies_constraint?(host_ext_set, constraint) do
    if MapSet.member?(host_ext_set, constraint) do
      true
    else
      case Map.get(@riscv64_bundle_constituents, constraint) do
        constituents when is_list(constituents) ->
          Enum.all?(constituents, &MapSet.member?(host_ext_set, &1))

        nil ->
          false
      end
    end
  end

  defp evaluate_riscv64_effective_tokens(lines) do
    lines
    |> Enum.flat_map(&extract_flag_value(&1, "--target-features"))
    |> Enum.flat_map(&parse_riscv64_feature_tokens/1)
    |> evaluate_riscv64_parsed_tokens()
  end

  defp evaluate_riscv64_parsed_tokens(parsed_tokens) do
    parsed_tokens
    |> evaluate_riscv64_parsed_tokens_raw()
    |> riscv64_synthesize_bundles()
  end

  defp evaluate_riscv64_parsed_tokens_raw(parsed_tokens) do
    {enabled, _exp_en, _bare_dual_en, _expl_dis} =
      evaluate_riscv64_parsed_tokens_detailed(parsed_tokens)

    enabled
  end

  defp evaluate_riscv64_parsed_tokens_detailed(parsed_tokens) do
    Enum.reduce(
      parsed_tokens,
      {MapSet.new(), MapSet.new(), MapSet.new(), MapSet.new()},
      fn
        {:enable, "experimental-" <> rest = full}, {enabled, exp_en, bare_dual_en, expl_dis}
        when rest != "" ->
          if Regex.match?(~r/\A[a-z0-9][a-z0-9._-]*\z/, rest) do
            if MapSet.member?(@riscv64_experimental_exts, rest) or
                 MapSet.member?(@riscv64_dual_spelling_exts, rest) do
              added = riscv64_enable_closure(rest, MapSet.new())

              {
                MapSet.union(enabled, added),
                MapSet.put(exp_en, rest),
                bare_dual_en,
                MapSet.difference(expl_dis, MapSet.put(added, full))
              }
            else
              {
                MapSet.put(enabled, full),
                MapSet.put(exp_en, full),
                bare_dual_en,
                MapSet.delete(expl_dis, full)
              }
            end
          else
            {enabled, exp_en, bare_dual_en, expl_dis}
          end

        {:enable, name}, {enabled, exp_en, bare_dual_en, expl_dis} ->
          if Regex.match?(~r/\A[a-z0-9][a-z0-9._-]*\z/, name) do
            cond do
              MapSet.member?(@riscv64_experimental_exts, name) ->
                # Bare +<experimental_ext> is ignored by LLVM for experimental-only
                # extensions; require the explicit +experimental-<ext> spelling.
                {enabled, exp_en, bare_dual_en, expl_dis}

              MapSet.member?(@riscv64_dual_spelling_exts, name) ->
                # Record bare and experimental spellings independently for dual-spelling
                # extensions (such as zicfiss) so +experimental-zicfiss,+zicfiss,-zicfiss
                # retains the active experimental spelling (matching LLVM 23) while
                # +zicfiss,+experimental-zicfiss,-experimental-zicfiss retains bare (LLVM 24).
                added = riscv64_enable_closure(name, MapSet.new())

                {
                  MapSet.union(enabled, added),
                  exp_en,
                  MapSet.put(bare_dual_en, name),
                  MapSet.difference(expl_dis, added)
                }

              true ->
                added = riscv64_enable_closure(name, MapSet.new())

                {
                  MapSet.union(enabled, added),
                  MapSet.delete(exp_en, name),
                  bare_dual_en,
                  MapSet.difference(expl_dis, added)
                }
            end
          else
            {enabled, exp_en, bare_dual_en, expl_dis}
          end

        {:disable, "experimental-" <> rest = full}, {enabled, exp_en, bare_dual_en, expl_dis}
        when rest != "" ->
          if Regex.match?(~r/\A[a-z0-9][a-z0-9._-]*\z/, rest) do
            cond do
              MapSet.member?(@riscv64_experimental_exts, rest) ->
                if MapSet.member?(exp_en, rest) or MapSet.member?(enabled, rest) do
                  to_remove = riscv64_implying_ancestors(rest, MapSet.new([rest]))

                  {
                    MapSet.difference(enabled, to_remove),
                    MapSet.difference(exp_en, to_remove),
                    MapSet.difference(bare_dual_en, to_remove),
                    MapSet.put(expl_dis, rest)
                  }
                else
                  {enabled, exp_en, bare_dual_en, MapSet.put(expl_dis, rest)}
                end

              MapSet.member?(@riscv64_dual_spelling_exts, rest) ->
                next_exp_en = MapSet.delete(exp_en, rest)

                cond do
                  MapSet.member?(bare_dual_en, rest) ->
                    # Bare +<ext> spelling remains active; only clear exp_en.
                    {enabled, next_exp_en, bare_dual_en, expl_dis}

                  MapSet.member?(exp_en, rest) ->
                    to_remove = riscv64_implying_ancestors(rest, MapSet.new([rest]))

                    {
                      MapSet.difference(enabled, to_remove),
                      MapSet.difference(next_exp_en, to_remove),
                      MapSet.difference(bare_dual_en, to_remove),
                      MapSet.put(expl_dis, rest)
                    }

                  true ->
                    {enabled, next_exp_en, bare_dual_en, MapSet.put(expl_dis, rest)}
                end

              true ->
                # Unrecognized -experimental-<ratified> is ignored by LLVM for ratified
                # extensions; only remove an identically spelled unknown token if present.
                {
                  MapSet.delete(enabled, full),
                  MapSet.delete(exp_en, full),
                  bare_dual_en,
                  MapSet.put(expl_dis, full)
                }
            end
          else
            {enabled, exp_en, bare_dual_en, expl_dis}
          end

        {:disable, name}, {enabled, exp_en, bare_dual_en, expl_dis} ->
          if Regex.match?(~r/\A[a-z0-9][a-z0-9._-]*\z/, name) do
            cond do
              # Bare -<experimental_ext> is ignored by LLVM for experimental-only
              # extensions (and when a dual-spelling extension still has an active
              # +experimental-<ext> spelling); ratified child disables (such as
              # -zfbfmin, -zve32f, or -zimop) still transitively disable dependents.
              MapSet.member?(exp_en, name) or MapSet.member?(@riscv64_experimental_exts, name) ->
                {enabled, exp_en, MapSet.delete(bare_dual_en, name), expl_dis}

              true ->
                to_remove = riscv64_implying_ancestors(name, MapSet.new([name]))

                {
                  MapSet.difference(enabled, to_remove),
                  MapSet.difference(exp_en, to_remove),
                  MapSet.difference(bare_dual_en, to_remove),
                  MapSet.put(expl_dis, name)
                }
            end
          else
            {enabled, exp_en, bare_dual_en, expl_dis}
          end
      end
    )
  end

  defp riscv64_synthesize_bundles(enabled_set) do
    # Match LLVM RISCVISAInfo::updateCombination():
    # crypto bundles (zk*, zvk*), xsfmm32a, zaamo + zalrsc -> a, and zba + zbb + zbs -> b.
    synthesized =
      @riscv64_bundle_constituents
      |> Map.delete("zce")
      |> Enum.reduce(enabled_set, fn {bundle, constituents}, acc ->
        if Enum.all?(constituents, &MapSet.member?(acc, &1)) do
          MapSet.put(acc, bundle)
        else
          acc
        end
      end)

    synthesized =
      if MapSet.member?(synthesized, "zaamo") and MapSet.member?(synthesized, "zalrsc") do
        MapSet.put(synthesized, "a")
      else
        synthesized
      end

    synthesized =
      if MapSet.member?(synthesized, "zba") and MapSet.member?(synthesized, "zbb") and
           MapSet.member?(synthesized, "zbs") do
        MapSet.put(synthesized, "b")
      else
        synthesized
      end

    # Match LLVM RISCVISAInfo::updateImplication():
    # - zcb + zcmp + zcmt -> zce (zcb already implies zca)
    # - c + d -> zcd (unless CHERI y is present)
    # - on RV64 without D (or with CHERI y), Zca IS C; with D and without y, C requires
    #   both Zca and Zcd (so rv64imafd_zce never implies :rvc).
    synthesized =
      if MapSet.member?(synthesized, "zcb") and MapSet.member?(synthesized, "zcmp") and
           MapSet.member?(synthesized, "zcmt") do
        MapSet.put(synthesized, "zce")
      else
        synthesized
      end

    has_y? = riscv64_has_cheri_y?(synthesized)

    synthesized =
      if not has_y? and MapSet.member?(synthesized, "c") and MapSet.member?(synthesized, "d") do
        MapSet.put(synthesized, "zcd")
      else
        synthesized
      end

    if MapSet.member?(synthesized, "zca") and
         (not MapSet.member?(synthesized, "d") or has_y? or MapSet.member?(synthesized, "zcd")) do
      MapSet.put(synthesized, "c")
    else
      synthesized
    end
  end

  defp riscv64_has_cheri_y?(ext_set) do
    MapSet.member?(ext_set, "y") or Enum.any?(ext_set, &Regex.match?(~r/\Ay\d+(?:p\d+)?\z/, &1))
  end

  defp riscv64_has_zcd_incompatible?(ext_set) do
    Enum.any?(ext_set, fn tok ->
      MapSet.member?(@riscv64_zcd_incompatible_exts, tok) or
        Regex.match?(~r/\A(?:zcmp|zcmt|zce|xqccmp|xqccmt)\d+(?:p\d+)?\z/, tok)
    end)
  end

  defp riscv64_enable_closure(tok, acc) do
    if MapSet.member?(acc, tok) do
      acc
    else
      acc = MapSet.put(acc, tok)

      @riscv64_enable_implies
      |> Map.get(tok, [])
      |> Enum.reduce(acc, &riscv64_enable_closure/2)
    end
  end

  defp riscv64_implying_ancestors(target, visited) do
    direct_parents =
      Enum.flat_map(@riscv64_enable_implies, fn {parent, children} ->
        if target in children and not MapSet.member?(visited, parent), do: [parent], else: []
      end)

    Enum.reduce(direct_parents, visited, fn parent, acc ->
      riscv64_implying_ancestors(parent, MapSet.put(acc, parent))
    end)
  end

  defp classify_riscv64_tokens(enabled_set) do
    feats =
      enabled_set
      |> Enum.flat_map(fn tok ->
        case Map.fetch(@riscv64_feature_map, tok) do
          {:ok, atom} -> List.wrap(atom)
          :error -> []
        end
      end)
      |> Enum.uniq()
      |> Enum.sort()

    feats_set = MapSet.new(feats)

    {vlen_bits, other_constraints} =
      Enum.reduce(enabled_set, {0, []}, fn tok, {max_bits, others} ->
        case riscv64_any_vlen_bits(tok) do
          bits when is_integer(bits) ->
            {max(max_bits, bits), others}

          nil ->
            if riscv64_constraint_token?(tok) and
                 not riscv64_subsumed_by_full_atom?(tok, feats_set) do
              {max_bits, [tok | others]}
            else
              {max_bits, others}
            end
        end
      end)

    constraints =
      if(vlen_bits > 0, do: ["zvl#{vlen_bits}b" | other_constraints], else: other_constraints)
      |> Enum.uniq()
      |> Enum.sort()

    {feats, constraints}
  end

  defp riscv64_subsumed_by_full_atom?(tok, feats_set) do
    case Map.fetch(@riscv64_subsumed_by_full_atom, tok) do
      {:ok, full_atom} -> MapSet.member?(feats_set, full_atom)
      :error -> false
    end
  end

  # Preserve "zcd" as a distinct required constraint whenever explicit zcd or
  # non-CHERI c+d is active so CHERI-only hosts (which synthesize :rvc from y+zca
  # without Zcd support) never falsely pass Zcd/C+D targets.
  defp riscv64_constraint_token?("zcd"), do: true

  defp riscv64_constraint_token?(tok) when is_binary(tok) do
    not Map.has_key?(@riscv64_feature_map, tok) and
      not MapSet.member?(@riscv64_benign_tokens, tok) and
      not MapSet.member?(@riscv64_ratified_supervisor_exts, tok)
  end

  defp parse_riscv64_base_segment(<<?g, d, _::binary>>) when d in ?0..?9 do
    {:error, "version not supported for RISC-V base extension \"g\""}
  end

  defp parse_riscv64_base_segment(<<?g, rest::binary>>) do
    seen = MapSet.new(["g", "i", "m", "a", "f", "d"])
    parse_riscv64_ext_cluster(rest, ["g"], seen)
  end

  defp parse_riscv64_base_segment(<<base_ch, rest::binary>>) when base_ch in [?i, ?e] do
    base_letter = <<base_ch>>

    with {:ok, ver, after_base} <- consume_riscv64_optional_version(rest),
         :ok <- validate_riscv64_base_version(base_letter, ver) do
      parse_riscv64_ext_cluster(after_base, [base_letter], MapSet.new([base_letter]))
    end
  end

  defp parse_riscv64_base_segment(seg) do
    {:error, "RISC-V arch string must begin with rv64i, rv64e, or rv64g (got #{inspect(seg)})"}
  end

  defp parse_riscv64_ext_cluster(<<>>, rev_acc, seen), do: {:ok, rev_acc, seen}

  defp parse_riscv64_ext_cluster(<<ch, _::binary>> = rem, rev_acc, seen)
       when ch in [?z, ?s, ?x] do
    with {:ok, name, ver} <- parse_riscv64_multiletter_ext(rem, false) do
      if MapSet.member?(seen, name) do
        {:error, "duplicate RISC-V extension #{inspect(name)}"}
      else
        tok = normalize_riscv64_ext_token(name, ver)
        {:ok, [tok | rev_acc], MapSet.put(seen, name)}
      end
    end
  end

  defp parse_riscv64_ext_cluster(<<ch, rest::binary>>, rev_acc, seen) do
    letter = <<ch>>

    cond do
      not MapSet.member?(@riscv64_single_letter_exts, letter) ->
        {:error, "invalid single-letter RISC-V extension #{inspect(letter)}"}

      MapSet.member?(seen, letter) ->
        {:error, "duplicate RISC-V extension #{inspect(letter)}"}

      true ->
        with {:ok, ver, after_ver} <- consume_riscv64_optional_version(rest) do
          tok = normalize_riscv64_ext_token(letter, ver)
          parse_riscv64_ext_cluster(after_ver, [tok | rev_acc], MapSet.put(seen, letter))
        end
    end
  end

  defp parse_riscv64_ext_segments([], rev_acc, seen), do: {:ok, Enum.reverse(rev_acc), seen}

  defp parse_riscv64_ext_segments([<<ch, _::binary>> = seg | rest], rev_acc, seen) do
    cond do
      ch in [?z, ?s, ?x] ->
        with {:ok, name, ver} <- parse_riscv64_multiletter_ext(seg, false) do
          if MapSet.member?(seen, name) do
            {:error, "duplicate RISC-V extension #{inspect(name)}"}
          else
            tok = normalize_riscv64_ext_token(name, ver)
            parse_riscv64_ext_segments(rest, [tok | rev_acc], MapSet.put(seen, name))
          end
        end

      MapSet.member?(@riscv64_single_letter_exts, <<ch>>) ->
        with {:ok, next_acc, next_seen} <- parse_riscv64_ext_cluster(seg, rev_acc, seen) do
          parse_riscv64_ext_segments(rest, next_acc, next_seen)
        end

      true ->
        {:error, "invalid RISC-V extension token #{inspect(seg)}"}
    end
  end

  defp parse_riscv64_elf_base_segment(<<base_ch, rest::binary>>) when base_ch in [?i, ?e] do
    base_letter = <<base_ch>>

    case consume_riscv64_required_version(rest) do
      {:ok, ver, <<>>} ->
        with :ok <- validate_riscv64_base_version(base_letter, ver) do
          {:ok, base_letter, MapSet.new([base_letter])}
        end

      {:ok, _ver, trailing} ->
        {:error,
         "non-normalized ELF Tag_RISCV_arch base #{inspect(<<base_ch, rest::binary>>)} (unexpected #{inspect(trailing)})"}

      {:error, _} = err ->
        err
    end
  end

  defp parse_riscv64_elf_base_segment(seg) do
    {:error,
     "ELF Tag_RISCV_arch must begin with normalized rv64i<maj>p<min> or rv64e<maj>p<min> (got #{inspect(seg)})"}
  end

  defp parse_riscv64_elf_ext_segments([], rev_acc, seen, _prev_key),
    do: {:ok, Enum.reverse(rev_acc), seen}

  defp parse_riscv64_elf_ext_segments(
         [<<ch, rest::binary>> = seg | tail],
         rev_acc,
         seen,
         prev_key
       ) do
    cond do
      ch in [?z, ?s, ?x] ->
        with {:ok, name, ver} <- parse_riscv64_multiletter_ext(seg, true) do
          key = riscv64_elf_ext_sort_key(name)

          cond do
            MapSet.member?(seen, name) ->
              {:error, "duplicate RISC-V extension #{inspect(name)} in ELF Tag_RISCV_arch"}

            key <= prev_key ->
              {:error,
               "non-canonical extension order in ELF Tag_RISCV_arch (#{inspect(name)} out of order)"}

            true ->
              tok = normalize_riscv64_ext_token(name, ver)

              parse_riscv64_elf_ext_segments(
                tail,
                [tok | rev_acc],
                MapSet.put(seen, name),
                key
              )
          end
        end

      MapSet.member?(@riscv64_single_letter_exts, <<ch>>) ->
        letter = <<ch>>
        key = riscv64_elf_ext_sort_key(letter)

        cond do
          MapSet.member?(seen, letter) ->
            {:error, "duplicate RISC-V extension #{inspect(letter)} in ELF Tag_RISCV_arch"}

          key <= prev_key ->
            {:error,
             "non-canonical extension order in ELF Tag_RISCV_arch (#{inspect(letter)} out of order)"}

          true ->
            case consume_riscv64_required_version(rest) do
              {:ok, ver, <<>>} ->
                tok = normalize_riscv64_ext_token(letter, ver)

                parse_riscv64_elf_ext_segments(
                  tail,
                  [tok | rev_acc],
                  MapSet.put(seen, letter),
                  key
                )

              {:ok, _ver, trailing} ->
                {:error,
                 "non-normalized ELF Tag_RISCV_arch extension #{inspect(seg)} (unexpected #{inspect(trailing)})"}

              {:error, _} = err ->
                err
            end
        end

      true ->
        {:error, "invalid ELF Tag_RISCV_arch extension token #{inspect(seg)}"}
    end
  end

  defp parse_riscv64_multiletter_ext(seg, require_version?) do
    cond do
      not Regex.match?(~r/\A[zsx][a-z0-9]+\z/, seg) ->
        {:error, "malformed multi-letter RISC-V extension #{inspect(seg)}"}

      Regex.match?(~r/\d+p\z/, seg) or Regex.match?(~r/\d+p\d+p\d+\z/, seg) ->
        {:error, "malformed version in multi-letter RISC-V extension #{inspect(seg)}"}

      true ->
        with {:ok, name, ver} <- split_riscv64_multiletter_version(seg, require_version?) do
          if valid_riscv64_multiletter_name?(name) do
            {:ok, name, ver}
          else
            {:error, "malformed multi-letter RISC-V extension #{inspect(seg)}"}
          end
        end
    end
  end

  defp split_riscv64_multiletter_version(seg, require_version?) do
    case Regex.run(~r/\A(.*[^0-9])(\d+)p(\d+)\z/, seg) do
      [_, name, maj, min] ->
        if byte_size(maj) <= 6 and byte_size(min) <= 6 do
          {:ok, name, {maj, min}}
        else
          {:error, "overlong version in multi-letter RISC-V extension #{inspect(seg)}"}
        end

      nil when require_version? ->
        {:error,
         "missing explicit <maj>p<min> version in ELF Tag_RISCV_arch extension #{inspect(seg)}"}

      nil ->
        case Regex.run(~r/\A(.*[^0-9])(\d+)\z/, seg) do
          [_, name, maj] ->
            if byte_size(maj) <= 6 do
              {:ok, name, {maj, "0"}}
            else
              {:error, "overlong version in multi-letter RISC-V extension #{inspect(seg)}"}
            end

          nil ->
            {:ok, seg, nil}
        end
    end
  end

  defp valid_riscv64_multiletter_name?(<<"x", rest::binary>>) do
    Regex.match?(~r/\A[a-z0-9]*[a-z][a-z0-9]*\z/, rest)
  end

  defp valid_riscv64_multiletter_name?(<<prefix, rest::binary>>) when prefix in [?z, ?s] do
    Regex.match?(~r/\A[a-z][a-z0-9]*\z/, rest)
  end

  defp valid_riscv64_multiletter_name?(_), do: false

  defp validate_riscv64_base_version(_base, nil), do: :ok

  defp validate_riscv64_base_version("i", {maj, min}) do
    maj_int = String.to_integer(maj)
    min_int = String.to_integer(min)

    if {maj_int, min_int} in [{2, 0}, {2, 1}] do
      :ok
    else
      {:error, "unsupported version #{maj_int}p#{min_int} for RISC-V base extension \"i\""}
    end
  end

  defp validate_riscv64_base_version("e", {maj, min}) do
    maj_int = String.to_integer(maj)
    min_int = String.to_integer(min)

    if {maj_int, min_int} in [{1, 9}, {2, 0}] do
      :ok
    else
      {:error, "unsupported version #{maj_int}p#{min_int} for RISC-V base extension \"e\""}
    end
  end

  defp riscv64_elf_ext_sort_key(ext) when byte_size(ext) == 1 do
    {0, Map.get(@riscv64_std_ext_order, ext, 99), ext}
  end

  defp riscv64_elf_ext_sort_key(<<"z", second::binary-size(1), _::binary>> = ext) do
    {1, Map.get(@riscv64_std_ext_order, second, 99), ext}
  end

  defp riscv64_elf_ext_sort_key(<<"s", _::binary>> = ext), do: {2, 0, ext}
  defp riscv64_elf_ext_sort_key(<<"x", _::binary>> = ext), do: {3, 0, ext}

  defp validate_riscv64_extension_compatibility(seen) do
    closed =
      Enum.reduce(seen, MapSet.new(), fn tok, acc ->
        riscv64_enable_closure(tok, acc)
      end)

    rv32_bad = Enum.find(@riscv64_rv32_only_exts, &MapSet.member?(closed, &1))
    has_fp_reg? = Enum.any?(@riscv64_fp_reg_exts, &MapSet.member?(closed, &1))
    has_zfinx? = Enum.any?(@riscv64_zfinx_exts, &MapSet.member?(closed, &1))
    has_y? = MapSet.member?(closed, "y")

    has_zcd? =
      MapSet.member?(closed, "zcd") or
        (not has_y? and MapSet.member?(closed, "c") and
           Enum.any?(@riscv64_d_implying_exts, &MapSet.member?(closed, &1)))

    has_zcd_incompat? = Enum.any?(@riscv64_zcd_incompatible_exts, &MapSet.member?(closed, &1))
    has_y_incompat? = Enum.any?(@riscv64_y_incompatible_exts, &MapSet.member?(closed, &1))

    has_xqccmp_zcmp_conflict? =
      MapSet.member?(closed, "xqccmp") and
        (MapSet.member?(closed, "zcmp") or MapSet.member?(closed, "zce"))

    has_xqccmt_zcmt_conflict? =
      MapSet.member?(closed, "xqccmt") and MapSet.member?(closed, "zcmt")

    missing_xsfvfbfexp16e_prereq? =
      MapSet.member?(closed, "xsfvfbfexp16e") and
        not MapSet.member?(closed, "zvfbfmin") and
        not MapSet.member?(closed, "zvfbfa")

    has_zvl? = Enum.any?(seen, &Regex.match?(~r/\Azvl\d+b\z/, &1))

    missing_vec_for_zvl? =
      has_zvl? and not Enum.any?(closed, &MapSet.member?(@riscv64_vec_provider_exts, &1))

    cond do
      is_binary(rv32_bad) ->
        {:error, "RISC-V extension #{inspect(rv32_bad)} is only supported on rv32"}

      missing_vec_for_zvl? ->
        {:error,
         "incompatible RISC-V extensions: zvl*b requires v or zve* extension to also be specified"}

      missing_xsfvfbfexp16e_prereq? ->
        {:error,
         "incompatible RISC-V extensions: xsfvfbfexp16e requires zvfbfmin or zvfbfa extension to also be specified"}

      has_fp_reg? and has_zfinx? ->
        {:error,
         "incompatible RISC-V extensions: floating-point register extensions cannot be combined with zfinx/zdinx/zhinx"}

      has_y? and has_y_incompat? ->
        {:error,
         "incompatible RISC-V extensions: y cannot be combined with zcd/zcmp/zcmt/zce/xqccmp/xqccmt"}

      has_zcd? and has_zcd_incompat? ->
        {:error,
         "incompatible RISC-V extensions: zcd (or c+d) cannot be combined with zcmp/zcmt/zce/xqccmp/xqccmt"}

      has_xqccmp_zcmp_conflict? ->
        {:error, "incompatible RISC-V extensions: xqccmp cannot be combined with zcmp/zce"}

      has_xqccmt_zcmt_conflict? ->
        {:error, "incompatible RISC-V extensions: xqccmt cannot be combined with zcmt/zce"}

      true ->
        :ok
    end
  end

  defp consume_riscv64_required_version(<<d, _::binary>> = bin) when d in ?0..?9 do
    {maj, rest1} = take_ascii_digits(bin, <<>>)

    if byte_size(maj) > 6 do
      {:error, "overlong RISC-V extension major version #{inspect(maj)}"}
    else
      case rest1 do
        <<?p, d2, _::binary>> = p_rest when d2 in ?0..?9 ->
          <<?p, digits_rest::binary>> = p_rest
          {min, rest2} = take_ascii_digits(digits_rest, <<>>)

          cond do
            byte_size(min) > 6 ->
              {:error, "overlong RISC-V extension minor version #{inspect(min)}"}

            match?(<<?p, _::binary>>, rest2) ->
              {:error, "malformed RISC-V extension version with trailing 'p'"}

            true ->
              {:ok, {maj, min}, rest2}
          end

        _ ->
          {:error,
           "ELF Tag_RISCV_arch extension requires explicit <maj>p<min> version (got #{inspect(bin)})"}
      end
    end
  end

  defp consume_riscv64_required_version(bin) do
    {:error,
     "ELF Tag_RISCV_arch extension requires explicit <maj>p<min> version (got #{inspect(bin)})"}
  end

  defp consume_riscv64_optional_version(<<d, _::binary>> = bin) when d in ?0..?9 do
    {maj, rest1} = take_ascii_digits(bin, <<>>)

    if byte_size(maj) > 6 do
      {:error, "overlong RISC-V extension major version #{inspect(maj)}"}
    else
      case rest1 do
        <<?p, d2, _::binary>> = p_rest when d2 in ?0..?9 ->
          <<?p, digits_rest::binary>> = p_rest
          {min, rest2} = take_ascii_digits(digits_rest, <<>>)

          cond do
            byte_size(min) > 6 ->
              {:error, "overlong RISC-V extension minor version #{inspect(min)}"}

            match?(<<?p, _::binary>>, rest2) ->
              {:error, "malformed RISC-V extension version with trailing 'p'"}

            true ->
              {:ok, {maj, min}, rest2}
          end

        <<?p, _::binary>> ->
          {:error, "malformed RISC-V extension version missing minor digits after 'p'"}

        _ ->
          {:ok, {maj, "0"}, rest1}
      end
    end
  end

  defp consume_riscv64_optional_version(bin), do: {:ok, nil, bin}

  defp take_ascii_digits(<<d, rest::binary>>, acc) when d in ?0..?9 do
    take_ascii_digits(rest, <<acc::binary, d>>)
  end

  defp take_ascii_digits(rest, acc), do: {acc, rest}

  defp normalize_riscv64_ext_token(name, nil), do: name
  defp normalize_riscv64_ext_token(<<"x", _::binary>> = name, _ver), do: name

  defp normalize_riscv64_ext_token(name, {maj, min}) do
    maj_int = String.to_integer(maj)
    min_int = String.to_integer(min)

    ratified =
      case Map.fetch(@riscv64_ratified_versions, name) do
        {:ok, versions} ->
          versions

        :error ->
          cond do
            String.starts_with?(name, "z") -> [{1, 0}]
            MapSet.member?(@riscv64_ratified_supervisor_exts, name) -> [{1, 0}]
            true -> []
          end
      end

    if {maj_int, min_int} in ratified do
      name
    else
      "#{name}#{maj_int}p#{min_int}"
    end
  end

  defp parse_riscv64_feature_tokens(val) do
    val
    |> String.split(",", trim: true)
    |> Enum.flat_map(fn raw ->
      case raw do
        "-" <> name when name != "" ->
          # Preserve exact raw case and whitespace on disables so compiler-ignored
          # padded/uppercase disables (such as "-zba " or "-ZBA") never erase active
          # lowercase features.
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

  defp riscv64_any_vlen_bits(tok) when is_binary(tok) do
    case Regex.run(~r/\Azvl(\d{1,6})b\z/, tok) do
      [_, digits] ->
        bits = String.to_integer(digits)
        if bits >= 32, do: bits, else: nil

      _ ->
        nil
    end
  end

  defp riscv64_implied_min_vlen_bits(tok) when is_binary(tok) do
    tok
    |> riscv64_enable_closure(MapSet.new())
    |> Enum.reduce(0, fn t, acc ->
      case riscv64_any_vlen_bits(t) do
        bits when is_integer(bits) -> max(acc, bits)
        nil -> acc
      end
    end)
  end

  defp extract_host_riscv64_constraint_evidence(topo) do
    isa =
      case Map.get(topo, :isa) do
        %{} = map -> map
        _ -> %{}
      end

    feat_strs =
      case Map.get(isa, :features) do
        list ->
          if proper_list?(list) do
            Enum.flat_map(list, fn
              f when is_atom(f) and not is_nil(f) and not is_boolean(f) ->
                [f |> Atom.to_string() |> String.downcase()]

              _ ->
                []
            end)
          else
            []
          end
      end

    vendor_strs =
      case Map.get(isa, :vendor_extensions) do
        list ->
          if proper_list?(list) do
            Enum.flat_map(list, fn
              s when is_binary(s) ->
                low = String.downcase(String.trim(s))

                cond do
                  low == "" ->
                    []

                  String.contains?(low, ".") ->
                    [low, low |> String.split(".") |> List.last()]

                  true ->
                    [low]
                end

              _ ->
                []
            end)
          else
            []
          end
      end

    raw_strs =
      case Map.get(isa, :raw_extensions) do
        list ->
          if proper_list?(list) do
            Enum.flat_map(list, fn
              s when is_binary(s) ->
                low = String.downcase(String.trim(s))
                if low == "", do: [], else: [low]

              _ ->
                []
            end)
          else
            []
          end
      end

    explicit_vlen =
      case Map.get(isa, :vlen_bits) do
        n when is_integer(n) and n > 0 -> n
        _ -> 0
      end

    raw_vlen =
      Enum.reduce(raw_strs, 0, fn tok, acc ->
        case riscv64_any_vlen_bits(tok) do
          bits when is_integer(bits) -> max(acc, bits)
          nil -> acc
        end
      end)

    host_vlen_bits = if explicit_vlen > 0, do: explicit_vlen, else: raw_vlen

    zcd_disallowed? = Map.get(isa, :zcd_disallowed, false) == true

    closed_exts =
      close_riscv64_host_extensions(MapSet.new(feat_strs ++ vendor_strs ++ raw_strs))

    # Versioned CHERI y host evidence (such as "y0p98") satisfies unversioned "y"
    # constraints while retaining exact version matching for explicit "y<maj>p<min>".
    closed_exts =
      if riscv64_has_cheri_y?(closed_exts) do
        MapSet.put(closed_exts, "y")
      else
        closed_exts
      end

    has_host_c? = MapSet.member?(closed_exts, "rvc") or MapSet.member?(closed_exts, "c")

    has_host_d? =
      MapSet.member?(closed_exts, "rvd") or
        MapSet.member?(closed_exts, "v1_0") or
        Enum.any?(@riscv64_d_implying_exts, &MapSet.member?(closed_exts, &1))

    closed_exts =
      cond do
        zcd_disallowed? or riscv64_has_cheri_y?(closed_exts) or
            riscv64_has_zcd_incompatible?(closed_exts) ->
          MapSet.delete(closed_exts, "zcd")

        has_host_c? and has_host_d? ->
          MapSet.put(closed_exts, "zcd")

        true ->
          closed_exts
      end

    {closed_exts, host_vlen_bits}
  end

  defp close_riscv64_host_extensions(ext_set) do
    Enum.reduce(ext_set, ext_set, fn tok, acc ->
      riscv64_host_ext_closure(tok, acc)
    end)
  end

  defp riscv64_host_ext_closure(tok, acc) do
    @riscv64_host_ext_implies
    |> Map.get(tok, [])
    |> Enum.reduce(acc, fn child, cur ->
      if MapSet.member?(cur, child) do
        cur
      else
        riscv64_host_ext_closure(child, MapSet.put(cur, child))
      end
    end)
  end

  @doc false
  @spec expand_riscv64_topology_features(map()) :: map()
  def expand_riscv64_topology_features(topo) when is_map(topo) do
    host_arch =
      case Map.get(topo, :host) do
        %{} = host -> Map.get(host, :arch)
        _ -> nil
      end

    if host_arch in [:riscv64, nil] do
      case Map.get(topo, :isa) do
        %{} = isa ->
          raw_feats = Map.get(isa, :features)

          if proper_list?(raw_feats) and raw_feats != [] do
            {host_ext_set, _vlen} = extract_host_riscv64_constraint_evidence(topo)

            has_host_d? =
              :rvd in raw_feats or
                :v1_0 in raw_feats or
                Enum.any?(@riscv64_d_implying_exts, &MapSet.member?(host_ext_set, &1))

            has_host_y? = riscv64_has_cheri_y?(host_ext_set)

            extra_feats =
              []
              |> then(fn acc ->
                if MapSet.member?(host_ext_set, "zaamo") and
                     MapSet.member?(host_ext_set, "zalrsc"),
                   do: [:rva | acc],
                   else: acc
              end)
              |> then(fn acc ->
                if MapSet.member?(host_ext_set, "zca") and
                     (not has_host_d? or has_host_y? or MapSet.member?(host_ext_set, "zcd")),
                   do: [:rvc | acc],
                   else: acc
              end)
              |> then(fn acc ->
                if MapSet.member?(host_ext_set, "zfh"), do: [:zfh | acc], else: acc
              end)
              |> then(fn acc ->
                if MapSet.member?(host_ext_set, "zfhmin"), do: [:zfhmin | acc], else: acc
              end)
              |> then(fn acc ->
                if riscv64_host_satisfies_constraint?(host_ext_set, "zvkn"),
                  do: [:zvkn | acc],
                  else: acc
              end)
              |> then(fn acc ->
                if MapSet.member?(host_ext_set, "zvknhb") or
                     MapSet.member?(host_ext_set, "zvknha"),
                   do: [:zvknha | acc],
                   else: acc
              end)
              |> then(fn acc ->
                if MapSet.member?(host_ext_set, "zvbc"), do: [:zvbc | acc], else: acc
              end)
              |> then(fn acc ->
                if MapSet.member?(host_ext_set, "zvbb"), do: [:zvbb | acc], else: acc
              end)

            if extra_feats == [] do
              topo
            else
              Map.put(topo, :isa, Map.put(isa, :features, Enum.uniq(raw_feats ++ extra_feats)))
            end
          else
            topo
          end

        _ ->
          topo
      end
    else
      topo
    end
  end

  def expand_riscv64_topology_features(other), do: other

  defp enrich_riscv64_host_topology(topo) when is_map(topo) do
    host_arch =
      case Map.get(topo, :host) do
        %{} = host -> Map.get(host, :arch)
        _ -> nil
      end

    topo =
      if host_arch == :riscv64 and :os.type() == {:unix, :linux} do
        apply_riscv64_cpuinfo_isa_info(topo, read_linux_riscv64_cpuinfo_isa_info())
      else
        topo
      end

    expand_riscv64_topology_features(topo)
  end

  @doc false
  @spec enrich_riscv64_topology_from_cpuinfo(map(), String.t()) :: map()
  def enrich_riscv64_topology_from_cpuinfo(topo, content)
      when is_map(topo) and is_binary(content) do
    topo
    |> apply_riscv64_cpuinfo_isa_info(parse_riscv64_cpuinfo_isa_info(content))
    |> expand_riscv64_topology_features()
  end

  defp apply_riscv64_cpuinfo_isa_info(topo, raw_exts) when is_list(raw_exts) do
    apply_riscv64_cpuinfo_isa_info(topo, %{raw_extensions: raw_exts, zcd_disallowed?: false})
  end

  defp apply_riscv64_cpuinfo_isa_info(topo, %{raw_extensions: [], zcd_disallowed?: false}),
    do: topo

  defp apply_riscv64_cpuinfo_isa_info(topo, %{
         raw_extensions: raw_exts,
         zcd_disallowed?: zcd_disallowed?
       }) do
    isa =
      case Map.get(topo, :isa) do
        %{} = map -> map
        _ -> %{}
      end

    existing_raw =
      case Map.get(isa, :raw_extensions) do
        list -> if proper_list?(list), do: list, else: []
      end

    merged_raw = Enum.uniq(existing_raw ++ raw_exts)

    merged_raw =
      if zcd_disallowed? do
        Enum.reject(merged_raw, fn
          s when is_binary(s) -> String.downcase(String.trim(s)) == "zcd"
          _ -> false
        end)
      else
        merged_raw
      end

    isa = Map.put(isa, :raw_extensions, merged_raw)
    isa = if zcd_disallowed?, do: Map.put(isa, :zcd_disallowed, true), else: isa
    Map.put(topo, :isa, isa)
  end

  defp read_linux_riscv64_cpuinfo_isa_info do
    Coordinator.fetch_or_store({__MODULE__, :linux_riscv64_cpuinfo_isa_v2}, fn ->
      info =
        case File.read("/proc/cpuinfo") do
          {:ok, content} -> parse_riscv64_cpuinfo_isa_info(content)
          {:error, _} -> %{raw_extensions: [], zcd_disallowed?: false}
        end

      {:store, info}
    end)
  end

  @doc false
  @spec parse_riscv64_cpuinfo_isa_intersection(String.t()) :: [String.t()]
  def parse_riscv64_cpuinfo_isa_intersection(content) when is_binary(content) do
    parse_riscv64_cpuinfo_isa_info(content).raw_extensions
  end

  defp parse_riscv64_cpuinfo_isa_info(content) when is_binary(content) do
    parsed_harts =
      content
      |> split_cpuinfo_hart_stanzas()
      |> Enum.map(&evaluate_cpuinfo_hart_stanza/1)

    case parsed_harts do
      [] ->
        %{raw_extensions: [], zcd_disallowed?: false}

      [first | rest] ->
        all_zcd_eligible? = Enum.all?(parsed_harts, & &1.zcd_eligible?)

        intersected =
          rest
          |> Enum.reduce(first.set, fn h, acc -> MapSet.intersection(acc, h.set) end)
          |> then(fn s -> if all_zcd_eligible?, do: s, else: MapSet.delete(s, "zcd") end)
          |> MapSet.to_list()
          |> Enum.sort()

        %{raw_extensions: intersected, zcd_disallowed?: not all_zcd_eligible?}
    end
  end

  defp split_cpuinfo_hart_stanzas(content) when is_binary(content) do
    {stanzas, current} =
      content
      |> String.split(~r/\r?\n/)
      |> Enum.reduce({[], nil}, fn line, {acc, cur} ->
        if String.trim(line) == "" do
          {flush_cpuinfo_stanza(acc, cur), nil}
        else
          case parse_cpuinfo_kv_line(line) do
            {:processor, _val} ->
              acc = flush_cpuinfo_stanza(acc, cur)
              {acc, new_cpuinfo_stanza(has_processor?: true)}

            {:hart, _val} ->
              if is_map(cur) and not cur.has_processor? and cur.has_hart? do
                acc = flush_cpuinfo_stanza(acc, cur)
                {acc, new_cpuinfo_stanza(has_hart?: true)}
              else
                cur = cur || new_cpuinfo_stanza()
                {acc, %{cur | has_hart?: true}}
              end

            {:isa, val} ->
              cond do
                is_nil(cur) ->
                  {acc, new_cpuinfo_stanza(isa: {:ok, val})}

                not cur.has_processor? and not cur.has_hart? and cur.isa != :none ->
                  acc = flush_cpuinfo_stanza(acc, cur)
                  {acc, new_cpuinfo_stanza(isa: {:ok, val})}

                cur.isa != :none ->
                  {acc, %{cur | isa: :conflict}}

                true ->
                  {acc, %{cur | isa: {:ok, val}}}
              end

            {:hart_isa, val} ->
              cond do
                is_nil(cur) ->
                  {acc, new_cpuinfo_stanza(hart_isa: {:ok, val})}

                not cur.has_processor? and not cur.has_hart? and cur.hart_isa != :none ->
                  acc = flush_cpuinfo_stanza(acc, cur)
                  {acc, new_cpuinfo_stanza(hart_isa: {:ok, val})}

                cur.hart_isa != :none ->
                  {acc, %{cur | hart_isa: :conflict}}

                true ->
                  {acc, %{cur | hart_isa: {:ok, val}}}
              end

            :other ->
              {acc, cur}
          end
        end
      end)

    stanzas
    |> flush_cpuinfo_stanza(current)
    |> Enum.reverse()
  end

  defp new_cpuinfo_stanza(overrides \\ []) do
    Map.merge(
      %{has_processor?: false, has_hart?: false, isa: :none, hart_isa: :none},
      Map.new(overrides)
    )
  end

  defp flush_cpuinfo_stanza(acc, nil), do: acc
  defp flush_cpuinfo_stanza(acc, stanza), do: [stanza | acc]

  defp parse_cpuinfo_kv_line(line) do
    case String.split(line, ":", parts: 2) do
      [raw_key, raw_val] ->
        key =
          raw_key
          |> String.trim()
          |> String.downcase()
          |> String.replace(~r/[ \t]+/, " ")

        val = String.trim(raw_val)

        case key do
          "processor" -> {:processor, val}
          "hart" -> {:hart, val}
          "isa" -> {:isa, val}
          "hart isa" -> {:hart_isa, val}
          _ -> :other
        end

      _ ->
        :other
    end
  end

  defp evaluate_cpuinfo_hart_stanza(stanza) do
    selected =
      case {stanza.hart_isa, stanza.isa} do
        {{:ok, val}, _} -> {:ok, val}
        {:conflict, _} -> :error
        {:none, {:ok, val}} -> {:ok, val}
        {:none, _} -> :error
      end

    with {:ok, raw_isa} <- selected,
         {:ok, tokens} <- parse_cpuinfo_isa_string(raw_isa) do
      raw_set = MapSet.new(tokens)
      has_y? = riscv64_has_cheri_y?(raw_set)
      has_zcd_incompat? = has_y? or riscv64_has_zcd_incompatible?(raw_set)

      has_d? =
        MapSet.member?(raw_set, "d") or
          Enum.any?(@riscv64_d_implying_exts, &MapSet.member?(raw_set, &1))

      zcd_eligible? =
        not has_zcd_incompat? and
          (MapSet.member?(raw_set, "zcd") or (MapSet.member?(raw_set, "c") and has_d?))

      # Preserve shared unversioned CHERI "y" across harts with different CHERI versions
      # while retaining exact version tokens for version-specific constraints.
      eff_set = if has_y?, do: MapSet.put(raw_set, "y"), else: raw_set

      eff_set =
        cond do
          has_zcd_incompat? -> MapSet.delete(eff_set, "zcd")
          zcd_eligible? -> MapSet.put(eff_set, "zcd")
          true -> eff_set
        end

      %{set: eff_set, zcd_eligible?: zcd_eligible?}
    else
      :error ->
        %{set: MapSet.new(), zcd_eligible?: false}
    end
  end

  defp parse_cpuinfo_isa_string(raw) when is_binary(raw) do
    if String.valid?(raw) do
      low = String.downcase(String.trim(raw))

      case Regex.run(~r/\Arv64([a-z0-9_]+)\z/, low) do
        [_, rest] ->
          segs = String.split(rest, "_")

          if Enum.any?(segs, &(&1 == "")) do
            :error
          else
            [base_seg | multi_segs] = segs

            with {:ok, base_tokens} <- parse_cpuinfo_base_segment(base_seg),
                 {:ok, multi_tokens} <- parse_cpuinfo_multi_segments(multi_segs, []) do
              {:ok, base_tokens ++ multi_tokens}
            else
              :error -> :error
            end
          end

        _ ->
          :error
      end
    else
      :error
    end
  end

  defp parse_cpuinfo_base_segment(<<?g, d, _::binary>>) when d in ?0..?9, do: :error

  defp parse_cpuinfo_base_segment(<<?g, rest::binary>>) do
    parse_cpuinfo_ext_cluster(rest, ["zifencei", "zicsr", "d", "f", "a", "m", "i"])
  end

  defp parse_cpuinfo_base_segment(<<base_ch, rest::binary>>) when base_ch in [?i, ?e] do
    base_letter = <<base_ch>>

    with {:ok, ver, after_base} <- consume_riscv64_optional_version(rest),
         :ok <- validate_riscv64_base_version(base_letter, ver) do
      parse_cpuinfo_ext_cluster(after_base, [base_letter])
    else
      {:error, _} -> :error
    end
  end

  defp parse_cpuinfo_base_segment(_), do: :error

  defp parse_cpuinfo_ext_cluster(<<>>, rev_acc), do: {:ok, Enum.reverse(rev_acc)}

  defp parse_cpuinfo_ext_cluster(<<ch, _::binary>> = rem, rev_acc) when ch in [?z, ?s, ?x] do
    case parse_riscv64_multiletter_ext(rem, false) do
      {:ok, name, ver} -> {:ok, Enum.reverse([normalize_riscv64_ext_token(name, ver) | rev_acc])}
      {:error, _} -> :error
    end
  end

  defp parse_cpuinfo_ext_cluster(<<ch, rest::binary>>, rev_acc) do
    letter = <<ch>>

    if MapSet.member?(@riscv64_single_letter_exts, letter) do
      case consume_riscv64_optional_version(rest) do
        {:ok, ver, after_ver} ->
          tok = normalize_riscv64_ext_token(letter, ver)
          parse_cpuinfo_ext_cluster(after_ver, [tok | rev_acc])

        {:error, _} ->
          :error
      end
    else
      :error
    end
  end

  defp parse_cpuinfo_multi_segments([], rev_acc), do: {:ok, Enum.reverse(rev_acc)}

  defp parse_cpuinfo_multi_segments([<<ch, _::binary>> = seg | rest], rev_acc)
       when ch in [?z, ?s, ?x] do
    case parse_riscv64_multiletter_ext(seg, false) do
      {:ok, name, ver} ->
        parse_cpuinfo_multi_segments(rest, [normalize_riscv64_ext_token(name, ver) | rev_acc])

      {:error, _} ->
        :error
    end
  end

  defp parse_cpuinfo_multi_segments([seg | rest], rev_acc) do
    case parse_cpuinfo_ext_cluster(seg, []) do
      {:ok, toks} -> parse_cpuinfo_multi_segments(rest, Enum.reverse(toks, rev_acc))
      :error -> :error
    end
  end

  ## Private Helpers

  defp gpu_probe_snapshot do
    case Silico.GPU.probe() do
      {:ok, snap} when is_map(snap) -> {:ok, snap}
      _ -> :error
    end
  rescue
    _ -> :error
  end

  defp resolve_device_api(rt, device_id) do
    case Coordinator.runtime_get({DarkFlameMaster.GPU, :device_api, device_id}) do
      {:ok, api} when is_binary(api) and api != "" ->
        {:ok, api}

      _ ->
        case NIF.gpu_device_info(rt, device_id) do
          {:ok, %{device_api: api}} when is_binary(api) and api != "" -> {:ok, api}
          _ -> :error
        end
    end
  end

  defp ready_compute_gpu?(dev) do
    Map.get(dev, :state) == :ready and :compute in (Map.get(dev, :roles) || [])
  end

  defp normalize_gpu_vendor(vendor) when is_binary(vendor) do
    case String.downcase(String.trim(vendor)) do
      "amd" -> :amd
      "nvidia" -> :nvidia
      _ -> :other
    end
  end

  defp normalize_gpu_vendor(_), do: :other

  defp cgroup_quota_cap(topo) do
    case Map.get(topo, :affinity) do
      %{} = aff ->
        case Map.get(aff, :cgroup_cpu_quota) do
          %{effective_cpus: eff} when is_number(eff) and eff > 0 ->
            max(1, ceil(eff))

          _ ->
            nil
        end

      _ ->
        nil
    end
  end

  defp active_affinity_cpu_ids(topo) do
    aff_ids =
      case Map.get(topo, :affinity) do
        %{} = aff -> Map.get(aff, :cpu_ids) || []
        _ -> []
      end

    cpus = Map.get(topo, :cpus) || []

    cond do
      aff_ids != [] and cpus != [] ->
        online_set =
          cpus
          |> Enum.filter(&(is_map(&1) and Map.get(&1, :online, true) != false))
          |> Enum.map(&Map.get(&1, :id))
          |> MapSet.new()

        if MapSet.size(online_set) > 0 do
          Enum.filter(aff_ids, &MapSet.member?(online_set, &1))
        else
          aff_ids
        end

      true ->
        aff_ids
    end
  end

  defp physical_cores_in_affinity(topo) do
    aff_ids = active_affinity_cpu_ids(topo)
    phys_total = Map.get(topo, :physical_cores)

    cond do
      aff_ids != [] ->
        physical_cores_in_ids(topo, aff_ids)

      is_integer(phys_total) and phys_total > 0 ->
        phys_total

      true ->
        nil
    end
  end

  defp physical_cores_in_ids(topo, target_ids) when is_list(target_ids) do
    cpus = Map.get(topo, :cpus) || []
    phys_total = Map.get(topo, :physical_cores)

    if cpus != [] do
      id_set = MapSet.new(target_ids)

      distinct_cores =
        cpus
        |> Enum.filter(fn cpu ->
          is_map(cpu) and MapSet.member?(id_set, Map.get(cpu, :id)) and
            Map.get(cpu, :online, true) != false
        end)
        |> Enum.map(fn cpu ->
          {
            Map.get(cpu, :package_id, 0),
            Map.get(cpu, :die_id, 0),
            Map.get(cpu, :cluster_id, 0),
            Map.get(cpu, :core_id)
          }
        end)
        |> Enum.reject(fn {_pkg, _die, _cluster, core} -> is_nil(core) end)
        |> MapSet.new()
        |> MapSet.size()

      cond do
        distinct_cores > 0 -> distinct_cores
        is_integer(phys_total) and phys_total > 0 -> min(phys_total, length(target_ids))
        true -> length(target_ids)
      end
    else
      if is_integer(phys_total) and phys_total > 0 do
        min(phys_total, length(target_ids))
      else
        length(target_ids)
      end
    end
  end

  @doc false
  @spec feature_lists_consistent?(atom() | nil, String.t(), String.t() | nil) :: boolean()
  def feature_lists_consistent?(arch, flag_feat_str, eff_feat_str)
      when is_binary(flag_feat_str) and (is_binary(eff_feat_str) or is_nil(eff_feat_str)) do
    if not valid_feature_list_string?(flag_feat_str) or
         (is_binary(eff_feat_str) and not valid_feature_list_string?(eff_feat_str)) do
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

  defp parse_consistency_tokens(:riscv64, feat_str), do: parse_riscv64_feature_tokens(feat_str)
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
      evaluate_riscv64_parsed_tokens_detailed(tokens)

    {raw_enabled, MapSet.difference(expl_dis, raw_enabled)}
  end

  defp evaluate_flag_feature_tokens(arch, tokens) do
    {enabled, expl_dis} = evaluate_non_riscv_tokens(arch, tokens)
    {enabled, MapSet.difference(expl_dis, enabled)}
  end

  defp evaluate_effective_feature_tokens(_arch, []),
    do: {MapSet.new(), MapSet.new(), MapSet.new()}

  defp evaluate_effective_feature_tokens(:riscv64, tokens) do
    {raw, _exp_en, _bare_dual_en, _expl_dis} = evaluate_riscv64_parsed_tokens_detailed(tokens)
    {riscv64_synthesize_bundles(raw), raw, trailing_consistency_disables(:riscv64, tokens)}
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
          if MapSet.member?(@riscv64_experimental_exts, rest) or
               MapSet.member?(@riscv64_dual_spelling_exts, rest) do
            MapSet.put(acc, rest)
          else
            MapSet.put(acc, raw_name)
          end

        name ->
          if MapSet.member?(@riscv64_experimental_exts, name) do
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

  @doc false
  @spec extract_effective_target_flag_values_strict(term(), String.t()) ::
          {:ok, [String.t()]} | {:error, String.t()}
  def extract_effective_target_flag_values_strict(eff, flag)
      when is_binary(eff) and is_binary(flag) do
    flag_names = target_flag_aliases(flag)
    flag_eqs = Enum.map(flag_names, &(&1 <> "="))
    features_flag? = flag == "--target-features"

    eff
    |> String.split("\n", trim: true)
    |> Enum.reduce_while({:ok, []}, fn line, {:ok, acc} ->
      with {:ok, tokens} <- tokenize_effective_target_line(line),
           :ok <- validate_effective_target_line_start(line, tokens),
           {:ok, next_acc} <-
             do_extract_effective_line_flag_values_strict(
               tokens,
               flag,
               flag_names,
               flag_eqs,
               features_flag?,
               acc
             ) do
        {:cont, {:ok, next_acc}}
      else
        {:error, _} = err -> {:halt, err}
      end
    end)
    |> case do
      {:ok, vals} -> {:ok, Enum.reverse(vals)}
      {:error, _} = err -> err
    end
  end

  def extract_effective_target_flag_values_strict(_, _), do: {:ok, []}

  defp target_flag_aliases("--target-" <> rest = flag), do: [flag, "-target-" <> rest]
  defp target_flag_aliases(flag), do: [flag]

  defp validate_effective_target_line_start(_line, []), do: :ok

  defp validate_effective_target_line_start(line, [first | _]) do
    trimmed = String.trim(line)

    if trimmed == "Effective target configuration:" or raw_long_flag_token?(first) do
      :ok
    else
      {:error, "malformed non-flag line #{inspect(trimmed)} in effective_target"}
    end
  end

  @doc false
  @spec valid_feature_list_string?(term()) :: boolean()
  def valid_feature_list_string?(val) when is_binary(val) do
    cond do
      not String.valid?(val) ->
        false

      # Reject non-tab C0 controls, DEL, and C1 controls (\t is allowed only as
      # comma-continuation whitespace before a + enable token).
      Regex.match?(~r/[\x00-\x08\x0a-\x1f\x7f\x{80}-\x{9f}]/u, val) ->
        false

      val == "" or val != String.trim(val) ->
        false

      true ->
        val
        |> String.split(",")
        |> Enum.all?(fn part ->
          tok = String.trim_leading(part)

          part == String.trim_trailing(part) and
            not (String.starts_with?(tok, "-") and part != tok) and
            valid_feature_token?(tok)
        end)
    end
  end

  def valid_feature_list_string?(_), do: false

  defp valid_feature_token?(<<sign, name::binary>>) when sign in [?+, ?-] do
    cond do
      sign == ?- and String.starts_with?(name, "target-") ->
        false

      String.starts_with?(name, "experimental-") ->
        rest = binary_part(name, 13, byte_size(name) - 13)
        Regex.match?(~r/\A[a-z0-9][a-z0-9._-]*\z/, rest)

      true ->
        Regex.match?(~r/\A[a-z0-9][a-z0-9._-]*\z/, name)
    end
  end

  defp valid_feature_token?(_), do: false

  @doc false
  @spec valid_target_scalar_value?(term()) :: boolean()
  def valid_target_scalar_value?(val) when is_binary(val) do
    Regex.match?(~r/\A[A-Za-z0-9][A-Za-z0-9._-]*\z/, val)
  end

  def valid_target_scalar_value?(_), do: false

  defp extract_flag_value(line, flag) when is_binary(line) and is_binary(flag) do
    flag_names = target_flag_aliases(flag)
    flag_eqs = Enum.map(flag_names, &(&1 <> "="))
    features_flag? = flag == "--target-features"

    case tokenize_effective_target_line(line) do
      {:ok, tokens} ->
        do_extract_flag_tokens(tokens, flag_names, flag_eqs, features_flag?, [])

      {:error, _} ->
        []
    end
  end

  defp tokenize_effective_target_line(line) when is_binary(line) do
    do_tokenize_effective_line(line, [])
  end

  defp do_tokenize_effective_line(<<ch, rest::binary>>, acc) when ch in [?\s, ?\t, ?\r] do
    do_tokenize_effective_line(rest, acc)
  end

  defp do_tokenize_effective_line(<<>>, acc), do: {:ok, Enum.reverse(acc)}

  defp do_tokenize_effective_line(<<quote_ch, rest::binary>>, acc)
       when quote_ch in [?", ?'] do
    with {:ok, inner, after_quote} <- take_quoted_token(rest, quote_ch, <<>>),
         :ok <- require_token_boundary(after_quote) do
      trimmed_inner = String.trim_leading(inner)

      if String.starts_with?(trimmed_inner, "--") or
           String.starts_with?(trimmed_inner, "-target-") do
        {:error, "malformed quoted flag token #{inspect(inner)} in effective_target"}
      else
        do_tokenize_effective_line(after_quote, [{:quoted, inner} | acc])
      end
    end
  end

  defp do_tokenize_effective_line(bin, acc) do
    {word, rest} = take_unquoted_segment(bin, <<>>)

    case rest do
      <<quote_ch, after_open::binary>> when quote_ch in [?", ?'] ->
        if String.ends_with?(word, "=") do
          with {:ok, inner, after_quote} <- take_quoted_token(after_open, quote_ch, <<>>),
               :ok <- require_token_boundary(after_quote) do
            do_tokenize_effective_line(after_quote, [{:eq_quoted, word, inner} | acc])
          end
        else
          {:error, "malformed quoted token in effective_target"}
        end

      _ ->
        if trailing_padded_disable_at_eol?(word, rest) do
          {:ok, Enum.reverse([{:raw, word <> String.trim_trailing(rest, "\r")} | acc])}
        else
          do_tokenize_effective_line(rest, [{:raw, word} | acc])
        end
    end
  end

  defp trailing_padded_disable_at_eol?(word, rest) do
    trimmed_rest = String.trim_trailing(rest, "\r")

    feature_part =
      cond do
        String.starts_with?(word, "--target-features=") ->
          binary_part(word, 18, byte_size(word) - 18)

        String.starts_with?(word, "-target-features=") ->
          binary_part(word, 17, byte_size(word) - 17)

        String.starts_with?(word, "+") or
            (String.starts_with?(word, "-") and not String.starts_with?(word, "--") and
               not String.starts_with?(word, "-target-")) ->
          word

        true ->
          nil
      end

    trimmed_rest != "" and Regex.match?(~r/\A[ \t]+\z/, trimmed_rest) and
      is_binary(feature_part) and feature_part != "" and
      feature_part |> String.split(",") |> List.last() |> String.starts_with?("-")
  end

  defp take_quoted_token(<<>>, _quote_ch, _acc),
    do: {:error, "unclosed quote in effective_target"}

  defp take_quoted_token(<<quote_ch, rest::binary>>, quote_ch, acc),
    do: {:ok, acc, rest}

  defp take_quoted_token(<<ch, rest::binary>>, quote_ch, acc),
    do: take_quoted_token(rest, quote_ch, <<acc::binary, ch>>)

  defp require_token_boundary(<<>>), do: :ok
  defp require_token_boundary(<<ch, _::binary>>) when ch in [?\s, ?\t, ?\r], do: :ok
  defp require_token_boundary(_), do: {:error, "malformed quoted token in effective_target"}

  defp take_unquoted_segment(<<>>, acc), do: {acc, <<>>}

  defp take_unquoted_segment(<<ch, _::binary>> = rest, acc)
       when ch in [?\s, ?\t, ?\r, ?", ?'] do
    {acc, rest}
  end

  defp take_unquoted_segment(<<ch, rest::binary>>, acc) do
    take_unquoted_segment(rest, <<acc::binary, ch>>)
  end

  defp do_extract_effective_line_flag_values_strict(
         [],
         _flag,
         _flag_names,
         _flag_eqs,
         _features?,
         acc
       ),
       do: {:ok, acc}

  defp do_extract_effective_line_flag_values_strict(
         [{:raw, item} | rest],
         flag,
         flag_names,
         flag_eqs,
         features?,
         acc
       ) do
    cond do
      item in flag_names ->
        case rest do
          [] ->
            {:error, "dangling #{flag} flag without value in effective_target"}

          [{:raw, "="}] ->
            {:error, "dangling #{flag} flag without value in effective_target"}

          [{:raw, "="}, val_tok | tail] ->
            with {:ok, val, next_rest} <-
                   consume_flag_value_strict(val_tok, tail, flag, features?) do
              do_extract_effective_line_flag_values_strict(
                next_rest,
                flag,
                flag_names,
                flag_eqs,
                features?,
                [val | acc]
              )
            end

          [{:eq_quoted, "=", val} | tail] ->
            with {:ok, parsed, next_rest} <-
                   consume_flag_value_strict({:quoted, val}, tail, flag, features?) do
              do_extract_effective_line_flag_values_strict(
                next_rest,
                flag,
                flag_names,
                flag_eqs,
                features?,
                [parsed | acc]
              )
            end

          [val_tok | tail] ->
            eff_tok =
              case val_tok do
                {:raw, "=" <> rhs} when rhs != "" -> {:raw, rhs}
                other -> other
              end

            with {:ok, val, next_rest} <-
                   consume_flag_value_strict(eff_tok, tail, flag, features?) do
              do_extract_effective_line_flag_values_strict(
                next_rest,
                flag,
                flag_names,
                flag_eqs,
                features?,
                [val | acc]
              )
            end
        end

      item in flag_eqs ->
        case rest do
          [] ->
            {:error, "empty or malformed #{flag} value in effective_target (#{inspect(item)})"}

          [val_tok | tail] ->
            if raw_long_flag_token?(val_tok) do
              {:error, "empty or malformed #{flag} value in effective_target (#{inspect(item)})"}
            else
              with {:ok, val, next_rest} <-
                     consume_flag_value_strict(val_tok, tail, flag, features?) do
                do_extract_effective_line_flag_values_strict(
                  next_rest,
                  flag,
                  flag_names,
                  flag_eqs,
                  features?,
                  [val | acc]
                )
              end
            end
        end

      matched_eq = Enum.find(flag_eqs, &String.starts_with?(item, &1)) ->
        val =
          binary_part(item, byte_size(matched_eq), byte_size(item) - byte_size(matched_eq))

        with {:ok, parsed, next_rest} <-
               consume_flag_value_strict({:raw, val}, rest, flag, features?) do
          do_extract_effective_line_flag_values_strict(
            next_rest,
            flag,
            flag_names,
            flag_eqs,
            features?,
            [parsed | acc]
          )
        end

      escaped_target_flag_prefix?(item) ->
        {:error, "malformed escaped flag token #{inspect(item)} in effective_target"}

      true ->
        do_extract_effective_line_flag_values_strict(
          rest,
          flag,
          flag_names,
          flag_eqs,
          features?,
          acc
        )
    end
  end

  defp do_extract_effective_line_flag_values_strict(
         [{:eq_quoted, prefix, val} = tok | rest],
         flag,
         flag_names,
         flag_eqs,
         features?,
         acc
       ) do
    cond do
      prefix in flag_eqs ->
        with {:ok, parsed, next_rest} <-
               consume_flag_value_strict({:quoted, val}, rest, flag, features?) do
          do_extract_effective_line_flag_values_strict(
            next_rest,
            flag,
            flag_names,
            flag_eqs,
            features?,
            [parsed | acc]
          )
        end

      Enum.any?(flag_eqs, &String.starts_with?(prefix, &1)) ->
        {:error,
         "empty or malformed #{flag} value in effective_target (#{inspect(token_text(tok))})"}

      escaped_target_flag_prefix?(prefix) ->
        {:error, "malformed escaped flag token #{inspect(token_text(tok))} in effective_target"}

      true ->
        do_extract_effective_line_flag_values_strict(
          rest,
          flag,
          flag_names,
          flag_eqs,
          features?,
          acc
        )
    end
  end

  defp do_extract_effective_line_flag_values_strict(
         [_other | rest],
         flag,
         flag_names,
         flag_eqs,
         features?,
         acc
       ) do
    do_extract_effective_line_flag_values_strict(
      rest,
      flag,
      flag_names,
      flag_eqs,
      features?,
      acc
    )
  end

  defp escaped_target_flag_prefix?(str) when is_binary(str) do
    if String.contains?(str, "\\") do
      stripped = String.replace(str, "\\", "")
      String.starts_with?(stripped, "--target-") or String.starts_with?(stripped, "-target-")
    else
      false
    end
  end

  defp consume_flag_value_strict({:raw, "--" <> _}, _rest, flag, _features?) do
    {:error, "dangling #{flag} flag without value in effective_target"}
  end

  defp consume_flag_value_strict({:raw, "-target-" <> _}, _rest, flag, _features?) do
    {:error, "dangling #{flag} flag without value in effective_target"}
  end

  defp consume_flag_value_strict({:eq_quoted, "--" <> _, _}, _rest, flag, _features?) do
    {:error, "dangling #{flag} flag without value in effective_target"}
  end

  defp consume_flag_value_strict({:eq_quoted, "-target-" <> _, _}, _rest, flag, _features?) do
    {:error, "dangling #{flag} flag without value in effective_target"}
  end

  defp consume_flag_value_strict({:eq_quoted, _, _} = tok, _rest, flag, _features?) do
    {:error, "empty or malformed #{flag} value #{inspect(token_text(tok))} in effective_target"}
  end

  defp consume_flag_value_strict({tag, raw_val}, rest, flag, false)
       when tag in [:raw, :quoted] do
    cond do
      not valid_target_scalar_value?(raw_val) ->
        {:error, "empty or malformed #{flag} value #{inspect(raw_val)} in effective_target"}

      rest != [] and not raw_long_flag_token?(hd(rest)) ->
        {:error,
         "malformed trailing token #{inspect(token_text(hd(rest)))} after #{flag} in effective_target"}

      true ->
        {:ok, raw_val, rest}
    end
  end

  defp consume_flag_value_strict({tag, raw_val}, rest, flag, true)
       when tag in [:raw, :quoted] do
    if String.trim(raw_val) == "" do
      {:error, "empty or malformed #{flag} value #{inspect(raw_val)} in effective_target"}
    else
      {joined, next_rest} = consume_comma_continuations(raw_val, rest)

      cond do
        next_rest != [] and not raw_long_flag_token?(hd(next_rest)) ->
          {:error,
           "malformed trailing token #{inspect(token_text(hd(next_rest)))} after #{flag} in effective_target"}

        not valid_feature_list_string?(joined) ->
          {:error, "empty or malformed #{flag} value #{inspect(joined)} in effective_target"}

        true ->
          {:ok, joined, next_rest}
      end
    end
  end

  defp do_extract_flag_tokens([], _flag_names, _flag_eqs, _features?, acc),
    do: Enum.reverse(acc)

  defp do_extract_flag_tokens([{:raw, item} | rest], flag_names, flag_eqs, features?, acc) do
    cond do
      item in flag_names ->
        case rest do
          [] ->
            Enum.reverse(acc)

          [{:raw, "="}] ->
            Enum.reverse(acc)

          [{:raw, "="}, val_tok | tail] ->
            case consume_flag_value_lenient(val_tok, tail, features?) do
              {:ok, val, next_rest} ->
                do_extract_flag_tokens(next_rest, flag_names, flag_eqs, features?, [val | acc])

              :skip ->
                do_extract_flag_tokens([val_tok | tail], flag_names, flag_eqs, features?, acc)
            end

          [{:eq_quoted, "=", val} | tail] ->
            case consume_flag_value_lenient({:quoted, val}, tail, features?) do
              {:ok, parsed, next_rest} ->
                do_extract_flag_tokens(next_rest, flag_names, flag_eqs, features?, [parsed | acc])

              :skip ->
                do_extract_flag_tokens(tail, flag_names, flag_eqs, features?, acc)
            end

          [val_tok | tail] ->
            eff_tok =
              case val_tok do
                {:raw, "=" <> rhs} when rhs != "" -> {:raw, rhs}
                other -> other
              end

            case consume_flag_value_lenient(eff_tok, tail, features?) do
              {:ok, val, next_rest} ->
                do_extract_flag_tokens(next_rest, flag_names, flag_eqs, features?, [val | acc])

              :skip ->
                do_extract_flag_tokens([val_tok | tail], flag_names, flag_eqs, features?, acc)
            end
        end

      item in flag_eqs ->
        case rest do
          [] ->
            Enum.reverse(acc)

          [val_tok | tail] ->
            case consume_flag_value_lenient(val_tok, tail, features?) do
              {:ok, val, next_rest} ->
                do_extract_flag_tokens(next_rest, flag_names, flag_eqs, features?, [val | acc])

              :skip ->
                do_extract_flag_tokens([val_tok | tail], flag_names, flag_eqs, features?, acc)
            end
        end

      matched_eq = Enum.find(flag_eqs, &String.starts_with?(item, &1)) ->
        val =
          binary_part(item, byte_size(matched_eq), byte_size(item) - byte_size(matched_eq))

        case consume_flag_value_lenient({:raw, val}, rest, features?) do
          {:ok, parsed, next_rest} ->
            do_extract_flag_tokens(next_rest, flag_names, flag_eqs, features?, [parsed | acc])

          :skip ->
            do_extract_flag_tokens(rest, flag_names, flag_eqs, features?, acc)
        end

      true ->
        do_extract_flag_tokens(rest, flag_names, flag_eqs, features?, acc)
    end
  end

  defp do_extract_flag_tokens(
         [{:eq_quoted, prefix, val} | rest],
         flag_names,
         flag_eqs,
         features?,
         acc
       ) do
    if prefix in flag_eqs do
      case consume_flag_value_lenient({:quoted, val}, rest, features?) do
        {:ok, parsed, next_rest} ->
          do_extract_flag_tokens(next_rest, flag_names, flag_eqs, features?, [parsed | acc])

        :skip ->
          do_extract_flag_tokens(rest, flag_names, flag_eqs, features?, acc)
      end
    else
      do_extract_flag_tokens(rest, flag_names, flag_eqs, features?, acc)
    end
  end

  defp do_extract_flag_tokens([_other | rest], flag_names, flag_eqs, features?, acc) do
    do_extract_flag_tokens(rest, flag_names, flag_eqs, features?, acc)
  end

  defp consume_flag_value_lenient({:raw, "--" <> _}, _rest, _features?), do: :skip
  defp consume_flag_value_lenient({:raw, "-target-" <> _}, _rest, _features?), do: :skip
  defp consume_flag_value_lenient({:eq_quoted, _, _}, _rest, _features?), do: :skip

  defp consume_flag_value_lenient({tag, raw_val}, rest, false) when tag in [:raw, :quoted] do
    if raw_val != "" and not String.starts_with?(raw_val, "--") and
         not String.starts_with?(raw_val, "-target-") do
      {:ok, raw_val, rest}
    else
      :skip
    end
  end

  defp consume_flag_value_lenient({tag, raw_val}, rest, true) when tag in [:raw, :quoted] do
    if String.trim(raw_val) != "" and not String.starts_with?(raw_val, "--") and
         not String.starts_with?(raw_val, "-target-") do
      {joined, next_rest} = consume_comma_continuations(raw_val, rest)
      {:ok, joined, next_rest}
    else
      :skip
    end
  end

  defp consume_comma_continuations(acc, []), do: {acc, []}

  defp consume_comma_continuations(acc, [next_tok | tail] = rest) do
    if raw_long_flag_token?(next_tok) do
      {acc, rest}
    else
      case next_tok do
        {tag, next_str} when tag in [:raw, :quoted] ->
          cond do
            String.starts_with?(String.trim_leading(next_str), ",") ->
              # Preserve the separating space before ',' so padded tokens like
              # "+zba,-zba ,+i" never collapse into an active "-zba" disable.
              consume_comma_continuations(acc <> " " <> next_str, tail)

            String.ends_with?(String.trim_trailing(acc), ",") ->
              if String.starts_with?(String.trim_leading(next_str), "-") do
                consume_comma_continuations(acc <> " " <> next_str, tail)
              else
                consume_comma_continuations(acc <> next_str, tail)
              end

            true ->
              {acc, rest}
          end

        _ ->
          {acc, rest}
      end
    end
  end

  defp raw_long_flag_token?({:raw, "--" <> _}), do: true
  defp raw_long_flag_token?({:raw, "-target-" <> _}), do: true
  defp raw_long_flag_token?({:eq_quoted, "--" <> _, _}), do: true
  defp raw_long_flag_token?({:eq_quoted, "-target-" <> _, _}), do: true
  defp raw_long_flag_token?(_), do: false

  defp token_text({:raw, s}), do: s
  defp token_text({:quoted, s}), do: s
  defp token_text({:eq_quoted, prefix, s}), do: prefix <> s

  defp parse_triple_arch(lines, default_arch) do
    case Enum.flat_map(lines, &extract_flag_value(&1, "--target-triple")) do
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
