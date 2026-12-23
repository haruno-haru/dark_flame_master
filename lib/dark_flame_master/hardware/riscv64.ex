defmodule DarkFlameMaster.Hardware.Riscv64 do
  @moduledoc false

  alias DarkFlameMaster.{Coordinator, Hardware}
  alias DarkFlameMaster.Hardware.TargetFlags

  @ns DarkFlameMaster.Hardware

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

  @doc false
  def experimental_ext?(name), do: MapSet.member?(@riscv64_experimental_exts, name)

  @doc false
  def dual_spelling_ext?(name), do: MapSet.member?(@riscv64_dual_spelling_exts, name)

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
        case Hardware.cpu_topology() do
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
      case Hardware.cpu_topology() do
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
    case Hardware.cpu_topology() do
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

  @doc false
  def evaluate_riscv64_effective_tokens(lines) do
    lines
    |> Enum.flat_map(&TargetFlags.extract_flag_value(&1, "--target-features"))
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

  @doc false
  def evaluate_riscv64_parsed_tokens_detailed(parsed_tokens) do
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

  @doc false
  def riscv64_synthesize_bundles(enabled_set) do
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

  @doc false
  def classify_riscv64_tokens(enabled_set) do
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

  @doc false
  def parse_riscv64_feature_tokens(val) do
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

  @doc false
  def enrich_riscv64_host_topology(topo) when is_map(topo) do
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
    Coordinator.fetch_or_store({@ns, :linux_riscv64_cpuinfo_isa_v2}, fn ->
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
end
