defmodule DarkFlameMaster.Riscv64AotTest do
  use ExUnit.Case, async: true

  import Bitwise

  alias DarkFlameMaster.{AOT, Codegen, Dynamic, Hardware, Quantization, Toolchain}

  defmodule RiscvSampleKernels do
    import Nx.Defn
    alias DarkFlameMaster.Quantization

    defn elem_softmax_rmsnorm(x, w) do
      y = x * Nx.sigmoid(x)
      m = Nx.reduce_max(y, axes: [-1], keep_axes: true)
      e = Nx.exp(y - m)
      s = e / Nx.sum(e, axes: [-1], keep_axes: true)
      rms = Nx.rsqrt(Nx.mean(s * s, axes: [-1], keep_axes: true) + 1.0e-5)
      s * rms * w
    end

    defn mlp_f32(x, w1, b1, w2) do
      h = Nx.dot(x, w1) + b1
      h = h * Nx.sigmoid(h)
      Nx.dot(h, w2)
    end

    defn mlp_fused_half(x, w1, b1) do
      h = Nx.dot(x, w1) + b1
      h * Nx.sigmoid(h)
    end

    defn(gemm_nn(a, b), do: Nx.dot(a, b))
    defn(gemm_nt(a, b), do: Nx.dot(a, [1], b, [1]))
    defn(gemm_tn(a, b), do: Nx.dot(a, [0], b, [0]))
    defn(gemm_tt(a, b), do: Nx.dot(a, [0], b, [1]))
    defn(bmm_nn(a, b), do: Nx.dot(a, [2], [0], b, [1], [0]))
    defn(bmm_nt(a, b), do: Nx.dot(a, [2], [0], b, [2], [0]))
    defn(bmm_tn(a, b), do: Nx.dot(a, [1], [0], b, [1], [0]))
    defn(bmm_tt(a, b), do: Nx.dot(a, [1], [0], b, [2], [0]))
    defn(conv_same(x, k), do: Nx.conv(x, k, padding: :same))
    defn(conv_loss(x, k), do: Nx.sum(Nx.conv(x, k, padding: :same)))
    defn(conv_strided_loss(x, k), do: Nx.sum(Nx.conv(x, k, strides: [2, 2], padding: :same)))
    defn(w4_matmul(x, qw), do: Quantization.matmul(x, qw))
    defn(fft_1d(x), do: Nx.fft(x))
    defn(elem_add(x, y), do: x + y)
    defn(cholesky_op(a), do: Nx.LinAlg.cholesky(a))
    defn(qr_op(a), do: Nx.LinAlg.qr(a))
    defn(svd_op(a), do: Nx.LinAlg.svd(a))
  end

  defp fresh_temp_dir(prefix) do
    rand = :crypto.strong_rand_bytes(6) |> Base.encode16(case: :lower)
    dir = Path.join(System.tmp_dir!(), "#{prefix}_#{rand}")
    File.mkdir_p!(dir)
    on_exit(fn -> File.rm_rf(dir) end)
    dir
  end

  defp find_tool(names) do
    extra_dirs = ["/opt/homebrew/opt/llvm/bin", "/opt/homebrew/bin", "/usr/local/opt/llvm/bin"]

    Enum.find_value(names, fn name ->
      System.find_executable(name) ||
        Enum.find_value(extra_dirs, fn dir ->
          p = Path.join(dir, name)
          if File.regular?(p), do: p, else: nil
        end)
    end)
  end

  defp assert_close(got, expected, tol) do
    err =
      Nx.abs(Nx.subtract(Nx.as_type(got, :f64), Nx.as_type(expected, :f64)))
      |> Nx.reduce_max()
      |> Nx.to_number()

    assert err <= tol, "expected max_abs_err <= #{tol}, got #{err}"
  end

  defp guaranteed_foreign_triple do
    host_abi = Toolchain.host_os_arch_abi()

    cond do
      String.starts_with?(host_abi, "linux-riscv64-gnu") -> "x86_64-unknown-linux-gnu"
      true -> "riscv64-unknown-linux-gnu"
    end
  end

  defp cross_riscv_triple do
    host_abi = Toolchain.host_os_arch_abi()

    if String.starts_with?(host_abi, "linux-riscv64-gnu"),
      do: "riscv64-unknown-linux-musl",
      else: "riscv64-unknown-linux-gnu"
  end

  # Builds a compact synthetic ELF64 ET_DYN binary for negative/positive verifier testing.
  defp build_synthetic_elf64(opts) do
    e_machine = Keyword.get(opts, :e_machine, 243)
    e_version = Keyword.get(opts, :e_version, 1)
    e_ehsize = Keyword.get(opts, :e_ehsize, 64)
    e_flags = Keyword.get(opts, :e_flags, 0x4)
    needed_names = Keyword.get(opts, :needed, ["libc.so.6"])
    undef_syms = Keyword.get(opts, :undef_syms, [])
    defined_syms = Keyword.get(opts, :defined_syms, [])
    extra_dyn = Keyword.get(opts, :extra_dyn, [])
    dt_null_only? = Keyword.get(opts, :dt_null_only, false)
    dup_strtab? = Keyword.get(opts, :dup_strtab, false)
    include_hash? = Keyword.get(opts, :include_hash, true)
    include_sysv_hash? = Keyword.get(opts, :include_sysv_hash, false)
    sysv_nchain_override = Keyword.get(opts, :sysv_nchain_override, nil)
    sysv_buckets = Keyword.get(opts, :sysv_buckets, nil)
    sysv_chains = Keyword.get(opts, :sysv_chains, nil)
    gnu_hash_mode = Keyword.get(opts, :gnu_hash_mode, :empty)
    gnu_hash_symoffset_override = Keyword.get(opts, :gnu_hash_symoffset_override, nil)
    rela_sym_indices = Keyword.get(opts, :rela_sym_indices, nil)
    jmprel_sym_indices = Keyword.get(opts, :jmprel_sym_indices, nil)
    riscv_attrs_bins = Keyword.get(opts, :riscv_attrs_bins, nil)
    riscv_attrs_phdr? = Keyword.get(opts, :riscv_attrs_phdr, false)
    riscv_attrs_phdr_bins = Keyword.get(opts, :riscv_attrs_phdr_bins, nil)
    strip_sections? = Keyword.get(opts, :strip_sections, false)
    omit_dynsym_section? = Keyword.get(opts, :omit_dynsym_section, false)
    shnum_override = Keyword.get(opts, :shnum_override, nil)
    nobits_dynsym_link? = Keyword.get(opts, :nobits_dynsym_link, false)
    decoy_dynsym_strtab? = Keyword.get(opts, :decoy_dynsym_strtab, false)
    nobits_verneed_link? = Keyword.get(opts, :nobits_verneed_link, false)
    verneed_sh_addr_override = Keyword.get(opts, :verneed_sh_addr_override, nil)
    verneed_sh_info_override = Keyword.get(opts, :verneed_sh_info_override, nil)
    dup_verneed_section? = Keyword.get(opts, :dup_verneed_section, false)
    verneed_specs = Keyword.get(opts, :verneed_specs, nil)
    verneed_version = Keyword.get(opts, :verneed_version, 1)
    truncate_verneed? = Keyword.get(opts, :truncate_verneed, false)
    verneed_overlap? = Keyword.get(opts, :verneed_overlap, false)
    verneed_zero_cnt_zero_aux? = Keyword.get(opts, :verneed_zero_cnt_zero_aux, false)
    verneed_zero_cnt_nonzero_aux? = Keyword.get(opts, :verneed_zero_cnt_nonzero_aux, false)
    omit_pt_load? = Keyword.get(opts, :omit_pt_load, false)
    overlap_loads? = Keyword.get(opts, :overlap_loads, false)
    bad_load_align = Keyword.get(opts, :bad_load_align, nil)
    misalign_load? = Keyword.get(opts, :misalign_load, false)
    overflow_load_vaddr? = Keyword.get(opts, :overflow_load_vaddr, false)

    # Build dynstr containing all needed libs, symbols, and verneed names.
    ver_names =
      case verneed_specs do
        list when is_list(list) ->
          Enum.flat_map(list, fn {file, vers} -> [file | vers] end)

        _ ->
          []
      end

    all_strs =
      Enum.uniq(
        needed_names ++
          Enum.map(undef_syms, &elem(&1, 0)) ++
          Enum.map(defined_syms, &elem(&1, 0)) ++
          ver_names
      )

    {strtab, str_offs} =
      Enum.reduce(all_strs, {<<0>>, %{}}, fn s, {buf, offs} ->
        off = byte_size(buf)
        {buf <> s <> <<0>>, Map.put(offs, s, off)}
      end)

    decoy_strtab = <<0, "decoy_ok", 0>>

    # Layout inside single PT_LOAD starting at vaddr=0, offset=0 (size 0xD00):
    # 0x000: Ehdr (64 bytes)
    # 0x040: Phdrs (2..4 entries * 56 bytes)
    # 0x200: .dynstr
    # 0x380: decoy .strtab (optional)
    # 0x400: .dynsym (24 bytes per sym: null sym + undef_syms + defined_syms)
    # 0x600: .gnu.hash (or 0xCC0 for :unterminated_chain so chain tail is all zeros to 0xD00)
    # 0x680: .hash (SysV, optional)
    # 0x700: .gnu.version_r (if verneed_specs != nil)
    # 0x900: .dynamic
    # 0xB00: .rela.dyn (optional)
    # 0xB80: .rela.plt (optional)
    # 0xC00: .riscv.attributes blobs (up to 2 blobs: 0xC00 and 0xC60)
    # 0xE00: section headers (if not stripped)
    dynstr_off = 0x200
    decoy_strtab_off = 0x380
    dynsym_off = 0x400
    gnu_hash_off = if gnu_hash_mode == :unterminated_chain, do: 0xCC0, else: 0x600
    sysv_hash_off = 0x680
    verneed_off = 0x700
    dynamic_off = 0x900
    rela_off = 0xB00
    jmprel_off = 0xB80
    riscv_attr_base_off = 0xC00
    load_filesz = 0xD00
    shoff = 0xE00

    dynsym_entries =
      [<<0::192>>] ++
        Enum.map(undef_syms, fn {name, bind} ->
          name_off = Map.fetch!(str_offs, name)
          st_info = bsl(bind, 4) ||| 2
          <<name_off::little-32, st_info::8, 0::8, 0::little-16, 0::little-64, 0::little-64>>
        end) ++
        Enum.map(defined_syms, fn {name, bind} ->
          name_off = Map.fetch!(str_offs, name)
          st_info = bsl(bind, 4) ||| 2
          <<name_off::little-32, st_info::8, 0::8, 1::little-16, 0x100::little-64, 16::little-64>>
        end)

    dynsym_bin = IO.iodata_to_binary(dynsym_entries)
    sym_count = length(dynsym_entries)
    undef_count = 1 + length(undef_syms)
    def_count = length(defined_syms)

    gnu_hash_bin =
      case gnu_hash_mode do
        :empty ->
          eff_symoff = gnu_hash_symoffset_override || sym_count

          <<1::little-32, eff_symoff::little-32, 1::little-32, 0::little-32, 0::little-64,
            0::little-32>>

        :chain ->
          # nbuckets=2, symoffset=undef_count, bloom_size=1, bloom_shift=6,
          # buckets=[0, undef_count], chains of length def_count ending with LSB=1.
          chains =
            for idx <- 0..(max(def_count, 1) - 1), into: <<>> do
              word = if idx == max(def_count, 1) - 1, do: 0x12345679, else: 0x12345678
              <<word::little-32>>
            end

          <<2::little-32, undef_count::little-32, 1::little-32, 6::little-32, 0::little-64,
            0::little-32, undef_count::little-32, chains::binary>>

        :bad_bloom_size ->
          # bloom_size=3 (not a power of two)
          <<1::little-32, sym_count::little-32, 3::little-32, 0::little-32, 0::little-64,
            0::little-64, 0::little-64, 0::little-32>>

        :bad_bloom_shift ->
          # bloom_shift=64 (invalid for ELF64)
          <<1::little-32, sym_count::little-32, 1::little-32, 64::little-32, 0::little-64,
            0::little-32>>

        :zero_symoffset ->
          <<1::little-32, 0::little-32, 1::little-32, 0::little-32, 0::little-64, 0::little-32>>

        :bad_small_bucket ->
          # bucket[0]=1 (< symoffset=undef_count>=2), bucket[1]=undef_count (valid max_bucket)
          <<2::little-32, max(undef_count, 2)::little-32, 1::little-32, 6::little-32,
            0::little-64, 1::little-32, max(undef_count, 2)::little-32, 0x1::little-32>>

        :unterminated_chain ->
          # Placed at 0xCC0 so all remaining bytes up to PT_LOAD end 0xD00 are 0 (LSB=0).
          <<1::little-32, undef_count::little-32, 1::little-32, 6::little-32, 0::little-64,
            undef_count::little-32>>
      end

    sysv_nchain = sysv_nchain_override || sym_count

    sysv_hash_bin =
      if include_sysv_hash? do
        buckets = sysv_buckets || [0]
        chains = sysv_chains || List.duplicate(0, sysv_nchain)
        buckets_bin = for b <- buckets, into: <<>>, do: <<b::little-32>>
        chains_bin = for c <- chains, into: <<>>, do: <<c::little-32>>

        <<length(buckets)::little-32, length(chains)::little-32, buckets_bin::binary,
          chains_bin::binary>>
      else
        <<>>
      end

    rela_bin =
      if is_list(rela_sym_indices) and rela_sym_indices != [] do
        for sym_idx <- rela_sym_indices, into: <<>> do
          r_info = bsl(sym_idx, 32) ||| 1
          <<0x100::little-64, r_info::little-64, 0::little-64>>
        end
      else
        <<>>
      end

    jmprel_bin =
      if is_list(jmprel_sym_indices) and jmprel_sym_indices != [] do
        for sym_idx <- jmprel_sym_indices, into: <<>> do
          r_info = bsl(sym_idx, 32) ||| 5
          <<0x120::little-64, r_info::little-64, 0::little-64>>
        end
      else
        <<>>
      end

    {verneed_bin, verneed_cnt} =
      case verneed_specs do
        [{file1, [v1 | _]}, {file2, _}] when verneed_overlap? ->
          # Two valid Verneed headers (both vn_version=1, vn_cnt=1) pointing to the
          # exact same Vernaux record at offset 32 to isolate overlap detection.
          vn1 =
            <<verneed_version::little-16, 1::little-16, Map.fetch!(str_offs, file1)::little-32,
              32::little-32, 16::little-32>>

          vn2 =
            <<verneed_version::little-16, 1::little-16, Map.fetch!(str_offs, file2)::little-32,
              16::little-32, 0::little-32>>

          shared_aux =
            <<0::little-32, 0::little-16, 2::little-16, Map.fetch!(str_offs, v1)::little-32,
              0::little-32>>

          {vn1 <> vn2 <> shared_aux, 2}

        list when is_list(list) and list != [] ->
          zero_cnt? = verneed_zero_cnt_zero_aux? or verneed_zero_cnt_nonzero_aux?

          {chunks, _} =
            list
            |> Enum.with_index()
            |> Enum.map_reduce(0, fn {{file, vers}, idx}, _ ->
              is_last_vn = idx == length(list) - 1
              aux_count = if zero_cnt?, do: 0, else: length(vers)
              vn_size = 16 + length(vers) * 16
              vn_next = if is_last_vn, do: 0, else: vn_size
              vn_aux_off = if verneed_zero_cnt_zero_aux?, do: 0, else: 16

              vn_hdr =
                <<verneed_version::little-16, aux_count::little-16,
                  Map.fetch!(str_offs, file)::little-32, vn_aux_off::little-32,
                  vn_next::little-32>>

              aux_bins =
                vers
                |> Enum.with_index()
                |> Enum.map(fn {vname, vidx} ->
                  vna_next = if vidx == length(vers) - 1, do: 0, else: 16

                  <<0::little-32, 0::little-16, vidx + 2::little-16,
                    Map.fetch!(str_offs, vname)::little-32, vna_next::little-32>>
                end)

              entry_bin = IO.iodata_to_binary([vn_hdr | aux_bins])
              {entry_bin, 0}
            end)

          full = IO.iodata_to_binary(chunks)

          bin =
            if truncate_verneed?, do: binary_part(full, 0, min(byte_size(full), 12)), else: full

          {bin, length(list)}

        _ ->
          {<<>>, 0}
      end

    dyn_entries =
      if dt_null_only? do
        [{0, 0}]
      else
        base =
          Enum.map(needed_names, fn n -> {1, Map.fetch!(str_offs, n)} end) ++
            [
              {5, dynstr_off},
              {10, byte_size(strtab)},
              {6, dynsym_off},
              {11, 24}
            ] ++
            if(dup_strtab?, do: [{5, dynstr_off}], else: []) ++
            if(include_sysv_hash?, do: [{4, sysv_hash_off}], else: []) ++
            if(include_hash?, do: [{0x6FFFFEF5, gnu_hash_off}], else: []) ++
            if(byte_size(rela_bin) > 0,
              do: [{7, rela_off}, {8, byte_size(rela_bin)}, {9, 24}],
              else: []
            ) ++
            if(byte_size(jmprel_bin) > 0,
              do: [{23, jmprel_off}, {2, byte_size(jmprel_bin)}, {20, 7}],
              else: []
            ) ++
            if(verneed_cnt > 0,
              do: [{0x6FFFFFFE, verneed_off}, {0x6FFFFFFF, verneed_cnt}],
              else: []
            ) ++
            extra_dyn ++
            [{0, 0}]

        base
      end

    dyn_bin =
      dyn_entries
      |> Enum.map(fn {t, v} -> <<t::little-signed-64, v::little-64>> end)
      |> IO.iodata_to_binary()

    {sec_attr_placements, next_attr_off} =
      case riscv_attrs_bins do
        bins when is_list(bins) and bins != [] ->
          Enum.map_reduce(bins, riscv_attr_base_off, fn bin, off ->
            aligned_next = off + div(byte_size(bin) + 3, 4) * 4
            {{off, bin}, aligned_next}
          end)

        _ ->
          {[], riscv_attr_base_off}
      end

    {phdr_only_attr_placements, _} =
      case riscv_attrs_phdr_bins do
        bins when is_list(bins) and bins != [] ->
          Enum.map_reduce(bins, next_attr_off, fn bin, off ->
            aligned_next = off + div(byte_size(bin) + 3, 4) * 4
            {{off, bin}, aligned_next}
          end)

        _ ->
          {[], next_attr_off}
      end

    attr_placements = sec_attr_placements ++ phdr_only_attr_placements

    load_align = bad_load_align || 0x10000
    # 0xFFFFFFFFFFFF0000 is 64 KiB aligned (congruent with offset=0) so it isolates u64 wrap!
    load_vaddr = if overflow_load_vaddr?, do: 0xFFFFFFFFFFFF0000, else: 0
    load_memsz = if overflow_load_vaddr?, do: 0x20000, else: load_filesz
    load_vaddr = if misalign_load?, do: 0x1001, else: load_vaddr

    phdr_load =
      <<1::little-32, 5::little-32, 0::little-64, load_vaddr::little-64, load_vaddr::little-64,
        load_filesz::little-64, load_memsz::little-64, load_align::little-64>>

    phdr_load_overlap =
      <<1::little-32, 4::little-32, 0::little-64, 0x100::little-64, 0x100::little-64,
        0x200::little-64, 0x200::little-64, 1::little-64>>

    phdr_dyn =
      <<2::little-32, 6::little-32, dynamic_off::little-64, dynamic_off::little-64,
        dynamic_off::little-64, byte_size(dyn_bin)::little-64, byte_size(dyn_bin)::little-64,
        8::little-64>>

    phdr_attr_targets =
      cond do
        phdr_only_attr_placements != [] -> phdr_only_attr_placements
        riscv_attrs_phdr? and sec_attr_placements != [] -> sec_attr_placements
        true -> []
      end

    phdr_attrs =
      Enum.map(phdr_attr_targets, fn {off, bin} ->
        <<0x70000003::little-32, 4::little-32, off::little-64, 0::little-64, 0::little-64,
          byte_size(bin)::little-64, byte_size(bin)::little-64, 1::little-64>>
      end)

    phdrs_list =
      cond do
        omit_pt_load? -> [phdr_dyn] ++ phdr_attrs
        overlap_loads? -> [phdr_load, phdr_load_overlap, phdr_dyn] ++ phdr_attrs
        true -> [phdr_load, phdr_dyn] ++ phdr_attrs
      end

    phdrs_bin = IO.iodata_to_binary(phdrs_list)
    phnum = length(phdrs_list)

    # Sections:
    # 0: SHT_NULL
    # 1: SHT_STRTAB (.dynstr)
    # 2: SHT_NOBITS (intentionally huge OOB offset+size for sh_link tests)
    # 3: SHT_STRTAB (decoy strtab at decoy_strtab_off with different size)
    # 4: SHT_DYNSYM (unless omitted)
    # 5: SHT_GNU_verneed (when verneed_cnt > 0 or nobits_verneed_link?)
    sec_null = :binary.copy(<<0>>, 64)

    sec_strtab =
      <<0::little-32, 3::little-32, 2::little-64, dynstr_off::little-64, dynstr_off::little-64,
        byte_size(strtab)::little-64, 0::little-32, 0::little-32, 1::little-64, 0::little-64>>

    sec_nobits =
      <<0::little-32, 8::little-32, 3::little-64, 0x2000::little-64, 0x50000::little-64,
        0x50000::little-64, 0::little-32, 0::little-32, 8::little-64, 0::little-64>>

    sec_decoy_strtab =
      <<0::little-32, 3::little-32, 2::little-64, decoy_strtab_off::little-64,
        decoy_strtab_off::little-64, byte_size(decoy_strtab)::little-64, 0::little-32,
        0::little-32, 1::little-64, 0::little-64>>

    dynsym_link =
      cond do
        nobits_dynsym_link? -> 2
        decoy_dynsym_strtab? -> 3
        true -> 1
      end

    sec_dynsym =
      <<0::little-32, 11::little-32, 2::little-64, dynsym_off::little-64, dynsym_off::little-64,
        byte_size(dynsym_bin)::little-64, dynsym_link::little-32, 1::little-32, 8::little-64,
        24::little-64>>

    verneed_link = if nobits_verneed_link?, do: 2, else: 1
    verneed_sh_addr = verneed_sh_addr_override || verneed_off
    verneed_sh_info = verneed_sh_info_override || verneed_cnt

    sec_verneed =
      <<0::little-32, 0x6FFFFFFE::little-32, 2::little-64, verneed_sh_addr::little-64,
        verneed_off::little-64, byte_size(verneed_bin)::little-64, verneed_link::little-32,
        verneed_sh_info::little-32, 8::little-64, 0::little-64>>

    sec_attrs =
      Enum.map(sec_attr_placements, fn {off, bin} ->
        <<0::little-32, 0x70000003::little-32, 0::little-64, 0::little-64, off::little-64,
          byte_size(bin)::little-64, 0::little-32, 0::little-32, 1::little-64, 0::little-64>>
      end)

    verneed_secs =
      cond do
        dup_verneed_section? -> [sec_verneed, sec_verneed]
        verneed_cnt > 0 or nobits_verneed_link? -> [sec_verneed]
        true -> []
      end

    sections_list =
      if strip_sections? do
        []
      else
        [sec_null, sec_strtab, sec_nobits, sec_decoy_strtab] ++
          if(omit_dynsym_section?, do: [], else: [sec_dynsym]) ++
          verneed_secs ++
          sec_attrs
      end

    sections_bin = IO.iodata_to_binary(sections_list)
    actual_shoff = if strip_sections?, do: 0, else: shoff
    actual_shnum = shnum_override || length(sections_list)

    ehdr =
      <<0x7F, ?E, ?L, ?F, 2, 1, 1, 0, 0::64, 3::little-16, e_machine::little-16,
        e_version::little-32, 0::little-64, 64::little-64, actual_shoff::little-64,
        e_flags::little-32, e_ehsize::little-16, 56::little-16, phnum::little-16, 64::little-16,
        actual_shnum::little-16, 0::little-16>>

    total_size = if strip_sections?, do: shoff, else: shoff + byte_size(sections_bin)
    base = :binary.copy(<<0>>, total_size)

    base
    |> patch_binary(0, ehdr)
    |> patch_binary(64, phdrs_bin)
    |> patch_binary(dynstr_off, strtab)
    |> patch_binary(decoy_strtab_off, decoy_strtab)
    |> patch_binary(dynsym_off, dynsym_bin)
    |> patch_binary(gnu_hash_off, gnu_hash_bin)
    |> patch_binary(sysv_hash_off, sysv_hash_bin)
    |> patch_binary(verneed_off, verneed_bin)
    |> patch_binary(dynamic_off, dyn_bin)
    |> patch_binary(rela_off, rela_bin)
    |> patch_binary(jmprel_off, jmprel_bin)
    |> then(fn b ->
      Enum.reduce(attr_placements, b, fn {off, bin}, acc -> patch_binary(acc, off, bin) end)
    end)
    |> then(fn b -> if strip_sections?, do: b, else: patch_binary(b, shoff, sections_bin) end)
  end

  defp build_riscv_attrs_blob(tags_bin) when is_binary(tags_bin) do
    sub_body = <<1::8, byte_size(tags_bin) + 5::little-32, tags_bin::binary>>
    vendor_payload = <<"riscv", 0, sub_body::binary>>
    <<"A", byte_size(vendor_payload) + 4::little-32, vendor_payload::binary>>
  end

  defp build_synthetic_rv64_builtins_obj(opts) do
    e_flags = Keyword.get(opts, :e_flags, 0x4)
    st_bind = Keyword.get(opts, :st_bind, 1)
    st_type = Keyword.get(opts, :st_type, 2)
    st_shndx = Keyword.get(opts, :st_shndx, 1)
    st_value = Keyword.get(opts, :st_value, 0)
    st_size = Keyword.get(opts, :st_size, 16)
    text_sh_type = Keyword.get(opts, :text_sh_type, 1)
    text_sh_flags = Keyword.get(opts, :text_sh_flags, 0x6)
    text_sh_size = Keyword.get(opts, :text_sh_size, 64)

    names = [
      "__extendhfsf2",
      "__extendhfdf2",
      "__truncsfhf2",
      "__truncsfbf2",
      "__truncdfhf2",
      "__truncdfbf2"
    ]

    {strtab, offs} =
      Enum.reduce(names, {<<0>>, %{}}, fn n, {buf, map} ->
        {buf <> n <> <<0>>, Map.put(map, n, byte_size(buf))}
      end)

    st_info = bsl(st_bind, 4) ||| band(st_type, 0xF)

    symtab =
      IO.iodata_to_binary([
        <<0::192>>
        | Enum.map(names, fn n ->
            <<Map.fetch!(offs, n)::little-32, st_info::8, 0::8, st_shndx::little-16,
              st_value::little-64, st_size::little-64>>
          end)
      ])

    text_off = 0x100
    strtab_off = 0x200
    symtab_off = 0x300
    shoff = 0x500

    sec_null = :binary.copy(<<0>>, 64)

    sec_text =
      <<0::little-32, text_sh_type::little-32, text_sh_flags::little-64, 0::little-64,
        text_off::little-64, text_sh_size::little-64, 0::little-32, 0::little-32, 4::little-64,
        0::little-64>>

    sec_strtab =
      <<0::little-32, 3::little-32, 0::little-64, 0::little-64, strtab_off::little-64,
        byte_size(strtab)::little-64, 0::little-32, 0::little-32, 1::little-64, 0::little-64>>

    sec_symtab =
      <<0::little-32, 2::little-32, 0::little-64, 0::little-64, symtab_off::little-64,
        byte_size(symtab)::little-64, 2::little-32, 1::little-32, 8::little-64, 24::little-64>>

    sections_bin = sec_null <> sec_text <> sec_strtab <> sec_symtab

    ehdr =
      <<0x7F, ?E, ?L, ?F, 2, 1, 1, 0, 0::64, 1::little-16, 243::little-16, 1::little-32,
        0::little-64, 0::little-64, shoff::little-64, e_flags::little-32, 64::little-16,
        0::little-16, 0::little-16, 64::little-16, 4::little-16, 0::little-16>>

    :binary.copy(<<0>>, shoff + byte_size(sections_bin))
    |> patch_binary(0, ehdr)
    |> patch_binary(strtab_off, strtab)
    |> patch_binary(symtab_off, symtab)
    |> patch_binary(shoff, sections_bin)
  end

  defp patch_binary(base, _off, <<>>), do: base

  defp patch_binary(base, off, chunk) do
    prefix = binary_part(base, 0, off)
    tail_off = off + byte_size(chunk)
    suffix = binary_part(base, tail_off, byte_size(base) - tail_off)
    prefix <> chunk <> suffix
  end

  describe "Hardware RISC-V ISA feature extraction, constraints, and topology mapping" do
    test "parses riscv64 features, +b expansion, zve* vector subsets, and true LLVM disable rules" do
      u74_eff = """
      --target-triple riscv64-unknown-linux-gnu
      --target-cpu sifive-u74
      --target-features +64bit,+a,+c,+d,+f,+i,+m,+zaamo,+zalrsc,+zca,+zcd,+zicsr,+zifencei,+zmmul
      --target-abi lp64d
      """

      assert Hardware.extract_required_cpu_features(u74_eff) == [:rva, :rvc, :rvd, :rvf, :rvm]
      assert Hardware.extract_required_cpu_constraints(u74_eff) == ["zcd"]

      # +b expands to zba/zbb/zbs; -b does NOT delete explicit zba/zbb/zbs.
      plus_b = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +b,+64bit,+i
      """

      assert Hardware.extract_required_cpu_features(plus_b) == [:zba, :zbb, :zbs]

      neg_b_keeps_subext = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +m,+a,+f,+d,+c,+zba,+zbb,+zbs,-b
      """

      assert Hardware.extract_required_cpu_features(neg_b_keeps_subext) ==
               [:rva, :rvc, :rvd, :rvf, :rvm, :zba, :zbb, :zbs]

      # +b,-zba expands +b before reduction so -zba removes :zba and keeps :zbb, :zbs.
      plus_b_neg_zba = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +m,+a,+f,+d,+c,+b,-zba
      """

      assert Hardware.extract_required_cpu_features(plus_b_neg_zba) ==
               [:rva, :rvc, :rvd, :rvf, :rvm, :zbb, :zbs]

      assert Hardware.extract_required_cpu_constraints(plus_b_neg_zba) == ["zcd"]

      # Isolated bare +v,-v retains implied zve64d/zve32x (:v1_0) without vector-crypto masking.
      bare_v_neg_v = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +m,+a,+f,+d,+c,+v,-v
      """

      assert :v1_0 in Hardware.extract_required_cpu_features(bare_v_neg_v)

      # LLVM enable-implication closure: +v,-v retains implied zve64d/zve32x (:v1_0),
      # and -v does NOT disable vector crypto extensions (zvbb/zvbc/zvkn/zvknha).
      neg_v_keeps_zv = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +m,+a,+f,+d,+c,+v,+zvbb,+zvbc,+zvkn,+zvknha,-v
      """

      neg_v_feats = Hardware.extract_required_cpu_features(neg_v_keeps_zv)
      assert :v1_0 in neg_v_feats
      assert :zvbb in neg_v_feats
      assert :zvbc in neg_v_feats
      assert :zvkn in neg_v_feats
      assert :zvknha in neg_v_feats

      # Discriminating case-sensitive disable matching: lowercase -zfh drops :zfh while
      # uppercase -ZFH is ignored by LLVM, retaining :zfh.
      zfh_neg_zfh = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +m,+a,+f,+d,+c,+zfh,-zfh
      """

      zfh_feats = Hardware.extract_required_cpu_features(zfh_neg_zfh)
      assert :zfhmin in zfh_feats
      refute :zfh in zfh_feats

      zfh_neg_upper = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +m,+a,+f,+d,+c,+zfh,-ZFH
      """

      zfh_upper_feats = Hardware.extract_required_cpu_features(zfh_neg_upper)
      assert :zfh in zfh_upper_feats
      assert :zfhmin in zfh_upper_feats

      # Standalone zmmul/zaamo/zalrsc track exact subset constraints without over-requiring
      # full :rvm/:rva (while zaamo+zalrsc synthesizes :rva per LLVM RISCVISAInfo), zca without D
      # synthesizes :rvc while +d,+zca stays a subset constraint (so rv64imafd_zce never requires
      # full :rvc/Zcd), zcd and non-CHERI c+d preserve "zcd" as a distinct required constraint,
      # RV32-only zcf fails closed as a constraint, and disabling parent m/c while retaining
      # implied zmmul/zca retains exact subset constraints.
      for {feat_flag, expected_atoms, expected_constraints} <- [
            {"+zmmul", [], ["zmmul"]},
            {"+zaamo", [], ["zaamo"]},
            {"+zalrsc", [], ["zalrsc"]},
            {"+zaamo,+zalrsc", [:rva], []},
            {"+zca", [:rvc], []},
            {"+d,+zca", [:rvd, :rvf], ["zca"]},
            {"+c,+d", [:rvc, :rvd, :rvf], ["zcd"]},
            {"+zcd", [:rvc, :rvd, :rvf], ["zcd"]}
          ] do
        eff = """
        --target-triple riscv64-unknown-linux-gnu
        --target-features +64bit,+i,#{feat_flag}
        """

        assert Hardware.extract_required_cpu_features(eff) == expected_atoms
        assert Hardware.extract_required_cpu_constraints(eff) == expected_constraints
      end

      zcf_eff = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +64bit,+i,+zcf
      """

      assert Hardware.extract_required_cpu_features(zcf_eff) == []
      assert Hardware.extract_required_cpu_constraints(zcf_eff) == ["zcf"]

      u74_neg_m = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +64bit,+i,+m,+a,+f,+d,+c,+zmmul,-m
      """

      refute :rvm in Hardware.extract_required_cpu_features(u74_neg_m)
      assert "zmmul" in Hardware.extract_required_cpu_constraints(u74_neg_m)

      u74_neg_c = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +64bit,+i,+m,+a,+f,+d,+c,+zca,-c
      """

      refute :rvc in Hardware.extract_required_cpu_features(u74_neg_c)
      assert "zca" in Hardware.extract_required_cpu_constraints(u74_neg_c)

      # Standalone +zvkt does not over-imply :v1_0, while failing closed via "zvkt" constraint.
      zvkt_only = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +64bit,+i,+zvkt
      """

      assert Hardware.extract_required_cpu_features(zvkt_only) == []
      assert Hardware.extract_required_cpu_constraints(zvkt_only) == ["zvkt"]

      # Pre-ratification RVV 0.7 and major-only vector versions (v0, v1, v2) MUST classify
      # consistently in both base-extension and underscore-extension positions.
      for v07_arch <- ["rv64i2p1_v0p7", "rv64imafdcv0p7"] do
        {v07_feats, v07_constraints} = Hardware.extract_riscv64_arch_string_requirements(v07_arch)
        refute :v1_0 in v07_feats
        assert "v0p7" in v07_constraints
      end

      assert {:ok, {[:rva, :rvc, :rvd, :rvf, :rvm], ["v0p0", "zcd"]}} ==
               Hardware.extract_riscv64_arch_string_requirements_checked("rv64imafdcv0")

      assert {:ok, {[], ["v0p0"]}} ==
               Hardware.extract_riscv64_arch_string_requirements_checked("rv64i2p1_v0")

      assert {:ok, {[], ["v2p0"]}} ==
               Hardware.extract_riscv64_arch_string_requirements_checked("rv64i2p1v2")

      assert {:ok, {[], ["v2p0"]}} ==
               Hardware.extract_riscv64_arch_string_requirements_checked("rv64i2p1_v2")

      assert {:ok, {[], ["v2p0"]}} ==
               Hardware.extract_riscv64_arch_string_requirements_checked("rv64i2p1_v2p0")

      assert {:ok, {[:rvd, :rvf, :v1_0], ["zvl128b"]}} ==
               Hardware.extract_riscv64_arch_string_requirements_checked("rv64i2p1_v1")

      assert {:ok, {[:rva, :rvc, :rvd, :rvf, :rvm, :v1_0], ["zcd", "zvl128b"]}} ==
               Hardware.extract_riscv64_arch_string_requirements_checked("rv64imafdcv1")

      # CHERI y0p98 is accepted in canonical ELF and general RISC-V ISA parsers (ordered after h)
      # and suppresses Zcd while allowing Zca -> C synthesis alongside D.
      cheri_y_elf = "rv64i2p1_f2p2_d2p2_c2p0_y0p98_zicsr2p0_zca1p0"

      assert {:ok, ["i", "f", "d", "c", "y0p98", "zicsr", "zca"]} ==
               Hardware.parse_riscv64_elf_arch_string(cheri_y_elf)

      assert {:ok, ["i", "f", "d", "c", "y0p98", "zicsr", "zca"]} ==
               Hardware.parse_riscv64_arch_string(cheri_y_elf)

      assert {:ok, {[:rvc, :rvd, :rvf], ["y0p98"]}} ==
               Hardware.extract_riscv64_arch_string_requirements_checked(cheri_y_elf)

      assert {:ok, {[:rvc, :rvd, :rvf], ["y0p98"]}} ==
               Hardware.extract_riscv64_arch_string_requirements_checked(
                 "rv64i2p1_f2p2_d2p2_y0p98_zicsr2p0_zca1p0"
               )

      # General RISC-V ISA parser supports single-letter clusters after base or "_", direct
      # transition from single-letter runs into multi-letter extensions, 2-char major-only
      # multi-letter versions (zk1/xa2), and vendor identifiers containing mid-token NpN.
      assert {:ok, ["i", "m", "a", "c", "zicsr", "zifencei"]} ==
               Hardware.parse_riscv64_arch_string("rv64imaczicsr_zifencei")

      assert {:ok, {[:rva, :rvc, :rvm], []}} ==
               Hardware.extract_riscv64_arch_string_requirements_checked("rv64imaczicsr_zifencei")

      assert {:ok, ["i", "m", "a", "f", "d"]} ==
               Hardware.parse_riscv64_arch_string("rv64i_mafd")

      assert {:ok, ["i", "m", "a", "f", "d", "zba"]} ==
               Hardware.parse_riscv64_arch_string("rv64i_mafdzba")

      assert {:ok, ["i", "m", "zba"]} ==
               Hardware.parse_riscv64_arch_string("rv64im2p0zba")

      assert {:ok, ["g", "c"]} == Hardware.parse_riscv64_arch_string("rv64gc")
      assert {:ok, ["g", "zba"]} == Hardware.parse_riscv64_arch_string("rv64gzba")

      assert {:ok, ["g", "zicsr", "zifencei"]} ==
               Hardware.parse_riscv64_arch_string("rv64g_zicsr_zifencei")

      assert {:ok, ["i", "zk"]} == Hardware.parse_riscv64_arch_string("rv64i_zk1")
      assert {:ok, ["i", "zk"]} == Hardware.parse_riscv64_arch_string("rv64i_zk1p0")
      assert {:ok, ["i", "xa"]} == Hardware.parse_riscv64_arch_string("rv64i_xa2")
      assert {:ok, ["i", "xa"]} == Hardware.parse_riscv64_arch_string("rv64i_xa2p0")

      assert Hardware.extract_riscv64_arch_string_requirements_checked("rv64i_zk1") ==
               Hardware.extract_riscv64_arch_string_requirements_checked("rv64i_zk1p0")

      assert {:ok, ["i", "xedge2p3pack"]} ==
               Hardware.parse_riscv64_arch_string("rv64i_xedge2p3pack")

      assert {:ok, ["i", "xedge2p3pack"]} ==
               Hardware.parse_riscv64_arch_string("rv64i2p1_xedge2p3pack1p0")

      assert {:ok, {[], ["xedge2p3pack"]}} ==
               Hardware.extract_riscv64_arch_string_requirements_checked(
                 "rv64i2p1_xedge2p3pack1p0"
               )

      # General parser stays Clang-compatible for out-of-order single-letter runs, digit-leading
      # vendor identifiers (x1foo), ratified historical 2.0/1.9 base/extension versions, and rv64e+d.
      assert {:ok, ["i", "m", "a", "v", "c"]} == Hardware.parse_riscv64_arch_string("rv64i_mavc")
      assert {:ok, ["i", "m", "a", "v", "c"]} == Hardware.parse_riscv64_arch_string("rv64imavc")
      assert {:ok, ["i", "x1foo"]} == Hardware.parse_riscv64_arch_string("rv64i_x1foo")
      assert {:ok, ["i", "x1foo"]} == Hardware.parse_riscv64_arch_string("rv64i_x1foo2")
      assert {:ok, ["i", "x1foo"]} == Hardware.parse_riscv64_arch_string("rv64i2p1_x1foo1p0")

      assert {:ok, ["i", "xandesperf"]} ==
               Hardware.parse_riscv64_arch_string("rv64i2p1_xandesperf5p0")

      assert {:ok, ["e", "d"]} == Hardware.parse_riscv64_arch_string("rv64e2p0_d2p2")
      assert {:ok, ["e", "m", "c"]} == Hardware.parse_riscv64_arch_string("rv64e1p9_m2p0_c2p0")

      assert {:ok, ["i", "c", "f", "zcmp"]} ==
               Hardware.parse_riscv64_arch_string("rv64i2p1_c2p0_f2p2_zcmp1p0")

      assert {:ok, ["i", "zve32x", "zfinx"]} ==
               Hardware.parse_riscv64_arch_string("rv64i2p1_zve32x1p0_zfinx1p0")

      assert {:ok, {[:rva, :rvc, :rvd, :rvf, :rvm], ["zcd"]}} ==
               Hardware.extract_riscv64_arch_string_requirements_checked(
                 "rv64i2p0_m2p0_a2p0_f2p0_d2p0_c2p0"
               )

      # Non-ratified major/draft versions on known standard extensions MUST NOT collapse into
      # ratified capabilities or benign tokens; preserve explicit fail-closed versioned constraints.
      assert {:ok, ["i", "zba2p0"]} == Hardware.parse_riscv64_arch_string("rv64i2p1_zba2p0")

      assert {:ok, {[], ["zba2p0"]}} ==
               Hardware.extract_riscv64_arch_string_requirements_checked("rv64i2p1_zba2p0")

      assert {:ok, {[], ["zba0p93"]}} ==
               Hardware.extract_riscv64_arch_string_requirements_checked("rv64i2p1_zba0p93")

      assert {:ok, {[], ["zk2p0"]}} ==
               Hardware.extract_riscv64_arch_string_requirements_checked("rv64i2p1_zk2p0")

      assert {:ok, {[], ["zk2p0"]}} ==
               Hardware.extract_riscv64_arch_string_requirements_checked("rv64i_zk2")

      assert {:ok, {[], ["m1p0"]}} ==
               Hardware.extract_riscv64_arch_string_requirements_checked("rv64i2p1_m1p0")

      assert {:ok, {[], ["zicsr1p0"]}} ==
               Hardware.extract_riscv64_arch_string_requirements_checked("rv64i2p1_zicsr1p0")

      assert {:ok, {[], ["v1p1"]}} ==
               Hardware.extract_riscv64_arch_string_requirements_checked("rv64i2p1_v1p1")

      # Draft, experimental, unknown, and non-ratified supervisor extension versions (including
      # experimental/unknown s* at version 1p0) MUST remain fail-closed constraints, while only
      # explicitly ratified 1.0 supervisor extensions remain benign.
      for {arch, expected_constraint} <- [
            {"rv64i2p1_svukte0p3", "svukte0p3"},
            {"rv64i2p1_smpmpmt0p6", "smpmpmt0p6"},
            {"rv64i2p1_svukte1p0", "svukte1p0"},
            {"rv64i2p1_smpmpmt1p0", "smpmpmt1p0"},
            {"rv64i2p1_svfake1p0", "svfake1p0"},
            {"rv64i_svfake", "svfake"},
            {"rv64i2p1_svpbmt9p9", "svpbmt9p9"},
            {"rv64i2p1_smaia2p0", "smaia2p0"},
            {"rv64i2p1_sscofpmf0p9", "sscofpmf0p9"},
            {"rv64i2p1_supm2p0", "supm2p0"}
          ] do
        assert {:ok, {[], [expected_constraint]}} ==
                 Hardware.extract_riscv64_arch_string_requirements_checked(arch),
               "expected draft/unknown/non-ratified supervisor extension #{arch} to stay fail-closed"
      end

      for ratified_sup <- [
            "rv64i2p1_svpbmt1p0",
            "rv64i2p1_smaia1p0",
            "rv64i2p1_supm1p0",
            "rv64i2p1_sscofpmf1p0",
            "rv64i2p1_smcntrpmf1p0",
            "rv64i2p1_shgatpa1p0",
            "rv64i2p1_svvptc1p0"
          ] do
        assert {:ok, {[], []}} ==
                 Hardware.extract_riscv64_arch_string_requirements_checked(ratified_sup),
               "expected ratified supervisor extension #{ratified_sup} to remain benign"
      end

      # Positive compatibility controls matching Clang 23.1.6 (including vector-implying
      # experimental and vendor extensions paired with zvl*b).
      for ok_compat <- [
            "rv64i2p1_zve32x1p0_zvl128b1p0",
            "rv64i2p1_v1p0_zvl128b1p0",
            "rv64i2p1_zvbc32e0p7_zvl128b1p0",
            "rv64i2p1_zvkgs0p7_zvl128b1p0",
            "rv64i2p1_zvl128b1p0_xandesvdot5p0",
            "rv64i2p1_zvl128b1p0_xsfvcp1p0",
            "rv64i2p1_f2p2_zvfbfa0p1",
            "rv64i2p1_zfinx1p0_xsfmm128t0p6",
            "rv64i2p1_zfinx1p0_xandesvdot5p0",
            "rv64i2p1_d2p2_xqccmp0p3",
            "rv64i2p1_zcmt1p0_xqccmp0p3",
            "rv64i2p1_f2p2_c2p0_xqccmp0p3"
          ] do
        assert {:ok, _} = Hardware.parse_riscv64_arch_string(ok_compat)
        assert {:ok, _} = Hardware.parse_riscv64_elf_arch_string(ok_compat)
      end

      # Malformed, invalid-base-version, versioned-g, duplicate, RV32-only, and mutually
      # incompatible RISC-V arch strings MUST return {:error, _}.
      for bad_arch <- [
            "",
            "rv64",
            "rv64_",
            "rv64123",
            "rv64m2p0",
            "rv64i9p0",
            "rv64i1p0",
            "rv64i2p2",
            "rv64e9p0",
            "rv64e2p1",
            "rv64g2p0",
            "rv64g2",
            "rv64g2p",
            "rv64g_m",
            "rv64gm",
            "rv64i2p1_",
            "rv64i2p1__",
            "rv64i2p1_2p0",
            "rv64i2p",
            "rv64i2p1p0",
            "rv64i2p1_v1p",
            "rv64i2p1_z",
            "rv64i2p1_z1p0",
            "rv64i_z1foo",
            "rv64i2p1_z1foo1p0",
            "rv64i_s1foo",
            "rv64i2p1_s1foo1p0",
            "rv64i_x1",
            "rv64i_x1p0",
            "rv64i2p1_x1p0",
            "rv64i2p1_zba1p",
            "rv64i2p1_zba1p2p3",
            "rv64i_xedge2p3pack1p",
            "rv64i_xedge2p3pack1p2p3",
            "rv64i2p1_foo",
            "rv64i2p1_m2p0_m2p0",
            "rv64i2p1_zba1p0_zba1p0",
            "rv64i2p1_zba1p0_zba2p0",
            "rv64i2p1_v1p0_v0p7",
            "rv64i_v1_v0p7",
            "rv64im_m",
            "rv64imm",
            "rv64i_zk1_zk1p0",
            "rv64i_zk1_zk2",
            "rv64i2p1_zcf1p0",
            "rv64i_zcf",
            "rv64i2p1_zilsd1p0",
            "rv64i2p1_zclsd1p0",
            "rv64i2p1_f2p2_zicsr2p0_zfinx1p0",
            "rv64i2p1_d2p2_zdinx1p0",
            "rv64i2p1_q2p2_zfinx1p0",
            "rv64i2p1_zfh1p0_zfinx1p0",
            "rv64i2p1_zfhmin1p0_zhinx1p0",
            "rv64i2p1_zfbfmin1p0_zhinxmin1p0",
            "rv64i2p1_zcd1p0_zfinx1p0",
            "rv64i2p1_zcd1p0_zcmp1p0",
            "rv64i2p1_zcd1p0_zcmt1p0",
            "rv64i2p1_c2p0_d2p2_zcmp1p0",
            "rv64i2p1_c2p0_d2p2_zcmt1p0",
            "rv64i2p1_c2p0_d2p2_zce1p0",
            "rv64g_zfinx",
            "rv64gc_zcmp",
            "rv64gc_zcmt",
            "rv64i2p1_zvl128b1p0",
            "rv64i2p1_zvl256b1p0",
            "rv64i2p1_zvefoo1p0_zvl128b1p0",
            "rv64i2p1_zfinx1p0_zvfbfa0p1",
            "rv64i2p1_zdinx1p0_zvfbfa0p1",
            "rv64i2p1_zhinx1p0_zvfbfa0p1",
            "rv64i2p1_zhinxmin1p0_zvfbfa0p1",
            "rv64i2p1_zcd1p0_xqccmp0p3",
            "rv64i2p1_d2p2_c2p0_xqccmp0p3",
            "rv64i2p1_zcmp1p0_xqccmp0p3",
            "rv64i2p1_zce1p0_xqccmp0p3",
            "rv64i2p1_zfinx1p0_xsfvfexp16e0p5",
            "rv64i2p1_zfinx1p0_xsmtvdot1p0",
            "rv64i2p1_zfinx1p0_xandesvbfhcvt5p0",
            "rv64i2p1_zfinx1p0_xtheadvdot1p0",
            "rv64i2p1_zfinx1p0_xsfmm32a0p6",
            "rv64i2p1_zfinx1p0_zvvfmm0p1",
            "rv64i2p1_zfinx1p0_xaifet1p0",
            "rv64i2p1_c2p0_zcmp1p0_xsfvfexpa64e0p2",
            "rv64i2p1_zcd1p0_xqccmt0p1",
            "rv64i2p1_d2p2_c2p0_xqccmt0p1",
            "rv64i2p1_zcmt1p0_xqccmt0p1",
            "rv64i2p1_zce1p0_xqccmt0p1",
            "rv64i2p1_xqci0p13",
            "rv64i2p1_xqcia0p7",
            "rv64i2p1_xqcicm0p2",
            "rv64i2p1_xqcili0p2",
            "rv64i2p1_xqcisync0p3",
            "rv64i2p1_xqccmi0p1",
            "rv64i2p1_xsfvfbfexp16e0p5",
            "rv64i2p1_zfinx1p0_xsfvfbfexp16e0p5",
            "rv64i2p1_y0p98_zca1p0_zcmp1p0",
            "rv64i2p1_y0p98_zicsr2p0_zca1p0_zcmt1p0",
            "rv64i2p1_f2p2_d2p2_y0p98_zicsr2p0_zca1p0_zcd1p0",
            "rv64i2p1_y0p98_zca1p0_zce1p0",
            "rv64i2p1_y0p98_zca1p0_xqccmp0p3",
            "rv64i2p1_y0p98_zca1p0_xqccmt0p1",
            "rv64iy_zce",
            "rv64i2p1_xwchc2p2",
            "rv32i2p1",
            " rv64i2p1"
          ] do
        assert {:error, _} = Hardware.extract_riscv64_arch_string_requirements_checked(bad_arch),
               "expected #{inspect(bad_arch)} to be rejected"
      end

      # Normalized ELF Tag_RISCV_arch parser enforces lowercase rv64i/rv64e base, explicit
      # <maj>p<min> versions, canonical psABI ordering, compatibility checks, and zero duplicates.
      assert {:ok, ["i"]} == Hardware.parse_riscv64_elf_arch_string("rv64i2p1")
      assert {:ok, ["i"]} == Hardware.parse_riscv64_elf_arch_string("rv64i2p0")
      assert {:ok, ["e", "d"]} == Hardware.parse_riscv64_elf_arch_string("rv64e2p0_d2p2")

      assert {:ok, ["e", "m", "c"]} ==
               Hardware.parse_riscv64_elf_arch_string("rv64e2p0_m2p0_c2p0")

      assert {:ok, ["e", "m", "c"]} ==
               Hardware.parse_riscv64_elf_arch_string("rv64e1p9_m2p0_c2p0")

      assert {:ok, ["i", "xedge2p3pack"]} ==
               Hardware.parse_riscv64_elf_arch_string("rv64i2p1_xedge2p3pack1p0")

      assert {:ok, ["i", "x1foo"]} ==
               Hardware.parse_riscv64_elf_arch_string("rv64i2p1_x1foo1p0")

      assert {:ok, ["i", "v"]} == Hardware.parse_riscv64_elf_arch_string("rv64i2p1_v1p0")
      assert {:ok, ["i", "v0p7"]} == Hardware.parse_riscv64_elf_arch_string("rv64i2p1_v0p7")
      assert {:ok, ["i", "v2p0"]} == Hardware.parse_riscv64_elf_arch_string("rv64i2p1_v2p0")
      assert {:ok, ["i", "zba2p0"]} == Hardware.parse_riscv64_elf_arch_string("rv64i2p1_zba2p0")
      assert {:ok, ["i", "zba0p93"]} == Hardware.parse_riscv64_elf_arch_string("rv64i2p1_zba0p93")
      assert {:ok, ["i", "zk2p0"]} == Hardware.parse_riscv64_elf_arch_string("rv64i2p1_zk2p0")

      assert {:ok,
              [
                "i",
                "m",
                "a",
                "f",
                "d",
                "q",
                "c",
                "b",
                "v",
                "h",
                "zicsr",
                "zmmul",
                "zaamo",
                "zfa",
                "zca",
                "zba",
                "zk",
                "ztso",
                "zvbb",
                "zvl128b",
                "zvl32b",
                "smaia",
                "svpbmt",
                "x1foo",
                "xa"
              ]} ==
               Hardware.parse_riscv64_elf_arch_string(
                 "rv64i2p1_m2p0_a2p1_f2p2_d2p2_q2p2_c2p0_b1p0_v1p0_h1p0_zicsr2p0_zmmul1p0_zaamo1p0_zfa1p0_zca1p0_zba1p0_zk1p0_ztso1p0_zvbb1p0_zvl128b1p0_zvl32b1p0_smaia1p0_svpbmt1p0_x1foo1p0_xa1p0"
               )

      for bad_elf_arch <- [
            "RV64I2P1",
            "rv64i2p1_M2p0",
            "rv64i9p0",
            "rv64e9p0",
            "rv64g",
            "rv64g2p0",
            "rv64i",
            "rv64i2",
            "rv64imafdc",
            "rv64i2p1m2p0",
            "rv64i_mafd",
            "rv64imaczicsr_zifencei",
            "rv64i2p1_m",
            "rv64i2p1_m2",
            "rv64i2p1_v1",
            "rv64i2p1_zba",
            "rv64i2p1_zba1",
            "rv64i2p1_zk1",
            "rv64i2p1_xedge2p3pack",
            "rv64i2p1_x1foo",
            "rv64i2p1_x1p0",
            "rv64i2p1_z1foo1p0",
            "rv64i2p1_zba1p2p3",
            "rv64i2p1_zba1p",
            "rv64i2p1_m2p0_m2p0",
            "rv64i2p1_zba1p0_zba1p0",
            "rv64i2p1_v1p0_v0p7",
            "rv64i2p1_v1p0_c2p0",
            "rv64i2p1_xa1p0_zbb1p0",
            "rv64i2p1_zba1p0_zicsr2p0",
            "rv64i2p1_zbb1p0_zba1p0",
            "rv64i2p1_svpbmt1p0_smaia1p0",
            "rv64i2p1_xb1p0_xa1p0",
            "rv64i2p1_zvl32b1p0_zvl128b1p0",
            "rv64i2p1_zhinx1p0_zvbb1p0",
            "rv64i2p1_x2bar1p0_x1foo1p0"
          ] do
        assert {:error, _} = Hardware.parse_riscv64_elf_arch_string(bad_elf_arch),
               "expected non-normalized or invalid ELF arch #{inspect(bad_elf_arch)} to be rejected"
      end

      # Canonical-order ELF Tag_RISCV_arch compatibility checks MUST reach compatibility validation
      # directly (not canonical ordering errors).
      for incompat_elf_arch <- [
            "rv64i2p1_f2p2_zicsr2p0_zfinx1p0",
            "rv64i2p1_d2p2_zdinx1p0",
            "rv64i2p1_zfh1p0_zfinx1p0",
            "rv64i2p1_zfhmin1p0_zhinx1p0",
            "rv64i2p1_zfbfmin1p0_zhinxmin1p0",
            "rv64i2p1_zfinx1p0_zcd1p0",
            "rv64i2p1_zcd1p0_zcmp1p0",
            "rv64i2p1_zcd1p0_zcmt1p0",
            "rv64i2p1_d2p2_c2p0_zcmp1p0",
            "rv64i2p1_d2p2_c2p0_zcmt1p0",
            "rv64i2p1_d2p2_c2p0_zce1p0",
            "rv64i2p1_zvl128b1p0",
            "rv64i2p1_zvl256b1p0",
            "rv64i2p1_zvefoo1p0_zvl128b1p0",
            "rv64i2p1_zfinx1p0_zvfbfa0p1",
            "rv64i2p1_zdinx1p0_zvfbfa0p1",
            "rv64i2p1_zvfbfa0p1_zhinx1p0",
            "rv64i2p1_zvfbfa0p1_zhinxmin1p0",
            "rv64i2p1_zcd1p0_xqccmp0p3",
            "rv64i2p1_d2p2_c2p0_xqccmp0p3",
            "rv64i2p1_zcmp1p0_xqccmp0p3",
            "rv64i2p1_zce1p0_xqccmp0p3",
            "rv64i2p1_zfinx1p0_xsfvfexp16e0p5",
            "rv64i2p1_zfinx1p0_xsmtvdot1p0",
            "rv64i2p1_zfinx1p0_xandesvbfhcvt5p0",
            "rv64i2p1_zfinx1p0_xtheadvdot1p0",
            "rv64i2p1_zfinx1p0_xsfmm32a0p6",
            "rv64i2p1_zfinx1p0_zvvfmm0p1",
            "rv64i2p1_zfinx1p0_xaifet1p0",
            "rv64i2p1_c2p0_zcmp1p0_xsfvfexpa64e0p2",
            "rv64i2p1_zcd1p0_xqccmt0p1",
            "rv64i2p1_d2p2_c2p0_xqccmt0p1",
            "rv64i2p1_zcmt1p0_xqccmt0p1",
            "rv64i2p1_zce1p0_xqccmt0p1",
            "rv64i2p1_xsfvfbfexp16e0p5",
            "rv64i2p1_zfinx1p0_xsfvfbfexp16e0p5",
            "rv64i2p1_y0p98_zca1p0_zcmp1p0",
            "rv64i2p1_y0p98_zicsr2p0_zca1p0_zcmt1p0",
            "rv64i2p1_f2p2_d2p2_y0p98_zicsr2p0_zca1p0_zcd1p0",
            "rv64i2p1_y0p98_zca1p0_zce1p0",
            "rv64i2p1_y0p98_zca1p0_xqccmp0p3",
            "rv64i2p1_y0p98_zca1p0_xqccmt0p1"
          ] do
        assert {:error, err} = Hardware.parse_riscv64_elf_arch_string(incompat_elf_arch),
               "expected incompatible ELF arch #{inspect(incompat_elf_arch)} to be rejected"

        assert err =~ "incompatible RISC-V extensions",
               "expected #{inspect(incompat_elf_arch)} to fail compatibility check (got #{inspect(err)})"
      end

      for valid_sf_bfexp <- [
            "rv64i2p1_zvfbfmin1p0_xsfvfbfexp16e0p5",
            "rv64i2p1_zvfbfa0p1_xsfvfbfexp16e0p5",
            "rv64i2p1_zvabd0p9_zvl128b1p0"
          ] do
        assert {:ok, _} = Hardware.parse_riscv64_elf_arch_string(valid_sf_bfexp),
               "expected valid ELF arch #{inspect(valid_sf_bfexp)} to be accepted"
      end

      for rv32_only_elf_arch <- [
            "rv64i2p1_zcf1p0",
            "rv64i2p1_zilsd1p0",
            "rv64i2p1_zclsd1p0",
            "rv64i2p1_xwchc2p2",
            "rv64i2p1_xqci0p13",
            "rv64i2p1_xqcia0p7",
            "rv64i2p1_xqcicm0p2",
            "rv64i2p1_xqcili0p2",
            "rv64i2p1_xqcisync0p3",
            "rv64i2p1_xqccmi0p1"
          ] do
        assert {:error, err} = Hardware.parse_riscv64_elf_arch_string(rv32_only_elf_arch),
               "expected RV32-only ELF arch #{inspect(rv32_only_elf_arch)} to be rejected"

        assert err =~ "only supported on rv32",
               "expected #{inspect(rv32_only_elf_arch)} to fail RV32-only check (got #{inspect(err)})"
      end

      # Standard scalar cryptography Zk (zk = zkn + zkr + zkt) forward closure, disable closure,
      # reverse bundle synthesis, and symmetric host/requirement satisfaction.
      plus_zk = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +m,+a,+f,+d,+c,+zk
      """

      zk_only_constraints = [
        "zbkb",
        "zbkc",
        "zbkx",
        "zk",
        "zkn",
        "zknd",
        "zkne",
        "zknh",
        "zkr"
      ]

      zk_constraints = Hardware.extract_required_cpu_constraints(plus_zk)

      assert zk_constraints == [
               "zbkb",
               "zbkc",
               "zbkx",
               "zcd",
               "zk",
               "zkn",
               "zknd",
               "zkne",
               "zknh",
               "zkr"
             ]

      plus_zkn_zkr_zkt = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +m,+a,+f,+d,+c,+zkn,+zkr,+zkt
      """

      assert Hardware.extract_required_cpu_constraints(plus_zkn_zkr_zkt) == zk_constraints

      plus_zk_leaves = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +m,+a,+f,+d,+c,+zbkb,+zbkc,+zbkx,+zknd,+zkne,+zknh,+zkr,+zkt
      """

      assert Hardware.extract_required_cpu_constraints(plus_zk_leaves) == zk_constraints

      plus_zk_leaves_no_zkt = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +m,+a,+f,+d,+c,+zbkb,+zbkc,+zbkx,+zknd,+zkne,+zknh,+zkr
      """

      assert Hardware.extract_required_cpu_constraints(plus_zk_leaves_no_zkt) == [
               "zbkb",
               "zbkc",
               "zbkx",
               "zcd",
               "zkn",
               "zknd",
               "zkne",
               "zknh",
               "zkr"
             ]

      zk_neg_zkr = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +m,+a,+f,+d,+c,+zk,-zkr
      """

      zk_neg_zkr_constraints = Hardware.extract_required_cpu_constraints(zk_neg_zkr)

      assert zk_neg_zkr_constraints == [
               "zbkb",
               "zbkc",
               "zbkx",
               "zcd",
               "zkn",
               "zknd",
               "zkne",
               "zknh"
             ]

      zk_neg_zkt = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +m,+a,+f,+d,+c,+zk,-zkt
      """

      assert Hardware.extract_required_cpu_constraints(zk_neg_zkt) == [
               "zbkb",
               "zbkc",
               "zbkx",
               "zcd",
               "zkn",
               "zknd",
               "zkne",
               "zknh",
               "zkr"
             ]

      zk_neg_zkn = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +m,+a,+f,+d,+c,+zk,-zkn
      """

      assert Hardware.extract_required_cpu_constraints(zk_neg_zkn) == zk_constraints

      zk_neg_zbkb = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +m,+a,+f,+d,+c,+zk,-zbkb
      """

      assert Hardware.extract_required_cpu_constraints(zk_neg_zbkb) == [
               "zbkc",
               "zbkx",
               "zcd",
               "zknd",
               "zkne",
               "zknh",
               "zkr"
             ]

      # zbc -> zbkc, q -> d, zacas -> zaamo, and zcb -> zca enable/disable/host implications.
      plus_zbc = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +m,+a,+f,+d,+c,+zbc
      """

      assert Hardware.extract_required_cpu_constraints(plus_zbc) == ["zbc", "zbkc", "zcd"]

      zbc_neg_zbkc = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +m,+a,+f,+d,+c,+zbc,-zbkc
      """

      assert Hardware.extract_required_cpu_constraints(zbc_neg_zbkc) == ["zcd"]

      plus_q = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +64bit,+i,+q
      """

      assert Hardware.extract_required_cpu_features(plus_q) == [:rvd, :rvf]
      assert Hardware.extract_required_cpu_constraints(plus_q) == ["q"]

      q_neg_d = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +64bit,+i,+q,-d
      """

      assert Hardware.extract_required_cpu_features(q_neg_d) == [:rvf]
      assert Hardware.extract_required_cpu_constraints(q_neg_d) == []

      plus_zacas = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +64bit,+i,+zacas
      """

      assert Hardware.extract_required_cpu_features(plus_zacas) == []
      assert Hardware.extract_required_cpu_constraints(plus_zacas) == ["zaamo", "zacas"]

      zacas_neg_zaamo = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +64bit,+i,+zacas,-zaamo
      """

      assert Hardware.extract_required_cpu_features(zacas_neg_zaamo) == []
      assert Hardware.extract_required_cpu_constraints(zacas_neg_zaamo) == []

      plus_zcb = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +64bit,+i,+zcb
      """

      assert Hardware.extract_required_cpu_features(plus_zcb) == [:rvc]
      assert Hardware.extract_required_cpu_constraints(plus_zcb) == ["zcb"]

      plus_d_zcb = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +64bit,+i,+d,+zcb
      """

      assert Hardware.extract_required_cpu_features(plus_d_zcb) == [:rvd, :rvf]
      assert Hardware.extract_required_cpu_constraints(plus_d_zcb) == ["zca", "zcb"]

      zcb_neg_zca = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +64bit,+i,+zcb,-zca
      """

      assert Hardware.extract_required_cpu_features(zcb_neg_zca) == []
      assert Hardware.extract_required_cpu_constraints(zcb_neg_zca) == []

      host_with_zk = %{
        host: %{os: :linux, arch: :riscv64},
        probe: %{method: :nif},
        isa: %{features: [:rva, :rvc, :rvd, :rvf, :rvm], raw_extensions: ["zk"]}
      }

      assert :ok ==
               Hardware.check_cpu_constraints_against_topology(
                 ["zkn", "zkr", "zkt"],
                 host_with_zk
               )

      assert :ok == Hardware.check_cpu_constraints_against_topology(zk_constraints, host_with_zk)

      host_with_zkn_zkr_zkt = %{
        host: %{os: :linux, arch: :riscv64},
        probe: %{method: :nif},
        isa: %{features: [:rva, :rvc, :rvd, :rvf, :rvm], raw_extensions: ["zkn", "zkr", "zkt"]}
      }

      assert :ok ==
               Hardware.check_cpu_constraints_against_topology(["zk"], host_with_zkn_zkr_zkt)

      assert :ok ==
               Hardware.check_cpu_constraints_against_topology(
                 zk_constraints,
                 host_with_zkn_zkr_zkt
               )

      host_with_zk_leaves = %{
        host: %{os: :linux, arch: :riscv64},
        probe: %{method: :nif},
        isa: %{
          features: [:rva, :rvc, :rvd, :rvf, :rvm],
          raw_extensions: ["zbkb", "zbkc", "zbkx", "zknd", "zkne", "zknh", "zkr", "zkt"]
        }
      }

      assert :ok ==
               Hardware.check_cpu_constraints_against_topology(["zk", "zkn"], host_with_zk_leaves)

      assert :ok ==
               Hardware.check_cpu_constraints_against_topology(
                 zk_constraints,
                 host_with_zk_leaves
               )

      # Host reporting zbc (without explicit zbkc) + other Zk leaves satisfies Zk and spacemit-x60.
      host_with_zbc_zk_leaves = %{
        host: %{os: :linux, arch: :riscv64},
        probe: %{method: :nif},
        isa: %{
          features: [:rva, :rvc, :rvd, :rvf, :rvm],
          raw_extensions: ["zbkb", "zbc", "zbkx", "zknd", "zkne", "zknh", "zkr", "zkt"]
        }
      }

      assert :ok ==
               Hardware.check_cpu_constraints_against_topology(
                 ["zbkc"],
                 %{
                   host: %{os: :linux, arch: :riscv64},
                   probe: %{method: :nif},
                   isa: %{features: [:rva, :rvc, :rvd, :rvf, :rvm], raw_extensions: ["zbc"]}
                 }
               )

      assert :ok ==
               Hardware.check_cpu_constraints_against_topology(
                 zk_constraints,
                 host_with_zbc_zk_leaves
               )

      {x60_req_f, x60_req_c} = Hardware.riscv64_cpu_profile_requirements("spacemit-x60")

      x60_without_zbkc = %{
        host: %{os: :linux, arch: :riscv64, brand: "SpacemiT X60"},
        isa: %{features: x60_req_f, raw_extensions: List.delete(x60_req_c, "zbkc")}
      }

      assert Hardware.riscv64_target_cpu_from_topology(x60_without_zbkc) == "spacemit-x60"

      x60_without_zbc_and_zbkc =
        put_in(
          x60_without_zbkc,
          [:isa, :raw_extensions],
          x60_req_c -- ["zbc", "zbkc"]
        )

      assert Hardware.riscv64_target_cpu_from_topology(x60_without_zbc_and_zbkc) ==
               "generic-rv64"

      host_missing_zkr = put_in(host_with_zkn_zkr_zkt, [:isa, :raw_extensions], ["zkn", "zkt"])

      assert {:error, ["zk"]} ==
               Hardware.check_cpu_constraints_against_topology(["zk"], host_missing_zkr)

      assert {:error, ["zk", "zkr"]} ==
               Hardware.check_cpu_constraints_against_topology(zk_constraints, host_missing_zkr)

      assert :ok ==
               Hardware.check_cpu_constraints_against_topology(
                 zk_neg_zkr_constraints,
                 host_missing_zkr
               )

      host_missing_zkt = put_in(host_with_zkn_zkr_zkt, [:isa, :raw_extensions], ["zkn", "zkr"])

      assert {:error, ["zk"]} ==
               Hardware.check_cpu_constraints_against_topology(["zk"], host_missing_zkt)

      # Overlong zvl<digits>b (>6 digits) stays bounded as an explicit constraint without crash.
      {_, huge_vlen_c} =
        Hardware.extract_riscv64_arch_string_requirements("rv64i2p1_v1p0_zvl1234567b")

      assert "zvl1234567b" in huge_vlen_c

      # Comma-whitespace --target-features lists across riscv64, x86_64, and aarch64 MUST preserve
      # every feature token (space or tab after comma) without truncating after the first token.
      assert Hardware.extract_required_cpu_constraints(
               "--target-triple riscv64-unknown-linux-gnu\n--target-features +i, +zk"
             ) == zk_only_constraints

      assert Hardware.extract_required_cpu_features(
               "--target-triple riscv64-unknown-linux-gnu\n--target-features +i,\t+v"
             ) == [:rvd, :rvf, :v1_0]

      expected_avx2_closure = [:avx, :avx2, :sse, :sse2, :sse3, :sse4_1, :sse4_2, :ssse3]

      assert Hardware.extract_required_cpu_features(
               "--target-triple x86_64-unknown-linux-gnu\n--target-features +sse2, +avx2"
             ) == expected_avx2_closure

      assert Hardware.extract_required_cpu_features(
               "--target-triple aarch64-unknown-linux-gnu\n--target-features +neon, +aes"
             ) == [:aes, :neon]

      # Spaced '=' attached to flag (--target-features= +avx2) parses cleanly alongside --flag = val.
      assert Hardware.extract_required_cpu_features(
               "--target-triple x86_64-unknown-linux-gnu\n--target-features= +avx2"
             ) == expected_avx2_closure

      assert Hardware.extract_required_cpu_features(
               "--target-triple x86_64-unknown-linux-gnu\n--target-features= +sse2, +avx2"
             ) == expected_avx2_closure

      assert Hardware.extract_required_cpu_constraints(
               "--target-triple= riscv64-unknown-linux-gnu --target-features= +zk"
             ) == zk_only_constraints

      assert Hardware.extract_required_cpu_constraints(
               ~s(--target-triple riscv64-unknown-linux-gnu --target-features= "+zk")
             ) == zk_only_constraints

      assert {:ok, ["+avx2"]} ==
               Hardware.extract_effective_target_flag_values_strict(
                 "--target-triple x86_64-unknown-linux-gnu --target-features= +avx2",
                 "--target-features"
               )

      assert {:ok, ["+sse2,+avx2"]} ==
               Hardware.extract_effective_target_flag_values_strict(
                 "--target-triple x86_64-unknown-linux-gnu --target-features= +sse2, +avx2",
                 "--target-features"
               )

      # Quoted --target-features and --target-triple values strip matching quotes cleanly.
      for quoted_eff <- [
            ~s(--target-triple riscv64-unknown-linux-gnu --target-features "+zk"),
            ~s(--target-triple riscv64-unknown-linux-gnu --target-features='+zk'),
            ~s(--target-triple "riscv64-unknown-linux-gnu" --target-features +i, +zk),
            ~s(--target-triple='riscv64-unknown-linux-gnu' --target-features="+i, +zk")
          ] do
        assert Hardware.extract_required_cpu_constraints(quoted_eff) == zk_only_constraints
      end

      # Single-hyphen quoted values like "-v" remain valid, while quoted "--..." flags fail closed.
      assert {:ok, ["-v"]} ==
               Hardware.extract_effective_target_flag_values_strict(
                 ~s(--target-triple riscv64-unknown-linux-gnu --target-features "-v"),
                 "--target-features"
               )

      assert {:error, quoted_flag_err} =
               Hardware.extract_effective_target_flag_values_strict(
                 ~s(--target-triple riscv64-unknown-linux-gnu '--target-features=+v'),
                 "--target-features"
               )

      assert quoted_flag_err =~ "malformed quoted flag token"

      # Standard LLVM implication/disable edges: zabha->zaamo, zcmp->zca, zcmt->zca+zicsr,
      # zce->zca+zcb+zcmp+zcmt (and zce bundle synthesis from zcb+zcmp+zcmt), plus LLVM
      # experimental- prefix normalization (+experimental-zvfbfa, +experimental-zvbc32e).
      for {feats, exp_f, exp_c} <- [
            {"+zabha", [], ["zaamo", "zabha"]},
            {"+zabha,-zaamo", [], []},
            {"+zcmp", [:rvc], ["zcmp"]},
            {"+zcmp,-zca", [], []},
            {"+zcmt", [:rvc], ["zcmt"]},
            {"+zcmt,-zca", [], []},
            {"+zcmt,-zicsr", [:rvc], []},
            {"+zce", [:rvc], ["zcb", "zce", "zcmp", "zcmt"]},
            {"+zcb,+zcmp,+zcmt", [:rvc], ["zcb", "zce", "zcmp", "zcmt"]},
            {"+zce,-zca", [], []},
            {"+zce,-zcb", [:rvc], ["zcmp", "zcmt"]},
            {"+zce,-zcmp", [:rvc], ["zcb", "zcmt"]},
            {"+zce,-zcmt", [:rvc], ["zcb", "zcmp"]},
            {"+zce,-zicsr", [:rvc], ["zcb", "zcmp"]},
            {"+m,+a,+f,+d,+zce", [:rva, :rvd, :rvf, :rvm], ["zca", "zcb", "zce", "zcmp", "zcmt"]},
            {"+m,+f,+c,+zabha", [:rvc, :rvf, :rvm], ["zaamo", "zabha"]},
            {"+experimental-zvfbfa", [:rvf, :v1_0], ["zfbfmin", "zvfbfa", "zvl32b"]},
            {"+experimental-zvfbfa,-zfbfmin", [:rvf, :v1_0], ["zvl32b"]},
            {"+experimental-zvfbfa,-zve32f", [:rvf, :v1_0], ["zfbfmin", "zvl32b"]},
            {"+experimental-zvfbfa,-f", [:v1_0], ["zvl32b"]},
            {"+experimental-zvfbfa,-experimental-zvfbfa", [:rvf, :v1_0], ["zfbfmin", "zvl32b"]},
            {"+experimental-zvbc32e", [:v1_0], ["zvbc32e", "zvl32b"]},
            # Unrecognized -experimental-<ratified> disables are ignored by LLVM and MUST NOT
            # erase ratified or CPU-implied features, and bare -<experimental> disables MUST NOT
            # erase experimental-only extensions.
            {"+v,-experimental-zve32x", [:rvd, :rvf, :v1_0], ["zvl128b"]},
            {"+zba,-experimental-zba", [:zba], []},
            {"+zabha,-experimental-zaamo", [], ["zaamo", "zabha"]},
            {"+v,+zvl512b,-experimental-zvl512b", [:rvd, :rvf, :v1_0], ["zvl512b"]},
            {"+zk,-experimental-zbkb", [],
             ["zbkb", "zbkc", "zbkx", "zk", "zkn", "zknd", "zkne", "zknh", "zkr"]},
            {"+zvfh,-experimental-zvfh", [:rvf, :v1_0, :zfhmin], ["zvfh", "zvfhmin", "zvl32b"]},
            {"+experimental-zvfbfa,-zvfbfa", [:rvf, :v1_0], ["zfbfmin", "zvfbfa", "zvl32b"]},
            {"+experimental-zvbc32e,-zvbc32e", [:v1_0], ["zvbc32e", "zvl32b"]},
            {"+experimental-zvkgs,-zvkgs", [:v1_0], ["zvkg", "zvkgs", "zvl32b"]},
            {"+experimental-svukte,-svukte", [], ["svukte"]},
            {"+experimental-zba", [], ["experimental-zba"]},
            # Vendor vector extensions propagate full LLVM minimum VLEN and prerequisite closures.
            {"+xsfmm128t", [:v1_0], ["xsfmm128t", "xsfmmbase", "zvl512b"]},
            {"+xsfmm64t", [:v1_0], ["xsfmm64t", "xsfmmbase", "zvl256b"]},
            {"+xsfmm32t", [:v1_0], ["xsfmm32t", "xsfmmbase", "zvl128b"]},
            {"+xsfmm32a", [:rvf, :v1_0],
             ["xsfmm32a", "xsfmm32a16f", "xsfmm32a32f", "xsfmm32a8i", "xsfmmbase", "zvl32b"]},
            {"+xsfvqmaccqoq", [:v1_0], ["xsfvqmaccqoq", "zvl256b"]},
            {"+xsfvfexp16e", [:rvf, :v1_0, :zfhmin],
             ["xsfvfexp16e", "zvfh", "zvfhmin", "zvl32b"]},
            {"+xsfvfwmaccqqq", [:rvf, :v1_0], ["xsfvfwmaccqqq", "zvfbfmin", "zvl128b"]},
            {"+xsfvfexpa64e", [:rvd, :rvf, :v1_0], ["xsfvfexpa", "xsfvfexpa64e", "zvl64b"]},
            {"+xsfvqmaccqoq,-zvl256b", [:v1_0], ["zvl128b"]},
            {"+xsfmm128t,-zvl512b", [:v1_0], ["xsfmmbase", "zvl256b"]},
            {"+xsfvfexp16e,-zfhmin", [:rvf, :v1_0], ["zvfhmin", "zvl32b"]},
            # Mixed bare + experimental enables keep experimental disable lifetime partitioned,
            # and bare +<exp> / -<exp> for experimental-only extensions are ignored by LLVM.
            {"+experimental-zvfbfa,+zvfbfa,-zvfbfa", [:rvf, :v1_0],
             ["zfbfmin", "zvfbfa", "zvl32b"]},
            {"+zvfbfa,+experimental-zvfbfa,-zvfbfa", [:rvf, :v1_0],
             ["zfbfmin", "zvfbfa", "zvl32b"]},
            {"+experimental-zvfbfa,+zvfbfa,-experimental-zvfbfa", [:rvf, :v1_0],
             ["zfbfmin", "zvl32b"]},
            {"+experimental-zvfbfa,-experimental-zvfbfa,+zvfbfa", [:rvf, :v1_0],
             ["zfbfmin", "zvl32b"]},
            {"+zvfbfa,-zvfbfa", [], []},
            {"+zvfbfa", [], []},
            {"+experimental-zvkgs,+zvkgs,-zvkgs", [:v1_0], ["zvkg", "zvkgs", "zvl32b"]},
            # Ratified & LLVM 23 experimental zicfiss, zvabd/zvqdotq vector dependencies,
            # f/p/zfinx/zve32x->zicsr, zvl8192b chain, CHERI y C/Zcd semantics, and xsfmm32a.
            {"+zicfiss", [], ["zicfiss", "zimop"]},
            {"+zicfiss,-zicfiss", [], ["zimop"]},
            {"+zicfiss,-zimop", [], []},
            {"+zicfiss,-zicsr", [], ["zimop"]},
            {"+zicfiss,-experimental-zicfiss", [], ["zicfiss", "zimop"]},
            {"+experimental-zicfiss", [], ["zicfiss", "zimop"]},
            {"+experimental-zicfiss,-experimental-zicfiss", [], ["zimop"]},
            {"+experimental-zicfiss,-zimop", [], []},
            {"+experimental-zicfiss,-zicfiss", [], ["zicfiss", "zimop"]},
            {"+experimental-zicfiss,+zicfiss,-zicfiss", [], ["zicfiss", "zimop"]},
            {"+zicfiss,+experimental-zicfiss,-experimental-zicfiss", [], ["zicfiss", "zimop"]},
            {"+experimental-zicfiss,+zicfiss,-zicfiss,-experimental-zicfiss", [], ["zimop"]},
            {"+experimental-zicfiss,+zicfiss,-zimop", [], []},
            {"+experimental-zvabd", [:v1_0], ["zvabd", "zvl32b"]},
            {"+experimental-zvqdotq", [:v1_0], ["zvl32b", "zvqdotq"]},
            {"+experimental-zilx,-zilx", [], ["zilx"]},
            {"+f,-zicsr", [], []},
            {"+zfinx,-zicsr", [], []},
            {"+zvbb,-zicsr,+zve32x", [:v1_0], ["zvl32b"]},
            {"+experimental-p,-zicsr", [:zba, :zbb], ["zmmul"]},
            {"+v,+zvl8192b,-zvl4096b", [:rvd, :rvf, :v1_0], ["zvl2048b"]},
            {"+experimental-y,+d,+zca", [:rvc, :rvd, :rvf], ["y"]},
            {"+xsfmm32a16f,+xsfmm32a32f,+xsfmm32a8i", [:rvf, :v1_0],
             ["xsfmm32a", "xsfmm32a16f", "xsfmm32a32f", "xsfmm32a8i", "xsfmmbase", "zvl32b"]},
            # Padded disable tokens (space-separated and joined) are ignored by LLVM.
            {"+zba,-zba ,+i", [:zba], []},
            {"+zba,-zba\t,+i", [:zba], []},
            {"+zba, -zba,+i", [:zba], []}
          ] do
        eff = "--target-triple riscv64-unknown-linux-gnu\n--target-features #{feats}"

        assert Hardware.extract_required_cpu_features(eff) == exp_f,
               "features mismatch for #{feats}"

        assert Hardware.extract_required_cpu_constraints(eff) == exp_c,
               "constraints mismatch for #{feats}"
      end

      # Unrecognized -experimental-zve32x,-experimental-zvl256b on a full spacemit-x60 feature
      # expansion MUST retain :v1_0, xsmtvdot, zvfh, zvfhmin, and zvl256b.
      x60_exp_dis =
        "--target-triple riscv64-unknown-linux-gnu\n--target-features +64bit,+a,+b,+c,+d,+f,+i,+m,+v,+xsmtvdot,+zba,+zbb,+zbc,+zbkc,+zbs,+zca,+zcd,+zfh,+zfhmin,+zve32f,+zve32x,+zve64d,+zve64f,+zve64x,+zvfh,+zvfhmin,+zvl128b,+zvl256b,+zvl32b,+zvl64b,-experimental-zve32x,-experimental-zvl256b"

      assert :v1_0 in Hardware.extract_required_cpu_features(x60_exp_dis)
      x60_exp_c = Hardware.extract_required_cpu_constraints(x60_exp_dis)
      assert "xsmtvdot" in x60_exp_c
      assert "zvfh" in x60_exp_c
      assert "zvfhmin" in x60_exp_c
      assert "zvl256b" in x60_exp_c

      # A VLEN=128 host reporting matching vendor names MUST still reject vendor vector extensions
      # whose LLVM prerequisites require VLEN>=256 (xsfvqmaccqoq) or VLEN>=512 (xsfmm128t).
      host_vlen128_sf = %{
        host: %{os: :linux, arch: :riscv64},
        probe: %{method: :nif},
        isa: %{
          features: [:rva, :rvc, :rvd, :rvf, :rvm, :v1_0],
          vlen_bits: 128,
          raw_extensions: ["xsfmm128t", "xsfmmbase", "xsfvqmaccqoq"]
        }
      }

      assert {:error, ["zvl512b"]} ==
               Hardware.check_cpu_constraints_against_topology(
                 Hardware.extract_required_cpu_constraints(
                   "--target-triple riscv64-unknown-linux-gnu\n--target-features +xsfmm128t"
                 ),
                 host_vlen128_sf
               )

      assert {:error, ["zvl256b"]} ==
               Hardware.check_cpu_constraints_against_topology(
                 Hardware.extract_required_cpu_constraints(
                   "--target-triple riscv64-unknown-linux-gnu\n--target-features +xsfvqmaccqoq"
                 ),
                 host_vlen128_sf
               )

      # Vendor parent extensions in host raw_extensions satisfy their LLVM prerequisite sub-extensions,
      # while an explicitly smaller VLEN=64 host MUST reject zvl128b-requiring xsfvqmaccdod.
      host_vlen512_sf = %{
        host: %{os: :linux, arch: :riscv64},
        probe: %{method: :nif},
        isa: %{
          features: [:rva, :rvc, :rvd, :rvf, :rvm, :v1_0],
          vlen_bits: 512,
          raw_extensions: ["xsfmm128t"]
        }
      }

      assert :ok ==
               Hardware.check_cpu_constraints_against_topology(
                 Hardware.extract_required_cpu_constraints(
                   "--target-triple riscv64-unknown-linux-gnu\n--target-features +xsfmm128t"
                 ),
                 host_vlen512_sf
               )

      host_vlen128_sf_parents = %{
        host: %{os: :linux, arch: :riscv64},
        probe: %{method: :nif},
        isa: %{
          features: [:rva, :rvc, :rvd, :rvf, :rvm, :v1_0],
          vlen_bits: 128,
          raw_extensions: ["xsfvfexpa64e", "xsfmm32a", "xsfvfexp16e", "xsfvfwmaccqqq"]
        }
      }

      for ext <- ["+xsfvfexpa64e", "+xsfmm32a", "+xsfvfexp16e", "+xsfvfwmaccqqq"] do
        assert :ok ==
                 Hardware.check_cpu_constraints_against_topology(
                   Hardware.extract_required_cpu_constraints(
                     "--target-triple riscv64-unknown-linux-gnu\n--target-features #{ext}"
                   ),
                   host_vlen128_sf_parents
                 ),
               "expected host reporting #{ext} to satisfy its implied prerequisites"
      end

      # Joined padded disables at EOL preserve active features and fail strict parsing.
      for joined_padded <- [
            "--target-triple riscv64-unknown-linux-gnu\n--target-features=+zba,-zba ",
            "--target-triple riscv64-unknown-linux-gnu\n-target-features=+zba,-zba\t"
          ] do
        assert [:zba] == Hardware.extract_required_cpu_features(joined_padded)

        assert {:error, _} =
                 Hardware.extract_effective_target_flag_values_strict(
                   joined_padded,
                   "--target-features"
                 )
      end

      # Sub-256b minimum VLEN constraints (zvl128b/zvl64b/zvl32b) reject explicitly smaller
      # host vlen_bits or raw zvl*b, while still accepting vlen_bits: nil hosts with :v1_0,
      # and explicit host vlen_bits MUST NOT be overridden upward by contradictory raw zvl*b.
      assert Hardware.merge_riscv64_constraints(["zvl128b"], ["zvl64b"]) == ["zvl128b"]
      assert Hardware.merge_riscv64_constraints(["zvl128b"], ["zvl256b"]) == ["zvl256b"]

      host_vlen_nil_rvv = %{
        host: %{os: :linux, arch: :riscv64},
        probe: %{method: :nif},
        isa: %{features: [:rva, :rvc, :rvd, :rvf, :rvm, :v1_0], raw_extensions: []}
      }

      assert :ok ==
               Hardware.check_cpu_constraints_against_topology(
                 Hardware.extract_required_cpu_constraints(
                   "--target-triple riscv64-unknown-linux-gnu\n--target-features +m,+a,+f,+d,+c,+v"
                 ),
                 host_vlen_nil_rvv
               )

      for host_vlen64 <- [
            %{
              host: %{os: :linux, arch: :riscv64},
              probe: %{method: :nif},
              isa: %{
                features: [:rva, :rvc, :rvd, :rvf, :rvm, :v1_0],
                vlen_bits: 64,
                raw_extensions: ["xsfvqmaccdod", "zve32x", "zve64d"]
              }
            },
            %{
              host: %{os: :linux, arch: :riscv64},
              probe: %{method: :nif},
              isa: %{
                features: [:rva, :rvc, :rvd, :rvf, :rvm, :v1_0],
                raw_extensions: ["zvl64b", "xsfvqmaccdod", "zve32x", "zve64d"]
              }
            },
            %{
              host: %{os: :linux, arch: :riscv64},
              probe: %{method: :nif},
              isa: %{
                features: [:rva, :rvc, :rvd, :rvf, :rvm, :v1_0],
                vlen_bits: 64,
                raw_extensions: ["xsfvqmaccdod", "zvl128b"]
              }
            }
          ] do
        for vec_feat <- [
              "+xsfvqmaccdod",
              "+m,+a,+f,+d,+c,+v",
              "+m,+a,+f,+d,+c,+zve64d,+zvl128b",
              "+m,+a,+f,+d,+c,+zve32x,+zvl128b"
            ] do
          assert {:error, ["zvl128b"]} ==
                   Hardware.check_cpu_constraints_against_topology(
                     Hardware.extract_required_cpu_constraints(
                       "--target-triple riscv64-unknown-linux-gnu\n--target-features #{vec_feat}"
                     ),
                     host_vlen64
                   )
        end
      end

      host_vlen64_contradict_512 = %{
        host: %{os: :linux, arch: :riscv64},
        probe: %{method: :nif},
        isa: %{
          features: [:rva, :rvc, :rvd, :rvf, :rvm, :v1_0],
          vlen_bits: 64,
          raw_extensions: ["xsfmm128t", "zvl512b"]
        }
      }

      assert {:error, ["zvl512b"]} ==
               Hardware.check_cpu_constraints_against_topology(
                 Hardware.extract_required_cpu_constraints(
                   "--target-triple riscv64-unknown-linux-gnu\n--target-features +xsfmm128t"
                 ),
                 host_vlen64_contradict_512
               )

      host_vlen32 = %{
        host: %{os: :linux, arch: :riscv64},
        probe: %{method: :nif},
        isa: %{
          features: [:rva, :rvc, :rvd, :rvf, :rvm, :v1_0],
          vlen_bits: 32,
          raw_extensions: ["zve64d", "zvl32b"]
        }
      }

      assert {:error, ["zvl64b"]} ==
               Hardware.check_cpu_constraints_against_topology(
                 Hardware.extract_required_cpu_constraints(
                   "--target-triple riscv64-unknown-linux-gnu\n--target-features +zve64d"
                 ),
                 host_vlen32
               )

      # Host xsfvfexp16e expands zfhmin into :zfhmin, and host CHERI y + zca expands into :rvc.
      host_xsfvfexp16e =
        Hardware.expand_riscv64_topology_features(%{
          host: %{os: :linux, arch: :riscv64},
          probe: %{method: :nif},
          isa: %{features: [:rvi, :rvf, :v1_0], raw_extensions: ["xsfvfexp16e"]}
        })

      xsf16_eff = "--target-triple riscv64-unknown-linux-gnu\n--target-features +xsfvfexp16e"

      assert :ok ==
               Hardware.check_cpu_features_against_topology(
                 Hardware.extract_required_cpu_features(xsf16_eff),
                 host_xsfvfexp16e
               )

      assert :ok ==
               Hardware.check_cpu_constraints_against_topology(
                 Hardware.extract_required_cpu_constraints(xsf16_eff),
                 host_xsfvfexp16e
               )

      host_cheri_y =
        Hardware.expand_riscv64_topology_features(%{
          host: %{os: :linux, arch: :riscv64},
          probe: %{method: :nif},
          isa: %{features: [:rvi, :rvf, :rvd], raw_extensions: ["y", "zca"]}
        })

      host_cheri_y0p98 =
        Hardware.expand_riscv64_topology_features(%{
          host: %{os: :linux, arch: :riscv64},
          probe: %{method: :nif},
          isa: %{features: [:rvi, :rvf, :rvd], raw_extensions: ["y0p98", "zca"]}
        })

      assert :ok == Hardware.check_cpu_features_against_topology([:rvc], host_cheri_y)
      assert :ok == Hardware.check_cpu_features_against_topology([:rvc], host_cheri_y0p98)

      # CHERI y+zca host satisfies :rvc for CHERI binaries, but MUST reject +zcd and non-CHERI
      # +c,+d targets via the distinct "zcd" constraint (while standard non-CHERI RV64GC and
      # explicit raw "zcd" hosts pass).
      for zcd_target <- ["+zcd", "+c,+d"] do
        zcd_eff = "--target-triple riscv64-unknown-linux-gnu\n--target-features #{zcd_target}"
        zcd_constraints = Hardware.extract_required_cpu_constraints(zcd_eff)
        assert zcd_constraints == ["zcd"]

        assert {:error, ["zcd"]} ==
                 Hardware.check_cpu_constraints_against_topology(zcd_constraints, host_cheri_y)

        assert {:error, ["zcd"]} ==
                 Hardware.check_cpu_constraints_against_topology(
                   zcd_constraints,
                   host_cheri_y0p98
                 )
      end

      host_non_cheri_rv64gc = %{
        host: %{os: :linux, arch: :riscv64},
        probe: %{method: :nif},
        isa: %{features: [:rva, :rvc, :rvd, :rvf, :rvi, :rvm], raw_extensions: []}
      }

      host_explicit_zcd = %{
        host: %{os: :linux, arch: :riscv64},
        probe: %{method: :nif},
        isa: %{features: [:rvi, :rvf, :rvd], raw_extensions: ["zcd"]}
      }

      assert :ok ==
               Hardware.check_cpu_constraints_against_topology(["zcd"], host_non_cheri_rv64gc)

      assert :ok == Hardware.check_cpu_constraints_against_topology(["zcd"], host_explicit_zcd)

      # Versioned CHERI y host evidence (e.g. "y0p98") satisfies unversioned "y" as well as
      # merged ["y", "y0p98"] constraints while preserving exact version checks on explicit
      # versioned requirements.
      assert :ok == Hardware.check_cpu_constraints_against_topology(["y"], host_cheri_y0p98)

      assert :ok ==
               Hardware.check_cpu_constraints_against_topology(["y", "y0p98"], host_cheri_y0p98)

      assert {:error, ["y0p99"]} ==
               Hardware.check_cpu_constraints_against_topology(["y0p99"], host_cheri_y0p98)

      assert :ok == Hardware.check_cpu_constraints_against_topology(["y"], host_cheri_y)

      assert {:error, ["y0p98"]} ==
               Hardware.check_cpu_constraints_against_topology(["y0p98"], host_cheri_y)

      # Linux /proc/cpuinfo enrichment preserves leading single-letter ISA extensions (expanding g
      # and preserving compact y / y<maj>p<min>) and evaluates per-hart Zcd eligibility before
      # intersecting across online harts.
      beam_rv64_base = %{
        host: %{os: :linux, arch: :riscv64},
        probe: %{method: :beam},
        isa: %{features: []}
      }

      beam_rv64gc_enriched =
        Hardware.enrich_riscv64_topology_from_cpuinfo(
          beam_rv64_base,
          "processor\t: 0\nisa\t\t: rv64imafdc_zicntr_zicsr_zifencei_zihpm_zba_zbb\n"
        )

      assert :ok ==
               Hardware.check_cpu_constraints_against_topology(["zcd"], beam_rv64gc_enriched)

      beam_rv64_shorthand_gc =
        Hardware.enrich_riscv64_topology_from_cpuinfo(
          beam_rv64_base,
          "processor : 0\nisa : rv64gc_zicsr\n"
        )

      assert :ok ==
               Hardware.check_cpu_constraints_against_topology(["zcd"], beam_rv64_shorthand_gc)

      gc_raw = Hardware.parse_riscv64_cpuinfo_isa_intersection("processor : 0\nisa : rv64gc\n")

      for ext <- ["i", "m", "a", "f", "d", "c", "zicsr", "zifencei", "zcd"] do
        assert ext in gc_raw, "expected rv64gc expansion to include #{inspect(ext)}"
      end

      beam_rv64_no_c =
        Hardware.enrich_riscv64_topology_from_cpuinfo(
          beam_rv64_base,
          "processor : 0\nisa : rv64g_zicsr\n"
        )

      assert {:error, ["zcd"]} ==
               Hardware.check_cpu_constraints_against_topology(["zcd"], beam_rv64_no_c)

      nif_rv64gc_base = %{
        host: %{os: :linux, arch: :riscv64},
        probe: %{method: :nif},
        isa: %{features: [:rva, :rvc, :rvd, :rvf, :rvi, :rvm]}
      }

      for {cheri_line, expected_y} <- [
            {"isa : rv64imafdcy_zicsr_zca\n", ["y"]},
            {"isa : rv64imafdcy0p98_zicsr_zca\n", ["y", "y0p98"]}
          ] do
        enriched_cheri =
          Hardware.enrich_riscv64_topology_from_cpuinfo(
            nif_rv64gc_base,
            "processor : 0\n" <> cheri_line
          )

        assert {:error, ["zcd"]} ==
                 Hardware.check_cpu_constraints_against_topology(["zcd"], enriched_cheri)

        assert :ok ==
                 Hardware.check_cpu_constraints_against_topology(expected_y, enriched_cheri)
      end

      # Mixed-hart CHERI + non-CHERI /proc/cpuinfo must reject both CHERI y and Zcd even when
      # isa.features reports :rvc and :rvd, while still allowing genuinely shared extensions.
      for mixed_cpuinfo <- [
            "processor : 0\nisa : rv64imafdc_y0p98_zicsr_zca\nprocessor : 1\nisa : rv64imafdc_zicsr_zca_zcd\n",
            "processor : 0\nisa : rv64imafdcy_zicsr_zca\nprocessor : 1\nisa : rv64imafdc_zicsr_zca_zcd\n",
            "processor : 0\nisa : rv64imafdc_zca\nhart isa : rv64imafdcy_zca\nprocessor : 1\nisa : rv64imafdc_zca\nhart isa : rv64imafdc_zca_zcd\n",
            "processor\t: 0\nisa\t\t: rv64imafdc_zca\nhart isa\t: rv64imafdcy_zca\n\nprocessor\t: 1\nisa\t\t: rv64imafdc_zca\nhart isa\t: rv64imafdc_zca_zcd\n"
          ] do
        for base_topo <- [beam_rv64_base, nif_rv64gc_base] do
          mixed_enriched =
            Hardware.enrich_riscv64_topology_from_cpuinfo(base_topo, mixed_cpuinfo)

          assert {:error, ["zcd"]} ==
                   Hardware.check_cpu_constraints_against_topology(["zcd"], mixed_enriched)

          assert {:error, ["y"]} ==
                   Hardware.check_cpu_constraints_against_topology(["y"], mixed_enriched)

          assert {:error, ["y0p98"]} ==
                   Hardware.check_cpu_constraints_against_topology(["y0p98"], mixed_enriched)

          assert :ok == Hardware.check_cpu_constraints_against_topology(["zca"], mixed_enriched)
        end
      end

      # Homogeneous per-hart `hart isa` authorizing Zcd succeeds on both :beam and :nif probes.
      homog_hart_isa =
        "processor\t: 0\nisa\t\t: rv64imafdc_zca\nhart isa\t: rv64imafdc_zca_zcd\n\nprocessor\t: 1\nisa\t\t: rv64imafdc_zca\nhart isa\t: rv64imafdc_zca_zcd\n"

      for base_topo <- [beam_rv64_base, nif_rv64gc_base] do
        enriched_ok = Hardware.enrich_riscv64_topology_from_cpuinfo(base_topo, homog_hart_isa)
        assert :ok == Hardware.check_cpu_constraints_against_topology(["zcd"], enriched_ok)
      end

      # Cross-hart CHERI version intersection preserves shared unversioned "y" while rejecting
      # non-shared versioned CHERI constraints and "zcd".
      for diff_cheri_cpuinfo <- [
            "processor : 0\nisa : rv64gcy0p98_zca\nprocessor : 1\nisa : rv64gcy0p99_zca\n",
            "processor : 0\nisa : rv64gcy0p98_zca\nprocessor : 1\nisa : rv64gcy_zca\n"
          ] do
        diff_enriched =
          Hardware.enrich_riscv64_topology_from_cpuinfo(nif_rv64gc_base, diff_cheri_cpuinfo)

        assert :ok == Hardware.check_cpu_constraints_against_topology(["y"], diff_enriched)
        assert :ok == Hardware.check_cpu_constraints_against_topology(["zca"], diff_enriched)

        assert {:error, ["y0p98"]} ==
                 Hardware.check_cpu_constraints_against_topology(["y0p98"], diff_enriched)

        assert {:error, ["y0p99"]} ==
                 Hardware.check_cpu_constraints_against_topology(["y0p99"], diff_enriched)

        assert {:error, ["zcd"]} ==
                 Hardware.check_cpu_constraints_against_topology(["zcd"], diff_enriched)
      end

      # Malformed/incomplete /proc/cpuinfo stanzas and versioned Zcd-incompatible extensions
      # must fail closed and never authorize "zcd" on either :beam or :nif probes.
      for bad_cpuinfo <- [
            "isa : rv64badcpu\n",
            "processor : 0\nisa : rv64gc\nprocessor : 1\nhart : 1\n",
            "processor : 0\nisa : rv64gc\nprocessor : 1\nisa : rv64gcy?\n",
            "isa : rv64gc_zcmp0p9\n",
            "isa : rv64gc_zce1p1\n",
            "isa : rv64gc_zcmt0p9\n"
          ] do
        for base_topo <- [beam_rv64_base, nif_rv64gc_base] do
          bad_enriched = Hardware.enrich_riscv64_topology_from_cpuinfo(base_topo, bad_cpuinfo)

          assert {:error, ["zcd"]} ==
                   Hardware.check_cpu_constraints_against_topology(["zcd"], bad_enriched),
                 "expected #{inspect(bad_cpuinfo)} to reject zcd"
        end
      end

      assert [] == Hardware.parse_riscv64_cpuinfo_isa_intersection("isa : rv64badcpu\n")

      # Direct raw_extensions carrying Zcd-incompatible extensions (unversioned or versioned)
      # must block "zcd" synthesis even without isa[:zcd_disallowed].
      for incompat_ext <- ["zcmp", "zce", "zcmt", "zcmp0p9", "zce1p1", "xqccmp", "xqccmt"] do
        topo_with_incompat = put_in(nif_rv64gc_base, [:isa, :raw_extensions], [incompat_ext])

        assert {:error, ["zcd"]} ==
                 Hardware.check_cpu_constraints_against_topology(["zcd"], topo_with_incompat),
               "expected raw_extensions #{inspect([incompat_ext])} to block zcd synthesis"
      end

      # Multi-arch x86_64/aarch64 feature extraction closes enabled features over LLVM parent
      # DAGs (vaes, vpclmulqdq, avx512vp2intersect, sse4a, fma4, xsaveopt/xsavec/xsaves, kl,
      # widekl, sve2p1, sve2-sha3/aes/bitperm/sm4, sve-aes/sha3/sm4, lse128, d128, rcpc3,
      # rcpc-immo, +avx2,-avx2), ignores non-LLVM alias disables (-sse4_2, -fp16) and uppercase
      # disables (-AVX2), and decouples aarch64 sve from neon.
      x86_vaes =
        Hardware.extract_required_cpu_features(
          "--target-triple x86_64-unknown-linux-gnu\n--target-features +vaes,+sse,+sse2"
        )

      assert :avx in x86_vaes
      assert :avx2 in x86_vaes
      assert :aes in x86_vaes

      x86_vpclmul =
        Hardware.extract_required_cpu_features(
          "--target-triple x86_64-unknown-linux-gnu\n--target-features +vpclmulqdq,+sse,+sse2"
        )

      assert :avx in x86_vpclmul
      assert :pclmulqdq in x86_vpclmul

      x86_vp2 =
        Hardware.extract_required_cpu_features(
          "--target-triple x86_64-unknown-linux-gnu\n--target-features +avx512vp2intersect"
        )

      assert :avx512f in x86_vp2
      assert :avx2 in x86_vp2
      assert :avx in x86_vp2

      for {x86_sse4a_flag, expected_sse4a} <- [
            {"+sse4a", [:sse, :sse2, :sse3]},
            {"+sse4a,-sse4a", [:sse, :sse2, :sse3]},
            {"+fma4,-ssse3", [:sse, :sse2, :sse3]},
            {"+fma4,-avx", [:sse, :sse2, :sse3, :sse4_1, :sse4_2, :ssse3]}
          ] do
        sse4a_feats =
          Hardware.extract_required_cpu_features(
            "--target-triple x86_64-unknown-linux-gnu\n--target-features #{x86_sse4a_flag}"
          )

        assert sse4a_feats == expected_sse4a
      end

      for xsave_flag <- ["+xsaveopt", "+xsaveopt,-xsaveopt", "+xsavec", "+xsaves"] do
        assert Hardware.extract_required_cpu_features(
                 "--target-triple x86_64-unknown-linux-gnu\n--target-features #{xsave_flag}"
               ) == [:xsave]
      end

      for kl_flag <- ["+kl", "+widekl", "+widekl,-widekl"] do
        assert Hardware.extract_required_cpu_features(
                 "--target-triple x86_64-unknown-linux-gnu\n--target-features #{kl_flag}"
               ) == [:sse, :sse2]
      end

      x86_avx2_neg_avx2 =
        Hardware.extract_required_cpu_features(
          "--target-triple x86_64-unknown-linux-gnu\n--target-features +avx2,-avx2"
        )

      assert :avx in x86_avx2_neg_avx2
      refute :avx2 in x86_avx2_neg_avx2

      x86_avx2_neg_underscore =
        Hardware.extract_required_cpu_features(
          "--target-triple x86_64-unknown-linux-gnu\n--target-features +avx2,-sse4_2"
        )

      assert :avx2 in x86_avx2_neg_underscore
      assert :avx in x86_avx2_neg_underscore

      x86_upper_dis =
        Hardware.extract_required_cpu_features(
          "--target-triple x86_64-unknown-linux-gnu\n--target-features +avx2,+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87,-AVX2"
        )

      assert :avx2 in x86_upper_dis
      assert :avx in x86_upper_dis
      assert :sse in x86_upper_dis
      assert :sse2 in x86_upper_dis

      for {a64_flag, expected_a64} <- [
            {"+sve2p1,+neon", [:fp16, :neon, :sve, :sve2]},
            {"+sve2-bitperm", [:fp16, :sve, :sve2]},
            {"+sve2-aes", [:aes, :fp16, :neon, :sve, :sve2]},
            {"+sve2-sha3", [:fp16, :neon, :sha2, :sha3, :sve, :sve2]},
            {"+sve2-sm4", [:fp16, :neon, :sm4, :sve, :sve2]},
            {"+sve-aes", [:aes, :neon]},
            {"+sve-sha3", [:neon, :sha2, :sha3]},
            {"+sve-sm4", [:neon, :sm4]},
            {"+lse128", [:lse]},
            {"+d128", [:lse]},
            {"+rcpc-immo", [:rcpc]},
            {"+rcpc3", [:rcpc]},
            {"+sve,-fp-armv8", []},
            {"+neon,-fp-armv8", []},
            {"+jsconv,-fp-armv8", []},
            {"+v9.7a",
             [
               :bf16,
               :crc32,
               :dotprod,
               :fcma,
               :fp16,
               :i8mm,
               :jscvt,
               :lse,
               :neon,
               :rcpc,
               :sve,
               :sve2
             ]},
            {"+v8.6a,-v8.6a", [:bf16, :crc32, :dotprod, :fcma, :i8mm, :jscvt, :lse, :neon, :rcpc]}
          ] do
        assert Hardware.extract_required_cpu_features(
                 "--target-triple aarch64-unknown-linux-gnu\n--target-features #{a64_flag}"
               ) == expected_a64
      end

      # x86_64 +amx-avx512 implies only amx-tile in LLVM 23 (never avx10/avx512f), and
      # +cx16 implies cx8 so -cx8 disables :cx16.
      assert Hardware.extract_required_cpu_features(
               "--target-triple x86_64-unknown-linux-gnu\n--target-features +amx-avx512"
             ) == [:amx_tile]

      assert Hardware.extract_required_cpu_features(
               "--target-triple x86_64-unknown-linux-gnu\n--target-features +cx16,-cx8"
             ) == []

      assert Hardware.extract_required_cpu_features(
               "--target-triple aarch64-unknown-linux-gnu\n--target-features +sve,-neon"
             ) == [:fp16, :sve]

      assert Hardware.extract_required_cpu_features(
               "--target-triple aarch64-unknown-linux-gnu\n--target-features +sve,-fp16"
             ) == [:fp16, :sve]

      # Dedicated host-evidence tests for rv64imafd_zce (cannot have full :rvc because C+D implies
      # Zcd which conflicts with Zce) and rv64imfc_zabha (has zaamo via zabha, lacks full :rva).
      host_rv64imafd_zce = %{
        host: %{os: :linux, arch: :riscv64},
        probe: %{method: :nif},
        isa: %{features: [:rva, :rvd, :rvf, :rvm], raw_extensions: ["zce"]}
      }

      host_rv64imafd_zce_leaves = %{
        host: %{os: :linux, arch: :riscv64},
        probe: %{method: :nif},
        isa: %{features: [:rva, :rvd, :rvf, :rvm], raw_extensions: ["zcb", "zcmp", "zcmt"]}
      }

      host_rv64imafd_zce_missing_zcmt = %{
        host: %{os: :linux, arch: :riscv64},
        probe: %{method: :nif},
        isa: %{features: [:rva, :rvd, :rvf, :rvm], raw_extensions: ["zca", "zcb", "zcmp"]}
      }

      zce_eff = "--target-triple riscv64-unknown-linux-gnu\n--target-features +m,+a,+f,+d,+zce"
      zce_req_f = Hardware.extract_required_cpu_features(zce_eff)
      zce_req_c = Hardware.extract_required_cpu_constraints(zce_eff)

      assert :ok == Hardware.check_cpu_features_against_topology(zce_req_f, host_rv64imafd_zce)
      assert :ok == Hardware.check_cpu_constraints_against_topology(zce_req_c, host_rv64imafd_zce)

      assert :ok ==
               Hardware.check_cpu_constraints_against_topology(
                 zce_req_c,
                 host_rv64imafd_zce_leaves
               )

      assert {:error, ["zce", "zcmt"]} ==
               Hardware.check_cpu_constraints_against_topology(
                 zce_req_c,
                 host_rv64imafd_zce_missing_zcmt
               )

      assert {:error, [:rvc]} ==
               Hardware.check_cpu_features_against_topology(
                 [:rvc],
                 Hardware.expand_riscv64_topology_features(host_rv64imafd_zce)
               )

      # Host-side combination synthesis in expand_riscv64_topology_features/1 mirrors LLVM
      # RISCVISAInfo combination/implication rules: rv64imaf_zce (zca without D), rv64im_zaamo_zalrsc
      # (zaamo+zalrsc -> :rva), and rv64imfd_zca_zcd (zca+zcd -> :rvc) satisfy their matching binaries.
      host_rv64imaf_zce =
        Hardware.expand_riscv64_topology_features(%{
          host: %{os: :linux, arch: :riscv64},
          probe: %{method: :nif},
          isa: %{features: [:rvi, :rvm, :rva, :rvf], raw_extensions: ["zce"]}
        })

      host_rv64im_zaamo_zalrsc =
        Hardware.expand_riscv64_topology_features(%{
          host: %{os: :linux, arch: :riscv64},
          probe: %{method: :nif},
          isa: %{features: [:rvi, :rvm], raw_extensions: ["zaamo", "zalrsc"]}
        })

      host_rv64imfd_zca_zcd =
        Hardware.expand_riscv64_topology_features(%{
          host: %{os: :linux, arch: :riscv64},
          probe: %{method: :nif},
          isa: %{features: [:rvi, :rvm, :rvf, :rvd], raw_extensions: ["zca", "zcd"]}
        })

      host_rv64imfd_zcd_only =
        Hardware.expand_riscv64_topology_features(%{
          host: %{os: :linux, arch: :riscv64},
          probe: %{method: :nif},
          isa: %{features: [:rvi, :rvm, :rvf, :rvd], raw_extensions: ["zcd"]}
        })

      assert :ok ==
               Hardware.check_cpu_features_against_topology(
                 Hardware.extract_required_cpu_features(
                   "--target-triple riscv64-unknown-linux-gnu\n--target-features +m,+a,+f,+zce"
                 ),
                 host_rv64imaf_zce
               )

      assert :ok ==
               Hardware.check_cpu_features_against_topology(
                 Hardware.extract_required_cpu_features(
                   "--target-triple riscv64-unknown-linux-gnu\n--target-features +m,+zaamo,+zalrsc"
                 ),
                 host_rv64im_zaamo_zalrsc
               )

      assert :ok ==
               Hardware.check_cpu_features_against_topology(
                 Hardware.extract_required_cpu_features(
                   "--target-triple riscv64-unknown-linux-gnu\n--target-features +m,+f,+d,+zca,+zcd"
                 ),
                 host_rv64imfd_zca_zcd
               )

      assert :ok ==
               Hardware.check_cpu_features_against_topology([:rvc], host_rv64imfd_zcd_only)

      # Host topologies implying D through zve64d/v1_0 with raw zca (no zcd) MUST NOT synthesize :rvc.
      host_zca_zve64d =
        Hardware.expand_riscv64_topology_features(%{
          host: %{os: :linux, arch: :riscv64},
          probe: %{method: :nif},
          isa: %{features: [:rvi, :rvm, :rvf, :v1_0], raw_extensions: ["zca", "zve64d"]}
        })

      refute :rvc in host_zca_zve64d.isa.features

      assert {:error, [:rvc]} ==
               Hardware.check_cpu_features_against_topology([:rvc], host_zca_zve64d)

      host_rv64imfc_zabha = %{
        host: %{os: :linux, arch: :riscv64},
        probe: %{method: :nif},
        isa: %{features: [:rvc, :rvf, :rvm], raw_extensions: ["zabha"]}
      }

      zabha_eff = "--target-triple riscv64-unknown-linux-gnu\n--target-features +m,+f,+c,+zabha"
      zabha_req_f = Hardware.extract_required_cpu_features(zabha_eff)
      zabha_req_c = Hardware.extract_required_cpu_constraints(zabha_eff)

      assert :ok == Hardware.check_cpu_features_against_topology(zabha_req_f, host_rv64imfc_zabha)

      assert :ok ==
               Hardware.check_cpu_constraints_against_topology(zabha_req_c, host_rv64imfc_zabha)

      assert {:error, [:rva]} ==
               Hardware.check_cpu_features_against_topology(
                 [:rva],
                 Hardware.expand_riscv64_topology_features(host_rv64imfc_zabha)
               )

      assert {:error, ["zalrsc"]} ==
               Hardware.check_cpu_constraints_against_topology(["zalrsc"], host_rv64imfc_zabha)

      # Full rv64gc host satisfies subset constraints zmmul/zaamo/zalrsc/zca via full-extension
      # host evidence, while bare rv64i fails closed on every subset constraint.
      host_rv64gc = %{
        host: %{os: :linux, arch: :riscv64},
        probe: %{method: :nif},
        isa: %{features: [:rva, :rvc, :rvd, :rvf, :rvm], raw_extensions: []}
      }

      host_rv64i_bare = %{
        host: %{os: :linux, arch: :riscv64},
        probe: %{method: :nif},
        isa: %{features: [], raw_extensions: []}
      }

      assert :ok ==
               Hardware.check_cpu_constraints_against_topology(
                 ["zaamo", "zalrsc", "zca", "zmmul"],
                 host_rv64gc
               )

      assert {:error, ["zaamo", "zalrsc", "zca", "zmmul"]} ==
               Hardware.check_cpu_constraints_against_topology(
                 ["zaamo", "zalrsc", "zca", "zmmul"],
                 host_rv64i_bare
               )

      # +zvfbfmin,-zfbfmin retains zvfbfmin and implied zve32f (:v1_0) per LLVM RISCVFeatures.td.
      zvfbfmin_neg_zfbfmin = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +m,+a,+f,+d,+c,+zvfbfmin,-zfbfmin
      """

      assert :v1_0 in Hardware.extract_required_cpu_features(zvfbfmin_neg_zfbfmin)
      assert "zvfbfmin" in Hardware.extract_required_cpu_constraints(zvfbfmin_neg_zfbfmin)

      # +zvknc expands to zvkn/zvbc/zvkb/zvkned/zvknha/zvknhb/zvkt/zve64x (:v1_0).
      plus_zvknc = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +m,+a,+f,+d,+c,+zvknc
      """

      zvknc_feats = Hardware.extract_required_cpu_features(plus_zvknc)
      zvknc_constraints = Hardware.extract_required_cpu_constraints(plus_zvknc)
      assert :v1_0 in zvknc_feats
      assert :zvbc in zvknc_feats
      assert :zvkn in zvknc_feats
      assert :zvknha in zvknc_feats
      assert "zvknc" in zvknc_constraints
      assert "zvkb" in zvknc_constraints
      assert "zvkned" in zvknc_constraints
      assert "zvknhb" in zvknc_constraints
      assert "zvkt" in zvknc_constraints

      # Unknown non-baseline & vendor extensions fail closed as explicit constraints.
      unknown_exts = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +m,+a,+f,+d,+c,+zabha,+xventanacondops,+xandesperf,+xmipscmov
      """

      unknown_constraints = Hardware.extract_required_cpu_constraints(unknown_exts)
      assert "zabha" in unknown_constraints
      assert "xventanacondops" in unknown_constraints
      assert "xandesperf" in unknown_constraints
      assert "xmipscmov" in unknown_constraints

      # Real spacemit-x60 with -v retains zve64d/zve32x/zvfh/zvl256b, so :v1_0 MUST remain required.
      x60_neg_v = """
      --target-triple riscv64-unknown-linux-gnu
      --target-cpu spacemit-x60
      --target-features +64bit,+a,+b,+c,+d,+f,+i,+m,+v,+xsmtvdot,+zba,+zbb,+zbc,+zbkc,+zbs,+zfh,+zfhmin,+zicbom,+zicboz,+zicond,+zve32f,+zve32x,+zve64d,+zve64f,+zve64x,+zvfh,+zvfhmin,+zvkt,+zvl128b,+zvl256b,-v
      --target-abi lp64d
      """

      assert :v1_0 in Hardware.extract_required_cpu_features(x60_neg_v)
      x60_constraints = Hardware.extract_required_cpu_constraints(x60_neg_v)
      assert "zvl256b" in x60_constraints
      assert "zvfh" in x60_constraints
      assert "xsmtvdot" in x60_constraints

      # Embedded vector subset without +v still requires :v1_0.
      zve_only = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +m,+a,+f,+d,+c,+zve64d,+zvl128b
      """

      assert :v1_0 in Hardware.extract_required_cpu_features(zve_only)

      # Isolated bare +v,-f disables f/d/v/zve64d/zve32f while retaining implied integer
      # vector subsets zve64x/zve32x (:v1_0), matching live LLVM Tag_RISCV_arch.
      bare_v_neg_f = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +m,+a,+f,+d,+c,+v,-f
      """

      assert Hardware.extract_required_cpu_features(bare_v_neg_f) == [:rva, :rvc, :rvm, :v1_0]

      neg_f = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +m,+a,+f,+d,+c,+zfhmin,+zfh,+v,+zve64d,-f
      """

      assert Hardware.extract_required_cpu_features(neg_f) == [:rva, :rvc, :rvm, :v1_0]

      # Pure scalar f-dependent features without vector subsets drop cleanly on -f.
      scalar_neg_f = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +m,+a,+f,+d,+c,+zfhmin,+zfh,-f
      """

      assert Hardware.extract_required_cpu_features(scalar_neg_f) == [:rva, :rvc, :rvm]

      zve32x_neg_f = """
      --target-triple riscv64-unknown-linux-gnu
      --target-features +m,+a,+zve32x,-f
      """

      assert :v1_0 in Hardware.extract_required_cpu_features(zve32x_neg_f)

      # :beam probe and :error topology MUST fail closed on non-empty constraints!
      beam_topo = %{probe: %{method: :beam}, isa: %{features: []}}

      assert {:error, ["xsmtvdot", "zvfh", "zvl512b"]} ==
               Hardware.check_cpu_constraints_against_topology(
                 ["zvl512b", "zvfh", "xsmtvdot"],
                 beam_topo
               )

      assert {:error, ["zvl512b"]} ==
               Hardware.check_cpu_constraints_against_topology(["zvl512b"], :error)

      # Composite crypto bundle (+zvknc) passes BOTH feature and constraint checks consistently on
      # constituent-only host topologies (and fails BOTH when any constituent is missing).
      bundle_constituent_topo = %{
        host: %{os: :linux, arch: :riscv64},
        probe: %{method: :nif},
        isa: %{
          features: [:rva, :rvc, :rvd, :rvf, :rvm, :v1_0, :zvbc],
          raw_extensions: ["zvkned", "zvknhb", "zvkb", "zvkt"]
        }
      }

      enriched_bundle_topo = Hardware.expand_riscv64_topology_features(bundle_constituent_topo)

      assert :ok ==
               Hardware.check_cpu_features_against_topology(zvknc_feats, enriched_bundle_topo)

      assert :ok ==
               Hardware.check_cpu_constraints_against_topology(
                 zvknc_constraints,
                 enriched_bundle_topo
               )

      assert :ok ==
               Hardware.check_cpu_constraints_against_topology(
                 ["zvkn", "zvknc"],
                 bundle_constituent_topo
               )

      incomplete_bundle_topo =
        put_in(bundle_constituent_topo, [:isa, :raw_extensions], ["zvkned", "zvknhb", "zvkb"])
        |> Hardware.expand_riscv64_topology_features()

      assert {:error, [:zvkn]} ==
               Hardware.check_cpu_features_against_topology(zvknc_feats, incomplete_bundle_topo)

      assert {:error, ["zvknc", "zvkt"]} ==
               Hardware.check_cpu_constraints_against_topology(
                 zvknc_constraints,
                 incomplete_bundle_topo
               )

      # Host ISA evidence closes over zvbb -> zvkb and bundle-to-constituent implications:
      # a host reporting :zvbb WITHOUT explicit "zvkb" satisfies +zvknc AND curated RVV-crypto CPUs.
      zvbb_no_zvkb_topo = %{
        host: %{os: :linux, arch: :riscv64},
        probe: %{method: :nif},
        isa: %{
          features: [:rva, :rvc, :rvd, :rvf, :rvm, :v1_0, :zvbb, :zvbc],
          raw_extensions: ["zvkned", "zvknhb", "zvkt"]
        }
      }

      enriched_zvbb_topo = Hardware.expand_riscv64_topology_features(zvbb_no_zvkb_topo)

      assert :ok ==
               Hardware.check_cpu_features_against_topology(zvknc_feats, enriched_zvbb_topo)

      assert :ok ==
               Hardware.check_cpu_constraints_against_topology(
                 zvknc_constraints,
                 enriched_zvbb_topo
               )

      # Bundle-only host (:zvkn + :zvbc without individual constituent raw_extensions) also closes cleanly.
      bundle_only_topo = %{
        host: %{os: :linux, arch: :riscv64},
        probe: %{method: :nif},
        isa: %{
          features: [:rva, :rvc, :rvd, :rvf, :rvm, :v1_0, :zvkn, :zvbc],
          raw_extensions: []
        }
      }

      enriched_bundle_only = Hardware.expand_riscv64_topology_features(bundle_only_topo)

      assert :ok ==
               Hardware.check_cpu_features_against_topology(zvknc_feats, enriched_bundle_only)

      assert :ok ==
               Hardware.check_cpu_constraints_against_topology(
                 zvknc_constraints,
                 enriched_bundle_only
               )

      # Direct isolated zvbb -> zvkb implication check on check_cpu_constraints_against_topology.
      assert :ok ==
               Hardware.check_cpu_constraints_against_topology(
                 ["zvkb"],
                 %{
                   host: %{os: :linux, arch: :riscv64},
                   probe: %{method: :nif},
                   isa: %{features: [:zvbb], raw_extensions: []}
                 }
               )

      assert {:error, ["zvkb"]} ==
               Hardware.check_cpu_constraints_against_topology(
                 ["zvkb"],
                 %{
                   host: %{os: :linux, arch: :riscv64},
                   probe: %{method: :nif},
                   isa: %{features: [:rva, :rvc, :rvd, :rvf, :rvm, :v1_0], raw_extensions: []}
                 }
               )

      # All 5 curated zvbb-bearing CPUs map cleanly when the host reports :zvbb and leaf
      # constituents without explicit "zvkb" or bundle tokens.
      bundle_tokens =
        MapSet.new(["zk", "zkn", "zks", "zvkn", "zvknc", "zvkng", "zvks", "zvksc", "zvksg"])

      for {cpu_name, brand} <- [
            {"sifive-p670", "SiFive P670"},
            {"sifive-p870-d", "SiFive P870-D"},
            {"spacemit-x100", "SpacemiT X100"},
            {"tt-ascalon-x", "Tenstorrent Ascalon-X"},
            {"xiangshan-kunminghu", "XiangShan KunMingHu"}
          ] do
        {req_f, req_c} = Hardware.riscv64_cpu_profile_requirements(cpu_name)

        leaf_c =
          req_c
          |> Enum.reject(&(&1 == "zvkb" or MapSet.member?(bundle_tokens, &1)))

        minimal_feats = Enum.reject(req_f, &(&1 in [:zvkn, :zvknha]))

        topo_without_zvkb = %{
          host: %{os: :linux, arch: :riscv64, brand: brand},
          isa: %{features: minimal_feats, raw_extensions: leaf_c}
        }

        assert Hardware.riscv64_target_cpu_from_topology(topo_without_zvkb) == cpu_name

        # Removing required :zvbb also forces fallback to generic-rv64.
        topo_missing_zvbb =
          put_in(topo_without_zvkb, [:isa, :features], List.delete(minimal_feats, :zvbb))

        assert Hardware.riscv64_target_cpu_from_topology(topo_missing_zvbb) == "generic-rv64"
      end

      # Contradictory thead.vector071 vendor extension rejects :v1_0 on manifest load.
      rvv071_topo = %{
        probe: %{method: :nif},
        isa: %{
          features: [:rva, :rvc, :rvd, :rvf, :rvm, :v1_0],
          vendor_extensions: ["thead.vector071"]
        }
      }

      assert {:error, [:v1_0]} ==
               Hardware.check_riscv64_rvv_compatibility_against_topology(
                 [:rva, :v1_0],
                 rvv071_topo
               )

      assert :ok ==
               Hardware.check_riscv64_rvv_compatibility_against_topology(
                 [:rva, :rvc],
                 rvv071_topo
               )

      # Non-RVV RVA20U64 topology accepts sifive-u74 but rejects spacemit-x60 (prevents SIGILL).
      u74_topo = %{
        probe: %{method: :pure_erlang},
        isa: %{features: [:rva, :rvc, :rvd, :rvf, :rvi, :rvm, :zba, :zbb]}
      }

      assert :ok ==
               Hardware.check_cpu_features_against_topology(
                 Hardware.extract_required_cpu_features(u74_eff),
                 u74_topo
               )

      assert {:error, missing} =
               Hardware.check_cpu_features_against_topology(
                 Hardware.extract_required_cpu_features(x60_neg_v),
                 u74_topo
               )

      assert :v1_0 in missing

      # VLEN=128 RVV 1.0 host must reject VLEN>=256/512 and unmapped trapping constraints.
      vlen128_rvv_topo = %{
        probe: %{method: :nif},
        isa: %{
          features: [
            :rva,
            :rvc,
            :rvd,
            :rvf,
            :rvi,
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
          vlen_bits: 128
        }
      }

      assert {:error, missing_c} =
               Hardware.check_cpu_constraints_against_topology(x60_constraints, vlen128_rvv_topo)

      assert "zvl256b" in missing_c
      assert "zvfh" in missing_c
      assert "xsmtvdot" in missing_c

      # Positive host evidence satisfies constraints.
      x60_full_topo = %{
        probe: %{method: :nif},
        isa: %{
          features: vlen128_rvv_topo.isa.features,
          vlen_bits: 256,
          vendor_extensions: ["spacemit.xsmtvdot"],
          raw_extensions: ["zbc", "zbkc", "zvfh", "zvfhmin", "zvkt"]
        }
      }

      assert :ok ==
               Hardware.check_cpu_constraints_against_topology(x60_constraints, x60_full_topo)

      # sifive-x280 requires VLEN=512 (zvl512b), rejected on VLEN=256 host.
      x280_eff = """
      --target-triple riscv64-unknown-linux-gnu
      --target-cpu sifive-x280
      --target-features +64bit,+a,+c,+d,+f,+i,+m,+v,+zba,+zbb,+zfh,+zfhmin,+zvfh,+zvfhmin,+zvl128b,+zvl256b,+zvl512b
      """

      x280_constraints = Hardware.extract_required_cpu_constraints(x280_eff)
      assert "zvl512b" in x280_constraints
      refute "zvl256b" in x280_constraints

      assert {:error, ["zvl512b"]} ==
               Hardware.check_cpu_constraints_against_topology(x280_constraints, x60_full_topo)

      # Malformed triple prefix is not treated as riscv64.
      bad_triple_eff = """
      --target-triple riscv64oops-unknown-linux-gnu
      --target-features +v,+zvl256b
      """

      assert Hardware.extract_required_cpu_features(bad_triple_eff) == []
      assert Hardware.extract_required_cpu_constraints(bad_triple_eff) == []
    end

    test "maps Silico.CPU riscv64 topologies defensively with strict ISA, VLEN, and vector 0.7.1 guards" do
      supported = Hardware.supported_riscv64_cpus()

      for cpu <- [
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
          ] do
        assert cpu in supported
      end

      # 4x online SiFive U74-MC plus 1x disabled monitor core maps safely to sifive-u74.
      u74_topo = %{
        host: %{os: :linux, arch: :riscv64, brand: "SiFive U74-MC"},
        isa: %{features: [:rva, :rvc, :rvd, :rvf, :rvi, :rvm, :zba, :zbb]},
        cpus: [
          %{id: 0, online: false, microarch: "sifive,s7"},
          %{id: 1, online: true, microarch: "sifive,u74-mc"},
          %{id: 2, online: true, microarch: "sifive,u74-mc"}
        ]
      }

      assert Hardware.riscv64_target_cpu_from_topology(u74_topo) == "sifive-u74"

      # SpacemiT X60 with complete features + constraints maps to spacemit-x60.
      x60_full_feats = [
        :rva,
        :rvc,
        :rvd,
        :rvf,
        :rvi,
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
      ]

      x60_topo = %{
        host: %{os: :linux, arch: :riscv64, brand: "SpacemiT X60"},
        isa: %{
          features: x60_full_feats,
          vlen_bits: 256,
          vendor_extensions: ["spacemit.xsmtvdot"],
          raw_extensions: ["zbc", "zbkc", "zvfh", "zvfhmin", "zvkt"]
        },
        cpus: [%{id: 0, online: true, microarch: "spacemit,x60"}]
      }

      assert Hardware.riscv64_target_cpu_from_topology(x60_topo) == "spacemit-x60"

      # Isolated :v1_0 drop alone forces fallback to generic-rv64.
      x60_missing_v10 = put_in(x60_topo, [:isa, :features], List.delete(x60_full_feats, :v1_0))
      assert Hardware.riscv64_target_cpu_from_topology(x60_missing_v10) == "generic-rv64"

      # Missing VLEN=256 constraint alone forces fallback to generic-rv64.
      x60_vlen128 = put_in(x60_topo, [:isa, :vlen_bits], 128)
      assert Hardware.riscv64_target_cpu_from_topology(x60_vlen128) == "generic-rv64"

      # C920v2 with complete evidence maps to xt-c920v2, but thead.vector071 blocks it.
      c920_v2 = %{
        host: %{os: :linux, arch: :riscv64, brand: "T-Head C920v2"},
        isa: %{
          features: x60_full_feats,
          vendor_extensions: [
            "thead.xtheadba",
            "thead.xtheadbb",
            "thead.xtheadbs",
            "thead.xtheadcmo",
            "thead.xtheadcondmov",
            "thead.xtheadfmemidx",
            "thead.xtheadmac",
            "thead.xtheadmemidx",
            "thead.xtheadmempair",
            "thead.xtheadsync",
            "thead.xtheadvdot"
          ],
          raw_extensions: [
            "zawrs",
            "zbc",
            "zbkc",
            "zcb",
            "zcmop",
            "zfa",
            "zfbfmin",
            "zimop",
            "zvfbfmin",
            "zvfbfwma",
            "zvfh",
            "zvfhmin"
          ]
        },
        cpus: [%{id: 0, online: true, microarch: "thead,c920v2"}]
      }

      assert Hardware.riscv64_target_cpu_from_topology(c920_v2) == "xt-c920v2"

      c920_rvv071 =
        update_in(c920_v2, [:isa, :vendor_extensions], &["thead.vector071" | &1])

      assert Hardware.riscv64_target_cpu_from_topology(c920_rvv071) == "generic-rv64"

      # Non-D sifive,p870 must not match sifive-p870-d.
      p870_non_d = %{
        host: %{os: :linux, arch: :riscv64, brand: "SiFive P870"},
        isa: %{features: x60_full_feats},
        cpus: [%{id: 0, online: true, microarch: "sifive,p870"}]
      }

      assert Hardware.riscv64_target_cpu_from_topology(p870_non_d) == "generic-rv64"

      # Heterogeneous online cores fall back conservatively to generic-rv64.
      het_topo = %{
        host: %{os: :linux, arch: :riscv64, brand: "Mixed"},
        isa: %{features: [:rva, :rvc, :rvd, :rvf, :rvi, :rvm]},
        cpus: [
          %{id: 0, online: true, microarch: "sifive,u74-mc"},
          %{id: 1, online: true, microarch: "sifive,p550"}
        ]
      }

      assert Hardware.riscv64_target_cpu_from_topology(het_topo) == "generic-rv64"

      # Partial missing microarch on an online hart falls back to generic-rv64.
      partial_micro_topo = %{
        host: %{os: :linux, arch: :riscv64, brand: "SiFive U74-MC"},
        isa: %{features: [:rva, :rvc, :rvd, :rvf, :rvi, :rvm]},
        cpus: [
          %{id: 0, online: true, microarch: "sifive,u74-mc"},
          %{id: 1, online: true, microarch: nil}
        ]
      }

      assert Hardware.riscv64_target_cpu_from_topology(partial_micro_topo) == "generic-rv64"

      # All-offline cpus list must return generic-rv64 without falling through to host.brand.
      all_offline_topo = %{
        host: %{os: :linux, arch: :riscv64, brand: "SiFive U74-MC"},
        isa: %{features: [:rva, :rvc, :rvd, :rvf, :rvi, :rvm]},
        cpus: [%{id: 0, online: false, microarch: "sifive,u74-mc"}]
      }

      assert Hardware.riscv64_target_cpu_from_topology(all_offline_topo) == "generic-rv64"

      # tt-ascalon-x matches live Mojo features (no zvks/zvksed/zvksh required!).
      ascalon_topo = %{
        host: %{os: :linux, arch: :riscv64, brand: "Tenstorrent Ascalon-X"},
        isa: %{
          features: x60_full_feats ++ [:zvbb, :zvbc, :zvkn, :zvknha],
          vlen_bits: 256,
          raw_extensions: [
            "zawrs",
            "zcb",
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
            "zvkt"
          ]
        },
        cpus: [%{id: 0, online: true, microarch: "tenstorrent,ascalon"}]
      }

      assert Hardware.riscv64_target_cpu_from_topology(ascalon_topo) == "tt-ascalon-x"

      # Malformed nested types AND improper lists must never raise.
      for bad_topo <- [
            %{host: "not_a_map"},
            %{host: %{arch: :riscv64}, isa: :invalid},
            %{host: %{arch: :riscv64}, isa: %{features: :not_a_list}},
            %{host: %{arch: :riscv64}, isa: %{features: [:rva | :tail]}},
            %{
              host: %{arch: :riscv64},
              isa: %{features: [:rva], vendor_extensions: ["x" | :tail]}
            },
            %{host: %{arch: :riscv64}, cpus: :not_a_list},
            %{host: %{arch: :riscv64}, cpus: [:not_a_map]},
            %{host: %{arch: :riscv64}, cpus: [%{id: 0, online: true, microarch: "u74"} | :tail]},
            %{host: %{arch: :riscv64}, perf_levels: :not_a_list},
            %{host: %{arch: :riscv64}, perf_levels: [%{microarch: "u74"} | :tail]}
          ] do
        assert Hardware.riscv64_target_cpu_from_topology(bad_topo) == "generic-rv64"
      end
    end

    test "verifies all 10 non-generic curated riscv64 CPU profiles match live Mojo effective target" do
      {:ok, mojo} = Toolchain.find_mojo()

      brand_by_cpu = %{
        "sifive-u74" => "SiFive U74-MC",
        "sifive-p550" => "SiFive P550",
        "sifive-p670" => "SiFive P670",
        "sifive-p870-d" => "SiFive P870-D",
        "sifive-x280" => "SiFive X280",
        "spacemit-x60" => "SpacemiT X60",
        "spacemit-x100" => "SpacemiT X100",
        "tt-ascalon-x" => "Tenstorrent Ascalon-X",
        "xiangshan-kunminghu" => "XiangShan KunMingHu",
        "xt-c920v2" => "T-Head C920v2"
      }

      for {cpu, brand} <- brand_by_cpu do
        {:ok, eff} =
          Toolchain.effective_target(
            mojo,
            [
              "--target-triple",
              "riscv64-unknown-linux-gnu",
              "--target-cpu",
              cpu,
              "--target-abi",
              "lp64d"
            ],
            :cpu
          )

        feats = Hardware.extract_required_cpu_features(eff)
        constraints = Hardware.extract_required_cpu_constraints(eff)

        # Bidirectional profile equivalence: ZERO table-only and ZERO mojo-only differences!
        assert Hardware.riscv64_cpu_profile_requirements(cpu) == {feats, constraints}

        if cpu == "tt-ascalon-x" do
          refute "zvks" in constraints
          refute "zvksed" in constraints
          refute "zvksh" in constraints
        end

        topo = %{
          host: %{os: :linux, arch: :riscv64, brand: brand},
          isa: %{features: feats, raw_extensions: constraints}
        }

        assert Hardware.riscv64_target_cpu_from_topology(topo) == cpu

        # Drop-one SIGILL safety check: dropping any core feature atom (including :zvbb) or
        # leaf constraint (together with any implying bundle/superset) must fall back to generic-rv64.
        for drop_f <- Enum.reject(feats, &(&1 in [:zvkn, :zvknha, :zvbc])) do
          dropped =
            cond do
              drop_f == :zfhmin ->
                topo
                |> put_in([:isa, :features], Enum.reject(feats, &(&1 in [:zfh, :zfhmin])))
                |> put_in([:isa, :raw_extensions], Enum.reject(constraints, &(&1 == "zvfh")))

              drop_f == :rvc ->
                topo
                |> put_in([:isa, :features], List.delete(feats, :rvc))
                |> put_in([:isa, :raw_extensions], Enum.reject(constraints, &(&1 == "zcd")))

              true ->
                put_in(topo, [:isa, :features], List.delete(feats, drop_f))
            end

          assert Hardware.riscv64_target_cpu_from_topology(dropped) == "generic-rv64"
        end

        bundle_names =
          MapSet.new(["zk", "zkn", "zks", "zvkn", "zvknc", "zvkng", "zvks", "zvksc", "zvksg"])

        implied_by_bundles =
          MapSet.new([
            "zbkb",
            "zbkc",
            "zbkx",
            "zknd",
            "zkne",
            "zknh",
            "zkr",
            "zksed",
            "zksh",
            "zvkb",
            "zvkg",
            "zvkned",
            "zvknhb",
            "zvksed",
            "zvksh",
            "zvkt"
          ])

        for drop_c <- Enum.reject(constraints, &MapSet.member?(bundle_names, &1)) do
          next_raw =
            cond do
              drop_c == "zbkc" ->
                Enum.reject(
                  constraints,
                  &(&1 in ["zbc", "zbkc"] or MapSet.member?(bundle_names, &1))
                )

              drop_c == "zvfhmin" ->
                Enum.reject(constraints, &(&1 in ["zvfh", "zvfhmin"]))

              drop_c in ["zvfbfmin", "zfbfmin"] ->
                Enum.reject(constraints, &(&1 in ["zvfbfwma", drop_c]))

              MapSet.member?(implied_by_bundles, drop_c) ->
                Enum.reject(constraints, &(&1 == drop_c or MapSet.member?(bundle_names, &1)))

              true ->
                List.delete(constraints, drop_c)
            end

          next_feats =
            cond do
              drop_c == "zvkb" -> Enum.reject(feats, &(&1 in [:zvbb, :zvkn]))
              MapSet.member?(implied_by_bundles, drop_c) -> List.delete(feats, :zvkn)
              true -> feats
            end

          dropped =
            topo
            |> put_in([:isa, :features], next_feats)
            |> put_in(
              [:isa, :raw_extensions],
              if(drop_c == "zcd", do: ["y" | next_raw], else: next_raw)
            )
            |> then(fn t ->
              if drop_c == "zvl128b", do: put_in(t, [:isa, :vlen_bits], 64), else: t
            end)

          assert Hardware.riscv64_target_cpu_from_topology(dropped) == "generic-rv64"
        end
      end
    end
  end

  describe "Toolchain RISC-V target normalization, ABI, linker resolution, and validation" do
    test "resolves portable defaults, strict triple/ABI checks, and cross-native guards" do
      assert Toolchain.default_aot_target_cpu("riscv64-unknown-linux-gnu") == "generic-rv64"
      assert Toolchain.target_abi([], "riscv64-unknown-linux-gnu") == "lp64d"
      assert Toolchain.target_abi([target_abi: "lp64"], "riscv64-unknown-linux-gnu") == "lp64"
      assert Toolchain.target_abi([target_abi: "lp64f"], "riscv64-unknown-linux-gnu") == "lp64f"

      assert_raise ArgumentError, ~r/unsupported RISC-V :target_abi/, fn ->
        Toolchain.target_abi([target_abi: "lp64q"], "riscv64-unknown-linux-gnu")
      end

      assert Toolchain.default_target_features_for_cpu(
               "riscv64-unknown-linux-gnu",
               "generic-rv64"
             ) == "+m,+a,+f,+d,+c"

      assert Toolchain.default_target_features_for_cpu(
               "riscv64-unknown-linux-gnu",
               "generic-rv64",
               "lp64d"
             ) == "+m,+a,+f,+d,+c"

      assert Toolchain.default_target_features_for_cpu(
               "riscv64-unknown-linux-gnu",
               "generic-rv64",
               "lp64f"
             ) == "+m,+a,+f,+c"

      assert Toolchain.default_target_features_for_cpu(
               "riscv64-unknown-linux-gnu",
               "generic-rv64",
               "lp64"
             ) == "+m,+a,+c"

      assert Toolchain.default_target_features_for_cpu(
               "riscv64-unknown-linux-gnu",
               "generic",
               "lp64"
             ) == "+m,+a,+c"

      assert Toolchain.default_target_features_for_cpu("riscv64-unknown-linux-gnu", "generic") ==
               "+m,+a,+f,+d,+c"

      assert Toolchain.default_target_features_for_cpu("riscv64-unknown-linux-gnu", "sifive-u74") ==
               nil

      assert Toolchain.shared_lib_ext_for_target("riscv64-unknown-linux-gnu") == ".so"
      assert Toolchain.target_triple_arch("riscv64-unknown-linux-gnu") == :riscv64
      assert Toolchain.target_triple_os("riscv64-unknown-linux-gnu") == :linux
      assert Toolchain.target_triple_env("riscv64-unknown-linux-gnu") == :gnu
      assert Toolchain.target_triple_env("riscv64-unknown-linux-musl") == :musl

      # Strict segment parsing rejects nonsense substrings, android, and contradictory gnu-musl.
      assert {:other, "riscv64oops"} == Toolchain.target_triple_arch("riscv64oops-notlinux-gnu")
      assert :other == Toolchain.target_triple_os("riscv64oops-notlinux-gnu")

      assert "riscv64-unknown-linux-gnu" ==
               Toolchain.validate_target_triple!("RISCV64-Unknown-Linux-GNU")

      for bad_triple <- [
            "riscv64oops-notlinux-gnu",
            "riscv64-unknown-linux-android",
            "aarch64-linux-android",
            "riscv64-linux-gnu-musl",
            "riscv64-unknown-linux-musl-gnu"
          ] do
        assert_raise ArgumentError, ~r/invalid or unsupported :target_triple/, fn ->
          Toolchain.validate_target_triple!(bad_triple)
        end
      end

      # Non-string target options raise ArgumentError instead of silently coercing to nil.
      for bad_opts <- [
            [target_triple: 123],
            [target_cpu: :native],
            [target_abi: 42],
            [target_features: [:v]],
            [target_features: false],
            [cross_cc: :ld]
          ] do
        assert_raise ArgumentError, fn ->
          Dynamic.normalize_opts!(bad_opts)
        end
      end

      assert_raise ArgumentError, ~r/invalid :target_features/, fn ->
        AOT.precompile(
          [{RiscvSampleKernels, :fft_1d, [Nx.template({16}, :f32)], [device: :cpu]}],
          output_dir: fresh_temp_dir("dfm_rv_bad_feat"),
          target_features: false
        )
      end

      assert Toolchain.abi_compatible?("linux-riscv64-gnu2.27", "linux-riscv64-gnu2.39")
      assert Toolchain.abi_compatible?("linux-riscv64-gnu2.27", "linux-riscv64-gnu2.27")
      assert Toolchain.abi_compatible?("linux-riscv64-musl", "linux-riscv64-musl")
      refute Toolchain.abi_compatible?("linux-riscv64-gnu2.39", "linux-riscv64-gnu2.27")
      refute Toolchain.abi_compatible?("linux-riscv64-gnu2.27", "linux-aarch64-gnu2.39")
      refute Toolchain.abi_compatible?("linux-riscv64-gnu2.27", "linux-riscv64-musl")

      # Cross-target gnu vs musl detection on Linux hosts (and guaranteed-foreign check on all hosts).
      foreign = guaranteed_foreign_triple()
      assert Toolchain.cross_target?(target_triple: foreign)

      case Toolchain.host_os_arch_abi() do
        "linux-" <> rest ->
          arch = rest |> String.split("-") |> hd()

          if String.contains?(rest, "-gnu") do
            assert Toolchain.cross_target?(target_triple: "#{arch}-unknown-linux-musl")
            refute Toolchain.cross_target?(target_triple: "#{arch}-unknown-linux-gnu")
          else
            assert Toolchain.cross_target?(target_triple: "#{arch}-unknown-linux-gnu")
            refute Toolchain.cross_target?(target_triple: "#{arch}-unknown-linux-musl")
          end

        _ ->
          :ok
      end

      # Cross-native rejection in Toolchain.target_cpu/1, Dynamic, and AOT.precompile/2.
      assert_raise ArgumentError, ~r/cannot be used when cross-compiling/, fn ->
        Toolchain.target_cpu(target_triple: foreign, target_cpu: "native")
      end

      out_dir = fresh_temp_dir("dfm_rv_native_reject")

      assert_raise ArgumentError, ~r/cannot be used when cross-compiling/, fn ->
        AOT.precompile(
          [{RiscvSampleKernels, :fft_1d, [Nx.template({16}, :f32)], [device: :cpu]}],
          output_dir: out_dir,
          target_triple: foreign,
          target_cpu: "native"
        )
      end

      # Host execution APIs reject cross targets early without invoking Mojo.
      assert_raise ArgumentError, ~r/cannot be executed on host/, fn ->
        DarkFlameMaster.jit(&RiscvSampleKernels.gemm_nn/2, target_triple: foreign)
      end

      assert_raise ArgumentError, ~r/cannot be executed on host/, fn ->
        DarkFlameMaster.compile(
          &RiscvSampleKernels.gemm_nn/2,
          [Nx.template({4, 4}, :f32), Nx.template({4, 4}, :f32)],
          target_triple: foreign
        )
      end

      assert {:error, msg} =
               DarkFlameMaster.compile_mojo(
                 "@export(\"f\")\ndef f() abi(\"C\") -> Int32:\n    return 0\n",
                 symbol: "f",
                 target_triple: foreign
               )

      assert msg =~ "cannot be loaded on host"
    end

    test "resolves bundled Mojo lld -flavor gnu, paths with spaces, versioned/raw linkers, and bad quotes" do
      {:ok, mojo} = Toolchain.find_mojo()
      bundled_lld = Toolchain.find_mojo_bundled_lld(mojo)
      assert is_binary(bundled_lld) and File.regular?(bundled_lld)

      assert {:ok, {:lld, ^bundled_lld, ["-flavor", "gnu"], []}} =
               Toolchain.resolve_cross_linker(
                 "riscv64-unknown-linux-gnu",
                 :riscv64,
                 bundled_lld,
                 mojo
               )

      assert {:ok, {:lld, ^bundled_lld, ["-flavor", "gnu"], ["--icf=none"]}} =
               Toolchain.resolve_cross_linker(
                 "riscv64-unknown-linux-gnu",
                 :riscv64,
                 "\"#{bundled_lld}\" --icf=none",
                 mojo
               )

      assert {:ok, {:lld, ^bundled_lld, ["-flavor", "gnu"], ["--icf=none"]}} =
               Toolchain.resolve_cross_linker(
                 "riscv64-unknown-linux-gnu",
                 :riscv64,
                 "\"#{bundled_lld}\" -flavor gnu --icf=none",
                 mojo
               )

      for bad_flavor_cmd <- [
            "\"#{bundled_lld}\" -flavor",
            "\"#{bundled_lld}\" -flavor darwin",
            "\"#{bundled_lld}\" --as-needed -flavor",
            "\"#{bundled_lld}\" --as-needed -flavor gnu",
            "\"#{bundled_lld}\" -flavor gnu -flavor",
            "\"#{bundled_lld}\" -flavor gnu -flavor gnu",
            "\"#{bundled_lld}\" -flavor=gnu"
          ] do
        assert {:error, _} =
                 Toolchain.resolve_cross_linker(
                   "riscv64-unknown-linux-gnu",
                   :riscv64,
                   bad_flavor_cmd,
                   mojo
                 )
      end

      # Unbalanced quotes return {:error, _} instead of raising RuntimeError.
      assert {:error, quote_err} =
               Toolchain.resolve_cross_linker(
                 "riscv64-unknown-linux-gnu",
                 :riscv64,
                 "\"unclosed",
                 mojo
               )

      assert quote_err =~ "invalid :cross_cc"

      # Executable paths containing spaces and versioned/raw linker basenames classify cleanly.
      spaced_dir = Path.join(fresh_temp_dir("dfm_rv_linker_dir"), "Tool Chains")
      File.mkdir_p!(spaced_dir)

      for {name, expected_tag} <- [
            {"ld.lld", :lld},
            {"ld.lld-18", :lld},
            {"riscv64-linux-gnu-ld", :lld},
            {"mold", :lld},
            {"riscv64-linux-gnu-gcc", :cc}
          ] do
        fake_bin = Path.join(spaced_dir, name)
        File.write!(fake_bin, "#!/bin/sh\nexit 0\n")
        File.chmod!(fake_bin, 0o755)

        {:ok, resolved} =
          Toolchain.resolve_cross_linker("riscv64-unknown-linux-gnu", :riscv64, fake_bin, mojo)

        assert elem(resolved, 0) == expected_tag
        assert elem(resolved, 1) == fake_bin

        # Non-bare-lld drivers must reject any -flavor argument.
        assert {:error, _} =
                 Toolchain.resolve_cross_linker(
                   "riscv64-unknown-linux-gnu",
                   :riscv64,
                   "\"#{fake_bin}\" -flavor gnu",
                   mojo
                 )
      end

      # compile_opts_key isolates distinct :cross_cc configurations.
      k1 =
        Toolchain.compile_opts_key(
          target_triple: "riscv64-unknown-linux-gnu",
          cross_cc: bundled_lld
        )

      k2 =
        Toolchain.compile_opts_key(
          target_triple: "riscv64-unknown-linux-gnu",
          cross_cc: "\"#{bundled_lld}\" --icf=none"
        )

      assert k1 != k2
    end

    test "routes standalone GEMM for riscv64 and cross targets without regressing host codegen" do
      a = Nx.template({32, 32}, :f32)
      b = Nx.template({32, 32}, :f32)
      {graph, _} = Dynamic.build_graph(&RiscvSampleKernels.gemm_nn/2, [a, b], device: :cpu)

      if Toolchain.target_arch_for_opts([]) != :riscv64 do
        assert Codegen.CPU.needs_cpu_ctx?(graph, device: :cpu)
        host_src = Codegen.generate(graph, device: :cpu)
        assert host_src =~ "from linalg.matmul import matmul"
        assert host_src =~ "var _cpu_ctx = Pointer[_DfmCpuCtx, MutAnyOrigin]"
        refute host_src =~ "_dfm_cpu_standalone_gemm["
      end

      # Both riscv64 and non-riscv64 Linux cross targets route to standalone zero-KGEN GEMM.
      for triple <- Enum.uniq(["riscv64-unknown-linux-gnu", guaranteed_foreign_triple()]) do
        cross_opts = [device: :cpu, target_triple: triple]
        refute Codegen.CPU.needs_cpu_ctx?(graph, cross_opts)
        cross_src = Codegen.generate(graph, cross_opts)
        assert cross_src =~ "_dfm_cpu_standalone_gemm["
        refute cross_src =~ "from linalg.matmul"
        refute cross_src =~ "DeviceContext"
        refute cross_src =~ "List["
      end
    end
  end

  describe "Standalone zero-KGEN blocked GEMM/BMM/Conv2D and half-float builtins on host CPU" do
    test "matches Nx.BinaryBackend across shapes, 0-dims, BMM TN/TT, half fused epilogues, and Conv2D fast paths" do
      key = Nx.Random.key(1337)
      {a32, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {37, 71}, type: :f32)
      {b32, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {71, 69}, type: :f32)
      {b32_t, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {69, 71}, type: :f32)
      {a32_t, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {71, 37}, type: :f32)
      {bias32, key} = Nx.Random.uniform(key, -0.5, 0.5, shape: {69}, type: :f32)
      {w2_32, key} = Nx.Random.uniform(key, -0.5, 0.5, shape: {69, 17}, type: :f32)

      # 1. NN, NT, TN, TT dense GEMM (non-multiple dimensions)
      for {fun, args} <- [
            {&RiscvSampleKernels.gemm_nn/2, [a32, b32]},
            {&RiscvSampleKernels.gemm_nt/2, [a32, b32_t]},
            {&RiscvSampleKernels.gemm_tn/2, [a32_t, b32]},
            {&RiscvSampleKernels.gemm_tt/2, [a32_t, b32_t]}
          ] do
        got = DarkFlameMaster.jit_apply(fun, args, device: :cpu, standalone_gemm: true)
        exp = Nx.Defn.jit_apply(fun, args)
        assert_close(got, exp, 1.0e-4)
      end

      # 2. Skinny M=1, N=1, K=1, and 0-dimension GEMM/BMM shapes
      {m1_a, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {1, 131}, type: :f32)
      {m1_b, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {131, 193}, type: :f32)
      {n1_a, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {131, 73}, type: :f32)
      {n1_b, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {73, 1}, type: :f32)
      {k1_a, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {65, 1}, type: :f32)
      {k1_b, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {1, 71}, type: :f32)

      for {a, b} <- [{m1_a, m1_b}, {n1_a, n1_b}, {k1_a, k1_b}] do
        assert_close(
          DarkFlameMaster.jit_apply(&RiscvSampleKernels.gemm_nn/2, [a, b],
            device: :cpu,
            standalone_gemm: true
          ),
          Nx.Defn.jit_apply(&RiscvSampleKernels.gemm_nn/2, [a, b]),
          1.0e-4
        )
      end

      # Zero-K, zero-M, zero-N GEMM and zero-K BMM return exact zeros.
      zk_got =
        DarkFlameMaster.jit_apply(
          &RiscvSampleKernels.gemm_nn/2,
          [Nx.broadcast(1.0, {5, 0}), Nx.broadcast(1.0, {0, 7})],
          device: :cpu,
          standalone_gemm: true
        )

      assert Nx.shape(zk_got) == {5, 7}
      assert Nx.to_flat_list(zk_got) == List.duplicate(0.0, 35)

      zm_got =
        DarkFlameMaster.jit_apply(
          &RiscvSampleKernels.gemm_nn/2,
          [Nx.broadcast(1.0, {0, 4}), Nx.broadcast(1.0, {4, 6})],
          device: :cpu,
          standalone_gemm: true
        )

      assert Nx.shape(zm_got) == {0, 6}

      zn_got =
        DarkFlameMaster.jit_apply(
          &RiscvSampleKernels.gemm_nn/2,
          [Nx.broadcast(1.0, {4, 5}), Nx.broadcast(1.0, {5, 0})],
          device: :cpu,
          standalone_gemm: true
        )

      assert Nx.shape(zn_got) == {4, 0}

      zb_got =
        DarkFlameMaster.jit_apply(
          &RiscvSampleKernels.bmm_nn/2,
          [Nx.broadcast(1.0, {3, 4, 0}), Nx.broadcast(1.0, {3, 0, 5})],
          device: :cpu,
          standalone_gemm: true
        )

      assert Nx.shape(zb_got) == {3, 4, 5}
      assert Nx.to_flat_list(zb_got) == List.duplicate(0.0, 60)

      # Symbolic positive :k standalone GEMM & BMM execution (k >= 1: k=1 and k=37/73) plus
      # direct helper-level runtime k=0 zeroing verification against pre-poisoned (42.0) output
      # buffers inside `_dfm_cpu_standalone_gemm` and `_dfm_cpu_standalone_bmm`.
      dyn_gemm_tmpls = [
        DarkFlameMaster.dyn({5, :k}, :f32),
        DarkFlameMaster.dyn({:k, 7}, :f32)
      ]

      dyn_gemm_src =
        DarkFlameMaster.to_mojo(&RiscvSampleKernels.gemm_nn/2, dyn_gemm_tmpls,
          device: :cpu,
          standalone_gemm: true
        )

      assert dyn_gemm_src =~ "_dfm_cpu_standalone_gemm["

      dyn_gemm_fn =
        DarkFlameMaster.compile(&RiscvSampleKernels.gemm_nn/2, dyn_gemm_tmpls,
          device: :cpu,
          standalone_gemm: true
        )

      for k_val <- [1, 73] do
        {da, _} =
          Nx.Random.uniform(Nx.Random.key(k_val), -1.0, 1.0, shape: {5, k_val}, type: :f32)

        {db, _} =
          Nx.Random.uniform(Nx.Random.key(k_val + 100), -1.0, 1.0, shape: {k_val, 7}, type: :f32)

        assert_close(
          dyn_gemm_fn.(da, db),
          Nx.Defn.jit_apply(&RiscvSampleKernels.gemm_nn/2, [da, db]),
          1.0e-4
        )
      end

      dyn_bmm_tmpls = [
        DarkFlameMaster.dyn({3, 4, :k}, :f32),
        DarkFlameMaster.dyn({3, :k, 5}, :f32)
      ]

      dyn_bmm_fn =
        DarkFlameMaster.compile(&RiscvSampleKernels.bmm_nn/2, dyn_bmm_tmpls,
          device: :cpu,
          standalone_gemm: true
        )

      for k_val <- [1, 37] do
        {dba, _} =
          Nx.Random.uniform(Nx.Random.key(k_val + 200), -1.0, 1.0,
            shape: {3, 4, k_val},
            type: :f32
          )

        {dbb, _} =
          Nx.Random.uniform(Nx.Random.key(k_val + 300), -1.0, 1.0,
            shape: {3, k_val, 5},
            type: :f32
          )

        assert_close(
          dyn_bmm_fn.(dba, dbb),
          Nx.Defn.jit_apply(&RiscvSampleKernels.bmm_nn/2, [dba, dbb]),
          1.0e-4
        )
      end

      k0_harness =
        dyn_gemm_src <>
          """

          @export("dfm_test_k0_standalone")
          def dfm_test_k0_standalone(
              inputs: Pointer[UInt64, MutAnyOrigin],
              outputs: Pointer[UInt64, MutAnyOrigin],
              cpu_ctx_addr: UInt64,
              dims_ptr: Pointer[Int64, MutAnyOrigin],
              num_dims: Int64,
          ) abi("C") -> c_int:
              _ = inputs
              _ = cpu_ctx_addr
              _ = dims_ptr
              _ = num_dims
              var g_out = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(outputs[unsafe_offset=0]))
              var b_out = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(outputs[unsafe_offset=1]))
              for i in range(35):
                  g_out[unsafe_offset=i] = Float32(42.0)
              for i in range(60):
                  b_out[unsafe_offset=i] = Float32(42.0)
              var dummy = stack_allocation[1, Float32]().unsafe_origin_cast[MutAnyOrigin]()
              _dfm_cpu_standalone_gemm[DType.float32, False](dummy, dummy, g_out, 5, 7, 0, 1, 0, 0)
              _dfm_cpu_standalone_bmm[DType.float32, False](dummy, dummy, b_out, 3, 4, 5, 0, 1, 0, 0)
              return 0
          """

      {:ok, k0_kernel} =
        DarkFlameMaster.compile_mojo(k0_harness, symbol: "dfm_test_k0_standalone")

      {:ok, [g_bin, b_bin]} =
        DarkFlameMaster.Kernel.invoke(k0_kernel, [], [35 * 4, 60 * 4])

      assert for(<<v::float-little-32 <- g_bin>>, do: v) == List.duplicate(0.0, 35)
      assert for(<<v::float-little-32 <- b_bin>>, do: v) == List.duplicate(0.0, 60)

      # 3. f64, f16, bf16 GEMM + f16/bf16 fused epilogues
      assert_close(
        DarkFlameMaster.jit_apply(
          &RiscvSampleKernels.gemm_nn/2,
          [Nx.as_type(a32, :f64), Nx.as_type(b32, :f64)],
          device: :cpu,
          standalone_gemm: true
        ),
        Nx.Defn.jit_apply(
          &RiscvSampleKernels.gemm_nn/2,
          [Nx.as_type(a32, :f64), Nx.as_type(b32, :f64)]
        ),
        1.0e-11
      )

      for {dt, tol} <- [{:f16, 2.0e-2}, {:bf16, 1.5e-1}] do
        a_h = Nx.as_type(a32, dt)
        b_h = Nx.as_type(b32, dt)
        bias_h = Nx.as_type(bias32, dt)

        assert_close(
          DarkFlameMaster.jit_apply(&RiscvSampleKernels.gemm_nn/2, [a_h, b_h],
            device: :cpu,
            standalone_gemm: true
          ),
          Nx.Defn.jit_apply(&RiscvSampleKernels.gemm_nn/2, [a_h, b_h]),
          tol
        )

        assert_close(
          DarkFlameMaster.jit_apply(
            &RiscvSampleKernels.mlp_fused_half/3,
            [a_h, b_h, bias_h],
            device: :cpu,
            standalone_gemm: true,
            fuse_matmul_epilogue: true
          ),
          Nx.Defn.jit_apply(&RiscvSampleKernels.mlp_fused_half/3, [a_h, b_h, bias_h]),
          tol
        )
      end

      # 4. Fused bias + SiLU epilogue f32 MLP
      assert_close(
        DarkFlameMaster.jit_apply(
          &RiscvSampleKernels.mlp_f32/4,
          [a32, b32, bias32, w2_32],
          device: :cpu,
          standalone_gemm: true,
          fuse_matmul_epilogue: true
        ),
        Nx.Defn.jit_apply(&RiscvSampleKernels.mlp_f32/4, [a32, b32, bias32, w2_32]),
        1.0e-4
      )

      # 5. Batched GEMM across ALL four transpose modes (NN, NT, TN, TT)
      {ba, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {5, 19, 37}, type: :f32)
      {ba_t, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {5, 37, 19}, type: :f32)
      {bb, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {5, 37, 29}, type: :f32)
      {bb_t, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {5, 29, 37}, type: :f32)

      for {fun, args} <- [
            {&RiscvSampleKernels.bmm_nn/2, [ba, bb]},
            {&RiscvSampleKernels.bmm_nt/2, [ba, bb_t]},
            {&RiscvSampleKernels.bmm_tn/2, [ba_t, bb]},
            {&RiscvSampleKernels.bmm_tt/2, [ba_t, bb_t]}
          ] do
        assert_close(
          DarkFlameMaster.jit_apply(fun, args, device: :cpu, standalone_gemm: true),
          Nx.Defn.jit_apply(fun, args),
          1.0e-4
        )
      end

      # 6. Conv2D forward and backward above the 32,768 standalone GEMM threshold
      #    (co * kd * p = 8 * 72 * 144 = 82,944 >= 32,768) plus stride=2 dx_col2im.
      {cx, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {2, 8, 12, 12}, type: :f32)
      {ck, _key} = Nx.Random.uniform(key, -0.5, 0.5, shape: {8, 8, 3, 3}, type: :f32)

      conv_src =
        DarkFlameMaster.to_mojo(&RiscvSampleKernels.conv_same/2, [cx, ck],
          device: :cpu,
          standalone_gemm: true
        )

      assert conv_src =~ "im2col"
      assert conv_src =~ "_dfm_cpu_standalone_gemm["

      assert_close(
        DarkFlameMaster.jit_apply(&RiscvSampleKernels.conv_same/2, [cx, ck],
          device: :cpu,
          standalone_gemm: true
        ),
        Nx.Defn.jit_apply(&RiscvSampleKernels.conv_same/2, [cx, ck]),
        1.0e-4
      )

      grad_fn = fn x, k ->
        Nx.Defn.grad({x, k}, fn {xx, kk} -> RiscvSampleKernels.conv_loss(xx, kk) end)
      end

      {dx_got, dk_got} =
        DarkFlameMaster.jit_apply(grad_fn, [cx, ck], device: :cpu, standalone_gemm: true)

      {dx_exp, dk_exp} = Nx.Defn.jit_apply(grad_fn, [cx, ck])
      assert_close(dx_got, dx_exp, 1.0e-3)
      assert_close(dk_got, dk_exp, 1.0e-3)

      # Strided Conv2D backward exercises dx_col2im + standalone GEMM.
      strided_grad_fn = fn x, k ->
        Nx.Defn.grad({x, k}, fn {xx, kk} -> RiscvSampleKernels.conv_strided_loss(xx, kk) end)
      end

      strided_src =
        DarkFlameMaster.to_mojo(strided_grad_fn, [cx, ck], device: :cpu, standalone_gemm: true)

      assert strided_src =~ "col2im"
      assert strided_src =~ "_dfm_cpu_standalone_gemm["

      {sdx_got, sdk_got} =
        DarkFlameMaster.jit_apply(strided_grad_fn, [cx, ck], device: :cpu, standalone_gemm: true)

      {sdx_exp, sdk_exp} = Nx.Defn.jit_apply(strided_grad_fn, [cx, ck])
      assert_close(sdx_got, sdx_exp, 1.0e-3)
      assert_close(sdk_got, sdk_exp, 1.0e-3)

      # 7. Verify standalone host AOT produces zero-Modular-runtime binary
      out_dir = fresh_temp_dir("dfm_host_standalone_gemm")

      {:ok, summary} =
        AOT.precompile(
          [
            {RiscvSampleKernels, :gemm_nn,
             [Nx.template({32, 32}, :f32), Nx.template({32, 32}, :f32)], [device: :cpu]}
          ],
          output_dir: out_dir,
          standalone_gemm: true
        )

      assert summary.compiled == 1
      manifest = Toolchain.read_manifest(out_dir)
      assert manifest.runtime_required == false
      assert Toolchain.standalone_shared_lib?(hd(summary.artifacts).path)

      # Target host loading a standalone-only precompiled bundle without passing
      # standalone_gemm: true (and with Mojo disabled!) must still hit the manifest.
      {h_a, _} = Nx.Random.uniform(Nx.Random.key(4242), -1.0, 1.0, shape: {32, 32}, type: :f32)
      {h_b, _} = Nx.Random.uniform(Nx.Random.key(4243), -1.0, 1.0, shape: {32, 32}, type: :f32)

      precomp_got =
        DarkFlameMaster.jit_apply(&RiscvSampleKernels.gemm_nn/2, [h_a, h_b],
          device: :cpu,
          precompiled_dir: out_dir,
          mojo_path: :disabled
        )

      precomp_exp = Nx.Defn.jit_apply(&RiscvSampleKernels.gemm_nn/2, [h_a, h_b])
      assert_close(precomp_got, precomp_exp, 1.0e-4)
    end

    test "verifies RV64 soft-half builtins IEEE-754 RNE corners and RISC-V psABI 16-bit NaN-boxing" do
      # Compile the exact RV64 builtin Mojo source on the host CPU with a small test harness
      # calling all 6 functions via renamed internal symbols (avoiding host libcompiler_rt collisions).
      renamed =
        Toolchain.rv64_half_builtins_mojo_source()
        |> String.replace("__extendhfsf2", "_dfm_test_extendhfsf2")
        |> String.replace("__extendhfdf2", "_dfm_test_extendhfdf2")
        |> String.replace("__truncsfhf2", "_dfm_test_truncsfhf2")
        |> String.replace("__truncsfbf2", "_dfm_test_truncsfbf2")
        |> String.replace("__truncdfhf2", "_dfm_test_truncdfhf2")
        |> String.replace("__truncdfbf2", "_dfm_test_truncdfbf2")

      harness =
        renamed <>
          """

          from std.ffi import c_int

          @export("dfm_test_half_builtins")
          def dfm_test_half_builtins(
              inputs: Pointer[UInt64, MutAnyOrigin],
              outputs: Pointer[UInt64, MutAnyOrigin],
              cpu_ctx_addr: UInt64,
              dims_ptr: Pointer[Int64, MutAnyOrigin],
              num_dims: Int64,
          ) abi("C") -> c_int:
              _ = cpu_ctx_addr
              _ = dims_ptr
              _ = num_dims
              var in_u32 = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=Int(inputs[unsafe_offset=0]))
              var in_u64 = Pointer[UInt64, MutAnyOrigin](unsafe_from_address=Int(inputs[unsafe_offset=1]))
              var out_u32 = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=Int(outputs[unsafe_offset=0]))
              var out_u64 = Pointer[UInt64, MutAnyOrigin](unsafe_from_address=Int(outputs[unsafe_offset=1]))

              # out_u32[0..9]: _dfm_test_truncsfhf2
              for i in range(10):
                  var r = _dfm_test_truncsfhf2(bitcast[DType.float32](in_u32[unsafe_offset=i]))
                  out_u32[unsafe_offset=i] = bitcast[DType.uint32](r)

              # out_u32[10..13]: _dfm_test_truncsfbf2
              for i in range(4):
                  var r = _dfm_test_truncsfbf2(bitcast[DType.float32](in_u32[unsafe_offset=10 + i]))
                  out_u32[unsafe_offset=10 + i] = bitcast[DType.uint32](r)

              # out_u32[14..19]: _dfm_test_extendhfsf2
              for i in range(6):
                  var r = _dfm_test_extendhfsf2(bitcast[DType.float32](in_u32[unsafe_offset=14 + i]))
                  out_u32[unsafe_offset=14 + i] = bitcast[DType.uint32](r)

              # out_u32[20..23]: _dfm_test_truncdfhf2; out_u32[24..27]: _dfm_test_truncdfbf2
              for i in range(4):
                  var d = bitcast[DType.float64](in_u64[unsafe_offset=i])
                  out_u32[unsafe_offset=20 + i] = bitcast[DType.uint32](_dfm_test_truncdfhf2(d))
                  out_u32[unsafe_offset=24 + i] = bitcast[DType.uint32](_dfm_test_truncdfbf2(d))

              # out_u64[0..5]: _dfm_test_extendhfdf2
              for i in range(6):
                  var d = _dfm_test_extendhfdf2(bitcast[DType.float32](in_u32[unsafe_offset=14 + i]))
                  out_u64[unsafe_offset=i] = bitcast[DType.uint64](d)

              return 0
          """

      {:ok, kernel} =
        DarkFlameMaster.compile_mojo(harness, symbol: "dfm_test_half_builtins")

      # f32 inputs for truncsfhf2 (10):
      # 0: +0.0 (0x00000000) -> 0xFFFF0000
      # 1: -0.0 (0x80000000) -> 0xFFFF8000
      # 2: 1.0 + 0.5 ULP_f16 (0x3F801000) tie-to-even -> 1.0 (0xFFFF3C00)
      # 3: 1.0 + 1.5 ULP_f16 (0x3F803000) tie-to-even -> 1.0 + 2 ULP (0xFFFF3C02)
      # 4: min f16 subnormal 2^-24 (0x33800000) -> 0xFFFF0001
      # 5: 1 ULP_f32 below exact subnormal->normal midpoint (0x387FDFFF) -> max subnormal 0xFFFF03FF
      # 6: exact f16 max subnormal + 0.5 ULP_subnormal (0x387FE000) tie-to-even -> min normal 0xFFFF0400
      # 7: 1 ULP_f32 above exact subnormal->normal midpoint (0x387FE001) -> min normal 0xFFFF0400
      # 8: overflow 65520.0 (0x477FF000) -> +Inf (0xFFFF7C00)
      # 9: negative qNaN with payload (0xFFC02000) -> 0xFFFFFE01
      trunc_sfhf_in = [
        0x00000000,
        0x80000000,
        0x3F801000,
        0x3F803000,
        0x33800000,
        0x387FDFFF,
        0x387FE000,
        0x387FE001,
        0x477FF000,
        0xFFC02000
      ]

      # f32 inputs for truncsfbf2 (4):
      # 0: 1.0 + 0.5 ULP_bf16 (0x3F808000) tie-to-even -> 0xFFFF3F80
      # 1: 1.0 + 1.5 ULP_bf16 (0x3F818000) tie-to-even -> 0xFFFF3F82
      # 2: -0.0 (0x80000000) -> 0xFFFF8000
      # 3: sNaN (0x7F800001) -> qNaN (0xFFFF7FC0)
      trunc_sfbf_in = [0x3F808000, 0x3F818000, 0x80000000, 0x7F800001]

      # f16 inputs (NaN-boxed in upper 16 bits) for extendhfsf2 & extendhfdf2 (6):
      # 0: -0.0 (0xFFFF8000)
      # 1: min subnormal 2^-24 (0xFFFF0001)
      # 2: normal +1.5 (0xFFFF3E00)
      # 3: max finite negative normal -65504.0 (0xFFFFFBFF)
      # 4: +Inf (0xFFFF7C00)
      # 5: -qNaN with payload 0x001 (0xFFFFFE01)
      ext_hf_in = [0xFFFF8000, 0xFFFF0001, 0xFFFF3E00, 0xFFFFFBFF, 0xFFFF7C00, 0xFFFFFE01]

      # f64 inputs for truncdfhf2 & truncdfbf2 (4):
      # 0: 1.0 + 0.5 ULP_f16 (0x3FF0020000000000) -> hf 0xFFFF3C00, bf 0xFFFF3F80
      # 1: 1.0 + 0.5 ULP_f16 + 1 ULP_f64 (0x3FF0020000000001) -> hf 0xFFFF3C01 (no double-rounding!)
      # 2: -65520.0 (0xC0EFFE0000000000) -> hf -Inf 0xFFFFFC00, bf -65536 0xFFFFC780
      # 3: -0.0 (0x8000000000000000) -> hf 0xFFFF8000, bf 0xFFFF8000
      <<neg_65520_f64::little-64>> = <<-65520.0::float-little-64>>

      f64_in = [
        0x3FF0020000000000,
        0x3FF0020000000001,
        neg_65520_f64,
        0x8000000000000000
      ]

      in_u32_bin =
        for v <- trunc_sfhf_in ++ trunc_sfbf_in ++ ext_hf_in, into: <<>>, do: <<v::little-32>>

      in_u64_bin = for v <- f64_in, into: <<>>, do: <<v::little-64>>

      {:ok, [out_u32_bin, out_u64_bin]} =
        DarkFlameMaster.Kernel.invoke(kernel, [in_u32_bin, in_u64_bin], [28 * 4, 6 * 8])

      out_u32 = for <<v::little-32 <- out_u32_bin>>, do: v
      out_u64 = for <<v::little-64 <- out_u64_bin>>, do: v

      # Check truncsfhf2 (all 10 must be 16-bit NaN-boxed with 0xFFFF0000!)
      assert Enum.slice(out_u32, 0, 10) == [
               0xFFFF0000,
               0xFFFF8000,
               0xFFFF3C00,
               0xFFFF3C02,
               0xFFFF0001,
               0xFFFF03FF,
               0xFFFF0400,
               0xFFFF0400,
               0xFFFF7C00,
               0xFFFFFE01
             ]

      # Check truncsfbf2 (all 4 NaN-boxed)
      assert Enum.slice(out_u32, 10, 4) == [
               0xFFFF3F80,
               0xFFFF3F82,
               0xFFFF8000,
               0xFFFF7FC0
             ]

      # Check extendhfsf2 (including normal +1.5 and -65504.0!)
      assert Enum.slice(out_u32, 14, 6) == [
               0x80000000,
               0x33800000,
               0x3FC00000,
               0xC77FE000,
               0x7F800000,
               0xFFC02000
             ]

      # Check truncdfhf2 (note double-rounding resistance on index 1 and NaN-boxing!)
      assert Enum.slice(out_u32, 20, 4) == [
               0xFFFF3C00,
               0xFFFF3C01,
               0xFFFFFC00,
               0xFFFF8000
             ]

      # Check truncdfbf2 (NaN-boxed)
      assert Enum.slice(out_u32, 24, 4) == [
               0xFFFF3F80,
               0xFFFF3F80,
               0xFFFFC780,
               0xFFFF8000
             ]

      # Check extendhfdf2 (including normal +1.5, -65504.0, and NaN sign & payload preservation!)
      assert out_u64 == [
               0x8000000000000000,
               0x3E70000000000000,
               0x3FF8000000000000,
               0xC0EFFC0000000000,
               0x7FF0000000000000,
               0xFFF8040000000000
             ]
    end
  end

  describe "Cross-AOT riscv64-unknown-linux-gnu ELF64, sibling lld, cache, overrides, and manifest" do
    test "precompiles sifive-u74, spacemit-x60, generic-rv64, and non-riscv64 via Mojo sibling lld -flavor gnu" do
      {:ok, mojo} = Toolchain.find_mojo()
      bundled_lld = Toolchain.find_mojo_bundled_lld(mojo)
      assert is_binary(bundled_lld)

      {w_f16, _} = Nx.Random.uniform(Nx.Random.key(99), -1.0, 1.0, shape: {64, 128}, type: :f16)
      qw = Quantization.quantize(w_f16, bits: 4, group_size: 64)

      specs = [
        {RiscvSampleKernels, :elem_softmax_rmsnorm,
         [Nx.template({16, 64}, :f32), Nx.template({64}, :f32)], [device: :cpu]},
        {RiscvSampleKernels, :mlp_f32,
         [
           Nx.template({32, 64}, :f32),
           Nx.template({64, 128}, :f32),
           Nx.template({128}, :f32),
           Nx.template({128, 64}, :f32)
         ], [device: :cpu, fuse_matmul_epilogue: true]},
        {RiscvSampleKernels, :gemm_nn, [Nx.template({32, 32}, :f64), Nx.template({32, 32}, :f64)],
         [device: :cpu]},
        {RiscvSampleKernels, :gemm_nn, [Nx.template({32, 32}, :f16), Nx.template({32, 32}, :f16)],
         [device: :cpu]},
        {RiscvSampleKernels, :gemm_nn,
         [Nx.template({32, 32}, :bf16), Nx.template({32, 32}, :bf16)], [device: :cpu]},
        {RiscvSampleKernels, :w4_matmul, [Nx.template({1, 128}, :f16), qw], [device: :cpu]},
        {RiscvSampleKernels, :fft_1d, [Nx.template({128}, :f32)], [device: :cpu]},
        {RiscvSampleKernels, :cholesky_op, [Nx.template({16, 16}, :f32)], [device: :cpu]},
        {RiscvSampleKernels, :qr_op, [Nx.template({16, 16}, :f32)], [device: :cpu]},
        {RiscvSampleKernels, :svd_op, [Nx.template({16, 16}, :f32)], [device: :cpu]}
      ]

      objdump = find_tool(["llvm-objdump", "riscv64-linux-gnu-objdump"])
      readelf = find_tool(["llvm-readelf", "readelf"])

      # 1. sifive-u74 explicitly using Mojo's bundled sibling lld (-flavor gnu)
      u74_dir = fresh_temp_dir("dfm_rv_u74_aot")
      u74_triple = cross_riscv_triple()
      u74_env = Toolchain.target_triple_env(u74_triple)

      {:ok, u74_summary} =
        AOT.precompile(specs,
          output_dir: u74_dir,
          target_triple: u74_triple,
          target_cpu: "sifive-u74",
          target_abi: "lp64d",
          cross_cc: bundled_lld
        )

      assert u74_summary.compiled == length(specs)
      assert u74_summary.cached == 0

      # Warm cache hit on repeat precompile (keeps strict undef verification active)
      {:ok, u74_warm} =
        AOT.precompile(specs,
          output_dir: u74_dir,
          target_triple: u74_triple,
          target_cpu: "sifive-u74",
          target_abi: "lp64d",
          cross_cc: bundled_lld
        )

      assert u74_warm.compiled == 0
      assert u74_warm.cached == length(specs)

      # Warm-cache strict-undef negative check (portable across all hosts via cross_riscv_triple()):
      # tampering with a cached cross .so (inserting an unexpected undefined symbol) must be caught
      # on repeat precompile and force a clean rebuild rather than silently trusting the cached binary.
      tamper_triple = cross_riscv_triple()
      tamper_env = Toolchain.target_triple_env(tamper_triple)
      tamper_dir = fresh_temp_dir("dfm_rv_tamper_cache")
      tamper_specs = [{RiscvSampleKernels, :fft_1d, [Nx.template({32}, :f32)], [device: :cpu]}]

      {:ok, tamper_init} =
        AOT.precompile(tamper_specs,
          output_dir: tamper_dir,
          target_triple: tamper_triple,
          target_cpu: "sifive-u74",
          target_abi: "lp64d",
          cross_cc: bundled_lld
        )

      assert tamper_init.compiled == 1
      [tamper_art] = tamper_init.artifacts
      File.chmod!(tamper_art.path, 0o644)

      tamper_needed =
        if tamper_env == :musl, do: ["libc.musl-riscv64.so.1"], else: ["libc.so.6"]

      File.write!(
        tamper_art.path,
        build_synthetic_elf64(
          e_machine: 243,
          e_flags: 0x4,
          needed: tamper_needed,
          undef_syms: [{"rogue_unexpected_sym", 1}],
          riscv_attrs_bins: [
            build_riscv_attrs_blob(<<5, "rv64i2p1_m2p0_a2p1_f2p2_d2p2_c2p0", 0>>)
          ]
        )
      )

      {:ok, tamper_rebuilt} =
        AOT.precompile(tamper_specs,
          output_dir: tamper_dir,
          target_triple: tamper_triple,
          target_cpu: "sifive-u74",
          target_abi: "lp64d",
          cross_cc: bundled_lld
        )

      assert tamper_rebuilt.compiled == 1
      assert tamper_rebuilt.cached == 0

      assert :ok ==
               Toolchain.verify_elf64_standalone_binary(tamper_art.path,
                 expected_arch: :riscv64,
                 expected_abi: "lp64d",
                 expected_libc_env: tamper_env,
                 strict_undef_allowlist: true,
                 require_riscv_attributes: true
               )

      u74_manifest = Toolchain.read_manifest(u74_dir)
      assert u74_manifest.version == 2
      assert u74_manifest.runtime_required == false

      if u74_env == :musl do
        assert u74_manifest.os_arch_abi == "linux-riscv64-musl"
        assert Toolchain.abi_compatible?(u74_manifest.os_arch_abi, "linux-riscv64-musl")
      else
        assert String.starts_with?(u74_manifest.os_arch_abi, "linux-riscv64-gnu")
        assert Toolchain.abi_compatible?(u74_manifest.os_arch_abi, "linux-riscv64-gnu2.39")
      end

      refute Map.has_key?(u74_manifest, :runtime_sha256)
      assert Enum.all?(Map.values(u74_manifest.target_meta), &(&1.standalone == true))

      assert Enum.all?(
               Map.values(u74_manifest.target_meta),
               &(&1.required_cpu_constraints == ["zcd"])
             )

      for art <- u74_summary.artifacts do
        assert String.ends_with?(art.path, ".so")

        assert :ok ==
                 Toolchain.verify_elf64_standalone_binary(art.path,
                   expected_arch: :riscv64,
                   expected_abi: "lp64d",
                   expected_libc_env: u74_env,
                   strict_undef_allowlist: true
                 )

        # Tool-free .riscv.attributes ground-truth ISA check (works on minimal CI images without objdump).
        assert {:ok, u74_arch} = Toolchain.extract_elf64_riscv_arch_string(art.path)
        assert String.starts_with?(u74_arch, "rv64i")
        refute u74_arch =~ "_v1p0"
        refute u74_arch =~ "_zve"

        assert {:error, _} =
                 Toolchain.verify_elf64_standalone_binary(art.path, expected_arch: :aarch64)

        assert {:error, _} =
                 Toolchain.verify_elf64_standalone_binary(art.path,
                   expected_arch: :riscv64,
                   expected_abi: "lp64"
                 )

        if readelf do
          {hdr, 0} = System.cmd(readelf, ["-h", "-d", "-l", art.path], stderr_to_stdout: true)
          assert hdr =~ "RISC-V"
          assert hdr =~ "double-float ABI"
          assert hdr =~ "0x10000"
          refute hdr =~ "KGEN"
          refute hdr =~ "AsyncRT"
        end

        if objdump do
          {dis, 0} = System.cmd(objdump, ["-d", art.path], stderr_to_stdout: true)

          refute Regex.match?(~r/\t(?:vseti?vli|vle\d+\.v|vse\d+\.v|vfmacc\.|vfmadd\.)/, dis),
                 "sifive-u74 binary #{art.label} unexpectedly emitted RVV instructions"
        end
      end

      if objdump do
        mlp_art = Enum.find(u74_summary.artifacts, &(&1.label =~ "mlp_f32"))
        {dis_mlp, 0} = System.cmd(objdump, ["-d", mlp_art.path], stderr_to_stdout: true)
        assert dis_mlp =~ "fmadd.s"
      end

      # 2. spacemit-x60 (native RVV 1.0 + VLEN=256/zvfh/xsmtvdot constraints recorded in manifest)
      x60_dir = fresh_temp_dir("dfm_rv_x60_aot")

      {:ok, x60_summary} =
        AOT.precompile(
          [
            {RiscvSampleKernels, :mlp_f32,
             [
               Nx.template({32, 64}, :f32),
               Nx.template({64, 128}, :f32),
               Nx.template({128}, :f32),
               Nx.template({128, 64}, :f32)
             ], [device: :cpu, fuse_matmul_epilogue: true]}
          ],
          output_dir: x60_dir,
          target_triple: u74_triple,
          target_cpu: "spacemit-x60",
          target_abi: "lp64d",
          cross_cc: bundled_lld
        )

      x60_manifest = Toolchain.read_manifest(x60_dir)
      assert x60_manifest.runtime_required == false
      [x60_meta] = Map.values(x60_manifest.target_meta)
      assert :v1_0 in x60_meta.required_cpu_features
      assert "zvl256b" in x60_meta.required_cpu_constraints
      assert "zvfh" in x60_meta.required_cpu_constraints
      assert "xsmtvdot" in x60_meta.required_cpu_constraints

      # Tool-free .riscv.attributes check confirms RVV 1.0, VLEN=256, and xsmtvdot in ELF64 binary.
      assert {:ok, x60_arch} =
               Toolchain.extract_elf64_riscv_arch_string(hd(x60_summary.artifacts).path)

      assert x60_arch =~ "_v1p0"
      assert x60_arch =~ "_zvl256b"
      assert x60_arch =~ "_xsmtvdot"

      # Non-curated CPU (andes-ax45) fails closed by recording xandesperf from both
      # effective target and .riscv.attributes!
      ax45_dir = fresh_temp_dir("dfm_rv_ax45_aot")

      {:ok, ax45_summary} =
        AOT.precompile(
          [{RiscvSampleKernels, :fft_1d, [Nx.template({32}, :f32)], [device: :cpu]}],
          output_dir: ax45_dir,
          target_triple: u74_triple,
          target_cpu: "andes-ax45",
          target_abi: "lp64d",
          cross_cc: bundled_lld
        )

      ax45_manifest = Toolchain.read_manifest(ax45_dir)
      [ax45_meta] = Map.values(ax45_manifest.target_meta)
      assert "xandesperf" in ax45_meta.required_cpu_constraints

      assert {:ok, ax45_arch} =
               Toolchain.extract_elf64_riscv_arch_string(hd(ax45_summary.artifacts).path)

      assert ax45_arch =~ "xandesperf"

      if objdump do
        {dis_x60, 0} =
          System.cmd(objdump, ["-d", hd(x60_summary.artifacts).path], stderr_to_stdout: true)

        assert Regex.match?(~r/\tvseti?vli\b/, dis_x60)
        assert Regex.match?(~r/\tvfmacc\.vf\b/, dis_x60)
      end

      # 3. Default portable generic-rv64 via mix dfm.compile CLI switches (incl. --standalone-gemm)
      cli_dir = fresh_temp_dir("dfm_rv_cli_aot")

      Mix.Tasks.Dfm.Compile.run(
        [
          "--out",
          cli_dir,
          "--clean",
          "--target-triple",
          u74_triple,
          "--target-abi",
          "lp64d",
          "--cross-cc",
          bundled_lld,
          "--standalone-gemm"
        ],
        aot: [
          {RiscvSampleKernels, :gemm_nn,
           [Nx.template({16, 16}, :f32), Nx.template({16, 16}, :f32)], [device: :cpu]}
        ]
      )

      cli_manifest = Toolchain.read_manifest(cli_dir)
      assert cli_manifest.runtime_required == false
      [cli_meta] = Map.values(cli_manifest.target_meta)
      assert "--target-cpu" in cli_meta.target_flags
      assert "generic-rv64" in cli_meta.target_flags
      assert "+m,+a,+f,+d,+c" in cli_meta.target_flags
      assert "--target-abi" in cli_meta.target_flags
      assert "lp64d" in cli_meta.target_flags

      [cli_lib_name] = Map.values(cli_manifest.entries)

      assert :ok ==
               Toolchain.verify_elf64_standalone_binary(Path.join(cli_dir, cli_lib_name),
                 expected_arch: :riscv64,
                 expected_abi: "lp64d",
                 expected_libc_env: u74_env,
                 strict_undef_allowlist: true
               )

      # 4. Non-RISC-V Linux cross-AOT defaults to standalone GEMM cleanly.
      non_rv_triple =
        case Toolchain.host_os_arch_abi() do
          "linux-aarch64-" <> _ -> "x86_64-unknown-linux-gnu"
          _ -> "aarch64-unknown-linux-gnu"
        end

      non_rv_arch = Toolchain.target_triple_arch(non_rv_triple)
      non_rv_dir = fresh_temp_dir("dfm_non_rv_cross_aot")

      {:ok, non_rv_summary} =
        AOT.precompile(
          [
            {RiscvSampleKernels, :gemm_nn,
             [Nx.template({16, 16}, :f32), Nx.template({16, 16}, :f32)], [device: :cpu]}
          ],
          output_dir: non_rv_dir,
          target_triple: non_rv_triple,
          cross_cc: bundled_lld
        )

      assert :ok ==
               Toolchain.verify_elf64_standalone_binary(hd(non_rv_summary.artifacts).path,
                 expected_arch: non_rv_arch,
                 expected_libc_env: :gnu,
                 strict_undef_allowlist: true
               )

      # 5. Explicit `cross_cc: ".../lld -flavor gnu --icf=none"` links end-to-end (incl. SONAME stubs!).
      flavor_dir = fresh_temp_dir("dfm_rv_lld_flavor_e2e")

      {:ok, flavor_summary} =
        AOT.precompile(
          [{RiscvSampleKernels, :fft_1d, [Nx.template({32}, :f32)], [device: :cpu]}],
          output_dir: flavor_dir,
          target_triple: cross_riscv_triple(),
          target_cpu: "sifive-u74",
          target_abi: "lp64d",
          cross_cc: "\"#{bundled_lld}\" -flavor gnu --icf=none"
        )

      assert flavor_summary.compiled == 1

      assert :ok ==
               Toolchain.verify_elf64_standalone_binary(hd(flavor_summary.artifacts).path,
                 expected_arch: :riscv64,
                 expected_abi: "lp64d",
                 expected_libc_env: Toolchain.target_triple_env(cross_riscv_triple()),
                 strict_undef_allowlist: true
               )

      # 6. Default auto-resolved cross-linker (omitting :cross_cc) links end-to-end on CI/dev hosts.
      auto_dir = fresh_temp_dir("dfm_rv_auto_linker_e2e")

      {:ok, auto_summary} =
        AOT.precompile(
          [{RiscvSampleKernels, :fft_1d, [Nx.template({32}, :f32)], [device: :cpu]}],
          output_dir: auto_dir,
          target_triple: cross_riscv_triple(),
          target_cpu: "sifive-u74",
          target_abi: "lp64d"
        )

      assert auto_summary.compiled == 1

      assert :ok ==
               Toolchain.verify_elf64_standalone_binary(hd(auto_summary.artifacts).path,
                 expected_arch: :riscv64,
                 expected_abi: "lp64d",
                 expected_libc_env: Toolchain.target_triple_env(cross_riscv_triple())
               )

      # 7. Raw-LLD lp64 and lp64f f16/bf16 cross-AOT links cleanly with ABI-matched half builtins!
      for {abi, expected_flag} <- [{"lp64", 0x0}, {"lp64f", 0x2}] do
        abi_dir = fresh_temp_dir("dfm_rv_#{abi}_half")

        {:ok, abi_summary} =
          AOT.precompile(
            [
              {RiscvSampleKernels, :gemm_nn,
               [Nx.template({16, 16}, :f16), Nx.template({16, 16}, :f16)], [device: :cpu]},
              {RiscvSampleKernels, :gemm_nn,
               [Nx.template({16, 16}, :bf16), Nx.template({16, 16}, :bf16)], [device: :cpu]}
            ],
            output_dir: abi_dir,
            target_triple: cross_riscv_triple(),
            target_cpu: "sifive-u74",
            target_abi: abi,
            cross_cc: bundled_lld
          )

        assert abi_summary.compiled == 2

        for art <- abi_summary.artifacts do
          assert :ok ==
                   Toolchain.verify_elf64_standalone_binary(art.path,
                     expected_arch: :riscv64,
                     expected_abi: abi,
                     expected_libc_env: Toolchain.target_triple_env(cross_riscv_triple()),
                     strict_undef_allowlist: true
                   )

          # Reject wrong ABI against this binary.
          wrong_abi = if expected_flag == 0x0, do: "lp64d", else: "lp64"

          assert {:error, _} =
                   Toolchain.verify_elf64_standalone_binary(art.path,
                     expected_arch: :riscv64,
                     expected_abi: wrong_abi
                   )
        end
      end

      # 8. Default generic-rv64 features are ABI-aware: lp64 -> +m,+a,+c (no F/D),
      #    lp64f -> +m,+a,+f,+c (F, no D).
      lp64_gen_dir = fresh_temp_dir("dfm_rv_generic_lp64")

      {:ok, _} =
        AOT.precompile(
          [
            {RiscvSampleKernels, :elem_add, [Nx.template({16}, :s32), Nx.template({16}, :s32)],
             [device: :cpu]}
          ],
          output_dir: lp64_gen_dir,
          target_triple: cross_riscv_triple(),
          target_abi: "lp64",
          cross_cc: bundled_lld
        )

      [lp64_gen_meta] =
        lp64_gen_dir |> Toolchain.read_manifest() |> Map.fetch!(:target_meta) |> Map.values()

      assert "+m,+a,+c" in lp64_gen_meta.target_flags
      refute :rvf in lp64_gen_meta.required_cpu_features
      refute :rvd in lp64_gen_meta.required_cpu_features

      lp64f_gen_dir = fresh_temp_dir("dfm_rv_generic_lp64f")

      {:ok, _} =
        AOT.precompile(
          [
            {RiscvSampleKernels, :elem_add, [Nx.template({16}, :f32), Nx.template({16}, :f32)],
             [device: :cpu]}
          ],
          output_dir: lp64f_gen_dir,
          target_triple: cross_riscv_triple(),
          target_abi: "lp64f",
          cross_cc: bundled_lld
        )

      [lp64f_gen_meta] =
        lp64f_gen_dir |> Toolchain.read_manifest() |> Map.fetch!(:target_meta) |> Map.values()

      assert "+m,+a,+f,+c" in lp64f_gen_meta.target_flags
      assert :rvf in lp64f_gen_meta.required_cpu_features
      refute :rvd in lp64f_gen_meta.required_cpu_features
    end

    test "lazily builds, persists, validates, and recovers RV64 half-float builtins cache and isolates cross-linker hashes" do
      {:ok, mojo} = Toolchain.find_mojo()
      bundled_lld = Toolchain.find_mojo_bundled_lld(mojo)
      assert is_binary(bundled_lld)
      rv_triple = cross_riscv_triple()
      rv_env = Toolchain.target_triple_env(rv_triple)
      cache_dir = fresh_temp_dir("dfm_rv_lazy_builtins_cache")
      builtins_dir = Path.join([cache_dir, "v#{Toolchain.cache_schema()}", "rv64_builtins"])

      # 1. Pure f32 kernel must NOT build half-float builtins.
      f32_dir = fresh_temp_dir("dfm_rv_lazy_f32")

      {:ok, f32_summary} =
        AOT.precompile(
          [
            {RiscvSampleKernels, :gemm_nn,
             [Nx.template({16, 16}, :f32), Nx.template({16, 16}, :f32)],
             [device: :cpu, cache_dir: cache_dir]}
          ],
          output_dir: f32_dir,
          target_triple: rv_triple,
          target_cpu: "sifive-u74",
          cross_cc: bundled_lld
        )

      assert f32_summary.compiled == 1
      refute File.exists?(builtins_dir)

      # 2. f16 kernel triggers lazy build into shared persistent cache dir.
      f16_dir = fresh_temp_dir("dfm_rv_lazy_f16")

      {:ok, _} =
        AOT.precompile(
          [
            {RiscvSampleKernels, :gemm_nn,
             [Nx.template({16, 16}, :f16), Nx.template({16, 16}, :f16)],
             [device: :cpu, cache_dir: cache_dir]}
          ],
          output_dir: f16_dir,
          target_triple: rv_triple,
          target_cpu: "sifive-u74",
          cross_cc: bundled_lld
        )

      [cached_obj] = Path.wildcard(Path.join(builtins_dir, "rv64_half_builtins_*.o"))
      assert File.regular?(cached_obj)
      assert Toolchain.valid_rv64_builtins_obj?(cached_obj, 0x4)

      # 3. Empty 208-byte valid ET_REL (with zero builtin symbols!) MUST be rejected
      #    by valid_rv64_builtins_obj?/2 and transparently rebuilt!
      shstrtab = <<0, ".shstrtab", 0>>

      empty_rel_208 =
        <<0x7F, ?E, ?L, ?F, 2, 1, 1, 0, 0::64, 1::little-16, 243::little-16, 1::little-32,
          0::little-64, 0::little-64, 80::little-64, 0x4::little-32, 64::little-16, 0::little-16,
          0::little-16, 64::little-16, 2::little-16, 1::little-16>> <>
          shstrtab <>
          :binary.copy(<<0>>, 80 - 64 - byte_size(shstrtab)) <>
          :binary.copy(<<0>>, 64) <>
          <<1::little-32, 3::little-32, 0::little-64, 0::little-64, 64::little-64,
            byte_size(shstrtab)::little-64, 0::little-32, 0::little-32, 1::little-64,
            0::little-64>>

      assert byte_size(empty_rel_208) == 208
      File.chmod!(cached_obj, 0o644)
      File.write!(cached_obj, empty_rel_208)
      refute Toolchain.valid_rv64_builtins_obj?(cached_obj, 0x4)

      f16_recover_dir = fresh_temp_dir("dfm_rv_recover_f16")

      {:ok, rec_summary} =
        AOT.precompile(
          [
            {RiscvSampleKernels, :gemm_nn,
             [Nx.template({16, 16}, :f16), Nx.template({16, 16}, :f16)],
             [device: :cpu, cache_dir: cache_dir]}
          ],
          output_dir: f16_recover_dir,
          target_triple: rv_triple,
          target_cpu: "sifive-u74",
          cross_cc: bundled_lld
        )

      assert :ok ==
               Toolchain.verify_elf64_standalone_binary(hd(rec_summary.artifacts).path,
                 expected_arch: :riscv64,
                 expected_abi: "lp64d",
                 expected_libc_env: rv_env,
                 strict_undef_allowlist: true
               )

      assert Toolchain.valid_rv64_builtins_obj?(cached_obj, 0x4)

      # 4. Cross-linker cache isolation: different linker flags yield distinct artifact hashes.
      iso_dir_a = fresh_temp_dir("dfm_rv_iso_a")
      iso_dir_b = fresh_temp_dir("dfm_rv_iso_b")

      {:ok, sum_a} =
        AOT.precompile(
          [{RiscvSampleKernels, :fft_1d, [Nx.template({32}, :f32)], [device: :cpu]}],
          output_dir: iso_dir_a,
          target_triple: rv_triple,
          target_cpu: "sifive-u74",
          cross_cc: bundled_lld
        )

      {:ok, sum_b} =
        AOT.precompile(
          [{RiscvSampleKernels, :fft_1d, [Nx.template({32}, :f32)], [device: :cpu]}],
          output_dir: iso_dir_b,
          target_triple: rv_triple,
          target_cpu: "sifive-u74",
          cross_cc: "\"#{bundled_lld}\" --icf=none"
        )

      assert hd(sum_a.artifacts).hash != hd(sum_b.artifacts).hash
    end

    test "handles per-spec target overrides cleanly, preserves existing files on clean: true errors, and aggregates max glibc" do
      {:ok, mojo} = Toolchain.find_mojo()
      bundled_lld = Toolchain.find_mojo_bundled_lld(mojo)
      assert is_binary(bundled_lld)
      foreign = guaranteed_foreign_triple()

      # 1. Per-spec target_triple under default host precompile derives target's own portable CPU/ABI/features
      #    without inheriting host CPU (e.g. apple-m1 / x86-64-v2).
      spec_dir = fresh_temp_dir("dfm_rv_per_spec_override")

      {:ok, _} =
        AOT.precompile(
          [
            {RiscvSampleKernels, :fft_1d, [Nx.template({32}, :f32)],
             [device: :cpu, target_triple: cross_riscv_triple(), cross_cc: bundled_lld]}
          ],
          output_dir: spec_dir
        )

      spec_manifest = Toolchain.read_manifest(spec_dir)
      [spec_meta] = Map.values(spec_manifest.target_meta)
      assert "--target-cpu" in spec_meta.target_flags
      assert "generic-rv64" in spec_meta.target_flags
      assert "+m,+a,+f,+d,+c" in spec_meta.target_flags
      assert "--target-abi" in spec_meta.target_flags
      assert "lp64d" in spec_meta.target_flags
      refute spec_meta.native_host_cpu

      # 2. Top-level target_cpu: "native" + per-spec cross target_triple must raise BEFORE clean: true deletes anything.
      preserve_dir = fresh_temp_dir("dfm_rv_clean_preserve")
      sentinel_lib = Path.join(preserve_dir, "libdfm_sentinel.so")
      sentinel_manifest = Path.join(preserve_dir, "manifest.etf")
      File.write!(sentinel_lib, "sentinel")
      File.write!(sentinel_manifest, :erlang.term_to_binary(%{version: 2, entries: %{}}))

      assert_raise ArgumentError, ~r/cannot be used when cross-compiling/, fn ->
        AOT.precompile(
          [
            {RiscvSampleKernels, :fft_1d, [Nx.template({32}, :f32)],
             [device: :cpu, target_triple: foreign]}
          ],
          output_dir: preserve_dir,
          target_cpu: "native",
          clean: true
        )
      end

      assert File.regular?(sentinel_lib)
      assert File.regular?(sentinel_manifest)

      # Mixed incompatible platforms in a single batch must also raise BEFORE clean: true deletes anything.
      assert_raise ArgumentError, ~r/cannot mix incompatible target platforms/, fn ->
        AOT.precompile(
          [
            {RiscvSampleKernels, :fft_1d, [Nx.template({32}, :f32)], [device: :cpu]},
            {RiscvSampleKernels, :fft_1d, [Nx.template({64}, :f32)],
             [device: :cpu, target_triple: foreign]}
          ],
          output_dir: preserve_dir,
          clean: true
        )
      end

      assert File.regular?(sentinel_lib)
      assert File.regular?(sentinel_manifest)

      # Malformed :cross_cc (unclosed quote, missing binary, or misplaced/duplicate -flavor)
      # and mixed lp64/lp64d ABIs MUST also raise BEFORE clean: true deletes anything.
      for bad_cross_cc <- [
            "\"unclosed",
            "/nonexistent/cross-ld-binary",
            "\"#{bundled_lld}\" --as-needed -flavor",
            "\"#{bundled_lld}\" -flavor gnu -flavor"
          ] do
        assert_raise ArgumentError, fn ->
          AOT.precompile(
            [{RiscvSampleKernels, :fft_1d, [Nx.template({32}, :f32)], [device: :cpu]}],
            output_dir: preserve_dir,
            target_triple: cross_riscv_triple(),
            cross_cc: bad_cross_cc,
            clean: true
          )
        end

        assert File.regular?(sentinel_lib)
        assert File.regular?(sentinel_manifest)
      end

      assert_raise ArgumentError, ~r/cannot mix incompatible target platforms or ABIs/, fn ->
        AOT.precompile(
          [
            {RiscvSampleKernels, :fft_1d, [Nx.template({32}, :f32)],
             [device: :cpu, target_abi: "lp64"]},
            {RiscvSampleKernels, :fft_1d, [Nx.template({64}, :f32)],
             [device: :cpu, target_abi: "lp64d"]}
          ],
          output_dir: preserve_dir,
          target_triple: cross_riscv_triple(),
          cross_cc: bundled_lld,
          clean: true
        )
      end

      assert File.regular?(sentinel_lib)
      assert File.regular?(sentinel_manifest)

      # 3. Manifest max-glibc aggregation is order-independent, enforces ABI/target coherence,
      #    and rejects conflicting same-key overwrites or cross-platform non-clean writes.
      mk_entry = fn key, abi ->
        %{
          key: key,
          filename: "libdfm_#{key}.so",
          device: :cpu,
          semver: {1, 3, 0},
          apple_fallback_gpu: false,
          meta: %{
            os_arch_abi: abi,
            standalone: true,
            effective_target: "--target-triple riscv64-unknown-linux-gnu",
            target_flags: [
              "--target-triple",
              "riscv64-unknown-linux-gnu",
              "--target-abi",
              "lp64d"
            ],
            native_host_cpu: false,
            apple_metal4_mma: false,
            required_cpu_features: [:rva, :rvc, :rvd, :rvf, :rvm],
            required_cpu_constraints: []
          }
        }
      end

      m_dir_1 = fresh_temp_dir("dfm_rv_manifest_max_1")
      m_dir_2 = fresh_temp_dir("dfm_rv_manifest_max_2")

      Toolchain.write_manifest_batch!(m_dir_1, [
        mk_entry.("k_high", "linux-riscv64-gnu2.38"),
        mk_entry.("k_low", "linux-riscv64-gnu2.27")
      ])

      Toolchain.write_manifest_batch!(m_dir_2, [
        mk_entry.("k_low", "linux-riscv64-gnu2.27"),
        mk_entry.("k_mid", "linux-riscv64-gnu2.29"),
        mk_entry.("k_high", "linux-riscv64-gnu2.38")
      ])

      assert Toolchain.read_manifest(m_dir_1).os_arch_abi == "linux-riscv64-gnu2.38"
      assert Toolchain.read_manifest(m_dir_2).os_arch_abi == "linux-riscv64-gnu2.38"

      # Incremental write with higher glibc preserves prior entries and upgrades header.
      Toolchain.write_manifest_batch!(m_dir_1, [mk_entry.("k_newer", "linux-riscv64-gnu2.39")])
      m_inc = Toolchain.read_manifest(m_dir_1)
      assert m_inc.os_arch_abi == "linux-riscv64-gnu2.39"
      assert Map.has_key?(m_inc.entries, "k_low")
      assert Map.has_key?(m_inc.entries, "k_high")
      assert Map.has_key?(m_inc.entries, "k_newer")

      # Mixing incompatible libc families (gnu vs musl) raises ArgumentError.
      m_dir_mix = fresh_temp_dir("dfm_rv_manifest_mix")

      assert_raise ArgumentError, ~r/cannot mix incompatible target ABIs/, fn ->
        Toolchain.write_manifest_batch!(m_dir_mix, [
          mk_entry.("k_gnu", "linux-riscv64-gnu2.27"),
          mk_entry.("k_musl", "linux-riscv64-musl")
        ])
      end

      # Mixing lp64 and lp64d in one manifest batch raises ArgumentError.
      lp64_entry =
        put_in(mk_entry.("k_lp64", "linux-riscv64-gnu2.27"), [:meta, :target_flags], [
          "--target-triple",
          "riscv64-unknown-linux-gnu",
          "--target-abi",
          "lp64"
        ])

      assert_raise ArgumentError, ~r/cannot mix incompatible RISC-V float ABIs/, fn ->
        Toolchain.write_manifest_batch!(m_dir_mix, [
          mk_entry.("k_lp64d", "linux-riscv64-gnu2.27"),
          lp64_entry
        ])
      end

      # Same-batch duplicate key with conflicting target_flags raises ArgumentError.
      dup_conflict_b =
        put_in(mk_entry.("k_dup", "linux-riscv64-gnu2.27"), [:meta, :target_flags], [
          "--target-triple",
          "riscv64-unknown-linux-gnu",
          "--target-cpu",
          "sifive-u74",
          "--target-abi",
          "lp64d"
        ])

      assert_raise ArgumentError, ~r/conflicting AOT entries for kernel/, fn ->
        Toolchain.write_manifest_batch!(m_dir_mix, [
          mk_entry.("k_dup", "linux-riscv64-gnu2.27"),
          dup_conflict_b
        ])
      end

      # Incremental write with conflicting target_flags on an existing key raises ArgumentError.
      conflict_k_low =
        put_in(mk_entry.("k_low", "linux-riscv64-gnu2.27"), [:meta, :target_flags], [
          "--target-triple",
          "riscv64-unknown-linux-gnu",
          "--target-cpu",
          "sifive-u74",
          "--target-abi",
          "lp64d"
        ])

      assert_raise ArgumentError, ~r/conflicting incremental AOT entry/, fn ->
        Toolchain.write_manifest_batch!(m_dir_1, [conflict_k_low])
      end

      # Incremental cross-platform write (musl over existing valid gnu manifest) raises ArgumentError.
      assert_raise ArgumentError, ~r/cannot mix incompatible target platforms/, fn ->
        Toolchain.write_manifest_batch!(m_dir_1, [mk_entry.("k_musl_inc", "linux-riscv64-musl")])
      end

      # Incremental lp64 write over existing valid lp64d manifest raises ArgumentError.
      assert_raise ArgumentError, ~r/cannot mix incompatible RISC-V float ABIs/, fn ->
        Toolchain.write_manifest_batch!(m_dir_1, [lp64_entry])
      end

      # 4. Dirty directory containing host runtime libraries is rejected for cross-AOT.
      dirty_dir = fresh_temp_dir("dfm_rv_dirty_rt")
      dirty_rv_triple = cross_riscv_triple()

      dirty_rv_abi =
        if Toolchain.target_triple_env(dirty_rv_triple) == :musl,
          do: "linux-riscv64-musl",
          else: "linux-riscv64-gnu2.27"

      File.write!(
        Path.join(dirty_dir, "libAsyncRTMojoBindings#{Toolchain.shared_lib_ext()}"),
        "fake"
      )

      assert {:error, dirty_err} =
               AOT.precompile(
                 [{RiscvSampleKernels, :fft_1d, [Nx.template({32}, :f32)], [device: :cpu]}],
                 output_dir: dirty_dir,
                 target_triple: dirty_rv_triple,
                 target_cpu: "sifive-u74",
                 cross_cc: bundled_lld
               )

      assert dirty_err =~ "host Mojo runtime libraries"

      dirty_entry =
        mk_entry.("k_rv", dirty_rv_abi)
        |> put_in([:meta, :effective_target], "--target-triple #{dirty_rv_triple}")
        |> put_in([:meta, :target_flags], [
          "--target-triple",
          dirty_rv_triple,
          "--target-abi",
          "lp64d"
        ])

      assert_raise ArgumentError, ~r/unexpected host Mojo runtime libraries/, fn ->
        Toolchain.write_manifest_batch!(dirty_dir, [dirty_entry])
      end
    end
  end

  describe "Pure-Elixir ELF64 standalone verifier and verneed extractor hardening" do
    test "fails closed on every malformed, stripped, ABI-mismatched, and adversarial ELF64 case" do
      dir = fresh_temp_dir("dfm_rv_elf_neg")

      write_elf = fn name, bin ->
        p = Path.join(dir, name)
        File.write!(p, bin)
        p
      end

      # Positive controls: valid lp64d, lp64f, lp64 ELFs (with and without EF_RISCV_RVC) pass.
      for {abi, flags} <- [
            {"lp64d", 0x4},
            {"lp64d", 0x5},
            {"lp64f", 0x2},
            {"lp64f", 0x3},
            {"lp64", 0x0},
            {"lp64", 0x1}
          ] do
        p =
          write_elf.(
            "ok_#{abi}_#{flags}.so",
            build_synthetic_elf64(e_flags: flags, undef_syms: [{"memcpy", 1}])
          )

        assert :ok ==
                 Toolchain.verify_elf64_standalone_binary(p,
                   expected_arch: :riscv64,
                   expected_abi: abi,
                   strict_undef_allowlist: true
                 )
      end

      # Unsupported RISC-V e_flags bits outside EF_RISCV_RVC | EF_RISCV_FLOAT_ABI
      # (RVE 0x08, TSO 0x10, RV64ILP32 0x20, and unknown high bits) MUST fail closed.
      for {name, abi, bad_flags} <- [
            {"eflags_rve_soft.so", "lp64", 0x08},
            {"eflags_tso_soft.so", "lp64", 0x10},
            {"eflags_ilp32_soft.so", "lp64", 0x20},
            {"eflags_rve_double.so", "lp64d", 0x0C},
            {"eflags_tso_double.so", "lp64d", 0x14},
            {"eflags_ilp32_double.so", "lp64d", 0x24},
            {"eflags_ilp32_single.so", "lp64f", 0x22},
            {"eflags_highbit_double.so", "lp64d", 0x80000004}
          ] do
        p = write_elf.(name, build_synthetic_elf64(e_flags: bad_flags))

        assert {:error, eflags_err} =
                 Toolchain.verify_elf64_standalone_binary(p,
                   expected_arch: :riscv64,
                   expected_abi: abi
                 )

        assert eflags_err =~ "unsupported ELF64 RISC-V e_flags bits"
      end

      # Truncated header and missing file.
      trunc_p = write_elf.("trunc.so", <<0x7F, ?E, ?L, ?F, 2, 1, 1, 0, 0::64>>)

      assert {:error, _} =
               Toolchain.verify_elf64_standalone_binary(trunc_p, expected_arch: :riscv64)

      assert {:error, _} = Toolchain.verify_elf64_standalone_binary(Path.join(dir, "missing.so"))

      # Wrong e_version / e_ehsize / e_machine.
      assert {:error, _} =
               Toolchain.verify_elf64_standalone_binary(
                 write_elf.("bad_ver.so", build_synthetic_elf64(e_version: 2)),
                 expected_arch: :riscv64
               )

      assert {:error, _} =
               Toolchain.verify_elf64_standalone_binary(
                 write_elf.("bad_ehsize.so", build_synthetic_elf64(e_ehsize: 60)),
                 expected_arch: :riscv64
               )

      assert {:error, _} =
               Toolchain.verify_elf64_standalone_binary(
                 write_elf.("bad_mach.so", build_synthetic_elf64(e_machine: 183)),
                 expected_arch: :riscv64
               )

      # RISC-V float ABI mismatch across all ABIs + unknown lp64q rejected.
      lp64d_p = write_elf.("abi_d.so", build_synthetic_elf64(e_flags: 0x4))

      for bad_abi <- ["lp64", "lp64f", "lp64q", "bogus"] do
        assert {:error, _} =
                 Toolchain.verify_elf64_standalone_binary(lp64d_p,
                   expected_arch: :riscv64,
                   expected_abi: bad_abi
                 )
      end

      # PT_LOAD negative cases: missing, overlapping, non-power-of-2 align, misaligned, 64-bit overflow.
      for {name, opts} <- [
            {"no_load.so", [omit_pt_load: true]},
            {"overlap.so", [overlap_loads: true]},
            {"bad_align.so", [bad_load_align: 3000]},
            {"misalign.so", [misalign_load: true]},
            {"overflow.so", [overflow_load_vaddr: true]}
          ] do
        assert {:error, _} =
                 Toolchain.verify_elf64_standalone_binary(
                   write_elf.(name, build_synthetic_elf64(opts)),
                   expected_arch: :riscv64
                 )
      end

      # PT_DYNAMIC negative cases: DT_NULL-only, duplicate DT_STRTAB (even with 0 needed), DT_RPATH, DT_RUNPATH.
      assert {:error, _} =
               Toolchain.verify_elf64_standalone_binary(
                 write_elf.("null_dyn.so", build_synthetic_elf64(dt_null_only: true)),
                 expected_arch: :riscv64
               )

      assert {:error, _} =
               Toolchain.verify_elf64_standalone_binary(
                 write_elf.("dup_strtab.so", build_synthetic_elf64(needed: [], dup_strtab: true)),
                 expected_arch: :riscv64
               )

      for {name, tag} <- [{"rpath.so", 15}, {"runpath.so", 29}] do
        assert {:error, _} =
                 Toolchain.verify_elf64_standalone_binary(
                   write_elf.(name, build_synthetic_elf64(extra_dyn: [{tag, 0}])),
                   expected_arch: :riscv64
                 )
      end

      # Disallowed DT_NEEDED including empty-arch "ld-linux-.so.1".
      for {name, dep} <- [
            {"bad_needed_kgen.so", "libKGENCompilerRTShared.so"},
            {"bad_needed_ld.so", "ld-linux-.so.1"}
          ] do
        assert {:error, _} =
                 Toolchain.verify_elf64_standalone_binary(
                   write_elf.(name, build_synthetic_elf64(needed: [dep])),
                   expected_arch: :riscv64
                 )
      end

      # Stripped section headers with forbidden KGEN_* symbol caught via DT_SYMTAB + DT_GNU_HASH chain!
      stripped_kgen =
        write_elf.(
          "stripped_kgen.so",
          build_synthetic_elf64(
            strip_sections: true,
            include_hash: true,
            gnu_hash_mode: :chain,
            undef_syms: [{"KGEN_CompilerRT_foo", 1}],
            defined_syms: [{"dfm_entry", 1}]
          )
        )

      assert {:error, err} =
               Toolchain.verify_elf64_standalone_binary(stripped_kgen,
                 expected_arch: :riscv64,
                 strict_undef_allowlist: true
               )

      assert err =~ "KGEN_CompilerRT_foo"

      # Stripped section headers with empty DT_GNU_HASH (max_bucket==0, symoffset==1) and NO DT_HASH
      # MUST fail closed instead of scanning 0 symbols!
      stripped_empty_gnu =
        write_elf.(
          "stripped_empty_gnu_kgen.so",
          build_synthetic_elf64(
            strip_sections: true,
            include_hash: true,
            gnu_hash_mode: :empty,
            gnu_hash_symoffset_override: 1,
            undef_syms: [{"KGEN_CompilerRT_foo", 1}]
          )
        )

      assert {:error, empty_gnu_err} =
               Toolchain.verify_elf64_standalone_binary(stripped_empty_gnu,
                 expected_arch: :riscv64,
                 strict_undef_allowlist: true
               )

      assert empty_gnu_err =~ "empty DT_GNU_HASH"

      # Dynamic relocations (DT_RELA & DT_JMPREL): valid r_sym < count passes; OOB r_sym >= count
      # MUST fail closed on both stripped and unstripped ELFs!
      reloc_ok_p =
        write_elf.(
          "reloc_ok.so",
          build_synthetic_elf64(
            undef_syms: [{"memcpy", 1}],
            defined_syms: [{"dfm_entry", 1}],
            gnu_hash_mode: :chain,
            strip_sections: true,
            rela_sym_indices: [0, 2],
            jmprel_sym_indices: [1]
          )
        )

      assert :ok ==
               Toolchain.verify_elf64_standalone_binary(reloc_ok_p,
                 expected_arch: :riscv64,
                 strict_undef_allowlist: true
               )

      for {name, rel_opts} <- [
            {"rela_oob_stripped.so", [strip_sections: true, rela_sym_indices: [5]]},
            {"jmprel_oob_stripped.so", [strip_sections: true, jmprel_sym_indices: [3]]},
            {"rela_oob_sec.so", [strip_sections: false, rela_sym_indices: [3]]}
          ] do
        p =
          write_elf.(
            name,
            build_synthetic_elf64(
              [
                undef_syms: [{"memcpy", 1}],
                defined_syms: [{"dfm_entry", 1}],
                gnu_hash_mode: :chain
              ] ++ rel_opts
            )
          )

        assert {:error, rel_err} =
                 Toolchain.verify_elf64_standalone_binary(p,
                   expected_arch: :riscv64,
                   strict_undef_allowlist: true
                 )

        assert rel_err =~ "out-of-bounds .dynsym index"
      end

      # Empty dynamic relocation tables (size == 0) MUST still require mandatory companion tags
      # (DT_RELAENT, DT_RELENT, DT_PLTREL); zero-size WITH companion tag remains valid.
      empty_rela_ok_p =
        write_elf.(
          "empty_rela_ok.so",
          build_synthetic_elf64(extra_dyn: [{7, 0xB00}, {8, 0}, {9, 24}])
        )

      assert :ok ==
               Toolchain.verify_elf64_standalone_binary(empty_rela_ok_p,
                 expected_arch: :riscv64,
                 strict_undef_allowlist: true
               )

      for {name, dyn_tags, expected_sub} <- [
            {"empty_rela_no_ent.so", [{7, 0xB00}, {8, 0}], "DT_RELA / DT_RELASZ / DT_RELAENT"},
            {"empty_rel_no_ent.so", [{17, 0xB00}, {18, 0}], "DT_REL / DT_RELSZ / DT_RELENT"},
            {"empty_jmprel_no_pltrel.so", [{23, 0xB80}, {2, 0}],
             "DT_JMPREL / DT_PLTRELSZ / DT_PLTREL"}
          ] do
        p = write_elf.(name, build_synthetic_elf64(extra_dyn: dyn_tags))

        assert {:error, empty_rel_err} =
                 Toolchain.verify_elf64_standalone_binary(p,
                   expected_arch: :riscv64,
                   strict_undef_allowlist: true
                 )

        assert empty_rel_err =~ expected_sub
      end

      # Stripped section headers with NO DT_HASH / DT_GNU_HASH MUST fail closed!
      stripped_nohash =
        write_elf.(
          "stripped_nohash.so",
          build_synthetic_elf64(strip_sections: true, include_hash: false)
        )

      assert {:error, _} =
               Toolchain.verify_elf64_standalone_binary(stripped_nohash,
                 expected_arch: :riscv64,
                 strict_undef_allowlist: true
               )

      # Malformed section table (shnum > 4096) and missing SHT_DYNSYM MUST fail closed!
      assert {:error, _} =
               Toolchain.verify_elf64_standalone_binary(
                 write_elf.("big_shnum.so", build_synthetic_elf64(shnum_override: 5000)),
                 expected_arch: :riscv64,
                 strict_undef_allowlist: true
               )

      assert {:error, _} =
               Toolchain.verify_elf64_standalone_binary(
                 write_elf.("no_dynsym.so", build_synthetic_elf64(omit_dynsym_section: true)),
                 expected_arch: :riscv64,
                 strict_undef_allowlist: true
               )

      # SHT_NOBITS sh_link on .dynsym or .gnu.version_r MUST return {:error, _} (NEVER raise ArgumentError).
      nobits_dynsym_p =
        write_elf.("nobits_dynsym.so", build_synthetic_elf64(nobits_dynsym_link: true))

      assert {:error, _} =
               Toolchain.verify_elf64_standalone_binary(nobits_dynsym_p,
                 expected_arch: :riscv64,
                 strict_undef_allowlist: true
               )

      nobits_verneed_p =
        write_elf.(
          "nobits_verneed.so",
          build_synthetic_elf64(
            verneed_specs: [{"libc.so.6", ["GLIBC_2.27"]}],
            nobits_verneed_link: true
          )
        )

      assert {:error, _} = Toolchain.extract_elf64_min_glibc_version(nobits_verneed_p)

      assert {:error, _} =
               Toolchain.verify_elf64_standalone_binary(nobits_verneed_p, expected_arch: :riscv64)

      # STB_WEAK (bind=2) unexpected undef symbol rejected under strict_undef_allowlist: true.
      weak_undef_p =
        write_elf.("weak_undef.so", build_synthetic_elf64(undef_syms: [{"mystery_weak_fn", 2}]))

      assert {:error, _} =
               Toolchain.verify_elf64_standalone_binary(weak_undef_p,
                 expected_arch: :riscv64,
                 strict_undef_allowlist: true
               )

      # DT_VERNEED valid glibc extraction (including GLIBC_ABI_DT_RELR -> 2.36) and malformed fail-closed.
      ver_ok_p =
        write_elf.(
          "ver_ok.so",
          build_synthetic_elf64(
            needed: ["libc.so.6", "libm.so.6"],
            verneed_specs: [
              {"libc.so.6", ["GLIBC_2.27", "GLIBC_2.34"]},
              {"libm.so.6", ["GLIBC_2.29"]}
            ]
          )
        )

      assert {:ok, {2, 34}} == Toolchain.extract_elf64_min_glibc_version(ver_ok_p)

      # Verneed library not declared in DT_NEEDED MUST fail closed!
      ver_unneeded_p =
        write_elf.(
          "ver_unneeded.so",
          build_synthetic_elf64(
            needed: ["libc.so.6"],
            verneed_specs: [
              {"libc.so.6", ["GLIBC_2.27"]},
              {"libm.so.6", ["GLIBC_2.29"]}
            ]
          )
        )

      assert {:error, unneeded_err} = Toolchain.extract_elf64_min_glibc_version(ver_unneeded_p)
      assert unneeded_err =~ "not declared in DT_NEEDED"

      assert {:error, unneeded_err2} =
               Toolchain.verify_elf64_standalone_binary(ver_unneeded_p, expected_arch: :riscv64)

      assert unneeded_err2 =~ "not declared in DT_NEEDED"

      ver_relr_p =
        write_elf.(
          "ver_relr.so",
          build_synthetic_elf64(
            verneed_specs: [{"libc.so.6", ["GLIBC_2.27", "GLIBC_ABI_DT_RELR"]}]
          )
        )

      assert {:ok, {2, 36}} == Toolchain.extract_elf64_min_glibc_version(ver_relr_p)

      ver_bad_v_p =
        write_elf.(
          "ver_bad_v.so",
          build_synthetic_elf64(
            verneed_specs: [{"libc.so.6", ["GLIBC_2.27"]}],
            verneed_version: 2
          )
        )

      assert {:error, _} = Toolchain.extract_elf64_min_glibc_version(ver_bad_v_p)

      ver_trunc_p =
        write_elf.(
          "ver_trunc.so",
          build_synthetic_elf64(
            verneed_specs: [{"libc.so.6", ["GLIBC_2.27"]}],
            truncate_verneed: true
          )
        )

      assert {:error, _} = Toolchain.extract_elf64_min_glibc_version(ver_trunc_p)

      # Nonempty DT_GNU_HASH bucket + multi-entry chain walk (positive & stripped), plus malformed
      # bloom_size, bloom_shift, symoffset == 0, and nonzero small bucket < symoffset.
      gnu_chain_ok_p =
        write_elf.(
          "gnu_chain_ok.so",
          build_synthetic_elf64(
            undef_syms: [{"memcpy", 1}],
            defined_syms: [{"dfm_entry", 1}, {"dfm_helper", 1}],
            gnu_hash_mode: :chain,
            strip_sections: true
          )
        )

      assert :ok ==
               Toolchain.verify_elf64_standalone_binary(gnu_chain_ok_p,
                 expected_arch: :riscv64,
                 expected_abi: "lp64d",
                 expected_libc_env: :gnu,
                 strict_undef_allowlist: true
               )

      for {name, mode, expected_sub} <- [
            {"gnu_bad_bloom.so", :bad_bloom_size, "malformed ELF64 DT_GNU_HASH"},
            {"gnu_bad_shift.so", :bad_bloom_shift, "malformed ELF64 DT_GNU_HASH"},
            {"gnu_zero_symoff.so", :zero_symoffset, "malformed ELF64 DT_GNU_HASH"},
            {"gnu_small_bkt.so", :bad_small_bucket, "bucket < symoffset"},
            {"gnu_unterm_chain.so", :unterminated_chain, "unterminated or out-of-bounds"}
          ] do
        p =
          write_elf.(
            name,
            build_synthetic_elf64(
              undef_syms: [{"memcpy", 1}],
              defined_syms: [{"dfm_entry", 1}],
              gnu_hash_mode: mode
            )
          )

        assert {:error, gnu_err} =
                 Toolchain.verify_elf64_standalone_binary(p,
                   expected_arch: :riscv64,
                   strict_undef_allowlist: true
                 )

        assert gnu_err =~ expected_sub
      end

      # SysV DT_HASH: valid non-empty acyclic chain passes; count != nchain, OOB bucket/chain,
      # cyclic chain (self-loop & 2-cycle), and dual DT_HASH + corrupt DT_GNU_HASH all rejected!
      sysv_ok_p =
        write_elf.(
          "sysv_ok.so",
          build_synthetic_elf64(
            undef_syms: [{"memcpy", 1}],
            defined_syms: [{"dfm_entry", 1}],
            include_hash: false,
            include_sysv_hash: true,
            sysv_buckets: [2],
            sysv_chains: [0, 0, 1]
          )
        )

      assert :ok ==
               Toolchain.verify_elf64_standalone_binary(sysv_ok_p,
                 expected_arch: :riscv64,
                 strict_undef_allowlist: true
               )

      for {name, sysv_opts, expected_sub} <- [
            {"sysv_bad_nchain.so", [sysv_nchain_override: 2], "malformed ELF64 .dynsym"},
            {"sysv_oob_bucket.so", [sysv_buckets: [3], sysv_chains: [0, 0, 0]],
             "bucket entry out of bounds"},
            {"sysv_oob_chain.so", [sysv_buckets: [1], sysv_chains: [0, 5, 0]],
             "chain entry out of bounds"},
            {"sysv_self_cycle.so", [sysv_buckets: [1], sysv_chains: [0, 1, 0]],
             "cyclic ELF64 DT_HASH chain"},
            {"sysv_two_cycle.so", [sysv_buckets: [1], sysv_chains: [0, 2, 1]],
             "cyclic ELF64 DT_HASH chain"}
          ] do
        p =
          write_elf.(
            name,
            build_synthetic_elf64(
              [
                undef_syms: [{"memcpy", 1}],
                defined_syms: [{"dfm_entry", 1}],
                include_hash: false,
                include_sysv_hash: true
              ] ++ sysv_opts
            )
          )

        assert {:error, sysv_err} =
                 Toolchain.verify_elf64_standalone_binary(p,
                   expected_arch: :riscv64,
                   strict_undef_allowlist: true
                 )

        assert sysv_err =~ expected_sub
      end

      dual_bad_gnu_p =
        write_elf.(
          "dual_bad_gnu.so",
          build_synthetic_elf64(
            undef_syms: [{"memcpy", 1}],
            defined_syms: [{"dfm_entry", 1}],
            include_sysv_hash: true,
            include_hash: true,
            gnu_hash_mode: :bad_bloom_size
          )
        )

      assert {:error, _} =
               Toolchain.verify_elf64_standalone_binary(dual_bad_gnu_p,
                 expected_arch: :riscv64,
                 strict_undef_allowlist: true
               )

      # Dual DT_HASH + DT_GNU_HASH where gnu_count > sysv_nchain MUST be rejected!
      dual_inconsistent_p =
        write_elf.(
          "dual_inconsistent.so",
          build_synthetic_elf64(
            undef_syms: [{"memcpy", 1}],
            defined_syms: [{"dfm_entry", 1}, {"dfm_helper", 1}],
            include_sysv_hash: true,
            sysv_nchain_override: 2,
            include_hash: true,
            gnu_hash_mode: :chain
          )
        )

      assert {:error, dual_inc_err} =
               Toolchain.verify_elf64_standalone_binary(dual_inconsistent_p,
                 expected_arch: :riscv64,
                 strict_undef_allowlist: true
               )

      assert dual_inc_err =~ "inconsistent ELF64 DT_HASH"

      # Decoy SHT_STRTAB linked from SHT_DYNSYM.sh_link with an allow-listed symbol ("memcpy")
      # isolates the sh_offset/sh_size vs DT_STRTAB/DT_STRSZ check!
      decoy_strtab_p =
        write_elf.(
          "decoy_strtab.so",
          build_synthetic_elf64(
            undef_syms: [{"memcpy", 1}],
            decoy_dynsym_strtab: true
          )
        )

      assert {:error, decoy_err} =
               Toolchain.verify_elf64_standalone_binary(decoy_strtab_p,
                 expected_arch: :riscv64,
                 strict_undef_allowlist: true
               )

      assert decoy_err =~ "disagrees with DT_STRTAB / DT_STRSZ"

      # Strict DT_VERNEED: trailing garbage GLIBC_2.27junk, unknown GLIBC_PRIVATE, overlong digits,
      # overlapping shared Vernaux record, and vn_cnt == 0 (with BOTH vn_aux==0 and vn_aux!=0)
      # MUST all fail closed with their exact expected diagnostics!
      for {name, ver_opts, expected_sub} <- [
            {"ver_junk.so", [verneed_specs: [{"libc.so.6", ["GLIBC_2.27junk"]}]],
             "unrecognized or malformed ELF64 GLIBC version"},
            {"ver_priv.so", [verneed_specs: [{"libc.so.6", ["GLIBC_PRIVATE"]}]],
             "unrecognized or malformed ELF64 GLIBC version"},
            {"ver_huge_digits.so", [verneed_specs: [{"libc.so.6", ["GLIBC_2.1234567"]}]],
             "unrecognized or malformed ELF64 GLIBC version"},
            {"ver_overlap.so",
             [
               needed: ["libc.so.6", "libm.so.6"],
               verneed_specs: [{"libc.so.6", ["GLIBC_2.27"]}, {"libm.so.6", ["GLIBC_2.29"]}],
               verneed_overlap: true
             ], "overlapping ELF64 DT_VERNEED / Vernaux"},
            {"ver_zero_cnt_zero_aux.so",
             [
               verneed_specs: [{"libc.so.6", ["GLIBC_2.27"]}],
               verneed_zero_cnt_zero_aux: true
             ], "vn_cnt=0"},
            {"ver_zero_cnt_nonzero_aux.so",
             [
               verneed_specs: [{"libc.so.6", ["GLIBC_2.27"]}],
               verneed_zero_cnt_nonzero_aux: true
             ], "vn_cnt=0"},
            {"ver_bad_sh_addr.so",
             [
               verneed_specs: [{"libc.so.6", ["GLIBC_2.27"]}],
               verneed_sh_addr_override: 0x710
             ], "SHT_GNU_verneed sh_addr"},
            {"ver_bad_sh_info.so",
             [
               verneed_specs: [{"libc.so.6", ["GLIBC_2.27"]}],
               verneed_sh_info_override: 2
             ], "SHT_GNU_verneed sh_info"},
            {"ver_dup_sec.so",
             [
               verneed_specs: [{"libc.so.6", ["GLIBC_2.27"]}],
               dup_verneed_section: true
             ], "duplicate ELF64 SHT_GNU_verneed"}
          ] do
        p = write_elf.(name, build_synthetic_elf64(ver_opts))
        assert {:error, ver_err1} = Toolchain.extract_elf64_min_glibc_version(p)
        assert ver_err1 =~ expected_sub

        assert {:error, ver_err2} =
                 Toolchain.verify_elf64_standalone_binary(p, expected_arch: :riscv64)

        assert ver_err2 =~ expected_sub
      end

      # Linked libc family (gnu vs musl): exact "libc.so" is musl (not gnu!), versioned "libc.so.6"
      # is gnu, mixed glibc+musl and unversioned "libm.so" are rejected!
      glibc_so =
        write_elf.(
          "glibc_only.so",
          build_synthetic_elf64(
            needed: ["libc.so.6"],
            verneed_specs: [{"libc.so.6", ["GLIBC_2.27"]}]
          )
        )

      musl_so =
        write_elf.(
          "musl_only.so",
          build_synthetic_elf64(needed: ["libc.musl-riscv64.so.1"])
        )

      musl_unversioned_so =
        write_elf.(
          "musl_libc_so.so",
          build_synthetic_elf64(needed: ["libc.so"])
        )

      mixed_libc_so =
        write_elf.(
          "mixed_libc.so",
          build_synthetic_elf64(needed: ["libc.so.6", "libc.so"])
        )

      unversioned_libm_so =
        write_elf.(
          "unversioned_libm.so",
          build_synthetic_elf64(needed: ["libm.so"])
        )

      assert :ok ==
               Toolchain.verify_elf64_standalone_binary(glibc_so,
                 expected_arch: :riscv64,
                 expected_libc_env: :gnu
               )

      assert {:error, _} =
               Toolchain.verify_elf64_standalone_binary(glibc_so,
                 expected_arch: :riscv64,
                 expected_libc_env: :musl
               )

      assert :ok ==
               Toolchain.verify_elf64_standalone_binary(musl_so,
                 expected_arch: :riscv64,
                 expected_libc_env: :musl
               )

      assert {:error, _} =
               Toolchain.verify_elf64_standalone_binary(musl_so,
                 expected_arch: :riscv64,
                 expected_libc_env: :gnu
               )

      assert :ok ==
               Toolchain.verify_elf64_standalone_binary(musl_unversioned_so,
                 expected_arch: :riscv64,
                 expected_libc_env: :musl
               )

      assert {:error, musl_on_gnu_err} =
               Toolchain.verify_elf64_standalone_binary(musl_unversioned_so,
                 expected_arch: :riscv64,
                 expected_libc_env: :gnu
               )

      assert musl_on_gnu_err =~ "contradictory musl dependency"

      assert {:error, mixed_err} =
               Toolchain.verify_elf64_standalone_binary(mixed_libc_so, expected_arch: :riscv64)

      assert mixed_err =~ "mixes contradictory glibc and musl"

      assert {:error, libm_err} =
               Toolchain.verify_elf64_standalone_binary(unversioned_libm_so,
                 expected_arch: :riscv64
               )

      assert libm_err =~ "disallowed ELF64 DT_NEEDED"

      # .riscv.attributes & PT_RISCV_ATTRIBUTES strictness:
      # - Valid SHT_RISCV_ATTRIBUTES and stripped PT_RISCV_ATTRIBUTES parse cleanly.
      # - Absent attributes return :none (and fail when require_riscv_attributes: true).
      # - Malformed format byte, truncated subsection, unterminated string, empty Tag_RISCV_arch,
      #   conflicting Tag_RISCV_arch (within Tag_file or across two sections), and 10th-byte ULEB128
      #   overflow (> 1) MUST all return {:error, _}!
      valid_attr_blob = build_riscv_attrs_blob(<<5, "rv64i2p1_m2p0_a2p1_f2p2_d2p2_c2p0", 0>>)

      attr_sec_p =
        write_elf.(
          "attr_sec_ok.so",
          build_synthetic_elf64(riscv_attrs_bins: [valid_attr_blob])
        )

      assert {:ok, "rv64i2p1_m2p0_a2p1_f2p2_d2p2_c2p0"} ==
               Toolchain.extract_elf64_riscv_arch_string(attr_sec_p)

      assert {:ok, {[:rva, :rvc, :rvd, :rvf, :rvm], ["zcd"]}} ==
               Toolchain.extract_elf64_riscv_arch_requirements(attr_sec_p)

      assert :ok ==
               Toolchain.verify_elf64_standalone_binary(attr_sec_p,
                 expected_arch: :riscv64,
                 require_riscv_attributes: true
               )

      attr_stripped_phdr_p =
        write_elf.(
          "attr_phdr_stripped_ok.so",
          build_synthetic_elf64(
            strip_sections: true,
            gnu_hash_mode: :chain,
            defined_syms: [{"dfm_entry", 1}],
            riscv_attrs_bins: [valid_attr_blob],
            riscv_attrs_phdr: true
          )
        )

      assert {:ok, "rv64i2p1_m2p0_a2p1_f2p2_d2p2_c2p0"} ==
               Toolchain.extract_elf64_riscv_arch_string(attr_stripped_phdr_p)

      assert :ok ==
               Toolchain.verify_elf64_standalone_binary(attr_stripped_phdr_p,
                 expected_arch: :riscv64,
                 require_riscv_attributes: true
               )

      attr_absent_p = write_elf.("attr_absent.so", build_synthetic_elf64([]))
      assert :none == Toolchain.extract_elf64_riscv_arch_string(attr_absent_p)
      assert :none == Toolchain.extract_elf64_riscv_arch_requirements(attr_absent_p)

      assert {:error, missing_attr_err} =
               Toolchain.verify_elf64_standalone_binary(attr_absent_p,
                 expected_arch: :riscv64,
                 require_riscv_attributes: true
               )

      assert missing_attr_err =~ "missing required .riscv.attributes"

      # 10th-byte ULEB128 overflow: 9 continuation bytes + 10th byte = 0x02 (> 1) on even tag 4.
      uleb_overflow_blob =
        build_riscv_attrs_blob(
          <<4, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x02, 5, "rv64i2p1", 0>>
        )

      conflict_same_sec_blob =
        build_riscv_attrs_blob(<<5, "rv64i2p1", 0, 5, "rv64i2p1_v1p0", 0>>)

      # Empty "riscv\0" vendor subsection (both alone and paired with a valid "riscv" subsection).
      empty_riscv_vendor = <<"riscv", 0>>

      empty_riscv_vendor_sub =
        <<byte_size(empty_riscv_vendor) + 4::little-32, empty_riscv_vendor::binary>>

      empty_riscv_alone_blob = <<"A", empty_riscv_vendor_sub::binary>>
      <<"A", valid_vendor_sub::binary>> = valid_attr_blob
      empty_riscv_paired_blob = <<"A", empty_riscv_vendor_sub::binary, valid_vendor_sub::binary>>

      # Sub-subsection scope tags: sub_tag=0 and sub_tag=99 rejected; valid Tag_section (sub_tag=2)
      # accepted; malformed Tag_section (empty or unterminated target index list) rejected.
      mk_sub = fn sub_tag, body ->
        <<sub_tag::8, byte_size(body) + 5::little-32, body::binary>>
      end

      mk_vendor_blob = fn sub_bins ->
        payload = <<"riscv", 0, IO.iodata_to_binary(sub_bins)::binary>>
        <<"A", byte_size(payload) + 4::little-32, payload::binary>>
      end

      valid_file_sub = mk_sub.(1, <<5, "rv64i2p1_m2p0_a2p1_f2p2_d2p2_c2p0", 0>>)
      valid_sec_scope_blob = mk_vendor_blob.([valid_file_sub, mk_sub.(2, <<1, 0, 4, 16>>)])
      valid_sym_scope_blob = mk_vendor_blob.([valid_file_sub, mk_sub.(3, <<1, 0, 4, 16>>)])

      valid_sec_and_sym_arch_blob =
        mk_vendor_blob.([
          valid_file_sub,
          mk_sub.(2, <<1, 0, 5, "rv64i2p1_m2p0_a2p1_f2p2_d2p2_c2p0", 0>>),
          mk_sub.(3, <<1, 0, 5, "rv64i2p1_m2p0_a2p1_f2p2_d2p2_c2p0", 0>>)
        ])

      # All known psABI RISC-V attribute tags (4,5,6,8,10,12,14,16) plus unknown optional tags
      # (rem(tag, 128) >= 64: even ULEB128 64/192, odd string 65/193), stack_align=0, and identical
      # duplicate numeric tags pass cleanly.
      valid_known_and_opt_tags_blob =
        build_riscv_attrs_blob(
          <<4, 16, 4, 16, 5, "rv64i2p1_m2p0_a2p1_f2p2_d2p2_c2p0", 0, 6, 1, 8, 1, 10, 12, 12, 0,
            14, 1, 14, 1, 16, 0, 64, 7, 65, "opt", 0, 0xC0, 0x01, 9, 0xC1, 0x01, "opt2", 0>>
        )

      valid_stack_align_zero_blob =
        build_riscv_attrs_blob(<<4, 0, 5, "rv64i2p1_m2p0_a2p1_f2p2_d2p2_c2p0", 0>>)

      valid_disjoint_scoped_num_tags_blob =
        mk_vendor_blob.([
          valid_file_sub,
          mk_sub.(2, <<1, 0, 14, 1>>),
          mk_sub.(2, <<2, 0, 14, 3>>),
          mk_sub.(2, <<1, 0, 14, 1>>),
          mk_sub.(3, <<1, 0, 14, 3>>)
        ])

      for {fname, blob} <- [
            {"attr_valid_sec_scope.so", valid_sec_scope_blob},
            {"attr_valid_sym_scope.so", valid_sym_scope_blob},
            {"attr_valid_scoped_arch_matching.so", valid_sec_and_sym_arch_blob},
            {"attr_valid_known_and_opt_tags.so", valid_known_and_opt_tags_blob},
            {"attr_valid_stack_align_zero.so", valid_stack_align_zero_blob},
            {"attr_valid_disjoint_scoped_num_tags.so", valid_disjoint_scoped_num_tags_blob}
          ] do
        scope_p = write_elf.(fname, build_synthetic_elf64(riscv_attrs_bins: [blob]))

        assert {:ok, "rv64i2p1_m2p0_a2p1_f2p2_d2p2_c2p0"} ==
                 Toolchain.extract_elf64_riscv_arch_string(scope_p)

        assert :ok ==
                 Toolchain.verify_elf64_standalone_binary(scope_p,
                   expected_arch: :riscv64,
                   require_riscv_attributes: true
                 )
      end

      # Non-ratified standard extension versions in .riscv.attributes preserve explicit fail-closed
      # versioned constraints rather than collapsing into ratified 1.0 capabilities.
      for {fname, arch_str, expected_constraint} <- [
            {"attr_zba_2p0.so", "rv64i2p1_zba2p0", "zba2p0"},
            {"attr_zba_0p93.so", "rv64i2p1_zba0p93", "zba0p93"},
            {"attr_zk_2p0.so", "rv64i2p1_zk2p0", "zk2p0"},
            {"attr_svukte_0p3.so", "rv64i2p1_svukte0p3", "svukte0p3"},
            {"attr_smpmpmt_0p6.so", "rv64i2p1_smpmpmt0p6", "smpmpmt0p6"},
            {"attr_svukte_1p0.so", "rv64i2p1_svukte1p0", "svukte1p0"},
            {"attr_smpmpmt_1p0.so", "rv64i2p1_smpmpmt1p0", "smpmpmt1p0"},
            {"attr_svfake_1p0.so", "rv64i2p1_svfake1p0", "svfake1p0"},
            {"attr_supm_2p0.so", "rv64i2p1_supm2p0", "supm2p0"}
          ] do
        ver_p =
          write_elf.(
            fname,
            build_synthetic_elf64(
              riscv_attrs_bins: [build_riscv_attrs_blob(<<5, arch_str::binary, 0>>)]
            )
          )

        assert {:ok, arch_str} == Toolchain.extract_elf64_riscv_arch_string(ver_p)

        assert {:ok, {[], [expected_constraint]}} ==
                 Toolchain.extract_elf64_riscv_arch_requirements(ver_p)
      end

      # Normalized ELF Tag_RISCV_arch with mid-token NpN and digit-leading x1foo vendor names pass.
      for {fname, arch_str, expected_vendor} <- [
            {"attr_vendor_mid_npn.so", "rv64i2p1_xedge2p3pack1p0", "xedge2p3pack"},
            {"attr_vendor_x1foo.so", "rv64i2p1_x1foo1p0", "x1foo"}
          ] do
        vendor_p =
          write_elf.(
            fname,
            build_synthetic_elf64(
              riscv_attrs_bins: [build_riscv_attrs_blob(<<5, arch_str::binary, 0>>)]
            )
          )

        assert {:ok, arch_str} == Toolchain.extract_elf64_riscv_arch_string(vendor_p)

        assert {:ok, {[], [expected_vendor]}} ==
                 Toolchain.extract_elf64_riscv_arch_requirements(vendor_p)

        assert :ok ==
                 Toolchain.verify_elf64_standalone_binary(vendor_p,
                   expected_arch: :riscv64,
                   require_riscv_attributes: true
                 )
      end

      # Tag_section / Tag_symbol alone with Tag_RISCV_arch and NO Tag_file MUST return :none
      # (and fail require_riscv_attributes: true), never satisfy file-wide arch.
      for {fname, sub_tag} <- [
            {"attr_sec_only_no_tag_file.so", 2},
            {"attr_sym_only_no_tag_file.so", 3}
          ] do
        scoped_only_blob = mk_vendor_blob.([mk_sub.(sub_tag, <<1, 0, 5, "rv64i2p1", 0>>)])

        scoped_only_p =
          write_elf.(fname, build_synthetic_elf64(riscv_attrs_bins: [scoped_only_blob]))

        assert :none == Toolchain.extract_elf64_riscv_arch_string(scoped_only_p)
        assert :none == Toolchain.extract_elf64_riscv_arch_requirements(scoped_only_p)

        assert {:error, scoped_missing_err} =
                 Toolchain.verify_elf64_standalone_binary(scoped_only_p,
                   expected_arch: :riscv64,
                   require_riscv_attributes: true
                 )

        assert scoped_missing_err =~ "missing required .riscv.attributes"
      end

      unknown_foo_payload = <<"foo", 0, 1, 5::little-32>>

      unknown_foo_sub =
        <<byte_size(unknown_foo_payload) + 4::little-32, unknown_foo_payload::binary>>

      unknown_foo_alone_blob = <<"A", unknown_foo_sub::binary>>
      unknown_foo_paired_same_blob = <<"A", unknown_foo_sub::binary, valid_vendor_sub::binary>>

      # Unknown non-"riscv" vendor subsection MUST fail closed even without require_riscv_attributes.
      foo_only_p =
        write_elf.(
          "attr_unknown_foo_default.so",
          build_synthetic_elf64(riscv_attrs_bins: [unknown_foo_alone_blob])
        )

      assert {:error, foo_default_err} =
               Toolchain.verify_elf64_standalone_binary(foo_only_p, expected_arch: :riscv64)

      assert foo_default_err =~ "unknown vendor subsection \"foo\""

      for {name, attr_bins, expected_sub} <- [
            {"attr_bad_ver.so", [<<"B", 0, 0, 0, 0>>], "format version"},
            {"attr_unknown_foo_alone.so", [unknown_foo_alone_blob],
             "unknown vendor subsection \"foo\""},
            {"attr_unknown_foo_paired_same.so", [unknown_foo_paired_same_blob],
             "unknown vendor subsection \"foo\""},
            {"attr_unknown_foo_paired_sep.so", [unknown_foo_alone_blob, valid_attr_blob],
             "unknown vendor subsection \"foo\""},
            {"attr_trunc.so", [<<"A", 99::little-32, "riscv", 0>>], "truncated or out-of-bounds"},
            {"attr_unterm.so", [build_riscv_attrs_blob(<<5, "rv64i2p1">>)],
             "unterminated string"},
            {"attr_empty_arch.so", [build_riscv_attrs_blob(<<5, 0>>)],
             "empty or malformed Tag_RISCV_arch"},
            {"attr_malformed_underscore.so", [build_riscv_attrs_blob(<<5, "rv64_", 0>>)],
             "empty or malformed Tag_RISCV_arch"},
            {"attr_malformed_digits.so", [build_riscv_attrs_blob(<<5, "rv64123", 0>>)],
             "empty or malformed Tag_RISCV_arch"},
            {"attr_malformed_double_us.so", [build_riscv_attrs_blob(<<5, "rv64i2p1__", 0>>)],
             "empty or malformed Tag_RISCV_arch"},
            {"attr_malformed_bare_ver.so", [build_riscv_attrs_blob(<<5, "rv64i2p1_2p0", 0>>)],
             "empty or malformed Tag_RISCV_arch"},
            {"attr_malformed_dangling_p.so", [build_riscv_attrs_blob(<<5, "rv64i2p", 0>>)],
             "empty or malformed Tag_RISCV_arch"},
            {"attr_nonnorm_uppercase.so", [build_riscv_attrs_blob(<<5, "RV64I2P1", 0>>)],
             "empty or malformed Tag_RISCV_arch"},
            {"attr_nonnorm_g.so", [build_riscv_attrs_blob(<<5, "rv64g", 0>>)],
             "empty or malformed Tag_RISCV_arch"},
            {"attr_nonnorm_cluster.so", [build_riscv_attrs_blob(<<5, "rv64imafdc", 0>>)],
             "empty or malformed Tag_RISCV_arch"},
            {"attr_nonnorm_unver_ext.so", [build_riscv_attrs_blob(<<5, "rv64i2p1_zba", 0>>)],
             "empty or malformed Tag_RISCV_arch"},
            {"attr_dup_ext.so", [build_riscv_attrs_blob(<<5, "rv64i2p1_m2p0_m2p0", 0>>)],
             "empty or malformed Tag_RISCV_arch"},
            {"attr_conflict_v_ext.so", [build_riscv_attrs_blob(<<5, "rv64i2p1_v1p0_v0p7", 0>>)],
             "empty or malformed Tag_RISCV_arch"},
            {"attr_uleb_overflow.so", [uleb_overflow_blob], "malformed ULEB128 attribute value"},
            {"attr_conflict_tags.so", [conflict_same_sec_blob], "conflicting Tag_RISCV_arch"},
            {"attr_conflict_secs.so",
             [
               build_riscv_attrs_blob(<<5, "rv64i2p1", 0>>),
               build_riscv_attrs_blob(<<5, "rv64i2p1_v1p0", 0>>)
             ], "conflicting Tag_RISCV_arch"},
            {"attr_empty_vendor_alone.so", [empty_riscv_alone_blob],
             "empty \"riscv\" vendor subsection"},
            {"attr_empty_vendor_paired.so", [empty_riscv_paired_blob],
             "empty \"riscv\" vendor subsection"},
            {"attr_subtag_zero.so", [mk_vendor_blob.([valid_file_sub, mk_sub.(0, <<4, 16>>)])],
             "invalid .riscv.attributes sub-subsection scope tag 0"},
            {"attr_subtag_unknown.so",
             [mk_vendor_blob.([valid_file_sub, mk_sub.(99, <<4, 16>>)])],
             "invalid .riscv.attributes sub-subsection scope tag 99"},
            {"attr_empty_sec_targets.so",
             [mk_vendor_blob.([valid_file_sub, mk_sub.(2, <<0, 4, 16>>)])],
             "empty target index list in .riscv.attributes Tag_section subsection"},
            {"attr_empty_sym_targets.so",
             [mk_vendor_blob.([valid_file_sub, mk_sub.(3, <<0, 4, 16>>)])],
             "empty target index list in .riscv.attributes Tag_symbol subsection"},
            {"attr_unterm_sec_targets.so",
             [mk_vendor_blob.([valid_file_sub, mk_sub.(2, <<1, 2>>)])],
             "unterminated target index list in .riscv.attributes Tag_section subsection"},
            {"attr_unterm_sym_targets.so",
             [mk_vendor_blob.([valid_file_sub, mk_sub.(3, <<1, 2>>)])],
             "unterminated target index list in .riscv.attributes Tag_symbol subsection"},
            {"attr_empty_sec_body.so", [mk_vendor_blob.([valid_file_sub, mk_sub.(2, <<1, 0>>)])],
             "empty .riscv.attributes Tag_section subsection"},
            {"attr_empty_sym_body.so", [mk_vendor_blob.([valid_file_sub, mk_sub.(3, <<1, 0>>)])],
             "empty .riscv.attributes Tag_symbol subsection"},
            {"attr_sec_tag_zero.so",
             [mk_vendor_blob.([valid_file_sub, mk_sub.(2, <<1, 0, 0, 1>>)])],
             "invalid tag 0 in .riscv.attributes Tag_section subsection"},
            {"attr_sym_tag_zero.so",
             [mk_vendor_blob.([valid_file_sub, mk_sub.(3, <<1, 0, 0, 1>>)])],
             "invalid tag 0 in .riscv.attributes Tag_symbol subsection"},
            {"attr_sec_bad_arch.so",
             [mk_vendor_blob.([valid_file_sub, mk_sub.(2, <<1, 0, 5, "rv64_", 0>>)])],
             "empty or malformed Tag_RISCV_arch \"rv64_\" in .riscv.attributes Tag_section subsection"},
            {"attr_sym_nonnorm_arch.so",
             [mk_vendor_blob.([valid_file_sub, mk_sub.(3, <<1, 0, 5, "rv64imafdc", 0>>)])],
             "empty or malformed Tag_RISCV_arch \"rv64imafdc\" in .riscv.attributes Tag_symbol subsection"},
            {"attr_sec_unterm_str.so",
             [mk_vendor_blob.([valid_file_sub, mk_sub.(2, <<1, 0, 65, "unterm">>)])],
             "unterminated string attribute in .riscv.attributes Tag_section subsection"},
            {"attr_sym_bad_uleb_val.so",
             [mk_vendor_blob.([valid_file_sub, mk_sub.(3, <<1, 0, 4, 0x80>>)])],
             "malformed ULEB128 attribute value in .riscv.attributes Tag_symbol subsection"},
            {"attr_file_reserved_tag1.so",
             [build_riscv_attrs_blob(<<5, "rv64i2p1", 0, 1, "x", 0>>)],
             "invalid reserved scope tag 1 in .riscv.attributes Tag_file subsection"},
            {"attr_sec_reserved_tag2.so",
             [mk_vendor_blob.([valid_file_sub, mk_sub.(2, <<1, 0, 2, 1>>)])],
             "invalid reserved scope tag 2 in .riscv.attributes Tag_section subsection"},
            {"attr_sym_reserved_tag3.so",
             [mk_vendor_blob.([valid_file_sub, mk_sub.(3, <<1, 0, 3, "x", 0>>)])],
             "invalid reserved scope tag 3 in .riscv.attributes Tag_symbol subsection"},
            {"attr_file_mandatory_tag62.so",
             [build_riscv_attrs_blob(<<5, "rv64i2p1", 0, 62, 1>>)],
             "unsupported mandatory attribute tag 62 in .riscv.attributes Tag_file subsection"},
            {"attr_file_mandatory_tag7.so",
             [build_riscv_attrs_blob(<<5, "rv64i2p1", 0, 7, "x", 0>>)],
             "unsupported mandatory attribute tag 7 in .riscv.attributes Tag_file subsection"},
            {"attr_file_mandatory_tag128.so",
             [build_riscv_attrs_blob(<<5, "rv64i2p1", 0, 0x80, 0x01, 1>>)],
             "unsupported mandatory attribute tag 128 in .riscv.attributes Tag_file subsection"},
            {"attr_sec_mandatory_tag62.so",
             [mk_vendor_blob.([valid_file_sub, mk_sub.(2, <<1, 0, 62, 1>>)])],
             "unsupported mandatory attribute tag 62 in .riscv.attributes Tag_section subsection"},
            {"attr_sym_mandatory_tag62.so",
             [mk_vendor_blob.([valid_file_sub, mk_sub.(3, <<1, 0, 62, 1>>)])],
             "unsupported mandatory attribute tag 62 in .riscv.attributes Tag_symbol subsection"},
            {"attr_sec_wider_arch.so",
             [
               mk_vendor_blob.([
                 mk_sub.(1, <<5, "rv64i2p1_m2p0", 0>>),
                 mk_sub.(2, <<1, 0, 5, "rv64i2p1_m2p0_v1p0", 0>>)
               ])
             ],
             "conflicting scoped Tag_RISCV_arch attributes in .riscv.attributes (Tag_file=\"rv64i2p1_m2p0\", Tag_section=\"rv64i2p1_m2p0_v1p0\")"},
            {"attr_sym_wider_arch.so",
             [
               mk_vendor_blob.([
                 mk_sub.(1, <<5, "rv64i2p1_m2p0", 0>>),
                 mk_sub.(3, <<1, 0, 5, "rv64i2p1_m2p0_xtheadvector1p0", 0>>)
               ])
             ],
             "conflicting scoped Tag_RISCV_arch attributes in .riscv.attributes (Tag_file=\"rv64i2p1_m2p0\", Tag_symbol=\"rv64i2p1_m2p0_xtheadvector1p0\")"},
            {"attr_sec_narrower_diff_arch.so",
             [mk_vendor_blob.([valid_file_sub, mk_sub.(2, <<1, 0, 5, "rv64i2p1", 0>>)])],
             "Tag_section=\"rv64i2p1\""},
            {"attr_sec_self_conflict_arch.so",
             [
               mk_vendor_blob.([
                 mk_sub.(1, <<5, "rv64i2p1", 0>>),
                 mk_sub.(2, <<1, 0, 5, "rv64i2p1", 0, 5, "rv64i2p1_zba1p0", 0>>)
               ])
             ],
             "conflicting Tag_RISCV_arch attributes in .riscv.attributes Tag_section subsection"},
            {"attr_sym_self_conflict_arch.so",
             [
               mk_vendor_blob.([
                 mk_sub.(1, <<5, "rv64i2p1", 0>>),
                 mk_sub.(3, <<1, 0, 5, "rv64i2p1", 0, 5, "rv64i2p1_zba1p0", 0>>)
               ])
             ],
             "conflicting Tag_RISCV_arch attributes in .riscv.attributes Tag_symbol subsection"},
            {"attr_sec_only_self_conflict.so",
             [mk_vendor_blob.([mk_sub.(2, <<1, 0, 5, "rv64i2p1", 0, 5, "rv64i2p1_zba1p0", 0>>)])],
             "conflicting Tag_RISCV_arch attributes in .riscv.attributes Tag_section subsection"},
            {"attr_bad_base_ver.so", [build_riscv_attrs_blob(<<5, "rv64i9p0", 0>>)],
             "unsupported version 9p0"},
            {"attr_incompat_f_zfinx.so",
             [build_riscv_attrs_blob(<<5, "rv64i2p1_f2p2_zicsr2p0_zfinx1p0", 0>>)],
             "incompatible RISC-V extensions"},
            {"attr_incompat_zcd_zcmp.so",
             [build_riscv_attrs_blob(<<5, "rv64i2p1_zcd1p0_zcmp1p0", 0>>)],
             "incompatible RISC-V extensions"},
            {"attr_rv32_only_zcf.so", [build_riscv_attrs_blob(<<5, "rv64i2p1_zcf1p0", 0>>)],
             "only supported on rv32"},
            {"attr_noncanon_order_vc.so",
             [build_riscv_attrs_blob(<<5, "rv64i2p1_v1p0_c2p0", 0>>)],
             "non-canonical extension order"},
            {"attr_noncanon_order_xz.so",
             [build_riscv_attrs_blob(<<5, "rv64i2p1_xa1p0_zbb1p0", 0>>)],
             "non-canonical extension order"},
            {"attr_bad_unaligned_2.so", [build_riscv_attrs_blob(<<5, "rv64i2p1", 0, 6, 2>>)],
             "invalid Tag_RISCV_unaligned_access value 2"},
            {"attr_bad_atomic_abi_4.so", [build_riscv_attrs_blob(<<5, "rv64i2p1", 0, 14, 4>>)],
             "invalid Tag_RISCV_atomic_abi value 4"},
            {"attr_bad_x3_reg_4.so", [build_riscv_attrs_blob(<<5, "rv64i2p1", 0, 16, 4>>)],
             "invalid Tag_RISCV_x3_reg_usage value 4"},
            {"attr_bad_stack_align_3.so", [build_riscv_attrs_blob(<<5, "rv64i2p1", 0, 4, 3>>)],
             "invalid Tag_RISCV_stack_align value 3"},
            {"attr_bad_stack_align_12.so", [build_riscv_attrs_blob(<<5, "rv64i2p1", 0, 4, 12>>)],
             "invalid Tag_RISCV_stack_align value 12"},
            {"attr_conflict_atomic_abi.so",
             [build_riscv_attrs_blob(<<5, "rv64i2p1", 0, 14, 1, 14, 3>>)],
             "conflicting Tag_RISCV_atomic_abi attributes"},
            {"attr_conflict_stack_align.so",
             [build_riscv_attrs_blob(<<5, "rv64i2p1", 0, 4, 16, 4, 32>>)],
             "conflicting Tag_RISCV_stack_align attributes"},
            {"attr_conflict_unaligned.so",
             [build_riscv_attrs_blob(<<5, "rv64i2p1", 0, 6, 0, 6, 1>>)],
             "conflicting Tag_RISCV_unaligned_access attributes"},
            {"attr_conflict_sec_atomic_abi.so",
             [mk_vendor_blob.([valid_file_sub, mk_sub.(2, <<1, 0, 14, 1, 14, 3>>)])],
             "conflicting Tag_RISCV_atomic_abi attributes in .riscv.attributes Tag_section subsection"},
            {"attr_conflict_two_sec_same_idx_atomic_abi.so",
             [
               mk_vendor_blob.([
                 valid_file_sub,
                 mk_sub.(2, <<1, 0, 14, 1>>),
                 mk_sub.(2, <<1, 0, 14, 3>>)
               ])
             ],
             "conflicting Tag_RISCV_atomic_abi attributes for Tag_section index 1 in .riscv.attributes Tag_section subsection"},
            {"attr_conflict_two_sec_overlap_idx_atomic_abi.so",
             [
               mk_vendor_blob.([
                 valid_file_sub,
                 mk_sub.(2, <<1, 2, 0, 14, 1>>),
                 mk_sub.(2, <<2, 3, 0, 14, 3>>)
               ])
             ],
             "conflicting Tag_RISCV_atomic_abi attributes for Tag_section index 2 in .riscv.attributes Tag_section subsection"},
            {"attr_conflict_two_sym_same_idx_atomic_abi.so",
             [
               mk_vendor_blob.([
                 valid_file_sub,
                 mk_sub.(3, <<1, 0, 14, 1>>),
                 mk_sub.(3, <<1, 0, 14, 3>>)
               ])
             ],
             "conflicting Tag_RISCV_atomic_abi attributes for Tag_symbol index 1 in .riscv.attributes Tag_symbol subsection"},
            {"attr_conflict_two_spans_sec_idx_atomic_abi.so",
             [
               mk_vendor_blob.([valid_file_sub, mk_sub.(2, <<1, 0, 14, 1>>)]),
               mk_vendor_blob.([mk_sub.(2, <<1, 0, 14, 3>>)])
             ],
             "conflicting Tag_RISCV_atomic_abi attributes for Tag_section index 1 in .riscv.attributes Tag_section subsection"},
            {"attr_incompat_standalone_zvl.so",
             [build_riscv_attrs_blob(<<5, "rv64i2p1_zvl128b1p0", 0>>)],
             "incompatible RISC-V extensions"},
            {"attr_incompat_zvefoo_zvl.so",
             [build_riscv_attrs_blob(<<5, "rv64i2p1_zvefoo1p0_zvl128b1p0", 0>>)],
             "incompatible RISC-V extensions"},
            {"attr_incompat_zfinx_zvfbfa.so",
             [build_riscv_attrs_blob(<<5, "rv64i2p1_zfinx1p0_zvfbfa0p1", 0>>)],
             "incompatible RISC-V extensions"},
            {"attr_incompat_zcd_xqccmp.so",
             [build_riscv_attrs_blob(<<5, "rv64i2p1_zcd1p0_xqccmp0p3", 0>>)],
             "incompatible RISC-V extensions"},
            {"attr_incompat_zcmp_xqccmp.so",
             [build_riscv_attrs_blob(<<5, "rv64i2p1_zcmp1p0_xqccmp0p3", 0>>)],
             "incompatible RISC-V extensions"},
            {"attr_rv32_only_xwchc.so", [build_riscv_attrs_blob(<<5, "rv64i2p1_xwchc2p2", 0>>)],
             "only supported on rv32"}
          ] do
        p = write_elf.(name, build_synthetic_elf64(riscv_attrs_bins: attr_bins))
        assert {:error, err1} = Toolchain.extract_elf64_riscv_arch_string(p)

        assert err1 =~ expected_sub,
               "expected #{name} error #{inspect(err1)} to match #{expected_sub}"

        assert {:error, err2} = Toolchain.extract_elf64_riscv_arch_requirements(p)
        assert err2 =~ expected_sub

        assert {:error, err3} =
                 Toolchain.verify_elf64_standalone_binary(p,
                   expected_arch: :riscv64,
                   require_riscv_attributes: true
                 )

        assert err3 =~ expected_sub
      end

      # Negative PT_RISCV_ATTRIBUTES cases: malformed stripped segment, conflicting stripped segments,
      # and conflicting SHT_RISCV_ATTRIBUTES vs PT_RISCV_ATTRIBUTES in the same binary!
      for {name, synth_opts, expected_sub} <- [
            {"phdr_malformed_stripped.so",
             [
               strip_sections: true,
               gnu_hash_mode: :chain,
               defined_syms: [{"dfm_entry", 1}],
               riscv_attrs_bins: [build_riscv_attrs_blob(<<5, "rv64_", 0>>)],
               riscv_attrs_phdr: true
             ], "empty or malformed Tag_RISCV_arch"},
            {"phdr_conflict_stripped.so",
             [
               strip_sections: true,
               gnu_hash_mode: :chain,
               defined_syms: [{"dfm_entry", 1}],
               riscv_attrs_bins: [
                 build_riscv_attrs_blob(<<5, "rv64i2p1", 0>>),
                 build_riscv_attrs_blob(<<5, "rv64i2p1_v1p0", 0>>)
               ],
               riscv_attrs_phdr: true
             ], "conflicting Tag_RISCV_arch"},
            {"sec_vs_phdr_conflict.so",
             [
               riscv_attrs_bins: [build_riscv_attrs_blob(<<5, "rv64i2p1", 0>>)],
               riscv_attrs_phdr_bins: [build_riscv_attrs_blob(<<5, "rv64i2p1_v1p0", 0>>)]
             ], "conflicting Tag_RISCV_arch"}
          ] do
        p = write_elf.(name, build_synthetic_elf64(synth_opts))
        assert {:error, p_err1} = Toolchain.extract_elf64_riscv_arch_string(p)
        assert p_err1 =~ expected_sub
        assert {:error, p_err2} = Toolchain.extract_elf64_riscv_arch_requirements(p)
        assert p_err2 =~ expected_sub

        assert {:error, p_err3} =
                 Toolchain.verify_elf64_standalone_binary(p,
                   expected_arch: :riscv64,
                   require_riscv_attributes: true
                 )

        assert p_err3 =~ expected_sub
      end
    end

    test "valid_rv64_builtins_obj?/2 enforces STB_GLOBAL/WEAK, STT_FUNC, SHF_ALLOC|SHF_EXECINSTR, and bounds" do
      synth_obj_dir = fresh_temp_dir("dfm_rv_synth_builtins")
      ok_obj = Path.join(synth_obj_dir, "ok.o")
      File.write!(ok_obj, build_synthetic_rv64_builtins_obj([]))
      assert Toolchain.valid_rv64_builtins_obj?(ok_obj, 0x4)

      weak_obj = Path.join(synth_obj_dir, "weak.o")
      File.write!(weak_obj, build_synthetic_rv64_builtins_obj(st_bind: 2))
      assert Toolchain.valid_rv64_builtins_obj?(weak_obj, 0x4)

      rvc_obj = Path.join(synth_obj_dir, "rvc_ok.o")
      File.write!(rvc_obj, build_synthetic_rv64_builtins_obj(e_flags: 0x5))
      assert Toolchain.valid_rv64_builtins_obj?(rvc_obj, 0x4)

      for {name, bad_opts, expected_abi_flag} <- [
            {"local_bind.o", [st_bind: 0], 0x4},
            {"obj_type.o", [st_type: 1], 0x4},
            {"oob_shndx.o", [st_shndx: 99], 0x4},
            {"abs_shndx.o", [st_shndx: 0xFFF1], 0x4},
            {"nonexec_sec.o", [text_sh_flags: 0x2], 0x4},
            {"nonalloc_sec.o", [text_sh_flags: 0x4], 0x4},
            {"nobits_sec.o", [text_sh_type: 8], 0x4},
            {"zero_size.o", [st_size: 0], 0x4},
            {"oob_range.o", [st_value: 56, st_size: 16, text_sh_size: 64], 0x4},
            {"eflags_rve.o", [e_flags: 0x08], 0x0},
            {"eflags_tso.o", [e_flags: 0x10], 0x0},
            {"eflags_ilp32.o", [e_flags: 0x20], 0x0},
            {"eflags_rve_d.o", [e_flags: 0x0C], 0x4},
            {"eflags_tso_d.o", [e_flags: 0x14], 0x4},
            {"eflags_ilp32_d.o", [e_flags: 0x24], 0x4},
            {"eflags_ilp32_f.o", [e_flags: 0x22], 0x2}
          ] do
        p = Path.join(synth_obj_dir, name)
        File.write!(p, build_synthetic_rv64_builtins_obj(bad_opts))

        refute Toolchain.valid_rv64_builtins_obj?(p, expected_abi_flag),
               "expected #{name} to be rejected"
      end
    end
  end
end

defmodule DarkFlameMaster.Riscv64AotEnvTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.{AOT, Codegen, Dynamic, Toolchain}
  alias DarkFlameMaster.Riscv64AotTest.RiscvSampleKernels

  defp fresh_env_dir(prefix) do
    rand = :crypto.strong_rand_bytes(6) |> Base.encode16(case: :lower)
    dir = Path.join(System.tmp_dir!(), "#{prefix}_#{rand}")
    File.mkdir_p!(dir)
    on_exit(fn -> File.rm_rf(dir) end)
    dir
  end

  defp with_env(vars, fun) do
    prevs = Map.new(vars, fn {k, _} -> {k, System.get_env(k)} end)

    Enum.each(vars, fn
      {k, nil} -> System.delete_env(k)
      {k, v} -> System.put_env(k, v)
    end)

    try do
      fun.()
    after
      Enum.each(prevs, fn
        {k, nil} -> System.delete_env(k)
        {k, v} -> System.put_env(k, v)
      end)
    end
  end

  test "emit_multistage_body honors standalone_gemm: false override when DFM_TARGET_TRIPLE is riscv64" do
    with_env(%{"DFM_TARGET_TRIPLE" => "riscv64-unknown-linux-gnu"}, fn ->
      a = Nx.template({32, 32}, :f32)
      b = Nx.template({32, 32}, :f32)
      opts = [device: :cpu, standalone_gemm: false]
      {graph, _} = Dynamic.build_graph(&RiscvSampleKernels.gemm_nn/2, [a, b], opts)

      assert Codegen.CPU.needs_cpu_ctx?(graph, opts)
      src = Codegen.generate(graph, opts)
      assert src =~ "from linalg.matmul import matmul"
      assert src =~ "var _cpu_ctx = Pointer[_DfmCpuCtx, MutAnyOrigin]"
      refute src =~ "_ = cpu_ctx_addr"
    end)
  end

  test "triple-overridden AOT specs do not leak global DFM_TARGET_* env vars and respect top-level triple during preflight" do
    {:ok, mojo} = Toolchain.find_mojo()
    bundled_lld = Toolchain.find_mojo_bundled_lld(mojo)
    assert is_binary(bundled_lld)
    dir1 = fresh_env_dir("dfm_rv_env_iso_1")
    dir2 = fresh_env_dir("dfm_rv_env_iso_2")

    # 1. Global DFM_TARGET_FEATURES="+neon" and DFM_TARGET_ABI="lp64d" must NOT leak into a
    #    per-spec triple override targeting x86_64-unknown-linux-gnu.
    with_env(
      %{
        "DFM_TARGET_TRIPLE" => "riscv64-unknown-linux-gnu",
        "DFM_TARGET_FEATURES" => "+neon",
        "DFM_TARGET_ABI" => "lp64d"
      },
      fn ->
        {:ok, _} =
          AOT.precompile(
            [
              {RiscvSampleKernels, :fft_1d, [Nx.template({32}, :f32)],
               [device: :cpu, target_triple: "x86_64-unknown-linux-gnu", cross_cc: bundled_lld]}
            ],
            output_dir: dir1
          )

        manifest = Toolchain.read_manifest(dir1)
        [meta] = Map.values(manifest.target_meta)
        assert "--target-triple" in meta.target_flags
        assert "x86_64-unknown-linux-gnu" in meta.target_flags
        refute "+neon" in meta.target_flags
        refute "lp64d" in meta.target_flags
      end
    )

    # 2. Genuinely discriminating preflight override check: with a foreign DFM_TARGET_TRIPLE in
    #    env, top-level native host triple + per-spec target_cpu: "native" MUST succeed (would
    #    raise cross-native error if Dynamic.normalize_opts! consulted env DFM_TARGET_TRIPLE).
    host_triple =
      case Toolchain.host_os_arch_abi() do
        "darwin-aarch64-" <> _ -> "arm64-apple-darwin"
        "darwin-x86_64-" <> _ -> "x86_64-apple-darwin"
        "linux-x86_64-gnu" <> _ -> "x86_64-unknown-linux-gnu"
        "linux-aarch64-gnu" <> _ -> "aarch64-unknown-linux-gnu"
        "linux-riscv64-gnu" <> _ -> "riscv64-unknown-linux-gnu"
        "linux-x86_64-musl" -> "x86_64-unknown-linux-musl"
        "linux-aarch64-musl" -> "aarch64-unknown-linux-musl"
        "linux-riscv64-musl" -> "riscv64-unknown-linux-musl"
        _ -> nil
      end

    foreign =
      if String.starts_with?(Toolchain.host_os_arch_abi(), "linux-riscv64-gnu"),
        do: "x86_64-unknown-linux-gnu",
        else: "riscv64-unknown-linux-gnu"

    if is_binary(host_triple) do
      with_env(%{"DFM_TARGET_TRIPLE" => foreign}, fn ->
        {:ok, _} =
          AOT.precompile(
            [
              {RiscvSampleKernels, :fft_1d, [Nx.template({32}, :f32)],
               [device: :cpu, target_cpu: "native"]}
            ],
            output_dir: dir2,
            target_triple: host_triple
          )

        manifest = Toolchain.read_manifest(dir2)
        [meta] = Map.values(manifest.target_meta)
        assert meta.native_host_cpu == true
      end)
    end

    # 3. Raw {:mojo, ...} AOT specs must validate :target_abi against top-level target_triple
    #    rather than discarded env DFM_TARGET_TRIPLE (even when env holds an invalid triple!).
    dir3 = fresh_env_dir("dfm_rv_env_mojo_spec")

    mojo_src = """
    @export("dfm_env_mojo_noop")
    def dfm_env_mojo_noop() abi("C") -> Int32:
        return 0
    """

    cross_rv =
      if String.starts_with?(Toolchain.host_os_arch_abi(), "linux-riscv64-gnu"),
        do: "riscv64-unknown-linux-musl",
        else: "riscv64-unknown-linux-gnu"

    with_env(%{"DFM_TARGET_TRIPLE" => "riscv64-linux-android"}, fn ->
      {:ok, summary} =
        AOT.precompile(
          [{:mojo, mojo_src, [symbol: "dfm_env_mojo_noop", target_abi: "lp64d"]}],
          output_dir: dir3,
          target_triple: cross_rv,
          target_cpu: "sifive-u74",
          cross_cc: bundled_lld
        )

      assert summary.compiled == 1
    end)

    with_env(%{"DFM_TARGET_TRIPLE" => "riscv64-unknown-linux-gnu"}, fn ->
      assert :ok ==
               DarkFlameMaster.validate_compile_mojo_opts!(
                 [symbol: "dfm_env_mojo_x86", target_abi: "sysv"],
                 "AOT {:mojo, ...} spec",
                 default_target_triple: "x86_64-unknown-linux-gnu"
               )
    end)
  end

  test "compile_mojo rejects foreign DFM_TARGET_TRIPLE even after warm host kernel ETS caching" do
    src = """
    @export("dfm_env_warm_fn")
    def dfm_env_warm_fn() abi("C") -> Int32:
        return 7
    """

    {:ok, _host_kernel} = DarkFlameMaster.compile_mojo(src, symbol: "dfm_env_warm_fn")

    foreign =
      if String.starts_with?(Toolchain.host_os_arch_abi(), "linux-riscv64-gnu"),
        do: "x86_64-unknown-linux-gnu",
        else: "riscv64-unknown-linux-gnu"

    with_env(%{"DFM_TARGET_TRIPLE" => foreign}, fn ->
      assert {:error, msg} = DarkFlameMaster.compile_mojo(src, symbol: "dfm_env_warm_fn")
      assert msg =~ "cannot be loaded on host"
    end)
  end

  test "validate_precompiled_entries_target strictly enforces RISC-V float ABI metadata under clean env" do
    dir = fresh_env_dir("dfm_rv_manifest_abi_read")

    base_manifest_for = fn os_arch_abi, target_meta ->
      entries = Map.new(target_meta, fn {k, _} -> {k, "libdfm_#{k}.so"} end)

      %{
        version: 2,
        cache_schema: Toolchain.cache_schema(),
        nif_abi: Toolchain.nif_abi(),
        os_arch_abi: os_arch_abi,
        runtime_required: false,
        entries: entries,
        target_meta: target_meta
      }
    end

    base_manifest = fn target_meta ->
      base_manifest_for.("linux-riscv64-gnu2.27", target_meta)
    end

    mk_meta = fn eff, flags ->
      %{
        device: :cpu,
        standalone: true,
        effective_target: eff,
        target_flags: flags,
        native_host_cpu: false,
        apple_metal4_mma: false,
        required_cpu_features: [],
        required_cpu_constraints: []
      }
    end

    with_env(
      %{
        "DFM_TARGET_TRIPLE" => nil,
        "DFM_TARGET_CPU" => nil,
        "DFM_TARGET_FEATURES" => nil,
        "DFM_TARGET_ABI" => nil
      },
      fn ->
        # Positive controls: matching pair, joined --target-abi=lp64d, and strict token boundary
        # (--target-abi-extra is ignored without colliding with --target-abi).
        ok_joined =
          base_manifest.(%{
            "k1" =>
              mk_meta.(
                "--target-triple riscv64-unknown-linux-gnu\n--target-abi-extra foo\n--target-abi lp64d",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi=lp64d"]
              )
          })

        assert :ok == Toolchain.validate_precompiled_entries_target(ok_joined, dir, [])

        assert :ok ==
                 Toolchain.validate_precompiled_entries_target(ok_joined, dir,
                   target_abi: "lp64d"
                 )

        assert {:error, joined_abi_mismatch} =
                 Toolchain.validate_precompiled_entries_target(ok_joined, dir, target_abi: "lp64")

        assert joined_abi_mismatch =~ "was not built with requested --target-abi lp64"

        # Equivalent implicit Linux triples (e.g. riscv64-linux vs riscv64-unknown-linux-gnu)
        # normalize via OS/arch/libc family and pass across all 3 Linux architectures.
        for {abi, short_triple, full_triple, extra_flags, extra_eff} <- [
              {"linux-riscv64-gnu2.27", "riscv64-linux", "riscv64-unknown-linux-gnu",
               ["--target-abi", "lp64d"], " --target-abi lp64d"},
              {"linux-x86_64-gnu2.31", "x86_64-linux", "x86_64-unknown-linux-gnu", [], ""},
              {"linux-aarch64-gnu2.31", "aarch64-linux", "aarch64-unknown-linux-gnu", [], ""}
            ] do
          implicit_manifest =
            base_manifest_for.(abi, %{
              "k1" =>
                mk_meta.(
                  "--target-triple #{full_triple}#{extra_eff}",
                  ["--target-triple", short_triple] ++ extra_flags
                )
            })

          assert :ok == Toolchain.validate_precompiled_entries_target(implicit_manifest, dir, []),
                 "expected #{short_triple} vs #{full_triple} to pass triple consistency"
        end

        # Same-source equivalent Linux triple spellings (e.g. riscv64-linux +
        # riscv64-unknown-linux-gnu) normalize via canonical platform family just like
        # cross-source checks, while conflicting or malformed same-source triples reject.
        same_source_equiv_flags =
          base_manifest.(%{
            "k1" =>
              mk_meta.(
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d",
                [
                  "--target-triple",
                  "riscv64-linux",
                  "--target-triple",
                  "riscv64-unknown-linux-gnu",
                  "--target-abi",
                  "lp64d"
                ]
              )
          })

        assert :ok ==
                 Toolchain.validate_precompiled_entries_target(same_source_equiv_flags, dir, [])

        same_source_equiv_eff =
          base_manifest.(%{
            "k1" =>
              mk_meta.(
                "--target-triple riscv64-linux --target-triple riscv64-unknown-linux-gnu --target-abi lp64d",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"]
              )
          })

        assert :ok ==
                 Toolchain.validate_precompiled_entries_target(same_source_equiv_eff, dir, [])

        # Vendor-position *-musl-linux triples normalize to :musl (matching Clang/Mojo),
        # and macosx* Darwin triples normalize to {:darwin, arch, :macos}.
        for {abi, musl_short, musl_full, extra_flags, extra_eff} <- [
              {"linux-riscv64-musl", "riscv64-musl-linux", "riscv64-unknown-linux-musl",
               ["--target-abi", "lp64d"], " --target-abi lp64d"},
              {"linux-x86_64-musl", "x86_64-musl-linux", "x86_64-unknown-linux-musl", [], ""},
              {"linux-aarch64-musl", "aarch64-musl-linux", "aarch64-unknown-linux-musl", [], ""}
            ] do
          assert :musl == Toolchain.target_triple_env(musl_short)

          musl_manifest =
            base_manifest_for.(abi, %{
              "k1" =>
                mk_meta.(
                  "--target-triple #{musl_full}#{extra_eff}",
                  ["--target-triple", musl_short] ++ extra_flags
                )
            })

          assert :ok == Toolchain.validate_precompiled_entries_target(musl_manifest, dir, [])
        end

        for {abi, mac_triple, darwin_triple} <- [
              {"darwin-aarch64-macos14", "arm64-apple-macosx14.0.0", "arm64-apple-darwin23.0.0"},
              {"darwin-aarch64-macos14", "arm64-apple-macosx14", "arm64-apple-macosx14.0"},
              {"darwin-aarch64-macos14", "arm64-apple-macosx14.1.2.3",
               "arm64-apple-macosx14.1.2"},
              {"darwin-aarch64-macos14", "arm64-apple-macosx14.0.0.5", "arm64-apple-macosx14"},
              {"darwin-aarch64-macos14", "arm64-apple-darwin23.6.0.5", "arm64-apple-macosx14.0"},
              {"darwin-aarch64-macos27", "arm64-apple-macosx", "arm64-apple-darwin27.2.0"},
              {"darwin-aarch64-macos27", "arm64-apple-darwin27.1.2.3",
               "arm64-apple-macosx27.1.2"},
              {"darwin-aarch64-macos14", "aarch64-apple-macosx14", "arm64-apple-darwin23.0.0"},
              {"darwin-x86_64-macos15", "x86_64-apple-macosx15.0", "x86_64-apple-darwin24.0.0"}
            ] do
          assert :darwin == Toolchain.target_triple_os(mac_triple)

          mac_manifest =
            base_manifest_for.(abi, %{
              "k1" =>
                mk_meta.(
                  "--target-triple #{mac_triple}",
                  ["--target-triple", darwin_triple]
                )
            })

          assert :ok == Toolchain.validate_precompiled_entries_target(mac_manifest, dir, [])
        end

        # Equivalent normalized macosx14 / macosx14.0 deduplicate within the same source.
        mac_same_source_manifest =
          base_manifest_for.("darwin-aarch64-macos14", %{
            "k1" =>
              mk_meta.(
                "--target-triple arm64-apple-macosx14 --target-triple arm64-apple-macosx14.0",
                [
                  "--target-triple",
                  "arm64-apple-macosx14",
                  "--target-triple",
                  "arm64-apple-macosx14.0"
                ]
              )
          })

        assert :ok ==
                 Toolchain.validate_precompiled_entries_target(mac_same_source_manifest, dir, [])

        # Contradictory, ABI-suffixed, and LLVM environment vendor-position triples MUST fail.
        for bad_triple <- [
              "x86_64-musl-linux-gnu",
              "x86_64-gnu-linux-musl",
              "x86_64-android-linux",
              "riscv64-uclibc-linux",
              "x86_64-gnux32-linux",
              "x86_64-gnueabihf-linux",
              "x86_64-gnueabi-linux",
              "riscv64-gnuabi64-linux",
              "riscv64-gnuabin32-linux",
              "aarch64-gnu_ilp32-linux",
              "aarch64-musleabihf-linux",
              "x86_64-musleabi-linux",
              "x86_64-muslx32-linux",
              "riscv64-musleabi-linux",
              "x86_64-mlibc-linux",
              "x86_64-msvc-linux",
              "x86_64-itanium-linux",
              "x86_64-cygnus-linux",
              "x86_64-coreclr-linux",
              "x86_64-code16-linux",
              "x86_64-simulator-linux",
              "x86_64-macabi-linux",
              "x86_64-llvm-linux",
              "aarch64-pauthtest-linux",
              "x86_64-opencl-linux",
              "x86_64-vulkan-linux",
              "x86_64-pixel-linux",
              "x86_64-macho-linux",
              "x86_64-elf-linux",
              "x86_64-fooelf-linux",
              "x86_64-fooelf-linux-gnu",
              "x86_64-foomacho-linux",
              "x86_64-foocoff-linux",
              "x86_64-foowasm-linux",
              "x86_64-fooxcoff-linux",
              "x86_64-foodxcontainer-linux",
              "x86_64-foogoff-linux",
              "x86_64-foospirv-linux",
              "x86_64-computelab-linux",
              "x86_64-compute-linux-gnu",
              "x86_64-gnu-linux-gnu",
              "x86_64-freebsd14-linux",
              "x86_64-freebsd14-linux-gnu",
              "x86_64-shadermodel6.8-linux",
              "x86_64-windows-linux",
              "x86_64-wasi-linux",
              "x86_64-openbsd-linux",
              "x86_64-darwin23-linux",
              "arm64-linux-macosx14",
              "arm64-ios17-macosx14",
              "arm64-tvos17-macosx14",
              "arm64-visionos2-macosx14",
              "arm64-fooelf-macosx14",
              "arm64-foomacho-macosx14",
              "arm64-gnu2.17-macosx14.0",
              "arm64-macabi-macosx14.0",
              "x86_64-uclibceabi-linux"
            ] do
          assert_raise ArgumentError, fn -> Toolchain.validate_target_triple!(bad_triple) end
        end

        # Non-RISC-V :target_abi option rejects control chars, leading/trailing whitespace, NUL, and quotes.
        for bad_abi <- ["sys\nv", "sysv\n", "\tgnu", " sysv ", "a\"b", "a'b", "a\0b", "a\x7fb"] do
          assert_raise ArgumentError, fn ->
            Toolchain.validate_target_abi!(bad_abi, "x86_64-unknown-linux-gnu")
          end
        end

        # Space-only :target_abi and :target_features normalize to nil like :target_triple/:target_cpu.
        assert nil == Toolchain.validate_target_abi!("   ", "riscv64-unknown-linux-gnu")
        assert nil == Toolchain.validate_target_features!("   ")
        assert nil == Toolchain.target_features(target_features: "   ")

        # Caller :target_cpu validation rejects leading option prefixes, control characters
        # (including tabs), and invalid UTF-8 with clean contextual ArgumentError messages.
        for bad_cpu <- [
              "--target-abi=lp64",
              "-target-features",
              "-o",
              "  --target-abi=lp64  ",
              "apple-m1\n",
              "\tapple-m1",
              <<0xFF>>,
              "apple-m1 --target-abi=lp64"
            ] do
          assert_raise ArgumentError, ~r/invalid :target_cpu/, fn ->
            Toolchain.classify_target_cpu_strict!(bad_cpu)
          end

          assert_raise ArgumentError, ~r/invalid :target_cpu/, fn ->
            Toolchain.target_cpu(target_cpu: bad_cpu)
          end
        end

        for bad_triple_ctrl <- [
              "riscv64-unknown-linux-gnu\n",
              " riscv64-unknown-linux-gnu ",
              <<0xFF>>
            ] do
          assert_raise ArgumentError, ~r/invalid or unsupported :target_triple/, fn ->
            Toolchain.validate_target_triple!(bad_triple_ctrl)
          end
        end

        # Toolchain.compile_opts_key/1 validates caller target options strictly before any warm
        # kernel cache lookup (covering Kernel.compile/2, GPU.compile_kernel/2, and env vars).
        for bad_key_opts <- [
              [target_cpu: "apple-m1\n"],
              [target_cpu: <<0xFF>>],
              [target_features: " +v "],
              [target_abi: "sysv\n"],
              [target_abi: " sysv "],
              [target_triple: "riscv64-unknown-linux-gnu\n"],
              [cross_cc: "clang\n"],
              [cross_cc: "\tclang"],
              [cross_cc: " clang "],
              [cross_cc: <<0xFF>>],
              [cross_cc: "\"unclosed"],
              [cross_cc: "\"\""],
              [target_triple: "riscv64-unknown-linux-gnu", cross_cc: <<0xFF>>],
              [aot_build: %{resolved_targets?: true, cross_cc: "\"unclosed"}]
            ] do
          assert_raise ArgumentError, fn ->
            Toolchain.compile_opts_key(bad_key_opts)
          end

          assert_raise ArgumentError, fn ->
            DarkFlameMaster.GPU.compile_kernel("// noop\n", bad_key_opts)
          end
        end

        for bad_env <- [
              %{"DFM_TARGET_CPU" => "apple-m1\n"},
              %{"DFM_TARGET_FEATURES" => " +v "},
              %{"DFM_TARGET_ABI" => "sysv\n"},
              %{"DFM_CROSS_CC" => "clang\n"},
              %{"DFM_CROSS_CC" => "\"unclosed"}
            ] do
          with_env(bad_env, fn ->
            assert_raise ArgumentError, fn ->
              Toolchain.compile_opts_key([])
            end
          end)
        end

        # Warm CPU kernel cache hit must still reject malformed caller target options.
        if match?({:ok, _}, Toolchain.find_mojo()) do
          warm_src = """
          @export("dfm_warm_opt_check")
          def dfm_warm_opt_check(x: Int64) abi("C") -> Int64:
              return x + 1
          """

          assert {:ok, _k1} =
                   DarkFlameMaster.Kernel.compile(warm_src, symbol: "dfm_warm_opt_check")

          assert {:ok, %{cached: true}} =
                   DarkFlameMaster.Kernel.compile(warm_src, symbol: "dfm_warm_opt_check")

          for bad_nil_warm_opts <- [
                [symbol: "dfm_warm_opt_check", target_cpu: "\t"],
                [symbol: "dfm_warm_opt_check", target_cpu: "\n"],
                [symbol: "dfm_warm_opt_check", target_features: "\t"],
                [symbol: "dfm_warm_opt_check", target_abi: "\n"],
                [symbol: "dfm_warm_opt_check", cross_cc: "\t"],
                [symbol: "dfm_warm_opt_check", cross_cc: "\n"]
              ] do
            assert_raise ArgumentError, fn ->
              DarkFlameMaster.Kernel.compile(warm_src, bad_nil_warm_opts)
            end
          end

          assert {:ok, _k_cc} =
                   DarkFlameMaster.Kernel.compile(warm_src,
                     symbol: "dfm_warm_opt_check",
                     cross_cc: "clang"
                   )

          assert {:ok, %{cached: true}} =
                   DarkFlameMaster.Kernel.compile(warm_src,
                     symbol: "dfm_warm_opt_check",
                     cross_cc: "clang"
                   )

          for bad_cc_warm_opts <- [
                [symbol: "dfm_warm_opt_check", cross_cc: "clang\n"],
                [symbol: "dfm_warm_opt_check", cross_cc: "\tclang"],
                [symbol: "dfm_warm_opt_check", cross_cc: " clang "],
                [symbol: "dfm_warm_opt_check", cross_cc: <<0xFF>>],
                [symbol: "dfm_warm_opt_check", cross_cc: "\"unclosed"]
              ] do
            assert_raise ArgumentError, fn ->
              DarkFlameMaster.Kernel.compile(warm_src, bad_cc_warm_opts)
            end
          end

          if is_binary(warm_cpu = Toolchain.default_aot_target_cpu()) do
            assert {:ok, _k_cpu} =
                     DarkFlameMaster.Kernel.compile(warm_src,
                       symbol: "dfm_warm_opt_check",
                       target_cpu: warm_cpu
                     )

            assert {:ok, %{cached: true}} =
                     DarkFlameMaster.Kernel.compile(warm_src,
                       symbol: "dfm_warm_opt_check",
                       target_cpu: warm_cpu
                     )

            for bad_cpu_warm_opts <- [
                  [symbol: "dfm_warm_opt_check", target_cpu: "#{warm_cpu}\n"],
                  [symbol: "dfm_warm_opt_check", target_cpu: "\t#{warm_cpu}"],
                  [symbol: "dfm_warm_opt_check", target_cpu: <<0xFF>>],
                  [symbol: "dfm_warm_opt_check", target_features: " +v "],
                  [symbol: "dfm_warm_opt_check", target_abi: "sysv\n"]
                ] do
              assert_raise ArgumentError, fn ->
                DarkFlameMaster.Kernel.compile(warm_src, bad_cpu_warm_opts)
              end
            end
          end
        end

        # Feature list validation rejects non-tab C0/DEL/C1 control chars, padded disables,
        # uppercase tokens, malformed experimental- suffixes, and -target-* option tokens.
        for bad_feat <- [
              "+v,\x00-zba",
              "+v,\x07-zba",
              "+v,\u0085-zba",
              "+zba,-zba ,+i",
              "+zba,-zba\t,+i",
              "+zba, -zba,+i",
              "+zba, -zbb",
              " +v",
              "+x.Foo",
              "+experimental-.foo",
              "+experimental-",
              "-target-features",
              "-target-abi"
            ] do
          refute DarkFlameMaster.Hardware.valid_feature_list_string?(bad_feat),
                 "expected #{inspect(bad_feat)} to fail valid_feature_list_string?/1"

          assert_raise ArgumentError, ~r/invalid :target_features/, fn ->
            Toolchain.target_features(target_features: bad_feat)
          end
        end

        assert "+m,+a,+f,+d,+c" == Toolchain.target_features(target_features: "+m,+a,+f,+d,+c")
        assert nil == Toolchain.target_features(target_features: "")

        # Real vendors (including 4-part vendors whose prefix happens to match an env keyword
        # such as computelab) and legal 3-part Linux env shorthands remain accepted.
        for ok_vendor_triple <- [
              "x86_64-pc-linux",
              "x86_64-pc-linux-gnu",
              "riscv64-mti-linux",
              "x86_64-alpine-linux",
              "riscv64-alpine-linux-musl",
              "riscv64-computelab-linux-gnu",
              "x86_64-computelab-linux-gnu",
              "x86_64-gnu-linux",
              "x86_64-musl-linux",
              "arm64-apple-macosx14"
            ] do
          assert ok_vendor_triple == Toolchain.validate_target_triple!(ok_vendor_triple)
        end

        # Unrelated value-taking Mojo option arguments (such as -I, --lld-path,
        # -mojo-search-paths, --external-libasan) MUST NOT false-reject as quoted target flags.
        for opt_flag <- ["-I", "--lld-path", "-mojo-search-paths", "--external-libasan"] do
          valid_opt_manifest =
            base_manifest.(%{
              "k1" =>
                mk_meta.(
                  "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d",
                  [
                    opt_flag,
                    "'--assets'",
                    "--target-triple",
                    "riscv64-unknown-linux-gnu",
                    "--target-abi",
                    "lp64d"
                  ]
                )
            })

          assert :ok ==
                   Toolchain.validate_precompiled_entries_target(valid_opt_manifest, dir, [])
        end

        # Consumed non-target option values MUST NOT satisfy explicit caller target requests.
        for {label, flags, req_opts} <- [
              {"dash_i_abi_eq", ["-I", "--target-abi=lp64"], [target_abi: "lp64"]},
              {"dash_i_abi_sep", ["-I", "--target-abi", "lp64"], [target_abi: "lp64"]},
              {"dash_i_triple_eq", ["-I", "-target-triple=x86_64-linux"],
               [target_triple: "x86_64-linux"]},
              {"dash_i_feats_eq", ["-I", "-target-features=+v"], [target_features: "+v"]},
              {"lld_path_abi_eq", ["--lld-path", "--target-abi=lp64"], [target_abi: "lp64"]}
            ] do
          consumed_manifest =
            base_manifest.(%{
              "k1" =>
                mk_meta.(
                  "--target-triple riscv64-unknown-linux-gnu\n--target-abi lp64d",
                  flags
                )
            })

          assert {:error, err} =
                   Toolchain.validate_precompiled_entries_target(
                     consumed_manifest,
                     dir,
                     req_opts
                   ),
                 "expected consumed option value #{label} to fail explicit target check"

          assert err =~ "was not built with requested"
        end

        # Untrimmed or control-containing caller :target_abi MUST raise at load time too.
        sysv_manifest =
          base_manifest_for.("linux-x86_64-gnu2.31", %{
            "k1" =>
              mk_meta.(
                "--target-triple x86_64-unknown-linux-gnu --target-abi sysv",
                ["--target-triple", "x86_64-unknown-linux-gnu", "--target-abi", "sysv"]
              )
          })

        for bad_req_abi <- ["sysv\n", " sysv ", "\tsysv"] do
          assert_raise ArgumentError, fn ->
            Toolchain.validate_precompiled_entries_target(sysv_manifest, dir,
              target_abi: bad_req_abi
            )
          end
        end

        rv_ok_manifest =
          base_manifest.(%{
            "k1" =>
              mk_meta.(
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"]
              )
          })

        assert_raise ArgumentError, fn ->
          Toolchain.validate_precompiled_entries_target(rv_ok_manifest, dir,
            target_abi: " lp64d "
          )
        end

        assert_raise ArgumentError, ~r/invalid :target_cpu/, fn ->
          Toolchain.validate_precompiled_entries_target(rv_ok_manifest, dir,
            target_cpu: "--target-abi=lp64"
          )
        end

        # Unified option-boundary walking: a --target-features value that looks like a
        # non-target option (-o, -j, -lld-path) MUST NOT make extract_flag_values_strict/2
        # skip a following --target-abi or --target-triple flag!
        for {label, flags, req_opts, expected_sub} <- [
              {"feat_dash_o_abi_mismatch", ["--target-features", "-o", "--target-abi=lp64"],
               [target_abi: "lp64"], "inconsistent RISC-V --target-abi metadata"},
              {"feat_dash_j_abi_mismatch", ["--target-features", "-j", "--target-abi=lp64"],
               [target_abi: "lp64"], "inconsistent RISC-V --target-abi metadata"},
              {"feat_dash_lld_abi_mismatch",
               ["--target-features", "-lld-path", "--target-abi=lp64"], [target_abi: "lp64"],
               "inconsistent RISC-V --target-abi metadata"},
              {"feat_dash_o_triple_mismatch",
               ["--target-features", "-o", "--target-triple=x86_64-linux"],
               [target_triple: "x86_64-linux"], "inconsistent --target-triple metadata"},
              {"feat_dash_j_triple_mismatch",
               ["--target-features", "-j", "--target-triple=x86_64-linux"],
               [target_triple: "x86_64-linux"], "inconsistent --target-triple metadata"},
              {"cpu_sep_opt_abi", ["--target-cpu", "--target-abi=lp64"], [],
               "empty or malformed --target-cpu"},
              {"cpu_sep_opt_features", ["--target-cpu", "-target-features"], [],
               "empty or malformed --target-cpu"},
              {"cpu_eq_opt_abi", ["--target-cpu=--target-abi=lp64"], [],
               "empty or malformed --target-cpu"},
              {"single_dash_cpu_sep_opt", ["-target-cpu", "--target-abi=lp64"], [],
               "empty or malformed --target-cpu"},
              {"single_dash_cpu_eq_opt", ["-target-cpu=-target-features"], [],
               "empty or malformed --target-cpu"},
              {"cpu_dangling", ["--target-cpu"], [], "dangling --target-cpu"},
              {"cpu_empty_eq", ["--target-cpu="], [], "empty or malformed --target-cpu"},
              {"cpu_spaced_malformed", ["--target-cpu sifive-u74"], [],
               "malformed quoted flag token"},
              {"cpu_conflicting_flags_req_first",
               ["--target-cpu", "sifive-u74", "--target-cpu=sifive-p550"],
               [target_cpu: "sifive-u74"], "conflicting --target-cpu entries in target_flags"},
              {"cpu_conflicting_flags_req_second",
               ["--target-cpu", "sifive-u74", "--target-cpu=sifive-p550"],
               [target_cpu: "sifive-p550"], "conflicting --target-cpu entries in target_flags"},
              {"cpu_conflicting_flags_no_req",
               ["--target-cpu", "sifive-u74", "--target-cpu", "sifive-x280"], [],
               "conflicting --target-cpu entries in target_flags"}
            ] do
          opt_manifest =
            base_manifest.(%{
              "k1" =>
                mk_meta.(
                  "--target-triple riscv64-unknown-linux-gnu\n--target-abi lp64d",
                  flags
                )
            })

          assert {:error, err} =
                   Toolchain.validate_precompiled_entries_target(opt_manifest, dir, req_opts),
                 "expected #{label} to fail validation"

          assert err =~ expected_sub,
                 "expected #{label} error #{inspect(err)} to match #{expected_sub}"
        end

        # Malformed or conflicting --target-cpu inside effective_target (and cross-source
        # target_flags vs effective_target --target-cpu mismatch) must also fail closed.
        for {label, eff_cpu_tail, flags, expected_sub} <- [
              {"eff_cpu_dangling", "\n--target-cpu", [], "dangling --target-cpu"},
              {"eff_cpu_empty_eq", "\n--target-cpu=", [], "empty or malformed --target-cpu"},
              {"eff_cpu_dash_o", "\n--target-cpu -o", [], "empty or malformed --target-cpu"},
              {"eff_cpu_single_dash_opt_val", "\n-target-cpu=--target-abi=lp64", [],
               "dangling --target-cpu"},
              {"eff_cpu_quoted_space", ~s(\n--target-cpu "bad cpu"), [],
               "empty or malformed --target-cpu"},
              {"eff_cpu_escaped_quoted", "\n" <> ~S(--target-\cpu="sifive-u74"), [],
               "malformed escaped flag token"},
              {"eff_cpu_conflicting_dup", "\n--target-cpu sifive-u74\n--target-cpu sifive-p550",
               [], "conflicting --target-cpu entries in effective_target"},
              {"eff_vs_flags_cpu_mismatch", "\n--target-cpu sifive-p550",
               ["--target-cpu", "sifive-u74"], "inconsistent --target-cpu metadata"},
              {"eff_cpu_native_with_false_flag", "\n--target-cpu=native", [],
               "inconsistent native_host_cpu metadata"},
              {"flags_cpu_native_with_false_flag", "", ["--target-cpu=native"],
               "inconsistent native_host_cpu metadata"},
              {"mixed_case_native_with_false_flag", "\n-target-cpu Native",
               ["--target-cpu", "Native"], "inconsistent native_host_cpu metadata"}
            ] do
          eff_cpu_manifest =
            base_manifest.(%{
              "k1" =>
                mk_meta.(
                  "--target-triple riscv64-unknown-linux-gnu\n--target-abi lp64d" <> eff_cpu_tail,
                  flags
                )
            })

          assert {:error, err} =
                   Toolchain.validate_precompiled_entries_target(eff_cpu_manifest, dir, []),
                 "expected #{label} to fail validation"

          assert err =~ expected_sub,
                 "expected #{label} error #{inspect(err)} to match #{expected_sub}"
        end

        # Even with allow_native_precompiled: true, native_host_cpu: false with explicit
        # --target-cpu=native is contradictory metadata and must fail closed.
        contradictory_native_manifest =
          base_manifest.(%{
            "k1" =>
              mk_meta.(
                "--target-triple riscv64-unknown-linux-gnu\n--target-abi lp64d\n--target-cpu=native",
                []
              )
          })

        assert {:error, native_meta_err} =
                 Toolchain.validate_precompiled_entries_target(contradictory_native_manifest, dir,
                   allow_native_precompiled: true
                 )

        assert native_meta_err =~ "inconsistent native_host_cpu metadata"

        # Consistent target_flags vs effective_target --target-features (including self-cancelling
        # sequences, Mojo + before - ordering, bundle synthesis, -c,-zcd,+zce, and CPU-implied
        # subsets) pass metadata validation (failing at most on host ISA/constraint support).
        for {abi, eff_ok, flags_ok} <- [
              {"linux-riscv64-gnu2.27",
               "--target-triple riscv64-unknown-linux-gnu --target-features +64bit,+i,-zk --target-abi lp64d",
               [
                 "--target-triple",
                 "riscv64-unknown-linux-gnu",
                 "--target-features",
                 "+zk,-zk",
                 "--target-abi",
                 "lp64d"
               ]},
              {"linux-riscv64-gnu2.27",
               "--target-triple riscv64-unknown-linux-gnu --target-features +64bit,+i,+zve64d,-v --target-abi lp64d",
               [
                 "--target-triple",
                 "riscv64-unknown-linux-gnu",
                 "--target-features",
                 "-v",
                 "--target-abi",
                 "lp64d"
               ]},
              {"linux-riscv64-gnu2.27",
               "--target-triple riscv64-unknown-linux-gnu --target-features -zkr,+zk --target-abi lp64d",
               [
                 "--target-triple",
                 "riscv64-unknown-linux-gnu",
                 "--target-features",
                 "-zkr,+zk",
                 "--target-abi",
                 "lp64d"
               ]},
              {"linux-riscv64-gnu2.27",
               "--target-triple riscv64-unknown-linux-gnu --target-features +zce,+64bit,+a,+d,+f,+i,+m,+zaamo,+zalrsc,+zca,+zicsr,+zifencei,+zmmul,-c,-zcd --target-abi lp64d",
               [
                 "--target-triple",
                 "riscv64-unknown-linux-gnu",
                 "--target-cpu",
                 "sifive-u74",
                 "--target-features",
                 "-c,-zcd,+zce",
                 "--target-abi",
                 "lp64d"
               ]},
              {"linux-x86_64-gnu2.31",
               "--target-triple x86_64-unknown-linux-gnu --target-features +sse2,-avx2",
               ["--target-triple", "x86_64-unknown-linux-gnu", "--target-features", "-avx2"]}
            ] do
          ok_feat_manifest = base_manifest_for.(abi, %{"k1" => mk_meta.(eff_ok, flags_ok)})

          case Toolchain.validate_precompiled_entries_target(ok_feat_manifest, dir, []) do
            :ok ->
              :ok

            {:error, msg} ->
              assert msg =~ "requires CPU ISA",
                     "expected only host ISA/constraint error for #{eff_ok}, got #{inspect(msg)}"
          end
        end

        for {arch, fl, eff} <- [
              {:riscv64, "+m,+a,+f,+d,+c,+zk,-zk", "+m,+a,+f,+d,+c,+64bit,+i,-zk"},
              {:riscv64, "+m,+a,+f,+d,+c,-zkr,+zk", "+m,+a,+f,+d,+c,+zk,+64bit,+i,-zkr"},
              {:riscv64, "-zkr,+zk", "-zkr,+zk"},
              {:riscv64, "+m,+a,+f,+d,+c,+zk,-zkn", "+m,+a,+f,+d,+c,+zk,+64bit,+i,-zkn"},
              {:riscv64, "+zcd", "+c,+d"},
              {:riscv64, "+b", "+zba,+zbb,+zbs"},
              {:riscv64, "+zca", "+d,+zca"},
              {:riscv64, "+zce", "+d,+zce"},
              {:riscv64, "-c", "+d,+zca"},
              {:riscv64, "-c,-zcd,+zce",
               "+zce,+64bit,+a,+d,+f,+i,+m,+zaamo,+zalrsc,+zca,+zicsr,+zifencei,+zmmul,-c,-zcd"},
              {:riscv64, "-c,-zcd,+zcb",
               "+zcb,+64bit,+a,+d,+f,+i,+m,+zaamo,+zalrsc,+zca,+zicsr,+zifencei,+zmmul,-c,-zcd"},
              {:riscv64, "-c,-zcd,+zca",
               "+zca,+64bit,+a,+d,+f,+i,+m,+zaamo,+zalrsc,+zicsr,+zifencei,+zmmul,-c,-zcd"},
              {:riscv64, "-a",
               "+64bit,+c,+d,+f,+i,+m,+zaamo,+zalrsc,+zca,+zcd,+zicsr,+zifencei,+zmmul,-a"},
              {:riscv64, "-c",
               "+64bit,+a,+d,+f,+i,+m,+zaamo,+zalrsc,+zca,+zcd,+zicsr,+zifencei,+zmmul,-c"},
              {:riscv64, "-b", "+64bit,+zba,+zbb,+zbs,-b"},
              {:riscv64, "+zba,-experimental-zba", "+zba,+64bit,+i,-experimental-zba"},
              {:riscv64, "+experimental-zvfbfa,-zvfbfa",
               "+experimental-zvfbfa,+64bit,+i,-zvfbfa"},
              {:x86_64, "+avx", "+avx2"},
              {:x86_64, "+sse4.1", "+avx2"},
              {:x86_64, "+avx2", "+avx512f"},
              {:x86_64, "+avx", "+fma"},
              {:x86_64, "-avx,+avx2", "-avx,+avx2"},
              {:x86_64, "-avx,+avx2", "+avx2,+sse2,+sse3,+ssse3,+sse4.1,+sse4.2,-avx"},
              {:aarch64, "+dotprod,+fp16", "+fullfp16,+dotprod,+neon"},
              {:aarch64, "+sve", "+sve2"},
              {:aarch64, "+neon", "+dotprod"},
              {:aarch64, "+fp16", "+fhm"},
              {:aarch64, "-sve,+sve2", "-sve,+sve2"},
              {:aarch64, "-sve,+sve2", "+sve2,+ete,+fp-armv8,+neon,-sve"},
              {:riscv64, "-c,-zcd,+zca", "-c,-zcd,+zca"},
              {:riscv64, "-c,-zcd,+zcb", "-c,-zcd,+zcb"},
              {:riscv64, "-c,-zcd,+zce", "-c,-zcd,+zce"},
              {:riscv64, "+d,-f,+f", "+d,-f,+f"},
              {:riscv64, "+d,-f,+f", "+d,+f,+64bit,+i"},
              {:riscv64, "+experimental-zvfbfa,-zfbfmin,+zfbfmin",
               "+experimental-zvfbfa,-zfbfmin,+zfbfmin"},
              {:riscv64, "+experimental-zvfbfa,-zfbfmin,+zfbfmin",
               "+experimental-zvfbfa,+zfbfmin,+64bit,+i"},
              {:riscv64, "+xsfmm32a", "+xsfmm32a16f,+xsfmm32a32f,+xsfmm32a8i"},
              {:riscv64, "-zaamo,+zacas", "+zacas,+64bit,+i,-zaamo"},
              {:riscv64, "-zca,+c", "+c,+64bit,+i,-zca"},
              {:riscv64, "-f,+d", "+d,+64bit,+i,-f"},
              {:x86_64, "+avx2,-avx,+avx", "+avx2,-avx,+avx"},
              {:x86_64, "+avx2,-avx,+avx", "+avx2,+avx,+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87"},
              {:x86_64, "+avx", "+vaes"},
              {:x86_64, "+avx", "+vpclmulqdq"},
              {:x86_64, "+avx512f", "+avx512vp2intersect"},
              {:aarch64, "+sve", "+sve2p1"},
              {:aarch64, "+sve", "+sve2-sha3"},
              {:aarch64, "+sve,-neon", "+sve"},
              # Non-LLVM alias disables (-sse4_2, -fp16) are ignored by LLVM/Mojo, so CPU-expanded
              # outputs carrying +sse4.2 / +fullfp16 alongside trailing -sse4_2 / -fp16 are consistent.
              {:x86_64, "-sse4_2",
               "+avx,+avx2,+bmi,+bmi2,+cmov,+crc32,+cx16,+cx8,+f16c,+fma,+fxsr,+lzcnt,+mmx,+movbe,+popcnt,+sahf,+sse,+sse2,+sse3,+sse4.1,+sse4.2,+ssse3,+x87,+xsave,-sse4_2"},
              {:aarch64, "-fp16",
               "+aes,+bf16,+complxnum,+crc,+dotprod,+fp-armv8,+fp16fml,+fullfp16,+i8mm,+jsconv,+lse,+neon,+rcpc,+sha2,+sha3,+sm4,+sve,-fp16"},
              # Deduplicating user flags by raw name preserves live Mojo cortex-a53
              # "-fullfp16,+fp16" and x86_64 "-sse4.2,+sse4_2" reorderings.
              {:aarch64, "-fullfp16,+fp16",
               "+fp16,+aes,+crc,+fp-armv8,+neon,+perfmon,+sha2,-fullfp16"},
              {:x86_64, "-sse4.2,+sse4_2",
               "+sse4_2,+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87,-sse4.2"},
              # Non-LLVM-23 feature disables and non-implied x86_64 edges remain consistent.
              {:aarch64, "+v9.7a,-sve-bf16", "+v9.7a"},
              {:x86_64, "-avx10.2", "+amx-avx512"}
            ] do
          assert DarkFlameMaster.Hardware.feature_lists_consistent?(arch, fl, eff),
                 "expected consistent #{arch}: flags=#{fl} vs eff=#{eff}"
        end

        for {arch, fl, eff} <- [
              {:riscv64, "+zk", "-zk"},
              {:riscv64, "+zk", "+i"},
              {:riscv64, "+v,-v", "-v"},
              {:riscv64, "-zk", "+zk"},
              {:riscv64, "-a", "+zaamo,+zalrsc"},
              {:riscv64, "-a", "-a,+zaamo,+zalrsc"},
              {:riscv64, "-c", "+zca"},
              {:riscv64, "-zcd", "+c,+d"},
              {:riscv64, "-zkn", "+zbkb,+zbkc,+zbkx,+zknd,+zkne,+zknh"},
              {:riscv64, "-zvl256b", "+xsfvqmaccqoq"},
              {:riscv64, "-zvl512b", "+xsfmm128t"},
              {:riscv64, "-experimental-zvfbfa", "+experimental-zvfbfa"},
              {:riscv64, "+zba,-experimental-zba", "+i"},
              {:riscv64, "-f,+d", nil},
              {:riscv64, "-f,+d", "+i"},
              {:riscv64, "-f,+d", "+i,-m"},
              {:riscv64, "-f,+d", "+zicsr,-f"},
              {:riscv64, "-zaamo,+zacas", "-zaamo"},
              {:riscv64, "-zca,+c", "+i,-zca"},
              {:riscv64, "-zkr,+zk", "+zkn,+zkt"},
              {:riscv64, "-zba,+b", "+zbb,+zbs"},
              {:riscv64, "-zve32x,+v", "+d,+zvl128b"},
              {:riscv64, "-zicfiss", "+zicfiss"},
              {:riscv64, "-experimental-zicfiss", "+experimental-zicfiss"},
              {:riscv64, "+zcd", "+experimental-y,+d,+c"},
              {:riscv64, "-xsfmm32a", "+xsfmm32a16f,+xsfmm32a32f,+xsfmm32a8i"},
              {:riscv64, "+x.Foo", nil},
              {:riscv64, "+experimental-.foo", nil},
              {:x86_64, "+avx2", "+sse2"},
              {:x86_64, "+avx2,-avx2", "-avx2"},
              {:x86_64, "+avx2,-sse4_2", "+avx2,-sse4.2"},
              {:x86_64, "-sse4_2,+avx2", "+avx2,-sse4.2"},
              {:x86_64, "+avx2,-sse4_2,+sse2", "+avx2,+sse2,-sse4.2"},
              {:x86_64, "-sse3", "+sse4a"},
              {:x86_64, "-xsave", "+xsaveopt"},
              {:x86_64, "-avx", "+avx2"},
              {:x86_64, "-avx", "+vaes"},
              {:x86_64, "-avx", "+vpclmulqdq"},
              {:x86_64, "-avx512f", "+avx512vp2intersect"},
              {:x86_64, "-avx512vbmi", "+avx10.1"},
              {:x86_64, "-avx512bitalg", "+avx10.1"},
              {:x86_64, "-avx512ifma", "+avx10.1"},
              {:x86_64, "-avx512vbmi2", "+avx10.1"},
              {:x86_64, "-avx512vpopcntdq", "+avx10.1"},
              {:x86_64, "+avx10.1", "+avx10"},
              {:x86_64, "-cx8", "+cx16"},
              {:x86_64, "-amx-tile", "+amx-avx512"},
              {:x86_64, "-avx2", "+avx2,-sse4_2"},
              {:x86_64, "-avx,+avx2", "+sse4.2"},
              {:x86_64, "-avx,+avx2", "+sse4.2,-avx"},
              {:x86_64, "-sse4.1", "+avx2"},
              {:x86_64, "-avx512f", "+avx512bw"},
              {:x86_64, "-avx", "+fma"},
              {:x86_64, "+avx2", "+avx"},
              {:x86_64, "+avx2", "+avx2,-avx"},
              {:aarch64, "+sve,-sve", "-sve"},
              {:aarch64, "+sve,-fp16", "+sve,-fullfp16"},
              {:aarch64, "-fp16,+sve", "+sve,-fullfp16"},
              {:aarch64, "+sve,-fp16,+neon", "+sve,+neon,-fullfp16"},
              {:aarch64, "-sve", "+sve2"},
              {:aarch64, "-sve", "+sve2p1"},
              {:aarch64, "-sve", "+sve2-sha3"},
              {:aarch64, "-aes", "+sve2-aes"},
              {:aarch64, "-sha3", "+sve2-sha3"},
              {:aarch64, "-sm4", "+sve2-sm4"},
              {:aarch64, "-lse", "+lse128"},
              {:aarch64, "-rcpc", "+rcpc3"},
              {:aarch64, "-rcpc-immo", "+v8.4a"},
              {:aarch64, "-rcpc-immo", "+v8r"},
              {:aarch64, "-sve-bitperm", "+sve2-bitperm"},
              {:aarch64, "-sve-bitperm", "+ssve-bitperm"},
              {:aarch64, "-sve-b16b16", "+sme-b16b16"},
              {:aarch64, "-fp-armv8", "+sve"},
              {:aarch64, "-fp-armv8", "+fullfp16"},
              {:aarch64, "-fp-armv8", "+neon"},
              {:aarch64, "-fp-armv8", "+jsconv"},
              {:aarch64, "-fp-armv8", "+fptoint"},
              {:aarch64, "-fp-armv8", "+fprcvt"},
              {:aarch64, "-fp-armv8", "+lsfe"},
              {:aarch64, "-sve2p3", "+v9.7a"},
              {:aarch64, "-sve2p1", "+v9.7a"},
              {:aarch64, "-f16f32dot", "+v9.7a"},
              {:aarch64, "-fprcvt", "+v9.7a"},
              {:aarch64, "+v9.7a,-bf16", "+v9.7a"},
              {:aarch64, "+v9.7a,-i8mm", "+v9.7a"},
              {:aarch64, "+sve", "+sve-bf16"},
              {:aarch64, "+sve", "+sve-i8mm"},
              {:aarch64, "-fullfp16,+fp16", "+aes,+crc,+fp-armv8,+neon,+perfmon,+sha2,-fullfp16"},
              {:aarch64, "-sve", "+sve,-neon"},
              {:aarch64, "-sve", "+sve,-fp16"},
              {:aarch64, "-sve,+sve2", "+neon,+fullfp16"},
              {:aarch64, "-sve,+sve2", "+neon,+fullfp16,-sve"},
              {:aarch64, "-neon", "+dotprod"},
              {:aarch64, "-neon", "+aes"},
              {:aarch64, "-fullfp16", "+fhm"},
              {:aarch64, "+sve2", "+sve"}
            ] do
          refute DarkFlameMaster.Hardware.feature_lists_consistent?(arch, fl, eff),
                 "expected inconsistent #{arch}: flags=#{fl} vs eff=#{eff}"
        end

        # Single-line space-separated, tab-separated, spaced-equals, and joined multi-flag
        # effective_target strings MUST extract ISA features/constraints identically to multiline
        # effective_target so ABI validation and ISA gating never disagree.
        host_without_zk = %{
          host: %{os: :linux, arch: :riscv64},
          probe: %{method: :nif},
          isa: %{features: [:rva, :rvc, :rvd, :rvf, :rvm], raw_extensions: []}
        }

        for {label, eff_line} <- [
              {"single_line_spaces",
               "--target-triple riscv64-unknown-linux-gnu --target-features +zk --target-abi lp64d"},
              {"single_line_tabs",
               "--target-triple\triscv64-unknown-linux-gnu\t--target-features\t+zk\t--target-abi\tlp64d"},
              {"single_line_joined_reordered",
               "--target-abi=lp64d\t--target-features=+zk --target-triple=riscv64-unknown-linux-gnu"},
              {"single_line_spaced_eq_features",
               "--target-triple riscv64-unknown-linux-gnu --target-features= +zk --target-abi lp64d"},
              {"single_line_comma_space_features",
               "--target-triple riscv64-unknown-linux-gnu --target-features +i, +zk --target-abi lp64d"},
              {"single_line_comma_tab_features",
               "--target-triple riscv64-unknown-linux-gnu --target-features +i,\t+zk --target-abi lp64d"},
              {"single_line_double_quoted_features",
               ~s(--target-triple riscv64-unknown-linux-gnu --target-features "+zk" --target-abi lp64d)},
              {"single_line_single_quoted_joined_features",
               ~s(--target-triple riscv64-unknown-linux-gnu --target-features='+zk' --target-abi lp64d)},
              {"single_line_quoted_triple",
               ~s(--target-triple "riscv64-unknown-linux-gnu" --target-features +zk --target-abi 'lp64d')}
            ] do
          extracted_zk = DarkFlameMaster.Hardware.extract_required_cpu_constraints(eff_line)

          assert extracted_zk == [
                   "zbkb",
                   "zbkc",
                   "zbkx",
                   "zk",
                   "zkn",
                   "zknd",
                   "zkne",
                   "zknh",
                   "zkr"
                 ],
                 "expected #{label} to extract full Zk constraints"

          assert {:error, ^extracted_zk} =
                   DarkFlameMaster.Hardware.check_cpu_constraints_against_topology(
                     extracted_zk,
                     host_without_zk
                   ),
                 "expected #{label} to fail closed on explicit non-Zk host topology"

          # End-to-end Toolchain manifest check using a deterministic synthetic vendor extension
          # (guaranteed unsupported regardless of live host hardware ISA).
          det_eff_line = String.replace(eff_line, "+zk", "+xdfmtestunsupported")

          single_line_manifest =
            base_manifest.(%{
              "k1" =>
                mk_meta.(det_eff_line, [
                  "--target-triple",
                  "riscv64-unknown-linux-gnu",
                  "--target-abi",
                  "lp64d"
                ])
            })

          assert {:error, det_err} =
                   Toolchain.validate_precompiled_entries_target(single_line_manifest, dir, []),
                 "expected #{label} to fail closed on synthetic unsupported constraint"

          assert det_err =~ "requires CPU ISA/VLEN constraints"
          assert det_err =~ "xdfmtestunsupported"
        end

        # Mixed float ABIs across distinct entries in one manifest MUST fail.
        mixed_manifest =
          base_manifest.(%{
            "k1" =>
              mk_meta.(
                "--target-triple riscv64-unknown-linux-gnu\n--target-abi lp64d",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"]
              ),
            "k2" =>
              mk_meta.(
                "--target-triple riscv64-unknown-linux-gnu\n--target-abi lp64",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64"]
              )
          })

        assert {:error, mixed_err} =
                 Toolchain.validate_precompiled_entries_target(mixed_manifest, dir, [])

        assert mixed_err =~ "mixes incompatible RISC-V float ABIs"

        # Single-entry contradictions and malformed --target-abi declarations MUST fail.
        for {label, eff, flags, expected_sub} <- [
              {
                "flags_vs_eff_disagree",
                "--target-triple riscv64-unknown-linux-gnu\n--target-abi lp64d",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64"],
                "inconsistent RISC-V --target-abi"
              },
              {
                "duplicate_eff_lines",
                "--target-triple riscv64-unknown-linux-gnu\n--target-abi lp64d\n--target-abi lp64",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"],
                "conflicting --target-abi entries in effective_target"
              },
              {
                "joined_flag_disagree",
                "--target-triple riscv64-unknown-linux-gnu\n--target-abi lp64d",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi=lp64"],
                "inconsistent RISC-V --target-abi"
              },
              {
                "dangling_flag",
                "--target-triple riscv64-unknown-linux-gnu\n--target-abi lp64d",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi"],
                "dangling --target-abi"
              },
              {
                "empty_flag_val",
                "--target-triple riscv64-unknown-linux-gnu\n--target-abi lp64d",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", ""],
                "empty or malformed --target-abi"
              },
              {
                "empty_joined_flag_val",
                "--target-triple riscv64-unknown-linux-gnu\n--target-abi lp64d",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi="],
                "empty or malformed --target-abi"
              },
              {
                "duplicate_flags_conflict",
                "--target-triple riscv64-unknown-linux-gnu\n--target-abi lp64d",
                [
                  "--target-triple",
                  "riscv64-unknown-linux-gnu",
                  "--target-abi",
                  "lp64d",
                  "--target-abi=lp64"
                ],
                "conflicting --target-abi entries in target_flags"
              },
              {
                "dangling_eff_line",
                "--target-triple riscv64-unknown-linux-gnu\n--target-abi",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"],
                "dangling --target-abi"
              },
              {
                "unsupported_eff_abi",
                "--target-triple riscv64-unknown-linux-gnu\n--target-abi lp64q",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"],
                "unsupported RISC-V --target-abi"
              },
              {
                "conflicting_eff_triples",
                "--target-triple x86_64-unknown-linux-gnu --target-triple riscv64-unknown-linux-gnu --target-features +zk --target-abi lp64d",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"],
                "conflicting --target-triple entries in effective_target"
              },
              {
                "flags_vs_eff_triple_mismatch",
                "--target-triple x86_64-unknown-linux-gnu --target-features +zk --target-abi lp64d",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"],
                "inconsistent --target-triple metadata (target_flags="
              },
              {
                "manifest_os_arch_abi_vs_eff_triple_mismatch",
                "--target-triple x86_64-unknown-linux-gnu --target-features +zk --target-abi lp64d",
                ["--target-abi", "lp64d"],
                "inconsistent --target-triple metadata (manifest os_arch_abi="
              },
              {
                "manifest_os_arch_abi_vs_eff_libc_mismatch",
                "--target-triple riscv64-unknown-linux-musl --target-features +i --target-abi lp64d",
                ["--target-abi", "lp64d"],
                "inconsistent --target-triple metadata (manifest os_arch_abi="
              },
              {
                "manifest_os_arch_abi_vs_eff_os_mismatch",
                "--target-triple riscv64-apple-darwin --target-features +i --target-abi lp64d",
                ["--target-abi", "lp64d"],
                "inconsistent --target-triple metadata (manifest os_arch_abi="
              },
              {
                "manifest_os_arch_abi_vs_flag_triple_mismatch",
                "--target-features +i --target-abi lp64d",
                ["--target-triple", "x86_64-unknown-linux-gnu", "--target-abi", "lp64d"],
                "inconsistent --target-triple metadata (manifest os_arch_abi="
              },
              {
                "quoted_flag_features_single_quote",
                "--target-triple riscv64-unknown-linux-gnu\n'--target-features=+v,+zvl512b'\n--target-abi lp64d",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"],
                "malformed quoted flag token"
              },
              {
                "quoted_flag_features_separate_value",
                ~s(--target-triple riscv64-unknown-linux-gnu "--target-features" "+v" --target-abi lp64d),
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"],
                "malformed quoted flag token"
              },
              {
                "quoted_flag_abi_bypass",
                "--target-triple riscv64-unknown-linux-gnu\n'--target-abi=lp64'",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"],
                "malformed quoted flag token"
              },
              {
                "quoted_flag_triple_bypass",
                "'--target-triple=x86_64-unknown-linux-gnu'\n--target-abi lp64d",
                ["--target-abi", "lp64d"],
                "malformed quoted flag token"
              },
              {
                "double_eq_quoted_features",
                ~s(--target-triple riscv64-unknown-linux-gnu --target-features=="+zk" --target-abi lp64d),
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"],
                "empty or malformed --target-features"
              },
              {
                "double_eq_quoted_triple",
                ~s(--target-triple=="riscv64-unknown-linux-gnu" --target-abi lp64d),
                ["--target-abi", "lp64d"],
                "empty or malformed --target-triple"
              },
              {
                "double_eq_quoted_abi",
                ~s(--target-triple riscv64-unknown-linux-gnu --target-abi=="lp64"),
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"],
                "empty or malformed --target-abi"
              },
              {
                "double_eq_unquoted_triple",
                "--target-triple==riscv64-unknown-linux-gnu --target-abi lp64d",
                ["--target-abi", "lp64d"],
                "empty or malformed --target-triple"
              },
              {
                "flags_vs_eff_features_negated",
                "--target-triple riscv64-unknown-linux-gnu --target-features -zk --target-abi lp64d",
                [
                  "--target-triple",
                  "riscv64-unknown-linux-gnu",
                  "--target-features",
                  "+zk",
                  "--target-abi",
                  "lp64d"
                ],
                "inconsistent --target-features metadata"
              },
              {
                "flags_vs_eff_features_dropped",
                "--target-triple riscv64-unknown-linux-gnu --target-features +i --target-abi lp64d",
                [
                  "--target-triple",
                  "riscv64-unknown-linux-gnu",
                  "--target-features",
                  "+zk",
                  "--target-abi",
                  "lp64d"
                ],
                "inconsistent --target-features metadata"
              },
              {
                "flags_vs_eff_features_disabled_re_enabled",
                "--target-triple riscv64-unknown-linux-gnu --target-features +zk --target-abi lp64d",
                [
                  "--target-triple",
                  "riscv64-unknown-linux-gnu",
                  "--target-features",
                  "-zk",
                  "--target-abi",
                  "lp64d"
                ],
                "inconsistent --target-features metadata"
              },
              {
                "dangling_eff_features_eq_eol",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d --target-features=",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"],
                "empty or malformed --target-features"
              },
              {
                "dangling_eff_features_eq",
                "--target-triple riscv64-unknown-linux-gnu --target-features= --target-abi lp64d",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"],
                "empty or malformed --target-features"
              },
              {
                "dangling_eff_features_before_flag",
                "--target-triple riscv64-unknown-linux-gnu --target-features --target-abi lp64d",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"],
                "dangling --target-features"
              },
              {
                "dangling_eff_features_eol",
                "--target-triple riscv64-unknown-linux-gnu\n--target-abi lp64d\n--target-features",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"],
                "dangling --target-features"
              },
              {
                "conflicting_eff_features",
                "--target-triple riscv64-unknown-linux-gnu --target-features +i --target-features +zk --target-abi lp64d",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"],
                "conflicting --target-features entries in effective_target"
              },
              {
                "unclosed_quote_eff_features",
                ~s(--target-triple riscv64-unknown-linux-gnu --target-features "+zk --target-abi lp64d),
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"],
                "unclosed quote in effective_target"
              },
              {
                "malformed_feature_token_no_sign",
                "--target-triple riscv64-unknown-linux-gnu --target-features zk --target-abi lp64d",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"],
                "empty or malformed --target-features"
              },
              {
                "trailing_comma_eff_features",
                "--target-triple riscv64-unknown-linux-gnu --target-features +i, --target-abi lp64d",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"],
                "empty or malformed --target-features"
              },
              {
                "quoted_target_flags_features_single",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d",
                ["'--target-features=+v'"],
                "malformed quoted flag token"
              },
              {
                "quoted_target_flags_features_separate",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d",
                [~s("--target-features"), ~s("+v")],
                "malformed quoted flag token"
              },
              {
                "quoted_target_flags_abi",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d",
                ["'--target-abi=lp64'"],
                "malformed quoted flag token"
              },
              {
                "quoted_target_flags_triple",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d",
                ["'--target-triple=x86_64-linux'"],
                "malformed quoted flag token"
              },
              {
                "quoted_target_flags_leading_spaces",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d",
                ["'  --target-features=+v'"],
                "malformed quoted flag token"
              },
              {
                "embedded_quote_target_flags_name",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d",
                ["--target-'features'=+v"],
                "malformed quoted flag token"
              },
              {
                "leading_space_target_flags_name",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d",
                ["  --target-features=+v"],
                "malformed quoted flag token"
              },
              {
                "same_source_conflicting_triples_in_flags",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d",
                [
                  "--target-triple",
                  "riscv64-linux",
                  "--target-triple",
                  "riscv64-unknown-linux-musl",
                  "--target-abi",
                  "lp64d"
                ],
                "conflicting --target-triple entries in target_flags"
              },
              {
                "same_source_malformed_triple_in_flags",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d",
                [
                  "--target-triple",
                  "riscv64-linux",
                  "--target-triple",
                  "bogus-triple",
                  "--target-abi",
                  "lp64d"
                ],
                "conflicting --target-triple entries in target_flags"
              },
              {
                "rv64_musl_linux_vs_gnu_manifest",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d",
                ["--target-triple", "riscv64-musl-linux", "--target-abi", "lp64d"],
                "inconsistent --target-triple metadata"
              },
              {
                "rv64_missing_eff_triple_uses_flag_triple_for_isa",
                "--target-features +xdfmtestunsupported --target-abi lp64d",
                [
                  "--target-triple",
                  "riscv64-linux",
                  "--target-features",
                  "+xdfmtestunsupported",
                  "--target-abi",
                  "lp64d"
                ],
                "requires CPU ISA/VLEN constraints"
              },
              {
                "rv64_missing_eff_and_flag_triple_uses_manifest_abi_for_isa",
                "--target-features +xdfmtestunsupported --target-abi lp64d",
                ["--target-features", "+xdfmtestunsupported", "--target-abi", "lp64d"],
                "requires CPU ISA/VLEN constraints"
              },
              {
                "single_dash_target_features_eq_in_flags",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d",
                ["-target-features=+v"],
                "inconsistent --target-features metadata"
              },
              {
                "single_dash_target_features_sep_in_flags",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d",
                ["-target-features", "+v"],
                "inconsistent --target-features metadata"
              },
              {
                "single_dash_target_abi_eq_in_flags",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d",
                ["-target-abi=lp64"],
                "inconsistent RISC-V --target-abi"
              },
              {
                "single_dash_target_abi_sep_in_flags",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d",
                ["-target-abi", "lp64"],
                "inconsistent RISC-V --target-abi"
              },
              {
                "single_dash_target_triple_eq_in_flags",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d",
                ["-target-triple=x86_64-linux"],
                "inconsistent --target-triple metadata"
              },
              {
                "single_dash_target_triple_sep_in_flags",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d",
                ["-target-triple", "x86_64-linux"],
                "inconsistent --target-triple metadata"
              },
              {
                "single_dash_target_features_in_eff",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d\n-target-features=+xdfmtestunsupported",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"],
                "requires CPU ISA/VLEN constraints"
              },
              {
                "malformed_joined_space_target_features_flag",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d",
                ["--target-features +v"],
                "malformed quoted flag token"
              },
              {
                "malformed_spaced_eq_target_features_flag",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d",
                ["--target-features =+v"],
                "malformed quoted flag token"
              },
              {
                "malformed_backslash_target_features_flag",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d",
                ["--target-\\features=+v"],
                "malformed quoted flag token"
              },
              {
                "malformed_dotted_rv64_feature_in_flags",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d",
                ["--target-features", "+x.foo"],
                "inconsistent --target-features metadata"
              },
              {
                "padded_disable_in_eff_features",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d --target-features +zba,-zba ,+i",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"],
                "empty or malformed --target-features"
              },
              {
                "control_nul_in_flags_features",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d",
                ["--target-features", "+v,\x00-zba"],
                "empty or malformed --target-features"
              },
              {
                "control_bel_in_eff_features",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d --target-features +v,\x07-zba",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"],
                "empty or malformed --target-features"
              },
              {
                "control_c1_nel_in_eff_features",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d --target-features +v,\u0085-zba",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"],
                "empty or malformed --target-features"
              },
              {
                "rv64_reordering_bypass_missing_eff_features",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d",
                [
                  "--target-triple",
                  "riscv64-unknown-linux-gnu",
                  "--target-features",
                  "-f,+d",
                  "--target-abi",
                  "lp64d"
                ],
                "inconsistent --target-features metadata"
              },
              {
                "rv64_reordering_bypass_disable_only_eff",
                "--target-triple riscv64-unknown-linux-gnu --target-features -zaamo --target-abi lp64d",
                [
                  "--target-triple",
                  "riscv64-unknown-linux-gnu",
                  "--target-features",
                  "-zaamo,+zacas",
                  "--target-abi",
                  "lp64d"
                ],
                "inconsistent --target-features metadata"
              },
              {
                "rv64_reordering_bypass_omitted_c_enable",
                "--target-triple riscv64-unknown-linux-gnu --target-features +i,-zca --target-abi lp64d",
                [
                  "--target-triple",
                  "riscv64-unknown-linux-gnu",
                  "--target-features",
                  "-zca,+c",
                  "--target-abi",
                  "lp64d"
                ],
                "inconsistent --target-features metadata"
              },
              {
                "rv64_joined_padded_disable_space_in_eff",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d\n--target-features=+zba,-zba ",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"],
                "empty or malformed --target-features"
              },
              {
                "rv64_joined_padded_disable_tab_in_eff",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d\n-target-features=+zba,-zba\t",
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"],
                "empty or malformed --target-features"
              },
              {
                "rv64_escaped_quoted_features_in_eff",
                ~S(--target-triple riscv64-unknown-linux-gnu --target-abi lp64d --target-\features="+v"),
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"],
                "malformed escaped flag token"
              },
              {
                "rv64_escaped_quoted_abi_in_eff",
                ~S(--target-triple riscv64-unknown-linux-gnu --target-abi lp64d --target-\abi='lp64'),
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"],
                "malformed escaped flag token"
              },
              {
                "rv64_escaped_quoted_single_dash_triple_in_eff",
                ~S(--target-triple riscv64-unknown-linux-gnu --target-abi lp64d -target-\triple="x86_64-linux"),
                ["--target-triple", "riscv64-unknown-linux-gnu", "--target-abi", "lp64d"],
                "malformed escaped flag token"
              },
              {
                "rv64_target_features_consumes_single_dash_target_flag",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d",
                ["--target-features", "-target-features", "+v"],
                "empty or malformed --target-features"
              },
              {
                "rv64_target_features_consumes_single_dash_target_abi",
                "--target-triple riscv64-unknown-linux-gnu --target-abi lp64d",
                ["--target-features", "-target-abi", "lp64d"],
                "empty or malformed --target-features"
              }
            ] do
          manifest = base_manifest.(%{"k1" => mk_meta.(eff, flags)})

          assert {:error, err} =
                   Toolchain.validate_precompiled_entries_target(manifest, dir, []),
                 "expected #{label} to fail validation"

          assert err =~ expected_sub,
                 "expected #{label} error #{inspect(err)} to match #{expected_sub}"
        end

        # Non-RISC-V manifest triple mismatch, quoted flags, malformed --target-abi, and
        # cross-source --target-features contradictions MUST also fail closed.
        for {label, os_arch_abi, eff, flags, expected_sub} <- [
              {
                "darwin_arm64_vs_x86_triple_sve2",
                "darwin-aarch64-macos27",
                "--target-triple x86_64-unknown-linux-gnu --target-features +sve2",
                [],
                "inconsistent --target-triple metadata (manifest os_arch_abi="
              },
              {
                "linux_arm64_vs_x86_triple_sve2",
                "linux-aarch64-gnu2.31",
                "--target-triple x86_64-unknown-linux-gnu --target-features +sve2",
                [],
                "inconsistent --target-triple metadata (manifest os_arch_abi="
              },
              {
                "darwin_arm64_quoted_flag_sve2",
                "darwin-aarch64-macos27",
                "--target-triple aarch64-apple-darwin\n'--target-features=+sve2'",
                [],
                "malformed quoted flag token"
              },
              {
                "darwin_arm64_empty_target_abi_eq",
                "darwin-aarch64-macos27",
                "--target-triple aarch64-apple-darwin --target-abi=",
                [],
                "empty or malformed --target-abi"
              },
              {
                "darwin_arm64_conflicting_target_abi",
                "darwin-aarch64-macos27",
                "--target-triple aarch64-apple-darwin --target-abi=a --target-abi=b",
                [],
                "conflicting --target-abi entries in effective_target"
              },
              {
                "darwin_arm64_dangling_flag_target_abi",
                "darwin-aarch64-macos27",
                "--target-triple aarch64-apple-darwin",
                ["--target-abi"],
                "dangling --target-abi"
              },
              {
                "darwin_arm64_inconsistent_target_abi",
                "darwin-aarch64-macos27",
                "--target-triple aarch64-apple-darwin --target-abi b",
                ["--target-abi", "a"],
                "inconsistent --target-abi metadata"
              },
              {
                "x86_64_flags_vs_eff_features_mismatch",
                "linux-x86_64-gnu2.31",
                "--target-triple x86_64-unknown-linux-gnu --target-features +sse2",
                ["--target-triple", "x86_64-unknown-linux-gnu", "--target-features", "+avx2"],
                "inconsistent --target-features metadata"
              },
              {
                "x86_64_musl_linux_vs_gnu_manifest",
                "linux-x86_64-gnu2.31",
                "--target-triple x86_64-unknown-linux-gnu",
                ["--target-triple", "x86_64-musl-linux"],
                "inconsistent --target-triple metadata"
              },
              {
                "aarch64_musl_linux_vs_gnu_manifest",
                "linux-aarch64-gnu2.31",
                "--target-triple aarch64-musl-linux",
                [],
                "inconsistent --target-triple metadata (manifest os_arch_abi="
              },
              {
                "aarch64_neg_neon_vs_dotprod_contradiction",
                "linux-aarch64-gnu2.31",
                "--target-triple aarch64-unknown-linux-gnu --target-features +dotprod",
                ["--target-triple", "aarch64-unknown-linux-gnu", "--target-features", "-neon"],
                "inconsistent --target-features metadata"
              },
              {
                "darwin_arm64_abi_newline_in_flags",
                "darwin-aarch64-macos27",
                "--target-triple aarch64-apple-darwin",
                ["--target-abi", "sys\nv"],
                "empty or malformed --target-abi"
              },
              {
                "darwin_arm64_abi_quote_in_flags",
                "darwin-aarch64-macos27",
                "--target-triple aarch64-apple-darwin",
                ["--target-abi", ~s(a"b)],
                "empty or malformed --target-abi"
              },
              {
                "darwin_arm64_abi_nul_in_flags",
                "darwin-aarch64-macos27",
                "--target-triple aarch64-apple-darwin",
                ["--target-abi", "a\0b"],
                "empty or malformed --target-abi"
              },
              {
                "darwin_arm64_abi_nul_in_eff",
                "darwin-aarch64-macos27",
                "--target-triple aarch64-apple-darwin --target-abi a\0b",
                [],
                "empty or malformed --target-abi"
              },
              {
                "darwin_arm64_stray_non_flag_line_in_eff",
                "darwin-aarch64-macos27",
                "--target-triple aarch64-apple-darwin\n--target-abi sys\nv",
                [],
                "malformed non-flag line"
              },
              {
                "darwin_arm64_conflicting_macosx_versions_in_eff",
                "darwin-aarch64-macos15",
                "--target-triple arm64-apple-macosx14.0 --target-triple arm64-apple-macosx15.0",
                [],
                "conflicting --target-triple entries in effective_target"
              },
              {
                "linux_x86_64_conflicting_glibc_triple_versions_in_flags",
                "linux-x86_64-gnu2.39",
                "--target-triple x86_64-linux-gnu2.39",
                [
                  "--target-triple",
                  "x86_64-linux-gnu2.17",
                  "--target-triple",
                  "x86_64-linux-gnu2.39"
                ],
                "conflicting --target-triple entries in target_flags"
              },
              {
                "linux_x86_64_vendor_pos_gnux32_rejected",
                "linux-x86_64-gnu2.31",
                "--target-triple x86_64-linux",
                ["--target-triple", "x86_64-linux", "--target-triple", "x86_64-gnux32-linux"],
                "conflicting --target-triple entries in target_flags"
              },
              {
                "linux_x86_64_vendor_pos_musleabi_rejected",
                "linux-x86_64-gnu2.31",
                "--target-triple x86_64-musleabi-linux",
                [],
                "inconsistent --target-triple metadata (manifest os_arch_abi="
              },
              {
                "linux_aarch64_reordering_bypass_rejected",
                "linux-aarch64-gnu2.31",
                "--target-triple aarch64-unknown-linux-gnu --target-features +neon,+fullfp16",
                [
                  "--target-triple",
                  "aarch64-unknown-linux-gnu",
                  "--target-features",
                  "-sve,+sve2"
                ],
                "inconsistent --target-features metadata"
              },
              {
                "darwin_cross_notation_darwin23_vs_macosx15_rejected",
                "darwin-aarch64-macos15",
                "--target-triple arm64-apple-darwin23.0",
                ["--target-triple", "arm64-apple-macosx15.0"],
                "inconsistent --target-triple metadata"
              },
              {
                "darwin_cross_notation_macosx14_vs_darwin27_rejected",
                "darwin-aarch64-macos27",
                "--target-triple arm64-apple-macosx14.0.0",
                ["--target-triple", "arm64-apple-darwin27.2.0"],
                "inconsistent --target-triple metadata"
              },
              {
                "darwin_vendor_versioned_gnu_rejected",
                "darwin-aarch64-macos15",
                "--target-triple arm64-gnu2.17-macosx14.0",
                ["--target-triple", "arm64-gnu2.17-macosx15.0"],
                "inconsistent --target-triple metadata"
              },
              {
                "darwin_vendor_versioned_acme_macosx_mismatch_rejected",
                "darwin-aarch64-macos15",
                "--target-triple arm64-acme2.17-macosx14.0",
                ["--target-triple", "arm64-acme2.17-macosx15.0"],
                "inconsistent --target-triple metadata"
              },
              {
                "linux_x86_64_vendor_pos_mlibc_rejected",
                "linux-x86_64-gnu2.31",
                "--target-triple x86_64-mlibc-linux",
                ["--target-triple", "x86_64-linux-gnu"],
                "inconsistent --target-triple metadata"
              },
              {
                "linux_aarch64_vendor_pos_pauthtest_rejected",
                "linux-aarch64-gnu2.31",
                "--target-triple aarch64-pauthtest-linux",
                ["--target-triple", "aarch64-linux-gnu"],
                "inconsistent --target-triple metadata"
              },
              {
                "aarch64_non_llvm_disable_fp16_vs_fullfp16_rejected",
                "linux-aarch64-gnu2.31",
                "--target-triple aarch64-unknown-linux-gnu\n--target-features +sve,-fullfp16",
                [
                  "--target-triple",
                  "aarch64-unknown-linux-gnu",
                  "--target-features",
                  "+sve,-fp16"
                ],
                "inconsistent --target-features metadata"
              },
              {
                "darwin_vendor_os_linux_rejected",
                "darwin-aarch64-macos14",
                "--target-triple arm64-linux-macosx14",
                ["--target-triple", "arm64-apple-macosx14"],
                "inconsistent --target-triple metadata"
              },
              {
                "darwin_4part_version_micro_mismatch_rejected",
                "darwin-aarch64-macos27",
                "--target-triple arm64-apple-darwin27.1.2.3",
                ["--target-triple", "arm64-apple-macosx27.1.3"],
                "inconsistent --target-triple metadata"
              },
              {
                "linux_vendor_format_suffix_fooelf_rejected",
                "linux-x86_64-gnu2.31",
                "--target-triple x86_64-fooelf-linux",
                ["--target-triple", "x86_64-linux-gnu"],
                "inconsistent --target-triple metadata"
              }
            ] do
          manifest = base_manifest_for.(os_arch_abi, %{"k1" => mk_meta.(eff, flags)})

          assert {:error, err} =
                   Toolchain.validate_precompiled_entries_target(manifest, dir, []),
                 "expected #{label} to fail validation"

          assert err =~ expected_sub,
                 "expected #{label} error #{inspect(err)} to match #{expected_sub}"
        end

        # Explicit target_features: "+zk" caller opts MUST also reject contradictory eff.
        bad_zk_with_opts =
          base_manifest.(%{
            "k1" =>
              mk_meta.(
                "--target-triple riscv64-unknown-linux-gnu --target-features -zk --target-abi lp64d",
                [
                  "--target-triple",
                  "riscv64-unknown-linux-gnu",
                  "--target-features",
                  "+zk",
                  "--target-abi",
                  "lp64d"
                ]
              )
          })

        assert {:error, zk_opts_err} =
                 Toolchain.validate_precompiled_entries_target(bad_zk_with_opts, dir,
                   target_features: "+zk"
                 )

        assert zk_opts_err =~ "inconsistent --target-features metadata"
      end
    )
  end
end
