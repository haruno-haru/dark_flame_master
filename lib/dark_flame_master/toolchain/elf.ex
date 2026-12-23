defmodule DarkFlameMaster.Toolchain.Elf do
  @moduledoc false

  import Bitwise

  alias DarkFlameMaster.Hardware

  @max_elf64_meta_bytes 4 * 1024 * 1024
  @max_elf64_strtab_bytes 16 * 1024 * 1024

  @riscv64_float_abi_flags %{
    "lp64" => 0x0,
    "lp64f" => 0x2,
    "lp64d" => 0x4
  }

  @doc false
  def riscv64_float_abi_flags, do: @riscv64_float_abi_flags

  @rv64_half_builtin_symbols MapSet.new([
                               "__extendhfsf2",
                               "__extendhfdf2",
                               "__truncsfhf2",
                               "__truncsfbf2",
                               "__truncdfhf2",
                               "__truncdfbf2"
                             ])

  @doc false
  def elf64_rel_needs_rv64_half_builtins?(obj_path) when is_binary(obj_path) do
    with_elf64_fd(obj_path, fn fd, fsize ->
      with {:ok, hdr} <- parse_elf64_header_fd(fd, fsize, 1),
           {:ok, sections} <- parse_elf64_sections_fd(fd, fsize, hdr) do
        case Enum.find(sections, &(&1.sh_type == 2)) do
          nil ->
            {:ok, false}

          symtab_sec ->
            with {:ok, str_sec} <- fetch_section(sections, symtab_sec.sh_link),
                 true <-
                   symtab_sec.sh_entsize == 24 and symtab_sec.sh_size <= @max_elf64_meta_bytes and
                     rem(symtab_sec.sh_size, 24) == 0 and
                     symtab_sec.sh_offset + symtab_sec.sh_size <= fsize,
                 true <-
                   str_sec.sh_type == 3 and str_sec.sh_size > 0 and
                     str_sec.sh_size <= @max_elf64_strtab_bytes and
                     str_sec.sh_offset + str_sec.sh_size <= fsize,
                 {:ok, sym_bin} <- pread_exact(fd, symtab_sec.sh_offset, symtab_sec.sh_size),
                 {:ok, strtab} <- pread_exact(fd, str_sec.sh_offset, str_sec.sh_size) do
              count = div(symtab_sec.sh_size, 24)

              needed? =
                Enum.any?(1..(count - 1)//1, fn i ->
                  <<st_name::little-32, _st_info::8, _st_other::8, st_shndx::little-16,
                    _st_value::little-64, _st_size::little-64>> =
                    binary_part(sym_bin, i * 24, 24)

                  if st_shndx == 0 and st_name != 0 do
                    case read_cstr(strtab, st_name) do
                      {:ok, name} -> MapSet.member?(@rv64_half_builtin_symbols, name)
                      :error -> false
                    end
                  else
                    false
                  end
                end)

              {:ok, needed?}
            else
              _ -> {:error, "malformed ELF64 .symtab in #{obj_path}"}
            end
        end
      else
        {:error, reason} when is_binary(reason) ->
          {:error, reason}

        {:error, reason} ->
          {:error, "malformed ELF64 object #{obj_path} (#{inspect(reason)})"}
      end
    end)
  end

  @doc false
  def valid_rv64_builtins_obj?(obj_path, expected_abi_flag) when is_binary(obj_path) do
    case with_elf64_fd(obj_path, fn fd, fsize ->
           with {:ok, hdr} <- parse_elf64_header_fd(fd, fsize, 1),
                true <-
                  hdr.e_machine == 243 and band(hdr.e_flags, bnot(0x7)) == 0 and
                    band(hdr.e_flags, 0x6) == expected_abi_flag,
                {:ok, sections} <- parse_elf64_sections_fd(fd, fsize, hdr),
                symtab_sec when is_map(symtab_sec) <- Enum.find(sections, &(&1.sh_type == 2)),
                {:ok, str_sec} <- fetch_section(sections, symtab_sec.sh_link),
                true <-
                  symtab_sec.sh_entsize == 24 and symtab_sec.sh_size > 0 and
                    symtab_sec.sh_size <= @max_elf64_meta_bytes and
                    rem(symtab_sec.sh_size, 24) == 0 and
                    symtab_sec.sh_offset + symtab_sec.sh_size <= fsize,
                true <-
                  str_sec.sh_type == 3 and str_sec.sh_size > 0 and
                    str_sec.sh_size <= @max_elf64_strtab_bytes and
                    str_sec.sh_offset + str_sec.sh_size <= fsize,
                {:ok, sym_bin} <- pread_exact(fd, symtab_sec.sh_offset, symtab_sec.sh_size),
                {:ok, strtab} <- pread_exact(fd, str_sec.sh_offset, str_sec.sh_size) do
             count = div(symtab_sec.sh_size, 24)

             defined =
               Enum.reduce(1..(count - 1)//1, MapSet.new(), fn i, acc ->
                 <<st_name::little-32, st_info::8, _st_other::8, st_shndx::little-16,
                   st_value::little-64, st_size::little-64>> = binary_part(sym_bin, i * 24, 24)

                 st_bind = bsr(st_info, 4)
                 st_type = band(st_info, 0xF)

                 if st_name != 0 and st_bind in [1, 2] and st_type == 2 and
                      st_shndx > 0 and st_shndx < 0xFF00 and st_size > 0 do
                   with {:ok, target_sec} <- fetch_section(sections, st_shndx),
                        true <-
                          target_sec.sh_type == 1 and
                            band(target_sec.sh_flags, 0x6) == 0x6 and
                            st_value <= target_sec.sh_size and
                            st_size <= target_sec.sh_size - st_value,
                        {:ok, name} <- read_cstr(strtab, st_name) do
                     MapSet.put(acc, name)
                   else
                     _ -> acc
                   end
                 else
                   acc
                 end
               end)

             if MapSet.subset?(@rv64_half_builtin_symbols, defined),
               do: :ok,
               else: {:error, :missing_builtin_symbols}
           else
             _ -> {:error, :invalid}
           end
         end) do
      :ok -> true
      _ -> false
    end
  end

  @elf_allowed_undef_symbols MapSet.new([
                               # libc / POSIX memory, I/O, process helpers
                               "posix_memalign",
                               "free",
                               "malloc",
                               "calloc",
                               "realloc",
                               "aligned_alloc",
                               "memcpy",
                               "memmove",
                               "memset",
                               "memcmp",
                               "bcmp",
                               "memchr",
                               "memrchr",
                               "strlen",
                               "strcmp",
                               "strncmp",
                               "strchr",
                               "strrchr",
                               "strstr",
                               "snprintf",
                               "puts",
                               "fputs",
                               "putchar",
                               "write",
                               "close",
                               "dup",
                               "fdopen",
                               "fclose",
                               "fflush",
                               "fprintf",
                               "fwrite",
                               "abort",
                               "exit",
                               "_exit",
                               "raise",
                               "__stack_chk_fail",
                               "__errno_location",
                               # libm IEEE-754 scalar math
                               "sin",
                               "sinf",
                               "cos",
                               "cosf",
                               "sincos",
                               "sincosf",
                               "tan",
                               "tanf",
                               "asin",
                               "asinf",
                               "acos",
                               "acosf",
                               "atan",
                               "atanf",
                               "atan2",
                               "atan2f",
                               "sinh",
                               "sinhf",
                               "cosh",
                               "coshf",
                               "tanh",
                               "tanhf",
                               "asinh",
                               "asinhf",
                               "acosh",
                               "acoshf",
                               "atanh",
                               "atanhf",
                               "exp",
                               "expf",
                               "exp2",
                               "exp2f",
                               "expm1",
                               "expm1f",
                               "log",
                               "logf",
                               "log2",
                               "log2f",
                               "log10",
                               "log10f",
                               "log1p",
                               "log1pf",
                               "pow",
                               "powf",
                               "sqrt",
                               "sqrtf",
                               "cbrt",
                               "cbrtf",
                               "hypot",
                               "hypotf",
                               "erf",
                               "erff",
                               "erfc",
                               "erfcf",
                               "lgamma",
                               "lgammaf",
                               "tgamma",
                               "tgammaf",
                               "floor",
                               "floorf",
                               "ceil",
                               "ceilf",
                               "round",
                               "roundf",
                               "trunc",
                               "truncf",
                               "rint",
                               "rintf",
                               "nearbyint",
                               "nearbyintf",
                               "fma",
                               "fmaf",
                               "fmod",
                               "fmodf",
                               "remainder",
                               "remainderf",
                               "fmax",
                               "fmaxf",
                               "fmin",
                               "fminf",
                               "fabs",
                               "fabsf",
                               "copysign",
                               "copysignf",
                               "ldexp",
                               "ldexpf",
                               "frexp",
                               "frexpf",
                               "modf",
                               "modff",
                               "scalbn",
                               "scalbnf",
                               "nextafter",
                               "nextafterf"
                             ])

  @doc false
  @spec verify_elf64_standalone_binary(String.t(), keyword()) :: :ok | {:error, String.t()}
  def verify_elf64_standalone_binary(path, opts \\ [])
      when is_binary(path) and is_list(opts) do
    expected_arch = Keyword.get(opts, :expected_arch)
    expected_abi = Keyword.get(opts, :expected_abi)
    expected_libc_env = Keyword.get(opts, :expected_libc_env)
    strict_undef? = Keyword.get(opts, :strict_undef_allowlist, false)
    require_riscv_attrs? = Keyword.get(opts, :require_riscv_attributes, false)

    with_elf64_fd(path, fn fd, fsize ->
      with {:ok, hdr} <- parse_elf64_header_fd(fd, fsize, 3),
           :ok <- check_elf64_machine_and_abi(hdr, expected_arch, expected_abi),
           {:ok, phdrs} <- parse_elf64_phdrs_fd(fd, fsize, hdr),
           :ok <- validate_elf64_loads(phdrs, fsize),
           {:ok, dyn_info} <- validate_elf64_dynamic_fd(fd, fsize, phdrs, expected_libc_env),
           :ok <- validate_elf64_dynsym_fd(fd, fsize, hdr, phdrs, dyn_info, strict_undef?),
           {:ok, _vers} <-
             parse_elf64_verneed_glibc_versions_fd(
               fd,
               fsize,
               hdr,
               phdrs,
               dyn_info,
               expected_libc_env
             ),
           :ok <-
             validate_elf64_riscv_attributes_fd(fd, fsize, hdr, phdrs, require_riscv_attrs?) do
        :ok
      end
    end)
  end

  defp with_elf64_fd(path, fun) when is_binary(path) and is_function(fun, 2) do
    with {:ok, %File.Stat{type: :regular, size: fsize}} <- File.stat(path),
         true <- fsize >= 64,
         {:ok, fd} <- :file.open(path, [:read, :binary, :raw]) do
      try do
        fun.(fd, fsize)
      after
        :file.close(fd)
      end
    else
      false ->
        {:error, "file #{path} is smaller than an ELF64 header"}

      {:ok, %File.Stat{type: other}} ->
        {:error, "ELF64 path #{path} is not a regular file (type: #{inspect(other)})"}

      {:error, reason} when is_binary(reason) ->
        {:error, reason}

      {:error, reason} ->
        {:error, "failed to open #{path}: #{inspect(reason)}"}
    end
  end

  defp pread_exact(_fd, _off, 0), do: {:ok, <<>>}

  defp pread_exact(fd, off, len)
       when is_integer(off) and off >= 0 and is_integer(len) and len > 0 do
    case :file.pread(fd, off, len) do
      {:ok, bin} when byte_size(bin) == len -> {:ok, bin}
      _ -> {:error, "truncated ELF64 read at offset #{off} (len #{len})"}
    end
  end

  defp pread_exact(_fd, off, len),
    do: {:error, "invalid ELF64 read range offset=#{inspect(off)} len=#{inspect(len)}"}

  defp parse_elf64_header_fd(fd, fsize, expected_type) do
    if fsize < 64 do
      {:error, "truncated ELF64 header"}
    else
      with {:ok, hdr_bin} <- pread_exact(fd, 0, 64) do
        case hdr_bin do
          <<0x7F, ?E, ?L, ?F, 2, 1, 1, _osabi, _pad::binary-size(8), e_type::little-16,
            e_machine::little-16, e_version::little-32, _e_entry::little-64, e_phoff::little-64,
            e_shoff::little-64, e_flags::little-32, e_ehsize::little-16, e_phentsize::little-16,
            e_phnum::little-16, e_shentsize::little-16, e_shnum::little-16,
            _e_shstrndx::little-16>>
          when e_type == expected_type and e_version == 1 and e_ehsize == 64 ->
            if expected_type == 3 and (e_phentsize != 56 or e_phnum == 0 or e_phnum > 256) do
              {:error, "invalid ELF64 program header metadata"}
            else
              {:ok,
               %{
                 e_type: e_type,
                 e_machine: e_machine,
                 e_flags: e_flags,
                 e_phoff: e_phoff,
                 e_phnum: e_phnum,
                 e_shoff: e_shoff,
                 e_shentsize: e_shentsize,
                 e_shnum: e_shnum
               }}
            end

          _ ->
            {:error, "invalid ELF64 little-endian header (expected e_type=#{expected_type})"}
        end
      end
    end
  end

  defp check_elf64_machine_and_abi(hdr, expected_arch, expected_abi) do
    expected_machine =
      case expected_arch do
        :riscv64 -> 243
        :aarch64 -> 183
        :x86_64 -> 62
        _ -> nil
      end

    cond do
      not is_nil(expected_machine) and hdr.e_machine != expected_machine ->
        {:error,
         "ELF64 e_machine mismatch: got #{hdr.e_machine}, expected #{expected_machine} (#{expected_arch})"}

      expected_arch == :riscv64 or hdr.e_machine == 243 ->
        abi_name = expected_abi || "lp64d"

        case Map.fetch(@riscv64_float_abi_flags, abi_name) do
          {:ok, expected_flag} ->
            cond do
              band(hdr.e_flags, bnot(0x7)) != 0 ->
                {:error,
                 "unsupported ELF64 RISC-V e_flags bits outside EF_RISCV_RVC|EF_RISCV_FLOAT_ABI: " <>
                   "got e_flags=0x#{Integer.to_string(hdr.e_flags, 16)}"}

              band(hdr.e_flags, 0x6) != expected_flag ->
                {:error,
                 "ELF64 RISC-V float ABI mismatch: expected #{abi_name} (0x#{Integer.to_string(expected_flag, 16)}), " <>
                   "got e_flags=0x#{Integer.to_string(hdr.e_flags, 16)}"}

              true ->
                :ok
            end

          :error ->
            {:error,
             "unsupported RISC-V ELF64 ABI #{inspect(abi_name)} (supported: lp64, lp64f, lp64d)"}
        end

      true ->
        :ok
    end
  end

  defp parse_elf64_phdrs_fd(fd, fsize, %{e_phoff: phoff, e_phnum: phnum}) do
    total = phnum * 56

    if phoff + total > fsize do
      {:error, "ELF64 program header table out of bounds"}
    else
      with {:ok, ph_bin} <- pread_exact(fd, phoff, total) do
        phdrs =
          for i <- 0..(phnum - 1) do
            <<p_type::little-32, _p_flags::little-32, p_offset::little-64, p_vaddr::little-64,
              _p_paddr::little-64, p_filesz::little-64, p_memsz::little-64, p_align::little-64>> =
              binary_part(ph_bin, i * 56, 56)

            %{
              p_type: p_type,
              p_offset: p_offset,
              p_vaddr: p_vaddr,
              p_filesz: p_filesz,
              p_memsz: p_memsz,
              p_align: p_align
            }
          end

        {:ok, phdrs}
      end
    end
  end

  defp valid_elf64_align?(0), do: true
  defp valid_elf64_align?(1), do: true
  defp valid_elf64_align?(a) when is_integer(a) and a > 1, do: band(a, a - 1) == 0
  defp valid_elf64_align?(_), do: false

  defp validate_elf64_loads(phdrs, fsize) do
    loads = Enum.filter(phdrs, &(&1.p_type == 1))

    cond do
      loads == [] ->
        {:error, "ELF64 shared object has no PT_LOAD segments"}

      not Enum.all?(loads, fn ph ->
        ph.p_filesz <= ph.p_memsz and
          ph.p_offset <= fsize and
          ph.p_filesz <= fsize - ph.p_offset and
          ph.p_vaddr + ph.p_memsz <= 0xFFFFFFFFFFFFFFFF and
          valid_elf64_align?(ph.p_align) and
            (ph.p_align <= 1 or rem(ph.p_offset, ph.p_align) == rem(ph.p_vaddr, ph.p_align))
      end) ->
        {:error, "invalid ELF64 PT_LOAD segment bounds or alignment"}

      true ->
        non_empty = Enum.filter(loads, &(&1.p_memsz > 0)) |> Enum.sort_by(& &1.p_vaddr)

        overlap? =
          non_empty
          |> Enum.chunk_every(2, 1, :discard)
          |> Enum.any?(fn [a, b] -> a.p_vaddr + a.p_memsz > b.p_vaddr end)

        if overlap?, do: {:error, "overlapping ELF64 PT_LOAD segments"}, else: :ok
    end
  end

  defp elf64_vaddr_to_offset(phdrs, fsize, vaddr, len) when len > 0 do
    if vaddr + len > 0xFFFFFFFFFFFFFFFF do
      :error
    else
      Enum.find_value(phdrs, :error, fn ph ->
        if ph.p_type == 1 and vaddr >= ph.p_vaddr and vaddr - ph.p_vaddr <= ph.p_filesz and
             len <= ph.p_filesz - (vaddr - ph.p_vaddr) do
          off = ph.p_offset + (vaddr - ph.p_vaddr)
          if off + len <= fsize, do: {:ok, off}, else: :error
        else
          nil
        end
      end)
    end
  end

  defp elf64_vaddr_to_offset(_phdrs, _fsize, _vaddr, _len), do: :error

  defp elf64_vaddr_to_offset_and_avail(phdrs, fsize, vaddr) do
    Enum.find_value(phdrs, :error, fn ph ->
      if ph.p_type == 1 and vaddr >= ph.p_vaddr and vaddr - ph.p_vaddr < ph.p_filesz do
        off_in_seg = vaddr - ph.p_vaddr
        off = ph.p_offset + off_in_seg
        avail = min(ph.p_filesz - off_in_seg, fsize - off)
        if avail > 0, do: {:ok, off, avail}, else: :error
      else
        nil
      end
    end)
  end

  defp validate_elf64_dynamic_fd(fd, fsize, phdrs, expected_libc_env) do
    case Enum.filter(phdrs, &(&1.p_type == 2)) do
      [dyn_ph] ->
        if dyn_ph.p_filesz == 0 or dyn_ph.p_filesz > @max_elf64_meta_bytes or
             rem(dyn_ph.p_filesz, 16) != 0 or
             dyn_ph.p_filesz != dyn_ph.p_memsz or
             elf64_vaddr_to_offset(phdrs, fsize, dyn_ph.p_vaddr, dyn_ph.p_filesz) !=
               {:ok, dyn_ph.p_offset} do
          {:error, "invalid ELF64 PT_DYNAMIC segment"}
        else
          with {:ok, dyn_bin} <- pread_exact(fd, dyn_ph.p_offset, dyn_ph.p_filesz) do
            ndyns = div(dyn_ph.p_filesz, 16)

            entries =
              for i <- 0..(ndyns - 1) do
                <<tag::little-signed-64, val::little-64>> = binary_part(dyn_bin, i * 16, 16)
                {tag, val}
              end

            validate_elf64_dynamic_entries_fd(fd, fsize, phdrs, entries, expected_libc_env)
          end
        end

      _ ->
        {:error, "ELF64 shared object must contain exactly one PT_DYNAMIC segment"}
    end
  end

  defp validate_elf64_dynamic_entries_fd(fd, fsize, phdrs, entries, expected_libc_env) do
    # Disallowed tags: DT_RPATH (15), DT_RUNPATH (29), DT_AUXILIARY (0x7ffffffd),
    # DT_FILTER (0x7fffffff), DT_DEPAUDIT (0x6ffffefb), DT_AUDIT (0x6ffffefc).
    disallowed = MapSet.new([15, 29, 0x7FFFFFFD, 0x7FFFFFFF, 0x6FFFFEFB, 0x6FFFFEFC])

    acc0 = %{
      saw_null: false,
      non_null_count: 0,
      strtab_count: 0,
      strsz_count: 0,
      strtab_vaddr: 0,
      strsz: 0,
      symtab_count: 0,
      symtab_vaddr: 0,
      syment_count: 0,
      syment: 0,
      hash_count: 0,
      hash_vaddr: 0,
      gnu_hash_count: 0,
      gnu_hash_vaddr: 0,
      rela_count: 0,
      rela_vaddr: 0,
      relasz_count: 0,
      relasz: 0,
      relaent_count: 0,
      relaent: 0,
      rel_count: 0,
      rel_vaddr: 0,
      relsz_count: 0,
      relsz: 0,
      relent_count: 0,
      relent: 0,
      jmprel_count: 0,
      jmprel_vaddr: 0,
      pltrelsz_count: 0,
      pltrelsz: 0,
      pltrel_count: 0,
      pltrel: 0,
      verneed_count: 0,
      verneed_vaddr: 0,
      verneednum_count: 0,
      verneednum: 0,
      needed: [],
      disallowed_tag: nil
    }

    st =
      Enum.reduce_while(entries, acc0, fn {tag, val}, acc ->
        cond do
          tag == 0 ->
            {:halt, %{acc | saw_null: true}}

          MapSet.member?(disallowed, tag) ->
            {:halt, %{acc | disallowed_tag: tag}}

          true ->
            acc = %{acc | non_null_count: acc.non_null_count + 1}

            case tag do
              1 ->
                {:cont, %{acc | needed: [val | acc.needed]}}

              2 ->
                {:cont, %{acc | pltrelsz_count: acc.pltrelsz_count + 1, pltrelsz: val}}

              4 ->
                {:cont, %{acc | hash_count: acc.hash_count + 1, hash_vaddr: val}}

              5 ->
                {:cont, %{acc | strtab_count: acc.strtab_count + 1, strtab_vaddr: val}}

              6 ->
                {:cont, %{acc | symtab_count: acc.symtab_count + 1, symtab_vaddr: val}}

              7 ->
                {:cont, %{acc | rela_count: acc.rela_count + 1, rela_vaddr: val}}

              8 ->
                {:cont, %{acc | relasz_count: acc.relasz_count + 1, relasz: val}}

              9 ->
                {:cont, %{acc | relaent_count: acc.relaent_count + 1, relaent: val}}

              10 ->
                {:cont, %{acc | strsz_count: acc.strsz_count + 1, strsz: val}}

              11 ->
                {:cont, %{acc | syment_count: acc.syment_count + 1, syment: val}}

              17 ->
                {:cont, %{acc | rel_count: acc.rel_count + 1, rel_vaddr: val}}

              18 ->
                {:cont, %{acc | relsz_count: acc.relsz_count + 1, relsz: val}}

              19 ->
                {:cont, %{acc | relent_count: acc.relent_count + 1, relent: val}}

              20 ->
                {:cont, %{acc | pltrel_count: acc.pltrel_count + 1, pltrel: val}}

              23 ->
                {:cont, %{acc | jmprel_count: acc.jmprel_count + 1, jmprel_vaddr: val}}

              0x6FFFFEF5 ->
                {:cont, %{acc | gnu_hash_count: acc.gnu_hash_count + 1, gnu_hash_vaddr: val}}

              0x6FFFFFFE ->
                {:cont, %{acc | verneed_count: acc.verneed_count + 1, verneed_vaddr: val}}

              0x6FFFFFFF ->
                {:cont, %{acc | verneednum_count: acc.verneednum_count + 1, verneednum: val}}

              _ ->
                {:cont, acc}
            end
        end
      end)

    cond do
      not is_nil(st.disallowed_tag) ->
        {:error, "disallowed ELF64 dynamic tag #{st.disallowed_tag}"}

      not st.saw_null ->
        {:error, "ELF64 PT_DYNAMIC missing DT_NULL terminator"}

      st.non_null_count == 0 ->
        {:error, "ELF64 PT_DYNAMIC contains only DT_NULL"}

      st.strtab_count != 1 or st.strsz_count != 1 or st.strsz == 0 or
          st.strsz > @max_elf64_strtab_bytes ->
        {:error, "invalid or duplicate ELF64 DT_STRTAB / DT_STRSZ"}

      st.symtab_count != 1 or st.syment_count != 1 or st.syment != 24 ->
        {:error, "invalid or missing ELF64 DT_SYMTAB / DT_SYMENT"}

      st.hash_count > 1 or st.gnu_hash_count > 1 ->
        {:error, "duplicate ELF64 DT_HASH / DT_GNU_HASH"}

      st.rela_count > 1 or st.relasz_count > 1 or st.relaent_count > 1 or
        (st.rela_count == 1 and
           (st.relasz_count != 1 or st.relaent_count != 1 or st.relaent != 24)) or
        (st.rela_count == 0 and st.relasz_count == 1 and st.relasz > 0) or
          (st.relaent_count == 1 and st.relaent != 24) ->
        {:error, "invalid or inconsistent ELF64 DT_RELA / DT_RELASZ / DT_RELAENT"}

      st.rel_count > 1 or st.relsz_count > 1 or st.relent_count > 1 or
        (st.rel_count == 1 and
           (st.relsz_count != 1 or st.relent_count != 1 or st.relent != 16)) or
        (st.rel_count == 0 and st.relsz_count == 1 and st.relsz > 0) or
          (st.relent_count == 1 and st.relent != 16) ->
        {:error, "invalid or inconsistent ELF64 DT_REL / DT_RELSZ / DT_RELENT"}

      st.jmprel_count > 1 or st.pltrelsz_count > 1 or st.pltrel_count > 1 or
        (st.jmprel_count == 1 and
           (st.pltrelsz_count != 1 or st.pltrel_count != 1 or st.pltrel not in [7, 17])) or
        (st.jmprel_count == 0 and st.pltrelsz_count == 1 and st.pltrelsz > 0) or
          (st.pltrel_count == 1 and st.pltrel not in [7, 17]) ->
        {:error, "invalid or inconsistent ELF64 DT_JMPREL / DT_PLTRELSZ / DT_PLTREL"}

      st.verneed_count > 1 or st.verneednum_count > 1 or st.verneed_count != st.verneednum_count ->
        {:error, "invalid or mismatched ELF64 DT_VERNEED / DT_VERNEEDNUM"}

      true ->
        with {:ok, strtab_off} <-
               elf64_vaddr_to_offset(phdrs, fsize, st.strtab_vaddr, st.strsz),
             {:ok, strtab} <- pread_exact(fd, strtab_off, st.strsz),
             {:ok, needed_names, libc_family} <-
               validate_elf64_needed_deps(
                 Enum.reverse(st.needed),
                 strtab,
                 expected_libc_env
               ) do
          {:ok,
           st
           |> Map.put(:strtab, strtab)
           |> Map.put(:strtab_off, strtab_off)
           |> Map.put(:needed_names, needed_names)
           |> Map.put(:libc_family, libc_family)}
        else
          :error -> {:error, "ELF64 DT_STRTAB outside PT_LOAD"}
          {:error, _} = err -> err
        end
    end
  end

  defp validate_elf64_needed_deps(indices, strtab, expected_libc_env) do
    res =
      Enum.reduce_while(indices, {:ok, [], false, false}, fn idx,
                                                             {:ok, acc, saw_gnu?, saw_musl?} ->
        case read_cstr(strtab, idx) do
          {:ok, dep} ->
            case classify_linux_standalone_dep(dep) do
              :disallowed ->
                {:halt, {:error, "disallowed ELF64 DT_NEEDED dependency #{inspect(dep)}"}}

              :gnu ->
                if expected_libc_env == :musl do
                  {:halt,
                   {:error,
                    "ELF64 musl target binary links contradictory glibc dependency #{inspect(dep)}"}}
                else
                  {:cont, {:ok, [dep | acc], true, saw_musl?}}
                end

              :musl ->
                if expected_libc_env == :gnu do
                  {:halt,
                   {:error,
                    "ELF64 glibc target binary links contradictory musl dependency #{inspect(dep)}"}}
                else
                  {:cont, {:ok, [dep | acc], saw_gnu?, true}}
                end

              :shared ->
                {:cont, {:ok, [dep | acc], saw_gnu?, saw_musl?}}
            end

          :error ->
            {:halt, {:error, "invalid ELF64 DT_NEEDED string offset #{idx}"}}
        end
      end)

    case res do
      {:ok, _deps, true, true} ->
        {:error, "ELF64 binary mixes contradictory glibc and musl DT_NEEDED dependencies"}

      {:ok, deps, saw_gnu?, saw_musl?} ->
        libc_family =
          cond do
            saw_musl? -> :musl
            saw_gnu? -> :gnu
            true -> nil
          end

        {:ok, Enum.reverse(deps), libc_family}

      {:error, _} = err ->
        err
    end
  end

  defp classify_linux_standalone_dep(dep) when is_binary(dep) do
    if String.contains?(dep, "/") or String.contains?(dep, "..") do
      :disallowed
    else
      cond do
        dep == "libc.so" ->
          :musl

        strictly_versioned_so_dep?(dep, "libc.so") or
          strictly_versioned_so_dep?(dep, "libm.so") or
          strictly_versioned_so_dep?(dep, "libpthread.so") or
          strictly_versioned_so_dep?(dep, "libdl.so") or
          strictly_versioned_so_dep?(dep, "librt.so") or
          strictly_versioned_so_dep?(dep, "ld-linux.so") or
            safe_prefixed_so_dep?(dep, "ld-linux-") ->
          :gnu

        safe_prefixed_so_dep?(dep, "libc.musl-") or safe_prefixed_so_dep?(dep, "ld-musl-") ->
          :musl

        versioned_so_dep?(dep, "libgcc_s.so") or versioned_so_dep?(dep, "libatomic.so") ->
          :shared

        true ->
          :disallowed
      end
    end
  end

  defp allowed_linux_standalone_dep?(dep, expected_libc_env) when is_binary(dep) do
    case {classify_linux_standalone_dep(dep), expected_libc_env} do
      {:disallowed, _} -> false
      {:gnu, :musl} -> false
      {:musl, :gnu} -> false
      _ -> true
    end
  end

  defp strictly_versioned_so_dep?(dep, stem) do
    String.starts_with?(dep, stem <> ".") and
      Regex.match?(
        ~r/\A[0-9]+\z/,
        binary_part(dep, byte_size(stem) + 1, byte_size(dep) - byte_size(stem) - 1)
      )
  end

  defp versioned_so_dep?(dep, stem) do
    dep == stem or
      (String.starts_with?(dep, stem <> ".") and
         Regex.match?(
           ~r/\A\d+(?:\.\d+)*\z/,
           binary_part(dep, byte_size(stem) + 1, byte_size(dep) - byte_size(stem) - 1)
         ))
  end

  defp safe_prefixed_so_dep?(dep, prefix) do
    if String.starts_with?(dep, prefix) do
      rest = binary_part(dep, byte_size(prefix), byte_size(dep) - byte_size(prefix))
      Regex.match?(~r/\A[a-z0-9][a-z0-9_-]*\.so(?:\.[12])?\z/, rest)
    else
      false
    end
  end

  defp resolve_elf64_dynsym_counts_from_dynamic(fd, fsize, phdrs, dyn_info) do
    sysv_res =
      if dyn_info.hash_count == 1 do
        with {:ok, off} <- elf64_vaddr_to_offset(phdrs, fsize, dyn_info.hash_vaddr, 8),
             {:ok, <<nbucket::little-32, nchain::little-32>>} <- pread_exact(fd, off, 8),
             true <- nbucket > 0 and nchain > 0,
             total_bytes = (2 + nbucket + nchain) * 4,
             true <- total_bytes <= @max_elf64_meta_bytes,
             {:ok, ^off} <-
               elf64_vaddr_to_offset(phdrs, fsize, dyn_info.hash_vaddr, total_bytes),
             {:ok, hash_bin} <- pread_exact(fd, off + 8, (nbucket + nchain) * 4),
             :ok <- validate_sysv_hash_tables(hash_bin, nbucket, nchain) do
          {:ok, nchain}
        else
          {:error, reason} when is_binary(reason) -> {:error, reason}
          _ -> {:error, "malformed ELF64 DT_HASH table"}
        end
      else
        {:ok, nil}
      end

    gnu_res =
      if dyn_info.gnu_hash_count == 1 do
        resolve_elf64_gnu_hash_dynsym_count(fd, fsize, phdrs, dyn_info.gnu_hash_vaddr)
      else
        {:ok, nil}
      end

    with {:ok, sysv_nchain} <- sysv_res,
         {:ok, gnu_info} <- gnu_res do
      gnu_min_count =
        case gnu_info do
          {:bounded, n} -> n
          {:empty, symoffset} -> symoffset
          nil -> nil
        end

      if is_integer(sysv_nchain) and is_integer(gnu_min_count) and gnu_min_count > sysv_nchain do
        {:error, "inconsistent ELF64 DT_HASH (#{sysv_nchain}) and DT_GNU_HASH (#{gnu_min_count})"}
      else
        {:ok, %{sysv: sysv_nchain, gnu: gnu_info}}
      end
    end
  end

  defp validate_sysv_hash_tables(hash_bin, nbucket, nchain) do
    buckets_bytes = nbucket * 4
    buckets_bin = binary_part(hash_bin, 0, buckets_bytes)
    chains_bin = binary_part(hash_bin, buckets_bytes, nchain * 4)

    buckets_ok? =
      Enum.all?(0..(nbucket - 1), fn i ->
        <<b::little-32>> = binary_part(buckets_bin, i * 4, 4)
        b < nchain
      end)

    cond do
      not buckets_ok? ->
        {:error, "ELF64 DT_HASH bucket entry out of bounds (nchain=#{nchain})"}

      not Enum.all?(0..(nchain - 1), fn j ->
        <<c::little-32>> = binary_part(chains_bin, j * 4, 4)
        c < nchain
      end) ->
        {:error, "ELF64 DT_HASH chain entry out of bounds (nchain=#{nchain})"}

      nchain <= 1 ->
        :ok

      true ->
        Enum.reduce_while(1..(nchain - 1)//1, MapSet.new(), fn start, verified ->
          if MapSet.member?(verified, start) do
            {:cont, verified}
          else
            case walk_sysv_hash_chain(chains_bin, start, MapSet.new(), verified) do
              {:ok, next_verified} -> {:cont, next_verified}
              {:error, _} = err -> {:halt, err}
            end
          end
        end)
        |> case do
          {:error, _} = err -> err
          _ -> :ok
        end
    end
  end

  defp walk_sysv_hash_chain(_chains_bin, 0, path, verified),
    do: {:ok, MapSet.union(verified, path)}

  defp walk_sysv_hash_chain(chains_bin, curr, path, verified) do
    cond do
      MapSet.member?(verified, curr) ->
        {:ok, MapSet.union(verified, path)}

      MapSet.member?(path, curr) ->
        {:error, "cyclic ELF64 DT_HASH chain at symbol index #{curr}"}

      true ->
        <<next::little-32>> = binary_part(chains_bin, curr * 4, 4)
        walk_sysv_hash_chain(chains_bin, next, MapSet.put(path, curr), verified)
    end
  end

  defp resolve_elf64_gnu_hash_dynsym_count(fd, fsize, phdrs, gnu_hash_vaddr) do
    with {:ok, base_off, avail} <- elf64_vaddr_to_offset_and_avail(phdrs, fsize, gnu_hash_vaddr),
         true <- avail >= 16,
         {:ok,
          <<nbuckets::little-32, symoffset::little-32, bloom_size::little-32,
            bloom_shift::little-32>>} <- pread_exact(fd, base_off, 16),
         true <-
           nbuckets > 0 and symoffset > 0 and bloom_size > 0 and
             band(bloom_size, bloom_size - 1) == 0 and bloom_shift < 64,
         buckets_rel = 16 + bloom_size * 8,
         chains_rel = buckets_rel + nbuckets * 4,
         true <- chains_rel <= min(avail, @max_elf64_meta_bytes),
         {:ok, buckets_bin} <- pread_exact(fd, base_off + buckets_rel, nbuckets * 4) do
      bucket_scan =
        Enum.reduce_while(0..(nbuckets - 1), {:ok, 0}, fn i, {:ok, acc} ->
          <<b::little-32>> = binary_part(buckets_bin, i * 4, 4)

          cond do
            b == 0 -> {:cont, {:ok, acc}}
            b < symoffset -> {:halt, {:error, "malformed ELF64 DT_GNU_HASH bucket < symoffset"}}
            true -> {:cont, {:ok, max(acc, b)}}
          end
        end)

      case bucket_scan do
        {:error, _} = err ->
          err

        {:ok, 0} ->
          {:ok, {:empty, symoffset}}

        {:ok, max_bucket} ->
          chain_start = base_off + chains_rel + (max_bucket - symoffset) * 4
          chain_limit = base_off + min(avail, @max_elf64_meta_bytes)

          if chain_start + 4 > chain_limit do
            {:error, "unterminated or out-of-bounds ELF64 DT_GNU_HASH chain"}
          else
            max_words = div(chain_limit - chain_start, 4)

            with {:ok, chain_bin} <- pread_exact(fd, chain_start, max_words * 4) do
              walk_gnu_hash_chain_bin(chain_bin, 0, max_words, max_bucket)
            end
          end
      end
    else
      _ -> {:error, "malformed ELF64 DT_GNU_HASH table"}
    end
  end

  defp walk_gnu_hash_chain_bin(_bin, idx, max_words, _sym_idx) when idx >= max_words do
    {:error, "unterminated or out-of-bounds ELF64 DT_GNU_HASH chain"}
  end

  defp walk_gnu_hash_chain_bin(bin, idx, max_words, sym_idx) do
    <<word::little-32>> = binary_part(bin, idx * 4, 4)

    if band(word, 1) == 1 do
      {:ok, {:bounded, sym_idx + 1}}
    else
      walk_gnu_hash_chain_bin(bin, idx + 1, max_words, sym_idx + 1)
    end
  end

  defp validate_elf64_dynsym_fd(fd, fsize, hdr, phdrs, dyn_info, strict_undef?) do
    with {:ok, hash_counts} <-
           resolve_elf64_dynsym_counts_from_dynamic(fd, fsize, phdrs, dyn_info) do
      if hdr.e_shoff == 0 and hdr.e_shnum == 0 do
        # Stripped section headers: require bounded DT_SYMTAB coverage via DT_HASH
        # or non-empty DT_GNU_HASH (empty DT_GNU_HASH without DT_HASH fails closed).
        count_res =
          cond do
            is_integer(hash_counts.sysv) and hash_counts.sysv > 0 ->
              {:ok, hash_counts.sysv}

            match?({:bounded, n} when is_integer(n) and n > 0, hash_counts.gnu) ->
              {:bounded, n} = hash_counts.gnu
              {:ok, n}

            match?({:empty, _}, hash_counts.gnu) ->
              {:error,
               "ELF64 shared library has stripped section headers and an empty DT_GNU_HASH without DT_HASH to bound DT_SYMTAB"}

            true ->
              {:error,
               "ELF64 shared library has stripped section headers and no valid DT_HASH/DT_GNU_HASH to bound DT_SYMTAB"}
          end

        with {:ok, count} <- count_res do
          if count * 24 <= @max_elf64_meta_bytes do
            bytes = count * 24

            with {:ok, sym_off} <-
                   elf64_vaddr_to_offset(phdrs, fsize, dyn_info.symtab_vaddr, bytes),
                 {:ok, sym_bin} <- pread_exact(fd, sym_off, bytes),
                 :ok <- validate_elf64_dynamic_relocs_fd(fd, fsize, phdrs, dyn_info, count) do
              scan_elf64_dynsym_entries(sym_bin, count, dyn_info.strtab, strict_undef?)
            else
              :error -> {:error, "ELF64 DT_SYMTAB outside PT_LOAD"}
              {:error, _} = err -> err
            end
          else
            {:error, "ELF64 DT_SYMTAB exceeds maximum metadata size"}
          end
        end
      else
        # Section headers present: fail closed if malformed, missing SHT_DYNSYM,
        # or if SHT_DYNSYM.sh_link disagrees with DT_STRTAB / DT_STRSZ.
        with {:ok, sections} <- parse_elf64_sections_fd(fd, fsize, hdr) do
          case Enum.find(sections, &(&1.sh_type == 11)) do
            nil ->
              {:error, "ELF64 shared library is missing SHT_DYNSYM section"}

            dynsym_sec ->
              with {:ok, str_sec} <- fetch_section(sections, dynsym_sec.sh_link),
                   true <-
                     dynsym_sec.sh_entsize == 24 and dynsym_sec.sh_size > 0 and
                       dynsym_sec.sh_size <= @max_elf64_meta_bytes and
                       rem(dynsym_sec.sh_size, 24) == 0 and
                       dynsym_sec.sh_offset + dynsym_sec.sh_size <= fsize,
                   :ok <- check_linked_dynstr_section(str_sec, dyn_info, "SHT_DYNSYM"),
                   {:ok, dyn_sym_off} <-
                     elf64_vaddr_to_offset(
                       phdrs,
                       fsize,
                       dyn_info.symtab_vaddr,
                       dynsym_sec.sh_size
                     ),
                   true <- dyn_sym_off == dynsym_sec.sh_offset,
                   count = div(dynsym_sec.sh_size, 24),
                   true <- hash_counts_compatible?(count, hash_counts),
                   :ok <- validate_elf64_dynamic_relocs_fd(fd, fsize, phdrs, dyn_info, count),
                   {:ok, sym_bin} <- pread_exact(fd, dynsym_sec.sh_offset, dynsym_sec.sh_size) do
                scan_elf64_dynsym_entries(sym_bin, count, dyn_info.strtab, strict_undef?)
              else
                {:error, reason} when is_binary(reason) -> {:error, reason}
                _ -> {:error, "malformed ELF64 .dynsym or linked SHT_STRTAB section"}
              end
          end
        else
          {:error, reason} ->
            {:error, "malformed ELF64 section header table: #{inspect(reason)}"}
        end
      end
    end
  end

  defp check_linked_dynstr_section(str_sec, dyn_info, label) do
    cond do
      str_sec.sh_type != 3 ->
        {:error, "ELF64 #{label} sh_link does not reference an SHT_STRTAB section"}

      str_sec.sh_offset != dyn_info.strtab_off or str_sec.sh_size != dyn_info.strsz ->
        {:error, "ELF64 #{label} linked SHT_STRTAB disagrees with DT_STRTAB / DT_STRSZ"}

      true ->
        :ok
    end
  end

  defp validate_elf64_dynamic_relocs_fd(fd, fsize, phdrs, dyn_info, sym_count) do
    tables =
      []
      |> then(fn acc ->
        if dyn_info.rela_count == 1 and dyn_info.relasz > 0,
          do: [{dyn_info.rela_vaddr, dyn_info.relasz, 24, "DT_RELA"} | acc],
          else: acc
      end)
      |> then(fn acc ->
        if dyn_info.rel_count == 1 and dyn_info.relsz > 0,
          do: [{dyn_info.rel_vaddr, dyn_info.relsz, 16, "DT_REL"} | acc],
          else: acc
      end)
      |> then(fn acc ->
        if dyn_info.jmprel_count == 1 and dyn_info.pltrelsz > 0 do
          entsize = if dyn_info.pltrel == 7, do: 24, else: 16
          [{dyn_info.jmprel_vaddr, dyn_info.pltrelsz, entsize, "DT_JMPREL"} | acc]
        else
          acc
        end
      end)

    Enum.reduce_while(tables, :ok, fn {vaddr, sz, entsize, label}, :ok ->
      with true <- sz <= @max_elf64_meta_bytes and rem(sz, entsize) == 0,
           {:ok, off} <- elf64_vaddr_to_offset(phdrs, fsize, vaddr, sz),
           {:ok, rel_bin} <- pread_exact(fd, off, sz) do
        n = div(sz, entsize)

        case Enum.reduce_while(0..(n - 1)//1, :ok, fn i, :ok ->
               <<_r_offset::little-64, r_info::little-64>> = binary_part(rel_bin, i * entsize, 16)
               r_sym = bsr(r_info, 32)

               if r_sym >= sym_count do
                 {:halt,
                  {:error,
                   "ELF64 #{label} relocation references out-of-bounds .dynsym index #{r_sym} (count=#{sym_count})"}}
               else
                 {:cont, :ok}
               end
             end) do
          :ok -> {:cont, :ok}
          {:error, _} = err -> {:halt, err}
        end
      else
        {:error, reason} when is_binary(reason) -> {:halt, {:error, reason}}
        _ -> {:halt, {:error, "malformed or out-of-bounds ELF64 #{label} relocation table"}}
      end
    end)
  end

  defp hash_counts_compatible?(count, %{sysv: sysv, gnu: gnu}) do
    sysv_ok? = is_nil(sysv) or count == sysv

    gnu_ok? =
      case gnu do
        nil -> true
        {:empty, symoffset} -> count >= symoffset
        {:bounded, gnu_count} -> count >= gnu_count
      end

    sysv_ok? and gnu_ok?
  end

  defp scan_elf64_dynsym_entries(_sym_bin, count, _strtab, _strict_undef?) when count <= 1,
    do: :ok

  defp scan_elf64_dynsym_entries(sym_bin, count, strtab, strict_undef?) do
    Enum.reduce_while(1..(count - 1)//1, :ok, fn i, :ok ->
      <<st_name::little-32, _st_info::8, _st_other::8, st_shndx::little-16, _st_value::little-64,
        _st_size::little-64>> = binary_part(sym_bin, i * 24, 24)

      if st_shndx == 0 and st_name != 0 do
        case read_cstr(strtab, st_name) do
          {:ok, name} ->
            cond do
              modular_runtime_symbol?(name) ->
                {:halt,
                 {:error,
                  "ELF64 shared library has forbidden Modular runtime undefined symbol #{inspect(name)}"}}

              strict_undef? and not MapSet.member?(@elf_allowed_undef_symbols, name) ->
                hint =
                  if String.starts_with?(name, "__") do
                    " (raw ELF linker does not supply libgcc/compiler-rt builtins for this target; " <>
                      "pass a target cross-CC/zig via :cross_cc or target a CPU with native instruction support)"
                  else
                    ""
                  end

                {:halt,
                 {:error,
                  "ELF64 standalone shared library has unexpected undefined symbol #{inspect(name)}#{hint}"}}

              true ->
                {:cont, :ok}
            end

          :error ->
            {:halt, {:error, "invalid ELF64 .dynsym symbol name offset"}}
        end
      else
        {:cont, :ok}
      end
    end)
  end

  defp modular_runtime_symbol?(name) when is_binary(name) do
    Enum.any?(
      ["KGEN_", "_AsyncRT", "AsyncRT", "MGPRT", "M_Async", "max_"],
      &String.starts_with?(name, &1)
    )
  end

  @doc false
  @spec extract_elf64_min_glibc_version(String.t() | nil) ::
          {:ok, {non_neg_integer(), non_neg_integer()}} | :none | {:error, String.t()}
  def extract_elf64_min_glibc_version(nil), do: :none

  def extract_elf64_min_glibc_version(path) when is_binary(path) do
    with_elf64_fd(path, fn fd, fsize ->
      with {:ok, hdr} <- parse_elf64_header_fd(fd, fsize, 3),
           {:ok, phdrs} <- parse_elf64_phdrs_fd(fd, fsize, hdr),
           :ok <- validate_elf64_loads(phdrs, fsize),
           {:ok, dyn_info} <- validate_elf64_dynamic_fd(fd, fsize, phdrs, nil),
           {:ok, versions} <-
             parse_elf64_verneed_glibc_versions_fd(fd, fsize, hdr, phdrs, dyn_info, nil) do
        case versions do
          [_ | _] -> {:ok, Enum.max(versions)}
          [] -> :none
        end
      end
    end)
  end

  defp parse_elf64_verneed_glibc_versions_fd(fd, fsize, hdr, phdrs, dyn_info, expected_libc_env) do
    effective_libc_env = expected_libc_env || Map.get(dyn_info, :libc_family)

    sec_check =
      if hdr.e_shoff == 0 and hdr.e_shnum == 0 do
        {:ok, nil}
      else
        case parse_elf64_sections_fd(fd, fsize, hdr) do
          {:ok, sections} ->
            case Enum.filter(sections, &(&1.sh_type == 0x6FFFFFFE)) do
              [] ->
                {:ok, nil}

              [ver_sec] ->
                with {:ok, str_sec} <- fetch_section(sections, ver_sec.sh_link),
                     true <-
                       str_sec.sh_type == 3 and
                         str_sec.sh_offset == dyn_info.strtab_off and
                         str_sec.sh_size == dyn_info.strsz,
                     true <-
                       ver_sec.sh_size <= @max_elf64_meta_bytes and
                         ver_sec.sh_offset + ver_sec.sh_size <= fsize do
                  cond do
                    dyn_info.verneed_count == 0 ->
                      {:error, "ELF64 SHT_GNU_verneed present without DT_VERNEED"}

                    ver_sec.sh_addr != dyn_info.verneed_vaddr ->
                      {:error,
                       "ELF64 SHT_GNU_verneed sh_addr (#{ver_sec.sh_addr}) disagrees with DT_VERNEED (#{dyn_info.verneed_vaddr})"}

                    ver_sec.sh_info != dyn_info.verneednum ->
                      {:error,
                       "ELF64 SHT_GNU_verneed sh_info (#{ver_sec.sh_info}) disagrees with DT_VERNEEDNUM (#{dyn_info.verneednum})"}

                    true ->
                      {:ok, ver_sec}
                  end
                else
                  _ -> {:error, "malformed ELF64 SHT_GNU_verneed or linked SHT_STRTAB section"}
                end

              [_ | _] ->
                {:error, "duplicate ELF64 SHT_GNU_verneed sections"}
            end

          {:error, reason} ->
            {:error, "malformed ELF64 section header table: #{inspect(reason)}"}
        end
      end

    with {:ok, ver_sec} <- sec_check do
      if dyn_info.verneed_count == 0 do
        {:ok, []}
      else
        cond do
          dyn_info.verneednum == 0 or dyn_info.verneednum > 4096 ->
            {:error, "invalid ELF64 DT_VERNEEDNUM #{dyn_info.verneednum}"}

          true ->
            with {:ok, off, avail} <-
                   elf64_vaddr_to_offset_and_avail(phdrs, fsize, dyn_info.verneed_vaddr),
                 true <- is_nil(ver_sec) or ver_sec.sh_offset == off,
                 sec_cap = if(is_nil(ver_sec), do: avail, else: min(avail, ver_sec.sh_size)),
                 read_len = min(sec_cap, @max_elf64_meta_bytes),
                 {:ok, ver_bin} <- pread_exact(fd, off, read_len),
                 needed_set = MapSet.new(Map.get(dyn_info, :needed_names, [])),
                 {:ok, versions, _spans, _aux_total} <-
                   parse_verneed_chain_strict(
                     ver_bin,
                     0,
                     dyn_info.verneednum,
                     dyn_info.strtab,
                     needed_set,
                     effective_libc_env,
                     [],
                     [],
                     0
                   ) do
              if effective_libc_env == :musl and versions != [] do
                {:error, "ELF64 musl target binary contains contradictory GLIBC DT_VERNEED tags"}
              else
                {:ok, versions}
              end
            else
              false -> {:error, "ELF64 SHT_GNU_verneed offset disagrees with DT_VERNEED"}
              :error -> {:error, "ELF64 DT_VERNEED outside PT_LOAD"}
              {:error, _} = err -> err
            end
        end
      end
    end
  end

  defp record_non_overlapping_span(spans, pos, len) do
    end_pos = pos + len

    if Enum.any?(spans, fn {s, e} -> pos < e and s < end_pos end) do
      {:error, "overlapping ELF64 DT_VERNEED / Vernaux records at offset #{pos}"}
    else
      {:ok, [{pos, end_pos} | spans]}
    end
  end

  defp parse_verneed_chain_strict(
         _bin,
         _pos,
         0,
         _strtab,
         _needed_set,
         _libc_env,
         acc,
         spans,
         aux_total
       ),
       do: {:ok, acc, spans, aux_total}

  defp parse_verneed_chain_strict(
         bin,
         pos,
         rem_cnt,
         _strtab,
         _needed_set,
         _libc_env,
         _acc,
         _spans,
         _aux_total
       )
       when pos + 16 > byte_size(bin) and rem_cnt > 0 do
    {:error, "truncated ELF64 DT_VERNEED entry"}
  end

  defp parse_verneed_chain_strict(
         bin,
         pos,
         rem_cnt,
         strtab,
         needed_set,
         libc_env,
         acc,
         spans,
         aux_total
       ) do
    <<vn_version::little-16, vn_cnt::little-16, vn_file::little-32, vn_aux::little-32,
      vn_next::little-32>> = binary_part(bin, pos, 16)

    with {:ok, spans} <- record_non_overlapping_span(spans, pos, 16),
         {:ok, file_name} <-
           (case read_cstr(strtab, vn_file) do
              {:ok, name} -> {:ok, name}
              :error -> {:error, "invalid ELF64 Verneed vn_file string offset"}
            end) do
      cond do
        vn_version != 1 ->
          {:error, "unsupported ELF64 Verneed vn_version=#{vn_version} (expected 1)"}

        not allowed_linux_standalone_dep?(file_name, libc_env) ->
          {:error, "disallowed or incompatible ELF64 Verneed library #{inspect(file_name)}"}

        not MapSet.member?(needed_set, file_name) ->
          {:error, "ELF64 Verneed library #{inspect(file_name)} is not declared in DT_NEEDED"}

        vn_cnt == 0 ->
          {:error, "invalid ELF64 Verneed entry with vn_cnt=0"}

        vn_aux < 16 ->
          {:error, "invalid ELF64 Verneed vn_aux offset #{vn_aux}"}

        rem_cnt > 1 and vn_next < 16 ->
          {:error, "truncated ELF64 Verneed chain (vn_next=#{vn_next} with #{rem_cnt} remaining)"}

        rem_cnt == 1 and vn_next != 0 ->
          {:error, "malformed ELF64 Verneed terminator (expected vn_next=0, got #{vn_next})"}

        true ->
          with {:ok, next_acc, spans, aux_total} <-
                 parse_vernaux_chain_strict(
                   bin,
                   pos + vn_aux,
                   vn_cnt,
                   strtab,
                   libc_env,
                   acc,
                   spans,
                   aux_total
                 ) do
            if rem_cnt == 1 do
              {:ok, next_acc, spans, aux_total}
            else
              parse_verneed_chain_strict(
                bin,
                pos + vn_next,
                rem_cnt - 1,
                strtab,
                needed_set,
                libc_env,
                next_acc,
                spans,
                aux_total
              )
            end
          end
      end
    end
  end

  defp parse_vernaux_chain_strict(_bin, _pos, 0, _strtab, _libc_env, acc, spans, aux_total),
    do: {:ok, acc, spans, aux_total}

  defp parse_vernaux_chain_strict(_bin, _pos, _cnt, _strtab, _libc_env, _acc, _spans, aux_total)
       when aux_total >= 4096 do
    {:error, "excessive ELF64 Vernaux entry count"}
  end

  defp parse_vernaux_chain_strict(bin, pos, cnt, _strtab, _libc_env, _acc, _spans, _aux_total)
       when pos + 16 > byte_size(bin) and cnt > 0 do
    {:error, "truncated ELF64 Vernaux entry"}
  end

  defp parse_vernaux_chain_strict(bin, pos, cnt, strtab, libc_env, acc, spans, aux_total) do
    <<_vna_hash::little-32, _vna_flags::little-16, _vna_other::little-16, vna_name::little-32,
      vna_next::little-32>> = binary_part(bin, pos, 16)

    with {:ok, spans} <- record_non_overlapping_span(spans, pos, 16) do
      case read_cstr(strtab, vna_name) do
        :error ->
          {:error, "invalid ELF64 Vernaux vna_name string offset"}

        {:ok, ""} ->
          {:error, "empty ELF64 Vernaux version name"}

        {:ok, ver_name} ->
          ver_res =
            case ver_name do
              "GLIBC_ABI_DT_RELR" ->
                {:ok, [{2, 36} | acc]}

              "GLIBC_" <> ver_str ->
                case Regex.run(~r/\A(\d{1,6})\.(\d{1,6})(?:\.(\d{1,6}))?\z/, ver_str) do
                  [_, maj, min | _] ->
                    {:ok, [{String.to_integer(maj), String.to_integer(min)} | acc]}

                  _ ->
                    {:error, "unrecognized or malformed ELF64 GLIBC version #{inspect(ver_name)}"}
                end

              _ ->
                {:ok, acc}
            end

          with {:ok, next_acc} <- ver_res do
            cond do
              cnt > 1 and vna_next < 16 ->
                {:error,
                 "truncated ELF64 Vernaux chain (vna_next=#{vna_next} with #{cnt} remaining)"}

              cnt == 1 and vna_next != 0 ->
                {:error,
                 "malformed ELF64 Vernaux terminator (expected vna_next=0, got #{vna_next})"}

              cnt == 1 ->
                {:ok, next_acc, spans, aux_total + 1}

              true ->
                parse_vernaux_chain_strict(
                  bin,
                  pos + vna_next,
                  cnt - 1,
                  strtab,
                  libc_env,
                  next_acc,
                  spans,
                  aux_total + 1
                )
            end
          end
      end
    end
  end

  @doc false
  @spec extract_elf64_riscv_arch_string(String.t()) ::
          {:ok, String.t()} | :none | {:error, String.t()}
  def extract_elf64_riscv_arch_string(path) when is_binary(path) do
    with_elf64_fd(path, fn fd, fsize ->
      case parse_elf64_header_any_type_fd(fd, fsize) do
        {:ok, hdr} ->
          extract_elf64_riscv_arch_string_fd(fd, fsize, hdr, nil)

        {:error, reason} when is_binary(reason) ->
          {:error, reason}

        {:error, reason} ->
          {:error, "invalid ELF64 header (#{inspect(reason)})"}
      end
    end)
  end

  @doc false
  @spec extract_elf64_riscv_arch_requirements(String.t()) ::
          {:ok, {[atom()], [String.t()]}} | :none | {:error, String.t()}
  def extract_elf64_riscv_arch_requirements(path) when is_binary(path) do
    case extract_elf64_riscv_arch_string(path) do
      {:ok, arch} -> Hardware.extract_riscv64_arch_string_requirements_checked(arch)
      :none -> :none
      {:error, _} = err -> err
    end
  end

  defp validate_elf64_riscv_attributes_fd(_fd, _fsize, %{e_machine: m}, _phdrs, _req?)
       when m != 243,
       do: :ok

  defp validate_elf64_riscv_attributes_fd(fd, fsize, hdr, phdrs, require_attrs?) do
    case extract_elf64_riscv_arch_string_fd(fd, fsize, hdr, phdrs) do
      {:ok, _arch} ->
        :ok

      :none ->
        if require_attrs? do
          {:error,
           "ELF64 RISC-V binary is missing required .riscv.attributes / PT_RISCV_ATTRIBUTES Tag_RISCV_arch metadata"}
        else
          :ok
        end

      {:error, _} = err ->
        err
    end
  end

  defp extract_elf64_riscv_arch_string_fd(_fd, _fsize, %{e_machine: m}, _phdrs) when m != 243,
    do: :none

  defp extract_elf64_riscv_arch_string_fd(fd, fsize, hdr, phdrs_opt) do
    sec_spans_res =
      if hdr.e_shoff == 0 and hdr.e_shnum == 0 do
        {:ok, []}
      else
        case parse_elf64_sections_fd(fd, fsize, hdr) do
          {:ok, sections} ->
            spans =
              sections
              |> Enum.filter(&(&1.sh_type == 0x70000003))
              |> Enum.map(&{&1.sh_offset, &1.sh_size})

            {:ok, spans}

          {:error, reason} ->
            {:error, "malformed ELF64 section header table: #{inspect(reason)}"}
        end
      end

    phdr_spans_res =
      cond do
        is_list(phdrs_opt) ->
          spans =
            phdrs_opt
            |> Enum.filter(&(&1.p_type == 0x70000003))
            |> Enum.map(&{&1.p_offset, &1.p_filesz})

          {:ok, spans}

        hdr.e_type == 3 and hdr.e_phnum > 0 ->
          if hdr.e_phentsize != 56 or hdr.e_phnum > 256 do
            {:error, "invalid ELF64 program header metadata"}
          else
            with {:ok, phdrs} <- parse_elf64_phdrs_fd(fd, fsize, hdr) do
              spans =
                phdrs
                |> Enum.filter(&(&1.p_type == 0x70000003))
                |> Enum.map(&{&1.p_offset, &1.p_filesz})

              {:ok, spans}
            end
          end

        true ->
          {:ok, []}
      end

    with {:ok, sec_spans} <- sec_spans_res,
         {:ok, phdr_spans} <- phdr_spans_res do
      all_spans = sec_spans ++ phdr_spans

      cond do
        all_spans == [] ->
          :none

        not Enum.all?(all_spans, fn {off, sz} ->
          sz > 0 and sz <= @max_elf64_meta_bytes and off <= fsize and sz <= fsize - off
        end) ->
          {:error, "invalid or out-of-bounds ELF64 .riscv.attributes section or segment"}

        true ->
          all_spans
          |> Enum.uniq()
          |> Enum.reduce_while({:ok, {[], [], {%{}, %{}}}}, fn {off, sz},
                                                               {:ok,
                                                                {file_acc, scoped_acc, num_acc}} ->
            with {:ok, bin} <- pread_exact(fd, off, sz),
                 {:ok, {file_arches, scoped_arches, next_num_acc}} <-
                   parse_riscv_attributes_arch_strict(bin, num_acc) do
              {:cont,
               {:ok,
                {Enum.reverse(file_arches, file_acc), Enum.reverse(scoped_arches, scoped_acc),
                 next_num_acc}}}
            else
              {:error, _} = err -> {:halt, err}
            end
          end)
          |> case do
            {:error, _} = err ->
              err

            {:ok, {rev_file_arches, rev_scoped_arches, _num_tags}} ->
              file_arches = Enum.reverse(rev_file_arches)
              scoped_arches = Enum.reverse(rev_scoped_arches)

              case Enum.uniq_by(file_arches, &String.downcase/1) do
                [] ->
                  :none

                [single] ->
                  single_low = String.downcase(single)

                  conflicting_scoped =
                    scoped_arches
                    |> Enum.reject(fn {_scope, arch} -> String.downcase(arch) == single_low end)
                    |> Enum.uniq_by(fn {scope, arch} -> {scope, String.downcase(arch)} end)

                  if conflicting_scoped == [] do
                    {:ok, single}
                  else
                    scoped_desc =
                      Enum.map_join(conflicting_scoped, ", ", fn {scope, arch} ->
                        "#{scope}=#{inspect(arch)}"
                      end)

                    {:error,
                     "conflicting scoped Tag_RISCV_arch attributes in .riscv.attributes " <>
                       "(Tag_file=#{inspect(single)}, #{scoped_desc})"}
                  end

                conflicting ->
                  {:error,
                   "conflicting Tag_RISCV_arch attributes in .riscv.attributes: #{inspect(conflicting)}"}
              end
          end
      end
    end
  end

  defp parse_elf64_header_any_type_fd(fd, fsize) do
    if fsize < 64 do
      {:error, :truncated}
    else
      with {:ok, hdr_bin} <- pread_exact(fd, 0, 64) do
        case hdr_bin do
          <<0x7F, ?E, ?L, ?F, 2, 1, 1, _osabi, _pad::binary-size(8), e_type::little-16,
            e_machine::little-16, 1::little-32, _e_entry::little-64, e_phoff::little-64,
            e_shoff::little-64, e_flags::little-32, 64::little-16, e_phentsize::little-16,
            e_phnum::little-16, e_shentsize::little-16, e_shnum::little-16,
            _e_shstrndx::little-16>>
          when e_type in [1, 3] ->
            {:ok,
             %{
               e_type: e_type,
               e_machine: e_machine,
               e_flags: e_flags,
               e_phoff: e_phoff,
               e_phentsize: e_phentsize,
               e_phnum: e_phnum,
               e_shoff: e_shoff,
               e_shentsize: e_shentsize,
               e_shnum: e_shnum
             }}

          _ ->
            {:error, :invalid}
        end
      end
    end
  end

  defp parse_riscv_attributes_arch_strict(<<"A", rest::binary>>, num_tags_state)
       when byte_size(rest) > 0 do
    with {:ok, {file_acc, scoped_acc, next_num_tags_state}} <-
           parse_riscv_attr_vendor_subsections(rest, {[], [], num_tags_state}) do
      {:ok, {Enum.reverse(file_acc), Enum.reverse(scoped_acc), next_num_tags_state}}
    end
  end

  defp parse_riscv_attributes_arch_strict(<<"A">>, _num_tags_state),
    do: {:error, "empty .riscv.attributes section (missing vendor subsections)"}

  defp parse_riscv_attributes_arch_strict(_, _num_tags_state),
    do: {:error, "malformed .riscv.attributes format version (expected 'A')"}

  defp parse_riscv_attr_vendor_subsections(<<>>, acc), do: {:ok, acc}

  defp parse_riscv_attr_vendor_subsections(<<len::little-32, _::binary>> = bin, acc)
       when len >= 5 and len <= byte_size(bin) do
    payload = binary_part(bin, 4, len - 4)
    tail = binary_part(bin, len, byte_size(bin) - len)

    case read_cstr(payload, 0) do
      {:ok, ""} ->
        {:error, "empty vendor name in .riscv.attributes"}

      {:ok, "riscv"} ->
        name_len = byte_size("riscv") + 1
        sub_bin = binary_part(payload, name_len, byte_size(payload) - name_len)

        if byte_size(sub_bin) == 0 do
          {:error, "empty \"riscv\" vendor subsection in .riscv.attributes"}
        else
          with {:ok, next_acc} <- parse_riscv_attr_sub_subsections(sub_bin, acc) do
            parse_riscv_attr_vendor_subsections(tail, next_acc)
          end
        end

      {:ok, other} ->
        {:error, "unknown vendor subsection #{inspect(other)} in .riscv.attributes"}

      :error ->
        {:error, "unterminated vendor name in .riscv.attributes"}
    end
  end

  defp parse_riscv_attr_vendor_subsections(_, _acc),
    do: {:error, "truncated or out-of-bounds .riscv.attributes vendor subsection"}

  defp parse_riscv_attr_sub_subsections(<<>>, acc), do: {:ok, acc}

  defp parse_riscv_attr_sub_subsections(
         bin,
         {file_acc, scoped_acc, {file_num_tags, scoped_num_tags}}
       )
       when byte_size(bin) >= 5 do
    with {:ok, sub_tag, rest1} <- read_uleb128(bin),
         <<sub_len::little-32, _::binary>> <- rest1 do
      tag_bytes = byte_size(bin) - byte_size(rest1)

      if sub_len >= tag_bytes + 4 and sub_len <= byte_size(bin) do
        body_off = tag_bytes + 4
        body = binary_part(bin, body_off, sub_len - body_off)
        tail = binary_part(bin, sub_len, byte_size(bin) - sub_len)

        cond do
          sub_tag == 1 ->
            if byte_size(body) == 0 do
              {:error, "empty .riscv.attributes Tag_file subsection"}
            else
              with {:ok, {next_file_acc, next_file_num_tags}} <-
                     parse_riscv_attr_tags(body, file_acc, file_num_tags, "Tag_file subsection") do
                parse_riscv_attr_sub_subsections(
                  tail,
                  {next_file_acc, scoped_acc, {next_file_num_tags, scoped_num_tags}}
                )
              end
            end

          sub_tag in [2, 3] ->
            scope_tag_name = if sub_tag == 2, do: "Tag_section", else: "Tag_symbol"
            scope_label = "#{scope_tag_name} subsection"

            with {:ok, target_indices, attr_body} <-
                   parse_riscv_attr_scope_targets(body, scope_label) do
              if byte_size(attr_body) == 0 do
                {:error, "empty .riscv.attributes #{scope_label}"}
              else
                with {:ok, {rev_sub_arches, sub_num_tags}} <-
                       parse_riscv_attr_tags(attr_body, [], %{}, scope_label),
                     {:ok, next_scoped_num_tags} <-
                       merge_riscv_scoped_num_tags(
                         scoped_num_tags,
                         sub_tag,
                         scope_tag_name,
                         scope_label,
                         target_indices,
                         sub_num_tags
                       ) do
                  sub_arches = Enum.reverse(rev_sub_arches)

                  case Enum.uniq_by(sub_arches, &String.downcase/1) do
                    [_, _ | _] = conflicting ->
                      {:error,
                       "conflicting Tag_RISCV_arch attributes in .riscv.attributes #{scope_label}: #{inspect(conflicting)}"}

                    _ ->
                      tagged_arches = Enum.map(sub_arches, &{scope_tag_name, &1})

                      parse_riscv_attr_sub_subsections(
                        tail,
                        {file_acc, Enum.reverse(tagged_arches, scoped_acc),
                         {file_num_tags, next_scoped_num_tags}}
                      )
                  end
                end
              end
            end

          true ->
            {:error, "invalid .riscv.attributes sub-subsection scope tag #{sub_tag}"}
        end
      else
        {:error, "out-of-bounds .riscv.attributes sub-subsection length #{sub_len}"}
      end
    else
      _ -> {:error, "malformed .riscv.attributes sub-subsection header"}
    end
  end

  defp parse_riscv_attr_sub_subsections(_, _acc),
    do: {:error, "truncated .riscv.attributes sub-subsection"}

  defp parse_riscv_attr_scope_targets(bin, scope_label) do
    do_parse_riscv_attr_scope_targets(bin, scope_label, [])
  end

  defp do_parse_riscv_attr_scope_targets(<<>>, scope_label, _acc) do
    {:error, "unterminated target index list in .riscv.attributes #{scope_label}"}
  end

  defp do_parse_riscv_attr_scope_targets(bin, scope_label, acc) do
    case read_uleb128(bin) do
      {:ok, 0, rest} ->
        if acc != [] do
          {:ok, acc |> Enum.reverse() |> Enum.uniq(), rest}
        else
          {:error, "empty target index list in .riscv.attributes #{scope_label}"}
        end

      {:ok, idx, rest} ->
        do_parse_riscv_attr_scope_targets(rest, scope_label, [idx | acc])

      :error ->
        {:error, "malformed ULEB128 target index in .riscv.attributes #{scope_label}"}
    end
  end

  defp merge_riscv_scoped_num_tags(
         scoped_num_tags,
         sub_tag,
         scope_tag_name,
         scope_label,
         target_indices,
         sub_num_tags
       ) do
    Enum.reduce_while(target_indices, {:ok, scoped_num_tags}, fn idx, {:ok, acc_map} ->
      Enum.reduce_while(sub_num_tags, {:ok, acc_map}, fn {tag, val}, {:ok, m} ->
        key = {sub_tag, idx, tag}

        case Map.fetch(m, key) do
          {:ok, ^val} ->
            {:cont, {:ok, m}}

          {:ok, prev_val} ->
            {:halt,
             {:error,
              "conflicting #{riscv_attr_tag_name(tag)} attributes for #{scope_tag_name} index #{idx} in .riscv.attributes #{scope_label} (#{prev_val} vs #{val})"}}

          :error ->
            {:cont, {:ok, Map.put(m, key, val)}}
        end
      end)
      |> case do
        {:ok, next_m} -> {:cont, {:ok, next_m}}
        {:error, _} = err -> {:halt, err}
      end
    end)
  end

  defp parse_riscv_attr_tags(<<>>, found, seen_num_tags, _scope_label),
    do: {:ok, {found, seen_num_tags}}

  defp parse_riscv_attr_tags(bin, found, seen_num_tags, scope_label) do
    case read_uleb128(bin) do
      {:ok, 0, _rest} ->
        {:error, "invalid tag 0 in .riscv.attributes #{scope_label}"}

      {:ok, tag, _rest} when tag in [1, 2, 3] ->
        {:error, "invalid reserved scope tag #{tag} in .riscv.attributes #{scope_label}"}

      {:ok, 5, rest} ->
        case read_cstr(rest, 0) do
          {:ok, str} ->
            skip = byte_size(str) + 1
            next_rest = binary_part(rest, skip, byte_size(rest) - skip)

            case Hardware.parse_riscv64_elf_arch_string(str) do
              {:ok, _tokens} ->
                parse_riscv_attr_tags(next_rest, [str | found], seen_num_tags, scope_label)

              {:error, reason} ->
                {:error,
                 "empty or malformed Tag_RISCV_arch #{inspect(str)} in .riscv.attributes #{scope_label} (#{reason})"}
            end

          :error ->
            {:error, "unterminated string attribute in .riscv.attributes #{scope_label}"}
        end

      {:ok, tag, rest} when tag in [4, 6, 8, 10, 12, 14, 16] ->
        case read_uleb128(rest) do
          {:ok, val, next_rest} ->
            if not valid_riscv_numeric_attr_value?(tag, val) do
              {:error,
               "invalid #{riscv_attr_tag_name(tag)} value #{val} in .riscv.attributes #{scope_label}"}
            else
              case Map.fetch(seen_num_tags, tag) do
                {:ok, ^val} ->
                  parse_riscv_attr_tags(next_rest, found, seen_num_tags, scope_label)

                {:ok, prev_val} ->
                  {:error,
                   "conflicting #{riscv_attr_tag_name(tag)} attributes in .riscv.attributes #{scope_label} (#{prev_val} vs #{val})"}

                :error ->
                  parse_riscv_attr_tags(
                    next_rest,
                    found,
                    Map.put(seen_num_tags, tag, val),
                    scope_label
                  )
              end
            end

          :error ->
            {:error, "malformed ULEB128 attribute value in .riscv.attributes #{scope_label}"}
        end

      {:ok, tag, rest} when rem(tag, 128) >= 64 ->
        if band(tag, 1) == 1 do
          case read_cstr(rest, 0) do
            {:ok, str} ->
              skip = byte_size(str) + 1
              next_rest = binary_part(rest, skip, byte_size(rest) - skip)
              parse_riscv_attr_tags(next_rest, found, seen_num_tags, scope_label)

            :error ->
              {:error, "unterminated string attribute in .riscv.attributes #{scope_label}"}
          end
        else
          case read_uleb128(rest) do
            {:ok, _val, next_rest} ->
              parse_riscv_attr_tags(next_rest, found, seen_num_tags, scope_label)

            :error ->
              {:error, "malformed ULEB128 attribute value in .riscv.attributes #{scope_label}"}
          end
        end

      {:ok, tag, _rest} ->
        {:error, "unsupported mandatory attribute tag #{tag} in .riscv.attributes #{scope_label}"}

      :error ->
        {:error, "malformed ULEB128 attribute tag in .riscv.attributes #{scope_label}"}
    end
  end

  defp valid_riscv_numeric_attr_value?(4, val),
    do: val == 0 or (val >= 4 and band(val, val - 1) == 0)

  defp valid_riscv_numeric_attr_value?(6, val), do: val in [0, 1]
  defp valid_riscv_numeric_attr_value?(tag, val) when tag in [8, 10, 12], do: val >= 0
  defp valid_riscv_numeric_attr_value?(14, val), do: val in [0, 1, 2, 3]
  defp valid_riscv_numeric_attr_value?(16, val), do: val in [0, 1, 2, 3]

  defp riscv_attr_tag_name(4), do: "Tag_RISCV_stack_align"
  defp riscv_attr_tag_name(6), do: "Tag_RISCV_unaligned_access"
  defp riscv_attr_tag_name(8), do: "Tag_RISCV_priv_spec"
  defp riscv_attr_tag_name(10), do: "Tag_RISCV_priv_spec_minor"
  defp riscv_attr_tag_name(12), do: "Tag_RISCV_priv_spec_revision"
  defp riscv_attr_tag_name(14), do: "Tag_RISCV_atomic_abi"
  defp riscv_attr_tag_name(16), do: "Tag_RISCV_x3_reg_usage"

  defp read_uleb128(bin), do: do_read_uleb128(bin, 0, 0)

  defp do_read_uleb128(<<byte, rest::binary>>, shift, acc)
       when shift < 63 or (shift == 63 and byte <= 1) do
    val = bor(acc, bsl(band(byte, 0x7F), shift))

    if band(byte, 0x80) == 0 do
      {:ok, val, rest}
    else
      do_read_uleb128(rest, shift + 7, val)
    end
  end

  defp do_read_uleb128(_, _, _), do: :error

  defp parse_elf64_sections_fd(_fd, _fsize, %{e_shoff: 0}), do: {:error, :no_sections}
  defp parse_elf64_sections_fd(_fd, _fsize, %{e_shnum: 0}), do: {:error, :no_sections}

  defp parse_elf64_sections_fd(fd, fsize, %{e_shoff: shoff, e_shentsize: 64, e_shnum: shnum})
       when shnum <= 4096 do
    total = shnum * 64

    if shoff + total > fsize do
      {:error, :out_of_bounds}
    else
      with {:ok, sec_bin} <- pread_exact(fd, shoff, total) do
        secs =
          for i <- 0..(shnum - 1) do
            <<_sh_name::little-32, sh_type::little-32, sh_flags::little-64, sh_addr::little-64,
              sh_offset::little-64, sh_size::little-64, sh_link::little-32, sh_info::little-32,
              _sh_addralign::little-64, sh_entsize::little-64>> = binary_part(sec_bin, i * 64, 64)

            %{
              sh_type: sh_type,
              sh_flags: sh_flags,
              sh_addr: sh_addr,
              sh_offset: sh_offset,
              sh_size: sh_size,
              sh_link: sh_link,
              sh_info: sh_info,
              sh_entsize: sh_entsize
            }
          end

        if Enum.all?(secs, fn s -> s.sh_type == 8 or s.sh_offset + s.sh_size <= fsize end) do
          {:ok, secs}
        else
          {:error, :section_oob}
        end
      end
    end
  end

  defp parse_elf64_sections_fd(_, _, _), do: {:error, :invalid_sections}

  defp fetch_section(sections, idx) when idx >= 0 and idx < length(sections) do
    {:ok, Enum.at(sections, idx)}
  end

  defp fetch_section(_, _), do: :error

  defp read_cstr(bin, off) when off >= 0 and off < byte_size(bin) do
    rest_len = byte_size(bin) - off

    case :binary.match(bin, <<0>>, scope: {off, rest_len}) do
      {nul_pos, 1} -> {:ok, binary_part(bin, off, nul_pos - off)}
      :nomatch -> :error
    end
  end

  defp read_cstr(_, _), do: :error
end
