defmodule DarkFlameMaster.Toolchain.CrossLink do
  @moduledoc false

  import Bitwise

  alias DarkFlameMaster.{Coordinator, Toolchain}
  alias DarkFlameMaster.Toolchain.Elf

  @ns DarkFlameMaster.Toolchain

  @doc false
  def maybe_build_standalone_cpu_shared_lib(
        %{cross?: true} = job,
        work_src,
        work_lib,
        work_dir,
        env
      ) do
    triple = job.target_triple || "cross target"

    cond do
      job.device != :cpu ->
        {:cross_error,
         "cross-AOT target #{triple} only supports standalone CPU kernels (got device: #{inspect(job.device)})"}

      not standalone_cpu_candidate?(job.device, job.source) ->
        {:cross_error,
         "cross-AOT target #{triple} requires standalone zero-Modular-runtime CPU codegen; " <>
           "generated Mojo source references Modular runtime or linalg symbols"}

      Toolchain.target_triple_os(triple) != :linux ->
        {:cross_error,
         "cross-AOT standalone linking is currently supported only for Linux ELF targets (got #{triple})"}

      true ->
        work_obj = Path.join(work_dir, "kernel.o")

        obj_args =
          ["build", work_src, "--emit", "object"] ++ job.target_flags ++ ["-o", work_obj]

        case System.cmd(job.mojo, obj_args, env: env, stderr_to_stdout: true) do
          {_out, 0} ->
            if File.regular?(work_obj) do
              case link_cross_standalone_shared_lib(job, work_obj, work_lib, work_dir, env) do
                {:ok, used_lld_stubs?} ->
                  case Elf.verify_elf64_standalone_binary(work_lib,
                         expected_arch: job.target_arch,
                         expected_abi: job.target_abi,
                         expected_libc_env: Toolchain.expected_linux_libc_env(job.target_triple),
                         strict_undef_allowlist: used_lld_stubs?,
                         require_riscv_attributes: job.target_arch == :riscv64
                       ) do
                    :ok ->
                      {:ok, :standalone}

                    {:error, reason} ->
                      File.rm(work_lib)

                      {:cross_error,
                       "cross-AOT standalone verification failed for #{triple}: #{reason}"}
                  end

                {:error, reason} ->
                  File.rm(work_lib)
                  {:cross_error, reason}
              end
            else
              {:cross_error, "mojo build --emit object did not produce #{work_obj}"}
            end

          {obj_out, status} ->
            {:mojo_error, obj_out, status}
        end
    end
  end

  def maybe_build_standalone_cpu_shared_lib(job, work_src, work_lib, work_dir, env) do
    if standalone_cpu_candidate?(job.device, job.source) do
      case find_c_compiler() do
        nil ->
          :fallback

        cc ->
          work_obj = Path.join(work_dir, "kernel.o")

          obj_args =
            ["build", work_src, "--emit", "object"] ++ job.target_flags ++ ["-o", work_obj]

          case System.cmd(job.mojo, obj_args, env: env, stderr_to_stdout: true) do
            {_out, 0} ->
              if File.regular?(work_obj) do
                link_args = standalone_cc_link_args(work_obj, work_lib, job.lib_filename)

                cc_res =
                  try do
                    System.cmd(cc, link_args, env: env, stderr_to_stdout: true)
                  rescue
                    ErlangError -> :cc_error
                  end

                case cc_res do
                  {_cc_out, 0} ->
                    if Toolchain.valid_shared_lib_binary?(work_lib) and
                         Toolchain.standalone_shared_lib?(work_lib) do
                      {:ok, :standalone}
                    else
                      File.rm(work_lib)
                      :fallback
                    end

                  _ ->
                    File.rm(work_lib)
                    :fallback
                end
              else
                :fallback
              end

            {obj_out, status} ->
              {:mojo_error, obj_out, status}
          end
      end
    else
      :fallback
    end
  end

  defp link_cross_standalone_shared_lib(job, work_obj, work_lib, work_dir, env) do
    triple = job.target_triple || ""
    arch = job.target_arch

    linker_res =
      case Map.get(job, :cross_linker) do
        nil -> resolve_cross_linker(triple, arch, job.cross_cc, job.mojo)
        linker -> {:ok, linker}
      end

    case linker_res do
      {:ok, {:cc, cmd, base_args}} ->
        page_args =
          if arch in [:aarch64, :riscv64, :x86_64] do
            ["-Wl,-z,max-page-size=65536"]
          else
            []
          end

        abi_args_res =
          if arch == :riscv64 do
            abi_name = job.target_abi || "lp64d"

            if Map.has_key?(Elf.riscv64_float_abi_flags(), abi_name) do
              {:ok, ["-mabi=#{abi_name}"]}
            else
              {:error,
               "unsupported RISC-V ELF64 ABI #{inspect(abi_name)} (supported: lp64, lp64f, lp64d)"}
            end
          else
            {:ok, []}
          end

        with {:ok, abi_args} <- abi_args_res do
          link_args =
            base_args ++
              abi_args ++
              [
                "-shared",
                work_obj,
                "-o",
                work_lib,
                "-lm",
                "-Wl,--no-undefined",
                "-Wl,-z,noexecstack"
              ] ++ page_args

          run_cross_link_cmd(cmd, link_args, env, false)
        end

      {:ok, {:lld, lld_path, prefix_args, extra_args}} ->
        link_cross_with_lld(
          lld_path,
          prefix_args,
          extra_args,
          job,
          work_obj,
          work_lib,
          work_dir,
          env
        )

      {:error, reason} ->
        {:error, reason}
    end
  end

  defp run_cross_link_cmd(cmd, args, env, used_lld_stubs?) do
    try do
      case System.cmd(cmd, args, env: env, stderr_to_stdout: true) do
        {_out, 0} ->
          {:ok, used_lld_stubs?}

        {out, status} ->
          {:error, "cross-linker #{cmd} failed (status #{status}):\n#{String.trim(out)}"}
      end
    rescue
      e in ErlangError ->
        {:error, "failed to invoke cross-linker #{cmd}: #{inspect(e.original)}"}
    end
  end

  @doc false
  def validate_cross_cc_for_preflight!(triple, explicit_cross_cc)
      when is_binary(explicit_cross_cc) do
    case resolve_cross_linker(
           triple || "",
           Toolchain.target_triple_arch(triple),
           explicit_cross_cc,
           nil
         ) do
      {:ok, _} -> :ok
      {:error, reason} -> raise ArgumentError, reason
    end
  end

  @doc false
  def resolve_cross_linker(triple, arch, explicit_cross_cc, mojo \\ nil) do
    musl? = Toolchain.target_triple_env(triple) == :musl

    cond do
      is_binary(explicit_cross_cc) and String.trim(explicit_cross_cc) != "" ->
        with {:ok, cmd, extra} <- parse_cross_cc_command(explicit_cross_cc) do
          resolved =
            if String.contains?(cmd, "/") do
              if Toolchain.executable_file?(cmd), do: cmd, else: nil
            else
              System.find_executable(cmd)
            end

          if is_nil(resolved) do
            {:error,
             "configured cross-linker #{inspect(cmd)} (from :cross_cc / DFM_CROSS_CC) was not found or is not executable"}
          else
            classify_cross_linker_executable(resolved, extra)
          end
        end

      cc = find_target_cross_gcc(arch, musl?) ->
        {:ok, {:cc, cc, []}}

      zig = System.find_executable("zig") ->
        zig_target = zig_linux_target(arch, musl?)

        if zig_target,
          do: {:ok, {:cc, zig, ["cc", "-target", zig_target]}},
          else: find_lld_or_error(triple, mojo)

      true ->
        find_lld_or_error(triple, mojo)
    end
  end

  @doc false
  def parse_cross_cc_command(raw) when is_binary(raw) do
    cond do
      not String.valid?(raw) or Regex.match?(~r/[\x00-\x1f\x7f\x{80}-\x{9f}]/u, raw) ->
        {:error, "invalid :cross_cc / DFM_CROSS_CC command #{inspect(raw)}"}

      true ->
        trimmed = String.trim(raw)

        cond do
          trimmed == "" ->
            {:error, "empty :cross_cc / DFM_CROSS_CC configuration"}

          String.contains?(trimmed, "/") and Toolchain.executable_file?(trimmed) ->
            {:ok, trimmed, []}

          true ->
            try do
              case OptionParser.split(trimmed) do
                [cmd | extra] when cmd != "" -> {:ok, cmd, extra}
                _ -> {:error, "empty :cross_cc / DFM_CROSS_CC configuration"}
              end
            rescue
              e in RuntimeError ->
                {:error,
                 "invalid :cross_cc / DFM_CROSS_CC command #{inspect(trimmed)}: #{Exception.message(e)}"}
            end
        end
    end
  end

  defp classify_cross_linker_executable(resolved, extra) do
    base = resolved |> Path.basename() |> String.downcase()

    cond do
      Regex.match?(~r/\Alld(?:-\d+(?:\.\d+)*)?\z/, base) ->
        case extra do
          ["-flavor", "gnu" | rest] ->
            if has_flavor_token?(rest) do
              {:error,
               "invalid :cross_cc / DFM_CROSS_CC: duplicate or misplaced -flavor argument"}
            else
              {:ok, {:lld, resolved, ["-flavor", "gnu"], rest}}
            end

          ["-flavor", other | _] ->
            {:error,
             "unsupported lld -flavor #{inspect(other)} for Linux ELF64 cross-linking (expected \"gnu\")"}

          ["-flavor"] ->
            {:error, "invalid :cross_cc / DFM_CROSS_CC: missing value after -flavor"}

          _ ->
            if has_flavor_token?(extra) do
              {:error,
               "invalid :cross_cc / DFM_CROSS_CC: -flavor must appear only once as leading \"-flavor gnu\""}
            else
              {:ok, {:lld, resolved, ["-flavor", "gnu"], extra}}
            end
        end

      Regex.match?(~r/\A(?:.*-)?ld\.lld(?:-\d+(?:\.\d+)*)?\z/, base) ->
        if has_flavor_token?(extra) do
          {:error,
           "invalid :cross_cc / DFM_CROSS_CC: -flavor is only supported as leading \"-flavor gnu\" on bare lld"}
        else
          {:ok, {:lld, resolved, [], extra}}
        end

      base == "mold" or
          Regex.match?(~r/\A(?:.*-)?ld(?:\.(?:bfd|gold|mold))?(?:-\d+(?:\.\d+)*)?\z/, base) ->
        if has_flavor_token?(extra) do
          {:error,
           "invalid :cross_cc / DFM_CROSS_CC: -flavor is only supported as leading \"-flavor gnu\" on bare lld"}
        else
          {:ok, {:lld, resolved, [], extra}}
        end

      true ->
        if has_flavor_token?(extra) do
          {:error,
           "invalid :cross_cc / DFM_CROSS_CC: -flavor is only supported as leading \"-flavor gnu\" on bare lld"}
        else
          {:ok, {:cc, resolved, extra}}
        end
    end
  end

  defp has_flavor_token?(args) when is_list(args) do
    Enum.any?(args, fn arg ->
      is_binary(arg) and (arg == "-flavor" or String.starts_with?(arg, "-flavor="))
    end)
  end

  defp find_target_cross_gcc(:riscv64, true) do
    Enum.find_value(
      ["riscv64-linux-musl-gcc", "riscv64-unknown-linux-musl-gcc"],
      &System.find_executable/1
    )
  end

  defp find_target_cross_gcc(:riscv64, false) do
    Enum.find_value(
      ["riscv64-linux-gnu-gcc", "riscv64-unknown-linux-gnu-gcc"],
      &System.find_executable/1
    )
  end

  defp find_target_cross_gcc(:aarch64, true) do
    Enum.find_value(
      ["aarch64-linux-musl-gcc", "aarch64-unknown-linux-musl-gcc"],
      &System.find_executable/1
    )
  end

  defp find_target_cross_gcc(:aarch64, false) do
    Enum.find_value(
      ["aarch64-linux-gnu-gcc", "aarch64-unknown-linux-gnu-gcc"],
      &System.find_executable/1
    )
  end

  defp find_target_cross_gcc(:x86_64, true) do
    Enum.find_value(
      ["x86_64-linux-musl-gcc", "x86_64-unknown-linux-musl-gcc"],
      &System.find_executable/1
    )
  end

  defp find_target_cross_gcc(:x86_64, false) do
    Enum.find_value(
      ["x86_64-linux-gnu-gcc", "x86_64-unknown-linux-gnu-gcc"],
      &System.find_executable/1
    )
  end

  defp find_target_cross_gcc(_, _), do: nil

  defp zig_linux_target(:riscv64, true), do: "riscv64-linux-musl"
  defp zig_linux_target(:riscv64, false), do: "riscv64-linux-gnu.2.27"
  defp zig_linux_target(:aarch64, true), do: "aarch64-linux-musl"
  defp zig_linux_target(:aarch64, false), do: "aarch64-linux-gnu.2.17"
  defp zig_linux_target(:x86_64, true), do: "x86_64-linux-musl"
  defp zig_linux_target(:x86_64, false), do: "x86_64-linux-gnu.2.17"
  defp zig_linux_target(_, _), do: nil

  defp find_lld_or_error(triple, mojo) do
    cond do
      lld = find_ld_lld() ->
        {:ok, {:lld, lld, [], []}}

      bundled = find_mojo_bundled_lld(mojo) ->
        {:ok, {:lld, bundled, ["-flavor", "gnu"], []}}

      generic = System.find_executable("lld") ->
        {:ok, {:lld, generic, ["-flavor", "gnu"], []}}

      true ->
        {:error,
         "no cross-linker found for #{triple}; install `ld.lld` (e.g. `brew install lld` or `apt install lld`), " <>
           "`zig`, or a target cross-GCC (e.g. `riscv64-linux-gnu-gcc`), or set `DFM_CROSS_CC` / `:cross_cc`"}
    end
  end

  @doc false
  def find_mojo_bundled_lld(mojo) when is_binary(mojo) do
    real_mojo = Toolchain.resolve_symlink(mojo)
    venv_root = real_mojo |> Path.dirname() |> Path.dirname()

    candidates =
      [
        Path.join(Path.dirname(mojo), "lld"),
        Path.join(Path.dirname(real_mojo), "lld")
      ] ++
        Path.wildcard(
          Path.join(venv_root, "{lib,lib64}/python*/{site,dist}-packages/modular/bin/lld")
        )

    Enum.find(candidates, &Toolchain.executable_file?/1)
  end

  def find_mojo_bundled_lld(_), do: nil

  defp find_ld_lld do
    path_env = System.get_env("PATH") || ""

    Coordinator.fetch_or_store({@ns, :ld_lld, path_env}, fn ->
      candidates =
        [
          System.find_executable("ld.lld"),
          "/opt/homebrew/bin/ld.lld",
          "/opt/homebrew/opt/lld/bin/ld.lld",
          "/opt/homebrew/opt/llvm/bin/ld.lld",
          "/usr/local/bin/ld.lld",
          "/usr/local/opt/lld/bin/ld.lld",
          "/usr/bin/ld.lld"
        ]
        |> Enum.reject(&is_nil/1)

      {:store, Enum.find(candidates, &Toolchain.executable_file?/1)}
    end)
  end

  defp link_cross_with_lld(
         lld_path,
         prefix_args,
         extra_args,
         job,
         work_obj,
         work_lib,
         work_dir,
         env
       ) do
    arch = job.target_arch
    musl? = Toolchain.target_triple_env(job.target_triple) == :musl

    with {:ok, emul, e_machine, e_flags} <- lld_elf_arch_spec(arch, job.target_abi),
         {:ok, stub_paths} <-
           build_lld_soname_stubs(
             lld_path,
             prefix_args,
             emul,
             e_machine,
             e_flags,
             arch,
             musl?,
             work_dir,
             env
           ),
         {:ok, extra_lib_args} <-
           maybe_build_rv64_builtins_args(job, lld_path, work_obj, work_dir, env) do
      link_args =
        prefix_args ++
          extra_args ++
          [
            "-shared",
            "-m",
            emul,
            "-z",
            "noexecstack",
            "-z",
            "max-page-size=65536",
            "--eh-frame-hdr",
            "--hash-style=gnu",
            work_obj
          ] ++
          extra_lib_args ++
          ["--no-as-needed"] ++
          stub_paths ++
          ["-o", work_lib]

      run_cross_link_cmd(lld_path, link_args, env, true)
    end
  end

  defp lld_elf_arch_spec(:riscv64, abi) do
    abi_name = abi || "lp64d"

    case Map.fetch(Elf.riscv64_float_abi_flags(), abi_name) do
      {:ok, flags} ->
        {:ok, "elf64lriscv", 243, flags}

      :error ->
        {:error,
         "unsupported RISC-V ELF64 ABI #{inspect(abi_name)} (supported: lp64, lp64f, lp64d)"}
    end
  end

  defp lld_elf_arch_spec(:aarch64, _abi), do: {:ok, "aarch64linux", 183, 0}
  defp lld_elf_arch_spec(:x86_64, _abi), do: {:ok, "elf_x86_64", 62, 0}

  defp lld_elf_arch_spec(other, _abi),
    do: {:error, "unsupported ELF64 cross-link architecture: #{inspect(other)}"}

  defp build_lld_soname_stubs(
         lld_path,
         prefix_args,
         emul,
         e_machine,
         e_flags,
         arch,
         musl?,
         work_dir,
         env
       ) do
    empty_obj = Path.join(work_dir, "_dfm_empty_stub.o")
    File.write!(empty_obj, minimal_elf64_relocatable_bytes(e_machine, e_flags))

    sonames =
      cond do
        musl? and arch == :riscv64 -> ["libc.musl-riscv64.so.1"]
        musl? and arch == :aarch64 -> ["libc.musl-aarch64.so.1"]
        musl? and arch == :x86_64 -> ["libc.musl-x86_64.so.1"]
        true -> ["libc.so.6", "libm.so.6"]
      end

    Enum.reduce_while(sonames, {:ok, []}, fn soname, {:ok, acc} ->
      stub_path = Path.join(work_dir, "_stub_#{soname}")

      stub_args =
        prefix_args ++
          ["-shared", "-m", emul, "--soname=#{soname}", empty_obj, "-o", stub_path]

      cmd_res =
        try do
          System.cmd(lld_path, stub_args, env: env, stderr_to_stdout: true)
        rescue
          e in ErlangError -> {:erlang_error, e.original}
        end

      case cmd_res do
        {_out, 0} ->
          {:cont, {:ok, acc ++ [stub_path]}}

        {:erlang_error, reason} ->
          {:halt,
           {:error,
            "failed to invoke cross-linker #{lld_path} for SONAME stub #{soname}: #{inspect(reason)}"}}

        {out, status} ->
          {:halt,
           {:error, "failed to create ELF64 SONAME stub #{soname} (status #{status}): #{out}"}}
      end
    end)
  end

  defp minimal_elf64_relocatable_bytes(e_machine, e_flags) do
    shstrtab = <<0, ".shstrtab", 0>>
    ehdr_sz = 64
    shoff = band(ehdr_sz + byte_size(shstrtab) + 7, bnot(7))
    pad = :binary.copy(<<0>>, shoff - (ehdr_sz + byte_size(shstrtab)))

    e_ident = <<0x7F, ?E, ?L, ?F, 2, 1, 1, 0, 0::64>>

    ehdr =
      <<e_ident::binary-size(16), 1::little-16, e_machine::little-16, 1::little-32, 0::little-64,
        0::little-64, shoff::little-64, e_flags::little-32, 64::little-16, 0::little-16,
        0::little-16, 64::little-16, 2::little-16, 1::little-16>>

    sh0 = :binary.copy(<<0>>, 64)

    sh1 =
      <<1::little-32, 3::little-32, 0::little-64, 0::little-64, ehdr_sz::little-64,
        byte_size(shstrtab)::little-64, 0::little-32, 0::little-32, 1::little-64, 0::little-64>>

    ehdr <> shstrtab <> pad <> sh0 <> sh1
  end

  # When linking riscv64 objects directly with a raw ELF linker (without static
  # libgcc.a), LLVM emits soft-half conversion libcalls (__extendhfsf2,
  # __truncsfhf2, __truncsfbf2, __truncdfhf2, __truncdfbf2, __extendhfdf2) on
  # cores lacking Zfh/Zfbfmin (such as SiFive U74 or generic-rv64) that are not
  # exported by Linux libc.so.6 / libm.so.6 / libgcc_s.so.1. Inspect work_obj's
  # ELF64 symbol table lazily and only compile/link the hidden IEEE-754 RNE
  # builtins when the object actually references one of those 6 symbols.
  defp maybe_build_rv64_builtins_args(
         %{target_arch: :riscv64, target_abi: abi} = job,
         lld_path,
         work_obj,
         work_dir,
         env
       )
       when abi in [nil, "lp64", "lp64f", "lp64d"] do
    with {:ok, needed?} <- Elf.elf64_rel_needs_rv64_half_builtins?(work_obj) do
      if not needed? do
        {:ok, []}
      else
        with {:ok, builtins_obj} <-
               ensure_rv64_half_builtins_obj(
                 job.mojo,
                 Map.get(job, :mojo_version, ""),
                 job.target_triple,
                 abi || "lp64d",
                 Map.get(job, :cache_opts, []),
                 env
               ) do
          ver_script = Path.join(work_dir, "_dfm_rv64_builtins.map")

          File.write!(
            ver_script,
            """
            {
              local:
                __extendhfsf2;
                __extendhfdf2;
                __truncsfhf2;
                __truncsfbf2;
                __truncdfhf2;
                __truncdfbf2;
            };
            """
          )

          base = lld_path |> Path.basename() |> String.downcase()

          if String.contains?(base, "lld") or String.contains?(base, "mold") or
               String.contains?(base, "gold") do
            {:ok, ["--start-lib", builtins_obj, "--end-lib", "--version-script", ver_script]}
          else
            {:ok, [builtins_obj, "--version-script", ver_script]}
          end
        end
      end
    end
  end

  defp maybe_build_rv64_builtins_args(_job, _lld_path, _work_obj, _work_dir, _env), do: {:ok, []}

  defp ensure_rv64_half_builtins_dir!(cache_opts) do
    {root_dir, root_kind} = Toolchain.resolve_cache_root(cache_opts)
    target_dir = Path.join([root_dir, "v#{Toolchain.cache_schema()}", "rv64_builtins"])

    try do
      if root_kind == :default_private do
        Toolchain.ensure_private_tree!(root_dir, target_dir)
      else
        Toolchain.ensure_writable_dir!(target_dir, root_kind)
      end

      target_dir
    rescue
      e in File.Error ->
        if e.reason in [:eacces, :erofs, :eperm] do
          fallback = Path.join(Toolchain.node_private_cache_dir(), "rv64_builtins")
          File.mkdir_p!(fallback)
          fallback
        else
          reraise e, __STACKTRACE__
        end
    end
  end

  defp rv64_builtins_target_features("lp64"), do: "+m,+a,+c"
  defp rv64_builtins_target_features("lp64f"), do: "+m,+a,+f,+c"
  defp rv64_builtins_target_features("lp64d"), do: "+m,+a,+f,+d,+c"

  defp ensure_rv64_half_builtins_obj(
         mojo,
         mojo_version,
         target_triple,
         target_abi,
         cache_opts,
         env
       ) do
    src = rv64_half_builtins_mojo_source()
    expected_flag = Map.fetch!(Elf.riscv64_float_abi_flags(), target_abi)
    builtin_features = rv64_builtins_target_features(target_abi)

    key =
      :crypto.hash(
        :sha256,
        :erlang.term_to_binary(
          {Toolchain.cache_schema(), mojo_version, target_triple, target_abi, builtin_features,
           src}
        )
      )
      |> Base.encode16(case: :lower)
      |> binary_part(0, 16)

    cache_dir = ensure_rv64_half_builtins_dir!(cache_opts)
    obj_path = Path.join(cache_dir, "rv64_half_builtins_#{key}.o")

    if File.regular?(obj_path) and Elf.valid_rv64_builtins_obj?(obj_path, expected_flag) do
      {:ok, obj_path}
    else
      Coordinator.single_flight({:rv64_half_builtins, obj_path}, fn ->
        if File.regular?(obj_path) and Elf.valid_rv64_builtins_obj?(obj_path, expected_flag) do
          {:ok, obj_path}
        else
          tmp_dir = Path.join(cache_dir, ".tmp_#{Toolchain.random_hex(8)}")
          File.mkdir_p!(tmp_dir)
          tmp_src = Path.join(tmp_dir, "builtins.mojo")
          tmp_obj = Path.join(tmp_dir, "builtins.o")

          try do
            File.write!(tmp_src, src)

            args = [
              "build",
              tmp_src,
              "--emit",
              "object",
              "--target-triple",
              target_triple,
              "--target-cpu",
              "generic-rv64",
              "--target-features",
              builtin_features,
              "--target-abi",
              target_abi,
              "-o",
              tmp_obj
            ]

            case System.cmd(mojo, args, env: env, stderr_to_stdout: true) do
              {_out, 0} ->
                if File.regular?(tmp_obj) and Elf.valid_rv64_builtins_obj?(tmp_obj, expected_flag) do
                  Toolchain.sync_and_chmod_readonly_file!(tmp_obj, 0o444)

                  if File.regular?(obj_path) do
                    # Replace corrupt cached object atomically.
                    File.rename!(tmp_obj, obj_path)
                    {:ok, obj_path}
                  else
                    case Toolchain.publish_immutable!(tmp_obj, obj_path) do
                      :published ->
                        {:ok, obj_path}

                      :existing ->
                        if Elf.valid_rv64_builtins_obj?(obj_path, expected_flag) do
                          {:ok, obj_path}
                        else
                          {:error,
                           "concurrently cached riscv64 half-float builtins object is invalid"}
                        end
                    end
                  end
                else
                  {:error, "failed to produce valid riscv64 half-float builtins object"}
                end

              {out, status} ->
                {:error,
                 "failed to compile riscv64 half-float builtins (status #{status}):\n#{out}"}
            end
          after
            File.rm_rf(tmp_dir)
          end
        end
      end)
    end
  end

  @doc false
  def rv64_half_builtins_mojo_source do
    """
    from std.memory import bitcast

    @export("__extendhfsf2")
    def __extendhfsf2(x: Float32) abi("C") -> Float32:
        var h = bitcast[DType.uint32](x) & UInt32(0xFFFF)
        var sign = (h & UInt32(0x8000)) << UInt32(16)
        var exp = (h >> UInt32(10)) & UInt32(0x1F)
        var frac = h & UInt32(0x3FF)
        var bits: UInt32
        if exp == UInt32(0):
            if frac == UInt32(0):
                bits = sign
            else:
                var e = UInt32(113)
                while (frac & UInt32(0x400)) == UInt32(0):
                    frac <<= UInt32(1)
                    e -= UInt32(1)
                frac &= UInt32(0x3FF)
                bits = sign | (e << UInt32(23)) | (frac << UInt32(13))
        elif exp == UInt32(31):
            if frac == UInt32(0):
                bits = sign | UInt32(0x7F800000)
            else:
                bits = sign | UInt32(0x7FC00000) | (frac << UInt32(13))
        else:
            bits = sign | ((exp + UInt32(112)) << UInt32(23)) | (frac << UInt32(13))
        return bitcast[DType.float32](bits)

    @export("__extendhfdf2")
    def __extendhfdf2(x: Float32) abi("C") -> Float64:
        var h = UInt64(bitcast[DType.uint32](x) & UInt32(0xFFFF))
        var sign = (h & UInt64(0x8000)) << UInt64(48)
        var exp = (h >> UInt64(10)) & UInt64(0x1F)
        var frac = h & UInt64(0x3FF)
        var bits: UInt64
        if exp == UInt64(0):
            if frac == UInt64(0):
                bits = sign
            else:
                var e = UInt64(1009)
                while (frac & UInt64(0x400)) == UInt64(0):
                    frac <<= UInt64(1)
                    e -= UInt64(1)
                frac &= UInt64(0x3FF)
                bits = sign | (e << UInt64(52)) | (frac << UInt64(42))
        elif exp == UInt64(31):
            if frac == UInt64(0):
                bits = sign | UInt64(0x7FF0000000000000)
            else:
                bits = sign | UInt64(0x7FF8000000000000) | (frac << UInt64(42))
        else:
            bits = sign | ((exp + UInt64(1008)) << UInt64(52)) | (frac << UInt64(42))
        return bitcast[DType.float64](bits)

    @export("__truncsfhf2")
    def __truncsfhf2(x: Float32) abi("C") -> Float32:
        var f = bitcast[DType.uint32](x)
        var sign = (f >> UInt32(16)) & UInt32(0x8000)
        var exp = Int((f >> UInt32(23)) & UInt32(0xFF))
        var frac = f & UInt32(0x7FFFFF)
        var h: UInt32
        if exp == 255:
            if frac == UInt32(0):
                h = sign | UInt32(0x7C00)
            else:
                h = sign | UInt32(0x7E00) | ((frac >> UInt32(13)) & UInt32(0x3FF))
        else:
            var new_exp = exp - 112
            if new_exp >= 31:
                h = sign | UInt32(0x7C00)
            elif new_exp <= 0:
                if new_exp < -10:
                    h = sign
                else:
                    var mant = frac | UInt32(0x800000)
                    var shift = UInt32(14 - new_exp)
                    var half_bit = UInt32(1) << (shift - UInt32(1))
                    var mask = (UInt32(1) << shift) - UInt32(1)
                    var rem = mant & mask
                    var res = mant >> shift
                    if rem > half_bit or (rem == half_bit and (res & UInt32(1)) != UInt32(0)):
                        res += UInt32(1)
                    h = sign | res
            else:
                var rem = frac & UInt32(0x1FFF)
                var res = (UInt32(new_exp) << UInt32(10)) | (frac >> UInt32(13))
                if rem > UInt32(0x1000) or (rem == UInt32(0x1000) and (res & UInt32(1)) != UInt32(0)):
                    res += UInt32(1)
                h = sign | res
        return bitcast[DType.float32](UInt32(0xFFFF0000) | (h & UInt32(0xFFFF)))

    @export("__truncsfbf2")
    def __truncsfbf2(x: Float32) abi("C") -> Float32:
        var f = bitcast[DType.uint32](x)
        var abs_f = f & UInt32(0x7FFFFFFF)
        var b: UInt32
        if abs_f > UInt32(0x7F800000):
            b = (f >> UInt32(16)) | UInt32(0x0040)
        else:
            var lsb = (f >> UInt32(16)) & UInt32(1)
            b = (f + UInt32(0x7FFF) + lsb) >> UInt32(16)
        return bitcast[DType.float32](UInt32(0xFFFF0000) | (b & UInt32(0xFFFF)))

    @export("__truncdfhf2")
    def __truncdfhf2(x: Float64) abi("C") -> Float32:
        var d = bitcast[DType.uint64](x)
        var sign = UInt32((d >> UInt64(48)) & UInt64(0x8000))
        var exp = Int((d >> UInt64(52)) & UInt64(0x7FF))
        var frac = d & UInt64(0x000FFFFFFFFFFFFF)
        var h: UInt32
        if exp == 2047:
            if frac == UInt64(0):
                h = sign | UInt32(0x7C00)
            else:
                h = sign | UInt32(0x7E00) | UInt32((frac >> UInt64(42)) & UInt64(0x3FF))
        else:
            var new_exp = exp - 1008
            if new_exp >= 31:
                h = sign | UInt32(0x7C00)
            elif new_exp <= 0:
                if new_exp < -10:
                    h = sign
                else:
                    var mant = frac | UInt64(0x0010000000000000)
                    var shift = UInt64(43 - new_exp)
                    var half_bit = UInt64(1) << (shift - UInt64(1))
                    var mask = (UInt64(1) << shift) - UInt64(1)
                    var rem = mant & mask
                    var res = UInt32(mant >> shift)
                    if rem > half_bit or (rem == half_bit and (res & UInt32(1)) != UInt32(0)):
                        res += UInt32(1)
                    h = sign | res
            else:
                var rem = frac & UInt64(0x000003FFFFFFFFFF)
                var half_bit = UInt64(0x0000020000000000)
                var res = (UInt32(new_exp) << UInt32(10)) | UInt32(frac >> UInt64(42))
                if rem > half_bit or (rem == half_bit and (res & UInt32(1)) != UInt32(0)):
                    res += UInt32(1)
                h = sign | res
        return bitcast[DType.float32](UInt32(0xFFFF0000) | (h & UInt32(0xFFFF)))

    @export("__truncdfbf2")
    def __truncdfbf2(x: Float64) abi("C") -> Float32:
        var d = bitcast[DType.uint64](x)
        var sign = UInt32((d >> UInt64(48)) & UInt64(0x8000))
        var exp = Int((d >> UInt64(52)) & UInt64(0x7FF))
        var frac = d & UInt64(0x000FFFFFFFFFFFFF)
        var b: UInt32
        if exp == 2047:
            if frac == UInt64(0):
                b = sign | UInt32(0x7F80)
            else:
                b = sign | UInt32(0x7FC0) | UInt32((frac >> UInt64(45)) & UInt64(0x7F))
        else:
            var new_exp = exp - 896
            if new_exp >= 255:
                b = sign | UInt32(0x7F80)
            elif new_exp <= 0:
                if new_exp < -7:
                    b = sign
                else:
                    var mant = frac | UInt64(0x0010000000000000)
                    var shift = UInt64(46 - new_exp)
                    var half_bit = UInt64(1) << (shift - UInt64(1))
                    var mask = (UInt64(1) << shift) - UInt64(1)
                    var rem = mant & mask
                    var res = UInt32(mant >> shift)
                    if rem > half_bit or (rem == half_bit and (res & UInt32(1)) != UInt32(0)):
                        res += UInt32(1)
                    b = sign | res
            else:
                var rem = frac & UInt64(0x00001FFFFFFFFFFF)
                var half_bit = UInt64(0x0000100000000000)
                var res = (UInt32(new_exp) << UInt32(7)) | UInt32(frac >> UInt64(45))
                if rem > half_bit or (rem == half_bit and (res & UInt32(1)) != UInt32(0)):
                    res += UInt32(1)
                b = sign | res
        return bitcast[DType.float32](UInt32(0xFFFF0000) | (b & UInt32(0xFFFF)))
    """
  end

  defp standalone_cpu_candidate?(:cpu, source) when is_binary(source) do
    not String.contains?(source, "DeviceContext") and
      not String.contains?(source, "from linalg.") and
      not String.contains?(source, "from max.gpu.")
  end

  defp standalone_cpu_candidate?(_device, _source), do: false

  defp find_c_compiler do
    Coordinator.fetch_or_store({@ns, :c_compiler, System.get_env("PATH") || ""}, fn ->
      cc =
        Enum.find_value(["cc", "clang", "gcc"], fn name ->
          System.find_executable(name)
        end)

      {:store, cc}
    end)
  end

  defp standalone_cc_link_args(work_obj, work_lib, lib_filename) do
    case :os.type() do
      {:unix, :darwin} ->
        [
          "-shared",
          work_obj,
          "-o",
          work_lib,
          "-Wl,-undefined,error",
          "-Wl,-install_name,@loader_path/#{lib_filename}"
        ]

      {:unix, :linux} ->
        base = [
          "-shared",
          work_obj,
          "-o",
          work_lib,
          "-lm",
          "-Wl,--no-undefined",
          "-Wl,-z,noexecstack"
        ]

        if Toolchain.host_arch_atom() in [:aarch64, :riscv64, :x86_64] do
          base ++ ["-Wl,-z,max-page-size=65536"]
        else
          base
        end

      _ ->
        ["-shared", work_obj, "-o", work_lib, "-Wl,--no-undefined"]
    end
  end
end
