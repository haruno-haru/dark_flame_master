defmodule DarkFlameMaster.Metal4AbiParityTest do
  use ExUnit.Case, async: true

  alias DarkFlameMaster.{Dynamic, Metal4Plan}
  require DarkFlameMaster.Metal4Plan.ABI, as: ABI

  @root Path.expand("..", __DIR__)
  @bridge_h Path.join(@root, "c_src/dfm_metal4_bridge.h")
  @bridge_validate Path.join(@root, "c_src/metal4_validate/kernel_names.inc")
  @metal_dir Path.join(@root, "c_src/metal4")
  @metal_common Path.join(@root, "c_src/metal4/dfm_m4_common.h")
  @makefile Path.join(@root, "Makefile")
  @plan_abi_ex Path.join(@root, "lib/dark_flame_master/metal4_plan/abi.ex")

  describe "host-independent Metal 4 C header, ObjC bridge, shader, and Elixir ABI parity" do
    test "DfmM4KernelId enum, Metal4Plan @k_* attributes, and kKernelNames match verbatim across all opcodes" do
      h_src = File.read!(@bridge_h)
      m_src = File.read!(@bridge_validate)
      ex_attrs = extract_elixir_int_attributes(@plan_abi_ex)

      {c_kernels, c_count} = parse_c_kernel_enum(h_src)
      ex_count = Map.fetch!(ex_attrs, :kernel_count)
      assert c_count > 0
      assert c_count == ex_count
      assert c_count == ABI.kernel_count()
      assert length(c_kernels) == c_count

      c_ids = Enum.map(c_kernels, &elem(&1, 1))
      assert c_ids == Enum.to_list(0..(c_count - 1))

      ex_kernels =
        ex_attrs
        |> Enum.filter(fn {name, _val} -> String.starts_with?(Atom.to_string(name), "k_") end)
        |> Enum.sort_by(&elem(&1, 1))

      assert length(ex_kernels) == ex_count
      assert Enum.map(ex_kernels, &elem(&1, 1)) == Enum.to_list(0..(ex_count - 1))

      for {{c_name, c_id}, {ex_attr, ex_id}} <- Enum.zip(c_kernels, ex_kernels) do
        expected_attr =
          c_name
          |> String.replace_prefix("DFM_M4_K_", "k_")
          |> String.downcase()
          |> String.to_atom()

        assert ex_attr == expected_attr,
               "Kernel name mismatch at ID #{c_id}: C enum #{c_name} expected Elixir @#{expected_attr}, got @#{ex_attr}"

        assert ex_id == c_id,
               "Kernel ID mismatch for #{c_name}: C=#{c_id}, Elixir=#{ex_id}"
      end

      m_names = parse_objc_kernel_names(m_src)
      assert length(m_names) == c_count
      assert length(Enum.uniq(m_names)) == c_count

      for {{c_name, c_id}, m_name} <- Enum.zip(c_kernels, m_names) do
        expected_msl =
          c_name
          |> String.replace_prefix("DFM_M4_K_", "dfm_m4_")
          |> String.downcase()

        assert m_name == expected_msl,
               "kKernelNames[#{c_id}] mismatch: C enum #{c_name} expected #{expected_msl}, got #{m_name}"
      end
    end

    test "wire format #define constants in dfm_metal4_bridge.h match Metal4Plan module attributes" do
      h_src = File.read!(@bridge_h)
      c_defs = parse_c_uint_defines(h_src)
      {_c_kernels, c_count} = parse_c_kernel_enum(h_src)
      ex_attrs = extract_elixir_int_attributes(@plan_abi_ex)

      mapping = [
        {"DFM_M4_BRIDGE_ABI", :bridge_abi},
        {"DFM_M4_BASE_KERNEL_COUNT", :base_kernel_count},
        {"DFM_M4_M41_KERNEL_BASE", :m41_kernel_base},
        {"DFM_M4_M41_KERNEL_END", :m41_kernel_end},
        {"DFM_M4_PLAN_MAGIC", :plan_magic},
        {"DFM_M4_PLAN_ABI", :plan_abi},
        {"DFM_M4_PLAN_FLAG_FLUSH", :plan_flag_flush},
        {"DFM_M4_PLAN_FLAG_CONCURRENT", :plan_flag_concurrent},
        {"DFM_M4_MAX_ARGS", :max_args},
        {"DFM_M4_MAX_PARAMS", :max_params},
        {"DFM_M4_MAX_CMDS", :max_cmds},
        {"DFM_M4_SPACE_NULL", :space_null},
        {"DFM_M4_SPACE_IN", :space_in},
        {"DFM_M4_SPACE_OUT", :space_out},
        {"DFM_M4_SPACE_SCRATCH", :space_scratch},
        {"DFM_M4_ARG_READ", :arg_read},
        {"DFM_M4_ARG_WRITE", :arg_write},
        {"DFM_M4_CMD_FLAG_SKIP_IF_SAME_BUF", :flag_skip_if_same_buf},
        {"DFM_M4_CMD_FLAG_NULL_ALIAS_A_ON_INPL", :flag_null_alias_a_on_inpl},
        {"DFM_M4_JIT_BASE", :jit_base}
      ]

      for {c_macro, ex_attr} <- mapping do
        c_val = Map.fetch!(c_defs, c_macro)
        ex_val = Map.fetch!(ex_attrs, ex_attr)

        assert ex_val == c_val,
               "Wire constant drift: #{c_macro}=#{c_val}, Metal4Plan @#{ex_attr}=#{ex_val}"
      end

      assert Map.fetch!(ex_attrs, :arg_rw) ==
               Bitwise.bor(
                 Map.fetch!(c_defs, "DFM_M4_ARG_READ"),
                 Map.fetch!(c_defs, "DFM_M4_ARG_WRITE")
               )

      c_base = Map.fetch!(c_defs, "DFM_M4_BASE_KERNEL_COUNT")
      c_m41_base = Map.fetch!(c_defs, "DFM_M4_M41_KERNEL_BASE")
      c_m41_end = Map.fetch!(c_defs, "DFM_M4_M41_KERNEL_END")

      assert Map.fetch!(c_defs, "DFM_M4_BRIDGE_ABI") == ABI.bridge_abi()
      assert c_base == ABI.base_kernel_count()
      assert c_m41_base == ABI.m41_kernel_base()
      assert c_m41_end == ABI.m41_kernel_end()
      assert c_m41_base < c_m41_end
      assert c_base + (c_m41_end - c_m41_base) == c_count
      assert Map.fetch!(c_defs, "DFM_M4_PLAN_ABI") == 2
      assert Map.fetch!(c_defs, "DFM_M4_JIT_BASE") == 0x8000
      assert Map.fetch!(c_defs, "DFM_M4_JIT_DESC_ABI") == 1
      assert Map.fetch!(c_defs, "DFM_M4_JIT_MAX_DYN") == 4
      assert Map.fetch!(c_defs, "DFM_M4_JIT_F_GRID_STRIDE") == 1
      assert Map.fetch!(c_defs, "DFM_M4_JIT_F_IDX32") == 2
    end

    test "C header wire structs and 54 bridge/shader POD parameter structs match _Static_assert layouts" do
      h_src = File.read!(@bridge_h)
      m_src = File.read!(@bridge_validate)
      metal_src = File.read!(@metal_common)
      c_defs = parse_c_uint_defines(h_src)

      h_asserts = parse_static_assert_sizes(h_src)

      assert h_asserts == %{
               "DfmM4PlanHdr" => 24,
               "DfmM4Arg" => 24,
               "DfmM4Cmd" => 504,
               "DfmM4JitArgDesc" => 24,
               "DfmM4JitKernelDesc" => 360,
               "DfmM4Counters" => 152
             }

      h_structs = parse_typedef_structs(h_src)

      assert Map.fetch!(h_structs, "DfmM4PlanHdr") == [
               {"uint32_t", "magic", 1},
               {"uint32_t", "plan_abi", 1},
               {"uint32_t", "ncmd", 1},
               {"uint32_t", "flags", 1},
               {"uint64_t", "scratch_bytes", 1}
             ]

      assert Map.fetch!(h_structs, "DfmM4Arg") == [
               {"uint8_t", "space", 1},
               {"uint8_t", "flags", 1},
               {"uint16_t", "slot", 1},
               {"uint32_t", "reserved", 1},
               {"uint64_t", "offset", 1},
               {"uint64_t", "length", 1}
             ]

      assert Map.fetch!(h_structs, "DfmM4Cmd") == [
               {"uint16_t", "kernel_id", 1},
               {"uint16_t", "kernel_inplace", 1},
               {"uint8_t", "nargs", 1},
               {"uint8_t", "params_len", 1},
               {"uint8_t", "alias_a", 1},
               {"uint8_t", "alias_b", 1},
               {"uint32_t", "cmd_flags", 1},
               {"uint32_t", "reserved", 1},
               {"uint32_t", "grid", "3"},
               {"uint32_t", "tg", "3"},
               {"DfmM4Arg", "args", "DFM_M4_MAX_ARGS"},
               {"uint8_t", "params", "DFM_M4_MAX_PARAMS"}
             ]

      known_sizes = %{}

      {hdr_size, _} =
        compute_c_struct_layout(Map.fetch!(h_structs, "DfmM4PlanHdr"), c_defs, known_sizes)

      assert hdr_size == 24

      {arg_size, arg_align} =
        compute_c_struct_layout(Map.fetch!(h_structs, "DfmM4Arg"), c_defs, known_sizes)

      assert arg_size == 24
      assert arg_align == 8

      known_sizes = Map.put(known_sizes, "DfmM4Arg", {arg_size, arg_align})

      {cmd_size, _} =
        compute_c_struct_layout(Map.fetch!(h_structs, "DfmM4Cmd"), c_defs, known_sizes)

      assert cmd_size == 504

      {jit_arg_size, jit_arg_align} =
        compute_c_struct_layout(Map.fetch!(h_structs, "DfmM4JitArgDesc"), c_defs, known_sizes)

      assert jit_arg_size == 24
      assert jit_arg_align == 8

      known_sizes = Map.put(known_sizes, "DfmM4JitArgDesc", {jit_arg_size, jit_arg_align})

      {jit_desc_size, jit_desc_align} =
        compute_c_struct_layout(Map.fetch!(h_structs, "DfmM4JitKernelDesc"), c_defs, known_sizes)

      assert jit_desc_size == 360
      assert jit_desc_align == 8

      {cnt_size, _} =
        compute_c_struct_layout(Map.fetch!(h_structs, "DfmM4Counters"), c_defs, known_sizes)

      assert cnt_size == 152

      m_asserts = parse_static_assert_sizes(m_src)
      assert map_size(m_asserts) == 54

      m_structs = parse_typedef_structs(m_src)

      m_param_struct_names =
        m_structs
        |> Map.keys()
        |> Enum.filter(&String.ends_with?(&1, "Params"))
        |> Enum.sort()

      assert m_param_struct_names == Enum.sort(Map.keys(m_asserts))

      metal_structs = parse_metal_structs(metal_src)
      assert map_size(metal_structs) == 54
      max_params = Map.fetch!(c_defs, "DFM_M4_MAX_PARAMS")

      for {m_name, expected_size} <- Enum.sort(m_asserts) do
        assert expected_size <= max_params,
               "#{m_name} size #{expected_size} exceeds DFM_M4_MAX_PARAMS (#{max_params})"

        m_fields = Map.fetch!(m_structs, m_name)
        {m_size, _} = compute_c_struct_layout(m_fields, c_defs, %{})

        assert m_size == expected_size,
               "Computed size #{m_size} for #{m_name} disagrees with _Static_assert #{expected_size}"

        msl_name = String.replace_prefix(m_name, "M4", "")
        msl_fields = Map.fetch!(metal_structs, msl_name)
        {msl_size, _} = compute_c_struct_layout(msl_fields, c_defs, %{})

        assert msl_size == expected_size,
               "MSL struct #{msl_name} size #{msl_size} disagrees with bridge #{m_name} (#{expected_size})"

        assert normalize_field_signature(m_fields) == normalize_field_signature(msl_fields),
               "Field layout drift between bridge #{m_name} and shader #{msl_name}"
      end
    end

    test "encoded Metal4Plan binary matches DfmM4PlanHdr (24B) + ncmd * DfmM4Cmd (504B) without a GPU" do
      c_defs = parse_c_uint_defines(File.read!(@bridge_h))
      magic = Map.fetch!(c_defs, "DFM_M4_PLAN_MAGIC")
      plan_abi = Map.fetch!(c_defs, "DFM_M4_PLAN_ABI")

      {graph, _schema} =
        Dynamic.build_graph(
          fn a, b -> Nx.add(a, b) end,
          [Nx.template({16}, :f32), Nx.template({16}, :f32)],
          Dynamic.normalize_opts!(device: :gpu)
        )

      {:ok, plan} = Metal4Plan.compile(graph, staged_w4_ok: true, prefill_nax_ok: true)
      {:ok, bin, _scratch} = Metal4Plan.encode(plan, {})

      assert <<^magic::unsigned-little-32, ^plan_abi::unsigned-little-32,
               ncmd::unsigned-little-32, _flags::unsigned-little-32,
               _scratch_bytes::unsigned-little-64, rest::binary>> = bin

      assert ncmd >= 1
      assert byte_size(rest) == ncmd * 504
      assert byte_size(bin) == 24 + ncmd * 504

      # Verify Metal 4.1 hardware capability opts thread cleanly into dynamic Metal4Plan structs
      dyn_tpl = DarkFlameMaster.dyn({:m, 32}, :f32)

      {dyn_graph, _dyn_schema} =
        Dynamic.build_graph(
          fn a, b -> Nx.add(a, b) end,
          [dyn_tpl, dyn_tpl],
          Dynamic.normalize_opts!(device: :gpu)
        )

      {:ok, dyn_plan} =
        Metal4Plan.compile(dyn_graph,
          staged_w4_ok: true,
          prefill_nax_ok: true,
          apple11: true,
          metal41_ok: true,
          persistent_tg_128: 96,
          gpu_core_count: 12
        )

      assert dyn_plan.apple11? == true
      assert dyn_plan.metal41_ok? == true
      assert dyn_plan.persistent_tg_128 == 96
      assert dyn_plan.gpu_core_count == 12
      assert {:ok, dyn_bin, _scr} = Metal4Plan.encode(dyn_plan, {16})
      assert byte_size(dyn_bin) >= 24 + 504
    end

    test "modular c_src/metal4/*.metal shaders declare exact unique kernel entry points matching kKernelNames" do
      {_c_kernels, c_count} = @bridge_h |> File.read!() |> parse_c_kernel_enum()
      m_names = @bridge_validate |> File.read!() |> parse_objc_kernel_names()
      metal_files = Path.wildcard(Path.join(@metal_dir, "*.metal")) |> Enum.sort()
      basenames = Enum.map(metal_files, &Path.basename/1)

      assert basenames == [
               "elementwise.metal",
               "flash_decode.metal",
               "flash_prefill.metal",
               "gemm.metal",
               "indexing_reduce.metal",
               "lm_head_shortlist.metal",
               "matmul2d_v2.metal",
               "moe.metal",
               "mxfp4.metal",
               "norm_rope.metal",
               "qmm_gemv.metal",
               "qmm_nax.metal",
               "recurrent.metal"
             ]

      # Ensure Makefile M4_METAL_SRCS + M41_METAL_SRCS union matches exact disk TU inventory
      mk_src = File.read!(@makefile)

      [_, mk_list] =
        Regex.run(
          ~r/^M4_METAL_SRCS\s*=\s*\$\(addprefix\s+\$\(M4_METAL_DIR\)\/,([^)]+)\)/m,
          mk_src
        )

      [_, mk41_list] =
        Regex.run(
          ~r/^M41_METAL_SRCS\s*=\s*\$\(addprefix\s+\$\(M4_METAL_DIR\)\/,([^)]+)\)/m,
          mk_src
        )

      mk_basenames =
        (String.split(mk_list, ~r/\s+/, trim: true) ++
           String.split(mk41_list, ~r/\s+/, trim: true))
        |> Enum.sort()

      assert mk_basenames == basenames

      # Ensure Makefile defines Metal 4.1 toolchain probe, flags, conditional embed, and IOKit link
      assert mk_src =~ "probe_toolchain.sh --metal41"
      assert mk_src =~ "M41_METAL_FLAGS = -std=metal4.1 -mmacosx-version-min=27.0"
      assert mk_src =~ "__dfm_m41lib"
      assert mk_src =~ "-framework IOKit"

      # Ensure DfmM4Info declares Apple11, Metal 4.1, persistent TG, and GPU core count fields
      h_structs = @bridge_h |> File.read!() |> parse_typedef_structs()
      info_fields = Map.fetch!(h_structs, "DfmM4Info")
      assert {"int", "apple11", 1} in info_fields
      assert {"int", "metal41_ok", 1} in info_fields
      assert {"uint32_t", "persistent_tg_128", 1} in info_fields
      assert {"uint32_t", "gpu_core_count", 1} in info_fields

      # Disallow [[visible]]/[[stitchable]]/host_name exports and TU-local *Params structs
      for path <- [@metal_common | metal_files] do
        clean = path |> File.read!() |> strip_c_comments()

        refute Regex.match?(~r/\[\[\s*(?:visible|stitchable)\s*\]\]|\bhost_name\b/, clean),
               "Unexpected [[visible]]/[[stitchable]]/host_name shader export in #{Path.basename(path)}"

        if path != @metal_common do
          assert map_size(parse_metal_structs(clean)) == 0,
                 "POD *Params struct must live in dfm_m4_common.h, found one in #{Path.basename(path)}"
        end
      end

      expanded_names =
        Enum.flat_map(metal_files, fn path ->
          path |> File.read!() |> expand_metal_kernel_names()
        end)

      assert length(expanded_names) == c_count
      assert length(expanded_names) == ABI.kernel_count()
      assert length(Enum.uniq(expanded_names)) == c_count
      assert Enum.sort(expanded_names) == Enum.sort(m_names)
    end
  end

  defp parse_c_kernel_enum(src) do
    [_, body] = Regex.run(~r/typedef\s+enum\s*\{(.*?)\}\s*DfmM4KernelId\s*;/s, src)
    clean = strip_c_comments(body)

    entries =
      Regex.scan(~r/\b(DFM_M4_[A-Z0-9_]+)\s*=\s*(\d+)/, clean)
      |> Enum.map(fn [_, name, val] -> {name, String.to_integer(val)} end)

    {[{"DFM_M4_KERNEL_COUNT", count}], kernels} =
      Enum.split_with(entries, fn {name, _} -> name == "DFM_M4_KERNEL_COUNT" end)

    {kernels, count}
  end

  defp parse_objc_kernel_names(src) do
    [_, body] = Regex.run(~r/kKernelNames\[\]\s*=\s*\{(.*?)\};/s, src)
    clean = strip_c_comments(body)
    Regex.scan(~r/"([^"]+)"/, clean) |> Enum.map(fn [_, name] -> name end)
  end

  defp parse_c_uint_defines(src) do
    clean = strip_c_comments(src)

    Regex.scan(~r/^\s*#define\s+(DFM_M4_[A-Z0-9_]+)\s+(0x[0-9A-Fa-f]+|\d+)[uUlL]*\b/m, clean)
    |> Map.new(fn [_, name, raw] ->
      val =
        if String.starts_with?(raw, "0x") or String.starts_with?(raw, "0X") do
          raw |> String.slice(2..-1//1) |> String.to_integer(16)
        else
          String.to_integer(raw)
        end

      {name, val}
    end)
  end

  defp parse_static_assert_sizes(src) do
    Regex.scan(~r/_Static_assert\(\s*sizeof\(\s*([A-Za-z0-9_]+)\s*\)\s*==\s*(\d+)/, src)
    |> Map.new(fn [_, name, sz] -> {name, String.to_integer(sz)} end)
  end

  defp parse_typedef_structs(src) do
    clean = strip_c_comments(src)

    Regex.scan(~r/typedef\s+struct\s*\{(.*?)\}\s*([A-Za-z0-9_]+)\s*;/s, clean)
    |> Map.new(fn [_, body, name] -> {name, parse_struct_fields(body)} end)
  end

  defp parse_metal_structs(src) do
    clean = strip_c_comments(src)

    Regex.scan(~r/struct\s+([A-Za-z0-9_]+Params)\s*\{(.*?)\}\s*;/s, clean)
    |> Map.new(fn [_, name, body] -> {name, parse_struct_fields(body)} end)
  end

  defp parse_struct_fields(body) do
    body
    |> String.split(";")
    |> Enum.map(&String.trim/1)
    |> Enum.reject(&(&1 == "" or String.starts_with?(&1, "#")))
    |> Enum.flat_map(fn decl ->
      decl =
        decl
        |> String.replace(~r/\b_Atomic\s+/, "")
        |> String.replace(~r/\bconst\s+/, "")

      case Regex.run(~r/^([A-Za-z0-9_]+)\s+(.+)$/s, decl) do
        [_, type_name, names_part] ->
          names_part
          |> String.split(",")
          |> Enum.map(&String.trim/1)
          |> Enum.map(fn field_decl ->
            case Regex.run(
                   ~r/^\*?\s*([A-Za-z0-9_]+)(?:\s*\[\s*([A-Za-z0-9_]+)\s*\])?$/,
                   field_decl
                 ) do
              [_, fname] ->
                {type_name, fname, 1}

              [_, fname, count_tok] ->
                {type_name, fname, count_tok}
            end
          end)

        _ ->
          []
      end
    end)
  end

  defp compute_c_struct_layout(fields, c_defs, known_structs) do
    {offset, max_align} =
      Enum.reduce(fields, {0, 1}, fn {type_name, _fname, count_tok}, {off, max_a} ->
        {sz, align} = c_type_size_align(type_name, known_structs)

        count =
          cond do
            is_integer(count_tok) -> count_tok
            Regex.match?(~r/^\d+$/, count_tok) -> String.to_integer(count_tok)
            true -> Map.fetch!(c_defs, count_tok)
          end

        aligned_off = align_up(off, align)
        {aligned_off + sz * count, max(max_a, align)}
      end)

    {align_up(offset, max_align), max_align}
  end

  defp c_type_size_align("uint8_t", _), do: {1, 1}
  defp c_type_size_align("int8_t", _), do: {1, 1}
  defp c_type_size_align("uint16_t", _), do: {2, 2}
  defp c_type_size_align("int16_t", _), do: {2, 2}
  defp c_type_size_align("uint32_t", _), do: {4, 4}
  defp c_type_size_align("int32_t", _), do: {4, 4}
  defp c_type_size_align("uint", _), do: {4, 4}
  defp c_type_size_align("uint64_t", _), do: {8, 8}
  defp c_type_size_align("int64_t", _), do: {8, 8}
  defp c_type_size_align("ulong", _), do: {8, 8}
  defp c_type_size_align(name, known), do: Map.fetch!(known, name)

  defp normalize_field_signature(fields) do
    Enum.map(fields, fn {type_name, fname, count} ->
      norm_type =
        case type_name do
          "uint" -> "uint32_t"
          "ulong" -> "uint64_t"
          other -> other
        end

      {norm_type, fname, count}
    end)
  end

  defp align_up(n, align) do
    rem_val = rem(n, align)
    if rem_val == 0, do: n, else: n + (align - rem_val)
  end

  defp strip_c_comments(src) do
    src
    |> String.replace(~r/\/\*.*?\*\//s, " ")
    |> String.replace(~r/\/\/[^\n]*/, "")
  end

  defp expand_metal_kernel_names(src) do
    clean = strip_c_comments(src)

    # Strip #define macro definitions before scanning direct shader entry points so
    # macro template bodies are not double-counted alongside their instantiations.
    without_macros =
      Regex.replace(~r/^\s*#define\s+[^\n]*(?:\\\n[^\n]*)*/m, clean, "")

    direct =
      Regex.scan(~r/\b(?:kernel|vertex|fragment)\s+\S+\s+([A-Za-z_]\w*)\s*\(/, without_macros)
      |> Enum.map(fn [_, name] -> name end)

    macro_defs =
      Regex.scan(~r/#define\s+(DEFINE_[A-Z0-9_]+)\(([^)]*)\)((?:[^\n]*\\\n)*[^\n]*)/, clean)
      |> Map.new(fn [_, mname, params_str, body] ->
        params = params_str |> String.split(",") |> Enum.map(&String.trim/1)

        templates =
          Regex.scan(~r/\b(?:kernel|vertex|fragment)\s+\S+\s+([A-Za-z0-9_#]+)\s*\(/, body)
          |> Enum.map(fn [_, tmpl] -> tmpl end)

        {mname, {params, templates}}
      end)

    expanded =
      Regex.scan(~r/^\s*(DEFINE_[A-Z0-9_]+)\(([^)]*)\)/m, clean)
      |> Enum.flat_map(fn [_, mname, args_str] ->
        {params, templates} = Map.fetch!(macro_defs, mname)
        args = args_str |> String.split(",") |> Enum.map(&String.trim/1)
        env = Enum.zip(params, args) |> Map.new()

        Enum.map(templates, fn tmpl ->
          tmpl
          |> String.split("##")
          |> Enum.map_join("", fn tok -> Map.get(env, tok, tok) end)
        end)
      end)

    direct ++ expanded
  end

  defp extract_elixir_int_attributes(path) do
    ast = path |> File.read!() |> Code.string_to_quoted!(file: path)

    {_ast, attrs} =
      Macro.prewalk(ast, %{}, fn
        {:@, _, [{name, _, [val]}]} = node, acc when is_atom(name) and is_integer(val) ->
          {node, Map.put(acc, name, val)}

        node, acc ->
          {node, acc}
      end)

    attrs
  end
end
