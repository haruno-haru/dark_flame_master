defmodule DarkFlameMaster.Metal4JitRuntimeTest do
  use ExUnit.Case, async: false

  alias DarkFlameMaster.{GPU, NIF}
  require DarkFlameMaster.Metal4Plan.ABI, as: ABI

  @plan_magic 0x344D4644
  @plan_abi 2
  @jit_base 0x8000
  @jit_desc_abi 1
  @jit_f_grid_stride 1
  @jit_f_idx32 2
  @space_in 1
  @space_out 2
  @arg_read 1
  @arg_write 2
  @flag_null_alias_a_on_inpl 2
  @no_inplace 0xFFFF
  @no_alias 0xFF

  @fma_msl """
  #include <metal_stdlib>
  using namespace metal;

  struct FmaParams {
      uint n;
  };

  kernel void dfm_jit_fma_f32(
      device const float *a [[buffer(0)]],
      device const float *b [[buffer(1)]],
      device float *out [[buffer(2)]],
      constant FmaParams &p [[buffer(3)]],
      uint gid [[thread_position_in_grid]],
      uint gsize [[threads_per_grid]]
  ) {
      for (uint i = gid; i < p.n; i += gsize) {
          float av = a[i];
          out[i] = av * b[i] + av;
      }
  }

  kernel void dfm_jit_fma_f32_inplace(
      device const float *a_unused [[buffer(0)]],
      device const float *b [[buffer(1)]],
      device float *out [[buffer(2)]],
      constant FmaParams &p [[buffer(3)]],
      uint gid [[thread_position_in_grid]],
      uint gsize [[threads_per_grid]]
  ) {
      (void)a_unused;
      for (uint i = gid; i < p.n; i += gsize) {
          float av = out[i];
          out[i] = av * b[i] + av;
      }
  }
  """

  @scale_msl """
  #include <metal_stdlib>
  using namespace metal;

  struct ScaleParams {
      uint n;
  };

  kernel void dfm_jit_scale_f32(
      device const float *a [[buffer(0)]],
      device float *out [[buffer(1)]],
      constant ScaleParams &p [[buffer(2)]],
      uint gid [[thread_position_in_grid]],
      uint gsize [[threads_per_grid]]
  ) {
      for (uint i = gid; i < p.n; i += gsize) {
          out[i] = a[i] * 2.5f + 1.0f;
      }
  }
  """

  @heavy_msl """
  #include <metal_stdlib>
  using namespace metal;

  struct HeavyParams {
      uint n;
      uint iters;
  };

  kernel void dfm_jit_heavy_f32(
      device const float *a [[buffer(0)]],
      device float *out [[buffer(1)]],
      constant HeavyParams &p [[buffer(2)]],
      uint gid [[thread_position_in_grid]],
      uint gsize [[threads_per_grid]]
  ) {
      for (uint i = gid; i < p.n; i += gsize) {
          float v = a[i];
          for (uint k = 0; k < p.iters; k++) {
              v = v + 0.25f;
          }
          out[i] = v;
      }
  }
  """

  defp metal4_test_enabled? do
    info = GPU.metal4_bridge_info()

    if System.get_env("DFM_REQUIRE_METAL4") == "1" do
      true
    else
      info.compiled == true and info.available == true and info.enabled == true
    end
  end

  defp require_metal4_jit! do
    {:ok, ctx} = GPU.context()
    info = GPU.metal4_bridge_info()
    assert info.compiled == true
    assert info.available == true
    assert info.enabled == true
    assert info.context_ready == true
    assert info.bridge_abi == ABI.bridge_abi()
    assert info.jit_ok == true
    assert info.jit_lang in [400, 410]
    {ctx, info}
  end

  defp encode_arg_desc(opts) do
    const_elems = Keyword.get(opts, :const_elems, 1)
    access = Keyword.fetch!(opts, :access)
    full_write = Keyword.get(opts, :full_write, 0)
    elem_bytes = Keyword.get(opts, :elem_bytes, 4)
    align = Keyword.get(opts, :align, 4)
    dyn_words = Keyword.get(opts, :dyn_words, [])
    ndyn = length(dyn_words)
    padded_dyn = dyn_words ++ List.duplicate(0xFF, 4 - ndyn)
    [d0, d1, d2, d3] = padded_dyn

    <<const_elems::unsigned-little-64, access::unsigned-8, full_write::unsigned-8,
      elem_bytes::unsigned-8, align::unsigned-8, ndyn::unsigned-8, d0::unsigned-8, d1::unsigned-8,
      d2::unsigned-8, d3::unsigned-8, 0::size(56)>>
  end

  defp encode_kernel_desc(opts) do
    args = Keyword.fetch!(opts, :args)
    nargs = length(args)
    params_len = Keyword.fetch!(opts, :params_len)
    alias_a = Keyword.get(opts, :alias_a, @no_alias)
    alias_b = Keyword.get(opts, :alias_b, @no_alias)
    tg_multiple = Keyword.get(opts, :tg_multiple, 32)
    tg_max = Keyword.get(opts, :tg_max, 256)
    flags = Keyword.get(opts, :flags, Bitwise.bor(@jit_f_grid_stride, @jit_f_idx32))
    key_tag = Keyword.fetch!(opts, :key_tag)

    {read_mask, write_mask, full_write_mask} =
      args
      |> Enum.with_index()
      |> Enum.reduce({0, 0, 0}, fn {a, idx}, {rm, wm, fwm} ->
        bit = Bitwise.bsl(1, idx)
        acc = Keyword.fetch!(a, :access)
        fw = Keyword.get(a, :full_write, 0)

        rm = if Bitwise.band(acc, @arg_read) != 0, do: Bitwise.bor(rm, bit), else: rm
        wm = if Bitwise.band(acc, @arg_write) != 0, do: Bitwise.bor(wm, bit), else: wm
        fwm = if fw == 1, do: Bitwise.bor(fwm, bit), else: fwm
        {rm, wm, fwm}
      end)

    arg_bins = Enum.map(args, &encode_arg_desc/1)
    zero_arg = <<0::size(192)>>
    pad_args = List.duplicate(zero_arg, 14 - nargs)

    desc =
      IO.iodata_to_binary([
        <<@jit_desc_abi::unsigned-little-32, nargs::unsigned-8, params_len::unsigned-8,
          alias_a::unsigned-8, alias_b::unsigned-8, read_mask::unsigned-little-16,
          write_mask::unsigned-little-16, full_write_mask::unsigned-little-16,
          tg_multiple::unsigned-little-16, tg_max::unsigned-little-16, flags::unsigned-little-16,
          key_tag::unsigned-little-32>>,
        arg_bins,
        pad_args
      ])

    assert byte_size(desc) == 360
    desc
  end

  defp raw_arg(space, flags, slot, offset, length) do
    <<space::unsigned-8, flags::unsigned-8, slot::unsigned-little-16, 0::unsigned-little-32,
      offset::unsigned-little-64, length::unsigned-little-64>>
  end

  defp raw_jit_cmd(
         jit_idx,
         key_tag,
         inplace?,
         alias_a,
         alias_b,
         {gx, gy, gz},
         {tx, ty, tz},
         args,
         params
       ) do
    kid = @jit_base + jit_idx
    kinpl = if inplace?, do: kid, else: @no_inplace
    cflags = if inplace?, do: @flag_null_alias_a_on_inpl, else: 0
    zero_arg = <<0::size(192)>>
    args_pad = :binary.copy(zero_arg, 14 - length(args))
    params_pad = :binary.copy(<<0>>, 128 - byte_size(params))

    cmd =
      IO.iodata_to_binary([
        <<kid::unsigned-little-16, kinpl::unsigned-little-16, length(args)::unsigned-8,
          byte_size(params)::unsigned-8, alias_a::unsigned-8, alias_b::unsigned-8,
          cflags::unsigned-little-32, key_tag::unsigned-little-32, gx::unsigned-little-32,
          gy::unsigned-little-32, gz::unsigned-little-32, tx::unsigned-little-32,
          ty::unsigned-little-32, tz::unsigned-little-32>>,
        args,
        args_pad,
        params,
        params_pad
      ])

    assert byte_size(cmd) == 504
    cmd
  end

  defp raw_plan(cmds, scratch_bytes \\ 0, flags \\ 0) do
    hdr =
      <<@plan_magic::unsigned-little-32, @plan_abi::unsigned-little-32,
        length(cmds)::unsigned-little-32, flags::unsigned-little-32,
        scratch_bytes::unsigned-little-64>>

    IO.iodata_to_binary([hdr | cmds])
  end

  defp fma_desc(key_tag, with_inplace?) do
    encode_kernel_desc(
      key_tag: key_tag,
      params_len: 4,
      alias_a: if(with_inplace?, do: 0, else: @no_alias),
      alias_b: if(with_inplace?, do: 2, else: @no_alias),
      args: [
        [access: @arg_read, elem_bytes: 4, align: 4, dyn_words: [0]],
        [access: @arg_read, elem_bytes: 4, align: 4, dyn_words: [0]],
        [access: @arg_write, full_write: 1, elem_bytes: 4, align: 4, dyn_words: [0]]
      ]
    )
  end

  defp scale_desc(key_tag) do
    encode_kernel_desc(
      key_tag: key_tag,
      params_len: 4,
      args: [
        [access: @arg_read, elem_bytes: 4, align: 4, dyn_words: [0]],
        [access: @arg_write, full_write: 1, elem_bytes: 4, align: 4, dyn_words: [0]]
      ]
    )
  end

  defp heavy_desc(key_tag) do
    encode_kernel_desc(
      key_tag: key_tag,
      params_len: 8,
      args: [
        [access: @arg_read, elem_bytes: 4, align: 4, dyn_words: [0]],
        [access: @arg_write, full_write: 1, elem_bytes: 4, align: 4, dyn_words: [0]]
      ]
    )
  end

  defp f32_bin(values) do
    IO.iodata_to_binary(Enum.map(values, fn v -> <<v::float-little-32>> end))
  end

  defp decode_f32(bin) do
    for <<v::float-little-32 <- bin>>, do: v
  end

  defp unique_tmp_dir(prefix) do
    dir =
      Path.join(
        System.tmp_dir!(),
        "dfm_jit_#{prefix}_#{System.unique_integer([:positive, :monotonic])}"
      )

    File.mkdir_p!(dir)
    File.chmod!(dir, 0o700)
    dir
  end

  describe "native Metal 4 runtime MSL compilation and binary archive caching" do
    @tag :gpu
    test "exposes bridge ABI metadata, device identity, and JIT counters" do
      if metal4_test_enabled?() do
        {_ctx, info} = require_metal4_jit!()
        assert info.bridge_abi == ABI.bridge_abi()
        assert info.jit_ok == true
        assert info.jit_lang in [400, 410]
        assert is_binary(info.gpu_arch) and byte_size(info.gpu_arch) > 0
        assert is_binary(info.os_build) and byte_size(info.os_build) > 0
        assert is_integer(info.registry_id) and info.registry_id > 0
        assert is_boolean(info.shader_validation)
        assert is_boolean(info.apple11)
        assert is_boolean(info.metal41_ok)
        assert is_integer(info.persistent_tg_128) and info.persistent_tg_128 >= 0
        assert is_integer(info.gpu_core_count) and info.gpu_core_count > 0

        if info.jit_lang == 410 do
          assert info.metal41_ok == true
        end

        if info.apple11 do
          assert info.metal41_ok == true
          assert info.persistent_tg_128 > 0
        end

        for key <- [
              :jit_compile_count,
              :jit_compile_error,
              :jit_compile_ns,
              :jit_archive_hit,
              :jit_archive_miss,
              :jit_archive_store_fail,
              :jit_dispatch_count,
              :jit_live_kernels
            ] do
          assert is_integer(Map.fetch!(info, key)) and Map.fetch!(info, key) >= 0
        end
      end
    end

    @tag :gpu
    test "compiles and executes handwritten MSL kernel out-of-place and in-place with strict aliasing checks" do
      if metal4_test_enabled?() do
        {ctx, info0} = require_metal4_jit!()
        n = 1024
        nbytes = n * 4
        key_tag = 0x13572468

        desc = fma_desc(key_tag, true)

        assert {:ok, jit_ref, meta} =
                 GPU.jit_compile(
                   ctx,
                   @fma_msl,
                   {"dfm_jit_fma_f32", "dfm_jit_fma_f32_inplace"},
                   desc,
                   nil
                 )

        assert is_reference(jit_ref)
        assert meta.archive == :off
        assert meta.lang_version in [400, 410]
        assert meta.max_tg >= 32 and meta.max_tg <= 256
        assert meta.max_tg_inplace >= 32 and meta.max_tg_inplace <= 256
        assert meta.lib_ns >= 0 and meta.pso_ns >= 0

        a_vals = Enum.map(0..(n - 1), fn i -> rem(i, 17) * 0.25 - 2.0 end)
        b_vals = Enum.map(0..(n - 1), fn i -> rem(i, 13) * 0.5 - 1.5 end)
        expected = Enum.zip_with(a_vals, b_vals, fn a, b -> a * b + a end)

        a_bin = f32_bin(a_vals)
        b_bin = f32_bin(b_vals)

        grid = {div(n + 255, 256), 1, 1}
        tg = {256, 1, 1}

        cmd_oop =
          raw_jit_cmd(
            0,
            key_tag,
            true,
            0,
            2,
            grid,
            tg,
            [
              raw_arg(@space_in, @arg_read, 0, 0, nbytes),
              raw_arg(@space_in, @arg_read, 1, 0, nbytes),
              raw_arg(@space_out, @arg_write, 0, 0, nbytes)
            ],
            <<n::unsigned-little-32>>
          )

        plan = raw_plan([cmd_oop])

        # 1. Out-of-place host execution
        assert {:ok, [out_bin]} =
                 GPU.exec_metal4(ctx, plan, [a_bin, b_bin], [nbytes], 0, :host, [], 0, [jit_ref])

        assert decode_f32(out_bin) == expected

        # 2. Donated in-place execution (in[0] == out[0]) selects dfm_jit_fma_f32_inplace
        {:ok, a_gpu} = GPU.from_binary(a_bin)
        {:ok, b_gpu} = GPU.from_binary(b_bin)

        assert {:ok, [out_gpu]} =
                 GPU.exec_metal4(ctx, plan, [a_gpu, b_gpu], [nbytes], 0, :device, [0], 0, [
                   jit_ref
                 ])

        assert {:ok, inpl_bin} = GPU.to_binary(out_gpu)
        assert decode_f32(inpl_bin) == expected

        # 3. Kernel compiled WITHOUT entry_inplace rejects aliased donated execution and rolls back losslessly
        key_no_ip = 0x24681357
        desc_alias = fma_desc(key_no_ip, true)

        assert {:ok, jit_no_ip, meta_no_ip} =
                 GPU.jit_compile(ctx, @fma_msl, {"dfm_jit_fma_f32", nil}, desc_alias, nil)

        assert meta_no_ip.max_tg_inplace == 0

        cmd_no_ip =
          raw_jit_cmd(
            0,
            key_no_ip,
            true,
            0,
            2,
            grid,
            tg,
            [
              raw_arg(@space_in, @arg_read, 0, 0, nbytes),
              raw_arg(@space_in, @arg_read, 1, 0, nbytes),
              raw_arg(@space_out, @arg_write, 0, 0, nbytes)
            ],
            <<n::unsigned-little-32>>
          )

        plan_no_ip = raw_plan([cmd_no_ip])
        {:ok, a_gpu2} = GPU.from_binary(a_bin)

        assert {:error, :metal4_unsupported} =
                 GPU.exec_metal4(ctx, plan_no_ip, [a_gpu2, b_gpu], [nbytes], 0, :device, [0], 0, [
                   jit_no_ip
                 ])

        # Lossless rollback preserved a_gpu2 intact
        assert {:ok, intact_bin} = GPU.to_binary(a_gpu2)
        assert intact_bin == a_bin

        info1 = GPU.metal4_bridge_info()
        assert info1.jit_compile_count >= info0.jit_compile_count + 2
        assert info1.jit_dispatch_count >= info0.jit_dispatch_count + 2
        assert info1.queue_switch_count == info0.queue_switch_count
      end
    end

    @tag :gpu
    test "rejects invalid MSL, invalid descriptors, and swapped jit_refs key_tag mismatches" do
      if metal4_test_enabled?() do
        {ctx, info0} = require_metal4_jit!()

        # 1. Invalid MSL returns {:error, {:compile, msg}} and increments jit_compile_error
        desc_ok = scale_desc(0xAAAABBBB)

        assert {:error, {:compile, err_msg}} =
                 GPU.jit_compile(
                   ctx,
                   "kernel void broken( { syntax error",
                   {"broken", nil},
                   desc_ok,
                   nil
                 )

        assert is_binary(err_msg) and byte_size(err_msg) > 0

        info1 = GPU.metal4_bridge_info()
        assert info1.jit_compile_error >= info0.jit_compile_error + 1

        # 2. Wrong-size or invalid descriptor returns {:error, :desc_invalid}
        assert {:error, :desc_invalid} =
                 GPU.jit_compile(ctx, @scale_msl, {"dfm_jit_scale_f32", nil}, <<1, 2, 3>>, nil)

        bad_desc =
          encode_kernel_desc(
            key_tag: 0x0,
            params_len: 4,
            args: [
              [access: @arg_read, elem_bytes: 4, align: 4, dyn_words: [0]],
              [access: @arg_write, full_write: 1, elem_bytes: 4, align: 4, dyn_words: [0]]
            ]
          )

        assert {:error, :desc_invalid} =
                 GPU.jit_compile(ctx, @scale_msl, {"dfm_jit_scale_f32", nil}, bad_desc, nil)

        # 3. Swapped jit_refs (key_tag mismatch) rejected pre-encode with :metal4_bounds_error
        tag_a = 0x11112222
        tag_b = 0x33334444

        assert {:ok, jit_a, _} =
                 GPU.jit_compile(
                   ctx,
                   @scale_msl,
                   {"dfm_jit_scale_f32", nil},
                   scale_desc(tag_a),
                   nil
                 )

        assert {:ok, jit_b, _} =
                 GPU.jit_compile(
                   ctx,
                   @scale_msl,
                   {"dfm_jit_scale_f32", nil},
                   scale_desc(tag_b),
                   nil
                 )

        n = 64
        nbytes = n * 4
        in_bin = f32_bin(Enum.map(1..n, &(&1 * 1.0)))

        cmd_a =
          raw_jit_cmd(
            0,
            tag_a,
            false,
            @no_alias,
            @no_alias,
            {1, 1, 1},
            {64, 1, 1},
            [
              raw_arg(@space_in, @arg_read, 0, 0, nbytes),
              raw_arg(@space_out, @arg_write, 0, 0, nbytes)
            ],
            <<n::unsigned-little-32>>
          )

        plan_a = raw_plan([cmd_a])

        # Swapped ref (jit_b has tag_b != tag_a) MUST fail with :metal4_bounds_error
        assert {:error, :metal4_bounds_error} =
                 GPU.exec_metal4(ctx, plan_a, [in_bin], [nbytes], 0, :host, [], 0, [jit_b])

        # Matching ref succeeds
        assert {:ok, [out_bin]} =
                 GPU.exec_metal4(ctx, plan_a, [in_bin], [nbytes], 0, :host, [], 0, [jit_a])

        assert decode_f32(out_bin) == Enum.map(1..n, fn x -> x * 2.5 + 1.0 end)
      end
    end

    @tag :gpu
    test "supports atomic MTLBinaryArchive cold compile, warm hit, corrupt recovery, and unwritable fallback" do
      if metal4_test_enabled?() do
        {ctx, _info0} = require_metal4_jit!()
        dir = unique_tmp_dir("archive")

        try do
          final_path = Path.join(dir, "fma_kernel.metallib.bin")
          tmp_path = Path.join(dir, "fma_kernel.metallib.bin.tmp.1")
          key_tag = 0x55AA33CC
          desc = fma_desc(key_tag, true)
          entries = {"dfm_jit_fma_f32", "dfm_jit_fma_f32_inplace"}

          # 1. Cold compile -> :miss_stored (or :off when shader validation is active)
          info_before_cold = GPU.metal4_bridge_info()
          shader_validation? = info_before_cold.shader_validation == true

          assert {:ok, jit_cold, meta_cold} =
                   GPU.jit_compile(ctx, @fma_msl, entries, desc, {final_path, tmp_path})

          {jit_warm, jit_healed, jit_unw} =
            if shader_validation? do
              # Under MTL_SHADER_VALIDATION=1, MTLBinaryArchive is skipped entirely so even a
              # pre-existing archive file on disk never triggers MTLGPUDebugDevice archive crashes.
              assert meta_cold.archive == :off
              refute File.exists?(final_path)
              refute File.exists?(tmp_path)

              # Pre-seed an archive file on disk and invoke NIF.gpu_jit_compile/5 directly -> zero crash!
              File.write!(final_path, <<"MTLB", 0, 1, 2, 3, 4, 5, 6, 7>>)

              assert {:ok, jit_warm, meta_warm} =
                       NIF.gpu_jit_compile(ctx, @fma_msl, entries, desc, {final_path, tmp_path})

              assert meta_warm.archive == :off

              # 0-byte archive file also skipped safely under shader validation
              File.write!(final_path, <<>>)

              assert {:ok, jit_healed, meta_healed} =
                       GPU.jit_compile(ctx, @fma_msl, entries, desc, {final_path, tmp_path})

              assert meta_healed.archive == :off

              assert {:ok, jit_unw, meta_unw} =
                       GPU.jit_compile(ctx, @fma_msl, entries, desc, {nil, final_path, tmp_path})

              assert meta_unw.archive == :off

              # Aliased archive_path == archive_tmp_path still rejected with :desc_invalid
              assert {:error, :desc_invalid} =
                       GPU.jit_compile(ctx, @fma_msl, entries, desc, {final_path, final_path})

              # Verify compiled refs execute identically
              {jit_warm, jit_healed, jit_unw}
            else
              assert meta_cold.archive == :miss_stored
              assert File.exists?(final_path)
              refute File.exists?(tmp_path)
              assert File.stat!(final_path).size > 0
              info_after_cold = GPU.metal4_bridge_info()
              assert info_after_cold.jit_archive_miss == info_before_cold.jit_archive_miss + 1

              # 2. Warm reload -> :hit
              tmp_path2 = Path.join(dir, "fma_kernel.metallib.bin.tmp.2")

              assert {:ok, jit_warm, meta_warm} =
                       GPU.jit_compile(ctx, @fma_msl, entries, desc, {final_path, tmp_path2})

              info_after_warm = GPU.metal4_bridge_info()
              assert meta_warm.archive == :hit
              assert info_after_warm.jit_archive_hit == info_after_cold.jit_archive_hit + 1

              # 2b. Force overwrite via {nil, final_path, tmp_path} bypasses read and stores fresh
              tmp_path2b = Path.join(dir, "fma_kernel.metallib.bin.tmp.2b")

              assert {:ok, _jit_force, meta_force} =
                       GPU.jit_compile(
                         ctx,
                         @fma_msl,
                         entries,
                         desc,
                         {nil, final_path, tmp_path2b}
                       )

              assert meta_force.archive == :miss_stored
              refute File.exists?(tmp_path2b)

              # 2c. Reject aliased archive_path == archive_tmp_path -> :desc_invalid
              assert {:error, :desc_invalid} =
                       GPU.jit_compile(ctx, @fma_msl, entries, desc, {final_path, final_path})

              # 2d. 0-byte archive on disk -> safely skipped and overwritten (:miss_stored)
              File.write!(final_path, <<>>)
              tmp_path2d = Path.join(dir, "fma_kernel.metallib.bin.tmp.2d")

              assert {:ok, _jit_zero, meta_zero} =
                       GPU.jit_compile(ctx, @fma_msl, entries, desc, {final_path, tmp_path2d})

              assert meta_zero.archive == :miss_stored
              assert File.stat!(final_path).size > 0

              # 3. Corrupt archive on disk -> self-heals (:miss_stored), then next load hits (:hit)
              File.write!(final_path, <<"not a valid metal binary archive", 0, 1, 2, 3>>)
              tmp_path3 = Path.join(dir, "fma_kernel.metallib.bin.tmp.3")

              assert {:ok, jit_healed, meta_healed} =
                       GPU.jit_compile(ctx, @fma_msl, entries, desc, {final_path, tmp_path3})

              assert meta_healed.archive == :miss_stored
              refute File.exists?(tmp_path3)

              tmp_path4 = Path.join(dir, "fma_kernel.metallib.bin.tmp.4")

              assert {:ok, _jit_rehit, meta_rehit} =
                       GPU.jit_compile(ctx, @fma_msl, entries, desc, {final_path, tmp_path4})

              assert meta_rehit.archive == :hit

              # 4. Unwritable archive path -> graceful :miss_unstored fallback + usable PSO
              bad_dir = Path.join(dir, "nonexistent_parent_dir")
              bad_final = Path.join(bad_dir, "k.bin")
              bad_tmp = Path.join(bad_dir, "k.bin.tmp")
              info_before_unw = GPU.metal4_bridge_info()

              assert {:ok, jit_unw, meta_unw} =
                       GPU.jit_compile(ctx, @fma_msl, entries, desc, {bad_final, bad_tmp})

              assert meta_unw.archive == :miss_unstored
              info_after_unw = GPU.metal4_bridge_info()

              assert info_after_unw.jit_archive_store_fail ==
                       info_before_unw.jit_archive_store_fail + 1

              {jit_warm, jit_healed, jit_unw}
            end

          # Verify all compiled refs (cold, warm, healed, unwritable-fallback) execute identically
          n = 128
          nbytes = n * 4
          a_vals = Enum.map(0..(n - 1), &(&1 * 0.5))
          b_vals = Enum.map(0..(n - 1), &(&1 * 0.25 + 1.0))
          expected = Enum.zip_with(a_vals, b_vals, fn a, b -> a * b + a end)
          a_bin = f32_bin(a_vals)
          b_bin = f32_bin(b_vals)

          cmd =
            raw_jit_cmd(
              0,
              key_tag,
              true,
              0,
              2,
              {1, 1, 1},
              {128, 1, 1},
              [
                raw_arg(@space_in, @arg_read, 0, 0, nbytes),
                raw_arg(@space_in, @arg_read, 1, 0, nbytes),
                raw_arg(@space_out, @arg_write, 0, 0, nbytes)
              ],
              <<n::unsigned-little-32>>
            )

          plan = raw_plan([cmd])

          for ref <- [jit_cold, jit_warm, jit_healed, jit_unw] do
            assert {:ok, [out_bin]} =
                     GPU.exec_metal4(ctx, plan, [a_bin, b_bin], [nbytes], 0, :host, [], 0, [ref])

            assert decode_f32(out_bin) == expected
          end
        after
          File.rm_rf!(dir)
        end
      end
    end

    @tag :gpu
    test "compiles concurrently with active Metal 4 execution with zero queue switches" do
      if metal4_test_enabled?() do
        {ctx, info0} = require_metal4_jit!()
        n = 16_384
        iters = 64
        nbytes = n * 4
        key_tag = 0x77778888

        assert {:ok, heavy_ref, _} =
                 GPU.jit_compile(
                   ctx,
                   @heavy_msl,
                   {"dfm_jit_heavy_f32", nil},
                   heavy_desc(key_tag),
                   nil
                 )

        in_vals = Enum.map(0..(n - 1), fn i -> rem(i, 32) * 0.5 end)
        in_bin = f32_bin(in_vals)
        {:ok, in_gpu} = GPU.from_binary(in_bin)
        expected = Enum.map(in_vals, fn v -> v + iters * 0.25 end)

        cmd =
          raw_jit_cmd(
            0,
            key_tag,
            false,
            @no_alias,
            @no_alias,
            {div(n + 255, 256), 1, 1},
            {256, 1, 1},
            [
              raw_arg(@space_in, @arg_read, 0, 0, nbytes),
              raw_arg(@space_out, @arg_write, 0, 0, nbytes)
            ],
            <<n::unsigned-little-32, iters::unsigned-little-32>>
          )

        plan = raw_plan([cmd])

        compile_tasks =
          for idx <- 1..4 do
            Task.async(fn ->
              tag = 0x9000_0000 + idx

              GPU.jit_compile(
                ctx,
                @scale_msl,
                {"dfm_jit_scale_f32", nil},
                scale_desc(tag),
                nil
              )
            end)
          end

        out_bufs =
          for _ <- 1..8 do
            assert {:ok, [out_gpu]} =
                     GPU.exec_metal4(
                       ctx,
                       plan,
                       [in_gpu],
                       [nbytes],
                       0,
                       :device_async,
                       [],
                       0,
                       [heavy_ref]
                     )

            out_gpu
          end

        compile_results = Enum.map(compile_tasks, &Task.await(&1, 30_000))

        for res <- compile_results do
          assert {:ok, ref, _meta} = res
          assert is_reference(ref)
        end

        for out_gpu <- out_bufs do
          assert {:ok, bin} = GPU.to_binary(out_gpu)
          assert decode_f32(bin) == expected
        end

        info1 = GPU.metal4_bridge_info()
        assert info1.queue_switch_count == info0.queue_switch_count
      end
    end

    @tag :gpu
    test "survives mid-flight BEAM GC drop of jit_ref while async command buffers execute" do
      if metal4_test_enabled?() do
        {ctx, _info0} = require_metal4_jit!()
        n = 32_768
        iters = 128
        nbytes = n * 4
        key_tag = 0xBEEF1234

        in_vals = Enum.map(0..(n - 1), fn i -> rem(i, 16) * 0.5 end)
        in_bin = f32_bin(in_vals)
        {:ok, in_gpu} = GPU.from_binary(in_bin)
        expected = Enum.map(in_vals, fn v -> v + iters * 0.25 end)

        cmd =
          raw_jit_cmd(
            0,
            key_tag,
            false,
            @no_alias,
            @no_alias,
            {div(n + 255, 256), 1, 1},
            {256, 1, 1},
            [
              raw_arg(@space_in, @arg_read, 0, 0, nbytes),
              raw_arg(@space_out, @arg_write, 0, 0, nbytes)
            ],
            <<n::unsigned-little-32, iters::unsigned-little-32>>
          )

        plan = raw_plan([cmd])

        # Compile and submit async dispatches inside an ephemeral process whose exit immediately
        # drops and collects the only Erlang reference to jit_ref while CBs remain in flight.
        parent = self()

        {pid, mref} =
          spawn_monitor(fn ->
            {:ok, ephemeral_ref, _meta} =
              GPU.jit_compile(
                ctx,
                @heavy_msl,
                {"dfm_jit_heavy_f32", nil},
                heavy_desc(key_tag),
                nil
              )

            bufs =
              for _ <- 1..6 do
                {:ok, [out_gpu]} =
                  GPU.exec_metal4(
                    ctx,
                    plan,
                    [in_gpu],
                    [nbytes],
                    0,
                    :device_async,
                    [],
                    0,
                    [ephemeral_ref]
                  )

                out_gpu
              end

            send(parent, {:async_bufs, bufs})
          end)

        out_bufs =
          receive do
            {:async_bufs, bufs} -> bufs
          end

        assert_receive {:DOWN, ^mref, :process, ^pid, :normal}, 10_000

        # Force GC in caller as well before synchronizing the in-flight GPU work
        :erlang.garbage_collect()

        for out_gpu <- out_bufs do
          assert {:ok, bin} = GPU.to_binary(out_gpu)
          assert decode_f32(bin) == expected
        end

        assert :ok = GPU.sync()
      end
    end
  end
end
