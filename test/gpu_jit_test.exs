defmodule DarkFlameMaster.GPUJitTest do
  use ExUnit.Case, async: false

  import Bitwise

  alias DarkFlameMaster.GPU
  alias DarkFlameMaster.GPU.JIT
  alias DarkFlameMaster.GPU.JIT.{IR, Kernel, KernelSig, Metal}
  alias DarkFlameMaster.GPU.JIT.KernelSig.Arg

  @plan_magic 0x344D4644
  @plan_abi 2
  @jit_base 0x8000
  @space_in 1
  @space_out 2
  @arg_read 1
  @arg_write 2
  @flag_null_alias_a_on_inpl 2
  @no_inplace 0xFFFF

  @axpy_msl """
  #pragma METAL fp contract(off)
  #include <metal_stdlib>
  using namespace metal;

  struct AxpyParams {
      uint n;
  };

  kernel void dfm_jit_axpy_f32(
      const device float *a [[buffer(0)]],
      const device float *b [[buffer(1)]],
      device float *out [[buffer(2)]],
      constant AxpyParams &p [[buffer(3)]],
      uint gid [[thread_position_in_grid]],
      uint gsize [[threads_per_grid]]
  ) {
      for (uint i = gid; i < p.n; i += gsize) {
          out[i] = a[i] * 2.0f + b[i];
      }
  }

  kernel void dfm_jit_axpy_f32_inplace(
      const device float *a_unused [[buffer(0)]],
      const device float *b [[buffer(1)]],
      device float *out [[buffer(2)]],
      constant AxpyParams &p [[buffer(3)]],
      uint gid [[thread_position_in_grid]],
      uint gsize [[threads_per_grid]]
  ) {
      (void)a_unused;
      for (uint i = gid; i < p.n; i += gsize) {
          out[i] = out[i] * 2.0f + b[i];
      }
  }
  """

  defmodule MockBackend do
    @behaviour DarkFlameMaster.GPU.JIT.Backend

    @impl true
    def name, do: :mock_gpu

    @impl true
    def toolchain_id(device_info) do
      "mock:arch=#{Map.get(device_info, :gpu_arch, "v1")}:os=#{Map.get(device_info, :os_build, "1.0")}"
    end

    @impl true
    def emit(%IR{kind: :raw, attrs: attrs}) do
      sig = Map.fetch!(attrs, :sig)
      src = Map.fetch!(attrs, :source)
      entry = Map.fetch!(attrs, :entry)
      digest = :crypto.hash(:sha256, [entry, ":", src])
      key = Base.encode16(digest, case: :lower)
      key_tag = Kernel.key_tag_from_digest(digest)

      {:ok,
       %Kernel{
         backend: :mock_gpu,
         key: key,
         key_tag: key_tag,
         source: src,
         entry: entry,
         entry_inplace: Map.get(attrs, :entry_inplace),
         sig: sig,
         meta: Map.get(attrs, :meta, %{})
       }}
    end

    def emit(%IR{kind: kind}), do: {:unsupported, {:not_implemented, kind}}

    @impl true
    def compile(%{counter: counter} = ctx, %Kernel{} = kernel, archive) do
      :atomics.add(counter, 1, 1)

      if on_start = Map.get(ctx, :on_start) do
        on_start.(archive)
      end

      if delay = Map.get(ctx, :delay_ms) do
        Process.sleep(delay)
      end

      mode =
        case Map.get(ctx, :mode_fn) do
          fun when is_function(fun, 1) -> fun.(archive)
          _ -> Map.get(ctx, :mode, :ok)
        end

      case mode do
        :ok ->
          ref = make_ref()

          {:ok, ref,
           %{
             archive: if(archive, do: :miss_stored, else: :off),
             archive_arg: archive,
             entry: kernel.entry
           }}

        :raise ->
          raise ArgumentError, "simulated backend badarg"

        :throw ->
          throw(:simulated_backend_throw)

        :exit ->
          exit(:simulated_backend_exit)

        {:error, reason} ->
          {:error, reason}
      end
    end
  end

  defp sample_sig(opts \\ []) do
    with_alias? = Keyword.get(opts, :with_alias?, false)

    %KernelSig{
      args: [
        %Arg{access: :read, elem_bytes: 4, dyn_words: [0]},
        %Arg{access: :read, elem_bytes: 4, dyn_words: [0]},
        %Arg{access: :write, full_write: true, elem_bytes: 4, dyn_words: [0]}
      ],
      params_len: 4,
      alias_a: if(with_alias?, do: 0, else: nil),
      alias_b: if(with_alias?, do: 2, else: nil),
      tg_multiple: 32,
      tg_max: 256
    }
  end

  defp unique_tmp_dir(prefix) do
    dir =
      Path.join(
        System.tmp_dir!(),
        "dfm_gpu_jit_#{prefix}_#{System.unique_integer([:positive, :monotonic])}"
      )

    File.mkdir_p!(dir)
    File.chmod!(dir, 0o700)
    dir
  end

  defp metal4_test_enabled? do
    info = GPU.metal4_bridge_info()

    if System.get_env("DFM_REQUIRE_METAL4") == "1" do
      true
    else
      info.compiled == true and info.available == true and info.enabled == true
    end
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
  end

  defp raw_plan(cmds) do
    hdr =
      <<@plan_magic::unsigned-little-32, @plan_abi::unsigned-little-32,
        length(cmds)::unsigned-little-32, 0::unsigned-little-32, 0::unsigned-little-64>>

    IO.iodata_to_binary([hdr | cmds])
  end

  defp f32_bin(values), do: IO.iodata_to_binary(Enum.map(values, &<<&1::float-little-32>>))
  defp decode_f32(bin), do: for(<<v::float-little-32 <- bin>>, do: v)

  setup do
    JIT.clear_cache()
    :ok
  end

  describe "KernelSig validation and 360-byte Metal descriptor encoding" do
    test "encodes exact 360-byte DfmM4JitKernelDesc wire layout with masks and zero padding" do
      sig = sample_sig(with_alias?: true)
      assert :ok == KernelSig.validate(sig)
      assert {:ok, desc} = Metal.encode_desc(sig, 0x12345678)
      assert byte_size(desc) == 360

      <<desc_abi::unsigned-little-32, nargs::unsigned-8, params_len::unsigned-8,
        alias_a::unsigned-8, alias_b::unsigned-8, read_mask::unsigned-little-16,
        write_mask::unsigned-little-16, full_write_mask::unsigned-little-16,
        tg_multiple::unsigned-little-16, tg_max::unsigned-little-16, flags::unsigned-little-16,
        key_tag::unsigned-little-32, args_bin::binary>> = desc

      assert desc_abi == 1
      assert nargs == 3
      assert params_len == 4
      assert alias_a == 0
      assert alias_b == 2
      assert read_mask == 0b011
      assert write_mask == 0b100
      assert full_write_mask == 0b100
      assert tg_multiple == 32
      assert tg_max == 256
      assert flags == 3
      assert key_tag == 0x12345678
      assert byte_size(args_bin) == 14 * 24

      # Inspect arg 0 and arg 2
      <<a0::binary-size(24), _a1::binary-size(24), a2::binary-size(24), rest::binary>> = args_bin

      assert <<1::unsigned-little-64, 1::unsigned-8, 0::unsigned-8, 4::unsigned-8, 4::unsigned-8,
               1::unsigned-8, 0::unsigned-8, 0xFF::unsigned-8, 0xFF::unsigned-8, 0xFF::unsigned-8,
               0::size(56)>> == a0

      assert <<1::unsigned-little-64, 2::unsigned-8, 1::unsigned-8, 4::unsigned-8, 4::unsigned-8,
               1::unsigned-8, 0::unsigned-8, 0xFF::unsigned-8, 0xFF::unsigned-8, 0xFF::unsigned-8,
               0::size(56)>> == a2

      # Unused arg slots 3..13 must be strictly all-zero bytes
      assert rest == :binary.copy(<<0>>, 11 * 24)
    end

    test "rejects malformed KernelSig fields and zero key_tag" do
      sig = sample_sig()
      assert {:error, :invalid_key_tag} == Metal.encode_desc(sig, 0)
      assert {:error, :invalid_key_tag} == Metal.encode_desc(sig, 0x1_0000_0000)

      assert {:error, :invalid_arg_count} == KernelSig.validate(%{sig | args: []})
      assert {:error, :invalid_params_len} == KernelSig.validate(%{sig | params_len: 0})
      assert {:error, :invalid_params_len} == KernelSig.validate(%{sig | params_len: 6})
      assert {:error, :invalid_params_len} == KernelSig.validate(%{sig | params_len: 132})
      assert {:error, :grid_stride_required} == KernelSig.validate(%{sig | grid_stride: false})
      assert {:error, :invalid_tg_multiple} == KernelSig.validate(%{sig | tg_multiple: 16})
      assert {:error, :invalid_tg_max} == KernelSig.validate(%{sig | tg_max: 48})

      read_only = %{sig | args: [%Arg{access: :read, elem_bytes: 4, dyn_words: [0]}]}
      assert {:error, :no_writable_args} == KernelSig.validate(read_only)

      bad_dyn = %{
        sig
        | args: [%Arg{access: :write, full_write: true, elem_bytes: 4, dyn_words: [1]}]
      }

      assert {:error, :dyn_word_out_of_range} == KernelSig.validate(bad_dyn)

      bad_alias = %{
        sample_sig(with_alias?: true)
        | args: [
            %Arg{access: :read, elem_bytes: 2, dyn_words: [0]},
            %Arg{access: :read, elem_bytes: 4, dyn_words: [0]},
            %Arg{access: :write, full_write: true, elem_bytes: 4, dyn_words: [0]}
          ]
      }

      assert {:error, :alias_footprint_mismatch} == KernelSig.validate(bad_alias)
    end

    test "enforces non-zero key_tag invariant even when digest prefix is zero" do
      zero_digest = <<0::unsigned-little-32, 0xAB::unsigned-8, 0::size(216)>>
      assert Kernel.key_tag_from_digest(zero_digest) == 1

      nonzero_digest = <<0xCAFEBABE::unsigned-little-32, 0::size(224)>>
      assert Kernel.key_tag_from_digest(nonzero_digest) == 0xCAFEBABE
    end

    test "toolchain_id and archive_key reflect device/OS/toolchain metadata" do
      info1 = %{
        bridge_abi: 2,
        jit_lang: 410,
        device_name: "Mock GPU A",
        gpu_arch: "applegpu_g17",
        os_build: "26B100"
      }

      info2 = %{info1 | os_build: "26B101"}
      info3 = %{info1 | jit_lang: 400}
      info_sv0 = Map.put(info1, :shader_validation, false)
      info_sv1 = Map.put(info1, :shader_validation, true)

      t1 = Metal.toolchain_id(info1)
      t2 = Metal.toolchain_id(info2)
      t3 = Metal.toolchain_id(info3)
      t_sv0 = Metal.toolchain_id(info_sv0)
      t_sv1 = Metal.toolchain_id(info_sv1)

      assert t1 != t2
      assert t1 != t3
      assert t_sv0 != t_sv1
      assert t_sv0 =~ "shader_validation=1:0"
      assert t_sv1 =~ "shader_validation=1:1"
      assert t1 =~ "math=4:safe"
      assert t1 =~ "fp=7:precise"

      {:ok, kernel} =
        Metal.build_kernel(%{
          source: @axpy_msl,
          entry: "dfm_jit_axpy_f32",
          entry_inplace: "dfm_jit_axpy_f32_inplace",
          sig: sample_sig(with_alias?: true)
        })

      assert byte_size(kernel.key) == 64
      assert kernel.key_tag >= 1 and kernel.key_tag <= 0xFFFFFFFF
      assert byte_size(kernel.desc_bin) == 360

      k1 = JIT.archive_key(t1, kernel)
      k2 = JIT.archive_key(t2, kernel)
      assert byte_size(k1) == 64
      assert k1 != k2
    end
  end

  describe "IR construction and cache_dir permissions" do
    test "constructs backend-neutral IR for supported stage kinds" do
      fe_stage =
        {:fused_elem,
         %{
           id: 1,
           inputs: [10],
           out_node: 20,
           out_nodes: [20],
           shape: {16},
           size: 16,
           type: {:f, 32},
           nodes: [%{id: 20, op: :negate, args: [10], type: {:f, 32}, shape: {16}}]
         }}

      assert {:ok, %IR{kind: :fused_elem, inputs: [10], outputs: [20], donations: [{10, 20}]}} =
               IR.from_stage(fe_stage, %{}, %{donations: [{10, 20}, {99, 88}]})

      se_stage =
        {:split_elem,
         %{
           id: 2,
           src: 1,
           src_last: 8,
           dst_last: 4,
           slice_inputs: %{2 => 0, 3 => 4},
           extra_inputs: [4],
           out_node: 5,
           out_nodes: [5],
           shape: {2, 4},
           size: 8,
           type: {:f, 32},
           nodes: []
         }}

      assert {:ok, %IR{kind: :split_elem, inputs: [1, 4], outputs: [5]}} =
               IR.from_stage(se_stage, %{}, %{})

      fe_no_single =
        {:fused_elem, Map.delete(elem(fe_stage, 1), :out_node)}

      se_no_single =
        {:split_elem, Map.delete(elem(se_stage, 1), :out_node)}

      assert {:ok, %IR{kind: :fused_elem, outputs: [20]}} = IR.from_stage(fe_no_single, %{}, %{})
      assert {:ok, %IR{kind: :split_elem, outputs: [5]}} = IR.from_stage(se_no_single, %{}, %{})

      assert {:unsupported, {:unsupported_stage_kind, :unknown_op}} =
               IR.from_stage({:unknown_op, %{}}, %{}, %{})
    end

    test "creates private 0700 cache directory under configured cache root" do
      tmp = unique_tmp_dir("perm")

      try do
        dir = JIT.cache_dir(:metal, cache_dir: tmp)
        assert dir == Path.join([tmp, "gpu_jit", "metal"])
        assert File.dir?(dir)
        stat = File.lstat!(dir)
        assert (stat.mode &&& 0o777) == 0o700
      after
        File.rm_rf!(tmp)
      end
    end
  end

  describe "L1 ETS cache, single-flight deduplication, negative caching, and cache clearing" do
    test "deduplicates first-use kernels, hits L1 ETS, and preserves held refs after clear_cache" do
      counter = :atomics.new(1, signed: false)
      ctx = %{counter: counter, mode: :ok}

      {:ok, k1} =
        JIT.lower(
          {:raw, %{source: "k1", entry: "e1", sig: sample_sig()}},
          %{},
          %{backend_module: MockBackend}
        )

      {:ok, k2} =
        JIT.lower(
          {:raw, %{source: "k2", entry: "e2", sig: sample_sig()}},
          %{},
          %{backend_module: MockBackend}
        )

      # Deduplicated in first-use order: [k1, k2, k1] -> [ref1, ref2]
      assert {:ok, [ref1, ref2], [m1, m2]} =
               JIT.load_all([k1, k2, k1], ctx,
                 backend_module: MockBackend,
                 device_info: %{gpu_arch: "v1"},
                 disk_cache: false
               )

      assert :atomics.get(counter, 1) == 2
      assert m1.l1_hit == false
      assert m2.l1_hit == false
      assert m1.entry == "e1"
      assert m2.entry == "e2"

      # Second call hits L1 ETS with zero extra compiles
      assert {:ok, [^ref1, ^ref2], [h1, h2]} =
               JIT.load_all([k1, k2], ctx,
                 backend_module: MockBackend,
                 device_info: %{gpu_arch: "v1"},
                 disk_cache: false
               )

      assert :atomics.get(counter, 1) == 2
      assert h1.l1_hit == true
      assert h2.l1_hit == true

      # Clearing cache forces recompile on next load while previously held refs remain distinct
      assert :ok == JIT.clear_cache()

      assert {:ok, [ref1_new], [m1_new]} =
               JIT.load_all([k1], ctx,
                 backend_module: MockBackend,
                 device_info: %{gpu_arch: "v1"},
                 disk_cache: false
               )

      assert :atomics.get(counter, 1) == 3
      assert m1_new.l1_hit == false
      assert ref1_new != ref1
    end

    test "serializes concurrent callers via Coordinator single-flight" do
      counter = :atomics.new(1, signed: false)
      ctx = %{counter: counter, mode: :ok, delay_ms: 40}

      {:ok, k} =
        JIT.lower(
          {:raw, %{source: "sf_kernel", entry: "sf_entry", sig: sample_sig()}},
          %{},
          %{backend_module: MockBackend}
        )

      tasks =
        for _ <- 1..16 do
          Task.async(fn ->
            JIT.load_all([k], ctx,
              backend_module: MockBackend,
              device_info: %{gpu_arch: "sf"},
              disk_cache: false
            )
          end)
        end

      results = Enum.map(tasks, &Task.await(&1, 10_000))
      refs = Enum.map(results, fn {:ok, [ref], _metas} -> ref end)

      assert :atomics.get(counter, 1) == 1
      assert length(Enum.uniq(refs)) == 1
    end

    test "negatively caches compile errors under :auto and raises under gpu_jit: true" do
      counter = :atomics.new(1, signed: false)
      ctx = %{counter: counter, mode: {:error, {:compile, "syntax error"}}}

      {:ok, bad_k} =
        JIT.lower(
          {:raw, %{source: "broken", entry: "bad", sig: sample_sig()}},
          %{},
          %{backend_module: MockBackend}
        )

      assert {:error, {:compile, "syntax error"}} ==
               JIT.load_all([bad_k], ctx,
                 backend_module: MockBackend,
                 device_info: %{gpu_arch: "neg"},
                 disk_cache: false,
                 gpu_jit: :auto
               )

      assert :atomics.get(counter, 1) == 1

      # Second call under :auto returns negatively cached error without recompiling
      assert {:error, {:compile, "syntax error"}} ==
               JIT.load_all([bad_k], ctx,
                 backend_module: MockBackend,
                 device_info: %{gpu_arch: "neg"},
                 disk_cache: false,
                 gpu_jit: :auto
               )

      assert :atomics.get(counter, 1) == 1

      # Under gpu_jit: true, cached :auto error is ignored and backend is retried (raises if still failing)
      assert_raise RuntimeError, ~r/GPU JIT compilation failed: syntax error/, fn ->
        JIT.load_all([bad_k], ctx,
          backend_module: MockBackend,
          device_info: %{gpu_arch: "neg"},
          disk_cache: false,
          gpu_jit: true
        )
      end

      assert :atomics.get(counter, 1) == 2

      # If backend recovers, gpu_jit: true succeeds and replaces the cached :auto error
      ok_ctx = %{counter: counter, mode: :ok}

      assert {:ok, [ref], [meta]} =
               JIT.load_all([bad_k], ok_ctx,
                 backend_module: MockBackend,
                 device_info: %{gpu_arch: "neg"},
                 disk_cache: false,
                 gpu_jit: true
               )

      assert is_reference(ref)
      assert meta.l1_hit == false
      assert :atomics.get(counter, 1) == 3
    end

    test "never negatively caches transient errors, rescues backend exceptions, and rejects NUL bytes" do
      # 1. NUL bytes rejected at Metal.build_kernel/1
      assert {:unsupported, :nul_byte_in_source} ==
               Metal.build_kernel(%{
                 source: <<"kernel void k() {}", 0>>,
                 entry: "k",
                 sig: sample_sig()
               })

      assert {:unsupported, :nul_byte_in_entry} ==
               Metal.build_kernel(%{
                 source: "kernel void k() {}",
                 entry: <<"k", 0>>,
                 sig: sample_sig()
               })

      assert {:unsupported, :nul_byte_in_entry_inplace} ==
               Metal.build_kernel(%{
                 source: "kernel void k() {}",
                 entry: "k",
                 entry_inplace: <<"k_ip", 0>>,
                 sig: sample_sig(with_alias?: true)
               })

      # 2. Transient errors (OOM / resource / non-compile) are NOT negatively cached
      counter = :atomics.new(1, signed: false)
      trans_ctx = %{counter: counter, mode: {:error, "out of memory"}}

      {:ok, tk} =
        JIT.lower(
          {:raw, %{source: "transient", entry: "t_entry", sig: sample_sig()}},
          %{},
          %{backend_module: MockBackend}
        )

      assert {:error, "out of memory"} ==
               JIT.load_all([tk], trans_ctx,
                 backend_module: MockBackend,
                 device_info: %{gpu_arch: "trans"},
                 disk_cache: false,
                 gpu_jit: :auto
               )

      assert {:error, "out of memory"} ==
               JIT.load_all([tk], trans_ctx,
                 backend_module: MockBackend,
                 device_info: %{gpu_arch: "trans"},
                 disk_cache: false,
                 gpu_jit: :auto
               )

      assert :atomics.get(counter, 1) == 2

      # 3. Backend exceptions are rescued under :auto (never crashing caller) and not cached
      ex_counter = :atomics.new(1, signed: false)
      ex_ctx = %{counter: ex_counter, mode: :raise}

      {:ok, ek} =
        JIT.lower(
          {:raw, %{source: "raises", entry: "e_entry", sig: sample_sig()}},
          %{},
          %{backend_module: MockBackend}
        )

      for _ <- 1..2 do
        assert {:error, {:exception, %ArgumentError{message: "simulated backend badarg"}}} =
                 JIT.load_all([ek], ex_ctx,
                   backend_module: MockBackend,
                   device_info: %{gpu_arch: "ex"},
                   disk_cache: false,
                   gpu_jit: :auto
                 )
      end

      assert :atomics.get(ex_counter, 1) == 2

      assert_raise RuntimeError, ~r/simulated backend badarg/, fn ->
        JIT.load_all([ek], ex_ctx,
          backend_module: MockBackend,
          device_info: %{gpu_arch: "ex"},
          disk_cache: false,
          gpu_jit: true
        )
      end

      assert :atomics.get(ex_counter, 1) == 3

      # 4. Backend throws and exits are caught cleanly under :auto (single + async_stream) and not cached
      for {mode, expected_err, msg_re} <- [
            {:throw, {:throw, :simulated_backend_throw}, ~r/simulated_backend_throw/},
            {:exit, {:exit, :simulated_backend_exit}, ~r/simulated_backend_exit/}
          ] do
        c_cnt = :atomics.new(1, signed: false)
        c_ctx = %{counter: c_cnt, mode: mode}

        {:ok, ck1} =
          JIT.lower(
            {:raw, %{source: "catch_#{mode}_1", entry: "c_e1", sig: sample_sig()}},
            %{},
            %{backend_module: MockBackend}
          )

        {:ok, ck2} =
          JIT.lower(
            {:raw, %{source: "catch_#{mode}_2", entry: "c_e2", sig: sample_sig()}},
            %{},
            %{backend_module: MockBackend}
          )

        for _ <- 1..2 do
          assert {:error, ^expected_err} =
                   JIT.load_all([ck1, ck2], c_ctx,
                     backend_module: MockBackend,
                     device_info: %{gpu_arch: "catch_#{mode}"},
                     disk_cache: false,
                     gpu_jit: :auto
                   )
        end

        assert :atomics.get(c_cnt, 1) == 4

        assert_raise RuntimeError, msg_re, fn ->
          JIT.load_all([ck1], c_ctx,
            backend_module: MockBackend,
            device_info: %{gpu_arch: "catch_#{mode}"},
            disk_cache: false,
            gpu_jit: true
          )
        end

        assert :atomics.get(c_cnt, 1) == 5
      end
    end

    test "force: true passes nil read archive path while allowing atomic store overwrite" do
      tmp = unique_tmp_dir("force")

      try do
        counter = :atomics.new(1, signed: false)
        ctx = %{counter: counter, mode: :ok}

        {:ok, fk} =
          JIT.lower(
            {:raw, %{source: "force_src", entry: "force_e", sig: sample_sig()}},
            %{},
            %{backend_module: MockBackend}
          )

        assert {:ok, [_r1], [m1]} =
                 JIT.load_all([fk], ctx,
                   backend_module: MockBackend,
                   device_info: %{gpu_arch: "frc"},
                   cache_dir: tmp,
                   disk_cache: true
                 )

        assert {final_p, _tmp_p} = m1.archive_arg
        assert is_binary(final_p)

        assert {:ok, [_r2], [m2]} =
                 JIT.load_all([fk], ctx,
                   backend_module: MockBackend,
                   device_info: %{gpu_arch: "frc"},
                   cache_dir: tmp,
                   disk_cache: true,
                   force: true
                 )

        assert {nil, ^final_p, tmp_p2} = m2.archive_arg
        assert is_binary(tmp_p2)
        assert :atomics.get(counter, 1) == 2
      after
        File.rm_rf!(tmp)
      end
    end

    test "clear_cache/0 epoch isolates post-clear callers from in-flight pre-clear compiles" do
      parent = self()
      counter = :atomics.new(1, signed: false)

      {:ok, ek} =
        JIT.lower(
          {:raw, %{source: "epoch_src", entry: "epoch_e", sig: sample_sig()}},
          %{},
          %{backend_module: MockBackend}
        )

      slow_ctx = %{
        counter: counter,
        mode: :ok,
        on_start: fn _arch ->
          send(parent, {:started, self()})

          receive do
            :continue -> :ok
          after
            5_000 -> :ok
          end
        end
      }

      task =
        Task.async(fn ->
          JIT.load_all([ek], slow_ctx,
            backend_module: MockBackend,
            device_info: %{gpu_arch: "epoch"},
            disk_cache: false
          )
        end)

      worker_pid =
        receive do
          {:started, pid} -> pid
        after
          5_000 -> flunk("in-flight compile did not start")
        end

      # Clear cache while pre-clear compile is still in flight
      assert :ok == JIT.clear_cache()

      # Release pre-clear worker and wait for it to finish
      send(worker_pid, :continue)
      assert {:ok, [ref_old], _} = Task.await(task, 5_000)

      # Post-clear caller MUST NOT observe ref_old from the stale pre-clear epoch!
      fast_ctx = %{counter: counter, mode: :ok}

      assert {:ok, [ref_new], [meta_new]} =
               JIT.load_all([ek], fast_ctx,
                 backend_module: MockBackend,
                 device_info: %{gpu_arch: "epoch"},
                 disk_cache: false
               )

      assert meta_new.l1_hit == false
      assert ref_new != ref_old
      assert :atomics.get(counter, 1) == 2

      # Top-level DarkFlameMaster.clear_cache/0 also bumps the JIT epoch for in-flight compiles
      {:ok, ek2} =
        JIT.lower(
          {:raw, %{source: "top_epoch_src", entry: "top_epoch_e", sig: sample_sig()}},
          %{},
          %{backend_module: MockBackend}
        )

      task2 =
        Task.async(fn ->
          JIT.load_all([ek2], slow_ctx,
            backend_module: MockBackend,
            device_info: %{gpu_arch: "top_epoch"},
            disk_cache: false
          )
        end)

      worker_pid2 =
        receive do
          {:started, pid} -> pid
        after
          5_000 -> flunk("top-level in-flight compile did not start")
        end

      assert :ok == DarkFlameMaster.clear_cache()
      send(worker_pid2, :continue)
      assert {:ok, [ref_old2], _} = Task.await(task2, 5_000)

      assert {:ok, [ref_new2], [meta_new2]} =
               JIT.load_all([ek2], fast_ctx,
                 backend_module: MockBackend,
                 device_info: %{gpu_arch: "top_epoch"},
                 disk_cache: false
               )

      assert meta_new2.l1_hit == false
      assert ref_new2 != ref_old2
      assert :atomics.get(counter, 1) == 4
    end
  end

  describe "real Metal backend cold compile, L1 hit, archive reload, and cache clear safety" do
    @tag :gpu
    test "compiles via GPU.JIT, hits L1 and on-disk archive, and keeps held refs executable after clear_cache" do
      if metal4_test_enabled?() do
        {:ok, ctx} = GPU.context()
        info = GPU.metal4_bridge_info()
        assert info.jit_ok == true

        tmp = unique_tmp_dir("metal")
        shader_validation? = info.shader_validation == true

        try do
          {:ok, kernel} =
            JIT.lower(
              {:raw,
               %{
                 source: @axpy_msl,
                 entry: "dfm_jit_axpy_f32",
                 entry_inplace: "dfm_jit_axpy_f32_inplace",
                 sig: sample_sig(with_alias?: true)
               }}
            )

          # 1. Cold compile -> writes archive in 0700 cache dir (or :off under shader validation)
          assert {:ok, [ref_cold], [meta_cold]} =
                   JIT.load_all([kernel], ctx, cache_dir: tmp, gpu_jit: true)

          assert is_reference(ref_cold)
          assert meta_cold.l1_hit == false
          archive_dir = JIT.cache_dir(:metal, cache_dir: tmp, ensure: false)
          archive_path = Path.join(archive_dir, "#{meta_cold.archive_key}.metallib.bin")

          if shader_validation? do
            assert meta_cold.archive == :off
            refute File.exists?(archive_path)
          else
            assert meta_cold.archive == :miss_stored
            assert File.exists?(archive_path)
          end

          # 2. L1 ETS hit (zero recompilation)
          info_before_l1 = GPU.metal4_bridge_info()

          assert {:ok, [^ref_cold], [meta_l1]} =
                   JIT.load_all([kernel], ctx, cache_dir: tmp, gpu_jit: true)

          assert meta_l1.l1_hit == true
          info_after_l1 = GPU.metal4_bridge_info()
          assert info_after_l1.jit_compile_count == info_before_l1.jit_compile_count

          # 3. Clear L1 ETS cache; previously held ref_cold must still execute cleanly
          assert :ok == JIT.clear_cache()

          n = 256
          nbytes = n * 4
          a_vals = Enum.map(0..(n - 1), fn i -> i * 0.25 - 4.0 end)
          b_vals = Enum.map(0..(n - 1), fn i -> i * 0.5 + 1.0 end)
          expected = Enum.zip_with(a_vals, b_vals, fn a, b -> a * 2.0 + b end)

          cmd =
            raw_jit_cmd(
              0,
              kernel.key_tag,
              true,
              0,
              2,
              {1, 1, 1},
              {256, 1, 1},
              [
                raw_arg(@space_in, @arg_read, 0, 0, nbytes),
                raw_arg(@space_in, @arg_read, 1, 0, nbytes),
                raw_arg(@space_out, @arg_write, 0, 0, nbytes)
              ],
              <<n::unsigned-little-32>>
            )

          plan = raw_plan([cmd])

          assert {:ok, [out_bin]} =
                   GPU.exec_metal4(
                     ctx,
                     plan,
                     [f32_bin(a_vals), f32_bin(b_vals)],
                     [nbytes],
                     0,
                     :host,
                     [],
                     0,
                     [ref_cold]
                   )

          assert decode_f32(out_bin) == expected

          # 4. Warm reload from on-disk MTLBinaryArchive after L1 clear
          assert {:ok, [ref_warm], [meta_warm]} =
                   JIT.load_all([kernel], ctx, cache_dir: tmp, gpu_jit: true)

          assert meta_warm.l1_hit == false

          if shader_validation? do
            assert meta_warm.archive == :off
          else
            assert meta_warm.archive == :hit

            # force: true bypasses on-disk archive lookup and atomically overwrites
            assert {:ok, [_ref_forced], [meta_forced]} =
                     JIT.load_all([kernel], ctx, cache_dir: tmp, gpu_jit: true, force: true)

            assert meta_forced.l1_hit == false
            assert meta_forced.archive == :miss_stored
          end

          # Execute warm ref in-place (donating a -> out)
          {:ok, a_gpu} = GPU.from_binary(f32_bin(a_vals))
          {:ok, b_gpu} = GPU.from_binary(f32_bin(b_vals))

          assert {:ok, [out_gpu]} =
                   GPU.exec_metal4(ctx, plan, [a_gpu, b_gpu], [nbytes], 0, :device, [0], 0, [
                     ref_warm
                   ])

          assert {:ok, inpl_bin} = GPU.to_binary(out_gpu)
          assert decode_f32(inpl_bin) == expected
        after
          JIT.clear_cache()
          File.rm_rf!(tmp)
        end
      end
    end
  end
end
