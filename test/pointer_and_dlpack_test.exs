defmodule DarkFlameMaster.PointerAndDLPackTest do
  use DarkFlameMaster.Case, async: false

  import Nx.Defn
  import DarkFlameMaster.Sigil

  alias DarkFlameMaster.{Backend, DLPack, GPU, NIF}

  @gpu_backend {Backend, device: :gpu, device_id: 0}
  @cpu_backend {Backend, device: :cpu}

  defn inplace_scale_gpu(x) do
    DarkFlameMaster.mojo_kernel(
      [x],
      name: "ptr_inplace_scale_gpu",
      gpu: ~MOJO"""
      def ptr_inplace_scale_gpu(
          x: Pointer[Float32, ImmAnyOrigin],
          dst: Pointer[Float32, MutAnyOrigin],
      ):
          var i = Int(block_dim.x * block_idx.x + thread_idx.x)
          if i < 4096:
              dst[unsafe_offset=i] = x[unsafe_offset=i] * Float32(3.0) + Float32(1.0)
      """g,
      grid_dim: {16, 1, 1},
      block_dim: {256, 1, 1},
      output: Nx.template({4096}, :f32),
      in_place: true
    )
  end

  defn slow_chain_add(x) do
    x
    |> Nx.add(1.0)
    |> Nx.multiply(1.5)
    |> Nx.add(2.0)
  end

  defp gc_and_sync do
    :erlang.garbage_collect()
    :ok = GPU.sync()
    :erlang.garbage_collect()
    :ok = GPU.sync()
  end

  defp compile_c_dlpack_interop_lib! do
    dir =
      Path.join(System.tmp_dir!(), "dfm_dlpack_c_interop_#{System.unique_integer([:positive])}")

    File.mkdir_p!(dir)
    c_path = Path.join(dir, "dlpack_interop.c")
    ext = if match?({:unix, :darwin}, :os.type()), do: ".dylib", else: ".so"
    so_path = Path.join(dir, "libdlpack_interop#{ext}")

    c_src = """
    #include <stdint.h>
    #include <stdlib.h>
    #include <string.h>
    #include <stdatomic.h>
    #include <unistd.h>

    typedef struct { int32_t device_type; int32_t device_id; } DLDevice;
    typedef struct { uint8_t code; uint8_t bits; uint16_t lanes; } DLDataType;
    typedef struct {
        void *data;
        DLDevice device;
        int32_t ndim;
        DLDataType dtype;
        int64_t *shape;
        int64_t *strides;
        uint64_t byte_offset;
    } DLTensor;
    typedef struct DLManagedTensor {
        DLTensor dl_tensor;
        void *manager_ctx;
        void (*deleter)(struct DLManagedTensor *self);
    } DLManagedTensor;
    typedef struct { uint32_t major; uint32_t minor; } DLPackVersion;
    typedef struct DLManagedTensorVersioned {
        DLPackVersion version;
        void *manager_ctx;
        void (*deleter)(struct DLManagedTensorVersioned *self);
        uint64_t flags;
        DLTensor dl_tensor;
    } DLManagedTensorVersioned;

    static _Atomic int64_t g_c_deleter_calls = 0;

    typedef struct {
        DLManagedTensor m;
        int64_t shape[4];
        int64_t strides[4];
        void *raw_buf;
    } CProducerV0;

    typedef struct {
        DLManagedTensorVersioned m;
        int64_t shape[2];
        int64_t strides[2];
        void *raw_buf;
    } CProducerV1;

    static void c_deleter_v0(DLManagedTensor *self) {
        CProducerV0 *p = (CProducerV0 *)self;
        atomic_fetch_add_explicit(&g_c_deleter_calls, 1, memory_order_acq_rel);
        free(p->raw_buf);
        free(p);
    }

    static void c_deleter_v1(DLManagedTensorVersioned *self) {
        CProducerV1 *p = (CProducerV1 *)self;
        atomic_fetch_add_explicit(&g_c_deleter_calls, 1, memory_order_acq_rel);
        free(p->raw_buf);
        free(p);
    }

    /* Consume a DFM-exported DLManagedTensor (v0.8): verify ABI fields, read floats, call deleter! */
    int32_t c_consume_v0(const uint64_t *inputs, const uint64_t *outputs) {
        const uint64_t *in_u64 = (const uint64_t *)(uintptr_t)inputs[0];
        uint64_t *out_u64 = (uint64_t *)(uintptr_t)outputs[0];
        DLManagedTensor *dlm = (DLManagedTensor *)(uintptr_t)in_u64[0];
        if (!dlm) return -1;
        out_u64[0] = (uint64_t)(uintptr_t)dlm->dl_tensor.data;
        out_u64[1] = (uint64_t)(uint32_t)dlm->dl_tensor.device.device_type;
        out_u64[2] = (uint64_t)(uint32_t)dlm->dl_tensor.ndim;
        out_u64[3] = (uint64_t)dlm->dl_tensor.dtype.code;
        out_u64[4] = (uint64_t)dlm->dl_tensor.dtype.bits;
        out_u64[5] = (dlm->dl_tensor.ndim > 0 && dlm->dl_tensor.shape) ? (uint64_t)dlm->dl_tensor.shape[0] : 0;
        const float *f = (const float *)dlm->dl_tensor.data;
        float sum = 0.0f;
        if (f && dlm->dl_tensor.ndim == 1 && dlm->dl_tensor.shape) {
            for (int64_t i = 0; i < dlm->dl_tensor.shape[0]; i++) sum += f[i];
        }
        uint32_t bits = 0;
        memcpy(&bits, &sum, sizeof(bits));
        out_u64[6] = (uint64_t)bits;
        if (dlm->deleter) dlm->deleter(dlm);
        return 0;
    }

    /* Consume a DFM-exported DLManagedTensorVersioned (v1.0) */
    int32_t c_consume_v1(const uint64_t *inputs, const uint64_t *outputs) {
        const uint64_t *in_u64 = (const uint64_t *)(uintptr_t)inputs[0];
        uint64_t *out_u64 = (uint64_t *)(uintptr_t)outputs[0];
        DLManagedTensorVersioned *dlm = (DLManagedTensorVersioned *)(uintptr_t)in_u64[0];
        if (!dlm) return -1;
        out_u64[0] = (uint64_t)dlm->version.major;
        out_u64[1] = (uint64_t)dlm->version.minor;
        out_u64[2] = dlm->flags;
        out_u64[3] = (uint64_t)(uintptr_t)dlm->dl_tensor.data;
        out_u64[4] = (uint64_t)dlm->dl_tensor.dtype.code;
        out_u64[5] = (uint64_t)dlm->dl_tensor.dtype.bits;
        if (dlm->deleter) dlm->deleter(dlm);
        return 0;
    }

    /*
     * Produce a 16 KiB page-aligned C DLManagedTensor:
     *   0 = contig v0 (4096 f32)
     *   1 = strided 3x2 transpose (strides [1, 3])
     *   2 = byte_offset=16, contig 4 f32
     *   3 = v1 contig (4096 f32)
     *   4 = invalid kDLMetal (8)
     *   5 = negative stride reversed 4 f32
     *   6 = strided {1, 2, 3, 1} with INT64_MAX/INT64_MIN singleton strides
     *   7 = 0-stride broadcast {3, 4} (strides [0, 1])
     *   8 = overflowing stride INT64_MAX on shape {2, 2} (must be rejected)
     *   9 = unaligned contig kDLCPU (byte_offset=16, 1024 f32)
     *  10 = strided 64 KiB {2, 8192} (strides [1, 2]) for GPU OOM rollback test
     */
    int32_t c_produce(const uint64_t *inputs, const uint64_t *outputs) {
        const uint64_t *in_u64 = (const uint64_t *)(uintptr_t)inputs[0];
        uint64_t *out_u64 = (uint64_t *)(uintptr_t)outputs[0];
        uint64_t mode = in_u64[0];
        long sys_pg = sysconf(_SC_PAGESIZE);
        size_t align = (sys_pg > 16384) ? (size_t)sys_pg : 16384u;
        if (mode == 3) {
            CProducerV1 *p = (CProducerV1 *)calloc(1, sizeof(CProducerV1));
            if (posix_memalign(&p->raw_buf, align, align) != 0) return -1;
            float *f = (float *)p->raw_buf;
            for (int i = 0; i < 4096; i++) f[i] = (float)(i + 1) * 0.5f;
            p->shape[0] = 4096;
            p->strides[0] = 1;
            p->m.version.major = 1;
            p->m.version.minor = 0;
            p->m.flags = 1;
            p->m.deleter = c_deleter_v1;
            p->m.dl_tensor.data = p->raw_buf;
            p->m.dl_tensor.device.device_type = 1;
            p->m.dl_tensor.device.device_id = 0;
            p->m.dl_tensor.ndim = 1;
            p->m.dl_tensor.dtype.code = 2;
            p->m.dl_tensor.dtype.bits = 32;
            p->m.dl_tensor.dtype.lanes = 1;
            p->m.dl_tensor.shape = p->shape;
            p->m.dl_tensor.strides = p->strides;
            out_u64[0] = (uint64_t)(uintptr_t)&p->m;
            out_u64[1] = (uint64_t)(uintptr_t)p->raw_buf;
            return 0;
        }
        CProducerV0 *p = (CProducerV0 *)calloc(1, sizeof(CProducerV0));
        size_t alloc_sz = (mode == 10) ? (align > 65536u ? align : 65536u) : align;
        if (posix_memalign(&p->raw_buf, align, alloc_sz) != 0) return -1;
        float *f = (float *)p->raw_buf;
        if (mode == 0) {
            for (int i = 0; i < 4096; i++) f[i] = (float)i * 2.0f + 1.0f;
            p->shape[0] = 4096; p->strides[0] = 1;
            p->m.dl_tensor.ndim = 1;
            p->m.dl_tensor.device.device_type = 1;
        } else if (mode == 1) {
            /* [1,2,3; 4,5,6] transposed to 3x2 with strides [1, 3] */
            f[0] = 1.0f; f[1] = 2.0f; f[2] = 3.0f;
            f[3] = 4.0f; f[4] = 5.0f; f[5] = 6.0f;
            p->shape[0] = 3; p->shape[1] = 2;
            p->strides[0] = 1; p->strides[1] = 3;
            p->m.dl_tensor.ndim = 2;
            p->m.dl_tensor.device.device_type = 1;
        } else if (mode == 2) {
            /* byte_offset = 16 bytes (4 floats), contiguous 4 floats [10, 20, 30, 40] */
            f[4] = 10.0f; f[5] = 20.0f; f[6] = 30.0f; f[7] = 40.0f;
            p->shape[0] = 4; p->strides[0] = 1;
            p->m.dl_tensor.ndim = 1;
            p->m.dl_tensor.byte_offset = 16;
            p->m.dl_tensor.device.device_type = 1;
        } else if (mode == 4) {
            /* Invalid kDLMetal (8) */
            p->shape[0] = 4; p->strides[0] = 1;
            p->m.dl_tensor.ndim = 1;
            p->m.dl_tensor.device.device_type = 8;
        } else if (mode == 5) {
            /* Negative stride: reversed [40, 30, 20, 10] */
            f[0] = 10.0f; f[1] = 20.0f; f[2] = 30.0f; f[3] = 40.0f;
            p->shape[0] = 4; p->strides[0] = -1;
            p->m.dl_tensor.ndim = 1;
            p->m.dl_tensor.byte_offset = 12;
            p->m.dl_tensor.device.device_type = 1;
        } else if (mode == 6) {
            /* Size-1 dims with extreme INT64_MAX/INT64_MIN strides wrapping 2x3 transposed */
            for (int i = 0; i < 6; i++) f[i] = (float)(i + 1);
            p->shape[0] = 1; p->shape[1] = 2; p->shape[2] = 3; p->shape[3] = 1;
            p->strides[0] = INT64_MAX; p->strides[1] = 1; p->strides[2] = 2; p->strides[3] = INT64_MIN;
            p->m.dl_tensor.ndim = 4;
            p->m.dl_tensor.device.device_type = 1;
        } else if (mode == 7) {
            /* 0-stride broadcast: {3, 4} repeating [10, 20, 30, 40] */
            f[0] = 10.0f; f[1] = 20.0f; f[2] = 30.0f; f[3] = 40.0f;
            p->shape[0] = 3; p->shape[1] = 4;
            p->strides[0] = 0; p->strides[1] = 1;
            p->m.dl_tensor.ndim = 2;
            p->m.dl_tensor.device.device_type = 1;
        } else if (mode == 8) {
            /* Overflowing stride on non-singleton dimension -> must be rejected cleanly */
            p->shape[0] = 2; p->shape[1] = 2;
            p->strides[0] = INT64_MAX; p->strides[1] = 1;
            p->m.dl_tensor.ndim = 2;
            p->m.dl_tensor.device.device_type = 1;
        } else if (mode == 9) {
            /* Unaligned kDLCPU: byte_offset=16, 1024 floats starting at f[4] */
            for (int i = 0; i < 1024; i++) f[i + 4] = (float)(i + 100);
            p->shape[0] = 1024; p->strides[0] = 1;
            p->m.dl_tensor.ndim = 1;
            p->m.dl_tensor.byte_offset = 16;
            p->m.dl_tensor.device.device_type = 1;
        } else if (mode == 10) {
            /* 64 KiB strided {2, 8192} with strides [1, 2] */
            for (int i = 0; i < 16384; i++) f[i] = (float)i;
            p->shape[0] = 2; p->shape[1] = 8192;
            p->strides[0] = 1; p->strides[1] = 2;
            p->m.dl_tensor.ndim = 2;
            p->m.dl_tensor.device.device_type = 1;
        }
        p->m.dl_tensor.data = p->raw_buf;
        p->m.dl_tensor.device.device_id = 0;
        p->m.dl_tensor.dtype.code = 2;
        p->m.dl_tensor.dtype.bits = 32;
        p->m.dl_tensor.dtype.lanes = 1;
        p->m.dl_tensor.shape = p->shape;
        p->m.dl_tensor.strides = p->strides;
        p->m.deleter = c_deleter_v0;
        out_u64[0] = (uint64_t)(uintptr_t)&p->m;
        out_u64[1] = (uint64_t)(uintptr_t)p->raw_buf;
        return 0;
    }

    int32_t c_free_v0(const uint64_t *inputs, const uint64_t *outputs) {
        (void)outputs;
        const uint64_t *in_u64 = (const uint64_t *)(uintptr_t)inputs[0];
        DLManagedTensor *dlm = (DLManagedTensor *)(uintptr_t)in_u64[0];
        if (dlm && dlm->deleter) dlm->deleter(dlm);
        return 0;
    }

    int32_t c_get_deleter_count(const uint64_t *inputs, const uint64_t *outputs) {
        (void)inputs;
        int64_t *out_i64 = (int64_t *)(uintptr_t)outputs[0];
        out_i64[0] = atomic_load_explicit(&g_c_deleter_calls, memory_order_acquire);
        return 0;
    }

    int32_t c_reset_deleter_count(const uint64_t *inputs, const uint64_t *outputs) {
        (void)inputs; (void)outputs;
        atomic_store_explicit(&g_c_deleter_calls, 0, memory_order_release);
        return 0;
    }
    """

    File.write!(c_path, c_src)

    cc_flags =
      if match?({:unix, :darwin}, :os.type()) do
        ["-std=gnu11", "-O2", "-dynamiclib", "-fPIC", "-o", so_path, c_path]
      else
        ["-std=gnu11", "-O2", "-shared", "-fPIC", "-o", so_path, c_path]
      end

    {out, 0} = System.cmd("cc", cc_flags, stderr_to_stdout: true)
    _ = out
    {dir, so_path}
  end

  defp call_c_raw(kref, input_bin, out_bytes) do
    {:ok, [out_bin]} = NIF.cpu_invoke(nil, kref, [input_bin], [out_bytes], {}, 0, 1, nil)
    out_bin
  end

  describe "Nx.to_pointer/2 and Nx.from_pointer/5 error contracts (CPU & invalid opts)" do
    test "CPU backend rejects to_pointer/2 and from_pointer/5 clearly guiding to DLPack" do
      t = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32, backend: @cpu_backend)

      assert_raise ArgumentError, ~r/to_pointer.*DLPack\.to_dlpack/, fn ->
        Nx.to_pointer(t)
      end

      ptr = %Nx.Pointer{kind: :local, address: 0x10000, data_size: 16}

      assert_raise ArgumentError, ~r/from_pointer.*DLPack\.from_dlpack/, fn ->
        Nx.from_pointer(@cpu_backend, ptr, :f32, {4})
      end
    end

    test "rejects :ipc mode on to_pointer and kind: :ipc on from_pointer" do
      t_cpu = Nx.tensor([1.0, 2.0], type: :f32, backend: @cpu_backend)

      assert_raise ArgumentError, ~r/mode: :local/, fn ->
        Nx.to_pointer(t_cpu, mode: :ipc)
      end

      ipc_ptr = %Nx.Pointer{kind: :ipc, handle: "ipc-handle", data_size: 16}

      assert_raise ArgumentError, ~r/kind: :local/, fn ->
        Nx.from_pointer(@gpu_backend, ipc_ptr, :f32, {4})
      end
    end

    test "validates pointer struct, address, data_size, and overflow" do
      assert_raise ArgumentError, ~r/%Nx\.Pointer\{\}/, fn ->
        Nx.from_pointer(@gpu_backend, 12345, :f32, {4})
      end

      assert_raise ArgumentError, ~r/data_size.*smaller/, fn ->
        ptr = %Nx.Pointer{kind: :local, address: 0x10000, data_size: 8}
        Nx.from_pointer(@gpu_backend, ptr, :f32, {4})
      end

      assert_raise ArgumentError, ~r/non-zero/, fn ->
        ptr = %Nx.Pointer{kind: :local, address: 0, data_size: 16}
        Nx.from_pointer(@gpu_backend, ptr, :f32, {4})
      end

      assert_raise ArgumentError, ~r/overflows/, fn ->
        ptr = %Nx.Pointer{kind: :local, address: 0xFFFF_FFFF_FFFF_FFF8, data_size: 16}
        Nx.from_pointer(@gpu_backend, ptr, :f32, {4})
      end

      assert_raise ArgumentError, ~r/writable: true.*copy_if_unaligned: true/, fn ->
        ptr = %Nx.Pointer{kind: :local, address: 0x10000, data_size: 16}

        Nx.from_pointer(@gpu_backend, ptr, :f32, {4},
          writable: true,
          copy_if_unaligned: true
        )
      end
    end

    test "DLPack.from_dlpack/2 and inspect_capsule/2 return {:error, :invalid_dlpack} on bad inputs and validate opts" do
      assert {:error, :invalid_dlpack} = DLPack.from_dlpack(0)
      assert {:error, :invalid_dlpack} = DLPack.from_dlpack(0x1_0000_0000_0000_0000)
      assert {:error, :invalid_dlpack} = DLPack.from_dlpack(make_ref())
      assert {:error, :invalid_dlpack} = DLPack.inspect_capsule(0)
      assert {:error, :invalid_dlpack} = DLPack.inspect_capsule(0x1_0000_0000_0000_0000)
      assert {:error, :invalid_dlpack} = DLPack.inspect_capsule(make_ref())

      t = Nx.tensor([1.0, 2.0], type: :f32, backend: @cpu_backend)
      {:ok, cap} = DLPack.to_dlpack(t)
      assert {:error, {:unknown_options, [:bogus]}} = DLPack.inspect_capsule(cap, bogus: true)
      assert {:error, {:unknown_options, [:bogus]}} = DLPack.from_dlpack(cap, bogus: true)
      refute DLPack.consumed?(cap)
    end
  end

  describe "DarkFlameMaster.DLPack CPU export & import" do
    test "round-trips <=64B heap binaries, >64B refc binaries, 0-D scalars, and 0-size tensors (v0 & v1)" do
      cases = [
        Nx.tensor(42.5, type: :f32, backend: @cpu_backend),
        Nx.tensor([1.0, -2.5, 3.25, 4.0], type: :f32, backend: @cpu_backend),
        Nx.iota({32, 32}, type: :f32, backend: @cpu_backend),
        Nx.tensor([], type: :f32, backend: @cpu_backend),
        Nx.from_binary(<<>>, :f32, backend: @cpu_backend) |> Nx.reshape({2, 0, 3}),
        Nx.iota({16}, type: :s32, backend: Nx.BinaryBackend)
      ]

      for version <- [:v0, :v1], orig <- cases do
        {:ok, cap} = DLPack.to_dlpack(orig, version: version)
        refute DLPack.consumed?(cap)
        {:ok, addr} = DLPack.capsule_address(cap)
        assert is_integer(addr) and addr > 0

        {:ok, info} = DLPack.inspect_capsule(cap)
        assert info.device_type == 1
        assert info.shape == orig.shape
        assert info.type == orig.type
        assert info.contiguous == true
        assert info.version == if(version == :v1, do: {1, 0}, else: {0, 8})

        {:ok, imported} = DLPack.from_dlpack(cap)
        assert DLPack.consumed?(cap)
        assert {:error, :already_consumed} = DLPack.from_dlpack(cap)
        assert {:error, :already_consumed} = DLPack.capsule_address(cap)
        assert {:error, :already_consumed} = DLPack.mark_consumed(cap)
        assert {:error, :already_consumed} = DLPack.take_capsule_address(cap)

        assert imported.type == orig.type
        assert imported.shape == orig.shape
        assert Nx.to_binary(imported) == Nx.to_binary(orig)
      end
    end

    test "supports all 16 Nx dtypes on CPU including bf16, c64, c128, f8_e4m3fn (10), and f8_e5m2 (12)" do
      dtypes = [
        {:s, 8},
        {:s, 16},
        {:s, 32},
        {:s, 64},
        {:u, 8},
        {:u, 16},
        {:u, 32},
        {:u, 64},
        {:f, 16},
        {:f, 32},
        {:f, 64},
        {:bf, 16},
        {:c, 64},
        {:c, 128},
        {:f8_e4m3fn, 8},
        {:f, 8}
      ]

      for dtype <- dtypes do
        bw = div(elem(dtype, 1), 8)
        raw = :binary.list_to_bin(for i <- 0..(4 * bw - 1), do: rem(i * 29 + 3, 251))
        orig = Nx.from_binary(raw, dtype, backend: @cpu_backend) |> Nx.reshape({2, 2})

        {:ok, cap} = DLPack.to_dlpack(orig)
        {:ok, info} = DLPack.inspect_capsule(cap)

        case dtype do
          {:f8_e4m3fn, 8} ->
            assert info.dtype_code == 10
            assert info.dtype_bits == 8

          {:f, 8} ->
            assert info.dtype_code == 12
            assert info.dtype_bits == 8

          _ ->
            :ok
        end

        {:ok, imported} = DLPack.from_dlpack(cap, names: [:row, :col])
        assert imported.type == dtype
        assert imported.shape == {2, 2}
        assert imported.names == [:row, :col]
        assert Nx.to_binary(imported) == raw
      end
    end

    test "live C shared-library DLPack v0.8 & v1.0 interop on CPU (export, import, strided, byte_offset, negative stride, kDLMetal reject)" do
      {dir, so_path} = compile_c_dlpack_interop_lib!()
      on_exit(fn -> File.rm_rf!(dir) end)

      {:ok, k_consume_v0} = NIF.load_kernel(so_path, "c_consume_v0", :raw)
      {:ok, k_consume_v1} = NIF.load_kernel(so_path, "c_consume_v1", :raw)
      {:ok, k_produce} = NIF.load_kernel(so_path, "c_produce", :raw)
      {:ok, k_free_v0} = NIF.load_kernel(so_path, "c_free_v0", :raw)
      {:ok, k_get_cnt} = NIF.load_kernel(so_path, "c_get_deleter_count", :raw)
      {:ok, k_reset_cnt} = NIF.load_kernel(so_path, "c_reset_deleter_count", :raw)

      _ = call_c_raw(k_reset_cnt, <<>>, 0)

      # 1. DFM CPU -> external C consumer (v0.8 & v1.0)
      orig = Nx.tensor([1.5, 2.5, 3.0, 4.0], type: :f32, backend: @cpu_backend)
      {:ok, cap0} = DLPack.to_dlpack(orig, version: :v0)
      {:ok, addr0} = DLPack.take_capsule_address(cap0)
      assert DLPack.consumed?(cap0)

      <<data_ptr::native-unsigned-64, dev_type::native-unsigned-64, ndim::native-unsigned-64,
        code::native-unsigned-64, bits::native-unsigned-64, dim0::native-unsigned-64,
        sum_bits::native-unsigned-64>> =
        call_c_raw(k_consume_v0, <<addr0::native-unsigned-64>>, 56)

      <<sum_f32::native-float-32>> = <<sum_bits::native-unsigned-32>>
      assert data_ptr > 0
      assert dev_type == 1
      assert ndim == 1
      assert code == 2
      assert bits == 32
      assert dim0 == 4
      assert_in_delta sum_f32, 11.0, 1.0e-5

      {:ok, cap1} = DLPack.to_dlpack(orig, version: :v1)
      {:ok, addr1} = DLPack.take_capsule_address(cap1)

      <<maj::native-unsigned-64, min::native-unsigned-64, flags::native-unsigned-64,
        dptr1::native-unsigned-64, c1::native-unsigned-64, b1::native-unsigned-64>> =
        call_c_raw(k_consume_v1, <<addr1::native-unsigned-64>>, 48)

      assert {maj, min, flags, c1, b1} == {1, 0, 1, 2, 32}
      assert dptr1 > 0

      # 2. External C strided transposed 3x2 -> non_contiguous error by default, copy_if_strided: true succeeds
      <<dlm_strided::native-unsigned-64, _raw::native-unsigned-64>> =
        call_c_raw(k_produce, <<1::native-unsigned-64>>, 16)

      assert {:error, :non_contiguous} = DLPack.from_dlpack(dlm_strided)
      <<cnt0::native-signed-64>> = call_c_raw(k_get_cnt, <<>>, 8)
      assert cnt0 == 0

      {:ok, strided_t} = DLPack.from_dlpack(dlm_strided, copy_if_strided: true)
      assert strided_t.shape == {3, 2}
      assert Nx.to_flat_list(strided_t) == [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
      <<cnt1::native-signed-64>> = call_c_raw(k_get_cnt, <<>>, 8)
      assert cnt1 == 1

      # 3. External C negative-stride reversed 1D -> copy_if_strided: true
      <<dlm_neg::native-unsigned-64, _::native-unsigned-64>> =
        call_c_raw(k_produce, <<5::native-unsigned-64>>, 16)

      assert {:error, :non_contiguous} = DLPack.from_dlpack(dlm_neg)
      {:ok, neg_t} = DLPack.from_dlpack(dlm_neg, copy_if_strided: true)
      assert Nx.to_flat_list(neg_t) == [40.0, 30.0, 20.0, 10.0]
      <<cnt2::native-signed-64>> = call_c_raw(k_get_cnt, <<>>, 8)
      assert cnt2 == 2

      # 4. External C contiguous with byte_offset = 16 -> zero-copy CPU resource binary
      <<dlm_off::native-unsigned-64, _::native-unsigned-64>> =
        call_c_raw(k_produce, <<2::native-unsigned-64>>, 16)

      {:ok, off_t} = DLPack.from_dlpack(dlm_off)
      assert Nx.to_flat_list(off_t) == [10.0, 20.0, 30.0, 40.0]

      # 5. External C kDLMetal (8) -> rejected as unsupported_device
      <<dlm_metal::native-unsigned-64, _::native-unsigned-64>> =
        call_c_raw(k_produce, <<4::native-unsigned-64>>, 16)

      assert {:error, :unsupported_device} = DLPack.from_dlpack(dlm_metal)
      _ = call_c_raw(k_free_v0, <<dlm_metal::native-unsigned-64>>, 0)

      # 6. Singleton dims carrying INT64_MAX/INT64_MIN strides -> zero UB, exact transpose
      <<dlm_sing::native-unsigned-64, _::native-unsigned-64>> =
        call_c_raw(k_produce, <<6::native-unsigned-64>>, 16)

      {:ok, sing_t} = DLPack.from_dlpack(dlm_sing, copy_if_strided: true)
      assert sing_t.shape == {1, 2, 3, 1}
      assert Nx.to_flat_list(sing_t) == [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]

      # 7. 0-stride broadcast dim {3, 4} with strides [0, 1]
      <<dlm_bcast::native-unsigned-64, _::native-unsigned-64>> =
        call_c_raw(k_produce, <<7::native-unsigned-64>>, 16)

      {:ok, bcast_t} = DLPack.from_dlpack(dlm_bcast, copy_if_strided: true)
      assert bcast_t.shape == {3, 4}

      assert Nx.to_flat_list(bcast_t) == [
               10.0,
               20.0,
               30.0,
               40.0,
               10.0,
               20.0,
               30.0,
               40.0,
               10.0,
               20.0,
               30.0,
               40.0
             ]

      # 8. Overflowing stride on non-singleton dim -> rejected cleanly without calling deleter
      <<cnt_before_ovf::native-signed-64>> = call_c_raw(k_get_cnt, <<>>, 8)

      <<dlm_ovf::native-unsigned-64, _::native-unsigned-64>> =
        call_c_raw(k_produce, <<8::native-unsigned-64>>, 16)

      assert {:error, :invalid_dlpack} = DLPack.from_dlpack(dlm_ovf, copy_if_strided: true)
      <<cnt_after_ovf::native-signed-64>> = call_c_raw(k_get_cnt, <<>>, 8)
      assert cnt_after_ovf == cnt_before_ovf
      _ = call_c_raw(k_free_v0, <<dlm_ovf::native-unsigned-64>>, 0)
    end

    test "concurrent capsule consume/take/inspect race yields exactly one consumer winner" do
      orig = Nx.iota({1024}, type: :f32, backend: @cpu_backend)

      for _round <- 1..16 do
        {:ok, cap} = DLPack.to_dlpack(orig)

        tasks =
          for i <- 1..16 do
            Task.async(fn ->
              case rem(i, 4) do
                0 ->
                  case DLPack.from_dlpack(cap) do
                    {:ok, t} -> {:won, Nx.to_number(t[0])}
                    {:error, :already_consumed} -> :lost
                  end

                1 ->
                  case DLPack.mark_consumed(cap) do
                    :ok -> :won_mark
                    {:error, :already_consumed} -> :lost
                  end

                2 ->
                  _ = DLPack.inspect_capsule(cap)
                  :reader

                3 ->
                  _ = DLPack.capsule_address(cap)
                  :reader
              end
            end)
          end

        results = Task.await_many(tasks, 10_000)

        winners =
          Enum.count(results, fn
            {:won, _} -> true
            :won_mark -> true
            _ -> false
          end)

        assert winners == 1
        assert DLPack.consumed?(cap)
      end
    end
  end

  describe "GPU Nx.to_pointer/2, Nx.from_pointer/5, DLPack, and pinned staging config" do
    @tag :gpu
    test "aligned zero-copy GPU to_pointer/from_pointer, unaligned rejection + copy_if_unaligned, and 0-byte" do
      gc_and_sync()
      # 16 KiB tensor (4096 f32) is guaranteed 16 KiB page-aligned on Metal unified slabs
      orig = Nx.iota({4096}, type: :f32, backend: @gpu_backend)
      ptr = Nx.to_pointer(orig)
      assert %Nx.Pointer{kind: :local, address: addr, data_size: 16_384, handle: nil} = ptr
      assert is_integer(addr) and addr > 0

      {:ok, mem0} = GPU.memory_info()
      imported = Nx.from_pointer(@gpu_backend, ptr, :f32, {4096}, names: [:x])
      assert imported.names == [:x]
      assert imported.shape == {4096}

      # Zero-copy proof: exact same address AND live_bytes did NOT increase!
      ptr2 = Nx.to_pointer(imported)
      assert ptr2.address == addr
      assert ptr2.data_size == 16_384
      {:ok, mem1} = GPU.memory_info()
      assert mem1.live_bytes == mem0.live_bytes

      # GPU compute on borrowed tensor works and matches exact values
      doubled = Nx.multiply(imported, 2.0)

      assert Nx.to_flat_list(Nx.slice(doubled, [0], [8])) ==
               [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]

      # Unaligned pointer (+16 bytes) when host-pointer wrapping is active
      if mem1.host_wrap do
        unaligned_ptr = %Nx.Pointer{kind: :local, address: addr + 16, data_size: 16_384 - 16}

        assert_raise ArgumentError, ~r/page alignment/, fn ->
          Nx.from_pointer(@gpu_backend, unaligned_ptr, :f32, {1024})
        end

        copied =
          Nx.from_pointer(@gpu_backend, unaligned_ptr, :f32, {1024}, copy_if_unaligned: true)

        assert Nx.to_flat_list(Nx.slice(copied, [0], [4])) == [4.0, 5.0, 6.0, 7.0]
        assert Nx.to_pointer(copied).address != addr + 16
      end

      # 0-byte GPU tensor to_pointer / from_pointer
      empty = Nx.from_binary(<<>>, :f32, backend: @gpu_backend) |> Nx.reshape({0})
      empty_ptr = Nx.to_pointer(empty)
      assert empty_ptr == %Nx.Pointer{kind: :local, address: 0, data_size: 0, handle: nil}
      empty_imp = Nx.from_pointer(@gpu_backend, empty_ptr, :f32, {0})
      assert empty_imp.shape == {0}
      assert Nx.to_binary(empty_imp) == <<>>

      # Deallocated GPU tensor rejects to_pointer
      tmp = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32, backend: @gpu_backend)
      :ok = Nx.backend_deallocate(tmp)

      assert_raise ArgumentError, ~r/deallocated/, fn ->
        Nx.to_pointer(tmp)
      end

      # Keep orig alive until after imported is deallocated
      :ok = Nx.backend_deallocate(imported)
      :ok = GPU.sync()
      assert Nx.to_flat_list(Nx.slice(orig, [0], [4])) == [0.0, 1.0, 2.0, 3.0]
    end

    @tag :gpu
    test "BORROWED writable: false forbids donation while writable: true allows in-place mutation" do
      gc_and_sync()
      orig = Nx.iota({4096}, type: :f32, backend: @gpu_backend)
      ptr = Nx.to_pointer(orig)

      # Default writable: false -> donation MUST NOT mutate orig
      ro_borrowed = Nx.from_pointer(@gpu_backend, ptr, :f32, {4096})

      ro_out =
        DarkFlameMaster.jit(&inplace_scale_gpu/1, device: :gpu).(Nx.donatable(ro_borrowed))

      assert Nx.to_flat_list(Nx.slice(ro_out, [0], [4])) == [1.0, 4.0, 7.0, 10.0]
      assert Nx.to_flat_list(Nx.slice(orig, [0], [4])) == [0.0, 1.0, 2.0, 3.0]

      # Opt-in writable: true -> donation mutates orig in-place with 0 new allocs!
      # Also verify Nx.to_binary on a BORROWED tensor always copies (immune to later mutation).
      copied_snapshot = Nx.to_binary(ro_borrowed)
      rw_borrowed = Nx.from_pointer(@gpu_backend, ptr, :f32, {4096}, writable: true)
      {:ok, %{alloc_seq: seq0}} = GPU.memory_info()

      rw_out =
        DarkFlameMaster.jit(&inplace_scale_gpu/1, device: :gpu).(Nx.donatable(rw_borrowed))

      {:ok, %{alloc_seq: seq1}} = GPU.memory_info()
      assert seq1 == seq0
      assert Nx.to_pointer(rw_out).address == ptr.address
      assert Nx.to_flat_list(Nx.slice(orig, [0], [4])) == [1.0, 4.0, 7.0, 10.0]
      assert Nx.to_flat_list(Nx.slice(rw_out, [0], [4])) == [1.0, 4.0, 7.0, 10.0]

      assert Nx.to_flat_list(
               Nx.slice(Nx.from_binary(copied_snapshot, :f32, backend: @cpu_backend), [0], [4])
             ) == [0.0, 1.0, 2.0, 3.0]

      :ok = Nx.backend_deallocate(rw_out)
      :ok = GPU.sync()
    end

    @tag :gpu
    test "Metal slab frees offset 0 without stranding and single-pass reclaim frees chained GPU->DLPack->GPU VRAM" do
      gc_and_sync()
      :ok = GPU.free_pooled_memory()
      {:ok, mem0} = GPU.memory_info()

      if mem0.host_wrap and mem0.device_api == "metal" do
        # Allocate two 16 KiB tensors on the same slab, free the first (offset 0),
        # flush the idle pool so offset 0 returns to the slab free-span list, and reallocate.
        a = Nx.iota({4096}, type: :f32, backend: @gpu_backend)
        b = Nx.iota({4096}, type: :f32, backend: @gpu_backend)
        addr_a = Nx.to_pointer(a).address
        addr_b = Nx.to_pointer(b).address

        :ok = Nx.backend_deallocate(a)
        :ok = GPU.free_pooled_memory()

        c = Nx.iota({4096}, type: :f32, backend: @gpu_backend)
        addr_c = Nx.to_pointer(c).address
        assert addr_c == addr_a
        assert addr_c != addr_b

        :ok = Nx.backend_deallocate(b)
        :ok = Nx.backend_deallocate(c)
        :ok = GPU.free_pooled_memory()
      end

      # Chained GPU -> DLPack -> GPU retirement reclaims 100% in ONE GPU.free_pooled_memory() pass
      gc_and_sync()
      :ok = GPU.free_pooled_memory()
      {:ok, %{live_bytes: base_live}} = GPU.memory_info()

      big = Nx.iota({65_536}, type: :f32, backend: @gpu_backend)
      {:ok, cap} = DLPack.to_dlpack(big)
      {:ok, imp} = DLPack.from_dlpack(cap, device: :gpu)
      :ok = Nx.backend_deallocate(big)
      :ok = Nx.backend_deallocate(imp)
      :ok = GPU.free_pooled_memory()

      {:ok, after_single_pass} = GPU.memory_info()
      assert after_single_pass.live_bytes == base_live
      assert after_single_pass.retired_bytes == 0
      assert after_single_pass.pooled_bytes == 0
    end

    @tag :gpu
    test "tight memory_limit still allows zero-copy BORROWED and DLPACK imports" do
      gc_and_sync()
      :ok = GPU.free_pooled_memory()
      orig = Nx.iota({16_384}, type: :f32, backend: @gpu_backend)
      ptr = Nx.to_pointer(orig)
      {:ok, %{live_bytes: cur_live, memory_limit: orig_limit}} = GPU.memory_info()

      on_exit(fn ->
        _ = GPU.set_memory_limit(orig_limit)
      end)

      # Cap memory_limit at exactly current live_bytes (zero headroom for new OWNED allocs)
      :ok = GPU.set_memory_limit(cur_live)

      borrowed = Nx.from_pointer(@gpu_backend, ptr, :f32, {16_384})
      assert Nx.to_pointer(borrowed).address == ptr.address

      {:ok, cap} = DLPack.to_dlpack(orig)
      {:ok, dlp} = DLPack.from_dlpack(cap, device: :gpu)
      assert Nx.to_pointer(dlp).address == ptr.address

      :ok = Nx.backend_deallocate(borrowed)
      :ok = Nx.backend_deallocate(dlp)
      :ok = GPU.sync()
    end

    @tag :gpu
    test "GPU DLPack zero-copy round-trip (GPU<->GPU, GPU<->CPU, non-donatable, GC cleanup, async deferral)" do
      gc_and_sync()
      orig = Nx.iota({4096}, type: :f32, backend: @gpu_backend)
      orig_addr = Nx.to_pointer(orig).address

      {:ok, mem_info} = GPU.memory_info()

      for version <- [:v0, :v1] do
        {:ok, cap} = DLPack.to_dlpack(orig, version: version)
        {:ok, info} = DLPack.inspect_capsule(cap)

        # Honest device_type: host-wrapped Metal exports as kDLCPU (1), NEVER kDLMetal (8);
        # CUDA (including UMA) and ROCm export as kDLCUDA (2) / kDLROCM (10).
        if mem_info.host_wrap do
          assert info.device_type == 1
        else
          assert info.device_type in [2, 10]
        end

        {:ok, mem_before} = GPU.memory_info()
        {:ok, imported_gpu} = DLPack.from_dlpack(cap, device: :gpu)
        {:ok, mem_after} = GPU.memory_info()

        # Zero-copy GPU<->GPU proof: identical address + live_bytes unchanged!
        assert Nx.to_pointer(imported_gpu).address == orig_addr
        assert mem_after.live_bytes == mem_before.live_bytes

        # DFM_BACKING_DLPACK MUST NEVER be donatable!
        out_t =
          DarkFlameMaster.jit(&inplace_scale_gpu/1, device: :gpu).(Nx.donatable(imported_gpu))

        assert Nx.to_pointer(out_t).address != orig_addr
        assert Nx.to_flat_list(Nx.slice(orig, [0], [4])) == [0.0, 1.0, 2.0, 3.0]
        assert Nx.to_flat_list(Nx.slice(out_t, [0], [4])) == [1.0, 4.0, 7.0, 10.0]

        :ok = Nx.backend_deallocate(imported_gpu)
        :ok = Nx.backend_deallocate(out_t)
        :ok = GPU.sync()
      end

      # GPU -> CPU zero-copy when host-pointer wrapping is active
      if mem_info.host_wrap do
        {:ok, cap_cpu} = DLPack.to_dlpack(orig)
        {:ok, cpu_t} = DLPack.from_dlpack(cap_cpu)
        assert cpu_t.data.device == :cpu
        assert Nx.to_flat_list(Nx.slice(cpu_t, [0], [4])) == [0.0, 1.0, 2.0, 3.0]
      end

      # Explicitly release orig before snapshotting base_live so GC cannot drop it mid-check
      :ok = Nx.backend_deallocate(orig)

      # Unconsumed capsule pins GPU backing and frees cleanly on GC
      gc_and_sync()
      {:ok, %{live_bytes: base_live}} = GPU.memory_info()

      task =
        Task.async(fn ->
          big = Nx.iota({65_536}, type: :f32, backend: @gpu_backend)
          {:ok, cap} = DLPack.to_dlpack(big)
          :ok = Nx.backend_deallocate(big)
          :ok = GPU.sync()
          {:ok, %{live_bytes: pinned_live}} = GPU.memory_info()
          # Backing stays pinned while capsule is alive!
          assert pinned_live >= base_live + 262_144
          _ = cap
          :ok
        end)

      :ok = Task.await(task)
      gc_and_sync()
      {:ok, %{live_bytes: after_live}} = GPU.memory_info()
      assert after_live == base_live
    end

    @tag :gpu
    test "live C shared-library zero-copy GPU DLPack interop (exact address match + deleter deferral)" do
      {:ok, mem_info} = GPU.memory_info()

      if mem_info.host_wrap do
        {dir, so_path} = compile_c_dlpack_interop_lib!()
        on_exit(fn -> File.rm_rf!(dir) end)

        {:ok, k_consume_v0} = NIF.load_kernel(so_path, "c_consume_v0", :raw)
        {:ok, k_consume_v1} = NIF.load_kernel(so_path, "c_consume_v1", :raw)
        {:ok, k_produce} = NIF.load_kernel(so_path, "c_produce", :raw)
        {:ok, k_free_v0} = NIF.load_kernel(so_path, "c_free_v0", :raw)
        {:ok, k_get_cnt} = NIF.load_kernel(so_path, "c_get_deleter_count", :raw)
        {:ok, k_reset_cnt} = NIF.load_kernel(so_path, "c_reset_deleter_count", :raw)

        _ = call_c_raw(k_reset_cnt, <<>>, 0)

        # 1. C produces 16 KiB-aligned DLManagedTensor (v0.8 & v1.0) -> DFM Metal GPU zero-copy!
        for {mode, ver} <- [{0, :v0}, {3, :v1}] do
          <<dlm_ptr::native-unsigned-64, raw_buf_addr::native-unsigned-64>> =
            call_c_raw(k_produce, <<mode::native-unsigned-64>>, 16)

          {:ok, gpu_t} = DLPack.from_dlpack(dlm_ptr, device: :gpu, version: ver)
          # EXACT SAME PHYSICAL MEMORY ADDRESS (zero copy)!
          assert Nx.to_pointer(gpu_t).address == raw_buf_addr

          # Run real async Metal GPU kernel on C-owned buffer, drop gpu_t, sync, verify C deleter!
          res = DarkFlameMaster.jit(&slow_chain_add/1, device: :gpu, sync: false).(gpu_t)
          :ok = Nx.backend_deallocate(gpu_t)
          :ok = GPU.sync()

          expected_0 = if mode == 0, do: (1.0 + 1.0) * 1.5 + 2.0, else: (0.5 + 1.0) * 1.5 + 2.0
          assert_in_delta Nx.to_number(res[0]), expected_0, 1.0e-4
          :ok = Nx.backend_deallocate(res)
          :ok = GPU.sync()
        end

        <<del_cnt::native-signed-64>> = call_c_raw(k_get_cnt, <<>>, 8)
        assert del_cnt == 2

        # 2. DFM Metal GPU -> C consumer reads exact unified memory address & runs DFM deleter!
        gpu_src = Nx.tensor([10.0, 20.0, 30.0, 40.0], type: :f32, backend: @gpu_backend)
        gpu_src_addr = Nx.to_pointer(gpu_src).address
        {:ok, cap} = DLPack.to_dlpack(gpu_src)
        {:ok, cap_addr} = DLPack.take_capsule_address(cap)

        <<c_data_ptr::native-unsigned-64, c_dev_type::native-unsigned-64,
          c_ndim::native-unsigned-64, _::binary-size(24), sum_bits::native-unsigned-64>> =
          call_c_raw(k_consume_v0, <<cap_addr::native-unsigned-64>>, 56)

        <<sum_f32::native-float-32>> = <<sum_bits::native-unsigned-32>>
        assert c_data_ptr == gpu_src_addr
        assert c_dev_type == 1
        assert c_ndim == 1
        assert_in_delta sum_f32, 100.0, 1.0e-5

        # 3. GPU DLPack v1.0 export MUST set DLPACK_FLAG_BITMASK_READ_ONLY (flags == 1)!
        {:ok, cap_v1} = DLPack.to_dlpack(gpu_src, version: :v1)
        {:ok, cap_v1_addr} = DLPack.take_capsule_address(cap_v1)

        <<v1_maj::native-unsigned-64, v1_min::native-unsigned-64, v1_flags::native-unsigned-64,
          v1_data_ptr::native-unsigned-64, v1_code::native-unsigned-64,
          v1_bits::native-unsigned-64>> =
          call_c_raw(k_consume_v1, <<cap_v1_addr::native-unsigned-64>>, 48)

        assert {v1_maj, v1_min, v1_flags, v1_code, v1_bits} == {1, 0, 1, 2, 32}
        assert v1_data_ptr == gpu_src_addr

        # 4. Unaligned kDLCPU -> :gpu rejects by default (deleter untouched) and succeeds with copy_if_unaligned: true
        <<dlm_unaligned::native-unsigned-64, _::native-unsigned-64>> =
          call_c_raw(k_produce, <<9::native-unsigned-64>>, 16)

        assert {:error, {:unaligned_pointer, reported_page_size}} =
                 DLPack.from_dlpack(dlm_unaligned, device: :gpu)

        assert is_integer(reported_page_size) and reported_page_size >= 4096 and
                 rem(reported_page_size, 4096) == 0

        <<cnt_unaligned0::native-signed-64>> = call_c_raw(k_get_cnt, <<>>, 8)
        assert cnt_unaligned0 == 2

        {:ok, copied_gpu} =
          DLPack.from_dlpack(dlm_unaligned, device: :gpu, copy_if_unaligned: true)

        assert Nx.to_flat_list(Nx.slice(copied_gpu, [0], [4])) == [100.0, 101.0, 102.0, 103.0]
        <<cnt_unaligned1::native-signed-64>> = call_c_raw(k_get_cnt, <<>>, 8)
        assert cnt_unaligned1 == 3
        :ok = Nx.backend_deallocate(copied_gpu)
        :ok = GPU.sync()

        # 5. Strided kDLCPU -> :gpu rollback on bad device_id AND tight memory_limit OOM
        <<dlm_strided_big::native-unsigned-64, _::native-unsigned-64>> =
          call_c_raw(k_produce, <<10::native-unsigned-64>>, 16)

        assert {:error, _} =
                 DLPack.from_dlpack(dlm_strided_big,
                   device: :gpu,
                   device_id: 99,
                   copy_if_strided: true
                 )

        <<cnt_rb1::native-signed-64>> = call_c_raw(k_get_cnt, <<>>, 8)
        assert cnt_rb1 == 3

        {:ok, %{live_bytes: cur_live, memory_limit: orig_limit}} = GPU.memory_info()
        :ok = GPU.set_memory_limit(max(cur_live, 16_384))

        try do
          assert {:error, %GPU.OutOfMemoryError{}} =
                   DLPack.from_dlpack(dlm_strided_big, device: :gpu, copy_if_strided: true)

          # Rollback MUST NOT invoke deleter!
          <<cnt_rb2::native-signed-64>> = call_c_raw(k_get_cnt, <<>>, 8)
          assert cnt_rb2 == 3
        after
          :ok = GPU.set_memory_limit(orig_limit)
        end

        # Retry now succeeds and invokes deleter exactly once
        {:ok, strided_gpu} =
          DLPack.from_dlpack(dlm_strided_big, device: :gpu, copy_if_strided: true)

        assert strided_gpu.shape == {2, 8192}
        assert Nx.to_flat_list(Nx.slice(strided_gpu, [0, 0], [1, 4])) == [0.0, 2.0, 4.0, 6.0]
        assert Nx.to_flat_list(Nx.slice(strided_gpu, [1, 0], [1, 4])) == [1.0, 3.0, 5.0, 7.0]
        <<cnt_rb3::native-signed-64>> = call_c_raw(k_get_cnt, <<>>, 8)
        assert cnt_rb3 == 4
        :ok = Nx.backend_deallocate(strided_gpu)
        :ok = GPU.sync()
        _ = k_free_v0
      end
    end

    @tag :gpu
    test "GPU DLPack supports Metal-compatible dtypes including bf16, f8_e4m3fn, f8_e5m2, and c64" do
      dtypes = [
        {:s, 8},
        {:s, 16},
        {:s, 32},
        {:s, 64},
        {:u, 8},
        {:u, 16},
        {:u, 32},
        {:u, 64},
        {:f, 16},
        {:f, 32},
        {:bf, 16},
        {:c, 64},
        {:f8_e4m3fn, 8},
        {:f, 8}
      ]

      for dtype <- dtypes do
        bw = div(elem(dtype, 1), 8)
        count = div(16_384, bw)
        raw = :binary.copy(<<1, 2, 3, 4, 5, 6, 7, 8>>, div(16_384, 8))
        orig = Nx.from_binary(raw, dtype, backend: @gpu_backend) |> Nx.reshape({count})
        {:ok, cap} = DLPack.to_dlpack(orig)
        {:ok, imported} = DLPack.from_dlpack(cap, device: :gpu)
        assert imported.type == dtype
        assert imported.shape == {count}
        assert Nx.to_binary(imported) == raw
      end
    end

    @tag :gpu
    test "GPU.set_pinned_staging/1 updates configuration and validates bounds" do
      {:ok, orig} = GPU.memory_info()
      orig_t = orig.pinned_staging_threshold
      orig_c = orig.pinned_staging_chunk_bytes

      on_exit(fn ->
        _ =
          GPU.set_pinned_staging(
            pinned_staging_threshold: orig_t,
            pinned_staging_chunk_bytes: orig_c
          )
      end)

      new_t = if orig_t == 16_384, do: 65_536, else: 16_384
      new_c = if orig_c == 524_288, do: 2_097_152, else: 524_288

      assert :ok =
               GPU.set_pinned_staging(
                 pinned_staging_threshold: new_t,
                 pinned_staging_chunk_bytes: new_c
               )

      {:ok, updated} = GPU.memory_info()
      assert updated.pinned_staging_threshold == new_t
      assert updated.pinned_staging_threshold != orig_t
      assert updated.pinned_staging_chunk_bytes == new_c
      assert updated.pinned_staging_chunk_bytes != orig_c

      assert_raise ArgumentError, ~r/pinned_staging_threshold/, fn ->
        GPU.set_pinned_staging(pinned_staging_threshold: -5)
      end

      assert_raise ArgumentError, ~r/pinned_staging_threshold/, fn ->
        GPU.set_pinned_staging(pinned_staging_threshold: 0x8000_0000_0000_0000)
      end

      assert_raise ArgumentError, ~r/pinned_staging_chunk_bytes/, fn ->
        GPU.set_pinned_staging(pinned_staging_chunk_bytes: 1024)
      end

      assert_raise ArgumentError, ~r/unknown keys/, fn ->
        GPU.set_pinned_staging(bogus_opt: 123)
      end
    end

    @tag :gpu
    test "forced :discrete mode enforces 0-byte pointer symmetry and copy_if_host on strided & contiguous kDLCPU" do
      {dir, so_path} = compile_c_dlpack_interop_lib!()
      on_exit(fn -> File.rm_rf!(dir) end)

      script = """
      alias DarkFlameMaster.{Backend, DLPack, GPU, NIF}
      gpu_b = {Backend, device: :gpu, device_id: 0}
      {:ok, false} = GPU.unified_memory?(device_id: 0)
      {:ok, false} = GPU.host_wrap?(device_id: 0)

      # 1. Symmetric 0-byte to_pointer / from_pointer rejection on Metal forced :discrete
      {:ok, info} = GPU.memory_info()
      if info.device_api == "metal" do
        empty = Nx.from_binary(<<>>, :f32, backend: gpu_b) |> Nx.reshape({0})
        try do
          Nx.to_pointer(empty)
          raise "expected to_pointer failure"
        rescue
          ArgumentError -> :ok
        end
        try do
          Nx.from_pointer(gpu_b, %Nx.Pointer{kind: :local, address: 0, data_size: 0}, :f32, {0})
          raise "expected from_pointer failure"
        rescue
          ArgumentError -> :ok
        end
      end

      # 2. Strided kDLCPU -> discrete GPU requires copy_if_host: true (zero premature consume)
      {:ok, k_produce} = NIF.load_kernel(#{inspect(so_path)}, "c_produce", :raw)
      {:ok, k_get_cnt} = NIF.load_kernel(#{inspect(so_path)}, "c_get_deleter_count", :raw)
      {:ok, [<<dlm_strided::native-unsigned-64, _::native-unsigned-64>>]} =
        NIF.cpu_invoke(nil, k_produce, [<<1::native-unsigned-64>>], [16], {}, 0, 1, nil)

      {:error, :host_to_discrete_copy_required} =
        DLPack.from_dlpack(dlm_strided, device: :gpu, copy_if_strided: true)

      {:ok, [<<0::native-signed-64>>]} =
        NIF.cpu_invoke(nil, k_get_cnt, [<<>>], [8], {}, 0, 1, nil)

      {:ok, gpu_t} =
        DLPack.from_dlpack(dlm_strided, device: :gpu, copy_if_strided: true, copy_if_host: true)

      {:ok, [<<1::native-signed-64>>]} =
        NIF.cpu_invoke(nil, k_get_cnt, [<<>>], [8], {}, 0, 1, nil)

      [1.0, 4.0, 2.0, 5.0, 3.0, 6.0] = Nx.to_flat_list(gpu_t)
      IO.puts("DISCRETE_OK")
      """

      {out, 0} =
        System.cmd("mix", ["run", "--no-compile", "-e", script],
          env: [{"DFM_GPU_MEMORY_MODE", "discrete"}, {"MIX_ENV", "test"}],
          stderr_to_stdout: true
        )

      assert out =~ "DISCRETE_OK"
    end

    @tag :gpu
    test "GPU.host_wrap?/1 and NIF.gpu_supports_host_wrap/1 agree with memory_info and device_info" do
      {:ok, ctx} = GPU.context(device_id: 0)
      {:ok, unified?} = GPU.unified_memory?(device_id: 0)
      {:ok, host_wrap?} = GPU.host_wrap?(device_id: 0)
      {:ok, mem_info} = GPU.memory_info(device_id: 0)
      {:ok, dev_info} = GPU.device_info(device_id: 0)

      assert NIF.gpu_is_unified(ctx) == unified?
      assert NIF.gpu_supports_host_wrap(ctx) == host_wrap?
      assert mem_info.unified_memory == unified?
      assert mem_info.host_wrap == host_wrap?
      assert dev_info.unified_memory == unified?
      assert dev_info.host_wrap == host_wrap?

      if mem_info.device_api == "metal" do
        forced_discrete? =
          System.get_env("DFM_GPU_MEMORY_MODE") == "discrete" or
            Application.get_env(:dark_flame_master, :gpu_memory_mode) == :discrete

        if not forced_discrete? do
          assert host_wrap? == true
          assert {:ok, true} == GPU.host_wrap?(device_id: 0)
        end
      else
        refute host_wrap?
      end
    end
  end
end
