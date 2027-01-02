defmodule DarkFlameMaster.GPUMemoryAndGCTest do
  use ExUnit.Case, async: false

  import Nx.Defn

  alias DarkFlameMaster.{Backend, GPU}
  alias DarkFlameMaster.GPU.OutOfMemoryError

  @gpu_backend {Backend, device: :gpu}

  defmodule StrictMailboxServer do
    use GenServer

    @gpu_backend {DarkFlameMaster.Backend, device: :gpu}

    def start_link(fun), do: GenServer.start_link(__MODULE__, fun)

    @impl true
    def init(fun), do: {:ok, %{fun: fun, unexpected: []}}

    @impl true
    def handle_call({:run, iters}, _from, state) do
      last =
        Enum.reduce(1..iters, nil, fn i, _acc ->
          bin = :binary.copy(<<i * 1.0::float-32-native>>, 1024 * 512)
          t = Nx.from_binary(bin, :f32, backend: @gpu_backend) |> Nx.reshape({1024, 512})
          state.fun.(t)
        end)

      val = last |> Nx.slice([0, 0], [1, 1]) |> Nx.squeeze() |> Nx.to_number()
      {:reply, {:ok, val}, state}
    end

    def handle_call(:unexpected_messages, _from, state) do
      {:reply, state.unexpected, state}
    end

    @impl true
    def handle_info(msg, state) do
      {:noreply, %{state | unexpected: [msg | state.unexpected]}}
    end
  end

  defmodule BenchOps do
    defn add_one(x) do
      x + 1.0
    end

    defn chain_matmul(a, w) do
      h = Nx.dot(a, w)
      h = h * Nx.sigmoid(h)
      Nx.dot(h, w)
    end

    defn linear_f64(a, b) do
      Nx.dot(a, b)
    end

    defn two_gemm(a, w1, w2) do
      h = Nx.dot(a, w1)
      Nx.dot(h, w2)
    end

    defn neg_reduce(x) do
      {Nx.reduce_max(x, axes: [1]), Nx.reduce_min(x, axes: [1])}
    end
  end

  setup context do
    if context[:gpu] do
      {:ok, orig} = GPU.memory_info()

      on_exit(fn ->
        :ok = GPU.set_memory_limit(orig.memory_limit)
        :ok = GPU.set_cache_limit(orig.cache_limit)
        :ok = GPU.set_residency_cap(Map.get(orig, :residency_cap_bytes, 0))
        :ok = GPU.set_scratch_cap(Map.get(orig, :scratch_cap_bytes, 0))
        :erlang.garbage_collect(self())
        :ok = GPU.free_pooled_memory()
      end)
    end

    :ok
  end

  describe "pure NIF resource backend and real-VRAM OOM reclamation" do
    @describetag :gpu
    test "uses a pure NIF resource backend without fake binary bloat and supports hashing, inspection, and serialization" do
      # 4 MiB tensors
      t1 = Nx.iota({1024, 1024}, type: :f32, backend: @gpu_backend)
      t2 = Nx.iota({1024, 1024}, type: :f32, backend: @gpu_backend)

      assert %Backend{ref: ref1, device: :gpu} = t1.data
      assert is_reference(ref1)
      assert Enum.sort(Map.keys(t1.data)) == [:__struct__, :device, :device_id, :ref]

      # Serialized handle stays tiny (pure NIF resource reference, no kilobytes of fake zero padding)
      encoded = :erlang.term_to_binary(t1)
      assert is_binary(encoded)
      assert byte_size(encoded) < 512

      assert is_integer(:erlang.phash2(t1))
      assert is_binary(inspect(t1))
      assert t1 == t1
      refute t1 == t2

      assert :ok == Nx.backend_deallocate(t1)
      assert :ok == Nx.backend_deallocate(t2)
    end

    test "reclaims VRAM automatically across non-NIF receiver process with zero manual GC" do
      limit = 96 * 1024 * 1024
      GPU.set_memory_limit(limit)
      GPU.set_cache_limit(16 * 1024 * 1024)
      :erlang.garbage_collect(self())
      GPU.free_pooled_memory()
      GPU.reset_peak_memory()

      # Consumer NEVER invokes a GPU NIF; only holds the latest received tensor.
      consumer =
        spawn_link(fn ->
          loop = fn self_fn, _latest ->
            receive do
              {:tensor, t, from} ->
                send(from, :ack)
                self_fn.(self_fn, t)

              {:stop, from} ->
                send(from, :stopped)
            end
          end

          loop.(loop, nil)
        end)

      # Allocate 40 x 8 MiB = 320 MiB (> 3.3x the 96 MiB limit) without manual GC or deallocate.
      bin_8m = :binary.copy(<<0, 0, 128, 63>>, 2 * 1024 * 1024)

      for _ <- 1..40 do
        t = Nx.from_binary(bin_8m, :f32, backend: @gpu_backend)
        send(consumer, {:tensor, t, self()})
        assert_receive :ack, 5_000
      end

      send(consumer, {:stop, self()})
      assert_receive :stopped, 5_000

      {:ok, info} = GPU.memory_info()
      assert info.live_bytes <= limit
    end

    test "reclaims dead activations reliably even when a process holds 64 live resident weight tensors" do
      limit = 96 * 1024 * 1024
      :ok = GPU.set_memory_limit(limit)
      :ok = GPU.set_cache_limit(8 * 1024 * 1024)
      :erlang.garbage_collect(self())
      :ok = GPU.free_pooled_memory()

      # Resident model weights: 64 x 512 KiB = 32 MiB permanently live in process state
      bin_512k = :binary.copy(<<0, 0, 128, 63>>, 128 * 1024)
      weights = for _ <- 1..64, do: Nx.from_binary(bin_512k, :f32, backend: @gpu_backend)

      # Stream 30 x 4 MiB = 120 MiB of ephemeral activations without explicit deallocate
      bin_4m = :binary.copy(<<0, 0, 0, 64>>, 1024 * 1024)

      last =
        Enum.reduce(1..30, nil, fn _i, _acc ->
          Nx.from_binary(bin_4m, :f32, backend: @gpu_backend)
        end)

      assert byte_size(Nx.to_binary(last)) == 4 * 1024 * 1024
      {:ok, info} = GPU.memory_info()
      assert info.live_bytes <= limit

      Enum.each(weights, &Nx.backend_deallocate/1)
      Nx.backend_deallocate(last)
    end
  end

  describe "zero-copy to_binary pin safety and explicit backend_deallocate / backend_transfer" do
    @describetag :gpu
    test "extracted binary and backend_transfer survive explicit deallocate and same-bucket overwrite" do
      n = 256 * 1024
      src_bin = for i <- 0..(n - 1), into: <<>>, do: <<i * 1.0::float-32-native>>

      t1 = Nx.from_binary(src_bin, :f32, backend: @gpu_backend)
      t2 = Nx.from_binary(src_bin, :f32, backend: @gpu_backend)

      extracted_bin = Nx.to_binary(t1)
      transferred = Nx.backend_transfer(t2, Nx.BinaryBackend)

      assert :ok == Nx.backend_deallocate(t1)
      assert :already_deallocated == Nx.backend_deallocate(t1)
      assert :already_deallocated == Nx.backend_deallocate(t2)

      assert_raise ArgumentError, ~r/deallocated/, fn ->
        Nx.to_binary(t1)
      end

      # Overwrite the exact same 1 MiB size class 12 times + flush cache
      poison_bin = :binary.copy(<<0, 0, 122, 196>>, n)

      for _ <- 1..12 do
        tmp = Nx.from_binary(poison_bin, :f32, backend: @gpu_backend)
        assert :ok == Nx.backend_deallocate(tmp)
      end

      :ok = GPU.free_pooled_memory()

      assert extracted_bin == src_bin
      assert Nx.to_binary(transferred) == src_bin
    end
  end

  describe "async GPU submission fence safety" do
    @describetag :gpu
    test "deallocating and overwriting same-bucket inputs right after sync: false launch never corrupts output" do
      compiled =
        Nx.Defn.compile(
          &BenchOps.chain_matmul/2,
          [Nx.template({512, 512}, :f32), Nx.template({512, 512}, :f32)],
          compiler: DarkFlameMaster,
          device: :gpu,
          sync: false
        )

      w_host = Nx.broadcast(Nx.tensor(0.01, type: :f32), {512, 512})
      w_gpu = Nx.backend_copy(w_host, @gpu_backend)

      # Reference output computed synchronously once
      a_ref = Nx.broadcast(Nx.tensor(0.5, type: :f32), {512, 512})
      ref_out = compiled.(Nx.backend_copy(a_ref, @gpu_backend), w_gpu)
      expected_val = ref_out |> Nx.slice([0, 0], [1, 1]) |> Nx.squeeze() |> Nx.to_number()
      Nx.backend_deallocate(ref_out)

      a_bin = Nx.to_binary(a_ref)
      zero_bin = :binary.copy(<<0, 0, 0, 0>>, 512 * 512)

      for _ <- 1..15 do
        a_gpu = Nx.from_binary(a_bin, :f32, backend: @gpu_backend) |> Nx.reshape({512, 512})
        out_gpu = compiled.(a_gpu, w_gpu)

        # Immediately deallocate input `a_gpu` and allocate/overwrite a same-size buffer
        # while the async GPU matmul chain may still be executing!
        assert :ok == Nx.backend_deallocate(a_gpu)
        overwrite = Nx.from_binary(zero_bin, :f32, backend: @gpu_backend)

        actual_val = out_gpu |> Nx.slice([0, 0], [1, 1]) |> Nx.squeeze() |> Nx.to_number()
        assert_in_delta actual_val, expected_val, 1.0e-3

        assert :ok == Nx.backend_deallocate(out_gpu)
        assert :ok == Nx.backend_deallocate(overwrite)
      end

      assert :ok == Nx.backend_deallocate(w_gpu)
    end
  end

  describe "GenServer mailbox hygiene, OOM budget, and rollback" do
    @describetag :gpu
    test "triggers zero unexpected messages in strict GenServer across memory limit pressure" do
      GPU.set_memory_limit(64 * 1024 * 1024)
      GPU.set_cache_limit(8 * 1024 * 1024)

      compiled =
        Nx.Defn.compile(
          &BenchOps.add_one/1,
          [Nx.template({1024, 512}, :f32)],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      {:ok, pid} = StrictMailboxServer.start_link(compiled)
      assert {:ok, 61.0} = GenServer.call(pid, {:run, 60}, 30_000)
      assert [] == GenServer.call(pid, :unexpected_messages)
      GenServer.stop(pid)
    end

    test "fails fast with OutOfMemoryError and zero leaked VRAM when genuinely over limit" do
      :ok = GPU.set_memory_limit(32 * 1024 * 1024)
      :ok = GPU.set_cache_limit(4 * 1024 * 1024)
      :erlang.garbage_collect(self())
      :ok = GPU.free_pooled_memory()

      {:ok, before} = GPU.memory_info()
      huge_bin = :binary.copy(<<0>>, 40 * 1024 * 1024)

      err =
        assert_raise OutOfMemoryError, fn ->
          Nx.from_binary(huge_bin, :u8, backend: @gpu_backend)
        end

      assert err.requested_bytes >= 40 * 1024 * 1024
      assert is_map(err.memory_info)

      # Hold 24 MiB live, then request another 16 MiB (exceeds 32 MiB limit)
      live_bin = :binary.copy(<<1>>, 24 * 1024 * 1024)
      live_t = Nx.from_binary(live_bin, :u8, backend: @gpu_backend)
      {:ok, after_live} = GPU.memory_info()

      assert_raise OutOfMemoryError, fn ->
        Nx.from_binary(:binary.copy(<<2>>, 16 * 1024 * 1024), :u8, backend: @gpu_backend)
      end

      {:ok, after_oom} = GPU.memory_info()
      assert after_oom.live_bytes == after_live.live_bytes

      assert :ok == Nx.backend_deallocate(live_t)
      :ok = GPU.free_pooled_memory()
      {:ok, after_free} = GPU.memory_info()
      assert after_free.live_bytes <= before.live_bytes
    end
  end

  describe "safe scope helpers, mixed host+GPU inputs, and concurrent stress" do
    @describetag :gpu
    test "GPU.isolated/1 preserves arbitrary returns and reclaims intermediates deterministically" do
      :erlang.garbage_collect(self())
      :ok = GPU.free_pooled_memory()
      {:ok, %{live_bytes: base}} = GPU.memory_info()

      # Isolated ephemeral process: return plain List + tuple + extracted binary (non-Nx.Container!)
      {[t1, t2], bin} =
        GPU.isolated(fn ->
          _dead1 = Nx.iota({1024, 512}, type: :f32, backend: @gpu_backend)
          _dead2 = Nx.iota({1024, 512}, type: :f32, backend: @gpu_backend)
          keep1 = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f32, backend: @gpu_backend)
          keep2 = Nx.tensor([5.0, 6.0, 7.0, 8.0], type: :f32, backend: @gpu_backend)
          {[keep1, keep2], Nx.to_binary(keep1)}
        end)

      assert Nx.to_flat_list(t1) == [1.0, 2.0, 3.0, 4.0]
      assert Nx.to_flat_list(t2) == [5.0, 6.0, 7.0, 8.0]

      assert bin ==
               <<1.0::float-32-native, 2.0::float-32-native, 3.0::float-32-native,
                 4.0::float-32-native>>

      :ok = GPU.free_pooled_memory()
      # The two 2 MiB dead intermediates were already reclaimed; only keep1/keep2 remain.
      {:ok, mid_info} = GPU.memory_info()
      assert mid_info.live_bytes - base < 256 * 1024

      assert :ok == Nx.backend_deallocate(t1)
      assert :ok == Nx.backend_deallocate(t2)

      # Exception cleanup
      assert_raise RuntimeError, "boom", fn ->
        GPU.isolated(fn ->
          _tmp = Nx.iota({1024, 512}, type: :f32, backend: @gpu_backend)
          raise "boom"
        end)
      end

      # Collect unreachable zero-copy to_binary/to_flat_list pin binaries on this process heap.
      :erlang.garbage_collect(self())
      :ok = GPU.free_pooled_memory()
      {:ok, end_info} = GPU.memory_info()
      assert end_info.live_bytes == base
    end

    test "mixed host BinaryBackend batch + GPU weights leaks zero throwaway GPU buffers" do
      compiled =
        Nx.Defn.compile(
          &BenchOps.chain_matmul/2,
          [Nx.template({128, 128}, :f32), Nx.template({128, 128}, :f32)],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      w_gpu =
        Nx.broadcast(Nx.tensor(0.01, type: :f32), {128, 128})
        |> Nx.backend_copy(@gpu_backend)

      x_host = Nx.broadcast(Nx.tensor(0.5, type: :f32), {128, 128})

      :erlang.garbage_collect(self())
      :ok = GPU.free_pooled_memory()
      {:ok, %{live_bytes: live_before}} = GPU.memory_info()

      for _ <- 1..30 do
        out = compiled.(x_host, w_gpu)
        assert :ok == Nx.backend_deallocate(out)
      end

      :ok = GPU.free_pooled_memory()
      {:ok, %{live_bytes: live_after}} = GPU.memory_info()
      assert live_after == live_before
      assert :ok == Nx.backend_deallocate(w_gpu)
    end

    test "12 concurrent BEAM tasks hammering GPU under tight memory limit never deadlock or crash" do
      :ok = GPU.set_memory_limit(128 * 1024 * 1024)
      :ok = GPU.set_cache_limit(16 * 1024 * 1024)

      compiled =
        Nx.Defn.compile(
          &BenchOps.add_one/1,
          [Nx.template({1024, 512}, :f32)],
          compiler: DarkFlameMaster,
          device: :gpu
        )

      results =
        1..12
        |> Task.async_stream(
          fn tid ->
            Enum.reduce(1..20, 0.0, fn i, _acc ->
              bin = :binary.copy(<<(tid + i) * 1.0::float-32-native>>, 1024 * 512)
              t = Nx.from_binary(bin, :f32, backend: @gpu_backend) |> Nx.reshape({1024, 512})
              y = compiled.(t)
              y |> Nx.slice([0, 0], [1, 1]) |> Nx.squeeze() |> Nx.to_number()
            end)
          end,
          max_concurrency: 12,
          timeout: 60_000
        )
        |> Enum.map(fn {:ok, v} -> v end)

      assert length(results) == 12
      assert Enum.all?(results, &(&1 >= 22.0))
    end
  end

  describe "Metal 4 residency_cap_bytes and post-prefill scratch_cap_bytes trim" do
    @describetag :gpu
    test "residency_cap_bytes fails soft to transient residency with bit-exact Metal 4 parity" do
      {:ok, info0} = GPU.memory_info()
      b0 = GPU.metal4_bridge_info()

      if b0.enabled and info0.host_wrap do
        # Cap residency so only one 64 KiB persistent buffer fits above current resident bytes.
        buf_bytes = 64 * 1024
        cap = b0.residency_bytes + buf_bytes
        assert :ok = GPU.set_residency_cap(cap)

        b_cap = GPU.metal4_bridge_info()
        assert b_cap.residency_cap_bytes == cap
        ov_before = b_cap.residency_overflow_count

        a_host = Nx.iota({128, 128}, type: :f32) |> Nx.multiply(0.01)
        b_host = Nx.iota({128, 128}, type: :f32) |> Nx.multiply(0.02) |> Nx.add(0.5)
        a_bin = Nx.to_binary(a_host)
        b_bin = Nx.to_binary(b_host)
        assert byte_size(a_bin) == buf_bytes

        {:ok, ref1} = GPU.from_binary(a_bin, alloc_mode: :persistent_weight)
        {:ok, ref2} = GPU.from_binary(b_bin, alloc_mode: :persistent_weight)

        t1 = %Nx.Tensor{
          type: {:f, 32},
          shape: {128, 128},
          names: [nil, nil],
          data: struct!(Backend, ref: ref1, device: :gpu, device_id: 0)
        }

        t2 = %Nx.Tensor{
          type: {:f, 32},
          shape: {128, 128},
          names: [nil, nil],
          data: struct!(Backend, ref: ref2, device: :gpu, device_id: 0)
        }

        b_after_load = GPU.metal4_bridge_info()
        assert b_after_load.residency_bytes <= cap
        assert b_after_load.residency_overflow_count > ov_before

        # Execute on Metal 4 using both the resident tensor and the overflowed transient tensor.
        fb0 = b_after_load.fallback_count
        exec0 = b_after_load.exec_count

        out =
          Nx.Defn.jit_apply(&BenchOps.linear_f64/2, [t1, t2],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        ref_out = Nx.dot(a_host, b_host)
        assert Nx.all_close(out, ref_out, atol: 1.0e-2, rtol: 1.0e-3) |> Nx.to_number() == 1
        b_after_exec = GPU.metal4_bridge_info()
        assert b_after_exec.exec_count > exec0
        assert b_after_exec.fallback_count == fb0

        assert :ok == Nx.backend_deallocate(out)
        assert :ok == Nx.backend_deallocate(t2)
        assert :ok == Nx.backend_deallocate(t1)
        :ok = GPU.sync()
        assert GPU.metal4_bridge_info().residency_bytes <= b0.residency_bytes
      end
    end

    test "scratch_cap_bytes trims oversized Metal 4 scratch back to OS after completion" do
      {:ok, info0} = GPU.memory_info()
      b0 = GPU.metal4_bridge_info()

      if b0.enabled and info0.host_wrap do
        :ok = GPU.free_pooled_memory()
        :ok = GPU.set_scratch_cap(0)

        # two_gemm on bf16 allocates a 1024x1024 bf16 (2 MiB) intermediate in Metal 4 scratch.
        compiled =
          Nx.Defn.compile(
            &BenchOps.two_gemm/3,
            [
              Nx.template({1024, 512}, :bf16),
              Nx.template({512, 1024}, :bf16),
              Nx.template({1024, 512}, :bf16)
            ],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        compiled_small =
          Nx.Defn.compile(
            &BenchOps.two_gemm/3,
            [
              Nx.template({64, 64}, :bf16),
              Nx.template({64, 64}, :bf16),
              Nx.template({64, 64}, :bf16)
            ],
            compiler: DarkFlameMaster,
            device: :gpu
          )

        a =
          Nx.broadcast(Nx.tensor(0.25, type: :bf16), {1024, 512}) |> Nx.backend_copy(@gpu_backend)

        w1 =
          Nx.broadcast(Nx.tensor(0.01, type: :bf16), {512, 1024}) |> Nx.backend_copy(@gpu_backend)

        w2 =
          Nx.broadcast(Nx.tensor(0.01, type: :bf16), {1024, 512}) |> Nx.backend_copy(@gpu_backend)

        out_uncapped = compiled.(a, w1, w2)
        {:ok, info_uncapped} = GPU.memory_info()
        assert info_uncapped.m4_scratch_bytes >= 2 * 1024 * 1024

        # Lowering scratch_cap below the retained scratch trims it immediately.
        small_cap = 256 * 1024
        assert :ok = GPU.set_scratch_cap(small_cap)
        {:ok, info_lowered} = GPU.memory_info()
        assert info_lowered.scratch_cap_bytes == small_cap
        assert info_lowered.m4_scratch_bytes <= small_cap

        # Running the large-scratch plan again succeeds bit-exact and trims back under small_cap.
        out_capped = compiled.(a, w1, w2)
        assert Nx.to_binary(out_capped) == Nx.to_binary(out_uncapped)
        {:ok, info_after} = GPU.memory_info()
        assert info_after.m4_scratch_bytes <= small_cap

        # A small-scratch op stays retained (<= small_cap) without needless churn.
        as = Nx.broadcast(Nx.tensor(0.25, type: :bf16), {64, 64}) |> Nx.backend_copy(@gpu_backend)
        ws = Nx.broadcast(Nx.tensor(0.05, type: :bf16), {64, 64}) |> Nx.backend_copy(@gpu_backend)
        out_small = compiled_small.(as, ws, ws)
        {:ok, info_small} = GPU.memory_info()
        assert info_small.m4_scratch_bytes > 0
        assert info_small.m4_scratch_bytes <= small_cap

        assert :ok == Nx.backend_deallocate(out_uncapped)
        assert :ok == Nx.backend_deallocate(out_capped)
        assert :ok == Nx.backend_deallocate(out_small)
        assert :ok == Nx.backend_deallocate(a)
        assert :ok == Nx.backend_deallocate(w1)
        assert :ok == Nx.backend_deallocate(w2)
        assert :ok == Nx.backend_deallocate(as)
        assert :ok == Nx.backend_deallocate(ws)
      end
    end
  end

  describe "persistent CPU DeviceContext matmul and reduction identities" do
    test "executes CPU f64 matmul and M=1 / N=1 f32 matmuls cleanly without SIGSEGV" do
      a64 = Nx.iota({32, 64}, type: :f64) |> Nx.multiply(0.01)
      b64 = Nx.iota({64, 32}, type: :f64) |> Nx.multiply(0.01)

      out64 =
        Nx.Defn.jit_apply(&BenchOps.linear_f64/2, [a64, b64],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      ref64 = Nx.dot(a64, b64)
      assert Nx.all_close(out64, ref64, atol: 1.0e-9) |> Nx.to_number() == 1

      a_m1 = Nx.iota({1, 64}, type: :f32) |> Nx.multiply(0.05)
      b_m1 = Nx.iota({64, 32}, type: :f32) |> Nx.multiply(0.05)

      out_m1 =
        Nx.Defn.jit_apply(&BenchOps.linear_f64/2, [a_m1, b_m1],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert Nx.all_close(out_m1, Nx.dot(a_m1, b_m1), atol: 1.0e-4) |> Nx.to_number() == 1

      a_n1 = Nx.iota({32, 64}, type: :f32) |> Nx.multiply(0.05)
      b_n1 = Nx.iota({64, 1}, type: :f32) |> Nx.multiply(0.05)

      out_n1 =
        Nx.Defn.jit_apply(&BenchOps.linear_f64/2, [a_n1, b_n1],
          compiler: DarkFlameMaster,
          device: :cpu
        )

      assert Nx.all_close(out_n1, Nx.dot(a_n1, b_n1), atol: 1.0e-4) |> Nx.to_number() == 1
    end

    test "CPU reduce_max on negative values and reduce_min on positive values use exact identities" do
      x = Nx.tensor([[-5.0, -2.0, -9.0], [5.0, 2.0, 9.0]], type: :f32)

      {rmax, rmin} =
        Nx.Defn.jit_apply(&BenchOps.neg_reduce/1, [x], compiler: DarkFlameMaster, device: :cpu)

      assert Nx.to_flat_list(rmax) == [-2.0, 9.0]
      assert Nx.to_flat_list(rmin) == [-9.0, 2.0]
    end
  end
end
