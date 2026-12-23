defmodule DarkFlameMaster.Codegen.GPU.CudaGraph do
  @moduledoc false

  import DarkFlameMaster.Codegen.GPU.Common,
    only: [has_user_launch?: 1, strip_comptime_if_blocks: 1]

  @doc false
  def cuda_graph_eligible?(graph, launch_stmts, compiler_launches_blob) do
    has_incompatible_stage? =
      Enum.any?(graph.stages, fn
        {:io_call, _} -> true
        {:runtime_call, _} -> true
        {:cond, _} -> true
        {:while, _} -> true
        {:custom_kernel, %{spec: %{gpu_launch: gl}}} when is_binary(gl) -> true
        _ -> false
      end)

    has_user_launch? = Enum.any?(launch_stmts, &has_user_launch?/1)

    has_incompatible_call? =
      String.contains?(compiler_launches_blob, "enqueue_create_buffer") or
        String.contains?(compiler_launches_blob, "enqueue_copy_to")

    if has_incompatible_stage? or has_user_launch? or has_incompatible_call? do
      false
    else
      exec_stages =
        Enum.count(graph.stages, fn
          {:view_alias, _} -> false
          _ -> true
        end)

      if exec_stages >= 2 do
        true
      else
        unconditional = strip_comptime_if_blocks(compiler_launches_blob)

        launch_count =
          Regex.scan(
            ~r/(?:enqueue_function|enqueue_memset|enqueue_copy_from|vendor_blas\.|vendor_matmul\[|(?<![A-Za-z0-9_.])matmul[\[(]|batched_matmul\(|flash_attention\(|mha_gpu_naive\(|_dfm_gpu_dispatch_\d+\()/,
            unconditional
          )
          |> length()

        launch_count >= 2
      end
    end
  end

  @doc false
  def emit_cuda_graph_cache_structs(graph, scalar_only_ids) do
    num_in_slots = Enum.reduce(graph.inputs, 0, fn inp, acc -> max(acc, inp.slot + 1) end)
    num_out_slots = Enum.reduce(graph.outputs, 0, fn out, acc -> max(acc, out.slot + 1) end)
    num_dyn = length(graph.dynamic_dims)
    has_scalar_only? = MapSet.size(scalar_only_ids) > 0
    key_len = 2 + num_in_slots * if(has_scalar_only?, do: 2, else: 1) + num_out_slots + num_dyn
    has_loops? = num_in_slots > 0 or num_out_slots > 0 or num_dyn > 0

    match_in_lines =
      if num_in_slots > 0 do
        scalar_cmp =
          if has_scalar_only? do
            """
                        var _sb = scalars_ptr[unsafe_offset=_i] if _di == 0 else UInt64(0)
                        if kp[unsafe_offset=_pos] != _sb:
                            return False
                        _pos += 1
            """
            |> String.trim_trailing()
          else
            ""
          end

        [
          """
                  for _i in range(#{num_in_slots}):
                      var _di = dev_ins[unsafe_offset=_i]
                      var _ia = UInt64(0)
                      if _di != 0:
                          var _ri = Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(_di))
                          _ia = UInt64(Int(_ri[].unsafe_ptr()))
                      if kp[unsafe_offset=_pos] != _ia:
                          return False
                      _pos += 1
          """
          |> String.trim_trailing(),
          scalar_cmp
        ]
        |> Enum.reject(&(&1 == ""))
        |> Enum.join("\n")
      else
        ""
      end

    match_out_lines =
      if num_out_slots > 0 do
        """
                for _o in range(#{num_out_slots}):
                    var _do = dev_outs[unsafe_offset=_o]
                    var _oa = UInt64(0)
                    if _do != 0:
                        var _ro = Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(_do))
                        _oa = UInt64(Int(_ro[].unsafe_ptr()))
                    if kp[unsafe_offset=_pos] != _oa:
                        return False
                    _pos += 1
        """
        |> String.trim_trailing()
      else
        ""
      end

    match_dyn_lines =
      if num_dyn > 0 do
        """
                for _d in range(#{num_dyn}):
                    if kp[unsafe_offset=_pos] != UInt64(dims_ptr[unsafe_offset=_d]):
                        return False
                    _pos += 1
        """
        |> String.trim_trailing()
      else
        ""
      end

    store_in_lines =
      if num_in_slots > 0 do
        scalar_store =
          if has_scalar_only? do
            """
                        kp[unsafe_offset=_pos] = scalars_ptr[unsafe_offset=_i] if _di == 0 else UInt64(0)
                        _pos += 1
            """
            |> String.trim_trailing()
          else
            ""
          end

        [
          """
                  for _i in range(#{num_in_slots}):
                      var _di = dev_ins[unsafe_offset=_i]
                      var _ia = UInt64(0)
                      if _di != 0:
                          var _ri = Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(_di))
                          _ia = UInt64(Int(_ri[].unsafe_ptr()))
                      kp[unsafe_offset=_pos] = _ia
                      _pos += 1
          """
          |> String.trim_trailing(),
          scalar_store
        ]
        |> Enum.reject(&(&1 == ""))
        |> Enum.join("\n")
      else
        ""
      end

    store_out_lines =
      if num_out_slots > 0 do
        """
                for _o in range(#{num_out_slots}):
                    var _do = dev_outs[unsafe_offset=_o]
                    var _oa = UInt64(0)
                    if _do != 0:
                        var _ro = Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(_do))
                        _oa = UInt64(Int(_ro[].unsafe_ptr()))
                    kp[unsafe_offset=_pos] = _oa
                    _pos += 1
        """
        |> String.trim_trailing()
      else
        ""
      end

    store_dyn_lines =
      if num_dyn > 0 do
        """
                for _d in range(#{num_dyn}):
                    kp[unsafe_offset=_pos] = UInt64(dims_ptr[unsafe_offset=_d])
                    _pos += 1
        """
        |> String.trim_trailing()
      else
        ""
      end

    hash_in_lines =
      if num_in_slots > 0 do
        scalar_hash =
          if has_scalar_only? do
            """
                        var _sv = scalars_ptr[unsafe_offset=_i] if _di == 0 else UInt64(0)
                        _h = (_h ^ _sv) * UInt64(1099511628211)
            """
            |> String.trim_trailing()
          else
            ""
          end

        [
          """
                  for _i in range(#{num_in_slots}):
                      var _di = dev_ins[unsafe_offset=_i]
                      var _ia = UInt64(0)
                      if _di != 0:
                          var _ri = Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(_di))
                          _ia = UInt64(Int(_ri[].unsafe_ptr()))
                      _h = (_h ^ _ia) * UInt64(1099511628211)
          """
          |> String.trim_trailing(),
          scalar_hash
        ]
        |> Enum.reject(&(&1 == ""))
        |> Enum.join("\n")
      else
        ""
      end

    hash_out_lines =
      if num_out_slots > 0 do
        """
                for _o in range(#{num_out_slots}):
                    var _do = dev_outs[unsafe_offset=_o]
                    var _oa = UInt64(0)
                    if _do != 0:
                        var _ro = Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin](unsafe_from_address=Int(_do))
                        _oa = UInt64(Int(_ro[].unsafe_ptr()))
                    _h = (_h ^ _oa) * UInt64(1099511628211)
        """
        |> String.trim_trailing()
      else
        ""
      end

    hash_dyn_lines =
      if num_dyn > 0 do
        """
                for _d in range(#{num_dyn}):
                    _h = (_h ^ UInt64(dims_ptr[unsafe_offset=_d])) * UInt64(1099511628211)
        """
        |> String.trim_trailing()
      else
        ""
      end

    hash_body =
      [hash_in_lines, hash_out_lines, hash_dyn_lines]
      |> Enum.reject(&(&1 in [nil, ""]))
      |> Enum.join("\n")

    hash_tail = if hash_body == "", do: "", else: "\n" <> hash_body

    match_body =
      [
        if(has_loops?, do: "        var _pos = 2"),
        match_in_lines,
        match_out_lines,
        match_dyn_lines
      ]
      |> Enum.reject(&(&1 in [nil, ""]))
      |> Enum.join("\n")

    store_body =
      [
        if(has_loops?, do: "        var _pos = 2"),
        store_in_lines,
        store_out_lines,
        store_dyn_lines
      ]
      |> Enum.reject(&(&1 in [nil, ""]))
      |> Enum.join("\n")

    match_tail = if match_body == "", do: "", else: "\n" <> match_body
    store_tail = if store_body == "", do: "", else: "\n" <> store_body

    """
    struct _DfmCgSlot(Movable):
        var valid: Bool
        var key_hash: UInt64
        var ctx_addr: UInt64
        var last_used: Int64
        var key_addr: UInt64
        var graph: Optional[DeviceGraph]

        def __init__(out self):
            self.valid = False
            self.key_hash = UInt64(0)
            self.ctx_addr = UInt64(0)
            self.last_used = Int64(0)
            self.key_addr = UInt64(0)
            self.graph = None

        def __deinit__(deinit self):
            if self.key_addr != 0:
                Pointer[UInt64, MutAnyOrigin](unsafe_from_address=Int(self.key_addr)).unsafe_free()

        def matches(
            self,
            key_hash: UInt64,
            ctx_addr: UInt64,
            sptr_addr: UInt64,
            dev_ins: Pointer[UInt64, MutAnyOrigin],
            dev_outs: Pointer[UInt64, MutAnyOrigin],
            scalars_ptr: Pointer[UInt64, MutAnyOrigin],
            dims_ptr: Pointer[Int64, MutAnyOrigin],
        ) -> Bool:
            if not self.valid or self.key_hash != key_hash or self.ctx_addr != ctx_addr or self.key_addr == 0:
                return False
            var kp = Pointer[UInt64, MutAnyOrigin](unsafe_from_address=Int(self.key_addr))
            if kp[unsafe_offset=0] != ctx_addr:
                return False
            if kp[unsafe_offset=1] != sptr_addr:
                return False#{match_tail}
            return True

        def store_key(
            mut self,
            key_hash: UInt64,
            ctx_addr: UInt64,
            sptr_addr: UInt64,
            dev_ins: Pointer[UInt64, MutAnyOrigin],
            dev_outs: Pointer[UInt64, MutAnyOrigin],
            scalars_ptr: Pointer[UInt64, MutAnyOrigin],
            dims_ptr: Pointer[Int64, MutAnyOrigin],
        ):
            self.key_hash = key_hash
            self.ctx_addr = ctx_addr
            var kp: Pointer[UInt64, MutAnyOrigin]
            if self.key_addr == 0:
                kp = alloc(Layout[UInt64](length=#{key_len})).unsafe_leak()
                self.key_addr = UInt64(Int(kp))
            else:
                kp = Pointer[UInt64, MutAnyOrigin](unsafe_from_address=Int(self.key_addr))
            kp[unsafe_offset=0] = ctx_addr
            kp[unsafe_offset=1] = sptr_addr#{store_tail}

    struct _DfmCgCache(Movable):
        var enabled: Atomic[Int32]
        var fail_count: Int32
        var lock: Atomic[Int32]
        var tick: Int64
        var capacity: Int
        var stats_enabled: Bool
        var warmed_0: UInt64
        var warmed_1: UInt64
        var warmed_2: UInt64
        var warmed_3: UInt64
        var warmed_4: UInt64
        var warmed_5: UInt64
        var warmed_6: UInt64
        var warmed_7: UInt64
        var seen_addr: UInt64
        var seen_capacity: Int
        var seen_next: Int
        var slot_hashes_addr: UInt64
        var slots_addr: UInt64
        var hits: Int64
        var misses: Int64
        var admit_rejects: Int64
        var captures: Int64
        var evictions: Int64
        var no_victim: Int64
        var failures: Int64
        var lock_contended: Atomic[Int64]

        def __init__(out self):
            var _env = getenv("DFM_CUDA_GRAPH", "1").strip().lower()
            var _en = (
                Int32(0)
                if (_env == "0" or _env == "false" or _env == "off" or _env == "no")
                else Int32(1)
            )
            var _cap = 128
            var _cap_env = getenv("DFM_CUDA_GRAPH_CACHE_SIZE", "").strip()
            if _cap_env != "":
                try:
                    _cap = Int(_cap_env)
                except:
                    _cap = 128
            if _cap < 4:
                _cap = 4
            elif _cap > 256:
                _cap = 256
            var _stats_env = getenv("DFM_CUDA_GRAPH_STATS", "0").strip().lower()
            self.enabled = Atomic[Int32](_en)
            self.fail_count = Int32(0)
            self.lock = Atomic[Int32](Int32(0))
            self.tick = Int64(0)
            self.capacity = _cap
            self.stats_enabled = (
                _stats_env == "1"
                or _stats_env == "true"
                or _stats_env == "on"
                or _stats_env == "yes"
            )
            self.warmed_0 = UInt64(0)
            self.warmed_1 = UInt64(0)
            self.warmed_2 = UInt64(0)
            self.warmed_3 = UInt64(0)
            self.warmed_4 = UInt64(0)
            self.warmed_5 = UInt64(0)
            self.warmed_6 = UInt64(0)
            self.warmed_7 = UInt64(0)
            self.seen_next = 0
            if _en == Int32(0):
                self.seen_capacity = 0
                self.seen_addr = UInt64(0)
                self.slot_hashes_addr = UInt64(0)
                self.slots_addr = UInt64(0)
            else:
                var _seen_cap = _cap
                self.seen_capacity = _seen_cap
                var _seen_p = alloc(Layout[UInt64](length=_seen_cap)).unsafe_leak()
                var _hashes_p = alloc(Layout[UInt64](length=_cap)).unsafe_leak()
                var _slots_p = alloc(Layout[_DfmCgSlot](length=_cap)).unsafe_leak()
                for _i in range(_seen_cap):
                    _seen_p[unsafe_offset=_i] = UInt64(0)
                for _i in range(_cap):
                    _hashes_p[unsafe_offset=_i] = UInt64(0)
                    _slots_p.unsafe_offset(_i).unsafe_write(_DfmCgSlot())
                self.seen_addr = UInt64(Int(_seen_p))
                self.slot_hashes_addr = UInt64(Int(_hashes_p))
                self.slots_addr = UInt64(Int(_slots_p))
            self.hits = Int64(0)
            self.misses = Int64(0)
            self.admit_rejects = Int64(0)
            self.captures = Int64(0)
            self.evictions = Int64(0)
            self.no_victim = Int64(0)
            self.failures = Int64(0)
            self.lock_contended = Atomic[Int64](Int64(0))

        def print_stats(self):
            print(
                "[dfm.cuda_graph] cap=",
                self.capacity,
                " hits=",
                self.hits,
                " misses=",
                self.misses,
                " admit_rejects=",
                self.admit_rejects,
                " captures=",
                self.captures,
                " evictions=",
                self.evictions,
                " no_victim=",
                self.no_victim,
                " failures=",
                self.failures,
                " lock_contended=",
                self.lock_contended.load(),
                sep="",
            )

        def __deinit__(deinit self):
            if self.stats_enabled:
                self.print_stats()
            if self.slots_addr != 0:
                var sp = Pointer[_DfmCgSlot, MutAnyOrigin](unsafe_from_address=Int(self.slots_addr))
                for _i in range(self.capacity):
                    sp.unsafe_offset(_i).unsafe_deinit_pointee()
                sp.unsafe_free()
            if self.slot_hashes_addr != 0:
                Pointer[UInt64, MutAnyOrigin](unsafe_from_address=Int(self.slot_hashes_addr)).unsafe_free()
            if self.seen_addr != 0:
                Pointer[UInt64, MutAnyOrigin](unsafe_from_address=Int(self.seen_addr)).unsafe_free()

        def compute_hash(
            self,
            ctx_addr: UInt64,
            sptr_addr: UInt64,
            dev_ins: Pointer[UInt64, MutAnyOrigin],
            dev_outs: Pointer[UInt64, MutAnyOrigin],
            scalars_ptr: Pointer[UInt64, MutAnyOrigin],
            dims_ptr: Pointer[Int64, MutAnyOrigin],
        ) -> UInt64:
            var _h = UInt64(14695981039346656037)
            _h = (_h ^ ctx_addr) * UInt64(1099511628211)
            _h = (_h ^ sptr_addr) * UInt64(1099511628211)#{hash_tail}
            _h |= UInt64(1)
            return _h

        def admit_hash(mut self, key_hash: UInt64, count_reject: Bool) -> Bool:
            var seen_p = Pointer[UInt64, MutAnyOrigin](unsafe_from_address=Int(self.seen_addr))
            for _i in range(self.seen_capacity):
                if seen_p[unsafe_offset=_i] == key_hash:
                    return True
            seen_p[unsafe_offset=self.seen_next] = key_hash
            self.seen_next += 1
            if self.seen_next >= self.seen_capacity:
                self.seen_next = 0
            if count_reject:
                self.admit_rejects += Int64(1)
            return False

        def is_warmed(self, ctx_addr: UInt64) -> Bool:
            return (
                self.warmed_0 == ctx_addr
                or self.warmed_1 == ctx_addr
                or self.warmed_2 == ctx_addr
                or self.warmed_3 == ctx_addr
                or self.warmed_4 == ctx_addr
                or self.warmed_5 == ctx_addr
                or self.warmed_6 == ctx_addr
                or self.warmed_7 == ctx_addr
            )

        def mark_warmed(mut self, ctx_addr: UInt64):
            if self.warmed_0 == 0 or self.warmed_0 == ctx_addr:
                self.warmed_0 = ctx_addr
            elif self.warmed_1 == 0 or self.warmed_1 == ctx_addr:
                self.warmed_1 = ctx_addr
            elif self.warmed_2 == 0 or self.warmed_2 == ctx_addr:
                self.warmed_2 = ctx_addr
            elif self.warmed_3 == 0 or self.warmed_3 == ctx_addr:
                self.warmed_3 = ctx_addr
            elif self.warmed_4 == 0 or self.warmed_4 == ctx_addr:
                self.warmed_4 = ctx_addr
            elif self.warmed_5 == 0 or self.warmed_5 == ctx_addr:
                self.warmed_5 = ctx_addr
            elif self.warmed_6 == 0 or self.warmed_6 == ctx_addr:
                self.warmed_6 = ctx_addr
            elif self.warmed_7 == 0 or self.warmed_7 == ctx_addr:
                self.warmed_7 = ctx_addr
            else:
                self.warmed_0 = ctx_addr

        def record_failure(mut self):
            self.failures += Int64(1)
            self.fail_count += Int32(1)
            if self.fail_count >= Int32(4):
                self.enabled.store(Int32(0))

        def try_replay(
            mut self,
            key_hash: UInt64,
            ctx_addr: UInt64,
            sptr_addr: UInt64,
            dev_ins: Pointer[UInt64, MutAnyOrigin],
            dev_outs: Pointer[UInt64, MutAnyOrigin],
            scalars_ptr: Pointer[UInt64, MutAnyOrigin],
            dims_ptr: Pointer[Int64, MutAnyOrigin],
        ) -> Int32:
            var hp = Pointer[UInt64, MutAnyOrigin](unsafe_from_address=Int(self.slot_hashes_addr))
            var sp = Pointer[_DfmCgSlot, MutAnyOrigin](unsafe_from_address=Int(self.slots_addr))
            for _i in range(self.capacity):
                if hp[unsafe_offset=_i] != key_hash:
                    continue
                if sp[unsafe_offset=_i].matches(key_hash, ctx_addr, sptr_addr, dev_ins, dev_outs, scalars_ptr, dims_ptr):
                    self.tick += Int64(1)
                    sp[unsafe_offset=_i].last_used = self.tick
                    try:
                        sp[unsafe_offset=_i].graph.value().replay()
                        self.hits += Int64(1)
                        return Int32(1)
                    except:
                        hp[unsafe_offset=_i] = UInt64(0)
                        sp[unsafe_offset=_i].valid = False
                        sp[unsafe_offset=_i].graph = None
                        self.record_failure()
                        return Int32(-1)
            self.misses += Int64(1)
            return Int32(0)

        def pick_victim(self, ctx_addr: UInt64) -> Int:
            var sp = Pointer[_DfmCgSlot, MutAnyOrigin](unsafe_from_address=Int(self.slots_addr))
            for _i in range(self.capacity):
                if not sp[unsafe_offset=_i].valid:
                    return _i
            var vic = -1
            var best = Int64(0)
            for _i in range(self.capacity):
                if sp[unsafe_offset=_i].ctx_addr == ctx_addr:
                    var lu = sp[unsafe_offset=_i].last_used
                    if vic < 0 or lu < best:
                        best = lu
                        vic = _i
            return vic

        def store_and_replay(
            mut self,
            vic: Int,
            var g: DeviceGraph,
            key_hash: UInt64,
            ctx_addr: UInt64,
            sptr_addr: UInt64,
            dev_ins: Pointer[UInt64, MutAnyOrigin],
            dev_outs: Pointer[UInt64, MutAnyOrigin],
            scalars_ptr: Pointer[UInt64, MutAnyOrigin],
            dims_ptr: Pointer[Int64, MutAnyOrigin],
        ) raises:
            var hp = Pointer[UInt64, MutAnyOrigin](unsafe_from_address=Int(self.slot_hashes_addr))
            var sp = Pointer[_DfmCgSlot, MutAnyOrigin](unsafe_from_address=Int(self.slots_addr))
            var was_valid = sp[unsafe_offset=vic].valid
            self.tick += Int64(1)
            hp[unsafe_offset=vic] = UInt64(0)
            sp[unsafe_offset=vic].valid = False
            sp[unsafe_offset=vic].store_key(key_hash, ctx_addr, sptr_addr, dev_ins, dev_outs, scalars_ptr, dims_ptr)
            sp[unsafe_offset=vic].last_used = self.tick
            sp[unsafe_offset=vic].graph = Optional[DeviceGraph](g^)
            if was_valid:
                self.evictions += Int64(1)
            try:
                sp[unsafe_offset=vic].graph.value().replay()
            except e:
                sp[unsafe_offset=vic].graph = None
                raise e^
            hp[unsafe_offset=vic] = key_hash
            sp[unsafe_offset=vic].valid = True
            self.captures += Int64(1)
    """
    |> String.trim_trailing()
  end
end
