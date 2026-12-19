defmodule DarkFlameMasterFormal.BackingOriginProofsTest do
  use ExUnit.Case, async: true
  use Lynx.Case

  alias DarkFlameMaster.DLPack

  # Models c_src/dfm_nif.c 3-state DfmBackingOrigin ownership, donation, retirement,
  # to_binary copy safety, GPU DLPack v1.0 READ_ONLY export, and the full starvation-free
  # DLPack capsule state machine across arbitrary-length event traces.

  @doc false
  def tracked_bytes(:owned, alloc_bytes) when is_integer(alloc_bytes) and alloc_bytes >= 0,
    do: alloc_bytes

  def tracked_bytes(:borrowed, _alloc_bytes), do: 0
  def tracked_bytes(:dlpack, _alloc_bytes), do: 0
  def tracked_bytes(_, _), do: 0

  @doc false
  def can_donate?(:owned, _writable, buf_nbytes, out_size, alloc_bytes, out_alloc)
      when is_integer(buf_nbytes) and is_integer(out_size) and
             is_integer(alloc_bytes) and is_integer(out_alloc) do
    buf_nbytes == out_size and alloc_bytes >= out_alloc
  end

  def can_donate?(:borrowed, true, buf_nbytes, out_size, alloc_bytes, _out_alloc)
      when is_integer(buf_nbytes) and is_integer(out_size) and is_integer(alloc_bytes) do
    buf_nbytes == out_size and alloc_bytes >= out_size
  end

  def can_donate?(:borrowed, false, _buf_nbytes, _out_size, _alloc_bytes, _out_alloc), do: false
  def can_donate?(:dlpack, _writable, _buf_nbytes, _out_size, _alloc_bytes, _out_alloc), do: false
  def can_donate?(_, _, _, _, _, _), do: false

  @doc false
  def retire_action(_origin, refcount, _done?) when is_integer(refcount) and refcount > 0,
    do: :keep_live

  def retire_action(_origin, refcount, false) when is_integer(refcount), do: :defer_until_sync
  def retire_action(:owned, refcount, true) when is_integer(refcount), do: :push_to_pool

  def retire_action(:borrowed, refcount, true) when is_integer(refcount),
    do: :destroy_wrapper_only

  def retire_action(:dlpack, refcount, true) when is_integer(refcount),
    do: :destroy_wrapper_then_deleter

  def retire_action(_, _, _), do: :invalid

  @doc false
  def to_binary_mode(:owned, true), do: :resource_binary
  def to_binary_mode(:dlpack, true), do: :resource_binary
  def to_binary_mode(:borrowed, _full_copy?), do: :copy
  def to_binary_mode(_, _), do: :copy

  # DLPack v1.0 GPU export flags: immutable Elixir tensors always set DLPACK_FLAG_BITMASK_READ_ONLY (1).
  @doc false
  def gpu_v1_export_flags(:owned, _writable), do: 1
  def gpu_v1_export_flags(:borrowed, _writable), do: 1
  def gpu_v1_export_flags(:dlpack, _writable), do: 1
  def gpu_v1_export_flags(_, _), do: 1

  # Full starvation-free DLPack capsule state machine matching c_src/dfm_nif.c:
  # State tuple: {tag, readers, writer_wait?, deleter_calls}
  #   tag in [:unconsumed, :claiming, :consumed]
  #   readers >= 0 (active concurrent inspect/address readers)
  #   writer_wait? (DFM_CAP_WRITER_WAIT bit blocking new reader admission)
  #   deleter_calls in [0, 1]
  @doc false
  def capsule_inv({:unconsumed, r, ww, 0})
      when is_integer(r) and r >= 0 and is_boolean(ww),
      do: true

  def capsule_inv({:claiming, 0, false, 0}), do: true
  def capsule_inv({:consumed, 0, false, 0}), do: true
  def capsule_inv({:consumed, 0, false, 1}), do: true
  def capsule_inv(_), do: false

  @doc false
  def capsule_transition({:unconsumed, r, false, 0}, :inspect_enter)
      when is_integer(r) and r >= 0 do
    {:unconsumed, r + 1, false, 0}
  end

  def capsule_transition({:unconsumed, r, ww, 0}, :inspect_exit)
      when is_integer(r) and r > 0 and is_boolean(ww) do
    {:unconsumed, r - 1, ww, 0}
  end

  def capsule_transition({:unconsumed, 0, false, 0}, :request_claim) do
    {:claiming, 0, false, 0}
  end

  def capsule_transition({:unconsumed, r, false, 0}, :request_claim)
      when is_integer(r) and r > 0 do
    {:unconsumed, r, true, 0}
  end

  def capsule_transition({:unconsumed, 0, true, 0}, :finish_claim) do
    {:claiming, 0, false, 0}
  end

  def capsule_transition({:unconsumed, 0, false, 0}, :take) do
    {:consumed, 0, false, 0}
  end

  def capsule_transition({:unconsumed, 0, false, 0}, :mark_consumed) do
    {:consumed, 0, false, 0}
  end

  def capsule_transition({:unconsumed, 0, ww, 0}, :gc_dtor) when is_boolean(ww) do
    {:consumed, 0, false, 1}
  end

  def capsule_transition({:claiming, 0, false, 0}, :abort_claim) do
    {:unconsumed, 0, false, 0}
  end

  def capsule_transition({:claiming, 0, false, 0}, :commit_zero_copy) do
    {:consumed, 0, false, 0}
  end

  def capsule_transition({:claiming, 0, false, 0}, :commit_copy) do
    {:consumed, 0, false, 1}
  end

  def capsule_transition({:claiming, 0, false, 0}, :gc_dtor) do
    {:consumed, 0, false, 1}
  end

  def capsule_transition(state, _event), do: state

  @doc false
  def proper_list?([]), do: true
  def proper_list?([_ | rest]), do: proper_list?(rest)
  def proper_list?(_), do: false

  @doc false
  def run_capsule_trace(state, []), do: state

  def run_capsule_trace(state, [ev | rest]) do
    run_capsule_trace(capsule_transition(state, ev), rest)
  end

  @doc false
  def dlpack_roundtrip_dtype(nx_type) do
    case DLPack.nx_type_to_dlpack(nx_type) do
      {:ok, code, bits} -> DLPack.dlpack_to_nx_type(code, bits, 1)
      err -> err
    end
  end

  @doc false
  def supported_nx_dtype?({:s, 8}), do: true
  def supported_nx_dtype?({:s, 16}), do: true
  def supported_nx_dtype?({:s, 32}), do: true
  def supported_nx_dtype?({:s, 64}), do: true
  def supported_nx_dtype?({:u, 8}), do: true
  def supported_nx_dtype?({:u, 16}), do: true
  def supported_nx_dtype?({:u, 32}), do: true
  def supported_nx_dtype?({:u, 64}), do: true
  def supported_nx_dtype?({:f, 16}), do: true
  def supported_nx_dtype?({:f, 32}), do: true
  def supported_nx_dtype?({:f, 64}), do: true
  def supported_nx_dtype?({:bf, 16}), do: true
  def supported_nx_dtype?({:c, 64}), do: true
  def supported_nx_dtype?({:c, 128}), do: true
  def supported_nx_dtype?({:f8_e4m3fn, 8}), do: true
  def supported_nx_dtype?({:f, 8}), do: true
  def supported_nx_dtype?(_), do: false

  laws "3-state DfmBackingOrigin ownership, DLPack v1.0 flags, dtype bijection, and inductive capsule traces" do
    cutoff &ArgumentError.exception/1
    cutoff &String.Chars.to_string/1
    cutoff IO
    cutoff Inspect.Algebra
    cutoff Range
    cutoff_impls Enumerable, except: [List, Map]

    law foreign_origins_excluded_from_memory_limit(origin, alloc_bytes),
      requires: (origin == :borrowed or origin == :dlpack) and is_integer(alloc_bytes),
      ensures:
        DarkFlameMasterFormal.BackingOriginProofsTest.tracked_bytes(origin, alloc_bytes) == 0,
      proof: ~LEAN"""
      unfold «foreign_origins_excluded_from_memory_limit:requires/2» at requires
      cases origin <;> simp at requires
      rename_i a
      by_cases h1 : a = "borrowed"
      · subst h1
        simp [«foreign_origins_excluded_from_memory_limit:ensures/2»,
              Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«tracked_bytes/2»]
      · by_cases h2 : a = "dlpack"
        · subst h2
          simp [«foreign_origins_excluded_from_memory_limit:ensures/2»,
                Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«tracked_bytes/2»]
        · simp [h1, h2] at requires
      """

    law borrowed_readonly_never_donatable(buf_nbytes, out_size, alloc_bytes, out_alloc),
      requires:
        is_integer(buf_nbytes) and is_integer(out_size) and
          is_integer(alloc_bytes) and is_integer(out_alloc),
      ensures:
        DarkFlameMasterFormal.BackingOriginProofsTest.can_donate?(
          :borrowed,
          false,
          buf_nbytes,
          out_size,
          alloc_bytes,
          out_alloc
        ) == false,
      proof: ~LEAN"""
      simp [«borrowed_readonly_never_donatable:ensures/4»,
            Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«can_donate?/6»]
      """

    law dlpack_never_donatable(writable, buf_nbytes, out_size, alloc_bytes, out_alloc),
      requires:
        is_boolean(writable) and is_integer(buf_nbytes) and is_integer(out_size) and
          is_integer(alloc_bytes) and is_integer(out_alloc),
      ensures:
        DarkFlameMasterFormal.BackingOriginProofsTest.can_donate?(
          :dlpack,
          writable,
          buf_nbytes,
          out_size,
          alloc_bytes,
          out_alloc
        ) == false,
      proof: ~LEAN"""
      simp [«dlpack_never_donatable:ensures/5»,
            Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«can_donate?/6»]
      """

    law borrowed_writable_donates_exact_size(nbytes, alloc_bytes, out_alloc),
      requires:
        is_integer(nbytes) and is_integer(alloc_bytes) and is_integer(out_alloc) and
          nbytes > 0 and alloc_bytes >= nbytes,
      ensures:
        DarkFlameMasterFormal.BackingOriginProofsTest.can_donate?(
          :borrowed,
          true,
          nbytes,
          nbytes,
          alloc_bytes,
          out_alloc
        ) == true,
      proof: ~LEAN"""
      unfold «borrowed_writable_donates_exact_size:requires/3» at requires
      cases nbytes <;> simp at requires
      cases alloc_bytes <;> simp at requires
      cases out_alloc <;> simp at requires
      rename_i n a oa
      obtain ⟨_, hge⟩ := requires
      simp [«borrowed_writable_donates_exact_size:ensures/3»,
            Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«can_donate?/6», hge]
      """

    law foreign_origins_never_return_to_pool(origin, refcount, done?),
      requires:
        (origin == :borrowed or origin == :dlpack) and
          is_integer(refcount) and is_boolean(done?),
      ensures:
        DarkFlameMasterFormal.BackingOriginProofsTest.retire_action(origin, refcount, done?) !=
          :push_to_pool,
      proof: ~LEAN"""
      unfold «foreign_origins_never_return_to_pool:requires/3» at requires
      cases origin with
      | atom oa =>
        cases refcount with
        | integer rc =>
          cases done? with
          | atom da =>
            by_cases hrc : rc > 0
            · simp [«foreign_origins_never_return_to_pool:ensures/3»,
                    Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«retire_action/3»,
                    Erlang.erlang.«/=/2», hrc]
            · by_cases hdf : da = "false"
              · subst hdf
                simp [«foreign_origins_never_return_to_pool:ensures/3»,
                      Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«retire_action/3»,
                      Erlang.erlang.«/=/2», hrc]
              · by_cases hd : da = "true"
                · subst hd
                  by_cases h1 : oa = "borrowed"
                  · subst h1
                    simp [«foreign_origins_never_return_to_pool:ensures/3»,
                          Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«retire_action/3»,
                          Erlang.erlang.«/=/2», hrc]
                  · by_cases h2 : oa = "dlpack"
                    · subst h2
                      simp [«foreign_origins_never_return_to_pool:ensures/3»,
                            Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«retire_action/3»,
                            Erlang.erlang.«/=/2», hrc]
                    · simp [h1, h2] at requires
                · simp [hd, hdf] at requires
          | _ => simp at requires
        | _ => simp at requires
      | _ => simp at requires
      """

    law dlpack_deleter_never_runs_while_inflight_or_live(refcount, done?),
      requires:
        is_integer(refcount) and is_boolean(done?) and
          (refcount > 0 or done? == false),
      ensures:
        DarkFlameMasterFormal.BackingOriginProofsTest.retire_action(:dlpack, refcount, done?) !=
          :destroy_wrapper_then_deleter,
      proof: ~LEAN"""
      unfold «dlpack_deleter_never_runs_while_inflight_or_live:requires/2» at requires
      cases refcount with
      | integer rc =>
        cases done? with
        | atom da =>
          by_cases hrc : rc > 0
          · simp [«dlpack_deleter_never_runs_while_inflight_or_live:ensures/2»,
                  Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«retire_action/3»,
                  Erlang.erlang.«/=/2», hrc]
          · by_cases hdf : da = "false"
            · subst hdf
              simp [«dlpack_deleter_never_runs_while_inflight_or_live:ensures/2»,
                    Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«retire_action/3»,
                    Erlang.erlang.«/=/2», hrc]
            · simp [hrc, hdf, Erlang.erlang.«==/2»] at requires
        | _ => simp at requires
      | _ => simp at requires
      """

    law dlpack_deleter_runs_once_quiescent(refcount),
      requires: is_integer(refcount) and refcount <= 0,
      ensures:
        DarkFlameMasterFormal.BackingOriginProofsTest.retire_action(:dlpack, refcount, true) ==
          :destroy_wrapper_then_deleter,
      proof: ~LEAN"""
      unfold «dlpack_deleter_runs_once_quiescent:requires/1» at requires
      cases refcount <;> simp at requires
      rename_i rc
      have hnotgt : ¬(rc > 0) := by omega
      simp [«dlpack_deleter_runs_once_quiescent:ensures/1»,
            Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«retire_action/3»,
            Erlang.erlang.«==/2», hnotgt]
      """

    law borrowed_to_binary_always_copies(full?),
      requires: is_boolean(full?),
      ensures:
        DarkFlameMasterFormal.BackingOriginProofsTest.to_binary_mode(:borrowed, full?) == :copy,
      proof: ~LEAN"""
      simp [«borrowed_to_binary_always_copies:ensures/1»,
            Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«to_binary_mode/2»]
      """

    law gpu_v1_export_always_read_only(origin, writable),
      requires:
        (origin == :owned or origin == :borrowed or origin == :dlpack) and
          is_boolean(writable),
      ensures:
        DarkFlameMasterFormal.BackingOriginProofsTest.gpu_v1_export_flags(origin, writable) == 1,
      proof: ~LEAN"""
      unfold «gpu_v1_export_always_read_only:requires/2» at requires
      cases origin with
      | atom a =>
        by_cases h1 : a = "owned"
        · subst h1
          simp [«gpu_v1_export_always_read_only:ensures/2»,
                Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«gpu_v1_export_flags/2»]
        · by_cases h2 : a = "borrowed"
          · subst h2
            simp [«gpu_v1_export_always_read_only:ensures/2»,
                  Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«gpu_v1_export_flags/2»]
          · by_cases h3 : a = "dlpack"
            · subst h3
              simp [«gpu_v1_export_always_read_only:ensures/2»,
                    Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«gpu_v1_export_flags/2»]
            · simp [Erlang.erlang.«==/2», h1, h2, h3] at requires
      | _ => simp [Erlang.erlang.«==/2»] at requires
      """

    law writer_wait_blocks_new_readers(readers),
      requires: is_integer(readers) and readers >= 0,
      ensures:
        DarkFlameMasterFormal.BackingOriginProofsTest.capsule_transition(
          {:unconsumed, readers, true, 0},
          :inspect_enter
        ) == {:unconsumed, readers, true, 0},
      proof: ~LEAN"""
      simp [«writer_wait_blocks_new_readers:ensures/1»,
            Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»]
      """

    law capsule_trace_preserves_deleter_at_most_once(events),
      requires: DarkFlameMasterFormal.BackingOriginProofsTest.proper_list?(events),
      ensures:
        DarkFlameMasterFormal.BackingOriginProofsTest.capsule_inv(
          DarkFlameMasterFormal.BackingOriginProofsTest.run_capsule_trace(
            {:unconsumed, 0, false, 0},
            events
          )
        ) == true,
      proof: ~LEAN"""
      unfold «capsule_trace_preserves_deleter_at_most_once:requires/1» at requires
      have h_step_do : ∀ s ev,
          Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1» s =
            Except.ok (Lynx.Term.atom "true") →
          (do
            let s' ← Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2» s ev
            Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1» s') =
            Except.ok (Lynx.Term.atom "true") := by
        intro s ev hinv
        have hinv_split := hinv
        unfold Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1» at hinv_split
        split at hinv_split
        · rename_i r_t ww_t
          cases r_t with
          | integer r =>
            cases ww_t with
            | atom ww =>
              simp at hinv_split
              have hr0 : r ≥ 0 := by
                by_cases hr : r ≥ 0
                · exact hr
                · simp [hr] at hinv_split
              have hww : ww = "true" ∨ ww = "false" := by
                by_cases ht : ww = "true"
                · exact Or.inl ht
                · by_cases hf : ww = "false"
                  · exact Or.inr hf
                  · simp [hr0, ht, hf] at hinv_split
              cases ev with
              | atom ea =>
                by_cases he1 : ea = "inspect_enter"
                · subst he1
                  rcases hww with rfl | rfl
                  · simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                          Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1», hr0]
                  · have hr1 : r + 1 ≥ 0 := by omega
                    simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                          Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1», hr0, hr1]
                · by_cases he2 : ea = "inspect_exit"
                  · subst he2
                    rcases hww with rfl | rfl
                    · by_cases hrg : r > 0
                      · have hr1 : 1 ≤ r := by omega
                        simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                              Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1», hrg, hr1]
                      · simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                              Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1», hrg, hr0]
                    · by_cases hrg : r > 0
                      · have hr1 : 1 ≤ r := by omega
                        simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                              Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1», hrg, hr1]
                      · simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                              Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1», hrg, hr0]
                  · by_cases he3 : ea = "request_claim"
                    · subst he3
                      rcases hww with rfl | rfl
                      · simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                              Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1», hr0]
                      · by_cases hr0eq : r = 0
                        · subst hr0eq
                          simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                                Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1»]
                        · have hrg : r > 0 := by omega
                          simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                                Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1», hr0eq, hrg, hr0]
                    · by_cases he4 : ea = "finish_claim"
                      · subst he4
                        rcases hww with rfl | rfl
                        · by_cases hr0eq : r = 0
                          · subst hr0eq
                            simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                                  Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1»]
                          · simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                                  Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1», hr0eq, hr0]
                        · simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                                Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1», hr0]
                      · by_cases he5 : ea = "take"
                        · subst he5
                          rcases hww with rfl | rfl
                          · simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                                  Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1», hr0]
                          · by_cases hr0eq : r = 0
                            · subst hr0eq
                              simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                                    Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1»]
                            · simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                                    Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1», hr0eq, hr0]
                        · by_cases he6 : ea = "mark_consumed"
                          · subst he6
                            rcases hww with rfl | rfl
                            · simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                                    Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1», hr0]
                            · by_cases hr0eq : r = 0
                              · subst hr0eq
                                simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                                      Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1»]
                              · simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                                      Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1», hr0eq, hr0]
                          · by_cases he7 : ea = "gc_dtor"
                            · subst he7
                              rcases hww with rfl | rfl
                              · by_cases hr0eq : r = 0
                                · subst hr0eq
                                  simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                                        Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1»]
                                · simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                                        Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1», hr0eq, hr0]
                              · by_cases hr0eq : r = 0
                                · subst hr0eq
                                  simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                                        Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1»]
                                · simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                                        Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1», hr0eq, hr0]
                            · simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                                    he1, he2, he3, he4, he5, he6, he7, hinv]
              | _ =>
                simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2», hinv]
            | _ => simp at hinv_split
          | _ => simp at hinv_split
        · split at hinv_split
          · cases ev with
            | atom ea =>
              by_cases he1 : ea = "abort_claim"
              · subst he1
                simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                      Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1»]
              · by_cases he2 : ea = "commit_zero_copy"
                · subst he2
                  simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                        Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1»]
                · by_cases he3 : ea = "commit_copy"
                  · subst he3
                    simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                          Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1»]
                  · by_cases he4 : ea = "gc_dtor"
                    · subst he4
                      simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                            Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1»]
                    · simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                            he1, he2, he3, he4, hinv]
            | _ =>
              simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2», hinv]
          · simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2», hinv]
          · simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2», hinv]
          · simp at hinv_split

      have h_step : ∀ s ev,
          Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1» s =
            Except.ok (Lynx.Term.atom "true") →
          ∃ s',
            Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2» s ev =
              Except.ok s' ∧
            Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1» s' =
              Except.ok (Lynx.Term.atom "true") := by
        intro s ev hinv
        have hdo := h_step_do s ev hinv
        cases htr : Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2» s ev with
        | error e => simp [htr] at hdo
        | ok s' => exact ⟨s', rfl, by simpa [htr] using hdo⟩

      have h_trace : ∀ evs s,
          Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«proper_list?/1» evs =
            Except.ok (Lynx.Term.atom "true") →
          Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1» s =
            Except.ok (Lynx.Term.atom "true") →
          ∃ s_end,
            Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«run_capsule_trace/2» s evs =
              Except.ok s_end ∧
            Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1» s_end =
              Except.ok (Lynx.Term.atom "true") := by
        intro evs
        induction evs with
        | nil =>
          intro s _ hinv
          exact ⟨s, by simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«run_capsule_trace/2»], hinv⟩
        | cons ev rest _ih_ev ih_rest =>
          intro s hprop hinv
          have hprop_rest :
              Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«proper_list?/1» rest =
                Except.ok (Lynx.Term.atom "true") := by
            simpa [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«proper_list?/1»] using hprop
          obtain ⟨s1, htr1, hinv1⟩ := h_step s ev hinv
          obtain ⟨s_end, htr_rest, hinv_end⟩ := ih_rest s1 hprop_rest hinv1
          refine ⟨s_end, ?_, hinv_end⟩
          simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«run_capsule_trace/2», htr1, htr_rest]
        | _ =>
          intro s hprop _
          simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«proper_list?/1»] at hprop

      have h_init :
          Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1»
            (Lynx.Term.tuple #[Lynx.Term.atom "unconsumed", Lynx.Term.integer 0,
                               Lynx.Term.atom "false", Lynx.Term.integer 0]) =
            Except.ok (Lynx.Term.atom "true") := by
        simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_inv/1»]

      obtain ⟨s_end, hrun, hinv_end⟩ := h_trace events _ requires h_init
      simp [«capsule_trace_preserves_deleter_at_most_once:ensures/1», hrun, hinv_end]
      """

    law consumed_capsule_trace_absorbing(dc, events),
      requires:
        is_integer(dc) and (dc == 0 or dc == 1) and
          DarkFlameMasterFormal.BackingOriginProofsTest.proper_list?(events),
      ensures:
        DarkFlameMasterFormal.BackingOriginProofsTest.run_capsule_trace(
          {:consumed, 0, false, dc},
          events
        ) == {:consumed, 0, false, dc},
      proof: ~LEAN"""
      unfold «consumed_capsule_trace_absorbing:requires/2» at requires
      cases dc with
      | integer dci =>
        have hprop :
            Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«proper_list?/1» events =
              Except.ok (Lynx.Term.atom "true") := by
          by_cases h0 : dci = 0
          · subst h0; simpa using requires
          · by_cases h1 : dci = 1
            · subst h1; simpa using requires
            · simp [h0, h1] at requires
        have h_abs : ∀ evs,
            Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«proper_list?/1» evs =
              Except.ok (Lynx.Term.atom "true") →
            Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«run_capsule_trace/2»
              (Lynx.Term.tuple #[Lynx.Term.atom "consumed", Lynx.Term.integer 0,
                                 Lynx.Term.atom "false", Lynx.Term.integer dci]) evs =
              Except.ok (Lynx.Term.tuple #[Lynx.Term.atom "consumed", Lynx.Term.integer 0,
                                           Lynx.Term.atom "false", Lynx.Term.integer dci]) := by
          intro evs
          induction evs with
          | nil =>
            intro _
            simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«run_capsule_trace/2»]
          | cons ev rest _ih_ev ih_rest =>
            intro hp
            have hpr :
                Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«proper_list?/1» rest =
                  Except.ok (Lynx.Term.atom "true") := by
              simpa [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«proper_list?/1»] using hp
            simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«run_capsule_trace/2»,
                  Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«capsule_transition/2»,
                  ih_rest hpr]
          | _ =>
            intro hp
            simp [Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«proper_list?/1»] at hp
        have hr := h_abs events hprop
        simp [«consumed_capsule_trace_absorbing:ensures/2», hr]
      | _ => simp at requires
      """

    law dlpack_16_dtypes_roundtrip_bijection(nx_type),
      requires: DarkFlameMasterFormal.BackingOriginProofsTest.supported_nx_dtype?(nx_type),
      ensures:
        DarkFlameMasterFormal.BackingOriginProofsTest.dlpack_roundtrip_dtype(nx_type) ==
          {:ok, nx_type},
      proof: ~LEAN"""
      unfold «dlpack_16_dtypes_roundtrip_bijection:requires/1» at requires
      unfold Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«supported_nx_dtype?/1» at requires
      split at requires
      all_goals
        first
        | (simp at requires; done)
        | (simp [«dlpack_16_dtypes_roundtrip_bijection:ensures/1»,
                 Elixir.DarkFlameMasterFormal.BackingOriginProofsTest.«dlpack_roundtrip_dtype/1»,
                 Elixir.DarkFlameMaster.DLPack.«nx_type_to_dlpack/1»,
                 Elixir.DarkFlameMaster.DLPack.«dlpack_to_nx_type/3»]; done)
      """

    law dlpack_rejects_non_unit_lanes(code, bits, lanes),
      requires: is_integer(code) and is_integer(bits) and is_integer(lanes) and lanes != 1,
      ensures:
        DarkFlameMaster.DLPack.dlpack_to_nx_type(code, bits, lanes) ==
          {:error, {:unsupported_dtype, {code, bits, lanes}}},
      proof: ~LEAN"""
      unfold «dlpack_rejects_non_unit_lanes:requires/3» at requires
      cases code <;> simp at requires
      cases bits <;> simp at requires
      cases lanes <;> simp [Erlang.erlang.«/=/2»] at requires
      rename_i c b l
      simp [«dlpack_rejects_non_unit_lanes:ensures/3»,
            Elixir.DarkFlameMaster.DLPack.«dlpack_to_nx_type/3», requires]
      """
  end
end
