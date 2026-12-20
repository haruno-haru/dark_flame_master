defmodule DarkFlameMasterFormal.DonationSafetyProofsTest do
  use ExUnit.Case, async: true
  use Lynx.Case

  alias DarkFlameMaster.Donation

  def proper_list_of_lists?([]), do: true
  def proper_list_of_lists?([head | tail]), do: proper_list?(head) and proper_list_of_lists?(tail)
  def proper_list_of_lists?(_), do: false

  def proper_list?([]), do: true
  def proper_list?([_ | tail]), do: proper_list?(tail)
  def proper_list?(_), do: false

  def same_length?([], []), do: true
  def same_length?([_ | t1], [_ | t2]), do: same_length?(t1, t2)
  def same_length?(_, _), do: false

  laws "Buffer donation planner safety invariants" do
    cutoff &ArgumentError.exception/1
    cutoff &ArithmeticError.exception/1
    cutoff &String.Chars.to_string/1
    cutoff &Kernel.inspect/1
    cutoff &Kernel.inspect/2
    cutoff IO
    cutoff Inspect.Algebra
    cutoff Range
    cutoff &Enum.group_by/3
    cutoff_impls Enumerable, except: [List, Map]

    law non_donatable_never_eligible(kind, in_bytes, out_bytes),
      requires: is_atom(kind) and is_integer(in_bytes) and is_integer(out_bytes),
      ensures: Donation.eligible_input?(kind, false, in_bytes, out_bytes) == false,
      proof: ~LEAN"""
      cases kind <;> simp [«non_donatable_never_eligible:requires/3»] at requires
      cases in_bytes <;> simp at requires
      cases out_bytes <;> simp at requires
      simp [«non_donatable_never_eligible:ensures/3»,
            Elixir.DarkFlameMaster.Donation.«eligible_input?/4»]
      """

    law embedded_never_eligible(donatable, in_bytes, out_bytes),
      requires: is_boolean(donatable) and is_integer(in_bytes) and is_integer(out_bytes),
      ensures: Donation.eligible_input?(:embedded, donatable, in_bytes, out_bytes) == false,
      proof: ~LEAN"""
      cases donatable with
      | atom a =>
        simp [«embedded_never_eligible:requires/3»] at requires
        have ha : a = "true" ∨ a = "false" := by
          by_cases h1 : a = "true"
          · exact Or.inl h1
          · by_cases h2 : a = "false"
            · exact Or.inr h2
            · simp [h1, h2] at requires
        rcases ha with rfl | rfl <;> (
          cases in_bytes <;> simp at requires
          cases out_bytes <;> simp at requires
          simp [«embedded_never_eligible:ensures/3»,
                Elixir.DarkFlameMaster.Donation.«eligible_input?/4»]
        )
      | _ =>
        simp [«embedded_never_eligible:requires/3»] at requires
      """

    law nonpositive_bytes_never_eligible(kind, donatable, in_bytes, out_bytes),
      requires:
        is_atom(kind) and is_boolean(donatable) and is_integer(in_bytes) and
          is_integer(out_bytes) and out_bytes <= 0,
      ensures: Donation.eligible_input?(kind, donatable, in_bytes, out_bytes) == false,
      proof: ~LEAN"""
      cases kind with
      | atom k =>
        simp [«nonpositive_bytes_never_eligible:requires/4»] at requires
        cases donatable with
        | atom d =>
          have hd : d = "true" ∨ d = "false" := by
            by_cases h1 : d = "true"
            · exact Or.inl h1
            · by_cases h2 : d = "false"
              · exact Or.inr h2
              · simp [h1, h2] at requires
          rcases hd with rfl | rfl <;> (
            cases in_bytes <;> simp at requires
            rename_i n
            cases out_bytes <;> simp at requires
            rename_i m
            have hm : m ≤ 0 := by by_cases h : m ≤ 0 <;> simp [h] at requires <;> omega
            have hnotpos : ¬ (0 < m) := by omega
            by_cases hk : k = "param"
            · subst hk
              by_cases hnm : n = m
              · subst hnm
                simp [«nonpositive_bytes_never_eligible:ensures/4»,
                      Elixir.DarkFlameMaster.Donation.«eligible_input?/4»,
                      Elixir.DarkFlameMaster.Donation.«positive_bytes?/1», hnotpos]
              · simp [«nonpositive_bytes_never_eligible:ensures/4»,
                      Elixir.DarkFlameMaster.Donation.«eligible_input?/4», hnm]
            · simp [«nonpositive_bytes_never_eligible:ensures/4»,
                    Elixir.DarkFlameMaster.Donation.«eligible_input?/4», hk]
          )
        | _ => simp at requires
      | _ =>
        simp [«nonpositive_bytes_never_eligible:requires/4»] at requires
      """

    law byte_mismatch_never_eligible(in_bytes, out_bytes),
      requires: is_integer(in_bytes) and is_integer(out_bytes) and in_bytes != out_bytes,
      ensures: Donation.eligible_input?(:param, true, in_bytes, out_bytes) == false,
      proof: ~LEAN"""
      cases in_bytes <;> simp [«byte_mismatch_never_eligible:requires/2»] at requires
      rename_i a
      cases out_bytes <;> simp at requires
      rename_i b
      have hne : a ≠ b := by
        intro heq; subst heq
        simp at requires
      simp [«byte_mismatch_never_eligible:ensures/2»,
            Elixir.DarkFlameMaster.Donation.«eligible_input?/4», hne]
      """

    law war_hazard_always_rejected(last_read, prod_idx, inplace_safe),
      requires:
        is_integer(last_read) and is_integer(prod_idx) and is_boolean(inplace_safe) and
          last_read > prod_idx,
      ensures: Donation.liveness_safe?(last_read, prod_idx, inplace_safe) == false,
      proof: ~LEAN"""
      cases last_read <;> simp [«war_hazard_always_rejected:requires/3»] at requires
      rename_i lr
      cases prod_idx <;> simp at requires
      rename_i pi
      cases inplace_safe with
      | atom ip =>
        have hip : ip = "true" ∨ ip = "false" := by
          by_cases h1 : ip = "true"
          · exact Or.inl h1
          · by_cases h2 : ip = "false"
            · exact Or.inr h2
            · simp [h1, h2] at requires
        rcases hip with rfl | rfl <;> (
          have hgt : pi < lr := by by_cases h : pi < lr <;> simp [h] at requires <;> exact h
          have hnotlt : ¬ (lr < pi) := by omega
          have hne : lr ≠ pi := by omega
          simp [«war_hazard_always_rejected:ensures/3»,
                Elixir.DarkFlameMaster.Donation.«liveness_safe?/3», hnotlt, hne]
        )
      | _ => simp at requires
      """

    law same_stage_non_inplace_rejected(idx),
      requires: is_integer(idx),
      ensures: Donation.liveness_safe?(idx, idx, false) == false,
      proof: ~LEAN"""
      cases idx <;> simp [«same_stage_non_inplace_rejected:requires/1»] at requires
      simp [«same_stage_non_inplace_rejected:ensures/1»,
            Elixir.DarkFlameMaster.Donation.«liveness_safe?/3»]
      """

    law assign_donations_injective_and_length_preserving(candidate_lists),
      requires:
        DarkFlameMasterFormal.DonationSafetyProofsTest.proper_list_of_lists?(candidate_lists),
      ensures:
        (
          out = Donation.assign_donations(candidate_lists)

          Donation.injective_plan?(out) and
            DarkFlameMasterFormal.DonationSafetyProofsTest.same_length?(out, candidate_lists)
        ),
      proof: ~LEAN"""
      have h_pick : ∀ c entries,
          Elixir.DarkFlameMasterFormal.DonationSafetyProofsTest.«proper_list?/1» c =
            Except.ok (Lynx.Term.atom "true") →
          Elixir.DarkFlameMaster.Donation.«pick_unused/2» c (Lynx.Term.map entries) =
            Except.ok (Lynx.Term.atom "none") ∨
          ∃ s : Int, 0 ≤ s ∧
            Lynx.Term.mapLookup entries (Lynx.Term.integer s) = none ∧
            Elixir.DarkFlameMaster.Donation.«pick_unused/2» c (Lynx.Term.map entries) =
              Except.ok (Lynx.Term.tuple #[Lynx.Term.atom "ok", Lynx.Term.integer s]) := by
        intro c entries hc
        induction c with
        | nil =>
          exact Or.inl (by simp [Elixir.DarkFlameMaster.Donation.«pick_unused/2»])
        | cons x xs _ih_x ih =>
          have hxs : Elixir.DarkFlameMasterFormal.DonationSafetyProofsTest.«proper_list?/1» xs =
              Except.ok (Lynx.Term.atom "true") := by
            simpa [Elixir.DarkFlameMasterFormal.DonationSafetyProofsTest.«proper_list?/1»] using hc
          unfold Elixir.DarkFlameMaster.Donation.«pick_unused/2»
          cases x with
          | integer s =>
            by_cases hs : 0 ≤ s
            · cases hlu : Lynx.Term.mapLookup entries (Lynx.Term.integer s) with
              | some v =>
                simpa [hs, hlu, Erlang.erlang.«is_map_key/2»,
                       Lynx.Except.andAlso] using ih hxs
              | none =>
                right
                exact ⟨s, hs, hlu, by
                  simp [hs, hlu, Erlang.erlang.«is_map_key/2», Lynx.Except.andAlso]⟩
            · simpa [hs, Lynx.Except.andAlso] using ih hxs
          | _ =>
            simpa [Lynx.Except.andAlso] using ih hxs
        | _ =>
          simp [Elixir.DarkFlameMasterFormal.DonationSafetyProofsTest.«proper_list?/1»] at hc

      have h_loop : ∀ cs entries,
          Elixir.DarkFlameMasterFormal.DonationSafetyProofsTest.«proper_list_of_lists?/1» cs =
            Except.ok (Lynx.Term.atom "true") →
          ∃ out,
            Elixir.DarkFlameMaster.Donation.«assign_loop/2» cs (Lynx.Term.map entries) =
              Except.ok out ∧
            Elixir.DarkFlameMaster.Donation.«injective_slots?/2» out (Lynx.Term.map entries) =
              Except.ok (Lynx.Term.atom "true") ∧
            Elixir.DarkFlameMasterFormal.DonationSafetyProofsTest.«same_length?/2» out cs =
              Except.ok (Lynx.Term.atom "true") := by
        intro cs
        induction cs with
        | nil =>
          intro entries _
          exact ⟨Lynx.Term.nil, rfl, rfl, rfl⟩
        | cons c rest _ih_c ih =>
          intro entries hcs
          unfold Elixir.DarkFlameMasterFormal.DonationSafetyProofsTest.«proper_list_of_lists?/1» at hcs
          have hc : Elixir.DarkFlameMasterFormal.DonationSafetyProofsTest.«proper_list?/1» c =
              Except.ok (Lynx.Term.atom "true") := by
            cases h1 : Elixir.DarkFlameMasterFormal.DonationSafetyProofsTest.«proper_list?/1» c with
            | error e => simp [h1] at hcs
            | ok v =>
              cases v with
              | atom a =>
                by_cases ha : a = "true"
                · subst ha; rfl
                · by_cases hf : a = "false"
                  · subst hf; simp [h1] at hcs
                  · simp [h1, ha] at hcs
              | _ => simp [h1] at hcs
          have hrest : Elixir.DarkFlameMasterFormal.DonationSafetyProofsTest.«proper_list_of_lists?/1» rest =
              Except.ok (Lynx.Term.atom "true") := by
            simpa [hc] using hcs
          rcases h_pick c entries hc with hnone | ⟨s, hs, hlu, hok⟩
          · obtain ⟨out_rest, hout, hinj, hlen⟩ := ih entries hrest
            refine ⟨Lynx.Term.cons (Lynx.Term.integer (-1)) out_rest, ?_, ?_, ?_⟩
            · simp [Elixir.DarkFlameMaster.Donation.«assign_loop/2», hnone, hout]
            · simp [Elixir.DarkFlameMaster.Donation.«injective_slots?/2»,
                    Lynx.Except.andAlso, hinj]
            · simp [Elixir.DarkFlameMasterFormal.DonationSafetyProofsTest.«same_length?/2», hlen]
          · let entries' := (Lynx.Term.integer s).mapPut (Lynx.Term.atom "true") entries
            obtain ⟨out_rest, hout, hinj, hlen⟩ := ih entries' hrest
            have hnotneg : ¬ (s < 0) := by omega
            refine ⟨Lynx.Term.cons (Lynx.Term.integer s) out_rest, ?_, ?_, ?_⟩
            · simp [Elixir.DarkFlameMaster.Donation.«assign_loop/2», hok,
                    Erlang.maps.«put/3», hout, entries']
            · simp [Elixir.DarkFlameMaster.Donation.«injective_slots?/2»,
                    Erlang.erlang.«is_map_key/2»,
                    Erlang.maps.«put/3»,
                    Lynx.Except.andAlso, hnotneg, hs, hlu, hinj, entries']
            · simp [Elixir.DarkFlameMasterFormal.DonationSafetyProofsTest.«same_length?/2», hlen]
        | _ =>
          intro entries hcs
          simp [Elixir.DarkFlameMasterFormal.DonationSafetyProofsTest.«proper_list_of_lists?/1»] at hcs

      have hreq : Elixir.DarkFlameMasterFormal.DonationSafetyProofsTest.«proper_list_of_lists?/1»
          candidate_lists = Except.ok (Lynx.Term.atom "true") := by
        simpa [«assign_donations_injective_and_length_preserving:requires/1»] using requires
      have hlist : Erlang.erlang.«is_list/1» candidate_lists = Except.ok (Lynx.Term.atom "true") := by
        cases candidate_lists <;>
          simp [Elixir.DarkFlameMasterFormal.DonationSafetyProofsTest.«proper_list_of_lists?/1»] at hreq ⊢
      obtain ⟨out, hout, hinj, hlen⟩ := h_loop candidate_lists [] hreq
      have hout_list : Erlang.erlang.«is_list/1» out = Except.ok (Lynx.Term.atom "true") := by
        cases out <;> simp [Elixir.DarkFlameMaster.Donation.«injective_slots?/2»] at hinj ⊢
      simp [«assign_donations_injective_and_length_preserving:ensures/1»,
            Elixir.DarkFlameMaster.Donation.«assign_donations/1»,
            Elixir.DarkFlameMaster.Donation.«injective_plan?/1»,
            hlist, hout, hout_list, hinj, hlen]
      """

    law resolve_alias_root_two_hop(p_id, a1, a2),
      requires:
        is_integer(p_id) and is_integer(a1) and is_integer(a2) and
          p_id != a1 and p_id != a2 and a1 != a2,
      ensures: Donation.resolve_alias_root(a2, %{a2 => a1, a1 => p_id}) == p_id,
      proof: ~LEAN"""
      cases p_id <;> simp [«resolve_alias_root_two_hop:requires/3»] at requires
      rename_i p
      cases a1 <;> simp at requires
      rename_i x
      cases a2 <;> simp at requires
      rename_i y
      have hpx : p ≠ x := by intro h; subst h; simp at requires
      have hpy : p ≠ y := by intro h; subst h; simp at requires
      have hxy : x ≠ y := by intro h; subst h; simp at requires
      have hmp : (Lynx.Term.integer x).mapPut (Lynx.Term.integer p)
          ((Lynx.Term.integer y).mapPut (Lynx.Term.integer x) []) =
          [(Lynx.Term.integer y, Lynx.Term.integer x),
           (Lynx.Term.integer x, Lynx.Term.integer p)] := by
        simp [Lynx.Term.mapPut, hxy]
      simp [«resolve_alias_root_two_hop:ensures/3»,
            Elixir.DarkFlameMaster.Donation.«resolve_alias_root/2»,
            Erlang.maps.«keys/1», Lynx.Term.mapPutAll, Lynx.Term.mapEntries, hmp]
      have hprop := (Lynx.Term.mapEnumeration
          [(Lynx.Term.integer y, Lynx.Term.integer x),
           (Lynx.Term.integer x, Lynx.Term.integer p)]).property
      generalize (Lynx.Term.mapEnumeration
          [(Lynx.Term.integer y, Lynx.Term.integer x),
           (Lynx.Term.integer x, Lynx.Term.integer p)]).val = es at hprop ⊢
      obtain ⟨_, hlu, hsub⟩ := hprop
      rcases es with _ | ⟨e1, _ | ⟨e2, rest⟩⟩
      · have hy := hlu (Lynx.Term.integer y)
        simp [Lynx.Term.mapLookup] at hy
      · have hmem : e1 ∈ [(Lynx.Term.integer y, Lynx.Term.integer x),
                          (Lynx.Term.integer x, Lynx.Term.integer p)] := hsub e1 (by simp)
        rcases (by simpa using hmem) with rfl | rfl
        · have hx := hlu (Lynx.Term.integer x)
          simp [Lynx.Term.mapLookup, hxy] at hx
        · have hy := hlu (Lynx.Term.integer y)
          simp [Lynx.Term.mapLookup] at hy
          omega
      · cases rest with
        | nil =>
          simp [Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
                Elixir.Map.«get/2», Elixir.Map.«get/3»,
                Lynx.Term.getMapKeys, Lynx.Term.list, hxy]
        | cons e3 rest2 =>
          simp [Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
                Elixir.Map.«get/2», Elixir.Map.«get/3»,
                Lynx.Term.getMapKeys, Lynx.Term.list, hpx, hpy, hxy]
      """

    law put_slice_self_alias_unsafe(p_id, out_id),
      requires: is_integer(p_id) and is_integer(out_id),
      ensures:
        Donation.in_place_safe?(
          {:put_slice,
           %{
             id: 0,
             out_node: out_id,
             target: p_id,
             slice: p_id,
             dyn_start_ids: [],
             type: {:f, 32}
           }},
          p_id,
          out_id,
          %{},
          %{p_id => %{id: p_id, op: :parameter, shape: {4}, type: {:f, 32}}}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«put_slice_self_alias_unsafe:requires/2»] at requires
      cases out_id <;> simp at requires
      refine ⟨4, fun depth hdepth => ?_⟩
      simp [«put_slice_self_alias_unsafe:ensures/2»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
            Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
            Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
            Erlang.maps.«keys/1», Erlang.erlang.«map_get/2»,
            Lynx.Term.getMapKeys, Lynx.Term.mapPutAll, Lynx.Term.mapPut,
            Lynx.Term.mapLookup, Lynx.Term.list]
      """

    law put_slice_transitive_alias_unsafe(p_id, a_id, out_id),
      requires: is_integer(p_id) and is_integer(a_id) and is_integer(out_id) and p_id != a_id,
      ensures:
        Donation.in_place_safe?(
          {:put_slice,
           %{
             id: 0,
             out_node: out_id,
             target: p_id,
             slice: a_id,
             dyn_start_ids: [],
             type: {:f, 32}
           }},
          p_id,
          out_id,
          %{a_id => p_id},
          %{p_id => %{id: p_id, op: :parameter, shape: {4}, type: {:f, 32}}}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«put_slice_transitive_alias_unsafe:requires/3»] at requires
      rename_i p
      cases a_id <;> simp at requires
      rename_i a
      cases out_id <;> simp at requires
      have hpa : p ≠ a := by intro h; subst h; simp at requires
      have h_enum := (Lynx.Term.mapEnumeration [(Lynx.Term.integer a, Lynx.Term.integer p)]).property
      refine ⟨4, fun depth hdepth => ?_⟩
      obtain ⟨d, rfl⟩ : ∃ d, depth = d + 3 := ⟨depth - 3, by omega⟩
      simp [«put_slice_transitive_alias_unsafe:ensures/3»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
            Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
            Erlang.maps.«keys/1», Erlang.erlang.«map_get/2»,
            Lynx.Term.mapPutAll, Lynx.Term.mapPut, Lynx.Term.mapLookup, Lynx.Term.mapEntries]
      generalize (Lynx.Term.mapEnumeration [(Lynx.Term.integer a, Lynx.Term.integer p)]).val = es at h_enum ⊢
      obtain ⟨_, hlu, hsub⟩ := h_enum
      rcases es with _ | ⟨e1, rest⟩
      · have ha := hlu (Lynx.Term.integer a)
        simp [Lynx.Term.mapLookup] at ha
      · have hmem : e1 ∈ [(Lynx.Term.integer a, Lynx.Term.integer p)] := hsub e1 (by simp)
        have he1 : e1 = (Lynx.Term.integer a, Lynx.Term.integer p) := by simpa using hmem
        subst he1
        cases rest with
        | nil =>
          simp [Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
                Elixir.Map.«get/2», Elixir.Map.«get/3»,
                Lynx.Term.getMapKeys, Lynx.Term.list, hpa]
        | cons e2 rest2 =>
          simp [Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
                Elixir.Map.«get/2», Elixir.Map.«get/3»,
                Lynx.Term.getMapKeys, Lynx.Term.list, hpa]
      """

    law put_slice_dyn_start_alias_unsafe(p_id, sl_id, out_id),
      requires: is_integer(p_id) and is_integer(sl_id) and is_integer(out_id) and p_id != sl_id,
      ensures:
        Donation.in_place_safe?(
          {:put_slice,
           %{
             id: 0,
             out_node: out_id,
             target: p_id,
             slice: sl_id,
             dyn_start_ids: [p_id],
             type: {:s, 64}
           }},
          p_id,
          out_id,
          %{},
          %{p_id => %{id: p_id, op: :parameter, shape: {1}, type: {:s, 64}}}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«put_slice_dyn_start_alias_unsafe:requires/3»] at requires
      rename_i p
      cases sl_id <;> simp at requires
      rename_i sl
      cases out_id <;> simp at requires
      have hne : p ≠ sl := by intro h; subst h; simp at requires
      have hne' : sl ≠ p := Ne.symm hne
      refine ⟨4, fun depth hdepth => ?_⟩
      obtain ⟨d, rfl⟩ : ∃ d, depth = d + 3 := ⟨depth - 3, by omega⟩
      simp [«put_slice_dyn_start_alias_unsafe:ensures/3»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
            Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
            Elixir.DarkFlameMaster.Donation.«-in_place_safe_stage?/5-fun-0-/3»,
            Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
            Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe_stage?/5-fun-0-/1».pure,
            Elixir.Enum.«all?/2», Elixir.Enum.«predicate_list/3»,
            Erlang.maps.«keys/1», Erlang.erlang.«map_get/2»,
            Lynx.Term.getMapKeys, Lynx.Term.mapPutAll, Lynx.Term.mapPut,
            Lynx.Term.mapLookup, Lynx.Term.list, hne']
      rfl
      """

    law indexed_scatter_updates_alias_unsafe(p_id, idx_id, out_id),
      requires: is_integer(p_id) and is_integer(idx_id) and is_integer(out_id),
      ensures:
        Donation.in_place_safe?(
          {:indexed_scatter,
           %{
             id: 0,
             out_node: out_id,
             target: p_id,
             indices: idx_id,
             updates: p_id,
             op: :indexed_add,
             type: {:f, 32}
           }},
          p_id,
          out_id,
          %{},
          %{p_id => %{id: p_id, op: :parameter, shape: {4}, type: {:f, 32}}}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«indexed_scatter_updates_alias_unsafe:requires/3»] at requires
      rename_i p
      cases idx_id <;> simp at requires
      rename_i idx
      cases out_id <;> simp at requires
      refine ⟨4, fun depth hdepth => ?_⟩
      by_cases hpi : idx = p
      · subst hpi
        simp [«indexed_scatter_updates_alias_unsafe:ensures/3»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
              Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
              Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
              Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
              Erlang.maps.«keys/1», Erlang.erlang.«map_get/2»,
              Lynx.Term.getMapKeys, Lynx.Term.mapPutAll, Lynx.Term.mapPut,
              Lynx.Term.mapLookup, Lynx.Term.list]
      · simp [«indexed_scatter_updates_alias_unsafe:ensures/3»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
              Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
              Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
              Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
              Erlang.maps.«keys/1», Erlang.erlang.«map_get/2»,
              Lynx.Term.getMapKeys, Lynx.Term.mapPutAll, Lynx.Term.mapPut,
              Lynx.Term.mapLookup, Lynx.Term.list, hpi]
      """

    law indexed_scatter_indices_alias_unsafe(p_id, upd_id, out_id),
      requires: is_integer(p_id) and is_integer(upd_id) and is_integer(out_id),
      ensures:
        Donation.in_place_safe?(
          {:indexed_scatter,
           %{
             id: 0,
             out_node: out_id,
             target: p_id,
             indices: p_id,
             updates: upd_id,
             op: :indexed_put,
             type: {:s, 32}
           }},
          p_id,
          out_id,
          %{},
          %{p_id => %{id: p_id, op: :parameter, shape: {4}, type: {:s, 32}}}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«indexed_scatter_indices_alias_unsafe:requires/3»] at requires
      cases upd_id <;> simp at requires
      cases out_id <;> simp at requires
      refine ⟨4, fun depth hdepth => ?_⟩
      simp [«indexed_scatter_indices_alias_unsafe:ensures/3»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
            Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
            Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
            Erlang.maps.«keys/1», Erlang.erlang.«map_get/2»,
            Lynx.Term.getMapKeys, Lynx.Term.mapPutAll, Lynx.Term.mapPut,
            Lynx.Term.mapLookup, Lynx.Term.list]
      """

    law fused_elem_width_mismatch_unsafe(p_id, out_id),
      requires: is_integer(p_id) and is_integer(out_id) and p_id != out_id,
      ensures:
        Donation.in_place_safe?(
          {:fused_elem,
           %{id: 0, inputs: [p_id], out_node: out_id, out_nodes: [out_id], nodes: [], size: 4}},
          p_id,
          out_id,
          %{},
          %{
            p_id => %{id: p_id, op: :parameter, shape: {4}, type: {:f, 32}},
            out_id => %{id: out_id, op: :as_type, shape: {4}, type: {:u, 8}}
          }
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«fused_elem_width_mismatch_unsafe:requires/2»] at requires
      rename_i p
      cases out_id <;> simp at requires
      rename_i o
      have hpo : p ≠ o := by intro h; subst h; simp at requires
      have hop : o ≠ p := Ne.symm hpo
      have hmp : (Lynx.Term.integer o).mapPut
          (Lynx.Term.map
            [(Lynx.Term.atom "id", Lynx.Term.integer o),
             (Lynx.Term.atom "op", Lynx.Term.atom "as_type"),
             (Lynx.Term.atom "shape", Lynx.Term.tuple #[Lynx.Term.integer 4]),
             (Lynx.Term.atom "type", Lynx.Term.tuple #[Lynx.Term.atom "u", Lynx.Term.integer 8])])
          ((Lynx.Term.integer p).mapPut
            (Lynx.Term.map
              [(Lynx.Term.atom "id", Lynx.Term.integer p),
               (Lynx.Term.atom "op", Lynx.Term.atom "parameter"),
               (Lynx.Term.atom "shape", Lynx.Term.tuple #[Lynx.Term.integer 4]),
               (Lynx.Term.atom "type", Lynx.Term.tuple #[Lynx.Term.atom "f", Lynx.Term.integer 32])])
            []) =
          [(Lynx.Term.integer p,
            Lynx.Term.map
              [(Lynx.Term.atom "id", Lynx.Term.integer p),
               (Lynx.Term.atom "op", Lynx.Term.atom "parameter"),
               (Lynx.Term.atom "shape", Lynx.Term.tuple #[Lynx.Term.integer 4]),
               (Lynx.Term.atom "type", Lynx.Term.tuple #[Lynx.Term.atom "f", Lynx.Term.integer 32])]),
           (Lynx.Term.integer o,
            Lynx.Term.map
              [(Lynx.Term.atom "id", Lynx.Term.integer o),
               (Lynx.Term.atom "op", Lynx.Term.atom "as_type"),
               (Lynx.Term.atom "shape", Lynx.Term.tuple #[Lynx.Term.integer 4]),
               (Lynx.Term.atom "type", Lynx.Term.tuple #[Lynx.Term.atom "u", Lynx.Term.integer 8])])] := by
        simp [Lynx.Term.mapPut, hop]
      refine ⟨4, fun depth hdepth => ?_⟩
      obtain ⟨d, rfl⟩ : ∃ d, depth = d + 3 := ⟨depth - 3, by omega⟩
      simp [«fused_elem_width_mismatch_unsafe:ensures/2»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Elixir.DarkFlameMaster.Types.«shape_size/1»,
            Elixir.DarkFlameMaster.Types.«byte_width/1»,
            Elixir.DarkFlameMaster.SymDim.«shape_size/1»,
            Elixir.DarkFlameMaster.SymDim.«mul/2»,
            Elixir.DarkFlameMaster.SymDim.«-shape_size/1-fun-0-/2»,
            Erlang.program.«Elixir.DarkFlameMaster.SymDim:-shape_size/1-fun-0-/2».pure,
            Elixir.Enum.«__in__/2», Elixir.Enum.«reduce/3»,
            Elixir.Enum.«-reduce/3-lists^foldl/2-/3»,
            Erlang.lists.«member/2», Erlang.erlang.«tuple_to_list/1»,
            Erlang.erlang.«is_function/2»,
            Elixir.Map.«get/3», Erlang.maps.«keys/1», Erlang.erlang.«map_get/2»,
            Lynx.Except.andAlso,
            Lynx.Term.getMapKeys, Lynx.Term.mapPutAll, Lynx.Term.mapLookup, Lynx.Term.list,
            hmp, hop]
      """

    law fused_elem_broadcast_alias_unsafe(p_id, out_id),
      requires: is_integer(p_id) and is_integer(out_id) and p_id != out_id,
      ensures:
        Donation.in_place_safe?(
          {:fused_elem,
           %{
             id: 0,
             inputs: [p_id],
             out_node: out_id,
             out_nodes: [out_id],
             nodes: [%{id: out_id, op: :broadcast, args: [p_id], shape: {4}, type: {:f, 32}}],
             size: 4
           }},
          p_id,
          out_id,
          %{},
          %{
            p_id => %{id: p_id, op: :parameter, shape: {4}, type: {:f, 32}},
            out_id => %{id: out_id, op: :broadcast, shape: {4}, type: {:f, 32}}
          }
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«fused_elem_broadcast_alias_unsafe:requires/2»] at requires
      rename_i p
      cases out_id <;> simp at requires
      rename_i o
      have hpo : p ≠ o := by intro h; subst h; simp at requires
      have hop : o ≠ p := Ne.symm hpo
      have hmp : (Lynx.Term.integer o).mapPut
          (Lynx.Term.map
            [(Lynx.Term.atom "id", Lynx.Term.integer o),
             (Lynx.Term.atom "op", Lynx.Term.atom "broadcast"),
             (Lynx.Term.atom "shape", Lynx.Term.tuple #[Lynx.Term.integer 4]),
             (Lynx.Term.atom "type", Lynx.Term.tuple #[Lynx.Term.atom "f", Lynx.Term.integer 32])])
          ((Lynx.Term.integer p).mapPut
            (Lynx.Term.map
              [(Lynx.Term.atom "id", Lynx.Term.integer p),
               (Lynx.Term.atom "op", Lynx.Term.atom "parameter"),
               (Lynx.Term.atom "shape", Lynx.Term.tuple #[Lynx.Term.integer 4]),
               (Lynx.Term.atom "type", Lynx.Term.tuple #[Lynx.Term.atom "f", Lynx.Term.integer 32])])
            []) =
          [(Lynx.Term.integer p,
            Lynx.Term.map
              [(Lynx.Term.atom "id", Lynx.Term.integer p),
               (Lynx.Term.atom "op", Lynx.Term.atom "parameter"),
               (Lynx.Term.atom "shape", Lynx.Term.tuple #[Lynx.Term.integer 4]),
               (Lynx.Term.atom "type", Lynx.Term.tuple #[Lynx.Term.atom "f", Lynx.Term.integer 32])]),
           (Lynx.Term.integer o,
            Lynx.Term.map
              [(Lynx.Term.atom "id", Lynx.Term.integer o),
               (Lynx.Term.atom "op", Lynx.Term.atom "broadcast"),
               (Lynx.Term.atom "shape", Lynx.Term.tuple #[Lynx.Term.integer 4]),
               (Lynx.Term.atom "type", Lynx.Term.tuple #[Lynx.Term.atom "f", Lynx.Term.integer 32])])] := by
        simp [Lynx.Term.mapPut, hop]
      refine ⟨8, fun depth hdepth => ?_⟩
      obtain ⟨d, rfl⟩ : ∃ d, depth = d + 6 := ⟨depth - 6, by omega⟩
      simp [«fused_elem_broadcast_alias_unsafe:ensures/2»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
            Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
            Elixir.DarkFlameMaster.Donation.«-in_place_safe_stage?/5-fun-1-/5»,
            Elixir.DarkFlameMaster.Donation.«-in_place_safe_stage?/5-fun-2-/3»,
            Elixir.DarkFlameMaster.Donation.«-in_place_safe_stage?/5-fun-3-/3»,
            Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
            Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe_stage?/5-fun-1-/1».pure,
            Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe_stage?/5-fun-2-/1».pure,
            Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe_stage?/5-fun-3-/1».pure,
            Elixir.DarkFlameMaster.Types.«shape_size/1»,
            Elixir.DarkFlameMaster.Types.«byte_width/1»,
            Elixir.DarkFlameMaster.SymDim.«shape_size/1»,
            Elixir.DarkFlameMaster.SymDim.«mul/2»,
            Elixir.DarkFlameMaster.SymDim.«-shape_size/1-fun-0-/2»,
            Erlang.program.«Elixir.DarkFlameMaster.SymDim:-shape_size/1-fun-0-/2».pure,
            Elixir.Enum.«__in__/2», Elixir.Enum.«predicate_list/3»,
            Elixir.Enum.«all?/2», Elixir.Enum.«any?/2»,
            Elixir.Enum.«reduce/3», Elixir.Enum.«-reduce/3-lists^foldl/2-/3»,
            Erlang.lists.«member/2», Erlang.erlang.«is_function/2»,
            Elixir.Map.«get/3», Erlang.maps.«keys/1», Erlang.erlang.«map_get/2»,
            Erlang.erlang.«tuple_to_list/1», Erlang.erlang.«not/1»,
            Lynx.Except.andAlso,
            Lynx.Term.getMapKeys, Lynx.Term.mapPutAll, Lynx.Term.mapLookup, Lynx.Term.list,
            hmp, hop]
      rfl
      """

    law rms_norm_gamma_alias_unsafe(p_id, out_id),
      requires: is_integer(p_id) and is_integer(out_id),
      ensures:
        Donation.in_place_safe?(
          {:rms_norm,
           %{
             id: 0,
             out_node: out_id,
             input: p_id,
             gamma: p_id
           }},
          p_id,
          out_id,
          %{},
          %{}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«rms_norm_gamma_alias_unsafe:requires/2»] at requires
      cases out_id <;> simp at requires
      refine ⟨4, fun depth hdepth => ?_⟩
      simp [«rms_norm_gamma_alias_unsafe:ensures/2»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
            Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
            Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
            Erlang.maps.«keys/1»,
            Lynx.Except.orElse,
            Lynx.Term.getMapKeys, Lynx.Term.list]
      rfl
      """

    law layer_norm_gamma_transitive_alias_unsafe(p_id, a_id, out_id),
      requires: is_integer(p_id) and is_integer(a_id) and is_integer(out_id) and p_id != a_id,
      ensures:
        Donation.in_place_safe?(
          {:layer_norm,
           %{
             id: 0,
             out_node: out_id,
             input: p_id,
             input_type: {:f, 32},
             type: {:f, 32},
             gamma: a_id,
             beta: nil
           }},
          p_id,
          out_id,
          %{a_id => p_id},
          %{}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«layer_norm_gamma_transitive_alias_unsafe:requires/3»] at requires
      rename_i p
      cases a_id <;> simp at requires
      rename_i a
      cases out_id <;> simp at requires
      have hpa : p ≠ a := by intro h; subst h; simp at requires
      have h_enum := (Lynx.Term.mapEnumeration [(Lynx.Term.integer a, Lynx.Term.integer p)]).property
      refine ⟨4, fun depth hdepth => ?_⟩
      obtain ⟨d, rfl⟩ : ∃ d, depth = d + 3 := ⟨depth - 3, by omega⟩
      simp [«layer_norm_gamma_transitive_alias_unsafe:ensures/3»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
            Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
            Erlang.maps.«keys/1»,
            Lynx.Except.andAlso, Lynx.Except.orElse,
            Lynx.Term.mapPutAll, Lynx.Term.mapPut, Lynx.Term.mapLookup, Lynx.Term.mapEntries]
      generalize (Lynx.Term.mapEnumeration [(Lynx.Term.integer a, Lynx.Term.integer p)]).val = es at h_enum ⊢
      obtain ⟨_, hlu, hsub⟩ := h_enum
      rcases es with _ | ⟨e1, rest⟩
      · have ha := hlu (Lynx.Term.integer a)
        simp [Lynx.Term.mapLookup] at ha
      · have hmem : e1 ∈ [(Lynx.Term.integer a, Lynx.Term.integer p)] := hsub e1 (by simp)
        have he1 : e1 = (Lynx.Term.integer a, Lynx.Term.integer p) := by simpa using hmem
        subst he1
        cases rest with
        | nil =>
          simp [Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
                Elixir.Map.«get/2», Elixir.Map.«get/3»,
                Lynx.Term.getMapKeys, Lynx.Term.list, hpa]
          rfl
        | cons e2 rest2 =>
          simp [Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
                Elixir.Map.«get/2», Elixir.Map.«get/3»,
                Lynx.Term.getMapKeys, Lynx.Term.list, hpa]
          rfl
      """

    law layer_norm_gamma_alias_unsafe(p_id, beta_id, out_id),
      requires: is_integer(p_id) and is_integer(beta_id) and is_integer(out_id),
      ensures:
        Donation.in_place_safe?(
          {:layer_norm,
           %{
             id: 0,
             out_node: out_id,
             input: p_id,
             input_type: {:f, 32},
             type: {:f, 32},
             gamma: p_id,
             beta: beta_id
           }},
          p_id,
          out_id,
          %{},
          %{}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«layer_norm_gamma_alias_unsafe:requires/3»] at requires
      cases beta_id <;> simp at requires
      cases out_id <;> simp at requires
      refine ⟨4, fun depth hdepth => ?_⟩
      simp [«layer_norm_gamma_alias_unsafe:ensures/3»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
            Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
            Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
            Erlang.maps.«keys/1»,
            Lynx.Except.andAlso, Lynx.Except.orElse,
            Lynx.Term.getMapKeys, Lynx.Term.list]
      rfl
      """

    law layer_norm_beta_alias_unsafe(p_id, gamma_id, out_id),
      requires: is_integer(p_id) and is_integer(gamma_id) and is_integer(out_id),
      ensures:
        Donation.in_place_safe?(
          {:layer_norm,
           %{
             id: 0,
             out_node: out_id,
             input: p_id,
             input_type: {:f, 32},
             type: {:f, 32},
             gamma: gamma_id,
             beta: p_id
           }},
          p_id,
          out_id,
          %{},
          %{}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«layer_norm_beta_alias_unsafe:requires/3»] at requires
      rename_i p
      cases gamma_id <;> simp at requires
      rename_i g
      cases out_id <;> simp at requires
      refine ⟨4, fun depth hdepth => ?_⟩
      by_cases hpg : g = p
      · subst hpg
        simp [«layer_norm_beta_alias_unsafe:ensures/3»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
              Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
              Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
              Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
              Erlang.maps.«keys/1»,
              Lynx.Except.andAlso, Lynx.Except.orElse,
              Lynx.Term.getMapKeys, Lynx.Term.list]
        rfl
      · simp [«layer_norm_beta_alias_unsafe:ensures/3»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
              Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
              Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
              Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
              Erlang.maps.«keys/1»,
              Lynx.Except.andAlso, Lynx.Except.orElse,
              Lynx.Term.getMapKeys, Lynx.Term.list, hpg]
        rfl
      """

    law layer_norm_type_mismatch_unsafe(p_id, out_id),
      requires: is_integer(p_id) and is_integer(out_id),
      ensures:
        Donation.in_place_safe?(
          {:layer_norm,
           %{
             id: 0,
             out_node: out_id,
             input: p_id,
             input_type: {:f, 16},
             type: {:bf, 16},
             gamma: nil,
             beta: nil
           }},
          p_id,
          out_id,
          %{},
          %{}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«layer_norm_type_mismatch_unsafe:requires/2»] at requires
      cases out_id <;> simp at requires
      refine ⟨4, fun depth hdepth => ?_⟩
      simp [«layer_norm_type_mismatch_unsafe:ensures/2»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
            Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
            Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
            Erlang.maps.«keys/1»,
            Lynx.Except.andAlso,
            Lynx.Term.getMapKeys, Lynx.Term.list]
      rfl
      """

    law rope_cos_alias_unsafe(p_id, sin_id, out_id),
      requires: is_integer(p_id) and is_integer(sin_id) and is_integer(out_id),
      ensures:
        Donation.in_place_safe?(
          {:rope,
           %{
             id: 0,
             out_node: out_id,
             input: p_id,
             cos: p_id,
             sin: sin_id
           }},
          p_id,
          out_id,
          %{},
          %{}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«rope_cos_alias_unsafe:requires/3»] at requires
      cases sin_id <;> simp at requires
      cases out_id <;> simp at requires
      refine ⟨4, fun depth hdepth => ?_⟩
      simp [«rope_cos_alias_unsafe:ensures/3»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
            Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
            Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
            Erlang.maps.«keys/1»,
            Lynx.Term.getMapKeys, Lynx.Term.list]
      """

    law rope_sin_alias_unsafe(p_id, cos_id, out_id),
      requires: is_integer(p_id) and is_integer(cos_id) and is_integer(out_id),
      ensures:
        Donation.in_place_safe?(
          {:rope,
           %{
             id: 0,
             out_node: out_id,
             input: p_id,
             cos: cos_id,
             sin: p_id
           }},
          p_id,
          out_id,
          %{},
          %{}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«rope_sin_alias_unsafe:requires/3»] at requires
      rename_i p
      cases cos_id <;> simp at requires
      rename_i c
      cases out_id <;> simp at requires
      refine ⟨4, fun depth hdepth => ?_⟩
      by_cases hpc : c = p
      · subst hpc
        simp [«rope_sin_alias_unsafe:ensures/3»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
              Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
              Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
              Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
              Erlang.maps.«keys/1»,
              Lynx.Term.getMapKeys, Lynx.Term.list]
      · simp [«rope_sin_alias_unsafe:ensures/3»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
              Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
              Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
              Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
              Erlang.maps.«keys/1»,
              Lynx.Term.getMapKeys, Lynx.Term.list, hpc]
      """

    law rope_norm_gamma_alias_unsafe(p_id, cos_id, sin_id, out_id),
      requires:
        is_integer(p_id) and is_integer(cos_id) and is_integer(sin_id) and is_integer(out_id),
      ensures:
        Donation.in_place_safe?(
          {:rope,
           %{
             id: 0,
             out_node: out_id,
             input: p_id,
             cos: cos_id,
             sin: sin_id,
             norm_gamma: p_id
           }},
          p_id,
          out_id,
          %{},
          %{}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«rope_norm_gamma_alias_unsafe:requires/4»] at requires
      rename_i p
      cases cos_id <;> simp at requires
      rename_i c
      cases sin_id <;> simp at requires
      rename_i s
      cases out_id <;> simp at requires
      refine ⟨4, fun depth hdepth => ?_⟩
      by_cases hpc : c = p
      · subst hpc
        simp [«rope_norm_gamma_alias_unsafe:ensures/4»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
              Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
              Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
              Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
              Erlang.maps.«keys/1»,
              Erlang.erlang.«/=/2»,
              Lynx.Term.getMapKeys, Lynx.Term.list]
      · by_cases hps : s = p
        · subst hps
          simp [«rope_norm_gamma_alias_unsafe:ensures/4»,
                Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
                Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
                Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
                Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
                Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
                Erlang.maps.«keys/1»,
                Erlang.erlang.«/=/2»,
                Lynx.Term.getMapKeys, Lynx.Term.list, hpc]
        · simp [«rope_norm_gamma_alias_unsafe:ensures/4»,
                Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
                Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
                Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
                Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
                Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
                Erlang.maps.«keys/1»,
                Erlang.erlang.«/=/2»,
                Lynx.Term.getMapKeys, Lynx.Term.list, hpc, hps]
      """

    law quant_matmul_no_residual_unsafe(p_id, packed_id, scales_id, out_id),
      requires:
        is_integer(p_id) and is_integer(packed_id) and is_integer(scales_id) and
          is_integer(out_id),
      ensures:
        Donation.in_place_safe?(
          {:quant_matmul,
           %{
             id: 0,
             out_node: out_id,
             x: p_id,
             packed: packed_id,
             scales: scales_id,
             biases: nil,
             residual: nil
           }},
          p_id,
          out_id,
          %{},
          %{}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«quant_matmul_no_residual_unsafe:requires/4»] at requires
      cases packed_id <;> simp at requires
      cases scales_id <;> simp at requires
      cases out_id <;> simp at requires
      refine ⟨0, fun depth _ => ?_⟩
      simp [«quant_matmul_no_residual_unsafe:ensures/4»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Erlang.maps.«keys/1», Lynx.Term.getMapKeys, Lynx.Term.list]
      rfl
      """

    law quant_matmul_x_alias_unsafe(p_id, packed_id, scales_id, biases_id, out_id),
      requires:
        is_integer(p_id) and is_integer(packed_id) and is_integer(scales_id) and
          is_integer(biases_id) and is_integer(out_id),
      ensures:
        Donation.in_place_safe?(
          {:quant_matmul,
           %{
             id: 0,
             out_node: out_id,
             x: p_id,
             packed: packed_id,
             scales: scales_id,
             biases: biases_id,
             residual: p_id
           }},
          p_id,
          out_id,
          %{},
          %{}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«quant_matmul_x_alias_unsafe:requires/5»] at requires
      cases packed_id <;> simp at requires
      cases scales_id <;> simp at requires
      cases biases_id <;> simp at requires
      cases out_id <;> simp at requires
      refine ⟨4, fun depth hdepth => ?_⟩
      simp [«quant_matmul_x_alias_unsafe:ensures/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
            Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
            Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
            Erlang.maps.«keys/1»,
            Lynx.Except.andAlso,
            Lynx.Term.getMapKeys, Lynx.Term.list]
      rfl
      """

    law quant_matmul_packed_alias_unsafe(p_id, x_id, scales_id, biases_id, out_id),
      requires:
        is_integer(p_id) and is_integer(x_id) and is_integer(scales_id) and
          is_integer(biases_id) and is_integer(out_id),
      ensures:
        Donation.in_place_safe?(
          {:quant_matmul,
           %{
             id: 0,
             out_node: out_id,
             x: x_id,
             packed: p_id,
             scales: scales_id,
             biases: biases_id,
             residual: p_id
           }},
          p_id,
          out_id,
          %{},
          %{}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«quant_matmul_packed_alias_unsafe:requires/5»] at requires
      rename_i p
      cases x_id <;> simp at requires
      rename_i x
      cases scales_id <;> simp at requires
      cases biases_id <;> simp at requires
      cases out_id <;> simp at requires
      refine ⟨4, fun depth hdepth => ?_⟩
      by_cases hxp : x = p
      · subst hxp
        simp [«quant_matmul_packed_alias_unsafe:ensures/5»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
              Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
              Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
              Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
              Erlang.maps.«keys/1»,
              Lynx.Except.andAlso,
              Lynx.Term.getMapKeys, Lynx.Term.list]
        rfl
      · simp [«quant_matmul_packed_alias_unsafe:ensures/5»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
              Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
              Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
              Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
              Erlang.maps.«keys/1»,
              Lynx.Except.andAlso,
              Lynx.Term.getMapKeys, Lynx.Term.list, hxp]
        rfl
      """

    law quant_matmul_scales_alias_unsafe(p_id, x_id, packed_id, biases_id, out_id),
      requires:
        is_integer(p_id) and is_integer(x_id) and is_integer(packed_id) and
          is_integer(biases_id) and is_integer(out_id),
      ensures:
        Donation.in_place_safe?(
          {:quant_matmul,
           %{
             id: 0,
             out_node: out_id,
             x: x_id,
             packed: packed_id,
             scales: p_id,
             biases: biases_id,
             residual: p_id
           }},
          p_id,
          out_id,
          %{},
          %{}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«quant_matmul_scales_alias_unsafe:requires/5»] at requires
      rename_i p
      cases x_id <;> simp at requires
      rename_i x
      cases packed_id <;> simp at requires
      rename_i pk
      cases biases_id <;> simp at requires
      cases out_id <;> simp at requires
      refine ⟨4, fun depth hdepth => ?_⟩
      by_cases hxp : x = p
      · subst hxp
        simp [«quant_matmul_scales_alias_unsafe:ensures/5»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
              Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
              Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
              Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
              Erlang.maps.«keys/1»,
              Lynx.Except.andAlso,
              Lynx.Term.getMapKeys, Lynx.Term.list]
        rfl
      · by_cases hpkp : pk = p
        · subst hpkp
          simp [«quant_matmul_scales_alias_unsafe:ensures/5»,
                Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
                Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
                Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
                Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
                Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
                Erlang.maps.«keys/1»,
                Lynx.Except.andAlso,
                Lynx.Term.getMapKeys, Lynx.Term.list, hxp]
          rfl
        · simp [«quant_matmul_scales_alias_unsafe:ensures/5»,
                Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
                Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
                Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
                Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
                Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
                Erlang.maps.«keys/1»,
                Lynx.Except.andAlso,
                Lynx.Term.getMapKeys, Lynx.Term.list, hxp, hpkp]
          rfl
      """

    law quant_matmul_biases_alias_unsafe(p_id, x_id, packed_id, scales_id, out_id),
      requires:
        is_integer(p_id) and is_integer(x_id) and is_integer(packed_id) and
          is_integer(scales_id) and is_integer(out_id),
      ensures:
        Donation.in_place_safe?(
          {:quant_matmul,
           %{
             id: 0,
             out_node: out_id,
             x: x_id,
             packed: packed_id,
             scales: scales_id,
             biases: p_id,
             residual: p_id
           }},
          p_id,
          out_id,
          %{},
          %{}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«quant_matmul_biases_alias_unsafe:requires/5»] at requires
      rename_i p
      cases x_id <;> simp at requires
      rename_i x
      cases packed_id <;> simp at requires
      rename_i pk
      cases scales_id <;> simp at requires
      rename_i sc
      cases out_id <;> simp at requires
      refine ⟨4, fun depth hdepth => ?_⟩
      by_cases hxp : x = p
      · subst hxp
        simp [«quant_matmul_biases_alias_unsafe:ensures/5»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
              Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
              Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
              Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
              Erlang.maps.«keys/1»,
              Lynx.Except.andAlso,
              Lynx.Term.getMapKeys, Lynx.Term.list]
        rfl
      · by_cases hpkp : pk = p
        · subst hpkp
          simp [«quant_matmul_biases_alias_unsafe:ensures/5»,
                Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
                Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
                Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
                Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
                Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
                Erlang.maps.«keys/1»,
                Lynx.Except.andAlso,
                Lynx.Term.getMapKeys, Lynx.Term.list, hxp]
          rfl
        · by_cases hscp : sc = p
          · subst hscp
            simp [«quant_matmul_biases_alias_unsafe:ensures/5»,
                  Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
                  Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
                  Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
                  Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
                  Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
                  Erlang.maps.«keys/1»,
                  Lynx.Except.andAlso,
                  Lynx.Term.getMapKeys, Lynx.Term.list, hxp, hpkp]
            rfl
          · simp [«quant_matmul_biases_alias_unsafe:ensures/5»,
                  Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
                  Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
                  Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
                  Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
                  Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
                  Erlang.maps.«keys/1»,
                  Lynx.Except.andAlso, Lynx.Except.orElse,
                  Lynx.Term.getMapKeys, Lynx.Term.list, hxp, hpkp, hscp]
            rfl
      """

    law quant_matmul_transitive_x_alias_unsafe(p_id, a_id, packed_id, scales_id, out_id),
      requires:
        is_integer(p_id) and is_integer(a_id) and is_integer(packed_id) and
          is_integer(scales_id) and is_integer(out_id) and p_id != a_id,
      ensures:
        Donation.in_place_safe?(
          {:quant_matmul,
           %{
             id: 0,
             out_node: out_id,
             x: a_id,
             packed: packed_id,
             scales: scales_id,
             biases: nil,
             residual: p_id
           }},
          p_id,
          out_id,
          %{a_id => p_id},
          %{}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«quant_matmul_transitive_x_alias_unsafe:requires/5»] at requires
      rename_i p
      cases a_id <;> simp at requires
      rename_i a
      cases packed_id <;> simp at requires
      cases scales_id <;> simp at requires
      cases out_id <;> simp at requires
      have hpa : p ≠ a := by intro h; subst h; simp at requires
      have h_enum := (Lynx.Term.mapEnumeration [(Lynx.Term.integer a, Lynx.Term.integer p)]).property
      refine ⟨4, fun depth hdepth => ?_⟩
      obtain ⟨d, rfl⟩ : ∃ d, depth = d + 3 := ⟨depth - 3, by omega⟩
      simp [«quant_matmul_transitive_x_alias_unsafe:ensures/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
            Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
            Erlang.maps.«keys/1»,
            Lynx.Except.andAlso,
            Lynx.Term.mapPutAll, Lynx.Term.mapPut, Lynx.Term.mapLookup, Lynx.Term.mapEntries]
      generalize (Lynx.Term.mapEnumeration [(Lynx.Term.integer a, Lynx.Term.integer p)]).val = es at h_enum ⊢
      obtain ⟨_, hlu, hsub⟩ := h_enum
      rcases es with _ | ⟨e1, rest⟩
      · have ha := hlu (Lynx.Term.integer a)
        simp [Lynx.Term.mapLookup] at ha
      · have hmem : e1 ∈ [(Lynx.Term.integer a, Lynx.Term.integer p)] := hsub e1 (by simp)
        have he1 : e1 = (Lynx.Term.integer a, Lynx.Term.integer p) := by simpa using hmem
        subst he1
        cases rest with
        | nil =>
          simp [Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
                Elixir.Map.«get/2», Elixir.Map.«get/3»,
                Lynx.Term.getMapKeys, Lynx.Term.list, hpa]
          rfl
        | cons e2 rest2 =>
          simp [Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
                Elixir.Map.«get/2», Elixir.Map.«get/3»,
                Lynx.Term.getMapKeys, Lynx.Term.list, hpa]
          rfl
      """

    law quant_matmul_non_aliased_residual_safe(
          p_id,
          x_id,
          packed_id,
          scales_id,
          biases_id,
          out_id
        ),
        requires:
          is_integer(p_id) and is_integer(x_id) and is_integer(packed_id) and
            is_integer(scales_id) and is_integer(biases_id) and is_integer(out_id) and
            x_id != p_id and packed_id != p_id and scales_id != p_id and biases_id != p_id,
        ensures:
          Donation.in_place_safe?(
            {:quant_matmul,
             %{
               id: 0,
               out_node: out_id,
               x: x_id,
               packed: packed_id,
               scales: scales_id,
               biases: biases_id,
               residual: p_id
             }},
            p_id,
            out_id,
            %{},
            %{}
          ) == true,
        proof: ~LEAN"""
        cases p_id <;> simp [«quant_matmul_non_aliased_residual_safe:requires/6»] at requires
        rename_i p
        cases x_id <;> simp at requires
        rename_i x
        cases packed_id <;> simp at requires
        rename_i pk
        cases scales_id <;> simp at requires
        rename_i sc
        cases biases_id <;> simp at requires
        rename_i bi
        cases out_id <;> simp at requires
        have hxp : x ≠ p := by intro h; subst h; simp at requires
        have hpkp : pk ≠ p := by intro h; subst h; simp at requires
        have hscp : sc ≠ p := by intro h; subst h; simp at requires
        have hbip : bi ≠ p := by intro h; subst h; simp at requires
        refine ⟨4, fun depth hdepth => ?_⟩
        simp [«quant_matmul_non_aliased_residual_safe:ensures/6»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
              Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
              Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
              Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
              Erlang.maps.«keys/1»,
              Lynx.Except.andAlso, Lynx.Except.orElse,
              Lynx.Term.getMapKeys, Lynx.Term.list, hxp, hpkp, hscp, hbip]
        rfl
        """

    law weighted_combine_no_residual_unsafe(p_id, x_id, w_id, out_id),
      requires:
        is_integer(p_id) and is_integer(x_id) and is_integer(w_id) and is_integer(out_id),
      ensures:
        Donation.in_place_safe?(
          {:weighted_combine,
           %{
             id: 0,
             out_node: out_id,
             x: x_id,
             weights: w_id,
             residual: nil,
             res_type: nil,
             type: {:bf, 16}
           }},
          p_id,
          out_id,
          %{},
          %{}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«weighted_combine_no_residual_unsafe:requires/4»] at requires
      cases x_id <;> simp at requires
      cases w_id <;> simp at requires
      cases out_id <;> simp at requires
      refine ⟨0, fun depth _ => ?_⟩
      simp [«weighted_combine_no_residual_unsafe:ensures/4»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Erlang.maps.«keys/1», Lynx.Term.getMapKeys, Lynx.Term.list]
      rfl
      """

    law weighted_combine_res_type_mismatch_unsafe(p_id, x_id, w_id, out_id),
      requires:
        is_integer(p_id) and is_integer(x_id) and is_integer(w_id) and is_integer(out_id),
      ensures:
        Donation.in_place_safe?(
          {:weighted_combine,
           %{
             id: 0,
             out_node: out_id,
             x: x_id,
             weights: w_id,
             residual: p_id,
             res_type: {:f, 32},
             type: {:bf, 16}
           }},
          p_id,
          out_id,
          %{},
          %{}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«weighted_combine_res_type_mismatch_unsafe:requires/4»] at requires
      cases x_id <;> simp at requires
      cases w_id <;> simp at requires
      cases out_id <;> simp at requires
      refine ⟨2, fun depth hdepth => ?_⟩
      simp [«weighted_combine_res_type_mismatch_unsafe:ensures/4»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Erlang.maps.«keys/1»,
            Lynx.Except.andAlso,
            Lynx.Term.getMapKeys, Lynx.Term.list]
      rfl
      """

    law weighted_combine_x_alias_unsafe(p_id, w_id, out_id),
      requires: is_integer(p_id) and is_integer(w_id) and is_integer(out_id),
      ensures:
        Donation.in_place_safe?(
          {:weighted_combine,
           %{
             id: 0,
             out_node: out_id,
             x: p_id,
             weights: w_id,
             residual: p_id,
             res_type: {:bf, 16},
             type: {:bf, 16}
           }},
          p_id,
          out_id,
          %{},
          %{}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«weighted_combine_x_alias_unsafe:requires/3»] at requires
      cases w_id <;> simp at requires
      cases out_id <;> simp at requires
      refine ⟨4, fun depth hdepth => ?_⟩
      simp [«weighted_combine_x_alias_unsafe:ensures/3»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
            Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
            Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
            Erlang.maps.«keys/1»,
            Lynx.Except.andAlso,
            Lynx.Term.getMapKeys, Lynx.Term.list]
      rfl
      """

    law weighted_combine_weights_alias_unsafe(p_id, x_id, out_id),
      requires: is_integer(p_id) and is_integer(x_id) and is_integer(out_id),
      ensures:
        Donation.in_place_safe?(
          {:weighted_combine,
           %{
             id: 0,
             out_node: out_id,
             x: x_id,
             weights: p_id,
             residual: p_id,
             res_type: {:bf, 16},
             type: {:bf, 16}
           }},
          p_id,
          out_id,
          %{},
          %{}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«weighted_combine_weights_alias_unsafe:requires/3»] at requires
      rename_i p
      cases x_id <;> simp at requires
      rename_i x
      cases out_id <;> simp at requires
      refine ⟨4, fun depth hdepth => ?_⟩
      by_cases hxp : x = p
      · subst hxp
        simp [«weighted_combine_weights_alias_unsafe:ensures/3»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
              Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
              Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
              Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
              Erlang.maps.«keys/1»,
              Lynx.Except.andAlso,
              Lynx.Term.getMapKeys, Lynx.Term.list]
        rfl
      · simp [«weighted_combine_weights_alias_unsafe:ensures/3»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
              Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
              Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
              Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
              Erlang.maps.«keys/1»,
              Lynx.Except.andAlso,
              Lynx.Term.getMapKeys, Lynx.Term.list, hxp]
        rfl
      """

    law weighted_combine_transitive_x_alias_unsafe(p_id, mid_id, a_id, w_id, out_id),
      requires:
        is_integer(p_id) and is_integer(mid_id) and is_integer(a_id) and is_integer(w_id) and
          is_integer(out_id) and p_id != mid_id and p_id != a_id and mid_id != a_id,
      ensures:
        Donation.in_place_safe?(
          {:weighted_combine,
           %{
             id: 0,
             out_node: out_id,
             x: a_id,
             weights: w_id,
             residual: p_id,
             res_type: {:bf, 16},
             type: {:bf, 16}
           }},
          p_id,
          out_id,
          %{a_id => mid_id, mid_id => p_id},
          %{}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«weighted_combine_transitive_x_alias_unsafe:requires/5»] at requires
      rename_i p
      cases mid_id <;> simp at requires
      rename_i m
      cases a_id <;> simp at requires
      rename_i a
      cases w_id <;> simp at requires
      cases out_id <;> simp at requires
      have hpm : p ≠ m := by intro h; subst h; simp at requires
      have hpa : p ≠ a := by intro h; subst h; simp at requires
      have hma : m ≠ a := by intro h; subst h; simp at requires
      have hmp : (Lynx.Term.integer m).mapPut (Lynx.Term.integer p)
          ((Lynx.Term.integer a).mapPut (Lynx.Term.integer m) []) =
          [(Lynx.Term.integer a, Lynx.Term.integer m),
           (Lynx.Term.integer m, Lynx.Term.integer p)] := by
        simp [Lynx.Term.mapPut, hma]
      have hprop := (Lynx.Term.mapEnumeration
          [(Lynx.Term.integer a, Lynx.Term.integer m),
           (Lynx.Term.integer m, Lynx.Term.integer p)]).property
      refine ⟨5, fun depth hdepth => ?_⟩
      obtain ⟨d, rfl⟩ : ∃ d, depth = d + 4 := ⟨depth - 4, by omega⟩
      simp [«weighted_combine_transitive_x_alias_unsafe:ensures/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
            Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
            Erlang.maps.«keys/1»,
            Lynx.Except.andAlso,
            Lynx.Term.mapPutAll, Lynx.Term.mapEntries, hmp]
      generalize (Lynx.Term.mapEnumeration
          [(Lynx.Term.integer a, Lynx.Term.integer m),
           (Lynx.Term.integer m, Lynx.Term.integer p)]).val = es at hprop ⊢
      obtain ⟨_, hlu, hsub⟩ := hprop
      rcases es with _ | ⟨e1, _ | ⟨e2, rest⟩⟩
      · have ha := hlu (Lynx.Term.integer a)
        simp [Lynx.Term.mapLookup] at ha
      · have hmem : e1 ∈ [(Lynx.Term.integer a, Lynx.Term.integer m),
                          (Lynx.Term.integer m, Lynx.Term.integer p)] := hsub e1 (by simp)
        rcases (by simpa using hmem) with rfl | rfl
        · have hm := hlu (Lynx.Term.integer m)
          simp [Lynx.Term.mapLookup, hma] at hm
        · have ha := hlu (Lynx.Term.integer a)
          simp [Lynx.Term.mapLookup] at ha
          omega
      · cases rest with
        | nil =>
          simp [Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
                Elixir.Map.«get/2», Elixir.Map.«get/3»,
                Lynx.Term.getMapKeys, Lynx.Term.list, hpm, hpa, hma]
          rfl
        | cons e3 rest2 =>
          simp [Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
                Elixir.Map.«get/2», Elixir.Map.«get/3»,
                Lynx.Term.getMapKeys, Lynx.Term.list, hpm, hpa, hma]
          rfl
      """

    law weighted_combine_non_aliased_residual_safe(p_id, x_id, w_id, out_id),
      requires:
        is_integer(p_id) and is_integer(x_id) and is_integer(w_id) and is_integer(out_id) and
          x_id != p_id and w_id != p_id,
      ensures:
        Donation.in_place_safe?(
          {:weighted_combine,
           %{
             id: 0,
             out_node: out_id,
             x: x_id,
             weights: w_id,
             residual: p_id,
             res_type: {:bf, 16},
             type: {:bf, 16}
           }},
          p_id,
          out_id,
          %{},
          %{}
        ) == true,
      proof: ~LEAN"""
      cases p_id <;> simp [«weighted_combine_non_aliased_residual_safe:requires/4»] at requires
      rename_i p
      cases x_id <;> simp at requires
      rename_i x
      cases w_id <;> simp at requires
      rename_i w
      cases out_id <;> simp at requires
      have hxp : x ≠ p := by intro h; subst h; simp at requires
      have hwp : w ≠ p := by intro h; subst h; simp at requires
      refine ⟨4, fun depth hdepth => ?_⟩
      simp [«weighted_combine_non_aliased_residual_safe:ensures/4»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
            Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
            Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
            Erlang.maps.«keys/1»,
            Lynx.Except.andAlso,
            Lynx.Term.getMapKeys, Lynx.Term.list, hxp, hwp]
      rfl
      """

    law rope_scatter_type_mismatch_unsafe(p_id, x_id, cos_id, sin_id, out_id),
      requires:
        is_integer(p_id) and is_integer(x_id) and is_integer(cos_id) and
          is_integer(sin_id) and is_integer(out_id),
      ensures:
        Donation.in_place_safe?(
          {:rope,
           %{
             id: 0,
             out_node: out_id,
             input: x_id,
             cos: cos_id,
             sin: sin_id,
             type: {:bf, 16},
             scatter_target: p_id,
             scatter_dyn_start_ids: []
           }},
          p_id,
          out_id,
          %{},
          %{p_id => %{id: p_id, op: :parameter, shape: {4}, type: {:f, 32}}}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«rope_scatter_type_mismatch_unsafe:requires/5»] at requires
      cases x_id <;> simp at requires
      cases cos_id <;> simp at requires
      cases sin_id <;> simp at requires
      cases out_id <;> simp at requires
      refine ⟨4, fun depth hdepth => ?_⟩
      simp [«rope_scatter_type_mismatch_unsafe:ensures/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Erlang.maps.«keys/1», Erlang.erlang.«map_get/2»,
            Lynx.Term.getMapKeys, Lynx.Term.mapPutAll, Lynx.Term.mapPut,
            Lynx.Term.mapLookup, Lynx.Term.list]
      rfl
      """

    law rope_scatter_input_alias_unsafe(p_id, cos_id, sin_id, out_id),
      requires:
        is_integer(p_id) and is_integer(cos_id) and is_integer(sin_id) and is_integer(out_id),
      ensures:
        Donation.in_place_safe?(
          {:rope,
           %{
             id: 0,
             out_node: out_id,
             input: p_id,
             cos: cos_id,
             sin: sin_id,
             type: {:bf, 16},
             scatter_target: p_id,
             scatter_dyn_start_ids: []
           }},
          p_id,
          out_id,
          %{},
          %{p_id => %{id: p_id, op: :parameter, shape: {4}, type: {:bf, 16}}}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«rope_scatter_input_alias_unsafe:requires/4»] at requires
      cases cos_id <;> simp at requires
      cases sin_id <;> simp at requires
      cases out_id <;> simp at requires
      refine ⟨4, fun depth hdepth => ?_⟩
      simp [«rope_scatter_input_alias_unsafe:ensures/4»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
            Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
            Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
            Erlang.maps.«keys/1», Erlang.erlang.«map_get/2»,
            Lynx.Term.getMapKeys, Lynx.Term.mapPutAll, Lynx.Term.mapPut,
            Lynx.Term.mapLookup, Lynx.Term.list]
      rfl
      """

    law rope_scatter_gamma_alias_unsafe(p_id, x_id, cos_id, sin_id, out_id),
      requires:
        is_integer(p_id) and is_integer(x_id) and is_integer(cos_id) and
          is_integer(sin_id) and is_integer(out_id) and
          x_id != p_id and cos_id != p_id and sin_id != p_id,
      ensures:
        Donation.in_place_safe?(
          {:rope,
           %{
             id: 0,
             out_node: out_id,
             input: x_id,
             cos: cos_id,
             sin: sin_id,
             norm_gamma: p_id,
             type: {:bf, 16},
             scatter_target: p_id,
             scatter_dyn_start_ids: []
           }},
          p_id,
          out_id,
          %{},
          %{p_id => %{id: p_id, op: :parameter, shape: {4}, type: {:bf, 16}}}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«rope_scatter_gamma_alias_unsafe:requires/5»] at requires
      rename_i p
      cases x_id <;> simp at requires
      rename_i x
      cases cos_id <;> simp at requires
      rename_i c
      cases sin_id <;> simp at requires
      rename_i s
      cases out_id <;> simp at requires
      have hxp : x ≠ p := by intro h; subst h; simp at requires
      have hcp : c ≠ p := by intro h; subst h; simp at requires
      have hsp : s ≠ p := by intro h; subst h; simp at requires
      refine ⟨4, fun depth hdepth => ?_⟩
      simp [«rope_scatter_gamma_alias_unsafe:ensures/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
            Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
            Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
            Erlang.maps.«keys/1», Erlang.erlang.«map_get/2»,
            Lynx.Term.getMapKeys, Lynx.Term.mapPutAll, Lynx.Term.mapPut,
            Lynx.Term.mapLookup, Lynx.Term.list, hxp, hcp, hsp]
      rfl
      """

    law rope_scatter_non_aliased_safe(p_id, x_id, cos_id, sin_id, g_id, out_id),
      requires:
        is_integer(p_id) and is_integer(x_id) and is_integer(cos_id) and
          is_integer(sin_id) and is_integer(g_id) and is_integer(out_id) and
          x_id != p_id and cos_id != p_id and sin_id != p_id and g_id != p_id,
      ensures:
        Donation.in_place_safe?(
          {:rope,
           %{
             id: 0,
             out_node: out_id,
             input: x_id,
             cos: cos_id,
             sin: sin_id,
             norm_gamma: g_id,
             type: {:bf, 16},
             scatter_target: p_id,
             scatter_dyn_start_ids: []
           }},
          p_id,
          out_id,
          %{},
          %{p_id => %{id: p_id, op: :parameter, shape: {4}, type: {:bf, 16}}}
        ) == true,
      proof: ~LEAN"""
      cases p_id <;> simp [«rope_scatter_non_aliased_safe:requires/6»] at requires
      rename_i p
      cases x_id <;> simp at requires
      rename_i x
      cases cos_id <;> simp at requires
      rename_i c
      cases sin_id <;> simp at requires
      rename_i s
      cases g_id <;> simp at requires
      rename_i g
      cases out_id <;> simp at requires
      have hxp : x ≠ p := by intro h; subst h; simp at requires
      have hcp : c ≠ p := by intro h; subst h; simp at requires
      have hsp : s ≠ p := by intro h; subst h; simp at requires
      have hgp : g ≠ p := by intro h; subst h; simp at requires
      refine ⟨4, fun depth hdepth => ?_⟩
      simp [«rope_scatter_non_aliased_safe:ensures/6»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
            Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
            Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
            Elixir.Enum.«all?/2», Elixir.Enum.«predicate_list/3»,
            Erlang.maps.«keys/1», Erlang.erlang.«map_get/2»,
            Lynx.Term.getMapKeys, Lynx.Term.mapPutAll, Lynx.Term.mapPut,
            Lynx.Term.mapLookup, Lynx.Term.list, hxp, hcp, hsp, hgp]
      rfl
      """

    law qkv_post_k_v_target_alias_unsafe(p_id, q_id, k_id, v_id, cos_id, sin_id, k_out, v_out),
      requires:
        is_integer(p_id) and is_integer(q_id) and is_integer(k_id) and is_integer(v_id) and
          is_integer(cos_id) and is_integer(sin_id) and is_integer(k_out) and is_integer(v_out) and
          q_id != p_id and k_id != p_id and v_id != p_id and cos_id != p_id and sin_id != p_id,
      ensures:
        Donation.in_place_safe?(
          {:qkv_post,
           %{
             id: 0,
             q_out: 999,
             k_out: k_out,
             v_out: v_out,
             outputs: [999, k_out, v_out],
             q_input: q_id,
             k_input: k_id,
             v_input: v_id,
             cos: cos_id,
             sin: sin_id,
             q_norm_gamma: nil,
             k_norm_gamma: nil,
             k_target: p_id,
             v_target: p_id,
             type: {:bf, 16},
             scatter_dyn_start_ids: []
           }},
          p_id,
          k_out,
          %{},
          %{p_id => %{id: p_id, op: :parameter, shape: {4}, type: {:bf, 16}}}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«qkv_post_k_v_target_alias_unsafe:requires/8»] at requires
      rename_i p
      cases q_id <;> simp at requires
      rename_i q
      cases k_id <;> simp at requires
      rename_i k
      cases v_id <;> simp at requires
      rename_i v
      cases cos_id <;> simp at requires
      rename_i c
      cases sin_id <;> simp at requires
      rename_i s
      cases k_out <;> simp at requires
      cases v_out <;> simp at requires
      have hqp : q ≠ p := by intro h; subst h; simp at requires
      have hkp : k ≠ p := by intro h; subst h; simp at requires
      have hvp : v ≠ p := by intro h; subst h; simp at requires
      have hcp : c ≠ p := by intro h; subst h; simp at requires
      have hsp : s ≠ p := by intro h; subst h; simp at requires
      refine ⟨4, fun depth hdepth => ?_⟩
      simp [«qkv_post_k_v_target_alias_unsafe:ensures/8»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
            Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
            Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
            Elixir.Enum.«all?/2», Elixir.Enum.«predicate_list/3»,
            Erlang.maps.«keys/1», Erlang.erlang.«map_get/2»,
            Lynx.Except.andAlso, Lynx.Except.orElse,
            Lynx.Term.getMapKeys, Lynx.Term.mapPutAll, Lynx.Term.mapPut,
            Lynx.Term.mapLookup, Lynx.Term.list, hqp, hkp, hvp, hcp, hsp]
      """

    law qkv_post_q_out_never_donatable(p_id, q_out, k_out, v_out),
      requires:
        is_integer(p_id) and is_integer(q_out) and is_integer(k_out) and is_integer(v_out) and
          q_out != k_out and q_out != v_out,
      ensures:
        Donation.in_place_safe?(
          {:qkv_post,
           %{
             id: 0,
             q_out: q_out,
             k_out: k_out,
             v_out: v_out,
             outputs: [q_out, k_out, v_out],
             q_input: 1,
             k_input: 2,
             v_input: 3,
             cos: 4,
             sin: 5,
             q_norm_gamma: nil,
             k_norm_gamma: nil,
             k_target: p_id,
             v_target: 6,
             type: {:bf, 16},
             scatter_dyn_start_ids: []
           }},
          p_id,
          q_out,
          %{},
          %{p_id => %{id: p_id, op: :parameter, shape: {4}, type: {:bf, 16}}}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«qkv_post_q_out_never_donatable:requires/4»] at requires
      cases q_out <;> simp at requires
      rename_i qo
      cases k_out <;> simp at requires
      rename_i ko
      cases v_out <;> simp at requires
      rename_i vo
      have hqk : qo ≠ ko := by intro h; subst h; simp at requires
      have hqv : qo ≠ vo := by intro h; subst h; simp at requires
      refine ⟨4, fun depth hdepth => ?_⟩
      simp [«qkv_post_q_out_never_donatable:ensures/4»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
            Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
            Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
            Elixir.Enum.«all?/2», Elixir.Enum.«predicate_list/3»,
            Erlang.maps.«keys/1», Erlang.erlang.«map_get/2»,
            Lynx.Except.andAlso, Lynx.Except.orElse,
            Lynx.Term.getMapKeys, Lynx.Term.mapPutAll, Lynx.Term.mapPut,
            Lynx.Term.mapLookup, Lynx.Term.list, hqk, hqv]
      split <;> simp_all <;> split <;> simp_all <;> split <;> simp_all <;> split <;> simp_all <;> split <;> simp_all
      """

    law qkv_post_k_target_non_aliased_safe(
          p_id,
          q_id,
          k_id,
          v_id,
          cos_id,
          sin_id,
          vt_id,
          k_out
        ),
        requires:
          is_integer(p_id) and is_integer(q_id) and is_integer(k_id) and is_integer(v_id) and
            is_integer(cos_id) and is_integer(sin_id) and is_integer(vt_id) and
            is_integer(k_out) and
            q_id != p_id and k_id != p_id and v_id != p_id and
            cos_id != p_id and sin_id != p_id and vt_id != p_id,
        ensures:
          Donation.in_place_safe?(
            {:qkv_post,
             %{
               id: 0,
               q_out: 999,
               k_out: k_out,
               v_out: 998,
               outputs: [999, k_out, 998],
               q_input: q_id,
               k_input: k_id,
               v_input: v_id,
               cos: cos_id,
               sin: sin_id,
               q_norm_gamma: nil,
               k_norm_gamma: nil,
               k_target: p_id,
               v_target: vt_id,
               type: {:bf, 16},
               scatter_dyn_start_ids: []
             }},
            p_id,
            k_out,
            %{},
            %{p_id => %{id: p_id, op: :parameter, shape: {4}, type: {:bf, 16}}}
          ) == true,
        proof: ~LEAN"""
        cases p_id <;> simp [«qkv_post_k_target_non_aliased_safe:requires/8»] at requires
        rename_i p
        cases q_id <;> simp at requires
        rename_i q
        cases k_id <;> simp at requires
        rename_i k
        cases v_id <;> simp at requires
        rename_i v
        cases cos_id <;> simp at requires
        rename_i c
        cases sin_id <;> simp at requires
        rename_i s
        cases vt_id <;> simp at requires
        rename_i vt
        cases k_out <;> simp at requires
        have hqp : q ≠ p := by intro h; subst h; simp at requires
        have hkp : k ≠ p := by intro h; subst h; simp at requires
        have hvp : v ≠ p := by intro h; subst h; simp at requires
        have hcp : c ≠ p := by intro h; subst h; simp at requires
        have hsp : s ≠ p := by intro h; subst h; simp at requires
        have hvtp : vt ≠ p := by intro h; subst h; simp at requires
        refine ⟨4, fun depth hdepth => ?_⟩
        simp [«qkv_post_k_target_non_aliased_safe:ensures/8»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
              Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
              Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
              Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
              Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
              Elixir.Enum.«all?/2», Elixir.Enum.«predicate_list/3»,
              Erlang.maps.«keys/1», Erlang.erlang.«map_get/2»,
              Lynx.Except.andAlso, Lynx.Except.orElse,
              Lynx.Term.getMapKeys, Lynx.Term.mapPutAll, Lynx.Term.mapPut,
              Lynx.Term.mapLookup, Lynx.Term.list, hqp, hkp, hvp, hcp, hsp, hvtp]
        """

    law dot_stage_never_inplace_safe(p_id, out_id),
      requires: is_integer(p_id) and is_integer(out_id),
      ensures:
        Donation.in_place_safe?(
          {:dot, %{id: 0, out_node: out_id, lhs: p_id, rhs: p_id}},
          p_id,
          out_id,
          %{},
          %{}
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«dot_stage_never_inplace_safe:requires/2»] at requires
      cases out_id <;> simp at requires
      refine ⟨0, fun depth _ => ?_⟩
      simp [«dot_stage_never_inplace_safe:ensures/2»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Erlang.maps.«keys/1», Lynx.Term.list]
      """

    law custom_kernel_undeclared_inplace_rejected(p_id, out_id),
      requires: is_integer(p_id) and is_integer(out_id),
      ensures:
        Donation.in_place_safe?(
          {:custom_kernel,
           %{
             id: 0,
             inputs: [p_id],
             scalar_inputs: [],
             outputs: [out_id],
             spec: %{in_place: []}
           }},
          p_id,
          out_id,
          %{},
          %{
            p_id => %{id: p_id, op: :parameter, shape: {4}, type: {:f, 32}},
            out_id => %{id: out_id, op: :custom_kernel, shape: {4}, type: {:f, 32}}
          }
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«custom_kernel_undeclared_inplace_rejected:requires/2»] at requires
      cases out_id <;> simp at requires
      refine ⟨0, fun depth _ => ?_⟩
      simp [«custom_kernel_undeclared_inplace_rejected:ensures/2»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Erlang.maps.«keys/1», Lynx.Term.getMapKeys, Lynx.Term.list]
      """

    law custom_kernel_non_target_input_rejected(p_id, target_id, out_id),
      requires:
        is_integer(p_id) and is_integer(target_id) and is_integer(out_id) and
          p_id != target_id and p_id != out_id,
      ensures:
        Donation.in_place_safe?(
          {:custom_kernel,
           %{
             id: 0,
             inputs: [target_id, p_id],
             scalar_inputs: [],
             outputs: [out_id],
             spec: %{in_place: [{0, 0, :strict}]}
           }},
          p_id,
          out_id,
          %{},
          %{
            p_id => %{id: p_id, op: :parameter, shape: {4}, type: {:f, 32}},
            out_id => %{id: out_id, op: :custom_kernel, shape: {4}, type: {:f, 32}}
          }
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«custom_kernel_non_target_input_rejected:requires/3»] at requires
      rename_i p
      cases target_id <;> simp at requires
      rename_i t
      cases out_id <;> simp at requires
      rename_i o
      have hpt : p ≠ t := by intro h; subst h; simp at requires
      have htp : t ≠ p := Ne.symm hpt
      have hpo : p ≠ o := by intro h; subst h; simp at requires
      have hop : o ≠ p := Ne.symm hpo
      have hmp : (Lynx.Term.integer o).mapPut
          (Lynx.Term.map
            [(Lynx.Term.atom "id", Lynx.Term.integer o),
             (Lynx.Term.atom "op", Lynx.Term.atom "custom_kernel"),
             (Lynx.Term.atom "shape", Lynx.Term.tuple #[Lynx.Term.integer 4]),
             (Lynx.Term.atom "type", Lynx.Term.tuple #[Lynx.Term.atom "f", Lynx.Term.integer 32])])
          ((Lynx.Term.integer p).mapPut
            (Lynx.Term.map
              [(Lynx.Term.atom "id", Lynx.Term.integer p),
               (Lynx.Term.atom "op", Lynx.Term.atom "parameter"),
               (Lynx.Term.atom "shape", Lynx.Term.tuple #[Lynx.Term.integer 4]),
               (Lynx.Term.atom "type", Lynx.Term.tuple #[Lynx.Term.atom "f", Lynx.Term.integer 32])])
            []) =
          [(Lynx.Term.integer p,
            Lynx.Term.map
              [(Lynx.Term.atom "id", Lynx.Term.integer p),
               (Lynx.Term.atom "op", Lynx.Term.atom "parameter"),
               (Lynx.Term.atom "shape", Lynx.Term.tuple #[Lynx.Term.integer 4]),
               (Lynx.Term.atom "type", Lynx.Term.tuple #[Lynx.Term.atom "f", Lynx.Term.integer 32])]),
           (Lynx.Term.integer o,
            Lynx.Term.map
              [(Lynx.Term.atom "id", Lynx.Term.integer o),
               (Lynx.Term.atom "op", Lynx.Term.atom "custom_kernel"),
               (Lynx.Term.atom "shape", Lynx.Term.tuple #[Lynx.Term.integer 4]),
               (Lynx.Term.atom "type", Lynx.Term.tuple #[Lynx.Term.atom "f", Lynx.Term.integer 32])])] := by
        simp [Lynx.Term.mapPut, hop]
      refine ⟨4, fun depth hdepth => ?_⟩
      simp [«custom_kernel_non_target_input_rejected:ensures/3»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Elixir.DarkFlameMaster.Donation.«find_custom_in_place_pair/3»,
            Elixir.DarkFlameMaster.Donation.«fetch_list_at/2»,
            Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
            Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
            Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
            Erlang.maps.«keys/1», Erlang.erlang.«map_get/2»,
            Lynx.Except.andAlso,
            Lynx.Term.getMapKeys, Lynx.Term.mapPutAll, Lynx.Term.mapLookup, Lynx.Term.list,
            hmp, hop, htp]
      """

    law custom_kernel_self_alias_via_view_chain_rejected(p_id, a_id, out_id),
      requires:
        is_integer(p_id) and is_integer(a_id) and is_integer(out_id) and
          p_id != a_id and p_id != out_id,
      ensures:
        Donation.in_place_safe?(
          {:custom_kernel,
           %{
             id: 0,
             inputs: [p_id, a_id],
             scalar_inputs: [],
             outputs: [out_id],
             spec: %{in_place: [{0, 0, :strict}]}
           }},
          p_id,
          out_id,
          %{a_id => p_id},
          %{
            p_id => %{id: p_id, op: :parameter, shape: {4}, type: {:f, 32}},
            out_id => %{id: out_id, op: :custom_kernel, shape: {4}, type: {:f, 32}}
          }
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«custom_kernel_self_alias_via_view_chain_rejected:requires/3»] at requires
      rename_i p
      cases a_id <;> simp at requires
      rename_i a
      cases out_id <;> simp at requires
      rename_i o
      have hpa : p ≠ a := by intro h; subst h; simp at requires
      have hpo : p ≠ o := by intro h; subst h; simp at requires
      have hop : o ≠ p := Ne.symm hpo
      have h_enum := (Lynx.Term.mapEnumeration [(Lynx.Term.integer a, Lynx.Term.integer p)]).property
      refine ⟨6, fun depth hdepth => ?_⟩
      obtain ⟨d, rfl⟩ : ∃ d, depth = d + 5 := ⟨depth - 5, by omega⟩
      simp [«custom_kernel_self_alias_via_view_chain_rejected:ensures/3»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Erlang.maps.«keys/1»,
            Lynx.Term.mapPutAll, Lynx.Term.mapPut, Lynx.Term.mapLookup, Lynx.Term.mapEntries]
      generalize (Lynx.Term.mapEnumeration [(Lynx.Term.integer a, Lynx.Term.integer p)]).val = es at h_enum ⊢
      obtain ⟨_, hlu, hsub⟩ := h_enum
      rcases es with _ | ⟨e1, rest⟩
      · have ha := hlu (Lynx.Term.integer a)
        simp [Lynx.Term.mapLookup] at ha
      · have hmem : e1 ∈ [(Lynx.Term.integer a, Lynx.Term.integer p)] := hsub e1 (by simp)
        have he1 : e1 = (Lynx.Term.integer a, Lynx.Term.integer p) := by simpa using hmem
        subst he1
        cases rest with
        | nil =>
          simp [Elixir.DarkFlameMaster.Donation.«find_custom_in_place_pair/3»,
                Elixir.DarkFlameMaster.Donation.«fetch_list_at/2»,
                Elixir.DarkFlameMaster.Donation.«no_other_input_aliases?/5»,
                Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
                Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
                Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
                Elixir.Map.«get/2», Elixir.Map.«get/3»,
                Erlang.erlang.«map_get/2»,
                Lynx.Except.andAlso,
                Lynx.Term.getMapKeys, Lynx.Term.mapLookup, Lynx.Term.list,
                hpa, hop]
        | cons e2 rest2 =>
          simp [Elixir.DarkFlameMaster.Donation.«find_custom_in_place_pair/3»,
                Elixir.DarkFlameMaster.Donation.«fetch_list_at/2»,
                Elixir.DarkFlameMaster.Donation.«no_other_input_aliases?/5»,
                Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
                Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
                Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
                Elixir.Map.«get/2», Elixir.Map.«get/3»,
                Erlang.erlang.«map_get/2»,
                Lynx.Except.andAlso,
                Lynx.Term.getMapKeys, Lynx.Term.mapLookup, Lynx.Term.list,
                hpa, hop]
      """

    law custom_kernel_scalar_alias_via_view_chain_rejected(p_id, a_id, out_id),
      requires:
        is_integer(p_id) and is_integer(a_id) and is_integer(out_id) and
          p_id != a_id and p_id != out_id,
      ensures:
        Donation.in_place_safe?(
          {:custom_kernel,
           %{
             id: 0,
             inputs: [p_id],
             scalar_inputs: [a_id],
             outputs: [out_id],
             spec: %{in_place: [{0, 0, :strict}]}
           }},
          p_id,
          out_id,
          %{a_id => p_id},
          %{
            p_id => %{id: p_id, op: :parameter, shape: {}, type: {:f, 32}},
            out_id => %{id: out_id, op: :custom_kernel, shape: {}, type: {:f, 32}}
          }
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«custom_kernel_scalar_alias_via_view_chain_rejected:requires/3»] at requires
      rename_i p
      cases a_id <;> simp at requires
      rename_i a
      cases out_id <;> simp at requires
      rename_i o
      have hpa : p ≠ a := by intro h; subst h; simp at requires
      have hpo : p ≠ o := by intro h; subst h; simp at requires
      have hop : o ≠ p := Ne.symm hpo
      have h_enum := (Lynx.Term.mapEnumeration [(Lynx.Term.integer a, Lynx.Term.integer p)]).property
      refine ⟨6, fun depth hdepth => ?_⟩
      obtain ⟨d, rfl⟩ : ∃ d, depth = d + 5 := ⟨depth - 5, by omega⟩
      simp [«custom_kernel_scalar_alias_via_view_chain_rejected:ensures/3»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Erlang.maps.«keys/1»,
            Lynx.Term.mapPutAll, Lynx.Term.mapPut, Lynx.Term.mapLookup, Lynx.Term.mapEntries]
      generalize (Lynx.Term.mapEnumeration [(Lynx.Term.integer a, Lynx.Term.integer p)]).val = es at h_enum ⊢
      obtain ⟨_, hlu, hsub⟩ := h_enum
      rcases es with _ | ⟨e1, rest⟩
      · have ha := hlu (Lynx.Term.integer a)
        simp [Lynx.Term.mapLookup] at ha
      · have hmem : e1 ∈ [(Lynx.Term.integer a, Lynx.Term.integer p)] := hsub e1 (by simp)
        have he1 : e1 = (Lynx.Term.integer a, Lynx.Term.integer p) := by simpa using hmem
        subst he1
        cases rest with
        | nil =>
          simp [Elixir.DarkFlameMaster.Donation.«find_custom_in_place_pair/3»,
                Elixir.DarkFlameMaster.Donation.«fetch_list_at/2»,
                Elixir.DarkFlameMaster.Donation.«no_other_input_aliases?/5»,
                Elixir.DarkFlameMaster.Donation.«no_node_aliases?/3»,
                Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
                Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
                Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
                Elixir.Map.«get/2», Elixir.Map.«get/3»,
                Erlang.erlang.«map_get/2»,
                Lynx.Except.andAlso,
                Lynx.Term.getMapKeys, Lynx.Term.mapLookup, Lynx.Term.list,
                hpa, hop]
        | cons e2 rest2 =>
          simp [Elixir.DarkFlameMaster.Donation.«find_custom_in_place_pair/3»,
                Elixir.DarkFlameMaster.Donation.«fetch_list_at/2»,
                Elixir.DarkFlameMaster.Donation.«no_other_input_aliases?/5»,
                Elixir.DarkFlameMaster.Donation.«no_node_aliases?/3»,
                Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
                Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
                Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
                Elixir.Map.«get/2», Elixir.Map.«get/3»,
                Erlang.erlang.«map_get/2»,
                Lynx.Except.andAlso,
                Lynx.Term.getMapKeys, Lynx.Term.mapLookup, Lynx.Term.list,
                hpa, hop]
      """

    law custom_kernel_mismatching_out_id_rejected(p_id, out0, out1),
      requires: is_integer(p_id) and is_integer(out0) and is_integer(out1) and out0 != out1,
      ensures:
        Donation.in_place_safe?(
          {:custom_kernel,
           %{
             id: 0,
             inputs: [p_id],
             scalar_inputs: [],
             outputs: [out0, out1],
             spec: %{in_place: [{0, 0, :strict}]}
           }},
          p_id,
          out1,
          %{},
          %{
            p_id => %{id: p_id, op: :parameter, shape: {4}, type: {:f, 32}},
            out1 => %{id: out1, op: :custom_kernel, shape: {4}, type: {:f, 32}}
          }
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«custom_kernel_mismatching_out_id_rejected:requires/3»] at requires
      cases out0 <;> simp at requires
      rename_i o0
      cases out1 <;> simp at requires
      rename_i o1
      have hne : o0 ≠ o1 := by intro h; subst h; simp at requires
      refine ⟨4, fun depth hdepth => ?_⟩
      simp [«custom_kernel_mismatching_out_id_rejected:ensures/3»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Elixir.DarkFlameMaster.Donation.«find_custom_in_place_pair/3»,
            Elixir.DarkFlameMaster.Donation.«fetch_list_at/2»,
            Erlang.maps.«keys/1», Lynx.Term.getMapKeys, Lynx.Term.list, hne]
      """

    law custom_kernel_strict_shape_mismatch_rejected(p_id, out_id),
      requires: is_integer(p_id) and is_integer(out_id) and p_id != out_id,
      ensures:
        Donation.in_place_safe?(
          {:custom_kernel,
           %{
             id: 0,
             inputs: [p_id],
             scalar_inputs: [],
             outputs: [out_id],
             spec: %{in_place: [{0, 0, :strict}]}
           }},
          p_id,
          out_id,
          %{},
          %{
            p_id => %{id: p_id, op: :parameter, shape: {4}, type: {:f, 32}},
            out_id => %{id: out_id, op: :custom_kernel, shape: {2, 2}, type: {:f, 32}}
          }
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«custom_kernel_strict_shape_mismatch_rejected:requires/2»] at requires
      rename_i p
      cases out_id <;> simp at requires
      rename_i o
      have hpo : p ≠ o := by intro h; subst h; simp at requires
      have hop : o ≠ p := Ne.symm hpo
      refine ⟨6, fun depth hdepth => ?_⟩
      obtain ⟨d, rfl⟩ : ∃ d, depth = d + 5 := ⟨depth - 5, by omega⟩
      simp [«custom_kernel_strict_shape_mismatch_rejected:ensures/2»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Elixir.DarkFlameMaster.Donation.«find_custom_in_place_pair/3»,
            Elixir.DarkFlameMaster.Donation.«fetch_list_at/2»,
            Elixir.DarkFlameMaster.Donation.«no_other_input_aliases?/5»,
            Elixir.DarkFlameMaster.Donation.«no_node_aliases?/3»,
            Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
            Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
            Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
            Elixir.DarkFlameMaster.Types.«shape_size/1»,
            Elixir.DarkFlameMaster.Types.«byte_width/1»,
            Elixir.DarkFlameMaster.SymDim.«shape_size/1»,
            Elixir.DarkFlameMaster.SymDim.«mul/2»,
            Elixir.DarkFlameMaster.SymDim.«-shape_size/1-fun-0-/2»,
            Erlang.program.«Elixir.DarkFlameMaster.SymDim:-shape_size/1-fun-0-/2».pure,
            Elixir.Enum.«reduce/3»,
            Elixir.Enum.«-reduce/3-lists^foldl/2-/3»,
            Erlang.erlang.«tuple_to_list/1»,
            Erlang.erlang.«is_function/2»,
            Elixir.Map.«get/3», Erlang.maps.«keys/1», Erlang.erlang.«map_get/2»,
            Lynx.Except.andAlso,
            Lynx.Term.getMapKeys, Lynx.Term.mapPutAll, Lynx.Term.mapPut,
            Lynx.Term.mapLookup, Lynx.Term.list, hop]
      rfl
      """

    law custom_kernel_strict_type_mismatch_rejected(p_id, out_id),
      requires: is_integer(p_id) and is_integer(out_id) and p_id != out_id,
      ensures:
        Donation.in_place_safe?(
          {:custom_kernel,
           %{
             id: 0,
             inputs: [p_id],
             scalar_inputs: [],
             outputs: [out_id],
             spec: %{in_place: [{0, 0, :strict}]}
           }},
          p_id,
          out_id,
          %{},
          %{
            p_id => %{id: p_id, op: :parameter, shape: {4}, type: {:f, 32}},
            out_id => %{id: out_id, op: :custom_kernel, shape: {4}, type: {:u, 32}}
          }
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«custom_kernel_strict_type_mismatch_rejected:requires/2»] at requires
      rename_i p
      cases out_id <;> simp at requires
      rename_i o
      have hpo : p ≠ o := by intro h; subst h; simp at requires
      have hop : o ≠ p := Ne.symm hpo
      refine ⟨6, fun depth hdepth => ?_⟩
      obtain ⟨d, rfl⟩ : ∃ d, depth = d + 5 := ⟨depth - 5, by omega⟩
      simp [«custom_kernel_strict_type_mismatch_rejected:ensures/2»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Elixir.DarkFlameMaster.Donation.«find_custom_in_place_pair/3»,
            Elixir.DarkFlameMaster.Donation.«fetch_list_at/2»,
            Elixir.DarkFlameMaster.Donation.«no_other_input_aliases?/5»,
            Elixir.DarkFlameMaster.Donation.«no_node_aliases?/3»,
            Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
            Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
            Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
            Elixir.DarkFlameMaster.Types.«shape_size/1»,
            Elixir.DarkFlameMaster.Types.«byte_width/1»,
            Elixir.DarkFlameMaster.SymDim.«shape_size/1»,
            Elixir.DarkFlameMaster.SymDim.«mul/2»,
            Elixir.DarkFlameMaster.SymDim.«-shape_size/1-fun-0-/2»,
            Erlang.program.«Elixir.DarkFlameMaster.SymDim:-shape_size/1-fun-0-/2».pure,
            Elixir.Enum.«reduce/3»,
            Elixir.Enum.«-reduce/3-lists^foldl/2-/3»,
            Erlang.erlang.«tuple_to_list/1»,
            Erlang.erlang.«is_function/2»,
            Elixir.Map.«get/3», Erlang.maps.«keys/1», Erlang.erlang.«map_get/2»,
            Lynx.Except.andAlso,
            Lynx.Term.getMapKeys, Lynx.Term.mapPutAll, Lynx.Term.mapPut,
            Lynx.Term.mapLookup, Lynx.Term.list, hop]
      rfl
      """

    law custom_kernel_bitcast_bytesize_mismatch_rejected(p_id, out_id),
      requires: is_integer(p_id) and is_integer(out_id) and p_id != out_id,
      ensures:
        Donation.in_place_safe?(
          {:custom_kernel,
           %{
             id: 0,
             inputs: [p_id],
             scalar_inputs: [],
             outputs: [out_id],
             spec: %{in_place: [{0, 0, :bitcast}]}
           }},
          p_id,
          out_id,
          %{},
          %{
            p_id => %{id: p_id, op: :parameter, shape: {4}, type: {:f, 32}},
            out_id => %{id: out_id, op: :custom_kernel, shape: {4}, type: {:f, 16}}
          }
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«custom_kernel_bitcast_bytesize_mismatch_rejected:requires/2»] at requires
      rename_i p
      cases out_id <;> simp at requires
      rename_i o
      have hpo : p ≠ o := by intro h; subst h; simp at requires
      have hop : o ≠ p := Ne.symm hpo
      refine ⟨6, fun depth hdepth => ?_⟩
      obtain ⟨d, rfl⟩ : ∃ d, depth = d + 5 := ⟨depth - 5, by omega⟩
      simp [«custom_kernel_bitcast_bytesize_mismatch_rejected:ensures/2»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Elixir.DarkFlameMaster.Donation.«find_custom_in_place_pair/3»,
            Elixir.DarkFlameMaster.Donation.«fetch_list_at/2»,
            Elixir.DarkFlameMaster.Donation.«no_other_input_aliases?/5»,
            Elixir.DarkFlameMaster.Donation.«no_node_aliases?/3»,
            Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
            Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
            Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
            Elixir.DarkFlameMaster.Types.«shape_size/1»,
            Elixir.DarkFlameMaster.Types.«byte_width/1»,
            Elixir.DarkFlameMaster.SymDim.«shape_size/1»,
            Elixir.DarkFlameMaster.SymDim.«mul/2»,
            Elixir.DarkFlameMaster.SymDim.«-shape_size/1-fun-0-/2»,
            Erlang.program.«Elixir.DarkFlameMaster.SymDim:-shape_size/1-fun-0-/2».pure,
            Elixir.Enum.«reduce/3»,
            Elixir.Enum.«-reduce/3-lists^foldl/2-/3»,
            Erlang.erlang.«tuple_to_list/1»,
            Erlang.erlang.«is_function/2»,
            Elixir.Map.«get/3», Erlang.maps.«keys/1», Erlang.erlang.«map_get/2»,
            Lynx.Except.andAlso,
            Lynx.Term.getMapKeys, Lynx.Term.mapPutAll, Lynx.Term.mapPut,
            Lynx.Term.mapLookup, Lynx.Term.list, hop]
      """

    law custom_kernel_multihop_view_chain_rejected(p_id, a1, a2, out_id),
      requires:
        is_integer(p_id) and is_integer(a1) and is_integer(a2) and is_integer(out_id) and
          p_id != a1 and p_id != a2 and a1 != a2 and p_id != out_id,
      ensures:
        Donation.in_place_safe?(
          {:custom_kernel,
           %{
             id: 0,
             inputs: [p_id, a2],
             scalar_inputs: [],
             outputs: [out_id],
             spec: %{in_place: [{0, 0, :strict}]}
           }},
          p_id,
          out_id,
          %{a1 => p_id, a2 => a1},
          %{
            p_id => %{id: p_id, op: :parameter, shape: {4}, type: {:f, 32}},
            out_id => %{id: out_id, op: :custom_kernel, shape: {4}, type: {:f, 32}}
          }
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«custom_kernel_multihop_view_chain_rejected:requires/4»] at requires
      rename_i p
      cases a1 <;> simp at requires
      rename_i x1
      cases a2 <;> simp at requires
      rename_i x2
      cases out_id <;> simp at requires
      rename_i o
      have hpx1 : p ≠ x1 := by intro h; subst h; simp at requires
      have hpx2 : p ≠ x2 := by intro h; subst h; simp at requires
      have hx12 : x1 ≠ x2 := by intro h; subst h; simp at requires
      have hx21 : x2 ≠ x1 := Ne.symm hx12
      have hpo : p ≠ o := by intro h; subst h; simp at requires
      have hop : o ≠ p := Ne.symm hpo
      have h_enum := (Lynx.Term.mapEnumeration
        [(Lynx.Term.integer x1, Lynx.Term.integer p),
         (Lynx.Term.integer x2, Lynx.Term.integer x1)]).property
      refine ⟨8, fun depth hdepth => ?_⟩
      obtain ⟨d, rfl⟩ : ∃ d, depth = d + 7 := ⟨depth - 7, by omega⟩
      simp [«custom_kernel_multihop_view_chain_rejected:ensures/4»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Erlang.maps.«keys/1»,
            Lynx.Term.mapPutAll, Lynx.Term.mapPut, Lynx.Term.mapLookup, Lynx.Term.mapEntries,
            hx21, hop]
      generalize (Lynx.Term.mapEnumeration
        [(Lynx.Term.integer x1, Lynx.Term.integer p),
         (Lynx.Term.integer x2, Lynx.Term.integer x1)]).val = es at h_enum ⊢
      obtain ⟨_, hlu, hsub⟩ := h_enum
      rcases es with _ | ⟨e1, rest⟩
      · have h1 := hlu (Lynx.Term.integer x1)
        simp [Lynx.Term.mapLookup] at h1
      · rcases rest with _ | ⟨e2, rest2⟩
        · have h1 := hlu (Lynx.Term.integer x1)
          have h2 := hlu (Lynx.Term.integer x2)
          have hm1 : e1 ∈ [(Lynx.Term.integer x1, Lynx.Term.integer p),
                           (Lynx.Term.integer x2, Lynx.Term.integer x1)] := hsub e1 (by simp)
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hm1
          rcases hm1 with rfl | rfl
          · simp [Lynx.Term.mapLookup, hx21] at h2
          · simp [Lynx.Term.mapLookup, hx12] at h1
        · cases rest2 with
          | nil =>
            simp [Elixir.DarkFlameMaster.Donation.«find_custom_in_place_pair/3»,
                  Elixir.DarkFlameMaster.Donation.«fetch_list_at/2»,
                  Elixir.DarkFlameMaster.Donation.«no_other_input_aliases?/5»,
                  Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
                  Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
                  Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
                  Elixir.Map.«get/2», Elixir.Map.«get/3»,
                  Erlang.erlang.«map_get/2»,
                  Lynx.Except.andAlso,
                  Lynx.Term.getMapKeys, Lynx.Term.mapLookup, Lynx.Term.list,
                  hpx1, hpx2, hx21, hop]
          | cons e3 rest3 =>
            simp [Elixir.DarkFlameMaster.Donation.«find_custom_in_place_pair/3»,
                  Elixir.DarkFlameMaster.Donation.«fetch_list_at/2»,
                  Elixir.DarkFlameMaster.Donation.«no_other_input_aliases?/5»,
                  Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
                  Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
                  Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
                  Elixir.Map.«get/2», Elixir.Map.«get/3»,
                  Erlang.erlang.«map_get/2»,
                  Lynx.Except.andAlso,
                  Lynx.Term.getMapKeys, Lynx.Term.mapLookup, Lynx.Term.list,
                  hpx1, hpx2, hx21, hop]
      """

    law custom_kernel_scalar_multihop_view_chain_rejected(p_id, a1, a2, out_id),
      requires:
        is_integer(p_id) and is_integer(a1) and is_integer(a2) and is_integer(out_id) and
          p_id != a1 and p_id != a2 and a1 != a2 and p_id != out_id,
      ensures:
        Donation.in_place_safe?(
          {:custom_kernel,
           %{
             id: 0,
             inputs: [p_id],
             scalar_inputs: [a2],
             outputs: [out_id],
             spec: %{in_place: [{0, 0, :strict}]}
           }},
          p_id,
          out_id,
          %{a1 => p_id, a2 => a1},
          %{
            p_id => %{id: p_id, op: :parameter, shape: {}, type: {:f, 32}},
            out_id => %{id: out_id, op: :custom_kernel, shape: {}, type: {:f, 32}}
          }
        ) == false,
      proof: ~LEAN"""
      cases p_id <;> simp [«custom_kernel_scalar_multihop_view_chain_rejected:requires/4»] at requires
      rename_i p
      cases a1 <;> simp at requires
      rename_i x1
      cases a2 <;> simp at requires
      rename_i x2
      cases out_id <;> simp at requires
      rename_i o
      have hpx1 : p ≠ x1 := by intro h; subst h; simp at requires
      have hpx2 : p ≠ x2 := by intro h; subst h; simp at requires
      have hx12 : x1 ≠ x2 := by intro h; subst h; simp at requires
      have hx21 : x2 ≠ x1 := Ne.symm hx12
      have hpo : p ≠ o := by intro h; subst h; simp at requires
      have hop : o ≠ p := Ne.symm hpo
      have h_enum := (Lynx.Term.mapEnumeration
        [(Lynx.Term.integer x1, Lynx.Term.integer p),
         (Lynx.Term.integer x2, Lynx.Term.integer x1)]).property
      refine ⟨8, fun depth hdepth => ?_⟩
      obtain ⟨d, rfl⟩ : ∃ d, depth = d + 7 := ⟨depth - 7, by omega⟩
      simp [«custom_kernel_scalar_multihop_view_chain_rejected:ensures/4»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe?/5»,
            Elixir.DarkFlameMaster.Donation.«in_place_safe_stage?/5»,
            Erlang.maps.«keys/1»,
            Lynx.Term.mapPutAll, Lynx.Term.mapPut, Lynx.Term.mapLookup, Lynx.Term.mapEntries,
            hx21, hop]
      generalize (Lynx.Term.mapEnumeration
        [(Lynx.Term.integer x1, Lynx.Term.integer p),
         (Lynx.Term.integer x2, Lynx.Term.integer x1)]).val = es at h_enum ⊢
      obtain ⟨_, hlu, hsub⟩ := h_enum
      rcases es with _ | ⟨e1, rest⟩
      · have h1 := hlu (Lynx.Term.integer x1)
        simp [Lynx.Term.mapLookup] at h1
      · rcases rest with _ | ⟨e2, rest2⟩
        · have h1 := hlu (Lynx.Term.integer x1)
          have h2 := hlu (Lynx.Term.integer x2)
          have hm1 : e1 ∈ [(Lynx.Term.integer x1, Lynx.Term.integer p),
                           (Lynx.Term.integer x2, Lynx.Term.integer x1)] := hsub e1 (by simp)
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hm1
          rcases hm1 with rfl | rfl
          · simp [Lynx.Term.mapLookup, hx21] at h2
          · simp [Lynx.Term.mapLookup, hx12] at h1
        · cases rest2 with
          | nil =>
            simp [Elixir.DarkFlameMaster.Donation.«find_custom_in_place_pair/3»,
                  Elixir.DarkFlameMaster.Donation.«fetch_list_at/2»,
                  Elixir.DarkFlameMaster.Donation.«no_other_input_aliases?/5»,
                  Elixir.DarkFlameMaster.Donation.«no_node_aliases?/3»,
                  Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
                  Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
                  Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
                  Elixir.Map.«get/2», Elixir.Map.«get/3»,
                  Erlang.erlang.«map_get/2»,
                  Lynx.Except.andAlso,
                  Lynx.Term.getMapKeys, Lynx.Term.mapLookup, Lynx.Term.list,
                  hpx1, hpx2, hx21, hop]
          | cons e3 rest3 =>
            simp [Elixir.DarkFlameMaster.Donation.«find_custom_in_place_pair/3»,
                  Elixir.DarkFlameMaster.Donation.«fetch_list_at/2»,
                  Elixir.DarkFlameMaster.Donation.«no_other_input_aliases?/5»,
                  Elixir.DarkFlameMaster.Donation.«no_node_aliases?/3»,
                  Elixir.DarkFlameMaster.Donation.«resolve_alias_root_fuel/3»,
                  Elixir.DarkFlameMaster.Donation.«-in_place_safe?/5-fun-0-/3»,
                  Erlang.program.«Elixir.DarkFlameMaster.Donation:-in_place_safe?/5-fun-0-/1».pure,
                  Elixir.Map.«get/2», Elixir.Map.«get/3»,
                  Erlang.erlang.«map_get/2»,
                  Lynx.Except.andAlso,
                  Lynx.Term.getMapKeys, Lynx.Term.mapLookup, Lynx.Term.list,
                  hpx1, hpx2, hx21, hop]
      """

    law segment_non_donatable_never_donated(
          nid,
          step_idx,
          last_use,
          scope_out,
          exposed,
          init_don,
          loop_outer
        ),
        requires:
          is_integer(nid) and is_integer(step_idx) and is_map(last_use) and is_map(scope_out) and
            is_map(exposed) and is_map(init_don) and is_map(loop_outer) and
            not Map.has_key?(init_don, nid),
        ensures:
          Donation.segment_input_donatable?(
            nid,
            step_idx,
            last_use,
            scope_out,
            exposed,
            init_don,
            loop_outer
          ) == false,
        proof: ~LEAN"""
        cases nid <;> simp [«segment_non_donatable_never_donated:requires/7»] at requires
        rename_i n
        cases step_idx <;> simp at requires
        cases last_use <;> simp at requires
        cases scope_out <;> simp at requires
        cases exposed <;> simp at requires
        cases init_don <;> simp at requires
        rename_i id_entries
        cases loop_outer <;> simp at requires
        simp [Erlang.erlang.«is_map_key/2», Erlang.erlang.«not/1»] at requires
        cases hlu : Lynx.Term.mapLookup id_entries (Lynx.Term.integer n) with
        | some _ => simp [hlu] at requires
        | none =>
          simp [«segment_non_donatable_never_donated:ensures/7»,
                Elixir.DarkFlameMaster.Donation.«segment_input_donatable?/7»,
                Erlang.erlang.«is_map_key/2», hlu, Lynx.Except.andAlso]
        """

    law segment_exposed_never_donated(
          nid,
          step_idx,
          last_use,
          scope_out,
          exposed,
          init_don,
          loop_outer
        ),
        requires:
          is_integer(nid) and is_integer(step_idx) and is_map(last_use) and is_map(scope_out) and
            is_map(exposed) and is_map(init_don) and is_map(loop_outer) and
            Map.has_key?(exposed, nid),
        ensures:
          Donation.segment_input_donatable?(
            nid,
            step_idx,
            last_use,
            scope_out,
            exposed,
            init_don,
            loop_outer
          ) == false,
        proof: ~LEAN"""
        cases nid <;> simp [«segment_exposed_never_donated:requires/7»] at requires
        rename_i n
        cases step_idx <;> simp at requires
        cases last_use <;> simp at requires
        cases scope_out <;> simp at requires
        cases exposed <;> simp at requires
        rename_i ex_entries
        cases init_don <;> simp at requires
        rename_i id_entries
        cases loop_outer <;> simp at requires
        simp [Erlang.erlang.«is_map_key/2»] at requires
        cases hex : Lynx.Term.mapLookup ex_entries (Lynx.Term.integer n) with
        | none => simp [hex] at requires
        | some _ =>
          simp [«segment_exposed_never_donated:ensures/7»,
                Elixir.DarkFlameMaster.Donation.«segment_input_donatable?/7»,
                Erlang.erlang.«is_map_key/2», Erlang.erlang.«not/1»,
                hex, Lynx.Except.andAlso]
          cases Lynx.Term.mapLookup id_entries (Lynx.Term.integer n) <;> simp
        """

    law segment_scope_output_never_donated(
          nid,
          step_idx,
          last_use,
          scope_out,
          exposed,
          init_don,
          loop_outer
        ),
        requires:
          is_integer(nid) and is_integer(step_idx) and is_map(last_use) and is_map(scope_out) and
            is_map(exposed) and is_map(init_don) and is_map(loop_outer) and
            Map.has_key?(scope_out, nid),
        ensures:
          Donation.segment_input_donatable?(
            nid,
            step_idx,
            last_use,
            scope_out,
            exposed,
            init_don,
            loop_outer
          ) == false,
        proof: ~LEAN"""
        cases nid <;> simp [«segment_scope_output_never_donated:requires/7»] at requires
        rename_i n
        cases step_idx <;> simp at requires
        cases last_use <;> simp at requires
        cases scope_out <;> simp at requires
        rename_i so_entries
        cases exposed <;> simp at requires
        rename_i ex_entries
        cases init_don <;> simp at requires
        rename_i id_entries
        cases loop_outer <;> simp at requires
        simp [Erlang.erlang.«is_map_key/2»] at requires
        cases hso : Lynx.Term.mapLookup so_entries (Lynx.Term.integer n) with
        | none => simp [hso] at requires
        | some _ =>
          simp [«segment_scope_output_never_donated:ensures/7»,
                Elixir.DarkFlameMaster.Donation.«segment_input_donatable?/7»,
                Erlang.erlang.«is_map_key/2», Erlang.erlang.«not/1»,
                hso, Lynx.Except.andAlso]
          cases Lynx.Term.mapLookup id_entries (Lynx.Term.integer n) with
          | none => simp
          | some _ =>
            cases Lynx.Term.mapLookup ex_entries (Lynx.Term.integer n) <;> simp
        """

    law segment_loop_outer_never_donated(
          nid,
          step_idx,
          last_use,
          scope_out,
          exposed,
          init_don,
          loop_outer
        ),
        requires:
          is_integer(nid) and is_integer(step_idx) and is_map(last_use) and is_map(scope_out) and
            is_map(exposed) and is_map(init_don) and is_map(loop_outer) and
            Map.has_key?(loop_outer, nid),
        ensures:
          Donation.segment_input_donatable?(
            nid,
            step_idx,
            last_use,
            scope_out,
            exposed,
            init_don,
            loop_outer
          ) == false,
        proof: ~LEAN"""
        cases nid <;> simp [«segment_loop_outer_never_donated:requires/7»] at requires
        rename_i n
        cases step_idx <;> simp at requires
        cases last_use <;> simp at requires
        cases scope_out <;> simp at requires
        rename_i so_entries
        cases exposed <;> simp at requires
        rename_i ex_entries
        cases init_don <;> simp at requires
        rename_i id_entries
        cases loop_outer <;> simp at requires
        rename_i lo_entries
        simp [Erlang.erlang.«is_map_key/2»] at requires
        cases hlo : Lynx.Term.mapLookup lo_entries (Lynx.Term.integer n) with
        | none => simp [hlo] at requires
        | some _ =>
          simp [«segment_loop_outer_never_donated:ensures/7»,
                Elixir.DarkFlameMaster.Donation.«segment_input_donatable?/7»,
                Erlang.erlang.«is_map_key/2», Erlang.erlang.«not/1»,
                hlo, Lynx.Except.andAlso]
          cases Lynx.Term.mapLookup id_entries (Lynx.Term.integer n) with
          | none => simp
          | some _ =>
            cases Lynx.Term.mapLookup ex_entries (Lynx.Term.integer n) with
            | some _ => simp
            | none =>
              cases Lynx.Term.mapLookup so_entries (Lynx.Term.integer n) <;> simp
        """

    law segment_live_after_never_donated(
          nid,
          step_idx,
          later_idx,
          last_use,
          scope_out,
          exposed,
          init_don,
          loop_outer
        ),
        requires:
          is_integer(nid) and is_integer(step_idx) and is_integer(later_idx) and
            later_idx > step_idx and is_map(last_use) and is_map(scope_out) and
            is_map(exposed) and is_map(init_don) and is_map(loop_outer) and
            Map.get(last_use, nid) === later_idx,
        ensures:
          Donation.segment_input_donatable?(
            nid,
            step_idx,
            last_use,
            scope_out,
            exposed,
            init_don,
            loop_outer
          ) == false,
        proof: ~LEAN"""
        cases nid <;> simp [«segment_live_after_never_donated:requires/8»] at requires
        rename_i n
        cases step_idx <;> simp at requires
        rename_i si
        cases later_idx <;> simp at requires
        rename_i li
        cases last_use <;> simp at requires
        rename_i lu_entries
        cases scope_out <;> simp at requires
        rename_i so_entries
        cases exposed <;> simp at requires
        rename_i ex_entries
        cases init_don <;> simp at requires
        rename_i id_entries
        cases loop_outer <;> simp at requires
        rename_i lo_entries
        have hgt : si < li := by by_cases h : si < li <;> simp [h] at requires <;> exact h
        have hnotle : ¬ (li ≤ si) := by omega
        simp [hgt, Elixir.Map.«get/2», Elixir.Map.«get/3», Erlang.erlang.«=:=/2»] at requires
        cases hlu : Lynx.Term.getMapKeys [Lynx.Term.integer n] (Lynx.Term.map lu_entries) with
        | nil => simp [hlu, Lynx.Term.fuel, Lynx.Term.compareExact, Lynx.Term.Compare.compareStep] at requires
        | cons v rest =>
          cases rest with
          | cons _ _ => simp [hlu, Lynx.Term.fuel, Lynx.Term.compareExact, Lynx.Term.Compare.compareStep] at requires
          | nil =>
            simp [hlu] at requires
            have hv : v = Lynx.Term.integer li := by
              cases v with
              | integer vi =>
                simp at requires
                exact congrArg Lynx.Term.integer requires
              | _ =>
                first
                | simp at requires
                | simp [Lynx.Term.fuel, Lynx.Term.compareExact, Lynx.Term.Compare.compareStep] at requires
            subst hv
            simp [«segment_live_after_never_donated:ensures/8»,
                  Elixir.DarkFlameMaster.Donation.«segment_input_donatable?/7»,
                  Erlang.erlang.«is_map_key/2», Erlang.erlang.«not/1»,
                  Elixir.Map.«get/2», Elixir.Map.«get/3»,
                  hlu, hnotle, Lynx.Except.andAlso]
            cases Lynx.Term.mapLookup id_entries (Lynx.Term.integer n) with
            | none => simp
            | some _ =>
              cases Lynx.Term.mapLookup ex_entries (Lynx.Term.integer n) with
              | some _ => simp
              | none =>
                cases Lynx.Term.mapLookup so_entries (Lynx.Term.integer n) with
                | some _ => simp
                | none =>
                  cases Lynx.Term.mapLookup lo_entries (Lynx.Term.integer n) <;> simp
        """
  end
end
