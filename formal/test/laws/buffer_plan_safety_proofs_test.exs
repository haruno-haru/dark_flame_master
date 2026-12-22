defmodule DarkFlameMasterFormal.BufferPlanSafetyProofsTest do
  use ExUnit.Case, async: true
  use Lynx.Case

  alias DarkFlameMaster.BufferPlan

  laws "BufferPlan static coloring, colored hierarchical regions, and symbolic slot invariants" do
    cutoff(&ArgumentError.exception/1)
    cutoff(&ArithmeticError.exception/1)
    cutoff(&String.Chars.to_string/1)
    cutoff(IO)
    cutoff(Inspect.Algebra)
    cutoff(Range)
    cutoff_impls(Enumerable, except: [List, Map])

    law(align_up_contract(n, align),
      requires: is_integer(n) and n >= 0 and is_integer(align) and align > 0,
      ensures:
        (
          r = BufferPlan.align_up(n, align)
          r >= n and r < n + align and rem(r, align) == 0
        ),
      proof: ~LEAN"""
      cases n with
      | integer x =>
        simp [«align_up_contract:requires/2»] at requires
        have hx : 0 ≤ x := by by_cases h : 0 ≤ x <;> simp [h] at requires <;> omega
        cases align with
        | integer d =>
          simp [hx] at requires
          have hd : 0 < d := by by_cases h : 0 < d <;> simp [h] at requires <;> omega
          have hne0 : d ≠ 0 := by omega
          unfold «align_up_contract:ensures/2» Elixir.DarkFlameMaster.BufferPlan.«align_up/2»
          by_cases hx0 : x = 0
          . subst hx0
            simp [hd, hne0, Erlang.erlang.«rem/2»]
          . by_cases hd1 : d = 1
            . subst hd1
              have hlt1 : x < x + 1 := by omega
              simp [hx0, hx, hlt1, Erlang.erlang.«rem/2», Int.tmod_one]
            . have hrem_lo : 0 ≤ (x + d - 1).tmod d := Int.tmod_nonneg _ (by omega)
              have hrem_hi : (x + d - 1).tmod d < d := Int.tmod_lt_of_pos _ hd
              have hrec := Int.tmod_add_tdiv_mul (x + d - 1) d
              have hmul : (x + d - 1).tdiv d * d = x + d - 1 - (x + d - 1).tmod d := by
                have hc := Int.mul_comm d ((x + d - 1).tdiv d)
                omega
              have hge : x ≤ (x + d - 1).tdiv d * d := by omega
              have hlt : (x + d - 1).tdiv d * d < x + d := by omega
              have hmod : ((x + d - 1).tdiv d * d).tmod d = 0 := Int.mul_tmod_left _ _
              have hxpos : 0 < x := by omega
              have hdgt1 : 1 < d := by omega
              simp [hx0, hd1, hxpos, hdgt1, hne0, Erlang.erlang.«div/2», Erlang.erlang.«rem/2»,
                    hge, hlt, hmod]
        | _ => simp [hx] at requires
      | _ => simp [«align_up_contract:requires/2»] at requires
      """
    )

    law(top_never_conflicts(placed, b, d, sz, align),
      requires:
        BufferPlan.valid_plan?(placed, align) and
          is_integer(b) and is_integer(d) and b <= d and
          is_integer(sz) and sz >= 0,
      ensures:
        (
          top = BufferPlan.top_offset(placed, align)
          top >= 0 and rem(top, align) == 0 and BufferPlan.conflict_free?(b, d, top, sz, placed)
        ),
      proof: ~LEAN"""
      simp only [«top_never_conflicts:requires/5»] at requires
      have h_align_prop : ∀ (x a : Int), 0 ≤ x → 0 < a →
          ∃ r, Elixir.DarkFlameMaster.BufferPlan.«align_up/2» (Lynx.Term.integer x) (Lynx.Term.integer a) =
            Except.ok (Lynx.Term.integer r) ∧ x ≤ r ∧ r.tmod a = 0 := by
        intro x a hx ha
        unfold Elixir.DarkFlameMaster.BufferPlan.«align_up/2»
        by_cases hx0 : x = 0
        . subst hx0
          exact ⟨0, by simp [ha], by omega, by simp⟩
        . by_cases ha1 : a = 1
          . subst ha1
            exact ⟨x, by simp [hx0, hx], by omega, Int.tmod_one x⟩
          . have hne0 : a ≠ 0 := by omega
            have hrem_lo : 0 ≤ (x + a - 1).tmod a := Int.tmod_nonneg _ (by omega)
            have hrem_hi : (x + a - 1).tmod a < a := Int.tmod_lt_of_pos _ ha
            have hrec := Int.tmod_add_tdiv_mul (x + a - 1) a
            have hmul : (x + a - 1).tdiv a * a = x + a - 1 - (x + a - 1).tmod a := by
              have hc := Int.mul_comm a ((x + a - 1).tdiv a)
              omega
            refine ⟨(x + a - 1).tdiv a * a, ?_, by omega, Int.mul_tmod_left _ _⟩
            have hxpos : 0 < x := by omega
            have hagt1 : 1 < a := by omega
            simp [hx0, ha1, hxpos, hagt1, hne0, Erlang.erlang.«div/2»]
      cases hvp : Elixir.DarkFlameMaster.BufferPlan.«valid_plan?/2» placed align with
      | error e => simp [hvp] at requires
      | ok vpr =>
        cases vpr with
        | atom va =>
          by_cases hva : va = "true"
          . subst hva
            simp [hvp] at requires
            cases b with
            | integer bi =>
              simp at requires
              cases d with
              | integer di =>
                simp at requires
                have hbd : bi ≤ di := by by_cases h : bi ≤ di <;> simp [h] at requires <;> omega
                cases sz with
                | integer szi =>
                  simp [hbd] at requires
                  have hszi : 0 ≤ szi := by by_cases h : 0 ≤ szi <;> simp [h] at requires <;> omega
                  have hal_int : ∃ ai, align = Lynx.Term.integer ai ∧ 0 < ai := by
                    unfold Elixir.DarkFlameMaster.BufferPlan.«valid_plan?/2» at hvp
                    cases placed with
                    | nil =>
                      cases align with
                      | integer ai =>
                        have : 0 < ai := by by_cases h : 0 < ai <;> simp [h] at hvp <;> omega
                        exact ⟨ai, rfl, this⟩
                      | _ => simp at hvp
                    | cons hd tl =>
                      cases hd with
                      | tuple arr =>
                        rcases arr with ⟨lst⟩
                        rcases lst with _ | ⟨ek, _ | ⟨eb, _ | ⟨ed, _ | ⟨eoff, _ | ⟨esz, _ | _⟩⟩⟩⟩⟩ <;> try (simp at hvp; done)
                        cases align with
                        | integer ai =>
                          have : 0 < ai := by by_cases h : 0 < ai <;> simp [h] at hvp <;> omega
                          exact ⟨ai, rfl, this⟩
                        | _ => simp at hvp
                      | _ => simp at hvp
                    | _ => simp at hvp
                  obtain ⟨ai, rfl, hai⟩ := hal_int
                  have h_me_cf : ∀ pl,
                      Elixir.DarkFlameMaster.BufferPlan.«valid_plan?/2» pl (Lynx.Term.integer ai) =
                        Except.ok (Lynx.Term.atom "true") →
                      ∃ me,
                        Elixir.DarkFlameMaster.BufferPlan.«max_end/1» pl = Except.ok (Lynx.Term.integer me) ∧
                        0 ≤ me ∧
                        ∀ t, me ≤ t →
                          Elixir.DarkFlameMaster.BufferPlan.«conflict_free?/5»
                            (Lynx.Term.integer bi) (Lynx.Term.integer di)
                            (Lynx.Term.integer t) (Lynx.Term.integer szi) pl =
                            Except.ok (Lynx.Term.atom "true") := by
                    intro pl
                    induction pl with
                    | nil =>
                      intro _
                      refine ⟨0, by simp [Elixir.DarkFlameMaster.BufferPlan.«max_end/1»], by omega, ?_⟩
                      intro t _
                      simp [Elixir.DarkFlameMaster.BufferPlan.«conflict_free?/5»]
                    | cons hd tl _ ih =>
                      intro hpl
                      unfold Elixir.DarkFlameMaster.BufferPlan.«valid_plan?/2» at hpl
                      cases hd with
                      | tuple arr =>
                        rcases arr with ⟨lst⟩
                        rcases lst with _ | ⟨ek, _ | ⟨eb, _ | ⟨ed, _ | ⟨eoff, _ | ⟨esz, _ | _⟩⟩⟩⟩⟩ <;> try (simp at hpl; done)
                        simp [hai] at hpl
                        have hve : Elixir.DarkFlameMaster.BufferPlan.«valid_entry?/2»
                            (Lynx.Term.tuple ⟨[ek, eb, ed, eoff, esz]⟩) (Lynx.Term.integer ai) =
                            Except.ok (Lynx.Term.atom "true") := by
                          cases hv : Elixir.DarkFlameMaster.BufferPlan.«valid_entry?/2»
                              (Lynx.Term.tuple ⟨[ek, eb, ed, eoff, esz]⟩) (Lynx.Term.integer ai) with
                          | error e => simp [hv] at hpl
                          | ok vr =>
                            cases vr with
                            | atom a =>
                              by_cases ha : a = "true"
                              . subst ha; rfl
                              . simp [hv, ha] at hpl
                            | _ => simp [hv] at hpl
                        have htl : Elixir.DarkFlameMaster.BufferPlan.«valid_plan?/2» tl
                            (Lynx.Term.integer ai) = Except.ok (Lynx.Term.atom "true") := by
                          simp [hve] at hpl
                          cases hcf : Elixir.DarkFlameMaster.BufferPlan.«conflict_free?/5»
                              eb ed eoff esz tl with
                          | error e => simp [hcf] at hpl
                          | ok cr =>
                            cases cr with
                            | atom a =>
                              by_cases ha : a = "true"
                              . subst ha; simpa [hcf] using hpl
                              . simp [hcf, ha] at hpl
                            | _ => simp [hcf] at hpl
                        unfold Elixir.DarkFlameMaster.BufferPlan.«valid_entry?/2» at hve
                        simp [hai] at hve
                        cases eb with
                        | integer ob =>
                          cases ed with
                          | integer od =>
                            cases eoff with
                            | integer ooff =>
                              cases esz with
                              | integer osz =>
                                simp at hve
                                have hooff : 0 ≤ ooff := by
                                  by_cases h1 : ob ≤ od <;> by_cases h2 : 0 ≤ ooff <;> simp [h1, h2] at hve <;> omega
                                have hosz : 0 ≤ osz := by
                                  by_cases h1 : ob ≤ od <;> by_cases h2 : 0 ≤ ooff <;> by_cases h3 : 0 ≤ osz <;>
                                    simp [h1, h2, h3] at hve <;> omega
                                obtain ⟨me_tl, hme_tl, hme_nn, hcf_tl⟩ := ih htl
                                let e := ooff + osz
                                let me := if e ≥ me_tl then e else me_tl
                                refine ⟨me, ?_, by omega, ?_⟩
                                . unfold Elixir.DarkFlameMaster.BufferPlan.«max_end/1»
                                  simp [hme_tl]
                                  by_cases hge : me_tl ≤ ooff + osz
                                  . simp [me, e, hge]
                                  . simp [me, e, hge]
                                . intro t ht
                                  have ht_tl : me_tl ≤ t := by dsimp [me, e] at ht; split at ht <;> omega
                                  have hle : ooff + osz ≤ t := by dsimp [me, e] at ht; split at ht <;> omega
                                  have hcf_rest := hcf_tl t ht_tl
                                  have hdisj : Elixir.DarkFlameMaster.BufferPlan.«spans_disjoint?/4»
                                      (Lynx.Term.integer t) (Lynx.Term.integer szi)
                                      (Lynx.Term.integer ooff) (Lynx.Term.integer osz) =
                                      Except.ok (Lynx.Term.atom "true") := by
                                    simp [Elixir.DarkFlameMaster.BufferPlan.«spans_disjoint?/4»]
                                    by_cases h1 : szi = 0
                                    . simp [h1]
                                    . by_cases h2 : osz = 0
                                      . simp [h1, h2]
                                      . simp [h1, h2]; omega
                                  unfold Elixir.DarkFlameMaster.BufferPlan.«conflict_free?/5»
                                  by_cases hov : bi ≤ od ∧ ob ≤ di
                                  . simp [Elixir.DarkFlameMaster.BufferPlan.«overlaps?/4», hov.1, hov.2, hdisj, hcf_rest]
                                  . by_cases h1 : bi ≤ od
                                    . have h2 : ¬ (ob ≤ di) := fun h => hov ⟨h1, h⟩
                                      simp [Elixir.DarkFlameMaster.BufferPlan.«overlaps?/4», h1, h2, hcf_rest]
                                    . simp [Elixir.DarkFlameMaster.BufferPlan.«overlaps?/4», h1, hcf_rest]
                              | _ => simp at hve
                            | _ => simp at hve
                          | _ => simp at hve
                        | _ => simp at hve
                      | _ => simp at hpl
                    | _ =>
                      intro hpl
                      unfold Elixir.DarkFlameMaster.BufferPlan.«valid_plan?/2» at hpl
                      simp at hpl
                  obtain ⟨me, hme, hme_nn, hcf_me⟩ := h_me_cf placed hvp
                  obtain ⟨r, hal, hge, hmod⟩ := h_align_prop me ai hme_nn hai
                  have htop : Elixir.DarkFlameMaster.BufferPlan.«top_offset/2»
                      placed (Lynx.Term.integer ai) =
                      Except.ok (Lynx.Term.integer (if me ≤ 0 then 0 else r)) := by
                    unfold Elixir.DarkFlameMaster.BufferPlan.«top_offset/2»
                    simp [hai, hme]
                    by_cases h0 : me ≤ 0
                    . simp [h0]
                    . simp [h0, hal]
                  have htop_nn : 0 ≤ (if me ≤ 0 then 0 else r) := by split <;> omega
                  have htop_ge : me ≤ (if me ≤ 0 then 0 else r) := by split <;> omega
                  have htop_mod : (if me ≤ 0 then 0 else r).tmod ai = 0 := by
                    split
                    . simp
                    . exact hmod
                  have hcf := hcf_me (if me ≤ 0 then 0 else r) htop_ge
                  have hne0 : ai ≠ 0 := by omega
                  simp [«top_never_conflicts:ensures/5», htop, htop_nn, htop_mod, hne0,
                        Erlang.erlang.«rem/2», hcf]
                | _ => simp [hbd] at requires
              | _ => simp at requires
            | _ => simp at requires
          . simp [hvp, hva] at requires
        | _ => simp [hvp] at requires
      """
    )

    law(place_one_preserves_valid(item, placed, align),
      requires: BufferPlan.valid_item?(item) and BufferPlan.valid_plan?(placed, align),
      ensures: BufferPlan.valid_plan?(BufferPlan.place_one(item, placed, align), align),
      proof: ~LEAN"""
      simp only [«place_one_preserves_valid:requires/3»] at requires
      have h_align_prop : ∀ (x a : Int), 0 ≤ x → 0 < a →
          ∃ r, Elixir.DarkFlameMaster.BufferPlan.«align_up/2» (Lynx.Term.integer x) (Lynx.Term.integer a) =
            Except.ok (Lynx.Term.integer r) ∧ x ≤ r ∧ r.tmod a = 0 := by
        intro x a hx ha
        unfold Elixir.DarkFlameMaster.BufferPlan.«align_up/2»
        by_cases hx0 : x = 0
        . subst hx0
          exact ⟨0, by simp [ha], by omega, by simp⟩
        . by_cases ha1 : a = 1
          . subst ha1
            exact ⟨x, by simp [hx0, hx], by omega, Int.tmod_one x⟩
          . have hne0 : a ≠ 0 := by omega
            have hrem_lo : 0 ≤ (x + a - 1).tmod a := Int.tmod_nonneg _ (by omega)
            have hrem_hi : (x + a - 1).tmod a < a := Int.tmod_lt_of_pos _ ha
            have hrec := Int.tmod_add_tdiv_mul (x + a - 1) a
            have hmul : (x + a - 1).tdiv a * a = x + a - 1 - (x + a - 1).tmod a := by
              have hc := Int.mul_comm a ((x + a - 1).tdiv a)
              omega
            refine ⟨(x + a - 1).tdiv a * a, ?_, by omega, Int.mul_tmod_left _ _⟩
            have hxpos : 0 < x := by omega
            have hagt1 : 1 < a := by omega
            simp [hx0, ha1, hxpos, hagt1, hne0, Erlang.erlang.«div/2»]
      cases hvi : Elixir.DarkFlameMaster.BufferPlan.«valid_item?/1» item with
      | error e => simp [hvi] at requires
      | ok vir =>
        cases vir with
        | atom via =>
          by_cases hvia : via = "true"
          . subst hvia
            simp [hvi] at requires
            have hvp : Elixir.DarkFlameMaster.BufferPlan.«valid_plan?/2» placed align =
                Except.ok (Lynx.Term.atom "true") := requires
            cases item with
            | tuple iarr =>
              rcases iarr with ⟨ilst⟩
              rcases ilst with _ | ⟨ik, _ | ⟨ib, _ | ⟨id_, _ | ⟨isz, _ | ⟨ihint, _ | _⟩⟩⟩⟩⟩ <;> try (unfold Elixir.DarkFlameMaster.BufferPlan.«valid_item?/1» at hvi; simp at hvi; done)
              unfold Elixir.DarkFlameMaster.BufferPlan.«valid_item?/1» at hvi
              cases ib with
              | integer bi =>
                cases id_ with
                | integer di =>
                  cases isz with
                  | integer szi =>
                    cases ihint with
                    | integer hinti =>
                      simp at hvi
                      have hbd : bi ≤ di := by by_cases h : bi ≤ di <;> simp [h] at hvi <;> omega
                      have hszi : 0 ≤ szi := by by_cases h : 0 ≤ szi <;> simp [hbd, h] at hvi <;> omega
                      have hal_int : ∃ ai, align = Lynx.Term.integer ai ∧ 0 < ai := by
                        unfold Elixir.DarkFlameMaster.BufferPlan.«valid_plan?/2» at hvp
                        cases placed with
                        | nil =>
                          cases align with
                          | integer ai =>
                            have : 0 < ai := by by_cases h : 0 < ai <;> simp [h] at hvp <;> omega
                            exact ⟨ai, rfl, this⟩
                          | _ => simp at hvp
                        | cons ph pt =>
                          cases ph with
                          | tuple parr =>
                            rcases parr with ⟨plst⟩
                            rcases plst with _ | ⟨_, _ | ⟨_, _ | ⟨_, _ | ⟨_, _ | ⟨_, _ | _⟩⟩⟩⟩⟩ <;> try (simp at hvp; done)
                            cases align with
                            | integer ai =>
                              have : 0 < ai := by by_cases h : 0 < ai <;> simp [h] at hvp <;> omega
                              exact ⟨ai, rfl, this⟩
                            | _ => simp at hvp
                          | _ => simp at hvp
                        | _ => simp at hvp
                      obtain ⟨ai, rfl, hai⟩ := hal_int
                      have hne0 : ai ≠ 0 := by omega
                      obtain ⟨asz, hasz, hasz_ge, hasz_mod⟩ := h_align_prop szi ai hszi hai
                      have hasz_nn : 0 ≤ asz := by omega
                      have h_me_cf : ∀ pl,
                          Elixir.DarkFlameMaster.BufferPlan.«valid_plan?/2» pl (Lynx.Term.integer ai) =
                            Except.ok (Lynx.Term.atom "true") →
                          ∃ me,
                            Elixir.DarkFlameMaster.BufferPlan.«max_end/1» pl = Except.ok (Lynx.Term.integer me) ∧
                            0 ≤ me ∧
                            (∀ t, me ≤ t →
                              Elixir.DarkFlameMaster.BufferPlan.«conflict_free?/5»
                                (Lynx.Term.integer bi) (Lynx.Term.integer di)
                                (Lynx.Term.integer t) (Lynx.Term.integer asz) pl =
                                Except.ok (Lynx.Term.atom "true")) ∧
                            (∃ bval : Bool,
                              Elixir.DarkFlameMaster.BufferPlan.«conflict_free?/5»
                                (Lynx.Term.integer bi) (Lynx.Term.integer di)
                                (Lynx.Term.integer hinti) (Lynx.Term.integer asz) pl =
                                Except.ok (Lynx.Term.atom (if bval then "true" else "false"))) := by
                        intro pl
                        induction pl with
                        | nil =>
                          intro _
                          refine ⟨0, by simp [Elixir.DarkFlameMaster.BufferPlan.«max_end/1»], by omega, ?_, ?_⟩
                          . intro t _; simp [Elixir.DarkFlameMaster.BufferPlan.«conflict_free?/5»]
                          . exact ⟨true, by simp [Elixir.DarkFlameMaster.BufferPlan.«conflict_free?/5»]⟩
                        | cons hd_p tl_p _ ih =>
                          intro hpl
                          unfold Elixir.DarkFlameMaster.BufferPlan.«valid_plan?/2» at hpl
                          cases hd_p with
                          | tuple arr =>
                            rcases arr with ⟨lst⟩
                            rcases lst with _ | ⟨ek, _ | ⟨eb, _ | ⟨ed, _ | ⟨eoff, _ | ⟨esz, _ | _⟩⟩⟩⟩⟩ <;> try (simp at hpl; done)
                            simp [hai] at hpl
                            have hve : Elixir.DarkFlameMaster.BufferPlan.«valid_entry?/2»
                                (Lynx.Term.tuple ⟨[ek, eb, ed, eoff, esz]⟩) (Lynx.Term.integer ai) =
                                Except.ok (Lynx.Term.atom "true") := by
                              cases hv : Elixir.DarkFlameMaster.BufferPlan.«valid_entry?/2»
                                  (Lynx.Term.tuple ⟨[ek, eb, ed, eoff, esz]⟩) (Lynx.Term.integer ai) with
                              | error e => simp [hv] at hpl
                              | ok vr =>
                                cases vr with
                                | atom a =>
                                  by_cases ha : a = "true"
                                  . subst ha; rfl
                                  . simp [hv, ha] at hpl
                                | _ => simp [hv] at hpl
                            have htl : Elixir.DarkFlameMaster.BufferPlan.«valid_plan?/2» tl_p
                                (Lynx.Term.integer ai) = Except.ok (Lynx.Term.atom "true") := by
                              simp [hve] at hpl
                              cases hcf : Elixir.DarkFlameMaster.BufferPlan.«conflict_free?/5»
                                  eb ed eoff esz tl_p with
                              | error e => simp [hcf] at hpl
                              | ok cr =>
                                cases cr with
                                | atom a =>
                                  by_cases ha : a = "true"
                                  . subst ha; simpa [hcf] using hpl
                                  . simp [hcf, ha] at hpl
                                | _ => simp [hcf] at hpl
                            unfold Elixir.DarkFlameMaster.BufferPlan.«valid_entry?/2» at hve
                            simp [hai] at hve
                            cases eb with
                            | integer ob =>
                              cases ed with
                              | integer od =>
                                cases eoff with
                                | integer ooff =>
                                  cases esz with
                                  | integer osz =>
                                    simp at hve
                                    have hooff : 0 ≤ ooff := by
                                      by_cases h1 : ob ≤ od <;> by_cases h2 : 0 ≤ ooff <;> simp [h1, h2] at hve <;> omega
                                    have hosz : 0 ≤ osz := by
                                      by_cases h1 : ob ≤ od <;> by_cases h2 : 0 ≤ ooff <;> by_cases h3 : 0 ≤ osz <;>
                                        simp [h1, h2, h3] at hve <;> omega
                                    obtain ⟨me_tl, hme_tl, hme_nn, hcf_tl, bv_tl, hbv_tl⟩ := ih htl
                                    let e := ooff + osz
                                    let me := if e ≥ me_tl then e else me_tl
                                    refine ⟨me, ?_, by omega, ?_, ?_⟩
                                    . unfold Elixir.DarkFlameMaster.BufferPlan.«max_end/1»
                                      simp [hme_tl]
                                      by_cases hge : me_tl ≤ ooff + osz
                                      . simp [me, e, hge]
                                      . simp [me, e, hge]
                                    . intro t ht
                                      have ht_tl : me_tl ≤ t := by dsimp [me, e] at ht; split at ht <;> omega
                                      have hle : ooff + osz ≤ t := by dsimp [me, e] at ht; split at ht <;> omega
                                      have hcf_rest := hcf_tl t ht_tl
                                      have hdisj : Elixir.DarkFlameMaster.BufferPlan.«spans_disjoint?/4»
                                          (Lynx.Term.integer t) (Lynx.Term.integer asz)
                                          (Lynx.Term.integer ooff) (Lynx.Term.integer osz) =
                                          Except.ok (Lynx.Term.atom "true") := by
                                        simp [Elixir.DarkFlameMaster.BufferPlan.«spans_disjoint?/4»]
                                        by_cases h1 : asz = 0
                                        . simp [h1]
                                        . by_cases h2 : osz = 0
                                          . simp [h1, h2]
                                          . simp [h1, h2]; omega
                                      unfold Elixir.DarkFlameMaster.BufferPlan.«conflict_free?/5»
                                      by_cases hov : bi ≤ od ∧ ob ≤ di
                                      . simp [Elixir.DarkFlameMaster.BufferPlan.«overlaps?/4», hov.1, hov.2, hdisj, hcf_rest]
                                      . by_cases h1 : bi ≤ od
                                        . have h2 : ¬ (ob ≤ di) := fun h => hov ⟨h1, h⟩
                                          simp [Elixir.DarkFlameMaster.BufferPlan.«overlaps?/4», h1, h2, hcf_rest]
                                        . simp [Elixir.DarkFlameMaster.BufferPlan.«overlaps?/4», h1, hcf_rest]
                                    . by_cases h1 : bi ≤ od ∧ ob ≤ di
                                      . by_cases h2a : asz = 0
                                        . refine ⟨bv_tl, ?_⟩
                                          unfold Elixir.DarkFlameMaster.BufferPlan.«conflict_free?/5»
                                          simp [Elixir.DarkFlameMaster.BufferPlan.«overlaps?/4»,
                                                Elixir.DarkFlameMaster.BufferPlan.«spans_disjoint?/4», h1.1, h1.2, h2a]
                                          simpa [h2a] using hbv_tl
                                        . by_cases h2b : osz = 0
                                          . refine ⟨bv_tl, ?_⟩
                                            unfold Elixir.DarkFlameMaster.BufferPlan.«conflict_free?/5»
                                            simp [Elixir.DarkFlameMaster.BufferPlan.«overlaps?/4»,
                                                  Elixir.DarkFlameMaster.BufferPlan.«spans_disjoint?/4», h1.1, h1.2, h2a, h2b, hbv_tl]
                                          . by_cases h2c : hinti + asz ≤ ooff
                                            . refine ⟨bv_tl, ?_⟩
                                              unfold Elixir.DarkFlameMaster.BufferPlan.«conflict_free?/5»
                                              simp [Elixir.DarkFlameMaster.BufferPlan.«overlaps?/4»,
                                                    Elixir.DarkFlameMaster.BufferPlan.«spans_disjoint?/4», h1.1, h1.2, h2a, h2b, h2c, hbv_tl]
                                            . by_cases h2d : ooff + osz ≤ hinti
                                              . refine ⟨bv_tl, ?_⟩
                                                unfold Elixir.DarkFlameMaster.BufferPlan.«conflict_free?/5»
                                                simp [Elixir.DarkFlameMaster.BufferPlan.«overlaps?/4»,
                                                      Elixir.DarkFlameMaster.BufferPlan.«spans_disjoint?/4», h1.1, h1.2, h2a, h2b, h2c, h2d, hbv_tl]
                                              . refine ⟨false, ?_⟩
                                                unfold Elixir.DarkFlameMaster.BufferPlan.«conflict_free?/5»
                                                simp [Elixir.DarkFlameMaster.BufferPlan.«overlaps?/4»,
                                                      Elixir.DarkFlameMaster.BufferPlan.«spans_disjoint?/4», h1.1, h1.2, h2a, h2b, h2c, h2d]
                                      . refine ⟨bv_tl, ?_⟩
                                        unfold Elixir.DarkFlameMaster.BufferPlan.«conflict_free?/5»
                                        by_cases h1a : bi ≤ od
                                        . have h1b : ¬ (ob ≤ di) := fun h => h1 ⟨h1a, h⟩
                                          simp [Elixir.DarkFlameMaster.BufferPlan.«overlaps?/4», h1a, h1b, hbv_tl]
                                        . simp [Elixir.DarkFlameMaster.BufferPlan.«overlaps?/4», h1a, hbv_tl]
                                  | _ => simp at hve
                                | _ => simp at hve
                              | _ => simp at hve
                            | _ => simp at hve
                          | _ => simp at hpl
                        | _ =>
                          intro hpl
                          unfold Elixir.DarkFlameMaster.BufferPlan.«valid_plan?/2» at hpl
                          simp at hpl
                      obtain ⟨me, hme, hme_nn, hcf_me, hint_ok, hcf_hint⟩ := h_me_cf placed hvp
                      obtain ⟨rtop, hal_top, hge_top, hmod_top⟩ := h_align_prop me ai hme_nn hai
                      let top := if me ≤ 0 then 0 else rtop
                      have htop_eq : Elixir.DarkFlameMaster.BufferPlan.«top_offset/2»
                          placed (Lynx.Term.integer ai) = Except.ok (Lynx.Term.integer top) := by
                        unfold Elixir.DarkFlameMaster.BufferPlan.«top_offset/2»
                        simp [hai, hme]
                        by_cases h0 : me ≤ 0
                        . simp [top, h0]
                        . simp [top, h0, hal_top]
                      have htop_nn : 0 ≤ top := by dsimp [top]; split <;> omega
                      have htop_ge : me ≤ top := by dsimp [top]; split <;> omega
                      have htop_mod : top.tmod ai = 0 := by dsimp [top]; split; simp; exact hmod_top
                      have hcf_top := hcf_me top htop_ge
                      unfold «place_one_preserves_valid:ensures/3»
                      unfold Elixir.DarkFlameMaster.BufferPlan.«place_one/3»
                      simp [hszi, hai, hasz]
                      by_cases h1 : 0 ≤ hinti
                      . by_cases h2 : hinti.tmod ai = 0
                        . cases hint_ok with
                          | true =>
                            simp [h1, h2, hne0, Erlang.erlang.«rem/2», hcf_hint]
                            unfold Elixir.DarkFlameMaster.BufferPlan.«valid_plan?/2»
                            simp [hai, hcf_hint, hvp, Elixir.DarkFlameMaster.BufferPlan.«valid_entry?/2»,
                                  hbd, h1, hasz_nn, h2, hasz_mod, hne0, Erlang.erlang.«rem/2»]
                          | false =>
                            simp [h1, h2, hne0, Erlang.erlang.«rem/2», hcf_hint, htop_eq]
                            unfold Elixir.DarkFlameMaster.BufferPlan.«valid_plan?/2»
                            simp [hai, hcf_top, hvp, Elixir.DarkFlameMaster.BufferPlan.«valid_entry?/2»,
                                  hbd, htop_nn, hasz_nn, htop_mod, hasz_mod, hne0, Erlang.erlang.«rem/2»]
                        . simp [h1, h2, hne0, Erlang.erlang.«rem/2», htop_eq]
                          unfold Elixir.DarkFlameMaster.BufferPlan.«valid_plan?/2»
                          simp [hai, hcf_top, hvp, Elixir.DarkFlameMaster.BufferPlan.«valid_entry?/2»,
                                hbd, htop_nn, hasz_nn, htop_mod, hasz_mod, hne0, Erlang.erlang.«rem/2»]
                      . simp [h1, htop_eq]
                        unfold Elixir.DarkFlameMaster.BufferPlan.«valid_plan?/2»
                        simp [hai, hcf_top, hvp, Elixir.DarkFlameMaster.BufferPlan.«valid_entry?/2»,
                              hbd, htop_nn, hasz_nn, htop_mod, hasz_mod, hne0, Erlang.erlang.«rem/2»]
                    | _ => simp at hvi
                  | _ => simp at hvi
                | _ => simp at hvi
              | _ => simp at hvi
            | _ =>
              unfold Elixir.DarkFlameMaster.BufferPlan.«valid_item?/1» at hvi
              simp at hvi
          . simp [hvi, hvia] at requires
        | _ => simp [hvi] at requires
      """
    )

    law(valid_plan_pairwise_disjoint(k1, b1, d1, off1, sz1, k2, b2, d2, off2, sz2, placed, align),
      requires:
        BufferPlan.valid_plan?(placed, align) and
          BufferPlan.pair_in_plan?({k1, b1, d1, off1, sz1}, {k2, b2, d2, off2, sz2}, placed) and
          BufferPlan.overlaps?(b1, d1, b2, d2) and
          is_integer(sz1) and sz1 > 0 and is_integer(sz2) and sz2 > 0,
      ensures: off1 + sz1 <= off2 or off2 + sz2 <= off1,
      proof: ~LEAN"""
      simp only [«valid_plan_pairwise_disjoint:requires/12»] at requires
      cases hvp : Elixir.DarkFlameMaster.BufferPlan.«valid_plan?/2» placed align with
      | error e => simp [hvp] at requires
      | ok vpr =>
        cases vpr with
        | atom va =>
          by_cases hva : va = "true"
          . subst hva
            simp [hvp] at requires
            cases hpp : Elixir.DarkFlameMaster.BufferPlan.«pair_in_plan?/3»
                (Lynx.Term.tuple #[k1, b1, d1, off1, sz1])
                (Lynx.Term.tuple #[k2, b2, d2, off2, sz2]) placed with
            | error e => simp [hpp] at requires
            | ok ppr =>
              cases ppr with
              | atom pa =>
                by_cases hpa : pa = "true"
                . subst hpa
                  simp [hpp] at requires
                  cases hov : Elixir.DarkFlameMaster.BufferPlan.«overlaps?/4» b1 d1 b2 d2 with
                  | error e => simp [hov] at requires
                  | ok ovr =>
                    cases ovr with
                    | atom ova =>
                      by_cases hova : ova = "true"
                      . subst hova
                        simp [hov] at requires
                        cases sz1 with
                        | integer s1 =>
                          simp at requires
                          have hs1 : 0 < s1 := by by_cases h : 0 < s1 <;> simp [h] at requires <;> omega
                          cases sz2 with
                          | integer s2 =>
                            simp [hs1] at requires
                            have hs2 : 0 < s2 := by by_cases h : 0 < s2 <;> simp [h] at requires <;> omega
                            cases b1 with
                            | integer b1i =>
                              cases d1 with
                              | integer d1i =>
                                cases b2 with
                                | integer b2i =>
                                  cases d2 with
                                  | integer d2i =>
                                    simp [Elixir.DarkFlameMaster.BufferPlan.«overlaps?/4»] at hov
                                    have hov_le : b1i ≤ d2i ∧ b2i ≤ d1i := by
                                      by_cases h1 : b1i ≤ d2i <;> by_cases h2 : b2i ≤ d1i <;> simp [h1, h2] at hov
                                      exact ⟨h1, h2⟩
                                    have hal_int : ∃ ai, align = Lynx.Term.integer ai ∧ 0 < ai := by
                                      unfold Elixir.DarkFlameMaster.BufferPlan.«valid_plan?/2» at hvp
                                      cases placed with
                                      | nil =>
                                        unfold Elixir.DarkFlameMaster.BufferPlan.«pair_in_plan?/3» at hpp
                                        simp at hpp
                                      | cons ph pt =>
                                        cases ph with
                                        | tuple parr =>
                                          rcases parr with ⟨plst⟩
                                          rcases plst with _ | ⟨_, _ | ⟨_, _ | ⟨_, _ | ⟨_, _ | ⟨_, _ | _⟩⟩⟩⟩⟩ <;> try (simp at hvp; done)
                                          cases align with
                                          | integer ai =>
                                            have : 0 < ai := by by_cases h : 0 < ai <;> simp [h] at hvp <;> omega
                                            exact ⟨ai, rfl, this⟩
                                          | _ => simp at hvp
                                        | _ => simp at hvp
                                      | _ => simp at hvp
                                    obtain ⟨ai, rfl, hai⟩ := hal_int
                                    have h_cf_mem : ∀ tl (o1i : Int),
                                        Elixir.DarkFlameMaster.BufferPlan.«conflict_free?/5»
                                          (Lynx.Term.integer b1i) (Lynx.Term.integer d1i)
                                          (Lynx.Term.integer o1i) (Lynx.Term.integer s1) tl =
                                          Except.ok (Lynx.Term.atom "true") →
                                        Elixir.DarkFlameMaster.BufferPlan.«member_entry?/2»
                                          (Lynx.Term.tuple #[k2, Lynx.Term.integer b2i, Lynx.Term.integer d2i, off2, Lynx.Term.integer s2])
                                          tl = Except.ok (Lynx.Term.atom "true") →
                                        ∃ o2i, off2 = Lynx.Term.integer o2i ∧ (o1i + s1 ≤ o2i ∨ o2i + s2 ≤ o1i) := by
                                      intro tl o1i
                                      induction tl with
                                      | nil =>
                                        intro _ hm
                                        unfold Elixir.DarkFlameMaster.BufferPlan.«member_entry?/2» at hm
                                        simp at hm
                                      | cons hd_t tl_t _ ih =>
                                        intro hcf hm
                                        unfold Elixir.DarkFlameMaster.BufferPlan.«conflict_free?/5» at hcf
                                        cases hd_t with
                                        | tuple arr =>
                                          rcases arr with ⟨lst⟩
                                          rcases lst with _ | ⟨ek, _ | ⟨eb, _ | ⟨ed, _ | ⟨eoff, _ | ⟨esz, _ | _⟩⟩⟩⟩⟩ <;> try (simp at hcf; done)
                                          cases eb with
                                          | integer ob =>
                                            cases ed with
                                            | integer od =>
                                              cases eoff with
                                              | integer ooff =>
                                                cases esz with
                                                | integer osz =>
                                                  unfold Elixir.DarkFlameMaster.BufferPlan.«member_entry?/2» at hm
                                                  unfold Elixir.DarkFlameMaster.BufferPlan.«same_span?/2» at hm
                                                  cases hss : (if (b2i == ob && d2i == od && (match off2 with | Lynx.Term.integer o2 => o2 == ooff | _ => false) && s2 == osz) then true else false) with
                                                  | true =>
                                                    cases off2 with
                                                    | integer o2i =>
                                                      simp at hss
                                                      rcases hss with ⟨⟨⟨rfl, rfl⟩, rfl⟩, rfl⟩
                                                      refine ⟨o2i, rfl, ?_⟩
                                                      simp [Elixir.DarkFlameMaster.BufferPlan.«overlaps?/4»,
                                                            Elixir.DarkFlameMaster.BufferPlan.«spans_disjoint?/4»,
                                                            hov_le.1, hov_le.2] at hcf
                                                      have hs1ne : s1 ≠ 0 := by omega
                                                      have hs2ne : s2 ≠ 0 := by omega
                                                      by_cases hle1 : o1i + s1 ≤ o2i
                                                      . exact Or.inl hle1
                                                      . by_cases hle2 : o2i + s2 ≤ o1i
                                                        . exact Or.inr hle2
                                                        . simp [hs1ne, hs2ne, hle1, hle2] at hcf
                                                    | _ => simp at hss
                                                  | false =>
                                                    have hmtl : Elixir.DarkFlameMaster.BufferPlan.«member_entry?/2»
                                                        (Lynx.Term.tuple #[k2, Lynx.Term.integer b2i, Lynx.Term.integer d2i, off2, Lynx.Term.integer s2])
                                                        tl_t = Except.ok (Lynx.Term.atom "true") := by
                                                      cases off2 with
                                                      | integer o2i =>
                                                        simp at hss
                                                        by_cases hb2e : b2i = ob
                                                        . by_cases hd2e : d2i = od
                                                          . by_cases ho2e : o2i = ooff
                                                            . have hs2ne : s2 ≠ osz := hss hb2e hd2e ho2e
                                                              simpa [hb2e, hd2e, ho2e, hs2ne] using hm
                                                            . simpa [hb2e, hd2e, ho2e] using hm
                                                          . simpa [hb2e, hd2e] using hm
                                                        . simpa [hb2e] using hm
                                                      | _ => simpa using hm
                                                    have hcf_tl : Elixir.DarkFlameMaster.BufferPlan.«conflict_free?/5»
                                                        (Lynx.Term.integer b1i) (Lynx.Term.integer d1i)
                                                        (Lynx.Term.integer o1i) (Lynx.Term.integer s1) tl_t =
                                                        Except.ok (Lynx.Term.atom "true") := by
                                                      simp [Elixir.DarkFlameMaster.BufferPlan.«overlaps?/4»,
                                                            Elixir.DarkFlameMaster.BufferPlan.«spans_disjoint?/4»] at hcf
                                                      by_cases h1 : b1i ≤ od
                                                      . by_cases h2 : ob ≤ d1i
                                                        . by_cases h3 : s1 = 0
                                                          . simpa [h1, h2, h3] using hcf
                                                          . by_cases h4 : osz = 0
                                                            . simpa [h1, h2, h3, h4] using hcf
                                                            . by_cases h5 : o1i + s1 ≤ ooff
                                                              . simpa [h1, h2, h3, h4, h5] using hcf
                                                              . by_cases h6 : ooff + osz ≤ o1i
                                                                . simpa [h1, h2, h3, h4, h5, h6] using hcf
                                                                . simp [h1, h2, h3, h4, h5, h6] at hcf
                                                        . simpa [h1, h2] using hcf
                                                      . simpa [h1] using hcf
                                                    exact ih hcf_tl hmtl
                                                | _ => simp at hcf
                                              | _ => simp at hcf
                                            | _ => simp at hcf
                                          | _ => simp at hcf
                                        | _ => simp at hcf
                                      | _ =>
                                        intro hcf _
                                        unfold Elixir.DarkFlameMaster.BufferPlan.«conflict_free?/5» at hcf
                                        simp at hcf
                                    have h_pair : ∀ pl,
                                        Elixir.DarkFlameMaster.BufferPlan.«valid_plan?/2» pl (Lynx.Term.integer ai) =
                                          Except.ok (Lynx.Term.atom "true") →
                                        Elixir.DarkFlameMaster.BufferPlan.«pair_in_plan?/3»
                                          (Lynx.Term.tuple #[k1, Lynx.Term.integer b1i, Lynx.Term.integer d1i, off1, Lynx.Term.integer s1])
                                          (Lynx.Term.tuple #[k2, Lynx.Term.integer b2i, Lynx.Term.integer d2i, off2, Lynx.Term.integer s2])
                                          pl = Except.ok (Lynx.Term.atom "true") →
                                        ∃ o1i o2i, off1 = Lynx.Term.integer o1i ∧ off2 = Lynx.Term.integer o2i ∧
                                          (o1i + s1 ≤ o2i ∨ o2i + s2 ≤ o1i) := by
                                      intro pl
                                      induction pl with
                                      | nil =>
                                        intro _ hp
                                        unfold Elixir.DarkFlameMaster.BufferPlan.«pair_in_plan?/3» at hp
                                        simp at hp
                                      | cons hd_p tl_p _ ih =>
                                        intro hpl hp
                                        unfold Elixir.DarkFlameMaster.BufferPlan.«valid_plan?/2» at hpl
                                        cases hd_p with
                                        | tuple arr =>
                                          rcases arr with ⟨lst⟩
                                          rcases lst with _ | ⟨ek, _ | ⟨eb, _ | ⟨ed, _ | ⟨eoff, _ | ⟨esz, _ | _⟩⟩⟩⟩⟩ <;> try (simp at hpl; done)
                                          simp [hai] at hpl
                                          have hve : Elixir.DarkFlameMaster.BufferPlan.«valid_entry?/2»
                                              (Lynx.Term.tuple ⟨[ek, eb, ed, eoff, esz]⟩) (Lynx.Term.integer ai) =
                                              Except.ok (Lynx.Term.atom "true") := by
                                            cases hv : Elixir.DarkFlameMaster.BufferPlan.«valid_entry?/2»
                                                (Lynx.Term.tuple ⟨[ek, eb, ed, eoff, esz]⟩) (Lynx.Term.integer ai) with
                                            | error e => simp [hv] at hpl
                                            | ok vr =>
                                              cases vr with
                                              | atom a =>
                                                by_cases ha : a = "true"
                                                . subst ha; rfl
                                                . simp [hv, ha] at hpl
                                              | _ => simp [hv] at hpl
                                          have hcf : Elixir.DarkFlameMaster.BufferPlan.«conflict_free?/5»
                                              eb ed eoff esz tl_p =
                                              Except.ok (Lynx.Term.atom "true") := by
                                            simp [hve] at hpl
                                            cases hc : Elixir.DarkFlameMaster.BufferPlan.«conflict_free?/5»
                                                eb ed eoff esz tl_p with
                                            | error e => simp [hc] at hpl
                                            | ok cr =>
                                              cases cr with
                                              | atom a =>
                                                by_cases ha : a = "true"
                                                . subst ha; rfl
                                                . simp [hc, ha] at hpl
                                              | _ => simp [hc] at hpl
                                          have htl : Elixir.DarkFlameMaster.BufferPlan.«valid_plan?/2» tl_p
                                              (Lynx.Term.integer ai) = Except.ok (Lynx.Term.atom "true") := by
                                            simpa [hve, hcf] using hpl
                                          unfold Elixir.DarkFlameMaster.BufferPlan.«valid_entry?/2» at hve
                                          simp [hai] at hve
                                          cases eb with
                                          | integer ob =>
                                            cases ed with
                                            | integer od =>
                                              cases eoff with
                                              | integer ooff =>
                                                cases esz with
                                                | integer osz =>
                                                  unfold Elixir.DarkFlameMaster.BufferPlan.«pair_in_plan?/3» at hp
                                                  unfold Elixir.DarkFlameMaster.BufferPlan.«same_span?/2» at hp
                                                  cases hss1 : (if (ob == b1i && od == d1i && (match off1 with | Lynx.Term.integer o1 => ooff == o1 | _ => false) && osz == s1) then true else false) with
                                                  | true =>
                                                    cases off1 with
                                                    | integer o1i =>
                                                      simp at hss1
                                                      rcases hss1 with ⟨⟨⟨rfl, rfl⟩, rfl⟩, rfl⟩
                                                      simp at hp
                                                      cases hm : Elixir.DarkFlameMaster.BufferPlan.«member_entry?/2»
                                                          (Lynx.Term.tuple #[k2, Lynx.Term.integer b2i, Lynx.Term.integer d2i, off2, Lynx.Term.integer s2])
                                                          tl_p with
                                                      | error e => simp [hm] at hp
                                                      | ok mr =>
                                                        cases mr with
                                                        | atom a =>
                                                          by_cases ha : a = "true"
                                                          . subst ha
                                                            obtain ⟨o2i, ho2, hdisj⟩ := h_cf_mem tl_p ooff hcf hm
                                                            exact ⟨ooff, o2i, rfl, ho2, hdisj⟩
                                                          . have hptl : Elixir.DarkFlameMaster.BufferPlan.«pair_in_plan?/3»
                                                                (Lynx.Term.tuple #[k1, Lynx.Term.integer ob, Lynx.Term.integer od, Lynx.Term.integer ooff, Lynx.Term.integer osz])
                                                                (Lynx.Term.tuple #[k2, Lynx.Term.integer b2i, Lynx.Term.integer d2i, off2, Lynx.Term.integer s2])
                                                                tl_p = Except.ok (Lynx.Term.atom "true") := by
                                                              have hsplit := by simpa [hm, ha] using hp
                                                              exact hsplit.2
                                                            exact ih htl hptl
                                                        | _ => simp [hm] at hp
                                                    | _ => simp at hss1
                                                  | false =>
                                                    have hptl : Elixir.DarkFlameMaster.BufferPlan.«pair_in_plan?/3»
                                                        (Lynx.Term.tuple #[k1, Lynx.Term.integer b1i, Lynx.Term.integer d1i, off1, Lynx.Term.integer s1])
                                                        (Lynx.Term.tuple #[k2, Lynx.Term.integer b2i, Lynx.Term.integer d2i, off2, Lynx.Term.integer s2])
                                                        tl_p = Except.ok (Lynx.Term.atom "true") := by
                                                      cases off1 with
                                                      | integer o1i =>
                                                        simp at hss1
                                                        by_cases h1e : ob = b1i
                                                        . by_cases h2e : od = d1i
                                                          . by_cases h3e : ooff = o1i
                                                            . have h4ne : osz ≠ s1 := hss1 h1e h2e h3e
                                                              simpa [h1e, h2e, h3e, h4ne] using hp
                                                            . simpa [h1e, h2e, h3e] using hp
                                                          . simpa [h1e, h2e] using hp
                                                        . simpa [h1e] using hp
                                                      | _ => simpa using hp
                                                    exact ih htl hptl
                                                | _ => simp at hve
                                              | _ => simp at hve
                                            | _ => simp at hve
                                          | _ => simp at hve
                                        | _ => simp at hpl
                                      | _ =>
                                        intro hpl _
                                        unfold Elixir.DarkFlameMaster.BufferPlan.«valid_plan?/2» at hpl
                                        simp at hpl
                                    obtain ⟨o1i, o2i, rfl, rfl, hdisj⟩ := h_pair placed hvp hpp
                                    simp [«valid_plan_pairwise_disjoint:ensures/12»]
                                    omega
                                  | _ => simp [Elixir.DarkFlameMaster.BufferPlan.«overlaps?/4»] at hov
                                | _ => simp [Elixir.DarkFlameMaster.BufferPlan.«overlaps?/4»] at hov
                              | _ => simp [Elixir.DarkFlameMaster.BufferPlan.«overlaps?/4»] at hov
                            | _ => simp [Elixir.DarkFlameMaster.BufferPlan.«overlaps?/4»] at hov
                          | _ => simp [hs1] at requires
                        | _ => simp at requires
                      . simp [hov, hova] at requires
                    | _ => simp [hov] at requires
                . simp [hpp, hpa] at requires
              | _ => simp [hpp] at requires
          . simp [hvp, hva] at requires
        | _ => simp [hvp] at requires
      """
    )

    law(valid_plan_aligned_and_bounded(k, b, d, off, sz, placed, align),
      requires:
        BufferPlan.valid_plan?(placed, align) and
          BufferPlan.member_entry?({k, b, d, off, sz}, placed),
      ensures:
        (
          total = BufferPlan.top_offset(placed, align)

          b <= d and off >= 0 and sz >= 0 and rem(off, align) == 0 and rem(sz, align) == 0 and
            off + sz <= total
        ),
      proof: ~LEAN"""
      simp only [«valid_plan_aligned_and_bounded:requires/7»] at requires
      have h_align_prop : ∀ (x a : Int), 0 ≤ x → 0 < a →
          ∃ r, Elixir.DarkFlameMaster.BufferPlan.«align_up/2» (Lynx.Term.integer x) (Lynx.Term.integer a) =
            Except.ok (Lynx.Term.integer r) ∧ x ≤ r ∧ r.tmod a = 0 := by
        intro x a hx ha
        unfold Elixir.DarkFlameMaster.BufferPlan.«align_up/2»
        by_cases hx0 : x = 0
        . subst hx0
          exact ⟨0, by simp [ha], by omega, by simp⟩
        . by_cases ha1 : a = 1
          . subst ha1
            exact ⟨x, by simp [hx0, hx], by omega, Int.tmod_one x⟩
          . have hne0 : a ≠ 0 := by omega
            have hrem_lo : 0 ≤ (x + a - 1).tmod a := Int.tmod_nonneg _ (by omega)
            have hrem_hi : (x + a - 1).tmod a < a := Int.tmod_lt_of_pos _ ha
            have hrec := Int.tmod_add_tdiv_mul (x + a - 1) a
            have hmul : (x + a - 1).tdiv a * a = x + a - 1 - (x + a - 1).tmod a := by
              have hc := Int.mul_comm a ((x + a - 1).tdiv a)
              omega
            refine ⟨(x + a - 1).tdiv a * a, ?_, by omega, Int.mul_tmod_left _ _⟩
            have hxpos : 0 < x := by omega
            have hagt1 : 1 < a := by omega
            simp [hx0, ha1, hxpos, hagt1, hne0, Erlang.erlang.«div/2»]
      cases hvp : Elixir.DarkFlameMaster.BufferPlan.«valid_plan?/2» placed align with
      | error e => simp [hvp] at requires
      | ok vpr =>
        cases vpr with
        | atom va =>
          by_cases hva : va = "true"
          . subst hva
            simp [hvp] at requires
            have hmem : Elixir.DarkFlameMaster.BufferPlan.«member_entry?/2»
                (Lynx.Term.tuple #[k, b, d, off, sz]) placed =
                Except.ok (Lynx.Term.atom "true") := requires
            have hal_int : ∃ ai, align = Lynx.Term.integer ai ∧ 0 < ai := by
              unfold Elixir.DarkFlameMaster.BufferPlan.«valid_plan?/2» at hvp
              cases placed with
              | nil =>
                unfold Elixir.DarkFlameMaster.BufferPlan.«member_entry?/2» at hmem
                simp at hmem
              | cons ph pt =>
                cases ph with
                | tuple parr =>
                  rcases parr with ⟨plst⟩
                  rcases plst with _ | ⟨_, _ | ⟨_, _ | ⟨_, _ | ⟨_, _ | ⟨_, _ | _⟩⟩⟩⟩⟩ <;> try (simp at hvp; done)
                  cases align with
                  | integer ai =>
                    have : 0 < ai := by by_cases h : 0 < ai <;> simp [h] at hvp <;> omega
                    exact ⟨ai, rfl, this⟩
                  | _ => simp at hvp
                | _ => simp at hvp
              | _ => simp at hvp
            obtain ⟨ai, rfl, hai⟩ := hal_int
            have hne0 : ai ≠ 0 := by omega
            have h_ind : ∀ pl,
                Elixir.DarkFlameMaster.BufferPlan.«valid_plan?/2» pl (Lynx.Term.integer ai) =
                  Except.ok (Lynx.Term.atom "true") →
                ∃ me,
                  Elixir.DarkFlameMaster.BufferPlan.«max_end/1» pl = Except.ok (Lynx.Term.integer me) ∧
                  0 ≤ me ∧
                  (Elixir.DarkFlameMaster.BufferPlan.«member_entry?/2»
                    (Lynx.Term.tuple #[k, b, d, off, sz]) pl = Except.ok (Lynx.Term.atom "true") →
                    ∃ bi di oi si,
                      b = Lynx.Term.integer bi ∧ d = Lynx.Term.integer di ∧
                      off = Lynx.Term.integer oi ∧ sz = Lynx.Term.integer si ∧
                      bi ≤ di ∧ 0 ≤ oi ∧ 0 ≤ si ∧ oi.tmod ai = 0 ∧ si.tmod ai = 0 ∧
                      oi + si ≤ me) := by
              intro pl
              induction pl with
              | nil =>
                intro _
                refine ⟨0, by simp [Elixir.DarkFlameMaster.BufferPlan.«max_end/1»], by omega, ?_⟩
                intro hm
                unfold Elixir.DarkFlameMaster.BufferPlan.«member_entry?/2» at hm
                simp at hm
              | cons ph pt _ ih =>
                intro hpl
                unfold Elixir.DarkFlameMaster.BufferPlan.«valid_plan?/2» at hpl
                cases ph with
                | tuple arr =>
                  rcases arr with ⟨lst⟩
                  rcases lst with _ | ⟨ek, _ | ⟨eb, _ | ⟨ed, _ | ⟨eoff, _ | ⟨esz, _ | _⟩⟩⟩⟩⟩ <;> try (simp at hpl; done)
                  simp [hai] at hpl
                  have hve : Elixir.DarkFlameMaster.BufferPlan.«valid_entry?/2»
                      (Lynx.Term.tuple ⟨[ek, eb, ed, eoff, esz]⟩) (Lynx.Term.integer ai) =
                      Except.ok (Lynx.Term.atom "true") := by
                    cases hv : Elixir.DarkFlameMaster.BufferPlan.«valid_entry?/2»
                        (Lynx.Term.tuple ⟨[ek, eb, ed, eoff, esz]⟩) (Lynx.Term.integer ai) with
                    | error e => simp [hv] at hpl
                    | ok vr =>
                      cases vr with
                      | atom a =>
                        by_cases ha : a = "true"
                        . subst ha; rfl
                        . simp [hv, ha] at hpl
                      | _ => simp [hv] at hpl
                  have htl : Elixir.DarkFlameMaster.BufferPlan.«valid_plan?/2» pt
                      (Lynx.Term.integer ai) = Except.ok (Lynx.Term.atom "true") := by
                    simp [hve] at hpl
                    cases hcf : Elixir.DarkFlameMaster.BufferPlan.«conflict_free?/5»
                        eb ed eoff esz pt with
                    | error e => simp [hcf] at hpl
                    | ok cr =>
                      cases cr with
                      | atom a =>
                        by_cases ha : a = "true"
                        . subst ha; simpa [hcf] using hpl
                        . simp [hcf, ha] at hpl
                      | _ => simp [hcf] at hpl
                  unfold Elixir.DarkFlameMaster.BufferPlan.«valid_entry?/2» at hve
                  simp [hai] at hve
                  cases eb with
                  | integer ob =>
                    cases ed with
                    | integer od =>
                      cases eoff with
                      | integer ooff =>
                        cases esz with
                        | integer osz =>
                          simp at hve
                          have hobd : ob ≤ od := by by_cases h : ob ≤ od <;> simp [h] at hve <;> omega
                          have hooff : 0 ≤ ooff := by by_cases h : 0 ≤ ooff <;> simp [hobd, h] at hve <;> omega
                          have hosz : 0 ≤ osz := by by_cases h : 0 ≤ osz <;> simp [hobd, hooff, h] at hve <;> omega
                          have homod : ooff.tmod ai = 0 := by
                            by_cases h : ooff.tmod ai = 0 <;> simp [hobd, hooff, hosz, hne0, Erlang.erlang.«rem/2», h] at hve <;> omega
                          have hsmod : osz.tmod ai = 0 := by
                            by_cases h : osz.tmod ai = 0 <;> simp [hobd, hooff, hosz, homod, hne0, Erlang.erlang.«rem/2», h] at hve <;> omega
                          obtain ⟨me_tl, hme_tl, hme_nn, hmem_tl⟩ := ih htl
                          let e := ooff + osz
                          let me := if e ≥ me_tl then e else me_tl
                          refine ⟨me, ?_, by omega, ?_⟩
                          . unfold Elixir.DarkFlameMaster.BufferPlan.«max_end/1»
                            simp [hme_tl]
                            by_cases hge : me_tl ≤ ooff + osz
                            . simp [me, e, hge]
                            . simp [me, e, hge]
                          . intro hm
                            unfold Elixir.DarkFlameMaster.BufferPlan.«member_entry?/2» at hm
                            cases hss : Elixir.DarkFlameMaster.BufferPlan.«same_span?/2»
                                (Lynx.Term.tuple #[k, b, d, off, sz])
                                (Lynx.Term.tuple ⟨[ek, Lynx.Term.integer ob, Lynx.Term.integer od, Lynx.Term.integer ooff, Lynx.Term.integer osz]⟩) with
                            | error e => simp [hss] at hm
                            | ok sr =>
                              cases sr with
                              | atom sa =>
                                by_cases hsa : sa = "true"
                                . subst hsa
                                  unfold Elixir.DarkFlameMaster.BufferPlan.«same_span?/2» at hss
                                  cases b with
                                  | integer bi =>
                                    cases d with
                                    | integer di =>
                                      cases off with
                                      | integer oi =>
                                        cases sz with
                                        | integer si =>
                                          simp at hss
                                          rcases hss with ⟨rfl, rfl, rfl, rfl⟩
                                          exact ⟨bi, di, oi, si, rfl, rfl, rfl, rfl, hobd, hooff, hosz, homod, hsmod, by omega⟩
                                        | _ => simp at hss
                                      | _ => simp at hss
                                    | _ => simp at hss
                                  | _ => simp at hss
                                . have hmtl : Elixir.DarkFlameMaster.BufferPlan.«member_entry?/2»
                                      (Lynx.Term.tuple #[k, b, d, off, sz]) pt = Except.ok (Lynx.Term.atom "true") := by
                                    have hsplit := by simpa [hss, hsa] using hm
                                    exact hsplit.2
                                  obtain ⟨bi2, di2, oi2, si2, hb_eq, hd_eq, ho_eq, hs_eq, h1, h2, h3, h4, h5, h6⟩ := hmem_tl hmtl
                                  exact ⟨bi2, di2, oi2, si2, hb_eq, hd_eq, ho_eq, hs_eq, h1, h2, h3, h4, h5, by omega⟩
                              | _ => simp [hss] at hm
                        | _ => simp at hve
                      | _ => simp at hve
                    | _ => simp at hve
                  | _ => simp at hve
                | _ => simp at hpl
              | _ =>
                intro hpl
                unfold Elixir.DarkFlameMaster.BufferPlan.«valid_plan?/2» at hpl
                simp at hpl
            obtain ⟨me, hme, hme_nn, hmem_imp⟩ := h_ind placed hvp
            obtain ⟨bi, di, oi, si, rfl, rfl, rfl, rfl, hbd, ho_nn, hs_nn, homod, hsmod, hle_me⟩ := hmem_imp hmem
            obtain ⟨rtop, hal_top, hge_top, _⟩ := h_align_prop me ai hme_nn hai
            let top := if me ≤ 0 then 0 else rtop
            have htop_eq : Elixir.DarkFlameMaster.BufferPlan.«top_offset/2»
                placed (Lynx.Term.integer ai) = Except.ok (Lynx.Term.integer top) := by
              unfold Elixir.DarkFlameMaster.BufferPlan.«top_offset/2»
              simp [hai, hme]
              by_cases h0 : me ≤ 0
              . simp [top, h0]
              . simp [top, h0, hal_top]
            have hle_top : oi + si ≤ top := by dsimp [top]; split <;> omega
            simp [«valid_plan_aligned_and_bounded:ensures/7», htop_eq, hbd, ho_nn, hs_nn,
                  homod, hsmod, hne0, Erlang.erlang.«rem/2», hle_top]
          . simp [hvp, hva] at requires
        | _ => simp [hvp] at requires
      """
    )

    law(
      colored_region_child_disjoint_from_live_parent(
        p_off,
        p_sz,
        reg_off,
        reg_sz,
        c_off,
        c_sz,
        align
      ),
      requires:
        is_integer(p_off) and p_off >= 0 and is_integer(p_sz) and p_sz >= 0 and
          is_integer(reg_off) and reg_off >= 0 and is_integer(reg_sz) and reg_sz >= 0 and
          is_integer(c_off) and c_off >= 0 and is_integer(c_sz) and c_sz >= 0 and
          is_integer(align) and align > 0 and
          rem(reg_off, align) == 0 and rem(c_off, align) == 0 and rem(c_sz, align) == 0 and
          c_off + c_sz <= reg_sz and
          BufferPlan.spans_disjoint?(p_off, p_sz, reg_off, reg_sz),
      ensures:
        rem(reg_off + c_off, align) == 0 and
          reg_off + c_off + c_sz <= reg_off + reg_sz and
          BufferPlan.spans_disjoint?(p_off, p_sz, reg_off + c_off, c_sz),
      proof: ~LEAN"""
      simp only [«colored_region_child_disjoint_from_live_parent:requires/7»] at requires
      have h_add_mod : ∀ (x y a : Int), 0 ≤ x → 0 ≤ y → 0 < a →
          x.tmod a = 0 → y.tmod a = 0 → (x + y).tmod a = 0 := by
        intro x y a hx hy _ha hxm hym
        have h1 : x % a = 0 := by rw [← Int.tmod_eq_emod_of_nonneg hx]; exact hxm
        have h2 : y % a = 0 := by rw [← Int.tmod_eq_emod_of_nonneg hy]; exact hym
        rw [Int.tmod_eq_emod_of_nonneg (by omega), Int.add_emod, h1, h2]
        simp
      cases p_off <;> simp at requires
      rename_i po
      have hpo : 0 ≤ po := by by_cases h : 0 ≤ po <;> simp [h] at requires <;> omega
      simp [hpo] at requires
      cases p_sz <;> simp at requires
      rename_i ps
      have hps : 0 ≤ ps := by by_cases h : 0 ≤ ps <;> simp [h] at requires <;> omega
      simp [hps] at requires
      cases reg_off <;> simp at requires
      rename_i ro
      have hro : 0 ≤ ro := by by_cases h : 0 ≤ ro <;> simp [h] at requires <;> omega
      simp [hro] at requires
      cases reg_sz <;> simp at requires
      rename_i rs
      have hrs : 0 ≤ rs := by by_cases h : 0 ≤ rs <;> simp [h] at requires <;> omega
      simp [hrs] at requires
      cases c_off <;> simp at requires
      rename_i co
      have hco : 0 ≤ co := by by_cases h : 0 ≤ co <;> simp [h] at requires <;> omega
      simp [hco] at requires
      cases c_sz <;> simp at requires
      rename_i cs
      have hcs : 0 ≤ cs := by by_cases h : 0 ≤ cs <;> simp [h] at requires <;> omega
      simp [hcs] at requires
      cases align <;> simp at requires
      rename_i ai
      have hai : 0 < ai := by by_cases h : 0 < ai <;> simp [h] at requires <;> omega
      have hne0 : ai ≠ 0 := by omega
      simp [hai, hne0, Erlang.erlang.«rem/2»] at requires
      have hro_mod : ro.tmod ai = 0 := by by_cases h : ro.tmod ai = 0 <;> simp [h] at requires <;> exact h
      simp [hro_mod] at requires
      have hco_mod : co.tmod ai = 0 := by by_cases h : co.tmod ai = 0 <;> simp [h] at requires <;> exact h
      simp [hco_mod] at requires
      have hcs_mod : cs.tmod ai = 0 := by by_cases h : cs.tmod ai = 0 <;> simp [h] at requires <;> exact h
      simp [hcs_mod] at requires
      have hc_le : co + cs ≤ rs := by by_cases h : co + cs ≤ rs <;> simp [h] at requires <;> omega
      simp [hc_le] at requires
      unfold Elixir.DarkFlameMaster.BufferPlan.«spans_disjoint?/4» at requires
      simp at requires
      have hsum_mod : (ro + co).tmod ai = 0 :=
        h_add_mod ro co ai hro hco hai hro_mod hco_mod
      have hbound : ro + co + cs ≤ ro + rs := by omega
      have hdisj : Elixir.DarkFlameMaster.BufferPlan.«spans_disjoint?/4»
          (Lynx.Term.integer po) (Lynx.Term.integer ps)
          (Lynx.Term.integer (ro + co)) (Lynx.Term.integer cs) =
          Except.ok (Lynx.Term.atom "true") := by
        unfold Elixir.DarkFlameMaster.BufferPlan.«spans_disjoint?/4»
        simp
        by_cases hps0 : ps = 0
        . simp [hps0]
        . by_cases hcs0 : cs = 0
          . simp [hps0, hcs0]
          . have hrs0 : rs ≠ 0 := by omega
            simp [hps0, hrs0] at requires
            simp [hps0, hcs0]
            omega
      unfold «colored_region_child_disjoint_from_live_parent:ensures/7»
      simp [hne0, Erlang.erlang.«rem/2», hsum_mod, hbound, hdisj]
      """
    )

    law(
      colored_while_state_and_body_disjoint(
        p_off,
        p_sz,
        reg_off,
        aligned_state,
        aligned_local,
        s_off,
        s_sz,
        b_off,
        b_sz,
        align
      ),
      requires:
        is_integer(p_off) and p_off >= 0 and is_integer(p_sz) and p_sz >= 0 and
          is_integer(reg_off) and reg_off >= 0 and
          is_integer(aligned_state) and aligned_state >= 0 and
          is_integer(aligned_local) and aligned_local >= 0 and
          is_integer(s_off) and s_off >= 0 and is_integer(s_sz) and s_sz >= 0 and
          s_off + s_sz <= aligned_state and
          is_integer(b_off) and b_off >= 0 and is_integer(b_sz) and b_sz >= 0 and
          b_off + b_sz <= aligned_local and
          is_integer(align) and align > 0 and
          rem(reg_off, align) == 0 and rem(aligned_state, align) == 0 and
          rem(s_off, align) == 0 and rem(b_off, align) == 0 and
          BufferPlan.spans_disjoint?(p_off, p_sz, reg_off, aligned_state + aligned_local),
      ensures:
        (
          body_base = reg_off + aligned_state
          total_end = body_base + aligned_local

          rem(reg_off + s_off, align) == 0 and rem(body_base + b_off, align) == 0 and
            reg_off + s_off + s_sz <= body_base and
            body_base + b_off + b_sz <= total_end and
            BufferPlan.spans_disjoint?(p_off, p_sz, reg_off + s_off, s_sz) and
            BufferPlan.spans_disjoint?(p_off, p_sz, body_base + b_off, b_sz) and
            BufferPlan.spans_disjoint?(reg_off + s_off, s_sz, body_base + b_off, b_sz)
        ),
      proof: ~LEAN"""
      simp only [«colored_while_state_and_body_disjoint:requires/10»] at requires
      have h_add_mod : ∀ (x y a : Int), 0 ≤ x → 0 ≤ y → 0 < a →
          x.tmod a = 0 → y.tmod a = 0 → (x + y).tmod a = 0 := by
        intro x y a hx hy _ha hxm hym
        have h1 : x % a = 0 := by rw [← Int.tmod_eq_emod_of_nonneg hx]; exact hxm
        have h2 : y % a = 0 := by rw [← Int.tmod_eq_emod_of_nonneg hy]; exact hym
        rw [Int.tmod_eq_emod_of_nonneg (by omega), Int.add_emod, h1, h2]
        simp
      cases p_off <;> simp at requires
      rename_i po
      have hpo : 0 ≤ po := by by_cases h : 0 ≤ po <;> simp [h] at requires <;> omega
      simp [hpo] at requires
      cases p_sz <;> simp at requires
      rename_i ps
      have hps : 0 ≤ ps := by by_cases h : 0 ≤ ps <;> simp [h] at requires <;> omega
      simp [hps] at requires
      cases reg_off <;> simp at requires
      rename_i ro
      have hro : 0 ≤ ro := by by_cases h : 0 ≤ ro <;> simp [h] at requires <;> omega
      simp [hro] at requires
      cases aligned_state <;> simp at requires
      rename_i ast
      have hast : 0 ≤ ast := by by_cases h : 0 ≤ ast <;> simp [h] at requires <;> omega
      simp [hast] at requires
      cases aligned_local <;> simp at requires
      rename_i aloc
      have haloc : 0 ≤ aloc := by by_cases h : 0 ≤ aloc <;> simp [h] at requires <;> omega
      simp [haloc] at requires
      cases s_off <;> simp at requires
      rename_i so
      have hso : 0 ≤ so := by by_cases h : 0 ≤ so <;> simp [h] at requires <;> omega
      simp [hso] at requires
      cases s_sz <;> simp at requires
      rename_i ss
      have hss : 0 ≤ ss := by by_cases h : 0 ≤ ss <;> simp [h] at requires <;> omega
      simp [hss] at requires
      have hs_le : so + ss ≤ ast := by by_cases h : so + ss ≤ ast <;> simp [h] at requires <;> omega
      simp [hs_le] at requires
      cases b_off <;> simp at requires
      rename_i bo
      have hbo : 0 ≤ bo := by by_cases h : 0 ≤ bo <;> simp [h] at requires <;> omega
      simp [hbo] at requires
      cases b_sz <;> simp at requires
      rename_i bs
      have hbs : 0 ≤ bs := by by_cases h : 0 ≤ bs <;> simp [h] at requires <;> omega
      simp [hbs] at requires
      have hb_le : bo + bs ≤ aloc := by by_cases h : bo + bs ≤ aloc <;> simp [h] at requires <;> omega
      simp [hb_le] at requires
      cases align <;> simp at requires
      rename_i ai
      have hai : 0 < ai := by by_cases h : 0 < ai <;> simp [h] at requires <;> omega
      have hne0 : ai ≠ 0 := by omega
      simp [hai, hne0, Erlang.erlang.«rem/2»] at requires
      have hro_mod : ro.tmod ai = 0 := by by_cases h : ro.tmod ai = 0 <;> simp [h] at requires <;> exact h
      simp [hro_mod] at requires
      have hast_mod : ast.tmod ai = 0 := by by_cases h : ast.tmod ai = 0 <;> simp [h] at requires <;> exact h
      simp [hast_mod] at requires
      have hso_mod : so.tmod ai = 0 := by by_cases h : so.tmod ai = 0 <;> simp [h] at requires <;> exact h
      simp [hso_mod] at requires
      have hbo_mod : bo.tmod ai = 0 := by by_cases h : bo.tmod ai = 0 <;> simp [h] at requires <;> exact h
      simp [hbo_mod] at requires
      unfold Elixir.DarkFlameMaster.BufferPlan.«spans_disjoint?/4» at requires
      simp at requires
      have hst_mod : (ro + so).tmod ai = 0 := h_add_mod ro so ai hro hso hai hro_mod hso_mod
      have hbb_mod : (ro + ast).tmod ai = 0 := h_add_mod ro ast ai hro hast hai hro_mod hast_mod
      have hbd_mod : (ro + ast + bo).tmod ai = 0 :=
        h_add_mod (ro + ast) bo ai (by omega) hbo hai hbb_mod hbo_mod
      have hd1 : Elixir.DarkFlameMaster.BufferPlan.«spans_disjoint?/4»
          (Lynx.Term.integer po) (Lynx.Term.integer ps)
          (Lynx.Term.integer (ro + so)) (Lynx.Term.integer ss) =
          Except.ok (Lynx.Term.atom "true") := by
        unfold Elixir.DarkFlameMaster.BufferPlan.«spans_disjoint?/4»
        simp
        by_cases hps0 : ps = 0
        . simp [hps0]
        . by_cases hss0 : ss = 0
          . simp [hps0, hss0]
          . have htot0 : ast + aloc ≠ 0 := by omega
            simp [hps0, htot0] at requires
            simp [hps0, hss0]
            omega
      have hd2 : Elixir.DarkFlameMaster.BufferPlan.«spans_disjoint?/4»
          (Lynx.Term.integer po) (Lynx.Term.integer ps)
          (Lynx.Term.integer (ro + ast + bo)) (Lynx.Term.integer bs) =
          Except.ok (Lynx.Term.atom "true") := by
        unfold Elixir.DarkFlameMaster.BufferPlan.«spans_disjoint?/4»
        simp
        by_cases hps0 : ps = 0
        . simp [hps0]
        . by_cases hbs0 : bs = 0
          . simp [hps0, hbs0]
          . have htot0 : ast + aloc ≠ 0 := by omega
            simp [hps0, htot0] at requires
            simp [hps0, hbs0]
            omega
      have hd3 : Elixir.DarkFlameMaster.BufferPlan.«spans_disjoint?/4»
          (Lynx.Term.integer (ro + so)) (Lynx.Term.integer ss)
          (Lynx.Term.integer (ro + ast + bo)) (Lynx.Term.integer bs) =
          Except.ok (Lynx.Term.atom "true") := by
        unfold Elixir.DarkFlameMaster.BufferPlan.«spans_disjoint?/4»
        simp
        by_cases hss0 : ss = 0
        . simp [hss0]
        . by_cases hbs0 : bs = 0
          . simp [hss0, hbs0]
          . simp [hss0, hbs0]; omega
      have hsb : ro + so + ss ≤ ro + ast := by omega
      have hbb : ro + ast + bo + bs ≤ ro + ast + aloc := by omega
      unfold «colored_while_state_and_body_disjoint:ensures/10»
      simp [hne0, Erlang.erlang.«rem/2», hst_mod, hbd_mod, hsb, hbb, hd1, hd2, hd3]
      """
    )

    law(can_share_slot_preserves_disjoint(b, d, busy),
      requires:
        is_integer(b) and is_integer(d) and b <= d and
          BufferPlan.slot_busy_disjoint?(busy) and
          BufferPlan.can_share_slot?(b, d, busy),
      ensures: BufferPlan.slot_busy_disjoint?([{b, d} | busy]),
      proof: ~LEAN"""
      simp only [«can_share_slot_preserves_disjoint:requires/3»] at requires
      cases b <;> simp at requires
      rename_i bi
      cases d <;> simp at requires
      rename_i di
      have hbd : bi ≤ di := by by_cases h : bi ≤ di <;> simp [h] at requires <;> omega
      simp [hbd] at requires
      cases hsd : Elixir.DarkFlameMaster.BufferPlan.«slot_busy_disjoint?/1» busy with
      | error e => simp [hsd] at requires
      | ok sdr =>
        cases sdr with
        | atom sda =>
          by_cases hsda : sda = "true"
          . subst hsda
            simp [hsd] at requires
            unfold «can_share_slot_preserves_disjoint:ensures/3»
            unfold Elixir.DarkFlameMaster.BufferPlan.«slot_busy_disjoint?/1»
            simp [hbd, requires, hsd]
          . simp [hsd, hsda] at requires
        | _ => simp [hsd] at requires
      """
    )

    law(
      symbolic_slots_disjoint_and_above_static(
        static_total,
        p_off,
        p_sz,
        off_i,
        cap_i,
        req_i,
        off_j,
        cap_j,
        req_j,
        total,
        align
      ),
      requires:
        is_integer(static_total) and static_total >= 0 and
          is_integer(align) and align > 0 and
          is_integer(p_off) and p_off >= 0 and is_integer(p_sz) and p_sz >= 0 and
          p_off + p_sz <= static_total and
          is_integer(off_i) and off_i >= BufferPlan.align_up(static_total, align) and
          is_integer(cap_i) and cap_i >= 0 and is_integer(req_i) and req_i >= 0 and
          req_i <= cap_i and
          is_integer(off_j) and off_j >= off_i + cap_i and
          is_integer(cap_j) and cap_j >= 0 and is_integer(req_j) and req_j >= 0 and
          req_j <= cap_j and
          is_integer(total) and off_j + cap_j <= total,
      ensures:
        (
          sym_base = BufferPlan.align_up(static_total, align)

          rem(sym_base, align) == 0 and
            off_i + req_i <= total and off_j + req_j <= total and
            BufferPlan.spans_disjoint?(p_off, p_sz, off_i, req_i) and
            BufferPlan.spans_disjoint?(p_off, p_sz, off_j, req_j) and
            BufferPlan.spans_disjoint?(off_i, req_i, off_j, req_j)
        ),
      proof: ~LEAN"""
      simp only [«symbolic_slots_disjoint_and_above_static:requires/11»] at requires
      have h_align_prop : ∀ (x a : Int), 0 ≤ x → 0 < a →
          ∃ r, Elixir.DarkFlameMaster.BufferPlan.«align_up/2» (Lynx.Term.integer x) (Lynx.Term.integer a) =
            Except.ok (Lynx.Term.integer r) ∧ x ≤ r ∧ r.tmod a = 0 := by
        intro x a hx ha
        unfold Elixir.DarkFlameMaster.BufferPlan.«align_up/2»
        by_cases hx0 : x = 0
        . subst hx0
          exact ⟨0, by simp [ha], by omega, by simp⟩
        . by_cases ha1 : a = 1
          . subst ha1
            exact ⟨x, by simp [hx0, hx], by omega, Int.tmod_one x⟩
          . have hne0 : a ≠ 0 := by omega
            have hrem_lo : 0 ≤ (x + a - 1).tmod a := Int.tmod_nonneg _ (by omega)
            have hrem_hi : (x + a - 1).tmod a < a := Int.tmod_lt_of_pos _ ha
            have hrec := Int.tmod_add_tdiv_mul (x + a - 1) a
            have hmul : (x + a - 1).tdiv a * a = x + a - 1 - (x + a - 1).tmod a := by
              have hc := Int.mul_comm a ((x + a - 1).tdiv a)
              omega
            refine ⟨(x + a - 1).tdiv a * a, ?_, by omega, Int.mul_tmod_left _ _⟩
            have hxpos : 0 < x := by omega
            have hagt1 : 1 < a := by omega
            simp [hx0, ha1, hxpos, hagt1, hne0, Erlang.erlang.«div/2»]
      cases static_total <;> simp at requires
      rename_i st
      have hst : 0 ≤ st := by by_cases h : 0 ≤ st <;> simp [h] at requires <;> omega
      simp [hst] at requires
      cases align <;> simp at requires
      rename_i ai
      have hai : 0 < ai := by by_cases h : 0 < ai <;> simp [h] at requires <;> omega
      have hne0 : ai ≠ 0 := by omega
      simp [hai] at requires
      obtain ⟨sb, hsb_al, hsb_ge, hsb_mod⟩ := h_align_prop st ai hst hai
      cases p_off <;> simp at requires
      rename_i po
      have hpo : 0 ≤ po := by by_cases h : 0 ≤ po <;> simp [h] at requires <;> omega
      simp [hpo] at requires
      cases p_sz <;> simp at requires
      rename_i ps
      have hps : 0 ≤ ps := by by_cases h : 0 ≤ ps <;> simp [h] at requires <;> omega
      simp [hps] at requires
      have hp_le : po + ps ≤ st := by by_cases h : po + ps ≤ st <;> simp [h] at requires <;> omega
      simp [hp_le] at requires
      cases off_i <;> simp [hsb_al] at requires
      rename_i oi
      have hoi : sb ≤ oi := by by_cases h : sb ≤ oi <;> simp [h] at requires <;> omega
      simp [hoi] at requires
      cases cap_i <;> simp at requires
      rename_i ci
      have hci : 0 ≤ ci := by by_cases h : 0 ≤ ci <;> simp [h] at requires <;> omega
      simp [hci] at requires
      cases req_i <;> simp at requires
      rename_i ri
      have hri : 0 ≤ ri := by by_cases h : 0 ≤ ri <;> simp [h] at requires <;> omega
      simp [hri] at requires
      have hri_le : ri ≤ ci := by by_cases h : ri ≤ ci <;> simp [h] at requires <;> omega
      simp [hri_le] at requires
      cases off_j <;> simp at requires
      rename_i oj
      have hoj : oi + ci ≤ oj := by by_cases h : oi + ci ≤ oj <;> simp [h] at requires <;> omega
      simp [hoj] at requires
      cases cap_j <;> simp at requires
      rename_i cj
      have hcj : 0 ≤ cj := by by_cases h : 0 ≤ cj <;> simp [h] at requires <;> omega
      simp [hcj] at requires
      cases req_j <;> simp at requires
      rename_i rj
      have hrj : 0 ≤ rj := by by_cases h : 0 ≤ rj <;> simp [h] at requires <;> omega
      simp [hrj] at requires
      have hrj_le : rj ≤ cj := by by_cases h : rj ≤ cj <;> simp [h] at requires <;> omega
      simp [hrj_le] at requires
      cases total <;> simp at requires
      rename_i tot
      have htot : oj + cj ≤ tot := by by_cases h : oj + cj ≤ tot <;> simp [h] at requires <;> omega
      have hb1 : oi + ri ≤ tot := by omega
      have hb2 : oj + rj ≤ tot := by omega
      have hd1 : Elixir.DarkFlameMaster.BufferPlan.«spans_disjoint?/4»
          (Lynx.Term.integer po) (Lynx.Term.integer ps)
          (Lynx.Term.integer oi) (Lynx.Term.integer ri) =
          Except.ok (Lynx.Term.atom "true") := by
        unfold Elixir.DarkFlameMaster.BufferPlan.«spans_disjoint?/4»
        simp
        by_cases h1 : ps = 0
        . simp [h1]
        . by_cases h2 : ri = 0
          . simp [h1, h2]
          . simp [h1, h2]; omega
      have hd2 : Elixir.DarkFlameMaster.BufferPlan.«spans_disjoint?/4»
          (Lynx.Term.integer po) (Lynx.Term.integer ps)
          (Lynx.Term.integer oj) (Lynx.Term.integer rj) =
          Except.ok (Lynx.Term.atom "true") := by
        unfold Elixir.DarkFlameMaster.BufferPlan.«spans_disjoint?/4»
        simp
        by_cases h1 : ps = 0
        . simp [h1]
        . by_cases h2 : rj = 0
          . simp [h1, h2]
          . simp [h1, h2]; omega
      have hd3 : Elixir.DarkFlameMaster.BufferPlan.«spans_disjoint?/4»
          (Lynx.Term.integer oi) (Lynx.Term.integer ri)
          (Lynx.Term.integer oj) (Lynx.Term.integer rj) =
          Except.ok (Lynx.Term.atom "true") := by
        unfold Elixir.DarkFlameMaster.BufferPlan.«spans_disjoint?/4»
        simp
        by_cases h1 : ri = 0
        . simp [h1]
        . by_cases h2 : rj = 0
          . simp [h1, h2]
          . simp [h1, h2]; omega
      unfold «symbolic_slots_disjoint_and_above_static:ensures/11»
      simp [hsb_al, hsb_mod, hne0, Erlang.erlang.«rem/2», hb1, hb2, hd1, hd2, hd3]
      """
    )
  end
end
