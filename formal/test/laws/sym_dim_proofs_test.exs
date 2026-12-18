defmodule DarkFlameMasterFormal.SymDimProofsTest do
  use ExUnit.Case, async: true
  use Lynx.Case

  alias DarkFlameMaster.SymDim

  laws "SymDim arithmetic and evaluation invariants" do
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
    termination_suffix &SymDim.pow_int/2, ~LEAN"partial_fixpoint"

    law max_one_bounds(x),
      requires: is_integer(x),
      ensures:
        (
          r = SymDim.max_one(x)
          r >= 1 and r >= x
        ),
      proof: ~LEAN"""
      cases x <;> simp [«max_one_bounds:requires/1»] at requires
      rename_i n
      refine ⟨0, fun depth _ => ?_⟩
      simp [«max_one_bounds:ensures/1», Elixir.DarkFlameMaster.SymDim.«max_one/1»]
      omega
      """

    law ceil_div_static_covers(a, den),
      requires: is_integer(a) and a >= 0 and is_integer(den) and den > 0,
      ensures:
        (
          q = SymDim.ceil_div(a, den)
          q * den >= a and (q - 1) * den < a
        ),
      proof: ~LEAN"""
      cases a <;> simp [«ceil_div_static_covers:requires/2»] at requires
      rename_i x
      have hx : 0 ≤ x := by by_cases h : 0 ≤ x <;> simp [h] at requires <;> omega
      cases den <;> simp [hx] at requires
      rename_i d
      have hd : 0 < d := by by_cases h : 0 < d <;> simp [h] at requires <;> omega
      unfold «ceil_div_static_covers:ensures/2» Elixir.DarkFlameMaster.SymDim.«ceil_div/2»
      by_cases hd1 : d = 1
      · subst hd1
        simp
        omega
      · have hne0 : d ≠ 0 := by omega
        have hrem_lo : 0 ≤ (x + d - 1).tmod d := Int.tmod_nonneg _ (by omega)
        have hrem_hi : (x + d - 1).tmod d < d := Int.tmod_lt_of_pos _ hd
        have hrec := Int.tmod_add_tdiv_mul (x + d - 1) d
        have hmul : (x + d - 1).tdiv d * d = x + d - 1 - (x + d - 1).tmod d := by
          have hc := Int.mul_comm d ((x + d - 1).tdiv d)
          omega
        have hsub : ((x + d - 1).tdiv d - 1) * d = (x + d - 1).tdiv d * d - d := by
          rw [Int.sub_mul, Int.one_mul]
        simp [hd1, hd, hne0, Erlang.erlang.«div/2»]
        have hge : x ≤ (x + d - 1).tdiv d * d := by omega
        have hlt : ((x + d - 1).tdiv d - 1) * d < x := by omega
        simp [hge, hlt]
      """

    law align_up_static_contract(a, align),
      requires: is_integer(a) and a >= 0 and is_integer(align) and align > 0,
      ensures:
        (
          r = SymDim.align_up(a, align)
          r >= a and r < a + align and rem(r, align) == 0
        ),
      proof: ~LEAN"""
      cases a <;> simp [«align_up_static_contract:requires/2»] at requires
      rename_i x
      have hx : 0 ≤ x := by by_cases h : 0 ≤ x <;> simp [h] at requires <;> omega
      cases align <;> simp [hx] at requires
      rename_i d
      have hd : 0 < d := by by_cases h : 0 < d <;> simp [h] at requires <;> omega
      have hne0 : d ≠ 0 := by omega
      refine ⟨0, fun depth _ => ?_⟩
      unfold «align_up_static_contract:ensures/2» Elixir.DarkFlameMaster.SymDim.«align_up/2»
      by_cases hx0 : x = 0
      · subst hx0
        simp [hd, hne0, Erlang.erlang.«rem/2»]
      · by_cases hd1 : d = 1
        · subst hd1
          simp [hx0, Erlang.erlang.«rem/2»]
          omega
        · have hrem_lo : 0 ≤ (x + d - 1).tmod d := Int.tmod_nonneg _ (by omega)
          have hrem_hi : (x + d - 1).tmod d < d := Int.tmod_lt_of_pos _ hd
          have hrec := Int.tmod_add_tdiv_mul (x + d - 1) d
          have hmul : (x + d - 1).tdiv d * d = x + d - 1 - (x + d - 1).tmod d := by
            have hc := Int.mul_comm d ((x + d - 1).tdiv d)
            omega
          have hge : x ≤ (x + d - 1).tdiv d * d := by omega
          have hlt : (x + d - 1).tdiv d * d < x + d := by omega
          have hmod : ((x + d - 1).tdiv d * d).tmod d = 0 := Int.mul_tmod_left _ _
          simp [hx0, hd1, hd, hne0, Erlang.erlang.«div/2», Erlang.erlang.«rem/2»,
                hge, hlt, hmod]
      """

    law div_exact_static_sound(a, b),
      requires: is_integer(a) and is_integer(b) and b != 0,
      ensures:
        (case SymDim.div_exact(a, b) do
           {:ok, q} -> q * b == a
           :error -> rem(a, b) != 0
         end),
      proof: ~LEAN"""
      cases a <;> simp [«div_exact_static_sound:requires/2»] at requires
      rename_i x
      cases b <;> simp at requires
      rename_i y
      have hy : y ≠ 0 := by by_cases h : y = 0 <;> simp [h] at requires <;> exact h
      refine ⟨1, fun depth hdepth => ?_⟩
      cases depth with
      | zero => omega
      | succ d =>
        simp [Lynx.apply, Lynx.Dispatcher.ofTable, Lynx.Dispatcher.step,
              «div_exact_static_sound:ensures/2», Elixir.DarkFlameMaster.SymDim.«div_exact/2»]
        by_cases hy1 : y = 1
        · subst hy1
          simp
        · by_cases hx0 : x = 0
          · subst hx0
            simp [hy, hy1]
          · by_cases hrem : x.tmod y = 0
            · have hrec := Int.tmod_add_tdiv_mul x y
              have hmul : x.tdiv y * y = x := by
                have hc := Int.mul_comm y (x.tdiv y)
                omega
              simp [hy, hy1, hx0, hrem, Erlang.erlang.«rem/2», Erlang.erlang.«div/2», hmul]
            · simp [hy, hy1, hx0, hrem, Erlang.erlang.«rem/2»]
      """

    law eval_align_matches_static(a, align),
      requires: is_integer(a) and a >= 0 and is_integer(align) and align > 0,
      ensures: SymDim.eval(%SymDim.Align{expr: a, align: align}, {}) == SymDim.align_up(a, align),
      proof: ~LEAN"""
      cases a <;> simp [«eval_align_matches_static:requires/2»] at requires
      rename_i x
      have hx : 0 ≤ x := by by_cases h : 0 ≤ x <;> simp [h] at requires <;> omega
      cases align <;> simp [hx] at requires
      rename_i d
      have hd : 0 < d := by by_cases h : 0 < d <;> simp [h] at requires <;> omega
      have hne0 : d ≠ 0 := by omega
      let m := Lynx.Term.map
        [(Lynx.Term.atom "__struct__", Lynx.Term.atom "Elixir.DarkFlameMaster.SymDim.Align"),
         (Lynx.Term.atom "expr", Lynx.Term.integer x),
         (Lynx.Term.atom "align", Lynx.Term.integer d)]
      have h1 : Lynx.Term.getMapKeys [Lynx.Term.atom "__struct__", Lynx.Term.atom "terms"] m = [] := rfl
      have h2 : Lynx.Term.getMapKeys [Lynx.Term.atom "__struct__", Lynx.Term.atom "den", Lynx.Term.atom "mode", Lynx.Term.atom "num"] m = [] := rfl
      have h3 : Lynx.Term.getMapKeys [Lynx.Term.atom "__struct__", Lynx.Term.atom "expr"] m =
        [Lynx.Term.atom "Elixir.DarkFlameMaster.SymDim.Align", Lynx.Term.integer x] := rfl
      have h4 : Lynx.Term.getMapKeys [Lynx.Term.atom "__struct__", Lynx.Term.atom "align", Lynx.Term.atom "expr"] m =
        [Lynx.Term.atom "Elixir.DarkFlameMaster.SymDim.Align", Lynx.Term.integer d, Lynx.Term.integer x] := rfl
      refine ⟨2, fun depth hdepth => ?_⟩
      cases depth with
      | zero => omega
      | succ d1 =>
        cases d1 with
        | zero => omega
        | succ d2 =>
          have heval_inner :
              Elixir.DarkFlameMaster.SymDim.«eval/2»
                (Lynx.Dispatcher.ofTable Erlang.program.fun_table (d2 + 1))
                (Lynx.Term.integer x) (Lynx.Term.tuple #[]) = Except.ok (Lynx.Term.integer x) := by
            rw [Elixir.DarkFlameMaster.SymDim.«eval/2».eq_def]
            simp [Lynx.Dispatcher.ofTable, Lynx.Dispatcher.step]
          have heval_outer :
              Elixir.DarkFlameMaster.SymDim.«eval/2»
                (Lynx.Dispatcher.ofTable Erlang.program.fun_table (d2 + 2))
                m (Lynx.Term.tuple #[]) =
              if x ≤ 0 then Except.ok (Lynx.Term.integer 0)
              else Except.ok (Lynx.Term.integer ((x + d - 1).tdiv d * d)) := by
            rw [Elixir.DarkFlameMaster.SymDim.«eval/2».eq_def, Lynx.Dispatcher.ofTable]
            simp only [Lynx.Dispatcher.step, h3, h4, heval_inner]
            by_cases hx0 : x ≤ 0
            · simp [hx0, h1, h2]
            · have hsum_nonneg : ¬ (x + d - 1 < 0) := by omega
              have hd_nonneg : ¬ (d < 0) := by omega
              simp [hx0, hne0, hsum_nonneg, hd_nonneg, h1, h2,
                    Elixir.Integer.«floor_div/2», Erlang.erlang.«div/2», Erlang.erlang.«xor/2»]
          simp only [Lynx.apply, «eval_align_matches_static:ensures/2»]
          change (do
            let _3 ← pure m
            let _4 ← Elixir.DarkFlameMaster.SymDim.«eval/2»
              (Lynx.Dispatcher.ofTable Erlang.program.fun_table (d2 + 2)) _3 (Lynx.Term.tuple #[])
            let _2 ← Elixir.DarkFlameMaster.SymDim.«align_up/2»
              (Lynx.Dispatcher.ofTable Erlang.program.fun_table (d2 + 2))
              (Lynx.Term.integer x) (Lynx.Term.integer d)
            Erlang.erlang.«==/2» _4 _2) = Except.ok Lynx.Term.true
          simp only [pure_bind, heval_outer]
          by_cases hx0 : x = 0
          · subst hx0
            simp [Elixir.DarkFlameMaster.SymDim.«align_up/2»]
          · have hxpos : ¬ (x ≤ 0) := by omega
            by_cases hd1 : d = 1
            · subst hd1
              simp [hx0, hxpos, Elixir.DarkFlameMaster.SymDim.«align_up/2»]
            · simp [hx0, hxpos, hd, hd1, hne0,
                    Elixir.DarkFlameMaster.SymDim.«align_up/2», Erlang.erlang.«div/2»]
      """

    law eval_ceil_div_matches_static(a, den),
      requires: is_integer(a) and a >= 0 and is_integer(den) and den > 0,
      ensures:
        SymDim.eval(%SymDim.Div{num: a, den: den, mode: :ceil}, {}) == SymDim.ceil_div(a, den),
      proof: ~LEAN"""
      cases a <;> simp [«eval_ceil_div_matches_static:requires/2»] at requires
      rename_i x
      have hx : 0 ≤ x := by by_cases h : 0 ≤ x <;> simp [h] at requires <;> omega
      cases den <;> simp [hx] at requires
      rename_i d
      have hd : 0 < d := by by_cases h : 0 < d <;> simp [h] at requires <;> omega
      have hne0 : d ≠ 0 := by omega
      let m := Lynx.Term.map
        [(Lynx.Term.atom "__struct__", Lynx.Term.atom "Elixir.DarkFlameMaster.SymDim.Div"),
         (Lynx.Term.atom "num", Lynx.Term.integer x),
         (Lynx.Term.atom "den", Lynx.Term.integer d),
         (Lynx.Term.atom "mode", Lynx.Term.atom "ceil")]
      have h1 : Lynx.Term.getMapKeys [Lynx.Term.atom "__struct__", Lynx.Term.atom "terms"] m = [] := rfl
      have h2 : Lynx.Term.getMapKeys [Lynx.Term.atom "__struct__", Lynx.Term.atom "den", Lynx.Term.atom "mode", Lynx.Term.atom "num"] m =
        [Lynx.Term.atom "Elixir.DarkFlameMaster.SymDim.Div", Lynx.Term.integer d, Lynx.Term.atom "ceil", Lynx.Term.integer x] := rfl
      refine ⟨2, fun depth hdepth => ?_⟩
      cases depth with
      | zero => omega
      | succ d1 =>
        cases d1 with
        | zero => omega
        | succ d2 =>
          have heval_inner :
              Elixir.DarkFlameMaster.SymDim.«eval/2»
                (Lynx.Dispatcher.ofTable Erlang.program.fun_table (d2 + 1))
                (Lynx.Term.integer x) (Lynx.Term.tuple #[]) = Except.ok (Lynx.Term.integer x) := by
            rw [Elixir.DarkFlameMaster.SymDim.«eval/2».eq_def]
            simp [Lynx.Dispatcher.ofTable, Lynx.Dispatcher.step]
          have hsum_nonneg : ¬ (x + d - 1 < 0) := by omega
          have hd_nonneg : ¬ (d < 0) := by omega
          have heval_outer :
              Elixir.DarkFlameMaster.SymDim.«eval/2»
                (Lynx.Dispatcher.ofTable Erlang.program.fun_table (d2 + 2))
                m (Lynx.Term.tuple #[]) = Except.ok (Lynx.Term.integer ((x + d - 1).tdiv d)) := by
            rw [Elixir.DarkFlameMaster.SymDim.«eval/2».eq_def, Lynx.Dispatcher.ofTable]
            simp [Lynx.Dispatcher.step, h1, h2, heval_inner, hne0, hsum_nonneg, hd_nonneg,
                  Elixir.Integer.«floor_div/2», Erlang.erlang.«div/2», Erlang.erlang.«xor/2»]
          simp only [Lynx.apply, «eval_ceil_div_matches_static:ensures/2»]
          change (do
            let _3 ← pure m
            let _4 ← Elixir.DarkFlameMaster.SymDim.«eval/2»
              (Lynx.Dispatcher.ofTable Erlang.program.fun_table (d2 + 2)) _3 (Lynx.Term.tuple #[])
            let _2 ← Elixir.DarkFlameMaster.SymDim.«ceil_div/2»
              (Lynx.Term.integer x) (Lynx.Term.integer d)
            Erlang.erlang.«==/2» _4 _2) = Except.ok Lynx.Term.true
          simp only [pure_bind, heval_outer]
          by_cases hd1 : d = 1
          · subst hd1
            simp [Elixir.DarkFlameMaster.SymDim.«ceil_div/2»]
          · simp [hd, hd1, hne0, Elixir.DarkFlameMaster.SymDim.«ceil_div/2», Erlang.erlang.«div/2»]
      """

    law align_up_symbolic_idempotent(expr, align),
      requires: is_integer(align) and align > 0,
      ensures:
        (
          aligned = %SymDim.Align{expr: expr, align: align}
          SymDim.align_up(aligned, align) === aligned
        ),
      proof: ~LEAN"""
      cases align <;> simp [«align_up_symbolic_idempotent:requires/2»] at requires
      rename_i d
      have hd : 0 < d := by by_cases h : 0 < d <;> simp [h] at requires <;> omega
      have hne0 : d ≠ 0 := by omega
      let m := Lynx.Term.map
        [(Lynx.Term.atom "__struct__", Lynx.Term.atom "Elixir.DarkFlameMaster.SymDim.Align"),
         (Lynx.Term.atom "expr", expr),
         (Lynx.Term.atom "align", Lynx.Term.integer d)]
      have h1 : Lynx.Term.getMapKeys [Lynx.Term.atom "__struct__", Lynx.Term.atom "terms"] m = [] := rfl
      have h2 : Lynx.Term.getMapKeys [Lynx.Term.atom "__struct__", Lynx.Term.atom "align"] m =
        [Lynx.Term.atom "Elixir.DarkFlameMaster.SymDim.Align", Lynx.Term.integer d] := rfl
      refine ⟨0, fun depth _ => ?_⟩
      simp only [Lynx.apply, «align_up_symbolic_idempotent:ensures/2»]
      change (do
        let _1 ← Elixir.DarkFlameMaster.SymDim.«align_up/2»
          (Lynx.Dispatcher.ofTable Erlang.program.fun_table depth) m (Lynx.Term.integer d)
        Erlang.erlang.«=:=/2» _1 m) = Except.ok Lynx.Term.true
      simp [Elixir.DarkFlameMaster.SymDim.«align_up/2»,
            Elixir.DarkFlameMaster.SymDim.«divisible_by?/2»]
      by_cases hd1 : d = 1
      · subst hd1
        simp
      · simp [hd, hd1, hne0, h1, h2, Erlang.erlang.«rem/2», Int.tmod_self]
      """

    law divisible_by_align_eval_sound(expr, align, k),
      requires:
        is_integer(expr) and expr >= 0 and is_integer(align) and align > 0 and
          is_integer(k) and k > 0 and rem(align, k) == 0,
      ensures:
        (
          node = %SymDim.Align{expr: expr, align: align}
          SymDim.divisible_by?(node, k) and rem(SymDim.eval(node, {}), k) == 0
        ),
      proof: ~LEAN"""
      cases expr <;> simp [«divisible_by_align_eval_sound:requires/3»] at requires
      rename_i x
      have hx : 0 ≤ x := by by_cases h : 0 ≤ x <;> simp [h] at requires <;> omega
      cases align <;> simp [hx] at requires
      rename_i d
      have hd : 0 < d := by by_cases h : 0 < d <;> simp [h] at requires <;> omega
      cases k <;> simp [hd] at requires
      rename_i kv
      have hk : 0 < kv := by by_cases h : 0 < kv <;> simp [h] at requires <;> omega
      have hkne0 : kv ≠ 0 := by omega
      have hdne0 : d ≠ 0 := by omega
      have hdk : d.tmod kv = 0 := by
        by_cases h : d.tmod kv = 0 <;> simp [hk, hkne0, Erlang.erlang.«rem/2», h] at requires <;> exact h
      let m := Lynx.Term.map
        [(Lynx.Term.atom "__struct__", Lynx.Term.atom "Elixir.DarkFlameMaster.SymDim.Align"),
         (Lynx.Term.atom "expr", Lynx.Term.integer x),
         (Lynx.Term.atom "align", Lynx.Term.integer d)]
      have h1 : Lynx.Term.getMapKeys [Lynx.Term.atom "__struct__", Lynx.Term.atom "terms"] m = [] := rfl
      have h2 : Lynx.Term.getMapKeys [Lynx.Term.atom "__struct__", Lynx.Term.atom "den", Lynx.Term.atom "mode", Lynx.Term.atom "num"] m = [] := rfl
      have h3 : Lynx.Term.getMapKeys [Lynx.Term.atom "__struct__", Lynx.Term.atom "expr"] m =
        [Lynx.Term.atom "Elixir.DarkFlameMaster.SymDim.Align", Lynx.Term.integer x] := rfl
      have h4 : Lynx.Term.getMapKeys [Lynx.Term.atom "__struct__", Lynx.Term.atom "align", Lynx.Term.atom "expr"] m =
        [Lynx.Term.atom "Elixir.DarkFlameMaster.SymDim.Align", Lynx.Term.integer d, Lynx.Term.integer x] := rfl
      have h5 : Lynx.Term.getMapKeys [Lynx.Term.atom "__struct__", Lynx.Term.atom "align"] m =
        [Lynx.Term.atom "Elixir.DarkFlameMaster.SymDim.Align", Lynx.Term.integer d] := rfl
      have hrec := Int.tmod_add_tdiv_mul d kv
      have hd_eq : d = d.tdiv kv * kv := by
        have hc := Int.mul_comm kv (d.tdiv kv)
        omega
      have hmul_mod : ∀ q : Int, (q * d).tmod kv = 0 := by
        intro q
        rw [hd_eq, ← Int.mul_assoc]
        exact Int.mul_tmod_left (q * d.tdiv kv) kv
      refine ⟨2, fun depth hdepth => ?_⟩
      cases depth with
      | zero => omega
      | succ d1 =>
        cases d1 with
        | zero => omega
        | succ d2 =>
          have hdiv : Elixir.DarkFlameMaster.SymDim.«divisible_by?/2»
              (Lynx.Dispatcher.ofTable Erlang.program.fun_table (d2 + 2)) m (Lynx.Term.integer kv) =
              Except.ok Lynx.Term.true := by
            simp [Elixir.DarkFlameMaster.SymDim.«divisible_by?/2», h1, h5, hk, hkne0,
                  Erlang.erlang.«rem/2», hdk]
          have heval_inner :
              Elixir.DarkFlameMaster.SymDim.«eval/2»
                (Lynx.Dispatcher.ofTable Erlang.program.fun_table (d2 + 1))
                (Lynx.Term.integer x) (Lynx.Term.tuple #[]) = Except.ok (Lynx.Term.integer x) := by
            rw [Elixir.DarkFlameMaster.SymDim.«eval/2».eq_def]
            simp [Lynx.Dispatcher.ofTable, Lynx.Dispatcher.step]
          have heval_outer :
              Elixir.DarkFlameMaster.SymDim.«eval/2»
                (Lynx.Dispatcher.ofTable Erlang.program.fun_table (d2 + 2))
                m (Lynx.Term.tuple #[]) =
              if x ≤ 0 then Except.ok (Lynx.Term.integer 0)
              else Except.ok (Lynx.Term.integer ((x + d - 1).tdiv d * d)) := by
            rw [Elixir.DarkFlameMaster.SymDim.«eval/2».eq_def, Lynx.Dispatcher.ofTable]
            simp only [Lynx.Dispatcher.step, h3, h4, heval_inner]
            by_cases hx0 : x ≤ 0
            · simp [hx0, h1, h2]
            · have hsum_nonneg : ¬ (x + d - 1 < 0) := by omega
              have hd_nonneg : ¬ (d < 0) := by omega
              simp [hx0, hdne0, hsum_nonneg, hd_nonneg, h1, h2,
                    Elixir.Integer.«floor_div/2», Erlang.erlang.«div/2», Erlang.erlang.«xor/2»]
          simp only [Lynx.apply, «divisible_by_align_eval_sound:ensures/3», pure_bind]
          change Lynx.Except.andAlso
            (Elixir.DarkFlameMaster.SymDim.«divisible_by?/2»
              (Lynx.Dispatcher.ofTable Erlang.program.fun_table (d2 + 2)) m (Lynx.Term.integer kv))
            (do
              let _4 ← Elixir.DarkFlameMaster.SymDim.«eval/2»
                (Lynx.Dispatcher.ofTable Erlang.program.fun_table (d2 + 2)) m (Lynx.Term.tuple #[])
              let _5 ← Erlang.erlang.«rem/2» _4 (Lynx.Term.integer kv)
              Erlang.erlang.«==/2» _5 (Lynx.Term.integer 0)) true = Except.ok Lynx.Term.true
          simp only [hdiv, heval_outer]
          by_cases hx0 : x ≤ 0
          · simp [hx0, hkne0, Erlang.erlang.«rem/2»]
          · simp [hx0, hkne0, Erlang.erlang.«rem/2», hmul_mod]
      """

    law always_positive_max1_eval_sound(expr),
      requires: is_integer(expr),
      ensures:
        (
          node = %SymDim.Max1{expr: expr}
          SymDim.eval(node, {}) >= 1 and SymDim.always_positive?(node) == true
        ),
      proof: ~LEAN"""
      cases expr <;> simp [«always_positive_max1_eval_sound:requires/1»] at requires
      rename_i x
      let m := Lynx.Term.map
        [(Lynx.Term.atom "__struct__", Lynx.Term.atom "Elixir.DarkFlameMaster.SymDim.Max1"),
         (Lynx.Term.atom "expr", Lynx.Term.integer x)]
      have h1 : Lynx.Term.getMapKeys [Lynx.Term.atom "__struct__"] m =
        [Lynx.Term.atom "Elixir.DarkFlameMaster.SymDim.Max1"] := rfl
      have h2 : Lynx.Term.getMapKeys [Lynx.Term.atom "__struct__", Lynx.Term.atom "terms"] m = [] := rfl
      have h3 : Lynx.Term.getMapKeys [Lynx.Term.atom "__struct__", Lynx.Term.atom "den", Lynx.Term.atom "mode", Lynx.Term.atom "num"] m = [] := rfl
      have h4 : Lynx.Term.getMapKeys [Lynx.Term.atom "__struct__", Lynx.Term.atom "expr"] m =
        [Lynx.Term.atom "Elixir.DarkFlameMaster.SymDim.Max1", Lynx.Term.integer x] := rfl
      refine ⟨2, fun depth hdepth => ?_⟩
      cases depth with
      | zero => omega
      | succ d1 =>
        cases d1 with
        | zero => omega
        | succ d2 =>
          have hpos : Elixir.DarkFlameMaster.SymDim.«always_positive?/1»
              (Lynx.Dispatcher.ofTable Erlang.program.fun_table (d2 + 2)) m =
              Except.ok Lynx.Term.true := by
            rw [Elixir.DarkFlameMaster.SymDim.«always_positive?/1».eq_def, Lynx.Dispatcher.ofTable]
            simp [Lynx.Dispatcher.step, h1]
          have heval_inner :
              Elixir.DarkFlameMaster.SymDim.«eval/2»
                (Lynx.Dispatcher.ofTable Erlang.program.fun_table (d2 + 1))
                (Lynx.Term.integer x) (Lynx.Term.tuple #[]) = Except.ok (Lynx.Term.integer x) := by
            rw [Elixir.DarkFlameMaster.SymDim.«eval/2».eq_def]
            simp [Lynx.Dispatcher.ofTable, Lynx.Dispatcher.step]
          have heval_outer :
              Elixir.DarkFlameMaster.SymDim.«eval/2»
                (Lynx.Dispatcher.ofTable Erlang.program.fun_table (d2 + 2))
                m (Lynx.Term.tuple #[]) = Except.ok (Lynx.Term.integer (max x 1)) := by
            rw [Elixir.DarkFlameMaster.SymDim.«eval/2».eq_def, Lynx.Dispatcher.ofTable]
            simp [Lynx.Dispatcher.step, h2, h3, h4, heval_inner]
          simp only [Lynx.apply, «always_positive_max1_eval_sound:ensures/1», pure_bind]
          change Lynx.Except.andAlso
            (do
              let _2 ← Elixir.DarkFlameMaster.SymDim.«eval/2»
                (Lynx.Dispatcher.ofTable Erlang.program.fun_table (d2 + 2)) m (Lynx.Term.tuple #[])
              Erlang.erlang.«>=/2» _2 (Lynx.Term.integer 1))
            (do
              let _3 ← Elixir.DarkFlameMaster.SymDim.«always_positive?/1»
                (Lynx.Dispatcher.ofTable Erlang.program.fun_table (d2 + 2)) m
              Erlang.erlang.«==/2» _3 Lynx.Term.true) = Except.ok Lynx.Term.true
          simp [hpos, heval_outer]
          omega
      """
  end
end
