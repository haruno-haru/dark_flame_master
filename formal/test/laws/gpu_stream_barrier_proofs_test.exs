defmodule DarkFlameMasterFormal.GpuStreamBarrierProofsTest do
  use ExUnit.Case, async: true
  use Lynx.Case

  # =========================================================================
  # 1. Cross-stream Wait-For Graph (Callers -> Workers only)
  # =========================================================================

  @doc false
  def wait_edge?({:caller, c}, {:worker, w}) when is_integer(c) and is_integer(w), do: true
  def wait_edge?(_, _), do: false

  @doc false
  def valid_wait_path?([a, b]), do: wait_edge?(a, b)
  def valid_wait_path?([a, b | rest]), do: wait_edge?(a, b) and valid_wait_path?([b | rest])
  def valid_wait_path?(_), do: false

  @doc false
  def path_last([x]), do: x
  def path_last([_ | rest]), do: path_last(rest)

  # =========================================================================
  # 2. Mutex Lock-Order DAG (pool_lock -> retire_lock, queue_lock leaf)
  # =========================================================================

  @doc false
  def lock_rank(:stream_init_lock), do: 0
  def lock_rank(:pool_lock), do: 1
  def lock_rank(:retire_lock), do: 2
  def lock_rank(:queue_lock), do: 3
  def lock_rank(_), do: -1

  # Nested mutex acquisition edges permitted by DfmGpuDevice / DfmGpuStream:
  # stream_init_lock -> pool_lock / retire_lock, pool_lock -> retire_lock;
  # queue_lock is a strict leaf lock acquired alone (no incoming or outgoing nested edges).
  @doc false
  def lock_edge?(:stream_init_lock, :pool_lock), do: true
  def lock_edge?(:stream_init_lock, :retire_lock), do: true
  def lock_edge?(:pool_lock, :retire_lock), do: true
  def lock_edge?(_, _), do: false

  @doc false
  def valid_lock_chain?([a, b]), do: lock_edge?(a, b)

  def valid_lock_chain?([a, b | rest]),
    do: lock_edge?(a, b) and valid_lock_chain?([b | rest])

  def valid_lock_chain?(_), do: false

  # =========================================================================
  # 3. Cross-stream RAW + WAR/WAW Donation Causal Barriers
  # =========================================================================

  @doc false
  def needs_raw_sync?(writer_stream, writer_seq, target_stream, completed_w)
      when is_integer(writer_stream) and is_integer(writer_seq) and
             is_integer(target_stream) and is_integer(completed_w) do
    writer_stream >= 0 and writer_stream != target_stream and writer_seq > completed_w
  end

  @doc false
  def apply_sync_to_seq(completed_w, target_seq)
      when is_integer(completed_w) and is_integer(target_seq) do
    if completed_w >= target_seq, do: completed_w, else: target_seq
  end

  # Models donation WAR/WAW cross-stream hazard check across streams idx..ns-1:
  # any stream t != target_stream with used_seq[t] > 0 and completed_seq[t] < used_seq[t].
  @doc false
  def needs_war_waw_sync?([], [], _idx, _target), do: false

  def needs_war_waw_sync?([u | us], [c | cs], idx, target)
      when is_integer(u) and is_integer(c) and is_integer(idx) and is_integer(target) do
    (idx != target and u > 0 and c < u) or needs_war_waw_sync?(us, cs, idx + 1, target)
  end

  def needs_war_waw_sync?(_, _, _, _), do: false

  # Models concurrent sync_causal_pairs advancing completed_seq[t] >= used_seq[t] for all t != target.
  @doc false
  def apply_sync_pairs([], [], _idx, _target), do: []

  def apply_sync_pairs([u | us], [c | cs], idx, target)
      when is_integer(u) and is_integer(c) and is_integer(idx) and is_integer(target) do
    next_c = if idx != target and u > 0 and c < u, do: u, else: c
    [next_c | apply_sync_pairs(us, cs, idx + 1, target)]
  end

  def apply_sync_pairs(_, _, _, _), do: []

  # =========================================================================
  # 4. Vector-Clock Recycling & Shared Device-Wide Retired-List Liveness
  # =========================================================================

  @doc false
  def all_streams_completed?([], []), do: true

  def all_streams_completed?([u | us], [c | cs]) when is_integer(u) and is_integer(c) do
    c >= u and all_streams_completed?(us, cs)
  end

  def all_streams_completed?(_, _), do: false

  @doc false
  def any_stream_inflight?([], []), do: false

  def any_stream_inflight?([u | us], [c | cs]) when is_integer(u) and is_integer(c) do
    c < u or any_stream_inflight?(us, cs)
  end

  def any_stream_inflight?(_, _), do: false

  @doc false
  def all_streams_monotonic?([], []), do: true

  def all_streams_monotonic?([c2 | cs2], [c1 | cs1]) when is_integer(c2) and is_integer(c1) do
    c2 >= c1 and all_streams_monotonic?(cs2, cs1)
  end

  def all_streams_monotonic?(_, _), do: false

  # Models all_other_streams_completed(d, drainer_id, b) across streams idx..ns-1.
  @doc false
  def all_other_streams_completed?([], [], _idx, _drainer), do: true

  def all_other_streams_completed?([u | us], [c | cs], idx, drainer)
      when is_integer(u) and is_integer(c) and is_integer(idx) and is_integer(drainer) do
    (idx == drainer or c >= u) and all_other_streams_completed?(us, cs, idx + 1, drainer)
  end

  def all_other_streams_completed?(_, _, _, _), do: false

  @doc false
  def other_stream_inflight?([], [], _idx, _drainer), do: false

  def other_stream_inflight?([u | us], [c | cs], idx, drainer)
      when is_integer(u) and is_integer(c) and is_integer(idx) and is_integer(drainer) do
    (idx != drainer and c < u) or other_stream_inflight?(us, cs, idx + 1, drainer)
  end

  def other_stream_inflight?(_, _, _, _), do: false

  # Models drain_retired_stream_ex's 3-way partition for an entry:
  # - :recycled if all streams completed
  # - {:local_pending, drainer} if ONLY drainer is incomplete
  # - :requeued_shared if at least one OTHER stream t != drainer is still incomplete
  @doc false
  def drain_retired_action(drainer, used_seqs, completed_seqs) when is_integer(drainer) do
    case all_streams_completed?(used_seqs, completed_seqs) do
      true ->
        :recycled

      false ->
        case all_other_streams_completed?(used_seqs, completed_seqs, 0, drainer) do
          true -> {:local_pending, drainer}
          false -> :requeued_shared
        end
    end
  end

  laws "GPU stream lock-order DAG, causal barriers, and shared retired-list liveness" do
    cutoff &ArgumentError.exception/1
    cutoff &ArithmeticError.exception/1
    cutoff &String.Chars.to_string/1
    cutoff IO
    cutoff Inspect.Algebra
    cutoff Range
    cutoff_impls Enumerable, except: [List, Map]

    law worker_never_waits_on_any_entity(s, target),
      requires: is_integer(s),
      ensures:
        DarkFlameMasterFormal.GpuStreamBarrierProofsTest.wait_edge?({:worker, s}, target) == false,
      proof: ~LEAN"""
      cases s <;> simp [«worker_never_waits_on_any_entity:requires/2»] at requires
      simp [«worker_never_waits_on_any_entity:ensures/2»,
            Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«wait_edge?/2»]
      """

    law wait_graph_has_no_cycle_of_any_length(head, tail),
      requires: DarkFlameMasterFormal.GpuStreamBarrierProofsTest.valid_wait_path?([head | tail]),
      ensures: DarkFlameMasterFormal.GpuStreamBarrierProofsTest.path_last([head | tail]) !== head,
      proof: ~LEAN"""
      have h_edge : ∀ x y,
          Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«wait_edge?/2» x y =
            Except.ok (Lynx.Term.atom "true") →
          (∃ c : Int, x = Lynx.Term.tuple #[Lynx.Term.atom "caller", Lynx.Term.integer c]) ∧
          (∃ w : Int, y = Lynx.Term.tuple #[Lynx.Term.atom "worker", Lynx.Term.integer w]) := by
        intro x y h
        unfold Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«wait_edge?/2» at h
        cases x with
        | tuple ex =>
          cases y with
          | tuple ey =>
            rcases ex with ⟨lx⟩
            rcases ey with ⟨ly⟩
            rcases lx with _ | ⟨x0, _ | ⟨x1, _ | _⟩⟩
            · simp at h
            · simp at h
            · rcases ly with _ | ⟨y0, _ | ⟨y1, _ | _⟩⟩
              · simp at h
              · simp at h
              · cases x0 with
                | atom tx =>
                  by_cases htx : tx = "caller"
                  · subst htx
                    cases y0 with
                    | atom ty =>
                      by_cases hty : ty = "worker"
                      · subst hty
                        cases x1 with
                        | integer ci =>
                          cases y1 with
                          | integer wi =>
                            exact ⟨⟨ci, rfl⟩, ⟨wi, rfl⟩⟩
                          | _ => simp [Lynx.Except.andAlso] at h
                        | _ => simp [Lynx.Except.andAlso] at h
                      · simp [hty] at h
                    | _ => simp at h
                  · simp [htx] at h
                | _ => simp at h
              · simp at h
            · simp at h
          | _ => simp at h
        | _ => simp at h

      unfold «wait_graph_has_no_cycle_of_any_length:requires/2» at requires
      cases tail with
      | cons b rest =>
        cases rest with
        | nil =>
          have heb : Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«wait_edge?/2» head b =
              Except.ok (Lynx.Term.atom "true") := by
            simpa [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«valid_wait_path?/1»] using requires
          obtain ⟨⟨c, rfl⟩, ⟨w, rfl⟩⟩ := h_edge head b heb
          have hwc : compare "worker" "caller" = Ordering.gt := by decide
          simp [«wait_graph_has_no_cycle_of_any_length:ensures/2»,
                Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«path_last/1»,
                Erlang.erlang.«=/=/2»,
                Lynx.Term.compareExact_tuple, List.compareLex, hwc]
        | cons c rest2 =>
          unfold Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«valid_wait_path?/1» at requires
          cases h1 : Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«wait_edge?/2» head b with
          | error e => simp [h1] at requires
          | ok v1 =>
            cases v1 with
            | atom a1 =>
              by_cases ha1 : a1 = "true"
              · subst ha1
                obtain ⟨_, ⟨w, rfl⟩⟩ := h_edge head b h1
                have h2 : Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«valid_wait_path?/1»
                    (Lynx.Term.cons (Lynx.Term.tuple #[Lynx.Term.atom "worker", Lynx.Term.integer w])
                      (Lynx.Term.cons c rest2)) = Except.ok (Lynx.Term.atom "true") := by
                  simpa [h1] using requires
                cases rest2 <;>
                  simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«valid_wait_path?/1»,
                        Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«wait_edge?/2»] at h2
              · by_cases hf : a1 = "false"
                · subst hf; simp [h1] at requires
                · simp [h1, ha1] at requires
            | _ => simp [h1] at requires
        | _ =>
          simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«valid_wait_path?/1»] at requires
      | _ =>
        simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«valid_wait_path?/1»] at requires
      """

    law lock_order_never_reverses(a, b),
      requires: DarkFlameMasterFormal.GpuStreamBarrierProofsTest.lock_edge?(a, b),
      ensures: DarkFlameMasterFormal.GpuStreamBarrierProofsTest.lock_edge?(b, a) == false,
      proof: ~LEAN"""
      unfold «lock_order_never_reverses:requires/2» at requires
      unfold Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«lock_edge?/2» at requires
      cases a with
      | atom sa =>
        by_cases h1 : sa = "stream_init_lock"
        · subst h1
          cases b with
          | atom sb =>
            by_cases hb1 : sb = "pool_lock"
            · subst hb1
              simp [«lock_order_never_reverses:ensures/2»,
                    Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«lock_edge?/2»]
            · by_cases hb2 : sb = "retire_lock"
              · subst hb2
                simp [«lock_order_never_reverses:ensures/2»,
                      Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«lock_edge?/2»]
              · simp [hb1, hb2] at requires
          | _ => simp at requires
        · by_cases h2 : sa = "pool_lock"
          · subst h2
            cases b with
            | atom sb =>
              by_cases hb2 : sb = "retire_lock"
              · subst hb2
                simp [«lock_order_never_reverses:ensures/2»,
                      Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«lock_edge?/2»]
              · simp [hb2] at requires
            | _ => simp at requires
          · simp [h1, h2] at requires
      | _ => simp at requires
      """

    law queue_lock_is_strict_leaf(other),
      requires: true,
      ensures:
        DarkFlameMasterFormal.GpuStreamBarrierProofsTest.lock_edge?(:queue_lock, other) == false and
          DarkFlameMasterFormal.GpuStreamBarrierProofsTest.lock_edge?(other, :queue_lock) == false,
      proof: ~LEAN"""
      cases other with
      | atom a =>
        by_cases h1 : a = "stream_init_lock"
        · subst h1
          simp [«queue_lock_is_strict_leaf:ensures/1»,
                Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«lock_edge?/2»]
        · by_cases h2 : a = "pool_lock"
          · subst h2
            simp [«queue_lock_is_strict_leaf:ensures/1»,
                  Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«lock_edge?/2»]
          · simp [«queue_lock_is_strict_leaf:ensures/1»,
                  Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«lock_edge?/2», h1, h2]
      | _ =>
        simp [«queue_lock_is_strict_leaf:ensures/1»,
              Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«lock_edge?/2»]
      """

    law lock_order_dag_acyclic_for_arbitrary_chains(head, tail),
      requires: DarkFlameMasterFormal.GpuStreamBarrierProofsTest.valid_lock_chain?([head | tail]),
      ensures:
        DarkFlameMasterFormal.GpuStreamBarrierProofsTest.lock_rank(
          DarkFlameMasterFormal.GpuStreamBarrierProofsTest.path_last([head | tail])
        ) > DarkFlameMasterFormal.GpuStreamBarrierProofsTest.lock_rank(head) and
          DarkFlameMasterFormal.GpuStreamBarrierProofsTest.path_last([head | tail]) !== head,
      proof: ~LEAN"""
      have h_edge_rank : ∀ a b,
          Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«lock_edge?/2» a b =
            Except.ok (Lynx.Term.atom "true") →
          ∃ ra rb : Int,
            (a = Lynx.Term.atom "stream_init_lock" ∨ a = Lynx.Term.atom "pool_lock") ∧
            (b = Lynx.Term.atom "pool_lock" ∨ b = Lynx.Term.atom "retire_lock") ∧
            Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«lock_rank/1» a =
              Except.ok (Lynx.Term.integer ra) ∧
            Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«lock_rank/1» b =
              Except.ok (Lynx.Term.integer rb) ∧
            ra < rb := by
        intro a b h
        unfold Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«lock_edge?/2» at h
        cases a with
        | atom sa =>
          by_cases h1 : sa = "stream_init_lock"
          · subst h1
            cases b with
            | atom sb =>
              by_cases hb1 : sb = "pool_lock"
              · subst hb1
                exact ⟨0, 1, Or.inl rfl, Or.inl rfl, rfl, rfl, by omega⟩
              · by_cases hb2 : sb = "retire_lock"
                · subst hb2
                  exact ⟨0, 2, Or.inl rfl, Or.inr rfl, rfl, rfl, by omega⟩
                · simp [hb1, hb2] at h
            | _ => simp at h
          · by_cases h2 : sa = "pool_lock"
            · subst h2
              cases b with
              | atom sb =>
                by_cases hb2 : sb = "retire_lock"
                · subst hb2
                  exact ⟨1, 2, Or.inr rfl, Or.inr rfl, rfl, rfl, by omega⟩
                · simp [hb2] at h
              | _ => simp at h
            · simp [h1, h2] at h
        | _ => simp at h

      have h_chain : ∀ t h0,
          Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«valid_lock_chain?/1»
            (Lynx.Term.cons h0 t) = Except.ok (Lynx.Term.atom "true") →
          ∃ last r0 rlast,
            (h0 = Lynx.Term.atom "stream_init_lock" ∨ h0 = Lynx.Term.atom "pool_lock") ∧
            (last = Lynx.Term.atom "pool_lock" ∨ last = Lynx.Term.atom "retire_lock") ∧
            Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«path_last/1»
              (Lynx.Term.cons h0 t) = Except.ok last ∧
            Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«lock_rank/1» h0 =
              Except.ok (Lynx.Term.integer r0) ∧
            Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«lock_rank/1» last =
              Except.ok (Lynx.Term.integer rlast) ∧
            r0 < rlast := by
        intro t
        induction t with
        | cons b rest _ih_b ih_rest =>
          intro h0 hvalid
          cases rest with
          | nil =>
            have heb : Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«lock_edge?/2» h0 b =
                Except.ok (Lynx.Term.atom "true") := by
              simpa [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«valid_lock_chain?/1»] using hvalid
            obtain ⟨r0, rb, hh0, hb, hr0, hrb, hlt⟩ := h_edge_rank h0 b heb
            refine ⟨b, r0, rb, hh0, hb, ?_, hr0, hrb, hlt⟩
            simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«path_last/1»]
          | cons c rest2 =>
            unfold Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«valid_lock_chain?/1» at hvalid
            cases h1 : Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«lock_edge?/2» h0 b with
            | error e => simp [h1] at hvalid
            | ok v1 =>
              cases v1 with
              | atom a1 =>
                by_cases ha1 : a1 = "true"
                · subst ha1
                  have h2 : Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«valid_lock_chain?/1»
                      (Lynx.Term.cons b (Lynx.Term.cons c rest2)) = Except.ok (Lynx.Term.atom "true") := by
                    simpa [h1] using hvalid
                  obtain ⟨r0, rb, hh0, _hb, hr0, hrb, hlt1⟩ := h_edge_rank h0 b h1
                  obtain ⟨last, rb', rlast, _hb', hlast_k, hlast, hrb', hrlast, hlt2⟩ := ih_rest b h2
                  have hreq : rb = rb' := by
                    have htmp := hrb.symm.trans hrb'
                    injection htmp with htmp2
                    injection htmp2
                  subst hreq
                  refine ⟨last, r0, rlast, hh0, hlast_k, ?_, hr0, hrlast, by omega⟩
                  simpa [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«path_last/1»] using hlast
                · by_cases hf : a1 = "false"
                  · subst hf; simp [h1] at hvalid
                  · simp [h1, ha1] at hvalid
              | _ => simp [h1] at hvalid
          | _ =>
            simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«valid_lock_chain?/1»] at hvalid
        | _ =>
          intro h0 hvalid
          simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«valid_lock_chain?/1»] at hvalid

      have hreq : Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«valid_lock_chain?/1»
          (Lynx.Term.cons head tail) = Except.ok (Lynx.Term.atom "true") := by
        simpa [«lock_order_dag_acyclic_for_arbitrary_chains:requires/2»] using requires
      obtain ⟨last, r0, rlast, hh0, hlast_k, hlast, hr0, hrlast, hlt⟩ := h_chain tail head hreq
      have hneq_eval : Erlang.erlang.«=/=/2» last head = Except.ok (Lynx.Term.atom "true") := by
        rcases hh0 with rfl | rfl <;> rcases hlast_k with rfl | rfl
        · rfl
        · rfl
        · exfalso
          have htmp := hr0.symm.trans hrlast
          injection htmp with htmp2
          injection htmp2 with htmp3
          omega
        · rfl
      simp [«lock_order_dag_acyclic_for_arbitrary_chains:ensures/2»,
            hlast, hr0, hrlast, hlt, hneq_eval]
      """

    law sync_to_seq_clears_raw_hazard(writer_stream, writer_seq, target_stream, completed_w),
      requires:
        is_integer(writer_stream) and is_integer(writer_seq) and
          is_integer(target_stream) and is_integer(completed_w) and
          writer_stream >= 0 and writer_stream != target_stream,
      ensures:
        (
          next_c =
            DarkFlameMasterFormal.GpuStreamBarrierProofsTest.apply_sync_to_seq(
              completed_w,
              writer_seq
            )

          DarkFlameMasterFormal.GpuStreamBarrierProofsTest.needs_raw_sync?(
            writer_stream,
            writer_seq,
            target_stream,
            next_c
          ) == false and next_c >= completed_w
        ),
      proof: ~LEAN"""
      cases writer_stream <;> simp [«sync_to_seq_clears_raw_hazard:requires/4»] at requires
      rename_i ws
      cases writer_seq <;> simp at requires
      rename_i wseq
      cases target_stream <;> simp at requires
      rename_i ts
      cases completed_w <;> simp at requires
      rename_i cw
      have hws_ge : 0 ≤ ws := by by_cases h : 0 ≤ ws <;> simp [h] at requires <;> exact h
      have hne : ws ≠ ts := by intro h; subst h; simp at requires
      by_cases hle : wseq ≤ cw
      · have hnotgt : ¬ (cw < wseq) := by omega
        simp [«sync_to_seq_clears_raw_hazard:ensures/4»,
              Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«apply_sync_to_seq/2»,
              Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«needs_raw_sync?/4»,
              Lynx.Except.andAlso, hle, hws_ge, hne, hnotgt]
      · have hlt : cw < wseq := by omega
        have hnotge : ¬ (wseq ≤ cw) := by omega
        have hcw_le : cw ≤ wseq := by omega
        simp [«sync_to_seq_clears_raw_hazard:ensures/4»,
              Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«apply_sync_to_seq/2»,
              Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«needs_raw_sync?/4»,
              Lynx.Except.andAlso, hnotge, hws_ge, hne, hcw_le]
      """

    law sync_pairs_clears_war_waw_hazards(used_seqs, completed_seqs, start_idx, target_stream),
      requires:
        is_integer(start_idx) and is_integer(target_stream) and
          DarkFlameMasterFormal.GpuStreamBarrierProofsTest.all_streams_monotonic?(
            completed_seqs,
            completed_seqs
          ),
      ensures:
        (
          next_cs =
            DarkFlameMasterFormal.GpuStreamBarrierProofsTest.apply_sync_pairs(
              used_seqs,
              completed_seqs,
              start_idx,
              target_stream
            )

          DarkFlameMasterFormal.GpuStreamBarrierProofsTest.needs_war_waw_sync?(
            used_seqs,
            next_cs,
            start_idx,
            target_stream
          ) == false
        ),
      proof: ~LEAN"""
      have h_main : ∀ us cs (idx tgt : Int),
          ∃ ncs,
            Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«apply_sync_pairs/4»
              us cs (Lynx.Term.integer idx) (Lynx.Term.integer tgt) = Except.ok ncs ∧
            Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«needs_war_waw_sync?/4»
              us ncs (Lynx.Term.integer idx) (Lynx.Term.integer tgt) =
                Except.ok (Lynx.Term.atom "false") := by
        intro us
        induction us with
        | nil =>
          intro cs idx tgt
          cases cs with
          | nil =>
            refine ⟨Lynx.Term.nil, rfl, rfl⟩
          | _ =>
            refine ⟨Lynx.Term.nil, ?_, ?_⟩ <;>
              simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«apply_sync_pairs/4»,
                    Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«needs_war_waw_sync?/4»]
        | cons u ut _ih_u ih =>
          intro cs idx tgt
          cases cs with
          | cons c ct =>
            cases u with
            | integer ui =>
              cases c with
              | integer ci =>
                obtain ⟨nct, happly_t, hneeds_t⟩ := ih ct (idx + 1) tgt
                by_cases hne : idx ≠ tgt
                · by_cases hpos : 0 < ui
                  · by_cases hlt : ci < ui
                    · refine ⟨Lynx.Term.cons (Lynx.Term.integer ui) nct, ?_, ?_⟩
                      · simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«apply_sync_pairs/4»,
                              Lynx.Except.andAlso, hne, hpos, hlt, happly_t]
                      · simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«needs_war_waw_sync?/4»,
                              Lynx.Except.andAlso, hne, hpos, hneeds_t]
                    · refine ⟨Lynx.Term.cons (Lynx.Term.integer ci) nct, ?_, ?_⟩
                      · simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«apply_sync_pairs/4»,
                              Lynx.Except.andAlso, hne, hpos, hlt, happly_t]
                      · simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«needs_war_waw_sync?/4»,
                              Lynx.Except.andAlso, hne, hpos, hlt, hneeds_t]
                  · refine ⟨Lynx.Term.cons (Lynx.Term.integer ci) nct, ?_, ?_⟩
                    · simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«apply_sync_pairs/4»,
                            Lynx.Except.andAlso, hne, hpos, happly_t]
                    · simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«needs_war_waw_sync?/4»,
                            Lynx.Except.andAlso, hne, hpos, hneeds_t]
                · have heq : idx = tgt := Classical.not_not.mp hne
                  subst heq
                  refine ⟨Lynx.Term.cons (Lynx.Term.integer ci) nct, ?_, ?_⟩
                  · simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«apply_sync_pairs/4»,
                          Lynx.Except.andAlso, happly_t]
                  · simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«needs_war_waw_sync?/4»,
                          Lynx.Except.andAlso, hneeds_t]
              | _ =>
                refine ⟨Lynx.Term.nil, ?_, ?_⟩ <;>
                  simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«apply_sync_pairs/4»,
                        Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«needs_war_waw_sync?/4»]
            | _ =>
              refine ⟨Lynx.Term.nil, ?_, ?_⟩ <;>
                simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«apply_sync_pairs/4»,
                      Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«needs_war_waw_sync?/4»]
          | _ =>
            refine ⟨Lynx.Term.nil, ?_, ?_⟩ <;>
              simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«apply_sync_pairs/4»,
                    Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«needs_war_waw_sync?/4»]
        | _ =>
          intro cs idx tgt
          refine ⟨Lynx.Term.nil, ?_, ?_⟩ <;>
            simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«apply_sync_pairs/4»,
                  Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«needs_war_waw_sync?/4»]

      cases start_idx <;> simp [«sync_pairs_clears_war_waw_hazards:requires/4»] at requires
      rename_i idx
      cases target_stream <;> simp at requires
      rename_i tgt
      obtain ⟨ncs, happly, hneeds⟩ := h_main used_seqs completed_seqs idx tgt
      simp [«sync_pairs_clears_war_waw_hazards:ensures/4», happly, hneeds]
      """

    law inflight_stream_prevents_buffer_recycling(used_seqs, completed_seqs),
      requires:
        DarkFlameMasterFormal.GpuStreamBarrierProofsTest.any_stream_inflight?(
          used_seqs,
          completed_seqs
        ),
      ensures:
        DarkFlameMasterFormal.GpuStreamBarrierProofsTest.all_streams_completed?(
          used_seqs,
          completed_seqs
        ) == false,
      proof: ~LEAN"""
      have h_main : ∀ us cs,
          Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«any_stream_inflight?/2» us cs =
            Except.ok (Lynx.Term.atom "true") →
          Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«all_streams_completed?/2» us cs =
            Except.ok (Lynx.Term.atom "false") := by
        intro us
        induction us with
        | nil =>
          intro cs h
          cases cs <;>
            simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«any_stream_inflight?/2»] at h
        | cons u ut _ih_u ih =>
          intro cs h
          cases cs with
          | cons c ct =>
            unfold Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«any_stream_inflight?/2» at h
            cases u with
            | integer ui =>
              cases c with
              | integer ci =>
                by_cases hlt : ci < ui
                · have hnotge : ¬ (ui ≤ ci) := by omega
                  simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«all_streams_completed?/2»,
                        Lynx.Except.andAlso, hnotge]
                · have hge : ui ≤ ci := by omega
                  have htail : Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«any_stream_inflight?/2» ut ct =
                      Except.ok (Lynx.Term.atom "true") := by
                    simpa [hlt, Lynx.Except.andAlso] using h
                  have hfalse := ih ct htail
                  simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«all_streams_completed?/2»,
                        Lynx.Except.andAlso, hge, hfalse]
              | _ => simp [Lynx.Except.andAlso] at h
            | _ => simp [Lynx.Except.andAlso] at h
          | _ =>
            simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«any_stream_inflight?/2»] at h
        | _ =>
          intro cs h
          simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«any_stream_inflight?/2»] at h

      have hreq : Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«any_stream_inflight?/2»
          used_seqs completed_seqs = Except.ok (Lynx.Term.atom "true") := by
        simpa [«inflight_stream_prevents_buffer_recycling:requires/2»] using requires
      have hres := h_main used_seqs completed_seqs hreq
      simp [«inflight_stream_prevents_buffer_recycling:ensures/2», hres]
      """

    law completed_vector_clock_preserved_by_monotonic_progress(used_seqs, c1, c2),
      requires:
        DarkFlameMasterFormal.GpuStreamBarrierProofsTest.all_streams_completed?(used_seqs, c1) and
          DarkFlameMasterFormal.GpuStreamBarrierProofsTest.all_streams_monotonic?(c2, c1),
      ensures:
        DarkFlameMasterFormal.GpuStreamBarrierProofsTest.all_streams_completed?(used_seqs, c2) ==
          true,
      proof: ~LEAN"""
      have h_main : ∀ us cs1 cs2,
          Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«all_streams_completed?/2» us cs1 =
            Except.ok (Lynx.Term.atom "true") →
          Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«all_streams_monotonic?/2» cs2 cs1 =
            Except.ok (Lynx.Term.atom "true") →
          Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«all_streams_completed?/2» us cs2 =
            Except.ok (Lynx.Term.atom "true") := by
        intro us
        induction us with
        | nil =>
          intro cs1 cs2 h1 h2
          cases cs1 with
          | nil =>
            cases cs2 with
            | nil => rfl
            | _ =>
              simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«all_streams_monotonic?/2»] at h2
          | _ =>
            simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«all_streams_completed?/2»] at h1
        | cons u ut _ih_u ih =>
          intro cs1 cs2 h1 h2
          cases cs1 with
          | cons a atail =>
            cases cs2 with
            | cons b btail =>
              unfold Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«all_streams_completed?/2» at h1
              unfold Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«all_streams_monotonic?/2» at h2
              cases u with
              | integer ui =>
                cases a with
                | integer ai =>
                  cases b with
                  | integer bi =>
                    by_cases hua : ui ≤ ai
                    · by_cases hab : ai ≤ bi
                      · have hub : ui ≤ bi := by omega
                        have h1t : Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«all_streams_completed?/2» ut atail =
                            Except.ok (Lynx.Term.atom "true") := by
                          simpa [hua, Lynx.Except.andAlso] using h1
                        have h2t : Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«all_streams_monotonic?/2» btail atail =
                            Except.ok (Lynx.Term.atom "true") := by
                          simpa [hab, Lynx.Except.andAlso] using h2
                        have hres := ih atail btail h1t h2t
                        simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«all_streams_completed?/2»,
                              Lynx.Except.andAlso, hub, hres]
                      · simp [hab, Lynx.Except.andAlso] at h2
                    · simp [hua, Lynx.Except.andAlso] at h1
                  | _ => simp [Lynx.Except.andAlso] at h2
                | _ => simp [Lynx.Except.andAlso] at h1
              | _ => simp [Lynx.Except.andAlso] at h1
            | _ =>
              simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«all_streams_monotonic?/2»] at h2
          | _ =>
            simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«all_streams_completed?/2»] at h1
        | _ =>
          intro cs1 cs2 h1 _
          simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«all_streams_completed?/2»] at h1

      unfold «completed_vector_clock_preserved_by_monotonic_progress:requires/3» at requires
      cases h1 : Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«all_streams_completed?/2» used_seqs c1 with
      | error e => simp [h1] at requires
      | ok v1 =>
        cases v1 with
        | atom a1 =>
          by_cases ha1 : a1 = "true"
          · subst ha1
            have h2 : Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«all_streams_monotonic?/2» c2 c1 =
                Except.ok (Lynx.Term.atom "true") := by
              simpa [h1] using requires
            have hres := h_main used_seqs c1 c2 h1 h2
            simp [«completed_vector_clock_preserved_by_monotonic_progress:ensures/3», hres]
          · by_cases hf : a1 = "false"
            · subst hf; simp [h1] at requires
            · simp [h1, ha1] at requires
        | _ => simp [h1] at requires
      """

    law other_stream_inflight_forces_shared_requeue(drainer, used_seqs, completed_seqs),
      requires:
        is_integer(drainer) and
          DarkFlameMasterFormal.GpuStreamBarrierProofsTest.other_stream_inflight?(
            used_seqs,
            completed_seqs,
            0,
            drainer
          ),
      ensures:
        DarkFlameMasterFormal.GpuStreamBarrierProofsTest.drain_retired_action(
          drainer,
          used_seqs,
          completed_seqs
        ) == :requeued_shared,
      proof: ~LEAN"""
      have h_not_all : ∀ us cs (idx dr : Int),
          Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«other_stream_inflight?/4»
            us cs (Lynx.Term.integer idx) (Lynx.Term.integer dr) =
              Except.ok (Lynx.Term.atom "true") →
          Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«all_streams_completed?/2»
            us cs = Except.ok (Lynx.Term.atom "false") ∧
          Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«all_other_streams_completed?/4»
            us cs (Lynx.Term.integer idx) (Lynx.Term.integer dr) =
              Except.ok (Lynx.Term.atom "false") := by
        intro us
        induction us with
        | nil =>
          intro cs idx dr h
          cases cs <;>
            simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«other_stream_inflight?/4»] at h
        | cons u ut _ih_u ih =>
          intro cs idx dr h
          cases cs with
          | cons c ct =>
            unfold Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«other_stream_inflight?/4» at h
            cases u with
            | integer ui =>
              cases c with
              | integer ci =>
                by_cases hne : idx ≠ dr
                · by_cases hlt : ci < ui
                  · have hnotge : ¬ (ui ≤ ci) := by omega
                    constructor
                    · simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«all_streams_completed?/2»,
                            Lynx.Except.andAlso, hnotge]
                    · simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«all_other_streams_completed?/4»,
                            Lynx.Except.andAlso, hne, hnotge]
                  · have hge : ui ≤ ci := by omega
                    have htail : Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«other_stream_inflight?/4»
                        ut ct (Lynx.Term.integer (idx + 1)) (Lynx.Term.integer dr) =
                          Except.ok (Lynx.Term.atom "true") := by
                      simpa [hne, hlt, Lynx.Except.andAlso] using h
                    obtain ⟨hf1, hf2⟩ := ih ct (idx + 1) dr htail
                    constructor
                    · simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«all_streams_completed?/2»,
                            Lynx.Except.andAlso, hge, hf1]
                    · simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«all_other_streams_completed?/4»,
                            Lynx.Except.andAlso, hne, hge, hf2]
                · have heq : idx = dr := Classical.not_not.mp hne
                  subst heq
                  have htail : Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«other_stream_inflight?/4»
                      ut ct (Lynx.Term.integer (idx + 1)) (Lynx.Term.integer idx) =
                        Except.ok (Lynx.Term.atom "true") := by
                    simpa [Lynx.Except.andAlso] using h
                  obtain ⟨hf1, hf2⟩ := ih ct (idx + 1) idx htail
                  constructor
                  · by_cases hge : ui ≤ ci
                    · simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«all_streams_completed?/2»,
                            Lynx.Except.andAlso, hge, hf1]
                    · simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«all_streams_completed?/2»,
                            Lynx.Except.andAlso, hge]
                  · simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«all_other_streams_completed?/4»,
                          Lynx.Except.andAlso, hf2]
              | _ => simp [Lynx.Except.andAlso] at h
            | _ => simp [Lynx.Except.andAlso] at h
          | _ =>
            simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«other_stream_inflight?/4»] at h
        | _ =>
          intro cs idx dr h
          simp [Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«other_stream_inflight?/4»] at h

      cases drainer <;> simp [«other_stream_inflight_forces_shared_requeue:requires/3»] at requires
      rename_i dr
      obtain ⟨hf1, hf2⟩ := h_not_all used_seqs completed_seqs 0 dr requires
      simp [«other_stream_inflight_forces_shared_requeue:ensures/3»,
            Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«drain_retired_action/3»,
            hf1, hf2]
      """

    law shared_requeue_reclaimable_by_any_stream_on_completion(
          any_stream,
          used_seqs,
          completed_seqs
        ),
        requires:
          is_integer(any_stream) and
            DarkFlameMasterFormal.GpuStreamBarrierProofsTest.all_streams_completed?(
              used_seqs,
              completed_seqs
            ),
        ensures:
          DarkFlameMasterFormal.GpuStreamBarrierProofsTest.drain_retired_action(
            any_stream,
            used_seqs,
            completed_seqs
          ) == :recycled,
        proof: ~LEAN"""
        cases any_stream <;>
          simp [«shared_requeue_reclaimable_by_any_stream_on_completion:requires/3»] at requires
        simp [«shared_requeue_reclaimable_by_any_stream_on_completion:ensures/3»,
              Elixir.DarkFlameMasterFormal.GpuStreamBarrierProofsTest.«drain_retired_action/3»,
              requires]
        """
  end
end
