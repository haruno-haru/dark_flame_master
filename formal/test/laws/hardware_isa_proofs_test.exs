defmodule DarkFlameMasterFormal.HardwareIsaProofsTest do
  use ExUnit.Case, async: true
  use Lynx.Case

  alias DarkFlameMaster.Hardware

  laws "Hardware ISA feature safety invariants" do
    cutoff &ArgumentError.exception/1
    cutoff &String.Chars.to_string/1
    cutoff IO
    cutoff Inspect.Algebra
    cutoff Range
    cutoff_impls Enumerable, except: [List, Map]

    law empty_requirements_always_ok(topo),
      requires: is_map(topo),
      ensures: Hardware.check_cpu_features_against_topology([], topo) == :ok,
      proof: ~LEAN"""
      refine ⟨0, fun depth _ => ?_⟩
      simp [Lynx.apply, «empty_requirements_always_ok:ensures/1»,
            Elixir.DarkFlameMaster.Hardware.«check_cpu_features_against_topology/2»]
      """

    law beam_fallback_always_ok(req, features),
      requires: is_list(req) and is_list(features),
      ensures:
        Hardware.check_cpu_features_against_topology(
          req,
          %{probe: %{method: :beam}, isa: %{features: features}}
        ) == :ok,
      proof: ~LEAN"""
      cases req <;> simp [«beam_fallback_always_ok:requires/2»] at requires
      · refine ⟨0, fun depth _ => ?_⟩
        simp [Lynx.apply, «beam_fallback_always_ok:ensures/2»,
              Elixir.DarkFlameMaster.Hardware.«check_cpu_features_against_topology/2»]
      · rename_i head tail
        cases features <;> simp at requires
        all_goals
          refine ⟨0, fun depth _ => ?_⟩
          simp [Lynx.apply, «beam_fallback_always_ok:ensures/2»,
                Elixir.DarkFlameMaster.Hardware.«check_cpu_features_against_topology/2»,
                Elixir.Map.«get/2», Elixir.Map.«get/3», Lynx.Term.getMapKeys]
      """

    law missing_required_feature_rejected(req, host),
      requires:
        Hardware.valid_feature_atom?(req) and
          Hardware.valid_feature_atom?(host) and
          req != host,
      ensures:
        Hardware.check_cpu_features_against_topology(
          [req],
          %{probe: %{method: :nif}, isa: %{features: [host]}}
        ) == {:error, [req]},
      proof: ~LEAN"""
      simp [«missing_required_feature_rejected:requires/2»] at requires
      obtain ⟨⟨hvalid_req, hvalid_host⟩, hne_term⟩ := requires
      have hvalid_r : Elixir.DarkFlameMaster.Hardware.«valid_feature_atom?/1» req =
          Except.ok Lynx.Term.true := hvalid_req
      cases req <;> simp [Elixir.DarkFlameMaster.Hardware.«valid_feature_atom?/1»] at hvalid_req
      rename_i r
      cases host <;> simp [Elixir.DarkFlameMaster.Hardware.«valid_feature_atom?/1»] at hvalid_host
      rename_i h
      have hne : r ≠ h := by
        intro heq; subst heq
        simp [Erlang.erlang.«/=/2»] at hne_term
      refine ⟨0, fun depth _ => ?_⟩
      have hset : Elixir.MapSet.«new/1» (Lynx.Dispatcher.ofTable Erlang.program.fun_table depth)
          (Lynx.Term.list [Lynx.Term.atom h]) =
        Except.ok (Lynx.Term.map
          [(Lynx.Term.atom "__struct__", Lynx.Term.atom "Elixir.MapSet"),
           (Lynx.Term.atom "map", Lynx.Term.map [(Lynx.Term.atom h, Lynx.Term.nil)])]) := by
        simp [Elixir.MapSet.«new/1», Elixir.Enum.«to_list/1», Erlang.sets.«from_list/2»,
              Erlang.sets.«from_list/1», Lynx.Term.getMapKeys, Lynx.Term.list,
              Lynx.Term.properList?, Lynx.Term.mapPutAll, Lynx.Term.mapPut]
      have hnotmem : Elixir.MapSet.«member?/2»
          (Lynx.Term.map
            [(Lynx.Term.atom "__struct__", Lynx.Term.atom "Elixir.MapSet"),
             (Lynx.Term.atom "map", Lynx.Term.map [(Lynx.Term.atom h, Lynx.Term.nil)])])
          (Lynx.Term.atom r) = Except.ok (Lynx.Term.atom "false") := by
        simp [Elixir.MapSet.«member?/2», Lynx.Term.getMapKeys, Erlang.sets.«is_element/2»,
              Lynx.Term.mapLookup, hne]
      have hnif_ne_beam : Erlang.erlang.«==/2» (Lynx.Term.atom "nif") (Lynx.Term.atom "beam") =
          Except.ok (Lynx.Term.atom "false") := rfl
      have hhost_ne_nil : Erlang.erlang.«==/2» (Lynx.Term.list [Lynx.Term.atom h]) Lynx.Term.nil =
          Except.ok (Lynx.Term.atom "false") := by
        simp [Erlang.erlang.«==/2», Lynx.Term.list]
      have hsort_one : Erlang.lists.«sort/1» (Lynx.Term.cons (Lynx.Term.atom r) Lynx.Term.nil) =
          Except.ok (Lynx.Term.cons (Lynx.Term.atom r) Lynx.Term.nil) := rfl
      have hmiss_ne_nil : Erlang.erlang.«==/2» (Lynx.Term.cons (Lynx.Term.atom r) Lynx.Term.nil) Lynx.Term.nil =
          Except.ok (Lynx.Term.atom "false") := by
        simp [Erlang.erlang.«==/2»]
      simp [Lynx.apply, «missing_required_feature_rejected:ensures/2»,
            Elixir.DarkFlameMaster.Hardware.«check_cpu_features_against_topology/2»,
            Elixir.Map.«get/2», Elixir.Map.«get/3», Lynx.Term.getMapKeys,
            hnif_ne_beam, hhost_ne_nil, hset,
            Elixir.Enum.«filter/2», Elixir.Enum.«filter_list/2»,
            Erlang.program.«Elixir.DarkFlameMaster.Hardware:valid_feature_atom?/1».pure,
            hvalid_r,
            Elixir.Enum.«reject/2», Elixir.Enum.«reject_list/2»,
            Erlang.program.«Elixir.DarkFlameMaster.Hardware:-check_cpu_features_against_topology/2-fun-0-/1».pure,
            Elixir.DarkFlameMaster.Hardware.«-check_cpu_features_against_topology/2-fun-0-/2»,
            hnotmem,
            Elixir.Enum.«uniq/1», Elixir.Enum.«uniq_by/2», Elixir.Enum.«uniq_list/3»,
            Erlang.program.«Elixir.Enum:-uniq/1-fun-0-/1».pure,
            Elixir.Enum.«-uniq/1-fun-0-/1», Erlang.maps.«put/3»,
            Elixir.Enum.«sort/1», hsort_one, hmiss_ne_nil]
      """

    law present_required_feature_accepted(feat),
      requires: Hardware.valid_feature_atom?(feat),
      ensures:
        Hardware.check_cpu_features_against_topology(
          [feat],
          %{probe: %{method: :nif}, isa: %{features: [feat]}}
        ) == :ok,
      proof: ~LEAN"""
      simp only [«present_required_feature_accepted:requires/1»] at requires
      have hvalid : Elixir.DarkFlameMaster.Hardware.«valid_feature_atom?/1» feat =
          Except.ok Lynx.Term.true := requires
      cases feat <;> simp [Elixir.DarkFlameMaster.Hardware.«valid_feature_atom?/1»] at requires
      rename_i f
      refine ⟨0, fun depth _ => ?_⟩
      have hset : Elixir.MapSet.«new/1» (Lynx.Dispatcher.ofTable Erlang.program.fun_table depth)
          (Lynx.Term.list [Lynx.Term.atom f]) =
        Except.ok (Lynx.Term.map
          [(Lynx.Term.atom "__struct__", Lynx.Term.atom "Elixir.MapSet"),
           (Lynx.Term.atom "map", Lynx.Term.map [(Lynx.Term.atom f, Lynx.Term.nil)])]) := by
        simp [Elixir.MapSet.«new/1», Elixir.Enum.«to_list/1», Erlang.sets.«from_list/2»,
              Erlang.sets.«from_list/1», Lynx.Term.getMapKeys, Lynx.Term.list,
              Lynx.Term.properList?, Lynx.Term.mapPutAll, Lynx.Term.mapPut]
      have hmem : Elixir.MapSet.«member?/2»
          (Lynx.Term.map
            [(Lynx.Term.atom "__struct__", Lynx.Term.atom "Elixir.MapSet"),
             (Lynx.Term.atom "map", Lynx.Term.map [(Lynx.Term.atom f, Lynx.Term.nil)])])
          (Lynx.Term.atom f) = Except.ok (Lynx.Term.atom "true") := by
        simp [Elixir.MapSet.«member?/2», Lynx.Term.getMapKeys, Erlang.sets.«is_element/2»,
              Lynx.Term.mapLookup]
      have hnif_ne_beam : Erlang.erlang.«==/2» (Lynx.Term.atom "nif") (Lynx.Term.atom "beam") =
          Except.ok (Lynx.Term.atom "false") := rfl
      have hhost_ne_nil : Erlang.erlang.«==/2» (Lynx.Term.list [Lynx.Term.atom f]) Lynx.Term.nil =
          Except.ok (Lynx.Term.atom "false") := by
        simp [Erlang.erlang.«==/2», Lynx.Term.list]
      have hsort_nil : Erlang.lists.«sort/1» Lynx.Term.nil = Except.ok Lynx.Term.nil := rfl
      simp [Lynx.apply, «present_required_feature_accepted:ensures/1»,
            Elixir.DarkFlameMaster.Hardware.«check_cpu_features_against_topology/2»,
            Elixir.Map.«get/2», Elixir.Map.«get/3», Lynx.Term.getMapKeys,
            hnif_ne_beam, hhost_ne_nil, hset,
            Elixir.Enum.«filter/2», Elixir.Enum.«filter_list/2»,
            Erlang.program.«Elixir.DarkFlameMaster.Hardware:valid_feature_atom?/1».pure,
            hvalid,
            Elixir.Enum.«reject/2», Elixir.Enum.«reject_list/2»,
            Erlang.program.«Elixir.DarkFlameMaster.Hardware:-check_cpu_features_against_topology/2-fun-0-/1».pure,
            Elixir.DarkFlameMaster.Hardware.«-check_cpu_features_against_topology/2-fun-0-/2»,
            hmem,
            Elixir.Enum.«uniq/1», Elixir.Enum.«uniq_by/2», Elixir.Enum.«uniq_list/3»,
            Elixir.Enum.«sort/1», hsort_nil]
      """
  end
end
