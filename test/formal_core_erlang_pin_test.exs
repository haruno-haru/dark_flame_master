defmodule DarkFlameMaster.FormalCoreErlangPinTest do
  use ExUnit.Case, async: true

  @moduletag :formal_pin

  # Pinned SHA-256 digests of source-location-stripped `:core_v1` Core Erlang ASTs
  # for every production function, closure, and intra-module transitive helper
  # referenced by the Lean 4 formal suites under `formal/test/laws/`. Any accidental
  # edit, move, delegation, or closure renumbering fails immediately before Lean
  # elaboration runs.
  @pinned_core_digests %{
    {DarkFlameMaster.Donation, {:eligible_input?, 4}} =>
      "7eb2a3d7935d56e1ddba0fa3d9796d23fa4d308af066e1dd7798a102a2ad6fbb",
    {DarkFlameMaster.Donation, {:positive_bytes?, 1}} =>
      "5e0f072bd9fdb1def89bee81e1912faaaad7807033976ec4b51b607d82841691",
    {DarkFlameMaster.Donation, {:liveness_safe?, 3}} =>
      "b84b3ddec23ddd9f0ceefe769420930dc8d36bb7ba3bdd246da480990747112c",
    {DarkFlameMaster.Donation, {:assign_donations, 1}} =>
      "9e4f9c57bcf76fd860ba561ecad9874b7ff84c2dacec5c4fa6ce7f68e2b1aaec",
    {DarkFlameMaster.Donation, {:injective_plan?, 1}} =>
      "ca65e189cdd395da6648e27ebf8cb00481640add1adaa71f0c4a41e7ae2d0e29",
    {DarkFlameMaster.Donation, {:resolve_alias_root, 2}} =>
      "64193c82ae2761eb327debf635226ded905133d4135671da9e8ca2a04e2c2c7c",
    {DarkFlameMaster.Donation, {:in_place_safe?, 5}} =>
      "860ac28059d45ac3d8cef6853ece6810a4a7966d218ebbf2fde83d78a84be1d6",
    {DarkFlameMaster.Donation, {:segment_input_donatable?, 7}} =>
      "992f5a3e3f6c15797f7e9b0e2da91629022da063a3f38af1596fa03b5a6e568a",
    {DarkFlameMaster.Donation, {:resolve_alias_root_fuel, 3}} =>
      "0d513f7d54470e6da019c71431a52187a0fc26e56d49eb5a34d75af4bc9e4acd",
    {DarkFlameMaster.Donation, {:assign_loop, 2}} =>
      "6da0131168a363bc85a754ca7dd80e35cf29c949c4eac3674460afde976c0acb",
    {DarkFlameMaster.Donation, {:pick_unused, 2}} =>
      "4b111a134f3f072b1b994bcd12fc907b3a8daa9fcb9609cfd37c8d88df01ada6",
    {DarkFlameMaster.Donation, {:injective_slots?, 2}} =>
      "f8d9a49841227e5363db081ce6fd9bc973530ebc812a61f40f68532debe37562",
    {DarkFlameMaster.Donation, {:in_place_safe_stage?, 5}} =>
      "163ea29bd67ebb7af113de6314cd23332449976740ef8ca3ceb903b940760648",
    {DarkFlameMaster.Donation, {:find_custom_in_place_pair, 3}} =>
      "a07da099f9308922bf29ebd712c356a78a535d3ffc762fed872c42bb8679cf7e",
    {DarkFlameMaster.Donation, {:fetch_list_at, 2}} =>
      "6fbee71768d6a8e7c8a154e38c23963f29389635828b1affa22a936527077e45",
    {DarkFlameMaster.Donation, {:no_other_input_aliases?, 5}} =>
      "33b0a91d7d813ef679b7b0f08e5b2d1726ddbf23e80a2484df108ac9e04cd27a",
    {DarkFlameMaster.Donation, {:no_node_aliases?, 3}} =>
      "f3d44a0998aaffda84dc8b5c7d73c4105fa0450a7c53ed712a10303a13d19aac",
    {DarkFlameMaster.BufferPlan, {:align_up, 2}} =>
      "80a84406cca6b3fc313d2c1474b621e73db8d25064e49cca45536f9d064aaf2a",
    {DarkFlameMaster.BufferPlan, {:overlaps?, 4}} =>
      "1b4579ba67801054ee5df4d468c7f53cca8134cef01af4d3657d17e8a80a9159",
    {DarkFlameMaster.BufferPlan, {:spans_disjoint?, 4}} =>
      "8dbd176c8a7ba182860284ed66afbc3d4a4de9c4411c3cad5113ab74587419d9",
    {DarkFlameMaster.BufferPlan, {:conflict_free?, 5}} =>
      "b9891f2c67e6dc44e9dff848a189692f5e0f15c4f401273bc696550fa80a79af",
    {DarkFlameMaster.BufferPlan, {:max_end, 1}} =>
      "1420a66040196177aa0f3f211c13bc0e21fc4dd8d0d8b180a5c119f0c6b765da",
    {DarkFlameMaster.BufferPlan, {:top_offset, 2}} =>
      "c19f2b63af1bfb1e44f5a2286c282c9d6f17c433aa0cef342bfd110d0cf5c4c2",
    {DarkFlameMaster.BufferPlan, {:valid_entry?, 2}} =>
      "8be4ffeb17a514ba4a413f7ed3b464fe60a790b067144e51e5373320bee4ed2b",
    {DarkFlameMaster.BufferPlan, {:valid_plan?, 2}} =>
      "c5fa73c1d3aae4abc4a51c5de584143a423fbe11c5d5009122fc067e9363bfef",
    {DarkFlameMaster.BufferPlan, {:same_span?, 2}} =>
      "0992926768c13c3780e32853fbf67e34ec9da5ac643721fc7927644b6d0f1cdd",
    {DarkFlameMaster.BufferPlan, {:member_entry?, 2}} =>
      "fb0fd539b04a2841f1d6c54fdef153431d063dd1a84c5a75576d83ab880f16cc",
    {DarkFlameMaster.BufferPlan, {:pair_in_plan?, 3}} =>
      "8c3640c2f8b1b60589b5fb3fe0f8ab368982ea8548fc1fa1150a14da09126d75",
    {DarkFlameMaster.BufferPlan, {:valid_item?, 1}} =>
      "9f7221676506a0091535d5f848bc85e2b098683d3bebce4a8d7819b65883d011",
    {DarkFlameMaster.BufferPlan, {:place_one, 3}} =>
      "48942dc3dba1d21c3da125b0a190a209a296f3a00dc5f676e91c206ee46af627",
    {DarkFlameMaster.BufferPlan, {:shifted_children_valid?, 7}} =>
      "304d3f183f5d7c2bb71ce20b66f93bccc799992a5d18cc8c48f2acde18266d5c",
    {DarkFlameMaster.BufferPlan, {:can_share_slot?, 3}} =>
      "59ffdbbb4be12c055f07e463767f3bcedc5b12f2ecdd9c85b3f8971073e25e12",
    {DarkFlameMaster.BufferPlan, {:slot_busy_disjoint?, 1}} =>
      "3ff49f788c0f924c1ba1299903c7f71b3eb00e5233ee450e56bc2056d7e8dca6",
    {DarkFlameMaster.Hardware, {:check_cpu_features_against_topology, 2}} =>
      "5cc30f1668c09bccda87c675e23a1b196f9be2d9b322c86fd72070265a32edeb",
    {DarkFlameMaster.Hardware, {:valid_feature_atom?, 1}} =>
      "9d074922376b83676a1aabf74e54e87ba90c85d22ed31afcfba48d2d9e071e9f",
    {DarkFlameMaster.DLPack, {:nx_type_to_dlpack, 1}} =>
      "e868e5049374b28ffbf70a3281ee15298c0c7ba36aa79393301e6025b546e8aa",
    {DarkFlameMaster.DLPack, {:dlpack_to_nx_type, 3}} =>
      "4178aaf26c5da768fd71067f9c299fca4de6cc86dc08b99785c1b9eadc6f6fec",
    {DarkFlameMaster.Types, {:shape_size, 1}} =>
      "9b43b38a618785ea3ac6fc51be40352bd10b8c88d45b7eb5637acb8828f6dc3b",
    {DarkFlameMaster.Types, {:byte_width, 1}} =>
      "a3c34303f16a9b07dea8f493e45999b32baae554d2ed95c76ac1489e3f23c91a",
    {DarkFlameMaster.SymDim, {:divisible_by?, 2}} =>
      "34f656b584f3ffdeecf8b47c940a7e89db21b2a03ece4b6d736a244f9d845cf5",
    {DarkFlameMaster.SymDim, {:always_positive?, 1}} =>
      "e98f301c1230819abe072576f3b9f5e3b84cd2e5d8576b72aa1036d5edee4fb2",
    {DarkFlameMaster.SymDim, {:mul, 2}} =>
      "b2bcc098e077e1cf132aeaa2e17d083a0fd5a6da414b08c59feaadeb48b6d746",
    {DarkFlameMaster.SymDim, {:div_exact, 2}} =>
      "96988e5a96812bb22724798cae6a670495825604ee3d31d9e7824cc1f8198e63",
    {DarkFlameMaster.SymDim, {:ceil_div, 2}} =>
      "745aea497a09c84e95f4be53b7938015921cb6f504d7a417b2e253adc7b6727d",
    {DarkFlameMaster.SymDim, {:align_up, 2}} =>
      "9c11c997afcbd455002892fcb4d8a11084a25ac47af5035fa7d0979b415cd0fe",
    {DarkFlameMaster.SymDim, {:max_one, 1}} =>
      "cb94025757e9ac93cf53e6785d7451ecdde1c715ef36360cfbabd162f928254c",
    {DarkFlameMaster.SymDim, {:shape_size, 1}} =>
      "3132f33f3e83101ee5cb91b9a9dbd1be49ec2736803c072bca02d1f144f3f023",
    {DarkFlameMaster.SymDim, {:eval, 2}} =>
      "8260819ad52a82353c7b19d1f2bbec6a65ce9ade643aaf4286c62fa308336d99",
    {DarkFlameMaster.SymDim, {:pow_int, 2}} =>
      "a6e24388f72028dd7b7a0d3cc1db4820199d02c699ff9f0d6452e684cb556827",
    {DarkFlameMaster.SymDim, {:flatten_prod, 1}} =>
      "81560a82d642a073dbae6bf25d2fdccd77d5d686fb54e28e227f6f0a77301731",
    {DarkFlameMaster.SymDim, {:to_terms, 1}} =>
      "57cbd41e84809870352c42743489a46c382ffa61a48ebfe1f0e3f76b8e2f8ade",
    {DarkFlameMaster.SymDim, {:merge_vars, 2}} =>
      "0fa1faf6bf0bb470b6ad26e38431ca9c7550c41498a3500688747b308efc2f7f",
    {DarkFlameMaster.SymDim, {:subtract_vars, 2}} =>
      "e3fb9a76b3e9a3305cd8d292c57be70b7c13ae3bf17aed410b13dc94cd357bdd",
    {DarkFlameMaster.SymDim, {:normalize, 1}} =>
      "de24d3bad1c73d242d80b9069e84faf07047e88ed2f987bcbace34adc2450494",
    {DarkFlameMaster.SymDim, {:poly_like?, 1}} =>
      "0d2f3ecb9c1ff81be864eb24b47a0186f3fc67843dcdea04595013f25455965b",
    {DarkFlameMaster.Coordinator, {:init, 1}} =>
      "a361fdff09ca5b9b6dafdbf6ab97c64ad4132bd19b413e862c659d071b3fa7fd",
    {DarkFlameMaster.Coordinator, {:initial_state, 3}} =>
      "bcdb4a0f28d8ef7b1aec52fdf21627d18481aedebb393bdf0b862965d33af543",
    {DarkFlameMaster.Coordinator, {:handle_call, 3}} =>
      "b0a44480829a5bf0718d9a036da503e6f41301ccdc691f13724b073d3a0eaf7a",
    {DarkFlameMaster.Coordinator, {:handle_info, 2}} =>
      "a9ce0c193aec9e1b443109bf6e7980c3fd764ea9420e43a1969518575fa77cb5",
    {DarkFlameMaster.Coordinator, {:start_serial_worker, 5}} =>
      "20717c6b0440cd1b3fc1fb2a3f6a8b01c7f7b5b53487cbc9ce0110849772abc7",
    {DarkFlameMaster.Coordinator, {:enqueue_worker, 5}} =>
      "fe6c99ecc9e66bcd42be804e1556869e0ea88e47d7a2760b3dbda23670ffab7b",
    {DarkFlameMaster.Coordinator, {:resolve_table, 2}} =>
      "6d645c6e84fecd906933ea89ec3faa7ac4926b5d553ada3d99d47ee30eff7f07",
    {DarkFlameMaster.Coordinator, {:oom_now_ms, 1}} =>
      "39f20a04a36da4cf7fb2e7dbe6edea8022e70f073b3967ed682a8101ba309ac1",
    {DarkFlameMaster.Coordinator, {:oom_cooldown_ms, 1}} =>
      "caaf8a5ef1865229b959561e326b2e1df06938247efb265fd9270ef58b253806",
    {DarkFlameMaster.Coordinator, {:oom_collect, 3}} =>
      "b6500debeae00aa550b0269244863d9848fb8685ffc213c47124d7491b0866ff",
    {DarkFlameMaster.Coordinator, {:lookup_ets, 2}} =>
      "ad6335965c2a39764f152b7e4764716f3cc6fa9ee7d9ab5585767ed45fd7cd8b",
    {DarkFlameMaster.Coordinator, {:delete_ets, 2}} =>
      "48e60179a94786f954460c86529c2968b57ba204f028a0fe3a9632ab0412f6b3",
    {DarkFlameMaster.Coordinator, {:run_disposable_collector, 2}} =>
      "3ef74d668fa4792b9f4c306f558094bc85ca9c771fd9e7cdaca1d85c3c4f9b98"
  }

  @pinned_closures %{
    {DarkFlameMaster.Donation, {:in_place_safe?, 5}} => [:"-in_place_safe?/5-fun-0-"],
    {DarkFlameMaster.Donation, {:in_place_safe_stage?, 5}} => [
      :"-in_place_safe_stage?/5-fun-0-",
      :"-in_place_safe_stage?/5-fun-1-",
      :"-in_place_safe_stage?/5-fun-3-",
      :"-in_place_safe_stage?/5-fun-2-",
      :"-in_place_safe_stage?/5-fun-4-",
      :"-in_place_safe_stage?/5-fun-5-",
      :"-in_place_safe_stage?/5-fun-6-"
    ],
    {DarkFlameMaster.Hardware, {:check_cpu_features_against_topology, 2}} => [
      :"-check_cpu_features_against_topology/2-fun-0-"
    ],
    {DarkFlameMaster.SymDim, {:shape_size, 1}} => [:"-shape_size/1-fun-0-"]
  }

  @cerl_tags MapSet.new([
               :c_alias,
               :c_apply,
               :c_binary,
               :c_bitstr,
               :c_call,
               :c_case,
               :c_catch,
               :c_clause,
               :c_cons,
               :c_fun,
               :c_let,
               :c_letrec,
               :c_literal,
               :c_map,
               :c_map_pair,
               :c_module,
               :c_opaque,
               :c_primop,
               :c_receive,
               :c_seq,
               :c_try,
               :c_tuple,
               :c_values,
               :c_var
             ])

  describe "Lean 4 Core Erlang closure and digest pins" do
    test "all 68 Lean-verified functions and helpers match pinned Core Erlang AST digests and closure IDs" do
      assert map_size(@pinned_core_digests) == 68

      defs_by_mod =
        @pinned_core_digests
        |> Map.keys()
        |> Enum.map(&elem(&1, 0))
        |> Enum.uniq()
        |> Map.new(fn mod -> {mod, core_defs!(mod)} end)

      for {{mod, {name, arity} = fa}, expected_sha} <- Enum.sort(@pinned_core_digests) do
        mod_defs = Map.fetch!(defs_by_mod, mod)

        assert Map.has_key?(mod_defs, fa),
               "Lean-proven function #{inspect(mod)}.#{name}/#{arity} is missing from :core_v1 defs"

        fun_ast = Map.fetch!(mod_defs, fa)
        actual_sha = core_digest(fun_ast)

        assert actual_sha == expected_sha,
               "Core Erlang AST changed for Lean-proven #{inspect(mod)}.#{name}/#{arity}: " <>
                 "expected #{expected_sha}, got #{actual_sha}"
      end

      for {{mod, {name, arity} = fa}, expected_ids} <- Enum.sort(@pinned_closures) do
        fun_ast = defs_by_mod |> Map.fetch!(mod) |> Map.fetch!(fa)
        actual_ids = closure_ids(fun_ast)

        assert actual_ids == expected_ids,
               "Closure numbering changed in Lean-proven #{inspect(mod)}.#{name}/#{arity}: " <>
                 "expected #{inspect(expected_ids)}, got #{inspect(actual_ids)}"
      end
    end

    test "SymDim proof-referenced struct field layouts remain intact" do
      expected_structs = [
        {DarkFlameMaster.SymDim, [:terms]},
        {DarkFlameMaster.SymDim.Div, [:den, :mode, :num]},
        {DarkFlameMaster.SymDim.Max1, [:expr]},
        {DarkFlameMaster.SymDim.Align, [:align, :expr]},
        {DarkFlameMaster.SymDim.Sum, [:parts]},
        {DarkFlameMaster.SymDim.Prod, [:factors]}
      ]

      for {mod, expected_fields} <- expected_structs do
        actual_fields =
          mod.__struct__()
          |> Map.from_struct()
          |> Map.keys()
          |> Enum.sort()

        assert actual_fields == expected_fields,
               "Struct fields changed for Lean-proven #{inspect(mod)}: expected #{inspect(expected_fields)}, got #{inspect(actual_fields)}"
      end
    end
  end

  defp core_defs!(mod) do
    beam =
      case :code.which(mod) do
        path when is_list(path) -> path
        other -> flunk("Cannot locate BEAM file for #{inspect(mod)}: #{inspect(other)}")
      end

    {:ok, {^mod, [debug_info: {:debug_info_v1, backend, data}]}} =
      :beam_lib.chunks(beam, [:debug_info])

    {:ok, {:c_module, _ann, _name, _exports, _attrs, defs}} =
      backend.debug_info(:core_v1, mod, data, [])

    Map.new(defs, fn {{:c_var, _var_ann, na}, fun_ast} -> {na, fun_ast} end)
  end

  defp core_digest(fun_ast) do
    fun_ast
    |> strip_locations()
    |> :erlang.term_to_binary([:deterministic, minor_version: 2])
    |> then(&:crypto.hash(:sha256, &1))
    |> Base.encode16(case: :lower)
  end

  defp strip_locations({:c_literal, ann, val}) when is_list(ann) do
    {:c_literal, clean_ann(ann), val}
  end

  defp strip_locations(tuple) when is_tuple(tuple) and tuple_size(tuple) >= 2 do
    tag = elem(tuple, 0)
    ann = elem(tuple, 1)

    if MapSet.member?(@cerl_tags, tag) and is_list(ann) do
      rest = tuple |> Tuple.to_list() |> Enum.drop(2) |> Enum.map(&strip_locations/1)
      List.to_tuple([tag, clean_ann(ann) | rest])
    else
      tuple |> Tuple.to_list() |> Enum.map(&strip_locations/1) |> List.to_tuple()
    end
  end

  defp strip_locations(list) when is_list(list), do: Enum.map(list, &strip_locations/1)
  defp strip_locations(other), do: other

  defp clean_ann(ann) do
    Enum.reject(ann, fn
      n when is_integer(n) -> true
      {l, c} when is_integer(l) and is_integer(c) -> true
      {:file, _} -> true
      _ -> false
    end)
  end

  defp closure_ids(ast), do: ast |> collect_closures([]) |> Enum.reverse()

  defp collect_closures({:c_fun, ann, _vars, body}, acc) do
    acc =
      case Enum.find(ann, &match?({:id, _}, &1)) do
        {:id, {_idx, _uniq, name}} -> [name | acc]
        _ -> acc
      end

    collect_closures(body, acc)
  end

  defp collect_closures({:c_literal, _ann, _val}, acc), do: acc

  defp collect_closures(tuple, acc) when is_tuple(tuple) do
    tuple |> Tuple.to_list() |> Enum.reduce(acc, &collect_closures/2)
  end

  defp collect_closures(list, acc) when is_list(list) do
    Enum.reduce(list, acc, &collect_closures/2)
  end

  defp collect_closures(_other, acc), do: acc
end
