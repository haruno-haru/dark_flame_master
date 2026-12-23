defmodule DarkFlameMaster.CodegenGoldenTest do
  use ExUnit.Case, async: false

  @moduletag :golden

  alias DarkFlameMaster.TestSupport.CodegenGolden

  @root Path.expand("..", __DIR__)

  # Pinned SHA-256 digests of raw emitted Mojo source (L3) for all 59 host-independent
  # CPU golden cases. Pure UTF-8 Mojo output has zero Elixir/OTP/OS/CPU host probes
  # (target specialization is emitted via Mojo `comptime if CompilationTarget.*`).
  @cpu_l3_baseline_sha256 %{
    eager_fill_1d_cpu: "5192a0628db9d5598ffb4d96c8859ca804a8cc40c22324f2dec70607cdfb8253",
    eager_unary_cpu: "5befeff0bb25d539eb9702f909c86b232dc50584828f6e2a082500529beb804e",
    eager_unary_donate_cpu: "7364913c0e097bcd7150555e58a09c5b030d93a082d117cbf14f2f9ce8954066",
    eager_binary_same_cpu: "996563cd1c087005ea3682d38e6632dbdea6903070f61e99b7f7b39b9d54b40b",
    eager_binary_same_donate_cpu:
      "eb38d6267589d818c1115037b81af1d9bf8463cd2dc199142a5293f63ff54ede",
    eager_binary_scalar_rhs_cpu:
      "feaf0f11f2f328fe8f7beb0cb1238a2d5d1eb55a3e1bdef6dc0f20f9315d0bf7",
    eager_binary_scalar_lhs_cpu:
      "e3e68dd91c1875a01ed50855c42412358e939481cba76cddaacd2124270274ae",
    eager_binary_bcast3d_rhs_cpu:
      "7dfde39dd1096d95051f6195bb5f203ef35f87f3a104ab234227244a38c3167c",
    eager_binary_bcast3d_lhs_cpu:
      "2099d540e8eed58ad70a7a6e210529d543e3fa65508114165ee170fa659452b6",
    eager_binary_outer_bcast_cpu:
      "ebff93a41f199fea9830f2e51acfede503483f926fc77a5d099da0044892426d",
    eager_binary_outer_bcast_rev_cpu:
      "9a7996f86f6bb6157f1778d4e33be54a87da8e588d3b4d7545c6526f2111b29f",
    eager_clip_cpu: "ba958de50031b6c8e0596633df0a0359941235a6c2450fa9048492e472403aa7",
    eager_clip_donate_cpu: "ba958de50031b6c8e0596633df0a0359941235a6c2450fa9048492e472403aa7",
    eager_select_cpu: "016c0834eb01c6ab943f4cd424210a0c6605a16454b56e537c519c7843756b5a",
    eager_slice_3d_cpu: "3efad856e06643b2795859d6afa88f57446240dd5a8e5cc2c807c220b49afcae",
    eager_concat_3d_cpu: "434f2ca75d7e88430a044665c4e056a04d56165e2b2bed0d0b14f47fa1280746",
    eager_reverse_3d_cpu: "3e737ec85b7db1fc57e339956401f61de8f9b258f0abd5798c30a39bc1426f67",
    eager_cumscan_3d_sum_cpu: "5913194c74ebad3deb4e6427790d5e6c94db2614939ad043eb7ca9f770eb00d4",
    eager_cumscan_3d_max_rev_cpu:
      "f80f25e4200e82687d4fa8ba50eddf956ba84eae90af4bd4e244b37ed5f67c64",
    eager_transpose_2d_cpu: "c45bf2825153e42ce081813ecb190871603e33ec78c09247fb83f7875d266d21",
    eager_transpose_3d_cpu: "7c17e14369b0a89516e2572dc350825c4c1851517d7b89acb24b8b312c2a46f2",
    eager_reduce_1d_sum_cpu: "a9b8c95aa837ba466520c08ea2fecaa4c1b40cf508f44b933b0a47e650d44a14",
    eager_reduce_1d_s64_max_cpu:
      "bb1019737c944949166a72c4ae4381cfcc4bad26561869ebf9dfa69bfaff7377",
    eager_reduce_3d_min_cpu: "c092d01b7f96340e3dbfae41754ea619790ca9552f0e8b3f52b698b97b158270",
    eager_arg_reduce_1d_cpu: "0cc1c41b62465540927025f750ad22dd54b56774132938c9061d4694de47a374",
    eager_arg_reduce_3d_cpu: "dc705c8f788466cd69c33d59b93c37abc59a54f8441fa7ff15c09fd80c713410",
    eager_sort_3d_cpu: "b825d3d1ff0ae87d85b118940fb0b2d8be6bd6178b7a8b1d099b2a4d8ab18d32",
    eager_dot_1d_cpu: "0b62bb272b8ad2e1fa8f3fa9430df1c35b757d5452719e10b31bc1ed97de2270",
    eager_dot_2d_nn_cpu: "b5bcd4053faac5ccdc8f017afd901a18840280f6056f89378462078a7684769c",
    eager_dot_2d_nt_cpu: "2353d9738f5923449f932e083f4ed1020b628134dc4728530b8417ec67a80c66",
    eager_dot_2d_tn_cpu: "b60c6f883d2fc6dff9568940cc70209aff111d0867de8607c93494e38f0add6f",
    eager_dot_3d_nn_cpu: "520452dc33b30d1fa350f345299aeb252d57d678d4a90f76df223c3553e1b779",
    eager_dot_3d_nt_cpu: "a64219a906f06c7097d96aab14e73ada8216481aca83e081ef49f2cf6fdad1a4",
    eager_dot_3d_tn_cpu: "f392a18f221d2785bc10d77a77e5b5d070dd024a067d316d7b1b3f92f636c442",
    eager_fft_cpu: "faea244218c6c0fa2a81d6668225ecca2fcfaae21b50b7bf5daa4d432baa025c",
    eager_eigh_cpu: "29618549e7fffe8b096748156361cdc47792bf16401c008a036ba6641aac8ee9",
    elem_multi_out_cpu: "b958d551707d53415eee1ec2b9b6a91f01ba1ec48a575d763298c94394630be8",
    reduce_and_window_cpu: "258fbf470996854a0c316f6a3f43ba6e62234ac08495fabf103a3af4f49df407",
    window_scatter_op_cpu: "38b73040205d02f5133305e6e63fbc0673cfd519e6a540c0930e1f85a8dbc833",
    sort_and_scans_cpu: "c1a797d4ea4329453a0d0a7456cf010ad91c1ba7b7211afaebee594c4302bbe4",
    indexing_ops_cpu: "e300dc2a0b374d8e1fdad3f0d012f3acddea5d73f8c052c96cd69182ca3ad4c3",
    conv_forward_and_bwd_cpu: "fc8d7c0a9b38593ebb11938d039f5e307ef3f17b17411f14c0436f54b2646ec7",
    linalg_and_fft_ops_cpu: "51955c438ec42971e9055349a0ba5d5aedd9fc845509712a1c6729b25657dd6f",
    norms_and_dot_fused_cpu_m0:
      "01ae391703edff80fa6461c601fd0a72ab783e10a006de1215a758a37ab2d93f",
    norms_and_dot_fused_cpu_m1:
      "6ab66b55fb0b6dda60f0afcf3ea312f392bca6c5b7a4914979182517f7b201d6",
    ce_soft_op_cpu: "ec0143d5f980bd380e16c53192b7d4a7e51b9a82b94025c02953f1d37ca7b57c",
    ce_idx_op_cpu: "9e5f91afe8d5205dca27bad1b85bc032244432e2d5ff95a11f364a5e2129be59",
    rope_standalone_op_cpu: "39fd81b2a78e5c13cf159106cf7bc66c8dbcebab00c701b8a421b50c200ba98c",
    dense_fp8_bf16_gemm_cpu: "e437c95c68198bbf47f8243d1ccfe51af7e6b6bf00b5567b87333f22d558841e",
    quant_dense_ops_cpu: "c0c6e09a11557f98a968255c3d48d38095020df2948d61f08c8c47cd3b9a4049",
    moe_router_and_gather_qmm_decode_cpu:
      "ad38cfd1515035666b9d6dc53ac3ea5c95a58019625f5ae05c55f8e471a3236c",
    qwen3_prefill_cpu: "cc90801fde6b80db3d2ee3eb822e64fc3898ed6f6f092fabf2158f1909128446",
    qwen3_decode_cpu: "9d33021642e9720094d0329122c9f152127e53dad077c82704a36970ee0c4367",
    qwen3_lm_head_cpu: "4b0a1217a336e80f3cc80bf48e16410d6736bf79176fa3b76de843aa950eaafd",
    repeated_4layer_mlp_dedup_cpu:
      "3cc8b16549de935dc0dc33846fef8e4deee1b2e1a25201c87f36801e71d3bdc9",
    dynamic_transformer_step_cpu:
      "6418b09b7b3dec7be38855b70cd1cee81dc0411f106c52655d7c86ac12dbdfb7",
    control_flow_cond_and_while_cpu:
      "cdab1e8c4e593301cb5c4a91e799b83f7aa87bbdeb169c5b3cac644e23663fcb",
    custom_mojo_affine_cpu: "4950b8f65827d84a9e1c433075c1c1fac1060f5c7eba08abc605f326f8c30f45",
    standalone_gemm_cpu: "889bcada823c8f217f10d6148a5cbb208fd1b4436eb1e7defb47b73183f75a55"
  }

  describe "L1 / L2 / L3 golden corpus determinism and structural invariants" do
    test "covers exact corpus counts, unique IDs, CPU baseline digests, and all executable stage tags" do
      results = CodegenGolden.snapshot_all()
      ids = Enum.map(results, & &1.id)

      assert length(results) == 132
      assert length(Enum.uniq(ids)) == 132
      assert Enum.count(results, &(&1.target == :cpu)) == 59
      assert Enum.count(results, &(&1.target == :gpu)) == 73
      assert Enum.count(results, &(&1.l1_sha256 != nil)) == 60
      assert Enum.count(results, &(&1.l2_sha256 != nil)) == 37

      cpu_entries = Enum.filter(results, &(&1.target == :cpu))
      cpu_ids = MapSet.new(cpu_entries, & &1.id)
      assert cpu_ids == MapSet.new(Map.keys(@cpu_l3_baseline_sha256))

      for entry <- cpu_entries do
        expected = Map.fetch!(@cpu_l3_baseline_sha256, entry.id)

        assert entry.l3_sha256 == expected,
               "CPU golden Mojo digest drifted for #{entry.id}: expected #{expected}, got #{entry.l3_sha256}"
      end

      gpu_tags =
        results
        |> Enum.filter(&(&1.target == :gpu))
        |> Enum.flat_map(& &1.stage_tags)
        |> MapSet.new()

      cpu_tags =
        cpu_entries
        |> Enum.flat_map(& &1.stage_tags)
        |> MapSet.new()

      all = MapSet.new(CodegenGolden.all_stage_tags())
      expected_gpu = MapSet.difference(all, MapSet.new([:io_call, :runtime_call]))

      expected_cpu =
        MapSet.difference(
          all,
          MapSet.new([:io_call, :runtime_call, :qkv_post, :top_k, :weighted_combine])
        )

      missing_gpu = MapSet.difference(expected_gpu, gpu_tags) |> MapSet.to_list() |> Enum.sort()
      missing_cpu = MapSet.difference(expected_cpu, cpu_tags) |> MapSet.to_list() |> Enum.sort()

      assert missing_gpu == [], "Missing GPU stage tags in golden corpus: #{inspect(missing_gpu)}"
      assert missing_cpu == [], "Missing CPU stage tags in golden corpus: #{inspect(missing_cpu)}"
    end

    test "emits byte-identical L1/L2/L3 artifacts across repeated evaluations and holds structural invariants" do
      run1 = CodegenGolden.snapshot_all()
      run2 = CodegenGolden.snapshot_all()

      assert CodegenGolden.diff_snapshots(run1, run2) == []

      {:ok, host_charlist} = :inet.gethostname()
      hostname = List.to_string(host_charlist)

      {total_compiled_refs, total_fn_indices, saw_qwen3_prefill} =
        Enum.reduce(run1, {0, 0, false}, fn entry, {refs_acc, fn_acc, saw_qwen3} ->
          mojo = entry.mojo
          assert is_binary(mojo) and byte_size(mojo) > 0, "Empty Mojo output for #{entry.id}"

          # Zero host paths or host leakage in emitted Mojo
          refute String.contains?(mojo, "/Users/"), "Host path leaked in #{entry.id}"
          refute String.contains?(mojo, "/home/"), "Host path leaked in #{entry.id}"
          refute String.contains?(mojo, "/var/folders/"), "Temp path leaked in #{entry.id}"
          refute String.contains?(mojo, "/tmp/"), "Temp path leaked in #{entry.id}"

          if byte_size(hostname) >= 6 do
            refute String.contains?(mojo, hostname), "Hostname leaked in #{entry.id}"
          end

          if entry.target == :cpu do
            refute String.contains?(mojo, "List["),
                   "CPU Mojo output for #{entry.id} contains List[ (breaks zero-runtime standalone AOT)"

            {refs_acc, fn_acc, saw_qwen3}
          else
            {n_refs, n_fns} = assert_gpu_structural_invariants!(entry.id, mojo)

            saw_qwen3 =
              if entry.id == :qwen3_prefill_gpu_m0 do
                assert n_refs > 0, "Expected non-empty GPU compiled_refs in #{entry.id}"
                assert n_fns > 0, "Expected non-empty GPU _fn_ indices in #{entry.id}"
                true
              else
                saw_qwen3
              end

            {refs_acc + n_refs, fn_acc + n_fns, saw_qwen3}
          end
        end)

      # Guard against regex patterns silently going vacuous across the GPU corpus.
      assert saw_qwen3_prefill, "Expected sentinel case :qwen3_prefill_gpu_m0 in golden corpus"
      assert total_compiled_refs > 0
      assert total_fn_indices > 0
    end

    test "canonicalize_for_l1/1 normalizes Mojo origin paths/lines, escapes sentinels, and rejects unseen-ref ties" do
      m1 = %DarkFlameMaster.Mojo{code: "def k(): pass\n", file: "/checkout/a/kernel.ex", line: 12}

      m2 = %DarkFlameMaster.Mojo{
        code: "def k(): pass\n",
        file: "/different/worktree/b/kernel.ex",
        line: 987
      }

      m3 = %DarkFlameMaster.Mojo{
        code: "def k(): return\n",
        file: "/checkout/a/kernel.ex",
        line: 12
      }

      assert CodegenGolden.canonicalize_for_l1(m1) === CodegenGolden.canonicalize_for_l1(m2)

      assert CodegenGolden.canonicalize_for_l1(m1) === %DarkFlameMaster.Mojo{
               code: "def k(): pass\n",
               file: nil,
               line: nil
             }

      refute CodegenGolden.canonicalize_for_l1(m1) === CodegenGolden.canonicalize_for_l1(m3)

      # Sentinel tuple escaping keeps literal tuples disjoint from normalized references.
      ref = make_ref()

      refute CodegenGolden.canonicalize_for_l1(ref) ===
               CodegenGolden.canonicalize_for_l1({:__dfm_golden_ref__, 0})

      # Distinct int/float map keys sort deterministically without tying.
      assert CodegenGolden.canonicalize_for_l1(%{1 => :a, 1.0 => :b}) === %{1 => :a, 1.0 => :b}

      # Signed zero (0.0 vs -0.0) has distinct IEEE-754 bit sort projections.
      a = make_ref()
      b = make_ref()

      assert CodegenGolden.canonicalize_for_l1(%{a => 0.0, b => -0.0}) ===
               CodegenGolden.canonicalize_for_l1(%{b => 0.0, a => -0.0})

      assert CodegenGolden.canonicalize_for_l1(%{0.0 => a, -0.0 => b}) ===
               CodegenGolden.canonicalize_for_l1(%{0.0 => b, -0.0 => a})

      # Ambiguous unseen-reference map-key ties fail fast rather than depending on term order.
      assert_raise ArgumentError, ~r/ambiguous unseen-reference map key sort tie/, fn ->
        CodegenGolden.canonicalize_for_l1(%{a => a, b => a})
      end

      # Colliding %DarkFlameMaster.Mojo{} map keys after stripping file/line fail fast.
      assert_raise ArgumentError, ~r/canonical L1 map key collision/, fn ->
        CodegenGolden.canonicalize_for_l1(%{m1 => :first, m2 => :second})
      end

      assert_raise ArgumentError, ~r/canonical L1 map key collision/, fn ->
        CodegenGolden.canonicalize_for_l1(%{m1 => :same, m2 => :same})
      end

      # Colliding %DarkFlameMaster.Mojo{} keys with an already-seen ref report key collision, not unseen-ref tie.
      assert_raise ArgumentError, ~r/canonical L1 map key collision/, fn ->
        CodegenGolden.canonicalize_for_l1({ref, %{m1 => ref, m2 => ref}})
      end

      assert_raise ArgumentError, ~r/canonical L1 map key collision/, fn ->
        CodegenGolden.canonicalize_for_l1({ref, %{{m1, ref} => 1, {m2, ref} => 1}})
      end
    end

    test "write_snapshot!/1 and read_snapshot!/1 round-trip safely in bare and fresh BEAM VMs" do
      rand_hex = :crypto.strong_rand_bytes(8) |> Base.encode16(case: :lower)
      tmp_dir = Path.join(System.tmp_dir!(), "dfm_golden_snap_#{System.pid()}_#{rand_hex}")
      File.mkdir!(tmp_dir)

      snap_path = Path.join(tmp_dir, "golden.etf")
      legacy_path = Path.join(tmp_dir, "legacy.etf")
      nested_path = Path.join(tmp_dir, "nested.etf")
      collision_path = Path.join(tmp_dir, "atom_bin_collision.etf")
      custom_tags_path = Path.join(tmp_dir, "custom_tags.etf")

      try do
        snap = CodegenGolden.write_snapshot!(snap_path)
        assert CodegenGolden.read_snapshot!(snap_path) === snap
        assert CodegenGolden.diff_snapshots(CodegenGolden.read_snapshot!(snap_path), snap) == []

        removed_id = "removed_cross_rev_case_cpu"
        legacy_entries = [%{hd(snap) | id: removed_id}]
        CodegenGolden.write_snapshot_entries!(legacy_path, legacy_entries)

        # Nested option containers carrying uninterned atoms must round-trip in the current VM
        # and decode safely in a fresh VM without pre-interning or creating atoms.
        nested_hook_str = "dfm_uninterned_nested_hook_" <> rand_hex
        nested_tuple_str = "dfm_uninterned_nested_tuple_" <> rand_hex
        nested_hook_atom = String.to_atom(nested_hook_str)
        nested_tuple_atom = String.to_atom(nested_tuple_str)

        nested_opts = [
          device: :cpu,
          hooks: %{nested_hook_atom => nil},
          nested_seq: [
            nested_tuple_atom,
            {nested_tuple_atom, 42, -0.0, "bin_val", true, false, nil}
          ]
        ]

        nested_entries = [%{hd(snap) | opts: nested_opts}]
        CodegenGolden.write_snapshot_entries!(nested_path, nested_entries)
        assert CodegenGolden.read_snapshot!(nested_path) === nested_entries

        # Option maps containing both an uninterned atom key and its matching binary key
        # (both direct and tuple-nested) must round-trip losslessly in a fresh VM without
        # key collision and re-serialize to byte-identical ETF.
        uninterned_key_str = "dfm_uninterned_map_key_" <> rand_hex
        uninterned_key_atom = String.to_atom(uninterned_key_str)

        collision_opts = [
          device: :cpu,
          direct_map: %{uninterned_key_atom => 1, uninterned_key_str => 2},
          tuple_map: %{{uninterned_key_atom} => 1, {uninterned_key_str} => 2}
        ]

        collision_entries = [%{hd(snap) | opts: collision_opts}]
        CodegenGolden.write_snapshot_entries!(collision_path, collision_entries)
        assert CodegenGolden.read_snapshot!(collision_path) === collision_entries

        # Custom stage_tag outside @all_stage_tags plus uninterned kind/target/option key/value
        # must round-trip as atoms in the originating VM and rewrite byte-identically in a fresh VM.
        custom_kind_str = "dfm_uninterned_kind_" <> rand_hex
        custom_target_str = "dfm_uninterned_target_" <> rand_hex
        custom_opt_key_str = "dfm_uninterned_opt_key_" <> rand_hex
        custom_opt_val_str = "dfm_uninterned_opt_val_" <> rand_hex
        custom_stage_tag_str = "dfm_uninterned_stage_tag_" <> rand_hex

        custom_kind_atom = String.to_atom(custom_kind_str)
        custom_target_atom = String.to_atom(custom_target_str)
        custom_opt_key_atom = String.to_atom(custom_opt_key_str)
        custom_opt_val_atom = String.to_atom(custom_opt_val_str)
        custom_stage_tag_atom = String.to_atom(custom_stage_tag_str)

        custom_tag_entries = [
          %{
            hd(snap)
            | kind: custom_kind_atom,
              target: custom_target_atom,
              stage_tags: [:fused_elem, custom_stage_tag_atom],
              opts: [
                {:device, :cpu},
                {custom_opt_key_atom, custom_opt_val_atom}
              ]
          }
        ]

        CodegenGolden.write_snapshot_entries!(custom_tags_path, custom_tag_entries)
        same_vm_custom = CodegenGolden.read_snapshot!(custom_tags_path)
        assert same_vm_custom === custom_tag_entries

        custom_same_rewrite_path = Path.join(tmp_dir, "custom_tags_same_rewrite.etf")
        CodegenGolden.write_snapshot_entries!(custom_same_rewrite_path, same_vm_custom)
        assert File.read!(custom_same_rewrite_path) === File.read!(custom_tags_path)

        elixir_bin = System.find_executable("elixir")
        assert elixir_bin != nil

        # 1. Truly bare `elixir -e` subprocess with ZERO project -pa paths (CodegenGolden.beam is
        #    NOT loaded, so even literal option/stage atoms like :apple_metal4_mma are uninterned).
        bare_vm_script = """
        [
          snap_path,
          legacy_path,
          nested_path,
          collision_path,
          custom_tags_path,
          removed_id,
          nested_hook,
          nested_tuple,
          uninterned_key,
          custom_kind,
          custom_target,
          custom_opt_key,
          custom_opt_val,
          custom_stage_tag
        ] = System.argv()

        for name <- [
              "eager_fill_1d_cpu",
              "qwen3_prefill_gpu_m0",
              "apple_metal4_mma",
              "fuse_matmul_epilogue",
              "qkv_post",
              "weighted_combine",
              "__dfm_uninterned_atom__",
              removed_id,
              nested_hook,
              nested_tuple,
              uninterned_key,
              custom_kind,
              custom_target,
              custom_opt_key,
              custom_opt_val,
              custom_stage_tag
            ] do
          try do
            String.to_existing_atom(name)
            raise "expected atom " <> name <> " to be uninterned in bare VM"
          rescue
            ArgumentError -> :ok
          end
        end

        check_no_atoms = fn rec, term, path ->
          cond do
            is_atom(term) ->
              raise "unexpected atom " <> inspect(term) <> " in wire payload " <> path

            is_list(term) ->
              walk_list = fn walk, lst ->
                case lst do
                  [] ->
                    :ok

                  [h | t] ->
                    rec.(rec, h, path)
                    walk.(walk, t)

                  improper ->
                    rec.(rec, improper, path)
                end
              end

              walk_list.(walk_list, term)

            is_tuple(term) ->
              term |> Tuple.to_list() |> Enum.each(&rec.(rec, &1, path))

            is_map(term) ->
              term
              |> Map.to_list()
              |> Enum.each(fn {k, v} ->
                rec.(rec, k, path)
                rec.(rec, v, path)
              end)

            true ->
              :ok
          end
        end

        # Self-check: Map.to_list/1 inspects raw map entries so empty enumerable structs
        # like MapSet.new() cannot bypass the zero-atom check.
        caught_mapset =
          try do
            check_no_atoms.(check_no_atoms, MapSet.new(), "self_check")
            false
          rescue
            e in RuntimeError -> String.contains?(Exception.message(e), "unexpected atom")
          end

        if not caught_mapset do
          raise "expected check_no_atoms to reject MapSet.new()"
        end

        for {path, expected_count} <- [
              {snap_path, 132},
              {legacy_path, 1},
              {nested_path, 1},
              {collision_path, 1},
              {custom_tags_path, 1}
            ] do
          bin = File.read!(path)
          {raw_decoded, used} = :erlang.binary_to_term(bin, [:safe, :used])
          if used != byte_size(bin), do: raise("unexpected trailing bytes in " <> path)
          check_no_atoms.(check_no_atoms, raw_decoded, path)
          {"dfm_golden_snapshot_v2", raw_entries} = raw_decoded
          if length(raw_entries) != expected_count, do: raise("unexpected count for " <> path)
        end

        IO.puts("BARE_VM_OK")
        """

        {bare_out, bare_status} =
          System.cmd(
            elixir_bin,
            [
              "-e",
              bare_vm_script,
              "--",
              snap_path,
              legacy_path,
              nested_path,
              collision_path,
              custom_tags_path,
              removed_id,
              nested_hook_str,
              nested_tuple_str,
              uninterned_key_str,
              custom_kind_str,
              custom_target_str,
              custom_opt_key_str,
              custom_opt_val_str,
              custom_stage_tag_str
            ],
            stderr_to_stdout: true
          )

        assert bare_status == 0, "Bare BEAM [:safe, :used] check failed:\n#{bare_out}"
        assert String.contains?(bare_out, "BARE_VM_OK")

        # 2. Fresh BEAM with project -pa paths calling CodegenGolden.read_snapshot!/1 directly.
        ebin_args =
          Path.join(Mix.Project.build_path(), "lib/*/ebin")
          |> Path.wildcard()
          |> Enum.flat_map(&["-pa", &1])

        fresh_vm_script = """
        [
          tmp_dir,
          snap_path,
          legacy_path,
          nested_path,
          collision_path,
          custom_tags_path,
          removed_id,
          nested_hook,
          nested_tuple,
          uninterned_key,
          custom_kind,
          custom_target,
          custom_opt_key,
          custom_opt_val,
          custom_stage_tag
        ] = System.argv()

        uninterned_names = [
          removed_id,
          nested_hook,
          nested_tuple,
          uninterned_key,
          custom_kind,
          custom_target,
          custom_opt_key,
          custom_opt_val,
          custom_stage_tag
        ]

        # Verify dynamic case IDs and custom/option atoms are NOT yet interned in this fresh BEAM VM.
        for dynamic_id <- ["eager_fill_1d_cpu", "qwen3_prefill_gpu_m0" | uninterned_names] do
          try do
            String.to_existing_atom(dynamic_id)
            raise "expected dynamic atom " <> dynamic_id <> " to be uninterned in fresh VM"
          rescue
            ArgumentError -> :ok
          end
        end

        # Full snapshot decodes cleanly with [:safe, :used] as the very first CodegenGolden call.
        # Avoid literal atom syntax here so parsing this script does not pre-intern case IDs.
        restored = DarkFlameMaster.TestSupport.CodegenGolden.read_snapshot!(snap_path)
        if length(restored) != 132, do: raise("unexpected restored count")

        for expected_id <- ["eager_fill_1d_cpu", "qwen3_prefill_gpu_m0"] do
          found =
            Enum.any?(restored, fn e ->
              is_atom(e.id) and Atom.to_string(e.id) == expected_id
            end)

          if not found, do: raise("missing restored atom id: " <> expected_id)
        end

        # Unknown cross-revision case ID decodes with [:safe, :used] without interning a new atom
        # and rewrites to byte-identical ETF.
        legacy = DarkFlameMaster.TestSupport.CodegenGolden.read_snapshot!(legacy_path)
        [legacy_entry] = legacy
        if legacy_entry.id != removed_id, do: raise("unexpected legacy id: " <> inspect(legacy_entry.id))
        legacy_rewrite = Path.join(tmp_dir, "fresh_legacy_rewrite.etf")
        DarkFlameMaster.TestSupport.CodegenGolden.write_snapshot_entries!(legacy_rewrite, legacy)
        if File.read!(legacy_rewrite) !== File.read!(legacy_path) do
          raise "legacy snapshot rewrite was not byte-identical"
        end

        # Nested option containers preserve uninterned atoms in a lossless wrapper and rewrite identically.
        nested_decoded = DarkFlameMaster.TestSupport.CodegenGolden.read_snapshot!(nested_path)
        [nested_entry] = nested_decoded
        hooks_map = Keyword.fetch!(nested_entry.opts, :hooks)
        expected_hooks = %{{:__dfm_uninterned_atom__, nested_hook} => nil}
        if hooks_map !== expected_hooks, do: raise("unexpected decoded hooks map: " <> inspect(hooks_map))
        nested_seq = Keyword.fetch!(nested_entry.opts, :nested_seq)

        expected_seq = [
          {:__dfm_uninterned_atom__, nested_tuple},
          {{:__dfm_uninterned_atom__, nested_tuple}, 42, -0.0, "bin_val", true, false, nil}
        ]

        if nested_seq !== expected_seq, do: raise("unexpected decoded nested_seq: " <> inspect(nested_seq))
        nested_rewrite = Path.join(tmp_dir, "fresh_nested_rewrite.etf")
        DarkFlameMaster.TestSupport.CodegenGolden.write_snapshot_entries!(nested_rewrite, nested_decoded)
        if File.read!(nested_rewrite) !== File.read!(nested_path) do
          raise "nested snapshot rewrite was not byte-identical"
        end

        # Direct and tuple-nested atom+binary map keys decode without collision and rewrite identically.
        collision_decoded = DarkFlameMaster.TestSupport.CodegenGolden.read_snapshot!(collision_path)
        [collision_entry] = collision_decoded
        direct_map = Keyword.fetch!(collision_entry.opts, :direct_map)
        tuple_map = Keyword.fetch!(collision_entry.opts, :tuple_map)

        expected_direct = %{{:__dfm_uninterned_atom__, uninterned_key} => 1, uninterned_key => 2}
        expected_tuple = %{{{:__dfm_uninterned_atom__, uninterned_key}} => 1, {uninterned_key} => 2}

        if direct_map !== expected_direct, do: raise("unexpected decoded direct_map: " <> inspect(direct_map))
        if tuple_map !== expected_tuple, do: raise("unexpected decoded tuple_map: " <> inspect(tuple_map))

        collision_rewrite = Path.join(tmp_dir, "fresh_collision_rewrite.etf")
        DarkFlameMaster.TestSupport.CodegenGolden.write_snapshot_entries!(collision_rewrite, collision_decoded)
        if File.read!(collision_rewrite) !== File.read!(collision_path) do
          raise "atom/binary collision snapshot rewrite was not byte-identical"
        end

        # Uninterned kind, target, stage_tags, option key, and option value rewrite byte-identically.
        custom_decoded = DarkFlameMaster.TestSupport.CodegenGolden.read_snapshot!(custom_tags_path)
        [custom_entry] = custom_decoded

        if custom_entry.kind !== {:__dfm_uninterned_atom__, custom_kind} do
          raise "unexpected decoded custom kind: " <> inspect(custom_entry.kind)
        end

        if custom_entry.target !== {:__dfm_uninterned_atom__, custom_target} do
          raise "unexpected decoded custom target: " <> inspect(custom_entry.target)
        end

        expected_stage_tags = [:fused_elem, {:__dfm_uninterned_atom__, custom_stage_tag}]
        if custom_entry.stage_tags !== expected_stage_tags do
          raise "unexpected decoded custom stage_tags: " <> inspect(custom_entry.stage_tags)
        end

        expected_custom_opts = [
          {:device, :cpu},
          {{:__dfm_uninterned_atom__, custom_opt_key}, {:__dfm_uninterned_atom__, custom_opt_val}}
        ]

        if custom_entry.opts !== expected_custom_opts do
          raise "unexpected decoded custom opts: " <> inspect(custom_entry.opts)
        end

        custom_rewrite = Path.join(tmp_dir, "fresh_custom_tags_rewrite.etf")
        DarkFlameMaster.TestSupport.CodegenGolden.write_snapshot_entries!(custom_rewrite, custom_decoded)
        if File.read!(custom_rewrite) !== File.read!(custom_tags_path) do
          raise "custom tags snapshot rewrite was not byte-identical"
        end

        for uninterned <- uninterned_names do
          try do
            String.to_existing_atom(uninterned)
            raise "read_snapshot!/1 or rewrite must not intern unknown atom: " <> uninterned
          rescue
            ArgumentError -> :ok
          end
        end

        IO.puts("FRESH_VM_OK")
        """

        {out, status} =
          System.cmd(
            elixir_bin,
            ebin_args ++
              [
                "-e",
                fresh_vm_script,
                "--",
                tmp_dir,
                snap_path,
                legacy_path,
                nested_path,
                collision_path,
                custom_tags_path,
                removed_id,
                nested_hook_str,
                nested_tuple_str,
                uninterned_key_str,
                custom_kind_str,
                custom_target_str,
                custom_opt_key_str,
                custom_opt_val_str,
                custom_stage_tag_str
              ],
            stderr_to_stdout: true
          )

        assert status == 0, "Fresh BEAM read_snapshot!/1 check failed:\n#{out}"
        assert String.contains?(out, "FRESH_VM_OK")

        # Cross-revision snapshot with unknown binary ID cleanly reports :case_set_mismatch.
        legacy_restored = CodegenGolden.read_snapshot!(legacy_path)

        assert [{:case_set_mismatch, [^removed_id], _missing}] =
                 CodegenGolden.diff_snapshots(legacy_restored, snap)
      after
        File.rm_rf(tmp_dir)
      end
    end

    test "enforces unique normalized case IDs, order-independent diffs, and strict wire validation" do
      rand_hex = :crypto.strong_rand_bytes(8) |> Base.encode16(case: :lower)
      tmp_dir = Path.join(System.tmp_dir!(), "dfm_golden_val_#{System.pid()}_#{rand_hex}")
      File.mkdir!(tmp_dir)

      try do
        sample =
          CodegenGolden.all_case_descriptors()
          |> Enum.take(3)
          |> Enum.map(&CodegenGolden.evaluate_case/1)

        [e1, e2, e3] = sample

        # Order-only differences produce zero diffs rather than {:case_set_mismatch, [], []}.
        assert CodegenGolden.diff_snapshots(sample, Enum.reverse(sample)) == []

        changed_e2 = %{e2 | mojo: e2.mojo <> "\n// diff\n"}

        assert [{id2, :l3_mojo, _off, _, _, _, _}] =
                 CodegenGolden.diff_snapshots(sample, [e3, changed_e2, e1])

        assert id2 == e2.id

        # Cross-snapshot diff indexes by normalized ID so atom :foo and binary "foo" compare cleanly.
        unknown_atom_id = String.to_atom("dfm_cross_snap_" <> rand_hex)
        unknown_bin_id = Atom.to_string(unknown_atom_id)
        atom_entry = %{e1 | id: unknown_atom_id}
        bin_entry = %{e1 | id: unknown_bin_id}
        assert CodegenGolden.diff_snapshots([atom_entry], [bin_entry]) == []

        bin_entry_diff = %{bin_entry | mojo: bin_entry.mojo <> "\n// diff\n"}

        assert [{^unknown_atom_id, :l3_mojo, _off, _, _, _, _}] =
                 CodegenGolden.diff_snapshots([atom_entry], [bin_entry_diff])

        # Duplicate and mixed atom/binary colliding IDs fail fast on write and diff.
        changed_mojo = "// changed"
        changed_l3 = :crypto.hash(:sha256, changed_mojo) |> Base.encode16(case: :lower)

        dup_mixed = [
          e1,
          %{
            e1
            | id: Atom.to_string(e1.id),
              mojo: changed_mojo,
              byte_size: byte_size(changed_mojo),
              l3_sha256: changed_l3
          }
        ]

        assert_raise ArgumentError, ~r/duplicate or colliding case ID/, fn ->
          CodegenGolden.write_snapshot_entries!(Path.join(tmp_dir, "dup_mixed.etf"), dup_mixed)
        end

        assert_raise ArgumentError, ~r/duplicate or colliding case ID/, fn ->
          CodegenGolden.diff_snapshots(dup_mixed, sample)
        end

        assert_raise ArgumentError, ~r/duplicate or colliding case ID/, fn ->
          CodegenGolden.diff_snapshots(sample, [e1, e1])
        end

        # Non-atom or reserved option keys, kind/target/stage tags, invalid IDs, and mismatched L3 fail on write.
        for bad_key <- [
              "device",
              "nil",
              "true",
              "false",
              nil,
              true,
              false,
              :"",
              <<255>>,
              {:__dfm_uninterned_atom__, ""},
              {:__dfm_uninterned_atom__, "nil"},
              {:__dfm_uninterned_atom__, "true"},
              {:__dfm_uninterned_atom__, "false"},
              {:__dfm_uninterned_atom__, <<255>>},
              {:__dfm_uninterned_atom__, String.duplicate("a", 256)},
              {:__dfm_uninterned_atom__, String.duplicate("a\u0301", 128)},
              {:__dfm_uninterned_atom__, 123}
            ] do
          assert_raise ArgumentError, ~r/invalid option key|invalid empty atom tag/, fn ->
            CodegenGolden.write_snapshot_entries!(
              Path.join(tmp_dir, "bad_opt_key.etf"),
              [%{e1 | opts: [{bad_key, :cpu}]}]
            )
          end
        end

        for bad_id <- [
              "nil",
              "true",
              "false",
              "",
              <<255>>,
              String.duplicate("a", 256),
              String.duplicate("a\u0301", 128),
              nil,
              true
            ] do
          assert_raise ArgumentError, ~r/invalid case ID|invalid empty case ID/, fn ->
            CodegenGolden.write_snapshot_entries!(
              Path.join(tmp_dir, "bad_id.etf"),
              [%{e1 | id: bad_id}]
            )
          end
        end

        for bad_tag <- [
              "eager",
              {:__dfm_uninterned_atom__, ""},
              {:__dfm_uninterned_atom__, "nil"}
            ] do
          assert_raise ArgumentError, ~r/invalid kind/, fn ->
            CodegenGolden.write_snapshot_entries!(
              Path.join(tmp_dir, "bad_kind.etf"),
              [%{e1 | kind: bad_tag}]
            )
          end

          assert_raise ArgumentError, ~r/invalid target/, fn ->
            CodegenGolden.write_snapshot_entries!(
              Path.join(tmp_dir, "bad_target.etf"),
              [%{e1 | target: bad_tag}]
            )
          end

          assert_raise ArgumentError, ~r/invalid stage_tag/, fn ->
            CodegenGolden.write_snapshot_entries!(
              Path.join(tmp_dir, "bad_stage_tag.etf"),
              [%{e1 | stage_tags: [bad_tag]}]
            )
          end
        end

        # Valid edge-case option values (empty atom, non-sentinel tuples, string "__struct__" map) round-trip.
        edge_opts_path = Path.join(tmp_dir, "edge_opts.etf")

        edge_entry = %{
          e1
          | opts: [
              empty_atom: :"",
              str_tuple: {"__dfm_uninterned_atom__", "foo"},
              three_tuple: {:__dfm_uninterned_atom__, "a", "b"},
              plain_map: %{"__struct__" => "plain", 0.0 => :pos_zero, -0.0 => :neg_zero}
            ]
        }

        CodegenGolden.write_snapshot_entries!(edge_opts_path, [edge_entry])
        assert CodegenGolden.read_snapshot!(edge_opts_path) === [edge_entry]

        assert_raise ArgumentError, ~r/mismatched byte_size/, fn ->
          CodegenGolden.write_snapshot_entries!(
            Path.join(tmp_dir, "bad_write_bs.etf"),
            [%{e1 | byte_size: e1.byte_size + 1}]
          )
        end

        assert_raise ArgumentError, ~r/mismatched l3_sha256 digest/, fn ->
          CodegenGolden.write_snapshot_entries!(
            Path.join(tmp_dir, "bad_write_sha.etf"),
            [%{e1 | l3_sha256: String.duplicate("0", 64)}]
          )
        end

        # Unsupported option values, invalid uninterned-atom wrappers, and colliding option maps fail on write.
        for bad_opt_val <- [
              fn x -> x end,
              make_ref(),
              %DarkFlameMaster.Mojo{code: "x"},
              [1 | 2],
              <<1::3>>,
              {:__dfm_uninterned_atom__, "nil"},
              {:__dfm_uninterned_atom__, "true"},
              {:__dfm_uninterned_atom__, "false"},
              {:__dfm_uninterned_atom__, <<255>>},
              {:__dfm_uninterned_atom__, String.duplicate("a", 256)},
              {:__dfm_uninterned_atom__, String.duplicate("a\u0301", 128)},
              {:__dfm_uninterned_atom__, 123},
              {{:__dfm_uninterned_atom__, "__dfm_uninterned_atom__"}, "foo"},
              %{{:__dfm_uninterned_atom__, "__struct__"} => :foo},
              %{:cpu => 1, {:__dfm_uninterned_atom__, "cpu"} => 2},
              %{{:cpu} => 1, {{:__dfm_uninterned_atom__, "cpu"}} => 2},
              %{%{:cpu => 1} => :a, %{{:__dfm_uninterned_atom__, "cpu"} => 1} => :b}
            ] do
          bad_entry = %{e1 | opts: [bad: bad_opt_val]}

          assert_raise ArgumentError,
                       ~r/unsupported|improper|invalid uninterned atom wrapper|colliding encoded option map key/,
                       fn ->
                         CodegenGolden.write_snapshot_entries!(
                           Path.join(tmp_dir, "bad_opt.etf"),
                           [bad_entry]
                         )
                       end
        end

        # Valid baseline wire payload to mutate for strict decode validation checks.
        valid_path = Path.join(tmp_dir, "valid.etf")
        CodegenGolden.write_snapshot_entries!(valid_path, [e1])
        valid_bin = File.read!(valid_path)

        # 1. Trailing bytes and truncated/corrupt ETF rejected by [:safe, :used].
        trailing_path = Path.join(tmp_dir, "trailing.etf")
        File.write!(trailing_path, valid_bin <> <<0, 1, 2>>)

        assert_raise ArgumentError, ~r/trailing bytes/, fn ->
          CodegenGolden.read_snapshot!(trailing_path)
        end

        truncated_path = Path.join(tmp_dir, "truncated.etf")
        File.write!(truncated_path, binary_part(valid_bin, 0, div(byte_size(valid_bin), 2)))

        assert_raise ArgumentError, ~r/failed to safely decode golden snapshot/, fn ->
          CodegenGolden.read_snapshot!(truncated_path)
        end

        corrupt_path = Path.join(tmp_dir, "corrupt.etf")
        File.write!(corrupt_path, <<131, 99, 0>>)

        assert_raise ArgumentError, ~r/failed to safely decode golden snapshot/, fn ->
          CodegenGolden.read_snapshot!(corrupt_path)
        end

        {"dfm_golden_snapshot_v2", [wire_e1]} = :erlang.binary_to_term(valid_bin, [:safe])
        long_atom_str = String.duplicate("a", 256)
        combining_overlong_str = String.duplicate("a\u0301", 128)
        uninterned_dup_key = "dfm_uninterned_dup_map_key_" <> rand_hex

        # 2. Pre-v2 / malformed top-level payloads, duplicate decoded IDs, and invalid fields.
        bad_payloads = [
          {"pre_v1_list", [wire_e1], ~r/invalid or unsupported golden snapshot payload/},
          {"v1_legacy_payload", {"dfm_golden_snapshot_v1", [wire_e1]},
           ~r/invalid or unsupported golden snapshot payload/},
          {"improper_entries_list", {"dfm_golden_snapshot_v2", [wire_e1 | 1]},
           ~r/invalid improper list for snapshot entries/},
          {"dup_decoded_id", {"dfm_golden_snapshot_v2", [wire_e1, wire_e1]},
           ~r/duplicate case ID in decoded golden snapshot/},
          {"extra_string_key", {"dfm_golden_snapshot_v2", [Map.put(wire_e1, "extra", 1)]},
           ~r/unexpected keys in decoded golden snapshot entry/},
          {"extra_atom_key", {"dfm_golden_snapshot_v2", [Map.put(wire_e1, :ok, true)]},
           ~r/unexpected keys in decoded golden snapshot entry/},
          {"non_string_id", {"dfm_golden_snapshot_v2", [%{wire_e1 | "id" => 123}]},
           ~r/invalid id/},
          {"empty_id", {"dfm_golden_snapshot_v2", [%{wire_e1 | "id" => ""}]}, ~r/invalid id/},
          {"reserved_nil_id", {"dfm_golden_snapshot_v2", [%{wire_e1 | "id" => "nil"}]},
           ~r/invalid id/},
          {"reserved_true_kind", {"dfm_golden_snapshot_v2", [%{wire_e1 | "kind" => "true"}]},
           ~r/invalid kind/},
          {"reserved_false_target",
           {"dfm_golden_snapshot_v2", [%{wire_e1 | "target" => "false"}]}, ~r/invalid target/},
          {"reserved_nil_opt_key",
           {"dfm_golden_snapshot_v2", [%{wire_e1 | "opts" => [{"nil", {"int", 1}}]}]},
           ~r/invalid option key/},
          {"invalid_utf8_opt_key",
           {"dfm_golden_snapshot_v2", [%{wire_e1 | "opts" => [{<<255>>, {"int", 1}}]}]},
           ~r/invalid option key/},
          {"overlong_opt_key",
           {"dfm_golden_snapshot_v2", [%{wire_e1 | "opts" => [{long_atom_str, {"int", 1}}]}]},
           ~r/invalid option key/},
          {"improper_opts_list",
           {"dfm_golden_snapshot_v2", [%{wire_e1 | "opts" => [{"device", {"atom", "cpu"}} | 1]}]},
           ~r/invalid improper list for opts/},
          {"bad_opt_tag",
           {"dfm_golden_snapshot_v2", [%{wire_e1 | "opts" => [{"device", {"atom", 42}}]}]},
           ~r/invalid encoded option value/},
          {"raw_opt_tag",
           {"dfm_golden_snapshot_v2", [%{wire_e1 | "opts" => [{"device", {"raw", 1}}]}]},
           ~r/invalid encoded option value/},
          {"reserved_nil_opt_atom",
           {"dfm_golden_snapshot_v2", [%{wire_e1 | "opts" => [{"device", {"atom", "nil"}}]}]},
           ~r/invalid encoded atom option value/},
          {"reserved_true_opt_atom",
           {"dfm_golden_snapshot_v2", [%{wire_e1 | "opts" => [{"device", {"atom", "true"}}]}]},
           ~r/invalid encoded atom option value/},
          {"reserved_false_opt_atom",
           {"dfm_golden_snapshot_v2", [%{wire_e1 | "opts" => [{"device", {"atom", "false"}}]}]},
           ~r/invalid encoded atom option value/},
          {"invalid_utf8_opt_atom",
           {"dfm_golden_snapshot_v2", [%{wire_e1 | "opts" => [{"device", {"atom", <<255>>}}]}]},
           ~r/invalid encoded atom option value/},
          {"overlong_opt_atom",
           {"dfm_golden_snapshot_v2",
            [%{wire_e1 | "opts" => [{"device", {"atom", long_atom_str}}]}]},
           ~r/invalid encoded atom option value/},
          {"combining_overlong_opt_atom",
           {"dfm_golden_snapshot_v2",
            [%{wire_e1 | "opts" => [{"device", {"atom", combining_overlong_str}}]}]},
           ~r/invalid encoded atom option value/},
          {"improper_opt_list",
           {"dfm_golden_snapshot_v2",
            [%{wire_e1 | "opts" => [{"device", {"list", [{"int", 1} | 2]}}]}]},
           ~r/invalid improper list for option list/},
          {"improper_opt_map",
           {"dfm_golden_snapshot_v2",
            [%{wire_e1 | "opts" => [{"device", {"map", [{{"int", 1}, {"int", 2}} | 3]}}]}]},
           ~r/invalid improper list for option map/},
          {"dup_opt_map_keys",
           {"dfm_golden_snapshot_v2",
            [
              %{
                wire_e1
                | "opts" => [
                    {"device", {"map", [{{"int", 1}, {"int", 2}}, {{"int", 1}, {"int", 3}}]}}
                  ]
              }
            ]}, ~r/duplicate decoded option map key/},
          {"dup_opt_map_uninterned_atom_keys",
           {"dfm_golden_snapshot_v2",
            [
              %{
                wire_e1
                | "opts" => [
                    {"device",
                     {"map",
                      [
                        {{"atom", uninterned_dup_key}, {"int", 1}},
                        {{"atom", uninterned_dup_key}, {"int", 2}}
                      ]}}
                  ]
              }
            ]}, ~r/duplicate decoded option map key/},
          {"reserved_uninterned_atom_tuple",
           {"dfm_golden_snapshot_v2",
            [
              %{
                wire_e1
                | "opts" => [
                    {"device", {"tuple", [{"atom", "__dfm_uninterned_atom__"}, {"bin", "foo"}]}}
                  ]
              }
            ]}, ~r/unsupported reserved uninterned atom tuple/},
          {"reserved_uninterned_atom_tuple_non_bin",
           {"dfm_golden_snapshot_v2",
            [
              %{
                wire_e1
                | "opts" => [
                    {"device", {"tuple", [{"atom", "__dfm_uninterned_atom__"}, {"int", 42}]}}
                  ]
              }
            ]}, ~r/unsupported reserved uninterned atom tuple/},
          {"decoded_struct_map",
           {"dfm_golden_snapshot_v2",
            [
              %{
                wire_e1
                | "opts" => [
                    {"device",
                     {"map",
                      [
                        {{"atom", "__struct__"}, {"atom", "Elixir.DarkFlameMaster.Mojo"}},
                        {{"atom", "code"}, {"bin", "x"}}
                      ]}}
                  ]
              }
            ]}, ~r/unsupported :__struct__ key in decoded option map/},
          {"non_string_stage_tag",
           {"dfm_golden_snapshot_v2", [%{wire_e1 | "stage_tags" => [42]}]},
           ~r/invalid stage_tag/},
          {"reserved_nil_stage_tag",
           {"dfm_golden_snapshot_v2", [%{wire_e1 | "stage_tags" => ["nil"]}]},
           ~r/invalid stage_tag/},
          {"invalid_utf8_stage_tag",
           {"dfm_golden_snapshot_v2", [%{wire_e1 | "stage_tags" => [<<255>>]}]},
           ~r/invalid stage_tag/},
          {"overlong_stage_tag",
           {"dfm_golden_snapshot_v2", [%{wire_e1 | "stage_tags" => [long_atom_str]}]},
           ~r/invalid stage_tag/},
          {"improper_stage_tags",
           {"dfm_golden_snapshot_v2", [%{wire_e1 | "stage_tags" => ["fused_elem" | 1]}]},
           ~r/invalid improper list for stage_tags/},
          {"bad_l3_digest", {"dfm_golden_snapshot_v2", [%{wire_e1 | "l3_sha256" => "not_hex"}]},
           ~r/invalid l3_sha256 digest/},
          {"mismatched_l3_digest",
           {"dfm_golden_snapshot_v2", [%{wire_e1 | "l3_sha256" => String.duplicate("0", 64)}]},
           ~r/mismatched l3_sha256 digest/},
          {"bad_l1_digest", {"dfm_golden_snapshot_v2", [%{wire_e1 | "l1_sha256" => "UPPER"}]},
           ~r/invalid l1_sha256 digest/},
          {"negative_byte_size", {"dfm_golden_snapshot_v2", [%{wire_e1 | "byte_size" => -1}]},
           ~r/invalid byte_size/},
          {"mismatched_byte_size",
           {"dfm_golden_snapshot_v2", [%{wire_e1 | "byte_size" => e1.byte_size + 1}]},
           ~r/mismatched byte_size/}
        ]

        for {name, payload, pattern} <- bad_payloads do
          p = Path.join(tmp_dir, "#{name}.etf")
          File.write!(p, :erlang.term_to_binary(payload, [:deterministic]))

          assert_raise ArgumentError, pattern, fn ->
            CodegenGolden.read_snapshot!(p)
          end
        end
      after
        File.rm_rf(tmp_dir)
      end
    end
  end

  describe "AST stage-table census across graph.ex, codegen/gpu.ex, codegen/cpu.ex, and donation.ex" do
    test "stage tag sets match the declared universe with explicit exclusions" do
      universe = MapSet.new(CodegenGolden.all_stage_tags())
      assert MapSet.size(universe) == 50

      graph_path = Path.join(@root, "lib/dark_flame_master/graph.ex")
      gpu_path = Path.join(@root, "lib/dark_flame_master/codegen/gpu.ex")
      cpu_path = Path.join(@root, "lib/dark_flame_master/codegen/cpu.ex")
      donation_path = Path.join(@root, "lib/dark_flame_master/donation.ex")

      graph_in = CodegenGolden.extract_stage_clauses(graph_path, :stage_input_ids, 1)
      donation_w = CodegenGolden.extract_stage_clauses(donation_path, :stage_writes, 1)
      donation_r = CodegenGolden.extract_stage_clauses(donation_path, :stage_reads, 1)
      donation_all_r = CodegenGolden.extract_stage_clauses(donation_path, :stage_all_reads, 1)
      gpu_w = CodegenGolden.extract_stage_clauses(gpu_path, :stage_writes, 1)
      gpu_r = CodegenGolden.extract_stage_clauses(gpu_path, :stage_reads, 1)
      gpu_emit = CodegenGolden.extract_stage_clauses(gpu_path, :emit_stage_kernel, 4)
      cpu_tree = CodegenGolden.extract_stage_clauses(cpu_path, :emit_stage_tree, 4)
      cpu_emit_opts = CodegenGolden.extract_stage_clauses(cpu_path, :emit_stage_with_opts, 4)
      cpu_emit = CodegenGolden.extract_stage_clauses(cpu_path, :emit_stage, 3)

      assert_no_duplicate_tags!(graph_in, "graph.ex stage_input_ids/1")
      assert_no_duplicate_tags!(donation_w, "donation.ex stage_writes/1")
      assert_no_duplicate_tags!(donation_r, "donation.ex stage_reads/1")
      assert_no_duplicate_tags!(donation_all_r, "donation.ex stage_all_reads/1")
      assert_no_duplicate_tags!(gpu_w, "gpu.ex stage_writes/1")
      assert_no_duplicate_tags!(gpu_r, "gpu.ex stage_reads/1")
      assert_no_duplicate_tags!(gpu_emit, "gpu.ex emit_stage_kernel/4")
      assert_no_duplicate_tags!(cpu_tree, "cpu.ex emit_stage_tree/4")
      assert_no_duplicate_tags!(cpu_emit_opts, "cpu.ex emit_stage_with_opts/4")
      assert_no_duplicate_tags!(cpu_emit, "cpu.ex emit_stage/3")

      host_only = MapSet.new([:io_call, :runtime_call])
      gpu_only = MapSet.new([:qkv_post, :top_k, :weighted_combine])
      control_flow = MapSet.new([:cond, :while])

      assert tag_set(graph_in) == universe
      assert tag_set(donation_w) == universe
      assert tag_set(donation_all_r) == control_flow
      assert tag_set(donation_r) == MapSet.difference(universe, control_flow)

      expected_gpu = MapSet.difference(universe, host_only)
      assert tag_set(gpu_w) == expected_gpu
      assert tag_set(gpu_r) == expected_gpu
      assert tag_set(gpu_emit) == expected_gpu

      expected_cpu = MapSet.difference(universe, MapSet.union(host_only, gpu_only))
      assert tag_set(cpu_tree) == control_flow
      assert tag_set(cpu_emit_opts) == MapSet.new([:conv, :dot, :dot_fused])
      assert MapSet.disjoint?(tag_set(cpu_tree), tag_set(cpu_emit_opts))
      assert MapSet.disjoint?(tag_set(cpu_tree), tag_set(cpu_emit))
      assert MapSet.disjoint?(tag_set(cpu_emit_opts), tag_set(cpu_emit))

      assert tag_set(cpu_tree)
             |> MapSet.union(tag_set(cpu_emit_opts))
             |> MapSet.union(tag_set(cpu_emit)) == expected_cpu
    end

    test "gpu.ex and donation.ex shared stage_writes/1 and stage_reads/1 clauses (heads, guards, bodies) are AST-equal" do
      gpu_path = Path.join(@root, "lib/dark_flame_master/codegen/gpu.ex")
      donation_path = Path.join(@root, "lib/dark_flame_master/donation.ex")

      gpu_w = Map.new(CodegenGolden.extract_stage_clauses(gpu_path, :stage_writes, 1))
      don_w = Map.new(CodegenGolden.extract_stage_clauses(donation_path, :stage_writes, 1))

      for {tag, gpu_clause} <- gpu_w do
        don_clause = Map.fetch!(don_w, tag)

        assert gpu_clause === don_clause,
               "stage_writes/1 AST drift between gpu.ex and donation.ex for #{inspect(tag)}:\n" <>
                 "gpu.ex:      #{format_clause(gpu_clause)}\n" <>
                 "donation.ex: #{format_clause(don_clause)}"
      end

      gpu_r = Map.new(CodegenGolden.extract_stage_clauses(gpu_path, :stage_reads, 1))
      don_r = Map.new(CodegenGolden.extract_stage_clauses(donation_path, :stage_reads, 1))

      shared_read_tags =
        MapSet.intersection(MapSet.new(Map.keys(gpu_r)), MapSet.new(Map.keys(don_r)))

      assert MapSet.size(shared_read_tags) == 46

      for tag <- shared_read_tags do
        gpu_clause = Map.fetch!(gpu_r, tag)
        don_clause = Map.fetch!(don_r, tag)

        assert gpu_clause === don_clause,
               "stage_reads/1 AST drift between gpu.ex and donation.ex for #{inspect(tag)}:\n" <>
                 "gpu.ex:      #{format_clause(gpu_clause)}\n" <>
                 "donation.ex: #{format_clause(don_clause)}"
      end
    end
  end

  defp tag_set(clauses), do: clauses |> Enum.map(&elem(&1, 0)) |> MapSet.new()

  defp format_clause(%{args: args, guards: guards, body: body}) do
    args_str = Enum.map_join(args, ", ", &Macro.to_string/1)
    guard_str = if guards == nil, do: "", else: " when #{Macro.to_string(guards)}"
    "(#{args_str})#{guard_str} -> #{Macro.to_string(body)}"
  end

  defp assert_no_duplicate_tags!(clauses, label) do
    tags = Enum.map(clauses, &elem(&1, 0))
    dups = tags -- Enum.uniq(tags)
    assert dups == [], "Duplicate stage tags in #{label}: #{inspect(dups)}"
  end

  defp assert_gpu_structural_invariants!(case_id, mojo) do
    defined_fns =
      Regex.scan(~r/^def ([A-Za-z0-9_]+)\s*[\(\[]/m, mojo)
      |> Enum.map(fn [_, name] -> name end)
      |> MapSet.new()

    # Every compiled or directly enqueued kernel symbol must have a top-level `def`.
    compiled_refs =
      Regex.scan(
        ~r/(?:compile_function|enqueue_function)\[([A-Za-z0-9_]+)(?:\[|,|\])/,
        mojo
      )
      |> Enum.map(fn [_, name] -> name end)
      |> Enum.uniq()

    for sym <- compiled_refs do
      assert MapSet.member?(defined_fns, sym),
             "Undefined GPU kernel symbol #{sym} referenced in #{case_id}"
    end

    # Cached function pointer struct fields `_fn_0.._fn_{k-1}` must be contiguous from 0.
    fn_indices =
      Regex.scan(~r/^\s+var _fn_(\d+): UInt64$/m, mojo)
      |> Enum.map(fn [_, idx] -> String.to_integer(idx) end)

    if fn_indices != [] do
      assert fn_indices == Enum.to_list(0..(length(fn_indices) - 1)),
             "Non-contiguous cached GPU function indices in #{case_id}: #{inspect(fn_indices)}"
    end

    {length(compiled_refs), length(fn_indices)}
  end
end
