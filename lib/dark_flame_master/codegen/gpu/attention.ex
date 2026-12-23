defmodule DarkFlameMaster.Codegen.GPU.Attention do
  @moduledoc false

  alias DarkFlameMaster.{BufferPlan, SymDim, Types}

  import DarkFlameMaster.Codegen.GPU.Common

  import DarkFlameMaster.Codegen.GPU.LibCore,
    only: [arch_is_apple_expr: 0]

  @block_1d 256

  @doc false
  def collect_stage_fa_intervals(
        {:flash_attention, st},
        idx,
        apple_fb?,
        apple_m5_mma?,
        apple_gpu?
      ) do
    bw = Types.byte_width(st.type)
    b = Map.get(st, :batch, 1)
    h_kv = Map.get(st, :kv_heads, st.heads)
    s_kv = Map.get(st, :kv_seq, st.seq)

    cond do
      use_flash_decode?(st) ->
        gqa_grouped? = use_flash_decode_gqa?(st, apple_gpu?)

        if flash_decode_single_split?(st, apple_gpu?, gqa_grouped?) do
          []
        else
          rows = SymDim.mul(SymDim.mul(b, st.heads), st.seq)
          max_splits = flash_decode_max_splits(st, apple_gpu?, gqa_grouped?)
          slots = SymDim.mul(rows, max_splits)

          po_bytes =
            SymDim.align_up(
              SymDim.mul(SymDim.mul(SymDim.max_one(slots), st.head_dim), 4),
              256
            )

          pml_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(slots), 8), 256)

          [
            {{:fa, st.id, :part_o}, idx, idx, po_bytes},
            {{:fa, st.id, :part_ml}, idx, idx, pml_bytes}
          ]
        end

      true ->
        prefill_intervals =
          cond do
            apple_fb? ->
              bh = SymDim.mul(b, st.heads)
              bhkv = SymDim.mul(b, h_kv)
              hss_size = SymDim.mul(SymDim.mul(bh, st.seq), s_kv)
              hss_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(hss_size), bw), 256)
              qo_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(st.size), bw), 256)
              kv_size = SymDim.mul(SymDim.mul(bhkv, s_kv), st.head_dim)
              kv_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(kv_size), bw), 256)

              qkv_intervals =
                [
                  if(fa_bshd_layout?(st.q_layout), do: {{:fa, st.id, :q}, idx, idx, qo_bytes}),
                  if(fa_bshd_layout?(st.k_layout), do: {{:fa, st.id, :k}, idx, idx, kv_bytes}),
                  if(fa_bshd_layout?(st.v_layout), do: {{:fa, st.id, :v}, idx, idx, kv_bytes}),
                  if(fa_bshd_layout?(st.o_layout), do: {{:fa, st.id, :o}, idx, idx, qo_bytes})
                ]
                |> Enum.reject(&is_nil/1)

              qkv_intervals ++
                [
                  {{:fa, st.id, :scores}, idx, idx, hss_bytes},
                  {{:fa, st.id, :probs}, idx, idx, hss_bytes}
                ]

            use_apple_m5_flash_prefill?(st, apple_m5_mma?) ->
              []

            true ->
              qo_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(st.size), bw), 256)
              bhkv = SymDim.mul(b, h_kv)
              kv_size = SymDim.mul(SymDim.mul(bhkv, s_kv), st.head_dim)
              kv_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(kv_size), bw), 256)

              [
                if(not fa_bshd_layout?(st.q_layout), do: {{:fa, st.id, :q}, idx, idx, qo_bytes}),
                if(not fa_bshd_layout?(st.k_layout), do: {{:fa, st.id, :k}, idx, idx, kv_bytes}),
                if(not fa_bshd_layout?(st.v_layout), do: {{:fa, st.id, :v}, idx, idx, kv_bytes}),
                if(not fa_bshd_layout?(st.o_layout), do: {{:fa, st.id, :o}, idx, idx, qo_bytes})
              ]
              |> Enum.reject(&is_nil/1)
          end

        # Workaround for NVIDIA FA2 split-K dynamic s_q decode bug (#7324):
        # https://github.com/modular/modular/issues/7324
        # Size split-K decode scratch for s_q <= 8 so dynamic decode uses FlashDecode.
        dyn_decode_intervals =
          if dynamic_flash_decode_guard?(st, apple_fb?, apple_m5_mma?) and
               not flash_decode_single_split?(st, apple_gpu?, false) do
            decode_rows = SymDim.mul(SymDim.mul(b, st.heads), 8)
            max_splits = flash_decode_max_splits(st, apple_gpu?, false)
            slots = SymDim.mul(decode_rows, max_splits)

            po_bytes =
              SymDim.align_up(
                SymDim.mul(SymDim.mul(SymDim.max_one(slots), st.head_dim), 4),
                256
              )

            pml_bytes = SymDim.align_up(SymDim.mul(SymDim.max_one(slots), 8), 256)

            [
              {{:fa, st.id, :part_o}, idx, idx, po_bytes},
              {{:fa, st.id, :part_ml}, idx, idx, pml_bytes}
            ]
          else
            []
          end

        prefill_intervals ++ dyn_decode_intervals
    end
  end

  def collect_stage_fa_intervals(_stage, _idx, _apple_fb?, _apple_m5_mma?, _apple_gpu?), do: []

  defp decode_min_vec(d) when is_integer(d) do
    cond do
      d <= 32 -> 1
      d <= 64 -> 2
      d <= 128 -> 4
      true -> 8
    end
  end

  defp flash_decode_d_eligible?(st) do
    d = st.head_dim
    is_integer(d) and d >= 8 and d <= 256 and rem(d, decode_min_vec(d)) == 0
  end

  defp use_flash_decode?(st) do
    Map.get(st, :mask_kind) == :kv_mask or
      (SymDim.static_int?(st.seq) and st.seq >= 1 and st.seq <= 8 and
         flash_decode_d_eligible?(st))
  end

  # Workaround for NVIDIA FA2 split-K decode applying exp() to log2-domain qk_max:
  # https://github.com/modular/modular/issues/7324
  defp dynamic_flash_decode_guard?(st, apple_fb?, apple_m5_mma?) do
    not apple_fb? and not use_apple_m5_flash_prefill?(st, apple_m5_mma?) and
      not use_flash_decode?(st) and not SymDim.static_int?(st.seq) and
      flash_decode_d_eligible?(st)
  end

  # Workaround for Apple Metal flash_attention leaking masked V mean on fully-masked rows:
  # https://github.com/modular/modular/issues/8134
  defp apple_masked_fa_guard?(st) do
    st.mask_kind == :bias_mask
  end

  defp emit_flash_attention_call(st, mask_ctor, scale_lit, b_e, sq_e, skv_e, hq_e, d_e, group_e) do
    fa_call =
      "flash_attention(_fao_#{st.id}, _faq_#{st.id}, _fak_#{st.id}, _fav_#{st.id}, #{mask_ctor}, #{scale_lit}, ctx[])"

    naive_call =
      "mha_gpu_naive(_faq_#{st.id}, _fak_#{st.id}, _fav_#{st.id}, #{mask_ctor}, _fao_#{st.id}, #{scale_lit}, #{b_e}, #{sq_e}, #{skv_e}, #{hq_e}, #{d_e}, #{group_e}, ctx[])"

    fa_exec = wrap_hip_fa_exec(st.id, fa_call)
    naive_exec = wrap_hip_fa_exec(st.id, naive_call)

    base_dispatch =
      case st.type do
        {:f, 16} ->
          """
          comptime if #{arch_eq_expr("nvidia", "sm_90")}:
                      #{String.replace(naive_exec, "\n", "\n    ")}
                  else:
                      #{String.replace(fa_exec, "\n", "\n    ")}
          """
          |> String.trim_trailing()

        {:bf, 16} ->
          """
          comptime if #{arch_eq_expr("amdgpu", "mi300x")} or #{arch_eq_expr("amdgpu", "gfx942")} or #{arch_is_gfx10_expr()}:
                      #{String.replace(naive_exec, "\n", "\n    ")}
                  else:
                      #{String.replace(fa_exec, "\n", "\n    ")}
          """
          |> String.trim_trailing()

        _ ->
          fa_exec
      end

    # Fallback guard for non-decode-eligible head_dim on Apple Metal with :bias_mask (#8134):
    # https://github.com/modular/modular/issues/8134
    if st.mask_kind == :bias_mask and not flash_decode_d_eligible?(st) do
      """
      comptime if #{arch_is_apple_expr()}:
                  #{String.replace(naive_exec, "\n", "\n    ")}
              else:
                  #{String.replace(base_dispatch, "\n", "\n    ")}
      """
      |> String.trim_trailing()
    else
      base_dispatch
    end
  end

  defp wrap_hip_fa_exec(st_id, call_str) do
    """
    if ctx[].api() == "hip":
                ctx[].synchronize()
                if st[]._fa_warmed_#{st_id}.load() == Int32(0):
                    #{call_str}
                    ctx[].synchronize()
                    st[]._fa_warmed_#{st_id}.store(Int32(1))
            #{call_str}
            if ctx[].api() == "hip":
                ctx[].synchronize()
    """
    |> String.trim_trailing()
  end

  defp fa_bshd_layout?(layout), do: layout in [:shd, :bshd]

  defp use_apple_m5_flash_prefill?(st, apple_m5_mma?) do
    apple_m5_mma? and
      not use_flash_decode?(st) and
      st.type in [{:bf, 16}, {:f, 16}, {:f, 32}] and
      st.head_dim in [64, 128] and
      st.mask_kind in [:causal, :none] and
      Map.get(st, :mask) == nil and
      st.k_layout not in [:hds, :bhds]
  end

  @doc false
  def emit_gpu_flash_attention(st, scratch, cg_ctx) do
    if use_flash_decode?(st) do
      emit_gpu_flash_decode(st, scratch, cg_ctx)
    else
      {prefill_kernel, prefill_launch} =
        cond do
          cg_ctx.apple_fb? ->
            emit_gpu_flash_attention_apple_fb(st, scratch)

          use_apple_m5_flash_prefill?(st, cg_ctx.apple_m5_mma?) ->
            emit_gpu_flash_attention_apple_m5(st)

          true ->
            emit_gpu_flash_attention_max(st, scratch)
        end

      # Workaround for NVIDIA FA2 split-K dynamic s_q decode applying exp() to log2-domain qk_max:
      # https://github.com/modular/modular/issues/7324
      if dynamic_flash_decode_guard?(st, cg_ctx.apple_fb?, cg_ctx.apple_m5_mma?) do
        {_, decode_launch} = emit_gpu_flash_decode(st, scratch, cg_ctx, max_sq_cap: 8)
        sq_e = BufferPlan.to_mojo_int(st.seq)

        launch =
          """
                  if #{sq_e} <= 8:
          #{indent_gpu_block(decode_launch, "    ")}
                  else:
          #{indent_gpu_block(prefill_launch, "    ")}
          """
          |> String.trim_trailing()

        {prefill_kernel, launch}
      else
        {prefill_kernel, prefill_launch}
      end
    end
  end

  defp emit_gpu_flash_attention_apple_m5(st) do
    dt = Types.mojo_dtype(st.type)
    scale_lit = Types.format_literal(st.scale, {:f, 32})
    b = Map.get(st, :batch, 1)
    h_q = st.heads
    h_kv = Map.get(st, :kv_heads, h_q)
    s_q = st.seq
    s_kv = Map.get(st, :kv_seq, s_q)
    d = st.head_dim
    group = div(h_q, h_kv)

    g_warps =
      cond do
        rem(group, 4) == 0 -> 4
        rem(group, 2) == 0 -> 2
        true -> 1
      end

    bm = div(4, g_warps) * 16
    hq_groups = div(h_q, g_warps)
    bh_groups = SymDim.mul(b, hq_groups)

    gx_e = BufferPlan.to_mojo_int(SymDim.ceil_div(s_q, bm))

    gy_e =
      if SymDim.static_int?(bh_groups) do
        Integer.to_string(min(bh_groups, 65_535))
      else
        "min(#{BufferPlan.to_mojo_int(bh_groups)}, 65535)"
      end

    b_e = BufferPlan.to_mojo_int(b)
    sq_e = BufferPlan.to_mojo_int(s_q)
    skv_e = BufferPlan.to_mojo_int(s_kv)
    q_bshd_str = if fa_bshd_layout?(st.q_layout), do: "True", else: "False"
    k_bshd_str = if fa_bshd_layout?(st.k_layout), do: "True", else: "False"
    v_bshd_str = if fa_bshd_layout?(st.v_layout), do: "True", else: "False"
    o_bshd_str = if fa_bshd_layout?(st.o_layout), do: "True", else: "False"
    causal_str = if st.mask_kind == :causal, do: "True", else: "False"

    launch =
      "        ctx[].enqueue_function[_dfm_gpu_flash_prefill_apple_m5[#{dt}, #{d}, #{g_warps}, #{q_bshd_str}, #{k_bshd_str}, #{v_bshd_str}, #{o_bshd_str}, #{causal_str}]](d_#{st.q}, d_#{st.k}, d_#{st.v}, d_#{st.out_node}, Int32(#{b_e}), Int32(#{h_q}), Int32(#{h_kv}), Int32(#{sq_e}), Int32(#{skv_e}), #{scale_lit}, grid_dim=(#{gx_e}, #{gy_e}), block_dim=128)"
      |> guard_launch([b, s_q, s_kv])

    {"", launch}
  end

  defp use_flash_decode_gqa?(st, apple_gpu?) do
    h_q = st.heads
    h_kv = Map.get(st, :kv_heads, h_q)
    s_kv = Map.get(st, :kv_seq, st.seq)
    k_tr? = Map.get(st, :k_layout) in [:hds, :bhds]
    has_bias? = st.mask_kind == :bias_mask and not is_nil(Map.get(st, :mask))

    not apple_gpu? and
      not (SymDim.static_int?(s_kv) and s_kv <= 128) and
      SymDim.static_eq?(st.seq, 1) and
      is_integer(h_q) and is_integer(h_kv) and h_kv > 0 and rem(h_q, h_kv) == 0 and
      div(h_q, h_kv) >= 2 and div(h_q, h_kv) <= 8 and
      not k_tr? and not has_bias? and
      is_integer(st.head_dim) and st.head_dim >= 8 and st.head_dim <= 256 and
      rem(st.head_dim, decode_min_vec(st.head_dim)) == 0
  end

  defp flash_decode_single_split?(st, apple_gpu?, gqa_grouped?) do
    s_kv = Map.get(st, :kv_seq, st.seq)
    has_mask? = st.mask_kind == :kv_mask and not is_nil(Map.get(st, :mask))

    base_single? =
      if apple_gpu? do
        SymDim.static_int?(s_kv) and
          (s_kv < 128 or (has_mask? and s_kv <= 2048 and st.head_dim <= 256))
      else
        SymDim.static_int?(s_kv) and s_kv <= 128
      end

    base_single? or flash_decode_max_splits(st, apple_gpu?, gqa_grouped?) <= 1
  end

  defp flash_decode_max_splits(st, apple_gpu?, gqa_grouped?) do
    s_kv = Map.get(st, :kv_seq, st.seq)

    if apple_gpu? do
      if SymDim.static_int?(s_kv), do: min(16, max(1, div(s_kv + 63, 64))), else: 16
    else
      b = Map.get(st, :batch, 1)
      h_q = st.heads
      h_kv = Map.get(st, :kv_heads, h_q)
      s_q = st.seq

      if gqa_grouped? do
        cta_x = SymDim.mul(b, h_kv)

        cta_cap =
          if SymDim.static_int?(cta_x), do: min(64, max(1, div(512 + cta_x - 1, cta_x))), else: 64

        kv_cap =
          if SymDim.static_int?(s_kv) do
            mc = if s_kv < 2048, do: 32, else: 64
            max(1, div(s_kv + mc - 1, mc))
          else
            64
          end

        min(cta_cap, kv_cap)
      else
        bh = SymDim.mul(b, h_q)
        cta_x = SymDim.mul(bh, s_q)

        cta_cap =
          cond do
            SymDim.static_int?(cta_x) -> min(32, max(1, div(512 + cta_x - 1, cta_x)))
            SymDim.static_int?(bh) -> min(32, max(1, div(512 + bh - 1, bh)))
            true -> 32
          end

        kv_cap = if SymDim.static_int?(s_kv), do: max(1, div(s_kv + 63, 64)), else: 32
        min(cta_cap, kv_cap)
      end
    end
  end

  defp fa_bias_strides(mask_mode, h_q, s_q, s_kv) do
    sq_skv = SymDim.mul(s_q, s_kv)

    case mask_mode do
      :full -> {SymDim.mul(h_q, sq_skv), sq_skv, s_kv, h_q}
      :col -> {0, 0, 0, 1}
      :head_col -> {0, s_kv, 0, h_q}
      :seq_col -> {0, 0, s_kv, 1}
      :batch_col -> {s_kv, 0, 0, 1}
      :batch_seq_col -> {sq_skv, 0, s_kv, 1}
      :head_seq_col -> {0, sq_skv, s_kv, h_q}
      _ -> {SymDim.mul(h_q, sq_skv), sq_skv, s_kv, h_q}
    end
  end

  defp fa_coord_elem(d) when is_integer(d), do: "Idx[#{d}]"
  defp fa_coord_elem(d), do: BufferPlan.to_mojo_int(d)

  defp fa_mask_setup(st, b, h_q, s_q, s_kv) do
    case st.mask_kind do
      :causal ->
        {"", "CausalMask()"}

      :bias_mask ->
        mask_type = Map.get(st, :mask_type) || st.type
        mask_sc = Types.mojo_scalar(mask_type)
        mask_mode = Map.get(st, :mask_mode, :full)
        {sb, sh, sq, h_dim} = fa_bias_strides(mask_mode, h_q, s_q, s_kv)

        m_layout =
          "TileLayout(Coord(#{fa_coord_elem(b)}, #{fa_coord_elem(h_dim)}, #{fa_coord_elem(s_q)}, #{fa_coord_elem(s_kv)}), Coord(#{fa_coord_elem(sb)}, #{fa_coord_elem(sh)}, #{fa_coord_elem(sq)}, Idx[1]))"

        decl =
          "        var _fam_#{st.id} = TileTensor(Pointer[#{mask_sc}, ImmAnyOrigin](unsafe_from_address=Int(d_#{st.mask}.unsafe_ptr())), #{m_layout})"

        {decl, "MaterializedMask(_fam_#{st.id})"}

      _ ->
        {"", "NullMask()"}
    end
  end

  defp emit_gpu_flash_decode(st, scratch, cg_ctx, opts \\ []) do
    apple_gpu? = Map.get(cg_ctx, :apple_gpu?, false)
    dt = Types.mojo_dtype(st.type)
    scale_lit = Types.format_literal(st.scale, {:f, 32})
    b = Map.get(st, :batch, 1)
    h_q = st.heads
    h_kv = Map.get(st, :kv_heads, h_q)
    s_q = st.seq
    s_kv = Map.get(st, :kv_seq, s_q)
    d = st.head_dim
    rows = SymDim.mul(SymDim.mul(b, h_q), s_q)
    rows_e = BufferPlan.to_mojo_int(rows)
    sq_e = BufferPlan.to_mojo_int(s_q)
    skv_e = BufferPlan.to_mojo_int(s_kv)
    q_bshd_str = if fa_bshd_layout?(st.q_layout), do: "True", else: "False"
    k_bshd_str = if fa_bshd_layout?(st.k_layout), do: "True", else: "False"
    v_bshd_str = if fa_bshd_layout?(st.v_layout), do: "True", else: "False"
    o_bshd_str = if fa_bshd_layout?(st.o_layout), do: "True", else: "False"
    k_tr_str = if st.k_layout in [:hds, :bhds], do: "True", else: "False"
    has_mask? = st.mask_kind == :kv_mask and not is_nil(Map.get(st, :mask))
    has_bias? = st.mask_kind == :bias_mask and not is_nil(Map.get(st, :mask))
    has_mask_str = if has_mask?, do: "True", else: "False"
    has_bias_str = if has_bias?, do: "True", else: "False"
    bias_type = if has_bias?, do: Map.get(st, :mask_type) || st.type, else: {:f, 32}
    bias_dt_str = Types.mojo_dtype(bias_type)
    bias_sc = Types.mojo_scalar(bias_type)

    mask_batched_str =
      if has_mask? and Map.get(st, :mask_batched?, false), do: "True", else: "False"

    causal_str = if st.mask_kind == :causal, do: "True", else: "False"

    force_single_split? = Keyword.get(opts, :force_single_split, false)
    max_sq_cap = Keyword.get(opts, :max_sq_cap)
    gqa_grouped? = not force_single_split? and use_flash_decode_gqa?(st, apple_gpu?)

    single_split? =
      force_single_split? or flash_decode_single_split?(st, apple_gpu?, gqa_grouped?)

    buf_arg =
      if force_single_split? do
        fn id -> "d_#{id}.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()" end
      else
        fn id -> "d_#{id}" end
      end

    mask_arg =
      if has_mask?,
        do: buf_arg.(st.mask),
        else: "Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(d_#{st.q}.unsafe_ptr()))"

    bias_arg =
      if has_bias?,
        do: buf_arg.(st.mask),
        else: "Pointer[#{bias_sc}, MutAnyOrigin](unsafe_from_address=Int(d_#{st.q}.unsafe_ptr()))"

    {mb_s, mh_s, mq_s} =
      if has_bias? do
        {sb, sh, sq, _hd} = fa_bias_strides(Map.get(st, :mask_mode, :full), h_q, s_q, s_kv)
        {BufferPlan.to_mojo_int(sb), BufferPlan.to_mojo_int(sh), BufferPlan.to_mojo_int(sq)}
      else
        {"0", "0", "0"}
      end

    split_block =
      if not force_single_split? and apple_gpu? and single_split? and SymDim.static_int?(s_kv) and
           s_kv >= 128,
         do: 512,
         else: 128

    {scratch_decls, split_expr_lines, po_arg, pml_arg, combine_lines} =
      if single_split? do
        dummy_f32 =
          "Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(d_#{st.out_node}.unsafe_ptr()))"

        {[], ["        var _ns_#{st.id} = 1"], dummy_f32, dummy_f32, []}
      else
        %{part_o: po_off, part_ml: pml_off} = Map.fetch!(scratch.fa_offsets, st.id)
        max_splits = flash_decode_max_splits(st, apple_gpu?, gqa_grouped?)

        alloc_rows =
          if is_integer(max_sq_cap),
            do: SymDim.mul(SymDim.mul(b, h_q), max_sq_cap),
            else: rows

        slots = SymDim.mul(alloc_rows, max_splits)
        po_cnt = BufferPlan.to_mojo_int(SymDim.mul(SymDim.max_one(slots), d))
        pml_cnt = BufferPlan.to_mojo_int(SymDim.mul(SymDim.max_one(slots), 2))
        comb_bd = 256

        decls = [
          "        var _fapo_#{st.id} = DeviceBuffer[DType.float32](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(po_off)}).unsafe_bitcast[Float32](), #{po_cnt}, owning=False)",
          "        var _fapml_#{st.id} = DeviceBuffer[DType.float32](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(pml_off)}).unsafe_bitcast[Float32](), #{pml_cnt}, owning=False)"
        ]

        ns_lines =
          cond do
            apple_gpu? ->
              [
                "        var _rows_#{st.id} = #{rows_e}",
                "        var _skv_#{st.id} = #{skv_e}",
                "        var _ns_#{st.id} = (_skv_#{st.id} + 63) // 64",
                "        var _nscap_#{st.id} = (512 + _rows_#{st.id} - 1) // _rows_#{st.id}",
                "        if _skv_#{st.id} >= 1024 and _rows_#{st.id} <= 64 and _nscap_#{st.id} < 16:",
                "            _nscap_#{st.id} = 16",
                "        if _ns_#{st.id} > _nscap_#{st.id}:",
                "            _ns_#{st.id} = _nscap_#{st.id}",
                "        if _ns_#{st.id} > #{max_splits}:",
                "            _ns_#{st.id} = #{max_splits}",
                "        if _skv_#{st.id} < 128 or _ns_#{st.id} < 1:",
                "            _ns_#{st.id} = 1"
              ]

            gqa_grouped? ->
              bhkv_e = BufferPlan.to_mojo_int(SymDim.mul(b, h_kv))

              [
                "        var _rows_#{st.id} = #{rows_e}",
                "        var _ctax_#{st.id} = #{bhkv_e}",
                "        var _skv_#{st.id} = #{skv_e}",
                "        var _mc_#{st.id} = 32 if _skv_#{st.id} < 2048 else 64",
                "        var _ns_#{st.id} = (_skv_#{st.id} + _mc_#{st.id} - 1) // _mc_#{st.id}",
                "        var _nscap_#{st.id} = (512 + _ctax_#{st.id} - 1) // _ctax_#{st.id}",
                "        if _ns_#{st.id} > _nscap_#{st.id}:",
                "            _ns_#{st.id} = _nscap_#{st.id}",
                "        if _ns_#{st.id} > #{max_splits}:",
                "            _ns_#{st.id} = #{max_splits}",
                "        if _skv_#{st.id} <= 128 or _ns_#{st.id} < 1:",
                "            _ns_#{st.id} = 1"
              ]

            true ->
              [
                "        var _rows_#{st.id} = #{rows_e}",
                "        var _skv_#{st.id} = #{skv_e}",
                "        var _ns_#{st.id} = (_skv_#{st.id} + 63) // 64",
                "        var _nscap_#{st.id} = (512 + _rows_#{st.id} - 1) // _rows_#{st.id}",
                "        if _ns_#{st.id} > _nscap_#{st.id}:",
                "            _ns_#{st.id} = _nscap_#{st.id}",
                "        if _ns_#{st.id} > #{max_splits}:",
                "            _ns_#{st.id} = #{max_splits}",
                "        if _skv_#{st.id} <= 128 or _ns_#{st.id} < 1:",
                "            _ns_#{st.id} = 1"
              ]
          end

        comb = [
          "        if _ns_#{st.id} > 1:",
          "            ctx[].enqueue_function[_dfm_gpu_flash_decode_combine[#{dt}, #{d}, #{o_bshd_str}]](_fapo_#{st.id}, _fapml_#{st.id}, d_#{st.out_node}, Int32(#{h_q}), Int32(#{sq_e}), Int32(_ns_#{st.id}), grid_dim=_rows_#{st.id}, block_dim=#{comb_bd})"
        ]

        {decls, ns_lines, "_fapo_#{st.id}", "_fapml_#{st.id}", comb}
      end

    split_launch =
      if gqa_grouped? do
        group = div(h_q, h_kv)
        bhkv_e = BufferPlan.to_mojo_int(SymDim.mul(b, h_kv))

        "        ctx[].enqueue_function[_dfm_gpu_flash_decode_gqa_split[#{dt}, #{d}, #{group}, #{k_bshd_str}, #{v_bshd_str}, #{has_mask_str}, #{mask_batched_str}, #{causal_str}, #{split_block}]](d_#{st.q}, d_#{st.k}, d_#{st.v}, #{mask_arg}, #{po_arg}, #{pml_arg}, d_#{st.out_node}, Int32(#{h_q}), Int32(#{h_kv}), Int32(#{skv_e}), Int32(_ns_#{st.id}), #{scale_lit}, grid_dim=(#{bhkv_e}, _ns_#{st.id}), block_dim=#{split_block})"
      else
        "        ctx[].enqueue_function[_dfm_gpu_flash_decode_split[#{dt}, #{d}, #{q_bshd_str}, #{k_bshd_str}, #{v_bshd_str}, #{o_bshd_str}, #{k_tr_str}, #{has_mask_str}, #{mask_batched_str}, #{causal_str}, #{split_block}, #{has_bias_str}, #{bias_dt_str}]](#{buf_arg.(st.q)}, #{buf_arg.(st.k)}, #{buf_arg.(st.v)}, #{mask_arg}, #{bias_arg}, #{po_arg}, #{pml_arg}, #{buf_arg.(st.out_node)}, Int32(#{h_q}), Int32(#{h_kv}), Int32(#{sq_e}), Int32(#{skv_e}), Int32(_ns_#{st.id}), #{scale_lit}, Int32(#{mb_s}), Int32(#{mh_s}), Int32(#{mq_s}), grid_dim=(#{rows_e}, _ns_#{st.id}), block_dim=#{split_block})"
      end

    launch =
      (scratch_decls ++ split_expr_lines ++ [split_launch] ++ combine_lines)
      |> Enum.join("\n")
      |> guard_launch([b, s_q, s_kv])

    {"", launch}
  end

  defp emit_gpu_flash_attention_max(st, scratch) do
    fa_offs = Map.get(scratch.fa_offsets, st.id, %{})
    scale_lit = Types.format_literal(st.scale, {:f, 32})
    dt = Types.mojo_dtype(st.type)
    sc = Types.mojo_scalar(st.type)
    bw = Types.byte_width(st.type)
    b = Map.get(st, :batch, 1)
    h_q = st.heads
    h_kv = Map.get(st, :kv_heads, h_q)
    s_q = st.seq
    s_kv = Map.get(st, :kv_seq, s_q)
    d = st.head_dim
    {mask_decl, mask_ctor} = fa_mask_setup(st, b, h_q, s_q, s_kv)

    vec_w =
      cond do
        rem(d, div(16, bw)) == 0 -> div(16, bw)
        rem(d, 4) == 0 -> 4
        true -> 1
      end

    qo_total = st.size
    kv_total = SymDim.mul(SymDim.mul(SymDim.mul(b, h_kv), s_kv), d)

    qo_grid =
      if not fa_bshd_layout?(st.q_layout) or not fa_bshd_layout?(st.o_layout) do
        {:ok, qo_vecs} = SymDim.div_exact(qo_total, vec_w)
        BufferPlan.to_mojo_int(SymDim.ceil_div(qo_vecs, @block_1d))
      else
        "0"
      end

    kv_grid_vec =
      if (not fa_bshd_layout?(st.k_layout) and st.k_layout in [:hsd, :bhsd]) or
           not fa_bshd_layout?(st.v_layout) do
        {:ok, kv_vecs} = SymDim.div_exact(kv_total, vec_w)
        BufferPlan.to_mojo_int(SymDim.ceil_div(kv_vecs, @block_1d))
      else
        "0"
      end

    kv_grid_sc = BufferPlan.to_mojo_int(SymDim.ceil_div(kv_total, @block_1d))

    qo_cnt = BufferPlan.to_mojo_int(SymDim.max_one(qo_total))
    kv_cnt = BufferPlan.to_mojo_int(SymDim.max_one(kv_total))
    b_e = BufferPlan.to_mojo_int(b)
    sq_e = BufferPlan.to_mojo_int(s_q)
    skv_e = BufferPlan.to_mojo_int(s_kv)
    hq_e = BufferPlan.to_mojo_int(h_q)
    hkv_e = BufferPlan.to_mojo_int(h_kv)
    d_e = BufferPlan.to_mojo_int(d)
    group_e = Integer.to_string(div(h_q, h_kv))

    qo_layout = BufferPlan.to_mojo_row_major([b, s_q, h_q, d])
    kv_layout = BufferPlan.to_mojo_row_major([b, s_kv, h_kv, d])

    {q_prep, q_buf} =
      if fa_bshd_layout?(st.q_layout) do
        {[], "d_#{st.q}"}
      else
        q_off = Map.fetch!(fa_offs, :q)

        {[
           "        var _dfaq_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(q_off)}).unsafe_bitcast[#{sc}](), #{qo_cnt}, owning=False)",
           "        ctx[].enqueue_function[_dfm_gpu_bhsd_to_bshd[#{dt}, #{vec_w}]](d_#{st.q}, _dfaq_#{st.id}, Int32(#{b_e}), Int32(#{hq_e}), Int32(#{sq_e}), Int32(#{d_e}), grid_dim=#{qo_grid}, block_dim=#{@block_1d})"
         ], "_dfaq_#{st.id}"}
      end

    {k_prep, k_buf} =
      if fa_bshd_layout?(st.k_layout) do
        {[], "d_#{st.k}"}
      else
        k_off = Map.fetch!(fa_offs, :k)

        k_tr_line =
          if st.k_layout in [:hsd, :bhsd] do
            "        ctx[].enqueue_function[_dfm_gpu_bhsd_to_bshd[#{dt}, #{vec_w}]](d_#{st.k}, _dfak_#{st.id}, Int32(#{b_e}), Int32(#{hkv_e}), Int32(#{skv_e}), Int32(#{d_e}), grid_dim=#{kv_grid_vec}, block_dim=#{@block_1d})"
          else
            "        ctx[].enqueue_function[_dfm_gpu_bhds_to_bshd[#{dt}]](d_#{st.k}, _dfak_#{st.id}, Int32(#{b_e}), Int32(#{hkv_e}), Int32(#{skv_e}), Int32(#{d_e}), grid_dim=#{kv_grid_sc}, block_dim=#{@block_1d})"
          end

        {[
           "        var _dfak_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(k_off)}).unsafe_bitcast[#{sc}](), #{kv_cnt}, owning=False)",
           k_tr_line
         ], "_dfak_#{st.id}"}
      end

    {v_prep, v_buf} =
      if fa_bshd_layout?(st.v_layout) do
        {[], "d_#{st.v}"}
      else
        v_off = Map.fetch!(fa_offs, :v)

        {[
           "        var _dfav_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(v_off)}).unsafe_bitcast[#{sc}](), #{kv_cnt}, owning=False)",
           "        ctx[].enqueue_function[_dfm_gpu_bhsd_to_bshd[#{dt}, #{vec_w}]](d_#{st.v}, _dfav_#{st.id}, Int32(#{b_e}), Int32(#{hkv_e}), Int32(#{skv_e}), Int32(#{d_e}), grid_dim=#{kv_grid_vec}, block_dim=#{@block_1d})"
         ], "_dfav_#{st.id}"}
      end

    {o_decl, o_tensor_line, o_post} =
      if fa_bshd_layout?(st.o_layout) do
        {[],
         "        var _fao_#{st.id} = TileTensor(Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=Int(d_#{st.out_node}.unsafe_ptr())), #{qo_layout})",
         []}
      else
        o_off = Map.fetch!(fa_offs, :o)

        {
          [
            "        var _dfao_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(o_off)}).unsafe_bitcast[#{sc}](), #{qo_cnt}, owning=False)"
          ],
          "        var _fao_#{st.id} = TileTensor(_dfao_#{st.id}, #{qo_layout})",
          [
            "        ctx[].enqueue_function[_dfm_gpu_bshd_to_bhsd[#{dt}, #{vec_w}]](_dfao_#{st.id}, d_#{st.out_node}, Int32(#{b_e}), Int32(#{hq_e}), Int32(#{sq_e}), Int32(#{d_e}), grid_dim=#{qo_grid}, block_dim=#{@block_1d})"
          ]
        }
      end

    fa_call =
      emit_flash_attention_call(st, mask_ctor, scale_lit, b_e, sq_e, skv_e, hq_e, d_e, group_e)

    default_launch =
      (q_prep ++
         k_prep ++
         v_prep ++
         o_decl ++
         [
           "        var _faq_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{q_buf}.unsafe_ptr())), #{qo_layout})",
           "        var _fak_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{k_buf}.unsafe_ptr())), #{kv_layout})",
           "        var _fav_#{st.id} = TileTensor(Pointer[#{sc}, ImmAnyOrigin](unsafe_from_address=Int(#{v_buf}.unsafe_ptr())), #{kv_layout})",
           o_tensor_line,
           mask_decl,
           "        #{fa_call}"
         ] ++ o_post)
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")
      |> guard_launch([b, s_q, s_kv])

    # Workaround for Apple Metal flash_attention leaking masked V mean on fully-masked rows:
    # https://github.com/modular/modular/issues/8134
    launch =
      if apple_masked_fa_guard?(st) and flash_decode_d_eligible?(st) do
        {_, apple_safe_launch} =
          emit_gpu_flash_decode(st, %{fa_offsets: %{}}, %{apple_gpu?: true},
            force_single_split: true
          )

        """
                comptime if #{arch_is_apple_expr()}:
        #{indent_gpu_block(apple_safe_launch, "    ")}
                else:
        #{indent_gpu_block(default_launch, "    ")}
        """
        |> String.trim_trailing()
      else
        default_launch
      end

    {"", launch}
  end

  defp emit_gpu_flash_attention_apple_fb(st, scratch) do
    fa_offs = Map.fetch!(scratch.fa_offsets, st.id)
    dt = Types.mojo_dtype(st.type)
    sc = Types.mojo_scalar(st.type)
    bw = Types.byte_width(st.type)
    scale_lit = Types.format_literal(st.scale, {:f, 32})
    b = Map.get(st, :batch, 1)
    h_q = st.heads
    h_kv = Map.get(st, :kv_heads, h_q)
    group = div(h_q, h_kv)
    s_q = st.seq
    s_kv = Map.get(st, :kv_seq, s_q)
    d = st.head_dim
    bh = SymDim.mul(b, h_q)
    bhkv = SymDim.mul(b, h_kv)
    qo_total = st.size
    kv_total = SymDim.mul(SymDim.mul(bhkv, s_kv), d)
    hss = SymDim.mul(SymDim.mul(bh, s_q), s_kv)
    ss = SymDim.mul(s_q, s_kv)
    sqd = SymDim.mul(s_q, d)
    skvd = SymDim.mul(s_kv, d)
    b_e = BufferPlan.to_mojo_int(b)
    bh_e = BufferPlan.to_mojo_int(bh)
    sq_e = BufferPlan.to_mojo_int(s_q)
    skv_e = BufferPlan.to_mojo_int(s_kv)
    sqd_bytes = BufferPlan.to_mojo_int(SymDim.mul(sqd, bw))
    skvd_bytes = BufferPlan.to_mojo_int(SymDim.mul(skvd, bw))
    ss_bytes = BufferPlan.to_mojo_int(SymDim.mul(ss, bw))
    sqd_cnt = BufferPlan.to_mojo_int(SymDim.max_one(sqd))
    skvd_cnt = BufferPlan.to_mojo_int(SymDim.max_one(skvd))
    ss_cnt = BufferPlan.to_mojo_int(SymDim.max_one(ss))
    hss_cnt = BufferPlan.to_mojo_int(SymDim.max_one(hss))
    qo_cnt = BufferPlan.to_mojo_int(SymDim.max_one(qo_total))
    kv_cnt = BufferPlan.to_mojo_int(SymDim.max_one(kv_total))

    vec_w =
      cond do
        rem(d, div(16, bw)) == 0 -> div(16, bw)
        rem(d, 4) == 0 -> 4
        true -> 1
      end

    {sm_kernel, sm_launch} =
      emit_apple_fa_softmax_kernel(
        st,
        bh,
        s_q,
        s_kv,
        scale_lit,
        "_dfasc_#{st.id}",
        "_dfapr_#{st.id}"
      )

    qo_grid =
      if fa_bshd_layout?(st.q_layout) or fa_bshd_layout?(st.o_layout) do
        {:ok, qo_vecs} = SymDim.div_exact(qo_total, vec_w)
        BufferPlan.to_mojo_int(SymDim.ceil_div(qo_vecs, @block_1d))
      else
        "0"
      end

    kv_grid =
      if fa_bshd_layout?(st.k_layout) or fa_bshd_layout?(st.v_layout) do
        {:ok, kv_vecs} = SymDim.div_exact(kv_total, vec_w)
        BufferPlan.to_mojo_int(SymDim.ceil_div(kv_vecs, @block_1d))
      else
        "0"
      end

    {q_pre, q_buf} =
      if fa_bshd_layout?(st.q_layout) do
        q_off = Map.fetch!(fa_offs, :q)

        {[
           "        var _dfaq_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(q_off)}).unsafe_bitcast[#{sc}](), #{qo_cnt}, owning=False)",
           "        ctx[].enqueue_function[_dfm_gpu_bshd_to_bhsd[#{dt}, #{vec_w}]](d_#{st.q}, _dfaq_#{st.id}, Int32(#{b_e}), Int32(#{h_q}), Int32(#{sq_e}), Int32(#{d}), grid_dim=#{qo_grid}, block_dim=#{@block_1d})"
         ], "_dfaq_#{st.id}"}
      else
        {[], "d_#{st.q}"}
      end

    {k_pre, k_buf} =
      if fa_bshd_layout?(st.k_layout) do
        k_off = Map.fetch!(fa_offs, :k)

        {[
           "        var _dfak_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(k_off)}).unsafe_bitcast[#{sc}](), #{kv_cnt}, owning=False)",
           "        ctx[].enqueue_function[_dfm_gpu_bshd_to_bhsd[#{dt}, #{vec_w}]](d_#{st.k}, _dfak_#{st.id}, Int32(#{b_e}), Int32(#{h_kv}), Int32(#{skv_e}), Int32(#{d}), grid_dim=#{kv_grid}, block_dim=#{@block_1d})"
         ], "_dfak_#{st.id}"}
      else
        {[], "d_#{st.k}"}
      end

    {v_pre, v_buf} =
      if fa_bshd_layout?(st.v_layout) do
        v_off = Map.fetch!(fa_offs, :v)

        {[
           "        var _dfav_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(v_off)}).unsafe_bitcast[#{sc}](), #{kv_cnt}, owning=False)",
           "        ctx[].enqueue_function[_dfm_gpu_bshd_to_bhsd[#{dt}, #{vec_w}]](d_#{st.v}, _dfav_#{st.id}, Int32(#{b_e}), Int32(#{h_kv}), Int32(#{skv_e}), Int32(#{d}), grid_dim=#{kv_grid}, block_dim=#{@block_1d})"
         ], "_dfav_#{st.id}"}
      else
        {[], "d_#{st.v}"}
      end

    {o_pre, o_post, o_buf} =
      if fa_bshd_layout?(st.o_layout) do
        o_off = Map.fetch!(fa_offs, :o)

        {
          [
            "        var _dfao_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(o_off)}).unsafe_bitcast[#{sc}](), #{qo_cnt}, owning=False)"
          ],
          "        ctx[].enqueue_function[_dfm_gpu_bhsd_to_bshd[#{dt}, #{vec_w}]](_dfao_#{st.id}, d_#{st.out_node}, Int32(#{b_e}), Int32(#{h_q}), Int32(#{sq_e}), Int32(#{d}), grid_dim=#{qo_grid}, block_dim=#{@block_1d})",
          "_dfao_#{st.id}"
        }
      else
        {[], "", "d_#{st.out_node}"}
      end

    pre_tr_launch = Enum.join(q_pre ++ k_pre ++ v_pre ++ o_pre, "\n")
    post_tr_launch = o_post
    qk_tb? = st.k_layout not in [:hds, :bhds]

    qk_call =
      emit_apple_fallback_matmul_call(
        "#{st.id}_qk",
        dt,
        sc,
        "_vqk_a_#{st.id}",
        "_vqk_b_#{st.id}",
        "_vqk_c_#{st.id}",
        s_q,
        s_kv,
        d,
        qk_tb?,
        "            "
      )

    pv_call =
      emit_apple_fallback_matmul_call(
        "#{st.id}_pv",
        dt,
        sc,
        "_vpv_a_#{st.id}",
        "_vpv_b_#{st.id}",
        "_vpv_c_#{st.id}",
        s_q,
        d,
        s_kv,
        false,
        "            "
      )

    kv_idx_expr =
      if group == 1 do
        "_fh_#{st.id}"
      else
        "(_fh_#{st.id} // #{h_q}) * #{h_kv} + ((_fh_#{st.id} % #{h_q}) // #{group})"
      end

    %{scores: sc_off, probs: pr_off} = fa_offs

    launch =
      [
        pre_tr_launch,
        """
                var _dfasc_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(sc_off)}).unsafe_bitcast[#{sc}](), #{hss_cnt}, owning=False)
                var _dfapr_#{st.id} = DeviceBuffer[#{dt}](ctx[], _sptr.unsafe_offset(#{BufferPlan.to_mojo_int(pr_off)}).unsafe_bitcast[#{sc}](), #{hss_cnt}, owning=False)
                var _faq_base_#{st.id} = Int(#{q_buf}.unsafe_ptr())
                var _fak_base_#{st.id} = Int(#{k_buf}.unsafe_ptr())
                var _fav_base_#{st.id} = Int(#{v_buf}.unsafe_ptr())
                var _fasc_base_#{st.id} = Int(_dfasc_#{st.id}.unsafe_ptr())
                var _fapr_base_#{st.id} = Int(_dfapr_#{st.id}.unsafe_ptr())
                var _fao_base_#{st.id} = Int(#{o_buf}.unsafe_ptr())
                for _fh_#{st.id} in range(#{bh_e}):
                    var _fkv_#{st.id} = #{kv_idx_expr}
                    var _vqk_a_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_faq_base_#{st.id} + _fh_#{st.id} * #{sqd_bytes}), #{sqd_cnt}, owning=False)
                    var _vqk_b_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_fak_base_#{st.id} + _fkv_#{st.id} * #{skvd_bytes}), #{skvd_cnt}, owning=False)
                    var _vqk_c_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_fasc_base_#{st.id} + _fh_#{st.id} * #{ss_bytes}), #{ss_cnt}, owning=False)
        #{qk_call}
        #{sm_launch}
                for _fh_#{st.id} in range(#{bh_e}):
                    var _fkv_#{st.id} = #{kv_idx_expr}
                    var _vpv_a_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_fapr_base_#{st.id} + _fh_#{st.id} * #{ss_bytes}), #{ss_cnt}, owning=False)
                    var _vpv_b_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_fav_base_#{st.id} + _fkv_#{st.id} * #{skvd_bytes}), #{skvd_cnt}, owning=False)
                    var _vpv_c_#{st.id} = DeviceBuffer[#{dt}](ctx[], Pointer[#{sc}, MutAnyOrigin](unsafe_from_address=_fao_base_#{st.id} + _fh_#{st.id} * #{sqd_bytes}), #{sqd_cnt}, owning=False)
        #{pv_call}
        """
        |> String.trim_trailing(),
        post_tr_launch
      ]
      |> Enum.reject(&(&1 == ""))
      |> Enum.join("\n")
      |> guard_launch([b, s_q, s_kv])

    {sm_kernel, launch}
  end

  defp emit_apple_fa_softmax_kernel(st, bh, s_q, s_kv, scale_lit, in_buf, out_buf) do
    id = st.id
    type = st.type
    causal? = st.mask_kind == :causal
    has_bias? = st.mask_kind == :bias_mask and not is_nil(Map.get(st, :mask))
    bias_type = if has_bias?, do: Map.get(st, :mask_type) || type, else: type
    bias_sc = Types.mojo_scalar(bias_type)
    kname = "_gpu_fa_sm_#{id}"
    sc = Types.mojo_scalar(type)
    rows = SymDim.mul(bh, s_q)
    sq_e = BufferPlan.to_mojo_int(s_q)
    skv_e = BufferPlan.to_mojo_int(s_kv)

    {base_params, base_args} =
      if has_bias? do
        {[
           "    b_in: Pointer[#{sc}, MutAnyOrigin],",
           "    b_mask: Pointer[#{bias_sc}, MutAnyOrigin],",
           "    b_out: Pointer[#{sc}, MutAnyOrigin],"
         ], [in_buf, "d_#{st.mask}", out_buf]}
      else
        {[
           "    b_in: Pointer[#{sc}, MutAnyOrigin],",
           "    b_out: Pointer[#{sc}, MutAnyOrigin],"
         ], [in_buf, out_buf]}
      end

    mbase_line =
      if has_bias? do
        {sb, sh, sq_s, _hd} = fa_bias_strides(Map.get(st, :mask_mode, :full), st.heads, s_q, s_kv)
        sb_e = BufferPlan.to_mojo_int(sb)
        sh_e = BufferPlan.to_mojo_int(sh)
        sqs_e = BufferPlan.to_mojo_int(sq_s)

        "    var _mbase = ((_row // #{sq_e}) // #{st.heads}) * #{sb_e} + ((_row // #{sq_e}) % #{st.heads}) * #{sh_e} + (_row % #{sq_e}) * #{sqs_e}"
      else
        nil
      end

    load_vec4 = fn col_expr ->
      raw = "(#{f32_load_vec4("b_in", "_base + #{col_expr}", type)} * #{scale_lit})"

      cond do
        has_bias? ->
          "(#{raw} + #{f32_load_vec4("b_mask", "_mbase + #{col_expr}", bias_type)})"

        causal? ->
          "iota[DType.int32, 4](Int32(#{col_expr})).le(SIMD[DType.int32, 4](Int32(_q_lim))).select(#{raw}, SIMD[DType.float32, 4](-3.4028234e38))"

        true ->
          raw
      end
    end

    load_scalar = fn col_expr ->
      raw = "(#{f32_load_scalar("b_in", "_base + #{col_expr}", type)} * #{scale_lit})"

      cond do
        has_bias? ->
          "(#{raw} + #{f32_load_scalar("b_mask", "_mbase + #{col_expr}", bias_type)})"

        causal? ->
          "(#{raw} if #{col_expr} <= _q_lim else Float32(-3.4028234e38))"

        true ->
          raw
      end
    end

    q_lim_line =
      cond do
        has_bias? ->
          mbase_line

        causal? ->
          if s_q == s_kv do
            "    var _q_lim = _row % #{sq_e}"
          else
            "    var _q_lim = (_row % #{sq_e}) + (#{skv_e} - #{sq_e})"
          end

        true ->
          nil
      end

    {tpb, body} =
      cond do
        SymDim.static_int?(s_kv) and rem(s_kv, 4) == 0 and s_kv <= 1024 ->
          tpb = max(32, next_pow2(div(s_kv, 4)))

          hdr =
            [
              "    comptime _LOG2E = Float32(1.4426950408889634)",
              "    var _row = Int(block_idx.x)",
              q_lim_line,
              "    var _tid = Int(thread_idx.x)",
              "    var _base = _row * #{s_kv}",
              "    var _col = _tid * 4"
            ]
            |> Enum.reject(&is_nil/1)
            |> Enum.join("\n")

          b =
            """
            #{hdr}
                var _smem = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.shared]()
                var _v = SIMD[DType.float32, 4](-3.4028234e38)
                var _lmax = Float32(-3.4028234e38)
                if _col < #{s_kv}:
                    _v = #{load_vec4.("_col")}
                    _lmax = _v.reduce_max()
                _smem[unsafe_offset=_tid] = _lmax
                barrier()
                var _s = #{div(tpb, 2)}
                while _s > 0:
                    if _tid < _s:
                        _smem[unsafe_offset=_tid] = max(_smem[unsafe_offset=_tid], _smem[unsafe_offset=_tid + _s])
                    barrier()
                    _s //= 2
                var _row_max = _smem[unsafe_offset=0]
                barrier()
                var _ev = SIMD[DType.float32, 4](0.0)
                var _lsum = Float32(0.0)
                if _col < #{s_kv}:
                    _ev = exp2((_v - _row_max) * _LOG2E)
                    _lsum = _ev.reduce_add()
                _smem[unsafe_offset=_tid] = _lsum
                barrier()
                _s = #{div(tpb, 2)}
                while _s > 0:
                    if _tid < _s:
                        _smem[unsafe_offset=_tid] = _smem[unsafe_offset=_tid] + _smem[unsafe_offset=_tid + _s]
                    barrier()
                    _s //= 2
                var _inv_sum = Float32(1.0) / _smem[unsafe_offset=0]
                if _col < #{s_kv}:
                    #{emit_vec_store("b_out", "_base + _col", f32_to_out("_ev * _inv_sum", type), type, 4)}
            """
            |> String.trim_trailing()

          {tpb, b}

        SymDim.static_int?(s_kv) and rem(s_kv, 4) == 0 ->
          tpb = 256

          hdr =
            [
              "    comptime _LOG2E = Float32(1.4426950408889634)",
              "    var _row = Int(block_idx.x)",
              q_lim_line,
              "    var _tid = Int(thread_idx.x)",
              "    var _base = _row * #{s_kv}"
            ]
            |> Enum.reject(&is_nil/1)
            |> Enum.join("\n")

          b =
            """
            #{hdr}
                var _smem_max = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.shared]()
                var _smem_sum = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.shared]()
                var _lmax = Float32(-3.4028234e38)
                var _lsum = Float32(0.0)
                var _c = _tid * 4
                while _c < #{s_kv}:
                    var _v = #{load_vec4.("_c")}
                    var _vmax = _v.reduce_max()
                    if _vmax > _lmax:
                        _lsum = _lsum * exp2((_lmax - _vmax) * _LOG2E) + exp2((_v - _vmax) * _LOG2E).reduce_add()
                        _lmax = _vmax
                    else:
                        _lsum += exp2((_v - _lmax) * _LOG2E).reduce_add()
                    _c += #{tpb * 4}
                _smem_max[unsafe_offset=_tid] = _lmax
                _smem_sum[unsafe_offset=_tid] = _lsum
                barrier()
                var _s = #{div(tpb, 2)}
                while _s > 0:
                    if _tid < _s:
                        var _m1 = _smem_max[unsafe_offset=_tid]
                        var _s1 = _smem_sum[unsafe_offset=_tid]
                        var _m2 = _smem_max[unsafe_offset=_tid + _s]
                        var _s2 = _smem_sum[unsafe_offset=_tid + _s]
                        var _m = max(_m1, _m2)
                        _smem_max[unsafe_offset=_tid] = _m
                        _smem_sum[unsafe_offset=_tid] = _s1 * exp2((_m1 - _m) * _LOG2E) + _s2 * exp2((_m2 - _m) * _LOG2E)
                    barrier()
                    _s //= 2
                var _row_max = _smem_max[unsafe_offset=0]
                var _inv_sum = Float32(1.0) / _smem_sum[unsafe_offset=0]
                _c = _tid * 4
                while _c < #{s_kv}:
                    var _v = #{load_vec4.("_c")}
                    #{emit_vec_store("b_out", "_base + _c", f32_to_out("exp2((_v - _row_max) * _LOG2E) * _inv_sum", type), type, 4)}
                    _c += #{tpb * 4}
            """
            |> String.trim_trailing()

          {tpb, b}

        true ->
          tpb = 256

          hdr =
            [
              "    comptime _LOG2E = Float32(1.4426950408889634)",
              "    var _row = Int(block_idx.x)",
              q_lim_line,
              "    var _tid = Int(thread_idx.x)",
              "    var _base = _row * #{skv_e}"
            ]
            |> Enum.reject(&is_nil/1)
            |> Enum.join("\n")

          b =
            """
            #{hdr}
                var _smem_max = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.shared]()
                var _smem_sum = stack_allocation[#{tpb}, Float32, address_space=AddressSpace.shared]()
                var _lmax = Float32(-3.4028234e38)
                var _lsum = Float32(0.0)
                var _c = _tid
                while _c < #{skv_e}:
                    var _v = #{load_scalar.("_c")}
                    if _v > _lmax:
                        _lsum = _lsum * exp2((_lmax - _v) * _LOG2E) + Float32(1.0)
                        _lmax = _v
                    else:
                        _lsum += exp2((_v - _lmax) * _LOG2E)
                    _c += #{tpb}
                _smem_max[unsafe_offset=_tid] = _lmax
                _smem_sum[unsafe_offset=_tid] = _lsum
                barrier()
                var _s = #{div(tpb, 2)}
                while _s > 0:
                    if _tid < _s:
                        var _m1 = _smem_max[unsafe_offset=_tid]
                        var _s1 = _smem_sum[unsafe_offset=_tid]
                        var _m2 = _smem_max[unsafe_offset=_tid + _s]
                        var _s2 = _smem_sum[unsafe_offset=_tid + _s]
                        var _m = max(_m1, _m2)
                        _smem_max[unsafe_offset=_tid] = _m
                        _smem_sum[unsafe_offset=_tid] = _s1 * exp2((_m1 - _m) * _LOG2E) + _s2 * exp2((_m2 - _m) * _LOG2E)
                    barrier()
                    _s //= 2
                var _row_max = _smem_max[unsafe_offset=0]
                var _inv_sum = Float32(1.0) / _smem_sum[unsafe_offset=0]
                _c = _tid
                while _c < #{skv_e}:
                    var _v = #{load_scalar.("_c")}
                    b_out[unsafe_offset=_base + _c] = #{f32_to_out("exp2((_v - _row_max) * _LOG2E) * _inv_sum", type)}
                    _c += #{tpb}
            """
            |> String.trim_trailing()

          {tpb, b}
      end

    {params, call_args} = with_dim_params(base_params, base_args, body)

    kernel =
      """
      def #{kname}(
      #{Enum.join(params, "\n")}
      ):
      #{body}
      """
      |> String.trim_trailing()

    launch =
      "        ctx[].enqueue_function[#{kname}](#{Enum.join(call_args, ", ")}, grid_dim=#{BufferPlan.to_mojo_int(rows)}, block_dim=#{tpb})"

    {kernel, launch}
  end
end
