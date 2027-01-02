defmodule DarkFlameMaster.MemoryPolicy do
  @moduledoc """
  Process-scoped memory budget and execution policy resolution for
  DarkFlameMaster.

  Enforces explicit process budgets across unified-memory (UMA) joint envelopes
  and discrete VRAM/host split envelopes using a strict 6-level precedence chain:
  `:opt -> :policy -> :profile -> :app_env -> :os_env -> :default`.

  `resolve/1..3` is pure given `(opts, host_caps, env_fn)`; GPU side effects
  live exclusively in `apply_to_gpu/2` and `restore_gpu_limits/2`.
  """

  alias DarkFlameMaster.GPU
  alias DarkFlameMaster.MemoryPolicy.{ByteSize, ExecutionPlan, HostCaps}

  @mib 1_048_576
  @gib 1_073_741_824

  @valid_profiles [:auto, :resident, :balanced, :low_memory]
  @valid_overflows [:error, :warn]
  @valid_kv_dtypes [:auto, :bf16, :f16]
  @valid_shortlists [:auto, :off, :q2_top64, :q2_top32]
  @auto_int_overrides [
    :ple_cache_mib,
    :expert_cache_mib,
    :expert_io_threads,
    :max_seq,
    :prefill_chunk_size
  ]

  @default_overrides %{
    ple_offload: :auto,
    ple_cache_mib: :auto,
    expert_offload: :auto,
    expert_cache_mib: :auto,
    expert_io_threads: :auto,
    kv_dtype: :auto,
    max_seq: :auto,
    allow_kv_clamp: false,
    prefill_chunk_size: :auto,
    lm_head_shortlist: :auto,
    prefault_weights: :auto
  }

  @top_opt_keys ~w(
    policy profile memory_profile device_id memory_budget vram_budget host_ram_budget
    gpu_memory_limit gpu_cache_limit residency_cap scratch_cap headroom overflow overrides
  )a

  @allowed_opts MapSet.new(@top_opt_keys ++ Map.keys(@default_overrides))

  @app_flat_keys ~w(
    memory_profile memory_budget vram_budget host_ram_budget gpu_memory_limit
    gpu_cache_limit headroom overflow residency_cap scratch_cap
  )a

  @profile_map %{
    "auto" => :auto,
    "resident" => :resident,
    "balanced" => :balanced,
    "low_memory" => :low_memory,
    "low-memory" => :low_memory
  }

  @type profile :: :auto | :resident | :balanced | :low_memory
  @type budget_value :: pos_integer() | :unlimited
  @type source :: :opt | :policy | :profile | :app_env | :os_env | :default

  @type t :: %__MODULE__{
          profile: profile(),
          device_id: non_neg_integer(),
          unified_memory?: boolean(),
          memory_budget_bytes: budget_value() | nil,
          vram_budget_bytes: budget_value(),
          host_ram_budget_bytes: budget_value(),
          gpu_cache_limit_bytes: non_neg_integer(),
          residency_cap_bytes: non_neg_integer() | nil,
          scratch_cap_bytes: non_neg_integer() | nil,
          headroom_bytes: non_neg_integer(),
          overflow: :error | :warn,
          overrides: map(),
          sources: %{optional(atom()) => source()}
        }

  defstruct profile: :auto,
            device_id: 0,
            unified_memory?: true,
            memory_budget_bytes: nil,
            vram_budget_bytes: :unlimited,
            host_ram_budget_bytes: :unlimited,
            gpu_cache_limit_bytes: 0,
            residency_cap_bytes: nil,
            scratch_cap_bytes: nil,
            headroom_bytes: 0,
            overflow: :error,
            overrides: @default_overrides,
            sources: %{}

  ## Byte-Size Parser

  @doc """
  Parses a byte-size specification (`bytes`, `{unit, n}`, `:auto`, `:unlimited`,
  or string such as `"64GB"`, `"24GiB"`, `"512MiB"`).
  """
  @spec parse_bytes(term(), keyword()) ::
          {:ok, non_neg_integer() | :auto | :unlimited} | {:error, String.t()}
  defdelegate parse_bytes(value, opts \\ []), to: ByteSize, as: :parse

  @doc """
  Same as `parse_bytes/2`, raising `ArgumentError` on invalid input.
  """
  @spec parse_bytes!(term(), keyword()) :: non_neg_integer() | :auto | :unlimited
  defdelegate parse_bytes!(value, opts \\ []), to: ByteSize, as: :parse!

  ## Public Resolution & GPU Application API

  @spec resolve(keyword()) :: {:ok, t()} | {:error, term()}
  def resolve(opts \\ []) when is_list(opts) do
    dev_id = initial_device_id!(opts)
    with {:ok, caps} <- HostCaps.detect(device_id: dev_id), do: resolve(opts, caps, [])
  end

  @spec resolve(keyword(), HostCaps.t()) :: {:ok, t()} | {:error, term()}
  def resolve(opts, %HostCaps{} = caps) when is_list(opts), do: resolve(opts, caps, [])

  @spec resolve(keyword(), HostCaps.t(), (String.t() -> String.t() | nil) | keyword()) ::
          {:ok, t()} | {:error, term()}
  def resolve(opts, %HostCaps{} = caps, env_fn) when is_list(opts) and is_function(env_fn, 1),
    do: resolve(opts, caps, env_fn: env_fn)

  def resolve(opts, %HostCaps{} = caps, ctx_opts) when is_list(opts) and is_list(ctx_opts) do
    env_fn = Keyword.get(ctx_opts, :env_fn, &System.get_env/1)
    app_fn = Keyword.get(ctx_opts, :app_env_fn, &Application.get_env(:dark_flame_master, &1))

    try do
      {:ok, do_resolve!(opts, caps, env_fn, app_fn)}
    rescue
      e in ArgumentError -> {:error, e.message}
    end
  end

  @spec resolve!(keyword()) :: t()
  def resolve!(opts \\ []), do: unwrap!(resolve(opts))

  @spec resolve!(keyword(), HostCaps.t()) :: t()
  def resolve!(opts, %HostCaps{} = caps), do: unwrap!(resolve(opts, caps))

  @spec resolve!(keyword(), HostCaps.t(), (String.t() -> String.t() | nil) | keyword()) :: t()
  def resolve!(opts, %HostCaps{} = caps, ctx), do: unwrap!(resolve(opts, caps, ctx))

  @spec effective_gpu_limit_bytes(t(), non_neg_integer()) :: non_neg_integer()
  def effective_gpu_limit_bytes(%__MODULE__{} = pol, host_cache_bytes \\ 0)
      when is_integer(host_cache_bytes) and host_cache_bytes >= 0 do
    total_avail =
      if is_integer(pol.memory_budget_bytes),
        do: max(0, pol.memory_budget_bytes - host_cache_bytes - pol.headroom_bytes),
        else: :unlimited

    vram_avail =
      cond do
        pol.unified_memory? -> pol.vram_budget_bytes
        is_integer(pol.vram_budget_bytes) -> max(0, pol.vram_budget_bytes - pol.headroom_bytes)
        true -> :unlimited
      end

    case min_budget(vram_avail, total_avail) do
      :unlimited -> 0
      n -> max(1, n)
    end
  end

  @spec apply_to_gpu(t() | ExecutionPlan.t(), keyword()) ::
          {:ok,
           %{
             memory_limit: non_neg_integer(),
             cache_limit: non_neg_integer(),
             residency_cap_bytes: non_neg_integer(),
             scratch_cap_bytes: non_neg_integer(),
             orig_limits: {non_neg_integer(), non_neg_integer()},
             orig_caps: {non_neg_integer(), non_neg_integer()}
           }}
          | {:error, term()}
  def apply_to_gpu(policy_or_plan, opts \\ [])

  def apply_to_gpu(%ExecutionPlan{} = plan, opts) when is_list(opts) do
    pol = plan.policy
    dev_id = Keyword.get(opts, :device_id, pol.device_id)
    free? = Keyword.get(opts, :free_pooled_memory, false) == true

    apply_limits(
      dev_id,
      plan.gpu_memory_limit_bytes,
      plan.gpu_cache_limit_bytes,
      pol.residency_cap_bytes || 0,
      pol.scratch_cap_bytes || 0,
      free?
    )
  end

  def apply_to_gpu(%__MODULE__{} = pol, opts) when is_list(opts) do
    dev_id = Keyword.get(opts, :device_id, pol.device_id)
    host_cache = Keyword.get(opts, :host_cache_bytes, 0)
    free? = Keyword.get(opts, :free_pooled_memory, false) == true

    apply_limits(
      dev_id,
      effective_gpu_limit_bytes(pol, host_cache),
      pol.gpu_cache_limit_bytes,
      pol.residency_cap_bytes || 0,
      pol.scratch_cap_bytes || 0,
      free?
    )
  end

  @spec restore_gpu_limits(
          {non_neg_integer(), non_neg_integer()}
          | {non_neg_integer(), non_neg_integer(), non_neg_integer(), non_neg_integer()}
          | %{
              required(:orig_limits) => {non_neg_integer(), non_neg_integer()},
              optional(:orig_caps) => {non_neg_integer(), non_neg_integer()}
            },
          keyword()
        ) :: :ok | {:error, term()}
  def restore_gpu_limits(limits, opts \\ [])

  def restore_gpu_limits(%{orig_limits: {orig_mem, orig_cache}} = applied, opts)
      when is_list(opts) do
    {orig_res, orig_scr} = Map.get(applied, :orig_caps, {0, 0})
    restore_gpu_limits({orig_mem, orig_cache, orig_res, orig_scr}, opts)
  end

  def restore_gpu_limits({orig_mem, orig_cache, orig_res, orig_scr}, opts)
      when is_integer(orig_mem) and orig_mem >= 0 and is_integer(orig_cache) and orig_cache >= 0 and
             is_integer(orig_res) and orig_res >= 0 and is_integer(orig_scr) and orig_scr >= 0 and
             is_list(opts) do
    dev_id = Keyword.get(opts, :device_id, 0)

    with :ok <- GPU.set_memory_limit(orig_mem, device_id: dev_id),
         :ok <- GPU.set_cache_limit(orig_cache, device_id: dev_id),
         :ok <- GPU.set_residency_cap(orig_res, device_id: dev_id),
         :ok <- GPU.set_scratch_cap(orig_scr, device_id: dev_id) do
      :ok
    end
  end

  def restore_gpu_limits({orig_mem, orig_cache}, opts)
      when is_integer(orig_mem) and orig_mem >= 0 and is_integer(orig_cache) and orig_cache >= 0 and
             is_list(opts) do
    dev_id = Keyword.get(opts, :device_id, 0)

    with :ok <- GPU.set_memory_limit(orig_mem, device_id: dev_id),
         :ok <- GPU.set_cache_limit(orig_cache, device_id: dev_id) do
      res_cap = Keyword.get(opts, :residency_cap_bytes)
      scr_cap = Keyword.get(opts, :scratch_cap_bytes)

      with :ok <-
             if(is_integer(res_cap) and res_cap >= 0,
               do: GPU.set_residency_cap(res_cap, device_id: dev_id),
               else: :ok
             ),
           :ok <-
             if(is_integer(scr_cap) and scr_cap >= 0,
               do: GPU.set_scratch_cap(scr_cap, device_id: dev_id),
               else: :ok
             ) do
        :ok
      end
    end
  end

  ## Core 6-Level Resolver

  defp do_resolve!(opts, %HostCaps{} = caps, env_fn, app_fn) do
    Enum.each(opts, fn {k, _} ->
      if not MapSet.member?(@allowed_opts, k),
        do: raise(ArgumentError, "unknown MemoryPolicy option: #{inspect(k)}")
    end)

    base =
      case Keyword.get(opts, :policy) do
        nil ->
          nil

        %__MODULE__{} = p ->
          p

        other ->
          raise ArgumentError, "invalid :policy #{inspect(other)}, expected %MemoryPolicy{}"
      end

    ctx = %{opts: opts, base: base, app: read_app_config(app_fn), env_fn: env_fn}
    dev_id = initial_device_id!(opts, base, caps.device_id)

    {profile, p_src} =
      pick(
        ctx,
        [:profile, :memory_profile],
        :profile,
        ["DFM_MEMORY_PROFILE"],
        &val_profile!/1,
        {:auto, :default}
      )

    {overflow, o_src} =
      pick(
        ctx,
        [:overflow],
        :overflow,
        ["DFM_MEMORY_OVERFLOW"],
        &val_overflow!/1,
        {:error, :default}
      )

    {m_envs, v_envs} =
      if caps.unified_memory?,
        do:
          {[{"DFM_MEMORY_BUDGET", false}, {"DFM_GPU_MEMORY_LIMIT", true}],
           [{"DFM_VRAM_BUDGET", false}]},
        else:
          {[{"DFM_MEMORY_BUDGET", false}],
           [{"DFM_VRAM_BUDGET", false}, {"DFM_GPU_MEMORY_LIMIT", true}]}

    raw_mem = pick_budget(ctx, [:memory_budget], :memory_budget_bytes, m_envs)
    raw_vram = pick_budget(ctx, [:vram_budget, :gpu_memory_limit], :vram_budget_bytes, v_envs)

    raw_host =
      pick_budget(ctx, [:host_ram_budget], :host_ram_budget_bytes, [
        {"DFM_HOST_RAM_BUDGET", false}
      ])

    {mem_b, vram_b, host_b, b_srcs} = reconcile_envelopes!(caps, raw_mem, raw_vram, raw_host)
    ref_b = min_budget(vram_b, mem_b || :unlimited)

    hr_fn = &parse_nn_auto!(&1, :headroom)

    hr_res =
      pick(ctx, [:headroom], :headroom_bytes, ["DFM_MEMORY_HEADROOM"], hr_fn, {:auto, :default})

    {headroom_b, h_src} =
      if match?({:auto, _}, hr_res), do: {default_headroom_bytes(ref_b), :default}, else: hr_res

    {res_cap, r_src} =
      pick_opt_cap(ctx, :residency_cap, :residency_cap_bytes, "DFM_RESIDENCY_CAP")

    {scr_cap, s_src} = pick_opt_cap(ctx, :scratch_cap, :scratch_cap_bytes, "DFM_SCRATCH_CAP")

    exp_prof? = profile != :auto and p_src in [:opt, :policy]
    prof_cache = profile_gpu_cache(profile, ref_b)
    c_fn = &parse_nn_auto!(&1, :gpu_cache_limit)

    c_res =
      first_hit(
        [
          src_hit(ctx.opts, [:gpu_cache_limit], c_fn, :opt),
          pol_hit(base, :gpu_cache_limit_bytes, [:default, :profile, :app_env, :os_env]),
          if(exp_prof?, do: {:hit, prof_cache, :profile}),
          src_hit(ctx.app, [:gpu_cache_limit], c_fn, :app_env),
          env_hit(env_fn, ["DFM_GPU_CACHE_LIMIT"], c_fn),
          if(profile != :auto, do: {:hit, prof_cache, :profile})
        ],
        {prof_cache, :default}
      )

    {cache_b, c_src} =
      if match?({:auto, _}, c_res),
        do: {prof_cache, if(profile != :auto, do: :profile, else: :default)},
        else: c_res

    {overrides, ov_srcs} = resolve_overrides!(ctx, profile, exp_prof?)

    %__MODULE__{
      profile: profile,
      device_id: dev_id,
      unified_memory?: caps.unified_memory?,
      memory_budget_bytes: mem_b,
      vram_budget_bytes: vram_b,
      host_ram_budget_bytes: host_b,
      gpu_cache_limit_bytes: cache_b,
      residency_cap_bytes: res_cap,
      scratch_cap_bytes: scr_cap,
      headroom_bytes: headroom_b,
      overflow: overflow,
      overrides: overrides,
      sources:
        Map.merge(
          %{
            profile: p_src,
            overflow: o_src,
            headroom_bytes: h_src,
            gpu_cache_limit_bytes: c_src,
            residency_cap_bytes: r_src,
            scratch_cap_bytes: s_src
          },
          Map.merge(b_srcs, ov_srcs)
        )
    }
  end

  defp pick(ctx, keys, pol_field, envs, f, default) do
    first_hit(
      [
        src_hit(ctx.opts, keys, f, :opt),
        pol_hit(ctx.base, pol_field, [:default]),
        src_hit(ctx.app, keys, f, :app_env),
        env_hit(ctx.env_fn, envs, f)
      ],
      default
    )
  end

  defp pick_budget(ctx, keys, pol_field, env_specs) do
    b_hit = fn bag, src ->
      Enum.find_value(keys, fn k ->
        case fetch_bag(bag, k) do
          {:ok, v} when not is_nil(v) ->
            {:hit, parse_budget_val!(v, k, k == :gpu_memory_limit), src}

          _ ->
            nil
        end
      end)
    end

    e_hit =
      Enum.find_value(env_specs, fn {name, leg?} ->
        case fetch_env(ctx.env_fn, name) do
          nil -> nil
          v -> {:hit, parse_budget_val!(v, name, leg?), :os_env}
        end
      end)

    first_hit(
      [
        b_hit.(ctx.opts, :opt),
        pol_hit(ctx.base, pol_field, [:default, :profile]),
        b_hit.(ctx.app, :app_env),
        e_hit
      ],
      {:auto, :default}
    )
  end

  defp pick_opt_cap(ctx, key, pol_field, env_name) do
    parse = fn v, label ->
      if v in [nil, :auto, :unlimited] do
        nil
      else
        case parse_bytes(v, allow_zero: true, allow_auto: true, allow_unlimited: true) do
          {:ok, x} when x in [:auto, :unlimited] -> nil
          {:ok, b} -> b
          {:error, msg} -> raise ArgumentError, "invalid #{label}: #{msg}"
        end
      end
    end

    first_hit(
      [
        if(Keyword.has_key?(ctx.opts, key),
          do: {:hit, parse.(Keyword.fetch!(ctx.opts, key), key), :opt}
        ),
        pol_hit(ctx.base, pol_field, [:default]),
        src_hit(ctx.app, [key], &parse.(&1, key), :app_env),
        env_hit(ctx.env_fn, [env_name], &parse.(&1, env_name))
      ],
      {nil, :default}
    )
  end

  defp reconcile_envelopes!(%HostCaps{unified_memory?: true} = caps, {rm, ms}, {rv, vs}, {rh, hs}) do
    def_total = default_uma_budget_bytes(caps)

    {e_tot, t_src} =
      if rm in [:auto, nil] do
        if is_integer(rv) and is_integer(def_total) and rv > def_total,
          do: {rv, vs},
          else: {def_total, :default}
      else
        {rm, ms}
      end

    if is_integer(e_tot) and is_integer(rv) and rv > e_tot do
      raise ArgumentError,
            "vram_budget (#{rv} bytes) cannot exceed UMA memory_budget (#{e_tot} bytes)"
    end

    if is_integer(e_tot) and is_integer(rh) and rh > e_tot do
      raise ArgumentError,
            "host_ram_budget (#{rh} bytes) cannot exceed UMA memory_budget (#{e_tot} bytes)"
    end

    {e_vram, v_src} =
      case rv do
        :auto
        when t_src == :default and is_integer(caps.recommended_working_set_bytes) and
               is_integer(e_tot) ->
          {min(e_tot, caps.recommended_working_set_bytes), :default}

        :auto ->
          {e_tot, :default}

        :unlimited ->
          if is_integer(e_tot), do: {e_tot, :default}, else: {:unlimited, vs}

        n ->
          {n, vs}
      end

    {e_host, h_src} =
      case rh do
        :auto -> {e_tot, :default}
        :unlimited -> if(is_integer(e_tot), do: {e_tot, :default}, else: {:unlimited, hs})
        n -> {n, hs}
      end

    {e_tot, e_vram, e_host,
     %{memory_budget_bytes: t_src, vram_budget_bytes: v_src, host_ram_budget_bytes: h_src}}
  end

  defp reconcile_envelopes!(
         %HostCaps{unified_memory?: false} = caps,
         {rm, ms},
         {rv, vs},
         {rh, hs}
       ) do
    def_v =
      if caps.device_total_bytes > 0, do: div(caps.device_total_bytes * 85, 100), else: :unlimited

    def_h = default_host_ram_budget(caps.host_ram_total_bytes)
    {e_tot, t_src} = if rm in [:auto, nil], do: {nil, :default}, else: {rm, ms}
    {e_vram, v_src} = discrete_sub(rv, vs, def_v, e_tot, t_src)
    {e_host, h_src} = discrete_sub(rh, hs, def_h, e_tot, t_src)

    {e_tot, e_vram, e_host,
     %{memory_budget_bytes: t_src, vram_budget_bytes: v_src, host_ram_budget_bytes: h_src}}
  end

  defp discrete_sub(:auto, _s, def_v, e_tot, t_src) when is_integer(e_tot) do
    {min_budget(def_v, e_tot), if(is_integer(def_v) and def_v < e_tot, do: :default, else: t_src)}
  end

  defp discrete_sub(:auto, _s, def_v, _, _), do: {def_v, :default}
  defp discrete_sub(val, s, _, _, _), do: {val, s}

  defp resolve_overrides!(ctx, profile, explicit_prof?) do
    nested =
      case Keyword.get(ctx.opts, :overrides) do
        nil -> %{}
        m when is_map(m) -> m
        kw when is_list(kw) -> Map.new(kw)
        other -> raise ArgumentError, "invalid :overrides #{inspect(other)}"
      end

    Enum.each(Map.keys(nested), fn k ->
      unless Map.has_key?(@default_overrides, k),
        do: raise(ArgumentError, "unknown MemoryPolicy override key: #{inspect(k)}")
    end)

    app_ov =
      case Map.get(ctx.app, :overrides) do
        m when is_map(m) -> m
        kw when is_list(kw) -> Map.new(kw)
        _ -> %{}
      end

    prof_ov = profile_overrides(profile)

    Enum.reduce(Map.keys(@default_overrides), {@default_overrides, %{}}, fn k, {ov_acc, s_acc} ->
      {val, src} =
        first_hit(
          [
            src_hit(ctx.opts, [k], &val_override!(k, &1), :opt),
            src_hit(nested, [k], &val_override!(k, &1), :opt),
            if(ctx.base != nil and Map.get(ctx.base.sources, k, :default) in [:opt, :policy],
              do: {:hit, Map.fetch!(ctx.base.overrides, k), :policy}
            ),
            if(explicit_prof? and Map.has_key?(prof_ov, k), do: {:hit, prof_ov[k], :profile}),
            src_hit(app_ov, [k], &val_override!(k, &1), :app_env),
            if(Map.has_key?(prof_ov, k), do: {:hit, prof_ov[k], :profile})
          ],
          {@default_overrides[k], :default}
        )

      {Map.put(ov_acc, k, val), Map.put(s_acc, k, src)}
    end)
  end

  ## Helpers & Validators

  defp first_hit(list, default) do
    Enum.find_value(list, default, fn
      {:hit, v, s} -> {v, s}
      _ -> nil
    end)
  end

  defp fetch_bag(bag, k) when is_list(bag), do: Keyword.fetch(bag, k)
  defp fetch_bag(bag, k) when is_map(bag), do: Map.fetch(bag, k)

  defp src_hit(bag, keys, f, src) do
    Enum.find_value(keys, fn k ->
      case fetch_bag(bag, k) do
        {:ok, v} when not is_nil(v) -> {:hit, f.(v), src}
        _ -> nil
      end
    end)
  end

  defp pol_hit(nil, _, _), do: nil

  defp pol_hit(%__MODULE__{} = b, field, skip) do
    if Map.get(b.sources, field, :default) in skip,
      do: nil,
      else: {:hit, Map.fetch!(b, field), :policy}
  end

  defp env_hit(env_fn, names, f) do
    Enum.find_value(names, fn name ->
      case fetch_env(env_fn, name) do
        nil -> nil
        v -> {:hit, f.(v), :os_env}
      end
    end)
  end

  defp apply_limits(dev_id, mem_lim, cache_lim, res_cap, scr_cap, free?) do
    with {:ok, info} <- GPU.memory_info(device_id: dev_id),
         :ok <- GPU.set_memory_limit(mem_lim, device_id: dev_id),
         :ok <- GPU.set_cache_limit(cache_lim, device_id: dev_id),
         :ok <- GPU.set_residency_cap(res_cap, device_id: dev_id),
         :ok <- GPU.set_scratch_cap(scr_cap, device_id: dev_id),
         :ok <- if(free?, do: GPU.free_pooled_memory(device_id: dev_id), else: :ok) do
      {:ok,
       %{
         memory_limit: mem_lim,
         cache_limit: cache_lim,
         residency_cap_bytes: res_cap,
         scratch_cap_bytes: scr_cap,
         orig_limits: {info.memory_limit, info.cache_limit},
         orig_caps: {Map.get(info, :residency_cap_bytes, 0), Map.get(info, :scratch_cap_bytes, 0)}
       }}
    end
  end

  defp initial_device_id!(opts, base \\ nil, fallback \\ 0) do
    cond do
      Keyword.has_key?(opts, :device_id) ->
        case Keyword.fetch!(opts, :device_id) do
          id when is_integer(id) and id >= 0 -> id
          other -> raise ArgumentError, "invalid :device_id #{inspect(other)}"
        end

      base != nil ->
        base.device_id

      match?(%__MODULE__{}, Keyword.get(opts, :policy)) ->
        Keyword.fetch!(opts, :policy).device_id

      true ->
        fallback
    end
  end

  defp read_app_config(app_fn) do
    nested =
      case app_fn.(:memory_policy) do
        kw when is_list(kw) -> Map.new(kw)
        m when is_map(m) -> m
        _ -> %{}
      end

    flat =
      Enum.reduce(@app_flat_keys, %{}, fn k, acc ->
        case app_fn.(k) do
          nil -> acc
          v -> Map.put(acc, k, v)
        end
      end)

    Map.merge(flat, nested)
  end

  @doc false
  def default_uma_budget_bytes(%HostCaps{} = caps) do
    default_host_ram_budget(max(caps.host_ram_total_bytes, caps.device_total_bytes))
  end

  defp default_host_ram_budget(total) when is_integer(total) and total > 0 do
    reserve =
      cond do
        total >= 24 * @gib -> max(4 * @gib, div(total * 20, 100))
        total <= 16 * @gib -> max(1 * @gib, div(total * 25, 100))
        true -> max(2 * @gib, div(total * 25, 100))
      end

    max(1, min(div(total * 70, 100), max(0, total - reserve)))
  end

  defp default_host_ram_budget(_), do: :unlimited

  defp default_headroom_bytes(b) when is_integer(b) and b > 0 do
    cond do
      b <= 8 * @gib -> min(512 * @mib, div(b, 12))
      b <= 32 * @gib -> min(@gib, div(b, 16))
      true -> min(2 * @gib, div(b, 20))
    end
  end

  defp default_headroom_bytes(_), do: 0

  defp profile_gpu_cache(:low_memory, _), do: 0
  defp profile_gpu_cache(:balanced, :unlimited), do: 128 * @mib
  defp profile_gpu_cache(:balanced, ref), do: min(128 * @mib, div(ref * 5, 100))
  defp profile_gpu_cache(_, :unlimited), do: 256 * @mib
  defp profile_gpu_cache(_, ref), do: min(256 * @mib, div(ref, 16))

  defp profile_overrides(:auto), do: %{}
  defp profile_overrides(:balanced), do: %{prefill_chunk_size: :auto, lm_head_shortlist: :auto}

  defp profile_overrides(:resident) do
    %{
      ple_offload: false,
      expert_offload: false,
      lm_head_shortlist: :auto,
      prefill_chunk_size: 1024,
      prefault_weights: true
    }
  end

  defp profile_overrides(:low_memory) do
    %{
      ple_offload: true,
      ple_cache_mib: 64,
      lm_head_shortlist: :off,
      prefill_chunk_size: 256,
      prefault_weights: false
    }
  end

  defp val_profile!(p) when p in @valid_profiles, do: p

  defp val_profile!(s) when is_binary(s) do
    case Map.fetch(@profile_map, String.downcase(String.trim(s))) do
      {:ok, p} -> p
      :error -> raise ArgumentError, "invalid memory profile #{inspect(s)}"
    end
  end

  defp val_profile!(other), do: raise(ArgumentError, "invalid memory profile #{inspect(other)}")

  defp val_overflow!(v) when v in @valid_overflows, do: v

  defp val_overflow!(s) when is_binary(s) do
    case String.downcase(String.trim(s)) do
      "error" -> :error
      "warn" -> :warn
      _ -> raise ArgumentError, "invalid :overflow #{inspect(s)}"
    end
  end

  defp val_overflow!(other), do: raise(ArgumentError, "invalid :overflow #{inspect(other)}")

  defp parse_budget_val!(val, label, legacy_zero?) do
    trimmed = if is_binary(val), do: String.trim(val), else: val

    if legacy_zero? and trimmed in [0, "0"] do
      :unlimited
    else
      case parse_bytes(val, allow_zero: false, allow_auto: true, allow_unlimited: true) do
        {:ok, parsed} -> parsed
        {:error, msg} -> raise ArgumentError, "invalid #{label}: #{msg}"
      end
    end
  end

  defp parse_nn_auto!(val, label) do
    case parse_bytes(val, allow_zero: true, allow_auto: true, allow_unlimited: false) do
      {:ok, parsed} -> parsed
      {:error, msg} -> raise ArgumentError, "invalid #{label}: #{msg}"
    end
  end

  defp val_override!(k, v)
       when k in [:ple_offload, :prefault_weights] and v in [:auto, true, false], do: v

  defp val_override!(k, :auto) when k in @auto_int_overrides, do: :auto

  defp val_override!(k, v)
       when k in [:ple_cache_mib, :expert_cache_mib] and is_integer(v) and v >= 0, do: v

  defp val_override!(:expert_io_threads, v) when is_integer(v) and v >= 0 and v <= 16, do: v
  defp val_override!(:expert_offload, v) when v in [:auto, true, false], do: v
  defp val_override!(:expert_offload, :all), do: true

  defp val_override!(:expert_offload, list) when is_list(list) do
    unless Enum.all?(list, &(is_integer(&1) and &1 >= 0)) and
             length(Enum.uniq(list)) == length(list) do
      raise ArgumentError, "invalid :expert_offload layer indices #{inspect(list)}"
    end

    Enum.sort(list)
  end

  defp val_override!(:kv_dtype, v) when v in @valid_kv_dtypes, do: v
  defp val_override!(:max_seq, v) when is_integer(v) and v >= 2, do: v
  defp val_override!(:allow_kv_clamp, v) when is_boolean(v), do: v
  defp val_override!(:prefill_chunk_size, v) when is_integer(v) and v >= 1, do: v
  defp val_override!(:lm_head_shortlist, false), do: :off
  defp val_override!(:lm_head_shortlist, v) when v in @valid_shortlists, do: v
  defp val_override!(k, v), do: raise(ArgumentError, "invalid override :#{k} value #{inspect(v)}")

  defp fetch_env(env_fn, name) do
    case env_fn.(name) do
      v when is_binary(v) -> if((t = String.trim(v)) == "", do: nil, else: t)
      _ -> nil
    end
  end

  defp unwrap!({:ok, pol}), do: pol
  defp unwrap!({:error, msg}) when is_binary(msg), do: raise(ArgumentError, msg)
  defp unwrap!({:error, other}), do: raise(ArgumentError, inspect(other))

  @doc false
  def min_budget(:unlimited, b), do: b
  def min_budget(a, :unlimited), do: a
  def min_budget(a, b), do: min(a, b)
end
