defmodule DarkFlameMaster.Speculative.AdaptiveVerify.Math do
  @moduledoc false

  @dim 6
  @logit_clamp 30.0
  @finite_bound 1.0e12

  def dim, do: @dim

  def finite?(v) when is_integer(v), do: abs(v) <= @finite_bound
  def finite?(v) when is_float(v), do: v == v and abs(v) <= @finite_bound
  def finite?(_), do: false

  def clamp(v, lo, hi), do: v |> max(lo) |> min(hi)

  def sigmoid(z) do
    zc = clamp(z, -@logit_clamp, @logit_clamp)

    if zc >= 0.0 do
      1.0 / (1.0 + :math.exp(-zc))
    else
      ez = :math.exp(zc)
      ez / (1.0 + ez)
    end
  end

  def dot6(a, b) do
    elem(a, 0) * elem(b, 0) +
      elem(a, 1) * elem(b, 1) +
      elem(a, 2) * elem(b, 2) +
      elem(a, 3) * elem(b, 3) +
      elem(a, 4) * elem(b, 4) +
      elem(a, 5) * elem(b, 5)
  end

  def scale6(t, s) do
    {
      elem(t, 0) * s,
      elem(t, 1) * s,
      elem(t, 2) * s,
      elem(t, 3) * s,
      elem(t, 4) * s,
      elem(t, 5) * s
    }
  end

  def cap_l2_norm(v, cap) do
    nsq = dot6(v, v)
    if nsq > cap * cap, do: scale6(v, cap / :math.sqrt(nsq)), else: v
  end

  def step_weights(w, step, max_w) do
    for i <- 0..(@dim - 1) do
      clamp(elem(w, i) - elem(step, i), -max_w, max_w)
    end
    |> List.to_tuple()
  end

  def diag_matrix(n, val) do
    for i <- 0..(n - 1) do
      for j <- 0..(n - 1) do
        if i == j, do: val * 1.0, else: 0.0
      end
      |> List.to_tuple()
    end
    |> List.to_tuple()
  end

  def update_hessian(h, x, s, decay, l2) do
    prior_diag = (1.0 - decay) * l2

    for i <- 0..(@dim - 1) do
      row = elem(h, i)
      xi = elem(x, i)

      for j <- 0..(@dim - 1) do
        decay * elem(row, j) + if(i == j, do: prior_diag, else: 0.0) + s * xi * elem(x, j)
      end
      |> List.to_tuple()
    end
    |> List.to_tuple()
  end

  def cholesky_solve6(h, b) do
    with {:ok, l} <- cholesky_factor(h) do
      y = forward_sub(l, b)
      x = backward_sub(l, y)
      if x |> Tuple.to_list() |> Enum.all?(&finite?/1), do: {:ok, x}, else: :error
    end
  end

  defp cholesky_factor(h) do
    Enum.reduce_while(0..(@dim - 1), {:ok, {}}, fn i, {:ok, l_acc} ->
      h_row = elem(h, i)

      row_res =
        Enum.reduce_while(0..i, {:ok, []}, fn j, {:ok, rev} ->
          cur = rev |> Enum.reverse() |> List.to_tuple()

          if j < i do
            lj = elem(l_acc, j)

            sum =
              if j == 0,
                do: 0.0,
                else: Enum.reduce(0..(j - 1), 0.0, &(&2 + elem(cur, &1) * elem(lj, &1)))

            dj = elem(lj, j)

            if dj <= 1.0e-12,
              do: {:halt, :error},
              else: {:cont, {:ok, [(elem(h_row, j) - sum) / dj | rev]}}
          else
            sum =
              if i == 0 do
                0.0
              else
                Enum.reduce(0..(i - 1), 0.0, fn k, a ->
                  v = elem(cur, k)
                  a + v * v
                end)
              end

            dsq = elem(h_row, i) - sum

            if dsq <= 1.0e-12,
              do: {:halt, :error},
              else: {:cont, {:ok, [:math.sqrt(dsq) | rev]}}
          end
        end)

      case row_res do
        {:ok, rev} ->
          row = (Enum.reverse(rev) ++ List.duplicate(0.0, @dim - 1 - i)) |> List.to_tuple()
          {:cont, {:ok, Tuple.insert_at(l_acc, i, row)}}

        :error ->
          {:halt, :error}
      end
    end)
  end

  defp forward_sub(l, b) do
    Enum.reduce(0..(@dim - 1), {}, fn i, y_acc ->
      lr = elem(l, i)

      sum =
        if i == 0,
          do: 0.0,
          else: Enum.reduce(0..(i - 1), 0.0, &(&2 + elem(lr, &1) * elem(y_acc, &1)))

      Tuple.insert_at(y_acc, i, (elem(b, i) - sum) / elem(lr, i))
    end)
  end

  defp backward_sub(l, y) do
    init = List.duplicate(0.0, @dim) |> List.to_tuple()

    Enum.reduce((@dim - 1)..0//-1, init, fn i, x_acc ->
      sum =
        if i == @dim - 1 do
          0.0
        else
          Enum.reduce(
            (i + 1)..(@dim - 1),
            0.0,
            &(&2 + elem(elem(l, &1), i) * elem(x_acc, &1))
          )
        end

      put_elem(x_acc, i, (elem(y, i) - sum) / elem(elem(l, i), i))
    end)
  end

  def extract_raw_values(%Nx.Tensor{shape: {_}, type: {k, _}} = t) when k in [:f, :bf] do
    vals = t |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_flat_list()
    if vals == [], do: {:error, :empty}, else: {:ok, vals}
  end

  def extract_raw_values(%Nx.Tensor{}), do: {:error, :non_finite}

  def extract_raw_values(m) when is_map(m),
    do: if(map_size(m) == 0, do: {:error, :empty}, else: {:ok, Map.values(m)})

  def extract_raw_values([]), do: {:error, :empty}
  def extract_raw_values([{_, _} | _] = pairs), do: {:ok, Enum.map(pairs, &elem(&1, 1))}
  def extract_raw_values(vals) when is_list(vals), do: {:ok, vals}
  def extract_raw_values(_), do: {:error, :non_finite}

  def compute_dist_features(vals, :logits, temp) do
    with {:ok, scaled, m1, m2} <- scan_logits(vals, temp) do
      {se, sh} =
        Enum.reduce(scaled, {0.0, 0.0}, fn v, {a, b} ->
          d = v - m1

          if d < -60.0 do
            {a, b}
          else
            e = :math.exp(d)
            {a + e, b + e * d}
          end
        end)

      if se <= 0.0 do
        {:error, :non_finite}
      else
        margin = if m2 == :none, do: 8.0, else: m1 - m2
        {:ok, {1.0 / se, margin, max(0.0, :math.log(se) - sh / se)}}
      end
    end
  end

  def compute_dist_features(vals, :probs, _temp) do
    with {:ok, floats, sum} <- scan_probs(vals) do
      if sum <= 1.0e-12 do
        {:error, :non_finite}
      else
        {p1, p2, ent} =
          Enum.reduce(floats, {0.0, 0.0, 0.0}, fn v, {t1, t2, h} ->
            p = v / sum
            hn = if p > 1.0e-12, do: h - p * :math.log(p), else: h

            cond do
              p >= t1 -> {p, t1, hn}
              p > t2 -> {t1, p, hn}
              true -> {t1, t2, hn}
            end
          end)

        {:ok, {p1, :math.log(max(p1, 1.0e-6) / max(p2, 1.0e-6)), max(0.0, ent)}}
      end
    end
  end

  defp scan_logits(vals, temp) do
    Enum.reduce_while(vals, {:ok, [], :none, :none}, fn v, {:ok, acc, m1, m2} ->
      if finite?(v) do
        s = v * 1.0 / temp

        {n1, n2} =
          cond do
            m1 == :none -> {s, :none}
            s >= m1 -> {s, m1}
            m2 == :none or s > m2 -> {m1, s}
            true -> {m1, m2}
          end

        {:cont, {:ok, [s | acc], n1, n2}}
      else
        {:halt, {:error, :non_finite}}
      end
    end)
  end

  defp scan_probs(vals) do
    Enum.reduce_while(vals, {:ok, [], 0.0}, fn v, {:ok, acc, s} ->
      if finite?(v) and v >= 0.0 do
        {:cont, {:ok, [v * 1.0 | acc], s + v * 1.0}}
      else
        {:halt, {:error, :non_finite}}
      end
    end)
  end

  def encode_features(f) when is_map(f) do
    with {:ok, top1} <- opt_finite(f, :top1_prob, 0.5),
         {:ok, margin} <- opt_finite(f, :logit_margin, 0.0),
         {:ok, ent} <- opt_finite(f, :entropy, 0.0),
         {:ok, pos} <- opt_finite(f, :position, 1.0),
         {:ok, streak} <- opt_finite(f, :streak, 0.0),
         true <-
           top1 >= 0.0 and top1 <= 1.0 + 1.0e-6 and ent >= -1.0e-6 and pos >= 0.0 and
             streak >= 0.0 do
      {:ok,
       {1.0, clamp(top1, 0.0, 1.0) - 0.5, :math.tanh(clamp(margin, -20.0, 20.0) / 4.0),
        :math.tanh(clamp(max(ent, 0.0), 0.0, 20.0) / 2.0), min(max(pos - 1.0, 0.0), 31.0) / 15.0,
        :math.tanh(min(max(streak, 0.0), 32.0) / 4.0)}}
    else
      _ -> :error
    end
  end

  def encode_features(_), do: :error

  defp opt_finite(map, key, default) do
    case Map.fetch(map, key) do
      :error -> {:ok, default}
      {:ok, v} -> if finite?(v), do: {:ok, v * 1.0}, else: :error
    end
  end
end
