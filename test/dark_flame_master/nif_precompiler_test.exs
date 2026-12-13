defmodule DarkFlameMaster.NifPrecompilerTest do
  use ExUnit.Case, async: true

  test "CCPrecompiler configuration targets supported platforms with nif-2.16 baseline" do
    cfg = Mix.Project.config()

    assert cfg[:make_precompiler] == {:nif, CCPrecompiler}
    assert cfg[:make_precompiler_filename] == "dfm_nif"
    assert cfg[:make_precompiler_priv_paths] == ["dfm_nif.*"]
    assert cfg[:make_precompiler_nif_versions] == [versions: ["2.16"]]

    fetch_targets = Enum.sort(CCPrecompiler.all_supported_targets(:fetch))
    assert fetch_targets == ["aarch64-apple-darwin", "aarch64-linux-gnu", "x86_64-linux-gnu"]

    # Unlisted targets must fall back to source compilation rather than silently skipping the NIF.
    assert CCPrecompiler.unavailable_target("x86_64-unknown-freebsd") == :compile

    urls = ElixirMake.Artefact.available_target_urls(cfg, CCPrecompiler)
    assert length(urls) == 3

    for {{target, nif_ver}, url} <- urls do
      assert target in fetch_targets
      assert nif_ver == "2.16"
      assert url =~ "/releases/download/v#{cfg[:version]}/dark_flame_master-nif-2.16-#{target}-"
    end

    case CCPrecompiler.current_target() do
      {:ok, current}
      when current in ["aarch64-apple-darwin", "aarch64-linux-gnu", "x86_64-linux-gnu"] ->
        for otp_nif <- ["2.16", "2.17", "2.18"] do
          assert {:ok, ^current, "2.16", url} =
                   ElixirMake.Artefact.current_target_url(cfg, CCPrecompiler, otp_nif)

          assert url =~ "dark_flame_master-nif-2.16-#{current}-#{cfg[:version]}.tar.gz"
        end

      _ ->
        :ok
    end
  end
end
