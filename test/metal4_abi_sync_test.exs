defmodule DarkFlameMaster.Metal4AbiSyncTest do
  use ExUnit.Case, async: true

  @root Path.expand("..", __DIR__)
  @script Path.join(@root, "scripts/check_metal4_abi_sync.py")

  defp with_temp_abi_copy(fun) do
    tmp =
      Path.join(
        System.tmp_dir!(),
        "dfm_abi_sync_#{System.unique_integer([:positive, :monotonic])}"
      )

    files = [
      "c_src/dfm_metal4_bridge.h",
      "c_src/metal4_validate/kernel_names.inc",
      "c_src/metal4_validate/kernel_meta.inc",
      "lib/dark_flame_master/metal4_plan/abi.ex"
    ]

    try do
      for rel <- files do
        dst = Path.join(tmp, rel)
        File.mkdir_p!(Path.dirname(dst))
        File.cp!(Path.join(@root, rel), dst)
      end

      fun.(tmp)
    after
      File.rm_rf!(tmp)
    end
  end

  defp run_lint(repo_root, extra_args) do
    System.cmd(
      "python3",
      [@script, "--repo-root", repo_root | extra_args],
      stderr_to_stdout: true
    )
  end

  test "passes live Metal 4 ABI sync lint across C header, validator tables, abi.ex, and shaders" do
    {out, status} = run_lint(@root, ["--verbose"])
    assert status == 0, out
    assert out =~ "PASS: Metal 4 ABI sync lint verified"
  end

  test "detects ABI constant drift, non-contiguous IDs, kKernelNames mismatch, and uncovered meta cases" do
    with_temp_abi_copy(fn tmp ->
      {ok_out, ok_status} = run_lint(tmp, ["--skip-shaders"])
      assert ok_status == 0, ok_out

      abi_path = Path.join(tmp, "lib/dark_flame_master/metal4_plan/abi.ex")
      abi_orig = File.read!(abi_path)

      File.write!(
        abi_path,
        Regex.replace(~r/@bridge_abi\s+\d+/, abi_orig, "@bridge_abi 999", global: false)
      )

      {out1, st1} = run_lint(tmp, ["--skip-shaders"])
      assert st1 == 1
      assert out1 =~ "ABI constant drift"
      File.write!(abi_path, abi_orig)

      h_path = Path.join(tmp, "c_src/dfm_metal4_bridge.h")
      h_orig = File.read!(h_path)

      File.write!(
        h_path,
        String.replace(h_orig, "DFM_M4_K_CAST = 80,", "DFM_M4_K_CAST = 800,", global: false)
      )

      {out2, st2} = run_lint(tmp, ["--skip-shaders"])
      assert st2 == 1
      assert out2 =~ "non-contiguous kernel ID"
      File.write!(h_path, h_orig)

      names_path = Path.join(tmp, "c_src/metal4_validate/kernel_names.inc")
      names_orig = File.read!(names_path)

      File.write!(
        names_path,
        String.replace(names_orig, "\"dfm_m4_cast\"", "\"dfm_m4_cast_typo\"", global: false)
      )

      {out3, st3} = run_lint(tmp, ["--skip-shaders"])
      assert st3 == 1
      assert out3 =~ "kKernelNames[80] mismatch"
      File.write!(names_path, names_orig)

      meta_path = Path.join(tmp, "c_src/metal4_validate/kernel_meta.inc")
      meta_orig = File.read!(meta_path)

      File.write!(
        meta_path,
        String.replace(meta_orig, "case DFM_M4_K_CAST:", "/* removed */", global: false)
      )

      {out4, st4} = run_lint(tmp, ["--skip-shaders"])
      assert st4 == 1
      assert out4 =~ "uncovered kernel IDs"
      File.write!(meta_path, meta_orig)

      File.write!(
        h_path,
        String.replace(
          h_orig,
          "#define DFM_M4_M41_KERNEL_END        319u",
          "#define DFM_M4_M41_KERNEL_END        320u",
          global: false
        )
      )

      {out5, st5} = run_lint(tmp, ["--skip-shaders"])
      assert st5 == 1
      assert out5 =~ "DFM_M4_BASE_KERNEL_COUNT"
    end)
  end
end
