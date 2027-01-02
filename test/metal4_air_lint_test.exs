defmodule DarkFlameMaster.Metal4AirLintTest do
  use ExUnit.Case, async: true

  @script Path.expand("../scripts/check_metal4_air.py", __DIR__)

  defp run_ir_check(ir_text, ir_name \\ "synthetic.metal") do
    tmp =
      Path.join(
        System.tmp_dir!(),
        "dfm_air_lint_#{System.unique_integer([:positive])}.ll"
      )

    File.write!(tmp, ir_text)

    try do
      System.cmd("python3", [@script, "--check-ir", tmp, "--ir-name", ir_name],
        stderr_to_stdout: true
      )
    after
      File.rm(tmp)
    end
  end

  test "accepts clean kernel IR with no accidental outlines, array spills, or loop divs" do
    ir = """
    define void @dfm_clean_kernel(float addrspace(1)* %out) #0 {
    entry:
      %a = alloca [2 x i32], align 4
      %p0 = getelementptr inbounds [2 x i32], [2 x i32]* %a, i64 0, i64 0
      store i32 1, i32* %p0, align 4
      ret void
    }
    attributes #0 = { nounwind }
    !air.kernel = !{!0}
    !0 = !{void (float addrspace(1)*)* @dfm_clean_kernel}
    """

    {out, status} = run_ir_check(ir)
    assert status == 0, out
    assert out =~ "OK:"
  end

  test "rejects accidental Clang -O2 outlined helper called from kernel" do
    ir = """
    define internal fastcc float @_ZL10hot_helperf(float %x) #0 {
    entry:
      ret float %x
    }
    define void @dfm_kernel(float %x) #0 {
    entry:
      %r = call fastcc float @_ZL10hot_helperf(float %x)
      ret void
    }
    attributes #0 = { nounwind }
    !air.kernel = !{!0}
    !0 = !{void (float)* @dfm_kernel}
    """

    {out, status} = run_ir_check(ir)
    assert status == 1
    assert out =~ "accidental Clang -O2 outline"
    assert out =~ "_ZL10hot_helperf"
  end

  test "rejects outlined helper taking cooperative_tensor even when marked noinline" do
    ir = """
    define internal fastcc void @_ZL9bad_storeIN5metal18cooperative_tensorIfEEEvi() #1 {
    entry:
      ret void
    }
    define void @dfm_kernel() #0 {
    entry:
      call fastcc void @_ZL9bad_storeIN5metal18cooperative_tensorIfEEEvi()
      ret void
    }
    attributes #0 = { nounwind }
    attributes #1 = { noinline nounwind }
    !air.kernel = !{!0}
    !0 = !{void ()* @dfm_kernel}
    """

    {out, status} = run_ir_check(ir, "qmm_nax.metal")
    assert status == 1
    assert out =~ "forbidden outlined cooperative_tensor/matmul2d helper"
  end

  test "rejects unallowlisted dynamic-indexed private array alloca" do
    ir = """
    define void @dfm_spill_kernel(i32 %idx) #0 {
    entry:
      %arr = alloca [16 x float], align 4
      %p = getelementptr inbounds [16 x float], [16 x float]* %arr, i32 0, i32 %idx
      store float 1.0, float* %p, align 4
      ret void
    }
    attributes #0 = { nounwind }
    !air.kernel = !{!0}
    !0 = !{void (i32)* @dfm_spill_kernel}
    """

    {out, status} = run_ir_check(ir)
    assert status == 1
    assert out =~ "private array alloca [16 x float]"
  end

  test "rejects unallowlisted integer division inside a loop" do
    ir = """
    define void @dfm_loop_div_kernel(i32 %n, i32 %d) #0 {
    entry:
      br label %loop
    loop:
      %i = phi i32 [ 0, %entry ], [ %next, %loop ]
      %q = udiv i32 %i, %d
      %next = add i32 %i, 1
      %cond = icmp ult i32 %next, %n
      br i1 %cond, label %loop, label %exit
    exit:
      ret void
    }
    attributes #0 = { nounwind }
    !air.kernel = !{!0}
    !0 = !{void (i32, i32)* @dfm_loop_div_kernel}
    """

    {out, status} = run_ir_check(ir)
    assert status == 1
    assert out =~ "loop integer div/rem in @dfm_loop_div_kernel"
  end

  test "passes live Metal 4 AIR lint across all shaders or skips cleanly without toolchain" do
    {out, status} = System.cmd("python3", [@script, "--verbose"], stderr_to_stdout: true)
    assert status == 0, out
    assert out =~ "PASS: Metal 4 AIR lint" or out =~ "SKIP: Metal 4"
  end
end
