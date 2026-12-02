from bondsim.selftest import run


def test_selftest_passes():
    lines = []
    assert run(lines.append) == 0, "\n".join(lines)
    assert lines[-1] == "all checks passed"
