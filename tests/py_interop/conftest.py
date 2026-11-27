from __future__ import annotations

import importlib
import pathlib
import subprocess
import sys
import zipfile
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SAMPLE_KOLV = pathlib.Path(__file__).resolve().parent / "sample_ext.kolv"


@pytest.fixture(scope="session")
def built_wheel_dir(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    out_dir = tmp_path_factory.mktemp("kolv_py_wheels")
    cmd = [
        "cargo",
        "run",
        "--manifest-path",
        str(REPO_ROOT / "Cargo.toml"),
        "--bin",
        "kolv",
        "--",
        "bind",
        "python",
        str(SAMPLE_KOLV),
        "--out",
        str(out_dir),
        "--emit-c-shim",
    ]
    res = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"kolv bind python failed:\n{res.stdout}\n{res.stderr}"

    wheels = list(out_dir.glob("sample_ext-*.whl"))
    assert len(wheels) == 1, f"expected 1 wheel in {out_dir}, got {wheels}"
    with zipfile.ZipFile(wheels[0]) as zf:
        assert zf.testzip() is None
        names = set(zf.namelist())
        assert "sample_ext.pyi" in names
        assert any(n.endswith("METADATA") for n in names)
        assert any(n.endswith("WHEEL") for n in names)
        assert any(n.endswith("RECORD") for n in names)
    return out_dir


@pytest.fixture(scope="session")
def sample_ext(built_wheel_dir: pathlib.Path):
    out_str = str(built_wheel_dir)
    if out_str not in sys.path:
        sys.path.insert(0, out_str)
    mod = importlib.import_module("sample_ext")
    assert mod.__kolv_runtime_mode__ == "zero_runtime"
    return mod
