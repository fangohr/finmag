"""Every native module must rebuild when the environment prefix changes.

The native extensions link against the pixi environment they were built in
(the built ``.so`` files carry an RPATH into ``<prefix>/lib``), so a module
built for one environment prefix must not be reused by another. When the
DOLFINx environment moved from ``.pixi/envs/dolfinx`` to
``.pixi/envs/default``, the Boost.Python modules rebuilt (their object files
live under the per-prefix ``OBJ_DIR``), but the Cython ``treecode_bem.so``
rule depended only on its sources, so an upgraded checkout kept a module
linked to the old environment.

``native/Makefile`` derives ``OBJ_DIR`` from the Python prefix, so pointing
``OBJ_DIR`` at an empty directory is exactly what a new prefix looks like to
make. ``make -q`` (question mode) runs no recipes: it exits 0 if a target is
up to date and 1 if it would be rebuilt. [Claude Opus 5.5]
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

NATIVE_DIR = Path(__file__).resolve().parents[3] / "native"
MODULE_DIR = "../src/finmag/native"

pytestmark = pytest.mark.skipif(
    shutil.which("make") is None, reason="needs make (the native build tool)"
)


def _make(*args):
    env = dict(os.environ, WRITE_FINMAG_VERSION="0")
    return subprocess.run(
        ["make", "-s", "-C", str(NATIVE_DIR), *args],
        capture_output=True,
        text=True,
        env=env,
    )


def _modules():
    result = _make("print-MODULES")
    assert result.returncode == 0, result.stderr
    modules = result.stdout.split()
    assert modules, "native/Makefile reports no MODULES"
    return modules


@pytest.mark.parametrize("module", ["bem_arrays.so", "sundials.so", "treecode_bem.so", "fmm.so"])
def test_module_rebuilds_for_a_new_environment_prefix(module, tmp_path):
    if module not in _modules():
        pytest.skip(f"{module} is not built in this environment")
    target = f"{MODULE_DIR}/{module}"
    current = _make("-q", target)
    if current.returncode != 0:
        pytest.skip(
            f"{module} is not built and up to date for this prefix; "
            "run `pixi run dolfinx-native-build` first"
        )
    fresh = _make("-q", f"OBJ_DIR={tmp_path / 'obj'}", target)
    assert fresh.returncode == 1, (
        f"{module} counts as up to date for a new environment prefix "
        f"(make -q exit {fresh.returncode}), so an existing build linked to "
        "another environment would be reused"
    )
