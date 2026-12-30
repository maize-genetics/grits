"""The grits-run-sample entry points find phg-ropewalk under its new and its older variable names.

Runs the real align_sample.sh and check_setup.sh with a stub binary that records its calls. The legacy config is a
copy of the grits.env template from before the PHG-Ropewalk rename: it only knows GRITS_ROPEBWT3."""
import os
import subprocess
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[3] / ".claude/skills/grits-run-sample/scripts"
LEGACY_ENV = """\
: "${{GRITS_ROPEBWT3:={rb3}}}"
: "${{GRITS_INDEX:={d}/pan.fmd}}"
: "${{GRITS_LIFT:={d}/pan.lift}}"
: "${{GRITS_CKPT:={d}/model.ckpt}}"
: "${{GRITS_PY:={d}/python}}"
: "${{GRITS_LD:=}}"
: "${{GRITS_REF_PREFIX:=B73}}"
export GRITS_ROPEBWT3 GRITS_INDEX GRITS_LIFT GRITS_REF_PREFIX GRITS_CKPT GRITS_PY GRITS_LD
"""


def _exe(path, text):
    path.write_text("#!/bin/bash\n" + text)
    path.chmod(0o755)
    return path


@pytest.fixture
def box(tmp_path):
    for name in ("old", "new", "own"):
        _exe(tmp_path / name, f'echo "{name} $1" >> "{tmp_path}/calls"\n'
                              'if [ $# -gt 1 ]; then printf "r1\\tx\\tEXACT\\n"; else echo "  --err-noclip"; fi\n')
    _exe(tmp_path / "python", "exit 0\n")
    (tmp_path / "reads.fq").write_text("@r1\nACGT\n+\nIIII\n")
    (tmp_path / "legacy.env").write_text(LEGACY_ENV.format(rb3=tmp_path / "old", d=tmp_path))
    return tmp_path


def _run(box, script, config="legacy.env", **extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GRITS_") and k != "PHG_ROPEWALK"}
    if config:
        env["GRITS_ENV"] = str(box / config)
    env.update({k: str(v) for k, v in extra.items()})
    args = [str(box / "out"), "1", str(box / "reads.fq")] if script == "align_sample.sh" else []
    p = subprocess.run(["bash", str(SCRIPTS / script), *args], env=env, capture_output=True, text=True)
    calls = box / "calls"
    return p, calls.read_text().split("\n")[:-1] if calls.exists() else []


@pytest.mark.parametrize("script", ["align_sample.sh", "check_setup.sh"])
class TestBinaryVariable:
    def test_legacy_config_only_old_name(self, box, script):
        p, calls = _run(box, script)
        assert "not set" not in p.stdout + p.stderr
        assert calls == ["old refmap"]
        if script == "align_sample.sh":
            assert p.returncode == 0, p.stderr
        else:
            assert "GRITS_ROPEBWT3 is deprecated" in p.stdout

    def test_new_name_wins_over_both_others(self, box, script):
        p, calls = _run(box, script, GRITS_PHG_ROPEWALK=box / "new", PHG_ROPEWALK=box / "own")
        assert calls == ["new refmap"]
        assert "deprecated" not in p.stdout

    def test_old_name_wins_over_phg_ropewalk(self, box, script):
        assert _run(box, script, PHG_ROPEWALK=box / "own")[1] == ["old refmap"]

    @pytest.mark.parametrize("var,name", [("GRITS_PHG_ROPEWALK", "new"), ("GRITS_ROPEBWT3", "old"),
                                          ("PHG_ROPEWALK", "own")])
    def test_bundled_config(self, box, script, var, name):
        paths = dict(GRITS_INDEX=box / "pan.fmd", GRITS_LIFT=box / "pan.lift", GRITS_CKPT=box / "model.ckpt",
                     GRITS_PY=box / "python")
        assert _run(box, script, config=None, **paths, **{var: box / name})[1] == [f"{name} refmap"]

    def test_no_name_set(self, box, script):
        (box / "legacy.env").write_text(LEGACY_ENV.format(rb3="", d=box))
        p, calls = _run(box, script)
        assert p.returncode != 0 and calls == []
        assert "GRITS_PHG_ROPEWALK" in p.stdout + p.stderr and "set" in p.stdout + p.stderr
