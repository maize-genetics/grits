"""run_grits_grape.sh reuses an existing alignment only if it was made with the same settings.

Runs the real script with a stub phg-ropewalk. PYTHON is `false`, so a run that gets past the alignment step ends
with exit 1 at step 2; the script's own refusal is exit 3."""
import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "experiments/grape-training-set/exact_settings/run_grits_grape.sh"
STUB = """#!/bin/bash
if [ "$1" = version ]; then echo "stub 1.0"; exit; fi
echo run >> "{calls}"
for a in "$@"; do case $a in --npy=*) f=${{a#--npy=}};; esac; done
echo matrix > "$f"; printf 'i\\tname\\n0\\tA\\n' > "$f.gametes.tsv"
"""
PAST_ALIGNMENT, REFUSED = 1, 3


@pytest.fixture
def run(tmp_path):
    rb = tmp_path / "phg-ropewalk"
    rb.write_text(STUB.format(calls=tmp_path / "calls"))
    rb.chmod(0o755)
    for f in ("pan.fmd", "pan.fmd.ssa", "pan.fmd.len.gz", "pan.k50_s200.lift", "reads.fa", "other.fa"):
        (tmp_path / f).write_text(f)

    def go(script=SCRIPT, **extra):
        env = {**os.environ, "RB3": str(rb), "INDEX_DIR": str(tmp_path), "READS": str(tmp_path / "reads.fa"),
               "SAMPLE": "s", "OUT": str(tmp_path / "out"), "PYTHON": "false", "THREADS": "1", "DEVICE": "cpu"}
        env.pop("ACCEPT_ALIGNMENT", None)
        env.update({k: str(v) for k, v in extra.items()})
        p = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
        return p, len((tmp_path / "calls").read_text().splitlines())

    go.dir, go.align = tmp_path, tmp_path / "out/s/align"
    return go


def test_same_settings_reused_also_with_other_threads(run):
    p, n = run()
    assert (p.returncode, n) == (PAST_ALIGNMENT, 1), p.stderr
    p, n = run(THREADS=4)
    assert (p.returncode, n) == (PAST_ALIGNMENT, 1), p.stderr
    assert "same alignment settings" in p.stdout


@pytest.mark.parametrize("change", ["hit_order", "reads", "rebuilt_binary"])
def test_changed_settings_refused(run, change):
    run()
    before = (run.align / "reads.npy.settings").read_text()
    kw = {}
    if change == "hit_order":
        kw["script"] = run.dir / "edited.sh"
        text = SCRIPT.read_text()
        assert "--err-stats --no-tsv)" in text
        kw["script"].write_text(text.replace("--err-stats --no-tsv)", "--err-stats --no-tsv --original-hit-order)"))
    elif change == "reads":
        kw["READS"] = run.dir / "other.fa"
    else:      # same path and version line, other build
        with open(run.dir / "phg-ropewalk", "a") as f:
            f.write("# rebuilt\n")
    p, n = run(**kw)
    assert (p.returncode, n) == (REFUSED, 1), p.stderr
    assert "fresh OUT" in p.stderr
    assert {"hit_order": "--original-hit-order", "reads": "other.fa", "rebuilt_binary": "binary: "}[change] in p.stderr
    assert (run.align / "reads.npy.settings").read_text() == before
    # ACCEPT_ALIGNMENT is for missing settings only, never for a known mismatch
    assert run(**kw, ACCEPT_ALIGNMENT=1)[0].returncode == REFUSED
    assert run(**kw, OUT=run.dir / "fresh")[1] == 2


@pytest.mark.parametrize("name", ["reads.fa", "pan.fmd", "pan.fmd.ssa", "pan.fmd.len.gz", "pan.k50_s200.lift"])
def test_same_size_edit_in_place_refused(run, name):
    f = run.dir / name
    f.write_text(">r1\nACGTACGT\n")
    run()
    stat = f.stat()
    f.write_text(">r1\nACGTACTT\n")      # one base, same path and size; keep the times as well
    os.utime(f, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert f.stat().st_size == stat.st_size
    p, n = run()
    assert (p.returncode, n) == (REFUSED, 1), p.stderr
    changed = [line for line in p.stderr.splitlines() if line[:2] in ("< ", "> ")]
    assert len(changed) == 2 and all(f"/{name} (" in line and "sha256" in line for line in changed)
    f.write_text(">r1\nACGTACGT\n")      # original content back: reused again
    p, n = run()
    assert (p.returncode, n) == (PAST_ALIGNMENT, 1), p.stderr


def test_streamed_reads_never_reused(run):
    fifo = run.dir / "reads.fifo"
    os.mkfifo(fifo)
    assert run(READS=fifo)[1] == 1
    p, n = run(READS=fifo)
    assert (p.returncode, n) == (REFUSED, 1), p.stderr


def test_no_sha256_stops(run):
    """A missing or failing sha256sum must stop the run, not record an empty digest that always matches."""
    (run.dir / "bin").mkdir()
    (run.dir / "bin/sha256sum").write_text("#!/bin/bash\nexit 1\n")
    (run.dir / "bin/sha256sum").chmod(0o755)
    (run.dir / "calls").touch()
    p, n = run(PATH=f"{run.dir}/bin:{os.environ['PATH']}")
    assert (p.returncode, n) == (2, 0)
    assert "sha256" in p.stderr


@pytest.mark.parametrize("record", ["none", "without_sha256"])
def test_unrecorded_alignment_needs_accept(run, record):
    run()
    settings = run.align / "reads.npy.settings"
    if record == "none":
        settings.unlink()
    else:      # as written by the first version of the guard: path and size only
        settings.write_text(f"binary: {run.dir}/phg-ropewalk\nreads: {run.dir}/reads.fa (8 bytes)\n")
    p, n = run()
    assert (p.returncode, n) == (REFUSED, 1)
    assert "ACCEPT_ALIGNMENT=1" in p.stderr
    p, n = run(ACCEPT_ALIGNMENT=1)
    assert (p.returncode, n) == (PAST_ALIGNMENT, 1), p.stderr
    assert "sha256" in settings.read_text()
    p, n = run()      # recorded now
    assert (p.returncode, n) == (PAST_ALIGNMENT, 1), p.stderr
