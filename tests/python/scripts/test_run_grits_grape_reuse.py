"""run_grits_grape.sh reuses an existing alignment only if it was made with the same settings.

Runs the real script with a stub phg-ropewalk. PYTHON is `false`, so a run that gets past the alignment step ends
with exit 1 at step 2; the script's own refusals are exit 3 (matrix not usable) and exit 2 (bad input)."""
import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "experiments/grape-training-set/exact_settings/run_grits_grape.sh"
STUB = """#!/bin/bash
if [ "$1" = version ]; then echo "stub 1.0"; exit; fi
echo run >> "{calls}"
for a in "$@"; do case $a in --npy=*) f=${{a#--npy=}};; esac; done
for r in "$@"; do :; done      # the last argument is the reads
{{ echo matrix; cat "$r"; }} > "$f"; echo bins > "$f.bins.tsv"; printf 'i\\tname\\n0\\tA\\n' > "$f.gametes.tsv"
if [ -n "$STUB_DURING" ]; then eval "$STUB_DURING"; fi
env | grep -c '^RB3_' >> "{calls}.env"
exit ${{STUB_RC:-0}}
"""
PAST_ALIGNMENT, BAD_INPUT, REFUSED = 1, 2, 3


@pytest.fixture
def run(tmp_path):
    rb = tmp_path / "phg-ropewalk"
    rb.write_text(STUB.format(calls=tmp_path / "calls"))
    rb.chmod(0o755)
    for f in ("pan.fmd", "pan.fmd.ssa", "pan.fmd.len.gz", "pan.k50_s200.lift", "reads.fa", "other.fa"):
        (tmp_path / f).write_text(f)

    (tmp_path / "calls").touch()

    def go(script=SCRIPT, stdin="", cwd=None, prefix=("bash",), **extra):
        env = {**os.environ, "RB3": str(rb), "INDEX_DIR": str(tmp_path), "READS": str(tmp_path / "reads.fa"),
               "SAMPLE": "s", "OUT": str(tmp_path / "out"), "PYTHON": "false", "THREADS": "1", "DEVICE": "cpu",
               "STUB_DURING": ""}
        env.pop("ACCEPT_ALIGNMENT", None)
        env.update({k: str(v) for k, v in extra.items()})
        p = subprocess.run([*prefix, str(script)], env=env, capture_output=True, text=True, input=stdin, cwd=cwd)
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


@pytest.mark.parametrize("reads", ["-", "/dev/stdin", "/dev/fd/0", "/proc/self/fd/0"])
def test_two_different_streams_on_stdin(run, reads):
    """Neither stream reaches refmap, with and without a finished alignment in the folder."""
    for text in (">a\nAAAA\n", ">b\nCCCC\n"):
        p, n = run(READS=reads, stdin=text)
        assert (p.returncode, n) == (BAD_INPUT, 0), p.stderr
        assert "Save it to a file first" in p.stderr
    run()
    for accept in ("", "1"):
        p, n = run(READS=reads, stdin=">c\nGGGG\n", ACCEPT_ALIGNMENT=accept)
        assert (p.returncode, n) == (BAD_INPUT, 1) and "reusing" not in p.stdout


def test_stdin_redirected_from_a_regular_file(run):
    with open(run.dir / "reads.fa") as f:
        env = {**os.environ, "RB3": str(run.dir / "phg-ropewalk"), "INDEX_DIR": str(run.dir), "READS": "/dev/stdin",
               "SAMPLE": "s", "OUT": str(run.dir / "out"), "PYTHON": "false"}
        assert subprocess.run(["bash", str(SCRIPT)], env=env, stdin=f, capture_output=True).returncode == BAD_INPUT


def test_process_substitution_and_fifo(run):
    p, n = run(prefix=("bash", "-c", 'READS=<(echo ">a") bash "$0"'))
    assert (p.returncode, n) == (BAD_INPUT, 0), p.stderr
    os.mkfifo(run.dir / "reads.fifo")
    p, n = run(READS=run.dir / "reads.fifo")
    assert (p.returncode, n) == (BAD_INPUT, 0) and "not a regular file" in p.stderr


@pytest.mark.parametrize("var,value", [("READS", "missing.fa"), ("READS", ""), ("READS", "."), ("INDEX_DIR", "missing"),
                                       ("INDEX_DIR", ""), ("RB3", "missing"), ("RB3", "."), ("RB3", "echo_function")])
def test_missing_empty_or_directory_input(run, var, value):
    extra = {var: value and (value if value == "echo_function" else run.dir / value)}
    if value == "echo_function":
        extra["BASH_FUNC_echo_function%%"] = "() { echo; }"
    if var == "RB3" and not value:
        extra["PHG_ROPEWALK"] = ""
    p, n = run(**extra)
    assert (p.returncode, n) == (BAD_INPUT, 0), p.stderr
    run()
    p, n = run(**extra)          # nor with a finished alignment
    assert (p.returncode, n) == (BAD_INPUT, 1), p.stderr


@pytest.mark.parametrize("name", ["pan.fmd.ssa", "pan.fmd.len.gz", "pan.k50_s200.lift"])
def test_missing_sidecar(run, name):
    (run.dir / name).unlink()
    p, n = run()
    assert (p.returncode, n) == (BAD_INPUT, 0) and name in p.stderr


def test_symlink_target_and_working_directory(run):
    link = run.dir / "link.fa"
    link.symlink_to(run.dir / "reads.fa")
    run(READS=link)
    assert run(READS=link)[0].returncode == PAST_ALIGNMENT
    link.unlink()
    link.symlink_to(run.dir / "other.fa")
    assert run(READS=link)[0].returncode == REFUSED
    for d, text in (("one", "AAAA"), ("two", "CCCC")):
        (run.dir / d).mkdir()
        (run.dir / d / "r.fa").write_text(text)
    out = run.dir / "out_rel"
    assert run(READS="r.fa", OUT=out, cwd=run.dir / "one")[0].returncode == PAST_ALIGNMENT
    assert run(READS="r.fa", OUT=out, cwd=run.dir / "two")[0].returncode == REFUSED


@pytest.mark.parametrize("name", ["reads.fa", "pan.fmd.ssa", "phg-ropewalk"])
def test_input_replaced_during_refmap(run, name):
    p, n = run(STUB_DURING=f'echo "# new" > {run.dir}/x; cat {run.dir}/{name} >> {run.dir}/x; '
                           f'chmod +x {run.dir}/x; mv {run.dir}/x {run.dir}/{name}')
    assert (p.returncode, n) == (REFUSED, 1), p.stderr
    assert "changed while refmap was running" in p.stderr
    if name != "phg-ropewalk":
        p, n = run()                 # not reused, not acceptable: aligned again
        assert (p.returncode, n) == (PAST_ALIGNMENT, 2), p.stderr


def test_failed_refmap_is_aligned_again(run):
    p, n = run(STUB_RC=7)
    assert (p.returncode, n) == (7, 1) and (run.align / "reads.npy").stat().st_size
    p, n = run(ACCEPT_ALIGNMENT=1)
    assert (p.returncode, n) == (PAST_ALIGNMENT, 2), p.stderr
    assert run()[1] == 2


@pytest.mark.parametrize("name", ["reads.npy", "reads.npy.bins.tsv", "reads.npy.gametes.tsv"])
def test_matrix_replaced_by_hand(run, name):
    run()
    (run.align / name).write_text("other")
    p, n = run()
    assert (p.returncode, n) == (REFUSED, 1) and f"output {name}" in p.stderr


def test_refmap_debug_variables_not_passed_on(run):
    run(RB3_NO_BATCH="1", RB3_LOCATE_REPLAY="0")
    assert (run.dir / "calls.env").read_text().split() == ["0"]


@pytest.fixture
def decoder(run):
    """Stands in for PYTHON: the decode writes one BED for each name in CHROMS, FAIL=1 stops it half-way."""
    py = run.dir / "python"
    py.write_text("""#!/bin/bash
case "$2" in
  *grape_prepare.py) mkdir -p "$4";;
  *grape_decode.py) mkdir -p "$5/bed"; echo c > "$5/calls.tsv"
    for c in $CHROMS; do printf 'h\\n%s\\n' "$TAG$c" > "$5/bed/s_${c}_imputed.bed"; done
    if [ -n "$FAIL" ]; then exit 9; fi
    echo route > "$5/decode_summary.txt"
    for c in $CHROMS; do echo "$c: 1,234 rows called, het fraction 0.5"; done >> "$5/decode_summary.txt";;
esac
""")
    py.chmod(0o755)
    return dict(PYTHON=py, MODEL="maize_best25", TAG="", FAIL="")


def test_final_bed_only_from_this_run(run, decoder):
    bed = run.dir / "out/s/s.maize_best25.imputed.bed"
    p, _ = run(**decoder, CHROMS="chr02 chr01")
    assert p.returncode == 0, p.stderr
    assert bed.read_text().split() == ["h", "chr01", "chr02"]
    decoder["TAG"] = "new_"
    assert run(**decoder, CHROMS="chr01")[0].returncode == 0
    assert bed.read_text().split() == ["h", "new_chr01"]          # chr02 of the first run is still in bed/, not used
    assert (run.dir / "out/s/maize_best25/s/bed/s_chr02_imputed.bed").exists()
    assert run(**{**decoder, "FAIL": "1", "TAG": "half_"}, CHROMS="chr01")[0].returncode == 9
    assert bed.read_text().split() == ["h", "new_chr01"]
    fresh = {**decoder, "FAIL": "1", "OUT": run.dir / "fresh"}
    assert run(**fresh, CHROMS="chr01")[0].returncode == 9
    assert not list((run.dir / "fresh/s").glob("*.bed*"))


def test_no_new_alignment_beside_old_results(run, decoder):
    run(**decoder, CHROMS="chr01")
    run.align.rename(run.dir / "moved")
    before = sorted(run.dir.glob("out/s/maize_best25/**/*"))
    p, n = run(READS=run.dir / "other.fa", MODEL="maize_parents", PARENTS="a,b")
    assert (p.returncode, n) == (REFUSED, 1) and "earlier alignment" in p.stderr
    assert sorted(run.dir.glob("out/s/maize_best25/**/*")) == before


@pytest.mark.parametrize("var,value", [("SAMPLE", ".."), ("SAMPLE", "."), ("SAMPLE", "a/b"), ("SAMPLE", "/abs"),
                                       ("MODEL", ".."), ("MODEL", "a/b")])
def test_sample_and_model_are_plain_names(run, var, value):
    p, n = run(**{var: value})
    assert (p.returncode, n) == (BAD_INPUT, 0), p.stderr
    assert not (run.dir / "out").exists()


def test_script_deletes_nothing():
    code = [line.split("#")[0] for line in SCRIPT.read_text().splitlines()]
    assert not [line for line in code if {"rm", "rmdir", "unlink", "-delete"} & set(line.split())]


def test_no_sha256_stops(run):
    """A missing or failing sha256sum must stop the run, not record an empty digest that always matches."""
    (run.dir / "bin").mkdir()
    (run.dir / "bin/sha256sum").write_text("#!/bin/bash\nexit 1\n")
    (run.dir / "bin/sha256sum").chmod(0o755)
    p, n = run(PATH=f"{run.dir}/bin:{os.environ['PATH']}")
    assert (p.returncode, n) == (2, 0)
    assert "sha256" in p.stderr


@pytest.mark.parametrize("record", ["none", "without_sha256", "format_2"])
def test_unrecorded_alignment_needs_accept(run, record):
    run()
    settings = run.align / "reads.npy.settings"
    if record == "none":
        settings.unlink()
    elif record == "format_2":      # sha256 of the inputs only; could hold "reads: - (not found)"
        settings.write_text("format: 2 (inputs by sha256)\nreads: - (not found)\n")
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
