# GRITS on grape: the exact parameters we use, reads to BED

Written 16 December 2026, updated 18 December 2026 (new grape model and decode settings: section R, read it
first) and 21 December 2026 (**decoding is whole-chromosome only**: the 512-row window decode and mode `grape61` were
removed; the maize modes now decode whole chromosomes without peel; see "21 December" below) and 28 December 2026
(ropebwt3-phg `a96d921`: refmap hits in sorted order by default and `--no-tsv`; new checksums in section 8). Later on 28 December 2026 ropebwt3-phg was renamed
**PHG-Ropewalk** (https://github.com/maize-genetics/PHG-Ropewalk) and its binary `ropebwt3` became `phg-ropewalk`;
commands, options and outputs are unchanged, so the steps below name the new binary. Release 1.0 (tag
`phg-ropewalk-1.0`) contains these changes and is the version to install now; it reproduces the read-matrix checksums of
section 8 (measured 30 December 2026) and the calls of both maize modes there; the grape-model decodes were not re-run with it.
Covers the 61-haplotype Vitis panel (reference PN40024-T2T), amplicon (rhAmpSeq) and whole-genome
(skim/WGS) samples. Everything here was run and checked on our side; numbers are labelled **measured** or
**inferred**. Sections 0 and 6 are about the earlier (16 Dec) settings and results.

Placeholders: `<phg-ropewalk>` the PHG-Ropewalk (formerly ropebwt3-phg) binary `phg-ropewalk`, `<index_dir>` the Vitis_subset_index folder, `<grits_repo>` a GRITS
checkout, `<helper_dir>` the folder with `grape_prepare.py` and `grape_decode.py`, `<grape_v2wgs_checkpoint>` (new, recommended) /
`<grape_checkpoint>` (earlier amplicon-only grape model) / `<maize_checkpoint>` the model files, `<reads>` one sample's reads, `<aln>` an alignment output folder, `<run>` a
decode folder (its last path component must be the sample name: BED files are named after it).

A ready-made script, `run_grits_grape.sh` (beside this file), does all of it for one sample with any model / mode.

---

## R. Recommended settings for grape (18 December 2026)

**Use from now on, for amplicon and whole-genome samples alike** (script: `MODEL=grape61_v2wgs`, the default):

| What | Setting |
|---|---|
| model | `grape-v2wgs-stage2/last.ckpt` (sha256 `ff088234fe4861162fa9cb1e2b6ec59fdd4117d0ef84e325e4a51405b757defd`), trained on simulated grape amplicon **and** whole-genome reads. Location: `<grape_v2wgs_checkpoint>` (shared model folder, `grape-v2wgs-stage2/`) |
| alignment | unchanged (section 3) |
| founders offered | all 61, plain sorted order (unchanged, section 4) |
| decode | whole chromosome (`decode="wholechrom"`, one path per chromosome), **peel second pass off**, exact factorised pair decode (`hap_decode=dict(mode="factor")`), batch 64; everything else in preset `placedfix_hetdel_hs_peel` unchanged (route, homoroute, del_rho, router threshold, hap_switch) |
| amplicon vs whole-genome | **the same settings for both**; nothing to choose. `decode_summary.txt` line 2 records the sample's called rows per Mb (measured: amplicon inputs 2.6-22.6, whole-genome 239 at 0.2x and 1,400-7,600 at 1-3x) |
| distance-aware switch cost `xo_gap` | **off** (optional: `XO_GAP_BP=77563` in the script, `--xo-gap 77563` in `grape_decode.py`; then applied to every sample). Not recommended, see "Why" |

`grape_decode.py` call: `python -I <helper_dir>/grape_decode.py <grits_repo> <grape_v2wgs_checkpoint> <run> --decode wholechrom --no-peel --factorised --batch 64`
(since 21 Dec these options are the default: `grape_decode.py <grits_repo> <checkpoint> <run>` is the same call)

**This needs newer GRITS code, now on GitHub.** The new decode options (whole-chromosome decode with the
factorised decoder, peel off) are on branch **`grape-decode-modes`** of maize-genetics/grits (commit `7eb3c81` or
later; stacked on branch `grape-training-set`, `7383408`, which is forked from `develop` `c45d807`). Get it with:

```
git clone https://github.com/maize-genetics/grits.git <grits_repo>
cd <grits_repo> && git checkout grape-decode-modes
```

The same branch has this package under `experiments/grape-training-set/exact_settings/` (use it as `<helper_dir>`).
On `develop` the new options are missing and the decode stops with an error; without the options `develop` runs the
earlier decode (modes `grape61` / `maize_*`, section 1). With the options off, `grape-decode-modes` reproduces the
earlier calls byte for byte (section 8, re-checked 18 Dec).

**Why** (all measured, decode comparison of 17 Dec, grape-v2wgs, same inputs in every arm):

- Peel hurts on amplicon data: false founder changes per progeny (> 1 Mb from any true one) **76 without peel vs
  201 with peel** (simulated family with an out-of-panel father, HP1) and **3.2 vs 8.6** (in-panel father,
  Y52212315); in-panel simulated individuals: changes per chromosome per parent 0.76 without vs 1.15 with peel
  (0.92 true), by-name accuracy 94.9% vs 94.1%.
- Real progeny F2-35 x DVIT2027 (32 libraries, all 61 offered): **0.75 changes per chromosome per parent without
  peel vs 0.88 with peel; ~0.74 expected**.
- Whole-genome, simulated test individuals (220, 0.1-4x): accuracy by name **90.3% whole chromosome vs 86.4%
  window + peel** (the earlier default), changes per chromosome per parent 24.0 vs 35.8 (1.28 true). On real deep
  vine F05 (two disjoint read halves) whole chromosome without peel is the most reproducible arm at every depth
  (e.g. 4x: 63.7% vs 54.0% of grid points name the same accession pair).
- **`xo_gap` does not help with the whole-chromosome decode** (measured 18 Dec, all 250 simulated whole-genome
  test individuals, same decode with and without `xo_gap=77563`): overall 89.90% vs 90.13% by name and 28.0 vs
  24.8 changes per chromosome per parent (1.29 true). It helps only at 0.1-0.3x (changes -25%, +0.4-0.6 points by
  name) and hurts from 0.3x up (1-4x: +23-42% changes, -0.7 to -0.8 points). It is therefore off; it was a gain
  only with the window decode (switches -24 to -29%).
- On amplicon data whole chromosome = window in practice (an amplicon chromosome is a few hundred rows,
  about one window).
- Speed: factorised decode gives identical calls (0 differing of 9.0 million rows tested) and is faster: amplicon
  sample 0.4-0.6 s vs 2.8-3.5 s per decode (window + peel, full lattice); a whole-genome sample decoded alone in
  whole-chromosome mode was not faster in the 17-Dec tests. Script run times on 18 Dec (GPU, alignment excluded;
  model loading, preparation and decode): amplicon sample 48-52 s with the new default vs 49-51 s with mode
  `grape61`; a real skim sample of 3.8 million rows (~2-4x) 190 s, where the 17-Dec evaluation's full-lattice
  whole-chromosome decode of it alone took 718 s (measured; shared GPU, so +-2x).
- The new model matches the amplicon-only model on amplicon data (simulated test split 94.13% vs 94.07% by name)
  and fragments whole-genome data 4-7x less on real skim samples.

**Trade-off we accept:** with peel the whole-chromosome decode scores +1.2 points better by name on simulated
whole-genome data (91.5% vs 90.3%), but on real F05 its extra changes are not reproduced by the other read half
(-2.8 to -5 points agreement). "Whole chromosome, no peel" is the only setting that is never worst.

**What changed versus the results we sent before 18 Dec:** those used the amplicon-only model `grape-v1-stage2`
(or the maize model) with the window + peel decode (modes `grape61`, `maize_best25`, `maize_parents` as they were
then). They remain reproducible exactly, but only with GRITS commit `f0662cb` (its script keeps those modes; section 8
lists their checksums). Since 21 Dec the current code has no window decode (see "21 December" above).

**Known limits:** the new model still over-calls founder changes on whole-genome data (20-40 per chromosome per
parent against ~1.3 true on simulated data; changes still rise with depth on real samples); it was trained on
whole-genome depths up to 4x. Do **not** use the whole-chromosome decode with the older amplicon-only model on
whole-genome data (it makes that model worse, -4 to -7 points by name).

### 21 December 2026: whole-chromosome decode only

GRITS now decodes every chromosome as one path, always (project decision; GRITS `CLAUDE.md`, "Decoding invariant:
whole chromosome only"). The per-window decode was removed from the code, not just switched off:

- `grape_decode.py` has no window mode any more: without options it runs the recommended decode (whole chromosome,
  no peel, factorised, batch 64). `--decode wholechrom`, `--no-peel` and `--factorised` are still accepted (old
  command lines keep working) and change nothing; `--decode window` stops with an error. `--peel` adds the peel pass
  back (not recommended for grape); `--lattice` uses the full pair lattice (same calls, slower; for checks).
- `run_grits_grape.sh`: modes `grape61_v2wgs` (default, unchanged: its checksums below reproduce byte for byte,
  measured 21 Dec), `maize_best25` and `maize_parents`, the latter two now with the same whole-chromosome decode
  without peel (new checksums in section 8). Mode `grape61` (amplicon-only model with the window + peel decode) was
  removed; the script stops with an error naming the alternative.
- Results made with the window decode (everything sent before 18 Dec, and the `grape61` / maize rows of section 8
  marked "earlier") are reproducible only from GRITS commit **`f0662cb`** (branch `grape-decode-modes`), whose
  script still has those modes.
- GRITS code: local branch `local/wholechrom-only`, stacked on `grape-decode-modes` (`f0662cb`); not on GitHub yet
  (the branch name there will be given when it is pushed).

---

## 0. Short answer: why your run may differ from ours

- **Your alignments are exactly ours.** The 40 simulated samples you sent were aligned with the same refmap options
  (only `-t 16` vs our `-t 8` and the file paths differ). Re-aligning all 40 from `reads.fa.gz` with our binary and
  index gives byte-identical `reads.npy`, `.bins.tsv`, `.gametes.tsv`, `.layout.tsv`, `refmap.tsv` and ps4g body
  (40 of 40, measured). So the decodes from your alignments and from ours are identical too (calls and BED, 40 of 40,
  every model). A difference in your results must come from a step after alignment, or from an alignment run with
  other options. We did not get your downstream steps (windowing, model, decode call), so we cannot say which.
- **If you ran refmap with program defaults, that alone explains a large difference.** With only the required options
  (`--ref-prefix`, `--lift`, `--npy`, `--ps4g`, `--anchor-dist-npy`), on 10 Y52212315-family samples (medians,
  measured), per-haplotype accuracy by name falls from 97.0% to 46.5% (grape model), 95.4% to 45.1% (maize, best 25)
  and 96.8% to 47.1% (maize, parents only); true crossovers found within 1 Mb fall from 79% to 41% (grape model).
  About half the called rows land more than 1 kb from any amplicon (misplaced reads) and the router calls the samples
  homozygous.
- **The settings that matter are the three lift options** `--lift-local-win=20000 --lift-chain-nb=3
  --lift-chain-interp` (measured, section 6): dropping only these gives 48.8% (grape model, 3 samples) against 96.2%
  with them; dropping only the read/error filters gives 96.6%. `-l 19` vs the default 31 makes no difference at all
  here (byte-identical matrices with everything else standard, 10 of 10 samples), and `--max-occ=-1` vs default
  changes the matrix slightly but not the accuracy. Without the lift options refmap is also 7-15 times slower.

Flag-by-flag, your refmap command (from your `refmap.log`, identical in all 40) against ours:

| Option | Yours | Ours | Program default |
|---|---|---|---|
| binary | your ropebwt3-phg build, version 3.10-r281 | ropebwt3-phg `ca21f5f`, version 3.10-r281 | |
| index / lift | your `Vitis_subset_index/pan.fmd`, `pan.k50_s200.lift` | our copy of the same folder (supplied by you) | |
| `-t` | 16 | 8 | 4 (no effect on output) |
| `-M -l 19 --ref-prefix=PN40024-T2T_ --max-occ=-1 --bin-size=256 --anchor-dist-npy --anchor-dist-thresh=2000 --lift-local-win=20000 --lift-chain-nb=3 --lift-chain-interp --placed-min-chr-agree=1 --exact-min-asm-agree=1 --exact-max-ref-hits=1 --placed-max-spread=1000000 --min-core-len=100 --err-noclip --err-max-events=1 --filter-stats --err-stats` | same | same | see section 3 |
| outputs | `--npy`, `--ps4g`, stdout | same | |
| `--label-bed`, `--paired` | not used | not used | off |


---

## 1. Software

| Item | Version we used | Notes |
|---|---|---|
| PHG-Ropewalk (formerly ropebwt3-phg), current | Install release 1.0 (tag `phg-ropewalk-1.0`) or later; binary `phg-ropewalk`, `phg-ropewalk version` prints `PHG-Ropewalk 1.0 (based on ropebwt3 3.10-r281)`. It contains the rename (`6a2ae6f`) and `a96d921` ("Merge pull request #15 … refmap-speed-integration"). Our 28 Dec checksums (section 8) were made with `a96d921` itself, whose binary is still called `ropebwt3` and prints `3.10-r281`; the 1.0 binary gives the same read matrices and maize-mode calls (measured 30 Dec); the grape-model decodes were not re-run with it | Needed for `--no-tsv` (section 3). Sorted hit order by default changes a small share of matrix rows (section 8); `--original-hit-order` reproduces the `ca21f5f` matrices byte for byte (measured). refmap is ~3-10x faster than `ca21f5f`. |
| ropebwt3-phg, earlier runs (sections 0, 6 and the earlier checksums) | `ropebwt3 version` prints `3.10-r281`; built from commit `ca21f5f` (develop, "Merge pull request #11 … asmqc", 10 Dec 2026) | develop is now at `40f341d`; nothing in `refmap` changed between the two (only asmqc). The version string is not bumped per commit, so `3.10-r281` alone does not identify the build. Your 40 alignments were made with a binary printing the same version and are byte-identical to ours (section 6). |
| GRITS, recommended default (section R) | GitHub branch `grape-decode-modes` (maize-genetics/grits), commit `7eb3c81` or later (decoder code unchanged since `fdfb7df`, 17 Dec 2026), stacked on branch `grape-training-set` `7383408` | Our local branch name: `local/peel-wholechrom`. Adds default-off decode options: factorised pair decode (`hap_decode=dict(mode="factor")`, also for the whole-chromosome decode), peel on the whole-chromosome decode, pooled multi-sample decode. With them off it reproduces every earlier checksum in section 8 (re-run 18 Dec, measured). |
| GRITS, current (21 Dec 2026) | local branch `local/wholechrom-only` (stacked on `grape-decode-modes` `f0662cb`; GitHub name pending) | Whole-chromosome decode only (the window decode is removed); factorised pair decode by default. Reproduces the `grape61_v2wgs` checksums of section 8 byte for byte (measured 21 Dec). |
| GRITS, earlier modes (window decode; only up to `f0662cb`) | branch `local/grape-training-set` (on GitHub: `grape-training-set`), commit `01b30dd` (16 Dec 2026), forked from `develop` at `c45d807` | The decode path (`train_diploid_indel.py`) differs from `develop` only by options that are off by default (posterior, xo_gap, training row mask). Checked by result, not only by reading: maize-model decodes with this branch and with an older `develop`-based checkout (`52b5c57`) are byte-identical on 6 of 6 sample x mode tests. `ropebwt_npy_to_matrix.py` and `bed_io/bed.py` are the same as on `develop`. Inferred, not run: `develop` (`c45d807` or later) should give the same calls for both models, since the extra code is off by default; we did not decode on a plain `develop` checkout. |
| Python | 3.10.18 | |
| torch | 2.12.1+cu130 (CUDA 13.0) | |
| lightning | 2.5.2 | numpy 2.2.6, pandas 2.3.1 |
| GPU | NVIDIA H200 NVL, driver 595.112.13 | grape-model decodes (both grape models) on GPU, maize-model decodes on CPU (see section 7) |

## 2. Index and lift

| File | What | Check |
|---|---|---|
| `pan.fmd`, `pan.fmd.ssa`, `pan.fmd.len.gz` | FM-index of the 61 haplotypes (60 assembly haplotypes + PN40024-T2T); 79,267 sequences, 20 of them PN40024-T2T | md5 `pan.fmd.len.gz` = `240418092b89f65b1347647afe0f3201` |
| `pan.k50_s200.lift` | assembly -> reference liftover: `<phg-ropewalk> lift --ref-prefix=PN40024-T2T_ -k 50 -s 200 <index_dir>/pan.fmd <PN40024-T2T fasta>` (k = 50-bp anchor k-mers, s = 200-bp anchor spacing; values from the file name, the build log is not with us) | md5 = `79b2bb2f976d2c0eb5585c62746a089b` |
| `founder-order.tsv` | haplotype order of the npy columns (PN40024-T2T first) | md5 = `de0b3042223fdf2d84e5842f4c22444e` |

Our copy of the index is the one you supplied (14 Dec). Reference prefix everywhere: `PN40024-T2T_` (with the
underscore) for phg-ropewalk, `PN40024-T2T` (no underscore) as a founder name in the GRITS steps.

## 3. Step 1: align (phg-ropewalk refmap)

Single-end, one file per sample. Your simulated `reads.fa.gz` files are single-end (one record per read, no mates;
the last name field is a copy counter), so they are given as one input file with no `--paired`.

```
<phg-ropewalk> refmap -M -t 8 -l 19 --ref-prefix=PN40024-T2T_ --lift=<index_dir>/pan.k50_s200.lift --max-occ=-1 \
  --ps4g=<aln>/reads.ps4g --bin-size=256 --npy=<aln>/reads.npy --anchor-dist-npy --anchor-dist-thresh=2000 \
  --lift-local-win=20000 --lift-chain-nb=3 --lift-chain-interp --placed-min-chr-agree=1 --exact-min-asm-agree=1 \
  --exact-max-ref-hits=1 --placed-max-spread=1000000 --min-core-len=100 --err-noclip --err-max-events=1 \
  --filter-stats --err-stats --no-tsv \
  <index_dir>/pan.fmd <reads> 2> <aln>/refmap.log
```

Since 28 December 2026 this needs ropebwt3-phg `a96d921` or later (PR #15; now PHG-Ropewalk, binary
`phg-ropewalk`: install release 1.0, tag `phg-ropewalk-1.0`, or later; with a build from before the rename, run the
same command with `ropebwt3`): `--no-tsv` is new there, and refmap now lists each read's hits in sorted
(sequence, position) order by default, which changes the read matrix slightly (section 8). To reproduce matrices and calls made with earlier builds (everything in sections 0 and 6, and
the "earlier" checksums of section 8) byte for byte, add `--original-hit-order`; to get the per-read table again,
leave out `--no-tsv` and write stdout to a file (`| gzip -1 > <aln>/refmap.tsv.gz`, as before).

**Give every comparison its own output folder** (another hit order, other refmap options, another binary, index or
reads file): a new `<aln>`, or a new `OUT` with `run_grits_grape.sh`. The script keeps a finished alignment and
records how it was made in `OUT/SAMPLE/align/reads.npy.settings`: path, size and sha256 of the binary, `pan.fmd`,
`pan.fmd.ssa`, `pan.fmd.len.gz`, the lift and the reads file as stored (all the files refmap opens for this command) and
of the matrix files it wrote; the binary's version line; every refmap option except `-M` and `-t`, which do not change
the output. A later run with the same `OUT` and `SAMPLE`:

- **reuses the matrix only if all of these are the same.** The sha256 are computed on every run, so a file edited in
  place is noticed even at the same size. This takes about 4 s with the files in the file cache (measured: `pan.fmd`
  2.7 s, `.ssa` 1.0 s, lift 0.5 s) and about 15 s from disk; a new alignment does it twice (before and after refmap).
- **otherwise stops (exit 3)**, shows the differences and leaves the files alone. Use a fresh `OUT`, or remove
  `OUT/SAMPLE` to start again. Removing only `align/` is not enough: the script does not align beside results of an
  earlier alignment.
- **needs `ACCEPT_ALIGNMENT=1` once** for a matrix without such a record (made by an earlier version of the script).
  Use it only if you know the matrix was made with the current settings; they are then recorded for it.

Every input must be a regular file. Missing files, directories, pipes, process substitution, `-` and `/dev/stdin` stop
the script before refmap (exit 2), also when a matrix exists: save piped reads to a file first. If an input changes while
refmap runs, or refmap fails, the alignment is not used and the next run aligns again. Not covered: a file swapped and
put back during refmap, a wrapper script around the binary or its shared libraries, and two runs at the same time in the
same `OUT/SAMPLE`. The script never deletes anything. The steps after the
alignment always run again, and the final BED holds only the chromosomes the current run called; if a run stops half-way,
a BED of an earlier run with the same `OUT`, `SAMPLE` and `MODEL` stays as it was.

Every option, what it does, and the program default:

| Option | What it does | Program default |
|---|---|---|
| `-M` | memory-map the index instead of reading it in (speed/memory only) | off (load) |
| `-t 8` | threads; output is identical for 1, 4, 8 and 16 threads (measured, section 7) | 4 |
| `-l 19` | a read with no whole-read match is placed by its longest exact match of at least 19 bp | **31** |
| `--ref-prefix=PN40024-T2T_` | sequences starting with this are the reference | required |
| `--lift=<index_dir>/pan.k50_s200.lift` | project assembly hits to reference coordinates via the lift | required |
| `--max-occ=-1` | drop reads/anchors occurring more often than the number of taxa (auto = 61 here) | **0 = off** |
| `--ps4g=FILE` | write per-bin gamete-support counts (not used by the decode; kept for checks) | not written |
| `--bin-size=256` | 256-bp reference bins for npy/ps4g | 256 (same) |
| `--npy=FILE` | write the read matrix that GRITS reads (`reads.npy` + `.bins.tsv`, `.gametes.tsv`, `.layout.tsv`) | not written |
| `--anchor-dist-npy` | add the per-founder match/diverged/deletion block and the distance-to-anchor block (3K+2 columns). **Required**: `grape_prepare.py` stops without it | off |
| `--anchor-dist-thresh=2000` | a non-matching founder within 2,000 bp of a lift anchor counts as diverged, beyond as deletion | 2000 (same) |
| `--lift-local-win=20000` | project through the nearest collinear flanking anchors within 20 kb first | **0 = off** (500-kb median window only) |
| `--lift-chain-nb=3` | drop anchors not collinear with one of their next 3 | **0 = off** |
| `--lift-chain-interp` | interpolate across indels between kept anchors | **off** |
| `--placed-min-chr-agree=1` | PLACED read: all projecting assemblies must agree on the reference chromosome | **0 = off** |
| `--exact-min-asm-agree=1` | EXACT read: all lift-projected assembly hits must land within 100 kb of the reference hit | **0 = off** |
| `--exact-max-ref-hits=1` | EXACT read: at most one reference copy | **0 = off** |
| `--placed-max-spread=1000000` | PLACED read: projections must lie within 1 Mb | **0 = off** |
| `--min-core-len=100` | exact core of the read must be at least 100 bp | **0 = off** |
| `--err-noclip` | count edits per base, read ends not free | **off** (legacy event count) |
| `--err-max-events=1` | reject reads with more than 1 edit against the carrier | **off** |
| `--filter-stats`, `--err-stats` | extra columns in the per-read table only (none is written with `--no-tsv`); matrix unchanged; kept so the option set is the one of all earlier runs | off |
| `--no-tsv` | do not write the per-read table to stdout; nothing after the alignment reads it (read counts by status are in `refmap.log`, line `rows by status`). It implies `--filter-early` (reads failing `--min-core-len` / `--err-max-events` are rejected before they are located; faster); the `.npy` matrix and its `.tsv` files are byte-identical with and without it, and the PS4G is identical apart from its `#Command` line, which records the command (measured, section 8) | off (table written) |
| hit order | sorted (sequence, position), independent of the index's SA sampling; `--original-hit-order` gives the order of builds before `a96d921` | sorted (since `a96d921`) |

Options we do **not** use: `--label-bed` (training labels only; writes the last two npy columns), `--paired`,
`--max-locate` (left at 256), `--kmer`, `--two-flank`, `--walk`.

Bold defaults differ from our setting. Of these, the three lift options decide the accuracy; `-l` has no effect and `--max-occ` almost none on these data (sections 0 and 6).

## 4. Step 2: prepare the model input (`grape_prepare.py`, then `ropebwt_npy_to_matrix.py`)

`grape_prepare.py <aln> <run> [options]` reads `<aln>/reads.npy` (+ `.bins.tsv`, `.gametes.tsv`), chooses the founders
offered to the model, and cuts each chromosome into 512-row windows. Its options and defaults: `--keep 25`,
`--min-rows 64` (chromosomes with fewer rows are skipped; chr00 in practice), `--select global|chrom` (default
global), `--only NAMES`, `--ref PN40024-T2T`, `--window 512`. A chromosome with fewer than 512 rows becomes one
window padded with its own rows mirrored (reverse, forward, ...); longer chromosomes get overlapping 512-row windows
ending at the last row, each overlap split at its middle. Only original rows are called.

| Model / mode | grape_prepare.py arguments | `--num-parents` below |
|---|---|---|
| grape model (`grape61_v2wgs`; `grape61` until 21 Dec), all 61 | `--only <all 61 names, comma-separated, plain C-locale sorted order>` (the list is at the end of this file; order matters: it fixes the column order) | 61 |
| maize model, parents unknown | `--select chrom` (= keep the reference + the 24 haplotypes with most MATCH rows, chosen per chromosome; `--keep 25` default) | 25 |
| maize model, parents known | `--only <parent haplotypes>` in the order you list them; ours: `Vvini-F235-hap1,Vvini-F235-hap2,Vpias-DVIT2027-hap1,Vpias-DVIT2027-hap2` (+ `,Hybrd-Y52212315-hap1,Hybrd-Y52212315-hap2` for the Y52212315 family) | number listed (4 or 6) |

Then:

```
python -I <grits_repo>/src/python/crf/ropebwt_npy_to_matrix.py --npy=<run>/raw.npy --bins=<run>/raw.npy.bins.tsv \
  --gametes=<run>/raw.npy.gametes.tsv --num-parents <61|25|N> --window-size 512 --anchor-dist-npy --emit-read-counts \
  --out=<run>/windowed.npy
```

`--anchor-dist-npy` here reads the extra blocks written by refmap's `--anchor-dist-npy`; `--emit-read-counts` adds
the read-count block the model uses. Both are required for these checkpoints.

## 5. Step 3: decode (`grape_decode.py`)

```
python -I <helper_dir>/grape_decode.py <grits_repo> <checkpoint> <run> [<run2> ...] [options]
```

It calls (every mode, since 21 Dec 2026; whole chromosome only):
`infer_real_founder_pairs(model, data, K, device, batch_size=64, route=True, row_bin=<contig,bin>, knockout="homoroute", own=<rows a window reports>, hap_decode=dict(mode="factor"), **preset placedfix_hetdel_hs_peel without its peel)`.
Before 21 Dec, without options it ran the 512-row window decode with peel (modes `grape61`, `maize_*`); that decode
no longer exists in the code (commit `f0662cb` has it).

| Option | What it does | Default |
|---|---|---|
| `--decode wholechrom` | one path per chromosome over its windows laid end to end (rows a window does not own left out); the only decode, accepted for old command lines; any other value stops with an error | `wholechrom` |
| `--no-peel` / `--factorised` | accepted for old command lines; both are the default | (default) |
| `--peel` | add the preset's peel second pass on the whole-chromosome decode (tuned on maize; not recommended for grape) | off |
| `--lattice` | full pair lattice instead of the exact factorised decode (identical calls, slower; for checks) | off |
| `--xo-gap G` | distance-aware switch cost `xo_gap=G` bp: per-row switch hazard scaled by the row's bp gap / G; the preset's density levels are then taken at 1e6/G rows per Mb | off (optional: `XO_GAP_BP=77563`; not recommended) |
| `--batch B` | windows per encoder batch | 64 (`DECODE_BATCH`); another value can change a small share of calls (floating point), so keep 64 to match our checksums |

`decode_summary.txt` line 2 records the settings, the sample's called rows per Mb (called
rows / summed first-to-last span per chromosome) and whether `xo_gap` was applied.
With the maize model (K=25) a smaller founder set (parents only) is padded with empty "null" founders up to 25.
Outputs: `calls.tsv` (one call per read-matrix row), `map_calls.tsv`, `decode_summary.txt` (route line),
`decode.log`, and `bed/<sample>_<chrom>_imputed.bed`, written by `output_collapse_bed(..., fill_switch_gaps=True)`:
consecutive rows with the same unordered pair are merged and the gap between two different segments is split so
segments touch (no uncovered bp between calls).

Device: the script uses the GPU if torch sees one; `CUDA_VISIBLE_DEVICES=""` forces the CPU. Our reference runs:
grape model on GPU; maize model on CPU with `OMP_NUM_THREADS=2`.

Checkpoints:

| Model | File | sha256 | Where |
|---|---|---|---|
| maize (released) | `v6cfullfe-stage2B/last.ckpt` | `8dbe647f8032ae8ab9f84ec5b99cab2bd4c0bd8ba9fe01887a41f502020074cb` | GitHub release tag `model-v6cfullfe-stage2B` on maize-genetics/grits |
| grape, **recommended** (experimental, unreleased) | `grape-v2wgs-stage2/last.ckpt` | `ff088234fe4861162fa9cb1e2b6ec59fdd4117d0ef84e325e4a51405b757defd` | `<grape_v2wgs_checkpoint>`: our shared model folder, `grape-v2wgs-stage2/` (with a README); K=61, trained on simulated grape amplicon + whole-genome data |
| grape, earlier (experimental, unreleased) | `grape-v1-stage2/last.ckpt` | `fbf64d1719a1907c19ccc2cb97adb8d3833f8e443a8ef5cc98567feb6277e65d` | from us on request; K=61, trained on simulated grape amplicon data only; mode `grape61` (removed 21 Dec; GRITS `f0662cb` only) |

To make one BED per sample: header of chr01, then the data lines of chr01..chr19 in order (the script does this).

## 6. What we ran to check this (your 40 simulated samples)

All on cbsubl02, 16 Dec 2026; scores with the scorer of our 16-Dec accuracy report (per amplicon marker, medians over
samples; measured). Folder: `simulated_rhampSeq_results/exact_settings/` (README.txt there).

**Alignment.** 40 of 40 samples re-aligned from `reads.fa.gz` are byte-identical to yours: HP1 family 91,165 matrix
rows (EXACT 261,792, PLACED 854,898, FILTERED 100,686, MULTI 484, UNPLACED 2 reads); Y52212315 family 90,663 rows
(EXACT 492,422, PLACED 752,816, FILTERED 65,322, MULTI 493).

**Calls, your alignment vs ours** (identical, so one row each; 20 samples per family):

| Family | Model | by name % | identical seq % | changes /chr true / called | true found <=1 Mb % | false changes |
|---|---|---|---|---|---|---|
| Y52212315 | grape, all 61 | 96.4 | 99.1 | 2.05 / 2.00 | 78 | 8 |
| Y52212315 | maize, best 25 | 94.7 | 98.5 | 2.05 / 1.53 | 63 | 5 |
| Y52212315 | maize, parents only | 96.3 | 98.5 | 2.05 / 1.18 | 53 | 2.5 |
| HP1 (HP1 not in panel) | grape, all 61 | 48.3 (maternal half 96.5) | 81.2 | 2.05 / 13.4 | 86 | 205 |
| HP1 | maize, best 25 | 45.9 (maternal half 91.9) | 77.6 | 2.05 / 4.55 | 59 | 60 |

Agreement between calls from the two alignments: 100% (calls.tsv and BED byte-identical, 40 of 40 per model). These
also equal our 15-Dec calls from your alignments byte for byte (grape model on GPU, maize model on CPU).

**Defaults ladder** (Y52212315 family, samples sim00011-sim00020, n = 10, medians, measured):

| refmap options | grape all 61: by name / ident / found <=1 Mb / false | maize best 25 | maize parents |
|---|---|---|---|
| ours (standard) | 97.0 / 99.2 / 79% / 8.5 | 95.4 / 98.6 / 67% / 6.5 | 96.8 / 98.6 / 58% / 4 |
| standard but `-l` default (31) | identical to standard (byte-identical matrices) | identical | identical |
| program defaults only | 46.5 / 66.0 / 41% / 37.5 | 45.1 / 65.6 / 27% / 13 | 47.1 / 65.0 / 9% / 2.5 |
| defaults + `--max-occ=-1` | 47.0 / 65.9 / 41% / 36.5 | 45.0 / 65.6 / 28% / 13 | 47.0 / 65.0 / 9% / 2 |
| defaults + `--max-occ=-1 -l 19` | same as previous line | same | same |

Which part of the standard set matters (grape model, sim00012/14/17, n = 3, medians, measured): standard 96.2% by
name, 47 of 4,020 called rows off-target; without the three lift options 48.8%, 1,928 of 3,774 off-target; without
the read and error filters 96.6%, 57 of 4,614 off-target; program defaults 47.1%, 2,125 of 4,626 off-target.
Read matrices: only 37-38% of standard rows are identical in the defaults or no-lift-option runs, 91% in the
no-filter run (medians per sample).


## 7. Known sources of run-to-run difference

- **Threads (refmap):** none. `reads.npy`, `refmap.tsv` and ps4g body are byte-identical for `-t 1, 4, 8`
  (sample sim00002, Y52212315 family) and match your `-t 16` run (all 40 samples). Measured.
- **Binary build:** your binary and ours print the same version and give identical output; refmap code is unchanged
  from `ca21f5f` to `40f341d`. From `a96d921` (28 Dec 2026) refmap's default hit order changed (sorted); this changes
  a small share of matrix rows and calls (section 8). `--original-hit-order` with `a96d921` reproduces the `ca21f5f`
  matrices byte for byte (measured on both example samples). The version string (`3.10-r281`) did not change.
- **CPU vs GPU decode:** ties in the decoder are broken by tiny floating-point differences, so a CPU and a GPU decode
  of the same input differ at a small share of rows (2.3% on a real sample earlier; 0.02% of rows (1 of 4,614), BED md5 differs on sim00002 with the
  grape model, measured). Same device and same code reproduce byte for byte (all of section 6 did). Our reference:
  grape models on GPU (H200), maize model on CPU with 2 threads. This holds for the new default too: its
  checksums (section 8) are GPU decodes; a CPU decode is expected to differ at a small share of rows (inferred, not
  re-measured for grape-v2wgs). The factorised decoder itself does not change calls (byte-identical to the full
  pair lattice on 9.0 million rows, GPU, measured 17 Dec).
- **Window batch (`--batch`, new default only):** 32 vs 64 vs 128 vs 256 windows per batch gave different calls.tsv
  md5s on a whole-genome sample (floating point in the encoder; measured). Keep 64.
- **Founder select-down depends on the input:** with the maize model and `--select chrom`, the 24 haplotypes
  offered besides the reference are the ones with most MATCH rows in that sample, so any change in the read matrix
  can change which founders are offered and therefore the calls. `--only` (grape model, parents-only) is fixed.
- **Column order:** the `--only` list order fixes the matrix column order. For the grape model use the 61 names in
  plain sorted order (appendix); a different order is a different input to the model (not tested whether it changes
  calls).
- **Decode batching:** decoding several samples in one `grape_decode.py` call gives the same result as one at a time
  (our 40-sample batch equals the one-sample script run, measured).
- **Code version:** GRITS branches differ only by default-off options for this path (section 1). The new default
  needs branch `grape-decode-modes` or later; the window decode (earlier modes) exists only up to commit `f0662cb`.


## 8. Checksums to confirm you reproduce us

**Current (28 December 2026): ropebwt3-phg `a96d921`, step 1 as in section 3 (sorted hits, `--no-tsv`), GRITS
`develop` (whole-chromosome decode only), `run_grits_grape.sh` of this package; grape model on GPU (H200), maize
model on CPU with 2 threads; measured.** `reads.npy` and its `.bins.tsv`, `.gametes.tsv` and `.layout.tsv` are byte-identical as whole
files with and without `--no-tsv` (both samples). `reads.ps4g` is identical apart from its `#Command` line: that
line records the full command, so any other option, output path or program name changes it, and a whole-file `cmp`
or md5 of a PS4G reports a difference (no PS4G checksum is listed here for that reason). To compare two runs:

```
cmp <aln1>/reads.npy <aln2>/reads.npy
cmp <(grep -v '^#Command' <aln1>/reads.ps4g) <(grep -v '^#Command' <aln2>/reads.ps4g)
```

Both hold with release 1.0 (sim00001 and sim00002, with and without `--no-tsv`; measured 30 December 2026), and it gives
the `reads.npy` and `.bins.tsv` checksums and the maize rows below. The grape-model decodes were not re-run with it.

| Sample | Item | Value |
|---|---|---|
| test_F235xDVIT2027xHP1_F2 / sim00001 | `reads.npy` shape, md5 | (7472, 185), `f3a0d1d3e236c501b9127d714d9ac4c3` |
| | `reads.npy.bins.tsv` md5 | `a7b5c8566e0d0743a61667e7d840a4be` |
| test_F235xDVIT2027xY52212315_F2 / sim00002 | `reads.npy` shape, md5 | (4617, 185), `04ce1901f67b197b13ad6d0066365318` |
| | `reads.npy.bins.tsv` md5 | `199c0a3b5b16870597c4be5844258d23` |

| Sample | Mode | route line | `calls.tsv` md5 | BED md5 | segments |
|---|---|---|---|---|---|
| sim00001 | grape61_v2wgs | `disj=0.6339 p90=0.532 hybrid=True in_panel=False` | `25260b3697ca780b8641ac1ec64d892a` | `5831d26ae206615a786f23e8773f0af5` | 181 |
| sim00001 | maize_best25 | `disj=0.4954 p90=0.636 hybrid=True in_panel=False` | `7d5abb1eefac7a683e63b966d5133669` | `4d457c83a9167109223e3b0a9800ce96` | 115 |
| sim00002 | grape61_v2wgs | `disj=0.7582 p90=0.196 hybrid=True in_panel=True` | `350fec9513931847b7430679fbb29987` | `b90261b3201e5c8a6d93b6df27baa9f7` | 42 |
| sim00002 | maize_best25 | `disj=0.6531 p90=0.359 hybrid=True in_panel=True` | `cb0e331e07ce522aa6f46c72cc429a91` | `3265b29147557cd7cd29c90ab27fd5d7` | 35 |
| sim00002 | maize_parents (6 haplotypes) | `disj=0.4857 p90=0.147 hybrid=True in_panel=True` | `082a1ff3cafeff95dda590977b5e8d29` | `31075b2d146472d187a43601a968661a` | 33 |

What changed against the `ca21f5f` alignment (same decode code; measured). Control: the same GRITS code on the
`ca21f5f`-identical alignment (`a96d921` with `--original-hit-order`) reproduces every "current code (21 Dec)"
checksum further below byte for byte, so all differences come from the hit order.

- Read matrix: sim00001 7,458 -> 7,472 rows (7,439 rows identical in position and values, 19 dropped, 33 new);
  sim00002 4,614 -> 4,617 (4,607 identical, 7 dropped, 10 new). Reads by status (`refmap.log`): sim00001 PLACED
  143,670 -> 143,908, FILTERED 17,343 -> 17,106, UNPLACED 1 -> 0; sim00002 PLACED 26,615 -> 26,637, FILTERED 2,366 ->
  2,344; EXACT and MULTI unchanged.
- Calls (rows with the same position and pair; positions called in both runs whose call differs): sim00001 grape
  7,297 rows identical, 55 of 2,513 positions differ; maize_best25 6,891 rows, 192 positions (its per-chromosome
  founder select-down reacts to the matrix, section 7); sim00002 grape 4,601 rows, 7 of 2,234 positions;
  maize_best25 4,606, 3; maize_parents 4,601, 5.
- Accuracy (scorer of section 6; per amplicon marker, by name / identical sequence; before -> after): sim00001 grape
  49.45 / 79.64 -> 49.45 / 79.64 (founder changes called 162 -> 161), maize_best25 46.87 / 72.41 -> 46.85 / 72.07
  (false changes 71 -> 68); sim00002 grape 95.21 / 99.38 -> 95.30 / 99.43 (changes 24 -> 23, 32 true), maize_best25
  93.37 / 98.05 -> 93.35 / 98.03, maize_parents 95.27 / 97.97 -> 95.24 / 97.95. All within +-0.1 points by name.

The tables below were made with refmap before `a96d921` (`ca21f5f`); reproduce them with `--original-hit-order`
added to step 1, in an output folder of their own (section 3).

**Earlier modes (512-row window decode + peel; reproducible only with GRITS `f0662cb`, script of that commit).**
From our exact-settings run (same files the script `run_grits_grape.sh` produced on its end-to-end test). `BED` is
the one-file-per-sample BED as the script writes it (header of chr01, then chr01..chr19 data lines).

| Sample | Item | Value |
|---|---|---|
| test_F235xDVIT2027xHP1_F2 / sim00001 | `reads.npy` shape, md5 | (7458, 185), `6fa543ca3468e05e6c1978ee16e8eeb0` |
| | `reads.npy.bins.tsv` md5 | `70a0420c49405ea12cbb3c14fb6ed754` |
| | grape, all 61 (GPU): route line, BED md5, segments | `disj=0.6345 p90=0.532 hybrid=True in_panel=False`, `deadf60c829b89e70d1c9e14e5f30a06`, 280 |
| | maize best 25 (CPU): route, BED md5, segments | `disj=0.4980 p90=0.637 hybrid=True in_panel=False`, `3d7e300756c2083202058124b4a80783`, 142 |
| test_F235xDVIT2027xY52212315_F2 / sim00002 | `reads.npy` shape, md5 | (4614, 185), `49b29c2acaf490844150e1e867da0829` |
| | `reads.npy.bins.tsv` md5 | `4d3c105faa6e31630c6da311671fe3ba` |
| | grape, all 61 (GPU): route, `calls.tsv` md5, BED md5, segments | `disj=0.7583 p90=0.196 hybrid=True in_panel=True`, `45cde3b71761cd228664b355b773ff63`, `cf64e3cccb4e74c73c3d84539a28aca0`, 56 |
| | maize best 25 (CPU): route, BED md5, segments | `disj=0.6523 p90=0.359 hybrid=True in_panel=True`, `56e9d5b785c572086804e3bf7a124d6a`, 39 |
| | maize parents (6 haplotypes, CPU): route, BED md5, segments | `disj=0.4858 p90=0.147 hybrid=True in_panel=True`, `cdb4735fb58c9aab6edac3b08e6a1eeb`, 37 |

**Recommended default (`MODEL=grape61_v2wgs`, section R; GPU, H200; GRITS `grape-decode-modes`, decoder as of `fdfb7df`, 18 Dec 2026):**

| Sample | route line | `calls.tsv` md5 | BED md5 | segments | density |
|---|---|---|---|---|---|
| test_F235xDVIT2027xHP1_F2 / sim00001 | `disj=0.6345 p90=0.532 hybrid=True in_panel=False` | `b722cce29c8f8cc5166a2d15c89e5dde` | `57a8f2cfd2764a1196c9d1ca1327d0ce` | 182 | 15.2 rows/Mb |
| test_F235xDVIT2027xY52212315_F2 / sim00002 | `disj=0.7583 p90=0.196 hybrid=True in_panel=True` | `183660ab2e02b8e25f351d144a863b27` | `8d5f326f682ad6e6e46de182e0d94490` | 43 | 9.5 rows/Mb |

**Current code (21 Dec 2026, whole-chromosome decode only; GRITS `local/wholechrom-only`, `run_grits_grape.sh` of this
package; measured):** `grape61_v2wgs` reproduces the two rows just above byte for byte (calls.tsv and BED, GPU). The
maize modes now decode whole chromosomes without peel (CPU, 2 threads):

| Sample | Mode | route line | `calls.tsv` md5 | BED md5 | segments |
|---|---|---|---|---|---|
| test_F235xDVIT2027xHP1_F2 / sim00001 | maize_best25 | `disj=0.4980 p90=0.637 hybrid=True in_panel=False` | `f49f0dd8469a056ffbb2a05fd6bcfd60` | `c01c770aa42da8c0f1fdbe24d96ad487` | 115 |
| test_F235xDVIT2027xY52212315_F2 / sim00002 | maize_best25 | `disj=0.6523 p90=0.359 hybrid=True in_panel=True` | `1faa90a2e7393c0e1bbd13db64dbcb8b` | `3a78076284dbacf1d0ae2e8dbc75a47f` | 35 |
| test_F235xDVIT2027xY52212315_F2 / sim00002 | maize_parents (6 haplotypes) | `disj=0.4858 p90=0.147 hybrid=True in_panel=True` | `10c289d45ad59b32d219ef33fe5a9db2` | `cfcde8e738aa7a695157aa61a2983f1b` | 33 |

A real skim sample (C03, 3.8 million rows) gives byte-identical `calls.tsv` / BED with the current code and with
`grape-decode-modes` `f0662cb` (default mode, measured 21 Dec). Mode `grape61` stops with an error (exit 2).

(Earlier modes:) The earlier rows above were re-run on 18 Dec with `run_grits_grape.sh` from this package on GRITS
`grape-decode-modes` (= our `local/peel-wholechrom`; modes `grape61` on GPU, `maize_best25` / `maize_parents` on CPU, 2 threads): every
`reads.npy` md5, route line, BED md5 and segment count listed above was reproduced exactly (measured). The new-default
calls of both samples are byte-identical to those of our 17-Dec decode comparison (same settings), and unchanged
after `xo_gap` was taken out of the default (re-run 18 Dec). On a real skim sample `grape_decode.py --decode
wholechrom --no-peel --factorised` on the evaluation's own prepared input gives `calls.tsv` byte-identical to the
evaluation's whole-chromosome decode (full pair lattice); through the script (different founder column order)
99.80% of rows agree.

How to check: `md5sum <aln>/reads.npy` (must match whatever your thread count), then the route line in
`decode_summary.txt` and the BED md5. If `reads.npy` matches but the BED does not, compare on the same device type
first (CPU vs GPU, section 7); a few percent of differing rows is expected across devices, a large difference is not.
Parents list used for maize parents above:
`Vvini-F235-hap1,Vvini-F235-hap2,Vpias-DVIT2027-hap1,Vpias-DVIT2027-hap2,Hybrd-Y52212315-hap1,Hybrd-Y52212315-hap2`.


## Appendix: the 61 names for the grape model (`--only`)

```
Hybrd-Catawba-hap1,Hybrd-Catawba-hap2,Hybrd-MN1264-hap1,Hybrd-MN1264-hap2,Hybrd-Niagara-hap1,Hybrd-Niagara-hap2,Hybrd-Norton-hap1,Hybrd-Norton-hap2,Hybrd-Y52212315-hap1,Hybrd-Y52212315-hap2,Mrotu-Supreme-hap1,Mrotu-Supreme-hap2,Mrotu-Trayshed-hap1,Mrotu-Trayshed-hap2,PN40024-T2T,Vacer-9018-hap1,Vacer-9018-hap2,Vaest-T52-hap1,Vaest-T52-hap2,Vamur-PI588637-hap1,Vamur-PI588637-hap2,Variz-B4014-hap1,Variz-B4014-hap2,Vcine-B9-hap1,Vcine-B9-hap2,Vlabr-Concord-hap1,Vlabr-Concord-hap2,Vlabr-REM47-hap1,Vlabr-REM47-hap2,Vmont-TX6703-hap1,Vmont-TX6703-hap2,Vmust-C11496-hap1,Vmust-C11496-hap2,Vpias-DVIT2027-hap1,Vpias-DVIT2027-hap2,Vripa-Gloire-hap1,Vripa-Gloire-hap2,Vrupe-B38-hap1,Vrupe-B38-hap2,Vvini-CabernetSauvignon-hap1,Vvini-CabernetSauvignon-hap2,Vvini-Chardonnay-hap1,Vvini-Chardonnay-hap2,Vvini-F235-hap1,Vvini-F235-hap2,Vvini-Merlot-hap1,Vvini-Merlot-hap2,Vvini-Riesling-hap1,Vvini-Riesling-hap2,Vvini-Semillon-hap1,Vvini-Semillon-hap2,Vvini-ThompsonSeedless-hap1,Vvini-ThompsonSeedless-hap2,Vvulp-Vvulpina-hap1,Vvulp-Vvulpina-hap2,VxM-JB15-hap1,VxM-JB15-hap2,Vxdoa-PI588149-hap1,Vxdoa-PI588149-hap2,Vyunn-251-hap1,Vyunn-251-hap2
```
