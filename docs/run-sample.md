# Running GRITS on your own sample (manual guide)

This guide runs the **promoted** GRITS pipeline by hand, from FASTQ reads to founder-haplotype calls. It is the
same pipeline, with the same flags, that produced the published evaluation numbers. Claude Code users can ask
Claude to do this instead: the `grits-run-sample` skill in `.claude/skills/` drives the same three scripts.

GRITS describes a maize genome as a mosaic of 25 founder assemblies (B73 plus 24 NAM founders). Along each
chromosome it calls which *pair* of founders the sample's two haplotypes look most like.

```
reads.fq.gz ──align_sample.sh──▶ windowed model input ──decode_sample.py──▶ BED of founder pairs ──bed_to_vcf.sh──▶ VCF (optional)
             phg-ropewalk refmap, CPU                   GPU, ~10 s (0.1x) to ~1 min (1x)           ~45 min
             ~3 min at 0.1x, ~20 min at 1x (8 threads)
```

All three scripts live in `.claude/skills/grits-run-sample/scripts/`. Below, `S` is that directory:

```bash
S=/path/to/grits/.claude/skills/grits-run-sample/scripts
```

## 1. What you need

| Resource | Variable | Notes |
|---|---|---|
| GRITS code | — | `git clone https://github.com/maize-genetics/grits`, on a branch containing this guide (the decode needs preset `placedfix_hetdel_hs_peel`). |
| phg-ropewalk | `GRITS_PHG_ROPEWALK` | Build [maize-genetics/PHG-Ropewalk](https://github.com/maize-genetics/PHG-Ropewalk) (formerly ropebwt3-phg) release 1.0 (tag `phg-ropewalk-1.0`) or later: `git checkout phg-ropewalk-1.0 && make` in a clone. The binary is `phg-ropewalk` (called `ropebwt3` before the rename). The [release page](https://github.com/maize-genetics/PHG-Ropewalk/releases/tag/phg-ropewalk-1.0) also has a prebuilt Linux x86_64 binary. Release 1.0 includes `a96d921` (sorted hits, `--no-tsv`); so does `develop` at or after the rename, commit `6a2ae6f`. The old variable name `GRITS_ROPEBWT3` is still read (deprecated; section 3). Older builds lack `--err-noclip`. Since ropebwt3-phg PR #15 (`a96d921`, 28 Dec 2026) refmap lists hits in sorted (sequence, position) order: matrices and calls can differ slightly from earlier builds; add `--original-hit-order` to the refmap command to reproduce older outputs exactly. |
| FM-index of the founder assemblies | `GRITS_INDEX` | `.fmd`, with `.fmd.ssa` and `.fmd.len.gz` beside it (~8 GB for maize). For maize, copy the lab's v2 25-founder index; for anything else, build one (section 2). |
| Reference assembly name | `GRITS_REF_PREFIX` | the assembly the lift and BED coordinates are relative to. Default `B73`. |
| Lift | `GRITS_LIFT` | ask the lab for its copy, or build it from the index (section 2), ~4 min, 10 GB RAM. It must be `-k 50 -s 200`. |
| Model checkpoint | `GRITS_CKPT` | `v6cfullfe-stage2B.last.ckpt` (23 MB). Download it as shown under "Download the model checkpoint" below; it can't be rebuilt from the assemblies. |
| Python | `GRITS_PY`, `GRITS_LD` | torch, pytorch_lightning, numpy, pandas. Use the repo's default pixi env: `pixi install` (on Linux its torch build already supports CUDA GPUs). The `gpu` env is not needed and currently fails to build `mamba-ssm`. |
| GPU | — | ~30 GB free for a 1x sample; less at 0.1x. CPU works but is slow. |
| CPU / RAM | — | Alignment uses 10-14 GB RAM. |

The checkpoint was trained on the 25-founder maize panel. In index order: B73, B97, CML103, CML228, CML247,
CML277, CML322, CML333, CML52, CML69, HP301, Il14H, Ki11, Ki3, Ky21, M162W, M37W, Mo18W, Ms71, NC350, NC358,
Oh43, Oh7B, P39, Tzi8. For other panels see [Other species and panels](#other-species-and-panels).

### Download the model checkpoint

The checkpoint is a release asset on the GRITS repository ([release page](https://github.com/maize-genetics/grits/releases/tag/model-v6cfullfe-stage2B)), not a file in the
repository, so `git clone` does not fetch it. Download it once, into any directory outside your `grits` clone
(so it does not show up as an untracked file):

```bash
M=/path/to/models        # any directory outside the grits clone
mkdir -p $M
curl -fL -o $M/v6cfullfe-stage2B.last.ckpt https://github.com/maize-genetics/grits/releases/download/model-v6cfullfe-stage2B/v6cfullfe-stage2B.last.ckpt
echo "8dbe647f8032ae8ab9f84ec5b99cab2bd4c0bd8ba9fe01887a41f502020074cb  $M/v6cfullfe-stage2B.last.ckpt" | sha256sum -c      # must end with: OK
export GRITS_CKPT=$M/v6cfullfe-stage2B.last.ckpt
```

- No `curl`? `wget -O $M/v6cfullfe-stage2B.last.ckpt <same URL>` does the same. With the GitHub CLI,
  `gh release download model-v6cfullfe-stage2B --repo maize-genetics/grits --dir $M` also fetches the
  checksum file; check it with `(cd $M && sha256sum -c v6cfullfe-stage2B.last.ckpt.sha256)`.
- The file name does not matter to the scripts; `GRITS_CKPT` just has to point at the file.
- The file is 23 MB (22,816,943 bytes). `curl -f` stops with an error instead of saving an error page; if
  you have a much smaller file, check the URL and that `curl` has `-L` (the download redirects).
- If `sha256sum -c` does not print `OK`, delete the file and download again; do not run with it.
- Put the `export GRITS_CKPT=...` line in your copy of `grits.env` (section 3) so later sessions find it.

## 2. Build an index and lift (skip for maize if you have the lab's index)

You need one FASTA per founder assembly. Building is incremental, one assembly at a time; each maize-sized
genome takes about 12-15 min and 45-55 GB RAM, so a 25-assembly panel takes about 6 h.

```bash
R=/path/to/PHG-Ropewalk/phg-ropewalk
REF=B73                                  # reference assembly name; also export GRITS_REF_PREFIX=$REF
ASM="B73 B97 CML103 ..."                 # all assembly names, reference first; this order is the founder order

# 1. Prefix every contig with its assembly name: >chr1 becomes >B73_chr1. Names must not contain "_".
mkdir -p ren
for a in $ASM; do sed "s/^>\([^ \t]*\).*/>${a}_\1/" /path/to/fastas/$a.fa > ren/$a.fa; done

# 2. Add the assemblies one at a time
set -- $ASM
$R build -t 30 -bo pan.fmr ren/$1.fa; shift
for a in "$@"; do $R build -t 30 -i pan.fmr -bo tmp.fmr ren/$a.fa && mv tmp.fmr pan.fmr; done

# 3. Final index, suffix array, contig lengths, lift
$R build -i pan.fmr -do pan.fmd
$R ssa -t 30 -s 8 -o pan.fmd.ssa pan.fmd
for a in $ASM; do
  awk '/^>/{if(n!="")print n"\t"l; n=substr($1,2); l=0; next}{l+=length($0)}END{print n"\t"l}' ren/$a.fa
done | gzip > pan.fmd.len.gz
$R lift --ref-prefix=$REF -k 50 -s 200 -t 16 -o pan.k50_s200.lift pan.fmd ren/$REF.fa
```

Then set `GRITS_INDEX=pan.fmd`, `GRITS_LIFT=pan.k50_s200.lift` and `GRITS_REF_PREFIX=$REF`. To rebuild the maize
index itself, the panel and order must match the lab's exactly, or the checkpoint will not fit it.

## 3. Point the scripts at your resources

Every path is read from `$S/grits.env`, which has no built-in values. Either export the variables, or copy that
file, fill it in and point `GRITS_ENV` at the copy:

```bash
export GRITS_PHG_ROPEWALK=/path/to/PHG-Ropewalk/phg-ropewalk   # old name GRITS_ROPEBWT3 still read
export GRITS_INDEX=/path/to/maizeFastaIndex_SampleContig_v2.fmd
export GRITS_LIFT=/path/to/k50_s200.lift
export GRITS_REF_PREFIX=B73                          # the reference assembly's name in the index
export GRITS_CKPT=/path/to/models/v6cfullfe-stage2B.last.ckpt
export GRITS_PYTHON_ENV=/path/to/grits/.pixi/envs/default  # or set GRITS_PY to a python binary

$S/check_setup.sh        # add --vcf to also check the VCF-step resources
```

`check_setup.sh` prints one line per resource and must end with `All required resources found.` It also
checks that the reference assembly is in the index and compares the number of assemblies with the checkpoint's
founder count.

A copy of `grits.env` from before the rename, which only sets `GRITS_ROPEBWT3`, keeps working: after reading the
file, the scripts take the first of `GRITS_PHG_ROPEWALK`, `GRITS_ROPEBWT3` (deprecated) and `PHG_ROPEWALK` that is
set. `check_setup.sh` prints a note when the old name is the one in use.

## 4. Align

```bash
$S/align_sample.sh OUTDIR THREADS reads.fq.gz [more.fq.gz ...]
```

- For paired-end data, pass R1 and R2 together. They are deliberately read as one single-end stream; that is
  how the model was evaluated.
- Typically 50-70% of reads are placed (`EXACT` + `PLACED` in `OUTDIR/align_summary.txt`). The rest are
  filtered as likely misplaced, multi-mapping or unplaceable.
- Output: `OUTDIR/windowed_k25native_wcount.npy` (the model input) and `OUTDIR/align.done`. A finished
  directory is skipped on re-run.

## 5. Decode

```bash
source $S/grits.env
LD_LIBRARY_PATH=$GRITS_LD $GRITS_PY $S/decode_sample.py --dir OUTDIR --sample NAME
```

- `NAME` must not contain `_chr`.
- If the GPU is short of memory, add `--batch-size 64`. `--device cpu` works but is slow.
- Output:
  - `OUTDIR/bed/NAME_<chrom>_imputed.bed`, one per chromosome, columns `chrom start end parent1 parent2`;
  - `OUTDIR/decode_summary.txt`: the routing line, calls and heterozygous fraction per chromosome, and a
    provenance line (checkpoint, preset, commit);
  - `OUTDIR/decode.log`.

The decode is **whole-chromosome only**: the model scores 512-row windows, then each chromosome is decoded as
one path (exact factorised pair decode), so a founder change at a window edge costs the same as anywhere else.
There is no per-window option; it was removed on purpose on 2026-12-21 (project decision, see `CLAUDE.md`,
"Decoding invariant: whole chromosome only"). Do not reintroduce one without the project owner's decision.

**Check the routing line** (first line of `decode_summary.txt`), e.g.
`route: disj=0.47 p90=0.35 hybrid=True in_panel=True`. The sample is treated as a hybrid when `disj > 0.25`;
non-hybrids (inbreds, RILs) are decoded as homozygous only. If `hybrid` contradicts what you know about the
sample, treat the result with suspicion. This is the most damaging single failure.

## 6. VCF (optional)

```bash
$S/bed_to_vcf.sh OUTDIR NAME     # -> OUTDIR/NAME_imputed.vcf.gz, ~45 min for maize
```

This needs the panel VCF (`GRITS_PANEL_VCF`), the `sample bed-to-vcf` CLI (`GRITS_BED2VCF`), and Java 21 plus
bcftools, bgzip and tabix on `PATH`. If they are installed elsewhere, set `GRITS_JAVA_HOME_BIN` and
`GRITS_HTSLIB_BIN` to their directories. The panel VCF needs one sample column per assembly, named as in the
index. `GRITS_VCF_CHROMS` (comma-separated) limits the output to those chromosomes; it defaults to chr1-chr10 when
the reference is B73, and to every called contig otherwise.

## 7. Several samples

Use one output directory per sample. Alignment is CPU-bound: run a few at once, keeping total threads within
the machine's free cores. Don't start several decodes on one GPU at the same moment; each peaks at 20-30 GB.

## 8. What accuracy to expect

Measured on simulated reads from held-out assemblies. Each cell is SNP+RefCall genotype error % / gene-window
error % per event.

| Sample type | 0.1x | 1x |
|---|---|---|
| In-panel inbred | 0.00 / 0.001 | 0.00 / 0.001 |
| In-panel hybrid (F1 of two founders) | 0.06 / 0.003 | 0.27 / 0.004 |
| In-panel RIL | 0.01 / 0.001 | 0.02 / 0.002 |
| Mixed hybrid (one parent in panel) | 5.4 / 0.23 | 4.3 / 0.20 |
| Mixed RIL | 2.1 / 0.21 | 1.8 / 0.16 |
| Out-of-panel inbred | 4.6 / 0.41 | 3.8 / 0.32 |
| Out-of-panel hybrid | 9.6 / 0.44 | 7.7 / 0.39 |
| Out-of-panel RIL | 4.6 / 0.42 | 3.8 / 0.34 |

For material whose parents are not among the 25 founders, a call means "this founder is the closest of the
25", not "this region is that founder". Founder switches inside an F1 hybrid are the closest-founder effect,
not crossovers. More detail, including sanity checks and a table of common failures, is in
`.claude/skills/grits-run-sample/references/interpreting.md`.

## Other species and panels

**Experimental: no accuracy numbers yet.** The scripts run with any panel. The checkpoint, though, was trained
only on maize, with a fixed founder count of 25:
- **Up to 25 assemblies:** the decode pads the panel up to 25 with "null" founders that have no read support
  (the same values the model uses for its own "no founder fits" state). Rows called as a padding founder are
  left uncalled, and `decode_summary.txt` reports how many there were.
- **More than 25:** the decode refuses. Build the index from at most 25 assemblies.
- The routing thresholds (hybrid vs not) and depth settings were calibrated on maize at 0.1x and 1x. Read the
  routing line critically.

Validate before trusting results. Run reads from one of your own assemblies (simulated with e.g. `wgsim`, or real
reads of that line) through the pipeline: they should come out as that assembly, homozygous, almost everywhere.
Then try a simulated F1 of two assemblies.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `check_setup.sh`: phg-ropewalk too old | build PHG-Ropewalk release 1.0 (tag `phg-ropewalk-1.0`) or later |
| `the index has N assemblies but the checkpoint was trained for 25` | rebuild the index from at most 25 assemblies |
| `no contigs named <REF>_* in the index` (check_setup) | set `GRITS_REF_PREFIX` to the reference assembly's name |
| `input width ... does not match` | re-run `align_sample.sh` into a fresh directory |
| `unknown preset` | GRITS checkout too old |
| CUDA out of memory | `--batch-size 64`, or wait for a free GPU |
| `GLIBCXX ... not found` | run with `LD_LIBRARY_PATH=$GRITS_LD` |
| `window count does not match` | re-run `align_sample.sh` into a fresh directory |
| Permission denied on the index, lift or checkpoint | ask the lab to make them readable, or copy them |
| `check_setup.sh` prints `not set: ... GRITS_CKPT` or `checkpoint missing: <path>` | download it (section 1, "Download the model checkpoint") and set `GRITS_CKPT` to the file |
