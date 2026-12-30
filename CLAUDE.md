# GRITS — Claude Code Conventions

## Repository overview
GRITS (**G**enetic **R**ecombination **I**mputation **T**ool **S**et) imputes
founder haplotype paths in diploid plant genomes. The ML stack lives entirely
under `src/python/`.

## Running GRITS on a user's sample
If someone wants to impute, genotype or find the founders of their own maize sample, use the
**`grits-run-sample` skill** (`.claude/skills/grits-run-sample/SKILL.md`). Do not assemble the pipeline from
the training code or the experiment scripts.
- It runs the promoted pipeline: PHG-Ropewalk (formerly ropebwt3-phg) release 1.0 (tag `phg-ropewalk-1.0`) or later,
  `phg-ropewalk refmap` with the promoted flags, then
  `infer_real_founder_pairs(preset="placedfix_hetdel_hs_peel")` with checkpoint `v6cfullfe-stage2B`.
- Other species or panels (up to the checkpoint's 25 founders) run experimentally: the user builds an index
  and lift, sets `GRITS_REF_PREFIX`, and the decode pads the panel. Never present non-maize results as
  validated.
- Start with `scripts/check_setup.sh`. Resource paths come from `scripts/grits.env` via `GRITS_*`
  environment variables; never hard-code them.
- The human-readable version of the same steps is `docs/run-sample.md`; keep the two in sync.
- The `--workdir` convention below applies to training scripts, not to this skill: its outputs go in the
  user's chosen OUTDIR.

## Decoding invariant: whole chromosome only
**Rule (project decision, 2026-12-21).** Every GRITS decode of real or evaluation data is ONE founder-pair path
per chromosome (contig). There is no per-window decode mode, no per-window default and no per-window fallback.
`infer_real_founder_pairs` (src/python/crf/train_diploid_indel.py) is the only inference entry point and it decodes
whole chromosomes only; asking for anything else raises `PerWindowDecodeRemovedError`, and a call without `row_bin`
raises instead of falling back. **Reintroducing a per-window decode option, default or fallback (also "just for
speed", "just for a quick test" or "just for this species") requires an explicit decision of the project owner.**

**Why (history).**
- Whole-chromosome decoding was standard for the original model (`GRITSCRFDiploid`, `infer_wholegenome.py`).
- When the current model family (`GRITSCRFDiploidIndel` with supervised heads, v6 / v6cfullfe) arrived, the
  canonical `infer_real_founder_pairs` decoded each 512-row window separately by default: every window edge became a
  free restart of the founder path and of the per-window priors.
- 2026-10-13 the user objected ("this part should have been passed on"); it came back only as an option
  (`decode="wholechrom"`) and the per-window default stayed.
- It was missed again for grape until 2026-12-17, where it was better everywhere: simulated grape whole-genome
  accuracy by name 84.9% -> 90.3%, real deep-vine split-half agreement +2 to +8 points, about half the founder
  changes (42.5 -> 24.0 per chromosome per parent).
- 2026-12-21 the owner and colleagues decided: "We should only be doing the full chromosome decode". The per-window
  decode was removed (branch `wholechrom-only`; validation tables in that branch's pull request description).
  Earlier per-window results are reproducible only from commit `f0662cb` or older. 2026-12-22 the owner accepted
  the new maize baseline (whole chromosome + peel; eval-suite default `wo_wholechrom_peel`).

**What is and is not affected.**
- The ENCODER still runs on 512-row windows (and its per-window heads: crossover estimate, affinity prior, OOD
  score). Only the DECODE spans the chromosome: per-row emissions and switch costs, each row keeps its own window's
  affinity prior, and a founder change at a window edge pays the normal switch cost.
- `row_bin` ([N,T] = bp position + contig index << 40) is required for every call; it defines the chromosomes and
  the sample's row density (depth-dependent levels). Overlapping end windows pass `own=` (rows a window reports).
- Pair decoder: the exact factorised pair Viterbi is the default (O(K^2) per row; the same calls as the full pair
  lattice, verified on maize K=25 (39 of 40 samples byte-identical, one floating-point near-tie moving one switch by
  one row), K=88 and grape K=61 (0 differing rows)); `hap_decode="lattice"` runs the full lattice for checks.
  Chromosomes are batched to the GPU memory automatically (`_wholechrom_batches`, CPU backpointers if one is too big).
- Peel (second pass on hybrids): maize keeps the preset's peel on the whole-chromosome lattice (`preset=
  "placedfix_hetdel_hs_peel"`; better than no peel on every maize hybrid class, see the `wholechrom-only` pull request); grape uses
  no peel (peel tuned on maize doubles false founder changes on grape). The depth level is always taken from the
  sample's own row density, never from a user parameter.
- Speed: the decode walks each chromosome's rows in sequence. On a GPU the row recursions run as fused Triton
  kernels (`src/python/crf/wholechrom_fast.py`: factorised pair, homozygous and peel-slice Viterbi, GPU backtrace;
  byte-identical calls to the torch row steps, which remain the CPU / no-Triton path and the test reference).
  Measured on an idle H200: maize 1x hybrid with peel ~12 s (was ~500 s), 1x inbred ~7 s, 0.1x ~1 s; 88 founders
  1x hybrid ~66 s (was ~600 s). Any further speed-up must keep the calls identical
  (`tests/python/crf/test_wholechrom_fast.py`) and never go back to windows.
- Removed with the per-window decode: `decode="viterbi"` / `"marginal"`, the per-window pair-free modes
  (`hap_decode` `alt` / `shortlist`, presets `..._haptrack` / `..._hapshort16`), `posterior=` (per-window
  forward-backward), `het_scale=`. The window-level primitives (`model.crf_decode`, `_peel_decode_window`,
  `crf_viterbi_prior`, `hap_decode_batch` on window batches) remain ONLY for tests of the lattice and for
  training-time validation.
- Training is unchanged: `validation_step`'s `val_pair_acc` decodes simulated training windows (each window is an
  independent simulated individual); that is training bookkeeping, never inference. The same holds for the old
  simulated-window evaluators `eval_diploid_byclass.py` / `eval_diploid_byF.py` / `eval_diploid_hmm.py`.

**Carry-over checklist** - re-check ALL of these whenever the model, species, panel size, data type (amplicon,
skim/WGS, GBS, long reads) or a new pipeline / eval / experiment script changes:
1. The calls come from `infer_real_founder_pairs` (never a hand-rolled decode loop or a window primitive).
2. Every call passes `row_bin` (and `own=` for overlapping windows); the contigs in it are the real chromosomes.
3. Peel setting per species (maize: preset with peel; grape: no peel); nothing user-supplied for the depth levels.
4. Factorised decode still identical to `hap_decode="lattice"` on a few samples of the new model / panel (it is exact
   only for switch costs that pass `check_factor_assumptions`, e.g. costs >= 0, affinity prior <= 0 and hap_switch
   2*two >= one, true for the trained heads; otherwise it raises `FactorisedDecodeAssumptionError`, e.g. for an xo_gap
   that makes costs negative over long gaps: use `hap_decode="lattice"`, never a per-window decode).
5. `pytest tests/python/crf/test_wholechrom_only.py` passes; add a new entry point to its `ENTRY_POINTS` list.
6. Never compare new numbers with per-window results without saying so.

## Active branch for encoder work
All new encoder development goes on **`crf-relatedness`**, branched from
`crf-tests`. Do not commit encoder changes directly to `main`.

## Environment
```bash
# CPU (default)
pixi install
pixi run -- python <script>

# GPU (Linux only, requires CUDA 12+)
pixi install --environment gpu
pixi run --environment gpu -- python <script>
```
`PYTHONPATH` is set automatically by pixi to `${PIXI_PROJECT_ROOT}/src`,
so imports use `from python.<module>...`, never `from src.python...`.

## Workdir convention
**All data inputs, model checkpoints, logs, and result files must be written
to an explicit `--workdir` directory — never to hardcoded paths.**

- Training scripts must accept `--workdir <path>` (argparse).
- Default workdir is `/workdir/esb33/`.
- Sub-structure inside workdir:
  ```
  workdir/
    data/training/    # .npy matrices (train / val / test splits)
    data/held-out/    # reserved test set, never touched during training
    checkpoints/      # model .pth / Lightning checkpoints
    logs/             # TensorBoard / wandb logs
    results/          # per-experiment metric tables appended to RESULTS.md
  ```
- Never commit workdir contents; it is gitignored.

## Running tests
```bash
pytest --cov=src --cov-report=term-missing --cov-report=html
```
Tests live in `tests/python/` mirroring the `src/python/` structure.
Use `unittest.TestCase` for model tests, `pytest` as the runner.

## Key modules
| Module | Purpose |
|--------|---------|
| `src/python/crf/train_crf.py` | CRF training entry point (active) |
| `src/python/modernBERT/` | Transformer encoder (reference) |
| `src/python/bimamba/` | BiMamba SSM encoder (reference) |
| `src/python/ps4g_io/` | PS4G file parsing + PyTorch datasets |
| `src/python/hmm/` | Viterbi / HMM baseline |
| `src/python/vcf_eval/accuracy.py` | SNP accuracy metrics |

## CRF encoder architecture (crf-relatedness goal)
The `FounderPathEncoder` in `src/python/crf/train_crf.py` has an `ext_dim`
hook for external embeddings. The `crf-relatedness` branch will add:
1. A **pairwise relatedness matrix** (founders × founders) as a conditioning signal.
2. A **per-site recombination rate track** as an additional `dbp`-style covariate.

See `docs/PLAN.md` for the full experiment series.

## Coding conventions
- No comments unless the *why* is non-obvious.
- No per-founder-index parameters (breaks variable-panel transfer).
- Do not materialize `[B, T, P, P]` diploid transition tensors.
- Loss target is the **founder path**, never SNP dosages directly.
- Config-driven experiments: one YAML per experiment under `configs/`.
- Append to `RESULTS.md` after each experiment; never overwrite prior rows.
