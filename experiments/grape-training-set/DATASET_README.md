# Grape (Vitis) rhAmpSeq simulated GRITS training set

**This is a simulated training set for the GRITS diploid CRF, built for grape amplicon (rhAmpSeq) data.** It has 5,500
simulated individuals, each aligned with `ropebwt3 refmap` against the 61-haplotype Vitis index, plus the
per-individual truth. It is the **amplicon half** of a future grape set (`data_type = rhampseq`); whole-genome
sequencing samples will be added beside it later. No model has been trained on it.

Built 2026-12-14. Code: grits repo, branch `local/grape-training-set`, `experiments/grape-training-set/`
(worktree `/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape-wt`). It scales up and corrects the
colleague's 24-sample pilot in `../training_pilot/`, and takes its calibration inputs from that pilot.

## Contents

| path | what |
|---|---|
| `arrays/grape_rhampseq_inpanel_{train,validation,test}.*` | training arrays, every parental accession in the panel |
| `arrays/grape_rhampseq_heldout30_{train,validation,test}.*` | same individuals; in 30% of each split one carried accession is hidden (out-of-panel variant) |
| `individuals/gNNNNN/` | per individual: `matrix.npz` (labelled refmap matrix + row provenance), `matrix_heldout.npz` (hidden-accession version, 1,650 individuals), `truth.bed`, `marker_truth.tsv.gz`, `sim.json`, `stats.json`, `refmap.log` |
| `manifest.tsv` | one line per individual: spec (cross, parents, seed, depth profile, total reads, cM/Mb, split), `data_type`, simulation summary, matrix statistics, windows per variant, hidden accession |
| `specs.tsv`, `params.json` | exact generation inputs (specs per individual; global calibrated parameters) |
| `heldout_plan.tsv` | hidden accession per individual and the statistics of the hiding step |
| `template_identity.npy` | [2144 markers, 61, 61] float16 sequence identity between founder amplicon templates (-1 = missing template) |
| `calibration/` | stage A/B runs (`runs/*.stats.tsv`, `runs/modelcheck_H/scores.tsv`), real-sample statistics (`real_stats/`) |
| `model_check/` | current-model check on the test split (`test_inpanel/scores.tsv`, `test_heldout30/scores.tsv`) |
| `verify_report.json` | result of `verify_arrays.py` |
| `logs/` | generation and finalize logs |

## Counts

| split | individuals | windows inpanel | windows heldout30 | matrix rows | placed reads | hidden-accession individuals |
|---|---|---|---|---|---|---|
| train | 5,000 | 105,691 | 105,096 | 32.1 M | 839 M | 1,500 |
| validation | 250 | 5,247 | 5,222 | 1.59 M | 41.3 M | 75 |
| test | 250 | 5,259 | 5,237 | 1.60 M | 39.0 M | 75 |

Windows per individual are not constant. In-panel: 19 for 53% of individuals (one window per chromosome);
up to 36 at high depth; mean 21.1. About 33% of window rows are mirror copies (`.orig.npy` = False).
Matrix rows per individual: median 6,130 (5th-95th percentile 3,763-9,697).

## How the data are made

1. **Cross** (`make_specs.py`), fractions of all individuals:
   * f1 60%: A x B, two different accessions.
   * bc 15%: (A x B) x A or x B.
   * threeway 15%: (A x B) x C.
   * self 10%: A x A.

   Every parent slot is drawn from a reshuffled deck of the 30 accessions, so each accession fills 379-399
   slots. In 3% of slots the reference PN40024-T2T is used instead, as a homozygous parent (370 slots).
   The split (train/validation/test) is assigned at random after generation, so validation and test are random
   samples of the same mix. Each individual has its own seed: 202600000 + index.
2. **Meiosis** (`simulate_grape.py`):
   * One gamete per parent per chromosome.
   * Crossovers: Poisson with mean length_Mb x cM/Mb / 100, positions uniform, no interference.
   * **cM/Mb is drawn per individual, uniform 2-5** (in `specs.tsv` / `manifest.tsv`). The model should not
     learn a single recombination rate.
   * Mean 44.7 crossovers per individual.
3. **Depth**:
   * A real per-marker depth profile is drawn from the 389 of 512 profiles in
     `training_pilot/calibration/depth_profiles.npz` with >= 20,000 reads and >= 1,500 covered markers.
   * Total reads = that profile's own total for 70% of individuals.
   * For the other 30% the total is rescaled to log-uniform 200k-600k, so the range covers the real F2-35 x
     DVIT2027 progeny.
   * Overall: median 125k input reads, 5th-95th percentile 31k-517k, range 20k-774k.
4. **Reads** from the two true haplotypes' amplicon templates (`training_pilot/calibration/amplicons.fa`).
   Calibrated noise (stage B, `params.json`):
   * Amplification efficiency per (marker, founder): lognormal, sd 0.3, global and fixed. 5% founder-specific
     dropout. Per-sample beta noise on allele balance (kappa 60).
   * Sequencing substitutions: 0.0013 per base, with gamma per-read heterogeneity (shape 1.5).
   * PCR jackpot errors: Poisson(0.6) early-cycle substitutions per template per marker, each copied into
     2^-U of that template's reads (U ~ uniform 1-8).
   * PCR chimeras between the individual's two templates: 3% of reads.
   * Contamination / index hops (another founder's template at the same marker): 0.15% of reads.
   * Private SNP (the sample differs from the assembly): 3.5% per haplotype per marker.
   * Allele replacement (the haplotype's amplicon is another founder's template at this marker): 1.2% per
     haplotype per marker.
   * Reads named `m<marker>:g<template founder>:<kind>:<i>`. Kind letters: a/b true hap, h hop, c chimera,
     p private, r replaced, s sequencing error.
5. **Alignment** (`refmap_one.sh`):
   * ropebwt3 3.10-r281 `refmap` with the pilot's exact options, `--label-bed=truth.bed`, plus
     `--ps4g-per-read` (verified to leave the npy byte-identical).
   * Index: `../Vitis_subset_index`.
6. **Packaging** (`package_one.py`):
   * Each read is assigned to its matrix row ((contig, pos // 256, gameteSet)), giving per-row read
     provenance.
   * The matrix is saved compactly, with an exact round-trip check, before the reads and refmap outputs are
     deleted.

## Calibration (stage B)

Tuned on T20_18 and T20_27 only, with the simulated input reads set to each real sample's input read count.
Held out:
* T69_15.
* 29 more real libraries of the same cross in `../pilot1/realF1s/`. These are the 31 given minus A05 and A06,
  which are byte-identical copies of the calibration samples T20_18 and T20_27.

| statistic | T20_18 real / sim (n=7) | T20_27 real / sim (n=7) | T69_15 real / sim (n=6) | 29 held-out real libraries min / median / max |
|---|---|---|---|---|
| input reads | 534k / 534k | 612k / 612k | 227k / 227k | 150k / 404k / 584k |
| matrix rows | 11,053 / 10,167 | 10,347 / 10,837 | 9,507 / 8,094 | 7,675 / 9,792 / 10,735 |
| placed reads | 482k / 478k | 555k / 550k | 199k / 203k | 135k / 364k / 528k |
| occupied 256-bp bins | 2,778 / 2,640 | 2,745 / 2,734 | 2,739 / 2,518 | 2,446 / 2,675 / 2,775 |
| rows per occupied bin | 3.98 / 3.85 | 3.77 / 3.97 | 3.47 / 3.21 | 3.14 / 3.67 / 3.90 |
| MATCH share (ternary) | 0.266 / 0.283 | 0.275 / 0.283 | 0.276 / 0.280 | 0.256 / 0.270 / 0.276 |
| DELETION share | 0.0248 / 0.0233 | 0.0239 / 0.0235 | 0.0251 / 0.0244 | 0.0232 / 0.0241 / 0.0250 |
| median founders matching a row | 13 / 15.1 | 14 / 15.0 | 15 / 15.0 | 12 / 14 / 15 |
| rows matching <= 2 founders | 0.190 / 0.172 | 0.178 / 0.172 | 0.179 / 0.171 | 0.176 / 0.180 / 0.188 |
| rows where no parental haplotype matches | 0.134 / 0.115 | 0.128 / 0.116 | 0.091 / 0.072 | 0.104 / 0.128 / 0.182 |
| off-target bins (> 1 kb from a marker) | 129 / 109 | 115 / 130 | 99 / 89 | 77 / 105 / 137 |
| reads with 0 / 1 / > 1 edit events | .73/.22/.05 vs .73/.22/.05 | .75/.20/.04 vs .73/.22/.05 | .70/.22/.08 vs .73/.22/.05 | .73-.75 / .20-.22 / .043-.052 |
| reads FILTERED | 0.097 / 0.098 | 0.093 / 0.098 | 0.121 / 0.098 | 0.089 / 0.099 / 0.102 |

At matched depth every statistic is within 25% of the real samples, including the held-out ones. The
pilot's parameters were 2.3 rows/bin, 5.5k rows and a true founder matching 97% of rows.

### What produces the noise (conclusions)

Measured on real data unless marked *inferred*:
* **Depth is the largest factor.** The pilot's parameters at real read counts already give 9.3-10.2k rows and
  3.7-3.8 rows/bin.
* **No-parent rows are mostly 1-2-read rows.** In real data: median 1 read, 2-3 founders matching; 9-13% of
  rows but only 0.8-1.0% of reads. In simulation, where each read's source is known, they come from:
  sequencing errors 43%, contamination/hops 36%, chimeras 20%. Hops are capped by the off-target bin count,
  which they inflate.
* **Real per-read edit events** fit about 0.0013-0.0018 substitutions per base with extra spread.
  * About 6% of real loci have 40-80% of reads with an event, which I modelled as private SNPs.
  * About 5% of loci have ~100%. The simulation reproduces these with no extra mechanism (template-related).
* **0.2-0.35% of real rows are no-parent rows with >= 20 reads or >= 10% of their bin's reads.** In those rows
  a whole haplotype points at other founders, which random errors cannot produce. Modelled as allele
  replacement. *Inferred* cause: assembly or phasing error, gene conversion, or a short non-founder segment.
* **The extra occupied bins (beyond the 2,144 markers) are on-target bins next to markers, not off-target
  amplification.** Only about 100-130 bins are more than 1 kb from a marker. The simulation matches this
  without an off-target mechanism.

### Three unexplained differences

1. **Mid-count no-parent rows:** rows with 5-19 reads where no parent matches are 1.1% of real T20 rows vs
   0.7% simulated, even with PCR-jackpot errors added.
2. **Singleton rows:** real 23.5% (T20) vs 27% simulated. Real errors look more shared or clustered than the
   model.
3. **Founders matching per row:** the median is 1-2 higher in simulation (15 vs 13-14), and MATCH is +4%.
   Simulated reads match slightly more founders than real reads.

## Current-model check

Released maize checkpoint `v6cfullfe-stage2B`, run exactly as in `../training_pilot_eval`. Scored against
the row labels.

| data | 25 offered: per-haplotype acc | parents only: per-haplotype acc | repeat agreement, 25 offered / parents only | switches per chr per parent, 25 offered / parents only |
|---|---|---|---|---|
| pilot (clean) | 93.4% | 97.6% | - | - |
| 20 calibrated F2-35 x DVIT2027 sims | 88.4% | 98.0% | 86% (62-98) / 97.3% | 1.2 / 0.52 (truth 0.78) |
| real progeny (T20_18, T20_27, T69_15) | - | - | 69-84% / 93-95% | 1.2-1.45 / 0.84-1.05 |
| test split, 50 in-panel individuals | 92.4% | 94.6% (self 77%, f1 97.7%) | 96.7% / 98.0% | 0.79 / 0.51 (truth 1.15) |
| test split, 25 hidden-accession individuals, scored against **relabelled** truth | 55.6% | (not run) | 87.4% / - | 2.3 / - |

* Hidden-accession individuals: the model calls 88.9% of truth cells on visible founders. Of the cells
  relabelled from the hidden founder, it calls the exact closest-template founder 18.8% of the time and that
  founder's accession 22.9%.
* "Repeat agreement" means agreement between a row's call and the calls on its mirror copies. Accession-level
  for 25 offered, exact for parents only, as in `pilot1_decode`.

## Out-of-panel variant (`heldout30`)

`hide_accession.py` (post-processing on the saved matrices, after maize `heldout_augment_v2.py` /
`heldout_closest_relabel.py`):
* **Selection:** in a random 30% of each split (seed 7), one accession the individual carries is hidden
  (never the reference, which is the index's coordinate system). Recorded in `heldout_plan.tsv` and
  `manifest.tsv`.
* **Encoding:** its two columns get the pad-founder encoding of `decode_sample.py pad_founders`: ternary 0,
  distance -1, count 0. K stays 61.
* **Merge and drop:** rows that now share (contig, bin, remaining founder set) are merged. Rows whose reads
  matched only the hidden haplotypes are dropped.
* **Relabel:** rows whose true founder is hidden are relabelled to the visible founder with the highest
  template identity (global Levenshtein) to the hidden haplotype's template at the row's marker. Ties go to a
  founder that MATCHes the row, then the lowest index.
* **Sidecars:** `.ood.npy` marks these rows (bit 0 hap A, bit 1 hap B). In `.lin.npy` the hidden columns get
  ids 120/121, so they are nobody's lineage-mate.

Results:
* 1,650 individuals have a hidden accession. 51% of their label cells are relabelled, and 92% of their rows
  carry at least one relabelled haplotype.
* **Closest visible founder in the same species group** (prefix: Vvini, Hybrd, Mrotu, ...): 20.7% of
  relabelled cells overall.
  * Hybrd 78%, Mrotu 71-74%, Vvini 10%, Vlabr 1%, and 0% for the 14 groups with a single accession.
  * 86% of relabelled cells have a visible founder whose template is identical to the hidden one, so the
    tie-break decides the pick. A same-group founder is among the tied best for 50% of cells (Vvini 96%,
    Vlabr 68%), but the lowest-index rule often picks a Hybrd founder (indices 0-9).
  * Under `--tie-aware-loss` this does not matter, because all identical-template founders are allowed. Under
    the plain loss it is a bias toward low-index founders.
* **This is an approximation: columns are blanked after alignment.**
  * In a real index without the accession, reads would align differently. Hiding drops 5.1% of rows and 8.1%
    of reads; per species, from 1.5% of reads (Vvini) to 27% (Vyunn).
  * Estimate of the difference (no new index built): for 59% of the dropped reads the hidden template is
    within 1 edit of a visible founder's template. A real re-alignment would probably have kept those reads
    (refmap keeps <= 1 event) as rows matching the closest relatives. *Inferred*: the other ~41% would have
    been FILTERED or unplaced, as here.
  * Rows that also matched visible founders keep their founder set minus the hidden columns. In reality the
    set could differ where the hidden haplotype held the read's longest exact core.

## File formats (`arrays/`)

Names are `grape_rhampseq_<inpanel|heldout30>_<split>.<suffix>`. N = windows, T = 512, K = 61.

| suffix | shape, dtype | meaning |
|---|---|---|
| `.npy` | [N,512,185] int8 | ternary(61) \| gA gB \| distance code(61) \| read-count code(61). This is exactly `ropebwt_npy_to_matrix.py --anchor-dist-npy --emit-read-counts` output (that code is run). Labels: unlabelled -1 is mapped to 61 (null founder), which affects 0.002% of cells. Codes = clip(round(8*log2(1+x)), 0, 126); no anchor = -1. |
| `.orig.npy` | [N,512] bool | True = original row; False = mirror copy. A chromosome with n < 512 rows is extended by its own mirror image (reversed, forward, ...) to 512, as in `grape_prepare.py`. |
| `.use.npy` | [N,512] bool | each original row exactly once per individual (overlaps of long chromosomes split at the middle) |
| `.rowidx.npy` | [N,512] int16 | row in the individual's `matrix.npz` (`matrix_heldout.npz` for hidden individuals in heldout30; its `orig_row` maps back) |
| `.ind.npy` | [N] int32 | line in `.individuals.tsv` |
| `.individuals.tsv` | | sample, split, cross, parents, ..., windows, first_window, data_type |
| `.windows.tsv` | | per-window metadata: window, individual, sample, contig, window_in_contig, contig_rows, original_rows_in_window, mirror_padded, windowing (`mirror512`), data_type (`rhampseq`), split, variant. Windows from another scheme or data type can be concatenated using this. |
| `.prov.npy` | [N,512] int8 | row provenance bits (`simulate_alleles.py` PROV_* convention), see below |
| `.lin.npy` | [N,512,61] int8 | lineage id per founder at the row's marker: identical amplicon template = same id; a missing template gets its own id |
| `.ood.npy` | [N,512] int8 | heldout30: bit 0/1 = hap A/B true founder hidden. inpanel: all 0. |

**Provenance bits** (`.prov.npy`), derived from the simulated reads in each row:
* Kind 0/1: most reads come from hap A / hap B. Kind 4/5: most reads come from a replaced allele (maize
  "replacement read" kinds).
* `8` OFF_SITE: most reads were placed more than 1 kb from their source marker.
* `16` BAD_SITE: hops + chimeras are at least half the row's reads, or the row has no unmodified true-template
  read and does not MATCH its source founder.
* `32` / `64`: hap A's / hap B's true founder reads DELETION (-1) at the row.

The full per-row read composition is in each `matrix.npz`: n_reads, n_clean, n_seqerr, n_private, n_hop,
n_chim, n_replaced, n_offsite, n_hapA, n_hapB, marker.

### Sidecars written and not written

* **Written: `.prov`, `.lin`, `.ood`** (`--supervised-heads`, `--tie-aware-loss`, `--extra-heads`).
  * The inpanel `.ood` is all zero, so an ood head learns nothing from it; use heldout30.
* **Not written: `--aff-pred`** (a model output) and the maize `.foreign` / `.stretch` sidecars, which are
  specific to the maize simulator.

## Training with these arrays

`train_diploid_indel.py --data <...>.npy --num-parents 61` reads the arrays directly. `verify_arrays.py`
checked this: dataset items, and one tie-aware training step of a small 61-founder model, give a finite loss.

Points to handle:
* **Splits are separate files.** The script splits one `--data` file itself (`--val-frac/--test-frac`).
  Either concatenate train + validation, or train on `*_train.npy` with a small `--val-frac`, and keep
  `*_test` untouched.
* **Windows per individual vary (19-36).** `--founder-affinity` / `--adaptive-homo` need a constant
  `--windows-per-individual` G. Two options:
  * `--windows-per-individual 1`: per-window affinity.
  * `make_fixed_g.py --dir arrays --split grape_rhampseq_inpanel_train --g G`: writes a copy with exactly G
    windows per individual (cycling an individual's windows when it has fewer than G, dropping extras), plus a
    `.repeat.npy` mask. Not pre-built.
* **Mirror copies** are a third of the rows. They can be masked from the loss with `.orig.npy`; the current
  training code does not read it.

## Amplicon-specific vs reusable for whole-genome reads

* **Amplicon-specific:**
  * Template source: per-marker founder amplicons from `amplicons.fa`.
  * Real per-marker depth profiles.
  * Amplification efficiency and dropout, allele balance, PCR chimeras, PCR jackpot errors,
    contamination/hops at the same marker.
  * Full-length reads per template.
  * Mirror-padded 512-row windows (chromosomes have < 512 rows).
  * The calibration targets.
* **Reusable for whole-genome reads:**
  * Cross design and spec generator (`make_specs.py`).
  * Meiosis/recombination and `truth.bed` (`simulate_grape.py` genetics functions).
  * Sequencing-error, private-variant and allele-replacement ideas, applied to genomic templates.
  * The refmap wrapper (`refmap_one.sh`, same index and options).
  * Per-row provenance (`row_provenance.py`, keyed on read names) and packaging (`package_one.py`).
  * Hidden-accession step (`hide_accession.py`; template identity would need genomic windows).
  * Array builder (`build_arrays.py`, minus the mirror rule), manifest and verification.

## Re-running / resuming

All scripts are in `experiments/grape-training-set/` and use the pixi python
`/local/workdir/zrm22/HackathonJun2026/test_crf_relatedness/.pixi/envs/default/bin/python`, with
`LD_LIBRARY_PATH=.../.pixi/envs/default/lib`.

* **Generation:** `nohup launch_full.sh &`.
  * 16 workers x 2 refmap threads (32 cores), about 140 GB RAM.
  * Resumable: an individual with `individuals/<s>/DONE` is skipped, and an interrupted one is redone from
    scratch (its directory is overwritten).
  * A watchdog (`load_watchdog.sh`) pauses new starts while other users use more than 12 cores.
  * Progress: `status.sh`, `individuals/progress.tsv`.
* **Packaging and arrays:** `nohup finalize.sh &`.
  * Resumable per step through `arrays/.done_<step>` markers: heldout_plan, inpanel_<split>,
    heldout30_<split>, manifest.
  * An interrupted step is redone, since it overwrites its own outputs. Delete a marker to force a step.
  * About 1 minute in total.
* **Checks:** `verify_arrays.py <this dir>`. Model check: `eval_model.py <out> <individual dirs> --gpu N
  [--modes chrom --matrix matrix_heldout.npz]`; GPU, a few GB, under a minute.
* **Calibration helpers:** `calibration/` (`mkcfg.py`, `runcfg.sh`, `compare.py`, `bigrows.py`, `dissect.py`).
  Calibrated parameters: `calibration/calibrated_params.json` (= `params.json` here).

## Resources used

* **Generation:** 13:19-18:12 (4 h 52 min wall) on 32 cores for 5,500 individuals. The estimate was 5.5-6 h.
  * Measured per individual: 141 CPU-s refmap per 254k reads at 2-4 threads, index load 2.7 s, peak RSS
    8.5 GB.
  * Paused once for 2 minutes when another user's load rose.
* **Finalize:** about 1 minute.
* **Disk:** arrays 28 GB (two variants), individuals 2.0 GB, calibration 1.3 GB, model check 0.1 GB.
