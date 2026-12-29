# GRITS
**G**enetic **R**ecombination **I**mputation **T**ool **S**et

## Prerequisites

* [pixi](https://pixi.sh/latest/installation/) (v0.5+)
* NVIDIA-based GPU hardware with CUDA (v12+)
  + For `gpu` environment only (_see next section_)
* Linux or macOS OS environment preferred


## Setup

**Retrieve project code**

```bash
git clone https://github.com/maize-genetics/grits.git
cd grits
```

**Option A (_preferred_) - set up virtual environment (pixi)**

```bash
# For CPU only
pixi install

# For Linux + GPU machines
pixi install --environment gpu
```

**Option B - set up virtual environment (conda)**

```bash
conda env create -f environment.yml
```

## Quick start: impute a sample

GRITS calls, along each chromosome, which pair of founder assemblies your sample's two haplotypes look most like.
Input: FASTQ reads (short reads, ~0.1x-1x). Output: one BED of founder pairs per chromosome, and optionally a VCF.
The released model was trained on maize with 25 founders (B73 + 24 NAM); other species and panels of up to 25
assemblies run too, but are **experimental and not yet validated**. Full guide: [docs/run-sample.md](docs/run-sample.md).

**1. Build the aligner**: `phg-ropewalk` from [PHG-Ropewalk](https://github.com/maize-genetics/PHG-Ropewalk)
(formerly ropebwt3-phg, whose binary was called `ropebwt3`), release 1.0 (tag `phg-ropewalk-1.0`) or later:

```bash
git clone https://github.com/maize-genetics/PHG-Ropewalk
cd PHG-Ropewalk && git checkout phg-ropewalk-1.0 && make && cd ..
```

The [release page](https://github.com/maize-genetics/PHG-Ropewalk/releases/tag/phg-ropewalk-1.0) also has a
prebuilt Linux x86_64 binary.

**2. Set up GRITS** (Linux, NVIDIA GPU with ~30 GB free recommended):

```bash
git clone https://github.com/maize-genetics/grits
cd grits && pixi install                   # default env; its torch already supports CUDA GPUs
```

**3. Get the model, and get or build an index:**
- the model checkpoint `v6cfullfe-stage2B.last.ckpt` (23 MB; it can't be rebuilt), from the
  [model release](https://github.com/maize-genetics/grits/releases/tag/model-v6cfullfe-stage2B),
  into a directory beside (not inside) the clone, staying in `grits/`:
  ```bash
  mkdir -p ../grits-model
  curl -fL -o ../grits-model/v6cfullfe-stage2B.last.ckpt https://github.com/maize-genetics/grits/releases/download/model-v6cfullfe-stage2B/v6cfullfe-stage2B.last.ckpt
  echo "8dbe647f8032ae8ab9f84ec5b99cab2bd4c0bd8ba9fe01887a41f502020074cb  ../grits-model/v6cfullfe-stage2B.last.ckpt" | sha256sum -c   # must end with: OK
  ```
- maize: the lab's v2 25-founder FM-index (`.fmd` + `.fmd.ssa` + `.fmd.len.gz`), then build the lift (~4 min):
  `phg-ropewalk lift --ref-prefix=B73 -k 50 -s 200 -t 16 -o k50_s200.lift INDEX.fmd B73.fa`
- another species or panel: build the index and lift from one FASTA per assembly (at most 25, reference first):

```bash
R=/path/to/PHG-Ropewalk/phg-ropewalk; REF=RefName; ASM="RefName Asm2 Asm3"   # names must not contain "_"
mkdir -p ren
for a in $ASM; do sed "s/^>\([^ \t]*\).*/>${a}_\1/" /path/to/fastas/$a.fa > ren/$a.fa; done   # >chr1 -> >RefName_chr1
set -- $ASM; $R build -t 30 -bo pan.fmr ren/$1.fa; shift
for a in "$@"; do $R build -t 30 -i pan.fmr -bo tmp.fmr ren/$a.fa && mv tmp.fmr pan.fmr; done   # one at a time
$R build -i pan.fmr -do pan.fmd && $R ssa -t 30 -s 8 -o pan.fmd.ssa pan.fmd
for a in $ASM; do
  awk '/^>/{if(n!="")print n"\t"l; n=substr($1,2); l=0; next}{l+=length($0)}END{print n"\t"l}' ren/$a.fa
done | gzip > pan.fmd.len.gz
$R lift --ref-prefix=$REF -k 50 -s 200 -t 16 -o pan.k50_s200.lift pan.fmd ren/$REF.fa
```

**4. Point GRITS at them and check:**

```bash
export GRITS_WORKDIR=$PWD                    # required; the variables below override the defaults under it
export GRITS_PHG_ROPEWALK=/path/to/PHG-Ropewalk/phg-ropewalk   # old name GRITS_ROPEBWT3 still read
export GRITS_INDEX=/path/to/maizeFastaIndex_SampleContig_v2.fmd
export GRITS_LIFT=/path/to/k50_s200.lift
export GRITS_REF_PREFIX=B73                  # your reference assembly's name (RefName above) for other panels
export GRITS_CKPT=$(cd ../grits-model && pwd)/v6cfullfe-stage2B.last.ckpt
export GRITS_PYTHON_ENV=$PWD/.pixi/envs/default
S=.claude/skills/grits-run-sample/scripts
$S/check_setup.sh                            # must end with "All required resources found."
```

**5. Run:**

```bash
$S/align_sample.sh out/NAME 8 NAME_R1.fq.gz NAME_R2.fq.gz        # CPU, ~3 min at 0.1x, ~20 min at 1x
source $S/grits.env
LD_LIBRARY_PATH=$GRITS_LD $GRITS_PY $S/decode_sample.py --dir out/NAME --sample NAME   # GPU, ~1 min (0.1x) to 5-15 min (1x)
$S/bed_to_vcf.sh out/NAME NAME                                     # optional VCF, ~45 min
```

Results are in `out/NAME/bed/NAME_<chrom>_imputed.bed` (`chrom start end parent1 parent2`) and
`out/NAME/decode_summary.txt`. Check its first line, e.g. `route: ... hybrid=False`, against what you know
about the sample. For a new species, first check that reads from one of your own assemblies come back as
that assembly (see "Other species and panels" in the guide). For expected accuracy and how to read the calls, see [docs/run-sample.md](docs/run-sample.md).
**Decoding is whole-chromosome only.** The model scores 512-row windows, but every chromosome is decoded as one
founder-pair path; there is no per-window decode option (removed on purpose on 2026-12-21; see
[CLAUDE.md](CLAUDE.md), "Decoding invariant: whole chromosome only"). Adding one back needs a decision of the
project owner.
With [Claude Code](https://claude.com/claude-code), you can instead ask Claude to run GRITS on your sample;
the `grits-run-sample` skill runs these same steps.

## Run (CLI tool)

Conda:
```bash
python impute.py --input <input_file> --output <output_file> --model <imputation_method>
```

Pixi:
```bash
pixi run -- python impute.py --input <input_file> --output <output_file> --model <imputation_method>
```

# Development (GUI app - _experimental_)

## Prerequisites

* Node.js
* Rust (with `wasm32-unknown-unknown` target for web builds)
* [wasm-pack](https://rustwasm.github.io/wasm-pack/installer/) (for web builds only)

## Tauri Desktop App

If running this for the first time:

```bash
# First install pixi
# Next, run the pixi install script
pixi install

# Initialize npm environment
npm install

# Set up wheelhouse
npm run download-python
npm run build-wheelhouse

# Run the dev container of the Tauri app
npm run tauri dev
```

For subsequent runs, just use `npm run tauri dev`.

## Static Web App (PS4G / BED Visualization)

The PS4G and BED visualization components can be built as a standalone
static web application. File parsing runs entirely client-side via Rust
compiled to WebAssembly -- no server required.

### One-time setup

```bash
# Add the WASM compilation target
rustup target add wasm32-unknown-unknown

# Install wasm-pack
cargo install wasm-pack

# Install npm dependencies
npm install
```

### Development

```bash
# Start the Vite dev server in web mode (port 3001)
npm run dev:web
```

### Production build

```bash
# Build WASM + TypeScript + Vite to dist-web/
npm run build:web

# Preview the production build locally
npm run preview:web
```

The `dist-web/` directory is a fully static site that can be deployed to
GitHub Pages, Netlify, Vercel, S3, or any static file host.

### Build commands reference

| Command              | Description                                                        |
| -------------------- | ------------------------------------------------------------------ |
| `npm run dev`        | Vite dev server for Tauri (port 3000)                              |
| `npm run dev:web`    | Vite dev server for web (port 3001)                                |
| `npm run build`      | Production frontend build for Tauri (`dist/`)                      |
| `npm run build:web`  | Full web pipeline: WASM + TS + Vite (`dist-web/`)                  |
| `npm run build:wasm` | Build only the WASM module (`src/wasm/pkg/`)                       |
| `npm run preview:web`| Serve the `dist-web/` production build locally                     |
| `npm run tauri dev`  | Launch the full Tauri desktop app in development mode              |

# Testing

## Run python unit tests with HTML output (CLI)

```bash
pytest --cov=src --cov-report=term-missing --cov-report=html
```





