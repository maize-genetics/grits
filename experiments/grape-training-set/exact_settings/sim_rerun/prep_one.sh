#!/usr/bin/env bash
# prep_one.sh SRC_DIR OUT_DIR MODE FAMILY     MODE = grape61 | best25 | parents
# grape_prepare.py + ropebwt_npy_to_matrix.py exactly as the 15-Dec runs (run_grape61.sh / run_maize.sh)
set -euo pipefail
src=$1; o=$2; mode=$3; fam=$4
W=/local/workdir/zrm22/HackathonJun2026/grits_workdir
PY=/local/workdir/zrm22/HackathonJun2026/test_crf_relatedness/.pixi/envs/default/bin/python
export LD_LIBRARY_PATH=/local/workdir/zrm22/HackathonJun2026/test_crf_relatedness/.pixi/envs/default/lib
PREP=$W/grape/run_guide/grape_prepare.py
REPO=${REPO:-}
ALL61=Hybrd-Catawba-hap1,Hybrd-Catawba-hap2,Hybrd-MN1264-hap1,Hybrd-MN1264-hap2,Hybrd-Niagara-hap1,Hybrd-Niagara-hap2,Hybrd-Norton-hap1,Hybrd-Norton-hap2,Hybrd-Y52212315-hap1,Hybrd-Y52212315-hap2,Mrotu-Supreme-hap1,Mrotu-Supreme-hap2,Mrotu-Trayshed-hap1,Mrotu-Trayshed-hap2,PN40024-T2T,Vacer-9018-hap1,Vacer-9018-hap2,Vaest-T52-hap1,Vaest-T52-hap2,Vamur-PI588637-hap1,Vamur-PI588637-hap2,Variz-B4014-hap1,Variz-B4014-hap2,Vcine-B9-hap1,Vcine-B9-hap2,Vlabr-Concord-hap1,Vlabr-Concord-hap2,Vlabr-REM47-hap1,Vlabr-REM47-hap2,Vmont-TX6703-hap1,Vmont-TX6703-hap2,Vmust-C11496-hap1,Vmust-C11496-hap2,Vpias-DVIT2027-hap1,Vpias-DVIT2027-hap2,Vripa-Gloire-hap1,Vripa-Gloire-hap2,Vrupe-B38-hap1,Vrupe-B38-hap2,Vvini-CabernetSauvignon-hap1,Vvini-CabernetSauvignon-hap2,Vvini-Chardonnay-hap1,Vvini-Chardonnay-hap2,Vvini-F235-hap1,Vvini-F235-hap2,Vvini-Merlot-hap1,Vvini-Merlot-hap2,Vvini-Riesling-hap1,Vvini-Riesling-hap2,Vvini-Semillon-hap1,Vvini-Semillon-hap2,Vvini-ThompsonSeedless-hap1,Vvini-ThompsonSeedless-hap2,Vvulp-Vvulpina-hap1,Vvulp-Vvulpina-hap2,VxM-JB15-hap1,VxM-JB15-hap2,Vxdoa-PI588149-hap1,Vxdoa-PI588149-hap2,Vyunn-251-hap1,Vyunn-251-hap2
case $fam in *Y52212315*) P=Vvini-F235-hap1,Vvini-F235-hap2,Vpias-DVIT2027-hap1,Vpias-DVIT2027-hap2,Hybrd-Y52212315-hap1,Hybrd-Y52212315-hap2; np=6;; *) P=Vvini-F235-hap1,Vvini-F235-hap2,Vpias-DVIT2027-hap1,Vpias-DVIT2027-hap2; np=4;; esac
mkdir -p "$(dirname $o)"
case $mode in
  grape61) $PY -I $PREP $src $o --only $ALL61 > $o.prep.log 2>&1; n=61; R=${REPO:-$W/grape-wt};;
  best25)  $PY -I $PREP $src $o --select chrom > $o.prep.log 2>&1; n=25; R=${REPO:-$W/realdata-wt};;
  parents) $PY -I $PREP $src $o --only $P > $o.prep.log 2>&1; n=$np; R=${REPO:-$W/realdata-wt};;
esac
$PY -I $R/src/python/crf/ropebwt_npy_to_matrix.py --npy=$o/raw.npy --bins=$o/raw.npy.bins.tsv --gametes=$o/raw.npy.gametes.tsv --num-parents $n --window-size 512 --anchor-dist-npy --emit-read-counts --out=$o/windowed.npy > $o/n2m.log 2>&1
