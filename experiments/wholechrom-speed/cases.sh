# case lists (source it after env.sh)
G=$W/scratch/wholechrom_only/grape_e2e
PROFILE_CASES="maize:OUT-HYB:Tx303xA188:1.0 grape:$G/c03_new/C03/grape61_v2wgs/C03 grapewgs:$W/grape/training_wgs/individuals/w02570 maize:OUT-HYB:Tx303xA188:0.1 grape:$G/new/hp1/sim00001/grape61_v2wgs/sim00001 grape:$G/new/y52/sim00002/grape61_v2wgs/sim00002"
K88_1X="k88:eval__OUT-HYB__Tx303xA188__1.0x"
K88_01="k88:eval__IDX-HYB__B73xOh43__0.1x k88:eval__MIX-HYB__Oh43xA188__0.1x k88:eval__OUT-INBRED__A188__0.1x"
MZ="IDX-INBRED:B73 IDX-HYB:B73xOh43 IDX-HYB:B97xCML103 IDX-RIL2:B73xCML103 MIX-HYB:Oh43xA188 MIX-RIL2:B73xTx303 OUT-INBRED:A188 OUT-HYB:Tx303xA188 OUT-HYB:A188xEP1 OUT-RIL2:Tx303xA188"
MAIZE_01=$(for x in $MZ; do echo -n "maize:$x:0.1 "; done)
MAIZE_1X=$(for x in $MZ; do echo -n "maize:$x:1.0 "; done)
