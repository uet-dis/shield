#!/bin/bash
# validation-only comparison of segmentation rules and timing resolution
cd "$(dirname "$0")"; PY=${PY:-python}; export OMP_NUM_THREADS=10 SHIELD_NJ=10; LOG=../../logs; mkdir -p $LOG
L="RF,XGB,CatBoost,LightGBM"
run(){ nice -n 5 $PY ../1_train/run.py --ds $1 --tag $2 --views T,E,TE --learners $L --probs "$3" "${@:4}" > $LOG/seg_$1$2.log 2>&1; }
( run cic _tol1ms FLAT,L2,L3_SCADA,L3_IED --tol 1000; run cic _tol10ms FLAT,L2,L3_SCADA,L3_IED --tol 10000 ) &
( run cic _hard FLAT,L2,L3_SCADA,L3_IED --mode hard; run cic _fixed FLAT,L2,L3_SCADA,L3_IED --mode fixed; run cic _none FLAT,L2,L3_SCADA,L3_IED --mode none ) &
( run dnp3 _hard FLAT,L1,L3_ALL --mode hard; run dnp3 _fixed FLAT,L1,L3_ALL --mode fixed; run dnp3 _none FLAT,L1,L3_ALL --mode none; run dnp3 _tau90 FLAT,L1,L3_ALL --tau 90 ) &
( run iec _hard FLAT,L1,L2,L3_COMMAND,L3_FLOOD --mode hard; run iec _fixed FLAT,L1,L2,L3_COMMAND,L3_FLOOD --mode fixed; run iec _none FLAT,L1,L2,L3_COMMAND,L3_FLOOD --mode none ) &
( run cic "" FLAT,L2,L3_SCADA,L3_IED; run dnp3 "" FLAT,L1,L3_ALL; run iec "" FLAT,L1,L2,L3_COMMAND,L3_FLOOD ) &
wait; echo SEGDONE
