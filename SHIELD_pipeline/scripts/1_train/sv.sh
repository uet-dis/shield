#!/bin/bash
# DNP3 main split, seeds 43-46, models saved, for stream_sv.py
cd "$(dirname "$0")"; PY=${PY:-python}; export OMP_NUM_THREADS=10; LOG=../../logs; mkdir -p $LOG
one() { s=$1; A="--ds dnp3 --protocol main --fold 0 --seed $s --tag _sv --save 1"
 $PY run.py $A --part ctx --views TE && $PY run.py $A --part trees --views S,TE && $PY run.py $A --part dl --views S,TE --learners MLP,TabNet && $PY seqrun.py $A --win 50 --probs all; echo "seed $s done $?"; }
for s in 43 44 45 46; do one $s > $LOG/sv_$s.log 2>&1 & done; wait
for s in 43 44 45 46; do $PY ../4_robustness/stream_sv.py dnp3 $s; done > $LOG/stream_sv.log 2>&1; echo finished >> $LOG/stream_sv.log
