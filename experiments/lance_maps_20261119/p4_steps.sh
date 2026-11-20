#!/bin/bash
# P4 growth steps for one space, as golane arguments: p4_steps.sh <space>
s=$1
echo lance "lm.py clone $s grow A" lance "lm.py index $s default g_half grow" cuml "maps.py umap $s g_half 0" oct "lmg.py near $s g_half vec" \
  lance "inpart.py run $s g_half umap-s0 0 grow" lance "search.py lance $s $s-grow g_half pqshort A -before" lance "lm.py growappend $s grow" \
  lance "lm.py grow_opt $s" lance "inpart.py grow_place $s g_half.umap-s0.s0 grow" lance "search.py lance $s $s-grow g_half pqshort - -after" \
  lance "lm.py grow_retrain $s" lance "search.py lance $s $s-grow g_half pqshort - -retrain" lance "lm.py grow_given $s"
