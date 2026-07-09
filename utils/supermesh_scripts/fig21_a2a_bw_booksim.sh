#!/bin/bash

# Check if SIMHOME is defined
if [ -z "$SIMHOME" ]; then
  echo "Error: SIMHOME environment variable is not set."
  exit 1
fi

# Ensure BOOKSIMSRC is set and exported
if [ -z "$BOOKSIMSRC" ]; then
  export BOOKSIMSRC=$SIMHOME/src/booksim2/src
fi

mlperfdir=$SIMHOME/src/SCALE-Sim/topologies/mlperf
cnndir=$SIMHOME/src/SCALE-Sim/topologies/conv_nets
modeldir=$SIMHOME/src/SCALE-Sim/topologies/CIFAR10_main_models

collective=A2A
alltoall=teccl
num_nodes=9

# Topologies to sweep
topologies=(mesh SM_Alter SM_Bi)
syntheticDataSize=(262144 524288 1048576 2097152 4194304 8388608 16777216 33554432 67108864 134217728 268435456)

for topology in "${topologies[@]}"; do
  outdir=$SIMHOME/micro_2025_new/a2a/bandwidth_booksim/$topology
  mkdir -p $outdir

  if [ "$topology" = "mesh" ]; then
    cfg_file="anynet_mesh_9_200.cfg"
  else
    cfg_file="anynet_${topology}_9_200.cfg"
  fi

  for i in ${!syntheticDataSize[@]}; do
    python3 $SIMHOME/src/simulate.py \
        --arch-config $SIMHOME/src/SCALE-Sim/configs/express_128.cfg \
        --num-hmcs $num_nodes \
        --num-vaults 1 \
        --mini-batch-size 16 \
        --network $mlperfdir/AlphaGoZero.csv \
        --run-name "bw_${syntheticDataSize[$i]}" \
        --outdir $outdir \
        --booksim-network $topology \
        --booksim-config $SIMHOME/src/booksim2/runfiles/mesh/$cfg_file \
        --collective $collective \
        --alltoall $alltoall \
        --message-buffer-size 32 \
        --message-size 4096 \
        --synthetic-data-size ${syntheticDataSize[$i]} \
        --bandwidth 100 \
        > $outdir/bw_${syntheticDataSize[$i]}_${collective}_${topology}_${alltoall}_${num_nodes}_error.log 2>&1 &
  done
done
wait
echo "All A2A BookSim sweeps for Fig 21 completed!"