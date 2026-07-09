#!/bin/bash
# ------------------------------------------------------------------
# Figure 22 variation – Latency analysis for A2A on 4x4 and 8x8 meshes
#
# NOTE: In this simulator, traffic patterns (uniform, tornado, transpose)
# are NOT controlled by BookSim's internal traffic generator. The
# sim_type=scale configs mean Python drives all traffic. The A2A
# collective schedule is inherently an all-to-all pattern.
#
# To study different traffic patterns you would need to modify the
# A2A schedule generation in src/allreduce/ to produce uniform,
# tornado, or transpose communication patterns instead of full A2A.
#
# This script runs the A2A bandwidth sweep at multiple data sizes
# to extract per-packet latency statistics from the BookSim results.
# ------------------------------------------------------------------

if [ -z "$SIMHOME" ]; then
  echo "Error: SIMHOME environment variable is not set."
  exit 1
fi

if [ -z "$BOOKSIMSRC" ]; then
  export BOOKSIMSRC=$SIMHOME/src/booksim2/src
fi

mlperfdir=$SIMHOME/src/SCALE-Sim/topologies/mlperf

collective=A2A
alltoall=teccl

# Use smaller data sizes for latency analysis (faster runs)
syntheticDataSize=(262144 524288 1048576 2097152 4194304 8388608)

# ---- Mesh configurations ----
# Each entry: "num_hmcs  booksim_cfg_file  label"
configs=(
  "16 $SIMHOME/src/booksim2/runfiles/mesh/anynet_mesh_16_200.cfg mesh_4x4"
  "64 $SIMHOME/src/booksim2/runfiles/mesh/anynet_mesh_64_200.cfg mesh_8x8"
)

for config in "${configs[@]}"; do
  read -r num_nodes booksim_cfg label <<< "$config"

  outdir=$SIMHOME/micro_2025_new/a2a/latency_booksim/$label
  mkdir -p $outdir

  for size in "${syntheticDataSize[@]}"; do
    python3 $SIMHOME/src/simulate.py \
        --arch-config $SIMHOME/src/SCALE-Sim/configs/express_128.cfg \
        --num-hmcs $num_nodes \
        --num-vaults 1 \
        --mini-batch-size 16 \
        --network $mlperfdir/AlphaGoZero.csv \
        --run-name "lat_${size}" \
        --outdir $outdir \
        --booksim-network mesh \
        --booksim-config $booksim_cfg \
        --collective $collective \
        --alltoall $alltoall \
        --message-buffer-size 32 \
        --message-size 4096 \
        --synthetic-data-size $size \
        --bandwidth 100 \
        > $outdir/lat_${size}_${collective}_${label}_${alltoall}_${num_nodes}_error.log 2>&1 &
  done
done

wait
echo "All Fig 22 latency measurements (4x4 & 8x8) completed!"
