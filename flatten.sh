#!/bin/bash
set -e
cd micro_2025_new

echo "=== Step 1: bandwidth — move json/* up, remove logs/utilization ==="
for topology in cmesh dbutterfly folded_torus kite kite_medium mesh Partial_SM_Alter Partial_SM_Bi SM_Alter SM_Bi; do
    dir="bandwidth/$topology"
    [ -d "$dir/json" ] && mv "$dir"/json/* "$dir"/ && rmdir "$dir/json"
    rm -rf "$dir/logs" "$dir/utilization"
done

echo "=== Step 2: link_utl — remove logs/utilization ==="
for topology in mesh SM_Alter SM_Bi; do
    rm -rf "link_utl/$topology/logs" "link_utl/$topology/utilization"
done

echo "=== Step 3: llm_models — remove logs/utilization ==="
for topology in mesh SM_Alter SM_Bi; do
    for vault in vaults1 vaults16; do
        rm -rf "llm_models/$topology/$vault/logs" "llm_models/$topology/$vault/utilization"
    done
done

echo "=== Step 4: models/{mesh,SM_Alter,SM_Bi} — move json/* up, remove extras ==="
for topology in mesh SM_Alter SM_Bi; do
    dir="models/$topology"
    [ -d "$dir/json" ] && mv "$dir"/json/* "$dir"/ && rmdir "$dir/json"
    rm -rf "$dir/logs" "$dir/utilization"
done

echo "=== Step 5: scalability — move json/* up, remove extras ==="
for topology in mesh SM_Alter SM_Bi; do
    dir="scalability/$topology"
    [ -d "$dir/json" ] && mv "$dir"/json/* "$dir"/ && rmdir "$dir/json"
    rm -rf "$dir/logs" "$dir/utilization"
done

echo "=== Step 6: compute → models/compute/compute_short_128_b16 ==="
mkdir -p models/compute/compute_short_128_b16
mv compute/json models/compute/compute_short_128_b16/
rm -rf compute

echo "=== Step 7: compute_short_32_b256 → models/compute/compute_short_32_b256 ==="
mkdir -p models/compute/compute_short_32_b256
mv compute_short_32_b256/json models/compute/compute_short_32_b256/
rm -rf compute_short_32_b256

echo "Done."