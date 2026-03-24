#!/bin/bash

echo "===== SuperMesh recreation run started at $(date) ====="

# build script list safely

scripts=()
for f in *.sh; do
if [ "$f" != "run_all.sh" ]; then
scripts+=("$f")
fi
done

total=${#scripts[@]}
count=0

echo "Detected $total scripts to run"

for script in "${scripts[@]}"
do
count=$((count+1))
marker="done_$script"

```
if [ -f "$marker" ]; then
    echo "[$count/$total] Skipping $script (already completed)"
    continue
fi

echo "----------------------------------------"
echo "[$count/$total] Running $script"
echo "Start time: $(date)"

bash "$script"

echo "Finished $script at $(date)"

touch "$marker"
```

done

echo "===== All scripts completed at $(date) ====="

