# SuperMesh A2A Cycle-Accurate Simulation Deadlock Resolution Report

We have successfully resolved the deadlock issue inside the cycle-accurate All-to-All (A2A) collective simulation. This report details the diagnostic process, the root cause identified, the implemented solution, and the validation results.

## 1. Executive Summary
- **Symptom**: In a 9-node mesh topology under TE-CCL A2A scheduling, only 268 of 278 flows completed. The simulation stalled indefinitely, causing a deadlock.
- **Root Cause**: The naive schedule dependency builder assigned *all* previous hop nodes of a chunk as dependencies to *all* outgoing transfers of that chunk. When a flow was split, duplicate outgoing schedules expected duplicate incoming events to clear their dependencies, causing dependency starvation. In addition, the state machine's message handler stopped evaluating dependencies after the first matching schedule.
- **Solution**:
  1. Developed an **Interval-Overlap-Based Dependency Mapping** that correctly resolves dependencies based on chunk volume alignment.
  2. Removed the `break` statement in the `all-gather` dependency clearing logic of the HMC state machine, allowing a received chunk message to clear dependencies for all relevant outgoing schedules concurrently.
- **Result**: Validation runs on the 9-node mesh topology complete successfully with **100% flow coverage (278/278 flows)** in **431,526 cycles**.

---

## 2. Root Cause Analysis

### Naive Dependency Bloating
For a split-flow schedule where a chunk travels along multiple paths (e.g. `1->4` and `3->4` in epoch 1, and then `4->7` twice in epoch 2), the original dependency builder mapped dependencies as follows:
```python
if f_prev['chunk_id'] == f['chunk_id'] and f_prev['origin_node'] == f['origin_node'] and f_prev['dst'] == f['src']:
    dependencies.append(f_prev['src'])
```
This marked both incoming sources (`1` and `3`) as dependencies for *both* outgoing `4->7` schedules.

### Dependency Starvation
Because both outgoing transfers required both `1` and `3` to arrive:
- The arrival of chunk pieces from `1` and `3` only counted as one event for the first schedule.
- The second schedule was left waiting for another set of messages from `1` and `3`, which would never be injected, causing a deadlock.

---

## 3. Implementation Details

### A. Interval-Overlap Dependency Builder
We replaced the naive builder in `src/allreduce/teccl_alltoall.py` with a cumulative volume interval overlap calculation. 
For each node `u` and chunk `(origin, chunk_id)`:
1. Sort incoming and outgoing flows by epoch.
2. Construct volume intervals `[start, end]` based on cumulative flow volumes.
3. Establish a dependency of an outgoing flow on an incoming flow only if their volume intervals overlap.

```python
for f_out, start_out, end_out in out_intervals:
    deps = []
    for f_in, start_in, end_in in in_intervals:
        overlap_start = max(start_out, start_in)
        overlap_end = min(end_out, end_in)
        if overlap_end - overlap_start > 1e-5:
            deps.append(f_in['src'])
    f_out['dependencies'] = list(set(deps))
```

### B. State Machine Handler Update
In `src/hmc.py`, we removed the `break` inside `incoming_message_evaluate_optimal` for `all-gather`:
```diff
                     for key in self.all_gather_schedule.keys():
                         for schedule in self.all_gather_schedule[key]:
                             if schedule[0] == message.flow and schedule[1] == message.priority and src_node_id in schedule[2]:
                                 schedule[2].remove(src_node_id)
                                 schedule[7][0] = cur_cycle
                                 removed = True
-                                break
```
This guarantees that once a chunk arrives, it satisfies the dependency across all active schedules waiting for that incoming node.

---

## 4. Validation Results

A full simulation test was run on the 9-node mesh configuration (`mesh_3x3_alltoall`):
- **Command**:
  ```bash
  python3 src/simulate.py --booksim-network mesh --num-hmcs 9 --synthetic-data-size 262144 --message-size 4096 --allreduce teccl --collective A2A
  ```
- **Execution Log**: [sim_a2a_test.log](file:///home/rayyan/SuperMesh_AE/sim_a2a_test.log)
- **Results**:
  - Total Cycles: **431,526**
  - Completed Flows: **278 / 278** (100% success rate, verified via log inspection)
  - Generated Output files:
    - [bb_teccl_9_mesh_1_ana.json](file:///home/rayyan/SuperMesh_AE/results/mesh_logs/json/bb_teccl_9_mesh_1_ana.json)
    - [bb_teccl_9_mesh_1_ana.log](file:///home/rayyan/SuperMesh_AE/results/mesh_logs/logs/bb_teccl_9_mesh_1_ana.log)
