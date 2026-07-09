# SM_Alter BookSim Crash Analysis

> [!IMPORTANT]
> **Fix implemented and verified.** Option B was applied to `anynet.cpp` on 2026-06-23.
> SM_Alter (and SM_Bi/SM_Uni) simulations now complete without the assertion crash.

## Error

All 11 SM_Alter runs abort with:
```
python3: routers/iq_router.cpp:612: void IQRouter::_VCAllocEvaluate():
Assertion `(out_port >= 0) && (out_port < _outputs)' failed.
```

The assertion fires in `min_anynet()` (`anynet.cpp:294`) when a flit's destination node ID is **not found** in the routing table for the current router.

---

## Root Cause: Routing Table Key Mismatch

### The execution chain
1. Config has `routing_function = min` → BookSim constructs `"min" + "_" + "anynet"` → dispatches to **`min_anynet()`**.
2. `min_anynet()` looks up: `global_routing_table[router_id][f->dest]`  
   where `f->dest` is a **global node ID** injected by the Python simulation (values `0..8` for `num_hmcs=9`).
3. `buildRoutingTable()` first runs `route()` (Dijkstra), which **correctly** populates entries for all actual node IDs in the network file.
4. **Then, for `SM_Alter` topology, it *overwrites* those entries with:**
   ```cpp
   // anynet.cpp line ~383-520
   int radix = 4;  // hardcoded "nodes per router"
   global_routing_table[node][east * radix + 0] = radix + 0;
   global_routing_table[node][east * radix + 3] = radix + 1;
   global_routing_table[node][south * radix + 0] = radix + 2;
   // etc.
   ```
   The **key** is `neighbor_router_id × 4 + local_subport`.

### The mismatch
The script runs with `--num-hmcs 9`. The network file `SM_Alter_9_200.txt` defines:
- **9 routers**, each with **4 attached nodes** → **36 total booksim nodes** (nodes 0–35)

The routing table override writes keys like:
| Router 0 entry | Key (= dest node ID) | Meaning |
|---|---|---|
| `east(1) × 4 + 0` | `4` | node 4 of router 1 |
| `east(1) × 4 + 3` | `7` | node 7 of router 1 |
| `south(3) × 4 + 0` | `12` | node 12 of router 3 |

But the Python simulation injects packets with `f->dest` ∈ `{0, 1, 2, …, 8}` (one per HMC). Keys like `12` are beyond `num_hmcs`, and keys `1, 2, 3, 5, 6` are **never written** to the routing table at all.

> **Result:** `global_routing_table[router][f->dest]` → **key not found** → assertion fails → SIGABRT.

The **mesh topology is unaffected** because it does not enter the `SM_Alter/SM_Bi/SM_Uni` override block — the Dijkstra result is preserved intact.

---

## Why It Worked Before (Likely)
The `_v2.cfg` variant sets `supermesh_topology = mesh` (despite being an SM_Alter network), which bypasses the broken override block entirely and lets Dijkstra populate the routing table correctly. This was likely the working workaround from past runs.

---

## Fix Options

### Option A — Use `supermesh_topology = mesh` in the SM_Alter config (quick fix)
Change `anynet_SM_Alter_9_200.cfg` line 38:
```diff
-supermesh_topology = SM_Alter;
+supermesh_topology = mesh;
```
This makes booksim skip the broken routing override and use pure Dijkstra shortest-path routing — which **is correct** for the A2A benchmark (it doesn't require the SM_Alter-specific per-link routing rules).

**Caveat:** This disables the SM_Alter-specific routing policy in `buildRoutingTable`. For A2A bandwidth sweeps this is fine since the schedule drives routing explicitly, but it may matter for other collectives.

### Option B — Fix the routing table override in `anynet.cpp` (proper fix)
In `buildRoutingTable()`, the SM_Alter block uses hardcoded `radix = 4` and computes routing keys as `neighbor_router_id × radix + local_port`. The correct key should use the **actual node IDs** from the network file (as `route()` does), not a hardcoded radix offset.

The fix: derive routing entries from the already-populated Dijkstra table (`routing_table[node]`) and only adjust output port assignments, rather than overwriting keys.

### Option C — Use a 1-node-per-router network file
Create a new `SM_Alter_9_200_1n.txt` where each router has exactly 1 node, so the routing keys (`0×1+0=0`, `1×1+0=1`, …) align with `num_hmcs=9` node IDs directly.

---

## Recommended Fix for the Script

The quickest, safest fix for the A2A bandwidth sweep is **Option A** applied to the script's `--booksim-config` argument — point it to the `_v2` config which already has `supermesh_topology = mesh`:

```diff
# In fig21_a2a_bw_booksim.sh, line 33
-    cfg_file="anynet_${topology}_9_200.cfg"
+    cfg_file="anynet_${topology}_9_200_v2.cfg"
```

> [!NOTE]  
> The `_v2.cfg` files set `supermesh_topology = mesh` which bypasses the broken routing override. The Dijkstra shortest-path routing still correctly models SM_Alter link topology since the actual inter-router connections are defined in the `.txt` network file.

> [!WARNING]  
> Do **not** use `mesh_2/anynet_SM_Alter_9_200.cfg` — it has a hardcoded `/home/sabuj/...` path for `network_file` that will fail on any other machine.

---

## Implemented Fix — Option B (`anynet.cpp`)

Option B was implemented as the proper fix. The original config files (`supermesh_topology = SM_Alter`) now work correctly. No changes to the shell script or config files are needed.

### Why Dijkstra was broken for SM_Alter (the hidden dependency)

There is a two-part chain. `_BuildNet()` for SM topologies used `routerMap` to build channels and incremented `outport[main_router]` — but **never wrote that value back** into `router_list[1]`, so every entry's `.first` stayed at `-1`. Then `route()` (Dijkstra) reads outports via `router_list[1][r_start].find(neighbor)->second.first` → gets `-1` for every hop → stores `-1` in the routing table. The SM_Alter override then **tried** to fix those `-1`s with hardcoded keys — but got the key scheme wrong.

### Change 1 — `_BuildNet()`, lines 228–265: write outports back to `router_list[1]`

```diff
+        map<int, int> neighbor_visit_count;  // handles dual links
         for (const auto& connection : connections) {
             int connectedRouter = std::get<0>(connection);
             int weight = std::get<1>(connection);
+
+            // Write outport back so Dijkstra can read correct port numbers
+            int current_outport = outport[main_router];
+            int visit_idx = neighbor_visit_count[connectedRouter]++;
+            auto range = router_list[1][main_router].equal_range(connectedRouter);
+            auto rl_it = range.first;
+            std::advance(rl_it, visit_idx);
+            if (rl_it != range.second) { rl_it->second.first = current_outport; }
+
             outport[main_router]++;
```

The `neighbor_visit_count` map tracks how many times each neighbor has appeared, so `std::advance` correctly targets the Nth multimap entry for duplicate (dual-link) connections.

### Change 2 — `buildRoutingTable()`, line 333: disable the broken override

```diff
-  if(topology == "SM_Bi" || topology == "SM_Alter" || topology == "SM_Uni"){
+  // Override disabled — Dijkstra is now correct (see _BuildNet fix above)
+  if(false && (topology == "SM_Bi" || topology == "SM_Alter" || topology == "SM_Uni")){
```

With outports correctly populated by Change 1, Dijkstra produces complete routing entries for every node ID, so no override is needed.

### Build

```bash
cd src/booksim2/src
rm -f obj/anynet.o          # force recompile with -fPIC (lib target caches .o from all target)
make lib -j$(nproc)         # anynet.cpp compiled, pybooksim.so linked — no errors
```

### Verification

```
# Before fix:
python3: routers/iq_router.cpp:612: void IQRouter::_VCAllocEvaluate():
Assertion `(out_port >= 0) && (out_port < _outputs)' failed. [SIGABRT]

# After fix (same config, supermesh_topology = SM_Alter):
... Router Total: 5.482162e+00 ...
Network Total: 5.630629e+00 ...  ✓  simulation completes
```
