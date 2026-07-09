import sys
import os

sys.path.append(os.path.abspath('src'))

from simulate import *
import argparse

class MockArgs:
    def __init__(self):
        self.booksim_network = 'mesh'
        self.per_dim_nodes = 3
        self.num_hmcs = 9
        self.synthetic_data_size = 262144
        self.message_size = 4096
        self.allreduce = 'teccl'
        self.collective = 'A2A'

args = MockArgs()
from allreduce.teccl_alltoall import TecclAlltoall
a2a = TecclAlltoall(args, None)
a2a.compute_trees()

# Let's override build dependencies logic with the new one
for f in a2a.flows:
    f['dependencies'] = []

chunk_flows = {}
for f in a2a.flows:
    key = (f['origin_node'], f['chunk_id'])
    if key not in chunk_flows:
        chunk_flows[key] = []
    chunk_flows[key].append(f)
    
for key, flows in chunk_flows.items():
    origin_node, chunk_id = key
    for u in range(a2a.args.num_hmcs):
        if u == origin_node:
            continue
        incoming = [f for f in flows if f['dst'] == u]
        outgoing = [f for f in flows if f['src'] == u]
        
        if not outgoing:
            continue
        
        incoming.sort(key=lambda x: x['epoch'])
        outgoing.sort(key=lambda x: x['epoch'])
        
        in_intervals = []
        cum_in = 0.0
        for f_in in incoming:
            in_intervals.append((f_in, cum_in, cum_in + f_in['volume']))
            cum_in += f_in['volume']
            
        out_intervals = []
        cum_out = 0.0
        for f_out in outgoing:
            out_intervals.append((f_out, cum_out, cum_out + f_out['volume']))
            cum_out += f_out['volume']
            
        for f_out, start_out, end_out in out_intervals:
            deps = []
            for f_in, start_in, end_in in in_intervals:
                overlap_start = max(start_out, start_in)
                overlap_end = min(end_out, end_in)
                if overlap_end - overlap_start > 1e-5:
                    deps.append(f_in['src'])
            f_out['dependencies'] = list(set(deps))

# Now let's print the flows for chunk 7 from origin 0 under the new logic
print("New dependencies for chunk 7 from origin 0:")
for i, f in enumerate(a2a.flows):
    if f['chunk_id'] == 7 and f['origin_node'] == 0:
        print(f"Index {i}: {f['src']}->{f['dst']} (epoch {f['epoch']}), dependencies: {f['dependencies']}")

# Also let's run a check: does any flow with src != origin_node have empty dependencies?
print("\nChecking for src != origin_node with empty dependencies:")
bad_flows = []
for i, f in enumerate(a2a.flows):
    if f['src'] != f['origin_node'] and not f['dependencies']:
        bad_flows.append((i, f))
print(f"Number of bad flows: {len(bad_flows)}")
for i, f in bad_flows[:10]:
    print(f"Index {i}: {f['src']}->{f['dst']} of chunk {f['chunk_id']} from {f['origin_node']}, epoch {f['epoch']}, volume {f['volume']}")
