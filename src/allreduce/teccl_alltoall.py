import json
import os
import re
import math
from allreduce.allreduce import Allreduce

class TecclAlltoall(Allreduce):
    def __init__(self, args, network):
        super().__init__(args, network)
        self.flows = []

    def compute_trees(self, sort=False, verbose=False):
        # Determine the schedule JSON file name and load it
        per_dim = self.args.per_dim_nodes
        if self.args.booksim_network == 'mesh':
            filename = 'mesh_{}x{}_alltoall_schedule.json'.format(per_dim, per_dim)
        elif self.args.booksim_network == 'SM_Alter':
            filename = 'sm_alter_{}x{}_alltoall_schedule.json'.format(per_dim, per_dim)
        elif self.args.booksim_network == 'SM_Bi':
            filename = 'sm_bi_{}x{}_alltoall_schedule.json'.format(per_dim, per_dim)
        else:
            raise RuntimeError('Unsupported network for A2A: ' + self.args.booksim_network)

        json_file_path = '{}/src/teccl/All2All_Schedules/{}'.format(os.environ['SIMHOME'], filename)
        
        with open(json_file_path, 'r') as file:
            data = json.load(file)
        
        flows_raw = data['7-Flows']
        
        # Regex to parse flow line
        # e.g., "Chunk 3 from 4 traveled over 4->3 with volume 0.5 in epoch 0"
        pattern = re.compile(
            r"Chunk\s+(\d+)\s+from\s+(\d+)\s+traveled\s+over\s+(\d+)->(\d+)\s+with\s+volume\s+([0-9.]+)\s+in\s+epoch\s+(\d+)"
        )
        
        parsed_flows = []
        for line in flows_raw:
            match = pattern.match(line)
            if match:
                chunk_id = int(match.group(1))
                origin_node = int(match.group(2))
                src = int(match.group(3))
                dst = int(match.group(4))
                volume = float(match.group(5))
                epoch = int(match.group(6))
                
                parsed_flows.append({
                    'chunk_id': chunk_id,
                    'origin_node': origin_node,
                    'src': src,
                    'dst': dst,
                    'volume': volume,
                    'epoch': epoch
                })
        
        # Sort flows by epoch to preserve temporal order
        parsed_flows.sort(key=lambda x: x['epoch'])
        self.flows = parsed_flows

    def generate_schedule(self, verbose=False):
        # We need to construct the all_gather_schedule.
        # Structure of self.all_gather_schedule:
        # self.all_gather_schedule[source][(target, second)] = []
        
        # We keep track of how many times a link (src, dst) is used in each epoch
        # to decide if we need to set second=True for parallel links.
        epoch_src_dst_count = {}
        
        # Calculate base message count details
        per_node_bytes = math.ceil(self.args.synthetic_data_size * 4 / self.args.num_hmcs)
        base_messages = math.ceil(per_node_bytes / self.args.message_size)
        self.args.a2a_total_message = base_messages
        self.args.teccl_total_message = base_messages
        self.args.total_messages = base_messages
        
        # Build dependencies for each flow using volume intervals to handle split flows correctly
        for f in self.flows:
            f['dependencies'] = []

        chunk_flows = {}
        for f in self.flows:
            key = (f['origin_node'], f['chunk_id'])
            if key not in chunk_flows:
                chunk_flows[key] = []
            chunk_flows[key].append(f)
            
        for key, flows in chunk_flows.items():
            origin_node, chunk_id = key
            for u in range(self.args.num_hmcs):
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

        # Initialize schedule structures
        for source in range(self.args.num_hmcs):
            self.all_gather_schedule[source] = {}

        # Add each flow to the schedule
        for f in self.flows:
            src = f['src']
            dst = f['dst']
            epoch = f['epoch']
            volume = f['volume']
            chunk_id = f['chunk_id']
            origin_node = f['origin_node']
            dependencies = f['dependencies']
            
            # Determine parallel link usage
            if epoch not in epoch_src_dst_count:
                epoch_src_dst_count[epoch] = {}
            if (src, dst) not in epoch_src_dst_count[epoch]:
                epoch_src_dst_count[epoch][(src, dst)] = 0
            
            count = epoch_src_dst_count[epoch][(src, dst)]
            second = (count > 0)
            epoch_src_dst_count[epoch][(src, dst)] += 1
            
            # Calculate message count for this flow
            flow_messages = max(1, round(base_messages * volume))
            
            # Find NI indices
            if self.args.booksim_network == 'mesh':
                source_ni = self.get_ni(src, dst)
                target_ni = self.get_ni(dst, src)
            else:
                topology = self.args.booksim_network
                
                # Check for other topologies to reuse base method
                if self.args.booksim_network in ['kite', 'dbutterfly', 'kite_medium', 'cmesh', 'folded_torus']:
                    source_ni = -1
                    target_ni = -1
                else:
                    source_ni, target_ni = self.get_source_dest_NI(src, dst, topology, second)
            
            # Insert into all_gather_schedule
            key = (dst, second)
            if key not in self.all_gather_schedule[src]:
                self.all_gather_schedule[src][key] = []
            
            self.all_gather_schedule[src][key].append((
                origin_node, # tree
                chunk_id,    # chunk_id
                dependencies,
                flow_messages,
                0,
                source_ni,
                target_ni,
                [0] # enter_time
            ))

    def generate_trees_dotfile(self, filename, verbose=False):
        pass
