import torch
from torch_geometric.data import Data, HeteroData
from typing import Dict, List, Tuple, Optional, Set
import numpy as np

class LocalSubgraphSampler:

    def __init__(self, edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor], node_counts: Dict[str, int], max_protein_neighbors: int=100, max_pathway_neighbors: int=20, num_hops: int=2):
        self.edge_index_dict = edge_index_dict
        self.node_counts = node_counts
        self.max_protein_neighbors = max_protein_neighbors
        self.max_pathway_neighbors = max_pathway_neighbors
        self.num_hops = num_hops
        self.adj_dict = self._build_adjacency_list()

    def _build_adjacency_list(self) -> Dict[str, Dict[int, Set[int]]]:
        adj_dict = {}
        for ((src_type, rel, dst_type), edge_idx) in self.edge_index_dict.items():
            if src_type not in adj_dict:
                adj_dict[src_type] = {}
            if dst_type not in adj_dict:
                adj_dict[dst_type] = {}
            src_nodes = edge_idx[0].tolist()
            dst_nodes = edge_idx[1].tolist()
            for (s, d) in zip(src_nodes, dst_nodes):
                if s not in adj_dict[src_type]:
                    adj_dict[src_type][s] = set()
                adj_dict[src_type][s].add(d)
                if d not in adj_dict[dst_type]:
                    adj_dict[dst_type][d] = set()
                adj_dict[dst_type][d].add(s)
        return adj_dict

    def extract_subgraph(self, drug1_idx: int, drug2_idx: int, cell_idx: int, x_dict: Dict[str, torch.Tensor], include_pathway: bool=True) -> Tuple[Data, Dict[str, List[int]]]:
        seed_nodes = {'drug': {drug1_idx, drug2_idx}, 'cell': {cell_idx}, 'protein': set()}
        if include_pathway:
            seed_nodes['pathway'] = set()
        for hop in range(self.num_hops):
            new_proteins = set()
            new_pathways = set()
            for node_type in ['drug', 'cell']:
                for node_idx in seed_nodes.get(node_type, set()):
                    neighbors = self._get_neighbors(node_type, node_idx)
                    if 'protein' in neighbors:
                        new_proteins.update(neighbors['protein'])
                    if include_pathway and 'pathway' in neighbors:
                        new_pathways.update(neighbors['pathway'])
            for protein_idx in list(seed_nodes.get('protein', set())):
                neighbors = self._get_neighbors('protein', protein_idx)
                if 'protein' in neighbors:
                    new_proteins.update(neighbors['protein'])
                if include_pathway and 'pathway' in neighbors:
                    new_pathways.update(neighbors['pathway'])
            seed_nodes['protein'].update(list(new_proteins)[:self.max_protein_neighbors])
            if include_pathway:
                seed_nodes['pathway'].update(list(new_pathways)[:self.max_pathway_neighbors])
        subgraph_x_dict = {}
        node_mapping = {}
        node_global_to_local = {}
        for (node_type, node_indices) in seed_nodes.items():
            if not node_indices:
                continue
            node_indices = sorted(list(node_indices))
            node_mapping[node_type] = node_indices
            node_global_to_local[node_type] = {global_idx: local_idx for (local_idx, global_idx) in enumerate(node_indices)}
            if node_type in x_dict:
                subgraph_x_dict[node_type] = x_dict[node_type][node_indices]
        subgraph_edge_index_dict = {}
        for ((src_type, rel, dst_type), edge_idx) in self.edge_index_dict.items():
            if src_type not in node_global_to_local or dst_type not in node_global_to_local:
                continue
            src_local_map = node_global_to_local[src_type]
            dst_local_map = node_global_to_local[dst_type]
            src_nodes = edge_idx[0].tolist()
            dst_nodes = edge_idx[1].tolist()
            local_src = []
            local_dst = []
            for (s, d) in zip(src_nodes, dst_nodes):
                if s in src_local_map and d in dst_local_map:
                    local_src.append(src_local_map[s])
                    local_dst.append(dst_local_map[d])
            if local_src:
                subgraph_edge_index_dict[src_type, rel, dst_type] = torch.tensor([local_src, local_dst], dtype=torch.long)
        subgraph_data = HeteroData()
        for (node_type, x) in subgraph_x_dict.items():
            subgraph_data[node_type].x = x
        for (edge_type, edge_idx) in subgraph_edge_index_dict.items():
            subgraph_data[edge_type].edge_index = edge_idx
        return (subgraph_data, node_mapping)

    def _get_neighbors(self, node_type: str, node_idx: int) -> Dict[str, Set[int]]:
        neighbors = {}
        if node_type in self.adj_dict and node_idx in self.adj_dict[node_type]:
            for neighbor_idx in self.adj_dict[node_type][node_idx]:
                if neighbor_idx < self.node_counts.get('cell', 0):
                    neighbor_type = 'cell'
                elif neighbor_idx < self.node_counts.get('cell', 0) + self.node_counts.get('drug', 0):
                    neighbor_type = 'drug'
                elif neighbor_idx < self.node_counts.get('cell', 0) + self.node_counts.get('drug', 0) + self.node_counts.get('protein', 0):
                    neighbor_type = 'protein'
                else:
                    neighbor_type = 'pathway'
                if neighbor_type not in neighbors:
                    neighbors[neighbor_type] = set()
                neighbors[neighbor_type].add(neighbor_idx)
        return neighbors

class BatchedSubgraphLoader:

    def __init__(self, sampler: LocalSubgraphSampler, x_dict: Dict[str, torch.Tensor]):
        self.sampler = sampler
        self.x_dict = x_dict

    def load_batch_subgraphs(self, drug1_indices: List[int], drug2_indices: List[int], cell_indices: List[int], include_pathway: bool=True) -> Tuple[HeteroData, Dict[int, Dict[str, int]]]:
        batch_graph = HeteroData()
        for (node_type, x) in self.x_dict.items():
            batch_graph[node_type].x = x
        for (edge_type, edge_idx) in self.sampler.edge_index_dict.items():
            batch_graph[edge_type].edge_index = edge_idx
        sample_to_nodes = {}
        for (i, (d1, d2, c)) in enumerate(zip(drug1_indices, drug2_indices, cell_indices)):
            sample_to_nodes[i] = {'drug1': d1, 'drug2': d2, 'cell': c}
        return (batch_graph, sample_to_nodes)