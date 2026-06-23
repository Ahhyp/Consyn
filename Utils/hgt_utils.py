import torch
from typing import Dict, List, Tuple, Optional
EDGE_TYPE_MAP = {0: ('cell', 'cp', 'protein'), 1: ('protein', 'pc', 'cell'), 2: ('drug', 'dp', 'protein'), 3: ('protein', 'pd', 'drug'), 4: ('protein', 'ppi', 'protein')}
EDGE_TYPE_MAP_WITH_PATHWAY = {0: ('cell', 'cp', 'protein'), 1: ('protein', 'pc', 'cell'), 2: ('drug', 'dp', 'protein'), 3: ('protein', 'pd', 'drug'), 4: ('protein', 'ppi', 'protein'), 6: ('protein', 'pw', 'pathway'), 7: ('pathway', 'wp', 'protein'), 8: ('cell', 'cpw', 'pathway')}
NODE_TYPES = ['cell', 'drug', 'protein']
NODE_TYPES_WITH_PATHWAY = ['cell', 'drug', 'protein', 'pathway']

def get_node_offsets(entity_mapping: Optional[Dict[str, int]], node_counts: Dict[str, int]) -> Dict[str, Tuple[int, int]]:
    offsets = {}
    offset = 0
    for node_type in NODE_TYPES:
        count = node_counts[node_type]
        offsets[node_type] = (offset, offset + count)
        offset += count
    return offsets

def convert_homogeneous_to_hgt(graph_data: 'Data', node_counts: Dict[str, int], include_self_loop: bool=False, use_pathway: bool=False, verbose: bool=True) -> Tuple[Dict[str, torch.Tensor], Dict[Tuple[str, str, str], torch.Tensor]]:
    offsets = {}
    offset = 0
    if use_pathway:
        node_type_order = NODE_TYPES_WITH_PATHWAY
    else:
        node_type_order = NODE_TYPES
    for node_type in node_type_order:
        offsets[node_type] = offset
        offset += node_counts[node_type]
    x_dict = {}
    for node_type in node_type_order:
        start = offsets[node_type]
        end = start + node_counts[node_type]
        x_dict[node_type] = graph_data.x[start:end]
    edge_index = graph_data.edge_index
    edge_type = graph_data.edge_type
    edge_index_dict = {}
    if use_pathway:
        type_map = EDGE_TYPE_MAP_WITH_PATHWAY
    else:
        type_map = EDGE_TYPE_MAP
    for (type_id, edge_key) in type_map.items():
        mask = edge_type == type_id
        if mask.sum() == 0:
            if verbose:
                print(f'⊘ 跳过 type {type_id} {edge_key}: 无边')
            continue
        ei = edge_index[:, mask].clone()
        (src_type, _, dst_type) = edge_key
        src_offset = offsets[src_type]
        dst_offset = offsets[dst_type]
        src_valid = (ei[0, :] >= src_offset) & (ei[0, :] < src_offset + node_counts[src_type])
        dst_valid = (ei[1, :] >= dst_offset) & (ei[1, :] < dst_offset + node_counts[dst_type])
        valid_mask = src_valid & dst_valid
        invalid_count = (~valid_mask).sum().item()
        if invalid_count > 0 and verbose:
            print(f'⚠️  Edge type {edge_key} (type_id={type_id}): 过滤 {invalid_count}/{mask.sum().item()} 条非法边')
        if valid_mask.sum() == 0:
            if verbose:
                print(f'  ❌ 跳过：无有效边')
            continue
        ei = ei[:, valid_mask]
        ei[0, :] = ei[0, :] - src_offset
        ei[1, :] = ei[1, :] - dst_offset
        assert ei[0, :].min() >= 0 and ei[0, :].max() < node_counts[src_type], f'Src index out of bounds for {edge_key}: min={ei[0, :].min()}, max={ei[0, :].max()}, limit={node_counts[src_type]}'
        assert ei[1, :].min() >= 0 and ei[1, :].max() < node_counts[dst_type], f'Dst index out of bounds for {edge_key}: min={ei[1, :].min()}, max={ei[1, :].max()}, limit={node_counts[dst_type]}'
        edge_index_dict[edge_key] = ei
    if include_self_loop:
        type_id = 5
        mask = edge_type == type_id
        if mask.sum() > 0:
            ei = edge_index[:, mask].clone()
            for node_type in node_type_order:
                node_offset = offsets[node_type]
                node_limit = node_counts[node_type]
                valid_mask = (ei[0, :] >= node_offset) & (ei[0, :] < node_offset + node_limit)
                if valid_mask.sum() > 0:
                    ei_local = ei[:, valid_mask].clone()
                    ei_local[0, :] = ei_local[0, :] - node_offset
                    ei_local[1, :] = ei_local[1, :] - node_offset
                    edge_index_dict[node_type, 'self', node_type] = ei_local
            if verbose:
                print(f'✓ 添加自环边 (type 5): {mask.sum().item()} 条')
    if verbose:
        print(f'\n✅ HGT 转换完成:')
        print(f'  Node types: {list(x_dict.keys())}')
        for (k, v) in x_dict.items():
            print(f'  {k}.x.shape: {v.shape}')
        print(f'  Edge types: {list(edge_index_dict.keys())}')
        for (k, v) in edge_index_dict.items():
            print(f'  {k}: {v.shape[1]} edges')
        print(f'  (use_pathway={use_pathway})')
    return (x_dict, edge_index_dict)

def extract_node_indices(global_indices: torch.Tensor, node_counts: Dict[str, int], node_type: str) -> torch.Tensor:
    offsets = {'cell': 0, 'drug': node_counts['cell'], 'protein': node_counts['cell'] + node_counts['drug']}
    start = offsets[node_type]
    return global_indices - start