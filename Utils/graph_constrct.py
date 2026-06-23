import torch
from collections import OrderedDict
import pandas as pd
import numpy as np
import json
from torch_geometric.data import Data, HeteroData
from torch_geometric.sampler import NeighborSampler

def get_type_edge(num_cp, num_dp, num_pp, num_ee):
    dim = 2 * num_cp + 2 * num_dp + 2 * num_pp + num_ee
    type_mask = np.zeros(dim, dtype=int)
    type_mask[num_cp:2 * num_cp] = 1
    type_mask[2 * num_cp:2 * num_cp + num_dp] = 2
    type_mask[2 * num_cp + num_dp:2 * num_cp + 2 * num_dp] = 3
    type_mask[2 * num_cp + 2 * num_dp:2 * num_cp + 2 * num_dp + 2 * num_pp] = 4
    type_mask[2 * num_cp + 2 * num_dp + 2 * num_pp:2 * num_cp + 2 * num_dp + 2 * num_pp + num_ee] = 5
    return type_mask

def get_graph(dataset, node_dim=300):
    if dataset == 'DrugCombDB':
        drug_combinations_path = './Data/DrugCombDB/drug_combinations.csv'
        cell_protein_path = './Data/DrugCombDB/cell_protein.csv'
        drug_protein_path = './Data/DrugCombDB/drug_protein.csv'
        protein_protein_network_path = './Data/DrugCombDB/protein-protein_network.xlsx'
    elif dataset == 'OncologyScreen':
        drug_combinations_path = './Data/OncologyScreen/drug_combinations.csv'
        cell_protein_path = './Data/OncologyScreen/cell_protein.csv'
        drug_protein_path = './Data/OncologyScreen/drug_protein.csv'
        protein_protein_network_path = './Data/OncologyScreen/protein-protein_network.xlsx'
    drug_combination = pd.read_csv(drug_combinations_path)
    protein_protein = pd.read_excel(protein_protein_network_path)
    cell_protein = pd.read_csv(cell_protein_path)
    drug_protein = pd.read_csv(drug_protein_path)
    cell_node = list(OrderedDict.fromkeys(cell_protein['cell']))
    drug_node = list(OrderedDict.fromkeys(drug_protein['drug']))
    protein_node = list(OrderedDict.fromkeys(list(set(protein_protein['protein_a']) | set(protein_protein['protein_b']))))
    node_num_dict = {'drug': len(drug_node), 'cell': len(cell_node), 'protein': len(protein_node)}
    print(node_num_dict)
    entity_mapping = {cell_node[idx]: idx for idx in range(len(cell_node))}
    entity_mapping.update({drug_node[idx]: idx + len(cell_node) for idx in range(len(drug_node))})
    entity_mapping.update({protein_node[idx]: idx + len(cell_node) + len(drug_node) for idx in range(len(protein_node))})
    with open('mapdata.json', 'w') as f:
        json.dump(entity_mapping, f)
    (cell_protein['cell'], cell_protein['protein']) = (cell_protein['cell'].map(entity_mapping), cell_protein['protein'].map(entity_mapping))
    cell_protein = cell_protein[['cell', 'protein']]
    (drug_protein['drug'], drug_protein['protein']) = (drug_protein['drug'].map(entity_mapping), drug_protein['protein'].map(entity_mapping))
    drug_protein = drug_protein[['drug', 'protein']]
    protein_protein = protein_protein[protein_protein['protein_a'].isin(entity_mapping.keys()) & protein_protein['protein_b'].isin(entity_mapping.keys())]
    (protein_protein['protein_a'], protein_protein['protein_b']) = (protein_protein['protein_a'].map(entity_mapping), protein_protein['protein_b'].map(entity_mapping))
    protein_protein = protein_protein[['protein_a', 'protein_b']]
    src_parts = [cell_protein['cell'].values, cell_protein['protein'].values, drug_protein['drug'].values, drug_protein['protein'].values, protein_protein['protein_a'].values, protein_protein['protein_b'].values, list(entity_mapping.values())]
    dst_parts = [cell_protein['protein'].values, cell_protein['cell'].values, drug_protein['protein'].values, drug_protein['drug'].values, protein_protein['protein_b'].values, protein_protein['protein_a'].values, list(entity_mapping.values())]
    src_array = np.concatenate(src_parts)
    dst_array = np.concatenate(dst_parts)
    edge_index = torch.tensor([src_array, dst_array], dtype=torch.long)
    type_mask = get_type_edge(len(cell_protein), len(drug_protein), len(protein_protein), len(entity_mapping))
    edge_type = torch.tensor(type_mask, dtype=torch.long)
    torch.manual_seed(42)
    x = torch.randn(len(entity_mapping), node_dim)
    data = Data(x=x, edge_index=edge_index, edge_type=edge_type)
    (drug_combination['drug1_db'], drug_combination['drug2_db'], drug_combination['cell']) = (drug_combination['drug1_db'].map(entity_mapping), drug_combination['drug2_db'].map(entity_mapping), drug_combination['cell'].map(entity_mapping))
    original_synergy = drug_combination['synergy'].values.copy()
    drug_synergy_reg = np.column_stack([drug_combination[['drug1_db', 'drug2_db', 'cell']].values, original_synergy])
    synergy_mean = drug_synergy_reg[:, 3].mean()
    synergy_std = drug_synergy_reg[:, 3].std() + 1e-08
    drug_combination['synergy'] = np.where(drug_combination['synergy'] >= 0, 1, 0)
    drug_synergy = np.array(drug_combination[['drug1_db', 'drug2_db', 'cell', 'synergy']])
    num_pos = np.sum(drug_synergy[:, 3] == 1)
    print('drug_combination # pos_sample: {0}, # neg_sample: {1}, # all_sample: {2}'.format(num_pos, len(drug_synergy) - num_pos, len(drug_synergy)))
    node_counts = {'cell': len(cell_node), 'drug': len(drug_node), 'protein': len(protein_node)}
    return (data, entity_mapping, drug_synergy, node_counts, drug_synergy_reg, synergy_mean, synergy_std)