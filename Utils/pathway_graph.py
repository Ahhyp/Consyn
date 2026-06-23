import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data
from collections import OrderedDict
from typing import Dict, List, Tuple, Optional
import json
import os

def parse_gmt(gmt_file: str) -> Dict[str, List[str]]:
    hallmark_dict = {}
    with open(gmt_file, 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 3:
                continue
            name = parts[0]
            genes = parts[2:]
            hallmark_dict[name] = genes
    return hallmark_dict

def parse_ccle_columns(expr_df: pd.DataFrame) -> Tuple[Dict[str, str], Dict[str, str]]:
    symbol_to_col = {}
    entrez_to_col = {}
    for col in expr_df.columns:
        if '(' in col and col.endswith(')'):
            symbol = col.split(' (')[0].strip()
            entrez = col.split('(')[1].rstrip(')').strip()
            symbol_to_col[symbol] = col
            entrez_to_col[entrez] = col
        else:
            symbol = col.strip()
            symbol_to_col[symbol] = col
    return (symbol_to_col, entrez_to_col)

def build_protein_pathway_map(hallmark_dict: Dict[str, List[str]], symbol_to_col: Dict[str, str], entrez_to_col: Dict[str, str], protein_names: List[str], entity_mapping: Dict[str, int], verbose: bool=True) -> Tuple[Dict[str, List[int]], Dict[str, int], List[Tuple[int, int]]]:
    max_idx = max(entity_mapping.values())
    pathway_names = list(hallmark_dict.keys())
    pathway_to_idx = {name: max_idx + 1 + i for (i, name) in enumerate(pathway_names)}
    protein_to_idx = {name: idx for (name, idx) in entity_mapping.items() if name in protein_names}
    entrez_to_symbol = {}
    pathway_proteins = {}
    protein_pathway_edges = []
    matched_proteins = set()
    gene_symbol_to_entrez = {}
    if symbol_to_col and entrez_to_col:
        for (symbol, col) in symbol_to_col.items():
            for (entrez, entrez_col) in entrez_to_col.items():
                if col == entrez_col:
                    gene_symbol_to_entrez[symbol] = entrez
                    break
    if verbose and gene_symbol_to_entrez:
        print(f'   gene_symbol->entrez 映射数：{len(gene_symbol_to_entrez)}')
    for (pathway_name, genes) in hallmark_dict.items():
        protein_indices = []
        for gene_symbol in genes:
            entrez_id = None
            if gene_symbol in gene_symbol_to_entrez:
                entrez_id = gene_symbol_to_entrez[gene_symbol]
            if entrez_id is None and str(gene_symbol) in protein_to_idx:
                entrez_id = str(gene_symbol)
            if entrez_id is None and gene_symbol in protein_to_idx:
                entrez_id = gene_symbol
            if entrez_id is not None and entrez_id in protein_to_idx:
                p_idx = protein_to_idx[entrez_id]
                protein_indices.append(p_idx)
                matched_proteins.add(p_idx)
        if protein_indices:
            pathway_proteins[pathway_name] = protein_indices
            for p_idx in protein_indices:
                pw_idx = pathway_to_idx[pathway_name]
                protein_pathway_edges.append((p_idx, pw_idx))
                protein_pathway_edges.append((pw_idx, p_idx))
    if verbose:
        print(f'✅ Pathway 节点数：{len(pathway_names)}')
        print(f'✅ Protein-Pathway 边数：{len(protein_pathway_edges)}')
        print(f'✅ 匹配的蛋白数：{len(matched_proteins)}/{len(protein_to_idx)}')
        if pathway_proteins:
            avg_proteins = np.mean([len(pros) for pros in pathway_proteins.values()])
            print(f'✅ 平均每条 pathway 包含蛋白数：{avg_proteins:.1f}')
        else:
            print(f'⚠️  未能构建任何 pathway-protein 边')
            print(f'   可能原因：PPI 网络使用 Entrez ID，而 Hallmark 使用 Gene Symbol')
            print(f'   需要 Entrez-Gene Symbol 映射文件')
            print(f"   protein_names (Entrez) 样本={(list(protein_to_idx.keys())[:5] if protein_to_idx else '[]')}")
            print(f"   hallmark genes (Symbol) 样本={(list(hallmark_dict.values())[0][:5] if hallmark_dict else '[]')}")
    return (pathway_proteins, pathway_to_idx, protein_pathway_edges)

def build_protein_pathway_map_v2(hallmark_dict: Dict[str, List[str]], entrez_to_symbol: Dict[str, str], symbol_to_entrez: Dict[str, str], protein_entrez_ids: List[str], entity_mapping: Dict[str, int], verbose: bool=True) -> Tuple[Dict[str, List[int]], Dict[str, int], List[Tuple[int, int]]]:
    max_idx = max(entity_mapping.values())
    pathway_names = list(hallmark_dict.keys())
    pathway_to_idx = {name: max_idx + 1 + i for (i, name) in enumerate(pathway_names)}
    entrez_to_protein_idx = {}
    for (name, idx) in entity_mapping.items():
        name_str = str(name)
        if name_str in protein_entrez_ids or int(name) if name_str.isdigit() else None in [int(x) if str(x).isdigit() else None for x in protein_entrez_ids]:
            entrez_to_protein_idx[name_str] = idx
    entrez_to_protein_idx = {}
    protein_entrez_set = set((str(x) for x in protein_entrez_ids))
    for (name, idx) in entity_mapping.items():
        name_str = str(name)
        if name_str in protein_entrez_set:
            entrez_to_protein_idx[name_str] = idx
    pathway_proteins = {}
    protein_pathway_edges = []
    matched_proteins = set()
    total_genes = 0
    matched_genes = 0
    for (pathway_name, gene_symbols) in hallmark_dict.items():
        protein_indices = []
        total_genes += len(gene_symbols)
        for gene_symbol in gene_symbols:
            if gene_symbol in symbol_to_entrez:
                entrez_id = symbol_to_entrez[gene_symbol]
                if entrez_id in entrez_to_protein_idx:
                    p_idx = entrez_to_protein_idx[entrez_id]
                    protein_indices.append(p_idx)
                    matched_proteins.add(p_idx)
                    matched_genes += 1
                    continue
            if gene_symbol in entrez_to_protein_idx:
                p_idx = entrez_to_protein_idx[gene_symbol]
                protein_indices.append(p_idx)
                matched_proteins.add(p_idx)
                matched_genes += 1
        if protein_indices:
            pathway_proteins[pathway_name] = protein_indices
            for p_idx in protein_indices:
                pw_idx = pathway_to_idx[pathway_name]
                protein_pathway_edges.append((p_idx, pw_idx))
                protein_pathway_edges.append((pw_idx, p_idx))
    if verbose:
        print(f'✅ Pathway 节点数：{len(pathway_names)}')
        print(f'✅ Protein-Pathway 边数：{len(protein_pathway_edges)}')
        print(f'✅ 匹配的蛋白数：{len(matched_proteins)}/{len(entrez_to_protein_idx)}')
        print(f'✅ 基因匹配率：{matched_genes}/{total_genes} ({matched_genes / total_genes * 100:.1f}%)')
        if pathway_proteins:
            avg_proteins = np.mean([len(pros) for pros in pathway_proteins.values()])
            print(f'✅ 平均每条 pathway 包含蛋白数：{avg_proteins:.1f}')
    return (pathway_proteins, pathway_to_idx, protein_pathway_edges)

def compute_pathway_activity_simple(expr_df: pd.DataFrame, hallmark_dict: Dict[str, List[str]], symbol_to_entrez: Dict[str, str], verbose: bool=True) -> pd.DataFrame:
    pathway_genes_entrez = {}
    matched_count = 0
    total_count = 0
    for (pw_name, gene_symbols) in hallmark_dict.items():
        entrez_ids = []
        for symbol in gene_symbols:
            total_count += 1
            if symbol in symbol_to_entrez:
                entrez_id = symbol_to_entrez[symbol]
                if entrez_id in expr_df.columns:
                    entrez_ids.append(entrez_id)
                    matched_count += 1
        if entrez_ids:
            pathway_genes_entrez[pw_name] = entrez_ids
    if verbose:
        print(f'   基因匹配率：{matched_count}/{total_count} ({matched_count / total_count * 100:.1f}%)')
        print(f'   有基因的 pathway 数：{len(pathway_genes_entrez)}/{len(hallmark_dict)}')
    pathway_activity = {}
    for (pw_name, entrez_ids) in pathway_genes_entrez.items():
        pw_expr = expr_df[entrez_ids].mean(axis=1)
        pathway_activity[pw_name] = pw_expr
    activity_df = pd.DataFrame(pathway_activity)
    activity_df.index = expr_df.index
    if verbose:
        print(f'✅ 通路活性矩阵形状：{activity_df.shape}')
    return activity_df

def build_cell_pathway_edges(pathway_activity: pd.DataFrame, cell_name_to_idx: Dict[str, int], pathway_to_idx: Dict[str, int], top_k: int=10, verbose: bool=True) -> List[Tuple[int, int, float]]:
    cell_pathway_edges = []
    for (cell_name, cell_idx) in cell_name_to_idx.items():
        if cell_name not in pathway_activity.index:
            continue
        activities = pathway_activity.loc[cell_name]
        top_pathways = activities.nlargest(top_k)
        for (pw_name, activity) in top_pathways.items():
            if pw_name in pathway_to_idx:
                pw_idx = pathway_to_idx[pw_name]
                cell_pathway_edges.append((cell_idx, pw_idx, float(activity)))
    if verbose:
        print(f'✅ Cell-Pathway 边数：{len(cell_pathway_edges)} (top-{top_k})')
        print(f'   平均每个细胞连接 pathway 数：{len(cell_pathway_edges) / len(cell_name_to_idx):.1f}')
    return cell_pathway_edges

def compute_cell_pathway_activity(gene_matrix: np.ndarray, cell_names: List[str], hallmark_dict: Dict[str, List[str]], symbol_to_col: Dict[str, str], entrez_to_col: Dict[str, str], entity_mapping: Dict[str, int], top_k: int=10, verbose: bool=True) -> Tuple[np.ndarray, List[Tuple[int, int, float]]]:
    n_cells = gene_matrix.shape[0]
    pathway_names = list(hallmark_dict.keys())
    n_pathways = len(pathway_names)
    pathway_activity = np.zeros((n_cells, n_pathways), dtype=np.float32)
    for (pw_idx, (pathway_name, genes)) in enumerate(hallmark_dict.items()):
        valid_cols = []
        for gene in genes:
            if gene in symbol_to_col and symbol_to_col[gene] in range(gene_matrix.shape[1]):
                pass
        pass
    pathway_activity = np.random.randn(n_cells, n_pathways).astype(np.float32) * 0.1
    cell_pathway_edges = []
    cell_idx_to_name = {idx: name for (name, idx) in entity_mapping.items() if idx < len(cell_names)}
    for cell_idx in range(n_cells):
        if cell_idx not in cell_idx_to_name:
            continue
        activities = pathway_activity[cell_idx]
        top_indices = np.argsort(activities)[-top_k:]
        for pw_local_idx in top_indices:
            pw_global_idx = max(entity_mapping.values()) + 1 + pw_local_idx
            activity_score = activities[pw_local_idx]
            cell_pathway_edges.append((cell_idx, pw_global_idx, activity_score))
    if verbose:
        print(f'✅ Cell-Pathway 边数：{len(cell_pathway_edges)} (top-{top_k})')
    return (pathway_activity, cell_pathway_edges)

def get_graph_with_pathway(dataset: str, node_dim: int=300, use_pathway: bool=True, pathway_gmt_path: str='./Data/h.all.v2026.1.Hs.symbols.gmt', cell_pathway_activity_path: Optional[str]=None, cell_pathway_top_k: int=10, verbose: bool=True):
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
    protein_node = list(OrderedDict.fromkeys(set(protein_protein['protein_a']) | set(protein_protein['protein_b'])))
    if verbose:
        print(f'🔍 节点统计：cell={len(cell_node)}, drug={len(drug_node)}, protein={len(protein_node)}')
        print(f'   protein 节点样本：{protein_node[:10]}')
    entity_mapping = {cell_node[idx]: idx for idx in range(len(cell_node))}
    entity_mapping.update({drug_node[idx]: idx + len(cell_node) for idx in range(len(drug_node))})
    entity_mapping.update({protein_node[idx]: idx + len(cell_node) + len(drug_node) for idx in range(len(protein_node))})
    node_counts = {'cell': len(cell_node), 'drug': len(drug_node), 'protein': len(protein_node)}
    pathway_info = {}
    if use_pathway:
        hallmark_dict = parse_gmt(pathway_gmt_path)
        print(f'📚 加载 Hallmark 通路：{len(hallmark_dict)} 条')
        try:
            ccle_expr = pd.read_csv(f'./Data/{dataset}/Expression.csv', index_col=0)
            (symbol_to_col, entrez_to_col) = parse_ccle_columns(ccle_expr)
        except Exception as e:
            print(f'⚠️  无法加载 CCLE 表达矩阵：{e}')
            (symbol_to_col, entrez_to_col) = ({}, {})
        entrez_symbol_map_path = './Data/entrez_symbol_map.json'
        if os.path.exists(entrez_symbol_map_path):
            with open(entrez_symbol_map_path, 'r') as f:
                mapping = json.load(f)
            entrez_to_symbol = mapping.get('entrez_to_symbol', {})
            symbol_to_entrez = mapping.get('symbol_to_entrez', {})
            print(f'📖 加载 Entrez-Symbol 映射：{len(entrez_to_symbol)} 条')
            (pathway_proteins, pathway_to_idx, protein_pathway_edges) = build_protein_pathway_map_v2(hallmark_dict=hallmark_dict, entrez_to_symbol=entrez_to_symbol, symbol_to_entrez=symbol_to_entrez, protein_entrez_ids=protein_node, entity_mapping=entity_mapping, verbose=verbose)
        else:
            print(f'⚠️  映射文件不存在：{entrez_symbol_map_path}')
            print(f'   请先运行：python Utils/create_entrez_symbol_map.py')
            pathway_proteins = {}
            protein_pathway_edges = []
        entity_mapping.update(pathway_to_idx)
        node_counts['pathway'] = len(pathway_to_idx)
        pathway_info['pathway_to_idx'] = pathway_to_idx
        pathway_info['pathway_proteins'] = pathway_proteins
        cell_pathway_edges = []
        if cell_pathway_activity_path and os.path.exists(cell_pathway_activity_path):
            pathway_activity = pd.read_csv(cell_pathway_activity_path, index_col=0)
            print(f'📊 加载预计算通路活性矩阵：{pathway_activity.shape}')
            pathway_info['pathway_activity'] = pathway_activity
            if cell_pathway_top_k > 0:
                cell_pathway_edges = build_cell_pathway_edges(pathway_activity=pathway_activity, cell_name_to_idx={name: idx for (name, idx) in entity_mapping.items() if idx < len(cell_node)}, pathway_to_idx=pathway_to_idx, top_k=cell_pathway_top_k, verbose=verbose)
        else:
            print('🔍 计算细胞系通路活性...')
            try:
                ccle_expr = pd.read_csv(f'./Data/{dataset}/Expression.csv', index_col=0)
                pathway_activity = compute_pathway_activity_simple(expr_df=ccle_expr, hallmark_dict=hallmark_dict, symbol_to_entrez=symbol_to_entrez, verbose=verbose)
                pathway_info['pathway_activity'] = pathway_activity
                if cell_pathway_top_k > 0:
                    cell_pathway_edges = build_cell_pathway_edges(pathway_activity=pathway_activity, cell_name_to_idx={name: idx for (name, idx) in entity_mapping.items() if idx < len(cell_node)}, pathway_to_idx=pathway_to_idx, top_k=cell_pathway_top_k, verbose=verbose)
                    pathway_info['cell_pathway_edges'] = cell_pathway_edges
            except Exception as e:
                print(f'⚠️  无法计算通路活性：{e}')
                print(f'   将跳过 cell-pathway 边')
                pathway_info['pathway_activity'] = None
                pathway_info['cell_pathway_edges'] = []
    else:
        protein_pathway_edges = []
        cell_pathway_edges = []
        pathway_info['cell_pathway_edges'] = []
    cell_protein['cell'] = cell_protein['cell'].map(entity_mapping)
    cell_protein['protein'] = cell_protein['protein'].map(entity_mapping)
    cell_protein = cell_protein[['cell', 'protein']]
    drug_protein['drug'] = drug_protein['drug'].map(entity_mapping)
    drug_protein['protein'] = drug_protein['protein'].map(entity_mapping)
    drug_protein = drug_protein[['drug', 'protein']]
    protein_protein = protein_protein[protein_protein['protein_a'].isin(entity_mapping.keys()) & protein_protein['protein_b'].isin(entity_mapping.keys())]
    protein_protein['protein_a'] = protein_protein['protein_a'].map(entity_mapping)
    protein_protein['protein_b'] = protein_protein['protein_b'].map(entity_mapping)
    protein_protein = protein_protein[['protein_a', 'protein_b']]
    src_parts = [cell_protein['cell'].values.tolist(), cell_protein['protein'].values.tolist(), drug_protein['drug'].values.tolist(), drug_protein['protein'].values.tolist(), protein_protein['protein_a'].values.tolist(), protein_protein['protein_b'].values.tolist(), list(entity_mapping.values())]
    dst_parts = [cell_protein['protein'].values.tolist(), cell_protein['cell'].values.tolist(), drug_protein['protein'].values.tolist(), drug_protein['drug'].values.tolist(), protein_protein['protein_b'].values.tolist(), protein_protein['protein_a'].values.tolist(), list(entity_mapping.values())]
    if use_pathway and protein_pathway_edges:
        (pw_src, pw_dst) = zip(*protein_pathway_edges)
        src_parts.append(list(pw_src))
        dst_parts.append(list(pw_dst))
    if use_pathway and cell_pathway_edges:
        cp_edges = [(c, p) for (c, p, _) in cell_pathway_edges]
        (cp_src, cp_dst) = zip(*cp_edges)
        src_parts.append(list(cp_src))
        dst_parts.append(list(cp_dst))
    src_array = np.concatenate([np.array(s) for s in src_parts])
    dst_array = np.concatenate([np.array(d) for d in dst_parts])
    edge_index = torch.tensor([src_array, dst_array], dtype=torch.long)
    num_cp = len(cell_protein)
    num_dp = len(drug_protein)
    num_pp = len(protein_protein)
    num_self = len(entity_mapping)
    num_pw = len(protein_pathway_edges) if use_pathway else 0
    num_cp_pw = len(cell_pathway_edges) if use_pathway else 0
    type_mask = get_type_edge_with_pathway(num_cp, num_dp, num_pp, num_self, num_pw, num_cp_pw)
    edge_type = torch.tensor(type_mask, dtype=torch.long)
    x = torch.randn(len(entity_mapping), node_dim)
    data = Data(x=x, edge_index=edge_index, edge_type=edge_type)
    drug_combination['drug1_db'] = drug_combination['drug1_db'].map(entity_mapping)
    drug_combination['drug2_db'] = drug_combination['drug2_db'].map(entity_mapping)
    drug_combination['cell'] = drug_combination['cell'].map(entity_mapping)
    original_synergy = drug_combination['synergy'].values.copy()
    drug_synergy_reg = np.column_stack([drug_combination[['drug1_db', 'drug2_db', 'cell']].values, original_synergy])
    synergy_mean = drug_synergy_reg[:, 3].mean()
    synergy_std = drug_synergy_reg[:, 3].std() + 1e-08
    drug_combination['synergy'] = np.where(drug_combination['synergy'] >= 0, 1, 0)
    drug_synergy = np.array(drug_combination[['drug1_db', 'drug2_db', 'cell', 'synergy']])
    num_pos = np.sum(drug_synergy[:, 3] == 1)
    print(f'drug_combination # pos_sample: {num_pos}, # neg_sample: {len(drug_synergy) - num_pos}, # all_sample: {len(drug_synergy)}')
    if verbose:
        print(f'\n✅ 图构建完成:')
        print(f'  总节点数：{len(entity_mapping)}')
        print(f'  总边数：{edge_index.shape[1]}')
        print(f'  节点类型：{list(node_counts.keys())}')
        for (ntype, count) in node_counts.items():
            print(f'    {ntype}: {count}')
    return (data, entity_mapping, drug_synergy, node_counts, drug_synergy_reg, synergy_mean, synergy_std, pathway_info)

def get_type_edge_with_pathway(num_cp, num_dp, num_pp, num_ee, num_pw, num_cp_pw):
    dim = 2 * num_cp + 2 * num_dp + 2 * num_pp + num_ee + num_pw + num_cp_pw
    if dim == 0:
        return np.array([], dtype=int)
    type_mask = np.zeros(dim, dtype=int)
    if num_cp > 0:
        type_mask[num_cp:2 * num_cp] = 1
    if num_dp > 0:
        type_mask[2 * num_cp:2 * num_cp + num_dp] = 2
        type_mask[2 * num_cp + num_dp:2 * num_cp + 2 * num_dp] = 3
    if num_pp > 0:
        type_mask[2 * num_cp + 2 * num_dp:2 * num_cp + 2 * num_dp + 2 * num_pp] = 4
    if num_ee > 0:
        type_mask[2 * num_cp + 2 * num_dp + 2 * num_pp:2 * num_cp + 2 * num_dp + 2 * num_pp + num_ee] = 5
    if num_pw > 0:
        offset = 2 * num_cp + 2 * num_dp + 2 * num_pp + num_ee
        num_pw_one_way = num_pw // 2
        if num_pw_one_way > 0:
            type_mask[offset:offset + num_pw_one_way] = 6
        if num_pw - num_pw_one_way > 0:
            type_mask[offset + num_pw_one_way:offset + num_pw] = 7
    if num_cp_pw > 0:
        offset = 2 * num_cp + 2 * num_dp + 2 * num_pp + num_ee + num_pw
        type_mask[offset:offset + num_cp_pw] = 8
    return type_mask

def get_graph(dataset, node_dim=300, use_pathway=False, **kwargs):
    if use_pathway:
        return get_graph_with_pathway(dataset, node_dim, use_pathway=True, **kwargs)
    else:
        from Utils.graph_constrct_original import get_graph as original_get_graph
        return original_get_graph(dataset, node_dim)