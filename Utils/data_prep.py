import pandas as pd
import numpy as np
from typing import List, Optional, Union, Dict
import warnings

def load_smiles_and_genes(entity_mapping, dataset='DrugCombDB'):
    smiles_dict = {}
    gene_matrix = None
    try:
        df_genes = pd.read_csv(f'./Data/{dataset}/Expression.csv', index_col=0)
        num_genes = df_genes.shape[1]
        num_cells = df_genes.shape[0]
        print(f'data_prep.py/load_smiles_and_genes: 细胞系的数量: {num_cells}, gene num: {num_genes}')
        gene_matrix = np.zeros((num_cells, 16383), dtype=np.float32)
        cells = df_genes.index.tolist()
        for cell in cells:
            gene_matrix[entity_mapping[cell]] = df_genes.loc[cell].values.astype(np.float32)
        print(f'Loaded gene matrix shape: {gene_matrix.shape}')
    except Exception as e:
        print(f'Error loading Gene Expression: {e}')
    try:
        df_smiles = pd.read_csv(f'./Data/{dataset}/drugsmiles.csv')
        smiles_dict = {entity_mapping[row['DBname']]: row['Smiles'] for (_, row) in df_smiles.iterrows() if row['DBname'] in entity_mapping}
        print(f'Loaded {len(smiles_dict)} drug SMILES.')
    except Exception as e:
        print(f'Error loading SMILES: {e}')
    print('smiles_dict len: ', len(smiles_dict))
    return (smiles_dict, gene_matrix)

def select_highly_variable_genes(gene_matrix, top_k=1000, fit_indices=None):
    import numpy as np
    if fit_indices is None:
        fit_indices = list(range(gene_matrix.shape[0]))
    gene_fit = gene_matrix[fit_indices]
    gene_var = np.var(gene_fit, axis=0)
    top_gene_indices = np.argsort(gene_var)[-top_k:]
    top_gene_indices = np.sort(top_gene_indices)
    return gene_matrix[:, top_gene_indices]

def parse_gmt(gmt_file: str) -> dict:
    hallmark_dict = {}
    with open(gmt_file, 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            name = parts[0]
            genes = parts[2:]
            hallmark_dict[name] = genes
    return hallmark_dict

def parse_ccle_columns(expr_df: pd.DataFrame) -> dict:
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

def load_sample_info(sample_info_file: str, name_col: Optional[str]=None) -> dict:
    df = pd.read_csv(sample_info_file)
    if name_col is None:
        possible_names = ['stripped_cell_line_name', 'cell_line_name', 'CCLE_Name', 'Name']
        for col in possible_names:
            if col in df.columns:
                name_col = col
                break
        if name_col is None:
            raise ValueError('无法自动检测细胞系名称列，请手动指定 name_col 参数。')
    if 'DepMap_ID' not in df.columns:
        raise ValueError("样本信息文件中缺少 'DepMap_ID' 列。")
    mapping = {}
    for (_, row) in df.iterrows():
        cell_name = str(row[name_col]).strip()
        depmap_id = str(row['DepMap_ID']).strip()
        mapping[cell_name] = depmap_id
    return mapping

def compute_hallmark_activity(cell_lines: List[str], expr_df: pd.DataFrame, sample_info_df: pd.DataFrame, hallmark_gmt_file: str, output_file: Optional[str]=None, train_ids: Optional[List[str]]=None, standardize: bool=True, name_col: Optional[str]=None, min_genes_ratio: float=0.5) -> pd.DataFrame:
    if name_col is None:
        possible_names = ['stripped_cell_line_name', 'cell_line_name', 'CCLE_Name', 'Name']
        for col in possible_names:
            if col in sample_info_df.columns:
                name_col = col
                break
        if name_col is None:
            raise ValueError('无法自动检测细胞系名称列，请手动指定 name_col 参数。')
    if 'DepMap_ID' not in sample_info_df.columns:
        raise ValueError("样本信息文件中缺少 'DepMap_ID' 列。")
    name_to_depmap = {}
    for (_, row) in sample_info_df.iterrows():
        cell_name = str(row[name_col]).strip()
        depmap_id = str(row['DepMap_ID']).strip()
        name_to_depmap[cell_name] = depmap_id
    depmap_ids = []
    missing = []
    for cl in cell_lines:
        if cl in name_to_depmap:
            depmap_ids.append(name_to_depmap[cl])
        else:
            cl_clean = cl.replace('-', '').upper()
            found = False
            for (name, depid) in name_to_depmap.items():
                if name.replace('-', '').upper() == cl_clean:
                    depmap_ids.append(depid)
                    found = True
                    break
            if not found:
                missing.append(cl)
    if missing:
        warnings.warn(f'以下细胞系未找到对应的 DepMap_ID: {missing}')
    if not depmap_ids:
        raise ValueError('没有找到任何有效细胞系，请检查细胞系名称或样本信息文件。')
    expr_df.index = expr_df.index.astype(str)
    available_ids = [did for did in depmap_ids if did in expr_df.index]
    if len(available_ids) < len(depmap_ids):
        missing_ids = set(depmap_ids) - set(available_ids)
        warnings.warn(f'以下 DepMap_ID 在表达矩阵中不存在: {missing_ids}')
    if not available_ids:
        raise ValueError('表达矩阵中没有找到任何匹配的细胞系。')
    expr_sub = expr_df.loc[available_ids].copy()
    id_to_original_idx = {did: i for (i, did) in enumerate(depmap_ids) if did in available_ids}
    expr_sub = expr_sub.reindex(sorted(id_to_original_idx, key=lambda x: id_to_original_idx[x]))
    original_cell_lines = [cell_lines[i] for i in range(len(cell_lines)) if cell_lines[i] not in missing]
    expr_sub.index = original_cell_lines
    (symbol_to_col, entrez_to_col) = parse_ccle_columns(expr_sub)
    hallmark_genes = parse_gmt(hallmark_gmt_file)
    if standardize:
        if train_ids is not None:
            train_expr = expr_df.loc[[did for did in train_ids if did in expr_df.index]]
            if train_expr.empty:
                warnings.warn('训练集 ID 在表达矩阵中不存在，将跳过标准化。')
                standardize = False
            else:
                common_cols = list(set(train_expr.columns) & set(expr_sub.columns))
                train_expr = train_expr[common_cols]
                expr_sub = expr_sub[common_cols]
                from sklearn.preprocessing import StandardScaler
                scaler = StandardScaler()
                scaler.fit(train_expr.values)
                expr_sub_scaled = scaler.transform(expr_sub.values)
                expr_sub = pd.DataFrame(expr_sub_scaled, index=expr_sub.index, columns=expr_sub.columns)
        else:
            warnings.warn('未提供训练集 ID，将使用所有细胞系进行基因标准化，可能导致数据泄露。')
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            expr_sub_scaled = scaler.fit_transform(expr_sub.values)
            expr_sub = pd.DataFrame(expr_sub_scaled, index=expr_sub.index, columns=expr_sub.columns)
    activity_data = []
    for (hallmark_name, genes) in hallmark_genes.items():
        present_cols = []
        for gene in genes:
            if gene in symbol_to_col and symbol_to_col[gene] in expr_sub.columns:
                present_cols.append(symbol_to_col[gene])
        if not present_cols:
            activity_data.append(np.nan)
            continue
        ratio = len(present_cols) / len(genes)
        if ratio < min_genes_ratio:
            warnings.warn(f'{hallmark_name} 可用基因比例 {ratio:.2f} 低于阈值 {min_genes_ratio}，设为 NaN')
            activity_data.append(np.nan)
            continue
        activity = expr_sub[present_cols].mean(axis=1)
        activity_data.append(activity)
    activity_df = pd.DataFrame(activity_data).T
    activity_df.columns = list(hallmark_genes.keys())
    activity_df.index = expr_sub.index
    if output_file:
        activity_df.to_csv(output_file)
        print(f'结果已保存至 {output_file}')
    return activity_df

def get_train_depmap_ids(synergy_train, cell_name_to_idx, name_to_depmap):
    cell_indices = np.unique(synergy_train[:, 2]).astype(int)
    idx_to_name = {idx: name for (name, idx) in cell_name_to_idx.items()}
    cell_names = [idx_to_name[idx] for idx in cell_indices if idx in idx_to_name]
    depmap_ids = [name_to_depmap[name] for name in cell_names if name in name_to_depmap]
    return depmap_ids