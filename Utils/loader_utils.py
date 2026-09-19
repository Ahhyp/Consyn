import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import random
from typing import Optional, Dict, Any
try:
    from transformers import AutoTokenizer
    CHEM_TOKENIZER = AutoTokenizer.from_pretrained('./chemberta_local')
except:
    print('Warning: ChemBERTa not found. Only precomputed embedding mode will work.')
    CHEM_TOKENIZER = None
_PRECOMPUTED_EMB_CACHE: Dict[str, Dict[int, torch.Tensor]] = {}

class ConfSynDataset(Dataset):

    def __init__(self, combo_data: np.ndarray, labels: np.ndarray, smiles_dict: Dict[int, str], gene_expr_matrix: np.ndarray, max_len: int=512, precomputed_emb: Optional[Dict[int, torch.Tensor]]=None, proj_dim: int=256, reg_scores: Optional[np.ndarray]=None, reg_mean: Optional[float]=None, reg_std: Optional[float]=None, pathway_activity_matrix: Optional[np.ndarray]=None, shuffle_cell: bool=False, shuffle_seed: Optional[int]=None):
        self.combo_data = combo_data
        self.labels = labels
        self.smiles_dict = smiles_dict
        self.max_len = max_len
        self.proj_dim = proj_dim
        self.reg_scores = reg_scores
        self.reg_mean = reg_mean
        self.reg_std = reg_std
        self.shuffle_cell = shuffle_cell
        if isinstance(gene_expr_matrix, np.ndarray):
            gene_tensor = torch.from_numpy(gene_expr_matrix).float().share_memory_()
        else:
            gene_tensor = gene_expr_matrix
        self.gene_tensor = gene_tensor
        if pathway_activity_matrix is not None:
            if isinstance(pathway_activity_matrix, np.ndarray):
                pathway_tensor = torch.from_numpy(pathway_activity_matrix).float().share_memory_()
            else:
                pathway_tensor = pathway_activity_matrix
            self.pathway_tensor = pathway_tensor
        else:
            self.pathway_tensor = None
        self.cell_shuffle_map = None
        if self.shuffle_cell:
            num_cells = self.gene_tensor.shape[0]
            if shuffle_seed is not None:
                rng = np.random.RandomState(shuffle_seed)
            else:
                rng = np.random.RandomState()
            shuffled_indices = rng.permutation(num_cells)
            self.cell_shuffle_map = shuffled_indices
            print(f'🔀 Shuffle Cell 已启用：训练集细胞特征将随机错配 (seed={shuffle_seed})')
        self.precomputed_emb = precomputed_emb
        if self.precomputed_emb is not None:
            self.drug_token_cache = None
        else:
            if CHEM_TOKENIZER is None:
                raise RuntimeError('ChemBERTa tokenizer not available, cannot use real-time encoding.')
            print('🔤 Pre-tokenizing drugs (real-time encoding mode)...')
            self.drug_token_cache = {}
            unique_drugs = np.unique(combo_data[:, :2])
            for d_idx in unique_drugs:
                smiles = self.smiles_dict.get(int(d_idx), '')
                if smiles:
                    encoded = CHEM_TOKENIZER(smiles, return_tensors='pt', padding='max_length', truncation=True, max_length=self.max_len)
                    self.drug_token_cache[int(d_idx)] = {'input_ids': encoded['input_ids'].squeeze(0), 'attention_mask': encoded['attention_mask'].squeeze(0)}
                else:
                    self.drug_token_cache[int(d_idx)] = {'input_ids': torch.zeros(self.max_len, dtype=torch.long), 'attention_mask': torch.zeros(self.max_len, dtype=torch.long)}
            print(f'   ✓ Pre-tokenized {len(self.drug_token_cache)} drugs')

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        original_idx = index
        (d1_idx, d2_idx, c_idx) = map(int, self.combo_data[original_idx])
        label = self.labels[original_idx]
        reg_score = self.reg_scores[original_idx] if self.reg_scores is not None else None
        if self.shuffle_cell and self.cell_shuffle_map is not None:
            c_idx_actual = self.cell_shuffle_map[c_idx]
        else:
            c_idx_actual = c_idx
        cline_feat = self.gene_tensor[c_idx_actual]
        if self.pathway_tensor is not None:
            pathway_feat = self.pathway_tensor[c_idx_actual]
        else:
            pathway_feat = None
        if self.precomputed_emb is not None:
            emb1 = self.precomputed_emb.get(d1_idx, torch.zeros(self.proj_dim))
            emb2 = self.precomputed_emb.get(d2_idx, torch.zeros(self.proj_dim))
            item = {'drug1_emb': emb1, 'drug2_emb': emb2, 'cline_feat': cline_feat, 'pathway_feat': pathway_feat, 'graph_index': torch.LongTensor([d1_idx, d2_idx, c_idx]), 'label': torch.LongTensor([int(label)])}
        else:
            d1_tokens = self.drug_token_cache[d1_idx]
            d2_tokens = self.drug_token_cache[d2_idx]
            item = {'drug1_ids': d1_tokens['input_ids'], 'drug1_mask': d1_tokens['attention_mask'], 'drug2_ids': d2_tokens['input_ids'], 'drug2_mask': d2_tokens['attention_mask'], 'cline_feat': cline_feat, 'pathway_feat': pathway_feat, 'graph_index': torch.LongTensor([d1_idx, d2_idx, c_idx]), 'label': torch.LongTensor([int(label)])}
        if reg_score is not None:
            if self.reg_mean is not None and self.reg_std is not None:
                reg_score = (reg_score - self.reg_mean) / self.reg_std
            item['synergy_scores'] = torch.FloatTensor([reg_score])
        return item

def collate_fn(batch: list) -> Dict[str, torch.Tensor]:
    use_precomputed = 'drug1_emb' in batch[0]
    if use_precomputed:
        result = {'drug1_emb': torch.stack([s['drug1_emb'] for s in batch]), 'drug2_emb': torch.stack([s['drug2_emb'] for s in batch]), 'cline_features': torch.stack([s['cline_feat'] for s in batch]), 'graph_index': torch.stack([s['graph_index'] for s in batch]), 'labels': torch.cat([s['label'] for s in batch], dim=0)}
    else:
        result = {'drug1_ids': torch.stack([s['drug1_ids'] for s in batch]), 'drug1_mask': torch.stack([s['drug1_mask'] for s in batch]), 'drug2_ids': torch.stack([s['drug2_ids'] for s in batch]), 'drug2_mask': torch.stack([s['drug2_mask'] for s in batch]), 'cline_features': torch.stack([s['cline_feat'] for s in batch]), 'graph_index': torch.stack([s['graph_index'] for s in batch]), 'labels': torch.cat([s['label'] for s in batch], dim=0)}
    if 'pathway_feat' in batch[0] and batch[0]['pathway_feat'] is not None:
        result['pathway_features'] = torch.stack([s['pathway_feat'] for s in batch])
    if 'synergy_scores' in batch[0]:
        result['synergy_scores'] = torch.stack([s['synergy_scores'] for s in batch])
    return result

def _seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def define_dataloader(synergy_data: np.ndarray, smiles_dict: Dict[int, str], gene_matrix: np.ndarray, batch_size: int=64, shuffle: bool=False, device: str='cuda:0', precomputed_emb_path: Optional[str]=None, proj_dim: int=256, reg_scores: Optional[np.ndarray]=None, reg_mean: Optional[float]=None, reg_std: Optional[float]=None, num_workers: Optional[int]=None, pathway_activity_matrix: Optional[np.ndarray]=None, shuffle_cell: bool=False, shuffle_cell_seed: int=42, generator_seed: Optional[int]=None):
    if num_workers is None:
        num_workers = int(os.environ.get('DEFAULT_NUM_WORKERS', 4))
    precomputed_emb = None
    if precomputed_emb_path:
        if precomputed_emb_path in _PRECOMPUTED_EMB_CACHE:
            precomputed_emb = _PRECOMPUTED_EMB_CACHE[precomputed_emb_path]
        elif os.path.exists(precomputed_emb_path):
            print(f'📦 Loading precomputed embeddings: {precomputed_emb_path}')
            precomputed_emb = torch.load(precomputed_emb_path, map_location='cpu')
            _PRECOMPUTED_EMB_CACHE[precomputed_emb_path] = precomputed_emb
        else:
            print(f'⚠️  Precomputed file not found: {precomputed_emb_path}')
    combo_data = synergy_data[:, :3]
    labels = synergy_data[:, 3]
    dataset = ConfSynDataset(combo_data=combo_data, labels=labels, smiles_dict=smiles_dict, gene_expr_matrix=gene_matrix, precomputed_emb=precomputed_emb, proj_dim=proj_dim, reg_scores=reg_scores, reg_mean=reg_mean, reg_std=reg_std, pathway_activity_matrix=pathway_activity_matrix, shuffle_cell=shuffle_cell, shuffle_seed=shuffle_cell_seed if shuffle_cell else None)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn, num_workers=num_workers, pin_memory=True,
                        worker_init_fn=_seed_worker if num_workers > 0 else None,
                        generator=(torch.Generator().manual_seed(generator_seed) if generator_seed is not None else None))
    return (loader, dataset)