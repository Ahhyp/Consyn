import os
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import RobertaModel, AutoTokenizer
from torch.utils.data import Dataset, DataLoader
from typing import Dict, Optional, Union

class DrugSMILESDataset(Dataset):

    def __init__(self, drug_ids: list, smiles_list: list, max_len: int=512):
        self.drug_ids = drug_ids
        self.smiles_list = smiles_list
        self.max_len = max_len
        self.tokenizer = AutoTokenizer.from_pretrained('./chemberta_local')

    def __len__(self):
        return len(self.drug_ids)

    def __getitem__(self, idx):
        smiles = self.smiles_list[idx]
        encoded = self.tokenizer(smiles, return_tensors='pt', padding='max_length', truncation=True, max_length=self.max_len)
        return {'drug_idx': self.drug_ids[idx], 'input_ids': encoded['input_ids'].squeeze(0), 'attention_mask': encoded['attention_mask'].squeeze(0)}

def collate_fn(batch):
    drug_idxs = [item['drug_idx'] for item in batch]
    input_ids = torch.stack([item['input_ids'] for item in batch])
    attention_mask = torch.stack([item['attention_mask'] for item in batch])
    return {'drug_idxs': drug_idxs, 'input_ids': input_ids, 'attention_mask': attention_mask}

def precompute_chemberta_embeddings(smiles_dict: Dict[int, str], output_path: str, proj_dim: int=256, batch_size: int=64, max_len: int=512, device: str='cuda:0', overwrite: bool=False) -> Dict[int, torch.Tensor]:
    if os.path.exists(output_path) and (not overwrite):
        print(f'✅ 加载已有缓存: {output_path}')
        return torch.load(output_path, map_location='cpu')
    valid_drugs = [(idx, smi) for (idx, smi) in smiles_dict.items() if smi and isinstance(smi, str) and (len(smi.strip()) > 0)]
    if not valid_drugs:
        raise ValueError('No valid SMILES found!')
    (drug_ids, smiles_list) = zip(*valid_drugs)
    print(f'🔢 待编码药物数: {len(drug_ids)}')
    device = torch.device(device)
    tokenizer = AutoTokenizer.from_pretrained('./chemberta_local')
    model = RobertaModel.from_pretrained('./chemberta_local').to(device)
    model.eval()
    projection = torch.nn.Sequential(torch.nn.Linear(768, proj_dim * 2), torch.nn.GELU(), torch.nn.Linear(proj_dim * 2, proj_dim), torch.nn.LayerNorm(proj_dim)).to(device)
    projection.eval()
    dataset = DrugSMILESDataset(list(drug_ids), list(smiles_list), max_len=max_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=4)
    embeddings = {}
    print('🚀 开始预计算...')
    device_type = device.type if isinstance(device, torch.device) else device
    with torch.no_grad(), torch.autocast(device_type=device_type, enabled=True):
        for batch in tqdm(loader, desc='Encoding'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            cls_embed = outputs.last_hidden_state[:, 0, :]
            projected = projection(cls_embed)
            for (idx, emb) in zip(batch['drug_idxs'], projected.cpu()):
                embeddings[idx] = emb
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(embeddings, output_path)
    print(f'💾 缓存已保存: {output_path} ({len(embeddings)} drugs)')
    del model, projection, loader
    torch.cuda.empty_cache()
    return embeddings