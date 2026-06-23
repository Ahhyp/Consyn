import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import math

class CellConditionEncoder(nn.Module):

    def __init__(self, expr_dim: int=16383, cond_dim: int=256, dropout: float=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(expr_dim, 512), nn.GELU(), nn.Dropout(dropout), nn.Linear(512, cond_dim), nn.LayerNorm(cond_dim))

    def forward(self, x_cell: torch.Tensor) -> torch.Tensor:
        return self.net(x_cell)

class ContextAwareReadout(nn.Module):

    def __init__(self, hidden_dim: int, cond_dim: int=256, num_heads: int=4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.query_proj = nn.Linear(cond_dim, hidden_dim * num_heads)
        self.key_proj = nn.Linear(hidden_dim, hidden_dim * num_heads)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim * num_heads)
        self.out_proj = nn.Linear(hidden_dim * num_heads, hidden_dim)
        self.scale = math.sqrt(hidden_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, h_dict: Dict[str, torch.Tensor], z_c: torch.Tensor, drug1_indices: torch.Tensor, drug2_indices: torch.Tensor, edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor]) -> torch.Tensor:
        B = z_c.shape[0]
        device = z_c.device
        neighbor_features = self._collect_neighbors(h_dict, drug1_indices, drug2_indices, edge_index_dict)
        if neighbor_features is None or neighbor_features.shape[1] == 0:
            h_drug = h_dict.get('drug', None)
            if h_drug is not None:
                d1_feat = h_drug[drug1_indices]
                d2_feat = h_drug[drug2_indices]
                neighbor_features = torch.stack([d1_feat, d2_feat], dim=1)
            else:
                return torch.zeros(B, self.hidden_dim, device=device)
        q = self.query_proj(z_c).view(B, self.num_heads, self.hidden_dim)
        N = neighbor_features.shape[1]
        k = self.key_proj(neighbor_features).view(B, N, self.num_heads, self.hidden_dim)
        k = k.permute(0, 2, 1, 3)
        v = self.value_proj(neighbor_features).view(B, N, self.num_heads, self.hidden_dim)
        v = v.permute(0, 2, 1, 3)
        attn_scores = torch.einsum('bhd,bhnd->bhn', q, k) / self.scale
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        context = torch.einsum('bhn,bhnd->bhd', attn_weights, v)
        context = context.reshape(B, -1)
        g_sub = self.out_proj(context)
        return g_sub

    def _collect_neighbors(self, h_dict: Dict[str, torch.Tensor], drug1_indices: torch.Tensor, drug2_indices: torch.Tensor, edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor]) -> Optional[torch.Tensor]:
        B = drug1_indices.shape[0]
        device = drug1_indices.device
        neighbor_indices = set()
        for ((src_type, rel, dst_type), edge_idx) in edge_index_dict.items():
            if src_type == 'drug' or dst_type == 'drug':
                if src_type == 'drug':
                    neighbor_indices.update(edge_idx[1].tolist())
                if dst_type == 'drug':
                    neighbor_indices.update(edge_idx[0].tolist())
        if not neighbor_indices:
            return None
        neighbor_list = sorted(list(neighbor_indices))
        h_protein = h_dict.get('protein', None)
        h_cell = h_dict.get('cell', None)
        h_pathway = h_dict.get('pathway', None)
        neighbor_feats = []
        for idx in neighbor_list:
            if h_protein is not None and idx < h_protein.shape[0]:
                neighbor_feats.append(h_protein[idx])
            elif h_cell is not None and idx < h_cell.shape[0]:
                neighbor_feats.append(h_cell[idx])
            elif h_pathway is not None and idx < h_pathway.shape[0]:
                neighbor_feats.append(h_pathway[idx])
        if not neighbor_feats:
            return None
        neighbor_tensor = torch.stack(neighbor_feats, dim=0)
        neighbor_tensor = neighbor_tensor.unsqueeze(0).expand(B, -1, -1)
        return neighbor_tensor

class ContextAwareGraphReadout(nn.Module):

    def __init__(self, input_dim: int, output_dim: int, cond_dim: int=256, num_heads: int=4):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, output_dim) if input_dim != output_dim else nn.Identity()
        self.context_pooling = ContextAwareReadout(output_dim, cond_dim, num_heads)
        self.cell_encoder = CellConditionEncoder(expr_dim=16383, cond_dim=cond_dim)

    def forward(self, h_dict: Dict[str, torch.Tensor], cline_features: torch.Tensor, drug1_indices: torch.Tensor, drug2_indices: torch.Tensor, edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        h_dict_proj = {k: self.input_proj(v) for (k, v) in h_dict.items()}
        z_c = self.cell_encoder(cline_features)
        g_sub = self.context_pooling(h_dict_proj, z_c, drug1_indices, drug2_indices, edge_index_dict)
        return (g_sub, z_c)