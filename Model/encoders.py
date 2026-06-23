import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HGTConv, Linear as PGLinear
from typing import Dict, List, Tuple, Optional

class CellLineAE(nn.Module):

    def __init__(self, input_dim: int=16383, hidden_dim: int=1024, latent_dim: int=256, dropout: float=0.2, use_decoder: bool=False, dae_noise_std: float=0.0):
        super(CellLineAE, self).__init__()
        self.use_decoder = use_decoder
        self.latent_dim = latent_dim
        self.dae_noise_std = dae_noise_std
        self.encoder = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(hidden_dim, latent_dim), nn.BatchNorm1d(latent_dim), nn.ReLU(inplace=True))
        if use_decoder:
            self.decoder = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.ReLU(inplace=True), nn.Linear(hidden_dim, input_dim))
        else:
            self.decoder = None

    def forward(self, x: torch.Tensor, return_recon: bool=False) -> torch.Tensor:
        if self.training and self.dae_noise_std > 0.0:
            noise = torch.randn_like(x) * self.dae_noise_std
            x = x + noise
            x = torch.clamp(x, min=0.0)
        z = self.encoder(x)
        if return_recon and self.decoder is not None:
            recon = self.decoder(z)
            return (z, recon)
        return z

    def get_recon_loss(self, x: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(recon, x, reduction='mean')

class LightweightCellEncoder(nn.Module):

    def __init__(self, input_dim=1000, hidden_dim=512, proj_dim=256, dropout=0.3):
        super(LightweightCellEncoder, self).__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, proj_dim), nn.LayerNorm(proj_dim))

    def forward(self, x):
        return self.net(x)

class GraphHGTEncoder(nn.Module):

    def __init__(self, node_types: List[str], edge_types: List[Tuple[str, str, str]], in_channels_dict: Dict[str, int], out_channels: int=256, num_layers: int=2, num_heads: int=4, dropout: float=0.2, group: str='sum'):
        super(GraphHGTEncoder, self).__init__()
        self.node_types = node_types
        self.edge_types = edge_types
        self.out_channels = out_channels
        self.input_projs = nn.ModuleDict()
        for (node_type, in_dim) in in_channels_dict.items():
            if in_dim != out_channels:
                self.input_projs[node_type] = nn.Linear(in_dim, out_channels)
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            conv = HGTConv(in_channels=out_channels, out_channels=out_channels, metadata=(node_types, edge_types), heads=num_heads)
            self.convs.append(conv)
        self.norm = nn.LayerNorm(out_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_dict: Dict[str, torch.Tensor], edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor]) -> Dict[str, torch.Tensor]:
        h_dict = {}
        for (node_type, x) in x_dict.items():
            if node_type in self.input_projs:
                h_dict[node_type] = self.input_projs[node_type](x)
            else:
                h_dict[node_type] = x
        for conv in self.convs:
            h_dict = conv(h_dict, edge_index_dict)
            for node_type in h_dict:
                h_dict[node_type] = F.relu(h_dict[node_type])
        for node_type in h_dict:
            h_dict[node_type] = self.norm(h_dict[node_type])
            h_dict[node_type] = self.dropout(h_dict[node_type])
        return h_dict

    def extract_node_embeddings(self, h_dict: Dict[str, torch.Tensor], node_type: str, indices: torch.Tensor) -> torch.Tensor:
        return h_dict[node_type][indices]

class PathwayEncoder(nn.Module):

    def __init__(self, path_dim, proj_dim, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(path_dim, 128), nn.GELU(), nn.Dropout(dropout), nn.LayerNorm(128), nn.Linear(128, proj_dim))

    def forward(self, x_path):
        return self.net(x_path)

class CellDualViewEncoder(nn.Module):

    def __init__(self, gene_encoder, path_encoder, proj_dim, dropout=0.2):
        super().__init__()
        self.gene_encoder = gene_encoder
        self.path_encoder = path_encoder
        self.fuse = nn.Sequential(nn.Linear(proj_dim * 2, proj_dim), nn.GELU(), nn.Dropout(dropout), nn.LayerNorm(proj_dim))

    def forward(self, x_gene, x_path, return_views=False):
        c_gene = self.gene_encoder(x_gene, return_recon=False)
        c_path = self.path_encoder(x_path)
        c = self.fuse(torch.cat([c_gene, c_path], dim=-1))
        if return_views:
            return (c, c_gene, c_path)
        return c

class BioPreservingResidualFusion(nn.Module):

    def __init__(self, dim: int, dropout: float=0.2):
        super().__init__()
        self.dim = dim
        self.graph_proj = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, dim))
        self.gate_generator = nn.Sequential(nn.Linear(dim * 4, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, 1), nn.Sigmoid())
        self.fusion_norm = nn.LayerNorm(dim * 3)
        self.fusion_drop = nn.Dropout(dropout)

    def forward(self, bio_feat: torch.Tensor, graph_feat: torch.Tensor, weight_bio: torch.Tensor=None, weight_graph: torch.Tensor=None) -> torch.Tensor:
        (B, F, D) = bio_feat.shape
        graph_proj = self.graph_proj(graph_feat)
        diff = torch.abs(bio_feat - graph_feat)
        prod = bio_feat * graph_feat
        combined = torch.cat([bio_feat, graph_feat, diff, prod], dim=-1)
        alpha = self.gate_generator(combined)
        fused = bio_feat + alpha * graph_proj
        fused = self.fusion_norm(fused.reshape(B, -1))
        fused = self.fusion_drop(fused)
        return fused
'\ngit init\ngit add README.md\ngit commit -m "first commit"\ngit branch -M main\ngit remote add origin https://github.com/Ahhyp/MyProject2.git\ngit push -u origin main\n\n'