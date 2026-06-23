import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

class GraphAnchorFusion(nn.Module):

    def __init__(self, proj_dim: int, hidden_dim: int=256, dropout: float=0.2):
        super().__init__()
        self.proj_dim = proj_dim
        self.graph_head = nn.Sequential(nn.LayerNorm(proj_dim * 3), nn.Linear(proj_dim * 3, 2))
        self.bio_head = nn.Sequential(nn.LayerNorm(proj_dim * 3), nn.Linear(proj_dim * 3, 2))
        self.delta_head = nn.Sequential(nn.Linear(proj_dim * 3 + proj_dim * 3 + proj_dim * 3 + proj_dim * 3 + 16383, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, proj_dim * 3))
        self.fusion_head = nn.Sequential(nn.LayerNorm(proj_dim * 3), nn.Linear(proj_dim * 3, 2))
        router_input_dim = proj_dim * 3 + proj_dim * 3 + 2 + 1 + 1 + 1
        self.router_head = nn.Sequential(nn.Linear(router_input_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1), nn.Sigmoid())

    def forward(self, feat_graph: torch.Tensor, feat_bio: torch.Tensor, cline_features: torch.Tensor, logits_graph: torch.Tensor, logits_bio: torch.Tensor) -> dict:
        B = feat_graph.shape[0]
        z_g = self.graph_head(feat_graph)
        z_b = self.bio_head(feat_bio)
        h_diff = feat_graph - feat_bio
        h_prod = feat_graph * feat_bio
        delta_input = torch.cat([feat_graph, feat_bio, h_diff, h_prod, cline_features], dim=1)
        delta_feat = self.delta_head(delta_input)
        prob_g = F.softmax(logits_graph, dim=1)
        prob_b = F.softmax(logits_bio, dim=1)
        prob_diff = torch.abs(prob_g - prob_b)
        prob_g_max = prob_g.max(dim=1, keepdim=True).values
        prob_b_max = prob_b.max(dim=1, keepdim=True).values
        cos_sim = F.cosine_similarity(feat_graph, feat_bio, dim=1).unsqueeze(1)
        router_input = torch.cat([feat_graph, feat_bio, prob_diff, prob_g_max, prob_b_max, cos_sim], dim=1)
        r = self.router_head(router_input)
        feat_final = feat_graph + r * delta_feat
        logits_final = self.fusion_head(feat_final)
        return {'feat_final': feat_final, 'logits_graph': z_g, 'logits_bio': z_b, 'logits_final': logits_final, 'router_score': r, 'delta_feat': delta_feat, 'z_g': z_g, 'z_b': z_b, 'r': r, 'corr_ratio': None}

class DiagnosticMetrics:

    def __init__(self, device='cuda'):
        self.device = device
        self.reset()

    def reset(self):
        self.rescue_count = 0
        self.damage_count = 0
        self.graph_wrong_total = 0
        self.graph_correct_total = 0
        self.r_sum_correct = 0.0
        self.r_sum_wrong = 0.0
        self.r_sum_bio_correct_graph_wrong = 0.0
        self.bio_correct_graph_wrong_count = 0
        self.corr_ratio_sum = 0.0
        self.sample_count = 0

    def update_batch(self, logits_graph, logits_bio, logits_final, router_score, labels):
        B = labels.shape[0]
        self.sample_count += B
        pred_graph = logits_graph.argmax(dim=1)
        pred_bio = logits_bio.argmax(dim=1)
        pred_final = logits_final.argmax(dim=1)
        graph_correct_mask = pred_graph == labels
        graph_wrong_mask = ~graph_correct_mask
        bio_correct_mask = pred_bio == labels
        final_correct_mask = pred_final == labels
        rescue_mask = graph_wrong_mask & final_correct_mask
        self.rescue_count += rescue_mask.sum().item()
        self.graph_wrong_total += graph_wrong_mask.sum().item()
        damage_mask = graph_correct_mask & ~final_correct_mask
        self.damage_count += damage_mask.sum().item()
        self.graph_correct_total += graph_correct_mask.sum().item()
        if graph_correct_mask.any():
            self.r_sum_correct += router_score[graph_correct_mask].sum().item()
        if graph_wrong_mask.any():
            self.r_sum_wrong += router_score[graph_wrong_mask].sum().item()
        bio_correct_graph_wrong_mask = bio_correct_mask & graph_wrong_mask
        if bio_correct_graph_wrong_mask.any():
            self.r_sum_bio_correct_graph_wrong += router_score[bio_correct_graph_wrong_mask].sum().item()
            self.bio_correct_graph_wrong_count += bio_correct_graph_wrong_mask.sum().item()
        prob_g = torch.softmax(logits_graph, dim=1)[:, 1]
        prob_b = torch.softmax(logits_bio, dim=1)[:, 1]
        delta_z = prob_b - prob_g
        r_flat = router_score.squeeze(-1)
        corr_magnitude = (r_flat * delta_z).abs().sum().item()
        z_g_magnitude = prob_g.abs().sum().item() + 1e-08
        self.corr_ratio_sum += corr_magnitude / z_g_magnitude

    def compute(self):
        rescue_rate = self.rescue_count / max(self.graph_wrong_total, 1)
        damage_rate = self.damage_count / max(self.graph_correct_total, 1)
        mean_r_correct = self.r_sum_correct / max(self.graph_correct_total, 1)
        mean_r_wrong = self.r_sum_wrong / max(self.graph_wrong_total, 1)
        mean_r_bio_correct_graph_wrong = self.r_sum_bio_correct_graph_wrong / max(self.bio_correct_graph_wrong_count, 1)
        corr_ratio = self.corr_ratio_sum / max(self.sample_count, 1)
        return {'rescue_rate': rescue_rate, 'damage_rate': damage_rate, 'mean_r_graph_correct': mean_r_correct, 'mean_r_graph_wrong': mean_r_wrong, 'mean_r_bio_correct_graph_wrong': mean_r_bio_correct_graph_wrong, 'corr_ratio': corr_ratio, 'graph_wrong_count': self.graph_wrong_total, 'graph_correct_count': self.graph_correct_total, 'sample_count': self.sample_count}

class RouterSupervision(nn.Module):

    def __init__(self):
        super().__init__()
        self.bce = nn.BCELoss()

    def forward(self, router_score: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.bce(router_score.squeeze(), target.squeeze())