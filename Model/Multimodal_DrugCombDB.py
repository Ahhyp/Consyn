import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
from Model.rgcn_model import RGCN
sys.path.append('..')
EPS = torch.tensor(1e-15)

class MultiViewNet(torch.nn.Module):

    def __init__(self, in_feats, hid_feats, out_feats, num_relations=6, proj_dim=256):
        super(MultiViewNet, self).__init__()
        self.get_target_embs = RGCN(in_feats, hid_feats, out_feats, num_relations=num_relations)
        self.projection_tg_drug = nn.Sequential(nn.Linear(out_feats, proj_dim), nn.ReLU(), nn.LayerNorm(proj_dim), nn.Dropout(0.5))
        self.projection_tg_context = nn.Sequential(nn.Linear(out_feats, proj_dim), nn.ReLU(), nn.LayerNorm(proj_dim), nn.Dropout(0.5))
        self.projection_fp_drug = nn.Sequential(nn.Linear(1024, proj_dim), nn.ReLU(), nn.LayerNorm(proj_dim), nn.Dropout(0.5))
        self.projection_fp_context = nn.Sequential(nn.Linear(16383, proj_dim), nn.ReLU(), nn.LayerNorm(proj_dim), nn.Dropout(0.5))
        self.feature_interact0 = DualInteract(field_dim=3, embed_size=proj_dim, dropout=0.5, layers=2)
        self.feature_interact1 = DualInteract(field_dim=3, embed_size=proj_dim, dropout=0.5, layers=2)
        self.transform_modality0 = nn.Sequential(nn.LayerNorm(proj_dim * 3), nn.Linear(proj_dim * 3, 2))
        self.transform_modality1 = nn.Sequential(nn.LayerNorm(proj_dim * 3), nn.Linear(proj_dim * 3, 2))
        self.transform_fusion = nn.Sequential(nn.LayerNorm(proj_dim * 6), nn.Linear(proj_dim * 6, 2))

    def forward(self, graph, index, drug_features, cline_features, label=None, infer=False):
        criterion = torch.nn.CrossEntropyLoss(reduction='none')
        x = self.get_target_embs(graph.x, graph.edge_index, graph.edge_type)
        (cline_emb, drug_emb) = (x[0:len(cline_features), :], x[len(cline_features):len(cline_features) + len(drug_features), :])
        (cline_emb, drug_emb) = (self.projection_tg_context(cline_emb), self.projection_tg_drug(drug_emb))
        (drug_tg_1, drug_tg_2, cline_tg) = (drug_emb[index[:, 0] - len(cline_features)], drug_emb[index[:, 1] - len(cline_features)], cline_emb[index[:, 2]])
        features0 = torch.stack([drug_tg_1, drug_tg_2, cline_tg], dim=1)
        modality0 = self.feature_interact0(features0)
        output_m0 = self.transform_modality0(modality0)
        (cline_fea, drug_fea) = (self.projection_fp_context(cline_features), self.projection_fp_drug(drug_features))
        (drug_fp_1, drug_fp_2, cline_fp) = (drug_fea[index[:, 0] - len(cline_features)], drug_fea[index[:, 1] - len(cline_features)], cline_fea[index[:, 2]])
        features1 = torch.stack([drug_fp_1, drug_fp_2, cline_fp], dim=1)
        modality1 = self.feature_interact1(features1)
        output_m1 = self.transform_modality1(modality1)
        fusion_modality = torch.cat([modality0, modality1], dim=1)
        output_mm = self.transform_fusion(fusion_modality)
        if infer:
            return output_mm
        MMLoss_m = torch.mean(criterion(output_mm, label))
        MMLoss_m0 = torch.mean(criterion(output_m0, label))
        MMLoss_m1 = torch.mean(criterion(output_m1, label))
        MMLoss_sum = MMLoss_m + MMLoss_m0 + MMLoss_m1
        return (MMLoss_sum, output_mm, modality0, modality1, output_m0, output_m1)

    def infer(self, graph, index, drug_features, cline_features):
        MMlogit = self.forward(graph, index, drug_features, cline_features, infer=True)
        return MMlogit

class Highway(nn.Module):

    def __init__(self, num_highway_layers, input_size):
        super(Highway, self).__init__()
        self.num_highway_layers = num_highway_layers
        self.non_linear = nn.ModuleList([nn.Linear(input_size, input_size) for _ in range(self.num_highway_layers)])
        self.linear = nn.ModuleList([nn.Linear(input_size, input_size) for _ in range(self.num_highway_layers)])
        self.gate = nn.ModuleList([nn.Linear(input_size, input_size) for _ in range(self.num_highway_layers)])
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        for layer in range(self.num_highway_layers):
            gate = torch.sigmoid(self.gate[layer](x))
            non_linear = F.relu(self.non_linear[layer](x))
            linear = self.linear[layer](x)
            x = gate * non_linear + (1 - gate) * linear
            x = self.dropout(x)
        return x

class DualInteract(nn.Module):

    def __init__(self, field_dim, embed_size, dropout=0.5, layers=2):
        super(DualInteract, self).__init__()
        self.bit_wise_net = Highway(input_size=field_dim * embed_size, num_highway_layers=layers)
        hidden_dim = 1024
        self.trans_bit_nn = nn.Sequential(nn.LayerNorm(field_dim * embed_size), nn.Linear(field_dim * embed_size, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, field_dim * embed_size), nn.Dropout(dropout))

    def forward(self, x):
        (b, f, e) = x.shape
        bit_wise_x = self.bit_wise_net(x.reshape(b, f * e))
        m_bit = self.trans_bit_nn(bit_wise_x)
        m_x = m_bit + x.reshape(b, f * e)
        return m_x