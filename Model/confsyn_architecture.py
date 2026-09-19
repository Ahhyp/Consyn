import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import RobertaModel
from Model.encoders import CellLineAE, GraphHGTEncoder, LightweightCellEncoder, PathwayEncoder, CellDualViewEncoder, BioPreservingResidualFusion
from Model.cond_hgt import ContextAwareGraphReadout
from Model.graph_anchor_fusion import GraphAnchorFusion, RouterSupervision
from typing import List, Tuple, Dict, Optional
import sys
from Model.rgcn_model import RGCN
from Utils.hgt_utils import extract_node_indices

class GatedResidualBlock(nn.Module):

    def __init__(self, input_size):
        super(GatedResidualBlock, self).__init__()
        self.non_linear = nn.Linear(input_size, input_size)
        self.linear = nn.Linear(input_size, input_size)
        self.gate = nn.Linear(input_size, input_size)
        self.dropout = nn.Dropout(0.5)
        self.norm = nn.LayerNorm(input_size)

    def forward(self, x):
        residue = x
        x = self.norm(x)
        gate = torch.sigmoid(self.gate(x))
        non_linear = F.relu(self.non_linear(x))
        linear = self.linear(x)
        x = gate * non_linear + (1 - gate) * linear
        x = self.dropout(x)
        return x + residue

class ConfidenceGatedFusion(nn.Module):

    def __init__(self, dim: int, num_heads: int=4, dropout: float=0.2, attn_direction: str='bio_query'):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.attn_direction = attn_direction
        self.cross_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True, dropout=dropout)
        self.gate_proj = nn.Sequential(nn.Linear(2, dim), nn.Sigmoid())
        self.fusion_norm = nn.LayerNorm(dim * 3)
        self.fusion_drop = nn.Dropout(dropout)

    def forward(self, bio_feat: torch.Tensor, graph_feat: torch.Tensor, weight_bio: torch.Tensor, weight_graph: torch.Tensor) -> torch.Tensor:
        (B, F, D) = bio_feat.shape
        if self.attn_direction == 'graph_query':
            (attn_output, _) = self.cross_attn(query=graph_feat, key=bio_feat, value=bio_feat)
        else:
            (attn_output, _) = self.cross_attn(query=bio_feat, key=graph_feat, value=graph_feat)
        weight_concat = torch.cat([weight_bio, weight_graph], dim=1)
        gate_signal = self.gate_proj(weight_concat)
        self.last_gate = gate_signal.detach()
        gate_expanded = gate_signal.unsqueeze(1).expand(-1, F, -1)
        gated_output = attn_output * gate_expanded
        if self.attn_direction == 'graph_query':
            fused = gated_output + graph_feat * weight_graph.unsqueeze(-1)
        else:
            fused = gated_output + bio_feat * weight_bio.unsqueeze(-1)
        fused = self.fusion_norm(fused.reshape(B, -1))
        fused = torch.clamp(fused, min=-50.0, max=50.0)
        fused = self.fusion_drop(fused)
        return fused

class SimpleFusion(nn.Module):

    def __init__(self, dim: int, mode: str='concat'):
        super().__init__()
        self.mode = mode
        if mode == 'concat':
            self.proj = nn.Sequential(nn.Linear(dim * 2, dim), nn.LayerNorm(dim), nn.ReLU())
        elif mode == 'mean':
            self.proj = nn.Identity()

    def forward(self, bio_feat, graph_feat, weight_bio=None, weight_graph=None):
        if self.mode == 'concat':
            fused = torch.cat([bio_feat, graph_feat], dim=-1)
            fused = self.proj(fused)
        elif self.mode == 'mean':
            fused = (bio_feat + graph_feat) / 2
        else:
            fused = bio_feat
        return fused.reshape(fused.shape[0], -1)

class ModalityFeatureUnit(nn.Module):

    def __init__(self, field_dim, embed_size, layers=2):
        super(ModalityFeatureUnit, self).__init__()
        input_dim = field_dim * embed_size
        self.gate_blocks = nn.Sequential(*[GatedResidualBlock(input_dim) for _ in range(layers)])
        self.projection = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, input_dim), nn.GELU(), nn.Dropout(0.5))

    def forward(self, x):
        (b, f, e) = x.shape
        x_flat = x.reshape(b, f * e)
        x_processed = self.gate_blocks(x_flat)
        output = self.projection(x_processed) + x_flat
        return output.reshape(b, f, e)

class DrugSemanticEncoder(nn.Module):

    def __init__(self, proj_dim=256, freeze_bert=True, unfreeze_last_n: Optional[int]=2):
        super(DrugSemanticEncoder, self).__init__()
        self.bert = RobertaModel.from_pretrained('./chemberta_local')
        self.freeze_bert = freeze_bert
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
            self.bert.eval()
        elif unfreeze_last_n > 0:
            for param in self.bert.parameters():
                param.requires_grad = False
            for layer in self.bert.encoder.layer[-unfreeze_last_n:]:
                for param in layer.parameters():
                    param.requires_grad = True
        else:
            for param in self.bert.parameters():
                param.requires_grad = True
        self.proj = nn.Sequential(nn.Linear(768, proj_dim * 2), nn.GELU(), nn.Linear(proj_dim * 2, proj_dim), nn.LayerNorm(proj_dim))

    def forward(self, input_ids, attention_mask):
        if self.freeze_bert:
            with torch.no_grad():
                outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        else:
            outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_embedding = outputs.last_hidden_state[:, 0, :]
        return self.proj(cls_embedding)

class ConditionedDrugPairFiLM(nn.Module):

    def __init__(self, embed_dim: int, dropout: float=0.2):
        super().__init__()
        self.embed_dim = embed_dim
        self.pair_mlp = nn.Sequential(nn.Linear(embed_dim * 4, embed_dim * 2), nn.LayerNorm(embed_dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(embed_dim * 2, embed_dim))
        self.film_generator = nn.Sequential(nn.Linear(embed_dim, embed_dim * 2), nn.LayerNorm(embed_dim * 2), nn.GELU(), nn.Linear(embed_dim * 2, embed_dim * 2))
        self.dropout = nn.Dropout(dropout)

    def forward(self, drug1_emb: torch.Tensor, drug2_emb: torch.Tensor, cell_emb: torch.Tensor) -> torch.Tensor:
        element_prod = drug1_emb * drug2_emb
        abs_diff = torch.abs(drug1_emb - drug2_emb)
        pair_raw = torch.cat([drug1_emb, drug2_emb, element_prod, abs_diff], dim=-1)
        pair_feat = self.pair_mlp(pair_raw)
        film_params = self.film_generator(cell_emb)
        (gamma, beta) = torch.chunk(film_params, 2, dim=-1)
        conditioned_pair = gamma * pair_feat + beta
        conditioned_pair = self.dropout(conditioned_pair)
        conditioned_feat = conditioned_pair.unsqueeze(1).expand(-1, 3, -1)
        return conditioned_feat

class UncertaintyAwareSynergyNet(nn.Module):

    def __init__(self, in_feats, hid_feats, out_feats, logger, num_relations=6, proj_dim=256, use_graph_cache=False, node_types: Optional[List[str]]=None, edge_types: Optional[List[Tuple[str, str, str]]]=None, node_feat_dims: Optional[Dict[str, int]]=None, hgt_layers: int=2, hgt_heads: int=4, hgt_dropout: float=0.2, hgt_out_channels: Optional[int]=None, use_cell_ae_decoder: bool=False, use_pca: bool=False, pca_dim: int=68, use_hvg: bool=False, top_k_genes: int=1000, cell_dropout: float=0.3, cell_hidden_dim: int=512, dae_noise_std: float=0.0, lambda_entropy: float=1.0, drug_encoder_unfreeze_last_n: Optional[int]=0, fusion_type: str='gate', ablation_mode: Optional[str]=None, use_pathway: bool=False, pathway_dim: int=50, pathway_dropout: float=0.2, graph_drop_prob: float=0.0, bio_cell_scale: float=1.0, bio_cell_drop_prob: float=0.0, final_bio_weight: float=0.0, final_graph_weight: float=0.0, use_cond_readout: bool=False, use_graph_anchor: bool=False, fusion_attn_direction: str='bio_query'):
        super(UncertaintyAwareSynergyNet, self).__init__()
        self.logger = logger
        self.use_graph_cache = use_graph_cache
        self.use_cell_ae_decoder = use_cell_ae_decoder
        self.lambda_entropy = lambda_entropy
        if hgt_out_channels is None:
            hgt_out_channels = proj_dim
        self.hgt_out_channels = hgt_out_channels
        self.proj_dim = proj_dim
        self.use_pca = use_pca
        self.use_hvg = use_hvg
        self.fusion_type = fusion_type
        self.ablation_mode = ablation_mode
        self.use_pathway = use_pathway
        self.pathway_dim = pathway_dim
        self.graph_drop_prob = graph_drop_prob
        self.bio_cell_scale = bio_cell_scale
        self.bio_cell_drop_prob = bio_cell_drop_prob
        self.final_bio_weight = final_bio_weight
        self.final_graph_weight = final_graph_weight
        self.use_cond_readout = use_cond_readout
        self.use_graph_anchor = use_graph_anchor
        self.fusion_attn_direction = fusion_attn_direction
        if use_cond_readout:
            self.cond_readout = ContextAwareGraphReadout(input_dim=hgt_out_channels if hgt_out_channels else proj_dim, output_dim=proj_dim, cond_dim=256, num_heads=4)
        if use_graph_anchor:
            self.graph_anchor_fusion = GraphAnchorFusion(proj_dim=proj_dim, hidden_dim=256, dropout=hgt_dropout)
            self.router_supervision = RouterSupervision()
        if ablation_mode != 'bio_only':
            if node_types and edge_types and node_feat_dims:
                self.graph_encoder = GraphHGTEncoder(node_types=node_types, edge_types=edge_types, in_channels_dict=node_feat_dims, out_channels=hgt_out_channels, num_layers=hgt_layers, num_heads=hgt_heads, dropout=hgt_dropout)
                if hgt_out_channels != proj_dim:
                    self.hgt_proj_drug = nn.Sequential(nn.Linear(hgt_out_channels, proj_dim), nn.ReLU(), nn.LayerNorm(proj_dim))
                    self.hgt_proj_cell = nn.Sequential(nn.Linear(hgt_out_channels, proj_dim), nn.ReLU(), nn.LayerNorm(proj_dim))
                else:
                    self.hgt_proj_drug = nn.Identity()
                    self.hgt_proj_cell = nn.Identity()
                self._is_hgt = True
            else:
                self.graph_encoder = RGCN(in_feats, hid_feats, out_feats, num_relations=num_relations)
                self.graph_proj_drug = nn.Sequential(nn.Linear(out_feats, proj_dim), nn.ReLU(), nn.LayerNorm(proj_dim))
                self.graph_proj_cell = nn.Sequential(nn.Linear(out_feats, proj_dim), nn.ReLU(), nn.LayerNorm(proj_dim))
                self._is_hgt = False
            self._is_hgt = bool(node_types and edge_types and node_feat_dims)
            self.graph_interaction = ModalityFeatureUnit(field_dim=3, embed_size=proj_dim)
            self.head_graph = nn.Sequential(nn.LayerNorm(proj_dim * 3), nn.Linear(proj_dim * 3, 2))
        else:
            self.graph_encoder = None
            self.graph_interaction = None
            self.head_graph = None
        if ablation_mode != 'graph_only':
            if use_hvg:
                gene_encoder = LightweightCellEncoder(input_dim=top_k_genes, hidden_dim=cell_hidden_dim, proj_dim=proj_dim, dropout=cell_dropout)
                self.use_cell_ae_decoder = False
            elif use_pca:
                gene_encoder = nn.Sequential(nn.Linear(pca_dim, proj_dim), nn.LayerNorm(proj_dim), nn.ReLU(inplace=True))
                self.use_cell_ae_decoder = False
            else:
                gene_encoder = CellLineAE(input_dim=16383, hidden_dim=cell_hidden_dim, latent_dim=proj_dim, dropout=cell_dropout, use_decoder=use_cell_ae_decoder, dae_noise_std=dae_noise_std)
            if use_pathway:
                self.pathway_enc = PathwayEncoder(path_dim=pathway_dim, proj_dim=proj_dim, dropout=pathway_dropout)
                self.cell_encoder = CellDualViewEncoder(gene_encoder=gene_encoder, path_encoder=self.pathway_enc, proj_dim=proj_dim, dropout=cell_dropout)
                self.cell_gene_enc = None
                self.pca_proj = None
            else:
                self.cell_encoder = None
                self.pathway_enc = None
                self.cell_gene_enc = gene_encoder
                if use_pca:
                    self.pca_proj = nn.Identity()
                else:
                    self.pca_proj = None
            self.drug_semantic_enc = DrugSemanticEncoder(proj_dim=proj_dim, freeze_bert=drug_encoder_unfreeze_last_n == 0, unfreeze_last_n=drug_encoder_unfreeze_last_n)
            self.bio_interaction = ModalityFeatureUnit(field_dim=3, embed_size=proj_dim)
            self.head_bio = nn.Sequential(nn.LayerNorm(proj_dim * 3), nn.Linear(proj_dim * 3, 2))
        else:
            self.drug_semantic_enc = None
            self.cell_gene_enc = None
            self.bio_interaction = None
            self.head_bio = None
        if ablation_mode is None:
            if fusion_type == 'gate':
                self.conf_fusion = ConfidenceGatedFusion(dim=proj_dim, num_heads=4, dropout=0.2, attn_direction=fusion_attn_direction)
            elif fusion_type == 'bio_residual':
                self.conf_fusion = BioPreservingResidualFusion(dim=proj_dim, dropout=0.2)
                logger.info('🔧 使用 Bio-preserving Residual Fusion')
            else:
                self.conf_fusion = SimpleFusion(dim=proj_dim, mode=fusion_type)
        else:
            self.conf_fusion = nn.Identity()
        if ablation_mode is None:
            self.head_fusion = nn.Sequential(nn.LayerNorm(proj_dim * 3), nn.Linear(proj_dim * 3, 2))
        else:
            self.head_fusion = None
        self.head_reg = nn.Sequential(nn.LayerNorm(proj_dim * 3), nn.Linear(proj_dim * 3, 1))
        self.step_counter = 0

    def forward(self, graph, index, drug1_ids, drug1_mask, drug2_ids, drug2_mask, drug1_emb=None, drug2_emb=None, cline_features=None, pathway_features=None, label=None, infer=False, graph_emb=None, x_dict=None, edge_index_dict=None, node_counts=None, batch_idx=None):
        device = graph.x.device if hasattr(graph, 'x') else next(self.parameters()).device
        outputs = {}
        if self.ablation_mode != 'bio_only' and self.graph_encoder is not None:
            if self._is_hgt and x_dict is not None and (edge_index_dict is not None):
                if graph_emb is not None and self.use_graph_cache:
                    h_dict = graph_emb
                else:
                    h_dict = self.graph_encoder(x_dict, edge_index_dict)
                if node_counts is not None:
                    drug_idx_local = extract_node_indices(index[:, 0], node_counts, 'drug')
                    drug_idx_local_2 = extract_node_indices(index[:, 1], node_counts, 'drug')
                    cell_idx_local = extract_node_indices(index[:, 2], node_counts, 'cell')
                    drug_g_1 = h_dict['drug'][drug_idx_local]
                    drug_g_2 = h_dict['drug'][drug_idx_local_2]
                    cline_g = h_dict['cell'][cell_idx_local]
                else:
                    drug_g_1 = h_dict['drug'][index[:, 0]]
                    drug_g_2 = h_dict['drug'][index[:, 1]]
                    cline_g = h_dict['cell'][index[:, 2]]
                drug_g_1 = self.hgt_proj_drug(drug_g_1)
                drug_g_2 = self.hgt_proj_drug(drug_g_2)
                cline_g = self.hgt_proj_cell(cline_g)
                if self.use_cond_readout:
                    (g_sub, z_c) = self.cond_readout(h_dict, cline_features, index[:, 0], index[:, 1], edge_index_dict)
                    features_graph = torch.stack([drug_g_1, drug_g_2, g_sub], dim=1)
                else:
                    features_graph = torch.stack([drug_g_1, drug_g_2, cline_g], dim=1)
            else:
                if graph_emb is not None and self.use_graph_cache:
                    x = graph_emb
                else:
                    x = self.graph_encoder(graph.x, graph.edge_index, graph.edge_type)
                drug_g_1 = x[index[:, 0]]
                drug_g_2 = x[index[:, 1]]
                cline_g = x[index[:, 2]]
                drug_g_1 = self.graph_proj_drug(drug_g_1)
                drug_g_2 = self.graph_proj_drug(drug_g_2)
                cline_g = self.graph_proj_cell(cline_g)
            features_graph = torch.stack([drug_g_1, drug_g_2, cline_g], dim=1)
            modality_graph = self.graph_interaction(features_graph)
            logits_graph = self.head_graph(modality_graph.view(modality_graph.shape[0], -1))
            outputs.update({'logits_graph': logits_graph, 'feat_graph': modality_graph.view(modality_graph.shape[0], -1), 'modality_graph': modality_graph})
        else:
            B = index.shape[0]
            outputs.update({'logits_graph': torch.zeros(B, 2, device=device), 'feat_graph': torch.zeros(B, 3 * self.proj_dim, device=device), 'modality_graph': None})
        if self.ablation_mode != 'graph_only' and self.drug_semantic_enc is not None:
            if drug1_emb is not None and drug2_emb is not None:
                drug_semantic_1 = drug1_emb
                drug_semantic_2 = drug2_emb
            else:
                drug_semantic_1 = self.drug_semantic_enc(drug1_ids, drug1_mask)
                drug_semantic_2 = self.drug_semantic_enc(drug2_ids, drug2_mask)
            cline_recon = None
            c_gene = None
            c_path = None
            if self.use_pathway:
                if pathway_features is None:
                    raise ValueError('use_pathway=True 时，forward 必须传入 pathway_features')
                (cline_semantic, c_gene, c_path) = self.cell_encoder(cline_features, pathway_features, return_views=True)
            elif isinstance(self.cell_gene_enc, CellLineAE):
                if self.use_cell_ae_decoder and self.training:
                    (cline_semantic, cline_recon) = self.cell_gene_enc(cline_features, return_recon=True)
                else:
                    cline_semantic = self.cell_gene_enc(cline_features, return_recon=False)
            elif self.use_hvg:
                cline_semantic = self.cell_gene_enc(cline_features)
            else:
                cline_semantic = self.cell_gene_enc(cline_features)
            cline_semantic = self.bio_cell_scale * cline_semantic
            if self.training and self.bio_cell_drop_prob > 0.0:
                keep_mask = (torch.rand(cline_semantic.size(0), 1, device=cline_semantic.device) > self.bio_cell_drop_prob).float()
                cline_semantic = cline_semantic * keep_mask
            features_bio = torch.stack([drug_semantic_1, drug_semantic_2, cline_semantic], dim=1)
            modality_bio = self.bio_interaction(features_bio)
            logits_bio = self.head_bio(modality_bio.reshape(modality_bio.shape[0], -1))
            outputs.update({'logits_bio': logits_bio, 'feat_bio': modality_bio.reshape(modality_bio.shape[0], -1), 'modality_bio': modality_bio, 'cline_semantic': cline_semantic, 'cline_gene_semantic': c_gene, 'cline_path_semantic': c_path, 'cline_recon': cline_recon})
        else:
            B = index.shape[0]
            outputs.update({'logits_bio': torch.zeros(B, 2, device=device), 'feat_bio': torch.zeros(B, 3 * self.proj_dim, device=device), 'modality_bio': None, 'cline_semantic': None})
        if self.ablation_mode is None:
            prob_bio = F.softmax(logits_bio, dim=1)
            prob_graph = F.softmax(logits_graph, dim=1)
            prob_bio_clamped = torch.clamp(prob_bio, min=1e-09, max=1.0)
            prob_graph_clamped = torch.clamp(prob_graph, min=1e-09, max=1.0)
            entropy_bio = -(prob_bio * torch.log(prob_bio_clamped)).sum(dim=1, keepdim=True)
            entropy_graph = -(prob_graph * torch.log(prob_graph_clamped)).sum(dim=1, keepdim=True)
            weight_bio = torch.exp(torch.clamp(-self.lambda_entropy * entropy_bio, min=-20.0, max=0.0))
            weight_graph = torch.exp(torch.clamp(-self.lambda_entropy * entropy_graph, min=-20.0, max=0.0))
        else:
            weight_bio = torch.ones(index.shape[0], 1, device=device)
            weight_graph = torch.ones(index.shape[0], 1, device=device)
        outputs.update({'weight_bio': weight_bio.detach(), 'weight_graph': weight_graph.detach()})
        if self.ablation_mode is None:
            modality_graph_drop = modality_graph
            if self.training and self.graph_drop_prob > 0.0 and (self.ablation_mode is None):
                keep_mask = (torch.rand(modality_graph.size(0), 1, 1, device=modality_graph.device) > self.graph_drop_prob).float()
                modality_graph_drop = modality_graph * keep_mask
        if self.ablation_mode is None and self.conf_fusion is not None:
            if self.use_graph_anchor:
                anchor_outputs = self.graph_anchor_fusion(feat_graph=outputs['feat_graph'], feat_bio=outputs['feat_bio'], cline_features=cline_features if cline_features is not None else torch.zeros(index.shape[0], 16383, device=device), logits_graph=logits_graph, logits_bio=logits_bio)
                fusion_features = anchor_outputs['feat_final']
                logits_fusion = anchor_outputs['logits_final']
                outputs.update({'logits_final': logits_fusion, 'feat_final': fusion_features, 'router_score': anchor_outputs['router_score'], 'delta_feat': anchor_outputs['delta_feat'], 'logits_graph_anchor': anchor_outputs['logits_graph'], 'logits_bio_anchor': anchor_outputs['logits_bio']})
            else:
                fusion_features = self.conf_fusion(bio_feat=modality_bio, graph_feat=modality_graph_drop, weight_bio=weight_bio, weight_graph=weight_graph)
                logits_fusion = self.head_fusion(fusion_features)
        elif self.ablation_mode == 'bio_only':
            fusion_features = outputs['feat_bio']
            logits_fusion = outputs['logits_bio']
        elif self.ablation_mode == 'graph_only':
            fusion_features = outputs['feat_graph']
            logits_fusion = outputs['logits_graph']
        else:
            fusion_features = None
            logits_fusion = None
        if self.ablation_mode is None:
            final_logits = logits_fusion
            if self.final_bio_weight > 0.0:
                final_logits = final_logits + self.final_bio_weight * logits_bio
            if self.final_graph_weight > 0.0:
                final_logits = final_logits + self.final_graph_weight * logits_graph
        else:
            final_logits = logits_fusion
        score_pred = self.head_reg(fusion_features)
        if infer:
            return (logits_fusion, score_pred)
        outputs.update({'logits_fusion': final_logits, 'score_pred': score_pred, 'fusion_features': fusion_features})
        if not self.training:
            outputs.pop('cline_recon', None)
        outputs['drug1_id'] = index[:, 0]
        outputs['drug2_id'] = index[:, 1]
        outputs['cell_id'] = index[:, 2]
        if label is not None:
            outputs['y_cls'] = label
        return outputs

    def infer(self, graph, index, drug1_ids, drug1_mask, drug2_ids, drug2_mask, cline_features, pathway_features=None):
        return self.forward(graph, index, drug1_ids, drug1_mask, drug2_ids, drug2_mask, cline_features=cline_features, pathway_features=pathway_features, infer=True)

class BioOnlySynergyNet(nn.Module):

    def __init__(self, proj_dim: int=256, cell_dropout: float=0.3, cell_hidden_dim: int=512, use_cell_ae_decoder: bool=False, use_hvg: bool=False, top_k_genes: int=1000, drug_encoder_unfreeze_last_n: int=0, bio_cell_drop_prob: float=0.0):
        super(BioOnlySynergyNet, self).__init__()
        self.proj_dim = proj_dim
        self.use_cell_ae_decoder = use_cell_ae_decoder
        self.use_hvg = use_hvg
        self.bio_cell_drop_prob = bio_cell_drop_prob
        self.drug_semantic_enc = DrugSemanticEncoder(proj_dim=proj_dim, freeze_bert=drug_encoder_unfreeze_last_n == 0, unfreeze_last_n=drug_encoder_unfreeze_last_n)
        if use_hvg:
            self.cell_gene_enc = LightweightCellEncoder(input_dim=top_k_genes, hidden_dim=cell_hidden_dim, proj_dim=proj_dim, dropout=cell_dropout)
        else:
            self.cell_gene_enc = CellLineAE(input_dim=16383, hidden_dim=cell_hidden_dim, latent_dim=proj_dim, dropout=cell_dropout, use_decoder=use_cell_ae_decoder)
        self.bio_interaction = ModalityFeatureUnit(field_dim=3, embed_size=proj_dim)
        self.head_bio = nn.Sequential(nn.LayerNorm(proj_dim * 3), nn.Linear(proj_dim * 3, 2))
        self.head_reg = nn.Sequential(nn.LayerNorm(proj_dim * 3), nn.Linear(proj_dim * 3, 1))

    def forward(self, drug1_ids: Optional[torch.Tensor]=None, drug1_mask: Optional[torch.Tensor]=None, drug2_ids: Optional[torch.Tensor]=None, drug2_mask: Optional[torch.Tensor]=None, drug1_emb: Optional[torch.Tensor]=None, drug2_emb: Optional[torch.Tensor]=None, cline_features: Optional[torch.Tensor]=None, disable_cell: bool=False, infer: bool=False, **kwargs):
        device = next(self.parameters()).device
        outputs = {}
        B = drug1_ids.shape[0] if drug1_ids is not None else drug1_emb.shape[0]
        if drug1_emb is not None and drug2_emb is not None:
            drug_semantic_1 = drug1_emb
            drug_semantic_2 = drug2_emb
        else:
            drug_semantic_1 = self.drug_semantic_enc(drug1_ids, drug1_mask)
            drug_semantic_2 = self.drug_semantic_enc(drug2_ids, drug2_mask)
        cline_recon = None
        if disable_cell:
            cline_semantic = torch.zeros(B, self.proj_dim, device=device)
        elif isinstance(self.cell_gene_enc, CellLineAE):
            if self.use_cell_ae_decoder and self.training:
                (cline_semantic, cline_recon) = self.cell_gene_enc(cline_features, return_recon=True)
            else:
                cline_semantic = self.cell_gene_enc(cline_features, return_recon=False)
        else:
            cline_semantic = self.cell_gene_enc(cline_features)
        if self.training and self.bio_cell_drop_prob > 0.0:
            keep_mask = (torch.rand(cline_semantic.size(0), 1, device=cline_semantic.device) > self.bio_cell_drop_prob).float()
            cline_semantic = cline_semantic * keep_mask
        features_bio = torch.stack([drug_semantic_1, drug_semantic_2, cline_semantic], dim=1)
        modality_bio = self.bio_interaction(features_bio)
        logits_bio = self.head_bio(modality_bio.view(B, -1))
        score_pred = self.head_reg(modality_bio.view(B, -1))
        if infer:
            return (logits_bio, score_pred)
        outputs = {'logits_bio': logits_bio, 'logits_fusion': logits_bio, 'feat_bio': modality_bio.view(B, -1), 'feat_graph': torch.zeros(B, 3 * self.proj_dim, device=device), 'logits_graph': torch.zeros(B, 2, device=device), 'score_pred': score_pred, 'cline_semantic': cline_semantic, 'weight_bio': torch.ones(B, 1, device=device), 'weight_graph': torch.ones(B, 1, device=device)}
        if self.use_cell_ae_decoder and self.training and (cline_recon is not None):
            outputs['cline_recon'] = cline_recon
        return outputs