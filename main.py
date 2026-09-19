import os
import sys
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['TRANSFORMERS_CACHE'] = './chemberta_local'
os.environ['HF_HOME'] = './chemberta_local'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import time
import logging
from datetime import datetime
from Model.confsyn_architecture import UncertaintyAwareSynergyNet, BioOnlySynergyNet
from Utils.utils import set_seed_all, EarlyStopping
from Utils.experiment_io import RunRecorder, entropy_from_prob, OOF_COLUMNS
from sklearn.model_selection import KFold, train_test_split
from Utils.loader_utils import define_dataloader
from Utils.data_prep import *
from Utils.GradNorm import GradNorm
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from prettytable import PrettyTable
from Model.uncertainty_loss import UncertaintyContrastiveLoss
import numpy as np
import pandas as pd
import torch
from Utils.graph_constrct import get_graph
from Utils.feature_utils import drug_cline_feature
from Utils.evaluation import metrics_graph
from Utils.ranking_loss import pairwise_ranking_loss
import torch.profiler as profiler
from Utils.precompute_chemberta import precompute_chemberta_embeddings
from typing import List, Tuple, Dict, Optional, Any
from Utils.hgt_utils import convert_homogeneous_to_hgt, NODE_TYPES, extract_node_indices
from Utils.pathway_graph import get_graph_with_pathway
import argparse
import json
import os
from torch.nn import HuberLoss
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from Model.unimodal_loss import UnimodalAuxiliaryLoss
device = torch.device('cuda:0')

def parse_main_args():
    parser = argparse.ArgumentParser(description='ConfSyn Training', add_help=False)
    parser.add_argument('--exp-id', type=str, default=None, help='Experiment ID')
    parser.add_argument('--alpha', type=float, default=7, help='对比损失权重')
    parser.add_argument('--beta', type=float, default=0.0, help='对比损失权重')
    parser.add_argument('--gamma-reg', type=float, default=0.5, dest='gamma_reg', help='回归损失权重')
    parser.add_argument('--gamma-uni', type=float, default=0.5, dest='gamma_uni', help='单模态辅助损失权重 (兼容旧参数)')
    parser.add_argument('--gamma-uni-bio', type=float, default=None, dest='gamma_uni_bio', help='生物模态辅助损失权重 (若为 None 则使用 gamma_uni)')
    parser.add_argument('--gamma-uni-graph', type=float, default=None, dest='gamma_uni_graph', help='图模态辅助损失权重 (若为 None 则使用 gamma_uni)')
    parser.add_argument('--gamma-recon', type=float, default=0.05, dest='gamma_recon', help='Cell Line AE 重建损失')
    parser.add_argument('--lambda-entropy', type=float, default=1.0, dest='lambda_entropy', help='熵温度系数')
    parser.add_argument('--baseline-mode', action='store_true', help='Disable uncertainty weighting for baseline check (lambda_entropy=0)')
    parser.add_argument('--learning-rate', type=float, default=0.0001, dest='learning_rate', help='学习率')
    parser.add_argument('--bio-lr-multiplier', type=float, default=5.0, dest='bio_lr_multiplier', help='生物分支学习率倍数 (相对于图分支，建议 5-10)')
    parser.add_argument('--proj-dim', type=int, default=256)
    parser.add_argument('--hgt-dropout', type=float, default=0.2, dest='hgt_dropout', help='HGT dropout')
    parser.add_argument('--hgt-heads', type=int, default=4)
    parser.add_argument('--hgt-layers', type=int, default=2)
    parser.add_argument('--hgt-out-channels', type=int, default=768)
    parser.add_argument('--use-pca', action='store_true', help='Use PCA for cell line data instead of CellLineAE')
    parser.add_argument('--use-hvg', action='store_true', help='使用高变异基因')
    parser.add_argument('--top-k-genes', type=int, default=5000)
    parser.add_argument('--cell-dropout', type=float, default=0.2, help='Cell Line Encoder dropout')
    parser.add_argument('--cell-hidden-dim', type=int, default=512)
    parser.add_argument('--use-cell-ae-decoder', action='store_true')
    parser.add_argument('--dae-noise-std', type=float, default=0.0, help='DAE noise standard deviation')
    parser.add_argument('--fusion-type', type=str, default='gate', help='融合类型：gate (默认，双向注意力) | bio_residual (Bio-preserving) | concat')
    parser.add_argument('--fusion-attn-direction', type=str, default='bio_query', dest='fusion_attn_direction', help='融合注意力方向：bio_query (默认, Bio 查询 Graph) | graph_query (Graph 查询 Bio)')
    parser.add_argument('--record-grad-norm', action='store_true', help='记录 bio/graph 分支的梯度范数（会增加训练时间）')
    parser.add_argument('--use-rgm', action='store_true', help='启用 Rescaled Gradient Modulation (RGM) — 平衡 bio/graph 分支梯度')
    parser.add_argument('--use-r-drop', action='store_true')
    parser.add_argument('--drug-encoder-unfreeze-last-n', type=int, default=0)
    parser.add_argument('--use-pathway', action='store_true')
    parser.add_argument('--pathway-dim', type=int, default=50)
    parser.add_argument('--pathway-dropout', type=float, default=0.2)
    parser.add_argument('--use-pathway-graph', action='store_true', help='将 pathway 作为节点加入异构图 (而不是仅在 bio 分支)')
    parser.add_argument('--pathway-gmt-path', type=str, default='./Data/h.all.v2026.1.Hs.symbols.gmt', help='Hallmark GMT 文件路径')
    parser.add_argument('--cell-pathway-top-k', type=int, default=10, help='每个细胞系连接的 top-k 通路 (基于活性)')
    parser.add_argument('--pathway-cell-activity-path', type=str, default=None, help='预计算的细胞通路活性矩阵路径')
    parser.add_argument('--use-cond-readout', action='store_true', help='使用 cell-conditioned pooling 替代简单节点抽取')
    parser.add_argument('--use-graph-anchor', action='store_true', help='使用 graph anchor fusion 替代 cross-attn fusion')
    parser.add_argument('--lambda-kd', type=float, default=0.5, dest='lambda_kd', help='KD 损失权重 (graph anchor 模式)')
    parser.add_argument('--lambda-router', type=float, default=0.0, dest='lambda_router', help='[已弃用] Router BCE 损失权重。Router 通过 CE loss 端到端学习，不再单独监督')
    parser.add_argument('--disable-cell-full', action='store_true')
    parser.add_argument('--disable-cell-bio', action='store_true')
    parser.add_argument('--shuffle-cell-train', action='store_true')
    parser.add_argument('--shuffle-cell-seed', type=int, default=42, help='Random seed for cell shuffle')
    parser.add_argument('--graph-drop-prob', type=float, default=0.0, help='训练时随机 drop graph 分支特征的概率，防止 graph 主导')
    parser.add_argument('--bio-cell-scale', type=float, default=1.0)
    parser.add_argument('--bio-cell-drop-prob', type=float, default=0.0, help='训练时随机 drop bio 分支中 cell 特征的概率，增强鲁棒性')
    parser.add_argument('--final-bio-weight', type=float, default=0.0, help='Bio 分支 logits 在最终输出中的残差权重')
    parser.add_argument('--final-graph-weight', type=float, default=0.0, help='Graph 分支 logits 在最终输出中的残差权重')
    parser.add_argument('--lambda-rank', type=float, default=0.1, dest='lambda_rank', help='Pairwise Ranking Loss 权重 (建议扫描 0.05, 0.1, 0.2)')
    parser.add_argument('--rank-margin', type=float, default=1.0, dest='rank_margin', help='Margin Ranking 的间隔参数')
    parser.add_argument('--rank-temp', type=float, default=1.0, dest='rank_temp', help='Logistic Ranking 的温度系数')
    parser.add_argument('--rank-mode', type=str, default='logistic', dest='rank_mode', help='Ranking Loss 模式：logistic | margin')
    parser.add_argument('--use-gradnorm', action='store_true', help='启用 GradNorm')
    parser.add_argument('--gradnorm-alpha', type=float, default=1.5, help='GradNorm alpha 参数')
    parser.add_argument('--gradnorm-warmup', type=int, default=5, help='GradNorm 预热轮数')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--batch-size',type=int,default=768,dest='batch_size',help='Training batch size')
    parser.add_argument('--dataset', type=str, default='DrugCombDB', choices=['DrugCombDB', 'OncologyScreen'], help='数据集')
    parser.add_argument('--split-seed', type=int, default=0, dest='split_seed', help='数据划分种子：决定 test 划分与 5 折 KFold，所有 train seed 共用')
    parser.add_argument('--train-seed', type=int, default=None, dest='train_seed', help='训练随机性种子（初始化/dropout/shuffle），默认等于 split_seed')
    parser.add_argument('--variant', type=str, default='full', help='实验变体标签，仅用于输出目录命名与 config.json')
    parser.add_argument('--no-deterministic', action='store_true', dest='no_deterministic', help='关闭确定性模式（默认开启，用于保证同 seed 可复现）')
    parser.add_argument('--strict-deterministic', action='store_true', dest='strict_deterministic', help='额外开启 torch.use_deterministic_algorithms（显存约 3 倍，hgt_out_channels=768 时会 OOM）')
    parser.add_argument('--profile', action='store_true', help='开启 torch profiler 并导出 chrome trace（默认关闭：会产生约 122MB 文件且拖慢首个 epoch）')
    parser.add_argument('--drop-checkpoints', action='store_true', dest='drop_checkpoints', help='每折评估完成后删除该折 checkpoint（每折约 305MB，批量运行时用于控制磁盘占用）')
    parser.add_argument('--early-stop-patience', type=int, default=15, help='早停耐心值')
    parser.add_argument('--folds', type=int, default=1)
    parser.add_argument('--cv-mode', type=int, nargs='+', default=[1], help='CV mode: 1=sample, 2=cell-line, 3=drug-pair')
    parser.add_argument('--ablation-mode', type=str, default=None, help='graph_only | bio_only | none')
    parser.add_argument('--output-dir', type=str, default=None, help='输出目录')
    parser.add_argument('--run-diagnosis', action='store_true', help='训练完成后运行 Gate Fusion 诊断实验')
    (args, unknown) = parser.parse_known_args()
    if args.use_pca and args.use_hvg:
        parser.error('--use_pca and --use_hvg cannot be used together.')
    if args.ablation_mode is not None:
        if args.ablation_mode.lower() == 'none':
            args.ablation_mode = None
        elif args.ablation_mode not in ['graph_only', 'bio_only']:
            parser.error('--ablation-mode error, must be graph_only | bio_only | None')
    return args

def compute_kl_loss(p, q, pad_mask=None):
    p_loss = F.kl_div(F.log_softmax(p, dim=-1), F.softmax(q, dim=-1), reduction='none')
    q_loss = F.kl_div(F.log_softmax(q, dim=-1), F.softmax(p, dim=-1), reduction='none')
    if pad_mask is not None:
        p_loss.masked_fill_(pad_mask, 0.0)
        q_loss.masked_fill_(pad_mask, 0.0)
    p_loss = p_loss.mean()
    q_loss = q_loss.mean()
    loss = (p_loss + q_loss) / 2
    return loss

def data_split(synergy, rd_seed=0):
    """Partition into CV pool and held-out test set.

    Uses a dedicated RandomState seeded only by rd_seed, so the partition is a
    pure function of the split seed: changing the training seed must not move a
    single sample (revision protocol: one partition, three training seeds).
    """
    rng = np.random.RandomState(rd_seed)
    synergy = np.array(synergy, copy=True)
    rng.shuffle(synergy)
    (synergy_cv_data, synergy_test) = train_test_split(synergy, test_size=0.1, random_state=rd_seed)
    rng.shuffle(synergy_cv_data)
    rng.shuffle(synergy_test)
    return (synergy_cv_data, synergy_test)

def _split_stats(synergy: np.ndarray) -> Dict[str, Any]:
    if synergy is None or len(synergy) == 0:
        return {'n_samples': 0, 'n_positive': 0, 'positive_ratio': None, 'n_drugs': 0, 'n_cell_lines': 0, 'n_drug_pairs': 0}
    labels = synergy[:, 3].astype(float)
    pairs = set()
    for (d1, d2) in synergy[:, :2].astype(int):
        pairs.add((min(d1, d2), max(d1, d2)))
    return {
        'n_samples': int(len(synergy)),
        'n_positive': int((labels >= 0.5).sum()),
        'positive_ratio': float((labels >= 0.5).mean()),
        'n_drugs': int(len(np.unique(synergy[:, :2].astype(int)))),
        'n_cell_lines': int(len(np.unique(synergy[:, 2].astype(int)))),
        'n_drug_pairs': int(len(pairs)),
    }

def build_fold_manifest(fold: int, synergy_train: np.ndarray, synergy_valid: np.ndarray, synergy_test: np.ndarray,
                        cv_mode: int, name_to_depmap: Dict, cell_idx_to_name: Dict,
                        node_counts: Optional[Dict]=None, edge_index_dict: Optional[Dict]=None,
                        train_edge_index_dict: Optional[Dict]=None,
                        reg_norm: Optional[Dict]=None) -> Dict:
    """Per-fold data partition record plus the graph audit Reviewer 1-2 asks for."""
    train_ids = set(synergy_train[:, :2].astype(int).reshape(-1).tolist())
    valid_ids = set(synergy_valid[:, :2].astype(int).reshape(-1).tolist())
    train_pairs = {(min(int(a), int(b)), max(int(a), int(b))) for (a, b) in synergy_train[:, :2].astype(int)}
    valid_pairs = {(min(int(a), int(b)), max(int(a), int(b))) for (a, b) in synergy_valid[:, :2].astype(int)}
    record = {
        'fold': fold,
        'cv_mode': cv_mode,
        'train': _split_stats(synergy_train),
        'valid': _split_stats(synergy_valid),
        'test': _split_stats(synergy_test),
        'held_out': {},
        'regression_normalisation': reg_norm,
    }
    if cv_mode == 2:
        train_cells = sorted(set(synergy_train[:, 2].astype(int).tolist()))
        valid_cells = sorted(set(synergy_valid[:, 2].astype(int).tolist()))
        record['held_out'] = {
            'held_out_cells': [cell_idx_to_name.get(c, str(c)) for c in valid_cells],
            'held_out_depmap_ids': [name_to_depmap.get(cell_idx_to_name.get(c, ''), None) for c in valid_cells],
            'n_held_out_cells': len(valid_cells),
            'train_cells': [cell_idx_to_name.get(c, str(c)) for c in train_cells],
        }
    elif cv_mode == 3:
        record['held_out'] = {
            'n_held_out_drug_pairs': len(valid_pairs - train_pairs),
            'n_held_out_drugs': len(valid_ids - train_ids),
            'held_out_drugs': sorted(valid_ids - train_ids),
        }
    if node_counts is not None and edge_index_dict is not None:
        full_edges = {str(k): int(v.shape[1]) for (k, v) in edge_index_dict.items()}
        audit = {
            'node_counts': {str(k): int(v) for (k, v) in node_counts.items()},
            'full_graph_edges': full_edges,
            'train_graph_edges': {str(k): int(v.shape[1]) for (k, v) in (train_edge_index_dict or edge_index_dict).items()},
            'graph_shared_across_folds': True,
            'graph_setting': 'fixed-background transductive graph (whole background graph is built once)',
            'held_out_entities_present_as_nodes_in_train_graph': True,
        }
        if cv_mode == 2:
            held = set(synergy_valid[:, 2].astype(int).tolist())
            incident = {}
            for (key, ei) in edge_index_dict.items():
                (src_type, _, dst_type) = key
                n = 0
                if src_type == 'cell':
                    n += int(np.isin(ei[0].cpu().numpy(), list(held)).sum())
                if dst_type == 'cell':
                    n += int(np.isin(ei[1].cpu().numpy(), list(held)).sum())
                if n:
                    incident[str(key)] = n
            audit['held_out_cell_incident_edges_full_graph'] = incident
            audit['held_out_cell_incident_edges_removed_in_train'] = bool(train_edge_index_dict is not None)
            audit['held_out_embedding_frozen_in_train'] = False
        record['graph_audit'] = audit
    return record

def prepare_pca_features_for_fold(gene_matrix, n_components=68, fit_indices=None, pre_sdcaled=False):
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    if fit_indices is None:
        fit_indices = list(range(gene_matrix.shape[0]))
    if pre_sdcaled:
        pca = PCA(n_components=n_components)
        pca.fit(gene_matrix[fit_indices])
        pca_features = pca.transform(gene_matrix)
        return pca_features
    else:
        gene_fit = gene_matrix[fit_indices]
        scaler = StandardScaler()
        gene_scaled = scaler.fit_transform(gene_fit)
        pca = PCA(n_components=n_components)
        pca.fit(gene_scaled)
        gene_all_scaled = scaler.transform(gene_matrix)
        pca_features = pca.transform(gene_all_scaled)
        return pca_features

def convert_to_hgt_format(graph_data, node_types: List[str], edge_type_mapping: Dict):
    x_dict = {}
    offset = 0
    for node_type in node_types:
        pass
    edge_index_dict = {}
    for ((src, rel, dst), type_id) in edge_type_mapping.items():
        mask = graph_data.edge_type == type_id
        edge_index_dict[src, rel, dst] = graph_data.edge_index[:, mask]
    return (x_dict, edge_index_dict)

def extract_reg_scores(synergy_subset, full_reg_array):
    scores = []
    for row in synergy_subset:
        (d1, d2, c) = (int(row[0]), int(row[1]), int(row[2]))
        mask = (full_reg_array[:, 0] == d1) & (full_reg_array[:, 1] == d2) & (full_reg_array[:, 2] == c)
        if mask.any():
            scores.append(full_reg_array[mask][0, 3])
        else:
            scores.append(0.0)
    return np.array(scores)

def train(train_loader, model, mmloss, uniloss, graph_data, optimizer, scaler, device, scheduler, alpha, beta, gamma_reg, gamma_recon, lambda_entropy, logger, epoch, node_counts, gamma_uni_bio=0.5, gamma_uni_graph=0.5, use_r_drop=False, use_hgt=False, x_dict_hgt: Optional[Dict[str, torch.Tensor]]=None, edge_index_dict_hgt: Optional[Dict[Tuple[str, str, str], torch.Tensor]]=None, use_gradnorm=False, gradnorm_alpha=1.5, gradnorm_warmup_epochs=5, ablation_mode: Optional[str]=None, lambda_rank=0.0, rank_margin=1.0, rank_temp=1.0, rank_mode='logistic', lambda_kd=0.0, lambda_router=0.0):
    model.train()
    (true_ls, pre_ls) = ([], [])
    total_loss_epoch = 0.0
    num_batches = len(train_loader)
    if ablation_mode is not None:
        use_gradnorm = False
    gradnorm = None
    gradnorm_optimizer = None
    if use_gradnorm and epoch >= gradnorm_warmup_epochs:
        task_names = ['fusion', 'bio', 'graph', 'contrastive', 'regression']
        gradnorm = GradNorm(task_names=task_names, alpha=gradnorm_alpha, device=device)
        gradnorm_optimizer = torch.optim.Adam(gradnorm.get_weight_parameters(), lr=0.01)
        logger.info(f'🔧 GradNorm activated (alpha={gradnorm_alpha}, warmup={gradnorm_warmup_epochs})')
        gradnorm.initialized = False
    profiler = None
    if epoch == 0 and args.profile:
        profiler = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA], schedule=torch.profiler.schedule(wait=0, warmup=2, active=5, repeat=1), record_shapes=True, with_stack=True)
        profiler.start()
    graph_emb = None
    task_grad_norms = {}
    task_losses = {}
    rgm_scale_sum = 0.0
    rgm_batch_count = 0
    for (batch_idx, batch) in enumerate(train_loader):
        if profiler and batch_idx >= 7:
            profiler.stop()
            logger.info(profiler.key_averages().table(sort_by='cuda_time_total', row_limit=15))
            profiler.export_chrome_trace(f'trace_epoch{epoch}_batch{batch_idx}.json')
            profiler = None
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for (k, v) in batch.items()}
        optimizer.zero_grad()
        with torch.autocast(device_type='cuda', enabled=True):
            cline_features = batch['cline_features']
            if args.disable_cell_full:
                cline_features = torch.zeros_like(cline_features)
            forward_kwargs = dict(graph=graph_data, index=batch['graph_index'], drug1_ids=batch.get('drug1_ids') if ablation_mode != 'graph_only' else None, drug1_mask=batch.get('drug1_mask') if ablation_mode != 'graph_only' else None, drug2_ids=batch.get('drug2_ids') if ablation_mode != 'graph_only' else None, drug2_mask=batch.get('drug2_mask') if ablation_mode != 'graph_only' else None, drug1_emb=batch.get('drug1_emb') if ablation_mode != 'graph_only' else None, drug2_emb=batch.get('drug2_emb') if ablation_mode != 'graph_only' else None, cline_features=batch['cline_features'] if ablation_mode != 'graph_only' else None, pathway_features=batch.get('pathway_features') if ablation_mode != 'graph_only' else None, label=batch['labels'], graph_emb=None, x_dict=x_dict_hgt if use_hgt else None, edge_index_dict=edge_index_dict_hgt if use_hgt else None, node_counts=node_counts if use_hgt else None)
            if args.disable_cell_bio:
                forward_kwargs['disable_cell'] = args.disable_cell_bio
            outputs_0 = model(**forward_kwargs)
            logits_fusion_0 = outputs_0['logits_fusion']
            logits_bio_0 = outputs_0['logits_bio']
            logits_graph_0 = outputs_0['logits_graph']
            feat_bio_0 = outputs_0['feat_bio']
            feat_graph_0 = outputs_0['feat_graph']
            score_pred_0 = outputs_0['score_pred']
            weight_bio = outputs_0['weight_bio']
            weight_graph = outputs_0['weight_graph']
            cline_semantic = outputs_0['cline_semantic']
            if use_r_drop:
                outputs_1 = model(**forward_kwargs)
                logits_fusion_1 = outputs_1['logits_fusion']
            if ablation_mode is None:
                if args.use_graph_anchor:
                    logits_fusion_0 = outputs_0['logits_final']
                    ce_loss_fusion = F.cross_entropy(logits_fusion_0, batch['labels'])
                    task_losses['fusion'] = ce_loss_fusion.item()
                    logits_graph_anchor = outputs_0.get('logits_graph_anchor', logits_graph_0)
                    logits_bio_anchor = outputs_0.get('logits_bio_anchor', logits_bio_0)
                    ce_loss_bio = F.cross_entropy(logits_bio_anchor, batch['labels'])
                    ce_loss_graph = F.cross_entropy(logits_graph_anchor, batch['labels'])
                    task_losses['bio'] = ce_loss_bio.item()
                    task_losses['graph'] = ce_loss_graph.item()
                    router_score = outputs_0.get('router_score', None)
                    router_loss = torch.tensor(0.0, device=device)
                    if router_score is not None and lambda_router > 0.0:
                        router_loss = torch.tensor(0.0, device=device)
                    task_losses['router'] = router_loss.item()
                    kd_loss = torch.tensor(0.0, device=device)
                    if lambda_kd > 0.0:
                        prob_graph = F.softmax(logits_graph_anchor, dim=1)
                        prob_final = F.log_softmax(logits_fusion_0, dim=1)
                        kd_loss = F.kl_div(prob_final, prob_graph, reduction='batchmean') * lambda_kd
                    task_losses['kd'] = kd_loss.item()
                    cl_loss = mmloss(feat_bio_0, feat_graph_0, logits_bio_anchor, logits_graph_anchor, batch['labels'], weight_bio=weight_bio, weight_graph=weight_graph)
                    task_losses['contrastive'] = cl_loss.item()
                else:
                    ce_loss_fusion = F.cross_entropy(logits_fusion_0, batch['labels'])
                    task_losses['fusion'] = ce_loss_fusion.item()
                    ce_loss_bio = F.cross_entropy(logits_bio_0, batch['labels'])
                    ce_loss_graph = F.cross_entropy(logits_graph_0, batch['labels'])
                    task_losses['bio'] = ce_loss_bio.item()
                    task_losses['graph'] = ce_loss_graph.item()
                    cl_loss = mmloss(feat_bio_0, feat_graph_0, logits_bio_0, logits_graph_0, batch['labels'], weight_bio=weight_bio, weight_graph=weight_graph)
                    task_losses['contrastive'] = cl_loss.item()
                    router_loss = torch.tensor(0.0, device=device)
                    kd_loss = torch.tensor(0.0, device=device)
                    task_losses['router'] = 0.0
                    task_losses['kd'] = 0.0
                recon_loss = torch.tensor(0.0, device=device)
                if 'cline_recon' in outputs_0 and outputs_0['cline_recon'] is not None:
                    cline_recon = outputs_0['cline_recon']
                    cline_raw = batch['cline_features']
                    recon_loss = F.mse_loss(cline_recon, cline_raw) * gamma_recon
                task_losses['recon'] = recon_loss.item()
                if use_r_drop:
                    kl_loss = compute_kl_loss(logits_fusion_0, logits_fusion_1)
                else:
                    kl_loss = torch.tensor(0.0, device=device)
                if 'synergy_scores' in batch and batch['synergy_scores'] is not None:
                    score_target = batch['synergy_scores'].squeeze()
                    score_pred = score_pred_0.squeeze()
                    reg_loss = torch.clamp(huber_loss_fn(score_pred, score_target), 0.0, 5.0)
                else:
                    reg_loss = torch.tensor(0.0, device=device)
                task_losses['regression'] = reg_loss.item()
                rank_loss = torch.tensor(0.0, device=device)
                if ablation_mode is None:
                    logits_target = logits_fusion_0
                elif ablation_mode == 'bio_only':
                    logits_target = logits_bio_0
                elif ablation_mode == 'graph_only':
                    logits_target = logits_graph_0
                else:
                    logits_target = logits_fusion_0
                if lambda_rank > 0.0:
                    rank_loss = pairwise_ranking_loss(logits=logits_target, labels=batch['labels'], margin=rank_margin, temperature=rank_temp, mode=rank_mode)
                    task_losses['ranking'] = rank_loss.item()
                else:
                    task_losses['ranking'] = 0.0
                if use_gradnorm and epoch >= gradnorm_warmup_epochs and (gradnorm is not None):
                    gradnorm_weights = gradnorm.compute_loss_weights(current_losses=task_losses, grad_norms=task_grad_norms if task_grad_norms else {k: 1.0 for k in task_losses})
                    w_fusion = gradnorm_weights.get('fusion', 1.0)
                    w_bio = gradnorm_weights.get('bio', 1.0)
                    w_graph = gradnorm_weights.get('graph', 1.0)
                    w_cl = gradnorm_weights.get('contrastive', 1.0)
                    w_reg = gradnorm_weights.get('regression', 1.0)
                    w_recon = gradnorm_weights.get('recon', 1.0)
                    w_rank = gradnorm_weights.get('ranking', 1.0)
                    loss = w_fusion * ce_loss_fusion + gamma_uni_bio * w_bio * ce_loss_bio + gamma_uni_graph * w_graph * ce_loss_graph + alpha * kl_loss + beta * w_cl * cl_loss + gamma_reg * w_reg * reg_loss + lambda_rank * w_rank * rank_loss
                    if outputs_0['cline_recon'] is not None:
                        loss += gamma_recon * w_recon * recon_loss
                else:
                    loss = ce_loss_fusion + gamma_uni_bio * ce_loss_bio + gamma_uni_graph * ce_loss_graph + alpha * kl_loss + beta * cl_loss + gamma_reg * reg_loss + lambda_rank * rank_loss + lambda_kd * kd_loss
                    if 'cline_recon' in outputs_0 and outputs_0['cline_recon'] is not None:
                        loss += gamma_recon * recon_loss
            elif ablation_mode == 'bio_only':
                logits_target = outputs_0['logits_bio']
                feat_target = outputs_0['feat_bio']
                ce_loss_fusion = None
                ce_loss_bio = F.cross_entropy(logits_target, batch['labels'])
                ce_loss_graph = None
                cl_loss = torch.tensor(0.0, device=device)
                if use_r_drop:
                    kl_loss = torch.tensor(0.0, device=device)
                else:
                    kl_loss = torch.tensor(0.0, device=device)
                if 'synergy_scores' in batch and batch['synergy_scores'] is not None:
                    score_target = batch['synergy_scores'].squeeze()
                    score_pred = outputs_0['score_pred'].squeeze()
                    reg_loss = torch.clamp(huber_loss_fn(score_pred, score_target), 0.0, 5.0)
                else:
                    reg_loss = torch.tensor(0.0, device=device)
                recon_loss = torch.tensor(0.0, device=device)
                if 'cline_recon' in outputs_0 and outputs_0['cline_recon'] is not None:
                    cline_recon = outputs_0['cline_recon']
                    cline_raw = batch['cline_features']
                    recon_loss = F.mse_loss(cline_recon, cline_raw) * gamma_recon
                loss = ce_loss_bio + gamma_reg * reg_loss
                if 'cline_recon' in outputs_0 and outputs_0['cline_recon'] is not None:
                    loss += gamma_recon * recon_loss
            elif ablation_mode == 'graph_only':
                logits_target = outputs_0['logits_graph']
                feat_target = outputs_0['feat_graph']
                ce_loss_fusion = None
                ce_loss_bio = None
                ce_loss_graph = F.cross_entropy(logits_target, batch['labels'])
                cl_loss = torch.tensor(0.0, device=device)
                kl_loss = torch.tensor(0.0, device=device)
                if 'synergy_scores' in batch and batch['synergy_scores'] is not None:
                    score_target = batch['synergy_scores'].squeeze()
                    score_pred = outputs_0['score_pred'].squeeze()
                    reg_loss = torch.clamp(huber_loss_fn(score_pred, score_target), 0.0, 5.0)
                else:
                    reg_loss = torch.tensor(0.0, device=device)
                loss = ce_loss_graph + gamma_reg * reg_loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm_bio = 0.0
            grad_norm_graph = 0.0
            grad_norm_other = 0.0
            if args.record_grad_norm:
                for (name, param) in model.named_parameters():
                    if param.grad is not None:
                        grad_norm = param.grad.norm(2).item() ** 2
                        if 'bio_interaction' in name or 'head_bio' in name or 'cell_encoder' in name or ('drug_semantic_enc' in name) or ('cell_gene_enc' in name):
                            grad_norm_bio += grad_norm
                        elif 'graph_encoder' in name or 'graph_interaction' in name or 'head_graph' in name or ('hgt_proj' in name):
                            grad_norm_graph += grad_norm
                        else:
                            grad_norm_other += grad_norm
                grad_norm_bio = np.sqrt(grad_norm_bio)
                grad_norm_graph = np.sqrt(grad_norm_graph)
                grad_norm_other = np.sqrt(grad_norm_other)
            if use_gradnorm and epoch >= gradnorm_warmup_epochs and (gradnorm is not None):
                task_grad_norms = {}
                for task_name in gradnorm.task_names:
                    grad_norm = 0.0
                    for param in model.parameters():
                        if param.grad is not None:
                            grad_norm += param.grad.norm(2).item() ** 2
                    task_grad_norms[task_name] = np.sqrt(grad_norm)
                gradnorm_loss = gradnorm.compute_gradnorm_loss(task_grad_norms, task_losses)
                gradnorm_optimizer.zero_grad()
                gradnorm_loss.backward()
                gradnorm_optimizer.step()
            if args.use_rgm and ablation_mode is None:
                graph_grads = []
                bio_grads = []
                graph_param_list = []
                bio_param_list = []
                for (name, param) in model.named_parameters():
                    if param.grad is None:
                        continue
                    if any((kw in name for kw in ['graph_encoder', 'graph_interaction', 'head_graph', 'hgt_proj'])):
                        graph_grads.append(param.grad.view(-1))
                        graph_param_list.append(param)
                    elif any((kw in name for kw in ['bio_interaction', 'head_bio', 'cell_encoder', 'drug_semantic_enc', 'cell_gene_enc'])):
                        bio_grads.append(param.grad.view(-1))
                        bio_param_list.append(param)
                if len(graph_grads) > 0 and len(bio_grads) > 0:
                    g_graph = torch.norm(torch.cat(graph_grads)).item()
                    g_bio = torch.norm(torch.cat(bio_grads)).item()
                    if g_bio > 1e-08 and g_graph > 1e-08:
                        batch_scale = g_graph / (g_bio + 1e-08)
                        rgm_scale_sum += batch_scale
                        rgm_batch_count += 1
                        for param in bio_param_list:
                            if param.grad is not None:
                                param.grad.data.mul_(batch_scale)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
        total_loss_epoch += loss.item()
        true_ls.extend(batch['labels'].cpu().numpy().tolist())
        pred_prob_fusion = F.softmax(logits_fusion_0.detach().float(), dim=1)[:, 1]
        pre_ls.append(pred_prob_fusion)
        if ablation_mode is None:
            pred_prob_bio = F.softmax(logits_bio_0.detach().float(), dim=1)[:, 1]
            pred_prob_graph = F.softmax(logits_graph_0.detach().float(), dim=1)[:, 1]
            if 'pred_prob_bio_ls' not in locals():
                pred_prob_bio_ls = []
                pred_prob_graph_ls = []
            pred_prob_bio_ls.append(pred_prob_bio)
            pred_prob_graph_ls.append(pred_prob_graph)
        if batch_idx == 0:
            if ablation_mode is None:
                logger.info(f'Epoch {epoch} Batch {batch_idx}/{num_batches} | CE: {ce_loss_fusion.item():.4f} KL: {kl_loss.item():.4f} CL: {cl_loss.item():.4f}  Rank: {rank_loss.item():.4f} | REG: {reg_loss.item():.4f} UNI_BIO: {ce_loss_bio.item():.4f} UNI_GRAPH: {ce_loss_graph.item():.4f} RECON: {recon_loss.item():.4f} Loss: {loss.item():.4f}')
            elif ablation_mode == 'graph_only':
                logger.info(f'Epoch {epoch} Batch {batch_idx}/{num_batches}  | CE_GRAPH: {ce_loss_graph.item():.4f} | REG: {reg_loss.item():.4f} Loss: {loss.item():.4f} ')
            elif ablation_mode == 'bio_only':
                logger.info(f'Epoch {epoch} Batch {batch_idx}/{num_batches}  | CE_BIO: {ce_loss_bio.item():.4f} | REG: {reg_loss.item():.4f} RECON: {recon_loss.item():.4f} Loss: {loss.item():.4f}')
        if profiler:
            profiler.step()
    if profiler:
        profiler.stop()
        logger.info(profiler.key_averages().table(sort_by='cuda_time_total', row_limit=15))
    avg_loss = total_loss_epoch / num_batches
    logger.info(f'Epoch {epoch} completed | Avg Loss: {avg_loss:.4f}')
    if ablation_mode is None and args.record_grad_norm:
        log_msg = f'📊 Gradient Norms | Bio: {grad_norm_bio:.4f} | Graph: {grad_norm_graph:.4f} | Other (Fusion/Reg/etc): {grad_norm_other:.4f} | Ratio Bio/Graph: {grad_norm_bio / (grad_norm_graph + 1e-08):.2f}'
        if args.use_rgm and rgm_batch_count > 0:
            avg_rgm_scale = rgm_scale_sum / rgm_batch_count
            log_msg += f' | RGM Scale: {avg_rgm_scale:.2f}x (applied to {rgm_batch_count}/{num_batches} batches)'
        logger.info(log_msg)
    elif args.use_rgm and rgm_batch_count > 0:
        avg_rgm_scale = rgm_scale_sum / rgm_batch_count
        logger.info(f'🔧 RGM Applied | Avg Bio Gradient Scaled: {avg_rgm_scale:.2f}x (applied to {rgm_batch_count}/{num_batches} batches)')
    pre_ls = torch.cat(pre_ls, dim=0)
    y_pred = (pre_ls.cpu().numpy() > 0.5).astype(int)
    (ACC, BACC, Prec, Rec, F1, roc_auc, mcc, kappa, ap) = metrics_graph(true_ls, y_pred, pre_ls.cpu().numpy())
    if ablation_mode is None and 'pred_prob_bio_ls' in locals():
        pred_prob_bio = torch.cat(pred_prob_bio_ls, dim=0).cpu().numpy()
        pred_prob_graph = torch.cat(pred_prob_graph_ls, dim=0).cpu().numpy()
        from sklearn.metrics import roc_auc_score
        true_np = np.array(true_ls)
        auc_bio = roc_auc_score(true_np, pred_prob_bio)
        auc_graph = roc_auc_score(true_np, pred_prob_graph)
        auc_fusion = roc_auc
        logger.info(f'📊 Epoch {epoch} AUC Breakdown: Bio={auc_bio:.4f}, Graph={auc_graph:.4f}, Fusion={auc_fusion:.4f}')
        return (ACC, BACC, Prec, Rec, F1, roc_auc, mcc, kappa, ap, avg_loss)
    else:
        return (ACC, BACC, Prec, Rec, F1, roc_auc, mcc, kappa, ap, avg_loss)

def test(validLoader, model, graph_data, node_counts, use_hgt=False, use_cache=False, x_dict_hgt: Optional[Dict[str, torch.Tensor]]=None, edge_index_dict_hgt: Optional[Dict[Tuple[str, str, str], torch.Tensor]]=None, reg_mean=None, reg_std=None, ablation_mode: Optional[str]=None, logger=None, use_graph_anchor=False, collect_diagnostics=False, collect_records=False):
    from Model.graph_anchor_fusion import DiagnosticMetrics
    model.eval()
    (true_ls, pre_ls) = ([], [])
    (score_preds, score_targets) = ([], [])
    pred_prob_bio_ls = []
    pred_prob_graph_ls = []
    pred_prob_fusion_ls = []
    rec = {'graph_index': [], 'label': [], 'score': [], 'fusion': [], 'bio': [], 'graph': [], 'weight_bio': [], 'weight_graph': [], 'gate': []} if collect_records else None
    diagnostics = None
    if use_graph_anchor and collect_diagnostics:
        diagnostics = DiagnosticMetrics(device=str(device))
    graph_data = graph_data.to(device)
    graph_emb = None
    if use_cache and (ablation_mode is None or ablation_mode == 'graph_only'):
        with torch.no_grad():
            if use_hgt and x_dict_hgt is not None and (edge_index_dict_hgt is not None):
                graph_emb = model.graph_encoder(x_dict_hgt, edge_index_dict_hgt)
            else:
                graph_emb = model.graph_encoder(graph_data.x, graph_data.edge_index, graph_data.edge_type)
    with torch.no_grad():
        for batch in validLoader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for (k, v) in batch.items()}
            forward_kwargs = dict(graph=graph_data, index=batch['graph_index'], drug1_ids=batch.get('drug1_ids') if ablation_mode != 'graph_only' else None, drug1_mask=batch.get('drug1_mask') if ablation_mode != 'graph_only' else None, drug2_ids=batch.get('drug2_ids') if ablation_mode != 'graph_only' else None, drug2_mask=batch.get('drug2_mask') if ablation_mode != 'graph_only' else None, cline_features=batch['cline_features'] if ablation_mode != 'graph_only' else None, pathway_features=batch.get('pathway_features') if ablation_mode != 'graph_only' else None, drug1_emb=batch.get('drug1_emb'), drug2_emb=batch.get('drug2_emb'), label=batch.get('labels'), graph_emb=graph_emb if use_cache else None, x_dict=x_dict_hgt if use_hgt else None, edge_index_dict=edge_index_dict_hgt if use_hgt else None, node_counts=node_counts if use_hgt else None)
            outputs = model(**forward_kwargs)
            if ablation_mode == 'bio_only':
                logits = outputs['logits_bio']
                pred_prob = F.softmax(logits.cpu().detach(), dim=1)[:, 1]
            elif ablation_mode == 'graph_only':
                logits = outputs['logits_graph']
                pred_prob = F.softmax(logits.cpu().detach(), dim=1)[:, 1]
            else:
                logits = outputs['logits_fusion']
                if 'logits_bio' in outputs and outputs['logits_bio'] is not None:
                    pred_prob_bio = F.softmax(outputs['logits_bio'].cpu().detach(), dim=1)[:, 1]
                    pred_prob_bio_ls.append(pred_prob_bio)
                if 'logits_graph' in outputs and outputs['logits_graph'] is not None:
                    pred_prob_graph = F.softmax(outputs['logits_graph'].cpu().detach(), dim=1)[:, 1]
                    pred_prob_graph_ls.append(pred_prob_graph)
                pred_prob_fusion = F.softmax(logits.cpu().detach(), dim=1)[:, 1]
                pred_prob_fusion_ls.append(pred_prob_fusion)
                pred_prob = pred_prob_fusion
            assert logits is not None and logits.numel() > 0, f'logits is None or empty for ablation_mode={ablation_mode}'
            true_ls += batch['labels'].cpu().detach().numpy().tolist()
            pre_ls.append(pred_prob)
            if rec is not None:
                rec['graph_index'].append(batch['graph_index'].cpu().detach().numpy())
                rec['label'].append(batch['labels'].cpu().detach().numpy())
                rec['fusion'].append(pred_prob_fusion.cpu().detach().numpy() if pred_prob_fusion_ls else pred_prob.cpu().detach().numpy())
                rec['bio'].append(pred_prob_bio_ls[-1].cpu().detach().numpy() if pred_prob_bio_ls else np.full(len(pred_prob), np.nan))
                rec['graph'].append(pred_prob_graph_ls[-1].cpu().detach().numpy() if pred_prob_graph_ls else np.full(len(pred_prob), np.nan))
                if 'weight_bio' in outputs and outputs['weight_bio'] is not None:
                    rec['weight_bio'].append(outputs['weight_bio'].cpu().detach().reshape(-1).numpy())
                    rec['weight_graph'].append(outputs['weight_graph'].cpu().detach().reshape(-1).numpy())
                else:
                    rec['weight_bio'].append(np.full(len(pred_prob), np.nan))
                    rec['weight_graph'].append(np.full(len(pred_prob), np.nan))
                gate = getattr(getattr(model, 'conf_fusion', None), 'last_gate', None)
                if gate is not None and gate.shape[0] == len(pred_prob):
                    rec['gate'].append(gate.cpu().detach().mean(dim=1).numpy())
                else:
                    rec['gate'].append(np.full(len(pred_prob), np.nan))
                if 'synergy_scores' in batch:
                    raw = batch['synergy_scores'].cpu().detach().numpy().reshape(-1)
                    rec['score'].append(raw * reg_std + reg_mean if (reg_mean is not None and reg_std is not None) else raw)
            if diagnostics is not None:
                diagnostics.update_batch(logits_graph=outputs['logits_graph'].detach(), logits_bio=outputs['logits_bio'].detach(), logits_final=outputs['logits_final'].detach(), router_score=outputs['router_score'].detach(), labels=batch['labels'])
            if 'synergy_scores' in batch and 'score_pred' in outputs:
                score_preds.append(outputs['score_pred'].squeeze().cpu().numpy())
                score_targets.append(batch['synergy_scores'].squeeze().cpu().numpy())
        pre_ls = torch.cat(pre_ls, dim=0)
        y_pred = (pre_ls.cpu().numpy() > 0.5).astype(int)
        (ACC, BACC, Prec, Rec, F1, roc_auc, mcc, kappa, ap) = metrics_graph(true_ls, y_pred, pre_ls.cpu().numpy())
        if ablation_mode is None and pred_prob_bio_ls and pred_prob_graph_ls:
            from sklearn.metrics import roc_auc_score
            true_np = np.array(true_ls)
            pred_prob_bio = torch.cat(pred_prob_bio_ls, dim=0).cpu().numpy()
            pred_prob_graph = torch.cat(pred_prob_graph_ls, dim=0).cpu().numpy()
            pred_prob_fusion = torch.cat(pred_prob_fusion_ls, dim=0).cpu().numpy()
            auc_bio = roc_auc_score(true_np, pred_prob_bio)
            auc_graph = roc_auc_score(true_np, pred_prob_graph)
            auc_fusion = roc_auc_score(true_np, pred_prob_fusion)
            if logger:
                logger.info(f'📊 Test AUC Breakdown: Bio={auc_bio:.4f}, Graph={auc_graph:.4f}, Fusion={auc_fusion:.4f}')
        reg_metrics = None
        if score_preds and score_targets:
            from scipy.stats import pearsonr, spearmanr
            from sklearn.metrics import mean_squared_error, mean_absolute_error
            import math
            sp = np.concatenate(score_preds)
            st = np.concatenate(score_targets)
            (pcc, _) = pearsonr(sp, st)
            (scc, _) = spearmanr(sp, st)
            n = len(sp)
            concordant = 0.0
            total_pairs = 0
            for _start in range(0, n, 1024):
                _stop = min(_start + 1024, n)
                sp_i, st_i = sp[_start:_stop, None], st[_start:_stop, None]
                sp_j, st_j = sp[None, :], st[None, :]
                _m = (np.arange(n)[None, :] > np.arange(_start, _stop)[:, None]) & (st_i != st_j)
                total_pairs += int(_m.sum())
                concordant += float(((((sp_i > sp_j) & (st_i > st_j)) |
                                      ((sp_i < sp_j) & (st_i < st_j))) & _m).sum())
                concordant += 0.5 * float(((sp_i == sp_j) & _m).sum())
            ci = concordant / total_pairs if total_pairs > 0 else 0.0
            if reg_mean is not None and reg_std is not None:
                sp_orig = sp * reg_std + reg_mean
                st_orig = st * reg_std + reg_mean
            else:
                (sp_orig, st_orig) = (sp, st)
            mse = mean_squared_error(st_orig, sp_orig)
            rmse = math.sqrt(mse)
            mae = mean_absolute_error(st_orig, sp_orig)
            reg_metrics = {'RMSE': float(rmse), 'MAE': float(mae), 'PCC': float(pcc), 'SCC': float(scc), 'CI': float(ci)}
            if logger:
                logger.info(f'📊 Regression Metrics: RMSE={rmse:.4f}, MAE={mae:.4f}, PCC={pcc:.4f}, SCC={scc:.4f}, CI={ci:.4f}')
        diag_results = None
        if diagnostics is not None:
            diag_results = diagnostics.compute()
        records = None
        if rec is not None:
            import pandas as _pd
            gi = np.concatenate(rec['graph_index'], axis=0) if rec['graph_index'] else np.zeros((0, 3), dtype=int)
            n_rec = len(gi)
            fusion_np = np.concatenate(rec['fusion']) if rec['fusion'] else np.zeros(0)
            bio_np = np.concatenate(rec['bio']) if rec['bio'] else np.zeros(0)
            graph_np = np.concatenate(rec['graph']) if rec['graph'] else np.zeros(0)
            pred_z = np.concatenate(score_preds) if score_preds else np.full(n_rec, np.nan)
            if reg_mean is not None and reg_std is not None and len(pred_z):
                pred_raw = pred_z * reg_std + reg_mean
            else:
                pred_raw = pred_z
            records = _pd.DataFrame({
                'row_in_fold': np.arange(n_rec),
                'drug1': gi[:, 0] if n_rec else np.zeros(0, dtype=int),
                'drug2': gi[:, 1] if n_rec else np.zeros(0, dtype=int),
                'cell_line': gi[:, 2] if n_rec else np.zeros(0, dtype=int),
                'label': np.concatenate(rec['label']) if rec['label'] else np.zeros(0),
                'synergy_score': np.concatenate(rec['score']) if rec['score'] else np.full(n_rec, np.nan),
                'fusion_prob': fusion_np,
                'bio_prob': bio_np,
                'graph_prob': graph_np,
                'regression_pred': pred_raw,
                'regression_pred_z': pred_z,
                'bio_entropy': entropy_from_prob(bio_np) if len(bio_np) else np.full(n_rec, np.nan),
                'graph_entropy': entropy_from_prob(graph_np) if len(graph_np) else np.full(n_rec, np.nan),
                'bio_weight': np.concatenate(rec['weight_bio']) if rec['weight_bio'] else np.full(n_rec, np.nan),
                'graph_weight': np.concatenate(rec['weight_graph']) if rec['weight_graph'] else np.full(n_rec, np.nan),
                'gate_mean': np.concatenate(rec['gate']) if rec['gate'] else np.full(n_rec, np.nan),
            })
        return ([ACC, BACC, Prec, Rec, F1, roc_auc, mcc, kappa, ap], y_pred, diag_results, reg_metrics, records)
if __name__ == '__main__':
    args = parse_main_args()
    logger = logging.getLogger('ConfSyn')
    logger.setLevel(logging.INFO)
    alpha = args.alpha
    beta = args.beta
    gamma_reg = args.gamma_reg
    gamma_uni = args.gamma_uni
    gamma_recon = args.gamma_recon
    if args.gamma_uni_bio is not None:
        gamma_uni_bio = args.gamma_uni_bio
    else:
        gamma_uni_bio = gamma_uni
    if args.gamma_uni_graph is not None:
        gamma_uni_graph = args.gamma_uni_graph
    else:
        gamma_uni_graph = gamma_uni
    bio_lr_multiplier = args.bio_lr_multiplier
    learning_rate = args.learning_rate
    lambda_entropy = args.lambda_entropy
    hgt_dropout = args.hgt_dropout
    hgt_heads = args.hgt_heads
    hgt_layers = args.hgt_layers
    epochs = args.epochs
    batch_size = args.batch_size
    cv_mode_ls = args.cv_mode
    dataset_name = args.dataset
    seed = args.split_seed
    train_seed = args.train_seed if args.train_seed is not None else args.split_seed
    use_cache = True
    graph_update_freq = 1
    use_r_drop = args.use_r_drop
    USE_HGT = True
    proj_dim = args.proj_dim
    hgt_out_channels = args.hgt_out_channels
    folds = args.folds
    use_pca = args.use_pca
    use_hvg = args.use_hvg
    top_k_genes = args.top_k_genes
    cell_dropout = args.cell_dropout
    cell_hidden_dim = args.cell_hidden_dim
    dae_noise_std = args.dae_noise_std
    use_z_score = False
    use_gradnorm = args.use_gradnorm
    gradnorm_alpha = args.gradnorm_alpha
    gradnorm_warmup_epochs = args.gradnorm_warmup
    fusion_type = args.fusion_type
    ablation_mode = args.ablation_mode
    drug_encoder_unfreeze_last_n = args.drug_encoder_unfreeze_last_n
    use_pathway = args.use_pathway
    pathway_dim = args.pathway_dim
    pathway_dropout = args.pathway_dropout
    use_cell_ae_decoder = args.use_cell_ae_decoder
    disable_cell_full = args.disable_cell_full
    disable_cell_bio = args.disable_cell_bio
    shuffle_cell_train = args.shuffle_cell_train
    graph_drop_prob = args.graph_drop_prob
    bio_cell_scale = args.bio_cell_scale
    bio_cell_drop_prob = args.bio_cell_drop_prob
    final_bio_weight = args.final_bio_weight
    final_graph_weight = args.final_graph_weight
    lambda_rank = args.lambda_rank
    rank_margin = args.rank_margin
    rank_temp = args.rank_temp
    rank_mode = args.rank_mode
    if args.baseline_mode:
        lambda_entropy = 0.0
        logger.info('🔧 BASELINE MODE ACTIVATED: Uncertainty weighting disabled (lambda_entropy=0)')
        logger.info('   → All modality weights will be 1.0, equivalent to standard InfoNCE')
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    if args.output_dir:
        path = args.output_dir + '/'
    else:
        path = './result/paper/' + timestamp + '/'
    weight_path = path + f'weight_{dataset_name}/'
    result_path = path + f'result_cls_{dataset_name}/'
    runs_path = path + 'runs/'
    os.makedirs(runs_path, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
    gpu_total_memory_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else None
    if not args.no_deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if args.strict_deterministic:
        logger.info('⚠️ 开启 torch.use_deterministic_algorithms：注意 hgt_out_channels=768 时整图前向显存约增加 3 倍，32GB 卡会 OOM')
        torch.use_deterministic_algorithms(True, warn_only=True)
    os.makedirs(weight_path, exist_ok=True)
    os.makedirs(result_path, exist_ok=True)
    if not logger.handlers:
        log_file = os.path.join(path + 'log/', 'training.log')
        os.makedirs(path + 'log/', exist_ok=True)
        fh = logging.FileHandler(log_file, mode='a', encoding='utf-8')
        fh.setLevel(logging.INFO)
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)
        logger.addHandler(fh)
        logger.addHandler(ch)
    logger.info(f'alpha = {alpha}, beta = {beta}, gamma_reg = {gamma_reg}, gamma_recon = {gamma_recon}')
    logger.info(f'gamma_uni (兼容) = {gamma_uni}, gamma_uni_bio = {gamma_uni_bio}, gamma_uni_graph = {gamma_uni_graph}')
    logger.info(f'batch_size = {batch_size}')
    logger.info(f'cv_mode = {cv_mode_ls}')
    logger.info(f'epochs = {epochs}')
    logger.info(f'learning_rate = {learning_rate}')
    logger.info(f'当前使用的device: {device}')
    logger.info(f'当前使用图缓存机制: {use_cache}')
    logger.info(f'图更新频率: {graph_update_freq}')
    logger.info(f'用了HGT了吗？ {USE_HGT}')
    logger.info(f'用了R-Drop了吗？ {use_r_drop}')
    logger.info(f'模型各个投影维度: {proj_dim}')
    logger.info(f'跑 {folds} 个折')
    logger.info(f'lambda_entropy: {lambda_entropy}')
    logger.info(f'HGT: layers: {hgt_layers}, heads: {hgt_heads}, out_channels: {hgt_out_channels}, dropout: {hgt_dropout}')
    logger.info(f'是否对 Cell Line 基因表达数据使用 PCA 而不是 CellLine AE: {use_pca}')
    logger.info(f'是否对 Cell Line 基因表达数据使用 HVG(高变异基因筛选) 而不是 CellLine AE: {use_hvg}, top_k_genes = {top_k_genes}, dropout: {cell_dropout}, hidden_dim: {cell_hidden_dim}')
    logger.info(f'Cell Lines = AE 时， 是否采用重建损失recon loss? {use_cell_ae_decoder}')
    logger.info(f'Cell Lines = AE 时， 去噪编码器 noise_std = {dae_noise_std}')
    logger.info(f'Cell 分支缩放因子bio_cell_scale: {bio_cell_scale}')
    logger.info(f'bio的cell分支的dropout概率 bio_cell_drop_prob = {bio_cell_drop_prob}')
    logger.info(f'是否微调DrugEncoder? {drug_encoder_unfreeze_last_n != 0}, 微调 {drug_encoder_unfreeze_last_n} 层')
    logger.info(f'使用 GradNorm 吗: {use_gradnorm}')
    logger.info(f'使用的fusion type 是 {fusion_type}')
    logger.info(f'采用什么模态? {ablation_mode} (None 为 双模态)')
    logger.info(f'是否bio分支中采用 pathway 数据: {use_pathway}, 维度 {pathway_dim}, pathway encoder dropout {pathway_dropout}')
    logger.info(f'bio分支最终残差 bio residual final_bio_weight = {final_bio_weight}')
    logger.info(f'graph分支最终残差 graph residual final_graph_weight = {final_graph_weight}')
    logger.info(f'是否启用 Ranking Loss: {lambda_rank > 0}, lambda={lambda_rank}, mode={rank_mode}')
    logger.info(f'是否将pathway作为节点加入异质图: {args.use_pathway_graph}')
    logger.info(f'每个细胞系连接的top-k通路(基于活性) cell_pathway_top_k: {args.cell_pathway_top_k}')
    logger.info(f'use condition readout: {args.use_cond_readout}')
    logger.info(f'graph anchor: {args.use_graph_anchor} lamba_kd={args.lambda_kd} lambda_router={args.lambda_router}')
    logger.info(f'{args}')
    print(args)
    if args.use_pathway_graph:
        logger.info('🚀 构建 Pathway 增强异构图...')
        (data, entity_mapping, synergy_data, node_counts, drug_synergy_reg, synergy_mean, synergy_std, pathway_info) = get_graph_with_pathway(dataset=dataset_name, node_dim=300, use_pathway=True, pathway_gmt_path=args.pathway_gmt_path, cell_pathway_activity_path=args.pathway_cell_activity_path, cell_pathway_top_k=args.cell_pathway_top_k, verbose=True)
        USE_HGT = True
        logger.info(f'✅ Pathway 图构建完成：{node_counts}')
        logger.info(f"   pathway 节点数：{node_counts.get('pathway', 0)}")
    else:
        (data, entity_mapping, synergy_data, node_counts, drug_synergy_reg, synergy_mean, synergy_std) = get_graph(dataset=dataset_name)
    data.to(device)
    print(f'\n🔍 Graph Feature Inspection:')
    print(f'  data.x.shape: {data.x.shape}')
    print(f'  node_counts: {node_counts}')
    offset = 0
    for (node_type, count) in node_counts.items():
        node_feat = data.x[offset:offset + count]
        print(f'  {node_type}: indices [{offset}, {offset + count}), feat_dim={node_feat.shape[1]}')
        offset += count
    if USE_HGT:
        (x_dict_hgt, edge_index_dict_hgt) = convert_homogeneous_to_hgt(graph_data=data, node_counts=node_counts, include_self_loop=False, use_pathway=args.use_pathway_graph)
        print(f'\n🔍 HGT Edge Index Inspection:')
        for (edge_key, ei) in edge_index_dict_hgt.items():
            (src_type, rel, dst_type) = edge_key
            print(f'  {edge_key}:')
            print(f'    src range: [{ei[0].min().item()}, {ei[0].max().item()}], limit: {node_counts[src_type]}')
            print(f'    dst range: [{ei[1].min().item()}, {ei[1].max().item()}], limit: {node_counts[dst_type]}')
            if ei[0].max() >= node_counts[src_type] or ei[1].max() >= node_counts[dst_type]:
                print(f'    ❌ INDEX OUT OF BOUNDS DETECTED!')
        for k in x_dict_hgt:
            x_dict_hgt[k] = x_dict_hgt[k].to(device)
        for k in edge_index_dict_hgt:
            edge_index_dict_hgt[k] = edge_index_dict_hgt[k].to(device)
    else:
        logger.info(f'x_dict_hgt, edge_index_dict_hgt = None, None!')
        (x_dict_hgt, edge_index_dict_hgt) = (None, None)
    (smiles_dict, gene_matrix) = load_smiles_and_genes(entity_mapping, dataset=dataset_name)
    (pca_features, gene_matrix_hvg) = (None, None)
    if use_pca:
        pca_features = prepare_pca_features_for_fold(gene_matrix=gene_matrix, n_components=68)
    if use_hvg:
        gene_matrix_hvg = select_highly_variable_genes(gene_matrix, top_k=top_k_genes)
    PRECOMPUTE_PATH = f'./cache/chemberta_emb_proj{proj_dim}.pt'
    if not os.path.exists(PRECOMPUTE_PATH):
        precompute_chemberta_embeddings(smiles_dict=smiles_dict, output_path=PRECOMPUTE_PATH, proj_dim=proj_dim, batch_size=128, device=str(device))
    HALLMARK_GMT_PATH = './Data/h.all.v2026.1.Hs.symbols.gmt'
    EXPR_PATH = './Data/CCLE_expression.csv'
    SAMPLE_INFO_PATH = './Data/sample_info.csv'
    ccle_expr_df = pd.read_csv(EXPR_PATH, index_col=0)
    ccle_expr_df.index = ccle_expr_df.index.astype(str)
    sample_info_df = pd.read_csv(SAMPLE_INFO_PATH)
    print('加载样本信息映射...')
    name_to_depmap = {}
    for (_, row) in sample_info_df.iterrows():
        cell_name = str(row['stripped_cell_line_name']).strip()
        depmap_id = str(row['DepMap_ID']).strip()
        name_to_depmap[cell_name] = depmap_id
    cell_name_to_idx = dict(list(entity_mapping.items())[:node_counts['cell']])
    all_cell_names = list(cell_name_to_idx.keys())
    cell_idx_to_name = {idx: name for (name, idx) in cell_name_to_idx.items()}
    print('cell_idx_to_name:', cell_idx_to_name)
    for cv_mode in cv_mode_ls:
        set_seed_all(train_seed, deterministic=not args.no_deterministic)
        run_name = f'{dataset_name}_cv{cv_mode}_{args.variant}_split{seed}_train{train_seed}'
        recorder = RunRecorder(run_dir=os.path.join(runs_path, run_name), run_name=run_name, config={
            'dataset': dataset_name, 'cv_mode': cv_mode, 'variant': args.variant,
            'split_seed': seed, 'train_seed': train_seed, 'folds': folds, 'epochs': epochs,
            'batch_size': batch_size, 'learning_rate': learning_rate,
            'optimizer': 'AdamW', 'scheduler': 'OneCycleLR', 'early_stop_patience': 40,
            'checkpoint_selection_metric': 'val_auc', 'early_stopping_metric': 'val_auc',
            'max_epochs': epochs, 'primary_classification_metric': 'AUC',
            'bio_lr_multiplier': bio_lr_multiplier,
            'hgt_layers': hgt_layers, 'hgt_heads': hgt_heads, 'hgt_out_channels': hgt_out_channels,
            'hgt_dropout': hgt_dropout, 'proj_dim': proj_dim,
            'fusion_type': fusion_type, 'ablation_mode': ablation_mode,
            'gamma_reg': gamma_reg, 'gamma_uni_bio': gamma_uni_bio, 'gamma_uni_graph': gamma_uni_graph,
            'alpha': alpha, 'beta': beta, 'gamma_recon': gamma_recon, 'lambda_entropy': lambda_entropy,
            'lambda_rank': lambda_rank, 'rank_mode': rank_mode, 'use_r_drop': use_r_drop,
            'use_pathway': use_pathway, 'deterministic': not args.no_deterministic,
            'strict_deterministic': args.strict_deterministic, 'profile': args.profile,
            'drop_checkpoints': args.drop_checkpoints,
            'gpu_name': gpu_name, 'gpu_total_memory_gb': gpu_total_memory_gb,
            'repo_dir': os.getcwd(), 'argv': sys.argv,
        })
        all_ACC = np.zeros((folds, 1))
        all_BACC = np.zeros((folds, 1))
        all_Prec = np.zeros((folds, 1))
        all_Rec = np.zeros((folds, 1))
        all_F1 = np.zeros((folds, 1))
        all_roc_auc = np.zeros((folds, 1))
        all_mcc = np.zeros((folds, 1))
        all_kappa = np.zeros((folds, 1))
        all_ap = np.zeros((folds, 1))
        all_RMSE = np.zeros((folds, 1))
        all_MAE = np.zeros((folds, 1))
        all_PCC = np.zeros((folds, 1))
        all_SCC = np.zeros((folds, 1))
        all_CI = np.zeros((folds, 1))
        all_result = []
        fold_num = 0
        (synergy_cv, synergy_test) = data_split(synergy_data, rd_seed=seed)
        if cv_mode == 1:
            cv_data = synergy_cv
        elif cv_mode == 2:
            cv_data = np.unique(synergy_cv[:, 2])
        else:
            cv_data = np.unique(np.vstack([synergy_cv[:, 0], synergy_cv[:, 1]]), axis=1).T
        kf = KFold(n_splits=5, shuffle=True, random_state=seed)
        huber_loss_fn = HuberLoss(delta=1.0)
        manifest_folds = []
        for (split, (train_index, validation_index)) in enumerate(kf.split(cv_data)):
            fold_start = time.time()
            set_seed_all(train_seed * 1000 + fold_num, deterministic=not args.no_deterministic)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            if cv_mode == 1:
                (synergy_train, synergy_validation) = (cv_data[train_index, :], cv_data[validation_index, :])
            elif cv_mode == 2:
                (train_name, test_name) = (cv_data[train_index], cv_data[validation_index])
                synergy_train = np.array([i for i in synergy_cv if i[2] in train_name])
                synergy_validation = np.array([i for i in synergy_cv if i[2] in test_name])
            else:
                (pair_train, pair_validation) = (cv_data[train_index], cv_data[validation_index])
                synergy_train = np.array([j for i in pair_train for j in synergy_cv if i[0] == j[0] and i[1] == j[1]])
                synergy_validation = np.array([j for i in pair_validation for j in synergy_cv if i[0] == j[0] and i[1] == j[1]])
            train_reg_scores = extract_reg_scores(synergy_train, drug_synergy_reg)
            valid_reg_scores = extract_reg_scores(synergy_validation, drug_synergy_reg)
            test_reg_scores = extract_reg_scores(synergy_test, drug_synergy_reg)
            # 回归目标的归一化统计量只由当前折的训练集计算，绝不触碰 validation/test 标签
            fold_reg_mean = float(np.mean(train_reg_scores))
            fold_reg_std = float(np.std(train_reg_scores)) + 1e-08
            logger.info(f'📐 Fold {fold_num} regression normalisation (train-only): mean={fold_reg_mean:.6f}, std={fold_reg_std:.6f}')
            train_cell_indices = np.unique(synergy_train[:, 2]).astype(int)
            train_depmap_ids = get_train_depmap_ids(synergy_train=synergy_train, cell_name_to_idx=cell_name_to_idx, name_to_depmap=name_to_depmap)
            print(f'   🧬 Fold {split}: 训练集细胞数 {len(train_depmap_ids)}, 计算通路活性...')
            all_cell_indices = np.unique(synergy_data[:, 2]).astype(int)
            all_cell_names = [cell_idx_to_name[idx] for idx in all_cell_indices if idx in cell_idx_to_name]
            activity_df = compute_hallmark_activity(cell_lines=all_cell_names, expr_df=ccle_expr_df, sample_info_df=sample_info_df, hallmark_gmt_file=HALLMARK_GMT_PATH, train_ids=train_depmap_ids, standardize=True, name_col='stripped_cell_line_name')
            ordered_cell_names = list(cell_name_to_idx)
            pathway_matrix = activity_df.reindex(ordered_cell_names).values.astype(np.float32)
            pathway_matrix = np.nan_to_num(pathway_matrix, nan=0.0)
            print(f'   ✅ Pathway 矩阵形状：{pathway_matrix.shape}')
            if use_z_score:
                scaler = StandardScaler()
                scaler.fit(gene_matrix[train_cell_indices])
                gene_matrix_norm = scaler.transform(gene_matrix)
            else:
                gene_matrix_norm = gene_matrix
            arg_gene_matrix = gene_matrix_norm
            if use_pca:
                arg_gene_matrix = prepare_pca_features_for_fold(gene_matrix=gene_matrix_norm, n_components=68, fit_indices=train_cell_indices, pre_sdcaled=use_z_score)
            if use_hvg:
                arg_gene_matrix = select_highly_variable_genes(gene_matrix=gene_matrix_norm, top_k=top_k_genes, fit_indices=train_cell_indices if cv_mode == 2 else None)
            train_normalized = arg_gene_matrix[train_cell_indices]
            logger.info(f'✅ Train set after norm: mean={train_normalized.mean():.6f}, std={train_normalized.std():.6f}')
            if cv_mode == 2:
                test_cline_names = cv_data[validation_index]
                test_normalized = arg_gene_matrix[test_cline_names]
                logger.info(f'📊 Test set after norm: mean={test_normalized.mean():.6f}, std={test_normalized.std():.6f}')
            (trainLoader, _) = define_dataloader(synergy_data=synergy_train, smiles_dict=smiles_dict, gene_matrix=arg_gene_matrix, batch_size=batch_size, shuffle=True, device=str(device), precomputed_emb_path=PRECOMPUTE_PATH, proj_dim=proj_dim, reg_scores=train_reg_scores, reg_mean=fold_reg_mean, reg_std=fold_reg_std, pathway_activity_matrix=pathway_matrix, shuffle_cell=args.shuffle_cell_train, shuffle_cell_seed=args.shuffle_cell_seed, generator_seed=train_seed * 1000 + fold_num)
            (validLoader, _) = define_dataloader(synergy_data=synergy_validation, smiles_dict=smiles_dict, gene_matrix=arg_gene_matrix, batch_size=batch_size, shuffle=False, device=str(device), precomputed_emb_path=PRECOMPUTE_PATH, proj_dim=proj_dim, reg_scores=valid_reg_scores, reg_mean=fold_reg_mean, reg_std=fold_reg_std, pathway_activity_matrix=pathway_matrix, shuffle_cell=False)
            (testLoader, _) = define_dataloader(synergy_data=synergy_test, smiles_dict=smiles_dict, gene_matrix=arg_gene_matrix, batch_size=batch_size, shuffle=False, device=str(device), precomputed_emb_path=PRECOMPUTE_PATH, proj_dim=proj_dim, reg_scores=test_reg_scores, reg_mean=fold_reg_mean, reg_std=fold_reg_std, pathway_activity_matrix=pathway_matrix, shuffle_cell=False)
            if cv_mode == 2 and USE_HGT:
                train_cell_local = torch.tensor(np.sort(train_name), dtype=torch.long, device=device)
                x_dict_hgt_train = {k: v.clone() for (k, v) in x_dict_hgt.items()}
                edge_index_dict_hgt_train = {k: v.clone() for (k, v) in edge_index_dict_hgt.items()}
                all_cell_local = torch.arange(node_counts['cell'], device=device)
                non_train_mask = ~torch.isin(all_cell_local, train_cell_local)
                non_train_cell_local = all_cell_local[non_train_mask]
                if len(non_train_cell_local) > 0:
                    x_dict_hgt_train['cell'][non_train_cell_local] = 0.0
                    logger.info(f'🧹 Fold {split}: 从训练图中屏蔽 {len(non_train_cell_local)} 个非训练细胞系')
                for edge_key in list(edge_index_dict_hgt_train.keys()):
                    (src_type, _, dst_type) = edge_key
                    ei = edge_index_dict_hgt_train[edge_key]
                    if src_type == 'cell':
                        keep_mask = torch.isin(ei[0], train_cell_local)
                        n_removed = (~keep_mask).sum().item()
                        edge_index_dict_hgt_train[edge_key] = ei[:, keep_mask]
                        if n_removed > 0:
                            logger.info(f'  移除边 {edge_key}: {n_removed} 条 (非训练细胞→*)')
                    elif dst_type == 'cell':
                        keep_mask = torch.isin(ei[1], train_cell_local)
                        n_removed = (~keep_mask).sum().item()
                        edge_index_dict_hgt_train[edge_key] = ei[:, keep_mask]
                        if n_removed > 0:
                            logger.info(f'  移除边 {edge_key}: {n_removed} 条 (*→非训练细胞)')
            else:
                x_dict_hgt_train = x_dict_hgt
                edge_index_dict_hgt_train = edge_index_dict_hgt
            manifest_folds.append(build_fold_manifest(fold_num, synergy_train, synergy_validation, synergy_test,
                                                      cv_mode=cv_mode, name_to_depmap=name_to_depmap,
                                                      cell_idx_to_name=cell_idx_to_name,
                                                      node_counts=node_counts if USE_HGT else None,
                                                      edge_index_dict=edge_index_dict_hgt if USE_HGT else None,
                                                      train_edge_index_dict=edge_index_dict_hgt_train if USE_HGT else None,
                                                      reg_norm={'source': 'train split of this fold only', 'mean': fold_reg_mean, 'std': fold_reg_std}))
            edge_types_list = list(edge_index_dict_hgt.keys()) if USE_HGT else None
            if args.use_pathway_graph:
                model_node_types = ['cell', 'drug', 'protein', 'pathway']
                model_node_feat_dims = {'cell': 300, 'drug': 300, 'protein': 300, 'pathway': 300}
                logger.info("🔧 使用 Pathway 增强图：node_types=['cell', 'drug', 'protein', 'pathway']")
            else:
                model_node_types = NODE_TYPES
                model_node_feat_dims = {'cell': 300, 'drug': 300, 'protein': 300}
            if ablation_mode == 'bio_only':
                model = BioOnlySynergyNet(proj_dim=proj_dim, cell_dropout=cell_dropout, cell_hidden_dim=cell_hidden_dim, use_cell_ae_decoder=use_cell_ae_decoder, use_hvg=use_hvg, top_k_genes=top_k_genes, drug_encoder_unfreeze_last_n=args.drug_encoder_unfreeze_last_n, bio_cell_drop_prob=bio_cell_drop_prob).to(device)
                logger.info('🔧 Using BioOnlySynergyNet for ablation study.')
            else:
                model = UncertaintyAwareSynergyNet(in_feats=300, hid_feats=600, out_feats=300, logger=logger, num_relations=6, proj_dim=proj_dim, hgt_dropout=hgt_dropout, hgt_layers=hgt_layers, hgt_heads=hgt_heads, hgt_out_channels=hgt_out_channels, use_pca=use_pca, use_hvg=use_hvg, top_k_genes=top_k_genes, cell_dropout=cell_dropout, cell_hidden_dim=cell_hidden_dim, use_cell_ae_decoder=use_cell_ae_decoder, dae_noise_std=dae_noise_std, lambda_entropy=lambda_entropy, drug_encoder_unfreeze_last_n=args.drug_encoder_unfreeze_last_n, node_types=model_node_types, edge_types=edge_types_list, node_feat_dims=model_node_feat_dims, fusion_type=fusion_type, ablation_mode=ablation_mode, use_pathway=use_pathway, pathway_dim=pathway_dim, pathway_dropout=pathway_dropout, graph_drop_prob=graph_drop_prob, bio_cell_drop_prob=bio_cell_drop_prob, final_bio_weight=final_bio_weight, final_graph_weight=final_graph_weight, use_cond_readout=args.use_cond_readout, use_graph_anchor=args.use_graph_anchor, fusion_attn_direction=args.fusion_attn_direction).to(device)
            stopper = EarlyStopping(mode='higher', metric='roc_auc_score', filename=weight_path + f'cv_{dataset_name}_mode_' + str(cv_mode) + '_fold_num_' + str(fold_num) + '.pth', patience=40)
            bio_params = []
            graph_params = []
            other_params = []
            for (name, param) in model.named_parameters():
                if not param.requires_grad:
                    continue
                if any((keyword in name for keyword in ['drug_semantic_enc', 'cell_gene_enc', 'cell_encoder', 'pathway_enc', 'bio_interaction', 'head_bio'])):
                    bio_params.append(param)
                elif any((keyword in name for keyword in ['graph_encoder', 'graph_interaction', 'graph_proj', 'hgt_proj', 'head_graph', 'cond_readout'])):
                    graph_params.append(param)
                else:
                    other_params.append(param)
            bio_lr = learning_rate * args.bio_lr_multiplier
            graph_lr = learning_rate
            param_groups = [{'params': bio_params, 'lr': bio_lr, 'name': 'bio_branch'}, {'params': graph_params, 'lr': graph_lr, 'name': 'graph_branch'}, {'params': other_params, 'lr': learning_rate, 'name': 'other_params'}]
            optimizer = torch.optim.AdamW(param_groups, lr=learning_rate)
            logger.info(f'🔧 差异化学习率: bio_lr={bio_lr:.2e} ({args.bio_lr_multiplier}x), graph_lr={graph_lr:.2e} (1.0x)')
            scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=learning_rate, epochs=epochs, steps_per_epoch=len(trainLoader))
            mmloss = UncertaintyContrastiveLoss(logger=logger, record_stats=False, temperature=0.07, lambda_entropy=lambda_entropy)
            uniloss = UnimodalAuxiliaryLoss()
            scaler = GradScaler(enabled=True)
            cached_graph_emb = None
            fold_epoch_seconds = []
            for epoch in range(epochs):
                _t_epoch = time.time()
                train_kwargs = dict(train_loader=trainLoader, model=model, mmloss=mmloss, uniloss=uniloss, graph_data=data, optimizer=optimizer, scaler=scaler, device=device, scheduler=scheduler, alpha=alpha, beta=beta, gamma_reg=gamma_reg, gamma_recon=gamma_recon, gamma_uni_bio=gamma_uni_bio, gamma_uni_graph=gamma_uni_graph, lambda_entropy=lambda_entropy, logger=logger, epoch=epoch, node_counts=node_counts, use_r_drop=use_r_drop, use_hgt=USE_HGT, x_dict_hgt=x_dict_hgt_train if USE_HGT else None, edge_index_dict_hgt=edge_index_dict_hgt_train if USE_HGT else None, use_gradnorm=use_gradnorm, gradnorm_alpha=gradnorm_alpha, gradnorm_warmup_epochs=gradnorm_warmup_epochs, ablation_mode=ablation_mode, lambda_rank=lambda_rank, rank_margin=rank_margin, rank_temp=rank_temp, rank_mode=rank_mode, lambda_kd=args.lambda_kd, lambda_router=args.lambda_router)
                train_metric = train(**train_kwargs)
                (val_metric, _, val_diag, val_reg, _) = test(validLoader, model, data, node_counts=node_counts, use_cache=True, use_hgt=USE_HGT, x_dict_hgt=x_dict_hgt if USE_HGT else None, edge_index_dict_hgt=edge_index_dict_hgt if USE_HGT else None, reg_mean=fold_reg_mean, reg_std=fold_reg_std, ablation_mode=ablation_mode, logger=logger, use_graph_anchor=args.use_graph_anchor, collect_diagnostics=True)
                fold_epoch_seconds.append(time.time() - _t_epoch)
                recorder.add_curve_rows([{
                    'fold': fold_num, 'epoch': epoch, 'train_loss': float(train_metric[9]),
                    'train_ACC': float(train_metric[0]), 'train_AUC': float(train_metric[5]),
                    'val_ACC': float(val_metric[0]), 'val_AUC': float(val_metric[5]),
                    'lr': float(optimizer.param_groups[0]['lr']), 'epoch_seconds': round(fold_epoch_seconds[-1], 3),
                }])
                if val_diag is not None and epoch % 5 == 0:
                    logger.info(f"📊 [Epoch {epoch}] Anchor Diagnostics: rescue_rate={val_diag['rescue_rate']:.4f}, damage_rate={val_diag['damage_rate']:.4f}, mean_r(graph_correct)={val_diag['mean_r_graph_correct']:.4f}, mean_r(graph_wrong)={val_diag['mean_r_graph_wrong']:.4f}, corr_ratio={val_diag['corr_ratio']:.6f}")
                e_tables = PrettyTable(['Epoch', 'ACC', 'BACC', 'Prec', 'Rec', 'F1', 'AUC', 'MCC', 'kappa', 'ap'])
                e_tables.float_format = '.3'
                row_train = [epoch, train_metric[0], train_metric[1], train_metric[2], train_metric[3], train_metric[4], train_metric[5], train_metric[6], train_metric[7], train_metric[8]]
                e_tables.add_row(row_train)
                row_valid = [epoch, val_metric[0], val_metric[1], val_metric[2], val_metric[3], val_metric[4], val_metric[5], val_metric[6], val_metric[7], val_metric[8]]
                e_tables.add_row(row_valid)
                if epoch == 0 or epoch % 5 == 0:
                    logger.info('\n' + str(e_tables))
                    if val_reg is not None:
                        r_tables = PrettyTable(['Epoch', 'RMSE', 'MAE', 'PCC', 'SCC', 'CI'])
                        r_tables.float_format = '.4'
                        r_tables.add_row([epoch, val_reg['RMSE'], val_reg['MAE'], val_reg['PCC'], val_reg['SCC'], val_reg['CI']])
                        logger.info('\n' + str(r_tables))
                # 协议冻结：checkpoint 选择与早停都监控 validation ROC-AUC（val_metric[5]），与论文方法一致
                early_stop = stopper.step(val_metric[5], model)
                if early_stop:
                    break
            stopper.load_checkpoint(model)
            t_oof = time.time()
            (_, _, _, _, oof_records) = test(validLoader, model, data, node_counts=node_counts, use_cache=True, use_hgt=USE_HGT, x_dict_hgt=x_dict_hgt if USE_HGT else None, edge_index_dict_hgt=edge_index_dict_hgt if USE_HGT else None, reg_mean=fold_reg_mean, reg_std=fold_reg_std, ablation_mode=ablation_mode, logger=None, use_graph_anchor=args.use_graph_anchor, collect_diagnostics=False, collect_records=True)
            oof_seconds = time.time() - t_oof
            if oof_records is not None:
                oof_records.insert(0, 'fold', fold_num)
            (test_metric, predict, test_diag, reg_metrics, test_records) = test(testLoader, model, data, node_counts=node_counts, use_cache=True, use_hgt=USE_HGT, x_dict_hgt=x_dict_hgt if USE_HGT else None, edge_index_dict_hgt=edge_index_dict_hgt if USE_HGT else None, reg_mean=fold_reg_mean, reg_std=fold_reg_std, ablation_mode=ablation_mode, logger=logger, use_graph_anchor=args.use_graph_anchor, collect_diagnostics=True, collect_records=True)
            if test_records is not None:
                test_records.insert(0, 'fold', fold_num)
            e_tables = PrettyTable(['ACC', 'BACC', 'Prec', 'Rec', 'F1', 'AUC', 'MCC', 'kappa', 'ap'])
            e_tables.float_format = '.3'
            e_tables.add_row(test_metric)
            logger.info('\n' + str(e_tables))
            if reg_metrics is not None:
                r_tables = PrettyTable(['RMSE', 'MAE', 'PCC', 'SCC', 'CI'])
                r_tables.float_format = '.4'
                r_tables.add_row([reg_metrics['RMSE'], reg_metrics['MAE'], reg_metrics['PCC'], reg_metrics['SCC'], reg_metrics['CI']])
                logger.info('\n' + str(r_tables))
            if test_diag is not None:
                logger.info(f'📊 [Final Test] Anchor Diagnostics:')
                logger.info(f"   rescue_rate: {test_diag['rescue_rate']:.4f}")
                logger.info(f"   damage_rate: {test_diag['damage_rate']:.4f}")
                logger.info(f"   mean_r(graph_correct): {test_diag['mean_r_graph_correct']:.4f}")
                logger.info(f"   mean_r(graph_wrong): {test_diag['mean_r_graph_wrong']:.4f}")
                logger.info(f"   mean_r(bio_correct&graph_wrong): {test_diag['mean_r_bio_correct_graph_wrong']:.4f}")
                logger.info(f"   corr_ratio: {test_diag['corr_ratio']:.6f}")
                logger.info(f"   graph_wrong_count: {test_diag['graph_wrong_count']}, graph_correct_count: {test_diag['graph_correct_count']}")
            all_ACC[split] = test_metric[0]
            all_BACC[split] = test_metric[1]
            all_Prec[split] = test_metric[2]
            all_Rec[split] = test_metric[3]
            all_F1[split] = test_metric[4]
            all_roc_auc[split] = test_metric[5]
            all_mcc[split] = test_metric[6]
            all_kappa[split] = test_metric[7]
            all_ap[split] = test_metric[8]
            if reg_metrics is not None:
                all_RMSE[split] = reg_metrics['RMSE']
                all_MAE[split] = reg_metrics['MAE']
                all_PCC[split] = reg_metrics['PCC']
                all_SCC[split] = reg_metrics['SCC']
                all_CI[split] = reg_metrics['CI']
            temp = [test_metric[0], test_metric[1], test_metric[2], test_metric[3], test_metric[4], test_metric[5], test_metric[6], test_metric[7], test_metric[8]]
            all_result.append(temp)
            fold_metrics = {'reg_norm_mean': fold_reg_mean, 'reg_norm_std': fold_reg_std, 'ACC': test_metric[0], 'BACC': test_metric[1], 'Prec': test_metric[2], 'Rec': test_metric[3], 'F1': test_metric[4], 'AUC': test_metric[5], 'MCC': test_metric[6], 'kappa': test_metric[7], 'ap': test_metric[8]}
            if reg_metrics is not None:
                fold_metrics.update({k: reg_metrics[k] for k in ('RMSE', 'MAE', 'PCC', 'SCC', 'CI')})
            recorder.add_fold(fold=fold_num, val_records=oof_records, test_records=test_records, metrics=fold_metrics, runtime={
                'fold_seconds': round(time.time() - fold_start, 2),
                'epochs_ran': len(fold_epoch_seconds),
                'early_stopped': len(fold_epoch_seconds) < epochs,
                'epoch_seconds_mean': round(float(np.mean(fold_epoch_seconds)), 3) if fold_epoch_seconds else None,
                'oof_eval_seconds': round(oof_seconds, 2),
                'best_val_AUC': float(stopper.best_score) if stopper.best_score is not None else None,
                'best_checkpoint_epoch': int(stopper.timestep),
                'checkpoint_selection_metric': 'val_auc',
                'early_stopping_metric': 'val_auc',
                'params_total': int(sum(p.numel() for p in model.parameters())),
                'params_trainable': int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
                'params_frozen': int(sum(p.numel() for p in model.parameters() if not p.requires_grad)),
                'peak_gpu_memory_gb': round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else None,
                'train_samples': int(len(synergy_train)),
                'train_samples_per_second': round(len(synergy_train) / float(np.mean(fold_epoch_seconds)), 2) if fold_epoch_seconds else None,
            })
            if args.drop_checkpoints and stopper.filename and os.path.exists(stopper.filename):
                os.remove(stopper.filename)
                logger.info(f'🧹 已删除 Fold {fold_num} checkpoint: {stopper.filename}')
            fold_num += 1
            if fold_num == folds:
                break
        recorder.set_split_manifest({
            'dataset': dataset_name, 'cv_mode': cv_mode, 'variant': args.variant,
            'split_seed': seed, 'train_seed': train_seed, 'n_folds': folds,
            'test_split_seed': seed, 'kfold_random_state': seed,
            'fold_seed_rule': 'set_seed_all(train_seed * 1000 + fold)',
            'n_cv_samples': int(len(synergy_cv)), 'n_test_samples': int(len(synergy_test)),
            'graph_nodes': {str(k): int(v) for (k, v) in node_counts.items()},
            'folds': manifest_folds,
        })
        run_summary = recorder.finalize()
        logger.info(f'📦 输出已写入: {os.path.join(runs_path, run_name)}')
        logger.info(f"   OOF n={run_summary['oof_n_samples']} | OOF AUC={run_summary['oof'].get('AUC')} | per-fold mean AUC={run_summary['per_fold_mean'].get('AUC')}")
        if args.run_diagnosis:
            logger.info('\n' + '=' * 70)
            logger.info('📊 Gate Fusion 诊断实验开始 (G 老师建议)')
            logger.info('=' * 70)
            best_model_path = weight_path + f'cv_{dataset_name}_mode_' + str(cv_mode) + '_fold_num_0.pth'
            if os.path.exists(best_model_path):
                checkpoint = torch.load(best_model_path, map_location=device)
                state_dict = checkpoint.get('model_state_dict', checkpoint)
                model.load_state_dict(state_dict, strict=False)
                logger.info(f'✅ 加载最佳模型: {best_model_path}')
            else:
                logger.warning('⚠️ 未找到最佳模型权重，跳过诊断')
            model.eval()
            from Model.graph_anchor_fusion import DiagnosticMetrics
            diag_metrics = DiagnosticMetrics(device=str(device))
            (all_labels_diag, all_logits_bio, all_logits_graph, all_logits_fusion) = ([], [], [], [])
            (all_w_bio, all_w_graph) = ([], [])
            with torch.no_grad():
                for batch in validLoader:
                    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for (k, v) in batch.items()}
                    forward_kwargs = dict(graph=data.to(device), index=batch['graph_index'], drug1_ids=batch.get('drug1_ids'), drug1_mask=batch.get('drug1_mask'), drug2_ids=batch.get('drug2_ids'), drug2_mask=batch.get('drug2_mask'), drug1_emb=batch.get('drug1_emb'), drug2_emb=batch.get('drug2_emb'), cline_features=batch['cline_features'], label=batch.get('labels'), x_dict=x_dict_hgt, edge_index_dict=edge_index_dict_hgt, node_counts=node_counts)
                    outputs = model(**forward_kwargs)
                    all_labels_diag.append(batch['labels'].cpu().numpy())
                    all_logits_bio.append(outputs['logits_bio'].cpu().numpy())
                    all_logits_graph.append(outputs['logits_graph'].cpu().numpy())
                    all_logits_fusion.append(outputs['logits_fusion'].cpu().numpy())
                    all_w_bio.append(outputs['weight_bio'].cpu().numpy())
                    all_w_graph.append(outputs['weight_graph'].cpu().numpy())
                    diag_metrics.update_batch(logits_graph=outputs['logits_graph'], logits_bio=outputs['logits_bio'], logits_final=outputs['logits_fusion'], router_score=outputs['router_score'] if 'router_score' in outputs else torch.ones(len(batch['labels']), 1, device=device) * 0.5, labels=batch['labels'])
            labels_np = np.concatenate(all_labels_diag, axis=0)
            logits_bio_np = np.concatenate(all_logits_bio, axis=0)
            logits_graph_np = np.concatenate(all_logits_graph, axis=0)
            logits_fusion_np = np.concatenate(all_logits_fusion, axis=0)
            w_bio_np = np.concatenate(all_w_bio, axis=0)
            w_graph_np = np.concatenate(all_w_graph, axis=0)
            from sklearn.metrics import roc_auc_score, accuracy_score

            def eval_logits(logits, labels):
                probs = F.softmax(torch.tensor(logits), dim=1).numpy()[:, 1]
                return (accuracy_score(labels, (probs > 0.5).astype(int)), roc_auc_score(labels, probs))
            (acc_bio, auc_bio) = eval_logits(logits_bio_np, labels_np)
            (acc_graph, auc_graph) = eval_logits(logits_graph_np, labels_np)
            (acc_fusion, auc_fusion) = eval_logits(logits_fusion_np, labels_np)
            logger.info(f'\n--- 实验 1: Weight Ablation ---')
            logger.info(f'  bio_only:     ACC={acc_bio:.4f}, AUC={auc_bio:.4f}')
            logger.info(f'  graph_only:   ACC={acc_graph:.4f}, AUC={auc_graph:.4f}')
            logger.info(f'  fusion (真实): ACC={acc_fusion:.4f}, AUC={auc_fusion:.4f}')
            from scipy.stats import spearmanr
            pred_bio = np.argmax(logits_bio_np, axis=1)
            pred_graph = np.argmax(logits_graph_np, axis=1)
            correct_bio = pred_bio == labels_np
            correct_graph = pred_graph == labels_np
            w_bio_flat = w_bio_np.flatten()
            w_graph_flat = w_graph_np.flatten()
            (rho_bio, p_bio) = spearmanr(w_bio_flat, correct_bio.astype(float))
            (rho_graph, p_graph) = spearmanr(w_graph_flat, correct_graph.astype(float))
            logger.info(f'\n--- 实验 2: Weight-Reliability Correlation ---')
            logger.info(f"  Bio:   Spearman ρ={rho_bio:.4f}, p={p_bio:.6f} {('✅ 正相关' if rho_bio > 0 and p_bio < 0.05 else '❌')}")
            logger.info(f"  Graph: Spearman ρ={rho_graph:.4f}, p={p_graph:.6f} {('✅ 正相关' if rho_graph > 0 and p_graph < 0.05 else '❌')}")
            pred_fusion = np.argmax(logits_fusion_np, axis=1)
            correct_fusion = pred_fusion == labels_np
            mask_g_b = correct_graph & ~correct_bio
            mask_b_g = correct_bio & ~correct_graph
            logger.info(f'\n--- 实验 3: Gate Routing ---')
            if mask_g_b.any():
                logger.info(f'  Graph ✓ Bio ✗ (n={mask_g_b.sum()}): mean_w_G={w_graph_flat[mask_g_b].mean():.4f}, mean_w_B={w_bio_flat[mask_g_b].mean():.4f}')
                if w_graph_flat[mask_g_b].mean() > w_bio_flat[mask_g_b].mean():
                    logger.info(f'    ✅ w_G > w_B (gate 偏向正确的 Graph)')
                else:
                    logger.info(f'    ❌ w_G < w_B (gate 偏向错误的 Bio)')
            if mask_b_g.any():
                logger.info(f'  Bio ✓ Graph ✗ (n={mask_b_g.sum()}): mean_w_B={w_bio_flat[mask_b_g].mean():.4f}, mean_w_G={w_graph_flat[mask_b_g].mean():.4f}')
                if w_bio_flat[mask_b_g].mean() > w_graph_flat[mask_b_g].mean():
                    logger.info(f'    ✅ w_B > w_G (gate 偏向正确的 Bio)')
                else:
                    logger.info(f'    ❌ w_B < w_G (gate 偏向错误的 Graph)')
            logger.info(f'\n=== 诊断总结 ===')
            logger.info(f'  Graph AUC: {auc_graph:.4f} (应 >0.80)')
            logger.info(f'  Bio AUC:   {auc_bio:.4f} (应 >0.80)')
            logger.info(f'  Fusion AUC: {auc_fusion:.4f} (应 >0.85)')
            if auc_graph < 0.7:
                logger.error(f'  ❌ Graph AUC 过低！图分支权重可能未正确加载')
        logger.info('*=' * 20)
        logger.info('ACC:  {0:6f}({1:6f})'.format(np.mean(all_ACC), np.std(all_ACC)))
        logger.info('BACC:  {0:6f}({1:6f})'.format(np.mean(all_BACC), np.std(all_BACC)))
        logger.info('Prec:  {0:6f}({1:6f})'.format(np.mean(all_Prec), np.std(all_Prec)))
        logger.info('Rec:  {0:6f}({1:6f})'.format(np.mean(all_Rec), np.std(all_Rec)))
        logger.info('F1:  {0:6f}({1:6f})'.format(np.mean(all_F1), np.std(all_F1)))
        logger.info('roc_auc:  {0:6f}({1:6f})'.format(np.mean(all_roc_auc), np.std(all_roc_auc)))
        logger.info('mcc:  {0:6f}({1:6f})'.format(np.mean(all_mcc), np.std(all_mcc)))
        logger.info('kappa:  {0:6f}({1:6f})'.format(np.mean(all_kappa), np.std(all_kappa)))
        logger.info('ap:  {0:6f}({1:6f})'.format(np.mean(all_ap), np.std(all_ap)))
        if np.mean(all_RMSE) > 0:
            logger.info('--- Regression Metrics ---')
            logger.info('RMSE:  {0:6f}({1:6f})'.format(np.mean(all_RMSE), np.std(all_RMSE)))
            logger.info('MAE:  {0:6f}({1:6f})'.format(np.mean(all_MAE), np.std(all_MAE)))
            logger.info('PCC:  {0:6f}({1:6f})'.format(np.mean(all_PCC), np.std(all_PCC)))
            logger.info('SCC:  {0:6f}({1:6f})'.format(np.mean(all_SCC), np.std(all_SCC)))
            logger.info('CI:  {0:6f}({1:6f})'.format(np.mean(all_CI), np.std(all_CI)))
        all_result.append([np.mean(all_ACC), np.mean(all_BACC), np.mean(all_Prec), np.mean(all_Rec), np.mean(all_F1), np.mean(all_roc_auc), np.mean(all_mcc), np.mean(all_kappa), np.mean(all_ap)])
        pd.DataFrame(all_result).to_csv(result_path + f'/{dataset_name}_LN_' + str(cv_mode) + '.csv', index=False, header=['ACC', 'BACC', 'Prec', 'Rec', 'F1', 'AUC', 'MCC', 'kappa', 'ap'])
        final_results = {'ACC': float(np.mean(all_ACC)), 'BACC': float(np.mean(all_BACC)), 'Prec': float(np.mean(all_Prec)), 'Rec': float(np.mean(all_Rec)), 'F1': float(np.mean(all_F1)), 'AUC': float(np.mean(all_roc_auc)), 'MCC': float(np.mean(all_mcc)), 'kappa': float(np.mean(all_kappa)), 'ap': float(np.mean(all_ap)), 'ACC_std': float(np.std(all_ACC)), 'params': {'alpha': alpha, 'beta': beta, 'gamma_reg': gamma_reg, 'learning_rate': learning_rate, 'lambda_entropy': lambda_entropy, 'hgt_dropout': hgt_dropout}}
        if np.mean(all_RMSE) > 0:
            final_results['regression'] = {'RMSE': float(np.mean(all_RMSE)), 'RMSE_std': float(np.std(all_RMSE)), 'MAE': float(np.mean(all_MAE)), 'MAE_std': float(np.std(all_MAE)), 'PCC': float(np.mean(all_PCC)), 'PCC_std': float(np.std(all_PCC)), 'SCC': float(np.mean(all_SCC)), 'SCC_std': float(np.std(all_SCC)), 'CI': float(np.mean(all_CI)), 'CI_std': float(np.std(all_CI))}
        result_json_path = os.path.join(path, 'final_results.json')
        with open(result_json_path, 'w') as f:
            json.dump(final_results, f, indent=2, default=str)
        logger.info(f'📄 Results saved to: {result_json_path}')
        logger.info(f"🏆 Final ACC: {final_results['ACC']:.4f} ± {final_results['ACC_std']:.4f}")
'\npython main_DrugCombDB_step2.py     --lambda-entropy 1     --use-gradnorm     --learning-rate 0.0001     --proj-dim 128     --hgt-layers 2 --hgt-heads 4 --hgt-dropout 0.1 --hgt-out-channels 768     --use-hvg --top-k-genes 5000 --cell-dropout 0.4 --cell-hidden-dim 512     --epochs 100 --early-stop-patience 15 --folds 5\n\n'