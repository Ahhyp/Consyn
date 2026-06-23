import torch
import torch.nn as nn
import torch.nn.functional as F

class UncertaintyContrastiveLoss(nn.Module):

    def __init__(self, logger, record_stats=True, temperature=0.07, lambda_entropy=1.0):
        super().__init__()
        self.temperature = temperature
        self.lambda_entropy = lambda_entropy
        self.logger = logger
        self.last_stats = {}
        self.record_stats = record_stats

    def forward(self, feat_bio, feat_graph, logit_bio, logit_graph, labels=None, weight_bio=None, weight_graph=None):
        batch_size = feat_bio.size(0)
        device = feat_bio.device
        if weight_bio is not None and weight_graph is not None:
            sample_weights = (weight_bio + weight_graph).squeeze()
        else:
            prob_bio = F.softmax(logit_bio, dim=1)
            prob_graph = F.softmax(logit_graph, dim=1)
            prob_bio_clamped = torch.clamp(prob_bio, min=1e-09, max=1.0)
            prob_graph_clamped = torch.clamp(prob_graph, min=1e-09, max=1.0)
            entropy_bio = -(prob_bio * torch.log(prob_bio_clamped)).sum(dim=1)
            entropy_graph = -(prob_graph * torch.log(prob_graph_clamped)).sum(dim=1)
            weight_bio = torch.exp(torch.clamp(-self.lambda_entropy * entropy_bio, min=-20.0, max=0.0)).detach()
            weight_graph = torch.exp(torch.clamp(-self.lambda_entropy * entropy_graph, min=-20.0, max=0.0)).detach()
            sample_weights = weight_bio + weight_graph
        feat_bio_norm = F.normalize(feat_bio, dim=1)
        feat_graph_norm = F.normalize(feat_graph, dim=1)
        sim_matrix = torch.matmul(feat_bio_norm, feat_graph_norm.t()) / self.temperature
        exp_sim = torch.exp(sim_matrix)
        denominator = exp_sim.sum(dim=1, keepdim=True)
        pos_sim = torch.diag(exp_sim)
        log_prob = -torch.log(pos_sim / (denominator.squeeze() + 1e-09) + 1e-09)
        weighted_loss = sample_weights * log_prob
        total_loss = weighted_loss.sum() / (sample_weights.sum() + 1e-09)
        if self.record_stats:
            with torch.no_grad():
                pred_bio = torch.argmax(logit_bio, dim=1)
                pred_graph = torch.argmax(logit_graph, dim=1)
                correct_bio = (pred_bio == labels).float()
                correct_graph = (pred_graph == labels).float()
                self.last_stats = {'w_bio_mean': weight_bio.mean().item(), 'w_bio_std': weight_bio.std().item(), 'w_graph_mean': weight_graph.mean().item(), 'w_graph_std': weight_graph.std().item(), 'w_combined_mean': sample_weights.mean().item(), 'w_bio_min': weight_bio.min().item(), 'w_bio_max': weight_bio.max().item(), 'w_graph_min': weight_graph.min().item(), 'w_graph_max': weight_graph.max().item(), 'w_bio_correct': weight_bio[correct_bio == 1].mean().item() if correct_bio.sum() > 0 else 0.0, 'w_bio_wrong': weight_bio[correct_bio == 0].mean().item() if (1 - correct_bio).sum() > 0 else 0.0, 'w_graph_correct': weight_graph[correct_graph == 1].mean().item() if correct_graph.sum() > 0 else 0.0, 'w_graph_wrong': weight_graph[correct_graph == 0].mean().item() if (1 - correct_graph).sum() > 0 else 0.0, 'w_bio_diff': (weight_bio[correct_bio == 1].mean() - weight_bio[correct_bio == 0].mean()).item() if correct_bio.sum() > 0 and (1 - correct_bio).sum() > 0 else 0.0, 'w_graph_diff': (weight_graph[correct_graph == 1].mean() - weight_graph[correct_graph == 0].mean()).item() if correct_graph.sum() > 0 and (1 - correct_graph).sum() > 0 else 0.0, 'acc_bio': correct_bio.mean().item(), 'acc_graph': correct_graph.mean().item(), 'entropy_bio_mean': entropy_bio.mean().item(), 'entropy_bio_std': entropy_bio.std().item(), 'entropy_graph_mean': entropy_graph.mean().item(), 'entropy_graph_std': entropy_graph.std().item(), 'corr_bio': torch.corrcoef(torch.stack([entropy_bio, weight_bio]))[0, 1].item() if len(entropy_bio) > 1 else 0.0, 'corr_graph': torch.corrcoef(torch.stack([entropy_graph, weight_graph]))[0, 1].item() if len(entropy_graph) > 1 else 0.0}
        return total_loss