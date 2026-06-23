import torch
import torch.nn.functional as F

def pairwise_ranking_loss(logits: torch.Tensor, labels: torch.Tensor, margin: float=1.0, temperature: float=1.0, mode: str='logistic') -> torch.Tensor:
    scores = logits[:, 1] - logits[:, 0]
    pos_mask = labels == 1
    neg_mask = labels == 0
    pos_scores = scores[pos_mask]
    neg_scores = scores[neg_mask]
    if pos_scores.numel() == 0 or neg_scores.numel() == 0:
        return torch.tensor(0.0, device=logits.device, requires_grad=True)
    diff = pos_scores.unsqueeze(1) - neg_scores.unsqueeze(0)
    if mode == 'margin':
        loss_matrix = torch.relu(margin - diff)
    elif mode == 'logistic':
        loss_matrix = torch.log(1 + torch.exp(-diff / temperature))
    else:
        raise ValueError(f'Unsupported ranking mode: {mode}')
    return loss_matrix.mean()