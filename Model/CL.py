from torch.nn.modules.loss import _Loss
import torch.nn.functional as F
import torch
device = torch.device('cuda:0')

class MMLoss(_Loss):

    def __init__(self, tau: float=1) -> None:
        super(MMLoss, self).__init__()
        self.tau = tau

    def forward(self, f0, f1, p0, p1, labels):
        feature_a = f0 / f0.norm(dim=-1, keepdim=True)
        feature_b = f1 / f1.norm(dim=-1, keepdim=True)
        predict_a = torch.argmax(F.softmax(p0, dim=1), dim=1)
        predict_b = torch.argmax(F.softmax(p1, dim=1), dim=1)
        feature_a_ = feature_a.detach()
        feature_b_ = feature_b.detach()
        a_pre = predict_a.eq(labels)
        a_pre_ = ~a_pre
        b_pre = predict_b.eq(labels)
        b_pre_ = ~b_pre
        a_b_pre = torch.gt(a_pre | b_pre, 0)
        a_b_pre_ = torch.gt(a_pre & b_pre, 0)
        a_ = a_pre_ | a_b_pre_
        b_ = b_pre_ | a_b_pre_
        if True not in a_b_pre:
            a_b_pre = ~a_b_pre
            a_ = ~a_
            b_ = ~b_
        mask = a_b_pre.float()
        feature_a_f = [feature_a[i].clone() for i in range(feature_a.shape[0])]
        for i in range(feature_a.shape[0]):
            if not a_[i]:
                feature_a_f[i] = feature_a_[i].clone()
        feature_a_f = torch.stack(feature_a_f)
        feature_b_f = [feature_b[i].clone() for i in range(feature_b.shape[0])]
        for i in range(feature_b.shape[0]):
            if not b_[i]:
                feature_b_f[i] = feature_b_[i].clone()
        feature_b_f = torch.stack(feature_b_f)
        logits = torch.div(torch.matmul(feature_a_f, feature_b_f.T), self.tau)
        (logits_max, _) = torch.max(logits, dim=1, keepdim=True)
        exp_logits = torch.exp(logits - logits_max.detach())[0]
        mean_log_pos = -torch.log((mask * exp_logits).sum() / exp_logits.sum() / mask.sum())
        return mean_log_pos