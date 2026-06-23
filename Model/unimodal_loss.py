import torch
import torch.nn as nn

class UnimodalAuxiliaryLoss(nn.Module):

    def __init__(self):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, logit_bio, logit_graph, labels):
        loss_bio = self.criterion(logit_bio, labels)
        loss_graph = self.criterion(logit_graph, labels)
        return (loss_bio, loss_graph)