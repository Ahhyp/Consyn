import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional
import logging

class GradNorm:

    def __init__(self, task_names: List[str], alpha: float=1.5, device: torch.device=torch.device('cuda')):
        self.task_names = task_names
        self.alpha = alpha
        self.device = device
        self.initial_losses: Dict[str, float] = {}
        self.initialized = False
        self.loss_weights: Dict[str, torch.Tensor] = {}
        for task_name in task_names:
            self.loss_weights[task_name] = torch.tensor(1.0, requires_grad=True, device=device, dtype=torch.float32)
        self.grad_norms_history: Dict[str, List[float]] = {name: [] for name in task_names}
        self.logger = logging.getLogger('GradNorm')

    def initialize(self, initial_losses: Dict[str, float]):
        for (task_name, loss_val) in initial_losses.items():
            self.initial_losses[task_name] = loss_val
        self.initialized = True
        self.logger.info(f'GradNorm initialized with {len(initial_losses)} tasks')
        self.logger.info(f'Initial losses: {initial_losses}')

    def compute_loss_weights(self, current_losses: Dict[str, float], grad_norms: Dict[str, float]) -> Dict[str, float]:
        if not self.initialized:
            self.initialize(current_losses)
            return {name: 1.0 for name in self.task_names}
        loss_ratios = {}
        for task_name in self.task_names:
            if task_name in current_losses and task_name in self.initial_losses:
                if self.initial_losses[task_name] > 1e-08:
                    loss_ratios[task_name] = current_losses[task_name] / self.initial_losses[task_name]
                else:
                    loss_ratios[task_name] = 1.0
            else:
                loss_ratios[task_name] = 1.0
        avg_loss_ratio = np.mean(list(loss_ratios.values()))
        target_grad_norms = {}
        avg_grad_norm = np.mean(list(grad_norms.values())) if grad_norms else 1.0
        for task_name in self.task_names:
            r_i = loss_ratios.get(task_name, 1.0)
            if avg_loss_ratio > 1e-08:
                target_grad_norms[task_name] = avg_grad_norm * (r_i / avg_loss_ratio) ** self.alpha
            else:
                target_grad_norms[task_name] = avg_grad_norm
        K = len(self.task_names)
        normalized_weights = {}
        weight_sum = sum((self.loss_weights[task_name].detach().item() for task_name in self.task_names))
        for task_name in self.task_names:
            if weight_sum > 1e-08:
                normalized_weights[task_name] = K * self.loss_weights[task_name].detach().item() / weight_sum
            else:
                normalized_weights[task_name] = 1.0
        for task_name in self.task_names:
            if task_name in grad_norms:
                self.grad_norms_history[task_name].append(grad_norms[task_name])
        return normalized_weights

    def get_weight_parameters(self) -> List[torch.Tensor]:
        return [self.loss_weights[task_name] for task_name in self.task_names]

    def compute_gradnorm_loss(self, grad_norms: Dict[str, float], current_losses: Dict[str, float]) -> torch.Tensor:
        if not self.initialized:
            return torch.tensor(0.0, device=self.device)
        loss_ratios = {}
        for task_name in self.task_names:
            if task_name in self.initial_losses and self.initial_losses[task_name] > 1e-08:
                if task_name in current_losses:
                    loss_ratios[task_name] = current_losses[task_name] / self.initial_losses[task_name]
                else:
                    loss_ratios[task_name] = 1.0
            else:
                loss_ratios[task_name] = 1.0
        avg_loss_ratio = np.mean(list(loss_ratios.values()))
        avg_grad_norm = np.mean(list(grad_norms.values())) if grad_norms else 1.0
        gradnorm_loss_val = 0.0
        for task_name in self.task_names:
            if task_name in grad_norms:
                r_i = loss_ratios.get(task_name, 1.0)
                if avg_loss_ratio > 1e-08:
                    target_grad = avg_grad_norm * (r_i / avg_loss_ratio) ** self.alpha
                else:
                    target_grad = avg_grad_norm
                gradnorm_loss_val += abs(grad_norms[task_name] - target_grad)
        weight_grad_loss = sum((self.loss_weights[task_name] * 0.0 for task_name in self.task_names))
        return torch.tensor(gradnorm_loss_val, device=self.device) + weight_grad_loss

    def update_weights(self, gradnorm_loss: torch.Tensor, optimizer: torch.optim.Optimizer):
        optimizer.zero_grad()
        gradnorm_loss.backward()
        optimizer.step()

    def reset_initial_losses(self, current_losses: Dict[str, float]):
        for (task_name, loss_val) in current_losses.items():
            if task_name in self.initial_losses:
                self.initial_losses[task_name] = loss_val