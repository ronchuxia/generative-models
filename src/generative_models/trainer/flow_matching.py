from .trainer import Trainer
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from tqdm import tqdm
import wandb
from collections.abc import Callable
from torch.func import grad


class GaussianOTFlowMatchingTrainer(Trainer):
    """Flow matching trainer using Gaussian probability path, conditioned on data z."""

    def __init__(self, model: nn.Module, dataset: Dataset, config: dict) -> None:
        super().__init__(model, dataset, config)

    def train_iter(self, batch: tuple, progress: tqdm, step: int) -> None:
        """
        Train one iteration.

        Args:
            batch: (z,). A batch of data points z with shape (b, ...).
        """
        z = batch[0]
        b = z.shape[0]
        dim = len(z.shape)

        z = z.to(self.device)

        # Sample t
        t = torch.rand((b,), device=self.device).reshape((b,) + (1,) * (dim - 1))   # shape (b, 1, 1, ...)

        # Sample xt
        epsilon = torch.randn_like(z)   # shape (b, ...)
        xt = t * z + (1 - t) * epsilon  # shape (b, ...)

        # Predict ut_pred(xt)
        ut_pred = self.model(xt, t)

        # Compute ut_cond(xt|z)
        ut_cond = z - epsilon

        # Compute loss
        loss = torch.sum((ut_pred - ut_cond)**2) / b

        # Optimization step
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Log
        progress.set_postfix(loss=f"{loss.item():.2f}")
        if self.log:
            lr = self.optimizer.param_groups[0]["lr"]
            wandb.log({'loss': loss, 'lr': lr}, step)


class OTFlowMatchingTrainer(Trainer):
    """Flow matching trainer using OT probability path, conditioned on both source x and target z."""

    def __init__(self, model: nn.Module, dataset: Dataset, config: dict) -> None:
        super().__init__(model, dataset, config)

    def train_iter(self, batch: tuple, progress: tqdm, step: int) -> None:
        """
        Train one iteration.

        Args:
            batch: (x, z). A batch of source points x with shape (b, ...), and target points z with shape (b, ...).
        """
        x = batch[0]
        z = batch[1]
        b = z.shape[0]
        dim = len(z.shape)

        z = z.to(self.device)
        x = x.to(self.device)

        # Sample t
        t = torch.rand((b,), device=self.device).reshape((b,) + (1,) * (dim - 1))   # shape (b, 1, 1, ...)

        # Sample xt
        xt = t * z + (1 - t) * x  # shape (b, ...)

        # Predict ut_pred(xt)
        ut_pred = self.model(xt, t)

        # Compute ut_cond(xt|z,x)
        ut_cond = z - x

        # Compute loss
        loss = torch.sum((ut_pred - ut_cond)**2) / b

        # Optimization step
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Log
        progress.set_postfix(loss=f"{loss.item():.2f}")
        if self.log:
            lr = self.optimizer.param_groups[0]["lr"]
            wandb.log({'loss': loss, 'lr': lr}, step)


class FlowMatchingTrainer(Trainer):
    """Flow matching trainer using linear probability path, conditioned on both source x and target z."""

    def __init__(self, model: nn.Module, alpha: Callable[[torch.Tensor], torch.Tensor], beta: Callable[[torch.Tensor], torch.Tensor], dataset: Dataset, config: dict) -> None:
        super().__init__(model, dataset, config)
        self.alpha = alpha
        self.beta = beta
        self.dalpha_dt = grad(lambda t: self.alpha(t).sum())
        self.dbeta_dt = grad(lambda t: self.beta(t).sum())

    def train_iter(self, batch: tuple, progress: tqdm, step: int) -> None:
        """
        Train one iteration.

        Args:
            batch: (x, z). A batch of source points x with shape (b, ...), and target points z with shape (b, ...).
        """
        x = batch[0]
        z = batch[1]
        b = z.shape[0]
        dim = len(z.shape)

        z = z.to(self.device)
        x = x.to(self.device)

        # Sample t
        t = torch.rand((b,), device=self.device).reshape((b,) + (1,) * (dim - 1))   # shape (b, 1, 1, ...)

        # Sample xt
        xt = self.alpha(t) * z + self.beta(t) * x  # shape (b, ...)

        # Predict ut_pred(xt)
        ut_pred = self.model(xt, t)

        # Compute ut_cond(xt|z,x)
        ut_cond = self.dalpha_dt(t) * z + self.dbeta_dt(t) * x

        # Compute loss
        loss = torch.sum((ut_pred - ut_cond)**2) / b

        # Optimization step
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Log
        progress.set_postfix(loss=f"{loss.item():.2f}")
        if self.log:
            lr = self.optimizer.param_groups[0]["lr"]
            wandb.log({'loss': loss, 'lr': lr}, step)


class GuidedGaussianOTFlowMatchingTrainer(GaussianOTFlowMatchingTrainer):
    """Flow matching trainer using Gaussian probability path, with classifier free guidance."""

    def __init__(self, model: nn.Module, dataset: Dataset, config: dict) -> None:
        super().__init__(model, dataset, config)

        self.null_prob = self.config['null_prob']

    def train_iter(self, batch: tuple, progress: tqdm, step: int) -> None:
        """
        Train one iteration.
        
        Args:
            batch: (z, y). A batch of data points z with shape (b, ...), and labels y with shape (b,).
        """
        z, y = batch        
        b = z.shape[0]
        dim = len(z.shape)
        
        z = z.to(self.device)
        y = y.to(self.device)
        
        # Sample t
        t = torch.rand((b,), device=self.device).reshape((b,) + (1,) * (dim - 1))   # shape (b, 1, 1, ...)
        
        # Sample xt
        epsilon = torch.randn_like(z)   # shape (b, ...)
        xt = t * z + (1 - t) * epsilon  # shape (b, ...)

        # Sample mask
        mask = torch.rand((b,), device=self.device) < self.null_prob   # shape (b,)
        
        # Predict ut_pred(xt|y)
        ut_pred = self.model(xt, t, y, mask)
        
        # Compute ut_cond(xt|z,y)
        ut_cond = z - epsilon
        
        # Compute loss
        loss = torch.sum((ut_pred - ut_cond)**2) / b
        
        # Optimization step
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Log
        progress.set_postfix(loss=f"{loss.item():.2f}")
        if self.log:
            lr = self.optimizer.param_groups[0]["lr"]
            wandb.log({'loss': loss, 'lr': lr}, step)
