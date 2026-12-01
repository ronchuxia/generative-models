from abc import ABC, abstractmethod
import torch
import torch.nn as nn


class ODE(ABC):
    @abstractmethod
    def u(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        """
        Compute velocity ut at state x at time t.

        Args:
            x: The state. Shape (b, d).
            t: The time. Shape (b,).
            y: The condition. Shape (b,).

        Returns:
            The velocity ut at state x at time t. Shape (b, d).
        """
        pass

    def flow(self, x0: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        """
        Compute state xt given initial state x0.

        Args:
            x0: The initial state. Shape (b, d).
            t: The time. Shape (b, l).
            y: The condition. Shape (b,).

        Returns:
            The state xt. Shape (b, l, d).
        """
        raise NotImplementedError("This ODE doesn't have a closed form flow.")


class LinearVectorFieldODE(ODE):
    def __init__(self, theta: float) -> None:
        super().__init__()
        self.theta = theta
    
    def u(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        return - self.theta * x

    def flow(self, x0: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        return torch.exp(- self.theta * t)[:, :, None] * x0[:, None, :]


class NeuralODE(ODE):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def u(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        return self.model(x, t[:, None])


class GuidedNeuralODE(ODE):
    def __init__(self, model: nn.Module, scale: float) -> None:
        super().__init__()
        self.model = model
        self.scale = scale

    def u(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        u_cond = self.model(x, t[:, None], y, mask=None)
        u_uncond = self.model(x, t[:, None], y, mask=torch.ones_like(y, dtype=torch.bool))
        u = u_uncond + self.scale * (u_cond - u_uncond)
        return u
