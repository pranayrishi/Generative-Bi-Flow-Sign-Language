"""
ODE Solvers

Custom ODE solvers optimized for bi-flow video generation:
- Euler (fastest, fewer NFEs)
- Heun (good quality/speed tradeoff)
- RK4 (high quality)
- Adaptive (best quality, variable NFEs)
"""

import torch
from torch import Tensor
from typing import Callable, Optional, Tuple
from abc import ABC, abstractmethod


class ODESolver(ABC):
    """Base class for ODE solvers."""
    
    def __init__(self, num_steps: int = 10):
        self.num_steps = num_steps
        self.nfe = 0  # Neural function evaluations
    
    @abstractmethod
    def solve(
        self,
        func: Callable[[Tensor, Tensor], Tensor],
        x0: Tensor,
        t_span: Tuple[float, float] = (0.0, 1.0),
    ) -> Tensor:
        """
        Solve ODE dx/dt = func(t, x) from t_span[0] to t_span[1].
        
        Args:
            func: ODE function f(t, x) -> dx/dt
            x0: Initial state
            t_span: (start_time, end_time)
        
        Returns:
            Final state at t_span[1]
        """
        pass
    
    def reset_nfe(self):
        """Reset NFE counter."""
        self.nfe = 0


class EulerSolver(ODESolver):
    """
    Euler method (1st order).
    
    Fastest solver, suitable when num_steps >= 10.
    """
    
    def solve(
        self,
        func: Callable[[Tensor, Tensor], Tensor],
        x0: Tensor,
        t_span: Tuple[float, float] = (0.0, 1.0),
    ) -> Tensor:
        self.reset_nfe()
        
        t0, t1 = t_span
        dt = (t1 - t0) / self.num_steps
        
        x = x0
        t = t0
        
        for _ in range(self.num_steps):
            t_tensor = torch.tensor(t, device=x.device, dtype=x.dtype)
            dx = func(t_tensor, x)
            self.nfe += 1
            
            x = x + dt * dx
            t = t + dt
        
        return x


class HeunSolver(ODESolver):
    """
    Heun's method (2nd order, improved Euler).
    
    Good balance of quality and speed.
    """
    
    def solve(
        self,
        func: Callable[[Tensor, Tensor], Tensor],
        x0: Tensor,
        t_span: Tuple[float, float] = (0.0, 1.0),
    ) -> Tensor:
        self.reset_nfe()
        
        t0, t1 = t_span
        dt = (t1 - t0) / self.num_steps
        
        x = x0
        t = t0
        
        for _ in range(self.num_steps):
            t_tensor = torch.tensor(t, device=x.device, dtype=x.dtype)
            
            # Predictor (Euler step)
            k1 = func(t_tensor, x)
            self.nfe += 1
            
            x_pred = x + dt * k1
            
            # Corrector
            t_next = torch.tensor(t + dt, device=x.device, dtype=x.dtype)
            k2 = func(t_next, x_pred)
            self.nfe += 1
            
            # Average
            x = x + 0.5 * dt * (k1 + k2)
            t = t + dt
        
        return x


class RK4Solver(ODESolver):
    """
    Classic 4th order Runge-Kutta method.
    
    High quality, 4 NFEs per step.
    """
    
    def solve(
        self,
        func: Callable[[Tensor, Tensor], Tensor],
        x0: Tensor,
        t_span: Tuple[float, float] = (0.0, 1.0),
    ) -> Tensor:
        self.reset_nfe()
        
        t0, t1 = t_span
        dt = (t1 - t0) / self.num_steps
        
        x = x0
        t = t0
        
        for _ in range(self.num_steps):
            t_tensor = torch.tensor(t, device=x.device, dtype=x.dtype)
            
            k1 = func(t_tensor, x)
            self.nfe += 1
            
            t_half = torch.tensor(t + 0.5 * dt, device=x.device, dtype=x.dtype)
            k2 = func(t_half, x + 0.5 * dt * k1)
            self.nfe += 1
            
            k3 = func(t_half, x + 0.5 * dt * k2)
            self.nfe += 1
            
            t_next = torch.tensor(t + dt, device=x.device, dtype=x.dtype)
            k4 = func(t_next, x + dt * k3)
            self.nfe += 1
            
            x = x + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
            t = t + dt
        
        return x


class MidpointSolver(ODESolver):
    """
    Midpoint method (2nd order).
    
    Alternative to Heun with similar quality.
    """
    
    def solve(
        self,
        func: Callable[[Tensor, Tensor], Tensor],
        x0: Tensor,
        t_span: Tuple[float, float] = (0.0, 1.0),
    ) -> Tensor:
        self.reset_nfe()
        
        t0, t1 = t_span
        dt = (t1 - t0) / self.num_steps
        
        x = x0
        t = t0
        
        for _ in range(self.num_steps):
            t_tensor = torch.tensor(t, device=x.device, dtype=x.dtype)
            
            # Half step
            k1 = func(t_tensor, x)
            self.nfe += 1
            
            x_mid = x + 0.5 * dt * k1
            t_mid = torch.tensor(t + 0.5 * dt, device=x.device, dtype=x.dtype)
            
            # Full step using midpoint slope
            k2 = func(t_mid, x_mid)
            self.nfe += 1
            
            x = x + dt * k2
            t = t + dt
        
        return x


class AdaptiveSolver(ODESolver):
    """
    Adaptive step size solver using error estimation.
    
    Best quality but variable NFEs.
    """
    
    def __init__(
        self,
        num_steps: int = 10,
        rtol: float = 1e-5,
        atol: float = 1e-5,
        max_steps: int = 1000,
    ):
        super().__init__(num_steps)
        self.rtol = rtol
        self.atol = atol
        self.max_steps = max_steps
    
    def solve(
        self,
        func: Callable[[Tensor, Tensor], Tensor],
        x0: Tensor,
        t_span: Tuple[float, float] = (0.0, 1.0),
    ) -> Tensor:
        """Adaptive RK45 solver."""
        self.reset_nfe()
        
        t0, t1 = t_span
        
        # Initial step size
        dt = (t1 - t0) / self.num_steps
        dt_min = (t1 - t0) / self.max_steps
        
        x = x0
        t = t0
        
        steps = 0
        while t < t1 and steps < self.max_steps:
            # Ensure we don't overshoot
            if t + dt > t1:
                dt = t1 - t
            
            # Compute RK4 and RK5 estimates
            x_rk4, x_rk5 = self._rk45_step(func, t, x, dt)
            
            # Error estimation
            error = self._compute_error(x_rk4, x_rk5)
            tolerance = self.atol + self.rtol * torch.max(x.abs(), x_rk5.abs())
            error_ratio = (error / tolerance).max().item()
            
            if error_ratio <= 1.0:
                # Accept step
                x = x_rk5
                t = t + dt
                steps += 1
            
            # Adjust step size
            if error_ratio > 0:
                factor = 0.9 * (1.0 / error_ratio) ** 0.2
                factor = max(0.1, min(factor, 10.0))
                dt = max(dt_min, dt * factor)
            
            if dt < dt_min:
                dt = dt_min
        
        return x
    
    def _rk45_step(
        self,
        func: Callable,
        t: float,
        x: Tensor,
        dt: float,
    ) -> Tuple[Tensor, Tensor]:
        """Compute RK4 and RK5 estimates for error control."""
        device = x.device
        dtype = x.dtype
        
        # Butcher tableau coefficients for RK45
        k1 = func(torch.tensor(t, device=device, dtype=dtype), x)
        self.nfe += 1
        
        k2 = func(torch.tensor(t + 0.25*dt, device=device, dtype=dtype), 
                 x + 0.25*dt*k1)
        self.nfe += 1
        
        k3 = func(torch.tensor(t + 0.375*dt, device=device, dtype=dtype),
                 x + (3/32)*dt*k1 + (9/32)*dt*k2)
        self.nfe += 1
        
        k4 = func(torch.tensor(t + (12/13)*dt, device=device, dtype=dtype),
                 x + (1932/2197)*dt*k1 - (7200/2197)*dt*k2 + (7296/2197)*dt*k3)
        self.nfe += 1
        
        k5 = func(torch.tensor(t + dt, device=device, dtype=dtype),
                 x + (439/216)*dt*k1 - 8*dt*k2 + (3680/513)*dt*k3 - (845/4104)*dt*k4)
        self.nfe += 1
        
        k6 = func(torch.tensor(t + 0.5*dt, device=device, dtype=dtype),
                 x - (8/27)*dt*k1 + 2*dt*k2 - (3544/2565)*dt*k3 + (1859/4104)*dt*k4 - (11/40)*dt*k5)
        self.nfe += 1
        
        # 4th order estimate
        x_rk4 = x + dt * ((25/216)*k1 + (1408/2565)*k3 + (2197/4104)*k4 - (1/5)*k5)
        
        # 5th order estimate
        x_rk5 = x + dt * ((16/135)*k1 + (6656/12825)*k3 + (28561/56430)*k4 - (9/50)*k5 + (2/55)*k6)
        
        return x_rk4, x_rk5
    
    def _compute_error(self, x_rk4: Tensor, x_rk5: Tensor) -> Tensor:
        """Compute error between RK4 and RK5 estimates."""
        return (x_rk4 - x_rk5).abs()


def get_solver(
    solver_type: str,
    num_steps: int = 10,
    **kwargs,
) -> ODESolver:
    """
    Get ODE solver by name.
    
    Args:
        solver_type: One of "euler", "heun", "rk4", "midpoint", "adaptive"
        num_steps: Number of integration steps
        **kwargs: Additional solver-specific arguments
    
    Returns:
        ODESolver instance
    """
    solvers = {
        "euler": EulerSolver,
        "heun": HeunSolver,
        "rk4": RK4Solver,
        "midpoint": MidpointSolver,
        "adaptive": AdaptiveSolver,
        "dopri5": AdaptiveSolver,  # Alias
    }
    
    if solver_type not in solvers:
        raise ValueError(f"Unknown solver: {solver_type}. Available: {list(solvers.keys())}")
    
    return solvers[solver_type](num_steps=num_steps, **kwargs)


class BiFlowODEWrapper:
    """
    Wrapper to use custom solvers with BiFlow model.
    """
    
    def __init__(
        self,
        velocity_net,
        condition: Tensor,
        solver_type: str = "euler",
        num_steps: int = 10,
    ):
        self.velocity_net = velocity_net
        self.condition = condition
        self.solver = get_solver(solver_type, num_steps)
    
    def _ode_func(self, t: Tensor, x: Tensor) -> Tensor:
        """ODE function for solver."""
        batch_size = x.shape[0]
        t_batch = t.expand(batch_size)
        return self.velocity_net(x, t_batch, self.condition)
    
    def solve(self, x0: Tensor) -> Tensor:
        """Solve ODE from t=0 to t=1."""
        return self.solver.solve(self._ode_func, x0)
    
    @property
    def nfe(self) -> int:
        """Get number of function evaluations."""
        return self.solver.nfe
