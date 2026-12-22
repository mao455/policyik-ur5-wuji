import math
"""Bench2Dex adaptation of PolicyIK. History belongs to the action term."""
import torch
from isaaclab.managers import SceneEntityCfg

def tolerance_error_state(env, command_name, asset_cfg, tau_p, tau_r_rad):
    t = env.action_manager.get_term("arm")
    t.measure()
    return t.rho, t.before, t.fresh

def error_history_obs(env, command_name: str, asset_cfg: SceneEntityCfg, tau_p: float = 0.001,
                      tau_r_deg: float = 0.2, d0: float = 20.0) -> torch.Tensor:
    """h_t = [clip(b_{t-1} / d0, 0, 1), clip((rho_t - b_{t-1}) / d0, 0, 1)]."""
    rho, best, _ = tolerance_error_state(env, command_name, asset_cfg, tau_p, math.radians(tau_r_deg))
    return torch.stack([torch.clamp(best / d0, 0.0, 1.0),
                        torch.clamp((rho - best) / d0, 0.0, 1.0)], dim=1)


def improvement_reward(env, command_name: str, asset_cfg: SceneEntityCfg, tau_p: float = 0.001,
                       tau_r_deg: float = 0.2, beta: float = 0.5) -> torch.Tensor:
    """[U(rho_t) - U(b_{t-1})]_+ with U(rho) = 0.5 * (1 + tanh((1 - rho) / beta)); zero when the goal changes."""
    rho, best_before, reset = tolerance_error_state(env, command_name, asset_cfg, tau_p, math.radians(tau_r_deg))
    u = 0.5 * (1.0 + torch.tanh((1.0 - rho) / beta))
    ub = 0.5 * (1.0 + torch.tanh((1.0 - best_before) / beta))
    f = (u - ub).clamp(min=0.0)
    return torch.where(reset, torch.zeros_like(f), f)



def potential_shaping(env, command_name, asset_cfg, gamma=0.99, tau_p=0.001, tau_r_deg=0.2, cap=50.):
    t = env.action_manager.get_term("arm")
    t.measure()
    return t.shaping

def backslide_penalty(env, command_name: str, asset_cfg: SceneEntityCfg, tau_p: float = 0.001,
                      tau_r_deg: float = 0.2, cap: float = 3.0) -> torch.Tensor:
    """-min(cap, [rho_t - b_{t-1}]_+); zero when the goal changes."""
    rho, best, reset = tolerance_error_state(env, command_name, asset_cfg, tau_p, math.radians(tau_r_deg))
    pen = torch.clamp(rho - best, min=0.0).clamp(max=cap)
    return -torch.where(reset, torch.zeros_like(pen), pen)


def dwell_reward(env, command_name: str, asset_cfg: SceneEntityCfg, tau_p: float = 0.001,
                 tau_r_deg: float = 0.2, rho_max: float = 1.0) -> torch.Tensor:
    """1[rho_t <= rho_max]; zero when the goal changes."""
    rho, _, reset = tolerance_error_state(env, command_name, asset_cfg, tau_p, math.radians(tau_r_deg))
    r = (rho <= rho_max).to(rho.dtype)
    return torch.where(reset, torch.zeros_like(r), r)


def joint_margin_cost(env, asset_cfg: SceneEntityCfg, command_name: str = "", rho_gate: float = 0.0,
                      body_cfg: SceneEntityCfg | None = None, eps: float = 0.05) -> torch.Tensor:
    """clip(1 - min_j m_j / eps, 0, 1) with m_j the range-normalized distance of joint j to its nearer soft limit;
    applied only while rho > rho_gate when rho_gate > 0."""

    t = env.action_manager.get_term("arm")
    q,lim=t.q,t.limits
    lo, hi = lim[..., 0], lim[..., 1]
    rng = (hi - lo).clamp(min=1e-6)
    margin = (torch.minimum(q - lo, hi - q) / rng).min(dim=-1).values
    pen = (1.0 - margin / eps).clamp(min=0.0, max=1.0)
    if rho_gate > 0.0:
        rho, _, _ = tolerance_error_state(env, command_name, body_cfg, 0.001, math.radians(0.2))
        pen = pen * (rho > rho_gate).to(pen.dtype)
    return pen


