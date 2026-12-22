"""PolicyIK mdp.py quaternion helpers, Apache-2.0."""
import torch
def _quat_conjugate_wxyz(q: torch.Tensor) -> torch.Tensor:
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)


def _quat_multiply_wxyz(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, av = a[..., :1], a[..., 1:]
    bw, bv = b[..., :1], b[..., 1:]
    w = aw * bw - torch.sum(av * bv, dim=-1, keepdim=True)
    v = aw * bv + bw * av + torch.linalg.cross(av, bv, dim=-1)
    return torch.cat([w, v], dim=-1)


def quat_error_rotvec_body(curr_wxyz: torch.Tensor, goal_wxyz: torch.Tensor) -> torch.Tensor:
    """Shortest end-effector-frame rotation vector Log(R_curr^T R_goal)^vee."""
    rel = _quat_multiply_wxyz(_quat_conjugate_wxyz(curr_wxyz), goal_wxyz)
    rel = rel / torch.linalg.norm(rel, dim=-1, keepdim=True).clamp(min=1e-12)
    rel = torch.where(rel[..., :1] < 0.0, -rel, rel)
    vec = rel[..., 1:]
    nv = torch.linalg.norm(vec, dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(nv, rel[..., :1].clamp(min=0.0))
    scale = torch.where(nv > 1e-8, angle / nv, torch.full_like(nv, 2.0))
    return vec * scale


