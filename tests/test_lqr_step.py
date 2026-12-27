import torch

from mpc import util
from mpc.mpc import LinDx, QuadCost
from mpc.lqr_step import LQRStep


def test_lqr_step_trajectory_gradients():
    # min (x0^2 + u0^2 + x1^2 + u1^2)/2 subject to x1 = x0 + u0 + f
    # gives x1 = (x0 + f)/2, u0 = -x1 and u1 = 0.
    for offset in ('omitted', 'none', 'empty', 'affine'):
        x0 = torch.ones(1, 1, dtype=torch.double, requires_grad=True)
        C = torch.eye(2, dtype=torch.double).repeat(2, 1, 1, 1)
        c = torch.zeros(2, 1, 2, dtype=torch.double, requires_grad=True)
        F = torch.ones(1, 1, 1, 2, dtype=torch.double)
        f = None
        if offset == 'affine':
            f = torch.full((1, 1, 1), 0.25, dtype=torch.double, requires_grad=True)
        elif offset == 'empty':
            f = torch.empty(0, dtype=torch.double)

        dynamics = LinDx(F, f if offset == 'affine' else None)
        u = torch.zeros(2, 1, 1, dtype=torch.double)
        x = util.get_traj(2, u, x_init=x0.detach(), dynamics=dynamics)
        step = LQRStep(1, 1, 2, true_cost=QuadCost(C, c), true_dynamics=dynamics,
                       current_x=x, current_u=u)
        args = (x0, C, c, F) if offset == 'omitted' else (x0, C, c, F, f)
        states, controls, *diagnostics = step(*args)
        (states[1] + 3 * controls[0]).sum().backward()

        assert len(diagnostics) == 4
        assert all(not value.requires_grad for value in diagnostics)
        expected = 0.625 if offset == 'affine' else 0.5
        assert states[1].item() == expected
        assert controls[0].item() == -expected
        assert x0.grad.item() == -1
        assert c.grad[0, 0, 1].item() == -2
        assert c.grad[1, 0, 0].item() == -2
        if offset == 'affine':
            assert f.grad.item() == -1
