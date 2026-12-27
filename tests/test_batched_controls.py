import torch

from mpc.mpc import LinDx, MPC, QuadCost


def test_unconstrained_batch_with_singular_control_block():
    # The second control is unused for one system and penalized for the other.
    T = 3
    C = torch.eye(3, dtype=torch.double).repeat(T, 2, 1, 1)
    C[:, 0, 2, 2] = 0
    c = torch.zeros(T, 2, 3, dtype=torch.double)
    F = torch.tensor([[[[1., 1., 0.]], [[1., 1., 1.]]]], dtype=torch.double)
    F = F.repeat(T - 1, 1, 1, 1)
    x0 = torch.tensor([[1.], [-2.]], dtype=torch.double)

    def solve(index):
        return MPC(1, 2, T, n_batch=len(index), verbose=-1)(
            x0[index], QuadCost(C[:, index], c[:, index]), LinDx(F[:, index], None)
        )

    x, u, obj = solve([0, 1])
    for i in range(2):
        xi, ui, obji = solve([i])
        assert torch.allclose(x[:, i], xi[:, 0])
        assert torch.allclose(u[:, i], ui[:, 0])
        assert torch.allclose(obj[i], obji[0])
    assert torch.equal(u[:, 0, 1], torch.zeros_like(u[:, 0, 1]))
