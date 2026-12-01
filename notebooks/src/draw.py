import torch
import matplotlib.pyplot as plt


def draw(x0, t, solver, y=None, num_steps=5, num_trajectories=10, device="cuda"):
    """
    Draw flow and trajectories.

    Args:
        x0: Shape (b, d).
        t: Shape (b, l).
    """
    b, l = t.shape
    x0 = x0.to(device)
    t = t.to(device)
    if y is not None:
        y = y.to(device)
    
    with torch.no_grad():
        x_pred = solver.simulate_trajectory(x0, t, whole=True, y=y)   # shape (b, l, d)
    
    x_pred = x_pred.cpu().numpy()
    t = t.cpu().numpy()
    if y is not None:
        y = y.cpu().numpy()

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection="3d")

    # Draw the simulated flow.
    for i in [*range(0, l-1, l//num_steps), l-1]:
        ax.scatter(
            x_pred[:, i, 0],
            x_pred[:, i, 1],
            t[:, i],
            s=0.1,
            alpha=0.1,
            depthshade=False
        )

    # Draw the simulated trajectories.
    for i in range(0, b, b//num_trajectories):
        ax.plot(
            x_pred[i, :, 0],
            x_pred[i, :, 1],
            t[i, :]
        )

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("t")
    plt.show()

    return x_pred