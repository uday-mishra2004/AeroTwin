"""Train and compare two neural models for transient heat conduction."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
ALPHA = 0.1
SEED = 42
LABEL_TIME_LIMIT = 0.25
MODELS = ("Baseline", "PINN")


def exact(points):
    x, t = points.T
    return torch.sin(torch.pi * x) * torch.exp(-ALPHA * torch.pi**2 * t)


def make_model():
    return nn.Sequential(
        nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(),
        nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1),
    )


def predict(model, points):
    # Scale both coordinates to [-1, 1]. Autograd includes this scaling.
    return model(2 * points - 1).squeeze(-1)


def residual(temperature, points, training=False):
    points = points.detach().requires_grad_(True)
    slope = torch.autograd.grad(temperature(points).sum(), points, create_graph=True)[0]
    curvature = torch.autograd.grad(slope[:, 0].sum(), points, create_graph=training)[0][:, 0]
    return slope[:, 1] - ALPHA * curvature


def dataset():
    rng = torch.Generator().manual_seed(SEED)
    interior = torch.rand((64, 2), generator=rng)
    interior[:, 1] *= LABEL_TIME_LIMIT
    initial = torch.stack((torch.linspace(0.01, 0.99, 48), torch.zeros(48)), dim=1)
    times = torch.linspace(0, 1, 48)
    left = torch.stack((torch.zeros_like(times), times), dim=1)
    right = torch.stack((torch.ones_like(times), times), dim=1)
    points = torch.cat((interior, initial, left, right))
    values = exact(points)
    values[-96:] = 0
    groups = ["interior"] * 64 + ["initial"] * 48 + ["left"] * 48 + ["right"] * 48
    return points, values, groups


def train(name, points, values, steps):
    torch.manual_seed(SEED)
    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.0003)
    rng = torch.Generator().manual_seed(SEED + 1)
    history = []
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        label_loss = (predict(model, points) - values).square().mean()
        if name == "PINN":
            collocation = torch.rand((192, 2), generator=rng)
            physics_loss = residual(
                lambda coordinates: predict(model, coordinates), collocation, training=True
            ).square().mean()
            loss = label_loss + physics_loss
        else:
            physics_loss = None
            loss = label_loss
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 50 == 0 or step == steps:
            history.append({
                "model": name, "step": step, "label_mse": label_loss.item(),
                "physics_mse": physics_loss.item() if physics_loss is not None else None,
                "objective": loss.item(),
            })
    return model.eval(), history


def evaluate(name, model, points, reference):
    estimates = predict(model, points).detach()
    physics_error = residual(lambda coordinates: predict(model, coordinates), points).detach()
    rows = []
    late = points[:, 1] > LABEL_TIME_LIMIT
    for region, mask in [("full", torch.ones_like(late)), ("late", late)]:
        error = estimates[mask] - reference[mask]
        rows.append({
            "model": name, "region": region, "n": int(mask.sum()),
            "mae": error.abs().mean().item(),
            "rmse": error.square().mean().sqrt().item(),
            "max_abs_error": error.abs().max().item(),
            "relative_l2": (error.norm() / reference[mask].norm()).item(),
            "residual_rmse": physics_error[mask].square().mean().sqrt().item(),
        })
    return estimates.numpy(), physics_error.numpy(), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.set_num_threads(1)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    points, values, groups = dataset()
    samples = pd.DataFrame(points.numpy(), columns=["x", "t"])
    samples["temperature"] = values.numpy()
    samples["group"] = groups
    assert samples.notna().all().all() and not samples.duplicated(["x", "t"]).any()
    assert samples[["x", "t", "temperature"]].ge(0).all().all()
    assert samples[["x", "t", "temperature"]].le(1).all().all()
    samples.to_csv(out / "training_data.csv", index=False)
    samples.groupby("group")["temperature"].describe().to_csv(out / "eda_summary.csv")

    axis = (torch.arange(60) + 0.5) / 60
    grid = torch.cartesian_prod(axis, axis)
    assert torch.cdist(grid, points, compute_mode="donot_use_mm_for_euclid_dist").min() > 0
    reference = exact(grid)
    torch.testing.assert_close(
        residual(exact, grid), torch.zeros_like(reference), atol=5e-7, rtol=0
    )
    evaluation = pd.DataFrame(grid.numpy(), columns=["x", "t"])
    evaluation["exact"] = reference.numpy()
    metrics, history, weights = [], [], {}
    for name in MODELS:
        model, records = train(name, points, values, args.steps)
        estimates, physics_error, rows = evaluate(name, model, grid, reference)
        evaluation[name.lower()] = estimates
        evaluation[name.lower() + "_residual"] = physics_error
        metrics.extend(rows)
        history.extend(records)
        weights[name] = [
            {"weight": layer.weight.detach().tolist(), "bias": layer.bias.detach().tolist()}
            for layer in model if isinstance(layer, nn.Linear)
        ]
        torch.save(model.state_dict(), out / f"{name.lower()}.pt")
        torch.testing.assert_close(
            predict(model, torch.tensor([[0.5, 0.6]])),
            predict_with_export(weights[name], torch.tensor([[0.5, 0.6]])),
        )
        print(f"{name} full RMSE {rows[0]['rmse']:.6f} | late RMSE {rows[1]['rmse']:.6f}")

    evaluation.to_csv(out / "test_predictions.csv", index=False)
    pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    (out / "run.json").write_text(json.dumps({
        "seed": SEED, "steps": args.steps, "alpha": ALPHA, "torch": torch.__version__,
        "numpy": np.__version__, "pandas": pd.__version__,
    }, indent=2), encoding="utf-8")
    (out / "weights.json").write_text(json.dumps(weights, separators=(",", ":")), encoding="utf-8")


def predict_with_export(layers, points):
    values = 2 * points - 1
    for layer in layers[:-1]:
        values = torch.tanh(values @ torch.tensor(layer["weight"]).T + torch.tensor(layer["bias"]))
    last = layers[-1]
    return (values @ torch.tensor(last["weight"]).T + torch.tensor(last["bias"])).squeeze(-1)


if __name__ == "__main__":
    main()

