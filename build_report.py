"""Build the PDF report and standalone browser demo from the recorded run."""
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
INK = colors.HexColor("#152a3b")
TEAL = colors.HexColor("#007f78")
MUTED = colors.HexColor("#49606e")
PAGE = (595, 842)
LEFT, WIDTH = 53, 489


def main():
    run = json.loads((RESULTS / "run.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(RESULTS / "metrics.csv").set_index(["model", "region"])
    data = pd.read_csv(RESULTS / "training_data.csv")
    report = canvas.Canvas(str(ROOT / "AeroTwin_Report.pdf"), pagesize=PAGE)
    report.setTitle("AeroTwin | 1D heat conduction with a PINN")
    report.setAuthor("Uday Mishra")

    def label(x, y, value, size=11, font="Helvetica", color=INK):
        report.setFillColor(color)
        report.setFont(font, size)
        report.drawString(x, y, value)

    def paragraph(y, value):
        for line in simpleSplit(value, "Helvetica", 11, WIDTH):
            label(LEFT, y, line)
            y -= 17
        return y - 14

    def heading(y, value):
        label(LEFT, y, value, 15, "Helvetica-Bold", TEAL)
        return y - 25

    def start(section, title):
        label(LEFT, 785, section, 11, "Helvetica-Bold", TEAL)
        label(LEFT, 743, title, 30, "Helvetica-Bold")
        report.setStrokeColor(colors.HexColor("#cfdddb"))
        report.line(LEFT, 720, LEFT + WIDTH, 720)
        return 687

    def finish(page):
        report.setStrokeColor(colors.HexColor("#cfdddb"))
        report.line(LEFT, 53, LEFT + WIDTH, 53)
        label(LEFT, 34, "AeroTwin   /   Uday Mishra", 9, color=MUTED)
        label(LEFT + WIDTH - 10, 34, str(page), 9, color=MUTED)
        report.showPage()

    def plot(name, top):
        asset = ImageReader(str(RESULTS / name))
        width, height = asset.getSize()
        scaled = WIDTH * height / width
        report.drawImage(asset, LEFT, top - scaled, width=WIDTH, height=scaled)
        return top - scaled - 20

    y = start("INFOTACT SOLUTIONS  /  INTERNSHIP PROJECT", "AeroTwin")
    label(LEFT, y, "Physics-informed learning for 1D heat conduction", 16, "Helvetica-Bold")
    label(LEFT, y - 32, "Uday Mishra  |  Data Associate L1 Intern", 12)
    label(LEFT, y - 52, "Data Science & Machine Learning  |  January 2027 submission", 11, color=MUTED)
    y = heading(y - 115, "Project question")
    y = paragraph(y, "Can a neural network predict how a rod cools when interior temperature readings are only available early in the process? This experiment compares two identical networks. Both learn from the same sparse labels, and one also learns from the heat equation.")
    y = heading(y - 14, "Physical setup")
    y = paragraph(y, "The rod has normalized length 1 and is observed over normalized time 0 to 1. Its thermal diffusivity is fixed at 0.1. The ends are held at zero normalized temperature, and the initial temperature is a sine profile with a peak at the center. The model assumes constant material properties and no internal heat source.")
    for equation in [
        "Heat equation     u_t = 0.1 u_xx",
        "Conditions         u(0,t) = u(1,t) = 0    and    u(x,0) = sin(pi x)",
        "Reference          u(x,t) = sin(pi x) exp(-0.1 pi^2 t)",
    ]:
        label(LEFT, y, equation, 11, "Courier")
        y -= 24
    paragraph(y - 12, "The analytical solution supplies synthetic observations and gives an independent reference at held-out coordinates. This is a controlled thermal benchmark motivated by the AeroTwin assignment.")
    finish(1)

    y = start("DATA AND EXPLORATORY ANALYSIS", "Where the labels come from")
    y = paragraph(y, f"The dataset contains {len(data)} labeled points. The interior contributes 64 seeded samples with t < 0.25. The initial profile contributes 48 samples. Each endpoint contributes 48 samples spread over the full time interval.")
    y = paragraph(y, "Preprocessing checks for missing values, duplicate coordinates and values outside the normalized range. Position and time are mapped from [0, 1] to [-1, 1] before entering the network. Temperature stays in its original normalized units.")
    y = plot("eda.png", y)
    y = paragraph(y, "The spike at zero comes from the fixed-temperature endpoints. The scatter shows why the late-time interior is a useful test region. Endpoint conditions are known throughout the run, while interior labels stop at t = 0.25.")
    y = heading(y - 10, "Evaluation grid")
    paragraph(y, "A separate 60 by 60 midpoint grid contains 3,600 interior coordinates. The 2,700 points with t > 0.25 form the late-time subset. Collocation points are sampled throughout the domain for the PINN. They supply the equation residual without temperature labels.")
    finish(2)

    y = start("MODEL AND TRAINING", "How the physics enters")
    y = paragraph(y, "Each network maps position and time to temperature using three hidden layers of 32 tanh units. Tanh is smooth, so PyTorch automatic differentiation can compute the second derivative in space.")
    y = heading(y - 8, "Training objectives")
    y = paragraph(y, "Baseline loss is mean squared error on the labeled dataset. The PINN loss adds the mean squared heat-equation residual, u_t - 0.1 u_xx, with weight 1. Each PINN step draws 192 new unlabeled collocation points.")
    y = paragraph(y, f"Both models start from the same weights (seed {run['seed']}) and use {run['steps']:,} Adam steps on CPU. The learning rate decreases from 0.003 to 0.0003 with cosine annealing.")
    y = plot("training.png", y)
    paragraph(y, "The curves show label fit for both models and equation fit for the PINN. Temperature accuracy is measured separately on the held-out grid.")
    finish(3)

    y = start("EVALUATION", "Temperature and equation error")
    columns = [LEFT, 146, 221, 289, 357, 433, 505]
    titles = ["Model", "Region", "MAE", "RMSE", "Max abs.", "Rel. L2", "PDE RMSE"]
    report.setFillColor(colors.HexColor("#e9f3f0"))
    report.rect(LEFT - 6, y - 8, WIDTH + 12, 25, fill=1, stroke=0)
    for x, title in zip(columns, titles):
        label(x, y, title, 9, "Helvetica-Bold")
    for (model, region), row in metrics.iterrows():
        y -= 21
        cells = [model, region, *[f"{row[key]:.4f}" for key in
                 ("mae", "rmse", "max_abs_error", "relative_l2", "residual_rmse")]]
        for x, cell in zip(columns, cells):
            label(x, y, cell, 9)
    y = paragraph(y - 28, "MAE, RMSE and maximum absolute error use normalized temperature. Relative L2 is the error norm divided by the reference norm. PDE RMSE measures how closely the predictions satisfy the heat equation at the test coordinates.")
    y = plot("profiles.png", y)
    y = plot("error_maps.png", y + 7)
    paragraph(y + 6, "The dashed line in the error maps marks the end of interior temperature labels. Both maps use the same error scale.")
    finish(4)

    y = start("CONCLUSION AND DEMO", "What the experiment shows")
    plain = metrics.loc[("Baseline", "late")]
    informed = metrics.loc[("PINN", "late")]
    comparison = "lower" if informed.rmse < plain.rmse else "higher"
    y = paragraph(y, f"Late-time temperature RMSE was {plain.rmse:.4f} for the baseline and {informed.rmse:.4f} for the PINN. The PINN had {comparison} error in this run. Late-time equation residual RMSE was {plain.residual_rmse:.4f} for the baseline and {informed.residual_rmse:.4f} for the PINN.")
    y = heading(y - 10, "Limits of the experiment")
    y = paragraph(y, "The labels come from a smooth, noiseless analytical solution with known diffusivity. The experiment uses one initialization and a single geometry. Late time tests transfer beyond the interior label window, with the physics and endpoint conditions available throughout the domain.")
    y = heading(y - 10, "Try the prediction")
    y = paragraph(y, "Open demo.html in a browser and move the time slider from 0.10 to 0.90. Compare the temperature at the center and watch the profiles flatten as the rod cools. The demo uses the exported weights and runs offline.")
    y = heading(y - 10, "Reproduce the run")
    y = paragraph(y, "Install requirements.txt, then run train.py, plots.py and build_report.py in order. The results folder records the training data, pointwise predictions, metric values, settings and model weights.")
    y = heading(y - 10, "Reference")
    paragraph(y, "Raissi, M., Perdikaris, P., and Karniadakis, G. E. (2019). Physics-informed neural networks. Journal of Computational Physics, 378, 686-707. doi:10.1016/j.jcp.2018.10.045")
    finish(5)
    report.save()

    template = (ROOT / "demo_template.html").read_text(encoding="utf-8")
    weights = (RESULTS / "weights.json").read_text(encoding="utf-8")
    (ROOT / "demo.html").write_text(template.replace("__MODEL_WEIGHTS__", weights), encoding="utf-8")


if __name__ == "__main__":
    main()

