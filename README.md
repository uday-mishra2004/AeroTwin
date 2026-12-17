# AeroTwin

**Uday Mishra · Data Associate L1 Intern · Infotact Solutions**

A Physics-Informed Neural Network (PINN) designed to model transient heat conduction in a 1D rod. The experiment explores how incorporating the heat equation can improve predictions of internal temperatures beyond the last available temperature measurement.
## Explore the AeroTwin Project

- **AeroTwin_Report.pdf:** Provides a detailed overview of the experiment, including its methodology, visualizations, results, and key findings.

- **AeroTwin_Presentation.pptx:** Highlights the complete project workflow, experimental setup, model training process, and major outcomes.

- **demo.html:** Offers an offline interactive demonstration where you can adjust the slider to visualize and compare Analytical, Baseline, and PINN temperature profiles. Both models generate predictions directly in the browser using pre-trained exported weights.

- **results/metrics.csv:** Contains overall and late-stage model evaluation metrics. Additional CSV files include training labels, Exploratory Data Analysis (EDA), training progress, and individual test predictions.

## Reproduce the experiment

Python 3.10+ is required. Run these commands from the extracted AeroTwin folder. Training uses the CPU.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe train.py
.venv\Scripts\python.exe plots.py
.venv\Scripts\python.exe build_report.py
```

On macOS or Linux, replace `.venv\Scripts\python.exe` with `.venv/bin/python`. Run `python train.py --steps 100 --output smoke_results` for a quick pipeline check after activating your environment. The submitted results use 2,400 optimizer steps per model. Re-running with the defaults regenerates the results, report and demo. The PowerPoint records the submitted run.

## Experiment design

The reference solution is `sin(pi*x) * exp(-0.1*pi^2*t)`, with both ends held at zero and the initial temperature peaking at the midpoint. Position, time and temperature are normalized. The baseline and PINN have the same tanh network, initialization, 208 temperature labels and optimizer schedule. The PINN adds the residual of `u_t - 0.1*u_xx` at 192 randomly sampled locations per step.

Interior labels cover the first quarter of the time interval. Boundary values are supplied throughout, and the PINN sees the equation throughout. The benchmark evaluates both models on a held-out 60 × 60 interior grid, including a late-time slice with 2,700 points. A synthetic benchmark with known diffusivity makes the comparison reproducible. Extending the project to measured or multidimensional heat transfer would require a new validation study.

## Demo walkthrough

1. Start at `t = 0.10`. Point out the hottest part of the rod and the cold endpoints.
2. Move to `t = 0.50` and then `t = 0.90`. Compare the curves and read the three center temperatures.
3. Show the late-time RMSE and PDE residual RMSE in the report. The first measures agreement with reference temperatures, and the second measures agreement with the equation.

Reference: [Raissi, Perdikaris & Karniadakis (2019), Journal of Computational Physics](https://doi.org/10.1016/j.jcp.2018.10.045).

