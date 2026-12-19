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

## Experiment Design

The experiment uses the analytical solution `sin(pi*x) * exp(-0.1*pi^2*t)` to model heat diffusion, with zero-temperature conditions at both boundaries and an initial temperature profile that reaches its maximum at the center. Spatial position, time, and temperature are normalized for consistent model training.

Both the baseline neural network and the Physics-Informed Neural Network (PINN) use the same tanh architecture, weight initialization, 208 temperature training labels, and optimizer schedule to ensure a fair comparison. The key difference is that the PINN additionally incorporates the heat equation residual `u_t - 0.1*u_xx` at 192 randomly sampled interior points during each training step.

Temperature labels are provided within the first quarter of the time interval, while boundary conditions are enforced across the entire time domain. The PINN also uses the governing heat equation throughout the domain to incorporate physical knowledge into its learning process.

Model performance is evaluated on a held-out 60 × 60 interior grid, with additional evaluation on a late-time slice containing 2,700 points. This setup helps assess prediction accuracy beyond the limited labeled training region.

The experiment uses a synthetic dataset with a known thermal diffusivity coefficient, making the results reproducible and the comparison consistent. Applying this approach to real-world experimental measurements or multidimensional heat-transfer problems would require additional modeling and independent validation.
## Demo Walkthrough

1. Start at `t = 0.10` and highlight the temperature distribution along the rod, identifying the hottest region at the center and the cold endpoints.

2. Gradually move the slider to `t = 0.50` and `t = 0.90`. Compare the temperature curves at each stage and observe how the center temperature decreases over time.

3. Finally, present the late-time RMSE and PDE Residual RMSE values from the report. Explain that RMSE measures how closely the predicted temperatures match the reference solution, while PDE Residual RMSE indicates how accurately the model satisfies the heat equation.

Reference: [Raissi, Perdikaris & Karniadakis (2019), Journal of Computational Physics](https://doi.org/10.1016/j.jcp.2018.10.045).

