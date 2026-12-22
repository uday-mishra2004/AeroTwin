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
### 1. Initial Temperature Distribution (`t = 0.10`)

To begin the demonstration, set the time slider to `t = 0.10`. At this initial stage, we can observe how heat is distributed along the entire length of the rod. As shown in the temperature distribution graph, the temperature is highest in the middle region of the rod and gradually decreases as we move towards the left and right ends.

The center of the rod contains the maximum amount of heat at this particular time, while both endpoints maintain a temperature of zero. This happens because fixed boundary conditions are applied at both ends of the rod, which means their temperatures remain constant throughout the simulation.

If we carefully observe the temperature curve, we can see that it forms a smooth, symmetrical pattern, with the highest point at the center and the lowest points at both boundaries. This indicates that heat is initially concentrated around the middle portion and begins to spread towards the colder ends of the rod.

At this stage, the temperature difference between the center and the endpoints is clearly visible. This difference is responsible for the movement of heat from the hotter region towards the colder regions. Therefore, this initial temperature distribution provides a clear understanding of the starting thermal condition of the rod and serves as a reference point for observing how the temperature gradually changes over time in the next stages of the simulation.
2. **Temperature Changes Over Time (`t = 0.50` and `t = 0.90`)**

   Gradually move the time slider to `t = 0.50` and then to `t = 0.90`. Compare the temperature curves at these different time points. Explain how heat gradually spreads from the hotter central region towards the colder ends. As time increases, the center temperature decreases, and the overall temperature distribution becomes smoother. This demonstrates how the heat equation describes the process of heat diffusion over time.

3. **Model Performance and Error Analysis**

   Finally, open the project report and present the late-time RMSE and PDE Residual RMSE values. Explain that RMSE (Root Mean Square Error) measures the difference between the model's predicted temperatures and the analytical reference solution. A lower RMSE indicates that the predictions are closer to the reference values.

   Similarly, PDE Residual RMSE measures how accurately the Physics-Informed Neural Network (PINN) satisfies the heat equation during training. A lower residual indicates better agreement with the governing physical equation.

   Together, these two measurements help evaluate both the prediction accuracy and the physical consistency of the model.

Reference: [Raissi, Perdikaris & Karniadakis (2019), Journal of Computational Physics](https://doi.org/10.1016/j.jcp.2018.10.045).

