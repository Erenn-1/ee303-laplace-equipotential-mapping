# EE303 Project — Laplace Equation and Equipotential Field Mapping

**Concentric Square Electrodes on Conductive Paper: Exact Theory, Numerical Simulation, Experimental Measurements, and Contact-Resistance Diagnostics**

> **Course:** EE303 — Electromagnetic Fields (Fall 2026–2027)  
> **Institution:** Ankara Yıldırım Beyazıt University (AYBÜ), Department of Electrical and Electronics Engineering  
> **Team:** Mustafa Şahin  · Eren Bıyık  
> Code and report draft prepared with AI assistance (Claude), reviewed by the team.

---

## Quick Links

- **Live Interactive Demos (GitHub Pages):** [Launch Demo Portal](https://erenn-1.github.io/ee303-laplace-equipotential-mapping/)
  - [Contact-Resistance Live Simulator (`TR / EN`)](https://erenn-1.github.io/ee303-laplace-equipotential-mapping/contact_resistance_simulator.html) — real-time in-browser Laplace solver with contact-resistance slider (`perfect` → `our tape`) and ohmmeter/strip-test calculator.
  - [Interactive Virtual Lab Bench (`TR / EN`)](https://erenn-1.github.io/ee303-laplace-equipotential-mapping/interactive_lab_bench.html) — interactive lab bench with multimeter, power supply, field lines, linearity check, a step-by-step resistance lesson, and fault exploration.
- **Final Report (4 pages):** [`report/EE303_Project6_Final_Report.pdf`](report/EE303_Project6_Final_Report.pdf)
- **Final Presentation (8 slides):** [eport/EE303_Project6_Final_Presentation.pdf](report/EE303_Project6_Final_Presentation.pdf) · [Backup Slides (6 slides)](report/EE303_Project6_Backup_Slides.pdf) · [Speaker Notes](report/EE303_Project6_Speaker_Notes.txt)
- **Error & Loss Analysis:** [experiment/error_calculations.xlsx](experiment/error_calculations.xlsx) · [Trial 2 Loss & Error PDF](experiment/trial2_loss_and_error_analysis.pdf) · [All 72 Measured Values PDF](experiment/measured_values_summary.pdf)

---

## 1. Project Overview

In a charge-free region, the electrostatic potential obeys Laplace's equation ($\nabla^2 V = 0$). In a uniform conducting sheet carrying steady DC current, $\mathbf{J} = \sigma\mathbf{E}$ and $\nabla \cdot \mathbf{J} = 0$ yield the exact same equation, allowing a sheet of conductive paper and a multimeter to map electrostatic equipotentials.

We built concentric square copper-tape electrodes (**4 cm inner square** inside an **18 cm inner-side outer frame**) on gridded carbon-impregnated conductive paper, solved the geometry both **analytically** (conformal mapping) and **numerically** (Python & MATLAB finite-difference SOR), and mapped **36 probe points** across two experimental trials ($V_a' = 5.075\text{ V}$).

### Key Finding: Turning a Missed Target into an Engineering Specification

| Metric | Ideal Contact Model | Contact-Resistance Model (8 fitted $L_c$) | Leave-One-Out Cross-Validation |
|---|---:|---:|---:|
| **Trial 1 RMSE (max error)** | `1.46 V` (`3.30 V`) | `0.094 V` (`0.287 V`) | `0.125 V` |
| **Trial 2 RMSE (max error)** | `1.27 V` — **25.0%** (`2.93 V`) | `0.055 V` — **1.1%** (`0.117 V`) | `0.075 V` — **1.5%** |
| **Points within $\pm 2u_c$ (target $\ge 90\%$)** | `5.6%` (T1) / `0%` (T2) | — | — |
| **Computed $R / R_s$** | `0.225` | `1.45` (T2) | — |

- **What happened:** Just 5 mm outside the `5.075 V` inner copper square, the paper read only `1.60–2.12 V` instead of the ideal `4.53 V`. The adhesive layer under the copper tape acted as a distributed contact resistance at both boundaries.
- **Voltage split (Trial 2):** **~60%** (`3.1 V`) dropped across the inner-square contact, **~20%** (`1.0 V`) across the conductive paper, and **~20%** (`1.0 V`) across the outer-frame contact.
- **Independent confirmation:** For Trial 1, the contact model predicted `0.76 V` across the frame contact—matching the `~0.8 V` measured on the paper outside the grounded frame.
- **Laplace verified inside the paper:** Even with contact drops at the edges, the potential inside the paper decreases **logarithmically** rather than linearly ($R^2 = 0.992$ vs. $R^2 = 0.942$ in Trial 2; first cm drops `0.232 V`, last cm drops `0.072 V`).
- **Actionable design spec:** To satisfy the original $\pm 2u_c$ accuracy target across all 36 points, the electrode contact length must satisfy **$L_c \le 1\text{ mm}$** (verifiable before mapping with a multimeter: $\varphi \ge 0.96$ at 1 mm from the inner square and $\varphi \le 0.02$ at 1 mm inside the frame).

---

## 2. Visual Summary

### Experimental Setup & Contact-Resistance Mechanism
![Setup and contact resistance sketch](simulation/figures/square/contact/setup_and_contact.png)

### Trial 2: Theory vs. Ideal Model vs. Contact-Resistance Model
![Trial 2 comparison results](simulation/figures/square/contact/results_trial2.png)

### Linearity Check Along the Four Sides (Logarithmic vs. Linear Decay)
![Linearity check](simulation/figures/square/contact/linearity.png)

---

## 3. Repository Structure

```text
ee303-laplace-equipotential-mapping/
├── README.md
├── report/
│   ├── EE303_Project6_Final_Report.pdf            # 4-page final technical report
│   └── EE303_Project6_Final_Presentation.pptx     # 8-slide final demo presentation
├── docs/                                          # GitHub Pages interactive demos
│   ├── index.html                                 # Demo portal landing page
│   ├── contact_resistance_simulator.html          # Live Laplace & contact-resistance simulator
│   └── interactive_lab_bench.html                 # Interactive virtual lab bench (TR/EN)
├── experiment/
│   ├── raw_data/
│   │   ├── 2026-12-29_trial1.csv                  # Unedited Trial 1 raw measurements (36 pts)
│   │   └── 2026-12-29_trial2.csv                  # Unedited Trial 2 raw measurements (36 pts)
│   ├── measurement_forms_square/
│   │   ├── session1_main_measurement.csv          # Randomized 3-repeat measurement form
│   │   └── half_voltage_scan.csv                  # Half-voltage invariance check form
│   ├── measurement_template_square.csv            # 36-point coordinate list
│   ├── measurement_template_square_handwritten_trial2.pdf  # Scanned Trial 2 handwritten sheet
│   └── setup_photo_rectified.jpg                  # Perspective-corrected setup photograph
└── simulation/
    ├── CONTACT_README.md                          # Quick reproduction notes
    ├── src/
    │   ├── laplace_square.py                      # Exact conformal map + 5-point SOR solver
    │   ├── run_simulation_square.py               # Ideal-contact simulation & grid convergence
    │   ├── contact_model.py                       # Robin-BC finite-volume solver & Lc fitting + LOO
    │   ├── contact_figures.py                     # Generates report figures and summary tables
    │   ├── linearity_check.py                     # Linear vs. logarithmic decay comparison
    │   ├── resistance_ohm.py                      # Converts R/Rs ratios to ohms (2 methods)
    │   ├── process_measurements_square.py         # Measurement processing & uncertainty budget
    │   ├── square_plan.py                         # 36-point grid geometry definition
    │   └── make_square_templates.py               # Generates CSV measurement templates
    ├── matlab/
    │   ├── run_simulation_square_matlab.m         # Independent MATLAB ideal solver (no toolbox)
    │   └── contact_model_matlab.m                 # Independent MATLAB contact-model fit
    ├── tests/
    │   ├── test_square.py                         # Unit tests for ideal solver & processing
    │   └── test_contact.py                        # Unit tests for contact-resistance model
    ├── notebooks/
    │   └── EE303_Laplace_Square_Simulation.ipynb  # Interactive Jupyter notebook
    ├── results/square/                            # Generated CSV & JSON numerical outputs
    └── figures/square/                            # Generated PNG plots
```

---

## 4. Reproducing the Results

### Python
```bash
pip install numpy scipy matplotlib
cd simulation

# 1. Ideal-contact solver & grid convergence study
python src/run_simulation_square.py

# 2. Contact-resistance model fit & leave-one-out cross-validation
python src/contact_model.py

# 3. Generate report figures and tables
python src/contact_figures.py ../experiment/setup_photo_rectified.jpg

# 4. Linear vs. logarithmic radial decay test
python src/linearity_check.py

# 5. Run all unit tests
python -m unittest discover -s tests
```

### MATLAB (No Toolbox Required)
- Ideal solver: open `simulation/matlab/run_simulation_square_matlab.m` and press **Run**.
- Contact-resistance model: open `simulation/matlab/contact_model_matlab.m`, set `TRIAL = 1` or `2` at the top, and press **Run**.

---

## 5. References

1. D. K. Cheng, *Field and Wave Electromagnetics*, 2nd ed., Addison-Wesley, 1989, Ch. 4–5.
2. H. J. Riblet, "Expansions for the capacitance of a square in a square with a comparison," *IEEE Trans. Microwave Theory Tech.*, 1996, doi: `10.1109/22.481585`.
3. PASCO scientific, *Conductive Paper with Grid PK-9025B*, product manual.
