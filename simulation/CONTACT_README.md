# Contact-resistance model: how to reproduce the results

Raw data: `experiment/raw_data/2026-12-29_trial1.csv`, `..._trial2.csv` (36 readings each, copied from the handwritten sheets, not edited).
P21 of trial 2 (1.712 V) was hard to read and was confirmed by the team. Each electrode was fed through a 100 ohm series resistor.

    pip install numpy scipy matplotlib
    cd simulation
    python src/contact_model.py                                      # fit, leave-one-out test -> results/square/contact/
    python src/contact_figures.py ../experiment/setup_photo_rectified.jpg   # tables and figures
    python src/linearity_check.py                                    # straight line against logarithm along the sides
    python -m unittest discover -s tests                             # checks

MATLAB: open `matlab/contact_model_matlab.m`, press Run (no toolbox; set TRIAL = 1 or 2 at the top).

Model: Laplace's equation in the paper; at each copper edge phi = phi_metal + Lc * dphi/dn, Lc = rc/Rs.
Eight fitted values: Lc on the four sides of the inner square and at the four corners of the frame.

Resistances in ohms: `python src/resistance_ohm.py` explains the two methods (one ohmmeter reading on the setup, or a strip test).
