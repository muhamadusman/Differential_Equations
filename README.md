<div align="center">

# Differential Equations

**Approximating the solution of coupled differential equations with a neural network**

![Python](https://img.shields.io/badge/Python-3-3776ab?logo=python&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-solve__bvp-8caae6?logo=scipy&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-ff6f00?logo=tensorflow&logoColor=white)

[Overview](#overview) · [The equations](#the-equations) · [Getting started](#getting-started) · [The network](#the-network) · [Using other parameters](#using-other-parameters) · [Citation](#citation)

</div>

## Overview

This project solves two coupled, nonlinear differential equations for the velocity and temperature across a channel, then trains a neural network to reproduce the solution.

<p align="center">
  <img src="images/overview.png" width="900" alt="Project overview in four steps. 1: two coupled differential equations describe velocity and temperature between a cool and a warm wall. 2: a SciPy boundary value solver computes both curves at 1000 points. 3: a fully connected network with 16 inputs, hidden layers of 64 and 32 units and 2 outputs learns the solution. 4: the predicted velocity and temperature are compared with the numerical solution.">
  <br>
  <sub>The curves are the numerical solution calculated by <code>preparedata.py</code>.</sub>
</p>

## The equations

The velocity $f$ and temperature $\theta$ depend on the position $\eta$ between the walls at $\eta = -1$ and $\eta = 1$:

$$f'' = \frac{M^2 (f + 1) + P}{\gamma_1 + 3 \gamma_2 (f')^2}$$

$$\theta'' = -Br \cdot f' \left( \gamma_1 f' + \gamma_2 (f')^3 \right)$$

with the boundary conditions

$$f(-1) = f(1) = 0, \qquad \theta(-1) = 0, \qquad \theta(1) = 1$$

$P$ is calculated from the parameters $a_1, a_2, a_3$, $E_1, E_2, E_3$, $x$ and $t$. The default values are:

| Parameter | In the code | Value |
| --- | --- | --- |
| $M$ | `M` | 0.5 |
| $Br$ (Brinkman number) | `brickman` | 0.3 |
| $\gamma_1, \gamma_2$ | `gamma1`, `gamma2` | 0.9, 0.22 |
| $a_1, a_2, a_3$ | `a1`, `a2`, `a3` | 0.01, 0.02, 0.03 |
| $E_1, E_2, E_3$ | `E1`, `E2`, `E3` | 0.1, 0.2, 0.3 |
| $x, t$ | `x`, `t` | π/4, 0.01 |

## Getting started

### 1. Install

```bash
git clone https://github.com/muhamadusman/Differential_Equations.git
cd Differential_Equations
pip install numpy scipy pandas matplotlib scikit-learn tensorflow
```

### 2. Create the training data

```bash
python preparedata.py
```

This solves the equations with SciPy's `solve_bvp` and saves:

| File | Contents |
| --- | --- |
| `f_vs_eta.csv` | 1000 points with the parameters, position, temperature and velocity |
| `f0_vs_eta.png` | Plot of the velocity solution |
| `f2_vs_eta.png` | Plot of the temperature solution |

### 3. Train and test the network

```bash
python train.py
```

This trains the network, prints the test error and saves:

| File | Contents |
| --- | --- |
| `your_model_multitarget.h5` | Trained model |
| `test_results_multitarget_updated.csv` | Inputs, true values, predictions and errors for the test points |
| `learning_curve_multitarget.png` | Training and validation loss |

In the results file, output 1 is the temperature and output 2 is the velocity.

## The network

| Setting | Value |
| --- | --- |
| Type | Fully connected |
| Inputs | 16 (parameters and position) |
| Hidden layers | 64 and 32 units, ReLU |
| Outputs | 2 (temperature and velocity), linear |
| Loss and optimizer | Mean squared error, Adam |
| Training | 90 epochs, batch size 32 |
| Data split | 20% for testing, then 20% of the rest for validation |

## Using other parameters

The default data covers **one set of parameters**, so only the position changes between points. The trained network therefore reproduces that one solution and should not be expected to work for other parameter values.

To train a more general model, run the solver for many parameter combinations and combine the results into one `f_vs_eta.csv` before training.

## Citation

If you use this code in your research, please cite this repository:

```bibtex
@software{usmanakbar2024differential,
  title  = {Differential Equations: Approximating the solution of coupled differential equations with a neural network},
  author = {Usman Akbar, Muhammad},
  year   = {2024},
  url    = {https://github.com/muhamadusman/Differential_Equations}
}
```
