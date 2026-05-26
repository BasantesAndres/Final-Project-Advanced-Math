# Image Processing Using PDEs and Finite Differences

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-orange)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-green)
![Status](https://img.shields.io/badge/Status-Completed-success)

## Overview

This repository contains the implementation of an academic project for **image processing using Partial Differential Equations (PDEs) and finite-difference methods**.

The project studies how diffusion-based mathematical models can reduce Gaussian noise in grayscale images. A grayscale image is interpreted as a discrete matrix of normalized pixel intensities, where each value belongs to the interval `[0, 1]`.

Two denoising models are implemented and compared:

1. **Linear Heat Equation Model**  
   Uses an explicit finite-difference scheme to simulate isotropic diffusion.

2. **Perona--Malik Anisotropic Diffusion Model**  
   Uses nonlinear diffusion controlled by the image gradient to reduce noise while preserving edges.

The final comparison is performed using visual results and two quantitative image-quality metrics:

- **MSE**: Mean Squared Error
- **PSNR**: Peak Signal-to-Noise Ratio

---

## Project Objective

The main goal is to implement and analyze a finite-difference method for solving the linear heat equation applied to image denoising, and then compare it with the nonlinear Perona--Malik model.

The project includes:

- Generation of a clean synthetic image.
- Addition of Gaussian noise.
- Implementation of homogeneous Neumann boundary conditions.
- Implementation of the explicit scheme for the 2D heat equation.
- Stability verification of the numerical method.
- Automatic search of the optimal diffusion time for the heat model.
- Automatic search of the optimal parameters for Perona--Malik.
- Visual and numerical comparison of both methods.
- Export of figures, CSV tables, and final results for the technical report.

---

## Mathematical Models

### 1. Linear Heat Equation

The first model is the two-dimensional linear heat equation:

```math
u_t = \alpha \Delta u
```

where:

```math
\Delta u = u_{xx} + u_{yy}
```

The initial condition is the noisy image:

```math
u(x,y,0) = u_0(x,y)
```

The diffusion coefficient used in this project is:

```math
\alpha = 1
```

This model reduces noise by applying uniform smoothing over the entire image. However, because the diffusion is isotropic, it also tends to blur edges.

---

### 2. Perona--Malik Model

The nonlinear Perona--Malik model is given by:

```math
u_t = \nabla \cdot \left(g(|\nabla u|)\nabla u\right)
```

with conductance function:

```math
g(s) = \frac{1}{1 + \left(\frac{s}{K}\right)^2}
```

The parameter `K` controls the sensitivity to edges.

This model allows strong diffusion in smooth regions and reduces diffusion near edges, which helps preserve important structures in the image.

---

## Numerical Method

### Homogeneous Neumann Boundary Condition

The project uses a zero-flux boundary condition:

```math
\frac{\partial u}{\partial n} = 0
```

This means that no artificial intensity enters or leaves the image through its boundary.

In matrix form, the boundary is implemented by copying the closest interior values:

```python
V[0, :]  = V[1, :]
V[-1, :] = V[-2, :]
V[:, 0]  = V[:, 1]
V[:, -1] = V[:, -2]
```

---

### Explicit Finite-Difference Scheme

For the linear heat equation, the explicit scheme is:

```math
u^{n+1}_{i,j}
=
u^n_{i,j}
+
r_y
\left(
u^n_{i+1,j} - 2\nu^n_{i,j} + \nu^n_{i-1,j}\right)
+
r_x
\left(
u^n_{i,j+1} - 2\nu^n_{i,j} + \nu^n_{i,j-1}\right)
```

where:

```math
r_x = \frac{\alpha \Delta t}{\Delta x^2},
\qquad
r_y = \frac{\alpha \Delta t}{\Delta y^2}
```

The stability condition verified in the project is:

```math
\alpha \Delta t
\left(
\frac{1}{\Delta x^2}
+
\frac{1}{\Delta y^2}
\right)
\leq
\frac{1}{2}
```

Using:

```text
alpha = 1
dt    = 0.002
dx    = 1
dy    = 1
```

the value is:

```text
0.004 <= 0.5
```

Therefore, the explicit scheme is stable.

---

## Repository Architecture

```text
.
├── Final_Project_MA.py
│   └── Main Python script. It contains the complete implementation of the project:
│       image generation/loading, noise addition, Neumann boundary condition,
│       heat equation solver, Perona--Malik solver, parameter search,
│       metric computation, plotting, and result export.
│
├── Proyecto_2.pdf
│   └── Original project instructions and evaluation rubric.
│
├── Final Project Matemáticas Avanzadas.pdf
│   └── Final PDF report written in English.
│
└── resultados_proyecto_pde/
    ├── fig_01_original_noisy.png
    │   └── Original synthetic image and noisy image.
    │
    ├── fig_02_heat_mse_vs_T.png
    │   └── MSE versus diffusion time T for the linear heat model.
    │
    ├── fig_03_heat_psnr_vs_T.png
    │   └── PSNR versus diffusion time T for the linear heat model.
    │
    ├── fig_04_pm_mse_vs_T_by_K.png
    │   └── MSE versus T for the Perona--Malik model using different K values.
    │
    ├── fig_05_pm_psnr_vs_T_by_K.png
    │   └── PSNR versus T for the Perona--Malik model using different K values.
    │
    ├── fig_06_final_comparison.png
    │   └── Final visual comparison:
    │       original image, noisy image, linear heat result, and Perona--Malik result.
    │
    ├── metrics_table.csv
    │   └── Summary table with MSE and PSNR for:
    │       noisy image, linear heat model, and Perona--Malik model.
    │
    ├── heat_results.csv
    │   └── Complete calibration results for the linear heat model.
    │       Includes T, MSE, and PSNR.
    │
    ├── pm_results.csv
    │   └── Complete calibration results for the Perona--Malik model.
    │       Includes K, T, MSE, and PSNR.
    │
    └── imagenes_resultado.npz
        └── NumPy archive containing the processed image arrays.
```

---

## Code Summary

The Python script is organized into the following main sections.

### 1. Parameters

Defines the numerical and experimental parameters:

```python
DX = 1.0
DY = 1.0
NOISE_SIGMA = 0.05
HEAT_ALPHA = 1.0
HEAT_DT = 0.002
PM_ALPHA = 1.0
PM_DT = 0.01
```

It also defines the search ranges for:

- Heat model diffusion time `T`
- Perona--Malik parameter `K`
- Perona--Malik diffusion time `T`

---

### 2. Image Generation and Noise

The project can either:

- Generate a synthetic grayscale image, or
- Load an external image in grayscale.

Gaussian noise is added using:

```python
add_gaussian_noise(image, sigma=0.05, seed=1234)
```

The noisy image is clipped to remain inside `[0, 1]`.

---

### 3. Metrics

The code computes:

```python
mse(reference, approximation)
psnr(reference, approximation)
```

These metrics are used to compare each processed image with the original clean image.

---

### 4. Linear Heat Model

The linear heat model is implemented through:

```python
impose_neumann_boundary(U)
heat_explicit(U0, alpha, dt, T, dx, dy)
```

The function `heat_explicit` performs:

1. Stability verification.
2. Time-step computation.
3. Application of Neumann boundary conditions.
4. Explicit finite-difference updates.
5. Final clipping to `[0, 1]`.

---

### 5. Perona--Malik Model

The Perona--Malik model is included as a complete comparison method. It uses:

```python
conductance_function(s, K)
perona_malik_step(U, K, alpha, dt, dx, dy)
perona_malik_explicit(U0, K, alpha, dt, T, dx, dy)
```

Its purpose is to compare nonlinear anisotropic diffusion against the linear heat equation.

---

### 6. Parameter Search

The code automatically searches for optimal parameters.

For the linear heat model:

```python
search_optimal_T_heat(...)
```

For Perona--Malik:

```python
search_optimal_K_T_pm(...)
```

The optimal parameters are selected by minimizing MSE and, equivalently, maximizing PSNR.

---

### 7. Result Export

The script automatically saves:

- Figures in `.png`
- Tables in `.csv`
- Image arrays in `.npz`

All outputs are stored in:

```text
resultados_proyecto_pde/
```

---

## Results

The final metrics obtained in this execution were:

| Case | MSE | PSNR (dB) |
|---|---:|---:|
| Noisy image | 0.00247284 | 26.0680 |
| Linear heat model | 0.00109495 | 29.6061 |
| Perona--Malik model | 0.00004236 | 43.7301 |

The optimal parameters found were:

| Model | Optimal Parameters |
|---|---|
| Linear heat model | `T_opt = 0.23` |
| Perona--Malik model | `K_opt = 0.025`, `T_opt = 7.95` |

---

## Visual Results

### Original and Noisy Image

![Original and noisy image](resultados_proyecto_pde/fig_01_original_noisy.png)

---

### Linear Heat Model Calibration

![Heat MSE vs T](resultados_proyecto_pde/fig_02_heat_mse_vs_T.png)

![Heat PSNR vs T](resultados_proyecto_pde/fig_03_heat_psnr_vs_T.png)

---

### Perona--Malik Calibration

![Perona--Malik MSE vs T by K](resultados_proyecto_pde/fig_04_pm_mse_vs_T_by_K.png)

![Perona--Malik PSNR vs T by K](resultados_proyecto_pde/fig_05_pm_psnr_vs_T_by_K.png)

---

### Final Comparison

![Final comparison](resultados_proyecto_pde/fig_06_final_comparison.png)

---

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git
cd YOUR_REPOSITORY_NAME
```

### 2. Install dependencies

```bash
pip install numpy matplotlib
```

### 3. Run the main script

```bash
python Final_Project_MA.py
```

If your file has a different name, replace `Final_Project_MA.py` with the corresponding script name.

---

## Expected Output

After running the script, a folder called `resultados_proyecto_pde` will be created or updated.

It should contain:

```text
fig_01_original_noisy.png
fig_02_heat_mse_vs_T.png
fig_03_heat_psnr_vs_T.png
fig_04_pm_mse_vs_T_by_K.png
fig_05_pm_psnr_vs_T_by_K.png
fig_06_final_comparison.png
metrics_table.csv
heat_results.csv
pm_results.csv
imagenes_resultado.npz
```

---

## Interpretation of Results

The linear heat equation successfully reduces Gaussian noise, as shown by the improvement in MSE and PSNR compared with the noisy image. However, because diffusion is applied uniformly across the entire image, edges and sharp transitions are also smoothed.

The Perona--Malik model achieves better performance because it adapts the diffusion process according to the local image gradient. Smooth regions are strongly diffused, while diffusion is reduced near edges. This explains why Perona--Malik obtained the lowest MSE and the highest PSNR in the experiment.

The main conclusion is that the mathematical model strongly influences the quality of image processing. Linear diffusion is simple and useful, but nonlinear anisotropic diffusion is more appropriate when the objective is to denoise an image while preserving its structures.

---

## Deliverables Covered

This repository includes the required project deliverables:

- Complete Python code.
- PDF report.
- Comparative image figures.
- MSE and PSNR graphs.
- Summary metrics table.
- Critical discussion of results.
- Conclusions.

---

## Author

**Andres Basantes**  
School of Mathematical and Computational Sciences  
Yachay Tech University  
San Miguel de Urcuquí, Imbabura, Ecuador

---

## Academic Context

Course: **Advanced Mathematics for Science and Engineering**  
Project: **Image Processing Using Partial Differential Equations and Finite Differences**

---

## Reference

Perona, P., & Malik, J. (1990). *Scale-space and edge detection using anisotropic diffusion*. IEEE Transactions on Pattern Analysis and Machine Intelligence, 12(7), 629–639.
