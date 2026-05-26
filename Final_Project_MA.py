# -*- coding: utf-8 -*-
"""
Proyecto 2: Procesamiento de imágenes mediante PDEs y diferencias finitas

Versión completa adaptada a la plantilla entregada.
- Fase 1: modelo lineal de calor u_t = alpha * Delta u.
- Fase 2: modelo no lineal de Perona--Malik, usado para comparación.
- Se implementan las dos funciones obligatorias:
    1) impose_neumann_boundary(U)
    2) heat_explicit(U0, alpha, dt, T, dx, dy)

Además:
- verifica estabilidad;
- busca T_opt para calor lineal;
- busca (K_opt, T_opt) para Perona--Malik;
- calcula MSE y PSNR;
- guarda figuras y tablas para el informe.

IMPORTANTE:
No se usan filtros preprogramados de suavizado. El suavizado proviene de la
discretización explícita de las PDEs.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. PARÁMETROS PRINCIPALES
# ============================================================

# Si quiere usar una imagen propia, coloque aquí la ruta.
# Si se deja None, se genera una imagen sintética.
IMAGE_PATH = None
# Ejemplo en Windows:
# IMAGE_PATH = r"C:\Users\Usuario\Pictures\imagen.png"

DX = 1.0
DY = 1.0

NOISE_SIGMA = 0.05
RANDOM_SEED = 1234

HEAT_ALPHA = 1.0
HEAT_DT = 0.002
HEAT_T_VALUES = np.round(np.arange(0.10, 0.80 + 0.005, 0.01), 10)

PM_ALPHA = 1.0
PM_DT = 0.01
PM_K_VALUES = [0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.08]
PM_T_VALUES = np.round(np.arange(0.05, 8.0 + 0.05, 0.10), 10)

# Guardado automático de resultados
OUTPUT_DIR = Path("resultados_proyecto_pde")
SAVE_FIGURES = True
SHOW_FIGURES = True


# ============================================================
# 2. FUNCIONES DADAS: IMAGEN, RUIDO Y VISUALIZACIÓN
# ============================================================

def load_image_as_gray(path):
    """
    Carga una imagen y la convierte a escala de grises normalizada en [0,1].
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No se encontró la imagen: {path}")

    img = plt.imread(path)
    img = np.asarray(img, dtype=np.float64)

    if img.max() > 1.0:
        img = img / 255.0

    # Si tiene canal alfa, se elimina.
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]

    # Conversión RGB a escala de grises.
    if img.ndim == 3:
        gray = (
            0.2989 * img[:, :, 0]
            + 0.5870 * img[:, :, 1]
            + 0.1140 * img[:, :, 2]
        )
    elif img.ndim == 2:
        gray = img
    else:
        raise ValueError("Formato de imagen no reconocido.")

    return np.clip(gray, 0.0, 1.0)


def generate_synthetic_image(M=180, N=240):
    """
    Genera una imagen sintética con regiones suaves y bordes definidos.
    """
    y = np.linspace(0.0, 1.0, M)
    x = np.linspace(0.0, 1.0, N)
    X, Y = np.meshgrid(x, y)

    image = 0.25 + 0.35 * X + 0.15 * Y

    # Rectángulo claro
    image[35:105, 35:115] = 0.85

    # Rectángulo oscuro
    image[115:155, 135:210] = 0.15

    # Círculo
    cx, cy, r = 0.68, 0.36, 0.16
    circle = (X - cx) ** 2 + (Y - cy) ** 2 <= r ** 2
    image[circle] = 0.65

    # Banda diagonal oscura
    band = np.abs(Y - (0.75 - 0.55 * X)) < 0.018
    image[band] = 0.05

    return np.clip(image, 0.0, 1.0)


def add_gaussian_noise(image, sigma=0.05, seed=None):
    """
    Agrega ruido gaussiano a una imagen normalizada en [0,1].

    U_noisy = U_original + eta,
    donde eta sigue una distribución normal con media 0 y desviación sigma.
    """
    rng = np.random.default_rng(seed)
    noisy = image + sigma * rng.standard_normal(size=image.shape)
    return np.clip(noisy, 0.0, 1.0)


def _finish_figure(filename=None):
    """
    Guarda y/o muestra una figura de Matplotlib.
    """
    if SAVE_FIGURES and filename is not None:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        plt.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches="tight")

    if SHOW_FIGURES:
        plt.show()
    else:
        plt.close()


def show_comparison(images, titles, main_title=None, filename=None):
    """
    Muestra varias imágenes en una fila.
    """
    n = len(images)
    plt.figure(figsize=(4 * n, 4))

    for k, (img, title) in enumerate(zip(images, titles), start=1):
        plt.subplot(1, n, k)
        plt.imshow(np.clip(img, 0.0, 1.0), cmap="gray", vmin=0, vmax=1)
        plt.title(title)
        plt.axis("off")

    if main_title is not None:
        plt.suptitle(main_title)

    plt.tight_layout()
    _finish_figure(filename)


def plot_heat_results(results):
    """
    Grafica MSE y PSNR contra T para el modelo lineal.
    """
    T = results[:, 0]
    MSE = results[:, 1]
    PSNR = results[:, 2]

    plt.figure(figsize=(6, 4))
    plt.plot(T, MSE, marker="o")
    plt.xlabel("T")
    plt.ylabel("MSE")
    plt.title("Modelo lineal de calor: MSE vs T")
    plt.grid(True)
    plt.tight_layout()
    _finish_figure("fig_02_heat_mse_vs_T.png")

    plt.figure(figsize=(6, 4))
    plt.plot(T, PSNR, marker="o")
    plt.xlabel("T")
    plt.ylabel("PSNR (dB)")
    plt.title("Modelo lineal de calor: PSNR vs T")
    plt.grid(True)
    plt.tight_layout()
    _finish_figure("fig_03_heat_psnr_vs_T.png")


def plot_pm_results_by_K(results):
    """
    Grafica MSE y PSNR contra T para cada valor de K en Perona--Malik.
    """
    K_unique = np.unique(results[:, 0])

    plt.figure(figsize=(7, 5))
    for K in K_unique:
        subset = results[results[:, 0] == K]
        plt.plot(subset[:, 1], subset[:, 2], marker="o", label=f"K={K:g}")
    plt.xlabel("T")
    plt.ylabel("MSE")
    plt.title("Perona--Malik: MSE vs T para distintos K")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    _finish_figure("fig_04_pm_mse_vs_T_by_K.png")

    plt.figure(figsize=(7, 5))
    for K in K_unique:
        subset = results[results[:, 0] == K]
        plt.plot(subset[:, 1], subset[:, 3], marker="o", label=f"K={K:g}")
    plt.xlabel("T")
    plt.ylabel("PSNR (dB)")
    plt.title("Perona--Malik: PSNR vs T para distintos K")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    _finish_figure("fig_05_pm_psnr_vs_T_by_K.png")


# ============================================================
# 3. FUNCIONES DADAS: MÉTRICAS
# ============================================================

def mse(reference, approximation):
    """
    Error cuadrático medio.

    MSE = promedio de (imagen_original - imagen_procesada)^2.
    Un MSE menor indica que la imagen procesada está más cerca de la original.
    """
    reference = np.asarray(reference, dtype=np.float64)
    approximation = np.asarray(approximation, dtype=np.float64)
    return float(np.mean((reference - approximation) ** 2))


def psnr(reference, approximation, max_value=1.0):
    """
    Peak Signal-to-Noise Ratio en dB.
    Para imágenes normalizadas en [0,1], max_value=1.

    PSNR = 10 log10(max_value^2/MSE).
    Un PSNR mayor indica mejor reconstrucción respecto a la imagen original.
    """
    error = mse(reference, approximation)
    if error == 0:
        return np.inf
    return float(10.0 * np.log10((max_value ** 2) / error))


def metric_table(reference, noisy, heat_img, pm_img):
    """
    Devuelve una tabla con MSE y PSNR respecto a la imagen original.
    """
    rows = [
        ["Imagen con ruido", mse(reference, noisy), psnr(reference, noisy)],
        ["Calor lineal", mse(reference, heat_img), psnr(reference, heat_img)],
        ["Perona--Malik", mse(reference, pm_img), psnr(reference, pm_img)],
    ]
    return rows


def print_metric_table(reference, noisy, heat_img, pm_img):
    """
    Imprime una tabla simple de MSE y PSNR.
    """
    rows = metric_table(reference, noisy, heat_img, pm_img)

    print("\nTabla de métricas respecto a la imagen original")
    print("------------------------------------------------")
    print(f"{'Caso':<20} {'MSE':>14} {'PSNR (dB)':>14}")

    for name, mse_value, psnr_value in rows:
        print(f"{name:<20} {mse_value:>14.8f} {psnr_value:>14.4f}")

    return rows


def save_results_tables(heat_results, pm_results, metrics_rows):
    """
    Guarda resultados numéricos en archivos CSV para usarlos en el informe.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.savetxt(
        OUTPUT_DIR / "heat_results.csv",
        heat_results,
        delimiter=",",
        header="T,MSE,PSNR",
        comments="",
        fmt=["%.10f", "%.12f", "%.8f"]
    )

    np.savetxt(
        OUTPUT_DIR / "pm_results.csv",
        pm_results,
        delimiter=",",
        header="K,T,MSE,PSNR",
        comments="",
        fmt=["%.10f", "%.10f", "%.12f", "%.8f"]
    )

    with open(OUTPUT_DIR / "metrics_table.csv", "w", encoding="utf-8") as f:
        f.write("Caso,MSE,PSNR_dB\n")
        for name, mse_value, psnr_value in metrics_rows:
            f.write(f"{name},{mse_value:.12f},{psnr_value:.8f}\n")


# ============================================================
# 4. FUNCIONES DADAS: ESTABILIDAD Y BÚSQUEDAS
# ============================================================

def check_explicit_stability(alpha, dt, dx=1.0, dy=1.0):
    """
    Condición suficiente de estabilidad para el esquema explícito 2D:

        alpha*dt*(1/dx^2 + 1/dy^2) <= 1/2.
    """
    value = alpha * dt * (1.0 / dx**2 + 1.0 / dy**2)
    limit = 0.5
    return value <= limit, value, limit


def heat_step_explicit(U, alpha=1.0, dt=0.002, dx=1.0, dy=1.0):
    """
    Ejecuta un solo paso temporal del modelo lineal de calor.
    Esta función auxiliar permite hacer búsquedas más rápidas de T_opt.
    """
    rx = alpha * dt / dx**2
    ry = alpha * dt / dy**2

    U = impose_neumann_boundary(U)
    U_new = U.copy()

    U_new[1:-1, 1:-1] = (
        U[1:-1, 1:-1]
        + ry * (U[2:, 1:-1] - 2.0 * U[1:-1, 1:-1] + U[:-2, 1:-1])
        + rx * (U[1:-1, 2:] - 2.0 * U[1:-1, 1:-1] + U[1:-1, :-2])
    )

    U_new = impose_neumann_boundary(U_new)
    return np.clip(U_new, 0.0, 1.0)


def search_optimal_T_heat(reference, noisy, T_values,
                          alpha=1.0, dt=0.002, dx=1.0, dy=1.0):
    """
    Busca T_opt para el modelo lineal minimizando MSE.

    Se evalúan los tiempos de la lista T_values. Para no recalcular desde cero
    en cada T, se avanza la solución de forma acumulativa.
    """
    stable, value, limit = check_explicit_stability(alpha, dt, dx, dy)
    if not stable:
        raise ValueError(
            f"Esquema inestable: alpha*dt*(1/dx^2+1/dy^2) = {value:.6f} > {limit:.6f}"
        )

    T_values = [round(float(T), 10) for T in T_values]
    ordered = sorted(enumerate(T_values), key=lambda item: item[1])

    U = impose_neumann_boundary(noisy)
    current_step = 0

    results_temp = []
    images_by_T = {}
    best_T = None
    best_image = None
    best_mse = np.inf

    for original_index, T_req in ordered:
        target_step = int(round(T_req / dt))

        while current_step < target_step:
            U = heat_step_explicit(U, alpha=alpha, dt=dt, dx=dx, dy=dy)
            current_step += 1

        mse_T = mse(reference, U)
        psnr_T = psnr(reference, U)
        results_temp.append((original_index, [T_req, mse_T, psnr_T]))
        images_by_T[T_req] = U.copy()

        if mse_T < best_mse:
            best_mse = mse_T
            best_T = T_req
            best_image = U.copy()

    # Regresar resultados en el mismo orden de T_values.
    results_temp = sorted(results_temp, key=lambda item: item[0])
    results = np.array([row for _, row in results_temp], dtype=np.float64)

    return best_T, best_image, results


def search_optimal_K_T_pm(reference, noisy, K_values, T_values,
                          alpha=1.0, dt=0.01, dx=1.0, dy=1.0):
    """
    Busca (K_opt, T_opt) para Perona--Malik minimizando MSE.

    Se evalúan los pares (K,T) dados. Para cada K, la evolución se calcula de
    forma acumulativa hasta los tiempos solicitados.
    """
    stable, value, limit = check_explicit_stability(alpha, dt, dx, dy)
    if not stable:
        raise ValueError(
            f"Esquema inestable: alpha*dt*(1/dx^2+1/dy^2) = {value:.6f} > {limit:.6f}"
        )

    T_values = [round(float(T), 10) for T in T_values]
    ordered_T = sorted(T_values)

    results = []
    best_K = None
    best_T = None
    best_image = None
    best_mse = np.inf

    for K in K_values:
        K = float(K)
        U = impose_neumann_boundary(noisy)
        current_step = 0

        for T_req in ordered_T:
            target_step = int(round(T_req / dt))

            while current_step < target_step:
                U = perona_malik_step(
                    U,
                    K=K,
                    alpha=alpha,
                    dt=dt,
                    dx=dx,
                    dy=dy
                )
                current_step += 1

            mse_T = mse(reference, U)
            psnr_T = psnr(reference, U)
            results.append([K, T_req, mse_T, psnr_T])

            if mse_T < best_mse:
                best_mse = mse_T
                best_K = K
                best_T = T_req
                best_image = U.copy()

    return best_K, best_T, best_image, np.array(results, dtype=np.float64)


# ============================================================
# 5. FUNCIONES QUE SÍ DEBE COMPLETAR EL ESTUDIANTE
# ============================================================

def impose_neumann_boundary(U):
    """
    Implementa la condición de frontera de Neumann homogénea reflectante.

    Matemáticamente:
        du/dn = 0 en la frontera.

    En la matriz de la imagen significa copiar los valores interiores
    más cercanos hacia el borde:

        V[0, :]  = V[1, :]
        V[-1, :] = V[-2, :]
        V[:, 0]  = V[:, 1]
        V[:, -1] = V[:, -2]

    Esto representa flujo nulo en el borde: no entra ni sale intensidad
    artificialmente desde fuera de la imagen.
    """
    V = np.asarray(U, dtype=np.float64).copy()

    if V.ndim != 2:
        raise ValueError("La imagen U debe ser una matriz 2D.")

    if V.shape[0] < 2 or V.shape[1] < 2:
        return V

    # Bordes superior e inferior
    V[0, :] = V[1, :]
    V[-1, :] = V[-2, :]

    # Bordes izquierdo y derecho
    V[:, 0] = V[:, 1]
    V[:, -1] = V[:, -2]

    return V


def heat_explicit(U0, alpha=1.0, dt=0.002, T=0.23, dx=1.0, dy=1.0):
    """
    Implementa el esquema explícito para el modelo lineal de calor:

        u_t = alpha * (u_xx + u_yy)

    Discretización:
        U_new[i,j] = U[i,j]
                     + rx*(U[i,j+1] - 2U[i,j] + U[i,j-1])
                     + ry*(U[i+1,j] - 2U[i,j] + U[i-1,j])

    donde:
        rx = alpha*dt/dx^2
        ry = alpha*dt/dy^2

    La actualización se realiza solamente en los puntos interiores.
    Después de cada paso temporal se impone la condición de Neumann.
    """
    stable, value, limit = check_explicit_stability(alpha, dt, dx, dy)
    if not stable:
        raise ValueError(
            "El esquema explícito no cumple la condición de estabilidad: "
            f"{value:.6f} > {limit:.6f}. Reduzca dt."
        )

    U = np.asarray(U0, dtype=np.float64).copy()

    if U.ndim != 2:
        raise ValueError("La imagen U0 debe ser una matriz 2D.")

    if T <= 0:
        return impose_neumann_boundary(U)

    Nt = int(round(T / dt))

    U = impose_neumann_boundary(U)

    for _ in range(Nt):
        U = heat_step_explicit(U, alpha=alpha, dt=dt, dx=dx, dy=dy)

    return np.clip(U, 0.0, 1.0)


# ============================================================
# 6. FUNCIONES DADAS: PERONA--MALIK
# ============================================================

def conductance_function(s, K):
    """
    Función conductora de Perona--Malik:

        g(s) = 1 / (1 + (s/K)^2).

    Si el gradiente es pequeño, g es cercano a 1 y se permite difusión.
    Si el gradiente es grande, g es cercano a 0 y se reduce la difusión
    cerca de bordes.
    """
    K_safe = max(float(K), 1e-14)
    return 1.0 / (1.0 + (s / K_safe) ** 2)


def perona_malik_step(U, K, alpha=1.0, dt=0.01, dx=1.0, dy=1.0):
    """
    Un paso temporal del modelo de Perona--Malik.

    Esta parte se entrega completa en la plantilla original. Se mantiene aquí
    para poder ejecutar todo el proyecto en un solo archivo.
    """
    U = impose_neumann_boundary(U)
    U_new = U.copy()

    dN = U[:-2, 1:-1] - U[1:-1, 1:-1]
    dS = U[2:, 1:-1] - U[1:-1, 1:-1]
    dW = U[1:-1, :-2] - U[1:-1, 1:-1]
    dE = U[1:-1, 2:] - U[1:-1, 1:-1]

    cN = conductance_function(np.abs(dN) / dy, K)
    cS = conductance_function(np.abs(dS) / dy, K)
    cW = conductance_function(np.abs(dW) / dx, K)
    cE = conductance_function(np.abs(dE) / dx, K)

    U_new[1:-1, 1:-1] = (
        U[1:-1, 1:-1]
        + alpha * dt * (
            cN * dN / dy**2
            + cS * dS / dy**2
            + cW * dW / dx**2
            + cE * dE / dx**2
        )
    )

    U_new = impose_neumann_boundary(U_new)
    return np.clip(U_new, 0.0, 1.0)


def perona_malik_explicit(U0, K, alpha=1.0, dt=0.01, T=8.0,
                          dx=1.0, dy=1.0):
    """
    Solver completo de Perona--Malik.
    """
    stable, value, limit = check_explicit_stability(alpha, dt, dx, dy)

    if not stable:
        raise ValueError(
            "El paso temporal dt es demasiado grande para la cota conservadora usada."
        )

    U = np.asarray(U0, dtype=np.float64).copy()

    if T <= 0:
        return impose_neumann_boundary(U)

    Nt = int(round(T / dt))
    U = impose_neumann_boundary(U)

    for _ in range(Nt):
        U = perona_malik_step(
            U,
            K=K,
            alpha=alpha,
            dt=dt,
            dx=dx,
            dy=dy
        )

    return np.clip(U, 0.0, 1.0)


# ============================================================
# 7. PROGRAMA PRINCIPAL
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Carga o generación de imagen
    # --------------------------------------------------------
    if IMAGE_PATH is None:
        original = generate_synthetic_image()
    else:
        original = load_image_as_gray(IMAGE_PATH)

    noisy = add_gaussian_noise(original, sigma=NOISE_SIGMA, seed=RANDOM_SEED)

    print("\n=== PROYECTO 2: PDEs PARA PROCESAMIENTO DE IMÁGENES ===")
    print(f"Tamaño de imagen: {original.shape[0]} x {original.shape[1]}")
    print(f"Ruido gaussiano sigma: {NOISE_SIGMA}")

    show_comparison(
        [original, noisy],
        ["Original", "Con ruido"],
        main_title="Imagen inicial",
        filename="fig_01_original_noisy.png"
    )

    # --------------------------------------------------------
    # Verificación de estabilidad
    # --------------------------------------------------------
    stable_heat, value_heat, limit_heat = check_explicit_stability(
        HEAT_ALPHA, HEAT_DT, DX, DY
    )

    print("\n=== Estabilidad del modelo lineal de calor ===")
    print(
        "Condición: alpha*dt*(1/dx^2 + 1/dy^2) <= 1/2"
    )
    print(f"Valor calculado: {value_heat:.6f}")
    print(f"Límite: {limit_heat:.6f}")
    print(f"¿Es estable?: {'Sí' if stable_heat else 'No'}")

    # --------------------------------------------------------
    # Fase 1: modelo lineal de calor
    # --------------------------------------------------------
    best_T_heat, heat_img, heat_results = search_optimal_T_heat(
        original,
        noisy,
        HEAT_T_VALUES,
        alpha=HEAT_ALPHA,
        dt=HEAT_DT,
        dx=DX,
        dy=DY
    )

    print("\n=== Fase 1: modelo lineal de calor ===")
    print(f"T óptimo para calor lineal: {best_T_heat}")
    print(f"MSE mínimo calor lineal: {mse(original, heat_img):.8f}")
    print(f"PSNR máximo calor lineal: {psnr(original, heat_img):.4f} dB")

    plot_heat_results(heat_results)

    # --------------------------------------------------------
    # Fase 2: modelo de Perona--Malik
    # --------------------------------------------------------
    stable_pm, value_pm, limit_pm = check_explicit_stability(
        PM_ALPHA, PM_DT, DX, DY
    )

    print("\n=== Estabilidad de Perona--Malik con cota conservadora ===")
    print(
        "Condición usada: alpha*dt*(1/dx^2 + 1/dy^2) <= 1/2"
    )
    print(f"Valor calculado: {value_pm:.6f}")
    print(f"Límite: {limit_pm:.6f}")
    print(f"¿Es estable?: {'Sí' if stable_pm else 'No'}")

    best_K_pm, best_T_pm, pm_img, pm_results = search_optimal_K_T_pm(
        original,
        noisy,
        PM_K_VALUES,
        PM_T_VALUES,
        alpha=PM_ALPHA,
        dt=PM_DT,
        dx=DX,
        dy=DY
    )

    print("\n=== Fase 2: modelo de Perona--Malik ===")
    print(f"K óptimo para Perona--Malik: {best_K_pm}")
    print(f"T óptimo para Perona--Malik: {best_T_pm}")
    print(f"MSE mínimo Perona--Malik: {mse(original, pm_img):.8f}")
    print(f"PSNR máximo Perona--Malik: {psnr(original, pm_img):.4f} dB")

    plot_pm_results_by_K(pm_results)

    # --------------------------------------------------------
    # Comparación final
    # --------------------------------------------------------
    show_comparison(
        [original, noisy, heat_img, pm_img],
        [
            "Original",
            "Con ruido",
            f"Calor lineal\nT={best_T_heat:.2f}",
            f"Perona--Malik\nK={best_K_pm:.3g}, T={best_T_pm:.2f}"
        ],
        main_title="Comparación final",
        filename="fig_06_final_comparison.png"
    )

    metrics_rows = print_metric_table(original, noisy, heat_img, pm_img)

    # Guardar resultados numéricos e imágenes procesadas
    save_results_tables(heat_results, pm_results, metrics_rows)

    np.savez(
        OUTPUT_DIR / "imagenes_resultado.npz",
        original=original,
        noisy=noisy,
        heat=heat_img,
        perona_malik=pm_img
    )

    print("\nArchivos guardados en:")
    print(OUTPUT_DIR.resolve())
    print("\nFiguras principales guardadas:")
    print("  fig_01_original_noisy.png")
    print("  fig_02_heat_mse_vs_T.png")
    print("  fig_03_heat_psnr_vs_T.png")
    print("  fig_04_pm_mse_vs_T_by_K.png")
    print("  fig_05_pm_psnr_vs_T_by_K.png")
    print("  fig_06_final_comparison.png")
    print("\nTablas guardadas:")
    print("  metrics_table.csv")
    print("  heat_results.csv")
    print("  pm_results.csv")


if __name__ == "__main__":
    main()
