
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# 1. Chargement des données
# ============================================================

csv_path = Path("results/question2_theta.csv")

if not csv_path.exists():
    raise FileNotFoundError(f"Fichier introuvable : {csv_path}")

data = pd.read_csv(csv_path)

if not {"T", "theta"}.issubset(data.columns):
    raise ValueError("Le CSV doit contenir les colonnes T et theta.")

t = data["T"].to_numpy(dtype=float)
theta_mc = data["theta"].to_numpy(dtype=float)

if len(t) == 0 or len(t) != len(theta_mc):
    raise ValueError("Les données du CSV sont vides ou incohérentes.")

if not np.all(np.isfinite(t)) or not np.all(np.isfinite(theta_mc)):
    raise ValueError("Le CSV contient des valeurs non finies.")

# ============================================================
# 2. Fonction theta exacte (équation 7 du sujet)
# ============================================================

theta_exact = np.where(
    t < 5.0,
    0.012 + 0.0014 * t,
    0.019 + 0.001 * (t - 5.0)
)

# ============================================================
# 3. Calcul des erreurs
# ============================================================

errors = theta_mc - theta_exact

rmse = np.sqrt(np.mean(errors**2))
max_error = np.max(np.abs(errors))
mean_error = np.mean(np.abs(errors))

print("\n======================================")
print(" QUESTION 2.a : ANALYSE DE THETA")
print("======================================")

print(f"Nombre de points : {len(t)}")
print(f"RMSE             : {rmse:.10e}")
print(f"Erreur maximale  : {max_error:.10e}")
print(f"Erreur moyenne   : {mean_error:.10e}")

# ============================================================
# 4. Création des deux graphiques côte à côte
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# ------------------------------------------------------------
# Graphique 1 : theta exacte vs theta reconstruite
# ------------------------------------------------------------

axes[0].plot(
    t,
    theta_exact,
    label="Theta exacte",
    linewidth=2
)

axes[0].plot(
    t,
    theta_mc,
    label="Theta reconstruite (CUDA)",
    alpha=0.7,
    linewidth=1
)

axes[0].axvline(
    x=5.0,
    linestyle="--",
    label="Changement de pente (T=5)"
)

axes[0].set_xlabel("Temps T (années)")
axes[0].set_ylabel("Theta(T)")
axes[0].set_title("Reconstruction de theta")
axes[0].legend()
axes[0].grid(True)

# ------------------------------------------------------------
# Graphique 2 : erreur de reconstruction
# ------------------------------------------------------------

axes[1].plot(
    t,
    errors,
    label="Erreur : theta CUDA - theta exacte",
    linewidth=1
)

axes[1].axhline(
    y=0,
    linestyle="--",
    label="Erreur nulle"
)

axes[1].axvline(
    x=5.0,
    linestyle="--",
    label="T=5"
)

axes[1].set_xlabel("Temps T (années)")
axes[1].set_ylabel("Erreur")
axes[1].set_title("Erreur de reconstruction")
axes[1].legend()
axes[1].grid(True)

# ------------------------------------------------------------
# Sauvegarde de l'image
# ------------------------------------------------------------

fig.suptitle(
    f"Question 2.a - Reconstruction de theta (RMSE = {rmse:.3e})",
    fontsize=13
)

plt.tight_layout()

output_path = Path("results/question2_analysis.png")
plt.savefig(output_path, dpi=150, bbox_inches="tight")

print(f"\nGraphique sauvegardé : {output_path}")

plt.show()
