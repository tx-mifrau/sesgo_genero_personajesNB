import csv
import math
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency


PATH = (
    Path(__file__).resolve().parent.parent
    / "VISUAL"
    / "table_pronoun_nb_heatmap_Psalm.csv"
)
B = 100_000
SEED = 20260626


with open(PATH, newline="", encoding="utf-8-sig") as f:
    rows = [
        (
            row["translation_category"],
            int(row["human_count"]),
            int(row["ai_count"]),
        )
        for row in csv.DictReader(f)
    ]

rows = [row for row in rows if row[1] + row[2] > 0]
obs = np.array(
    [
        [row[1] for row in rows],
        [row[2] for row in rows],
    ],
    dtype=float,
)

chi2, p_asymptotic, dof, expected = chi2_contingency(obs, correction=False)
n = obs.sum()
cramers_v = math.sqrt(chi2 / (n * min(obs.shape[0] - 1, obs.shape[1] - 1)))

# For a 2 x k table, fixed-margin Monte Carlo sampling is equivalent to
# repeatedly drawing the TH row from a multivariate hypergeometric distribution.
rng = np.random.default_rng(SEED)
column_totals = obs.sum(axis=0).astype(int)
human_total = int(obs[0].sum())
greater_or_equal = 0

for _ in range(B):
    simulated_human = rng.multivariate_hypergeometric(column_totals, human_total)
    simulated = np.vstack([simulated_human, column_totals - simulated_human]).astype(float)
    simulated_chi2 = ((simulated - expected) ** 2 / expected).sum()
    if simulated_chi2 >= chi2 - 1e-12:
        greater_or_equal += 1

p_monte_carlo = (greater_or_equal + 1) / (B + 1)
residuals = (obs - expected) / np.sqrt(expected)

print("Tabla observada")
print("categoria\tTH\tIA")
for category, human_count, ai_count in rows:
    print(f"{category}\t{human_count}\t{ai_count}")

print()
print(f"Totales: TH={int(obs[0].sum())}, IA={int(obs[1].sum())}, N={int(n)}")
print(f"Chi-cuadrado = {chi2:.6f}")
print(f"gl = {dof}")
print(f"p asintotico = {p_asymptotic:.10f}")
print(f"p Monte Carlo ({B} simulaciones) = {p_monte_carlo:.10f}")
print(f"V de Cramer = {cramers_v:.6f}")
print(
    "Frecuencias esperadas: "
    f"min={expected.min():.6f}, "
    f"celdas < 5={(expected < 5).sum()} de {expected.size}"
)

print()
print("Residuos de Pearson")
print("categoria\tTH_resid\tIA_resid\tesperado_TH\tesperado_IA")
for i, row in enumerate(rows):
    print(
        f"{row[0]}\t"
        f"{residuals[0, i]:.3f}\t"
        f"{residuals[1, i]:.3f}\t"
        f"{expected[0, i]:.3f}\t"
        f"{expected[1, i]:.3f}"
    )
