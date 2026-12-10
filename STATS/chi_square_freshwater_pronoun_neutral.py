import csv
import math
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency


PATH = (
    Path(__file__).resolve().parent.parent
    / "VISUAL"
    / "table_pronoun_neutral_heatmap_Freshwater.csv"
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
    [(human_count, ai_count) for _, human_count, ai_count in rows],
    dtype=float,
)

chi2, p_asymptotic, dof, expected = chi2_contingency(obs, correction=False)
n = obs.sum()
cramers_v = math.sqrt(chi2 / (n * min(obs.shape[0] - 1, obs.shape[1] - 1)))

# The observed table has one row per category and one column per modality.
# Draw the TH counts with fixed category totals and obtain IA by subtraction.
rng = np.random.default_rng(SEED)
category_totals = obs.sum(axis=1).astype(int)
human_total, ai_total = (int(total) for total in obs.sum(axis=0))
greater_or_equal = 0

for _ in range(B):
    simulated_human = rng.multivariate_hypergeometric(category_totals, human_total)
    simulated = np.column_stack((simulated_human, category_totals - simulated_human))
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
print(f"Totales: TH={human_total}, IA={ai_total}, N={int(n)}")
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
        f"{residuals[i, 0]:.3f}\t"
        f"{residuals[i, 1]:.3f}\t"
        f"{expected[i, 0]:.3f}\t"
        f"{expected[i, 1]:.3f}"
    )
