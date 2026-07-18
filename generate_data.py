"""
Synthetic training data generator for the Sorting Ceremony house classifier.

No real labeled dataset exists for "personality vector -> house", so this
generates one from the archetype weights defined in constants.py. That
keeps the ML model consistent with the same ground truth the frontend's
fallback scorer already uses.
"""

import numpy as np
import pandas as pd
from constants import TRAITS, HOUSES, HOUSE_WEIGHTS, SCALE, BASE_OFFSET, NOISE_STD

RNG_SEED = 42
N_SAMPLES = 6000
PURE_FRACTION = 0.65  # rest are "blended" samples between two houses


def archetype_center(house):
    """Turn a house's trait weights into a point in trait-space."""
    w = HOUSE_WEIGHTS[house]
    return np.array([BASE_OFFSET + w.get(t, 0.0) * SCALE for t in TRAITS])


def generate():
    rng = np.random.default_rng(RNG_SEED)
    n_pure = int(N_SAMPLES * PURE_FRACTION)
    n_blend = N_SAMPLES - n_pure

    rows = []

    # --- Pure samples: noisy draws around one house's center ---
    for _ in range(n_pure):
        house = rng.choice(HOUSES)
        center = archetype_center(house)
        vec = center + rng.normal(0, NOISE_STD, size=len(TRAITS))
        vec = np.clip(vec, 0, 10)
        rows.append((*vec, house))

    # --- Blended samples: interpolate between two different houses ---
    for _ in range(n_blend):
        house_a, house_b = rng.choice(HOUSES, size=2, replace=False)
        mix = rng.uniform(0.15, 0.85)  # avoid near-50/50, which isn't cleanly labelable
        center = mix * archetype_center(house_a) + (1 - mix) * archetype_center(house_b)
        vec = center + rng.normal(0, NOISE_STD * 1.1, size=len(TRAITS))
        vec = np.clip(vec, 0, 10)
        label = house_a if mix >= 0.5 else house_b
        rows.append((*vec, label))

    df = pd.DataFrame(rows, columns=TRAITS + ['house'])
    df = df.sample(frac=1, random_state=RNG_SEED).reset_index(drop=True)  # shuffle
    return df


if __name__ == '__main__':
    df = generate()
    df.to_csv('synthetic_profiles.csv', index=False)
    print(f"Generated {len(df)} samples")
    print(df['house'].value_counts())
    print(df.describe().round(2))

    import matplotlib.pyplot as plt
    import seaborn as sns  # pip install seaborn if you don't have it

# Visual check: do the houses overlap in trait-space, or are they
# suspiciously cleanly separated? Overlap is what you want here —
# it's what makes the model comparison in Phase 6 meaningful.
plt.figure(figsize=(6, 5))
corr = df[TRAITS].corr()
sns.heatmap(corr, annot=True, cmap='RdPu', vmin=-1, vmax=1)
plt.title('Trait correlation')
plt.tight_layout()
plt.savefig('trait_correlation.png', dpi=150)
plt.close()

sns.pairplot(df, vars=TRAITS[:3], hue='house', diag_kind='hist', plot_kws={'alpha': 0.3, 's': 10})
plt.savefig('trait_pairplot.png', dpi=150)
plt.close()

print("\nSaved trait_correlation.png and trait_pairplot.png — check them before moving on.")