"""Compare the models on the test set, from the saved predictions.

    python scripts/analyze_results.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "outputs" / "predictions"
THRESHOLDS = (1, 5, 25, 100)

MULTI_HEAD = {
    "Multi-head": "multi_head_osv.csv",
    "Multi-head + MP-16": "multi_head_osv_mp16.csv",
    "Multi-head + MP-16 + CBAM": "multi_head_osv_mp16_cbam.csv",
}


def accuracy_row(name, km):
    row = {"model": name, "images": len(km)}
    row.update({f"acc@{t}km": round(100 * float((km <= t).mean()), 2) for t in THRESHOLDS})
    row["median_km"] = round(float(np.median(km)), 1)
    return row


def paired_gain(better, worse, threshold=100, samples=2000):
    """Accuracy difference in points, with a 95% bootstrap interval over images."""
    gain = 100 * ((better <= threshold).astype(float) - (worse <= threshold))
    rng = np.random.default_rng(0)
    means = [gain[rng.integers(0, len(gain), len(gain))].mean() for _ in range(samples)]
    return gain.mean(), np.percentile(means, [2.5, 97.5])


def main():
    single_head = pd.read_csv(PREDICTIONS / "single_head.csv").set_index("image_name")["distance_km"]
    multi_head = {name: pd.read_csv(PREDICTIONS / file).set_index("image_name")["distance_km"]
                  for name, file in MULTI_HEAD.items()}

    common = pd.DataFrame(
        [accuracy_row("Single head", single_head.to_numpy())]
        + [accuracy_row(name, km.loc[single_head.index].to_numpy()) for name, km in multi_head.items()])
    full = pd.DataFrame([accuracy_row(name, km.to_numpy()) for name, km in multi_head.items()])
    print("Test images shared by all models")
    print(common.to_string(index=False))
    print("\nFull test set")
    print(full.to_string(index=False))

    reference = single_head.to_numpy()
    print("\nGain over the single head within 100 km (points, 95% interval)")
    for name, km in multi_head.items():
        gain, (low, high) = paired_gain(km.loc[single_head.index].to_numpy(), reference)
        print(f"  {name}: {gain:+.1f} [{low:+.1f}, {high:+.1f}]")

    common.to_csv(ROOT / "outputs" / "test_results_common_images.csv", index=False)
    full.to_csv(ROOT / "outputs" / "test_results_full.csv", index=False)


if __name__ == "__main__":
    main()
