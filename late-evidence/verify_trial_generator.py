"""Check integrated cell probabilities with an independent trial generator."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


def verify(results):
    settings = json.loads((results / 'calibration.json').read_text(encoding='utf-8'))
    with (results / 'population_probabilities.csv').open(encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    populations = {}
    for row in rows:
        key = row['scenario'], row['rule'], row['condition']
        populations.setdefault(key, []).append(row)

    n = 1_000_000
    random = np.random.default_rng(20261206)
    maximum_deviation = 0.0
    cells_checked = 0
    for scenario, setting in settings['scenarios'].items():
        clarity_levels = setting['clarity_levels']
        late_strength = setting['late_strength']
        for condition in ['control', 'informative']:
            stimulus = random.choice([-1, 1], size=n)
            early = 0.75 * stimulus + random.normal(size=n)
            decision = np.where(early >= 0, 1, -1)
            correct = (decision == stimulus).astype(int)
            clarity = np.searchsorted(setting['clarity_thresholds'], abs(early) + random.normal(0, 0.5, n))
            second_direction = stimulus if condition == 'informative' else random.choice([-1, 1], size=n)
            aligned_late = decision * (late_strength * second_direction + random.normal(size=n))
            # Use Gaussian likelihoods directly rather than the integration script's logaddexp formula.
            correct_likelihood = np.exp(-0.5 * (aligned_late - late_strength) ** 2)
            error_likelihood = np.exp(-0.5 * (aligned_late + late_strength) ** 2)
            update = np.log((3 * correct_likelihood + error_likelihood) / (correct_likelihood + 3 * error_likelihood))
            scores = {
                'clarity_rating': np.array(setting['log_odds_given_clarity'])[clarity],
                'shared_early': 1.5 * abs(early),
                'early_and_late': 1.5 * abs(early) + update,
            }
            for rule, score in scores.items():
                confidence = np.searchsorted(setting['confidence_thresholds'][rule], score + random.normal(0, 0.75, n))
                counts = np.bincount((correct * clarity_levels + clarity) * 4 + confidence, minlength=2 * clarity_levels * 4)
                expected = np.zeros_like(counts, dtype=float)
                for row in populations[scenario, rule, condition]:
                    cell = (int(row['correct']) * clarity_levels + int(row['clarity']) - 1) * 4 + int(row['confidence']) - 1
                    expected[cell] = float(row['probability'])
                deviation = float(max(abs(counts / n - expected) / np.sqrt(expected * (1 - expected) / n)))
                maximum_deviation = max(maximum_deviation, deviation)
                cells_checked += len(counts)
                assert deviation < 5

    expected_accuracy = (1 + math.erf(0.75 / math.sqrt(2))) / 2
    integrated_accuracy = sum(float(row['probability'])
                              for row in populations['primary', 'early_and_late', 'informative']
                              if row['correct'] == '1')
    assert abs(integrated_accuracy - expected_accuracy) < 1e-12
    print(f'Independent trial-generator check: {cells_checked} cells; largest deviation '
          f'{maximum_deviation:.3f} binomial standard errors.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    verify(args.results)
