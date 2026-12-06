"""Reproduce the planned late-evidence simulation and finite-trial checks."""

import argparse
import csv
import json
import math
import platform
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss


EARLY_STRENGTH = 0.75
CLARITY_NOISE = 0.50
CONFIDENCE_NOISE = 0.75
SCENARIOS = (
    ('primary', 4, 0.90),
    ('two_clarity_levels', 2, 0.90),
    ('weaker_late_sample', 4, 0.45),
)
RULES = ('clarity_rating', 'shared_early', 'early_and_late')
TRIAL_COUNTS = (200, 400, 800, 1600)
SEED = 20261205
ESTIMATION_REPETITIONS = 3000
INFERENCE_REPETITIONS = 1000
RANDOMISATIONS = 399
ALPHA = 0.05
VALIDATION_TOLERANCE = 1e-8
TIE_TOLERANCE = 1e-12

ERFC = np.frompyfunc(math.erfc, 1, 1)


def normal_cdf(value):
    return 0.5 * np.asarray(ERFC(-np.asarray(value) / math.sqrt(2)), dtype=float)


def normal_pdf(value):
    return np.exp(-0.5 * np.square(value)) / math.sqrt(2 * math.pi)


def normal_bins(centres, noise, thresholds):
    cumulatives = np.stack([normal_cdf((threshold - centres) / noise) for threshold in thresholds], axis=-1)
    return np.diff(cumulatives, axis=-1, prepend=0.0, append=1.0)


def mixture_quantiles(centres, weights, noise, bins):
    quantiles = []
    for level in range(1, bins):
        target = level / bins
        low, high = -20.0, 20.0
        for _ in range(46):
            middle = (low + high) / 2
            cdf = np.sum(weights * normal_cdf((middle - centres) / noise))
            if cdf < target:
                low = middle
            else:
                high = middle
        quantiles.append((low + high) / 2)
    return np.array(quantiles)


@lru_cache(maxsize=None)
def quadrature(early_nodes, late_nodes):
    x, weights = leggauss(early_nodes)
    u = 5 * (x + 1)
    # K=0 and K=1 rows of the joint density of absolute evidence and correctness.
    early_weights = 5 * weights * np.stack((normal_pdf(u + EARLY_STRENGTH), normal_pdf(u - EARLY_STRENGTH)))
    assert math.isclose(early_weights.sum(), 1, abs_tol=1e-12)
    early_weights /= early_weights.sum()
    normal_points, normal_weights = hermgauss(late_nodes)
    return u, early_weights, math.sqrt(2) * normal_points, normal_weights / math.sqrt(math.pi)


def late_log_odds(choice_aligned_sample, late_strength):
    log_likelihood_ratio = 2 * late_strength * choice_aligned_sample
    log_three_quarters, log_quarter = math.log(0.75), math.log(0.25)
    return (
        np.logaddexp(log_three_quarters + log_likelihood_ratio, log_quarter)
        - np.logaddexp(log_quarter + log_likelihood_ratio, log_three_quarters)
    )


def observer_population(clarity_levels, late_strength, early_nodes, late_nodes):
    magnitude, early_weights, late_noise, late_weights = quadrature(early_nodes, late_nodes)
    magnitude_weights = early_weights.sum(axis=0)
    clarity_cuts = mixture_quantiles(magnitude, magnitude_weights, CLARITY_NOISE, clarity_levels)
    clarity_bins = normal_bins(magnitude, CLARITY_NOISE, clarity_cuts)
    correct_by_clarity = early_weights @ clarity_bins
    clarity_log_odds = np.log(correct_by_clarity[1] / correct_by_clarity[0])

    readout_cuts = mixture_quantiles(clarity_log_odds, correct_by_clarity.sum(axis=0), CONFIDENCE_NOISE, 4)
    readout_bins = normal_bins(clarity_log_odds, CONFIDENCE_NOISE, readout_cuts)
    clarity_readout = correct_by_clarity[..., None] * readout_bins[None, ...]

    early_log_odds = 2 * EARLY_STRENGTH * magnitude
    shared_cuts = mixture_quantiles(early_log_odds, magnitude_weights, CONFIDENCE_NOISE, 4)
    shared_bins = normal_bins(early_log_odds, CONFIDENCE_NOISE, shared_cuts)
    shared_early = np.einsum('ku,ua,uc->kac', early_weights, clarity_bins, shared_bins)

    late_added_odds = late_log_odds(
        np.concatenate((late_noise - late_strength, late_noise + late_strength)), late_strength
    )
    updated_odds = early_log_odds[:, None] + late_added_odds[None, :]
    control_weights = magnitude_weights[:, None] * np.tile(late_weights / 2, 2)[None, :]
    late_cuts = mixture_quantiles(updated_odds, control_weights, CONFIDENCE_NOISE, 4)
    updated_bins = normal_bins(updated_odds, CONFIDENCE_NOISE, late_cuts)
    incorrect_bins = np.einsum('v,uvc->uc', late_weights, updated_bins[:, :late_nodes])
    correct_bins = np.einsum('v,uvc->uc', late_weights, updated_bins[:, late_nodes:])
    informative = np.einsum(
        'ku,ua,kuc->kac', early_weights, clarity_bins, np.stack((incorrect_bins, correct_bins))
    )
    uninformative = np.einsum(
        'ku,ua,uc->kac', early_weights, clarity_bins, (incorrect_bins + correct_bins) / 2
    )

    pmfs = {
        'clarity_rating': (clarity_readout, clarity_readout),
        'shared_early': (shared_early, shared_early),
        'early_and_late': (uninformative, informative),
    }
    calibration = {
        'clarity_thresholds': clarity_cuts.tolist(),
        'log_odds_given_clarity': clarity_log_odds.tolist(),
        'confidence_thresholds': dict(zip(RULES, (readout_cuts.tolist(), shared_cuts.tolist(), late_cuts.tolist()))),
    }
    for control, valid in pmfs.values():
        for pmf in (control, valid):
            assert pmf.min() >= 0
            assert math.isclose(pmf.sum(), 1, abs_tol=1e-12)
            np.testing.assert_allclose(pmf.sum(axis=-1), correct_by_clarity, rtol=0, atol=1e-12)
        np.testing.assert_allclose(control.sum(axis=(0, 1)), 0.25, rtol=0, atol=1e-12)
    return pmfs, calibration


def entropy(probability):
    p = probability[probability > 0]
    return float(-np.sum(p * np.log2(p)))


def binary_report_information(correctness_and_report):
    return (
        entropy(correctness_and_report.sum(axis=0)) + entropy(correctness_and_report.sum(axis=1))
        - entropy(correctness_and_report)
    )


def auc(correctness_and_report):
    errors, correct = correctness_and_report / correctness_and_report.sum(axis=1, keepdims=True)
    return float(correct @ (np.cumsum(errors) - 0.5 * errors))


def population_conditional_information(pmf):
    ka, ac = pmf.sum(axis=-1), pmf.sum(axis=0)
    a = ka.sum(axis=0)
    conditional = entropy(ka) + entropy(ac) - entropy(a) - entropy(pmf)
    joint_if_independent = ka[..., None] * ac[None, ...]
    occupied = pmf > 0
    independent_given_clarity = joint_if_independent[occupied] / np.broadcast_to(a[None, :, None], pmf.shape)[occupied]
    direct = np.sum(pmf[occupied] * np.log2(pmf[occupied] / independent_given_clarity))
    assert math.isclose(conditional, direct, abs_tol=1e-12)
    return float(conditional if abs(conditional) > 1e-12 else 0)


def measures(pmf):
    ka, kc = pmf.sum(axis=-1), pmf.sum(axis=1)
    conditional = population_conditional_information(pmf)
    confidence_information = binary_report_information(kc)
    return {
        'accuracy': float(ka[1].sum()),
        'clarity_information_bits': binary_report_information(ka),
        'confidence_information_bits': confidence_information,
        'conditional_confidence_information_bits': conditional,
        'co_information_bits': confidence_information - conditional,
        'clarity_type2_auc': auc(ka),
        'confidence_type2_auc': auc(kc),
    }


def count_log_lookup(n):
    counts = np.arange(n + 1)
    return counts * np.log2(np.maximum(counts, 1))


def marginals(counts):
    ka = counts.sum(axis=-1)
    ac = counts.sum(axis=-3)
    a = ka.sum(axis=-2)
    return ka, ac, a


def conditional_plugin(counts, lookup, n):
    ka, ac, a = marginals(counts)
    return (
        lookup[counts].sum(axis=(-3, -2, -1)) + lookup[a].sum(axis=-1)
        - lookup[ka].sum(axis=(-2, -1)) - lookup[ac].sum(axis=(-2, -1))
    ) / n


def conditional_mm(counts, raw, n):
    ka, ac, a = marginals(counts)
    support_difference = (
        np.count_nonzero(ka, axis=(-2, -1)) + np.count_nonzero(ac, axis=(-2, -1))
        - np.count_nonzero(a, axis=-1) - np.count_nonzero(counts, axis=(-3, -2, -1))
    )
    return raw + support_difference / (2 * n * math.log(2))


def sample_counts(rng, pmf, n):
    sampled = rng.multinomial(n, pmf.ravel(), size=ESTIMATION_REPETITIONS)
    return sampled.reshape((ESTIMATION_REPETITIONS, *pmf.shape))


def permutation_rejects(observed, shuffled):
    p_value = (1 + np.count_nonzero(shuffled >= observed - TIE_TOLERANCE)) / (RANDOMISATIONS + 1)
    return p_value <= ALPHA


def reject_assignment_null(rng, control, informative, observed, lookup, n):
    pooled = (control + informative).ravel()
    shuffled_valid = rng.multivariate_hypergeometric(pooled, n, size=RANDOMISATIONS)
    shuffled_control = pooled - shuffled_valid
    difference = (
        conditional_plugin(shuffled_valid.reshape((-1, *control.shape)), lookup, n)
        - conditional_plugin(shuffled_control.reshape((-1, *control.shape)), lookup, n)
    )
    return permutation_rejects(observed, difference)


def reject_control_independence(rng, control, observed, lookup, n):
    shuffled = np.zeros((RANDOMISATIONS, *control.shape), dtype=np.int64)
    for level in range(control.shape[1]):
        colours = control[:, level, :].sum(axis=0)
        correct = control[1, level, :].sum()
        if correct:
            shuffled[:, 1, level, :] = rng.multivariate_hypergeometric(colours, correct, size=RANDOMISATIONS)
        shuffled[:, 0, level, :] = colours - shuffled[:, 1, level, :]
    return permutation_rejects(observed, conditional_plugin(shuffled, lookup, n))


def wilson(successes, n):
    z = 1.959963984540054
    rate = successes / n
    denominator = 1 + z * z / n
    centre = (rate + z * z / (2 * n)) / denominator
    width = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / denominator
    return centre - width, centre + width


def inference(rng, control, informative, cmi_control, differences, lookup, n):
    assignment_rejections = 0
    control_rejections = 0
    for i in range(INFERENCE_REPETITIONS):
        assignment_rejections += reject_assignment_null(rng, control[i], informative[i], differences[i], lookup, n)
        control_rejections += reject_control_independence(rng, control[i], cmi_control[i], lookup, n)
    for label, rejected in [('late_assignment', assignment_rejections), ('control_independence', control_rejections)]:
        low, high = wilson(rejected, INFERENCE_REPETITIONS)
        yield {
            'test': label, 'replications': INFERENCE_REPETITIONS, 'randomisations': RANDOMISATIONS,
            'rejections': rejected, 'reject_rate': rejected / INFERENCE_REPETITIONS,
            'mc_95_low': low, 'mc_95_high': high,
        }


def summaries(values, target):
    low, median, high = np.quantile(values, [0.025, 0.50, 0.975])
    mean = float(values.mean())
    return {
        'population_delta_bits': target,
        'mean_delta_bits': mean,
        'bias_bits': mean - target,
        'median_delta_bits': float(median),
        'sampling_95_low_bits': float(low),
        'sampling_95_high_bits': float(high),
        'positive_rate': float(np.mean(values > TIE_TOLERANCE)),
    }


def run(output):
    rng = np.random.default_rng(SEED)
    inference_rng = np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=(1,)))
    population, cells, finite_trials, tests = [], [], [], []
    parameters = {}
    cmi_field = 'conditional_confidence_information_bits'

    for scenario, clarity_levels, late_strength in SCENARIOS:
        coarse, coarse_calibration = observer_population(clarity_levels, late_strength, 96, 48)
        fine, fine_calibration = observer_population(clarity_levels, late_strength, 192, 96)
        max_pmf_difference = float(max(np.max(np.abs(np.stack(coarse[r]) - np.stack(fine[r]))) for r in RULES))
        cut_difference = float(max(
            np.max(np.abs(np.array(coarse_calibration['confidence_thresholds'][r])
                          - np.array(fine_calibration['confidence_thresholds'][r])))
            for r in RULES
        ))
        clarity_difference = float(np.max(np.abs(
            np.array(coarse_calibration['clarity_thresholds']) - np.array(fine_calibration['clarity_thresholds'])
        )))
        assert max(max_pmf_difference, cut_difference, clarity_difference) < VALIDATION_TOLERANCE, (
            scenario, max_pmf_difference, cut_difference, clarity_difference
        )
        parameters[scenario] = {
            'clarity_levels': clarity_levels, 'late_strength': late_strength,
            'max_absolute_pmf_quadrature_difference': max_pmf_difference,
            'max_absolute_confidence_cut_difference': cut_difference,
            'max_absolute_clarity_cut_difference': clarity_difference, **fine_calibration,
        }
        for rule, (control, valid) in fine.items():
            groups = {'scenario': scenario, 'clarity_levels': clarity_levels, 'late_strength': late_strength, 'rule': rule}
            control_measures, valid_measures = measures(control), measures(valid)
            theoretical_delta = valid_measures[cmi_field] - control_measures[cmi_field]
            if rule == 'clarity_rating':
                assert control_measures[cmi_field] == valid_measures[cmi_field] == 0
            if rule != 'early_and_late':
                assert theoretical_delta == 0
            for condition, pmf, statistics in (
                ('control', control, control_measures), ('informative', valid, valid_measures)
            ):
                group_condition = {**groups, 'condition': condition}
                population.append({**group_condition, **statistics, 'population_delta_bits': theoretical_delta})
                for (correct, clarity, confidence), probability in np.ndenumerate(pmf):
                    cells.append({
                        **group_condition, 'correct': correct, 'clarity': clarity + 1,
                        'confidence': confidence + 1, 'probability': float(probability),
                    })
            for n in TRIAL_COUNTS:
                trials = {**groups, 'trials_per_condition': n}
                sc, si = sample_counts(rng, control, n), sample_counts(rng, valid, n)
                lookup = count_log_lookup(n)
                raw_control, raw_valid = conditional_plugin(sc, lookup, n), conditional_plugin(si, lookup, n)
                mm_control, mm_valid = conditional_mm(sc, raw_control, n), conditional_mm(si, raw_valid, n)
                raw_delta, mm_delta = raw_valid - raw_control, mm_valid - mm_control
                assert math.isclose(population_conditional_information(sc[0] / n), raw_control[0], abs_tol=1e-12)
                for estimator, observed in [('plugin', raw_delta), ('miller_madow', mm_delta)]:
                    finite_trials.append({
                        **trials, 'estimator': estimator, 'replications': ESTIMATION_REPETITIONS,
                        **summaries(observed, theoretical_delta),
                    })
                if scenario == 'primary':
                    for result in inference(inference_rng, sc, si, raw_control, raw_delta, lookup, n):
                        tests.append({**trials, **result})
                    print(f'{rule}: {n} trials per condition checked.', flush=True)
        print(f'{scenario}: quadrature checked (maximum cell difference {max_pmf_difference:.2g}).', flush=True)

    output.mkdir()
    for name, records in (
        ('population_results.csv', population), ('population_probabilities.csv', cells),
        ('finite_trial_contrasts.csv', finite_trials), ('inference_checks.csv', tests),
    ):
        with (output / name).open('x', encoding='utf-8', newline='') as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=records[0].keys(), lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)
    metadata = {
        'python': platform.python_version(), 'numpy': np.__version__, 'seed': SEED,
        'confidence_noise_sd': CONFIDENCE_NOISE, 'clarity_noise_sd': CLARITY_NOISE,
        'initial_strength': EARLY_STRENGTH, 'scenarios': parameters,
    }
    with (output / 'calibration.json').open('x', encoding='utf-8') as file:
        json.dump(metadata, file, indent=2)
        file.write('\n')
    print(f'Wrote five result files to {output}.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('results'), help='New directory for the result files.')
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error('Choose a new output directory.')
    run(args.output_dir)
