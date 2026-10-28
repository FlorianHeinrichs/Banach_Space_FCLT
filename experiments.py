#
# simulate_data.py
#
# Project: Functional Central Limit Theorem in Banach Spaces
# Date: 2026-02-13
# Author: Florian Heinrichs
#
# Main script to conduct experiments.

from datetime import datetime
import json

import numpy as np

from bootstrap import bootstrap_test, l2_norm, projection, sup_norm
from self_normalization import self_normalization_test
from simulate_data import generate_errors, mean_function
from simulate_quantiles import simulate_quantile


def experiment(n_time: int, error_type: str, quantile: float, height: float,
               bs: dict, scenario: str = 'global', alpha: float = 0.05,
               n_space: int = 100, n_samples: int = 1000,
               n_bootstrap: int = 200) -> dict:
    """
    Apply the self-normalized tests (one per functional b) and the bootstrap
    tests (sup-norm, L^2-norm and |b(.)| for each functional b) to the same
    simulated time series.

    :param n_time: Number of time points.
    :param error_type: Error type, either of 'IID_BM', 'IID_BB', 'FAR_BM',
        'FAR_BB', 'Heteroscedastic_Independent', 'Heteroscedastic_Dependent_1',
        'Heteroscedastic_Dependent_2'.
    :param quantile: Quantile used for self-normalized test.
    :param height: Height of the change simulation.
    :param bs: Dictionary of "functionals" for projection of functional data to
        R. Each given as NumPy array with shape (n_space,).
    :param scenario: Scenario of mean function (see mean_function).
    :param alpha: Level of bootstrap tests.
    :param n_space: Number of spatial (grid) points.
    :param n_samples: Number of simulated time series per model.
    :param n_bootstrap: Number of bootstrap replicates.
    :return: Dictionary with test names as keys and test decisions (NumPy
        arrays of length n_samples) as values.
    """
    mu = mean_function(scenario, n_time, n_space)
    errors = generate_errors(error_type, n_time, n_space, n_samples)
    X = height * mu[None, ...] + errors

    test_decisions = {}
    for b_name, b in bs.items():
        test_decisions[f"SN-{b_name}"] = self_normalization_test(X, b, quantile)

    seminorms = {'sup': sup_norm, 'L2': l2_norm}
    seminorms.update({b_name: projection(b) for b_name, b in bs.items()})
    bs_decisions = bootstrap_test(X, alpha, seminorms=seminorms,
                                  n_bootstrap=n_bootstrap)
    for name, decisions in bs_decisions.items():
        test_decisions[f"BS-{name}"] = decisions

    return test_decisions


def get_config(n_samples: int, n_space: int, quantile: float,
               alpha: float = 0.05) -> list:
    """
    Get list of configurations for experiments.

    :param n_samples: Number of generated time series.
    :param n_space: Number of spatial (grid) points.
    :param quantile: Quantile used for self-normalized test.
    :param alpha: Level of bootstrap tests.
    :return: List of configurations, where each entry of the list is a tuple
        of arguments of experiment().
    """
    errors = ['IID_BM', 'IID_BB', 'FAR_BM', 'FAR_BB',
              'Heteroscedastic_Independent', 'Heteroscedastic_Dependent_1',
              'Heteroscedastic_Dependent_2']

    bs = {'b0': np.ones(n_space) / n_space,
          'b1': np.concatenate([np.ones(n_space // 2),
                                -np.ones(n_space - n_space // 2)]) / n_space}
    scenarios = ['global', 'local', 'gradual']
    heights = np.concatenate([np.arange(0, 1, 0.1), np.arange(1, 11)])
    config = [
        ((n, error_type, quantile, height, bs),
         {'scenario': scenario, 'alpha': alpha, 'n_space': n_space,
          'n_samples': n_samples})
        for n in [100, 200, 500]
        for scenario in scenarios
        for error_type in errors
        for height in heights
    ]

    return config


def convert_to_serializable(data):
    if isinstance(data, dict):
        return {key: convert_to_serializable(value) for key, value in data.items()}
    elif isinstance(data, list):
        return np.array(data).tolist()
    elif isinstance(data, tuple):
        return [convert_to_serializable(value) for value in data]
    elif isinstance(data, np.ndarray):
        return data.tolist()
    else:
        return data


if __name__ == '__main__':
    n_samples = 1000
    n_space = 100
    alpha = 0.05
    results = {}

    now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filepath = f"../results/samples{n_samples}_" + now + ".json"

    quantile = simulate_quantile(alpha, n_repetitions=100000, n_grid=100)
    config = get_config(n_samples, n_space, quantile, alpha)

    for args, kwargs in config:
        arg_str = (f"n{args[0]}_{args[1]}_{kwargs['scenario']}_"
                   f"height{args[3]:.1f}")
        print(f"Starting experiment: {arg_str}")
        test_decisions = experiment(*args, **kwargs)
        for test, decisions in test_decisions.items():
            results[f"{arg_str}_{test}"] = decisions

        with open(filepath, 'w') as file:
            result_tmp = convert_to_serializable(results)
            json.dump(result_tmp, file, indent=4)
