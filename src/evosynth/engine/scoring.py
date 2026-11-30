import numpy as np

from evosynth.config import get_settings


class CompositeScoringEngine:
    """
    Computes the 5-metric composite score for each algorithm.
    Metrics: Best Fitness, Population Diversity, Performance Trend, Convergence Speed, Computational Efficiency.
    """

    def __init__(self, weights=None):
        # Weights for the 5 metrics: [composite] in settings/engine.toml
        c = get_settings().composite
        self.weights = dict(weights) if weights is not None else {
            'fitness': c.fitness,
            'speed': c.speed,
            'efficiency': c.efficiency,
            'diversity': c.diversity,
            'trend': c.trend,
        }
        self.tie_value = c.tie_value
        self.normalisation = c.normalisation          # "minmax" (default) or "rank" (to-do N5)

    def calculate_scores(self, algo_stats):
        """
        algo_stats is a dictionary containing the raw metrics for each active algorithm.
        Example: {
            'GA': {'fitness': 85.0, 'speed': +0.5, 'efficiency': 0.9, 'diversity': 0.6, 'trend': 0.4},
            'PSO': ...
        }
        Returns a dictionary of final composite scores between 0 and 1.
        """
        if not algo_stats:
            return {}

        metrics = ['fitness', 'speed', 'efficiency', 'diversity', 'trend']
        if self.normalisation == "rank":
            return self._rank_scores(algo_stats, metrics)
        min_vals = {m: float('inf') for m in metrics}
        max_vals = {m: -float('inf') for m in metrics}

        # Find min and max for normalization
        for stats in algo_stats.values():
            for m in metrics:
                val = stats[m]
                if val < min_vals[m]:
                    min_vals[m] = val
                if val > max_vals[m]:
                    max_vals[m] = val

        # Normalize and compute weighted sum
        final_scores = {}
        for algo_name, stats in algo_stats.items():
            score = 0.0
            for m in metrics:
                # Avoid division by zero if all algorithms perform identically
                denom = max_vals[m] - min_vals[m]
                norm_val = (stats[m] - min_vals[m]) / \
                    denom if denom > 1e-9 else self.tie_value
                score += self.weights[m] * norm_val
            final_scores[algo_name] = score

        return final_scores

    def _rank_scores(self, algo_stats, metrics):
        """
        Rank normalisation (to-do plan N5; the "Ranking Trick", AutoML 2025): each metric becomes
        (rank − 1) / (n − 1) among the n islands scored together (higher value -> higher rank;
        ties share their average rank), then the same weighted sum. Unlike min-max, one island with
        a large lucky jump does not squash the others towards 0. If every island has the same value
        (or there is one island) the metric gets tie_value, as in min-max mode.
        """
        from scipy.stats import rankdata
        names = list(algo_stats)
        n = len(names)
        final_scores = {name: 0.0 for name in names}
        for m in metrics:
            vals = np.array([algo_stats[name][m] for name in names], dtype=float)
            if n < 2 or np.ptp(vals) <= 1e-9:
                norm = np.full(n, self.tie_value)
            else:
                norm = (rankdata(vals) - 1.0) / (n - 1.0)
            for name, v in zip(names, norm):
                final_scores[name] += self.weights[m] * float(v)
        return final_scores
