"""Factories for HERC portfolios and their building blocks, addressed by readable names."""

from skfolio import RiskMeasure
from skfolio.cluster import HierarchicalClustering, LinkageMethod
from skfolio.distance import KendallDistance, PearsonDistance, SpearmanDistance
from skfolio.optimization import EqualWeighted, HierarchicalEqualRiskContribution

DISTANCES = {"Pearson": PearsonDistance, "Spearman": SpearmanDistance, "Kendall": KendallDistance}
RISK_MEASURES = {
    "CVaR": RiskMeasure.CVAR,
    "CDaR": RiskMeasure.CDAR,
    "Std Dev": RiskMeasure.STANDARD_DEVIATION,
    "Variance": RiskMeasure.VARIANCE,
    "MAD": RiskMeasure.MEAN_ABSOLUTE_DEVIATION,
    "Max Drawdown": RiskMeasure.MAX_DRAWDOWN,
}
LINKAGES = {
    "Single": LinkageMethod.SINGLE,
    "Complete": LinkageMethod.COMPLETE,
    "Average": LinkageMethod.AVERAGE,
    "Ward": LinkageMethod.WARD,
}
EQUAL_WEIGHTED = "Equal Weighted"


def _lookup(table, name, kind):
    try:
        return table[name]
    except KeyError:
        raise ValueError(f"Unknown {kind} {name!r}; choose from {sorted(table)}") from None


def make_distance(name):
    return _lookup(DISTANCES, name, "distance")()


def make_clustering(linkage):
    return HierarchicalClustering(linkage_method=_lookup(LINKAGES, linkage, "linkage"))


def make_herc(distance="Pearson", risk="CVaR", linkage="Ward"):
    return HierarchicalEqualRiskContribution(
        risk_measure=_lookup(RISK_MEASURES, risk, "risk measure"),
        distance_estimator=make_distance(distance),
        hierarchical_clustering_estimator=make_clustering(linkage),
        min_weights=0.0,
        max_weights=1.0,
    )


def make_model(combination):
    """Model for a combination name: ``"Distance+Risk+Linkage"`` or ``"Equal Weighted"``."""
    if combination == EQUAL_WEIGHTED:
        return EqualWeighted()
    distance, risk, linkage = combination.split("+")
    return make_herc(distance, risk, linkage)


def combination_name(distance, risk, linkage):
    return f"{distance}+{risk}+{linkage}"
