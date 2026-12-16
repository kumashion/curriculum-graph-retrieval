from learner.profiles import (
    COUNTERFACTUAL_PAIR,
    PROFILES,
    TARGET,
    WEAK,
    paired_profile,
)


def test_counterfactual_pairs_share_cefr_and_have_distinct_weaknesses():
    for profile, other in COUNTERFACTUAL_PAIR.items():
        assert paired_profile(profile) == other
        assert TARGET[profile] == TARGET[other]
        assert WEAK[profile].isdisjoint(WEAK[other])


def test_declared_weaknesses_are_in_the_learnable_band():
    for profile, weaknesses in WEAK.items():
        for node_id in weaknesses:
            assert PROFILES[profile][node_id] == 0.25

