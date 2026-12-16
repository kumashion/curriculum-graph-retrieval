from learner.profiles_v3 import (
    V3_BASE_BELIEFS,
    V3_PROFILE_PAIRS,
    V3_PROFILES,
    V3_SCENARIOS,
    paired_v3_profile,
)


def test_v3_has_four_matched_pairs_and_ten_scenarios():
    assert len(V3_PROFILES) == 8
    assert len(V3_PROFILE_PAIRS) == 4
    assert len(V3_SCENARIOS) == 10
    assert len(set(V3_SCENARIOS)) == 10


def test_v3_pairs_share_base_surface_but_have_disjoint_weaknesses():
    for left, right in V3_PROFILE_PAIRS:
        left_profile = V3_PROFILES[left]
        right_profile = V3_PROFILES[right]

        assert paired_v3_profile(left) == right
        assert paired_v3_profile(right) == left
        assert left_profile["target_cefr"] == right_profile["target_cefr"]
        assert left_profile["stratum"] == right_profile["stratum"]
        assert left_profile["base_surface_id"] == right_profile["base_surface_id"]
        assert left_profile["weak_nodes"].isdisjoint(right_profile["weak_nodes"])


def test_v3_overlays_change_only_declared_weaknesses_and_stress_gap():
    for profile in V3_PROFILES.values():
        base = V3_BASE_BELIEFS[profile["target_cefr"]]
        changed = {
            node_id
            for node_id, belief in profile["beliefs"].items()
            if belief != base[node_id]
        }
        assert changed == (
            profile["weak_nodes"] | profile["unmastered_prerequisites"]
        )
        ordinary_weaknesses = profile["weak_nodes"] - {
            profile["stress_blocked_target"],
            profile["stress_safe_alternative"],
        }
        assert all(
            profile["beliefs"][node_id] == 0.25
            for node_id in ordinary_weaknesses
        )
        assert all(
            profile["beliefs"][node_id] == 0.05
            for node_id in profile["unmastered_prerequisites"]
        )
        if profile["stratum"] == "ordinary":
            assert not profile["unmastered_prerequisites"]
        else:
            assert len(profile["unmastered_prerequisites"]) == 1
            assert profile["beliefs"][profile["stress_blocked_target"]] == 0.20
            assert profile["beliefs"][profile["stress_safe_alternative"]] == 0.30
