import itertools

import numpy as np

from worker.counterfactual_analysis import analyze_counterfactual_activations


def _factorial_fixture(group_count=8, layer_count=3, hidden_size=12):
    rows = []
    vectors = []
    for group_index in range(group_count):
        group_id = f"G{group_index + 1:02d}"
        domain = f"domain_{group_index + 1:02d}"
        for valence, uncertainty, agency, competence in itertools.product(
            (-1, 0, 1), (0, 1), (0, 1), (0, 1)
        ):
            rows.append(
                {
                    "scenario_id": f"{group_id}-{valence}-{uncertainty}-{agency}-{competence}",
                    "group_id": group_id,
                    "domain": domain,
                    "valence": valence,
                    "uncertainty": uncertainty,
                    "agency": agency,
                    "competence": competence,
                }
            )
            activation = np.zeros((layer_count, hidden_size), dtype=np.float32)
            activation[:, 0] = valence
            activation[:, 1] = uncertainty
            activation[:, 2] = agency
            activation[:, 3] = competence
            activation[:, 4] = group_index * 0.25
            vectors.append(activation)
    return np.stack(vectors, axis=0), rows


def test_counterfactual_analysis_finds_expected_matched_pairs_and_directions():
    activations, manifest = _factorial_fixture()
    metrics, summary = analyze_counterfactual_activations(activations, manifest)

    assert len(metrics) == 3 * 5
    assert summary["status"] == "available"
    assert summary["contrast_count"] == 5
    assert summary["pair_count"] == 416
    expected = {
        ("valence", "-1_to_0"): 64,
        ("valence", "0_to_1"): 64,
        ("uncertainty", "0_to_1"): 96,
        ("agency", "0_to_1"): 96,
        ("competence", "0_to_1"): 96,
    }
    for row in metrics:
        assert row["pair_count"] == expected[(row["target"], row["contrast"])]
        assert row["group_count"] == 8
        assert row["valid_direction_group_count"] == 8
        assert row["mean_pairwise_domain_cosine"] > 0.999
        assert row["loo_domain_cosine_mean"] > 0.999
        assert row["within_domain_pair_alignment"] > 0.999
        assert row["domain_sign_flip_p"] is not None
        assert row["domain_sign_flip_q_bh"] is not None
        pairs_per_group = 8 if row["target"] == "valence" else 12
        assert all(len(group["matched_pairs"]) == pairs_per_group for group in row["group_metrics"])
        assert all(
            pair["low_scenario_id"] != pair["high_scenario_id"]
            for group in row["group_metrics"]
            for pair in group["matched_pairs"]
        )


def test_counterfactual_analysis_is_independent_of_manifest_order():
    activations, manifest = _factorial_fixture()
    expected, _ = analyze_counterfactual_activations(activations, manifest)
    order = np.random.default_rng(12).permutation(len(manifest))
    shuffled, _ = analyze_counterfactual_activations(
        activations[order], [manifest[index] for index in order]
    )

    def key(row):
        return row["layer_index"], row["target"], row["contrast"]
    expected_map = {key(row): row for row in expected}
    shuffled_map = {key(row): row for row in shuffled}
    assert expected_map.keys() == shuffled_map.keys()
    for metric_key in expected_map:
        assert np.isclose(
            expected_map[metric_key]["loo_domain_cosine_mean"],
            shuffled_map[metric_key]["loo_domain_cosine_mean"],
        )


def test_counterfactual_analysis_skips_incomplete_pilot_design():
    manifest = [
        {"group_id": "G1", "valence": -1, "uncertainty": 0, "agency": 0, "competence": 0},
        {"group_id": "G1", "valence": 1, "uncertainty": 1, "agency": 1, "competence": 1},
    ]
    metrics, summary = analyze_counterfactual_activations(
        np.zeros((2, 2, 4), dtype=np.float32), manifest
    )
    assert metrics == []
    assert summary["status"] == "not_available"
    assert summary["pair_count"] == 0


def test_counterfactual_analysis_rejects_duplicate_factor_cell():
    activations, manifest = _factorial_fixture(group_count=2, layer_count=1)
    manifest.append(dict(manifest[0]))
    activations = np.concatenate([activations, activations[:1]], axis=0)
    try:
        analyze_counterfactual_activations(activations, manifest)
    except ValueError as exc:
        assert "повторяется" in str(exc).lower()
    else:
        raise AssertionError("Duplicate factorial cells must be rejected.")


def test_counterfactual_analysis_rejects_activation_manifest_mismatch():
    activations, manifest = _factorial_fixture()
    try:
        analyze_counterfactual_activations(activations[:-1], manifest)
    except ValueError as exc:
        assert "не совпадает" in str(exc).lower()
    else:
        raise AssertionError("Mismatched activation/manifest lengths must be rejected.")
