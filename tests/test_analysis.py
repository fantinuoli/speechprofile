import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from speechprofile import calibration, controllability, diversity, fidelity
from speechprofile.analysis import cliffs_delta, holm, jonckheere, quadratic_weighted_kappa
from speechprofile.cli import main
from speechprofile.registry import all_measures, catalogue_markdown

RNG = np.random.default_rng(0)


def _frame(source, shift=0.0, n=20, levels=(1, 2, 3, 4, 5)):
    rows = []
    for lv in levels:
        for i in range(n):
            rows.append({"id": f"{source}{lv}-{i}", "lang": "en", "source": source,
                         "level" if source == "authentic" else "requested_level": lv,
                         "SYN.MDD": 2.0 + 0.3 * lv + shift + RNG.normal(0, 0.1),
                         "LEX.ZIPF_MEAN": 5.5 - 0.2 * lv + RNG.normal(0, 0.05),
                         "ORA.PRON_1P": 3.0 + RNG.normal(0, 1.0)})
    return pd.DataFrame(rows)


def test_statistics_helpers():
    assert cliffs_delta([3, 4, 5], [0, 1, 2]) == 1.0
    assert cliffs_delta([1, 2], [1, 2]) == 0.0
    adj = holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])
    assert jonckheere([[1, 2], [3, 4], [5, 6]])["jt_z"] > 0
    assert quadratic_weighted_kappa([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert quadratic_weighted_kappa([1, 2, 3, 4], [4, 3, 2, 1]) < 0


def test_quadratic_kappa_uses_actual_level_spacing():
    assert np.isclose(quadratic_weighted_kappa([1, 2, 5], [1, 5, 2]), -1 / 26)


def test_controllability_detects_trend_and_null():
    gen = _frame("generated")
    res = controllability(gen, by=["lang"]).set_index("measure")
    assert res.loc["SYN.MDD", "rho"] > 0.9 and res.loc["SYN.MDD", "monotonic_medians"]
    assert res.loc["LEX.ZIPF_MEAN", "rho"] < -0.9
    assert res.loc["SYN.MDD", "jt_p_holm"] < 0.001
    assert abs(res.loc["ORA.PRON_1P", "rho"]) < 0.3


def test_controllability_reports_epsilon_squared():
    values = [1, 2, 2, 3, 4, 4, 5, 6, 6]
    df = pd.DataFrame({"requested_level": [1] * 3 + [2] * 3 + [3] * 3,
                       "SYN.MDD": values})
    result = controllability(df, features=["SYN.MDD"], by=[]).iloc[0]
    h = stats.kruskal(values[:3], values[3:6], values[6:]).statistic
    assert np.isclose(result["epsilon2"], (h - 3 + 1) / (len(values) - 3))


def test_calibration_matched_vs_shifted():
    ref = _frame("authentic")
    good = calibration(_frame("generated"), ref)
    assert good["summary"].iloc[0]["qwk"] > 0.8
    assert abs(good["summary"].iloc[0]["mean_level_gap"]) < 0.5
    env = good["envelope"]
    assert 0.6 < env[env.measure == "SYN.MDD"]["share_within"].mean() < 0.95
    hard = calibration(_frame("generated", shift=0.6), ref)   # two levels too difficult on MDD
    assert hard["summary"].iloc[0]["mean_level_gap"] > 0.5


def test_fidelity_flags_shifted_feature_first():
    res = fidelity(_frame("generated", shift=0.3), _frame("authentic"))
    assert res.iloc[0]["measure"] == "SYN.MDD"
    assert res.iloc[0]["delta"] > 0.8 and res.iloc[0]["magnitude"] == "large"


def test_fidelity_detects_separated_constant_groups():
    gen = pd.DataFrame({"requested_level": [1] * 20, "SYN.MDD": [2.0] * 20})
    ref = pd.DataFrame({"level": [1] * 20, "SYN.MDD": [1.0] * 20})
    result = fidelity(gen, ref, features=["SYN.MDD"], by=[]).iloc[0]
    assert result["delta"] == 1.0
    assert result["p"] < 0.001


def test_diversity_detects_templates():
    recs = [{"text": "We must act now on climate and energy.", "lang": "en", "condition": "a"}] * 3 + \
           [{"text": t, "lang": "en", "condition": "b"} for t in
            ["We must act now on climate.", "Trade rules are changing fast.", "Our schools need more teachers."]]
    d = diversity(recs, by=["condition"]).set_index("condition")
    assert d.loc["a", "mean_pairwise_jaccard"] == 1.0
    assert d.loc["b", "mean_pairwise_jaccard"] < 0.2


def test_registry_is_documented():
    ids = [m.id for m in all_measures()]
    assert len(ids) == len(set(ids)) >= 40
    for m in all_measures():
        assert m.construct in {"controllability", "genre authenticity", "deliverability"}
        assert 1 <= m.layer <= 4 and m.theory and m.description
    assert catalogue_markdown().count("\n") == len(ids) + 1


def test_cli_end_to_end(tmp_path):
    speeches = [
        ("authentic", 1, "Ladies and gentlemen, thank you. We need jobs, growth and security. Thank you."),
        ("authentic", 3, "Mr President, the regulation, which the Council adopted after lengthy negotiations, introduces binding targets. However, implementation remains uneven across Member States."),
        ("generated", 1, "Dear colleagues, thank you. Our towns need jobs, schools and hospitals. Thank you."),
        ("generated", 3, "Madam President, the directive, which the committee amended in several respects, sets ambitious objectives. Nevertheless, enforcement is fragmented."),
    ]
    corpus = tmp_path / "corpus.jsonl"
    with open(corpus, "w") as fh:
        for i, (src, lv, text) in enumerate(speeches):
            rec = {"id": f"s{i}", "lang": "en", "source": src, "text": text, "condition": "icl", "model": "m",
                   "requested_wpm": 110}
            rec["level" if src == "authentic" else "requested_level"] = lv
            fh.write(json.dumps(rec) + "\n")
    feats = tmp_path / "features.csv"
    report = tmp_path / "report.md"
    assert main(["profile", str(corpus), "-o", str(feats)]) == 0
    df = pd.read_csv(feats)
    assert len(df) == 4 and "SYN.SENT_LEN" in df
    assert main(["analyse", str(feats), "-o", str(report), "--corpus", str(corpus)]) == 0
    text = report.read_text()
    assert "Layer 1" in text and "Layer 3" in text
