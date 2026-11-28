import numpy as np
import pytest
from sklearn.metrics import f1_score

from lid.evaluate import (
	coverage_table,
	ece,
	fit_temperature,
	load_logits,
	macro_f1,
	nll,
	paired_bootstrap,
	probabilities,
	reliability,
	top_confusions,
	confusion,
)

LABELS = ["de_de", "en_us", "es_419", "fr_fr", "pt_br"]


def random_problem(n=600, seed=0, scale=3.0):
	rng = np.random.default_rng(seed)
	y = rng.integers(0, 5, n)
	logits = rng.normal(size=(n, 5))
	logits[np.arange(n), y] += 1.5
	return y, logits * scale


def test_macro_f1_matches_sklearn():
	y, logits = random_problem()
	pred = logits.argmax(1)
	pred[:40] = 2
	assert macro_f1(y, pred, 5) == pytest.approx(f1_score(y, pred, average="macro", labels=range(5)))


def test_macro_f1_counts_absent_class_as_zero():
	y = np.array([0, 0, 1, 1])
	pred = np.array([0, 0, 1, 1])
	assert macro_f1(y, pred, 5) == pytest.approx(2 / 5)


def test_temperature_recovers_known_scale():
	rng = np.random.default_rng(1)
	base = rng.normal(size=(5000, 5)) * 2
	y = np.array([rng.choice(5, p=p) for p in probabilities(base)])
	t = fit_temperature(base * 3.0, y)
	assert t == pytest.approx(3.0, rel=0.1)
	assert nll(base * 3.0, y, t) < nll(base * 3.0, y)


def test_temperature_keeps_argmax_and_reduces_ece_of_overconfident_model():
	y, logits = random_problem(scale=6.0)
	t = fit_temperature(logits, y)
	assert t > 1.0
	assert (probabilities(logits, t).argmax(1) == logits.argmax(1)).all()
	assert ece(probabilities(logits, t), y) < ece(probabilities(logits), y)


def test_ece_is_zero_when_confidence_equals_accuracy():
	probs = np.tile([0.8, 0.05, 0.05, 0.05, 0.05], (10, 1))
	y = np.array([0] * 8 + [1] * 2)
	assert ece(probs, y) == pytest.approx(0.0)
	table = reliability(probs, y)
	assert table["count"].sum() == 10


def test_coverage_accuracy_increases_when_rejecting_low_confidence():
	y, logits = random_problem()
	table = coverage_table(probabilities(logits), y, (1.0, 0.5))
	assert table["coverage"].tolist() == pytest.approx([1.0, 0.5])
	assert table["accuracy"].iloc[1] >= table["accuracy"].iloc[0]


def test_paired_bootstrap_detects_better_system_and_is_reproducible():
	y, logits = random_problem(n=1000)
	good = logits.argmax(1)
	bad = good.copy()
	bad[:300] = (y[:300] + 1) % 5
	a = paired_bootstrap(y, good, bad, 5, n_boot=500, seed=0)
	b = paired_bootstrap(y, good, bad, 5, n_boot=500, seed=0)
	assert a == b
	assert a["delta_macro_f1"] > 0 and a["ci95_low"] > 0 and a["p_value"] < 0.01


def test_paired_bootstrap_of_identical_systems_is_zero():
	y, logits = random_problem()
	pred = logits.argmax(1)
	r = paired_bootstrap(y, pred, pred, 5, n_boot=100)
	assert r["delta_macro_f1"] == 0 and r["ci95_low"] == 0 and r["ci95_high"] == 0


def test_top_confusions_sorted_by_count():
	y = np.array([0, 0, 0, 1, 1, 4, 4, 4])
	pred = np.array([2, 2, 0, 0, 1, 2, 4, 4])
	top = top_confusions(confusion(y, pred, 5), LABELS)
	assert (top[0]["true"], top[0]["predicted"], top[0]["count"]) == ("de_de", "es_419", 2)
	assert [r["count"] for r in top] == sorted((r["count"] for r in top), reverse=True)


def test_load_logits_bin_and_npy(tmp_path):
	logits = np.arange(20, dtype=np.float32).reshape(4, 5)
	logits.astype("<f4").tofile(tmp_path / "a.bin")
	np.save(tmp_path / "a.npy", logits)
	assert np.array_equal(load_logits(tmp_path / "a.bin", 5, 4), logits)
	assert np.array_equal(load_logits(tmp_path / "a.npy", 5, 4), logits)
	with pytest.raises(ValueError):
		load_logits(tmp_path / "a.bin", 5, 3)
	with pytest.raises(ValueError):
		load_logits(tmp_path / "a.bin", 3)
