import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

from lid.config import REPO_ROOT
from lid.data import targets
from lid.manifest import read_manifest

N_BINS = 15
COVERAGES = (1.0, 0.95, 0.9, 0.8, 0.7, 0.5)
MAIN_NAME = "E3.1 ensemble (C++)"


def load_logits(path: Path, n_classes: int, n_rows: int | None = None) -> np.ndarray:
	path = Path(path)
	if path.suffix == ".npy":
		logits = np.asarray(np.load(path), np.float64)
	else:
		raw = np.fromfile(path, "<f4")
		if raw.size % n_classes != 0:
			raise ValueError(f"{path}: {raw.size} valores não formam linhas de {n_classes} classes")
		logits = raw.astype(np.float64).reshape(-1, n_classes)
	if logits.ndim != 2 or logits.shape[1] != n_classes:
		raise ValueError(f"{path}: shape {logits.shape}, esperado [n, {n_classes}]")
	if n_rows is not None and len(logits) != n_rows:
		raise ValueError(f"{path}: {len(logits)} linhas, o manifesto tem {n_rows}")
	if not np.isfinite(logits).all():
		raise ValueError(f"{path}: valores não finitos")
	return logits


def confusion(y: np.ndarray, pred: np.ndarray, n_classes: int) -> np.ndarray:
	return np.bincount(y * n_classes + pred, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def f1_per_class(cm: np.ndarray) -> np.ndarray:
	tp = np.diag(cm).astype(np.float64)
	denom = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
	return np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)


def macro_f1(y: np.ndarray, pred: np.ndarray, n_classes: int) -> float:
	return float(f1_per_class(confusion(y, pred, n_classes)).mean())


def metrics(y: np.ndarray, pred: np.ndarray, n_classes: int) -> dict:
	return {"n": int(len(y)), "macro_f1": macro_f1(y, pred, n_classes), "accuracy": float((y == pred).mean())}


def per_class(y: np.ndarray, pred: np.ndarray, labels: list[str]) -> pd.DataFrame:
	cm = confusion(y, pred, len(labels))
	tp = np.diag(cm).astype(np.float64)
	predicted = cm.sum(0)
	support = cm.sum(1)
	return pd.DataFrame({
		"language": labels,
		"precision": np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0),
		"recall": np.divide(tp, support, out=np.zeros_like(tp), where=support > 0),
		"f1": f1_per_class(cm),
		"support": support,
	})


def group_accuracy(correct: np.ndarray, groups: pd.DataFrame) -> pd.DataFrame:
	frame = groups.assign(correct=correct)
	keys = list(groups.columns)
	return frame.groupby(keys)["correct"].agg(accuracy="mean", n="size").reset_index()


def top_confusions(cm: np.ndarray, labels: list[str], k: int = 5) -> list[dict]:
	rows = []
	support = cm.sum(1)
	for i, true in enumerate(labels):
		for j, pred in enumerate(labels):
			if i != j and cm[i, j] > 0:
				rows.append({"true": true, "predicted": pred, "count": int(cm[i, j]), "rate": float(cm[i, j] / support[i])})
	return sorted(rows, key=lambda r: r["count"], reverse=True)[:k]


def nll(logits: np.ndarray, y: np.ndarray, temperature: float = 1.0) -> float:
	return float(-log_softmax(logits / temperature, axis=1)[np.arange(len(y)), y].mean())


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
	result = minimize_scalar(lambda t: nll(logits, y, float(np.exp(t))), bounds=(-4.0, 4.0), method="bounded")
	return float(np.exp(result.x))


def probabilities(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
	return softmax(logits / temperature, axis=1)


def reliability(probs: np.ndarray, y: np.ndarray, n_bins: int = N_BINS) -> pd.DataFrame:
	confidence = probs.max(1)
	correct = probs.argmax(1) == y
	bins = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
	rows = []
	for b in range(n_bins):
		mask = bins == b
		rows.append({
			"bin": b,
			"low": b / n_bins,
			"high": (b + 1) / n_bins,
			"count": int(mask.sum()),
			"confidence": float(confidence[mask].mean()) if mask.any() else np.nan,
			"accuracy": float(correct[mask].mean()) if mask.any() else np.nan,
		})
	return pd.DataFrame(rows)


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = N_BINS) -> float:
	table = reliability(probs, y, n_bins)
	used = table[table["count"] > 0]
	return float((used["count"] / len(y) * (used["accuracy"] - used["confidence"]).abs()).sum())


def coverage_curve(probs: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	confidence = probs.max(1)
	order = np.argsort(-confidence, kind="stable")
	correct = (probs.argmax(1) == y)[order]
	k = np.arange(1, len(y) + 1)
	return k / len(y), np.cumsum(correct) / k, confidence[order]


def coverage_table(probs: np.ndarray, y: np.ndarray, coverages: tuple[float, ...] = COVERAGES) -> pd.DataFrame:
	coverage, accuracy, threshold = coverage_curve(probs, y)
	rows = []
	for c in coverages:
		i = max(1, int(round(c * len(y)))) - 1
		rows.append({"coverage": float(coverage[i]), "accuracy": float(accuracy[i]), "min_confidence": float(threshold[i])})
	return pd.DataFrame(rows)


def paired_bootstrap(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n_classes: int, n_boot: int = 10000, seed: int = 0) -> dict:
	rng = np.random.default_rng(seed)
	n = len(y)
	deltas = np.empty(n_boot)
	for b in range(n_boot):
		idx = rng.integers(0, n, n)
		deltas[b] = macro_f1(y[idx], pred_a[idx], n_classes) - macro_f1(y[idx], pred_b[idx], n_classes)
	low, high = np.percentile(deltas, [2.5, 97.5])
	return {
		"delta_macro_f1": macro_f1(y, pred_a, n_classes) - macro_f1(y, pred_b, n_classes),
		"ci95_low": float(low),
		"ci95_high": float(high),
		"p_value": float((deltas <= 0).mean()),
		"n_boot": n_boot,
	}


def parse_pairs(items: list[str] | None) -> list[tuple[str, Path]]:
	pairs = []
	for item in items or []:
		if "=" not in item:
			raise ValueError(f"esperado NOME=caminho, recebido {item!r}")
		name, path = item.split("=", 1)
		pairs.append((name, Path(path)))
	return pairs


def plot_confusion(cm: np.ndarray, labels: list[str], path: Path, title: str) -> None:
	import matplotlib.pyplot as plt
	norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
	fig, ax = plt.subplots(figsize=(5.5, 4.5))
	im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
	for i in range(len(labels)):
		for j in range(len(labels)):
			ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
	ax.set_xticks(range(len(labels)), labels, rotation=45)
	ax.set_yticks(range(len(labels)), labels)
	ax.set(xlabel="previsto", ylabel="verdadeiro", title=title)
	fig.colorbar(im, ax=ax, fraction=0.046)
	fig.savefig(path, dpi=150, bbox_inches="tight")
	plt.close(fig)


def plot_reliability(tables: dict[str, pd.DataFrame], eces: dict[str, float], path: Path, title: str) -> None:
	import matplotlib.pyplot as plt
	fig, ax = plt.subplots(figsize=(5, 5))
	ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1, label="calibração perfeita")
	for name, table in tables.items():
		used = table[table["count"] > 0]
		ax.plot(used["confidence"], used["accuracy"], "o-", label=f"{name} (ECE {eces[name]:.3f})")
	ax.set(xlabel="confiança média", ylabel="acurácia", xlim=(0, 1), ylim=(0, 1), title=title)
	ax.legend(fontsize=8)
	fig.savefig(path, dpi=150, bbox_inches="tight")
	plt.close(fig)


def plot_coverage(curves: dict[str, tuple[np.ndarray, np.ndarray]], path: Path, title: str) -> None:
	import matplotlib.pyplot as plt
	fig, ax = plt.subplots(figsize=(5.5, 4))
	for name, (coverage, accuracy) in curves.items():
		ax.plot(coverage, accuracy, label=name)
	ax.set(xlabel="cobertura (fração respondida)", ylabel="acurácia nos respondidos", xlim=(0, 1), title=title)
	ax.grid(alpha=0.3)
	ax.legend(fontsize=8)
	fig.savefig(path, dpi=150, bbox_inches="tight")
	plt.close(fig)


def plot_snr(rows: list[dict], path: Path) -> None:
	import matplotlib.pyplot as plt
	labels = [r["condition"] for r in rows]
	fig, ax = plt.subplots(figsize=(5.5, 4))
	ax.plot(labels, [r["macro_f1"] for r in rows], "o-", label="macro-F1")
	ax.plot(labels, [r["accuracy"] for r in rows], "s--", label="acurácia")
	ax.axhline(0.2, color="gray", linewidth=1, linestyle=":", label="acaso (5 classes)")
	ax.set(xlabel="condição (ruído branco)", ylabel="métrica no teste", ylim=(0, 1), title="Robustez a ruído (teste)")
	ax.grid(alpha=0.3)
	ax.legend(fontsize=8)
	fig.savefig(path, dpi=150, bbox_inches="tight")
	plt.close(fig)


def git_commit() -> str:
	r = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
	return r.stdout.strip() or "?"


def markdown_table(frame: pd.DataFrame, digits: int = 3) -> str:
	header = "| " + " | ".join(map(str, frame.columns)) + " |"
	sep = "|" + "|".join("---" for _ in frame.columns) + "|"
	lines = [header, sep]
	for _, row in frame.iterrows():
		cells = [f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in row]
		lines.append("| " + " | ".join(cells) + " |")
	return "\n".join(lines)


def evaluate(args: argparse.Namespace) -> dict:
	model_meta = json.loads((args.model_dir / "model.json").read_text(encoding="utf-8"))
	labels = model_meta["labels"]
	n_classes = len(labels)
	dev_m = read_manifest(args.manifests / "dev.csv")
	test_m = read_manifest(args.manifests / "test.csv")
	y_dev = targets(dev_m, labels)
	y_test = targets(test_m, labels)
	dev_logits = load_logits(args.dev, n_classes, len(y_dev))
	test_logits = load_logits(args.test, n_classes, len(y_test))
	args.out.mkdir(parents=True, exist_ok=True)
	figures = args.out / "figures"
	figures.mkdir(exist_ok=True)

	temperature = fit_temperature(dev_logits, y_dev)
	p_dev_raw, p_dev_cal = probabilities(dev_logits), probabilities(dev_logits, temperature)
	p_test_raw, p_test_cal = probabilities(test_logits), probabilities(test_logits, temperature)
	pred_dev = dev_logits.argmax(1)
	pred_test = test_logits.argmax(1)
	correct = pred_test == y_test
	cm = confusion(y_test, pred_test, n_classes)

	calibration = {
		"temperature": temperature,
		"dev": {"nll_before": nll(dev_logits, y_dev), "nll_after": nll(dev_logits, y_dev, temperature), "ece_before": ece(p_dev_raw, y_dev), "ece_after": ece(p_dev_cal, y_dev)},
		"test": {"nll_before": nll(test_logits, y_test), "nll_after": nll(test_logits, y_test, temperature), "ece_before": ece(p_test_raw, y_test), "ece_after": ece(p_test_cal, y_test)},
		"mean_confidence_test": {"before": float(p_test_raw.max(1).mean()), "after": float(p_test_cal.max(1).mean())},
	}

	gender = group_accuracy(correct, test_m[["gender"]])
	lang_gender = group_accuracy(correct, test_m[["language", "gender"]])
	classes = per_class(y_test, pred_test, labels)
	coverage = coverage_table(p_test_cal, y_test)

	predictions = test_m[["path", "language", "gender"]].assign(
		predicted=[labels[i] for i in pred_test],
		confidence=p_test_cal.max(1),
		correct=correct,
	)
	predictions.to_csv(args.out / "test_predictions.csv", index=False)
	confident_errors = predictions[~predictions["correct"]].sort_values("confidence", ascending=False).head(20)

	noisy_rows = [{"condition": "limpo", **metrics(y_test, pred_test, n_classes), "ece_calibrated": calibration["test"]["ece_after"]}]
	for snr, path in sorted(parse_pairs(args.noisy), key=lambda p: -float(p[0])):
		logits = load_logits(path, n_classes, len(y_test))
		noisy_rows.append({"condition": f"{snr} dB", **metrics(y_test, logits.argmax(1), n_classes), "ece_calibrated": ece(probabilities(logits, temperature), y_test)})

	systems = [{"system": MAIN_NAME, **metrics(y_test, pred_test, n_classes)}]
	bootstrap = []
	for name, path in parse_pairs(args.compare):
		other = load_logits(path, n_classes, len(y_test)).argmax(1)
		systems.append({"system": name, **metrics(y_test, other, n_classes)})
		bootstrap.append({"a": MAIN_NAME, "b": name, **paired_bootstrap(y_test, pred_test, other, n_classes, args.n_boot, args.seed)})

	plot_confusion(cm, labels, figures / "confusion_test.png", f"{MAIN_NAME} — teste")
	plot_reliability(
		{"sem calibração": reliability(p_test_raw, y_test), f"T = {temperature:.2f}": reliability(p_test_cal, y_test)},
		{"sem calibração": calibration["test"]["ece_before"], f"T = {temperature:.2f}": calibration["test"]["ece_after"]},
		figures / "reliability_test.png",
		"Diagrama de confiabilidade (teste)",
	)
	cov_raw = coverage_curve(p_test_raw, y_test)
	cov_cal = coverage_curve(p_test_cal, y_test)
	plot_coverage({"sem calibração": cov_raw[:2], f"T = {temperature:.2f}": cov_cal[:2]}, figures / "coverage_test.png", "Cobertura × acurácia (teste)")
	if len(noisy_rows) > 1:
		plot_snr(noisy_rows, figures / "snr_test.png")

	summary = {
		"date": datetime.now().isoformat(timespec="seconds"),
		"commit": git_commit(),
		"model_dir": str(args.model_dir),
		"labels": labels,
		"dev": metrics(y_dev, pred_dev, n_classes),
		"test": metrics(y_test, pred_test, n_classes),
		"calibration": calibration,
		"per_class_test": classes.to_dict(orient="records"),
		"gender_test": gender.to_dict(orient="records"),
		"language_gender_test": lang_gender.to_dict(orient="records"),
		"confusion_test": cm.tolist(),
		"top_confusions_test": top_confusions(cm, labels),
		"coverage_test": coverage.to_dict(orient="records"),
		"noise_test": noisy_rows,
		"systems_test": systems,
		"bootstrap_test": bootstrap,
	}
	(args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

	if args.write_calibration:
		calib = {"temperature": temperature, "fitted_on": "dev", "dev_nll_before": calibration["dev"]["nll_before"], "dev_nll_after": calibration["dev"]["nll_after"]}
		(args.model_dir / "calibration.json").write_text(json.dumps(calib, indent=2) + "\n", encoding="utf-8")

	write_report(summary, classes, gender, lang_gender, coverage, confident_errors, args.out / "report.md")
	return summary


def write_report(summary: dict, classes: pd.DataFrame, gender: pd.DataFrame, lang_gender: pd.DataFrame, coverage: pd.DataFrame, errors: pd.DataFrame, path: Path) -> None:
	cal = summary["calibration"]
	pivot = lang_gender.pivot(index="language", columns="gender", values="accuracy").reset_index()
	pivot.columns.name = None
	pivot = pivot.astype(object).where(pivot.notna(), "—")
	lines = [
		f"# Avaliação no teste — {MAIN_NAME}",
		"",
		f"Gerado em {summary['date']} (commit {summary['commit']}). Logits calculados pelo pipeline C++ (wav → log-Mel → ONNX Runtime).",
		"",
		"## Métricas gerais",
		"",
		markdown_table(pd.DataFrame([{"split": "dev", **summary["dev"]}, {"split": "teste", **summary["test"]}])),
		"",
		"## Por idioma (teste)",
		"",
		markdown_table(classes),
		"",
		"Pares mais confundidos: " + "; ".join(f"{c['true']} → {c['predicted']} ({c['count']}, {c['rate']:.1%})" for c in summary["top_confusions_test"]),
		"",
		"## Por gênero (teste)",
		"",
		markdown_table(gender),
		"",
		"Acurácia (= recall) por idioma e gênero:",
		"",
		markdown_table(pivot),
		"",
		"## Calibração (E7)",
		"",
		f"Temperatura ajustada no dev: **T = {cal['temperature']:.3f}**.",
		"",
		markdown_table(pd.DataFrame([
			{"split": s, "NLL antes": cal[s]["nll_before"], "NLL depois": cal[s]["nll_after"], "ECE antes": cal[s]["ece_before"], "ECE depois": cal[s]["ece_after"]}
			for s in ("dev", "test")
		])),
		"",
		f"Confiança média no teste: {cal['mean_confidence_test']['before']:.3f} → {cal['mean_confidence_test']['after']:.3f} (acurácia {summary['test']['accuracy']:.3f}).",
		"",
		"Rejeição por limiar (probabilidades calibradas):",
		"",
		markdown_table(coverage),
		"",
	]
	if len(summary["noise_test"]) > 1:
		lines += ["## Robustez a ruído branco (E8)", "", markdown_table(pd.DataFrame(summary["noise_test"])), ""]
	if summary["bootstrap_test"]:
		lines += [
			"## Comparação com outros sistemas (bootstrap pareado)",
			"",
			markdown_table(pd.DataFrame(summary["systems_test"])),
			"",
			markdown_table(pd.DataFrame(summary["bootstrap_test"]).drop(columns=["a"]).rename(columns={"b": "comparado com"})),
			"",
			"Δ = macro-F1 do E3.1 menos o do outro sistema; p = fração das reamostragens com Δ ≤ 0. A reamostragem é por clipe: com poucos falantes por idioma, o intervalo real é mais largo.",
			"",
		]
	lines += [
		"## Erros com maior confiança (para ouvir)",
		"",
		markdown_table(errors[["path", "language", "gender", "predicted", "confidence"]]),
		"",
	]
	path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Avaliação única no teste: métricas, calibração, subgrupos, ruído e bootstrap pareado")
	parser.add_argument("--model-dir", type=Path, required=True)
	parser.add_argument("--dev", type=Path, required=True, help="logits do dev (.bin float32 ou .npy)")
	parser.add_argument("--test", type=Path, required=True, help="logits do teste (.bin float32 ou .npy)")
	parser.add_argument("--noisy", nargs="*", help="SNR=logits do teste com ruído, ex.: 10=test_snr10_logits.bin")
	parser.add_argument("--compare", nargs="*", help="NOME=logits do teste de outro sistema (.npy ou .bin)")
	parser.add_argument("--manifests", type=Path, default=REPO_ROOT / "manifests")
	parser.add_argument("--out", type=Path, default=REPO_ROOT / "reports" / "eval")
	parser.add_argument("--n-boot", type=int, default=10000)
	parser.add_argument("--seed", type=int, default=0)
	parser.add_argument("--write-calibration", action="store_true", help="grava calibration.json na pasta do modelo (lido pelo lid em C++)")
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	summary = evaluate(args)
	cal = summary["calibration"]
	print(f"dev   macro-F1 {summary['dev']['macro_f1']:.3f} | acurácia {summary['dev']['accuracy']:.3f}")
	print(f"teste macro-F1 {summary['test']['macro_f1']:.3f} | acurácia {summary['test']['accuracy']:.3f}")
	print(f"T = {cal['temperature']:.3f} | ECE teste {cal['test']['ece_before']:.3f} -> {cal['test']['ece_after']:.3f}")
	for row in summary["noise_test"][1:]:
		print(f"ruído {row['condition']}: macro-F1 {row['macro_f1']:.3f}")
	for row in summary["bootstrap_test"]:
		print(f"vs {row['b']}: Δ {row['delta_macro_f1']:+.3f} [{row['ci95_low']:+.3f}, {row['ci95_high']:+.3f}] p={row['p_value']:.4f}")
	print(f"relatório em {args.out / 'report.md'}")


if __name__ == "__main__":
	main()
