import argparse
import csv
import hashlib
import io
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from torch import nn

from detect import (
    HISTORY,
    ROOT,
    anomaly_scores,
    flags_in_input_order,
    forecast_errors,
    gap_scale,
    make_model,
    make_windows,
    model_features,
    read_telemetry,
    save_flags,
)


DATA_URL = "https://www.kaggle.com/api/v1/datasets/download/arashnic/sensor-fault-detection-data"
DATA_NAME = "sensor-fault-detection.csv"
DATA_HASH = "1bd1ddcc1af42008170eddd552b8360b27435bc96c12a80a0910928e8c86d254"
SEED = 42
AMPLITUDES = (0.15, 0.30, 0.60, 1.20)
SPIKES_PER_AMPLITUDE = 40
METHODS = ("mlp", "persistence")


def get_dataset():
    path = ROOT / ".cache" / DATA_NAME
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == DATA_HASH:
        return path
    with urllib.request.urlopen(DATA_URL, timeout=60) as response:
        archive = response.read()
    with zipfile.ZipFile(io.BytesIO(archive)) as source:
        data = source.read(DATA_NAME)
    if hashlib.sha256(data).hexdigest() != DATA_HASH:
        raise ValueError("Контрольная сумма файла с Kaggle не совпала.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def train_model(time, values, q1, q3):
    targets, history, log_gap = make_windows(time, values)
    spread = max(q3 - q1, 1e-6)
    lower, upper = q1 - 3 * spread, q3 + 3 * spread
    typical = (values[targets] >= lower) & (values[targets] <= upper)
    typical &= (history.min(axis=1) >= lower) & (history.max(axis=1) <= upper)
    targets, history, log_gap = targets[typical], history[typical], log_gap[typical]
    if len(targets) == 0:
        raise ValueError("Для обучения нужны измерения с интервалом до 60 минут.")

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_function = nn.SmoothL1Loss(beta=0.15)
    for _ in range(16):
        order = rng.permutation(len(targets))
        for start in range(0, len(order), 256):
            batch = order[start:start + 256]
            observed = history[batch].copy()
            # During training, perturb one historical observation in 25% of the windows.
            noisy = np.flatnonzero(rng.random(len(batch)) < 0.25)
            observed[noisy, rng.integers(HISTORY, size=len(noisy))] += rng.normal(size=len(noisy))
            features, anchor = model_features(observed, log_gap[batch])
            target = torch.from_numpy((values[targets[batch]] - anchor).astype(np.float32))
            optimizer.zero_grad()
            loss = loss_function(model(features).squeeze(1), target)
            loss.backward()
            optimizer.step()
    return model.eval()


def inject_spikes(values, available, test_start):
    rng = np.random.default_rng(SEED)
    offsets = np.tile(np.r_[-np.asarray(AMPLITUDES), AMPLITUDES], SPIKES_PER_AMPLITUDE // 2)
    rng.shuffle(offsets)
    candidates = np.flatnonzero(available & (np.arange(len(values)) >= test_start + HISTORY))
    selected = []
    for index in rng.permutation(candidates):
        if all(abs(index - previous) > HISTORY for previous in selected):
            selected.append(index)
        if len(selected) == len(offsets):
            break
    if len(selected) != len(offsets):
        raise ValueError("Недостаточно отложенных наблюдений для эксперимента со скачками.")
    changes = np.zeros(len(values))
    changes[selected] = offsets
    return values + changes, changes


def measure(method, scores, changes, threshold, original_scores, original_errors):
    label = changes != 0
    flags = scores > 1
    tn, fp, fn, tp = confusion_matrix(label, flags, labels=[False, True]).ravel()
    metrics = {
        "method": method,
        "residual_threshold": threshold,
        "test_forecast_mae": np.nanmean(original_errors),
        "test_original_flags": int((original_scores > 1).sum()),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "average_precision": average_precision_score(label, scores),
    }
    for amplitude in AMPLITUDES:
        group = np.abs(changes) == amplitude
        metrics[f"recall_{amplitude:.2f}"] = flags[group].mean()
    return metrics


def save_dicts(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_results(path, time, values, original_scores, upper_limit, changes, test_scores):
    largest = time[np.argmax(values)]
    window = np.abs(time - largest) <= 21 * 86400
    flagged = (original_scores > 1) & window
    figure, (ax, pr) = plt.subplots(1, 2, figsize=(12, 4.1), layout="constrained")
    dates = time.astype("datetime64[s]")
    ax.scatter(dates[window], values[window], s=7, color="#315e84", label="Измерение")
    ax.scatter(dates[flagged], values[flagged], s=26, color="#bd422e", label="Флаг аномалии")
    ax.axhline(upper_limit, color="#6c7075", linestyle="--", label="Верхняя граница уровня")
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    ax.set(title="Фрагмент исходной телеметрии", xlabel="Дата (UTC)", ylabel="Температура, °C")
    ax.legend(loc="center left", frameon=False)

    label = changes != 0
    for scores, name, color in zip(test_scores, ("MLP", "Последнее значение"), ("#315e84", "#bd422e")):
        precision, recall, _ = precision_recall_curve(label, scores)
        pr.step(recall[::-1], precision[::-1], where="post", color=color, label=name)
        flags = scores > 1
        true_positives = (flags & label).sum()
        precision_at_threshold = true_positives / flags.sum() if flags.any() else 0.0
        pr.scatter(true_positives / label.sum(), precision_at_threshold, color=color, s=30)
    pr.set(title="Проверка на внесённых скачках", xlabel="Полнота", ylabel="Точность",
           xlim=(0, 1.02), ylim=(0, 1.04))
    pr.legend(loc="lower left", frameon=False)
    for panel in (ax, pr):
        panel.grid(alpha=0.22)
        panel.set_axisbelow(True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def evaluate(input_path, output):
    telemetry = read_telemetry(input_path)
    time, values = telemetry.time, telemetry.value
    train_end = len(values) * 3 // 5
    test_start = len(values) * 4 // 5
    if train_end == 0:
        raise ValueError("Недостаточно измерений для хронологического разбиения.")
    validation = slice(train_end, test_start)
    test = slice(test_start, None)
    q1, q3 = (float(value) for value in np.quantile(values[:train_end], [0.25, 0.75]))
    model = train_model(time[:train_end], values[:train_end], q1, q3)
    errors = forecast_errors(time, values, model)
    scale = gap_scale(time)
    if not np.isfinite(errors[0][validation]).any():
        raise ValueError("Недостаточно пригодных измерений для калибровки порогов.")
    thresholds = [
        max(float(np.nanquantile(error[validation] / scale[validation], 0.995)), 1e-6)
        for error in errors
    ]
    original_scores = [
        anomaly_scores(values, error / scale, q1, q3, threshold)
        for error, threshold in zip(errors, thresholds)
    ]

    perturbed, changes = inject_spikes(values, np.isfinite(errors[0]), test_start)
    perturbed_errors = forecast_errors(time, perturbed, model)
    test_scores = [
        anomaly_scores(perturbed[test], error[test] / scale[test], q1, q3, threshold)
        for error, threshold in zip(perturbed_errors, thresholds)
    ]
    metrics = [
        measure(method, scores, changes[test], threshold, original[test], error[test])
        for method, scores, threshold, original, error in
        zip(METHODS, test_scores, thresholds, original_scores, errors)
    ]
    output.mkdir(parents=True, exist_ok=True)
    save_dicts(output / "metrics.csv", metrics)
    flags = flags_in_input_order(telemetry, original_scores[0])
    save_flags(output / "anomalies.csv", flags)
    torch.save(
        {"weights": model.state_dict(), "q1": q1, "q3": q3, "threshold": thresholds[0]},
        output / "model.pt",
    )
    plot_results(output / "experiment.png", time, values, original_scores[0],
                 q3 + 3 * max(q3 - q1, 1e-6), changes[test], test_scores)

    print(f"Обучение: {train_end}, калибровка: {test_start - train_end}, тест: {len(values) - test_start}.")
    for boundary in (0, train_end, test_start, len(values) - 1):
        print(datetime.fromtimestamp(time[boundary], tz=timezone.utc).isoformat())
    print(f"Квартили: {q1:.5f}, {q3:.5f}. Помечено на всём ряду: {flags.sum()}.")
    for row in metrics:
        print(f"{row['method']}: F1 = {row['f1']:.4f}, AP = {row['average_precision']:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Обучение и оценка детектора аномалий.")
    parser.add_argument("--input", type=Path, help="Локальный CSV/TXT. По умолчанию набор Kaggle.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    try:
        evaluate(args.input if args.input is not None else get_dataset(), args.output_dir)
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
