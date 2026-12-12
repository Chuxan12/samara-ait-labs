import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "results" / "model.pt"
HISTORY = 12
MAX_GAP = 60 * 60


@dataclass
class Telemetry:
    time: np.ndarray
    value: np.ndarray
    input_order: np.ndarray


def read_telemetry(path):
    timestamps = []
    values = []
    sensors = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        first_line = stream.readline()
        delimiter = next((sep for sep in (";", "\t", ",") if sep in first_line), None)
        if delimiter is None:
            header = first_line.split()
            rows = (line.split() for line in stream)
        else:
            header = next(csv.reader([first_line], delimiter=delimiter))
            rows = csv.reader(stream, delimiter=delimiter)
        columns = [name.strip().casefold() for name in header]
        if not {"timestamp", "value"}.issubset(columns) or len(set(columns)) != len(columns):
            raise ValueError("Ожидаются столбцы Timestamp, Value и необязательный SensorId.")
        time_column = columns.index("timestamp")
        value_column = columns.index("value")
        sensor_column = columns.index("sensorid") if "sensorid" in columns else None
        for line_number, row in enumerate(rows, start=2):
            if not row or len(row) == 1 and not row[0].strip():
                continue
            try:
                if len(row) != len(columns):
                    raise ValueError
                timestamp = datetime.fromisoformat(row[time_column].strip())
                if timestamp.tzinfo is None:
                    timestamp = timestamp.replace(tzinfo=timezone.utc)
                value = float(row[value_column])
                if not np.isfinite(value):
                    raise ValueError
                if sensor_column is not None:
                    sensor = row[sensor_column].strip()
                    if not sensor:
                        raise ValueError
                    sensors.add(sensor)
                timestamps.append(timestamp.timestamp())
                values.append(value)
            except (ValueError, OverflowError) as error:
                raise ValueError(f"Некорректная запись телеметрии в строке {line_number}.") from error

    if not values:
        raise ValueError("В файле нет измерений.")
    if len(sensors) > 1:
        raise ValueError("Обрабатывайте каждый датчик отдельным файлом.")
    order = np.argsort(timestamps, kind="stable")
    time = np.asarray(timestamps)[order]
    if np.any(np.diff(time) == 0):
        raise ValueError("В файле есть измерения с одинаковым временем.")
    return Telemetry(time, np.asarray(values)[order], order)


def make_windows(time, values):
    gaps = np.diff(time, prepend=-np.inf)
    starts = np.maximum.accumulate(np.where(gaps > MAX_GAP, np.arange(len(time)), 0))
    targets = np.flatnonzero(gaps <= MAX_GAP)
    previous = targets[:, None] - np.arange(HISTORY, 0, -1)
    previous = np.maximum(previous, starts[targets, None])
    return targets, values[previous], np.log1p(gaps[targets] / 300)


def model_features(history, log_gap):
    anchor = np.median(history[:, -3:], axis=1)
    centered = np.clip(history - anchor[:, None], -3, 3)
    features = np.column_stack((centered, log_gap)).astype(np.float32)
    return torch.from_numpy(features), anchor


def make_model():
    return nn.Sequential(
        nn.Linear(HISTORY + 1, 32),
        nn.ReLU(),
        nn.Linear(32, 16),
        nn.ReLU(),
        nn.Linear(16, 1),
    )


@torch.inference_mode()
def forecast_errors(time, values, model):
    targets, history, log_gap = make_windows(time, values)
    features, anchor = model_features(history, log_gap)
    forecast = anchor + model(features).squeeze(1).numpy()
    neural_error = np.full(len(values), np.nan)
    baseline_error = np.full(len(values), np.nan)
    neural_error[targets] = np.abs(values[targets] - forecast)
    baseline_error[targets] = np.abs(values[targets] - history[:, -1])
    return neural_error, baseline_error


def gap_scale(time):
    gaps = np.diff(time, prepend=time[0])
    return np.sqrt(np.maximum(gaps / 300, 1))


def anomaly_scores(values, errors, q1, q3, threshold):
    spread = max(q3 - q1, 1e-6)
    outside = np.maximum(q1 - values, values - q3)
    level_score = np.maximum(outside / (3 * spread), 0)
    forecast_score = np.where(np.isnan(errors), 0, errors / threshold)
    return np.maximum(level_score, forecast_score)


def flags_in_input_order(telemetry, scores):
    flags = np.empty(len(scores), dtype=np.uint8)
    flags[telemetry.input_order] = scores > 1
    return flags


def save_flags(path, flags):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["anomaly"])
        writer.writerows((int(flag),) for flag in flags)


def main():
    parser = argparse.ArgumentParser(description="Разметка аномалий в телеметрии одного датчика.")
    parser.add_argument("input", type=Path, help="Файл CSV или TXT с заголовком.")
    parser.add_argument("-o", "--output", type=Path, required=True, help="CSV с бинарными флагами.")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()

    try:
        if args.output.resolve() in (args.input.resolve(), args.model.resolve()):
            raise ValueError("Для флагов укажите отдельный выходной файл.")
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        telemetry = read_telemetry(args.input)
        state = torch.load(args.model, map_location="cpu", weights_only=True)
        model = make_model()
        model.load_state_dict(state["weights"])
        errors, _ = forecast_errors(telemetry.time, telemetry.value, model.eval())
        scores = anomaly_scores(
            telemetry.value, errors / gap_scale(telemetry.time), state["q1"], state["q3"], state["threshold"],
        )
        flags = flags_in_input_order(telemetry, scores)
        save_flags(args.output, flags)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Ошибка: {error}\n")
    print(f"Измерений: {len(flags)}, помечено: {flags.sum()}. Файл: {args.output}")


if __name__ == "__main__":
    main()
