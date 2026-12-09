"""Reproducible multi-seed CUDA validation for the DYN-4A temporal-memory pilot.

This orchestrator runs the existing training worker in separate child processes so
CUDA memory is released between seeds. It never loads a language model.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


SEEDS = (17, 29, 43)
PROTOCOL = {
    "steps": 900,
    "batch_size": 64,
    "num_symbols": 4,
    "num_pairs": 2,
    "max_delay_steps": 4,
    "learning_rate": 0.001,
    "evaluation_batches": 16,
    "device": "cuda",
}


def emit(
    message: str,
    *,
    progress: int | None = None,
    total: int | None = None,
    phase: str | None = None,
) -> None:
    payload: dict[str, Any] = {"message": message}
    if progress is not None:
        payload["progress"] = progress
    if total is not None:
        payload["total"] = total
    if phase is not None:
        payload["phase"] = phase
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def cuda_preflight() -> dict[str, Any]:
    """Fail closed unless the supported Workbench CUDA runtime is actually usable."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": None,
        "cuda_version": None,
        "cuda_available": False,
        "gpu": None,
        "vram_mib": None,
        "cuda_test": "not_run",
    }
    errors: list[str] = []
    if sys.version_info[:2] != (3, 11):
        errors.append(f"Ожидался Python 3.11.x, найден {info['python']}.")

    try:
        import torch
    except Exception as exc:
        raise RuntimeError(f"Не удалось импортировать PyTorch: {type(exc).__name__}: {exc}") from exc

    info["torch"] = torch.__version__
    info["cuda_version"] = torch.version.cuda
    info["cuda_available"] = bool(torch.cuda.is_available())

    if not str(torch.__version__).startswith("2.11.0"):
        errors.append(f"Ожидался PyTorch 2.11.0, найден {torch.__version__}.")
    if torch.version.cuda != "12.8":
        errors.append(f"Ожидалась CUDA 12.8, найдена {torch.version.cuda}.")
    if not torch.cuda.is_available():
        errors.append("PyTorch не видит доступную CUDA.")

    if torch.cuda.is_available():
        try:
            properties = torch.cuda.get_device_properties(0)
            info["gpu"] = properties.name
            info["vram_mib"] = int(properties.total_memory // (1024 * 1024))
            if "RTX 4060" not in properties.name:
                errors.append(f"Ожидалась NVIDIA RTX 4060, обнаружена {properties.name}.")
            sample = torch.ones((64, 64), device="cuda")
            _ = sample @ sample
            torch.cuda.synchronize()
            info["cuda_test"] = "ok"
        except Exception as exc:
            errors.append(f"Контрольная операция CUDA завершилась ошибкой: {exc}")

    if errors:
        info["errors"] = errors
        raise RuntimeError("Проверка ML Engine не пройдена: " + " ".join(errors))
    return info


def validate_seed_outputs(
    seed: int,
    training: dict[str, Any],
    evaluation_only: dict[str, Any],
) -> dict[str, Any]:
    """Validate protocol identity and exact checkpoint round-trip for one seed."""
    if training.get("seed") != seed or evaluation_only.get("seed") != seed:
        raise ValueError(f"Seed {seed}: в результатах указана другая seed.")
    if training.get("device") != "cuda" or evaluation_only.get("device") != "cuda":
        raise ValueError(f"Seed {seed}: обучение и replay должны выполняться на CUDA.")

    for key in ("steps", "batch_size", "num_symbols", "num_pairs", "max_delay_steps"):
        expected = PROTOCOL[key]
        if training.get(key) != expected:
            raise ValueError(
                f"Seed {seed}: параметр {key}={training.get(key)!r}, ожидалось {expected!r}."
            )
    if evaluation_only.get("batch_size") != PROTOCOL["batch_size"]:
        raise ValueError(f"Seed {seed}: batch size при checkpoint replay не совпадает.")
    if evaluation_only.get("evaluation_batches") != PROTOCOL["evaluation_batches"]:
        raise ValueError(f"Seed {seed}: число evaluation batches при replay не совпадает.")

    if evaluation_only.get("mode") != "evaluation_only":
        raise ValueError(f"Seed {seed}: повторная загрузка не прошла в evaluation-only режиме.")
    training_evaluation = training.get("evaluation")
    reloaded_evaluation = evaluation_only.get("evaluation")
    if not isinstance(training_evaluation, dict) or not isinstance(reloaded_evaluation, dict):
        raise ValueError(f"Seed {seed}: в JSON отсутствуют evaluation metrics.")
    if training_evaluation != reloaded_evaluation:
        raise ValueError(f"Seed {seed}: checkpoint round-trip не совпал точно.")

    return {
        "seed": seed,
        "device": "cuda",
        "elapsed_seconds": training.get("elapsed_seconds"),
        "checkpoint_round_trip_exact": True,
        "evaluation": training_evaluation,
    }


def build_validation_summary(
    preflight: dict[str, Any],
    seed_results: list[dict[str, Any]],
    failure: str | None = None,
) -> dict[str, Any]:
    completed_seeds = [item.get("seed") for item in seed_results]
    all_seeds_completed = completed_seeds == list(SEEDS)
    return {
        "experiment": "DYN-4A CUDA multi-seed reproducibility validation",
        "status": "failed" if failure else (
            "completed_for_review" if all_seeds_completed else "partial"
        ),
        "gate_status": "OPEN — human review required",
        "gate_note": (
            "Автоматизация проверяет воспроизводимость и точность checkpoint reload, "
            "но не объявляет DYN-4A пройденным автоматически."
        ),
        "protocol": {**PROTOCOL, "seeds": list(SEEDS)},
        "preflight": preflight,
        "seeds_completed": completed_seeds,
        "seeds": seed_results,
        "all_checkpoint_round_trips_exact": (
            all_seeds_completed
            and all(item.get("checkpoint_round_trip_exact") for item in seed_results)
        ),
        "failure": failure,
    }


def write_markdown_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# DYN-4A CUDA multi-seed validation",
        "",
        f"- Status: {summary['status']}",
        f"- Gate: {summary['gate_status']}",
        f"- GPU: {summary.get('preflight', {}).get('gpu', 'unknown')}",
        f"- Seeds completed: {summary['seeds_completed']} / {list(SEEDS)}",
        f"- Exact checkpoint round-trip for all seeds: "
        f"{summary['all_checkpoint_round_trips_exact']}",
        "",
        "This report contains synthetic associative-memory results. It is not a language, "
        "autonomous-goal, or consciousness test.",
        "",
        "| Seed | Delay | Mode | Updated key | Unchanged key | Old-value rate | Overall |",
        "|---:|---:|---|---:|---:|---:|---:|",
    ]
    modes = (
        "internal",
        "frozen",
        "no_drive",
        "shuffled_goal",
        "shuffled_state",
        "random_state",
        "reset",
        "stale_old_value",
    )
    def pct(metrics: dict[str, Any], key: str) -> str:
        value = metrics.get(key)
        return f"{100 * float(value):.1f}%" if value is not None else "—"

    for seed_result in summary["seeds"]:
        evaluation = seed_result.get("evaluation", {})
        for delay in ("delay_1", "delay_4"):
            delay_data = evaluation.get(delay, {})
            for mode in modes:
                metrics = delay_data.get(mode, {})
                if not metrics:
                    continue
                lines.append(
                    f"| {seed_result['seed']} | {delay.removeprefix('delay_')} | {mode} "
                    f"| {pct(metrics, 'updated_key_accuracy')} "
                    f"| {pct(metrics, 'unchanged_key_accuracy')} "
                    f"| {pct(metrics, 'updated_key_old_value_rate')} "
                    f"| {pct(metrics, 'overall_accuracy')} |"
                )
    if summary.get("failure"):
        lines.extend(["", "## Failure", "", str(summary["failure"])])
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "The automation does not set the DYN-4A gate to passed. Review multi-seed "
            "consistency, internal-drive controls, unchanged-key retention, and the "
            "existing distractor limitations before deciding whether to proceed.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def hidden_process_options() -> dict[str, Any]:
    if os.name != "nt":
        return {}
    startup_info = subprocess.STARTUPINFO()
    startup_info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup_info.wShowWindow = subprocess.SW_HIDE
    return {
        "startupinfo": startup_info,
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
    }


def run_child(command: list[str], log_path: Path, seed: int, stage: str) -> None:
    try:
        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
            check=False,
            **hidden_process_options(),
        )
        output = completed.stdout or ""
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or ""
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        log_path.write_text(str(output), encoding="utf-8")
        raise RuntimeError(f"Seed {seed}: превышен лимит времени на этапе {stage}.") from exc

    log_path.write_text(output, encoding="utf-8")
    if completed.returncode != 0:
        tail = "\n".join(output.splitlines()[-35:])
        raise RuntimeError(
            f"Seed {seed}: этап {stage} завершился с кодом {completed.returncode}.\n{tail}"
        )


def run_validation(output: Path) -> int:
    output.mkdir(parents=True, exist_ok=True)
    runner = Path(__file__).with_name("train_temporal_memory_conflicts.py")
    seed_results: list[dict[str, Any]] = []
    preflight: dict[str, Any] = {}

    try:
        emit("Проверяю Python, PyTorch, CUDA и RTX 4060…", progress=0, total=6, phase="preflight")
        if not runner.is_file():
            raise FileNotFoundError(f"Не найден DYN runner: {runner}")
        preflight = cuda_preflight()
        (output / "preflight.json").write_text(
            json.dumps(preflight, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        emit(
            f"GPU готова: {preflight['gpu']} · PyTorch {preflight['torch']} · CUDA {preflight['cuda_version']}.",
            phase="preflight",
        )

        for index, seed in enumerate(SEEDS):
            seed_dir = output / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            checkpoint = seed_dir / f"dyn4a_seed{seed}.pt"
            training_path = seed_dir / "summary.json"
            evaluation_path = seed_dir / "evaluation_only.json"

            train_command = [
                sys.executable,
                str(runner),
                "--steps", str(PROTOCOL["steps"]),
                "--batch-size", str(PROTOCOL["batch_size"]),
                "--num-symbols", str(PROTOCOL["num_symbols"]),
                "--num-pairs", str(PROTOCOL["num_pairs"]),
                "--max-delay-steps", str(PROTOCOL["max_delay_steps"]),
                "--seed", str(seed),
                "--device", "cuda",
                "--learning-rate", str(PROTOCOL["learning_rate"]),
                "--evaluation-batches", str(PROTOCOL["evaluation_batches"]),
                "--checkpoint-output", str(checkpoint),
                "--output", str(training_path),
            ]
            train_progress = index * 2 + 1
            emit(
                f"DYN-4A: seed {seed} — обучение ({index + 1}/{len(SEEDS)}).",
                progress=train_progress,
                total=6,
                phase="training",
            )
            run_child(train_command, seed_dir / "training.log", seed, "обучение")
            if not checkpoint.is_file() or not training_path.is_file():
                raise RuntimeError(f"Seed {seed}: training worker не создал checkpoint или summary.")
            training = json.loads(training_path.read_text(encoding="utf-8"))

            replay_command = [
                sys.executable,
                str(runner),
                "--checkpoint", str(checkpoint),
                "--device", "cuda",
                "--batch-size", str(PROTOCOL["batch_size"]),
                "--evaluation-batches", str(PROTOCOL["evaluation_batches"]),
                "--output", str(evaluation_path),
            ]
            emit(
                f"DYN-4A: seed {seed} — проверка checkpoint ({index + 1}/{len(SEEDS)}).",
                progress=train_progress,
                total=6,
                phase="checkpoint",
            )
            run_child(replay_command, seed_dir / "evaluation_only.log", seed, "checkpoint replay")
            if not evaluation_path.is_file():
                raise RuntimeError(f"Seed {seed}: evaluation-only worker не создал JSON.")
            evaluation_only = json.loads(evaluation_path.read_text(encoding="utf-8"))
            seed_result = validate_seed_outputs(seed, training, evaluation_only)
            seed_results.append(seed_result)
            emit(
                f"DYN-4A: seed {seed} завершён; checkpoint round-trip совпал точно.",
                progress=(index + 1) * 2,
                total=6,
                phase="checkpoint",
            )

        summary = build_validation_summary(preflight, seed_results)
        (output / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        write_markdown_report(output / "validation_report.md", summary)
        emit(
            "Все три seed завершены. Результаты готовы к научной оценке; gate автоматически не закрывается.",
            progress=6,
            total=6,
            phase="completed",
        )
        return 0

    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
        summary = build_validation_summary(preflight, seed_results, failure=failure)
        (output / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        write_markdown_report(output / "validation_report.md", summary)
        emit(f"ОШИБКА DYN-4A: {failure}", phase="failed")
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="Local output directory for this validation.")
    args = parser.parse_args()
    return run_validation(Path(args.output))


if __name__ == "__main__":
    raise SystemExit(main())
