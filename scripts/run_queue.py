"""Experiment queue for Google Colab: train + evaluate ALL experiments with auto-resume.

Why: Colab sessions disconnect. Re-running the same cell after a reconnect must continue where
it stopped, not start over. For every job this script
  1. skips training if `<ckpt_root>/<name>/run_summary.json` says the run is completed,
  2. otherwise resumes from `latest.pt` if it exists, or starts a fresh run,
  3. evaluates `best.pt` on the requested test sets (skipping JSON reports that already exist).
Eval-only jobs (Exp 4 zero-shot, Exp 5 latency) reuse checkpoints of other runs.

Presets (from the repository root):
  python scripts/run_queue.py --preset exp1a      # PlainCNN vs ResNet-local, depths 10/18/50
  python scripts/run_queue.py --preset exp1b      # DnCNN vs ResNetDenoiser, depths 10/18/50
  python scripts/run_queue.py --preset exp2       # 5 blind models: Plain/DnCNN/ResNet-18, ResUNet, NAFNet
  python scripts/run_queue.py --preset exp3       # loss ablation on ResNet-18 (MSE run = exp1b)
  python scripts/run_queue.py --preset exp4       # SIDD: zero-shot eval + fine-tuning of the 5 Exp 2 models
  python scripts/run_queue.py --preset exp5       # latency/GMACs of all Exp 2/4 models in ONE session
  python scripts/run_queue.py --preset exp1_seeds --seeds 43 44   # optional extra seeds
  python scripts/run_queue.py --preset bm3d --parallel 4          # BM3D (CPU; can run in background)

  # Everything, split into two independent "lanes" of roughly equal GPU cost that may run in
  # two Colab sessions at once (Exp 1 dominates the cost, so its deepest DnCNN run moves to lane A):
  python scripts/run_queue.py --preset lane_a     # exp1a + exp1_dncnn50
  python scripts/run_queue.py --preset lane_b     # exp2 -> exp4 -> exp5 -> exp3 -> rest of exp1b
  python scripts/run_queue.py --preset all        # everything in one session, priority order

Options: `--depths 10 18`, `--only plain50`, `--train-extra "--epochs 30"`, `--dry-run`,
`--summarize` (writes results/exp1_summary.csv).
"""

from __future__ import annotations

import argparse
import csv
import json
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DRIVE_ROOT = Path("/content/drive/MyDrive/resnet-image-denoising")
# Small / medium / large. Depth 34 was dropped to save ~20% of the total GPU time: Exp 1 is
# ~70% of the whole plan and its cost grows linearly with depth.
DEFAULT_DEPTHS: tuple[int, ...] = (10, 18, 50)
DEFAULT_SEED = 42
SIDD_TRAIN = "SIDD_Small/train"
SIDD_VAL = "SIDD_Small/val"

# Short architecture keys -> train.py model arguments
ARCHS: dict[str, list[str]] = {
    "plain": ["--model", "plain_cnn"],
    "resnetlocal": ["--model", "resnet_denoiser", "--no-global-residual"],
    "dncnn": ["--model", "dncnn"],
    "resnet": ["--model", "resnet_denoiser"],
    "resunet": ["--model", "res_unet"],
    "nafnet": ["--model", "nafnet_lite"],
}

# Exp 2 blind models: run-name key -> model args (depth only matters for the CNN family).
EXP2_MODELS: dict[str, list[str]] = {
    "plain18": ARCHS["plain"] + ["--depth", "18"],
    "dncnn18": ARCHS["dncnn"] + ["--depth", "18"],
    "resnet18": ARCHS["resnet"] + ["--depth", "18"],
    "resunet": ARCHS["resunet"],
    "nafnet": ARCHS["nafnet"],
}


@dataclass
class EvalSpec:
    dataset: str  # folder relative to data_root, e.g. "CBSD68" or "SIDD_Small/val"
    sigma: Optional[float] = 25.0  # None -> paired real noise
    extra: list[str] = field(default_factory=list)


@dataclass
class Job:
    name: str
    train_args: Optional[list[str]]  # None -> eval-only job
    evals: list[EvalSpec] = field(default_factory=list)
    train_dir: str = "DIV2K/train"  # relative to data_root
    val_dir: str = "DIV2K/val"
    checkpoint_from: Optional[str] = None  # eval-only: use best.pt of this run
    # Which weights to test. "latest" (= final epoch) is used when the validation set is also the
    # test set (SIDD), so that checkpoint selection never looks at the test images.
    eval_weights: str = "best.pt"


def _seed_suffix(seed: int) -> str:
    return "" if seed == DEFAULT_SEED else f"_seed{seed}"


def _synthetic_evals(datasets: tuple[str, ...], sigmas: tuple[float, ...]) -> list[EvalSpec]:
    return [EvalSpec(dataset, sigma) for dataset in datasets for sigma in sigmas]


def _exp1_jobs(archs: list[str], depths: list[int], seeds: list[int]) -> list[Job]:
    evals = _synthetic_evals(("CBSD68", "Kodak24"), (25.0,))
    jobs: list[Job] = []
    for seed in seeds:
        for depth in depths:
            for arch in archs:
                args = ARCHS[arch] + [
                    "--depth", str(depth),
                    "--noise-mode", "fixed", "--sigma", "25",
                    "--loss", "mse",
                    "--log-grad-norms",
                    "--seed", str(seed),
                ]
                jobs.append(Job(f"exp1_{arch}{depth}_s25{_seed_suffix(seed)}", args, evals))
    return jobs


def build_jobs(preset: str, depths: list[int], seeds: list[int]) -> list[Job]:
    """Return the list of jobs for a preset (composite presets concatenate in priority order)."""
    if preset in ("lane_a", "lane_b"):
        # Balance GPU cost (~ proportional to depth): lane A gets Exp 1a plus the deepest DnCNN run,
        # lane B gets Exp 2/4/5/3 plus the remaining Exp 1b runs. No job appears in both lanes.
        deepest = max(depths)
        exp1b = build_jobs("exp1b", depths, seeds)
        moved = [job for job in exp1b if job.name.startswith(f"exp1_dncnn{deepest}_")]
        if preset == "lane_a":
            return build_jobs("exp1a", depths, seeds) + moved
        return [
            job
            for sub in ("exp2", "exp4", "exp5", "exp3")
            for job in build_jobs(sub, depths, seeds)
        ] + [job for job in exp1b if job not in moved]
    if preset == "all":
        # Exp 1a first (core thesis), then the Exp 2 models that Exp 4/5 depend on.
        return [
            job
            for sub in ("exp1a", "exp2", "exp4", "exp1b", "exp3", "exp5")
            for job in build_jobs(sub, depths, seeds)
        ]

    if preset == "exp1a":
        return _exp1_jobs(["plain", "resnetlocal"], depths, seeds)
    if preset == "exp1b":
        return _exp1_jobs(["dncnn", "resnet"], depths, seeds)
    if preset == "exp1_seeds":
        extra_seeds = [s for s in seeds if s != DEFAULT_SEED] or [43, 44]
        deep = [max(depths)]
        return _exp1_jobs(["plain", "resnetlocal"], deep, extra_seeds)

    if preset == "exp2":
        # Same loss (MSE) for every architecture so that Exp 2 compares architectures only.
        evals = _synthetic_evals(("CBSD68", "Kodak24", "Urban100"), (15.0, 25.0, 50.0))
        return [
            Job(
                f"exp2_{key}_blind",
                model_args + ["--noise-mode", "blind", "--sigma-min", "5", "--sigma-max", "55", "--loss", "mse"],
                evals,
            )
            for key, model_args in EXP2_MODELS.items()
        ]

    if preset == "exp4":
        sidd_eval = [EvalSpec(SIDD_VAL, None)]
        jobs: list[Job] = []
        # (a) Zero-shot: models trained on synthetic AWGN, evaluated on real smartphone noise.
        for key in EXP2_MODELS:
            jobs.append(
                Job(
                    f"exp4_zeroshot_{key}",
                    None,
                    sidd_eval,
                    checkpoint_from=f"exp2_{key}_blind",
                )
            )
        # (b) Fine-tuning on SIDD-train starting from the DIV2K blind weights.
        for key, model_args in EXP2_MODELS.items():
            args = model_args + [
                "--noise-mode", "paired",
                "--loss", "mse",
                "--lr", "2e-4",
                "--epochs", "30",
                "--patches-per-image", "1",  # SIDD train is pre-tiled into thousands of 512px tiles
                "--val-crop-size", "0",
                "--val-max-images", "0",
                "--pretrained-weights", f"{{ckpt_root}}/exp2_{key}_blind/best.pt",
            ]
            jobs.append(
                Job(
                    f"exp4_finetune_{key}",
                    args,
                    sidd_eval,
                    train_dir=SIDD_TRAIN,
                    val_dir=SIDD_VAL,  # monitoring only: the final weights are tested (no selection)
                    eval_weights="latest.pt",
                )
            )
        return jobs

    if preset == "exp3":
        evals = _synthetic_evals(("CBSD68", "Kodak24"), (25.0,))
        jobs = []
        for loss_args, tag in (
            (["--loss", "charbonnier"], "charbonnier"),
            (["--loss", "l1_ssim", "--ssim-weight", "0.1"], "l1ssim"),
        ):
            args = ARCHS["resnet"] + ["--depth", "18", "--noise-mode", "fixed", "--sigma", "25"] + loss_args
            jobs.append(Job(f"exp3_resnet18_{tag}", args, evals))
        print("[exp3] The MSE variant is `exp1_resnet18_s25` from preset exp1b (same setting).")
        return jobs

    if preset == "exp5":
        # Latency must be measured on the same GPU for all models: re-profile them in one session.
        spec = EvalSpec("CBSD68", 25.0, extra=["--no-lpips"])
        return [
            Job(f"exp5_{key}", None, [spec], checkpoint_from=f"exp2_{key}_blind")
            for key in EXP2_MODELS
        ]

    raise ValueError(f"Unknown preset '{preset}'.")


def _run(cmd: list[str], dry_run: bool) -> int:
    print("\n$ " + " ".join(shlex.quote(c) for c in cmd), flush=True)
    if dry_run:
        return 0
    return subprocess.run(cmd, cwd=PROJECT_ROOT, check=False).returncode


def _read_json(path: Path) -> Optional[dict]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def _is_completed(run_dir: Path) -> bool:
    summary = _read_json(run_dir / "run_summary.json")
    return bool(summary and summary.get("completed") and not summary.get("diverged"))


def eval_output_path(results_root: Path, job_name: str, spec: EvalSpec) -> Path:
    sigma_tag = "paired" if spec.sigma is None else f"s{int(spec.sigma)}"
    dataset_tag = spec.dataset.replace("/", "-")
    return results_root / f"{job_name}__{dataset_tag}_{sigma_tag}.json"


def _eval_command(
    checkpoint: Optional[Path],
    spec: EvalSpec,
    data_root: Path,
    out_path: Path,
    extra: list[str],
    model: Optional[str] = None,
) -> list[str]:
    cmd = [sys.executable, "-m", "src.eval"]
    cmd += ["--checkpoint", str(checkpoint)] if checkpoint is not None else ["--model", str(model)]
    cmd += ["--dataset-dir", str(data_root / spec.dataset), "--output-json", str(out_path)]
    if spec.sigma is None:
        cmd += ["--noise-mode", "paired"]
    else:
        cmd += ["--noise-mode", "fixed", "--sigma", str(spec.sigma)]
    return cmd + spec.extra + extra


def run_jobs(jobs: list[Job], args: argparse.Namespace) -> None:
    ckpt_root: Path = args.ckpt_root
    results_root: Path = args.results_root
    data_root: Path = args.data_root
    train_extra = shlex.split(args.train_extra) if args.train_extra else []
    eval_extra = shlex.split(args.eval_extra) if args.eval_extra else []
    if not args.dry_run:
        results_root.mkdir(parents=True, exist_ok=True)

    print(f"[queue] {len(jobs)} job(s): " + ", ".join(job.name for job in jobs))
    failures: list[str] = []
    skipped: list[str] = []
    queue_start = time.time()

    for job_idx, job in enumerate(jobs, start=1):
        print(f"\n{'=' * 78}\n[queue] ({job_idx}/{len(jobs)}) {job.name}\n{'=' * 78}", flush=True)
        job_start = time.time()

        if job.checkpoint_from is not None:
            # Eval-only job that depends on another run.
            source_dir = ckpt_root / job.checkpoint_from
            if not _is_completed(source_dir) and not args.dry_run:
                print(f"[queue] Waiting for '{job.checkpoint_from}' (not completed yet) -> skipped.")
                skipped.append(job.name)
                continue
            best = source_dir / "best.pt"
        else:
            run_dir = ckpt_root / job.name
            best = run_dir / job.eval_weights
            summary = _read_json(run_dir / "run_summary.json")
            assert job.train_args is not None

            if summary is not None and summary.get("completed"):
                print(f"[queue] Training already completed (best val PSNR {summary.get('best_val_psnr')}).")
            elif args.skip_train:
                print("[queue] --skip-train: not training.")
            else:
                train_dir = data_root / job.train_dir
                val_dir = data_root / job.val_dir
                train_args = [a.replace("{ckpt_root}", str(ckpt_root)) for a in job.train_args]
                missing = [str(p) for p in (train_dir, val_dir) if not p.is_dir()]
                if "--pretrained-weights" in train_args:
                    weights = Path(train_args[train_args.index("--pretrained-weights") + 1])
                    if not _is_completed(weights.parent):
                        missing.append(f"completed run {weights.parent.name}")
                if missing and not args.dry_run:
                    print(f"[queue] Missing prerequisites {missing} -> skipped (run it later).")
                    skipped.append(job.name)
                    continue

                cmd = [
                    sys.executable, "train.py",
                    "--config", "configs/default.yaml",
                    "--experiment-name", job.name,
                    "--checkpoint-dir", str(ckpt_root),
                    "--train-dir", str(train_dir),
                    "--val-dir", str(val_dir),
                ] + train_args + train_extra
                latest = run_dir / "latest.pt"
                if latest.is_file():
                    print(f"[queue] Resuming from {latest}")
                    if "--pretrained-weights" in cmd:  # resume supersedes the initial weights
                        idx = cmd.index("--pretrained-weights")
                        del cmd[idx : idx + 2]
                    cmd += ["--resume", str(latest)]
                if _run(cmd, args.dry_run) != 0:
                    print(f"[queue] !!! Training failed for {job.name}; continuing with the next job.")
                    failures.append(f"train:{job.name}")
                    continue
                summary = _read_json(run_dir / "run_summary.json")

            if summary is not None and summary.get("diverged"):
                print(f"[queue] {job.name} diverged -> skipping evaluation (report it as a result).")
                continue

        for spec in job.evals:
            out_path = eval_output_path(results_root, job.name, spec)
            if out_path.is_file():
                print(f"[queue] Eval exists: {out_path.name}")
                continue
            if not (data_root / spec.dataset).is_dir() and not args.dry_run:
                print(f"[queue] Missing dataset {data_root / spec.dataset} -> eval skipped.")
                skipped.append(out_path.name)
                continue
            if not best.is_file() and not args.dry_run:
                print(f"[queue] !!! Missing {best}; cannot evaluate.")
                failures.append(f"eval:{job.name}")
                break
            if _run(_eval_command(best, spec, data_root, out_path, eval_extra), args.dry_run) != 0:
                failures.append(f"eval:{out_path.name}")

        print(f"[queue] {job.name} done in {(time.time() - job_start) / 60:.1f} min "
              f"(queue elapsed {(time.time() - queue_start) / 60:.1f} min)")

    print(f"\n[queue] Finished in {(time.time() - queue_start) / 60:.1f} min.")
    print(f"[queue] Failures: {failures if failures else 'none'}")
    print(f"[queue] Skipped (prerequisites missing, re-run later): {skipped if skipped else 'none'}")


def run_bm3d(args: argparse.Namespace) -> None:
    """BM3D is CPU-only and slow: run several evaluations in parallel processes.

    It needs no GPU, so in Colab it can run in the background of a GPU session
    (`nohup ... &`) while the networks train, using otherwise idle CPU cores.
    """
    specs = _synthetic_evals(("CBSD68", "Kodak24", "Urban100"), (15.0, 25.0, 50.0))
    if (args.data_root / SIDD_VAL).is_dir():
        specs.append(EvalSpec(SIDD_VAL, None))  # sigma estimated per image (wavelet MAD)
    else:
        print(f"[bm3d] {args.data_root / SIDD_VAL} not found: SIDD evaluation skipped for now.")
    eval_extra = shlex.split(args.eval_extra) if args.eval_extra else []
    if not args.dry_run:
        args.results_root.mkdir(parents=True, exist_ok=True)

    commands: list[list[str]] = []
    for spec in specs:
        out_path = eval_output_path(args.results_root, "bm3d", spec)
        if out_path.is_file():
            print(f"[bm3d] exists: {out_path.name}")
            continue
        if not (args.data_root / spec.dataset).is_dir():
            print(f"[bm3d] missing dataset {spec.dataset}: skipped.")
            continue
        # Measure the (very slow) 1080p CPU latency only once, for CBSD68 sigma=25.
        extra = ["--no-lpips"] if args.bm3d_no_lpips else []
        if not (spec.dataset == "CBSD68" and spec.sigma == 25.0):
            extra.append("--skip-latency")
        commands.append(
            _eval_command(None, spec, args.data_root, out_path, extra + eval_extra, model="bm3d")
            + ["--num-workers", "0", "--device", "cpu"]
        )

    # Small datasets first so that complete tables appear early.
    commands.sort(key=lambda cmd: "Urban100" in " ".join(cmd))
    print(f"[bm3d] {len(commands)} evaluation(s), {args.parallel} in parallel.")
    with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as pool:
        codes = list(pool.map(lambda c: _run(c, args.dry_run), commands))
    print(f"[bm3d] Finished. Non-zero exit codes: {[c for c in codes if c != 0] or 'none'}")


def summarize(args: argparse.Namespace) -> None:
    """Collect Exp 1 run summaries + test PSNR into one CSV (degradation table / plots)."""
    rows: list[dict] = []
    for run_dir in sorted(args.ckpt_root.glob("exp1_*")):
        summary = _read_json(run_dir / "run_summary.json") or {}
        history = _read_json(run_dir / "training_history.json") or []
        train_losses = [r["train_loss"] for r in history if r.get("train_loss") is not None]
        row = {
            "run": run_dir.name,
            "model": summary.get("model_name"),
            "depth": (summary.get("model_kwargs") or {}).get("depth"),
            "global_residual": (summary.get("model_kwargs") or {}).get("global_residual"),
            "params_M": summary.get("params_millions"),
            "completed": summary.get("completed", False),
            "diverged": summary.get("diverged", False),
            "epochs_logged": len(history),
            "final_train_loss": train_losses[-1] if train_losses else None,
            "min_train_loss": min(train_losses) if train_losses else None,
            "best_val_psnr": summary.get("best_val_psnr"),
            "train_time_min": round(summary.get("total_train_time_sec", 0) / 60, 1) if summary else None,
        }
        for dataset in ("CBSD68", "Kodak24"):
            report = _read_json(args.results_root / f"{run_dir.name}__{dataset}_s25.json")
            row[f"{dataset}_psnr"] = report["summary"]["psnr_db"] if report else None
            row[f"{dataset}_ssim"] = report["summary"]["ssim"] if report else None
        rows.append(row)

    if not rows:
        print(f"[summarize] No exp1_* runs found under {args.ckpt_root}")
        return
    out_path = args.results_root / "exp1_summary.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(
            f"{row['run']:<32} train_loss={row['final_train_loss']} "
            f"val={row['best_val_psnr']} CBSD68={row['CBSD68_psnr']}"
        )
    print(f"[summarize] Wrote {out_path}")


def status(args: argparse.Namespace) -> None:
    """Print which jobs of the `all` plan are done / in progress / not started."""
    jobs = build_jobs("all", args.depths, args.seeds)
    done = in_progress = todo = 0
    for job in jobs:
        missing_evals = sum(
            not eval_output_path(args.results_root, job.name, spec).is_file() for spec in job.evals
        )
        if job.checkpoint_from is not None:
            state = "done" if missing_evals == 0 else "todo"
        else:
            run_dir = args.ckpt_root / job.name
            history = _read_json(run_dir / "training_history.json") or []
            summary = _read_json(run_dir / "run_summary.json")
            if summary is not None and summary.get("diverged"):
                state = "done (diverged)"
            elif summary is not None:
                # Trained, but a disconnect may have interrupted the evaluations that follow.
                state = "done" if missing_evals == 0 else f"in progress (trained, {missing_evals} eval(s) left)"
            elif (run_dir / "latest.pt").is_file():
                state = f"in progress (epoch {len(history)})"
            else:
                state = "todo"
        done += state.startswith("done")
        todo += state == "todo"
        in_progress += state.startswith("in progress")
        print(f"  {job.name:<34} {state}")
    print(f"[status] done={done} in_progress={in_progress} todo={todo} (of {len(jobs)})")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run experiment queues with auto-resume and auto-eval.")
    parser.add_argument(
        "--preset",
        choices=[
            "exp1a", "exp1b", "exp1_seeds", "exp2", "exp3", "exp4", "exp5",
            "lane_a", "lane_b", "all", "bm3d",
        ],
        default=None,
    )
    parser.add_argument("--depths", type=int, nargs="+", default=list(DEFAULT_DEPTHS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[DEFAULT_SEED])
    parser.add_argument("--only", type=str, default=None, help="Run only jobs whose name contains this.")
    parser.add_argument("--ckpt-root", type=Path, default=DRIVE_ROOT / "checkpoints")
    parser.add_argument("--results-root", type=Path, default=DRIVE_ROOT / "results")
    parser.add_argument("--data-root", type=Path, default=Path("/content/data"))
    parser.add_argument("--train-extra", type=str, default="", help='e.g. "--compile --epochs 30"')
    parser.add_argument("--eval-extra", type=str, default="", help='e.g. "--no-lpips"')
    parser.add_argument("--skip-train", action="store_true", help="Only run missing evaluations.")
    parser.add_argument("--parallel", type=int, default=4, help="Parallel BM3D processes.")
    parser.add_argument("--bm3d-no-lpips", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summarize", action="store_true", help="Write results/exp1_summary.csv.")
    parser.add_argument("--status", action="store_true", help="Show progress of the full plan.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.summarize:
        summarize(args)
        return
    if args.status:
        status(args)
        return
    if args.preset is None:
        raise SystemExit("Specify --preset (or --summarize / --status).")
    if args.preset == "bm3d":
        run_bm3d(args)
        return
    jobs = build_jobs(args.preset, args.depths, args.seeds)
    if args.only:
        jobs = [job for job in jobs if args.only in job.name]
    run_jobs(jobs, args)


if __name__ == "__main__":
    main()
