"""Experiment queue for Google Colab: train + evaluate whole experiments with auto-resume.

Why: Colab sessions disconnect. Re-running the same cell after a reconnect must continue where
it stopped, not start over. For every job this script
  1. skips training if `<ckpt_root>/<name>/run_summary.json` says the run is completed,
  2. otherwise resumes from `latest.pt` if it exists, or starts a fresh run,
  3. evaluates `best.pt` on the requested test sets (skipping JSON reports that already exist).

Usage (from the repository root):
  python scripts/run_queue.py --preset exp1a                 # PlainCNN vs ResNet-local (He et al. setting)
  python scripts/run_queue.py --preset exp1b                 # DnCNN vs ResNet (with global residual)
  python scripts/run_queue.py --preset exp1a --depths 10 18  # subset of depths
  python scripts/run_queue.py --preset exp1_seeds --seeds 43 44
  python scripts/run_queue.py --preset exp2_m1               # blind PlainCNN / DnCNN / ResNet (depth 18)
  python scripts/run_queue.py --preset exp3                  # loss ablation (MSE run comes from exp1b)
  python scripts/run_queue.py --preset bm3d --parallel 6     # BM3D baseline (run on a CPU runtime!)
  python scripts/run_queue.py --preset exp1a --dry-run       # only print the commands
  python scripts/run_queue.py --summarize                    # write results/exp1_summary.csv

Extra arguments for every train.py call can be passed with `--train-extra "--compile --epochs 30"`.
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
DEFAULT_DEPTHS: tuple[int, ...] = (10, 18, 34, 50)
DEFAULT_SEED = 42

# Short architecture keys -> train.py arguments
ARCHS: dict[str, list[str]] = {
    "plain": ["--model", "plain_cnn"],
    "resnetlocal": ["--model", "resnet_denoiser", "--no-global-residual"],
    "dncnn": ["--model", "dncnn"],
    "resnet": ["--model", "resnet_denoiser"],
}


@dataclass
class EvalSpec:
    dataset: str  # folder name under data_root, e.g. "CBSD68"
    sigma: Optional[float] = 25.0  # None -> paired real noise


@dataclass
class Job:
    name: str
    train_args: list[str]
    evals: list[EvalSpec] = field(default_factory=list)


def _seed_suffix(seed: int) -> str:
    return "" if seed == DEFAULT_SEED else f"_seed{seed}"


def build_jobs(preset: str, depths: list[int], seeds: list[int]) -> list[Job]:
    """Return the list of training jobs for a preset."""
    exp1_evals = [EvalSpec("CBSD68", 25.0), EvalSpec("Kodak24", 25.0)]
    full_evals = [
        EvalSpec(dataset, sigma)
        for dataset in ("CBSD68", "Kodak24", "Urban100")
        for sigma in (15.0, 25.0, 50.0)
    ]
    jobs: list[Job] = []

    def exp1_jobs(archs: list[str], job_depths: list[int], job_seeds: list[int]) -> None:
        for seed in job_seeds:
            for depth in job_depths:
                for arch in archs:
                    name = f"exp1_{arch}{depth}_s25{_seed_suffix(seed)}"
                    args = ARCHS[arch] + [
                        "--depth", str(depth),
                        "--noise-mode", "fixed", "--sigma", "25",
                        "--loss", "mse",
                        "--log-grad-norms",
                        "--seed", str(seed),
                    ]
                    jobs.append(Job(name, args, exp1_evals))

    if preset == "exp1a":
        exp1_jobs(["plain", "resnetlocal"], depths, seeds)
    elif preset == "exp1b":
        exp1_jobs(["dncnn", "resnet"], depths, seeds)
    elif preset == "exp1_seeds":
        extra_seeds = [s for s in seeds if s != DEFAULT_SEED] or [43, 44]
        deep = [d for d in depths if d >= 34] or list(depths)
        exp1_jobs(["plain", "resnetlocal"], deep, extra_seeds)
    elif preset == "exp2_m1":
        for arch, model_args in (
            ("plain", ARCHS["plain"]),
            ("dncnn", ARCHS["dncnn"]),
            ("resnet", ARCHS["resnet"]),
        ):
            name = f"exp2_{arch}18_blind"
            args = model_args + [
                "--depth", "18",
                "--noise-mode", "blind", "--sigma-min", "5", "--sigma-max", "55",
                "--loss", "mse",
            ]
            jobs.append(Job(name, args, full_evals))
    elif preset == "exp3":
        for loss_args, tag in (
            (["--loss", "charbonnier"], "charbonnier"),
            (["--loss", "l1_ssim", "--ssim-weight", "0.1"], "l1ssim"),
        ):
            name = f"exp3_resnet18_{tag}"
            args = ARCHS["resnet"] + ["--depth", "18", "--noise-mode", "fixed", "--sigma", "25"] + loss_args
            jobs.append(Job(name, args, exp1_evals))
        print("[exp3] The MSE variant is `exp1_resnet18_s25` from preset exp1b (same setting).")
    else:
        raise ValueError(f"Unknown preset '{preset}'.")
    return jobs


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


def _eval_output_path(results_root: Path, job_name: str, spec: EvalSpec) -> Path:
    sigma_tag = "paired" if spec.sigma is None else f"s{int(spec.sigma)}"
    return results_root / f"{job_name}__{spec.dataset}_{sigma_tag}.json"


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
    return cmd + extra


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
    queue_start = time.time()

    for job_idx, job in enumerate(jobs, start=1):
        print(f"\n{'=' * 78}\n[queue] ({job_idx}/{len(jobs)}) {job.name}\n{'=' * 78}", flush=True)
        run_dir = ckpt_root / job.name
        summary = _read_json(run_dir / "run_summary.json")
        job_start = time.time()

        if summary is not None and summary.get("completed"):
            print(f"[queue] Training already completed (best val PSNR {summary.get('best_val_psnr')}).")
        elif args.skip_train:
            print("[queue] --skip-train: not training.")
        else:
            cmd = [
                sys.executable, "train.py",
                "--config", "configs/default.yaml",
                "--experiment-name", job.name,
                "--checkpoint-dir", str(ckpt_root),
                "--train-dir", str(data_root / "DIV2K" / "train"),
                "--val-dir", str(data_root / "DIV2K" / "val"),
            ] + job.train_args + train_extra
            latest = run_dir / "latest.pt"
            if latest.is_file():
                print(f"[queue] Resuming from {latest}")
                cmd += ["--resume", str(latest)]
            if _run(cmd, args.dry_run) != 0:
                print(f"[queue] !!! Training failed for {job.name}; continuing with the next job.")
                failures.append(f"train:{job.name}")
                continue
            summary = _read_json(run_dir / "run_summary.json")

        if summary is not None and summary.get("diverged"):
            print(f"[queue] {job.name} diverged -> skipping evaluation (report it as a result).")
            continue

        best = run_dir / "best.pt"
        for spec in job.evals:
            out_path = _eval_output_path(results_root, job.name, spec)
            if out_path.is_file():
                print(f"[queue] Eval exists: {out_path.name}")
                continue
            if not best.is_file() and not args.dry_run:
                print(f"[queue] !!! Missing {best}; cannot evaluate.")
                failures.append(f"eval:{job.name}")
                break
            if _run(_eval_command(best, spec, data_root, out_path, eval_extra), args.dry_run) != 0:
                failures.append(f"eval:{out_path.name}")

        print(f"[queue] {job.name} done in {(time.time() - job_start) / 60:.1f} min "
              f"(queue elapsed {(time.time() - queue_start) / 60:.1f} min)")

    print(f"\n[queue] Finished. Failures: {failures if failures else 'none'}")


def run_bm3d(args: argparse.Namespace) -> None:
    """BM3D is CPU-only and slow: run several evaluations in parallel processes."""
    specs = [
        EvalSpec(dataset, sigma)
        for dataset in ("CBSD68", "Kodak24", "Urban100")
        for sigma in (15.0, 25.0, 50.0)
    ]
    eval_extra = shlex.split(args.eval_extra) if args.eval_extra else []
    if not args.dry_run:
        args.results_root.mkdir(parents=True, exist_ok=True)

    commands: list[list[str]] = []
    for idx, spec in enumerate(specs):
        out_path = _eval_output_path(args.results_root, "bm3d", spec)
        if out_path.is_file():
            print(f"[bm3d] exists: {out_path.name}")
            continue
        # Measure the (very slow) 1080p CPU latency only once, for CBSD68 sigma=25.
        extra = ["--no-lpips"] if args.bm3d_no_lpips else []
        if not (spec.dataset == "CBSD68" and spec.sigma == 25.0):
            extra.append("--skip-latency")
        commands.append(
            _eval_command(None, spec, args.data_root, out_path, extra + eval_extra, model="bm3d")
            + ["--num-workers", "0", "--device", "cpu"]
        )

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


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run experiment queues with auto-resume and auto-eval.")
    parser.add_argument(
        "--preset",
        choices=["exp1a", "exp1b", "exp1_seeds", "exp2_m1", "exp3", "bm3d"],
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
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.summarize:
        summarize(args)
        return
    if args.preset is None:
        raise SystemExit("Specify --preset (or --summarize).")
    if args.preset == "bm3d":
        run_bm3d(args)
        return
    jobs = build_jobs(args.preset, args.depths, args.seeds)
    if args.only:
        jobs = [job for job in jobs if args.only in job.name]
    run_jobs(jobs, args)


if __name__ == "__main__":
    main()
