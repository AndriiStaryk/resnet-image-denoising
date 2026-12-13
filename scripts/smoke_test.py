"""Fast CPU-runnable end-to-end verification script for the ResNet Image Denoising repository.

Verifies:
  1. All registered neural models (`plain_cnn`, `dncnn`, `resnet_denoiser` across depths 8/17/26,
     `res_unet`, `nafnet_lite`) and `bm3d` wrapper, including odd spatial resolutions (e.g. 33x47).
  2. Exact parameter parity between `PlainCNN(depth=D)`, `DnCNN(depth=D)`, and `ResNetDenoiser(depth=D)`.
  3. All 3 loss functions (`mse`, `charbonnier`, `l1_ssim`) forward + backward passes.
  4. Per-layer L2 gradient norm extraction and `GradientNormTracker` JSON serialization.
  5. Checkpoint save/load contract (`CHECKPOINT_REQUIRED_KEYS`) and exact weight restoration.
  6. `DenoisingDataset` deterministic validation noise, `train.py` fast-dev-run, and `src/eval.py`
     JSON metrics pipeline end-to-end.

Usage:
  python scripts/smoke_test.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DataConfig, ExperimentConfig, ModelConfig, TrainConfig, WandbConfig
from src.data.denoising_dataset import DenoisingDataset
from src.eval import evaluate_denoiser
from src.losses import build_loss
from src.metrics import compute_psnr, compute_ssim, count_parameters
from src.models.registry import build_model, list_registered_models
from src.utils.checkpoints import (
    CHECKPOINT_REQUIRED_KEYS,
    load_checkpoint,
    load_model_from_checkpoint,
    save_checkpoint,
)
from src.utils.gradients import GradientNormTracker, compute_layer_gradient_norms
from src.utils.seed import seed_everything
from train import run_training


def _create_dummy_png_datasets(base_dir: Path, num_images: int = 4, size: int = 64) -> tuple[Path, Path]:
    """Generate tiny synthetic clean and paired noisy/clean PNG folders for fast CPU smoke testing."""
    rng = np.random.default_rng(seed=123)
    clean_only_dir = base_dir / "synthetic_clean"
    paired_noisy_dir = base_dir / "paired_real" / "noisy"
    paired_clean_dir = base_dir / "paired_real" / "clean"

    for folder in (clean_only_dir, paired_noisy_dir, paired_clean_dir):
        folder.mkdir(parents=True, exist_ok=True)

    for idx in range(num_images):
        # Create smooth gradient + geometric pattern in [0, 255]
        clean_arr = rng.integers(30, 220, size=(size, size, 3), dtype=np.uint8)
        noisy_arr = np.clip(
            clean_arr.astype(np.int16) + rng.integers(-25, 25, size=(size, size, 3), dtype=np.int16),
            0,
            255,
        ).astype(np.uint8)

        filename = f"sample_{idx:02d}.png"
        Image.fromarray(clean_arr, mode="RGB").save(clean_only_dir / filename)
        Image.fromarray(clean_arr, mode="RGB").save(paired_clean_dir / filename)
        Image.fromarray(noisy_arr, mode="RGB").save(paired_noisy_dir / filename)

    return clean_only_dir, base_dir / "paired_real"


def test_models_and_depth_parity() -> None:
    """Verify forward passes on odd resolutions and parameter parity (2x2 design) across depths."""
    print("[1/6] Testing model registry, forward passes, and Exp 1 parameter parity ...")
    registered = list_registered_models()
    expected_models = {"bm3d", "dncnn", "nafnet_lite", "plain_cnn", "res_unet", "resnet_denoiser"}
    assert expected_models.issubset(set(registered)), (
        f"Missing expected models! Found: {registered}"
    )

    # Odd spatial dimensions (33x47) stress-test multi-scale padding/unpadding (like CBSD68 481x321)
    dummy_odd = torch.rand(2, 3, 33, 47)

    for depth in (8, 10, 17, 18, 34):
        plain = build_model("plain_cnn", depth=depth, hidden_channels=16)
        dncnn = build_model("dncnn", depth=depth, hidden_channels=16)
        resnet = build_model("resnet_denoiser", depth=depth, hidden_channels=16)
        resnet_local = build_model(
            "resnet_denoiser", depth=depth, hidden_channels=16, global_residual=False
        )

        param_counts = {
            name: count_parameters(net)["total_params"]
            for name, net in (
                ("plain", plain), ("dncnn", dncnn), ("resnet", resnet), ("resnet_local", resnet_local)
            )
        }
        assert len(set(param_counts.values())) == 1, (
            f"Parameter parity violated at depth={depth}: {param_counts}"
        )
        num_convs = sum(1 for m in resnet.modules() if isinstance(m, torch.nn.Conv2d))
        assert num_convs == depth, f"ResNetDenoiser depth={depth} has {num_convs} convs"

        for name, net in (
            ("plain_cnn", plain), ("dncnn", dncnn), ("resnet_denoiser", resnet), ("resnet_local", resnet_local)
        ):
            out = net(dummy_odd)
            noise_map = net.predict_noise_map(dummy_odd)
            assert out.shape == dummy_odd.shape, f"{name}-{depth} shape mismatch: {out.shape}"
            assert noise_map.shape == dummy_odd.shape
            assert torch.isfinite(out).all(), f"{name}-{depth} produced non-finite outputs"

    for modern_name in ("res_unet", "nafnet_lite"):
        net = build_model(modern_name, base_channels=16)
        out = net(dummy_odd)
        assert out.shape == dummy_odd.shape, f"{modern_name} odd-shape mismatch: {out.shape}"
        assert torch.isfinite(out).all()

    bm3d_model = build_model("bm3d", default_sigma=25.0)
    assert bm3d_model.is_trainable is False
    try:
        import bm3d as _bm3d_pkg  # noqa: F401

        tiny_bm3d_in = torch.rand(1, 3, 24, 24)
        bm3d_out = bm3d_model.denoise(tiny_bm3d_in, sigma=25.0)
        assert bm3d_out.shape == tiny_bm3d_in.shape
        print("      BM3D package detected: verified live BM3D forward pass.")
    except ImportError:
        print("      BM3D optional binary not installed locally: verified wrapper contract (skipping C call).")

    print("      PASS: All models & depth parity checks succeeded.")


def test_losses_and_gradients() -> None:
    """Verify all 3 loss functions and per-layer L2 gradient norm tracking."""
    print("[2/6] Testing MSE, Charbonnier, and L1+SSIM losses + gradient norm extraction ...")
    dummy_in = torch.rand(2, 3, 32, 32)
    dummy_target = torch.rand(2, 3, 32, 32)

    for loss_name in ("mse", "charbonnier", "l1_ssim"):
        model = build_model("resnet_denoiser", depth=8, hidden_channels=16)
        criterion = build_loss(loss_name)
        pred = model(dummy_in)
        loss_val = criterion(pred, dummy_target)
        assert loss_val.ndim == 0 and torch.isfinite(loss_val) and float(loss_val.item()) > 0.0
        loss_val.backward()

        layer_norms = compute_layer_gradient_norms(model, conv_weights_only=True)
        assert len(layer_norms) == 8, (
            f"Expected 8 conv layer gradient norms for depth=8, got {len(layer_norms)}"
        )
        assert all(val >= 0.0 for val in layer_norms.values())

    tracker = GradientNormTracker(conv_weights_only=True)
    plain8 = build_model("plain_cnn", depth=8, hidden_channels=16)
    loss = build_loss("mse")(plain8(dummy_in), dummy_target)
    loss.backward()
    tracker.update(plain8)
    epoch_means = tracker.finalize_epoch(epoch=1)
    assert len(epoch_means) == 8

    with tempfile.TemporaryDirectory() as tmp_dir:
        grad_json = tracker.save_json(Path(tmp_dir) / "grad_norms.json")
        loaded = json.loads(grad_json.read_text(encoding="utf-8"))
        assert len(loaded) == 1 and loaded[0]["epoch"] == 1

    print("      PASS: All 3 losses and per-layer gradient norm tracker succeeded.")


def test_checkpoint_contract() -> None:
    """Verify unified checkpoint saving, schema validation, and exact model reconstruction."""
    print("[3/6] Testing unified checkpoint save/load contract ...")
    model = build_model("resnet_denoiser", depth=8, hidden_channels=16)
    model.eval()
    test_input = torch.rand(1, 3, 32, 32)
    with torch.no_grad():
        expected_out = model.denoise(test_input)

    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_path = Path(tmp_dir) / "test_ckpt.pt"
        save_checkpoint(
            checkpoint_path=ckpt_path,
            model_name="resnet_denoiser",
            model=model,
            epoch=3,
            best_val_psnr=31.25,
            config={"experiment_name": "smoke_test"},
        )
        raw_ckpt = load_checkpoint(ckpt_path)
        for key in CHECKPOINT_REQUIRED_KEYS:
            assert key in raw_ckpt, f"Missing required checkpoint key: {key}"

        restored_model, meta = load_model_from_checkpoint(ckpt_path, device="cpu")
        assert meta["epoch"] == 3 and abs(meta["best_val_psnr"] - 31.25) < 1e-6
        with torch.no_grad():
            actual_out = restored_model.denoise(test_input)
        assert torch.allclose(expected_out, actual_out, atol=1e-6)

    print("      PASS: Unified checkpoint contract verified.")


def test_dataset_determinism_and_pipelines() -> None:
    """Verify deterministic seeded validation noise, `train.py` fast-dev-run, and `src/eval.py`."""
    print("[4/6] Testing DenoisingDataset modes (fixed, blind, paired) & validation determinism ...")
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        clean_dir, paired_dir = _create_dummy_png_datasets(tmp_root, num_images=4, size=64)

        val_ds_a = DenoisingDataset(
            root_dir=clean_dir,
            noise_mode="fixed",
            sigma=25.0,
            is_train=False,
            patch_size=None,
            seed=99,
        )
        val_ds_b = DenoisingDataset(
            root_dir=clean_dir,
            noise_mode="fixed",
            sigma=25.0,
            is_train=False,
            patch_size=None,
            seed=99,
        )
        sample_a = val_ds_a[2]
        sample_b = val_ds_b[2]
        assert isinstance(sample_a["noisy"], torch.Tensor)
        assert isinstance(sample_b["noisy"], torch.Tensor)
        assert torch.equal(sample_a["noisy"], sample_b["noisy"]), (
            "Validation synthetic noise must be bit-identical across separate Dataset reads!"
        )

        # RAM cache must return exactly the same samples as reading from disk.
        val_ds_cached = DenoisingDataset(
            root_dir=clean_dir, noise_mode="fixed", sigma=25.0, is_train=False,
            patch_size=None, seed=99, cache_in_ram=True,
        )
        assert torch.equal(val_ds_cached[2]["noisy"], sample_a["noisy"])
        assert torch.equal(val_ds_cached[2]["clean"], sample_a["clean"])

        # Validation subset + center crop (DIV2K-val style).
        val_crop_ds = DenoisingDataset(
            root_dir=clean_dir, noise_mode="fixed", sigma=25.0, is_train=False,
            patch_size=48, seed=99, max_images=3, cache_in_ram=True,
        )
        assert len(val_crop_ds) == 3 and val_crop_ds[0]["clean"].shape == (3, 48, 48)

        blind_train_ds = DenoisingDataset(
            root_dir=clean_dir,
            noise_mode="blind",
            sigma_min=5.0,
            sigma_max=55.0,
            is_train=True,
            patch_size=32,
            patches_per_image=2,
            seed=42,
        )
        assert len(blind_train_ds) == 8
        blind_item = blind_train_ds[0]
        assert isinstance(blind_item["noisy"], torch.Tensor)
        assert blind_item["noisy"].shape == (3, 32, 32)
        sigma_sampled = float(blind_item["sigma"])  # type: ignore[arg-type]
        assert 5.0 <= sigma_sampled <= 55.0

        paired_ds = DenoisingDataset(
            root_dir=paired_dir,
            noise_mode="paired",
            is_train=True,
            patch_size=32,
            cache_in_ram=True,
        )
        paired_item = paired_ds[0]
        assert isinstance(paired_item["noisy"], torch.Tensor)
        assert paired_item["noisy"].shape == (3, 32, 32)

        print("      PASS: Dataset modes and validation noise determinism verified.")

        print("[5/6] Testing `train.py` end-to-end loop (--fast-dev-run) ...")
        ckpt_dir = tmp_root / "checkpoints"
        exp_cfg = ExperimentConfig(
            experiment_name="smoke_exp",
            seed=42,
            data=DataConfig(
                data_root=tmp_root,
                train_dir=clean_dir,
                val_dir=clean_dir,
                patch_size=32,
                patches_per_image=2,
                noise_mode="fixed",
                sigma=25.0,
                batch_size=2,
                num_workers=0,
                pin_memory=False,
            ),
            model=ModelConfig(
                name="resnet_denoiser",
                hidden_channels=16,
                depth=8,
                use_batchnorm=True,
                extra_kwargs={"global_residual": False},
            ),
            train=TrainConfig(
                epochs=1,
                learning_rate=1e-3,
                loss_name="charbonnier",
                mixed_precision="none",
                checkpoint_dir=ckpt_dir,
                log_grad_norms=True,
            ),
            wandb=WandbConfig(enabled=False),
        )
        train_summary = run_training(
            config=exp_cfg,
            device=torch.device("cpu"),
            fast_dev_run=True,
        )
        best_ckpt = Path(train_summary["best_checkpoint"])
        assert best_ckpt.is_file(), "train.py did not create best.pt checkpoint!"
        assert (Path(train_summary["run_dir"]) / "gradient_norms.json").is_file()
        print("      PASS: `train.py` fast-dev-run completed and saved checkpoints.")

        print("[5b/6] Testing full 2-epoch run + --resume keeps earlier history ...")
        exp_cfg.experiment_name = "smoke_resume"
        exp_cfg.data.val_crop_size = 32
        exp_cfg.data.cache_in_ram = True
        exp_cfg.train.epochs = 2
        run_training(config=exp_cfg, device=torch.device("cpu"))
        run_dir = ckpt_dir / "smoke_resume"
        summary_json = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
        assert summary_json["completed"] and not summary_json["diverged"]
        # Simulate a disconnect after epoch 1: resume from an epoch-1 checkpoint with 3 total epochs.
        ckpt_e1 = load_checkpoint(run_dir / "latest.pt")
        ckpt_e1["epoch"] = 1
        torch.save(ckpt_e1, run_dir / "epoch1.pt")
        exp_cfg.train.epochs = 3
        run_training(config=exp_cfg, device=torch.device("cpu"), resume_path=run_dir / "epoch1.pt")
        history = json.loads((run_dir / "training_history.json").read_text(encoding="utf-8"))
        assert [rec["epoch"] for rec in history] == [1, 2, 3], history
        grads = json.loads((run_dir / "gradient_norms.json").read_text(encoding="utf-8"))
        assert [rec["epoch"] for rec in grads] == [1, 2, 3], [rec["epoch"] for rec in grads]
        print("      PASS: resume preserves training_history.json and gradient_norms.json.")

        print("[6/6] Testing `src/eval.py` metrics & JSON report pipeline ...")
        eval_model, _ = load_model_from_checkpoint(best_ckpt, device="cpu")
        eval_json_path = tmp_root / "eval_report.json"

        # Use `lpips_pretrained=False` during offline smoke test so PyTorch Hub network access is not required.
        report = evaluate_denoiser(
            model=eval_model,
            model_name="resnet_denoiser",
            dataset_dir=clean_dir,
            noise_mode="fixed",
            sigma=25.0,
            seed=42,
            device="cpu",
            mixed_precision="none",
            checkpoint_path=best_ckpt,
            output_json=eval_json_path,
            compute_lpips_metric=True,
            lpips_pretrained=False,
            gflops_resolution=(3, 64, 64),
            latency_resolution=(3, 64, 64),
            latency_warmup_runs=1,
            latency_timed_runs=2,
            num_workers=0,
            show_progress=False,
        )

        assert eval_json_path.is_file()
        saved_report = json.loads(eval_json_path.read_text(encoding="utf-8"))
        summary = saved_report["summary"]
        assert saved_report["num_images"] == 4
        assert isinstance(summary["psnr_db"], float) and summary["psnr_db"] > 0.0
        assert isinstance(summary["ssim"], float) and -1.0 <= summary["ssim"] <= 1.0
        assert summary["total_params"] > 0
        assert isinstance(summary["latency_1080p_ms"], float) and summary["latency_1080p_ms"] > 0.0
        assert abs(summary["gflops"] - 2.0 * summary["gmacs"]) < 1e-3

        # Direct sanity check on PSNR/SSIM metric functions
        identical = torch.rand(1, 3, 32, 32)
        assert compute_psnr(identical, identical) == 100.0
        assert abs(compute_ssim(identical, identical) - 1.0) < 1e-5
        print(
            f"      PASS: `src/eval.py` pipeline verified "
            f"(PSNR={summary['psnr_db']:.2f} dB, SSIM={summary['ssim']:.4f})."
        )


def test_queue_dry_run() -> None:
    """Verify scripts/run_queue.py builds the expected Exp 1 job names."""
    print("[7/8] Testing scripts/run_queue.py presets (dry run) ...")
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    import run_queue

    jobs = run_queue.build_jobs("exp1a", [10, 50], [42, 43])
    names = [job.name for job in jobs]
    assert "exp1_plain10_s25" in names and "exp1_resnetlocal50_s25_seed43" in names, names
    assert all("--no-global-residual" in job.train_args for job in jobs if "resnetlocal" in job.name)
    exp2 = run_queue.build_jobs("exp2", [18], [42])
    assert [job.name for job in exp2] == [
        "exp2_plain18_blind", "exp2_dncnn18_blind", "exp2_resnet18_blind",
        "exp2_resunet_blind", "exp2_nafnet_blind",
    ]
    exp4 = run_queue.build_jobs("exp4", [18], [42])
    assert sum(job.train_args is None for job in exp4) == 5  # zero-shot eval-only jobs
    assert all(job.eval_weights == "latest.pt" for job in exp4 if job.train_args is not None)
    depths = list(run_queue.DEFAULT_DEPTHS)
    lane_a = {job.name for job in run_queue.build_jobs("lane_a", depths, [42])}
    lane_b = {job.name for job in run_queue.build_jobs("lane_b", depths, [42])}
    everything = {job.name for job in run_queue.build_jobs("all", depths, [42])}
    assert not (lane_a & lane_b) and (lane_a | lane_b) == everything and len(everything) == 34
    assert "exp1_dncnn50_s25" in lane_a and "exp1_resnet50_s25" in lane_b
    print("      PASS: queue presets verified.")


def test_export_visuals() -> None:
    """Verify scripts/export_visuals.py writes images, maps and metrics for a dummy checkpoint."""
    print("[8/8] Testing scripts/export_visuals.py on dummy data ...")
    import export_visuals as ev

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        clean_dir, paired_dir = _create_dummy_png_datasets(tmp_root, num_images=4, size=48)
        ckpt_root = tmp_root / "ckpts"
        model = build_model("dncnn", depth=5, hidden_channels=8)
        save_checkpoint(ckpt_root / "exp2_dncnn18_blind" / "best.pt", "dncnn", model, 1, 20.0)
        save_checkpoint(ckpt_root / "exp4_finetune_dncnn18" / "latest.pt", "dncnn", model, 1, 20.0)
        groups = [
            ev.VisualGroup("exp2_synthetic", str(clean_dir), 25.0, ["exp2_dncnn18_blind", "missing_run"]),
            ev.VisualGroup("exp4_sidd", str(paired_dir), None, ["exp4_finetune_dncnn18"]),
            ev.VisualGroup("phone", str(clean_dir), None, ["exp4_finetune_dncnn18"], unpaired=True, max_side=32),
        ]
        out_dir = tmp_root / "visuals"
        index = ev.export_visuals(groups, ckpt_root, tmp_root, out_dir, images_per_set=2,
                                  device="cpu", with_bm3d=False)
        assert len(index) == 2 + 2 + 4, len(index)
        first = out_dir / index[0]["dir"]
        for name in ("clean.png", "noisy.png", "exp2_dncnn18_blind.png",
                     "exp2_dncnn18_blind_noise.npy", "exp2_dncnn18_blind_err.npy", "metrics.json"):
            assert (first / name).is_file(), name
        phone_dir = out_dir / index[-1]["dir"]
        assert not (phone_dir / "clean.png").exists()
        assert np.load(phone_dir / "exp4_finetune_dncnn18_noise.npy").shape == (32, 32, 3)

        # Own-photo demo: blind Exp 2 models, real (no GT) + synthetic-noise (photo = GT) variants.
        phone_groups = [g for g in ev.default_groups(clean_dir, clean_dir, 25.0) if g.name == "phone"]
        for group in phone_groups:
            group.max_side = 32
            assert all(r.startswith("exp2_") or r == "bm3d" for r in group.runs)
        assert [g.sigma for g in phone_groups] == [None, 25.0]
        index = ev.export_visuals(phone_groups, ckpt_root, tmp_root, out_dir / "phone_only", images_per_set=2,
                                  device="cpu", with_bm3d=False)
        real = [e for e in index if e["set"].endswith("_real")]
        synthetic = [e for e in index if e["set"].endswith("_s25")]
        assert len(real) == len(synthetic) == 4, index
        syn_dir = out_dir / "phone_only" / synthetic[0]["dir"]
        assert (syn_dir / "clean.png").is_file() and (syn_dir / "exp2_dncnn18_blind.png").is_file()
        assert "psnr_db" in json.loads((syn_dir / "metrics.json").read_text())["exp2_dncnn18_blind"]
        assert not (out_dir / "phone_only" / real[0]["dir"] / "clean.png").exists()

        # Exporting only one group later must not drop the other groups from index.json.
        ev.export_visuals(phone_groups[:1], ckpt_root, tmp_root, out_dir / "phone_only", images_per_set=2,
                          device="cpu", with_bm3d=False)
        merged = json.loads((out_dir / "phone_only" / "index.json").read_text())
        assert len(merged) == 8 and len({e["dir"] for e in merged}) == 8, len(merged)
    print("      PASS: visual export verified.")


def main() -> None:
    """Run all foundational repository smoke tests."""
    seed_everything(42, deterministic_cudnn=True)
    print("=" * 72)
    print("Running ResNet Image Denoising Foundational Smoke Tests (CPU)")
    print("=" * 72)
    test_models_and_depth_parity()
    test_losses_and_gradients()
    test_checkpoint_contract()
    test_dataset_determinism_and_pipelines()
    test_queue_dry_run()
    test_export_visuals()
    print("=" * 72)
    print("ALL SMOKE TESTS PASSED SUCCESSFULLY!")
    print("=" * 72)


if __name__ == "__main__":
    main()
