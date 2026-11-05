#!/usr/bin/env python3
"""Check ResNet-18 forward/backward and checkpoint reload on MPS, then CPU fallback."""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet18


def run(device: torch.device, checkpoint: Path) -> dict:
    started = time.monotonic()
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
    image = torch.randn(2, 3, 128, 128, device=device)
    target = torch.tensor([0.0, 1.0], device=device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(image).squeeze(1)
    loss = nn.BCEWithLogitsLoss()(logits, target)
    loss.backward()
    optimizer.step()
    if device.type == "mps":
        torch.mps.synchronize()
    model.eval()
    with torch.no_grad():
        before = model(image).detach().cpu()
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "device": str(device)}, checkpoint)
    restored = resnet18(weights=None)
    restored.fc = nn.Linear(restored.fc.in_features, 1)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    restored.load_state_dict(payload["state_dict"])
    restored.eval()
    with torch.no_grad():
        after = restored(image.cpu()).detach().cpu()
    torch.testing.assert_close(before, after, rtol=1e-4, atol=1e-5)
    return {
        "device": str(device),
        "forward_backward": True,
        "checkpoint_reload_match": True,
        "loss": float(loss.detach().cpu()),
        "output_shape": list(before.shape),
        "checkpoint": str(checkpoint.resolve()),
        "seconds": round(time.monotonic() - started, 3),
    }


def main() -> None:
    report = {
        "python_platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
    }
    output_dir = Path("runs/stage3")
    if torch.backends.mps.is_available():
        try:
            report["smoke"] = run(torch.device("mps"), output_dir / "mps_smoke.pt")
        except Exception as exc:
            report["mps_error"] = f"{type(exc).__name__}: {exc}"
            report["cpu_fallback"] = run(torch.device("cpu"), output_dir / "cpu_smoke.pt")
    else:
        report["cpu_fallback"] = run(torch.device("cpu"), output_dir / "cpu_smoke.pt")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "compute_smoke.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
