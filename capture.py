"""Save distinct validation records while the unmodified course trainer runs."""
import os
from pathlib import Path
import time
import torch


def capture(run, dest, first_step=3500):
    dest.mkdir(parents=True, exist_ok=True)
    source = run / "best.pt"
    last_stamp = None
    while True:
        done = (run / "summary.json").exists()
        if source.exists():
            stamp = source.stat().st_mtime_ns
            if stamp != last_stamp:
                # Atomic replacement by the trainer preserves earlier hard links.
                snapshot = dest / "current.tmp"
                snapshot.unlink(missing_ok=True)
                os.link(source, snapshot)
                step = torch.load(snapshot, map_location="cpu", weights_only=True)["step"]
                if step >= first_step:
                    snapshot.replace(dest / f"step-{step:05}.pt")
                    print(f"Saved record at step {step}", flush=True)
                else:
                    snapshot.unlink()
                last_stamp = stamp
        if done:
            break
        time.sleep(3)


if __name__ == "__main__":
    capture(Path("runs/baseline"), Path("runs/records"))
