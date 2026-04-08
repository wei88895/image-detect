import argparse
import json
import re
import time
from pathlib import Path


TRAIN_PAT = re.compile(
    r"Epoch\(train\)\s+\[(?P<epoch>\d+)\]\[\s*(?P<iter>\d+)/(?P<iters>\d+)\].*?eta:\s*(?P<eta>\d+:\d+:\d+)")
VAL_PAT = re.compile(
    r"Epoch\(val\)\s+\[(?P<epoch>\d+)\]\[(?P<iter>\d+)/(?P<iters>\d+)\].*?(?:dota/mAP|mAP):\s*(?P<map>[0-9.]+)")


def find_latest_log(work_dir: Path) -> Path | None:
    candidates = sorted(work_dir.glob("**/*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def render_bar(frac: float, width: int = 30) -> str:
    frac = max(0.0, min(1.0, frac))
    filled = int(round(frac * width))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def parse_log(log_path: Path, max_epochs: int) -> dict:
    lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    latest_train = None
    latest_val = None
    for line in lines:
        m = TRAIN_PAT.search(line)
        if m:
            latest_train = {
                "line": line,
                "epoch": int(m.group("epoch")),
                "iter": int(m.group("iter")),
                "iters_per_epoch": int(m.group("iters")),
                "eta": m.group("eta"),
            }
        m = VAL_PAT.search(line)
        if m:
            latest_val = {
                "line": line,
                "epoch": int(m.group("epoch")),
                "iter": int(m.group("iter")),
                "iters_per_epoch": int(m.group("iters")),
                "val_mAP": float(m.group("map")),
            }
    if latest_train:
        frac = ((latest_train["epoch"] - 1) + latest_train["iter"] / latest_train["iters_per_epoch"]) / max_epochs
    elif latest_val:
        frac = latest_val["epoch"] / max_epochs
    else:
        frac = 0.0
    return {
        "log_path": str(log_path),
        "latest_train": latest_train,
        "latest_val": latest_val,
        "progress_fraction": frac,
        "progress_percent": round(frac * 100, 2),
        "progress_bar": render_bar(frac),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--stop-when-epoch", type=int, default=100)
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    out_json = Path(args.output_json)
    out_md = Path(args.output_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    while True:
        log_path = find_latest_log(work_dir)
        payload = {
            "work_dir": str(work_dir),
            "max_epochs": args.max_epochs,
            "status": "waiting_for_log",
        }
        if log_path is not None:
            payload = parse_log(log_path, args.max_epochs)
            payload["work_dir"] = str(work_dir)
            payload["max_epochs"] = args.max_epochs
            payload["status"] = "running"
            latest_train = payload.get("latest_train")
            latest_val = payload.get("latest_val")
            md = [
                f"# Training Progress",
                "",
                f"- Work dir: `{work_dir}`",
                f"- Progress: {payload['progress_bar']} {payload['progress_percent']}%",
            ]
            if latest_train:
                md += [
                    f"- Latest train: epoch {latest_train['epoch']} iter {latest_train['iter']}/{latest_train['iters_per_epoch']}",
                    f"- ETA from log: `{latest_train['eta']}`",
                ]
            if latest_val:
                md += [
                    f"- Latest val epoch: {latest_val['epoch']}",
                    f"- Latest val mAP: {latest_val['val_mAP']:.4f}",
                ]
            out_md.write_text("\n".join(md), encoding="utf-8")
            out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

            if latest_val and latest_val["epoch"] >= args.stop_when_epoch:
                payload["status"] = "completed"
                out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
                break
        else:
            out_md.write_text("# Training Progress\n\n- Waiting for first log file.", encoding="utf-8")
            out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
