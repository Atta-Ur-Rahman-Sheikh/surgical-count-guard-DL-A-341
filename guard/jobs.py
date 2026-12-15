"""Print experiment commands or dispatch one standard Ultralytics job."""
import argparse
import json
from pathlib import Path

STUDY = json.loads(Path("configs/study.json").read_text())


def jobs():
    for variant, change in STUDY["variants"].items():
        if len(change) != int(variant != "baseline") or not change.keys() <= STUDY["base"].keys():
            raise ValueError(f"Invalid controlled change: {variant}")
        for seed in STUDY["seeds"]:
            yield f"{variant}-{seed}", dict(STUDY["base"], **change, seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", nargs="?", choices=dict(jobs()))
    parser.add_argument("--data", type=Path, default=Path("data/merged/data.yaml"))
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if not args.job:
        for name, config in jobs():
            print(name, json.dumps(config))
        return
    if not args.data.is_file():
        parser.error("Build the reviewed development dataset first")
    output = Path("runs")/args.job
    output.mkdir(parents=True, exist_ok=False)
    config = dict(jobs())[args.job]
    config.update(data=str(args.data.resolve()), device=args.device)
    (output/"requested.json").write_text(json.dumps(config, indent=2))
    from ultralytics import YOLO
    model = YOLO(config.pop("weights"))
    model.train(**config, project=str(output.resolve()), name="fit")


if __name__ == "__main__":
    main()
