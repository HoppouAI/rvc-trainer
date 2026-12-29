"""Command line of the trainer, stdout only carries JSON lines."""

from __future__ import annotations

import argparse
import os
import sys
import traceback

from rvc_trainer import __version__
from rvc_trainer.events import FORMAT_VERSION, Reporter, TrainerError


class Parser(argparse.ArgumentParser):
    def error(self, message: str):
        raise TrainerError("bad_arguments", message)


def _rate(text: str) -> int:
    if text == "auto":
        return 0
    value = int(text.lower().rstrip("k"))
    value = value * 1000 if value < 1000 else value
    if value not in (32000, 40000, 48000):
        raise argparse.ArgumentTypeError("pick auto, 32k, 40k or 48k")
    return value


def build_parser() -> argparse.ArgumentParser:
    p = Parser(prog="rvc-trainer", description="Trains RVC v2 voices")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True, parser_class=Parser)
    models = os.environ.get("RVC_TRAINER_MODELS") or os.path.join(os.path.expanduser("~"), ".cache", "rvc-trainer")

    t = sub.add_parser("train", help="train a voice")
    t.add_argument("inputs", nargs="+", help="audio files or folders")
    t.add_argument("--name", required=True, help="name of the voice")
    t.add_argument("--work", required=True, help="folder for everything this run writes")
    t.add_argument("--cache", help="folder for temporary files (default: inside the work folder)")
    t.add_argument("--pretrained", default="original", metavar="KEY", help="model to start from, see the pretrained command")
    t.add_argument("--rate", type=_rate, default=0, help="auto, 32k, 40k or 48k")
    t.add_argument("--preset", default="balanced", help="quick, balanced or best")
    t.add_argument("--steps", type=int, default=0, help="most training steps to run")
    t.add_argument("--batch-size", type=int, default=8)
    t.add_argument("--lr-scale", type=float, default=1.0, help="multiplies the learning rate")
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--patience", type=int, default=0, help="steps without improvement before stopping")
    t.add_argument("--eval-every", type=int, default=100, help="steps between checks on the held back audio")
    t.add_argument("--no-early-stop", action="store_true", help="run every step, the best version is still the one kept")
    t.add_argument("--gpu", type=int, help="card number as nvidia-smi shows it (default: the one with most free memory)")
    t.add_argument("--ignore-min-memory", action="store_true", help="try even when the card has less than 6 GB")
    t.add_argument("--precision", default="auto", choices=("auto", "bf16", "fp16", "fp32"))
    t.add_argument("--fresh", action="store_true", help="ignore saved progress and start over")
    t.add_argument("--zip", action="store_true", help="hand the voice and its index back as one zip")
    t.add_argument("--stop-file", help="training stops cleanly once this file exists (default: STOP in the work folder)")
    t.add_argument("--stdin-control", action="store_true", help="also stop when a line saying stop arrives on stdin")
    c = sub.add_parser("check", help="report cards, memory and missing downloads")
    c.add_argument("--work")
    d = sub.add_parser("download", help="download what every training needs")
    b = sub.add_parser("pretrained", help="list the pretrained models that are installed")
    for q in (t, c, d, b):
        q.add_argument("--models", default=models, help="folder for the downloaded models")
        q.add_argument("--pretrained-folder", default="", help="folder with pretrained models (default: inside the models folder)")
    return p


def _train(args, report: Reporter) -> None:
    work = os.path.abspath(args.work)
    cache = os.path.abspath(args.cache or os.path.join(work, "cache"))
    os.makedirs(work, exist_ok=True)
    os.makedirs(cache, exist_ok=True)
    for name in ("TEMP", "TMP", "TMPDIR", "TORCH_HOME", "XDG_CACHE_HOME"):
        os.environ[name] = cache

    from rvc_trainer.control import StopControl, WorkLock
    from rvc_trainer.trainer import Settings, Trainer

    lock = WorkLock(os.path.join(work, "run.lock"))
    try:
        report.log_to(os.path.join(work, "events.jsonl"))
        control = StopControl(os.path.abspath(args.stop_file or os.path.join(work, "STOP")), args.stdin_control)
        settings = Settings(
            name=args.name, inputs=args.inputs, work=work, models=args.models, pretrained=args.pretrained, pretrained_folder=args.pretrained_folder,
            rate=args.rate, preset=args.preset, steps=args.steps, batch_size=max(1, args.batch_size), lr_scale=args.lr_scale, seed=args.seed,
            eval_every=max(1, args.eval_every), patience=args.patience, early_stop=not args.no_early_stop, precision=args.precision, gpu=args.gpu,
            ignore_minimum=args.ignore_min_memory, fresh=args.fresh, zipped=args.zip,
        )
        report.emit("result", **Trainer(settings, report, control).run())
    finally:
        lock.close()


def _other(args, report: Reporter) -> None:
    from rvc_trainer.hub import ModelStore

    store = ModelStore(args.models, args.pretrained_folder)
    if args.command == "check":
        from rvc_trainer.hardware import check_report

        report.emit("check", format=FORMAT_VERSION, version=__version__, **check_report(store, args.work))
    elif args.command == "download":
        for asset in store.missing():
            store.fetch(asset.key, lambda have, total: report.progress("download", have, total, note=asset.path, file=asset.path))
        report.emit("result", status="finished", models_folder=str(store.folder))
    else:
        from rvc_trainer.bases import installed

        report.emit("pretrained", folder=str(store.bases), models=[b._asdict() for b in installed(str(store.bases))])


def main() -> int:
    # windows consoles default to a code page that cannot print every file name
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    report = Reporter()
    try:
        args = build_parser().parse_args()
        (_train if args.command == "train" else _other)(args, report)
        return 0
    except TrainerError as exc:
        report.note(f"error: {exc.message}")
        report.emit("error", code=exc.code, message=exc.message)
        return exc.exit_code
    except KeyboardInterrupt:
        report.emit("error", code="interrupted", message="Stopped before it could finish.")
        return 130
    except Exception as exc:
        traceback.print_exc()
        code, text = "internal", f"Something went wrong: {exc}"
        if type(exc).__name__ == "OutOfMemoryError":
            code, text = "out_of_memory", "The graphics card ran out of memory. Close other apps that use it."
        elif getattr(exc, "errno", None) == 28:
            code, text = "disk_full", "The disk is full."
        failure = TrainerError(code, text)
        report.emit("error", code=code, message=text)
        return failure.exit_code


if __name__ == "__main__":
    sys.exit(main())
