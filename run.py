"""Launch one game or a matched series and write complete-game results."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import io
import json
from pathlib import Path
from threading import Event

from engine import play_round, seating
from game import GLOBAL_BONUS, ROUNDS_PER_GAME, settle_round
from inference import Backend

FIELDS = ("seed", "economy", "rounds", "K", "L", "G", "global_success_rounds")


def _write(path, text):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _read_game(root, seed, economy):
    path = root / "games" / str(seed) / economy / "rounds.jsonl"
    history = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    players, order = seating(seed)
    if len(history) > ROUNDS_PER_GAME:
        raise ValueError(f"Too many saved rounds: {path}")
    for turn, row in enumerate(history, 1):
        if (row["seed"], row["economy"], row["round"], row["players"], row["order"]) != (
            seed, economy, turn, players, order
        ):
            raise ValueError(f"Unexpected game identity in {path}, round {turn}")
        if (row["chosen"] != row["executed"]
                or row["payoffs"] != settle_round(economy, row["executed"])["payoffs"]):
            raise ValueError(f"Inconsistent saved actions or payouts in {path}, round {turn}")
    return path, history


def _play_game(backend, root, seed, economy, stop):
    try:
        path, history = _read_game(root, seed, economy)
        path.parent.mkdir(parents=True, exist_ok=True)
        while len(history) < ROUNDS_PER_GAME and not stop.is_set():
            history.append(play_round(backend, economy, seed, history))
            _write(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in history))
        return economy, len(history)
    except Exception:
        stop.set()
        raise


def _export(root, seeds, economies):
    data = io.StringIO(newline="")
    writer = csv.DictWriter(data, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    for seed in seeds:
        for economy in economies:
            _, history = _read_game(root, seed, economy)
            if len(history) == ROUNDS_PER_GAME:
                actions = [action for row in history for action in row["executed"]]
                writer.writerow(dict(
                    seed=seed, economy=economy, rounds=len(history),
                    K=actions.count("K"), L=actions.count("L"), G=actions.count("G"),
                    global_success_rounds=sum(row["executed"].count("G") >= 4 for row in history),
                ))
    _write(root / "results.csv", data.getvalue())


def _seeds(args):
    if not args.baseline_seeds:
        return list(dict.fromkeys(args.seed))
    with Path(__file__).with_name("results.csv").open(newline="", encoding="utf-8") as baseline:
        return sorted({int(row["seed"]) for row in csv.DictReader(baseline)})


def main():
    """Run the requested series on a model server or on the CPU fixture."""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--seed", action="append", type=int, help="Repeat to run several seeds")
    group.add_argument("--baseline-seeds", action="store_true", help="Use the 39 seeds from results.csv")
    parser.add_argument("--economy", choices=(*GLOBAL_BONUS, "all"), default="all")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("live", "fixture"), default="live")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model-dir", type=Path, help="Pinned model snapshot for tokenizer checks")
    args = parser.parse_args()
    seeds = _seeds(args)
    economies = list(GLOBAL_BONUS) if args.economy == "all" else [args.economy]
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another run owns this output directory")
        settings = {
            "mode": args.mode, "seeds": seeds, "economies": economies,
            "endpoint": args.endpoint if args.mode == "live" else None,
        }
        config = root / "run.json"
        if config.exists():
            if json.loads(config.read_text()) != settings:
                parser.error("Use a new output directory when changing the run settings")
        else:
            if any(path.name != ".lock" for path in root.iterdir()):
                parser.error("Use an empty output directory for a new run")
            _write(config, json.dumps(settings, indent=2) + "\n")
        backend = Backend(args.mode, root, endpoint=settings["endpoint"], model_dir=args.model_dir)
        backend.check_compatibility()
        stop = Event()
        try:
            with ThreadPoolExecutor(max_workers=len(economies)) as pool:
                try:
                    for seed in seeds:
                        jobs = [pool.submit(_play_game, backend, root, seed, economy, stop) for economy in economies]
                        for job in jobs:
                            economy, turns = job.result()
                            print(f"{seed} {economy}: {turns}/{ROUNDS_PER_GAME} rounds", flush=True)
                finally:
                    stop.set()
        finally:
            _export(root, seeds, economies)


if __name__ == "__main__":
    main()
