"""Command line interface.

  python -m kashf predict --file examples/sample_transaction.json
  python -m kashf predict --json '{"V1": 0.0, ..., "Amount": 42.5}'
  python -m kashf serve --port 8001
  python -m kashf train
"""

from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kashf", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_predict = sub.add_parser("predict", help="score one transaction")
    group = p_predict.add_mutually_exclusive_group(required=True)
    group.add_argument("--file", help="path to a transaction JSON file")
    group.add_argument("--json", help="transaction as a JSON string")

    p_serve = sub.add_parser("serve", help="start the HTTP API")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8001)

    sub.add_parser("train", help="download data, train, write metrics")

    args = parser.parse_args(argv)

    if args.command == "train":
        from .train import main as train_main

        train_main([])
        return 0
    if args.command == "serve":
        from .api import serve

        serve(host=args.host, port=args.port)
        return 0

    from .features import TransactionError
    from .model import load_model, predict_transaction

    try:
        if args.file:
            with open(args.file, encoding="utf-8") as fh:
                payload = json.load(fh)
        else:
            payload = json.loads(args.json)
        model, metadata = load_model()
        result = predict_transaction(model, metadata["threshold"], payload)
    except (FileNotFoundError, TransactionError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
