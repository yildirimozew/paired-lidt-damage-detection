"""Command-line inference."""

from __future__ import annotations

import argparse

from .inference import DamagePredictor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config")
    parser.add_argument("--device")
    args = parser.parse_args()
    predictor = DamagePredictor(args.checkpoint, args.config, args.device)
    print(predictor.predict_pair(args.before, args.after).to_json())


if __name__ == "__main__":
    main()

