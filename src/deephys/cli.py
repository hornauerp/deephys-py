"""Command line interface: ``deephys config`` now, ``deephys run`` as the stages land."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .config.schema import PRESETS, dump_config, load_config


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="deephys")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("config", help="print the resolved configuration")
    c.add_argument("--config", help="YAML configuration file")
    c.add_argument("--preset", choices=sorted(PRESETS))

    r = sub.add_parser("run", help="raw recording(s) to results")
    r.add_argument("raw_path")
    r.add_argument("--out", required=True)
    r.add_argument("--metadata")
    r.add_argument("--config")
    r.add_argument("--preset", choices=sorted(PRESETS))
    r.add_argument("--from", dest="start_from", choices=["sort", "curate", "features"])
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.command == "config":
        json.dump(dump_config(load_config(args.config, args.preset)), sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    if args.command == "run":
        load_config(args.config, args.preset)  # validate early
        raise SystemExit("deephys run: the acquisition stages are not wired up yet")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
