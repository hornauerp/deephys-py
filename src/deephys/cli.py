"""Command line interface.

``deephys config``  print the resolved configuration
``deephys plan``    list the wells a raw path gives, without running anything
``deephys run``     raw recording(s) to split, curated sortings with analyzers
``deephys import``  existing Kilosort sortings (no raw data) to the same outputs, with
                    Kilosort templates instead of an analyzer
``deephys track``   the same units across sessions of one chip and well (template matching,
                    experimental), for the wells of a project; also run at the end of
                    ``deephys run`` with ``tracking.enabled``
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config.schema import PRESETS, dump_config, load_config
from .pipeline.workflow import SCAN_STAGE_ORDER, STAGE_ORDER

RUN_STAGES = STAGE_ORDER + SCAN_STAGE_ORDER  # scan stages only with scans.enabled


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="deephys")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("config", help="print the resolved configuration")
    c.add_argument("--config", help="YAML configuration file")
    c.add_argument("--preset", choices=sorted(PRESETS))

    for name, help_ in (("plan", "list the wells a raw path gives"),
                        ("run", "raw recording(s) to results")):
        r = sub.add_parser(name, help=help_)
        r.add_argument("raw_path", help="raw file, folder or glob")
        r.add_argument("--metadata", help="CSV or YAML metadata")
        r.add_argument("--config", help="YAML configuration file")
        r.add_argument("--preset", choices=sorted(PRESETS))
        r.add_argument("--wells", nargs="+", metavar="WELL",
                       help="only these wells: stream ids (e.g. well000) or well ids, globs allowed")
        if name == "run":
            r.add_argument("--out", required=True, help="project root for all outputs")
            r.add_argument("--from", dest="start_from", choices=RUN_STAGES,
                           help="rerun this stage, the later ones and those that depend on it")
            r.add_argument("--stop-after", choices=RUN_STAGES)
            r.add_argument("--sorter-folder",
                           help="existing Kilosort output to use instead of sorting (one well)")
            r.add_argument("--inline", action="store_true",
                           help="run stages in this process (debugging)")
            r.add_argument("--wait", action="store_true",
                           help="slurm mode: block until all jobs ended and report per well")

    i = sub.add_parser("import", help="existing Kilosort sortings, without raw data")
    i.add_argument("sorter_path", help="sorter folder, a folder to search, or a glob")
    i.add_argument("--out", help="project root for all outputs (required unless --plan)")
    i.add_argument("--metadata", help="CSV or YAML metadata")
    i.add_argument("--config", help="YAML configuration file")
    i.add_argument("--preset", choices=sorted(PRESETS))
    i.add_argument("--plan", action="store_true", help="list the sortings, run nothing")
    i.add_argument("--from", dest="start_from", choices=STAGE_ORDER)
    i.add_argument("--stop-after", choices=STAGE_ORDER)
    i.add_argument("--inline", action="store_true", help="run stages in this process")
    i.add_argument("--wait", action="store_true",
                   help="slurm mode: block until all jobs ended and report per well")

    t = sub.add_parser("track", help="the same units across sessions (experimental)")
    t.add_argument("out", help="project root (as --out of deephys run)")
    t.add_argument("--config", help="YAML configuration file")
    t.add_argument("--preset", choices=sorted(PRESETS))
    t.add_argument("--groups", nargs="+", metavar="GROUP", help="only these track groups")
    t.add_argument("--plan", action="store_true",
                   help="list the track groups, sessions and electrode overlap, run nothing")
    t.add_argument("--force", action="store_true", help="rerun groups that are current")
    return p


def _track(root, config, groups=None, force=False) -> int:
    from .tracking import run_tracking

    results = run_tracking(root, config, groups=groups, force=force)
    json.dump({g: {"status": r.status, **({"detail": r.detail} if r.detail else {})}
               for g, r in results.items()}, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 1 if any(r.status == "failed" for r in results.values()) else 0


def _run_plans(args, config, plans, sorter_folders=None) -> int:
    from .pipeline.runner import LocalRunner, summarize

    if args.inline:
        config = config.model_copy(update={"runner": config.runner.model_copy(
            update={"mode": "inline"})})
    if config.runner.mode == "slurm":
        from .pipeline.slurm import SlurmRunner

        submission = SlurmRunner(config, args.out).submit(
            plans, start_from=args.start_from, stop_after=args.stop_after,
            sorter_folders=sorter_folders)
        logging.getLogger(__name__).info("Submitted jobs: %s", submission.job_ids())
        if not args.wait:
            if config.tracking.enabled:
                logging.getLogger(__name__).info(
                    "tracking.enabled: run `deephys track %s` once the jobs have ended", args.out)
            json.dump({"jobs": submission.job_ids(), "not_submitted": submission.skipped},
                      sys.stdout, indent=2)
            sys.stdout.write("\n")
            return 0
        results = submission.wait()
    else:
        results = LocalRunner(config, args.out).run(plans, start_from=args.start_from,
                                                    stop_after=args.stop_after,
                                                    sorter_folders=sorter_folders)
    summary = summarize(results)
    json.dump(summary, sys.stdout, indent=2)
    sys.stdout.write("\n")
    code = 1 if any("failed" in s for s in summary.values()) else 0
    if config.tracking.enabled:  # after the wells (slurm: only with --wait, see above)
        code = max(code, _track(args.out, config))
    return code


def _check_out(out: Path, raw_path: str, sorter_folder: str | None) -> None:
    """Outputs must never land inside an input folder."""
    out = out.resolve()
    for src in filter(None, (raw_path, sorter_folder)):
        if any(ch in src for ch in "*?["):
            src = str(Path(src).parent)
        s = Path(src).resolve()
        base = s if s.is_dir() else s.parent
        if out == base or base in out.parents:
            raise SystemExit(f"--out {out} lies inside the input folder {base}")


def _localize(config, args):
    """Map paths written for another operating system (e.g. on Windows) via ``roots``."""
    from .pipeline.paths import PathMapper, localize

    mapper = PathMapper(config.roots)
    for name in ("raw_path", "sorter_path", "metadata", "out", "sorter_folder"):
        value = getattr(args, name, None)
        if value and not any(ch in value for ch in "*?["):
            setattr(args, name, str(localize(value, mapper)))
    runner = {}
    if config.runner.sorting_python:
        runner["sorting_python"] = localize(config.runner.sorting_python, mapper)
    if config.runner.slurm.log_folder:
        runner["slurm"] = config.runner.slurm.model_copy(
            update={"log_folder": localize(config.runner.slurm.log_folder, mapper)})
    update = {"runner": config.runner.model_copy(update=runner)} if runner else {}
    for section, field in (("sorting", "scratch"), ("curation", "bombcell_params")):
        sec = getattr(config, section)
        if isinstance(getattr(sec, field), Path):  # not a named setting such as "mea"
            update[section] = sec.model_copy(
                update={field: localize(getattr(sec, field), mapper)})
    return config.model_copy(update=update)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = load_config(args.config, args.preset)
    if config.runner.mode == "slurm" and config.roots:
        config = _localize(config, args)
    if args.command == "config":
        json.dump(dump_config(config), sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0

    if args.command == "track":
        if args.plan:
            from .tracking import collect_sessions, describe_groups

            sessions, left_out = collect_sessions(args.out)
            for line in describe_groups(sessions, config):
                print(line)
            for w in left_out:
                print(f"not tracked: {w}")
            return 0
        return _track(args.out, config, args.groups, args.force)

    if args.command == "import":
        from .pipeline.workflow import plan_existing

        plans = plan_existing(args.sorter_path, config, args.metadata)
        if args.plan:
            for p in plans:
                print(f"{p.well_id}\t{p.inputs[0]['sorter_folder']}")
            return 0
        if not args.out:
            raise SystemExit("deephys import: --out is required")
        if not plans:
            raise SystemExit(f"No sorter folders (spike_times.npy + templates.npy) under {args.sorter_path}")
        _check_out(Path(args.out), args.sorter_path, None)
        return _run_plans(args, config, plans)

    from .pipeline.workflow import plan_wells

    plans = plan_wells(args.raw_path, config, args.metadata)
    if args.wells:
        plans = select_wells(plans, args.wells)
        if not plans:
            raise SystemExit(f"No wells match {args.wells}")
    if args.command == "plan":
        for p in plans:
            scan = "" if p.scan is None else \
                f"\taxon scan: {Path(p.scan['path']).parent.name} ({p.scan['n_configurations']} configs)"
            print(f"{p.well_id}\t{p.stream_id}\t{len(p.inputs)} file(s)\t" +
                  ", ".join(Path(i['path']).name for i in p.inputs) + scan)
        if config.tracking.enabled:
            from .tracking.project import describe_groups, session_from_plan

            sessions = [s for s in map(session_from_plan, plans) if s is not None]
            for line in describe_groups(sessions, config):
                print(line)
        return 0

    _check_out(Path(args.out), args.raw_path, args.sorter_folder)
    if not plans:
        raise SystemExit(f"No network recordings found under {args.raw_path}")
    if args.sorter_folder and len(plans) != 1:
        raise SystemExit("--sorter-folder needs a raw path that gives exactly one well")
    sorter_folders = {plans[0].well_id: args.sorter_folder} if args.sorter_folder else None
    return _run_plans(args, config, plans, sorter_folders)


def select_wells(plans, patterns):
    """Plans whose stream id (e.g. well000) or well id matches one of the glob patterns."""
    from fnmatch import fnmatchcase

    return [p for p in plans
            if any(fnmatchcase(p.stream_id, pat) or fnmatchcase(p.well_id, pat) for pat in patterns)]


if __name__ == "__main__":
    raise SystemExit(main())
