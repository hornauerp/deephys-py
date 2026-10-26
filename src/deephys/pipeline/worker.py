"""Run one stage of one well in this process: ``python -m deephys.pipeline.worker``.

The runner starts this with the interpreter of the environment the stage needs (the
sorting environment for Kilosort and Bombcell). The worker reads the configuration and
the upstream outputs from the well's manifest, runs the stage and writes its outputs as
JSON; it never writes the manifest, which the runner owns.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import tempfile
import traceback
from collections.abc import Mapping
from pathlib import Path

from ..config.schema import RunConfig
from .manifest import Manifest
from .stages import StageContext
from .workflow import get_stages


def run_stage(folder: Path, stage_name: str) -> dict:
    manifest = Manifest.load(folder)
    config = {"run": RunConfig.model_validate(manifest.config["run"]),
              "well": manifest.config.get("well", {})}
    stage = next(s for s in get_stages(config["well"].get("workflow", "raw")) if s.name == stage_name)
    upstream = {}
    for dep in stage.depends_on:
        rec = manifest.stages.get(dep)
        if rec is None or rec.status.value != "done":
            raise RuntimeError(f"Upstream stage {dep!r} of {stage_name!r} is not done")
        upstream[dep] = rec.outputs
    ctx = StageContext(manifest.well_id, folder, config, stage.params(config), manifest, upstream)
    return stage.fn(ctx) or {}


def run_in_worker(python: str, folder: Path, stage_name: str,
                  env: Mapping[str, str] | None = None) -> dict:
    """Run one stage in a worker process of ``python``; returns its outputs.

    The worker's log goes to ``folder/logs/<stage>.log``.

    Raises
    ------
    RuntimeError
        If the worker reports an error or dies without a result.
    """
    fd, result = tempfile.mkstemp(dir=folder, prefix=f".{stage_name}-", suffix=".json")
    os.close(fd)
    log_path = folder / "logs" / f"{stage_name}.log"
    log_path.parent.mkdir(exist_ok=True)
    try:
        with open(log_path, "w", encoding="utf-8") as logf:
            proc = subprocess.run(
                [python, "-m", "deephys.pipeline.worker", str(folder), stage_name, result],
                env=dict(os.environ) if env is None else dict(env), stdout=logf,
                stderr=subprocess.STDOUT)
        text = Path(result).read_text(encoding="utf-8")
        payload = json.loads(text) if text.strip() else {
            "ok": False, "error": f"worker exited with code {proc.returncode}"}
    finally:
        os.unlink(result)
    if not payload.get("ok"):
        raise RuntimeError(f"{payload.get('error')} (log: {log_path})")
    return payload["outputs"]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="deephys.pipeline.worker")
    p.add_argument("folder", type=Path)
    p.add_argument("stage")
    p.add_argument("result", type=Path)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        outputs = run_stage(args.folder, args.stage)
        args.result.write_text(json.dumps({"ok": True, "outputs": outputs}, allow_nan=False),
                               encoding="utf-8")
        return 0
    except Exception as err:  # reported to the runner, which records it in the manifest
        args.result.write_text(json.dumps({"ok": False, "error": f"{type(err).__name__}: {err}",
                                           "traceback": traceback.format_exc()}),
                               encoding="utf-8")
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
