import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, strategies as st

from deephys.config.schema import dump_config, load_config, resolve_config
from deephys.pipeline.hashing import canonical_json, stable_hash
from deephys.pipeline.manifest import Manifest, StageStatus, file_identity
from deephys.pipeline.paths import PathMapper, RootedPath
from deephys.pipeline.rng import int_seed, make_rng
from deephys.pipeline.stages import Stage, run_well


# ---- hashing ------------------------------------------------------------------------------
def test_hash_ignores_dict_order():
    assert stable_hash({"a": 1, "b": [1, 2]}) == stable_hash({"b": [1, 2], "a": 1})


def test_hash_distinguishes_int_and_float():
    assert stable_hash({"x": 1}) != stable_hash({"x": 1.0})


def test_hash_handles_numpy_nan_and_paths():
    a = {"v": np.float64("nan"), "n": np.int32(3), "arr": np.arange(4.0).reshape(2, 2),
         "p": Path("a") / "b"}
    b = {"v": float("nan"), "n": 3, "arr": np.arange(4.0).reshape(2, 2), "p": "a/b"}
    assert stable_hash(a) == stable_hash(b)
    assert "__nan__" in canonical_json(a)


def test_hash_dataclass_equals_dict():
    @dataclass(frozen=True)
    class P:
        a: int
        b: float

    assert stable_hash(P(1, 2.0)) == stable_hash({"a": 1, "b": 2.0})


def test_hash_known_value():
    # Guards the encoding: changing it would invalidate every cache key and stored ID.
    assert stable_hash({"b": [1, 2.5, None], "a": "µ"}, length=64) == (
        __import__("hashlib").sha256('{"a":"µ","b":[1,2.5,null]}'.encode()).hexdigest())


@given(st.dictionaries(st.text(), st.one_of(st.integers(), st.floats(allow_nan=True),
                                            st.text(), st.none())))
def test_hash_deterministic(d):
    assert stable_hash(d) == stable_hash(dict(reversed(list(d.items()))))


def test_hash_rejects_unknown_types():
    with pytest.raises(TypeError):
        stable_hash({"x": object()})


# ---- rng ----------------------------------------------------------------------------------
def test_rng_streams_independent_of_other_wells():
    a1 = make_rng(7, "well_A", "bootstrap").random(5)
    make_rng(7, "well_B", "bootstrap").random(5)  # another well in between
    a2 = make_rng(7, "well_A", "bootstrap").random(5)
    np.testing.assert_array_equal(a1, a2)
    assert not np.allclose(a1, make_rng(7, "well_B", "bootstrap").random(5))
    assert not np.allclose(a1, make_rng(8, "well_A", "bootstrap").random(5))


def test_int_seed_range():
    s = int_seed(0, "x")
    assert 0 <= s < 2**32 and s == int_seed(0, "x")


# ---- paths --------------------------------------------------------------------------------
ROOTS = {"group": {"windows": r"S:\group\lab02", "linux": "/net/server/export/group/lab"}}


def test_path_mapping_between_platforms():
    lin = PathMapper(ROOTS, platform="linux")
    win = PathMapper(ROOTS, platform="windows")
    rp = win.to_rooted(r"S:\group\lab02\data\chip1\rec.raw.h5")
    assert rp == RootedPath("group", "data/chip1/rec.raw.h5")
    assert lin.remap(r"s:\GROUP\lab02\data\x.h5").as_posix().endswith("/group/lab/data/x.h5")
    assert win.to_rooted("/net/server/export/group/lab/data/x.h5").rel == "data/x.h5"


def test_path_mapping_picks_most_specific_root():
    m = PathMapper({"a": {"linux": "/data"}, "b": {"linux": "/data/sub"}}, platform="linux")
    assert m.to_rooted("/data/sub/f").root == "b"
    with pytest.raises(ValueError):
        m.to_rooted("/other/f")
    with pytest.raises(KeyError):
        PathMapper(m.roots, platform="windows").resolve(RootedPath("a", "f"))


# ---- config -------------------------------------------------------------------------------
def test_config_defaults_and_preset():
    c = resolve_config()
    assert c.curation.accepted_types == (1, 2) and not c.curation.require_ks_good
    p = resolve_config(preset="strict_curation")
    assert p.curation.accepted_types == (1,) and p.curation.require_ks_good
    assert p.preset == "strict_curation"
    m = resolve_config(preset="mea_bombcell")
    assert m.curation == c.curation


def test_config_bombcell_params(tmp_path):
    from deephys.config.schema import MEA_BOMBCELL_PARAMS, RunConfig

    c = resolve_config()
    assert c.curation.bombcell_params == "mea"
    assert c.curation.bombcell_params_file == MEA_BOMBCELL_PARAMS and MEA_BOMBCELL_PARAMS.is_file()
    # the name, not the installation path, is stored with the project
    dumped = json.loads(json.dumps(dump_config(c)))
    assert dumped["curation"]["bombcell_params"] == "mea"
    assert RunConfig.model_validate(dumped).curation.bombcell_params_file == MEA_BOMBCELL_PARAMS
    d = resolve_config(preset="bombcell_defaults")
    assert d.curation.bombcell_params is None and d.curation.bombcell_params_file is None
    assert resolve_config({"curation": {"bombcell_params": None}}).curation.bombcell_params_file is None
    f = tmp_path / "bc.json"
    u = resolve_config({"curation": {"bombcell_params": str(f)}})
    assert u.curation.bombcell_params_file == f


def test_cli_localize_keeps_named_bombcell_params():
    from types import SimpleNamespace

    from deephys.cli import _localize

    args = SimpleNamespace()
    assert _localize(resolve_config(), args).curation.bombcell_params == "mea"
    assert _localize(resolve_config(preset="bombcell_defaults"), args).curation.bombcell_params is None


def test_config_rejects_unknown_keys_and_bad_values(tmp_path):
    with pytest.raises(ValueError):
        resolve_config({"sorting": {"presett": "hdmea"}})
    with pytest.raises(ValueError):
        resolve_config({"curation": {"accepted_types": [7]}})
    with pytest.raises(ValueError):
        resolve_config(preset="nope")
    f = tmp_path / "c.yaml"
    f.write_text("analyze:\n  waveform_source: analyzer\n")
    c = load_config(f)
    assert c.analyze.waveform_source == "analyzer"
    json.dumps(dump_config(c))  # serialisable


# ---- manifest and stages -----------------------------------------------------------------
def _stages(calls):
    def mk(name):
        def fn(ctx):
            calls.append(name)
            return {"n": len(calls), "up": sorted(ctx.upstream_outputs)}
        return fn

    return [
        Stage("sort", "1", mk("sort"), params=lambda c: c["sort"]),
        Stage("curate", "1", mk("curate"), ("sort",), params=lambda c: c["curate"]),
        Stage("features", "1", mk("features"), ("curate",), params=lambda c: c["feat"]),
    ]


def test_run_well_skips_current_and_reruns_downstream(tmp_path):
    calls = []
    cfg = {"sort": {"th": 7}, "curate": {"x": 1}, "feat": {"bin": 1}}
    run_well("w1", tmp_path, _stages(calls), cfg)
    assert calls == ["sort", "curate", "features"]
    run_well("w1", tmp_path, _stages(calls), cfg)
    assert calls == ["sort", "curate", "features"]  # all current
    cfg["curate"] = {"x": 2}
    run_well("w1", tmp_path, _stages(calls), cfg)
    assert calls[3:] == ["curate", "features"]
    m = Manifest.load(tmp_path)
    assert all(r.status is StageStatus.DONE for r in m.stages.values())
    assert m.stages["features"].outputs["up"] == ["curate"]


def test_run_well_records_failure(tmp_path):
    def boom(ctx):
        raise RuntimeError("no GPU")

    stages = [Stage("sort", "1", boom), Stage("curate", "1", lambda c: {}, ("sort",))]
    m = run_well("w1", tmp_path, stages, {})
    assert m.stages["sort"].status is StageStatus.FAILED
    assert "no GPU" in m.stages["sort"].error
    assert "curate" not in m.stages


def test_run_well_external_and_version_bump(tmp_path):
    calls = []
    stages = _stages(calls)[1:]
    cfg = {"curate": {}, "feat": {}}
    run_well("w1", tmp_path, stages, cfg, external={"sort": {"folder": "ks"}})
    run_well("w1", tmp_path, stages, cfg, external={"sort": {"folder": "ks2"}})
    assert calls == ["curate", "features", "curate", "features"]
    bumped = [stages[0], Stage("features", "2", stages[1].fn, ("curate",), stages[1].params)]
    run_well("w1", tmp_path, bumped, cfg, external={"sort": {"folder": "ks2"}})
    assert calls[-1] == "features" and len(calls) == 5


def test_manifest_well_mismatch(tmp_path):
    Manifest("w1").save(tmp_path)
    with pytest.raises(ValueError):
        Manifest.load_or_create(tmp_path, "w2")


def test_file_identity(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    ident = file_identity(f, content_hash=True, extra={"fs": 10000})
    assert ident["size"] == 3 and ident["header"] == {"fs": 10000}
    assert len(ident["sha256"]) == 64


def test_cli_config(capsys):
    from deephys.cli import main

    assert main(["config", "--preset", "strict_curation"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["curation"]["require_ks_good"] is True
    assert not math.isnan(out["analyze"]["highpass_hz"])


def test_file_identity_with_content_hash_ignores_mtime(tmp_path):
    import os

    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    first = file_identity(f, content_hash=True)
    os.utime(f, (1_000_000, 1_000_000))
    assert file_identity(f, content_hash=True) == first
    assert "mtime_ns" in file_identity(f)


def test_bombcell_params_identity_is_content_only(tmp_path):
    """A reinstall, a copy or other line endings of the same parameter file keep the curate key."""
    import os

    from deephys.config.schema import MEA_BOMBCELL_PARAMS
    from deephys.pipeline.workflow import _params_file_identity

    text = MEA_BOMBCELL_PARAMS.read_text(encoding="utf-8")
    copy = tmp_path / "copy.json"
    copy.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
    os.utime(copy, (1_000_000, 1_000_000))
    assert _params_file_identity(copy) == _params_file_identity(MEA_BOMBCELL_PARAMS)
    changed = tmp_path / "changed.json"
    params = json.loads(text)
    params[next(iter(params))] = "changed"
    changed.write_text(json.dumps(params), encoding="utf-8")
    assert _params_file_identity(changed) != _params_file_identity(MEA_BOMBCELL_PARAMS)


def test_manifest_records_segments_of_prepare():
    m = Manifest("w1")
    m.start("prepare", "k")
    table = {"segments": [{"index": 0, "start_frame": 0, "n_frames": 10}]}
    m.finish("prepare", {"segments": table})
    assert m.segments == table["segments"]
    assert Manifest.from_dict(m.to_dict()).segments == table["segments"]
