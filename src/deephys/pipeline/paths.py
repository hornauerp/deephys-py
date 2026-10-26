"""Paths stored relative to named roots, mapped per operating system.

A manifest stores ``{"root": "group", "rel": "data/chip_01/rec.raw.h5"}`` instead of an
absolute path; the configuration maps each root to its location on each platform, e.g.
``/net/server/export/group`` on Linux and ``S:\\group`` on Windows.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath


def current_platform() -> str:
    """``"windows"``, ``"macos"`` or ``"linux"``."""
    if sys.platform.startswith("win"):
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    return "linux"


def _pure(path: str):
    # A drive letter or UNC prefix marks a Windows path, whatever platform reads it.
    if len(path) >= 2 and path[1] == ":" or path.startswith("\\\\"):
        return PureWindowsPath(path)
    return PurePosixPath(path)


@dataclass(frozen=True)
class RootedPath:
    root: str
    rel: str  # POSIX separators

    def to_dict(self) -> dict[str, str]:
        return {"root": self.root, "rel": self.rel}

    @classmethod
    def from_dict(cls, d: dict[str, str]) -> RootedPath:
        return cls(root=d["root"], rel=d["rel"])


class PathMapper:
    """Maps between absolute paths and :class:`RootedPath` using named roots.

    Parameters
    ----------
    roots
        ``{root_name: {platform: absolute_path}}``, platform being ``windows``, ``linux``
        or ``macos``. A root may be missing on some platforms.
    platform
        Platform to resolve for; defaults to the current one.
    """

    def __init__(self, roots: dict[str, dict[str, str]], platform: str | None = None):
        self.roots = {name: dict(locs) for name, locs in roots.items()}
        self.platform = platform or current_platform()

    def to_rooted(self, path: str | Path) -> RootedPath:
        """Express ``path`` relative to the most specific root that contains it."""
        p = _pure(str(path))
        best: tuple[int, str, tuple[str, ...]] | None = None
        for name, locs in self.roots.items():
            for loc in locs.values():
                base = _pure(loc)
                if type(base) is not type(p):
                    continue
                parts_p = [s.lower() for s in p.parts] if isinstance(p, PureWindowsPath) else list(p.parts)
                parts_b = [s.lower() for s in base.parts] if isinstance(base, PureWindowsPath) else list(base.parts)
                if parts_p[: len(parts_b)] == parts_b:
                    rel = p.parts[len(base.parts):]
                    if best is None or len(base.parts) > best[0]:
                        best = (len(base.parts), name, rel)
        if best is None:
            raise ValueError(f"No configured root contains {path}")
        return RootedPath(root=best[1], rel="/".join(best[2]))

    def resolve(self, rooted: RootedPath) -> Path:
        """Absolute path of ``rooted`` on this mapper's platform."""
        try:
            base = self.roots[rooted.root][self.platform]
        except KeyError:
            raise KeyError(
                f"Root {rooted.root!r} has no location for platform {self.platform!r}"
            ) from None
        return Path(base).joinpath(*PurePosixPath(rooted.rel).parts)

    def remap(self, path: str | Path) -> Path:
        """Translate an absolute path from any platform to this platform."""
        return self.resolve(self.to_rooted(path))


def localize(path: str | Path, mapper: PathMapper) -> Path:
    """``path`` on this platform: absolute paths of another platform go through the roots.

    Paths that are already native, relative, or under no configured root are returned
    unchanged.
    """
    p = _pure(str(path))
    native = PureWindowsPath if mapper.platform == "windows" else PurePosixPath
    if isinstance(p, native) or not p.is_absolute():
        return Path(path)
    try:
        return mapper.remap(path)
    except (ValueError, KeyError):
        return Path(path)
