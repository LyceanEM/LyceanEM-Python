"""
Check a prebuilt gallery: is every example built and current, is every interactive scene usable?

Usage (from the repository root)::

    python docs/check_gallery.py                          # the gallery in docs/source
    python docs/check_gallery.py --html docs/_build/html  # also the built pages
    python docs/check_gallery.py --require-complete       # every example must be current
    python docs/check_gallery.py --changes                # what changed since the figures were made

An example is *current* when the checksum Sphinx-Gallery saved with its
output (``auto_examples/<name>.py.md5``) matches the script now: that is the
test Sphinx-Gallery itself uses to reuse the output instead of running the
script. *Stale* examples show their code without figures on Read the Docs
until the gallery is rebuilt. ``--changes`` lists changes in ``lyceanem/``
and in the examples since the last full build recorded in
``auto_examples/BUILD_INFO.json``: those can move results without changing
any checksum.

Exit status 1 when something is broken (a missing or unreadable scene, a
scene over the size limit, a page whose viewer or scene is missing), or with
``--require-complete`` when any example is not current. ``--summary FILE``
appends the report as Markdown (for ``$GITHUB_STEP_SUMMARY``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "docs" / "source"
EXAMPLES = SOURCE / "examples"
GALLERY = SOURCE / "auto_examples"
FIGURES = SOURCE / "_figures"
WATCHED = ("lyceanem", "docs/source/examples", "docs/make_figures.py")

_VIEWER = re.compile(r"^\s*\.\. offlineviewer::\s*(\S+)\s*$", re.MULTILINE)
_IFRAME = re.compile(r"<iframe src=['\"]([^'\"?]+)\?fileURL=([^'\"]+)['\"]")
_RUN_TIME = re.compile(r"Total running time of the script:\*\*\s*\(\s*(\d+)\s*minutes\s*([\d.]+)\s*seconds")


def md5_text(path: Path) -> str:
    """The checksum Sphinx-Gallery keeps for an example (text mode: line endings do not count)."""
    content = Path(path).read_text(errors="surrogateescape", encoding="utf-8")
    return hashlib.md5(content.encode(errors="surrogateescape", encoding="utf-8")).hexdigest()


@dataclass
class Example:
    name: str
    state: str                       # "current", "stale" or "not built"
    figures: int = 0
    interactive: int = 0
    seconds: float | None = None
    problems: list = field(default_factory=list)


def is_absolute(ref: str) -> bool:
    """An absolute path on any system (``C:\\...``, ``\\\\server\\...`` or ``/...``)."""
    return PureWindowsPath(ref).is_absolute() or bool(PureWindowsPath(ref).drive) \
        or PurePosixPath(ref).is_absolute()


def _scene_problems(scene: Path, max_bytes: int) -> list:
    if not scene.is_file():
        return [f"scene missing: {scene}"]
    out = []
    if not zipfile.is_zipfile(scene):
        out.append(f"scene is not a vtk.js archive: {scene}")
    if scene.stat().st_size > max_bytes:
        out.append(f"scene {scene.stat().st_size / 2**20:.1f} MB over the "
                   f"{max_bytes / 2**20:.1f} MB limit: {scene}")
    return out


def _run_seconds(gallery: Path, stem: str) -> float | None:
    cost = gallery / f"{stem}.cost.json"
    try:
        return float(json.loads(cost.read_text())["time"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        m = _RUN_TIME.search((gallery / f"{stem}.rst").read_text(encoding="utf-8"))
    except OSError:
        return None
    return 60 * int(m.group(1)) + float(m.group(2)) if m else None


def examples_status(examples: Path = EXAMPLES, gallery: Path = GALLERY,
                    max_bytes: int = 8 * 2**20) -> list[Example]:
    """One :class:`Example` per gallery script, in file order."""
    out = []
    for src in sorted(Path(examples).glob("*.py")):
        md5 = Path(gallery) / f"{src.name}.md5"
        if not md5.is_file():
            ex = Example(src.stem, "not built")
        elif md5.read_text().strip() != md5_text(src):
            ex = Example(src.stem, "stale")
        else:
            ex = Example(src.stem, "current")
        images = Path(gallery) / "images"
        ex.figures = sum(1 for p in images.glob(f"sphx_glr_{src.stem}_[0-9][0-9][0-9].*")
                         if p.suffix in (".png", ".gif"))
        rst = Path(gallery) / f"{src.stem}.rst"
        if rst.is_file():
            for ref in _VIEWER.findall(rst.read_text(encoding="utf-8")):
                ex.interactive += 1
                if is_absolute(ref):
                    ex.problems.append(f"scene path is absolute ({ref}): only the computer that "
                                       "built the gallery can find it; rebuild with "
                                       "docs/prebuild.py --full")
                    continue
                ex.problems += _scene_problems((rst.parent / ref).resolve(), max_bytes)
        ex.seconds = _run_seconds(Path(gallery), src.stem)
        out.append(ex)
    return out


def figures_status(figures: Path = FIGURES, max_bytes: int = 8 * 2**20) -> tuple[list, list]:
    """``(names, problems)`` for the user-guide figures made by docs/make_figures.py."""
    names, problems = [], []
    for png in sorted(Path(figures).glob("*.png")):
        names.append(png.stem)
        scene = png.with_suffix(".vtksz")
        if scene.is_file():
            problems += _scene_problems(scene, max_bytes)
    for scene in sorted(Path(figures).glob("*.vtksz")):
        if not scene.with_suffix(".png").is_file():
            problems.append(f"scene without its image: {scene}")
    return names, problems


def html_status(html: Path) -> tuple[int, list]:
    """``(viewers, problems)``: every interactive viewer in the built pages finds its scene."""
    count, problems = 0, []
    for page in sorted(Path(html).rglob("*.html")):
        text = page.read_text(encoding="utf-8", errors="replace")
        for viewer, scene in _IFRAME.findall(text):
            count += 1
            viewer_path = (page.parent / viewer).resolve()
            scene_path = (viewer_path.parent / scene).resolve()
            if not viewer_path.is_file():
                problems.append(f"{page.relative_to(html)}: viewer page missing ({viewer})")
            if not scene_path.is_file():
                problems.append(f"{page.relative_to(html)}: scene missing ({scene})")
    return count, problems


def build_info(gallery: Path = GALLERY) -> dict:
    try:
        return json.loads((Path(gallery) / "BUILD_INFO.json").read_text())
    except (OSError, ValueError):
        return {}


def changes_since(commit: str, repo: Path = REPO) -> list[str] | None:
    """Files under WATCHED changed between ``commit`` and HEAD; None if git cannot tell."""
    if not commit:
        return None
    r = subprocess.run(["git", "diff", "--name-only", commit, "HEAD", "--", *WATCHED],
                       cwd=repo, capture_output=True, text=True)
    if r.returncode != 0:
        return None
    return [line for line in r.stdout.splitlines() if line.strip()]


def report(*, gallery: Path = GALLERY, examples: Path = EXAMPLES, figures: Path = FIGURES,
           html: Path | None = None, max_bytes: int = 8 * 2**20, require_complete: bool = False,
           changes: bool = False, min_interactive: int = 0) -> tuple[str, list, list]:
    """``(markdown, errors, warnings)``."""
    errors, warnings = [], []
    rows = examples_status(examples, gallery, max_bytes)
    lines = ["| Example | State | Figures | Interactive | Run time (s) |",
             "| --- | --- | --- | --- | --- |"]
    for ex in rows:
        secs = "" if ex.seconds is None else f"{ex.seconds:.0f}"
        lines.append(f"| {ex.name} | {ex.state} | {ex.figures} | {ex.interactive} | {secs} |")
        errors += [f"{ex.name}: {p}" for p in ex.problems]
        if ex.state != "current":
            msg = (f"{ex.name} is {ex.state}: its page shows code without figures until the "
                   f"gallery is rebuilt")
            (errors if require_complete else warnings).append(msg)
    total = sum(ex.seconds or 0 for ex in rows)
    n_int = sum(ex.interactive for ex in rows)
    if n_int < min_interactive:
        errors.append(f"{n_int} interactive scenes, expected at least {min_interactive}: were the "
                      "scenes exported? (trame-pyvista needs nest-asyncio2: "
                      "pip install -e \".[docs]\")")
    n_fig = sum(ex.figures for ex in rows)
    head = [f"**Gallery:** {len(rows)} examples, {n_fig} figures, {n_int} interactive, "
            f"{total / 60:.1f} min of run time."]
    names, fig_problems = figures_status(figures, max_bytes)
    errors += fig_problems
    head.append(f"**User-guide figures:** {len(names)} ({', '.join(names) or 'none'}).")
    if html is not None:
        n_view, html_problems = html_status(Path(html))
        errors += html_problems
        head.append(f"**Built pages:** {n_view} interactive viewers.")
    info = build_info(gallery)
    if info:
        head.append(f"**Built:** commit {info.get('commit', '?')[:10]} on {info.get('date', '?')}, "
                    f"engine {info.get('engine', '?')} {info.get('device', '')}".rstrip() + ".")
    if changes:
        base = info.get("full_commit") or info.get("commit", "")
        changed = changes_since(base)
        if changed is None:
            warnings.append("could not compare with the commit the figures were made from "
                            f"({base[:10] or 'unknown'}); is it in this clone?")
        elif changed:
            shown = ", ".join(changed[:12]) + (" ..." if len(changed) > 12 else "")
            warnings.append(f"{len(changed)} files changed since the last full gallery build "
                            f"({base[:10]}): {shown}. Rebuild with "
                            "`python docs/prebuild.py --full` if results may have moved.")
    text = "\n\n".join(["\n".join(head), "\n".join(lines)])
    if errors:
        text += "\n\n**Errors**\n\n" + "\n".join(f"- {e}" for e in errors)
    if warnings:
        text += "\n\n**Warnings**\n\n" + "\n".join(f"- {w}" for w in warnings)
    return text, errors, warnings


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip(),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gallery", type=Path, default=GALLERY)
    ap.add_argument("--html", type=Path, help="built HTML to check too (docs/_build/html)")
    ap.add_argument("--max-mb", type=float, default=8.0, help="largest scene allowed (MB)")
    ap.add_argument("--require-complete", action="store_true",
                    help="fail unless every example is current")
    ap.add_argument("--changes", action="store_true",
                    help="report changes since the last full build")
    ap.add_argument("--summary", type=Path, help="append the report as Markdown to this file")
    args = ap.parse_args(argv)
    text, errors, _ = report(gallery=args.gallery, html=args.html,
                             max_bytes=int(args.max_mb * 2**20),
                             require_complete=args.require_complete, changes=args.changes)
    print(text)
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as f:
            f.write("## Documentation gallery\n\n" + text + "\n")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
