"""
Copy the published gallery into this checkout, so Sphinx can build without running the examples.

Usage (from the repository root)::

    python docs/fetch_gallery.py                 # the latest gallery (branch docs-gallery)
    python docs/fetch_gallery.py --ref v0.2.0    # the gallery published for a release, if any
    python docs/fetch_gallery.py --force         # replace a gallery you built yourself

``docs/prebuild.py --publish`` pushes the gallery (``docs/source/auto_examples``)
and the user-guide figures (``docs/source/_figures``) to the branch
``docs-gallery``, a single commit with no history of its own, and with
``--tag vX.Y.Z`` also to the tag ``gallery-vX.Y.Z``. This script fetches that
commit and checks those two folders out of it, without touching anything
else. Read the Docs runs it before every build (``.readthedocs.yml``), with
the tag or branch being built taken from ``READTHEDOCS_GIT_IDENTIFIER``: a
release finds its own ``gallery-<tag>``; everything else, ``docs-gallery``.

Nothing published yet, or no network: it says so and exits 0, and the
gallery shows code only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BRANCH = "docs-gallery"
TAG_PREFIX = "gallery-"
PATHS = ("docs/source/auto_examples", "docs/source/_figures")


def candidate_refs(name: str | None) -> list[str]:
    """Refs to try, best first: ``gallery-<name>`` for a release tag, then the branch."""
    refs = []
    if name and re.fullmatch(r"v?\d+(?:\.\d+)+(?:[.\-]?[A-Za-z]+\d*)?", name):
        refs.append(f"refs/tags/{TAG_PREFIX}{name}")
    refs.append(f"refs/heads/{BRANCH}")
    return refs


def _git(*args, check=False, capture=True):
    return subprocess.run(["git", *args], cwd=REPO, check=check, text=True,
                          capture_output=capture)


def fetch(name: str | None, remote: str = "origin", force: bool = False) -> int:
    existing = [p for p in PATHS if (REPO / p).exists() and any((REPO / p).iterdir())]
    if existing and not force:
        print(f"fetch_gallery: {', '.join(existing)} already exist; use --force to replace "
              "them with the published gallery.")
        return 1
    for ref in candidate_refs(name):
        r = _git("fetch", "--no-tags", remote, ref)
        if r.returncode == 0:
            break
        print(f"fetch_gallery: {ref} not found on {remote}")
    else:
        print("fetch_gallery: no published gallery; the examples will show their code only.")
        return 0
    present = _git("ls-tree", "-d", "--name-only", "FETCH_HEAD", "--", *PATHS).stdout.split()
    if not present:
        print(f"fetch_gallery: {ref} holds none of {', '.join(PATHS)}; nothing copied.")
        return 0
    for path in present:
        shutil.rmtree(REPO / path, ignore_errors=True)
        _git("checkout", "FETCH_HEAD", "--", path, check=True)
        _git("reset", "-q", "--", path)          # leave the index as it was (the paths are ignored)
    info = {}
    try:
        info = json.loads((REPO / PATHS[0] / "BUILD_INFO.json").read_text())
    except (OSError, ValueError):
        pass
    print(f"fetch_gallery: copied {', '.join(present)} from {ref} "
          f"(commit {info.get('commit', '?')[:10]}, {info.get('date', '?')}, "
          f"engine {info.get('engine', '?')}).")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip(),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", default=os.environ.get("READTHEDOCS_GIT_IDENTIFIER")
                    or os.environ.get("READTHEDOCS_VERSION"),
                    help="tag or branch being documented (default: Read the Docs' variables)")
    ap.add_argument("--remote", default="origin")
    ap.add_argument("--force", action="store_true", help="replace an existing local gallery")
    args = ap.parse_args(argv)
    on_ci = bool(os.environ.get("READTHEDOCS") or os.environ.get("CI"))
    return fetch(args.ref, args.remote, force=args.force or on_ci)


if __name__ == "__main__":
    sys.exit(main())
