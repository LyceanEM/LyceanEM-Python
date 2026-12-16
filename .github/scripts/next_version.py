"""
The version the next release from master gets, printed as GitHub Actions outputs.

Usage (publish.yml runs it)::

    python .github/scripts/next_version.py --series 0.2 >> "$GITHUB_OUTPUT"

prints ``version=0.2.3``, ``tag=v0.2.3`` and ``reuse=false``. The rules:

* The commit already carries a tag of the series (a re-run of a release
  whose tag was pushed): that version again, ``reuse=true``.
* Otherwise the next patch of the series, one above every ``vX.Y.*`` tag and
  every X.Y.* release on PyPI; ``X.Y.0`` when the series has none yet. So
  with ``--series 0.2`` and the latest tag v0.1.131, the first release is
  0.2.0. PyPI is asked too, so a version published but never tagged is not
  used twice.
* A series older than the newest release (``--series 0.2`` after 0.3.0) is
  an error: raise the series instead.

Only plain X.Y.Z versions count; .devN builds and other tags are ignored.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import urllib.error
import urllib.request

_PLAIN = re.compile(r"v?(\d+)\.(\d+)\.(\d+)")


def parse(text: str) -> tuple[int, int, int] | None:
    m = _PLAIN.fullmatch(text.strip())
    return tuple(int(g) for g in m.groups()) if m else None


def parse_series(text: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)\.(\d+)", text.strip())
    if not m:
        raise ValueError(f"series must look like 0.2, got {text!r}")
    return int(m.group(1)), int(m.group(2))


def next_version(series: str, existing: list[str], at_head: list[str] = ()) -> tuple[str, bool]:
    """``(version, reuse)`` for the next release of ``series`` given the versions that exist."""
    major, minor = parse_series(series)
    head = sorted(v for v in map(parse, at_head) if v and v[:2] == (major, minor))
    if head:
        return "{}.{}.{}".format(*head[-1]), True
    known = [v for v in map(parse, existing) if v]
    newest = max(known, default=None)
    if newest and newest[:2] > (major, minor):
        raise ValueError(f"series {series} is older than the newest release "
                         f"{'.'.join(map(str, newest))}: raise the series")
    patches = [v[2] for v in known if v[:2] == (major, minor)]
    return f"{major}.{minor}.{max(patches) + 1 if patches else 0}", False


def git_tags(*args: str) -> list[str]:
    out = subprocess.run(["git", "tag", "--list", "v*", *args], capture_output=True, text=True,
                         check=True).stdout
    return [t for t in out.split() if t]


def pypi_versions(project: str) -> list[str]:
    url = f"https://pypi.org/pypi/{project}/json"
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return list(json.load(r).get("releases", {}))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:                       # not on PyPI yet
            return []
        raise


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    ap.add_argument("--series", required=True, help="major.minor, e.g. 0.2")
    ap.add_argument("--project", default="lyceanem", help="PyPI project to check")
    ap.add_argument("--no-pypi", action="store_true", help="use the git tags only")
    args = ap.parse_args(argv)
    existing = git_tags() + ([] if args.no_pypi else pypi_versions(args.project))
    version, reuse = next_version(args.series, existing, git_tags("--points-at", "HEAD"))
    print(f"version={version}\ntag=v{version}\nreuse={'true' if reuse else 'false'}")
    print(f"next_version: {'re-using' if reuse else 'releasing'} {version} (series {args.series})",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
