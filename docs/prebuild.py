"""
Build the documentation's figures on this computer, check them, and publish them for Read the Docs.

Usage (from the repository root)::

    python docs/prebuild.py --full                       # every example, from scratch
    python docs/prebuild.py                              # only examples changed since the last run
    python docs/prebuild.py --examples "0[19]_"          # just these, while trying things out
    python docs/prebuild.py --full --publish             # build, check, push to docs-gallery
    python docs/prebuild.py --full --publish --tag v0.2.0
    python docs/prebuild.py --serve                      # build, then preview at localhost:8000

What it does, in order:

1. Refuses to run on uncommitted changes to ``lyceanem/`` or the docs (the
   figures are stamped with a commit, so they must come from one), unless
   ``--allow-dirty``; publishing always needs a clean tree.
2. Checks the installed versions against the ``docs`` extra in pyproject.toml.
   Read the Docs installs the same extra, and its vtk.js viewer has to read
   the scenes exported here.
3. Picks the engine (``--engine``, default ``numpy``; ``drjit`` first runs
   ``tests/test_engines.py`` against NumPy and stops if it fails).
4. Writes ``docs/source/auto_examples/BUILD_INFO.json`` (commit, date,
   engine, versions), shown at the top of the gallery page.
5. Makes the user-guide figures (``docs/make_figures.py``).
6. Runs Sphinx with the examples on (``LYCEANEM_RUN_EXAMPLES=1``), into
   ``docs/_build/html``; warnings go to ``docs/_build/warnings.txt``.
   Sphinx-Gallery runs only the examples whose scripts changed since their
   last successful run; ``--full`` deletes the old output first so every
   example runs (do that after changes in ``lyceanem/`` that can move results,
   and before every release).
7. Checks the result (``docs/check_gallery.py``).
8. ``--publish``: copies ``docs/source/auto_examples`` and
   ``docs/source/_figures`` into a fresh one-commit repository and force-pushes
   it to the branch ``docs-gallery`` (and with ``--tag vX.Y.Z`` to the tag
   ``gallery-vX.Y.Z``), then asks Read the Docs to rebuild if ``RTD_TOKEN``
   is set. Nothing on your own branches changes.
9. ``--serve``: serves ``docs/_build/html`` at http://localhost:8000 (the
   interactive tabs need a web server; they stay blank when the files are
   opened directly). Ctrl+C stops it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import functools
import http.server
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / "docs"
SOURCE = DOCS / "source"
GALLERY = SOURCE / "auto_examples"
FIGURES = SOURCE / "_figures"
BUILD = DOCS / "_build"
HTML = BUILD / "html"
BRANCH = "docs-gallery"
TAG_PREFIX = "gallery-"
WATCHED = ["lyceanem", "docs/source", "docs/make_figures.py", "pyproject.toml"]
VERSIONED = ["lyceanem", "numpy", "scipy", "pyvista", "vtk", "trame-pyvista", "trame-vtk",
             "sphinx", "sphinx-gallery", "sphinx-design", "drjit", "mitsuba"]
RTD_PROJECT = "lyceanem-python"

sys.path.insert(0, str(DOCS))
import check_gallery  # noqa: E402


def say(msg: str) -> None:
    print(f"prebuild: {msg}", flush=True)


def fail(msg: str) -> int:
    print(f"prebuild: ERROR: {msg}", file=sys.stderr, flush=True)
    return 1


def git(*args, check=True, cwd=REPO) -> str:
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


# ---------------------------------------------------------------- 1. repository state
def dirty_files() -> list[str]:
    # not git(): its strip() would eat the leading space of the first " M path" line
    out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--", *WATCHED],
                         cwd=REPO, capture_output=True, text=True, check=True).stdout
    ignored_prefixes = ("docs/source/auto_examples", "docs/source/_figures",
                        "docs/source/sg_execution_times.rst", "docs/source/api/generated",
                        "docs/source/gen_modules")
    files = [line[3:] for line in out.splitlines()]
    return [f for f in files if not f.startswith(ignored_prefixes)]


# ---------------------------------------------------------------- 2. versions
def installed_versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version
    out = {}
    for name in VERSIONED:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            pass
    return out


def docs_requirements() -> list[str]:
    try:
        import tomllib
    except ImportError:                              # Python 3.10
        try:
            import tomli as tomllib
        except ImportError:
            return []
    data = tomllib.loads((REPO / "pyproject.toml").read_text())
    return list(data["project"]["optional-dependencies"].get("docs", []))


def version_problems(versions: dict) -> list[str]:
    from packaging.requirements import Requirement
    problems = []
    for text in docs_requirements():
        req = Requirement(text)
        have = versions.get(req.name)
        if have is None:
            try:
                from importlib.metadata import version
                have = version(req.name)
            except Exception:
                problems.append(f"{req.name} is not installed (pip install -e \".[docs]\")")
                continue
        if req.specifier and not req.specifier.contains(have, prereleases=True):
            problems.append(f"{req.name} {have} does not satisfy {req.specifier}")
    return problems


# ---------------------------------------------------------------- 3. engine
def engine_record(name: str) -> dict:
    os.environ["LYCEANEM_ENGINE"] = name
    import lyceanem as lem
    eng = lem.get_engine("auto")
    return {"engine": eng.name, "precision": eng.precision, "device": eng.detail or ""}


def check_drjit() -> bool:
    import importlib.util
    if importlib.util.find_spec("pytest") is None:
        say("pytest is not installed (pip install -e \".[test]\"), so Dr.Jit cannot be checked")
        return False
    say("checking Dr.Jit against NumPy (tests/test_engines.py) before using it")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_engines.py"], cwd=REPO)
    return r.returncode == 0


# ---------------------------------------------------------------- 4-7. build and check
def rmtree(path: Path) -> None:
    """Delete a folder, read-only files included (git makes its objects read-only)."""
    def writable(func, target, _exc):
        os.chmod(target, stat.S_IWRITE)
        func(target)
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=writable)
    else:
        shutil.rmtree(path, onerror=writable)


def clean_outputs() -> None:
    for path in (GALLERY, FIGURES, BUILD, SOURCE / "sg_execution_times.rst"):
        if path.is_dir():
            rmtree(path)
        elif path.exists():
            path.unlink()


def write_build_info(record: dict) -> None:
    GALLERY.mkdir(parents=True, exist_ok=True)
    (GALLERY / "BUILD_INFO.json").write_text(json.dumps(record, indent=2) + "\n")


def run_sphinx(env: dict) -> int:
    BUILD.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "sphinx", "-b", "html", str(SOURCE), str(HTML),
           "-w", str(BUILD / "warnings.txt")]
    say("running Sphinx with the examples on: " + " ".join(cmd[2:]))
    return subprocess.run(cmd, cwd=REPO, env=env).returncode


# ---------------------------------------------------------------- 8. publish
def _ignore(directory, names):
    return [n for n in names if n.endswith(".zip") or n in ("__pycache__", ".ipynb_checkpoints")]


def publish(record: dict, remote: str, tag: str | None) -> int:
    url = git("remote", "get-url", remote)
    name = git("config", "user.name", check=False) or "LyceanEM documentation"
    email = git("config", "user.email", check=False) or "docs@lyceanem.invalid"
    tmp = Path(tempfile.mkdtemp(prefix="lyceanem-gallery-"))
    try:
        for src in (GALLERY, FIGURES):
            if src.is_dir():
                shutil.copytree(src, tmp / src.relative_to(REPO), ignore=_ignore)
        (tmp / "README.md").write_text(
            "# LyceanEM documentation gallery\n\n"
            "Prebuilt output of the documentation's examples and figures, made by "
            "`docs/prebuild.py --publish` on the developer's computer and read by Read the Docs "
            "through `docs/fetch_gallery.py`. One commit, replaced on every publish: do not "
            "edit or merge it.\n\n"
            f"Built from commit {record['commit']} on {record['date']} with the "
            f"{record['engine']} engine.\n")
        size = sum(p.stat().st_size for p in tmp.rglob("*") if p.is_file())
        say(f"publishing {size / 2**20:.1f} MB to {remote}/{BRANCH}"
            + (f" and tag {TAG_PREFIX}{tag}" if tag else ""))
        if size > 200 * 2**20:
            say("warning: over 200 MB; consider LYCEANEM_MAX_SCENE_MB or coarser example meshes")
        git("init", "-q", cwd=tmp)
        git("add", "-A", "-f", cwd=tmp)
        git("-c", f"user.name={name}", "-c", f"user.email={email}", "commit", "-q", "-m",
            f"Gallery for {record['commit'][:10]} ({record['engine']}, {record['date']})", cwd=tmp)
        git("push", "--force", url, f"HEAD:refs/heads/{BRANCH}", cwd=tmp)
        if tag:
            git("push", "--force", url, f"HEAD:refs/tags/{TAG_PREFIX}{tag}", cwd=tmp)
    finally:
        rmtree(tmp)
    say(f"published. Read the Docs picks it up at its next build of the branch"
        + (f" and of {tag}" if tag else "") + ".")
    return 0


def trigger_read_the_docs(project: str, version: str) -> None:
    token = os.environ.get("RTD_TOKEN")
    if not token:
        say("RTD_TOKEN not set: start the Read the Docs build from its dashboard "
            f"(project {project}, version {version}) to show the new figures now.")
        return
    req = urllib.request.Request(
        f"https://readthedocs.org/api/v3/projects/{project}/versions/{version}/builds/",
        method="POST", headers={"Authorization": f"Token {token}"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            say(f"Read the Docs build of {version} started (HTTP {r.status}).")
    except urllib.error.URLError as exc:
        say(f"could not start the Read the Docs build ({exc}); start it from the dashboard.")


# ---------------------------------------------------------------- 9. serve
def serve(port: int) -> None:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(HTML))
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as httpd:
        say(f"serving docs/_build/html at http://localhost:{port}/auto_examples/index.html "
            "(Ctrl+C stops)")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


# ---------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip(),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true",
                    help="delete earlier output first, so every example runs")
    ap.add_argument("--examples", metavar="REGEX",
                    help="run only examples whose path matches (others keep earlier output)")
    ap.add_argument("--engine", choices=("numpy", "drjit", "auto"), default="numpy")
    ap.add_argument("--no-engine-check", action="store_true",
                    help="with --engine drjit, skip tests/test_engines.py")
    ap.add_argument("--no-figures", action="store_true",
                    help="keep the existing user-guide figures")
    ap.add_argument("--interactive-maps", action="store_true",
                    help="give azimuth-elevation maps an interactive tab too")
    ap.add_argument("--max-mb", type=float, default=8.0,
                    help="scenes larger than this stay static (default 8)")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="build with uncommitted changes (cannot be published)")
    ap.add_argument("--ignore-versions", action="store_true",
                    help="build even if installed versions differ from the docs extra")
    ap.add_argument("--publish", action="store_true", help="push the result to docs-gallery")
    ap.add_argument("--tag", metavar="vX.Y.Z",
                    help="with --publish: also tag it gallery-vX.Y.Z for that release's docs")
    ap.add_argument("--remote", default="origin")
    ap.add_argument("--rtd-version", default="latest",
                    help="Read the Docs version to rebuild after publishing (needs RTD_TOKEN)")
    ap.add_argument("--serve", action="store_true", help="serve the result at localhost")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--summary", type=Path, help="append the check report to this file")
    args = ap.parse_args(argv)
    t0 = time.time()

    if args.tag and not args.publish:
        return fail("--tag needs --publish")
    if args.publish and (args.examples or args.allow_dirty):
        return fail("--publish needs every example built from a clean tree: "
                    "drop --examples / --allow-dirty")

    # 1. repository
    commit = git("rev-parse", "HEAD")
    dirty = dirty_files()
    if dirty and not args.allow_dirty:
        return fail("uncommitted changes in " + ", ".join(dirty[:8])
                    + ("" if len(dirty) <= 8 else " ...")
                    + ". Commit them, or use --allow-dirty for a trial build.")
    say(f"commit {commit[:10]}" + (" with uncommitted changes" if dirty else ""))

    # 2. versions
    versions = installed_versions()
    problems = version_problems(versions)
    if problems:
        for p in problems:
            say(f"version: {p}")
        if not args.ignore_versions:
            return fail("installed versions do not match the docs extra: "
                        "pip install -e \".[docs]\" (or --ignore-versions for a trial build)")
    if "trame-vtk" not in versions:
        say("warning: trame is not installed, so no interactive scenes will be made")

    # 3. engine
    if args.engine == "drjit" and not args.no_engine_check and not check_drjit():
        return fail("Dr.Jit does not agree with NumPy here; use --engine numpy")
    try:
        engine = engine_record(args.engine)
    except Exception as exc:
        return fail(f"engine {args.engine!r} is not available: {exc}")
    say(f"engine {engine['engine']} ({engine['precision']}"
        + (f", {engine['device']}" if engine["device"] else "") + ")")

    # 4. build record (carry the last full build over an incremental run)
    previous = check_gallery.build_info(GALLERY)
    if args.full:
        say("--full: deleting earlier output")
        clean_outputs()
    today = dt.date.today().isoformat()
    full_run = args.full or (not previous and not args.examples)
    record = {
        "commit": commit, "dirty": bool(dirty), "date": today, **engine,
        "full_commit": commit if full_run else previous.get("full_commit", previous.get("commit")),
        "full_date": today if full_run else previous.get("full_date", previous.get("date")),
        "examples": args.examples or "all", "interactive_maps": args.interactive_maps,
        "max_scene_mb": args.max_mb, "versions": versions, "python": sys.version.split()[0],
        "status": "building",
    }
    write_build_info(record)

    # 5. user-guide figures
    if not args.no_figures:
        say("making the user-guide figures")
        r = subprocess.run([sys.executable, str(DOCS / "make_figures.py")], cwd=REPO,
                           env={**os.environ, "LYCEANEM_ENGINE": args.engine})
        if r.returncode != 0:
            return fail("docs/make_figures.py failed (see above)")

    # 6. Sphinx with the examples on
    env = {**os.environ, "LYCEANEM_RUN_EXAMPLES": "1", "LYCEANEM_ABORT_ON_ERROR": "1",
           "LYCEANEM_ENGINE": args.engine, "LYCEANEM_MAX_SCENE_MB": str(args.max_mb),
           "LYCEANEM_INTERACTIVE_MAPS": "1" if args.interactive_maps else "0"}
    if args.examples:
        env["LYCEANEM_EXAMPLES"] = args.examples
    if run_sphinx(env) != 0:
        record["status"] = "failed"
        write_build_info(record)
        return fail("Sphinx failed (see above). Nothing was published.")
    record["status"] = "complete"
    write_build_info(record)

    # 7. check
    expect_scenes = 1 if ("trame-vtk" in versions and not args.examples) else 0
    text, errors, warnings = check_gallery.report(
        html=HTML, max_bytes=int(args.max_mb * 2**20), require_complete=args.publish,
        min_interactive=expect_scenes)
    print("\n" + text + "\n")
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as f:
            f.write("## Documentation gallery\n\n" + text + "\n")
    n_warn = sum(1 for _ in open(BUILD / "warnings.txt", encoding="utf-8")) \
        if (BUILD / "warnings.txt").is_file() else 0
    say(f"built in {(time.time() - t0) / 60:.1f} min; {n_warn} lines of Sphinx warnings "
        "in docs/_build/warnings.txt")
    if errors:
        return fail(f"{len(errors)} problems in the gallery (listed above). Nothing was published.")

    # 8. publish
    if args.publish:
        if dirty_files():
            return fail("the tree changed during the build; commit and run again")
        publish(record, args.remote, args.tag)
        trigger_read_the_docs(RTD_PROJECT, args.rtd_version)
        if args.tag:
            trigger_read_the_docs(RTD_PROJECT, args.tag)
    else:
        say("not published (add --publish to push it to docs-gallery)")

    # 9. preview
    if args.serve:
        serve(args.port)
    else:
        say(f"preview: python -m http.server -d docs/_build/html {args.port}, then open "
            f"http://localhost:{args.port}/auto_examples/index.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
