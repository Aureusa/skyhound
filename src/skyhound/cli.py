"""``skyhound`` command-line interface.

Exposes the same library functions as the MCP server, for humans and scripts. The
``login`` / ``logout`` / ``auth-status`` commands are for people: they prompt for
secrets in the terminal so that passwords never pass through an AI agent.
"""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from collections.abc import Callable, Sequence

from skyhound import __version__
from skyhound.archives import archive_names, get_archive
from skyhound.core.auth import AuthMethod, Credentials, CredentialStore
from skyhound.core.errors import AgenticAstronomerError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="skyhound",
        description="Retrieve astronomical data from telescope archives.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    login = sub.add_parser(
        "login",
        help="store credentials for an archive (prompts for the password)",
        description="Store credentials for an archive. The password or token is read from "
        "the terminal (or stdin with --stdin), checked against the archive, then saved in "
        "the system keyring if one is available, otherwise in "
        "~/.config/skyhound/credentials.netrc (mode 600).",
    )
    login.add_argument("archive")
    login.add_argument("-u", "--username", help="username or e-mail (prompted if omitted)")
    login.add_argument(
        "--stdin", action="store_true", help="read the password/token from stdin (for scripts)"
    )
    login.add_argument(
        "--no-verify", action="store_true", help="save without test-logging in to the archive"
    )
    login.add_argument(
        "--store", choices=["auto", "keyring", "file"], default="auto", help="where to save"
    )

    logout = sub.add_parser("logout", help="delete stored credentials for an archive")
    logout.add_argument("archive")

    status = sub.add_parser(
        "auth-status", help="show which archives need a login and whether credentials exist"
    )
    status.add_argument("archive", nargs="?")

    batch = sub.add_parser(
        "batch-cutouts",
        help="cutouts for every source in a list (txt/table file or URL)",
        description="Make one cutout per source. The list can be a text file (RA Dec, "
        "sexagesimal, or names per line), a table (CSV, ECSV, FITS, VOTable) or a URL; RA/Dec "
        "columns are detected. Re-running resumes: finished cutouts are kept.",
    )
    batch.add_argument("sources", help="file path or URL")
    batch.add_argument("--archive", required=True)
    batch.add_argument("--size", type=float, required=True, help="cutout size in arcsec")
    batch.add_argument("--band", help="e.g. VIS (Euclid), DSS2-red (hips2fits), HST:F814W (MAST)")
    batch.add_argument("--out-dir")
    batch.add_argument("--name", help="batch folder name (default: derived from the inputs)")
    for col in ("ra-col", "dec-col", "id-col", "name-col"):
        batch.add_argument(f"--{col}")
    batch.add_argument("--max-objects", type=int, default=5000)
    batch.add_argument("--workers", type=int, default=4)
    batch.add_argument("--overwrite", action="store_true")
    batch.add_argument(
        "--background",
        choices=["local", "slurm"],
        help="run as a background job (slurm: sbatch with $SKYHOUND_SLURM_ARGS)",
    )

    psf = sub.add_parser(
        "psf",
        help="PSF image at a position (survey model, library or empirical from stars)",
        description="Save the PSF of an archive's band at a position as a FITS image "
        "(odd size, sum 1, peak centred). Euclid: MER PSF grid; mast: HST/JWST library "
        "('HST:F814W', 'JWST:F200W'); any archive with cutouts: --method empirical.",
    )
    psf.add_argument("target", help="object name or coordinates")
    psf.add_argument("--archive", required=True)
    psf.add_argument("--band")
    psf.add_argument("--method", default="auto", choices=["auto", "model", "empirical"])
    psf.add_argument("--size-px", type=int)
    psf.add_argument("--out-dir")

    psfb = sub.add_parser(
        "psf-batch",
        help="PSFs for many positions and/or surveys (one FITS each, cubes, manifest)",
    )
    psfb.add_argument(
        "surveys", nargs="+", help="'<archive>:<band>', e.g. euclid-dr1:VIS mast:JWST:F200W"
    )
    where = psfb.add_mutually_exclusive_group(required=True)
    where.add_argument("--sources", help="source-list file or URL")
    where.add_argument("--target", help="one object name or position")
    psfb.add_argument("--method", default="auto", choices=["auto", "model", "empirical"])
    psfb.add_argument("--size-px", type=int)
    psfb.add_argument("--workers", type=int, default=4, help="parallel PSF requests (max 8)")
    psfb.add_argument("--name")
    psfb.add_argument("--out-dir")
    psfb.add_argument("--background", choices=["local", "slurm"])

    jstatus = sub.add_parser("job-status", help="status of a background job (or list jobs)")
    jstatus.add_argument("job_id", nargs="?")
    jstatus.add_argument("--out-dir")
    jcancel = sub.add_parser("cancel-job", help="cancel a background job")
    jcancel.add_argument("job_id")
    jcancel.add_argument("--out-dir")
    runjob = sub.add_parser("run-job", help=argparse.SUPPRESS)
    runjob.add_argument("job_dir")

    look = sub.add_parser("quicklook", help="PNG of one FITS file, or a mosaic of many")
    look.add_argument("paths", nargs="+", help="FITS files or a directory of them")
    look.add_argument("--out", help="output PNG (default: next to the file / mosaic.png)")
    look.add_argument("--stretch", default="asinh", choices=["asinh", "linear", "log", "sqrt"])
    look.add_argument("--sample", type=int, help="random subset for mosaics")
    look.add_argument("--tile-px", type=int, default=128)

    tgt = sub.add_parser(
        "target-cutouts",
        help="cutouts of one target from every archive/band that covers it (max 10)",
    )
    tgt.add_argument("target", help="object name or coordinates")
    tgt.add_argument("--size", type=float, default=300.0, help="arcsec (clamped per archive)")
    tgt.add_argument("--max-images", type=int, default=10)
    tgt.add_argument(
        "--allow-stacks",
        action="store_true",
        help="Euclid: use un-mosaicked observation stacks where no MER mosaic exists",
    )
    tgt.add_argument(
        "--discover",
        action="store_true",
        help="use HiPS surveys found for this position (varied wavelengths)",
    )
    tgt.add_argument("--out-dir")
    tgt.add_argument("--background", choices=["local", "slurm"])

    cite = sub.add_parser("citations", help="what to cite for a set of result files/folders")
    cite.add_argument("paths", nargs="+")
    return parser


def _read_secret(prompt: str, from_stdin: bool) -> str:
    if from_stdin:
        return sys.stdin.readline().rstrip("\n")
    return getpass.getpass(prompt)


def cmd_login(args: argparse.Namespace, store: CredentialStore) -> int:
    archive = get_archive(args.archive)
    if archive.auth_method is AuthMethod.NONE:
        print(f"Archive '{archive.name}' does not need a login.")
        return 0
    if archive.auth_method is AuthMethod.TOKEN:
        if archive.auth_signup_url:
            print(f"Create a token at {archive.auth_signup_url}")
        creds = Credentials(token=_read_secret("API token: ", args.stdin))
    else:
        username = args.username or input("Username or e-mail: ").strip()
        creds = Credentials(username, _read_secret(f"Password for {username}: ", args.stdin))
    if not creds.satisfies(archive.auth_method):
        print("Nothing entered; credentials not saved.", file=sys.stderr)
        return 1
    if not args.no_verify:
        archive.login(creds)  # raises AuthenticationFailedError with a clear message
        print(f"Logged in to '{archive.name}'.")
    where = store.save(archive.name, creds, prefer=args.store)
    print(f"Credentials saved to {where}.")
    return 0


def cmd_logout(args: argparse.Namespace, store: CredentialStore) -> int:
    archive = get_archive(args.archive)
    archive.logout()
    removed = store.delete(archive.name)
    print(f"Removed credentials from: {', '.join(removed)}." if removed else "Nothing stored.")
    return 0


def cmd_auth_status(args: argparse.Namespace, store: CredentialStore) -> int:
    names = [args.archive] if args.archive else archive_names()
    statuses = [get_archive(n).auth_status(store=store) for n in names]
    if not args.archive:
        statuses = [s for s in statuses if s["auth_method"] != AuthMethod.NONE.value]
    print(json.dumps(statuses, indent=2) if statuses else "No registered archive needs a login.")
    return 0


def _print(data: object) -> None:
    print(json.dumps(data, indent=2, default=str))


def cmd_batch(args: argparse.Namespace, store: CredentialStore) -> int:
    from dataclasses import asdict

    from skyhound.core.batch import BatchSpec, run_batch_cutouts
    from skyhound.core.jobs import start_job

    spec = BatchSpec(
        sources=args.sources,
        archive=args.archive,
        size_arcsec=args.size,
        band=args.band,
        out_dir=args.out_dir,
        name=args.name,
        ra_col=args.ra_col,
        dec_col=args.dec_col,
        id_col=args.id_col,
        name_col=args.name_col,
        max_objects=args.max_objects,
        workers=args.workers,
        overwrite=args.overwrite,
    )
    if args.background:
        _print(start_job("batch-cutouts", asdict(spec), launcher=args.background))
        return 0

    def progress(p: dict[str, object]) -> None:
        print(f"\r{p['done']}/{p['total']} {p['counts']}", end="", file=sys.stderr, flush=True)

    summary = run_batch_cutouts(spec, progress=progress)
    print(file=sys.stderr)
    _print(summary.summary())
    return 0


def cmd_psf(args: argparse.Namespace, store: CredentialStore) -> int:
    from pathlib import Path

    from skyhound.archives import get_archive
    from skyhound.core.coords import parse_target

    result = get_archive(args.archive).psf(
        parse_target(args.target).coord,
        band=args.band,
        size_px=args.size_px,
        method=args.method,
        out_dir=Path(args.out_dir) if args.out_dir else None,
    )
    _print(result.summary())
    return 0


def cmd_psf_batch(args: argparse.Namespace, store: CredentialStore) -> int:
    from dataclasses import asdict

    from skyhound.core.jobs import start_job
    from skyhound.core.psf_batch import PSFBatchSpec, run_psf_batch

    spec = PSFBatchSpec(
        surveys=args.surveys,
        sources=args.sources,
        target=args.target,
        method=args.method,
        size_px=args.size_px,
        name=args.name,
        out_dir=args.out_dir,
        workers=args.workers,
    )
    if args.background:
        _print(start_job("psf-batch", asdict(spec), launcher=args.background))
        return 0
    _print(run_psf_batch(spec).summary())
    return 0


def cmd_job_status(args: argparse.Namespace, store: CredentialStore) -> int:
    from skyhound.core.jobs import job_status, list_jobs

    _print(
        job_status(args.job_id, out_dir=args.out_dir)
        if args.job_id
        else list_jobs(args.out_dir)[:20]
    )
    return 0


def cmd_cancel_job(args: argparse.Namespace, store: CredentialStore) -> int:
    from skyhound.core.jobs import cancel_job

    _print(cancel_job(args.job_id, out_dir=args.out_dir))
    return 0


def cmd_run_job(args: argparse.Namespace, store: CredentialStore) -> int:
    from skyhound.core.jobs import run_job

    return run_job(args.job_dir)


def cmd_quicklook(args: argparse.Namespace, store: CredentialStore) -> int:
    from pathlib import Path

    from skyhound.core.quicklook import render_mosaic, render_png

    files: list[Path] = []
    for raw in args.paths:
        path = Path(raw)
        files.extend(sorted(path.glob("*.fits")) if path.is_dir() else [path])
    if len(files) == 1:
        _print({"png": str(render_png(files[0], args.out, method=args.stretch))})
    else:
        first = Path(args.paths[0])
        out = args.out or str((first if first.is_dir() else files[0].parent) / "mosaic.png")
        _print(
            render_mosaic(files, out, method=args.stretch, sample=args.sample, tile_px=args.tile_px)
        )
    return 0


def cmd_target(args: argparse.Namespace, store: CredentialStore) -> int:
    from dataclasses import asdict

    from skyhound.core.jobs import start_job
    from skyhound.core.target import TargetSpec, run_target_cutouts

    spec = TargetSpec(
        target=args.target,
        size_arcsec=args.size,
        max_images=args.max_images,
        discover=args.discover,
        allow_stacks=args.allow_stacks,
        out_dir=args.out_dir,
    )
    if args.background:
        _print(start_job("target-cutouts", asdict(spec), launcher=args.background))
    else:
        _print(run_target_cutouts(spec).summary())
    return 0


def cmd_citations(args: argparse.Namespace, store: CredentialStore) -> int:
    from skyhound.core.citations import collect_citations

    result = collect_citations(args.paths)
    print(result["acknowledgement"] or "No provenance files found.")
    return 0


COMMANDS: dict[str, Callable[[argparse.Namespace, CredentialStore], int]] = {
    "login": cmd_login,
    "logout": cmd_logout,
    "auth-status": cmd_auth_status,
    "batch-cutouts": cmd_batch,
    "job-status": cmd_job_status,
    "cancel-job": cmd_cancel_job,
    "run-job": cmd_run_job,
    "quicklook": cmd_quicklook,
    "citations": cmd_citations,
    "target-cutouts": cmd_target,
    "psf": cmd_psf,
    "psf-batch": cmd_psf_batch,
}


def main(argv: Sequence[str] | None = None, *, store: CredentialStore | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        return COMMANDS[args.command](args, store or CredentialStore())
    except AgenticAstronomerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\naborted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
