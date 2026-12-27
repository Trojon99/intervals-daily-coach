import argparse
import json
import os
import sys
import tempfile
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from . import sources
from .core import InputError, demo, digest, render


def save(folder, report):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    for suffix, text in [
        ("md", render(report)),
        ("json", json.dumps(report, indent=2, allow_nan=False) + "\n"),
    ]:
        target = folder / ("daily." + suffix)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=folder, delete=False
        ) as tmp:
            tmp.write(text)
        os.replace(tmp.name, target)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build a private two-week training digest."
    )
    parser.add_argument(
        "--source", choices=["demo", "intervals", "garmin", "files"], default="demo"
    )
    parser.add_argument("--timezone", default="UTC", help="IANA time zone")
    parser.add_argument(
        "--date", type=date.fromisoformat, help="Last local calendar day (YYYY-MM-DD)"
    )
    parser.add_argument("--input", help="Directory of unzipped FIT or TCX files")
    parser.add_argument(
        "--output", help="Destination directory. Default: reports/<source>/<date>/"
    )
    args = parser.parse_args(argv)
    try:
        if (
            os.environ.get("GITHUB_ACTIONS") == "true"
            and args.source != "demo"
            and os.environ.get("COACH_REPO_PRIVATE") != "true"
        ):
            raise InputError("Real sources require a private Actions repository.")
        zone = ZoneInfo(args.timezone)
        today = args.date or datetime.now(zone).date()
        if args.source == "files":
            if not args.input:
                raise InputError("The files source requires --input.")
            activities, wellness = sources.files(args.input, zone)
        else:
            if args.input:
                raise InputError("--input is for --source files only.")
            fn = {
                "demo": demo,
                "intervals": sources.intervals,
                "garmin": sources.garmin,
            }[args.source]
            activities, wellness = fn(today)
        report = digest(args.source, today, activities, wellness)
        save(args.output or Path("reports") / args.source / str(today), report)
    except ZoneInfoNotFoundError:
        print("Unknown IANA time zone. Try UTC.", file=sys.stderr)
        return 2
    except InputError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except Exception:  # noqa: BLE001
        # Raw exceptions from providers or parsers can contain private data.
        print(
            "Unable to read the source or save the report. Check the input, format and permissions.",
            file=sys.stderr,
        )
        return 2
    print("Digest saved locally as daily.md and daily.json.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
