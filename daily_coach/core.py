"""Only import the fields needed for a report. Never serialize provider objects."""

from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from math import isfinite
from statistics import mean


class InputError(Exception):
    """An error containing no private input or network response text."""


def number(s):
    if s is None or str(s).strip().lower() in ("", "null", "nan", "none"):
        return None
    try:
        x = float(s)
    except (TypeError, ValueError):
        raise InputError("Invalid measurement. Check the source format.") from None
    if not isfinite(x) or x < 0:
        raise InputError("Activity measurements must be finite and nonnegative.")
    return x


def sport(value):
    name = str(value).lower().replace("_", "")
    if "run" in name:
        return "run"
    if "ride" in name or "cycl" in name or "bik" in name:
        return "ride"
    if "swim" in name:
        return "swim"
    if "walk" in name or "hik" in name:
        return "walk"
    return "other"


@dataclass(frozen=True)
class Activity:
    day: date
    kind: str
    seconds: float | None
    metres: float | None


@dataclass(frozen=True)
class Wellness:
    sleep_seconds: float | None = None
    resting_hr: float | None = None
    hrv: float | None = None
    ctl: float | None = None
    atl: float | None = None


def demo(today):
    # Constructed at run time. No real athlete, route, account, or sample export.
    activities = [
        Activity(today - timedelta(days=n), "run", m * 60, m * 160)
        for n, m in ((1, 35), (3, 30), (5, 40), (7, 30), (9, 35), (11, 40))
    ]
    wellness = {
        today - timedelta(days=n): Wellness(
            27000 + n * 60, 55 + n % 3, 60 + n % 5, 32, 35
        )
        for n in range(14)
    }
    return activities, wellness


def period(rows, start, end):
    items = [a for a in rows if start <= a.day <= end]
    seconds = [a.seconds for a in items if a.seconds is not None]
    metres = [a.metres for a in items if a.metres is not None]
    return {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "sessions": len(items),
        "by_sport": dict(sorted(Counter(a.kind for a in items).items())),
        "minutes": round(sum(seconds) / 60, 1) if seconds else None,
        "kilometres": round(sum(metres) / 1000, 2) if metres else None,
        "timed_sessions": len(seconds),
        "measured_sessions": len(metres),
    }


def digest(source, today, activities, wellness):
    day = timedelta(days=1)
    current = period(activities, today - 6 * day, today)
    previous = period(activities, today - 13 * day, today - 7 * day)
    days = sorted(d for d in wellness if today - 13 * day <= d <= today)
    recent = [d for d in days if d >= today - 6 * day]
    measures = {}
    for key, unit in (
        ("sleep_seconds", 3600),
        ("resting_hr", 1),
        ("hrv", 1),
        ("ctl", 1),
        ("atl", 1),
    ):
        valid = [d for d in days if getattr(wellness[d], key) is not None]
        if not valid:
            continue
        series = [getattr(wellness[d], key) / unit for d in recent if d in valid]
        measures["sleep_hours" if key == "sleep_seconds" else key] = {
            "as_of": valid[-1].isoformat(),
            "latest": round(getattr(wellness[valid[-1]], key) / unit, 2),
            "seven_day_mean": round(mean(series), 2) if series else None,
            "days": len(series),
        }
    fresh = any(
        m["as_of"] == today.isoformat()
        for name, m in measures.items()
        if name in ("sleep_hours", "hrv", "resting_hr")
    )
    if not current["sessions"]:
        note = "No sessions found this week. Check import coverage before treating this as a rest week."
    elif not previous["sessions"] or any(
        p["sessions"] != p["timed_sessions"] for p in [current, previous]
    ):
        note = "There is no comparable pair of timed weeks. Review the session list before changing your plan."
    else:
        diff = round(current["minutes"] - previous["minutes"], 1)
        if diff > 0:
            note = f"Training time is up {diff:g} min. Check how the extra time fits your plan before adding another session."
        elif diff < 0:
            note = f"Training time is down {-diff:g} min. Check for missing sessions or a planned lighter week before making up the difference."
        else:
            note = "Training time is unchanged. Compare the mix of sports before deciding on the next session."
    return {
        "source": source,
        "date": today.isoformat(),
        "current": current,
        "previous": previous,
        "yesterday": period(activities, today - day, today - day),
        "wellness": measures,
        "has_current_recovery_data": fresh,
        "review": note,
    }


def render(report):
    def show(value):
        return "—" if value is None else str(value)

    lines = [
        "# Daily Coach · " + report["date"],
        "",
        f"Source · {report['source']}",
        "",
        report["review"],
        "",
        "## Training",
        "",
        "| Period | Sessions | Minutes | Distance (km) |",
        "|---|---:|---:|---:|",
    ]
    for label, key in [
        ("Yesterday", "yesterday"),
        ("Last 7 days", "current"),
        ("Previous 7 days", "previous"),
    ]:
        r = report[key]
        lines.append(
            f"| {label} | {r['sessions']} | {show(r['minutes'])} | {show(r['kilometres'])} |"
        )
    r = report["current"]
    lines += [
        "",
        " · ".join(f"{s} × {n}" for s, n in r["by_sport"].items()),
        "",
        f"This week, {r['timed_sessions']} of {r['sessions']} sessions have duration and {r['measured_sessions']} have distance. Totals use available measurements.",
        "",
        "## Recovery and load",
        "",
    ]
    if not report["has_current_recovery_data"]:
        lines += [
            "No current recovery readings. Missing data is not a readiness score.",
            "",
        ]
    if report["wellness"]:
        lines += [
            "| Measure | As of | Latest | 7-day mean | Days |",
            "|---|---|---:|---:|---:|",
        ]
        labels = {
            "sleep_hours": "Sleep (h)",
            "resting_hr": "Resting heart rate (bpm)",
            "hrv": "HRV (ms)",
            "ctl": "CTL",
            "atl": "ATL",
        }
        for key, m in report["wellness"].items():
            lines.append(
                f"| {labels[key]} | {m['as_of']} | {m['latest']} | {show(m['seven_day_mean'])} | {m['days']} |"
            )
    return "\n".join(lines) + "\n"
