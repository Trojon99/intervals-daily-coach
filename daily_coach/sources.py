"""Read authorized, single-user sources. Keep credentials off disk and out of logs."""

import base64
import csv
import io
import json
import os
import warnings
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .core import Activity, InputError, Wellness, number, sport

LIMIT = 32 * 1024 * 1024


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def request(url, auth, params=None, method="GET"):
    if params:
        url += "?" + urlencode(params)
    q = Request(
        url,
        headers={"Authorization": auth, "User-Agent": "DailyCoach/1.0"},
        method=method,
    )
    try:
        with build_opener(NoRedirect()).open(q, timeout=30) as response:
            data = response.read(LIMIT + 1)
    except HTTPError as e:
        raise InputError(
            f"Provider returned HTTP {e.code}. Check credentials, access and request limits."
        ) from None
    except (URLError, TimeoutError, OSError):
        raise InputError("Provider could not be reached.") from None
    if len(data) > LIMIT:
        raise InputError("Provider response is too large.")
    return data.decode("utf-8-sig")


def key(name):
    value = os.environ.get(name, "").strip()
    if not value or not value.isascii() or not value.isprintable() or " " in value:
        raise InputError("Set a valid " + name + " in the environment.")
    return value


def day_of(value):
    return date.fromisoformat(value[:10])


def intervals(today, fetch=request):
    auth = (
        "Basic "
        + base64.b64encode(("API_KEY:" + key("INTERVALS_API_KEY")).encode()).decode()
    )
    window = {
        "oldest": (today - timedelta(days=13)).isoformat(),
        "newest": today.isoformat(),
    }

    def read(file, required):
        raw = fetch(
            "https://intervals.icu/api/v1/athlete/0/" + file + ".csv", auth, window
        )
        table = csv.DictReader(io.StringIO(raw))
        if not required.issubset(table.fieldnames or []):
            raise InputError("Unexpected Intervals.icu CSV headers.")
        return table

    rows = []
    seen = set()
    for item in read("activities", {"start_date_local", "type"}):
        if item.get("id"):
            if item["id"] in seen:
                continue
            seen.add(item["id"])
        rows.append(
            Activity(
                day_of(item["start_date_local"]),
                sport(item["type"]),
                number(item.get("moving_time")),
                number(item.get("distance")),
            )
        )
    daily = {}
    for item in read("wellness", {"date"}):
        daily[day_of(item["date"])] = Wellness(
            *(
                number(item.get(k))
                for k in ("sleepSecs", "restingHR", "hrv", "ctl", "atl")
            )
        )
    return rows, daily


def garmin(today, fetch=request):
    host = "https://personal.connectapi.garmin.com"
    token = fetch(
        host + "/personalapitoken-service/personal-api/personal-api-key/token",
        "ApiKey " + key("GARMIN_PERSONAL_API_KEY"),
        method="POST",
    ).strip()
    if token.startswith("{"):
        token = json.loads(token).get("access_token", "")
    token = token.strip('"')
    if not token or not token.isascii() or any(c.isspace() for c in token):
        raise InputError("Invalid Garmin token response.")
    auth = "Bearer " + token
    dates = {
        "startDate": (today - timedelta(days=13)).isoformat(),
        "endDate": today.isoformat(),
    }
    rows = []
    seen = set()
    for _ in range(100):
        batch = json.loads(
            fetch(
                host + "/activitylist-service/activities/search/activities",
                auth,
                dict(dates, start=len(rows), limit=20),
            ).strip()
            or "[]"
        )
        if not isinstance(batch, list) or len(batch) > 20:
            raise InputError("Unexpected Garmin activity response.")
        if not batch:
            break
        for a in batch:
            if a["activityId"] in seen:
                raise InputError("Garmin repeated an activity page.")
            seen.add(a["activityId"])
            rows.append(
                Activity(
                    day_of(a["startTimeLocal"]),
                    sport((a.get("activityType") or {}).get("typeKey")),
                    number(a.get("duration")),
                    number(a.get("distance")),
                )
            )
    else:
        raise InputError("Garmin activity result exceeded pagination limit.")
    daily = {}
    summaries = json.loads(
        fetch(host + "/usersummary-service/v2/dailysummaries", auth, dates).strip()
        or "[]"
    )
    if isinstance(summaries, dict):
        summaries = summaries.get("data")
    if not isinstance(summaries, list):
        raise InputError("Unexpected Garmin daily response.")
    for a in summaries:
        daily[day_of(a["calendarDate"])] = Wellness(
            number(a.get("sleepingSeconds")),
            number(
                (a.get("heartRate") or {}).get(
                    "restingValue", a.get("restingHeartRate")
                )
            ),
        )

    def extra(path, query=None):
        try:
            body = fetch(host + path, auth, query).strip()
            return (json.loads(body) if body else None) or {}
        except InputError as error:
            if "HTTP 404." in str(error):
                return {}
            raise

    # Daily sleep and HRV are separate feeds. Use only readings for the requested date.
    for offset in range(7):
        day = today - timedelta(days=offset)
        result = daily.get(day, Wellness())
        body = extra("/sleep-service/sleep/dailySleep", {"date": str(day)})
        sleep = body.get("dailySleepDTO") or body
        hrv = extra("/hrv-service/hrv/" + str(day)).get("hrvSummary") or {}
        if sleep.get("calendarDate", str(day)) != str(day):
            sleep = {}
        if hrv.get("calendarDate", str(day)) != str(day):
            hrv = {}
        seconds = number(sleep.get("sleepTimeSeconds"))
        daily[day] = Wellness(
            seconds if seconds is not None else result.sleep_seconds,
            result.resting_hr,
            number(hrv.get("lastNightAvg")),
        )
    return rows, daily


def fit_rows(raw):
    import fitdecode

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with fitdecode.FitReader(
            io.BytesIO(raw),
            check_crc=fitdecode.CrcCheck.RAISE,
            error_handling=fitdecode.ErrorHandling.RAISE,
        ) as stream:
            for frame in stream:
                if (
                    isinstance(frame, fitdecode.FitDataMessage)
                    and frame.name == "session"
                ):

                    def field(name, frame=frame):
                        return frame.get_value(name, fallback=None)

                    yield (
                        field("start_time"),
                        sport(field("sport")),
                        number(field("total_timer_time")),
                        number(field("total_distance")),
                    )


def tcx_rows(raw):
    from defusedxml import ElementTree

    root = ElementTree.fromstring(raw)
    for activity in root.findall(".//{*}Activity"):
        laps = activity.findall("{*}Lap")
        if not laps:
            raise InputError("TCX activity contains no lap summary.")
        stamp = laps[0].get("StartTime") or activity.findtext("{*}Id")

        def summed(field, laps=laps):
            parts = [number(lap.findtext("{*}" + field)) for lap in laps]
            return sum(parts) if None not in parts else None

        yield (
            datetime.fromisoformat(stamp),
            sport(activity.get("Sport")),
            summed("TotalTimeSeconds"),
            summed("DistanceMeters"),
        )


def files(folder, zone):
    directory = Path(folder)
    if not directory.is_dir():
        raise InputError("Pass an input directory of unzipped .fit or .tcx activities.")
    rows = []
    seen = set()
    for file in sorted(directory.iterdir()):
        ext = file.suffix.lower()
        if ext not in (".fit", ".tcx") or file.is_symlink() or not file.is_file():
            continue
        if file.stat().st_size > LIMIT:
            raise InputError("Each file must be at most 32 MiB.")
        parsed = list((fit_rows if ext == ".fit" else tcx_rows)(file.read_bytes()))
        if not parsed:
            raise InputError("No activity session found in an input file.")
        for when, kind, seconds, metres in parsed:
            if not when or when.tzinfo is None:
                raise InputError("A timestamp with time zone is required.")
            uid = (when.timestamp(), kind)
            if uid in seen:
                continue
            seen.add(uid)
            rows.append(Activity(when.astimezone(zone).date(), kind, seconds, metres))
    if not rows:
        raise InputError("No supported activity files found.")
    return rows, {}
