"""Generate all inputs in memory. Never use personal activity exports as fixtures."""

import io
import json
import os
import struct
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zoneinfo import ZoneInfo

from fitdecode.utils import compute_crc

from daily_coach import sources
from daily_coach.__main__ import main
from daily_coach.core import Activity, InputError, Wellness, digest, number, render

TODAY = date(2030, 3, 27)
STAMP = datetime(2030, 3, 27, 23, 30, tzinfo=UTC)


def mock_fit():
    # One FIT session. Distances are in centimetres and timer times in milliseconds.
    fields = bytes((2, 4, 0x86, 5, 1, 0, 8, 4, 0x86, 9, 4, 0x86))
    definition = struct.pack("<BBBHB", 0x40, 0, 0, 18, 4) + fields
    record = struct.pack(
        "<BIBII", 0, int(STAMP.timestamp()) - 631065600, 1, 900000, 300000
    )
    data = definition + record
    header = struct.pack("<BBHI4s", 14, 0x20, 2100, len(data), b".FIT")
    body = header + struct.pack("<H", compute_crc(header)) + data
    return body + struct.pack("<H", compute_crc(body))


TCX = b"""<TrainingCenterDatabase xmlns="urn:synthetic">
<Activities><Activity Sport="Running">
<Lap StartTime="2030-03-27T23:30:00Z">
<TotalTimeSeconds>500</TotalTimeSeconds><DistanceMeters>1500</DistanceMeters></Lap>
<Lap StartTime="2030-03-27T23:38:20Z">
<TotalTimeSeconds>400</TotalTimeSeconds><DistanceMeters>1500</DistanceMeters></Lap>
<Notes>UNTRUSTED_TEXT</Notes></Activity></Activities></TrainingCenterDatabase>"""


class Reports(unittest.TestCase):
    def test_windows(self):
        activities = [
            Activity(TODAY - timedelta(days=n), "ride", 600, 2500)
            for n in (-1, 0, 1, 6, 7, 13, 14)
        ]
        report = digest("demo", TODAY, activities, {})
        self.assertEqual(report["current"]["minutes"], 30)
        self.assertEqual(report["previous"]["kilometres"], 5)
        self.assertEqual(report["yesterday"]["sessions"], 1)
        self.assertIn("up 10 min", render(report))

    def test_partial_and_stale(self):
        r = digest(
            "files",
            TODAY,
            [Activity(TODAY, "run", None, None)],
            {TODAY - timedelta(days=7): Wellness(21600, 60), TODAY: Wellness(ctl=20)},
        )
        self.assertIsNone(r["current"]["minutes"])
        self.assertFalse(r["has_current_recovery_data"])
        self.assertIsNone(r["wellness"]["sleep_hours"]["seven_day_mean"])
        self.assertIn("No current recovery", render(r))
        self.assertIn("no comparable", r["review"])

    def test_missing_and_invalid(self):
        self.assertIsNone(number("NaN"))
        self.assertEqual(number("0"), 0)
        for value in ("invalid", -1, "inf"):
            with self.assertRaises(InputError):
                number(value)

    def test_demo_offline_and_private_files(self):
        with (
            TemporaryDirectory() as tmp,
            patch("daily_coach.sources.build_opener") as opener,
        ):
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--date", str(TODAY), "--output", tmp]), 0)
            opener.assert_not_called()
            p = Path(tmp) / "daily.json"
            data = json.loads(p.read_text())
            self.assertEqual(data["source"], "demo")
            self.assertEqual((Path(tmp) / "daily.md").read_text(), render(data))
            if os.name == "posix":
                self.assertEqual(p.stat().st_mode & 0o077, 0)

    def test_public_actions_block(self):
        err = io.StringIO()
        with (
            patch.dict(
                os.environ, {"GITHUB_ACTIONS": "true", "COACH_REPO_PRIVATE": "false"}
            ),
            redirect_stderr(err),
        ):
            self.assertEqual(main(["--source", "intervals"]), 2)
        self.assertIn("private", err.getvalue())


class Providers(unittest.TestCase):
    def test_intervals(self):
        def fake(url, auth, params):
            self.assertTrue(auth.startswith("Basic "))
            self.assertEqual(params, {"oldest": "2030-03-14", "newest": "2030-03-27"})
            if url.endswith("/activities.csv"):
                return (
                    "id,start_date_local,type,moving_time,distance,name\n"
                    + "abc,2030-03-26T02:00:00,TrailRun,1800,5000,UNTRUSTED_TEXT\n" * 2
                )
            self.assertTrue(url.endswith("/wellness.csv"))
            return (
                "date,sleepSecs,restingHR,hrv,ctl,atl\n2030-03-27,28800,55,40,30,35\n"
            )

        with patch.dict(os.environ, {"INTERVALS_API_KEY": "synthetic"}):
            report = digest("intervals", TODAY, *sources.intervals(TODAY, fake))
        self.assertEqual(report["current"]["by_sport"], {"run": 1})
        self.assertEqual(report["wellness"]["sleep_hours"]["latest"], 8)
        self.assertNotIn("UNTRUSTED_TEXT", json.dumps(report))

    def test_missing_credentials_and_csv_headers(self):
        with patch.dict(os.environ, clear=True), self.assertRaises(InputError):
            sources.garmin(TODAY)
        with (
            patch.dict(os.environ, {"INTERVALS_API_KEY": "synthetic"}),
            self.assertRaises(InputError),
        ):
            sources.intervals(TODAY, lambda *_: "<html>no access</html>")

    def test_garmin(self):
        def fake(url, auth, params=None, method="GET"):
            if url.endswith("/token"):
                self.assertEqual((method, auth), ("POST", "ApiKey synthetic"))
                return "fixture.token.only"
            self.assertEqual(auth, "Bearer fixture.token.only")
            if url.endswith("/activities"):
                if params["start"] == 1:
                    return "[]"
                return json.dumps(
                    [
                        {
                            "activityId": 1,
                            "startTimeLocal": "2030-03-27 10:00:00",
                            "activityType": {"typeKey": "cycling"},
                            "distance": 5000,
                            "duration": 1000,
                            "activityName": "UNTRUSTED_TEXT",
                        }
                    ]
                )
            if url.endswith("/dailysummaries"):
                return '[{"calendarDate": "2030-03-27", "restingHeartRate": 55}]'
            if url.endswith("/dailySleep"):
                return '{"dailySleepDTO":{"sleepTimeSeconds":25200}}'
            self.assertIn("/hrv/2030-03-", url)
            return '{"hrvSummary":{"lastNightAvg":50}}'

        with patch.dict(os.environ, {"GARMIN_PERSONAL_API_KEY": "synthetic"}):
            r = digest("garmin", TODAY, *sources.garmin(TODAY, fake))
        self.assertEqual(r["current"]["by_sport"], {"ride": 1})
        self.assertEqual(r["wellness"]["hrv"]["latest"], 50)
        self.assertEqual(r["wellness"]["sleep_hours"]["latest"], 7)
        self.assertNotIn("UNTRUSTED_TEXT", json.dumps(r))

    def test_nested_summaries_and_direct_sleep(self):
        def fake(url, *args, **kwargs):
            if url.endswith("/token"):
                return "fixture.token.only"
            if url.endswith("/dailysummaries"):
                return '{"data":[{"calendarDate":"2030-03-27","heartRate":{"restingValue":48}}]}'
            if url.endswith("/dailySleep"):
                return '{"calendarDate":"2030-03-27","sleepTimeSeconds":19800}'
            if "/hrv/" in url:
                return '{"hrvSummary":{"calendarDate":"2030-03-26","lastNightAvg":40}}'
            return "[]"

        with patch.dict(os.environ, {"GARMIN_PERSONAL_API_KEY": "synthetic"}):
            _, data = sources.garmin(TODAY, fake)
        self.assertEqual(data[TODAY], Wellness(19800, 48, None))

    def test_garmin_optional_fields(self):
        def fake(url, *args, **kwargs):
            if url.endswith("/token"):
                return "fixture.token.only"
            if "/hrv/" in url:
                raise InputError("Provider returned HTTP 404. No data.")
            return ""

        with patch.dict(os.environ, {"GARMIN_PERSONAL_API_KEY": "synthetic"}):
            r = digest("garmin", TODAY, *sources.garmin(TODAY, fake))
        self.assertEqual(r["wellness"], {})
        self.assertFalse(r["has_current_recovery_data"])

    def test_no_redirect(self):
        self.assertIsNone(sources.NoRedirect().redirect_request(None))


class ActivityFiles(unittest.TestCase):
    def test_fit(self):
        self.assertEqual(
            list(sources.fit_rows(mock_fit())), [(STAMP, "run", 900, 3000)]
        )

    def test_tcx(self):
        self.assertEqual(list(sources.tcx_rows(TCX)), [(STAMP, "run", 900, 3000)])

    def test_timezone_and_duplicates(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "a.FIT").write_bytes(mock_fit())
            (Path(tmp) / "b.tcx").write_bytes(TCX)
            rows, wellness = sources.files(tmp, ZoneInfo("Asia/Tokyo"))
            self.assertEqual(
                rows, [Activity(TODAY + timedelta(days=1), "run", 900, 3000)]
            )
            self.assertEqual(wellness, {})

    def test_corrupt_input_does_not_echo_payload(self):
        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"GITHUB_ACTIONS": "false"}),
        ):
            for name, payload in [
                (
                    "bad.tcx",
                    b'<!DOCTYPE foo [<!ENTITY x "UNTRUSTED_TEXT">]><foo>&x;</foo>',
                ),
                ("bad.fit", mock_fit()[:-2] + b"xx"),
            ]:
                file = Path(tmp) / name
                file.write_bytes(payload)
                err = io.StringIO()
                with redirect_stderr(err):
                    self.assertEqual(
                        main(["--source", "files", "--input", tmp, "--output", tmp]), 2
                    )
                self.assertNotIn("UNTRUSTED_TEXT", err.getvalue())
                self.assertNotIn(tmp, err.getvalue())
                self.assertFalse((Path(tmp) / "daily.md").exists())
                file.unlink()
