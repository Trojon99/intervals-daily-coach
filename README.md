# Daily Coach

[简体中文](README.zh-CN.md) · [MIT license](LICENSE)

Turn two weeks of training into a daily Markdown report and a JSON summary. Each person runs a separate copy with their own account or activity exports. No database, tracking service, or AI key is needed.

The report compares yesterday, the last seven calendar days including today, and the seven days before that. It shows total time, distance, sport counts, measurement coverage and a question to guide your next training review. Recovery readings include dates and sample counts. Missing readings stay missing.

## Try it offline

From the project directory, use Python 3.12 with a time zone database.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m daily_coach --output reports/demo
```

Open `reports/demo/daily.md` and `reports/demo/daily.json`. The demo generates fictional sessions without contacting any provider. For example, yesterday has one 35-minute run and the last seven days have three runs totalling 105 minutes.

## Choose one source per run

| Source | Input | What the digest can include |
| --- | --- | --- |
| `intervals` | [Intervals.icu developer settings](https://intervals.icu/settings) · `INTERVALS_API_KEY` | Activities, sleep, resting heart rate, HRV, CTL and ATL |
| `garmin` | [Garmin Connect Personal API](https://developer.garmin.com/gc-developer-program/personal/personal-faq) · `GARMIN_PERSONAL_API_KEY` | Activities, resting heart rate and up to seven days of sleep and HRV |
| `files` | Local FIT or TCX activity exports from COROS, Garmin or other compatible devices | Sport, time and distance from session or lap summaries |
| `demo` | None | Synthetic example for setup and testing |

Garmin and file imports work independently of Intervals.icu. Each source may count moving time and timer time differently. Provider restrictions can leave gaps in [Intervals.icu exports](https://forum.intervals.icu/t/api-access-to-intervals-icu/609/1). Garmin's Personal API is for individual, non-commercial use. Renew the key before it expires. The MIT license covers this code. Provider terms still govern their services.

## Deploy on GitHub Actions

1. Select **Use this template → Create a new repository** and choose **Private**. Keep access limited to people you trust with your health data.
2. In your copy, enable Actions if needed. Select **Actions → Daily Coach → Run workflow** on the default branch. With no configuration this runs the demo. Download the **daily-coach** artifact from the completed run.
3. Under **Settings → Secrets and variables → Actions → Secrets**, add the one repository secret named in the table. Use your own key. Never put a key in a variable, workflow file, issue or command argument.
4. On the **Variables** tab, optionally set `COACH_TIMEZONE` to an IANA name such as `Europe/Paris`. It defaults to UTC. Set `COACH_SOURCE` to `garmin` or `intervals` last. Run the workflow manually to verify the report.
5. The schedule requests a run at **07:17 UTC** daily. Edit the cron expression in [daily.yml](.github/workflows/daily.yml) to change the trigger. The time zone variable controls the reporting date. Remove `COACH_SOURCE` to pause scheduled reports.

The daily job skips public repositories and non-default branches. It has read-only repository permissions. Only the two reports are saved as a private Actions artifact for one day. Anyone with repository read access may be able to download it. Keep the repository private. Choose local execution if you prefer to keep the reports off GitHub. Tests on pushes and pull requests use only generated data.

## Run with a local account

Supply the environment variable from the table through a secret manager or a private shell session. Pick one command.

```sh
python -m daily_coach --source intervals --timezone Europe/Paris
python -m daily_coach --source garmin --timezone Europe/Paris
```

## Import COROS or Garmin files

In [COROS Training Hub](https://support.coros.com/hc/en-us/articles/25002333092500-Requesting-a-Bulk-Export-of-COROS-Data), go to **Activity List → Export Data** and choose FIT or TCX. Extract your activities into a folder outside the repository. Garmin FIT activity exports work the same way.

```sh
python -m daily_coach --source files --input ../activities --timezone Europe/Paris
```

The importer reads one folder, skips symbolic links and accepts uncompressed files up to 32 MiB each. Use FIT activity files with sessions or TCX activities with lap summaries and zoned start times. Files with the same start time and normalized sport count once, in filename order. This is a local import. It does not sign into COROS or retrieve sleep from activity files.

## Output and privacy

- By default the reports go to `reports/<source>/<date>/`. Pass `--date YYYY-MM-DD` to end the window on another date, or `--output DIRECTORY` to choose a destination. Repeating a run replaces the two files there.
- Provider activity dates use the recorded local calendar day. File timestamps convert to the selected time zone. When exporting older files, set the date to match the desired training window.
- The app uses aggregate fields. The reports omit credentials, route coordinates, precise start times, athlete identifiers, activity names and raw responses. Summaries still contain personal information. Keep them out of version control.
- A missing measurement contributes nothing to the total. Check coverage before interpreting changes. A displayed recovery value can predate today. Check its **As of** date. The review is a training log prompt.
- If a request fails, check the secret name, key expiry, access and provider limits. If a file fails, verify that it is an uncompressed activity export. Share only synthetic reproductions when reporting bugs.

Run the offline tests with `python -m unittest discover -s tests -v`.
