# Daily Coach 训练日报

[English](README.md) · [MIT 许可](LICENSE)

每个人可以用自己的账号或手表导出文件生成一份 Markdown 日报和一份 JSON 摘要。无须数据库或 AI 密钥。日报列出昨天、含今天在内的最近 7 天和此前 7 天的运动次数、时长、距离和项目分布，并提示复盘训练量的变化。恢复指标会标出测量日期和有效天数。

## 先在本机试用

在项目目录内使用 Python 3.12 和系统时区数据库运行以下命令。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m daily_coach --output reports/demo
```

打开 `reports/demo/daily.md` 和 `reports/demo/daily.json`。演示模式在本地生成虚构活动，不连接运动平台。

## 选择数据来源

每次运行选择一种来源。Garmin 和本地文件都可以独立使用，无须注册 Intervals.icu。

| COACH_SOURCE | 准备工作 | 可用内容 |
| --- | --- | --- |
| `intervals` | 在 [Intervals.icu 设置](https://intervals.icu/settings)生成密钥，保存为 `INTERVALS_API_KEY` | 活动、睡眠、静息心率、HRV、CTL 和 ATL |
| `garmin` | 申请 [Garmin Connect 个人 API 密钥](https://developer.garmin.com/gc-developer-program/personal/personal-faq)，保存为 `GARMIN_PERSONAL_API_KEY` | 活动、静息心率及最近 7 天可用的睡眠和 HRV |
| `files` | 从高驰、Garmin 等设备导出 FIT 或 TCX 活动文件 | 运动类型、时长和距离，在本地导入 |
| `demo` | 无须配置 | 合成示例 |

数据覆盖取决于设备和平台权限。不同来源的移动时长和计时时长可能不同。[Intervals.icu 的 API](https://forum.intervals.icu/t/api-access-to-intervals-icu/609/1) 可能无法返回部分第三方活动。Garmin 个人 API 限本人非商业使用，密钥到期前请更新。MIT 许可适用于项目代码，各平台的服务条款仍然适用。

## 在 GitHub 上定时生成

1. 点击 **Use this template → Create a new repository**，选择 **Private**。只有可信任的人才应有仓库读取权限。
2. 在自己的私有仓库启用 Actions，进入 **Actions → Daily Coach → Run workflow**，选择默认分支。尚未配置时会跑演示。完成后下载名为 **daily-coach** 的产物，检查两份报告。
3. 进入 **Settings → Secrets and variables → Actions → Secrets**，新建表格中对应的一个仓库密钥。不要把密钥写到 Variables、工作流、命令参数或 Issue 中。
4. 在 **Variables** 里设置可选的 `COACH_TIMEZONE`，例如 `Asia/Shanghai`，默认 UTC。最后把 `COACH_SOURCE` 设为 `intervals` 或 `garmin`，手动运行一次检查。
5. 每天 UTC 07:17 触发定时任务。时区变量只控制报告日期。修改[工作流](.github/workflows/daily.yml)的 cron 可更改触发时间。删除 `COACH_SOURCE` 可暂停定时报告。

日报任务只在私有仓库的默认分支运行。工作流对仓库只有读取权限，两份报告作为私有 Actions 产物保留一天，不写入提交。仓库读者可以下载产物，请保持仓库私有。如果不想把摘要存到 GitHub，可以在本机运行。

## 本机直连或导入

通过密钥管理器或私有终端会话设置上表中对应的环境变量。以下直连命令任选一条。

```sh
python -m daily_coach --source intervals --timezone Asia/Shanghai
python -m daily_coach --source garmin --timezone Asia/Shanghai
```

高驰用户可在 [COROS Training Hub](https://support.coros.com/hc/en-us/articles/25002333092500-Requesting-a-Bulk-Export-of-COROS-Data) 选择 **Activity List → Export Data**，导出 FIT 或 TCX，将活动文件解压到仓库外的同一目录。Garmin 的 FIT 活动文件也可以这样使用。

```sh
python -m daily_coach --source files --input ../activities --timezone Asia/Shanghai
```

导入只读取指定目录下的活动文件，跳过符号链接。每个文件最大 32 MiB。FIT 需要包含运动会话，TCX 需要有分圈汇总和带时区的时间。开始时刻和归类后的运动类型相同时，按文件名顺序保留第一条。文件模式不登录高驰云端，也不从活动文件推断睡眠。

## 报告与隐私

- 默认输出到 `reports/<source>/<date>/`。可用 `--date YYYY-MM-DD` 回看历史，或用 `--output 目录` 指定保存位置。重复运行会替换该目录下的两份同名报告。
- 直连活动沿用平台记录的当地日期。文件时间按指定时区换算。缺失的测量不参与加总，请结合覆盖次数和最近测量日期阅读。
- 日报省略账号标识、活动名称、路线、具体起跑时刻、密钥和原始响应。汇总值仍属个人信息，请勿提交至代码仓库。
- 请求出错时，请检查密钥名、有效期、权限及平台限额。文件导入出错时，请检查是否已解压并包含运动记录。反馈问题请使用合成数据。
- 运行 `python -m unittest discover -s tests -v` 可执行离线测试。
