from datetime import date

from advisor.skills.research.filing_source import CNInfo


class Cache:
    def __init__(self):
        self.data = {}

    def cache_get(self, key):
        return self.data.get(key)

    def cache_set(self, key, value, _hours):
        self.data[key] = value


class Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class Client:
    def __init__(self, rows):
        self.rows = rows

    def post(self, *_args, **_kwargs):
        return Response({"announcements": self.rows, "hasMore": False})


def row(report_id):
    return {"secCode": "600309", "announcementTitle": "万华化学2022年年度报告",
            "announcementId": report_id,
            "adjunctUrl": f"finalpage/2023-03-21/{report_id}.PDF"}


def source(rows, pages, monkeypatch):
    cninfo = CNInfo(Cache())
    cninfo.client = Client(rows)
    monkeypatch.setattr(CNInfo, "companies", lambda self: [
        {"code": "600309", "zwjc": "万华化学", "orgId": "gssh0600309"},
    ])
    monkeypatch.setattr(CNInfo, "pages", lambda self, report: pages[report.id])
    return cninfo


def test_reports_drop_summary_and_identical_copies(monkeypatch):
    pages = {
        "1216168735": ("sha-summary", ["万华化学集团股份有限公司\n2022 年年度报告摘要"]),
        "1216168736": ("sha-full", ["万华化学集团股份有限公司\n2022 年年度报告"]),
        "1216168737": ("sha-full", ["万华化学集团股份有限公司\n2022 年年度报告"]),
    }
    cninfo = source([row(key) for key in pages], pages, monkeypatch)

    found = cninfo.reports("600309", 2022, date(2024, 6, 30))

    assert [report.id for report in found] == ["1216168736"]


def test_reports_keep_distinct_full_versions(monkeypatch):
    pages = {
        "1": ("sha-one", ["2022 年年度报告\n公司代码：600309"]),
        "2": ("sha-two", ["2022 年年度报告\n公司代码：600309"]),
    }
    cninfo = source([row(key) for key in pages], pages, monkeypatch)

    found = cninfo.reports("600309", 2022, date(2024, 6, 30))

    assert [report.id for report in found] == ["1", "2"]
