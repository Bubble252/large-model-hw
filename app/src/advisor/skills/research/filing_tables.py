"""按年报财务指标表的标题、表头及更正栏定位原始单元格。"""
import re
from dataclasses import dataclass
from typing import Literal

from advisor.skills.research.filing_source import Report

TableVersion = Literal["original", "before", "after"]
TABLE = "主要会计数据和财务指标"
CASH_FLOW = "经营活动产生的现金流量净额"
GROWTH_METRICS = ("营业收入", CASH_FLOW)
METRICS = {"加权平均净资产收益率": "%", **dict.fromkeys(GROWTH_METRICS, "元")}
NUMBER = re.compile(r"(?<!\S)[+-]?\d[\d,]*(?:\.\d+)?%?(?!\S)")
YEAR = re.compile(r"(?<!\d)(20\d{2})\s*年(?!末)")
VERSION = re.compile(r"(?m)^\s*更正(前|后)\s*[:：]")
SECTION = re.compile(r"(?m)^\s*[一二三四五六七八九十]+[、.]")
MONEY_SCALES = {"元": 1, "千元": 1000, "万元": 10000, "百万元": 1000000}
MONEY_UNIT_NAME = "百万元|千元|万元|元"
MONEY_UNIT = re.compile(rf"(?:单位\s*[:：为]\s*(?:人民币\s*)?|人民币\s*)({MONEY_UNIT_NAME})(?![/／])")
MONEY_HEADING = re.compile(
    r"(?m)^[^\S\n\f]*(?:(?:[一二三四五六七八九十]+[、.]|\d+[.、 ]+)\s*)?"
    r"(?:(?:近|最近)[三五]年\s*|按\s*中国企业会计准则编制的\s*)?"
    + r"[^\S\n\f]*".join(TABLE) + r"[^\S\n\f]*$"
)


@dataclass(frozen=True)
class Cell:
    page: int
    line: int
    header: str
    row: str
    raw: str
    column: str
    unit: str
    prior_values: tuple[str, ...] = ()


def compact(text: str) -> str:
    return re.sub(r"\s+", "", text)


def table_cells(pages: list[str], metric: str, year: int, version: TableVersion,
                report_year: int | None = None) -> list[Cell]:
    unit = METRICS.get(metric)
    if unit is None:
        return []
    text = "\f".join(pages)
    # 只认目标表所在章节，排除附注与同名行。
    heading_pattern = re.compile(r"(?m)^\s*[一二三四五六七八九十]+[、.][^\f]{0,140}?" +
                                 r"\s*".join(TABLE))
    if version == "original" and report_year == year and metric in GROWTH_METRICS:
        heading_pattern = MONEY_HEADING
    cells = []
    for heading in heading_pattern.finditer(text):
        following = SECTION.search(text, heading.end())
        end = following.start() if following else len(text)
        if version == "original":
            if VERSION.search(text, heading.end(), end):
                continue
            start = heading.end()
        else:
            markers = list(VERSION.finditer(text, heading.end(), end))
            selected = next((m for m in markers if m[1] == ("前" if version == "before" else "后")), None)
            if selected is None:
                continue
            start = selected.end()
            end = next((m.start() for m in markers if m.start() > start), end)
        if version == "original" and report_year == year and metric in GROWTH_METRICS:
            cells.extend(_current_money_cells(text, start, end, metric, year))
        else:
            cells.extend(_cells_in_block(text, start, end, metric, year, unit))
    return cells


def _current_money_cells(text, start, end, metric, year):
    lines = text[start:end].split("\n")
    positions = [(m.start(), int(m[1]), i) for i, line in enumerate(lines[:24])
                 if not re.search(r"[：:。]", line) for m in YEAR.finditer(line)]
    prior = [p for p in positions if p[1] == year - 1]
    current = [p for p in positions if p[1] == year]
    header_pair = next(((a, b) for a in current for b in prior if a[0] < b[0] and abs(a[2] - b[2]) <= 2), None)
    if header_pair is None:
        return
    a, b = header_pair
    first_data = max(a[2], b[2]) + 1
    header_units = {m[1] for line in lines[:first_data + 5] for m in MONEY_UNIT.finditer(line)}
    if not header_units:
        unit_rows = [line for line in lines[first_data:first_data + 5]
                     if re.fullmatch(rf"\s*(?:(?:{MONEY_UNIT_NAME})\s*)+", line)]
        header_units = set(re.findall(MONEY_UNIT_NAME, " ".join(unit_rows)))
    if len(header_units) > 1:
        return
    indices = range(first_data, min(first_data + 35, len(lines)))
    unit = next(iter(header_units), "")
    header = " ".join(line.strip() for line in lines[min(a[2], b[2]):first_data])
    # Repeated adjustment labels indicate that the prior-year group has two columns.
    adjusted = any(len(re.findall(r"调整[前后]|重述[前后]", line)) >= 2 for line in lines[first_data-1:first_data+5])
    for index in indices:
        line = lines[index]
        if re.search(r"20\d{2}\s*年末|主要财务指标\s*$|一季度\s+二季度", line):
            break
        numbers = list(NUMBER.finditer(line))
        if len(numbers) < (3 if adjusted else 2) or numbers[0][0].endswith("%"):
            continue
        current_label = line[:numbers[0].start()]
        above = lines[max(first_data, index - 2):index]
        below = lines[index+1:index+4]
        option = next(((l, r, matched[1] or unit) for l in range(len(above) + 1)
                       for r in range(len(below) + 1)
                       if (matched := re.fullmatch(
                           re.escape(metric) + rf"(?:[（(]({MONEY_UNIT_NAME})[）)])?",
                           compact("".join([*above[len(above)-l:], current_label, *below[:r]])))
                       ) and (matched[1] or unit)), None)
        if option is None:
            continue
        left, right, row_unit = option
        before = text[:start + sum(len(s) + 1 for s in lines[:index - left])]
        row = " ".join(s.strip() for s in lines[index-left:index+right+1])
        if any(value[0].endswith("%") for value in numbers[1:3 if adjusted else 2]):
            continue
        yield Cell(before.count("\f") + 1, before.rsplit("\f", 1)[-1].count("\n") + 1,
                   header, row, numbers[0][0], f"{year}年", row_unit,
                   tuple(m[0] for m in numbers[1:3 if adjusted else 2]))


def _cells_in_block(text, start, end, metric, year, unit):
    cell_headers = {}
    offset = start
    lines = text[start:end].split("\n")
    for index, line in enumerate(lines):
        offset += len(line) + 1
        if len(YEAR.findall(line)) >= 2:
            # PDF 的同比列有时把“本年比上年”和“增减”排在上下两行。
            positions = [(m.start(), m[1]) for m in YEAR.finditer(line)]
            prev = lines[index - 1] if index else ""
            if match := re.search("本年比上年|同比增减", line):
                positions.append((match.start(), "同比"))
            elif match := re.search("本年比上年", prev):
                positions.append((match.start(), "同比"))
            cell_headers = dict((label, i) for i, (_, label) in enumerate(sorted(positions)))
            header = line.strip()
        numbers = list(NUMBER.finditer(line))
        if len(numbers) != len(cell_headers) or str(year) not in cell_headers:
            continue
        current = line[:numbers[0].start()]
        previous = lines[index - 1] if index else ""
        following = lines[index + 1] if index + 1 < len(lines) else ""
        label = compact(current)
        if unit == "元" and label not in {f"{metric}（元）", f"{metric}(元)"}:
            continue
        row = line.strip()
        if label not in {metric, f"{metric}（元）", f"{metric}(元)"}:
            if label and compact(current + following) == metric:
                row += " " + following.strip()
            elif not label and compact(previous + following) == metric:
                row = previous.strip() + " " + row + " " + following.strip()
            else:
                continue
        raw = numbers[cell_headers[str(year)]][0]
        if (unit == "%") != raw.endswith("%"):
            continue
        before = text[:offset - len(line) - 1]
        yield Cell(before.count("\f") + 1, before.rsplit("\f", 1)[-1].count("\n") + 1,
                   header, row, raw, f"{year}年", unit)


def correction_reference(pages: list[str], original: Report) -> tuple[int, str] | None:
    day = original.published
    date_pattern = rf"{day.year}年0?{day.month}月0?{day.day}日|{day.isoformat()}"
    report_name = rf"《[^》]{{0,100}}{original.year}年年度报告(?:全文)?》"
    for page, text in enumerate(pages, 1):
        match = re.search(rf"(?:{date_pattern})[^。]{{0,180}}?披露[^。]{{0,90}}?{report_name}", compact(text))
        if match:
            return page, match[0]
    return None
