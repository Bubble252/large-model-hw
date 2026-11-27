"""Build reproducible English plan SFT rows from an unmodified FinQA checkout."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
import hashlib
import json
import operator
from pathlib import Path
import re
import runpy
import subprocess

OPS = {"add": operator.add, "subtract": operator.sub, "multiply": operator.mul,
       "divide": operator.truediv, "greater": operator.gt}
NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:\s*%)?(?!\w)")
FINANCEBENCH = dict(zip(
    "3M|AES Corporation|AMD|Activision Blizzard|Adobe|Amazon|Amcor|American Express|American Water Works|Best Buy|Block|Boeing|CVS Health|Coca-Cola|Corning|Costco|Foot Locker|General Mills|JPMorgan|Johnson & Johnson|Kraft Heinz|Lockheed Martin|MGM Resorts|Microsoft|Netflix|Nike|Paypal|PepsiCo|Pfizer|Ulta Beauty|Verizon|Walmart".split("|"),
    "MMM AES AMD ATVI ADBE AMZN AMCR AXP AWK BBY SQ BA CVS KO GLW COST FL GIS JPM JNJ KHC LMT MGM MSFT NFLX NKE PYPL PEP PFE ULTA VZ WMT".split()))
SYSTEM = """Plan the arithmetic needed to answer the question from this filing page. Return a JSON object with steps in execution order. Each step has op (add, subtract, multiply, divide or greater), left, and right. For an operand use '<source>@<printed number>' (e.g. 'table_2.3@15%' identifies row 2, column 3, counting from zero), 'const_<number>' for a mathematical or unit conversion constant, or an earlier zero-based step reference (e.g. #0). A printed percent is divided by 100 during execution. The final step computes the requested quantity. Do not include the numerical answer."""

class Reject(ValueError):
    pass


def digest(data):
    return hashlib.sha256(data).hexdigest()


def norm(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


class QuestionIndex:
    """Find normalized exact matches and near copies by token trigram Jaccard."""
    def __init__(self):
        self.questions = {}
        self.by_trigram = defaultdict(set)

    @staticmethod
    def trigrams(question):
        words = question.split()
        return set(zip(words, words[1:], words[2:]))

    def add(self, question):
        if question in self.questions:
            return
        grams = self.trigrams(question)
        self.questions[question] = grams
        for gram in grams:
            self.by_trigram[gram].add(question)

    def contains(self, question):
        if question in self.questions:
            return True
        grams = self.trigrams(question)
        counts = Counter(candidate for gram in grams for candidate in self.by_trigram.get(gram, ()))
        return any(100 * shared >= 85 * (len(grams) + len(self.questions[candidate]) - shared)
                   for candidate, shared in counts.items())


def group(row):
    return "/".join(row["id"].split("/")[:2])


def read(path):
    return json.loads(path.read_text())


def decimal(text):
    text = str(text).replace(",", "").replace(" ", "")
    return Decimal(text.rstrip("%")) / (100 if text.endswith("%") else 1)


def literals(source):
    # FinQA sometimes repeats a negative value in accounting notation.
    source = re.sub(r"(-\d+(?:\.\d+)?%?)\s*\(\s*\d+(?:\.\d+)?\s*%?\s*\)", r"\1", source)
    return [m.group().replace(" ", "") for m in NUMBER.finditer(source)]


def context(row):
    texts = row["pre_text"] + row["post_text"]
    sources = {f"text_{i}": line for i, line in enumerate(texts)}
    for i, cells in enumerate(row["table"]):
        for j, cell in enumerate(cells):
            sources[f"table_{i}.{j}"] = cell
    data = {"question": row["qa"]["question"], "table": row["table"],
            "text": {f"text_{i}": line for i, line in enumerate(texts) if line.strip()}}
    return sources, data


def display_unit(answer, value):
    if isinstance(value, bool):
        if answer.strip().lower() == ("yes" if value else "no"):
            return "boolean"
        raise Reject("display_disagrees_or_missing")
    display = answer.lower().strip().replace(",", "")
    match = re.fullmatch(r"(?:\$\s*)?([-+]?\d+(?:\.\d+)?)\s*(%|percent|million|billion|thousand|times)?", display)
    if not match:
        raise Reject("unparsed_display")
    printed = Decimal(match[1])
    half_last_place = Decimal(5).scaleb(printed.as_tuple().exponent - 1)
    if match[2] in {"%", "percent"}:
        if abs(value * 100 - printed) <= half_last_place:
            return "fraction_to_percent"
        if abs(value - printed) <= half_last_place:
            return "percent_number"
    elif abs(value - printed) <= half_last_place:
        return match[2] or "as_printed"
    raise Reject("display_disagrees_or_missing")


def execute(steps, sources):
    values = {}
    def resolve(key):
        if key in values:
            return values[key]
        if key.startswith("const_"):
            return decimal(key[6:])
        address, token = key.split("@")
        if token not in literals(sources[address]):
            raise Reject("invalid_reference")
        return decimal(token)
    for i, step in enumerate(steps):
        values[f"#{i}"] = OPS[step["op"]](resolve(step["left"]), resolve(step["right"]))
    return values[f"#{len(steps)-1}"]


def convert(row, official):
    qa = row["qa"]
    sources, data = context(row)
    gold = qa["gold_inds"]
    positions = defaultdict(list)
    for address, line in sources.items():
        parent = address.split(".")[0]
        if parent not in gold:
            continue
        if parent.startswith("text") and gold[parent].strip() != line.strip():
            raise Reject("text_index_mismatch")
        for token in dict.fromkeys(literals(line)):
            positions[decimal(token)].append(f"{address}@{token}")
    steps = []
    def reference(arg):
        arg = arg.strip()
        if re.fullmatch(r"#\d+", arg) and int(arg[1:]) < len(steps):
            return arg
        if arg.startswith("const_"):
            val = arg[6:].replace("m1", "-1")
            decimal(val)
            return "const_" + val
        options = positions[decimal(arg)]
        if not options:
            raise Reject("missing_operand")
        if len({item.split("@")[0] for item in options}) != 1:
            raise Reject("ambiguous_operand")
        return options[0]

    for instruction in qa["program"].split("), "):
        match = re.fullmatch(r"(\w+)\(([^,]+), ([^,()]+)\)?", instruction)
        if not match or match[1] not in OPS:
            raise Reject("unsupported_program")
        steps.append({"op": match[1],
                      "left": reference(match[2]), "right": reference(match[3])})
    value = execute(steps, sources)
    if isinstance(value, bool):
        agrees = ("yes" if value else "no") == qa["exe_ans"]
    else:
        agrees = abs(value - decimal(qa["exe_ans"])) <= Decimal("0.0000051")
    if not agrees:
        raise Reject("execution_mismatch")
    invalid, result = official["eval_program"](official["program_tokenization"](qa["program"]), row["table"])
    if invalid or result != qa["exe_ans"]:
        raise Reject("official_reference_mismatch")
    unit = display_unit(qa["answer"], value)
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
                {"role": "assistant", "content": json.dumps({"steps": steps}, ensure_ascii=False)}]
    return {"messages": messages}, {"id": row["id"], "group": group(row),
            "program": qa["program"], "steps": len(steps), "execution": str(value),
            "reference": qa["exe_ans"], "display": qa["answer"], "display_mapping": unit,
            "gold_sources": sorted(gold), "official_replay": result,
            "messages_sha256": digest(json.dumps(messages, ensure_ascii=False).encode())}


def public_groups(public):
    groups = set()
    for case in public:
        if case["suite"] == "FinDVer":
            ticker, year = re.match(r"(.+?)-(\d{4})-", case["group"]).groups()
            # The filing date can be in the calendar year following the fiscal year.
            groups.update(f"{ticker}/{y}" for y in (int(year), int(year)-1))
        if case["suite"] == "FinanceBench":
            year = re.search(r"_(\d{4})", case["document"])[1]
            groups.add(f"{FINANCEBENCH[case['group']]}/{year}")
    return groups


def write_rows(path, rows):
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def build(repo, public_path, out):
    paths = {s: repo / "dataset" / (s + ".json") for s in ("train", "dev", "test", "private_test")}
    training = read(paths["train"])
    public = read(public_path)
    heldout = [row for s in paths if s != "train" for row in read(paths[s])]
    excluded = {group(row) for row in heldout} | public_groups(public)
    official = runpy.run_path(str(repo / "code/evaluate/evaluate.py"))
    questions = QuestionIndex()
    for row in heldout:
        questions.add(norm(row["qa"]["question"]))
    for row in public:
        questions.add(norm(row["question"].split("\n")[0]))
    # Exact duplicate pages can be filed under different report identifiers.
    def page(row):
        return digest(json.dumps([row["table"], row["pre_text"], row["post_text"]]).encode())
    heldout_pages = {page(row) for row in heldout}
    rejected = Counter()
    pool = []
    # Stable ordering within ties even if upstream rows are reordered.
    for row in sorted(training, key=lambda r: r["id"]):
        question = norm(row["qa"]["question"])
        try:
            if group(row) in excluded:
                raise Reject("evaluation_report")
            if questions.contains(question):
                raise Reject("duplicate_question")
            if page(row) in heldout_pages:
                raise Reject("duplicate_evaluation_page")
            item, audit = convert(row, official)
        except (InvalidOperation, ArithmeticError):
            rejected["invalid_numeric"] += 1
            continue
        except Reject as exc:
            rejected[str(exc)] += 1
            continue
        questions.add(question)
        pool.append((item, audit))
    groups = sorted({audit["group"] for _, audit in pool}, key=lambda g: digest(g.encode()))
    validation_groups = set()
    counts = Counter(a["group"] for _, a in pool)
    # Include intermediate-result supervision in the independent English split.
    complex_groups = {a["group"] for _, a in pool if a["steps"] >= 3}
    preferred_groups = set(sorted(complex_groups)[:2])
    groups.sort(key=lambda g: g not in preferred_groups)
    n_validation = 0
    for g in groups:
        if n_validation >= 40:
            break
        validation_groups.add(g)
        n_validation += counts[g]
    splits = {"train": [], "validation": []}
    for entry in sorted(pool, key=lambda e: (-e[1]["steps"], digest(e[1]["id"].encode()))):
        name = "validation" if entry[1]["group"] in validation_groups else "train"
        if name == "train" and len(splits[name]) >= 1500:
            rejected["train_cap"] += 1
            continue
        splits[name].append(entry)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split, entries in splits.items():
        entries.sort(key=lambda e: digest(e[1]["id"].encode()))
        write_rows(out / f"{split}.jsonl", [item for item, _ in entries])
        write_rows(out / f"{split}_audit.jsonl", [audit for _, audit in entries])
        summary[split] = {"rows": len(entries), "groups": len({a["group"] for _, a in entries}),
                          "steps": dict(Counter(a["steps"] for _, a in entries)),
                          "display_mapping": dict(Counter(a["display_mapping"] for _, a in entries))}
    manifest = {"source_commit": subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip(),
                "source_sha256": {s: digest(p.read_bytes()) for s,p in paths.items()},
                "public_cases_sha256": digest(public_path.read_bytes()), "public_counts": dict(Counter(x["suite"] for x in public)),
                "builder_sha256": digest(Path(__file__).read_bytes()), "input": len(training), "splits": summary,
                "rejected": dict(sorted(rejected.items())),
                "outputs_sha256": {p.name: digest(p.read_bytes()) for p in sorted(out.glob("*.jsonl"))}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--public-cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.repo, args.public_cases, args.output)
