"""Append-only company dossiers using the Dingzhen evidence and dossier contracts."""
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from contracts.dossier import Claim, Dossier, QualityResult
from contracts.evidence import EvidenceCard, Metric

NAMES = {"301308": "江波龙", "600519": "贵州茅台"}


class Archive:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with sqlite3.connect(path) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS versions (
                ticker TEXT, version INTEGER, run TEXT UNIQUE, cutoff TEXT, record TEXT,
                PRIMARY KEY(ticker,version))""")

    def save(self, q, result):
        ticker = q["code"]
        now = datetime.now(timezone.utc)
        cards = []
        claims = []
        for e in result["evidence"]:
            metric = Metric(name=e["metric"], field=e["metric"], value=e["value"].replace(",", ""),
                           unit=e["unit"], period=e["year"], basis="ratio" if e["unit"] == "%" else "cumulative")
            card = EvidenceCard(id=e["id"], level="A", source_type="filing", title=e["title"],
                                source_url=f"{e['url']}#page={e['page']}", origin_id=e["id"],
                                published_at=e["date"], retrieved_at=now, as_of=q["cutoff"],
                                snapshot_hash=e["sha256"], excerpt=e["row"], metrics=[metric],
                                skill="read_metric", skill_version="1")
            cards.append(card.model_dump(mode="json"))
            claims.append(Claim(id=e["id"], text=f"{e['metric']} {e['value']}{e['unit']}",
                                kind="fact", evidence_ids=[card.id], status="verified"))
        with sqlite3.connect(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT record FROM versions WHERE run=?", (result["run"],)).fetchone()
            if existing:
                return json.loads(existing[0])
            prev = db.execute("SELECT max(version) FROM versions WHERE ticker=?", (ticker,)).fetchone()[0]
            dossier = Dossier(key=ticker, ticker=ticker, name=NAMES[ticker], version=(prev or 0)+1,
                              parent_version=prev, question=q["question"], as_of=q["cutoff"],
                              route="财报查证", status="committed" if cards else "partial",
                              quality=QualityResult(decision="pass" if cards else "partial", verified=len(cards)),
                              claims=claims, evidence_ids=[c["id"] for c in cards], summary=result["answer"],
                              task_id=result["run"], created_at=now)
            record = dict(result, dossier=dossier.model_dump(mode="json"), cards=cards)
            db.execute("INSERT INTO versions VALUES (?,?,?,?,?)", (ticker, dossier.version,
                       result["run"], q["cutoff"], json.dumps(record, ensure_ascii=False)))
            return record

    def history(self, ticker):
        with sqlite3.connect(self.path) as db:
            rows = db.execute("SELECT version,cutoff FROM versions WHERE ticker=? ORDER BY version DESC", (ticker,))
            return [{"version": v, "cutoff": d} for v, d in rows]

    def read(self, ticker, version):
        with sqlite3.connect(self.path) as db:
            row = db.execute("SELECT record FROM versions WHERE ticker=? AND version=?", (ticker,version)).fetchone()
            return json.loads(row[0]) if row else None
