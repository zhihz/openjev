"""Bounded balanced intent pilot. Splits keep translations and duplicate texts together."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decisionmaking.data import audit_splits
from decisionmaking.schema import Option, Question, Record

ROOT = Path(__file__).resolve().parents[1]
INTENTS = {
    "alarm_set": ("设置闹钟或叫醒提醒", "Set an alarm or wake-up reminder"),
    "alarm_remove": ("删除或取消闹钟", "Delete or cancel an alarm"),
    "calendar_set": ("创建日历事件或预约", "Create a calendar event or appointment"),
    "calendar_query": ("查询日历安排或预约", "Check calendar events or appointments"),
    "play_music": ("播放歌曲或音乐", "Play songs or music"),
    "weather_query": ("查询天气或天气预报", "Ask about weather or the forecast"),
    "takeaway_order": ("订购外卖食物", "Order takeaway food"),
    "transport_query": ("查询公共交通时间或路线", "Ask about public transport times or routes"),
}


def digest(x):
    return hashlib.sha256(x.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-per-class", type=int, default=48)
    parser.add_argument("--eval-per-class", type=int, default=16)
    args = parser.parse_args()
    raw = []
    for locale in ["en-US", "zh-CN"]:
        raw += [json.loads(x) for x in (ROOT / f"data/raw/{locale}.jsonl").read_text().splitlines() if x.strip()]
    raw = [r for r in raw if r["intent"] in INTENTS]
    # Drop all groups with text duplicated under different IDs, or inconsistent split metadata.
    texts, partitions = {}, {}
    for r in raw:
        texts.setdefault(r["utt"].strip().casefold(), set()).add(str(r["id"]))
        partitions.setdefault(str(r["id"]), set()).add(r["partition"])
    bad = set().union(*(ids for ids in texts.values() if len(ids) > 1))
    bad |= {gid for gid, parts in partitions.items() if len(parts) != 1}
    pools = {}
    for r in raw:
        gid = str(r["id"])
        if gid in bad:
            continue
        split = {"train": "train", "test": "test", "dev": "validation"}[r["partition"]]
        if split == "validation" and int(digest(gid)[:8], 16) % 2:
            split = "calibration"
        key = (split, r["locale"], r["intent"])
        pools.setdefault(key, []).append(r)
    out = ROOT / "data/processed"
    out.mkdir(exist_ok=True, parents=True)
    manifests = {}
    for split in ["train", "validation", "calibration", "test"]:
        rows = []
        for locale, lang, pos in [("en-US", "en", 1), ("zh-CN", "zh", 0)]:
            for intent in INTENTS:
                pool = sorted(pools.get((split, locale, intent), []), key=lambda r: digest(str(r["id"])))
                limit = args.train_per_class if split == "train" else args.eval_per_class
                for r in pool[:limit]:
                    options = [Option(id=k, description=v[pos]) for k, v in INTENTS.items()]
                    q = Question(id="intent", type="choice", question="用户想做什么？" if lang == "zh" else "What does the user want to do?", options=options)
                    common = dict(group_id=f"massive:{r['id']}", language=lang, source="Amazon MASSIVE 1.1 (CC-BY-4.0)", state=r["utt"])
                    rows.append(Record(id=f"{locale}:{r['id']}:choice", question=q,
                        target=[float(k == intent) for k in INTENTS], **common))
                    # Balanced positive/negative binary tasks; same family and split as choice.
                    positive = int(digest(str(r["id"]))[8:16], 16) % 2 == 0
                    negatives = [k for k in INTENTS if k != intent]
                    probe = intent if positive else negatives[int(digest(str(r["id"]))[16:24], 16) % len(negatives)]
                    desc = INTENTS[probe][pos]
                    bq = Question(id="binary", type="binary", question=f"用户是否想要：{desc}？" if lang == "zh" else f"Does the user want to: {desc}?",
                        positive_id="yes", options=[Option(id="yes", description="是，用户提出了该请求。" if lang == "zh" else "Yes, the user requests this."),
                                                    Option(id="no", description="否，用户没有提出该请求。" if lang == "zh" else "No, the user does not request this.")])
                    rows.append(Record(id=f"{locale}:{r['id']}:binary", question=bq, target=[float(positive), float(not positive)], **common))
        (out / f"{split}.jsonl").write_text("\n".join(r.model_dump_json() for r in rows)+"\n")
    manifests["splits"] = audit_splits({s: out / f"{s}.jsonl" for s in ["train", "validation", "calibration", "test"]})
    manifests.update({"intent_order": list(INTENTS), "discarded_duplicate_groups": len(bad), "config": vars(args),
        "scope": "8-intent closed-set balanced pilot; choice and derived binary; no ordinal labels or unseen-task claim"})
    (out / "manifest.json").write_text(json.dumps(manifests, ensure_ascii=False, indent=2))
    print(json.dumps(manifests, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
