"""Normalize public decision datasets into one schema.

Item: {id, benchmark, task_family, state_lang, query_lang, type, state, question,
       options:[{id, description, value}], positive_id, expected, pair_id}

(Named bench_data, not datasets, so it never shadows the HuggingFace package.)
"""
import hashlib
import json
import random
import sys

MAX_OPTIONS = 10
DEFAULT_S1MB_CONFIGS = ("contract_nli", "ethics", "laya__typed_decisions", "laya__enron_spam", "laya__ag_news")
BELEBELE_SEED = "open-decision-reading-v1-2026-09-16"  # same as scripts/build_reading_suite.py

STATE_KEYS = ["state", "input", "context", "payload", "document", "premise", "text", "passage"]
QUESTION_KEYS = ["question", "instruction", "instructions", "prompt", "query"]
OPTION_KEYS = ["options", "choices", "candidates", "criteria", "labels"]
EXPECTED_KEYS = ["answer", "expected", "label", "correct", "gold", "target", "expected_answer"]
PAIR_KEYS = ["pair_id", "pair", "contrastive_pair_id", "pair_key"]
FAMILY_KEYS = ["task_family", "category", "family", "task", "domain", "source", "subset"]
TYPE_KEYS = ["type", "kind", "question_type", "task_type"]


def _first(row, keys, default=None):
    for k in keys:
        if k in row and row[k] is not None and row[k] != "":
            return row[k]
    return default


def _as_text(v):
    if isinstance(v, str):
        return v
    return json.dumps(v, ensure_ascii=False, indent=1, sort_keys=True)


def _parse_options(raw):
    if isinstance(raw, str):
        raw = json.loads(raw)
    out = []
    if isinstance(raw, dict):
        for k, v in raw.items():
            desc = _first(v, ["description", "text", "content", "criteria"], k) if isinstance(v, dict) else v
            out.append((str(k), str(desc), v.get("value") if isinstance(v, dict) else None))
        return out
    for i, o in enumerate(raw):
        if isinstance(o, dict):
            oid = str(_first(o, ["id", "key", "label", "name"], i))
            desc = str(_first(o, ["description", "text", "content", "criteria", "name"], oid))
            out.append((oid, desc, o.get("value")))
        else:
            out.append((str(i), str(o), None))
    return out


def _resolve_expected(raw, opts):
    ids = [o[0] for o in opts]
    if isinstance(raw, bool):
        raw = str(raw).lower()
    s = str(raw)
    if s in ids:
        return s
    if isinstance(raw, int) and 0 <= raw < len(opts):
        return ids[raw]
    for oid, desc, _ in opts:
        if desc.strip().casefold() == s.strip().casefold():
            return oid
    if len(s) == 1 and s.isalpha() and 0 <= ord(s.upper()) - 65 < len(opts):
        return ids[ord(s.upper()) - 65]
    raise ValueError("cannot resolve expected answer %r" % (raw,))


def _infer_type(raw_type, opts):
    t = str(raw_type or "").lower()
    if t in ("noul", "binary", "bool", "boolean", "yesno"):
        return "binary"
    if t == "score":
        return "score"
    return "choice"


def normalize_row(row, idx, benchmark, state_lang="en", query_lang="en"):
    state = _first(row, STATE_KEYS)
    question = _first(row, QUESTION_KEYS)
    raw_opts = _first(row, OPTION_KEYS)
    raw_exp = _first(row, EXPECTED_KEYS)
    if state is None or question is None or raw_opts is None or raw_exp is None:
        raise ValueError("unrecognized schema; columns=%s" % sorted(row))
    opts = _parse_options(raw_opts)
    if not 2 <= len(opts) <= MAX_OPTIONS:
        raise ValueError("unsupported option count %d" % len(opts))
    if len({o[1] for o in opts}) != len(opts):
        raise ValueError("duplicate option descriptions")
    expected = _resolve_expected(raw_exp, opts)
    typ = _infer_type(_first(row, TYPE_KEYS), opts)
    pair = _first(row, PAIR_KEYS)
    item = {"id": "%s:%s" % (benchmark, _first(row, ["id", "item_id", "uid"], idx)),
            "benchmark": benchmark, "task_family": str(_first(row, FAMILY_KEYS, "unknown")),
            "state_lang": state_lang, "query_lang": query_lang, "type": typ,
            "state": _as_text(state), "question": _as_text(question),
            "options": [{"id": o[0], "description": o[1], "value": o[2]} for o in opts],
            "positive_id": None, "expected": expected,
            "pair_id": None if pair is None else "%s:%s" % (benchmark, pair)}
    if typ == "binary":
        yes = [o[0] for o in opts if o[1].strip().lower() in ("yes", "true", "1", "positive")]
        item["positive_id"] = yes[0] if yes else opts[0][0]
    return item


def normalize_decidebench_row(row, idx):
    return normalize_row(row, idx, "decidebench")


def _safe_json_loads(v):
    if isinstance(v, str):
        try:
            return json.loads(v)
        except Exception:  # noqa: BLE001
            return v
    return v


def _extract_s1mb_expected(targets, dec_id, opts):
    if isinstance(targets, dict):
        targets = [targets]
    if not isinstance(targets, list) or not targets:
        raise ValueError("missing S1MB targets")
    target = next((t for t in targets if isinstance(t, dict) and t.get("decision_id") == dec_id), targets[0])
    if not isinstance(target, dict):
        return _resolve_expected(target, opts)
    for key in ("distribution", "probabilities", "probs", "scores"):
        dist = _safe_json_loads(target.get(key))
        if isinstance(dist, dict) and dist:
            best = max(dist, key=lambda k: float(dist[k]))
            return _resolve_expected(best, opts)
        if isinstance(dist, list) and len(dist) == len(opts):
            best_idx = max(range(len(dist)), key=lambda i: float(dist[i]))
            return opts[best_idx][0]
    for key in ("expected", "answer", "label", "criterion_id", "choice", "value", "target"):
        if key in target and target[key] is not None:
            return _resolve_expected(target[key], opts)
    raise ValueError("cannot resolve S1MB target %r" % (target,))


def normalize_s1mb_row(row, idx):
    if isinstance(row.get("input"), dict) and "decisions" in row["input"]:
        inp = row["input"]
        decisions = inp.get("decisions") or []
        if not decisions:
            raise ValueError("S1MB row has no decisions")
        dec = decisions[0]
        raw_state = _safe_json_loads(inp.get("state_json", inp.get("state")))
        if raw_state is None:
            raise ValueError("S1MB row missing state")
        raw_q = _safe_json_loads(dec.get("instructions_json", dec.get("instructions", dec.get("question"))))
        if raw_q is None:
            raise ValueError("S1MB row missing instructions")
        raw_crit = dec.get("criteria") or dec.get("options") or []
        opts = []
        for i, c in enumerate(raw_crit):
            if isinstance(c, dict):
                oid = str(c.get("id", i))
                desc = _safe_json_loads(c.get("description_json", c.get("description", oid)))
                opts.append((oid, _as_text(desc), c.get("value")))
            else:
                opts.append((str(i), str(c), None))
        if not 2 <= len(opts) <= MAX_OPTIONS:
            raise ValueError("unsupported option count %d" % len(opts))
        if len({o[1] for o in opts}) != len(opts):
            raise ValueError("duplicate option descriptions")
        expected = _extract_s1mb_expected(row.get("targets"), dec.get("id"), opts)
        typ = _infer_type(dec.get("type"), opts)
        lang = str(row.get("language") or "en")
        group = row.get("group_id")
        item = {
            "id": "s1mb:%s" % row.get("case_id", idx),
            "benchmark": "s1mb",
            "task_family": str(_first(row, FAMILY_KEYS, "unknown")),
            "state_lang": lang,
            "query_lang": lang,
            "type": typ,
            "state": _as_text(raw_state),
            "question": _as_text(raw_q),
            "options": [{"id": o[0], "description": o[1], "value": o[2]} for o in opts],
            "positive_id": None,
            "expected": expected,
            "pair_id": None if not group else "s1mb:%s" % group,
        }
        if typ == "binary":
            yes = [o[0] for o in opts if o[1].strip().lower() in ("yes", "true", "1", "positive")]
            item["positive_id"] = yes[0] if yes else opts[0][0]
        return item
    return normalize_row(row, idx, "s1mb")


def build_belebele_items(en_rows, zh_rows, max_families=32):
    """Deterministic selection identical to scripts/build_reading_suite.py."""
    ds = {}
    for lang, rows in (("en", en_rows), ("zh", zh_rows)):
        ds[lang] = {(r["link"], r["question_number"]): r for r in rows}
        if len(ds[lang]) != len(rows):
            raise ValueError("duplicate source keys")
    if set(ds["en"]) != set(ds["zh"]):
        raise ValueError("unaligned language sources")
    links = sorted({k[0] for k in ds["en"]},
                   key=lambda k: hashlib.sha256((BELEBELE_SEED + k).encode()).hexdigest())[:max_families]
    keys = [min((k for k in ds["en"] if k[0] == link), key=lambda k: k[1]) for link in links]
    items = []
    for key in keys:
        group = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]
        for sl in ("en", "zh"):
            for ql in ("en", "zh"):
                q = ds[ql][key]
                items.append({
                    "id": "belebele:%s:%s:%s" % (group, sl, ql), "benchmark": "belebele",
                    "task_family": "reading_comprehension", "state_lang": sl, "query_lang": ql,
                    "type": "choice", "state": ds[sl][key]["flores_passage"], "question": q["question"],
                    "options": [{"id": str(i), "description": q["mc_answer%d" % i], "value": None} for i in range(1, 5)],
                    "positive_id": None, "expected": str(q["correct_answer_num"]), "pair_id": None})
    return items


# ---------------------------------------------------------------- remote loaders
def _load_hf_rows(repo, config=None, split_pref=("test", "validation", "train")):
    from datasets import load_dataset
    ds = load_dataset(repo, config) if config is not None else load_dataset(repo)
    for s in split_pref:
        if s in ds:
            return list(ds[s])
    return [r for s in ds for r in ds[s]]


def _normalize_all(rows, fn, name):
    items, errors = [], []
    for i, r in enumerate(rows):
        try:
            items.append(fn(r, i))
        except Exception as exc:  # noqa: BLE001 - report schema trouble, keep going
            errors.append(str(exc))
    if not items:
        sample = rows[0] if rows else None
        raise RuntimeError("%s: no usable rows (%d errors). first error: %s; first row: %s" % (
            name, len(errors), errors[:1], json.dumps(sample, ensure_ascii=False, default=str)[:600]))
    print("[data] %s: %d usable, %d skipped" % (name, len(items), len(errors)), flush=True)
    return items


def load_decidebench(limit=None):
    items = _normalize_all(_load_hf_rows("choyiny/decidebench"), normalize_decidebench_row, "decidebench")
    return items[:limit] if limit else items


def load_s1mb(limit=300, configs=None):
    cfgs = tuple(configs) if configs is not None else DEFAULT_S1MB_CONFIGS
    items = []
    errors = []
    for cfg in cfgs:
        try:
            rows = _load_hf_rows("hotchpotch/S1MB-english-v1", config=cfg)
            cfg_items = _normalize_all(rows, normalize_s1mb_row, "s1mb/%s" % cfg)
            for it in cfg_items:
                if it.get("task_family") in (None, "", "unknown"):
                    it["task_family"] = cfg
                suffix = it["id"].split(":", 1)[1] if ":" in it["id"] else it["id"]
                it["id"] = "s1mb:%s:%s" % (cfg, suffix)
            items.extend(cfg_items)
        except Exception as exc:  # noqa: BLE001
            errors.append("%s: %s" % (cfg, exc))
            print("[data] s1mb/%s FAILED: %s" % (cfg, exc), file=sys.stderr, flush=True)
    if not items:
        raise RuntimeError("s1mb: no usable rows across configs %s (%s)" % (list(cfgs), "; ".join(errors[:2])))
    return stratified_slice(items, limit) if limit else items


def load_belebele(max_families=32):
    from huggingface_hub import hf_hub_download
    rows = {}
    for lang, code in (("en", "eng_Latn"), ("zh", "zho_Hans")):
        path = hf_hub_download("facebook/belebele", "data/%s.jsonl" % code, repo_type="dataset")
        with open(path, encoding="utf-8") as f:
            rows[lang] = [json.loads(line) for line in f if line.strip()]
    return build_belebele_items(rows["en"], rows["zh"], max_families)


# ---------------------------------------------------------------- slices
def stratified_slice(items, limit, seed="openjev-step1"):
    """Deterministic slice that keeps task families balanced."""
    if len(items) <= limit:
        return list(items)
    groups = {}
    for it in items:
        groups.setdefault(it["task_family"], []).append(it)
    rng = random.Random(seed)
    for g in groups.values():
        g.sort(key=lambda x: x["id"])
        rng.shuffle(g)
    out, i = [], 0
    names = sorted(groups)
    while len(out) < limit:
        added = False
        for n in names:
            if i < len(groups[n]) and len(out) < limit:
                out.append(groups[n][i])
                added = True
        if not added:
            break
        i += 1
    return out


def make_permutation_slice(items, limit=100, seed="openjev-perm"):
    """Return (originals, shifted): the same items with options rotated by one."""
    pool = sorted(items, key=lambda x: hashlib.sha256((seed + x["id"]).encode()).hexdigest())[:limit]
    shifted = []
    for it in pool:
        c = dict(it)
        c["options"] = it["options"][1:] + it["options"][:1]
        shifted.append(c)
    return pool, shifted


def make_multi_question_slice(items, n_contexts=8, questions_per_context=8):
    """Payloads of (state, [question items]) sharing one context; needs repeated states.

    Questions are formed by re-asking each context with other questions of the same
    benchmark (latency-only workload, answers are ignored)."""
    by_state = {}
    for it in items:
        by_state.setdefault(it["state"], []).append(it)
    states = sorted(by_state, key=lambda s: -len(by_state[s]))[:n_contexts]
    pool = sorted(items, key=lambda x: x["id"])
    payloads = []
    for k, state in enumerate(states):
        qs = list(by_state[state])[:questions_per_context]
        j = k
        while len(qs) < questions_per_context:
            qs.append(pool[j % len(pool)])
            j += 7
        payloads.append({"state": state, "questions": qs})
    return payloads
