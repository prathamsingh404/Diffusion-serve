"""Task scoring and calibration. Never execute generated programs."""

import ast
import json
import re
from collections import Counter, defaultdict
from statistics import mean


def normalize(text):
    return re.findall(r"\w+|[^\s\w]", text.casefold())


def validate(task, text, expected):
    if task == "json":
        try:
            obj = json.loads(text, parse_constant=lambda x: int(x))
        except (ValueError, RecursionError):
            return {"parse": False, "schema": False, "fields": False, "correct": False}
        fields = isinstance(obj, dict) and expected.keys() <= obj.keys()
        schema = (
            fields
            and obj.keys() == expected.keys()
            and all(type(obj[k]) is type(v) for k, v in expected.items())
        )
        return {
            "parse": True,
            "fields": fields,
            "schema": schema,
            "correct": schema and obj == expected,
        }
    if task == "code":
        try:
            tree = ast.parse(text[:8192])
            valid = any(
                isinstance(x, ast.FunctionDef) and x.name == expected for x in tree.body
            )
            return {"syntax": True, "named": valid, "correct": False}
        except (SyntaxError, ValueError, RecursionError):
            return {"syntax": False, "named": False, "correct": False}
    if task == "infill":
        return {"correct": text.strip() == expected.strip()}
    pred, gold = normalize(text), normalize(expected)
    matches = sum((Counter(pred) & Counter(gold)).values())
    return {
        "correct": pred == gold,
        "f1": 2 * matches / max(1, len(pred) + len(gold)),
        "empty": not pred,
    }


def check_split(data):
    seen = set()
    for row in data:
        if row["split"] not in ("development", "calibration", "test"):
            raise ValueError("invalid split")
        key = tuple(normalize(row["prompt"]))
        if key in seen:
            raise ValueError("duplicate prompt across dataset")
        seen.add(key)


def frontier(rows):
    def better(a, b):
        x = (-a["quality"], a["ms"], a["peak"])
        y = (-b["quality"], b["ms"], b["peak"])
        return x != y and all(i <= j for i, j in zip(x, y))

    return [b for b in rows if not any(better(a, b) for a in rows)]


def fit(rows, global_policy=False):
    groups = defaultdict(list)
    for r in rows:
        if r["split"] != "calibration":
            raise ValueError("calibration data only")
        groups[
            r["revision"], "*" if global_policy else r["task"], r["length"], r["name"]
        ].append(r)
    table = []
    for (rev, task, n, name), g in groups.items():
        prompts = [r["tokens"] for r in g]
        table.append(
            {
                "revision": rev,
                "task": task,
                "length": n,
                "name": name,
                "options": g[0]["options"],
                "low": min(prompts),
                "high": max(prompts),
                "quality": mean(int(r["correct"]) for r in g),
                "peak": max(r["peak"] for r in g),
                "ms": mean(r["ms"] for r in g),
                "completion": mean(r["status"] == "COMPLETED" for r in g),
                "samples": len({r["case"] for r in g}),
            }
        )
    return table


def choose(table, revision, task, tokens, length, budget, floor, tolerance=0.05):
    if not 0 <= floor <= 1 or not 0 <= tolerance <= 1:
        raise ValueError("invalid quality constraint")
    pool = [
        p
        for p in table
        if (p["revision"], p["task"], p["length"]) == (revision, task, length)
        and p["low"] <= tokens <= p["high"]
    ]
    baseline = next((p for p in pool if p["name"] == "reference"), None)
    if not baseline:
        return None, "out of distribution"
    candidates = [
        p
        for p in pool
        if p["peak"] <= budget
        and p["quality"] >= max(floor, baseline["quality"] - tolerance)
        and p["completion"] == 1
    ]
    if not candidates:
        return None, "infeasible"
    return min(candidates, key=lambda p: p["ms"]), None


def select_options(a, prompt, options, task, table, budget, floor):
    from .state import Options

    if options.policy != "auto":
        return options, None
    choice, why = choose(
        table,
        a.spec.revision,
        task,
        len(a.encode(prompt)),
        options.length,
        budget,
        floor,
    )
    if not choice:
        return Options(
            length=options.length,
            steps=options.length,
            trace=options.trace,
            seed=options.seed,
        ), why
    return Options(
        **dict(choice["options"], trace=options.trace, seed=options.seed)
    ), None
