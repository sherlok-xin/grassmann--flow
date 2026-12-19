"""Read-only checks on aggregate evidence. Optional --outputs verifies saved tokens."""
from pathlib import Path
from statistics import mean, stdev
from math import log
import argparse
import csv
import json
import hashlib

ROOT = Path(__file__).resolve().parent
E = ROOT / "evidence"
TASKS = ("smol", "samsum")
SEEDS = ("42", "123", "456")
END, NATIVE = 151645, 151643


def read(name):
    with (E / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def obj(name):
    return json.loads((E / (name + ".json")).read_text())


def index(rows, *keys):
    result = {tuple(r[k] for k in keys): r for r in rows}
    assert len(rows) == len(result)
    return result


students = index(read("students"), "task", "teacher", "method", "seed")
pairs = index(read("paired"), "task", "contrast", "seed")
teachers = index(read("teacher_dev") + read("teacher_test"), "task", "split", "variant")
bounds = {r["task"]: r for r in read("bound")}
prefix = {r["task"]: r for r in obj("prefix_audit")}
gate = obj("teacher_gate")


def close(a, b, tol=1e-12):
    assert abs(float(a) - float(b)) < tol, (a, b)


def check_scores():
    assert len(students) == 35 and len(teachers) == 16
    diffs = []
    for r in list(students.values()) + list(teachers.values()):
        rho = int(r["documents"]) / int(r["targets"])
        full = float(r["total"])
        for x in ((1-rho)*float(r["nonfinal"])+rho*float(r["marker"]),
                  float(r["hazard"])+(1-rho)*float(r["conditional"])):
            diffs.append(abs(x-full))
        close(r["nonfinal_share"], (1-rho)*float(r["nonfinal"]))
        close(r["marker_share"], rho*float(r["marker"]))
    err = max(abs(float(r["total"])-float(r["nll"])) for r in students.values())
    assert max(diffs) < 1e-8 and err < 5e-7
    print(f"35 students + 16 teacher rows: max identity error {max(diffs):.3g}; "
          f"max student rescore vs primary {err:.4g}")
    for t in TASKS:
        for split in ("dev", "test"):
            original = teachers[t, split, "original"]
            for m in ("bias", "row"):
                close(original["conditional"], teachers[t, split, m]["conditional"], 1e-8)
        orig, bias, row = [teachers[t, "dev", m] for m in ("original", "bias", "row")]
        gain = float(orig["total"])-float(row["total"])
        assert gain >= .02 and float(row["top1"]) >= .5 and gate[t]["pass_gate"]
        close(bounds[t]["bias_recovery"], (float(orig["total"])-float(bias["total"]))/gain)
        rho = int(orig["documents"])/int(orig["targets"])
        close(bounds[t]["conditional_bound"], (1-rho)*float(orig["conditional"])+rho*log(94))
        for split, field in (("dev", "dev_nll"), ("test", "nll")):
            ce = mean(float(students[t, "none", "ce", s][field]) for s in SEEDS)
            assert float(teachers[t, split, "row"]["total"]) < ce < float(teachers[t, split, "original"]["total"])
            if split == "dev":
                close(bounds[t]["ce_dev"], ce)
    for r in read("teacher_pairs") + read("dev_pairs"):
        a, b = [teachers[r["task"], r["split"], r[k]] for k in ("reference", "variant")]
        close(r["gain"], float(a["total"])-float(b["total"]))
        if r["split"] == "test":
            close(r["delta_RL"], float(b["rougeL"])-float(a["rougeL"]))


def difference(t, contrast, s, key):
    def value(a, b):
        return float(students[t, a if b != "ce" else "none", b, s][key])
    def d(name):
        return difference(t, name, s, key)
    if contrast == "change_in_gate_minus_current":
        return d("row_gate_minus_current") - d("original_gate_minus_current")
    if "_minus_repair_" in contrast:
        return d("repair_kd") - d("repair_" + contrast.rsplit("_", 1)[1])
    teacher, rest = contrast.split("_", 1)
    if teacher == "repair":
        return value("original", rest) - value("row", rest)
    left, right = rest.split("_minus_")
    return value(teacher, left) - value(teacher, right)


def contrasts():
    fields = ("gain", "delta_RL", "nonfinal_part", "marker_part", "hazard_part", "conditional_part")
    max_diff = 0
    for (t, c, s), r in pairs.items():
        if s != "mean":
            for k, f in zip(fields[:5], ("nll", "rougeL", "nonfinal_share", "marker_share", "hazard")):
                close(r[k], difference(t, c, s, f)*(-1 if f == "rougeL" else 1))
            ref = students[t, "none", "ce", s]
            close(r["conditional_part"], difference(t, c, s, "conditional") *
                  (1 - int(ref["documents"])/int(ref["targets"])))
            continue
        ss = [i for i in SEEDS if (t, c, i) in pairs]
        assert len(ss) == int(r["n_seeds"])
        for f in fields:
            vals = [float(pairs[t, c, i][f]) for i in ss]
            close(r[f], mean(vals))
            if f in fields[:2] and len(ss)>1:
                close(r[f+"_sd"], stdev(vals))
        for a, b in (fields[2:4], fields[4:]):
            max_diff = max(max_diff, abs(float(r[a])+float(r[b])-float(r["gain"])))
    assert max_diff < 1e-6
    for r in read("component_intervals"):
        close(r["mean"], pairs[r["task"], r["contrast"], "mean"][r["part"]])
    for s in SEEDS:
        for t in TASKS:
            r = pairs[t, "original_ce_minus_kd", s]
            assert float(r["gain"]) < 0 < min(float(r["nonfinal_part"]), float(r["conditional_part"]))
        for c in ("ce_minus_kd", "gate_minus_current"):
            assert float(pairs["samsum", "original_"+c, s]["gain"]) < 0 < float(pairs["samsum", "row_"+c, s]["gain"])
        for method in ("kd", "gate", "current"):
            r = pairs["samsum", "repair_"+method, s]
            assert float(r["nonfinal_part"]) < 0 < float(r["gain"])
            m = pairs["samsum", "repair_"+method, "mean"]
            assert float(m["delta_RL"]) < 0 and float(m["delta_RL_lo"]) < 0 < float(m["delta_RL_hi"])
    assert float(pairs["smol", "repair_current", "mean"]["delta_RL_hi"]) < 0
    new = [r for r in students.values() if r["teacher"] == "row"]
    assert len(new) == 11 and sum(int(r["step"]) for r in new) == 12100
    assert all(float(r["clip"]) == 1 and float(r["nonfinite"]) == 0 for r in new)
    print(f"Verified {len(pairs)} contrast rows, 6/6, 9/9 and both 3/3 reversals. "
          f"Max mean accounting vs primary difference: {max_diff:.3g}")


def check_prefix(folder):
    for t, record in prefix.items():
        for m, audit in record["variants"].items():
            r = teachers[t, "test", m]
            assert audit["exact_prefix"] == record["docs"] == int(r["generated"]) == 128
            if m in ("bias", "row"):
                close(audit["own"], r["rougeL"])
                close(audit["own"]-audit["rotated"], audit["difference"])
        if folder is None:
            print(t, "archived prefix audit only:", record["variants"]["row"]["exact_prefix"])
            continue
        def load(m):
            raw = (folder / ("teacher_"+t) / (m+".jsonl")).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == record["generation_sha256"][m]
            return [json.loads(line) for line in raw.splitlines()]
        def clean(r):
            ids = r["ids"]
            n = r["length"]
            assert not set(ids[:n]).intersection({END, NATIVE})
            assert len(ids) == n + int(ids[-1] in (END, NATIVE))
            return ids[:n]
        base = load("original")
        for m, audit in record["variants"].items():
            rows = load(m)
            assert len(base) == len(rows) == 128
            for x, y in zip(base, rows):
                assert x["document_hash"] == y["document_hash"]
                assert clean(y) == clean(x)[:y["length"]] and y["length"] <= x["length"]
            assert sum(y["length"] < x["length"] for x,y in zip(base,rows)) == audit["shorter"]
            counts = [sum(y["ids"][-1] == a for y in rows) for a in (END, NATIVE)]
            assert 128-sum(counts) == round(128*float(teachers[t,"test",m]["truncated"]))
            print(t, m, "verified prefixes 128/128; designated/native stops:", *counts)


def audit(folder=None):
    if not __debug__:
        raise RuntimeError("Run without -O: checks use assertions")
    head = next(h for h in obj("head_audit") if h["width"] == 2048)
    ids = head["alias_ids"]
    assert head["native_id"] == NATIVE and head["record_id"] == END
    assert len(set(ids)) == head["multiplicity"] == 94
    assert END in ids and 151644 in ids and NATIVE not in ids
    print("Label:", END, "decoder stops:", END, NATIVE)
    print("Archived head: K =", len(ids), "min ID =", min(ids),
          "; first-index argmax cannot select the label without ID-specific processing.")
    check_scores()
    contrasts()
    check_prefix(folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--outputs", type=Path, help="Optional private directory with teacher_TASK/*.jsonl")
    audit(p.parse_args().outputs)
