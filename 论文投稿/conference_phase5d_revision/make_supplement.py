"""Build the separate Markdown supplement from the included numerical summaries."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "evidence"
SEEDS = ("42", "123", "456")
TASKS = {"samsum": "SAMSum", "smol": "SmolTalk2"}
METHOD = {"ce": "CE", "kd": "KD", "gate": "Gate", "current": "Current",
          "A": "Independent", "atkd": "ATKD", "dkd": "DKD",
          "weighted_ce": "Weighted CE", "kd_adapted": "KD, extra adaptation",
          "current_adapted": "Current, extra adaptation", "keep_mass": "Keep-mass"}
DASH = "—"


def records(name):
    with (DATA / name).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def indexed(name, *fields):
    rows = records(name)
    result = {tuple(r[k] for k in fields): r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f"{name}: duplicate key in {fields}")
    return result


def check(x, y, tol=1e-12):
    if not abs(float(x) - float(y)) <= tol:
        raise ValueError(f"Unexpected difference: {x} vs {y}")


def table(header, rows, labels=1):
    def line(values):
        if len(values) != len(header):
            raise ValueError(f"Expected {len(header)} cells: {values}")
        return "| " + " | ".join(map(str, values)) + " |"
    align = [":---"] * labels + ["---:"] * (len(header) - labels)
    return "\n".join(line(r) for r in [header, align, *rows])


def fmt(x):
    return f"{float(x):.6f}"


def diff(x):
    return f"{float(x):+.6f}"


def ci(r, field):
    return f"[{diff(r[field + '_lo'])}, {diff(r[field + '_hi'])}]"


def comparisons(out, students):
    pairs = indexed("paired.csv", "task", "contrast", "seed")
    out.append("""## S1. Paired changes under the output intervention

A positive NLL contrast favors the second method in a comparison such as CE minus KD. For a fixed method, the intervention gain is Original minus Row NLL. The shift in a method contrast is its Row value minus its Original value, paired **within** each student preparation. CE is shared, so the shift in CE minus KD equals the intervention gain for KD.

NLL SDs in S1 and S3 are sample standard deviations across paired adaptation seeds, not across base models or teachers. The marginal 95% intervals in this section come from `paired.csv`: 2,000 paired document bootstrap draws (seed 20261218) conditional on the selected checkpoints. Effects are averaged across available seeds within each document before resampling. NLL uses the resampled sum of loss divided by the resampled target count. ROUGE-L uses the mean over prompts. Intervals do not adjust for multiple comparisons; the script reads them rather than attempting to reconstruct them from SDs.""")
    changes = []
    for task, label in TASKS.items():
        seeds = SEEDS if task == "samsum" else SEEDS[:1]
        rows = []
        def add(title, name, terms, active, repair=False):
            def apply(seed, field):
                return sum(k * float(students[task, teacher, method, seed][field])
                           for k, teacher, method in terms)

            gains = [apply(s, "nll") for s in active]
            rl = [-apply(s, "rougeL") for s in active]
            for s, gain, delta in zip(active, gains, rl):
                p = pairs[task, name, s]
                check(gain, p["gain"])
                check(delta, p["delta_RL"])
            r = pairs[task, name, "mean"]
            check(len(active), r["n_seeds"])
            check(mean(gains), r["gain"])
            check(mean(rl), r["delta_RL"])
            sd = DASH
            if len(active) > 1:
                check(stdev(gains), r["gain_sd"])
                sd = fmt(stdev(gains))
            individual = [diff(g) for g in gains] + [DASH] * (3 - len(active))
            rows.append([title, *individual, diff(mean(gains)), sd, ci(r, "gain")])
            if repair:
                changes.append([label, title.split(": ")[-1], len(active),
                                diff(mean(gains)), diff(mean(rl)),
                                f"{sum(v > 0 for v in rl)}/{len(active)}", ci(r, "delta_RL")])

        for left, right, name in (("ce", "kd", "ce_minus_kd"),
                                  ("gate", "current", "gate_minus_current")):
            title = METHOD[left] + " − " + METHOD[right]
            shift = []
            for teacher in ("original", "row"):
                if (task, teacher, right, "42") not in students:
                    continue
                contrast = [(1, "none" if left == "ce" else teacher, left), (-1, teacher, right)]
                add(f"{title}, {teacher.title()}", teacher + "_" + name, contrast,
                    SEEDS if teacher == "original" else seeds)
                shift.extend(((1 if teacher == "row" else -1) * k, t, m)
                             for k, t, m in contrast)
            if left == "gate":
                add("Shift in Gate − Current", "change_in_gate_minus_current", shift, seeds)
        for method in ("kd", "gate", "current"):
            if (task, "row", method, "42") in students:
                add("Intervention: " + METHOD[method], "repair_" + method,
                    [(1, "original", method), (-1, "row", method)], seeds, True)
        out.append(f"### {label}: test NLL differences (nats per response target)")
        out.append(table(["Contrast", *SEEDS, "Mean", "SD", "Document interval"], rows))
    out.append("""### Does a lower student NLL translate to higher ROUGE-L?

For each method, positive gain denotes **lower** NLL under Row; positive ΔR-L denotes **higher** student ROUGE-L under Row (Row minus Original). SmolTalk2 has only one matched intervention pair per selective objective and no ordinary KD continuation under Row. The one-seed shifts use the corresponding Original seed, never the three-seed mean.""")
    out.append(table(["Task", "Method", "Pairs", "NLL gain", "ΔR-L", "ΔR-L > 0", "R-L interval"],
                     changes, 2))
    out.append("On SAMSum all three mean changes in student ROUGE-L are negative, with intervals spanning zero. On SmolTalk2 the interval for Current falls below zero for the single observed pair. Neither finding establishes the effect across new teacher fits.")


def endpoints(out, students, history):
    out.append("""## S2. Individual student checkpoints

The 35 entries in `students.csv` comprise 24 existing endpoints and 11 new continuations. For each task and seed, CE uses no teacher. Every student continuation starts from the same prepared checkpoint as its matched CE arm. Selection minimizes development NLL over the start, midpoint and end, retaining the earlier checkpoint in a tie. KD uses λ = 0.25, whereas Gate and Current use λ = 1. Comparing their intervention gains does not isolate the objective from the coefficient.

NLL includes the recorded final marker. Test NLL is the archived endpoint (`nll`), not the component rescore (`total`). The latter supports the two loss decompositions and can differ slightly from the endpoint through numerical rounding. The gain column is matched CE minus method NLL. R-L denotes greedy, stemmed ROUGE-L F1 on a 0–1 scale, with a 128-token cap. Do not pool these student panels with the 128 matched teacher prompts per task.""")
    if len(students) != 35:
        raise ValueError("Incomplete student table")
    seen = set()
    for task, label in TASKS.items():
        ref = students[task, "none", "ce", "42"]
        out.append(f"### {label}: {int(ref['targets']):,} targets in {int(ref['documents']):,} documents; "
                   f"{ref['generated']} generation prompts")
        rows = []
        for seed in SEEDS:
            ce = students[task, "none", "ce", seed]
            for teacher in ("none", "original", "row"):
                for method in ("ce", "kd", "gate", "current"):
                    key = (task, teacher, method, seed)
                    if key not in students:
                        continue
                    r = students[key]
                    seen.add(key)
                    for f in ("documents", "targets", "generated"):
                        check(r[f], ref[f])
                    if teacher != "row":
                        hist = history[task, method, seed]
                        check(hist["test_nll"], r["nll"])
                        check(hist["rougeL"], r["rougeL"])
                    gain = float(ce["nll"]) - float(r["nll"])
                    rows.append([seed, teacher.title(), METHOD[method], r["step"], fmt(r["dev_nll"]),
                                 fmt(r["nll"]), diff(gain) if method != "ce" else DASH,
                                 fmt(r["rougeL"])])
        out.append(table(["Seed", "Teacher", "Method", "Step", "Dev NLL", "Test NLL", "Gain", "R-L"],
                         rows, 3))
    if seen != set(students) or sum(k[1] == "row" for k in seen) != 11:
        raise ValueError("Unexpected student coverage")

def historical(out, history):
    out.append("""## S3. Earlier comparisons with the unmodified output head

These summaries use `results_multiseed.csv`. CE, KD, Gate and Current repeat the same Original or no-teacher endpoints as S2 for comparison, **not** additional replications. The other methods were not tested with Row. The historical baselines used the same student test sets and generation panels as S2.

### Baselines across three paired starts

Independent uses a separate aligned CE trajectory to set the minimum target probability in the teacher distribution. The table reports mean student scores and paired NLL differences against CE. The final column averages recorded training hours per seed. Independent includes both stages for a single use. The earlier SmolTalk2 CE stage includes cache production; wall times also reflect differences in logging and machine load. See S5 for the matched timing comparison.""")
    rows = []
    for task, label in TASKS.items():
        methods = ["ce", "kd", "dkd", "gate", "current"]
        if task == "smol":
            methods += ["A", "atkd"]
        for method in methods:
            runs = [history[task, method, s] for s in SEEDS]
            gains = [float(history[task, "ce", s]["test_nll"]) - float(r["test_nll"])
                     for s, r in zip(SEEDS, runs)]
            rows.append([label, METHOD[method], fmt(mean(float(r["test_nll"]) for r in runs)),
                         fmt(mean(float(r["rougeL"]) for r in runs)),
                         diff(mean(gains)) if method != "ce" else DASH,
                         fmt(stdev(gains)) if method != "ce" else DASH,
                         f"{mean(float(r['training_h']) for r in runs):.2f}"])
    out.append(table(["Task", "Arm", "Test NLL", "R-L", "CE − arm", "SD", "Hours"], rows, 2))
    out.append("""### Bounded development screens

Separate screens used student seed 42, temperature one and terminal development NLL at one quarter of the continuation budget. Each winner restarted from the prepared checkpoint for a full run, followed by seeds 123 and 456. The last column gives the selected full-run development NLL for seed 42 only. A dash indicates that the screen did not advance that arm. No test score entered the screen. Seed 42 contributes to both selection and the three-seed descriptions.

The first screen (`literature_selection.json`) used SmolTalk2 alone. The second (`smol_confirmation.json`, `samsum_confirmation.json`) selected separately on each task. These are token-level adaptations rather than reproductions of published benchmark scores.""")
    prior = json.loads((DATA / "literature_selection.json").read_text(encoding="utf-8"))
    scores = {x["name"]: x["final_dev_nll"] for x in prior["screens"]}
    rows = []
    for m, name in (("atkd", "ATKD"), ("todi", "ToDi")):
        full = fmt(history["smol", m, "42"]["dev_nll"]) if m == prior["method"] else DASH
        rows.append(["Earlier", "SmolTalk2", name, "250,000",
                     *[fmt(scores[f"screen_{m}_l{w}"]) for w in ("0.25", "1.0")], full])
    for task, label in TASKS.items():
        data = json.loads((DATA / f"{task}_confirmation.json").read_text(encoding="utf-8"))
        for m, name in (("dkd", "DKD"), ("aekt", "AEKT-NS")):
            full = DASH
            if m == data["mode"]:
                check(data["full42_dev"], history[task, m, "42"]["dev_nll"])
                full = fmt(data["full42_dev"])
            rows.append(["Later", label, name, f"{data['short_targets']:,}",
                         *[fmt(data["scores"][f"{task}_short_{m}_{w}"]) for w in (25, 100)], full])
    out.append(table(["Screen", "Task", "Method", "Short targets", "λ = 0.25", "λ = 1", "Full dev"],
                     rows, 3))
    out.append("""ATKD splits the batch by the median teacher uncertainty (one minus the probability of the observed token). The upper group, including ties, receives binary and conditional KL; the lower group receives conditional KL alone. Group means have weights 0.8 and 0.2. ToDi mixes forward and reverse contributions per vocabulary item, with a detached sigmoid of the teacher minus student log probability as the forward weight.

DKD gives unit weight to both the binary and the conditional KL. AEKT-NS omits serialization and adds an adaptive target term with coefficient 0.25. These binary splits use the **observed token at each position**, not a fixed stop ID. ATKD won the earlier screen and DKD won both later screens, all at λ = 0.25. The screens do not establish an optimal coefficient beyond the tested choices.""")
    out.append("""## S4. Single-start sensitivity checks on SmolTalk2

### Student seed 42: weighting and teacher exposure

Weighted CE retains only the online CE multiplier from Current. Its weights still require teacher scores and are recalculated on its own trajectory, not replayed from Current. Keep-mass uses the original teacher mass on alternatives even where the student assigns higher probability to the label. Extra adaptation continues fitting the teacher on the student continuation training partition. This changes data exposure, not just teacher NLL. None of these controls separates the designated output row.""")
    rows = []
    for m in ("ce", "weighted_ce", "kd", "current", "keep_mass", "kd_adapted", "current_adapted"):
        r = history["smol", m, "42"]
        rows.append([METHOD[m], fmt(r["dev_nll"]), fmt(r["test_nll"]), fmt(r["rougeL"])])
    out.append(table(["Method", "Dev NLL", "Test NLL", "R-L"], rows))
    improvement = (float(history["smol", "current", "42"]["dev_nll"]) -
                   float(history["smol", "keep_mass", "42"]["dev_nll"]))
    out.append(f"Keep-mass reduced development NLL by {fmt(improvement)} relative to Current, below "
               "the 0.001 expansion requirement. Its test result remains exploratory.")
    out.append("""### Holding the student start fixed and varying the teacher adaptation seed

A separate follow-up repeated Gate and Current at student seed 42 after the original test results were known. Teacher seed 42 is the original comparator, not a new pair. Teacher seed 123 is a second adaptation of the same base, not a fourth student preparation. Neither teacher uses Row. The student NLL contrast is Gate minus Current; the R-L contrast is Current minus Gate. Source: `teacher_pair.csv`.""")
    second = indexed("teacher_pair.csv", "teacher_seed", "method")
    rows = []
    for seed in ("42", "123"):
        a, b = second[seed, "gate"], second[seed, "current"]
        check(a["teacher_dev_nll"], b["teacher_dev_nll"])
        check(float(a["test_nll"]) - float(b["test_nll"]), b["gate_minus_current_nll"])
        check(float(b["rougeL"]) - float(a["rougeL"]), b["current_minus_gate_rouge"])
        rows.append([seed, fmt(a["teacher_dev_nll"]), fmt(a["test_nll"]), fmt(b["test_nll"]),
                     diff(b["gate_minus_current_nll"]), diff(b["current_minus_gate_rouge"])])
    out.append(table(["Teacher seed", "Teacher dev", "Gate test", "Current test", "NLL gap", "R-L gap"], rows))


def resources(out, students):
    out.append("""## S5. Measured costs and optimization

### Original teacher: matched update timings

The earlier comparison in `timing.csv` used the same SmolTalk2 batches on one RTX 3090. Four warm-up updates preceded three blocks of four timed updates each. SD is across block means, not seeds. Timings include update logging and applicable cache I/O, but exclude startup, validation and checkpoint writes. Pure CE does not run a teacher or write a reference cache.""")
    names = {**METHOD, "pure_ce": "Pure CE", "dkd_25": "DKD", "producer": "Reference production",
             "consumer": "Reference use", "A1": "Independent, one use", "A3": "Independent, three uses"}
    rows = []
    for r in records("timing.csv"):
        rows.append([names[r["arm"]], f"{float(r['step']):.3f}",
                     f"{float(r['sd']):.3f}" if r["sd"] else DASH, f"{float(r['tps']):.1f}",
                     f"{float(r['peak']):.2f}", f"{float(r['relative_to_ce']):.2f}"])
    out.append(table(["Training path", "s/update", "SD", "Targets/s", "Peak GiB", "× pure CE"], rows))
    out.append("""Independent cost per consumer equals the cost of using the reference plus the cost of producing it divided by the number of uses. The amortized case requires the same prepared student and batch plan; the three different seeds cannot share this cache. These are not inference timings or measurements of a Row student run.

### Output-intervention study: charged GPU hours

The follow-up ledger (`budget.csv`) counts elapsed time plus one second per attempt, including a failed smoke test. These hours exclude earlier preparation and training. They are not obtained by extrapolating the block timings.""")
    groups = {"smoke": "Smoke tests and retries", "fit_": "Teacher fits and development checks",
              "probe_": "Student probes", "fixed_samsum": "SAMSum continuations",
              "fixed_smol": "SmolTalk2 continuations", "teacher_": "Teacher test evaluation",
              "eval_fixed_": "Student test evaluation", "prev_": "Earlier student rescoring"}
    ledger = records("budget.csv")
    rows = []
    for prefix, name in groups.items():
        entries = [r for r in ledger if r["job"].startswith(prefix)]
        rows.append([name, len(entries), f"{sum(float(r['charge_h']) for r in entries):.5f}"])
    check(sum(row[1] for row in rows), len(ledger))
    rows.append(["Total", len(ledger), f"{sum(float(r['charge_h']) for r in ledger):.5f}"])
    out.append(table(["Activity", "Attempts", "GPU h"], rows))
    new = [r for r in students.values() if r["teacher"] == "row"]
    check(sum(float(r["gpu_h"]) for r in new),
          sum(float(r["charge_h"]) for r in ledger if r["job"].startswith("fixed_")))
    for r in new:
        check(r["clip"], 1)
        check(r["nonfinite"], 0)
    steps = sum(int(r["step"]) for r in new)
    out.append(f"All {len(new)} Row continuations selected the terminal checkpoint. All {steps:,} "
               "updates were finite and triggered global norm clipping at one "
               "(`CLIP_SATURATION_WARNING`). Finite values do not rule out an optimization effect. "
               "No clipping-threshold comparison is available.")


def main():
    students = indexed("students.csv", "task", "teacher", "method", "seed")
    history = indexed("results_multiseed.csv", "task", "method", "seed")
    out = ["# Supplement: paired distillation tests and historical controls",
           "S1–S2 report the stop-marker study. S3–S4 give historical context and S5 separates "
           "matched update timings from charged GPU hours. Test scores use the original test splits. "
           "The intervention study followed inspection of the historical tests; new checkpoints "
           "were selected on development data before new test evaluation.",
           "Regenerate with `python3 make_supplement.py` using the compact summaries in `evidence/`. "
           "This command checks the paired differences and renders the tables without running models. "
           "Rounding follows aggregation."]
    comparisons(out, students)
    endpoints(out, students, history)
    historical(out, history)
    resources(out, students)
    (ROOT / "SUPPLEMENT.md").write_text("\n\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
