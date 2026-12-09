"""Bounded comparison of exact four-term readout rewrites on frozen digits models."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from time import perf_counter

from lorenzo_circuit.compiler import Graph, bits, model_from_json_bytes, predict
from lorenzo_circuit.pinned import MDAI_SHA256, load_mdai

from .abc_balanced import ABC_COMMIT, abc_command, cec_result
from .balanced import compile_balanced, max_pair, reduce_adjacent
from .optimizer import metrics, read_binary, write_binary
from .replay import calculate, data_sets

ROOT = Path(__file__).resolve().parents[2]
BASE = "strash; balance; rewrite; refactor; rewrite -z; balance"
RECIPES = {
    "pr": BASE,
    # Independently specified stronger recipe, not a reconstruction of Claude's recipe.
    "repeat_resub": "strash; " + "; ".join(
        ["balance; rewrite; refactor; resub -K 8 -N 2; rewrite -z; balance"] * 2
    ),
}
AI_MODES = ("anf", "positive_davio", "bounded_pair", "offset_carry_save")
DEF_MODES = ("abc_only", "rule_four", "ai_four", "rule_all", "reordered_original")
CUT_CAP_S = 1.0


def digest(value):
    return sha256(value).hexdigest()


def expected_cut(bias, weights):
    return [bias + sum(w for j, w in enumerate(weights) if a >> j & 1)
            for a in range(1 << len(weights))]


def make_table(g, v, values, order, width):
    addresses = [sum(((a >> k) & 1) << j for k, j in enumerate(order))
                 for a in range(1 << len(order))]
    controls = tuple(v[k] for k in order)
    return tuple(g.table(controls, tuple((values[a] >> b) & 1 for a in addresses))
                 for b in range(width))


def xor_all(g, xs):
    out = 0
    for x in xs:
        out = g.xor(out, x)
    return out


def algebraic(g, v, values, width):
    products = [1]
    for h in v:
        products += [g.and_(q, h) for q in products]
    out = []
    for bit in range(width):
        coeff = [(x >> bit) & 1 for x in values]
        for j in range(len(v)):
            for k in range(len(coeff)):
                if k >> j & 1:
                    coeff[k] ^= coeff[k ^ (1 << j)]
        out.append(xor_all(g, [x for x, c in zip(products, coeff, strict=True) if c]))
    return tuple(out)


def davio(g, v, values, width, order):
    def emit(v, ys):
        if not v:
            return ys[0]
        lo, hi = ys[::2], ys[1::2]
        return g.xor(emit(v[1:], lo),
                     g.and_(v[0], emit(v[1:], tuple(a ^ b for a, b in zip(lo, hi, strict=True)))))
    addresses = [sum(((a >> k) & 1) << j for k, j in enumerate(order))
                 for a in range(1 << len(v))]
    controls = tuple(v[i] for i in order)
    return tuple(emit(controls, tuple((values[a] >> b) & 1 for a in addresses))
                 for b in range(width))


def bounded_pair(g, v, bias, weights, width):
    def pair(v, ws, b):
        values = expected_cut(b, ws)
        n = min(w for w in range(1, width+1)
                if min(values) >= -(1 << (w-1)) and max(values) < 1 << (w-1))
        return (p := make_table(g, v, values, tuple(range(len(v))), n)) + (p[-1],)*(width-n)
    return g.add(pair(v[:2], weights[:2], bias), pair(v[2:], weights[2:], 0))


def offset_carry_save(g, v, bias, weights, width):
    # -a*h = a*(1-h)-a. Compress the unsigned weighted sum with 3:2 cells;
    # inject the accumulated constant in the same columns modulo 2**width.
    constant = bias + sum(min(0, w) for w in weights)
    cols = [[1] if b else [] for b in bits(constant, width)]
    for h, w in zip(v, weights, strict=True):
        for i, b in enumerate(bits(abs(w), width)):
            if b:
                cols[i].append(h ^ int(w < 0))
    for i, col in enumerate(cols):
        while len(col) > 2:
            a, b, c = col[:3]
            del col[:3]
            p = g.xor(a, b)
            col.append(g.xor(p, c))
            if i+1 < width:
                cols[i+1].append(g.or_(g.and_(a, b), g.and_(p, c)))
    rows = [tuple(c[i] if len(c) > i else 0 for c in cols) for i in range(2)]
    return g.add(*rows)


def cut_graph(kind, coeff, bias, width):
    g = Graph(len(coeff))
    v = g.inputs
    values = expected_cut(bias or 0, coeff)
    if kind == "original":
        terms = [bits(bias, width)] if bias is not None else []
        # For original local checks the constant is included only in the first group.
        terms += [tuple(h if c else 0 for c in bits(w, width)) for h,w in zip(v,coeff,strict=True)]
        out = reduce_adjacent(terms, g.add)
    elif isinstance(kind, tuple):
        out = make_table(g, v, values, kind, width)
    elif kind == "anf":
        out = algebraic(g, v, values, width)
    elif kind == "positive_davio":
        order = tuple(sorted(range(len(v)), key=lambda i: (-abs(coeff[i]), i)))
        out = davio(g, v, values, width, order)
    elif kind == "bounded_pair":
        out = bounded_pair(g, v, bias, coeff, width)
    elif kind == "offset_carry_save":
        out = offset_carry_save(g, v, bias, coeff, width)
    else:
        raise ValueError(kind)
    return g.export(out)


def verify_cut(mdai, aag, values, n, width):
    g = mdai.AIG.from_aag(aag)
    if len(g.input_names) != n or len(g.outputs) != width:
        raise ValueError("unexpected cut interface")
    for j, expected in enumerate(values):
        out = g.evaluate(tuple((j >> i) & 1 for i in range(n)))
        x = sum(q << i for i, q in enumerate(out))
        if x != (expected & ((1 << width) - 1)):
            return False
    return True


def insert_cut(g, mdai, leaves, text):
    cut = mdai.AIG.from_aag(text)
    a = [0, *leaves]
    def get(lit):
        return a[lit >> 1] ^ (lit & 1)
    for l, r in cut._gates:
        a.append(g.and_(get(l), get(r)))
    return tuple(get(lit) for lit in cut.outputs)


def compile_arm(model, mdai, arm):
    g = Graph(model.input_count)
    hidden = tuple(g.table(tuple(g.inputs[j] for j in u.inputs), u.table) for u in model.units)
    results = []
    scores = []
    for k, (bias, ws) in enumerate(zip(model.biases, model.weights, strict=True)):
        # Preserve precisely the PR's term boundaries: bias occupies slot 0.
        terms = [(None, bias)] + [(i, w) for i, w in enumerate(ws) if w]
        combined = []
        for start in range(0, len(terms), 4):
            block = terms[start:start+4]
            const = sum(w for i, w in block if i is None)
            ids = tuple(i for i, _ in block if i is not None)
            coef = tuple(w for i, w in block if i is not None)
            m = len(coef)
            if arm == "reordered_original" or m < 3:
                native = [bits(w, model.width) if i is None else
                          tuple(hidden[i] if c else 0 for c in bits(w, model.width)) for i, w in block]
                combined.append(reduce_adjacent(native, g.add))
                continue
            orders = list(permutations(range(m)))
            options = (AI_MODES if arm == "ai_four" else orders if arm == "rule_all" else
                       [orders[(len(orders)-1)*i//3] for i in range(4)])
            values = expected_cut(const, coef)
            unchanged, _ = cut_graph("original", coef, const if start == 0 else None, model.width)
            if not verify_cut(mdai, unchanged, values, m, model.width):
                raise ValueError("original cut disagrees with integer oracle")
            t0 = perf_counter()
            eligible = []
            attempts = []
            for q in options:
                if perf_counter()-t0 >= CUT_CAP_S:
                    raise TimeoutError(f"cut exceeded budget: {arm}, class {k}, start {start}")
                text, met = cut_graph(q, coef, const, model.width)
                got = metrics(mdai, text)
                if got != met or not verify_cut(mdai, text, values, m, model.width):
                    raise ValueError(f"invalid candidate: {arm}/{k}/{start}/{q}")
                label = "".join(map(str, q)) if isinstance(q, tuple) else q
                hx = digest(text.encode("ascii"))
                attempts.append({"candidate":label, **met, "sha256":hx})
                eligible.append(((met["and_count"], met["depth"], label), text, hx))
            winner, chosen, hx = min(eligible)
            dt = perf_counter()-t0
            if dt >= CUT_CAP_S:
                raise TimeoutError(f"cut exceeded budget: {arm}, class {k}, start {start}")
            combined.append(insert_cut(g, mdai, tuple(hidden[i] for i in ids), chosen))
            results.append({"class":k, "start":start, "inputs":list(ids), "bias":const, "weights":list(coef),
                            "attempts":attempts, "selected":winner[2], "selected_sha256":hx,
                            "checked_assignments_per_attempt":len(values), "evaluate_seconds":dt})
        total = reduce_adjacent(combined, g.add)
        scores.append(((*total[:-1], total[-1]^1), bits(k, model.output_count)))
    _, label = reduce_adjacent(scores, lambda a,b:max_pair(g,a,b))
    text, met = g.export(label)
    return text, met, results


def optimize(exe, path, raw, recipe, timeout):
    path.mkdir()
    (path/"input.aag").write_text(raw, encoding="ascii")
    write_binary(raw, path/"input.aig")
    t0 = perf_counter()
    _, code = abc_command(exe, path,
        "read_aiger input.aig; " + recipe + "; write_aiger abc.aig", timeout, "abc.log")
    dt = perf_counter()-t0
    if code != 0 or not (path/"abc.aig").is_file():
        raise RuntimeError(f"ABC optimization failed: {path.name}")
    out = read_binary(path/"abc.aig")
    (path/"abc.aag").write_text(out, encoding="ascii")
    log, code = abc_command(exe, path, "cec input.aig abc.aig", timeout, "cec.log")
    cec = "timeout" if code is None else cec_result(log, code)
    if cec != "equivalent":
        raise RuntimeError(f"ABC equivalence not confirmed: {path.name}: {cec}")
    return out, cec, dt


def summary(rows):
    return {
        "replaced_cuts":len(rows),
        "attempts":sum(len(q["attempts"]) for q in rows),
        "distinct_serializations_within_cut":sum(len({a["sha256"] for a in q["attempts"]}) for q in rows),
        "cut_assignment_checks":sum(len(q["attempts"])*q["checked_assignments_per_attempt"] for q in rows),
        "candidate_preselection_eval_seconds":sum(q["evaluate_seconds"] for q in rows),
        "winners_by_selection":dict(Counter(q["selected"] for q in rows)),
    }


def direct_cec(exe, path, timeout):
    log, code = abc_command(exe, path,
        "cec ../../abc_only/pr/input.aig abc.aig", timeout, "cec-vs-frozen.log")
    return "timeout" if code is None else cec_result(log,code)


def run(out, mdai, exe, timeout, whole_cec_timeout=10):
    digits = ROOT/"research"/"digits"
    finalists = json.loads((digits/"finalists.json").read_bytes())
    prior = json.loads(Path(__file__).with_name("abc-balanced-results.json").read_bytes())
    out.mkdir(parents=True, exist_ok=False)
    r = {"source_commit":"0434db7ebbbc667756863f6f457f63cdc1c380bb",
         "mdai_sha256":MDAI_SHA256,"abc_source_commit":ABC_COMMIT,"abc_execution_sha256":digest(exe.read_bytes()),
         "recipes":RECIPES,"candidate_gate":"exhaustive modulo 2^11 plus post-ABC CEC and replay",
         "cut_cap_seconds_per_arm":CUT_CAP_S,"whole_cec_timeout_s":whole_cec_timeout,"trained_again":False,"final_test_evaluated":False,
         "split_sha256":finalists["split_sha256"],"results":{}}
    for family, frozen in finalists["selected"].items():
        raw_model = (digits/frozen["checkpoint"]).read_bytes()
        if digest(raw_model) != frozen["checkpoint_sha256"]:
            raise ValueError("checkpoint changed")
        model = model_from_json_bytes(raw_model)
        if model.width != 11:
            raise ValueError("expected 11-bit frozen model")
        datasets = data_sets(digits/"split-receipt.json", finalists["split_sha256"], model.input_count)
        expected = {s:[predict(model, row) for row in rows] for s,rows in datasets.items()}
        family_out=out/family
        family_out.mkdir()
        observed = {}
        # Independent evaluator on the emitted full four-output AAG files.
        def observe(body):
            aig=mdai.AIG.from_aag(body)
            checked={s:calculate(model,aig,rows,expected[s]) for s,rows in datasets.items()}
            if any(x["mismatches"] for x in checked.values()):
                raise ValueError("serialized prediction mismatch")
            return {"sha256":digest(body.encode("ascii")),**metrics(mdai,body),"replay":checked}
        reference, refmet, _ = compile_balanced(model, "balanced")
        for arm in DEF_MODES:
            d=family_out/arm
            d.mkdir()
            body, met, cuts=((reference, refmet, []) if arm == "abc_only" else compile_arm(model, mdai, arm))
            if arm == "reordered_original" and met != refmet:
                raise ValueError("unchanged reordered metrics differ")
            rec=observe(body)
            if any(rec[k] != v for k,v in met.items()):
                raise ValueError("raw metrics mismatch")
            (d/"raw.aag").write_text(body,encoding="ascii")
            (d/"cuts.json").write_text(json.dumps(cuts,indent=2)+"\n")
            item={"before_abc":rec,"search":summary(cuts),"after_abc":{}}
            for name,recipe in RECIPES.items():
                post,cec,dt=optimize(exe,d/name,body,recipe,timeout)
                variant={**observe(post),"abc_cec_vs_own_input":cec,"abc_seconds":dt}
                if arm=="abc_only" and name=="pr":
                    old=prior["results"][family]["circuits"]["balanced_abc"]
                    if (variant["sha256"] != old["aag_sha256"]
                        or any(variant[k]!=v for k,v in old["metrics"].items())):
                        raise ValueError("previous ABC result did not reproduce")
                item["after_abc"][name]=variant
                print(family,arm,name,variant["and_count"],variant["depth"],cec,flush=True)
            observed[arm]=item
        jobs=[(arm,name) for arm in DEF_MODES for name in RECIPES]
        with ThreadPoolExecutor(max_workers=4) as pool:
            statuses=pool.map(lambda pair:direct_cec(exe,family_out/pair[0]/pair[1],whole_cec_timeout),jobs)
            for (arm,name),status in zip(jobs,statuses,strict=True):
                if status == "different":
                    raise ValueError(f"ABC direct CEC mismatch: {family}/{arm}/{name}")
                observed[arm]["after_abc"][name]["abc_direct_cec_vs_original_balanced"]=status
                print(family,arm,name,"direct CEC",status,flush=True)
        r["results"][family]={"model_sha256":digest(raw_model),"arms":observed}
        (out/"summary.json").write_text(json.dumps(r,indent=2)+"\n")
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--abc",required=True,type=Path)
    p.add_argument("--mdai-aig",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--timeout",type=int,default=60)
    p.add_argument("--whole-cec-timeout",type=int,default=10)
    a=p.parse_args()
    if a.timeout<=0 or a.whole_cec_timeout<=0:
        p.error("timeout must be positive")
    run(a.output,load_mdai(a.mdai_aig),a.abc.resolve(),a.timeout,a.whole_cec_timeout)


if __name__ == "__main__":
    main()
