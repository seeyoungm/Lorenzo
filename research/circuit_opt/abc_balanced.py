"""Compare a fixed ABC recipe on serial and balanced frozen Lorenzo readouts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

from lorenzo_circuit.compiler import compile_aag, model_from_json_bytes, predict
from lorenzo_circuit.pinned import MDAI_SHA256, load_mdai
from .balanced import compile_balanced
from .optimizer import metrics, miter, read_binary, write_binary
from .replay import calculate, data_sets

ROOT = Path(__file__).resolve().parents[2]
ABC_COMMIT = '4669be7aff551411bb05fe724389300818625205'
RECIPE = 'read_aiger input.aig; strash; balance; rewrite; refactor; rewrite -z; balance; write_aiger abc.aig'


def digest(data):
    return sha256(data).hexdigest()


def cec_result(log, returncode):
    # ABC may return zero for an unproved or different network.
    statuses = set()
    for line in log.splitlines():
        if re.match(r'^Networks are equivalent(?:[. ]|$)', line):
            statuses.add('equivalent')
        if re.match(r'^Networks are NOT EQUIVALENT(?:[. ]|$)', line, flags=re.I):
            statuses.add('different')
    if 'different' in statuses:
        return 'different'
    return 'equivalent' if returncode == 0 and statuses == {'equivalent'} else 'inconclusive'


def abc_command(exe, root, command, budget, log_name):
    try:
        p = subprocess.run([str(exe), '-c', command], cwd=root,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=budget)
        log, code = p.stdout, p.returncode
    except subprocess.TimeoutExpired as e:
        log, code = e.stdout or b'', None
    (root / log_name).write_bytes(log)
    return log.decode(errors='replace'), code


def run_family(family, finalists, mdai, exe, output, abc_budget, z3_ms):
    digits = ROOT / 'research' / 'digits'
    chosen = finalists['selected'][family]
    model_bytes = (digits / chosen['checkpoint']).read_bytes()
    if digest(model_bytes) != chosen['checkpoint_sha256']:
        raise ValueError('frozen checkpoint digest mismatch')
    model = model_from_json_bytes(model_bytes)
    serial, serial_metrics = compile_aag(model)
    if digest(serial.encode('ascii')) != chosen['aag_sha256']:
        raise ValueError('frozen original AAG digest mismatch')
    balanced, balanced_metrics, _ = compile_balanced(model, 'balanced')
    old = json.loads(Path(__file__).with_name('balanced-results.json').read_bytes())
    if digest(balanced.encode('ascii')) != old['results'][family]['modes']['balanced']['aag_sha256']:
        raise ValueError('frozen balanced AAG digest mismatch')
    datasets = data_sets(digits/'split-receipt.json', finalists['split_sha256'], model.input_count)
    expected = {k: [predict(model, row) for row in rows] for k, rows in datasets.items()}
    observations = {}

    def observe(path, exact_metrics=None):
        raw = path.read_bytes()
        text = raw.decode('ascii')
        graph = mdai.AIG.from_aag(text)
        met = metrics(mdai, text)
        if exact_metrics is not None and exact_metrics != met:
            raise ValueError('compiler and independent AAG metrics disagree')
        replay = {k: calculate(model, graph, rows, expected[k]) for k, rows in datasets.items()}
        if any(case['mismatches'] for case in replay.values()):
            raise ValueError(f'replay disagreement in {path}: {replay}')
        return {'aag_sha256': digest(raw), 'metrics': met, 'replay': replay}

    for name, body, met in [('serial', serial, serial_metrics), ('balanced', balanced, balanced_metrics)]:
        root = output / family / name
        root.mkdir(parents=True, exist_ok=False)
        src = root / 'input.aag'
        src.write_text(body, encoding='ascii')
        observations[name] = observe(src, met)
        write_binary(src.read_text(encoding='ascii'), root / 'input.aig')
        _, code = abc_command(exe, root, RECIPE, abc_budget, 'abc-opt.log')
        if code != 0 or not (root/'abc.aig').is_file():
            raise RuntimeError(f'{family}/{name}: ABC optimization did not complete; see abc-opt.log')
        mapped = root / 'abc.aag'
        mapped.write_text(read_binary(root/'abc.aig'), encoding='ascii')
        post = observe(mapped)
        log, code = abc_command(exe, root, 'cec input.aig abc.aig', abc_budget, 'abc-cec.log')
        status = 'timeout' if code is None else cec_result(log, code)
        if status == 'different':
            raise ValueError(f'{family}/{name}: ABC CEC found a mismatch')
        post.update(abc_cec_vs_source=status,
                    input_aig_sha256=digest((root/'input.aig').read_bytes()),
                    output_aig_sha256=digest((root/'abc.aig').read_bytes()))
        observations[name + '_abc'] = post
        print(family, name, met, post['metrics'], status, flush=True)

    pairs = [('serial', 'balanced'), ('serial', 'serial_abc'), ('balanced', 'balanced_abc')]
    bodies = {'serial': serial, 'balanced': balanced}
    for name in ('serial', 'balanced'):
        bodies[name + '_abc'] = (output/family/name/'abc.aag').read_text(encoding='ascii')
    proofs = {}
    for lhs, rhs in pairs:
        status = miter(bodies[lhs], bodies[rhs], z3_ms) if z3_ms else 'not_run'
        if status == 'sat':
            raise ValueError(f'{family}: Z3 found {lhs} and {rhs} different')
        proofs[lhs + '_vs_' + rhs] = status
        print(family, lhs, rhs, status, flush=True)
    previous = json.loads(Path(__file__).with_name(f'{family}-report.json').read_bytes())['abc']
    serial_abc = observations['serial_abc']
    return {'model_sha256': digest(model_bytes), 'circuits': observations, 'flat_z3': proofs,
            'prior_serial_abc_exact_match': (serial_abc['aag_sha256'] == previous['aag_sha256']
                                             and serial_abc['metrics'] == previous['metrics'])}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--abc', required=True, type=Path)
    p.add_argument('--mdai-aig', required=True, type=Path)
    p.add_argument('--family', choices=('lut', 'threshold'), action='append')
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--abc-timeout', type=int, default=60, help='Seconds per ABC invocation')
    p.add_argument('--z3-timeout-ms', type=int, default=10000, help='Milliseconds per miter; 0 skips')
    a = p.parse_args()
    if a.abc_timeout <= 0 or a.z3_timeout_ms < 0:
        p.error('invalid timeout')
    exe = a.abc.resolve()
    mdai = load_mdai(a.mdai_aig)
    src = (ROOT/'research'/'digits'/'finalists.json').read_bytes()
    finalists = json.loads(src)
    report = {'abc_reference_commit': ABC_COMMIT, 'abc_executable_sha256': digest(exe.read_bytes()),
              'abc_recipe': RECIPE, 'abc_timeout_s': a.abc_timeout, 'z3_timeout_ms': a.z3_timeout_ms,
              'mdai_parser_sha256': MDAI_SHA256, 'finalists_sha256': digest(src),
              'split_sha256': finalists['split_sha256'], 'final_test_evaluated': False,
              'trained_again': False, 'results': {}}
    for family in dict.fromkeys(a.family or ('threshold', 'lut')):
        report['results'][family] = run_family(
            family, finalists, mdai, exe, a.output, a.abc_timeout, a.z3_timeout_ms)
    with (a.output/'comparison.json').open('x', encoding='utf-8') as f:
        f.write(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
