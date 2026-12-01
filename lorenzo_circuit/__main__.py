"""Export an AIG bundle or exhaustively check a small exported bundle."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from .compiler import SCHEMA, compile_aag, exhaustive_inputs, predict, read_model


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def export(model_path, directory):
    model = read_model(model_path)
    circuit, metrics = compile_aag(model)
    directory.mkdir(parents=True, exist_ok=True)
    aag = directory/'reference.aag'
    with aag.open('w', encoding='ascii', newline='\n') as f:
        f.write(circuit)
    manifest = {'schema':SCHEMA,'compiler':'lorenzo-circuit/0.1.0',
                'model_sha256':checksum(model_path),'aag_sha256':checksum(aag),
                'input_order':[f'x{i}' for i in range(model.input_count)],
                'output_order':[f'class_bit_{i}' for i in range(model.output_count)],
                'lut_address':'first_listed_input_is_lsb',
                'readout':{'number_of_classes':len(model.biases),
                           'weight_bits':4,'bias_bits':8,'accumulator_bits':model.width,
                           'signed':'twos_complement',
                           'overflow':'reject_model_if_possible',
                           'tie':'lowest_class_index'},
                'metrics':metrics,'lineage':'manual_or_unspecified',
                'proof_status':'not_checked'}
    (directory/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    return manifest


def verify(model_path, circuit, aag_module):
    """Use the independently pinned MathDiscoveryAI evaluator, not the exporter."""
    from importlib.util import spec_from_file_location, module_from_spec
    import sys
    model = read_model(model_path)
    rows = exhaustive_inputs(model.input_count)
    spec = spec_from_file_location('_lorenzo_mdai_aig',aag_module)
    package = module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    graph = package.AIG.from_aag(circuit.read_text(encoding='ascii'))
    if len(graph.input_names) != model.input_count or len(graph.outputs) != model.output_count:
        raise ValueError('circuit IO width does not match model')
    for i,row in enumerate(rows,1):
        out = sum(b << j for j,b in enumerate(graph.evaluate(row)))
        expected = predict(model,row)
        if out != expected:
            return {'status':'sat','checked_rows':i,'counterexample':list(row),
                    'expected_class':expected,'actual_class':out}
    return {'status':'exhaustive_equivalent','checked_rows':1<<model.input_count}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sp=p.add_subparsers(dest='cmd',required=True)
    ex=sp.add_parser('export')
    ex.add_argument('model',type=Path)
    ex.add_argument('--output',type=Path,required=True)
    ve=sp.add_parser('verify-small')
    ve.add_argument('model',type=Path)
    ve.add_argument('aag',type=Path)
    ve.add_argument('--mdai-aig',type=Path,required=True,help='trusted local dev/mdai/aig.py from MathDiscoveryAI')
    args=p.parse_args()
    try:
        result = (export(args.model,args.output) if args.cmd == 'export'
                  else verify(args.model,args.aag,args.mdai_aig))
    except (ValueError,OSError) as e:
        p.error(str(e))
    print(json.dumps(result,indent=2))
    return int(result.get('status')=='sat')


if __name__=='__main__':
    raise SystemExit(main())
