#!/usr/bin/env python3
"""Summarise WP-V1 built-overlay receipts with fail-closed evidence checks.

Reads only recorded integers/strings; never re-runs the model. Each input ties a
run name to its driver receipt and its per-arm checkpoint dump directory:

    python3 summarise.py \
      --run 2k=/artifacts/full-2k.json=/artifacts/slots-2k \
      --run 8k=/artifacts/full-8k.json=/artifacts/slots-8k \
      --run 32k=/artifacts/full-32k.json=/artifacts/slots-32k \
      --run 128k=/artifacts/full-128k.json=/artifacts/slots-128k \
      --other nongreedy8k=/artifacts/full-8k-ng.json=/artifacts/slots-8k-ng \
      --output head-experiment.json

Evidence is required, not inferred: every input needs a checkpoint directory;
every expected arm must have a dump with exactly 283 slots and the same frontier;
every pair must be valid and canonical/cycle/row/settled identical; the
non-greedy run must show rejections on both arms and an identical sampled
sequence. Empty, missing, truncated or identity-mixed inputs are errors
(exit 2), never an empty or partial success summary.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

EXPECTED_SLOTS = 283
CONTEXTS = ('2k', '8k', '32k', '128k')
CONTEXT_RANGES = {'2k': (1800, 2400), '8k': (7000, 9000),
                  '32k': (28000, 38000), '128k': (120000, 150000)}
EXPECTED_GENERATION = 64
EXPECTED_PIPELINE_INTERVAL = 8
REPO = Path(__file__).resolve().parents[2]
OVERLAY = REPO / 'third_party/mtp/head-weight-once.json'
HEX = set('0123456789abcdef')


def expected_heads():
    if not OVERLAY.is_file():
        raise ValueError(f'missing overlay provenance: {OVERLAY}')
    authority = json.loads(OVERLAY.read_text())
    files = authority['files']['omlx/patches/deepseek_v41/head.py']
    return dict(before=files['before'], after=files['after'])


def check_context(label, receipt, context):
    """Reject a mislabeled run: prompt length must fit the context's range."""
    low, high = CONTEXT_RANGES[context]
    target = receipt.get('target_prompt_tokens')
    prompt = receipt.get('prompt_tokens')
    if type(target) is not int or not low <= target <= high:
        raise ValueError(f'{label}: target_prompt_tokens {target} outside {context} range '
                         f'[{low}, {high}]')
    if type(prompt) is not int or not low <= prompt <= high:
        raise ValueError(f'{label}: prompt_tokens {prompt} outside {context} range '
                         f'[{low}, {high}]')
    if abs(prompt - target) > target // 50:
        raise ValueError(f'{label}: prompt_tokens {prompt} differs from target {target} '
                         f'by more than 2%')


def check_top_level(name, receipt):
    if receipt.get('generation') != EXPECTED_GENERATION:
        raise ValueError(f"{name}: generation {receipt.get('generation')} != "
                         f'{EXPECTED_GENERATION}')
    pipeline = receipt.get('decode_pipeline') or {}
    if pipeline.get('installed') is not True:
        raise ValueError(f'{name}: E11 decode pipeline is not installed')
    if pipeline.get('interval') != EXPECTED_PIPELINE_INTERVAL:
        raise ValueError(f"{name}: E11 interval {pipeline.get('interval')} != "
                         f'{EXPECTED_PIPELINE_INTERVAL}')
    if pipeline.get('failures') != 0 or (pipeline.get('attempts') or 0) < 1:
        raise ValueError(f'{name}: E11 pipeline attempts/failures invalid: {pipeline}')
    heads = receipt.get('built_head') or {}
    expected = expected_heads()
    control = (heads.get('control') or {}).get('sha256')
    candidate = (heads.get('candidate') or {}).get('sha256')
    if not isinstance(control, str) or len(control) != 64 or not set(control) <= HEX:
        raise ValueError(f'{name}: control head sha256 missing/invalid')
    if not isinstance(candidate, str) or len(candidate) != 64 or not set(candidate) <= HEX:
        raise ValueError(f'{name}: candidate head sha256 missing/invalid')
    if control != expected['before']:
        raise ValueError(f'{name}: control head {control} != overlay before {expected["before"]}')
    if candidate != expected['after']:
        raise ValueError(f'{name}: candidate head {candidate} != overlay after {expected["after"]}')


def load(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f'missing receipt: {path}')
    return json.loads(path.read_text())


def slots_of(directory):
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f'missing checkpoint directory: {directory}')
    dumps = {}
    for path in sorted(directory.glob('*.json')):
        dumps[path.stem] = json.loads(path.read_text())
    if not dumps:
        raise ValueError(f'no checkpoint dumps under {directory}')
    return dumps


def slot_signature(dump):
    slots = dump.get('slots') or []
    return [(s.get('kind'), s.get('layer'), s.get('slot'), s.get('ring'), s.get('none'),
             s.get('shape'), s.get('dtype'), s.get('sha256')) for s in slots]


def expected_arms(pairs):
    labels = []
    for index in range(len(pairs)):
        labels.extend((f'built{index}-off', f'built{index}-on'))
    return sorted(labels)


def check_checkpoints(name, receipt, pairs, directory):
    dumps = slots_of(directory)
    expected = expected_arms(pairs)
    if sorted(dumps) != expected:
        raise ValueError(f'{name}: checkpoint arms {sorted(dumps)} != expected {expected}')
    run_id = receipt.get('run_id')
    if not isinstance(run_id, str) or len(run_id) != 32 or not set(run_id) <= HEX:
        raise ValueError(f'{name}: receipt run_id missing/invalid')
    prompt = receipt.get('prompt_tokens')
    if type(prompt) is not int:
        raise ValueError(f'{name}: receipt prompt_tokens missing')
    expected_frontier = prompt + EXPECTED_GENERATION
    signatures, tokens = {}, {}
    for label, dump in dumps.items():
        if dump.get('run_id') != run_id:
            raise ValueError(f'{name}/{label}: dump run_id {dump.get("run_id")!r} != '
                             f'receipt {run_id!r}')
        if dump.get('prompt_tokens') != prompt:
            raise ValueError(f'{name}/{label}: dump prompt_tokens {dump.get("prompt_tokens")} '
                             f'!= receipt {prompt}')
        if dump.get('tokens') != expected_frontier:
            raise ValueError(f'{name}/{label}: dump frontier {dump.get("tokens")} != '
                             f'prompt {prompt} + {EXPECTED_GENERATION}')
        signature = slot_signature(dump)
        if len(signature) != EXPECTED_SLOTS:
            raise ValueError(f'{name}/{label}: {len(signature)} slots != {EXPECTED_SLOTS}')
        signatures[label] = signature
        tokens[label] = dump.get('tokens')
    if len(set(tokens.values())) != 1 or None in tokens.values():
        raise ValueError(f'{name}: frontier differs across arms: {tokens}')
    first = signatures[expected[0]]
    differing = [label for label in expected if signatures[label] != first]
    if differing:
        raise ValueError(f'{name}: checkpoint slots differ in {differing}')
    return dict(directory=str(directory), run_id=run_id, prompt_tokens=prompt,
                frontier=expected_frontier, arms=expected, tokens=tokens,
                slot_count=EXPECTED_SLOTS, all_arms_identical=True)


def summarise_greedy(name, receipt_path, slot_dir):
    receipt = load(receipt_path)
    check_context(name, receipt, name)
    check_top_level(name, receipt)
    if receipt.get('temperature') not in (0, 0.0):
        raise ValueError(f'{name}: greedy context has temperature {receipt.get("temperature")}')
    built = receipt.get('paired_head_built')
    if not built:
        raise ValueError(f'{name}: no paired_head_built section')
    pairs = built['pairs']
    if not pairs:
        raise ValueError(f'{name}: empty pair list')
    deltas = [p['delta_pct'] for p in pairs]
    required = ('canonical_identical', 'cycles_match', 'rows_match', 'settled_match', 'valid')
    for index, pair in enumerate(pairs):
        missing = [key for key in required if pair.get(key) is not True]
        if missing:
            raise ValueError(f'{name}: pair {index} not valid: {missing}')
        if not (pair['off_generated'] == pair['on_generated'] == EXPECTED_GENERATION):
            raise ValueError(f'{name}: pair {index} generated '
                             f'{pair["off_generated"]}/{pair["on_generated"]}, expected '
                             f'{EXPECTED_GENERATION} on both arms')
    if len(deltas) != 3:
        raise ValueError(f'{name}: expected 3 pairs, got {len(deltas)}')
    checkpoints = check_checkpoints(name, receipt, pairs, slot_dir)
    rows = [r for r in receipt.get('rows') or [] if r['label'] != 'warmup']
    by_label = {r['label']: r for r in rows}
    if sorted(by_label) != expected_arms(pairs):
        raise ValueError(f'{name}: measured rows {sorted(by_label)} != arms')
    off_wall = [by_label[label]['wall_s'] for label in by_label if label.endswith('-off')]
    on_wall = [by_label[label]['wall_s'] for label in by_label if label.endswith('-on')]
    result = dict(
        name=name, receipt=str(receipt_path), identity=receipt.get('identity'),
        prompt_tokens=receipt.get('prompt_tokens'),
        target_prompt_tokens=receipt.get('target_prompt_tokens'),
        generation=receipt.get('generation'), temperature=receipt.get('temperature'),
        seed=receipt.get('seed'), decode_pipeline=receipt.get('decode_pipeline'),
        built_head=receipt.get('built_head'), pairs=pairs,
        pairs_total=len(pairs), pairs_valid=len(pairs),
        canonical_identical=True, cycles_match=True, rows_match=True,
        settled_match=True, generated_equal=True,
        off_ms_per_token_median=round(statistics.median(p['off_ms_per_token'] for p in pairs), 3),
        on_ms_per_token_median=round(statistics.median(p['on_ms_per_token'] for p in pairs), 3),
        off_pass_ms_median=round(statistics.median(p['off_pass_ms'] for p in pairs), 3),
        on_pass_ms_median=round(statistics.median(p['on_pass_ms'] for p in pairs), 3),
        off_wall_s_median=round(statistics.median(off_wall), 3),
        on_wall_s_median=round(statistics.median(on_wall), 3),
        mean_delta_pct=round(statistics.fmean(deltas), 3),
        median_delta_pct=round(statistics.median(deltas), 3),
        min_delta_pct=min(deltas), max_delta_pct=max(deltas),
        rejections=dict(off=[p.get('off_rejects') for p in pairs],
                        on=[p.get('on_rejects') for p in pairs]),
        off_cycles=[p.get('off_cycles') for p in pairs],
        on_cycles=[p.get('on_cycles') for p in pairs],
        off_settled=[p.get('off_settled') for p in pairs],
        on_settled=[p.get('on_settled') for p in pairs],
        checkpoint=checkpoints,
    )
    result['ok'] = bool(result['mean_delta_pct'] < 0)
    if not result['ok']:
        raise ValueError(f'{name}: mean delta is not an improvement')
    return result


def summarise_nongreedy(name, receipt_path, slot_dir):
    receipt = load(receipt_path)
    check_context(name, receipt, '8k')
    check_top_level(name, receipt)
    built = receipt.get('paired_head_built')
    if not built:
        raise ValueError(f'{name}: no paired_head_built section')
    if receipt.get('temperature') in (0, 0.0, None):
        raise ValueError(f'{name}: not a non-greedy run')
    if not isinstance(receipt.get('seed'), int):
        raise ValueError(f'{name}: non-greedy run must record a fixed integer seed')
    pairs = built['pairs']
    if len(pairs) != 3:
        raise ValueError(f'{name}: expected 3 pairs, got {len(pairs)}')
    for index, pair in enumerate(pairs):
        if pair.get('valid') is not True or pair.get('canonical_identical') is not True:
            raise ValueError(f'{name}: pair {index} is not a valid identical pair')
        if pair.get('cycles_match') is not True or pair.get('settled_match') is not True:
            raise ValueError(f'{name}: pair {index} cycle/settled mismatch')
        if (pair.get('off_rejects') or 0) < 1 or (pair.get('on_rejects') or 0) < 1:
            raise ValueError(f'{name}: pair {index} has no rejection on both arms')
        if not (pair['off_generated'] == pair['on_generated'] == EXPECTED_GENERATION):
            raise ValueError(f'{name}: pair {index} generated '
                             f'{pair["off_generated"]}/{pair["on_generated"]}, expected '
                             f'{EXPECTED_GENERATION} on both arms')
    if receipt.get('canonical_tokens_identical_across_arms') is not True:
        raise ValueError(f'{name}: sampled sequences differ across arms')
    checkpoints = check_checkpoints(name, receipt, pairs, slot_dir)
    rejections = dict(off=[p.get('off_rejects') for p in pairs],
                      on=[p.get('on_rejects') for p in pairs])
    result = dict(
        name=name, receipt=str(receipt_path), identity=receipt.get('identity'),
        prompt_tokens=receipt.get('prompt_tokens'), generation=receipt.get('generation'),
        temperature=receipt.get('temperature'), seed=receipt.get('seed'),
        decode_pipeline=receipt.get('decode_pipeline'), built_head=receipt.get('built_head'),
        pairs=pairs, pairs_total=len(pairs), pairs_valid=len(pairs),
        canonical_identical=True, rejections=rejections,
        mean_delta_pct=round(statistics.fmean(p['delta_pct'] for p in pairs), 3),
        checkpoint=checkpoints,
    )
    result['checks'] = dict(canonical_identical=True, rejections_observed=True,
                            generated_complete=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', action='append', default=[],
                        metavar='NAME=RECEIPT=SLOTDIR', help='greedy context run; repeat per context')
    parser.add_argument('--other', action='append', default=[],
                        metavar='NAME=RECEIPT=SLOTDIR',
                        help='non-greedy run; at least one is required')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        runs = []
        for spec in args.run:
            parts = spec.split('=')
            if len(parts) != 3:
                raise ValueError(f'bad --run {spec!r}; want NAME=RECEIPT=SLOTDIR')
            runs.append(summarise_greedy(*parts))
        others = []
        for spec in args.other:
            parts = spec.split('=')
            if len(parts) != 3:
                raise ValueError(f'bad --other {spec!r}; want NAME=RECEIPT=SLOTDIR')
            others.append(summarise_nongreedy(*parts))
        if [r['name'] for r in runs] != list(CONTEXTS):
            raise ValueError(f'greedy contexts must be exactly {list(CONTEXTS)} in order, '
                             f'got {[r["name"] for r in runs]}')
        if not others:
            raise ValueError('no --other non-greedy input; the acceptance summary requires one')
        identities = {r['identity'] for r in runs + others}
        if len(identities) != 1 or None in identities:
            raise ValueError(f'mixed execution identities: {sorted(map(str, identities))}')
        summary = dict(
            schema='ds41f.wpv1.head-experiment.v1',
            identity=identities.pop(),
            expected_slots=EXPECTED_SLOTS,
            contexts=runs,
            other=others,
            ok=True,
            aggregate=dict(
                mean_delta_pct=round(statistics.fmean(r['mean_delta_pct'] for r in runs), 3),
                median_delta_pct=round(statistics.median(r['mean_delta_pct'] for r in runs), 3),
                min_context_delta_pct=min(r['mean_delta_pct'] for r in runs),
                max_context_delta_pct=max(r['mean_delta_pct'] for r in runs),
                all_contexts_improved=all(r['mean_delta_pct'] < 0 for r in runs)))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + '\n')
        print(json.dumps(dict(ok=summary['ok'], aggregate=summary['aggregate'],
                              contexts=[{k: r[k] for k in
                                         ('name', 'prompt_tokens', 'off_ms_per_token_median',
                                          'on_ms_per_token_median', 'mean_delta_pct',
                                          'pairs_valid', 'pairs_total')} for r in runs],
                              other=[{k: o[k] for k in
                                      ('name', 'temperature', 'seed', 'mean_delta_pct',
                                       'pairs_valid', 'pairs_total')} for o in others]),
                         indent=1))
        return 0
    except ValueError as error:
        print(f'error: {error}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
