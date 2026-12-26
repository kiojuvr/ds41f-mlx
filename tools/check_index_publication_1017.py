#!/usr/bin/env python3
"""Verify the Flash-1017 index-key publication on both latent branches.

The check accepts one unconditional publication within the layer branch, or one
publication in each latent branch, and requires it before the first shared-key
read.  It matches the exact shared key (not any `index_k` substring), distinguishes
`if` bodies from `else`, rejects unreachable `if False` publications, rejects
publications in the `else` of the owner condition, and only analyzes assignments
directly in the function body or inside `if` branches.  An assignment inside a
loop, `try`/`except*`, `with`, `match` or nested scope is not descended into and
is not publication evidence: those statements may not execute before the read.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from typing import Any

DEFAULT_CHECKPOINT = '/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017'
OFFICIAL_MODEL_SHA = 'e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d'


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _unparse(node: ast.AST) -> str:
    return ast.unparse(node)


def _class_method(tree: ast.AST, class_name: str, method_name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return item
    raise AssertionError(f'{class_name}.{method_name} is missing')


def _constant_bool(node: ast.AST) -> bool | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return node.value
    return None


def _target_matches(target: ast.AST, shared_name: str, kind: str) -> bool:
    if kind == 'attribute':
        return (isinstance(target, ast.Attribute) and target.attr == 'index_k'
                and _unparse(target.value) == shared_name)
    if kind == 'subscript':
        return (isinstance(target, ast.Subscript) and _unparse(target.value) == shared_name
                and _unparse(target.slice) in {"'index_k'", '"index_k"'})
    return False


def _assignments(function: ast.AST, shared_name: str, kind: str
                 ) -> list[tuple[ast.Assign, list[tuple[ast.AST, str]]]]:
    found: list[tuple[ast.Assign, list[tuple[ast.AST, str]]]] = []

    def walk(node: ast.AST, guards: list[tuple[ast.AST, str]]) -> None:
        if isinstance(node, ast.If):
            for child in node.body:
                walk(child, guards + [(node.test, 'body')])
            for child in node.orelse:
                walk(child, guards + [(node.test, 'else')])
            return
        if isinstance(node, ast.Assign):
            if any(_target_matches(target, shared_name, kind) for target in node.targets):
                found.append((node, list(guards)))
        # Only `if` branches are analyzed.  Statements that may not execute
        # (loops, try/except*, with, match, nested scope) are not descended into.

    for child in function.body:
        walk(child, [])
    return found


def _first_shared_read(function: ast.AST, shared_name: str, kind: str) -> int | None:
    lines: list[int] = []
    for node in ast.walk(function):
        if kind == 'attribute':
            if (isinstance(node, ast.Attribute) and node.attr == 'index_k'
                    and isinstance(node.ctx, ast.Load) and _unparse(node.value) == shared_name):
                lines.append(node.lineno)
        else:
            if (isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load)
                    and _unparse(node.value) == shared_name
                    and _unparse(node.slice) in {"'index_k'", '"index_k"'}):
                lines.append(node.lineno)
    return min(lines) if lines else None


def _conjuncts(test: ast.AST) -> list[ast.AST]:
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return list(test.values)
    return [test]


def _owner_term(node: ast.AST, layer_token: str) -> bool:
    if layer_token == 'owns_k':
        return (isinstance(node, ast.Attribute) and node.attr == 'owns_k'
                and isinstance(node.value, ast.Name) and node.value.id == 'self')
    return (isinstance(node, ast.Compare) and len(node.ops) == 1
            and isinstance(node.ops[0], ast.In)
            and isinstance(node.left, ast.Name) and node.left.id == 'layer'
            and isinstance(node.comparators[0], ast.Attribute)
            and node.comparators[0].attr == 'kv_source_layers'
            and isinstance(node.comparators[0].value, ast.Name)
            and node.comparators[0].value.id == 'c')


def _owner_guard(test: ast.AST, layer_token: str) -> ast.AST | None:
    conjuncts = _conjuncts(test)
    owners = [node for node in conjuncts if _owner_term(node, layer_token)]
    if len(owners) != 1:
        return None
    if not all('latent' in _unparse(node) for node in conjuncts if node is not owners[0]):
        return None
    return owners[0]


def _latent_state(test: ast.AST) -> str | None:
    """Classify a positive latent expression; None means unsupported."""
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        inner = _latent_state(test.operand)
        if inner is None:
            return None
        return 'incomplete' if inner == 'complete' else 'complete'
    if (isinstance(test, ast.Compare) and len(test.ops) == 1
            and len(test.comparators) == 1 and isinstance(test.left, ast.Name)
            and test.left.id == 'latent' and isinstance(test.comparators[0], ast.Constant)
            and test.comparators[0].value is None):
        if isinstance(test.ops[0], ast.IsNot):
            return 'complete'
        if isinstance(test.ops[0], ast.Is):
            return 'incomplete'
    return None


def _latent_states(test: ast.AST, branch: str, owner_term: ast.AST | None = None) -> set[str] | None:
    states: set[str] = set()
    for node in _conjuncts(test):
        if node is owner_term:
            continue
        constant = _constant_bool(node)
        if constant is False:
            return None
        if constant is True:
            continue
        state = _latent_state(node)
        if state is None:
            return None
        if branch == 'body':
            states.add(state)
        else:
            states.add('incomplete' if state == 'complete' else 'complete')
    return states


def _classify(guards: list[tuple[ast.AST, str]], layer_token: str) -> set[str] | None:
    """Return the latent states reached by this path, or None if it cannot publish.

    Every enclosing guard must be a proven owner condition, a latent condition or a
    constant true.  Any added condition (``not in``, ``and False``, arbitrary code)
    is refused rather than treated as an owner branch.
    """
    states: set[str] = set()
    owner = False
    for test, branch in guards:
        constant = _constant_bool(test)
        if constant is False:
            return None
        if constant is True:
            if branch == 'else':
                return None
            continue
        owner_term = _owner_guard(test, layer_token)
        if owner_term is not None:
            if branch != 'body':
                return None
            owner = True
            latent = _latent_states(test, branch, owner_term)
            if latent is None:
                return None
            states |= latent
            continue
        if 'latent' in _unparse(test):
            latent = _latent_states(test, branch)
            if latent is None:
                return None
            states |= latent
            continue
        return None
    if not owner:
        return None
    if 'complete' in states and 'incomplete' in states:
        return None
    return states


def check_function(source: str, class_name: str, method_name: str, layer_token: str,
                   shared_name: str, kind: str) -> dict[str, Any]:
    tree = ast.parse(source)
    function = _class_method(tree, class_name, method_name)
    publications = _assignments(function, shared_name, kind)
    read_line = _first_shared_read(function, shared_name, kind)
    if read_line is None:
        return {'ok': False, 'reason': 'no shared index-key read found',
                'publication_lines': [node.lineno for node, _g in publications],
                'first_read_line': None}
    states_list = [_classify(guards, layer_token) for _node, guards in publications]
    original_states = list(states_list)

    # A refinement condition inside the proven owner path (for example the
    # prefix-resume guard) can be opaque to the latent classifier.  When both
    # of its arms publish on the same owner path, every execution of that
    # path reaches a publication; collapse the pair to the classifier of its
    # prefix.  A condition with only one publishing arm is not evidence.
    def _test_key(test: ast.AST) -> str:
        return ast.dump(test, annotate_fields=False, include_attributes=False)

    for index, ((_node, guards), states) in enumerate(zip(publications, states_list)):
        if states is not None or not guards:
            continue
        prefix = guards[:-1]
        prefix_states = _classify(prefix, layer_token)
        if prefix_states is None:
            continue
        prefix_key = tuple((_test_key(test), branch) for test, branch in prefix)
        test, branch = guards[-1]
        for other_index, ((_other_node, other_guards), other_states) in enumerate(
                zip(publications, states_list)):
            if other_index == index or original_states[other_index] is not None:
                continue
            if len(other_guards) != len(guards):
                continue
            if tuple((_test_key(t), b) for t, b in other_guards[:-1]) != prefix_key:
                continue
            other_test, other_branch = other_guards[-1]
            if _test_key(other_test) == _test_key(test) and other_branch != branch:
                states_list[index] = prefix_states
                break

    complete = incomplete = unconditional = False
    lines: list[int] = []
    details: list[dict[str, Any]] = []
    for (node, guards), states in zip(publications, states_list):
        before_read = node.lineno < read_line
        detail = {
            'line': node.lineno,
            'guards': [{'test': _unparse(test), 'branch': branch} for test, branch in guards],
            'latent_states': sorted(states) if states is not None else None,
            'before_read': before_read,
        }
        details.append(detail)
        if states is None:
            continue
        if not states:
            unconditional = True
        elif states == {'complete'}:
            complete = True
        elif states == {'incomplete'}:
            incomplete = True
        lines.append(node.lineno)
    published = unconditional or (complete and incomplete)
    before = bool(lines) and all(detail['before_read'] for detail in details if detail['line'] in lines)
    ok = bool(published and before)
    reason = 'ok'
    if not publications:
        reason = 'no exact shared index-key publication found'
    elif not published:
        reason = 'publication does not cover both latent branches'
    elif not before:
        reason = 'publication is not before the first shared-key read'
    return {
        'ok': ok,
        'reason': reason,
        'unconditional': unconditional,
        'complete_branch': complete,
        'incomplete_branch': incomplete,
        'publication_lines': lines,
        'first_read_line': read_line,
        'details': details,
    }


def check_official(path: Path) -> dict[str, Any]:
    result = {'path': str(path), 'sha256': sha256_file(path) if path.exists() else None,
              'expected_sha256': OFFICIAL_MODEL_SHA, 'exists': path.exists()}
    if not path.exists():
        result.update({'ok': False, 'reason': 'official 1017 model.py is missing'})
        return result
    if result['sha256'] != OFFICIAL_MODEL_SHA:
        result.update({'ok': False, 'reason': 'official 1017 model.py sha256 differs'})
        return result
    result.update(check_function(path.read_text(), 'Indexer', 'forward', 'owns_k',
                                'shared_attn', 'attribute'))
    result.update({'class': 'Indexer', 'function': 'forward'})
    return result


def installed_language() -> Path | None:
    spec = importlib.util.find_spec('omlx')
    if spec is None or spec.origin is None:
        return None
    return Path(spec.origin).parent / 'patches' / 'deepseek_v41' / 'language.py'


def check_production(path: Path | None) -> dict[str, Any]:
    result = {'path': str(path) if path else None,
              'sha256': sha256_file(path) if path and path.exists() else None,
              'exists': bool(path and path.exists())}
    if path is None or not path.exists():
        result.update({'ok': False, 'reason': 'installed oMLX language overlay is missing'})
        return result
    result.update(check_function(path.read_text(), 'Indexer', '__call__', 'kv_source_layers',
                                'shared', 'subscript'))
    result.update({'class': 'Indexer', 'function': '__call__'})
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default=os.environ.get('DS41F_CHECKPOINT', DEFAULT_CHECKPOINT))
    parser.add_argument('--production', help='installed oMLX language.py (default: resolve via importlib)')
    parser.add_argument('--out', default='artifacts/index-publication-1017-validation.json')
    args = parser.parse_args()
    official = check_official(Path(args.checkpoint) / 'inference' / 'model.py')
    production = check_production(Path(args.production) if args.production else installed_language())
    record = {
        'schema': 'ds41f.index-publication-1017.v1',
        'ok': bool(official.get('ok') and production.get('ok')),
        'official': official,
        'production': production,
        'non_claims': [
            'source conformance only; does not execute the Indexer or the model',
            'does not validate index scores or top-k correctness',
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')
    print(out)
    return 0 if record['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
