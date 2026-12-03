#!/usr/bin/env python3
"""Verify the Flash-1017 index-key publication on both latent branches.

The 1017 reference publishes `shared_attn.index_k` for every owns_k layer, even
when the compression group has no completed latent.  A candidate may implement
that as one unconditional publication, or as one publication in each latent
branch.  This gate requires one of those shapes and requires the publication to
precede the first shared-key read; it rejects publications that only run in the
complete or only in the incomplete branch.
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


def _assignments(function: ast.AST) -> list[tuple[ast.Assign, list[ast.If]]]:
    found: list[tuple[ast.Assign, list[ast.If]]] = []

    def walk(node: ast.AST, guards: list[ast.If]) -> None:
        if isinstance(node, ast.If):
            guards = guards + [node]
        if isinstance(node, ast.Assign):
            if any(isinstance(target, (ast.Attribute, ast.Subscript)) and 'index_k' in _unparse(target)
                   for target in node.targets):
                found.append((node, list(guards)))
        for child in ast.iter_child_nodes(node):
            walk(child, guards)

    walk(function, [])
    return found


def _first_shared_read(function: ast.AST) -> int | None:
    lines: list[int] = []
    for node in ast.walk(function):
        if isinstance(node, ast.Attribute) and node.attr == 'index_k' and isinstance(node.ctx, ast.Load):
            if 'shared' in _unparse(node.value):
                lines.append(node.lineno)
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
            if 'index_k' in _unparse(node) and 'shared' in _unparse(node.value):
                lines.append(node.lineno)
    return min(lines) if lines else None


def check_function(source: str, class_name: str, method_name: str, layer_token: str) -> dict[str, Any]:
    tree = ast.parse(source)
    function = _class_method(tree, class_name, method_name)
    publications = _assignments(function)
    read_line = _first_shared_read(function)
    if read_line is None:
        return {
            'ok': False,
            'reason': 'no shared index-key read found',
            'publication_lines': [node.lineno for node, _guards in publications],
            'first_read_line': None,
        }
    complete = incomplete = unconditional = False
    lines: list[int] = []
    details: list[dict[str, Any]] = []
    for node, guards in publications:
        tests = [_unparse(guard.test) for guard in guards]
        latent = [test for test in tests if 'latent' in test]
        layer = [test for test in tests if layer_token in test]
        if not layer:
            continue
        before_read = node.lineno < read_line
        if not latent:
            unconditional = True
        elif all('is not None' in test for test in latent):
            complete = True
        elif all('is None' in test for test in latent):
            incomplete = True
        lines.append(node.lineno)
        details.append({'line': node.lineno, 'guards': tests, 'before_read': before_read})
    published = unconditional or (complete and incomplete)
    before = bool(lines) and all(item['before_read'] for item in details)
    ok = bool(published and before)
    reason = 'ok'
    if not publications:
        reason = 'no index-key publication found'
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
    result = {
        'path': str(path),
        'sha256': sha256_file(path) if path.exists() else None,
        'expected_sha256': OFFICIAL_MODEL_SHA,
        'exists': path.exists(),
    }
    if not path.exists():
        result.update({'ok': False, 'reason': 'official 1017 model.py is missing'})
        return result
    if result['sha256'] != OFFICIAL_MODEL_SHA:
        result.update({'ok': False, 'reason': 'official 1017 model.py sha256 differs'})
        return result
    checked = check_function(path.read_text(), 'Indexer', 'forward', 'owns_k')
    result.update(checked)
    result['class'] = 'Indexer'
    result['function'] = 'forward'
    return result


def installed_language() -> Path | None:
    spec = importlib.util.find_spec('omlx')
    if spec is None or spec.origin is None:
        return None
    return Path(spec.origin).parent / 'patches' / 'deepseek_v41' / 'language.py'


def check_production(path: Path | None) -> dict[str, Any]:
    result = {'path': str(path) if path else None, 'sha256': sha256_file(path) if path and path.exists() else None,
              'exists': bool(path and path.exists())}
    if path is None or not path.exists():
        result.update({'ok': False, 'reason': 'installed oMLX language overlay is missing'})
        return result
    checked = check_function(path.read_text(), 'Indexer', '__call__', 'kv_source_layers')
    result.update(checked)
    result['class'] = 'Indexer'
    result['function'] = '__call__'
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
