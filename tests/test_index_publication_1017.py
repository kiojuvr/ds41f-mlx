"""Source-conformance gate for the Flash-1017 index-key publication.

The 1017 reference publishes `shared_attn.index_k` for every `owns_k` layer, even
when the compression group has no completed latent.  The original Flash assigned it
only inside the `owns_k and latent is not None` branch.  This gate parses the
official 1017 source and the installed oMLX overlay and requires the assignment to
sit outside every `latent is not None` guard and before the shared key is read.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import os
from pathlib import Path

import pytest

DEFAULT_CHECKPOINT = '/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017'
OFFICIAL_MODEL_SHA = 'e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d'


def _load_ast(path: Path) -> tuple[ast.AST, str]:
    text = path.read_text()
    return ast.parse(text), text


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _class_method(tree: ast.AST, class_name: str, method_name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return item
    raise AssertionError(f'{class_name}.{method_name} is missing')


def _name(node: ast.AST) -> str:
    if isinstance(node, ast.Attribute):
        return f'{_name(node.value)}.{node.attr}'
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Subscript):
        return f'{_name(node.value)}[{_name(node.slice)}]'
    if isinstance(node, ast.Constant):
        return repr(node.value)
    return ''


def _assignments(function: ast.AST, needle: str) -> list[tuple[ast.Assign, list[ast.If]]]:
    """Assignments whose target text contains the needle, with enclosing If nodes."""
    found: list[tuple[ast.Assign, list[ast.If]]] = []

    def walk(node: ast.AST, guards: list[ast.If]) -> None:
        if isinstance(node, ast.If):
            guards = guards + [node]
        if isinstance(node, ast.Assign):
            targets = [_name(target) for target in node.targets]
            value = _name(node.value)
            if any(needle in target for target in targets) or needle in value:
                found.append((node, list(guards)))
        for child in ast.iter_child_nodes(node):
            walk(child, guards)

    walk(function, [])
    return found


def _unparse(node: ast.AST) -> str:
    return ast.unparse(node)


def _latent_guard(guard: ast.If) -> bool:
    text = _unparse(guard.test)
    return 'latent' in text and ('is not None' in text)


def test_official_1017_indexer_publishes_outside_the_latent_guard():
    checkpoint = Path(os.environ.get('DS41F_CHECKPOINT', DEFAULT_CHECKPOINT))
    model = checkpoint / 'inference' / 'model.py'
    if not model.exists():
        pytest.skip('Flash-1017 reference source is not mounted')
    assert _sha256(model) == OFFICIAL_MODEL_SHA
    tree, _source = _load_ast(model)
    forward = _class_method(tree, 'Indexer', 'forward')
    hits = _assignments(forward, 'shared_attn.index_k')
    assert hits, 'Indexer.forward no longer assigns shared_attn.index_k'
    publishes = [(node, guards) for node, guards in hits if any(
        'shared_attn.index_k' in _name(target) for target in node.targets)]
    assert publishes, 'Indexer.forward has no shared_attn.index_k assignment'
    node, guards = publishes[0]
    assert not any(_latent_guard(guard) for guard in guards), (
        '1017 Indexer.forward nests the index_k publication inside a latent guard'
    )
    assert any('owns_k' in _unparse(guard.test) for guard in guards), (
        'Indexer.forward publication is not guarded by owns_k'
    )
    reads = [line.lineno for line in ast.walk(forward)
             if isinstance(line, ast.Name) and line.id == 'shared_attn']
    assert node.lineno < max(reads), 'publication must precede the shared attention read'


def test_installed_omlx_indexer_publishes_outside_the_latent_guard():
    spec = importlib.util.find_spec('omlx')
    if spec is None or spec.origin is None:
        pytest.skip('installed oMLX is not available')
    language = Path(spec.origin).parent / 'patches' / 'deepseek_v41' / 'language.py'
    if not language.exists():
        pytest.skip('installed oMLX language overlay is not available')
    tree, _source = _load_ast(language)
    for class_node in ast.walk(tree):
        if not isinstance(class_node, ast.ClassDef) or class_node.name != 'Indexer':
            continue
        for item in class_node.body:
            if not isinstance(item, ast.FunctionDef):
                continue
            hits = _assignments(item, 'index_k')
            if not hits:
                continue
            node, guards = hits[0]
            assert not any(_latent_guard(guard) for guard in guards), (
                f'{language}: Indexer publication is inside a latent guard'
            )
            assert any('kv_source_layers' in _unparse(guard.test) for guard in guards), (
                f'{language}: index publication is not guarded by kv_source_layers'
            )
            reads = [line.lineno for line in ast.walk(item)
                     if isinstance(line, ast.Name) and line.id == 'shared']
            assert node.lineno < max(reads), 'publication must precede the shared index read'
            print(f'installed overlay sha256: {_sha256(language)}')
            return
    pytest.skip('installed oMLX Indexer does not expose an index_k publication')
