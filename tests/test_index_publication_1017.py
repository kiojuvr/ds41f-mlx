"""Source-conformance regressions for the Flash-1017 index-key publication.

The check accepts one unconditional publication within the layer branch, or one
publication in each latent branch, and requires it before the first shared-key
read.  A publication that only runs in the complete or only in the incomplete
branch is a failure, not a skip.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from tools import check_index_publication_1017 as gate

DEFAULT_CHECKPOINT = '/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1017'


def test_official_1017_indexer_publishes_on_both_branches():
    checkpoint = Path(os.environ.get('DS41F_CHECKPOINT', DEFAULT_CHECKPOINT))
    result = gate.check_official(checkpoint / 'inference' / 'model.py')
    if not result['exists']:
        pytest.skip('Flash-1017 reference source is not mounted')
    assert result['sha256'] == gate.OFFICIAL_MODEL_SHA
    assert result['ok'], result
    assert result['publication_lines'] == [549]
    assert result['first_read_line'] == 555


def test_installed_omlx_indexer_publishes_on_both_branches():
    path = gate.installed_language()
    if path is None:
        pytest.skip('installed oMLX is not available')
    result = gate.check_production(path)
    assert result['exists'], result
    assert result['ok'], result
    assert result['unconditional'] is True
    assert result['publication_lines']
    assert result['first_read_line'] is not None


INCOMPLETE_ONLY = '''
class Indexer:
    def forward(self, latent):
        if self.owns_k:
            if latent is None:
                shared_attn.index_k = self.k_cache
            value = shared_attn.index_k
        return value
'''

COMPLETE_ONLY = '''
class Indexer:
    def forward(self, latent):
        if self.owns_k:
            if latent is not None:
                shared_attn.index_k = self.k_cache
            value = shared_attn.index_k
        return value
'''

BOTH_BRANCHES = '''
class Indexer:
    def forward(self, latent):
        if self.owns_k:
            if latent is not None:
                shared_attn.index_k = self.k_cache
            if latent is None:
                shared_attn.index_k = self.k_cache
            value = shared_attn.index_k
        return value
'''

UNCONDITIONAL = '''
class Indexer:
    def forward(self, latent):
        if self.owns_k:
            if latent is not None:
                previous = latent
            shared_attn.index_k = self.k_cache
            value = shared_attn.index_k
        return value
'''

LATE = '''
class Indexer:
    def forward(self, latent):
        if self.owns_k:
            value = shared_attn.index_k
            shared_attn.index_k = self.k_cache
        return value
'''

MISSING = '''
class Indexer:
    def forward(self, latent):
        return shared_attn.index_k
'''


@pytest.mark.parametrize('source', [INCOMPLETE_ONLY, COMPLETE_ONLY, LATE, MISSING])
def test_single_branch_or_missing_publication_fails(source):
    result = gate.check_function(source, 'Indexer', 'forward', 'owns_k')
    assert result['ok'] is False, result


@pytest.mark.parametrize('source', [BOTH_BRANCHES, UNCONDITIONAL])
def test_conditional_or_unconditional_complete_coverage_passes(source):
    result = gate.check_function(source, 'Indexer', 'forward', 'owns_k')
    assert result['ok'] is True, result
    assert result['first_read_line'] is not None
