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

NEGATED_ONLY = '''
class Indexer:
    def forward(self, latent):
        if self.owns_k:
            if not (latent is not None):
                shared_attn.index_k = self.k_cache
            if latent is None:
                shared_attn.index_k = self.k_cache
            value = shared_attn.index_k
        return value
'''

NEGATED_COMPLETE = '''
class Indexer:
    def forward(self, latent):
        if self.owns_k:
            if not (latent is None):
                shared_attn.index_k = self.k_cache
            if latent is None:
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

UNRELATED = '''
class Indexer:
    def forward(self, latent):
        if self.owns_k:
            if latent is not None:
                previous = latent
            unrelated["index_k"] = previous
            value = shared_attn.index_k
        return value
'''

OWNER_ELSE = '''
class Indexer:
    def forward(self, latent):
        if self.owns_k:
            value = 0
        else:
            shared_attn.index_k = self.k_cache
        value = shared_attn.index_k
        return value
'''

UNREACHABLE = '''
class Indexer:
    def forward(self, latent):
        if self.owns_k:
            if False:
                shared_attn.index_k = self.k_cache
            value = shared_attn.index_k
        return value
'''

LOOP_ONLY = '''
class Indexer:
    def forward(self, latent):
        if self.owns_k:
            for _ in ():
                shared_attn.index_k = self.k_cache
            value = shared_attn.index_k
        return value
'''

NESTED_ONLY = '''
class Indexer:
    def forward(self, latent):
        if self.owns_k:
            def publish():
                shared_attn.index_k = self.k_cache
            value = shared_attn.index_k
        return value
'''


TRYSTAR_ONLY = '''
class Indexer:
    def forward(self, latent):
        if self.owns_k:
            try:
                value = 0
            except* ValueError:
                shared_attn.index_k = self.k_cache
            value = shared_attn.index_k
        return value
'''


@pytest.mark.parametrize('source', [INCOMPLETE_ONLY, COMPLETE_ONLY, LATE, MISSING,
                                    UNRELATED, OWNER_ELSE, UNREACHABLE, LOOP_ONLY,
                                    NESTED_ONLY, TRYSTAR_ONLY])
def test_single_branch_or_missing_publication_fails(source):
    result = gate.check_function(source, 'Indexer', 'forward', 'owns_k', 'shared_attn', 'attribute')
    assert result['ok'] is False, result


@pytest.mark.parametrize('source', [BOTH_BRANCHES, UNCONDITIONAL, NEGATED_COMPLETE])
def test_conditional_or_unconditional_complete_coverage_passes(source):
    result = gate.check_function(source, 'Indexer', 'forward', 'owns_k', 'shared_attn', 'attribute')
    assert result['ok'] is True, result
    assert result['first_read_line'] is not None


SUBSCRIPT_UNRELATED = '''
class Indexer:
    def __call__(self, latent):
        if layer in c.kv_source_layers:
            if latent is not None:
                previous = latent
            unrelated["index_k"] = previous
            key = shared["index_k"]
        return key
'''

SUBSCRIPT_UNCONDITIONAL = '''
class Indexer:
    def __call__(self, latent):
        if layer in c.kv_source_layers:
            if latent is not None:
                previous = latent
            shared["index_k"] = cache[3] = previous
            key = shared["index_k"]
        return key
'''


SUBSCRIPT_NOT_IN = '''
class Indexer:
    def __call__(self, latent):
        if layer not in c.kv_source_layers:
            shared["index_k"] = cache[3] = previous
        key = shared["index_k"]
        return key
'''

SUBSCRIPT_AND_FALSE = '''
class Indexer:
    def __call__(self, latent):
        if layer in c.kv_source_layers and False:
            shared["index_k"] = cache[3] = previous
        key = shared["index_k"]
        return key
'''


def test_subscript_key_must_be_the_shared_key():
    bad = gate.check_function(SUBSCRIPT_UNRELATED, 'Indexer', '__call__',
                              'kv_source_layers', 'shared', 'subscript')
    assert bad['ok'] is False, bad
    good = gate.check_function(SUBSCRIPT_UNCONDITIONAL, 'Indexer', '__call__',
                               'kv_source_layers', 'shared', 'subscript')
    assert good['ok'] is True, good


SUBSCRIPT_OTHER_OWNER = '''
class Indexer:
    def __call__(self, latent):
        if other in other_cfg.kv_source_layers:
            shared["index_k"] = cache[3] = previous
        key = shared["index_k"]
        return key
'''

LATENT_AND_FALSE = '''
class Indexer:
    def forward(self, latent):
        if self.owns_k:
            if latent is not None and False:
                shared_attn.index_k = self.k_cache
            value = shared_attn.index_k
        return value
'''



@pytest.mark.parametrize('source', [SUBSCRIPT_NOT_IN, SUBSCRIPT_AND_FALSE,
                                    SUBSCRIPT_OTHER_OWNER])
def test_owner_condition_must_be_a_proven_positive_guard(source):
    result = gate.check_function(source, 'Indexer', '__call__',
                                 'kv_source_layers', 'shared', 'subscript')
    assert result['ok'] is False, result


def test_unreachable_latent_condition_fails():
    result = gate.check_function(LATENT_AND_FALSE, 'Indexer', 'forward',
                                 'owns_k', 'shared_attn', 'attribute')
    assert result['ok'] is False, result

def test_publication_inside_unproven_control_flow_is_not_evidence():
    result = gate.check_function(LOOP_ONLY, 'Indexer', 'forward', 'owns_k',
                                 'shared_attn', 'attribute')
    assert result['ok'] is False, result
    assert result['reason'] == 'no exact shared index-key publication found'
    assert result['details'] == []


OPAQUE_REFINEMENT_BOTH_BRANCHES = '''
class Indexer:
    def __call__(self, latent):
        if layer in c.kv_source_layers:
            if runtime_guard is not None:
                shared["index_k"] = cache[3] = previous
            else:
                shared["index_k"] = cache[3] = previous
            key = shared["index_k"]
        return key
'''

OPAQUE_REFINEMENT_ONE_BRANCH = '''
class Indexer:
    def __call__(self, latent):
        if layer in c.kv_source_layers:
            if runtime_guard is not None:
                shared["index_k"] = cache[3] = previous
            key = shared["index_k"]
        return key
'''


def test_opaque_refinement_needs_both_arms_to_publish():
    """A refinement condition inside the owner path may be opaque, but only a
    pair whose two arms both publish proves coverage."""
    good = gate.check_function(OPAQUE_REFINEMENT_BOTH_BRANCHES, "Indexer", "__call__",
                               "kv_source_layers", "shared", "subscript")
    assert good["ok"] is True, good
    bad = gate.check_function(OPAQUE_REFINEMENT_ONE_BRANCH, "Indexer", "__call__",
                              "kv_source_layers", "shared", "subscript")
    assert bad["ok"] is False, bad
