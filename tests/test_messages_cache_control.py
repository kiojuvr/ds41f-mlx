"""Admit the shipped pi-ai stream's prompt-cache breakpoints as bounded no-ops.

pi-ai's Anthropic Messages transport always streams through the beta namespace and
marks the system prompt, its last tool and the last message block with
`cache_control`. Runtime owns paired prefix reuse, so the breakpoint is validated
and ignored: it must not select, reserve or promise a cache hit, and it must not
change the converted prompt.
"""
import base64
import json
from pathlib import Path
import sys

import deepseek_recipe as d
import pytest

from ds41f_mlx.serving.messages_admission import convert_messages

TOKENIZER = Path(sys.prefix) / 'share/ds41f-mtp/recipe/static/tokenizers/v41/tokenizer.json'
PNG = ('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAE'
       'hQGAhKmMIQAAAABJRU5ErkJggg==')
BREAKPOINT = {'type': 'ephemeral'}
TOOLS = [{'name': 'f', 'description': 'probe', 'input_schema': {'type': 'object'}}]


def convert(body):
    return convert_messages(json.dumps(body).encode())[0]


def text(value, cache_control=None):
    block = {'type': 'text', 'text': value}
    if cache_control is not None:
        block['cache_control'] = cache_control
    return block


def user_image(cache_control=None):
    image = {'type': 'image',
             'source': {'type': 'base64', 'media_type': 'image/png', 'data': PNG}}
    if cache_control is not None:
        image['cache_control'] = cache_control
    return image


def message_body(content, **extra):
    return dict(model='deepseek-flash', max_tokens=32,
                messages=[{'role': 'user', 'content': content}], **extra)


def tool_pair(result_control=None):
    return [
        {'role': 'user', 'content': 'hi'},
        {'role': 'assistant', 'content': [
            {'type': 'tool_use', 'id': 't1', 'name': 'f', 'input': {}}]},
        {'role': 'user', 'content': [
            {'type': 'tool_result', 'tool_use_id': 't1', 'content': [
                {'type': 'text', 'text': 'result'}]}]},
    ]


def cases():
    """Bodies carrying a breakpoint at every location the shipped client marks."""
    system = dict(model='deepseek-flash', max_tokens=32,
                  system=[text('system')],
                  messages=[{'role': 'user', 'content': 'hi'}])
    system['system'][0]['cache_control'] = BREAKPOINT

    user = message_body([text('hi', BREAKPOINT)])

    image = message_body([text('describe'), user_image(BREAKPOINT)])

    tools = message_body([text('hi')], tools=[dict(tool) for tool in TOOLS])
    tools['tools'][-1]['cache_control'] = BREAKPOINT

    tool_use = message_body('hi', tools=[dict(tool) for tool in TOOLS])
    tool_use['messages'] = tool_pair()
    tool_use['messages'][1]['content'][0]['cache_control'] = BREAKPOINT

    tool_result = message_body('hi', tools=[dict(tool) for tool in TOOLS])
    tool_result['messages'] = tool_pair()
    tool_result['messages'][2]['content'][0]['cache_control'] = BREAKPOINT
    tool_result['messages'][2]['content'][0]['content'][0]['cache_control'] = BREAKPOINT

    tool_addition = message_body('hi', tools=[dict(tool) for tool in TOOLS])
    tool_addition['messages'].append({'role': 'system', 'content': [
        {'type': 'tool_addition', 'tool': {'type': 'tool_reference', 'name': 'f'}}]})
    tool_addition['messages'][1]['content'][0]['cache_control'] = BREAKPOINT

    return {'system': system, 'user_text': user, 'image': image, 'tools': tools,
            'tool_use': tool_use, 'tool_result': tool_result,
            'tool_addition': tool_addition}


def plain(case):
    """The same case without cache_control, for semantic equality."""
    if case == 'system':
        body = dict(model='deepseek-flash', max_tokens=32,
                    system=[text('system')], messages=[{'role': 'user', 'content': 'hi'}])
    elif case == 'user_text':
        body = message_body([text('hi')])
    elif case == 'image':
        body = message_body([text('describe'), user_image()])
    elif case == 'tools':
        body = message_body([text('hi')], tools=[dict(tool) for tool in TOOLS])
    elif case == 'tool_use':
        body = message_body('hi', tools=[dict(tool) for tool in TOOLS])
        body['messages'] = tool_pair()
    elif case == 'tool_result':
        body = message_body('hi', tools=[dict(tool) for tool in TOOLS])
        body['messages'] = tool_pair()
    elif case == 'tool_addition':
        body = message_body('hi', tools=[dict(tool) for tool in TOOLS])
        body['messages'].append({'role': 'system', 'content': [
            {'type': 'tool_addition', 'tool': {'type': 'tool_reference', 'name': 'f'}}]})
    else:
        raise AssertionError(case)
    return body


@pytest.fixture(scope='module')
def tokenizer():
    return d.Tokenizer.from_file(str(TOKENIZER))


@pytest.mark.parametrize('case', sorted(cases()))
def test_breakpoints_do_not_change_the_native_conversation(case, tokenizer):
    encoding = d.DeepseekV41Encoding().with_tokenizer(tokenizer)
    decorated = convert(cases()[case])
    baseline = convert(plain(case))
    assert encoding.encode(decorated.conversation) == encoding.encode(baseline.conversation)
    assert (encoding.render_conversation(decorated.conversation).prompt
            == encoding.render_conversation(baseline.conversation).prompt)


@pytest.mark.parametrize('ttl', [None, '5m', '1h'])
def test_standard_ephemeral_shapes_and_ttls_are_admitted(ttl):
    control = {'type': 'ephemeral'}
    if ttl is not None:
        control['ttl'] = ttl
    assert convert(message_body([text('hi', control)])) is not None


@pytest.mark.parametrize('control', [
    {}, None, {'type': 'persistent'}, {'type': None},
    {'type': 'ephemeral', 'ttl': '2h'}, {'type': 'ephemeral', 'ttl': None},
    {'type': 'ephemeral', 'ttl': '5m', 'extra': True}, {'type': 'ephemeral', 'scope': 'request'},
    'ephemeral', [],
])
def test_unsupported_breakpoint_shapes_are_rejected(control):
    body = message_body([text('hi')])
    body['messages'][0]['content'][0]['cache_control'] = control
    with pytest.raises(ValueError, match='cache_control'):
        convert(body)


def test_tool_breakpoint_shape_is_validated():
    body = message_body([text('hi')], tools=[dict(tool) for tool in TOOLS])
    body['tools'][-1]['cache_control'] = {'type': 'persistent'}
    with pytest.raises(ValueError, match='cache_control'):
        convert(body)


def test_thinking_blocks_do_not_accept_a_breakpoint():
    body = dict(model='deepseek-flash', max_tokens=32,
                messages=[{'role': 'user', 'content': 'hi'},
                          {'role': 'assistant', 'content': [
                              {'type': 'thinking', 'thinking': 'x', 'signature': 'y'}]}])
    body['messages'][1]['content'][0]['cache_control'] = BREAKPOINT
    with pytest.raises(ValueError, match='unsupported Messages fields: cache_control'):
        convert(body)


def test_a_bare_breakpoint_does_not_leak_into_the_rendered_prompt(tokenizer):
    converted = convert(message_body([text('hi', BREAKPOINT)]))
    prompt = d.DeepseekV41Encoding().with_tokenizer(tokenizer).render_conversation(
        converted.conversation).prompt
    assert 'cache_control' not in prompt
