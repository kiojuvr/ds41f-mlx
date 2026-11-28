"""Admit pi-ai's `eager_input_streaming` tool marker as a bounded no-op.

pi-ai's Anthropic Messages transport adds `eager_input_streaming: true` to every
tool declaration by default. The Runtime's native Messages generator already
streams fragmented `input_json_delta` events, so the marker requests behavior the
endpoint already provides; it is validated and ignored, never changing the
converted prompt. Any non-boolean value still fails closed, so a streaming
control the endpoint cannot honour cannot be claimed silently.
"""
import json
from pathlib import Path
import sys

import deepseek_recipe as d
import pytest

from ds41f_mlx.serving.messages_admission import convert_messages
from test_image_files import http

TOKENIZER = Path(sys.prefix) / 'share/ds41f-mtp/recipe/static/tokenizers/v41/tokenizer.json'
TOOLS = [{'name': 'f', 'description': 'probe', 'input_schema': {'type': 'object'}}]


def payload(tools):
    return dict(model='deepseek-flash', max_tokens=32,
                messages=[{'role': 'user', 'content': 'hi'}], tools=tools)


def convert(body):
    return convert_messages(json.dumps(body).encode())[0]


def tool(**extra):
    return dict(TOOLS[0], **extra)


def test_the_shipped_tool_envelope_is_admitted():
    """The exact field set pi-ai puts on a tool declaration."""
    shipped = {'name': 'probe', 'description': 'A probe.', 'eager_input_streaming': True,
               'input_schema': {'type': 'object',
                                'properties': {'x': {'type': 'string'}},
                                'required': ['x']},
               'cache_control': {'type': 'ephemeral'}}
    assert convert(payload([shipped])) is not None


@pytest.fixture(scope='module')
def tokenizer():
    return d.Tokenizer.from_file(str(TOKENIZER))


def test_marker_does_not_change_the_native_conversation(tokenizer):
    encoding = d.DeepseekV41Encoding().with_tokenizer(tokenizer)
    decorated = convert(payload([tool(eager_input_streaming=True)]))
    baseline = convert(payload([tool()]))
    assert encoding.encode(decorated.conversation) == encoding.encode(baseline.conversation)
    assert (encoding.render_conversation(decorated.conversation).prompt
            == encoding.render_conversation(baseline.conversation).prompt)


@pytest.mark.parametrize('value', [True, False])
def test_boolean_values_are_admitted(value):
    assert convert(payload([tool(eager_input_streaming=value)])) is not None


@pytest.mark.parametrize('value', [1, 0, 1.0, 'true', None, {}, [], ['true']])
def test_non_boolean_values_are_rejected(value):
    with pytest.raises(ValueError, match='eager_input_streaming'):
        convert(payload([tool(eager_input_streaming=value)]))


def test_unknown_tool_fields_still_reject():
    with pytest.raises(ValueError, match='unsupported Messages fields'):
        convert(payload([tool(eager_input_streaming=True, streaming=True)]))


def test_malformed_tool_shapes_still_reject_before_the_marker_is_read():
    with pytest.raises(ValueError, match='cache_control'):
        convert(payload([tool(cache_control={'type': 'persistent'}, eager_input_streaming=True)]))


def test_marker_does_not_leak_into_the_rendered_prompt(tokenizer):
    converted = convert(payload([tool(eager_input_streaming=True)]))
    prompt = d.DeepseekV41Encoding().with_tokenizer(tokenizer).render_conversation(
        converted.conversation).prompt
    assert 'eager_input_streaming' not in prompt


def test_http_admits_a_tool_carrying_messages_request(http):
    """Full ingress -> conversion path with the shipped tool field."""
    client, _, prepared = http
    body = dict(model='deepseek-flash', max_tokens=64, thinking={'type': 'disabled'},
                messages=[dict(role='user', content='hi')],
                tools=[tool(eager_input_streaming=True)])
    response = client.post('/v1/messages', json=body)
    assert response.status_code == 200, response.text
    assert len(prepared) == 1


def test_http_rejects_a_malformed_streaming_control(http):
    client, _, prepared = http
    body = dict(model='deepseek-flash', max_tokens=64, thinking={'type': 'disabled'},
                messages=[dict(role='user', content='hi')],
                tools=[tool(eager_input_streaming='true')])
    assert client.post('/v1/messages', json=body).status_code == 400
    assert not prepared
