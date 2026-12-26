"""Flash-1214 differential contract parity for parser and reasoning boundaries.

The prompt-format cases live in ``tools/probe_flash_1214_prompt_parity.py``;
these tests cover the two streaming/validation contracts whose acceptance is a
parse result rather than an encoded prompt.
"""
import importlib.util
import json
from pathlib import Path

import deepseek_recipe as d
import pytest

CHECKPOINT = Path('/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1214')
TOOLS = [{'type': 'function', 'function': {'name': 'f', 'parameters': {'type': 'object'}}}]


def reference():
    path = CHECKPOINT / 'encoding' / 'encoding.py'
    if not path.exists():
        pytest.skip('Flash-1214 official reference snapshot is not present')
    spec = importlib.util.spec_from_file_location('flash_1214_contract_encoding', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def streamed_tool_calls(text):
    """Feed one text chunk through Recipe's streaming parser and return its calls."""
    request = d.ChatCompletionRequest({
        'model': 'DeepSeek-V4.1-Flash',
        'messages': [{'role': 'user', 'content': 'hi'}],
        'tools': TOOLS,
    })
    converted = request.convert(d.ConversionOptions())
    generator = d.ChatCompletionRequest.chunk_generator(converted, 'resp', 'model')
    processor = d.StreamProcessor(generator, converted.parsing_options)
    response = d.ChatCompletionResponse('resp', 'model', 0, 0, 0)
    close = []
    try:
        chunks = (
            d.InferenceChunk.text(d.SpecialToken.ThinkingEnd.default_str() + text, token_count=1),
            d.InferenceChunk.finish(d.InferenceFinishReason.Stop),
        )
        for chunk in chunks:
            for output in processor.push(chunk):
                response.accumulate(output)
        for output in processor.finish():
            response.accumulate(output)
    finally:
        processor.close()
    body = json.loads(response.to_json())
    return body['choices'][0]['message'].get('tool_calls') or []


def test_spaced_parameter_name_matches_official_parser():
    text = ('\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="f">\n'
            '<｜DSML｜ parameter name="my param" string="true">val</｜DSML｜ parameter>\n'
            '</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>')
    official = reference().parse_message_from_completion_text(text, 'chat')
    calls = streamed_tool_calls(text)
    assert len(calls) == 1
    assert calls[0]['function']['arguments'] == official['tool_calls'][0]['function']['arguments']


def test_mid_conversation_system_resets_reject_reasoning_boundary():
    request = d.ChatCompletionRequest({
        'model': 'DeepSeek-V4.1-Flash',
        'messages': [
            {'role': 'user', 'content': 'q1'},
            {'role': 'assistant', 'content': 'a1', 'tool_calls': [
                {'id': 'c1', 'type': 'function',
                 'function': {'name': 'lookup', 'arguments': '{}'}}]},
            {'role': 'tool', 'tool_call_id': 'c1', 'content': 'value'},
            {'role': 'system', 'content': 'context'},
        ],
        'reasoning_effort': 'high',
    })
    options = d.ConversionOptions().with_reasoning_content_behavior(
        d.ReasoningContentBehavior.Reject)
    converted = request.convert(options)
    assert converted.conversation.thinking_mode is True
