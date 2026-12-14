#!/usr/bin/env python3
"""Compare the Flash-1214 prompt-format reference with the installed Recipe encoding.

The 1214 snapshot's ``encoding/encoding.py`` is the official prompt-format
reference.  ``deepseek_recipe`` owns the same rendering inside the Runtime.  This
probe compares rendered text and token IDs for conversations that exercise
explicit special-token boundaries: literal control-token spellings in user and
tool-result text, grounding markers in assistant content and reasoning, and
grounding markers inside assistant tool-call arguments.

It loads no model weights.  Exit status is non-zero when any case differs.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

DEFAULT_CHECKPOINT = Path('/Volumes/KIOXIA-PRO-2/models/deepseek-ai/DeepSeek-V4.1-Flash-1214')
DEFAULT_RECIPE_TOKENIZER = (Path(sys.prefix) / 'share/ds41f-mtp/recipe/static/tokenizers/v41/tokenizer.json')


def _reference(checkpoint: Path):
    spec = importlib.util.spec_from_file_location('flash_1214_encoding', checkpoint / 'encoding/encoding.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _hf_tokenizer(checkpoint: Path):
    from tokenizers import Tokenizer

    backend = Tokenizer.from_file(str(checkpoint / 'tokenizer.json'))

    class FastTokenizer:
        backend_tokenizer = backend

    return FastTokenizer()


def _cases():
    import deepseek_recipe as d

    return [
        (
            'user_literal_special_spellings',
            [
                {'role': 'user', 'content': 'Literal <｜User｜> and <｜box｜> text'},
                {'role': 'user', 'content': 'next'},
            ],
            d.Conversation(
                [d.UserMessage('Literal <｜User｜> and <｜box｜> text'), d.UserMessage('next')],
                thinking_mode=False,
            ),
            'chat', {},
        ),
        (
            'assistant_content_grounding_markers',
            [
                {'role': 'user', 'content': 'hi'},
                {'role': 'assistant', 'content': 'box <｜box｜> and <｜ref｜>x'},
                {'role': 'user', 'content': 'next'},
            ],
            d.Conversation(
                [d.UserMessage('hi'), d.AssistantMessage('box <｜box｜> and <｜ref｜>x'),
                 d.UserMessage('next')],
                thinking_mode=False,
            ),
            'chat', {},
        ),
        (
            'assistant_reasoning_grounding_markers',
            [
                {'role': 'user', 'content': 'hi'},
                {'role': 'assistant', 'reasoning_content': 'think <｜box｜>', 'content': 'answer'},
                {'role': 'user', 'content': 'next'},
            ],
            d.Conversation(
                [d.UserMessage('hi'), d.AssistantMessage('answer', reasoning_content='think <｜box｜>'),
                 d.UserMessage('next')],
                thinking_mode=True, reasoning_effort='high',
            ),
            'thinking', {'reasoning_effort': 'high'},
        ),
        (
            'assistant_tool_argument_grounding_markers',
            [
                {'role': 'user', 'content': 'call f'},
                {'role': 'assistant', 'content': '', 'tool_calls': [
                    {'id': 'c1', 'type': 'function',
                     'function': {'name': 'f', 'arguments': '{"x":"<｜box｜>"}'}}]},
                {'role': 'tool', 'tool_call_id': 'c1', 'content': 'ok'},
                {'role': 'user', 'content': 'go on'},
            ],
            d.Conversation(
                [d.UserMessage('call f'),
                 d.AssistantMessage('', tool_calls=[d.ToolCall('c1', 'f', '{"x":"<｜box｜>"}')]),
                 d.ToolMessage('ok', tool_call_id='c1'),
                 d.UserMessage('go on')],
                thinking_mode=False,
            ),
            'chat', {},
        ),
        (
            'tool_result_literal_special_spellings',
            [
                {'role': 'user', 'content': 'use tool'},
                {'role': 'assistant', 'content': '', 'tool_calls': [
                    {'id': 'c1', 'type': 'function', 'function': {'name': 'f', 'arguments': '{}'}}]},
                {'role': 'tool', 'tool_call_id': 'c1', 'content': 'result <｜box｜>'},
                {'role': 'user', 'content': 'next'},
            ],
            d.Conversation(
                [d.UserMessage('use tool'),
                 d.AssistantMessage('', tool_calls=[d.ToolCall('c1', 'f', '{}')]),
                 d.ToolMessage('result <｜box｜>', tool_call_id='c1'),
                 d.UserMessage('next')],
                thinking_mode=False,
            ),
            'chat', {},
        ),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--recipe-tokenizer', type=Path, default=DEFAULT_RECIPE_TOKENIZER)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()

    import deepseek_recipe as d

    reference = _reference(args.checkpoint)
    fast = _hf_tokenizer(args.checkpoint)
    recipe = d.DeepseekV41Encoding().with_tokenizer(d.Tokenizer.from_file(str(args.recipe_tokenizer)))
    cases = []
    for name, messages, conversation, thinking_mode, extra in _cases():
        prompt = reference.encode_messages(messages, thinking_mode=thinking_mode, **extra)
        model_ids = reference.tokenize_prompt(prompt, fast)
        rendered = recipe.render_conversation(conversation)
        recipe_ids = recipe.encode(conversation)
        first_diff = next((index for index, (left, right) in enumerate(zip(model_ids, recipe_ids))
                           if left != right), None)
        cases.append(dict(
            name=name,
            text_equal=prompt == rendered.prompt,
            ids_equal=model_ids == recipe_ids,
            model_tokens=len(model_ids),
            recipe_tokens=len(recipe_ids),
            model_special_ranges=len(prompt.special_spans),
            recipe_special_ranges=len(rendered.special_ranges),
            first_token_difference=first_diff,
            model_token_at_difference=(model_ids[first_diff] if first_diff is not None else None),
            recipe_token_at_difference=(recipe_ids[first_diff] if first_diff is not None else None),
        ))
    record = dict(
        schema='ds41f.flash-1214-prompt-parity.v1',
        checkpoint=str(args.checkpoint),
        recipe_tokenizer=str(args.recipe_tokenizer),
        ok=all(case['text_equal'] and case['ids_equal'] for case in cases),
        cases=cases,
    )
    text = json.dumps(record, indent=2, sort_keys=True)
    if args.out:
        args.out.write_text(text + '\n')
    print(text)
    return 0 if record['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
