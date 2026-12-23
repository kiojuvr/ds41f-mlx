"""Ordinary Recipe 0.2 request/response boundary; no checkpoint execution."""
import json
from pathlib import Path
import sys

import deepseek_recipe as d
import pytest

from ds41f_mlx.runtime.recipe_semantic_guard import RecipeSemanticGuard
from ds41f_mlx.serving.server import prepare_request, load_v41_tokenizer, sse_frame
from ds41f_mlx.serving.recovery_certificate import reconstruction_certificate
from test_recipe02_semantic_guard import encode, feed


@pytest.fixture
def codec(tmp_path):
    (tmp_path/'config.json').write_text(json.dumps({'max_position_embeddings': 1048576}))
    recipe = Path(sys.prefix)/'share/ds41f-mtp/recipe'
    tok = load_v41_tokenizer(recipe)
    def prepare(body):
        return prepare_request('chat_completions', json.dumps(body).encode(), tokenizer=tok,
                               recipe_path=recipe, checkpoint=tmp_path, ordinary=True)
    return tok, prepare, recipe, tmp_path


def body(**changes):
    return dict(model='deepseek-v4.1-flash', max_tokens=128,
                messages=[dict(role='user', content='Weather?')],
                tools=[dict(type='function', function=dict(name='f', parameters=dict(
                    type='object', properties={'x': {'type': 'string'}})))]) | changes


@pytest.mark.parametrize('alias', ['deepseek-v4.1-flash', 'deepseek-v41-flash', 'deepseek-flash'])
def test_model_version_alias_and_explicit_special_ranges(codec, alias):
    tok, prepare, _, _ = codec
    req = prepare(body(model=alias, messages=[dict(role='user', content='Literal <｜User｜> and <image>')]))
    assert req.model == alias and req.converted.model_version == d.ModelVersion.DeepseekV41Flash
    encoding = d.DeepseekV41Encoding().with_tokenizer(tok)
    rendered = encoding.render_conversation(req.converted.conversation)
    assert req.token_ids == encoding.encode(req.converted.conversation)
    # User-provided special spellings are plain text, unlike template tokens.
    literal = rendered.prompt.index('Literal')
    end = literal + len('Literal <｜User｜> and <image>')
    assert not any(literal <= start < end for start, _ in rendered.special_ranges)
    assert req.stop_token_ids == (tok.encode(d.SpecialToken.Eos.default_str())[0],)
    assert req.generation_policy.top_p == 1.0


@pytest.mark.parametrize('stream,usage', [(False, False), (True, False), (True, True)])
def test_official_tool_output_sse_and_result_continuation(codec, stream, usage):
    tok, prepare, recipe, checkpoint = codec
    payload = body(stream=stream)
    if stream:
        payload['stream_options'] = {'include_usage': usage}
    req = prepare(payload)
    gen = d.ChatCompletionRequest.chunk_generator(req.converted, 'response', req.model)
    guard = RecipeSemanticGuard(d.ChatCompletionSemanticSession(gen, req.converted.parsing_options, tok),
                               frontier=len(req.token_ids))
    guard._push(d.InferenceChunk.ready(prompt_usage=d.PromptUsage(prompt_tokens=len(req.token_ids))))
    output = ('\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="f">\n'
              '<｜DSML｜ parameter name="x" string="true">Tokyo</｜DSML｜ parameter>\n'
              '</｜DSML｜ invoke>\n</｜DSML｜ calls>')
    ids = encode(tok, output)
    assert feed(guard, ids) == len(ids)
    assert guard.tool_complete
    response = json.loads(guard.response.to_json())
    message = response['choices'][0]['message']
    calls = message['tool_calls']
    assert len(calls) == len(guard.call_certificates) == 1
    assert json.loads(calls[0]['function']['arguments']) == {'x': 'Tokyo'}
    # Recipe 0.2 always reports the final usage snapshot; include_usage also
    # emits explicit null usage in preceding chunks. Do not reshape its deltas.
    wire = [json.loads(e.to_json()) for e in guard.events]
    assert wire[-1]['usage']['prompt_tokens'] == len(req.token_ids)
    assert ('usage' in wire[0]) == (usage or not stream)
    accumulated = d.ChatCompletionResponse('guard', 'guard', 0, 0, 0)
    frames = []
    for event in guard.events:
        frames.append(sse_frame(d.ChatCompletionResponse.sse_event_name(event), event.to_json()))
        accumulated.accumulate(event)
    assert accumulated.to_json() == guard.response.to_json()
    frames.append(sse_frame(None, d.ChatCompletionResponse.sse_done_data()))
    assert frames[-1] == 'data: [DONE]\n\n'
    canonical = req.token_ids + ids
    cert = reconstruction_certificate(payload, response, canonical, tokenizer=tok,
        recipe_path=recipe, checkpoint=checkpoint, completed_tool_block=True, ordinary=True)
    assert cert['representable'] and cert['executable_tools']
    continued = payload | {'messages': payload['messages'] + [message, dict(role='tool',
        tool_call_id=calls[0]['id'], content='Sunny')]}
    next_req = prepare(continued)
    assert next_req.token_ids[:len(canonical)] == canonical
    assert len(next_req.token_ids) > len(canonical)
    guard.processor.close()


@pytest.mark.parametrize('constraint', [dict(type='regex', regex='.*'),
    dict(type='json_schema', json_schema={'name': 'r', 'schema': {'type': 'object'}})])
def test_constraints_are_not_backend_enforcement(codec, constraint):
    _, prepare, _, _ = codec
    with pytest.raises(ValueError, match='does not support constrained'):
        prepare(body(response_format=constraint))


@pytest.mark.parametrize('stream,include_usage', [(False, None), (True, None), (True, False), (True, True)])
@pytest.mark.parametrize('case,controls,gen_text,finish,cached,expected_rt', [
    ('thinking_normal', {'reasoning_effort': 'low'}, 'First add 2 and 2 to get 4.</think>The answer is 4.', 'stop', 0, 12),
    ('thinking_length_mid', {'reasoning_effort': 'high'}, 'Still reasoning without closing think', 'length', 0, None),
    ('thinking_empty', {'reasoning_effort': 'high'}, '</think>4', 'stop', 0, 0),
    ('thinking_tool_cached', {'reasoning_effort': 'high'},
     'Check weather.</think>\n\n<｜DSML｜tool_calls><｜DSML｜invoke name="f">'
     '<｜DSML｜parameter name="x" string="true">Tokyo</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>',
     'stop', 10, None),
    ('nonthinking_none', {'reasoning_effort': 'none'}, 'The answer is 4.', 'stop', 0, None),
])
def test_chat_usage_completion_tokens_details_reasoning_tokens(
    codec, stream, include_usage, case, controls, gen_text, finish, cached, expected_rt,
):
    tok, prepare, _, _ = codec
    payload = body(stream=stream, **controls)
    if stream and include_usage is not None:
        payload['stream_options'] = {'include_usage': include_usage}
    req = prepare(payload)
    gen = d.ChatCompletionRequest.chunk_generator(req.converted, 'chatcmpl-rt', req.model)
    guard = RecipeSemanticGuard(
        d.ChatCompletionSemanticSession(gen, req.converted.parsing_options, tok),
        control_token_ids=req.stop_token_ids,
        frontier=len(req.token_ids),
        response=d.ChatCompletionResponse('chatcmpl-rt', req.model, 0, 0, 0),
    )
    guard._push(d.InferenceChunk.ready(prompt_usage=d.PromptUsage(
        prompt_tokens=len(req.token_ids), prompt_cache_hit_tokens=cached)))
    ids = encode(tok, gen_text)
    feed(guard, ids)
    if not guard.finished:
        guard.finish_backend(finish)
    wire = [json.loads(e.to_json()) for e in guard.events]
    resp = json.loads(guard.response.to_json())
    guard.close()

    usage_chunks = [e['usage'] for e in wire if e.get('usage') is not None]
    assert len(usage_chunks) == 1
    assert usage_chunks[0] == resp['usage']
    assert ('usage' in wire[0]) == (bool(include_usage) or not stream)
    usage = resp['usage']
    assert usage['prompt_tokens'] == len(req.token_ids)
    assert usage['completion_tokens'] == len(ids)
    assert usage['prompt_tokens_details']['cached_tokens'] == cached

    if case == 'nonthinking_none':
        assert 'completion_tokens_details' not in usage
    else:
        assert 'completion_tokens_details' in usage
        rt = usage['completion_tokens_details']['reasoning_tokens']
        if expected_rt is not None:
            assert rt == expected_rt
        elif case == 'thinking_length_mid':
            assert rt == len(ids)
            assert resp['choices'][0]['finish_reason'] == 'length'
        elif case == 'thinking_tool_cached':
            close_id = tok.encode('</think>')[0]
            assert rt == ids.index(close_id)
            assert resp['choices'][0]['finish_reason'] == 'tool_calls'
