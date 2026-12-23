"""Wire capability rejection only; Recipe owns Messages grammar and conversion.

Recipe intentionally ignores extensions and degrades documents. Reject those
before conversion/executable admission, including nested ignored controls.
"""
from .ordinary_admission import admit_structure, admit_capabilities


CACHE_CONTROL_TTLS = frozenset(('5m', '1h'))


def fields(value, supported):
    if isinstance(value, dict) and set(value) - set(supported.split()):
        raise ValueError('unsupported Messages fields: ' + ', '.join(sorted(set(value) - set(supported.split()))))


def cache_control(value):
    """Admit only the standard ephemeral prompt-cache breakpoint, as a no-op.

    The shipped pi-ai Messages transport marks the system prompt, its last tool
    and the last text/image/tool-result block with `cache_control`. Runtime owns
    paired prefix reuse, so the marker never selects, reserves or promises a cache
    hit; it is validated, then ignored by conversion. Reject every other shape so
    an unsupported caching control cannot be claimed silently.
    """
    if not isinstance(value, dict) or set(value) - {'type', 'ttl'} or value.get('type') != 'ephemeral':
        raise ValueError('unsupported cache_control: expected an ephemeral breakpoint')
    if 'ttl' in value and value['ttl'] not in CACHE_CONTROL_TTLS:
        raise ValueError('unsupported cache_control ttl')


def eager_input_streaming(value):
    """Admit the standard fine-grained tool-streaming marker as a no-op.

    The shipped pi-ai Messages transport sets `eager_input_streaming: true` on
    every tool declaration. The field asks the server to emit tool_use input as
    fragmented `input_json_delta` events instead of buffering it; the Runtime's
    native Messages generator already streams fragmented input JSON, and the
    marker is not model input, so it is validated and ignored by conversion.
    Reject every non-boolean value so an unsupported streaming control cannot be
    claimed silently.
    """
    if not isinstance(value, bool):
        raise ValueError('unsupported eager_input_streaming: expected a boolean')


def blocks(content):
    if not isinstance(content, list):
        return
    supported = {'text': 'type text cache_control', 'thinking': 'type thinking signature',
                 'image': 'type source cache_control', 'tool_use': 'type id name input cache_control',
                 'tool_result': 'type tool_use_id content is_error cache_control',
                 'tool_addition': 'type tool cache_control'}
    for block in content:
        if not isinstance(block, dict):
            continue  # Native schema reports malformed input.
        kind = block.get('type')
        if kind not in supported:
            raise ValueError(f'unsupported Messages block: {kind}')
        fields(block, supported[kind])
        if 'cache_control' in block:
            cache_control(block['cache_control'])
        if kind == 'image':
            source = block.get('source')
            fields(source, 'type media_type data')
            if isinstance(source, dict) and source.get('type') != 'base64':
                raise ValueError('Messages images require inline base64; Files/URL transport unsupported')
        elif kind == 'tool_result':
            blocks(block.get('content'))
        elif kind == 'tool_addition':
            fields(block.get('tool'), 'type name')


def convert_messages(raw, *, default_reasoning_effort='none', _resolved_payload=None):
    import json
    import deepseek_recipe as d
    from ds41f_mlx.mtp_profile import ALIASES
    from .generation_policy import with_sampling_defaults
    payload = admit_structure(raw)
    if _resolved_payload is not None:
        # Only the server's admitted, bounded file resolver supplies this view.
        payload = _resolved_payload
    # Harness inventory is non-semantic metadata, not a Recipe extension.
    # Remove only after bounded, strict JSON admission has checked the full body.
    payload.pop('dsh_plugin_packages', None)
    from ds41f_mlx.config import REASONING_EFFORTS
    if default_reasoning_effort not in REASONING_EFFORTS:
        raise ValueError('unsupported default reasoning effort')
    recipe_payload = with_sampling_defaults(payload)
    if payload.get('thinking') is None:
        output_config = payload.get('output_config')
        if output_config is None:
            recipe_payload['output_config'] = {'effort': default_reasoning_effort}
        elif isinstance(output_config, dict) and output_config.get('effort') is None:
            recipe_payload['output_config'] = output_config | {'effort': default_reasoning_effort}
    automatic = payload.get('max_tokens') == 'auto'
    if automatic:
        recipe_payload['max_tokens'] = 1
    # Deserialize with the official schema first; capability checks are not a
    # replacement grammar (nor a source of 500s for malformed native fields).
    request = d.MessagesRequest(json.dumps(recipe_payload).encode())
    fields(payload, 'model messages system max_tokens temperature top_p stop_sequences stream tools tool_choice thinking output_config metadata')
    for message in payload.get('messages') or []:
        fields(message, 'role content')
        if isinstance(message, dict):
            blocks(message.get('content'))
    blocks(payload.get('system'))
    for tool in payload.get('tools') or []:
        fields(tool, 'name description input_schema defer_loading cache_control eager_input_streaming')
        if isinstance(tool, dict) and 'cache_control' in tool:
            cache_control(tool['cache_control'])
        if isinstance(tool, dict) and 'eager_input_streaming' in tool:
            eager_input_streaming(tool['eager_input_streaming'])
    fields(payload.get('thinking'), 'type budget_tokens')
    fields(payload.get('output_config'), 'effort')
    fields(payload.get('metadata'), 'user_id')
    fields(payload.get('tool_choice'), 'type name disable_parallel_tool_use')
    choice = payload.get('tool_choice') or {}
    if choice.get('disable_parallel_tool_use') is True:
        raise ValueError('disable_parallel_tool_use is not enforced')
    if choice.get('type') == 'any':
        raise ValueError('Messages tool_choice=any is not enforced')
    converted = request.convert(
        d.ConversionOptions(default_thinking_mode=False).with_model_versions_by_name(
            {alias: d.ModelVersion.DeepseekV41Flash for alias in ALIASES}))
    admit_capabilities(converted, payload)
    return converted, False, automatic
