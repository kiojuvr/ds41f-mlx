"""Model-free peak-memory probe for ordinary Messages preparation paths.

Run from the repository root with the ds41f-1214 Python. No model is loaded.
"""
import argparse
import base64
import gc
import json
import os
import resource
import subprocess
import sys
import tempfile
import tracemalloc
from pathlib import Path

sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / 'tests')]

from httpx import Request
from ds41f_mlx.serving.image_files import ImageFiles
from ds41f_mlx.serving.server import prepare_request, load_v41_tokenizer
from ds41f_mlx.mtp_identity import checkpoint_variant
from ds41f_mlx import execution_identity
from test_http_encoded_soft_caps import sized_png
from test_image_files import body, ref, inline

MANIFEST = Path(sys.prefix) / 'lib/python3.13/site-packages/ds41f_mlx/execution_manifest.json'
execution_identity._admitted_variant = checkpoint_variant(json.loads(MANIFEST.read_text()))
RECIPE = Path(sys.prefix) / 'share/ds41f-mtp/recipe'
TOKENIZER = load_v41_tokenizer(RECIPE)


def rss():
    return int(subprocess.check_output(['ps', '-o', 'rss=', '-p', str(os.getpid())])) * 1024


def scenario(name):
    store = ImageFiles()
    if name == 'inline41':
        data = sized_png(296000)
        wire = json.dumps(body([inline(data)] * 41)).encode()
    elif name == 'inline20_16m':
        data = sized_png(600000)
        wire = json.dumps(body([inline(data)] * 20)).encode()
    elif name == 'inline20_20m':
        data = sized_png(750000)
        wire = json.dumps(body([inline(data)] * 20)).encode()
    elif name == 'filerefs24_48m':
        data = sized_png(2 * 1024 * 1024)
        upload = Request('POST', 'http://audit.invalid/v1/files',
                         files={'file': ('original.png', data, 'image/png')},
                         data={'expires_after[anchor]': 'created_at',
                               'expires_after[seconds]': '604800'})
        store.upload(upload.read(), upload.headers['content-type'])['id']
        key = store.listing(b'limit=1')['data'][0]['id']
        wire = json.dumps(body([ref(key)] * 24)).encode()
    elif name == 'filerefs32_64m':
        data = sized_png(2 * 1024 * 1024)
        upload = Request('POST', 'http://audit.invalid/v1/files',
                         files={'file': ('original.png', data, 'image/png')},
                         data={'expires_after[anchor]': 'created_at',
                               'expires_after[seconds]': '604800'})
        store.upload(upload.read(), upload.headers['content-type'])['id']
        key = store.listing(b'limit=1')['data'][0]['id']
        wire = json.dumps(body([ref(key)] * 32)).encode()
    elif name == 'file16':
        data = sized_png(16 * 1024 * 1024)
        upload = Request('POST', 'http://audit.invalid/v1/files',
                         files={'file': ('original.png', data, 'image/png')},
                         data={'expires_after[anchor]': 'created_at',
                               'expires_after[seconds]': '604800'})
        store.upload(upload.read(), upload.headers['content-type'])['id']
        key = store.listing(b'limit=1')['data'][0]['id']
        wire = json.dumps(body([ref(key)])).encode()
    else:
        raise SystemExit(name)
    with tempfile.TemporaryDirectory() as td:
        checkpoint = Path(td)
        (checkpoint / 'config.json').write_text(json.dumps({
            'max_position_embeddings': 1048576,
            'vision_config': {'num_hidden_layers': 1, 'hidden_size': 1024,
                              'num_attention_heads': 16, 'intermediate_size': 4096,
                              'max_image_tokens': 1024},
        }))
        rows = []
        tracemalloc.start()

        def observe(stage, **extra):
            gc.collect()
            current, peak = tracemalloc.get_traced_memory()
            rows.append(dict(stage=stage, python_current=current, python_peak=peak,
                             rss_bytes=rss(), process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                             **extra))

        observe('baseline', wire_bytes=len(wire), stored_bytes=len(data))
        prepared = None
        try:
            prepared = prepare_request('messages', wire, tokenizer=TOKENIZER,
                                       recipe_path=RECIPE, ordinary=True,
                                       checkpoint=checkpoint, image_files=store)
            observe('prepared', prompt_tokens=len(prepared.token_ids),
                    source_count=len(prepared.multimodal._sources) if prepared.multimodal else 0,
                    source_bytes=sum(map(len, prepared.multimodal._sources.values())) if prepared.multimodal else 0)
            if prepared.multimodal:
                prepared.multimodal.release_sources()
                observe('sources_released')
            prepared = None
            observe('prepared_released')
        except Exception as exc:
            observe('failed', error=type(exc).__name__ + ': ' + str(exc)[:160])
        print(json.dumps({'scenario': name, 'observations': rows}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scenario')
    args = parser.parse_args()
    scenario(args.scenario)
