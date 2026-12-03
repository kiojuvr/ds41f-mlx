"""Post-matrix recheck: same upstream client, only 1K/4K/8K, process already warm."""
import asyncio, importlib, json, os, sys, types
from pathlib import Path

UPSTREAM = Path(os.environ['OMLX_UPSTREAM']).resolve()
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(UPSTREAM))
import omlx
admin = types.ModuleType('omlx.admin')
admin.__path__ = [str(UPSTREAM / 'omlx/admin')]
sys.modules['omlx.admin'] = admin
b = importlib.import_module('omlx.admin.benchmark')
e = importlib.import_module('omlx.admin.external_api')


async def main():
    cfg = e.ExternalEndpointConfig(base_url='http://127.0.0.1:8000/v1',
                                   model='deepseek-v4.1-flash',
                                   extra_body={'reasoning_effort': 'none'})
    client = e.ExternalAPIClient(cfg)
    rows = []
    try:
        for pp in (1024, 4096, 8192):
            metrics = await b._run_external_single_test(
                client=client,
                prompt=b._generate_external_prompt(pp, 'code_python'),
                max_tokens=128)
            row = dict(requested_pp=pp, **metrics)
            rows.append(row)
            (OUT / 'warm-recheck.json').write_text(json.dumps(rows, indent=2) + '\n')
            print(json.dumps(row), flush=True)
    finally:
        await client.aclose()

asyncio.run(main())
