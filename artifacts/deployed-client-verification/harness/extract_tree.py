import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from asar import load
data, offset, entries = load()
out = Path(__file__).resolve().parent/'site'
prefixes = sys.argv[1:]
n = total = 0
for prefix in prefixes:
    for key, node in entries.items():
        if not key.startswith(prefix) or 'files' in node or 'offset' not in node:
            continue
        target = out/(key.lstrip('/').removeprefix('dsh/'))
        target.parent.mkdir(parents=True, exist_ok=True)
        start = offset + int(node['offset'])
        target.write_bytes(data[start:start+int(node['size'])])
        n += 1; total += int(node['size'])
print('extracted', n, 'files', f'{total/1e6:.1f} MB', 'to', out)
