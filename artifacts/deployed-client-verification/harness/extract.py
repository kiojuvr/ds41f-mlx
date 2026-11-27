import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from asar import load
data, offset, entries = load()
out = Path(__file__).resolve().parent/'extracted'
for arg in sys.argv[1:]:
    key = arg if arg.startswith('/') else '/'+arg
    node = entries.get(key)
    if node is None:
        print('missing', key); continue
    if 'files' in node:
        print('directory', key); continue
    target = out/key.lstrip('/')
    target.parent.mkdir(parents=True, exist_ok=True)
    start = offset + int(node['offset'])
    target.write_bytes(data[start:start+int(node['size'])])
    print('extracted', key, node['size'])
