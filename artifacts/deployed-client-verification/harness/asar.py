import json, struct, sys
from pathlib import Path
ASAR = Path('/Applications/DeepSeek Harness.app/Contents/Resources/app.asar')
def load():
    data = ASAR.read_bytes()
    payload = struct.unpack('<I', data[4:8])[0]
    json_len = struct.unpack('<I', data[12:16])[0]
    header = json.loads(data[16:16+json_len])
    offset = 8 + payload
    entries = {}
    def walk(node, prefix=''):
        if 'files' in node:
            for k, v in node['files'].items():
                walk(v, prefix + '/' + k)
        else:
            entries[prefix] = node
    walk(header)
    return data, offset, entries
if __name__ == '__main__':
    data, offset, entries = load()
    pat = sys.argv[1] if len(sys.argv) > 1 else ''
    for k in sorted(entries):
        if pat.lower() in k.lower():
            print(k, entries[k].get('size'), entries[k].get('offset'))
