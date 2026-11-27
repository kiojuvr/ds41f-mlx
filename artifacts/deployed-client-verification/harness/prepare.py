"""Synthetic incident-shaped Messages payloads for the real-client harness."""
import base64, json
from io import BytesIO
from pathlib import Path
from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent
images = []
for i in range(8):
    stream = BytesIO()
    with Image.new('RGB', (1280, 720), 'white') as image:
        ImageDraw.Draw(image).rectangle((20, 20, 100, 80), fill=(30 + i * 7, 60, 100))
        image.save(stream, format='PNG')
    images.append(base64.b64encode(stream.getvalue()).decode())

def pi_image(data):
    return dict(type='image', data=data, mimeType='image/png')

def api_image(data):
    return dict(type='image', source=dict(type='base64', media_type='image/png', data=data))

context = dict(messages=[
    dict(role='user', content=[pi_image(d) for d in images[:-1]] + [dict(type='text', text='look')]),
    dict(role='assistant', content=[dict(type='text', text='OK')]),
    dict(role='user', content=[pi_image(images[-1]), dict(type='text', text='and now')]),
])
params = dict(model='deepseek-v4.1-flash', max_tokens=16, stream=False, messages=[
    dict(role='user', content=[api_image(d) for d in images[:-1]] + [dict(type='text', text='look')]),
    dict(role='assistant', content=[dict(type='text', text='OK')]),
    dict(role='user', content=[api_image(images[-1]), dict(type='text', text='and now')]),
])
(OUT/'context.json').write_text(json.dumps(context))
(OUT/'params.json').write_text(json.dumps(params))
print('context image count', len(images), 'bytes', (OUT/'context.json').stat().st_size)
