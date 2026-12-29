#!/usr/bin/env python3
"""Exercise image input through the live OpenAI-compatible API.

Uses generated PNG fixtures and the Python standard library. The model must
identify colors from pixels, with identical text across differently colored
images; repeated and concurrent requests check isolation from the prefix cache.
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import struct
import urllib.request
import zlib


def png(color, width=112, height=112):
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data) & 0xffffffff)
    pixels = b''.join(b'\0' + bytes(color) * width for _ in range(height))
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(pixels)) + chunk(b'IEND', b''))


def image_effort(model):
    # Ling maps every positive effort to the same enabled switch. A
    # reasoning block can exhaust the color probe's 256-token budget.
    if model.get('id') == 'Xylolabs/Ling-3.3-flash-NVFP4':
        return 'none'
    # Hy4.1 advertises high and no_think. Use the direct answer for
    # visible color checks when the server offers no low effort.
    efforts = model.get('reasoning', {}).get('effort_mapping', {})
    return 'none' if 'low' not in efforts and 'none' in efforts else 'low'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:18080')
    parser.add_argument('--model', help='defaults to the first served model')
    args = parser.parse_args()
    with urllib.request.urlopen(args.url + '/v1/models', timeout=10) as response:
        models = json.load(response)['data']
    if not args.model:
        args.model = models[0]['id']
    assert any(m['id'] == args.model and 'image' in m.get('input_modalities', []) for m in models)
    effort = image_effort(next(m for m in models if m['id'] == args.model))
    nano = args.model == 'mistralai/NemoChonk-Nano-95B-A7B-Preview'

    def run(colors, names, stream=False, n=1, width=112, height=112, prefix=''):
        content = [{'type': 'text', 'text': prefix + 'What is the dominant color of each image? '
                    'Answer only the color names, in image order.'}]
        content += [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' +
                    base64.b64encode(png(color, width, height)).decode()}} for color in colors]
        # With thousands of context tokens, Nano can spend more than 256
        # tokens reasoning even at low effort. Check the visible answer.
        body = {'model': args.model, 'messages': [{'role': 'user', 'content': content}],
                'temperature': 0, 'max_tokens': 1024 if nano and prefix else 256,
                'reasoning_effort': effort, 'stream': stream, 'n': n}
        if stream:
            body['stream_options'] = {'include_usage': True, 'include_obfuscation': False}
        request = urllib.request.Request(args.url + '/v1/chat/completions', data=json.dumps(body).encode(),
                                         headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=180) as response:
            raw = response.read().decode()
        if stream:
            assert 'data: [DONE]' in raw
            events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith('data: {')]
            texts = [''.join(c['delta'].get('content', '') for e in events for c in e['choices'])]
            usage = [e['usage'] for e in events if e.get('usage')][-1]
        else:
            reply = json.loads(raw)
            texts = [c['message']['content'] for c in reply['choices']]
            assert len(texts) == n
            usage = reply['usage']
        assert 0 <= usage['prompt_tokens_details']['cached_tokens'] < usage['prompt_tokens']
        for text in texts:
            cursor = 0
            for name in names:
                cursor = text.lower().find(name, cursor)
                assert cursor >= 0, (names, text)
                cursor += len(name)
        print(json.dumps({'expected': names, 'answers': texts, 'stream': stream, 'usage': usage}), flush=True)
        return usage['prompt_tokens']

    red, blue, green = (255, 0, 0), (0, 0, 255), (0, 255, 0)
    run([red], ['red'])
    run([blue], ['blue'])
    run([red, blue], ['red', 'blue'])
    small = run([green], ['green'], stream=True)
    run([blue], ['blue'], n=2)
    large = run([red], ['red'], width=1000, height=900)
    # Exercise an image entirely after a prefill boundary, then an image
    # straddling it. The Nano templates use 4096 rows. With Tekken each
    # line below occupies six tokens. Repeating a single word thousands
    # of times can induce loops.
    def measurements(rows):
        values = ''.join(f'{1000 + i},{1000 + (i * 137) % 9000}\n' for i in range(rows))
        return f'Background data (ignore for the image question)\nid,value\n{values}\n'

    after = measurements(720) if nano else 'Context. ' * 1200
    across = measurements(565) if nano else 'Context. ' * 750
    hy41 = args.model in ('tencent/Hy4.1-flash', 'RadixArk/Hy4.1-flash-NVFP4')
    if hy41:
        # The idle quantum is 8192. Keep the two prefixes distinct so
        # the second request cannot attach to the first one's last cut.
        after = 'Background. ' * 4200
        across = 'Context. ' * 3822
    end = run([green], ['green'], prefix=after)
    split = run([red], ['red'], width=1000, height=900, prefix=across)
    if nano:
        # Use actual token counts to ensure the intended boundaries.
        assert end - small > 4096
        assert split - large + small < 4096 < split - small
    if hy41:
        assert end - small > 8192
        assert split - large + small < 8192 < split - small
    if args.model == 'Xylolabs/Ling-3.3-flash-NVFP4':
        assert end - small > 2048
        assert split - large + small < 2048 < split - small
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(run, [red], ['red']), pool.submit(run, [blue], ['blue'])]
        for job in jobs:
            job.result()
    print('vision API checks passed')


if __name__ == '__main__':
    main()
