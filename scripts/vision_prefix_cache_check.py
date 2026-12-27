#!/usr/bin/env python3
"""Check image prefix reuse, continuation and pixel isolation on an idle server."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import time
import urllib.request
import uuid

from vision_api_check import image_effort, png


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:18080')
    parser.add_argument('--history-images', type=int, default=12,
                        help='Large-image history count; use 24 for MiniMax\'s 576-token image budget')
    parser.add_argument('--replay-mixed', type=uuid.UUID, metavar='UUID',
                        help='Run only the uncached twelve-image case with the reported system-message UUID')
    args = parser.parse_args()
    if args.history_images < 9:
        parser.error('--history-images must exceed the former eight-image limit')
    with urllib.request.urlopen(args.url + '/v1/models', timeout=10) as response:
        info = json.load(response)['data'][0]
        model, effort = info['id'], image_effort(info)
    marker_id = (args.replay_mixed or uuid.uuid4()).hex
    marker = 'Cache regression ' + marker_id

    def image(color, width=112, height=112):
        return {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' +
                base64.b64encode(png(color, width, height)).decode()}}

    def request(label, messages, expected, cache=True, stream=False):
        body = {'model': model, 'messages': messages, 'temperature': 0,
                'reasoning_effort': effort, 'max_tokens': 256, 'prefix_cache': cache, 'stream': stream}
        if stream:
            body['stream_options'] = {'include_usage': True, 'include_obfuscation': False}
        started = time.monotonic()
        req = urllib.request.Request(args.url + '/v1/chat/completions',
                                     data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=300) as response:
            raw = response.read().decode()
        if stream:
            assert 'data: [DONE]' in raw, raw
            events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith('data: {')]
            content = ''.join(c['delta'].get('content', '') for e in events for c in e['choices'])
            usage = [e['usage'] for e in events if e.get('usage')][-1]
        else:
            reply = json.loads(raw)
            content, usage = reply['choices'][0]['message']['content'], reply['usage']
        assert expected in content.lower(), (label, expected, content, marker_id)
        result = {'case': label, 'answer': content, 'usage': usage, 'wall_s': time.monotonic() - started}
        print(json.dumps(result), flush=True)
        return result

    def cached(result):
        return result['usage']['prompt_tokens_details']['cached_tokens']

    red, blue, green = (255, 0, 0), (0, 0, 255), (0, 255, 0)

    def mixed_history():
        # Keep the system message identical on replay. Even its random
        # identifier can affect which color the model picks.
        mixed = [{'role': 'system', 'content': marker + ' mixed history'}]
        for i in range(12):
            parts = [image(red if i < 11 else blue)]
            if i == 11:
                parts.append({'type': 'text', 'text': 'What color is the image in this message? '
                               'Answer only the color name.'})
            mixed.append({'role': 'user', 'content': parts})
            if i < 11:
                mixed.append({'role': 'assistant', 'content': 'Image received.'})
        request('twelve-mixed-small-images', mixed, 'blue', cache=False)

    if args.replay_mixed:
        mixed_history()
        return

    question = {'type': 'text', 'text': 'Name the dominant color of the last image. Answer only its color name.'}
    messages = [{'role': 'system', 'content': marker},
                {'role': 'user', 'content': [image(red), {'type': 'text', 'text': 'Context. ' * 3000}, question]}]
    cold = request('long-image-cold', messages, 'red')
    warm = request('long-image-warm', messages, 'red')
    assert cached(warm) > 0.95 * warm['usage']['prompt_tokens'], warm
    control = request('long-image-cache-disabled', messages, 'red', cache=False)
    assert cached(control) == 0, control
    assert warm['answer'] == control['answer'], (warm, control)

    continuation = messages + [{'role': 'assistant', 'content': warm['answer']},
                               {'role': 'user', 'content': 'What color was that image? Answer only its color name.'}]
    turn = request('retired-image-continuation', continuation, 'red', stream=True)
    assert cached(turn) >= cached(warm), turn

    changed = json.loads(json.dumps(messages))
    changed[1]['content'][0] = image(blue)
    different = request('same-shape-different-pixels', changed, 'blue')
    assert cached(different) < 0.1 * different['usage']['prompt_tokens'], different

    # Attach before a new suffix image, then reuse a prefix containing both.
    appended = continuation + [{'role': 'assistant', 'content': turn['answer']},
                               {'role': 'user', 'content': [image(green), question]}]
    suffix = request('new-image-after-attach', appended, 'green')
    assert cached(suffix) >= cached(warm), suffix
    suffix_warm = request('two-image-repeat', appended, 'green')
    assert cached(suffix_warm) >= cached(suffix), suffix_warm

    # Place the image across a chunk boundary. The changed prefix
    # forces the first pass through its image-aware cold path.
    context = 'Context. ' * (3822 if model in ('tencent/Hy4.1-flash', 'RadixArk/Hy4.1-flash-NVFP4') else 750)
    crossing = [{'role': 'system', 'content': marker + ' crossing'},
                {'role': 'user', 'content': [{'type': 'text', 'text': context},
                                            image(red, 1000, 900), question]}]
    request('image-across-chunk', crossing, 'red')
    cross_warm = request('image-across-chunk-repeat', crossing, 'red')
    assert cached(cross_warm) > 0.9 * cross_warm['usage']['prompt_tokens'], cross_warm

    # Both old history limits: more than eight images and 8192 visual tokens.
    history = [{'role': 'system', 'content': marker + ' extended history'}]
    for _ in range(args.history_images):
        # Reach the 1024-token cap on both the 28-pixel GLM grid and the
        # 32-pixel Qwen grid (896 pixels yields only 784 Qwen tokens).
        history.append({'role': 'user', 'content': [image(blue, 1024, 1024)]})
        history.append({'role': 'assistant', 'content': 'Image received.'})
    history.append({'role': 'user', 'content': [question]})
    many = request('full-size-image-history', history, 'blue')
    assert many['usage']['prompt_tokens'] > 12288, many
    many_warm = request('image-history-reuse', history, 'blue')
    assert cached(many_warm) > 0.95 * many_warm['usage']['prompt_tokens'], many_warm
    request('image-history-cache-disabled', history, 'blue', cache=False)

    mixed_history()

    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(request, 'concurrent-red', messages, 'red'),
                pool.submit(request, 'concurrent-blue', changed, 'blue')]
        for job in jobs:
            result = job.result()
            assert cached(result) > 0.95 * result['usage']['prompt_tokens'], result
    print('vision prefix cache checks passed', flush=True)


if __name__ == '__main__':
    main()
