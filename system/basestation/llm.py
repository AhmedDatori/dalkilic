"""Language-model client.

Default: OpenRouter, pinned to DeepSeek V4.1 Flash. Test bench (EQ_LLM_BASE set, e.g. http://127.0.0.1:8000/v1):
an open-weights model served by vLLM on the same Colab GPU (EQ_LLM_MODEL, e.g. Qwen/Qwen3-8B); no key, no internet.
`chat_traced` additionally returns the model's reasoning text and the token probabilities of its answer, so the
dashboard can show what the brain read, thought and decided.
"""
import base64
import json
import math
import os
import time
import urllib.request
import urllib.error

BASE = 'https://openrouter.ai/api/v1'
MODEL = 'deepseek/deepseek-v4.1-flash'
VISION_MODEL = BRAIN_MODEL = MODEL


LOCAL_BASE = os.environ.get('EQ_LLM_BASE', '').rstrip('/')
if LOCAL_BASE:
    BASE = LOCAL_BASE
    MODEL = VISION_MODEL = BRAIN_MODEL = os.environ.get('EQ_LLM_MODEL', 'Qwen/Qwen3-8B')


def configuration():
    """Public connection settings; never return the API credential."""
    if LOCAL_BASE:
        return dict(provider='Open-weights model on the test-bench GPU (vLLM)', model=MODEL, configured=True, local=True)
    return dict(provider='OpenRouter', model=MODEL,
                configured=bool(os.environ.get('OPENROUTER_API_KEY', '').strip()))


def model_card():
    """Architecture of the local model, read from its own config.json (served by vLLM's model folder)."""
    path = os.environ.get('EQ_LLM_CONFIG')
    if not path or not os.path.exists(path):
        return None
    c = json.load(open(path))
    d, layers, heads, kv = c.get('hidden_size'), c.get('num_hidden_layers'), c.get('num_attention_heads'), c.get('num_key_value_heads')
    inter, vocab = c.get('intermediate_size'), c.get('vocab_size')
    params = None
    if all(isinstance(v, int) for v in (d, layers, heads, kv, inter, vocab)):
        hd = c.get('head_dim') or d // heads
        attn = d * hd * heads + 2 * d * hd * kv + hd * heads * d
        params = layers * (attn + 3 * d * inter + 2 * d) + vocab * d * (1 if c.get('tie_word_embeddings') else 2) + d
    return dict(model=MODEL, architecture=(c.get('architectures') or ['?'])[0], type=c.get('model_type'), layers=layers, hiddenSize=d,
                attentionHeads=heads, keyValueHeads=kv, headDim=c.get('head_dim'), feedForwardSize=inter, vocabulary=vocab,
                contextLength=c.get('max_position_embeddings'), activation=c.get('hidden_act'), normalisation='RMSNorm',
                positionEncoding=f"RoPE (theta {c.get('rope_theta')})", dtype=c.get('torch_dtype'),
                parametersEstimate=params, licence=os.environ.get('EQ_LLM_LICENCE', 'Apache-2.0'))


def _key():
    if LOCAL_BASE:
        return 'local'
    k = os.environ.get('OPENROUTER_API_KEY', '').strip()
    if k:
        return k
    raise RuntimeError('OpenRouter API key missing. Set OPENROUTER_API_KEY before starting the base station.')


def chat(messages, model=None, max_tokens=900, temperature=0.2, timeout=40, json_mode=True, stream='default'):
    """Returns (text, latency_s, model_used); exactly one request, no other-model fallback.

    stream remains a caller label for interface compatibility; HTTP output is non-streaming.
    """
    if LOCAL_BASE:
        r = chat_traced(messages, max_tokens=max_tokens, temperature=temperature, timeout=timeout)
        return r['text'], r['latency'], r['model']
    if model is not None and model != MODEL:
        raise ValueError(f'Only {MODEL} is permitted.')
    body = {'model': MODEL, 'messages': messages, 'max_tokens': max_tokens,
            'temperature': temperature, 'stream': False}
    if json_mode:
        body['response_format'] = {'type': 'json_object'}
    req = urllib.request.Request(BASE + '/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {_key()}',
                                          'User-Agent': 'dalkilic-basestation/0.1 (capstone)',
                                          'X-OpenRouter-Title': 'Dalkilic base station'})
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            d = json.loads(response.read())
        if d.get('error'):
            raise RuntimeError('OpenRouter returned an error response.')
        content = d['choices'][0]['message']['content']
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError('OpenRouter returned no usable text content.')
        return content, time.monotonic() - t0, MODEL
    except urllib.error.HTTPError as error:
        raise RuntimeError(f'OpenRouter HTTP {error.code}; no alternate model was requested.') from error
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise RuntimeError('OpenRouter returned an invalid completion envelope.') from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise RuntimeError('OpenRouter request failed or timed out; no alternate model was requested.') from error


def _post(body, timeout, path='/chat/completions'):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        raise RuntimeError(f'local model HTTP {error.code}: {error.read()[:200]!r}') from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise RuntimeError('local model request failed or timed out') from error


def chat_traced(messages, max_tokens=2000, temperature=0.6, timeout=120, top_logprobs=5, think_budget=1200):
    """One decision from the local model. Returns text, reasoning, latency, token counts and per-token probabilities.

    Thinking budget: the model reasons for at most `think_budget` tokens; if it has not answered by then, its reasoning
    is closed and it is asked to continue straight to the answer (same conversation, "budget forcing")."""
    if not LOCAL_BASE:
        text, latency, model = chat(messages, max_tokens=max_tokens, temperature=temperature, timeout=timeout)
        return dict(text=text, reasoning=None, latency=latency, model=model, tokens=None, logprobs=None)
    t0 = time.monotonic()
    common = {'model': MODEL, 'temperature': temperature, 'top_p': 0.95, 'logprobs': True, 'top_logprobs': top_logprobs, 'stream': False}
    d = _post(dict(common, messages=messages, max_tokens=think_budget + 600), timeout)
    choice = d['choices'][0]
    msg = choice['message']
    if not (msg.get('content') or '').strip() and choice.get('finish_reason') == 'length':
        thought = (msg.get('reasoning_content') or msg.get('reasoning') or '').rstrip()
        # Qwen chat format (ChatML) written out, so the closed reasoning stays in the prompt; plain completion
        prompt = ''.join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        prompt += '<|im_start|>assistant\n<think>\n' + thought + '\n\n(Thinking budget reached; answering now.)\n</think>\n\n'
        raw = _post({'model': MODEL, 'prompt': prompt, 'max_tokens': 600, 'temperature': temperature, 'top_p': 0.95,
                     'logprobs': top_logprobs, 'stream': False}, timeout, path='/completions')
        rc = raw['choices'][0]
        lpr = rc.get('logprobs') or {}
        content = [dict(token=t, logprob=lp if lp is not None else 0.0,
                        top_logprobs=[dict(token=k, logprob=v) for k, v in sorted((alts or {}).items(), key=lambda kv: -kv[1])])
                   for t, lp, alts in zip(lpr.get('tokens') or [], lpr.get('token_logprobs') or [], lpr.get('top_logprobs') or [])]
        d2 = dict(raw, choices=[dict(message=dict(content=rc.get('text') or ''), finish_reason=rc.get('finish_reason'),
                                     logprobs=dict(content=content))])
        c2 = d2['choices'][0]
        u1, u2 = d.get('usage') or {}, d2.get('usage') or {}
        d = dict(d2, usage=dict(prompt_tokens=u1.get('prompt_tokens'), completion_tokens=(u1.get('completion_tokens') or 0) + (u2.get('completion_tokens') or 0),
                                completion_tokens_details=dict(reasoning_tokens=0), budget_forced=True, reasoning_tokens=u1.get('completion_tokens')))
        c2['message'] = dict(c2['message'], reasoning=thought + '\n\n[thinking budget reached; answer forced]',
                             content=(c2['message'].get('content') or c2['message'].get('reasoning') or ''))
        choice = c2
    choice = d['choices'][0] if 'choices' in d else choice
    msg = choice['message']
    text = msg.get('content') or ''
    reasoning = msg.get('reasoning_content') or msg.get('reasoning')
    if reasoning is None and '</think>' in text:          # server without a reasoning parser
        reasoning, text = text.split('</think>', 1)
        reasoning = reasoning.replace('<think>', '').strip()
    lp = (choice.get('logprobs') or {}).get('content') or []
    n_reason = (d.get('usage') or {}).get('completion_tokens_details', {}) or {}
    n_reason = n_reason.get('reasoning_tokens') or 0
    lp = lp[n_reason:] if n_reason and len(lp) > n_reason else lp      # probabilities of the answer, not of the thinking
    tokens = [dict(t=x['token'], p=round(math.exp(x['logprob']), 4),
                   alt=[dict(t=a['token'], p=round(math.exp(a['logprob']), 4)) for a in (x.get('top_logprobs') or [])])
              for x in lp]
    return dict(text=text, reasoning=reasoning, latency=time.monotonic() - t0, model=d.get('model', MODEL), usage=d.get('usage'),
                tokens=tokens, finish=choice.get('finish_reason'))


def image_part(jpeg_bytes):
    return {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(jpeg_bytes).decode()}}


def parse_json(text):
    t = text.strip()
    if t.startswith('```'):
        t = t.strip('`')
        t = t[t.find('{'):]
    a, b = t.find('{'), t.rfind('}')
    return json.loads(t[a:b + 1])
