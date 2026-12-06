# -*- coding: utf-8 -*-
"""
S3 상위 판정 — SmolVLM2 (llama-server)
  pair : 주인·반출자 크롭을 나란히 붙인 한 장으로 "같은 옷인가?"를 1회 묻는다 (Yes/No, 스키마 강제) — 기본
  attr : 사람마다 옷 속성 JSON을 뽑고 비교는 코드로 한다 (사람당 2장 → 호출 4회)
얼굴은 묻지 않는다. 옷만 비교하도록 지시한다.

서버 (odai, 터미널 1):
  M=~/vlm_lab/models/smolvlm2
  ~/llama.cpp/build/bin/llama-server -m $M/SmolVLM2-2.2B-Instruct-Q4_K_M.gguf \
     --mmproj $M/mmproj-SmolVLM2-2.2B-Instruct-Q8_0.gguf -ngl 99 -fa on -c 4096 --parallel 1 --port 8090

  python3 vlm.py ask a.jpg               # 속성 1회 추출 (시간 포함)
  python3 vlm.py compare owner.jpg taker.jpg
"""
import argparse, base64, json, sys, time, urllib.error, urllib.request

import cv2
import numpy as np

COLORS = ['black', 'white', 'gray', 'red', 'orange', 'yellow', 'green', 'blue', 'navy', 'purple', 'pink', 'brown', 'beige']
FIELDS = {
    'top_color': COLORS,
    'top_type': ['t-shirt', 'shirt', 'hoodie', 'sweater', 'jacket', 'coat', 'vest', 'other'],
    'sleeve': ['long', 'short', 'none'],
    'top_pattern': ['plain', 'striped', 'checked', 'logo_or_text', 'other'],
    'bottom_color': COLORS,
    'bottom_type': ['long_pants', 'shorts', 'skirt', 'other'],
    'bag': ['yes', 'no'],
    'hat': ['yes', 'no'],
}
# 서로 헷갈리기 쉬운 색 (다르다고 해도 약한 근거)
NEAR = [{'black', 'navy'}, {'black', 'gray'}, {'white', 'gray'}, {'white', 'beige'}, {'beige', 'brown'},
        {'red', 'pink'}, {'red', 'orange'}, {'blue', 'navy'}, {'purple', 'navy'}, {'yellow', 'beige'}]
STRONG = ['top_type', 'sleeve', 'top_pattern', 'bottom_type', 'bag', 'hat']

PROMPT = ('Look at the clothing of the single person in this image. Do not describe the face.\n'
          'Fill every field with one allowed value.\n'
          'top_color: main color of the upper garment. top_type: kind of upper garment. sleeve: sleeve length.\n'
          'top_pattern: plain, striped, checked, logo_or_text (printed letters/logo), or other.\n'
          'bottom_color, bottom_type: lower garment. bag: carrying a bag or backpack. hat: wearing a hat or cap.\n'
          'Return JSON only.')


def schema():
    return {'type': 'object', 'properties': {k: {'type': 'string', 'enum': v} for k, v in FIELDS.items()},
            'required': list(FIELDS.keys())}


class VLM:
    def __init__(self, url='http://127.0.0.1:8090', max_tokens=96, use_schema=True, crop_long=384, timeout=120):
        self.url, self.max_tokens, self.use_schema, self.crop_long, self.timeout = url, max_tokens, use_schema, crop_long, timeout
        self.n_calls, self.total_s, self.log = 0, 0.0, []
        self.schema_mode = 'json_schema'          # 서버가 거부하면 json_object → none 순서로 낮춘다

    def ok(self):
        try:
            with urllib.request.urlopen(f'{self.url}/health', timeout=3) as r:
                return r.status == 200
        except Exception:  # noqa
            return False

    def _body(self, b64, prompt):
        body = {'messages': [{'role': 'user', 'content': [
                    {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + b64}},
                    {'type': 'text', 'text': prompt}]}],
                'max_tokens': self.max_tokens, 'temperature': 0.0, 'cache_prompt': False}
        if self.use_schema and self.schema_mode == 'json_schema':
            body['response_format'] = {'type': 'json_schema', 'json_schema': {'name': 'clothes', 'schema': schema()}}
        elif self.use_schema and self.schema_mode == 'json_object':
            body['response_format'] = {'type': 'json_object', 'schema': schema()}
        return body

    def _post(self, body):
        req = urllib.request.Request(f'{self.url}/v1/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def attributes(self, img_bgr, prompt=PROMPT):
        """사람 크롭 1장 → (attrs dict | None, info)"""
        img = enhance_crop(img_bgr)
        if self.crop_long and max(img.shape[:2]) > self.crop_long:
            s = self.crop_long / max(img.shape[:2])
            img = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
        b64 = base64.b64encode(cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()).decode()
        t0 = time.time()
        d, err = None, None
        for _ in range(3):
            try:
                d = self._post(self._body(b64, prompt))
                break
            except urllib.error.HTTPError as e:
                err = e.read().decode(errors='ignore')[:300]
                if self.use_schema and self.schema_mode == 'json_schema':
                    self.schema_mode = 'json_object'; continue
                if self.use_schema and self.schema_mode == 'json_object':
                    self.schema_mode = 'none'; continue
                break
            except Exception as e:  # noqa
                err = str(e); break
        wall = time.time() - t0
        self.n_calls += 1
        self.total_s += wall
        info = {'wall_s': round(wall, 3), 'schema_mode': self.schema_mode if self.use_schema else 'off', 'error': err}
        if d is None:
            self.log.append(info)
            return None, info
        txt = (d['choices'][0].get('message', {}).get('content') or '').strip()
        tm = d.get('timings', {})
        info.update({'raw': txt[:400], 'prompt_n': tm.get('prompt_n'), 'prompt_ms': tm.get('prompt_ms'),
                     'gen_n': tm.get('predicted_n'), 'gen_ms': tm.get('predicted_ms')})
        attrs = parse(txt)
        info['valid'] = attrs is not None
        self.log.append(info)
        return attrs, info


PAIR_PROMPT = ('This image has two photos side by side: person A on the left and person B on the right.\n'
               'Compare only their clothes: top color, print or logo, pattern, garment type, sleeves, bag, hat.\n'
               'Ignore pose, lighting, viewing direction (front or back) and the background.\n'
               'Are A and B wearing the same clothes? Answer yes or no.')


def enhance_crop(img, target=100):
    """어두운 크롭(역광·저노출) 밝히기: 밝기(L)만 감마로 올리고 색(a,b)은 그대로 둔다.
    (어두운 픽셀의 색을 함께 키우면 압축 잡음이 가짜 색으로 보임) 밝은 크롭은 그대로 → 어떤 촬영 조건에서도 안전"""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    med = float(np.median(lab[..., 0]))
    if med >= 0.7 * target:
        return img
    g = np.log(target / 255.0) / np.log(max(med, 8.0) / 255.0)          # 중앙값 → target 이 되는 감마
    g = float(np.clip(g, 0.45, 1.0))
    lut = np.clip(((np.arange(256) / 255.0) ** g) * 255.0, 0, 255).astype(np.uint8)
    lab[..., 0] = cv2.LUT(lab[..., 0], lut)
    lab[..., 0] = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(4, 4)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def side_by_side(a, b, h=336):
    def fit(x):
        return cv2.resize(x, (max(1, int(x.shape[1] * h / x.shape[0])), h), interpolation=cv2.INTER_AREA)
    a, b = fit(a), fit(b)
    gap = np.full((h, 16, 3), 255, np.uint8)
    return np.hstack([a, gap, b])


def _same_clothes(self, a_bgr, b_bgr, timeout=8.0):
    """두 사람 크롭 → ('yes'|'no'|None, info). 형식 오류는 1회만 다시 묻는다 (무제한 재시도 금지)"""
    img = side_by_side(enhance_crop(a_bgr), enhance_crop(b_bgr))
    b64 = base64.b64encode(cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()).decode()
    body = {'messages': [{'role': 'user', 'content': [
                {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + b64}},
                {'type': 'text', 'text': PAIR_PROMPT}]}],
            'max_tokens': 8, 'temperature': 0.0, 'cache_prompt': False}
    if self.use_schema:
        body['response_format'] = {'type': 'json_schema', 'json_schema': {'name': 'same', 'schema': {
            'type': 'object', 'properties': {'same_clothes': {'type': 'string', 'enum': ['yes', 'no']}},
            'required': ['same_clothes']}}}
        body['max_tokens'] = 24
    info = {'retries': 0}
    old = self.timeout
    self.timeout = timeout
    try:
        for attempt in range(2):
            t0 = time.time()
            try:
                d = self._post(body)
            except Exception as e:  # noqa  (timeout 포함)
                info.update(error=str(e)[:200], wall_s=round(time.time() - t0, 3))
                return None, info
            txt = (d['choices'][0].get('message', {}).get('content') or '').strip()
            info.update(raw=txt[:120], wall_s=round(time.time() - t0, 3), gen_n=d.get('timings', {}).get('predicted_n'))
            low = txt.lower()
            ans = 'yes' if '"yes"' in low or low.startswith('yes') else ('no' if '"no"' in low or low.startswith('no') else None)
            if ans:
                self.n_calls += 1
                return ans, info
            info['retries'] = attempt + 1
        return None, info
    finally:
        self.timeout = old


VLM.same_clothes = _same_clothes


# ---------------------------------------------------------------- v6: '같은 옷' 확률 (logprob)
# v5 보드 실측: pair 질의가 dev 9클립 모두 "no" → 같은 옷인 주인 복귀(c001·c008)도 THEFT (답 쏠림).
# 그래서 글자 답 대신 첫 답 토큰의 yes/no 확률을 받아 연속값으로 쓰고, 기준값은 dev 클립으로 보정한다 (calib_vlm.py).
YES = ('yes',)
NO = ('no',)


def _tok(s):
    return str(s or '').replace('▁', ' ').replace('Ġ', ' ').strip().lower().strip('.,!"\'')


def _first_yes_no(d):
    """서버 응답 → (p_yes | None, 방식). OpenAI 형식(logprobs.content[].top_logprobs)과 llama.cpp 형식(completion_probabilities) 모두 읽는다.
    답의 앞쪽 몇 토큰 중 yes/no 후보가 처음 나오는 위치의 확률만 쓴다."""
    import math
    ch = d.get('choices', [{}])[0]
    seqs = []
    for pos in ((ch.get('logprobs') or {}).get('content') or []):
        cand = [(x.get('token'), math.exp(x['logprob'])) for x in (pos.get('top_logprobs') or []) if x.get('logprob') is not None]
        if not cand and pos.get('logprob') is not None:
            cand = [(pos.get('token'), math.exp(pos['logprob']))]
        seqs.append(cand)
    if not seqs:
        for pos in (d.get('completion_probabilities') or ch.get('completion_probabilities') or []):
            arr = pos.get('top_probs') or pos.get('probs') or []
            seqs.append([(x.get('token', x.get('tok_str')), x.get('prob', 0.0)) for x in arr])
    for cand in seqs:
        py = sum(p for t, p in cand if _tok(t) in YES)
        pn = sum(p for t, p in cand if _tok(t) in NO)
        if py + pn > 0:
            return py / (py + pn), 'logprobs'
    txt = _tok((ch.get('message') or {}).get('content'))
    if txt.startswith('yes'):
        return None, 'text_yes'
    if txt.startswith('no'):
        return None, 'text_no'
    return None, 'none'


DIFF_PROMPT = ('This image has two photos side by side: person A on the left and person B on the right.\n'
               'Compare only their clothes: top color, print or logo, pattern, garment type, sleeves, bag, hat.\n'
               'Ignore pose, lighting, viewing direction (front or back) and the background.\n'
               'Are A and B wearing different clothes? Answer yes or no.')
# 'same' = "같은 옷인가" (yes = 같음) / 'diff' = "다른 옷인가" (yes = 다름 → 1-p로 뒤집음).
# 두 질문을 평균하면 모델이 질문과 상관없이 한쪽 답(예: 항상 no)으로 쏠리는 성분이 서로 상쇄된다.
PAIR_PROMPTS = {'same': (PAIR_PROMPT, False), 'diff': (DIFF_PROMPT, True)}


def _yes_prob(self, a_bgr, b_bgr, timeout=8.0, prompt='same'):
    """두 사람 크롭(왼쪽 A, 오른쪽 B) → (P(같은 옷) | None, info). prompt='diff'이면 '다른 옷' 확률을 뒤집어 같은 뜻으로 돌려준다.
    서버가 확률을 주지 않으면 글자 답을 info['how']에 남긴다."""
    text, invert = PAIR_PROMPTS[prompt]
    img = side_by_side(enhance_crop(a_bgr), enhance_crop(b_bgr))
    b64 = base64.b64encode(cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()).decode()
    body = {'messages': [{'role': 'user', 'content': [
                {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + b64}},
                {'type': 'text', 'text': text}]}],
            'max_tokens': 3, 'temperature': 0.0, 'cache_prompt': False,
            'logprobs': True, 'top_logprobs': 20, 'n_probs': 20}
    t0 = time.time()
    old = self.timeout
    self.timeout = timeout
    try:
        d = self._post(body)
    except Exception as e:  # noqa  (timeout 포함)
        return None, {'error': str(e)[:200], 'wall_s': round(time.time() - t0, 3)}
    finally:
        self.timeout = old
    p, how = _first_yes_no(d)
    txt = ((d.get('choices', [{}])[0].get('message') or {}).get('content') or '').strip()
    self.n_calls += 1
    info = {'p_yes': None if p is None else round(p, 4), 'how': how, 'raw': txt[:40], 'wall_s': round(time.time() - t0, 3)}
    if p is not None and invert:
        p = 1.0 - p
    return p, info


VLM.yes_prob = _yes_prob


def parse(txt):
    """JSON 파싱 + 허용 값 검사. 허용 값이 아닌 필드는 None (형식이 깨지면 전체 None)."""
    if not txt:
        return None
    s, e = txt.find('{'), txt.rfind('}')
    if s < 0 or e <= s:
        return None
    try:
        d = json.loads(txt[s:e + 1])
    except Exception:  # noqa
        return None
    out = {}
    for k, allowed in FIELDS.items():
        v = str(d.get(k, '')).strip().lower().replace(' ', '_') if d.get(k) is not None else ''
        if k in ('top_type',) and v == 'tshirt':
            v = 't-shirt'
        if k == 'bottom_type' and v in ('pants', 'jeans', 'trousers'):
            v = 'long_pants'
        if k in ('bag', 'hat') and v in ('true', 'false'):
            v = 'yes' if v == 'true' else 'no'
        out[k] = v if v in allowed else None
    return out if any(v is not None for v in out.values()) else None


def merge_views(views):
    """같은 사람의 여러 장 결과 → 필드별 (값, 일관성). 장마다 다르게 답한 필드는 믿지 않는다."""
    res = {}
    for k in FIELDS:
        vals = [v[k] for v in views if v and v.get(k)]
        if not vals:
            res[k] = (None, False)
            continue
        top = max(set(vals), key=vals.count)
        res[k] = (top, vals.count(top) == len(vals))
    return res


def compare(owner_views, taker_views):
    """속성 비교 → ('THEFT'|'OWNER'|'UNKNOWN', 근거)"""
    o, t = merge_views(owner_views), merge_views(taker_views)
    strong, weak, same, unusable = [], [], [], []
    for k in FIELDS:
        (ov, oc), (tv, _) = o[k], t[k]
        if ov is None or tv is None or not oc:
            unusable.append(k); continue
        if ov == tv:
            same.append(k)
        elif k.endswith('color') and {ov, tv} in NEAR:
            weak.append(f'{k}:{ov}/{tv}')
        elif k in STRONG or k.endswith('color'):
            strong.append(f'{k}:{ov}/{tv}')
    why = {'strong': strong, 'weak': weak, 'same': same, 'unusable': unusable}
    if len(unusable) > len(FIELDS) // 2:
        return 'UNKNOWN', why
    if strong:
        return 'THEFT', why
    if weak:
        return 'UNKNOWN', why
    return 'OWNER', why


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['ask', 'compare'])
    ap.add_argument('images', nargs='+')
    ap.add_argument('--url', default='http://127.0.0.1:8090')
    ap.add_argument('--no-schema', action='store_true')
    ap.add_argument('--max-tokens', type=int, default=96)
    a = ap.parse_args()
    v = VLM(a.url, a.max_tokens, not a.no_schema)
    if not v.ok():
        sys.exit(f'[오류] llama-server({a.url})에 연결할 수 없습니다. 위 docstring의 서버 명령으로 먼저 띄우세요.')
    if a.cmd == 'ask':
        for p in a.images:
            attrs, info = v.attributes(cv2.imread(p))
            print(p, json.dumps(attrs, ensure_ascii=False), json.dumps(info, ensure_ascii=False))
    else:
        o, _ = v.attributes(cv2.imread(a.images[0]))
        t, _ = v.attributes(cv2.imread(a.images[1]))
        print(json.dumps({'owner': o, 'taker': t, 'verdict': compare([o], [t])}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()


ATTR_QUESTIONS = {   # 부위 속성 질문 (12/03 보드 측정 때와 같은 문장 — 바꾸면 기준값을 다시 재야 함)
    'scarf': ('upper', "Look at this person's neck and shoulders. Is the person wearing a scarf, muffler or shawl? Answer only yes or no."),
    'sleeve': ('full', "Look at this person's arms. Are the sleeves rolled up or short so that the forearms are bare skin? Answer only yes or no."),
    'bag': ('full', 'Is this person carrying a bag, backpack or wearing a bag strap? Answer only yes or no.'),
    'print': ('upper', "Look at this person's upper-body clothing. Does it have a logo, text, a print, stripes, a check pattern, contrasting color panels or trim, or a differently colored shirt or collar showing? Answer only yes or no."),
}


COLLAGE_TEXT = {   # v6.7: 한 사람의 크롭 여러 장을 이어 붙인 이미지용 질문 (attr_collage) — 보드 측정으로 기준 확인
    'scarf': "These photos show the same person from different angles. Look at the neck and shoulders. Is the person wearing a scarf, muffler or shawl? Answer only yes or no.",
    'sleeve': "These photos show the same person from different angles. Look at the arms. Are the sleeves rolled up or short so that the forearms are bare skin? Answer only yes or no.",
    'bag': "These photos show the same person from different angles. Is this person carrying a bag, backpack or wearing a bag strap? Answer only yes or no.",
    'print': "These photos show the same person from different angles. Look at the upper-body clothing. Does it have a logo, text, a print, stripes, a check pattern, contrasting color panels or trim, or a differently colored shirt or collar showing? Answer only yes or no.",
}


def collage(ims, h=224, gap=8):
    """같은 사람 크롭 여러 장 → 한 장 (2~3장은 가로 한 줄, 4장은 2×2). 흰 틈으로 구분"""
    ims = [cv2.resize(x, (max(1, int(x.shape[1] * h / max(1, x.shape[0]))), h), interpolation=cv2.INTER_AREA) for x in ims if x is not None and x.size]
    rows = [ims] if len(ims) <= 3 else [ims[:2], ims[2:4]]
    out_rows = []
    for r in rows:
        parts_ = []
        for i, x in enumerate(r):
            if i:
                parts_.append(np.full((h, gap, 3), 255, np.uint8))
            parts_.append(x)
        out_rows.append(np.hstack(parts_))
    w = max(x.shape[1] for x in out_rows)
    out_rows = [np.hstack([x, np.full((h, w - x.shape[1], 3), 255, np.uint8)]) if x.shape[1] < w else x for x in out_rows]
    res = out_rows[0]
    for x in out_rows[1:]:
        res = np.vstack([res, np.full((gap, w, 3), 255, np.uint8), x])
    return res


def _ask_yes(vlm, img, text, timeout=10.0):
    im = enhance_crop(img)
    h, w = im.shape[:2]
    s = 336 / max(h, w)
    if s < 1:
        im = cv2.resize(im, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    b64 = base64.b64encode(cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()).decode()
    body = {'messages': [{'role': 'user', 'content': [
        {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + b64}},
        {'type': 'text', 'text': text}]}],
        'max_tokens': 3, 'temperature': 0.0, 'cache_prompt': False, 'logprobs': True, 'top_logprobs': 20, 'n_probs': 20}
    old = vlm.timeout
    vlm.timeout = timeout
    try:
        d = vlm._post(body)
    except Exception as e:  # noqa
        return None, {'error': str(e)[:80]}
    finally:
        vlm.timeout = old
    p, how = _first_yes_no(d)
    return (None if p is None else float(p)), {'how': how}


VLM.ask_yes = _ask_yes
