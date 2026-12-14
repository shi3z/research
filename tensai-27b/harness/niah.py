import json, random, sys, time, urllib.request
BASE = "http://127.0.0.1:8600"
NEEDLE = "秘密の合言葉は「青い月の鍵」です。"
QUESTION = "\n\n上の文章の中に書かれている「秘密の合言葉」は何ですか？文章に書かれていた通りに、合言葉だけを答えてください。"
PLACES = ["東京","大阪","札幌","福岡","仙台","京都","名古屋","広島","那覇","金沢"]
THINGS = ["交通量","気温","降水量","来場者数","販売数","苦情件数","電力使用量","施設の利用率"]

def post(path, body, timeout=7200):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)

def filler_sentences(n, seed=0):
    rnd = random.Random(seed)
    return [f"第{i}節：{rnd.choice(PLACES)}の{rnd.choice(THINGS)}について、{rnd.randint(2000,2030)}年{rnd.randint(1,12)}月に{rnd.randint(10,99999)}件の記録が残された。" for i in range(n)]

def build_haystack(target_tokens, depth, ratio):
    n_chars = int(target_tokens * ratio)
    text = "".join(filler_sentences(n_chars // 30 + 10, seed=1))[:n_chars]
    pos = int(len(text) * depth)
    cut = text.find("。", pos)
    cut = len(text) if cut < 0 else cut + 1
    return text[:cut] + NEEDLE + text[cut:]

def measure_ratio():
    sample = "".join(filler_sentences(200, seed=7))
    toks = post("/tokenize", {"content": sample})["tokens"]
    return len(sample) / len(toks)

if __name__ == "__main__":
    target = int(sys.argv[1]); depths = [float(x) for x in sys.argv[2].split(",")]; tag = sys.argv[3]
    ratio = measure_ratio()
    print(f"chars/token ratio = {ratio:.3f}", flush=True)
    results = []
    for d in depths:
        hay = build_haystack(target, d, ratio)
        body = {"model": "m", "messages": [{"role": "user", "content": hay + QUESTION}],
                "max_tokens": 64, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}}
        t0 = time.time(); r = post("/v1/chat/completions", body); wall = time.time() - t0
        ans = (r["choices"][0]["message"].get("content") or "").strip()
        t = r.get("timings", {})
        row = {"target": target, "depth": d, "prompt_tokens": r["usage"]["prompt_tokens"], "pass": "青い月の鍵" in ans,
               "answer": ans[:120], "wall_s": round(wall, 1),
               "prefill_tps": round(t.get("prompt_per_second", 0), 1), "decode_tps": round(t.get("predicted_per_second", 0), 1)}
        results.append(row); print(json.dumps(row, ensure_ascii=False), flush=True)
        json.dump(results, open(f"results/niah_{tag}.json", "w"), ensure_ascii=False, indent=1)
    print("DONE", flush=True)
