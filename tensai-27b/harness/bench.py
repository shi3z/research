import json, sys, time, urllib.request, statistics
URL = "http://127.0.0.1:8600/v1/chat/completions"

def run(prompt, max_tokens, thinking):
    body = {"model": "m", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0.6, "top_p": 0.95,
            "chat_template_kwargs": {"enable_thinking": thinking}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    t = d.get("timings", {})
    return {"gen_tok": d["usage"]["completion_tokens"],
            "prompt_tok": d["usage"]["prompt_tokens"],
            "decode_tps": t.get("predicted_per_second"),
            "prefill_tps": t.get("prompt_per_second"),
            "wall": time.time() - t0}

PROMPTS = {
  "short": "日本の首都はどこですか？一言で答えてください。",
  "long_ctx": ("以下の文章を読んで要点を3つにまとめてください。\n" + "日本の四季は豊かで、春には桜が咲き、夏には花火大会が開かれ、秋には紅葉が山々を彩り、冬には雪景色が楽しめる。" * 150),
}

if __name__ == "__main__":
    # warm-up
    run("こんにちは", 32, False)
    results = {}
    for thinking in [False, True]:
        for name, p in PROMPTS.items():
            rows = []
            for i in range(3):
                r = run(p, 512, thinking)
                rows.append(r)
                print(f"think={thinking} {name} run{i}: gen={r['gen_tok']} prompt={r['prompt_tok']} decode={r['decode_tps']:.1f} tok/s prefill={r['prefill_tps']:.1f} tok/s wall={r['wall']:.1f}s", flush=True)
            key = f"think={thinking},{name}"
            results[key] = {
                "decode_tps_median": round(statistics.median(x["decode_tps"] for x in rows), 1),
                "prefill_tps_median": round(statistics.median(x["prefill_tps"] for x in rows), 1),
                "prompt_tok": rows[0]["prompt_tok"], "gen_tok": rows[0]["gen_tok"]}
    print(json.dumps(results, ensure_ascii=False, indent=1))
    json.dump(results, open("results/bench.json", "w"), ensure_ascii=False, indent=1)
