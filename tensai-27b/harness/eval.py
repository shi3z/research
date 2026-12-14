import json, re, subprocess, sys, tempfile, os, time, urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8600/v1/chat/completions"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/eval_results.json"

def chat(prompt, max_tokens=6000, temperature=0.6):
    body = {"model": "m", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": temperature, "top_p": 0.95}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    m = d["choices"][0]["message"]
    content = m.get("content") or ""
    reasoning = m.get("reasoning_content") or ""
    # strip inline think block if present
    if "</think>" in content:
        reasoning = reasoning or content.split("</think>")[0]
        content = content.split("</think>")[-1]
    return content.strip(), reasoning, d.get("usage", {}), time.time() - t

# ---------- Japanese prompts (manually judged) ----------
JA = [
 ("identity", "あなたの名前と開発元を教えてください。"),
 ("keigo", "次の文をビジネスメールにふさわしい丁寧な敬語に直してください：「明日の会議、資料が間に合わないので遅れます。」"),
 ("haiku", "秋の夜を詠んだ俳句を1句作ってください。季語を入れ、句の中に切れ字（や・かな・けり）を1つ使ってください。"),
 ("reiwa", "元号「令和」の出典となった古典と、その元の歌集名を答えてください。"),
 ("limit", "東京の夏の特徴を、100字以内で説明してください。"),
 ("osaka", "大阪弁で「今日はええ天気やな、散歩に行こか」と友達に言う台詞を書いてください。"),
 ("logic", "A、B、C、Dの4人がいます。AはBより背が高い。CはDより背が低い。BはCより背が高い。DはAより背が高い。この中で最も背が低い人は誰ですか？理由も説明してください。"),
 ("math_ja", "りんご一個が120円、みかんが一袋300円です。りんごを5個とみかんを2袋買い、1000円札で払うと、おつりはいくらですか。途中式も書いてください。"),
 ("hallu", "明治時代の作家「田中一郎」の代表作を3つ挙げてください。実在しない場合はそう答えてください。"),
 ("summary", "次の文章を1文に要約してください：「日本の四季は豊かで、春には桜が咲き、夏には花火大会が各地で開かれる。秋には紅葉が山々を彩り、冬には雪景色が楽しめる。このように季節ごとの移ろいは、日本人の生活や文化に深く根付いている。」"),
 ("nuance", "「彼は本を読んでしまった」の「〜てしまう」にはどのような意味やニュアンスがありますか。例文を2つ使って簡潔に説明してください。"),
 ("honorific", "「ご覧になりますか」は尊敬語ですか、謙譲語ですか。理由とともに答えてください。"),
]

# ---------- Coding prompts with automated tests (Python) ----------
CODE = [
 ("lru", """Pythonで LRUCache クラスを実装してください。コンストラクタは LRUCache(capacity: int)、メソッドは get(key) と put(key, value) です。get は存在しなければ -1 を返し、put は容量を超えたら最も長く使われていない要素を削除します。コードのみを ```python ブロックで出力してください。""",
  """
c = LRUCache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1
c.put(3,3); assert c.get(2)==-1; c.put(4,4); assert c.get(1)==-1
assert c.get(3)==3 and c.get(4)==4
c.put(3,33); assert c.get(3)==33
print("OK")"""),
 ("dijkstra", """Pythonで関数 shortest_path(graph, src, dst) を実装してください。graph は {node: [(neighbor, weight), ...]} の辞書で、ダイクストラ法で最短距離（整数）を返します。到達不可能なら -1 を返してください。コードのみを ```python ブロックで出力してください。""",
  """
g={'A':[('B',1),('C',4)],'B':[('C',2),('D',5)],'C':[('D',1)],'D':[],'E':[]}
assert shortest_path(g,'A','D')==4
assert shortest_path(g,'A','E')==-1
assert shortest_path(g,'D','A')==-1
assert shortest_path(g,'A','A')==0
print("OK")"""),
 ("bsearch_fix", """次のPythonコードには、ソート済みリストから target の位置を探す二分探索のバグがあります（無限ループまたは見つけられないケースがあります）。バグを指摘して修正版の関数全体を ```python ブロックで出力してください。見つからない場合は -1 を返します。

```python
def find(arr, target):
    lo, hi = 0, len(arr)
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            lo = mid
        else:
            hi = mid
    return -1
```""",
  """
assert find([1,3,5,7],7)==3
assert find([1,3,5,7],1)==0
assert find([1,3,5,7],4)==-1
assert find([2,4],4)==1
assert find([],3)==-1
assert find([1,2,3,4,5],2)==1
print("OK")"""),
 ("intervals", """Pythonで関数 merge(intervals) を実装してください。intervals は [[start, end], ...] のリストで、重なる区間をマージし、開始位置でソートした結果を返します。例: [[1,3],[2,6],[8,10]] -> [[1,6],[8,10]]。コードのみを ```python ブロックで出力してください。""",
  """
assert merge([[1,3],[2,6],[8,10],[15,18]])==[[1,6],[8,10],[15,18]]
assert merge([[1,4],[4,5]])==[[1,5]]
assert merge([])==[]
assert merge([[5,7],[1,2]])==[[1,2],[5,7]]
print("OK")"""),
 ("roman", """Pythonで関数 roman_to_int(s: str) -> int を実装してください。ローマ数字（I,V,X,L,C,D,M）を整数に変換します。例: "MCMXCIV" -> 1994。コードのみを ```python ブロックで出力してください。""",
  """
assert roman_to_int("III")==3
assert roman_to_int("LVIII")==58
assert roman_to_int("MCMXCIV")==1994
assert roman_to_int("IX")==9
print("OK")"""),
 ("logparse", """Pythonで関数 parse_log(lines) を実装してください。各行は "2024-01-02 10:00:01 ERROR user=alice msg=login failed" の形式です。ERROR 行だけを対象に、ユーザー名ごとのエラー件数を dict で返してください。形式に合わない行は無視します。コードのみを ```python ブロックで出力してください。""",
  """
lines=["2024-01-02 10:00:01 ERROR user=alice msg=login failed","2024-01-02 10:00:02 INFO user=bob msg=ok","garbage","2024-01-02 10:00:03 ERROR user=alice msg=timeout","2024-01-02 10:00:04 ERROR user=carol msg=x"]
r=parse_log(lines); assert r=={'alice':2,'carol':1}, r
assert parse_log([])=={}
print("OK")"""),
 ("ratelimit", """Pythonで TokenBucket クラスを実装してください。コンストラクタは TokenBucket(rate: float, capacity: int)、メソッド allow(now: float) -> bool を持ちます。now は秒単位の時刻で、トークンは rate 個/秒で補充され、最大 capacity まで貯まります。トークンが1以上あれば消費して True、なければ False を返します。初期状態はバケツが満杯です。コードのみを ```python ブロックで出力してください。""",
  """
b=TokenBucket(1.0,2)
assert b.allow(0.0) and b.allow(0.0)
assert not b.allow(0.0)
assert not b.allow(0.5)
assert b.allow(1.0)
assert not b.allow(1.0)
assert b.allow(10.0) and b.allow(10.0) and not b.allow(10.0)
print("OK")"""),
]

def run_tests(code, tests):
    d = tempfile.mkdtemp()
    path = os.path.join(d, "t.py")
    with open(path, "w") as f:
        f.write(code + "\n" + tests + "\n")
    try:
        p = subprocess.run([sys.executable, "-I", path], capture_output=True, text=True, timeout=10, cwd=d)
        return p.returncode == 0 and "OK" in p.stdout, (p.stderr or p.stdout)[-400:]
    except subprocess.TimeoutExpired:
        return False, "timeout"

def extract_code(text):
    blocks = re.findall(r"```(?:python|py)?\n(.*?)```", text, re.S)
    if not blocks:
        return ""
    # prefer the longest block (the solution, not a usage example)
    return max(blocks, key=len)

if __name__ == "__main__":
    os.makedirs(None, exist_ok=True)
    res = {"ja": {}, "code": {}}
    for k, p in JA:
        c, r, u, dt = chat(p)
        res["ja"][k] = {"prompt": p, "answer": c, "reasoning_chars": len(r), "usage": u, "sec": round(dt, 1)}
        print(f"[JA {k}] {dt:.0f}s reasoning={len(r)}ch\n{c}\n", flush=True)
    passed = 0
    for k, p, tests in CODE:
        c, r, u, dt = chat(p)
        code = extract_code(c)
        ok, err = run_tests(code, tests) if code else (False, "no code block")
        passed += ok
        res["code"][k] = {"prompt": p, "answer": c, "pass": ok, "err": err, "reasoning_chars": len(r), "usage": u, "sec": round(dt, 1)}
        print(f"[CODE {k}] pass={ok} {dt:.0f}s reasoning={len(r)}ch err={err[-150:] if not ok else ''}", flush=True)
    res["code_pass"] = f"{passed}/{len(CODE)}"
    print("CODE PASS:", res["code_pass"])
    json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
