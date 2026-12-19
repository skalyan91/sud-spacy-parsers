#!/usr/bin/env python
"""Prove build_ko_silver.py's filters fire. Builds a synthetic text file, runs the builder, asserts the report.
    MECAB_PATH=... .venv/bin/python distill/ko/test_ko_silver.py [SCRATCH_DIR]"""
import json, pathlib, subprocess, sys, tempfile
from spacy.tokens import DocBin
from spacy.vocab import Vocab

root = pathlib.Path(__file__).resolve().parents[2]
scratch = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp())
scratch.mkdir(parents=True, exist_ok=True)
gold_dev = next(iter(DocBin().from_disk(root / "corpus_ko_eojeol/ko_gsd-sud-test.relabeled_ext.spacy").get_docs(Vocab())))
leak = list(gold_dev.sents)[0].text                      # a real gold TEST sentence
good = [f"오늘 {i}번째 손님이 조용히 가게 앞에서 오랫동안 기다렸다." for i in range(10)]
good = ["철수는 어제 도서관에서 새 책을 빌려서 집에서 읽었다.", "영희는 아침마다 공원에서 강아지와 함께 천천히 산책한다.",
        "그 회사는 작년에 새로운 제품을 시장에 내놓았다.", "비가 오는 날에는 사람들이 우산을 쓰고 걸어간다.",
        "학생들은 선생님의 설명을 주의 깊게 듣고 공책에 적었다.", "아버지는 주말마다 마당의 나무에 물을 주신다.",
        "시장에는 신선한 과일과 채소가 가득 쌓여 있었다.", "동생은 친구에게 빌린 만화책을 밤늦게까지 읽었다.",
        "위원회는 다음 달에 새 규정을 발표하기로 결정했다.", "할머니께서 직접 만드신 김치가 가장 맛있다."]
bad = {
  "gold_overlap": leak,
  "duplicate": good[0],
  "chars": "이 문장에는 이모지가 있다 😀 그래서 버려진다.",
  "url": "자세한 내용은 http://example.com 에서 확인할 수 있다.",
  "unbalanced": "그는 (잠시 망설이다가 문을 열었다.",
  "length": " ".join(["아주"] * 60) + " 길다.",
  "script_mix": "Machine learning algorithms outperform baselines 어제 오늘.",
}
lines = good + list(bad.values())
# a whole 10-sentence window of one-word fragments: individually plausible, jointly outside the gold window profile
lines += [w + " 좋다." for w in ["예", "아니", "정말", "그래", "음", "글쎄", "물론", "맞다", "싫다", "뭐"]]
(scratch / "t.txt").write_text("\n".join(lines) + "\n", encoding="utf8")
out = scratch / "o.spacy"
r = subprocess.run([sys.executable, str(root / "distill/ko/build_ko_silver.py"), "--out", str(out), "--sources", "",
                    "--text", str(scratch / "t.txt")], cwd=root, capture_output=True, text=True)
print(r.stdout[-1500:])
assert r.returncode == 0, r.stderr[-2000:]
rep = json.load(open(str(out) + ".report.json"))
for k, v in sorted(rep.items()): print(k, v)
need = {"drop_gold_overlap": 1, "drop_duplicate": 1, "drop_chars": 2, "drop_unbalanced": 1}   # url + emoji both fall under `chars`
for k, v in need.items():
    assert rep.get(f"t.txt:{k}", 0) >= v, (k, rep)
assert rep.get("t.txt:drop_length", 0) >= 1, rep
assert rep.get("t.txt:drop_window", 0) >= 10, rep        # the fragment window
assert rep.get("t.txt:drop_script_mix", 0) >= 1, rep
n = len(list(DocBin().from_disk(out).get_docs(Vocab())))
print("docs written:", n); assert n >= 1
print("ALL FILTERS FIRED")
