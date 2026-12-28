"""Writes what misaki makes of some texts, for the tests.

Usage: PYTHONPATH=<misaki checkout> python generate.py <texts, one a line> <out.json>

golden.json was made from texts.txt with misaki at commit
fba1236595f2d2bf21d414ba6e57d25256afada3, spaCy 3.8 and en_core_web_sm 3.7.1, the version on
Hugging Face (spacy/en_core_web_sm).
"""
import json
import sys

from misaki import en

g2p = en.G2P(trf=False, british=False)
network = g2p.fallback
tokenize = g2p.tokenize
record = {}


def fallback(token):
    ps, rating = network(token)
    record["guesses"][token.text] = ps
    return ps, rating


def recording_tokenize(text, tokens, features):
    out = tokenize(text, tokens, features)
    record["words"] = [[t.text, t.tag, bool(t.whitespace)] for t in out]
    return out


g2p.fallback = fallback
g2p.tokenize = recording_tokenize

out = []
for line in open(sys.argv[1]):
    text = " ".join(line.split())
    if not text:
        continue
    record = {"text": text, "guesses": {}}
    try:
        _, tokens = g2p(text)
    except Exception as e:
        print("misaki failed:", repr(text), repr(e), file=sys.stderr)
        continue
    record["tokens"] = [[t.text, t.phonemes] for t in tokens]
    out.append(record)
with open(sys.argv[2], "w") as f:
    f.write("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n]\n")
