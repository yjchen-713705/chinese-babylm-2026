"""FULL dictionary structure facts (user criterion: selection not based on eval).
Include ALL chars (incl eval chars) from cjkvi+makemeahanzi+structure_sents, restricted
to v7 13k-vocab chars. Only hygiene: drop sentences that EXACTLY equal an eval test
sentence (good/bad). Keep all other facts (general dictionary knowledge)."""
import re, json, io
from transformers import BertTokenizerFast
HAN=re.compile(r"[㐀-鿿豈-﫿㇀-㇣⺀-⿕]")
OPS2={"⿰":("左边","右边"),"⿱":("上边","下边"),
      "⿴":("周围","内部"),"⿵":("周围","内部"),"⿶":("周围","内部"),
      "⿷":("周围","内部"),"⿸":("周围","内部"),"⿹":("周围","内部"),"⿺":("周围","内部")}
OPS3={"⿲":("左边","中间","右边"),"⿳":("上边","中间","下边")}
C2W={"⿰":("左边","右边"),"⿱":("上边","下边")}
tok=BertTokenizerFast.from_pretrained("runs/babydeberta_24m_hanzi_aug/tokenizer"); unk=tok.unk_token
inv=lambda c: len(tok.tokenize(c))==1 and tok.tokenize(c)!=[unk]
ev_full=set()
for l in open("evaluation_data/full_eval/hanzi_structure/hanzi_structure.jsonl",encoding="utf-8"):
    d=json.loads(l)
    for k in ("sentence_good","sentence_bad"): ev_full.add(d[k].strip())
def parse(ids):
    ids=ids.split("[")[0].strip()
    if not ids or (ids[0] not in OPS2 and ids[0] not in OPS3): return None
    op=ids[0]; rest=ids[1:]; n=2 if op in OPS2 else 3
    if len(rest)!=n or any(not HAN.match(c) for c in rest): return None
    return op,list(rest)
facts=set()
def emit(ch,ids):
    if not inv(ch): return
    pr=parse(ids)
    if not pr: return
    op,cs=pr
    if any(c==ch or not inv(c) for c in cs): return
    pos=OPS2.get(op) or OPS3.get(op)
    for p,c in zip(pos,cs): facts.add(f"{ch}字{p}的部分是{c}。")
    if op in C2W:
        pa,pb=C2W[op]; facts.add(f"{pa}是{cs[0]}，{pb}是{cs[1]}，这个字是{ch}。")
for l in open("makemeahanzi_dictionary.txt",encoding="utf-8"):
    d=json.loads(l); emit(d["character"], d.get("decomposition",""))
for l in open("cjkvi-ids.txt",encoding="utf-8"):
    if l.startswith("#"): continue
    p=l.rstrip("\n").split("\t")
    if len(p)>=3: emit(p[1],p[2])
for s in open("structure_sents.txt",encoding="utf-8"):
    s=s.strip()
    if s: facts.add(s if s.endswith("。") else s+"。")
# hygiene: drop exact eval sentences only
before=len(facts)
facts={f for f in facts if f not in ev_full}
w2c=sum(1 for f in facts if "的部分是" in f); c2w=sum(1 for f in facts if "这个字是" in f)
io.open("structure_facts_strict.txt","w",encoding="utf-8").write("\n".join(sorted(facts)))
print(f"FULL facts: {len(facts)} (w2c {w2c} + c2w {c2w}) | dropped exact-eval-sentence: {before-len(facts)}")
