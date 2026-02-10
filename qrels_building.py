import json
from pathlib import Path


json_path = "/dataset/dev/dev-context-zh-question-zh.json"
qrels_path = "D:/PycharmProjects/group5/dev_qrels/dev-qrel-context-zh-question-zh.txt"

Path(qrels_path).parent.mkdir(parents=True, exist_ok=True)

with open(json_path, "r", encoding="utf-8") as f:
    obj = json.load(f)

lines = []
data = obj["data"]

for tidx, article in enumerate(data):
    for pidx, para in enumerate(article["paragraphs"]):
        doc_id = f"doc-{tidx}-{pidx}"
        for qa in para["qas"]:
            qid = qa["id"]
            rel = 1
            lines.append(f"{qid} 0 {doc_id} {rel}")

with open(qrels_path, "w", encoding="utf-8") as out:
    out.write("\n".join(lines) + "\n")