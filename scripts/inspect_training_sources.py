import json
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "data/raw/training_sources"
for relative in ["perltqa/Dataset/en_v2/perltmem_en_v2.json", "perltqa/Dataset/en_v2/perltqa_en_v2.json",
                 "locomo/data/locomo10.json", "qmsum/data/ALL/jsonl/train.jsonl"]:
    path = root / relative
    if not path.exists():
        continue
    text = path.read_text(encoding="utf-8-sig")
    data = json.loads(text) if not relative.endswith(".jsonl") else [json.loads(line) for line in text.splitlines()]
    first = data[0] if isinstance(data, list) else next(iter(data.values()))
    print(relative, type(data).__name__, "count=", len(data), "keys=", list(data)[:10] if isinstance(data, dict) else "list")
    print("first item type", type(first).__name__, "keys", list(first)[:20] if isinstance(first, dict) else "")
    print(json.dumps(first, ensure_ascii=True)[:2500])

memory_path = root / "perltqa/Dataset/en_v2/perltmem_en_v2.json"
qa_path = root / "perltqa/Dataset/en_v2/perltqa_en_v2.json"
if qa_path.exists():
    mem = json.loads(memory_path.read_text(encoding="utf-8"))
    qa = json.loads(qa_path.read_text(encoding="utf-8"))
    for owner, categories in next(iter(qa[0].items())),:
        print("PERSON", owner, "QA CATEGORIES", [(k, type(v).__name__, len(v)) for k, v in categories.items()])
        for category, items in categories.items():
            print("CATEGORY", category, "QA", json.dumps(items[0], ensure_ascii=True)[:2000])
        person = mem[owner]
        for kind, content in person.items():
            print("MEMORY TYPE", kind, type(content).__name__, "count", len(content))
            if isinstance(content, dict):
                print("KEYS", list(content)[:8])
                first_value = next(iter(content.values()))
                print("VALUE", json.dumps(first_value, ensure_ascii=True)[:1200])
            elif isinstance(content, list):
                print("VALUE", json.dumps(content[0], ensure_ascii=True)[:1200])
