import json, glob
from openai import OpenAI    # тем же «большим» мозгом генерируем обучающие пары
from src.ingest.chunk import split_text
from src.config import settings

client = OpenAI(api_key=settings.openai_api_key)

def gen_qa(chunk: str) -> list[dict]:
    prompt = (f"На основе текста придумай 2 пары вопрос-ответ на русском. "
              f"Ответ строго из текста. JSON-список [{{'q':...,'a':...}}].\n\nТЕКСТ:\n{chunk}")
    out = client.chat.completions.create(
        model="gpt-4o-mini", temperature=0.3,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    return json.loads(out.choices[0].message.content).get("pairs", [])

def build():
    rows = []
    for path in glob.glob("./data/corpus/*.md"):
        text = open(path, encoding="utf-8").read()
        for chunk in split_text(text, 700, 100)[:5]:   # ограничь, чтобы было ~200-300 пар
            for qa in gen_qa(chunk):
                rows.append(qa)
    with open("./data/qa.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("pairs:", len(rows))

if __name__ == "__main__":
    build()