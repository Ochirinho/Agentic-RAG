import json
import re
import time

from src.agent.graph import run_agent

CITE = re.compile(r"[Ии]сточник[:\s\*]*[`\*\s]*([\w\-\.]+\.md)")

def main():
    qs = json.load(open("data/eval_questions.json", encoding="utf-8"))
    cited = 0
    correct_src = 0

    for i, item in enumerate(qs, 1):
        if i > 1:
            time.sleep(20)
        t0 = time.time()
        try:
            answer = run_agent(item["q"])
        except Exception as e:
            answer = f"[ОШИБКА] {type(e).__name__}: {e}"
        dt = time.time() - t0

        sources = {s.strip() for s in CITE.findall(answer)}
        has_cite = bool(sources)
        right = item["expected_source"] in sources
        cited += has_cite
        correct_src += right

        print(f"\n{'='*70}")
        print(f"[{i}/{len(qs)}] {item['q']}")
        print(f"ожидался: {item['expected_source']} | процитировано: {sources or '—'} | {dt:.1f}с")
        print(f"{'-'*70}")
        print(answer[:600])

    n = len(qs)
    print(f"\n{'='*70}")
    print(f"с цитатами:        {cited}/{n} = {cited/n:.0%}")
    print(f"верный источник:   {correct_src}/{n} = {correct_src/n:.0%}")


if __name__ == "__main__":
    main()
