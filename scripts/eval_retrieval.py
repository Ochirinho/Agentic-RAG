import json
from src.retrieval.search import semantic_search

def main(k: int = 5):
    qs = json.load(open("data/eval_questions.json", encoding="utf-8"))
    hit = 0
    for item in qs:
        hits = semantic_search(item["q"], k=k)
        sources = [h["source"] for h in hits]
        ok = item["expected_source"] in sources
        hit += ok
        print(f"{'OK ' if ok else 'MISS'} | {item['q'][:50]:50} | top-1={sources[0]} score={hits[0]['score']:.3f}")
    print(f"\nrecall@{k} = {hit}/{len(qs)} = {hit/len(qs):.0%}")

if __name__ == "__main__":
    main()