import json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "Qwen/Qwen2.5-0.5B-Instruct"

def gen(model, tok, q):
    msgs = [{"role": "user", "content": q}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
    out = model.generate(ids, max_new_tokens=128, do_sample=False)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)

def main():
    tok = AutoTokenizer.from_pretrained(BASE)
    base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="auto")
    tuned = PeftModel.from_pretrained(
        AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="auto"),
        "./finetune/adapter")

    heldout = [json.loads(l) for l in open("./data/qa_heldout.jsonl", encoding="utf-8")]
    for r in heldout[:20]:
        print("Q:", r["q"])
        print("BASE :", gen(base, tok, r["q"]))
        print("TUNED:", gen(tuned, tok, r["q"]))
        print("GOLD :", r["a"], "\n")

if __name__ == "__main__":
    main()