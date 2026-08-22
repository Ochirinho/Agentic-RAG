import torch, json
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

BASE = "Qwen/Qwen2.5-0.5B-Instruct"

def load_data(tok):
    rows = [json.loads(l) for l in open("./data/qa.jsonl", encoding="utf-8")]
    def to_text(r):
        msgs = [{"role": "user", "content": r["q"]},
                {"role": "assistant", "content": r["a"]}]
        return {"text": tok.apply_chat_template(msgs, tokenize=False)}
    return Dataset.from_list([to_text(r) for r in rows])

def main():
    tok = AutoTokenizer.from_pretrained(BASE)
    tok.pad_token = tok.pad_token or tok.eos_token

    # QLoRA: базовую модель грузим в 4-битах (NF4), адаптеры — в 16
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb,
                                                 device_map="auto")

    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )

    cfg = SFTConfig(
        output_dir="./finetune/out",
        num_train_epochs=4,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,     # эффективный батч = 8
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        bf16=True,
        logging_steps=10,
        seed=42,                            # воспроизводимость
        dataset_text_field="text",
        max_seq_length=1024,
    )

    trainer = SFTTrainer(model=model, args=cfg, peft_config=lora,
                         train_dataset=load_data(tok), processing_class=tok)
    trainer.train()
    trainer.save_model("./finetune/adapter")   # сохраняется ТОЛЬКО адаптер (~МБ)

if __name__ == "__main__":
    main()