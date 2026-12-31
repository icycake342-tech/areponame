from unsloth import FastLanguageModel
from datasets import load_dataset
import torch
from trl import SFTConfig, SFTTrainer

# 1. load 4 bit llama
max_seq_length = 1024
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Llama-3.2-3B-Instruct-bnb-4bit",
    max_seq_length=max_seq_length,
    dtype=None,
    load_in_4bit=True,
)

# 2. the lora adpaters
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)

# 3. load thy dataset
dataset = load_dataset("json", data_files="train.jsonl", split="train")


def format_chat(examples):
    texts = [
        tokenizer.apply_chat_template(
            convo, tokenize=False, add_generation_prompt=False
        )
        for convo in examples["messages"]
    ]
    return {"text": texts}


dataset = dataset.map(format_chat, batched=True)
print(f"Loaded {len(dataset):,} Discord conversations!")

# 4. fine tune for 2 epoches
trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=dataset,
    args=SFTConfig(
        dataset_text_field="text",
        max_length=max_seq_length,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_train_epochs=2,
        learning_rate=2e-4,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=50,
        optim="adamw_8bit",
        output_dir="discord_clone_checkpoints",
    ),
)

print("starting fine-tuning...")
trainer.train()

# 5. save the weights
OUTPUT_MODEL_DIR = "discord_clone_lora"
model.save_pretrained(OUTPUT_MODEL_DIR)
tokenizer.save_pretrained(OUTPUT_MODEL_DIR)
print(f"training complete!1 saved weights to {OUTPUT_MODEL_DIR}/")
