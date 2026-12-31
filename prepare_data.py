import glob
import json
import os
import re
import zipfile
import pandas as pd
import torch
from unsloth import FastLanguageModel

# ==========================================
# unzip thy package
# ==========================================
zips = glob.glob("*.zip")
if not zips:
    raise FileNotFoundError(
        "i didnt find a zip file :("
    )

ZIP_PATH = zips[0]
EXTRACT_DIR = "./discord_package"
print(f"yay i found it: {ZIP_PATH}")

if not os.path.exists(EXTRACT_DIR):
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        z.extractall(EXTRACT_DIR)

json_files = glob.glob(os.path.join(EXTRACT_DIR, "**", "messages.json"), recursive=True)
csv_files = glob.glob(os.path.join(EXTRACT_DIR, "**", "messages.csv"), recursive=True)
print(f"yay found {len(json_files)} json channels and {len(csv_files)} csv channels :D")

# ==========================================
# 2. clean thy messages
# ==========================================
BURST_WINDOW_SECONDS = 180
LOW_VALUE_REPLIES = {
    "lol", "lmao", "lmfao", "ok", "okay", "k", "kk", "gg", "ggs",
    "brb", "gtg", "fr", "frfr", "bruh", "bro", "yo", "hi", "hey",
    "yes", "no", "nah", "yeah", "yep", "nope", "idk", "idc",
    "ty", "thx", "np", "w", "l" "huss",
}


def clean_discord_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    if text.strip().startswith(("!", "/", ".", "?", "$", "-")):
        return ""
    # remove thy gifs
    text = re.sub(
        r"https?://(?:tenor\.com|giphy\.com|cdn\.discordapp\.com|media\.discordapp\.net)\S+",
        "",
        text,
    )
    text = re.sub(r"https?://\S+", "", text)
    # no mentions or emojis
    text = re.sub(r"<@!?\d+>", "@friend", text)
    text = re.sub(r"<@&\d+>", "@everyone", text)
    text = re.sub(r"<a?:([a-zA-Z0-9_]+):\d+>", r":\1:", text)
    text = re.sub(r"\s+", " ", text).strip()
    if text.lower() in LOW_VALUE_REPLIES:
        return ""
    return text


def extract_bursts_from_df(df: pd.DataFrame) -> list[str]:
    if "Timestamp" not in df.columns or "Contents" not in df.columns:
        return []
    df["dt"] = pd.to_datetime(df["Timestamp"], format="mixed", errors="coerce")
    df = df.dropna(subset=["dt", "Contents"]).sort_values("dt")

    blocks = []
    current_burst = []
    last_time = None
    for _, row in df.iterrows():
        cleaned = clean_discord_text(str(row["Contents"]))
        if not cleaned:
            continue
        ts = row["dt"]
        if last_time is not None and (ts - last_time).total_seconds() <= BURST_WINDOW_SECONDS:
            current_burst.append(cleaned)
        else:
            if current_burst:
                blocks.append("\n".join(current_burst))
            current_burst = [cleaned]
        last_time = ts
    if current_burst:
        blocks.append("\n".join(current_burst))
    return blocks


raw_count = 0
merged_blocks = []

for file_path in json_files:
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list) and data:
            raw_count += len(data)
            merged_blocks.extend(extract_bursts_from_df(pd.DataFrame(data)))
    except Exception:
        pass

for file_path in csv_files:
    try:
        df = pd.read_csv(file_path)
        raw_count += len(df)
        merged_blocks.extend(extract_bursts_from_df(df))
    except Exception:
        pass

merged_blocks = [b for b in merged_blocks if 6 <= len(b) <= 600]
print(f"Total raw messages found: {raw_count:,}")
print(f"Clean, merged training replies: {len(merged_blocks):,}")

# ==========================================
# 3. GENERATE SYNTHETIC PROMPTS ON GPU
# ==========================================
print("\nLoading Llama 3.2 3B to generate synthetic friend prompts...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Llama-3.2-3B-Instruct-bnb-4bit",
    max_seq_length=1024,
    dtype=None,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)
tokenizer.padding_side = "left"

sys_prompt = (
    "You are a casual Discord user chatting with friends. Never say you are "
    "an AI. Match the user's exact casual, punchy texting style, including "
    "sending short multi-line bursts separated by newlines."
)

BATCH_SIZE = 32
OUTPUT_FILE = "train.jsonl"

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for start in range(0, len(merged_blocks), BATCH_SIZE):
        batch = merged_blocks[start : start + BATCH_SIZE]
        prompts = []
        for reply in batch:
            msg = [
                {
                    "role": "system",
                    "content": (
                        "Write a single short, casual Discord message that a "
                        "friend would send right before receiving this reply. "
                        "Output ONLY the friend's message, nothing else."
                    ),
                },
                {"role": "user", "content": f"Reply:\n{reply}"},
            ]
            prompts.append(
                tokenizer.apply_chat_template(
                    msg, tokenize=False, add_generation_prompt=True
                )
            )

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to("cuda")

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=45,
                max_length=None,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        for idx, reply in enumerate(batch):
            new_toks = outputs[idx][inputs["input_ids"].shape[1] :]
            user_msg = (
                tokenizer.decode(
                    new_toks,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                .strip()
                .strip('"')
            )
            if not user_msg:
                user_msg = "yo whats up"

            record = {
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": reply},
                ]
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        if (start // BATCH_SIZE) % 10 == 0:
            print(
                f"i generated prompts for {min(start + BATCH_SIZE, len(merged_blocks)):,} / {len(merged_blocks):,} replies..."
            )

print(f"\nSaved {len(merged_blocks):,} pairs to {OUTPUT_FILE}!")
