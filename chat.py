from unsloth import FastLanguageModel

# 1. load the weights
MODEL_DIR = "discord_clone_lora"
max_seq_length = 1024
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_DIR,
    max_seq_length=max_seq_length,
    dtype=None,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)

# 2. add blocked terms (you can add friend names to this list so it doesnt assume its one of your friends)
BLOCKED_NAMES = [
    # "friend1", "friend2",
]
blocked_terms = [
    "@friend", " @friend",
    "@everyone", " @everyone",
    "@here", " @here",
]
for name in BLOCKED_NAMES:
    blocked_terms.extend([name, f" {name}", name.capitalize(), f" {name.capitalize()}"])

bad_words = tokenizer(blocked_terms, add_special_tokens=False).input_ids

# stop generation at the first newline so replies stay a single line though you can change this
newline_id = tokenizer.encode("\n", add_special_tokens=False)[-1]
stop_ids = [tokenizer.eos_token_id, newline_id]

sys_prompt = (
    "You are a casual Discord user chatting 1-on-1 with someone whose name you "
    "do not know. Never repeat what they just said, never guess their name, and "
    "never say you are an AI. React naturally in ONE single, short, casual line."
)
chat_history = [{"role": "system", "content": sys_prompt}]

# 3. chat loop
print("\n--- discord clone ready!! Type 'quit' to exit ---\n")
while True:
    user_input = input("You: ")
    if user_input.strip().lower() in ["quit", "exit"]:
        break

    chat_history.append({"role": "user", "content": user_input})
    recent_history = [chat_history[0]] + chat_history[-4:]

    inputs = tokenizer.apply_chat_template(
        recent_history,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to("cuda")

    outputs = model.generate(
        input_ids=inputs,
        min_new_tokens=3,
        max_new_tokens=40,
        max_length=None,
        temperature=0.68,
        top_p=0.90,
        repetition_penalty=1.22,
        bad_words_ids=bad_words,
        do_sample=True,
        eos_token_id=stop_ids,
        pad_token_id=tokenizer.eos_token_id,
    )

    new_tokens = outputs[0][inputs.shape[-1] :]
    reply = tokenizer.decode(
        new_tokens,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()

    first_line = reply.split("\n")[0].strip()

    print(f"Clone: {first_line}\n")
    chat_history.append({"role": "assistant", "content": first_line})
