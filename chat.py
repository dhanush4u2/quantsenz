# chat.py
# Run your compressed model from cmd like a normal chat
# Usage: python chat.py

from llama_cpp import Llama
import time, os, sys

MODELS = {
    "1": ("Base F16",    r"D:\GIT\quantsenz\models\tinyllama-base.gguf"),
    "2": ("Uniform Q4",  r"D:\GIT\quantsenz\models\tinyllama-q4.gguf"),
    "3": ("Adaptive",    r"D:\GIT\quantsenz\models\tinyllama-adaptive.gguf"),
}

print("\n=== QuantSense Chat ===")
print("Which model?")
for k,(name,path) in MODELS.items():
    exists = os.path.exists(path)
    size   = f"{os.path.getsize(path)/1e6:.0f}MB" if exists else "not found"
    print(f"  {k}. {name} ({size})")

choice = input("\nChoice [3]: ").strip() or "3"
name, path = MODELS.get(choice, MODELS["3"])

if not os.path.exists(path):
    print(f"File not found: {path}")
    sys.exit(1)

print(f"\nLoading {name}...")
llm = Llama(
    model_path = path,
    n_ctx      = 2048,
    verbose    = False,
)
print(f"Ready. Type your message. Type 'quit' to exit.\n")
print("─" * 50)

history = []

while True:
    try:
        prompt = input("You: ").strip()
    except (KeyboardInterrupt, EOFError):
        print("\nBye.")
        break

    if not prompt:
        continue
    if prompt.lower() in ("quit","exit","q"):
        print("Bye.")
        break

    # Build context with history
    context = ""
    for turn in history[-4:]:  # keep last 4 turns
        context += f"User: {turn['user']}\nAssistant: {turn['bot']}\n"
    context += f"User: {prompt}\nAssistant:"

    start  = time.time()
    result = llm(
        context,
        max_tokens  = 300,
        stop        = ["User:", "Human:", "\n\n"],
        temperature = 0.7,
        top_p       = 0.9,
    )
    elapsed = time.time() - start

    response = result["choices"][0]["text"].strip()
    toks     = result["usage"]["completion_tokens"]
    speed    = round(toks / elapsed, 1)

    print(f"AI:  {response}")
    print(f"     [{speed} tok/s — {toks} tokens]\n")

    history.append({"user": prompt, "bot": response})
