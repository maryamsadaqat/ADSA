"""Checks that your language-model backend works (Groq, Hugging Face, Ollama or another service).

Run from the project folder:   python test_llm_connection.py
Which backend is used is set in the .env file:  LLM_BACKEND=groq | huggingface | ollama | openai
"""
from adsa import config
from adsa.llm import GroqChatClient, LLMError, extract_json, load_setting, load_token, make_client

backend = (load_setting("LLM_BACKEND", "groq") or "groq").lower()
print(f"1. Backend: {backend}")

try:
    if backend == "groq":
        key = load_setting("GROQ_API_KEY")
        if not key:
            print("   Key: NOT FOUND. Create a file named .env in the project folder with the line:  GROQ_API_KEY=gsk_your_key_here")
            raise SystemExit(1)
        print(f"   Key: found ({len(key)} characters, starts with 'gsk_': {key.startswith('gsk_')}).")
        client = GroqChatClient()
        available = client.list_models()
        print(f"   Models your key can use ({len(available)}): {', '.join(available)}")
        wanted = [client.model, *config.GROQ_FALLBACK_MODELS]
        usable = [m for m in dict.fromkeys(wanted) if m in available]
        if client.model not in available:
            if not usable:
                print(f"\n   '{client.model}' is not available to you, and neither are the usual alternatives.")
                print("   Pick any chat model from the list above and put  GROQ_MODEL=<name>  in .env")
                raise SystemExit(1)
            print(f"\n   NOTE: '{client.model}' is NOT available to your account.")
            print(f"   Put this line in .env:  GROQ_MODEL={usable[0]}")
            client.model = usable[0]
            print(f"   (using {client.model} for this test)")
    elif backend in ("huggingface", "hf"):
        token = load_token()
        if not token:
            print("   Token: NOT FOUND. Put  HF_TOKEN=hf_your_token_here  in a file named .env in the project folder.")
            raise SystemExit(1)
        print(f"   Token: found ({len(token)} characters, starts with 'hf_': {token.startswith('hf_')}).")
        client = make_client()
    else:
        client = make_client()

    print(f"2. Asking {client.model} a simple question ...")
    print("   Reply:", client.chat([{"role": "user", "content": "Reply with exactly one word: OK"}]).strip()[:200])

    print("3. Asking for JSON (the format the agent needs) ...")
    reply = client.chat([{"role": "user", "content":
                          'Reply with ONLY this JSON object, filled in: {"tool": "drop_duplicates", "params": {}}'}])
    print("   Parsed:", extract_json(reply))
    print("\nAll good. You can run:  python run_step3.py")
except LLMError as e:
    print("\nFAILED:", e)
    print("\nCommon reasons:")
    print(" - 401 / Unauthorized : the key is wrong, deleted, or has a stray space/quote in .env")
    print(" - 404 / 403          : model name not available to your account -> use the model list shown above")
    print(" - 429                : free-plan rate limit -> wait a few minutes and run again")
    print(" - cannot connect     : internet / firewall problem (or Ollama not running if LLM_BACKEND=ollama)")
    raise SystemExit(1)
except ValueError:
    print("\nThe model answered, but not with valid JSON. Run this script again; if it keeps failing tell me what it printed.")
    raise SystemExit(1)
