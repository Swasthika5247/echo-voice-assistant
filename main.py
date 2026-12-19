
import ollama

MODEL = "qwen2:7b"

messages = [
    {
        "role": "system",
        "content": "You are Echo, a helpful local AI voice assistant. "
                   "Be friendly, clear, and concise."
    }
]

def start_echo():

    print("_" * 60)
    print("          ECHO VOICE ASSISTANT")
    print("_" * 60)

    print("\nEcho is ready! Type 'exit' to quit.\n")

    while True:

        user_input = input("You: ").strip()

        if not user_input:
            continue

        if user_input.lower() in ["exit", "quit"]:
            print("\nEcho: Goodbye!")
            break

        messages.append({
            "role": "user",
            "content": user_input
        })

        try:

            response = ollama.chat(
                model=MODEL,
                messages=messages
            )

            assistant_reply = response.message.content

            print(f"\nEcho: {assistant_reply}\n")

            messages.append({
                "role": "assistant",
                "content": assistant_reply
            })

        except Exception as error:

            print(f"\nError: {error}\n")
            messages.pop()


if __name__ == "__main__":
    start_echo()
