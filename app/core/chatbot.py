
import ollama

MODEL = "qwen2:7b"

messages = [
    {
        "role": "system",
        "content": (
            "You are Echo, a helpful offline AI voice assistant. "
            "Give clear, natural and concise responses. "
            "You are speaking to the user, so avoid unnecessarily "
            "long answers."
        )
    }
]


def get_response(user_input):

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

        messages.append({
            "role": "assistant",
            "content": assistant_reply
        })

        return assistant_reply

    except Exception as error:
        messages.pop()

        print(f"Chatbot error: {error}")
        return "I'm having trouble generating a response."
