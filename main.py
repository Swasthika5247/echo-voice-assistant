from app.voice.speech_to_text import listen
from app.voice.text_to_speech import speak
from app.core.chatbot import get_response


def start_echo():

    print("=" * 40)
    print("             ECHO")
    print("       Offline Voice Assistant")
    print("=" * 40)

    print("\nEcho is ready!")

    while True:

        command = input(
            "\nPress Enter to speak or type 'exit' to quit: "
        ).strip().lower()

        if command == "exit":
            print("Echo: Goodbye!")
            break

        try:

            user_input = listen()

            if not user_input:
                continue

            response = get_response(user_input)

            print(f"\nEcho: {response}")

            speak(response)

        except Exception as error:
            print(f"\nError: {error}")


if __name__ == "__main__":
    start_echo()