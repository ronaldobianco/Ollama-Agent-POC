import os
from datetime import datetime

from pydantic_ai import Agent
from pydantic_ai.models.ollama import OllamaModel
from pydantic_ai.providers.ollama import OllamaProvider

model = OllamaModel(
    model_name="qwen3.5:9b-mlx",
    provider=OllamaProvider(base_url="http://localhost:11434/v1"),
)

NOTES_FILE = "notes.txt"


def get_current_time() -> str:
    """Get the current time"""
    return datetime.now().strftime("%A, %B %d, %Y %H:%M:%S")


def calculate(expression: str) -> float:
    """Calculate the result of an expression"""
    if not set(expression) <= set("0123456789.+-*/"):
        raise ValueError("Invalid expression")

    try:
        return float(eval(expression))
    except Exception as e:
        raise ValueError(
            f"Error calculating expression: {e} from expression: {expression}"
        )


def save_note(note: str) -> str:
    """Save a note to the notes file"""
    with open(NOTES_FILE, "a", encoding="utf-8") as f:
        f.write(f"{get_current_time()} - {note}\n")
    return f"Note saved: {note} at {get_current_time()}"


def read_notes() -> str:
    """Read the notes from the notes file"""
    if not os.path.exists(NOTES_FILE):
        return "No notes found"
    with open(NOTES_FILE, "r", encoding="utf-8") as f:
        return f.read()


agent = Agent(
    model=model,
    tools=[calculate, save_note, read_notes],
    instructions="You are a helpful assistant that can calculate, save, and read notes. You are also able to help with tasks such as writing a note, reading a note, and calculating a mathematical expression.",
)


def main():
    print("Local agent ready! Type 'exit' to quit.")
    history = []
    while True:
        user_input = input("You: ")
        if user_input.strip().lower() in ["exit", "quit", "bye"]:
            break
        response = agent.run_sync(user_input, message_history=history)
        history = response.all_messages()
        print(f"Agent: {response.output}")


if __name__ == "__main__":
    main()
