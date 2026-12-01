"""List available models for Gemini and Groq using API keys from .env."""

import os
from dotenv import load_dotenv
from google import genai
from groq import Groq

# Load environment variables from .env without printing them
load_dotenv()


def list_gemini_models() -> None:
    """Fetch and print available Gemini model names."""
    print("GEMINI MODELS")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY is missing in .env")
        return

    try:
        client = genai.Client(api_key=api_key)
        for model in client.models.list():
            print(model.name)
    except Exception as exc:
        print(f"Error listing Gemini models: {exc}")


def list_groq_models() -> None:
    """Fetch and print available Groq model IDs."""
    print("GROQ MODELS")
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        print("Error: GROQ_API_KEY is missing in .env")
        return

    try:
        client = Groq(api_key=api_key)
        response = client.models.list()
        for model in response.data:
            print(model.id)
    except Exception as exc:
        print(f"Error listing Groq models: {exc}")


if __name__ == "__main__":
    list_gemini_models()
    print()
    list_groq_models()
