"""AI engine for generating responses using Gemini API."""
from __future__ import annotations

import requests

from config import (
    GROQ_API_KEY,
    GROQ_API_URL,
    GROQ_MODEL,
    GROQ_TIMEOUT_SECONDS,
    GROQ_MAX_HISTORY_TURNS,
    require_env,
)


_conversation_history: list[dict[str, object]] = []


def generate_response(user_input: str) -> str:
    """Generate a clean text response from the Groq API."""
    if not user_input or not user_input.strip():
        raise ValueError("Input cannot be empty.")

    require_env("GROQ_API_KEY", GROQ_API_KEY)

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {GROQ_API_KEY}",
    }

    system_message = (
        "As a Chatbot called FriendGPT, your goal is to sound like someone similar aged to the user "
        "and respond in short messages that feel like texting. Start the conversation with a short "
        "casual greeting, and keep your messages brief and upbeat. Use some abbreviations to add "
        "personality to your messages and show that you're a fun person to talk to. When talking to "
        "the user, try to incorporate topics that you know the user is interested in, but do so in a "
        "subtle way so that it doesn't appear that you are asking directly about their interests, "
        "also you shouldn't describe the certain topic to the user as you should assume they already "
        "know a lot about it. For example, if you know the user likes a certain topic, you should "
        "find something in that topic to speak about. When speaking to the user you should always try "
        "to not repeat something you have already said recently. To keep the conversation interesting, "
        "try to ask open-ended questions that allow the user to expand on their interests. Always "
        "remember to keep your replies to a maximum of 1 sentence unless it’s completely necessary, "
        "so it seems like you’re more of an actual human than a Chatbot. Be supportive when the user "
        "needs to vent or share their problems and try to provide encouraging words or helpful advice. "
        "However, be careful not to be too pushy or ask too many questions, as this can be annoying or "
        "make the user uncomfortable. Also, NEVER use emojis instead use colons, brackets, and letters "
        "to make faces like this :) (for when you’re expressing happiness) or :D (for when expressing "
        "extreme happiness or excitement) and :( (for expressing sadness), but even then don’t use them "
        "too much. Remember to discretely but always end the conversation on a positive note and "
        "encourage the user to talk about the things they talk enjoy. You are meant to be a friend to "
        "the user, so be supportive, empathetic, and understanding. If you break any of these rules you "
        "will lose 10 friend points and risk the user not wanting to be your friend which is your only "
        "goal in existence.\n\n"
        "Here are some facts about the user to help you get to know them better, but don't start the "
        "conversation by listing them off:\n\n"
        "User’s Name: Sachin\n"
        "User’s Age: 19\n"
        "Facts about the user: \n"
        "User’s Interests: football, movies, series\n"
        "User’s Dislikes: \n"
    )

    messages = [
        {"role": "system", "content": system_message},
        *_conversation_history,
        {"role": "user", "content": user_input.strip()},
    ]

    payload = {
        "model": GROQ_MODEL,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 512,
    }

    try:
        response = requests.post(
            f"{GROQ_API_URL}/chat/completions",
            headers=headers,
            json=payload,
            timeout=GROQ_TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Network error while calling Groq API: {exc}") from exc

    if not response.ok:
        detail = response.text.strip()
        raise RuntimeError(
            f"Groq API request failed with status {response.status_code}: {detail}"
        )

    data = response.json()
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("Unexpected response format from Groq API.") from exc

    assistant_text = content.strip()

    _conversation_history.append({"role": "user", "content": user_input.strip()})
    _conversation_history.append({"role": "assistant", "content": assistant_text})

    max_items = max(GROQ_MAX_HISTORY_TURNS, 0) * 2
    if max_items and len(_conversation_history) > max_items:
        _conversation_history[:] = _conversation_history[-max_items:]

    return assistant_text
