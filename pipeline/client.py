import os
from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types
from openai import OpenAI
from pipeline.config import MAX_TOKENS, MAX_TOKENS_REASONING, MODELS

load_dotenv()


def _call_openrouter(cfg: dict, prompt: dict, temperature: float) -> dict:
    """ Openrouter api call """
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
        max_retries=5,
    )

    is_reasoning = bool(cfg.get("reasoning", {}).get("enabled"))
    extra_body = {}
    if cfg.get("provider"):
        extra_body["provider"] = cfg["provider"]
    if cfg.get("reasoning"):
        # remove model's thinking from response
        extra_body["reasoning"] = {**cfg["reasoning"], "exclude": True}

    max_tokens = cfg.get("max_tokens", MAX_TOKENS_REASONING if is_reasoning else MAX_TOKENS)
    kwargs = dict(
        model=cfg["id"],
        messages=[
            {"role": "system", "content": prompt["system"]},
            {"role": "user", "content": prompt["user"]},
        ],
        max_tokens=max_tokens,
        extra_body=extra_body,
    )

    # remove temperature for reasoning models (not accepted)
    if is_reasoning:
        temperature = None
    else:
        kwargs["temperature"] = temperature

    resp = client.chat.completions.create(**kwargs)

    choice = resp.choices[0]
    text = (choice.message.content or "").strip()
    details = getattr(resp.usage, "completion_tokens_details", None)
    thinking_tokens = getattr(details, "reasoning_tokens", None) or 0
    if not text:
        raise ValueError(
            f"Empty response (finish_reason={choice.finish_reason}, thinking_tokens={thinking_tokens})"
        )

    return {
        "text": text,
        "provider": getattr(resp, "provider", None),
        "temperature": temperature,
        "input_tokens": resp.usage.prompt_tokens,
        "output_tokens": resp.usage.completion_tokens - thinking_tokens,
        "thinking_tokens": thinking_tokens,
        "finish_reason": choice.finish_reason,
    }


def _call_gemini(cfg: dict, prompt: dict) -> dict:
    """ Gemini api call """
    client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"],
        http_options=genai_types.HttpOptions(
            retry_options=genai_types.HttpRetryOptions(
                attempts=10,
                initial_delay=2.0,
                max_delay=60.0,
                http_status_codes=[408, 429, 500, 502, 503, 504],
            ),
            timeout=180 * 1000,
        ),
    )

    interaction = client.interactions.create(
        model=cfg["id"],
        system_instruction=prompt["system"],
        input=prompt["user"],
        generation_config={"thinking_level": cfg["thinking_level"]},
    )

    text = (interaction.output_text or "").strip()
    if not text:
        raise ValueError(f"Empty Gemini response (status={interaction.status})")

    usage = interaction.usage
    return {
        "text": text,
        "provider": "google",
        "temperature": None,
        "input_tokens": usage.total_input_tokens,
        "output_tokens": usage.total_output_tokens,
        "thinking_tokens": usage.total_thought_tokens,
        "finish_reason": interaction.status,
    }


def generate(model: str, prompt: dict, temperature: float) -> dict:
    """ LLM api call wrapper """
    cfg = MODELS[model]
    if cfg["backend"] == "openrouter":
        result = _call_openrouter(cfg, prompt, temperature)
    elif cfg["backend"] == "gemini":
        result = _call_gemini(cfg, prompt)
    return {"model": model, "model_id": cfg["id"], **result}