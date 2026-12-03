
import os
import time
import logging

from dotenv import load_dotenv
from openai import (
    OpenAI,
    APIError,
    APIStatusError,
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    InternalServerError,
)


load_dotenv()

logger = logging.getLogger(__name__)


class LLMClient:

    def __init__(self):
        api_key = os.getenv("DEEPSEEK_API_KEY")
        base_url = os.getenv("DEEPSEEK_BASE_URL")
        self.model = os.getenv("DEEPSEEK_MODEL")

        if not api_key:
            raise ValueError("DEEPSEEK_API_KEY is missing.")

        if not self.model:
            raise ValueError("DEEPSEEK_MODEL is missing.")

        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=60.0,
        )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_retries: int = 2,
        max_response_chars: int = 12000,
    ) -> str | None:

        for attempt in range(max_retries + 1):

            try:
                logger.info(
                    "Sending LLM request. Attempt %s/%s",
                    attempt + 1,
                    max_retries + 1,
                )

                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": system_prompt,
                        },
                        {
                            "role": "user",
                            "content": user_prompt,
                        },
                    ],
                    extra_body={
                        "thinking": {
                            "type": "disabled"
                        }
                    },
                )

                content = response.choices[0].message.content

                if not content or not content.strip():
                    logger.warning("LLM returned an empty response.")

                    if attempt < max_retries:
                        time.sleep(2 ** attempt)
                        continue

                    return None

                if len(content) > max_response_chars:
                    logger.warning(
                        "LLM response is too long: %s characters. Maximum: %s.",
                        len(content),
                        max_response_chars,
                    )
                    return None

                logger.info("LLM request completed successfully.")

                return content

            except APIError as error:

                retryable = isinstance(
                    error,
                    (
                        APIConnectionError,
                        APITimeoutError,
                        RateLimitError,
                        InternalServerError,
                    ),
                )

                if isinstance(error, APIStatusError):
                    retryable = (
                        error.status_code in (408, 409, 429)
                        or error.status_code >= 500
                    )

                if retryable and attempt < max_retries:
                    delay = 2 ** attempt

                    logger.warning(
                        "Temporary API error: %s. "
                        "Retrying in %s seconds.",
                        error,
                        delay,
                    )

                    time.sleep(delay)
                    continue

                logger.error(
                    "LLM API request failed: %s",
                    error,
                )

                return None

        return None
