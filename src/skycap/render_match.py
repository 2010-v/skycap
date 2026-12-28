"""Opt-in OpenAI text matching with vLLM 0.33.0. No model weights are loaded."""

from copy import deepcopy
from functools import lru_cache


@lru_cache(maxsize=1)
def renderer(model_path: str):
    from transformers import AutoTokenizer
    from vllm.config import ModelConfig
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.renderers.chat_utils.chat_message import parse_chat_messages
    from vllm.renderers.hf import resolve_chat_template_content_format, safe_apply_chat_template

    config = ModelConfig(model=model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)

    def render(messages, tools, *, enable_thinking):
        # vLLM mutates message dictionaries. Keep the capture intact.
        data = ChatCompletionRequest._normalize_messages_before({"messages": deepcopy(messages)})
        fmt = resolve_chat_template_content_format(
            chat_template=None, tools=tools, given_format="auto", tokenizer=tokenizer, model_config=config
        )
        conversation, _, _ = parse_chat_messages(data["messages"], config, content_format=fmt)
        return safe_apply_chat_template(
            config,
            tokenizer,
            conversation,
            tokenize=False,
            tools=tools,
            enable_thinking=enable_thinking,
            add_generation_prompt=False,
        )

    return render
