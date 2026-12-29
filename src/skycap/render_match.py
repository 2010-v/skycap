"""Opt-in OpenAI text matching with vLLM 0.33.0. No model weights are loaded."""

import asyncio
import logging
import threading
from copy import deepcopy
from functools import lru_cache

import orjson

from skycap import hashing
from skycap.dialects.base import CallRequest
from skycap.graph import MessageGraph, Node

logger = logging.getLogger(__name__)
_renderer_lock = threading.Lock()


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


def _calls(message: dict) -> list | None:
    """Preserve call IDs a template can omit. Reject partial JSON before vLLM can repair it."""
    calls = []
    for call in message.get("tool_calls") or ():
        function = call.get("function", call)
        args = function.get("arguments")
        if isinstance(args, str):
            try:
                args = orjson.loads(args)
            except orjson.JSONDecodeError:
                return None
        calls.append((call.get("id"), call.get("type"), function.get("name"), args))
    return calls


def _compare(chat: CallRequest, depth: int, siblings: list[Node], key: hashing.MatchKey, model_path: str) -> int | None:
    """Render the replay once, then swap only the last message, newest candidate first."""
    prefix = chat.messages[: depth + 1]
    calls = _calls(prefix[-1])
    if calls is None:
        return None
    candidates = [node for node in siblings if key(node.message) == node.match_hash and _calls(node.message) == calls]
    if not candidates:
        return None
    thinking = (chat.body.get("chat_template_kwargs") or {}).get("enable_thinking", True)
    with _renderer_lock:  # lru_cache alone permits concurrent first loads.
        render = renderer(model_path)
    expected = render(prefix, chat.tools, enable_thinking=thinking)
    for node in candidates:
        prefix[-1] = node.message
        if render(prefix, chat.tools, enable_thinking=thinking) == expected:
            return node.id
    return None


async def replay_keys(graph: MessageGraph, chat: CallRequest, model_path: str) -> list[str]:
    """Resolve alternate assistant spellings to existing keys, leaving new messages untouched."""
    key = hashing.MatchKey.text(hashing.tools_hash(chat.tools), chat.model)
    matches = [key(message) for message in chat.messages]
    scope = hashing.digest([model_path, chat.dialect.value, chat.body.get("chat_template_kwargs")])
    parent = None
    for depth, match in enumerate(matches):
        child = graph.child(parent, match)
        if child is not None:
            parent = child
            continue
        if chat.messages[depth].get("role") != "assistant":
            break

        # The parent covers the canonical history. Scope aliases to the settings and prior rewrites.
        scope = hashing.digest([scope, depth, match])
        child = graph.child(parent, scope)
        if child is None:
            siblings = [
                graph.nodes[i]
                for i in reversed(graph.children(parent))
                if graph.nodes[i].role == "assistant" and graph.shadowed_by(i) is None
            ]
            if not siblings:
                break
            try:
                child = await asyncio.to_thread(_compare, chat, depth, siblings, key, model_path)
            except Exception as error:  # noqa: BLE001 - still capture replies if optional rendering fails
                logger.warning("Replay comparison failed (%s), using exact matching", type(error).__name__)
                break
            if child is None:
                break
            graph.alias(parent, scope, child)

        # Follow the newest sample even if it was added after the alias.
        matches[depth] = graph.nodes[child].match_hash
        parent = graph.child(parent, matches[depth])
    return matches
