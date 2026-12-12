"""Common helpers shared by Anvil Code tool implementations."""
from __future__ import annotations


class PermissionDeniedText(str):
    """An error text that means: the user or the policy did not allow this action."""


class UserRefusedText(PermissionDeniedText):
    """The person at the screen answered no to this request. The turn ends and waits for them."""


RETRY_INSTRUCTION = (
    "<instruction>이 도구 호출이 실패했습니다. 오류 내용을 읽고 호출을 바로잡으세요: 경로, 인자, "
    "검색어를 고치거나 더 알맞은 도구를 쓰세요. 같은 호출을 그대로 반복하지 마세요.</instruction>"
)
DENIED_INSTRUCTION = (
    "<instruction>이 동작은 허용되지 않았습니다. 같은 동작을 다른 명령이나 다른 도구로 우회해서 "
    "시도하지 마세요. 이 동작 없이 진행할 수 있으면 그렇게 하고, 꼭 필요하면 무엇이 왜 필요한지 "
    "사용자에게 설명하고 지시를 기다리세요.</instruction>"
)


REFUSED_INSTRUCTION = (
    "<instruction>사용자가 이 요청을 직접 거부했습니다. 이번 차례는 여기서 끝나고 사용자의 다음 지시를 "
    "기다립니다. 거부된 동작을 다시 시도하거나 다른 방법으로 우회하지 마세요.</instruction>"
)


def waits_for_user(result: object) -> bool:
    """True for a tool result that says the person refused, so nothing more may happen until they speak."""
    return isinstance(result, str) and result.rstrip().endswith(REFUSED_INSTRUCTION)


def tool_error(message: str) -> str:
    if isinstance(message, UserRefusedText):
        instruction = REFUSED_INSTRUCTION
    elif isinstance(message, PermissionDeniedText):
        instruction = DENIED_INSTRUCTION
    else:
        instruction = RETRY_INSTRUCTION
    return f"<tool_error>\n{message}\n</tool_error>\n{instruction}"


def tool_success(message: str) -> str:
    return message
