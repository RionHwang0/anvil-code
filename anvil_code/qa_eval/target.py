"""Ask the service under test and pull the answer and contexts out of its reply."""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from anvil_code.qa_eval.dataset import parse_contexts, parse_names

ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class TargetError(Exception):
    pass


def load_target(path: str | Path) -> dict:
    source = Path(path)
    if not source.is_file():
        raise TargetError(f"대상 서비스 설정 파일을 찾을 수 없습니다: {source}")
    try:
        config = json.loads(source.read_text(encoding="utf-8-sig"))
    except ValueError as error:
        raise TargetError(f"{source.name}이 올바른 JSON이 아닙니다: {error}") from error
    return check_target(config)


def check_target(config: object) -> dict:
    if not isinstance(config, dict):
        raise TargetError("대상 서비스 설정은 JSON 객체여야 합니다.")
    kind = config.get("type", "http")
    if kind not in ("http", "openai", "command"):
        raise TargetError("type은 http, openai, command 중 하나여야 합니다.")
    if kind == "http" and not config.get("url"):
        raise TargetError("http 대상에는 url이 필요합니다.")
    if kind == "openai" and not (config.get("baseUrl") and config.get("model")):
        raise TargetError("openai 대상에는 baseUrl과 model이 필요합니다.")
    if kind == "command" and not config.get("command"):
        raise TargetError("command 대상에는 command가 필요합니다.")
    return config


def fill(template: object, question: str) -> object:
    """Put the question and environment values into a request template."""
    if isinstance(template, str):
        text = ENV_RE.sub(lambda match: os.environ.get(match.group(1), ""), template)
        return text.replace("{question}", question)
    if isinstance(template, dict):
        return {key: fill(value, question) for key, value in template.items()}
    if isinstance(template, list):
        return [fill(value, question) for value in template]
    return template


def extract(data: object, path: str) -> object:
    """Follow a path such as ``data.sources[*].text`` through parsed JSON."""
    current = [data]
    many = False
    for token in filter(None, path.split(".")):
        match = re.fullmatch(r"([^\[\]]*)(?:\[(\*|-?\d+)\])?", token)
        if not match:
            raise TargetError(f"경로를 읽을 수 없습니다: {path}")
        name, index = match.group(1), match.group(2)
        following = []
        for item in current:
            if name:
                item = item.get(name) if isinstance(item, dict) else None
            if item is None:
                continue
            if index is None:
                following.append(item)
            elif index == "*":
                many = True
                following.extend(item if isinstance(item, list) else [item])
            elif isinstance(item, list) and -len(item) <= int(index) < len(item):
                following.append(item[int(index)])
        current = following
    if many:
        return current
    return current[0] if current else None


DELTA_PATHS = ("choices[0].delta.content", "delta", "token", "text", "content", "answer")


LOCAL_HOSTS = ("localhost", "127.", "::1", "0.0.0.0", "10.", "192.168.") + tuple(f"172.{n}." for n in range(16, 32))


def direct(url: str, config: dict | None = None) -> bool:
    """True when the address is asked without the proxy of the environment (``http_proxy``): the setting
    ``proxy: false`` says so, ``proxy: true`` says the opposite, and with neither an address on this machine or on
    the inner network goes straight - a company proxy answers such an address with an error of its own."""
    setting = (config or {}).get("proxy")
    if isinstance(setting, bool):
        return not setting
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    return host.startswith(LOCAL_HOSTS) or "." not in host or host.endswith((".local", ".internal", ".lan"))


class _SameWay(urllib.request.HTTPRedirectHandler):
    """A question sent on to another address keeps its method and body (307/308); a redirect that would turn the
    question into a page fetch (301/302/303: a sign-in page, mostly) is told as what it is."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if req.get_method() in ("GET", "HEAD"):
            return super().redirect_request(req, fp, code, msg, headers, newurl)
        if code in (307, 308):
            return urllib.request.Request(newurl, data=req.data, method=req.get_method(),
                                          headers={key: value for key, value in req.header_items()})
        raise TargetError(f"서비스가 질문을 받지 않고 다른 주소로 보냈습니다 (HTTP {code} → {newurl}). 로그인 화면으로 넘기는 "
                          "중간 서버(게이트웨이)일 가능성이 큽니다. 서비스와 같은 환경에서 http://127.0.0.1:<포트> 로 연결하거나, "
                          "설정의 headers 에 로그인 정보를 넣어 주세요.")


def opener(url: str, config: dict | None = None):
    """How this service is reached: past the environment's proxy when it is ``direct``, and with the certificate
    setting of the service (``caFile``: the company's own certificate; ``insecure: true``: not checked)."""
    import ssl

    config = config or {}
    handlers: list = [_SameWay()]
    if direct(url, config):
        handlers.append(urllib.request.ProxyHandler({}))
    if url.lower().startswith("https"):
        if config.get("insecure"):
            context = ssl.create_default_context()
            context.check_hostname = False
            context.verify_mode = ssl.CERT_NONE
            handlers.append(urllib.request.HTTPSHandler(context=context))
        elif config.get("caFile"):
            handlers.append(urllib.request.HTTPSHandler(context=ssl.create_default_context(cafile=str(config["caFile"]))))
    return urllib.request.build_opener(*handlers)


HINTS = {
    401: "로그인 정보가 필요합니다. 중간 서버(게이트웨이)를 거친다면 서비스와 같은 환경에서 http://127.0.0.1:<포트> 로 연결해 보세요.",
    403: "거절됐습니다. 중간 서버의 로그인 정보가 없거나, 서비스가 이 접속 주소를 허용하지 않습니다(서비스의 PUBLIC_ORIGIN).",
    404: "이 주소에 질문을 받는 곳이 없습니다. 설정의 url 이 실제로 닿는 주소인지(중간 서버가 붙이는 앞 경로 포함) 확인하세요. connect 를 다시 하면 연결한 주소 기준으로 고쳐 넣습니다.",
    405: "이 주소는 이 방식(method)을 받지 않습니다. 설정의 method 가 POST 인지 확인하세요.",
    407: "사내 프록시가 인증을 요구합니다. 설정에 \"proxy\": false 를 넣어 프록시를 거치지 않게 하거나 NO_PROXY 에 서비스 주소를 넣으세요.",
    413: "질문이 서비스가 받는 크기를 넘습니다.",
    429: "서비스가 한꺼번에 받는 요청 수를 넘었습니다. --service-parallel 을 줄이세요.",
    502: "중간 서버가 서비스에 닿지 못했습니다. 서비스가 떠 있는지 확인하세요.",
    503: "서비스(또는 중간 서버)가 지금 받지 못합니다. 잠시 뒤 다시 시도하거나 --service-parallel 을 줄이세요.",
    504: "중간 서버가 답을 기다리다 끊었습니다. 답 한 건이 몇 분 걸릴 수 있습니다: 중간 서버의 응답 대기 시간을 늘리거나 서비스에 직접 연결하세요.",
}


def page(text: str) -> bool:
    """True when what came back is a web page (a sign-in screen, a proxy's notice), not the service's reply."""
    return bool(re.match(r"\s*(<!doctype html|<html|<head|<body)", text[:400], re.I))


def told(code: int, detail: str) -> str:
    """An error reply in words a person can act on: the service's own words when it sent JSON, else what the page was."""
    hint = HINTS.get(code, "")
    said = ""
    try:
        parsed = json.loads(detail)
        if isinstance(parsed, dict) and parsed.get("error"):
            said = str(parsed["error"])[:300]
            if parsed.get("reference"):
                said += f" (서비스 로그에서 찾을 값: {parsed['reference']})"
    except ValueError:
        pass
    if said:      # the service itself answered: its words first; a 500 with them is its failure to answer, not the road to it
        return f"서비스가 오류를 돌려줬습니다 (HTTP {code}): {said}" + (f" — {hint}" if hint and code != 500 else "")
    if page(detail):
        title = re.search(r"<title[^>]*>(.*?)</title>", detail, re.I | re.S)
        what = f"웹 화면(「{title.group(1).strip()[:60]}」)" if title else "웹 화면"
        return (f"서비스의 답이 아니라 {what}이 돌아왔습니다 (HTTP {code}). 중간 서버(게이트웨이·프록시)가 낸 응답입니다. "
                + (hint or "서비스와 같은 환경에서 http://127.0.0.1:<포트> 로 연결해 보세요."))
    return f"대상 서비스가 오류를 돌려줬습니다 (HTTP {code}): {detail[:300]}" + (f" — {hint}" if hint else "")


def _open(url: str, method: str, headers: dict, body: object, timeout: float, config: dict | None = None):
    import ssl

    payload = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=payload, method=method.upper())
    request.add_header("Content-Type", "application/json; charset=utf-8")
    request.add_header("Accept", "application/json")
    for key, value in headers.items():
        request.add_header(key, str(value))
    try:
        return opener(url, config).open(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        raise TargetError(told(error.code, error.read().decode("utf-8", errors="replace")[:2000])) from error
    except TargetError:
        raise
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        reason = getattr(error, "reason", error)
        if isinstance(reason, ssl.SSLError) or "CERTIFICATE" in str(reason).upper():
            raise TargetError(f"서비스의 인증서를 확인하지 못했습니다: {reason}. 사내 인증서라면 설정에 \"caFile\": \"인증서 경로\" 를, "
                              "확인 없이 쓰려면 \"insecure\": true 를 넣으세요.") from error
        if isinstance(reason, TimeoutError) or "timed out" in str(reason):
            raise TargetError(f"{timeout:.0f}초 안에 답이 오지 않았습니다. 설정의 timeoutSeconds 를 늘리거나 --service-parallel 을 줄이세요.") from error
        way = "" if direct(url, config) else " (환경의 프록시 설정을 거쳤습니다. 사내 주소라면 connect --no-proxy, 또는 설정에 \"proxy\": false 를 넣어 보세요.)"
        raise TargetError(f"대상 서비스에 연결하지 못했습니다: {reason}{way}") from error


def _post_json(url: str, method: str, headers: dict, body: object, timeout: float, config: dict | None = None) -> object:
    with _open(url, method, headers, body, timeout, config) as response:
        try:
            raw = response.read().decode("utf-8", errors="replace")
        except (TimeoutError, OSError) as error:
            raise TargetError(f"{timeout:.0f}초 안에 답이 오지 않았습니다: {error}") from error
    try:
        return json.loads(raw)
    except ValueError:
        if page(raw):        # 200 with a page: a gateway's sign-in screen, never an answer to grade
            raise TargetError(told(200, raw[:2000])) from None
        return raw


def _stream(config: dict, url: str, method: str, headers: dict, body: object, timeout: float,
            started: float) -> dict:
    """Read a reply that arrives piece by piece (server-sent events, or one
    JSON object per line) and note when the first piece of the answer came."""
    delta_paths = (str(config["delta"]),) if config.get("delta") else DELTA_PATHS
    answer_path = str(config.get("answer") or "")
    contexts_path = str(config.get("contexts") or "")
    pieces: list[str] = []
    first_token = None
    whole_answer = None
    contexts: list[str] = []
    context_ids: list[str] = []
    measures: dict[str, float] = {}
    with _open(url, method, headers, body, timeout, config) as response:
        try:
            for raw in response:
                if time.perf_counter() - started > timeout:
                    raise TargetError(f"{timeout:.0f}초 안에 답이 끝나지 않았습니다.")
                line = raw.decode("utf-8", errors="replace").strip()
                if not line or line.startswith((":", "event:", "id:", "retry:")):
                    continue
                if line.startswith("data:"):
                    line = line[5:].strip()
                if line == "[DONE]":
                    break
                try:
                    event = json.loads(line)
                except ValueError:
                    event = None
                piece = None
                if isinstance(event, (dict, list)):
                    for path in delta_paths:
                        found = extract(event, path)
                        if isinstance(found, str):
                            piece = found
                            break
                    if answer_path and answer_path not in delta_paths:
                        found = extract(event, answer_path)
                        if isinstance(found, str) and found:
                            whole_answer = found
                    if contexts_path:
                        found_contexts = parse_contexts(extract(event, contexts_path))
                        contexts = found_contexts or contexts
                    context_ids = _reply_context_ids(config, event) or context_ids
                    measures.update(_reply_measures(config, event))
                elif event is None:
                    piece = line  # plain text pieces
                if piece:
                    if first_token is None:
                        first_token = time.perf_counter() - started
                    pieces.append(piece)
        except (TimeoutError, OSError) as error:
            raise TargetError(f"응답을 받는 중 끊겼습니다: {error}") from error
    answer = "".join(pieces).strip() or (whole_answer or "").strip()
    if not answer:
        raise TargetError("흘러온 응답에서 답변 글을 찾지 못했습니다 (설정의 delta 경로를 확인하세요).")
    return {"answer": answer, "contexts": contexts, "context_ids": context_ids, "measures": measures,
            "first_token_s": first_token}


def _reply_measures(config: dict, reply: object) -> dict[str, float]:
    """Numbers the service reports about itself (tokens, search time, ...), by path."""
    found = {}
    for name, path in (config.get("measures") or {}).items():
        try:
            found[str(name)] = float(extract(reply, str(path)))  # type: ignore[arg-type]
        except (TypeError, ValueError, TargetError):
            continue
    return found


def _reply_context_ids(config: dict, reply: object) -> list[str]:
    """Names of the documents the service retrieved, in its order (setting: contextIds)."""
    path = config.get("contextIds")
    if not path or isinstance(reply, str):
        return []
    try:
        return parse_names(extract(reply, str(path)))
    except TargetError:
        return []


def _reply_fields(config: dict, reply: object) -> tuple[str, list[str]]:
    if isinstance(reply, str):
        return reply.strip(), []
    answer = extract(reply, str(config.get("answer") or "answer"))
    contexts_path = config.get("contexts")
    contexts = parse_contexts(extract(reply, str(contexts_path))) if contexts_path else []
    if answer is None:
        raise TargetError(f"응답에서 답변을 찾지 못했습니다 (경로: {config.get('answer') or 'answer'})")
    if not isinstance(answer, str):
        answer = json.dumps(answer, ensure_ascii=False)
    return answer.strip(), contexts


def command_arguments(command: object, question: str) -> list[str]:
    """The command as separate arguments. The question is only ever one whole
    argument and never passes through a shell, whatever characters it holds."""
    parts = shlex.split(command) if isinstance(command, str) else [str(part) for part in command]  # type: ignore[union-attr]
    return [str(fill(part, question)) for part in parts]


def _ask(config: dict, question: str, timeout: float, started: float) -> dict:
    kind = config.get("type", "http")
    streaming = bool(config.get("stream"))
    if kind == "http":
        method = str(config.get("method") or "POST")
        url = str(fill(config["url"], urllib.parse.quote(question, safe="")))
        headers = dict(fill(config.get("headers") or {}, question))
        body = None if method.upper() == "GET" else fill(config.get("body", {"question": "{question}"}), question)
        if streaming:
            return _stream(config, url, method, headers, body, timeout, started)
        reply = _post_json(url, method, headers, body, timeout, config)
        answer, contexts = _reply_fields(config, reply)
        return {"answer": answer, "contexts": contexts, "context_ids": _reply_context_ids(config, reply),
                "measures": _reply_measures(config, reply)}
    if kind == "openai":
        messages = []
        if config.get("system"):
            messages.append({"role": "system", "content": str(config["system"])})
        messages.append({"role": "user", "content": question})
        key = os.environ.get(str(config.get("apiKeyEnv") or "OPENAI_API_KEY"), "")
        url = str(config["baseUrl"]).rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        body = {"model": config["model"], "messages": messages, **(config.get("options") or {})}
        if streaming:
            return _stream({**config, "delta": "choices[0].delta.content", "answer": "", "contexts": ""},
                           url, "POST", headers, {**body, "stream": True}, timeout, started)
        reply = _post_json(url, "POST", headers, body, timeout, config)
        answer = extract(reply, "choices[0].message.content")
        if not isinstance(answer, str):
            raise TargetError("모델 응답에서 답변을 찾지 못했습니다.")
        return {"answer": answer.strip(), "contexts": [], "measures": _reply_measures(config, reply)}
    done = subprocess.run(command_arguments(config["command"], question), capture_output=True, text=True,
                          timeout=timeout, check=False)
    if done.returncode != 0:
        raise TargetError(f"명령이 실패했습니다 (종료 코드 {done.returncode}): {done.stderr.strip()[:300]}")
    try:
        reply = json.loads(done.stdout)
    except ValueError:
        reply = done.stdout
    answer, contexts = _reply_fields(config, reply)
    return {"answer": answer, "contexts": contexts, "context_ids": _reply_context_ids(config, reply),
            "measures": _reply_measures(config, reply)}


def ask_target(config: dict, question: str) -> dict:
    """Returns answer, contexts, context_ids, latency_s, first_token_s (streamed replies only),
    measures and error (empty when it worked). Never raises."""
    timeout = float(config.get("timeoutSeconds") or 120)
    started = time.perf_counter()
    error = ""
    reply: dict = {}
    try:
        reply = _ask(config, question, timeout, started)
    except subprocess.TimeoutExpired:
        error = f"{timeout:.0f}초 안에 답이 오지 않았습니다."
    except TargetError as problem:
        error = str(problem)
    except Exception as problem:  # one odd question or reply must not stop the whole run
        error = f"호출 중 오류: {type(problem).__name__}: {problem}"
    return {
        "answer": reply.get("answer", ""),
        "contexts": reply.get("contexts", []),
        "context_ids": reply.get("context_ids", []),
        "measures": reply.get("measures", {}),
        "first_token_s": reply.get("first_token_s"),
        "latency_s": time.perf_counter() - started,
        "error": error,
    }
