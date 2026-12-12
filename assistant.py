#!/usr/bin/env python3
"""
Anvil Code - Python coding harness
OpenAI API 또는 내부 OpenAI-compatible 엔드포인트 기반 동작

필요 패키지: pip install openai
실행 방법:
  OPENAI_API_KEY=xxx OPENAI_BASE_URL=https://내부주소/v1 OPENAI_MODEL=gpt-4o-mini python assistant.py
  또는 .env.local 파일에 실제 키를 작성 후 실행
"""
from anvil_code.app.cli_main import main


if __name__ == "__main__":
    raise SystemExit(main())
