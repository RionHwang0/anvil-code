# Anvil Code 실행 파일 배포

파이썬이나 패키지를 설치하지 않고 파일 하나로 쓰는 배포 방식입니다. `openai`, `textual`은 실행 파일 안에 들어 있습니다.

| 대상 | 파일 | 실행되는 환경 |
|---|---|---|
| 리눅스 | `release/linux-x86_64/anvil` | 인텔/AMD 64비트, glibc 2.28 이상 (RHEL·Rocky·Alma 8 이상, Ubuntu 20.04 이상) |
| 윈도우 | `release/windows-x86_64/anvil.exe` | 64비트 Windows 10/11 |

실행 파일은 만든 환경보다 오래된 리눅스에서는 실행되지 않습니다. RHEL 7 계열이나 ARM 서버용은 그 환경에서 다시 빌드해야 합니다.

## 설치

리눅스:

```bash
install -m 0755 anvil /usr/local/bin/anvil     # 또는 PATH에 있는 아무 폴더
```

윈도우: `anvil.exe`를 원하는 폴더에 두고 그 폴더를 PATH에 추가합니다.

설정은 환경 변수로 주거나, 실행 파일과 같은 폴더의 `.env` 파일에 적습니다(`.env.example` 참고).

```
OPENAI_BASE_URL=http://사내주소/v1
OPENAI_API_KEY=키
OPENAI_MODEL=qwen-3.6-35b
# 모델이 여러 개일 때: 번호를 붙여 적어 두고 화면에서 /model 로 고릅니다.
# 주소·키를 적지 않은 모델은 위의 OPENAI_BASE_URL, OPENAI_API_KEY를 씁니다.
OPENAI_MODEL_1=qwen-3.6-35b
OPENAI_MODEL_2=다른-모델-이름
OPENAI_MODEL_2_BASE_URL=http://둘째-서버/v1
OPENAI_MODEL_2_API_KEY=키
# 고른 모델은 ~/.anvil-code/config.jsonc 에 저장됩니다.
# 시작 모델 순서: anvil --model 이름 > OPENAI_MODEL > 저장된 선택
# QnA 평가에서 임베딩을 쓸 때
EMBEDDING_BASE_URL=http://사내주소/v1
EMBEDDING_API_KEY=키
EMBEDDING_MODEL=모델이름
```

## 확인

```bash
anvil --version
anvil --self-check
anvil --model-smoke
anvil -p "현재 폴더의 파일을 알려줘"
```

## 윈도우에서 알아 둘 것

- **터미널**: Windows Terminal에서 실행하세요. 예전 콘솔 창(conhost)은 화면이 깨질 수 있습니다.
- **명령 실행**: Git for Windows가 있으면 Git Bash로, 없으면 PowerShell로 명령을 실행합니다. 어느 쪽인지는 시작 시 모델에게 알려 줍니다. `ANVIL_CODE_SHELL=powershell`(또는 `bash`, 또는 `bash.exe` 경로)로 정할 수 있습니다.
- **PowerShell일 때**: 조회 명령의 자동 허용이 없어 모든 명령이 승인을 거칩니다.
- **글자 인코딩**: 파일과 명령 출력은 UTF-8로 다룹니다. 윈도우식 줄바꿈(CRLF) 파일은 수정해도 줄바꿈이 유지됩니다.
- **시작 시간**: 실행할 때마다 임시 폴더에 풀리므로 시작에 3초쯤 걸립니다. 임시 폴더 실행을 막는 보안 정책이 있으면 실행되지 않을 수 있습니다.
- **서명 없음**: 실행 파일에 코드 서명이 없어 백신이나 SmartScreen이 경고할 수 있습니다. 반입 절차에 따라 예외 등록이 필요할 수 있습니다.
- **검색·목록**: `rg`, `grep`, `ls`가 없어도 Grep, LS 도구가 동작합니다.

## 다시 빌드하기

실행 파일은 대상 운영체제에서만 만들 수 있습니다(맥에서 리눅스·윈도우용을 직접 만들 수 없습니다).

리눅스 (docker, podman, nerdctl 중 하나가 있는 곳. AlmaLinux 8 컨테이너 안에서 빌드합니다):

```bash
scripts/build_linux_in_container.sh          # 결과: release/linux-x86_64/anvil
```

컨테이너 없이 대상과 같은 계열의 리눅스에서 직접 빌드하려면 `scripts/build_anvil_code_binary.sh`를 씁니다.

윈도우 (Python 3.10 이상):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_anvil_code_binary.ps1    # 결과: release\anvil.exe
```

인터넷이 없는 곳에서는 미리 받아 둔 휠 폴더를 `WHEELHOUSE` 환경 변수로 지정합니다.

## 참고

- 세션, 기록, 스냅샷은 사용자 홈의 `.anvil-code` 폴더에 저장됩니다.
- 어시스턴트가 실행하는 명령은 그 PC·서버에서 실제로 실행됩니다. 권한 설정과 서버 격리는 별도로 관리하세요.
- 의존 패키지나 파이썬 버전이 바뀌면 다시 빌드해야 합니다.
