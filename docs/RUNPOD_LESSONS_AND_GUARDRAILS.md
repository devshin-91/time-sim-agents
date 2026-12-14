# RunPod GPU 실험 비용 폭주·행(Hang) 방지 주의사항 (다른 대화 세션 복붙용 규칙)

다른 세션에서 RunPod GPU 실험을 시킬 때 **프롬프트 맨 앞에 아래 8가지 규칙**을 그대로 붙여 넣으면 예상 대비 3~5배 초과 지출을 원천 차단할 수 있습니다.

---

## 1. 예산·단가·종료 하드 룰 (가장 중요)
1. **클라우드 단가 사전 확인:** Community Cloud(`~$1.69/hr`) 재고가 없어 Secure Cloud(`~$2.71/hr`)로 올라가야 하면 **자동 배포하지 말고 단가(+60%) 상승을 먼저 보고해 승인**받을 것.
2. **하드 월클럭/달러 상한:** Pod 기동 시각 기준 **총 상한(예: `35분` 또는 `\$1.50`)**을 미리 못 박고, 남은 시간이 부족하거나 에러가 2회 연속 나면 **라이브 디버깅을 길게 끌지 말고 즉시 Pod를 종료(`\$0.000/hr`)한 뒤 로컬(`\$0`)에서 고치고 다시 올릴 것.**
   - *교훈:* 이번 세션(`\$3.62`, 예상 `\$0.70` 대비 ~5배)의 절반 이상이 Pod를 켜둔 채 문법 백엔드·1줄 오타(`FixedPrefixRisk.fit` vs `.calibrate`)·`accelerate` 누락을 고치는 데 쓰임.

## 2. 로컬(`\$0`) 사전 검증 필수 체크리스트 (Pod 올리기 전에 100% 통과)
3. **실제 규모(`n_val=36`, `n_test=81`)로 `--mock` E2E 실행:** `n=6` 소규모 테스트만 돌리면 `if len(scores) >= 10:` 같은 분기 버그(`FixedPrefixRisk.fit`)를 로컬에서 못 잡음. 반드시 **실제 본실험과 동일한 분기 조건·샘플 수**로 `--mock` 1회 완주 후 배포.
4. **모든 런타임 패키지 사전 점검:** Phase A(`vllm`, `openai`, `httpx`, `pyyaml`, `filelock`, `lark`, `hf_transfer`)뿐 아니라 Phase B(`accelerate`, `scipy`, `scikit-learn`)까지 **단일 preflight 리스트**에 포함.
5. **문법/구조화 출력은 Pod 올린 뒤 10초 마이크로벤치 선행:**
   - `Qwen4` 토크나이저는 `vllm` `guidance` 백엔드 비호환(`ValueError: Only fast tokenizers are supported`) → 반드시 기본 **`xgrammar`(`backend="auto"`)** 사용.
   - `xgrammar`에 **30KB+/300+규칙 DFA 문법**을 넣으면 CPU 138% + `6 tok/s`로 행에 준하는 저하 발생 → **1KB 미만의 경량 구조 GBNF** 사용(`120–790 tok/s`) + 의미/이름 검사는 로컬 AST 샌드박스로 분리.
   - `top_logprobs=20`을 쓸 때는 vLLM 기동 플래그에 **`--max-logprobs 20`** 명시.

## 3. 이미지·SSH·능동 모니터링 강제 규칙
6. **CUDA 버전 정합 이미지 고정:** `Qwen/Qwen4-35B-A3B-FP8`은 **`runpod/pytorch:3.1.0-cu1320-torch2150-ubuntu2404`**(CUDA 13.2) 또는 `vllm/vllm-openai:qwen4` 사용 (`cu1281` 금지 — torch/CUDA 4GB 재설치로 10분 낭비 + `linear_attention` 미지원).
7. **Raw `ssh`/`scp` 전면 금지 → `ssh_watchdog.py` 강제:**
   - 모든 SSH/SCP 호출에 `-o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=5 -o ServerAliveCountMax=3` + 하드 로컬 타임아웃(`exit 124`) 적용.
   - PowerShell 5.1 인라인 따옴표/BOM 버그 방지를 위해 복잡한 원격 명령은 반드시 `--script-file`(LF 정규화, BOM 제거)로 전달.
8. **Detached 실행 + 2분 주기 능동 모니터링:**
   - 30분짜리 포그라운드 SSH 파이프 금지 → `nohup ... < /dev/null` detached 실행 후 **`schedule` 2분 반복 점검**으로 `alive`, `gpu_util_pct`, `vram_used_mib`, `log_age_s`, `Avg generation tput`을 감시.
   - **핵심 경보 기준:** `vllm_server.log`는 10초마다 통계를 찍어 `log_age_s`가 0초로 보일 수 있으므로, **`gpu_util_pct == 0` 또는 `Avg generation tput < 20 tok/s`가 2분 연속 관측되면 즉시 행/병목으로 판정**해 개입할 것.
