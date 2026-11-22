# Ollama Windows log doctor — GIN HTTP format and vision 500 classification

## Confirmed from the user's latest Windows command

- All **13/13** earlier log doctor unit tests passed.
- 1 local `server.log` found.
- 16 error-like records were detected; all had
  `UNKNOWN_TIME`, `UNSPECIFIED` severity and
  `UNCLASSIFIED_SERVER_EVENT`.
- The underlying Qwen3-VL 2B text-only synthetic request had succeeded
  in 7.5s, but minimal synthetic-image request failed **HTTP 500** after
  6.29s. Root cause remains UNKNOWN.

The earlier doctor supported Go `time=ISO` format but did **not**
parse Ollama's common Gin HTTP access-log format:

```text
[GIN] 2026/11/22 - 09:31:02 | 500 | 6.29s | 127.0.0.1 | POST "/api/chat"
```

Such access records can appear as unknown time/severity with no
specific cause. This format is documented in Ollama issue reports,
but we have **not seen the user's raw local log**, so it remains a
hypothesis to check, not a confirmed description of those 16 lines.

## One exact Windows CMD command

```bat
cd /d C:\Urdu-CNIC-OCR-Lab && git pull --ff-only && .venv\Scripts\python.exe -m unittest discover -s tests -p "test_ollama_windows_*.py" -v && .venv\Scripts\python.exe ollama_windows_log_doctor.py --recent-hours 24
```

The wildcard runs 13 previous privacy/synthetic tests plus 9 new Gin
format regression tests, totaling **22 designed tests**. GitHub code
is verified, but these tests still need to run on the user's Windows
PC; do not assume they passed locally until the CMD output confirms.

## What has changed

- Parse structured Go `time=YYYY-MM-DDTHH:MM:SS...` and
  Gin `[GIN] YYYY/MM/DD - HH:MM:SS | status |...` timestamps.
- Distinguish `GIN_ACCESS`, `OLLAMA_TIME`, `ISO_OTHER`,
  and `UNKNOWN_FORMAT`, with aggregate format counts.
- Recognize `HTTP_500` and `HTTP_CHAT_500` **only as request
  failures**, not as a diagnosed vision-encoder, CUDA, memory, or
  model-weight fault.
- Recognize `PREDICTION_ABORTED` and token-repeat limit messages
  as independent diagnostic events if present in the local error logs.
- Report dated events within the last 24 hours separately from
  undated error-like entries.
- Keep original server logs completely private. No raw error message,
  private path, prompt, CNIC number, scanned image or address is printed.
- Read-only local server logs; NO network access, downloads, restarts,
  model removals, service or production changes.

Only if the log shows a specific memory/driver/backend error should
we consider targeted Ollama changes. A Linux/GPU or other machine's
issue report alone cannot prove the cause of this Windows PC.

## References

- Ollama Windows troubleshooting:
  https://github.com/ollama/ollama/blob/main/docs/troubleshooting.mdx
- Gin 500 access log sample in a recently reported vision issue:
  https://github.com/ollama/ollama/issues/19482

**Next:** user should paste only the new sanitized output,
especially `Timestamp formats`, `SIGNAL`, `HTTP_CHAT_500`,
`categories` and `Dated events within window`.
