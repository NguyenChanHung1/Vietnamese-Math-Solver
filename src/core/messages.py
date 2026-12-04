"""Error codes and client-facing messages, in one place.

| status | code               | meaning for the client                          |
|--------|--------------------|-------------------------------------------------|
| 400    | invalid_image      | not a decodable image -> retake / pick another  |
| 413    | file_too_large     | over api.max_upload_mb -> compress / crop       |
| 415    | unsupported_type   | not PNG/JPEG/WebP/BMP                           |
| 422    | validation_error   | malformed request (missing field, bad form)     |
| 502    | vlm_error          | model server rejected the request               |
| 503    | vlm_unavailable    | model server down -> retry later                |
| 503    | server_busy        | concurrency limit reached, queue wait timed out |
"""

INVALID_IMAGE = "invalid_image"
FILE_TOO_LARGE = "file_too_large"
UNSUPPORTED_TYPE = "unsupported_type"
VALIDATION_ERROR = "validation_error"
VLM_ERROR = "vlm_error"
VLM_UNAVAILABLE = "vlm_unavailable"
SERVER_BUSY = "server_busy"

EMPTY_FILE_MSG = "Empty file."
FILE_TOO_LARGE_MSG = "Image exceeds {mb} MB."
UNSUPPORTED_TYPE_MSG = "Unsupported content type {ctype!r}; send PNG, JPEG, WebP or BMP."
VLM_UNAVAILABLE_MSG = "Model server is unavailable, try again later."
SERVER_BUSY_MSG = "Too many requests in progress, try again shortly."

VLM_UNAVAILABLE_RETRY_AFTER_S = 10
SERVER_BUSY_RETRY_AFTER_S = 5

# OpenAPI documentation for endpoints that run a solve.
SOLVE_ERROR_RESPONSES: dict[int | str, dict] = {
    400: {"description": INVALID_IMAGE},
    413: {"description": FILE_TOO_LARGE},
    415: {"description": UNSUPPORTED_TYPE},
    422: {"description": VALIDATION_ERROR},
    502: {"description": VLM_ERROR},
    503: {"description": f"{VLM_UNAVAILABLE} / {SERVER_BUSY}"},
}
