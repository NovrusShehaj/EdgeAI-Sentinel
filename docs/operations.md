# Operations

## Concurrency

One Uvicorn worker, one ONNX session, one infer executor thread. Only one authenticated HTTP inference request is admitted at a time; others receive 429 with `Retry-After: 1` rather than waiting in an unbounded queue. Image decoding and inference run off the event loop, so health probes remain responsive. A disconnected caller does not free the processing slot while work is still running.

Set `INFER_TIMEOUT_S` (default 5 s, maximum 60 s). Timeouts increment `sentinel_inferences_total{status="timeout"}` and return HTTP 504. A timed-out ORT call may still finish in the background. Subsequent inference returns 429 until it finishes; no new native calls queue behind it. Restart the process if the session becomes unhealthy. This timeout covers native `session.run`, not all decoding or preprocessing; native code is not forcibly interrupted.

## Upload bounds

The API checks authentication before receiving the multipart body and limits actual received bytes, even when `Content-Length` is absent or false. The cap includes multipart overhead. A slow upload is rejected with 408; invalid image metadata/type is rejected with 400 before decoded-pixel allocation. JPEG (ordinary 8-bit sequential/progressive), PNG (single-frame), and BMP (core/common Windows DIB headers) are accepted after explicit bounded header inspection and native OpenCV BGR decoding. Native hard dimension/pixel limits are set before OpenCV is imported by the API entry point; decoded dimensions must match the inspected header. EXIF orientation is not applied. The service adds no new decoder dependency. Custom embedding processes must import the API before OpenCV or set the equivalent native limits in their process environment before loading OpenCV; the container does both. Defaults and operator caps:

| Setting | Default | Maximum |
|---|---:|---:|
| `MAX_UPLOAD_BYTES` | 5 MiB | 32 MiB |
| `MAX_IMAGE_SIDE` | 4096 px | 8192 px |
| `MAX_IMAGE_PIXELS` | 4,194,304 | 16,777,216 |
| `UPLOAD_TIMEOUT_S` | 15 s | 60 s |

All values must be positive. Keep limits conservative for measured device memory. These app-level bounds are per process; they do not replace upstream connection/body/time limits, TLS, access controls, or a container memory limit. Raspberry Pi/physical device throughput, memory and camera checks remain required before deployment.

## Readiness

| Endpoint | Meaning |
|---|---|
| `/live` | Process is running |
| `/ready` | Model file exists and the engine loaded |
| `/health` | Diagnostic JSON, always 200 once the app started |

## Metrics

`/metrics` accepts `X-API-Token` / bearer token or an address in `METRICS_ALLOWED_CIDRS` (loopback and RFC1918 by default).

Useful series:

- `sentinel_inferences_total{status=success\|timeout\|busy\|error\|unavailable}`
- `sentinel_inference_latency_ms`
- `sentinel_model_ready`

## Alerts

`monitoring/prometheus/alert_rules.yml` defines scrape-down, readiness failure, and high p95 latency. Alertmanager targets are empty; routing is not configured.

## Common failures

- `/ready` 503: mount the ONNX file and matching manifest, then restart
- `/infer` 401: set a non-empty `API_TOKEN` and send it on the request. The monitoring compose default profile does not need this token; `--profile with-api` still cannot infer if it is empty.
- `/infer` 413: multipart body larger than `MAX_UPLOAD_BYTES`
- `/infer` 408: body did not arrive before `UPLOAD_TIMEOUT_S`
- `/infer` 429: retry later; another request/native inference is active
- Class mismatch: serving class names must match the model head and `configs/data.yaml`
- Checksum mismatch: the file is not the artifact recorded in the manifest
