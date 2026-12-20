# vLLM-HUST Prefix Router

Owner-maintained extraction of the prefix-aware routing work developed in
vLLM-HUST.

**Status: `0.1.0a1` release candidate. The manifest has an active external
carrier and an Extension Manager host provider. Manager enablement records
intent; live service checks gate a managed launch. Real Qwen3.5 TP2/NPU
acceptance and performance qualification remain outstanding.**

The Manifest 0.3 descriptor names the required OpenAI backend and KV-event
service sets and claims the deployment routing front door exclusively. The
`prefix-router` provider binds those claims to the Router configuration and
checks the running Router, reconciled KV subscriptions, and backend health.
The operator still owns starting, stopping, upgrading, and rolling back the
external service. See [Manager activation](https://github.com/vLLM-HUST/vllm-hust-prefix-router/blob/main/docs/extension-manager.md).

The target is a control-plane router extension plus a narrow vLLM cache-event
adapter. The global router will not be presented as an in-process scheduler
plugin.

See [PROVENANCE.md](PROVENANCE.md) for the original PR chain and
[MAINTAINERS.md](MAINTAINERS.md) for ownership.

## Architecture

The package runs one external Router process. Every inference node is a remote
backend; there is no privileged in-process or local-node path. The Router owns:

- longest-prefix cache indexing and Prefix routing;
- request-lifecycle deduplicated block accounting;
- KV event gap detection and replay recovery;
- OpenAI-compatible request forwarding and response observation.

Lifecycle accounting never consumes Scheduler snapshots. Removed V1/V2 cost
models, dynamic Prefill-rate estimation, calibration, and fixed-duration
reservations are intentionally absent.

The default Lifecycle score charges uncached Prefill blocks, unique active
prompt blocks, and tracked active prompts (`active_request_weight=4`). Set
it to 0 to restore the previous default score. These weights are not
latency-calibrated; compare policies on the target model.

Two optional Lifecycle terms charge observed active Decode sequences
(`active_decode_sequence_weight`) and requests waiting in this Router's
backend admission queue (`router_queue_weight`). Both default to `0.0`. See
[Lifecycle load signals](docs/lifecycle-load-signals.md) for the formula,
observation limits, and configurations for independent comparisons.

## Public host contract and TP2

The default host-version range is `>=0.25.1,<0.30`. The Router detects whether
the host exports snapshot/epoch replay structs. The 0.29.1 source described by
PR #4 uses an unversioned, sequence-frame replay stream instead. The Router can read
that stream and build a conservative partial cache index, but it cannot prove
publisher identity across restarts or reconstruct events lost outside the
bounded replay buffer. For this reason it refuses unversioned replay by default.
`allow_unversioned_replay=true` is an explicit best-effort opt-in, not a claim
of equivalent recovery. Production use needs a host publisher with snapshot
and generation support, or another verifiable full-state recovery mechanism.
The fingerprint adapter defaults to the host's SHA-256 block hashing; configure
the same hash algorithm and hash-block size on the Router and model service.
Chat-template overrides fall back to the configured default backend instead of
using an unsafe prefix estimate.

Treat a TP2 model server as **one backend**, not as two tensor-rank backends.
Two tensor ranks share one API endpoint and one KV event publisher for the
serving instance. `data_parallel_rank` identifies the separate data-parallel
publisher (normally `0` for one TP2 instance); it is not a tensor-rank number.
If several TP2 instances serve traffic, give each instance its own backend ID,
HTTP endpoint, event endpoint, and replay endpoint. The plugin never starts or
configures tensor-parallel workers itself.

For a hybrid model such as Qwen3.5-35B-A3B, set `group_block_sizes` for **all**
KV groups using the worker's actual resolved cache configuration. The example
JSON is for a single-group model and must not be copied unchanged for this
model. `hash_block_size` is the worker's resolved *hash* block size; it may
differ from the scheduler's block size when groups have different sizes. Keep
the tokenizer revision, chat template, hash algorithm, `PYTHONHASHSEED`, and
cache settings identical across the Router and all TP2 instances. Do not
claim TP2 correctness from unit tests alone: verify 0.29.1 imports, event
readiness, grouped cache hits, request forwarding, and final lifecycle release
on the actual two-device serving stack before benchmarking.

## HTTP connection isolation

Streaming generation occupies an HTTP/1.1 connection until the response ends.
Using aiohttp's default connector would cap all remote nodes at 100 shared
connections while an in-process node bypassed that limit. The external Router
instead creates one connector per backend, defaults each connector to 512
connections, and applies an observable bounded admission queue. All nodes
therefore use the same transport path and one busy node cannot exhaust another
node's connection capacity.

The pool limit must cover the number of concurrent streams, not merely request
rate. A useful starting point for each backend is its peak request rate times
the upper-tail stream duration, plus headroom. For example, 10 requests/s with
a 30-second P99 stream needs more than 300 concurrent connections. The default
of 512 is deliberately above aiohttp's global default of 100, but production
deployments must also raise the process file-descriptor limit when necessary.
`/metrics` exposes active, queued, admitted, rejected, and queue-wait values per
backend. A full or slow admission queue returns HTTP 503 instead of hiding
tens of seconds of delay inside TTFT.

## Run the service

Copy [`examples/router.lifecycle.json`](examples/router.lifecycle.json), then
replace every worker HTTP and KV-event endpoint with the deployment values.
The tokenizer, block size, hash algorithm, host version, and
`PYTHONHASHSEED` must match every worker.

```bash
export PYTHONHASHSEED=0
vllm-hust-prefix-router serve --config examples/router.lifecycle.json
```

All configured backends are HTTP(S) targets. Do not put the Router itself in
the backend list and do not configure an in-process shortcut for a colocated
worker. Backend credentials, if needed, are referenced by environment-variable
name through `headers_from_env`; the JSON file does not contain the secret.

## Development install

```bash
uv venv --python 3.12
uv pip install -e '.[dev]'
uv run pytest -q
uv run ruff check .
uv build --no-sources --out-dir dist
```

Development builds contain readable Python sources and must not be uploaded to
PyPI. The release workflow creates and verifies bytecode-only wheels.

See [PyPI release instructions](https://github.com/vLLM-HUST/vllm-hust-prefix-router/blob/main/docs/release.md) for organization ownership,
trusted publishing, and release verification. Installation alone never starts
the Router or proves that it handled traffic.

`enable` records intent without starting the Router. A managed `run` refuses
to launch while the configured Router, KV subscriptions, or any required
backend is unhealthy. The Manager's `runtime_effective` state still requires
separate owning-process request evidence; health alone does not establish it.

## Reliability slice (unreleased)

This increment retains the public Router and adds atomic recovery, managed
incarnation/attempt isolation, bounded receipts and cancellation cleanup.
Unknown host interfaces fail closed; no inference-engine patch is required.
It does not provide an atomic engine pre-reuse fence or KV-byte transfer fencing.

- [Scope, interface ownership and compatibility](docs/reliability.md)
- [CPU qualification, operator lifecycle and rollback](docs/reliability-delivery.md)
- [Evidence summary and exclusions](docs/reliability-evidence.md)

The Manager provider is active, but the user still owns the external service:
`enable` records intent and managed launch remains fail-closed until configured
health checks pass. Optional `observe_request_timings` defaults to false and does
not control admission. Protect `/metrics` on a private interface or at the
deployment edge: its bounded diagnostic receipts are not a durable audit log.

### Text cache identity

For pools that also accept adapter aliases, set `fingerprint.served_model_name`
to the exact base model name used by clients. Requests with another name or
no name then use the existing fallback path. This optional guard applies to
both chat and completions. Omitting it preserves the single-model behavior.
The tokenizer path alone cannot establish a serving alias. Ensure all pool
members use the same base identity and a fixed numeric PYTHONHASHSEED.
Explicit LoRA and multimodal inputs still bypass text fingerprinting.
The host continues to encode cache salt and produce event-compatible keys.
