# Project Improvements

This document ranks concrete improvements found by reviewing the current project.
It is a review artifact only: no project code was changed.

## Impact ranking

| Rank | Impact | Improvement |
|---:|---|---|
| 1 | Critical | Remove tracked secrets and rotate them |
| 2 | Critical | Unify production environment detection |
| 3 | High | Wire request options through the entire API -> queue -> pipeline path |
| 4 | High | Make schema selection actually resolve and apply a registered schema |
| 5 | High | Implement document-result retrieval using the existing result store |
| 6 | High | Align upload formats with worker-supported formats |
| 7 | High | Repair frontend/backend feature-contract drift |
| 8 | High | Prevent synchronous extraction from blocking the FastAPI event loop |
| 9 | High | Resolve the license-policy contradiction |
| 10 | Medium | Stop exposing internal exception details to API callers |
| 11 | Medium | Make queue priority and extraction mode behavior real |
| 12 | Medium | Replace silent input fallbacks with explicit validation |

---

## 1. Critical: remove tracked secrets and rotate them

The repository currently tracks [.env](.env), even though [.gitignore](.gitignore) contains `.env`.

Git ignore rules do not remove already tracked files. The tracked environment file contains real-looking values for:

- `SECRET_KEY`
- `ENCRYPTION_KEY`
- `JWT_SECRET_KEY`

This exposes credentials to every clone and to repository history.

### Recommended action

1. Rotate every secret currently present in the tracked `.env`.
2. Remove `.env` from Git tracking.
3. Keep `.env` ignored.
4. Add a sanitized `.env.example` containing names and safe placeholder values.
5. Audit repository history and deployment systems for copies of the old values.
6. Consider a secret-scanning pre-commit hook and CI check.

---

## 2. Critical: unify production environment detection

The project has multiple incompatible ways of deciding whether it is in production:

- [src/api/app.py](src/api/app.py#L194) uses:

  ```python
  str(settings.app_env).lower() == "production"
  ```

  For `Environment` subclasses of `str`, `str(Environment.PRODUCTION)` is
  `Environment.PRODUCTION`, not `production`. Therefore this check can fail
  even when the settings model is in production mode.

- [src/api/routes/auth.py](src/api/routes/auth.py#L151) reads:

  ```python
  os.getenv("ENVIRONMENT", "development")
  ```

  But the settings system uses `APP_ENV` for `Settings.app_env`.

This can cause:

- HTTP CORS origins to be accepted in production.
- Authentication cookies to be emitted without `Secure`.
- Different parts of the application to disagree about production status.

### Recommended action

Use one canonical source, preferably `get_settings().is_production`, in the API
application, auth cookie creation, and every other environment-sensitive branch.
Define and document one environment variable name, such as `APP_ENV`.

---

## 3. High: wire request options through the entire API -> queue -> pipeline path

The request models expose options that are not consistently honored.

### `phi_mode`

[src/api/models.py](src/api/models.py#L122) defines a per-request `phi_mode`.
The upload route passes it to the queue, but [src/queue/tasks.py](src/queue/tasks.py#L380)
accepts it and never uses it.

The pipeline also does not accept a `phi_mode` argument:

- [src/pipeline/runner.py](src/pipeline/runner.py#L112)
- [src/pipeline/state.py](src/pipeline/state.py#L549)

The validator expects `state["phi_mode"]`, but the initial state never sets it.

Result: API callers can request forced PHI redaction or an explicit bypass, but
the setting is silently ignored.

### Async `/documents/process`

[src/api/routes/documents.py](src/api/routes/documents.py#L261) queues a document
without forwarding:

- `profile_override`
- `modality_override`
- `phi_mode`
- `callback_url`

The request model declares all of these options, so the async endpoint currently
does not match its own API contract.

### `extraction_mode`

The upload route passes `extraction_mode`, but the worker task accepts it and
never uses it. The worker always invokes the single-state `PipelineRunner`
pipeline instead of selecting single, multi, or auto extraction.

### Recommended action

Create one explicit request-options object that is passed unchanged through:

```text
API route -> Celery task -> PipelineRunner -> initial ExtractionState
```

Add integration tests that assert each option reaches the state or worker
behavior. Do not rely only on unit tests of route parameter parsing.

---

## 4. High: make schema selection actually resolve and apply a registered schema

The API advertises `schema_name`, and the frontend schema chooser sends it.

However:

- [src/pipeline/graph.py](src/pipeline/graph.py#L44) converts `schema_name`
  into `{"schema_name": schema_name}`.
- [src/agents/utils.py](src/agents/utils.py#L25) builds a custom schema from
  `fields`, `description`, and other schema-definition keys.
- The async worker passes `custom_schema=None`.

The `schema_name` hint is therefore not resolved through the schema registry,
and it is not a valid complete custom schema. It can produce an empty custom
schema with a default name.

### Recommended action

Define a clear schema-resolution contract:

1. Resolve `schema_name` through `SchemaRegistry`.
2. Return a clear 404 or 400 for unknown schema names.
3. Pass the resolved schema definition to the pipeline.
4. Use the same behavior for sync, async, upload, and reprocessing paths.
5. Add tests for a known schema, unknown schema, and a custom schema.

---

## 5. High: implement document-result retrieval using the existing result store

The API has a `GET /documents/{processing_id}` route in
[src/api/routes/documents.py](src/api/routes/documents.py#L840), but it currently
always returns 404 with a comment that says it would typically retrieve from a
database.

The project already has a result store:

- [src/storage/result_store.py](src/storage/result_store.py#L326)
- Queue tasks save completed pipeline results.

The route does not call the store.

This means the frontend cannot retrieve a completed document, despite the
backend storing the result.

### Recommended action

Have `get_processing_result` call `get_result(processing_id)`, convert the
stored state into `ProcessResponse`, and return 404 only when no stored result
exists.

The response conversion should be shared with the sync response builder rather
than duplicated.

---

## 6. High: align upload formats with worker-supported formats

The upload route advertises support for:

- PDF
- Images
- DOCX
- XLSX
- CSV
- DICOM
- EDI/X12

The worker task's supported-extension set is only:

- PDF
- PNG
- JPG/JPEG
- TIFF

The upload route can therefore queue a DOCX, XLSX, CSV, DICOM, or EDI file,
then the worker rejects it.

This is an end-to-end contract mismatch.

### Recommended action

Use one shared extension/format registry for:

- Upload validation
- Worker validation
- Pipeline file processing
- UI file-accept text

If some formats are intentionally unsupported by the worker, remove them from
the upload contract and UI.

---

## 7. High: repair frontend/backend feature-contract drift

[frontend/src/lib/api.ts](frontend/src/lib/api.ts#L161) contains explicit
`501 unavailable` stubs for:

- Document history/listing
- Document deletion
- Excel download
- FHIR download

The document detail page and document list UI can invoke these features.

The backend also has a `GET /documents/{processing_id}` route that always
returns 404, so the frontend's primary document retrieval path is broken.

### Recommended action

Choose one of two approaches:

1. Implement the missing backend routes and remove frontend stubs.
2. Remove or disable the corresponding UI controls until the backend supports
   them.

Do not leave UI controls that knowingly return 501 or 404.

Add a frontend API contract test or generated OpenAPI client to catch drift.

---

## 8. High: prevent synchronous extraction from blocking the FastAPI event loop

[src/api/routes/documents.py](src/api/routes/documents.py#L186) defines
`process_document` as an `async` route, but synchronous processing calls
`_run_single_record_sync` or `_run_multi_record_sync` directly.

Those helpers run potentially long VLM extraction and file-processing work.
Because they are called directly from an `async` route, they block the
application event loop.

This can stall:

- Health checks
- Authentication
- Task-status requests
- Other concurrent uploads

### Recommended action

Use `run_in_threadpool` for synchronous extraction helpers, or make the
endpoint a normal synchronous FastAPI route.

For long-running extraction, prefer the existing queue path rather than
blocking an API request.

---

## 9. High: resolve the license-policy contradiction

The project has conflicting license declarations:

- [README.md](README.md#L545) and [LICENSE](LICENSE) describe Apache 2.0.
- [pyproject.toml](pyproject.toml#L10) declares `Proprietary`.
- [src/__init__.py](src/__init__.py#L102) declares `__license__ = "Proprietary"`.

This is a distribution and legal blocker. It can cause downstream users to
interpret the project differently depending on which artifact they inspect.

### Recommended action

Have the project owner choose one license. Then update all metadata,
documentation, package classifiers, source constants, frontend documentation,
and release tooling to match.

Do not publish a package until this contradiction is resolved.

---

## 10. Medium: stop exposing internal exception details to API callers

Several API routes return `str(e)` in HTTP error details.

Examples include:

- [src/api/routes/documents.py](src/api/routes/documents.py#L293)
- Upload and queue error paths in the same route

This can leak:

- Filesystem paths
- Internal package names
- Database or Redis details
- Stack or configuration hints

### Recommended action

Return stable, public error codes and generic messages to clients.
Log the full exception server-side with request IDs.
Use a shared exception-to-response mapper to avoid inconsistent error handling.

---

## 11. Medium: make queue priority and extraction mode behavior real

[src/queue/tasks.py](src/queue/tasks.py#L368) accepts:

- `priority`
- `extraction_mode`

The task implementation does not use either option.

The API currently suggests these options control processing behavior, but they
only become unused arguments.

### Recommended action

Either:

1. Implement queue routing/priority and extraction-mode selection, or
2. Remove those options from the public API until they are supported.

If priority is intended to control Celery routing, pass it to `apply_async`
and configure queue/routing policies. Do not add a priority argument that has
no effect.

---

## 12. Medium: replace silent input fallbacks with explicit validation

Some caller-supplied values are silently discarded:

- Invalid `modality_override` values are dropped.
- Malformed JSON for `modality_override` falls back to auto-detection.
- Unknown profile names may fall back to generic.

Silent fallback can make a caller believe an explicit choice was honored when
it was not.

### Recommended action

Distinguish:

- `auto-detect`
- Explicit valid override
- Invalid override

Return a 400 for invalid explicit values, and include validation errors in the
API response. Keep conservative fallback only for cases where the caller
explicitly asked for auto-detection.

---

## Suggested implementation sequence

1. Rotate/remove tracked secrets.
2. Canonicalize production environment detection.
3. Add end-to-end tests for request options and schema selection.
4. Implement result retrieval.
5. Align upload/worker format support.
6. Repair frontend/backend contract drift.
7. Move synchronous extraction off the event loop.
8. Resolve license metadata.
9. Sanitize API errors and tighten input validation.

The first three items are the highest-priority because they affect security,
privacy, and whether the documented API behavior is trustworthy.
