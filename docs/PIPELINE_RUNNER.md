# How `runner.py` executes document extraction

[`src/pipeline/runner.py`](../src/pipeline/runner.py) is the Python entry point for document extraction. It turns a file into page images, prepares the shared state, and hands that state to the extraction engine. For document-level extraction, `OrchestratorAgent` runs the LangGraph workflow. For multi-record extraction, `MultiRecordExtractor` runs a separate page-by-page loop.

## 1. Entry points

| Function | Use it for | Return value |
| --- | --- | --- |
| `PipelineRunner.extract_from_pdf(...)` | Document-level extraction from a disk path. The loader also accepts supported non-PDF formats. | `ExtractionState` |
| `PipelineRunner.extract_from_bytes(...)` | The in-memory PDF entry point. See the current preprocessing issue in [Implementation notes](#7-implementation-notes). | `ExtractionState` |
| `PipelineRunner.extract_multi_record(...)` | Separate records for multiple entities, such as one record per invoice on a page. | `DocumentExtractionResult` |
| `PipelineRunner.resume_extraction(...)` | Continue a checkpointed graph run or submit corrections after a human-review pause. | `ExtractionState` |
| `PipelineRunner.get_checkpoint_status(...)` | Read a checkpoint summary by thread ID. | Status dictionary or `None` |
| `extract_document(...)` | Create a runner and call `extract_from_pdf(...)` in one step. | `ExtractionState` |
| `get_extraction_result(state)` | Convert a graph state into a compact result for a caller. | Result dictionary |

The CLI in `main.py` calls the runner directly. The API's synchronous document-level path calls `run_extraction_pipeline()` in `graph.py`, which constructs a runner, translates `schema_name` into a schema hint, and returns `dict(state)`. The synchronous multi-record API calls `extract_multi_record()` directly. Celery tasks also use the runner for graph-based extraction. The CLI and these API entry points create their runners with checkpointing disabled. [CLI](../main.py#L778) · [API routes](../src/api/routes/documents.py#L293) · [API adapter](../src/pipeline/graph.py#L14) · [Celery tasks](../src/queue/tasks.py#L439)

## 2. Document-level flow

```mermaid
flowchart TD
    A["extract_from_pdf()"] --> B["Check path, generate IDs, create_initial_state()"]
    B --> C["_ensure_workflow_initialized()"]
    C --> D["OrchestratorAgent.run_extraction()"]
    D --> P["preprocess · _preprocess_node()"]
    P --> S["Optional split · _run_splitter()"]
    S --> R{"_determine_pipeline() when adaptive agents are available"}
    R -->|Adaptive| L["layout → components → optional table_detect → schema"]
    R -->|Legacy| N["analyze → table_detect when graph wiring permits"]
    L --> E["extract · _run_extractor()"]
    N --> E
    E -->|Dual VLM wired| J["extract_pass1 → extract_pass2 → reconcile"]
    J --> V["validate · _run_validator()"]
    E -->|Legacy engine| V
    V --> K["Optional critic → critic_combiner"]
    K --> T{"route · _determine_route()"}
    T -->|Complete| F["_complete_node() → final ExtractionState"]
    T -->|Retry| Y["_retry_node() → _determine_retry_target()"]
    Y -->|Regenerate adaptive schema| Z["schema · _run_schema_generator()"]
    Z --> E
    Y -->|Re-extract| E
    T -->|Human review| H["_human_review_node() → pause or return review state"]
```

### Set up the runner and state

1. `PipelineRunner.__init__()` uses the supplied `LMStudioClient` or creates one. It loads settings and stores the runner options. Defaults are `enable_checkpointing=True`, `max_retries=2`, `dpi=200`, and `max_image_dimension=2048`. `enable_image_enhancement=None` uses the PDF settings. The graph and image enhancer are initialized on demand.
2. `extract_from_pdf()` converts the input to a `Path` and raises `FileNotFoundError` if the path does not exist. `generate_processing_id()` creates the extraction ID. If checkpointing is enabled and the caller omitted `thread_id`, `generate_thread_id()` derives one from the path and the processing ID.
3. `create_initial_state()` initializes the graph's shared `ExtractionState` dictionary with `status="pending"`, `current_step="initialized"`, an empty page-image list, empty results and validation, and a retry count of zero. The runner passes in `custom_schema`, `profile_override`, and `modality_override`. `use_adaptive_extraction` starts as `True`. Nodes use `update_state()` to return a new state dictionary while reusing the large `page_images` list by reference. [Runner setup](../src/pipeline/runner.py#L52) · [State factory](../src/pipeline/state.py#L549) · [State updates](../src/pipeline/state.py#L649)
4. `_ensure_workflow_initialized()` calls `create_extraction_workflow(preprocess_fn=self._preprocess_node, ...)` once per runner and stores the orchestrator and compiled graph. The factory wires the agents, calls `OrchestratorAgent.build_workflow()`, and calls `compile_workflow()`. `OrchestratorAgent.run_extraction()` invokes the compiled graph and writes elapsed time to `total_processing_ms` on the returned state. Unhandled execution failures are raised as `OrchestrationError`. [Graph construction](../src/agents/orchestrator.py#L396) · [Graph invocation](../src/agents/orchestrator.py#L679)

### Turn the document into page images

`_preprocess_node()` runs first. It reads `pdf_path`, calls `_load_and_convert_file()`, and calculates the input file's SHA-256 digest with `_calculate_file_hash()`. On success it writes `page_images`, `pdf_hash`, `status="analyzing"`, and `current_step="preprocessed"`. It also computes elapsed preprocessing time as `preprocessing_ms` in its return value. On failure it adds an error and returns `status="failed"` with `current_step="preprocessing_failed"`. The graph currently has outgoing edges from this node regardless of that status. [Preprocessing node](../src/pipeline/runner.py#L337)

| Runner helper | Work it performs |
| --- | --- |
| `_load_and_convert_file(file_path)` | Sends recognized non-PDF extensions to `FileProcessorFactory.process()`, such as images, DOCX, spreadsheets, DICOM, and EDI. PDF paths and paths that do not match a recognized non-PDF extension go through `_load_and_convert_pdf()`. |
| `_load_and_convert_pdf(pdf_path)` | Opens the file in PyMuPDF. Renders each page at `dpi / 72`, produces PNG bytes, enhances and resizes them when needed, and reads the existing PDF text layer with `page.get_text("text")`. |
| `_convert_pdf_bytes_to_images(pdf_bytes)` | Performs the same PDF rendering steps with `fitz.open(stream=pdf_bytes, filetype="pdf")`. |
| `_enhance_image_bytes(png_bytes, page_number)` | When enabled, decodes the image with OpenCV, measures sharpness with Laplacian variance, and skips enhancement above `500`. Otherwise it applies adaptive contrast to the luminance channel and light color denoising. Disabled enhancement, missing dependencies, and errors leave the original bytes in use. |
| `_resize_image(png_bytes, max_dimension)` | Uses Pillow and LANCZOS resampling to fit within the maximum dimension while preserving the aspect ratio. |
| `_calculate_file_hash(file_path)` | Reads the original file in 8,192-byte chunks and returns its SHA-256 hex digest. |

Each page dictionary has `page_number` starting at 1, `width`, `height`, `data_uri`, `base64_encoded`, and `text_content`. The image is the visual input to the vision-language model (VLM). `text_content` can supplement it when a text layer exists. A scanned PDF can produce an empty text string. This PyMuPDF call reads embedded text. [Page conversion](../src/pipeline/runner.py#L393) · [Format dispatch](../src/preprocessing/file_factory.py#L42)

### Analyze, extract, and validate

| Graph stage | Function names | What changes in the state |
| --- | --- | --- |
| Optional document splitting | `_run_splitter()` | Detects document boundaries in the input. This concerns document segments. Multi-record extraction has its own record detector. |
| Adaptive analysis | `_determine_pipeline()` → `_run_layout()` → `_run_components()` → optional `_run_table_detector()` → `_run_schema_generator()` | Builds layout information, component maps, and an adaptive schema from the pages. |
| Legacy analysis | `_run_analyzer()` → `_run_extractor()` | Uses the analyzer for classification and schema selection before extraction. The legacy analysis path runs table detection when a table detector is wired and the adaptive agents are absent. |
| Field extraction | `_run_extractor()` | Runs the legacy extractor. With `dual_vlm` enabled and all dual-VLM nodes wired, it hands off to `_run_extractor_pass1()`, then `_run_extractor_pass2()`, then the `_reconcile_state()` closure. Reconciliation merges the two passes and can populate `merged_extraction_v2` and `provenance_index` alongside `merged_extraction`. |
| Validation and optional review by a model | `_run_validator()` → optional `_run_critic()` → `_combiner_node()` | Records validation and confidence. When enabled, the critic adds a second opinion, which the combiner uses to update the confidence signals before routing. |

The analysis path and extraction engine are separate choices. The graph can build an adaptive schema and still use the legacy extraction engine. The factory defaults to attempting adaptive analysis, document splitting, and table detection. Dual-VLM and critic nodes depend on extraction settings and successful initialization. [Graph wiring](../src/agents/orchestrator.py#L478) · [Workflow factory](../src/agents/orchestrator.py#L1608)

The runner supplies the client and page images. The agents make model calls. For example, `BaseAgent.send_vision_request()` constructs a `VisionRequest` with the image and prompts, then uses the selected backend or the shared `LMStudioClient`. The CLI supplies that client with the configured model ID and endpoint. [Agent model calls](../src/agents/base.py#L237) · [CLI client construction](../main.py#L774)

### Complete, retry, or request human review

`_route_node()` sets `current_step="routing"`. `_determine_route()` calls `_route_with_reason()` to choose the next node using the current failure status, critic recommendation, validation flags, confidence level, and remaining retries. [Routing rules](../src/agents/orchestrator.py#L1260)

- **Complete.** High confidence with valid extraction can finish immediately. Medium confidence can be accepted after the retry budget is exhausted if no earlier rule requests review. `_complete_node()` calls `complete_extraction()`, which sets `status="completed"`, records the end time, and copies the merged fields into `final_output` by default.
- **Retry.** `_retry_node()` increments `retry_count`, clears stale extraction and validation data, and resets confidence to `0.0`. When adaptive routing is wired, `_determine_retry_target()` sees that reset value. It sends the first adaptive retry back to schema generation because the current confidence is below `0.5` and `retry_count` is at most `1`. Later retries go directly back to `extract`. The graph reuses the page images.
- **Human review.** `_human_review_node()` flags the result for a reviewer and provides the reason. Without checkpointing it returns that review state. With a working checkpointer and LangGraph interrupt support, the node can pause and hand control back to the caller for later continuation.

`extract_from_pdf()` returns the state it receives from the orchestrator. A returned state can represent completion or a need for review. Look at `status` and `errors` before using the data. [Retry and review implementation](../src/agents/orchestrator.py#L1362) · [Completion helper](../src/pipeline/state.py#L728)

## 3. In-memory PDF flow

`extract_from_bytes()` creates a processing ID, computes the digest directly from `pdf_bytes`, and creates state using `filename` as `pdf_path`. `_convert_pdf_bytes_to_images()` renders the bytes and the runner saves the images with `current_step="preprocessed"`. If rendering fails, the method records the error and returns a failed state before invoking LangGraph. After successful conversion it calls `_ensure_workflow_initialized()` and `OrchestratorAgent.run_extraction(initial_state, thread_id=None)`.

The graph still begins at `_preprocess_node()`. That node attempts to read the filename as a path even when the state already contains rendered pages. There is a mismatch between the intended in-memory flow and the current implementation. [Byte entry point](../src/pipeline/runner.py#L186) · [Graph entry node](../src/agents/orchestrator.py#L523)

## 4. Multi-record flow

`extract_multi_record()` checks the input path, calls `_load_and_convert_file()`, and creates `MultiRecordExtractor` with the runner's client. The extractor then does the following in `MultiRecordExtractor.extract_document()`.

1. **Select pages.** Filter the already-rendered pages by the inclusive, 1-based `start_page` and `end_page` options. Raise `ValueError` if the selection is empty.
2. **Define one schema.** Call `detect_document_type()` and `generate_schema()` on the first selected page. The detection step identifies the document type, entity type, and primary identifier field.
3. **Find records on each page.** Call `detect_record_boundaries()` and assign document-wide record IDs. Call `extract_single_record()` for each boundary. With schema decomposition enabled, `_split_schema_for_extraction()` can divide a large schema and `_extract_single_chunk()` reads the field groups. `_validate_field_types()` normalizes extracted types.
4. **Apply quality checks.** `_validate_extraction()` and `_correct_low_confidence_fields()` run when configured and appropriate. `_consensus_extract_critical_fields()` can add consensus checks for selected fields. `_calibrate_confidence()` calculates the final per-record confidence from the available signals.
5. **Return `DocumentExtractionResult`.** It contains the schema, records, page and record counts, processing time, and VLM call count. Each `ExtractedRecord` carries its original page number, primary identifier, field values, and confidence. `DocumentExtractionResult.to_dict()` converts the result to a dictionary.

This method calls the extractor directly, so the graph's checkpointing, retry routing, and human-review node do not participate. The runner renders the whole file before the extractor filters pages. [Runner method](../src/pipeline/runner.py#L785) · [Multi-record loop](../src/extraction/multi_record.py#L1420)

## 5. Checkpoints and reviewer corrections

A `processing_id` identifies the extraction. A `thread_id` identifies the graph conversation that owns the checkpoints. Supply and retain a `thread_id` explicitly if you need to resume a run. The runner returns the extraction state, which does not add the thread ID as a dedicated output field. The orchestrator selects SQLite by default and targets `.extraction_checkpoints/checkpoints.db` relative to the working directory. For the SQLite initialization issue in this checkout, see [Implementation notes](#7-implementation-notes). [ID helpers](../src/agents/orchestrator.py#L2106) · [Checkpoint setup](../src/agents/orchestrator.py#L186)

- `get_checkpoint_status(thread_id)` calls `OrchestratorAgent.get_checkpoint_state()`. With a state available it reports the IDs, status, step, confidence, retry count, errors, and warnings. If the lookup returns no state, it returns `None`.
- `resume_extraction(thread_id, human_corrections=...)` gets the checkpoint first and raises `OrchestrationError` if the lookup returns `None`. It passes the thread ID, the checkpoint's processing ID, and the corrections to `OrchestratorAgent.resume_extraction()`.
- `human_corrections=None` requests a plain checkpoint resume. For a human-review interrupt, pass `{}` to accept the existing fields or `{"field_name": corrected_value}` to revise them. The orchestrator sends those dictionaries through `Command(resume=...)` and applies them in `OrchestratorAgent._apply_human_corrections()`.
- `PipelineRunner._apply_human_corrections()` remains in the file as a helper. It updates `merged_extraction` with corrected field envelopes, sets confidence to `1.0` for corrected fields, and marks the state complete with step `human_corrected`. The public runner resume method delegates to the orchestrator's separate helper, which records the corrections and calls `complete_extraction()`.

Checkpoint lookups and resumes also build their own LangGraph configuration. The initial run can add a tenant namespace when that data is in state. The runner forwards the processing ID on resume, and the orchestrator has a separate tenant argument. Inspect those namespace values when diagnosing checkpoint lookup or resume failures. [Runner checkpoint methods](../src/pipeline/runner.py#L251) · [Orchestrator checkpoint methods](../src/agents/orchestrator.py#L842) · [Human corrections](../src/agents/orchestrator.py#L1510)

## 6. Reading and exporting the result

For a graph run, `get_extraction_result(state)` reads `merged_extraction` into `fields` and returns the processing ID, document type, selected schema, confidence, `success`, `requires_review`, errors, warnings, and processing time. It derives `success` from `status == "completed"` and `requires_review` from `status == "human_review"`. The full state holds additional details such as per-field metadata, validation, and optional provenance. The helper formats a dictionary for the caller. Export files are written by callers such as the CLI and API. [Result adapter](../src/pipeline/runner.py#L903) · [CLI export calls](../main.py#L798)

Example for an ordinary PDF with a configured vision model and checkpointing disabled.

```python
from src.pipeline.runner import PipelineRunner, get_extraction_result

runner = PipelineRunner(enable_checkpointing=False)
state = runner.extract_from_pdf("sample.pdf")
result = get_extraction_result(state)

if result["success"]:
    print(result["fields"])
elif result["requires_review"]:
    print("Review needed", result["processing_id"])
else:
    print(result["errors"])
```

## 7. Implementation notes

| Behavior in this checkout | What to look for |
| --- | --- |
| In-memory input still hits disk preprocessing | `_preprocess_node()` tries to open `state["pdf_path"]` even with `page_images` already populated. A synthetic state with a nonexistent filename returned `preprocessing_failed` when passed through that node. |
| Default SQLite checkpoint initialization fails with the installed LangGraph packages | `SqliteSaver.from_conn_string()` returns a context manager. `_create_checkpointer()` passes it through as the saver, and `compile_workflow()` rejects it with `TypeError`. The documented checkpoint and review sequence describes how the code is designed to run with a valid saver. |
| Stored dimensions are captured before resizing | Compare `width` and `height` with the decoded PNG if you need absolute image coordinates. Resizing can change the pixels without changing those metadata values. |
| Timing field names differ | The runner's summary reads `total_processing_ms`, which `run_extraction()` writes after graph invocation. The initial graph state and multi-record result use `total_processing_time_ms`. |
