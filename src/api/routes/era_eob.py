"""Generate reviewable EOB drafts without adding ERA uploads to document history."""

import json
import logging
import os
from typing import Annotated, Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile
from pydantic import BaseModel, Field
from redis.exceptions import RedisError
from starlette.concurrency import run_in_threadpool

from src.api.routes.auth import UserResponse, get_current_user
from src.export.era_eob import issue_message, render_claim_pdf, render_eob_html
from src.export.era_testing import create_run, export_test_draft, testing_root
from src.pipeline.document_job import protect_document
from src.pipeline.era_codes import ADJUSTMENT_CODES_URL, REMARK_CODES_URL
from src.pipeline.era_eob import (
    FIELDS,
    PRESETS,
    SCAN_STANDARD_FIELDS,
    build_eob_draft,
    project_eob_draft,
    resolve_instructions,
    select_fields,
)
from src.pipeline.era_scan import (
    MAX_SCAN_BYTES,
    ScanInputError,
    ScanModelError,
    evaluate_remittance_scan,
    is_scan_upload,
)
from src.queue.celery_app import celery_app
from src.security.rbac import Permission


router = APIRouter()
logger = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 2 * 1024 * 1024
_SCAN_DRAFT_SECONDS = 30 * 60
_SCAN_PREFIX = "era-eob:scan:"
MaskingRequirement = Literal["server_policy", "export_permissions"]


def _privacy(user: UserResponse) -> tuple[bool, MaskingRequirement | None]:
    permissions = user.permissions
    if protect_document(False, None):
        return True, "server_policy"
    hidden = Permission.PHI_VIEW.value not in permissions
    if hidden or not {Permission.DOCUMENT_EXPORT.value, Permission.PHI_EXPORT.value}.issubset(permissions):
        return hidden, "export_permissions"
    return hidden, None


def _download_draft(result: dict, unresolved: bool, download: Literal["pdf", "html"], claim_number: int) -> Response:
    if result["outcome"] == "invalid" or not result["claims"]:
        raise HTTPException(status_code=422, detail="The ERA did not produce a draft to download.")
    if claim_number > len(result["claims"]):
        raise HTTPException(status_code=404, detail="The selected claim was not found in the ERA.")
    claim = result["claims"][claim_number - 1]
    content = (render_claim_pdf(claim, result["issues"], unresolved) if download == "pdf"
               else render_eob_html(claim, result["issues"], unresolved))
    return Response(
        content,
        media_type="application/pdf" if download == "pdf" else "text/html",
        headers={"Cache-Control": "no-store", "Content-Disposition": f'attachment; filename="eob-draft-claim-{claim_number}.{download}"'},
    )


def _export_in_testing(raw: bytes, masked: dict, unresolved: bool, *, stages: dict | None = None) -> None:
    try:
        root = testing_root()
        export_test_draft(root, create_run(root), raw, masked, unresolved=unresolved, stages=stages)
    except (OSError, ValueError, RuntimeError) as exc:
        logger.warning("ERA testing artifact write failed (%s)", type(exc).__name__)


def _testing_enabled() -> bool:
    return os.getenv("ERA_TESTING_EXPORT", "").lower() in {"1", "true"}


def _scan_draft(raw: bytes, filename: str | None, selected: list[str], user: UserResponse, unresolved: bool) -> dict:
    export_testing = _testing_enabled()
    stages = {} if export_testing else None
    try:
        report = evaluate_remittance_scan(raw, filename, audit=stages) if export_testing else evaluate_remittance_scan(raw, filename)
    except ScanInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except ScanModelError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from None
    hidden, masking_requirement = _privacy(user)
    result = project_eob_draft(report, selected, hide_identifiers=hidden)
    draft_id = None
    if result["claims"] or export_testing:
        masked = result if hidden else project_eob_draft(report, selected, hide_identifiers=True)
        if export_testing:
            stages["initial"] = project_eob_draft(stages["initial"], selected, hide_identifiers=True)
            _export_in_testing(raw, masked, unresolved, stages=stages)
    if result["claims"]:
        # The short-lived snapshot contains only projected fields, never the upload or raw model response.
        draft = {"owner": user.user_id, "masked": masked, "unresolved": unresolved}
        if masking_requirement is None:
            draft["full"] = result
        candidate = uuid4().hex
        try:
            celery_app.backend.client.set(_SCAN_PREFIX + candidate, json.dumps(draft), ex=_SCAN_DRAFT_SECONDS)
            draft_id = candidate
        except RedisError:
            pass
    return {**result, "draft_id": draft_id, "source_kind": "scan", "can_download": draft_id is not None,
            "download_masks_identifiers": masking_requirement is not None,
            "download_masking_requirement": masking_requirement}


@router.get("/era-eob/scans/{draft_id}/download")
def download_scan_draft(
    draft_id: UUID,
    user: Annotated[UserResponse, Depends(get_current_user)],
    download: Literal["pdf", "html"] = "pdf",
    claim_number: Annotated[int, Query(ge=1)] = 1,
    mask_phi: bool = False,
) -> Response:
    try:
        stored = celery_app.backend.client.get(_SCAN_PREFIX + draft_id.hex)
    except RedisError:
        raise HTTPException(status_code=503, detail="Scan downloads are temporarily unavailable.") from None
    draft = json.loads(stored) if stored else None
    if not draft or draft["owner"] != user.user_id:
        raise HTTPException(status_code=404, detail="Scan draft unavailable. Generate the draft again to download it.")
    _, masking_requirement = _privacy(user)
    result = draft["masked"] if masking_requirement or mask_phi else draft.get("full", draft["masked"])
    return _download_draft(result, draft["unresolved"], download, claim_number)


@router.get("/era-eob/options", dependencies=[Depends(get_current_user)])
def eob_options() -> dict:
    return {
        "fields": [{"id": key, "label": label} for key, (label, _) in FIELDS.items()],
        "presets": [{"id": key, **preset} for key, preset in PRESETS.items()],
        "code_references": {"adjustments": ADJUSTMENT_CODES_URL, "remarks": REMARK_CODES_URL},
    }


class EobInstructions(BaseModel):
    instructions: str = Field(min_length=1, max_length=1200)


@router.post("/era-eob/interpret", dependencies=[Depends(get_current_user)])
def interpret_eob_instructions(request: EobInstructions, response: Response) -> dict:
    fields, unresolved = resolve_instructions(request.instructions)
    response.headers["Cache-Control"] = "no-store"
    return {"fields": fields, "unresolved": unresolved}


@router.post("/era-eob/draft", response_model=None)
async def generate_eob_draft(
    *,
    response: Response,
    user: Annotated[UserResponse, Depends(get_current_user)],
    file: Annotated[UploadFile, File()],
    mode: Annotated[Literal["preset", "fields", "instructions"], Form()] = "preset",
    preset: Annotated[str, Form(max_length=32)] = "standard",
    fields: Annotated[list[str] | None, Form(max_length=len(FIELDS))] = None,
    instructions: Annotated[str, Form(max_length=1200)] = "",
    download: Literal["pdf", "html"] | None = None,
    claim_number: Annotated[int, Query(ge=1)] = 1,
    mask_phi: bool = False,
) -> dict | Response:
    hidden, masking_requirement = _privacy(user)

    try:
        selected, unresolved = select_fields(mode, preset, fields or [], instructions)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None

    prefix = await file.read(12)
    scan = is_scan_upload(file.filename, prefix)
    limit = MAX_SCAN_BYTES if scan else MAX_UPLOAD_BYTES
    size_label = "Scans must be 20 MB or smaller." if scan else "X12 835 files must be 2 MB or smaller."
    if file.size is not None and file.size > limit:
        raise HTTPException(status_code=413, detail=size_label)
    raw = prefix + await file.read(limit + 1 - len(prefix))
    if len(raw) > limit:
        raise HTTPException(status_code=413, detail=size_label)

    if scan:
        if download is not None:
            raise HTTPException(status_code=422, detail="Generate a scan draft before downloading it.")
        if mode == "preset" and preset == "standard":
            selected.extend(SCAN_STANDARD_FIELDS)
        result = await run_in_threadpool(_scan_draft, raw, file.filename, selected, user, unresolved)
    else:
        try:
            content = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise HTTPException(status_code=422, detail="Upload an X12 835, PDF, or supported image.") from None
        mask_identifiers = (masking_requirement is not None or mask_phi) if download else hidden
        result = await run_in_threadpool(build_eob_draft, content, selected, hide_identifiers=mask_identifiers)
        if download is not None:
            return await run_in_threadpool(_download_draft, result, unresolved, download, claim_number)
        if _testing_enabled():
            masked = result if hidden else await run_in_threadpool(build_eob_draft, content, selected, hide_identifiers=True)
            await run_in_threadpool(_export_in_testing, raw, masked, unresolved)
        result.update(can_download=bool(result["claims"]), download_masks_identifiers=masking_requirement is not None,
                      download_masking_requirement=masking_requirement)

    for item in [result, *result["claims"]]:
        for issue in item["issues"]:
            issue["message"] = issue_message(issue)
    response.headers["Cache-Control"] = "no-store"
    return {
        **result,
        "instructions_need_review": unresolved,
    }
