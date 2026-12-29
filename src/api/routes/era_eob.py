"""Generate reviewable EOB drafts without adding ERA uploads to document history."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile
from starlette.concurrency import run_in_threadpool

from src.api.routes.auth import UserResponse, get_current_user
from src.export.era_eob import issue_message, render_eob_html, render_eob_pdf
from src.pipeline.document_job import protect_document
from src.pipeline.era_eob import FIELDS, PRESETS, build_eob_draft, select_fields
from src.security.rbac import Permission


router = APIRouter()
MAX_UPLOAD_BYTES = 2 * 1024 * 1024


@router.get("/era-eob/options", dependencies=[Depends(get_current_user)])
def eob_options() -> dict:
    return {
        "fields": [{"id": key, "label": label} for key, (label, _) in FIELDS.items()],
        "presets": [{"id": key, **preset} for key, preset in PRESETS.items()],
    }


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
) -> dict | Response:
    permissions = user.permissions
    hidden = protect_document(False, None) or Permission.PHI_VIEW.value not in permissions
    download_hidden = hidden or not {Permission.DOCUMENT_EXPORT.value, Permission.PHI_EXPORT.value}.issubset(permissions)

    try:
        selected, unresolved = select_fields(mode, preset, fields or [], instructions)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None

    if file.size is not None and file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="ERA files must be 2 MB or smaller.")
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="ERA files must be 2 MB or smaller.")
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(status_code=422, detail="Upload an X12 835 in ASCII or UTF-8 encoding.") from None

    result = await run_in_threadpool(
        build_eob_draft, content, selected, hide_identifiers=download_hidden if download else hidden,
    )
    if download is not None:
        if result["outcome"] == "invalid" or not result["claims"]:
            raise HTTPException(status_code=422, detail="The ERA did not produce a draft to download.")
        if claim_number > len(result["claims"]):
            raise HTTPException(status_code=404, detail="The selected claim was not found in the ERA.")
        html = render_eob_html(result["claims"][claim_number - 1], result["issues"], unresolved)
        return Response(
            await run_in_threadpool(render_eob_pdf, html, claim_number) if download == "pdf" else html,
            media_type="application/pdf" if download == "pdf" else "text/html",
            headers={"Cache-Control": "no-store", "Content-Disposition": f'attachment; filename="eob-draft-claim-{claim_number}.{download}"'},
        )

    for item in [result, *result["claims"]]:
        for issue in item["issues"]:
            issue["message"] = issue_message(issue)
    response.headers["Cache-Control"] = "no-store"
    return {
        **result,
        "instructions_need_review": unresolved,
        "can_download": bool(result["claims"]),
        "download_masks_identifiers": download_hidden,
    }
