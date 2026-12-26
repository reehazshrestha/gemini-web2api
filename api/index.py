import json
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from gemini_web2api.config import CONFIG, load_runtime_config
from gemini_web2api.models import MODELS, resolve_model
from gemini_web2api.gemini import generate, generate_stream
from gemini_web2api.tools import messages_to_prompt, parse_tool_calls
from gemini_web2api.server import _upload_images


load_runtime_config()
app = FastAPI()


def authorized(request: Request) -> bool:
    keys = CONFIG.get("api_keys", [])

    # If no API keys are configured, allow access.
    if not keys:
        return True

    auth = request.headers.get("authorization", "")

    if auth.startswith("Bearer ") and auth[7:] in keys:
        return True

    if request.headers.get("x-api-key", "") in keys:
        return True

    if request.headers.get("x-goog-api-key", "") in keys:
        return True

    return False


@app.get("/")
async def root():
    return {
        "status": "ok",
        "version": "1.1.0",
        "models": list(MODELS.keys()),
    }


@app.get("/api/v1/models")
@app.get("/v1/models")
async def models(request: Request):
    if not authorized(request):
        return JSONResponse(
            {"error": {"message": "invalid api key"}},
            status_code=401,
        )

    return {
        "object": "list",
        "data": [
            {
                "id": name,
                "object": "model",
                "created": 1700000000,
                "owned_by": "google",
                "description": cfg["desc"],
            }
            for name, cfg in MODELS.items()
        ],
    }


@app.post("/api/v1/chat/completions")
@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    if not authorized(request):
        return JSONResponse(
            {"error": {"message": "invalid api key"}},
            status_code=401,
        )

    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            {"error": {"message": "invalid JSON body"}},
            status_code=400,
        )

    if not isinstance(body, dict):
        return JSONResponse({"error": {"message": "JSON body must be an object"}}, status_code=400)
    if "model" in body and not isinstance(body["model"], str):
        return JSONResponse({"error": {"message": "model must be a string"}}, status_code=400)

    model_name = body.get(
        "model",
        CONFIG.get("default_model", "gemini-3.6-flash"),
    )

    # IMPORTANT:
    # resolve_model() returns:
    # model_name, model_id, think_mode, error, extra_fields
    (
        model_name,
        model_id,
        think_mode,
        error,
        extra_fields,
    ) = resolve_model(model_name)

    if error:
        return JSONResponse(
            {"error": {"message": error}},
            status_code=400,
        )

    messages = body.get("messages", [])

    if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
        return JSONResponse(
            {"error": {"message": "messages is required"}},
            status_code=400,
        )

    try:
        prompt, images = messages_to_prompt(
            messages,
            body.get("tools"),
            body.get("tool_choice", "auto"),
        )
    except Exception as e:
        return JSONResponse(
            {
                "error": {
                    "message": f"Failed to process messages: {str(e)}"
                }
            },
            status_code=400,
        )

    if not prompt.strip():
        return JSONResponse(
            {"error": {"message": "empty prompt"}},
            status_code=400,
        )

    try:
        file_refs = await run_in_threadpool(_upload_images, images)
    except Exception as error:
        return JSONResponse({"error": {"message": f"image processing failed: {error}"}}, status_code=502)

    tools = body.get("tools")
    tool_choice = body.get("tool_choice", "auto")
    stream = body.get("stream", False)
    buffered_message = None
    finish_reason = "stop"
    if tools and tool_choice != "none":
        try:
            text = await run_in_threadpool(generate, prompt, model_id, think_mode, file_refs, extra_fields)
            text, tool_calls = parse_tool_calls(text)
            buffered_message = {"role": "assistant", "content": text or None}
            if tool_calls:
                buffered_message["tool_calls"] = tool_calls
                finish_reason = "tool_calls"
        except Exception as error:
            return JSONResponse({"error": {"message": f"upstream error: {error}"}}, status_code=502)


    # ---------------------------------------------------------
    # STREAMING
    # ---------------------------------------------------------
    if stream:

        def generate_sse():
            completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

            first = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant"
                        },
                        "finish_reason": None,
                    }
                ],
            }

            yield f"data: {json.dumps(first)}\n\n"

            try:
                if buffered_message is not None:
                    chunk = {
                        "id": completion_id, "object": "chat.completion.chunk",
                        "created": int(time.time()), "model": model_name,
                        "choices": [{"index": 0, "delta": buffered_message, "finish_reason": finish_reason}],
                    }
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                    yield "data: [DONE]\n\n"
                    return
                for delta in generate_stream(
                    prompt,
                    model_id,
                    think_mode,
                    file_refs=file_refs,
                    extra_fields=extra_fields,
                ):
                    chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "content": delta
                                },
                                "finish_reason": None,
                            }
                        ],
                    }

                    yield (
                        f"data: "
                        f"{json.dumps(chunk, ensure_ascii=False)}"
                        f"\n\n"
                    )

            except Exception as e:
                error_chunk = {
                    "error": {
                        "message": str(e)
                    }
                }

                yield (
                    f"data: "
                    f"{json.dumps(error_chunk, ensure_ascii=False)}"
                    f"\n\n"
                )

                yield "data: [DONE]\n\n"
                return

            final = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": "stop",
                    }
                ],
            }

            yield f"data: {json.dumps(final)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            generate_sse(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # ---------------------------------------------------------
    # NON-STREAMING
    # ---------------------------------------------------------
    try:
        text = buffered_message["content"] if buffered_message is not None else await run_in_threadpool(
            generate, prompt,
            model_id,
            think_mode,
            file_refs=file_refs,
            extra_fields=extra_fields,
        )

    except Exception as e:
        return JSONResponse(
            {
                "error": {
                    "message": f"upstream error: {str(e)}"
                }
            },
            status_code=502,
        )

    completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "message": {
                    **(buffered_message or {"role": "assistant", "content": text}),
                },
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": len(prompt) // 4,
            "completion_tokens": len(text or "") // 4,
            "total_tokens": (
                len(prompt) + len(text or "")
            ) // 4,
        },
    }
