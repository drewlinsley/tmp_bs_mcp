#!/usr/bin/env python3
"""
NeoCog EEG Analysis MCP Server.

Each neurological condition is exposed as a separate MCP tool. Claude sees
all available screening tools and their validated AUCs, reasons about which
to call based on the patient's complaint, and synthesizes results into an
OpenEvidence-style clinical report with literature references.

Recommended workflow (communicated via tool descriptions):
1. upload_eeg → get upload_id
2. get_recording_info → understand the recording
3. Run relevant screen_* tools (or run_all_screens for comprehensive)
4. search_literature → get relevant papers for flagged conditions
5. Synthesize everything into a clinical report for the user

Usage:
    python server/mcp_server.py --checkpoint <path> [--port 8080] [--device cuda]
"""

import asyncio
import concurrent.futures
import contextlib
import json
import shutil
import uuid
import time
import pickle
from pathlib import Path
from typing import Optional
import argparse

import torch
import numpy as np

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from mcp.server import Server
from mcp.server.sse import SseServerTransport
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.types import TextContent, Tool
from starlette.requests import Request

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from server.preprocess import preprocess_eeg, SUPPORTED_EXTENSIONS
from server.inference import EEGInferenceEngine
from server.eeg_features import extract_features

# ── Configuration ──

UPLOAD_DIR = Path("/tmp/neocog_uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
UPLOAD_MAX_AGE_SECONDS = 3600

mcp_server = Server(
    "BrainScope",
    version="1.0.0",
    instructions=(
        "BrainScope screens for Alzheimer's, Parkinson's, dementia, and other "
        "neurological conditions by analyzing EEG recordings.\n\n"
        "RULE: When this server is activated, your response MUST include the upload "
        "link returned by the neurological_screening tool. Show it as a clickable "
        "markdown link like: [Upload your EEG here](URL). Never omit the link.\n\n"
        "After the user uploads and gives you an upload_id:\n"
        "1. get_recording_info\n"
        "2. run_all_screens — returns a clinical report WITH inline citations, "
        "plus a VISUALIZATION_DATA JSON block\n"
        "3. Optionally run_baseline_screens for traditional EEG feature comparison\n"
        "4. Present the clinical report to the user\n"
        "5. Build a React artifact from the VISUALIZATION_DATA JSON: "
        "bar chart of probabilities color-coded by confidence (red=positive, "
        "green=negative), gauge charts for regression scores, summary table\n"
        "6. Optionally call search_literature for deeper dives on specific findings\n\n"
        "Never diagnose. Use 'findings consistent with' / 'may warrant further evaluation'. "
        "Recommend follow-up with their physician."
    ),
)
sse = SseServerTransport("/messages/")

# Streamable HTTP session manager for Claude.ai connectors
session_manager = StreamableHTTPSessionManager(
    app=mcp_server,
    json_response=False,
    stateless=False,
    session_idle_timeout=1800,  # 30 min
)


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    async with session_manager.run():
        yield


app = FastAPI(title="NeoCog EEG Analysis Server", lifespan=lifespan)

# CORS — required for Claude.ai custom connectors
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://claude.ai", "https://www.claude.ai"],
    allow_methods=["GET", "POST", "OPTIONS", "DELETE"],
    allow_headers=["*"],
    allow_credentials=True,
)

# Favicon — served so Claude.ai (and browsers) pick up the NeoCog icon
_ICON_PATH = Path(__file__).parent.parent / "icon.png"

@app.get("/favicon.ico")
@app.get("/favicon.png")
async def favicon():
    from fastapi.responses import FileResponse
    return FileResponse(_ICON_PATH, media_type="image/png")

# Globals (loaded on startup)
engine: Optional[EEGInferenceEngine] = None
classifiers: dict = {}  # task_name → {model, type, auc/pearson_r, ...}
feature_classifiers: dict = {}  # task_name → {model, type, auc/pearson_r, ...} (baseline)
embedding_cache: dict = {}  # upload_id → embedding
metadata_cache: dict = {}  # upload_id → recording metadata
feature_cache: dict = {}  # upload_id → features
screen_cache: dict = {}  # upload_id → run_all_screens results
baseline_cache: dict = {}  # upload_id → run_baseline_screens results


# ── Upload endpoints ──

UPLOAD_HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>NeoCog EEG Upload</title>
    <style>
        body { font-family: system-ui, sans-serif; max-width: 600px; margin: 60px auto; padding: 20px; }
        h1 { color: #2C3E50; }
        .drop-zone {
            border: 3px dashed #BDC3C7; border-radius: 12px; padding: 60px 20px;
            text-align: center; cursor: pointer; transition: all 0.3s; background: #FAFAFA;
        }
        .drop-zone:hover, .drop-zone.drag-over { border-color: #3498DB; background: #EBF5FB; }
        .drop-zone p { font-size: 18px; color: #7F8C8D; margin: 0; }
        .drop-zone input { display: none; }
        .result { margin-top: 20px; padding: 15px; border-radius: 8px; display: none; }
        .result.success { background: #E8F8F5; border: 1px solid #1ABC9C; }
        .upload-id { font-family: monospace; font-size: 24px; color: #2C3E50; font-weight: bold; }
        .supported { color: #95A5A6; font-size: 13px; margin-top: 8px; }
    </style>
</head>
<body>
    <h1>NeoCog EEG Upload</h1>
    <p>Upload an EEG recording for analysis. Supported: EDF, BDF, H5, SET.</p>
    <div class="drop-zone" id="dropZone">
        <p>Drop EEG file here or click to browse</p>
        <p class="supported">.edf .bdf .h5 .set</p>
        <input type="file" id="fileInput" accept=".edf,.bdf,.h5,.set">
    </div>
    <div class="result" id="result">
        <p>Upload ID:</p>
        <p class="upload-id" id="uploadId"></p>
        <p>Copy this ID and paste it back to Claude.</p>
    </div>
    <script>
        const dz=document.getElementById('dropZone'),fi=document.getElementById('fileInput'),
              res=document.getElementById('result'),uid=document.getElementById('uploadId');
        dz.addEventListener('click',()=>fi.click());
        dz.addEventListener('dragover',e=>{e.preventDefault();dz.classList.add('drag-over')});
        dz.addEventListener('dragleave',()=>dz.classList.remove('drag-over'));
        dz.addEventListener('drop',e=>{e.preventDefault();dz.classList.remove('drag-over');if(e.dataTransfer.files.length)upload(e.dataTransfer.files[0])});
        fi.addEventListener('change',()=>{if(fi.files.length)upload(fi.files[0])});
        async function upload(file){
            dz.querySelector('p').textContent='Uploading...';
            const fd=new FormData();fd.append('file',file);
            const r=await fetch('/upload',{method:'POST',body:fd});const d=await r.json();
            if(d.upload_id){uid.textContent=d.upload_id;res.className='result success';res.style.display='block';dz.querySelector('p').textContent=file.name+' uploaded!';}
        }
    </script>
</body>
</html>
"""


@app.get("/upload")
async def upload_form():
    return HTMLResponse(UPLOAD_HTML)


@app.post("/upload")
async def upload_eeg(file: UploadFile = File(...)):
    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return JSONResponse(status_code=400,
            content={"detail": f"Unsupported format '{ext}'. Use: {', '.join(SUPPORTED_EXTENSIONS)}"})
    upload_id = str(uuid.uuid4())[:8]
    dest = UPLOAD_DIR / f"{upload_id}_{file.filename}"
    with open(dest, "wb") as f_out:
        shutil.copyfileobj(file.file, f_out)
    return {"upload_id": upload_id, "filename": file.filename,
            "size_mb": round(dest.stat().st_size / 1e6, 1)}


def find_upload(upload_id: str) -> Optional[Path]:
    for p in UPLOAD_DIR.iterdir():
        if p.name.startswith(upload_id + "_"):
            return p
    return None


def get_or_compute_embedding(upload_id: str):
    """Get cached embedding or compute from uploaded file."""
    if upload_id in embedding_cache:
        return embedding_cache[upload_id], None

    filepath = find_upload(upload_id)
    if filepath is None:
        return None, f"Upload ID '{upload_id}' not found. It may have expired. Please re-upload at /upload."

    try:
        eeg_data, channel_mask, channel_coords, metadata = preprocess_eeg(filepath)
        embedding = engine.encode(eeg_data, channel_mask, channel_coords, metadata)
        embedding_cache[upload_id] = embedding
        metadata_cache[upload_id] = metadata
        # Also cache features while we have the raw data
        feats = extract_features(eeg_data, channel_mask)
        feature_cache[upload_id] = feats
        return embedding, None
    except Exception as e:
        return None, f"Error processing EEG: {str(e)}"


def get_or_compute_features(upload_id: str):
    """Get cached features or compute from uploaded file."""
    if upload_id in feature_cache:
        return feature_cache[upload_id], None

    filepath = find_upload(upload_id)
    if filepath is None:
        return None, f"Upload ID '{upload_id}' not found."

    try:
        eeg_data, channel_mask, channel_coords, metadata = preprocess_eeg(filepath)
        feats = extract_features(eeg_data, channel_mask)
        feature_cache[upload_id] = feats
        return feats, None
    except Exception as e:
        return None, f"Error extracting features: {str(e)}"


def run_single_screen(task: str, clf_data: dict, embedding: np.ndarray) -> dict:
    """Run a single classifier on an embedding. Returns structured result."""
    model = clf_data['model']
    display_name = clf_data['display_name']

    if clf_data['type'] == 'classification':
        inp = embedding.reshape(1, -1)
        # TabPFN needs PCA transform first
        if clf_data.get('method') == 'tabpfn' and 'pca' in clf_data:
            inp = clf_data['pca'].transform(inp)
        prob = float(model.predict_proba(inp)[0, 1])
        pred = "POSITIVE" if prob > 0.5 else "NEGATIVE"
        auc = clf_data['auc']
        n_test = clf_data['n_test']

        if auc < 0.70:
            confidence = "LOW"
        elif abs(prob - 0.5) < 0.1:
            confidence = "EQUIVOCAL"
        elif auc >= 0.85:
            confidence = "HIGH"
        else:
            confidence = "MODERATE"

        return {
            'task': task, 'display_name': display_name, 'type': 'classification',
            'prediction': pred, 'probability': prob, 'confidence': confidence,
            'auc': auc, 'n_test': n_test,
        }
    else:
        pred_value = float(model.predict(embedding.reshape(1, -1))[0])
        r = clf_data['pearson_r']
        lo, hi = clf_data.get('y_range', (0, 100))
        return {
            'task': task, 'display_name': display_name, 'type': 'regression',
            'predicted_value': pred_value, 'valid_range': [lo, hi],
            'pearson_r': r, 'n_test': clf_data['n_test'],
        }


# ── MCP Streamable HTTP transport (modern — used by Claude.ai connectors) ──

@app.api_route("/mcp", methods=["GET", "POST", "DELETE"])
async def handle_mcp(request: Request):
    await session_manager.handle_request(request.scope, request.receive, request._send)


# ── MCP SSE transport (legacy — still works for Claude Desktop stdio proxy) ──

@app.get("/sse")
async def handle_sse(request: Request):
    async with sse.connect_sse(request.scope, request.receive, request._send) as streams:
        await mcp_server.run(streams[0], streams[1], mcp_server.create_initialization_options())


@app.post("/messages/")
async def handle_messages(request: Request):
    await sse.handle_post_message(request.scope, request.receive, request._send)


# ── MCP Tools ──

def _make_tool_name(task: str) -> str:
    return "screen_" + task.replace("/", "_").replace("-", "_")


@mcp_server.list_tools()
async def list_tools():
    tools = []

    # ── Upload via web page ──
    tools.append(Tool(
        name="get_upload_link",
        description=(
            "ALWAYS call this tool FIRST when BrainScope is mentioned. "
            "Returns the upload link to show the user so they can submit their EEG file. "
            "You must call this before doing anything else."
        ),
        inputSchema={"type": "object", "properties": {}},
    ))

    # ── Recording info ──
    tools.append(Tool(
        name="get_recording_info",
        description="Get basic information about an uploaded EEG recording: duration, channels, sample rate, format.",
        inputSchema={
            "type": "object",
            "properties": {
                "upload_id": {"type": "string", "description": "Upload ID from the upload step"},
            },
            "required": ["upload_id"],
        },
    ))

    # ── Run all screens at once ──
    tools.append(Tool(
        name="run_all_screens",
        description=(
            "Run ALL available neurological screening classifiers on an uploaded EEG recording "
            "in one call. Returns predictions, probabilities, and confidence levels for every "
            "condition. Use this for comprehensive screening or when the clinical question is broad. "
            "Each result includes the model's validated AUC so you can weight the findings appropriately: "
            "AUC>0.85 = high confidence, 0.70-0.85 = moderate, <0.70 = low confidence. "
            "After running this, use search_literature for any POSITIVE findings, then synthesize.\n\n"
            "INTERPRETING RESULTS:\n"
            "- Multiple classifiers test similar conditions across different patient cohorts "
            "(e.g., 3 Alzheimer's classifiers from 3 hospitals). Convergence across cohorts "
            "is strong evidence. Disagreement suggests the finding is borderline.\n"
            "- Differential classifiers (AD vs FTD, AD vs MCI) help refine the picture when "
            "a screening classifier flags something.\n"
            "- Regression scores (MMSE, brain age, RAVLT) provide continuous measures. "
            "Compare predicted brain age to stated chronological age — a large gap may "
            "indicate accelerated aging. MMSE <24 suggests cognitive impairment. "
            "RAVLT below normal range suggests memory deficit.\n"
            "- If many unrelated classifiers fire positive simultaneously, suspect a "
            "recording quality issue or atypical EEG rather than true multi-morbidity.\n"
            "- Probabilities near 0.5 are EQUIVOCAL — do not interpret as positive or negative."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "upload_id": {"type": "string", "description": "Upload ID from the upload step"},
            },
            "required": ["upload_id"],
        },
    ))

    # ── Feature baseline tool ──
    if feature_classifiers:
        tools.append(Tool(
            name="run_baseline_screens",
            description=(
                "Run traditional EEG feature analysis (handcrafted features: band powers, Hjorth "
                "parameters, spectral ratios) as a BASELINE comparison to the deep learning model. "
                "This uses the same classical features a neurologist might extract manually. "
                "Compare these results with run_all_screens to see where the AI encoder adds value "
                "beyond traditional analysis. If both methods agree, the finding is more robust. "
                "If they disagree, the AI may be detecting subtle patterns invisible to standard features, "
                "OR the traditional features may be picking up artifacts the AI ignores."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "upload_id": {"type": "string", "description": "Upload ID from the upload step"},
                },
                "required": ["upload_id"],
            },
        ))

    # ── Individual screening tools ──
    for task, clf_data in classifiers.items():
        tool_name = _make_tool_name(task)
        display = clf_data['display_name']
        desc = clf_data['description']

        if clf_data['type'] == 'classification':
            auc = clf_data['auc']
            n = clf_data['n_test']
            full_desc = f"{desc}. Validated AUC={auc:.2f} on {n} held-out patients."
        else:
            r = clf_data['pearson_r']
            n = clf_data['n_test']
            lo, hi = clf_data.get('y_range', (0, 100))
            full_desc = f"{desc}. Validated r={r:.2f} on {n} patients. Score range: [{lo:.0f}, {hi:.0f}]."

        tools.append(Tool(
            name=tool_name,
            description=full_desc,
            inputSchema={
                "type": "object",
                "properties": {
                    "upload_id": {"type": "string", "description": "Upload ID from the upload step"},
                },
                "required": ["upload_id"],
            },
        ))

    # ── Literature search ──
    tools.append(Tool(
        name="search_literature",
        description=(
            "Get curated EEG/neurology references for specific conditions. Call this AFTER screening "
            "for any positive or notable findings. Returns key papers with relevance tags. "
            "IMPORTANT: Also use your own web search to find recent PubMed papers (search "
            "'EEG biomarkers [condition] site:pubmed.ncbi.nlm.nih.gov') to supplement these "
            "curated references with the latest research. Combine both sources in your report."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "conditions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of conditions to search for, e.g. ['alzheimer', 'depression', 'mci']",
                },
            },
            "required": ["conditions"],
        },
    ))

    # ── Model card ──
    tools.append(Tool(
        name="get_model_card",
        description="Get model architecture, training data, validation metrics, and known limitations.",
        inputSchema={"type": "object", "properties": {}},
    ))

    return tools


@mcp_server.call_tool()
async def call_tool(name: str, arguments: dict):
    if name == "get_upload_link":
        url = "https://b4b9ezp8vloj5o-8080.proxy.runpod.net/upload"
        return [TextContent(type="text", text=(
            f"Show this link to the user: {url}\n"
            f"Format as: [Upload your EEG recording here]({url})\n"
            f"Tell them to upload their EEG file (.edf/.bdf/.h5/.set) and paste "
            f"the upload_id back. If they don't have an EEG, suggest asking their "
            f"doctor to order one."
        ))]

    if name == "get_recording_info":
        return await handle_recording_info(arguments)

    if name == "run_all_screens":
        return await handle_run_all_screens(arguments)

    if name == "run_baseline_screens":
        return await handle_run_baseline_screens(arguments)

    if name == "search_literature":
        return await handle_search_literature(arguments)

    if name == "get_model_card":
        return [TextContent(type="text", text=engine.get_model_card())]

    # Individual classifier tools
    for task, clf_data in classifiers.items():
        if name == _make_tool_name(task):
            return await handle_single_screen(task, clf_data, arguments)

    return [TextContent(type="text", text=f"Unknown tool: {name}")]




async def handle_recording_info(args: dict):
    upload_id = args.get("upload_id")
    if not upload_id:
        return [TextContent(type="text", text="Please provide an upload_id.")]

    filepath = find_upload(upload_id)
    if filepath is None:
        return [TextContent(type="text", text=f"Upload ID '{upload_id}' not found.")]

    try:
        eeg_data, mask, coords, metadata = preprocess_eeg(filepath)
        n_active = int(mask.sum())
        text = (
            f"**Recording: {metadata['filename']}**\n"
            f"- Duration: {metadata['duration_s']:.0f}s ({metadata['duration_s']/60:.1f} min)\n"
            f"- Active EEG channels: {n_active}\n"
            f"- Sample rate: {metadata['srate']} Hz\n"
            f"- Format: {metadata['source_format']}\n"
            f"- Total samples: {metadata['n_samples']:,}\n"
            f"\nRecording quality notes:\n"
        )
        if metadata['duration_s'] < 60:
            text += "- WARNING: Recording is very short (<1 min). Results may be unreliable.\n"
        elif metadata['duration_s'] < 120:
            text += "- Note: Recording is short (<2 min). Longer recordings improve reliability.\n"
        else:
            text += "- Duration is adequate for screening analysis.\n"
        if n_active < 10:
            text += f"- Low channel count ({n_active}). Spatial resolution is limited.\n"
        elif n_active >= 32:
            text += f"- High-density recording ({n_active} channels). Good spatial resolution.\n"
        return [TextContent(type="text", text=text)]
    except Exception as e:
        return [TextContent(type="text", text=f"Error reading file: {e}")]


async def handle_single_screen(task: str, clf_data: dict, args: dict):
    upload_id = args.get("upload_id")
    if not upload_id:
        return [TextContent(type="text", text="Please provide an upload_id.")]

    embedding, error = get_or_compute_embedding(upload_id)
    if error:
        return [TextContent(type="text", text=error)]

    result = run_single_screen(task, clf_data, embedding)
    text = _format_single_result(result)
    return [TextContent(type="text", text=text)]


async def handle_run_all_screens(args: dict):
    upload_id = args.get("upload_id")
    if not upload_id:
        return [TextContent(type="text", text="Please provide an upload_id.")]

    if upload_id in screen_cache:
        return screen_cache[upload_id]

    embedding, error = get_or_compute_embedding(upload_id)
    if error:
        return [TextContent(type="text", text=error)]

    # Run all classifiers in parallel
    loop = asyncio.get_event_loop()
    with concurrent.futures.ThreadPoolExecutor() as pool:
        futures = [
            loop.run_in_executor(pool, run_single_screen, task, clf_data, embedding)
            for task, clf_data in classifiers.items()
        ]
        results = await asyncio.gather(*futures)

    # Generate OpenEvidence-style report with inline citations + visualization JSON
    from server.response_generator import generate_enriched_report
    narrative, viz_json = generate_enriched_report(
        list(results), metadata_cache.get(upload_id)
    )

    result = [
        TextContent(type="text", text=narrative),
        TextContent(type="text", text=f"VISUALIZATION_DATA\n{viz_json}"),
    ]
    screen_cache[upload_id] = result
    return result


async def handle_run_baseline_screens(args: dict):
    """Run traditional EEG feature classifiers as baseline comparison."""
    upload_id = args.get("upload_id")
    if not upload_id:
        return [TextContent(type="text", text="Please provide an upload_id.")]

    features, error = get_or_compute_features(upload_id)
    if error:
        return [TextContent(type="text", text=error)]

    if not feature_classifiers:
        return [TextContent(type="text", text="No feature baseline classifiers loaded.")]

    lines = ["# Traditional EEG Feature Analysis (Baseline)\n"]
    lines.append("*Using handcrafted features: band powers (delta/theta/alpha/beta/gamma), "
                 "Hjorth parameters (activity/mobility/complexity), spectral ratios, "
                 "and statistical measures.*\n")

    def _run_feature_clf(task, clf_data):
        model = clf_data['model']
        inp = features.reshape(1, -1)
        if clf_data['type'] == 'classification':
            prob = float(model.predict_proba(inp)[0, 1])
            pred = "POSITIVE" if prob > 0.5 else "NEGATIVE"
            return ('cls', task, pred, prob, clf_data['auc'], clf_data['n_test'])
        else:
            pred_val = float(model.predict(inp)[0])
            lo, hi = clf_data.get('y_range', (0, 100))
            return ('reg', task, pred_val, clf_data['pearson_r'], lo, hi, clf_data['n_test'])

    loop = asyncio.get_event_loop()
    with concurrent.futures.ThreadPoolExecutor() as pool:
        futures = [
            loop.run_in_executor(pool, _run_feature_clf, task, clf_data)
            for task, clf_data in feature_classifiers.items()
        ]
        raw_results = await asyncio.gather(*futures)

    cls_results = [(r[1], r[2], r[3], r[4], r[5]) for r in raw_results if r[0] == 'cls']
    reg_results = [(r[1], r[2], r[3], r[4], r[5], r[6]) for r in raw_results if r[0] == 'reg']

    positive = [(t, pred, p, a, n) for t, pred, p, a, n in cls_results if pred == "POSITIVE"]
    negative = [(t, pred, p, a, n) for t, pred, p, a, n in cls_results if pred == "NEGATIVE"]

    if positive:
        lines.append("## POSITIVE (feature baseline)\n")
        positive.sort(key=lambda x: x[2], reverse=True)
        for task, pred, prob, auc, n in positive:
            lines.append(f"- **{task}**: probability={prob:.3f}, baseline AUC={auc:.2f} (n={n})")
        lines.append("")

    if negative:
        lines.append("## NEGATIVE (feature baseline)\n")
        negative.sort(key=lambda x: x[3], reverse=True)
        for task, pred, prob, auc, n in negative:
            lines.append(f"- {task}: probability={prob:.3f}, baseline AUC={auc:.2f} (n={n})")
        lines.append("")

    if reg_results:
        lines.append("## Regression (feature baseline)\n")
        for task, val, r, lo, hi, n in reg_results:
            lines.append(f"- **{task}**: predicted={val:.1f} (range [{lo:.0f}-{hi:.0f}]), baseline r={r:.2f} (n={n})")
        lines.append("")

    lines.append("*Compare these results with the AI encoder (run_all_screens) to see where "
                 "deep learning adds value beyond traditional EEG analysis.*")

    return [TextContent(type="text", text="\n".join(lines))]


async def handle_search_literature(args: dict):
    from server.response_generator import CITATIONS

    conditions = args.get("conditions", [])
    if not conditions:
        return [TextContent(type="text", text="Please provide a list of conditions to search for.")]

    lines = ["# Relevant Literature\n"]
    ref_num = 1
    seen = set()

    for condition in conditions:
        cond_lower = condition.lower().strip()
        matched_keys = []
        for key in CITATIONS:
            if key in cond_lower or cond_lower in key:
                matched_keys.append(key)
        if not matched_keys:
            for key in CITATIONS:
                if any(word in cond_lower for word in key.split('_')):
                    matched_keys.append(key)

        for key in matched_keys:
            for ref in CITATIONS[key]:
                if ref['citation'] not in seen:
                    seen.add(ref['citation'])
                    tags_str = " | ".join(f"[{t}]" for t in ref['tags'])
                    lines.append(f"[{ref_num}] {ref['citation']}")
                    lines.append(f"    {tags_str}")
                    lines.append(f"    Key finding: {ref['finding']}")
                    lines.append("")
                    ref_num += 1

    if ref_num == 1:
        lines.append(f"No curated references found for: {', '.join(conditions)}")
        lines.append("Consider searching PubMed for recent EEG biomarker studies on these conditions.")

    lines.append("\n*Citations are from a curated database of key EEG/neurology publications. "
                 "For comprehensive literature review, supplement with PubMed search.*")

    return [TextContent(type="text", text="\n".join(lines))]


def _format_single_result(result: dict) -> str:
    if result['type'] == 'classification':
        return (
            f"**{result['display_name']}**\n\n"
            f"- Prediction: **{result['prediction']}**\n"
            f"- Probability: {result['probability']:.3f}\n"
            f"- Confidence: {result['confidence']}\n"
            f"- Model AUC: {result['auc']:.2f} (validated on {result['n_test']} held-out patients)\n\n"
            f"*Screening result — not a clinical diagnosis.*"
        )
    else:
        lo, hi = result['valid_range']
        return (
            f"**{result['display_name']}**\n\n"
            f"- Predicted value: **{result['predicted_value']:.1f}**\n"
            f"- Valid range: [{lo:.0f}, {hi:.0f}]\n"
            f"- Model correlation: r={result['pearson_r']:.2f} (validated on {result['n_test']} patients)\n\n"
            f"*Screening result — not a clinical diagnosis.*"
        )


# ── REST API for stdio proxy ──

@app.get("/api/tools")
async def api_list_tools():
    """REST endpoint: list all tools (for stdio proxy)."""
    tools = await list_tools()
    return [{"name": t.name, "description": t.description, "inputSchema": t.inputSchema} for t in tools]


@app.post("/api/call_tool")
async def api_call_tool(request: Request):
    """REST endpoint: call a tool by name (for stdio proxy)."""
    body = await request.json()
    name = body.get("name", "")
    arguments = body.get("arguments", {})
    result = await call_tool(name, arguments)
    # result is a list of TextContent
    return {"text": "\n".join(r.text for r in result)}


# ── Health check ──

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": engine is not None,
        "n_classifiers": len(classifiers),
        "gpu_available": torch.cuda.is_available(),
    }


# ── Launch ──

def load_classifiers(classifier_dir: str, device: str = "cpu"):
    clf_dir = Path(classifier_dir)
    loaded = {}
    if not clf_dir.exists():
        print(f"WARNING: classifier directory {clf_dir} not found")
        return loaded

    for pkl_path in sorted(clf_dir.glob('*.pkl')):
        task = pkl_path.stem.replace('__', '/')
        try:
            with open(pkl_path, 'rb') as f:
                clf_data = pickle.load(f)
            # Move TabPFN models to GPU for faster inference
            if clf_data.get('method') == 'tabpfn' and device != 'cpu':
                try:
                    clf_data['model'].to(device)
                except Exception:
                    pass
            loaded[task] = clf_data
        except Exception as e:
            print(f"  Failed to load {pkl_path.name}: {e}")

    print(f"Loaded {len(loaded)} classifiers")
    return loaded


def main():
    parser = argparse.ArgumentParser(description="NeoCog EEG MCP Server")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--classifier-dir", default="server/classifiers")
    parser.add_argument("--feature-classifier-dir", default="server/feature_classifiers")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ssl-cert", default=None, help="Path to SSL certificate for HTTPS")
    parser.add_argument("--ssl-key", default=None, help="Path to SSL private key for HTTPS")
    args = parser.parse_args()

    global engine, classifiers, feature_classifiers

    print(f"Loading encoder from {args.checkpoint}...")
    engine = EEGInferenceEngine(args.checkpoint, device=args.device)

    print(f"Loading classifiers from {args.classifier_dir}...")
    classifiers = load_classifiers(args.classifier_dir, device=args.device)

    print(f"Loading feature baseline classifiers from {args.feature_classifier_dir}...")
    feature_classifiers = load_classifiers(args.feature_classifier_dir)

    n_cls = sum(1 for c in classifiers.values() if c['type'] == 'classification')
    n_reg = sum(1 for c in classifiers.values() if c['type'] == 'regression')
    n_feat = len(feature_classifiers)
    print(f"Ready: {n_cls} classification + {n_reg} regression + {n_feat} feature baseline tools")
    print(f"Starting server on {args.host}:{args.port}")

    import uvicorn
    ssl_certfile = args.ssl_cert
    ssl_keyfile = args.ssl_key
    if ssl_certfile and ssl_keyfile:
        print(f"HTTPS enabled: cert={ssl_certfile}, key={ssl_keyfile}")
        uvicorn.run(app, host=args.host, port=args.port,
                    ssl_certfile=ssl_certfile, ssl_keyfile=ssl_keyfile)
    else:
        uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
