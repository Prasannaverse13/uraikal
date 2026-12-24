"""Web demo: upload the three documents of a consignment, get a verdict.

  pip install gradio
  URAIKAL_BACKEND=hf python -m uraikal.app                 # Patram on this GPU
  URAIKAL_BACKEND=openai URAIKAL_URL=http://host:8000 python -m uraikal.app
  URAIKAL_BACKEND=sim python -m uraikal.app                # UI test only (simulated reader;
                                                           #  works only on generated cases)
"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from .backends import make_backend
from .pipeline import Uraikal
from .verify import to_markdown

_backend = None


def get_backend():
    global _backend
    if _backend is None:
        kind = os.environ.get("URAIKAL_BACKEND", "hf")
        _backend = make_backend(kind, cache=Path(os.environ.get("URAIKAL_CACHE", "runs/app_cache.jsonl")),
                                url=os.environ.get("URAIKAL_URL", "http://localhost:8000"),
                                quant=os.environ.get("URAIKAL_QUANT") or None)
    return _backend


def check(invoice, ewaybill, lr):
    if not (invoice and ewaybill and lr):
        return "Please upload all three documents: tax invoice, e-way bill and lorry receipt."
    work = Path(tempfile.mkdtemp(prefix="uraikal_"))
    images = {}
    for name, src in (("invoice", invoice), ("ewaybill", ewaybill), ("lr", lr)):
        dst = work / f"{name}{Path(src).suffix or '.jpg'}"
        shutil.copy(src, dst)
        # the simulator needs the ground truth that sits next to generated images
        gt = Path(src).parent / "gt.json"
        if gt.exists():
            shutil.copy(gt, work / "gt.json")
        images[name] = str(dst)
    return to_markdown(Uraikal(get_backend()).analyse(images, "full"))


def build():
    import gradio as gr
    examples_dir = Path("data/test")
    examples = []
    for cid in ("case_0001", "case_0002", "case_0003"):
        d = examples_dir / cid
        if d.exists():
            examples.append([str(d / "invoice.jpg"), str(d / "ewaybill.jpg"), str(d / "lr.jpg")])
    with gr.Blocks(title="Uraikal") as demo:
        gr.Markdown("# Uraikal\nTouchstone for goods-in-transit paperwork. Upload the **tax invoice**, "
                    "**e-way bill** and **lorry receipt** of one consignment. Patram 1.5 reads all three; "
                    "Uraikal cross-checks them and only answers when it is sure.")
        with gr.Row():
            inv = gr.Image(type="filepath", label="Tax invoice")
            ewb = gr.Image(type="filepath", label="E-way bill")
            lr = gr.Image(type="filepath", label="Lorry receipt (LR / bilty)")
        btn = gr.Button("Check consignment", variant="primary")
        out = gr.Markdown()
        btn.click(check, [inv, ewb, lr], out)
        if examples:
            gr.Examples(examples, [inv, ewb, lr])
    return demo


if __name__ == "__main__":
    build().launch()
