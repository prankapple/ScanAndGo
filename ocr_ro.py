#!/usr/bin/env python3
"""
ocr_ro.py - Romanian OCR using the fine-tuned PaddleOCR recognizer Prankapple/ocr-ro.

Pipeline: official PP-OCRv6 detector + fine-tuned PP-OCRv6_medium_rec (ă â î ș ț).

Install:
    pip install paddlepaddle paddleocr huggingface_hub
    pip install pypdfium2        # optional, only needed for PDF input

Usage:
    python ocr_ro.py scan.jpg
    python ocr_ro.py page1.png page2.png -o out.txt
    python ocr_ro.py document.pdf --json out.json
    python ocr_ro.py line.png --baseline      # also run the official small model for comparison
"""
import argparse
import json
import sys
import tarfile
from pathlib import Path

REPO = "Prankapple/ocr-ro"
REC_TAR = "PP-OCRv6_medium_rec_infer.tar"      # Paddle inference model (not the ONNX one)
REC_NAME = "PP-OCRv6_medium_rec"
DET_NAME = "PP-OCRv6_small_det"                 # official detector (fine-tuned det is not published yet)
CACHE = Path.home() / ".cache" / "ocr_ro"


def fetch_recognizer() -> Path:
    """Download + extract the fine-tuned recognizer once; return the model dir."""
    from huggingface_hub import hf_hub_download

    target = CACHE / "rec"
    existing = next(target.rglob("inference.yml"), None) if target.exists() else None
    if existing:
        return existing.parent

    print(f"Downloading {REPO}/{REC_TAR} (~77 MB, first run only)...", file=sys.stderr)
    tar_path = hf_hub_download(repo_id=REPO, filename=REC_TAR)
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path) as tf:
        tf.extractall(target)
    found = next(target.rglob("inference.yml"), None)
    if not found:
        sys.exit("Extracted model has no inference.yml - unexpected archive layout.")
    return found.parent


def build_engine(rec_dir: Path | None, det_name: str, rec_name: str):
    from paddleocr import PaddleOCR

    kwargs = dict(
        text_detection_model_name=det_name,
        text_recognition_model_name=rec_name,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )
    if rec_dir is not None:
        kwargs["text_recognition_model_dir"] = str(rec_dir)
    return PaddleOCR(**kwargs)


def pdf_to_images(pdf: Path, scale: float = 2.0) -> list[Path]:
    try:
        import pypdfium2 as pdfium
    except ImportError:
        sys.exit("PDF input needs: pip install pypdfium2")
    out_dir = CACHE / "pdf_pages" / pdf.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    pages = []
    doc = pdfium.PdfDocument(str(pdf))
    for i in range(len(doc)):
        p = out_dir / f"page_{i + 1:03d}.png"
        doc[i].render(scale=scale).to_pil().save(p)
        pages.append(p)
    return pages


def run(engine, image: Path) -> list[dict]:
    lines = []
    for res in engine.predict(str(image)):
        data = res.json["res"] if hasattr(res, "json") else res
        texts = data.get("rec_texts", [])
        scores = data.get("rec_scores", [])
        polys = data.get("rec_polys", data.get("dt_polys", []))
        for t, s, poly in zip(texts, scores, polys):
            lines.append({"text": t, "score": float(s), "poly": [[float(x), float(y)] for x, y in poly]})
    # reading order: top-to-bottom, then left-to-right
    lines.sort(key=lambda l: (min(p[1] for p in l["poly"]), min(p[0] for p in l["poly"])))
    return lines


def main():
    ap = argparse.ArgumentParser(description="Romanian OCR (Prankapple/ocr-ro)")
    ap.add_argument("inputs", nargs="+", type=Path, help="image or PDF files")
    ap.add_argument("-o", "--output", type=Path, help="write plain text here")
    ap.add_argument("--json", type=Path, help="write lines + scores + boxes as JSON")
    ap.add_argument("--min-score", type=float, default=0.0, help="drop lines below this confidence")
    ap.add_argument("--det", default=DET_NAME, help=f"detector model name (default {DET_NAME})")
    ap.add_argument("--baseline", action="store_true",
                    help="also run the official PP-OCRv6_small_rec model and print both")
    args = ap.parse_args()

    images: list[Path] = []
    for p in args.inputs:
        if not p.exists():
            sys.exit(f"Not found: {p}")
        images += pdf_to_images(p) if p.suffix.lower() == ".pdf" else [p]

    engines = {"ocr-ro": build_engine(fetch_recognizer(), args.det, REC_NAME)}
    if args.baseline:
        engines["baseline"] = build_engine(None, args.det, "PP-OCRv6_small_rec")

    text_out, json_out = [], {}
    for img in images:
        for label, eng in engines.items():
            lines = [l for l in run(eng, img) if l["score"] >= args.min_score]
            json_out[f"{img.name}:{label}"] = lines
            header = f"=== {img.name}" + (f" [{label}]" if len(engines) > 1 else "") + " ==="
            body = "\n".join(l["text"] for l in lines)
            print(header, body, sep="\n")
            text_out += [header, body]

    if args.output:
        args.output.write_text("\n".join(text_out) + "\n", encoding="utf-8")
        print(f"Saved text -> {args.output}", file=sys.stderr)
    if args.json:
        args.json.write_text(json.dumps(json_out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved JSON -> {args.json}", file=sys.stderr)


if __name__ == "__main__":
    main()
