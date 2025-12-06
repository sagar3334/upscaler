#!/usr/bin/env python3
"""
Simple image upscaler (Flask + Pillow)

Usage:
  - Run the web UI:
      python upscaler.py
    Then open http://127.0.0.1:5000 in your browser.

  - Or use CLI mode:
      python upscaler.py --input input.jpg --scale 2 --method lanczos --output out.png

Notes:
  - This uses classical resampling (Lanczos, Bicubic, etc.). For AI-based super-resolution
    (ESRGAN / Real-ESRGAN / waifu2x) you need extra packages and model files — not included here.
  - The app keeps everything in memory and embeds results as data URIs in the returned HTML.
  - To avoid extremely large memory usage, the code rejects results larger than MAX_PIXELS.
"""

import io
import os
import base64
import argparse
from werkzeug.utils import secure_filename

from flask import Flask, request, render_template_string
from PIL import Image, ImageOps, ImageFilter, UnidentifiedImageError

# Configuration
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp", "tiff", "gif"}
MAX_CONTENT_LENGTH = 50 * 1024 * 1024  # 50 MB upload limit
MAX_PIXELS = 80_000_000  # reject output images with more than this many pixels (e.g. 80 million)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

# HTML template (single-file for convenience)
TEMPLATE = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Simple Image Upscaler (Pillow)</title>
  <style>
    body { font-family: Arial, sans-serif; margin: 24px; max-width: 900px; }
    .box { border: 1px solid #ddd; padding: 16px; border-radius: 6px; margin-bottom: 18px; }
    label { display:block; margin-top:8px; }
    input[type="number"] { width:120px; }
    .row { display:flex; gap:12px; align-items:center; flex-wrap:wrap; }
    .preview img { max-width:100%; height:auto; border:1px solid #ccc; }
    .error { color: #b00020; font-weight:600; }
    .info { color: #333; font-size: 0.95em; }
    button { padding:8px 12px; }
  </style>
</head>
<body>
  <h1>Simple Image Upscaler</h1>

  {% if error %}
    <div class="box error">Error: {{ error }}</div>
  {% endif %}

  <div class="box">
    <form action="/upscale" method="post" enctype="multipart/form-data">
      <label>Choose image (PNG, JPG, WEBP, BMP, TIFF; animated GIFs not supported):
        <input type="file" name="image" accept="image/*" required>
      </label>

      <div style="margin-top:12px;">
        <strong>Resize mode</strong>
        <div class="row">
          <label><input type="radio" name="scale_choice" value="2" checked> 2×</label>
          <label><input type="radio" name="scale_choice" value="3"> 3×</label>
          <label><input type="radio" name="scale_choice" value="4"> 4×</label>
          <label><input type="radio" name="scale_choice" value="custom"> custom:
            <input name="scale_custom" type="number" step="0.1" min="0.1" placeholder="e.g. 1.5">
          </label>
          <div style="margin-left:10px;">or explicit size (px):
            <label>W <input name="target_width" type="number" min="1" step="1" placeholder="width"></label>
            <label>H <input name="target_height" type="number" min="1" step="1" placeholder="height"></label>
            <div class="info">If width OR height is provided, the other will be computed to keep aspect ratio.</div>
          </div>
        </div>
      </div>

      <div style="margin-top:12px;">
        <strong>Resampling:</strong>
        <select name="method">
          <option value="lanczos" selected>Lanczos (best for down/up)</option>
          <option value="bicubic">Bicubic</option>
          <option value="bilinear">Bilinear</option>
          <option value="nearest">Nearest (fast)</option>
        </select>

        <label style="margin-left:16px;"><input type="checkbox" name="sharpen"> Apply UnsharpMask (improves perceived detail)</label>
      </div>

      <div style="margin-top:12px;">
        <button type="submit">Upscale image</button>
      </div>
    </form>
  </div>

  {% if result %}
    <div class="box">
      <h2>Result</h2>
      <div class="row">
        <div class="preview" style="flex:1;">
          <p><strong>Preview</strong></p>
          <img src="{{ data_uri|safe }}" alt="Upcaled preview">
        </div>
        <div style="flex-basis: 260px;">
          <p><strong>Info</strong></p>
          <p>Original: {{ original_w }} × {{ original_h }}</p>
          <p>Upscaled: {{ new_w }} × {{ new_h }}</p>
          <p>Method: {{ method }}</p>
          <p>Output format: {{ out_format }}</p>
          <p style="margin-top:8px;">
            <a download="{{ download_name }}" href="{{ data_uri|safe }}"><button>Download</button></a>
          </p>
        </div>
      </div>
    </div>
  {% endif %}

  <div class="info">
    This tool uses Pillow resizing. For AI-based super-resolution (ESRGAN / Real-ESRGAN, waifu2x), you'll need extra model files and different tooling.
  </div>

</body>
</html>
"""

# Helper functions
def allowed_file(filename: str) -> bool:
    if not filename:
        return False
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS

def upscale_pil_image(img: Image.Image, new_w: int, new_h: int, method: str = "lanczos", sharpen: bool = False) -> Image.Image:
    method_map = {
        "nearest": Image.NEAREST,
        "bilinear": Image.BILINEAR,
        "bicubic": Image.BICUBIC,
        "lanczos": Image.LANCZOS,
    }
    resample = method_map.get(method, Image.LANCZOS)
    resized = img.resize((new_w, new_h), resample=resample)

    if sharpen:
        # UnsharpMask parameters: radius, percent, threshold
        resized = resized.filter(ImageFilter.UnsharpMask(radius=1, percent=150, threshold=3))

    return resized

def pil_to_data_uri(img: Image.Image, out_format: str = None, quality: int = 95) -> (str, bytes):
    """
    Return data URI string and raw bytes for the image.
    out_format: 'JPEG' or 'PNG' or 'WEBP' etc. If None, choose based on mode (preserve alpha -> PNG).
    """
    buf = io.BytesIO()

    # Decide output format
    if out_format is None:
        # If image has alpha channel, prefer PNG to preserve it
        if "A" in img.getbands() or img.mode in ("RGBA", "LA"):
            out_format = "PNG"
        else:
            out_format = "JPEG"

    fmt = out_format.upper()

    save_kwargs = {}
    if fmt == "JPEG":
        if img.mode in ("RGBA", "LA", "P"):
            img_to_save = img.convert("RGB")
        else:
            img_to_save = img
        save_kwargs["quality"] = quality
        save_kwargs["optimize"] = True
        mime = "image/jpeg"
    elif fmt == "PNG":
        img_to_save = img
        mime = "image/png"
    elif fmt == "WEBP":
        img_to_save = img
        mime = "image/webp"
        save_kwargs["quality"] = quality
    else:
        img_to_save = img
        mime = f"image/{fmt.lower()}"

    img_to_save.save(buf, format=fmt, **save_kwargs)
    raw = buf.getvalue()
    b64 = base64.b64encode(raw).decode("ascii")
    data_uri = f"data:{mime};base64,{b64}"
    return data_uri, raw

# Flask routes
@app.route("/", methods=["GET"])
def index():
    return render_template_string(TEMPLATE)

@app.route("/upscale", methods=["POST"])
def do_upscale():
    # Validate upload
    upload = request.files.get("image")
    if upload is None or upload.filename == "":
        return render_template_string(TEMPLATE, error="No file uploaded")

    if not allowed_file(upload.filename):
        return render_template_string(TEMPLATE, error="File type not allowed. Allowed: " + ", ".join(sorted(ALLOWED_EXTENSIONS)))

    filename = secure_filename(upload.filename)

    # Open image with Pillow
    try:
        img = Image.open(upload.stream)
    except UnidentifiedImageError:
        return render_template_string(TEMPLATE, error="Cannot identify/open the uploaded image (corrupt or unsupported).")

    # Reject animated images (GIF animation) for simplicity
    if getattr(img, "is_animated", False):
        return render_template_string(TEMPLATE, error="Animated images (multi-frame GIFs) are not supported. Please upload a single-frame image.")

    # Correct orientation based on EXIF
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        # Non-fatal; continue
        pass

    orig_w, orig_h = img.size

    # Parse resizing inputs
    scale_choice = (request.form.get("scale_choice") or "").strip()
    scale_custom = (request.form.get("scale_custom") or "").strip()
    target_w_field = (request.form.get("target_width") or "").strip()
    target_h_field = (request.form.get("target_height") or "").strip()

    # Determine target size
    try:
        if target_w_field or target_h_field:
            # Use explicit dimensions (preserve aspect ratio if only one specified)
            tgt_w = int(target_w_field) if target_w_field else None
            tgt_h = int(target_h_field) if target_h_field else None

            if tgt_w is not None and tgt_w <= 0:
                raise ValueError("Width must be positive")
            if tgt_h is not None and tgt_h <= 0:
                raise ValueError("Height must be positive")

            if tgt_w and tgt_h:
                new_w, new_h = tgt_w, tgt_h
            elif tgt_w:
                new_w = tgt_w
                new_h = max(1, round(orig_h * new_w / orig_w))
            elif tgt_h:
                new_h = tgt_h
                new_w = max(1, round(orig_w * new_h / orig_h))
            else:
                raise ValueError("Invalid target dimensions")
        else:
            # Use scale factor
            if scale_choice == "custom":
                if not scale_custom:
                    raise ValueError("Custom scale factor not provided")
                scale = float(scale_custom)
                if scale <= 0:
                    raise ValueError("Scale factor must be > 0")
            else:
                # default choices (2, 3, 4)
                try:
                    scale = float(scale_choice)
                except Exception:
                    scale = 2.0
            new_w = max(1, round(orig_w * scale))
            new_h = max(1, round(orig_h * scale))
    except ValueError as ve:
        return render_template_string(TEMPLATE, error=f"Invalid sizing input: {ve}")

    # Safety check: limit maximum pixels
    if new_w * new_h > MAX_PIXELS:
        return render_template_string(TEMPLATE, error=f"Requested output is too large ({new_w}×{new_h} = {new_w*new_h} px). Please choose a smaller scale or explicit size.")

    method = (request.form.get("method") or "lanczos").lower()
    sharpen = bool(request.form.get("sharpen"))

    # Perform upscale
    try:
        up = upscale_pil_image(img, new_w, new_h, method=method, sharpen=sharpen)
    except Exception as e:
        return render_template_string(TEMPLATE, error=f"Error while resizing image: {e}")

    # Decide output format: preserve alpha => PNG, otherwise JPEG
    out_format = None
    if "A" in up.getbands() or up.mode in ("RGBA", "LA"):
        out_format = "PNG"
    else:
        out_format = "JPEG"

    # Build data URI for preview and download
    try:
        data_uri, raw_bytes = pil_to_data_uri(up, out_format)
    except Exception as e:
        return render_template_string(TEMPLATE, error=f"Error creating output image: {e}")

    # Prepare download filename with appropriate extension
    base = os.path.splitext(filename)[0]
    ext_map = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}
    download_name = f"{base}_upscaled.{ext_map.get(out_format, out_format.lower())}"

    return render_template_string(
        TEMPLATE,
        result=True,
        data_uri=data_uri,
        original_w=orig_w,
        original_h=orig_h,
        new_w=new_w,
        new_h=new_h,
        method=method,
        out_format=out_format,
        download_name=download_name,
    )


# Optional CLI support (simple)
def upscale_file_cli(input_path: str, output_path: str, scale: float = 2.0, method: str = "lanczos", sharpen: bool = False):
    if not os.path.isfile(input_path):
        raise FileNotFoundError(input_path)

    with Image.open(input_path) as img:
        if getattr(img, "is_animated", False):
            raise RuntimeError("Animated images not supported in CLI mode.")

        img = ImageOps.exif_transpose(img)
        orig_w, orig_h = img.size
        new_w = max(1, round(orig_w * scale))
        new_h = max(1, round(orig_h * scale))

        if new_w * new_h > MAX_PIXELS:
            raise RuntimeError(f"Requested output is too large: {new_w}x{new_h}")

        up = upscale_pil_image(img, new_w, new_h, method=method, sharpen=sharpen)

        # choose format by extension
        out_ext = os.path.splitext(output_path)[1].lower().lstrip(".")
        fmt = None
        if out_ext in ("jpg", "jpeg"):
            fmt = "JPEG"
        elif out_ext == "png":
            fmt = "PNG"
        elif out_ext == "webp":
            fmt = "WEBP"
        else:
            # default: PNG if alpha else JPEG
            fmt = "PNG" if ("A" in up.getbands() or up.mode in ("RGBA", "LA")) else "JPEG"

        save_kwargs = {}
        if fmt == "JPEG":
            if up.mode in ("RGBA", "LA", "P"):
                up = up.convert("RGB")
            save_kwargs["quality"] = 95
            save_kwargs["optimize"] = True

        up.save(output_path, format=fmt, **save_kwargs)
        print(f"Saved {output_path} ({new_w}x{new_h}, {fmt})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simple image upscaler (Flask + Pillow). If no --input is provided, runs web server.")
    parser.add_argument("--input", "-i", help="Input file (CLI mode). If omitted, run web server.")
    parser.add_argument("--output", "-o", help="Output file (CLI mode). If omitted, adds suffix _upscaled.png/jpg.")
    parser.add_argument("--scale", "-s", type=float, default=2.0, help="Scale factor for CLI mode (default 2.0).")
    parser.add_argument("--method", "-m", default="lanczos", choices=["nearest", "bilinear", "bicubic", "lanczos"], help="Resampling method.")
    parser.add_argument("--sharpen", action="store_true", help="Apply UnsharpMask after upscaling.")
    parser.add_argument("--host", default="127.0.0.1", help="Host for web server.")
    parser.add_argument("--port", type=int, default=5000, help="Port for web server.")
    parser.add_argument("--debug", action="store_true", help="Run Flask debug mode.")
    args = parser.parse_args()

    if args.input:
        out = args.output
        if not out:
            base, ext = os.path.splitext(args.input)
            out_ext = ext[1:].lower() if ext else "png"
            if out_ext not in ("jpg", "jpeg", "png", "webp"):
                out_ext = "png"
            out = f"{base}_upscaled.{out_ext}"
        upscale_file_cli(args.input, out, scale=args.scale, method=args.method, sharpen=args.sharpen)
    else:
        print(f"Starting web server at http://{args.host}:{args.port}  (CTRL+C to stop)")
        app.run(host=args.host, port=args.port, debug=args.debug)