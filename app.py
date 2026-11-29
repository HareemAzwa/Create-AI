import os
import io
import base64
import requests
import streamlit as st

from pathlib import Path
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont

ENV_PATH = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)
TEXT_KEY = os.getenv("NVIDIA_API_KEY")
IMAGE_KEY = os.getenv("FLUX_API_KEY")
VIDEO_KEY = os.getenv("VIDEO_API_KEY")
_orig_truetype = ImageFont.truetype

def _truetype(font, size=10, *args, **kwargs):
    for name in (font, "LiberationSans-Regular.ttf", "DejaVuSans.ttf"):
        try:
            return _orig_truetype(name, size, *args, **kwargs)
        except OSError:
            continue
    return ImageFont.load_default()

ImageFont.truetype = _truetype
TEXT_URL = "https://integrate.api.nvidia.com/v1/chat/completions"

IMAGE_URL = (
    "https://ai.api.nvidia.com/v1/genai/"
    "black-forest-labs/flux-3-image-klein"
)

VIDEO_URL = (
    "https://ai.api.nvidia.com/v1/cosmos/nvidia/cosmos3-nano"
)

st.set_page_config(
    page_title="CreateAI",
    page_icon="✨",
    layout="wide"
)

# ---------------- DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background-color: #101426;
    color: white;
}
h1, h2, h3 {
    color: #B9C5FF;
}
label, label p {
    color: #B9C5FF !important;
}
.stTextInput input, .stTextArea textarea {
    color: #101426 !important;
    background-color: #F5F6FF !important;
}
.stTextInput input::placeholder, .stTextArea textarea::placeholder {
    color: #6B7280 !important;
}
.stButton button {
    background-color: #6959D9;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 20px;
}
[data-testid="stSidebar"] {
    background-color: #171C36;
}
[data-testid="stSidebar"] * {
    color: #E5E9FF !important;
}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {
    color: #FFFFFF !important;
}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {
    color: #B9C5FF !important;
}
header[data-testid="stHeader"] {
    background-color: #101426;
}
</style>
""", unsafe_allow_html=True)
# ---------------- TEXT GENERATION ----------------
_orig_truetype = ImageFont.truetype

def _truetype(font, size=10, *args, **kwargs):
    for name in (font, "LiberationSans-Regular.ttf", "DejaVuSans.ttf"):
        try:
            return _orig_truetype(name, size, *args, **kwargs)
        except OSError:
            continue
    return ImageFont.load_default()

ImageFont.truetype = _truetype


def generate_text(prompt):

    if not TEXT_KEY:
        raise ValueError("Nemotron API key is missing.")

    headers = {
        "Authorization": f"Bearer {TEXT_KEY}",
        "Content-Type": "application/json",
        "Accept": "application/json"
    }

    payload = {
        "model": "nvidia/nemotron-3.5-bolt-e4b",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are CreateAI, a helpful content "
                    "creation assistant. Produce clear, "
                    "useful and well-formatted content."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0.7,
        "max_tokens": 3000,
        "stream": False
    }

    response = requests.post(
        TEXT_URL,
        headers=headers,
        json=payload,
        timeout=180
    )

    response.raise_for_status()

    return response.json()["choices"][0]["message"]["content"]


# ---------------- IMAGE GENERATION ----------------
def generate_image(prompt):
    import time

    if not IMAGE_KEY:
        raise ValueError("FLUX API key is missing.")

    headers = {
        "Authorization": f"Bearer {IMAGE_KEY}",
        "Content-Type": "application/json",
        "Accept": "application/json"
    }

    payload = {
        "prompt": prompt,
        "width": 1024,
        "height": 1024,
        "steps": 50,
        "samples": 1
    }

    last_problem = ""

    for attempt in range(3):

        response = requests.post(
            IMAGE_URL,
            headers=headers,
            json=payload,
            timeout=300
        )

        if response.status_code in (429, 500, 502, 503, 504):
            last_problem = f"Server busy (status {response.status_code})"
            time.sleep(5)
            continue

        response.raise_for_status()

        data = response.json()

        try:
            item = data["artifacts"][0]
            reason = item.get("finishReason", "")
            image_data = item.get("base64", "")
        except (KeyError, IndexError, TypeError):
            last_problem = "Unexpected response: " + str(data)[:200]
            continue

        if reason and reason != "SUCCESS":
            last_problem = f"Image was not created. Reason: {reason}"
            payload["prompt"] = (
                prompt + ", safe for all audiences, bright, peaceful"
            )
            continue

        try:
            image_bytes = base64.b64decode(image_data)
            return Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except Exception:
            last_problem = "Image data could not be read."
            continue

    raise ValueError(last_problem or "Image generation failed.")
    import re
    for word in ["poster", "banner", "flyer", "title", "typography",
                 "event", "logo", "caption", "headline"]:
        prompt = re.sub(rf"\b{word}\b", "", prompt, flags=re.IGNORECASE)
    prompt = (
        prompt + ", pure illustration, no text, no letters, no words, "
        "no writing, no characters, no symbols, no logo, no watermark"
    )


# ---------------- POSTER DESIGN ----------------

def make_poster(image, title, subtitle):

    image = image.resize((1024, 1024))

    overlay = Image.new(
        "RGBA",
        image.size,
        (0, 0, 0, 0)
    )

    draw = ImageDraw.Draw(overlay)

    draw.rectangle(
        (0, 650, 1024, 1024),
        fill=(0, 0, 0, 240)
    )

    try:
        font_title = ImageFont.truetype(
            "arial.ttf", 60
        )
        font_sub = ImageFont.truetype(
            "arial.ttf", 30
        )
    except OSError:
        font_title = ImageFont.load_default()
        font_sub = ImageFont.load_default()

    draw.text(
        (55, 750),
        title[:45],
        font=font_title,
        fill="white"
    )

    draw.text(
        (55, 850),
        subtitle[:90],
        font=font_sub,
        fill="white"
    )

    return Image.alpha_composite(
        image.convert("RGBA"),
        overlay
    ).convert("RGB")
# ---------------- VIDEO GENERATION ----------------

def generate_video(prompt):

    if not VIDEO_KEY:
        raise ValueError("Video API key is missing.")

    headers = {
        "Authorization": f"Bearer {VIDEO_KEY}",
        "Content-Type": "application/json",
        "Accept": "application/json"
    }

    payload = {
        "model_mode": "text2video",
        "prompt": prompt,
        "seed": 42,
        "num_inference_steps": 35,
        "guidance_scale": 6,
        "flow_shift": 10,
        "fps": 24,
        "resolution": "480_16_9",
        "num_frames": 25
    }

    response = requests.post(
        VIDEO_URL,
        headers=headers,
        json=payload,
        timeout=900
    )

    response.raise_for_status()

    data = response.json()

    if "b64_video" not in data:
        raise ValueError(
            "Video response did not contain an MP4."
        )

    return base64.b64decode(data["b64_video"])


def make_caption_overlay(caption, size=720):
    import textwrap

    overlay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rectangle((0, size - 150, size, size), fill=(0, 0, 0, 200))

    font = None
    for name in ["arialbd.ttf", "arial.ttf",
                 "C:/Windows/Fonts/arialbd.ttf",
                 "C:/Windows/Fonts/arial.ttf"]:
        try:
            font = ImageFont.truetype(name, 30)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default()

    y = size - 135
    for line in textwrap.wrap(caption, 40)[:3]:
        draw.text((30, y), line, font=font, fill="white")
        y += 42

    return overlay



def add_narration(video_bytes, captions, seconds=5):
    import os
    import tempfile
    import subprocess
    import imageio_ffmpeg
    from gtts import gTTS

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    tmp = tempfile.mkdtemp()

    video_path = os.path.join(tmp, "video.mp4")
    out_path = os.path.join(tmp, "final.mp4")

    with open(video_path, "wb") as f:
        f.write(video_bytes)

    audio_paths = []
    for i, text in enumerate(captions):
        p = os.path.join(tmp, f"a{i}.mp3")
        gTTS(text=text, lang="en").save(p)
        audio_paths.append(p)

    cmd = [ffmpeg, "-y", "-i", video_path]
    for p in audio_paths:
        cmd += ["-i", p]

    parts = []
    labels = ""
    for i in range(len(audio_paths)):
        parts.append(
            f"[{i + 1}:a]atrim=0:{seconds},"
            f"apad=whole_dur={seconds}[a{i}]"
        )
        labels += f"[a{i}]"

    filt = ";".join(parts) + ";" + labels + \
        f"concat=n={len(audio_paths)}:v=0:a=1[aout]"

    cmd += [
        "-filter_complex", filt,
        "-map", "0:v", "-map", "[aout]",
        "-c:v", "copy", "-c:a", "aac",
        "-shortest", out_path
    ]

    subprocess.run(cmd, check=True, capture_output=True)

    with open(out_path, "rb") as f:
        return f.read()
    
def make_video_from_images(scenes, seconds=5, fps=24):
    import tempfile
    import imageio
    import numpy as np

    size = 720
    total = seconds * fps

    path = tempfile.NamedTemporaryFile(
        suffix=".mp4", delete=False
    ).name

    writer = imageio.get_writer(
        path, fps=fps, codec="libx264", macro_block_size=1
    )

    for img, caption in scenes:
        overlay = make_caption_overlay(caption, size)
        img = img.resize((1024, 1024))

        for i in range(total):
            zoom = 1 + 0.12 * i / total
            w = int(1024 / zoom)
            left = (1024 - w) // 2
            frame = img.crop((left, left, left + w, left + w))
            frame = frame.resize((size, size)).convert("RGBA")
            frame = Image.alpha_composite(frame, overlay).convert("RGB")
            writer.append_data(np.array(frame))

    writer.close()

    with open(path, "rb") as f:
        return f.read()


    def parse_slides(text):
        slides = []
    current = None
    for line in text.splitlines():
        clean = line.replace("**", "").strip()
        if not clean:
            continue
        if clean.lstrip("# ").upper().startswith("SLIDE"):
            title = clean.split(":", 1)[-1].strip(" *#")
            current = (title, [])
            slides.append(current)
        elif current is not None and clean[0] in "-•*":
            current[1].append(clean.lstrip("-•* ").strip())
    return slides


def parse_slides(text):
    slides = []
    current = None
    for line in text.splitlines():
        clean = line.replace("**", "").strip()
        if not clean:
            continue
        if clean.lstrip("# ").upper().startswith("SLIDE"):
            title = clean.split(":", 1)[-1].strip(" *#")
            current = (title, [])
            slides.append(current)
        elif current is not None and clean[0] in "-•*":
            current[1].append(clean.lstrip("-•* ").strip())
    return slides

import zipfile
from xml.sax.saxutils import escape


def build_pptx(topic, slides):
    EMU = 914400
    W, H = int(13.333 * EMU), int(7.5 * EMU)

    def inch(x):
        return int(x * EMU)

    NS = (
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
    )

    def rect(i, x, y, w, h, color):
        return (
            f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="Bar {i}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{inch(x)}" y="{inch(y)}"/><a:ext cx="{inch(w)}" cy="{inch(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
            f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill><a:ln><a:noFill/></a:ln></p:spPr></p:sp>'
        )

    def textbox(i, x, y, w, h, paras):
        body = ""
        for text, size, color, bold in paras:
            b = ' b="1"' if bold else ""
            body += (
                f'<a:p><a:pPr><a:spcAft><a:spcPts val="1200"/></a:spcAft></a:pPr>'
                f'<a:r><a:rPr lang="en-US" sz="{int(size * 100)}"{b} dirty="0">'
                f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill></a:rPr>'
                f'<a:t>{escape(text)}</a:t></a:r></a:p>'
            )
        return (
            f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="Text {i}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{inch(x)}" y="{inch(y)}"/><a:ext cx="{inch(w)}" cy="{inch(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr>'
            f'<p:txBody><a:bodyPr wrap="square" rtlCol="0"><a:normAutofit/></a:bodyPr><a:lstStyle/>{body}</p:txBody></p:sp>'
        )

    def slide_xml(shapes):
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<p:sld {NS}><p:cSld><p:bg><p:bgPr><a:solidFill><a:srgbClr val="101426"/></a:solidFill>'
            '<a:effectLst/></p:bgPr></p:bg><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/>'
            '<p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/>'
            '<a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
            f'{shapes}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'
        )

    all_slides = []
    all_slides.append(
        slide_xml(
            rect(2, 0.8, 2.3, 1.5, 0.12, "6959D9")
            + textbox(3, 0.8, 2.6, 11.7, 2.0, [(topic, 44, "FFFFFF", True)])
            + textbox(4, 0.8, 4.8, 11.7, 0.8, [("Created with CreateAI", 22, "B9C5FF", False)])
        )
    )
    for title, bullets in slides:
        paras = [("•  " + b, 24, "FFFFFF", False) for b in bullets[:6]]
        if not paras:
            paras = [(" ", 24, "FFFFFF", False)]
        all_slides.append(
            slide_xml(
                rect(2, 0.8, 0.5, 0.15, 0.9, "6959D9")
                + textbox(3, 1.15, 0.5, 11.4, 1.0, [(title[:70], 34, "B9C5FF", True)])
                + textbox(4, 1.15, 1.8, 11.4, 5.0, paras)
            )
        )

    n = len(all_slides)
    REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    PKG = "http://schemas.openxmlformats.org/package/2006/relationships"

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>'
        '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>'
        '<Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>'
        '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>'
        + "".join(
            f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
            for i in range(1, n + 1)
        )
        + "</Types>"
    )

    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="{PKG}"><Relationship Id="rId1" Type="{REL}/officeDocument" Target="ppt/presentation.xml"/></Relationships>'
    )

    sld_ids = "".join(
        f'<p:sldId id="{255 + i}" r:id="rId{i + 1}"/>' for i in range(1, n + 1)
    )
    presentation = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<p:presentation {NS}><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
        f'<p:sldIdLst>{sld_ids}</p:sldIdLst><p:sldSz cx="{W}" cy="{H}"/><p:notesSz cx="6858000" cy="9144000"/>'
        "</p:presentation>"
    )
    pres_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="{PKG}"><Relationship Id="rId1" Type="{REL}/slideMaster" Target="slideMasters/slideMaster1.xml"/>'
        + "".join(
            f'<Relationship Id="rId{i + 1}" Type="{REL}/slide" Target="slides/slide{i}.xml"/>'
            for i in range(1, n + 1)
        )
        + f'<Relationship Id="rId{n + 2}" Type="{REL}/theme" Target="theme/theme1.xml"/></Relationships>'
    )

    master = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<p:sldMaster {NS}><p:cSld><p:bg><p:bgRef idx="1001"><a:schemeClr val="bg1"/></p:bgRef></p:bg>'
        '<p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
        '</p:spTree></p:cSld>'
        '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" '
        'accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
        '<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst></p:sldMaster>'
    )
    master_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="{PKG}"><Relationship Id="rId1" Type="{REL}/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
        f'<Relationship Id="rId2" Type="{REL}/theme" Target="../theme/theme1.xml"/></Relationships>'
    )
    layout = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<p:sldLayout {NS} type="blank" preserve="1"><p:cSld name="Blank"><p:spTree>'
        '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
        '</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>'
    )
    layout_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="{PKG}"><Relationship Id="rId1" Type="{REL}/slideMaster" Target="../slideMasters/slideMaster1.xml"/></Relationships>'
    )
    slide_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="{PKG}"><Relationship Id="rId1" Type="{REL}/slideLayout" Target="../slideLayouts/slideLayout1.xml"/></Relationships>'
    )

    def clr(name, val):
        return f'<a:{name}><a:srgbClr val="{val}"/></a:{name}>'

    font = '<a:latin typeface="Calibri"/><a:ea typeface=""/><a:cs typeface=""/>'
    fill_styles = (
        '<a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
        '<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
        '<a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst>'
    )
    line_styles = (
        '<a:lnStyleLst><a:ln w="6350"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln>'
        '<a:ln w="12700"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln>'
        '<a:ln w="19050"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst>'
    )
    effect_styles = (
        '<a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle>'
        '<a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>'
    )
    bg_styles = (
        '<a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
        '<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
        '<a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst>'
    )
    theme = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="CreateAI"><a:themeElements>'
        '<a:clrScheme name="CreateAI">'
        + clr("dk1", "000000") + clr("lt1", "FFFFFF") + clr("dk2", "101426") + clr("lt2", "B9C5FF")
        + clr("accent1", "6959D9") + clr("accent2", "B9C5FF") + clr("accent3", "4F46B5")
        + clr("accent4", "8B7FE8") + clr("accent5", "5B6BC0") + clr("accent6", "9FA8DA")
        + clr("hlink", "6959D9") + clr("folHlink", "8B7FE8")
        + '</a:clrScheme>'
        f'<a:fontScheme name="CreateAI"><a:majorFont>{font}</a:majorFont><a:minorFont>{font}</a:minorFont></a:fontScheme>'
        f'<a:fmtScheme name="CreateAI">{fill_styles}{line_styles}{effect_styles}{bg_styles}</a:fmtScheme>'
        '</a:themeElements></a:theme>'
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", root_rels)
        z.writestr("ppt/presentation.xml", presentation)
        z.writestr("ppt/_rels/presentation.xml.rels", pres_rels)
        z.writestr("ppt/slideMasters/slideMaster1.xml", master)
        z.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", master_rels)
        z.writestr("ppt/slideLayouts/slideLayout1.xml", layout)
        z.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", layout_rels)
        z.writestr("ppt/theme/theme1.xml", theme)
        for i, sx in enumerate(all_slides, 1):
            z.writestr(f"ppt/slides/slide{i}.xml", sx)
            z.writestr(f"ppt/slides/_rels/slide{i}.xml.rels", slide_rels)
    return buf.getvalue()


def build_docx(title, text):
    W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

    def para(t, size=None, bold=False, bullet=False):
        ppr = '<w:pPr><w:spacing w:after="120"/>' + ('<w:ind w:left="720" w:hanging="360"/>' if bullet else "") + "</w:pPr>"
        rpr = ""
        if bold or size:
            rpr = "<w:rPr>" + ("<w:b/>" if bold else "") + (f'<w:sz w:val="{size * 2}"/>' if size else "") + "</w:rPr>"
        prefix = "•  " if bullet else ""
        return f'<w:p>{ppr}<w:r>{rpr}<w:t xml:space="preserve">{escape(prefix + t)}</w:t></w:r></w:p>'

    body = para(title, 28, True)
    for line in text.splitlines():
        c = line.replace("**", "").strip()
        if not c:
            continue
        if c.startswith("### "):
            body += para(c[4:], 13, True)
        elif c.startswith("## "):
            body += para(c[3:], 16, True)
        elif c.startswith("# "):
            body += para(c[2:], 20, True)
        elif c[0] in "-*•":
            body += para(c.lstrip("-*• "), bullet=True)
        else:
            body += para(c)

    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document xmlns:w="{W}"><w:body>{body}'
        '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="708" w:footer="708" w:gutter="0"/></w:sectPr>'
        "</w:body></w:document>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        "</Relationships>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", rels)
        z.writestr("word/document.xml", document)
    return buf.getvalue()

# ---------------- SIDEBAR ----------------
page = st.sidebar.radio(
    "Choose your studio",
    [
        "Home",
        "Text Studio",
        "Social Media Studio",
        "Poster Studio",
        "Video Studio",
        "Document Studio"
    ]
)

# ---------------- HOME ----------------

if page == "Home":

    st.title("✨ CreateAI")

    st.subheader(
        "Smart Digital Content Generator"
    )

    st.write(
        "Create text, social media content, "
        "images, posters, videos and presentations "
        "using AI."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)
col3.metric("AI Videos", "Images + Voice")
    st.subheader("Explore CreateAI")

    st.write("""
    - 📝 Text Studio
    - 📱 Social Media Studio
    - 🎨 Poster Studio
    - 🎬 Video Studio
    - 📄 Document Studio
    """)

    st.info(
        "Select a studio from the sidebar to begin."
    )


# ---------------- TEXT STUDIO ----------------

elif page == "Text Studio":

    st.title("📝 AI Text Studio")

    task = st.selectbox(
        "Choose your task",
        [
            "General Writing",
            "Email Writing",
            "Resume Summary",
            "Text Summarization",
            "Presentation Content",
            "Creative Writing"
        ]
    )

    prompt = st.text_area(
        "What would you like to create?",
        height=150
    )

    if st.button("Generate Text"):

        if prompt.strip():

            try:
                with st.spinner(
                    "Nemotron is generating..."
                ):

                    result = generate_text(
                        f"Task: {task}\nRequest: {prompt}"
                    )

                st.success("Content generated!")

                st.markdown(result)

                st.download_button(
                    "Download Text",
                    result,
                    file_name="createai_text.txt"
                )

            except Exception as e:
                st.error(f"Error: {e}")

        else:
            st.warning("Please enter a prompt.")


# ---------------- SOCIAL MEDIA STUDIO ----------------

elif page == "Social Media Studio":

    st.title("📱 Social Media Studio")

    platform = st.selectbox(
        "Select platform",
        [
            "Instagram",
            "LinkedIn",
            "Facebook",
            "Threads"
        ]
    )

    content_type = st.selectbox(
        "Select content",
        [
            "Caption",
            "Post",
            "Hashtags",
            "Announcement",
            "Professional Bio"
        ]
    )

    topic = st.text_area(
        "Enter your topic"
    )

    tone = st.selectbox(
        "Choose tone",
        [
            "Professional",
            "Creative",
            "Friendly",
            "Informative"
        ]
    )

    if st.button("Generate Social Content"):

        if topic.strip():

            try:
                with st.spinner(
                    "Creating social media content..."
                ):

                    result = generate_text(
                        f"Create a {content_type} for "
                        f"{platform}. Topic: {topic}. "
                        f"Tone: {tone}. Make it engaging."
                    )

                st.markdown(result)

                st.download_button(
                    "Download Content",
                    result,
                    file_name="social_content.txt"
                )

            except Exception as e:
                st.error(str(e))

        else:
            st.warning("Enter a topic.")


# ---------------- POSTER STUDIO ----------------

elif page == "Poster Studio":

    st.title("🎨 AI Poster Studio")

    title = st.text_input(
        "Poster title"
    )

    subtitle = st.text_input(
        "Poster subtitle"
    )

    prompt = st.text_area(
        "Describe your poster artwork",
        placeholder=(
            "A modern technology event poster, "
            "futuristic design, professional lighting..."
        ),
        height=120
    )

    if st.button("Generate Poster"):

        if prompt.strip():

            try:
                with st.spinner(
                    "FLUX is generating your artwork..."
                ):

                    artwork = generate_image(
    prompt + ", no text, no letters, no words, "
    "no watermark, clean empty space at the bottom"
)

                    poster = make_poster(
                        artwork,
                        title or "CreateAI",
                        subtitle or "Create something amazing"
                    )

                st.success("Poster generated!")

                st.image(
                    poster,
                    caption="Your CreateAI Poster",
                    use_container_width=True
                )

                output = io.BytesIO()

                poster.save(
                    output,
                    format="PNG"
                )

                st.download_button(
                    "Download Poster",
                    output.getvalue(),
                    file_name="createai_poster.png",
                    mime="image/png"
                )

            except Exception as e:
                st.error(f"Poster error: {e}")

        else:
            st.warning("Describe your poster first.")


# ---------------- VIDEO STUDIO ----------------
elif page == "Video Studio":

    st.title("🎬 AI Video Studio")

    st.write("Create a short video from AI-generated scenes.")

    topic = st.text_area(
        "Describe your video topic",
        placeholder="A promo video for our college tech fest",
        height=120
    )

    scene_count = st.slider("Number of scenes", 3, 5, 3)

    if st.button("Generate Video"):

        if topic.strip():

            try:
                with st.spinner("Writing your scenes..."):
                    plan = generate_text(
                        f"Create exactly {scene_count} scenes for a short "
                        f"video about: {topic}. Write one scene per line "
                        "in this exact format: caption | visual description. "
                        "The caption is one short sentence, maximum 10 words. "
                        "The visual description describes only the picture. "
                        "No numbering and no extra text."
                    )

                scenes_info = []
                for line in plan.splitlines():
                    if "|" in line:
                        caption, visual = line.split("|", 1)
                        caption = caption.strip(" -*0123456789.").strip()
                        scenes_info.append((caption, visual.strip()))

                scenes_info = scenes_info[:scene_count]

                if not scenes_info:
                    raise ValueError("Could not read the scenes. Try again.")

                scenes = []
                progress = st.progress(0)

                for n, (caption, visual) in enumerate(scenes_info):
                    st.write(f"Creating scene {n + 1} of {len(scenes_info)}...")
                    img = generate_image(
                        visual + ", cinematic, high quality, "
                        "no text, no letters, no words, no watermark"
                    )
                    scenes.append((img, caption))
                    progress.progress((n + 1) / len(scenes_info))

                with st.spinner("Building your video..."):
                    video = make_video_from_images(scenes)

                with st.spinner("Adding voice narration..."):
                    try:
                        video = add_narration(
                            video, [c for _, c in scenes]
                        )
                    except Exception as e:
                        st.warning(
                            f"Narration failed, video has no audio: {e}"
                        )

                st.video(video)

                st.download_button(
                    "Download Video",
                    video,
                    file_name="createai_video.mp4",
                    mime="video/mp4"
                )

            except Exception as e:
                st.error(f"Video error: {e}")

        else:
            st.warning("Enter a video topic.")
# ---------------- DOCUMENT STUDIO ----------------

elif page == "Document Studio":

    st.title("📄 Document & Presentation Studio")

    document_type = st.selectbox(
        "Choose document type",
        [
            "Presentation",
            "Project Report",
            "Study Notes",
            "Article",
            "Business Proposal"
        ]
    )

    topic = st.text_area(
        "Enter your topic",
        height=120
    )

    if document_type == "Presentation":
        slide_count = st.slider("Number of slides", 3, 12, 6)
    else:
        slide_count = 6

    if st.button("Generate Document"):

        if topic.strip():

            try:
                with st.spinner("Creating your document..."):

                    if document_type == "Presentation":

                        result = generate_text(
                            f"Create a presentation about: {topic}. "
                            f"Make exactly {slide_count} slides. "
                            "Use this exact format for every slide:\n"
                            "SLIDE: slide title\n"
                            "- bullet point\n"
                            "- bullet point\n"
                            "Give 3 to 5 short bullet points per slide, "
                            "maximum 14 words each. The first slide is an "
                            "introduction and the last slide is a "
                            "conclusion. No extra text."
                        )

                        slides = parse_slides(result)

                        if not slides:
                            raise ValueError(
                                "Could not read the slides. Try again."
                            )

                        file_bytes = build_pptx(topic.strip(), slides)
                        file_name = "createai_presentation.pptx"
                        mime = (
                            "application/vnd.openxmlformats-"
                            "officedocument.presentationml.presentation"
                        )

                    else:

                        result = generate_text(
                            f"Write a detailed {document_type} about: "
                            f"{topic}. Use '#' for the title, '##' for "
                            "section headings and '-' for bullet points. "
                            "Write clear, useful content."
                        )

                        file_bytes = build_docx(topic.strip(), result)
                        file_name = "createai_document.docx"
                        mime = (
                            "application/vnd.openxmlformats-"
                            "officedocument.wordprocessingml.document"
                        )

                st.success("Document generated!")

                if document_type == "Presentation":
                    for n, (title, bullets) in enumerate(slides, 1):
                        st.subheader(f"Slide {n}: {title}")
                        for b in bullets:
                            st.write(f"- {b}")
                else:
                    st.markdown(result)

                st.download_button(
                    "Download PowerPoint" if document_type == "Presentation"
                    else "Download Word Document",
                    file_bytes,
                    file_name=file_name,
                    mime=mime
                )

            except Exception as e:
                st.error(f"Document error: {e}")

        else:
            st.warning("Enter a topic.")
# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "CreateAI | Smart Digital Content Generator | "
    "Powered by NVIDIA AI"
)