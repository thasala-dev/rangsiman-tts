"""Write the catalog shelf and the comparison table into docs/index.html from docs/assets/data/models.json.

To add a model: add an entry to models.json, give it its own page folder under docs/, then run
    python tools/build_catalog.py
The script only replaces the text between the <!-- shelf --> and <!-- compare --> markers. CC0.
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"


def e(s: str) -> str:
    return html.escape(str(s), quote=True)


def bi(s: str) -> str:
    """'ไทย · English' -> Thai line plus a lighter English line."""
    if " · " not in s:
        return e(s)
    th, en = s.split(" · ", 1)
    return f'{e(th)}<span class="en" lang="en">{e(en)}</span>'


def spine(m: dict) -> str:
    sample = ""
    if m.get("sample"):
        sample = (f'<button class="tape-play" type="button" data-src="{e(m["sample"])}" '
                  f'aria-label="เล่นตัวอย่างเสียง {e(m["catno"])} · Play a {e(m["name"])} sample: {e(m["sample_text"])}">'
                  '<svg class="tape-reel" viewBox="0 0 64 64" aria-hidden="true"><use href="#hub"/></svg>'
                  '<svg class="tape-icon" viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M8 5.5v13l10.5-6.5z" fill="currentColor"/></svg>'
                  '</button>')
    return f'''      <li class="release" style="--tape-ink: {e(m["ink"])}; --tape-on-ink: {e(m["ink_text"])}">
        <a class="tape-band" href="{e(m["page"])}" aria-label="{e(m["catno"])}: {e(m["name"])} {e(m["version"])}">
          <span class="tape-catno">{e(m["catno"])}</span>
        </a>
        <div class="tape-title">
          <h3><a href="{e(m["page"])}">{e(m["name"])}</a> <span class="tape-version">{e(m["version"])}</span></h3>
          <p class="tape-status is-{e(m["status"])}">{e(m["status_label"])}</p>
          <p class="tape-summary">{e(m["summary_th"])}<span lang="en">{e(m["summary_en"])}</span></p>
        </div>
        <dl class="tape-specs">
          <div><dt>ภาษา · Languages</dt><dd>{bi(m["languages"])}</dd></div>
          <div><dt>เสียง · Voices</dt><dd class="num">{e(m["voices"])}</dd></div>
          <div><dt>ขนาด · Size</dt><dd class="num">{e(m["size"])}<span class="en">{e(m["size_note"])}</span></dd></div>
          <div><dt>Thai CER</dt><dd class="num">{e(m["thai_cer"])}<span class="en">{e(m["cer_method"])}</span></dd></div>
          <div><dt>สัญญาอนุญาต · License</dt><dd>{e(m["license"])}<span class="en">เชิงพาณิชย์ · Commercial: {e(m["commercial"].split(" · ")[-1])}</span></dd></div>
        </dl>
        <div class="tape-actions">
          {sample}
          <a class="btn ink" href="{e(m["page"])}">เปิด · Open <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M5 12h13m-5-5 5 5-5 5" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg></a>
          <a class="btn line" href="{e(m["try_href"])}">{e(m["try"])}</a>
        </div>
      </li>'''


ROWS = [
    ("สถานะ · Status", "status_label"),
    ("ภาษา · Languages", "languages"),
    ("เสียง · Voices", "voices"),
    ("ขนาด · Size", lambda m: f'{m["size"]} · {m["size_note"]}'),
    ("Thai CER", lambda m: f'{m["thai_cer"]} · {m["cer_method"]}'),
    ("สัญญาอนุญาต · License", "license"),
    ("ใช้เชิงพาณิชย์ · Commercial use", "commercial"),
    ("ที่มา · Built from", "base"),
    ("เลือกรุ่นนี้ถ้า · Pick it if", "pick_if"),
]


def compare(models: list[dict]) -> str:
    head = "".join(f'<th scope="col" style="--tape-ink: {e(m["ink"])}"><a href="{e(m["page"])}"><span class="catno">{e(m["catno"])}</span> {e(m["name"])}</a></th>' for m in models)
    body = []
    for label, key in ROWS:
        cells = "".join(f"<td>{bi(key(m) if callable(key) else m[key])}</td>" for m in models)
        body.append(f'          <tr><th scope="row">{bi(label)}</th>{cells}</tr>')
    return (f'        <table class="tbl compare" style="--n: {len(models)}">\n          <thead><tr><td></td>{head}</tr></thead>\n          <tbody>\n'
            + "\n".join(body) + "\n          </tbody>\n        </table>")


VS_ROWS = [
    ("Thai CER · Same test, lower is clearer", "bench_cer"),
    ("CER ของประโยคที่ไม่มีรุ่นไหนเคยเทรน · Sentences no model trained on", "bench_cer_unseen"),
    ("ขนาด · Size", lambda m: f'{m["size"]} · {m["size_note"]}'),
    ("เวลาต่อประโยค · Time per sentence", "bench_time"),
    ("เสียง · Voices", "voices"),
    ("ภาษา · Languages", "languages"),
    ("สัญญาอนุญาต · License", "license"),
]


def versus(groups: list[dict], models: list[dict]) -> str:
    """Our model next to the closest open Thai model, one small table per pair."""
    ours = {m["catno"]: m for m in models}
    out = []
    for g in groups:
        ms = [{**ours[m["ours"]], **m} if "ours" in m else m for m in g["models"]]
        head = "".join(
            f'<th scope="col" style="--tape-ink: {e(m.get("ink", "#8A8078"))}"><a href="{e(m.get("page") or m["href"])}">'
            f'<span class="catno">{e(m.get("catno") or m["by"])}</span> {e(m["name"])}</a></th>' for m in ms)
        body = "\n".join(
            f'          <tr><th scope="row">{bi(label)}</th>'
            + "".join(f"<td>{bi(key(m) if callable(key) else m[key])}</td>" for m in ms) + "</tr>" for label, key in VS_ROWS)
        out.append(f'        <h3 class="versus-title">{bi(g["title"])}</h3>\n'
                   f'        <table class="tbl compare" style="--n: {len(ms)}">\n          <thead><tr><td></td>{head}</tr></thead>\n'
                   f'          <tbody>\n{body}\n          </tbody>\n        </table>')
    return "\n".join(out)


def mini(m: dict) -> str:
    langs = m["languages"].split(" · ")[-1]
    return f'''          <li><a class="mini" href="{e(m["page"])}" style="--tape-ink: {e(m["ink"])}; --tape-on-ink: {e(m["ink_text"])}">
            <span class="mini-band">{e(m["catno"])}</span>
            <span class="mini-body">
              <span class="mini-name">{e(m["name"])} <span class="tape-version">{e(m["version"])}</span></span>
              <span class="mini-status is-{e(m["status"])}">{e(m["status_label"])}</span>
              <span class="mini-langs">{e(langs)}</span>
              <span class="mini-specs"><span>{e(m["voices"])} voices</span><span>{e(m["size"])}</span><span>{e(m["license"])}</span></span>
            </span>
            <svg class="mini-go" viewBox="0 0 24 24" width="20" height="20" aria-hidden="true"><path d="M5 12h13m-5-5 5 5-5 5" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>
          </a></li>'''


def put(page: str, marker: str, block: str) -> str:
    pat = re.compile(rf"(<!-- {marker} -->).*?(<!-- /{marker} -->)", re.S)
    if not pat.search(page):
        raise SystemExit(f"marker {marker} not found")
    return pat.sub(lambda m: m.group(1) + "\n" + block + "\n" + m.group(2), page)


def main() -> None:
    data = json.loads((DOCS / "assets/data/models.json").read_text(encoding="utf-8"))
    models = data["models"]
    p = DOCS / "index.html"
    page = p.read_text(encoding="utf-8")
    page = put(page, "shelf", "\n".join(spine(m) for m in models))
    page = put(page, "compare", compare(models))
    page = put(page, "versus", versus(data["versus"], models))
    page = put(page, "cover-models", "\n".join(mini(m) for m in models))
    p.write_text(page, encoding="utf-8")
    print(f"{len(models)} models -> {p}")


if __name__ == "__main__":
    main()
