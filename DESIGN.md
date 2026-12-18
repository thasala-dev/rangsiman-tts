---
name: Rangsiman TTS
description: Thai on-device text-to-speech, released like a Thai cassette album.
colors:
  sun: "#F26A1B"
  sun-deep: "#A8420A"
  sun-soft: "#FFE3CF"
  side-b: "#2F5BFF"
  ink: "#1A1410"
  ink-2: "#4A3F36"
  ink-3: "#6B5E52"
  paper: "#FFFDF8"
  paper-2: "#F7F1E8"
  shell: "#1E1813"
  shell-2: "#2B231C"
  shell-line: "#3D332A"
typography:
  display:
    fontFamily: "Kanit, Noto Sans Thai, system-ui, sans-serif"
    fontSize: "clamp(3.2rem, 8.5vw, 6rem)"
    fontWeight: 900
    lineHeight: 1
    letterSpacing: "-0.03em"
  headline:
    fontFamily: "Kanit, Noto Sans Thai, system-ui, sans-serif"
    fontSize: "1.5rem"
    fontWeight: 700
    lineHeight: 1.25
  title:
    fontFamily: "Kanit, Noto Sans Thai, system-ui, sans-serif"
    fontSize: "1.08rem"
    fontWeight: 500
    lineHeight: 1.4
  body:
    fontFamily: "Kanit, Noto Sans Thai, system-ui, sans-serif"
    fontSize: "17px"
    fontWeight: 300
    lineHeight: 1.7
  label:
    fontFamily: "Kanit, Noto Sans Thai, system-ui, sans-serif"
    fontSize: "0.82rem"
    fontWeight: 500
    lineHeight: 1.4
  code:
    fontFamily: "ui-monospace, SF Mono, Menlo, Consolas, monospace"
    fontSize: "0.88rem"
    fontWeight: 400
    lineHeight: 1.7
rounded:
  pill: "999px"
  deck: "22px"
  code: "14px"
  label: "12px"
  track: "10px"
  key: "6px"
spacing:
  spine: "92px"
  panel-y: "clamp(48px, 7vw, 96px)"
  panel-x: "clamp(20px, 5vw, 72px)"
components:
  button-ink:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.paper}"
    rounded: "{rounded.pill}"
    padding: "0.8em 1.25em"
  button-line:
    backgroundColor: "transparent"
    textColor: "{colors.ink}"
    rounded: "{rounded.pill}"
    padding: "0.8em 1.25em"
  button-sun:
    backgroundColor: "{colors.sun}"
    textColor: "{colors.ink}"
    rounded: "{rounded.pill}"
    padding: "0.95em 1.5em"
  track-a-selected:
    backgroundColor: "{colors.sun}"
    textColor: "{colors.ink}"
    rounded: "{rounded.track}"
    padding: "0.5em 0.8em"
  track-b-selected:
    backgroundColor: "{colors.side-b}"
    textColor: "#FFFFFF"
    rounded: "{rounded.track}"
    padding: "0.5em 0.8em"
  label-card:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    rounded: "{rounded.label}"
    padding: "12px 14px 10px"
  deck-shell:
    backgroundColor: "{colors.shell}"
    textColor: "{colors.paper}"
    rounded: "{rounded.deck}"
  code-block:
    backgroundColor: "{colors.shell}"
    textColor: "#F5E9DA"
    rounded: "{rounded.code}"
    padding: "22px"
---

# Design System: Rangsiman TTS

## Overview

**Creative North Star: "The Unfolded J-Card"**

The project page is a Thai pop cassette insert laid flat: a black spine on the left, a solid sun-orange cover, a dark tape deck set into the cover that actually plays, then paper-white liner-note panels separated by dashed fold creases. The card is offset-printed: flat ink on paper, two spot inks (orange for side A, blue for side B), and one material exception, the deck, which is the only object with weight and shadow.

Density is liner-note density: generous panel padding, a sticky panel title in a left column, content in a wide right column. Every list that can be a tracklist is one: voices are numbered tracks on side A and side B, results put CER where track times go, generated clips stack as a session tracklist.

**Key Characteristics:**
- Spine + cover + panels, joined by dashed crease rules.
- Sun orange (#F26A1B) as the cover field and the brand mark; near-black ink on it.
- Kanit is the only typeface; monospace appears only in code and key caps.
- Side A orange, side B blue: the two print inks always mean voice gender sides.
- One motion: the sun-hub reels turn while audio plays or is being made, with eased start and stop.

## Colors

Warm offset print: an orange field, brown-black ink, cream paper, one blue second ink, and a warm near-black deck.

### Primary
- **Sun Orange** (sun): the cover background, the logo hub and rays, the Speak/Load button, selected side-A tracks, deck title, progress fill, caret and focus rings inside the deck.
- **Burnt Sun** (sun-deep): orange on paper where text needs contrast: track numbers in the results list, step numbers, the best CER value, text links.
- **Sun Wash** (sun-soft): the highlight band behind the best row in comparison tables. Nothing else.

### Secondary
- **Side B Blue** (side-b): the second print ink, reserved for side B (male voices): selected side-B tracks (white text) and side-B numbers on paper. On the dark deck its unselected numbers lighten to #8EA6FF.

### Neutral
- **Ink** (ink): text, the spine, primary ink buttons, table header rules, global focus outline.
- **Ink 2 / Ink 3** (ink-2, ink-3): body copy in panels; secondary labels, table headers, English glosses, fine print.
- **Paper** (paper): page and panel ground; the deck's text-label card.
- **Paper 2** (paper-2): the small-print (license) panel ground.
- **Deck Shell / Shell 2 / Shell Line** (shell, shell-2, shell-line): the deck body, its inset wells (reel window, meter, legal strip), and its 1px hairlines. Code blocks reuse the shell.

### Named Rules
**The Two Inks Rule.** Orange means side A, blue means side B. Blue never appears for anything that is not side B.

**The Label Ink Rule (family site).** Each release has a catalog number (RTS-01, RTS-02, …) and one label ink, used for its spine band on the catalog shelf, its column head in the comparison table, and its model page's cover: RTS-01 sun `#F26A1B` (ink text), RTS-02 moss `#2E6B46` (paper text; `#24553A` for links on paper, `#DDEBE1` for highlighted rows). A new release picks an ink that is neither sun nor side-B blue. Side A orange and side B blue keep meaning female and male voices inside every model page. The spine and the sun hub stay the same on every page.

**The Ink-On-Sun Rule.** Text on the orange cover is ink. The one exception is display-size cream "TTS" on the og card.

## Typography

**Display Font:** Kanit (with Noto Sans Thai, system-ui)
**Body Font:** Kanit, light (300)
**Label/Mono Font:** system monospace stack, code and `kbd` only

**Character:** one Thai+Latin family carries everything by weight alone: 900 for the cover title, 700 for panel titles and track numbers, 500 for emphasis and labels, 300 for reading text. Bilingual lines pair Thai first with English after a middle dot (" · "), English often a step lighter.

### Hierarchy
- **Display** (900, clamp 3.2–6rem, 1, -0.03em): the cover title only; the second word drops to 300.
- **Headline** (700, 1.5rem, 1.25): sticky panel titles; deck title at 1.4rem in sun.
- **Title** (500, 1–1.08rem, 1.4): sub-heads inside panels.
- **Body** (300, 17px, 1.7): panel text, max 68–78ch.
- **Label** (500, 0.78–0.9rem): side names, field heads, table headers, catalog line.

### Named Rules
**The One Face Rule.** Kanit is the only face. Hierarchy comes from weight and size, never a second family; numbers use tabular figures.

## Layout

A two-column grid: a sticky 92px ink spine (logo hub, name set vertically, vertical nav) and the content column. The cover pads clamp(28–72px) and holds the title block (max 1080px) with the deck below it, bleeding to the cover's bottom edge. Panels use a 1 : 3.2 grid, title left and sticky at 24px, content right, padded clamp(48–96px) vertically and clamp(20–72px) horizontally.

Breakpoints: at 1100px multi-column notes and results collapse to one column; at 900px the spine becomes a top strip with a menu button and a dropdown nav, and panels go single-column with static titles; at 620px the tracklist, knobs, and license columns stack and reels shrink from 74px to 58px.

## Elevation & Depth

The paper is flat. Depth belongs to the deck alone: a long soft drop below the shell and a faint inner top highlight, as if a cassette shell sits on the card. The Load/Speak sun button carries a small soft shadow that grows on hover. Everything else separates by tone (shell vs shell-2) and rules.

### Shadow Vocabulary
- **Deck drop** (`box-shadow: 0 -1px 0 rgba(255,255,255,.06) inset, 0 30px 60px -30px rgba(26,20,16,.6)`): the deck shell only.
- **Sun button lift** (`0 6px 14px -6px rgba(0,0,0,.45)`, hover `0 10px 20px -8px rgba(0,0,0,.55)`): the primary transport button.

### Named Rules
**The One Object Rule.** Only the deck casts a shadow. Panels, tables, and cards on paper stay flat.

## Shapes

Pills for every pressable control (buttons, example chips, tabs, copy). Rounded rectangles for things that sit inside the deck: track buttons (10px), the label card (12px), code (14px). The deck shell is rounded on top only (22px, 18px on phones) so it reads as a cassette rising out of the cover. Panels are square and divided by 2px dashed crease rules; the results list uses dotted leaders between name and value, like a printed tracklist. Round 38px icon buttons for clip play and download.

## Components

Family components (2026-12): **Catalog shelf** (`.shelf-wrap`, `.release`): the dark case set into the cover holds one label-paper strip per release, with an ink band carrying the vertical catalog number, title, status pill (dashed outline = preview), spec cells, and actions; a release slides 6px right on hover/focus. Shelf and comparison table are generated from `docs/assets/data/models.json` by `tools/build_catalog.py`. **Sample deck** (RTS-02): the deck shell with reels, language pills, sentence cards (label paper) and the A/B voice tracklist, playing pre-rendered clips. Arabic text uses Noto Sans Arabic, the only exception to the One Face Rule, because Kanit has no Arabic glyphs.

### Buttons
- **Shape:** full pill (999px), Kanit 500, 2px border slot, press scales to 0.98.
- **Ink:** ink ground, paper text; hover deepens to black. Cover primary link.
- **Line:** 2px ink outline; hover adds an 8% ink wash.
- **Sun:** the transport button in the deck (Load, Speak), sun ground, ink text, soft lift; hover brightens to #FF7A2B.
- **Focus:** 3px ink outline offset 3px on paper; sun outline inside the deck.

### Tracklist (signature)
Voices are numbered tracks in two columns, Side A (female, orange numbers) and Side B (male, blue numbers). Each is a hidden radio over a 1px shell-line bordered row: number, Thai name, English name. Selected fills the row with that side's ink.

### Deck (signature)
Dark shell with: sun-colored title and live status line; a reel window (two sun-hub reels joined by a brown tape band) in a pill-shaped well; a paper label card with ruled lines for the text input (sun ring on focus); outline example chips; the tracklist; speed knobs with sun accent; transport; a session list of clips with dashed separators; a legal strip at the bottom in shell-2.

### Liner-note panels
Sticky title left, content right; three-column notes; CER tracklist with dotted leaders; comparison table with 2px ink header rule and sun-wash best row; numbered steps with two-digit sun-deep counters; pill tabs over shell code blocks with a pill copy button.

### Navigation
The spine: vertical-set links at 72% paper, sun on hover, external links dimmer and smaller below a short rule. Mobile: horizontal strip, 44px menu button, full-width dropdown list.

### Brand assets
The logo is a tape hub that is a sun: an orange disc with a cream hub ring and six sprockets, ringed by uneven rays that read as waveform bars (`docs/assets/img/logo.svg`; simplified 8-ray `favicon.svg`; the deck reels reuse it as an inline symbol). `rays.svg` is the same ray burst at 14% ink, cropped off the cover's top-right corner. Rasters are code-made, no image generation: `og.png` (1200×630) is rendered by headless browser from `tools/site_art/og-card.html`, and `apple-touch-icon.png` / `favicon-32.png` from `tools/site_art/icon-card.html` (favicon on ink). Edit the HTML source and re-render; never hand-edit the PNGs.

## Do's and Don'ts

### Do:
- **Do** set the name as "Rangsiman TTS" exactly, with "TTS" lighter (cover) or in sun (spine).
- **Do** write bilingual labels Thai first, " · ", then English.
- **Do** separate paper panels with 2px dashed crease rules, not cards or shadows.
- **Do** present any list of voices or results as a numbered tracklist with tabular figures.
- **Do** keep motion to reel rotation, eased in and out, and stop it under prefers-reduced-motion.

### Don't:
- **Don't** use a typeface other than Kanit; monospace is for code and key caps only.
- **Don't** use blue for anything but side B; don't set sun orange as text on paper (use sun-deep).
- **Don't** add shadows to paper surfaces; the deck is the only lifted object.
- **Don't** put body or label text in white on the sun cover.
