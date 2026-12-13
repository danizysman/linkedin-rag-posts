# LinkedIn Figures & Diagrams Specification (Terracotta Light-Only)

This document is the canonical specification for all LinkedIn diagrams, architecture stacks, workflow figures, and animated visual exports under `posts/`.

## 1. Reference Skill & Design System

- **Skill:** `~/.gemini/config/skills/terracotta/SKILL.md`
- **Design Tokens:** `~/.gemini/config/skills/terracotta/DESIGN.md`
- **Reference Implementation:** `posts/v2/` (`elephant-goldfish-loops.html`, `rag-vertical-stack.html`, `render.mjs`)

## 2. Color Tokens (Light-Only)

All diagrams use a sun-baked, warm cream editorial palette with zero dark-mode colors.

| Role | Token | Hex | Usage |
| --- | --- | --- | --- |
| Outer canvas | `--bg` | `#F3E9D8` | Page and diagram background |
| Card / node surface | `--surface` | `#FAF5EC` | Elevated cards, loop nodes, metric tiles, edge pills |
| Inner container shell | `--shell` | `#EBE0CC` | Grouped loop/stack containers (`1px dashed #CBBBA3`) |
| Badge / icon well | `--badge-bg` | `#F3E4D3` | Icon containers, step tags, stage pills (`1px solid #DFC3AA`) |
| Primary ink | `--ink` | `#1F1915` | Display titles, node headers, primary metrics |
| Secondary ink | `--umber` | `#574C43` | Subtitles, node descriptions, footer taglines |
| Primary accent | `--terracotta` | `#C56A3C` | Connector lines, arrowheads, dots, active border/particle ring |
| High-contrast accent | `--clay` | `#A65329` | Uppercase kickers, step tags, pill text, return paths, particle core |
| Hairline rule | `--rule` | `#DDD0BC` | `1px solid` border on all elevated cards and pills |

### Prohibited Styles

- **No dark-slate colors:** Never use `#0B0F17`, `#0F172A`, `#111827`, `#1E293B`, or any dark background.
- **No neon accents:** Never use `#38BDF8`, `#34D399`, `#A78BFA`, or high-saturation cyber hues.
- **No gradients or shadows:** Zero `linearGradient`, zero `radialGradient`, zero `box-shadow`, and zero blur/glow halos.
- **Flat animation emphasis:** Animate active nodes with flat border-color (`#DDD0BC` -> `#C56A3C`) and fill (`#FAF5EC` -> `#F5E9D9`) transitions plus crisp unblurred vector particles (`r="6"` `#A65329` core + `r="14"` `#C56A3C` ring at `0.22` opacity).

## 3. Typography

Load Google Fonts explicitly in every HTML source (`DM Serif Display`, `Plus Jakarta Sans`, `JetBrains Mono`):

- **Display titles (`>= 48px`):** `DM Serif Display` at weight `400` (`font-weight: 400` — never bold), color `#1F1915`, `line-height: 1.08`.
- **Node headers (`28px–30px`):** `Plus Jakarta Sans` (`400` / `500` / `600`), color `#1F1915` (`DM Serif Display` at weight `400` may also be used for editorial card headings when never bolded).
- **Subtitles & footer annotations (`22px–23px`):** `Plus Jakarta Sans` (`500`), color `#574C43`, `line-height: 1.25–1.30`.
- **Technical kickers, step chips & stage pills (`>= 20px`):** `JetBrains Mono` (`500` / `600` / `700`), color `#A65329` (uppercase kickers with `0.06em` tracking).

## 4. Mobile-First Layout & Export Pipeline

LinkedIn feeds compress portrait assets to roughly `375px` wide on mobile devices (`~0.347x` scale from `1080px`). Every figure must stay immediately scannable at `375px` width:

- **Aspect ratio & viewport:** Portrait `4:5` (`1080x1350px` CSS viewport).
- **Flow direction:** Vertical top-to-bottom progression. Do not place multi-node stages side-by-side horizontally.
- **Copy budget:** Maximum **5–7 words per node** (concise title + short subtitle/pill).
- **Spacing & padding:** Generous outer margins (`38px 48px 34px`), card padding (`0 24px–26px`), and tall connector gaps (`>= 50px`) so edge pills never collide with container borders or arrowheads.
- **Render script:** Export with `posts/v2/render.mjs` using headless Chromium CDP at **`2x` DPR (`2160x2700px`)** and `ffmpeg`:
  - **Static / carousel:** `.png` (`2160x2700`, `2x` DPR).
  - **Animated (preferred for LinkedIn):** H.264 `.mp4` (`2160x2700`, `libx264`, `yuv420p`, `30 fps`, `4.0s` / `120` frames, `-crf 16`, `-movflags +faststart`) for native LinkedIn video upload.
  - **GIF fallback (optional):** `.gif` (`20 fps`, `4.0s` / `80` frames, `palettegen=max_colors=128:stats_mode=full` + `paletteuse=dither=bayer:bayer_scale=3:diff_mode=none` to prevent ghosting).

## 5. Definition of Done

Before considering any figure complete:

1. **Font load check passes:** Headless Chromium confirms `document.fonts.check(...)` is `true` for `DM Serif Display` (`400`), `Plus Jakarta Sans` (`500`), and `JetBrains Mono` (`700`) before capture.
2. **Palette & CSS hygiene:** Zero dark-slate hex codes, zero neon hex codes, zero gradients (`linearGradient` / `radialGradient`), and zero `box-shadow` declarations exist in the HTML/SVG source.
3. **375px visual verification:** Inspect the rendered `.png` (plus extracted `.mp4`/`.gif` frames if animated) and a `375px`-wide downscaled preview to verify zero text clipping, zero overlapping pills/arrows, zero GIF ghosting, and crisp mobile readability.
