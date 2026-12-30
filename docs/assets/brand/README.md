# HippocampAI Brand Assets

The public visual identity is restrained and flat: no gradients, shadows or 3D
effects, with accessible contrast on light and dark backgrounds.

## Palette

| Role | Light / print token | Dark-theme chart token | Use |
| --- | --- | --- | --- |
| Primary deep indigo/blue | `#1E3A8A` deep indigo / `#1D4ED8` blue | `#93C5FD` / `#60A5FA` | Native engine series, primary actions, banner background `#172554` |
| Secondary teal | `#0F766E` | `#2DD4BF` | Controlled baselines, secondary accents, banner mark |
| Slate neutral | `#334155` / `#475569` | `#94A3B8` / `#CBD5E1` | Body text, borders, unavailable/secondary labels |
| Positive green | `#15803D` | `#4ADE80` | Pass/healthy states, positive callouts |
| Warning amber | `#B45309` | `#FBBF24` | Targets, synthetic-read-scale labels, caution states |
| Negative | `#991B1B` | `#FCA5A5` | Failures/error states |

Chart canvases use `#FFFFFF` (light) and `#0B1220` (dark), with panel surfaces
`#F8FAFC`/`#111C2F` and text `#0F172A`/`#F8FAFC`; see
`bench/chart_system.py` for the canonical theme tokens and contrast helpers.

## Banner and diagrams

- `docs/assets/brand/banner.svg` — accessible SVG banner positioning
  “HippocampAI — Persistent Memory for Intelligent AI Agents”; self-contained
  deep indigo background works on light and dark GitHub themes.
- `docs/assets/architecture/overview-light.svg` and `overview-dark.svg` —
  concise architecture overview used with `<picture>` theme switching.
- `docs/assets/charts/*-light.svg` and `*-dark.svg` — generated benchmark charts;
  every chart has `role="img"`, `<title>`, `<desc>`, flat fills and an
  accompanying CSV/Markdown table.

Banner/diagram SVGs are generated deterministically by
`scripts/generate_showcase_assets.py` (run with `--check` to validate freshness).
