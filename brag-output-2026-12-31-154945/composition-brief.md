# Hyperframes Composition Brief: ADI Vision Model

## Objective
Create a short launch-style brag video for the ADI Vision Model built by Renderon Lab.

## Output
- Composition directory: `brag-output-2026-12-31-154945/composition/`
- Rendered video: `brag-output-2026-12-31-154945/brag.mp4`
- Format: landscape — 1920x1080
- Duration: 20 seconds

## Source Material
- Project root: `C:\Users\ola\downloads\ctm`
- Primary files read: `README.md`, `adi/ADI_VISION_NOTE.md`, `adi/adi_vision_unified.py`, `adi/loader.py`, `adi/experiments/results/phase4_proof.json`
- Product name: ADI Vision Model
- Tagline / strongest claim: A vision model that sees an image and explains it in plain language. Proof of test.
- Key UI or visual moment to recreate: The real `bus.jpg` test image and the real model output text.
- Copy that must appear verbatim:
  - "I see 4 people. I also see 1 bus. Other objects: 1 stop sign."
  - "Built by Renderon Lab"
  - "Proof of test"

## Creative Direction
- Tone preset: polished
- Creative direction: confident lab proof, cinematic but readable
- Interpretation: dark grounded palette, crisp type, deliberate motion, evidence-first.
- Angle: A research model that actually runs — the proof is the output.
- Hook: "ADI sees."
- Outro / punchline: "ADI Vision Model / Built by Renderon Lab / Proof of test"
- Avoid:
  - Generic SaaS language
  - Mentioning YOLO or Ultralytics
  - Fake metrics

## Storyboard
| Scene | Start-End | On-screen text | Visual | Motion / transition | Notes |
|---|---:|---|---|---|---|
| Hook | 0.0-2.5 | ADI sees. A vision model that speaks. | Dark field + glow | fade/blur in | strong first frame |
| Real test | 2.5-6.0 | REAL TEST / REAL IMAGE | bus.jpg evidence card | slide up + settle | show the thing |
| Detections | 6.0-10.0 | 4 people / 1 bus / 1 stop sign / text read | bus image + chips | staggered pop | specific |
| Proof | 10.0-15.5 | PROOF OF TEST + real output | proof terminal card | line reveals | verbatim output |
| Outro | 15.5-20.0 | ADI Vision Model / Built by Renderon Lab / Proof of test | end card | calm settle | final hold |

## Visual Guidance
- Palette: #0B0F14 bg, #F5F7FA ink, #7CF7C5 accent, #8AA4BF muted
- Typography: clean sans (Inter/system fallback), bold headlines
- Motifs: evidence card, scan/glow line, proof terminal
- Product/UI elements to show: bus.jpg and the real text output

## Audio Guidance
- Music: none
- SFX: none
- Silence only if intentional: yes (clean proof)

## Technical Constraints for Hyperframes
- Root data-composition-id must match the registered timeline key.
- Keep text readable; no fast unreadable flashes.
- No GSAP transform conflict with CSS transform.
- Use local/public image asset `public/bus.jpg`.
- One paused timeline.

## Acceptance Checks
- [ ] Matches brag plan
- [ ] Hook lands in first 2-3 seconds
- [ ] Actual product/UI moment appears
- [ ] Text is readable
- [ ] Duration is 20s
- [ ] No YOLO/Ultralytics mention
- [ ] `npx hyperframes check` passes
