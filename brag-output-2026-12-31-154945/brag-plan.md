# Brag Plan: ADI Vision Model

## What is this app?
ADI is a vision model built by Renderon Lab that looks at a real image and explains what it sees in plain language — a proof-of-test, not a slide deck.

## The angle
A research model that actually runs: one image in, one clear sentence out. The proof is the output.

## Hook (first 2-3 seconds)
"ADI sees." Big, confident, immediate.

## Key moments (the middle)
- The real test photo (bus scene) drops in as the thing being seen.
- ADI's detections surface: "4 people · 1 bus · 1 stop sign".
- ADI reads the scene text and produces a plain-language answer.
- The "proof of test" moment: the actual model output line, shown as evidence.

## Outro / punchline
"ADI Vision Model. Built by Renderon Lab. Proof of test."

## User flow worth showing
Load image -> ADI analyzes scene -> ADI outputs language. The real bus.jpg test and the real output text.

## Tone
- Preset: polished
- Freeform direction (if any): confident lab proof, cinematic but readable

## Format
- Landscape 16:9 (1920x1080)

## Duration
- 20 seconds

## Music plan
- No music (no bundled track selected; keep it clean/proof-like). SFX: none.

## Narration plan
- Narration: off

## Visual source material
- `adi/test_images/bus.jpg` (real test image)
- Real output: "I see 4 people. I also see 1 bus. Other objects: 1 stop sign. I can read text: EMI, Madrid', Lu miuils W \" clicuricu `v Ulau, lille, clsctricameMic."
- Real activations: person_present 0.971, multi_person 0.818, vehicle_present 0.622, text_present 1.0, scene_nonempty 0.996
- Project files: `adi/adi_vision_unified.py`, `adi/loader.py`, `adi/README.md`

## Storyboard
| Scene | Time | On-screen text | Visual | Motion | SFX/Music cue |
|---|---:|---|---|---|---|
| Hook | 0-2.5s | "ADI sees." / "A vision model that speaks." | Dark lab backdrop, big type | Fast fade+rise | none |
| Reveal | 2.5-6.0s | "Real test. Real image." | bus.jpg slides in as evidence card | Slide in, gentle scale settle | none |
| Detect | 6.0-10.0s | "4 people" "1 bus" "1 stop sign" "text read" | Detection chips pop over/near image | Staggered pop | none |
| Proof | 10.0-15.5s | "Proof of test" + actual output line | Terminal/proof card with real model output | Type-in feel / fade lines | none |
| Outro | 15.5-20.0s | "ADI Vision Model" "Built by Renderon Lab" "Proof of test" | Clean end card | Confident settle | none |
