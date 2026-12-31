import sys, json
from pathlib import Path
from adi.adi_vision_unified import ADIUnifiedVisionModel

def main():
    ckpt = Path(__file__).resolve().parent / "adi_vision_unified.pt"
    img = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parent / "test_images" / "bus.jpg")
    model = ADIUnifiedVisionModel(str(ckpt))
    out = model(img)  # single monolithic forward
    print(out["text"])
    print(json.dumps({k:v for k,v in out.items() if k!="text"}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
