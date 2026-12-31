"""ADI loader - quick access to ADI vision model."""
from pathlib import Path

def load_vision(ckpt_path=None):
    from adi.adi_vision_unified import ADIUnifiedVisionModel
    if ckpt_path is None:
        ckpt_path = Path(__file__).resolve().parent / "adi_vision_unified.pt"
    return ADIUnifiedVisionModel(str(ckpt_path))

if __name__ == "__main__":
    import sys
    img = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parent / "test_images" / "bus.jpg")
    model = load_vision()
    out = model.predict(img)
    print(out["text"])
    print(out["activations"])
