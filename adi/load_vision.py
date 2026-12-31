"""Loader for the unified ADI vision checkpoint (single file)."""
from adi.adi_vision_unified import ADIUnifiedVisionModel

def load_adi_vision(ckpt_path=r"C:\Users\ola\downloads\ctm\adi\adi_vision_unified.pt"):
    return ADIUnifiedVisionModel(ckpt_path)

if __name__ == "__main__":
    import sys
    img = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\ola\downloads\ctm\adi\test_images\bus.jpg"
    m = load_adi_vision()
    out = m.predict(img)
    print(out["text"])
    print(out["activations"])
