import os
import shutil
import tempfile
import cv2
import numpy as np

from pixel_watermark import PixelWatermark
from robust_watermark import RobustWatermark


def _create_synthetic_rgb(path, width=256, height=256):
    y_grid, x_grid = np.mgrid[0:height, 0:width]
    r = ((x_grid / max(1, width - 1)) * 220 + 15).astype(np.uint8)
    g = ((y_grid / max(1, height - 1)) * 220 + 15).astype(np.uint8)
    b = (((x_grid + y_grid) / max(1, width + height - 2)) * 220 + 15).astype(np.uint8)
    img_rgb = np.dstack([r, g, b])
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, img_bgr)


def _create_textured_image(path, width=512, height=512):
    rng = np.random.RandomState(123)
    base = np.zeros((height, width, 3), dtype=np.float32)
    y_grid, x_grid = np.mgrid[0:height, 0:width]
    base[:, :, 0] = 128 + 50 * np.sin(x_grid / 18.0) * np.cos(y_grid / 22.0)
    base[:, :, 1] = 110 + 45 * np.cos((x_grid + y_grid) / 25.0)
    base[:, :, 2] = 140 + 40 * np.sin((x_grid - y_grid) / 20.0)
    texture = rng.normal(0, 8, (height, width, 3))
    img = np.clip(base + texture, 0, 255).astype(np.uint8)
    cv2.imwrite(path, img)


def _apply_attack(src_path, dst_path, attack_type):
    img = cv2.imread(src_path)
    assert img is not None, f"Could not read {src_path}"

    if attack_type == "compression":
        temp_jpg = dst_path + ".jpg"
        cv2.imwrite(temp_jpg, img, [cv2.IMWRITE_JPEG_QUALITY, 50])
        attacked = cv2.imread(temp_jpg)
        os.remove(temp_jpg)
    elif attack_type == "noise":
        rng = np.random.RandomState(99)
        noise = rng.normal(0, 25, img.shape)
        attacked = np.clip(img + noise, 0, 255).astype(np.uint8)
    elif attack_type == "blur":
        attacked = cv2.GaussianBlur(img, (5, 5), 0)
    elif attack_type == "brightness":
        attacked = cv2.convertScaleAbs(img, alpha=1.5, beta=30)
    elif attack_type == "resize":
        h, w = img.shape[:2]
        small = cv2.resize(img, (w // 2, h // 2))
        attacked = cv2.resize(small, (w, h))
    else:
        raise ValueError(f"Unsupported attack: {attack_type}")

    cv2.imwrite(dst_path, attacked)


def run_tests():
    print("=== STARTING ROBUST WATERMARK & ATTACK SURVIVAL TESTS ===")
    tmp_dir = tempfile.mkdtemp(prefix="robust_wm_test_")
    try:
        rwm = RobustWatermark()
        pwm = PixelWatermark(strength=5)

        # 1. Verify unwatermarked image is NOT falsely detected
        unwm_path = os.path.join(tmp_dir, "unwatermarked_256.png")
        _create_synthetic_rgb(unwm_path, 256, 256)
        unwm_res = rwm.detect(unwm_path, "Capstone")
        print(f"[OK] Unwatermarked 256x256 check: detected={unwm_res['detected']} | bit_accuracy={unwm_res['robust_bit_accuracy']}%")
        assert not unwm_res["detected"], f"False positive on unwatermarked image: {unwm_res}"

        # 2. Test both 256x256 and 512x512 images with robust DCT + LSB coexistence
        test_cases = [
            ("synthetic_256", os.path.join(tmp_dir, "wm_256.png"), 256, 256, _create_synthetic_rgb),
            ("textured_512", os.path.join(tmp_dir, "wm_512.png"), 512, 512, _create_textured_image),
        ]

        required_attacks = ["compression", "noise", "blur", "brightness", "resize"]

        for label, img_path, w, h, generator in test_cases:
            generator(img_path, w, h)
            embed_res = rwm.embed(img_path, "Capstone")
            assert embed_res["success"], f"Robust embed failed on {label}: {embed_res}"
            assert pwm.embed_in_lsb(img_path, "Capstone"), f"LSB embed failed on {label}"

            # Clean detection (both LSB and Robust)
            lsb_text = pwm.extract_lsb(img_path)
            clean_res = rwm.detect(img_path, "Capstone")
            print(f"[OK] {label} clean: LSB='{lsb_text}' | Robust='{clean_res['extracted_text']}' ({clean_res['robust_bit_accuracy']}%)")
            assert lsb_text and "Capstone" in lsb_text, f"LSB broken after robust embed on {label}: {lsb_text}"
            assert clean_res["detected"] and clean_res["extracted_text"] == "Capstone"
            assert clean_res["robust_bit_accuracy"] >= 95.0

            # Survive all 5 required attacks
            for attack in required_attacks:
                att_path = os.path.join(tmp_dir, f"{label}_{attack}.png")
                _apply_attack(img_path, att_path, attack)
                att_res = rwm.detect(att_path, "Capstone")
                print(
                    f"[OK] {label} after {attack:10s}: detected={att_res['detected']} | "
                    f"text='{att_res['extracted_text']}' | bit_accuracy={att_res['robust_bit_accuracy']}%"
                )
                assert att_res["detected"], f"{label} failed to survive {attack}: {att_res}"
                assert att_res["extracted_text"] == "Capstone"
                assert att_res["robust_bit_accuracy"] >= 82.0

        print("\nALL ROBUST WATERMARK TESTS PASSED")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    run_tests()
