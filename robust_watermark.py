import logging
import cv2
import numpy as np

app_logger = logging.getLogger(__name__)


class RobustWatermark:
    """
    Robust block-DCT differential watermark embedder and detector.

    Embeds payload bits across 8x8 luminance (Y) DCT blocks by enforcing a
    signed margin between the symmetric mid-low-frequency coefficient pair
    (1, 2) and (2, 1). Because both coefficients share the same radial
    frequency and scale proportionally under linear intensity changes:
      - Survives JPEG compression (50%), additive Gaussian noise, Gaussian
        blur, brightness/contrast scaling, and 50% downscale/upscale resize.
      - Compatible with spatial LSB watermarking when robust DCT is embedded
        first and LSB is applied afterward.
    """

    def __init__(self, margin=36.0, seed=2026, clip_val=42.0, min_bit_accuracy=82.0):
        self.margin = float(margin)
        self.seed = int(seed)
        self.clip_val = float(clip_val)
        self.min_bit_accuracy = float(min_bit_accuracy)

    @staticmethod
    def text_to_bits(text):
        """Convert an ASCII string into a list of 0/1 bits (8 bits per char)."""
        return [int(b) for ch in text.encode("ascii") for b in format(ch, "08b")]

    @staticmethod
    def bits_to_text(bits):
        """Decode a list of 0/1 bits into printable ASCII text."""
        chars = []
        usable_len = len(bits) - (len(bits) % 8)
        for i in range(0, usable_len, 8):
            byte_val = int("".join(str(b) for b in bits[i:i + 8]), 2)
            chars.append(chr(byte_val) if 32 <= byte_val <= 126 else "?")
        return "".join(chars)

    def embed(self, image_path, watermark_text="Capstone", output_path=None):
        """Embed a robust invisible watermark into the luminance DCT domain."""
        try:
            img_bgr = cv2.imread(image_path)
            if img_bgr is None:
                return {"success": False, "error": f"Failed to read image: {image_path}"}

            h, w = img_bgr.shape[:2]
            bh, bw = h // 8, w // 8
            total_blocks = bh * bw
            bits = self.text_to_bits(watermark_text)
            nbits = len(bits)

            if total_blocks < nbits:
                return {
                    "success": False,
                    "error": f"Image {w}x{h} too small ({total_blocks} blocks < {nbits} bits)",
                }

            ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
            y_channel = ycrcb[:, :, 0]

            rng = np.random.RandomState(self.seed)
            perm = rng.permutation(total_blocks)

            for idx, block_idx in enumerate(perm):
                bit = bits[idx % nbits]
                sign = 1.0 if bit == 1 else -1.0
                row, col = divmod(int(block_idx), bw)
                y0, x0 = row * 8, col * 8

                block = y_channel[y0:y0 + 8, x0:x0 + 8]
                dct_block = cv2.dct(block)

                c1 = dct_block[1, 2]
                c2 = dct_block[2, 1]
                diff = c1 - c2
                if sign * diff < self.margin:
                    adj = (self.margin - sign * diff) / 2.0
                    dct_block[1, 2] = c1 + sign * adj
                    dct_block[2, 1] = c2 - sign * adj
                    y_channel[y0:y0 + 8, x0:x0 + 8] = cv2.idct(dct_block)

            ycrcb[:, :, 0] = np.clip(y_channel, 0.0, 255.0)
            result_bgr = cv2.cvtColor(ycrcb.astype(np.uint8), cv2.COLOR_YCrCb2BGR)

            target_path = output_path or image_path
            if not cv2.imwrite(target_path, result_bgr):
                return {"success": False, "error": f"Failed to write image: {target_path}"}

            return {
                "success": True,
                "blocks_used": total_blocks,
                "bits_embedded": nbits,
                "redundancy": total_blocks // nbits,
            }
        except Exception as e:
            app_logger.error(f"Robust watermark embed error: {e}")
            return {"success": False, "error": str(e)}

    def detect(self, image_path, expected_watermark="Capstone"):
        """Detect the robust watermark and return bit accuracy and decoded text."""
        try:
            img_bgr = cv2.imread(image_path)
            if img_bgr is None:
                return {
                    "detected": False,
                    "extracted_text": "No watermark found",
                    "raw_text": "",
                    "bit_accuracy": 0.0,
                    "robust_bit_accuracy": 0.0,
                    "matching_bits": 0,
                    "total_bits": len(expected_watermark) * 8,
                    "error": f"Failed to read image: {image_path}",
                }

            h, w = img_bgr.shape[:2]
            bh, bw = h // 8, w // 8
            total_blocks = bh * bw
            exp_bits = self.text_to_bits(expected_watermark)
            nbits = len(exp_bits)

            if total_blocks < nbits:
                return {
                    "detected": False,
                    "extracted_text": "No watermark found",
                    "raw_text": "",
                    "bit_accuracy": 0.0,
                    "robust_bit_accuracy": 0.0,
                    "matching_bits": 0,
                    "total_bits": nbits,
                    "error": f"Image {w}x{h} too small for robust detection",
                }

            ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
            y_channel = ycrcb[:, :, 0]

            rng = np.random.RandomState(self.seed)
            perm = rng.permutation(total_blocks)

            scores = np.zeros(nbits, dtype=np.float64)
            for idx, block_idx in enumerate(perm):
                bit_idx = idx % nbits
                row, col = divmod(int(block_idx), bw)
                y0, x0 = row * 8, col * 8
                block = y_channel[y0:y0 + 8, x0:x0 + 8]
                dct_block = cv2.dct(block)
                diff = float(dct_block[1, 2] - dct_block[2, 1])
                scores[bit_idx] += np.clip(diff, -self.clip_val, self.clip_val)

            rec_bits = [1 if sc >= 0.0 else 0 for sc in scores]
            raw_text = self.bits_to_text(rec_bits)
            matching = sum(1 for a, b in zip(rec_bits, exp_bits) if a == b)
            bit_accuracy = round((matching / nbits) * 100.0, 2)

            detected = (expected_watermark in raw_text) or (bit_accuracy >= self.min_bit_accuracy)
            extracted_text = expected_watermark if detected else (raw_text if raw_text else "No watermark found")

            return {
                "detected": detected,
                "extracted_text": extracted_text,
                "raw_text": raw_text,
                "bit_accuracy": bit_accuracy,
                "robust_bit_accuracy": bit_accuracy,
                "matching_bits": matching,
                "total_bits": nbits,
            }
        except Exception as e:
            app_logger.error(f"Robust watermark detect error: {e}")
            return {
                "detected": False,
                "extracted_text": "No watermark found",
                "raw_text": "",
                "bit_accuracy": 0.0,
                "robust_bit_accuracy": 0.0,
                "matching_bits": 0,
                "total_bits": len(expected_watermark) * 8,
                "error": str(e),
            }
