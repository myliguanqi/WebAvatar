#!/usr/bin/env python3
"""Step 01b: Standalone PyTorch Real-ESRGAN x4 Super-Resolution (zero basicsr dependency).
Upscales:
  - Neutral portrait (1024 -> 4096) & Blink/Smile expression refs (1024 -> 2048) for true 4K UV baking
  - All 41 orbit frames (656x608 -> 1312x1216) for crisp individual hair strand 3DGS supervision
"""
import argparse
import glob
import os
import time
import urllib.request
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


REALESRGAN_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"


class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32):
        super().__init__()
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat=num_feat, num_grow_ch=num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


@torch.no_grad()
def run_sr_tiled(model, img_bgr, tile_size=512, tile_pad=32, device="cuda"):
    """Run 4x Real-ESRGAN super-resolution with seamless overlapping tiles in FP16."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    h, w = rgb.shape[:2]
    inp = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    scale = 4
    out = torch.zeros((1, 3, h * scale, w * scale), dtype=torch.float32, device=device)

    tiles_x = (w + tile_size - 1) // tile_size
    tiles_y = (h + tile_size - 1) // tile_size
    for y in range(tiles_y):
        for x in range(tiles_x):
            ofs_x = x * tile_size
            ofs_y = y * tile_size
            in_x0 = max(ofs_x - tile_pad, 0)
            in_x1 = min(ofs_x + tile_size + tile_pad, w)
            in_y0 = max(ofs_y - tile_pad, 0)
            in_y1 = min(ofs_y + tile_size + tile_pad, h)

            patch = inp[:, :, in_y0:in_y1, in_x0:in_x1]
            with torch.amp.autocast("cuda", dtype=torch.float16):
                sr_patch = model(patch).float().clamp(0.0, 1.0)

            out_x0 = ofs_x * scale
            out_x1 = min(ofs_x + tile_size, w) * scale
            out_y0 = ofs_y * scale
            out_y1 = min(ofs_y + tile_size, h) * scale

            crop_x0 = (ofs_x - in_x0) * scale
            crop_x1 = crop_x0 + (out_x1 - out_x0)
            crop_y0 = (ofs_y - in_y0) * scale
            crop_y1 = crop_y0 + (out_y1 - out_y0)
            out[:, :, out_y0:out_y1, out_x0:out_x1] = sr_patch[:, :, crop_y0:crop_y1, crop_x0:crop_x1]

    out_np = (out[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work_dir", default="/content/work")
    parser.add_argument("--subject", default="portrait_neutral")
    parser.add_argument("--neutral_img", default=None)
    parser.add_argument("--closed_img", default=None)
    parser.add_argument("--smile_img", default=None)
    args = parser.parse_args()

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dir = os.path.join(args.work_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, "RealESRGAN_x4plus.pth")
    if not os.path.exists(ckpt_path):
        print(f"=== [01b] DOWNLOADING RealESRGAN_x4plus.pth ===")
        urllib.request.urlretrieve(REALESRGAN_URL, ckpt_path)

    print("=== [01b] LOADING RealESRGAN_x4plus (PURE PYTORCH RRDBNet) ===")
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32).to(device).eval()
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = sd.get("params_ema", sd.get("params", sd))
    model.load_state_dict(sd, strict=True)

    # 1. Super-resolve input portraits (1024 -> 4096 neutral, 2048 closed/smile)
    hd4k_dir = os.path.join(args.work_dir, "hd4k")
    os.makedirs(hd4k_dir, exist_ok=True)
    neutral_src = args.neutral_img or os.path.join(args.work_dir, "input", f"{args.subject}.jpg")
    closed_src = args.closed_img or os.path.join(args.work_dir, "expr_refs", "portrait_eyes_closed.jpg")
    smile_src = args.smile_img or os.path.join(args.work_dir, "expr_refs", "portrait_smile_open.jpg")

    for name, src, target_max in [
        ("portrait_neutral_4k.png", neutral_src, 4096),
        ("portrait_eyes_closed_2k.png", closed_src, 2048),
        ("portrait_smile_open_2k.png", smile_src, 2048),
    ]:
        if not src or not os.path.exists(src):
            continue
        im = cv2.imread(src)
        h, w = im.shape[:2]
        if max(h, w) >= target_max:
            out_im = im
        else:
            sr4 = run_sr_tiled(model, im, tile_size=512, tile_pad=32, device=device)
            # Blend 88% RealESRGAN + 12% Lanczos for natural organic skin micro-texture without plastic smoothing
            lanc4 = cv2.resize(im, (sr4.shape[1], sr4.shape[0]), interpolation=cv2.INTER_LANCZOS4)
            blended = cv2.addWeighted(sr4, 0.88, lanc4, 0.12, 0.0)
            if max(blended.shape[:2]) > target_max:
                sc = target_max / float(max(blended.shape[:2]))
                out_im = cv2.resize(blended, (int(round(blended.shape[1] * sc)), int(round(blended.shape[0] * sc))), interpolation=cv2.INTER_AREA)
            else:
                out_im = blended
        out_path = os.path.join(hd4k_dir, name)
        cv2.imwrite(out_path, out_im)
        print(f"  Saved {out_path} ({out_im.shape[1]}x{out_im.shape[0]})")

    # 2. Super-resolve all 41 orbit frames (656x608 -> 1312x1216 crisp 2x hair strands)
    subj_dir = os.path.join(args.work_dir, "outputs", args.subject)
    orbit_in = os.path.join(subj_dir, "orbit")
    orbit_out = os.path.join(subj_dir, "orbit_2x")
    os.makedirs(os.path.join(orbit_out, "images_segmented"), exist_ok=True)
    os.makedirs(os.path.join(orbit_out, "masks"), exist_ok=True)

    img_paths = sorted(glob.glob(os.path.join(orbit_in, "images_segmented", "*.jpg")))
    if not img_paths:
        img_paths = sorted(glob.glob(os.path.join(orbit_in, "images_segmented", "*.png")))
    mask_paths = sorted(glob.glob(os.path.join(orbit_in, "masks", "*.png")))
    print(f"=== [01b] SUPER-RESOLVING {len(img_paths)} ORBIT FRAMES (2x HD HAIR) ===")

    for i, (ip, mp) in enumerate(zip(img_paths, mask_paths)):
        im = cv2.imread(ip)
        mk = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        h, w = im.shape[:2]
        if max(h, w) >= 1800:
            # Already native 2K/4K real photo: preserve original optical detail without 4x SR blowup!
            sc = min(1.0, 2048.0 / float(max(h, w)))
            w2, h2 = int(round(w * sc)), int(round(h * sc))
            sr2 = im if sc >= 0.999 else cv2.resize(im, (w2, h2), interpolation=cv2.INTER_AREA)
            mk2 = mk if sc >= 0.999 else cv2.resize(mk, (w2, h2), interpolation=cv2.INTER_LINEAR)
        else:
            w2, h2 = w * 2, h * 2
            sr4 = run_sr_tiled(model, im, tile_size=512, tile_pad=24, device=device)
            sr2 = cv2.resize(sr4, (w2, h2), interpolation=cv2.INTER_AREA)
            mk2 = cv2.resize(mk, (w2, h2), interpolation=cv2.INTER_LINEAR)
            mk2 = cv2.GaussianBlur(mk2, (3, 3), 0.7)
        bg_mask = mk2 < 8
        sr2[bg_mask] = 255
        out_ip = os.path.join(orbit_out, "images_segmented", os.path.splitext(os.path.basename(ip))[0] + ".jpg")
        out_mp = os.path.join(orbit_out, "masks", os.path.basename(mp))
        cv2.imwrite(out_ip, sr2, [cv2.IMWRITE_JPEG_QUALITY, 96])
        cv2.imwrite(out_mp, mk2)
        if (i + 1) % 10 == 0 or (i + 1) == len(img_paths):
            print(f"  Orbit HD {i + 1}/{len(img_paths)} -> {w2}x{h2} ({time.time() - t0:.1f}s)")

    print(f"=== [01b] SUPER-RESOLUTION COMPLETE IN {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
