
import numpy as np
import cv2
from skimage.metrics import structural_similarity as _ssim

import argparse
import sys
import time
from pathlib import Path

from m0_task import (PROJECT_ROOT, load_image, to_gray, resize_to_width,
                     run_dir_for, save_outputs, _write_image)


# 添加椒盐噪声
def add_salt_pepper(gray, ratio=0.05, seed=20261102):
    rng =  np.random.default_rng(seed)
    out = gray.copy()
    r = rng.random(gray.shape)
    out[r < ratio/2] = 0   # black point
    out[r > 1 - ratio/2] = 255  # white point
    return out


""" 中值滤波 """
def median_denoise(img, k=5):
    if k < 3 or k % 2 == 0:
        raise ValueError(f"median_denoise:k must be odd and >= 3, got {k}")
    return cv2.medianBlur(img,k)

""" 均值滤波 """
def mean_denoise(img, k=5):
    if k < 1:
        raise ValueError(f"mean_denoise:k must be >= 1, got {k}")
    return cv2.blur(img,(k,k))

""" 高斯滤波 """
def gaussian_denoise(img, sigma=1.5):
    if sigma < 0:   
        raise ValueError(f"gaussian_denoise:sigma must be >= 0,got {sigma}")
    return cv2.GaussianBlur(img,(0,0),sigma)


# 返回像素误差 (dB)
def psnr(a, b):
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch:{a.shape} != {b.shape}")
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    if mse <= 1e-6:
        return float("inf")
    return float(10*np.log10(255.0**2/mse))

# 返回整体结构差异
def ssim(a, b):
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch:{a.shape} != {b.shape}")
    return _ssim(a,b,data_range=255)


# 衡量笔画边缘有没有被滤波糊掉
def edge_keep(img, ref,low=50,high=150,tol=2):
    if img.shape != ref.shape:
        raise ValueError(f"shape mismatch: {img.shape} vs {ref.shape}")

    e_ref = cv2.Canny(ref,low,high) > 0
    e_img = cv2.Canny(img,low,high) > 0
    n_ref = np.count_nonzero(e_ref)
    if n_ref == 0:   # 标准中一个边缘都没有
        return {"edge_recall": 1.0, "edge_precision": 1.0, "edge_f1": 1.0}

    k = np.ones((2*tol+1,2*tol+1),np.uint8)
    band_ref = cv2.dilate(e_ref.astype(np.uint8),k) > 0  # 描粗
    band_img = cv2.dilate(e_img.astype(np.uint8),k) > 0

    recall = np.count_nonzero(e_ref & band_img) / n_ref
    precision = np.count_nonzero(e_img & band_ref) /  max(np.count_nonzero(e_img), 1)

    return {
        "edge_recall": float(recall),        
        "edge_precision": float(precision),  
        "edge_f1": float(2 * recall * precision / max(recall + precision, 1e-6)),
    }

def main(argv=None):
    ap = argparse.ArgumentParser(description="M3: 加椒盐噪声 - 三种滤波 - 对比评分")
    ap.add_argument("image",type=Path)
    ap.add_argument("--version",default="v3")
    ap.add_argument("--width",type=int,default=1200)
    ap.add_argument("--ratio",type=float,default=0.05)
    ap.add_argument("--seed",type=int,default=20261102)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--sigma", type=float, default=1.5)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    origin = load_image(args.image)
    clean = to_gray(origin)
    if clean.shape[1] > args.width:
        clean = resize_to_width(clean, args.width)
        
    noisy = add_salt_pepper(clean,args.ratio,args.seed)
    results = {
        "noisy": noisy,
        "mean": mean_denoise(noisy, args.k),
        "median": median_denoise(noisy, args.k),
        "gaussian": gaussian_denoise(noisy, args.sigma),
    }

    scores = {}
    for name,img in results.items():
        scores[name] = {
            "psnr" : round(float(psnr(clean,img)),3),
            "ssim": round(float(ssim(clean, img)), 4),
            **{k:round(float(v),4) for k,v in edge_keep(img,clean).items()},
        }
    proc_ms = (time.perf_counter() - t0) * 1000.0

    cands = [n for n in results if n != "noisy"]
    best_psnr = max(cands, key=lambda n: scores[n]["psnr"])
    best_f1 = max(cands, key=lambda n: scores[n]["edge_f1"])
    params = {
        "version": args.version,
        "steps": ["load_image", "to_gray", "add_salt_pepper",
                  "mean/gaussian/median", "psnr/ssim/edge_keep"],
        "ratio": args.ratio, "seed": args.seed,
        "k": args.k, "sigma": args.sigma,
        "best_psnr": best_psnr, "best_f1": best_f1,
        "edge_tol": 2, "scores": scores,
    }

    run_dir = run_dir_for(args.version,args.image.stem)
    save_outputs(run_dir,origin,clean,results[best_psnr],params,args.image, proc_ms)
    for name,img in results.items():
        _write_image(run_dir/f"{name}.png",img)
    for name in results:
        s = scores[name]
        print(f"{name:9s} psnr={s['psnr']:7.2f} ssim={s['ssim']:.4f} "
              f"f1={s['edge_f1']:.4f} recall={s['edge_recall']:.4f} "
              f"precision={s['edge_precision']:.4f}")
    print(f"best_by_psnr={best_psnr} best_by_f1={best_f1} -> {run_dir.relative_to(PROJECT_ROOT)}")
    return 0



if __name__ == "__main__":
    sys.exit(main())

