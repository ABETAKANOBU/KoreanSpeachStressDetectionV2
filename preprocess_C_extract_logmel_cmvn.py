import os
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import librosa
from tqdm import tqdm


def safe_filename(s: str) -> str:
    return "".join(c if c.isalnum() or c in "._-=" else "_" for c in s)


def extract_logmel(
    wav_path: str,
    sr: int = 16000,
    n_mels: int = 64,
    n_fft: int = 400,
    hop_length: int = 160,
    win_length: int = 400,
) -> np.ndarray:
    """
    Returns: [T, n_mels] float32 log-mel
    """
    y, sr_loaded = librosa.load(wav_path, sr=sr, mono=True)
    # mel power spectrogram
    S = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        n_mels=n_mels,
        power=2.0,
    )
    logS = librosa.power_to_db(S, ref=np.max)  # [n_mels, T]
    feat = logS.T.astype(np.float32)          # [T, n_mels]
    return feat


def compute_global_cmvn(manifest_csv: str, max_rows: int | None, **feat_kwargs):
    df = pd.read_csv(manifest_csv)
    if max_rows is not None:
        df = df.head(max_rows)

    sum_vec = None
    sum_sq_vec = None
    count = 0

    for _, r in tqdm(df.iterrows(), total=len(df), desc="CMVN pass (train)"):
        wav_path = r["seg_wav_path"]
        if not isinstance(wav_path, str) or not wav_path:
            continue
        if not Path(wav_path).exists():
            continue

        feat = extract_logmel(wav_path, **feat_kwargs)  # [T, F]
        if feat.size == 0:
            continue

        if sum_vec is None:
            sum_vec = feat.sum(axis=0)
            sum_sq_vec = (feat ** 2).sum(axis=0)
        else:
            sum_vec += feat.sum(axis=0)
            sum_sq_vec += (feat ** 2).sum(axis=0)
        count += feat.shape[0]

    if count == 0:
        raise RuntimeError("No frames accumulated. Check seg_wav_path and audio files.")

    mean = sum_vec / count
    var = (sum_sq_vec / count) - (mean ** 2)
    var = np.maximum(var, 1e-8)
    std = np.sqrt(var)

    return mean.astype(np.float32), std.astype(np.float32), int(count)


def apply_cmvn_and_save(
    in_manifest_csv: str,
    out_manifest_csv: str,
    feat_dir: str,
    mean: np.ndarray,
    std: np.ndarray,
    max_rows: int | None,
    **feat_kwargs,
):
    df = pd.read_csv(in_manifest_csv)
    if max_rows is not None:
        df = df.head(max_rows)

    feat_dir = Path(feat_dir)
    feat_dir.mkdir(parents=True, exist_ok=True)

    feat_paths = []
    kept = 0

    for _, r in tqdm(df.iterrows(), total=len(df), desc=f"Extract+Norm ({Path(in_manifest_csv).stem})"):
        wav_path = r["seg_wav_path"]
        if not isinstance(wav_path, str) or not wav_path or not Path(wav_path).exists():
            feat_paths.append("")
            continue

        feat = extract_logmel(wav_path, **feat_kwargs)          # [T,F]
        feat = (feat - mean[None, :]) / std[None, :]            # CMVN

        file_id = safe_filename(str(r["file_id"]))
        text_no = safe_filename(str(r["text_no"]))
        speaker_no = safe_filename(str(r["speaker_no"]))
        out_name = f"{file_id}_{text_no}_{speaker_no}.npy"
        out_path = feat_dir / out_name

        np.save(out_path, feat.astype(np.float32))
        feat_paths.append(str(out_path))
        kept += 1

    df["feat_path"] = feat_paths
    df = df[df["feat_path"].astype(bool)].reset_index(drop=True)
    df.to_csv(out_manifest_csv, index=False, encoding="utf-8")

    print(f"[OK] saved feats: {kept}/{len(feat_paths)}")
    print(f"[OK] wrote: {out_manifest_csv}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_manifest", type=str, required=True,
                    help="e.g. data/manifests/train_manifest_with_segs.csv")
    ap.add_argument("--val_manifest", type=str, required=True,
                    help="e.g. data/manifests/val_manifest_with_segs.csv")
    ap.add_argument("--out_dir", type=str, default="data/features")
    ap.add_argument("--max_rows", type=int, default=None, help="debug: limit rows")
    # feature params (paper-like)
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--n_mels", type=int, default=64)
    ap.add_argument("--n_fft", type=int, default=400)
    ap.add_argument("--hop_length", type=int, default=160)
    ap.add_argument("--win_length", type=int, default=400)
    args = ap.parse_args()

    feat_kwargs = dict(
        sr=args.sr,
        n_mels=args.n_mels,
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        win_length=args.win_length,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) CMVN from train
    mean, std, nframes = compute_global_cmvn(args.train_manifest, args.max_rows, **feat_kwargs)
    cmvn_path = out_dir / "cmvn.json"
    with open(cmvn_path, "w", encoding="utf-8") as f:
        json.dump(
            {"nframes": nframes, "mean": mean.tolist(), "std": std.tolist(), "feat_kwargs": feat_kwargs},
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"[OK] CMVN saved: {cmvn_path} (frames={nframes})")

    # 2) extract+normalize train/val
    train_feat_dir = out_dir / "train"
    val_feat_dir = out_dir / "val"

    train_out_manifest = out_dir / "train_manifest_with_feats.csv"
    val_out_manifest = out_dir / "val_manifest_with_feats.csv"

    apply_cmvn_and_save(
        args.train_manifest,
        str(train_out_manifest),
        str(train_feat_dir),
        mean,
        std,
        args.max_rows,
        **feat_kwargs,
    )
    apply_cmvn_and_save(
        args.val_manifest,
        str(val_out_manifest),
        str(val_feat_dir),
        mean,
        std,
        args.max_rows,
        **feat_kwargs,
    )


if __name__ == "__main__":
    main()
