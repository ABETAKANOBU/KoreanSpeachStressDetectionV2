import os
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from tqdm import tqdm


def to_mono(x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        return x
    # shape: (n_samples, n_channels)
    return x.mean(axis=1)


def resample_audio(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    # polyphase resampling
    g = np.gcd(sr_in, sr_out)
    up = sr_out // g
    down = sr_in // g
    return resample_poly(x, up, down).astype(np.float32)


def safe_filename(s: str) -> str:
    return "".join(c if c.isalnum() or c in "._-=" else "_" for c in s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest_csv", type=str, required=True)  # train_manifest.csv or val_manifest.csv
    ap.add_argument("--out_wav_dir", type=str, required=True)   # data/segments/train
    ap.add_argument("--target_sr", type=int, default=16000)
    ap.add_argument("--min_dur", type=float, default=0.25)
    ap.add_argument("--pad", type=float, default=0.0, help="seconds padding on both sides")
    ap.add_argument("--out_manifest_csv", type=str, required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.manifest_csv)
    out_dir = Path(args.out_wav_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seg_paths = []
    kept = 0

    for i, r in tqdm(df.iterrows(), total=len(df), desc="Slicing"):
        wav_path = Path(r["wav_path"])
        if not wav_path.exists():
            seg_paths.append("")
            continue

        start = float(r["start"]) - args.pad
        end = float(r["end"]) + args.pad
        start = max(0.0, start)
        end = max(start, end)

        # Read full wav (could be big; OK for now; later can optimize with seek)
        x, sr = sf.read(str(wav_path), always_2d=False)
        x = to_mono(np.asarray(x, dtype=np.float32))

        # Convert start/end (sec) -> samples
        s0 = int(round(start * sr))
        s1 = int(round(end * sr))
        s0 = max(0, min(s0, len(x)))
        s1 = max(0, min(s1, len(x)))
        if s1 <= s0:
            seg_paths.append("")
            continue

        seg = x[s0:s1]
        dur = (s1 - s0) / sr
        if dur < args.min_dur:
            seg_paths.append("")
            continue

        seg = resample_audio(seg, sr, args.target_sr)

        file_id = safe_filename(str(r["file_id"]))
        text_no = safe_filename(str(r["text_no"]))
        speaker_no = safe_filename(str(r["speaker_no"]))
        out_name = f"{file_id}_{text_no}_{speaker_no}.wav"
        out_path = out_dir / out_name

        sf.write(str(out_path), seg, args.target_sr, subtype="PCM_16")
        seg_paths.append(str(out_path))
        kept += 1

    df["seg_wav_path"] = seg_paths
    df = df[df["seg_wav_path"].astype(bool)].reset_index(drop=True)
    df.to_csv(args.out_manifest_csv, index=False, encoding="utf-8")

    print(f"[OK] kept segments: {kept}/{len(seg_paths)}")
    print(f"[OK] wrote: {args.out_manifest_csv}")


if __name__ == "__main__":
    main()
