import os
import json
import argparse
from glob import glob
from pathlib import Path

import pandas as pd
from tqdm import tqdm


# === Emotion -> Stress label mapping (EDIT HERE) ===
STRESS_EMOTIONS = {"분노", "공포", "슬픔", "놀라움"}
NON_STRESS_EMOTIONS = {"기쁨", "중립", "없음", "호감", "애정", "좋음", "사랑", "기타", "평온"}

def emotion_to_stress(emotion: str, unknown_policy: str):
    """
    unknown_policy:
      - 'drop': return None for unknown
      - 'nonstress': map unknown to 0
    """
    if emotion in STRESS_EMOTIONS:
        return 1
    if emotion in NON_STRESS_EMOTIONS:
        return 0
    if unknown_policy == "drop":
        return None
    return 0


def build_split_records(split_name: str, split_root: Path, unknown_policy: str):
    """
    Expected structure (based on your screenshots):
      {split_root}/01.원천데이터/*.wav
      {split_root}/02.라벨링데이터/*.json
    """
    wav_dir = split_root / "01.원천데이터"
    lab_dir = split_root / "02.라벨링데이터"

    json_paths = sorted(glob(str(lab_dir / "*.json")))
    if not json_paths:
        raise FileNotFoundError(f"No json found in: {lab_dir}")

    rows = []
    for jp in tqdm(json_paths, desc=f"Reading {split_name} json"):
        with open(jp, "r", encoding="utf-8") as f:
            obj = json.load(f)

        fileinfo = obj.get("File", {})
        file_id = fileinfo.get("FileName")  # e.g., 2_1312G1A4_..._005057
        if not file_id:
            # fallback from filename
            file_id = Path(jp).stem

        wav_path = wav_dir / f"{file_id}.wav"
        if not wav_path.exists():
            # some datasets store wav name slightly different; keep path anyway
            wav_path = wav_dir / (Path(jp).stem + ".wav")

        # Speakers
        spk1 = obj.get("Speaker1", {})
        spk2 = obj.get("Speaker2", {})

        conv = obj.get("Conversation", [])
        for u in conv:
            # Use VerifyEmotionTarget if available; else SpeakerEmotionTarget
            emotion = u.get("VerifyEmotionTarget") or u.get("SpeakerEmotionTarget") or ""
            stress = emotion_to_stress(emotion, unknown_policy)
            if stress is None:
                continue

            speaker_no = u.get("SpeakerNo", "")  # "Speaker1" / "Speaker2"
            speaker_id = ""
            if speaker_no == "Speaker1":
                speaker_id = spk1.get("ID", "")
            elif speaker_no == "Speaker2":
                speaker_id = spk2.get("ID", "")

            try:
                start = float(u.get("StartTime"))
                end = float(u.get("EndTime"))
            except Exception:
                continue

            text = u.get("Text", "")
            text_no = u.get("TextNo", "")

            dur = max(0.0, end - start)

            rows.append({
                "split": split_name,
                "file_id": file_id,
                "wav_path": str(wav_path),
                "json_path": str(jp),
                "text_no": text_no,
                "speaker_no": speaker_no,
                "speaker_id": speaker_id,
                "start": start,
                "end": end,
                "duration": dur,
                "emotion": emotion,
                "stress": stress,
                "text": text,
            })

    df = pd.DataFrame(rows)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", type=str, required=True,
                    help="e.g. /home/user/projects/datasets/134-1.감정이 태깅된 자유대화(성인)/01-1.정식개방데이터")
    ap.add_argument("--unknown_policy", type=str, default="drop", choices=["drop", "nonstress"])
    ap.add_argument("--out_dir", type=str, default="data/manifests")
    args = ap.parse_args()

    root = Path(args.dataset_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_root = root / "Training"
    val_root = root / "Validation"

    train_df = build_split_records("train", train_root, args.unknown_policy)
    val_df = build_split_records("val", val_root, args.unknown_policy)

    # Basic cleanup
    train_df = train_df[train_df["duration"] > 0.05].reset_index(drop=True)
    val_df = val_df[val_df["duration"] > 0.05].reset_index(drop=True)

    train_path = out_dir / "train_manifest.csv"
    val_path = out_dir / "val_manifest.csv"
    train_df.to_csv(train_path, index=False, encoding="utf-8")
    val_df.to_csv(val_path, index=False, encoding="utf-8")

    print(f"[OK] wrote: {train_path}  rows={len(train_df)}")
    print(f"[OK] wrote: {val_path}    rows={len(val_df)}")
    print("Columns:", list(train_df.columns))


if __name__ == "__main__":
    main()
