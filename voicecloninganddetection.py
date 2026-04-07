# ==========================================
# MAIN NOTEBOOK / SCRIPT PIPELINE
# PUBLIC-SAFE VERSION
# SAFE TIMIT -> RANDOM-VOICE CLONING WITH MIXED TEXT
# -> WER -> FAKE AUDIO DETECTION
# ==========================================

import os
import sys
import json
import subprocess
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ["COQUI_TOS_AGREED"] = "1"


# ------------------------------------------
# LOAD PRIVATE LOCAL PATHS
# ------------------------------------------
def load_local_paths():
    """
    Always load local_paths.json from the SAME folder as this script.
    """
    script_dir = Path(__file__).resolve().parent
    config_path = script_dir / "local_paths.json"

    print("Looking for config at:", config_path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Missing private config file at:\n{config_path}\n\n"
            "Make sure local_paths.json is in the SAME folder as main_pipeline.py"
        )

    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)

    required_keys = [
        "PY311_EXECUTABLE",
        "PROJECT_ROOT",
        "TRAIN_ROOT",
        "TEST_ROOT",
        "WHISPER_PATH"
    ]

    missing_keys = [key for key in required_keys if key not in config]
    if missing_keys:
        raise KeyError(
            f"Missing keys in local_paths.json: {missing_keys}"
        )

    return config


# ------------------------------------------
# REAL PATHS LOADED PRIVATELY
# ------------------------------------------
LOCAL_PATHS = load_local_paths()

PY311_EXECUTABLE = LOCAL_PATHS["PY311_EXECUTABLE"]
PROJECT_ROOT = Path(LOCAL_PATHS["PROJECT_ROOT"])
TRAIN_ROOT = Path(LOCAL_PATHS["TRAIN_ROOT"])
TEST_ROOT = Path(LOCAL_PATHS["TEST_ROOT"])
WHISPER_PATH = Path(LOCAL_PATHS["WHISPER_PATH"])

SCRIPT_DIR = Path(__file__).resolve().parent
VOICE_SCRIPT_PATH = SCRIPT_DIR / "sampled_timit_vc_pipeline_py311.py"

RUN_VOICE_CLONING_AND_EVAL = True
RUN_FAKE_AUDIO_DETECTION = True

PIPELINE_WORK_DIR = PROJECT_ROOT / "sampled_pipeline_vc_fad_work"
PIPELINE_WORK_DIR.mkdir(parents=True, exist_ok=True)

VC_OUTPUT_JSON = PIPELINE_WORK_DIR / "vc_sample_manifest.json"


# ------------------------------------------
# SAFE LABELS FOR MASKING OUTPUT
# ------------------------------------------
SAFE_PATH_LABELS = {
    str(PY311_EXECUTABLE): "[PY311_EXECUTABLE]",
    str(PROJECT_ROOT): "[PROJECT_ROOT]",
    str(TRAIN_ROOT): "[TRAIN_ROOT]",
    str(TEST_ROOT): "[TEST_ROOT]",
    str(WHISPER_PATH): "[WHISPER_PATH]",
    str(SCRIPT_DIR): "[SCRIPT_DIR]",
    str(VOICE_SCRIPT_PATH): "[VOICE_SCRIPT_PATH]",
    str(PIPELINE_WORK_DIR): "[PIPELINE_WORK_DIR]",
    str(VC_OUTPUT_JSON): "[VC_OUTPUT_JSON]"
}


def mask_text(text):
    if text is None:
        return ""

    masked = str(text)

    for real_path in sorted(SAFE_PATH_LABELS.keys(), key=len, reverse=True):
        masked = masked.replace(real_path, SAFE_PATH_LABELS[real_path])

    return masked


def safe_print(*args, sep=" ", end="\n"):
    combined = sep.join(str(arg) for arg in args)
    print(mask_text(combined), end=end)


def safe_raise_file_not_found(message):
    raise FileNotFoundError(mask_text(message))


def safe_raise_runtime_error(message):
    raise RuntimeError(mask_text(message))


# ------------------------------------------
# CREATE PY311 VOICE CLONING + WER EVAL SCRIPT
# ------------------------------------------
def create_voice_script():
    code = r'''
import os
os.environ["MPLBACKEND"] = "Agg"
os.environ["COQUI_TOS_AGREED"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"

import re
import json
import random
import signal
import subprocess
import importlib
from pathlib import Path
from collections import defaultdict
from contextlib import contextmanager

import numpy as np
import librosa
from tqdm import tqdm

import torch
from sklearn.model_selection import GroupShuffleSplit


# =========================================================
# LOAD PRIVATE LOCAL PATHS
# =========================================================
def load_local_paths():
    script_dir = Path(__file__).resolve().parent
    config_path = script_dir / "local_paths.json"

    print("Looking for config at:", config_path, flush=True)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Missing private config file: {config_path}"
        )

    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)

    required_keys = [
        "PROJECT_ROOT",
        "TRAIN_ROOT",
        "TEST_ROOT",
        "WHISPER_PATH"
    ]

    missing_keys = [key for key in required_keys if key not in config]
    if missing_keys:
        raise KeyError(
            f"Missing keys in local_paths.json: {missing_keys}"
        )

    return config


LOCAL_PATHS = load_local_paths()

PROJECT_ROOT = Path(LOCAL_PATHS["PROJECT_ROOT"])
TRAIN_ROOT = Path(LOCAL_PATHS["TRAIN_ROOT"])
TEST_ROOT = Path(LOCAL_PATHS["TEST_ROOT"])
WHISPER_PATH = Path(LOCAL_PATHS["WHISPER_PATH"])


# =========================================================
# XTTS SAFE GLOBALS
# =========================================================
def register_xtts_safe_globals():
    safe_specs = [
        ("TTS.tts.configs.xtts_config", "XttsConfig"),
        ("TTS.tts.models.xtts", "XttsAudioConfig"),
        ("TTS.tts.models.xtts", "XttsArgs"),
        ("TTS.config.shared_configs", "BaseDatasetConfig"),
        ("TTS.config.shared_configs", "BaseAudioConfig"),
        ("TTS.tts.configs.shared_configs", "CharactersConfig"),
        ("coqpit", "Coqpit"),
    ]

    safe_classes = []

    for module_name, class_name in safe_specs:
        try:
            mod = importlib.import_module(module_name)
            cls = getattr(mod, class_name, None)
            if cls is not None:
                safe_classes.append(cls)
        except Exception as exc:
            print(f"Could not import {module_name}.{class_name}: {exc}", flush=True)

    if safe_classes:
        try:
            torch.serialization.add_safe_globals(safe_classes)
            print(f"Registered {len(safe_classes)} safe globals for torch.load.", flush=True)
        except AttributeError:
            pass


register_xtts_safe_globals()

import whisper
from whisper import ModelDimensions, Whisper
from TTS.api import TTS


# =========================================================
# CONFIG
# =========================================================
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

WORK_DIR = PROJECT_ROOT / "sampled_pipeline_vc_fad_work"
WORK_DIR.mkdir(parents=True, exist_ok=True)

CACHE_DIR = WORK_DIR / "cache_16k"
VC_GEN_DIR = WORK_DIR / "vc_generated"
MANIFEST_JSON = WORK_DIR / "vc_sample_manifest.json"

CACHE_DIR.mkdir(parents=True, exist_ok=True)
VC_GEN_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_SOURCE_SAMPLE_SIZE = 150
VAL_SOURCE_SAMPLE_SIZE = 40
TEST_SOURCE_SAMPLE_SIZE = 40
TARGET_POOL_SAMPLE_SIZE = 250

USE_MIXED_SYNTHESIS_TEXT = True
TEXT_DONOR_WITHIN_SAME_SPLIT = True

XTTS_TIMEOUT_SECONDS = 90
WHISPER_TIMEOUT_SECONDS = 60


# =========================================================
# TIMEOUT HELPER
# =========================================================
class TimeoutException(Exception):
    pass


def _timeout_handler(signum, frame):
    raise TimeoutException("Operation timed out.")


@contextmanager
def time_limit(seconds):
    if os.name == "nt":
        yield
        return

    old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)


# =========================================================
# HELPERS
# =========================================================
def clean_text(text):
    if text is None:
        return ""
    return " ".join(str(text).strip().split())


def normalize_text(text):
    text = clean_text(text).lower()
    text = re.sub(r"[^a-z0-9 ]", "", text)
    return " ".join(text.split())


def compute_wer(reference, hypothesis):
    ref = normalize_text(reference).split()
    hyp = normalize_text(hypothesis).split()

    dp = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]

    for i in range(len(ref) + 1):
        dp[i][0] = i
    for j in range(len(hyp) + 1):
        dp[0][j] = j

    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost
            )

    return dp[-1][-1] / max(1, len(ref))


def convert_to_standard_wav(input_path, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    result = subprocess.run(
        ["ffmpeg", "-y", "-i", str(input_path), "-ac", "1", "-ar", "16000", str(output_path)],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT
    )

    if result.returncode != 0:
        print(result.stdout, flush=True)
        raise RuntimeError(f"ffmpeg failed for {input_path}")


def parse_timit_text(txt_path):
    raw = txt_path.read_text(encoding="utf-8", errors="ignore").strip()
    raw = clean_text(raw)
    parts = raw.split()

    if len(parts) >= 3 and parts[0].isdigit() and parts[1].isdigit():
        return clean_text(" ".join(parts[2:]))

    return raw


def is_usable_audio(path_obj):
    try:
        path_obj = Path(path_obj)
        return path_obj.exists() and path_obj.is_file() and path_obj.stat().st_size > 0
    except Exception:
        return False


def transcribe_audio(whisper_model, audio_path):
    with time_limit(WHISPER_TIMEOUT_SECONDS):
        result = whisper_model.transcribe(str(audio_path), fp16=False, language="en")
    return clean_text(result.get("text", ""))


# =========================================================
# LOAD TIMIT RECORDS
# =========================================================
def load_timit_records(root, split_name):
    records = []

    for txt_path in sorted(root.rglob("*.TXT")):
        wav_path = txt_path.with_suffix(".WAV")
        if not wav_path.exists():
            wav_path = txt_path.with_suffix(".wav")
        if not wav_path.exists():
            continue

        try:
            transcript = parse_timit_text(txt_path)
        except Exception as exc:
            print(f"Skipping transcript parse failure for {txt_path}: {exc}", flush=True)
            continue

        if len(transcript) < 2:
            continue

        speaker = wav_path.parent.name
        dialect = wav_path.parent.parent.name
        utt_id = wav_path.stem
        sample_id = f"{split_name}_{dialect}_{speaker}_{utt_id}"

        records.append({
            "split": split_name,
            "dialect": dialect,
            "speaker": speaker,
            "utt_id": utt_id,
            "sample_id": sample_id,
            "wav_path": str(wav_path),
            "txt_path": str(txt_path),
            "transcript": transcript
        })

    return records


# =========================================================
# CACHE TO 16 kHz WAV
# =========================================================
def cache_record_audio(record):
    input_path = Path(record["wav_path"])
    out_path = CACHE_DIR / record["split"] / record["dialect"] / record["speaker"] / f"{record['utt_id']}_16k.wav"

    if not out_path.exists():
        convert_to_standard_wav(input_path, out_path)

    new_record = dict(record)
    new_record["cached_wav_path"] = str(out_path)
    return new_record


# =========================================================
# SPLIT HELPERS
# =========================================================
def group_train_val_split(records, test_size, seed):
    groups = np.array([r["speaker"] for r in records])
    idx = np.arange(len(records))

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=seed
    )

    train_idx, val_idx = next(splitter.split(idx, groups=groups))

    train_split = [records[i] for i in train_idx]
    val_split = [records[i] for i in val_idx]

    return train_split, val_split


def sample_records(records, n, seed):
    if len(records) <= n:
        return list(records)

    rng = random.Random(seed)
    return rng.sample(records, n)


def build_target_pool(records, max_records, seed):
    sampled = sample_records(records, max_records, seed)
    speaker_to_records = defaultdict(list)

    for rec in sampled:
        speaker_to_records[rec["speaker"]].append(rec)

    return speaker_to_records


def pick_target_reference(speaker_to_records, exclude_speaker, rng):
    candidates = [speaker for speaker in speaker_to_records.keys() if speaker != exclude_speaker]
    if not candidates:
        raise ValueError("No target speaker available after excluding source speaker.")

    target_speaker = rng.choice(candidates)
    target_record = rng.choice(speaker_to_records[target_speaker])

    return target_speaker, target_record["cached_wav_path"]


def pick_text_donor(source_record, donor_pool, rng):
    candidates = [r for r in donor_pool if r["sample_id"] != source_record["sample_id"]]
    if not candidates:
        return source_record
    return rng.choice(candidates)


# =========================================================
# GENERATE CLONES + WER EVALUATION
# =========================================================
def generate_clones_for_split(
    source_records,
    split_name,
    speaker_to_records,
    whisper_model,
    xtts_model,
    rng,
    text_donor_pool
):
    successful_pairs = []
    wer_scores = []
    success = 0
    failed = 0

    progress_bar = tqdm(source_records, desc=f"Generating clones for {split_name}")

    for idx, rec in enumerate(progress_bar, start=1):
        try:
            source_speaker = rec["speaker"]

            target_speaker, target_ref_wav = pick_target_reference(
                speaker_to_records=speaker_to_records,
                exclude_speaker=source_speaker,
                rng=rng
            )

            if USE_MIXED_SYNTHESIS_TEXT:
                donor_rec = pick_text_donor(rec, text_donor_pool, rng)
                synth_text = donor_rec["transcript"]
                donor_sample_id = donor_rec["sample_id"]
                donor_speaker = donor_rec["speaker"]
            else:
                donor_rec = rec
                synth_text = rec["transcript"]
                donor_sample_id = rec["sample_id"]
                donor_speaker = rec["speaker"]

            out_dir = VC_GEN_DIR / split_name / rec["dialect"] / target_speaker
            out_dir.mkdir(parents=True, exist_ok=True)

            safe_name = f"{rec['sample_id']}_TEXTFROM_{donor_sample_id}_VOICE_{target_speaker}"
            clone_path = out_dir / f"{safe_name}.wav"
            clone_16k_path = out_dir / f"{safe_name}_16k.wav"

            progress_bar.set_postfix_str(
                f"item={idx}/{len(source_records)} src={rec['speaker']} tgt={target_speaker}"
            )

            if not clone_path.exists():
                with time_limit(XTTS_TIMEOUT_SECONDS):
                    xtts_model.tts_to_file(
                        text=synth_text,
                        speaker_wav=str(target_ref_wav),
                        language="en",
                        file_path=str(clone_path)
                    )

            if not is_usable_audio(clone_path):
                raise RuntimeError(f"Clone file missing or empty: {clone_path}")

            if not clone_16k_path.exists():
                convert_to_standard_wav(clone_path, clone_16k_path)

            if not is_usable_audio(clone_16k_path):
                raise RuntimeError(f"16k clone file missing or empty: {clone_16k_path}")

            generated_text = transcribe_audio(whisper_model, clone_16k_path)
            this_wer = compute_wer(synth_text, generated_text)
            wer_scores.append(this_wer)

            successful_pairs.append({
                "origin_split": split_name,
                "dialect": rec["dialect"],
                "source_speaker": source_speaker,
                "target_speaker": target_speaker,
                "text_donor_speaker": donor_speaker,
                "utt_id": rec["utt_id"],
                "sample_id": rec["sample_id"],
                "text_donor_sample_id": donor_sample_id,
                "real_audio_path": rec["cached_wav_path"],
                "fake_audio_path": str(clone_16k_path),
                "source_transcript": rec["transcript"],
                "synthesis_transcript": synth_text,
                "generated_transcript": generated_text,
                "wer": float(this_wer)
            })
            success += 1

        except TimeoutException as exc:
            failed += 1
            print(f"[TIMEOUT] {split_name} | {rec['sample_id']} | {exc}", flush=True)

        except Exception as exc:
            failed += 1
            print(f"[FAILED] {split_name} | {rec['sample_id']} | {exc}", flush=True)

    metrics = {
        "attempted": len(source_records),
        "success": success,
        "failed": failed,
        "mean_wer": float(np.mean(wer_scores)) if wer_scores else None,
        "median_wer": float(np.median(wer_scores)) if wer_scores else None,
        "std_wer": float(np.std(wer_scores)) if wer_scores else None
    }

    return successful_pairs, metrics


# =========================================================
# MAIN
# =========================================================
def main():
    print("=" * 60, flush=True)
    print("STEP 1: LOADING TIMIT DATA", flush=True)
    print("=" * 60, flush=True)

    train_all = load_timit_records(TRAIN_ROOT, "train")
    test_all = load_timit_records(TEST_ROOT, "test")

    print("Total TRAIN records found:", len(train_all), flush=True)
    print("Total TEST records found :", len(test_all), flush=True)

    if not train_all:
        raise ValueError("No TRAIN TIMIT records found.")
    if not test_all:
        raise ValueError("No TEST TIMIT records found.")

    train_split, val_split = group_train_val_split(
        records=train_all,
        test_size=0.20,
        seed=RANDOM_SEED
    )

    print("Internal train size:", len(train_split), flush=True)
    print("Internal val size  :", len(val_split), flush=True)
    print("Official test size :", len(test_all), flush=True)
    print("Unique train speakers:", len(set(r["speaker"] for r in train_split)), flush=True)
    print("Unique val speakers  :", len(set(r["speaker"] for r in val_split)), flush=True)
    print("Unique test speakers :", len(set(r["speaker"] for r in test_all)), flush=True)

    print("\\n" + "=" * 60, flush=True)
    print("STEP 1A: CACHING AUDIO TO 16k WAV", flush=True)
    print("=" * 60, flush=True)

    train_split = [cache_record_audio(r) for r in tqdm(train_split, desc="Caching train audio")]
    val_split = [cache_record_audio(r) for r in tqdm(val_split, desc="Caching val audio")]
    test_all = [cache_record_audio(r) for r in tqdm(test_all, desc="Caching test audio")]

    print("\\n" + "=" * 60, flush=True)
    print("STEP 1B: SAMPLING RECORDS", flush=True)
    print("=" * 60, flush=True)

    train_source_records = sample_records(train_split, TRAIN_SOURCE_SAMPLE_SIZE, RANDOM_SEED + 1)
    val_source_records = sample_records(val_split, VAL_SOURCE_SAMPLE_SIZE, RANDOM_SEED + 2)
    test_source_records = sample_records(test_all, TEST_SOURCE_SAMPLE_SIZE, RANDOM_SEED + 3)

    target_pool_records = sample_records(train_split, TARGET_POOL_SAMPLE_SIZE, RANDOM_SEED + 4)
    speaker_to_records = build_target_pool(target_pool_records, TARGET_POOL_SAMPLE_SIZE, RANDOM_SEED + 5)

    if TEXT_DONOR_WITHIN_SAME_SPLIT:
        train_text_pool = train_source_records
        val_text_pool = val_source_records
        test_text_pool = test_source_records
    else:
        pooled_text_pool = train_source_records + val_source_records + test_source_records
        train_text_pool = pooled_text_pool
        val_text_pool = pooled_text_pool
        test_text_pool = pooled_text_pool

    print("Sampled train source records:", len(train_source_records), flush=True)
    print("Sampled val source records  :", len(val_source_records), flush=True)
    print("Sampled test source records :", len(test_source_records), flush=True)
    print("Target pool speakers        :", len(speaker_to_records), flush=True)

    print("\\n" + "=" * 60, flush=True)
    print("STEP 1C: LOADING WHISPER", flush=True)
    print("=" * 60, flush=True)

    if not WHISPER_PATH.exists():
        raise FileNotFoundError(f"Whisper checkpoint not found at {WHISPER_PATH}")

    checkpoint = torch.load(str(WHISPER_PATH), map_location="cpu", weights_only=False)
    dims = ModelDimensions(**checkpoint["dims"])
    whisper_model = Whisper(dims)
    whisper_model.load_state_dict(checkpoint["model_state_dict"])
    whisper_model.eval()

    print("Whisper loaded successfully.", flush=True)

    print("\\n" + "=" * 60, flush=True)
    print("STEP 1D: LOADING XTTS", flush=True)
    print("=" * 60, flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device, flush=True)

    try:
        import torchcodec
        print("torchcodec imported successfully.", flush=True)
    except Exception as exc:
        raise ImportError(f"torchcodec is missing in this environment: {exc}")

    xtts_model = TTS("tts_models/multilingual/multi-dataset/xtts_v2")

    if device == "cuda":
        try:
            xtts_model = xtts_model.to(device)
            print("XTTS moved to CUDA.", flush=True)
        except Exception as exc:
            print(f"Could not move XTTS to CUDA, using CPU instead: {exc}", flush=True)
    else:
        print("XTTS running on CPU.", flush=True)

    rng = random.Random(RANDOM_SEED + 100)

    print("\\n" + "=" * 60, flush=True)
    print("STEP 2: VOICE CLONING + WER EVALUATION", flush=True)
    print("=" * 60, flush=True)

    train_pairs, train_metrics = generate_clones_for_split(
        source_records=train_source_records,
        split_name="train",
        speaker_to_records=speaker_to_records,
        whisper_model=whisper_model,
        xtts_model=xtts_model,
        rng=rng,
        text_donor_pool=train_text_pool
    )

    val_pairs, val_metrics = generate_clones_for_split(
        source_records=val_source_records,
        split_name="val",
        speaker_to_records=speaker_to_records,
        whisper_model=whisper_model,
        xtts_model=xtts_model,
        rng=rng,
        text_donor_pool=val_text_pool
    )

    test_pairs, test_metrics = generate_clones_for_split(
        source_records=test_source_records,
        split_name="test",
        speaker_to_records=speaker_to_records,
        whisper_model=whisper_model,
        xtts_model=xtts_model,
        rng=rng,
        text_donor_pool=test_text_pool
    )

    print("\\n" + "=" * 60, flush=True)
    print("VOICE CLONING WER RESULTS", flush=True)
    print("=" * 60, flush=True)
    print("TRAIN METRICS", flush=True)
    print(json.dumps(train_metrics, indent=2), flush=True)
    print("VAL METRICS", flush=True)
    print(json.dumps(val_metrics, indent=2), flush=True)
    print("TEST METRICS", flush=True)
    print(json.dumps(test_metrics, indent=2), flush=True)

    print("\\nSuccessful clone counts", flush=True)
    print("train:", len(train_pairs), flush=True)
    print("val  :", len(val_pairs), flush=True)
    print("test :", len(test_pairs), flush=True)
    print("total:", len(train_pairs) + len(val_pairs) + len(test_pairs), flush=True)

    manifest = {
        "config": {
            "random_seed": RANDOM_SEED,
            "train_root": str(TRAIN_ROOT),
            "test_root": str(TEST_ROOT),
            "whisper_path": str(WHISPER_PATH),
            "train_source_sample_size": TRAIN_SOURCE_SAMPLE_SIZE,
            "val_source_sample_size": VAL_SOURCE_SAMPLE_SIZE,
            "test_source_sample_size": TEST_SOURCE_SAMPLE_SIZE,
            "target_pool_sample_size": TARGET_POOL_SAMPLE_SIZE,
            "use_mixed_synthesis_text": USE_MIXED_SYNTHESIS_TEXT,
            "text_donor_within_same_split": TEXT_DONOR_WITHIN_SAME_SPLIT,
            "xtts_timeout_seconds": XTTS_TIMEOUT_SECONDS,
            "whisper_timeout_seconds": WHISPER_TIMEOUT_SECONDS
        },
        "voice_cloning_metrics": {
            "train": train_metrics,
            "val": val_metrics,
            "test": test_metrics
        },
        "successful_pairs": {
            "train": train_pairs,
            "val": val_pairs,
            "test": test_pairs
        }
    }

    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Saved VC sample manifest to:", MANIFEST_JSON, flush=True)


if __name__ == "__main__":
    main()
'''
    VOICE_SCRIPT_PATH.write_text(code, encoding="utf-8")
    safe_print("Created:", VOICE_SCRIPT_PATH)


# ------------------------------------------
# RUN VOICE CLONING + WER EVAL
# ------------------------------------------
def run_voice_cloning_and_eval():
    safe_print("\n==============================")
    safe_print("RUNNING VOICE CLONING + WER EVALUATION")
    safe_print("==============================\n")

    if not Path(PY311_EXECUTABLE).exists():
        safe_raise_file_not_found(
            f"Python 3.11 executable not found: {PY311_EXECUTABLE}"
        )

    check_cmd = [PY311_EXECUTABLE, "-c", "import torchcodec; print('torchcodec ok')"]
    check_result = subprocess.run(check_cmd, text=True, capture_output=True)

    safe_print(check_result.stdout.strip())

    if check_result.returncode != 0:
        safe_print(check_result.stderr)
        safe_raise_runtime_error(
            "torchcodec is not available in vc_clone_py311 environment."
        )

    create_voice_script()

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["COQUI_TOS_AGREED"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    child_script_dir = VOICE_SCRIPT_PATH.resolve().parent

    process = subprocess.Popen(
        [PY311_EXECUTABLE, str(VOICE_SCRIPT_PATH)],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
        universal_newlines=True,
        cwd=str(child_script_dir)
    )

    try:
        for line in iter(process.stdout.readline, ""):
            if not line:
                break
            safe_print(line, end="")
    finally:
        if process.stdout:
            process.stdout.close()

    process.wait()

    if process.returncode != 0:
        safe_raise_runtime_error(
            f"Voice cloning + evaluation subprocess failed with return code {process.returncode}.\n"
            "See output above for details."
        )

    if not VC_OUTPUT_JSON.exists():
        safe_raise_file_not_found(
            f"Expected VC manifest not found: {VC_OUTPUT_JSON}"
        )


# ------------------------------------------
# STEP 3: FAKE AUDIO DETECTION
# ------------------------------------------
def run_fake_audio_detection_from_generated_clones():
    safe_print("\n==============================")
    safe_print("RUNNING FAKE AUDIO DETECTION")
    safe_print("==============================\n")

    import random
    import numpy as np
    import librosa

    from pathlib import Path
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import f1_score, classification_report, accuracy_score
    from sklearn.preprocessing import StandardScaler

    if not VC_OUTPUT_JSON.exists():
        safe_raise_file_not_found(
            f"VC manifest missing: {VC_OUTPUT_JSON}"
        )

    manifest = json.loads(VC_OUTPUT_JSON.read_text(encoding="utf-8"))
    pair_buckets = manifest["successful_pairs"]

    fad_pairs = {
        "train": pair_buckets.get("train", []),
        "val": pair_buckets.get("val", []),
        "test": pair_buckets.get("test", [])
    }

    safe_print("Successful clone pair counts")
    safe_print("train:", len(fad_pairs["train"]))
    safe_print("val  :", len(fad_pairs["val"]))
    safe_print("test :", len(fad_pairs["test"]))
    safe_print("total:", len(fad_pairs["train"]) + len(fad_pairs["val"]) + len(fad_pairs["test"]))

    if sum(len(v) for v in fad_pairs.values()) == 0:
        safe_print("\nFAD skipped because zero usable clone pairs were available.")
        return

    def extract_features(file_path):
        signal, sr = librosa.load(str(file_path), sr=16000, mono=True)
        signal, _ = librosa.effects.trim(signal)

        if len(signal) == 0:
            raise ValueError(f"Empty signal after trimming: {file_path}")

        max_abs = np.max(np.abs(signal))
        if max_abs > 0:
            signal = signal / max_abs

        target_len = 48000
        if len(signal) < target_len:
            signal = np.pad(signal, (0, target_len - len(signal)), mode="constant")
        else:
            start = (len(signal) - target_len) // 2
            signal = signal[start:start + target_len]

        zcr = np.mean(librosa.feature.zero_crossing_rate(y=signal))
        rms = np.mean(librosa.feature.rms(y=signal))
        centroid = np.mean(librosa.feature.spectral_centroid(y=signal, sr=sr))
        bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=signal, sr=sr))
        rolloff = np.mean(librosa.feature.spectral_rolloff(y=signal, sr=sr))

        mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=13)
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)

        return np.hstack([
            zcr, rms, centroid, bandwidth, rolloff, mfcc_mean, mfcc_std
        ]).astype(np.float32)

    def build_xy(pair_records, split_name, shuffle_seed):
        real_paths = []
        fake_paths = []

        for rec in pair_records:
            real_path = Path(rec["real_audio_path"])
            fake_path = Path(rec["fake_audio_path"])

            if real_path.exists() and real_path.stat().st_size > 0:
                real_paths.append(str(real_path))
            else:
                safe_print(f"Skipping missing real file in {split_name}: {real_path}")

            if fake_path.exists() and fake_path.stat().st_size > 0:
                fake_paths.append(str(fake_path))
            else:
                safe_print(f"Skipping missing fake file in {split_name}: {fake_path}")

        real_paths = list(dict.fromkeys(real_paths))
        fake_paths = list(dict.fromkeys(fake_paths))

        rng = random.Random(shuffle_seed)
        rng.shuffle(real_paths)
        rng.shuffle(fake_paths)

        X = []
        y = []

        for path_str in real_paths:
            try:
                X.append(extract_features(path_str))
                y.append(1)
            except Exception as exc:
                safe_print(f"Failed real feature extraction for {path_str}: {exc}")

        for path_str in fake_paths:
            try:
                X.append(extract_features(path_str))
                y.append(0)
            except Exception as exc:
                safe_print(f"Failed fake feature extraction for {path_str}: {exc}")

        X = np.array(X)
        y = np.array(y)

        if len(X) > 0:
            perm = np.random.RandomState(shuffle_seed).permutation(len(X))
            X = X[perm]
            y = y[perm]

        return X, y

    X_train, y_train = build_xy(fad_pairs["train"], "train", 101)
    X_val, y_val = build_xy(fad_pairs["val"], "val", 202)
    X_test, y_test = build_xy(fad_pairs["test"], "test", 303)

    if len(X_train) == 0:
        safe_print("\nFAD skipped because training split was empty after feature extraction.")
        return

    safe_print("\nFeature matrix shapes")
    safe_print("Train:", X_train.shape, y_train.shape)
    safe_print("Val  :", X_val.shape, y_val.shape)
    safe_print("Test :", X_test.shape, y_test.shape)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val) if len(X_val) > 0 else None
    X_test_scaled = scaler.transform(X_test) if len(X_test) > 0 else None

    model = RandomForestClassifier(
        n_estimators=400,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
        min_samples_leaf=2
    )
    model.fit(X_train_scaled, y_train)

    safe_print("\n==========================================")
    safe_print("FAKE AUDIO DETECTION RESULTS")
    safe_print("==========================================")

    if X_val_scaled is not None and len(X_val_scaled) > 0:
        y_val_pred = model.predict(X_val_scaled)
        val_f1 = f1_score(y_val, y_val_pred, pos_label=1)
        val_acc = accuracy_score(y_val, y_val_pred)

        safe_print("\nVALIDATION")
        safe_print("F1 score :", round(val_f1, 4))
        safe_print("Accuracy :", round(val_acc, 4))
        safe_print("\nValidation classification report:")
        safe_print(classification_report(y_val, y_val_pred, digits=4))
    else:
        safe_print("\nVALIDATION")
        safe_print("Not available")

    if X_test_scaled is not None and len(X_test_scaled) > 0:
        y_test_pred = model.predict(X_test_scaled)
        test_f1 = f1_score(y_test, y_test_pred, pos_label=1)
        test_acc = accuracy_score(y_test, y_test_pred)

        safe_print("\nTEST")
        safe_print("F1 score :", round(test_f1, 4))
        safe_print("Accuracy :", round(test_acc, 4))
        safe_print("\nTest classification report:")
        safe_print(classification_report(y_test, y_test_pred, digits=4))
    else:
        safe_print("\nTEST")
        safe_print("Not available")


# ------------------------------------------
# MAIN
# ------------------------------------------
if __name__ == "__main__":
    safe_print("Running with:", sys.executable)

    if RUN_VOICE_CLONING_AND_EVAL:
        run_voice_cloning_and_eval()

    if RUN_FAKE_AUDIO_DETECTION:
        run_fake_audio_detection_from_generated_clones()