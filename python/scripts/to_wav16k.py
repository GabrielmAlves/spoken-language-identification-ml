import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 16000


def to_wav16k(src: Path, dst: Path) -> None:
	audio, sr = sf.read(src, dtype="float64", always_2d=True)
	mono = audio.mean(axis=1)
	if sr != TARGET_SR:
		ratio = Fraction(TARGET_SR, sr)
		mono = resample_poly(mono, ratio.numerator, ratio.denominator)
	peak = np.abs(mono).max()
	if peak > 1.0:
		mono = mono / peak
	sf.write(dst, mono.astype(np.float32), TARGET_SR, subtype="PCM_16")
	print(f"{src} ({sr} Hz, {audio.shape[1]} canal(is), {len(audio) / sr:.1f} s) -> {dst}")


def main() -> None:
	parser = argparse.ArgumentParser(description="Converte áudio (wav, mp3, ogg, flac) para WAV PCM 16 bits, 16 kHz, mono")
	parser.add_argument("src", type=Path)
	parser.add_argument("dst", type=Path, nargs="?")
	args = parser.parse_args()
	to_wav16k(args.src, args.dst or args.src.with_name(args.src.stem + "_16k.wav"))


if __name__ == "__main__":
	main()
