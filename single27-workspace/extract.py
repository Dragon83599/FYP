"""Extract five local Yaseen RAR archives using the existing CMake executable."""

import argparse
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from settings import CLASSES, RECORDINGS


def extract(source, output):
    if output.exists():
        raise FileExistsError(output)
    archives = {label: (source / f"{label}.rar").resolve(strict=True) for label in CLASSES}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp)
        ready = stage / "wav"
        for label, archive in archives.items():
            unpacked = stage / label
            unpacked.mkdir()
            subprocess.run(["cmake", "-E", "tar", "xf", str(archive)], cwd=unpacked, check=True)
            wavs = [path for path in unpacked.rglob("*") if path.suffix.lower() == ".wav"]
            expected = {row["recording_id"] for row in RECORDINGS if row["class"] == label}
            if (len(wavs) != len(expected) or {path.stem for path in wavs} != expected
                    or any(not path.is_file() or path.is_symlink() for path in wavs)):
                raise ValueError(f"{archive}: WAV inventory differs from the frozen Yaseen split")
            folder = ready / label
            folder.mkdir(parents=True)
            for path in wavs:
                shutil.move(path, folder / f"{path.stem}.wav")
            print(f"{label}: {len(wavs)} WAV")
        ready.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="directory containing AS.rar, MS.rar, MR.rar, MVP.rar and N.rar")
    parser.add_argument("output", type=Path, help="new directory for the five WAV folders")
    args = parser.parse_args()
    extract(args.source, args.output)
