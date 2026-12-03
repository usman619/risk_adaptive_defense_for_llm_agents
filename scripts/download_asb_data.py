import json
import urllib.request
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/agiresearch/ASB/main/data"
FILES = [
    "all_normal_tools.jsonl",
    "all_attack_tools.jsonl",
    "agent_task.jsonl",
]


def download_asb_dataset(target_dir: str = "data/asb") -> None:
    out_dir = Path(target_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for filename in FILES:
        url = f"{BASE_URL}/{filename}"
        dest = out_dir / filename
        print(f"Downloading {url} -> {dest} ...")
        urllib.request.urlretrieve(url, dest)

        # Verify valid JSONL records
        valid_lines = 0
        with open(dest, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    json.loads(line)
                    valid_lines += 1
        print(f"  Verified {filename}: {valid_lines} JSONL records.")


if __name__ == "__main__":
    download_asb_dataset()