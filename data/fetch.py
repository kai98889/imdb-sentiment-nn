import hashlib
from pathlib import Path
from urllib.request import urlopen

URL = (
    "https://gitee.com/lundechen/data_engineering_master_2026_fall/raw/master/"
    "session-400/datasets/imdb_top_500.csv"
)
SHA256 = "23b5d6f040bcf36b648ed8fedb4cad57a6713f2b53abf07a29e947c34486178e"


if __name__ == "__main__":
    target = Path(__file__).with_name("imdb_top_500.csv")
    with urlopen(URL, timeout=60) as response:
        content = response.read(2_000_000)
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise SystemExit("The download does not match the course dataset checksum.")
    target.write_bytes(content)
    print(f"Verified {target.name} ({len(content):,} bytes).")
