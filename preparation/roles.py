"""Score ordered daily news bundles with the same local Ollama method as the newsroom."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from demo.serve import canonical, digest, method, score_bundle
from .panel import iter_groups


def score_day(items, cache, method_hash):
    input_hash = digest(canonical(items))
    path = cache / f"{input_hash}.json"
    if path.exists():
        result = json.loads(path.read_text(encoding="utf-8"))
    else:
        result = score_bundle(items)
    if (result["inputSha256"] != input_hash or result["methodSha256"] != method_hash
            or result["articleCount"] != len(items)):
        raise ValueError(f"Scorer identity or news input mismatch for {input_hash}")
    if not path.exists():
        with NamedTemporaryFile("w", encoding="utf-8", dir=cache, delete=False) as stream:
            stream.write(canonical(result))
        Path(stream.name).replace(path)
    return result["roles"], input_hash


def run(news, output, cache):
    config = method()
    method_hash = digest(canonical(config))
    cache = cache / method_hash
    cache.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = ["date", "impulse", "stress", "evidence", "article_count", "method_sha256", "input_sha256"]
    if not output.name.endswith((".csv", ".csv.gz")):
        raise ValueError("Output must be .csv or .csv.gz")
    with NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        opener = gzip.open if output.suffix == ".gz" else open
        with opener(temporary, "wt", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for row, articles in iter_groups(news):
                items = [{"title": a["title"].strip(), "excerpt": a.get("excerpt", "").strip()} for a in articles]
                roles, input_hash = score_day(items, cache, method_hash)
                writer.writerow(dict(date=row["date"].date(), **roles, article_count=len(items),
                                     method_sha256=method_hash, input_sha256=input_hash))
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--news", type=Path, required=True, help="chronological JSONL decision-day groups")
    parser.add_argument("--output", type=Path, required=True, help="dated roles as CSV or gzipped CSV")
    parser.add_argument("--cache", type=Path, default=Path("outputs/role-cache"), help="reusable local score cache")
    args = parser.parse_args()
    run(args.news, args.output, args.cache)


if __name__ == "__main__":
    main()
