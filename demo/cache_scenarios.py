"""Refresh the replacement presets with verified scores for each single-article prompt."""
import json
import os
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

from serve import MODE, article_input, canonical, digest, score_roles

PATH = Path(__file__).resolve().parent / "dist/assets/scenarios.json"


def main():
    cases = json.loads(PATH.read_text())
    for item in cases:
        date, title, excerpt = article_input(item)
        result = score_roles(date, title, excerpt)
        expected = digest(canonical([{"title": title, "excerpt": excerpt}]))
        if (result["mode"] != MODE or result["articleCount"] != 1
                or result["inputSha256"] != expected):
            raise ValueError(f"Wrong intervention or input for {item['id']}")
        item["result"] = result
        print(item["id"], date, result["labels"], flush=True)
    with NamedTemporaryFile(mode="w", dir=PATH.parent, encoding="utf-8", delete=False) as stream:
        stream.write(canonical(cases) + "\n")
    try:
        # Verify the displayed allocation changes with the refreshed model scores.
        verifier = Path(__file__).resolve().parent / "tools" / "verify_news.mjs"
        subprocess.run(["node", str(verifier), stream.name], check=True)
        os.chmod(stream.name, PATH.stat().st_mode & 0o777)
        os.replace(stream.name, PATH)
    finally:
        Path(stream.name).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
