"""Export the newsroom's dated news features and portable dictionary expressions."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import lexicon
from .panel import iter_groups


def export_news(news, model, output):
    bundle = json.loads(model.read_text(encoding="utf-8"))
    offsets = [bundle["features"].index("lex_" + ch) for ch in lexicon.CHANNELS]
    expected = {row["date"]: row for row in bundle["days"]}
    days = {}
    for scores, articles in iter_groups(news):
        date = scores["date"].date().isoformat()
        if date not in expected:
            continue
        observation = expected[date]
        extrema = lexicon.evidence_by_direction(a["title"] + ". " + a.get("excerpt", "") for a in articles)
        encoded = [[extrema[name][-1], extrema[name][1]] for name in lexicon.CHANNELS]
        if (len(articles) != observation["newsCount"]
                or [p - n for n, p in encoded] != [observation["raw"][i] for i in offsets]):
            raise ValueError(f"Text and model feature bundle disagree on {date}")
        days[date] = [len(articles), encoded, *observation["roles"]]
    if days.keys() != expected.keys():
        raise ValueError("Supply news groups for every editable decision date in the model")
    rules = [[channel, sign, size, [p.pattern for p in patterns]] for channel, sign, size, patterns in lexicon.RULES]
    payload = dict(channels=lexicon.CHANNELS, rules=rules, clause=lexicon.CLAUSE.pattern,
                   negation=lexicon.NEGATION.pattern, boost=lexicon.BOOST.pattern, days=days)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=output.parent, delete=False) as stream:
        json.dump(payload, stream, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--news", required=True, type=Path, help="ordered daily news groups in JSONL")
    parser.add_argument("--model", type=Path, default=Path("demo/dist/model-data.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export_news(args.news, args.model, args.output)


if __name__ == "__main__":
    main()
