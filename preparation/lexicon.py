"""Economic phrase dictionary for daily news. Scores measure direction by channel.

Each channel uses its strongest positive cue minus its strongest negative cue.
Negation suppresses nearby matches and repeated headlines do not increase scores.
A tightening monetary policy has a positive policy score.
"""
import re

CHANNELS = ("growth", "inflation", "policy", "uncertainty")
GROWTH = (r"(?:real gross domestic product|gross domestic product|(?:real )?gdp|"
          r"economic (?:activity|growth|output)|the economy|real pce|real consumption|"
          r"consumer spending|household spending|job gains|employment|labou?r market)")
PRICE = (r"(?:core inflation|inflation(?:ary pressures?)?|price pressures?|"
         r"(?:pce |consumer |core pce )?price index|consumer prices|prices)")
JOBLESS = r"(?:the )?unemployment(?: rate)?"
RATE = (r"(?:(?:the |its )?(?:target range for the federal funds rate|federal funds (?:target )?rate|"
        r"policy rate|interest rates?|discount rate|primary credit rate))")
UP = r"(?:rose|risen|ris(?:e|es|ing)|increas(?:e|es|ed|ing)|grew|grow(?:n|ing|s)?|strengthen(?:ed|ing|s)?|expand(?:ed|ing|s)?|accelerat(?:e|es|ed|ing)|rebound(?:ed|ing|s)?)"
DOWN = r"(?:fell|fall(?:en|ing|s)?|declin(?:e|es|ed|ing)|decreas(?:e|es|ed|ing)|contract(?:ed|ing|s)?|weaken(?:ed|ing|s)?|slow(?:ed|ing|s)?|cool(?:ed|ing|s)?|eas(?:e|es|ed|ing)|drop(?:ped|ping|s)?)"
STRONG = r"(?:sharply|rapidly|steeply|substantially|dramatically|significantly|severely)"
LINK = (r"(?:\s+(?:ha[sd]|have|had|is|are|was|were|been|being|remain(?:ed|s)?|"
        r"continu(?:e|es|ed)|to|still|further|slightly|gradually|modestly|"
        r"somewhat|" + STRONG + r")){0,5}\s+")
NEGATION = re.compile(r"\b(?:no|not|never|without|unlikely|neither)(?:\s+[a-z]+){0,3}\s*$")


def describes(subject, direction):
    return subject + LINK + direction + r"(?:\s+" + STRONG + r")?"


def word_pattern(pattern):
    return re.compile(r"\b(?:" + pattern + r")\b")


def rules(*patterns):
    return [word_pattern(pattern) for pattern in patterns]


# (Channel, sign, base strength, patterns). Direction rules pair the topic and
# predicate within one clause. Introductory boilerplate has no signed score.
RULES = [
    ("growth", 1, .5, rules(describes(GROWTH, UP), describes(JOBLESS, DOWN),
                            describes(GROWTH, r"(?:solid|strong|robust)"),
                            r"(?:growth|gains) in (?:employment|economic activity|real output)")),
    ("growth", -1, .5, rules(describes(GROWTH, DOWN), describes(JOBLESS, UP),
                             describes(GROWTH, r"(?:weak|sluggish)"),
                             r"(?:contraction|decline|losses) in (?:employment|economic activity|real output)")),
    ("growth", -1, 1., rules(r"deep recession", describes(GROWTH, r"(?:collapsed|plunged)"))),
    ("inflation", 1, .5, rules(describes(PRICE, UP), describes(PRICE, r"(?:high|elevated|persistent)"),
                               r"(?:higher|elevated|rising) (?:inflation|price pressures?|consumer prices)")),
    ("inflation", -1, .5, rules(describes(PRICE, DOWN), describes(PRICE, r"(?:low|subdued)"),
                                r"(?:falling|easing|lower) (?:inflation|price pressures?|consumer prices)",
                                r"disinflation", r"deflation")),
    ("inflation", 1, 1., rules(r"surging (?:inflation|prices)", describes(PRICE, r"(?:surged|soared)"))),
    ("policy", 1, .5, rules(r"(?:rais(?:e|es|ed|ing)|hik(?:e|es|ed|ing)|increas(?:e|es|ed|ing))\s+" + RATE,
                            describes(RATE, r"(?:raised|hiked|increased)"),
                            r"(?:tighter|tighten(?:ed|ing)?) monetary policy",
                            r"monetary (?:policy )?tightening", r"interest rate hikes?")),
    ("policy", -1, .5, rules(r"(?:lower(?:s|ed|ing)?|cut(?:s|ting)?|reduc(?:e|es|ed|ing))\s+" + RATE,
                             describes(RATE, r"(?:lowered|cut|reduced)"),
                             r"(?:eas(?:e|ed|ing)|looser) monetary policy",
                             r"monetary (?:policy )?easing", r"interest rate cuts?")),
    ("policy", -1, 1., rules(r"emergency (?:interest )?rate cut", r"quantitative easing")),
    ("uncertainty", 1, .5, rules(r"downside risks?", r"(?:uncertain|mixed) (?:economic )?outlook",
                                  r"uncertainty (?:about|around|surrounding) the (?:economic )?outlook",
                                  r"risks? to the (?:economic )?outlook (?:remain|are|is) tilted to the downside")),
    ("uncertainty", 1, 1., rules(r"(?:elevated|high|heightened|considerable|significant) uncertainty",
                                  describes(r"uncertainty", r"(?:high|elevated|increased|heightened)"),
                                  r"(?:financial|economic|liquidity|banking) crisis",
                                  r"(?:acute|severe) (?:financial |market )?stress")),
]
BOOST = word_pattern(STRONG)
CLAUSE = re.compile(r"(?<!\d)\.(?!\d)|[;,:!?\n]|\b(?:but|whereas|although|however)\b")


def evidence_by_direction(texts):
    """Strongest negative and positive cue per channel across the entire bundle."""
    if isinstance(texts, str):
        texts = [texts]
    evidence = {name: {-1: 0., 1: 0.} for name in CHANNELS}
    for text in texts:
        if not isinstance(text, str):
            raise TypeError("Each news document must be text")
        text = text.lower().replace("’", "'").replace("n't", " not")
        for fragment in CLAUSE.split(text):
            for channel, sign, strength, patterns in RULES:
                for pattern in patterns:
                    for hit in pattern.finditer(fragment):
                        if NEGATION.search(fragment[:hit.start()]):
                            continue
                        magnitude = 1. if BOOST.search(hit.group()) else strength
                        evidence[channel][sign] = max(evidence[channel][sign], magnitude)
    return evidence


def score_documents(texts):
    """Score one decision's English-language headlines and excerpts by economic channel."""
    return {name: levels[1] - levels[-1] for name, levels in evidence_by_direction(texts).items()}
