import re
from dataclasses import dataclass, field

NUMBER = re.compile(
    r"(?<![\w.])(-?)\$?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s*(%|k\b|m\b|million\b|billion\b|bn\b)?",
    re.IGNORECASE,
)
PLAIN_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")
ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?\b")
YEAR_MONTH = re.compile(r"\b\d{4}-\d{2}\b")
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
PROSE_DATE = re.compile(
    rf"\b(?:{_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}|\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH},?\s+\d{{4}})",
    re.IGNORECASE,
)
IDENTIFIER = re.compile(r"\b[A-Za-z]+[-_]?\d+\w*\b")
CODE_BLOCK = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE = re.compile(r"`[^`]*`")
MULTIPLIERS = {"k": 1e3, "m": 1e6, "million": 1e6, "billion": 1e9, "bn": 1e9}
TRIVIAL_INTEGER_MAX = 12
YEARS = range(1990, 2101)


@dataclass(frozen=True)
class Claim:
    text: str
    value: float
    tolerance: float
    percent: bool


@dataclass
class GroundingResult:
    checked: list[str] = field(default_factory=list)
    ungrounded: list[str] = field(default_factory=list)

    @property
    def rate(self) -> float:
        return 1.0 if not self.checked else 1 - len(self.ungrounded) / len(self.checked)


def extract_claims(text: str) -> list[Claim]:
    """Numbers stated in prose, ignoring code, dates, identifiers, years and small counts."""
    text = CODE_BLOCK.sub(" ", text)
    text = INLINE_CODE.sub(" ", text)
    text = ISO_DATE.sub(" ", text)
    text = PROSE_DATE.sub(" ", text)
    text = IDENTIFIER.sub(" ", text)
    claims = []
    for match in NUMBER.finditer(text):
        sign, whole, fraction, suffix = match.groups()
        fraction = fraction or ""
        value = float(f"{sign}{whole.replace(',', '')}{fraction}")
        suffix = (suffix or "").lower()
        multiplier = MULTIPLIERS.get(suffix, 1.0)
        is_integer = not fraction and not suffix
        if is_integer and (abs(value) <= TRIVIAL_INTEGER_MAX or value in YEARS):
            continue
        decimals = len(fraction) - 1 if fraction else 0
        tolerance = 0.5 * 10 ** (-decimals) * multiplier
        claims.append(
            Claim(match.group(0).strip(), value * multiplier, tolerance, percent=suffix == "%")
        )
    return claims


def source_numbers(texts: list[str]) -> list[float]:
    """Numbers in tool results, read both with and without thousands separators.

    Tool results mix prose ("9,990 vs typical 999") with CSV ("West,1257733.8"), where a comma
    separates fields, so each text is read both ways and every reading is kept.
    """
    values = []
    for text in texts:
        text = YEAR_MONTH.sub(" ", ISO_DATE.sub(" ", text))
        for match in NUMBER.finditer(text):
            sign, whole, fraction, suffix = match.groups()
            value = float(f"{sign}{whole.replace(',', '')}{fraction or ''}")
            values.append(value * MULTIPLIERS.get((suffix or "").lower(), 1.0))
        values += [float(m) for m in PLAIN_NUMBER.findall(text)]
    return values


def check_grounding(answer: str, sources: list[str]) -> GroundingResult:
    """Every number claimed in the answer must match a number in the sources (tool results)."""
    known = source_numbers(sources)
    result = GroundingResult()
    for claim in extract_claims(answer):
        result.checked.append(claim.text)
        targets = [(claim.value, claim.tolerance)]
        if claim.percent:
            targets.append((claim.value / 100, claim.tolerance / 100))
        if not any(
            abs(abs(target) - abs(source)) <= tolerance + 1e-9
            for target, tolerance in targets
            for source in known
        ):
            result.ungrounded.append(claim.text)
    return result
