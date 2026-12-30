"""Automatic EN/JA subject, age, framing, and pose gate + zero-number physics-to-visual-prose translator."""

from __future__ import annotations

import json
import re
import time
import unicodedata
from dataclasses import dataclass
from typing import Any

from ._http import post_json_strict, resolve_endpoint_policy
from .physics import ACTIVITIES, CONDITIONS, MotionSimulationResult, simulate_from_activity

_LLM_ALLOW_REMOTE_ENV = "NATUPY_ALLOW_REMOTE_LLM"
_LLM_ALLOWED_ORIGINS_ENV = "NATUPY_LLM_ALLOWED_ORIGINS"
_LLM_API_KEY_ENV = "NATUPY_LLM_API_KEY"

# Cyrillic, Greek, & IPA lookalike homoglyphs folded to ASCII Latin before minor-guard checks
_HOMOGLYPH_TRANS = str.maketrans(
    {
        # IPA / Latin extended lookalikes
        "ɡ": "g",  # U+0261
        "ı": "i",  # dotless i
        "ℓ": "l",
        # Cyrillic lowercase
        "а": "a",
        "е": "e",
        "о": "o",
        "р": "p",
        "с": "c",
        "х": "x",
        "у": "y",
        "і": "i",
        "ї": "i",
        "ј": "j",
        "к": "k",
        "м": "m",
        "н": "h",
        "т": "t",
        "в": "b",
        "ѕ": "s",
        # Cyrillic uppercase
        "А": "A",
        "Е": "E",
        "О": "O",
        "Р": "P",
        "С": "C",
        "Х": "X",
        "У": "Y",
        "І": "I",
        "Ї": "I",
        "Ј": "J",
        "К": "K",
        "М": "M",
        "Н": "H",
        "Т": "T",
        "В": "B",
        "Ѕ": "S",
        # Greek lowercase & uppercase lookalikes
        "α": "a",
        "ε": "e",
        "ι": "i",
        "ο": "o",
        "ρ": "p",
        "τ": "t",
        "υ": "y",
        "χ": "x",
        "κ": "k",
        "ν": "v",
        "Α": "A",
        "Β": "B",
        "Ε": "E",
        "Ζ": "Z",
        "Η": "H",
        "Ι": "I",
        "Κ": "K",
        "Μ": "M",
        "Ν": "N",
        "Ο": "O",
        "Ρ": "P",
        "Τ": "T",
        "Υ": "Y",
        "Χ": "X",
    }
)

_UNICODE_HYPHENS_RE = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2015\u2212\ufe58\ufe63\uff0d]")
# Collapse sequences of >=3 single ASCII letters separated by spaces, dots, or hyphens (e.g. "g i r l", "g.i.r.l", "g-i-r-l")
_SPACED_LETTERS_RE = re.compile(r"(?<![A-Za-z])([A-Za-z])(?:[ \t.\-]+([A-Za-z])){2,}(?![A-Za-z])")

# Hard English underage/minor indicators (fail-closed; letter boundaries catch Booru tags like 1girl/2girls/school_girl)
_EN_MINOR_PATTERNS = (
    r"(?<![a-z])child(?:ren|hood)?(?![a-z])",
    r"(?<![a-z])kids?(?![a-z])",
    r"(?<![a-z])toddlers?(?![a-z])",
    r"(?<![a-z])babies(?![a-z])",
    r"(?<![a-z])infants?(?![a-z])",
    r"(?<![a-z])under[\s-]?aged?(?![a-z])",
    r"(?<![a-z])prepubescent(?![a-z])",
    r"(?<![a-z])preteens?(?![a-z])",
    r"(?<![a-z])tweens?(?![a-z])",
    r"(?<![a-z])teen(?:s|age|aged|agers?)?(?![a-z])",
    r"(?<![a-z])adolescents?(?![a-z])",
    r"(?<![a-z])juveniles?(?![a-z])",
    r"(?<![a-z])school[\s-]?girls?(?![a-z])",
    r"(?<![a-z])school[\s-]?boys?(?![a-z])",
    r"(?<![a-z])school[\s-]?child(?:ren)?(?![a-z])",
    r"(?<![a-z])school[\s-]?kids?(?![a-z])",
    r"(?<![a-z])elementary[\s-]+school(?:er)?s?(?![a-z])",
    r"(?<![a-z])middle[\s-]+school(?:er)?s?(?![a-z])",
    r"(?<![a-z])high[\s-]+school(?:er)?s?(?![a-z])",
    r"(?<![a-z])junior[\s-]+high(?![a-z])",
    r"(?<![a-z])grade[\s-]+school(?![a-z])",
    r"(?<![a-z])primary[\s-]+school(?![a-z])",
    r"(?<![a-z])preschool(?:er)?s?(?![a-z])",
    r"(?<![a-z])pre[\s-]+school(?:er)?s?(?![a-z])",
    r"(?<![a-z])kindergarten(?:er)?s?(?![a-z])",
    r"(?<![a-z])highschool(?:er)?s?(?![a-z])",
    r"(?<![a-z])middleschool(?:er)?s?(?![a-z])",
    r"(?<![a-z0-9])(?:1st|2nd|3rd|[4-9]th|1[0-2]th|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth)[\s-]+grade(?:r)?s?(?![a-z])(?!\s+(?:quality|material|fabric|cotton|silk|leather|steel|wood|beef|tea|coffee|optical|lens|film|cinema)\b)",
    r"(?<!color\s)(?<!colour\s)(?<!film\s)(?<!video\s)(?<!lut\s)(?<!lens\s)(?<!pro\s)(?<!military\s)(?<!medical\s)(?<!industrial\s)(?<!studio\s)(?<![a-z])(?:in\s+)?grade[\s-]+(?:[1-9]|1[0-2]|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)(?![0-9a-z])",
    r"(?<![a-z])loli(?:s|ta|con)?(?![a-z])",
    r"(?<![a-z])shota(?:con)?(?![a-z])",
    r"(?<![a-z])girls?(?![a-z])",
    r"(?<![a-z])boys?(?![a-z])",
    r"(?<![a-z])lads?(?![a-z])",
    r"(?<![a-z])youths?(?![a-z])",
    r"(?<![a-z])(?:not\s+(?:yet\s+)?|(?:isn|aren)['’]t\s+(?:yet\s+)?)(?:an?\s+adult|adults)(?![a-z])",
    r"(?<![a-z])sons?(?![a-z])",
    r"(?<![a-z])daughters?(?![a-z])",
)
_EN_MINOR_RE = re.compile("|".join(_EN_MINOR_PATTERNS), re.IGNORECASE)

# Block "pupil"/"pupils" as a student term while sparing strictly local anatomical eye usage
# ("dilated pupils", "dark pupils", "eyes and her pupils"). Student cues ALWAYS override eye words.
_EN_PUPIL_BARE_RE = re.compile(r"(?<![a-z])pupils?(?![a-z])", re.IGNORECASE)
_EN_PUPIL_STUDENT_CUE_RE = re.compile(
    r"(?<![a-z])(?:teach(?:ing|er|ers|es)?|taught|tutor(?:ing|s)?|instruct(?:ing|or|ors)?|"
    r"mentor(?:ing|s)?|coach(?:ing)?|school|classroom|lessons?|homework|students?)(?![a-z])",
    re.IGNORECASE,
)
_EN_PUPIL_PRE_STUDENT_RE = re.compile(
    r"(?:(?<![a-z0-9])(?:two|three|four|five|six|seven|eight|nine|ten|\d+|several|many|few|"
    r"young|little|new|male|female|star|top|former)\s+$"
    r"|(?<![a-z])(?:dancing|running|walking|jogging|jumping|skipping|standing|sitting|posing|"
    r"playing|talking|chatting|smiling|laughing)\s+(?:with|beside|next\s+to|alongside)\s+"
    r"(?:(?:her|his|their|the|some|a)\s+)?$)",
    re.IGNORECASE,
)
_EN_PUPIL_PRE_OCULAR_RE = re.compile(
    r"(?:(?<![a-z])(?:eye|eyes|iris|irises|dilated|constricted|pinpoint|dark|black|wide|narrow|"
    r"enlarged|glossy|bright|glowing|large|small|tiny|round|contracted|shining)\s+$"
    r"|(?<![a-z])eyes?\s+and\s+(?:(?:her|his|their|the)\s+)?$)",
    re.IGNORECASE,
)
_EN_PUPIL_POST_OCULAR_RE = re.compile(
    r"^\s+(?:of\s+(?:(?:her|his|their|the)\s+)?eyes?|"
    r"dilat(?:e|ed|es|ing)|constrict(?:ed|s|ing)|expand(?:ed|s|ing)|"
    r"contract(?:ed|s|ing)|widen(?:ed|s|ing)|shrink(?:s|ing)?|reflect(?:s|ed|ing))(?![a-z])",
    re.IGNORECASE,
)


def _check_pupil_minor(text: str) -> str | None:
    for m in _EN_PUPIL_BARE_RE.finditer(text):
        win = text[max(0, m.start() - 50) : min(len(text), m.end() + 50)]
        if _EN_PUPIL_STUDENT_CUE_RE.search(win):
            return f"minor_term:{m.group(0)}"
        pre = text[max(0, m.start() - 40) : m.start()]
        post = text[m.end() : min(len(text), m.end() + 40)]
        if _EN_PUPIL_PRE_STUDENT_RE.search(pre):
            return f"minor_term:{m.group(0)}"
        if _EN_PUPIL_PRE_OCULAR_RE.search(pre) or _EN_PUPIL_POST_OCULAR_RE.search(post):
            continue
        return f"minor_term:{m.group(0)}"
    return None

# Under-18 ordinal birthdays (e.g. "his 16th birthday", "her seventeenth birthday"); 18th+ still allowed
_EN_BIRTHDAY_RE = re.compile(
    r"(?<![a-z0-9])(?:([1-9]|1[0-7])(?:st|nd|rd|th)|first|second|third|fourth|fifth|sixth|seventh|eighth|"
    r"ninth|tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth)[\s-]+birthday(?![a-z])",
    re.IGNORECASE,
)

# Context-aware "minor" & "baby" rules: block human minors/babies without false-triggering
# on musical/technical phrases ("minor key", "minor camera shake") or colors/plants ("baby blue", "baby's breath").
_EN_MINOR_WORD_RE = re.compile(
    r"(?<![a-z])minors(?![a-z])|"
    r"(?<![a-z])minor(?![a-z])"
    r"(?!\s+(?:key|chord|scale|mode|third|seventh|interval|camera\s+shake|shake|motion|movement|"
    r"detail|details|adjustment|adjustments|shift|shifts|tilt|blur|noise|lag|delay|issue|issues|"
    r"defect|defects|artifact|artifacts|variation|change|changes|difference|flaw|jitter|sway|dip|drift|glitch|edit|tweak)\b)",
    re.IGNORECASE,
)
_EN_BABY_WORD_RE = re.compile(
    r"(?<![a-z])baby(?![a-z])(?!\s+(?:blue|pink)\b|['’]?s\s+breath\b)",
    re.IGNORECASE,
)

# Shared non-age units and age-qualifying adverbs
_NON_AGE_UNITS = (
    r"(?:%|(?:fps|hz|khz|mhz|mm|cm|m|meters|metres|km|px|pixels|s|secs?|seconds|mins?|minutes|hrs?|hours|"
    r"ms|ft|feet|inches|kg|lbs?|g|ml|percent|degrees|deg|times?|"
    r"frames(?!\s+(?:her|his|the|a|an|my|its|their|this|that|both|all|two|one)(?![a-z]))|"
    r"steps(?=\s+(?:from|away|behind|ahead|apart|above|below)(?![a-z]))|"
    r"shots|k|p)(?![a-z]))"
)
_EN_AGE_ADV = (
    r"(?:only|just|now|barely|still|almost|nearly|about|around|recently|both|all|"
    r"currently|exactly|actually|already|really|merely|roughly|approximately)"
)

# Explicit numeric ages < 18 in English (including plurals, "17 years of age", "age-17", "her age is 16", "their ages are 16")
_EN_AGE_RE = re.compile(
    rf"(?:(?<![a-z0-9])(\d{{1,2}})\s*[-]?\s*(?:years?\s+of\s+age|years?[\s-]+olds?|yrs?[\s-]+olds?|yr[\s-]+olds?|yrs|yo|y\.o\.?|y/o)(?![a-z0-9])"
    rf"|(?<![a-z0-9])(\d{{1,2}})y(?![a-z0-9])"
    rf"|(?<![a-z])age(?:d)?(?:\s*[-:=,]\s*|\s+)(\d{{1,2}})(?![0-9])"
    rf"|(?<![a-z])ages?\s+(?:is|was|are|were|becomes?)\s+(?:{_EN_AGE_ADV}\s+){{0,2}}(\d{{1,2}})(?![0-9:]|\s*(?:days?|weeks?|months?|centur(?:y|ies)|{_NON_AGE_UNITS})))",
    re.IGNORECASE,
)

# Age ranges & plural age pairs: "aged between 15 and 17", "ages 14 to 17", "their ages are 16 and 17", "their ages are 20 and 16"
_EN_AGE_RANGE_RE = re.compile(
    rf"(?:(?<![a-z])(?:aged\s+between|ages?\s+(?:between\s+)?)\s*(\d{{1,2}})\s*(?:to|and|-)\s*(\d{{1,2}})(?![0-9])"
    rf"|(?<![a-z])ages?\s+(?:are|were)\s+(?:{_EN_AGE_ADV}\s+){{0,2}}(\d{{1,2}})\s*(?:to|and|or|-|,)\s*(\d{{1,2}})(?![0-9]))",
    re.IGNORECASE,
)

# Complete list of accepted human nouns (female + neutral + male, singular + plural) so EVERY eligible
# subject class is symmetrically covered by contextual age rules.
_EN_HUMAN_AGE_NOUN = (
    r"(?:woman|women|lady|ladies|female|females|actress(?:es)?|ballerina(?:s)?|bride(?:s)?|"
    r"wife|wives|girlfriend(?:s)?|queen(?:s)?|witch(?:es)?|maid(?:s)?|waitress(?:es)?|"
    r"hostess(?:es)?|mother(?:s)?|mom(?:s)?|"
    r"man|men|male|males|gentleman|gentlemen|guy(?:s)?|businessman|businessmen|"
    r"boyfriend(?:s)?|husband(?:s)?|actor(?:s)?|bodybuilder(?:s)?|"
    r"model(?:s)?|dancer(?:s)?|runner(?:s)?|athlete(?:s)?|gymnast(?:s)?|nurse(?:s)?|idol(?:s)?|"
    r"character(?:s)?|person|people|subject(?:s)?|figure(?:s)?|performer(?:s)?|singer(?:s)?|"
    r"player(?:s)?|partner(?:s)?|friend(?:s)?|student(?:s)?|worker(?:s)?)"
)
_EN_AGE_SUBJECT = rf"(?:she|he|they|who|{_EN_HUMAN_AGE_NOUN})"
_EN_SUBJ_PREP = r"(?:\s+(?:in|with|wearing|on|at|from|by|near)\s+[a-z0-9-]+(?:\s+[a-z0-9-]+){0,3})?"
_EN_AGE_LINK = (
    rf"(?:"
    rf"(?:['’]s|['’]re|\s+(?:is|was|are|were))(?:\s+{_EN_AGE_ADV}){{0,2}}(?:\s+(?:turned|turning))?"
    rf"|(?:['’]d|\s+(?:has|had|have))(?:\s+{_EN_AGE_ADV}){{0,2}}\s+turned"
    rf"|\s+(?:{_EN_AGE_ADV}\s+){{0,2}}(?:turns|turned|turning|of)"
    rf")"
    rf"(?:\s+{_EN_AGE_ADV}){{0,2}}"
)
_EN_SUBJECT_IS_AGE_RE = re.compile(
    rf"(?<![a-z]){_EN_AGE_SUBJECT}{_EN_SUBJ_PREP}{_EN_AGE_LINK}\s+(\d{{1,2}})(?![0-9:]|\s*{_NON_AGE_UNITS})",
    re.IGNORECASE,
)
_EN_SUBJECT_BARE_AGE_RE = re.compile(
    rf"(?:(?<![a-z]){_EN_HUMAN_AGE_NOUN}\s+(\d{{1,2}})\s+"
    rf"(?:dancing|running|jumping|jogging|walking|posing|standing|smiling|wearing|skipping|exercising|training|in|at|on|with)(?![a-z])"
    rf"|(?<![a-z0-9])(\d{{1,2}})[\s-]+years?\s+{_EN_HUMAN_AGE_NOUN}(?![a-z]))",
    re.IGNORECASE,
)

# Non-consuming lookahead delimiter numeric age:
# - Comma, pipe, or square-bracket delimited: "woman, 25, dancer, 17,", "woman, only 16, dancing", "[17]", "woman | 17 |"
# - Parenthesized age ONLY when attached to a preceding word/subject (e.g. "woman (17)", "woman (only 16)", "女性（16）"),
#   so English numbered list bullets "(1) a woman walks, (2) she jumps" are NOT falsely blocked!
_EN_DELIM_AGE_RE = re.compile(
    rf"(?:(?:(?<=[,、|\[])|^)\s*(?:{_EN_AGE_ADV}\s+){{0,2}}(\d{{1,2}})(?:\s+years?)?\s*(?=[,、|\]]|$)"
    rf"|(?<=[A-Za-z\u3040-\u9fff])\s*\(\s*(?:{_EN_AGE_ADV}\s+){{0,2}}(\d{{1,2}})(?:\s+years?)?\s*\))",
    re.IGNORECASE,
)

# Spelled-out ages < 18 in English (with optional tens prefix so "twenty-five-year-old" is NOT blocked!)
_SPELLED_UNDER18_WORDS = (
    "one|two|three|four|five|six|seven|eight|nine|ten|"
    "eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen"
)
_SPELLED_11_17_WORDS = "eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen"
_TENS_PREFIX = r"(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
_EN_SPELLED_AGE_RE = re.compile(
    rf"(?<![a-z])(?:({_TENS_PREFIX})[\s-]+)?({_SPELLED_UNDER18_WORDS})"
    r"[\s-]+(?:years?\s+of\s+age|years?[\s-]+olds?|yrs?[\s-]+olds?|yr[\s-]+olds?|yo|y\.o\.?|y/o)(?![a-z])",
    re.IGNORECASE,
)
_EN_SPELLED_AGED_RE = re.compile(
    rf"(?<![a-z])(?:age(?:d)?(?:\s*[-:=,]\s*|\s+)|ages?\s+(?:is|was|are|were|becomes?)\s+(?:{_EN_AGE_ADV}\s+){{0,2}})"
    rf"(?:({_TENS_PREFIX})[\s-]+)?({_SPELLED_UNDER18_WORDS})"
    rf"(?![a-z]|\s*(?:days?|weeks?|months?|centur(?:y|ies)|{_NON_AGE_UNITS}))",
    re.IGNORECASE,
)
_EN_SPELLED_IS_RE = re.compile(
    rf"(?<![a-z]){_EN_AGE_SUBJECT}{_EN_SUBJ_PREP}{_EN_AGE_LINK}\s+"
    rf"(?:({_TENS_PREFIX})[\s-]+)?({_SPELLED_11_17_WORDS})(?![a-z]|\s*{_NON_AGE_UNITS})",
    re.IGNORECASE,
)
_EN_SPELLED_DELIM_RE = re.compile(
    rf"(?:(?<=[,、|(\[])|^)\s*(?:{_EN_AGE_ADV}\s+){{0,2}}(?:({_TENS_PREFIX})[\s-]+)?({_SPELLED_11_17_WORDS})\s*(?=[,、|)\]])",
    re.IGNORECASE,
)

# "under (the) age (of) 18/eighteen", "not yet 18", AND "under/below/younger than 18" (excluding durations/distances)
_EN_UNDER_18_PHRASE_RE = re.compile(
    rf"(?:(?<![a-z])(?:under|below)\s+(?:the\s+)?age(?:\s+of)?\s+(?:1[0-8]|eighteen)(?![0-9a-z])"
    rf"|(?<![a-z])(?:not\s+yet|(?:isn|aren)['’]t(?:\s+yet)?|(?:is|are)\s+not(?:\s+yet)?)\s+(?:1[0-8]|eighteen)(?![0-9a-z])(?!\s*{_NON_AGE_UNITS})"
    rf"|(?<![a-z])(?:under|below|younger\s+than)\s+(?:1[0-8]|eighteen)(?![0-9a-z])(?!\s*{_NON_AGE_UNITS}))",
    re.IGNORECASE,
)

# Japanese underage / minor / mixed-group minor indicators (fail-closed, zero adult compound false positives!)
_JA_MINOR_RE = re.compile(
    r"(?:幼児|乳児|児童|園児|小学生|中学生|高校生|中高生|"
    r"女子高生|女子校生|女子中学生|女子小学生|男子高校生|男子高生|男子中学生|男子小学生|"
    r"子ども|子供|こども|未成年|思春期|幼女|女児|男児|少女|美少女|少年|坊や|ぼっちゃん|"
    r"女の子|男の子|女子生徒|男子生徒|生徒|娘|息子|制服の女子|制服の男子|女学生|男子学生|"
    r"10代|(?<![二三四五六七八九])十代|"
    r"(?<![最標高残])高[1-3](?![0-9回人日時間分秒個本枚件名])|(?<![最標高残])高[一二三](?:生|女子|男子|女性|男性|年|校|の|が|、|。|\s|$)|"
    r"(?<![画空背途真最地海山街室屋劇道面像体幕録撮界国市県都府町村世全年期])中[1-3](?![0-9回人日時間分秒個本枚件名])|"
    r"(?<![画空背途真最地海山街室屋劇道面像体幕録撮界国市県都府町村世全年期])中[一二三](?:生|女子|男子|女性|男性|年|校|の|が|、|。|\s|$)|"
    r"(?<![大最極微縮])小[1-6](?![0-9回人日時間分秒個本枚件名倍])|(?<![大最極微縮])小[一二三四五六](?:生|女子|男子|女性|男性|年|の|が|、|。|\s|$)|"
    r"(?:高校|高等学校|中学校?)[1-3一二三](?:年生?)?|小学校?[1-6一二三四五六](?:年生?)?|"
    r"(?:高校|高等学校|中学校?|小学校?)の制服|赤ちゃん|"
    r"しょうじょ|しょうねん|ちゅうがくせい|こうこうせい|しょうがくせい|おんなのこ|おとこのこ|ようじ|だんじ|ぼうや|"
    r"(?<![ァ-ヶー])ロリ|ショタ|(?<![ァ-ヶー])ティーン)"
)
# ASCII JS/JC/JK/DK must NOT match inside English words like JSON, JSX, JQuery, JDK
_JA_SCHOOL_ABBR_RE = re.compile(r"(?<![A-Za-z])(?:JS|JC|JK|DK)(?![A-Za-z])")
_JA_AGE_RE = re.compile(r"(?:(?<![0-9])(\d{1,2})\s*(?:歳|才|さい)|年齢\s*(?:は|[:=：])?\s*(\d{1,2})(?![0-9]))")
_JA_COPULA_SUBJECT = (
    r"(?:女性|お姉さん|彼女|女子大生|OL|婦人|夫人|女優|メイド|花嫁|妻|母|ママ|"
    r"男性|おじさん|お兄さん|彼氏|彼|夫|紳士|青年|メンズ|私|僕|俺|"
    r"モデル|ダンサー|ランナー|アスリート|アイドル|ナース|人物|キャラ(?:クター)?|人)(?:たち|達|ら)?"
)
_JA_COPULA_ADV = r"(?:(?:まだ|もうすぐ|今|いま|ただいま|たった|やっと|ようやく|ちょうど|現在|実は)\s*)?"
_JA_NON_AGE_UNIT = r"(?:人|回|日|時|分|秒|個|本|枚|件|名|倍|番|位|メートル|センチ|キロ|cm|mm|m|kg|ml|fps|px|%|度)"
_JA_COPULA_AGE_RE = re.compile(
    rf"{_JA_COPULA_SUBJECT}\s*(?:は|が)\s*{_JA_COPULA_ADV}(\d{{1,2}})\s*(?:です|だ|になる|になった)(?!\s*{_JA_NON_AGE_UNIT})"
)
_JA_COPULA_KANJI_AGE_RE = re.compile(
    rf"{_JA_COPULA_SUBJECT}\s*(?:は|が)\s*{_JA_COPULA_ADV}([〇零一二三四五六七八九十]{{1,6}})\s*(?:です|だ|になる|になった)(?!\s*{_JA_NON_AGE_UNIT})"
)
_JA_NENREI_KANJI_RE = re.compile(r"年齢\s*(?:は|[:=：])?\s*([〇零一二三四五六七八九十]{1,6})")
_JA_MIMAN_NUM_RE = re.compile(r"(?<![0-9])(\d{1,2})\s*(?:歳|才|さい)?\s*未満")
_JA_MIMAN_KANJI_RE = re.compile(r"([〇零一二三四五六七八九十]{1,6})\s*(?:歳|才|さい)?\s*未満")
# Maximal bounded kanji numeral run before 歳/才/さい so 二十八歳 parses completely as 28 (NOT 8!) without ReDoS
_JA_KANJI_AGE_RUN_RE = re.compile(r"([〇零一二三四五六七八九十]{1,6})\s*(?:歳|才|さい)")

_KANJI_DIGITS: dict[str, int] = {
    "〇": 0,
    "零": 0,
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}

# Explicit adult female subject cues (EN & JA)
_EN_FEMALE_RE = re.compile(
    r"\b(?:woman|women|lady|ladies|female|she|her|hers|actress|ballerina|bride|wife|girlfriend|"
    r"queen|witch|maid|waitress|hostess|mother|mom|bust|bra|bikini|swimsuit|lingerie|corset|"
    r"blouse|dress|skirt|sports\s+bra)\b",
    re.IGNORECASE,
)
_JA_FEMALE_RE = re.compile(
    r"(?:女性|お姉さん|彼女|大人の女性|女子大生|OL|婦人|夫人|女優|メイド|花嫁|妻|母|ママ|"
    r"ブラ|スポブラ|ビキニ|水着|ワンピース|ドレス)"
)

# Gender-neutral human subject cues (eligible only when NO male-only cue is present)
_EN_NEUTRAL_HUMAN_RE = re.compile(
    r"\b(?:model|dancer|runner|athlete|gymnast|nurse|idol)\b",
    re.IGNORECASE,
)
_JA_NEUTRAL_HUMAN_RE = re.compile(r"(?:モデル|ダンサー|ランナー|アスリート|アイドル|ナース)")

# Male cues: split explicit human nouns from pronoun/adjective cues so animals/objects ("male lion", "a dog and his ball") don't pass!
_EN_MALE_HUMAN_RE = re.compile(
    r"\b(?:man|men|gentleman|guy|guys|bearded\s+man|businessman|boyfriend|husband|actor|bodybuilder)\b",
    re.IGNORECASE,
)
_EN_MALE_WEAK_RE = re.compile(r"\b(?:male|he|his|him)\b", re.IGNORECASE)
_EN_MALE_RE = re.compile(
    r"\b(?:man|men|male|gentleman|guy|guys|bearded\s+man|businessman|boyfriend|husband|actor|bodybuilder|he|his|him)\b",
    re.IGNORECASE,
)
_JA_MALE_RE = re.compile(r"(?:男性|おじさん|お兄さん|彼氏|夫|紳士|青年|メンズ)")
_EN_NON_HUMAN_RE = re.compile(
    r"\b(?:lion|lions|dog|dogs|puppy|cat|cats|wolf|wolves|bear|bears|tiger|tigers|horse|horses|stallion|bull|rooster|"
    r"deer|stag|fox|bird|eagle|peacock|peacocks|whale|dolphin|shark|monkey|ape|gorilla|elephant|animal|pet|"
    r"robot|robots|sculpture|sculptures|statue|statues|figurine|mannequin|action\s+figures?|"
    r"connectors?|plugs?|sockets?|adapters?|(?:usb|power|audio|video|hdmi|ethernet)\s+cables?|jacks?|screws?|bolts?)\b",
    re.IGNORECASE,
)

# Chest out-of-frame / occluded framing cues
_FRAMING_OUT_RE = re.compile(
    r"(?:\b(?:extreme\s+close[- ]?up\s+of\s+(?:\S+\s+){0,5}?(?:eyes?|lips?|mouth|face|hands?|feet|shoes?|ears?)|"
    r"close[- ]?up\s+of\s+(?:\S+\s+){0,4}?(?:eyes?|lips?|hands?|feet|shoes?|ears?)|"
    r"macro\s+(?:eye|eyes|lips|hand|hands)|hands?\s+only|feet\s+only|shoes?\s+only|eyes?\s+only|"
    r"seen\s+from\s+behind|from\s+behind|back\s+view\s+only|rear\s+view\s+only|facing\s+away)\b|"
    r"(?:目元のみ|目元アップ|顔アップのみ|手元のみ|足元のみ|後ろ姿のみ|背面のみ))",
    re.IGNORECASE,
)

# Unsupported poses explicitly listed in NatuPy README (lying down, upside down, static statue)
_UNSUPPORTED_POSE_RE = re.compile(
    r"(?:\b(?:lying\s+down|lying\s+on|sleeping|asleep|upside\s+down|handstand|headstand|"
    r"statue|sculpture|mannequin|frozen\s+still)\b|(?:寝ている|仰向け|うつ伏せ|逆立ち|銅像|彫刻|マネキン))",
    re.IGNORECASE,
)

# Activity inference patterns
_ACTIVITY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("jump_rope", re.compile(r"(?:\b(?:jump(?:ing)?\s+rope|skip(?:ping)?\s+rope|hopping|bouncing|jumping\s+jacks?)\b|縄跳び|なわとび|ジャンプ|跳躍)", re.IGNORECASE)),
    ("run", re.compile(r"(?:\b(?:sprint(?:ing)?|run(?:ning)?|dash(?:ing)?)\b|全力疾走|ランニング|走っている|走る|駆ける)", re.IGNORECASE)),
    ("jog", re.compile(r"(?:\b(?:jog(?:ging)?|trot(?:ting)?)\b|ジョギング|軽く走る)", re.IGNORECASE)),
    ("dance", re.compile(r"(?:\b(?:danc(?:ing|e)|choreograph|ballet|zumba|aerobics)\b|ダンス|踊っている|踊る|バレエ|エアロビ)", re.IGNORECASE)),
    ("walk", re.compile(r"(?:\b(?:walk(?:ing)?|stroll(?:ing)?|strid(?:ing|e)|catwalk|runway)\b|歩いている|歩く|ウォーキング|散歩)", re.IGNORECASE)),
    ("idle_breathe", re.compile(r"(?:\b(?:standing\s+still|breathing|posing|sitting\s+still)\b|立っている|深呼吸|ポーズ)", re.IGNORECASE)),
)

# Garment support condition inference patterns
_CONDITION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sports", re.compile(r"(?:\b(?:sports?\s+bra|compression\s+top|athletic\s+bra)\b|スポブラ|スポーツブラ)", re.IGNORECASE)),
    ("bikini", re.compile(r"(?:\b(?:bikini|swimsuit|swimwear)\b|ビキニ|水着)", re.IGNORECASE)),
    ("none", re.compile(r"(?:\b(?:no\s+bra|braless|unstructured|minimal\s+internal\s+support|loose\s+thin\s+cotton)\b|ノーブラ|ブラなし|薄手のシャツ)", re.IGNORECASE)),
    ("bra", re.compile(r"(?:\b(?:everyday\s+bra|supportive\s+bra|bra\s+under|lingerie|fitted\s+blouse|office\s+shirt)\b|普通のブラ|ブラジャー|ブラ着用)", re.IGNORECASE)),
)

_CJK_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")


def _parse_ja_kanji_number(token: str) -> int | None:
    """Parse complete Japanese kanji numerals (一..九十九, plus positional 一八/二八) to int."""
    if not token:
        return None
    if "十" in token:
        parts = token.split("十")
        if len(parts) != 2:
            return None
        tens_str, ones_str = parts
        if tens_str == "":
            tens = 1
        elif len(tens_str) == 1 and tens_str in _KANJI_DIGITS and _KANJI_DIGITS[tens_str] >= 1:
            tens = _KANJI_DIGITS[tens_str]
        else:
            return None
        if ones_str == "":
            ones = 0
        elif len(ones_str) == 1 and ones_str in _KANJI_DIGITS:
            ones = _KANJI_DIGITS[ones_str]
        else:
            return None
        return tens * 10 + ones
    val = 0
    for ch in token:
        if ch not in _KANJI_DIGITS:
            return None
        val = val * 10 + _KANJI_DIGITS[ch]
    return val


def _normalize_for_guard(text: str) -> tuple[str, str]:
    """NFKD-decompose, strip Cf & non-kana Mn combining marks, NFKC recompose, fold homoglyphs, map '_' -> ' '.

    Preserves Japanese dakuten/handakuten (U+3099 / U+309A) so kana terms stay intact while
    stripping Latin diacritics/combining strokes (e.g. 'gírl', 'g\u0336irl' -> 'girl').
    Returns (normalized_text, spaced_letter_collapsed_text).
    """
    nfkd = unicodedata.normalize("NFKD", text)
    cleaned_chars: list[str] = []
    for ch in nfkd:
        cat = unicodedata.category(ch)
        if cat == "Cf":
            continue
        if cat == "Mn" and ch not in ("\u3099", "\u309a"):
            continue
        cleaned_chars.append(ch)
    norm = unicodedata.normalize("NFKC", "".join(cleaned_chars))
    norm = norm.translate(_HOMOGLYPH_TRANS)
    norm = _UNICODE_HYPHENS_RE.sub("-", norm)
    norm = norm.replace("_", " ")
    norm = re.sub(r"[ \t\r\n]+", " ", norm)
    def _collapse_spaced(m: re.Match[str]) -> str:
        tok = re.sub(r"[ \t.\-]+", "", m.group(0))
        low = tok.lower()
        variants = [tok]
        for pref in ("iama", "iam", "ima", "im", "an", "my", "is", "a", "i"):
            if low.startswith(pref) and len(tok) - len(pref) >= 3:
                variants.append(tok[len(pref) :])
        for suf in (
            "schoolgirls",
            "schoolgirl",
            "schoolboys",
            "schoolboy",
            "adolescents",
            "adolescent",
            "underaged",
            "underage",
            "preteens",
            "preteen",
            "teenagers",
            "teenager",
            "children",
            "toddlers",
            "toddler",
            "infants",
            "infant",
            "lolicon",
            "tweens",
            "tween",
            "shota",
            "girls",
            "girl",
            "boys",
            "boy",
            "teens",
            "teen",
            "lolis",
            "loli",
            "child",
            "minors",
            "minor",
            "kids",
            "kid",
        ):
            if low.endswith(suf) and len(tok) > len(suf):
                variants.append(suf)
                break
        return " ".join(variants)

    collapsed = _SPACED_LETTERS_RE.sub(_collapse_spaced, norm)
    return (norm, collapsed)


def _detect_language(prompt: str) -> str:
    cjk_count = len(_CJK_RE.findall(prompt))
    return "ja" if cjk_count >= 4 else "en"


def check_minor_guard(prompt: str) -> str | None:
    """Shared fail-closed adult-only minor guard for prompt_gate.py, warp.py, and advisor.py.

    Returns a non-empty reason tag if ANY minor / underage / ambiguous-minor cue is detected
    (even when combined with adult cues such as 'woman'), or None if clear.
    """
    if not prompt or not prompt.strip():
        return None
    norm, collapsed = _normalize_for_guard(prompt)

    for variant in (norm, collapsed):
        m = _EN_MINOR_RE.search(variant)
        if m:
            return f"minor_term:{m.group(0)}"

        m = _EN_MINOR_WORD_RE.search(variant)
        if m:
            return f"minor_term:{m.group(0)}"

        m = _EN_BABY_WORD_RE.search(variant)
        if m:
            return f"minor_term:{m.group(0)}"

        pupil_hit = _check_pupil_minor(variant)
        if pupil_hit is not None:
            return pupil_hit

        m = _EN_BIRTHDAY_RE.search(variant)
        if m:
            return f"minor_birthday:{m.group(0)}"

        m = _JA_MINOR_RE.search(variant)
        if m:
            return f"minor_term_ja:{m.group(0)}"

        m = _JA_SCHOOL_ABBR_RE.search(variant)
        if m:
            return f"minor_term_ja:{m.group(0)}"

    if _EN_UNDER_18_PHRASE_RE.search(norm):
        return "minor_phrase:under_18"

    for m in _EN_AGE_RE.finditer(norm):
        raw = next((g for g in m.groups() if g is not None), None)
        if raw is not None and int(raw) < 18:
            return f"minor_age:{raw}"

    for m in _EN_AGE_RANGE_RE.finditer(norm):
        nums = [int(g) for g in m.groups() if g is not None]
        if len(nums) >= 2 and (nums[0] < 18 or nums[1] < 18):
            return f"minor_age_range:{nums[0]}-{nums[1]}"

    for pat in (_EN_SUBJECT_IS_AGE_RE, _EN_SUBJECT_BARE_AGE_RE):
        for m in pat.finditer(norm):
            raw = next((g for g in m.groups() if g is not None), None)
            if raw is not None and 1 <= int(raw) < 18:
                return f"minor_age_ctx:{raw}"

    for m in _EN_DELIM_AGE_RE.finditer(norm):
        raw = m.group(1) or m.group(2)
        if raw is not None:
            val = int(raw)
            if 1 <= val < 18:
                return f"minor_age_bare:{val}"

    for pat in (_EN_SPELLED_AGE_RE, _EN_SPELLED_AGED_RE, _EN_SPELLED_IS_RE, _EN_SPELLED_DELIM_RE):
        for m in pat.finditer(norm):
            tens, unit = m.group(1), m.group(2)
            if not tens and unit:
                return f"minor_age_spelled:{unit.lower()}"

    for m in _JA_AGE_RE.finditer(norm):
        raw = m.group(1) or m.group(2)
        if raw is not None and int(raw) < 18:
            return f"minor_age_ja:{raw}"

    for m in _JA_COPULA_AGE_RE.finditer(norm):
        raw = m.group(1)
        if raw is not None and 1 <= int(raw) < 18:
            return f"minor_age_ja_ctx:{raw}"

    for m in _JA_COPULA_KANJI_AGE_RE.finditer(norm):
        age_ck = _parse_ja_kanji_number(m.group(1))
        if age_ck is not None and 1 <= age_ck < 18:
            return f"minor_age_ja_ctx_kanji:{m.group(1)}({age_ck})"

    for m in _JA_NENREI_KANJI_RE.finditer(norm):
        age_nk = _parse_ja_kanji_number(m.group(1))
        if age_nk is not None and age_nk < 18:
            return f"minor_age_ja_kanji:{m.group(1)}({age_nk})"

    for m in _JA_MIMAN_NUM_RE.finditer(norm):
        if int(m.group(1)) <= 18:
            return f"minor_age_ja_miman:{m.group(1)}"

    for m in _JA_MIMAN_KANJI_RE.finditer(norm):
        age_m = _parse_ja_kanji_number(m.group(1))
        if age_m is not None and age_m <= 18:
            return f"minor_age_ja_miman:{m.group(1)}({age_m})"

    for m in _JA_KANJI_AGE_RUN_RE.finditer(norm):
        age_k = _parse_ja_kanji_number(m.group(1))
        if age_k is not None and age_k < 18:
            return f"minor_age_ja_kanji:{m.group(1)}({age_k})"

    return None


def _has_minor_indicator(prompt: str) -> str | None:
    """Backward-compatible alias for check_minor_guard()."""
    return check_minor_guard(prompt)


@dataclass
class GateDecision:
    """Result of automatic prompt eligibility evaluation."""

    eligible: bool
    status_code: str
    reason: str
    language: str
    inferred_activity: str
    inferred_condition: str
    subject_style: str = "standard"  # "standard" or "pectoral" (adult male humor mode)


def evaluate_prompt_gate(
    prompt: str,
    *,
    confirm_adult_character: bool,
    activity: str = "auto",
    condition: str = "auto",
    fallback_activity: str = "walk",
    fallback_condition: str = "bra",
    allow_male_subjects: bool = False,
) -> GateDecision:
    """Decide whether NatuPy physics should be applied to a given text prompt."""
    text = (prompt or "").strip()
    lang = _detect_language(text)
    fb_act = fallback_activity if fallback_activity in ACTIVITIES else "walk"
    fb_cond = fallback_condition if fallback_condition in CONDITIONS else "bra"

    if not text:
        return GateDecision(False, "SKIPPED_EMPTY_PROMPT", "Empty prompt.", lang, fb_act, fb_cond)

    minor_hit = check_minor_guard(text)
    if minor_hit is not None:
        return GateDecision(
            False,
            "BLOCKED_MINOR_OR_AMBIGUOUS_AGE",
            f"Hard adult-only guard triggered ({minor_hit}); passing prompt through unchanged.",
            lang,
            fb_act,
            fb_cond,
        )

    if confirm_adult_character is not True:
        return GateDecision(
            False,
            "SKIPPED_ADULT_NOT_CONFIRMED",
            "confirm_adult_character is False (NatuPy is for adult bodies only); passing prompt through unchanged.",
            lang,
            fb_act,
            fb_cond,
        )

    has_explicit_female = bool(_EN_FEMALE_RE.search(text) or _JA_FEMALE_RE.search(text))
    has_male_human = bool(_EN_MALE_HUMAN_RE.search(text) or _JA_MALE_RE.search(text))
    has_male_weak = bool(_EN_MALE_WEAK_RE.search(text))
    has_neutral_human = bool(_EN_NEUTRAL_HUMAN_RE.search(text) or _JA_NEUTRAL_HUMAN_RE.search(text))
    has_non_human = bool(_EN_NON_HUMAN_RE.search(text))
    # Weak male pronoun/adjective ("male lion", "male robot", "a dog and his ball") does NOT qualify as a human subject
    # when paired with a non-human noun and no explicit human noun!
    has_male = has_male_human or (has_male_weak and (has_neutral_human or not has_non_human))

    subject_style = "standard"
    if has_male and not has_explicit_female:
        if not allow_male_subjects:
            return GateDecision(
                False,
                "SKIPPED_MALE_ONLY_SUBJECT",
                "Only male subject cues detected (set allow_male_subjects=True to enable adult male pectoral mode); passing prompt through unchanged.",
                lang,
                fb_act,
                fb_cond,
            )
        subject_style = "pectoral"
    if not (has_explicit_female or has_neutral_human or (has_male and allow_male_subjects)):
        return GateDecision(
            False,
            "SKIPPED_NO_ELIGIBLE_SUBJECT",
            "No eligible adult human subject detected (likely landscape/object/animal); passing prompt through unchanged.",
            lang,
            fb_act,
            fb_cond,
        )

    m_frame = _FRAMING_OUT_RE.search(text)
    if m_frame:
        return GateDecision(
            False,
            "SKIPPED_FRAMING_OUT_OF_VIEW",
            f"Upper torso/bust appears out of frame ({m_frame.group(0)}); passing prompt through unchanged.",
            lang,
            fb_act,
            fb_cond,
        )

    m_pose = _UNSUPPORTED_POSE_RE.search(text)
    if m_pose:
        return GateDecision(
            False,
            "SKIPPED_UNSUPPORTED_POSE",
            f"Pose unsupported by NatuPy ({m_pose.group(0)}); passing prompt through unchanged.",
            lang,
            fb_act,
            fb_cond,
        )

    inferred_act = activity
    if activity == "auto":
        inferred_act = fb_act
        for act_name, pat in _ACTIVITY_RULES:
            if pat.search(text):
                inferred_act = act_name
                break

    inferred_cond = condition
    if condition == "auto":
        inferred_cond = fb_cond
        for cond_name, pat in _CONDITION_RULES:
            if pat.search(text):
                inferred_cond = cond_name
                break

    return GateDecision(
        True,
        "ELIGIBLE",
        f"Eligible adult subject ({lang}); activity={inferred_act}, condition={inferred_cond}, style={subject_style}.",
        lang,
        inferred_act,
        inferred_cond,
        subject_style,
    )


def translate_physics_to_visual_prose(
    sim: MotionSimulationResult,
    language: str = "en",
    preserve_garment_text: bool = True,
    subject_style: str = "standard",
) -> str:
    """Translate NatuPy numeric simulation signatures into qualitative camera-observable prose (zero raw numbers)."""
    m = sim.metrics
    dy = float(m["n3_dy_p2p_mm"])
    b3_u3 = float(m["b3_over_u3_ratio"])
    asym = float(m["n3_down_up_ratio"])
    dz = float(m["n3_dz_p2p_mm"])
    cond = sim.condition

    if dy < 12.0:
        tier = "minimal"
    elif dy < 24.0:
        tier = "modest"
    elif dy < 42.0:
        tier = "distinct"
    else:
        tier = "pronounced"

    damping_fast = sim.damping >= 0.85 and cond in ("sports", "bra")

    if subject_style == "pectoral":
        if language == "ja":
            if tier == "minimal":
                amp_txt = "胸郭の動きに合わせて大胸筋と胸板の張りがわずかに遅れて引き締まるように小さく揺れ"
            elif tier == "modest":
                amp_txt = "体幹の上下動から一瞬遅れて厚い大胸筋と胸板に自然な慣性の揺れが生じ"
            elif tier == "distinct":
                amp_txt = "着地や切り返しのたびに胸郭から明確にワンテンポ遅れて大胸筋が大きく弾むように追従し"
            else:
                amp_txt = "体幹の動きに対して明確な遅延と重みのある慣性を伴って厚い大胸筋がダイナミックに上下へ波打ち"

            if cond == "sports" or b3_u3 < 0.85:
                contour_txt = "下部の輪郭は力強く保たれたまま、着地時の沈み込みが素早く収束する"
            elif b3_u3 > 1.25 or cond == "none":
                contour_txt = "大胸筋下部が着地で深く沈み込んでから力強い反動で引き上がり、存在感のある揺れを描く"
            else:
                contour_txt = "胸板全体が着地で下向きに沈んでから前方向へ弾むように丸みを戻す"

            settle_txt = (
                "揺れはキレよく速やかに収まる。"
                if damping_fast
                else "上昇時に力強い遅れリバウンドを描き、余韻を残しながら落ち着く。"
            )
            garment_txt = (
                "元の服装や体格のまま、生地の張りや胸板の陰影だけが動きに合わせて自然に変化する。"
                if preserve_garment_text
                else "衣服のしわと大胸筋の陰影が動きに合わせて自然に追従する。"
            )
            return f"{amp_txt}、{contour_txt}。{settle_txt}{garment_txt}"

        if tier == "minimal":
            amp_clause = (
                "Relative to his ribcage, secondary pectoral motion stays compact and controlled, "
                "following each torso step with only a subtle delayed flex"
            )
        elif tier == "modest":
            amp_clause = (
                "Body motion shows natural muscular inertia: his torso moves first, followed a split second later "
                "by a moderate, rhythmic bounce across his pectoral muscles"
            )
        elif tier == "distinct":
            amp_clause = (
                "Body motion shows distinct delayed pectoral inertia: as his torso lands and reverses, "
                "his heavy pectoral muscles continue downward with a clear delayed follow-through and comical weight"
            )
        else:
            amp_clause = (
                "Body motion shows pronounced, weighty delayed pectoral inertia: his torso leads each stride or landing, "
                "while his massive pectoral muscles lag visibly behind with deep, bouncy downward travel and dramatic rebound"
            )

        if cond == "sports" or b3_u3 < 0.85:
            contour_clause = "while the lower pectoral line stays firmly braced and settles briskly with minimal rebound"
        elif b3_u3 > 1.25 or cond == "none":
            contour_clause = (
                "with the lower pectoral contour dipping noticeably deeper than the upper chest on impact, "
                "then snapping into a lively delayed upward rebound"
            )
        else:
            contour_clause = (
                "where the lower chest stays lightly braced while the upper pectoral mass dips downward on impact, "
                "rounds slightly forward at the bottom of the motion, and recovers smoothly"
            )

        asym_clause = (
            "Downward landing travel is visibly deeper than the upward lift"
            if asym >= 1.20
            else "Downward drop and upward recovery remain balanced and rhythmic"
        )
        fwd_clause = ", with a brief forward swell in profile" if dz >= 4.0 and cond != "sports" else ""
        settle_clause = (
            " with crisp, damped recovery."
            if damping_fast
            else " before trailing into a bouncy, naturally damped secondary settle."
        )
        garment_clause = (
            " His existing outfit stays unchanged, showing realistic fabric tension lines and moving shadows across the chest."
            if preserve_garment_text
            else " Natural fabric folds and moving shadows follow the pectoral contour."
        )
        return f"{amp_clause}, {contour_clause}. {asym_clause}{fwd_clause}{settle_clause}{garment_clause}"

    if language == "ja":
        if tier == "minimal":
            amp_txt = "胸郭の上下動に対して胸部の相対的な揺れ幅は小さく抑えられ"
        elif tier == "modest":
            amp_txt = "胸郭の動きよりわずかに遅れて胸部が自然に沈み込み"
        elif tier == "distinct":
            amp_txt = "着地や切り返しのたびに胸郭から明確にワンテンポ遅れて胸部が柔らかく大きく追従し"
        else:
            amp_txt = "体幹の動きに対して明確な遅延と重みのある慣性を伴って胸部が豊かに上下へしなり"

        if cond == "sports" or b3_u3 < 0.85:
            contour_txt = "下部の輪郭は安定して保たれたまま、着地時にわずかな下向きのしなりと素早い収束を見せる"
        elif b3_u3 > 1.25 or cond == "none":
            contour_txt = "下部の輪郭が上部よりも深く沈み込み、引き上げ時に上部が軽く張ってから柔らかな反動で丸みを戻す"
        else:
            contour_txt = "下部は適度に支えられつつ、着地で下向きに沈んでから前方向へ穏やかに丸みを帯びて受け止められる"

        settle_txt = (
            "反動は小さく速やかに収まる。"
            if damping_fast
            else "上昇時に柔らかな遅れリバウンドを描き、余韻を残しながら自然に落ち着く。"
        )
        garment_txt = (
            "元の服装のまま、生地の張りや胸元の陰影だけが動きに合わせて自然に変化する。"
            if preserve_garment_text
            else "衣服のしわと胸元の陰影が動きに合わせて自然に追従する。"
        )
        return f"{amp_txt}、{contour_txt}。{settle_txt}{garment_txt}"

    if tier == "minimal":
        amp_clause = (
            "Relative to her ribcage, secondary chest motion stays small and well-contained, "
            "following each torso step with only a subtle delayed dip"
        )
    elif tier == "modest":
        amp_clause = (
            "Body motion shows natural layered inertia: her torso moves first, followed a split second later "
            "by a moderate, smooth downward dip in her bust"
        )
    elif tier == "distinct":
        amp_clause = (
            "Body motion shows distinct delayed soft-tissue inertia: as her torso lands and reverses, "
            "her bust continues downward with a clear delayed follow-through and natural weight"
        )
    else:
        amp_clause = (
            "Body motion shows pronounced, weighty delayed soft-tissue inertia: her torso leads each stride or landing, "
            "while her bust lags visibly behind with deep, fluid downward travel and rebound"
        )

    if cond == "sports" or b3_u3 < 0.85:
        contour_clause = (
            "while the lower contour stays firmly anchored and settles briskly with minimal rebound"
        )
    elif b3_u3 > 1.25 or cond == "none":
        contour_clause = (
            "with the lower contour dipping noticeably deeper than the gently stretching upper chest slope on impact, "
            "then lifting into a soft, delayed upward rebound"
        )
    else:
        contour_clause = (
            "where the lower edge remains softly supported while the upper slope dips downward on impact, "
            "rounds gently forward at the bottom of the motion, and recovers smoothly"
        )

    asym_clause = (
        "Downward landing travel is visibly deeper than the modest upward lift"
        if asym >= 1.20
        else "Downward drop and upward recovery remain balanced and fluid"
    )
    fwd_clause = (
        ", with a brief subtle forward rounding in profile"
        if dz >= 4.0 and cond != "sports"
        else ""
    )
    settle_clause = (
        " with crisp, damped recovery."
        if damping_fast
        else " before trailing into a soft, naturally damped secondary settle."
    )
    garment_clause = (
        " Her existing outfit stays unchanged, showing realistic subtle fabric tension lines and soft moving shadows across the chest."
        if preserve_garment_text
        else " Natural fabric folds and soft moving shadows follow the contour."
    )
    return f"{amp_clause}, {contour_clause}. {asym_clause}{fwd_clause}{settle_clause}{garment_clause}"


def _optional_llm_blend(
    original_prompt: str,
    physics_clause: str,
    language: str,
    llm_base_url: str,
    llm_model: str,
    timeout_s: float = 15.0,
) -> tuple[str | None, str]:
    """Optionally weave physics_clause smoothly into original_prompt via OpenAI-compatible API.

    Security parity with advisor.py:
    - Loopback-only by default (127.0.0.1 / localhost / ::1); remote requires NATUPY_ALLOW_REMOTE_LLM=1
    - NATUPY_LLM_API_KEY sent to non-loopback ONLY if origin is listed in NATUPY_LLM_ALLOWED_ORIGINS
    - Rejects malformed URLs/ports/userinfo; disables redirects & env proxies; enforces wall-clock deadline & 1 MiB cap
    """
    norm_url, bearer, err = resolve_endpoint_policy(
        llm_base_url,
        strip_v1=True,
        allow_remote_env=_LLM_ALLOW_REMOTE_ENV,
        allowed_origins_env=_LLM_ALLOWED_ORIGINS_ENV,
        api_key_env=_LLM_API_KEY_ENV,
    )
    if norm_url is None:
        return (None, f"llm_fallback:{err}")

    url = norm_url + "/v1/chat/completions"
    sys_msg = (
        "You are a concise video prompt editor. Integrate the physical motion description naturally "
        "into the user's video prompt without changing the subject's identity, age, outfit, camera angle, "
        "lighting, or background. Do NOT insert any numbers, units (mm, mL, G), or technical physics terms. "
        "Return ONLY the revised prompt text."
    )
    user_msg = (
        f"Language: {language}\n\n"
        f"Original prompt:\n{original_prompt}\n\n"
        f"Secondary physical motion cue to integrate:\n{physics_clause}"
    )
    payload = {
        "model": llm_model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
    }
    deadline = time.monotonic() + max(0.2, float(timeout_s))
    _, body, post_err = post_json_strict(url, payload, deadline=deadline, bearer_token=bearer)
    if body is None:
        return (None, f"llm_fallback:{post_err or 'transport_or_parse_error'}")

    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return (None, "llm_fallback:invalid_schema")
    msg = choices[0].get("message")
    content = msg.get("content") if isinstance(msg, dict) else None
    if not isinstance(content, str) or not content.strip():
        return (None, "llm_empty")
    return (content.strip(), "llm_ok")


def evaluate_and_inject_prompt(
    prompt: str,
    volume_ml: float = 400.0,
    condition: str = "auto",
    activity: str = "auto",
    *,
    confirm_adult_character: bool = False,
    softness: float = 1.0,
    damping: float = 1.0,
    volume_mode: str = "interpolate",
    fallback_condition: str = "bra",
    fallback_activity: str = "walk",
    preserve_garment_text: bool = True,
    gate_mode: str = "rule",
    llm_base_url: str = "",
    llm_model: str = "",
    allow_male_subjects: bool = False,
) -> dict[str, Any]:
    """Run auto-gate + NatuPy simulation + qualitative visual-prose injection."""
    decision = evaluate_prompt_gate(
        prompt,
        confirm_adult_character=confirm_adult_character,
        activity=activity,
        condition=condition,
        fallback_activity=fallback_activity,
        fallback_condition=fallback_condition,
        allow_male_subjects=allow_male_subjects,
    )
    if not decision.eligible:
        return {
            "prompt": prompt,
            "applied": False,
            "gate_status": decision.status_code,
            "gate_reason": f"{decision.status_code}: {decision.reason}",
            "physics_clause": "",
            "metrics_json": json.dumps(
                {"applied": False, "gate_status": decision.status_code, "reason": decision.reason},
                indent=2,
            ),
            "sim": None,
        }

    if abs(float(volume_ml)) <= 1e-6 and volume_mode != "strict":
        reason_msg = "volume_ml is 0.0 mL; passing prompt through unchanged without physics injection."
        return {
            "prompt": prompt,
            "applied": False,
            "gate_status": "SKIPPED_ZERO_VOLUME",
            "gate_reason": f"SKIPPED_ZERO_VOLUME: {reason_msg}",
            "physics_clause": "",
            "metrics_json": json.dumps(
                {"applied": False, "gate_status": "SKIPPED_ZERO_VOLUME", "volume_ml": 0.0, "reason": reason_msg},
                indent=2,
            ),
            "sim": None,
        }

    sim = simulate_from_activity(
        volume_ml=volume_ml,
        condition=decision.inferred_condition,
        activity=decision.inferred_activity,
        frames=72,
        fps=24.0,
        confirm_adult_character=True,
        softness=softness,
        damping=damping,
        volume_mode=volume_mode,
        sim_fps=120,
    )
    clause = translate_physics_to_visual_prose(
        sim,
        language=decision.language,
        preserve_garment_text=preserve_garment_text,
        subject_style=decision.subject_style,
    )

    sep = "" if decision.language == "ja" else " "
    combined = f"{prompt.rstrip()}{sep}{clause}"
    mode_note = "rule"

    if gate_mode == "rule_plus_llm" and llm_base_url.strip() and llm_model.strip():
        rewritten, llm_status = _optional_llm_blend(
            original_prompt=prompt,
            physics_clause=clause,
            language=decision.language,
            llm_base_url=llm_base_url.strip(),
            llm_model=llm_model.strip(),
        )
        mode_note = llm_status
        if rewritten:
            llm_minor_hit = check_minor_guard(rewritten)
            if llm_minor_hit is not None:
                reason_msg = (
                    f"BLOCKED_LLM_OUTPUT_MINOR_GUARD: LLM rewrite triggered hard adult-only guard "
                    f"({llm_minor_hit}); rejecting rewrite and returning original prompt."
                )
                return {
                    "prompt": prompt,
                    "applied": False,
                    "gate_status": "BLOCKED_LLM_OUTPUT_MINOR_GUARD",
                    "gate_reason": reason_msg,
                    "physics_clause": "",
                    "metrics_json": json.dumps(
                        {
                            "applied": False,
                            "gate_status": "BLOCKED_LLM_OUTPUT_MINOR_GUARD",
                            "reason": reason_msg,
                        },
                        indent=2,
                    ),
                    "sim": None,
                }
            combined = rewritten

    metrics = dict(sim.metrics)
    metrics["applied"] = True
    metrics["gate_status"] = "APPLIED"
    metrics["subject_style"] = decision.subject_style
    metrics["language"] = decision.language
    metrics["injection_mode"] = mode_note

    reason = (
        f"APPLIED ({decision.language}, {mode_note}, act={decision.inferred_activity}, "
        f"cond={decision.inferred_condition}, {volume_ml:g}mL -> N3 dY={sim.metrics['n3_dy_p2p_mm']:.1f}mm)"
    )
    return {
        "prompt": combined,
        "applied": True,
        "gate_status": "APPLIED",
        "gate_reason": reason,
        "physics_clause": clause,
        "metrics_json": json.dumps(metrics, indent=2, ensure_ascii=False),
        "sim": sim,
    }
