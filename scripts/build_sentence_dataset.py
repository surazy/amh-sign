"""Build a large, deduplicated Amharic-sentence -> EthSL-gloss training/eval dataset."""
import argparse
import csv
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
MULTIWORD_DIR = DATA_DIR / "multiword"
OUT_DIR = DATA_DIR / "sentence_translation"

ETHIOPIC_NORM = str.maketrans({
    "ሐ": "ሀ", "ሑ": "ሁ", "ሒ": "ሂ", "ሓ": "ሃ", "ሔ": "ሄ", "ሕ": "ህ", "ሖ": "ሆ",
    "ኀ": "ሀ", "ኁ": "ሁ", "ኂ": "ሂ", "ኃ": "ሃ", "ኄ": "ሄ", "ኅ": "ህ", "ኆ": "ሆ",
    "ሠ": "ሰ", "ሡ": "ሱ", "ሢ": "ሲ", "ሣ": "ሳ", "ሤ": "ሴ", "ሥ": "ስ", "ሦ": "ሶ",
    "ዐ": "አ", "ዑ": "ኡ", "ዒ": "ኢ", "ዓ": "ኣ", "ዔ": "ኤ", "ዕ": "እ", "ዖ": "ኦ",
    "ፀ": "ጸ", "ፁ": "ጹ", "ፂ": "ጺ", "ፃ": "ጻ", "ፄ": "ጼ", "ፅ": "ጽ", "ፆ": "ጾ",
})


def norm_text(s: str) -> str:
    return " ".join(unicodedata.normalize("NFC", s).split())


def norm_homophones(s: str) -> str:
    return s.translate(ETHIOPIC_NORM)


def strip_punct(s: str) -> str:
    return norm_text(re.sub(r"[።፣፤፥፦፧፨?!.,;:\"()\[\]]+", " ", s))


def load_vocab_set() -> set[str]:
    with (DATA_DIR / "vocabulary.csv").open("r", encoding="utf-8-sig") as f:
        return {norm_text(r["word"]) for r in csv.DictReader(f) if r.get("word")}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# Semantic slots grounded in real 1,611 EthSL vocabulary (word -> canonical target lemma & vocab_key)
SUBJECTS = [
    # (raw_form, ethsl_target, vocab_key, person_type)
    ("እኔ", "እኔ", "አኔ", "1sg"),
    ("አባቴ", "አባቴ", "አባት", "3sgm"),
    ("እናቴ", "እናቴ", "እናት", "3sgf"),
    ("ወንድሜ", "ወንድሜ", "ወንድም", "3sgm"),
    ("እህቴ", "እህቴ", "እህት", "3sgf"),
    ("ጓደኛዬ", "ጓደኛዬ", "ጓደኛ", "3sgm"),
    ("ልጄ", "ልጄ", "ልጅ", "3sgm"),
    ("አንተ", "አንተ", "አንተ", "2sgm"),
    ("እኛ", "እኛ", "እኛ", "1pl"),
    ("ተማሪው", "ተማሪ", "ተማሪ", "3sgm"),
    ("ሐኪሙ", "ሀኪም", "ሐኪም", "3sgm"),
    ("ሕፃኑ", "ህጻን", "ልጅ", "3sgm"),
    ("ሠራተኛው", "ሰራተኛ", "ሠራተኛ", "3sgm"),
    ("ልጆች", "ልጆች", "ልጆች", "3pl"),
    ("ሰዎች", "ሰዎች", "ሰዎች", "3pl"),
    ("ወላጆቼ", "ወላጅ", "ወላጅ", "3pl"),
]

# Subject pro-drop forms: (pro_pronoun, vocab_key, person_type, copula, verb_like, verb_want, verb_go, verb_buy, verb_see, verb_eat)
CONJUGATIONS = {
    "1sg": ("እኔ", "አኔ", "ነኝ", "እወዳለሁ", "እፈልጋለሁ", "እሄዳለሁ", "እገዛለሁ", "አያለሁ", "በላሁ"),
    "1pl": ("እኛ", "እኛ", "ነን", "እንወዳለን", "እንፈልጋለን", "እንሄዳለን", "እንገዛለን", "እናያለን", "በላን"),
    "2sgm": ("አንተ", "አንተ", "ነህ", "ትወዳለህ", "ትፈልጋለህ", "ትሄዳለህ", "ትገዛለህ", "ታያለህ", "በላህ"),
    "3sgm": ("እሱ", "ወንድ", "ነው", "ይወዳል", "ይፈልጋል", "ይሄዳል", "ይገዛል", "ያያል", "በላ"),
    "3sgf": ("እሷ", "ሴት", "ናት", "ትወዳለች", "ትፈልጋለች", "ትሄዳለች", "ትገዛለች", "ታያለች", "በላች"),
    "3pl": ("እነሱ", "ሰዎች", "ናቸው", "ይወዳሉ", "ይፈልጋሉ", "ይሄዳሉ", "ይገዛሉ", "ያያሉ", "በሉ"),
}

# (raw_surface_forms, ethsl_target, vocab_key)
FOODS = [
    (["እንጀራ", "እንጀራውን"], "እንጀራ", "እንጀራ"),
    (["ማር", "ማርን"], "ማር", "ማር"),
    (["ወተት", "ወተቱን"], "ወተት", "ወተት"),
    (["ውሃ", "ውሃውን"], "ውሃ", "ውሃ"),
    (["ቡና", "ቡናውን"], "ቡና", "ቡና"),
    (["ሻይ", "ሻዩን"], "ሻይ", "ሻይ"),
    (["ሩዝ", "ሩዙን"], "ሩዝ", "ሩዝ"),
    (["ፓስታ", "ፓስታውን"], "ፓስታ", "ፓስታ"),
    (["ድንች", "ድንቾችን", "ድንቹን"], "ድንች", "ድንች"),
    (["ቲማቲም", "ቲማቲሞችን"], "ቲማቲም", "ቲማቲም"),
    (["ሽንኩርት", "ሸንኩርት", "ሽንኩርቱን"], "ሸንኩርት", "ሸንኩርት"),
    (["ጎመን", "ጎመኑን"], "ጎመን", "ጎመን"),
    (["ሎሚ", "ሎሚውን"], "ሎሚ", "ሎሚ"),
    (["ሙዝ", "ሙዞችን", "ሙዙን"], "ሙዝ", "ሙዝ"),
    (["ፖም", "ፖሞችን", "ፖሙን"], "ፖም", "ፖም"),
    (["ፓፓያ", "ፓፓያውን"], "ፓፓያ", "ፓፓያ"),
    (["ስኳር", "ስኳሩን"], "ስኳር", "ስኳር"),
    (["ሥጋ", "ስጋ", "ሥጋውን"], "ስጋ", "ሥጋ"),
    (["ዶሮ", "ዶሮውን"], "ዶሮ", "ዶሮ"),
    (["ዓሣ", "ዓሳ", "ዓሳውን"], "አሳ", "ዓሳ"),
    (["እንቁላል", "እንቁላሎችን"], "እንቁላል", "እንቁላል"),
    (["ሾርባ", "ሾርባውን"], "ሾርባ", "ሾርባ"),
    (["ሳምቡሳ", "ሳምቡሳውን"], "ሳምቡሳ", "ሳምቡሳ"),
    (["እርጎ", "እርጎውን"], "እርጎ", "እርጎ"),
    (["ፍሬ", "ፍሬዎችን"], "ፍሬ", "ፍሬ"),
    (["ምግብ", "ምግቡን"], "ምግብ", "ምግብ"),
]

PLACES = [
    (["ቤት", "ቤቱ"], "ቤት", "ቤት"),
    (["ሆቴል", "ሆቴሉ"], "ሆቴል", "ሆቴል"),
    (["ሆስፒታል", "ሆስፒታሉ"], "ሆስፒታል", "ሆስፒታል"),
    (["ገበያ", "ገበያው"], "ገበያ", "ገበያ"),
    (["ሱቅ", "ሱቁ"], "ሱቅ", "ሱቅ"),
    (["ሱፐርማርኬት"], "ሱፐርማርኬት", "ሱፐርማርኬት"),
    (["ቢሮ", "ቢሮው"], "ቢሮ", "ቢሮ"),
    (["ባንክ", "ባንኩ"], "ባንክ", "ባንክ"),
    (["መስጊድ", "መስጊዱ"], "መስጊድ", "መስጊድ"),
    (["ቤተ ክርስቲያን"], "ቤተ ክርስቲያን", "ቤተ ክርስቲያን"),
    (["ፍርድ ቤት"], "ፍርድ ቤት", "ፍርድ ቤት"),
    (["ምግብ ቤት"], "ምግብ ቤት", "ምግብ ቤት"),
    (["አየር ማረፊያ"], "አየር ማረፊያ", "አየር ማረፊያ"),
    (["ባቡር ጣቢያ"], "ባቡር ጣቢያ", "ባቡር ጣቢያ"),
    (["ከተማ", "ከተማው"], "ከተማ", "ከተማ"),
    (["ገጠር"], "ገጠር", "ገጠር"),
    (["መንደር", "መንደሩ"], "መንደር", "መንደር"),
    (["ኮሌጅ", "ኮሌጁ"], "ኮሌጅ", "ኮሌጅ"),
    (["ዩኒቨርሲቲ"], "ዩኒቨርሲቲ", "ዩኒቨርሲቲ"),
    (["ክፍል", "ክፍሉ"], "ክፍል", "ክፍል"),
    (["ቤተ መፃህፍት"], "ቤተ መጻህፍት", "ቤተ መፃህፍት"),
]

OBJECTS = [
    (["መጽሐፍ", "መጽሐፉን", "መጽሐፎችን"], "መጽሀፍ", "መጽሐፍ"),
    (["ብዕር", "ብዕሩን"], "ብእር", "ብዕር"),
    (["እርሳስ", "እርሳሱን"], "እርሳስ", "እርሳስ"),
    (["ወረቀት", "ወረቀቱን"], "ወረቀት", "ወረቀት"),
    (["ቦርሳ", "ቦርሳውን", "ቦርሳዎችን"], "ቦርሳ", "ቦርሳ"),
    (["ስልክ", "ስልኩን"], "ስልክ", "ስልክ"),
    (["መኪና", "መኪናውን", "መኪናዎችን"], "መኪና", "መኪና"),
    (["ብስክሌት", "ብስክሌቱን"], "ብስክሌት", "ብስክሌት"),
    (["ቁልፍ", "ቁልፉን"], "ቁልፍ", "ቁልፍ"),
    (["በር", "በሩን"], "በር", "በር"),
    (["መስኮት", "መስኮቱን"], "መስኮት", "መስኮት"),
    (["ወንበር", "ወንበሩን"], "ወንበር", "ወንበር"),
    (["ዴስክ", "ዴስኩን"], "ዴስክ", "ዴስክ"),
    (["ልብስ", "ልብሱን", "ልብሶችን"], "ልብስ", "ልብስ"),
    (["ጫማዎች", "ጫማዎቹን"], "ጫማዎች", "ጫማዎች"),
    (["ኮፍያ", "ኮፍያውን"], "ኮፍያ", "ኮፍያ"),
    (["ባንዲራ", "ባንዲራው"], "ባንዲራ", "ባንዲራ"),
    (["አበባ", "አበባውን", "አበቦችን"], "አበባ", "አበባ"),
    (["ዛፍ", "ዛፉን", "ዛፎችን"], "ዛፍ", "ዛፍ"),
    (["ኳስ", "ኳሱን"], "ኳስ", "ኳስ"),
    (["ላፕቶፕ", "ላፕቶፑን"], "ላፕቶፕ", "ላፕቶፕ"),
    (["ካሜራ", "ካሜራውን"], "ካሜራ", "ካሜራ"),
    (["ሳጥን", "ሳጥኑን"], "ሳጥን", "ሳጥን"),
    (["ቢላዋ", "ቢላዋውን"], "ቢላዋ", "ቢላዋ"),
    (["ሹካ", "ሹካውን"], "ሹካ", "ሹካ"),
    (["ማንኪያ", "ማንኪያውን"], "ማንኪያ", "ማንኪያ"),
]

ANIMALS = [
    (["አንበሳ", "አንበሳውን"], "አንበሳ", "አንበሳ"),
    (["ውሻ", "ውሻውን"], "ውሻ", "ውሻ"),
    (["ድመት", "ድመቷን"], "ድመት", "ድመት"),
    (["ፈረስ", "ፈረሱን"], "ፈረስ", "ፈረስ"),
    (["ላም", "ላሟን"], "ላም", "ላም"),
    (["ወፍ", "ወፎችን"], "ወፍ", "ወፍ"),
    (["ዝሆን", "ዝሆኑን"], "ዝሆን", "ዝሆን"),
    (["ቀበሮ", "ቀበሮውን"], "ቀበሮ", "ቀበሮ"),
    (["ግመል", "ግመሉን"], "ግመል", "ግመል"),
    (["አህያ", "አህያውን"], "አህያ", "አህያ"),
    (["ፍየል", "ፍየሎችን"], "ፍየል", "ፍየል"),
    (["በጎች", "በጎቹን"], "በጎች", "በጎች"),
    (["ጦጣ", "ጦጣውን"], "ጦጣ", "ጦጣ"),
]

COLORS = [
    ("አረንጓዴ", "አረንጓዴ"),
    ("ቢጫ", "ቢጫ"),
    ("ቀይ", "ቀይ"),
    ("ነጭ", "ነጭ"),
    ("ጥቁር", "ጥቁር"),
    ("ሰማያዊ", "ሰማያዊ"),
    ("ብናማ", "ብናማ"),
]

ADJECTIVES = [
    # (raw_amharic, ethsl_target, vocab_key, category)
    ("ትልቅ", "ትልቅ", "ትልቅ", "size"),
    ("ትንሽ", "ትንሽ", "ትንሽ", "size"),
    ("ረጅም", "ረጅም", "ረጅም", "size"),
    ("አጭር", "አጭር", "አጭር", "size"),
    ("ወፍራም", "ወፍራም", "ወፍራም", "person_desc"),
    ("ቀጭን", "ቀጭን", "ቀጭን", "person_desc"),
    ("ጥሩ", "ጥሩ", "ጥሩ", "quality"),
    ("መልካም", "መልካም", "መልካም", "quality"),
    ("ደስተኛ", "ደስተኛ", "ደስተኛ", "person_desc"),
    ("ታማኝ", "ታማኝ", "ታማኝ", "person_desc"),
    ("ብልህ", "ብልህ", "ብልህ", "person_desc"),
    ("ትሁት", "ትሁት", "ትሁት", "person_desc"),
    ("ሀብታም", "ሀብታም", "ሀብታም", "person_desc"),
    ("ንጹሕ", "ንጽህ", "ንጹህ", "quality"),
    ("አዲስ", "አዲስ", "አዲስ", "thing_desc"),
    ("አሮጌ", "አሮጌ", "አሮጌ", "thing_desc"),
    ("ቀላል", "ቀላል", "ቀላል", "thing_desc"),
    ("ከባድ", "ከባድ", "ከባድ", "thing_desc"),
    ("ርካሽ", "ርካሽ", "ርካሽ", "thing_desc"),
    ("ውብ", "ውብ", "ውብ", "quality"),
    ("ቆንጆ", "ቆንጆ", "ቆንጆ", "quality"),
    ("ጠንካራ", "ጠንካራ", "ጠንካራ", "quality"),
    ("ባዶ", "ባዶ", "ባዶ", "place_desc"),
    ("ሙሉ", "ሙሉ", "ሙሉ", "place_desc"),
    ("ጠባብ", "ጠባብ", "ጠባብ", "place_desc"),
]

TIMES = ["ዛሬ", "ትላንትና", "ጠዋት", "ምሽት", "ሁልጊዜ", "በቅርቡ"]

PROFESSIONS = [
    ("ሐኪም", "ሀኪም", "ሐኪም"),
    ("ተማሪ", "ተማሪ", "ተማሪ"),
    ("ሠራተኛ", "ሰራተኛ", "ሠራተኛ"),
    ("ዳኛ", "ዳኛ", "ዳኛ"),
    ("ፖሊስ", "ፖሊስ", "ፖሊስ"),
    ("መሪ መምህር", "መሪ መምህር", "መሪ መምህር"),
]

COMPOUND_VERBS = [
    # (amharic_conjugated, ethsl_phrase, vocab_units, person, is_infinitive)
    ("ትጸልያለች", "ጸሎት ታደርጋለች", ["ጸልዩ"], "3sgf", False),
    ("ይጸልያል", "ጸሎት ያደርጋል", ["ጸልዩ"], "3sgm", False),
    ("እጸልያለሁ", "ጸሎት አደርጋለሁ", ["ጸልዩ"], "1sg", False),
    ("መጸለይ", "ጸሎት ማድረግ", ["ጸልዩ"], None, True),
    ("ትዝናናለች", "መዝናናት ታደርጋለች", ["መዝናኛ"], "3sgf", False),
    ("ይዝናናል", "መዝናናት ያደርጋል", ["መዝናኛ"], "3sgm", False),
    ("እዝናናለሁ", "መዝናናት አደርጋለሁ", ["መዝናኛ"], "1sg", False),
    ("መዝናናት", "መዝናናት", ["መዝናኛ"], None, True),
    ("ትደግፋለች", "ድጋፍ ትሰጣለች", ["ድጋፍ", "መስጠተ"], "3sgf", False),
    ("ይደግፋል", "ድጋፍ ይሰጣል", ["ድጋፍ", "መስጠተ"], "3sgm", False),
    ("እደግፋለሁ", "ድጋፍ እሰጣለሁ", ["ድጋፍ", "መስጠተ"], "1sg", False),
    ("ትሠራለች", "ስራ ትሰራለች", ["ሥራ"], "3sgf", False),
    ("ይሠራል", "ስራ ይሰራል", ["ሥራ"], "3sgm", False),
    ("እሠራለሁ", "ስራ እሰራለሁ", ["ሥራ"], "1sg", False),
]

IMPERATIVES = [
    # (verb_surface, noun_pool, verb_vocab_key)
    ("ግዛ", FOODS + OBJECTS, "ግዛ"),
    ("ክፈት", [o for o in OBJECTS if o[1] in ("በር", "መስኮት", "መጽሀፍ", "ቦርሳ", "ሳጥን", "ላፕቶፕ")], "ክፈት"),
    ("ተመልከት", ANIMALS + OBJECTS + PLACES, "ተመልከት"),
    ("ውሰድ", OBJECTS + FOODS, "መውሰድ"),
    ("አንብብ", [o for o in OBJECTS if o[1] in ("መጽሀፍ", "ወረቀት")], "ያንብቡ"),
    ("ጠብቅ", ANIMALS + OBJECTS, "መጠበቅ"),
    ("አጠብ", [o for o in OBJECTS if o[1] in ("ልብስ", "መኪና", "ሳጥን", "ማንኪያ", "ሹካ", "ቢላዋ")], "ማጠብ"),
]


def add_item(pool: dict[str, dict], blocklist: set[str], amharic: str, target_text: str,
             lexical_units: list[str], family: str, rule_tags: list[str], vset: set[str]):
    am = norm_text(amharic)
    tgt = norm_text(target_text)
    if am in blocklist or tgt in blocklist:
        return
    if not lexical_units:
        return
    for u in lexical_units:
        if u not in vset:
            raise ValueError(f"Vocabulary key {u!r} missing from vocabulary.csv (sentence: {am!r})")
    if am not in pool:
        pool[am] = {
            "amharic": am,
            "target_text": tgt,
            "lexical_units": lexical_units,
            "family": family,
            "rule_tags": sorted(set(rule_tags)),
        }


def build_candidates(vset: set[str], blocklist: set[str]) -> list[dict]:
    pool: dict[str, dict] = {}
    puncts = ["።", "።", "።", ""]

    # 1. Subject + Object + Verb (Likes / Wants / Sees) + Object/Plural stripping
    all_nouns = FOODS + OBJECTS + ANIMALS
    for subj_raw, subj_tgt, subj_key, person in SUBJECTS:
        _, _, cop, v_like, v_want, _, _, v_see, _ = CONJUGATIONS[person]
        for surf_forms, obj_tgt, obj_key in all_nouns:
            for surf in surf_forms:
                tags = ["strip_punct"]
                if surf != obj_tgt:
                    tags.append("object_or_plural_stem")
                if norm_homophones(subj_raw) != subj_raw or norm_homophones(surf) != surf:
                    tags.append("homophone_norm")
                for verb_raw in (v_like, v_want, v_see):
                    v_key = "ፍቅር" if verb_raw == v_like else ("መፈለግ" if verb_raw == v_want else "ማየት")
                    # Without explicit pronoun -> keep subj
                    add_item(pool, blocklist, f"{subj_raw} {surf} {verb_raw}።", f"{subj_tgt} {obj_tgt} {verb_raw}", [subj_key, obj_key, v_key], "sov_inflection", tags, vset)
                    # With intensity adverb በጣም
                    if verb_raw == v_like:
                        add_item(pool, blocklist, f"{subj_raw} {surf} በጣም {verb_raw}።", f"{subj_tgt} {obj_tgt} በጣም {verb_raw}", [subj_key, obj_key, "በጣም", v_key], "sov_intensifier", tags, vset)

    # 2. Pro-drop subject recovery (e.g., "ዳቦ በላሁ።" -> "እኔ ዳቦ በላሁ")
    for person in ("1sg", "1pl", "2sgm"):
        pro, pro_key, cop, v_like, v_want, v_go, v_buy, v_see, v_eat = CONJUGATIONS[person]
        for surf_forms, obj_tgt, obj_key in FOODS + OBJECTS:
            for surf in surf_forms[:2]:
                tags = ["pro_drop", "strip_punct"]
                if surf != obj_tgt:
                    tags.append("object_or_plural_stem")
                if norm_homophones(surf) != surf:
                    tags.append("homophone_norm")
                for verb_raw, v_key in ((v_like, "ፍቅር"), (v_want, "መፈለግ"), (v_buy, "ግዛ"), (v_see, "ማየት")):
                    add_item(pool, blocklist, f"{surf} {verb_raw}።", f"{pro} {obj_tgt} {verb_raw}", [pro_key, obj_key, v_key], "pro_drop_sov", tags, vset)
                if obj_key in {f[2] for f in FOODS}:
                    add_item(pool, blocklist, f"{surf} {v_eat}።", f"{pro} {obj_tgt} {v_eat}", [pro_key, obj_key, "መመገብ"], "pro_drop_eat", tags, vset)
        for adj_raw, adj_tgt, adj_key, cat in ADJECTIVES:
            if cat in ("person_desc", "quality"):
                tags = ["pro_drop", "strip_punct"]
                if adj_raw != adj_tgt:
                    tags.append("homophone_norm")
                add_item(pool, blocklist, f"{adj_raw} {cop}።", f"{pro} {adj_tgt} {cop}", [pro_key, adj_key, "ነው"], "pro_drop_copula", tags, vset)

    # 3. Directional adposition "ወደ" drop + time fronting (e.g. "ዛሬ ወደ ሆቴል እሄዳለሁ።" -> "እኔ ዛሬ ሆቴል እሄዳለሁ")
    for place_forms, pl_tgt, pl_key in PLACES:
        for subj_raw, subj_tgt, subj_key, person in SUBJECTS[:11]:
            pro, pro_key, _, _, _, v_go, _, _, _ = CONJUGATIONS[person]
            for tm in TIMES[:5]:
                # Subject + Time + ወደ + Place -> Time + Subject + Place (or Subject + Time + Place)
                add_item(pool, blocklist, f"{tm} ወደ {pl_tgt} {v_go}።", f"{pro} {tm} {pl_tgt} {v_go}" if person in ("1sg", "1pl", "2sgm") else f"{tm} {pl_tgt} {v_go}",
                         ([pro_key] if person in ("1sg", "1pl", "2sgm") else []) + [tm, pl_key, "ሂድ"],
                         "drop_wede_pro", (["pro_drop"] if person in ("1sg", "1pl", "2sgm") else []) + ["drop_wede", "strip_punct"], vset)
                add_item(pool, blocklist, f"{subj_raw} {tm} ወደ {pl_tgt} {v_go}።", f"{tm} {subj_tgt} {pl_tgt} {v_go}",
                         [tm, subj_key, pl_key, "ሂድ"], "drop_wede_time_front", ["drop_wede", "time_front", "strip_punct"], vset)
                add_item(pool, blocklist, f"{subj_raw} ወደ {pl_tgt} {v_go}።", f"{subj_tgt} {pl_tgt} {v_go}",
                         [subj_key, pl_key, "ሂድ"], "drop_wede_subj", ["drop_wede", "strip_punct"], vset)

    # 4. Compound light verbs & infinitives ("ትጸልያለች" -> "ጸሎት ታደርጋለች", "መጸለይ ትወዳለች" -> "ጸሎት ማድረግ ትወዳለች")
    for cv_raw, cv_tgt, cv_keys, person, is_inf in COMPOUND_VERBS:
        if not is_inf:
            for subj_raw, subj_tgt, subj_key, s_person in SUBJECTS:
                if s_person == person:
                    add_item(pool, blocklist, f"{subj_raw} {cv_raw}።", f"{subj_tgt} {cv_tgt}",
                             [subj_key] + cv_keys, "compound_verb", ["compound_light_verb", "strip_punct"], vset)
                    for tm in TIMES[:4]:
                        add_item(pool, blocklist, f"{subj_raw} {tm} {cv_raw}።", f"{tm} {subj_tgt} {cv_tgt}",
                                 [tm, subj_key] + cv_keys, "compound_verb_time", ["compound_light_verb", "time_front", "strip_punct"], vset)
            if person in ("1sg",):
                add_item(pool, blocklist, f"{cv_raw}።", f"እኔ {cv_tgt}", ["አኔ"] + cv_keys, "compound_verb_pro", ["compound_light_verb", "pro_drop", "strip_punct"], vset)
        else:
            for subj_raw, subj_tgt, subj_key, s_person in SUBJECTS:
                _, _, _, v_like, v_want, _, _, _, _ = CONJUGATIONS[s_person]
                add_item(pool, blocklist, f"{subj_raw} {cv_raw} {v_like}።", f"{subj_tgt} {cv_tgt} {v_like}",
                         [subj_key] + cv_keys + ["ፍቅር"], "compound_inf_like", ["compound_light_verb", "strip_punct"], vset)
                add_item(pool, blocklist, f"{subj_raw} {cv_raw} {v_want}።", f"{subj_tgt} {cv_tgt} {v_want}",
                         [subj_key] + cv_keys + ["መፈለግ"], "compound_inf_want", ["compound_light_verb", "strip_punct"], vset)

    # 5. List & conjunction splitting ("A፣ Bና C" -> "A B C")
    color_triples = []
    for i in range(len(COLORS)):
        for j in range(len(COLORS)):
            for k in range(len(COLORS)):
                if len({i, j, k}) == 3:
                    color_triples.append((COLORS[i], COLORS[j], COLORS[k]))
    for obj_forms, obj_tgt, obj_key in [o for o in OBJECTS if o[1] in ("ባንዲራ", "ልብስ", "መኪና", "ቦርሳ", "ኳስ", "ኮፍያ", "ጫማዎች", "አበባ")]:
        for (c1, k1), (c2, k2), (c3, k3) in color_triples[:35]:
            add_item(pool, blocklist, f"{obj_tgt} {c1}፣ {c2}ና {c3} ነው።", f"{obj_tgt} {c1} {c2} {c3} ነው",
                     [obj_key, k1, k2, k3, "ነው"], "list_color_na", ["list_na_split", "strip_punct"], vset)
            add_item(pool, blocklist, f"የእኛ {obj_tgt} {c1}፣ {c2} እና {c3} ነው።", f"የእኛ {obj_tgt} {c1} {c2} {c3} ነው",
                     ["የእኛ", obj_key, k1, k2, k3, "ነው"], "list_color_ena", ["list_na_split", "strip_punct"], vset)
    for subj_raw, subj_tgt, subj_key, person in SUBJECTS[:10]:
        _, _, _, v_like, v_want, _, _, _, _ = CONJUGATIONS[person]
        for idx in range(0, len(FOODS) - 2):
            f1, f2, f3 = FOODS[idx], FOODS[idx + 1], FOODS[(idx + 2) % len(FOODS)]
            add_item(pool, blocklist, f"{subj_raw} {f1[1]}፣ {f2[1]}ና {f3[1]} {v_like}።",
                     f"{subj_tgt} {f1[1]} {f2[1]} {f3[1]} {v_like}",
                     [subj_key, f1[2], f2[2], f3[2], "ፍቅር"], "list_food_na", ["list_na_split", "strip_punct"], vset)

    # 6. Professions, Possessives & Adjective Copulas ("ወንድሜ ሐኪም ነው።" -> "ወንድሜ ሀኪም ነው")
    for subj_raw, subj_tgt, subj_key, person in SUBJECTS[:10]:
        if person in ("3sgm", "3sgf", "1sg", "2sgm"):
            cop = CONJUGATIONS[person][2]
            for p_raw, p_tgt, p_key in PROFESSIONS:
                tags = ["strip_punct"]
                if p_raw != p_tgt:
                    tags.append("homophone_norm")
                add_item(pool, blocklist, f"{subj_raw} {p_raw} {cop}።", f"{subj_tgt} {p_tgt} {cop}",
                         [subj_key, p_key, "ነው"], "profession_copula", tags, vset)
            for adj_raw, adj_tgt, adj_key, cat in ADJECTIVES:
                if cat in ("person_desc", "quality", "size"):
                    tags = ["strip_punct"]
                    if adj_raw != adj_tgt:
                        tags.append("homophone_norm")
                    add_item(pool, blocklist, f"{subj_raw} {adj_raw} {cop}።", f"{subj_tgt} {adj_tgt} {cop}",
                             [subj_key, adj_key, "ነው"], "person_adj_copula", tags, vset)
                    add_item(pool, blocklist, f"{subj_raw} {adj_raw} አይደለም።", f"{subj_tgt} {adj_tgt} አይደለም",
                             [subj_key, adj_key, "አይደለም"], "negation_copula", tags + ["negation"], vset)

    for pl_forms, pl_tgt, pl_key in PLACES:
        for pl_raw in pl_forms:
            for adj_raw, adj_tgt, adj_key, cat in ADJECTIVES:
                if cat in ("place_desc", "size", "quality"):
                    tags = ["strip_punct"]
                    if pl_raw != pl_tgt:
                        tags.append("object_or_plural_stem")
                    if adj_raw != adj_tgt:
                        tags.append("homophone_norm")
                    add_item(pool, blocklist, f"{pl_raw} {adj_raw} ነው።", f"{pl_tgt} {adj_tgt} ነው",
                             [pl_key, adj_key, "ነው"], "place_adj_copula", tags, vset)

    # 7. WH Questions & Negatives (strip ? / preserve EthSL WH form)
    for subj_raw, subj_tgt, subj_key, person in SUBJECTS[:12]:
        cop = CONJUGATIONS[person][2]
        v_want = CONJUGATIONS[person][4]
        if person in ("3sgm", "3sgf", "3pl"):
            add_item(pool, blocklist, f"{subj_raw} የት {cop}?", f"{subj_tgt} የት {cop}", [subj_key, "ነው"], "wh_where", ["wh_question", "strip_punct"], vset)
            add_item(pool, blocklist, f"{subj_raw} እንዴት {cop}?", f"{subj_tgt} እንዴት {cop}", [subj_key, "እንዴት", "ነው"], "wh_how", ["wh_question", "strip_punct"], vset)
            add_item(pool, blocklist, f"{subj_raw} ምን {v_want}?", f"{subj_tgt} ምን {v_want}", [subj_key, "ምን", "መፈለግ"], "wh_what", ["wh_question", "strip_punct"], vset)
            add_item(pool, blocklist, f"{subj_raw} መቼ መጣ?", f"{subj_tgt} መቼ መጣ", [subj_key, "መቼ", "መጣ"], "wh_when", ["wh_question", "strip_punct"], vset)

    for obj_forms, obj_tgt, obj_key in OBJECTS + FOODS:
        add_item(pool, blocklist, f"ይህ {obj_tgt} ስንት ነው?", f"{obj_tgt} ስንት ነው", [obj_key, "ስንት", "ነው"], "wh_how_much", ["wh_question", "drop_dem", "strip_punct"], vset)
        add_item(pool, blocklist, f"{obj_tgt} አለ?", f"{obj_tgt} አለ", [obj_key, "አለ"], "yesno_exist", ["strip_punct"], vset)
        add_item(pool, blocklist, f"ምንም {obj_tgt} የለም።", f"{obj_tgt} ምንም የለም", [obj_key, "ምንም", "አይደለም"], "neg_nothing", ["negation", "strip_punct"], vset)

    # 8. Imperatives / Multiword Commands (expanded from motion-practice patterns)
    for verb_surf, item_pool, verb_key in IMPERATIVES:
        for item_forms, it_tgt, it_key in item_pool:
            for raw_it in item_forms[:2]:
                tags = ["strip_punct"]
                if raw_it != it_tgt:
                    tags.append("object_or_plural_stem")
                if norm_homophones(raw_it) != raw_it:
                    tags.append("homophone_norm")
                add_item(pool, blocklist, f"{raw_it} {verb_surf}።", f"{it_tgt} {verb_surf}", [it_key, verb_key], "imperative_2w", tags, vset)
                for tm in TIMES[:6]:
                    add_item(pool, blocklist, f"{tm} {raw_it} {verb_surf}።", f"{tm} {it_tgt} {verb_surf}", [tm, it_key, verb_key], "imperative_time", tags + ["time_front"], vset)

    for pl_forms, pl_tgt, pl_key in PLACES:
        add_item(pool, blocklist, f"ወደ {pl_tgt} ሂድ።", f"{pl_tgt} ሂድ", [pl_key, "ሂድ"], "imperative_place_go", ["drop_wede", "strip_punct"], vset)
        add_item(pool, blocklist, f"ከ{pl_tgt} ውጣ።", f"{pl_tgt} ውጣ", [pl_key, "ውጣ"], "imperative_place_out", ["drop_ke", "strip_punct"], vset)
        add_item(pool, blocklist, f"ወደ {pl_tgt} ግባ።", f"{pl_tgt} ግባ", [pl_key, "ግባ"], "imperative_place_in", ["drop_wede", "strip_punct"], vset)
        for tm in TIMES[:6]:
            add_item(pool, blocklist, f"{tm} ወደ {pl_tgt} ሂድ።", f"{tm} {pl_tgt} ሂድ", [tm, pl_key, "ሂድ"], "imperative_place_time", ["drop_wede", "time_front", "strip_punct"], vset)

    # 9. Infinitive Action + Want/Like ("መጽሐፍ ማንበብ እወዳለሁ።" -> "እኔ መጽሀፍ ማንበብ እወዳለሁ")
    inf_pairs = [
        ("መጽሐፍ ማንበብ", "መጽሀፍ ማንበብ", ["መጽሐፍ", "ያንብቡ"]),
        ("ደብዳቤ መጻፍ", "ደብዳቤ መጻፍ", ["ደብዳቤ", "መጻፍ"]),
        ("አማርኛ መማር", "አማርኛ መማር", ["አማርኛ", "ይማሩ"]),
        ("እንግሊዝኛ መማር", "እንግሊዝኛ መማር", ["እንግሊዝኛ", "ይማሩ"]),
        ("የምልክት ቋንቋ መማር", "የምልክት ቋንቋ መማር", ["የምልክት ቋንቋ", "ይማሩ"]),
        ("ምግብ ማዘጋጀት", "ምግብ ማዘጋጀት", ["ምግብ ማዘጋጀት"]),
        ("አንበሳ ማየት", "አንበሳ ማየት", ["አንበሳ", "ማየት"]),
        ("ዝሆን ማየት", "ዝሆን ማየት", ["ዝሆን", "ማየት"]),
        ("ሙዚቃ መስማት", "ሙዚቃ መስማት", ["ሙዚቃ", "መስማት"]),
        ("መኪና መንዳት", "መኪና መንዳት", ["መኪና", "መንዳት"]),
        ("ኳስ መጫወት", "ኳስ መጫወት", ["ኳስ", "ተጫወተ"]),
        ("ስልክ መደወል", "ስልክ መደወል", ["ስልክ", "ደወል"]),
    ]
    for subj_raw, subj_tgt, subj_key, person in SUBJECTS[:10]:
        pro, pro_key, _, v_like, v_want, _, _, _, _ = CONJUGATIONS[person]
        for inf_raw, inf_tgt, inf_keys in inf_pairs:
            tags = ["strip_punct"] + (["homophone_norm"] if inf_raw != inf_tgt else [])
            add_item(pool, blocklist, f"{subj_raw} {inf_raw} {v_like}።", f"{subj_tgt} {inf_tgt} {v_like}", [subj_key] + inf_keys + ["ፍቅር"], "inf_clause_subj", tags, vset)
            add_item(pool, blocklist, f"{subj_raw} {inf_raw} {v_want}።", f"{subj_tgt} {inf_tgt} {v_want}", [subj_key] + inf_keys + ["መፈለግ"], "inf_clause_want", tags, vset)
            if person in ("1sg", "1pl"):
                add_item(pool, blocklist, f"{inf_raw} {v_like}።", f"{pro} {inf_tgt} {v_like}", [pro_key] + inf_keys + ["ፍቅር"], "inf_clause_pro", tags + ["pro_drop"], vset)

    # 10. Verbal negation ("አልወድም" / "አልፈልግም" / "አልሄድም")
    neg_verbs = {
        "1sg": ("እኔ", "አኔ", "አልወድም", "አልፈልግም", "አልሄድም"),
        "1pl": ("እኛ", "እኛ", "አንወድም", "አንፈልግም", "አንሄድም"),
        "2sgm": ("አንተ", "አንተ", "አትወድም", "አትፈልግም", "አትሄድም"),
        "3sgm": ("እሱ", "ወንድ", "አይወድም", "አይፈልግም", "አይሄድም"),
        "3sgf": ("እሷ", "ሴት", "አትወድም", "አትፈልግም", "አትሄድም"),
        "3pl": ("እነሱ", "ሰዎች", "አይወዱም", "አይፈልጉም", "አይሄዱም"),
    }
    for subj_raw, subj_tgt, subj_key, person in SUBJECTS[:12]:
        pro, pro_key, n_like, n_want, n_go = neg_verbs[person]
        for surf_forms, obj_tgt, obj_key in FOODS + OBJECTS[:15]:
            surf = surf_forms[0]
            tags = ["negation", "strip_punct"] + (["homophone_norm"] if norm_homophones(surf) != surf else [])
            add_item(pool, blocklist, f"{subj_raw} {surf} {n_like}።", f"{subj_tgt} {obj_tgt} {n_like}", [subj_key, obj_key, "ፍቅር", "አይደለም"], "neg_sov", tags, vset)
            add_item(pool, blocklist, f"{subj_raw} {surf} {n_want}።", f"{subj_tgt} {obj_tgt} {n_want}", [subj_key, obj_key, "መፈለግ", "አይደለም"], "neg_sov_want", tags, vset)
            if person in ("1sg", "1pl"):
                add_item(pool, blocklist, f"{surf} {n_like}።", f"{pro} {obj_tgt} {n_like}", [pro_key, obj_key, "ፍቅር", "አይደለም"], "neg_pro_drop", tags + ["pro_drop"], vset)
        for _, pl_tgt, pl_key in PLACES[:12]:
            add_item(pool, blocklist, f"{subj_raw} ወደ {pl_tgt} {n_go}።", f"{subj_tgt} {pl_tgt} {n_go}", [subj_key, pl_key, "ሂድ", "አይደለም"], "neg_drop_wede", ["negation", "drop_wede", "strip_punct"], vset)

    # 11. Possessive noun phrases & adjective-modified objects ("የእናቴን ቦርሳ እወዳለሁ።", "ወንድሜ አዲስ መኪና ገዛ።")
    possessors = [
        ("የእኔ", "የእኔ", "የእኔ"),
        ("የአባቴ", "የአባቴ", "አባት"),
        ("የእናቴ", "የእናቴ", "እናት"),
        ("የወንድሜ", "የወንድሜ", "ወንድም"),
        ("የእህቴ", "የእህቴ", "እህት"),
        ("የጓደኛዬ", "የጓደኛዬ", "ጓደኛ"),
    ]
    for pos_raw, pos_tgt, pos_key in possessors:
        for _, obj_tgt, obj_key in OBJECTS[:18]:
            add_item(pool, blocklist, f"{pos_raw} {obj_tgt} አዲስ ነው።", f"{pos_tgt} {obj_tgt} አዲስ ነው", [pos_key, obj_key, "አዲስ", "ነው"], "poss_adj_copula", ["possessive", "strip_punct"], vset)
            add_item(pool, blocklist, f"{pos_raw}ን {obj_tgt} እወዳለሁ።", f"እኔ {pos_tgt}ን {obj_tgt} እወዳለሁ", ["አኔ", pos_key, obj_key, "ፍቅር"], "poss_pro_like", ["possessive", "pro_drop", "strip_punct"], vset)
            for c_raw, c_key in COLORS:
                add_item(pool, blocklist, f"{pos_raw} {obj_tgt} {c_raw} ነው።", f"{pos_tgt} {obj_tgt} {c_raw} ነው", [pos_key, obj_key, c_key, "ነው"], "poss_color_copula", ["possessive", "strip_punct"], vset)

    mod_adjs = [a for a in ADJECTIVES if a[3] in ("size", "thing_desc", "quality")][:10]
    for subj_raw, subj_tgt, subj_key, person in SUBJECTS[:8]:
        _, _, _, v_like, v_want, _, v_buy, v_see, _ = CONJUGATIONS[person]
        for adj_raw, adj_tgt, adj_key, _ in mod_adjs:
            for _, obj_tgt, obj_key in OBJECTS[:14]:
                tags = ["strip_punct"] + (["homophone_norm"] if adj_raw != adj_tgt else [])
                add_item(pool, blocklist, f"{subj_raw} {adj_raw} {obj_tgt} {v_want}።", f"{subj_tgt} {adj_tgt} {obj_tgt} {v_want}", [subj_key, adj_key, obj_key, "መፈለግ"], "adj_obj_want", tags, vset)
                add_item(pool, blocklist, f"{subj_raw} {adj_raw} {obj_tgt} {v_buy}።", f"{subj_tgt} {adj_tgt} {obj_tgt} {v_buy}", [subj_key, adj_key, obj_key, "ግዛ"], "adj_obj_buy", tags, vset)

    return list(pool.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-target", type=int, default=20000)
    parser.add_argument("--val-target", type=int, default=1100)
    parser.add_argument("--test-target", type=int, default=1100)
    args = parser.parse_args()

    vset = load_vocab_set()
    tr_ceslr = load_jsonl(MULTIWORD_DIR / "translation-train.jsonl")
    va_ceslr = load_jsonl(MULTIWORD_DIR / "translation-validation.jsonl")
    te_ceslr = load_jsonl(MULTIWORD_DIR / "translation-test.jsonl")
    tr_mp = load_jsonl(MULTIWORD_DIR / "motion-practice-train.jsonl")
    va_mp = load_jsonl(MULTIWORD_DIR / "motion-practice-validation.jsonl")
    te_mp = load_jsonl(MULTIWORD_DIR / "motion-practice-test.jsonl")

    # Strict held-out + real-split blocklist (zero duplicate inputs across real and synthetic splits)
    blocklist = set()
    for r in tr_ceslr + va_ceslr + te_ceslr + tr_mp + va_mp + te_mp:
        blocklist.add(norm_text(r["amharic"]))
        if r.get("target_text"):
            blocklist.add(norm_text(r["target_text"]))

    candidates = build_candidates(vset, blocklist)
    rng = random.Random(args.seed)
    rng.shuffle(candidates)

    total_needed = args.train_target + args.val_target + args.test_target
    if len(candidates) < total_needed:
        raise RuntimeError(f"Generated only {len(candidates)} unique pairs (< {total_needed}); add more patterns")

    synth_val = candidates[: args.val_target]
    synth_test = candidates[args.val_target : args.val_target + args.test_target]
    synth_train = candidates[args.val_target + args.test_target : total_needed]

    for r in synth_val:
        r["source"] = "synthetic_ethsl"
    for r in synth_test:
        r["source"] = "synthetic_ethsl"
    for r in synth_train:
        r["source"] = "synthetic_ethsl"

    def wrap_ceslr(rows, source):
        out = []
        for r in rows:
            out.append({
                "id": r["id"],
                "amharic": norm_text(r["amharic"]),
                "target_text": norm_text(r["target_text"]),
                "glosses": r["glosses"],
                "source": source,
                "family": "ceslr_human",
                "rule_tags": ["ceslr_ground_truth"],
            })
        return out

    def wrap_mp(rows, source):
        out = []
        for r in rows:
            units = r["lexical_units"]
            assert all(u in vset for u in units)
            out.append({
                "amharic": norm_text(r["amharic"]),
                "target_text": " ".join(units),
                "lexical_units": units,
                "motion_rows": r["motion_rows"],
                "source": source,
                "family": "motion_practice",
                "rule_tags": ["strip_punct", "drop_wede"] if "ወደ" in r["amharic"] else ["strip_punct"],
            })
        return out

    train_rows = synth_train + wrap_ceslr(tr_ceslr, "ceslr_train") + wrap_mp(tr_mp, "motion_practice_train")
    val_rows = synth_val + wrap_ceslr(va_ceslr, "ceslr_validation") + wrap_mp(va_mp, "motion_practice_validation")
    test_rows = synth_test + wrap_ceslr(te_ceslr, "ceslr_test") + wrap_mp(te_mp, "motion_practice_test")

    # Verify zero input leakage across splits
    train_inputs = {r["amharic"] for r in train_rows}
    val_inputs = {r["amharic"] for r in val_rows}
    test_inputs = {r["amharic"] for r in test_rows}
    assert not (train_inputs & val_inputs), "Train/val leakage!"
    assert not (train_inputs & test_inputs), "Train/test leakage!"
    assert not (val_inputs & test_inputs), "Val/test leakage!"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.jsonl", train_rows), ("validation.jsonl", val_rows), ("test.jsonl", test_rows)):
        (OUT_DIR / name).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )

    fam_counts = Counter(r["family"] for r in train_rows)
    rule_counts = Counter(t for r in train_rows for t in r["rule_tags"])
    stats = {
        "total_synthetic_pool": len(candidates),
        "splits": {"train": len(train_rows), "validation": len(val_rows), "test": len(test_rows)},
        "train_families": dict(fam_counts.most_common()),
        "train_rule_tags": dict(rule_counts.most_common()),
        "zero_cross_split_overlap": True,
        "vocab_verified_synthetic": True,
    }
    (OUT_DIR / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
